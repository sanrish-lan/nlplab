import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MODEL_ID = "ai-forever/rugpt3medium_based_on_gpt2"
MODEL_REVISION = "d7fd75dc7644c87ee6b147040464a9b950715bdc"
TITLE = "Windows-юзер-чайник"
MAX_NEW_TOKENS = 100
SEED = 42
PROMPTS = (
    "Я открыл сайт, а там",
    "Я запустил программу и увидел",
    "Когда я подключил флешку, компьютер",
    "На экране телефона появилось уведомление о том, что",
    "В папке с проектом обнаружился файл, в котором",
)

INCIDENTS = (
    (
        ("синий экран", "чёрный экран", "экран посинел"),
        ("поменял обои", "поменять обои", "выбрал цвет потеплее", "перекрасил фон", "перекрасить фон"),
    ),
    (
        ("зависла мышь", "мышь не работает", "курсор замер"),
        ("покормил мышку", "покормить мышку", "положил кусочек сыра", "положить кусочек сыра", "насыпал семечек"),
    ),
    (
        ("появилось окно", "окно не закрывается", "всплыло окно"),
        ("задёрнул шторы", "задёрнуть шторы", "открыл форточку", "открыть форточку", "позвал стекольщика"),
    ),
    (
        ("открыл корзину", "файл исчез", "корзина"),
        ("вынес мусор", "вынести мусор", "позвал дворника", "позвать дворника", "принёс мусорный пакет"),
    ),
    (
        ("не хватает памяти", "мало памяти", "память закончилась"),
        ("записал в блокнот", "записать в блокнот", "приклеил стикер", "купил ежедневник", "позвал человека с памятью"),
    ),
    (
        ("обновление Windows", "нужна перезагрузка", "обновление застряло"),
        ("отложил до понедельника", "отложить до понедельника", "поставил будильник", "нажал позже",
         "предложил подождать до весны"),
    ),
)
EXPERT_WORDS = (
    "редактор реестра", "групповая политика", "командлет PowerShell", "журнал событий",
    "параметры UEFI", "подпись драйвера", "отладчик ядра", "сетевой дамп",
    "ручная диагностика", "командная строка", "настроил права доступа", "проверил контрольную сумму",
)
REACTION_LINKS = ("и", "потом", "поэтому", "решил", "пришлось", "предлагалось", "нужно", "при этом")


def encode_phrases(tokenizer, phrases):
    patterns = []
    for phrase in phrases:
        capitalized = phrase[0].upper() + phrase[1:]
        for variant in (phrase, capitalized):
            tokens = tokenizer.encode(" " + variant, add_special_tokens=False)
            patterns.append(tuple(tokens))
    return tuple(dict.fromkeys(patterns))


def suffix_match(history, pattern):
    for size in range(min(len(history), len(pattern) - 1), 0, -1):
        if history[-size:] == pattern[:size]:
            return size
    return 0


def phrase_at_end(history, end, pattern):
    return end >= len(pattern) and history[end - len(pattern):end] == pattern


def contains_phrase(history, patterns):
    for end in range(1, len(history) + 1):
        if any(phrase_at_end(history, end, pattern) for pattern in patterns):
            return True
    return False


class WindowsNoviceProcessor(LogitsProcessor):
    INCIDENT_WINDOW = 24
    EXPERT_PENALTY = 6.0
    REPEAT_PENALTY = 5.0
    FORMAT_PENALTY = 8.0

    def __init__(self, tokenizer, prompt_length, finish_after):
        self.prompt_length = prompt_length
        self.finish_after = finish_after
        self.eos_id = tokenizer.eos_token_id
        self.incidents = tuple((encode_phrases(tokenizer, symptoms), encode_phrases(tokenizer, reactions)) for symptoms, reactions in INCIDENTS)
        self.symptoms = tuple(pattern for symptoms, _ in self.incidents for pattern in symptoms)
        self.expert_phrases = encode_phrases(tokenizer, EXPERT_WORDS)
        self.sentence_ends = self._symbols(tokenizer, (".", "!", "?"))
        self.clause_ends = self.sentence_ends | self._symbols(tokenizer, (",", ";", ":", " —"))
        self.reaction_links = encode_phrases(tokenizer, REACTION_LINKS)
        self.format_tokens = self._symbols(tokenizer, ("\n", "\n\n", "&", " &"))

        reaction_patterns = tuple(pattern for _, reactions in self.incidents for pattern in reactions)
        first_tokens = {pattern[0] for pattern in self.symptoms + reaction_patterns if len(pattern) > 1}
        self.short_starts = set()
        for token in first_tokens:
            fragment = tokenizer.decode([token], clean_up_tokenization_spaces=False).strip()
            if len(fragment) <= 2:
                self.short_starts.add(token)

    @staticmethod
    def _symbols(tokenizer, symbols):
        return {token for symbol in symbols for token in tokenizer.encode(symbol, add_special_tokens=False)}

    def _latest_incident(self, history):
        start = max(0, len(history) - self.INCIDENT_WINDOW)
        for end in range(len(history), start, -1):
            for symptoms, reactions in self.incidents:
                if any(phrase_at_end(history, end, pattern) for pattern in symptoms):
                    return end, reactions
        return None

    @staticmethod
    def _boost(scores, candidates, base, margin=None, cap=20.0):
        if not candidates:
            return
        token_ids = sorted(candidates)
        bonus = base
        if margin is not None:
            gap = scores.max() - scores[token_ids].max() + margin
            bonus = gap.nan_to_num(nan=base).clamp(min=base, max=cap)
        scores[token_ids] += bonus

    def _prefer_phrase(self, scores, history, patterns, base, margin, allow_start=True):
        lengths = [suffix_match(history, pattern) for pattern in patterns]
        longest = max(lengths)
        if longest:
            next_tokens = {
                pattern[longest]
                for pattern, length in zip(patterns, lengths)
                if length == longest
            }
            self._boost(scores, next_tokens, base=7.0, margin=4.0)
        elif allow_start:
            starts = {pattern[0] for pattern in patterns} - self.short_starts
            self._boost(scores, starts, base, margin)
        else:
            return False
        return True

    def _guide_reaction(self, scores, history):
        incident = self._latest_incident(history)
        if incident is None:
            margin = 1.0 if len(history) >= 6 else None
            self._prefer_phrase(scores, history, self.symptoms, base=3.5, margin=margin)
            return

        incident_end, reactions = incident
        after_incident = history[incident_end:]
        if contains_phrase(history, reactions):
            repeat_tokens = set()
            for pattern in reactions:
                matched = suffix_match(after_incident, pattern)
                if matched:
                    repeat_tokens.add(pattern[matched])
            scores[sorted(repeat_tokens)] -= self.REPEAT_PENALTY
            if len(history) >= self.finish_after and history[-1] in self.sentence_ends:
                self._boost(scores, {self.eos_id}, base=7.0, margin=10.0, cap=50.0)
            return

        can_start = bool(after_incident) and (
            after_incident[-1] in self.clause_ends
            or any(after_incident[-len(link):] == link for link in self.reaction_links)
        )
        margin = 2.0 if len(after_incident) >= 4 else None
        applied = self._prefer_phrase(
            scores, after_incident, reactions, base=3.0, margin=margin, allow_start=can_start
        )
        if not applied and len(after_incident) >= 5:
            boundary_margin = 0.5 if len(after_incident) >= 9 else None
            self._boost(scores, self.sentence_ends, base=1.5, margin=boundary_margin)

    def __call__(self, input_ids, scores):
        adjusted = scores.clone()
        generated = input_ids[:, self.prompt_length:].tolist()
        for token_ids, row in zip(generated, adjusted):
            history = tuple(token_ids)
            expert_endings = {
                pattern[-1]
                for pattern in self.expert_phrases
                if suffix_match(history, pattern) == len(pattern) - 1
            }
            row[sorted(expert_endings)] -= self.EXPERT_PENALTY
            row[sorted(self.format_tokens)] -= self.FORMAT_PENALTY
            self._guide_reaction(row, history)
        return adjusted


@torch.inference_mode()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, use_safetensors=False
    ).to(device).eval()
    generation_options = dict(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=0.95,
        top_k=40,
        pad_token_id=model.config.pad_token_id,
    )

    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_length = inputs.input_ids.shape[1]
        if prompt_length + MAX_NEW_TOKENS > model.config.max_position_embeddings:
            raise ValueError("Промпт вместе с продолжением превышает контекст модели.")
        processor = WindowsNoviceProcessor(tokenizer, prompt_length, MAX_NEW_TOKENS * 2 // 3)
        print(f"\nПромпт\n{prompt}", flush=True)
        for label, processors in (
            ("Обычная генерация", LogitsProcessorList()),
            (TITLE, LogitsProcessorList([processor])),
        ):
            torch.manual_seed(SEED)
            output = model.generate(**inputs, **generation_options, logits_processor=processors)
            continuation = tokenizer.decode(
                output[0, prompt_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            print(f"\n{label}\n{continuation}", flush=True)


if __name__ == "__main__":
    main()
