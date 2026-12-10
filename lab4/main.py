import argparse
import re

import torch
from pymorphy3 import MorphAnalyzer
from transformers import AutoModelForCausalLM, AutoTokenizer, logging


MODEL = "ai-forever/rugpt3medium_based_on_gpt2"
REVISION = "d7fd75dc7644c87ee6b147040464a9b950715bdc"
TARGETS = ("диплом", "ужас")
PROMPT = (
    "Будущий инженер учится в проклятом университете. "
    "Когда ректор вручает ему красный"
)
SEED = 0
MAX_NEW_TOKENS = 11
VARIANTS = 24
WORD = re.compile(r"\b[а-яё]+\b", re.IGNORECASE)


def word_forms(morph, word):
    return {form.word for form in morph.parse(word)[0].lexeme}


def find_pair(text, first_forms, second_forms):
    first = None
    for word in WORD.findall(text):
        if first is None and word.lower() in first_forms:
            first = word
        elif first is not None and word.lower() in second_forms:
            return first, word
    return None


def choose_continuation(variants, first_forms, second_forms):
    exact_forms = ({TARGETS[0]}, {TARGETS[1]})
    for first, second in (exact_forms, (first_forms, second_forms)):
        for text in variants:
            pair = find_pair(text, first, second)
            if pair is not None:
                return text, pair
    return variants[0], None


def generate(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS):
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[1]
    if prompt_length + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Промпт и продолжение превышают размер контекста модели.")

    torch.manual_seed(SEED)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=True,
            max_new_tokens=max_new_tokens,
            num_return_sequences=VARIANTS,
            top_k=40,
            top_p=0.93,
            temperature=0.9,
        )

    new_tokens = output[:, prompt_length:]
    return tokenizer.batch_decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def load_pretrained(loader):
    try:
        return loader.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    except OSError:
        return loader.from_pretrained(MODEL, revision=REVISION)


def main():
    parser = argparse.ArgumentParser(description="Продолжение текста с помощью RuGPT3.")
    parser.add_argument("prompt", nargs="?", default=PROMPT, help="начало текста")
    parser.add_argument(
        "--max-new-tokens", type=int, default=MAX_NEW_TOKENS, help="длина продолжения в токенах"
    )
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("Промпт не должен быть пустым.")
    if args.max_new_tokens < 1:
        parser.error("Длина продолжения должна быть положительной.")

    morph = MorphAnalyzer()
    first_forms, second_forms = [word_forms(morph, word) for word in TARGETS]
    forbidden_forms = first_forms | second_forms
    for word in WORD.findall(args.prompt):
        if word.lower() in forbidden_forms:
            parser.error(f"В промпте есть искомая словоформа «{word}».")

    print("Загружаю RuGPT3 Medium…", flush=True)
    logging.set_verbosity_error()
    tokenizer = load_pretrained(AutoTokenizer)
    model = load_pretrained(AutoModelForCausalLM).eval()

    try:
        variants = generate(model, tokenizer, args.prompt, args.max_new_tokens)
    except ValueError as error:
        parser.error(str(error))

    continuation, pair = choose_continuation(variants, first_forms, second_forms)
    print(f"Промпт\n{args.prompt}\n")
    print(f"Продолжение\n{continuation.strip()}\n")
    if pair is None:
        print("Пара «диплом → ужас» в заданном порядке не найдена.")
    else:
        print(f"Найдены словоформы «{pair[0]}» → «{pair[1]}».")


if __name__ == "__main__":
    main()
