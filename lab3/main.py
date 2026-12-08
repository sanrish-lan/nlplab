import argparse
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, BertForPreTraining, logging


MODEL = "ai-forever/ruBert-base"
REVISION = "05f37a2ca9e333fd18f30cd0c96c68d274793c69"
CACHE = Path(__file__).with_name(".hf") / "hub"
EXAMPLE = "В конце семестра начинается [MASK] — впереди столько экзаменов, что становится страшно."
TARGETS = ("сессия", "ужас")


def predict_words(sentence, tokenizer, model):
    inputs = tokenizer(sentence, return_tensors="pt")
    mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero()
    if len(mask_positions) != 1:
        raise ValueError("В предложении должна быть ровно одна маска [MASK].")
    if inputs["input_ids"].shape[1] > model.config.max_position_embeddings:
        raise ValueError("Предложение слишком длинное для этой модели.")

    with torch.inference_mode():
        logits = model(**inputs).prediction_logits[0, mask_positions.item()]
        probabilities = logits.softmax(dim=0)

    word_ids = [
        token_id for word, token_id in tokenizer.get_vocab().items()
        if re.fullmatch(r"[а-яё]+(?:-[а-яё]+)*", word, re.IGNORECASE)
    ]
    scores, positions = probabilities[word_ids].topk(10)
    words = tokenizer.convert_ids_to_tokens([word_ids[i] for i in positions.tolist()])
    return list(zip(words, scores.tolist()))


def main():
    parser = argparse.ArgumentParser(description="Десять вариантов замены [MASK] от RuBERT.")
    parser.add_argument("sentence", nargs="?", help="предложение с одной маской [MASK]")
    args = parser.parse_args()
    sentence = EXAMPLE if args.sentence is None else args.sentence
    if sentence.count("[MASK]") != 1:
        parser.error("В предложении должна быть ровно одна маска [MASK].")

    files = [
        hf_hub_download(MODEL, name, cache_dir=CACHE, revision=REVISION)
        for name in ("config.json", "vocab.txt", "pytorch_model.bin")
    ]
    model_dir = Path(files[0]).parent
    logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = BertForPreTraining.from_pretrained(model_dir)
    model.eval()

    try:
        predictions = predict_words(sentence, tokenizer, model)
    except ValueError as error:
        parser.error(str(error))

    print(sentence)
    ranks = {}
    for rank, (word, probability) in enumerate(predictions, start=1):
        print(f"{rank:2}. {word:<16} {probability:8.4%}")
        ranks.setdefault(word.lower(), rank)

    if args.sentence is None:
        print()
        for word in TARGETS:
            if word in ranks:
                print(f"«{word}» — {ranks[word]}-е место.")
            else:
                print(f"«{word}» — вне первой десятки.")


if __name__ == "__main__":
    main()
