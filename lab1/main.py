from itertools import pairwise, product
from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from pymorphy3 import MorphAnalyzer

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

INPUT_FILE = Path(__file__).with_name("text.txt")
PARTS_OF_SPEECH = {"NOUN", "ADJF"}


def agree(first, second):
    return (
        first.POS in PARTS_OF_SPEECH
        and second.POS in PARTS_OF_SPEECH
        and (first.number, first.case) == (second.number, second.case)
        and (first.number == "plur" or first.gender == second.gender)
    )



def find_pairs():
    morph = MorphAnalyzer()
    with open(INPUT_FILE, encoding="utf-8") as file:
        text = file.read()

    pairs = []
    for sentence in sent_tokenize(text, language="russian"):
        tokens = word_tokenize(sentence, language="russian")
        analyses = (
            morph.parse(token.lower())
            for token in tokens
            if token.isalpha()
        )

        for left_options, right_options in pairwise(analyses):
            left_pos = left_options[0].tag.POS
            right_pos = right_options[0].tag.POS

            if left_pos not in PARTS_OF_SPEECH or right_pos not in PARTS_OF_SPEECH:
                continue

            for first, second in product(left_options, right_options):
                if agree(first.tag, second.tag):
                    pairs.append(f"{first.normal_form} {second.normal_form}")
                    break

    return pairs

if __name__ == "__main__":
    for pair in find_pairs():
        print(pair)