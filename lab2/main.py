from pathlib import Path

import gensim
import numpy as np


def load_nouns(path):
    vectors = {}
    with gensim.utils.open(path, "r", encoding="utf-8") as file:
        word_count, vector_size = map(int, file.readline().split())
        for _ in range(word_count):
            line = file.readline()
            if not line:
                raise EOFError("В словаре меньше строк, чем указано в заголовке.")

            word, values = line.split(maxsplit=1)
            if word.endswith("_NOUN") and word not in vectors:
                vector = np.fromstring(values, sep=" ", dtype=np.float32)
                if vector.size != vector_size:
                    raise ValueError(f"Неверная длина вектора для слова {word}.")
                vectors[word] = vector

    if not vectors:
        raise ValueError("В словаре нет существительных с тегом _NOUN.")

    nouns = gensim.models.KeyedVectors(vector_size)
    nouns.add_vectors(list(vectors), list(vectors.values()))
    return nouns


def find_combination(nouns, targets):
    first_target, second_target = [word + "_NOUN" for word in targets]
    target_keys = (first_target, second_target)
    for word, key in zip(targets, target_keys):
        if key not in nouns:
            raise ValueError(f"В словаре нет существительного «{word}».")

    first_neighbors = nouns.most_similar(first_target, topn=20)
    second_neighbors = nouns.most_similar(second_target, topn=20)
    target_sum = nouns.get_vector(first_target, norm=True) + nouns.get_vector(second_target, norm=True)

    for first, _ in first_neighbors:
        for second, _ in second_neighbors:
            if first == second or first in target_keys or second in target_keys:
                continue

            word_sum = nouns.get_vector(first, norm=True) + nouns.get_vector(second, norm=True)
            difference = word_sum - target_sum
            minus_neighbors = nouns.most_similar(positive=[difference], topn=12)

            for third, _ in minus_neighbors:
                if third in (first, second) or third in target_keys:
                    continue

                result = nouns.most_similar(positive=[first, second], negative=[third], topn=10)
                result_keys = [word for word, _ in result]
                if all(key in result_keys for key in target_keys):
                    words = [word.removesuffix("_NOUN") for word in (first, second, third)]
                    return words, result

    return None


def main():
    targets = ("комиссия", "ужас")
    model_path = Path(__file__).with_name("cbow.txt")
    try:
        print("Загружаю словарь…", flush=True)
        nouns = load_nouns(model_path)
        print(f"Подбираю комбинацию для слов «{targets[0]}» и «{targets[1]}».", flush=True)
        found = find_combination(nouns, targets)
    except (OSError, ValueError, EOFError) as error:
        raise SystemExit(f"Ошибка. {error}")

    if found is None:
        raise SystemExit("Среди проверенных слов подходящая комбинация не нашлась.")

    (first, second, third), result = found
    print(f"Найденная комбинация — {first} + {second} − {third}")
    print("Место  Слово           Косинусное сходство")
    for place, (word, score) in enumerate(result, start=1):
        word = word.removesuffix("_NOUN")
        print(f"{place:>5}  {word:<15} {score:.6f}")


if __name__ == "__main__":
    main()
