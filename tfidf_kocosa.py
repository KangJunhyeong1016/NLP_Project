import json
from collections import Counter
from math import log, sqrt
from pathlib import Path

from build_vocab import tokenize_field


def text_to_ids(text, vocab):
    unk_id = vocab["<UNK>"]
    return [vocab.get(token, unk_id) for token in tokenize_field(text)]


def fit_idf(train_data, vocab):
    document_frequency = Counter()
    sample_ids = train_data["Sarcasm_Label"]

    for sample_id in sample_ids:
        context = train_data["Context"][sample_id]
        response = train_data["Response"][sample_id]

        ids_in_dialogue = set(text_to_ids(context, vocab))
        ids_in_dialogue.update(text_to_ids(response, vocab))

        document_frequency.update(ids_in_dialogue)

    document_count = len(sample_ids)

    return {
        token_id: log((1 + document_count) / (1 + document_frequency[token_id])) + 1
        for token_id in vocab.values()
    }


def make_tfidf(text, vocab, idf):
    term_counts = Counter(text_to_ids(text, vocab))
    weights = {
        token_id: count * idf[token_id]
        for token_id, count in term_counts.items()
    }

    length = sqrt(sum(weight ** 2 for weight in weights.values()))
    if length == 0:
        return {}

    return {
        token_id: weight / length
        for token_id, weight in weights.items()
    }


if __name__ == "__main__":
    train_path = Path("data/raw/KoCoSa_train.json")
    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    vocab = json.loads(Path("vocab.json").read_text(encoding="utf-8"))

    idf = fit_idf(train_data, vocab)

    response = train_data["Response"]["0"]
    vector = make_tfidf(response, vocab, idf)
    id_to_token = {token_id: token for token, token_id in vocab.items()}

    print("IDF를 계산한 학습 대화 수:", len(train_data["Sarcasm_Label"]))
    print("응답:", response)
    print(f"벡터의 전체 칸 수: {len(vocab):,}")
    print("0이 아닌 칸 수:", len(vector))
    print(f"정규화 후 벡터 길이: {sqrt(sum(w ** 2 for w in vector.values())):.4f}")

    print("\nTF-IDF 값이 큰 토큰 5개")
    ranked = sorted(vector.items(), key=lambda item: (-item[1], item[0]))
    for token_id, weight in ranked[:5]:
        print(f"{id_to_token[token_id]} (ID {token_id}): {weight:.4f}")