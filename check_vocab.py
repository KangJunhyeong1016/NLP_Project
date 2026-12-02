import json
from pathlib import Path

from build_vocab import tokenize_field


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count_oov(texts, vocab):
    total_tokens = 0
    unknown_tokens = 0

    for text in texts:
        for token in tokenize_field(text):
            total_tokens += 1
            if token not in vocab:
                unknown_tokens += 1

    return unknown_tokens, total_tokens


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    vocab = load_json(Path("vocab.json"))
    train = load_json(raw_dir / "KoCoSa_train.json")
    dev = load_json(raw_dir / "KoCoSa_dev.json")
    unk_id = vocab["<UNK>"]

    print("[학습 응답 변환 예시 3건]")

    for sample_id in ("0", "1", "2"):
        response = train["Response"][sample_id]
        tokens = tokenize_field(response)
        token_ids = [vocab.get(token, unk_id) for token in tokens]

        print(f"\n예시 {sample_id}")
        print("문장:", response)
        print("토큰:", tokens)
        print("  ID:", token_ids)

    print("\n[검증 데이터 미등록어 비율]")

    for field, name in (("Context", "맥락"), ("Response", "응답")):
        unknown, total = count_oov(dev[field].values(), vocab)
        rate = unknown / total if total else 0.0
        print(f"{name}: {unknown:,}/{total:,}개 ({rate:.2%})")