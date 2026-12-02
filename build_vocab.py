import json
import re
from collections import Counter
from pathlib import Path

from tokenize_kocosa import tokenize


MIN_FREQUENCY = 2
MAX_TOKENS = 30_000
SPEAKER_PATTERN = re.compile(r"^[ \t]*[AB][ \t]*:[ \t]*", re.MULTILINE)


def tokenize_field(text):
    text_without_speaker = SPEAKER_PATTERN.sub("", text)
    return tokenize(text_without_speaker)


def build_vocab(train_path):
    data = json.loads(train_path.read_text(encoding="utf-8"))
    token_counts = Counter()

    for sample_id in data["Sarcasm_Label"]:
        context = data["Context"].get(sample_id)
        response = data["Response"].get(sample_id)

        if context is None or not context.strip():
            continue
        if response is None or not response.strip():
            continue

        token_counts.update(tokenize_field(context))
        token_counts.update(tokenize_field(response))

    frequent_tokens = [
        token for token, count in token_counts.items()
        if count >= MIN_FREQUENCY
    ]

    frequent_tokens.sort(key=lambda token: (-token_counts[token], token))

    vocab = {"<UNK>": 0}
    for token_id, token in enumerate(frequent_tokens[:MAX_TOKENS], start=1):
        vocab[token] = token_id

    return vocab


if __name__ == "__main__":
    train_path = Path("data/raw/KoCoSa_train.json")
    vocab = build_vocab(train_path)

    output_path = Path("vocab.json")
    output_path.write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("어휘 크기:", len(vocab))
    print("앞 5개 항목:", list(vocab.items())[:5])
    print("저장 위치:", output_path.resolve())