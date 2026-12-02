import json
from collections import Counter
from pathlib import Path


def inspect_split(path):
    data = json.loads(path.read_text(encoding="utf-8"))

    label_counts = Counter()
    empty_context_count = 0
    empty_response_count = 0
    duplicate_count = 0
    seen_pairs = set()
    seen_contexts = set()

    for sample_id in data["Sarcasm_Label"]:
        context = data["Context"].get(sample_id)
        response = data["Response"].get(sample_id)
        label = data["Sarcasm_Label"][sample_id]

        label_counts[label] += 1

        context_is_empty = context is None or not context.strip()
        response_is_empty = response is None or not response.strip()

        if context_is_empty:
            empty_context_count += 1

        if response_is_empty:
            empty_response_count += 1

        if context_is_empty or response_is_empty:
            continue

        context = context.strip()
        response = response.strip()
        pair = (context, response)

        seen_contexts.add(context)

        if pair in seen_pairs:
            duplicate_count += 1
        else:
            seen_pairs.add(pair)

    print(f"\n[{path.name}]")
    print("전체 예시 수:", len(data["Sarcasm_Label"]))
    print("빈 맥락 수:", empty_context_count)
    print("빈 응답 수:", empty_response_count)
    print("파일 내부의 중복 쌍 수:", duplicate_count)

    for label, count in label_counts.items():
        print(f"{label}: {count}건")

    return seen_pairs, seen_contexts


raw_dir = Path("data/raw")

train_pairs, train_contexts = inspect_split(raw_dir / "KoCoSa_train.json")
dev_pairs, dev_contexts = inspect_split(raw_dir / "KoCoSa_dev.json")

shared_pairs = train_pairs & dev_pairs
shared_contexts = train_contexts & dev_contexts

print("\n[학습·검증 파일 간 비교]")
print("맥락과 응답이 모두 같은 쌍 수:", len(shared_pairs))
print("맥락이 같은 경우의 수:", len(shared_contexts))