import json
from collections import Counter
from pathlib import Path


LABELS = ("Non-Sarcasm", "Sarcasm")


def load_labels(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["Sarcasm_Label"].values())


def evaluate_predictions(true_labels, predicted_labels):
    if not true_labels or len(true_labels) != len(predicted_labels):
        raise ValueError("정답과 예측은 같은 개수여야 하며 한 건 이상 있어야 합니다.")

    confusion = {
        actual: {predicted: 0 for predicted in LABELS}
        for actual in LABELS
    }

    for actual, predicted in zip(true_labels, predicted_labels):
        confusion[actual][predicted] += 1

    correct_count = sum(confusion[label][label] for label in LABELS)
    accuracy = correct_count / len(true_labels)

    f1_by_label = {}

    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in LABELS if actual != label)
        fn = sum(confusion[label][predicted] for predicted in LABELS if predicted != label)

        denominator = 2 * tp + fp + fn
        f1_by_label[label] = 2 * tp / denominator if denominator else 0.0

    macro_f1 = sum(f1_by_label.values()) / len(LABELS)
    return accuracy, macro_f1, f1_by_label, confusion


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    train_labels = load_labels(raw_dir / "KoCoSa_train.json")
    dev_labels = load_labels(raw_dir / "KoCoSa_dev.json")

    majority_label, majority_count = Counter(train_labels).most_common(1)[0]
    predictions = [majority_label] * len(dev_labels)

    accuracy, macro_f1, f1_by_label, confusion = evaluate_predictions(
        dev_labels, predictions
    )

    print(f"학습 데이터 다수 라벨: {majority_label} ({majority_count:,}건)")
    print(f"검증 데이터 수: {len(dev_labels):,}건")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro-F1: {macro_f1:.2%}")

    for label in LABELS:
        print(f"{label} F1: {f1_by_label[label]:.2%}")

    print("\n혼동 행렬의 예측 열 순서:", ", ".join(LABELS))
    for actual in LABELS:
        counts = [confusion[actual][predicted] for predicted in LABELS]
        print(f"정답 {actual}: {counts}")