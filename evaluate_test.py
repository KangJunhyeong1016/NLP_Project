import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from baseline_a import evaluate_predictions
from check_vocab import load_json
from compare_bc import build_bc_inputs
from train_b import predict_probabilities


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_saved_files(settings):
    for filename, saved_hash in settings["sha256"].items():
        if file_hash(Path(filename)) != saved_hash:
            raise ValueError(f"설정 확정 후 파일이 변경됐습니다. {filename}")


def check_test_split(train, dev, test):
    test_pairs = set()
    development_contexts = {
        context.strip()
        for split in (train, dev)
        for context in split["Context"].values()
    }

    for sample_id in test["Sarcasm_Label"]:
        context = (test["Context"].get(sample_id) or "").strip()
        response = (test["Response"].get(sample_id) or "").strip()
        pair = (context, response)

        if not context or not response:
            raise ValueError(f"테스트에 빈 입력이 있습니다. ID {sample_id}")
        if pair in test_pairs:
            raise ValueError(f"테스트 파일 안에 중복 대화가 있습니다. ID {sample_id}")
        if context in development_contexts:
            raise ValueError(f"학습·검증에 같은 맥락이 있습니다. ID {sample_id}")

        test_pairs.add(pair)


def main():
    artifact_dir = Path("artifacts")
    settings_path = artifact_dir / "frozen_settings.json"
    settings = load_json(settings_path)
    verify_saved_files(settings)
    print("확정된 어휘, IDF, 모델 파일 확인 완료")

    raw_dir = Path("data/raw")
    test_path = raw_dir / "KoCoSa_test.json"
    test = load_json(test_path)

    check_test_split(
        load_json(raw_dir / "KoCoSa_train.json"),
        load_json(raw_dir / "KoCoSa_dev.json"),
        test,
    )
    print("테스트의 빈 입력과 정확히 일치하는 중복 검사 완료")

    vocab = load_json(Path("vocab.json"))
    idf = np.load(artifact_dir / "idf.npy", allow_pickle=False)
    test_inputs, true_labels = build_bc_inputs(test, vocab, idf)

    predictions = {"A": [settings["majority_label"]] * len(true_labels)}
    probabilities = {}

    for name in ("B", "C"):
        model_path = artifact_dir / f"model_{name.lower()}.npz"

        with np.load(model_path, allow_pickle=False) as model:
            probabilities[name] = predict_probabilities(
                test_inputs[name], model["weights"], model["bias"].item()
            )

        predictions[name] = [
            "Sarcasm" if probability >= settings["threshold"] else "Non-Sarcasm"
            for probability in probabilities[name]
        ]

    metrics = {}
    print(f"\n테스트 데이터 수: {len(true_labels):,}건")

    for name in ("A", "B", "C"):
        accuracy, macro_f1, f1_by_label, confusion = evaluate_predictions(
            true_labels, predictions[name]
        )
        metrics[name] = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "f1_by_label": f1_by_label,
            "confusion": confusion,
        }
        print(f"모델 {name} | Accuracy {accuracy:.2%} | Macro-F1 {macro_f1:.2%}")

    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)

    summary = {
        "split": "test",
        "num_examples": len(true_labels),
        "test_file_sha256": file_hash(test_path),
        "frozen_settings_sha256": file_hash(settings_path),
        "l2_strength": settings["l2_strength"],
        "threshold": settings["threshold"],
        "models": metrics,
    }
    (result_dir / "test_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (result_dir / "test_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "sample_id", "true_label", "prediction_a", "prediction_b",
            "prediction_c", "sarcasm_probability_b", "sarcasm_probability_c",
        ])

        for row, sample_id in enumerate(test["Sarcasm_Label"]):
            writer.writerow([
                sample_id,
                true_labels[row],
                predictions["A"][row],
                predictions["B"][row],
                predictions["C"][row],
                probabilities["B"][row],
                probabilities["C"][row],
            ])

    print("\n결과 저장 완료")
    print("results/test_metrics.json")
    print("results/test_predictions.csv")


if __name__ == "__main__":
    main()