import json
from pathlib import Path

import numpy as np

from check_vocab import load_json
from compare_bc import build_bc_inputs
from evaluate_test import verify_saved_files
from train_b import predict_probabilities


def main():
    examples = load_json(Path("demo_inputs.json"))
    ids = [example["id"] for example in examples]

    if len(examples) != 5 or len(set(ids)) != 5:
        raise ValueError("서로 다른 ID를 가진 새 대화 5건이 필요합니다.")

    for example in examples:
        if not example["context"].strip() or not example["response"].strip():
            raise ValueError(f"맥락과 응답을 모두 작성하세요. ID {example['id']}")

    artifact_dir = Path("artifacts")
    settings = load_json(artifact_dir / "frozen_settings.json")
    verify_saved_files(settings)

    vocab = load_json(Path("vocab.json"))
    idf = np.load(artifact_dir / "idf.npy", allow_pickle=False)

    # 기존 특징 생성 함수에서 사용할 수 있도록 입력 구조를 맞춥니다.
    # 여기서 Sarcasm_Label의 키는 예시를 순서대로 읽는 데 사용됩니다.
    data = {
        "Context": {example["id"]: example["context"] for example in examples},
        "Response": {example["id"]: example["response"] for example in examples},
        "Sarcasm_Label": dict.fromkeys(ids),
    }

    features, _ = build_bc_inputs(data, vocab, idf)
    scores = {}

    for name in ("B", "C"):
        model_path = artifact_dir / f"model_{name.lower()}.npz"
        with np.load(model_path, allow_pickle=False) as model:
            scores[name] = predict_probabilities(
                features[name], model["weights"], model["bias"].item()
            )

    output = []

    for row, example in enumerate(examples):
        predictions = {"A": settings["majority_label"]}
        probabilities = {}

        for name in ("B", "C"):
            probability = float(scores[name][row])
            probabilities[name] = probability
            predictions[name] = (
                "Sarcasm" if probability >= settings["threshold"] else "Non-Sarcasm"
            )

        output.append({
            **example,
            "predictions": predictions,
            "sarcasm_probabilities": probabilities,
        })

        print(f"\n{example['id']} | 작성 의도: {example['expected_label']}")
        print(f"A: {predictions['A']}")
        for name in ("B", "C"):
            print(f"{name}: {predictions[name]} (비꼼 점수 {probabilities[name]:.2%})")

    output_path = Path("results/demo_predictions.json")
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n새 입력 {len(output)}건의 예측 저장 완료")
    print(output_path)


if __name__ == "__main__":
    main()