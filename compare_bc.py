import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack

from baseline_a import evaluate_predictions
from build_features import build_feature_matrix
from check_vocab import load_json
from tfidf_kocosa import fit_idf
from train_b import fit_logistic_regression, predict_probabilities


L2_CANDIDATES = (0.0001, 0.001, 0.01)
THRESHOLD = 0.5


def build_bc_inputs(data, vocab, idf):
    response, labels = build_feature_matrix(data, "Response", vocab, idf)
    context, _ = build_feature_matrix(data, "Context", vocab, idf)
    empty_context = csr_matrix(context.shape, dtype=response.dtype)

    inputs = {
        "B": hstack([response, empty_context], format="csr"),
        "C": hstack([response, context], format="csr"),
    }

    return inputs, labels


def validate_models(train, dev, vocab):
    idf = fit_idf(train, vocab)
    train_inputs, train_labels = build_bc_inputs(train, vocab, idf)
    dev_inputs, dev_labels = build_bc_inputs(dev, vocab, idf)

    label_to_number = {"Non-Sarcasm": 0, "Sarcasm": 1}
    train_targets = np.array([label_to_number[label] for label in train_labels])

    print("B 학습 행렬:", train_inputs["B"].shape)
    print("C 학습 행렬:", train_inputs["C"].shape)

    results = []

    for strength in L2_CANDIDATES:
        scores = {}

        for model in ("B", "C"):
            weights, bias = fit_logistic_regression(
                train_inputs[model], train_targets, strength
            )
            probabilities = predict_probabilities(dev_inputs[model], weights, bias)
            predictions = [
                "Sarcasm" if probability >= THRESHOLD else "Non-Sarcasm"
                for probability in probabilities
            ]

            accuracy, macro_f1, _, _ = evaluate_predictions(dev_labels, predictions)
            scores[model] = {"accuracy": accuracy, "macro_f1": macro_f1}

        mean_macro_f1 = (scores["B"]["macro_f1"] + scores["C"]["macro_f1"]) / 2
        results.append({
            "l2_strength": strength,
            "scores": scores,
            "mean_macro_f1": mean_macro_f1,
        })

        print(f"\n규제 강도 {strength:g}")
        for model in ("B", "C"):
            print(
                f"{model} Accuracy: {scores[model]['accuracy']:.2%}, "
                f"Macro-F1: {scores[model]['macro_f1']:.2%}"
            )
        print(f"B/C 평균 Macro-F1: {mean_macro_f1:.2%}")

    return results


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    train = load_json(raw_dir / "KoCoSa_train.json")
    dev = load_json(raw_dir / "KoCoSa_dev.json")
    vocab = load_json(Path("vocab.json"))

    results = validate_models(train, dev, vocab)
    best = max(results, key=lambda result: (
        result["mean_macro_f1"], result["l2_strength"]
    ))

    output = {
        "evaluation_split": "validation",
        "threshold": THRESHOLD,
        "selected_l2_strength": best["l2_strength"],
        "candidates": results,
    }
    output_path = Path("validation_selection.json")
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n선택한 공통 규제 강도: {best['l2_strength']:g}")
    print("검증 결과 저장 위치:", output_path.resolve())