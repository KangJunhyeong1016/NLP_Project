from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from baseline_a import evaluate_predictions
from build_features import build_feature_matrix
from check_vocab import load_json
from tfidf_kocosa import fit_idf


def loss_and_gradient(parameters, features, labels, l2_strength):
    weights = parameters[:-1]
    bias = parameters[-1]
    scores = features @ weights + bias

    # 정답과 예측이 어긋날 때 커지는 손실
    data_loss = np.mean(np.logaddexp(0, scores) - labels * scores)

    # 가중치가 지나치게 커지는 것을 줄이는 L2 규제
    regularization_loss = 0.5 * l2_strength * np.dot(weights, weights)

    # 각 가중치와 절편을 어느 방향으로 바꿔야 손실이 줄어드는지 계산
    residual = (expit(scores) - labels) / len(labels)
    gradient = np.empty_like(parameters)
    gradient[:-1] = features.T @ residual + l2_strength * weights
    gradient[-1] = residual.sum()

    return data_loss + regularization_loss, gradient


def fit_logistic_regression(features, labels, l2_strength):
    initial_parameters = np.zeros(features.shape[1] + 1)

    result = minimize(
        loss_and_gradient,
        initial_parameters,
        args=(features, labels, l2_strength),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-9, "gtol": 1e-9},
    )

    if not result.success:
        raise RuntimeError(f"학습이 수렴하지 않았습니다. {result.message}")

    return result.x[:-1], result.x[-1]


def predict_probabilities(features, weights, bias):
    return expit(features @ weights + bias)


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    train = load_json(raw_dir / "KoCoSa_train.json")
    dev = load_json(raw_dir / "KoCoSa_dev.json")
    vocab = load_json(Path("vocab.json"))

    idf = fit_idf(train, vocab)
    train_features, train_labels = build_feature_matrix(train, "Response", vocab, idf)
    dev_features, dev_labels = build_feature_matrix(dev, "Response", vocab, idf)

    label_to_number = {"Non-Sarcasm": 0, "Sarcasm": 1}
    train_targets = np.array([label_to_number[label] for label in train_labels])

    l2_strength = 0.001
    weights, bias = fit_logistic_regression(train_features, train_targets, l2_strength)

    probabilities = predict_probabilities(dev_features, weights, bias)
    predicted_labels = [
        "Sarcasm" if probability >= 0.5 else "Non-Sarcasm"
        for probability in probabilities
    ]

    accuracy, macro_f1, f1_by_label, confusion = evaluate_predictions(
        dev_labels, predicted_labels
    )

    print("모델 B 학습 완료")
    print("규제 강도:", l2_strength)
    print(f"검증 Accuracy: {accuracy:.2%}")
    print(f"검증 Macro-F1: {macro_f1:.2%}")

    for label, f1 in f1_by_label.items():
        print(f"{label} F1: {f1:.2%}")

    print("\n검증 첫 번째 응답의 예측")
    print("정답:", dev_labels[0])
    print(f"비꼼 확률: {probabilities[0]:.4f}")
    print("예측:", predicted_labels[0])