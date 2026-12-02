import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from check_vocab import load_json
from compare_bc import build_bc_inputs
from tfidf_kocosa import fit_idf
from train_b import fit_logistic_regression, predict_probabilities


def main():
    artifact_dir = Path("artifacts")
    settings_path = artifact_dir / "frozen_settings.json"

    if settings_path.exists():
        raise SystemExit("이미 확정된 설정이 있습니다. 기존 모델과 설정을 보존합니다.")

    train_path = Path("data/raw/KoCoSa_train.json")
    vocab_path = Path("vocab.json")
    selection_path = Path("validation_selection.json")

    train = load_json(train_path)
    vocab = load_json(vocab_path)
    selection = load_json(selection_path)

    strength = selection["selected_l2_strength"]
    threshold = selection["threshold"]

    idf = fit_idf(train, vocab)
    train_inputs, train_labels = build_bc_inputs(train, vocab, idf)

    label_to_number = {"Non-Sarcasm": 0, "Sarcasm": 1}
    train_targets = np.array([label_to_number[label] for label in train_labels])
    majority_label = Counter(train_labels).most_common(1)[0][0]

    artifact_dir.mkdir(exist_ok=True)

    # 배열의 인덱스가 토큰 ID와 일치하도록 저장합니다.
    idf_path = artifact_dir / "idf.npy"
    idf_values = np.array([idf[token_id] for token_id in range(len(vocab))])
    np.save(idf_path, idf_values)

    saved_paths = [vocab_path, selection_path, idf_path]

    for name in ("B", "C"):
        features = train_inputs[name]
        weights, bias = fit_logistic_regression(features, train_targets, strength)

        model_path = artifact_dir / f"model_{name.lower()}.npz"
        np.savez_compressed(model_path, weights=weights, bias=bias)

        # 학습 예시 다섯 건으로 저장·복원 동작을 확인합니다.
        sample_features = features[:5]
        before = predict_probabilities(sample_features, weights, bias)

        with np.load(model_path, allow_pickle=False) as saved:
            after = predict_probabilities(
                sample_features, saved["weights"], saved["bias"].item()
            )

        np.testing.assert_array_equal(before, after)
        saved_paths.append(model_path)
        print(f"모델 {name} 저장 완료. 불러온 모델의 예측 확률 일치.")

    settings = {
        "selected_using": "KoCoSa_dev.json",
        "l2_strength": strength,
        "threshold": threshold,
        "majority_label": majority_label,
        "label_to_number": label_to_number,
        "vocab_size": len(vocab),
        "feature_size": train_inputs["B"].shape[1],
        "sha256": {
            path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in saved_paths
        },
    }

    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"확정 설정: 규제 강도 {strength:g}, 예측 임계값 {threshold:g}")
    print("설정 파일:", settings_path.resolve())


if __name__ == "__main__":
    main()