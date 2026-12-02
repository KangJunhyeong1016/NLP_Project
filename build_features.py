from pathlib import Path

from scipy.sparse import csr_matrix

from check_vocab import load_json
from tfidf_kocosa import fit_idf, make_tfidf


def build_feature_matrix(data, field, vocab, idf):
    sample_ids = list(data["Sarcasm_Label"])
    row_indices = []
    column_indices = []
    weights = []
    labels = []

    for row, sample_id in enumerate(sample_ids):
        text = data[field][sample_id]
        vector = make_tfidf(text, vocab, idf)

        for token_id, weight in vector.items():
            row_indices.append(row)
            column_indices.append(token_id)
            weights.append(weight)

        labels.append(data["Sarcasm_Label"][sample_id])

    matrix = csr_matrix(
        (weights, (row_indices, column_indices)),
        shape=(len(sample_ids), len(vocab)),
    )

    return matrix, labels


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    train = load_json(raw_dir / "KoCoSa_train.json")
    dev = load_json(raw_dir / "KoCoSa_dev.json")
    vocab = load_json(Path("vocab.json"))

    idf = fit_idf(train, vocab)

    train_matrix, train_labels = build_feature_matrix(train, "Response", vocab, idf)
    dev_matrix, dev_labels = build_feature_matrix(dev, "Response", vocab, idf)

    print("학습 행렬 크기:", train_matrix.shape)
    print("검증 행렬 크기:", dev_matrix.shape)
    print(f"학습 행렬에서 값이 있는 칸: {train_matrix.nnz:,}")
    print("학습 첫 행에서 값이 있는 칸:", train_matrix[0].nnz)
    print("학습 첫 행의 정답:", train_labels[0])
    print("라벨 개수 (학습, 검증):", (len(train_labels), len(dev_labels)))