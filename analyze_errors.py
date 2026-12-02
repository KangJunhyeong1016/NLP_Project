import csv
import json
import random
from pathlib import Path

from check_vocab import load_json


def group_prediction(row):
    b_correct = row["prediction_b"] == row["true_label"]
    c_correct = row["prediction_c"] == row["true_label"]

    if b_correct and c_correct:
        return "둘 다 정답"
    if c_correct:
        return "B 오답 → C 정답"
    if b_correct:
        return "B 정답 → C 오답"
    return "둘 다 오답"


def main():
    results_dir = Path("results")
    test = load_json(Path("data/raw/KoCoSa_test.json"))

    with (results_dir / "test_predictions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        predictions = list(csv.DictReader(file))

    groups = {
        "둘 다 정답": [],
        "B 오답 → C 정답": [],
        "B 정답 → C 오답": [],
        "둘 다 오답": [],
    }

    for row in predictions:
        group = group_prediction(row)
        groups[group].append(row)

    print("[전체 테스트 예측 비교]")
    for group, rows in groups.items():
        print(f"{group}: {len(rows):,}건")

    # 실행할 때마다 같은 사례를 선택하도록 난수 시드를 고정합니다.
    seed = 42
    sampler = random.Random(seed)
    selection_plan = {
        "B 오답 → C 정답": 3,
        "B 정답 → C 오답": 3,
        "둘 다 오답": 4,
    }

    selected_cases = []

    for group, target_count in selection_plan.items():
        rows = groups[group]
        for row in sampler.sample(rows, min(target_count, len(rows))):
            selected_cases.append({"group": group, **row})

    for case in selected_cases:
        sample_id = case["sample_id"]
        print(f"\n[{case['group']}] ID {sample_id}")
        print("맥락:", test["Context"][sample_id])
        print("응답:", test["Response"][sample_id])
        print("정답:", case["true_label"])
        print("B 예측:", case["prediction_b"])
        print("C 예측:", case["prediction_c"])

    output_path = results_dir / "error_cases.json"
    output = {
        "seed": seed,
        "group_counts": {group: len(rows) for group, rows in groups.items()},
        "selected_cases": selected_cases,
    }
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n선택한 사례: {len(selected_cases)}건")
    print("선택 기록:", output_path)


if __name__ == "__main__":
    main()