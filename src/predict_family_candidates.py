from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from predict_joint_detect_ensemble import predict_family
from utils import ensure_dir, project_root, read_jsonl, write_jsonl


CANDIDATES = {
    "chunk": ["outputs/family_model_chunk_best.pkl"],
    "chunk_widechar_vote": [
        "outputs/family_model_chunk_best.pkl",
        "outputs/family_model_chunk_best.pkl",
        "outputs/family_model_wide_char_best.pkl",
    ],
    "chunk_balanced_widechar_vote": [
        "outputs/family_model_chunk_best.pkl",
        "outputs/family_model_chunk_best.pkl",
        "outputs/family_model_balanced_best.pkl",
        "outputs/family_model_wide_char_best.pkl",
        "outputs/family_model_wide_word_best.pkl",
    ],
    "hierarchical": ["outputs/family_hierarchical_best.pkl"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate multiple family-attribution submit candidates.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--label_submit", default="outputs_roberta512/submit_detect_ensemble.jsonl")
    parser.add_argument("--output_dir", default="outputs_roberta512/family_candidates")
    return parser.parse_args()


def load_model(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def vote(pred_rows: list[list[int]]) -> list[int]:
    voted: list[int] = []
    for values in zip(*pred_rows):
        counts: dict[int, int] = {}
        for value in values:
            counts[int(value)] = counts.get(int(value), 0) + 1
        # Tie-break by the first model, which should be the trusted chunk model.
        first = int(values[0])
        best = max(counts.items(), key=lambda item: (item[1], item[0] == first))[0]
        voted.append(int(best))
    return voted


def build_submit(test_records: list[dict], detection_rows: list[dict], family_by_machine_order: list[int]) -> list[dict]:
    machine_indices = [idx for idx, row in enumerate(detection_rows) if int(row["label"]) == 1]
    family_by_index = dict(zip(machine_indices, family_by_machine_order))
    submit_records = []
    for idx, (test_row, det_row) in enumerate(zip(test_records, detection_rows)):
        label = int(det_row["label"])
        submit_records.append(
            {
                "id": test_row["id"],
                "label": label,
                "family": int(family_by_index[idx]) if label == 1 else -1,
            }
        )
    return submit_records


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)

    test_records = read_jsonl(root / args.test_file)
    detection_rows = read_jsonl(root / args.label_submit)
    detection_rows = [{"id": row["id"], "label": int(row["label"])} for row in detection_rows]
    if [row["id"] for row in detection_rows] != [row["id"] for row in test_records]:
        raise ValueError("Detection ids do not match test ids.")

    machine_indices = [idx for idx, row in enumerate(detection_rows) if int(row["label"]) == 1]
    machine_texts = [str(test_records[idx]["text"]) for idx in machine_indices]
    print(f"label=1 rows for family prediction: {len(machine_indices)}")

    summary_rows: list[dict[str, object]] = []
    cache: dict[str, list[int]] = {}
    for candidate_name, model_paths in CANDIDATES.items():
        pred_rows: list[list[int]] = []
        for model_path in model_paths:
            if model_path not in cache:
                print(f"predicting family with {model_path}")
                package = load_model(root / model_path)
                cache[model_path] = predict_family(package, machine_texts) if machine_texts else []
            pred_rows.append(cache[model_path])

        family_preds = pred_rows[0] if len(pred_rows) == 1 else vote(pred_rows)
        submit_records = build_submit(test_records, detection_rows, family_preds)
        out_path = output_dir / f"submit_{candidate_name}.jsonl"
        write_jsonl(out_path, submit_records)
        pd.DataFrame(submit_records[:100]).to_csv(
            output_dir / f"preview_{candidate_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        counts = pd.Series(family_preds).value_counts().sort_index().to_dict() if family_preds else {}
        summary_rows.append(
            {
                "candidate": candidate_name,
                "file": str(out_path),
                "models": ";".join(model_paths),
                "family_counts": counts,
            }
        )
        print(f"saved {out_path}")

    pd.DataFrame(summary_rows).to_csv(output_dir / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    print(f"summary saved to {output_dir / 'candidate_summary.csv'}")


if __name__ == "__main__":
    main()
