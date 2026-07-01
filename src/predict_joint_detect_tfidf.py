from __future__ import annotations

import argparse
import pickle

import pandas as pd

from utils import ensure_dir, project_root, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build submit.jsonl with TF-IDF detection and family models.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--detect_model", default="outputs/detect_tfidf_balanced_best.pkl")
    parser.add_argument("--family_model", default="outputs/family_model_wide_word_best.pkl")
    parser.add_argument("--output_dir", default="outputs")
    return parser.parse_args()


def load_model(path):
    with path.open("rb") as f:
        obj = pickle.load(f)
    return obj["pipeline"] if isinstance(obj, dict) and "pipeline" in obj else obj


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)

    test_records = read_jsonl(root / args.test_file)
    texts = [str(row["text"]) for row in test_records]
    detect_model = load_model(root / args.detect_model)
    labels = [int(label) for label in detect_model.predict(texts).tolist()]

    with (root / args.family_model).open("rb") as f:
        family_package = pickle.load(f)
    family_pipeline = family_package["pipeline"] if isinstance(family_package, dict) else family_package
    model_to_family = family_package.get("model_to_family", {}) if isinstance(family_package, dict) else {}
    family_task = family_package.get("task", "family") if isinstance(family_package, dict) else "family"

    machine_indices = [idx for idx, label in enumerate(labels) if label == 1]
    machine_texts = [texts[idx] for idx in machine_indices]
    raw_family_preds = family_pipeline.predict(machine_texts).tolist() if machine_texts else []
    if family_task == "model":
        family_preds = [int(model_to_family[str(label)]) for label in raw_family_preds]
    else:
        family_preds = [int(label) for label in raw_family_preds]
    family_by_index = dict(zip(machine_indices, family_preds))

    submit_records = []
    for idx, (record, label) in enumerate(zip(test_records, labels)):
        submit_records.append(
            {
                "id": record["id"],
                "label": label,
                "family": int(family_by_index[idx]) if label == 1 else -1,
            }
        )

    write_jsonl(output_dir / "submit.jsonl", submit_records)
    write_jsonl(output_dir / "submit_tfidf_detector.jsonl", submit_records)
    pd.DataFrame(submit_records[:100]).to_csv(output_dir / "joint_submit_detect_tfidf_preview.csv", index=False, encoding="utf-8-sig")
    print(f"submit saved to {output_dir / 'submit.jsonl'}")
    print(f"label=1 rows with family prediction: {len(machine_indices)}")


if __name__ == "__main__":
    main()
