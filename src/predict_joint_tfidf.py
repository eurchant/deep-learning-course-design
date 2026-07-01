from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from utils import ensure_dir, project_root, read_jsonl, write_jsonl


def make_chunks(text: str, chunk_chars: int) -> list[str]:
    text = text.strip()
    if not text:
        return [""]
    chunks = [text]
    head = text[:chunk_chars]
    tail = text[-chunk_chars:] if len(text) > chunk_chars else head
    if head and head != text:
        chunks.append(head)
    if tail and tail not in chunks:
        chunks.append(tail)
    if len(text) > chunk_chars * 2:
        mid_start = max(0, (len(text) - chunk_chars) // 2)
        middle = text[mid_start : mid_start + chunk_chars]
        if middle and middle not in chunks:
            chunks.append(middle)
    return chunks


def predict_chunk_labels(package: dict, texts: list[str]) -> list[object]:
    pipeline = package["pipeline"]
    chunk_chars = int(package.get("chunk_chars", 2200))
    classes = pipeline.named_steps["classifier"].classes_
    preds: list[object] = []
    for text in texts:
        chunks = make_chunks(text, chunk_chars)
        scores = np.asarray(pipeline.decision_function(chunks))
        if scores.ndim == 1:
            pred_idx = int(scores.mean() > 0)
        else:
            pred_idx = int(scores.mean(axis=0).argmax())
        preds.append(classes[pred_idx])
    return preds


def predict_hierarchical(package: dict, texts: list[str]) -> list[int]:
    base_package = package["base_package"]
    base_raw = predict_chunk_labels(base_package, texts)
    model_to_family = package["model_to_family"]
    if base_package.get("task") in {"model", "model_chunk"}:
        base_family = [int(model_to_family[str(label)]) for label in base_raw]
    else:
        base_family = [int(label) for label in base_raw]

    hard_families = set(int(x) for x in package.get("hard_families", [0, 1, 2]))
    override_indices = [idx for idx, fam in enumerate(base_family) if fam in hard_families]
    final_family = list(base_family)
    if override_indices:
        specialist = package["specialist"]
        chunk_chars = int(package.get("chunk_chars", 2200))
        classes = specialist.named_steps["classifier"].classes_
        override_texts = [texts[idx] for idx in override_indices]
        raw_preds = []
        for text in override_texts:
            chunks = make_chunks(text, chunk_chars)
            scores = np.asarray(specialist.decision_function(chunks))
            if scores.ndim == 1:
                pred_idx = int(scores.mean() > 0)
            else:
                pred_idx = int(scores.mean(axis=0).argmax())
            raw_preds.append(classes[pred_idx])
        if package.get("specialist_target") == "model":
            override_family = [int(model_to_family[str(label)]) for label in raw_preds]
        else:
            override_family = [int(label) for label in raw_preds]
        for idx, fam in zip(override_indices, override_family):
            final_family[idx] = fam
    return final_family


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build official submit.jsonl with a TF-IDF family model.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--label_submit", default="outputs/submit_detection_only.jsonl")
    parser.add_argument("--family_model", default="outputs/family_tfidf_svm.pkl")
    parser.add_argument("--output_dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)

    test_records = read_jsonl(root / args.test_file)
    detection_rows = read_jsonl(root / args.label_submit)
    detection_rows = [{"id": row["id"], "label": int(row["label"])} for row in detection_rows]
    if [row["id"] for row in detection_rows] != [row["id"] for row in test_records]:
        raise ValueError("Detection submit ids do not match test ids in order.")

    with (root / args.family_model).open("rb") as f:
        family_model = pickle.load(f)

    machine_indices = [idx for idx, row in enumerate(detection_rows) if row["label"] == 1]
    machine_texts = [str(test_records[idx]["text"]) for idx in machine_indices]
    if isinstance(family_model, dict) and str(family_model.get("task", "")).startswith("hier_"):
        family_preds = predict_hierarchical(family_model, machine_texts) if machine_texts else []
    elif isinstance(family_model, dict) and "pipeline" in family_model:
        pipeline = family_model["pipeline"]
        if str(family_model.get("task", "")).endswith("_chunk"):
            raw_preds = predict_chunk_labels(family_model, machine_texts) if machine_texts else []
        else:
            raw_preds = pipeline.predict(machine_texts).tolist() if machine_texts else []
        if family_model.get("task") in {"model", "model_chunk"}:
            model_to_family = family_model["model_to_family"]
            family_preds = [int(model_to_family[str(label)]) for label in raw_preds]
        else:
            family_preds = [int(label) for label in raw_preds]
    else:
        family_preds = family_model.predict(machine_texts).tolist() if machine_texts else []
    family_by_index = dict(zip(machine_indices, family_preds))

    submit_records = []
    for idx, row in enumerate(detection_rows):
        label = int(row["label"])
        family = int(family_by_index[idx]) if label == 1 else -1
        submit_records.append({"id": row["id"], "label": label, "family": family})

    write_jsonl(output_dir / "submit.jsonl", submit_records)
    pd.DataFrame(submit_records[:100]).to_csv(output_dir / "joint_submit_tfidf_preview.csv", index=False, encoding="utf-8-sig")
    print(f"joint submit saved to {output_dir / 'submit.jsonl'}")
    print(f"label=1 rows with TF-IDF family prediction: {len(machine_indices)}")


if __name__ == "__main__":
    main()
