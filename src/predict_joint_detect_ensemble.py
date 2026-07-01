from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TextJsonlDataset
from predict_joint_tfidf import predict_hierarchical, predict_chunk_labels
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build submit.jsonl with a detector ensemble and a family model.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--model_a", default="outputs_en_roberta512/best_model")
    parser.add_argument("--model_b", default="outputs_roberta512/best_model")
    parser.add_argument("--max_length_a", type=int, default=512)
    parser.add_argument("--max_length_b", type=int, default=512)
    parser.add_argument("--batch_size_a", type=int, default=32)
    parser.add_argument("--batch_size_b", type=int, default=16)
    parser.add_argument("--ensemble_file", default="outputs_roberta512/detect_ensemble.json")
    parser.add_argument("--family_model", default="outputs/family_model_chunk_best.pkl")
    parser.add_argument("--output_dir", default="outputs_roberta512")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def predict_logits(records, model_dir, max_length: int, batch_size: int, device) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    dataset = TextJsonlDataset(records, tokenizer, max_length=max_length, has_label=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits = []
    for batch in tqdm(dataloader, desc=f"predict-{max_length}"):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        logits.append(outputs.logits.detach().cpu().numpy())
    return np.concatenate(logits, axis=0)


def predict_family(package, texts: list[str]) -> list[int]:
    if isinstance(package, dict) and str(package.get("task", "")).startswith("hier_"):
        return predict_hierarchical(package, texts)
    if isinstance(package, dict) and str(package.get("task", "")).endswith("_chunk"):
        raw = predict_chunk_labels(package, texts)
        if package.get("task") == "model_chunk":
            model_to_family = package["model_to_family"]
            return [int(model_to_family[str(label)]) for label in raw]
        return [int(label) for label in raw]
    if isinstance(package, dict) and "pipeline" in package:
        raw = package["pipeline"].predict(texts).tolist()
        if package.get("task") == "model":
            model_to_family = package["model_to_family"]
            return [int(model_to_family[str(label)]) for label in raw]
        return [int(label) for label in raw]
    return [int(label) for label in package.predict(texts).tolist()]


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    output_dir = ensure_dir(root / args.output_dir)
    device = get_device()
    test_records = read_jsonl(root / args.test_file)

    params = json.loads((root / args.ensemble_file).read_text(encoding="utf-8"))
    logits_a = predict_logits(test_records, root / args.model_a, args.max_length_a, args.batch_size_a, device)
    logits_b = predict_logits(test_records, root / args.model_b, args.max_length_b, args.batch_size_b, device)
    weight_b = float(params["weight_b"])
    bias = np.array(params["bias"], dtype=np.float32)
    labels = ((1.0 - weight_b) * logits_a + weight_b * logits_b + bias).argmax(axis=1).astype(int).tolist()

    with (root / args.family_model).open("rb") as f:
        family_package = pickle.load(f)
    machine_indices = [idx for idx, label in enumerate(labels) if label == 1]
    machine_texts = [str(test_records[idx]["text"]) for idx in machine_indices]
    family_preds = predict_family(family_package, machine_texts) if machine_texts else []
    family_by_index = dict(zip(machine_indices, family_preds))

    submit_records = []
    for idx, (record, label) in enumerate(zip(test_records, labels)):
        submit_records.append(
            {
                "id": record["id"],
                "label": int(label),
                "family": int(family_by_index[idx]) if int(label) == 1 else -1,
            }
        )
    write_jsonl(output_dir / "submit.jsonl", submit_records)
    write_jsonl(output_dir / "submit_detect_ensemble.jsonl", submit_records)
    pd.DataFrame(submit_records[:100]).to_csv(output_dir / "joint_submit_detect_ensemble_preview.csv", index=False, encoding="utf-8-sig")
    print(f"submit saved to {output_dir / 'submit.jsonl'}")
    print(f"label=1 rows with family prediction: {len(machine_indices)}")


if __name__ == "__main__":
    main()
