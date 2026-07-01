from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TextJsonlDataset
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune detector ensemble weights and class bias on the validation split.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--model_a", default="outputs_en_roberta512/best_model")
    parser.add_argument("--model_b", default="outputs_roberta512/best_model")
    parser.add_argument("--max_length_a", type=int, default=512)
    parser.add_argument("--max_length_b", type=int, default=512)
    parser.add_argument("--batch_size_a", type=int, default=32)
    parser.add_argument("--batch_size_b", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--span", type=float, default=0.35)
    parser.add_argument("--output_dir", default="outputs_roberta512")
    return parser.parse_args()


@torch.no_grad()
def collect_logits(records, model_dir, max_length: int, batch_size: int, device) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    dataset = TextJsonlDataset(records, tokenizer, max_length=max_length, has_label=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    logits = []
    for batch in tqdm(dataloader, desc=f"logits-{max_length}"):
        labels = batch.pop("labels", None)
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        logits.append(outputs.logits.detach().cpu().numpy())
    return np.concatenate(logits, axis=0)


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")
    device = get_device()

    records = read_jsonl(root / args.train_file)
    labels = [int(row["label"]) for row in records]
    _, val_records = train_test_split(
        records,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )
    true = np.array([int(row["label"]) for row in val_records])
    logits_a = collect_logits(val_records, root / args.model_a, args.max_length_a, args.batch_size_a, device)
    logits_b = collect_logits(val_records, root / args.model_b, args.max_length_b, args.batch_size_b, device)

    rows: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    values = np.arange(-args.span, args.span + args.step / 2, args.step)
    weights = np.arange(0.0, 1.0 + args.step / 2, args.step)
    for weight_b in weights:
        mixed = (1.0 - weight_b) * logits_a + weight_b * logits_b
        for b1, b2 in itertools.product(values, values):
            bias = np.array([0.0, b1, b2], dtype=np.float32)
            pred = (mixed + bias).argmax(axis=1)
            accuracy = accuracy_score(true, pred)
            macro_f1 = f1_score(true, pred, average="macro")
            row = {
                "weight_b": round(float(weight_b), 4),
                "bias": [0.0, round(float(b1), 4), round(float(b2), 4)],
                "accuracy": accuracy,
                "macro_f1": macro_f1,
            }
            rows.append(row)
            if best is None or macro_f1 > best["macro_f1"]:
                best = row

    assert best is not None
    best_logits = (1.0 - best["weight_b"]) * logits_a + best["weight_b"] * logits_b
    best_pred = (best_logits + np.array(best["bias"], dtype=np.float32)).argmax(axis=1)
    report = classification_report(true, best_pred, digits=4)
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(logs_dir / "detect_ensemble_search.csv", index=False)
    (logs_dir / "detect_ensemble_best_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "detect_ensemble.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best_weight_b={best['weight_b']}")
    print(f"best_bias={best['bias']}")
    print(f"best_accuracy={best['accuracy']:.4f}")
    print(f"best_macro_f1={best['macro_f1']:.4f}")
    print(report)


if __name__ == "__main__":
    main()
