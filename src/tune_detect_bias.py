from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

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
    parser = argparse.ArgumentParser(description="Tune class logit bias for the saved detector on the validation split.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--model_dir", default="outputs_en_roberta512/best_model")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--span", type=float, default=0.5)
    parser.add_argument("--output_dir", default="outputs_en_roberta512")
    return parser.parse_args()


@torch.no_grad()
def collect_logits(model, dataloader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[int] = []
    for batch in tqdm(dataloader, desc="valid-logits"):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        logits.append(outputs.logits.detach().cpu().numpy())
        labels.extend(batch["labels"].detach().cpu().tolist())
    return np.concatenate(logits, axis=0), np.array(labels)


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

    model_dir = root / args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    dataset = TextJsonlDataset(val_records, tokenizer, max_length=args.max_length, has_label=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    logits, true = collect_logits(model, dataloader, device)

    base_pred = logits.argmax(axis=1)
    rows = [
        {
            "bias": [0.0, 0.0, 0.0],
            "accuracy": accuracy_score(true, base_pred),
            "macro_f1": f1_score(true, base_pred, average="macro"),
        }
    ]
    best = rows[0]
    values = np.arange(-args.span, args.span + args.step / 2, args.step)
    # Fix class 0 bias at 0; only relative biases matter.
    for b1, b2 in itertools.product(values, values):
        bias = np.array([0.0, b1, b2], dtype=np.float32)
        pred = (logits + bias).argmax(axis=1)
        macro_f1 = f1_score(true, pred, average="macro")
        accuracy = accuracy_score(true, pred)
        row = {"bias": [0.0, round(float(b1), 4), round(float(b2), 4)], "accuracy": accuracy, "macro_f1": macro_f1}
        rows.append(row)
        if macro_f1 > best["macro_f1"]:
            best = row

    report = classification_report(true, (logits + np.array(best["bias"])).argmax(axis=1), digits=4)
    pd.DataFrame(rows).sort_values("macro_f1", ascending=False).to_csv(logs_dir / "detect_bias_search.csv", index=False)
    (logs_dir / "detect_bias_best_report.txt").write_text(report, encoding="utf-8")
    (output_dir / "detect_bias.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"base_accuracy={rows[0]['accuracy']:.4f}")
    print(f"base_macro_f1={rows[0]['macro_f1']:.4f}")
    print(f"best_bias={best['bias']}")
    print(f"best_accuracy={best['accuracy']:.4f}")
    print(f"best_macro_f1={best['macro_f1']:.4f}")
    print(report)


if __name__ == "__main__":
    main()
