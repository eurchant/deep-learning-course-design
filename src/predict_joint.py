from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TextJsonlDataset
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge detection labels with family attribution predictions.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--label_submit", default="outputs_en_roberta512_predict/submit.jsonl")
    parser.add_argument("--family_model_dir", default="outputs_en_family512/best_family_model")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default="outputs_en_roberta512_family_deep")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_detection_rows(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    return [{"id": row["id"], "label": int(row["label"])} for row in rows]


@torch.no_grad()
def predict_family(model, dataloader, device) -> list[int]:
    model.eval()
    preds: list[int] = []
    for batch in tqdm(dataloader, desc="family-predict"):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        preds.extend(outputs.logits.argmax(dim=-1).detach().cpu().tolist())
    return preds


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    device = get_device()
    output_dir = ensure_dir(root / args.output_dir)

    test_records = read_jsonl(root / args.test_file)
    label_path = root / args.label_submit
    if not label_path.exists():
        label_path = output_dir / "submit.jsonl"
    detection_rows = load_detection_rows(label_path)
    if [row["id"] for row in detection_rows] != [row["id"] for row in test_records]:
        raise ValueError("Detection submit ids do not match test ids in order.")

    machine_indices = [idx for idx, row in enumerate(detection_rows) if int(row["label"]) == 1]
    machine_records = [test_records[idx] for idx in machine_indices]

    family_preds: list[int] = []
    if machine_records:
        family_dir = root / args.family_model_dir
        tokenizer = AutoTokenizer.from_pretrained(family_dir)
        model = AutoModelForSequenceClassification.from_pretrained(family_dir).to(device)
        dataloader = DataLoader(
            TextJsonlDataset(machine_records, tokenizer, max_length=args.max_length, has_label=False),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        family_preds = predict_family(model, dataloader, device)

    family_by_index = dict(zip(machine_indices, family_preds))
    submit_records = []
    for idx, row in enumerate(detection_rows):
        label = int(row["label"])
        family = int(family_by_index[idx]) if label == 1 else -1
        submit_records.append({"id": row["id"], "label": label, "family": family})

    write_jsonl(output_dir / "submit.jsonl", submit_records)
    pd.DataFrame(submit_records[:100]).to_csv(output_dir / "joint_submit_preview.csv", index=False, encoding="utf-8-sig")
    print(f"joint submit saved to {output_dir / 'submit.jsonl'}")
    print(f"label=1 rows with family prediction: {len(machine_indices)}")


if __name__ == "__main__":
    main()
