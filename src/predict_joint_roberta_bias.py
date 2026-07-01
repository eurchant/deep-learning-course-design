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
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build submit.jsonl with RoBERTa detector bias and family model.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--model_dir", default="outputs_en_roberta512/best_model")
    parser.add_argument("--family_model", default="outputs/family_model_wide_word_best.pkl")
    parser.add_argument("--bias_file", default="outputs/detect_bias.json")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default="outputs_en_roberta512_family_bias")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def predict_logits(model, dataloader, device) -> np.ndarray:
    model.eval()
    logits = []
    for batch in tqdm(dataloader, desc="predict-logits"):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        logits.append(outputs.logits.detach().cpu().numpy())
    return np.concatenate(logits, axis=0)


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    output_dir = ensure_dir(root / args.output_dir)
    device = get_device()

    test_records = read_jsonl(root / args.test_file)
    tokenizer = AutoTokenizer.from_pretrained(root / args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(root / args.model_dir).to(device)
    dataset = TextJsonlDataset(test_records, tokenizer, max_length=args.max_length, has_label=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    logits = predict_logits(model, dataloader, device)
    bias = np.array(json.loads((root / args.bias_file).read_text(encoding="utf-8"))["bias"], dtype=np.float32)
    labels = (logits + bias).argmax(axis=1).astype(int).tolist()

    with (root / args.family_model).open("rb") as f:
        family_package = pickle.load(f)
    family_pipeline = family_package["pipeline"] if isinstance(family_package, dict) else family_package
    family_task = family_package.get("task", "family") if isinstance(family_package, dict) else "family"
    model_to_family = family_package.get("model_to_family", {}) if isinstance(family_package, dict) else {}
    machine_indices = [idx for idx, label in enumerate(labels) if label == 1]
    machine_texts = [str(test_records[idx]["text"]) for idx in machine_indices]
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
                "label": int(label),
                "family": int(family_by_index[idx]) if int(label) == 1 else -1,
            }
        )

    write_jsonl(output_dir / "submit.jsonl", submit_records)
    write_jsonl(output_dir / "submit_roberta_bias.jsonl", submit_records)
    pd.DataFrame(submit_records[:100]).to_csv(output_dir / "joint_submit_roberta_bias_preview.csv", index=False, encoding="utf-8-sig")
    print(f"submit saved to {output_dir / 'submit.jsonl'}")
    print(f"label=1 rows with family prediction: {len(machine_indices)}")


if __name__ == "__main__":
    main()
