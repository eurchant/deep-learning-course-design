from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from dataset import TextJsonlDataset
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a family/model attribution model for label=1 samples.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--base_model_dir", default="outputs_en_roberta512/best_model")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output_dir", default="outputs_en_family512")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", choices=["family", "model"], default="family")
    parser.add_argument("--best_subdir", default=None)
    return parser.parse_args()


def make_family_records(records: list[dict], target: str) -> tuple[list[dict], dict[str, int], dict[int, int]]:
    family_records = []
    label_to_id: dict[str, int] = {}
    id_to_family: dict[int, int] = {}
    for row in records:
        if int(row.get("label", -1)) == 1 and "family" in row:
            item = dict(row)
            if target == "model":
                label_name = str(row["model"])
                if label_name not in label_to_id:
                    label_id = len(label_to_id)
                    label_to_id[label_name] = label_id
                    id_to_family[label_id] = int(row["family"])
                item["label"] = label_to_id[label_name]
            else:
                item["label"] = int(row["family"])
            family_records.append(item)
    return family_records, label_to_id, id_to_family


def run_one_epoch(model, dataloader, optimizer, scheduler, scaler, device, use_fp16: bool) -> float:
    model.train()
    losses: list[float] = []
    for batch in tqdm(dataloader, desc="family-train", leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_fp16):
            outputs = model(**batch)
            loss = outputs.loss
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate(model, dataloader, device, use_fp16: bool) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    preds: list[int] = []
    labels: list[int] = []
    for batch in tqdm(dataloader, desc="family-valid", leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.cuda.amp.autocast(enabled=use_fp16):
            outputs = model(**batch)
        losses.append(outputs.loss.item())
        preds.extend(outputs.logits.argmax(dim=-1).detach().cpu().tolist())
        labels.extend(batch["labels"].detach().cpu().tolist())
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_accuracy": accuracy_score(labels, preds),
        "val_macro_f1": f1_score(labels, preds, average="macro"),
    }


@torch.no_grad()
def evaluate_family_from_model(model, dataloader, device, use_fp16: bool, id_to_family: dict[int, int]) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    preds: list[int] = []
    labels: list[int] = []
    for batch in tqdm(dataloader, desc="family-valid", leave=False):
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.cuda.amp.autocast(enabled=use_fp16):
            outputs = model(**batch)
        losses.append(outputs.loss.item())
        pred_model_ids = outputs.logits.argmax(dim=-1).detach().cpu().tolist()
        label_model_ids = batch["labels"].detach().cpu().tolist()
        preds.extend(id_to_family[int(idx)] for idx in pred_model_ids)
        labels.extend(id_to_family[int(idx)] for idx in label_model_ids)
    return {
        "family_val_loss": float(np.mean(losses)) if losses else 0.0,
        "family_val_accuracy": accuracy_score(labels, preds),
        "family_val_macro_f1": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    device = get_device()
    use_fp16 = device.type == "cuda"
    output_dir = ensure_dir(root / args.output_dir)
    best_subdir = args.best_subdir or ("best_family_model_by_model" if args.target == "model" else "best_family_model")
    best_dir = ensure_dir(output_dir / best_subdir)
    logs_dir = ensure_dir(output_dir / "logs")

    records, label_to_id, id_to_family = make_family_records(read_jsonl(root / args.train_file), args.target)
    labels = [int(row["label"]) for row in records]
    train_records, val_records = train_test_split(
        records,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )
    print(f"family train size={len(train_records)}, val size={len(val_records)}")

    base_model_dir = root / args.base_model_dir
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_dir,
        num_labels=(len(label_to_id) if args.target == "model" else 8),
        ignore_mismatched_sizes=True,
    ).to(device)

    train_loader = DataLoader(
        TextJsonlDataset(train_records, tokenizer, max_length=args.max_length, has_label=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_fp16,
    )
    val_loader = DataLoader(
        TextJsonlDataset(val_records, tokenizer, max_length=args.max_length, has_label=True),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_fp16,
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.06),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    best_f1 = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, use_fp16)
        metrics = evaluate(model, val_loader, device, use_fp16)
        family_metrics = evaluate_family_from_model(model, val_loader, device, use_fp16, id_to_family) if args.target == "model" else {}
        row = {"epoch": epoch, "train_loss": train_loss, **metrics, **family_metrics}
        history.append(row)
        score_key = "family_val_macro_f1" if args.target == "model" else "val_macro_f1"
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_accuracy={metrics['val_accuracy']:.4f} "
            f"val_macro_f1={metrics['val_macro_f1']:.4f} "
            f"family_val_accuracy={row.get('family_val_accuracy', metrics['val_accuracy']):.4f} "
            f"family_val_macro_f1={row.get('family_val_macro_f1', metrics['val_macro_f1']):.4f}"
        )
        if row[score_key] > best_f1:
            best_f1 = row[score_key]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            if args.target == "model":
                import json

                (best_dir / "label_to_id.json").write_text(json.dumps(label_to_id, ensure_ascii=False, indent=2), encoding="utf-8")
                (best_dir / "id_to_family.json").write_text(
                    json.dumps({str(k): v for k, v in id_to_family.items()}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            print(f"best family model saved to {best_dir}")

    log_name = "family_model_train_log.csv" if args.target == "model" else "family_train_log.csv"
    pd.DataFrame(history).to_csv(logs_dir / log_name, index=False)


if __name__ == "__main__":
    main()
