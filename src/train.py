from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from config import TrainConfig
from dataset import TextJsonlDataset
from utils import ensure_dir, generate_label_profile, get_device, project_root, read_jsonl, set_seed


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a RoBERTa/BERT baseline for AIGC text detection.")
    parser.add_argument("--model_name", default="hfl/chinese-roberta-wwm-ext")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()
    cfg = TrainConfig(
        model_name=args.model_name,
        train_file=args.train_file,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        output_dir=args.output_dir,
        seed=args.seed,
        val_size=args.val_size,
    )
    cfg.weight_decay = args.weight_decay
    cfg.warmup_ratio = args.warmup_ratio
    cfg.num_workers = args.num_workers
    return cfg


def run_one_epoch(model, dataloader, optimizer, scheduler, scaler, device, use_fp16: bool) -> float:
    model.train()
    losses: list[float] = []
    progress = tqdm(dataloader, desc="train", leave=False)
    for batch in progress:
        batch = {k: v.to(device) for k, v in batch.items()}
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
        progress.set_postfix(train_loss=f"{np.mean(losses):.4f}")
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate(model, dataloader, device, use_fp16: bool) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    preds: list[int] = []
    labels: list[int] = []
    for batch in tqdm(dataloader, desc="valid", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.cuda.amp.autocast(enabled=use_fp16):
            outputs = model(**batch)
        losses.append(outputs.loss.item())
        logits = outputs.logits.detach().cpu().numpy()
        preds.extend(np.argmax(logits, axis=1).tolist())
        labels.extend(batch["labels"].detach().cpu().numpy().tolist())
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_accuracy": accuracy_score(labels, preds),
        "val_macro_f1": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    cfg = parse_args()
    root = project_root()
    train_path = root / cfg.train_file
    output_dir = ensure_dir(root / cfg.output_dir)
    best_model_dir = ensure_dir(output_dir / "best_model")
    logs_dir = ensure_dir(output_dir / "logs")
    ensure_dir(output_dir / "figures")
    docs_dir = ensure_dir(root / "docs")

    set_seed(cfg.seed)
    device = get_device()
    use_fp16 = device.type == "cuda"
    print(f"fp16 mixed precision: {use_fp16}")

    records = read_jsonl(train_path)
    generate_label_profile(train_path, docs_dir / "label_profile.md")
    print(f"label profile saved to {docs_dir / 'label_profile.md'}")

    labels = [int(item["label"]) for item in records]
    label_counts = Counter(labels)
    if sorted(label_counts.keys()) != [0, 1, 2]:
        print(f"Warning: detected labels are {sorted(label_counts.keys())}, but num_labels is fixed to 3.")

    train_records, val_records = train_test_split(
        records,
        test_size=cfg.val_size,
        random_state=cfg.seed,
        stratify=labels,
    )
    print(f"train size={len(train_records)}, val size={len(val_records)}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=cfg.num_labels).to(device)

    train_dataset = TextJsonlDataset(train_records, tokenizer, max_length=cfg.max_length, has_label=True)
    val_dataset = TextJsonlDataset(val_records, tokenizer, max_length=cfg.max_length, has_label=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=use_fp16,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=use_fp16,
    )

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = len(train_loader) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    history: list[dict[str, float]] = []
    best_f1 = -1.0
    for epoch in range(1, cfg.epochs + 1):
        train_loss = run_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, use_fp16)
        metrics = evaluate(model, val_loader, device, use_fp16)
        row = {"epoch": epoch, "train_loss": train_loss, **metrics}
        history.append(row)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_accuracy={metrics['val_accuracy']:.4f} "
            f"val_macro_f1={metrics['val_macro_f1']:.4f}"
        )
        if metrics["val_macro_f1"] > best_f1:
            best_f1 = metrics["val_macro_f1"]
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)
            print(f"best model saved to {best_model_dir}")

    pd.DataFrame(history).to_csv(logs_dir / "train_log.csv", index=False)
    print(f"train log saved to {logs_dir / 'train_log.csv'}")


if __name__ == "__main__":
    main()
