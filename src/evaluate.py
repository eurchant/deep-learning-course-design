from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TextJsonlDataset
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate best_model on the stratified validation split.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--model_dir", default="outputs_en_roberta512/best_model")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default="outputs_en_roberta512_eval")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def predict_validation(model, dataloader, device) -> tuple[list[int], list[int], list[float]]:
    model.eval()
    labels: list[int] = []
    preds: list[int] = []
    losses: list[float] = []
    for batch in tqdm(dataloader, desc="evaluate"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        losses.append(outputs.loss.item())
        logits = outputs.logits.detach().cpu().numpy()
        preds.extend(np.argmax(logits, axis=1).tolist())
        labels.extend(batch["labels"].detach().cpu().numpy().tolist())
    return labels, preds, losses


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    device = get_device()
    output_dir = ensure_dir(root / args.output_dir)
    figures_dir = ensure_dir(output_dir / "figures")

    records = read_jsonl(root / args.train_file)
    labels_for_split = [int(item["label"]) for item in records]
    _, val_records = train_test_split(
        records,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels_for_split,
    )

    model_dir = root / args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    dataset = TextJsonlDataset(val_records, tokenizer, max_length=args.max_length, has_label=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    y_true, y_pred, losses = predict_validation(model, dataloader, device)
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"val_loss={float(np.mean(losses)):.4f}")
    print(f"accuracy={accuracy:.4f}")
    print(f"macro_f1={macro_f1:.4f}")
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    print(report)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    labels = [0, 1, 2]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    ax.set_title("Validation Confusion Matrix")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"confusion matrix saved to {figures_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
