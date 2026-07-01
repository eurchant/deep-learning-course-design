from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset import TextJsonlDataset
from utils import ensure_dir, get_device, project_root, read_jsonl, set_seed, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict labels for test_a_release.jsonl.")
    parser.add_argument("--test_file", default="train+testA/test_a_release.jsonl")
    parser.add_argument("--model_dir", default="outputs_en_roberta512/best_model")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", default="outputs_en_roberta512_predict")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window_mode", choices=["head", "head_tail", "sliding"], default="head")
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--max_windows", type=int, default=4)
    parser.add_argument("--save_logits", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def predict(model, dataloader, device) -> list[int]:
    model.eval()
    preds: list[int] = []
    for batch in tqdm(dataloader, desc="predict"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        preds.extend(outputs.logits.argmax(dim=-1).detach().cpu().tolist())
    return preds


@torch.no_grad()
def predict_windowed(model, records, tokenizer, args, device) -> tuple[list[int], list[list[float]]]:
    model.eval()
    preds: list[int] = []
    logits_rows: list[list[float]] = []
    for record in tqdm(records, desc=f"predict-{args.window_mode}"):
        text = str(record["text"])
        if args.window_mode == "head":
            encoded_list = [
                tokenizer(
                    text,
                    max_length=args.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
            ]
        else:
            char_len = args.max_length * 4
            if args.window_mode == "head_tail":
                chunks = [text[:char_len]]
                tail = text[-char_len:] if len(text) > char_len else text[:char_len]
                if tail != chunks[0]:
                    chunks.append(tail)
            else:
                char_step = max(1, args.stride * 4)
                chunks = [text[start : start + char_len] for start in range(0, max(len(text), 1), char_step)]
                chunks = [chunk for chunk in chunks if chunk][: args.max_windows]
                if not chunks:
                    chunks = [text]
            encoded_list = [
                tokenizer(
                    chunk,
                    max_length=args.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                for chunk in chunks
            ]
        window_logits = []
        for encoded in encoded_list:
            batch = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**batch)
            window_logits.append(outputs.logits.detach().cpu())
        mean_logits = torch.stack(window_logits, dim=0).mean(dim=0).squeeze(0)
        logits_rows.append([float(x) for x in mean_logits.tolist()])
        preds.append(int(mean_logits.argmax(dim=-1).item()))
    return preds, logits_rows


def main() -> None:
    args = parse_args()
    root = project_root()
    set_seed(args.seed)
    device = get_device()
    output_dir = ensure_dir(root / args.output_dir)

    test_records = read_jsonl(root / args.test_file)
    model_dir = root / args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    if args.window_mode == "head":
        dataset = TextJsonlDataset(test_records, tokenizer, max_length=args.max_length, has_label=False)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        pred_labels = predict(model, dataloader, device)
        logits_rows: list[list[float]] = []
    else:
        pred_labels, logits_rows = predict_windowed(model, test_records, tokenizer, args, device)
    submit_records = [
        {"id": record["id"], "label": int(label)}
        for record, label in zip(test_records, pred_labels)
    ]
    write_jsonl(output_dir / "submit.jsonl", submit_records)

    preview_rows = []
    for record, label in zip(test_records[:100], pred_labels[:100]):
        preview_rows.append(
            {
                "id": record["id"],
                "text": str(record["text"])[:80],
                "pred_label": int(label),
            }
        )
    pd.DataFrame(preview_rows).to_csv(output_dir / "predict_preview.csv", index=False, encoding="utf-8-sig")
    (output_dir / "submit_label_only.txt").write_text(
        "\n".join(str(int(label)) for label in pred_labels) + "\n",
        encoding="utf-8",
    )
    if args.save_logits and logits_rows:
        pd.DataFrame(logits_rows, columns=["logit_0", "logit_1", "logit_2"]).to_csv(
            output_dir / "predict_logits.csv",
            index=False,
        )
    print(f"submit saved to {output_dir / 'submit.jsonl'}")
    print(f"preview saved to {output_dir / 'predict_preview.csv'}")
    print(f"label-only txt saved to {output_dir / 'submit_label_only.txt'}")


if __name__ == "__main__":
    main()
