from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from utils import ensure_dir, project_root, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a chunk-voting TF-IDF family/model classifier.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", choices=["family", "model"], default="model")
    parser.add_argument("--chunk_chars", type=int, default=2200)
    parser.add_argument("--c", type=float, default=1.2)
    parser.add_argument("--train_full", action="store_true")
    return parser.parse_args()


def load_data(path: Path) -> tuple[list[str], list[int], list[str], dict[str, int]]:
    records = read_jsonl(path)
    texts: list[str] = []
    families: list[int] = []
    models: list[str] = []
    model_to_family: dict[str, int] = {}
    for row in records:
        if int(row.get("label", -1)) != 1:
            continue
        text = str(row["text"])
        family = int(row["family"])
        model = str(row["model"])
        texts.append(text)
        families.append(family)
        models.append(model)
        model_to_family[model] = family
    return texts, families, models, model_to_family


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


def expand_chunks(texts: list[str], labels: list[object], chunk_chars: int) -> tuple[list[str], list[object]]:
    chunk_texts: list[str] = []
    chunk_labels: list[object] = []
    for text, label in zip(texts, labels):
        chunks = make_chunks(text, chunk_chars)
        chunk_texts.extend(chunks)
        chunk_labels.extend([label] * len(chunks))
    return chunk_texts, chunk_labels


def build_pipeline(c_value: float) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 6),
                    min_df=2,
                    max_features=450_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=(1, 3),
                    min_df=2,
                    max_features=450_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    classifier = LinearSVC(C=c_value, class_weight="balanced", dual="auto", random_state=42)
    return Pipeline([("features", features), ("classifier", classifier)])


def predict_by_chunks(pipeline: Pipeline, texts: list[str], chunk_chars: int) -> list[object]:
    classes = pipeline.named_steps["classifier"].classes_
    preds: list[object] = []
    for text in texts:
        chunks = make_chunks(text, chunk_chars)
        if hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(chunks)
            scores = np.asarray(scores)
            if scores.ndim == 1:
                pred_idx = int(scores.mean() > 0)
            else:
                pred_idx = int(scores.mean(axis=0).argmax())
            preds.append(classes[pred_idx])
        else:
            chunk_preds = pipeline.predict(chunks).tolist()
            preds.append(max(set(chunk_preds), key=chunk_preds.count))
    return preds


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")

    texts, families, models, model_to_family = load_data(root / args.train_file)
    stratify_labels = models if args.target == "model" else families
    train_x, val_x, train_family, val_family, train_model, val_model = train_test_split(
        texts,
        families,
        models,
        test_size=0.2,
        random_state=args.seed,
        stratify=stratify_labels,
    )
    train_y = train_model if args.target == "model" else train_family
    chunk_train_x, chunk_train_y = expand_chunks(train_x, train_y, args.chunk_chars)
    print(f"text train size={len(train_x)}, chunk train size={len(chunk_train_x)}, val size={len(val_x)}")

    pipeline = build_pipeline(args.c)
    pipeline.fit(chunk_train_x, chunk_train_y)
    raw_pred = predict_by_chunks(pipeline, val_x, args.chunk_chars)
    if args.target == "model":
        pred_family = [model_to_family[str(label)] for label in raw_pred]
        model_accuracy = accuracy_score(val_model, raw_pred)
    else:
        pred_family = [int(label) for label in raw_pred]
        model_accuracy = None

    accuracy = accuracy_score(val_family, pred_family)
    macro_f1 = f1_score(val_family, pred_family, average="macro")
    report = classification_report(val_family, pred_family, digits=4)
    print(f"family_accuracy={accuracy:.4f}")
    print(f"family_macro_f1={macro_f1:.4f}")
    if model_accuracy is not None:
        print(f"model_accuracy={model_accuracy:.4f}")
    print(report)

    best_pipeline = pipeline
    if args.train_full:
        full_y = models if args.target == "model" else families
        full_chunk_x, full_chunk_y = expand_chunks(texts, full_y, args.chunk_chars)
        print(f"refitting on all family texts: chunks={len(full_chunk_x)}")
        best_pipeline = build_pipeline(args.c)
        best_pipeline.fit(full_chunk_x, full_chunk_y)

    package = {
        "task": f"{args.target}_chunk",
        "pipeline": best_pipeline,
        "model_to_family": model_to_family,
        "chunk_chars": args.chunk_chars,
        "validation": {
            "family_accuracy": accuracy,
            "family_macro_f1": macro_f1,
            "model_accuracy": model_accuracy,
            "train_size": len(train_x),
            "chunk_train_size": len(chunk_train_x),
            "val_size": len(val_x),
        },
    }
    model_path = output_dir / f"family_{args.target}_chunk_best.pkl"
    with model_path.open("wb") as f:
        pickle.dump(package, f)

    pd.DataFrame([package["validation"]]).to_csv(logs_dir / f"family_{args.target}_chunk_metrics.csv", index=False)
    (logs_dir / f"family_{args.target}_chunk_report.txt").write_text(report, encoding="utf-8")
    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
