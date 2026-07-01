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


PRESETS = {
    "balanced": {
        "char_range": (3, 6),
        "char_features": 700_000,
        "word_range": (1, 2),
        "word_features": 500_000,
    },
    "wide_word": {
        "char_range": (3, 6),
        "char_features": 700_000,
        "word_range": (1, 3),
        "word_features": 700_000,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a local TF-IDF detector for labels 0/1/2.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    parser.add_argument("--c_values", nargs="*", type=float, default=[0.8, 1.2, 1.8])
    parser.add_argument("--train_full", action="store_true")
    return parser.parse_args()


def load_data(path: Path) -> tuple[list[str], list[int]]:
    records = read_jsonl(path)
    return [str(row["text"]) for row in records], [int(row["label"]) for row in records]


def build_pipeline(config: dict[str, object], c_value: float) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=config["char_range"],
                    min_df=2,
                    max_features=config["char_features"],
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=config["word_range"],
                    min_df=2,
                    max_features=config["word_features"],
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    classifier = LinearSVC(C=c_value, class_weight="balanced", dual="auto", random_state=42)
    return Pipeline([("features", features), ("classifier", classifier)])


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")
    config = PRESETS[args.preset]

    texts, labels = load_data(root / args.train_file)
    train_x, val_x, train_y, val_y = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )

    rows: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    for c_value in args.c_values:
        print(f"training detector preset={args.preset}, C={c_value}")
        pipeline = build_pipeline(config, c_value)
        pipeline.fit(train_x, train_y)
        pred = pipeline.predict(val_x)
        accuracy = accuracy_score(val_y, pred)
        macro_f1 = f1_score(val_y, pred, average="macro")
        report = classification_report(val_y, pred, digits=4)
        print(f"val_accuracy={accuracy:.4f}, val_macro_f1={macro_f1:.4f}")
        row = {
            "preset": args.preset,
            "c": c_value,
            "val_accuracy": accuracy,
            "val_macro_f1": macro_f1,
            "train_size": len(train_x),
            "val_size": len(val_x),
        }
        rows.append(row)
        if best is None or macro_f1 > float(best["val_macro_f1"]):
            best = {**row, "pipeline": pipeline, "report": report}

    assert best is not None
    best_pipeline = best["pipeline"]
    if args.train_full:
        print("refitting best detector on all training rows")
        best_pipeline = build_pipeline(config, float(best["c"]))
        best_pipeline.fit(texts, labels)

    package = {
        "pipeline": best_pipeline,
        "preset": args.preset,
        "best_c": best["c"],
        "validation": {k: v for k, v in best.items() if k not in {"pipeline", "report"}},
    }
    model_path = output_dir / f"detect_tfidf_{args.preset}_best.pkl"
    with model_path.open("wb") as f:
        pickle.dump(package, f)

    metrics_path = logs_dir / f"detect_tfidf_{args.preset}_search.csv"
    report_path = logs_dir / f"detect_tfidf_{args.preset}_best_report.txt"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    report_path.write_text(str(best["report"]), encoding="utf-8")
    print(f"best_val_accuracy={best['val_accuracy']:.4f}")
    print(f"best_val_macro_f1={best['val_macro_f1']:.4f}")
    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
