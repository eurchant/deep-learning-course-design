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
        "char_features": 500_000,
        "word_range": (1, 2),
        "word_features": 300_000,
        "c_values": [0.8, 1.2, 1.8, 2.5],
    },
    "wide_char": {
        "char_range": (2, 7),
        "char_features": 800_000,
        "word_range": (1, 2),
        "word_features": 300_000,
        "c_values": [0.8, 1.2, 1.8],
    },
    "wide_word": {
        "char_range": (3, 6),
        "char_features": 500_000,
        "word_range": (1, 3),
        "word_features": 500_000,
        "c_values": [0.8, 1.2, 1.8],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search stronger local family attribution models.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    parser.add_argument("--target", choices=["family", "model"], default="family")
    parser.add_argument("--stratify_by", choices=["family", "model"], default=None)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--c_values", nargs="*", type=float, help="Override preset C values.")
    parser.add_argument("--train_full", action="store_true", help="Refit the best setting on all family rows before saving.")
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


def family_metrics(true_family: list[int], pred: list[int]) -> tuple[float, float, str]:
    accuracy = accuracy_score(true_family, pred)
    macro_f1 = f1_score(true_family, pred, average="macro")
    report = classification_report(true_family, pred, digits=4)
    return accuracy, macro_f1, report


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")
    config = PRESETS[args.preset]

    texts, families, models, model_to_family = load_data(root / args.train_file)
    stratify_by = args.stratify_by or args.target
    stratify_labels = models if stratify_by == "model" else families
    train_x, val_x, train_family, val_family, train_model, val_model = train_test_split(
        texts,
        families,
        models,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify_labels,
    )
    train_y = train_model if args.target == "model" else train_family

    rows: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    c_values = args.c_values if args.c_values else config["c_values"]
    for c_value in c_values:
        print(f"training target={args.target}, preset={args.preset}, C={c_value}")
        pipeline = build_pipeline(config, float(c_value))
        pipeline.fit(train_x, train_y)
        raw_pred = pipeline.predict(val_x).tolist()
        if args.target == "model":
            pred_family = [model_to_family[str(label)] for label in raw_pred]
            model_accuracy = accuracy_score(val_model, raw_pred)
        else:
            pred_family = [int(label) for label in raw_pred]
            model_accuracy = None
        accuracy, macro_f1, report = family_metrics(val_family, pred_family)
        print(f"family_accuracy={accuracy:.4f}, family_macro_f1={macro_f1:.4f}")
        if model_accuracy is not None:
            print(f"model_accuracy={model_accuracy:.4f}")
        row = {
            "target": args.target,
            "preset": args.preset,
            "c": c_value,
            "family_accuracy": accuracy,
            "family_macro_f1": macro_f1,
            "model_accuracy": model_accuracy,
            "train_size": len(train_x),
            "val_size": len(val_x),
        }
        rows.append(row)
        if best is None or macro_f1 > float(best["family_macro_f1"]):
            best = {
                **row,
                "pipeline": pipeline,
                "report": report,
            }

    assert best is not None
    best_pipeline = best["pipeline"]
    if args.train_full:
        print("refitting best setting on all family rows before saving")
        full_y = models if args.target == "model" else families
        best_pipeline = build_pipeline(config, float(best["c"]))
        best_pipeline.fit(texts, full_y)

    package = {
        "task": args.target,
        "pipeline": best_pipeline,
        "model_to_family": model_to_family,
        "preset": args.preset,
        "best_c": best["c"],
        "split_seed": args.seed,
        "stratify_by": stratify_by,
        "validation": {k: v for k, v in best.items() if k not in {"pipeline", "report"}},
    }
    model_path = output_dir / f"family_{args.target}_{args.preset}_best.pkl"
    with model_path.open("wb") as f:
        pickle.dump(package, f)

    metrics_path = logs_dir / f"family_{args.target}_{args.preset}_search.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    report_path = logs_dir / f"family_{args.target}_{args.preset}_best_report.txt"
    report_path.write_text(str(best["report"]), encoding="utf-8")

    print(f"best_family_accuracy={best['family_accuracy']:.4f}")
    print(f"best_family_macro_f1={best['family_macro_f1']:.4f}")
    print(f"saved model to {model_path}")
    print(f"saved metrics to {metrics_path}")
    print(f"saved report to {report_path}")


if __name__ == "__main__":
    main()
