from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from utils import ensure_dir, project_root, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a local TF-IDF baseline for family attribution.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_type", choices=["logreg", "svm"], default="svm")
    return parser.parse_args()


def load_family_data(path: Path) -> tuple[list[str], list[int]]:
    records = read_jsonl(path)
    texts: list[str] = []
    labels: list[int] = []
    for row in records:
        if int(row.get("label", -1)) == 1 and "family" in row:
            texts.append(str(row["text"]))
            labels.append(int(row["family"]))
    return texts, labels


def build_pipeline(model_type: str) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 6),
                    min_df=2,
                    max_features=500_000,
                    sublinear_tf=True,
                    dtype="float32",
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=300_000,
                    sublinear_tf=True,
                    dtype="float32",
                ),
            ),
        ]
    )
    if model_type == "svm":
        classifier = LinearSVC(C=1.5, class_weight="balanced", dual="auto", random_state=42)
    else:
        classifier = LogisticRegression(
            C=4.0,
            class_weight="balanced",
            max_iter=2000,
            n_jobs=-1,
            solver="saga",
            random_state=42,
        )
    return Pipeline([("features", features), ("classifier", classifier)])


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")

    texts, labels = load_family_data(root / args.train_file)
    train_x, val_x, train_y, val_y = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )
    print(f"family tfidf train size={len(train_x)}, val size={len(val_x)}")

    pipeline = build_pipeline(args.model_type)
    pipeline.fit(train_x, train_y)
    pred = pipeline.predict(val_x)

    accuracy = accuracy_score(val_y, pred)
    macro_f1 = f1_score(val_y, pred, average="macro")
    print(f"val_accuracy={accuracy:.4f}")
    print(f"val_macro_f1={macro_f1:.4f}")
    report = classification_report(val_y, pred, digits=4)
    print(report)

    model_path = output_dir / f"family_tfidf_{args.model_type}.pkl"
    with model_path.open("wb") as f:
        pickle.dump(pipeline, f)
    print(f"saved model to {model_path}")

    pd.DataFrame(
        [
            {
                "model_type": args.model_type,
                "val_accuracy": accuracy,
                "val_macro_f1": macro_f1,
                "train_size": len(train_x),
                "val_size": len(val_x),
            }
        ]
    ).to_csv(logs_dir / f"family_tfidf_{args.model_type}_metrics.csv", index=False)
    (logs_dir / f"family_tfidf_{args.model_type}_report.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
