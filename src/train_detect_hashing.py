from __future__ import annotations

import argparse
import pickle

import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import SGDClassifier

from utils import ensure_dir, project_root, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fast hashing detector for labels 0/1/2.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha_values", nargs="*", type=float, default=[1e-5, 3e-5, 1e-4])
    parser.add_argument("--n_features", type=int, default=1048576)
    parser.add_argument("--train_full", action="store_true")
    return parser.parse_args()


def load_data(path):
    records = read_jsonl(path)
    return [str(row["text"]) for row in records], [int(row["label"]) for row in records]


def build_pipeline(alpha: float, n_features: int) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "char",
                HashingVectorizer(
                    analyzer="char",
                    ngram_range=(3, 6),
                    n_features=n_features,
                    alternate_sign=False,
                    norm="l2",
                    lowercase=False,
                ),
            ),
            (
                "word",
                HashingVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=(1, 2),
                    n_features=n_features // 2,
                    alternate_sign=False,
                    norm="l2",
                    lowercase=True,
                ),
            ),
        ]
    )
    classifier = SGDClassifier(
        loss="modified_huber",
        alpha=alpha,
        max_iter=20,
        tol=1e-4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")
    texts, labels = load_data(root / args.train_file)
    train_x, val_x, train_y, val_y = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )

    rows = []
    best = None
    for alpha in args.alpha_values:
        print(f"training hashing detector alpha={alpha}")
        pipeline = build_pipeline(alpha, args.n_features)
        pipeline.fit(train_x, train_y)
        pred = pipeline.predict(val_x)
        accuracy = accuracy_score(val_y, pred)
        macro_f1 = f1_score(val_y, pred, average="macro")
        report = classification_report(val_y, pred, digits=4)
        print(f"val_accuracy={accuracy:.4f}, val_macro_f1={macro_f1:.4f}")
        row = {
            "alpha": alpha,
            "n_features": args.n_features,
            "val_accuracy": accuracy,
            "val_macro_f1": macro_f1,
            "train_size": len(train_x),
            "val_size": len(val_x),
        }
        rows.append(row)
        if best is None or macro_f1 > best["val_macro_f1"]:
            best = {**row, "pipeline": pipeline, "report": report}

    assert best is not None
    best_pipeline = best["pipeline"]
    if args.train_full:
        print("refitting best hashing detector on all training rows")
        best_pipeline = build_pipeline(float(best["alpha"]), int(best["n_features"]))
        best_pipeline.fit(texts, labels)

    package = {
        "pipeline": best_pipeline,
        "validation": {k: v for k, v in best.items() if k not in {"pipeline", "report"}},
    }
    model_path = output_dir / "detect_hashing_best.pkl"
    with model_path.open("wb") as f:
        pickle.dump(package, f)
    pd.DataFrame(rows).to_csv(logs_dir / "detect_hashing_search.csv", index=False)
    (logs_dir / "detect_hashing_best_report.txt").write_text(str(best["report"]), encoding="utf-8")
    print(f"best_val_accuracy={best['val_accuracy']:.4f}")
    print(f"best_val_macro_f1={best['val_macro_f1']:.4f}")
    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
