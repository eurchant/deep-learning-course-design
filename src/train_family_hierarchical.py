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

from train_family_chunk import make_chunks, predict_by_chunks
from utils import ensure_dir, project_root, read_jsonl


HARD_FAMILIES = {0, 1, 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a hierarchical family model with a specialist for families 0/1/2.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--base_model", default="outputs/family_model_chunk_best.pkl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk_chars", type=int, default=2200)
    parser.add_argument("--c", type=float, default=1.5)
    parser.add_argument("--target", choices=["family", "model"], default="model")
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


def expand_chunks(texts: list[str], labels: list[object], chunk_chars: int) -> tuple[list[str], list[object]]:
    chunk_texts: list[str] = []
    chunk_labels: list[object] = []
    for text, label in zip(texts, labels):
        chunks = make_chunks(text, chunk_chars)
        chunk_texts.extend(chunks)
        chunk_labels.extend([label] * len(chunks))
    return chunk_texts, chunk_labels


def build_specialist(c_value: float) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 7),
                    min_df=2,
                    max_features=650_000,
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


def labels_to_family(labels: list[object], target: str, model_to_family: dict[str, int]) -> list[int]:
    if target == "model":
        return [int(model_to_family[str(label)]) for label in labels]
    return [int(label) for label in labels]


def predict_specialist_by_chunks(pipeline: Pipeline, texts: list[str], chunk_chars: int) -> list[object]:
    classes = pipeline.named_steps["classifier"].classes_
    preds: list[object] = []
    for text in texts:
        chunks = make_chunks(text, chunk_chars)
        scores = np.asarray(pipeline.decision_function(chunks))
        if scores.ndim == 1:
            pred_idx = int(scores.mean() > 0)
        else:
            pred_idx = int(scores.mean(axis=0).argmax())
        preds.append(classes[pred_idx])
    return preds


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")

    texts, families, models, model_to_family = load_data(root / args.train_file)
    train_x, val_x, train_family, val_family, train_model, val_model = train_test_split(
        texts,
        families,
        models,
        test_size=0.2,
        random_state=args.seed,
        stratify=models,
    )

    with (root / args.base_model).open("rb") as f:
        base_package = pickle.load(f)
    base_pipeline = base_package["pipeline"]
    base_chunk_chars = int(base_package.get("chunk_chars", args.chunk_chars))
    base_raw = predict_by_chunks(base_pipeline, val_x, base_chunk_chars)
    base_family = labels_to_family(base_raw, "model", model_to_family)

    hard_train = [idx for idx, fam in enumerate(train_family) if fam in HARD_FAMILIES]
    hard_train_x = [train_x[idx] for idx in hard_train]
    hard_train_y = [train_model[idx] if args.target == "model" else train_family[idx] for idx in hard_train]
    chunk_train_x, chunk_train_y = expand_chunks(hard_train_x, hard_train_y, args.chunk_chars)
    print(f"hard train texts={len(hard_train_x)}, chunks={len(chunk_train_x)}")

    specialist = build_specialist(args.c)
    specialist.fit(chunk_train_x, chunk_train_y)

    override_indices = [idx for idx, fam in enumerate(base_family) if fam in HARD_FAMILIES]
    final_family = list(base_family)
    if override_indices:
        override_texts = [val_x[idx] for idx in override_indices]
        specialist_raw = predict_specialist_by_chunks(specialist, override_texts, args.chunk_chars)
        specialist_family = labels_to_family(specialist_raw, args.target, model_to_family)
        for idx, fam in zip(override_indices, specialist_family):
            final_family[idx] = fam

    base_acc = accuracy_score(val_family, base_family)
    base_f1 = f1_score(val_family, base_family, average="macro")
    final_acc = accuracy_score(val_family, final_family)
    final_f1 = f1_score(val_family, final_family, average="macro")
    report = classification_report(val_family, final_family, digits=4)
    print(f"base_family_accuracy={base_acc:.4f}, base_family_macro_f1={base_f1:.4f}")
    print(f"hier_family_accuracy={final_acc:.4f}, hier_family_macro_f1={final_f1:.4f}")
    print(report)

    if args.train_full:
        hard_full = [idx for idx, fam in enumerate(families) if fam in HARD_FAMILIES]
        hard_full_x = [texts[idx] for idx in hard_full]
        hard_full_y = [models[idx] if args.target == "model" else families[idx] for idx in hard_full]
        full_chunk_x, full_chunk_y = expand_chunks(hard_full_x, hard_full_y, args.chunk_chars)
        print(f"refitting specialist on all hard-family texts: chunks={len(full_chunk_x)}")
        specialist = build_specialist(args.c)
        specialist.fit(full_chunk_x, full_chunk_y)

    package = {
        "task": f"hier_{args.target}",
        "base_model": str(args.base_model),
        "base_package": base_package,
        "specialist": specialist,
        "specialist_target": args.target,
        "model_to_family": model_to_family,
        "hard_families": sorted(HARD_FAMILIES),
        "chunk_chars": args.chunk_chars,
        "validation": {
            "base_family_accuracy": base_acc,
            "base_family_macro_f1": base_f1,
            "hier_family_accuracy": final_acc,
            "hier_family_macro_f1": final_f1,
            "override_val_size": len(override_indices),
        },
    }
    model_path = output_dir / "family_hierarchical_best.pkl"
    with model_path.open("wb") as f:
        pickle.dump(package, f)
    pd.DataFrame([package["validation"]]).to_csv(logs_dir / "family_hierarchical_metrics.csv", index=False)
    (logs_dir / "family_hierarchical_report.txt").write_text(report, encoding="utf-8")
    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
