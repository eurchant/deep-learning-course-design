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

from train_family_chunk import expand_chunks, load_data, make_chunks
from utils import ensure_dir, project_root


HARD_FAMILIES = {0, 1, 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a leak-free hard-family specialist for family attribution.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base_chunk_chars", type=int, default=2200)
    parser.add_argument("--base_c", type=float, default=1.2)
    parser.add_argument("--specialist_chunk_chars", nargs="*", type=int, default=[1200, 1800, 2400, 3200])
    parser.add_argument("--specialist_c", nargs="*", type=float, default=[0.6, 1.0, 1.5, 2.2, 3.0])
    parser.add_argument("--target", choices=["family", "model"], default="model")
    parser.add_argument("--quick", action="store_true", help="Use smaller TF-IDF spaces for faster validation search.")
    parser.add_argument("--train_full", action="store_true")
    return parser.parse_args()


def build_base_pipeline(c_value: float, quick: bool = False) -> Pipeline:
    char_range = (3, 5) if quick else (3, 6)
    word_range = (1, 2) if quick else (1, 3)
    char_features = 220_000 if quick else 450_000
    word_features = 180_000 if quick else 450_000
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=char_range,
                    min_df=2,
                    max_features=char_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=word_range,
                    min_df=2,
                    max_features=word_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    classifier = LinearSVC(C=c_value, class_weight="balanced", dual="auto", random_state=42)
    return Pipeline([("features", features), ("classifier", classifier)])


def build_specialist(c_value: float, quick: bool = False) -> Pipeline:
    char_range = (2, 6) if quick else (2, 8)
    word_range = (1, 3) if quick else (1, 4)
    char_features = 260_000 if quick else 800_000
    word_features = 220_000 if quick else 600_000
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=char_range,
                    min_df=2,
                    max_features=char_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b\w+\b",
                    ngram_range=word_range,
                    min_df=2,
                    max_features=word_features,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    classifier = LinearSVC(C=c_value, class_weight="balanced", dual="auto", random_state=42)
    return Pipeline([("features", features), ("classifier", classifier)])


def predict_chunk_raw(pipeline: Pipeline, texts: list[str], chunk_chars: int) -> list[object]:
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


def to_family(labels: list[object], target: str, model_to_family: dict[str, int]) -> list[int]:
    if target == "model":
        return [int(model_to_family[str(label)]) for label in labels]
    return [int(label) for label in labels]


def apply_specialist(
    base_family: list[int],
    specialist: Pipeline,
    texts: list[str],
    model_to_family: dict[str, int],
    target: str,
    chunk_chars: int,
) -> list[int]:
    final = list(base_family)
    override_indices = [idx for idx, family in enumerate(base_family) if family in HARD_FAMILIES]
    if not override_indices:
        return final
    override_texts = [texts[idx] for idx in override_indices]
    raw = predict_chunk_raw(specialist, override_texts, chunk_chars)
    pred_family = to_family(raw, target, model_to_family)
    for idx, family in zip(override_indices, pred_family):
        final[idx] = int(family)
    return final


def train_base(texts: list[str], labels: list[object], chunk_chars: int, c_value: float, quick: bool) -> Pipeline:
    chunk_x, chunk_y = expand_chunks(texts, labels, chunk_chars)
    pipeline = build_base_pipeline(c_value, quick=quick)
    pipeline.fit(chunk_x, chunk_y)
    return pipeline


def train_specialist(
    texts: list[str],
    families: list[int],
    models: list[str],
    target: str,
    chunk_chars: int,
    c_value: float,
    quick: bool,
) -> Pipeline:
    hard_indices = [idx for idx, family in enumerate(families) if family in HARD_FAMILIES]
    hard_x = [texts[idx] for idx in hard_indices]
    hard_y = [models[idx] if target == "model" else families[idx] for idx in hard_indices]
    chunk_x, chunk_y = expand_chunks(hard_x, hard_y, chunk_chars)
    pipeline = build_specialist(c_value, quick=quick)
    pipeline.fit(chunk_x, chunk_y)
    return pipeline


def main() -> None:
    args = parse_args()
    root = project_root()
    output_dir = ensure_dir(root / args.output_dir)
    logs_dir = ensure_dir(output_dir / "logs")

    texts, families, models, model_to_family = load_data(root / args.train_file)
    train_x, val_x, train_family, val_family, train_model, _ = train_test_split(
        texts,
        families,
        models,
        test_size=0.2,
        random_state=args.seed,
        stratify=models,
    )

    base_y = train_model
    print(f"training leak-free base chunk model: texts={len(train_x)}")
    base = train_base(train_x, base_y, args.base_chunk_chars, args.base_c, args.quick)
    base_raw = predict_chunk_raw(base, val_x, args.base_chunk_chars)
    base_family = to_family(base_raw, "model", model_to_family)
    base_acc = accuracy_score(val_family, base_family)
    base_f1 = f1_score(val_family, base_family, average="macro")
    print(f"base_accuracy={base_acc:.4f}, base_macro_f1={base_f1:.4f}")

    rows: list[dict[str, object]] = []
    best: dict[str, object] | None = None
    for chunk_chars in args.specialist_chunk_chars:
        for c_value in args.specialist_c:
            print(f"training specialist target={args.target}, chunk_chars={chunk_chars}, C={c_value}")
            specialist = train_specialist(
                train_x,
                train_family,
                train_model,
                args.target,
                int(chunk_chars),
                float(c_value),
                args.quick,
            )
            pred = apply_specialist(base_family, specialist, val_x, model_to_family, args.target, int(chunk_chars))
            acc = accuracy_score(val_family, pred)
            macro_f1 = f1_score(val_family, pred, average="macro")
            row = {
                "target": args.target,
                "chunk_chars": int(chunk_chars),
                "c": float(c_value),
                "accuracy": acc,
                "macro_f1": macro_f1,
                "base_accuracy": base_acc,
                "base_macro_f1": base_f1,
            }
            rows.append(row)
            print(f"hard_specialist_accuracy={acc:.4f}, hard_specialist_macro_f1={macro_f1:.4f}")
            if best is None or macro_f1 > float(best["macro_f1"]):
                best = {**row, "specialist": specialist, "pred": pred}

    assert best is not None
    report = classification_report(val_family, best["pred"], digits=4)
    print("best hard-specialist setting:")
    print({k: v for k, v in best.items() if k not in {"specialist", "pred"}})
    print(report)

    save_base = base
    save_specialist = best["specialist"]
    if args.train_full:
        print("refitting base and specialist on all family rows")
        save_base = train_base(texts, models, args.base_chunk_chars, args.base_c, args.quick)
        save_specialist = train_specialist(
            texts,
            families,
            models,
            args.target,
            int(best["chunk_chars"]),
            float(best["c"]),
            args.quick,
        )

    package = {
        "task": f"hier_{args.target}",
        "base_package": {
            "task": "model_chunk",
            "pipeline": save_base,
            "model_to_family": model_to_family,
            "chunk_chars": args.base_chunk_chars,
        },
        "specialist": save_specialist,
        "specialist_target": args.target,
        "model_to_family": model_to_family,
        "hard_families": sorted(HARD_FAMILIES),
        "chunk_chars": int(best["chunk_chars"]),
        "validation": {k: v for k, v in best.items() if k not in {"specialist", "pred"}},
        "quick": bool(args.quick),
    }
    model_path = output_dir / "family_hard_specialist_best.pkl"
    with model_path.open("wb") as f:
        pickle.dump(package, f)

    pd.DataFrame(rows).to_csv(logs_dir / "family_hard_specialist_search.csv", index=False)
    (logs_dir / "family_hard_specialist_report.txt").write_text(report, encoding="utf-8")
    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
