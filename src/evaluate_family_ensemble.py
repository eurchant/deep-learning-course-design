from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from train_family_advanced import load_data
from utils import project_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate local family model voting on the shared validation split.")
    parser.add_argument("--train_file", default="train+testA/train.jsonl")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--output", default="outputs/logs/family_ensemble_report.txt")
    return parser.parse_args()


def load_package(path: Path):
    with path.open("rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "pipeline" in obj:
        return obj
    return {"task": "family", "pipeline": obj, "model_to_family": {}}


def to_family(package, raw_preds: list[object]) -> list[int]:
    if package.get("task") == "model":
        model_to_family = package["model_to_family"]
        return [int(model_to_family[str(label)]) for label in raw_preds]
    return [int(label) for label in raw_preds]


def main() -> None:
    args = parse_args()
    root = project_root()
    texts, families, models, _ = load_data(root / args.train_file)
    _, val_x, _, val_family, _, _ = train_test_split(
        texts,
        families,
        models,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=models,
    )

    all_preds: list[list[int]] = []
    lines: list[str] = []
    rows: list[dict[str, object]] = []
    for model_arg in args.models:
        package = load_package(root / model_arg)
        raw_preds = package["pipeline"].predict(val_x).tolist()
        pred = to_family(package, raw_preds)
        all_preds.append(pred)
        acc = accuracy_score(val_family, pred)
        f1 = f1_score(val_family, pred, average="macro")
        rows.append({"model": model_arg, "accuracy": acc, "macro_f1": f1})
        lines.append(f"{model_arg}: accuracy={acc:.4f}, macro_f1={f1:.4f}")

    voted: list[int] = []
    for idx in range(len(val_x)):
        counts: dict[int, int] = {}
        for pred in all_preds:
            counts[pred[idx]] = counts.get(pred[idx], 0) + 1
        # Tie-break by the last model, so place the strongest model last in --models.
        best = max(counts.items(), key=lambda item: (item[1], all_preds[-1][idx] == item[0]))[0]
        voted.append(best)

    acc = accuracy_score(val_family, voted)
    f1 = f1_score(val_family, voted, average="macro")
    rows.append({"model": "majority_vote", "accuracy": acc, "macro_f1": f1})
    lines.append(f"majority_vote: accuracy={acc:.4f}, macro_f1={f1:.4f}")
    lines.append("")
    lines.append(classification_report(val_family, voted, digits=4))

    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output.with_suffix(".csv"), index=False)
    print("\n".join(lines))
    print(f"saved ensemble report to {output}")


if __name__ == "__main__":
    main()
