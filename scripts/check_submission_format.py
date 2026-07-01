from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    train = read_jsonl(ROOT / "train+testA" / "train.jsonl")
    test = read_jsonl(ROOT / "train+testA" / "test_a_release.jsonl")
    submit = read_jsonl(ROOT / "outputs" / "submit.jsonl")

    print("test_lines", len(test))
    print("submit_lines", len(submit))
    print("submit_first3", submit[:3])
    print("submit_keys", sorted({key for row in submit for key in row}))
    print("submit_label_counts", dict(Counter(row.get("label") for row in submit)))
    print("submit_bad_key_rows", sum(set(row) != {"id", "label"} for row in submit))
    print("submit_id_match_test", [row["id"] for row in submit] == [row["id"] for row in test])

    fields_by_label: dict[int, Counter] = defaultdict(Counter)
    value_counts: dict[tuple[int, str], Counter] = defaultdict(Counter)
    examples: dict[int, dict] = {}
    for row in train:
        label = int(row["label"])
        examples.setdefault(label, row)
        fields_by_label[label].update(row.keys())
        for key in ("family", "model", "method"):
            if key in row:
                value_counts[(label, key)].update([row[key]])

    print("train_examples")
    for label in sorted(examples):
        print(label, examples[label])

    print("fields_by_label")
    for label in sorted(fields_by_label):
        print(label, dict(fields_by_label[label]))

    print("value_counts")
    for key in sorted(value_counts):
        print(key, value_counts[key].most_common())


if __name__ == "__main__":
    main()
