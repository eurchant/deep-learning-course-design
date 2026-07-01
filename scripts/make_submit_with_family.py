from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "submit_detection_only.jsonl"
OUTPUT = ROOT / "outputs" / "submit.jsonl"


def main() -> None:
    original_submit = ROOT / "outputs" / "submit.jsonl"
    if original_submit.exists() and not INPUT.exists():
        INPUT.write_text(original_submit.read_text(encoding="utf-8"), encoding="utf-8")

    rows: list[dict] = []
    with INPUT.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            label = int(row["label"])
            # Official submit.jsonl format requires family on every row.
            # family=-1 is required when the predicted label is not pure machine
            # generated. This project has not trained a family classifier, so
            # label=1 rows use family=0 as a format-valid fallback.
            family = 0 if label == 1 else -1
            rows.append({"id": row["id"], "label": label, "family": family})

    with OUTPUT.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"saved {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
