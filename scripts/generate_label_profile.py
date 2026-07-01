#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from utils import generate_label_profile  # noqa: E402

TRAIN_FILE = ROOT / "train+testA" / "train.jsonl"
OUTPUT_FILE = ROOT / "docs" / "label_profile.md"


if __name__ == "__main__":
    generate_label_profile(TRAIN_FILE, OUTPUT_FILE)
    print(f"label profile saved to {OUTPUT_FILE}")
