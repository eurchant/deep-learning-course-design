from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_device() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"CUDA available: {name}")
        return torch.device("cuda")
    print("CUDA not available, using CPU.")
    return torch.device("cpu")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def generate_label_profile(train_file: str | Path, output_file: str | Path) -> None:
    train_file = Path(train_file)
    output_file = Path(output_file)
    ensure_dir(output_file.parent)
    df = pd.read_json(train_file, lines=True)
    lines: list[str] = ["# label_profile", ""]
    lines.append("## 标签分布")
    for label, count in df["label"].value_counts(dropna=False).sort_index().items():
        lines.append(f"- label {label}: {count}")
    lines.append("")

    rows = []
    for label, group in df.groupby("label", dropna=False):
        row = {"label": label, "样本数": len(group)}
        for field in ["family", "model", "method"]:
            row[f"{field}_非空数量"] = int(group[field].notna().sum()) if field in group.columns else 0
        rows.append(row)

    profile_df = pd.DataFrame(rows).sort_values("label")
    headers = list(profile_df.columns)
    lines.append("## 按 label 统计 family/model/method 非空数量")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in profile_df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    lines.append("")

    lines.append("## 基于字段缺失模式的初步分析")
    lines.append("- 只能根据本地字段非空情况做初步观察，不能替代官方标签说明。")
    for _, row in profile_df.iterrows():
        label = row["label"]
        family_count = row["family_非空数量"]
        model_count = row["model_非空数量"]
        method_count = row["method_非空数量"]
        if family_count == 0 and model_count == 0 and method_count == 0:
            guess = "可能更接近纯人类撰写，但需要人工确认。"
        elif family_count > 0 and model_count > 0 and method_count == 0:
            guess = "可能更接近纯机器生成，因为存在 family/model 信息，但需要人工确认。"
        elif method_count > 0:
            guess = "可能更接近人机协作或混合生成，因为存在 method 信息，但需要人工确认。"
        else:
            guess = "字段模式不充分，需要人工确认。"
        lines.append(
            f"- label {label}: family非空={family_count}, model非空={model_count}, "
            f"method非空={method_count}；{guess}"
        )
    lines.append("")
    lines.append("## 注意")
    lines.append("- 训练和预测代码均使用原始 label 编号，不会强行修改标签含义。")
    lines.append("- 最终标签解释必须以官方赛题说明或提交说明为准。")
    output_file.write_text("\n".join(lines), encoding="utf-8")
