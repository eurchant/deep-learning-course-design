#!/usr/bin/env python3
"""Inspect CCKS2026 task data files and write a schema report.

This script is intentionally read-only for original data files. It scans the
project root plus common data folders, samples structured text files, infers
train/validation/test/submission roles, and writes data_schema_report.md.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "data_schema_report.md"
SCAN_DIRS = [ROOT, ROOT / "data", ROOT / "train+testA"]
DATA_SUFFIXES = {
    ".json",
    ".jsonl",
    ".csv",
    ".txt",
    ".md",
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".xlsx",
    ".xls",
}


@dataclass
class FileInfo:
    path: Path
    size: int
    role: str
    row_count: int | None
    samples: list[dict[str, Any]]
    fields: dict[str, str]
    field_counts: Counter
    label_values: Counter


def rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def discover_files() -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for scan_dir in SCAN_DIRS:
        if not scan_dir.exists():
            continue
        for path in scan_dir.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in DATA_SUFFIXES:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            files.append(path)
    return sorted(files, key=lambda p: rel(p).lower())


def read_jsonl(path: Path, limit: int = 3) -> tuple[list[dict[str, Any]], int]:
    samples: list[dict[str, Any]] = []
    row_count = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row_count += 1
            if len(samples) < limit:
                value = json.loads(line)
                samples.append(value if isinstance(value, dict) else {"value": value})
    return samples, row_count


def read_json(path: Path, limit: int = 3) -> tuple[list[dict[str, Any]], int | None]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        value = json.load(handle)
    if isinstance(value, list):
        samples = [item if isinstance(item, dict) else {"value": item} for item in value[:limit]]
        return samples, len(value)
    if isinstance(value, dict):
        for key in ("data", "rows", "samples", "items"):
            items = value.get(key)
            if isinstance(items, list):
                samples = [item if isinstance(item, dict) else {"value": item} for item in items[:limit]]
                return samples, len(items)
        return [value], None
    return [{"value": value}], None


def read_csv(path: Path, limit: int = 3) -> tuple[list[dict[str, Any]], int]:
    samples: list[dict[str, Any]] = []
    row_count = 0
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample_text = handle.read(4096)
        handle.seek(0)
        dialect = csv.Sniffer().sniff(sample_text) if sample_text.strip() else csv.excel
        reader = csv.DictReader(handle, dialect=dialect)
        for row in reader:
            row_count += 1
            if len(samples) < limit:
                samples.append(dict(row))
    return samples, row_count


def read_txt(path: Path, limit: int = 3) -> tuple[list[dict[str, Any]], int]:
    samples: list[dict[str, Any]] = []
    row_count = 0
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            row_count += 1
            if len(samples) < limit:
                samples.append({"line": line.rstrip("\n")})
    return samples, row_count


def sample_file(path: Path) -> tuple[list[dict[str, Any]], int | None]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        return read_json(path)
    if suffix == ".csv":
        return read_csv(path)
    if suffix in {".txt", ".md"}:
        return read_txt(path)
    return [], None


def type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def infer_fields(samples: list[dict[str, Any]]) -> dict[str, str]:
    field_types: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        for key, value in sample.items():
            field_types[key].add(type_name(value))
    return {key: "|".join(sorted(values)) for key, values in sorted(field_types.items())}


def collect_jsonl_schema(path: Path) -> tuple[dict[str, str], Counter, Counter]:
    field_types: dict[str, set[str]] = defaultdict(set)
    field_counts: Counter = Counter()
    labels: Counter = Counter()
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                field_types["value"].add(type_name(row))
                field_counts["value"] += 1
                continue
            for key, value in row.items():
                field_types[key].add(type_name(value))
                field_counts[key] += 1
            if "label" in row:
                labels[row["label"]] += 1
    fields = {key: "|".join(sorted(values)) for key, values in sorted(field_types.items())}
    return fields, field_counts, labels


def infer_role(path: Path, samples: list[dict[str, Any]]) -> str:
    if path.suffix.lower() in {".zip", ".rar", ".7z", ".tar", ".gz"}:
        return "archive"
    if path.suffix.lower() == ".md":
        return "document"
    name = path.name.lower()
    fields = set().union(*(sample.keys() for sample in samples)) if samples else set()
    split_values = {str(sample.get("split", "")).lower() for sample in samples}
    if any(token in name for token in ("submit", "submission", "sample")):
        return "submission_sample"
    if "val" in name or "valid" in name or "dev" in name or "validation" in split_values:
        return "validation"
    if "train" in name or "label" in fields or "train" in split_values:
        return "train"
    if "test" in name or any(value.startswith("test") for value in split_values):
        return "test"
    return "unknown"


def collect_label_values(path: Path, fields: dict[str, str], max_rows: int = 200_000) -> Counter:
    labels: Counter = Counter()
    if "label" not in fields or path.suffix.lower() != ".jsonl":
        return labels
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for idx, line in enumerate(handle):
            if idx >= max_rows:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and "label" in row:
                labels[row["label"]] += 1
    return labels


def zip_contents(path: Path) -> list[str]:
    if path.suffix.lower() != ".zip":
        return []
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    except zipfile.BadZipFile:
        return ["<无法读取 zip：文件可能损坏或格式不兼容>"]


def inspect_files(paths: list[Path]) -> list[FileInfo]:
    infos: list[FileInfo] = []
    for path in paths:
        samples, row_count = sample_file(path)
        field_counts: Counter = Counter()
        if path.suffix.lower() == ".jsonl":
            fields, field_counts, labels = collect_jsonl_schema(path)
        else:
            fields = infer_fields(samples)
            labels = collect_label_values(path, fields)
        role = infer_role(path, samples)
        infos.append(
            FileInfo(
                path=path,
                size=path.stat().st_size,
                role=role,
                row_count=row_count,
                samples=samples,
                fields=fields,
                field_counts=field_counts,
                label_values=labels,
            )
        )
    return infos


def short_value(value: Any, limit: int = 240) -> str:
    text = json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", "\\n")
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return lines


def role_line(role: str, infos: list[FileInfo]) -> str:
    matches = [info for info in infos if info.role == role]
    if not matches:
        return "未发现，需人工确认。"
    return "；".join(f"`{rel(info.path)}`" for info in matches)


def write_report(infos: list[FileInfo]) -> None:
    lines: list[str] = []
    lines.append("# data_schema_report")
    lines.append("")
    lines.append("## 数据文件列表")
    rows = []
    for info in infos:
        row_count = "不适用" if info.row_count is None else info.row_count
        rows.append([f"`{rel(info.path)}`", info.size, info.role, row_count])
    lines.extend(markdown_table(["文件", "字节数", "自动判断角色", "记录数"], rows))
    lines.append("")

    lines.append("## 自动判断的数据划分")
    lines.append(f"- 训练集：{role_line('train', infos)}")
    lines.append(f"- 验证集：{role_line('validation', infos)}")
    lines.append(f"- 测试集：{role_line('test', infos)}")
    lines.append(f"- 提交样例：{role_line('submission_sample', infos)}")
    lines.append("")

    lines.append("## 压缩包检查与解压建议")
    archives = [info for info in infos if info.role == "archive"]
    if archives:
        for info in archives:
            lines.append(f"- `{rel(info.path)}`：原文件应保留，不建议删除。")
            if info.path.suffix.lower() == ".zip":
                contents = zip_contents(info.path)
                lines.append(f"  - 压缩包内文件：{', '.join(f'`{item}`' for item in contents[:20])}")
                if any(item.endswith((".jsonl", ".json", ".csv", ".txt")) for item in contents):
                    suggested_dir = info.path.with_suffix("").name
                    lines.append(f"  - 如果尚未解压，建议解压到 `{suggested_dir}/`，保持压缩包内原始文件名不变。")
                else:
                    lines.append("  - 未在压缩包目录预览中发现常见结构化数据文件，是否解压需要人工确认。")
            else:
                lines.append("  - 非 zip 压缩格式，是否解压及解压工具需要人工确认。")
    else:
        lines.append("- 未发现压缩包。")
    lines.append("")

    for info in infos:
        lines.append(f"## 文件详情：`{rel(info.path)}`")
        lines.append(f"- 自动判断角色：{info.role}")
        lines.append(f"- 记录数：{'不适用或未统计' if info.row_count is None else info.row_count}")
        if info.fields:
            field_rows = [
                [field, ftype, info.field_counts.get(field, "未统计")]
                for field, ftype in info.fields.items()
            ]
            lines.extend(markdown_table(["字段名", "字段类型", "出现行数"], field_rows))
        else:
            if info.path.suffix.lower() == ".zip":
                contents = zip_contents(info.path)
                lines.append("- 压缩包内容：")
                for item in contents[:50]:
                    lines.append(f"  - `{item}`")
                if len(contents) > 50:
                    lines.append(f"  - ... 共 {len(contents)} 项")
            else:
                lines.append("- 未读取到结构化字段。")
        if info.label_values:
            label_rows = [[short_value(label), count] for label, count in sorted(info.label_values.items())]
            lines.append("")
            lines.append("标签值分布（最多扫描前 200000 行）：")
            lines.extend(markdown_table(["label", "数量"], label_rows))
        if info.samples:
            lines.append("")
            lines.append("前三条样本：")
            for idx, sample in enumerate(info.samples, 1):
                lines.append(f"{idx}. `{short_value(sample, 800)}`")
        lines.append("")

    train_infos = [info for info in infos if info.role == "train"]
    test_infos = [info for info in infos if info.role == "test"]
    submit_infos = [info for info in infos if info.role == "submission_sample"]

    lines.append("## 训练集字段说明")
    if train_infos:
        for info in train_infos:
            lines.append(f"- `{rel(info.path)}` 字段：{', '.join(f'{k}({v})' for k, v in info.fields.items())}")
    else:
        lines.append("- 未发现训练集，需人工确认。")
    lines.append("")

    lines.append("## 测试集字段说明")
    if test_infos:
        for info in test_infos:
            lines.append(f"- `{rel(info.path)}` 字段：{', '.join(f'{k}({v})' for k, v in info.fields.items())}")
    else:
        lines.append("- 未发现测试集，需人工确认。")
    lines.append("")

    lines.append("## 标签字段说明")
    if train_infos and any("label" in info.fields for info in train_infos):
        lines.append("- 本地训练数据存在 `label` 字段；标签含义不能仅凭文件内容确定，需人工确认。")
        for info in train_infos:
            if info.label_values:
                values = ", ".join(f"{short_value(label)}: {count}" for label, count in sorted(info.label_values.items()))
                lines.append(f"- `{rel(info.path)}` label 分布：{values}")
    else:
        lines.append("- 未发现可确认的 `label` 字段，需人工确认。")
    lines.append("")

    lines.append("## 提交格式说明")
    if submit_infos:
        for info in submit_infos:
            fields = list(info.fields.keys())
            lines.append(f"- 提交样例 `{rel(info.path)}` 字段顺序：{fields}")
            label_type = info.fields.get("label", "未发现 label 字段")
            lines.append(f"- label 类型：{label_type}")
            source_fields = [field for field in fields if field in {"source", "model_family", "method"}]
            lines.append(f"- source/model_family 相关字段：{source_fields if source_fields else '未发现，需人工确认'}")
    else:
        lines.append("- 当前目录未发现 submit sample / submission / sample 命名的提交样例文件。")
        lines.append("- 因缺少提交样例，最终提交是否只需 `id,label`，或还需要 `source`/`model_family` 等字段，需人工确认。")
    lines.append("")

    lines.append("## 当前项目适合的建模方案")
    lines.append("- 当前训练数据含 `text` 与 `label` 字段，测试数据含 `text` 与 `id` 字段，适合先按文本分类任务微调 BERT/RoBERTa。")
    lines.append("- 未发现独立验证集，建议从训练集按固定随机种子分层划分 validation；若比赛后续发布验证集，应优先使用官方划分。")
    lines.append("- 不要猜测 label 的语义名称；训练时按数据中出现的整数标签建立 `label2id/id2label`，报告和论文中再依据官方说明确认含义。")
    lines.append("- 训练集中出现 `method` 字段但不是每条样本都必然有；是否用于溯源或多任务学习需要结合官方任务说明人工确认。")
    lines.append("- 因测试集未带 label，提交格式必须以官方提交样例或评测页要求为准；当前本地文件无法确认是否需要 `source`/`model_family` 字段。")
    lines.append("")

    lines.append("## 需要人工确认的字段或标签含义")
    lines.append("- `label` 的业务含义需要以官方赛题说明为准，不能只凭本地文件推断。")
    lines.append("- `method`、`family`、`model` 是否为溯源任务目标字段，需要人工确认官方说明。")
    lines.append("- 当前未发现提交样例，提交文件字段顺序、是否需要 `source`/`model_family` 等字段，需要人工确认。")
    lines.append("")

    lines.append("## 后续建议采用的深度学习 baseline 方案")
    lines.append("- 使用本地 PyTorch + Transformers，不调用任何在线闭源大模型 API。")
    lines.append("- 默认使用 `hfl/chinese-roberta-wwm-ext` 或 `bert-base-chinese` 做文本分类微调。")
    lines.append("- 自动按训练集标签建立 `label2id.json` 与 `id2label.json`，避免硬编码错误标签。")
    lines.append("- 默认按 8:2 从训练集分层划分验证集，使用 accuracy 与 macro-F1 评估。")
    lines.append("- 在确认提交样例前，不固定最终 `submit.jsonl` 字段格式。")
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    files = discover_files()
    infos = inspect_files(files)
    write_report(infos)

    print("=== 数据文件列表 ===")
    for info in infos:
        print(f"{rel(info.path)}\t{info.size} bytes\trole={info.role}\trows={info.row_count}")
    print()
    print("=== 自动判断 ===")
    print(f"训练集: {role_line('train', infos)}")
    print(f"验证集: {role_line('validation', infos)}")
    print(f"测试集: {role_line('test', infos)}")
    print(f"提交样例: {role_line('submission_sample', infos)}")
    print()
    for info in infos:
        print(f"=== {rel(info.path)} ===")
        if info.fields:
            print("字段:", ", ".join(f"{k}({v})" for k, v in info.fields.items()))
        elif info.path.suffix.lower() == ".zip":
            contents = zip_contents(info.path)
            print("压缩包内容:", ", ".join(contents[:20]))
        else:
            print("未读取到结构化字段")
        for idx, sample in enumerate(info.samples, 1):
            print(f"样本{idx}: {short_value(sample, 500)}")
        if info.label_values:
            print("label 分布:", dict(sorted(info.label_values.items())))
        print()
    print(f"报告已生成: {rel(REPORT_PATH)}")


if __name__ == "__main__":
    main()
