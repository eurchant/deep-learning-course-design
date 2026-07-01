from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from utils import read_jsonl


def encode_token_chunk(tokenizer: AutoTokenizer, token_ids: list[int], max_length: int) -> dict[str, list[int]]:
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    return tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
    )


class TextJsonlDataset(Dataset):
    def __init__(
        self,
        data: str | Path | list[dict],
        tokenizer: AutoTokenizer,
        max_length: int = 256,
        has_label: bool = True,
    ) -> None:
        if isinstance(data, (str, Path)):
            self.records = read_jsonl(data)
        else:
            self.records = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.has_label = has_label

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        encoded = self.tokenizer(
            str(record["text"]),
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        if self.has_label:
            item["labels"] = torch.tensor(int(record["label"]), dtype=torch.long)
        return item


def encode_text_windows(
    tokenizer: AutoTokenizer,
    text: str,
    max_length: int = 512,
    stride: int = 256,
    window_mode: str = "head",
    max_windows: int = 4,
) -> dict[str, list[int]]:
    if window_mode == "head":
        return tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )

    if window_mode == "head_tail":
        char_len = max_length * 4
        windows_text = [text[:char_len]]
        tail_text = text[-char_len:] if len(text) > char_len else text[:char_len]
        if tail_text != windows_text[0]:
            windows_text.append(tail_text)
        return tokenizer(
            windows_text[0],
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )
    elif window_mode == "sliding":
        char_len = max_length * 4
        char_step = max(1, stride * 4)
        windows_text = [text[start : start + char_len] for start in range(0, max(len(text), 1), char_step)]
        windows_text = [window for window in windows_text if window][:max_windows] or [text]
        return tokenizer(
            windows_text[0],
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )
    else:
        raise ValueError(f"Unsupported window_mode: {window_mode}")


class WindowedTextJsonlDataset(Dataset):
    def __init__(
        self,
        data: str | Path | list[dict],
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        stride: int = 256,
        window_mode: str = "head_tail",
        max_windows: int = 4,
        has_label: bool = False,
    ) -> None:
        if isinstance(data, (str, Path)):
            self.records = read_jsonl(data)
        else:
            self.records = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.window_mode = window_mode
        self.max_windows = max_windows
        self.has_label = has_label

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        encoded = encode_text_windows(
            self.tokenizer,
            str(record["text"]),
            max_length=self.max_length,
            stride=self.stride,
            window_mode=self.window_mode,
            max_windows=self.max_windows,
        )
        item = {key: torch.tensor(value, dtype=torch.long) for key, value in encoded.items()}
        if self.has_label:
            item["labels"] = torch.tensor(int(record["label"]), dtype=torch.long)
        return item
