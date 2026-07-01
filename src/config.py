from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_name: str = "roberta-base"
    train_file: str = "train+testA/train.jsonl"
    max_length: int = 512
    batch_size: int = 16
    epochs: int = 3
    lr: float = 2e-5
    output_dir: str = "outputs_en_roberta512"
    seed: int = 42
    num_labels: int = 3
    val_size: float = 0.2


@dataclass
class PredictConfig:
    test_file: str = "train+testA/test_a_release.jsonl"
    model_dir: str = "outputs_en_roberta512/best_model"
    max_length: int = 512
    batch_size: int = 32
    output_dir: str = "outputs_en_roberta512_predict"
