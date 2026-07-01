# 实验结果总结

## 本次训练概况

- 任务类型：AIGC 文本三分类
- 训练集：`train+testA/train.jsonl`
- 测试集：`train+testA/test_a_release.jsonl`
- 验证集划分：从训练集按 `label` 分层划分 20%
- 随机种子：42
- 训练轮数：3
- 最佳模型选择指标：验证集 `val_macro_f1`

## 关键指标

训练日志中的最佳 epoch 为第 3 轮：

| 指标 | 数值 |
| --- | ---: |
| accuracy | 0.9072 |
| macro_f1 | 0.9079 |
| train_loss | 0.1849 |
| val_loss | 0.3012 |

使用 `outputs/best_model/` 对固定验证集重新评估得到：

| 指标 | 数值 |
| --- | ---: |
| accuracy | 0.9072 |
| macro_f1 | 0.9079 |
| loss | 0.3014 |

## 分类报告摘要

| label | precision | recall | f1-score | support |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8584 | 0.8944 | 0.8760 | 6,400 |
| 1 | 0.9689 | 0.9877 | 0.9782 | 6,400 |
| 2 | 0.8956 | 0.8451 | 0.8696 | 6,960 |

完整分类报告位置：`outputs/classification_report.txt`

## 模型保存位置

最佳模型保存于：

```text
outputs/best_model/
```

目录内容包括：

- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`

## 预测文件位置

测试集预测结果已生成：

| 文件 | 说明 |
| --- | --- |
| `outputs/submit.jsonl` | 12,350 条 `{id, label}` 预测结果 |
| `outputs/submit_label_only.txt` | 12,350 行标签 |
| `outputs/predict_preview.csv` | 前 100 条预测预览 |

## 图表文件位置

| 文件 | 说明 |
| --- | --- |
| `outputs/figures/loss_curve.png` | 训练/验证 loss 曲线 |
| `outputs/figures/accuracy_curve.png` | 验证集 accuracy 曲线 |
| `outputs/figures/f1_curve.png` | 验证集 macro-F1 曲线 |
| `outputs/figures/confusion_matrix.png` | 验证集混淆矩阵 |

## 结果分析

第 1 至第 3 轮训练中，验证集 accuracy 从 0.8859 提升至 0.9072，macro-F1 从 0.8878 提升至 0.9079，说明模型在三分类任务上持续获得更好的整体判别能力。第 3 轮的训练损失继续下降，但验证损失较第 2 轮略有升高，提示后续若继续训练应关注过拟合，可考虑早停、权重衰减、学习率调整或更稳健的验证策略。

从分类报告看，label 1 的识别效果最好，F1 达到 0.9782；label 0 和 label 2 的 F1 分别为 0.8760 和 0.8696，是后续错误分析和改进的重点。

