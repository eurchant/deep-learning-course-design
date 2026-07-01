# 基于 RoBERTa/BERT 的大模型生成文本检测课程设计

本项目面向 CCKS2026 AIGC Detection 相关任务，完成“深度学习”课程设计中的大模型生成文本检测实验。任务目标是根据输入文本判断其所属的 3 个原始标签类别，并生成可复现的训练、评估、预测与实验材料。

项目全流程只使用本地训练与推理脚本，不调用 ChatGPT、通义千问、DeepSeek、Kimi 等在线闭源大模型 API；原始数据集保持只读，不在训练或材料生成过程中修改。

## 项目背景

大语言模型生成文本越来越接近人类写作，给内容真实性识别、学术诚信审核、新闻与社交媒体治理带来新的技术挑战。AIGC 文本检测可以被建模为文本分类问题：模型读取一段文本，输出其更可能属于人工撰写、机器生成或其他混合/改写来源相关类别的标签。本课程设计以官方给定的原始 `label` 编号为监督信号，重点实现一个清晰、可复现的深度学习文本分类 baseline。

## 数据说明

数据位于 `train+testA/` 目录：

| 文件 | 说明 | 样本数 |
| --- | --- | ---: |
| `train+testA/train.jsonl` | 训练集，包含文本和标签 | 98,800 |
| `train+testA/test_a_release.jsonl` | 测试集，仅包含文本和 id | 12,350 |

训练集字段包括 `id`、`text`、`label`、`split`、`method`；测试集字段包括 `id`、`text`、`split`。训练文本长度最短 264 字符，最长 5,783 字符，平均约 1,595.33 字符。

训练集标签分布：

| label | 样本数 |
| --- | ---: |
| 0 | 32,000 |
| 1 | 32,000 |
| 2 | 34,800 |

说明：代码不强行改写标签语义，所有训练、评估和提交文件均沿用原始 `label` 编号。

## 模型方法

本项目将任务建模为三分类文本分类问题。主要流程如下：

1. 使用 Hugging Face `AutoTokenizer` 对 `text` 字段进行分词、截断与定长 padding。
2. 使用 `AutoModelForSequenceClassification` 加载中文 RoBERTa/BERT 预训练模型。
3. 在 `[CLS]` 表示上连接分类头，输出 3 个类别的 logits。
4. 使用交叉熵损失进行微调。
5. 每个 epoch 后在固定验证集上计算 loss、accuracy 和 macro-F1，并保存 macro-F1 最优的模型。

默认训练命令使用：

```text
hfl/chinese-roberta-wwm-ext
```

最终保存的最佳模型配置显示为 `BertForSequenceClassification`，分类类别数为 3。

## 训练参数

| 参数 | 取值 |
| --- | --- |
| 随机种子 | 42 |
| 验证集比例 | 0.2 |
| 划分方式 | stratified split |
| max_length | 256 |
| batch_size | 16 |
| epochs | 3 |
| learning_rate | 2e-5 |
| optimizer | AdamW |
| scheduler | linear warmup/decay |
| warmup_ratio | 0.06 |
| gradient clipping | 1.0 |
| GPU fp16 | CUDA 可用时启用 |

## 实验结果

训练日志见 `outputs/logs/train_log.csv`。

| epoch | train_loss | val_loss | val_accuracy | val_macro_f1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4319 | 0.2792 | 0.8859 | 0.8878 |
| 2 | 0.2502 | 0.2775 | 0.8995 | 0.9000 |
| 3 | 0.1849 | 0.3012 | 0.9072 | 0.9079 |

最佳 epoch 为第 3 轮，验证集 macro-F1 为 0.9079，accuracy 为 0.9072。使用 `outputs/best_model/` 重新评估固定验证集得到：

```text
accuracy  = 0.9072
macro_f1  = 0.9079
val_loss  = 0.3014
```

分类报告见 `outputs/classification_report.txt`，混淆矩阵见 `outputs/figures/confusion_matrix.png`。训练曲线包括：

- `outputs/figures/loss_curve.png`
- `outputs/figures/accuracy_curve.png`
- `outputs/figures/f1_curve.png`

测试集预测结果：

- `outputs/submit.jsonl`：包含 12,350 条 `{id, label}` 预测。
- `outputs/submit_label_only.txt`：每行一个预测标签，共 12,350 行。
- `outputs/predict_preview.csv`：前 100 条预测预览。

## 目录结构

```text
.
├── src/
│   ├── train.py
│   ├── train_family.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── predict_joint.py
│   ├── dataset.py
│   ├── config.py
│   └── utils.py
├── scripts/
│   ├── inspect_data.py
│   ├── generate_label_profile.py
│   └── generate_course_materials.py
├── docs/
│   ├── label_profile.md
│   ├── course_design_ppt_outline.md
│   └── experiment_summary.md
├── outputs/
│   ├── best_model/
│   ├── figures/
│   ├── logs/
│   ├── classification_report.txt
│   ├── submit.jsonl
│   ├── submit_label_only.txt
│   └── predict_preview.csv
└── train+testA/
    ├── train.jsonl
    └── test_a_release.jsonl
```

## 复现命令

安装依赖：

```powershell
pip install -r requirements.txt
```

训练：

```powershell
python src\train.py `
  --model_name hfl/chinese-roberta-wwm-ext `
  --train_file train+testA\train.jsonl `
  --max_length 256 `
  --batch_size 16 `
  --epochs 3 `
  --lr 2e-5 `
  --output_dir outputs
```

评估：

```powershell
python src\evaluate.py `
  --train_file train+testA\train.jsonl `
  --model_dir outputs\best_model `
  --max_length 256 `
  --batch_size 32 `
  --output_dir outputs
```

预测：

```powershell
python src\predict.py `
  --test_file train+testA\test_a_release.jsonl `
  --model_dir outputs\best_model `
  --max_length 256 `
  --batch_size 32 `
  --output_dir outputs
```

训练 family 溯源模型：

```powershell
python src\train_family.py `
  --train_file train+testA\train.jsonl `
  --base_model_dir outputs\best_model `
  --max_length 256 `
  --batch_size 16 `
  --epochs 2 `
  --lr 2e-5 `
  --output_dir outputs
```

生成检测+溯源联合提交文件：

```powershell
python src\predict_joint.py `
  --test_file train+testA\test_a_release.jsonl `
  --label_submit outputs\submit_detection_only.jsonl `
  --family_model_dir outputs\best_family_model `
  --max_length 256 `
  --batch_size 32 `
  --output_dir outputs
```

生成课程设计图表和数据统计：

```powershell
python scripts\generate_course_materials.py
```

## 输出文件说明

| 文件/目录 | 说明 |
| --- | --- |
| `outputs/best_model/` | 验证集 macro-F1 最优模型与 tokenizer |
| `outputs/best_family_model/` | label=1 样本的 family 溯源模型与 tokenizer |
| `outputs/logs/train_log.csv` | 每个 epoch 的训练与验证指标 |
| `outputs/logs/family_train_log.csv` | family 溯源模型训练日志 |
| `outputs/logs/dataset_stats.json` | 课程材料用数据统计 |
| `outputs/classification_report.txt` | 验证集分类报告 |
| `outputs/figures/loss_curve.png` | loss 曲线 |
| `outputs/figures/accuracy_curve.png` | accuracy 曲线 |
| `outputs/figures/f1_curve.png` | macro-F1 曲线 |
| `outputs/figures/confusion_matrix.png` | 验证集混淆矩阵 |
| `outputs/submit.jsonl` | 测试集预测提交文件 |
| `outputs/submit_detection_only.jsonl` | 仅检测标签的预测备份 |
| `outputs/predict_preview.csv` | 测试集预测预览 |

## 仓库说明

本仓库用于提交“基于 RoBERTa 的大模型生成文本检测及溯源模型设计与实现”课程设计代码和实验材料，不上传原始数据集和模型权重文件。原始数据集需从天池平台下载，并按 README 中的数据目录结构放置到本地 `train+testA/`。

训练完成后，模型默认保存到 `outputs/best_model/`。由于模型权重文件较大，Gitee 仓库仅保留源代码、实验日志、图表和预测结果，便于课程设计展示和结果复核。
