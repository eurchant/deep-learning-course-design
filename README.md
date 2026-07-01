# 基于 RoBERTa 的 AIGC 文本检测与生成来源溯源系统

本仓库为“深度学习 B 课程设计”源代码仓库，项目选题来自天池平台 AIGC 文本检测相关赛题。项目采用深度学习方法完成，核心模型为 RoBERTa 预训练语言模型微调，完成 AIGC 文本检测和生成来源溯源两个任务。

## 项目任务

本项目包含两个分类任务：

1. AIGC 文本检测：对输入文本进行三分类，预测 `label`。
2. 生成来源溯源：对机器生成文本进一步进行八分类，预测 `family`。

最终提交文件为 JSONL 格式，每行包含样本 `id`、检测标签 `label` 和溯源类别 `family`。

## 深度学习方法

本项目最终主方法为 RoBERTa 微调：

- 检测任务：使用 `roberta-base` 进行三分类微调。
- 溯源任务：使用 `roberta-base` 进行八分类微调。
- 优化器：AdamW。
- 主要评价指标：macro-F1。
- 最优模型选择：根据验证集 macro-F1 保存最佳 checkpoint。

项目中也保留了部分 TF-IDF、SVM、分层溯源、长文本分块、类别偏置调整和集成实验代码，作为 baseline、误差分析和对比实验记录。它们不作为最终主方法。最终线上提交采用 RoBERTa 深度学习模型结果。

## 最终成绩

最终最高线上提交结果如下：

| 指标 | 分数 |
| --- | ---: |
| 总分 | 0.9611 |
| 检测分数 | 0.9859 |
| 溯源分数 | 0.8619 |

最终采用的模型路径为：

| 任务 | 模型目录 |
| --- | --- |
| 检测模型 | `outputs_en_roberta512/best_model` |
| 溯源模型 | `outputs_en_family512/best_family_model` |
| 最终提交文件 | `outputs_en_roberta512_family_deep/submit.jsonl` |

说明：模型权重、训练输出和比赛数据未上传到仓库，仓库仅保留源代码和实验说明。

## 训练结果与可视化

仓库中保留了最终 RoBERTa 深度学习方案的轻量级实验结果，便于查看训练过程和复核最终成绩：

| 目录/文件 | 说明 |
| --- | --- |
| `docs/results/detection_train_log.csv` | 检测模型训练日志 |
| `docs/results/family_train_log.csv` | 溯源模型训练日志 |
| `docs/results/final_score_summary.md` | 最佳训练结果与线上成绩汇总 |
| `docs/results/joint_submit_preview.csv` | 最终联合提交文件前 100 条预览 |
| `docs/results/submit_preview_50.jsonl` | 最终提交文件前 50 条 JSONL 预览 |
| `docs/results/final_submit.jsonl` | 最终线上提交文件完整副本 |
| `docs/figures/detection_training_curve.png` | 检测模型训练曲线 |
| `docs/figures/family_training_curve.png` | 溯源模型训练曲线 |
| `docs/model_configs/detection_config.json` | 检测模型结构配置 |
| `docs/model_configs/family_config.json` | 溯源模型结构配置 |

以上文件不包含原始训练数据和模型权重，只用于展示训练过程、评估指标、预测结果和模型结构。

## 模型迭代与优化过程

本项目不是一次训练得到最终结果，而是保留了从 baseline 到最终 RoBERTa 深度学习方案的多轮实验代码。通过这些代码可以看到检测任务、溯源任务和提交策略的逐步优化过程。

| 优化方向 | 相关代码 | 说明 |
| --- | --- | --- |
| 传统 baseline | `src/train_detect_tfidf.py`, `src/train_detect_hashing.py`, `src/train_family_tfidf.py` | 使用 TF-IDF、Hashing 等传统特征建立对照实验，不作为最终主方法 |
| 深度检测模型 | `src/train.py` | 使用 RoBERTa 微调完成 `label` 三分类，是最终检测主模型 |
| 深度溯源模型 | `src/train_family.py` | 使用 RoBERTa 微调完成 `family` 八分类，是最终溯源主模型 |
| 传统分层溯源对照 | `src/train_family_hierarchical.py` | 使用传统特征尝试分层分类，仅作为对照实验 |
| 传统长文本分块对照 | `src/train_family_chunk.py` | 使用 chunk 投票分析长文本截断问题，仅作为对照实验 |
| 传统溯源增强对照 | `src/train_family_advanced.py` | 对 family 溯源任务进行传统特征增强探索 |
| 传统难例专家对照 | `src/train_family_hard_specialist.py` | 针对难区分类别训练传统 specialist，对比 RoBERTa 溯源效果 |
| 候选结果分析 | `src/predict_family_candidates.py` | 分析 family 候选预测结果，辅助溯源优化 |
| RoBERTa 类别偏置调参 | `src/tune_detect_bias.py`, `src/predict_joint_roberta_bias.py` | 基于 RoBERTa 输出对检测类别偏置进行调节和提交修正 |
| RoBERTa 集成实验 | `src/tune_detect_ensemble.py`, `src/predict_joint_detect_ensemble.py`, `src/evaluate_family_ensemble.py` | 尝试 RoBERTa 多模型集成、验证集搜索和联合提交 |

最终线上分数从早期方案逐步提升到总分 `0.9611`。其中检测分数达到 `0.9859`，溯源分数达到 `0.8619`。最终提交没有采用传统机器学习作为主方法，核心检测和溯源均由 RoBERTa 深度学习模型完成。

## 目录结构

```text
.
├─ README.md
├─ requirements.txt
├─ data_schema_report.md
├─ src/
│  ├─ config.py
│  ├─ dataset.py
│  ├─ evaluate.py
│  ├─ train.py
│  ├─ train_family.py
│  ├─ predict.py
│  ├─ predict_joint.py
│  ├─ utils.py
│  ├─ train_family_hierarchical.py
│  ├─ train_family_chunk.py
│  ├─ train_family_advanced.py
│  ├─ train_family_hard_specialist.py
│  ├─ predict_family_candidates.py
│  ├─ predict_joint_roberta_bias.py
│  ├─ tune_detect_bias.py
│  └─ tune_detect_ensemble.py
├─ scripts/
│  ├─ inspect_data.py
│  ├─ check_submission_format.py
│  ├─ make_submit_with_family.py
│  └─ generate_label_profile.py
└─ docs/
   ├─ code_submission_manifest.md
   ├─ experiment_summary.md
   ├─ final_checklist.md
   └─ label_profile.md
```

## 环境依赖

```powershell
pip install -r requirements.txt
```

主要依赖包括：

- PyTorch
- Transformers
- scikit-learn
- pandas
- numpy
- tqdm

## 数据目录

比赛数据需从天池平台下载后放到本地：

```text
train+testA/
├─ train.jsonl
└─ test_a_release.jsonl
```

其中：

- `train.jsonl`：训练集，包含文本、`label`、`family` 等字段。
- `test_a_release.jsonl`：测试集，包含文本和 `id`。

由于数据集属于比赛数据，本仓库不上传原始数据文件。

## 训练检测模型

```powershell
python -u src\train.py --model_name roberta-base --train_file train+testA\train.jsonl --max_length 512 --batch_size 16 --epochs 4 --lr 2e-5 --output_dir outputs_en_roberta512 --seed 42
```

检测模型用于预测 `label`，最终线上检测分数达到 `0.9859`。

## 训练溯源模型

```powershell
python -u src\train_family.py --model_name roberta-base --train_file train+testA\train.jsonl --base_model_dir outputs_en_roberta512\best_model --max_length 512 --batch_size 16 --epochs 4 --lr 2e-5 --output_dir outputs_en_family512 --seed 42
```

溯源模型用于预测 `family`，最终线上溯源分数达到 `0.8619`。

## 生成联合提交文件

```powershell
python -u src\predict.py --test_file train+testA\test_a_release.jsonl --model_dir outputs_en_roberta512\best_model --max_length 512 --batch_size 32 --output_dir outputs_en_roberta512_predict
python -u src\predict_joint.py --test_file train+testA\test_a_release.jsonl --label_submit outputs_en_roberta512_predict\submit.jsonl --family_model_dir outputs_en_family512\best_family_model --max_length 512 --batch_size 32 --output_dir outputs_en_roberta512_family_deep
```

生成的提交文件：

```text
outputs_en_roberta512_family_deep/submit.jsonl
```

## 检查提交文件格式

```powershell
python scripts\check_submission_format.py outputs_en_roberta512_family_deep\submit.jsonl
```

## 代码说明

### 主代码

| 文件 | 作用 |
| --- | --- |
| `src/train.py` | 训练 RoBERTa 检测模型 |
| `src/train_family.py` | 训练 RoBERTa 溯源模型 |
| `src/predict.py` | 单模型预测 |
| `src/predict_joint.py` | 检测与溯源联合预测 |
| `src/dataset.py` | 数据读取、编码和 Dataset 构建 |
| `src/evaluate.py` | 本地验证集评估 |
| `src/utils.py` | 随机种子、日志、文件读写等工具函数 |

### 高级探索代码

| 文件 | 作用 |
| --- | --- |
| `src/train_family_hierarchical.py` | 分层溯源实验 |
| `src/train_family_chunk.py` | 长文本分块实验 |
| `src/train_family_advanced.py` | 溯源增强实验 |
| `src/train_family_hard_specialist.py` | 难分类别专家模型实验 |
| `src/predict_family_candidates.py` | family 候选结果分析 |
| `src/predict_joint_roberta_bias.py` | RoBERTa 预测偏置修正实验 |
| `src/tune_detect_bias.py` | 检测任务类别偏置调参 |
| `src/tune_detect_ensemble.py` | 检测模型集成调参 |

### 辅助脚本

| 文件 | 作用 |
| --- | --- |
| `scripts/inspect_data.py` | 数据字段和标签分布检查 |
| `scripts/check_submission_format.py` | 提交文件格式检查 |
| `scripts/make_submit_with_family.py` | 辅助生成带 family 的提交文件 |
| `scripts/generate_label_profile.py` | 标签统计说明生成 |

## 仓库说明

本仓库用于提交课程设计源代码。为了控制仓库体积并避免上传比赛数据，以下内容未提交：

- 原始数据集：`train+testA/`
- 数据压缩包：`train+testA.zip`
- 训练输出：`outputs*/`
- 模型权重：`*.bin`、`*.safetensors`、`*.pt`、`*.pth`、`*.ckpt`
- Python 缓存：`__pycache__/`
