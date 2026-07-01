# 源代码仓库最终检查清单

项目名称：基于 RoBERTa 的 AIGC 文本检测与生成来源溯源系统

## 一、已提交内容

### 项目说明与依赖

- [x] `README.md`
- [x] `requirements.txt`
- [x] `.gitignore`
- [x] `data_schema_report.md`

### 主代码

- [x] `src/config.py`
- [x] `src/dataset.py`
- [x] `src/evaluate.py`
- [x] `src/train.py`
- [x] `src/train_family.py`
- [x] `src/predict.py`
- [x] `src/predict_joint.py`
- [x] `src/utils.py`

### 高级探索代码

- [x] `src/train_family_hierarchical.py`
- [x] `src/train_family_chunk.py`
- [x] `src/train_family_advanced.py`
- [x] `src/train_family_hard_specialist.py`
- [x] `src/predict_family_candidates.py`
- [x] `src/predict_joint_roberta_bias.py`
- [x] `src/predict_joint_detect_ensemble.py`
- [x] `src/predict_joint_detect_tfidf.py`
- [x] `src/predict_joint_tfidf.py`
- [x] `src/tune_detect_bias.py`
- [x] `src/tune_detect_ensemble.py`
- [x] `src/evaluate_family_ensemble.py`

### 辅助脚本

- [x] `scripts/inspect_data.py`
- [x] `scripts/check_submission_format.py`
- [x] `scripts/make_submit_with_family.py`
- [x] `scripts/generate_label_profile.py`

### 文档说明

- [x] `docs/code_submission_manifest.md`
- [x] `docs/experiment_summary.md`
- [x] `docs/final_checklist.md`
- [x] `docs/label_profile.md`

## 二、最终成绩

| 指标 | 分数 |
| --- | ---: |
| 总分 | 0.9611 |
| 检测分数 | 0.9859 |
| 溯源分数 | 0.8619 |

最终方案：

- 检测模型：RoBERTa 三分类，模型目录为 `outputs_en_roberta512/best_model`。
- 溯源模型：RoBERTa 八分类，模型目录为 `outputs_en_family512/best_family_model`。
- 最终提交文件：`outputs_en_roberta512_family_deep/submit.jsonl`。

## 三、未上传内容

以下内容不属于源代码仓库主体，已通过 `.gitignore` 忽略：

- `train+testA/`
- `train+testA.zip`
- `outputs*/`
- `*.bin`
- `*.safetensors`
- `*.pt`
- `*.pth`
- `*.ckpt`
- `__pycache__/`

说明：原始数据集需从天池平台下载；训练完成后的模型权重和预测输出体积较大，不放入源代码仓库。

## 四、仓库用途说明

本仓库用于提交课程设计源代码，重点展示：

- 数据读取与预处理流程；
- RoBERTa 检测模型训练代码；
- RoBERTa 溯源模型训练代码；
- 测试集预测与联合提交文件生成代码；
- 多轮模型优化和高级探索代码；
- 实验结果、最终成绩和复现命令说明。

## 五、提交检查

上传前确认：

- [x] README 中最终成绩为 `0.9611 / 0.9859 / 0.8619`。
- [x] README 中训练命令使用 `roberta-base`、`max_length 512`。
- [x] 仓库未包含原始数据集。
- [x] 仓库未包含模型权重。
- [x] 仓库未包含训练输出目录。
- [x] 仓库未包含 Python 缓存文件。

