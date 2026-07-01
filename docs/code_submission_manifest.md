# 课设源代码提交清单

本文件夹用于提交“深度学习 B 课程设计”的源代码仓库，保留了可复现实验所需的主代码、辅助脚本和模型探索代码，未包含原始数据集、训练输出目录和模型权重文件。

## 一、主代码

主代码位于 `src/` 目录，负责数据读取、深度学习模型训练、验证评估、预测和提交文件生成。

| 文件 | 作用 |
| --- | --- |
| `src/config.py` | 项目基础配置 |
| `src/dataset.py` | JSONL 数据集读取、文本编码和 Dataset 构建 |
| `src/train.py` | RoBERTa 检测模型训练，完成 label 三分类 |
| `src/train_family.py` | RoBERTa 溯源模型训练，完成 family 八分类 |
| `src/predict.py` | 单模型预测脚本 |
| `src/predict_joint.py` | 检测模型和溯源模型联合预测，生成最终提交文件 |
| `src/evaluate.py` | 本地验证集评估 |
| `src/utils.py` | 随机种子、日志、文件读写等公共工具函数 |

## 二、对照实验与优化探索代码

以下代码同样位于 `src/` 目录，用于记录模型迭代、误差修正、传统 baseline、后处理调参和集成探索过程。其中 TF-IDF、SVM 等传统方法仅作为对照实验，不作为最终主方法；最终提交主方法仍为 RoBERTa 深度学习模型。

| 文件 | 作用 |
| --- | --- |
| `src/train_family_hierarchical.py` | 传统特征分层溯源对照实验 |
| `src/train_family_chunk.py` | 传统特征长文本分块对照实验 |
| `src/train_family_advanced.py` | 传统特征溯源增强对照实验 |
| `src/train_family_hard_specialist.py` | 传统特征难分类别 specialist 对照实验 |
| `src/predict_family_candidates.py` | family 候选预测分析 |
| `src/predict_joint_roberta_bias.py` | RoBERTa 预测结果偏置修正实验 |
| `src/predict_joint_detect_ensemble.py` | 检测模型集成预测实验 |
| `src/tune_detect_bias.py` | 检测阈值和类别偏置调参 |
| `src/tune_detect_ensemble.py` | 检测集成调参 |
| `src/evaluate_family_ensemble.py` | 溯源集成评估 |

## 三、辅助脚本

辅助脚本位于 `scripts/` 目录，用于数据检查、提交文件检查和实验结果整理。

| 文件 | 作用 |
| --- | --- |
| `scripts/inspect_data.py` | 数据集字段、标签分布和样本内容检查 |
| `scripts/check_submission_format.py` | 检查提交文件 JSONL 格式是否符合天池要求 |
| `scripts/make_submit_with_family.py` | 辅助生成带 family 字段的提交文件 |
| `scripts/generate_label_profile.py` | 生成标签分布统计说明 |

## 四、根目录文件

| 文件 | 作用 |
| --- | --- |
| `README.md` | 项目说明、环境配置、训练预测命令和最终结果 |
| `requirements.txt` | Python 依赖 |
| `data_schema_report.md` | 数据字段和标签说明 |
| `.gitignore` | 忽略数据、模型权重、训练输出和缓存文件 |

## 五、训练结果与可视化文件

| 文件 | 作用 |
| --- | --- |
| `docs/results/detection_train_log.csv` | 检测模型训练日志 |
| `docs/results/family_train_log.csv` | 溯源模型训练日志 |
| `docs/results/final_score_summary.md` | 最终成绩和文件说明 |
| `docs/results/joint_submit_preview.csv` | 最终提交结果预览 |
| `docs/results/submit_preview_50.jsonl` | JSONL 提交格式预览 |
| `docs/results/final_submit.jsonl` | 最终线上提交文件完整副本 |
| `docs/figures/detection_training_curve.png` | 检测模型训练曲线 |
| `docs/figures/family_training_curve.png` | 溯源模型训练曲线 |
| `docs/model_configs/detection_config.json` | 检测模型结构配置 |
| `docs/model_configs/family_config.json` | 溯源模型结构配置 |

## 六、未提交内容说明

以下内容体积较大或涉及比赛数据，不放入源代码仓库：

- `train+testA/`
- `train+testA.zip`
- `outputs*/`
- `*.bin`
- `*.safetensors`
- `*.pt`
- `*.pth`
- `*.ckpt`
- `__pycache__/`
