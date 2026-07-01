# 最终归档检查清单

项目名称：基于 RoBERTa 的大模型生成文本检测及溯源模型设计与实现

## 已完成文件清单

### 项目说明与依赖

- [x] `README.md`
- [x] `requirements.txt`
- [x] `.gitignore`

### 核心代码

- [x] `src/config.py`
- [x] `src/train.py`
- [x] `src/train_family.py`
- [x] `src/predict.py`
- [x] `src/predict_joint.py`
- [x] `src/evaluate.py`
- [x] `src/dataset.py`
- [x] `src/utils.py`

### 辅助脚本

- [x] `scripts/inspect_data.py`
- [x] `scripts/generate_course_materials.py`

### 课程设计文档

- [x] `docs/experiment_summary.md`
- [x] `docs/course_design_ppt_outline.md`
- [x] `docs/final_checklist.md`

### 实验输出

- [x] `outputs/logs/train_log.csv`
- [x] `outputs/logs/family_train_log.csv`
- [x] `outputs/classification_report.txt`
- [x] `outputs/figures/loss_curve.png`
- [x] `outputs/figures/accuracy_curve.png`
- [x] `outputs/figures/f1_curve.png`
- [x] `outputs/figures/confusion_matrix.png`
- [x] `outputs/submit.jsonl`
- [x] `outputs/submit_label_only.txt`
- [x] `outputs/predict_preview.csv`

## 未上传 Gitee 的大文件清单

以下文件或目录已在 `.gitignore` 中配置忽略，不建议上传到 Gitee：

- `train+testA/`
- `train+testA/train.jsonl`
- `train+testA/test_a_release.jsonl`
- `train+testA.zip`
- `outputs/best_model/`
- `outputs/best_family_model/`
- `outputs/best_model/model.safetensors`
- `outputs/best_family_model/model.safetensors`
- `*.pth`
- `*.pt`
- `*.bin`
- `*.safetensors`
- `*.ckpt`

说明：原始数据集需从天池平台下载；训练完成后的模型默认保存到 `outputs/best_model/`。由于数据集和模型权重文件较大，Gitee 仓库仅保留源代码、实验日志、图表、分类报告和预测结果。

## 课程设计提交材料清单

建议提交或展示以下材料：

- `README.md`：项目背景、数据说明、模型方法、训练参数、实验结果、复现命令和仓库说明。
- `requirements.txt`：Python 依赖列表。
- `src/`：训练、评估、预测和数据处理源码。
- `scripts/`：数据检查与课程材料生成脚本。
- `docs/experiment_summary.md`：本次训练结果总结。
- `docs/course_design_ppt_outline.md`：不少于 20 页的 PPT 详细页面大纲。
- `docs/final_checklist.md`：最终归档检查记录。
- `outputs/logs/train_log.csv`：训练日志。
- `outputs/logs/family_train_log.csv`：family 溯源模型训练日志。
- `outputs/classification_report.txt`：验证集分类报告。
- `outputs/figures/*.png`：loss、accuracy、macro-F1 曲线和混淆矩阵。
- `outputs/submit.jsonl`：测试集预测结果。
- `outputs/submit_label_only.txt`：标签单列预测结果。
- `outputs/predict_preview.csv`：预测预览。

## 代码编译检查

已执行以下命令，所有 Python 文件均通过编译检查：

```powershell
python -m py_compile src\config.py src\dataset.py src\utils.py src\train.py src\evaluate.py src\predict.py scripts\inspect_data.py scripts\generate_course_materials.py
```

## Gitee 上传建议命令

首次初始化仓库：

```powershell
git init
git add README.md requirements.txt .gitignore src scripts docs outputs\logs\train_log.csv outputs\classification_report.txt outputs\figures outputs\submit.jsonl outputs\submit_label_only.txt outputs\predict_preview.csv
git commit -m "完成RoBERTa文本检测课程设计项目归档"
git branch -M master
git remote add origin <你的Gitee仓库地址>
git push -u origin master
```

如果仓库已经初始化：

```powershell
git status
git add README.md requirements.txt .gitignore src scripts docs outputs\logs\train_log.csv outputs\classification_report.txt outputs\figures outputs\submit.jsonl outputs\submit_label_only.txt outputs\predict_preview.csv
git commit -m "补充课程设计最终归档材料"
git push
```

上传前建议执行：

```powershell
git status --ignored
```

重点确认 `train+testA/`、`train+testA.zip` 和 `outputs/best_model/` 处于 ignored 状态，避免上传原始数据和模型权重。

## PPT 制作建议

- 按 `docs/course_design_ppt_outline.md` 制作，建议保留 20-27 页。
- 前 4 页讲清楚研究背景、问题定义、项目目标和技术路线。
- 数据部分展示训练集/测试集规模、标签分布和文本长度统计。
- 方法部分突出 RoBERTa/BERT 预训练模型微调、tokenizer 编码、三分类输出头和交叉熵损失。
- 实验部分插入 `outputs/figures/loss_curve.png`、`accuracy_curve.png`、`f1_curve.png` 和 `confusion_matrix.png`。
- 结果页突出 accuracy=0.9072、macro_f1=0.9079、loss=0.3014。
- 总结页说明项目不上传原始数据和模型权重，仅保留代码、日志、图表和预测结果，体现可复现性与规范归档。
