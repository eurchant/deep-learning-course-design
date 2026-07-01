# data_schema_report

## 数据文件列表
| 文件 | 字节数 | 自动判断角色 | 记录数 |
| --- | --- | --- | --- |
| `ccks2026-aigc-detection/docs/course_design_outline.md` | 7532 | document | 239 |
| `ccks2026-aigc-detection/README.md` | 8710 | document | 274 |
| `ccks2026-aigc-detection/requirements.txt` | 61 | unknown | 7 |
| `data_schema_report.md` | 7629 | document | 81 |
| `train+testA.zip` | 71299136 | archive | 不适用 |
| `train+testA/test_a_release.jsonl` | 20373144 | test | 12350 |
| `train+testA/train.jsonl` | 166729244 | train | 98800 |

## 自动判断的数据划分
- 训练集：`train+testA/train.jsonl`
- 验证集：未发现，需人工确认。
- 测试集：`train+testA/test_a_release.jsonl`
- 提交样例：未发现，需人工确认。

## 压缩包检查与解压建议
- `train+testA.zip`：原文件应保留，不建议删除。
  - 压缩包内文件：`train.jsonl`, `test_a_release.jsonl`
  - 如果尚未解压，建议解压到 `train+testA/`，保持压缩包内原始文件名不变。

## 文件详情：`ccks2026-aigc-detection/docs/course_design_outline.md`
- 自动判断角色：document
- 记录数：239
| 字段名 | 字段类型 | 出现行数 |
| --- | --- | --- |
| line | str | 未统计 |

前三条样本：
1. `{"line": "# 深度学习B课程设计 PPT 大纲"}`
2. `{"line": ""}`
3. `{"line": "## 第 1 页：封面"}`

## 文件详情：`ccks2026-aigc-detection/README.md`
- 自动判断角色：document
- 记录数：274
| 字段名 | 字段类型 | 出现行数 |
| --- | --- | --- |
| line | str | 未统计 |

前三条样本：
1. `{"line": "# CCKS2026 AIGC Detection Baseline"}`
2. `{"line": ""}`
3. `{"line": "本项目用于“天池 CCKS2026-任务六：大模型生成文本检测及溯源”和“深度学习B课程设计”。项目使用 PyTorch + Transformers 微调预训练语言模型，完成大模型生成文本检测三分类 baseline。"}`

## 文件详情：`ccks2026-aigc-detection/requirements.txt`
- 自动判断角色：unknown
- 记录数：7
| 字段名 | 字段类型 | 出现行数 |
| --- | --- | --- |
| line | str | 未统计 |

前三条样本：
1. `{"line": "torch"}`
2. `{"line": "transformers"}`
3. `{"line": "scikit-learn"}`

## 文件详情：`data_schema_report.md`
- 自动判断角色：document
- 记录数：81
| 字段名 | 字段类型 | 出现行数 |
| --- | --- | --- |
| line | str | 未统计 |

前三条样本：
1. `{"line": "# data_schema_report"}`
2. `{"line": ""}`
3. `{"line": "## 数据文件列表"}`

## 文件详情：`train+testA.zip`
- 自动判断角色：archive
- 记录数：不适用或未统计
- 压缩包内容：
  - `train.jsonl`
  - `test_a_release.jsonl`

## 文件详情：`train+testA/test_a_release.jsonl`
- 自动判断角色：test
- 记录数：12350
| 字段名 | 字段类型 | 出现行数 |
| --- | --- | --- |
| id | int | 12350 |
| split | str | 12350 |
| text | str | 12350 |

前三条样本：
1. `{"text": "Larry King, the iconic TV interviewer, will step aside from hosting of his prime time CNN show later this year, he said Tuesday. King, 76, made the announcement with a short posting to his Twitter account, citing his desire to spend more time with his wife and young children. \"I want to share some personal news with you. 25 years ago, I sat across this table from New York Governor Mario Cuomo for the first broadcast of Larry King Live. Now, decades later, I talked to the guys here at CNN and I told them I would like to end Larry King Live, the nightly show, this fall and CNN has graciously accepted, giving me more time for my wife and I to get to the kids' little league games,\" King wrote. \"I'm incredibly proud that we recently made the Guinness Book of World Records for ha...`
2. `{"text": "The Twenty Hoss Power Shay Down the dirt road, dust clouds billow, Twenty hosses, hooves a-throttle— The shay’s frame groans, wheels a-spinning, Harness bells a-jingling, ringing. Driver’s hands grip reins like iron, Passengers cheer, their voices high on Wind that stings the cheeks and tangles Hair like threads in sunlit angles. Each horse’s flank shines with sweat’s sheen, Mane tails fly with silver sheen— Power surges, ground beneath us quakes, No machine can match these shakes. We pass the barn where hay is stacked, Dogs bark loud, their tails a-wacked— This shay’s a beast of muscle, wood, A story that’s always understood. When the day fades to twilight’s glow, We’ll unhitch the team, let them slow— But the thunder of their hooves will play In the ghost of the twenty hoss ...`
3. `{"text": "The Chinese coverage of torch relay events—particularly those surrounding the Olympic Torch Relay—has been accused by Western reporters of being heavily biased, propagandistic, and selective in its portrayal of events. These criticisms intensified notably during the lead-up to the 2008 Beijing Olympics, when global protests against China’s human rights record, especially concerning Tibet, disrupted the relay in several international cities. Western journalists observed that Chinese state media largely omitted or downplayed these protests, instead emphasizing scenes of enthusiastic support, patriotic fervor, and the logistical success of the relay. Critics argued that Chinese coverage framed the relay as a symbol of national pride and unity, while portraying any dissent—particu...`

## 文件详情：`train+testA/train.jsonl`
- 自动判断角色：train
- 记录数：98800
| 字段名 | 字段类型 | 出现行数 |
| --- | --- | --- |
| family | int | 32000 |
| id | int | 98800 |
| label | int | 98800 |
| method | str | 34800 |
| model | str | 32000 |
| split | str | 98800 |
| text | str | 98800 |

标签值分布（最多扫描前 200000 行）：
| label | 数量 |
| --- | --- |
| 0 | 32000 |
| 1 | 32000 |
| 2 | 34800 |

前三条样本：
1. `{"text": "A review of the 2009 reboot of \"Friday the 13th\" reveals a franchise stripped of its original, crude potency. This invincible villain with his attitude toward pre-marital sex has changed. Essentially, the new \"Friday the 13th\" synthesizes Sean S. Cunningham's original low-budget formula with Marcus Nispel's contemporary, desensitized horror aesthetic. Nevertheless, despite its slick, ultra-polished production values, nudity, and carnage, this \"Friday\" lacks a shred of creativity. It is a film destined to disappoint almost every conceivable viewer. Gorehounds weaned on the \"Saw\" sagas will gripe about the lack of brutality. Everybody else will feel like they've suffered through a nightmare in a hospital emergency room. Prudes will carp about the soft-core porno scenes a...`
2. `{"text": "While the Stalingrad Front launched its offensive on 20 November, the 65th Soviet Army continued to apply pressure to the German 11th Corps along the northern shoulder of the Sixth Army's flank. The Red Army's 4th Tank Corps advanced beyond the German 11th Corps, while the 3rd Guards Cavalry Corps crashed into the German unit's rear. The German 376th Infantry Division and the Austrian 44th Infantry Division began to redeploy to face the enemy on their flanks, but were hindered by shortage of fuel.", "label": 0, "id": 2, "split": "train"}`
3. `{"text": "Nearly a quarter of patients waited longer than four hours in A&E last week, with just one hospital hitting its target. And huge numbers also faced long waits for a bed when A&E staff admitted them into hospital as emergency cases. There were more than 18,000 \"trolley waits\" of four hours or more last week. That suggests about one in five patients admitted for further treatment endured one of these long waits on trolleys and in hospital corridors - twice the rate normally seen. Some 485 of them were for more than 12 hours - treble the number seen during the whole of January last year. The figures come from a document compiled by NHS Improvement, one of the regulators in England, and show that this winter is proving to be the most difficult for more than a decade. Since the s...`

## 训练集字段说明
- `train+testA/train.jsonl` 字段：family(int), id(int), label(int), method(str), model(str), split(str), text(str)

## 测试集字段说明
- `train+testA/test_a_release.jsonl` 字段：id(int), split(str), text(str)

## 标签字段说明
- 本地训练数据存在 `label` 字段；标签含义不能仅凭文件内容确定，需人工确认。
- `train+testA/train.jsonl` label 分布：0: 32000, 1: 32000, 2: 34800

## 提交格式说明
- 当前目录未发现 submit sample / submission / sample 命名的提交样例文件。
- 因缺少提交样例，最终提交是否只需 `id,label`，或还需要 `source`/`model_family` 等字段，需人工确认。

## 当前项目适合的建模方案
- 当前训练数据含 `text` 与 `label` 字段，测试数据含 `text` 与 `id` 字段，适合先按文本分类任务微调 BERT/RoBERTa。
- 未发现独立验证集，建议从训练集按固定随机种子分层划分 validation；若比赛后续发布验证集，应优先使用官方划分。
- 不要猜测 label 的语义名称；训练时按数据中出现的整数标签建立 `label2id/id2label`，报告和论文中再依据官方说明确认含义。
- 训练集中出现 `method` 字段但不是每条样本都必然有；是否用于溯源或多任务学习需要结合官方任务说明人工确认。
- 因测试集未带 label，提交格式必须以官方提交样例或评测页要求为准；当前本地文件无法确认是否需要 `source`/`model_family` 字段。

## 需要人工确认的字段或标签含义
- `label` 的业务含义需要以官方赛题说明为准，不能只凭本地文件推断。
- `method`、`family`、`model` 是否为溯源任务目标字段，需要人工确认官方说明。
- 当前未发现提交样例，提交文件字段顺序、是否需要 `source`/`model_family` 等字段，需要人工确认。

## 最终采用的深度学习方案
- 使用本地 PyTorch + Transformers，不调用任何在线闭源大模型 API。
- 检测任务最终采用 `roberta-base` 进行三分类微调，最大长度设置为 512。
- 溯源任务最终采用 `roberta-base` 进行八分类微调，最大长度设置为 512。
- 自动按训练集标签建立 `label2id.json` 与 `id2label.json`，避免硬编码错误标签。
- 默认按 8:2 从训练集分层划分验证集，使用 accuracy 与 macro-F1 评估。
- 最终线上成绩为：总分 0.9611，检测分数 0.9859，溯源分数 0.8619。
- 在确认提交样例前，不固定最终 `submit.jsonl` 字段格式。
