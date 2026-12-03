# TEAL 投稿数据包

此包包含论文实验所用的 HotpotQA 4,117 题主队列，以及 MuSiQue、NarrativeQA 跨数据集队列。HotpotQA 的 4,117 个 ID 取自冻结的主队列 ID 清单；原题、材料和后续问题来自归档数据表，并通过 `id` 与答卷和笔记关联。

## 文件与关联

- `data/HotpotQA_4117/questions.jsonl`：4,117 道原题、材料、参考答案及顺序排列的迁移题（`transfer`）。
- `data/HotpotQA_4117/answers.jsonl`：各实验条件的原题与迁移题作答，含模型原始回答、解析答案及 EM/F1。通过 `id`、`arm`、`question_index` 关联；0 为原题，1 起按 `transfer` 顺序对应迁移题。
- `data/HotpotQA_4117/notebooks.jsonl`：各实验条件的最终笔记，按 `id`、`arm` 关联。
- `data/HotpotQA_4117/frozen_4117_ids.csv` 和 `cohort_and_sources.csv`：队列来源及筛选依据。
- `data/MuSiQue/` 与 `data/NarrativeQA/`：对应公开数据集的实验样本、原题与迁移题、参考答案、模型答卷、笔记和来源记录。字段与逐题关联方式详见各自 `读我.md`。
- `code/teal_source/`：TEAL 六条件主实验的提示模板、条件流程、模型客户端、评分与运行入口。
- `code/build_submission_package.py`：从冻结导出文件构建数据包的脚本。
- `SHA256SUMS.csv`：包内文件的字节数、JSONL 记录数及 SHA-256。

## 六个主实验条件

| 条件名 | 流程含义 |
|---|---|
| `TEAL` | M1 讲授、M2 事实澄清与引证答疑、M3 事实优先定稿；答疑要求提供原文依据。 |
| `−M2` | 保留 M1 与 M3，移除事实澄清提问和答疑。 |
| `−M3` | 保留 M1 与 M2，使用一般总结方式定稿，不要求事实优先结构。 |
| `−M1 −M2` | 移除讲授与事实澄清问答，直接根据材料生成事实优先笔记。 |
| `−M1 −M2 −M3` | 移除三个机制模块，直接整理普通学习笔记。 |
| `−QR` | 保留 TEAL 流程，答疑不要求逐字引用原文，仍基于参考材料回答。 |

## 运行主实验源码

建议使用 Python 3.10 或更新版本。在包根目录执行。干跑不调用模型 API，输出为合成示例，不能作为论文实验结果：

```powershell
python code/teal_source/run_seven.py --items data/HotpotQA_4117/questions.jsonl --output work/teal_six_mock --mock
```

正式运行需要安装 `openai` 与 `tiktoken`，并配置兼容接口的 `LLM_API_KEY`；需要时可设置 `LLM_BASE_URL`。例如：

```powershell
python -m pip install openai tiktoken
$env:LLM_API_KEY = "<your-api-key>"
python code/teal_source/run_seven.py --items data/HotpotQA_4117/questions.jsonl --output work/teal_six_run01 --teacher "<model-id>" --student "<model-id>"
```

该命令会对 4,117 道样本执行完整流程并调用模型服务，调用量与费用取决于模型端点和运行配置。程序会在输出目录记录配置、源码摘要和逐题检查点；续跑需显式使用 `--resume`。当前默认教师和学生模型标识为 `MiniMax-M3`，可用 `--teacher`、`--student` 替换。API 提供方的模型快照可能变化，完整重生成结果不保证与归档答卷逐字相同。

## 数据与许可

原始数据归属及许可沿用各数据集发布方：HotpotQA 为 CC BY-SA 4.0，MuSiQue 为 CC BY 4.0，NarrativeQA 官方仓库标示 Apache-2.0。此处包含基于公开数据集整理/派生的子集及本研究生成的迁移题和模型输出；公开前请按各数据集许可保留署名、许可与来源链接，并确认派生内容的再分发要求。各许可与论文引用见 `DATA_SOURCES_AND_LICENSES.md`。

## 投稿说明

JSONL 为 UTF-8，每行一个 JSON 对象；CSV 为 UTF-8 with BOM。作答中的 `raw` 是归档模型原始输出，`pred` 是归档答案解析结果。EM/F1 是本研究保存的项目评分，跨数据集说明文件记录对应计分口径。原始公开数据集题目、研究者编写的迁移题和模型生成答卷在字段中明确分开。
