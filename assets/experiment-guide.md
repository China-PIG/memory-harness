# 实验运行与评估

## 运行与重放

以下命令从仓库根目录执行。使用 Python 3.11+ 与 curl。可以在仓库根目录直接运行，也可先执行 `python -m pip install .`。华为云密钥从 `MAAS_API_KEY` 或终端隐藏输入读取。每次输出使用新文件名。

```sh
python -m memory_harness.cli pipeline --system memagent --output runs/local/memagent-new.json
python -m memory_harness.cli pipeline --system memochat --output runs/local/memochat-new.json
python -m memory_harness.cli pipeline --system reasoningbank --output runs/local/reasoningbank-new.json
python -m memory_harness.cli stage-replay --system memochat --from-report runs/memochat.json --output runs/local/replay-new.json
```

`pipeline` 包含两个入口。单独执行 `post-retrieval` 时，操作模型看到原始命中和实际交付视图。NOOP 运行一次任务，有效操作在独立环境中运行原始和修改两组。单独执行 `stage-replay` 时，终点为本地任务输入边界；`--from-report` 直接从持久化的候选与原交付重放，可断网执行。省略该参数则重新调用记忆系统生成候选。

`--case` 接受包含 `id`、`history`（有序文本块）、`question`、`accepted_answers`、`top_n` 的 JSON。ReasoningBank 也支持用 `--bank PATH.jsonl` 提供已有经验，此时问题、参考答案和 `top_n` 仍来自用例。`--config` 可按 `memory_pipeline`、`decision`、`task` 三个角色配置。聊天角色支持 `model`、`endpoint`、`protocol`、`temperature`、`max_tokens`、`timeout` 和 `seed`。ReasoningBank 的 `memory_pipeline` 固定使用华为云 BGE-M3，支持设置请求 `timeout`。工具任务可实现 `ports.Task`，通过独立 session 的 `execute` 处理工具并在 `score` 中检查业务状态。

## 从诊断重放阶段

默认排序实验可以断网运行。提供 `--stage-rules` 后，入口会核对保存的诊断和候选证据，为命中的规则生成带依据的提案，再配对重放。规则未触发时记录 `no_proposal`。示例中，证据从候选到前 n 条时丢失会触发查询词重排；证据已交付时则检验从同一存储重新召回能否复现。使用 `--native-recall` 会调用记忆模型，阶段重放的终点始终是任务模型的输入。[示例规则](../examples/stage-rules.json)

```sh
python -m memory_harness.cli stage-replay --system reasoningbank \
  --from-report runs/review-001/reasoningbank.json --stage-rules examples/stage-rules.json \
  --native-recall --output runs/local/recall-check.json
```

每次重放记录真实可替换阶段、阶段耗时、缓存复用和可观测的模型调用量。多事件任务可用 `StageReplayHarness.run_events` 传入有序事件，各自保留查询、上下文和事件 ID。操作实验可把业务快照传给 `ContextPipeline.capture(..., decision_point=...)` 并由任务实现 `restore_point`。默认 QA 用例从任务起点恢复，两条路径在报告中分别记录。

## 修订和验证操作策略

`--repository` 指向内容寻址的策略与反馈目录，`--policy` 接收版本引用。单次开发实验可直接加载修订后的版本。批量比较需要先登记数据划分，使用同一份清单生成捕获记录和评估报告。

```sh
python -m memory_harness.policy_evaluation init --repository runs/local/policies
python -m memory_harness.cli pipeline --system memagent --repository runs/local/policies \
  --policy "$BASE_POLICY" --case dev-case.json --split-plan manifest.json --output runs/local/dev-policy.json
python -m memory_harness.policy_evaluation revise --repository runs/local/policies --parent "$BASE_POLICY" \
  --manifest manifest.json --edits edits.json --feedback runs/local/dev-policy.json
python -m memory_harness.policy_evaluation evaluate --repository runs/local/policies --manifest manifest.json \
  --subset validation --policy "$BASE_POLICY" --policy "$NEW_POLICY" --output runs/local/validation.json
```

`BASE_POLICY` 和 `NEW_POLICY` 分别取 `init` 和 `revise` 输出的引用。`manifest.json` 包含 `plan`、`cases` 和 `reports`。其中 `plan` 给出 `members`（用例 ID 对应 dev、validation 或 test）、`grouping_keys` 和 `source_version`，`cases` 是完整用例数组，`reports` 将用例 ID 映射到相对清单的报告路径。验证和测试用例可先用 `stage-replay --case … --split-plan …` 生成捕获报告。评估会核对捕获时的成员和计划引用。`edits.json` 是修订数组，每项包含 `kind`、`target`、`source`、`evidence_refs` 及该类型所需的 `value`。[修订格式与校验](../memory_harness/prompts.py)

策略比较在相同捕获上执行两个策略的实际选择。NOOP 计入计划，决策失败保留为不可评分。仅在所有验证配对都有分数时按正确率选定版本，平局保留预先指定的对照。验证报告写入冻结引用；候选胜出时，同时给出对照的冻结引用。留出测试使用同一清单、测试成员及冻结版本。操作分支的额外对照成本单独记录。

## 冻结系统与统计口径

`SystemRunner.version(initial_state=...)` 支持传入原生 `checkpoint.store`，各组每轮在独立工作区恢复。MemoChat 可固定 `extraction="window-v1"` 测试按窗口抽取，默认使用原生主题抽取。三个系统支持 `lexical-v1` 查询词重排；上下文支持原有交付方式、`unit-id-order-v1` 和 `whole-fields-v1`。融合在原生写入或读取里的阶段在报告中声明，独立替换索引或通用压缩器仍需系统提供实现。

完整重复中，每个任务等权。报告分别给出四格转换、序列数、分组与重复统计、可归因子集的净变化，以及成本和过程指标。有缺失时，`delta_accuracy` 按有分数的配对计算，`complete_plan_delta_accuracy` 留空，同时列出计划数和实际评分数。可选的 `expected_evidence` 字符串数组用于阶段核验和正常评估的可见证据覆盖率。[回归用例](../tests/test_pipeline_review.py)

## 框架入口

- `ContextPipeline` 保存最终消息、可见字段、位置和截断记录。`ViewEditor` 在交付视图上执行 U/R/P 编辑。多步提案在独立副本上按顺序校验，模型输出错误、能力不足、基线失配和任务执行错误分别记录。
- `StageReplayHarness` 接受基线、命名实验组和显式组对。`StagePipeline` 支持从 extract、organize、index、recall 或 rank 的已知输入恢复，按组重算下游，共享已经实现的随机前缀。三个接入都在截取 top_n 之前记录候选，供排序重放使用。五阶段注册与四组组合实验见 [test_harness.py](../tests/test_harness.py)。
- `run_repeats` 可固定提案或重复决策。`PolicyLearner` 在离线开发集上通过显式编辑策略修订提示词。文件仓库保留父版本、编辑依据、具体成员和冻结证据。
- `SystemEvaluationHarness` 调度冻结版本的正常写入、检索和任务执行。`SystemRunner.version()` 固定源文件和模型配置，`freeze()` 绑定验证记录。先核对划分，再在独立会话中按计划配对；按会话和重复层级汇总正确率、超时与各成本指标的覆盖数。[可运行的评估与版本测试](../tests/test_evaluation.py)

```sh
python -m unittest discover -s tests -p test_harness.py -v
python -m unittest discover -s tests -p test_evaluation.py -v
```

ReasoningBank 的历史查询支持使用华为云 BGE-M3 做余弦相似度检索。官方 WebArena JSONL 可以直接作为输入，参见[配置与检索示例](../memory_system/README.md#华为云-bge-m3-向量检索)。
