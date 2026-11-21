# 实验运行与评估

## 运行与重放

以下命令从仓库根目录执行。使用 Python 3.11+ 与 curl。可以在仓库根目录直接运行，也可先执行 `python -m pip install .`。华为云密钥优先从 `MAAS_API_KEY` 读取，macOS 还支持登录钥匙串，交互终端可隐藏输入。每次输出使用新文件名。[本地密钥设置](../README.md#启动实验)

```sh
python -m memory_harness.cli pipeline --system memagent --output runs/local/memagent-new.json
python -m memory_harness.cli pipeline --system memochat --output runs/local/memochat-new.json
python -m memory_harness.cli pipeline --system reasoningbank --output runs/local/reasoningbank-new.json
python -m memory_harness.cli stage-replay --system memochat --from-report runs/memochat.json --output runs/local/replay-new.json
```

`pipeline` 包含两个入口。单独执行 `post-retrieval` 时，操作模型看到原始命中和实际交付视图。NOOP 运行一次任务，有效操作在独立环境中运行原始和修改两组。单独执行 `stage-replay` 时，终点为本地任务输入边界；`--from-report` 直接从持久化的候选与原交付重放，可断网执行。省略该参数则重新调用记忆系统生成候选。

同一份检索快照可以重复执行。例如，以下命令调用一次决策模型，再按预定种子独立运行三次任务。换成 `redraw` 会逐次重新决策。两个模式都按角色配置的起始种子递增任务种子，未指定时从 0 开始，每次配对的两臂使用相同任务种子。

```sh
./run.sh post-retrieval --system memagent --repeats 3 --decision-mode fixed
```

重复报告的 `reports` 保留逐次轨迹与失败，`observed_task_scores` 汇总实际选择后的任务得分。`repeat_variation` 只统计已验证暴露的配对分差，列出有效数、均值与样本标准差。NOOP 单臂单独计数。`quality_outcomes` 和 `efficiency_outcomes` 分别统计正确性和效率，原有 `outcomes` 仍按综合结果计数。`repeat_status_counts` 给出已执行重复的状态分布。任务模型报错时保留其轨迹、缺失分数和其他重复的有效得分，批次状态为 `incomplete`，CLI 返回非零。提案执行后没有产生改动时，沿用 `unchanged`。新策略要求决策给出简短的证据依据，历史策略按原提示词和输出格式重放。

`--case` 接受包含 `id`、`history`（有序文本块）、`question`、`accepted_answers`、`top_n` 的 JSON。ReasoningBank 也支持用 `--bank PATH.jsonl` 提供已有经验，此时问题、参考答案和 `top_n` 仍来自用例。`--config` 可按 `memory_pipeline`、`decision`、`task` 三个角色配置。聊天角色支持 `model`、`endpoint`、`protocol`、`temperature`、`max_tokens`、`timeout` 和 `seed`。ReasoningBank 的 `memory_pipeline` 固定使用华为云 BGE-M3，支持设置请求 `timeout`。工具任务可实现 `ports.Task`，通过独立 session 的 `execute` 处理工具并在 `score` 中检查业务状态。

## 从诊断重放阶段

默认排序实验可以断网运行。提供 `--stage-rules` 后，入口会核对保存的诊断和候选证据，为命中的规则生成带依据的提案，再配对重放。规则未触发时记录 `no_proposal`。示例中，证据从候选到前 n 条时丢失会触发查询词重排；证据已交付时则检验从同一存储重新召回能否复现。使用 `--native-recall` 会调用记忆模型，阶段重放的终点始终是任务模型的输入。[示例规则](../examples/stage-rules.json)

```sh
python -m memory_harness.cli stage-replay --system reasoningbank \
  --from-report runs/review-001/reasoningbank.json --stage-rules examples/stage-rules.json \
  --native-recall --output runs/local/recall-check.json
```

可以显式指定组合实验。下面的计划读取同一份 ReasoningBank 存储，分别替换历史查询召回、候选排序，再同时替换两者。查询词召回只保留有共同词的历史查询，按重合词数排序。这条命令可离线执行。

若要在独立任务上评估该候选方案，可用 `runner.version(recall="query-overlap-v1", rank="lexical-v1")` 冻结相同的召回和排序实现，按正常链路执行。

```sh
./run.sh stage-replay --from-report runs/review-001/reasoningbank.json \
  --stage-plan examples/recall-rank-plan.json
```

多次检索的录制文件可在顶层提供 `system`、`case`、`upstream_commit` 和有序的 `retrieval_events`。每个事件包含独立的 `event_id`、`checkpoint` 和 `snapshot`，可另给该事件的 `expected_evidence`。同一条重放命令会逐事件输出各组的记忆轨迹。后续查询取自原录制。

已有开发集配对报告时，可给 `stage-replay --from-report` 加 `--intervention-evidence`。入口要求可归因的配对已验证交付，且任务得分由 0 升为 1，然后为保留的字面证据和原始命中能够支持的可见字段生成候选检查，保留决策、实际编辑及任务反馈的引用。关系含义、有效期解释及跨任务适用性仍需研究者给出独立依据。

对 `fixed` 重复报告，自动交接采用保守筛选。每次配对都须完成且验证了同一项干预，至少一次得分提高，其余各次得分持平或提高。两臂都答对而成本下降时，仅记录效率提升。交接依据的 `quality_outcomes`、`efficiency_outcomes` 和反馈引用可以逐次回查；得分退化或无法判定的配对不进入自动交接。

有业务状态的任务可向 `run_pipeline` 传入 `task` 和正在决策点上的 `decision_session`。捕获时复制业务状态并计算引用，两臂各由 `task.restore_point(point)` 恢复后核对引用。默认 QA 从任务起点恢复。

### 核对证据与搜索补丁

普通 `pipeline` 会自动将逐阶段的证据位置写入 `stage_replay.comparisons[].evidence_journeys`。`a` 与 `b` 对应比较中声明的两臂。候选和排序名次从 1 起算，最终交付的 span 下标从 0 起算。每项字面检查的 `checked_refs` 给出检查范围，`observed_refs` 给出实际命中的来源，`match_count` 按 span 计数。字段语义版本为 2。读取旧录制并生成规则提案时，会先按旧语义核对原诊断，再生成新版诊断。

```sh
./run.sh stage-replay --from-report runs/review-001/reasoningbank.json \
  --top-n 1,2,3 --check --output runs/local/rank-check.json
./run.sh stage-replay --from-report runs/review-001/reasoningbank.json \
  --search --output runs/local/patch-search.json
```

第一条保留录制的基线和反转比较，在 `sensitivity.sweep` 中另列每种排序、每个 k 的实际命中和交付结果。`min_k` 以证据要求的内容引用为键。此例 `history-2` 排第 2，原生与词法排序在 k=1 时都无法交付 Cedar Gate。整份载荷的相等性和字符预算在每个 k 的 `payload_checks` 中单列，保留实际通过或失败的结果；证据阈值 `min_k` 只汇总证据检查。请求的所有 k 都超出范围时，`tested=[]` 且扫描状态为 `not_applicable`。门禁检查声明的比较，扫描中用于定位失效边界的 k=1 仍正常记入报告。`--check` 遍历所有事件，必需检查失败会以非零状态退出，失败项见 `regression_check.failures`；交付失败项的 `check.expectation_ref` 是同一比较中 `checks[].expectation` 的内容引用。门禁将重新构建的基线与捕获快照中的原始载荷比较。

第二条从本次可用的离线策略中枚举单阶段和组合补丁。`search.candidates` 给出修复数、退化数、未知项和交付差异。`search.top` 列出基线能复现、确有交付改善且满足必需检查的实验组，优先列出阶段数较少的补丁。上述录制在原 k 下已交付目标，所以修复列表为空。Python 调用可用 `rank_replay(..., top_n_sweep=[1, 2, 3], search=True)`；有字段、关系或必需保留项时通过 `expectations` 传入完整检查数组。`expectation_counts.requested/unique` 分别记录输入条数与按完整内容去重后的条数，同一检查在提案、搜索与扫描中计一次。此接口以录制候选为输入，传入 `StageCheckpoint` 会报告 `unsupported`；有阶段工厂的重放使用 `StageReplayHarness`。与已获益开发配对交接时可组合 `--search --intervention-evidence`。

### 聚合与修订阶段规则

```sh
python -m memory_harness.stage_aggregation --from-dir runs/review-001 \
  --output runs/local/recorded-summary.json
```

聚合旧录制得到 4 份报告、1 个开发任务、3 个去重后的检索事件与 3 个默认比较。旧报告保留当时的检查语义；要汇总新版探针和扫描，先将重放报告保存到另一个目录，再用该目录作为输入。按语义版本查看 `by_system[system].stages`，按来源回查 `observations` 和 `sources`。同一事件上扫描多个 k 不增加任务数。可用 Python 接口 `aggregate_reports([(source, report), ...])` 直接消费内存中的报告。

阶段规则可用 `goal` 声明修复交付或复现阶段输出，用 `dropped_stage` 限定证据丢失的阶段。以规则方式执行时，`learning_records` 关联实际提案、规则集版本、规则及交付反馈；使用 `--repository` 时这些内容均可按引用读取。`untriggered_rules`、`unavailable_proposals` 和已执行提案的 `rule_outcome` 分别记录。基线未复现或必需观测缺失时，结果保留为未知。[规则示例](../examples/stage-rules.json)

下面的修订命令读取显式提供的新规则数组 `revised-rules.json`。反馈须来自使用同一父规则集和同一份登记清单生成的开发运行。输出包含父版本、开发证据、规则结果计数及新规则，可作为下一次 `--stage-rules` 输入。验证集选定最终候选后，再将相应的记忆系统版本交给正常任务评估。

```sh
python -m memory_harness.stage_aggregation --parent examples/stage-rules.json \
  --revised revised-rules.json --manifest manifest.json --feedback dev-rule-report.json \
  --output runs/local/stage-rule-revision.json
```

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

修订策略的反馈输入来自开发集的 `post-retrieval` 或 `pipeline` 运行。策略比较在相同捕获上执行两个策略的实际选择。NOOP 计入计划，决策失败保留为不可评分。配对核对决策执行器和种子，报告注明配置和服务返回的模型身份。不同执行器分别汇总。仅在同一执行器的所有验证配对都有分数时按正确率选定版本，平局保留预先指定的对照。验证记录与冻结记录均注明执行器，冻结的研究对象是策略。额外对照臂的调用量、令牌数和观测覆盖数按策略单独汇总。

## 冻结系统与统计口径

正式评估默认从空存储启动。要使用预构建存储，先调用 `runner.capture_initial_state(repository, source_case)` 从有日期的开发或验证历史在空工作区写入原生快照。将 `ref(snapshot)` 加入 `SplitPlan.initial_store_refs[source_case["id"]]` 列表，为所有成员登记 `history_cutoffs`。调用 `runner.version(initial_state=snapshot)` 后，由同一划分的验证记录绑定 `plan_ref=ref(split)` 并冻结版本。评估在模型调用前核对存储、来源版本、历史内容和目标截止。旧版裸存储字符串可用于局部重放，正式比较需要登记来源。

MemoChat 可固定 `extraction="window-v1"` 测试按窗口抽取，默认使用原生主题抽取。三个系统支持 `lexical-v1` 查询词重排，上下文支持原有交付方式、`unit-id-order-v1` 和 `whole-fields-v1`。阶段计划会检查原生融合边界。任务评分使用二元口径，`TaskCriteria` 在执行前检查评分尺度及主成本指标，缺测成本标为未知。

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

## SQLite 存储适配器与数据集实验

统一接口：`read_state()`、`capabilities()`、`apply_operation()`。`MemoryState` 用 `U` 表示记忆单元，`R` 表示语义关系，`P` 表示组织；未映射的原生字段保存在 `native`。缺失字段不出现在 `Unit.fields`，显式空值为 `None`。成功的操作返回实际读回的前后状态和四项标签；默认不从机械变化推断语义或冲突。

在 Python 3.11+ 虚拟环境中安装 SQLite 适配器的依赖后，即可运行完整测试。

```sh
python -m pip install -e '.[sqlite]'
python -m unittest discover -s tests -v
```

```python
from pathlib import Path
from memory_harness.adapters import LangGraphSQLiteAdapter
from memory_harness.core import Attribute, Kind, Operation, Scope

adapter = LangGraphSQLiteAdapter(Path("demo.sqlite"), ("harness", "demo"))
print(adapter.capabilities())
receipt = adapter.apply_operation(Operation(
    Kind.ADD, Scope.UNIT, ("rule",), {Attribute.CONTENT: "已审核的条目才能完成"}
))
print(receipt.status, receipt.labels and receipt.labels.to_dict())
print(adapter.read_state().to_dict())
```

| 后端 | U 与 P | 可写范围 |
| --- | --- | --- |
| `LangGraphSQLiteAdapter(path, namespace)` | 一个原生 key 对应一个 U；指定的精确命名空间是 P 中的分组。映射 JSON 的 `content`，保留其他值，记录写入前后的原生时间戳。 | `ADD`、`UPDATE` 只接收 `Content`；`DELETE` 按 key。原生 `put` 会重置行时间戳，命名空间和 key 保持不变。只适用于无向量索引、无 TTL 的 SQLite Store。 |

SQLite 存储实验使用专用命名空间和单写入者。适配器支持上表列出的三种单元操作。

运行 SQLite 数据集对照实验需要相邻的 `agent-memory-trajectory` 项目提供任务和模拟器。先启动支持 OpenAI Chat Completions 工具调用的本地模型服务。已用 [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md) 和 [Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 验证：

```sh
llama-server -m /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --alias Qwen2.5-0.5B-Instruct-Q4_K_M --host 127.0.0.1 --port 18081 \
  --jinja --reasoning off -c 4096 --parallel 1

# 在另一个终端，从本项目目录运行：
mkdir -p runs/local
../agent-memory-trajectory/.venv/bin/python -B -m memory_harness.experiment \
  --backend langgraph-sqlite --task U17 --case U17_07 \
  --model Qwen2.5-0.5B-Instruct-Q4_K_M --output runs/local/u17-rerun.json
```

`--task` 和 `--case` 从相邻项目的 `u01_u20_structured/v2` 选取任务与所属案例。支持 GT 不变、无语义关系的文本记忆案例：`ADD`、`DELETE`，以及映射为 `UPDATE` 的 `REWRITE`。当前数据集里，U11、U12、U16、U20 带有原始语义关系，因此暂不支持。入口不接收任意临时编辑、已有生产库或其他数据集。

两组沿用同一初始环境和 GT 检查器，分别注入 Adapter 读回的修改前后文本。语义、冲突和任务相关性不从案例名称自动推断。

输出单个 JSON，包含操作前后状态、实际送进模型的 Memory、工具调用和反馈、最终结果，以及独立的 `GT Change`、`Result Change`（任务环境结果）、`Trajectory Change`（工具调用及反馈序列、模型调用次数）。`comparable=false` 时不判定结果或轨迹变化；可对照的单次运行也只验证流程。CLI 只连接显式的本机回环服务，输出路径须未被占用。

已保存的 U17 运行可用于核对报告字段。[U17 对照报告](../runs/sqlite/u17-comparison.json)
