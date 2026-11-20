# Memory Harness

## 三套记忆系统的真实运行

`memory_system/` 中的 MemAgent、MemoChat 和 ReasoningBank 共用同一条 pipeline。MemAgent 和 MemoChat 用拯救者上的 Qwen 处理记忆，ReasoningBank 用华为云 BGE-M3 检索已有记忆。三者的操作决策均使用华为云 `deepseek-v4.1-flash`，任务均由拯救者上的 `qwen3.5:4b-q4_K_M-memory32k` 回答。[接入说明](memory_system/README.md)

| 系统 | 实际调用次数（记忆 / 决策 / 任务） | 操作决策与任务结果 | 排序重放 |
| --- | --- | --- | --- |
| [MemAgent](runs/memagent.json) | 3 / 1 / 1 | NOOP，回答 Cedar Gate，1/1 | 只有一条工作记忆，反转顺序无变化，预期的排序变化检查为 fail |
| [MemoChat](runs/memochat.json) | 2 / 1 / 1 | NOOP，回答 Cedar Gate，1/1 | 摘要和选题均调用 Qwen，反转后顺序变化，目标证据仍可见 |
| [ReasoningBank](runs/reasoningbank.json) | 2 / 1 / 1 | NOOP，回答给出了 Cedar Gate 并附带解释，精确匹配得 0/1 | 3 条候选按余弦相似度排序，反转后顺序变化，目标证据仍可见 |

三次运行使用同一个英文开发样例。星期二更新了星期五玻璃展柜的送货入口，餐饮仍走旧入口。判分采用独立预设的门名。三份报告均复现了原始交付。NOOP 只执行原始任务一次。请求账单在 `cost_breakdown`，同一请求在轨迹中可以再次出现，按调用 ID 核算。此前 Python HTTPS 传输遇到的 TLS 错误保存在 `runs/attempts/`。成功运行使用系统 curl 并校验证书。

### 运行与重放

使用 Python 3.11+ 与 curl。可以在仓库根目录直接运行，也可先执行 `python -m pip install .`。华为云密钥从 `MAAS_API_KEY` 或终端隐藏输入读取。每次输出使用新文件名。

```sh
python -m memory_harness.cli pipeline --system memagent --output runs/memagent-new.json
python -m memory_harness.cli pipeline --system memochat --output runs/memochat-new.json
python -m memory_harness.cli pipeline --system reasoningbank --output runs/reasoningbank-new.json
python -m memory_harness.cli stage-replay --system memochat --from-report runs/memochat.json --output runs/replay-new.json
```

`pipeline` 包含两个入口。单独执行 `post-retrieval` 时，操作模型看到原始命中和实际交付视图。NOOP 运行一次任务，有效操作在独立环境中运行原始和修改两组。单独执行 `stage-replay` 时，终点为本地任务输入边界；`--from-report` 直接从持久化的候选与原交付重放，可断网执行。省略该参数则重新调用记忆系统生成候选。

`--case` 接受包含 `id`、`history`（有序文本块）、`question`、`accepted_answers`、`top_n` 的 JSON。ReasoningBank 也支持用 `--bank PATH.jsonl` 提供已有经验，此时问题、参考答案和 `top_n` 仍来自用例。`--config` 可按 `memory_pipeline`、`decision`、`task` 三个角色配置。聊天角色支持 `model`、`endpoint`、`protocol`、`temperature`、`max_tokens`、`timeout` 和 `seed`。ReasoningBank 的 `memory_pipeline` 固定使用华为云 BGE-M3，支持设置请求 `timeout`。工具任务可实现 `ports.Task`，通过独立 session 的 `execute` 处理工具并在 `score` 中检查业务状态。

### 框架入口

- `ContextPipeline` 保存最终消息、可见字段、位置和截断记录。`ViewEditor` 在交付视图上执行 U/R/P 编辑。多步提案在独立副本上按顺序校验，模型输出错误、能力不足、基线失配和任务执行错误分别记录。
- `StageReplayHarness` 接受基线、命名实验组和显式组对。`StagePipeline` 支持从 extract、organize、index、recall 或 rank 的已知输入恢复，按组重算下游，共享已经实现的随机前缀。三个接入都在截取 top_n 之前记录候选，供排序重放使用。五阶段注册与四组组合实验见 [test_harness.py](tests/test_harness.py)。
- `run_repeats` 可固定提案或重复决策。`PolicyLearner` 在离线开发集上通过显式编辑策略修订提示词。文件仓库保留父版本、编辑依据、具体成员和冻结证据。
- `SystemEvaluationHarness` 调度冻结版本的正常写入、检索和任务执行。`SystemRunner.version()` 固定源文件和模型配置，`freeze()` 绑定验证记录。先核对划分，再在独立会话中按计划配对；按会话和重复层级汇总正确率、超时与各成本指标的覆盖数。[可运行的评估与版本测试](tests/test_evaluation.py)

```sh
python -m unittest discover -s tests -p test_harness.py -v
python -m unittest discover -s tests -p test_evaluation.py -v
```

ReasoningBank 的历史查询支持使用华为云 BGE-M3 做余弦相似度检索。官方 WebArena JSONL 可以直接作为输入，参见[配置与检索示例](memory_system/README.md#华为云-bge-m3-向量检索)。

## 原有存储适配器与数据集实验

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
../agent-memory-trajectory/.venv/bin/python -B -m memory_harness.experiment \
  --backend langgraph-sqlite --task U17 --case U17_07 \
  --model Qwen2.5-0.5B-Instruct-Q4_K_M --output u17-rerun.json
```

`--task` 和 `--case` 从相邻项目的 `u01_u20_structured/v2` 选取任务与所属案例。支持 GT 不变、无语义关系的文本记忆案例：`ADD`、`DELETE`，以及映射为 `UPDATE` 的 `REWRITE`。当前数据集里，U11、U12、U16、U20 带有原始语义关系，因此暂不支持。入口不接收任意临时编辑、已有生产库或其他数据集。

两组沿用同一初始环境和 GT 检查器，分别注入 Adapter 读回的修改前后文本。语义、冲突和任务相关性不从案例名称自动推断。

输出单个 JSON，包含操作前后状态、实际送进模型的 Memory、工具调用和反馈、最终结果，以及独立的 `GT Change`、`Result Change`（任务环境结果）、`Trajectory Change`（工具调用及反馈序列、模型调用次数）。`comparable=false` 时不判定结果或轨迹变化；可对照的单次运行也只验证流程。CLI 只连接显式的本机回环服务，输出路径须未被占用。
