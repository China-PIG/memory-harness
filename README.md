# Memory Harness V1

统一接口：`read_state()`、`capabilities()`、`apply_operation()`。`MemoryState` 用 `U` 表示记忆单元，`R` 表示语义关系，`P` 表示组织；未映射的原生字段保存在 `native`。缺失字段不出现在 `Unit.fields`，显式空值为 `None`。成功的操作返回实际读回的前后状态和四项标签；默认不从机械变化推断语义或冲突。

本机已有相邻 `agent-memory-trajectory` 项目及其虚拟环境，从本目录可直接运行：

```sh
../agent-memory-trajectory/.venv/bin/python -B -m unittest discover -s tests -v
```

也可以在 Python 3.11+ 虚拟环境中运行 `python -m pip install -e '../agent-memory-trajectory' -e '.[sqlite]'`。只使用统一核心时，`pip install -e .` 即可。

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
| `ReasoningBankAdapter(Path("bank-dir"))` | 一个 `task_id` 对应一条检索记录；P 保留 bank 的原生记录顺序和每条记录的块数。检索 `query`、学习结果 `status`、原始块及其他元数据可追溯；它们不会自动变成 Condition 或 Validity。 | `ADD` 需完整的原生 Markdown `Content` 块及 `query` 和 `status`（`success` / `fail`）；`UPDATE` 只改块内容；`DELETE` 按 ID 删除。复用相邻项目的本地 ReasoningBank 持久化接口。 |
| `LangGraphSQLiteAdapter(path, namespace)` | 一个原生 key 对应一个 U；指定的精确命名空间是 P 中的分组。映射 JSON 的 `content`，保留其他值，记录写入前后的原生时间戳。 | `ADD`、`UPDATE` 只接收 `Content`；`DELETE` 按 key。原生 `put` 会重置行时间戳，命名空间和 key 保持不变。只适用于无向量索引、无 TTL 的 SQLite Store。 |

请使用专用 bank 或命名空间，单写入者运行。两套 Adapter 都没有可映射的原生语义关系，也不支持 `LINK`、`UNLINK`、`SPLIT`、`MERGE` 或直接修改 P。

运行一次真实对照：先启动支持 OpenAI Chat Completions 工具调用的本地模型服务。已用 [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md) 和 [Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 验证：

```sh
llama-server -m /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --alias Qwen2.5-0.5B-Instruct-Q4_K_M --host 127.0.0.1 --port 18081 \
  --jinja --reasoning off -c 4096 --parallel 1

# 在另一个终端，从本项目目录运行：
../agent-memory-trajectory/.venv/bin/python -B -m memory_harness.experiment \
  --backend langgraph-sqlite --task U17 --case U17_07 \
  --model Qwen2.5-0.5B-Instruct-Q4_K_M --output u17-rerun.json

# 换成 ReasoningBank，执行 U15 的删除案例：
../agent-memory-trajectory/.venv/bin/python -B -m memory_harness.experiment \
  --backend reasoningbank --task U15 --case U15_05 \
  --model Qwen2.5-0.5B-Instruct-Q4_K_M --output u15-delete.json
```

`--task` 和 `--case` 从相邻项目的 `u01_u20_structured/v2` 选取任务与所属案例。支持 GT 不变、无语义关系的文本记忆案例：`ADD`、`DELETE`，以及映射为 `UPDATE` 的 `REWRITE`。当前数据集里，U11、U12、U16、U20 带有原始语义关系，因此暂不支持。入口不接收任意临时编辑、已有生产库或其他数据集。

两组沿用同一初始环境和 GT 检查器，分别注入 Adapter 读回的修改前后文本。ReasoningBank 使用原生块保存案例文本，注入时解出原文；块标题和原生元数据不进入模型，也不运行后端检索或学习。语义、冲突和任务相关性不从案例名称自动推断。

输出单个 JSON，包含操作前后状态、实际送进模型的 Memory、工具调用和反馈、最终结果，以及独立的 `GT Change`、`Result Change`（任务环境结果）、`Trajectory Change`（工具调用及反馈序列、模型调用次数）。`comparable=false` 时不判定结果或轨迹变化；可对照的单次运行也只验证流程。CLI 只连接显式的本机回环服务，输出路径须未被占用。
