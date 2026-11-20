# Memory Harness

用同一个任务比较 MemAgent、MemoChat 和 ReasoningBank，记录检索到的记忆、实际交付给任务模型的内容、操作决策和任务得分。记忆操作由华为云 DeepSeek 决策，任务由拯救者上的 Qwen 执行。ReasoningBank 使用华为云 BGE-M3 检索。

## 快速开始

需要 Bash 和 Python 3.11+，在线运行还需要 curl 和对应的模型服务。启动脚本优先使用项目的 `.venv/bin/python`，其次使用 PATH 上的 `python3`。如果要运行含 SQLite 的完整测试，可在虚拟环境中执行 `python -m pip install -e '.[sqlite]'`。

```sh
./run.sh                              # 在内置 QA 用例上顺序运行三个系统
./run.sh pipeline --system memagent    # 单独运行一个系统
./run.sh stage-replay --from-report runs/review-001/reasoningbank.json
./run.sh --help
```

前两条命令从环境变量 `MAAS_API_KEY` 读取密钥，交互终端也可以隐藏输入一次。第三条命令自动识别报告中的系统并在本地重放，无需密钥。

## 运行自己的用例

```sh
./run.sh pipeline --system reasoningbank \
  --case examples/order-lookup.json --bank examples/reasoningbank.jsonl
```

`--case` 提供问题、历史、可接受答案和 `top_n`。`--bank` 为 ReasoningBank 指定已有经验库。`--config`、`--policy`、`--repository`、`--split-plan` 和阶段重放参数与单系统 Python CLI 共用。查看三种入口和策略验证的用法。[实验运行与评估](assets/experiment-guide.md)

每次启动会在项目的 `runs/local/<时间戳>-<随机后缀>/` 下为每个系统保存一份 JSON。可用 `--output-dir DIR` 指定批次的父目录，或用 `--output FILE` 为单系统指定新文件。命令行传入的相对路径以当前工作目录为准。

终端汇总每个系统的状态、决策、得分和报告路径。`[0]` 表示运行完成且答案未通过用例的匹配规则；操作对照的两个分数依次属于原始分支和干预分支。某个系统执行失败时，批次继续运行后续系统，最后以非零状态退出。

## 项目结构

| 位置 | 用途 |
| --- | --- |
| [run.sh](run.sh) | 从工作区启动单个系统或顺序运行整个批次 |
| [memory_harness/](memory_harness/) | `launcher.py` 调度批次，`cli.py` 处理单系统参数和模型配置，`pipeline.py` 编排实验，`evaluation.py` 和 `policy_evaluation.py` 负责评估 |
| [memory_system/](memory_system/README.md) | 三种记忆系统的实现、模型客户端和接入说明 |
| [examples/](examples/) | 可直接传给启动脚本的任务、ReasoningBank 经验库和阶段规则 |
| [runs/](runs/README.md) | 已保存的真实运行、回归报告与本地批次 |
| [assets/](assets/) | [框架设计](assets/memory-harness-framework.md)、[代码设计](assets/memory-harness-code-framework.md)、流程图和 [SQLite 实验说明](assets/sqlite-experiment.md) |
| [tests/](tests/) | 核心逻辑、模型回放、系统接入和启动脚本的回归测试 |

安装 SQLite 测试依赖后，在项目根目录执行 `python -m unittest discover -s tests -v`。
