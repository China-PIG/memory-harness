# 记忆系统接入

## MemoryData 的 LLM 系统

本目录固定使用 MemoryData 提交 `bdbe698f776d921ac791d1b07c0a7fc65a8bb4bb`。筛选条件是写入、读取和作答时只需聊天模型。普通文件、JSON 和排序可在本地运行。选取两种能实际形成记忆、且读取方式不同的实现。[MemoryData 方法表](https://github.com/OpenDataBox/MemoryData/blob/bdbe698f776d921ac791d1b07c0a7fc65a8bb4bb/README_ZH.md)

| 系统 | 原实现与接入点 | 本项目使用的配置 |
| --- | --- | --- |
| MemAgent | 每次查询从初始空记忆开始，把当前问题、上一轮记忆和当前历史块送入 LLM，最后用最终工作记忆作答。[原循环](https://github.com/OpenDataBox/MemoryData/blob/bdbe698f776d921ac791d1b07c0a7fc65a8bb4bb/methods/memagent/recurrent.py) | 复用原始更新和回答模板，接收预先切分的有序文本块，把最终回答调用放到 Harness 的上下文交付边界。原实现按 tokenizer 切块，本次以三条历史记录为三块。写入的原文与按查询生成的工作记忆分别保留。 |
| MemoChat | 将一个对话窗口归纳成主题、摘要及其原文范围，保存 JSON。查询时 LLM 从主题列表选项，连同相关片段和最近对话返回。[原运行时](https://github.com/OpenDataBox/MemoryData/blob/bdbe698f776d921ac791d1b07c0a7fc65a8bb4bb/methods/memochat/source/memochat/runtime.py) | 接入上游运行时的写入、保存、加载和选题链路。模型由调用方注入；上游的 embedding 回退已移除。选择 NOTO 时只保留最近对话，选题响应格式错误会留下错误记录。排序实验从最后一次截取 top_n 之前的完整序列起步。 |

两者共用同一 Ollama 聊天接口。MemAgent 的查询参与读取时的循环压缩；MemoChat 的主题写入只读取截至当时的对话。最终记忆、查询、原排名和发送给任务模型的载荷均可在运行报告中核对。

## ReasoningBank 统一 pipeline

`ReasoningBankSystem` 接受和另外两个系统相同的任务用例。对于有序文本历史，每个文本块生成一条记录，用原文作为历史查询和记忆内容。如果已有 WebArena 经验库，可以用 `--bank` 读取带有 `task_id`、`query`、`memory_items` 的 JSONL，也可以直接在用例的 `history` 中提供这些记录。这次测试覆盖已有经验的写入、检索和交付，从成功或失败轨迹归纳经验属于上游流程。

```sh
python -m memory_harness.cli pipeline --system reasoningbank --output runs/reasoningbank-new.json
python -m memory_harness.cli stage-replay --system reasoningbank --from-report runs/reasoningbank.json --output runs/reasoningbank-replay.json
```

使用外部库时，在第一条命令加上 `--bank PATH.jsonl --case TASK.json` 即可，任务文件提供与该库对应的问题和参考答案。BGE-M3 编码历史查询和当前问题，按余弦相似度排序。Harness 保存完整候选，把前 `top_n` 条记录中的 `memory_items` 交付给公共上下文构建器。决策、任务执行、计分和离线重放沿用共享实现。统一入口只需 Python 3.11+、curl 和运行时的 MaaS 凭据。

### 华为云 BGE-M3 向量检索

在仓库根目录运行以下命令。鉴权使用 `MAAS_API_KEY` 环境变量，也支持终端隐藏输入。模型为 `bge-m3`，调用西南-贵阳一的 `https://api.modelarts-maas.com/v1/embeddings`，每条查询返回 1024 维浮点向量。本地需要 Python 3.11+ 和系统 curl。[华为云 API 文档](https://support.huaweicloud.com/model-call-maas/model-call-027.html)

```sh
python -m memory_system.reasoningbank \
  --bank tests/fixtures/reasoningbank.jsonl \
  --query '我的包裹还没寄出，能撤销购买吗？' --top-k 2
```

`--bank` 可换成官方 WebArena 生成的 JSONL，每行包含唯一的 `task_id`、历史 `query` 和 `memory_items` 字符串列表。独立检索命令将历史查询向量缓存在旁边的 `<bank>.bge-m3.sqlite`，也可通过 `--cache` 指定路径。统一 pipeline 将缓存保存在本次运行的临时工作区。[官方记忆文件格式](https://github.com/google-research/reasoning-bank/blob/ed80611788292ea739f1effd31f16c53823b8a0d/WebArena/induce_memory.py#L176-L187)
