# UMH 架构升级验收报告

本次升级在 `codex/universal-memory-harness` 的独立工作区完成。四个后端都通过本地适配、原生操作与隔离回放检查。正式 LongMemEval-S 多种子对照由用户在服务器运行。现有小样本只能验证运行链路和记录，尚无可报告的准确率提升。

## 实现与验收

| 阶段 | 实现 | 验收结果 |
| --- | --- | --- |
| A · Adapter 与版本 | 统一 `core.Adapter`、发现和验证能力、绑定逻辑版本与后端配置及工作区 | 四个后端通过内容操作、提交、旧版本回读、回滚和不支持操作的检查。Mem0 使用本地 Qdrant/SQLite，OpenViking 使用真实服务子树 |
| B · 观测与诊断 | 关联 Memory System Trace、Agent Trajectory、独立 Recall Audit 与可追溯评分 | 测试覆盖模型请求交付、真实工具事件、审计遗漏，以及存储和索引错误的事件关联 |
| C · 干预 | 统一 `ADD/UPDATE/DELETE`，为后端原生检索配置和公共交付策略使用不同回执 | 四个后端通过原生检索操作探针。ExpeL 返回不支持硬删除。ReasoningBank 另有从召回诊断、原生操作、Guard 重放到 Final 的端到端测试 |
| D · 独立验证 | Proposal、Guard、Final 隔离，记录两个版本的配对重放、提交、冻结和成本 | 四个后端均跑通 10 题维护窗口和两种子独立 Guard。测试覆盖泄露拒绝、缺评分回滚、历史隔离和最终版本回读 |

## 修改文件

| 范围 | 文件 |
| --- | --- |
| 公共合同与版本 | `memory_harness/core.py`、`memory_harness/adapters.py`、`memory_harness/maintenance_memory.py` |
| 适配和原生存储 | `memory_harness/universal/adapter.py`、`backends.py`、`contracts.py`、`native_stores.py` |
| 观测、诊断与评分 | `memory_harness/universal/traces.py`、`controller.py`、`memory_harness/trajectory_quality.py` |
| 实验入口与编排 | `memory_harness/universal/study.py`、`__main__.py` |
| 测试 | `tests/test_umh_upgrade.py`、`tests/test_universal.py` |
| 说明 | [架构](umh_architecture_upgrade.md)、[能力清单](capability_manifest_spec.md)、[轨迹观测](trajectory_observation_spec.md)、[干预规范](umh_optimization_spec.md)、[服务器运行](universal-memory-harness.md)、本报告 |

## 本地测试

下文的运行工件位于本地 `runs/local/`，由运行命令生成，属于 Git 忽略项。GitHub 上可直接查看本报告中的结果和复现步骤。

| 验证 | 实际结果 |
| --- | --- |
| Phase A | 132 项，127 通过、5 跳过。独立 Adapter 检查 3 项通过 |
| Phase B | 134 项，129 通过、5 跳过 |
| Phase C | 137 项，132 通过、5 跳过 |
| Phase D | 139 项，134 通过、5 跳过 |
| 最终全量测试 | 141 项，136 通过、5 个依赖官方评分环境的用例跳过。日志 `runs/local/umh-validation/final-suite-v2.log` |
| 官方评分脚本一致性测试 | 上述 5 项在含锁定上游脚本和评分依赖的环境中单独通过。日志 `runs/local/umh-validation/scoring-parity.log` |
| 最终专项一致性测试 | 12 项全部通过，包含四后端的真实读写恢复和系统级探针。日志 `runs/local/umh-validation/conformance-current.log` |

全量与专项使用本地 Mem0 OSS 和 OpenViking 服务。以下命令在仓库根目录运行，OpenViking 地址按服务实际配置设置。官方评分一致性测试另需 `requirements-benchmark-scoring.txt` 中的依赖和锁定评分脚本。

```sh
python -m pip install -e '.[universal,sqlite]'
export UMH_TEST_NATIVE=1
export UMH_TEST_OPENVIKING=http://127.0.0.1:1933
python -m unittest discover -s tests
python -m unittest discover -s tests -p test_umh_upgrade.py -v
python -m memory_harness.benchmark_scoring prepare
python -m unittest discover -s tests -p test_benchmark_scoring.py -v
```

## 受控对照

每个系统使用 10 道 Proposal、2 道 Guard 和 3 道 Final 任务，在线与重放均使用种子 42、43。测试作答器只有在收到指定经验时才返回正确答案。诊断提案和评分由测试夹具控制，原生读写、召回、版本切换和回放使用实际代码及 SDK。样本数量按「题 × 种子」计。

| 后端 | 两个在线种子的内容提交 | Final `native` → `full` | 原生系统操作和回滚探针 |
| --- | --- | --- | --- |
| ReasoningBank | 2/2 | 0/6 → 6/6 | `cosine` → `query-overlap-v1`，实际调用 `ReasoningBankSystem.lexical_hits` |
| ExpeL | 2/2 | 0/6 → 6/6 | `demonstration_top_n` 2 → 1，召回示例 ID 从两条变为一条 |
| Mem0 | 2/2 | 0/6 → 6/6 | `Memory.search` 实际使用 `threshold` 0.1 → 0.0 |
| OpenViking | 2/2 | 0/6 → 6/6 | `SyncHTTPClient.find` 实际使用 `score_threshold` 0.0 → 0.2 |

每次内容提交在 Guard 的两个重放种子中均覆盖 2/2 配对且无退化。四次独立系统操作探针均生成 `applied` 回执并回滚。阈值探针核对原生调用参数及返回边界，单次探针不保证返回集合变化。ReasoningBank 的专项测试另验证审计遗漏驱动的原生系统候选能够通过 Guard 并在 Final 生效。受控日志 `runs/local/umh-validation/controlled-v4.log` · 复现脚本 `runs/local/umh-validation/controlled_study.py`

### 可抽查证据

- **Trace 和轨迹**。Mem0 在 Proposal 记录了查询、存储、召回、排序、过滤、实际交付和任务完成。原生候选生成、Agent 动作及工具调用标记为 `unavailable`。答题工件 `runs/local/umh-validation/controlled-v4/mem0/seed-42/full/windows/0001/task-0001/answer.json`
- **Recall Audit**。LongMemEval-S 的 ExpeL 用例 `a1eacc2a` 枚举了 44 个受管记录，其中三条进入独立短名单但没进入原生召回。`history:a1eacc2a:42` 是一例。短名单只提供可核查的遗漏线索。审计工件 `runs/local/umh-validation/longmemeval/expel/seed-42/full/windows/0001/task-0001/answer.json`
- **缺陷、Memory Operation 与隔离重放**。Mem0 受控维护中，`Content Failure` 引用 `history:proposal-0:0` 和对应 trace 事件。内容操作 `ADD` 由 `mem0.add` 写入、`mem0.get` 回读。`proposals` 记录两个种子的 `checks`，并为每个验证配对保存 `baseline_ref` 与 `candidate_ref`。维护回执 `runs/local/umh-validation/controlled-v4/mem0/seed-42/full/windows/0001/maintenance.json`
- **System Operation**。ExpeL 的探针回执记录目标参数、版本、原生调用、实际示例 ID 变化和回滚状态。系统操作回执 `runs/local/umh-validation/controlled-v4/expel/native-system-probe.json`

## LongMemEval-S 冒烟

使用锁定的 LongMemEval-S、GLM-5.3 和确定性本地词项哈希嵌入。评分调用原版分题型 rubric，裁判为 GLM-5.3。ExpeL 的 `bge` 配置选择应用内的共享嵌入路径，该路径本次实际连接本地夹具。每系统使用种子 42，Proposal、Guard、Final 各分配 1 题，维护间隔临时设为 1。OpenViking 以 `vectors_only` 运行。

| 系统 | 流程 | Final 有效配对 | `native` → `full` | 维护结果 |
| --- | --- | --- | --- | --- |
| ReasoningBank | `complete` | 1/1 | 0/1 → 0/1 | 1 条交付诊断 |
| ExpeL | `complete` | 1/1 | 0/1 → 0/1 | 1 条交付诊断 |
| Mem0 | `complete` | 1/1 | 0/1 → 0/1 | 1 条交付诊断 |
| OpenViking | `incomplete` | 1/1 | 0/1 → 0/1 | 诊断请求 180 秒超时 |

前三个系统的交付诊断各只有一条观察，低于两条的提案门槛。四个系统均未生成可重放候选，预留 Guard 未调用，未发生干预提交。该次小样本及模型配置只覆盖链路试跑。用 ReasoningBank `runs/local/umh-validation/longmemeval/reasoningbank/report.json`、ExpeL `runs/local/umh-validation/longmemeval/expel/report.json`、Mem0 `runs/local/umh-validation/longmemeval/mem0/report.json` 和 OpenViking `runs/local/umh-validation/longmemeval/openviking/report.json` 报告复核配对、超时及已记录的模型调用成本。

## 能力边界与服务器验证

- 结构级 `LINK/UNLINK/SPLIT/MERGE` 和索引算法、存储配置、提取机制替换尚无已验证的原生映射。ExpeL 的投票语义不能保证执行硬删除。
- Mem0 和 OpenViking 通过独立、可重新打开的实验工作区恢复。原生服务整库快照与索引物理摘要当前不可用。Mem0 缺少可选 BM25 扩展的运行仅覆盖实际启用的检索能力。OpenViking 服务内部检索步骤、未开放记录和内部模型成本仍不可观测。
- Recall Audit 只覆盖适配器拥有且可读取的记录，ExpeL 轨迹示例未纳入枚举。词项排序可能遗漏同义和多步证据。LongMemEval 单轮问答无法直接测得模型内的记忆使用或行动一致性。
- 发布用的多种子实验需按 [服务器运行说明](universal-memory-harness.md) 使用固定的模型、嵌入和裁判配置。当前完整划分每种子有 12 道 Proposal，按每 10 题触发一次维护。正式比较应同时检查候选是否提交、每种子的配对覆盖、准确率与调用成本。
