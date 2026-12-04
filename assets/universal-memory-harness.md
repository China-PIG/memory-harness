# Universal Memory Harness

同一份 LongMemEval 任务流可以运行 ReasoningBank、ExpeL、Mem0 OSS 和 OpenViking Context。每个系统内部用同样的任务顺序、作答模型、种子和上下文字符预算比较 `native` 与 `full`。`content`、`system` 和 `delivery` 可分别观察内容、原生系统配置和 Harness 交付策略的作用。实现及验收见 [架构说明](umh_architecture_upgrade.md) 和 [验收报告](umh_architecture_upgrade_report.md)。

| 系统 | 存储与检索 | 内容干预 | 在线反馈 |
| --- | --- | --- | --- |
| ReasoningBank | 项目已有 query-to-query 向量检索和版本化策略库 | 新增、替换或删除策略条目 | 写入模型自评提取的经验 |
| ExpeL | 按权重排序规则，检索已验证成功示例，失败时反思并重试 | 原生 `ADD` 或 `EDIT`，保留规则计数和支持出处 | 参考答案裁判给出成败 |
| Mem0 OSS 2.2.1 | SDK 的 `add(infer=False)` 和 `search`，本地 Qdrant | SDK 的 `add`、`update`、`delete` 和 `get` 回读 | 摄取原始会话 |
| OpenViking Context 0.5.7 | 在实验子树内写文件、等待索引、`find` 并读取 L2 | SDK 的 `write(create/replace)`、`rm` 和 `read` 回读 | 摄取原始会话 |

ReasoningBank 和 ExpeL 是项目的 LongMemEval 适配。Mem0 采用原始会话记录模式，OpenViking 默认采用 `vectors_only`。两者的跨题干预目标是 Harness 管理的经验条目，原始会话证据按题隔离。表中的四项结果应以各自的基线解释，在线反馈条件也需要随结果一起报告。[Mem0 OSS](https://github.com/mem0ai/mem0/blob/main/docs/open-source/overview.mdx) · [OpenViking Context API](https://docs.openviking.ai/en/api/01-overview)

## 实验时序

1. 按历史隔离规则将 LongMemEval-S 划分为 Proposal 12 题、Guard 12 题、Final 139 题和隔离 337 题。检查题目、源会话族及规范化会话指纹。
2. Proposal 逐题作答并执行适配器原有的学习或摄取逻辑。每完成 10 题，Harness 使用这些任务的召回、审计和交付记录生成候选。按当前划分，每个种子只触发一次维护，最后两题仍执行在线学习。
3. 先按相同任务和种子重放原始故障，检查候选是否改变了被诊断的边界。通过后在独立 Guard 比较事实候选的召回和完整交付，使用运行轨迹和审计短名单。任何可观测退化或必需证据缺失都会阻止提交。ReasoningBank、ExpeL、Mem0 和 OpenViking 各有可验证的原生检索操作。重排和整条交付属于 `delivery`。
4. 维护通过后，下一轮使用提交版本。Mem0 复制已关闭的 Qdrant 和 SQLite 到独立候选工作区。OpenViking 建立独立资源子树并等待索引。恢复时重新打开原生工作区。
5. 冻结每个系统、实验组和种子的版本后才开始 Final 作答，并用官方 LongMemEval rubric 和配置的裁判模型评分。v3 的内部选择全程使用无标准答案验证。ExpeL 默认关闭依赖参考答案的在线学习和重试。要运行原生 Oracle 反馈对照，显式加 `--expel-feedback oracle`。该模式会单独标记并在 Proposal 上调用裁判。

该时序复用 ReasoningBank 的周期维护、内容与机制重放，以及 HGEL 的记忆操作回执和独立测试阶段。OpenViking 内部模型开销在 Harness 成本记录中标为未观测。 [ReasoningBank 周期分支](https://github.com/China-PIG/memory-harness/tree/feat/reasoningbank-system-optimization) · [HGEL 分支](https://github.com/China-PIG/memory-harness/tree/codex/hgel-batch)

## 运行

任务模型沿用服务器上的 Qwen。配置示例还需要 OpenAI 兼容 embeddings 服务和 OpenViking 服务。用同一个 embedding 模型配置 OpenViking。使用 MaaS 时沿用项目的 `MAAS_API_KEY`，其他服务可配置 `api_key_env`。Mem0 直接嵌入进程。OpenViking 需要向测试账号开放独立资源子树的创建、写入和清理权限。[OpenViking 服务配置](https://docs.openviking.ai/en/configuration/01-server)

```sh
python -m pip install -e '.[universal,expel-faiss]'
python -m memory_harness.universal \
  --data runs/local/official-bench/data/longmemeval_s_cleaned.json \
  --upstream runs/local/official-bench/upstream \
  --config assets/universal-memory-harness.json \
  --out runs/local/universal-lme \
  --maintenance-every 10 --seeds 42 43 --replay-seeds 42 43 \
  --arms native full
```

在服务器仓库根目录执行。可先复制示例 JSON 并按实际服务修改端点、模型和鉴权环境变量名。对于已使用 `MAAS_API_KEY` 的 MaaS，运行进程需要在同一会话中读到该环境变量。`--system reasoningbank expel` 可先运行这两个后端。初次检查可追加 `--learning-limit 10 --guard-limit 2 --future-limit 2`，同时将两组种子均设为 `42`，并使用单独的输出目录。选 `--arms native system` 可单独比较原生系统干预。需要五组消融时，使用 `--arms native content system delivery full`。

首次准备可运行 `python -m memory_harness.benchmark_data --download` 获取仓库锁定的 LongMemEval-S 和 LoCoMo 数据。若上游评测脚本尚未下载，运行命令可追加 `--download-rubric`。相同代码、配置、数据和原生存储可沿用输出目录续跑。升级代码或修改配置后用新目录，以免与既有注册摘要冲突。续跑需保留 `native-cache` 及 OpenViking 的服务端资源子树。

各系统的 `registration.json` 绑定输入、分区、反馈模式和 v3 协议。v2 实验继续使用原有工件，运行 v3 时应使用新输出目录。`capability-discovery.json` 与 `capability-verification.json` 记录能力发现及实测状态。`gold-free-validation.json` 汇总窗口诊断和决策，`repair_replay` 和 `guard_checks` 引用各自的配对轨迹。最终用 `frozen-heads.json` 和 `report.json` 检查冻结版本、`status`、`paired` 的有效配对数与 `study_cost`。若候选没有提交，比较结果反映该次运行的整条流程，其中可能没有实际干预。

## 验证

```sh
python -m unittest discover -s tests
UMH_TEST_NATIVE=1 UMH_TEST_OPENVIKING=http://127.0.0.1:1933 \
  python -m unittest discover -s tests -p test_umh_upgrade.py -v
```

原生适配测试验证读取、修改、回读、旧版本隔离和过期操作拒绝。受控实验验证证据引用、内容和系统干预、回归拒绝、版本冻结和断点恢复。受控实验使用可预测的作答和评分以验证干预逻辑。

本地受控结果、LongMemEval-S 冒烟结果及各自的证据范围见 [验收报告](umh_architecture_upgrade_report.md)。
