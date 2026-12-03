# Universal Memory Harness

同一份 LongMemEval 任务流可以运行 ReasoningBank、ExpeL、Mem0 OSS 和 OpenViking Context。每个系统内部用同样的任务顺序、作答模型、种子和上下文字符预算比较 `native` 与 `full`。加上 `content` 和 `system` 可以分别观察两种干预。

| 系统 | 存储与检索 | 内容干预 | 在线反馈 |
| --- | --- | --- | --- |
| ReasoningBank | 项目已有 query-to-query 向量检索和版本化策略库 | 新增或替换策略条目 | 写入模型自评公开轨迹 |
| ExpeL | 按权重排序规则，检索已验证成功示例，失败时反思并重试 | 原生 `ADD` 或 `EDIT`，保留规则计数和支持出处 | 参考答案裁判给出成败 |
| Mem0 OSS 2.2.1 | SDK 的 `add(infer=False)` 和 `search`，本地 Qdrant | SDK 的 `add`、`update` 和 `get` 回读 | 摄取原始会话 |
| OpenViking Context 0.5.7 | 在实验子树内写文件、等待索引、`find` 并读取 L2 | SDK 的 `write(create/replace)` 和 `read` 回读 | 摄取原始会话 |

ReasoningBank 和 ExpeL 是项目的 LongMemEval 适配。Mem0 采用原始会话记录模式，OpenViking 默认采用 `vectors_only`。两者的跨题干预目标是 Harness 管理的经验条目，原始会话证据按题隔离。表中的四项结果应以各自的基线解释，在线反馈条件也需要随结果一起报告。[Mem0 OSS](https://github.com/mem0ai/mem0/blob/main/docs/open-source/overview.mdx) · [OpenViking Context API](https://docs.openviking.ai/en/api/01-overview)

## 实验时序

1. 按仓库已有的 LongMemEval 计划生成学习集和独立测试集。问题别名、源会话族和规范化会话哈希的共享情况均检查。隔离项退出整个实验。LongMemEval-S 当前数据的分配为学习 24 题、独立测试 139 题、隔离 337 题。
2. 学习集逐题作答，再调用系统适配器的在线写入或摄取。每满 10 题，Harness 诊断已完成任务的候选和交付日志。诊断记录引用条目 ID 和原文片段。内容替换需要完整交付并检查目标仍与原观察一致。
3. 在同一个窗口末版本上分别重放内容、交付机制和组合候选。系统级操作可以调整原生检索候选数、候选重排或整条记录的交付策略，字符预算固定。每种子配对覆盖必须完整，窗口内任何退化都会拒绝候选，至少需要一次改善。并列时优先单项操作。
4. 冻结每个系统、实验组和种子的版本后才开始独立作答。测试集答案仅由裁判读取，用于计算配对覆盖、准确率和胜负数。该入口采用官方 LongMemEval rubric 和配置的裁判模型，结果标明实际评分协议。
5. 版本存储按记忆和交付策略分别记录。Mem0 按候选重建独立本地库，OpenViking 使用每次全新的资源子树并等待索引。候选验证成功后方可成为下一窗口的起始版本。

该时序复用 ReasoningBank 的周期维护、内容和机制分别回放，以及 HGEL 的记忆操作回执和独立测试阶段。候选数操作调用原生检索，重排和整条交付在公共边界执行。各后端尚未提供提取器、索引结构或写入机制的替换策略。OpenViking 内部模型开销在 Harness 成本记录中标为未观测。 [ReasoningBank 周期分支](https://github.com/China-PIG/memory-harness/tree/feat/reasoningbank-system-optimization) · [HGEL 分支](https://github.com/China-PIG/memory-harness/tree/codex/hgel-batch)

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

通过 `--system` 可以只运行一个系统。初次检查可用 `--learning-limit 10 --future-limit 2 --seeds 42 --replay-seeds 42`。同一输出目录按配置、代码指纹、任务和版本恢复，历史错误会保留。修复外部配置后可以用新输出目录运行，获得新的覆盖记录。

`registration.json` 绑定输入和版本。每个窗口的原始作答、学习、诊断、候选重放和提交回执可独立检查。最终由 `frozen-heads.json` 与各系统的 `report.json` 给出版本和评估结果。小样本用于核对流程，正式结果应同时看覆盖率、样本量、各种子变化和调用成本。

## 验证

```sh
python -m unittest discover -s tests
UMH_TEST_NATIVE=1 UMH_TEST_OPENVIKING=http://127.0.0.1:1933 \
  python -m unittest discover -s tests -p test_universal.py -v
```

原生适配测试验证读取、修改、回读、旧版本隔离和过期操作拒绝。受控实验验证证据引用、内容和系统干预、回归拒绝、版本冻结和断点恢复。受控实验使用可预测的作答和评分以验证干预逻辑。

### 本地验证记录

四个适配均通过受控内容干预测试。测试使用独立的学习和评估用例，先验证候选改善，再检查生效版本的检索与作答。另一个受控实验用 10 题触发系统干预，验证回归拒绝、冻结和版本恢复。

真实 LongMemEval-S 冒烟运行使用 GLM-5.3、BGE-M3 和种子 42，每系统 1 道学习题及 1 道独立评估题。ExpeL 在这次试跑使用 BGE 检索示例。四个系统均得到 1 对有效评分，两个实验组均答对；每个系统只观察到一次交付问题，未达到系统干预所需的两条观察，且没有内容干预提交。正式的 10 题窗口与多种子准确率对照仍需运行。
