# Memory Harness

新增离线维护入口：原生系统先运行 n 轮，再对轨迹评分、提出 memory operation、配对重放并写回通过验证的记忆，最后在后续任务上比较原生、额外重放和 Harness 三组。运行 `./run.sh offline --demo --out runs/local/offline-maintenance-v1` 可完成无需 API 的工具任务验证。[配置、真实模型运行与任务接入](assets/offline-maintenance-runbook.md)

服务器全量 LongMemEval-S 默认持续学习，每 12 题维护一次：`bash run-longmemeval-full.sh --config server-qwen.json --maintenance-every 12`。任务模型用本地 Qwen，其他模型沿用配置文件。[模型配置](assets/offline-maintenance-qwen.md) · [周期流程、依赖和启动步骤](assets/longmemeval-offline-full.md)

新离线实验和 LongMemEval 默认使用 `trajectory-quality-v3`：GLM 只评价五个行为维度与整体质量；低分轨迹交给独立 Operation Agent 判断记忆操作或 NOOP，操作是否有效由配对任务重放验收。输入包括实际交付的记忆、其轨迹位置、观察、可观察决策、动作和最终回答；不要求复制引文。更换评分版本须使用新实验目录。[设计、评分规则与服务器命令](assets/trajectory-quality-v3.md)

v3 采用严格评分锚点：满分需要实际表现支持，不能用流畅表达掩盖漏读、过时信息、无依据断言或不合理拒答。默认筛选包含阈值边界，整体 1/2/3 分均纳入操作分析候选（受每批限额约束），4 分跳过；评分失败保持未知，记忆写回仍须通过原有配对任务得分验收。

旧 `qa-evidence-v2`、`qa-strict-v1` 和 `agent-v1` 保留为显式可选的对照评分器。QA 版本仍采用各自的证据审计与归因筛选协议。[旧评分器的研究依据与复核步骤](assets/trajectory-scorer-v2.md)

Memory Harness 用同一个任务追踪记忆系统交给模型的证据，并通过对照实验检验改变这些记忆会怎样影响回答或行动。MemAgent、MemoChat 和 ReasoningBank 共用一条实验流程，每个系统单独生成一份可重放的 JSON 报告。

## ReasoningBank 在 LongMemEval 上的结果

**在同样的 12,000 字符记忆预算下，GLM-5.3 的答题准确率从 51.32% 提高到 80.26%。** Harness 记录 BGE-M3 检索到的前五条历史会话，也记录 GLM-5.3 实际读到的原文。对照这两份记录，可以找出哪些答案线索在拼接上下文时被截掉。根据这一发现，ReasoningBank 从命中会话中挑选与问题相关的多个原文片段，再交给模型作答。该策略在验证集上选定并冻结，正式测试时由 ReasoningBank 独立执行。[证据追踪](runs/reasoningbank-maas-2026-11-22/development/delivery-evidence/report.md) · [冻结策略](runs/reasoningbank-maas-2026-11-22/study/frozen/reasoningbank.json)

下表比较同一批 40 道留出题，每题使用种子 42、43。准确率按两组都完成评分的「题目 × 种子」配对计算，使用 LongMemEval 原版分题型提示进行 MaaS 独立盲评。每格条形约代表 5 个百分点。

| GLM-5.3 输出上限 | 完成配对 | A · 按命中顺序交付原文 | B · 从命中会话选取相关片段 | 准确率提升 |
| --- | ---: | --- | --- | ---: |
| 3,072 token | 76/80 | `██████████` 51.32% | `████████████████` 80.26% | **+28.95 个百分点** |
| 8,192 token | 78/80 | `██████████` 50.00% | `███████████████` 76.92% | **+26.92 个百分点** |

在 3,072 token 的正式测试中，23 个配对由错转对，1 个由对转错，净增 22 个正确回答。时间推理题改善最大，在 12 个已评分配对中从 **2/12** 提高到 **10/12**。8,192 token 复测沿用同一批题、逐题输入和种子。[正式报告与题型明细](runs/reasoningbank-maas-2026-11-22/formal/report.md) · [正式测试逐题评分](runs/reasoningbank-maas-2026-11-22/formal/paired.json)

**Harness 能定位到哪一轮证据丢失，也能单独检验补回它的效果。** 在 12 道开发题上重放相同的检索结果，两种交付方式都命中了 18 段标注支持会话中的 15 段。原有方式让模型看到其中 7 段，多片段方式让模型看到全部 15 段。完整进入输入的标注对话轮次也从 **7/17** 增至 **14/17**，两个种子结果一致。再固定 4 道诊断题的检索结果，让 GLM-5.3 各答两次，仅切换交付方式，正确回答就从 **0/8** 增至 **6/8**。[逐轮证据审计](runs/reasoningbank-maas-2026-11-22/development/delivery-evidence/report.md) · [固定检索结果的答题对照](runs/reasoningbank-maas-2026-11-22/development/fixed-delivery/report.md)

## Harness 怎样帮模型答对一道题

**从「正在写一篇」找到「已经写完七篇」。** 用户问自己写过几篇短篇小说。ReasoningBank 已经检索到第 31 段会话，交给 Qwen 的文字却只提到一篇正在写的作品，于是它回答「1 篇」。Memory Operation Agent 从这次检索命中里找出用户说过的「已经写完 7 篇」，把这句话和来源放回输入。换用两个随机种子，Qwen 都从 **1 篇**改答 **7 篇**，还能指出依据来自哪次对话。（LongMemEval 开发题 `a1eacc2a`）

**在同样的 12,000 字符里，看清四家店的消费。** 用户问上个月在哪家杂货店花钱最多。检索前五名已经包含四段相关会话，第一段长对话却占满了交给模型的篇幅。Qwen 看见 Trader Joe’s 的 80 美元，就选了它。根据 Harness 轨迹，开发者保留原检索顺序和字符预算，给各段会话都留出呈现相关原文的空间。关闭 Harness 后，系统独立作答，两次都列出了四家店的金额，正确选出 **Thrive Market 的 150 美元**。这次诊断带来的改进，可以直接用在记忆系统自己的回答流程里。（`gpt4_2ba83207`）

**既算对 20%，也知道什么时候该说「不知道」。** 在领导岗位占比题上，原生系统交付了总数 100，第一版改动找回了女性岗位数 20，却丢了分母。Harness 的逐段对照指出了丢失的位置。修订版保留首条命中的开头，再从其余会话选取相关原文。关闭 Harness 独立作答后，两个种子都算出 **20 ÷ 100 = 20%**。在另一道餐厅计数题中，第一版把记录里查不到的数量推断成「零家」。同一次修订在两个种子上都恢复了原生系统给出的正确回答「信息不足」。（`099778bb`、`6aeb4375_abs`）[两道题的逐种子评分](assets/benchmark-candidates.json)

这三个案例来自 LongMemEval 开发集，任务模型为 Qwen，种子为 42、43。上面的正式对照使用 GLM-5.3，在预先登记的留出题上评估冻结后的多片段策略。[固定题单](assets/benchmark-formal-panel-40-60.json) · [复现实验](#复现实验)

## 启动实验

在仓库根目录运行以下命令。需要 Bash 和 Python 3.11 或更高版本。启动脚本优先使用 `.venv/bin/python`，其次使用 `PATH` 中的 `python3`。

**先用已有报告做一次离线实验。** 下面的命令读取保存的 ReasoningBank 候选，查看返回前 1、2、3 条记忆时，送货入口 `Cedar Gate` 是否出现在最终上下文中。它可以断网运行，无需 API 密钥。

```sh
./run.sh stage-replay --from-report runs/review-001/reasoningbank.json \
  --top-n 1,2,3 --check
```

终端会打印报告路径。在这份录制上，原生排序取第 1 条时看不到目标证据，取前 2 条时能够看到。查看报告中的 `stage_replay.sensitivity.sweep` 可逐项核对命中与证据检查。`--check` 检查录制基线和声明的对照，扫描中某个较小的 `k` 缺少证据仍会作为实验结果保留。

**用真实模型运行完整实验。** 在线运行还需要系统 `curl`、可访问的 Qwen/Ollama 服务，以及有权调用所需华为云 MaaS 模型的密钥。项目优先读取环境变量 `MAAS_API_KEY`。在 macOS 上，环境变量为空时自动读取登录钥匙串。两者均无可用密钥时，交互终端会提示隐藏输入一次。

在 Mac 上可用下面的命令保存或更换项目密钥。按提示隐藏输入，密钥保存在仓库外的系统钥匙串中，后续终端和批处理均可复用。

```sh
security add-generic-password -a MAAS_API_KEY -s memory-harness.huawei-maas -U -w
```

```sh
# 用内置的博物馆送货用例，依次运行三个系统
./run.sh

# 只运行 MemoChat
./run.sh pipeline --system memochat

# 用中文订单问题和已有经验库运行 ReasoningBank
./run.sh pipeline --system reasoningbank \
  --case examples/order-lookup.json --bank examples/reasoningbank.jsonl
```

| 系统 | 写入和检索如何工作 | 默认记忆模型 |
| --- | --- | --- |
| MemAgent | 保存有序历史块。查询时逐块读取，用问题与上一轮工作记忆生成下一轮工作记忆。 | Qwen |
| MemoChat | 从对话中提取主题和摘要。查询时选择相关主题，返回对应片段和近期对话。 | Qwen |
| ReasoningBank | 导入已有经验，按当前问题与历史查询的向量余弦相似度选取记录，交付其中的 `memory_items`。 | 华为云 `bge-m3` |

三个系统默认都由华为云 `deepseek-v4.1-flash` 决定是否操作记忆，由 `qwen3.5:4b-q4_K_M-memory32k` 执行任务。`--config` 可分别覆盖 `memory_pipeline`、`decision`、`task` 三个角色的配置。例如，若上述 Qwen 模型运行在本机 Ollama，可将以下内容保存为 `ollama.json`，再执行 `./run.sh pipeline --system memagent --config ollama.json`。[记忆系统接入说明](memory_system/README.md)

```json
{
  "memory_pipeline": {"endpoint": "http://localhost:11434/api/chat"},
  "task": {"endpoint": "http://localhost:11434/api/chat"}
}
```

## 一次 pipeline 怎样运行

```mermaid
flowchart TD
    A["用例提供有序历史、问题和 top_n"] --> B["记忆系统写入历史，按问题召回候选"]
    B --> C["保存存储与候选检查点，按原生顺序取前 n 条"]
    C --> D["捕获原始命中、可见记忆 M₀ 和实际准备发送的消息"]
    D --> E["stage-replay 从相同检查点重放各组"]
    E --> F["比较排序、命中和最终上下文，记录证据去向"]
    D --> G["post-retrieval 由 DeepSeek 读取原始命中与可见记忆"]
    G -->|NOOP| H["Qwen 使用 M₀ 执行一次任务"]
    G -->|有效操作| I["在副本上执行并核验修改，得到 M₁"]
    I --> J["两个独立会话分别使用 M₀ 和 M₁ 执行任务"]
    H --> K["本地评分，记录任务轨迹与调用成本"]
    J --> K
    F --> L["该系统的 JSON 报告"]
    K --> L
```

1. **准备任务。** 默认用例询问星期五玻璃展柜的送货入口。自定义 `--case` 提供 `id`、`history`、`question`、`accepted_answers`、`top_n`。可选的 `expected_evidence` 指定阶段检查要追踪的证据，省略时使用第一个可接受答案。ReasoningBank 的 `--bank` 用 JSONL 经验记录替换该用例的历史。[示例用例](examples/order-lookup.json) · [示例经验库](examples/reasoningbank.jsonl)
2. **捕获共同起点。** 每个系统在自己的临时工作区写入历史并检索。Harness 保存截取前的候选、原始命中顺序、交付消息和截断记录。M₀ 表示模型输入中实际可见的记忆。
3. **重放记忆处理阶段。** 完整 `pipeline` 先运行 `stage-replay`，默认比较原生排序与反转排序。在相同上下文预算下，沿候选、前 n 条命中和最终消息追踪证据。这个阶段到任务模型的输入边界结束，任务效果记为 `not_evaluated`。
4. **执行任务并评分。** 随后的 `post-retrieval` 从同一份原始快照开始。DeepSeek 选择 `NOOP` 时，Qwen 只走原始分支。提案通过核验并产生变化时，Qwen 分别运行原始和干预分支。Harness 保存实际请求、回答、工具事件和成本，再按同一任务标准比较。默认 QA 在本地规范化回答后，与 `accepted_answers` 做精确匹配，得分为 0 或 1。

## 选择对照实验

| 想回答的问题 | 运行方式 | 看什么 |
| --- | --- | --- |
| 固定同一次操作，结果能否复现？ | `./run.sh post-retrieval --system memagent --repeats 3 --decision-mode fixed` | 决策一次，复用提案。查看逐次报告和 `repeat_variation` 的有效配对数、均值、标准差。改用 `redraw` 会每次重新决策。 |
| 改召回、改排序、两者都改，哪一种影响交付？ | `./run.sh stage-replay --from-report runs/review-001/reasoningbank.json --stage-plan examples/recall-rank-plan.json` | 从同一份存储运行 `baseline`、`recall`、`rank`、`both` 四组。逐组核对基线复现、阶段变化与最终可见证据。 |
| 哪些离线改动能补回缺失证据？ | `./run.sh stage-replay --from-report runs/review-001/reasoningbank.json --search` | `search.candidates` 列出各组的新增覆盖和退化，`search.top` 列出满足筛选条件的组。 |

阶段重放也可使用已有诊断规则，显式启用 `--native-recall` 时可重新调用记忆模型。若要检验候选改动在独立任务上的正确率，可以在开发集形成候选、在验证集选定并冻结版本，再由 `SystemEvaluationHarness` 对留出任务运行两套系统。操作策略修订、证据交接和评估清单有完整的命令示例。[实验运行与评估](assets/experiment-guide.md)

## 怎样读报告

默认路径为 `runs/local/<时间戳>-<随机后缀>/<系统名>.json`。用 `--output-dir DIR` 更换批次父目录，或用 `--output FILE` 给单系统指定一个新文件。批次会继续运行后续系统，最后统一返回退出状态。

| JSON 字段 | 可以核对的内容 |
| --- | --- |
| `checkpoint` | 查询、原生存储、截取前的候选和 `top_n`。 |
| `stage_replay.arm_reports`、`stage_replay.comparisons` | 每组的命中与交付上下文，基线是否复现，证据在哪一阶段出现或丢失。新版重放在 `evidence_journeys` 中保留逐阶段记录。 |
| `post_retrieval.decision_record`、`post_retrieval.task_traces` | 单次决策、提案与实际任务执行。用 `--repeats` 时，在 `post_retrieval.reports` 中逐次查看。 |
| `post_retrieval.task_feedback.scores` | `NOOP` 是单次得分，如 `[1]`。有效干预按 `[原始分, 干预分]` 排列，如 `[0, 1]`。 |
| `cost_breakdown` | 按记忆处理、操作决策、任务执行和评估角色记录的调用。 |

例如，同一博物馆用例的历史报告中，MemAgent 和 MemoChat 都选择了 `NOOP` 并得到 `[1]`。ReasoningBank 的回答包含正确门名和额外解释，精确匹配得到 `[0]`。另一次删除餐饮记忆的配对实验中，两个分支都得到 0 分。运行状态、证据是否可见、任务是否得分，可以在这几份报告中分别核对。[真实运行与报告索引](runs/README.md)

## LongMemEval 与 LoCoMo

四个 benchmark 的原始数据统一放在 `runs/local/official-bench/data/`（本地下载，不提交 Git）：

| Benchmark | 文件 | 任务类型 |
| --- | --- | --- |
| LongMemEval-S | `longmemeval_s_cleaned.json` | 多轮会话记忆问答 |
| LoCoMo10 | `locomo10.json` | 长会话记忆问答 |
| SWE-bench Verified | `swebench_verified.parquet` | 500 个真实代码修复任务 |
| WebArena | `webarena.raw.json` | 812 个网站操作任务，使用 ReasoningBank 修订版标注 |

前两者使用原有 `manifest.json` 冻结题单；后两者通过 `agent-manifest.json` 独立校验版本和 SHA-256，运行经过共享的 ReasoningBank 检索、上下文交付与工具调用边界。[交互任务接入、环境配置和运行命令](assets/benchmark-agents-runbook.md)。

```bash
.venv/bin/python -m pip install -e '.[agent-benchmarks]'
.venv/bin/python -m memory_harness.benchmark_agent_data --download
.venv/bin/python -m memory_harness.benchmark_agents list --benchmark swebench
.venv/bin/python -m memory_harness.benchmark_agents list --benchmark webarena
```

**离线核对模型实际看到了哪些证据。** 已有 LongMemEval 开发快照时，可回放同一组 ReasoningBank 命中，对比原生交付、首条前缀加摘录和多片段交付。报告按题指出哪些标注会话和轮次进入了最终输入。

```sh
.venv/bin/python -m memory_harness.benchmark_evidence \
  --root runs/local/official-bench/replications/bge-paced-development \
  --out runs/local/evidence-reasoningbank-dev --compare-delivery
```

多片段交付可在独立实验目录中按 `{"rank": "multi-passages-v1"}` 登记为 ReasoningBank 候选。正式对照与独立运行使用同一版嵌入适配器。

真实 benchmark 实验在开发集上用同一快照比较 P0/P1，然后将候选改动固化进原生系统。验证集选定版本后，A/B 各自正常检索与作答，正式测试关闭记忆操作提议。LongMemEval 分开记录官方 GPT-4o 和使用原版题型提示的本地 Qwen 两种评审结果，LoCoMo 保留原作者的题型评分和部分得分。[运行命令与结果目录](assets/benchmark-experiment-runbook.md) · [完整实验提示词](assets/benchmark-experiment-runbook.md#完整实验提示词) · [实验配置](assets/benchmark-experiment.json)

### 复现实验

两个入口都从已发布的开发候选开始，重新执行验证、冻结和正式评测。默认参加验证的系统为 ReasoningBank、MemoChat 和 MemAgent。模型端点、任务与评审模型见配置文件。首次运行需要 Python 3.11 或 3.12、Git、模型服务和联网下载数据的权限。使用自己的 Ollama 时，在实验配置的副本中填写可访问的端点，通过 `--config` 传入；保留登记的模型和摘要可复用原来的模型设置。华为云 BGE 使用 `MAAS_API_KEY`，LongMemEval 的官方 GPT 评分另需 `OPENAI_API_KEY`。[开发候选与证据摘要](assets/benchmark-candidates.json) · [Memory Operation Agent 的 P1 提示词](memory_harness/memory_operation_agent_p1.md)

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e . -r requirements-benchmark-scoring.txt
```

| 入口 | 正式测试范围 | 默认结果目录 |
| --- | --- | --- |
| `./run-benchmark-small.sh` | 首个通过验证且实际发生改动的系统。LongMemEval 40 题、LoCoMo 60 题，每题两个种子，共 200 个 A/B 配对。 | `runs/local/reproduce-small/sampled-40-60/reports/` |
| `./run-benchmark-full.sh` | 逐系统运行 LongMemEval 全部 139 道留出题、LoCoMo 全部 1,986 题。保留冻结为原生版本的系统，并标为原生重复对照。 | `runs/local/reproduce-full/reports/` |

两个脚本均支持 `--prepare-only`，用于只准备数据、核对题单和登记候选；支持 `--system reasoningbank` 等参数单独运行一个系统。重复执行同一命令可在原目录续跑。小样本使用固定题号，所有候选均未通过验证时，报告记录正式题尚未调度。[100 道题的固定清单](assets/benchmark-formal-panel-40-60.json)

使用华为云 GLM-5.3 执行 ReasoningBank 小样本时，可运行下方命令。评审用固定 DeepSeek 模型读取原版题型评分提示，结果记录在独立的 `maas` 轨道。默认配置继续使用 Qwen。

```sh
./run-benchmark-small.sh --config assets/benchmark-experiment-maas.json \
  --root runs/local/reproduce-small-maas
```

### ReasoningBank top‑1 提炼记忆对照

LongMemEval 的历史会话在本实验中对应一条历史经验。用会话中的用户请求建立索引，按 BGE-M3 相似度选中 top‑1。写入模型仅根据选中会话生成最多三条结构化记忆，GLM 从同一条经验里的条目作答。A 使用通用提炼提示，B 使用开发审计提出的证据保留要求。两组共享检索、预算和盲评口径。 [B 组写入规则](assets/reasoningbank-top1-evidence.md)

```sh
.venv/bin/python -m memory_harness.benchmark_reasoningbank_top1 diagnose
.venv/bin/python -m memory_harness.benchmark_reasoningbank_top1 compare \
  --candidate assets/reasoningbank-top1-evidence.md
```

在 24 道独立留出题、每题两个种子的 48 个配对中，通用提炼提示答对 **24/48（50.00%）**，加入证据保留要求后答对 **26/48（54.17%）**。逐题记录将增益定位到时间推理题 `0bc8ad92`，两个种子都由错转对。开发集和验证集各 12 题，两组在这两阶段的得分均持平。题单、提示词和分阶段报告输出到 `runs/local/reasoningbank-top1-distilled/`。[题单生成与运行入口](memory_harness/benchmark_reasoningbank_top1.py)

## 代码与验证

周期性 LongMemEval 对照现支持 `--memory-system reasoningbank|expel`。
ExpeL 保留规则投票、成败轨迹对比和有界反思重试，Harness 在历史快照上提出规则修改，
配对重放验收后提交。[ExpeL 接入、协议差异和服务器命令](assets/longmemeval-expel.md)

ExpeL 也可运行与 ReasoningBank 一致的双组周期对照。Harness 每 10 题分别验证事实交付策略和 ExpeL 规则修改，使用之后的首次答案测量配对准确率。[双组实验](assets/longmemeval-expel.md#双组周期系统干预)

| 位置 | 用途 |
| --- | --- |
| [run.sh](run.sh) · [launcher.py](memory_harness/launcher.py) · [cli.py](memory_harness/cli.py) | 选择系统、读取配置、调度批次和保存报告。 |
| [pipeline.py](memory_harness/pipeline.py) · [memory_system/](memory_system/) | 共享实验编排、内置 QA 和三套记忆系统实现。 |
| [stage_replay.py](memory_harness/stage_replay.py) · [post_retrieval.py](memory_harness/post_retrieval.py) | 记忆阶段重放、交付核验、操作干预和配对任务执行。 |
| [evaluation.py](memory_harness/evaluation.py) · [policy_evaluation.py](memory_harness/policy_evaluation.py) | 冻结系统评估、操作策略比较和重复统计。 |
| [框架设计](assets/memory-harness-framework.md) · [代码设计](assets/memory-harness-code-framework.md) · [SQLite 实验](assets/experiment-guide.md#sqlite-存储适配器与数据集实验) | 设计依据、接口约定及 SQLite 实验说明。 |

查看完整启动参数可运行 `./run.sh --help`。运行含 SQLite 用例的完整测试可使用以下命令。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[sqlite]'
.venv/bin/python -m unittest discover -s tests -v
```
