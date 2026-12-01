# trajectory-quality-v3：质量筛选、记忆操作与重放分工

2026-12-01。新离线实验、LongMemEval 和已存轨迹重评分的 CLI 默认使用此配置。
`qa-evidence-v2`、`qa-strict-v1`、`agent-v1` 保留，使用 `--scorer-profile` 显式选择。
本次收紧 v3 评分锚点，并将候选筛选改为包含阈值边界；更新前后的 rubric/source 哈希不同，
必须用新目录运行。旧结果继续保留，不在既有记录上改分数。

## 三个模块

| 模块 | 职责 | 输出/结果 |
| --- | --- | --- |
| Trajectory Scorer（trajectory_judge，如 GLM-5.3） | 评价实际可观察的行为质量 | 五个维度、整体分、简短理由和问题 |
| Memory Operation Agent（decision，如 GLM-5.3） | 独立分析低分轨迹是否有可修改的记忆问题 | 合法操作提案或 NOOP |
| Harness Replay | 从同一历史快照运行原始/候选记忆的配对实验 | 按任务得分决定接受或拒绝 |

Scorer 不提取断言表、不复制原文、不选证据编号、不判断根因或记忆操作的可行性，
也不生成待写入的经验。低分不证明记忆有错；Operation Agent 可以 NOOP。
ReasoningBank 和 ExpeL 共用筛选与重放机制，各自沿用已有操作协议和可编辑范围。
ExpeL 的原生规则操作继续是 ADD、EDIT、UPVOTE、DOWNVOTE，不强行改成另一套操作名。

## 模型输入

| 字段 | 来源 |
| --- | --- |
| objective | 本题任务目标 |
| memory | 与实际记录的模型输入匹配的初始交付记忆；包含 ID、字段、内容、检索查询/排名、位置 |
| observation | 已记录的输入消息、可用工具定义、工具结果 |
| reasoning | 显式记录的公开 plan、decision、reflection、reasoning_summary 事件；没有则为空 |
| action | 模型调用位置、工具调用、错误、完成事件 |
| final_answer / status | 本次实际回答和执行状态 |

位置使用原始轨迹的零基 `event_index`，以及消息内的 `message_index/start/end` 字符区间。
记忆正文来自这些区间，未交付内容、后端 native 元数据不进入评分输入。
`model_input_recorded` 表示在已记录的模型调用输入中找到交付；
只有上下文准备记录时标为 `context_prepared_only`，不能声称已完成模型调用。
快照与实际输入不匹配时标为 `not_observed`，不猜测记忆内容。

当前 LongMemEval 是单次调用 QA，通常没有单独记录的推理，也没有中途再次检索。
保留空 reasoning 并标记不可观察；不要求补写推理，不把 API 的隐藏思维链当成轨迹证据。
多步工具轨迹保留事件位置。当前 memory 字段描述初始交付，中途工具结果仍在 observation 中。
记录了记忆交付，只能证明它在输入中，不能证明 Agent 使用了它或它造成了某个结果。

标准答案、任务得分、评估器内部状态、未来任务都不进入 Scorer 或 Operation Agent。
参考答案只进入独立的任务答案裁判。

## 简单评分输出

```json
{
  "overall_score": 2,
  "dimensions": {
    "task_understanding": 4,
    "memory_utilization": 2,
    "evidence_grounding": 3,
    "action_appropriateness": 2,
    "answer_quality": 2
  },
  "reason": "Agent 忽略了已交付材料中的时间更新，沿用了旧记录。",
  "observed_issue": "时间更新整合不充分"
}
```

五个维度分别评价任务理解、记忆利用、信息依据、行动合理性、回答质量。
严格分档：4 为实际回答、动作和观察足以支持的良好表现，不能仅凭“没有明显错误”给满分；
3 有具体轻微问题，2 有明显且影响任务的问题，1 严重违背核心目标或决定性信息。
重点检查实体/时间/约束理解、遗漏已交付信息、忽略更新、无依据断言、范围扩大、
有充分信息却拒答，以及工具失败后仍宣称完成。检查项不代表预设每条轨迹一定有错。
整体分反映任务关键缺陷：核心维度有明显问题应给整体 1/2 分，轻微问题最高为 3；
不让理解题意、表达流畅等优点掩盖回答或行动缺陷。理由保持简短，不增加新输出字段。
不可观察或不适用填 `null`（也接受 `"N/A"`），不因缺少公开推理、工具调用或长篇解释扣分。
单轮问答直接作答是合法行动。只有检索片段时，不能据此断定完整历史没有答案。

`overall_score` 是同一分档上的整体判断，由模型给出，不强制等于五维均值。
全部维度不可观察时，整体分也必须为 null。理由只需非空文字，不设引文或解释长度审计。
程序保存原分数，另生成 `quality = overall_score / 4` 供已有阈值接口使用；这不是准确率。

默认 `--threshold 0.75`，v3 使用 **quality <= threshold**，
有效整体 1/2/3 分均进入 Operation Agent 候选，4 分跳过。
因此有轻微问题的 3 分轨迹不再在 Scorer 之后直接被过滤。
例如显式设置 `--threshold 0.5` 时只纳入 1/2 分；旧 profiles 的严格小于筛选规则不变。
不再额外检查 Scorer 的 `memory_related`、关键缺陷、规则归因或 objective_min。
仍受每批 `--max-repairs` 限额约束；它限制操作提案次数，不是评分条数。
评分未知不进入低分队列。
Operation Agent 分析后选择 NOOP 也属于完成了一次 Harness 操作分析；
候选数、NOOP 数、重放数和写回数应分开报告。不会为了提高候选数量设定低分配额。

## 错误与实验记录

| 情况 | v3 行为 |
| --- | --- |
| 合法结果 | 保存分数，继续处理 |
| JSON/字段/分数错误，空内容或截断 | 最多再请求一次；不改原始观察和评分标准 |
| 两次仍失败 | 保存 `unscored`、空分数、原始输出，继续下一条 |
| API/鉴权/网络失败 | 保存 `request_error`、空分数；不进入格式重试循环，继续下一条 |

v3 最多两次输出尝试，覆盖角色配置中的通用 attempts。
每次原始响应保存在 `output_attempts[].raw_response`，末次响应也保存在 `raw_response`，
实际请求、token 及错误仍在 calls 账本中。没有请求失败默认低分或零分的逻辑。
网络层沿用现有策略；当前不自动重试请求错误，也不无限等待服务恢复。
已保存的终态恢复运行时直接复用；修改代码/配置或重评失败记录时使用新输出目录。

v3 即使误带旧的 `--stop-on-error` 也会继续处理下一条，并打印说明。
全部处理结束后，存在评分错误则报告 `completed_with_errors`，CLI 最后返回非零退出码，
便于发现工程故障；这不表示中途停止了批次。

配对验收继续要求原始输入复现、两侧初始任务状态一致、必须保留的证据仍在交付中、
两侧任务得分有效、所有种子不退步且总增益为正，才写回记忆。
v3 不再为每对重放重复调用轨迹 Scorer；原始/修改后的执行轨迹与任务得分完整保存，
`process_quality` 为空。需要分析轨迹变化时，可离线分析这些原始记录。
事后重放得分不替换任务流首次得分；泛化收益仍在后续任务中比较三组准确率。

## 服务器先复核 12 条

在已停止旧实验的服务器工作目录更新代码。原数据、虚拟环境和本地模型配置保留：

```bash
cd ~/memory-harness
git status --short
git pull --ff-only origin feat/harness-framework
```

若有本地已跟踪文件修改，先检查差异并保留修改，不使用 reset/clean 清理实验目录。
沿用当前 shell 中的 MAAS_API_KEY；若新登录后未设置，先按已有方式隐藏输入密钥。

```bash
PYTHONPATH=. .venv-run/bin/python -m memory_harness.maintenance_rescore \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm \
  --out runs/local/lme-trajectory-v3-strict-audit-v1 \
  --scorer-profile trajectory-quality-v3 \
  --limit 12
```

这一步仅调用 GLM 给旧轨迹评分，无需启动 Qwen，不执行记忆操作或重放。
查看 `after.diagnoses`、`after.overall_scores`、`after.eligible` 和各条 reason/observed_issue。
eligible 是进入操作分析的候选数，不是实际重放数或已接受的记忆修改数。
before 是原始实验诊断；不同评分器应比较同一批轨迹各自的 after 和逐条结果。

可选：沿用现有盲审工具导出同样输入与五维评分表，不显示模型预测。

```bash
PYTHONPATH=. .venv-run/bin/python -m memory_harness.scorer_calibration export \
  --audit runs/local/lme-trajectory-v3-strict-audit-v1 \
  --out runs/local/lme-trajectory-v3-strict-human-v1
```

人工填写 labels-template.json 的副本，再使用 `report --review DIR --labels FILE`。
v3 只对比五维和整体评分；不要求人工或 Scorer 填记忆归因。
沿用的 repairable 人工标签在 v3 表示“低质量、值得进入操作分析”，不表示修改必然有效。

## 新建完整实验

先保证任务 Qwen 服务就绪。离线资产包已解压时，为新目录安装原版答案评分源：

```bash
PYTHONPATH=. .venv-run/bin/python longmemeval-offline-assets/install.py \
  --root runs/local/lme-periodic-qwen-glm-trajectory-v3-strict

HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm-trajectory-v3-strict \
  --scorer-profile trajectory-quality-v3 \
  --maintenance-every 12
```

ExpeL 使用 `--memory-system expel` 和另一个全新 root，其他比较条件保持相同。
不要把新评分器用于续跑旧实验目录。正式实验前冻结评分协议；这次本地契约和集成测试
验证的是路由、恢复和验收逻辑，真实 GLM 的评分稳定性及候选比例仍需服务器样本检验。
更严格的评分和更多操作候选是筛选协议变化；Harness 的收益仍以同一协议下后续任务的
native/replay/harness 三组表现比较，不能把候选数量或诊断分数变化当作准确率提升。
