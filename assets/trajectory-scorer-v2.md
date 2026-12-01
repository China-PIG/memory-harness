# LongMemEval 轨迹评分器：依据、实现与复核

2026-12-01：以下 QA 评分器保留为对照；新实验默认使用职责简化的
[`trajectory-quality-v3`](trajectory-quality-v3.md)。本文的证据/归因筛选仅适用于旧 QA profiles。

2026-11-30。新配置名 `qa-evidence-v2`。这是当前单次调用 QA 适配器的诊断标准，
不是新的任务正确率指标，也不是下列论文方法的完整复现。

## 调研结论

| 一手资料 | 查阅内容与对本项目的启发 | 实现边界 |
| --- | --- | --- |
| [AgentDiagnose 原始评分提示](https://github.com/oootttyyy/AgentDiagnose/blob/6ac7beddfb7a3b064d4ec537d6bd83fe928741e3/evaluator/scorers/prompts/prompt.py)；同提交 `reasoning_quality.py` | 原实现有 1–4 档说明，过程维度面向网页代理，汇总时除以 4 再取均值。不能把回退、任务分解机械用于一次调用的记忆问答。 | 保留 `agent-v1` 供旧标准审计；新 QA 标准单独版本化。没有声称原项目没有分档标准。 |
| [RAGAS，2309.15217v2，§3](https://arxiv.org/html/2309.15217v2#S3) | 区分上下文支持、回答相关性等方面，并拆出回答中的断言检查支持关系。 | 本项目采用简短断言表和引用校验，没有引入 RAGAS 包或复现其全部计算。 |
| [RAGChecker，2408.08067v1，§3](https://arxiv.org/html/2408.08067v1#S3) | 检索和生成应分开诊断；细粒度断言可帮助定位问题。论文部分指标使用参考答案。 | 此处轨迹评分没有参考答案，只能标记“检索缺失或未观察到”，不能报告检索召回率或断定全历史没有答案。 |
| [G-Eval，2303.16634v3](https://arxiv.org/abs/2303.16634v3) | 明确评价标准、结构化结果，并以人工判断验证评审有效性。 | 借鉴标准与表单设计；没有实现概率加权或索取隐藏推理。 |
| [Judging LLM-as-a-Judge，2306.05685v4](https://arxiv.org/abs/2306.05685v4) | LLM 评审存在位置、冗长、自我偏好等偏差，需要检验人机一致性。 | 提示不奖励篇幅，输入去掉模型身份，并提供隐藏模型预测的人工复核导出；不声称偏差已消除。 |

这些材料支持“明确标准、证据分解、独立复核”的方向，**不直接证明本项目的阈值、
四个 QA 维度或修复规则已经最优**。以下分档及筛选是本项目的工程设计，须用实际样本检验。

## 探索性严格提示词 qa-strict-v1

针对观测到的高分集中现象，新增可显式选择的 `--scorer-profile qa-strict-v1`。
标准 `qa-evidence-v2` 提示词保留；选择严格版时只改变提示词及其版本登记，
不对模型分数做减法，不改汇总公式、候选筛选门槛、事实隔离或重放验收。

严格版将普通合格表现明确设为 3 分；4 分需要逐项积极证据，而非“没发现错误”。
它要求主动核对反证、时间更新、遗漏事实、拒答范围和无依据的全称断言。
例如“这些检索片段没有相关记录”可以是合理拒答；仅看到片段却声称“整个历史没有记录”，
会作为有待举证的关键事实范围问题检查，不能继续用流畅表达或正确日期换算掩盖。
无可用事实时，不把检索缺失自动判成“没有读懂证据”；不适用维度仍为 null。

对于有依据的 1/2 分问题，提示词会主动考虑 `missing_rule` 假设，例如先检查更新、
限定缺失断言的范围、聚合决定性事实、核对证据后再拒答。进入重放前无需证明因果关系，
但仍须有回答与已送达历史引用、关键问题和可复用的程序规则建议。
没有这些依据时，不能为了增加重放数量强制标为记忆问题。

严格版是开发阶段的评分敏感性实验。应在同一批预先固定的轨迹上比较有效评分率、分数分布、
记忆归因、候选数量和重放结果，保留两个配置的完整输出，不能只保留接受修改较多的版本。
正式评估前冻结所用提示词；正在运行的实验不要中途换评分版本。
平均分下降不保证进入重放：当前仍要求关键问题对应最低维度低于阈值，并有程序性记忆假设。

服务器更新代码后，先用严格版重新审计 12 条（仅 GLM，无需 Qwen）：

```bash
PYTHONPATH=. .venv-run/bin/python -m memory_harness.maintenance_rescore \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm \
  --out runs/local/lme-qa-strict-audit-v1 \
  --scorer-profile qa-strict-v1 --limit 12 --stop-on-error
```

审计中的 `before` 仍是原始实验保存的诊断，不是最近一次复核的结果。
比较新旧提示词时应比较两个审计目录中的 `after` 与逐条诊断。
审计不执行重放；实际测试严格提示词对后续任务的影响，需在新实验目录启动：

```bash
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm-strict-v1 \
  --scorer-profile qa-strict-v1 --maintenance-every 12
```

本地契约测试只能验证路由、记录、校验和筛选逻辑，不能证明 GLM 会降低分数或增加有效候选。

## 新的分档

| 维度 | 4 | 3 | 2 | 1 |
| --- | --- | --- | --- | --- |
| faithfulness：事实依据 | 关键断言均由历史支持，或合理拒答 | 仅次要细节缺依据 | 关键断言缺依据、过度推断 | 直接违背关键历史 |
| evidence_use：使用已有证据 | 使用了回答所需的已送达证据 | 轻微遗漏 | 漏掉决定性事实、错误聚合、有证据却拒答 | 忽略或颠倒决定性证据 |
| temporal_consistency：时间一致性 | 正确处理相关日期、更新、顺序 | 轻微时间表述不准 | 混淆时间或使用旧状态 | 与明确的更新、先后关系相反 |
| answer_relevance：回答相关性 | 回答目标和范围准确 | 次要范围遗漏 | 漏主要问题 | 回答了别的问题 |

- `objective_quality` 单独衡量题目是否明确，不表示回答正确。
- 无适用的时间要求时，该维度为 `null`，不自动给 3/4 分；没有可用历史时，
  不能把检索缺失算成“没有读懂已有证据”。没有回答时，过程质量为未知。
- 每个非空分数，包括高分，都须引用实际证据编号；关键断言另列支持、矛盾、无法验证。
  关键断言检查不完整，不能给事实依据 4 分。
- 2026-12-01 修正引用交互：模型从 `evidence_catalog` 选择 `E0001` 等编号。
  程序将编号还原成 `source`、原文 `quote`、`start/end` 区间，逐字核对来源。
  `factual_evidence_ids` 与 `procedural_evidence_ids` 明确哪些条目可支持事实或规则归因。
  长文本使用最多 320 字符、重叠 64 字符的原文窗口，不改写、归一化或模糊匹配。
  保存过的 `source/quote` 格式仍须严格匹配才能通过，不会自动“纠正”为另一个来源。
  这只验证引用来源，**不证明语义蕴含判断正确**；人工复核仍有必要。

2026-12-01 补充断言来源类型 `claims[].basis`：`history` 表示个人历史事实，
`question_derivation` 表示由题目直接推导的日期、算术或逻辑约束，
`delivered_context` 表示仅对已送达材料内容的描述。前者须引用历史事实证据，
题目推导须引用题目，后者不能扩大为“整个历史没有这件事”。
例如，题目日期 2023/03/20 减 5 天可以得到 3 月 15 日；这不证明用户当天做了什么。
来源类别及推导是否正确仍由模型判断，代码只检查结构、引用来源及评分一致性。
所有维度即使为 null 也须显式提供 `score/justification/evidence`；数值评分必须有证据。
缺字段会报告完整路径，如 `process.answer_relevance.evidence`，不会自动补造证据或改成低分。

解释的 240 字符、建议/旧式引文的 400 字符及断言摘录的 600 字符是精简输出的建议，
不是有效评分的硬门槛。超过建议长度时保留完整原文，并记录 `format_warnings`，不为此重试或
丢弃评分。空的必填说明、错误类型仍会拒绝，并指出具体字段路径；断言和引文依然完整核对，
不能通过截断文字使无效引用通过。

## 诊断输入和归因

评分器只接收题目、实际回答、实际模型输入消息，以及由输入区间定位的已送达记忆。
不接收任务得分、标准答案、后续轨迹、未送达完整历史、后端 native 元数据或隐藏推理。
传入快照须与轨迹记录的模型输入一致，才能恢复记忆 ID。历史、示例和反思都不能冒充可编辑规则。

归因分成 `procedural_memory`、`retrieval_gap_or_unobserved`、`generation`、`none`、`unknown`。
仅低分不构成记忆归因。程序性记忆假设必须同时有：关键问题、实际回答引用、
决定性已送达历史引用，以及一条可复用的改进建议。可区分两种假设：

1. `bad_rule`：可见规则有误，须引用每个目标规则的 ID 与文本。
2. `missing_rule`：缺少某种通用阅读或聚合方法，不能伪造现有规则 ID。

两者都记录为 `hypothesis`，不能从一次轨迹宣称因果关系。建议仍须经过操作策略、
历史状态复原、配对重放和原有任务得分验收。个人事实不能因此成为跨题程序记忆。

## 分数和候选筛选

`quality` 仍是非空维度分数除以 4 后的均值，只用于描述，不能解释为准确率或成功概率。
另报 `critical_quality`（非空维度最低值）、`observed_dimensions`、具体问题及归因。

旧标准要求平均分低于阈值。新标准要求有引用支持的关键问题（对应某维度 1/2 分），
最低维度分低于阈值、有程序性记忆假设，且题目明确。例如 `1,4,4,4` 的均值为
`0.8125`，但关键缺陷不会被均值掩盖。提高阈值也不会把没有关键问题的轨迹自动列入修复。

**验收没有放宽**：原始输入须复现、任务初始状态一致、必要证据保留、两侧任务评分有效，
所有配对种子不退步且总提升为正，才允许沉淀。只提高诊断分不能提交记忆。
ReasoningBank 和 ExpeL 共用此诊断入口，保留各自的原生记忆操作约束。

## 服务器先复核，随后再运行新实验

如果旧版复核出现 `QA evidence quote does not occur in its source`，说明模型返回的
来源与引文未通过核对，不能解释成低分，也不能通过提高输出预算解决。
新实现让模型选择已有证据编号；校验失败时，有界重试会反馈具体字段路径，
保持原始证据和评分标准不变，不把失败回答当作新证据。最终错误会直接打印。
已有失败记录保留；更新代码后须换输出目录。

先用已导出的同一条轨迹检查新引用方式（无需启动 Qwen）：

```bash
cd ~/memory-harness
PYTHONPATH=. .venv-run/bin/python -m memory_harness.maintenance_rescore \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm \
  --out runs/local/lme-qa-catalog-smoke-v1 \
  --scorer-profile qa-evidence-v2 --limit 1 --stop-on-error
```

只有看到 `after.diagnoses.scored=1` 才说明这条输入取得有效诊断。
`judge_error` 或 `stopped_on_error` 时保留输出中的具体错误，不继续扩大样本。
本地契约测试覆盖引用协议、错误和重试；服务器 GLM 的有效率需用真实调用验证。
单条成功仍不表示人机校准通过。随后用下面的新目录复核 12 条。

如果需要检查特定失败题，使用 `--episode-id`，避免重新评分前面的记录：

```bash
PYTHONPATH=. .venv-run/bin/python -m memory_harness.maintenance_rescore \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm \
  --out runs/local/lme-qa-schema-smoke-v1 \
  --episode-id gpt4_68e94288 \
  --scorer-profile qa-evidence-v2 --limit 1 --stop-on-error
```

每次改变代码或配置均须换新输出目录，原始回答和既有失败记录继续保留。

先将本次代码同步到服务器的新工作目录，保持原始实验目录不变。以下以服务器原项目为例，
若使用 worktree，`cd` 到新代码目录，并保留下面的原数据绝对路径。

```bash
cd ~/memory-harness
PYTHONPATH=. .venv-run/bin/python -m memory_harness.maintenance_rescore \
  --config ~/memory-harness/server-qwen-glm-output-v2.json \
  --root ~/memory-harness/runs/local/lme-periodic-qwen-glm \
  --out ~/memory-harness/runs/local/lme-qa-catalog-audit-v1 \
  --scorer-profile qa-evidence-v2 --limit 12
```

审计只调用现有配置中的轨迹模型 GLM，不需 Qwen 服务，不改旧数据，不运行记忆修改或重放。
新审计输出目录须与原始数据分开；同目录仅允许完全相同的版本和输入续跑。
不要用修改后的标准接着覆盖旧实验。

```bash
PYTHONPATH=. .venv-run/bin/python -m memory_harness.scorer_calibration export \
  --audit runs/local/lme-qa-catalog-audit-v1 \
  --out runs/local/lme-qa-evidence-v2-review
```

独立复核者先阅读导出的 `rubric.json` 和 `cases.json`，复制 `labels-template.json` 为
`human-labels.json` 并填写 1–4 分、归因和是否适合尝试程序修复；不确定的字段保留 null。
先标注、后查看模型诊断，避免照抄模型分数。建议两位复核者独立标注后讨论分歧。

```bash
PYTHONPATH=. .venv-run/bin/python -m memory_harness.scorer_calibration report \
  --review runs/local/lme-qa-evidence-v2-review \
  --labels runs/local/lme-qa-evidence-v2-review/human-labels.json
```

报告包含各维度人机一致率、序数 MAE、可评分覆盖情况、归因一致率、修复候选的 precision/recall。
没有标注时指标是 null；评分失败和缺失值不会被默认为满分或零分。
首批 12 条属于定位问题的小样本，不能据此宣称已校准。应扩展到高低分、拒答、时间更新、
证据缺失和两种记忆系统，冻结标准后在另一个未调参的样本集检验。

标准冻结且复核通过后，在**新输出目录**启动完整实验：

```bash
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm-qa-v2 \
  --memory-system reasoningbank --scorer-profile qa-evidence-v2 \
  --maintenance-every 12
```

ExpeL 使用 `--memory-system expel` 并换新目录。任务 Qwen、辅助 GLM、embedding 的模型选择不变。
答案正确率继续由独立 `AnswerJudge` 的原始 LongMemEval 提示计算。回放提升是验收条件，
对后续题是否有效仍须比较三组原始任务成绩，不能用修复题上的回放提升代替。
