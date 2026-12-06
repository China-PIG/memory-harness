# 三套记忆系统的真实运行

`memory_system/` 中的 MemAgent、MemoChat 和 ReasoningBank 共用同一条 pipeline。MemAgent 和 MemoChat 用拯救者上的 Qwen 处理记忆，ReasoningBank 用华为云 BGE-M3 检索已有记忆。三者的操作决策均使用华为云 `deepseek-v4.1-flash`，任务均由拯救者上的 `qwen3.5:4b-q4_K_M-memory32k` 回答。[接入说明](../memory_system/README.md)

| 系统 | 实际调用次数（记忆 / 决策 / 任务） | 操作决策与任务结果 | 排序重放 |
| --- | --- | --- | --- |
| [MemAgent](review-001/memagent.json) | 3 / 1 / 1 | NOOP，回答 Cedar Gate，1/1 | 只有一条工作记忆，反转顺序无变化，录制时为 fail；新版离线重放标记为 not_applicable |
| [MemoChat](review-001/memochat.json) | 2 / 1 / 1 | NOOP，回答 Cedar Gate，1/1 | 摘要和选题均调用 Qwen，反转后顺序变化，目标证据仍可见 |
| [ReasoningBank](review-001/reasoningbank.json) | 2 / 1 / 1 | NOOP，回答给出了 Cedar Gate 并附带解释，精确匹配得 0/1 | 3 条候选按余弦相似度排序，反转后顺序变化，目标证据仍可见 |

三次运行使用同一个英文开发样例。星期二更新了星期五玻璃展柜的送货入口，餐饮仍走旧入口。判分采用独立预设的门名。三份报告均复现了原始交付。NOOP 只执行原始任务一次。请求账单在 `cost_breakdown`，同一请求在轨迹中可以再次出现，按调用 ID 核算。此前 Python HTTPS 传输遇到的 TLS 错误保存在 `runs/attempts/`。成功运行使用系统 curl 并校验证书。

另做了一次预先指定规则的 ReasoningBank 对照。规则要求问题涉及玻璃展柜时删除仅描述餐饮的条目。DeepSeek 选择了 DELETE，Qwen 收到的两个请求均有记录。原始和干预分支都给出了正确门名并附带解释，按同一个精确匹配规则均得 0 分。这次开发用例验证了操作交付和双分支执行。[真实操作报告](review-001/reasoningbank-ablation.json)

## ReasoningBank MaaS 小样本基线（2026-11-22）

回退标记为 `baseline/reasoningbank-maas-2026-11-22`。可用 `git show baseline/reasoningbank-maas-2026-11-22` 查看提交，或用 `git switch --detach baseline/reasoningbank-maas-2026-11-22` 检出该快照。

开发集的提示词对照使用任务输出上限 768 token。独立验证和正式评估统一使用 GLM-5.3、BGE-M3、种子 42 和 43、12,000 字符记忆预算，以及每次任务调用 3,072 token 的生成上限。A 使用原有交付，B 使用验证通过并冻结的 `multi-passages-v1`，候选指纹为 `ac978e0bb3f7`。正式评估固定 LongMemEval 40 题和 LoCoMo 60 题，报告共记录约 4.14 小时实验时间。 [实验配置](reasoningbank-maas-2026-11-22/study/config.json) · [预算调整记录](reasoningbank-maas-2026-11-22/study/output-budget-amendment.json) · [冻结候选](reasoningbank-maas-2026-11-22/study/frozen/reasoningbank.json)

| 正式评估 | 完整评分配对 / 计划 | A | B | B − A | 执行失败计零时 B − A |
| --- | ---: | ---: | ---: | ---: | ---: |
| LongMemEval，MaaS 盲评准确率 | 76 / 80 | 51.32% | 80.26% | +28.95 个百分点 | +27.50 个百分点 |
| LoCoMo，官方题型评分 | 110 / 120 | 0.4637 | 0.4730 | +0.0093 | +0.0162 |

400 个计划执行单元中有 383 个取得评分，其余 17 个（A 组 8 个，B 组 9 个）在两次尝试中都触及生成上限并返回空正文。LongMemEval 使用原版题型提示交由 MaaS 盲评，官方 GPT‑4o 轨道仍待评分。LoCoMo 已核对官方评分脚本一致性。 [正式报告](reasoningbank-maas-2026-11-22/formal/report.md) · [逐题配对](reasoningbank-maas-2026-11-22/formal/paired.json) · [失败审计](reasoningbank-maas-2026-11-22/formal/terminal-failure-audit.json)

开发和验证材料随同归档。[P0/P1 对照](reasoningbank-maas-2026-11-22/development/prompt-policies/report.md) · [记忆交付证据](reasoningbank-maas-2026-11-22/development/delivery-evidence/report.md) · [固定召回对照](reasoningbank-maas-2026-11-22/development/fixed-delivery/report.md) · [部分总结压力测试](reasoningbank-maas-2026-11-22/development/redundancy/report.md) · [验证集候选比较](reasoningbank-maas-2026-11-22/validation/report.md)

归档清单记录了每个快照文件的 SHA-256 与原始路径。逐调用请求、响应和运行缓存保存在 `runs/local/`。失败审计中的逐次尝试路径相对于 `runs/local/reasoningbank-maas-validation/`。 [归档清单](reasoningbank-maas-2026-11-22/source-manifest.json)

## ReasoningBank 周期维护实验全量归档

2026-12-04 的 seed 42 运行覆盖 LongMemEval-S 的全部 500 题，包含原生 ReasoningBank 和 ReasoningBank + Harness 两组的 1,000 个计划题位。Harness 每 10 题维护一次，提交了 5 次经验库修改，并从第 381 题起启用 `multi-passages-v1`。

| 评估范围 | 双侧有分 / 计划题数 | 原生 | Harness | 差值 |
| --- | ---: | ---: | ---: | ---: |
| 全程 | 382 / 500 | 137 / 382（35.86%） | 153 / 382（40.05%） | +4.19 个百分点 |
| 首个维护窗口后 | 373 / 490 | 135 / 373（36.19%） | 151 / 373（40.48%） | +4.29 个百分点 |

逐题评分保留两组的所有题位，包括缺答和评审失败。轨迹包包含首次作答、经验库与策略版本、100 个窗口检查点、维护重放及向量缓存。公开版对两条基准会话中的凭据形式片段做了局部遮盖。归档清单保留遮盖范围、文件 SHA-256 和实验代码提交。

[逐题评分](reasoningbank-system-periodic-2026-12-04/seed-42/longmemeval-summary.json) · [归档清单](reasoningbank-system-periodic-2026-12-04/seed-42/archive-manifest.json) · [完整运行轨迹（Git LFS）](reasoningbank-system-periodic-2026-12-04/seed-42/reasoningbank-seed42-20261204-100545-public.tar.gz)

## 报告目录

- `local/` 保存启动脚本产生的本地批次。
- `review-001/` 保存评审后重新执行的三套系统和删除操作对照，回归测试使用这些记录。
- 本目录根部的三份系统报告是早期运行记录，`attempts/` 保存当时的传输失败记录。
- `sqlite/` 保存旧版 SQLite 数据集实验的[U17 对照报告](sqlite/u17-comparison.json)。
