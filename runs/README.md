# 三套记忆系统的真实运行

`memory_system/` 中的 MemAgent、MemoChat 和 ReasoningBank 共用同一条 pipeline。MemAgent 和 MemoChat 用拯救者上的 Qwen 处理记忆，ReasoningBank 用华为云 BGE-M3 检索已有记忆。三者的操作决策均使用华为云 `deepseek-v4.1-flash`，任务均由拯救者上的 `qwen3.5:4b-q4_K_M-memory32k` 回答。[接入说明](../memory_system/README.md)

| 系统 | 实际调用次数（记忆 / 决策 / 任务） | 操作决策与任务结果 | 排序重放 |
| --- | --- | --- | --- |
| [MemAgent](review-001/memagent.json) | 3 / 1 / 1 | NOOP，回答 Cedar Gate，1/1 | 只有一条工作记忆，反转顺序无变化，录制时为 fail；新版离线重放标记为 not_applicable |
| [MemoChat](review-001/memochat.json) | 2 / 1 / 1 | NOOP，回答 Cedar Gate，1/1 | 摘要和选题均调用 Qwen，反转后顺序变化，目标证据仍可见 |
| [ReasoningBank](review-001/reasoningbank.json) | 2 / 1 / 1 | NOOP，回答给出了 Cedar Gate 并附带解释，精确匹配得 0/1 | 3 条候选按余弦相似度排序，反转后顺序变化，目标证据仍可见 |

三次运行使用同一个英文开发样例。星期二更新了星期五玻璃展柜的送货入口，餐饮仍走旧入口。判分采用独立预设的门名。三份报告均复现了原始交付。NOOP 只执行原始任务一次。请求账单在 `cost_breakdown`，同一请求在轨迹中可以再次出现，按调用 ID 核算。此前 Python HTTPS 传输遇到的 TLS 错误保存在 `runs/attempts/`。成功运行使用系统 curl 并校验证书。

另做了一次预先指定规则的 ReasoningBank 对照。规则要求问题涉及玻璃展柜时删除仅描述餐饮的条目。DeepSeek 选择了 DELETE，Qwen 收到的两个请求均有记录。原始和干预分支都给出了正确门名并附带解释，按同一个精确匹配规则均得 0 分。这次开发用例验证了操作交付和双分支执行。[真实操作报告](review-001/reasoningbank-ablation.json)

## 报告目录

- `local/` 保存启动脚本产生的本地批次。
- `review-001/` 保存评审后重新执行的三套系统和删除操作对照，回归测试使用这些记录。
- 本目录根部的三份系统报告是早期运行记录，`attempts/` 保存当时的传输失败记录。
- `sqlite/` 保存旧版 SQLite 数据集实验的[U17 对照报告](sqlite/u17-comparison.json)。
