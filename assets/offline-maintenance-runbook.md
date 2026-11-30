# 周期离线记忆维护：首个完整周期

服务器挂载模型、Qwen 任务模型与独立强模型配置见[服务器运行说明](offline-maintenance-server.md)。

本入口实现：原生 ReasoningBank 连续运行 n 个任务并提炼经验 → 对已完成轨迹离线评分 →
针对低分且有记忆依据的轨迹提出 memory operation → 恢复原始记忆与任务环境配对重放 →
符合预先登记的验收条件才写回持久记忆 → 冻结后在后续任务上比较准确率。

这是独立于旧 `pipeline` 的入口。首版有三组：`native`（正常学习后的原生记忆）、
`replay`（额外重试并由原生经验写入器继续学习）、`harness`（离线维护后的记忆）。
三组从同一份 n 轮历史的记忆检查点分叉。后续评测期间均冻结记忆，避免测试反馈再次用于调优。

## 不调用 API 的完整运行

```sh
./run.sh offline --demo --out runs/local/offline-maintenance-v1
```

示例使用脚本化任务模型和本地送货工具，验证错误规则修正、真实工具重放、版本写回和新任务读取。
学习任务的目的地是 Cedar Gate，后续任务是 East Gate。修正存储的是“先查当次送货记录”这一规则。
这是确定性的集成验证，不是实际模型能力或 benchmark 提升的证据。
相同命令重复运行读取已完成回执，不重复调用。输入、配置或实现版本变化时，使用新的输出目录。

## 使用真实模型

```sh
./run.sh offline \
  --study assets/offline-maintenance-study.json --n 1 \
  --config assets/offline-maintenance-config.json \
  --out runs/local/offline-maintenance-live
```

示例题仅用于检查接入，不是正式题单。正式实验应换成预先划分、同分布且互不重复的学习与后续任务。
`initial_bank` 是原生 ReasoningBank 行：`task_id`、`query`、`memory_items`；可以为空。
`episodes` 按时间顺序排列，前 `--n` 个用于学习，其余用于后续评测。每条任务有唯一 `id`、
非空 `question`、可选 `group`。学习和后续的 ID、group 不得重叠。
内置 QA 任务另需 `accepted_answers`，仅供本地精确匹配评分，绝不发送给轨迹评审、操作决策或经验写入模型。
题目中可以提供当时可用的公开事实，但不要把私有参考答案混进问题。

模型角色独立配置：`task`、`trajectory_judge`、`decision`、`experience_writer`。
使用原生 BGE-M3 检索；鉴权沿用 `MAAS_API_KEY` / 项目钥匙串。
调用通过现有 ChatModel 与 HttpAgentClient，保留实际请求、工具事件和 token 使用记录。

## 评分和验收

- 参考 [AgentDiagnose](https://github.com/oootttyyy/AgentDiagnose) 的目标质量与四个过程维度；
  本实现额外将实际模型输入、工具观察与结果交给评审，并要求提供事件索引依据。
- 每维 1–4 分；不适用或不可观察为 null，平均分排除 null。
  `objective_quality` 衡量任务描述是否明确，不表示任务成功，不计入过程均分。
- 默认筛选：目标质量 ≥ 3，过程均分除以 4 后 < 0.75，并且诊断明确支持一个记忆问题。
  通过 `--objective-min`、`--threshold`、`--max-repairs` 配置；评分错误保留为 `judge_error`，不按低分处理。
- 沿用 P1 JSON 协议和操作编译器，支持 ADD、UPDATE、DELETE、LINK、UNLINK、SPLIT、MERGE
  及上下文预算/策略修改。操作作用于完整记忆；截断记录不得破坏性重写，可提出有来源的 ADD。
- 默认用种子 42、43 从任务起点重新执行原始/修改两分支。必须恢复相同环境初态、复现原始交付、
  在重新检索后的修改交付中保留 `must_preserve`，且所有配对完成、每个种子任务分差非负、总分差为正。
  过程分提高但任务分持平，首版会拒绝写回。`--replay-seeds` 可预先配置重放种子。
  两分支重放也保存过程复评分；这些诊断分单独报告，不替代任务得分的写回门槛。
- 原生对照正常保留前 n 轮提炼的经验；额外重放组按 Harness 两分支的任务重试次数执行并提炼经验。
  它匹配任务重试次数，不匹配评审、决策及写入带来的全部计算量；不能据此声称计算预算完全相同。
- 修正只提交实际改变的单元和结构。若原记忆在捕获后已有冲突修改，拒绝过时补丁。
  原始版本与失败试验一直保留；通过修正的记忆关联诊断、决策和重放来源。

## 接入工具任务

通过 `--task-factory your_module:make_task` 载入可信的 Python 适配器，工厂接受一条 episode。
任务对象提供：

```python
class Task:
    id: str
    def restore(self): ...          # 每次返回独立、可恢复的环境
    def context_seed(self, query): ...  # 返回 ContextSeed：公开指令、工具和初始观察
    def score(self, trace): ...     # 返回二元 0/1；参考信息仅在这里使用
```

环境提供 JSON 可序列化的 `state`、`execute(name, arguments)` 和可选 `close()`。
`restore()` 必须恢复同一个任务初态，不能复用修改后的业务状态；资源应由 close 释放。
`maintenance_demo.DeliveryTask` 是可运行的工具任务示例。
现有 SWE-bench/WebArena 命令不自动变成该入口的可恢复任务，仍需对应的工厂适配。
当前仅从任务起点重放，未实现任意中间步骤恢复。

## 结果与继续维护

`report.json` 保存三组在后续任务上的准确率、完整配对净变化、错→对/对→错、异常和调用成本。
主统计使用完成评分的样本，同时保留全计划失败计零的敏感性统计。
`seed-*/learning/` 保留原始轨迹和经验；`maintenance/` 保留评分、提案、两分支重放与验收；
`replay-control/` 保存额外重放；`future/` 保存冻结后的三组测试；`frozen.json` 给出各组记忆引用。
`memory-versions/<sha256>.json` 是持久、内容寻址的完整记忆，可读取并继续用于后续周期：

```python
from memory_harness.maintenance_memory import MemoryArchive
version = MemoryArchive("runs/local/offline-maintenance-v1/memory-versions").read(memory_ref)
# runtime.run(version, next_episode, seed) 执行下一任务。
# LongitudinalHarness.maintain(completed_episodes, version, new_directory) 执行下一次离线维护。
```

命令行当前执行一个完整维护周期；多周期可使用以上 Python API 编排。
调参应在开发/验证数据完成后固定，不应根据 `future/` 的结果修订同一轮维护。
旧任务重放只提供事后修复证据，最终迁移收益以未来任务结果为准。
