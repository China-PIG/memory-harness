# ExpeL 与 Harness 的 LongMemEval 对照

`--memory-system expel` 在现有周期实验入口中启用 ExpeL。默认仍为 ReasoningBank；
ExpeL 和 ReasoningBank 必须使用不同的输出目录。每个系统分别运行 native、replay、
harness 三个分支。模型配置、题单、种子和评审口径保持一致，比较各系统内 Harness
相对 native/replay 的增量。跨系统比较应使用相同代码版本新建结果目录。

## 记忆和原生学习

实现依据 [ExpeL 论文 §4](https://arxiv.org/html/2308.10144#S4)。这是连续学习和
LongMemEval 的适配版本，不是原文训练集/测试集协议的完整复现。

- 规则存放在 `MemoryVersion.state.U`，具有稳定 ID、内容、来源和 importance 计数。
  ADD 初始化为 2，EDIT/UPVOTE 加 1，DOWNVOTE 减 1，减到 0 删除。importance
  不作为正确率，也不用于重排规则。原生提炼可对整个规则库投票、编辑。
- 完整可观察轨迹存入 `expel-trajectories/<hash>.json`，记忆快照只保存内容寻址引用。
  池包含成功和失败轨迹；原始参考答案、评审提示和隐藏推理不进入池。
- 每题先记录首次答案和得分，再执行原生学习。已完成且得分为 0 的任务默认允许
  一次反思重试。反思只在该题重试时交付，不写入持久规则。重试结果不替换首次得分。
- 同一问题、同一历史上下文的成功/失败轨迹进行成对对比；不同问题不能组成成败对。
  不足成功样本、只有失败或评审未知时，不伪造成功经验。
- 每积累 4 条成功尝试，原生模型提炼一批共性经验；尾部不足 4 条继续留在池中等待。
  成败对提炼不必等待成功批次。Replay 别名保留 question_id，因此可与原题形成对比。
- 只有外部裁判确认成功的尝试可生成供检索的过程性示例。原始轨迹保留用于审计和
  原生提炼；跨题交付的是去除个人事实、具体日期、数字和答案的过程性摘要。
  摘要是模型生成的抽象，不是原始轨迹逐字重放，也不能保证语义脱敏绝对正确。

规则列表按插入顺序交付，成功示例按问题的 BGE 相似度检索 top-2。
规则与示例共用和 ReasoningBank 相同的 2000 字符过程记忆上限；本题会话事实仍单独
检索 top-5，总交付预算 12000 字符。随着规则增多，后面的规则或示例可能无法交付，
实际命中、截断和内容均保存在快照中。BGE 替代论文的 MPNet/FAISS 是另一项协议适配。

模型分工：Qwen 执行首次任务、原生重试和 Harness 重放；experience_writer 模型负责
反思、示例抽象、原生规则提炼；decision 提议离线规则修改；trajectory_judge 诊断轨迹。
答案裁判默认继承 trajectory_judge。模板使用 GLM-5.3，密钥只从 MAAS_API_KEY 读取。
原生学习只接收二元成功反馈，不读取标准答案。

## Harness 的额外维护

每 n 题，Harness 评分最新批次首次执行的轨迹。默认 `trajectory-quality-v3` 只评价行为质量，
低分轨迹由独立 Operation Agent 判断是否有记忆问题，再提出操作或 NOOP；
旧 QA profiles 仍保留各自的归因筛选。[v3 评分与运行说明](trajectory-quality-v3.md)
使用 ExpeL 原生的四种操作，不能改成功示例、原始轨迹、会话事实、检索器
或上下文预算。对已有规则的操作必须命中当时完整交付的规则，截断或未交付的规则
不可修改；缺失规则可通过有来源的 ADD 提出候选。

候选从历史快照建立，分别重放原版和修改版，要求初始任务状态相同、原版输入能够
复现、必须保留的证据仍在实际交付中、全部配对有有效评分、各种子不退步且总得分
严格提升，才写回当前记忆。当前规则已被原生学习修改时，陈旧补丁拒绝提交，不覆盖
新的内容或投票。仅修改 importance 的投票通常不改变当前提示，因此不会单独通过
严格的任务得分增益门槛。该验收只验证目标任务的配对种子，不证明所有其他任务不退化；
泛化收益以维护后的首次任务得分衡量。

Replay 分支匹配 Harness 的主要重放调用数量，然后照常原生学习。三个分支的原生
重试上限一致，但实际重试次数可以不同，不能宣称总计算量完全相等。模型调用和
token 成本包含原生反思、重试、提炼、Harness 诊断和重放，输出在 report.json。

## 服务器运行

代码更新后可直接沿用已通过检查的 `server-qwen-glm.json`，无需再启动模型服务。
配置中没有 expel 节点时，使用 native_retries=1、success_batch_size=4；要修改可增加：

```json
"expel": {"native_retries": 1, "success_batch_size": 4}
```

也可使用完整模板 `assets/offline-maintenance-expel.json`。不接受未知 ExpeL 参数，
配置、源码、重试上限和批次大小均登记绑定，同目录不可换参数续跑。

在服务器创建新的 ExpeL 目录，并把已经下载的离线评分规则安装到该目录：

```bash
cd ~/memory-harness
PYTHONPATH=. .venv-run/bin/python longmemeval-offline-assets/install.py \
  --root runs/local/lme-periodic-expel-glm

HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen-glm.json \
  --memory-system expel \
  --root runs/local/lme-periodic-expel-glm \
  --maintenance-every 12
```

运行前需要独立的服务器 tmux 会话；同一 Qwen API 同时承接多项实验会排队。
默认 500 题、种子 42/43，41 次完整批次维护，末尾 8 题继续学习但不再维护。
这属于在线顺序评估；LongMemEval 历史重叠分组和自定义裁判轨道继续单独报告。
不要在旧 ReasoningBank 结果目录运行 ExpeL，也不要在一个正在运行的实验工作目录
覆盖源码；部署新代码应等当前实验结束，或使用独立 checkout。

输出中的 `memory_system: expel` 和 `backend_limitations` 明确记录适配条件。
`expel-trajectories/` 为原始轨迹池，`memory-versions/` 为规则和池引用快照，
`experience.json` 记录首次得分、原生重试次数和规则更新，
`experience.json.expel/` 保存反思、原生重试和提炼的可恢复记录；
`batches/*/maintenance/` 保存 Harness 提议、重放和验收记录。
