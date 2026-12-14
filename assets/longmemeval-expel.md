# ExpeL 与 Harness 的 LongMemEval 对照

`--memory-system expel` 在现有周期实验入口中启用 ExpeL。默认仍为 ReasoningBank；
ExpeL 和 ReasoningBank 必须使用不同的输出目录。每个系统分别运行 native、replay、
harness 三个分支。模型配置、题单、种子和评审口径保持一致，比较各系统内 Harness
相对 native/replay 的增量。跨系统比较应使用相同代码版本新建结果目录。

## 三轮 ExpeL 对照

三轮都用 seed 42、每 10 题维护和同一份 LongMemEval-S 题序。Native 和 Harness 都用 ExpeL
原生的规则、成功示例和在线学习，最终按首次作答评分。系统操作作用于事实会话的召回、
排序和交付。ExpeL 规则的增删改由 Memory Operation Agent 单独提出。

| 分支 | 控制和干预 |
| --- | --- |
| `codex/expel-window-net` | `window-net`，预设交付策略 |
| `codex/expel-system-operation-agent` | `window-net`，Agent 根据轨迹提出召回、排序或交付操作，三路重放 |
| `codex/expel-trimem-prompts` | `answer-net`，三路重放，加两位操作 Agent 的提示词更新 |

在服务器新开 tmux 会话，从第三条分支运行 `bash scripts/run-expel-series.sh`。脚本逐轮运行和评分，
也可以传入 `window-net`、`trace-agent` 或 `trimem` 单独启动。它复用已有的 LongMemEval 数据、
题序、rubric 和 Python 环境。三个分支都须更新到带 MaaS 适配的提交。

若要在新目录中运行，可以先克隆启动脚本所在的分支，再把另外两个分支和结果放在同一个新目录中。
启动脚本会克隆当前要运行的其他分支。数据和 Python 环境默认取自原来的 `~/memory-harness`。

```bash
expel_dir="$HOME/expel-deepseek-experiment"
mkdir -p "$expel_dir" &&
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch \
  --branch codex/expel-trimem-prompts \
  https://github.com/China-PIG/memory-harness.git \
  "$expel_dir/memory-harness-expel-trimem-prompts" &&
tmux new-session -s expel-deepseek-new \
  -c "$expel_dir/memory-harness-expel-trimem-prompts" \
  -- env EXPEL_CHECKOUT_ROOT="$expel_dir" EXPEL_OUTPUT_BASE="$expel_dir/results" \
  bash scripts/run-expel-series.sh
```

默认使用 [DeepSeek 配置](offline-maintenance-expel-deepseek.json)，任务模型通过华为云 MaaS V2 调用
`deepseek-v4.1-flash-1017`。任务请求使用 `max_completion_tokens`，关闭深度思考。seed 42 仍用于实验登记，
任务请求使用服务公开支持的参数。如果控制台分配了其他 DeepSeek 服务 ID，可以复制该配置，
将 `task.model` 替换为控制台提供的模型 ID，再用 `EXPEL_CONFIG=/absolute/path/to/config.json` 指定。
启动时从 `MAAS_API_KEY` 或终端隐藏输入读取华为云密钥。

同一服务器账号下的 MaaS 聊天请求共享节流。默认请求间隔至少 1.1 秒，可用
`MAAS_CHAT_MIN_INTERVAL_SECONDS` 调高。HTTP 429 优先遵循 `Retry-After`，没有该响应头时按
秒级或分钟级限额退避，最多重试两次。连续三次限流会暂停。重新执行同一条命令时，程序从已有检查点
继续，限流的任务或评分会重新请求。

默认结果目录为 `~/memory-harness-output-v2/expel-deepseek/expel-seed42-<variant>`。逐题评分在同名
带 `-eval` 后缀的目录。用 `EXPEL_OUTPUT_BASE` 指定其他输出根目录。切换任务模型或代码版本时使用新目录。

## 双组周期系统干预

`memory_harness.reasoningbank_periodic --memory-system expel` 沿用
[ReasoningBank 双组协议](reasoningbank-system-periodic.md)。每个种子下，`native` 和
`harness` 按同一题序跑完 500 题，均先保存首次作答，再用同样的 ExpeL Writer 逐题学习。
在线答案裁判给原生学习提供二元反馈。失败可以触发配置指定的反思重试，准确率使用首次作答。
两组各有规则及轨迹库、版本与 BGE 缓存。Harness 每完成 10 题维护一次。

- **系统级干预**检查已召回的历史证据是否在交付时丢失。至少两题出现同类问题时，搜索
  `native`、`prefix-and-passages-v1` 和 `multi-passages-v1`。候选须保护原有证据锚点、
  提高整体证据覆盖，并改善至少一题的轨迹质量、证据扎实程度或答案质量。
- **ExpeL 规则库干预**按轨迹质量筛选候选，通过 `ADD`、`EDIT`、`DELETE` 或 `NOOP`
  处理规则。`EDIT` 和 `DELETE` 只允许作用于当题完整送入模型的规则。候选要保护已交付
  的事实片段，并改善触发该修改的题。若当前规则已被原生学习修改，拒绝覆盖。
- 两类候选分别对刚结束的窗口做配对重放，通过后再联合重放。质量判定和候选验收使用
  已观察的轨迹与历史证据，标准答案与在线成败标签留在独立裁判和原生学习记录中。
  已验收的版本从下一题生效。最后一窗的提交会保存供审计。

```bash
data=runs/local/official-bench/data/longmemeval_s_cleaned.json
upstream=runs/local/official-bench/upstream
order=runs/local/lme-periodic-qwen-glm-trajectory-v3-strict/study-plan.json
config=server-hgel.json
out=runs/local/lme-expel-system-periodic

python -m memory_harness.reasoningbank_periodic --memory-system expel \
  --data "$data" --upstream "$upstream" --order-plan "$order" \
  --config "$config" --out "$out" --maintenance-every 10 --seeds 42 43 --preflight

python -m memory_harness.reasoningbank_benchmark --root "$out" \
  --out "${out}-eval" --data "$data" --config "$config" --upstream "$upstream"
```

`--order-plan` 可省略，届时用数据文件顺序。`--prepare-only` 可离线验证题单和题序。
在正式运行前，将 `config` 指向可用的 Qwen、GLM 和 BGE 配置。两组都可通过配置切换到
MPNet/FAISS 示例检索。用独立的新输出目录登记该协议，同一配置可恢复已保存的窗口。

窗口的 `checkpoint.json` 保存分流、配对验收和提交情况。评估目录的
`longmemeval-summary.json` 按种子报告全程和首次维护后（第 11 题起）的配对准确率、
有效配对数、两组各自独有的正确题数，以及 `delta`（Harness 准确率减去 native 准确率）。
两组使用同一 LongMemEval rubric 和配置中的答案裁判。`predictions/` 导出两组首次答案。

## 记忆和原生学习

实现依据 [ExpeL 论文 §4](https://arxiv.org/html/2308.10144#S4)。这是连续学习和
LongMemEval 的适配版本，不是原文训练集/测试集协议的完整复现。

- 规则存放在 `MemoryVersion.state.U`，具有稳定 ID、内容、来源和 importance 计数。
  ADD 初始化为 2，EDIT/UPVOTE 加 1，DOWNVOTE 减 1，减到 0 删除。importance
  用于按票数稳定降序排列规则。原生提炼可对整个规则库投票、编辑。
- 完整可观察轨迹存入 `expel-trajectories/<hash>.json`，记忆快照只保存内容寻址引用。
  池包含成功和失败轨迹；原始参考答案、评审提示和隐藏推理不进入池。
- 每题先记录首次答案和得分，再执行原生学习。已完成且得分为 0 的任务默认允许
  一次反思重试。反思只在该题重试时交付，不写入持久规则。重试结果不替换首次得分。
- 同一问题、同一历史上下文的成功/失败轨迹进行成对对比；不同问题不能组成成败对。
  不足成功样本、只有失败或评审未知时，不伪造成功经验。
- 每积累 4 条成功尝试，原生模型提炼一批共性经验；尾部不足 4 条继续留在池中等待。
  成败对提炼不必等待成功批次。Replay 别名保留 question_id，因此可与原题形成对比。
- 只有外部裁判确认成功的尝试可作为检索示例。默认 `trajectory` 从记录直接取当时的
  题目和实际答复。候选按题检索，同一道来源题保留最短成功示例。示例内容限于问答两项，
  并在检索前按题目、来源会话族和会话内容指纹排除与当前题重叠的来源。原始轨迹和旧输入
  仍可供审计和规则提炼。旧记忆中缺少来源指纹的过程摘要可在 `procedural` 模式下复用。

先交付规则，再按题目相似度召回最多两个成功示例。默认沿用 BGE；可将成功示例检索换成
作者仓库使用的 MPNet 和 FAISS。本题的事实会话使用 BGE 单独检索 top-5。规则与示例共用
2000 字符过程记忆上限，总交付预算 12000 字符。轨迹示例完整放得下才交付，实际命中及
交付内容均保存在快照中。该配置复用作者的规则排序和成功轨迹检索机制，评估采用 LongMemEval
的持续学习协议。

模型分工：Qwen 执行首次任务、原生重试和 Harness 重放；experience_writer 模型负责
反思和原生规则提炼，在 `procedural` 模式下也负责示例抽象；decision 提议离线规则修改；
trajectory_judge 诊断轨迹。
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
配置中没有 `expel` 节点时，使用以下设置：

```json
"expel": {
  "native_retries": 1,
  "success_batch_size": 4,
  "demonstration_format": "trajectory",
  "demonstration_retriever": "bge"
}
```

也可使用完整模板 `assets/offline-maintenance-expel.json`。不接受未知 ExpeL 参数，
配置、源码、重试上限和批次大小均登记绑定，同目录不可换参数续跑。

若要复用作者的检索器，安装 `python -m pip install -e '.[longmemeval,expel-faiss]'`，
并在实验配置中将 `demonstration_retriever` 设为 `mpnet-faiss`。MPNet 在 CPU 本地运行，
首次使用需取得固定版本的模型权重，也可预先放入 Hugging Face 模型缓存。配置对同一实验
的各组统一生效。新源码或检索配置使用新的结果目录。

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

## HGEL：冻结批次、干预验证与经验反馈

新增 `--mode harness-guided-batch --memory-system expel`，不替换上述 periodic/single 协议。

```bash
.venv/bin/python -m memory_harness.longmemeval_offline \
  --config assets/offline-maintenance-expel.json \
  --mode harness-guided-batch --memory-system expel \
  --root runs/local/hgel-batch \
  --learning-size 30 --bootstrap-size 10 --batch-size 10 \
  --seeds 42 43 --quality-weight 1.0
```

`learning-size` 包含 Bootstrap，必须显式设置。示例为 10 个 Bootstrap 加 20 个学习任务。当前固定题序下 learning-size=100 没有独立 Future 题目，不能用于此冻结模式。
Future 仅使用与整个 learning split 历史不重叠的任务；原有 single 中的探索性重叠任务
不会进入 HGEL 的 Future 评估。三个实验组分别为 `native`、`without_feedback`、`full`。
每个任务种子先运行一次共享的 Bootstrap，然后分叉独立 MemoryVersion。

执行顺序：

1. Bootstrap 复用原生反思、重试、Writer；保存 `seed-*/bootstrap/M0.json`。
   若未产生任何规则或成功示例则明确失败，不能悄悄把空 Memory 当成 M0。
2. 每组每批深拷贝并冻结 MemoryVersion，完整收集所有首次任务结果，再开始诊断或学习。
3. v3 轨迹评分只做质量诊断。独立 OperationPolicy 判断记忆因果假设或 NOOP。
4. Harness 只支持 ADD/EDIT/DELETE；原生 ADD/EDIT/UPVOTE/DOWNVOTE 保留。
   DELETE 直接删除规则并记录旧内容、原因、来源轨迹及版本，不模拟 DOWNVOTE。
5. 候选从同一冻结版本独立验证。每个种子重新执行原版和修改版，分别进行答案和轨迹评分。
6. 确认原始实际模型输入复现、初始状态一致、完整保留原版已交付的 history 证据及
   must_preserve。每种子 ΔS、ΔQ 均非负且 Σ(ΔS+λΔQ)>0 才接受；λ 在 registration 固定。
7. 按固定任务顺序合并，通过版本冲突、重复 ADD 和额外规则语义兼容检查筛除冲突。
   合并结果对整批所有任务、所有 Replay 种子做非退化回归；失败则放弃整个组合。
8. 所有组学习原始经验；without_feedback 先提交有效补丁，full 额外学习保留补丁的
   配对干预经验。Rejected、合并冲突和组合回归失败的 Replay 均不进入有效反馈集。
9. Writer 更新完成后，下一批才使用新 Memory。尾部不足 batch_size 的任务只进行
   冻结采集和原生批次学习，不提前触发 Harness。
10. 冻结各组最终 Memory，在独立 Future Split 执行及评分，禁止学习和操作。

`--initial-memory /path/to/version.json` 接受序列化的完整 MemoryVersion，跳过 Bootstrap。
若其中引用成功示例，需同时提供 `--initial-memory-pool /path/to/expel-trajectories`，
或提前将对应内容寻址轨迹放入新 run 的 `expel-trajectories/`。

轨迹记录使用 `trajectory_v3.trajectory_input()` 的公开事件投影，加上 task_id、task_key、
trajectory_id、MemoryVersion 引用与逐条 `expel_items`：id、完整原内容、Insight/Demonstration、
检索 rank/score、实际 delivered、完整 complete、输入事件/message/字符区间。
检索与交付分别记录；没有 model_input 证据时不能授权 EDIT/DELETE。双重预算前检索到的
示例也被保留在 snapshot 的 `expel_retrieved` 中，即使最终没有交付。
History 与 ExpeL 项使用不同命名空间，操作权限只来自完整实际交付的 Insight。
答案得分留在 evaluator 的 run.json，不交给 Operation Agent。隐藏推理不进入投影。

`ExpeLWriter.learn_batch()` 将同任务原始与修改结果组织成配对经验，保留原生学习协议，
增加固定的 intervention-aware 对比提示。成功示例仍须 completed 且外部答案裁判 score=1；
仅提高过程质量的失败轨迹可以参与干预对比，不能生成成功示例。Replay 变体不会作为
新的独立任务加入 pending_successes 队列，避免人为放大成功批次计数。

主要代码：`expel_batch.py` 中的 HGELHarness/run_hgel，`expel_intervention.py` 中的
OperationPolicy、record/apply/parse，以及 `expel.py` 中的 ExpeLWriter.learn_batch。
原 `longitudinal.py` 的 v3 Replay 两个分支现在均保存质量诊断；旧模式仍使用原任务得分
验收标准，HGEL 采用新的任务与质量联合验收。`transplant()` 修复了合并不相关历史补丁
时还原先前有效修改的问题。

输出结构：

```text
registration.json
memory-versions/                 # 内容寻址的不可变完整版本
expel-trajectories/              # 原生经验与成功示例池
seed-42/bootstrap/              # 原生 Bootstrap 与 M0
seed-42/{arm}/batches/0001/
  frozen-memory.json
  original-trajectories/*/{run,trajectory}.json
  candidates/*/{diagnosis,proposal,candidate,validation}.json
  candidates/*/replay/{42,43}/
  merge/                        # 不同目标操作的语义兼容检查
  merged-memory/                # 整批配对回归与最终选取结果
  experience-feedback/experience.json
  experience.json.expel/        # 单次 Writer 成功调用缓存
  checkpoint.json
seed-42/final-memory.json
seed-42/{arm}/final-memory-audit/ # 只读规则冗余与冲突估计
future-evaluation/
report.json
```

registration 绑定任务/拆分、初始记忆、模型/参数、运行预算、Bootstrap/Batch 大小、种子、
评分版本、规则协议、验收权重和源码内容哈希。配置变化不能静默复用同目录。
单次执行、诊断、提案及 Writer 调用均落盘；恢复不会重复已有成功缓存调用。
report 分开报告答案准确率、任务成功率、轨迹各维度、规则/示例数量、实际提交的
Harness 操作数量、精确重复率、模型估计的语义冗余/冲突率、按角色及阶段的调用与 Token。
语义审计失败时为 unscored/null，不能理解为零冲突；模型估计不是真值。
服务未返回 Token 用量时保留 partial/null，不能伪造成本。

无需模型服务的完整模拟实验：

```bash
.venv/bin/python -m memory_harness.expel_batch_demo --root runs/local/hgel-batch-mock
# 相同命令可恢复，所有已成功缓存调用应被复用。
.venv/bin/python -m unittest tests.test_expel_batch tests.test_expel tests.test_periodic tests.test_trajectory_v3
.venv/bin/python -m unittest discover -s tests
```

模拟实验使用 10 个 Bootstrap、两个 10 任务批次、任务与 Replay 种子 42/43、三组、
两个独立未来任务；其质量和答案结果均来自合成 oracle，仅验证流程，不证明泛化效果。
真实 Qwen3.5-9B / GLM-5.3 / BGE-M3 实验需要配置可用服务并独立运行。
规则对个人事实、姓名和任务答案的语义排除仍依赖固定提示与后续审计；代码额外拒绝
含具体数字/日期的 HGEL 新规则，但不能声称已实现完美的语义脱敏。


## 当前推荐：HGEL 全任务流与 ReasoningBank 对照

`--mode harness-guided-stream --memory-system expel` 使用固定题序的全部 500 题，
不划分冻结 Future，不排除 shared-history 题目。每题先完成首次答案评分，之后才允许学习。
原 `harness-guided-batch` 冻结 Future 协议和原 periodic/single 均保留。

默认 10 题 Bootstrap 只做原生学习，其首次答案和得分由四组共享。
余下 490 题分成 49 批，每批 10 题：四组全部完成冻结采集，然后评分、干预、重放、批次学习。
在第 20、30…500 题后维护；到最后一批仍继续学习，没有切换到冻结测试阶段。
最后一批的更新会保存，但没有后续题目时不应宣称测到了它的下游收益。

| 组 | Harness 规则补丁 | Writer 学习来源 |
|---|---|---|
| native | 无 | 本批原始轨迹 |
| replay | 无 | 本批原始轨迹＋本组记忆重新执行的额外轨迹 |
| without_feedback | 验证并提交 | 本批原始轨迹 |
| harness | 验证并提交 | 本批原始轨迹＋有效干预配对经验 |

前三项中的 native/replay 与第四项 harness 沿用 ReasoningBank 的对照含义；
without_feedback 是保留的额外消融组，用于分析干预经验反馈的增量。
所有组均使用 ExpeL，批次内记忆冻结。这里没有把原 ReasoningBank 的逐题更新方式带入。

replay 组匹配 harness 组所有**已完成配对**的任务重放，包括拒绝候选和合并后的整批回归。
每个原/改配对匹配两次额外任务调用；只匹配 harness，不叠加 without_feedback 的重放。
额外任务使用 replay 组自身的冻结记忆，不导入 Harness 补丁、修改后的轨迹或验证标签。
这些额外轨迹在批次末尾通过原生 Writer 学习，保留原任务身份，不能充当新的独立任务
放大成功批次计数。未形成完整配对的中断/失败调用不保证被匹配。
匹配的是任务调用次数，GLM 判断/提炼和总 Token 成本并不相等，不能声称全部计算量已匹配。

运行命令（使用已配置好的服务和已安装的离线数据）：

```bash
cd /home/labuser/memory-harness
/home/labuser/.conda/envs/memory-harness-expel/bin/python \
  -u -m memory_harness.longmemeval_offline \
  --config server-hgel.json \
  --mode harness-guided-stream --memory-system expel \
  --root runs/local/hgel-stream-001 \
  --bootstrap-size 10 --batch-size 10 --seeds 42 43 \
  --scorer-profile trajectory-quality-v3 --threshold 0.75 --quality-weight 1.0
```

不要传 `--learning-size`；新模式明确运行整个任务流。原失败目录 hgel-expel-001 留作审计，
新协议必须使用新结果目录。已有离线数据和 BGE 分词器可以共用，但评分规则位于输出根目录下，
先对新根执行离线资源包安装器 `install.py --root runs/local/hgel-stream-001`。
默认 BGE 路径使用 `pip install -e '.[longmemeval]'`，MPNet/FAISS 另装上文的可选依赖。

`registration.json` 冻结协议、完整题单、模型、参数、种子、源码及验收条件。
`seed-*/stream/{ordinal}/{arm}/run.json` 永久保存每题首次执行；同目录 diagnosis/trajectory
保存诊断和交付证据。`seed-*/batches/*/checkpoint.json` 保存四组版本与反馈结果，
`harness/**/replay/*/pair.json` 保存用于匹配重做对照的完整配对回执，
`replay-control/schedule.json` 保存每次额外执行的来源。
单次 Writer 调用仍单独缓存，中断后用同一配置和根目录恢复。

`report.json` 的 summary 是排除共享 Bootstrap 的主要统计；all_tasks 包含全部 500 题。
after_first_maintenance 排除 Bootstrap 和第一个尚未受维护影响的主批次。
by_batch、by_history_scope 分别展示批次和历史重叠分组效果。
答案准确率全部来自原始首次执行；修复后的 Replay 不会替换原始错题得分。
`longmemeval-summary.json` 与 `predictions/{native,replay,without_feedback,harness}-{seed}.jsonl`
便于沿用原 ReasoningBank 结果分析。预测导出包含共享 Bootstrap，正常全量运行每份 500 行。

无模型服务的流程验证：

```bash
python -m memory_harness.expel_batch_demo --mode stream --root runs/local/hgel-stream-mock
python -m unittest tests.test_expel_stream tests.test_expel_batch tests.test_expel tests.test_periodic tests.test_trajectory_v3
```

模拟结果只证明调度、反馈和恢复逻辑可运行；真实 500 题运行结果才用于持续学习效果分析。


## ExpeL Writer 空输出或截断的处理

GLM-5.3 的 max_tokens 同时覆盖思考与最终回答。若调用账本显示
finish_reason=length、output_tokens 等于预算且最终 content 为空，应记为输出截断，
不能将思维链当作有效回答，也不能把空对象当成成功经验。

ExpeLWriter 的反思、示例抽象、原生规则提炼和 intervention-aware 提炼现在统一使用
已有 validated_completion 协议。output_retry 未配置时仍只调用一次；配置 attempts=2
时最多生成两次，第二次可提高输出预算。空内容、截断、无效 JSON 和 schema 错误
可以有限重试；HTTP、鉴权、网络错误不进入格式重试。规则只在完整输出通过协议
校验后应用，不重复执行 Memory Operation。每次返回和失败调用分别缓存并计入成本。
重试耗尽仍明确报错，绝不伪造成功 Demonstration。

使用现有生成器创建新配置（不覆盖旧配置）：

```bash
python scripts/configure-glm-output.py --config server-hgel.json --out server-hgel-output-v2.json
```

GLM 辅助角色初始预算为 16384、超时至少 600 秒；答案裁判使用 low，其他辅助角色
使用 high 思考强度。轨迹评分、答案裁判和 ExpeL Writer 最多尝试两次，第二次预算
上限 32768。Operation Agent 不增加自动操作重试。更大预算不保证模型一定输出有效结果。

已记录 writer_error 的目录不能通过直接重跑恢复；外层终态错误和内部失败回执会被缓存。
由于源码与模型配置发生变化，应保留旧目录审计，在新根 hgel-stream-002 启动。
数据和 BGE tokenizer 仍复用已有文件，只需用现有离线安装器对新根安装评分规则。
无需下载资源包或重新安装依赖。不要删除旧失败回执来静默改变同一次实验的策略。
