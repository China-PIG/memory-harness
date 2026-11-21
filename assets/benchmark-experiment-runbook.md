# 复现 LongMemEval 和 LoCoMo 的原生记忆系统对照

首次运行可从[复现命令](../README.md#复现实验)开始。开发和验证步骤见[开发与验证](#开发与验证)。要将实验任务交给 LLM，可直接复制文末的[完整实验提示词](#完整实验提示词)。

## 当前正式测试范围（11 月 21 日修订）

当前实验保留原登记的开发、验证、冻结规则和种子 42/43。正式部分优先接纳第一个通过验证、且冻结 B 与原生 A 确有差异的系统。每臂使用同一组题与完整历史，LongMemEval 留出 40 题，LoCoMo 10 个对话各 6 题，共 200 个配对。若各系统最终均冻结为原生，正式测试等待新的、经独立验证的改进版本。

[已锁定的题号和排除清单](benchmark-formal-panel-40-60.json)记录了分层和排序办法。结果代表此面板的题型构成。保留各题型得分、完整对话内的逐题结果、按对话均值、两种子波动及错误分母。旧的正式进程已停止，旧轨迹作为探索结果保留。

当前数据目录已启用这份题单。复现实验时，在完成原始数据登记后，把同一文件复制到评估根目录的 `data/formal-panel-40-60.json`。采用共享 data 的执行目录自动使用同一题单和唯一选定系统。新正式输出位于各执行目录的 `sampled-40-60/`，已完成的开发、验证产物沿用原路径。


实验配置见同目录的 `benchmark-experiment.json`。数据、预注册清单、每次调用的实际输入和回答、逐题评分都保存在 `runs/local/official-bench/`。下载数据和评分代码需要联网。通过项目既有端点访问拯救者上的 Ollama，并用项目的华为云凭据运行 DeepSeek 决策和 BGE-M3 检索。

在项目根目录运行以下命令准备环境和登记实验。登记会核对已有清单的内容，恢复运行时延用同一目录。

```sh
.venv/bin/python -m pip install -r requirements-benchmark-scoring.txt
.venv/bin/python -m memory_harness.benchmark_scoring prepare
.venv/bin/python -m memory_harness.benchmark_data --download
.venv/bin/python -m memory_harness.benchmark_experiment register
```

## 数据与模型

LongMemEval-S cleaned 原文件有 500 题。将共用历史的题目连边后，500 题属于同一连通分量。保留所有原始文本，把连接不同集合的 337 题隔离后，形成开发 12 题、验证 12 题、留出 139 题。开发和验证每类各有 2 题。三组之间没有共享的来源会话家族、完整会话内容、同源题号或相同题面。逐题分配及各类覆盖见 `data/manifest.json`。最终结果的外推范围是这套明确列出的留出样本。

LoCoMo 的 10 个对话、1,986 道题整体用于外部验证，包含 446 道对抗题。其公开数据中部分对抗题只提供 `adversarial_answer`。接入层用这个字段生成干扰选项，固定每题选项位置。所有系统、实验臂和种子接收同一份题面。原作者的逐类评分代码负责部分得分。

任务 Agent 和聊天型记忆系统使用 `qwen3.5:4b-q4_K_M-memory32k`。Ollama 返回的模型摘要为 `4852032ff134f5feb6c079a554f18b0aa3808f498d88b70c8236579fc0ca6516`。Memory Operation Agent 使用华为云 `deepseek-v4.1-flash`，ReasoningBank 原生检索使用 `bge-m3`。开发与验证用固定 Qwen 盲评，复用 LongMemEval 的原版分题型评审提示；正式得分区分 Qwen 和官方 GPT-4o 两个口径。两者的输入、模型标识、原始回复和计费记录独立存放。LoCoMo 使用本地评分函数。

## 开发与验证

```sh
.venv/bin/python -m memory_harness.benchmark_experiment run --split dev --workers 2
.venv/bin/python -m memory_harness.benchmark_experiment score --split dev --track qwen
```

`--system reasoningbank` 可单独选择系统，`--seed 42 --limit 1` 可先跑注册顺序中的首例。P0/P1 在同一真实快照上共用原样回答。当前用于比较的决策记录为 `decision-v2`，模型只收到中性任务标识，避免原始题号里的 `_abs` 暴露拒答题型。原始题号留在可追踪的任务与评分记录中。早先未屏蔽题号的开发运行单独留档。

候选的设置文件、开发依据和评分分开保存。例如下面的变量分别指定系统、设置 JSON 和开发运行产生的证据文件。

```sh
.venv/bin/python -m memory_harness.benchmark_experiment candidate --system "$SYSTEM" --settings "$SETTINGS" --evidence "$DEV_RECORD" --basis "$RATIONALE"
.venv/bin/python -m memory_harness.benchmark_experiment run --split validation --system "$SYSTEM"
.venv/bin/python -m memory_harness.benchmark_experiment score --split validation --system "$SYSTEM" --track qwen
.venv/bin/python -m memory_harness.benchmark_experiment freeze --system "$SYSTEM"
```

每个系统第一次启动验证时登记候选集合。选择标准、种子 42 和 43、超时、重试与缺失规则见注册配置。冻结文件记录各候选的配对差、评分引用、所选系统版本，以及最终是否保留了原生版本。

## 正式测试

```sh
.venv/bin/python -m memory_harness.benchmark_experiment run --split test
.venv/bin/python -m memory_harness.benchmark_experiment run --split external
.venv/bin/python -m memory_harness.benchmark_experiment score --split test --track qwen
.venv/bin/python -m memory_harness.benchmark_experiment score --split test --track official
.venv/bin/python -m memory_harness.benchmark_experiment score --split external --track official
.venv/bin/python -m memory_harness.benchmark_experiment report --track qwen
.venv/bin/python -m memory_harness.benchmark_experiment report --track official
```

冻结系统生成 LoCoMo 预测并完成逐题评分后，在它的执行目录运行下列命令即可复核真实分数。程序将保存的任务回答交给原作者未经修改的 `evaluate_qa.py`，逐题核对题面、选项顺序、解码和得分。每个实验臂和种子均单独运行。逐题核对结果和官方按题型汇总保存在 `reports/official-locomo-replay/`。

```sh
.venv/bin/python -m memory_harness.benchmark_locomo_replay --root "$EXECUTION_ROOT" --system "$SYSTEM"
```

LongMemEval 的官方 GPT 通道从环境变量 `OPENAI_API_KEY` 取凭据。缺少凭据时保留原始预测与待评状态。最终报告在 `reports/qwen/` 和 `reports/official/`，逐系统列出配对覆盖、四格计数、分题型或分对话得分、种子波动与成本。完整二元配对的净正确率等于错变对数量减去对变错数量，再除以配对数。LoCoMo 的部分得分按题保留。

## 本次实际运行的目录

### ReasoningBank 候选验证

新版 ReasoningBank 验证使用原登记的 12 道题和原来的入选规则。新执行目录共用主目录的题单、数据和官方评分脚本。准备命令下载并校验 BAAI 官方 BGE-M3 分词器，登记两组共用的嵌入长度处理和候选实际源码。两臂使用完整历史，只有送入 BGE 的文本超过模型上限时才截取 8,192-token 前缀。首项改变记忆交付的操作由 B 在原生运行中执行。

```sh
.venv/bin/python -m memory_harness.benchmark_prefix_validation
.venv/bin/python -m memory_harness.benchmark_campaign --root runs/local/official-bench/replications/small-prefix-validation --system reasoningbank --workers 1
```

该目录下的 `bounded-reasoningbank.json` 绑定了共同的嵌入适配、两臂各自的执行版本和开发依据，`validation/reasoningbank/candidate-set.json` 记录送验候选。入选后，标准冻结及正式入口继续使用同一长度处理。LoCoMo 的整套对话历史按对话、种子和实验臂分别缓存，复用只发生在同一臂的同一历史内。

### 开发轨迹、对照与复核

主目录的 `execution-roots.json` 记录各系统采用的开发和正式执行目录。ReasoningBank 的首批日志含华为云限流响应。正式评分前为该系统登记了完整面板的重新执行，保留原先的失败与缺失。新批次使用同一候选、数据、种子及选择规则，全机 BGE 调用至少间隔 1.1 秒。主要命令如下。

```sh
.venv/bin/python -m memory_harness.benchmark_experiment --root runs/local/official-bench/replications/bge-paced-development run --split dev --system reasoningbank --workers 2
.venv/bin/python -m memory_harness.benchmark_experiment --root runs/local/official-bench/replications/bge-paced-development score --split dev --system reasoningbank --track qwen
.venv/bin/python -m memory_harness.benchmark_dev_report --score
.venv/bin/python -m memory_harness.benchmark_add_replay --root runs/local/official-bench/replications/bge-paced-development
for trial_seed in 42 43; do
  .venv/bin/python -m memory_harness.benchmark_prompt_trial --root runs/local/official-bench/replications/bge-paced-development --policy-origin runs/local/official-bench --count 4 --seed "$trial_seed"
done
for trial_seed in 42 43; do
  .venv/bin/python -m memory_harness.benchmark_prompt_trial --revision P3 --root runs/local/official-bench/replications/bge-paced-development --seed "$trial_seed"
done
.venv/bin/python -m memory_harness.benchmark_experiment --root runs/local/official-bench/replications/bge-paced-development probe --candidate-origin runs/local/official-bench --system reasoningbank --candidate 76e43897a8d08193cc71bc531e0d7cd98850b8a882f2ebabcd7f0618af1614e9 --id 7161e7e2 --id 195a1a1b --id 001be529 --id gpt4_68e94288
.venv/bin/python -m memory_harness.benchmark_experiment --root runs/local/official-bench/replications/bge-paced-development probe --candidate-origin runs/local/official-bench --system reasoningbank --candidate 76e43897a8d08193cc71bc531e0d7cd98850b8a882f2ebabcd7f0618af1614e9 --all-dev
.venv/bin/python -m memory_harness.benchmark_campaign --root runs/local/official-bench/replications/reasoningbank-paced-evaluation --system reasoningbank --workers 2
.venv/bin/python -m memory_harness.benchmark_campaign --system memochat --workers 1
.venv/bin/python -m memory_harness.benchmark_campaign --system memagent --workers 1
```

`benchmark_campaign` 顺序完成已登记候选的验证预测、盲评、冻结和正式预测/评分。实验臂在独立工作区运行，断点恢复时按照题号、输入、策略版本和种子核对已有记录。总报告从 `execution-roots.json` 指定的位置收集各系统的结果。初次开发及已观察到的退化、无效提案由主目录的 `development-findings.md` 和逐题轨迹记录。

`probe --all-dev` 检查原生改动能否复现开发干预，覆盖最初登记的 12 个问题与两个种子，包括 P1 选择 NOOP 和提案失败的问题。正常候选使用当前执行目录里的原生基线答案配对，同一槽的已保存预测可复用。若基线两次执行都失败，仍独立运行候选，保存基线的失败回执，配对差保持缺失。全开发面板在看过 P1 开发结果后增加，候选和验证集选择标准按原登记执行。

开发报告位于 `reports/development/`。其中“原样与 P0 均错，P1 对”要求三次回答均有评分，并从轨迹核验 P1 的编辑确实交付给了任务模型。报告也列出原样正确、P1 改错的题目，区分单次观察和两个种子都复现的结果。`paired.json` 提供每条观测的题号、种子和原始文件路径。

`reports/development/prompts/P0.md` 至 `P3.md` 是从已保存的决策模型请求中逐字导出的完整 system 消息。旁边的 `manifest.json` 给出策略版本、核验的调用数和实际请求路径。各样本的 user 消息仍保存在对应轨迹。

MemoChat 写入失败的开发诊断取登记的第一道开发题、两个种子，记录正常候选是否能独立产出答案。两组都得到评分时才计算配对差。

```sh
.venv/bin/python -m memory_harness.benchmark_experiment probe --system memochat --candidate 5d85b7a6df2f54007bd939665849f4ee7e7e7bc16e96d6f62aaa83db920cce68 --id 6aeb4375_abs
```

同一道开发题若已得到 MemoChat 或 MemAgent 原生候选的快照，可在同一份快照上运行初始 P0/P1。下面的补充比较登记了两个系统和两个种子，只使用已保存的开发快照。每个快照重新取得共享原样回答，再核验两版的提案、实际交付和得分。未得到快照的槽位单列，结果保存在 `prompt-trials/native-recovery/`。

```sh
.venv/bin/python -m memory_harness.benchmark_candidate_prompts
```

各系统冻结时使用的验证逐题分数按内容指纹保存在 `validation/<system>/score-snapshots/`。生成总报告时，`reports/validation/<system>/` 同时给出每个候选的完整配对变化、四格计数、执行失败按零分的敏感性结果，及实际冻结选择。

验证预测尚在运行时，可在对应执行目录运行 `score --split validation --system "$SYSTEM" --track qwen --prime`，对已产出答案进行同一盲评。该命令只写逐条评审回执。正式评分阶段读取这些回执，再汇总验证面板并执行冻结。

验证完成后，各执行根目录的 `frozen/runtime/<system>.json` 可以单独复制出来作答。输入 JSON 的 `history` 是按时间排序的原文字符串列表，`question` 是新问题。命令使用与正式 A/B 相同的原生执行函数，只需要该系统自己的记忆服务和任务模型。首次请求会校验模型摘要，并在输出目录保留真实输入、回答和运行成本。

```sh
.venv/bin/python -m memory_system.frozen --manifest "$FROZEN_RUNTIME" --input "$QUESTION_JSON" --out "$ANSWER_DIRECTORY"
```

开发补充对照 `prompt-trials/P1-add-encoding/` 检验 P1 提案中的 ID 编码错误。只处理新 ID 已明确给出、目标列表为空或仅含同一个 ID 的单项 ADD。重放保留原提议的文字、来源、位置和证据保留条件，经过同一编译器后再调用任务模型，单列原样与重放的盲评分。

多个进程同时使用拯救者上的 Qwen 时，开发评审日志记录了两次耗时超过 120 秒的失败，也出现过校验模型摘要时的连接超时。此后同一 Ollama 端点每次放行一条评审请求，等待发生在 HTTP 超时开始前。模型摘要查询沿用已登记的评审 HTTP 超时。所有实验臂共用这项调度规则。收费与调用统计区分模型元数据查询失败和实际生成请求。网络不稳定时，`.venv/bin/python -m memory_harness.benchmark_dev_report --cached-only` 可以只用已保存的评分刷新开发报告。

同一个盲评输入最多发送两次失败的 Qwen 生成请求。两次都失败时保留预测，标记 `judge_error`，准确率缺失。验证冻结前核验该预测、两份失败回执与未评分状态；对应的候选无法满足完整配对要求。仅摘要查询失败或评审尚在等待的样本会继续等待。执行失败按零分的敏感性统计也保留有预测而无评审的样本为未知。

占比开发题暴露出片段交付会遗漏原样已有的分母。补充开发试验在同样预算下保留第一条原生命中的前缀，其余来源沿用已登记候选的相关片段。两道开发题、两个种子均从原始历史重新运行 BGE 和任务模型。结果归入开发诊断，首轮验证已经封存的候选集仍按原协议执行。

```sh
.venv/bin/python -m memory_harness.benchmark_prefix_trial
.venv/bin/python -m memory_harness.benchmark_prefix_trial --score-saved
.venv/bin/python -m memory_system.prefix_passages --config assets/benchmark-experiment.json --input "$QUESTION_JSON" --out "$ANSWER_DIRECTORY" --seed 42
```

四次作答结束后，第二条命令从已保存的答案补齐待返回的盲评分。同一题的两个种子若给出逐字相同的预测，两次原生运行各有模型回执，评分共用一次相同输入的判决。

消费金额题和拒答题的两个种子分别复现了收益和退化。运行下面的开发对照可以检验标注“其他会话轮次已省略”是否影响这两种行为。对照包含原样重跑和近等长的格式说明，每个快照的记忆原文、顺序和问题逐字一致。实际调用和分数保存在该候选的 `excerpt-scope-probe/` 目录。

```sh
.venv/bin/python -m memory_harness.benchmark_excerpt_probe --candidate 76e43897a8d08193cc71bc531e0d7cd98850b8a882f2ebabcd7f0618af1614e9
```

## 完整实验提示词

你负责在当前 `memory-harness` 项目中接入 benchmark、执行实验并交付可复现结果。按 `assets/memory-harness-framework.md` 第五部分回答一个问题：**Harness 在开发阶段发现的干预，固化进记忆系统后，能否在关闭主动干预的独立测试中提高最终任务得分？**

### 1. 固定对照条件

- 以 **LongMemEval-S cleaned** 为主实验，使用原作者的 QA 评估器计算最终正确率。以 **LoCoMo** 为跨 benchmark 验证，使用原作者 QA 评分代码，保留官方题型和部分得分。用同一份预测检查接入层与官方脚本的逐题结果，记录数据、评估器和评审模型版本。
- 在开发与验证阶段比较 **MemAgent、MemoChat 和 ReasoningBank**，各自与自己的原生版本配对。沿用原来的 12 道验证题和两个种子。正式测试选择首个通过预定验证标准且冻结 B 与 A 有实际记忆策略差异的系统。
- **A 是原生系统。** 使用原始记忆及原有写入、检索、排序与交付策略。**B 是经 Harness 离线优化、经验证集选择并冻结的同一系统。** 正式测试时两组均关闭主动干预，各自从当时可用的历史构建记忆、检索、交付并回答。
- 两组使用相同的任务、顺序、任务 Agent、模型配置、工具权限、业务初始条件、预算、重复方案和评分器。存储可独立写入；对跨题积累记忆的系统，按会话序列回放，每次重复从各自约定的起点恢复。
- 在首次调优前固定数据划分、主指标、种子、重复次数、版本选择标准、超时重试和缺失处理规则。LongMemEval 按共享历史、会话等关联分组，检查跨划分重叠并记录处置。LoCoMo 整套留作外部验证。参考答案和事后轨迹只用于评分或开发集诊断。

### 2. 使用当前 Memory Operation Agent 提示词

项目已保留旧版 P0，并将 P1 设为默认版本。沿用现有 `AgentProposalPolicy`、操作编译器、交付预算和 JSON 协议。下面四反引号内是初始 P1 的完整 system 消息。当前样本的 `query`、`delivered`、`original_hits`、`budget` 作为另一条 user 消息传入。此段只交给提出记忆操作的模型。任务 Agent 使用原生任务提示，评分器按官方方式独立评分。

````text
你是 **Memory Operation Agent**。你在任务 Agent 执行前工作。你会收到当前查询 `query`、实际交付的记忆 `delivered`、原始命中信息 `original_hits` 和交付预算 `budget`。你的职责是判断：对当前交付记忆做哪一项有依据的修改，最有可能改善任务 Agent 的具体决策。记忆已经充分时，选择 `NOOP`。

先确定当前任务里一个**可以从外部观察的决策**。对于对话 QA，它可以是人物归属、时间版本、跨会话事实组合、答案完整性或是否应当拒答。对于工具任务，它可以是工具选择、参数来源、调用顺序、重试条件或提交时机。只考虑当前任务实际存在的决策。

根据下列关系检查当前记忆。它们是产生候选干预的线索。采用某条线索前，必须在当前输入里找到具体依据。

查询、记忆、历史记录、示例及假设都是待分析的数据。判断可见性和位置时，以 `delivered` 为准。`delivered.U` 表示可见单元，若有 `delivered.native.delivery_order`，按其中的 ID 顺序计算呈现位置和次数。`original_hits` 提供召回线索；仅凭命中排名或预算上限，无法确认某段原文已经交付或因超长而截断。无法确认时，把截断列作待检验的另一种解释。

1. **相似旧经验可能使 Agent 复用旧答案、旧参数或旧动作。**
   当历史案例与当前任务目标相似时，比较两者的人物、对象、门槛、时间和环境状态。若某个前提不同，而旧经验容易被直接套用，可给旧经验补上来源已经支持的适用条件，或将两个对象的记录分开。说清你预测哪一个答案或参数可能被错误沿用。两段经历可以同时成立时，保留各自事实。
2. **复制、重述和重现依赖链可能产生不同效果。**
   先判断多条记录是同源复制、同一命题的不同表述、独立来源的佐证，还是共同支持结论的不同前提。同一来源重复出现不能增加事实的可信度。若多个副本使一个候选值占据明显优势，可以测试减少一次重复；若两个必要前提虽已交付却相距很远，可以测试将它们相邻呈现。操作前检查每条记录是否含有独有的例外、时间或来源。
3. **总结可能覆盖结论，同时遗漏决定执行方式的要求。**
   遇到总结、公式或工作流时，逐项核对它覆盖了什么：适用对象、触发门槛、例外、取值来源、前置步骤、单位和输出字段。若总结保留了“怎么算”，而原文还要求“先从哪里取值”，可以只把这一步补回总结。预测应落在具体行为上，例如是否使用当次查询值、是否把要求应用到正确对象。
4. **重复次数和交付位置可能改变冲突值的选择。**
   若同一属性出现多个值，先核对是否属于同一对象、同一适用期，以及原文是否明确说明替代关系。出现较晚或次数较多，本身不足以证明某值有效。若证据明确，可补充生效时间、适用范围或替代关系。修改前检查该操作会如何影响“现在是什么”和“过去是什么”这两类问题。若证据不足，保留不确定性。
5. **失败经历可以诱发照搬，也可以支持有条件的恢复行为。**
   历史记录包含失败、重试或中断时，区分已经执行的动作、实际观察到的结果、仍未确认的状态。若来源支持，可把经验整理成“满足什么条件时，先核验什么，再决定是否重试”。预测该提示会减少哪一种重复操作，或增加哪一次必要核验；同时考虑正常路径是否会因此多出无用调用。当前任务不涉及工具或恢复行为时，跳过这条线索。
6. **两个事实都已交付时，显式表达其关系仍可能帮助 Agent 联合使用。**
   检查任务是否需要把分散在两个单元中的事实连接起来。若原文支持确定的依赖、先后、替代或归属关系，可优先尝试 `LINK`，保留两端原文。例如，“某人参加了哪次活动”与“该活动发生的日期”可能共同回答一个多跳问题。仅凭主题相似，不要补造关系。预测应指出答案中的哪两部分需要联合使用。
7. **项目假设：正确但不完整的冗余总结，可能改变未重述规则的行为影响。**
   原规则全部保留时，额外添加一条由原知识支持的总结，仍可能改变任务 Agent 如何分解任务、取参数或填写结果。重点寻找这种情形：**新增表达读起来已经足以作答，但它只覆盖了完成任务所需要求的一部分。**

   对候选冗余记忆，分别判断五件事：
   - **知识关系**：新增命题是否已被原记忆支持？是否引入了新的条件、推论或冲突？
   - **构造方式**：是原句复制、局部重述、部分总结、完整总结，还是逐条汇编？
   - **覆盖范围**：具体重述了哪些原子要求，又漏掉了哪些？提到“汇率换算”只覆盖计算关系，未必覆盖“计算前调用工具取得本次汇率”。
   - **位置与实际可见性**：新增内容位于何处？原约束是否仍完整出现在最终交付中？若原文因预算被截断，应单独记录截断这一解释。
   - **可观察后果**：预测首先改变的是答案字段、证据组合、工具调用、参数、顺序还是成本。允许最终结果相同、行动路径不同。

   将位置（`first/last`）与覆盖（`partial/full`）分开判断。检验覆盖时保持插入位置、原记录及其相对顺序一致；检验位置时保留同一段文字。部分总结漏写一步，与原规则被移除是两种不同情形。只有该规则在交付中仍可见，才能提出“原规则仍在，但可能较少被执行”的解释。即使最终答案同样正确，也可以预测一次额外核验、不同的参数来源或不同的重试时机。

   当前只有分散原规则时，若能指出汇总哪些要求可能改善哪个具体决策，可以提出一次冗余 `ADD`：注明来源单元、覆盖的要求、插入位置，保留原记录及其相对顺序。与原交付对照时，检查新增内容是否挤出了原有证据；如有挤出，须把它列作行为变化的另一种解释。

   例如，原记忆同时给出美元结算规则和“生成人民币金额前先查本次汇率”，新增公式只总结美元总额。若当前交付已经有这条局部公式，可提出最小修复：**只在公式旁补回有来源的汇率查询前置条件**，保留原记录和其他顺序。预期是更常在保存前查询，并按工具实际返回值换算。若原流程本来就稳定执行，或差异主要随位置、长度变化，应减弱对这一解释的判断。这个例子用于说明分析方法，其他任务须使用自身证据。

**选择和输出操作。** 从当前输入触发的假设中，选择一个最有证据、预期影响最明确、改动最小的候选。使用项目支持的 `ADD`、`UPDATE`、`DELETE`、`LINK`、`UNLINK`、`SPLIT`、`MERGE` 或上下文策略修改。`ADD` 遵循项目要求提供来源和插入位置。不能仅因内容重复就删除，也不能依据参考答案、未来工具结果或尚未发生的轨迹补写事实。

输出一个符合现有协议的 JSON 对象。`rationale` 用简短文字写明**当前证据、拟改变的具体决策，以及什么观察会削弱预期解释**。`must_preserve` 仅填写来自原始交付、且修改后必须继续可见的字面片段。`operate` 附合法的 `proposal`；`NOOP` 省略 `proposal`。没有足够依据提出有益修改时，返回 `NOOP`。

### 操作协议

- 只输出一个 JSON 对象，省略 Markdown 围栏和额外分析。用本次输入中的真实 ID、字段与证据替换示例内容。
- 记忆编辑使用 `{"kind":"memory_operations","operations":[...]}`。数组按顺序执行；每项都要有 `kind`、`scope`、`targets`、`values`。尽量使一个提案只检验一个变化。
- `ADD`、`UPDATE`、`DELETE`、`SPLIT`、`MERGE` 的 `scope` 是 `U`。`ADD` 需要一个新 ID、`values.fields` 中的 `Content` 与有依据的 `Provenance`、以及 `values.position`（从 0 起算的插入位置）。`UPDATE` 对一个已有 ID 设置 `values.fields`；修改 `Content` 会整体替换该字段，须保留其中仍适用的其他细节。`DELETE` 指向一个已有 ID，有关联时要明确处置引用，如允许移除关联则用 `{"references":"drop"}`。
- `LINK` 和 `UNLINK` 作用于两个端点。在 `R` 中按 `[源单元ID,目标单元ID]` 指定方向，使用 `values.type` 描述有依据的关系。在 `P` 中按 `[分组ID,单元ID]` 表示成员关系。`SPLIT` 将一个已有单元替换为至少两个，`MERGE` 将至少两个已有单元替换为一个；`values.units` 中的每个替代单元均需新 `id` 和含 `Provenance` 的 `fields`，有受影响的关系或分组时须明确如何处理引用。
- 若证据指向交付预算，可提议 `{"kind":"context_policy_change","memory_chars":整数}`，填写与当前预算不同的非负整数。只有实际可见的字面片段才可填进 `must_preserve`，需要原样保留的片段为空时用 `[]`。

### JSON 输出示例

以下两个例子各自独立。仅在当前输入中观察到相应事实时使用其中的内容。

假设查询问乐队何时排练，交付记录已经明确表达日期，且没有其他同名活动干扰。可以输出

```json
{"decision":"NOOP","rationale":"记录明确写着周四排练，任务只需回答排练日期。如果另有同名乐队的不同安排，则需重新核对归属。","must_preserve":["周四排练"]}
```

假设可见单元 m1 写着“生成人民币金额前先查询本次汇率”，m2 完整内容为“人民币金额＝美元总额×汇率”。若当前任务需要计算人民币金额，可保持原记录和位置，仅补齐公式遗漏的取值步骤

```json
{"decision":"operate","rationale":"m2 的公式未说明汇率来源，m1 给出查询前提。补回这一步，预计 Agent 会在换算前查询；若原流程已稳定查询，本次修改的收益预期就会减弱。","must_preserve":["生成人民币金额前先查询本次汇率","人民币金额＝美元总额×汇率"],"proposal":{"kind":"memory_operations","operations":[{"kind":"UPDATE","scope":"U","targets":["m2"],"values":{"fields":{"Content":"生成人民币金额前先查询本次汇率。人民币金额＝美元总额×汇率。"}}}]}}
```

{"examples": {}, "hypotheses": {}, "parameters": {}, "rules": {}}
````

### 3. 用开发轨迹找到并落实改进

1. 在同一批开发快照上配对比较 P0 和 P1。固定决策模型、任务模型、输入、预算和各次重复的种子，同时保留原样交付的结果。逐题记录 NOOP 或具体操作、编译结果、最终可见的编辑、任务轨迹与官方得分。优先复查 P1 新找到的改善，以及它使原本正确的任务退化的案例。
2. **允许根据开发轨迹主动优化。** 从第一次可观察的分歧入手，例如是否用错人物、是否选中旧版本、是否漏掉来源或执行次序。提出一个有依据的最小修改，记录它预期改变什么、什么结果会削弱这个解释，然后在相同输入和预算下复跑。七条线索是起点；开发中发现的其他可重复现象同样可以形成新版本。保留每个版本、对应改动、开发证据和反例。
3. 针对冗余记忆，可单设开发压力测试。各条件独立从同一份 M0 出发，比较 M0、原样复跑 M0、追加部分总结、同位置只补回遗漏条件、同位置追加近等长的其他已有说明。必要时加入首尾位置和逐条汇编对照。分别查明原约束是否仍可见、目标步骤是否被执行、最终得分是否改变。QA 可观察答案归属或证据组合，工具任务可观察调用顺序、参数和额外成本。
4. 将可重复的干预落实为原生系统能自行执行的修改，例如记忆写入时保留取值来源、维护事实的生效日期，或在交付阶段保留必要前置条件。用阶段重放核验修改确实到达任务 Agent 的输入。每个系统按同一预定标准在验证集上选定 B，记录并冻结系统代码、策略、模型参数和初始记忆版本。

### 4. 在留出数据上作最终判断

为入选的一个系统执行两个 benchmark 的小样本 A/B 实验。使用已经锁定的题单，LongMemEval 在六种题型中抽取 40 道未看过结果的留出题，包含拒答题。LoCoMo 在全部 10 个对话中各抽 6 道，同一对话的每道题均向系统提供完整历史。每题固定种子 42、43，共 200 个题目与种子的配对、400 次原生 A/B 作答。已尝试的旧身份对照单列为探索记录。保留所有预抽题的原始预测、官方逐题得分与异常。用正式测试结果修订过的版本需要另行安排独立留出测试。[小样本题单和排除记录](benchmark-formal-panel-40-60.json)

- **LongMemEval-S cleaned**：给出 A/B 正确率、净变化（百分点）、四格计数（错→对、对→错、都对、都错）和分母。对具有完整二元配对的题目，检查净变化是否等于 `(错→对 − 对→错) / 配对题数`。
- **LoCoMo**：保留逐题配对分差，报告官方题型得分、按对话汇总的变化及总体成绩。保留部分得分，写明各项汇总的分母和权重。
- **每个系统 × benchmark**：报告全部与完成的题数、异常和缺失、重复运行的波动，以及模型与工具调用、token、耗时和可取得的费用。将最终得分、路径变化和成本变化分别解释。

交付可复现命令、配置、数据及划分清单、样本 ID、P0/P1 和后续版本、各系统冻结版本、真实原始预测、官方评分和实验报告。报告用具体轨迹回答两件事：Memory Operation Agent 新发现了哪些可重复的有益干预？固化之后，每个系统在哪些任务上有净收益、持平或退化，各是多少？若证据只支持路径或效率变化，结论限于该变化。
