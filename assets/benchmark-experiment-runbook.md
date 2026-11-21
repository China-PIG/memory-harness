# 复现 LongMemEval 和 LoCoMo 的原生记忆系统对照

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

新版 ReasoningBank 验证使用原登记的 12 道题和原来的入选规则。新执行目录共用主目录的题单、数据和官方评分脚本。准备命令下载并校验 BAAI 官方 BGE-M3 分词器，登记两组共用的嵌入长度处理和候选实际源码。两臂使用完整历史，只有送入 BGE 的文本超过模型上限时才截取 8,192-token 前缀。首项改变记忆交付的操作由 B 在原生运行中执行。

```sh
.venv/bin/python -m memory_harness.benchmark_prefix_validation
.venv/bin/python -m memory_harness.benchmark_campaign --root runs/local/official-bench/replications/small-prefix-validation --system reasoningbank --workers 1
```

该目录下的 `bounded-reasoningbank.json` 绑定了共同的嵌入适配、两臂各自的执行版本和开发依据，`validation/reasoningbank/candidate-set.json` 记录送验候选。入选后，标准冻结及正式入口继续使用同一长度处理。LoCoMo 的整套对话历史按对话、种子和实验臂分别缓存，复用只发生在同一臂的同一历史内。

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
