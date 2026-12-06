# LongMemEval ReasoningBank 双组周期实验

每个种子下，两组分别按同一题序完成 LongMemEval-S 的 500 题。两组使用相同的 Qwen、GLM、BGE、任务提示词、初始 top-5 会话与 top-2 经验检索，以及同一上下文预算。两组逐题保存首次作答，再由同一套经验写入器积累经验。每组、每个种子的经验库、版本记录和向量缓存独立保存。

Harness 组每 10 题维护一次。轨迹评分找出低质量作答，Memory Operation Agent 可以提议 ADD、UPDATE 或 DELETE 程序性经验。System Operation Agent 独立读取 Memory System Trace，观察候选顺序、阶段记录、原文偏移、交付截断和证据流转。两路可以针对同一任务提议操作。系统提案必须引用窗口内观察到的证据缺口并给出缺陷假设。每个窗口最多生成三条系统提案，记忆提案数由 `--memory-attempts` 控制。

系统提案会编译成可持久化的参数化策略。召回可设置 BGE 候选池内保留的会话数（5–10），排序可设置词项匹配相对于 BGE 顺序的权重，交付可设置首轮分给各会话的配额及首条会话开头的优先级。同一上下文预算适用于所有操作。策略参数仅接受声明范围内的整数。

Controlled Replay 在同一批已完成题目、同一组种子和各题当时的记忆状态上比较 Memory-only、System-only 和两者组合。各候选共享基线作答、评分和已记录的事实召回池。默认 `answer-net` 只要求完整可比的配对上，窗口答案质量净增量为正。逐题证据覆盖、grounding 和整体轨迹质量仍随重放一起记录，用于诊断及答案质量增量相同时的排序。若所有候选均被拒绝，记录 NOOP。

## 提示词更新

参考 TriMem §3.4、附录 E.7 和其公开的 [提示词优化流程](https://github.com/tmlr-group/TriMem/blob/d3713193a0958f7b35f0a6a13df6e8be26e9f09e/polish_prompts.md)。每个窗口先用当前提示词生成候选并重放。反思模型读取两个提示词、当前指导和完成题目的评分、证据缺口与重放反馈，找出跨题的共同失败。如果证据已送达却使用不当，归因给 Memory Operation Agent。如果证据在系统阶段丢失，归因给 System Operation Agent。每轮最多给一位 Agent 增加或精炼一条可迁移规则，固定提示词保留原有输出协议。

新指导重新生成相应操作，并与原指导使用同一批题、同一基线和同一重放种子评估。新指导的最佳候选必须超过原指导的最佳候选，比较指标为窗口答案质量净增量。通过后，从下一窗口维护起使用该指导，并在下一题应用胜出候选。否则沿用原指导和原来胜出的操作。LongMemEval 标准答案由最终评分入口单独使用。

`checkpoint.json` 的 `maintenance.prompt_evolution` 记录提示词改动、前后得分与生效指导。续跑从最近的已完成窗口恢复指导。`maintenance/prompt-revision.json` 和 `maintenance/prompt-replay.json` 保存提案与重放细节。`--no-prompt-evolution` 可关闭运行中的指导更新。反思模型默认复用 `decision` 配置，也可提供独立的 `prompt_evolution` 模型配置。

证据定位器读取当时已召回的会话，取原文中的可核对片段。其覆盖分描述可见片段，评审分描述可观察的回答质量。标准答案、题型标注和答案会话标记由独立 benchmark 评估入口处理。评估输出包括全程和第一个维护窗口之后的配对正确率，注明实际有双侧评分的题数。默认使用现有配置的答题评审和官方 rubric。

## 启动和评估

服务器上复用上一轮实验的 Qwen/GLM 配置、数据文件、原版 rubric 和 BGE tokenizer。本入口需要 Python 3.11+，可安装 `python -m pip install -e '.[longmemeval]'`。如果已有上一轮的 `study-plan.json`，用 `--order-plan` 复用原题序。省略该参数时按数据文件中的顺序作答。

```bash
data=runs/local/official-bench/data/longmemeval_s_cleaned.json
old=runs/local/lme-periodic-qwen-glm-trajectory-v3-strict
out=runs/local/lme-reasoningbank-trimem-prompts
config=server-qwen-glm-v3-ready.json

.venv-run/bin/python -m memory_harness.reasoningbank_periodic \
  --data "$data" --order-plan "$old/study-plan.json" \
  --out "$out" --config "$config" --maintenance-every 10 --seeds 42 43 \
  --system-operation trace-agent --system-stages delivery rank recall \
  --replay-gate answer-net --prompt-evolution --preflight

.venv-run/bin/python -m memory_harness.reasoningbank_benchmark \
  --root "$out" --out "${out}-eval" --data "$data" --config "$config" \
  --upstream "$old/upstream"
```

`--prepare-only` 读取并检查 500 道题和题序，可在模型未启动时使用。如果服务器没有已校验的 BGE tokenizer，可用已有的离线资源安装器，也可在可联网环境运行 `python -c 'from memory_harness.benchmark_prefix_validation import prepare_tokenizer; prepare_tokenizer()'` 取得固定版本。评估端的 `--download` 可下载并校验原版 rubric。

System Operation Agent 默认复用配置中的 `decision` 模型，也可提供独立的 `system_operation` 模型配置。`--system-operation preset` 使用原有策略搜索流程，默认只启用交付。Trace Agent 模式默认启用召回、排序和交付。

保持相同参数和输出目录可从保存的轨迹、经验和窗口继续。替换模型、评分参数、策略实现或题序时使用新目录。每个 Harness 窗口的 `checkpoint.json` 包含诊断分流、候选和验收结果。根目录的 `report.json` 汇总首次作答、维护次数和版本。评估目录的 `longmemeval-summary.json` 汇总准确率。

华为云 BGE 请求遇到 HTTP 429 时会遵循共享冷却时间，最多重试两次。连续三次限流会暂停实验。服务恢复后用相同命令和输出目录继续，首次作答从暂停的题位恢复，已保存的作答和窗口会被复用。

## 验收规则与系统阶段对照

Trace Agent 模式默认采用 `answer-net`。原 `strict` 和 `window-net` 验收可显式选择用于对照，仍施加各自的证据保护和退化限制。预设搜索模式默认用 `strict`，提示词更新由 Trace Agent 模式提供。

`--system-stages delivery` 可用于把对照限制在交付阶段。`--system-stages delivery rank recall` 允许三种系统操作。启用召回时，保存固定的 BGE 前 10 条候选池，初始策略仍只召回前 5 条。证据诊断覆盖已记录的候选池。

每个 Harness 窗口的 `maintenance/system-proposals*.json` 保存各版指导对应的系统提案、证据引用和模型调用记录。窗口 `checkpoint.json` 中的 `controlled_replay.trials` 记录各候选的逐题结果，`controlled_replay.selected` 记录胜出策略及其版本引用。`report.json` 的 `maintenance.selected_operations` 汇总各类干预和 NOOP 的选择次数。

## 单独回滚

暂停实验后，在下一窗口首题尚未执行时，可以让 Harness 组只恢复历史交付策略或经验库。下例让种子 42 的下一窗口使用第 1 个已完成窗口的策略版本。将 `policy` 改为 `bank` 会恢复目标经验库快照，之后写入的经验会退出活动版本，但历史快照仍可读取。

```bash
.venv-run/bin/python -m memory_harness.reasoningbank_periodic \
  --out "$out" --rollback policy --rollback-seed 42 --rollback-window 1
```
