# LongMemEval ReasoningBank 双组周期实验

每个种子下，两组分别按同一题序完成 LongMemEval-S 的 500 题。两组使用相同的 Qwen、GLM、BGE、任务提示词、top-5 会话与 top-2 经验检索，以及同一上下文预算。两组逐题保存首次作答，再由同一套经验写入器积累经验。每组、每个种子的经验库、版本记录和向量缓存独立保存。

Harness 组每 10 题维护一次。在本窗口内，轨迹评分发现可审查的低质量回答，原文位置追踪识别已召回但未送达的证据。至少两题出现同类交付问题时，现有 Stage Replay 搜索 `native`、`prefix-and-passages-v1` 和 `multi-passages-v1` 的可切换策略。Memory Operation 则可对经验执行 ADD、UPDATE、DELETE 或选择 NOOP。

每个候选用刚完成的窗口重放。配对两侧基于同一题的历史状态、模板、种子和预算。系统策略需要提高可追溯证据的覆盖，并在至少一题提高 groundedness、答案质量或轨迹质量。经验编辑必须在触发它的题上体现收益。候选须保护已交付证据，任何可比较的轨迹指标都不能下降。两类改动分别通过后还会联合重放。有可验证收益的版本从下一题生效，后 10 题的首次作答自然衡量收益。整个实验无需额外留出验证集。

证据定位器读取当时已召回的会话，取原文中的可核对片段。其覆盖分描述可见片段，评审分描述可观察的回答质量。标准答案、题型标注和答案会话标记由独立 benchmark 评估入口处理。评估输出包括全程和第一个维护窗口之后的配对正确率，注明实际有双侧评分的题数。默认使用现有配置的答题评审和官方 rubric。

## 启动和评估

服务器上复用上一轮实验的 Qwen/GLM 配置、数据文件、原版 rubric 和 BGE tokenizer。本入口需要 Python 3.11+，可安装 `python -m pip install -e '.[longmemeval]'`。如果已有上一轮的 `study-plan.json`，用 `--order-plan` 复用原题序。省略该参数时按数据文件中的顺序作答。

```bash
data=runs/local/official-bench/data/longmemeval_s_cleaned.json
old=runs/local/lme-periodic-qwen-glm-trajectory-v3-strict
out=runs/local/lme-reasoningbank-system-periodic
config=server-qwen-glm-v3-ready.json

.venv-run/bin/python -m memory_harness.reasoningbank_periodic \
  --data "$data" --order-plan "$old/study-plan.json" \
  --out "$out" --config "$config" --maintenance-every 10 --seeds 42 43 --preflight

.venv-run/bin/python -m memory_harness.reasoningbank_benchmark \
  --root "$out" --out "${out}-eval" --data "$data" --config "$config" \
  --upstream "$old/upstream"
```

`--prepare-only` 读取并检查 500 道题和题序，可在模型未启动时使用。如果服务器没有已校验的 BGE tokenizer，可用已有的离线资源安装器，也可在可联网环境运行 `python -c 'from memory_harness.benchmark_prefix_validation import prepare_tokenizer; prepare_tokenizer()'` 取得固定版本。评估端的 `--download` 可下载并校验原版 rubric。

保持相同参数和输出目录可从保存的轨迹、经验和窗口继续。替换模型、评分参数、策略实现或题序时使用新目录。每个 Harness 窗口的 `checkpoint.json` 包含诊断分流、候选和验收结果。根目录的 `report.json` 汇总首次作答、维护次数和版本。评估目录的 `longmemeval-summary.json` 汇总准确率。

华为云 BGE 请求遇到 HTTP 429 时会遵循共享冷却时间，最多重试两次。连续三次限流会暂停实验。服务恢复后用相同命令和输出目录继续，首次作答从暂停的题位恢复，已保存的作答和窗口会被复用。

## 验收规则与系统阶段对照

默认 `--replay-gate strict --system-stages delivery`。使用 `--replay-gate window-net` 时，配对仍须可比较且保住已有证据。单题可在每项评分上下降一档，窗口内各项评分净变化须非负，且至少一题有收益。系统候选仍须增加证据覆盖，经验编辑仍须改善触发题。

`--system-stages` 可以加入排序和召回。排序按问题词项匹配重排已召回的事实会话，程序性经验沿用原生顺序。启用召回搜索时，两组保存由同一 BGE 计算得到的前 10 条候选。初始只召回前 5 条，Harness 可以根据第 6–10 条中的可追溯证据提议扩大召回。重放复用当时的候选池和上下文预算。每次只提交一个系统策略改动，自下一题生效，记录在 `system.accepted_rank`、`system.accepted_recall` 或 `system.accepted_delivery`。

用以下四种组合分别运行，并为每组使用独立输出目录。各运行共享题序、模型配置、种子与上下文预算。对比同一批题的首次作答和完整评分覆盖率，以区分验收规则和干预阶段各自的影响。

| 验收规则 | 系统阶段 |
| --- | --- |
| `strict` | `delivery` |
| `window-net` | `delivery` |
| `strict` | `delivery rank recall` |
| `window-net` | `delivery rank recall` |

也可用 `--system-stages delivery recall` 单独测加入召回的增益。

## 单独回滚

暂停实验后，在下一窗口首题尚未执行时，可以让 Harness 组只恢复历史交付策略或经验库。下例让种子 42 的下一窗口使用第 1 个已完成窗口的策略版本。将 `policy` 改为 `bank` 会恢复目标经验库快照，之后写入的经验会退出活动版本，但历史快照仍可读取。

```bash
.venv-run/bin/python -m memory_harness.reasoningbank_periodic \
  --out "$out" --rollback policy --rollback-seed 42 --rollback-window 1
```
