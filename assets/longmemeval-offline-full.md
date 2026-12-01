# 服务器全量 LongMemEval：每 n 题离线维护一次

入口 `run-longmemeval-full.sh` 默认运行 **periodic** 持续学习协议。
它不再默认执行“开头学习 n 题、维护一次、随后冻结”的旧流程。
仅下载并运行 LongMemEval-S cleaned 固定版本全部 500 题，不运行 LoCoMo。

## 周期执行顺序

默认 `--maintenance-every 12`，任务种子 42、43，各自从空共享经验库独立开始。
每轮是一个问题任务，不是该问题中的一段历史会话。

1. 处理第 1–12 题：作答、评分，然后从刚完成的轨迹写入经验。
   首批使用同一个已实现的前缀，原生、重放、Harness 三组共享其真实结果和初始经验。
2. 第 12 题处理结束，Harness 对这一批自己的轨迹评分、提出操作、配对重放，通过后写回。
   重放对照执行匹配的额外任务次数，并使用共用的经验写入器学习；原生组没有离线维护。
3. 处理第 13–24 题：三组各自正常作答、评分、积累自己的经验。
   Harness 组使用上一轮修正后的记忆，也继续正常写入新经验。
4. 第 24 题结束再次维护，然后依次在第 36、48、60…题结束后维护，直到整个任务流结束。

默认 500 题、间隔 12：在第 12、24…492 题后共维护 41 次，最后 493–500 题继续正常学习，
不足 12 题的尾批不触发维护。如果最后一题恰好位于完整批边界，仍维护并保存最终记忆，
但这次维护没有后续任务，其效果不能算作已测得的准确率收益。
`--max-repairs 10` 是每一批的尝试上限，不是整个 500 题的总上限。
每批只诊断当批 Harness 轨迹，不读取下一批的执行结果。

所有任务都先预测和评分，再写入本题经验；原题分数永久保留。
事后重放修复成功，不会把当时的错误回答改记成正确。
统计包括全任务累计准确率、首次维护之后的准确率和每批准确率。
这是持续学习的逐题在线评估，不是冻结系统的独立留出测试。

## 事实历史、经验与评分

每道题独立加载自己的全部事实历史，然后使用 BGE-M3 检索事实 top-5；
跨题共享的仅是过程经验，最多检索 2 条、先限制为 2000 字符，
再与事实记忆一起进入各组共用的 12000 字符交付预算。
事实历史没有 has_answer 等支持标签，不写入全局事实库。
嵌入输入按固定 BGE tokenizer 限制为 8192 token，存储中的完整事实不删除。
同一历史的向量缓存跨题、种子和分支复用。

操作不能修改 history:* 事实记录，不能单独扩大某组上下文预算。
新增经验的语义通用性由提示词约束，仍需审计。
数据顺序仍按冻结 dev、validation、quarantine、test 优先顺序，各组内按题目 ID SHA-256 排序。
这是固定实验任务流，不表示不同用户的问题有真实全局时间顺序。
每道题的历史重叠检查改为与所有已处理题比较，分别报告 new-history 与 shared-history；
这些标签不等于一个永不参与后续学习的测试集。

默认仅任务模型使用本地 Qwen；轨迹评分、操作决策和经验提炼沿用最初的华为云 DeepSeek，
最终答案也默认通过隔离的 DeepSeek 请求评分。无需本地 120B 服务。
参考答案只进入独立答案评分请求，不传给任务 Agent、经验写入器、轨迹诊断或操作模型。
默认轨迹评分器为 `trajectory-quality-v3`：五维行为质量与整体分只负责筛选低质量轨迹，
独立操作模型判断记忆操作或 NOOP，配对任务重放决定写回。旧 QA profiles 保留作对照。
[评分规则、失败继续处理机制与 GLM 服务器复核命令](trajectory-quality-v3.md)
答案评分沿用固定原版分题型/拒答提示，使用配置指定的模型；
轨道名为 original-rubric-custom-judge-not-official-gpt4o，并记录 judge_config，
不宣称是官方 GPT-4o 评分。

## 启动

服务器使用 Python 3.11+，建议独立客户端环境，避免修改 vLLM 服务环境：

```sh
python3 -m venv .venv-run
.venv-run/bin/python -m pip install -e '.[longmemeval]'
```

本地 Qwen 服务就绪后，如果尚未生成配置（其他模型保持最初云端配置）：

```sh
.venv-run/bin/python -m memory_harness.server_setup configure --task-only --out server-qwen.json
```

服务器环境需有 MAAS_API_KEY 供默认云 BGE 使用，或者配置已有的兼容嵌入服务。
启动脚本不会启动/停止模型或修改 GPU 驱动。
在 tmux 会话中运行：

```sh
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen.json --root runs/local/lme-periodic-qwen \
  --maintenance-every 12
```

只准备数据和划分，不调用模型：

```sh
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen.json --root runs/local/lme-periodic-qwen \
  --maintenance-every 12 --prepare-only
```

`--data-dir DIR` 指向已有数据目录，缺失时自动下载并核验固定大小和 SHA-256。
`--learn-n` 暂时作为维护间隔的兼容别名，推荐显式使用 --maintenance-every。
若要重现旧的单次维护/冻结评测流程，必须显式指定 --mode single。
默认新协议输出目录与旧实验不同，不应混用或用新代码续跑旧单次维护结果。

## GLM-5.3 输出截断与维护诊断

遇到 `Model returned empty content` 或 JSON 不完整时，先检查诊断记录中每次调用的
`finish_reason`、`output_tokens` 和请求预算。`finish_reason=length` 表示输出被截断；
`stop` 加 JSON 解析错误则是另一类格式失败，不能通过拼接残缺 JSON 或从思维链中
提取答案来伪造成功。[华为云 GLM-5.3 输出预算和思考强度说明](https://support.huaweicloud.com/model-call-maas/model-call-019.html)

GLM-5.3 的 max_tokens 同时限制思考与最终内容。客户端支持为诊断和答案裁判配置：

```json
"output_retry": {"attempts": 2, "max_tokens": 32768}
```

这是客户端输出校验重试策略，不作为参数发给服务端。通用 attempts 包含第一次请求，最多 3 次；
v3 轨迹评分固定最多两次输出尝试。
首次使用角色配置的 max_tokens，格式/空内容/截断失败后按倍数增加，且不超过显式上限；
重试使用相同输入和验证标准。HTTP、鉴权和网络错误不进入格式重试循环。默认仍只请求一次。
所有实际调用保留账本；旧 profiles 重试耗尽记 judge_error，v3 记 unscored，
请求故障单独记 request_error。分数未知，不记为正确或低质量轨迹；v3 继续后续轨迹。
已缓存的终态不通过删除文件自动重跑，新的输出策略使用新的结果目录。

在部署了这次代码的独立 checkout 中，使用已验证的服务器配置创建新文件：

```bash
.venv-run/bin/python scripts/configure-glm-output.py \
  --config server-qwen-glm.json --out server-qwen-glm-output-v2.json
```

这将保留任务 Qwen 和嵌入配置，GLM 辅助角色初始预算改为 16384、超时至少 600 秒；
诊断/决策/写入使用 high，单独的答案裁判使用 low 思考强度；诊断与答案裁判最多两次，
第二次预算 32768。决策和经验写入提高预算，但不通过此策略自动重放修改操作。
配置生成器拒绝覆盖已有文件。更大的预算和格式重试并不保证会产生有效的记忆候选。

对新目录安装离线评分源后，沿用原先的启动入口。例如：

```bash
PYTHONPATH=. .venv-run/bin/python longmemeval-offline-assets/install.py \
  --root runs/local/lme-periodic-qwen-glm-output-v2
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen-glm-output-v2.json \
  --root runs/local/lme-periodic-qwen-glm-output-v2 --maintenance-every 12
```

新增的每批维护日志和报告区分诊断成功、诊断失败、候选数量、实际重放数量与提交数量。
诊断/修正错误会使总报告标记 completed_with_errors；普通的无候选或验收拒绝不属于工程错误。
v3 按有效整体质量分筛选，记忆相关性由独立操作模型判断；配对任务得分验收保持原标准。
对已有旧结果，可在新 checkout 中只读审计，不会发起 API 请求或修改旧文件：

```bash
.venv-run/bin/python -m memory_harness.maintenance_audit \
  --root /path/to/old/lme-periodic-qwen-glm
```

如果没有候选，先检查评分理由、可观察维度、筛选阈值和操作模型的 NOOP 理由；在开发样本上校准筛选协议，
另立实验验证，不能把“没有修改”直接解释为“修改无效”。

修复后优先重评旧实验前 12 条已保存的轨迹，检验诊断输出是否稳定，避免立即重跑 500 题：

```bash
PYTHONPATH=. /path/to/existing/.venv-run/bin/python -m memory_harness.maintenance_rescore \
  --config /path/to/server-qwen-glm-output-v2.json \
  --root /path/to/old/lme-periodic-qwen-glm \
  --out /path/to/separate/lme-glm-diagnosis-check-v2 --limit 12
```

此命令只调用轨迹评分模型，无需 Qwen、BGE、评分规则下载或重新执行原题。
原实验目录只读，输出必须位于独立目录。相同配置与输入可复用已完成的审计，
不同配置或输入不能覆盖同一审计目录。它是诊断校准审计，不产生记忆修改或新的任务准确率。

## 记录和续跑

- study-plan.json：500 题顺序、维护边界、动态历史重叠检查、数据和配置引用。
- report.json：原始逐题 rows、每批 cycles、三组 summary、after_first_maintenance、by_batch、最终记忆引用。
- longmemeval-summary.json：累计/首次维护后/逐批/历史重叠分组统计，以及预测导出路径。
- predictions/native-42.jsonl 等：每组每种子的原始任务流预测；完整执行时每份包含全部 500 题。
- seed-*/stream/：逐题真实执行和经验写入；首批 common/ 由三组共享，之后各组独立。
- seed-*/batches/：每批维护、匹配重放对照及 checkpoint.json。
- task-scores/：隔离的答案评分回执，含私有参考，不提供给记忆操作模型。
- logs/：每次启动日志，包含逐题执行与逐批维护状态。

相同命令重跑会从回执恢复三组各自的记忆，已完成的任务和维护不重复调用。
失败回执保留，不反复抽样重试；尚未记录完成的外部调用可能需要重发。
修改代码、模型、数据顺序、种子、间隔或预算后使用新目录。
重放对照匹配已完成配对的任务重试次数，不匹配所有模型计算量。
模型调用量随维护次数与低分候选数变化，不保证在一个 GPU 预约时段内完成。
