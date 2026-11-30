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
