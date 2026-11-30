# ReasoningBank 交互式 benchmark

已验证的运行记录见 [benchmark-agents-smoke.json](benchmark-agents-smoke.json)：复用 `pallets__flask-5014` 的真实模型补丁，在修复任务依赖后完成本地重评（未修复 1 个目标用例失败、补丁后 60 个登记测试通过），随后在线提炼经验、写入并通过 BGE 回读。原 agent 的预算耗尽状态保留在记录中，恢复流程没有重新生成答案。WebArena 尚缺网站环境，没有生成任务成绩。

来源：[google-research/reasoning-bank](https://github.com/google-research/reasoning-bank)，固定提交 `ed80611788292ea739f1effd31f16c53823b8a0d`。该仓库发布 SWE-bench 与 WebArena；SWE 的运行脚本选择 Verified/test。

## 数据位置与准备

四份原始数据都在 `runs/local/official-bench/data/`，受 `/runs/local/` 的 Git 忽略规则保护：

| 数据 | 文件 | 清单 |
| --- | --- | --- |
| LongMemEval-S cleaned | `longmemeval_s_cleaned.json` | `manifest.json` |
| LoCoMo10 | `locomo10.json` | `manifest.json` |
| SWE-bench Verified/test，500 题 | `swebench_verified.parquet` | `agent-manifest.json` |
| ReasoningBank 修订版 WebArena，812 题 | `webarena.raw.json` | `agent-manifest.json` |

```bash
.venv/bin/python -m pip install -e '.[agent-benchmarks]'
.venv/bin/python -m memory_harness.benchmark_agent_data --download
.venv/bin/python -m memory_harness.benchmark_agents list --benchmark swebench --limit 3
.venv/bin/python -m memory_harness.benchmark_agents list --benchmark webarena --limit 3
```

下载固定版本，验证完整文件 SHA-256、任务数量和唯一 ID。已有文件被改动会直接报错。QA 的冻结题单及其评分入口保持原协议。新增的交互任务不转换成会话问答，也不使用 QA scorer。

## 本项目的 pipeline

`task_input → ReasoningBank top-1 检索 → ContextPipeline → HttpAgentClient 工具循环 → 环境反馈 → 经验提炼 → 写入 bank.jsonl → BGE 检索回读`。

任务和经验提炼分别使用 `assets/benchmark-agents-maas.json` 中的 `task` 和 `experience_writer` 配置；较长轨迹的经验提炼单独保留 8192-token 输出预算，避免推理模型在输出正文前耗尽预算。检索沿用本项目的 BGE-M3。凭据通过 `MAAS_API_KEY` 或已有 Keychain 配置读取，不写入配置或日志。这是本项目环境适配器，使用现有的 ReasoningBank 记忆边界，并非未经改动运行 Google 的 Gemini/Vertex 脚本。

模型只接收 allowlist 中的题目、仓库与环境观察。SWE 的参考补丁、测试补丁、测试名单和 WebArena 的参考答案、评价配置不进入任务提示。SWE 的参考测试在 agent 完成后才应用到独立评价 checkout；经验提炼只接收执行轨迹和测试结果摘要。不同 benchmark 应使用独立的 `--bank`。同一任务已经在 bank 中时拒绝再次运行，避免把答案记忆当作泛化提升。

输出目录必须是新的，保留实际请求、工具调用和失败；不会覆盖前次结果。每个 bank 通过进程锁串行更新。`memory-readback` 中对刚完成任务的再次检索仅校验存储链路，不算第二次预测。

## SWE-bench：不使用 Docker 的本地运行

本地后端使用单独 checkout 和任务专用 Python 环境执行 shell。它不是操作系统沙箱。任务 shell 不继承模型密钥。本地测试轨道标为 `local-pytest`，`official_score` 为 null；正式 SWE-bench 容器评测需另行运行官方 harness。

下面的真实任务是 `pallets__flask-5014`（拒绝空 Blueprint 名称）。首次创建来源 checkout 和任务 Python 环境（本机 `/usr/bin/python3` 为 Python 3.9；其他机器请用 Python 3.9–3.11，避免该版本 Flask 在 Python 3.12 的弃用警告被当成测试错误）：

```bash
git init runs/local/official-bench/agent-smoke-flask-source
git -C runs/local/official-bench/agent-smoke-flask-source remote add origin git@github.com:pallets/flask.git
git -C runs/local/official-bench/agent-smoke-flask-source fetch --depth 1 origin 7ee9ceb71e868944a46e1ff00b506772a53a4f1d
git -C runs/local/official-bench/agent-smoke-flask-source checkout FETCH_HEAD
/usr/bin/python3 -m venv runs/local/official-bench/flask-py39
runs/local/official-bench/flask-py39/bin/python -m pip install 'Werkzeug==2.2.3' 'Jinja2==3.1.2' 'itsdangerous==2.1.2' 'click==8.1.3' 'blinker==1.5' 'pytest==7.2.2' 'asgiref==3.6.0' 'python-dotenv==1.0.0'
.venv/bin/python -m pip --python runs/local/official-bench/flask-py39/bin/python install --no-deps -e runs/local/official-bench/agent-smoke-flask-source
```

然后执行：

```bash
.venv/bin/python -m memory_harness.benchmark_agents run \
  --benchmark swebench --case-id pallets__flask-5014 \
  --repo-dir runs/local/official-bench/agent-smoke-flask-source \
  --python runs/local/official-bench/flask-py39/bin/python \
  --output runs/local/official-bench/agent-swebench-flask-5014 \
  --bank runs/local/official-bench/agent-swebench-bank
```

若重做同一任务，指定新的 output 和新的 bank。其他 SWE 任务需要自行准备对应仓库的 base commit 和兼容依赖，不能把 Flask 环境用于所有任务。

如果已有 `prediction.json`、`agent.json.gz`、`context.json.gz` 和 `task-input.json`，只有测试依赖需要修复，可在上述运行命令中增加 `--prediction-from <原结果目录>`，并使用新的 output 和空 bank。这样会保留原始模型请求、工具轨迹与上下文，只重新应用原补丁、执行测试、提炼经验和回读记忆；不会重新生成答案。`prediction-recovery.json.gz` 与报告记录来源及指纹，`source_model_calls` 和本轮 `model_calls` 分开统计。

本地评价先在未修复代码上执行 `FAIL_TO_PASS`，确认是断言失败而不是导入错误；再应用模型补丁并运行全部登记的 `FAIL_TO_PASS` 和 `PASS_TO_PASS`。只有基线确实失败、修复后全部收集并通过且无跳过，才标记本地 `passed`。修改测试或项目配置的补丁被拒绝。

## WebArena：连接已部署网站

运行浏览器本身不要求 Docker。需要真实的 WebArena 网站服务；普通互联网商城、静态示例页面不能替代 benchmark 的数据和评分环境。服务可以部署在另一台机器。

```bash
.venv/bin/python -m pip install -e '.[webarena]'
.venv/bin/python -m playwright install chromium
git clone https://github.com/google-research/reasoning-bank.git runs/local/official-bench/upstream/reasoning-bank
git -C runs/local/official-bench/upstream/reasoning-bank checkout ed80611788292ea739f1effd31f16c53823b8a0d
```

按实际部署填写七个 URL 环境变量：`WA_SHOPPING`、`WA_SHOPPING_ADMIN`、`WA_REDDIT`、`WA_GITLAB`、`WA_WIKIPEDIA`、`WA_MAP`、`WA_HOMEPAGE`。客户端会按 BrowserGym 的需要读取这些服务配置。保持原始的 benchmark 测试账户和数据库状态；写操作任务重跑前按官方步骤复位环境。

```bash
.venv/bin/python -m memory_harness.benchmark_agents run \
  --benchmark webarena --case-id 0 \
  --output runs/local/official-bench/agent-webarena-0 \
  --bank runs/local/official-bench/agent-webarena-bank \
  --upstream runs/local/official-bench/upstream/reasoning-bank
```

运行使用固定 ReasoningBank checkout 的 `third_party/webarena` 标注与评价器、BrowserGym 的真实 AX tree、浏览器动作及环境 reward。缺少网站 URL 或服务不可用时记录阻塞并以非零状态退出，不生成虚构成功分数。某些评价器还需要其原有的模型服务凭据。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `task-input.json` | 允许任务模型看到的输入 |
| `context.json.gz` | 检索命中、实际交付文本及字符范围 |
| `agent.json.gz` | 真实模型请求、响应和工具事件 |
| `prediction.json` / `model.patch` | 环境输出 / SWE 补丁 |
| `feedback.json` | 本地回归测试或 WebArena reward |
| `baseline-fail-to-pass.log` / `patched-regression.log` | SWE 未修复与修复后测试结果 |
| `memory-write.json.gz` | 经验提炼请求及写入内容 |
| `memory-readback.json.gz` | BGE 调用与回读命中 |
| `report.json` | pipeline 完成、失败或缺少环境的明确结果 |

`status=completed` 表示 pipeline 执行完成，任务是否成功要看 `feedback`。一次成功任务不构成完整 benchmark 成绩或记忆机制提升的统计证据。
