# 仅替换任务模型为服务器 Qwen

配置模板 `assets/offline-maintenance-qwen.json` 从最初的
`assets/offline-maintenance-config.json` 派生，仅修改 task 对象。

| 角色 | 当前配置 |
|---|---|
| task | 服务器 Qwen3.5-9B，8000，关闭 thinking，3072 token，300 秒超时 |
| trajectory_judge | 原华为云 deepseek-v4.1-flash，2048 token，120 秒 |
| decision | 原华为云 deepseek-v4.1-flash，2048 token，120 秒 |
| experience_writer | 原华为云 deepseek-v4.1-flash，1024 token，120 秒 |
| memory_embedding | 沿用原默认华为云 BGE-M3，1024 维 |
| LongMemEval 答案评分 | 默认复用 trajectory_judge 的 DeepSeek 配置，使用隔离的原版题型评分请求 |

baseline、task_calls、max_tools、wall_time_s 等其他字段与最初配置逐项相同。
只有本地 Qwen 服务是必需的，不请求 8001/120B 服务。
DeepSeek 与 BGE 需要服务器环境中的 MAAS_API_KEY；不要将密钥写入 JSON 或发送到聊天中。
最终评审结果标记为 original-rubric-custom-judge-not-official-gpt4o，记录真实 judge_model；
不会错误地把 DeepSeek 判决标成 GPT-OSS 判决。

在更新后的仓库根目录执行：

```sh
# 只读取 Qwen 的 /v1/models。其他角色原样保留，不发现或替换本地强模型。
.venv-run/bin/python -m memory_harness.server_setup configure \
  --task-only --out server-qwen.json

# 检查 Qwen、原 DeepSeek 和 BGE 接口。需要 MAAS_API_KEY。
.venv-run/bin/python -m memory_harness.server_setup check --config server-qwen.json --task-mode qa

# 持续学习，每 12 题离线维护一次。
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-qwen.json --root runs/local/lme-periodic-qwen \
  --maintenance-every 12
```

服务未启动时，可以直接用模板做 prepare-only，无需访问 Qwen 或云模型：

```sh
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config assets/offline-maintenance-qwen.json \
  --root runs/local/lme-qwen-prepare --maintenance-every 12 --prepare-only
```

正式生成配置后如内容变化，需要使用新的正式输出目录。
这次更改只调整模型配置，不改周期维护流程：第 12、24、36…题结束后维护；
三组都继续正常写入经验，题目原始得分不会被重放分数替换。
