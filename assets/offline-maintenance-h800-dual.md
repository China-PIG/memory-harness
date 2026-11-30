# 双 H800：Qwen 执行任务，120B 离线维护

模板：`assets/offline-maintenance-h800-dual.json`。

| 角色 | 服务 | 选择依据 |
|---|---|---|
| task | GPU 0，Qwen3.5-9B，8000 | 固定待测的任务 Agent，降低大量原生执行与配对重放的开销；关闭 thinking |
| trajectory_judge | GPU 1，gpt-oss-120b，8001 | 用较高能力的候选模型诊断完整轨迹，要求事件依据；不是最终准确率评分器 |
| decision | 同一个 120B 服务 | 根据诊断提出 P1 memory operation；通过编译与重放后才写回 |
| experience_writer | 同一个 120B 服务 | 提炼有来源、带适用条件的经验；三组实验都用同一写入器 |
| memory_embedding | 华为云 BGE-M3，1024 维 | 保留检索设置，不占第三张本地 GPU；需要 MAAS_API_KEY |
| 最终任务评分 | Task.score | QA 本地精确匹配，工具任务使用任务评估器；不由 120B 自评代替 |

使用 120B 是待验证的模型选择，不预设它能正确归因所有失败。
三个 120B 角色共用模型权重，但提示词、请求和记录独立，不构成三个独立评审。
它们在本执行器中顺序调用，不需要部署三份 120B。
Qwen3.8/27B 与 GPT-OSS-20B 均不在本次主配置中，避免同时引入额外模型变量。

设置：temperature=0；任务种子 42/43；评审、操作与写入种子固定为 0。
Qwen 单次输出上限 3072；120B 上限 8192（包含推理消耗，最终 JSON 仍需可解析），
reasoning_effort=medium。以固定适中的推理预算起步，不逐题改变推理强度。
记忆预算 12000 字符，top_n=5；每任务最多 4 次模型调用、8 次工具调用。
长工具任务需在正式实验前修改所有组共用的调用预算。

## 服务器操作

以下命令在更新后的仓库根目录执行。先等平台将两张 GPU 实际分配给容器，
并确认 nvidia-smi 正常；MXFP4 格式和兼容推理内核是 120B 单卡部署的重要条件。
不根据磁盘体积推断显存。此处不安装驱动，也不重启或停止已有服务。

如果服务已经启动，直接进入配置步骤；否则可在两个 tmux 会话中分别运行：

```sh
# 会话 qwen
bash scripts/start-h800-model.sh qwen 0

# 会话 gpt-oss
bash scripts/start-h800-model.sh gpt-oss 1
```

默认各 32768 token 上下文，120B 单卡能否容纳需看权重、内核和实际日志。
可使用 `CONTEXT=16384 bash scripts/start-h800-model.sh gpt-oss 1` 做短输入连通测试，
正式轨迹输入需另行确认能完整容纳，不应静默删掉观察或原始记忆以绕过长度限制。
Qwen 的 thinking 在实验 HTTP 请求中关闭；120B 使用其 Harmony 模板和推理能力。

```sh
# 只读取两个服务的模型列表，生成配置；不猜测 served-model-name。
python3 -m memory_harness.server_setup configure \
  --out server-h800.json

# 发送合成请求，检查 Qwen 工具调用、120B JSON 输出以及 BGE 接口。
# 先在服务器环境配置 MAAS_API_KEY，不把密钥写进配置文件。
python3 -m memory_harness.server_setup check --config server-h800.json

# 最小真实调用测试（示例题不代表正式 benchmark）。
./run.sh offline --study assets/offline-maintenance-study.json --n 1 \
  --config server-h800.json --out runs/local/h800-smoke
```

`configure` 支持 --task-model / --strong-model 在多模型列表中明确选择；
--task-base-url / --strong-base-url 可更改服务位置。输出配置只创建新文件，不覆盖已有配置。
两个服务未启动时，直接读取静态 JSON 模板即可审查角色分配；configure 要等服务就绪。
本地聊天默认无密钥；若服务有鉴权，使用 --task-api-key-env / --strong-api-key-env
指定环境变量名，不发送密钥本身。BGE 可另改成现有兼容嵌入服务，勿指向聊天端口。

仍需用户在服务器执行上述检查。当前工作区的 localhost 与服务器不是同一台机器，
本地配置测试不能证明服务器模型已加载或 GPU 驱动已恢复。
