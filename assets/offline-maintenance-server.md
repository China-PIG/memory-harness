# 在模型挂载服务器运行

已按两张 H800、8000/8001 两个生成服务提供[专用配置与操作步骤](offline-maintenance-h800-dual.md)。
该配置默认复用云 BGE，无需启动 8002 本地嵌入服务。

任务执行使用 Qwen；轨迹评审、操作决策、经验提炼共享一个强模型服务。
这三个角色仍使用不同提示词和独立调用日志。参数更大不直接证明诊断更准确，需要开发样本抽查。
公共模型库截图显示有 Qwen3.5-9B、Qwen3.8-27B-FP8、gpt-oss-120b、gpt-oss-20b，
但 UUID 挂载路径不能直接推断模型身份、量化格式或显存需求。

## 1. 检查挂载模型与 GPU

在包含本次新增代码的仓库根目录运行，无需模型服务或 API 密钥：

```sh
python3 -m memory_harness.server_setup inspect --models-dir /mnt/models
```

输出每个模型 `config.json` 的路径、model_type、架构、量化信息，以及 nvidia-smi 和 vLLM 版本。
不加载权重，不改动挂载目录。以模型配置和实际 GPU 配额决定并行度；H800-01 是库所属节点标签，
不等于当前容器已分配一张或多张 H800。若权重是 BF16/FP8，也不能套用 MXFP4 的显存估计。

建议先以 Qwen3.5-9B 为任务候选、gpt-oss-120b 为强模型候选。检查实际 GPU 后再定。
Qwen3.8 不能直接套用 Qwen3.5 的解析器；启动辅助命令会要求显式提供相容的工具解析器。

## 2. 启动独立服务

以下命令中的 UUID、GPU 编号和并行度都是占位符，必须按检查结果替换。
用独立终端或 tmux 窗口运行各服务。模型服务与实验客户端可使用不同虚拟环境；
在模型服务环境安装/确认兼容的 vLLM，正式实验记录固定版本。

```sh
# 已确认的 Qwen3.5 挂载目录。先 --dry-run 查看命令，再去掉该选项启动。
CUDA_VISIBLE_DEVICES=TASK_GPU_IDS python3 -m memory_harness.server_setup serve task \
  --model-dir /mnt/models/QWEN_UUID --tensor-parallel-size TASK_TP \
  --port 8000 --dry-run

# 强模型独立 GPU 分区；请勿无意间与任务服务使用相同 GPU。
CUDA_VISIBLE_DEVICES=STRONG_GPU_IDS python3 -m memory_harness.server_setup serve strong \
  --model-dir /mnt/models/STRONG_UUID --tensor-parallel-size STRONG_TP \
  --port 8001 --dry-run
```

辅助命令把服务名固定为 `qwen-task` 和 `harness-strong`，与 JSON 配置一致；默认只监听 127.0.0.1。
跨容器运行需在对应服务明确设置可达监听地址并编辑配置 endpoint，本辅助命令当前按同容器部署。
任务服务启用结构化工具调用，实验请求为 Qwen 设置 `enable_thinking=false`。
参考 [vLLM Qwen 部署说明](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)
和 [工具调用配置](https://docs.vllm.ai/en/latest/features/tool_calling/)。
强模型服务见 [vLLM GPT-OSS 部署说明](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)。
命令不强制权重量化，也不自动判断显存可容纳；依实际量化和 GPU 制定并行配置。

## 3. 配置嵌入服务

截图里的四个模型均不是 BGE-M3。检索仍需要独立嵌入模型，不能把聊天服务地址填到 embeddings。
服务器配置默认期待 localhost:8002 的 BGE-M3 1024 维嵌入服务；需额外挂载相应模型并启动，
或改为已有的兼容服务。辅助命令可为已确认兼容 vLLM pooling 的模型构建命令：

```sh
python3 -m memory_harness.server_setup serve embedding \
  --model-dir /path/to/bge-m3 --tensor-parallel-size 1 --port 8002 --dry-run
```

如继续使用原华为云 BGE，把配置的 `memory_embedding` 换成：

```json
{"provider":"maas","timeout":120}
```

此时仅嵌入需要 `MAAS_API_KEY`。本地聊天与本地嵌入默认不需要云密钥。
受保护的自建 API 可以在对应角色中加入 `"api_key_env":"TASK_API_KEY"` 等字段，
密钥从服务器环境读取，不写进 JSON、命令参数或调用日志。不要把密钥直接填到配置里。
`request_options` 支持 `chat_template_kwargs`、`reasoning_effort`、`response_format`，
以服务实际支持的参数为准。强模型默认保留其服务端推理策略，未强制 JSON 解码模式。

## 4. 检查 API，然后运行

复制配置后编辑；服务和实验设置变化需使用新输出目录。

```sh
cp assets/offline-maintenance-server.json server-config.json

# 发送少量合成请求：检验工具调用、三个角色的 JSON 输出和嵌入向量。
python3 -m memory_harness.server_setup check --config server-config.json

# 最小连通性实验；示例题不是正式 benchmark。
./run.sh offline --study assets/offline-maintenance-study.json --n 1 \
  --config server-config.json --out runs/local/server-smoke

# 正式运行时换成真实有序任务集，预先固定 n、种子、预算和筛选阈值。
./run.sh offline --study YOUR_STUDY.json --n YOUR_N \
  --config server-config.json --out runs/local/server-experiment
```

不安装 vLLM 到 Mac 客户端，也不需要把模型复制进仓库。实验运行器本身只需 Python 3.11+ 和 curl；
工具 benchmark 的环境依赖另外安装。已有 OpenAI 兼容服务可以直接填 endpoint 与真实服务模型名，
无需使用上面的启动辅助命令。挂载路径用于 vLLM 加载权重，服务模型名用于 HTTP 请求，两者用途不同。

本次仅本地验证配置、协议、脚本和测试；服务器显存可用性、vLLM 兼容性和实际模型输出待服务器检查。
