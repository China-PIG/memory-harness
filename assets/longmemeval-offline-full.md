# 服务器全量 LongMemEval：学习 n 题、离线维护、三组对照

入口为 `run-longmemeval-full.sh`，调用 `memory_harness.longmemeval_offline`。
这是本次新增的离线维护实验，不是旧 `run-benchmark-full.sh` 的冻结候选复现实验。
仅使用固定版本的 **LongMemEval-S cleaned 全部 500 题**，不下载或运行 LoCoMo。

## 实验范围

默认 `--learn-n 12`，种子 42、43。每个种子独立从空的共享经验库开始：

1. 顺序运行 12 道学习题，每题从自己的完整历史构建事实记忆、BGE 检索 top-5、由 Qwen 作答。
   每题后由 120B 提炼通用过程经验，供后续题检索；n 指任务数，不是每题的历史会话数。
2. 学习结束后，评分学习轨迹，对低过程分且有记忆归因的轨迹提出一次操作。
   从原历史检查点，用两个种子分别执行原始/修改分支并验证，满足任务分收益门槛后合并补丁。
3. 从共同学习检查点构建 native、replay、harness 三组；原生经验写入器三组相同。
   replay 按实际完成候选配对的任务重试次数运行旧题、继续提炼经验。
4. 冻结三组共享经验，运行其余 488 道题，每题恢复独立事实历史，未来评测期间不更新共享经验。

原数据中不同题目可能共享会话。学习题按既有冻结 dev、validation、quarantine、test 优先顺序，
各组内按题目 ID 的 SHA-256 排序，选择前 n 个，不读取答案或支持标签作选择。
随后检查每道后续题与学习题是否共享问题身份、问题文字、会话来源族或完整会话内容。
共享者仍运行，但标为 `shared-history-exploratory`，不进入独立测试主统计。
独立者标为 `independent`。若没有独立后续题，则拒绝启动并要求减少 n。

已在固定数据上离线核验默认划分：**12 道学习题、238 道独立后续题、250 道共享历史探索题**，
总计 500 道。更改 n 会重新生成划分；必须使用新输出目录。
默认先执行 24 次学习任务，以及 488×3×2=2928 次后续 Qwen 作答，另有离线诊断、操作、验收重放、
重放对照和答案评分调用。不保证在一个预约时段内完成；已完成结果可续跑。

## 记忆与评分

每题的事实历史独立、不可修改，不会整体写入跨题经验库。
事实会话仅使用公开轮次文字和日期，不包含 has_answer、answer_session_ids 或原始支持会话标签。
跨题共享的是过程经验，最多取 2 条、先限制为 2000 字符，再与事实 top-5 一同进入共同的 12000 字符预算。
经验多时可能减少事实交付空间，这一变化会记录在真实上下文里。
事实文本不会因为 BGE 的输入限制而从存储中删除；仅其嵌入输入按固定 BGE tokenizer 限制为 8192 token。
嵌入缓存跨题、跨种子和分支复用相同的历史索引向量。

操作复用现有编译器，仅允许持久过程记忆编辑；history:* 记录不可编辑、链接或持久化，
上下文预算和策略不能单独扩大。新增经验的“通用性”由提示词约束，仍需人工审计，不能视为自动证明。

最终答案使用固定原版 `get_anscheck_prompt` 的分题型、时间推理和拒答提示，
由 8001 的 120B 做独立、无诊断记录的 yes/no 评分。参考答案只进入专门的答案评分请求，
不传给 Qwen、经验写入器、轨迹评审或操作模型。答案评审推理强度固定为 low。
该轨道明确命名为 **gpt-oss-original-rubric-not-official-gpt4o**，不宣称是官方 GPT-4o 结果。
相同预测和评分输入复用判决。评审失败保留未知，不当作错误答案或继续重抽。

## 启动

先把最新版源码放到服务器，在仓库根目录使用独立客户端环境，避免修改正在运行的 vLLM 环境：

```sh
python3 -m venv .venv-run
.venv-run/bin/python -m pip install -e '.[longmemeval]'
```

先确保两个模型服务可用：Qwen 在 8000，120B 在 8001。
已生成且确认正确的 `server-h800.json` 可以直接使用，否则执行：

```sh
.venv-run/bin/python -m memory_harness.server_setup configure --out server-h800.json
```

嵌入默认沿用云 BGE，需在启动终端提供 MAAS_API_KEY；也可以在配置中改为已存在的兼容嵌入服务。
脚本不自动启动/停止模型、不安装驱动、不占用未分配的 GPU。

```sh
# 可选：只下载/校验 LongMemEval、固定评分脚本和 BGE tokenizer，不调用模型。
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-h800.json --root runs/local/lme-full --prepare-only

# 正式启动，首次运行自动做服务预检。
HARNESS_PYTHON=.venv-run/bin/python bash run-longmemeval-full.sh \
  --config server-h800.json --root runs/local/lme-full --learn-n 12
```

建议在 tmux 会话中执行上述命令，断开 SSH 后仍保留进程。
已有下载数据可以用 `--data-dir DIR` 指向包含 `longmemeval_s_cleaned.json` 的目录，
脚本会核验固定版本的大小和 SHA-256；没有该文件时自动下载。
准备阶段无需 LoCoMo、OpenAI SDK、PyTorch 或 CUDA，仅需 Python 3.11+、curl 和 tokenizers。
如果模型服务尚未启动，可用静态模板做 prepare-only，但正式配置不同则使用新的实验输出目录。

重复执行相同命令会复用已完成回执。失败判决/失败执行不会自动反复重试；
暂时中断且尚未保存完成回执的调用可能需要重新发送，不保证外部调用恰好一次。
修改代码、数据、模型、n、种子或预算后，不能混入同一目录续跑。
`--skip-preflight` 仅跳过合成接口检查，不跳过数据、版本和输入绑定核验。

## 结果

- `study-plan.json`：500 题固定清单、学习/独立/探索题号、数据哈希和模型配置引用。
- `report.json`：三组完整轨迹引用、修正与验收、全后续统计 `summary`，独立后续统计 `primary_summary`。
- `longmemeval-summary.json`：独立主统计、共享历史探索统计、学习结果和预测导出路径。
- `predictions/learning-42.jsonl` 等：学习题原始预测；三组各自另有逐种子的后续预测，
  每行是原版支持的 `question_id` / `hypothesis`，可另外送官方 GPT-4o 评分。
- `task-scores/`：独立答案评分请求/回执，含私有参考答案；不用于提出记忆操作。
- `seed-*/`：学习、维护、重放对照、冻结和未来任务的完整记录。
- `logs/`：每次启动的日志，可查看逐题执行状态。

本地已执行真实 500 题的准备与划分校验，以及脚本和模拟模型的端到端测试。
真实 Qwen/120B 全量生成需在服务器执行，启动脚本不会声称本地测试已验证服务器模型效果。
