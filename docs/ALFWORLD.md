# ALFWorld 上的三系统对照

本分支把 TraceEvo-Base v0.1 的执行器接到 Memory Harness。默认使用华为云 MaaS `deepseek-v4.1-flash-1017` 执行每一步动作和学习阶段的提炼，用 `bge-m3` 做向量检索。各系统独立学习，在相同的 Valid Seen 任务上与共享的无记忆控制组配对。仓库不含密钥、数据集、已学习的记忆或真实 API 分数。

## 在 Ubuntu 服务器上准备

在新目录执行。已有 memory-harness 实验和数据可以留在原处。需要 Python 3.11（含 venv、开发头文件）、Git、GNU make、G++ 和可访问的 Python 包源。TextWorld 使用 CPU。Fast Downward 和 Jericho 可能需要本地编译。

```bash
git clone --depth 1 -b codex/traceevo-alfworld-deepseek \
  https://github.com/China-PIG/memory-harness.git memory-harness-alfworld
cd memory-harness-alfworld
bash scripts/alfworld.sh setup
```

`setup` 创建并使用 `.venv-alfworld`，拉取 [ALFWorld 固定版本](https://github.com/alfworld/alfworld/tree/aaba6870f86c5be6a08a491f32a50b906227bc3e)，安装依赖并运行 `pip check`。可在 setup 前设置 `PYTHON=/path/to/python3.11` 和 `TE_ALFWORLD_SOURCE=/path/to/alfworld` 复用该版本的干净源码。后续命令会自动选择这个虚拟环境。系统 Python 无须切换。

### 使用已有数据

选择下面一种方式。运行 `preflight` 和实验时保持相同的环境变量。

* 已解压时用 `export TE_DATA="$HOME/.cache/alfworld"` 或替换为包含 `json_2.1.1` 的实际目录。也接受直接指向 `json_2.1.1`。默认检查 `ALFWORLD_DATA` 和 `~/.cache/alfworld`。
* 只有压缩包时用下面这组命令。导入器只在新目录中提取 Train 和 Valid Seen 下的 `game.tw-pddl`、`traj_data.json`。不会修改原压缩包或覆盖已有数据。轻量包若缺少配对文件，可换完整包并指定新路径。

```bash
export TE_ARCHIVE="$HOME/alfworld-data-full.tar.gz"
export TE_DATA="$PWD/data/alfworld"
export TE_EVAL=full
export TE_RUN_DIR="$PWD/runs/alfworld-full-seed42"
bash scripts/alfworld.sh preflight
```

预检不调用模型。上面的全量评测应得到 12、60、140 三组任务和 `"match": true`。它保留原来的 60 题学习规模，评测完整 Valid Seen。预检验证来源与数据哈希，重置同一环境两次，各执行一次 `look`。不设置 `TE_EVAL` 时采用原版每类 5 题、共 30 题的开发评测。评测范围在生成清单时固定，切换范围需更换运行目录并重做预检。全量模式会拒绝不完整的 Valid Seen 数据。

## 运行和恢复

先核对 [MaaS 对话 V2](https://support.huaweicloud.com/model-call-maas/model-call-019.html) 和 [文本向量化](https://support.huaweicloud.com/model-call-maas/model-call-027.html) 是否都已在账户开通。默认配置见 [configs/base.json](../configs/base.json)，使用西南贵阳一的公共端点。实际路由取决于 endpoint。更换区域或模型时请在预检前复制整个 `configs/` 到 `local/config/` 并设置 `TE_CONFIG="$PWD/local/config/base.json"`，同步修改 endpoint、region 和准确的模型 ID。可以分别指定 `chat.api_key_env` 和 `embedding.api_key_env`。这里只填写环境变量名。

下面的 `--allow-paid` 只授权本次命令发出真实请求。全量评测共 776 个回合，每回合至多 20 次动作请求，合计至多 15,520 次任务逻辑请求。30 题开发评测共 336 个回合。另有提炼、规则更新、嵌入和重试。费用取决于实际用量。建议在 tmux 中执行。

```bash
# 若服务器已通过环境变量提供密钥，可省略下一行
read -rsp 'MaaS API key: ' MAAS_API_KEY; echo; export MAAS_API_KEY
bash scripts/alfworld.sh smoke --allow-paid
cat "$TE_RUN_DIR/smoke/comparison.csv"
bash scripts/alfworld.sh learn --allow-paid
bash scripts/alfworld.sh dev --allow-paid
cat "$TE_RUN_DIR/dev/comparison.csv"
```

也可以在预检后用 `bash scripts/alfworld.sh all --allow-paid` 串行完成三个阶段。每组冒烟须得到 12 个已知结果，至少一次写入和一次经响应确认的交付。ExpeL 只从成功回合学习，若 12 题中没有较早的成功示例，可能无法通过。各阶段的审计通过后才生成对应比较表。已完成阶段可以复用，未提交的尝试保留在 `attempts/` 中。检查中断原因后，可用同一命令追加 `--retry-interrupted` 从该任务重新执行，可能产生额外费用。不要并发写同一目录。配置、代码、依赖或数据变更后请换新的 `TE_RUN_DIR` 并重做预检。

任务模型每次只输出一行动作。非法格式计为失败。API、环境、提炼和数据校验错误会中断运行，不把未知得分填零。HTTP 429 有限重试，模型 ID 不符或输出截断时停止。日志可能包含完整任务与模型输出，请将运行目录保留在本地。

## 恢复 ReasoningBank 冒烟阶段的超量输出

旧版 `ed53f80` 的写入器只接受 1 到 3 条经验，但提炼提示漏写了数量限制。新版明确要求按重要性返回 1 到 3 条。若模型仍返回更多，先检查全部条目的字段和引用的步骤，再保留模型原序的前 3 条。原始响应保留在轨迹中，`memory_items_capped` 事件记录提议数和保留数。空列表、无效引用和截断输出仍会中断。其他基准的默认解析规则保持不变。

若 TraceEvo 已通过冒烟检查，ReasoningBank 冒烟因上述错误中断，且尚未开始 ExpeL 和正式学习，可以在原项目目录运行以下命令。默认原目录为 `runs/alfworld-full-seed42`，数据目录为 `data/alfworld-official`。其他路径分别用 `TE_SOURCE_RUN` 和 `TE_DATA` 指定。

```bash
git pull --ff-only
bash scripts/resume_alfworld.sh
bash scripts/resume_alfworld.sh --allow-paid
```

不带 `--allow-paid` 时只离线恢复。带该参数可一次完成恢复和付费续跑。脚本保留原目录，在同级新目录 `<原目录>-rbfix` 核查已提交记录与失败任务的完整响应，用原轨迹和原分数完成写入。若有多个未提交尝试、配置不同或校验失败，会停止。后续使用同一脚本时会复用新目录。仅在新的尝试中断、检查过原因并接受额外调用成本后追加 `--retry-interrupted`。

新目录的 `registration.json` 包含旧版注册信息和已导入冒烟记录的哈希。失败尝试下的 `recovery/` 保留恢复后的记录，原模型调用只计费统计一次。终端的 `REUSED` 表示读取已有结果。正式学习从独立空库开始，不复用冒烟经验。

## 恢复 TraceEvo 学习阶段的字段名错误

版本 `71f4dcb` 的 TraceEvo 在提炼结果使用 `source_sequences` 时会报 `ValueError`。新版在读取模型输出时将它映射为 `source_event_sequences`，保留原回答和全部编号，并在系统轨迹中记录 `evidence_field_normalized`。若两个字段同时出现、字段重复或证据编号不属于该轨迹的公开动作和观察，该批经验不能入库。对超过 3 条的提议，全部通过校验后才保留前 3 条。

在原 tmux 会话中进入项目目录，更新后使用下面的命令。第一条恢复命令只读取旧实验、在新目录中恢复并校验记录。第二条会继续调用 MaaS，单独执行第二条也会先自动恢复。

```bash
git pull --ff-only
export TE_DATA="$PWD/data/alfworld-official"
bash scripts/resume_alfworld.sh --from-learn --quarantine-invalid
bash scripts/resume_alfworld.sh --from-learn --quarantine-invalid --allow-paid
```

默认从 `runs/alfworld-full-seed42-rbfix` 读取，在同级 `alfworld-full-seed42-rbfix-continued` 下继续。可用 `TE_SOURCE_RUN` 指定源目录。导入要求三组 smoke 已通过、其他系统尚未开始学习，且 TraceEvo 当前学习题只有一次密封的、已评分且因上述别名中断的尝试。系统会核查任务、原始轨迹、模型请求、响应、配置、快照链和旧版提交。保留已有的冒烟和学习记录，离线处理当前回答，复用原来的得分、动作、费用。恢复后的记录在原尝试的副本下的 `recovery/`，旧目录不会被覆盖。若校验不通过，不会启动付费任务。

可选的 `--quarantine-invalid` 在首次导入时固定，后续续跑须保持该选项一致。它对三个系统的后续提炼同样生效。已正常收到模型完整回答但结构、引用或规则操作未通过校验时，保留任务得分、原始输出和成本，整批拒绝写入，不自动重试并继续下一题。终端会显示 `QUARANTINED`，`per_task.csv` 的 `learning_error` 列记录原因，`learn/comparison.csv` 的 `quarantined` 列统计次数。分析学习结果时请报告该数值和使用的选项。不加该选项时按原流程停止。模型调用异常、输出截断、环境、文件或写入错误始终会停止运行。

## 评测遇到连续 HTTP 429

若已在 `c838294` 版本用 `--from-learn --quarantine-invalid` 完成学习、评测中途遭遇限流，可在原项目目录更新后续跑。以下命令沿用 `runs/alfworld-full-seed42-rbfix-continued`，保留已经提交的结果。中断题从第一个动作重新执行，可能产生额外费用。

```bash
git pull --ff-only
TE_DATA="$PWD/data/alfworld-official" bash scripts/resume_alfworld.sh --from-learn --quarantine-invalid --slow-maas --retry-interrupted --allow-paid
```

`--slow-maas` 只续跑 dev。默认配置下，同一客户端的请求起始时间至少相隔 6 秒。遇到 429 时停留在当前步骤，保留环境与请求内容，最多发起 5 次 HTTP 尝试。重试前默认分别等待 60、120、240、480 秒。如果服务端要求更长时间，会遵守 `Retry-After`，超过 900 秒则停止。若返回 `insufficient_quota` 则直接停止。其他 HTTP 状态码不会触发这个策略。

错误日志只记录识别出的错误码、分类和退避信息。可根据 [华为云 MaaS 错误码](https://support.huaweicloud.com/model-call-maas/model-call-035.html) 判断请求频率、Token 速率或平台保护等情况。未识别到错误码时会显示 `unknown`。

原始注册文件保持不变。仅允许同版本或从 `c838294` 到本次限流补丁的直接升级，仍核对配置、环境、策略和数据。新尝试的请求间隔、重试预算和实际提交号记录在对应系统的 `dev/transport.json`，每个新结果通过 `transport_ref` 关联。报告运行时间和调用成本时应注明重试策略的变化。

## 评测口径

| 阶段 | 任务 | 每个系统的行为 |
| --- | --- | --- |
| smoke | Train 每类 2 题 | 使用隔离的临时记忆库和缓存 |
| learn | Train 每类 10 题 | 另起空库，顺序学习，各自保存最终快照 |
| dev | 完整 Valid Seen 140 题或抽样 30 题 | 三个冻结快照和一个无记忆控制组各跑同一批任务 |

每个系统使用相同种子 42、任务排序、公开初始观测、命令模板、两个合成示例、2,000 字符的完整经验预算、动作上限和 DeepSeek 配置。温度 0，不向服务发送 seed。首轮无记忆控制组和 TraceEvo 配对，随后两个系统依次按同序重置相同任务。每题初始公开观测必须一致。不同调用的输出仍可能有随机性。此协议没有评测 Valid Unseen，不代表完整官方测试集表现。

| 方法 | 学习与检索 |
| --- | --- |
| ReasoningBank | 按轨迹提炼 1 到 3 条带来源的经验。复用 [参考分支](https://github.com/China-PIG/memory-harness/tree/c65e5e456f636733cad0505e89a3310da233d119) 的经验解析与 BGE 检索，按历史任务目标的相似度取前 3 个任务，按原序交付其经验。 |
| ExpeL | 复用 [参考分支](https://github.com/China-PIG/memory-harness/tree/359716a67bf34fd4cef07a455e722b46353cd0f3) 的规则操作和排序。成功回合生成过程示例，每满 4 个成功回合提炼一次规则，尾批仍可作为示例。按重要性送入规则，再选最多 2 个相似的成功示例。新规则计数 2，编辑或赞成加 1，反对减 1，归零移除。 |
| TraceEvo-Base | 在成功和失败上提炼 0 到 3 条经验，按经验文本与当前目标的相似度选前 3 条，假设不参与检索。保留原始的只追加写入。 |

这是单次尝试的受控适配。ExpeL 未启用额外反思重试，因此也不产生同一任务的成败重试对。三个系统均关闭线上调参、提示词演化、干预和重放。所有任务只看到公开反馈，评测不调用提炼器。已有双轨迹供后续优化分析，当前实验验证基础性能。

## 查看结果

* `$TE_RUN_DIR/dev/comparison.csv` 给出四组成功率、平均动作数、交付题数、已提交尝试的任务和记忆 token 数，以及相对无记忆的成功率差。用量缺失时完整总数留空。
* 同目录 `comparison.json` 含 6 组两两配对的双方单独成功数、共同成功数、共同失败数和 B 减 A 的成功率差。另有 `by_type.csv` 和 `paired_tasks.csv`。
* `<系统>/<阶段>/audit.json` 检查来源、请求、交付和快照，并按角色统计所有尝试的用量，包含中断或未提交的尝试。无记忆控制组保存在 `traceevo/dev` 的 A 臂。
* `<系统>/<阶段>/memory_history.csv` 按经验 ID 追踪写入、修改、移除、检索得分、选择名次、交付次数和任务结果。可用 `per_task.csv` 中的引用到 `<系统>/artifacts/<引用>.json` 回查完整记录。
* `<系统>/<阶段>/attempts/<序号-组>/<尝试>/` 中的 `agent.jsonl` 记录动作与观察，`memory.jsonl` 记录每条经验的前后版本和请求凭据，`system.jsonl` 记录各阶段的输入、输出、策略及用量。确认交付只表示实际请求包含该经验且收到响应，不能证明模型使用它或它导致了成功。

## 离线测试

```bash
python -m unittest discover -s tests -p 'test_base.py'
python -m unittest discover -s tests -p 'test_protocol.py'
python -m unittest discover -s tests -p 'test_alfworld_suite.py'
```

这些测试用模拟环境和模拟 HTTP 响应，不发送付费请求。服务器上的真实任务仍需完成预检和有授权的模型调用。
