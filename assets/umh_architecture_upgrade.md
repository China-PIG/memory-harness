# UMH 架构升级

Universal Memory Harness 在同一个 LongMemEval runner 中接入 ReasoningBank、ExpeL、Mem0 OSS 和 OpenViking Context。

| 模块 | 责任 | 入口 |
| --- | --- | --- |
| Native Adapter Layer | 调用原生存储、索引和检索，负责工作区生命周期 | `memory_harness/core.py`、`universal/backends.py`、`universal/native_stores.py` |
| Capability Manifest | 发现接口，记录调用验证与范围 | `universal/adapter.py` |
| Unified Observation | 把原生边界与实际任务请求关联 | `universal/traces.py`、`universal/controller.py` |
| Trajectory Diagnosis | 独立检索审计、证据核对、缺陷归类和轨迹测量 | `universal/traces.py`、`trajectory_quality.py` |
| Content and System Optimization | 规划、绑定版本、执行原生操作并保存回执 | `universal/adapter.py`、`universal/controller.py` |
| Isolated Replay and Validation | 版本配对重放、提交选择、最终冻结与测试 | `universal/study.py`、`maintenance_memory.py` |

```mermaid
flowchart LR
  Native[Native memory systems] --> Adapter[Native adapter]
  Adapter --> Manifest[Capability discovery]
  Adapter --> Observe[Memory trace and agent trajectory]
  Observe --> Diagnose[Recall audit and diagnosis]
  Manifest --> Plan[Operation planner]
  Diagnose --> Plan
  Plan --> Candidate[Isolated native candidate]
  Candidate --> Guard[Independent Guard replay]
  Guard -->|pass| Commit[Commit version pointer]
  Guard -->|fail| Rollback[Restore prior pointer and discard candidate]
  Commit --> Adapter
  Commit --> Freeze[Frozen final evaluation]
```

实验数据流使用三个历史隔离分区。Proposal 提供在线学习和诊断。Guard 只提供固定题序与种子的配对评分。Final 只在所有实验组版本冻结后执行。已有的 LongMemEval 划分、`CandidateBatch`、`retrieve_snapshot`、上下文构建、答题评分和内容寻址工件继续复用。旧的阶段搜索和保存轨迹重放用于历史流水线。

### 运行与迁移

`python -m memory_harness.universal` 沿用原配置，增加 `--guard-limit` 和 `delivery` 实验组。程序重用已有的 dev、validation、test 划分，分别用作 Proposal、Guard、Final。默认维护间隔保持 10。小规模运行可由三组 limit 参数控制。v1 报告可读，v2 需要新输出目录，因为注册摘要、配对集合和工件绑定已变化。[服务器运行说明](universal-memory-harness.md) · [本地验收报告](umh_architecture_upgrade_report.md)

逻辑版本的 `native_ref` 记录原生工作区身份、配置哈希和索引关联。旧逻辑版本保留读取兼容。持久工作区由每次运行的 `native-cache` 管理。OpenViking 的快照是保留并重新打开实验资源子树，索引关联标识符用于绑定运行状态。
