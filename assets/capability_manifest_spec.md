# Capability Manifest

每项能力记录 `status`、`api`、`source`、`constraints` 和 `verification`。标识包含系统名、集成版本和适用的 SDK 版本。运行入口保存发现时和运行后的两份清单。

| 状态 | 使用条件 |
| --- | --- |
| `unverified` | 本地配置或运行时接口检查发现候选能力，当前适配器实例还需要验证 |
| `supported` | 实际调用返回可验证的状态变化、检索边界或持久状态 |
| `unsupported` | 当前适配范围缺少原生映射，或运行时缺少接口 |

声明覆盖 storage、retrieval、ranking、observability、content、structural、system、versioning、isolation、transaction 和 async。系统操作候选受清单与已注册参数值域约束，实际执行并产生回执后才能进入未知实验结果的 Guard。结构操作保留 `LINK`、`UNLINK`、`SPLIT`、`MERGE` 枚举及 U/R/P 层级。

| 能力 | ReasoningBank | ExpeL | Mem0 OSS | OpenViking Context |
| --- | --- | --- | --- | --- |
| 管理存储 | 版本化策略库、向量缓存 | 规则库、只追加轨迹池 | Qdrant、SQLite 历史库 | 资源子树、原生索引 |
| 检索与排序 | 余弦或已有原生词项检索顺序 | 规则权重及成功示例检索 | `Memory.search` 返回序 | `find` 返回序 |
| 内容操作 | ADD、UPDATE、DELETE | ADD、EDIT 映射 UPDATE | ADD、UPDATE、DELETE | create、replace、rm |
| 系统操作 | `recall_strategy` | `demonstration_top_n` | `threshold` | `score_threshold` |
| 独立版本 | 逻辑记录 | 逻辑规则和轨迹引用 | 持久工作区，复制已关闭的 SQLite/Qdrant | 持久子树，候选初次写入建索引 |
| 恢复 | 逻辑版本 | 逻辑版本 | 重开工作区并回读 | 重开子树并回读 |
| SDK/服务级快照 | 不支持 | 不支持 | 不支持 | 当前适配未启用 |
| 特定索引就绪 | 检索时使用缓存 | 检索时使用缓存 | 本地同步写入 | 原生 write/batch_write 等待并检查队列错误 |

SDK 入口用运行时属性或参数签名发现。进程内后端由适配器声明边界，再由读写和探针验证。某次实验未尝试的能力会保留为 `unverified`。OpenViking 索引内部和 Mem0 内部候选生成仍有观测边界。 [Mem0 OSS API](https://github.com/mem0ai/mem0/blob/main/skills/mem0/client/python.md) · [OpenViking 文件接口](https://docs.openviking.ai/en/api/03-filesystem)
