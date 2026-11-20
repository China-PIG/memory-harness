# Memory Harness 项目代码框架设计

本文是后续编码的设计基线，包含模块职责、数据模型、扩展接口、两个入口的调用流程和验收要求。代码片段为拟实现的接口骨架，不表示这些模块已经存在或完成接入。

## 1. 依据与两个入口的边界

研究流程依据 [Memory Harness 离线重放设计框架](./memory-harness-framework.md)，状态与操作语义依据 [Memory 操作空间定义](./memory_operation_space_latest.md)。沿用 Python 3.11+ 和现有统一记忆模型。

本设计与研究框架保持一致：**入口一由 Memory Operation Agent 根据既有提示词决定 NOOP 或操作，并调用任务 Agent 获取观察或配对反馈；入口二重放原系统和修改后系统到上下文交付边界，不调用任务 Agent。** 入口二比较记忆处理轨迹 `L₀ / L₁` 并产生阶段反馈；入口一比较实际任务执行轨迹 `T₀ / T₁`。冻结后的系统版本通过框架第五部分的正常运行对照评估，复用任务运行和比较接口，但不借用入口一的临时记忆注入流程。

| 对比项 | 入口一：检索后干预 | 入口二：阶段修改与检索重放 |
| --- | --- | --- |
| 起点 | 一次真实检索、实际交付的记忆、原始排名及决策前状态 | 待修改阶段之前的历史、存储、索引或候选快照 |
| 修改对象 | 本次交付的记忆视图，或上下文交付策略 | 写入提取、存储组织更新、索引、召回、排序中的指定阶段 |
| 固定项 | 原检索起点、任务、模型、初始业务状态、预算与评分规则 | 目标阶段的上游输入、查询、返回条数、上下文交付策略与预算 |
| 执行终点 | Agent API 调用、轨迹及任务结果 | 最终 Agent 输入边界的上下文捕获与预期核验 |
| 必须依赖 | Agent API、可恢复的离线任务环境 | 可重放的阶段实现、上下文构建和捕获能力 |
| 不必依赖 | 完整历史或全阶段重放能力 | Agent API 地址、Agent SDK、任务生成模型凭据、任务执行环境 |
| 主要输出 | 操作决策、实际记忆变化、任务轨迹与 TaskFeedback；NOOP 单独记录观察反馈 | 配对记忆处理轨迹、最终上下文、预期核验及 DeliveryFeedback |
| 能支持的结论 | 此次记忆交付如何影响任务 Agent 的行为 | 修改是否使预期证据经过检索和交付进入上下文 |

“实际进入 Agent 上下文”在入口二指：运行与入口一共用的真实上下文构建链路，在全部过滤、排序、拼接、压缩和截断之后，捕获交给 Agent 的最终输入对象。它不表示 API 已发送或模型已读取，记录中必须明确 `agent_api_called=false`。

这里的 agent_api_called 专指任务 Agent 调用；操作决策或记忆提取模型若被调用，按独立角色记录，不能用这个标识隐去其调用与成本。

只生成一份单独的预览 Prompt，不足以证明最终输入符合预期。远程 Agent 若还会执行不可观测的二次拼接或截断，只能核验本地交付边界，远程最终上下文应标记未知。

## 2. 总体结构与依赖方向

```mermaid
flowchart TD
    S[真实检索及实际交付快照] --> D[Memory Operation Agent 决策]
    D -->|NOOP| C[共用上下文构建链路]
    D -->|操作| V[独立 M0/M1 视图与核验]
    V --> C[共用上下文构建链路]
    H[历史或阶段快照] --> P[入口二：替换目标阶段]
    P --> Q[重新执行下游阶段与检索]
    Q --> C
    C --> B[最终 Agent 输入边界捕获]
    B --> E[入口二：比较 L0/L1 并输出 DeliveryFeedback]
    B --> A[入口一：Agent API]
    A --> T[任务轨迹与 TaskFeedback]
    E --> F[开发反馈与候选策略修订]
    T --> F
```

依赖方向为：

```text
入口编排 → 领域对象与接口 ← 具体后端 / Agent API / 任务环境适配
                   ↑
             上下文与核验组件
```

设计约束：

1. 领域模型不导入 Memory 产品、模型 SDK 或实验数据集。
2. 两个入口共用上下文管线，但分别编排；入口二构造函数不接受 AgentClient。
3. 存储操作、检索、阶段替换、Agent 执行分别声明能力，不组成一个万能 Adapter。
4. 通过构造函数注入实现；配置中的策略名称只在组装层解析，不在核心循环中按产品名分支。
5. 核心流程使用同步接口，流式事件通过回调采集。以后若确有并发需要，在外层增加调度器，不同时维护两套核心流程。
6. 快照和分支只服务于实验隔离，使用临时目录、专用命名空间或原生备份能力，不新增通用快照管理平台。
7. ProposalPolicy 保持为同步抽象接口，允许其实现执行模型调用；接口本身不意味着纯函数。操作决策模型与任务 Agent 分别配置、观测和记账，可以显式复用同一服务或底层传输，不依赖必须使用不同模型或不同密钥来实现职责分离。

## 3. 建议目录

以下为目标结构，按实现阶段逐步增加文件，无需一次性创建空模块。

```text
memory_harness/
├── __init__.py
├── core.py               # 现有 M=(U,R,P)、操作、标签、原生 Adapter 契约
├── records.py            # 检索/决策快照、L/T 轨迹、两类反馈与报告
├── ports.py              # 视图编辑、上下文、阶段、隔离、核验接口
├── view.py               # 检索视图编辑、差异计算、结构一致性检查
├── context.py            # 共用上下文管线和最终输入捕获
├── stages.py             # 阶段串联、替换校验、阶段观察记录
├── post_retrieval.py     # 入口一编排
├── stage_replay.py       # 入口二编排；不导入 Agent API 实现
├── agents.py             # AgentClient 契约、HTTP / 现有运行器适配
├── checks.py             # 上下文核验、标签证据、阶段定位、两类轨迹比较
├── policies.py           # 规则/模型决策、输出校验、提案编译、阶段提案
├── prompts.py            # 提示词渲染、人工假设与轻量策略版本修订
├── evaluation.py         # 正常系统对照、数据划分检查、配对聚合与波动
├── adapters.py           # 保留现有两个 Memory 后端适配器
├── experiment.py         # 保留原实验入口，逐步委托给新编排
└── cli.py                # 配置解析、实现组装和两入口命令
tests/
├── test_core.py          # 保留现有测试
├── test_adapters.py      # 保留真实后端读写验证
├── test_context.py      # 最终上下文捕获与断言
├── test_post_retrieval.py
├── test_stage_replay.py
├── test_feedback.py      # 单次观察、配对反馈、策略更新边界
├── test_policies.py      # 决策失败、提案编译、人工假设与版本隔离
└── test_system_evaluation.py
```

现有 [统一核心](../memory_harness/core.py)、[后端适配器](../memory_harness/adapters.py)、[实验入口](../memory_harness/experiment.py)保留原导入位置。后端实现增多后，再将适配器迁入子包，并在原位置重新导出兼容名称。若形成子包，届时同步调整 [包发现配置](../pyproject.toml)，不能只移动文件。

## 4. 核心数据模型

### 4.1 复用记忆状态，补足实验边界

继续使用现有记忆单元、关系、组织、操作及标签定义：

- 单元为六元组：稳定标识、内容、适用条件、有效性、来源、评价。
- R 为语义关系；P 为粒度、组成、分组、层级和组织顺序。
- 未知或未映射字段保持缺失；显式空值保持 `None`，原生信息放入 `native`。
- 检索排名属于检索记录，不根据 U 的遍历顺序推断，也不自动解释为语义依赖。
- 检索返回状态范围为 `retrieved_view`，入口一的 M₀ 范围为 `delivered_view`，入口二存储状态范围为 `store_snapshot`。语义标签必须注明比较范围，不能从交付视图推断整个记忆库的信息变化。
- `frozen=True` 不会冻结内部字典；分支边界必须深拷贝，或使用真正不可变的内部结构。

### 4.2 查询、命中与上下文

| 对象 | 必要字段 | 契约 |
| --- | --- | --- |
| Query | id、text、as_of、filters | 查询时间与过滤条件进入复现配置；未知时间不推断为当前时间 |
| RetrievalHit | hit_id、unit_ids、rank、score、native | hit_id 标识一次命中；保留重复命中，允许一条命中映射多个单元 |
| RetrievalSnapshot | query、view、hits、top_n、source_ref | view 表示检索返回记忆，保留原始命中载荷和顺序；不代表这些字段全部交付 |
| DecisionSnapshot | retrieval、memory、original_observation、context_seed | memory 为实际交付记忆的 M₀；与完整命中分开，通过最终载荷和可见性映射取得 |
| ContextSeed | 固定消息前缀、记忆插入位置、工具定义、上下文限制、原交付载荷 | 不仅保存记忆文本，还要保存预算和插入位置所依赖的上下文 |
| ContextPolicy | id、version、parameters | 固定格式、顺序、压缩及截断策略；不携带 API 凭据 |
| PreparedContext | messages、tools、payload、spans、truncations、policy_ref | 预算处理完成后的最终输入；payload 是适配层规范化后的实际交付对象 |
| ContextObservation | prepared、point、agent_api_called、boundary_verified | 区分本地输入边界和实际发送的模型请求 |
| ContextSpan | subject_refs、message_index、start、end | 指向最终消息中的实际范围；引用可对应单元、关系、条件或证据 |

所有持久化内容应可转换为 JSON；API 凭据与运行中的连接对象不进入报告。`native` 仅作为原生保真信息，不替代上述显式契约。

关键类型骨架如下，其他类型按照表中字段实现。以下类型名均为拟新增契约。

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .core import MemoryState


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    as_of: str | None
    filters: dict[str, object]


@dataclass(frozen=True)
class RetrievalHit:
    hit_id: str
    unit_ids: tuple[str, ...]
    rank: int
    score: float | None
    native: dict[str, object]


@dataclass(frozen=True)
class RetrievalSnapshot:
    query: Query
    view: MemoryState
    hits: tuple[RetrievalHit, ...]
    top_n: int
    source_ref: str


@dataclass(frozen=True)
class DecisionSnapshot:
    retrieval: RetrievalSnapshot
    memory: MemoryState
    original_observation: ContextObservation
    context_seed: ContextSeed


@dataclass(frozen=True)
class ContextObservation:
    prepared: PreparedContext
    point: Literal["agent_input_boundary", "model_request"]
    agent_api_called: bool
    boundary_verified: Literal["verified", "unknown"]


@dataclass(frozen=True)
class CheckResult:
    expectation_id: str
    status: Literal["pass", "fail", "unknown", "not_applicable"]
    observed_refs: tuple[str, ...]
    detail: str
```

`PreparedContext` 等前向引用类型需要在实现时补齐；这些片段是契约说明，不是可直接运行的完整应用。

入口一以 `DecisionSnapshot.memory` 为编辑起点。映射不能把截断前的完整字段或召回但未交付的单元补入 M₀；无法可靠映射的语义字段保留未知与原始表达。若提案显式补入额外证据，需要记录来源和实际差异。NOOP 通过原始载荷核对转换是否改变输入。

### 4.3 轨迹、决策与反馈

| 对象 | 必要内容 | 契约 |
| --- | --- | --- |
| MemoryTrace | trace_id、task_id、query_id、retrieval_event_id、system_ref、checkpoint_ref、stage_records、context_observation | 记忆处理轨迹 L；缺失阶段显式标为不可观测，不伪造中间输出 |
| TaskTrace | trace_id、run_id、pair_key、task_id、memory_trace_refs、模型输入事件、工具事件、结果、UsageMetrics | 实际任务执行轨迹 T；关联每次检索的 L，不以记忆处理轨迹代替任务执行 |
| DecisionRecord | decision_inputs、information_cutoff、policy_ref、prompt_ref、decision、decision_observation_ref、raw_proposal_ref、compiled_plan_ref、must_preserve、hypothesis_refs、rule_refs、split_ref | 记录实际渲染的假设/规则及必须保留的信息；NOOP 也具备这些字段，不回填未来轨迹 |
| DeliveryFeedback | comparison_id、trace_refs、baseline_reproduced、stage_effect_status、stage_effect_checks、alignment、checks、unexpected_changes、limitations、task_effect | 逐组预期检查与 A/B 差异；task_effect 固定为 not_evaluated |
| TaskFeedback | pair_key、run_refs、status、scores、result_change、trajectory_change、trajectory_diff、cost_change、quality_change、efficiency_change、exposure、attribution_status、outcome、limitations | 变化、评分方向与归因分开；值域和判定规则见第 9.4 节 |
| LearningRecord | subject_ref、decision_ref、actual_delta_ref、task_feedback_ref、delivery_feedback_ref、split_ref、policy_ref、hypothesis_refs、rule_refs | 两类反馈按来源关联，允许缺失，不能相互代填；split_ref 指向固定划分与成员 |

`subject_ref` 可以指向一次操作决策或一个阶段修改提案。单独 NOOP 的 TaskFeedback 为 single_run，保留任务得分，组间变化和相对收益为未知。未暴露时仍保留已测得的结果、轨迹与成本差异，但不将其归因于该记忆干预；缺失值不写成零收益。hypothesis_refs 表示提供给策略的假设，不证明模型确实依赖了这些假设。

`ContextExpectation` 复用为证据要求：记录应保留的事实、条件、有效期、关系与位置，依据可以来自入口一的配对反馈或独立阶段问题。不能把 M₁ 的文本相等作为普遍成功标准；多种表示可满足同一要求。要求的触发条件和未知状态也应进入报告。

### 4.4 调用成本与可比较执行配置

```python
@dataclass(frozen=True)
class UsageMetrics:
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    model_calls: int | None
    tool_calls: int | None
    tool_calls_by_name: dict[str, int] | None
    tool_errors: int | None
    model_retries: int | None
    tool_retries: int | None
    wall_clock_ms: float | None
    coverage: Literal["complete", "partial", "unavailable"]
    source_refs: tuple[str, ...]


@dataclass(frozen=True)
class ExecutionConfig:
    model_id: str
    model_version: str | None
    generation_parameters: dict[str, object]
    seed: int | None
    budget: ExecutionBudget
    tool_schema_ref: str
    adapter_version: str
```

ExecutionBudget 显式定义上下文 token、输出 token、模型请求、工具调用和耗时上限，未限制的项使用 None。generation_parameters 按适配器校验并展开实际默认值，至少记录 temperature 等实际采用的采样参数；模型版本无法获知时标为未知，不伪造固定版本。

同一配对共享一份不可变的任务 Agent ExecutionConfig；只由预定种子方案派生各次调用配置，并在执行前核对模型、采样、工具与预算。另存服务实际接受的配置及 seed 是否支持，不能因 seed 相同就声称运行必然确定。操作决策模型使用独立的配置绑定，不能覆盖任务 Agent 配置。

AgentRunResult、TaskTrace 和决策观测复用 UsageMetrics。model_calls 按实际发出的请求计数并含重试，model_retries 是其中的追加尝试数，不能再次加到请求总量；tool_calls 按实际工具执行事件计数。tokens 优先记录服务提供的各次调用用量，重试成本也保留；估算值必须注明估算方法，不能冒充实测。完整观测下未调用工具可记 0，未观测或观测不全的计数不能默认补 0。

total_tokens 优先保留服务原始口径；仅在 input/output 完整且口径明确时允许推导并注明。缓存、推理等细项若属于已有 token 项的子集，不重复相加；服务不提供的拆分保持未知。

实验报告用 CostBreakdown 分别保存 decision、task、memory_pipeline 和 evaluation 的用量与调用引用。同一决策被多次任务运行复用时，其成本在实验总账只计一次；若计算每任务摊销值，另报摊销规则。端到端耗时单独测量，不把可能重叠的组件耗时直接相加。

CostDelta 是逐指标 MetricDelta 的集合。MetricDelta 包含 before、after、`delta=after-before`、unit、status（observed/unknown/not_applicable）和来源；相对变化仅在基线非零且两侧口径相同时计算。tokens、工具次数和耗时分别报告，不用一个自由文本 cost_change 或未经声明的加权和代替。

## 5. 记忆访问与视图操作接口

### 5.1 原生 Memory Adapter

保留现有 `read_state()`、`capabilities()`、`apply_operation()` 契约。其职责是实际后端读写、映射、能力说明、修改后读回，不承载 Agent 运行逻辑。

现有两个后端仅支持其已实现的 U 级 ADD、UPDATE、DELETE，不因新设计自动获得关系操作、复合操作、索引重放或阶段替换能力。

### 5.2 检索视图编辑器

入口一通常无需修改原始库，编辑隔离的命中视图即可。用独立接口承载该能力：

```python
from typing import Protocol

from .core import Capability, Operation


class ViewEditor(Protocol):
    def capabilities(self) -> tuple[Capability, ...]: ...

    def apply(
        self,
        snapshot: DecisionSnapshot,
        operation: Operation,
    ) -> ViewEditResult: ...
```

`ViewEditResult` 包含 `status`、实际 `before/after`、`delta`、四项标签、来源依据、标识映射、结构核验结果和错误详情。操作失败时不能返回一个被当作成功使用的半成品视图。

操作契约：

| 操作 | 必须明确的参数与检查 |
| --- | --- |
| ADD | 新标识、字段、来源、交付位置；交付位置不伪装为原检索排名 |
| DELETE | 目标标识、相关 R/P 处理方式；检查视图内其他记忆是否仍表达同一证据 |
| UPDATE | 目标字段补丁；未指定字段保留，移除字段与写入空值显式区分 |
| LINK / UNLINK | 关联作用域为 R 或 P、两端标识、关联类型及属性 |
| SPLIT | 新单元、旧到新标识映射、关系和组织归属的处理方案 |
| MERGE | 被合并单元、新单元、来源汇总、关系重定向与组织归属方案 |

SPLIT/MERGE 的替换内容由提案提供，编辑器不隐式调用模型生成文本。不自动宣称无损拆分或合并；事实、条件、时间、例外或来源是否保留，由核验与语义证据另行判断。悬空引用默认拒绝，不能默默删除相关关系。

成功的修改必须存在真实差异。无变化请求返回明确的 `unchanged` 原因，不冒充 APPLIED。READ/NOOP 不构造为修改操作，也不伪造修改标签。

Operation、Attribute 按实际差异核验；Semantic Change、Conflict 依据独立语义证据判定，默认 Undetermined。原生时间戳变化等副作用单独记录。

只替换格式、预算分配或交付顺序时，记录 `ContextPolicyChange`；若 U/R/P 未变，不能为了补齐标签虚构一项 Memory 修改。此时可以有 `ΔContext` 而没有 `ΔM`。

### 5.3 提案编译与执行前校验

```python
class ProposalCompiler(Protocol):
    def compile(
        self,
        proposal: OperationProposal,
        *,
        snapshot: DecisionSnapshot,
        capabilities: tuple[Capability, ...],
    ) -> CompilationResult: ...
```

OperationProposal 是已通过输出结构校验的声明式提案，按 kind 区分 memory_operations 与 context_policy_change。前者包含有序操作参数，后者包含受支持的交付策略变更；二者不隐式互换。编译器将操作名、作用域、标识和字段参数转换为核心 Operation，形成 ExecutablePlan；多步操作保留顺序，交付变更使用独立类型。不能执行任意模型生成代码或借编译添加提案没有提出的事实。

CompilationResult 的 status 为 compiled、invalid_request 或 unsupported，附 compiled_plan、逐项诊断与原提案引用。校验包括字段与参数类型、标识存在性、能力范围、关系端点、来源和 must_preserve 约束；无法自动判断语义保持时标为 unknown，并按预先规定的执行门槛处理。多步依赖在隔离副本上依次预检，例如后一步可以引用前一步合法创建的标识。实际执行后仍要核验读回与差异。

DecisionRecord 分开保存原提案与编译计划引用，编译中的规范化有明确记录。非法或不支持的提案在执行前拒绝，不创建任务干预分支、不转成 NOOP，也不静默跳过无效操作。组合修改即使内部使用多个基础操作，仍保留原复合操作意图及实际分类，不能只按底层 API 名称贴标签。

NOOP 的 raw_proposal_ref 与 compiled_plan_ref 均为空；决策或编译失败只填写实际存在的引用和诊断，不为了字段齐全补造操作计划。

## 6. 两入口共用的上下文管线

### 6.1 单一构建路径

```python
class ContextPipeline(Protocol):
    def prepare(
        self,
        *,
        snapshot: RetrievalSnapshot,
        view: MemoryState,
        seed: ContextSeed,
        policy: ContextPolicy,
    ) -> PreparedContext: ...


class ContextVerifier(Protocol):
    def verify(
        self,
        observation: ContextObservation,
        expectations: tuple[ContextExpectation, ...],
    ) -> tuple[CheckResult, ...]: ...
```

`prepare()` 依次执行原系统实际使用的映射、格式化、消息插入、预算控制、压缩/截断和输入规范化。最终捕获点必须位于这些变换之后；`spans` 和截断记录也以最终文本为准。

`view` 是本次要求交付的记忆：入口一传入原样 M₀ 或核验后的 M₁，入口二传入重放检索产生的视图。`snapshot` 用于保留检索来源与排名，不得在编辑后偷偷从原始命中补回已删除或未交付的内容。上下文管线需保留原格式的还原能力，不能因统一表示而重复摘要或重新引入原本不可见的字段。

入口一把返回对象交给 AgentClient；入口二捕获同一个边界对象后直接结束。不再维护一套“入口二专用简化 Prompt 构造器”。规范化过程不创建 API 客户端，也不读取任务 Agent 凭据。

NOOP 使用原交付策略和原始顺序；有原始交付载荷时核对消息内容、位置和截断行为是否一致。无法重现原始交付时报告基线差异，不能把重新格式化后的内容称为原样对照。

### 6.2 上下文核验

`ContextExpectation` 使用 `id`、`kind`、`parameters`、`required`、`applicability` 和 `basis` 表达预期。`kind` 由检查器注册表解析，每种检查器验证自己的参数结构；不使用任意表达式或 `eval`。适用条件有明确依据且未触发时返回 not_applicable；缺少判断适用性的信息时返回 unknown，不能通过宣布不适用跳过失败检查。

内置检查器至少覆盖：

| kind | 检查内容 |
| --- | --- |
| evidence_present / evidence_absent | 特定证据是否在最终上下文中可见或仍被其他条目表达 |
| field_visible | 内容、条件、有效时间、来源等要求是否保留 |
| relative_order | 指定证据在最终消息中的相对位置 |
| relation_visible | 依赖等语义关系是否实际呈现，而非仅存在后台 R 中 |
| budget_respected | 最终完整输入是否满足约定预算 |
| baseline_preserved | NOOP 是否复现原始交付 |

检查依据是最终载荷内容，单元 ID 命中和 `spans` 仅提供定位帮助。精确文本检查可以确定字符串是否存在；若要判断摘要是否保留语义，需要显式语义检查器或人工证据，不能把字符串未匹配直接解释为事实缺失。

断言未通过返回 fail；证据不足、远程边界不可观测或检查器无法判断返回 unknown。适用的必需断言全部 pass 才报告 `alignment=pass`；任一必需断言 fail 则为 fail，有必需断言或其适用性 unknown 则为 unknown。没有声明必需预期或所有必需预期明确不适用时，记录 not_applicable。其他检查结果仍逐项保留。

## 7. 入口一：Agent API 与任务对照

### 7.1 对外调用契约

```python
from collections.abc import Callable, Sequence


class AgentClient(Protocol):
    def capabilities(self) -> AgentCapabilities: ...

    def run(
        self,
        request: AgentRunRequest,
        *,
        on_event: Callable[[AgentEvent], None],
    ) -> AgentRunResult: ...


class EnvironmentFactory(Protocol):
    def open(self, snapshot: TaskSnapshot) -> EnvironmentSession: ...
```

| 对象 | 必要内容 |
| --- | --- |
| AgentRunRequest | run_id、pair_key、condition_id、task、PreparedContext、环境会话绑定、ExecutionConfig |
| AgentCapabilities | 是否支持恢复决策点、环境隔离、工具事件、实际模型输入观测 |
| AgentEvent | run_id、递增 sequence、type、时间、按事件类型校验的 payload |
| AgentRunResult | 状态、实际输入观测、工具轨迹、最终回答与业务状态、错误、UsageMetrics、实际接受的配置 |

事件类型至少包含 `context_accepted`、`model_input`、`tool_call`、`tool_result`、`completed`、`failed`。后续多轮调用也要采集，不能只捕获第一条模型请求。

初始提供两种适配方式：

- `ExistingRunnerAgentClient`：复用现有实验运行器、模型传输与轨迹能力。
- `HttpAgentClient`：调用外部 Agent 服务，由该适配器映射服务自己的端点、认证和返回格式。

HTTP 最小契约可采用同步 `POST /runs`，请求与返回分别映射上述对象；流式服务转换为相同事件回调。这是拟定的 Harness 适配契约，不假定第三方服务已提供该路由，也不要求本项目开发 Agent 服务端。

配置包含 endpoint、认证环境变量名称、timeout 和允许的协议能力。凭据仅在 AgentClient 内解析，不写入报告，不通过修改全局环境变量影响其他实验。API 超时不自动视为任务失败；任务调用具有副作用时，不盲目重试。服务若支持以 run_id 去重，可显式启用对应重试策略。

API 仅返回最终答案、无法暴露模型输入或工具轨迹时，应降低相应观测等级，不能补造轨迹。若服务在收到 PreparedContext 后又改写上下文，需要从服务侧采集 `model_input`；本地 `context_accepted` 不能代替该证据。

### 7.2 入口一编排

```python
class PostRetrievalHarness:
    def __init__(
        self,
        *,
        editor: ViewEditor,
        policy: ProposalPolicy,
        compiler: ProposalCompiler,
        contexts: ContextPipeline,
        verifier: ContextVerifier,
        agent: AgentClient,
        environments: EnvironmentFactory,
        evaluator: RunEvaluator,
    ): ...

    def run(self, request: InterventionRequest) -> InterventionReport: ...
```

`InterventionRequest` 包含 DecisionSnapshot、任务决策点快照、上下文预期、固定的 PolicyArtifact 引用、任务 ExecutionConfig、RepeatPlan 和 TaskCriteria。默认由 ProposalPolicy 决定 NOOP 或操作；人工给定操作用于显式声明的受控实验，也通过相同决策和编译契约进入。策略实现由构造函数注入，request 中的版本引用必须与该实现加载的快照一致，不能被每次调用静默覆盖。条件之间始终从同一个 M₀ 开始；同一条件内部多步操作显式声明顺序并逐步记录差异。

执行顺序：

1. 检查检索与实际交付快照、映射保真、能力和环境恢复条件；固定策略快照、ExecutionConfig、RepeatPlan 与评分标准，验证 A/B 可比较条件。
2. 用当时允许的信息构造 DecisionContext，调用 ProposalPolicy，记录提示词、模型请求、策略版本、依据及 DecisionResult。决策失败保留 policy_error 并停止本次决策实验，不伪造 NOOP。
3. 决策为 NOOP 时，按原样 M₀ 正常运行任务，采集 TaskTrace，独立评分后输出 single_run 观察反馈；不强行创建干预组，也不推断 NOOP 优于操作。
4. 决策为操作时，先编译并预检提案，再创建 NOOP 对照和干预分支；从 M₀ 的独立副本执行、核验 M₁，通过共用上下文管线构造各组输入。编译失败不运行无效干预。
5. 各组分别从同一个 TaskSnapshot 打开新的 EnvironmentSession 并调用 AgentClient；采集实际模型输入，确认关键决策前是否暴露干预。
6. 两组工具动作分叉后，由各自环境根据实际动作返回反馈，不复用原轨迹的后续反馈。
7. 用 compare_task_runs 比较实际 TaskTrace 与独立评分，传入 ExposureAssessment 及条件核验，分别输出实测变化和可归因结论。
8. 报告携带 LearningRecord，交给离线消费层。默认重复固定本次决策与提案；若研究操作策略本身的随机性，显式使用 decision_mode=redraw 并逐次记录决策，不能与固定操作效果混合汇总。策略版本始终固定，不在组间或重复中静默更新。

TaskSnapshot 包括关键决策前的业务状态和必要的会话前缀。无决策点恢复能力时，只能按明确声明的“从任务起点重新执行”模式运行，不能伪称从相同决策点继续。

若任务后续会再次检索，应显式固定后续检索策略并为各分支提供隔离状态，逐次记录新的上下文；本次干预默认只作用于指定检索事件。

GT Change、Result Change、Trajectory Change 分别记录。GT 由独立任务契约决定；任务没有工具调用也可能正常完成，不以工具列表非空作为通用可比性条件。干预未暴露时，不据此宣称该记忆对 Agent 无影响。

## 8. 入口二：阶段替换与检索重放

### 8.1 阶段划分与合法起点

框架的前四个功能阶段映射为五个可替换代码阶段：召回和排序拆开。入口二显式替换其中一个或多个阶段；上下文交付是共用的固定终点，不是 StagePatch 目标。仅修改交付的研究使用入口一的 ContextPolicyChange。

| 可替换阶段 | 单阶段比较前必须固定的输入 | 修改后必须继续执行 |
| --- | --- | --- |
| extract | 写入前存储、当时可用的有序历史事件 | organize → index → recall → rank → context |
| organize | 更新前存储、已固定的写入事件 | index → recall → rank → context |
| index | 查询时完整存储快照，包括未命中单元 | recall → rank → context |
| recall | 完整存储、匹配版本的索引、查询 | rank → context |
| rank | 同一候选集及候选内容、查询、top_n | context |

context 步骤固定 top_n、上下文前缀、预算和交付策略，在输入边界捕获后结束，不接受策略替换。只改排序的比较固定候选；只改召回时排序策略保持不变；只改索引时不能暗中修改存储。组合实验中，固定的是共同起点及未修改的策略，不强求上游修改后产生的下游输入仍与原系统相同。

### 8.2 有类型的阶段接口

```python
class Extractor(Protocol):
    def extract(self, source: HistoryInput) -> WriteBatch: ...


class Organizer(Protocol):
    def organize(self, source: UpdateInput) -> StoreSnapshot: ...


class IndexBuilder(Protocol):
    def build(self, store: StoreSnapshot) -> IndexSnapshot: ...


class Retriever(Protocol):
    def recall(self, source: RecallInput) -> CandidateBatch: ...


class Ranker(Protocol):
    def rank(self, source: RankInput) -> RetrievalSnapshot: ...
```

| 输入或输出类型 | 必要内容 |
| --- | --- |
| HistoryInput | 初始存储、按时间排序的历史事件、可见信息截止点 |
| WriteBatch | 提取出的写入/更新事件及来源引用；不等同于最终存储 |
| UpdateInput | 更新前存储与固定的 WriteBatch |
| StoreSnapshot | 统一完整状态、原生隔离存储引用、版本标识 |
| IndexSnapshot | 原生索引引用、来源存储版本、索引策略标识 |
| RecallInput | 查询、完整存储与匹配索引、召回参数 |
| CandidateBatch | 候选标识、实际内容/版本、分数及来源存储/索引引用 |
| RankInput | 查询、完整且固定的候选批次、top_n |

这些类型分别约束各阶段，避免让所有阶段读写一个无边界的大字典。阶段策略有 id、version、parameters；阶段输出记录真实读回结果，而不是仅记录预期值。

阶段可在隔离的原生存储中产生副作用，必须通过 Workspace 绑定的实现执行，不允许持有原业务库的可写句柄。存储和索引版本必须匹配，过期索引引用不能静默复用。

原系统若把若干阶段合并，接入时声明 `fused_stages`。无法独立替换的阶段返回 unsupported，不用一次整体 search 冒充分别验证召回、排序或索引。只提供最终命中日志时，可以支持入口一，但不宣称已具备入口二能力。

### 8.3 阶段计划与隔离接口

```python
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal


# context 是共用终点，不可作为阶段替换目标。
StageId = Literal["extract", "organize", "index", "recall", "rank"]


@dataclass(frozen=True)
class StagePatch:
    stage: StageId
    replacement: StrategySpec
    rationale: str
    evidence_refs: tuple[str, ...]
    expected_stage_effect: StageExpectation
    context_requirements: tuple[ContextExpectation, ...]


@dataclass(frozen=True)
class ReplayArm:
    id: str
    patches: tuple[StagePatch, ...]


@dataclass(frozen=True)
class ReplayPlan:
    arms: tuple[ReplayArm, ...]
    comparisons: tuple[ArmComparison, ...]


class WorkspaceFactory(Protocol):
    def fork(
        self,
        checkpoint: ReplayCheckpoint,
        *,
        arm_id: str,
    ) -> AbstractContextManager[ReplayWorkspace]: ...


class StagePipeline(Protocol):
    def capabilities(self) -> ReplayCapabilities: ...

    def replay(
        self,
        workspace: ReplayWorkspace,
        *,
        patches: tuple[StagePatch, ...],
    ) -> PipelineReplayResult: ...


class StageReplayHarness:
    def __init__(
        self,
        *,
        workspaces: WorkspaceFactory,
        pipeline: StagePipeline,
        contexts: ContextPipeline,
        verifier: ContextVerifier,
        comparator: MemoryTraceComparator,
    ): ...

    def run(self, request: StageReplayRequest) -> StageReplayReport: ...
```

`ReplayCheckpoint` 是标记起始阶段的联合类型，只保存该阶段需要的固定输入；例如排序起点必须包含 CandidateBatch，不能只保存原 top_n。`ReplayWorkspace` 绑定恢复后的原生资源、固定输入和该分支独立的阶段实例。

`ReplayCapabilities` 至少声明可替换阶段、合法起点、可观测输出、合并阶段和隔离能力。不具备必要输入或隔离能力时，在改动之前失败。

`StageReplayRequest` 包含共同来源的 checkpoint、ReplayPlan、ContextSeed 和固定 ContextPolicy，不包含任务 Agent 配置、任务生成参数或 API key。单阶段便捷调用会展开成 patches 为空的 baseline 和含一个 patch 的 modified；组合计划显式列出各组及需要比较的组对，不通过隐式覆盖增加修改。

ArmComparison 包含 baseline_arm、modified_arm、证据要求和该组对的预期阶段效果。计划必须有明确的原策略基线；arm_id 唯一，同组中每个阶段最多替换一次，按阶段依赖顺序执行，检查点必须早于所有待改阶段。上下游执行链重叠是组合实验的正常情况，不应因此拒绝；要拒绝的是重复替换、版本不兼容、非法输入或不支持的 fused_stages 拆分。

StageReplayReport 用 arm_reports 保存各组实际输出，用 comparisons 保存每个 ArmComparison 的 DeliveryFeedback。stage_effect_checks 逐项包含阶段、两侧输入输出引用、固定输入是否满足、pass/fail/unknown/not_applicable 与依据；stage_effect_status 只是这些检查的汇总。组对要求与 patch 要求若冲突，在执行前拒绝，不能通过覆盖某一项消除矛盾。

StagePatch 的证据引用可以关联入口一的 TaskFeedback，也可以关联独立发现的阶段问题。预期阶段效果与最终上下文要求分开，例如“当前规则进入前 n 条”和“当前规则及有效期在最终消息中可见”分别检查。规则未触发的情况记为 not_applicable，不因系统未改变就判为失败。

`PipelineReplayResult` 包含最终 RetrievalSnapshot、实际阶段输入输出引用、阶段状态和耗时。状态变化按 `ΔStore / ΔIndex / ΔCandidates / ΔRanking / ΔContext` 分别记录；阶段策略替换本身不强行标为某项 Memory Operation。StageReplayHarness 在上下文捕获后补齐该组 MemoryTrace，而不是把仅含最终命中的列表当作完整轨迹。

### 8.4 执行流程与停止点

1. 根据 checkpoint 和 ReplayPlan 检查共同起点、全部替换能力、快照版本、比较组对与上下文捕获能力。
2. 按计划创建独立 Workspace；基线不替换策略，每个干预组只应用自身声明的 patches。
3. 从合法起点执行到最终检索结果，记录实际输出。未受修改影响的上游前缀可以从共同来源的已核验不可变输出恢复；被上游修改影响的下游必须重新执行，不能混用原候选或索引。
4. 各组使用相同 ContextSeed、ContextPolicy 和预算，调用共用 ContextPipeline。
5. 在最终输入边界形成各组 L 与上下文观测，逐组核验，并对计划中每个组对调用 compare_memory_traces；输出逐阶段效果、上下文差异和意外损失。
6. 输出 DeliveryFeedback，task_effect=not_evaluated，任务评估状态为 not_run；释放临时资源，流程结束。不创建 AgentClient，不调用任务 Agent，也不生成任务执行轨迹。

Workspace 可通过原生导出/恢复、SQLite 备份或专用测试命名空间实现。A/B 不能共享可写数据库、索引或有状态策略实例。只读上游资源仅在明确不可变时共享。

“只改提取、只改排序、两者都改”可以设计为四组：A=原策略，B=提取修改，C=排序修改，D=两者修改。A/C 固定同一原候选，B/D 固定同一修改后候选；修改后候选须由真实的新提取及下游阶段产生。前缀含随机步骤时，需显式复用该条件下已核验的不可变前缀结果，或采用另行声明并重复的随机实验；不能让未记录的前缀波动冒充排序收益。

报告 A→B、A→C、A→D，并按需要比较 B→D、C→D。只跑 A 与 D 能观察组合总变化和传播路径，不能据此分别归因两项修改。即便有四组，中间变化也不自动构成普遍因果结论，仍按具体证据、查询和重复方案限定范围。

入口二不依赖任务 Agent API。若原生提取、向量索引等阶段自身需要外部服务，接入层另外声明依赖和成本；不能借此启动任务 Agent，也不能把读取预录输出宣称为验证了一项新的提取策略。

检查通过只说明在记录的查询、数据和上下文策略下，预期内容到达交付边界。它不能直接证明工具参数正确、任务成功率提升或系统具有总体收益。

### 8.5 轨迹的诊断与学习用途

入口二的处理顺序为：证据要求 → 原轨迹定位 → 阶段修改提案 → 配对重放 → 阶段反馈。证据要求描述事实、条件、有效期、关系或位置，不要求 C₁ 与入口一的 M₁ 逐字相等。

诊断组件按证据及其适用条件追踪各阶段，支持一份证据分散在多个单元中。它输出候选阶段与引用，不直接从某次任务成功归因。仅有查询、候选和上下文时，不能据此确认提取或存储更新问题；缺少的历史和写入观测明确列出。

比较器检查目标阶段输出是否发生预期变化，以及这些变化是否传递到 C₁，同时记录 B 新引入的内容缺失、错误条件或范围变化。只有 ID 或分数变化不足以证明证据交付改善；缺少语义依据时返回 unknown。原运行上下文或阶段记录缺失时，baseline_reproduced 不能默认为 true。

多次检索按原记录的 retrieval_event_id 和查询分别重放。入口二可验证这些固定查询下的交付变化，但不能证明新系统运行时仍产生同样的后续查询；完整查询和工具路径由第 13 节正常运行对照观察。

DeliveryFeedback 可供开发期提案修订使用，通过时形成候选系统版本；是否带来任务收益由独立任务执行反馈验证。入口二的核验通过率不得写入任务奖励或替代任务正确率。

## 9. 调用示例与报告

以下为目标 API 用法，变量由组装层提供，不是当前可运行命令。

### 9.1 入口一

```python
entry_one = PostRetrievalHarness(
    editor=view_editor,
    policy=memory_operation_policy,
    compiler=proposal_compiler,
    contexts=context_pipeline,
    verifier=context_verifier,
    agent=http_agent_client,
    environments=environment_factory,
    evaluator=task_evaluator,
)
report = entry_one.run(intervention_request)
```

请求可以表示：“使用既有提示词检查实际交付的记忆并判断是否操作。” 若策略选择 NOOP，则运行原样任务并记录观察结果；若策略提出删除旧版规则，则从同一 M₀ 创建 NOOP 与干预分支，检查实际暴露，再比较首次写入参数与最终任务结果。受控实验也可以通过固定决策策略复现该提案。

报告至少包含：任务与检索标识、决策及提示词/策略引用、实际前后状态、操作标签及证据、上下文观测、干预暴露状态、TaskTrace、TaskFeedback、成本和 LearningRecord。NOOP 没有实际修改时不生成修改标签；single_run 不生成相对收益。调用失败与不可比原因单独记录，不把异常转换为任务失败。

### 9.2 入口二

```python
entry_two = StageReplayHarness(
    workspaces=workspace_factory,
    pipeline=stage_pipeline,
    contexts=context_pipeline,
    verifier=context_verifier,
    comparator=memory_trace_comparator,
)
report = entry_two.run(stage_replay_request)
```

请求可以表示：“固定原候选集和 top_n=5，只修改排序策略，要求当前有效规则进入最终上下文，生效日期和适用条件未被截断。” 候选集中没有该证据时，排序实验应如实失败，不能偷偷补召回。

以下是单阶段、单个比较组对的结果投影；多组报告保留全部 arm_reports 与 comparisons：

```json
{
  "entry": "stage_replay",
  "changed_stages": ["rank"],
  "agent_api_called": false,
  "observation_point": "agent_input_boundary",
  "baseline_reproduced": true,
  "memory_trace_refs": {"baseline": "L0", "modified": "L1"},
  "delivery_feedback": {
    "stage_effect_status": "pass",
    "alignment": "pass",
    "checks": [
      {"id": "current_rule_visible", "status": "pass"},
      {"id": "validity_visible", "status": "pass"},
      {"id": "condition_visible", "status": "pass"}
    ],
    "unexpected_changes": [],
    "task_effect": "not_evaluated"
  },
  "task_evaluation": {"status": "not_run"}
}
```

实际报告另含 A/B 的策略版本、阶段输入输出、命中列表、最终上下文和每项检查证据。入口二不填写虚构的 Result Change、Trajectory Change 或任务准确率；未运行任务与运行后没有变化是不同状态。

### 9.3 两类轨迹比较接口

```python
class MemoryTraceComparator(Protocol):
    def compare_memory_traces(
        self,
        baseline: MemoryTrace,
        modified: MemoryTrace,
        *,
        requirements: tuple[ContextExpectation, ...],
        expected_stage_effects: tuple[StageExpectation, ...],
    ) -> DeliveryFeedback: ...


class RunEvaluator(Protocol):
    def observe(
        self,
        trace: TaskTrace,
        *,
        criteria: TaskCriteria,
    ) -> TaskFeedback: ...

    def compare_task_runs(
        self,
        baseline: TaskTrace,
        modified: TaskTrace,
        *,
        criteria: TaskCriteria,
        condition: ComparisonCondition,
    ) -> TaskFeedback: ...
```

compare_memory_traces 保留各组检查结果、可观测阶段、预期传递及副作用，返回 DeliveryFeedback。observe 为单次实际任务提供评分与观察，compare_task_runs 为可比的实际任务配对提供 TaskFeedback，不能因输入缺失退化成字符串相似度比较。

TaskCriteria 显式指定独立任务评分、结果与轨迹比较规则及成本指标。若要输出“更好”，应依据任务正确性、必要执行要求和约定成本标准；仅轨迹不同不等于改善。两个比较接口都保留不可比或未知原因。

### 9.4 变化、改善与归因的值域

```python
FeedbackStatus = Literal["paired", "single_run", "incomparable", "not_run"]
ChangeState = Literal["changed", "unchanged", "unknown", "not_applicable"]
QualityChange = Literal["improved", "degraded", "flat", "unknown", "not_applicable"]
EfficiencyChange = Literal[
    "improved", "degraded", "flat", "tradeoff", "unknown", "not_applicable"
]
ExposureState = Literal["verified", "absent", "unknown", "not_applicable"]
AttributionStatus = Literal["eligible", "unsupported", "not_applicable"]
Outcome = Literal["improved", "degraded", "flat", "tradeoff", "unknown"]
```

TaskFeedback.status 使用 FeedbackStatus；result_change 与 trajectory_change 使用 ChangeState，表示实际结果/过程是否改变，不表示优劣。quality_change、efficiency_change、outcome 分别使用对应类型；exposure 保存 ExposureAssessment，其 state 为 ExposureState，attribution_status 为 AttributionStatus；cost_change 为第 4.4 节的 CostDelta。正确性收益与效率收益可同时出现，不用单个互斥类别抹去其中一项。

| 对象 | 约束 |
| --- | --- |
| ExposureAssessment | state、关键决策点、原样与干预模型请求引用、预期改动与实际可见性检查、限制原因 |
| ComparisonCondition | experiment_kind（post_retrieval/policy_evaluation/system_evaluation）、任务及初始状态核验、ExecutionConfig 核验、独立 GT/评分引用、ExposureAssessment、策略/系统版本绑定证据 |
| TaskCriteria | 任务评分、结果等价规则、事件规范化规则、轨迹观察项、主要成本指标与容差、硬预算约束、质量与成本的优先规则 |

判定顺序：

1. 先验证任务、起点、配置和评分口径。single_run 不生成组间改善；口径不匹配为 incomparable。合法配对中某项观测缺失只使对应指标 unknown，不抹掉其他可测指标；GT 或评价要求发生实质变化时，不计算统一正确率收益。
2. 分别计算实际结果差、任务质量差、可观测轨迹差和逐项成本差。TaskCriteria 默认正确性优先：质量改善可伴随成本增加，报告两者；质量退化不能用少量省 token 抵消。若实验采用其他权衡，必须在开发/验证阶段明确并冻结。
3. 质量持平且双方满足任务质量要求时，按声明的主要成本指标判断效率：至少一项改善、其余不退化可为 improved；方向冲突为 tradeoff；必需成本未知则为 unknown。双方失败时仍保留成本变化，但默认不称为完成任务的效率收益。仅轨迹变化且质量与主要成本持平时，outcome=flat，同时保留 trajectory_change=changed。
4. 再检查归因前提。入口一须在关键决策前的实际模型输入中验证干预，才有 attribution_status=eligible；这只表示具备解释此次干预结果的必要条件，不等于单次已证明稳定因果关系。若改动确实未出现则 exposure=absent，无法观测则为 unknown；此时 attribution_status=unsupported、outcome=unknown，但实测 quality_change、result_change 与成本差继续保留，不能强改为 flat。
5. 正常系统或完整操作策略版本评估，以冻结版本和真实执行链路的绑定证据核验实验条件；不要求每项任务都出现记忆差异。未触发任务与上下文相同任务仍纳入总体结果，exposure 可为 not_applicable；缺少版本绑定时限制相应归因结论，不事后剔除这些运行。

归因前提满足后，默认 outcome 按下表确定；硬预算违例先按已冻结的 TaskCriteria 处理并记录，必需硬约束无法核验时 outcome=unknown，不能临时提高预算来取得改善：

| quality_change | efficiency_change | outcome |
| --- | --- | --- |
| improved / degraded | 任意，成本仍分别披露 | improved / degraded |
| flat | improved / degraded / flat / tradeoff | 对应 improved / degraded / flat / tradeoff |
| flat | not_applicable | flat，只报告可观察的其他变化 |
| flat | unknown | unknown |
| unknown / not_applicable | 任意 | unknown |

不具备配对或归因前提时，outcome 按前述规则为 unknown，不用此表覆盖。若研究需要不同权衡，只能在运行前通过 TaskCriteria 明确，并在报告中标注。

例如两组最终输入相同、但模型随机波动导致一错一对，报告可以同时记录 quality_change=improved 与 outcome=unknown，明确缺少记忆干预归因依据。观察差异、可归因的改善与总体收益是不同层次。

TrajectoryDiff 包含 state、first_divergence、sequence_edits、argument_diffs、tool_step_delta、recovery_action_delta、expectation_checks 和 limitations。首次分叉使用两侧事件引用与 kind（tool_name/argument/tool_result/termination/model_output）描述；只比较已观测事件，不要求或推断隐藏规划、思维链。分叉后的步骤分别引用各自轨迹，不假定索引仍一一对应。

事件规范化只移除 TaskCriteria 显式声明的时间戳等非业务字段，保留会影响业务含义的参数。无观测的分叉或恢复行为记 unknown；first_divergence 为空只有在 state=unchanged 且观测充分时才表示未分叉。

### 9.5 按假设声明轨迹观察项

TrajectoryExpectation 使用 id、signal_kind、parameters、applicability、basis，挂在 TaskCriteria 上并输出 CheckResult。它由研究假设选择，不按操作名称自动推定效果：

| signal_kind | 可验证内容 |
| --- | --- |
| first_write_parameter | 首次业务写入的指定参数与独立任务要求是否一致 |
| lookup_before_write | 首次写入前是否发生满足指定条件的补查 |
| version_chosen | 通过可见工具参数、答案或证据引用判断采用的版本 |
| call_order | 指定工具调用之间的前置次序是否满足要求 |
| exception_handling | 条件/例外触发时，实际动作是否满足独立任务标准 |

检查器注册与参数校验方式沿用上下文检查器，不能把任意额外检索都当作补救行为。无法从观测判断使用了哪个版本时返回 unknown。参数正确率由多个适用任务的检查结果聚合得到；一次运行先记录实际参数及 pass/fail。

ADD 是否只是重复提示，需要结合操作前实际上下文与语义依据检查，不能仅从任务轨迹或成功率推断。人工提出的操作—轨迹关系可作为这些观察项的 basis，但不替代独立评分标准。

## 10. 提案、反馈与扩展方式

### 10.1 自主决策与阶段提案

```python
@dataclass(frozen=True)
class OperationDecision:
    kind: Literal["noop", "apply"]
    proposal: OperationProposal | None
    rationale: str


@dataclass(frozen=True)
class DecisionResult:
    status: Literal["completed", "policy_error"]
    decision: OperationDecision | None
    observation_ref: str
    errors: tuple[DecisionError, ...]


class ProposalPolicy(Protocol):
    def decide(self, context: DecisionContext) -> DecisionResult: ...


class StageDiagnoser(Protocol):
    def diagnose(
        self,
        trace: MemoryTrace,
        *,
        requirements: tuple[ContextExpectation, ...],
    ) -> StageDiagnosis: ...


class StageProposalPolicy(Protocol):
    def propose(self, context: StageDiagnosisInput) -> StagePatch: ...
```

DecisionContext 包含当前任务、实际交付 M₀、可见性及当时允许的来源、must_preserve、固定提示词和策略引用。成功时 DecisionResult 必须有合法 decision 且无失败错误；policy_error 时 decision 为 None，不能补成 NOOP。noop 不带修改提案，apply 必须带非空提案；两条路径都保存 DecisionRecord.must_preserve，提案只能增加保留要求，不能撤销独立任务约束。

RuleProposalPolicy 用于固定规则或人工指定决策，AgentProposalPolicy 用于模型驱动判断。二者都输出 DecisionResult 和完整观测；规则策略未调用模型时可明确记录模型调用数为 0。OperationProposal 的目标、参数、依据与预期差异经第 5.3 节编译，不能直接传给 ViewEditor。

StageDiagnosis 记录候选阶段、证据引用、不可观测阶段与缺失输入，只提供有依据的定位线索。StageDiagnosisInput 再关联该诊断、允许使用的历史、反馈引用和后端能力，供阶段提案使用。

阶段提案属于独立能力，接收可用的原运行记录、证据要求与反馈引用，返回 StagePatch。同一个模型可以实现两类策略，但不能由七种 Memory Operation 名称隐式获得改排序代码的权限。提案组件不直接修改后端；Harness 核验能力和隔离条件后执行。

### 10.2 操作决策模型的实际调用

```python
class DecisionModel(Protocol):
    def generate(self, request: DecisionModelRequest) -> DecisionModelResponse: ...


class PromptRenderer(Protocol):
    def render(
        self,
        artifact: PolicyArtifact,
        context: DecisionContext,
    ) -> RenderedPrompt: ...
```

AgentProposalPolicy 组合 PromptRenderer、DecisionModel 与结构化输出校验器，按“加载固定策略 → 渲染 → 请求模型 → 解析/校验决策 → 记录 DecisionObservation”执行。DecisionModel 不运行任务工具或任务环境；任务 Agent 仍由第 7 节 AgentClient 调用，两者共享的只能是明确注入的基础传输等实现能力。

| 对象 | 主要字段与契约 |
| --- | --- |
| DecisionModelRequest | request_id、RenderedPrompt、响应 schema 引用、独立模型配置、调用预算、凭据绑定引用 |
| DecisionModelResponse | 原始输出或其不可变引用、finish_reason、实际模型/版本信息、UsageMetrics、服务错误 |
| DecisionObservation | 决策标识、请求/尝试列表、渲染提示词引用、原始响应引用、解析结果、错误、总用量、耗时 |
| DecisionError | timeout/transport_error/invalid_output 等 reason、attempt_id、诊断与是否可按既定规则重试 |

输出校验器检查 JSON 结构、NOOP/操作分支约束和提案字段；编译器另行检查操作能力与目标引用。两种拒绝分别记录，不能把后端不支持当作模型服务故障。默认一次尝试，若允许结构修复或传输重试，应有显式最大尝试数与总预算，保存全部尝试及成本；修复输入不能偷偷使用后续任务答案或对照评分。耗尽尝试后返回 policy_error，不执行操作。

决策模型与任务 Agent 的 endpoint、模型参数、凭据绑定和成本按角色分开，可以经明确配置指向同一服务或账户。报告保存角色和配置引用，不保存凭据，不通过全局环境变量切换两类模型。决策模型调用失败不触发任务 Agent 的重试或回退执行。

### 10.3 提示词、人工假设与轻量版本修订

| 对象 | 必要内容 |
| --- | --- |
| PromptSpec | id/version、带稳定 section_id 的模板内容、允许/必需变量 schema、示例引用、输出 schema 引用 |
| RenderedPrompt | 实际发送的消息、变量绑定引用、实际渲染示例/假设/规则引用、模板版本和渲染器版本 |
| PolicyArtifact | 唯一版本引用、父版本、PromptSpec、规则与示例、模型配置、参数、假设绑定、来源与证据引用 |
| PolicyEdit | kind、target、value、source（human/feedback/mixed）、evidence_refs、hypothesis_refs |
| PolicyRevision | 父/新版本引用、逐项 PolicyEdit、内容差异、变更依据、所用开发数据引用 |
| FrozenPolicy | 确定的 PolicyArtifact 引用、验证记录引用、冻结记录；无“运行中最新版”语义 |

PolicyEdit 的 kind 至少支持 set_section、add_example、remove_example、set_rule、remove_rule、set_parameter；每种 kind 有自己的目标和参数校验，不接受任意表达式。调整提示词模板/示例与模型权重训练分别记录更新类型；本项目不因提供 PolicyLearner 接口就自动具备模型权重训练能力。

PromptRenderer 只绑定声明过且当前允许的变量，记录最终渲染内容；模板变量缺失或需要未来信息时拒绝。prompt_ref 必须解析到不可变内容，不能只指向会被覆盖的文件。渲染提示词和响应可内嵌报告或引用同一实验的不可变本地内容；只有摘要或哈希不足以还原实际请求。内容哈希可选作校验，不是追溯的唯一方式，也不需要另建哈希索引或提示词平台。

```python
class PolicyRepository(Protocol):
    def load(self, ref: PolicyRef) -> PolicyArtifact: ...

    def save_new(self, artifact: PolicyArtifact) -> PolicyRef: ...

    def freeze(self, ref: PolicyRef, *, validation_ref: str) -> FrozenPolicy: ...


class PolicyEditor(Protocol):
    def revise(
        self,
        base: PolicyArtifact,
        edits: tuple[PolicyEdit, ...],
    ) -> PolicyRevision: ...
```

最小实现使用普通文件或已有配置存储即可，save_new 不覆盖历史内容。修订产生 draft，选作验证候选时记录 candidate，验证选定后形成 FrozenPolicy；状态变化通过生命周期记录表达，不改写已运行版本的内容。启用与回滚都是在下一个实验中显式选择版本引用，无需全局 activate/promote 服务。运行开始解析并深冻结所有模板、示例和规则，不在每个任务中重新加载“最新版”。

PolicyEditor 与 PolicyLearner 通过组装层注入的 PolicyRepository 保存新内容，再返回引用该内容的 PolicyRevision；freeze 校验验证记录评估的正是该版本。冻结记录不能靠改一个状态字段绕过版本与验证结果的绑定。

HumanHypothesis 作为人工提出的操作—轨迹关系输入，包含 id、operation_pattern、applicability、trajectory_expectations、expected_effect、basis/evidence_refs 和证据状态；主观置信描述可选，不能当作经过验证的准确率。状态区分 unverified、supported_in_scope、counterexample_found、inconclusive，并保留适用任务与时间范围。

人工假设可经 PolicyEdit 绑定为提示词假设块/示例，或显式编写成 RuleProposalPolicy 的条件规则。未经验证的关系保持为候选假设，不自动成为强制操作或任务 GT；示例使用真实观测或明确标注的假设，不把设想的轨迹当实际执行证据。DecisionRecord 保存实际提供的 hypothesis_refs/rule_refs，LearningRecord 可将后续反馈关联回来。新增假设与自动修订的来源分别标注，不能从“加入这条规则后变好”直接推断它是唯一原因。

### 10.4 反馈记录与实际学习

```python
class FeedbackSink(Protocol):
    def record(self, example: LearningRecord) -> None: ...


class PolicyLearner(Protocol):
    def learn(
        self,
        policy: PolicyRef,
        examples: tuple[LearningRecord, ...],
    ) -> PolicyRevision: ...
```

两入口的报告统一携带 learning_records；入口构造函数不注入 FeedbackSink 或 PolicyLearner。调用方在完整运行结束后显式消费报告、筛选开发数据，再执行学习，避免接口存在却无调用归属，也避免采集失败改变实验控制流。

```python
report = entry_one.run(intervention_request)
for example in report.learning_records:
    feedback_sink.record(example)
# 开发流程选取合法样本后再调用 learner；不在配对执行中更新策略。
revision = policy_learner.learn(policy_ref, development_examples)
```

FeedbackSink 只记录样本，记录失败与任务执行失败分开报告。PolicyLearner 在开发流程中产生 PolicyRevision，具体变更同样使用 PolicyEdit，注明反馈和人工假设来源；不能凭返回新版本引用就声称完成了验证。PolicyEditor 提供人工增量修订入口，两者共用版本契约，新版本经验证选定后使用。

TaskFeedback 用于修订是否操作、操作类型和参数，DeliveryFeedback 用于修订阶段提案及证据交付要求。单独 NOOP 样本保留实际任务结果和缺少反事实的标记；上下文通过样本保留 task_effect=not_evaluated。若后续正常任务运行验证了同一修改，追加其 TaskFeedback 引用，不改写入口二从未执行任务的事实。

提取规则只能使用当时可得的历史；当前查询可用于入口一及检索阶段，不泄漏给历史写入策略。完整轨迹和事后答案可作为离线反馈，但当时不可见字段不能回填到决策输入或正式评测输入。

开发集用于修改提案和阶段规则，验证集用于选择并冻结版本；留出测试只评估冻结版本。若根据留出反馈再次学习，原测试数据即参与开发，新版本需要独立留出评估。重复运行次数预先确定，单次运行不作稳定性结论。

### 10.5 扩展方式

| 扩展目标 | 新增实现 | 核心流程变化 |
| --- | --- | --- |
| 第三种 Memory 系统 | 原生 Adapter；按能力选配 Workspace 和阶段实现 | 注入适配器，不改两入口循环 |
| 新召回策略 | Retriever 与参数校验器 | 替换 recall 绑定 |
| 新排序策略 | Ranker | 替换 rank 绑定 |
| 新交付方式 | ContextPolicy 对应的构建实现 | 共用管线中注入，两个入口都能捕获其输出 |
| 新 Agent 服务 | AgentClient；按需封装 SystemRunner | 入口一和正常系统评估复用，不引入入口二 |
| 新任务环境与评分 | EnvironmentFactory、RunEvaluator | 入口一和正常系统评估替换依赖 |
| 新上下文断言 | 检查器及严格参数模型 | 注册 kind，无需修改阶段管线 |
| 新操作或阶段提案方式 | ProposalPolicy、StageProposalPolicy | 替换决策/提案实现，不修改编辑器 |
| 新决策模型或人工关系 | DecisionModel、PromptRenderer、HumanHypothesis 与 PolicyEdit | 复用决策观测、编译和版本契约 |
| 新语义判断或学习方式 | SemanticAssessor、PolicyLearner | 分别替换判定或开发更新策略，不改变反馈来源 |

注册表使用普通字典和显式工厂即可，不引入运行时插件扫描、动态代码加载或复杂依赖注入框架。

入口二可以汇总上下文预期通过、失败、未知、不适用及覆盖情况。系统正确率、错变对与对变错由第 13 节正常系统运行对照统计，不能以入口一筛选出的有效干预案例或入口二通过样本替代。

## 11. 错误处理与验收要求

### 11.1 错误语义

| 情况 | 结果与处理 |
| --- | --- |
| 参数无效、引用不存在 | invalid_request；执行前拒绝 |
| 后端不支持操作或阶段替换 | unsupported；保留能力原因 |
| 决策模型超时、传输或输出结构错误 | policy_error；保留尝试与成本，无合法决策，不伪造 NOOP |
| 合法提案无法编译或能力预检失败 | proposal_rejected，细分 invalid_request/unsupported；不执行任务干预 |
| 缺少历史、候选、索引或实际上下文观测 | missing_input 或 unknown；不补造数据 |
| 只有检索返回，无法确认实际交付 M₀ | 缺少 DecisionSnapshot；不把完整命中当成已交付输入 |
| 原始基线无法重现 | baseline_mismatch；记录差异，限制比较结论 |
| 修改后读回不符、发生部分写入 | failed；记录实际状态，隔离分支废弃 |
| 预期内容被截断或位置错误 | 运行可完成，但 DeliveryFeedback.alignment=fail |
| 无法判断摘要是否保留某事实 | DeliveryFeedback.alignment=unknown，不等同于 fail |
| Agent API 超时或运行异常 | agent_error；保留最后事件及部分用量，按预定规则评分；未观测指标为 unknown |
| 必需分组跨开发/验证/测试集合重叠 | invalid_split；拒绝该评估计划，不自动移除不利任务 |
| A/B 固定执行配置不一致或重复 pair_key | invalid_request；执行或聚合前拒绝 |

上述是新编排层的结果类型，不要求直接修改现有 Adapter 的三态枚举。通过适配层映射现有返回值，逐步迁移。

### 11.2 关键验收

1. **状态与操作**：U/R/P、未知与空值保持区分；LINK/UNLINK 正确区分 R/P；实际差异决定属性标签；未知语义不被推断。
2. **分支隔离**：B 的编辑、存储和索引变更不影响 A 或原快照；多个干预条件都从同一个 M₀ 出发。
3. **上下文一致性**：两个入口使用同一构建链路；在截断后检查内容，并能够识别日期、例外或关系在交付时丢失。
4. **入口一 API**：实际调用可用 Agent API，并记录实际输入、工具事件和任务结果；工具反馈来自分支自身环境。
5. **入口二零任务 Agent 调用**：不配置任务 Agent endpoint 或 key 仍可完成；安装一个调用即报错的测试替身，确认无任务 Agent 调用路径。
6. **阶段替换**：单阶段实验固定其合法上游，组合计划显式列出原策略、单改与组合组；分别验证输入来源与下游重算，不以 A/组合两组比较冒充逐阶段归因。
7. **失败可解释**：能力不足、缺失快照、预期不符和观测未知能区分；不把检索或上下文通过率称为任务正确率。
8. **真实接入**：本地结构测试用于接口边界；至少一次真实后端重放和一次真实 Agent 调用分别验收对应入口，不能用模拟测试冒充接入完成。
9. **决策分支**：既有提示词可驱动 NOOP 或操作；NOOP 生成 single_run 观察且不生成修改标签，操作才创建配对分支；不把缺少反事实标成零变化或 NOOP 最优。
10. **反馈来源**：L/T 按任务、查询、检索事件及上下文关联；DeliveryFeedback 不包含虚构的任务效果，TaskFeedback 仅来源于实际执行，unknown 与 not_applicable 可保留。
11. **学习边界**：保存反馈不自动更新策略；配对与重复运行期间版本固定；策略修订可追溯，未来反馈不进入当时的决策输入，留出集不参与当前版本修订。
12. **正常系统评估**：两组使用冻结系统版本真实检索、交付并执行任务；不注入入口一的理想 M₁，覆盖未触发与可能退化的任务，累积记忆按独立会话序列演化。
13. **决策模型接入**：报告能关联实际渲染提示词、模型配置、响应、解析和编译结果及 UsageMetrics；非法输出不伪造 NOOP。两角色可显式共用服务，但配置与成本归属可区分。
14. **人工关系与提示词修订**：人工假设可绑定到规则或提示词形成新版本，保留来源与范围；历史版本不覆盖，验证冻结后才用于留出评估。
15. **实测与归因**：相同最终输入但任务结果不同，保留实测变化，入口一归因结论 unknown；正常系统未触发任务仍计入全部预定任务。
16. **指标与波动**：工具次数、tokens、耗时和分叉点可追溯；3 次重复中有超时时保留全部尝试，按预定规则分别报告评分覆盖和各指标覆盖，不统一把样本数改成 2。
17. **划分与提案**：跨集合必需分组重叠被拒绝；操作不支持、目标不存在、参数非法在实际编辑与任务运行前拒绝。轨迹观察项有独立依据，人工假设不替代 GT。

本轮只编写设计文档，不执行这些实验。后续实现时按改动运行聚焦验证，不默认启动大规模重复采样、全量统计矩阵或性能基准。

## 12. 现有实现迁移顺序与框架对应

| 顺序 | 工作 | 复用与完成条件 |
| --- | --- | --- |
| 1 | 增加检索/实际交付快照、L/T 与反馈模型 | 复用现有核心，区分完整命中与实际 M₀，不改变现有后端调用方式 |
| 2 | 抽离共用上下文链路与边界捕获 | 替换依赖固定文本前缀的输入解析；NOOP 可核对原交付 |
| 3 | 实现入口一、模型/规则决策、提示词与编译 | 包装现有运行器；角色配置分开，支持 NOOP 观察、操作配对与 TaskFeedback |
| 4 | 接入阶段接口与 Workspace | 首先选择一个确实可独立替换的真实阶段，默认可从排序开始；能力不足则如实声明 |
| 5 | 实现单阶段与显式组合重放 | 比较各组 L 及上下文，输出 DeliveryFeedback，且不依赖任务 Agent API |
| 6 | 补全视图操作、人工假设和策略修订 | 不强迫后端获得原生能力；报告样本离线消费，修订形成独立版本 |
| 7 | 接入正常系统对照、划分和聚合 | 冻结系统真实运行，复用比较器；按任务/会话及重复方案统计全部预定任务 |

现有实验入口把状态转为文本记录、直接注入受控任务，并未实现完整的后端检索重放；不能仅增加一个命令选项就将其称为入口二。现有输入捕获主要针对第一条模型输入，后续应转为结构化边界事件。

| 框架要求 | 本设计落点 |
| --- | --- |
| 固定真实查询、top_n、排名、实际交付与业务状态 | RetrievalSnapshot、DecisionSnapshot、ContextSeed、TaskSnapshot |
| 自主 NOOP/操作决策、执行核验、独立干预组 | AgentProposalPolicy、DecisionModel、ProposalCompiler、ViewEditor |
| 先确认实际输入，再比较工具与结果 | 共用 ContextPipeline、模型输入事件、入口一评分 |
| 阶段证据追踪、单项和组合重放 | 阶段输入输出、StagePatch、ReplayPlan、Workspace |
| 区分检索后干预收益与系统阶段归因 | MemoryTrace/TaskTrace、DeliveryFeedback/TaskFeedback 分别记录 |
| 新旧版本、条件、时间和分散证据的核对 | 来源引用、最终上下文检查器、语义判定扩展点 |
| 开发反馈、人工发现、提示词修订与冻结 | LearningRecord、HumanHypothesis、PolicyEditor/PolicyLearner、FrozenPolicy |
| 全部留出任务、分组、成本与波动 | SplitPlan、RepeatPlan、UsageMetrics、PairSetAggregator |
| 入口二无需任务 Agent API | StageReplayHarness 无 AgentClient 依赖，在上下文边界停止 |
| 最终精度评估不由 Harness 逐题临时干预 | SystemRunner 与 SystemEvaluationHarness 执行冻结系统的正常链路 |

## 13. 冻结系统版本的正常运行对照

本节落实[研究框架第五部分](./memory-harness-framework.md)。入口一的临时有效干预和入口二的上下文核验用于提出、修订候选版本；系统精度通过原系统 A 与冻结修改后系统 B 的正常运行比较。

### 13.1 正常执行接口

```python
class SystemRunner(Protocol):
    def run(self, request: SystemRunRequest) -> SystemRunResult: ...


class SystemEvaluationHarness:
    def run(
        self,
        request: SystemEvaluationRequest,
    ) -> SystemEvaluationReport: ...
```

| 类型 | 主要内容与约束 |
| --- | --- |
| SystemVersion | 系统标识、合法记忆初始化依据、存储/索引构建与检索交付策略版本；冻结提示词和参数 |
| SystemRunRequest | 系统版本、pair_key、任务、合法初始化或序列会话引用、共享任务 ExecutionConfig；不接受入口一理想 M₁ 或临时替换上下文 |
| SystemRunResult | 实际各次检索的 MemoryTrace、TaskTrace、系统版本、状态与错误 |
| SystemEvaluationRequest | A/B 版本、SplitPlan、任务集合与顺序、EvaluationPlan（含 RepeatPlan 与 TaskCriteria） |
| SystemEvaluationReport | 各次运行及配对反馈、划分检查、EvaluationSummary、角色成本与异常覆盖 |

SystemRunner 负责正常记忆处理、检索、交付和任务执行，可包装原系统并复用 AgentClient 和 RunEvaluator。外层评估仅调度、被动采集和评分；不能根据测试结果逐题选操作、替换命中或注入理想上下文。运行中使用的全部正常策略固定于待测版本，不接入即时学习更新。

冻结的是策略、提示词、参数及合法初始化版本；冻结策略按当时可得历史进行正常记忆写入和更新仍然允许，并记录实际状态变化。禁止根据留出任务的评分即时修改策略，不把正常记忆演化误当作策略训练。

修改提取、组织或索引时，从该阶段之前的合法历史/快照构建各组状态。独立任务按约定恢复初始条件；累积记忆按用户或会话序列整体运行，两组保持相同任务顺序并维护独立存储，重复时恢复各自序列起点。不能将某组更新写入另一组或提前使用后续任务信息。

正常执行中的每次新查询和上下文由各自系统实际产生，不沿用入口二的固定后续查询脚本。实际发送的模型输入通过原运行边界采集；入口二的本地 PreparedContext 不等于正常运行中的最终请求证据。

评估覆盖规则未触发、原本正确、原本失败、可能受损及历史状态任务，按预先约定处理超时、错误和不可比结果。过程指标与任务正确率分别统计，不能只评估入口一操作成功或入口二核验通过的案例。最终只有实际任务配对能支持正确率和净收益结论；若据此修订版本，须使用新的独立留出任务评估。

### 13.2 重复运行与配对聚合

RepeatPlan 明确 repeats、evaluation_target、decision_mode、种子方案、异常处理引用与统计单位。固定操作效果使用 decision_mode=fixed：操作策略调用一次，所有重复复用已核验提案；操作策略质量评估使用 redraw：每次从相同合法输入重新决策，但策略内容不更新。正常系统评估运行该版本自身的真实策略，不能注入预录决策；没有操作策略时相应决策模式不适用。两类重复不能混作同一操作效果。

每个 pair_key 由任务/序列、对比条件与 repeat_id 唯一确定，绑定各组版本。种子方案声明决策模型与任务模型各次种子，以及 A/B 是否使用同一任务种子；缺乏服务支持时如实记录。不得根据已看到的结果补选种子、挑最好一次或只重跑失败组。

```python
class PairSetAggregator(Protocol):
    def aggregate(
        self,
        pairs: Sequence[TaskFeedback],
        *,
        plan: EvaluationPlan,
    ) -> EvaluationSummary: ...
```

EvaluationPlan 记录预定任务/序列与组对、RepeatPlan、评分和异常处理、分组及权重、主要指标与汇总方法。聚合器检查重复/缺失 pair_key，与计划核对全部运行；不因不利结果、未暴露或未触发而静默删去任务。NOOP 的单次观察不能直接进入干预净收益；比较不同操作策略版本时，则对所有预定任务的实际策略输出做外层配对，包括 NOOP 和决策失败，不能只选发生操作的任务。

EvaluationSummary 至少包含：

- 原始配对结果、每任务/序列和每轮重复的汇总；n_planned、n_scored、n_attributable、独立任务/序列数、异常与不可比计数。
- 二元独立评分的 wrong_to_right、right_to_wrong、both_pass、both_fail；完整的一轮 N 个等权任务使用 `delta_accuracy=(wrong_to_right-right_to_wrong)/N`，并给出 A/B 正确率。单个任务的转换不被称为总体精度提升。
- 按任务类型、规则触发与未触发等预定分组报告结果；观测变化和归因可用子集分别标注，不将归因不足的数据从总体观察中抹去。
- 每个成本/行为指标的口径、有效观测数、覆盖率、均值与标准差，及不同重复的正确率/净变化波动。只有一次有效重复时，波动为未知；区间或检验可选，必须声明方法和独立统计单位，不能从少量重复自动宣布显著性。

重复先在任务/序列内按计划汇总，再按预定任务权重汇总；N 个任务各重复 k 次不等于 N×k 个独立任务。跨任务累积记忆时，以完整用户/会话序列为重复与不确定性单位，不把同序列任务当独立重复。

缺失与异常按预先确定的规则处理。超时可按该实验明确的任务定义计失败，或保留为不可评分；这是计划约束，不能事后选择。k=3 且一次超时时，任务得分可能仍有 3 个有效值，而完整 token 用量只有 2 个，必须逐指标报告 n_effective。不可评分时列出覆盖范围；有缺失的已评分子集结果不得冒充完整任务集精度。

只在同口径的可测指标上计算差值，缺失不填 0。实验总成本包含对照、评分与开发调用；报告真实系统运行效率时另行列出部署链路成本，包括实际操作决策与记忆处理成本，不能把 Harness 的额外对照开销混入或隐藏决策成本。

### 13.3 数据分组与泄漏检查

SplitPlan 包含 ref、数据来源版本、固定任务成员及 dev/validation/test 归属、必需 grouping_keys、历史/时间截止规则、允许共享的基础资料与冻结记录。可以接受外部已有划分，无需规定比例或建立专用划分平台。LearningRecord 与 PolicyRevision 引用具体 split_ref 和成员，不能只有一个无法核对的 dataset_split 字符串。

```python
class SplitValidator(Protocol):
    def validate(
        self,
        plan: SplitPlan,
        tasks: Sequence[TaskDescriptor],
    ) -> SplitCheckResult: ...
```

TaskDescriptor 提供任务标识、可用的用户/会话/共享历史分组与时间来源。按计划的必需键检查跨集合重叠、成员重复、历史截止与训练材料来源；已知冲突返回 invalid_split，不自动删任务或重分组。时间划分允许哪些历史共享须显式声明，不能一概把同用户跨时间出现判为泄漏或一概放行。

SplitCheckResult 记录 pass/fail/unknown、检查范围、冲突与缺失证据。必需元数据缺失时为 unknown，正式评估不能宣称划分已通过；语义近重复等额外风险只有存在对应检查器和依据时才可核验，元数据检查通过不等于证明完全无泄漏。人工假设与提示词示例同样不能携带测试答案或未来信息。

## 14. 对评审建议的取舍

本次修订参考本地评审 001（`reviews/code-framework-review-001.md`），采纳缺失契约的发现，同时保留以下边界：

| 建议 | 处理与理由 |
| --- | --- |
| H-01：补齐操作 Agent 调用 | 采纳模型适配、渲染、解析、失败和独立成本；保留 ProposalPolicy 抽象。同步 Protocol 不意味着纯函数，不要求两个角色必须使用不同模型或密钥。 |
| H-02：提示词修订与人工关系 | 采纳不可变内容、增量修改、来源和冻结记录；使用轻量存储与显式版本选择，不强制哈希索引、全局激活或完整生命周期服务。人工关系保持为有范围的待验证假设。 |
| H-03、M-03/M-04：指标与暴露门控 | 采纳规范化指标、分叉和门控；结果是否变化不等于是否改善。未暴露限制归因，不删除实测差异；正常系统未触发任务仍需纳入总体评估。 |
| M-01/M-02：组合与 context | 支持显式多组计划，context 明确为不可替换终点；组合总变化不能自动拆成各阶段因果贡献，需单改/组合对照与输入来源核验。 |
| M-05：重复统计 | 明确固定提案与重抽决策，按任务/序列保留重复层级；不强制重复 3 次、置信区间或超时后统一 n_effective=2。 |
| M-06、L-01/L-02 | 合并编译与能力预检到一个接口，记录 must_preserve；报告产生学习样本，离线层唯一负责消费和修订，不把学习器注入实验循环。 |
| M-07/M-08、L-03 | 增加可核验划分、按假设配置的行为观察项与共享执行配置；不按操作名自动推导轨迹效果，不以配置哈希替代实际内容和服务接受状态。 |

以上均为设计契约修订，未实现或运行模型调用、训练和统计实验。
