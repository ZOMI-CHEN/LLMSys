<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.1 Agent 循环与决策

本节以一份缺页技术报告的核验任务贯穿全文。先说明 Workflow 与 Agent 的控制权如何分配，再跟踪 Harness 如何在多轮推理之间装配上下文、执行工具、接收观测并决定继续、重规划或停止。最后从任务轨迹分析模型计算、工具等待、持久状态以及质量与成本的权衡。

4.1 聚焦任务循环与决策。4.2 深入知识检索、上下文装配、跨会话记忆与 Dreaming，4.3 深入 Harness 接口、沙箱、授权和 Skills 加载，4.4 展开多 Agent 编排与协调成本。

## Agent 架构与计算闭环

从能力增强、静态组成、逐轮执行和状态寿命四个视角讲解。用 Augmented LLM 和 Autonomous Agent 引入工具、信息输入和最小循环，用 Managed Agents 说明工程组件的接口，再用 LLMSys 架构图统一术语。

### 架构分层与控制权

| 层次 | 核心组成 | 技术职责 |
| --- | --- | --- |
| 信息层 | Context、Memory、Knowledge、Session | 提供当前决策所需的信息，保留可回读的任务历史与经验 |
| 模型层 | Dense、MoE、VLM、Reasoning Model | 消费当前上下文，生成推理结果、计划或结构化动作 |
| 控制层 | Harness、Planner、Verifier、Budget | 装配请求、校验和调度动作、管理任务状态与停止条件 |
| 执行层 | Function、MCP、Code、GUI、Sandbox | 执行请求并返回环境观测 |

Harness 的职责横跨请求组装、模型调用、行动控制、状态提交与结果回填。Workflow 由预设流程控制主要转移，Agent 可根据运行时观测选择下一步，Harness 在两者中都负责施加权限和预算约束。

[原创草图 1 · LLMSys Agent 参考架构](images/ScreenShot_2026-12-10_085815_966@2x.png)展示 Instructions、Memory、Session 如何参与 Context 装配，以及推理结果如何经 Action Control 到达工具、代码运行时和环境。正式图用不同线型标明控制流、数据流和状态读写，明确 Context → Model 的方向，并区分观测回流与最终产物出口。

### 逐轮模型调用与环境反馈

[原创草图 2 · 报告缺页的调用时序](images/ScreenShot_2026-12-10_085856_949@2x.png)按 Harness、Model、Tool 三条泳道展开。模型先选择 `read_page`，Harness 执行并收到 `PAGE_MISSING`，下一轮随错误反馈改为 `search_report`，第三轮带入替代证据并进入核验。正式图补上第三轮输出和验收去向。

以 Codex CLI 公开实现讲解 `instructions`、`tools`、`input` 的组装方式。为缺页案例采集三轮脱敏 JSON，逐轮标出新增工具结果、输入和输出 Token、可复用前缀、可观测的缓存命中量与下一步行动。解释追加式历史如何形成复用前缀，以及 Compaction 如何同时影响输入长度和前缀复用。公开 API 示例和本书实验日志分别注明出处。 [OpenAI · Unrolling the Codex Agent Loop（The agent loop、Model inference、Performance considerations）](https://openai.com/index/unrolling-the-codex-agent-loop/#the-agent-loop)

### 状态生命周期

[原创草图 4 · Agent 各类计算状态的生命周期](images/ScreenShot_2026-12-10_085941_115@2x.png)展示同一任务跨两个 Session 的一种执行方式。Context 随调用新增内容并可能压缩，任务文件和跨会话记忆延续，KV Cache 在示例的暂停区间被驱逐。正式图标明各 Session 的日志写入区间与历史可回读范围，并单独画出 Sandbox 工作集。

用 AgentSysBench 的口径区分 Performance State（如可重算的 KV Cache）、Correctness State（如续跑所需的文件和任务进度）以及 Active Working Set（如编译和测试期间的临时内存）。再说明持久化 Session 事件、当轮 Context 与跨会话 Memory 的用途。 [AgentSysBench §4.3，图 6](https://arxiv.org/html/2608.15127#S4.SS3) · [Anthropic · The Components of Agent Memory](https://www.anthropic.com/research/components-of-agent-memory)

## 工具增强与自主执行

### 从结构化调用到按需发现

用 `read_page` 的 JSON Schema、模型返回的工具名和参数、Harness 校验与路由、工具返回和回填 ID 串起一次调用。随后讲 MCP 如何标准化能力接入，以及工具数量扩大后，按需发现如何改变进入 Context 的工具定义数量。

[原创草图 3 · 工具机制的能力扩展](images/ScreenShot_2026-12-10_085911_898@2x.png)将 Function Calling、MCP、Tool Discovery、Programmatic Tool Calling 和 Agent Skills 分别对应动作表达、能力连接、上下文开销、执行开销和能力复用。正式图宜改为并列机制或为箭头标注能力扩展关系，让读者看出这些机制可以组合。

Anthropic 的 200K Context 示例中，全量加载和按需发现分别保留 122.8K 与 191.3K Token 的空间。按总容量反推，两种配置已占用约 77.2K 与 8.7K Token，剩余比例分别为 61.40% 与 95.65%。正文注明工具集合、任务和统计口径，并将结果限定在该示例的配置。 [Anthropic · Introducing Advanced Tool Use（Tool Search Tool）](https://www.anthropic.com/research/advanced-tool-use) · [数据原图](https://assets.claude.com/f359296f770706608901eadaffbff4ca0b67874c.png?fit=max&fm=webp&q=70&w=2560)

### 程序化执行与能力复用

对照同一任务的逐次工具调用和程序化调用。前者由模型逐轮消费观测，后者在运行时组织循环、分支、依赖与过滤，再向模型返回必要结果。分别比较模型往返次数、工具调用次数和中间结果的 Context 占用。Skills 用一个简短例子说明如何组合可复用知识、脚本与操作流程。 [Anthropic · Introducing Advanced Tool Use（Programmatic Tool Calling）](https://www.anthropic.com/research/advanced-tool-use) · [Code Execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp)

## 任务规划与动态重规划

### 依赖图与执行拓扑

用同一报告核验任务对照固定 Workflow、ReAct 和 Plan-and-Execute。将获取报告、提取数据、交叉验证、汇总引用画成依赖图，标出可并行分支、汇合点与关键路径。用缺页事件展示局部替换证据节点和重排下游依赖的区别，并保留已完成且通过验证的结果。 [Google Cloud · Agentic AI Design Patterns](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system) · [LLMCompiler](https://arxiv.org/abs/2312.04511)

### 运行时决策案例

对照 Gemini Deep Research 与 Deep Research Max 的公开过程，关注搜索、交叉核验、补查与测试时计算预算。定位原文的性能对比图与报告示例，用于讨论动态规划的可观察效果。产品资料支持讨论可观察的执行行为，文中只在有公开证据的范围内说明内部实现。 [Google · Introducing Deep Research and Deep Research Max](https://blog.google/innovation-and-ai/models-and-research/gemini-models/next-Generation-gemini-deep-research/)

## 推理搜索与计算扩展

| 决策方式 | 核心计算 | 讲解重点 |
| --- | --- | --- |
| 模型内部推理 | Reasoning Tokens、Thinking Budget | 一次模型调用内的推理预算 |
| 外部逐步决策 | Reason–Act–Observe | 环境返回新信息后，下一次模型调用如何改选动作 |
| 多候选搜索 | Best-of-N、ToT、LATS | 分支生成、评价、剪枝，以及环境反馈如何用于搜索 |
| 程序化决策 | 代码分支、循环、依赖执行 | 将确定性控制交给运行时 |

四种方式可以出现在同一次任务中。ToT 与 LATS 用于说明经典显式搜索机制，控制推导和论文图篇幅。用同一任务比较单路径、候选采样和有预算的搜索，记录评估次数、工具调用和任务质量。工业案例的决策方式以公开实现可证实的范围为准。 [OpenAI · Reasoning Models](https://platform.openai.com/docs/guides/reasoning) · [Gemini · Thinking](https://ai.google.dev/gemini-api/docs/thinking) · [ReAct](https://arxiv.org/abs/2210.03629) · [ToT](https://arxiv.org/abs/2305.10601) · [LATS](https://arxiv.org/abs/2310.04406)

## 反馈验证与长周期任务

### 恢复范围与停止条件

[原创草图 5 · 环境反馈驱动的恢复与终止](images/ScreenShot_2026-12-10_085954_082@2x.png)将暂态错误、数据缺失、计划失效和有效结果映射为重试、替代路径、重规划和继续。正式图在执行前补上权限与预算检查，在执行后拆开验收通过、预算耗尽、权限受阻和证据不足等退出路径，并标注保存哪些进度、保留哪些证据。报告案例以证据能否支持结论作为独立验收条件。

### 持续执行与 Harness 取舍

以 Coding Agent 的生成、执行测试、反馈修订和交接为例，解释如何保留产物与验证记录。Anthropic 的长周期开发实验中，Sonnet 4.5 的部分上下文行为促成了 Context Reset，换用 Opus 4.5 后该 Harness 移除了主动 Reset，并继续使用 SDK 的自动 Compaction。以这一具体设置引出模型能力与 Harness 模块的边际收益，将实验设计放在任务级计算一节。 [Anthropic · Harness Design for Long-Running Application Development（Why naive implementations fall short）](https://www.anthropic.com/research/harness-design-long-running-apps) · [OpenAI · Harness Engineering（Enforcing architecture and taste）](https://openai.com/index/harness-engineering/) · [METR · Measuring AI Ability to Complete Long Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)

## 多模态与环境交互

用带图表或扫描页的报告扩展同一核验任务。追踪截图或视觉观测进入模型、结构化 GUI 动作经 Harness 下发、环境更新并返回新截图的闭环。若引入世界模型，用独立分支画出预测反馈，标注它的输入、用途与误差，最终验收仍以真实环境观测为依据。 [Google · Gemini 2.5 Computer Use Model](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-computer-use-model/) · [NVIDIA Cosmos](https://www.nvidia.com/en-us/ai/cosmos/)

## Agent 任务级计算

### 异构执行轨迹与开销

[原创草图 6 · 异构 Agent 计算时间轴](images/ScreenShot_2026-12-10_090006_165@2x.png)用泳道表示 Prefill、Decode、Tool/API、CPU Sandbox、可选视觉或生成模型，以及跨阶段保留的任务状态。正式图由真实 Trace 的时间戳生成区段，区分执行、等待和可重叠区间。服务端阶段不可观测时，用整段模型调用时长或明确标记的估算，保留实际观测到的时间粒度。

用 AgentSysBench 公开资料和报告案例的可执行日志对照端到端时延、组件时长、Token 消耗及状态规模。串行路径可累加各阶段时长，并行执行以依赖图的关键路径和实际等待计算任务时延。用论文 §3.3 的观测字段组织 Trace 采集，结合 §7 解释长时间空闲但状态仍驻留的现象。 [AgentSysBench §3.3、§4 图 3–6、§7](https://arxiv.org/html/2608.15127#S4)

### Model 与 Harness 联合实验

| 实验组 | Agent 架构 |
| --- | --- |
| A | 基础 Model + Tool Loop |
| B | A + Context 与 Memory 管理 |
| C | B + 显式 Planner |
| D | C + 独立 Verifier 与 Recovery |

至少选两种可运行模型，在相同任务、工具、输入与验收口径下比较 A–D。任务集覆盖简单核验、中等复杂度的缺页恢复和长周期任务。扫描模型调用次数、Token 与工具调用预算，记录成功率、任务时延、模型和工具调用量、计算成本。按模型和任务复杂度绘制实测成功率与成本的 Pareto 曲线，检验额外模块何时带来收益。报告组合增量时说明 Verifier 与 Recovery 同时加入，若要归因到单个模块，另做消融。

LLMSys 的 Dense 与 MoE 参考模型用于按冻结规格做计算成本映射。以可运行模型的 Trace 和验收结果评估任务质量，将参考模型的计算曲线标为解析估算。A–D 的排序及 Dense 与 MoE 的质量差异均由实验问题驱动。

## 工业界配图与阅读定位

本地六张图是原创构思草图。下表保存工业界图名、原文位置和原图链接，供正文选图与组合使用。

| 主题 | 图名与用途 | 技术原文与阅读定位 | 原图 |
| --- | --- | --- | --- |
| 基础架构 | The Augmented LLM，说明检索、工具、记忆如何增强模型 | [Anthropic · Building Effective Agents（The building block）](https://www.anthropic.com/research/building-effective-agents) | [原图](https://assets.claude.com/bba3d0e7336751fea8440726d52709047334962d.png?fit=max&fm=webp&q=70&w=2560) |
| 执行闭环 | Autonomous Agent，说明最小反馈循环，可与 Augmented LLM 组合 | [Anthropic · Building Effective Agents（Agents）](https://www.anthropic.com/research/building-effective-agents) | [原图](https://assets.claude.com/ecba32d35b19d94e892c3c89c3bf59b130e25eb0.png?fit=max&fm=webp&q=70&w=2560) |
| 工程架构 | Managed Agents Architecture，说明 Harness、Session、Sandbox、工具与编排边界 | [Anthropic · Scaling Managed Agents with Stable Interfaces](https://www.anthropic.com/research/managed-agents) | [原图](https://assets.claude.com/903b624ada206b10753a24c6a1367e74a869165d.png?fit=max&fm=webp&q=70&w=2560) |
| 动态过程 | Codex Agent Loop，说明模型、工具与 Harness 的往返 | [OpenAI · Unrolling the Codex Agent Loop（The agent loop）](https://openai.com/index/unrolling-the-codex-agent-loop/#the-agent-loop) | [原文配图位置](https://openai.com/index/unrolling-the-codex-agent-loop/#the-agent-loop) |
| Context | Prompt Engineering vs. Context Engineering，说明文档、工具、历史与记忆如何参与当轮装配 | [Anthropic · Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | [原图](https://assets.claude.com/40cb719b19a16e6b505519933a19250177f25bb8.png?fit=max&fm=webp&q=70&w=2560) |
| Session | Session is not the Context Window，区分持久事件流与临时模型输入 | [Anthropic · Scaling Managed Agents（The session and context）](https://www.anthropic.com/research/managed-agents) | [原图](https://assets.claude.com/62203b5b91fee236b0e2752e96ff564044bcbc2a.png?fit=max&fm=webp&q=70&w=2560) |
| Memory | The Components of Agent Memory，定位 Transcript、Memory Notes、Memory Representations、注入上下文及 Dreaming，可与 Session 图合用 | [Anthropic · The Components of Agent Memory](https://www.anthropic.com/research/components-of-agent-memory) | [原图](https://assets.claude.com/a0bcfa203214d817d2b4261b7188aba8be6db5b2.png?fit=max&fm=webp&q=70&w=2560) |
| MCP | Traditional MCP Tool Calling，观察工具定义和工具结果如何进入上下文 | [Anthropic · Code Execution with MCP（Traditional tool calling）](https://www.anthropic.com/engineering/code-execution-with-mcp) | [原图](https://assets.claude.com/9ecf165020005c09a22a9472cee6309555485619.png?fit=max&fm=webp&q=70&w=2560) |
| 工具发现 | Traditional vs. Tool Search Tool，比较特定配置的 Context 占用 | [Anthropic · Introducing Advanced Tool Use（Tool Search Tool）](https://www.anthropic.com/research/advanced-tool-use) | [原图](https://assets.claude.com/f359296f770706608901eadaffbff4ca0b67874c.png?fit=max&fm=webp&q=70&w=2560) |
| 程序化调用 | Programmatic Tool Calling Flow，跟踪中间结果在代码运行时处理后如何返回模型 | [Anthropic · Introducing Advanced Tool Use（Programmatic Tool Calling）](https://www.anthropic.com/research/advanced-tool-use) | [原图](https://assets.claude.com/65737d69a3290ed5c1f3c3b8dc873645a9dcc2eb.png?fit=max&fm=webp&q=70&w=2560) |
| 并行 | Parallelization Workflow，说明分支、并行模型调用与聚合 | [Anthropic · Building Effective Agents（Parallelization）](https://www.anthropic.com/research/building-effective-agents) | [原图](https://assets.claude.com/1ac29508ce49cac6f58ec37dd360982dd618cbaa.png?fit=max&fm=webp&q=70&w=2560) |
| 验证 | Evaluator–Optimizer Workflow，用于反馈验证小节 | [Anthropic · Building Effective Agents（Evaluator-optimizer）](https://www.anthropic.com/research/building-effective-agents) | [原图](https://assets.claude.com/4b2dd710371f70a2380356de4ee3ebbf902f319c.png?fit=max&fm=webp&q=70&w=2560) |
| 持续执行 | High-level Flow of a Coding Agent，说明生成、测试、修订与验收 | [Anthropic · Building Effective Agents（Coding agents）](https://www.anthropic.com/research/building-effective-agents) | [原图](https://assets.claude.com/41f764808903bc7f18215b43f04e3ed4fc72e2ca.png?fit=max&fm=webp&q=70&w=2560) |
| 单 Agent 与 ReAct | Single Agent、ReAct，用于对照静态结构与交互闭环 | [Google Cloud · Agentic AI Design Patterns](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system) | [Single Agent SVG](https://docs.cloud.google.com/static/architecture/images/choose-design-pattern-agentic-ai-system-single-agent.svg) · [ReAct SVG](https://docs.cloud.google.com/static/architecture/images/choose-design-pattern-agentic-ai-system-react.svg) |
| GUI 交互 | Computer Use Model Flow，说明视觉观测与动作执行 | [Google · Gemini 2.5 Computer Use Model（How it works）](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-computer-use-model/) | [原图](https://storage.googleapis.com/gweb-uniblog-publish-prod/images/CTU-Diagram-RD4-V01.width-1200.format-webp.webp) |
| 任务级开销 | AgentSysBench 图 3–6，依次定位任务时延、组件耗时、Token 与状态规模 | [Chang 等 · From LLM Inference to Agentic Workloads（§4）](https://arxiv.org/html/2608.15127#S4) | [论文图表位置](https://arxiv.org/html/2608.15127#S4) |

## 写作与配图约定

- 正文核心资料约 20–25 项，工业界技术文章与工程资料约占 80%。每个技术小节选一到三篇主参考深入使用，其余作为延伸或交叉核对。
- 正文约 15–18 张主图。已有工业界原图优先用于解释公开实现，可将互补图组合成左右分图。统一架构、报告案例时序、状态寿命、恢复与终止和任务时间轴采用有针对性的白底矢量图。
- 定量图注明数据来自公开研究、解析公式或可复现实验，并记录版本、配置和统计口径。草图区段的相对长度只用于讲解图的结构。
