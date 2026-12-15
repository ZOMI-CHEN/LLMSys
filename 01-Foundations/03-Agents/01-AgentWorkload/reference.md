<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.1 Agent 循环与决策

从单次模型推理出发，解释外部行动怎样改变环境、观测怎样影响下一次选择。报告缺页用于三轮循环、函数调用与任务成本。规划用多来源研究，搜索用算术与购物环境，验证用代码测试；多模态分别用浏览器、音视频制作和机器人抓取。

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

[LLMSys Agent 参考架构](images/agent-reference-architecture.png)（[draw.io 源稿](images/agent-reference-architecture.drawio)）展示 Instructions、Memory、Session 如何参与 Context 装配，以及推理结果如何经 Action Control 到达工具、代码运行时和环境。重绘图标出 Context Builder 到 Model 的方向，并分别绘出观测回流和验收后的交付出口。

### 逐轮模型调用与环境反馈

[报告缺页的调用时序](images/agent-missing-page-sequence.png)（[draw.io 源稿](images/agent-missing-page-sequence.drawio)）按 Harness、Model、Tool 三条泳道展开。模型先选择 `read_page`，Harness 执行并收到 `PAGE_MISSING`，下一轮随错误反馈改为 `search_report`，第三轮带入替代证据并进入核验。时序图还标出第三轮输出和验收去向。

以 Codex CLI 公开实现讲解 `instructions`、`tools`、`input` 的组装方式。为缺页案例采集三轮脱敏 JSON，逐轮标出新增工具结果、输入和输出 Token、可复用前缀、可观测的缓存命中量与下一步行动。解释追加式历史如何形成复用前缀，以及 Compaction 如何同时影响输入长度和前缀复用。公开 API 示例和本书实验日志分别注明出处。 [OpenAI · Unrolling the Codex Agent Loop（The agent loop、Model inference、Performance considerations）](https://openai.com/index/unrolling-the-codex-agent-loop/#the-agent-loop)

### 状态生命周期

[Agent 状态的生命周期](images/agent-state-lifecycle.png)（[draw.io 源稿](images/agent-state-lifecycle.drawio)）展示同一任务跨两个 Session 的一种执行方式。Context 随调用新增内容并可能压缩，任务文件和跨会话记忆延续，KV Cache 在示例的暂停区间被驱逐。重绘图分别标出各 Session 的日志写入区间和历史可回读范围。

用 AgentSysBench 的口径区分 Performance State（如可重算的 KV Cache）、Correctness State（如续跑所需的文件和任务进度）以及 Active Working Set（如编译和测试期间的临时内存）。再说明持久化 Session 事件、当轮 Context 与跨会话 Memory 的用途。 [AgentSysBench §4.3，图 6](https://arxiv.org/html/2608.15127#S4.SS3) · [Anthropic · The Components of Agent Memory](https://www.anthropic.com/research/components-of-agent-memory)

## 工具增强与自主执行

### 从结构化调用到按需发现

用 `read_page` 的 JSON Schema、模型返回的工具名和参数、Harness 校验与路由、工具返回和回填 ID 串起一次调用。随后讲 MCP 如何标准化能力接入，以及工具数量扩大后，按需发现如何改变进入 Context 的工具定义数量。

[Agent 工具机制的运行关系](images/agent-tool-capabilities.png)（[draw.io 源稿](images/agent-tool-capabilities.drawio)）将 Function Calling、MCP、Tool Discovery、Programmatic Tool Calling 和 Agent Skills 分别对应动作表达、能力连接、上下文开销、执行开销和能力复用。图中区分技能加载、工具发现、直接执行和程序化执行。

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

[环境反馈驱动的恢复与终止](images/agent-recovery-decision.png)（[draw.io 源稿](images/agent-recovery-decision.drawio)）将暂态错误、数据缺失、计划失效和有效结果映射为重试、替代路径、重规划和继续。执行前检查权限和预算，并区分成功交付、等待授权、部分交付与失败。报告案例以证据能否支持结论作为独立验收条件。

### 持续执行与 Harness 取舍

以 Coding Agent 的生成、执行测试、反馈修订和交接为例，解释如何保留产物与验证记录。Anthropic 的长周期开发实验中，Sonnet 4.5 的部分上下文行为促成了 Context Reset，换用 Opus 4.5 后该 Harness 移除了主动 Reset，并继续使用 SDK 的自动 Compaction。以这一具体设置引出模型能力与 Harness 模块的边际收益，将实验设计放在任务级计算一节。 [Anthropic · Harness Design for Long-Running Application Development（Why naive implementations fall short）](https://www.anthropic.com/research/harness-design-long-running-apps) · [OpenAI · Harness Engineering（Enforcing architecture and taste）](https://openai.com/index/harness-engineering/) · [METR · Measuring AI Ability to Complete Long Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)

## 多模态与环境交互

从浏览器筛选文档开始，解释界面状态变化。以教学视频的分镜、配音、关键帧评价和局部重生成说明异构计算；以机器人抓杯子说明预测式决策。追踪截图或视觉观测进入模型、结构化 GUI 动作经 Harness 下发、环境更新并返回新截图的闭环。若引入世界模型，用独立分支画出预测反馈，标注它的输入、用途与误差，最终验收仍以真实环境观测为依据。 [Google · Gemini 2.5 Computer Use Model](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-computer-use-model/) · [NVIDIA Cosmos](https://www.nvidia.com/en-us/ai/cosmos/)

## Agent 任务级计算

### 异构执行轨迹与开销

[异构 Agent 计算时间轴](images/agent-workload-timeline.png)（[draw.io 源稿](images/agent-workload-timeline.drawio)）用泳道表示 Prefill、Decode、Tool/API、CPU Sandbox、可选视觉或生成模型，以及跨阶段保留的任务状态。正文保留示意图，并在同一小节按真实 Trace 的时间戳生成独立的实测时间轴，区分执行、等待和可重叠区间。服务端阶段不可观测时，用整段模型调用时长或明确标记的估算，保留实际观测到的时间粒度。

用 AgentSysBench 公开资料和报告案例的可执行日志对照端到端时延、组件时长、Token 消耗及状态规模。串行路径可累加各阶段时长，并行执行以依赖图的关键路径和实际等待计算任务时延。用论文 §3.3 的观测字段组织 Trace 采集，结合 §7 解释长时间空闲但状态仍驻留的现象。 [AgentSysBench §3.3、§4 图 3–6、§7](https://arxiv.org/html/2608.15127#S4)

### Model 与 Harness 联合实验

| 实验组 | Agent 架构 |
| --- | --- |
| A | 基础 Model + Tool Loop |
| B | A + Context 与 Memory 管理 |
| C | B + 显式 Planner |
| D | C + 独立 Verifier 与 Recovery |

采用 NB-small 和 NB-expanded 两种有限动作分类策略，在同一批合成任务上比较 A–D。任务集覆盖简单核验、中等复杂度的缺页恢复和长周期任务。扫描模型调用次数、Token 与工具调用预算，记录成功率、任务时延、模型和工具调用量、计算成本。按任务复杂度和预算轴绘制仿真成功率与成本的 Pareto 前沿，检验额外模块何时带来收益。报告组合增量时说明 Verifier 与 Recovery 同时加入，固定其余模块，分别关闭历史截短、路线记忆、规划、逐字段核验和过期恢复，计算配对消融。

LLMSys 的 Dense 与 MoE 参考模型用于按冻结规格做计算成本映射。以可运行模型的 Trace 和验收结果评估任务质量，将参考模型的计算曲线标为解析估算。A–D 的排序及 Dense 与 MoE 的质量差异均由实验问题驱动。

## 工业界配图与阅读定位

下表索引第三方配图的原文位置。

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

## 正文配图与算例定位

| 正文位置 | 本地图与原始位置 | 读图重点 |
| --- | --- | --- |
| 从大模型到 Agent | [双分图](images/anthropic-agent-overview.png) · [draw.io 合版源稿](images/anthropic-agent-overview.drawio) · [Anthropic 原文](https://www.anthropic.com/research/building-effective-agents) | 左右对照能力入口与环境反馈 |
| 工具机制 | [传统 MCP](images/mcp.png) · [按需发现](images/anthropic-tool-search-context.png) · [程序化调用](images/programmatic.png) | 协议端工具清单、请求中的定义和代码执行边界，原文与直链见上表 |
| 规划与行动 | [并行 Workflow](images/parallel.png) · [ReAct 子图 a](images/react-hotpot.png) · [ReAct 子图 b](images/react-alfworld.png) · [论文 PDF v3 第 2 页图 1](https://arxiv.org/pdf/2210.03629v3#page=2) | HotpotQA 和 ALFWorld 两个完整面板共用一个正文图号 |
| 依赖图 | [LLMCompiler](images/llmcompiler.png) · [v3 第 4 页图 2](https://arxiv.org/pdf/2312.04511v3#page=4) | 结果替换占位符后解锁下游调用 |
| 多候选搜索 | [教学拓扑](images/search-topologies.png) · [draw.io 重绘源稿](images/search-topologies.drawio) · [ToT 原文 v2 第 2 页图 1](https://arxiv.org/pdf/2305.10601v2#page=2) · [LATS](images/lats.png) · [v2 第 3 页图 2](https://arxiv.org/pdf/2310.04406v2#page=3) | 中间状态评价、环境观测与价值回传 |
| 验证与生成 | [Evaluator–Optimizer](images/evaluator.png) · [Gemini Computer Use](images/gemini.webp) · [多模态生成](images/multimodal-generation.drawio) | 评价改变下一步行动；浏览器返回新观测；生成失败局部重做 |
| 异构执行 | [AgentSysBench](images/agentsysbench.png) · [v1 第 6 页图 4](https://arxiv.org/pdf/2608.15127v1#page=6) · [本地实测时间轴](images/decision-curves.html#trace) | 分别读取研究中的组件占比和本地事件的微秒计时 |
| 解析计算 | [Context](images/decision-curves.html#context) · [工具定义](images/decision-curves.html#tools) · [并行度](images/decision-curves.html#dag) · [候选覆盖](images/decision-curves.html#search) · [搜索宽度](images/decision-curves.html#width) · [重试](images/decision-curves.html#reliability) | 参数与假设在对应小节给出 |
| 控制策略仿真 | [通过率–成本前沿](images/decision-curves.html#pareto) · [独立模块消融](images/agent-ablation.csv) · [仿真脚本](images/agent-lab.py) | 种子 410、720 个配对任务；消融固定在 240 个中等任务与 12 次调用预算 |

正文所用的论文图由指定版本 PDF 按 360 DPI 裁出，图内保留原标注。ToT v2 标注 CC BY 4.0；LATS v2、LLMCompiler v3 与 AgentSysBench v1 页面标注 arXiv 非独占分发许可。厂商图按官方资源保留署名。正式出版的第三方图使用权限仍需按出版方式核对。[ToT 版本与许可](https://arxiv.org/html/2305.10601) · [LATS 版本](https://arxiv.org/html/2310.04406v2) · [LLMCompiler 版本](https://arxiv.org/html/2312.04511v3) · [AgentSysBench 版本](https://arxiv.org/html/2608.15127)

## 本版实验与复现

以相同报告核验任务对照验证预算、重试相关性和执行恢复。显式过期标记案例作为历史对照，主实验可切换到未标明过期的旧版本。模型内部缓存和算子推导归 4.2。

[统一报告快照](images/report-fixture.json) · [首要实验入口](images/chapter-labs.html#search) · [对照实验入口](images/chapter-labs.html#budget) · [数值校验](images/chapter-labs-check.mjs)

## 正文配图去向

| 正文位置 | 图稿与用途 |
| --- | --- |
| 开篇 | [总览](images/chapter-agent-system.svg) · [源稿](images/chapter-agent-system.drawio)。从运行时决策回到跨任务评价。 |
| Agent 架构与核心组件 | [参考架构](images/agent-reference-architecture.png) · [源稿](images/agent-reference-architecture.drawio)。跟踪动作、执行和观测的职责。 |
| 逐轮模型调用与环境反馈 | [三轮缺页时序](images/agent-missing-page-sequence.png) · [源稿](images/agent-missing-page-sequence.drawio)。由 `PAGE_MISSING` 进入下一轮并改查同版附件。 |
| ToT 与 LATS 搜索机制 | [搜索拓扑](images/search-topologies.png)在前节正文。Yao 等 ToT arXiv v2 Figure 1 [原图](images/tot.png)在本节展开区，[论文出处](https://arxiv.org/html/2305.10601v2#S1.F1)。Zhou 等 LATS arXiv v2 Figure 2 [原图](images/lats.png)留在正文，[论文出处](https://arxiv.org/abs/2310.04406v2)。 |
| Recovery 与 Termination | [恢复决策](images/agent-recovery-decision.png) · [源稿](images/agent-recovery-decision.drawio)。换源仍无证据时，交付保留未核验字段。 |

## 资料与阅读定位

以下资料按正文首次引用顺序排列。每条注明可核对的机制、数据或原图位置。

- **工程文章** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 区分 Workflow 与 Agent，定位并行、路由及 Evaluator–Optimizer 原图。
- **工程文章** [Scaling Managed Agents: Decoupling the Brain from the Hands](<https://www.anthropic.com/research/managed-agents>) — 核对 Harness、Session 与 Sandbox 的接口及生命周期。
- **工程文章** [Unrolling the Codex Agent Loop](<https://openai.com/index/unrolling-the-codex-agent-loop/#model-inference>) — 定位 Codex 单轮请求的角色、工具定义、调用和结果回填。
- **技术报告** [From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems](<https://arxiv.org/html/2608.15127#S4.SS3>) — 查看 AgentSysBench 的状态分类及 Figures 3–4 的时延分布与组件分解。
- **工程文章** [The Components of Agent Memory](<https://www.anthropic.com/research/components-of-agent-memory>) — 比较交互记录、记忆笔记与上下文注入的层次。
- **协议规范** [Server Features: Tools](<https://modelcontextprotocol.io/specification/2025-11-25/server/tools>) — 核查 2025-11-25 版工具发现和调用字段。
- **工程文章** [Code Execution with MCP: Building More Efficient Agents](<https://www.anthropic.com/research/code-execution-with-mcp>) — 比较从模型逐次调工具与在代码环境中批量执行。
- **工程文章** [Introducing Advanced Tool Use on the Claude Developer Platform](<https://www.anthropic.com/research/advanced-tool-use>) — 定位 Tool Search 的 200K token 案例和 Programmatic Tool Calling 流程。
- **工程文章** [Equipping Agents for the Real World with Agent Skills](<https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills>) — 核查技能声明、按需载入及可执行资源的分工。
- **架构文档** [Choose a Design Pattern for Your Agentic AI System](<https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system>) — 定位预设流程、路由和编排模式。
- **原始论文** [ReAct: Synergizing Reasoning and Acting in Language Models](<https://arxiv.org/abs/2210.03629>) — 对照 HotpotQA 的工具观测与 ALFWorld 的状态轨迹。
- **原始论文** [An LLM Compiler for Parallel Function Calling](<https://arxiv.org/html/2312.04511#S3>) — 追踪 Planner、Task Fetching Unit 和 Executor 的依赖调度。
- **技术文章** [Introducing Deep Research and Deep Research Max](<https://blog.google/innovation-and-ai/models-and-research/gemini-models/next-Generation-gemini-deep-research/>) — 查看 Deep Research 产品公开的研究、分析和报告能力及测试条件。
- **接口文档** [Reasoning Models](<https://platform.openai.com/docs/guides/reasoning>) — 核查 API 中推理 token 的计数和可见范围。
- **接口文档** [Gemini Thinking](<https://ai.google.dev/gemini-api/docs/thinking>) — 核查 Thinking Budget 的接口和模型适用范围。
- **原始论文** [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](<https://arxiv.org/abs/2305.10601v2>) — 从 Figure 1 切入，核对搜索宽度和 24 点任务。
- **原始论文** [Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models](<https://arxiv.org/abs/2310.04406v2>) — 用 Figure 2 追踪环境反馈、反思与价值回传。
- **工程文章** [Harness Engineering: Leveraging Codex in an Agent-First World](<https://openai.com/index/harness-engineering/>) — 查看可执行约束和独立环境验证在开发流程中的位置。
- **工程文章** [Harness Design for Long-Running Application Development](<https://www.anthropic.com/research/harness-design-long-running-apps>) — 比较 Sonnet 4.5 和 Opus 4.5 与 Context Reset 的配合。
- **技术报告** [Measuring AI Ability to Complete Long Tasks](<https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/>) — 核查任务时间跨度指标与评测条件。
- **工程文章** [Introducing the Gemini 2.5 Computer Use Model](<https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-computer-use-model/>) — 定位截图返回、操作解析与客户端调用示意。
- **官方文档** [NVIDIA Cosmos World Foundation Models](<https://www.nvidia.com/en-us/ai/cosmos/>) — 了解世界基础模型与物理场景预测。
- **项目规范** [LLMSys 贯穿参考模型技术规格](<../../../model-spec.md>) — 核对贯穿模型配置和任务成本估算的规格基础。

ToT v2 Figure 1 以原图使用，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

## 应用操作案例

[三条应用执行路径的源图](images/app-execution-paths.drawio)与[预览](images/app-execution-paths.png)。Codex 的界面观察、点击与输入见 [Codex for (almost) everything](https://openai.com/index/codex-for-almost-everything/)。
