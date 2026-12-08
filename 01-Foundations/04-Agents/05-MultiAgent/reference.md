<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.5 Multi Agent

## 目录大纲

**大纲范围**　多 Agent 架构与组织、任务分工与动态委派、协同推理与决策、Agent 通信与协议、动态协作与组织演进、Multi-Agent Scaling 与能力边界。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为基础模型池，结合 VLM、Diffusion、Audio Model 和 World Model 等异构模型能力，以多模态智能视频创作为贯穿案例，逐步建立 Agent 组织、动态分工、协同推理、通信协议和组织优化机制。

**核心技术问题**　如何将多个具备独立能力、局部状态与决策过程的 Agent 组织为一个完整的智能计算系统，通过任务分工、信息交换、协同推理和动态组织实现系统级能力提升。

**写作原则**　技术原理是主线，论文是技术依据，案例是理解工具，仿真是分析手段。禁止以论文或框架的逐篇介绍代替技术原理的系统性阐述。

### 多 Agent 架构与组织

用任务依赖图和协作图对照集中式、分布式及层次化组织。

从单 Agent 计算结构出发，建立多 Agent 系统的统一计算图表示，解释 Agent 节点、协作关系、任务依赖、组织拓扑与执行机制。

核心知识点：Centralized、Decentralized、Hierarchical、Hybrid；任务依赖图与 Agent 协作图；消息驱动、事件驱动、同步与异步执行。

技术依据：AutoGen、MetaGPT、Orchestrator–Worker 等研究与工程实践。

可视化与仿真：典型协作拓扑、任务依赖图、同步和异步执行时序、通信连接复杂度。

### 任务分工与动态委派

把能力匹配、角色选择和任务委派放进同一个动态调度过程。

从固定角色分工演进到能力感知的任务路由，建立任务与 Agent 的映射模型，解释异构模型池中的能力选择与动态委派算法。

核心知识点：Role Specialization、Homogeneous 与 Heterogeneous Agents、Capability-aware Routing、Dynamic Delegation、Agent Selection、任务重分配。

技术依据：MetaGPT、DyLAN、Orchestrator–Worker 等代表性机制。

可视化与仿真：任务—Agent 能力矩阵、异构模型池路由、任务分配结构、Agent 负载分布。

### 协同推理与决策

跟踪不同角色如何交换证据、消解分歧并形成共同决策。

建立统一的 Agent 状态更新与信息聚合模型，解释并行聚合、迭代反馈、层次融合、协商仲裁等基础协同机制。

核心知识点：Voting、Aggregation、Multi-Agent Debate、Hierarchical Fusion、Shared State、Negotiation、Arbitration、Verification、Commit、Termination。

技术依据：Multi-Agent Debate、Mixture-of-Agents、DyLAN 等研究。

可视化与仿真：协同推理计算图、多轮反馈与修正、冲突处理状态机、协作轮次与成功率、错误传播与提前终止。

### Agent 通信与协议

比较消息表示、通信协议与潜空间通信的语义和系统成本。

从通信对象与信息表示出发，解释 Agent 之间的信息传递、任务交接、状态同步、能力访问与跨系统互操作，进一步介绍连续潜空间通信机制。

核心知识点：Message、Task、Artifact、Shared State；结构化消息；Request–Reply、Streaming、Publish–Subscribe；MCP 的能力发现和工具调用；A2A 的 Agent 发现、任务委派与状态管理；ANP、ACP、AGNTCY；Latent Communication、KV Cache Communication。

技术依据：MCP 与 A2A 官方规范、LatentMAS、KVCOMM 等研究。

可视化与仿真：通信技术分层、MCP 调用时序、A2A 任务状态机、共享工作空间、文本与潜空间通信结构、通信数据量与计算开销。

### 动态协作与组织演进

观察节点选择、连接优化和执行图生成如何随任务状态变化。

从静态组织演进到任务相关的动态协作图，解释 Agent 节点选择、通信连接优化、拓扑生成与架构搜索的基本原理及实现机制。

核心知识点：Dynamic Collaboration Graph、Node Selection、Edge Pruning、Topology Generation、Agentic Supernet、Architecture Search、动态组织更新。

技术依据：GPTSwarm、AgentPrune、G-Designer、MaAS、AgentNet 等研究。

可视化与仿真：动态组织结构演进、邻接矩阵热力图、节点激活、通信连接剪枝、任务相关协作图。

### Multi-Agent Scaling

结合多模态视频创作实例比较额外并行度、协调成本和结果质量。

建立质量、计算、通信、延迟约束下的统一分析模型，解释 Agent 数量、基础模型能力、交互轮次和组织结构对协作收益的影响。

核心知识点：Agent Scaling、Model Scaling、Interaction Scaling、Organization Scaling、Coordination Overhead、Error Amplification、Capability Saturation、Adaptive Scaling。

技术依据：Towards a Science of Scaling Agent Systems、Why Do Multi-Agent LLM Systems Fail?，以及前述协作算法的实验结果。

可视化与仿真：Agent 数量与通信开销、任务并行度与执行加速比、模型能力与协作收益、错误传播曲线、质量—成本 Pareto Frontier。

### 本节小结

多 Agent 协同的本质，是将多个模型驱动的计算实体，通过任务分工、信息交换、协同决策与动态组织形成系统级智能计算图。其能力受到模型能力、任务依赖、组织拓扑、通信机制与计算预算的共同约束。

## 章节定位与写作思路

**确实，上一版从概念罗列走向了论文罗列，两者都没有建立起真正的技术知识体系。** 如果按照上一版写下去，读者可能知道 GPTSwarm、MaAS、G-Designer、LatentMAS 分别做了什么，却仍然无法建立对多 Agent 协同技术的完整认知，更不知道如何独立设计一个多 Agent 系统。

你提出的这句话，应该成为《大模型系统》所有技术章节的共同写作原则：

**技术原理是主线，论文是技术依据，例子是理解工具，仿真是分析手段。**

| 写作要素 | 核心作用              | 应避免的问题    |
| ---- | ----------------- | --------- |
| 技术原理 | 建立知识体系，解释技术机制与演进  | 概念堆砌      |
| 论文研究 | 提供技术依据、代表性实现和研究证据 | 写成论文综述    |
| 贯穿案例 | 将抽象机制转化为具体执行过程    | 案例彼此割裂    |
| 仿真分析 | 揭示技术变量之间的关系与能力边界  | 为了展示数据而仿真 |

例如，第二章讲 Attention，不应该按照 Multi-Head Attention、DeepSeek、Qwen 等论文或模型逐篇介绍，而应该围绕特征表示、信息交互、计算复杂度、存储开销等技术维度展开。4.5 Multi Agent也应该采用相同的写作方法。

## 重新寻找多 Agent 协同的技术主线

我重新思考了一遍，多 Agent 协同实际上需要解决六个相互关联的技术问题。

![从任务可分解性到组织、角色、交互与扩展的主线](images/ScreenShot_2026-12-06_081816_140@2x.png)

多 Agent 协同的六个基础技术问题

![组织、分工、协同、通信、演进与扩展六个技术问题](images/ScreenShot_2026-12-06_090651_147@2x.png)

这六个问题才应该是正文的核心。AutoGen、DyLAN、G-Designer、MaAS、LatentMAS 等研究，都应该作为解决其中某个技术问题的代表性实现，自然融入对应的内容。

即使未来出现更先进的多 Agent 算法，这套知识体系也不需要推倒重写。

## 各小节详细写作安排

下面重点说明每个小节应该讲什么技术原理，论文如何融入，以及如何开展仿真。

### 多 Agent 架构与组织

**核心问题：如何将多个具备独立状态和决策能力的 Agent 组织成一个完整的计算系统？**

首先从单 Agent 的计算结构出发，引入多个 Agent 之间的任务依赖、信息依赖与执行依赖，建立多 Agent 系统的统一计算模型。

![单 Agent 与协调器分派子任务的多 Agent 执行方式](images/ScreenShot_2026-12-06_081957_386@2x.png)

正文重点包括：

- Agent 计算节点与协作关系。
- Centralized、Decentralized、Hierarchical、Hybrid 组织结构。
- 任务依赖图与 Agent 协作图。

- 同步与异步执行机制。
- 消息驱动与事件驱动机制。
- 局部状态与全局状态。

![任务依赖与 Agent 协作之间的映射](images/ScreenShot_2026-12-06_082011_340@2x.png)

同样的 Agent 节点，通过不同的组织方式形成不同的系统计算结构。

![独立、中心化、去中心化、层次化、混合及动态图拓扑](images/ScreenShot_2026-12-06_082035_078@2x.png)

这里应该建立一个贯穿全文的统一表达：

\\[ G_A=(V_A,E_A) \\]

其中节点表示 Agent 计算实体，边表示 Agent 之间的信息传递或协作依赖。

需要进一步解释，为什么 Agent 组织图可以是有环图，而展开到具体执行轮次后，可以形成具有时间依赖关系的计算图。

**论文依据：** AutoGen 用于说明消息驱动机制，MetaGPT 用于说明结构化工作流，Anthropic Multi-Agent Research System 用于说明中心化并行协作。三者都不需要独立成段进行完整论文解读。

**可视化与仿真：** 不同协作拓扑、同步与异步执行时间线、任务关键路径、Agent 数量与通信连接复杂度曲线。

### 任务分工与动态委派

**核心问题：给定一个复杂任务和一组具备不同能力的 Agent，如何确定任务与 Agent 之间的映射关系？**

4.2 解决的是如何规划和分解任务，本节解决的是任务已经分解或正在分解时，如何进行跨 Agent 分工。

这一点可以类比第二章 MoE 中的专家路由，但是 Agent 路由发生在任务级别。

任务级动态路由与异构 Agent 能力组合。

![按能力、成本和任务约束动态路由](images/ScreenShot_2026-12-06_090728_667@2x.png)

正文建议按照以下技术演进展开：

固定角色分工 → 能力感知路由 → 动态任务委派 → 执行反馈与重新分配。

核心知识包括角色专业化、同构与异构 Agent、能力描述、任务匹配、Dynamic Delegation、Agent Selection 和负载约束。

![同构角色与由 Dense、VLM、Diffusion 和世界模型组成的异构系统](images/ScreenShot_2026-12-06_082059_362@2x.png)

例如定义任务与 Agent 的匹配分数：

\\[ s\_{ij}=q\_{ij}-\lambda_c c\_{ij}-\lambda_t t\_{ij} \\]

其中 \\(q\_{ij}\\) 是任务与 Agent 的预期能力匹配得分，\\(c\_{ij}\\) 和 \\(t\_{ij}\\) 分别为归一化计算成本和延迟。

这就能够进一步介绍三种实际的任务分配算法：

| 实现方式                   | 技术原理                    |
| ---------------------- | ----------------------- |
| Rule-based Assignment  | 基于预定义角色、能力标签和规则进行分配     |
| Score-based Routing    | 根据任务特征与 Agent 能力评分选择执行者 |
| Model-based Delegation | 由模型根据任务状态动态生成委派决策       |

**论文依据：** MetaGPT、Orchestrator–Worker、DyLAN 等研究分别作为固定分工、动态委派和动态参与机制的代表性实现。

**可视化与仿真：** 任务—Agent 能力匹配矩阵热力图、不同模型池的任务分配结果、动态委派前后的负载分布、计算预算与路由策略变化曲线。

### 协同推理与决策

**核心问题：多个 Agent 已经完成各自的任务后，如何将分散的信息、推理结果和行动建议转化为系统级决策？**

这是整个多 Agent 协同中最核心的算法问题。

建议按照信息如何交互和融合，建立以下四种基础协同机制。

**并行聚合**

独立生成、投票或结果融合

**迭代反馈**

多轮交叉验证与推理修正

**层次融合**

逐层整合不同 Agent 的知识

**协商与仲裁**

冲突处理、验证与一致性提交

四种基础协同推理机制。实际系统可以混合使用。

![并行聚合、迭代反馈、层次融合与协商仲裁](images/ScreenShot_2026-12-06_090739_559@2x.png)

通过统一的状态更新方程描述不同协同算法：

\\[ s_i^{(r+1)} =F_i\left( s_i^{(r)}, \operatorname{Agg} \\{m\_{ji}^{(r)}\\} \right) \\]

其中 \\(s_i^{(r)}\\) 表示 Agent 的局部状态，\\(m\_{ji}^{(r)}\\) 表示来自其他 Agent 的消息，Agg 表示信息聚合机制，\\(F_i\\) 表示状态更新与决策过程。

改变消息来源、聚合函数、状态更新函数和终止条件，就可以得到不同的协同推理机制。

| 技术原理       | 代表性研究依据               |
| ---------- | --------------------- |
| 独立生成与结果聚合  | Self-Consistency      |
| 多轮交叉反馈     | Multi-Agent Debate    |
| 层次化信息融合    | Mixture-of-Agents     |
| 动态参与与提前终止  | DyLAN                 |
| 冲突处理与结构化反馈 | AutoGen、MetaGPT 等协作实践 |

这里论文只是为了证明不同机制如何实现，而不应该依次介绍每篇论文的背景、Methodology 和 Experiments。

此外，需要进一步解释 Shared State、Negotiation、Arbitration、Commit 和 Termination，形成完整的协同决策闭环。

![分镜、构图和色彩提案经冲突处理后提交共享状态](images/ScreenShot_2026-12-06_082127_404@2x.png)

**可视化与仿真：** 不同协同机制的计算图、协作轮次与任务成功率曲线、Agent 能力相关性与投票收益曲线、错误传播与验证机制、提前终止前后的执行轨迹。

![独立验证如何在依赖图中阻断错误传播](images/ScreenShot_2026-12-06_082147_848@2x.png)

### Agent 通信与协议

**核心问题：Agent 之间交换什么信息，通过什么机制交换，以及如何保证信息能够被正确理解和执行？**

这一节不能仅仅讲 MCP、A2A，也不能把 MCP、A2A 与潜空间通信放在同一个技术维度上进行简单对比。

建议从通信对象、信息表示、交互语义、协议和传输五个维度建立完整体系。

Agent 通信的技术分层示意，不是某个正式标准的协议栈，也不要求所有层严格对应。

#### 通信对象与信息表示

![从协作语义、接口和表示到交互模式与传输实现](images/ScreenShot_2026-12-06_090751_906@2x.png)

首先解释不同 Agent 之间到底需要传递什么。

| 信息对象         | 实际内容                       |
| ------------ | -------------------------- |
| Message      | 请求、推理结果、反馈、修改意见            |
| Task         | 任务目标、依赖、执行状态               |
| Artifact     | 代码、图片、视频、音频、结构化结果          |
| Shared State | 当前进度、全局约束、版本信息             |
| Latent State | Hidden State、KV Cache、连续特征 |

不同信息对象具有不同的生命周期、数据规模和处理开销。

![对话消息与共享任务状态、产物和决策的通信对比](images/ScreenShot_2026-12-06_082118_457@2x.png)

#### Agent 接口协议

在建立信息交换的基本认知后，再具体展开 MCP 和 A2A。

MCP 连接外部能力，A2A 连接独立 Agent 系统。

![Agent 之间经 A2A 交互，经 MCP 访问外部能力](images/ScreenShot_2026-12-06_090802_831@2x.png)

这里 MCP 要讲清楚 Host、Client、Server、能力发现、Schema、工具调用与结果返回；A2A 要讲清楚 Agent Card、Message、Task、Part、Artifact、异步任务状态与结果交付。

两种协议都要展示实际交互时序、结构化消息和最小实现代码。

ANP、ACP、AGNTCY 等作为扩展知识，不需要平行展开成多个框架教程。

#### 模型内部的潜空间通信

![离散文本通信与连续潜空间通信的计算路径](images/ScreenShot_2026-12-06_090811_867@2x.png)

潜空间通信应该保留，但没有必要独立成为一个正文小节。它的本质是改变 Agent 之间的信息表示与模型计算路径。

不同信息表示导致不同的跨 Agent 模型计算路径。

讲清楚为什么需要潜空间通信、连续状态如何对齐、KV Cache 如何传递，以及潜空间通信与普通 Cache 复用的区别。

LatentMAS、KVCOMM 等研究作为技术依据，而不是正文主线。

**可视化与仿真：** MCP 调用时序、A2A 任务状态机、共享工作空间的数据流、文本与潜空间通信计算图、通信字节数与额外 Prefill 开销曲线。

### 动态协作与组织演进

**核心问题：为什么所有任务不应该使用同一套 Agent 组织？协作结构如何根据当前任务和执行反馈进行调整？**

这里和 4.5.2 有明确区别：

- 4.5.2 是在可用 Agent 集合中进行任务分配。
- 4.5.5 是进一步改变 Agent 集合本身以及它们之间的协作关系。

可以用三个变量统一描述动态组织：

\\[ G_A^{(r)}=(V^{(r)},E^{(r)}) \\]

\\[ G_A^{(r+1)} =\mathcal{U}(G_A^{(r)},x,s^{(r)}) \\]

其中组织更新函数 \\(\mathcal U\\) 根据任务和当前执行状态，改变活动节点、通信连接与协作结构。

正文围绕四种技术机制展开。

**节点选择**

减少低价值 Agent 参与计算

**连接剪枝**

删除冗余信息传递路径

**拓扑生成**

根据任务产生新的协作图

**动态扩展**

根据执行反馈增加协作节点

![节点选择、连边剪枝、拓扑生成与动态扩展](images/ScreenShot_2026-12-06_090821_876@2x.png)

| 技术机制 | 实现路径                 | 代表论文依据              |
| ---- | -------------------- | ------------------- |
| 节点选择 | 根据贡献度与能力匹配选择活动 Agent | DyLAN               |
| 连接优化 | 参数化连接权重、采样、剪枝        | GPTSwarm、AgentPrune |
| 拓扑生成 | 根据任务特征生成邻接矩阵         | G-Designer          |
| 架构搜索 | 在协作算子与组织空间中选择子图      | MaAS                |
| 动态扩展 | 根据执行结果、失败和新任务调整组织    | AgentNet、动态任务图研究    |

这里应该重点解释选择算法、连接掩码、邻接矩阵、图生成和动态执行的具体实现逻辑。

不需要详细讲解这些论文中的所有训练过程，因为第三章已经承担了学习与优化算法的内容。

**可视化与仿真：** 动态协作图演变、邻接矩阵变化热力图、Agent 激活数量变化、通信边稀疏度与计算开销曲线、不同任务对应的组织结构。

![Agent 创建、分工、局部冲突修正与退出整合](images/ScreenShot_2026-12-06_082108_695@2x.png)

### Multi-Agent Scaling

**核心问题：在什么情况下，增加 Agent 数量和协作计算能够带来有效的能力提升？**

这一节应作为前面所有技术机制的统一分析，而不是独立创造一套脱离算法的仿真数据。

重点分析四种 Scaling 维度。

| Scaling 维度           | 主要变量             |
| -------------------- | ---------------- |
| Agent Scaling        | 参与协作的 Agent 数量   |
| Model Scaling        | 单个 Agent 的基础模型能力 |
| Interaction Scaling  | 交互轮次、推理深度、通信密度   |
| Organization Scaling | 协作拓扑、组织层次与动态程度   |

建立统一的计算开销模型：

\\[ C\_{\mathrm{total}}= C\_{\mathrm{task}}+ C\_{\mathrm{coord}}+ C\_{\mathrm{verify}}+ C\_{\mathrm{retry}} \\]

然后分别分析任务可分解性、基础模型能力、错误相关性、协调开销对最终收益的影响。

![Coordinator 与 Worker 的 Prefill、Decode、消息交换和等待时序](images/ScreenShot_2026-12-06_082209_554@2x.png)

#### 建议仿真：组织结构与协作规模

#### 动态协作图的通信成本分析

![全连接图与稀疏图的通信 Token 成本仿真](images/ScreenShot_2026-12-06_090852_668@2x.png)

Agent 数量

11

保留通信连接比例

25%

协作轮数

135

单条消息 Tokens

1285121K

全连接协作图

**168,960**

消息传递 Tokens

稀疏协作图

**43,008**

消息传递 Tokens

全连接

稀疏连接

理论通信量分析。上方拓扑仅为稀疏连接示意，数值按目标连接比例计算；不包含历史消息重读，也不假设剪枝后推理质量保持不变。

这种仿真的价值，在于它将 4.5.5 的连接优化机制直接映射成了系统计算成本，而不是孤立地展示一张曲线。

**论文依据：** Towards a Science of Scaling Agent Systems、Why Do Multi-Agent LLM Systems Fail?，以及前面各协同算法的实际评估结果。

需要特别区分理论推导、论文数据重绘、可复现模型实验三种证据来源。

## 建立一个贯穿全文的实现案例

上一版的案例仍然比较零散。我建议整篇文章使用同一个复杂任务，例如**多模态智能视频创作**，在六个小节中不断演进其系统架构。

这个任务既能体现 LLM 的推理决策，也能够自然引入 VLM、Diffusion、Audio Model 等模型能力。

**4.5.1 建立组织**

创建分镜、视觉、视频、音频 Agent

**4.5.2 实现分工**

根据任务特征选择所需能力与模型

**4.5.3 实现协同**

分镜、视觉和生成结果相互反馈

**4.5.4 实现通信**

A2A 委派任务，MCP 调用模型工具

**4.5.5 动态演进**

发现视觉一致性问题，增加验证 Agent

**4.5.6 优化规模**

根据质量、延迟和成本选择协作结构

同一个多模态任务逐步引入六类技术机制，而不是每节更换一个独立案例。

![同一视频创作案例逐步引入六类协作机制](images/ScreenShot_2026-12-06_090905_608@2x.png)

这样读者阅读完整篇文章，就相当于理解了一个 Multi-Agent 系统从最简单的固定架构，到具备动态分工、通信、协同和优化能力的完整实现过程。

贯穿案例不需要声称实现了一个真实的视频生成产品。可以提供可运行的简化 Agent 协作程序，并使用真实模型接口或模拟执行器完成机制验证。

## 如何避免再次写成论文综述

我建议正式撰写正文时，对每一种重要技术机制遵循统一的展开顺序：

注意，这不是要求每个技术点机械地设置六个小标题，而是保证正文的知识逻辑符合这个顺序。

## 最终评价

| 评价维度     | 原始 PLAN | V2.0 论文导向 | V3.0 技术原理导向 |
| -------- | ------- | --------- | ----------- |
| 知识体系完整性  | 7.5     | 8.5       | 9.5         |
| 技术原理深度   | 6.5     | 8.0       | 9.3         |
| 最新技术覆盖   | 7.0     | 9.5       | 9.3         |
| 算法与工程实现  | 6.5     | 9.0       | 9.2         |
| 教材逻辑与可读性 | 7.5     | 7.0       | 9.5         |
| 仿真与可视化   | 6.5     | 8.5       | 9.3         |
| 长期知识价值   | 7.5     | 7.5       | 9.5         |
| **综合评分** | **7.0** | **8.3**   | **9.4**     |

**Gate 1：建议 READY，进入 Reference 阶段。**

这一次我做了两个主动的结构调整：将任务分工与动态组织拆开，将潜空间通信合并到通信技术体系中。目的是建立互相独立又能够逐步演进的技术知识结构。此次主要解决 PLAN 的组织逻辑，并没有重新逐篇验证最新论文和协议版本，这部分仍应在 Reference 阶段完成；上面的仿真也仅为理论分析，并非实际模型测试。

我认为最终这一版最重要的检验标准是：

**即使将正文中所有论文的名字删除，文章仍然能够形成完整、自洽、具有技术深度的知识体系；再将论文、案例和仿真加入之后，文章的技术依据、可理解性和工程价值能够进一步提升。**

这才是技术教材与论文综述之间最根本的区别。

## 关联章节

- 第三章：Agentic RL 与协作策略学习
- 4.1 Agent 计算范式
- 4.2 Planng 与 Decision
- 4.3 上下文与知识增强
- 4.4 Memory 与 Experience
- 第十四章：大模型推理引擎
- 15.7 Agent 分布式计算

## REFERENCE 资料与阅读定位

- **官方规范** [Model Context Protocol 2025-11-25 — Architecture](<https://modelcontextprotocol.io/specification/2025-11-25/architecture>) — 定位 Host、Client、Server 与连接能力发现；工具执行入口见 Server Tools。

- **官方工程文章** [Anthropic，How We Built Our Multi-Agent Research System](<https://www.anthropic.com/engineering/built-multi-agent-research-system>) — 带主 Agent 的 Orchestrator–Worker、并行检索、交接和评价条件。

- **原始论文** [Improving Factuality and Reasoning in Language Models through Multiagent Debate](<https://arxiv.org/abs/2305.14325>) — 看多个角色的生成、多轮意见交换和聚合，不把多次调用归因于拓扑本身。

- **原始论文** [Mixture-of-Agents Enhances Large Language Model Capabilities](<https://arxiv.org/abs/2406.04692>) — 定位每层 proposer 与 aggregator 交接以及额外调用开销。

- **原始论文** [A Dynamic LLM-Powered Agent Network for Task-Oriented Agent Collaboration（DyLAN）](<https://arxiv.org/abs/2310.02170>) — 动态参与、早停和贡献度估计，说明活动节点如何随任务改变。

- **原始论文** [Language Agents as Optimizable Graphs（GPTSwarm）](<https://arxiv.org/abs/2402.16823>) — 读 Agent 节点与边的表示以及图连接优化目标。

- **原始论文** [Cut the Crap: An Economical Communication Pipeline for LLM-based Multi-Agent Systems（AgentPrune）](<https://arxiv.org/abs/2410.02506>) — 查通信边剪枝和成本–质量对照。

- **原始论文** [G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks](<https://arxiv.org/abs/2410.11782>) — 查看图生成的任务条件与通信拓扑约束。

- **原始论文** [Latent Collaboration in Multi-Agent Systems（LatentMAS）](<https://arxiv.org/abs/2511.20639>) — 定位链式协作中潜状态传递与文本接口的区别。

- **原始论文** [AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors](<https://arxiv.org/abs/2308.10848>) — 追踪招募、协同决策、执行与评价四个阶段。

- **原始论文** [KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems](<https://arxiv.org/abs/2510.12872>) — 定位跨上下文 KV 缓存复用与通信范围，区别文本消息交换与模型内部状态重用。

- **原始论文** [AgentNet: Decentralized Evolutionary Coordination for LLM-based Multi-Agent Systems](<https://arxiv.org/abs/2504.00587>) — 核对分布式组织和任务委派，比较拓扑演进与协作成功率。

- **原始论文** [Multi-agent Architecture Search via Agentic Supernet（MaAS）](<https://arxiv.org/abs/2502.04180>) — 查 Agentic Supernet 中算子及子图选择，区分架构搜索和运行时任务转发。

- **原始论文** [Wu 等，AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation（2023）](<https://arxiv.org/html/2308.08155>) — §2.1 Conversable Agents、§2.2 Conversation Programming。查对话代理的角色、自动回复和编排方式，区分协调拓扑与底层模型调用。

- **原始论文** [Hong 等，MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework（ICLR 2024）](<https://arxiv.org/html/2308.00352>) — 方法段的 SOP、带角色的结构化协作和消息传递。查标准作业流程、角色与结构化消息，观察交接的中间产物如何限制分工与协同。

- **原始论文** [Towards a Science of Scaling Agent Systems（2025）](<https://arxiv.org/html/2512.08296>) — 「Scaling Laws and Coordination Mechanisms」和「Communication vs. Coordination」。读取拓扑、任务与协调成本分析，按不同组织、可并行性与交互预算解释扩展收益。

- **官方协议** [Agent2Agent Protocol，Specification](<https://a2a-protocol.org/latest/specification/>) — 数据模型中的 Agent Card、Task、Message、Artifact 及核心操作。按 Agent Card、Task、Message 和 Artifact 核对能力描述、跨 Agent 状态和交付物语义；版本以规范页为准。
