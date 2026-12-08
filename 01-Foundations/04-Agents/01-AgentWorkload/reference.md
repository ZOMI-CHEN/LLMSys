<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.1 Agent 计算范式

## 目录大纲

**大纲范围**　计算范式：Generative Inference、Reasoning Inference、Agentic Computing；计算抽象：Observe、State、Reason、Act、Feedback、Agent Harness；执行模式：Workflow、Dynamic Execution、Event-driven Execution；多模态与异构模型交互；长周期任务、Session、Persistent State；Agentic Workload、Task-level Performance。

**贯穿模型写作切入点**　基于 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，构建 Coding Agent 与多模态视频生成 Agent 的任务执行轨迹，分析模型调用、上下文增长、缓存复用、工具等待、异构模型生成和任务状态变化，建立从模型级、Step 级到 Task 级的统一性能模型，并通过执行拓扑图、时序图、性能曲线和热力图展示计算负载的动态演进。

### 从模型推理到 Agent 计算

从开环模型生成和推理时计算扩展引出闭环任务，再区分 Token、Step 与 Task 三种计量粒度。

单次生成、推理时计算扩展、开环生成与闭环计算、Token-level 到 Task-level Computing。

### Agent 的统一计算抽象

将模型、Harness 和环境写入统一状态转移，说明观测、反馈及任务终止如何进入执行循环。

Observation、State、Reasoning、Action、Environment、Feedback、Termination、Agent Harness，建立统一任务状态与执行轨迹的数学表达。

### Workflow 与自主执行

沿任务状态说明固定工作流、动态调度与事件驱动的执行差别。

Fixed Workflow、Conditional Workflow、Dynamic Execution、Event-driven Execution、Human-in-the-loop，解释任务级计算图的动态演进。

### 多模态与异构 Agent

结合视频创作案例，追踪 LLM 、视觉模型和生成模块之间的异 Step 据交接。

LLM、VLM、Diffusion、Audio LM、World Model 与 VLA 的组合执行，比较数字环境、生成环境与物理环境下的 Agent 计算负载。

### 长周期与持续任务执行

以 Session 为边界追踪持久状态、前缀复用、工具等待和任务重试。

Request、Step、Trajectory、Session、Task，分析上下文增长、任务状态、暂停与恢复、执行预算以及持续任务计算过程。

### Agent 计算负载与性能分析

分别计算模型耗时、工具耗时和关键路径，比较模型加速对任务总延迟的实际贡献。

模型级、Step 级和 Task 级性能指标，分析累计 Prefill 计算、KV Cache 复用、工具等待、任务成功率、端到端延迟和异构模型负载。

### 本节小结

总结 Agent 从单次模型生成向动态、状态化、闭环任务计算的演进，建立第四章任务规划、上下文增强、记忆、协同和自我进化的统一基础，并引出 Agentic Infra 的系统需求。

我认为整节文章最值得强调的核心思想是：

> 大模型改变了信息生成的计算方式，而 Agent 进一步改变了计算的组织方式：从固定模型计算图上的单次推理，演进为由任务目标驱动、环境反馈控制、运行状态持续变化的动态计算过程。

## 章节定位与写作思路

作为《大模型系统》第四章的开篇，4.1 不应该写成一篇传统的 Agent 入门教程，也不应该只是介绍 ReAct、工具调用、任务规划和记忆机制，而应该站在大模型系统的视角，解释 **Agent 如何将单次模型推理转变为面向任务的、持续交互的、动态反馈的计算过程**。

本节最重要的修改，是从介绍 Agent 的组成模块，转向解释 Agent 带来的计算范式变化。工具、记忆、规划和多 Agent 协作都应该服务于这条主线，而不是成为本节分别深入讲解的知识模块。

图 1：Agent 计算范式在全书中的承上启下关系

![Agent 计算范式在全书中的承上启下关系](images/ScreenShot_2026-12-06_005217_917@2x.png)

简单来说：

- 第三章关注 **Learning**：Agent 的能力从哪里来。
- 第四章关注 **Execution Logic**：Agent 如何使用能力完成任务。
- 第十五章关注 **Execution System**：如何高效地部署、调度和执行 Agent。

尤其是 Observe、Action、Trajectory 等概念，在 3.8 已经出现。本节可以复用这些概念，但不应该再次介绍奖励函数、Credit Assignment、Rollout 训练和策略梯度。

## 2026—2028 年值得融入的技术趋势

这次检索中，我认为有几项技术发展特别值得纳入 4.1，而且它们比传统 Agent 教程中的 ReAct、Prompt Chaining 更符合《大模型系统》的定位。

| 技术演进               | 核心变化                | 建议融入的位置    |
| ------------------ | ------------------- | ---------- |
| Request → Session  | 从单次请求变成持续任务会话       | 计算范式演进     |
| Agent Harness      | 模型与任务执行循环逐渐解耦       | Agent 计算抽象 |
| Long-running Agent | 跨上下文窗口、跨会话持续执行      | 长周期任务      |
| Event-driven Agent | 从连续生成转向事件触发与状态恢复    | 执行模式       |
| Multimodal Agent   | 从文本工具扩展到视觉、语音和生成模型  | 多模态计算      |
| Agentic Workload   | 从 Token 吞吐转向任务级性能分析 | 计算负载与仿真    |
| Test-time Compute  | 从固定生成预算转向任务驱动的动态预算  | 计算范式演进     |

其中有四份较新的研究尤其值得参考。

**1. MLPerf 正式关注 Agentic Inference。** 2026 年 7 月，MLCommons 介绍了面向 Agentic Inference 的基准工作，强调上下文增长、KV Cache 复用、可变输出长度和多轮请求依赖。这说明 Agent 已经不仅仅是应用层概念，也是新的推理工作负载。

[image](https://www.google.com/s2/favicons?domain=https://mlcommons.org\&sz=32)

MLCommons

**2. 从请求级到会话级的负载分析。** 哈佛大学系统研究团队于 2026 年 11 月介绍了真实 Coding Agent 流量研究 *From Requests to Sessions*，将持续增长的上下文和重复模型调用作为分析对象。

[image](https://www.google.com/s2/favicons?domain=https://systems.seas.harvard.edu\&sz=32)

Harvard Systems Group

**3. Agent 负载的异构性。** 2026 年 8 月的预印本 *From LLM Inference to Agentic Workloads* 提出了 AgentSysBench，研究模型推理、检索、Sandbox 等组件的资源差异、会话空闲和控制开销。这与本节的系统分析高度相关。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

**4. Agent Harness 的独立演进。** Anthropic 在 2026 年公开的 Managed Agents 架构，将 Session、Harness 和 Sandbox 分离。这意味着模型本身与 Agent 执行系统并不一定紧密绑定，可以独立演进。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

Anthropic+1

这些内容不应该单独写一个「未来趋势」小节，而应该自然融入下面的正文结构。至于 2027—2028 年的演进方向，应作为基于当前架构趋势的推演，而不是已经得到验证的事实。

## 各小节详细写作安排

建议正文采用 **6 个小节**，整体逻辑如下：

### 从模型推理到 Agent 计算

**核心问题：为什么大模型具备生成能力之后，还需要 Agent？**

这是整节文章的起点。不要从 Agent 的历史定义开始，而应该从计算模式的演进开始。

#### 主要知识点

- 单次模型推理（Single-pass Inference）
- 自回归与非自回归生成（Generative Inference）
- 推理时计算扩展（Test-time Compute）
- 智能体计算（Agentic Computing）
- 开环生成与闭环任务执行
- Token-level、Step-level 与 Task-level Computing

需要解释，Reasoning Model 与 Agent 并不是同一个概念。模型可以进行长时间推理，但不一定主动调用工具或改变外部环境；Agent 也可以使用不具备复杂内部推理能力的模型来执行任务。

#### 建议配图：大模型计算范式演进

图 2：从单次生成、模型内部推理到外部环境闭环计算

![从单次生成、模型内部推理到外部环境闭环计算](images/ScreenShot_2026-12-06_005312_467@2x.png)

这里还需要强调，对于 Diffusion 模型，去噪过程本身虽然是迭代计算，但迭代生成不等于 Agent。只有当生成结果进入任务状态、影响后续决策，并可能触发新的行动时，才形成 Agent 式的任务闭环。

**本小节的结论：Agent 不是一种特定的神经网络架构，而是一种组织模型、状态、行动和环境的计算范式。**

### Agent 的统一计算抽象

**核心问题：Agent 的最小计算单元是什么？**

这是本节理论部分的核心。建议建立一套可以贯穿整个第四章的数学符号，而不是简单罗列 Agent 的几个模块。

#### 主要知识点

- Observation：环境观测
- State：任务状态
- Reasoning & Decision：模型推理与决策
- Action：行动与工具调用
- Environment：外部执行环境
- Feedback：行动结果与状态更新
- Termination：任务停止条件
- Agent Harness：组织计算闭环的控制逻辑

#### 统一数学表达

定义第 \\(t\\) 个 Agent Step：

\\[ x_t=\mathcal C(g,s_t,o_t) \\]

\\[ a_t\sim\pi\_\theta(\cdot\mid x_t) \\]

\\[ o\_{t+1}=\mathcal E(e_t,a_t) \\]

\\[ s\_{t+1}=\mathcal U(s_t,a_t,o\_{t+1}) \\]

其中：

| 符号                | 含义         |
| ----------------- | ---------- |
| \\(g\\)           | 任务目标及约束    |
| \\(s_t\\)         | 当前任务状态     |
| \\(o_t\\)         | 当前环境观测     |
| \\(\mathcal C\\)  | 模型输入与上下文构造 |
| \\(\pi\_\theta\\) | 模型决策函数     |
| \\(a_t\\)         | 模型选择的行动    |
| \\(\mathcal E\\)  | 环境交互与执行    |
| \\(\mathcal U\\)  | 任务状态更新函数   |

这里不需要再次展开 MDP、POMDP 或强化学习目标，因为第三章已经介绍过。

第四章重点在于：**模型参数通常保持不变，但任务状态持续变化，计算路径由运行时产生。**

#### 建议配图：统一 Agent 计算架构

图 3：统一 Agent 计算抽象。模型负责决策，Harness 组织闭环，环境产生反馈。

![统一 Agent 计算抽象。模型负责决策，Harness 组织闭环，环境产生反馈](images/ScreenShot_2026-12-06_005325_936@2x.png)

建议在这里首次引入 Agent Harness，但只介绍它的逻辑职责，不展开容器、沙箱、进程管理、任务调度等工程实现。

### Workflow 与自主执行

**核心问题：Agent 的计算路径是预先定义的，还是在运行过程中动态产生的？**

原大纲中有 Workflow 与 Agent，这部分应该保留，而且需要更加突出计算图的变化。

#### 主要知识点

- Fixed Workflow
- Conditional Workflow
- Dynamic Agent Loop
- Autonomous Execution
- Event-driven Execution
- Human-in-the-loop
- Execution Budget 与停止条件

不建议把 Workflow 和 Agent 完全对立。现代 Agent 系统通常是在确定性的工作流约束下，允许模型动态选择局部执行路径。

#### 建议配图：计算拓扑的演进

图 4：从静态工作流、条件工作流到运行时动态展开的计算图

![从静态工作流、条件工作流到运行时动态展开的计算图](images/ScreenShot_2026-12-06_005340_001@2x.png)

对于一个真实的任务，Agent 执行路径可以表示为：

\\[ \mathcal G\_\tau=(V\_\tau,E\_\tau) \\]

其中 \\(\tau\\) 是实际执行轨迹，\\(V\_\tau\\) 包含模型、工具、环境等计算节点，\\(E\_\tau\\) 表示依赖关系。

与传统模型计算图不同，Agent 的任务级计算图通常无法在执行前完全确定。但将具体运行轨迹展开之后，仍然可以进行依赖分析和关键路径分析。

这为后续 4.2 的任务规划、4.5 的多 Agent 协同，以及第 15 章的任务调度建立统一基础。

### 多模态与异构 Agent

**核心问题：当 Agent 不再仅仅调用 LLM 时，其计算范式会发生什么变化？**

这是原大纲中最明显缺失的部分。

《大模型系统》不是《大 LLM 系统》，所以这里必须把 Agent 从 LLM + Tool 的传统定义扩展出去。

#### 主要知识点

| Agent 类型           | 主要模型              | 环境与行动         |
| ------------------ | ----------------- | ------------- |
| Coding Agent       | LLM、MoE           | 代码、终端、测试环境    |
| Computer-use Agent | VLM、LLM           | 屏幕、鼠标、键盘、应用状态 |
| Visual Agent       | VLM、视觉编码器         | 图像、视频、视觉编辑    |
| Generative Agent   | LLM、DiT、Diffusion | 图像、视频、音频生成    |
| Voice Agent        | Audio LM、ASR、TTS  | 流式语音、实时交互     |
| Embodied Agent     | VLA、World Model   | 传感器、动作、物理环境   |

需要注意，这些不是严格互斥的 Agent 分类，而是具有不同主要负载特征的应用场景。

#### 建议配图：多模态异构 Agent 计算架构

图 5：一种模块化多模态 Agent 架构。感知、决策和生成模块也可以由统一模型实现。

![一种模块化多模态 Agent 架构。感知、决策和生成模块也可以由统一模型实现](images/ScreenShot_2026-12-06_005353_881@2x.png)

这里有一个很重要的系统认识：**不同的 Agent Step 不再对应同一种计算负载。**

例如，视频生成 Agent 可能先调用 MoE 模型完成任务分解，再调用 Diffusion Transformer 生成视频，随后调用 VLM 进行质量判断，最后根据反馈决定是否重新生成。

其负载同时涉及：

- 自回归模型的 Prefill 与 Decode。
- Diffusion 模型的迭代去噪计算。
- 多模态模型的视觉编码。
- 视频渲染与数据处理。
- 外部工具执行和数据传输。

这些负载无法统一使用语言 Token/s 衡量。最终必须回到任务级质量、延迟、成本和能耗。

对于世界模型与具身智能，本节只讨论其在 Agent 闭环中的角色，不重复 2.11 的模型架构，也不展开控制策略训练。

### 长周期与持续任务执行

**核心问题：当一个任务持续数分钟、数小时甚至数天时，Agent 的计算状态如何演进？**

这部分建议作为第四章面向 2028 年的重要基础内容。

传统的模型推理以 Request 为单位，但长周期 Agent 更接近以 Session、Task 和 Event 为单位进行计算。

#### 主要知识点

- Short-horizon 与 Long-horizon Tasks
- Request、Step、Trajectory、Session、Task
- Persistent Task State
- Context Growth
- Pause、Resume 与 Checkpoint
- Event-driven Execution
- Task Budget 与 Termination
- Agent Harness 的持续执行逻辑

需要特别区分三种状态。

| 状态类型              | 内容                       | 生命周期       |
| ----------------- | ------------------------ | ---------- |
| Model State       | KV Cache、Recurrent State | 模型推理及可复用阶段 |
| Task State        | 当前目标、进度、行动结果             | 任务执行周期     |
| Persistent Memory | 可跨任务复用的知识与经验             | 多个任务或会话    |

4.1 重点讲前两者的关系，第三种状态交给 4.4 深入介绍。

#### 建议配图：Agent 长周期执行时间轴

模型计算

环境执行

持久状态

推理缓存

图 6：长周期 Agent 的间歇计算与状态生命周期。KV Cache 是否跨会话保留取决于具体系统。

![长周期 Agent 的间歇计算与状态生命周期。KV Cache 是否跨会话保留取决于具体系统](images/ScreenShot_2026-12-06_005406_511@2x.png)

本节需要让读者认识到，**任务持续时间、GPU 实际计算时间与资源占用时间是三个不同的概念。**

一个 Agent 可能在执行期间长时间等待外部工具，但其任务状态仍需要保留；推理缓存则可能被保留、卸载或者重新计算。

这也是传统在线推理系统向 Agentic Infra 演进的重要原因。

### Agent 计算负载与性能分析

**核心问题：如何从大模型推理性能，推导出 Agent 的任务执行性能？**

这是整节最具有《大模型系统》特色的部分，也是建议投入最多仿真工作的地方。

#### 建立统一性能模型

对于串行执行的 Agent 任务，其总延迟可以表示为：

\\[ T\_{\text{task}}= \sum\_{i=1}^{N} \left( T\_{\text{model},i} +T\_{\text{tool},i} +T\_{\text{state},i} +T\_{\text{wait},i} +T\_{\text{control},i} \right) \\]

其中各项按照互不重叠的时间阶段统计。

对于自回归模型：

\\[ T\_{\text{model},i}= T\_{\text{queue},i}+ T\_{\text{prefill},i}+ T\_{\text{decode},i} \\]

对于存在并行执行的任务，则需要根据实际任务依赖图分析关键路径，而不是简单把全部组件延迟相加。

计算指标建议分成三个层次。

| 计算层次         | 主要指标                                                               |
| ------------ | ------------------------------------------------------------------ |
| 模型级          | TTFT、TPOT、Token/s、FLOPs                                            |
| Agent Step 级 | Step Latency、工具调用时间、状态读写量                                          |
| Task 级       | Task Success Rate、Task Latency、Cost per Success、Energy per Success |

最重要的是，不要把 Agent 的性能简单等价于它所使用的 LLM 的性能。

## 贯穿模型与仿真可视化设计

本节继续沿用全书的两个参考模型：

- **LLMSys-50B Dense**
- **LLMSys-500B-A40 MoE**

但是，仿真不应该只比较这两个模型的 Token/s 或任务延迟。

建议采用 **两个贯穿模型 + 两种任务场景 + 五组仿真实验** 的方式。

### 贯穿任务设计

| 任务           | 典型执行过程                    | 主要研究对象           |
| ------------ | ------------------------- | ---------------- |
| Coding Agent | 读取代码 → 推理 → 修改 → 测试 → 修正  | 上下文增长、工具等待、动态执行  |
| 视频生成 Agent   | 理解目标 → 生成视频 → 视觉评价 → 重新生成 | 异构模型负载、生成反馈、任务延迟 |

Coding Agent 是主要定量案例，方便将两种参考模型的计算成本进行严格对比。

视频生成 Agent 则是扩展案例，用来证明上述统一计算抽象并不局限于 LLM 。

### 仿真实验一：Agent Step 与上下文增长

**实验目的：解释为什么 Agent 的推理负载随执行轮次不断变化。**

设初始上下文为 \\(C_0\\)，每轮新增模型输出为 \\(d_i\\)，工具返回内容为 \\(o_i\\)，在不进行历史裁剪和压缩的情况下：

\\[ C_t=C_0+\sum\_{i=1}^{t}(d_i+o_i) \\]

如果每轮平均新增上下文为 \\(\Delta C\\)，则累计输入 Token 数量为：

\\[ P\_{\text{total}}= NC_0+\frac{N(N-1)}{2}\Delta C \\]

因此，单轮上下文长度可以是线性增长，而累计提交的输入 Token 数量可以呈二次增长。

#### Agent 上下文增长仿真

![上下文输入与 KV 复用仿真](images/ScreenShot_2026-12-06_005422_946@2x.png)

初始上下文 4,096 Token，每轮模型输出 500 Token

Agent 调用轮次

10 轮20 轮50 轮100 轮

每轮工具返回 Token

1,500

历史前缀有效复用率

90%

最后一轮输入长度

**42.1 K**

累计输入 Token

**461.9 K**

无前缀复用

有效前缀复用

有效复用后的累计新处理 Token（简化模型）

**84.1 K**

比无复用减少 81.8% 的重复输入处理量。

**图 7：Agent 轮次、上下文增长与前缀复用的关系。**

这张图建议在正式正文中增加两条曲线：有界上下文和周期性 Context Compaction。

注意，前缀缓存复用减少的是重复 Prefill 计算，并不意味着历史上下文的 Attention 访问成本也按相同比例下降。

### 仿真实验二：模型加速与任务加速的关系

**实验目的：证明 Agent 的任务级性能提升不一定与模型推理性能提升成正比。**

如果模型计算占任务总时间的比例为 \\(f\\)，模型加速比为 \\(S_m\\)，在其他开销保持不变的理想条件下：

\\[ S\_{\text{task}}= \frac{1}{(1-f)+f/S_m} \\]

这里可以利用 Amdahl's Law 建立 Agent 任务性能的基本认知。

#### 模型加速与 Agent 任务加速

![模型加速与任务级加速上限](images/ScreenShot_2026-12-06_005433_811@2x.png)

模型计算占总任务时间

60%

模型推理加速比

3.0×

实际任务加速比

**1.67×**

理论任务加速上限

**2.50×**

当前配置

20%

50%

90%

固定执行轨迹、其他开销不变的串行任务仿真。

**图 8：不同模型计算占比下，模型加速与任务加速之间的非线性关系。**

这张图比直接比较 Dense 和 MoE 的推理速度更有教学意义，因为它回答了一个重要的系统问题：为什么 GPU 推理性能提升数倍之后，用户感受到的 Agent 任务速度可能只提升一点。

### 仿真实验三：长轨迹与任务成功率

**实验目的：解释为什么模型单步能力很强，并不代表长周期任务一定能够完成。**

假设任务包含 \\(N\\) 个必要步骤，每步独立成功概率为 \\(p\\)，不允许错误恢复：

\\[ P\_{\text{success}}=p^N \\]

#### 长轨迹任务的成功率衰减

假设必要步骤相互独立，不进行重试和错误恢复

单步成功率 90%单步成功率 95%单步成功率 99%

0%25%50%75%100%15102050100

横轴：必要步骤数量（非等距分类刻度）；纵轴：任务成功概率。

**图 9：不同单步成功率下，长轨迹任务的成功率变化。**

进一步可以定义每一步最多执行 \\(r\\) 次，在独立尝试的简化假设下：

\\[ P\_{\text{success}}= \left[1-(1-p)^r\right]^N \\]

这就能够引出 Agent 重试、反馈修正、任务终止以及额外计算预算之间的关系。

真实任务的错误往往存在相关性，且部分错误可以容忍或修复，因此这不是实际 Agent 成功率的预测模型，而是用于解释长任务可靠性问题的基础仿真。

这里不需要展开如何通过 RL 提高成功率，也不需要展开 Reflection、Tree Search 等具体算法，分别交给第三章和 4.2。

### 仿真实验四：Dense 与 MoE 的任务级计算对比

这里继续使用全书的贯穿模型，但要分两种实验口径，否则比较容易失真。

**第一种：固定执行轨迹。**

令 Dense 和 MoE 执行相同的任务步骤、相同的输入输出长度和工具操作，只改变模型性能参数，用于分析纯粹的计算差异。

**第二种：质量约束下的动态轨迹。**

允许两个模型生成不同的执行路径、推理长度、调用次数和重试次数，在相同任务成功条件下比较总成本。

建议正式写作时分别设计如下可视化。

#### 固定轨迹下的任务延迟分解

以下参数仅用于展示仿真方法，并非两个参考模型的实际测量数据。

50B Dense

60 s

8

28

18

4

500B-A40 MoE

49 s

6

19

18

4

Prefill

Decode

Tool

State

Control

模型计算加速

**1.44×**

端到端任务加速

**1.22×**

**图 10：固定任务轨迹下的 Dense 与 MoE 计算时间分解示例。**

正式的仿真应该至少包含以下变量：

| 仿真变量       | 建议取值             |
| ---------- | ---------------- |
| Agent Step | 5、10、20、50、100   |
| 初始上下文      | 4K、16K、32K       |
| 工具返回长度     | 0.5K、2K、8K Token |
| 工具等待时间     | 0.1s、1s、5s、30s   |
| 前缀有效复用率    | 0%、50%、90%、100%  |
| 单步重试次数     | 0、1、2、3          |

最终建议生成二维曲线、堆叠柱状图，以及工具等待时间与 Agent 轮次的二维性能热力图。

需要避免一个常见错误：500B-A40 MoE 每 Token 激活参数只有 40B，并不意味着其推理速度必然高于 50B Dense。总权重容量、专家通信、访存模式、并行策略和硬件配置都会影响性能。

### 仿真实验五：多模态 Agent 的动态计算负载

这是我认为最值得新增的仿真实验，因为它可以充分体现本书不仅仅讨论 LLM。

假设一个视频生成 Agent 执行以下流程：

图 11：视频生成 Agent 的异构模型闭环计算示例。重试也可以先经过决策模型修改生成条件。

![视频生成 Agent 的异构模型闭环计算示例。重试也可以先经过决策模型修改生成条件](images/ScreenShot_2026-12-06_005458_519@2x.png)

对应的任务延迟模型：

\\[ T\_{\text{task}}= T\_{\text{plan}}+ \sum\_{i=1}^{R} \left( T\_{\text{diffusion},i} +T\_{\text{vision},i} +T\_{\text{decision},i} \right) +T\_{\text{render}} \\]

其中 \\(R\\) 表示实际生成尝试次数。

#### 多模态 Agent 异构负载仿真

![Diffusion 去噪与生成重试的延迟占比](images/ScreenShot_2026-12-06_005508_451@2x.png)

可调整 Diffusion 计算量与生成尝试次数，观察任务瓶颈迁移。

Diffusion 去噪 Step 

30

单次去噪耗时

0.8 s

生成尝试次数

1 次2 次3 次5 次

总任务延迟

**63.0 s**

Diffusion 时间占比

**76.2%**

 LLM 决策

4.0 s

6.3%

Diffusion 生成

48.0 s

76.2%

视觉评价

6.0 s

9.5%

渲染处理

5.0 s

7.9%

假设各阶段串行执行。初始决策 2s，每次生成包含额外决策 1s 和视觉评价 3s，最终渲染 5s。均为演示参数。

**图 12：异构模型 Agent 的计算负载与瓶颈变化。**

正式文章中，建议增加去噪 Step 与尝试次数的二维热力图，以及不同模型组件的执行时间轴。

对于语音 Agent，则可以采用相同抽象，但把重点转向首包音频延迟、流式处理、用户打断和实时交互约束。

## REFERENCE 资料与阅读定位

- **官方工程文章** [Harness Design for Long-Running Apps](<https://www.anthropic.com/research/harness-design-long-running-apps>) — 读长周期应用的任务交接、代理角色与进度检查。长周期任务执行架构。P1。

- **官方工程文章** [Scaling Managed Agents: Decoupling the Brain from the Hands](<https://www.anthropic.com/research/managed-agents>) — 查 Session、Harness 与执行环境的拆分及接口。

- **官方基准** [Agentic Inference for MLPerf Inference](<https://mlcommons.org/2026/07/agentic-inference-for-mlperf-inference/>) — 查 Agentic 基准的多阶段负载与测量对象。Agentic 推理负载与基准。P0。

- **原始论文** [From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads](<https://opendata.agentic-system.org/pdf/paper/from-requests-to-sessions>) — 图 2 对照会话、用户步骤和模型请求数量，查工具与等待占比。Scaling Managed Agents。P0。真实 Agent 会话负载分析。P0。

- **原始论文** [Yao 等，ReAct: Synergizing Reasoning and Acting in Language Models（ICLR 2023）](<https://arxiv.org/pdf/2210.03629#page=2>) — 图 1 与方法段比对推理、环境动作和观测的交替，以及交互任务中一次模型调用和整条轨迹的区别。

- **官方技术资料** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents?utm_source=chatgpt.com>) — 原文对应：Workflow 与 Agent 的区分；P0。

- **课程与研究资料** [Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24?utm_source=chatgpt.com>) — 原文对应：Agent 基础概念和教学组织；P1。

- **官方技术资料** [Effective Context Engineering](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents?utm_source=chatgpt.com>) — 原文对应：Agent 上下文的动态变化；P1。

- **官方技术资料** [Effective Harnesses for Long-running Agents](<https://www.anthropic.com/research/effective-harnesses-for-long-running-agents?utm_source=chatgpt.com>) — 原文对应：跨会话长周期任务执行；P0。

- **原始论文** [From LLM Inference to Agentic Workloads](<https://arxiv.org/abs/2608.15127?utm_source=chatgpt.com>) — 原文对应：Agent 工作负载的系统特征；P0。

- **官方文档** [OpenTelemetry GenAI Semantic Conventions](<https://opentelemetry.io/docs/specs/semconv/gen-ai/?utm_source=chatgpt.com>) — 原文对应：Agent 调用与性能度量术语；P1。

- **官方工程文章** [Anthropic，Building Effective Agents（2024）](<https://www.anthropic.com/engineering/building-effective-agents>) — 按 Augmented LLM、Workflows 和 Agents 小节核对固定工作流的控制逻辑、模型驱动的工具选择、反馈与终止条件。

- **官方工程文章** [OpenAI，Harness Engineering: Leveraging Codex in an Agent-First World（2026）](<https://openai.com/index/harness-engineering/>) — 定位让应用对 Agent 可读的工程安排，查看 logs、metrics、traces 的开放与使用路径。定位让应用对 Agent 可见的日志、追踪及验证反馈，用于说明模型之外的环境、Harness 和观察能力如何影响任务执行。

- **原文图标链接** [站点图标：https://mlcommons.org](<https://www.google.com/s2/favicons?domain=https://mlcommons.org&sz=32>) — 原文「2026—2028 年值得融入的技术趋势」中的图源或展示入口。

- **原文图标链接** [站点图标：https://systems.seas.harvard.edu](<https://www.google.com/s2/favicons?domain=https://systems.seas.harvard.edu&sz=32>) — 原文「2026—2028 年值得融入的技术趋势」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「2026—2028 年值得融入的技术趋势」中的图源或展示入口。

- **原文图标链接** [站点图标：https://www.anthropic.com](<https://www.google.com/s2/favicons?domain=https://www.anthropic.com&sz=32>) — 原文「2026—2028 年值得融入的技术趋势」中的图源或展示入口。

- **同一资料的原文链接** [ReAct: Synergizing Reasoning and Acting](<https://arxiv.org/abs/2210.03629?utm_source=chatgpt.com>) — 原文对应：推理与行动闭环的经典论文；P0。

- **编写说明** [算例与证据核对](#目录大纲) — 其中 2026 年的工作负载研究，建议在撰写 reference.md 阶段进一步精读论文全文、实验配置和原始图表。目前对这些新增研究的判断基于公开介绍与论文摘要，尚未逐图复核实验数据。
