<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.8 Agentic RL 与长轨迹学习

## 目录大纲

**大纲范围**　交互式强化学习：POMDP、Policy、Agent Harness、Environment；多轮采样：Multi-turn Rollout、Trajectory Representation、Action Masking；长程信用分配：Environment Reward、Hierarchical Credit Assignment；长轨迹优化：Trajectory-level、Turn-level、Token-level Optimization、Budget-aware RL；能力扩展：Self-Play、Self-Curriculum、Environment Scaling；系统约束：Context Growth、Environment Latency、Policy Staleness。

**贯穿模型写作切入点**　使用 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，在统一的 Coding Agent 环境下构建多轮交互轨迹，分析模型生成 Token、环境观测 Token、上下文增长、信用分配、Prefill 复用、环境等待与异步策略版本偏差。补充 VLM、Diffusion Policy 与 VLA 的动作表示差异。

下面是可以直接用于后续 LLMSys Writing 流程的精简版本。

**核心技术问题**　大模型如何从学习生成正确答案，演进为通过多轮环境交互学习完成复杂任务的策略，以及这一学习范式对计算、存储和训练系统提出的新要求。

### Agentic RL 与环境交互

以统一工具环境区分观测、动作、环境转换与模型生成。

- 从 Reasoning RL 到 Agentic RL
- POMDP 与交互历史
- Policy、Harness、Environment
- 语言、多模态与连续动作策略

### 多轮采样与轨迹表示

沿多轮 Rollout 维护轨迹边界及 Action Mask。

- Multi-turn Rollout
- Token、Action、Turn、Trajectory
- 轨迹数据结构与 Action Masking
- Context Growth、Termination、Policy Version

### 环境奖励与长程信用分配

比较任务末端奖励、环境反馈与分层信用分配。

- Environment Reward 与 Outcome Reward
- Process Reward 与奖励稀疏性
- Value-based Credit Assignment
- Hierarchical Credit Assignment
- GiGPO、Agent Lightning

### 长轨迹策略优化

对照轨迹、轮次和 Token 三种策略优化粒度。

- Trajectory-level、Turn-level、Token-level Optimization
- RAGEN 与 StarPO
- 长度归一化与交互轮数偏差
- Budget-aware RL 与 Termination Learning

### 自博弈与环境扩展

串联自博弈、课程和环境扩展对任务分布的影响。

- Self-Play 与 Proposer-Solver
- Self-Curriculum 与任务难度
- Synthetic Environment 与 Environment Scaling
- Absolute Zero、Agent0
- 多智能体学习与环境泛化

### 长轨迹学习的系统分析

把 Token 增长、环境等待、Prefill 复用和异步策略偏差列入同一工作负载。

- 多轮轨迹计算量与 Token 成本
- Dense 与 MoE 的计算和存储差异
- Context Growth 与 KV Cache 复用
- Environment Latency 与 Rollout 长尾
- Async Rollout 与 Policy Staleness

### 本节小结

从答案级优化到环境交互式策略学习，Agentic RL 将强化学习的对象扩展到跨轮次、跨动作和跨环境的任务轨迹。长程信用分配、环境扩展与计算成本约束共同决定 Agent 的学习效率，并推动训练、推理和环境执行系统的协同演进。

## 章节定位与写作思路

**当大模型从生成一个正确的答案，演进到通过多轮环境交互完成一个复杂任务时，强化学习的学习对象、奖励机制、优化目标和系统负载发生了什么根本变化？**

## 在第三章中的定位

首先必须把前面几节的边界锁定。否则第三章会出现大量强化学习算法的重复介绍。

| 章节                        | 核心研究对象                            | 回答的问题                 |
| ------------------------- | --------------------------------- | --------------------- |
| 3.4 奖励建模与偏好优化             | Reward、Preference                 | 如何定义模型输出的好坏？          |
| 3.5 强化学习基础                | Policy、Value、Advantage            | 强化学习的基本数学原理是什么？       |
| 3.6 大模型 RL 算法             | Token、Sequence、Group              | 如何针对大模型有效地进行策略优化？     |
| 3.7 RL 稳定性与探索             | Training Dynamics                 | 为什么大模型 RL 训练会失稳，如何解决？ |
| **3.8 Agentic RL 与长轨迹学习** | **Action、Environment、Trajectory** | **如何通过环境交互学习完成复杂任务？** |

同时还要明确和后面两个系统章节的边界。

- **3.8：算法层。** 学习对象、轨迹表示、奖励传播、长程决策、环境扩展。
- **13.7：训练系统层。** 长轨迹切分、显存管理、负载均衡、异步训练、策略一致性。
- **15.8：分布式系统层。** Agent Runtime、Sandbox、Environment Pool、Rollout Serving、训练与推理资源池的协同。

3.8 不应该展开讲异步调度器如何实现，而应该解释为什么 Agentic RL 的算法特性迫使训练系统采用新的架构。

## 整篇文章的核心技术演进主线

我建议不要按照论文发展的时间顺序来组织，而是按照**学习对象的变化**来展开。

图 3.8-1：从答案生成、推理学习到环境交互和长程决策的学习范式扩展。并非严格的技术替代关系。

![从答案生成、推理学习到环境交互和长程决策的学习范式扩展。并非严格的技术替代关系](images/learning.png)

这里有一个必须讲清楚的区别：

**Long Chain-of-Thought 不等于 Long-horizon Agentic RL。**

一个模型生成 32K Token 来解决数学题，仍然可能属于单轮 Reasoning RL。而一个模型只生成 4K Token，却通过多次搜索、执行代码、观察结果、修改决策完成任务，则可能属于 Agentic RL。

真正发生变化的不是生成长度，而是环境状态参与了后续决策过程。

### Reasoning RL：单轮生成

### Agentic RL：多轮闭环交互

图 3.8-2：单轮 Reasoning RL 与环境交互式 Agentic RL 的典型区别。

![单轮 Reasoning RL 与环境交互式 Agentic RL 的典型区别](images/interaction.png)

## 各小节详细写作安排

### Agentic RL 与环境交互

#### 核心问题

为什么传统的大模型 RL 训练范式无法充分解决真实环境中的复杂任务？

建议首先以一个 Coding Agent 作为贯穿案例：

模型接收一个代码修复任务，读取代码、修改代码、执行测试，根据测试失败信息重新修复，直到任务成功或者达到预算限制。

这个过程中，不是所有信息都来自模型自身生成，环境会不断提供新的信息。

#### 重点知识

引入 POMDP（Partially Observable Markov Decision Process，部分可观测马尔可夫决策过程）。

\\[ \mathcal{M}=(\mathcal{S},\mathcal{A}, \mathcal{P},\mathcal{R},\mathcal{O}, \mathcal{Z},\gamma) \\]

其中：

| 符号               | 在 Agentic RL 中的含义   |
| ---------------- | ------------------- |
| \\(s_t\\)        | 真实环境状态，例如代码仓库当前状态   |
| \\(o_t\\)        | Agent 可观测的信息，例如测试输出 |
| \\(a_t\\)        | Agent 执行的动作，例如修改代码  |
| \\(\mathcal P\\) | 环境状态转移              |
| \\(\mathcal Z\\) | 环境观测机制              |
| \\(r_t\\)        | 环境或评价机制返回的奖励        |
| \\(\gamma\\)     | 折扣因子                |

由于模型通常无法直接观察完整的环境状态，策略需要依赖交互历史：

\\[ a_t\sim\pi\_\theta(a_t\mid h_t) \\]

\\[ h_t=(x,o_0,a_0,o_1,\ldots,o_t) \\]

这里不需要重复推导 MDP、Bellman Equation，这些内容属于 3.5。重点是将数学定义映射到真实的 Agent。

#### 补充一个重要概念：Agent Harness

我建议把 Harness 加入本节，但不单独展开成 Agent 架构教程。

图 3.8-3：Policy、Harness 与 Environment 的逻辑关系。

![Policy、Harness 与 Environment 的逻辑关系](images/harness.png)

这里需要让读者理解，Agent 的能力不完全等于模型参数中学到的能力。Harness 提供的工具、记忆、上下文组织和执行控制，也会改变策略能够获得的观测以及可执行的动作。

因此，训练时使用的 Harness 和实际部署的 Harness 如果存在显著差异，Agent 的行为分布可能发生变化。

这是一个非常值得写进系统教材的知识点。

### 多轮采样与轨迹表示

#### 核心问题

当 Rollout 不再只是一个 Response，而是包含多轮模型调用与环境交互时，RL 训练数据应该如何表示？

建议建立四级统一认知：

模型动作 Token

环境观测

图 3.8-4：Token、Action、Turn、Trajectory 的层级关系。实际一个 Turn 也可以包含多个动作。

![Token、Action、Turn、Trajectory 的层级关系。实际一个 Turn 也可以包含多个动作](images/trajectory.png)

对于一条完整的轨迹：

\\[ \tau=(o_0,a_0,r_0,o_1,a_1,r_1,\ldots,o_T) \\]

每个 LLM 动作又可以分解成一系列 Token：

\\[ a_t=(y\_{t,1},y\_{t,2},\ldots,y\_{t,L_t}) \\]

由此得到动作的概率：

\\[ \pi\_\theta(a_t\mid h_t)= \prod\_{j=1}^{L_t} \pi\_\theta(y\_{t,j}\mid h_t,y\_{t,\<j}) \\]

这是后续 Turn-level 与 Token-level 优化建立联系的数学基础。

#### 轨迹数据表示与 Loss Mask

这是原大纲缺失、但我认为必须补充的内容。

| 轨迹组成      | 是否作为模型上下文 | 是否直接计算策略 Loss |
| --------- | --------- | ------------- |
| 用户任务      | 是         | 否             |
| 模型生成的推理内容 | 是         | 视训练目标而定       |
| 模型生成的工具调用 | 是         | 通常是           |
| 工具返回内容    | 是         | 否             |
| 环境观测      | 是         | 否             |
| 模型最终回答    | 是         | 通常是           |
| 奖励与策略版本   | 训练元数据     | 用于优化计算        |

传统单轮 RL 中，一个 Prompt 对应一个 Response，数据结构相对简单。

Agentic RL 则必须记录模型调用、动作边界、环境返回、终止原因、旧策略 Log Probability、Reward 和 Policy Version。

AReaL 的 Agentic RL 文档也特别指出，高层 Agent 框架往往只暴露文本 API，而训练所需的 Token ID 和 Log Probability 等数据需要由底层服务额外捕获。

[image](https://www.google.com/s2/favicons?domain=https://areal-ai.io\&sz=32)

AReaL Documentation+1

因此，**Agentic RL 的数据结构不应该被简单理解为一条超长的 Token Sequence。**

#### 本节需要覆盖的模型类型

| 模型类型                   | Action 的表现形式      | Environment |
| ---------------------- | ----------------- | ----------- |
| Dense LLM              | 文本、代码、工具调用        | 搜索、代码执行     |
| MoE LLM                | 文本、代码、工具调用        | 搜索、代码执行     |
| 多模态 VLM                | 文本、坐标、GUI 操作      | 网页、桌面、移动设备  |
| Diffusion-based Policy | 图像生成动作、连续动作序列     | 视觉任务、物理仿真   |
| VLA / 具身模型             | 控制指令、Action Chunk | 机器人、世界模型环境  |

Dense 和 MoE 主要改变计算与系统成本，而不是 POMDP 的基本定义。

Diffusion Policy 则可能改变动作概率及其优化方式，不宜直接把自回归 Token-level GRPO 公式套用到扩散生成过程。这里建立统一认知即可，具体的扩散模型 RL 算法留在 3.6。

### 环境奖励与长程信用分配

#### 核心问题

一个 Agent 经过 20 轮交互最终成功完成任务，如何判断其中哪些动作真正促进了任务完成，哪些动作是无效探索，哪些动作实际上阻碍了任务？

这就是长程 Credit Assignment（信用分配）问题。

例如，一个 Coding Agent 经过以下六轮交互：

图 3.8-5：稀疏终局奖励与长程信用分配问题。

![稀疏终局奖励与长程信用分配问题](images/credit.png)

#### 需要讲解的四种奖励与信用分配机制

| 方法                             | 核心思想                    | 局限性              |
| ------------------------------ | ----------------------- | ---------------- |
| Outcome Reward                 | 根据最终任务结果评价完整轨迹          | 奖励稀疏、难以识别关键动作    |
| Step/Process Reward            | 为中间步骤提供评价信号             | 奖励设计困难，可能引入偏差    |
| Value-based Credit Assignment  | 利用状态价值估计每个动作的未来收益       | Critic 训练和估计成本较高 |
| Hierarchical Credit Assignment | 在轨迹、动作和 Token 等不同层次分配信用 | 依赖状态表示、分组或额外采样   |

这里需要注意，奖励定义与信用分配不是一回事。Reward 回答做得好不好，Credit Assignment 回答这个结果应该归因于哪些决策。

先统一未来收益：

\\[ G_t=\sum\_{k=t}^{T-1}\gamma^{k-t}r_k \\]

再统一不同粒度的 Advantage：

\\[ A^{\mathrm{traj}},\quad A_t^{\mathrm{turn}},\quad A\_{t,j}^{\mathrm{token}} \\]

通过不同粒度的 Advantage，建立从任务成功到局部策略更新的联系。

#### 建议重点引入的代表性工作

不需要堆积大量新算法。我建议主讲以下三条技术路线：

| 技术路线          | 代表性工作           | 教学重点                            |
| ------------- | --------------- | ------------------------------- |
| 轨迹与步骤联合分组     | GiGPO           | Episode-level 与 Step-level 优势估计 |
| Agent 执行与训练解耦 | Agent Lightning | 轨迹采集、分解、信用分配                    |
| 环境反馈与多时间尺度    | EFCA 等后续研究      | 如何利用环境反馈改善中间决策的监督               |

GiGPO 在完整轨迹的相对优势之外，进一步利用相同或可匹配的中间状态构建局部分组，为多轮 Agent 决策提供更细粒度的信用信号。

[image](https://www.google.com/s2/favicons?domain=https://personal.ntu.edu.sg\&sz=32)

personal.ntu.edu.sg+1

2026 年的研究也在进一步探索多时间尺度的环境反馈、Turn-level Clipping 和更稳定的多轮探索。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+2

这说明从 Sequence-level RL 向更细粒度的 Agentic RL 优化演进，已经成为一个值得长期关注的方向。但不意味着某一种信用分配算法已经成为统一标准。

### 长轨迹策略优化

#### 核心问题

在获得不同粒度的 Advantage 后，应该如何优化 Agent 的策略？

3.6 已经介绍了 PPO、GRPO、GSPO、DAPO 等算法，因此这里不需要重新推导，而是重点讨论这些算法在长轨迹场景中的适用性与局限性。

#### 三种优化粒度

**Trajectory-level Optimization**

使用完整任务轨迹的优势信号

**Turn-level Optimization**

每轮决策具有独立的优势信号

**Token-level Optimization**

对模型生成的 Token 分配细粒度优化信号

图 3.8-6：不同粒度的优势信号分配。实际优化时也可以组合不同层级的 Advantage。

![不同粒度的优势信号分配。实际优化时也可以组合不同层级的 Advantage](images/advantages.png)

需要讲清楚两个容易混淆的问题：

**第一，Advantage 的估计粒度不一定等于策略 Loss 的计算粒度。**

例如，可以在 Turn-level 估计 Advantage，再将其广播给该轮模型生成的 Token，最终执行 Token-level Policy Optimization。

**第二，长轨迹中的长度存在多个维度。**

| 长度维度                | 含义              |
| ------------------- | --------------- |
| Token Length        | 单轮模型生成的 Token 数 |
| Action Length       | 一个动作包含的生成长度     |
| Interaction Horizon | 环境交互的轮数         |
| Context Length      | 模型实际接收的上下文长度    |
| Wall-clock Duration | 完成整个任务的实际时间     |

传统 Length Bias 更多关注生成序列长度，而 Agentic RL 还可能产生过度工具调用、无效环境探索、重复执行以及不合理的提前终止。

因此，需要补充以下知识：Trajectory Normalization、Turn Normalization、Action Cost、Budget-aware RL、Termination Learning。

可以用统一的成本约束目标表达：

\\[ J(\theta)= \mathbb E\_{\tau\sim\pi\_\theta} \left[ R(\tau)-\lambda C(\tau) \right] \\]

其中：

\\[ C(\tau)= \alpha N\_{\mathrm{token}} +\beta N\_{\mathrm{action}} +\eta T\_{\mathrm{env}} \\]

这里的成本惩罚是教学示例，并非所有 Agentic RL 算法都采用这一形式。实际任务也可以通过约束优化，而非直接将成本加入奖励函数。

最终让读者理解：**Agentic RL 不仅要学习如何完成任务，也可以学习如何以合理的计算成本完成任务。**

#### 代表性算法选择

- RAGEN / StarPO：轨迹级策略优化与多轮 Agent 训练行为。
- GiGPO：轨迹级与步骤级联合优势估计。
- Agent Lightning：Agent 执行过程解耦与分层信用分配。
- Turn-level Policy Optimization：作为细粒度优化的演进方向。

RAGEN 在 2025 年提出 StarPO 框架，并专门研究多轮强化学习中的 Agent 自演进问题，适合作为从传统 GRPO 过渡到 Agentic RL 的代表性研究。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

### 自博弈与环境扩展

我建议将原来的 Self-Play 小节进行较大幅度的扩展。

**Self-Play 是环境与任务扩展的手段之一，而不是 Agentic RL 能力扩展的全部。**

传统的大模型预训练通过扩大语料、模型参数和计算量提升能力，而 Agentic RL 还可以通过扩大可交互环境、任务分布和有效经验提升学习能力。

#### 从 Data Scaling 到 Environment Scaling

| 扩展维度                | 扩展对象           |
| ------------------- | -------------- |
| Data Scaling        | 静态训练语料         |
| Model Scaling       | 参数量与模型容量       |
| Rollout Scaling     | 采样数量与探索预算      |
| Horizon Scaling     | 任务深度与交互轮数      |
| Environment Scaling | 环境类型、状态空间与任务分布 |

这里不需要将 Environment Scaling 描述成已经被严格验证的通用 Scaling Law，而是作为后训练的一种重要扩展方向。

图 3.8-7：环境扩展与自演进学习闭环。

![环境扩展与自演进学习闭环](images/curriculum.png)

#### 建议覆盖的四类技术

| 技术                    | 核心思想                | 重要程度 |
| --------------------- | ------------------- | ---- |
| Self-Play             | 通过对抗、合作或任务提出与求解产生经验 | 核心   |
| Self-Curriculum       | 根据当前策略能力动态调整任务难度    | 核心   |
| Synthetic Environment | 自动构建可执行、可验证的交互环境    | 核心   |
| Multi-Agent Learning  | 多个策略通过合作或竞争获得训练信号   | 补充   |

其中 Self-Play 可以从传统的对抗式自博弈，扩展到 Proposer-Solver、Teacher-Student 等机制。

#### 建议纳入的新研究

**Absolute Zero（2025）**：通过模型自主提出任务和求解任务，利用代码执行环境进行验证，构建自博弈强化学习闭环。它属于自生成任务的 RLVR 范式，不一定都是长程 Agentic RL，但非常适合用来解释任务扩展。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

**Agent0（2025—2026）**：将自演进学习进一步扩展到工具集成推理，其相关研究还覆盖视觉 LLM 。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

这些研究比单独介绍早期 Adversarial Language Game 更符合 LLMSys 面向未来的定位。

但这里必须指出 Environment Scaling 的三个局限：

- 环境数量增加，不代表环境质量与任务多样性必然增加。
- 自动生成的 Verifier 可能存在漏洞，造成 Reward Hacking。
- 在合成环境中学习到的能力，不一定能够迁移到真实环境。

这样也能够自然衔接 3.7 中的奖励失效与探索问题。

### 长轨迹学习的系统分析

这一节不宜过长，但必须写得有计算、有量化分析，而不是简单罗列系统挑战。

沿用 LLMSys 的两个贯穿模型：

- LLMSys-50B Dense
- LLMSys-500B-A40 MoE

在相同的 Agent 环境与交互任务下，建立统一的计算案例。

#### 多轮轨迹的 Token 成本

假设一个 Coding Agent：

| 参数                 | 示例配置        |
| ------------------ | ----------- |
| 初始任务上下文            | 2,048 Token |
| 交互轮数               | 20          |
| 每轮模型生成             | 512 Token   |
| 每轮环境返回             | 1,024 Token |
| 每轮环境等待时间           | 2 秒         |
| Rollout Group Size | 16          |

则单条轨迹生成的模型 Token 数为：

\\[ N\_{\mathrm{gen}}=20\times512=10,240 \\]

环境输入 Token 数为：

\\[ N\_{\mathrm{env}}=20\times1024=20,480 \\]

最终逻辑上下文长度为：

\\[ N\_{\mathrm{ctx}}=2,048+10,240+20,480 =32,768 \\]

其中假设全部交互历史被保留，不进行 Context Compaction。

如果每一轮都重新进行完整 Prefill，则累计输入处理量为：

\\[ N\_{\mathrm{prefill}}= \sum\_{t=0}^{19}(2048+1536t) \\]

\\[ =332,800 \\]

相比之下，在理想的完整前缀缓存复用条件下，前 20 轮累计新增 Prefill Token 数约为：

\\[ 2048+19\times1024=21,504 \\]

这里假设此前生成 Token 的 KV Cache 可以继续复用，且没有额外模板、上下文修改及缓存淘汰。

也就是说，同样的长轨迹，因上下文组织与缓存管理方式不同，Prefill Token 处理量可能存在显著差异。

这恰好是 LLMSys 与普通 Agentic RL 教程应该拉开差距的地方。

#### Dense 与 MoE 的计算成本

采用简化的参数矩阵计算量估算：

\\[ F\_{\mathrm{forward}}\approx 2P\_{\mathrm{active}}N \\]

以单条轨迹的 10,240 个生成 Token 为例：

| 指标          | 50B Dense    | 500B-A40 MoE |
| ----------- | ------------ | ------------ |
| 总参数量        | 50B          | 500B         |
| 激活参数量       | 50B          | 40B          |
| 生成 Token 数  | 10,240       | 10,240       |
| 生成阶段参数计算量   | 1.024 PFLOP  | 0.819 PFLOP  |
| BF16 单份原始权重 | 100 GB       | 1,000 GB     |
| 16 条轨迹生成计算量 | 16.384 PFLOP | 13.107 PFLOP |

以上是理论估算，不包含额外 Attention 计算、专家路由、通信、环境处理及训练反向传播等成本，也不代表真实硬件吞吐。

通过这个例子，可以引出 MoE Agentic RL 的一个重要系统矛盾：

**MoE 的激活计算量可能较低，但总参数存储、专家通信、训练与推理权重同步成本可能显著增加。**

#### 环境等待与异步策略更新

单条轨迹的执行时间可以表示为：

\\[ T\_{\mathrm{rollout}}= \sum\_{t=1}^{H} \left( T\_{\mathrm{prefill},t} +T\_{\mathrm{decode},t} +T\_{\mathrm{env},t} +T\_{\mathrm{control},t} \right) \\]

在上述示例中，仅环境执行等待就累计达到 40 秒。

如果大量 Agent 并发执行，环境等待、轨迹长度差异和任务执行速度差异，将导致同步 Rollout 的长尾问题。

#### 同步 Rollout 与异步 Rollout 示意

轨迹执行

同步等待

策略更新

图 3.8-8：轨迹长尾、同步等待与异步训练的关系。非实测性能数据。

![轨迹长尾、同步等待与异步训练的关系。非实测性能数据](images/async.png)

但异步执行又会产生新的算法问题，即 Policy Staleness。

假设轨迹由旧策略 \\(\pi\_{\theta_b}\\) 生成，训练时当前策略已经变成 \\(\pi\_\theta\\)，则需要考虑两者之间的概率分布差异。

\\[ \rho\_{t,j}= \frac{ \pi\_{\theta}(y\_{t,j}\mid h_t,y\_{t,\<j}) }{ \pi\_{\theta_b}(y\_{t,j}\mid h_t,y\_{t,\<j}) } \\]

长轨迹中的一个额外问题是，如果 Rollout 过程中允许权重更新，同一条轨迹不同轮次甚至可能来自不同版本的行为策略。

因此系统需要记录的不仅是 Trajectory Version，也可能包括每轮模型调用对应的 Policy Version 与行为概率。

AReaL 的研究就是通过异步生成与训练解耦，并结合 Staleness Control 来缓解吞吐与策略一致性之间的矛盾。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

至于具体的异步队列、权重更新、轨迹切分和资源调度，则交给第 13 章、第 15 章。

## 贯穿模型的统一交互仿真

建议 3.8 整篇文章始终使用同一个 Coding Agent 案例，而不是每个小节都重新构造案例。

下面是这个案例可采用的简化交互仿真，用于理解交互轮数、环境等待与采样规模之间的关系。

### Agentic RL 长轨迹成本仿真

[20 轮 Agent 采样的生成、等待、计算和 Prefill 开销仿真](images/agent.html#cost)

理论累计 Prefill Token 处理量差异：15.48 倍。不等价于实际推理加速比。

建议将以上仿真逻辑在正式正文中转化为 Python 示例，让读者能够自行修改轨迹长度、环境返回长度、并发数量和模型配置。

## 最终评审

从长期来看，我认为 3.8 最值得写好的不是某一个新的 RL 算法，而是以下三个具有持续价值的基础认知：

**第一，学习对象从生成序列扩展到了环境交互轨迹。**

**第二，优化目标从回答正确性扩展到了长程任务成功率与任务执行成本。**

**第三，能力扩展从静态数据与计算量，进一步扩展到了可交互环境与有效学习经验。**

## 关联章节

- 3.5 强化学习基础
- 3.6 大模型 RL 算法
- 3.7 RL 稳定性与探索
- 13.7 RL 训练与长轨迹优化
- 15.8 Agentic RL 系统

## REFERENCE 资料与阅读定位

- **原始论文** [RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning（2025）](<https://arxiv.org/html/2504.20073>) — §4.2、§4.4 的多轮稳定性和奖励实验。查多轮环境、轨迹反馈和训练退化实验，区分单次生成与反复环境反馈下的策略行为。

- **原始论文** [GiGPO](<https://arxiv.org/abs/2505.10978?utm_source=chatgpt.com>) — 原文对应：P0；分层优势估计、信用分配。

- **原始论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning（2025）](<https://arxiv.org/html/2508.03680>) — LightningRL 的转移分解、两级回报与「More sophisticated credit assignment」。定位轨迹转移抽象、层次信用分配及训练–执行解耦，区分 Agent 运行接口和 RL 优化单位。

- **官方文档** [NeMo RL Environments](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html?utm_source=chatgpt.com>) — 原文对应：P0；环境接口与奖励。

- **官方文档** [AReaL Agentic RL](<https://areal-ai.io/docs/en/tutorial/agentic_rl.html?utm_source=chatgpt.com>) — 原文对应：P0；轨迹采集与训练。

- **原始论文** [AReaL](<https://arxiv.org/abs/2505.24298?utm_source=chatgpt.com>) — 原文对应：P0；异步训练与策略陈旧。

- **原始论文** [Absolute Zero](<https://arxiv.org/abs/2505.03335?utm_source=chatgpt.com>) — 原文对应：P0；自博弈、任务生成。

- **原始论文** [Agent0](<https://arxiv.org/abs/2511.16043?utm_source=chatgpt.com>) — 原文对应：P1；自演进、工具集成学习。

- **原始论文** [EFCA](<https://arxiv.org/abs/2608.08255?utm_source=chatgpt.com>) — 原文对应：P1；多时间尺度信用分配。

- **原始论文** [PGPO](<https://arxiv.org/abs/2609.02236?utm_source=chatgpt.com>) — 原文对应：P1；Potential-guided 多轮优化。

- **原始论文** [T²PO](<https://proceedings.mlr.press/v306/wang26ah.html?utm_source=chatgpt.com>) — 原文对应：P1；多轮探索稳定性。

- **开源源码** [verl Fully Async](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md?utm_source=chatgpt.com>) — 原文对应：P1；异步训练架构。

- **官方技术资料** [Anthropic Agent Harness](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents?utm_source=chatgpt.com>) — 原文对应：P1；长程执行与状态管理。

- **原始论文** [Understanding R1-Zero-Like Training](<https://arxiv.org/abs/2503.20783?utm_source=chatgpt.com>) — 原文对应：P2；长度偏差，关联3.7。

- **原始论文** [AGILE: A Novel Reinforcement Learning Framework of LLM Agents（2024）](<https://arxiv.org/html/2405.14751>) — 附录 B.4「Defining proxy reward for RL」。查看任务环境、工具使用和多轮奖励接口，用作将观测、行动和轨迹终止映射到学习过程的对照。

- **原文图标链接** [站点图标：https://areal-ai.io](<https://www.google.com/s2/favicons?domain=https://areal-ai.io&sz=32>) — 原文「轨迹数据表示与 Loss Mask」中的图源或展示入口。

- **原文图标链接** [站点图标：https://personal.ntu.edu.sg](<https://www.google.com/s2/favicons?domain=https://personal.ntu.edu.sg&sz=32>) — 原文「建议重点引入的代表性工作」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「建议重点引入的代表性工作」中的图源或展示入口。

- **同一资料的原文链接** [RAGEN](<https://arxiv.org/abs/2504.20073?utm_source=chatgpt.com>) — 原文对应：P0；多轮轨迹强化学习。

- **同一资料的原文链接** [Agent Lightning](<https://arxiv.org/abs/2508.03680?utm_source=chatgpt.com>) — 原文对应：P0；Agent 与训练解耦。

- **编写说明** [选材与写作说明](#目录大纲) — 现有参考资料不需要全部推翻，但需要按新结构重新组织。 P0 应当进入正文核心知识体系，P1 用于说明技术演进，P2 主要作为补充阅读。

- **核对说明** [资料核对与适用边界](#目录大纲) — 特别是 2026 年的新研究，建议在正式生成 reference.md 时进一步核实论文版本、实验条件与技术细节，不宜仅依据摘要将其确定为教材的核心算法。

## 正文配图与复算入口

八张机制图保留同名 draw.io 源稿，图注与图号由书页生成。[局部信用实验](images/agent.html#credit) 与 [长轨迹成本实验](images/agent.html#cost) 由 [Python 算例](images/verify_agent.py) 独立复算。生成计算采用整数规模近似，完整权重和缓存按 model-spec.md V1.2 计算。

以下原图仅作本节教学分析与评论引文，未裁剪或改编，版权归相应权利人。未取得单独的再授权。

- Feng 等，GiGPO v3 图 3，[原图](https://arxiv.org/html/2505.10978v3/anchor_state.png)，对应 paper-anchor_state.png。
- Wang 等，RAGEN v2 图 2，[原图](https://arxiv.org/html/2504.20073v2/starpo.png)，对应 paper-starpo.png。表 1、表 2 数据按环境转录。
- Xia 等，Agent0 v2 图 2，[原图](https://arxiv.org/html/2511.16043v2/method.png)，对应 paper-method.png。
