<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.5 RSI 递归自改进


- 保留具有代表性的论文和算法，深入讲解其实现机制。
- 在抽象算法中穿插简单例子，帮助读者理解。
- 建立统一的数学认知，避免不同论文之间知识割裂。
- 使用可执行、可调参数的仿真，而不是人为构造性能曲线。
- 保持《大模型系统》的定位，关注算法背后的计算结构、资源需求及系统变化。

不需要设计一个贯穿整节的工程案例，也不需要为了避免论文罗列而弱化论文。

## 章节定位与核心技术问题

第三章前面的内容主要回答 Agent 如何执行任务，而本节进一步回答：**Agent 如何改变自身，以及如何改进产生这些改变的机制。**

| 技术层次      | 核心问题               | 代表性研究                     |
| --------- | ------------------ | ------------------------- |
| 任务内自我改进   | 如何修正当前任务的输出        | Self-Refine、Reflexion     |
| 离散空间优化    | 如何优化文本、代码与程序       | TextGrad、GEPA、AlphaEvolve |
| 系统结构进化    | 如何自动改变 Agent 的计算结构 | ADAS、AFlow、Meta-Harness   |
| 递归自我改进    | 如何改进系统自身及其改进机制     | DGM、Hyperagents           |
| 模型与系统联合进化 | 如何协调权重学习与系统结构变化    | SEAL、RSI-Env              |
| 进化稳定性     | 如何验证真实收益并控制成本      | RRSI、独立评估                 |

这六个层次不是严格的智能等级，而是不同的技术研究对象。

![自我进化技术体系](images/rsi-roadmap.png)

[可编辑 draw.io 源图](images/rsi-roadmap.drawio)

图 3.5-1：从反馈改进到递归自我改进的技术知识体系。进化稳定性与独立验证贯穿所有层次。

本节最重要的技术主线是：

**优化算法的演进、优化对象的扩展，以及改进机制自身的变化。**

## 推荐的正文结构

建议采用六个二级标题。将模型与系统联合进化单独成节，使几条重要研究路线都有足够的讲解空间。

| 正文小节                 | 核心知识                       | 建议篇幅 |
| -------------------- | -------------------------- | ---- |
| 自我进化的基本原理            | 统一数学表示与反馈闭环                | 10%  |
| 反思优化与进化搜索            | GEPA、FunSearch、AlphaEvolve | 20%  |
| Agent 结构与 Harness 进化 | ADAS、AFlow、Meta-Harness    | 20%  |
| 递归自我改进 RSI           | DGM、Hyperagents、自修改与元优化    | 25%  |
| 模型与系统联合进化            | SEAL、Self-Play、RSI-Env     | 10%  |
| 进化稳定性与系统仿真           | RRSI、泛化、资源成本               | 15%  |

其中第四小节是全文的核心，第二、第三小节负责建立理解 RSI 所必需的算法基础。

仿真可以穿插在各个算法小节中，不必全部集中在最后。

## 自我进化的基本原理

**核心问题：自我进化与普通的模型学习、Agent 反思有什么区别？**

这一部分不需要过长，主要建立后续算法共享的数学基础。

### 自我改进的不同形式

建议用 Self-Refine、Reflexion 和 Self-Rewarding 三篇经典论文快速建立认知。

| 研究             | 改进对象     | 实现机制          | 本节定位   |
| -------------- | -------- | ------------- | ------ |
| Self-Refine    | 当前输出     | 生成、反馈、修订      | 简要回顾   |
| Reflexion      | Agent 经验 | 自然语言反思与记忆     | 引用 3.2 |
| Self-Rewarding | 模型权重     | 自评价、偏好数据、权重更新 | 引用第二章  |
| Self-Evolution | 系统结构     | 候选生成、搜索、评价    | 本节重点   |
| RSI            | 系统与改进机制  | 自修改、递归继承      | 本节核心   |

例如，一个 Agent 第一次生成的 Python 程序存在错误：

- 修改当前程序的错误，属于任务内的 Self-Refinement。
- 记录错误类型以供未来任务参考，属于经验学习。
- 将测试机制增加到未来所有任务的执行流程中，属于系统结构改进。
- 研究如何提高产生此类系统改进的能力，则进入 Meta-Level Improvement。

通过这个简单例子即可完成概念区分，不需要再设计一个贯穿全文的案例。

### 建立统一数学表示

建议将 Agent 系统表示为：

\\[ \mathcal A_t=(\theta_t,H_t,\Phi_t) \\]

其中：

| 符号             | 含义                                        |
| -------------- | ----------------------------------------- |
| \\(\theta_t\\) | 基础模型权重                                    |
| \\(H_t\\)      | Harness，包括 Prompt、Skill、Memory、Workflow 等 |
| \\(\Phi_t\\)   | 提出和组织系统改进的机制                              |
| \\(t\\)        | 系统进化轮次，而非 Token 时间步                       |

普通结构优化可以表示为：

\\[ H\_{t+1}=\Phi(H_t,\mathcal D_t) \\]

其中 \\(\mathcal D_t\\) 表示执行轨迹、错误反馈及历史评价信息。

更强形式的递归自我改进还将改进机制纳入变化对象：

\\[ (H\_{t+1},\Phi\_{t+1}) =\Phi_t(H_t,\Phi_t,\mathcal D_t) \\]

这里的数学表达是 LLMSys 的统一教学抽象，不是特定论文的原始公式。递归关系也不意味着每次更新必然成功。

### 统一的进化计算闭环

![任务执行与改进搜索](images/rsi-two-levels.png)

[可编辑 draw.io 源图](images/rsi-two-levels.drawio)

![自我进化计算闭环](images/rsi-loop.png)

[可编辑 draw.io 源图](images/rsi-loop.drawio)

图 3.5-2：自我进化的通用计算闭环。不同论文主要在候选表示、搜索机制、评价方法和变化对象上存在区别。

这一计算闭环可以贯穿后续算法分析。它有利于读者从统一视角理解不同研究，而不是把每篇论文看成完全独立的知识点。

## 反思优化与进化搜索

**核心问题：如何在自然语言、程序代码等离散空间中进行优化？**

这是 RSI 的算法基础。建议重点讲解 GEPA 和 AlphaEvolve，TextGrad 与 FunSearch 作为前置研究。

### 从梯度优化到语义优化

传统神经网络采用连续参数优化：

\\[ \theta\_{t+1}=\theta_t-\eta\nabla\_\theta L \\]

而 Prompt、程序、Skill 等对象通常属于离散空间：

\\[ z^\*=\arg\max\_{z\in\mathcal Z}F(z) \\]

这里无法直接对原始文本或任意程序结构使用普通梯度下降。

大模型的出现提供了一种新的候选生成机制：利用模型理解反馈、程序语义和执行轨迹，再产生具有语义相关性的候选。

建议简要介绍 TextGrad 中的自然语言反馈思想，再进入 GEPA 的反思式进化算法。

### GEPA：反思式语义进化

核心论文：[GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457)，2025 年发布，ICLR 2026。

GEPA 的主要技术贡献，是将执行轨迹的自然语言分析与进化搜索结合起来，并利用不同候选在任务实例上的互补表现组织后续搜索。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

ICLR 会议录+1



![GEPA 反思与候选选择](images/rsi-gepa.png)

[可编辑 draw.io 源图](images/rsi-gepa.drawio)

图 3.5-3：GEPA 核心算法流程的教学简化图。

正文重点讲清楚以下机制：

| 算法模块                  | 写作重点             |
| --------------------- | ---------------- |
| Trajectory Sampling   | 如何收集推理、工具调用与错误信息 |
| Reflection            | 如何将执行错误转化为自然语言反馈 |
| Semantic Mutation     | 如何在离散文本空间生成新的候选  |
| Candidate Selection   | 如何利用逐任务评价保留不同优势  |
| Candidate Combination | 如何融合不同候选中的有效信息   |

**简单例子：候选 Prompt 的选择。**

假设有四个 Prompt，在两个任务上的评价如下：

| Prompt | 任务 A | 任务 B | 平均分 |
| ------ | ---- | ---- | --- |
| P1     | 90   | 60   | 75  |
| P2     | 60   | 90   | 75  |
| P3     | 75   | 75   | 75  |
| P4     | 60   | 60   | 60  |

图 3.5-4：由示例数据计算得到的二维 Pareto 前沿。GEPA 实际使用的实例级候选选择机制还需结合原论文解释。

P1、P2 和 P3 的平均分相同，但具有不同的任务表现。P4 则被其他候选支配。

这样的例子就足够说明为什么进化搜索需要保留具有不同优势的候选，而不只是选出一个平均分最高的版本。

### AlphaEvolve：大模型驱动的程序进化

核心研究：[AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)，2025 年。

建议从 FunSearch 简要过渡到 AlphaEvolve，重点介绍大模型如何成为程序候选的生成器，而外部评价系统如何判断这些候选是否真正有效。

![AlphaEvolve 程序搜索](images/rsi-alphaevolve.png)

[可编辑 draw.io 源图](images/rsi-alphaevolve.drawio)

图 3.5-5：AlphaEvolve 类程序进化搜索的简化计算架构。

重点讲解 Population、Mutation、Recombination、Fitness Function、Selection 和 Diversity Preservation。

可以选择一个简单的大模型系统案例：GPU Kernel 的 Tile 参数搜索。

假设待搜索参数为：

\\[ z=(T_m,T_n,T_k) \\]

目标为：

\\[ \min_z T\_{\mathrm{execution}}(z) \\]

同时满足数值正确性、硬件资源和内存约束。

这个例子可以帮助读者理解程序进化的评价机制，并自然连接后续 AI 编译器与算子优化章节。

需要明确，AlphaEvolve 优化外部程序的成功，不等同于证明其具备 RSI。它提供的是递归自我改进所依赖的一类重要搜索技术。

## Agent 结构与 Harness 进化

**核心问题：当优化对象从 Prompt 扩展到整个 Agent 执行结构时，算法和计算系统会发生什么变化？**

这一节建议重点介绍 ADAS、AFlow 和 2026 年的 Meta-Harness。

三篇论文分别对应自动化 Agent 设计、计算图搜索和完整 Harness 优化。

### Agent 的计算结构表示

首先建立统一的 Agent Workflow 表示：

\\[ G=(V,E,O) \\]

其中 \\(V\\) 表示计算节点，\\(E\\) 表示数据与控制关系，\\(O\\) 表示节点使用的操作，例如 Generate、Review、Revise、Ensemble。

Agent 结构优化可以表示为：

\\[ G^\*=\arg\max\_{G\in\mathcal G}Q(G) \\]

如果进一步考虑系统成本，可以表示为：

\\[ G^\*=\arg\max\_{G\in\mathcal G} [Q(G)-\lambda C(G)] \\]

其中 \\(Q(G)\\) 表示任务质量，\\(C(G)\\) 表示执行成本。

这里使用统一的教材公式，方便后续分析，而不是要求所有论文都采用相同的目标函数。

### ADAS 与 AFlow：自动化 Agent 设计

[ADAS: Automated Design of Agentic Systems](https://arxiv.org/abs/2408.08435) 可以作为自动化 Agent 设计的引入。

[AFlow: Automating Agentic Workflow Generation](https://arxiv.org/abs/2410.10762) 则作为核心算法深入展开。AFlow 使用代码表示 Workflow，并利用 MCTS 的变体探索不同工作流及其历史执行经验。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



建议详细讲解 AFlow 的以下算法机制：

| 算法环节              | 需要讲清楚的内容                     |
| ----------------- | ---------------------------- |
| Search Space      | Agent 计算图的搜索空间如何定义           |
| Operator          | Review、Revise、Ensemble 等基本操作 |
| Selection         | 如何选择历史 Workflow              |
| Expansion         | 如何产生新的结构候选                   |
| Evaluation        | 如何通过任务执行评价新结构                |
| Experience Update | 如何利用历史经验指导搜索                 |

**简单例子：计算图如何发生变化。**

![Agent 结构搜索空间](images/rsi-topologies.png)

[可编辑 draw.io 源图](images/rsi-topologies.drawio)

图 3.5-6：Agent 结构搜索空间示意。不同拓扑具有不同的计算成本，任务质量仍需实际评价。

这个例子可以直观地说明：AFlow 搜索的不是当前任务的推理路径，而是能够被未来任务复用的执行结构。

这也是它与 4.2 中 Tree of Thoughts、MCTS 任务规划等技术的区别。

### Meta-Harness：完整执行系统的优化

核心论文：[Meta-Harness: End-to-End Optimization of Model Harnesses](https://arxiv.org/abs/2603.28052)，2026 年。

我认为这是本节必须重点介绍的一篇新论文。

Meta-Harness 将 Harness 代码作为搜索对象，利用历史候选、评价结果和详细执行轨迹为后续优化提供信息。它不再局限于预先定义好的 Prompt 或 Workflow 模板，并提供了公开实现。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



建议建立以下技术对照。

| 对比维度   | GEPA    | AFlow    | Meta-Harness |
| ------ | ------- | -------- | ------------ |
| 优化对象   | Prompt  | Workflow | Harness 代码   |
| 表示空间   | 自然语言    | 计算图与代码   | 软件执行框架       |
| 主要反馈   | 任务轨迹与评分 | 工作流执行结果  | 历史代码、轨迹与评分   |
| 结构变化范围 | 较小      | 中等       | 更广           |
| 基础模型   | 通常冻结    | 通常冻结     | 通常冻结         |

![可编辑 Harness](images/rsi-harness.png)

[可编辑 draw.io 源图](images/rsi-harness.drawio)

图 3.5-7：Harness 作为整体优化对象的教学架构。

这一部分要重点解释软件系统如何成为优化空间，而不是重复介绍 Memory、Skill、Tool Calling 各自的工作原理。

## 递归自我改进 RSI

**这是整篇文章最重要的一节，建议给予最大的篇幅。**

前面的研究已经建立了离散搜索、程序进化和 Agent 结构优化的算法基础。接下来需要解释的是，当被优化的对象包括负责改进的 Agent 本身时，算法机制会发生什么变化。

### 从 Gödel Machine 到经验驱动的自修改

首先简要介绍 Schmidhuber 的 Gödel Machine。

传统 Gödel Machine 试图通过形式化证明判断自身修改是否能够带来效用提升，而现代大模型 Agent 的环境复杂、行为具有随机性，任意修改的收益通常难以通过形式化证明建立。

因此，现代自修改系统更多采用经验评价和进化搜索。

| 技术维度 | Gödel Machine | Darwin Gödel Machine |
| ---- | ------------- | -------------------- |
| 核心思想 | 可证明的自修改       | 经验驱动的自修改             |
| 优化依据 | 形式化效用         | 任务评估                 |
| 搜索机制 | 证明搜索          | 进化搜索                 |
| 历史版本 | 非核心机制         | Archive              |
| 技术局限 | 证明复杂度         | 评估可靠性与泛化             |

这里用较少篇幅完成理论背景即可。

### Darwin Gödel Machine

核心论文：[Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)，2025 年。

DGM 的核心贡献，是将进化搜索的对象转移到 Agent 自身代码，并保留具有不同能力的历史 Agent 版本，通过开放式探索产生新的候选系统。

[image](https://www.google.com/s2/favicons?domain=https://sakana.ai\&sz=32)

sakana.ai+1



建议重点讲清楚以下三个算法机制：

**第一，Agent Self-Modification。** 被研究的对象是 Agent 的软件执行结构，而不仅仅是任务输出。

**第二，Archive-Based Evolution。** 历史版本可以具有不同的局部优势，不需要只保留当前综合得分最高的版本。

**第三，Empirical Evaluation。** 通过实际任务评价候选版本，但需要区分搜索集表现和独立测试集表现。

![DGM 历史版本谱系](images/rsi-lineage.png)

[可编辑 draw.io 源图](images/rsi-lineage.drawio)

图 3.5-8：历史版本谱系与线性优化的区别，非原论文实际实验谱系。

**简单例子：为什么需要保留历史版本？**

假设三个 Agent 版本的任务表现如下：

| 版本 | 代码生成 | 错误修复 | 长上下文任务 |
| -- | ---- | ---- | ------ |
| V1 | 90%  | 50%  | 60%    |
| V2 | 75%  | 80%  | 70%    |
| V3 | 70%  | 65%  | 90%    |

只保留平均分最高的版本可能丢失其他版本的局部能力。历史 Archive 则提供了不同的搜索起点。

这里的数字仅用于解释版本选择机制，不是 DGM 实验数据。

DGM 原论文中的实际实验结果应单独展示：

**Darwin Gödel Machine 论文结果**

原论文报告的编程基准表现

初始 Agent

改进后 Agent

0%15%30%45%60%SWE-benchPolyglot

来源：Darwin Gödel Machine。该结果说明特定实验条件下的系统改进收益，不能直接外推为通用能力增长。

[image](https://www.google.com/s2/favicons?domain=https://sakana.ai\&sz=32)

sakana.ai+1

### Hyperagents：递归元层改进

核心论文：[Hyperagents](https://arxiv.org/abs/2603.19461)，2026 年 3 月 19 日发布，2026 年 11 月 1 日更新。

这是我认为 4.6 最值得深入解读的 2026 年 RSI 论文。

Hyperagents 将 Task Agent 和负责产生改进的 Meta-Agent 集成到同一个可编辑的软件表示中。研究团队进一步提出 DGM-Hyperagents（DGM-H），并在代码、论文评审、机器人奖励设计和数学解答评分等任务中开展实验。

[image](https://www.google.com/s2/favicons?domain=https://ai.meta.com\&sz=32)

Research - AI at Meta+1



![Hyperagents 的可编辑边界](images/hyperagents-boundary.png)

[可编辑 draw.io 源图](images/hyperagents-boundary.drawio)

教学示意图依据作者提供的边界图重绘，保留外部控制、元 Agent 自修改与任务 Agent 改写三条关系。论文原始架构见下文来源清单。

正文一定要讲清楚两个能力指标：

任务能力：

\\[ Q(H)=\mathbb E\_{x\sim\mathcal D} [\operatorname{Score}(H,x)] \\]

![任务能力与改进能力](images/rsi-metrics.png)

[可编辑 draw.io 源图](images/rsi-metrics.drawio)

固定预算下的改进能力：

\\[ I_B(\Phi,H_0)=Q(H_B)-Q(H_0) \\]

其中 \\(H_B\\) 是在预算 \\(B\\) 下产生的系统版本。

通过这两个指标，读者就可以理解：

一个 Agent 在数学、编程任务上得分很高，并不代表它一定擅长改进 Agent 系统。

真正需要验证的是，改进机制发生变化之后，在相同初始状态和相同计算预算下，其产生有效改进的能力是否增强。

建议正文深入阅读 Hyperagents 的 Methodology、DGM-H 的结构设计、Meta-Level Modification 和消融实验，而不是只介绍 Task Agent 与 Meta-Agent 两个概念。

### 2026 年 RSI 的进一步研究

除了 DGM 和 Hyperagents，可以选择性补充以下研究，但不需要每篇都进行完整推导。

| 研究方向     | 代表工作                    | 重点               |
| -------- | ----------------------- | ---------------- |
| 自适应改进工作流 | RSIFlow                 | Meta-Agent 与改进流程 |
| 持续进化经验   | Self-Improvement Memory | 历史改进经验的继承        |
| 跨任务改进    | Hyperagents             | 元层能力的迁移          |
| 具身系统改进   | Robot Agent Harness RSI | 物理任务与改进边界        |

其中，[Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856) 是 2026 年 11 月的新研究，可以用于区分普通任务记忆与改进过程中的经验记忆。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



另外，2026 年 11 月 29 日发布的 [How Far Can a Robot Agent Recursively Improve Its Own Harness?](https://arxiv.org/abs/2611.39595)，将相关研究延伸至冻结语言模型下的机器人 Harness 改进。这比纯 Coding Agent 的研究更适合体现《大模型系统》的广泛定位。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



建议以 Hyperagents 为核心，其他论文作为技术方向的延伸，不要把这一部分再次写成论文列表。

## 模型与系统联合进化

**核心问题：如果基础模型权重和 Agent Harness 都能够发生变化，两者之间如何形成反馈关系？**

这一部分负责建立第二章与第三章之间的连接。

### SEAL：模型自适应与双层优化

核心论文：[Self-Adapting Language Models](https://arxiv.org/abs/2506.10943)，NeurIPS 2025。

SEAL 的技术特点是，模型生成自身适配所需要的数据及更新指令，并通过适配后的下游表现评价这些 Self-Edit。外层使用强化学习训练模型产生更有效的自适应方案。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



![SEAL 内外层优化](images/rsi-seal.png)

[可编辑 draw.io 源图](images/rsi-seal.drawio)

图 3.5-11：SEAL 的内层模型适配与外层 Self-Edit 学习。

建议采用双层优化的数学表达：

\\[ \theta'=\operatorname{Adapt}(\theta,e) \\]

\\[ R(e)=Q(\theta')-Q(\theta) \\]

其中 \\(e\\) 表示 Self-Edit。

这是一种方便教学的简化表达。正文需要依据 SEAL 原论文解释实际奖励定义及训练过程。

这里不需要重新推导 SFT、PPO、GRPO 或知识蒸馏，只需要讲清楚内外层优化关系。

### RSI-Env：模型与 Harness 联合演进

核心论文：[RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)，2026 年 11 月。

RSI-Env 提供持续性的研究环境，支持模型训练、Harness 修改及研究状态继承，将模型和软件系统的变化放入同一个实验框架。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



![模型与 Harness 联合演进](images/rsi-joint.png)

[可编辑 draw.io 源图](images/rsi-joint.drawio)

图 3.5-12：模型与 Harness 联合演进的教学概念图。交叉连接表示潜在的相互影响，并不预设收益。

这一部分重点分析三种对照：

| 研究方式            | 模型权重 | Harness |
| --------------- | ---- | ------- |
| Model-only      | 更新   | 固定      |
| Harness-only    | 固定   | 更新      |
| Joint Evolution | 更新   | 更新      |

RSI-Env 报告，在其 Open-General Self 实验设置中，GPQA Diamond 准确率从 65.2% 提升至 73.2%，AIME 2026 从 53.3% 提升至 56.7%。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



**RSI-Env 论文实验结果**

初始版本

更新版本

0%25%50%75%100%GPQA DiamondAIME 2026

原论文特定实验设置下的结果，并非任意模型采用联合进化都能够获得的收益。

建议进一步引用 2026 年 10 月的 [RSIGym](https://arxiv.org/abs/2610.10310)，介绍 RSI 研究所需要的训练、推理、Rollout、评价及受控执行基础设施。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



这些内容能够把 RSI 与后续的大模型训练系统、推理引擎及 Agentic Infrastructure 联系起来。

### 扩展到多模态与世界模型

不需要单独设置一个多模态 RSI 大节，但可以在这里用一张表说明相关算法的适用范围。

| 模型范式         | 潜在优化对象            | 评价指标         |
| ------------ | ----------------- | ------------ |
| LLM          | Prompt、代码、Harness | 正确性、任务成功率    |
| VLM          | 视觉理解与工具执行流程       | 识别、空间理解准确率   |
| Diffusion    | 采样器、生成工作流         | 视觉质量、生成延迟    |
| Video Model  | 生成与编辑计算流程         | 时序一致性、生成质量   |
| Speech Model | 语音交互与生成流程         | WER、MOS、响应延迟 |
| World Model  | 预测与规划机制           | 预测误差、任务收益    |
| Physical AI  | 感知、行为技能与控制结构      | 仿真表现、物理约束    |

需要严格区分已经发表的 RSI 实验与潜在应用方向。例如，机器人 Harness 已经出现相关研究，但不能由此推断 Diffusion、视频生成或世界模型已经实现成熟的递归自我改进。

## 进化稳定性与系统仿真

**核心问题：为什么自我进化可能失效，如何评价其真实收益和系统开销？**

我建议以 2026 年的 RRSI 作为这一节的核心论文。

### RRSI：递归改进的正则化

核心论文：[Regularized Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2609.24972)，2026 年 9 月 21 日。

RRSI 将正则化思想引入 Harness 的进化候选生成和选择过程，重点研究系统进化中的过拟合、泛化能力和执行成本。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



建议用传统机器学习的正则化进行类比：

\\[ J(H)=Q(H)-\lambda C(H)-\mu\Omega(H) \\]

其中：

- \\(Q(H)\\)：任务质量。
- \\(C(H)\\)：执行计算成本。
- \\(\Omega(H)\\)：结构复杂度。
- \\(\lambda,\mu\\)：权衡系数。

上述公式是教材分析模型，不应当标注为 RRSI 原论文的目标函数。

RRSI 正文应该深入解释其具体约束机制、候选评价、评估泄漏检查及泛化实验，而不是只讨论概念上的过拟合。

尤其值得关注的是，优化目标不应该只有任务成功率，还需要分析 Token 成本、结构复杂度和未知任务上的表现。

### 评价与验证机制

建议建立统一的实验协议。

| 评价集合           | 用途           |
| -------------- | ------------ |
| Evolution Set  | 评价候选并指导搜索    |
| Validation Set | 选择方法与调整超参数   |
| Held-out Set   | 最终独立测试       |
| OOD Set        | 评价不同任务分布上的泛化 |

如果系统反复根据某个测试集的反馈进行进化，那么该测试集实际上已经参与了优化，不能继续将其视为完全独立的测试集。

这一点也是评价 RSI 研究是否真正取得能力增长的重要依据。

## 可调仿真与可视化设计

这是本次 PLAN 中需要正式锁定的写作规范。

**所有仿真曲线必须来自数学模型、可执行算法或实际测量，不允许预先指定性能增长趋势。**

我建议最终采用四组核心仿真，分别对应进化搜索、Agent 结构变化、评估可靠性和大模型系统成本。

### 仿真一：离散进化搜索与局部最优

对应 GEPA、AlphaEvolve 和 Archive-Based Evolution 的基础知识。

定义一个包含多个局部最优点的目标函数：

\\[ f(x)=0.75e^{-\frac{(x-25)^2}{144}} +e^{-\frac{(x-80)^2}{196}} \\]

比较三种简单的搜索方法：随机搜索、局部贪心搜索、保留多样性候选的进化搜索。

下面的交互实验根据实际搜索规则计算结果，而不是预设曲线。

**可调进化搜索仿真**

离散目标函数 x∈[0,100] · 每种算法使用相同评价次数

初始位置

10

Archive 分区数

12

变异幅度

8

评价预算

300

随机种子：42

更换随机种子

**目标函数与搜索结果**

**最优目标值随评价预算的变化**

贪心搜索

**0.7500**

x = 25

随机搜索

**0.9949**

x = 79

进化搜索

**0.7500**

x = 25

这个实验可以进一步扩展为多随机种子实验、搜索成功率热力图、候选分布图和搜索谱系。

它研究的是真实的搜索机制，但不是 GEPA、AlphaEvolve 或 DGM 的完整算法复现。

### 仿真二：Agent 结构变化与计算开销

对应 AFlow 和 Meta-Harness。

首先定义单个模型调用的简化延迟模型：

\\[ T\_{\mathrm{node}}= \frac{L\_{\mathrm{in}}}{R\_{\mathrm{prefill}}} +\frac{L\_{\mathrm{out}}}{R\_{\mathrm{decode}}} \\]

再根据计算图拓扑和并行资源数量计算整个 Agent Workflow 的执行开销。

**Agent Workflow 执行成本仿真**

![三种 Agent Workflow 拓扑](images/rsi-workflows.png)

[可编辑 draw.io 源图](images/rsi-workflows.drawio)

输入 Token

2,048

输出 Token

512

Prefill 速率（Token/s）

4,000

Decode 速率（Token/s）

80

并行生成分支

4

可用并行槽位

2

**计算结构与并行执行时序**

| 执行结构 | 调用次数 | 总 Token | 延迟     |
| ---- | ---- | ------- | ------ |
| 单次生成 | 1    | 2,560   | 6.91s  |
| 串行修订 | 3    | 7,680   | 20.74s |
| 并行聚合 | 5    | 12,800  | 20.74s |

假设每个模型调用的输入输出长度相同，并行槽位性能一致，不考虑 KV Cache 复用、动态 Batch、网络延迟和资源争用。

正式写作时，还可以进一步加入：

- Agent 计算图的节点与边数量变化。
- 串行和并行结构的关键路径。
- Prefill 与 Decode 的资源占比。
- 不同结构的峰值显存。
- 并行度与资源利用率。

注意，该仿真只能计算系统开销，不能证明某种 Agent 结构的实际任务能力更强。

### 仿真三：评估噪声与虚假能力增长

对应 DGM、Hyperagents 和 RRSI 的评价可靠性问题。

假设所有候选系统的真实成功率都为 \\(p\\)，每个候选只评价 \\(n\\) 个任务。

\\[ K_i\sim\operatorname{Binomial}(n,p) \\]

当我们从 \\(m\\) 个候选中选择观测分数最高的一个时，最高观测成功率的期望为：

\\[ \mathbb E[\hat p\_{\max}] =\frac1n\sum\_{j=1}^{n} [1-F_K(j-1)^m] \\]

这是一个可以直接计算的统计问题，不需要构造虚假的 Agent 性能数据。

**进化搜索中的评价选择偏差**

理论期望计算 · 所有候选真实能力完全相同

真实成功率

60%

每个候选的评价任务数

50

搜索候选数量

200

真实能力

**60%**

最高观测分数期望

**78.3%**

虚高分数

**+18.3**

百分点

最高观测分数期望

真实能力

这个实验可以非常直观地解释为什么 RSI 研究中的 Benchmark 分数可能不断提高，而真实能力并没有同步变化。

正式正文应该说明模型的假设：各候选评价独立、真实成功率相同。真实进化候选具有相关性，因此不能直接将这个理论数值当作某篇 RSI 论文的误差估计。

### 仿真四：RSI 系统计算成本与资源需求

这一组仿真正式引入全书贯穿模型：

| 模型                  | 总参数  | 激活参数 |
| ------------------- | ---- | ---- |
| LLMSys-50B Dense    | 50B  | 50B  |
| LLMSys-500B-A40 MoE | 500B | 40B  |

不需要假设两种模型的任务成功率，而应该根据模型参数、调用数量和 Token 数量计算资源需求。

在简化条件下，模型主要矩阵乘法的前向计算量可以近似表示为：

\\[ F\_{\mathrm{forward}}\approx2P\_{\mathrm{active}}L \\]

对于进化候选评价：

\\[ F\_{\mathrm{eval}}\approx 2P\_{\mathrm{active}}\cdot N_gN_cN_tL \\]

其中：

- \\(N_g\\)：搜索轮次。
- \\(N_c\\)：每轮候选数量。
- \\(N_t\\)：每个候选的评价任务数。
- \\(L\\)：每个评价任务处理的总 Token。

**LLMSys 进化评价计算量**

![Autoresearch 的受限实验与资源记录](images/rsi-autoresearch.png)

[可编辑 draw.io 源图](images/rsi-autoresearch.drawio)

冻结模型权重 · 简化前向矩阵乘法 FLOPs 模型

搜索轮次

20

每轮候选数量

8

每候选评价任务数

50

每任务总 Token

4,096

累计任务执行次数

**8,000**

累计处理 Token

**M**

LLMSys-50B Dense

3.277 EFLOPs

LLMSys-500B-A40 MoE

2.621 EFLOPs

这里只计算候选评价的主要前向矩阵乘法量，不包含候选生成、训练、Attention 序列长度相关计算、MoE 通信及其他系统开销。EFLOPs 表示累计运算量，不是每秒算力。

通过这组实验，可以进一步分析：

- 候选数量与搜索预算的关系。
- 评价任务数量与统计可靠性的关系。
- 进化过程的累计 Token 消耗。
- 不同模型的理论计算量。
- 并行评价所需要的计算资源。
- 模型训练与冻结权重搜索的成本差异。

实际 GPU 时间和延迟不能仅由激活参数量推断，需要进一步考虑硬件利用率、Attention、MoE 通信、显存带宽和推理调度。

## 与第二章及第三章其他内容的边界

这部分必须在 PLAN 阶段锁定，否则正文很容易出现大面积重复。

| 关联章节           | 原章节重点                | 3.5 的独立内容                |
| -------------- | -------------------- | ------------------------ |
| 第二章：后训练        | RLHF、RLVR、SFT、模型权重优化 | 训练过程与系统进化的关系             |
| 3.1 Agent 计算范式 | Agent 基本执行闭环         | 执行系统自身的跨版本变化             |
| 3.1 任务规划与推理决策  | 当前任务的搜索与规划           | 可复用计算结构的搜索               |
| 3.2 上下文与知识增强   | 信息检索与上下文组织           | Context Management 的结构优化 |
| 3.2 记忆与经验学习    | 经验积累与记忆复用            | 改进经验与系统进化                |
| 3.4 多 Agent 协同 | Agent 分工与交互拓扑        | 协作结构作为优化对象               |
| 4.3 后训练数据与自我对话 | 数据生成与生产              | Self-Edit 与数据生成的系统关系     |

最关键的区别可以概括为：

**第二章：模型学习**

\\[ \theta_0\rightarrow\theta_1 \\]

重点讲解如何学习模型权重，以及学习目标、训练数据和优化算法。

**3.5：系统进化**

\\[ (H_0,\Phi_0)\rightarrow(H_1,\Phi_1) \\]

重点讲解系统结构与改进机制如何变化，以及如何评价这些变化。

两者存在交叉，但各自的技术重点不同。

## 核心论文与 Reference 规划

建议将参考资料分为三个优先级：核心算法、最新研究扩展、前置技术。

核心算法需要阅读完整 Methodology、算法流程、实验与消融；扩展研究主要用于补充前沿方向；前置技术只需要建立知识连接。

| 优先级 | 论文                                                                                                                                              | 年份      | 写作重点                         |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ---------------------------- |
| P0  | [GEPA](https://arxiv.org/abs/2507.19457)                                                                                 | 2025/26 | 语义变异与 Pareto 搜索              |
| P0  | [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | 2025    | 程序进化搜索                       |
| P0  | [AFlow](https://arxiv.org/abs/2410.10762)                                                                                | 2024/25 | MCTS 与计算图搜索                  |
| P0  | [Meta-Harness](https://arxiv.org/abs/2603.28052)                                                                         | 2026.03 | Harness 优化                   |
| P0  | [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954)                                                                 | 2025    | 自修改与历史谱系                     |
| P0  | [Hyperagents](https://arxiv.org/abs/2603.19461)                                                                          | 2026.03 | Meta-Level Self-Modification |
| P0  | [RRSI](https://arxiv.org/abs/2609.24972)                                                                                 | 2026.09 | 进化正则化与泛化                     |
| P0  | [RSI-Env](https://arxiv.org/abs/2611.01736)                                                                              | 2026.11 | 模型与 Harness 联合演进             |
| P1  | [SEAL](https://arxiv.org/abs/2506.10943)                                                                                 | 2025    | Self-Edit 与双层优化              |
| P1  | [ADAS](https://arxiv.org/abs/2408.08435)                                                                                 | 2024    | 自动化 Agent 设计                 |
| P1  | [RSIFlow](https://arxiv.org/abs/2610.21791)                                                                              | 2026.10 | 自适应改进工作流                     |
| P1  | [RSIGym](https://arxiv.org/abs/2610.10310)                                                                               | 2026.10 | RSI 研究基础设施                   |
| P1  | [Self-Improvement Memory](https://arxiv.org/abs/2611.18856)                                                              | 2026.11 | 改进经验的持续继承                    |
| P1  | [Robot Agent Harness RSI](https://arxiv.org/abs/2611.39595)                                                              | 2026.11 | 具身智能的系统改进                    |
| P2  | TextGrad、FunSearch                                                                                                                              | 2023—24 | 算法背景                         |
| P2  | Self-Refine、Reflexion、Self-Rewarding                                                                                                            | 2023—24 | 前置知识                         |

截至 2026 年 12 月 6 日，本次新增重点是 11 月更新的 Hyperagents，以及 11 月出现的持续改进记忆和机器人 Harness 研究。

不建议继续无限增加论文数量。现在的核心资料已经足够支撑一篇扎实的技术文章。

## 插图与仿真规划

建议最终安排约 14 张图片，重点体现算法的计算过程、结构变化和真实计算结果。

| 编号     | 图片内容                  | 类型     | 生成依据      |
| ------ | --------------------- | ------ | --------- |
| Fig.01 | 自我进化技术演进              | 分类图    | 教材统一定义    |
| Fig.02 | 自我进化计算闭环              | 流程图    | 数学表示      |
| Fig.03 | GEPA 算法结构             | 算法图    | 原论文       |
| Fig.04 | Pareto 候选选择           | 散点图    | 计算得到      |
| Fig.05 | AlphaEvolve 程序搜索      | 架构图    | 原论文       |
| Fig.06 | 不同搜索算法的收敛             | 曲线图    | 可执行算法     |
| Fig.07 | Agent Workflow 结构变化   | 计算图    | 程序生成      |
| Fig.08 | Workflow 并行执行         | 时序图    | 调度仿真      |
| Fig.09 | Meta-Harness 架构       | 结构图    | 原论文       |
| Fig.10 | DGM 历史版本谱系            | 树状图    | 论文或明确教学示例 |
| Fig.11 | DGM 与 Hyperagents 对比  | 架构图    | 原论文       |
| Fig.12 | SEAL 与模型—Harness 联合演进 | 双层优化图  | 原论文       |
| Fig.13 | 评估选择偏差                | 曲线图    | 概率模型      |
| Fig.14 | LLMSys 进化评价资源需求       | 曲线与热力图 | 系统计算模型    |

原论文的实验结果可以作为额外图表使用，但需要核对具体实验协议及数据来源。

## 最终推荐 PLAN V5.0

下面这份可以直接作为后续 `reference.md` 的章节规划基础。

\<!--Copyright © ZOMI 适用于[License]\([https://github.com/ZOMI-CHEN/LLMSys)版权许可--](https://github.com/ZOMI-CHEN/LLMSys\)版权许可--)>


**大纲范围**　自我改进与自我进化；自然语言反馈与反思式优化：TextGrad、GEPA；程序进化搜索：FunSearch、AlphaEvolve；Agent 结构进化：ADAS、AFlow、Meta-Harness；递归自我改进：Darwin Gödel Machine、Hyperagents、RSIFlow；模型与系统联合进化：SEAL、RSI-Env；进化稳定性：RRSI、独立评价、泛化能力与计算成本。

**核心技术问题**　大模型如何在文本、程序和 Agent 系统结构等离散空间中进行优化，如何理解 Agent 自身及其改进机制的递归变化，以及如何验证自我进化的真实收益与系统成本。

**贯穿模型写作切入点**　采用 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，分析候选生成、Rollout、评价执行、系统结构变化和权重适配的计算资源需求。算法原理采用简单独立案例，不强制使用贯穿模型，不预设模型能力或进化收益。

### 自我进化的基本原理

- Self-Refine、Reflexion、Self-Rewarding 与自我进化的区别。
- 任务内改进与跨任务系统进化。
- 模型权重、Harness、改进机制的统一数学表示。
- 候选生成、执行反馈、评价选择与版本继承。
- 普通系统优化、递归改进与模型—系统联合进化。

### 反思优化与进化搜索

- 梯度优化与离散空间优化。
- TextGrad 与自然语言反馈。
- GEPA 的轨迹采样、反思式语义变异、Pareto 候选选择。
- FunSearch 与大模型驱动的程序搜索。
- AlphaEvolve 的程序表示、候选生成、适应度评价与种群进化。
- Mutation、Recombination、Selection、Archive 与多样性。
- 简单案例：Prompt 评价向量、Pareto 前沿与算子参数搜索。
- 可调仿真：随机搜索、贪心搜索与多样性进化搜索的对照。

### Agent 结构与 Harness 进化

- Agent Workflow 的计算图、代码与组件表示。
- ADAS 的自动化 Agent 设计。
- AFlow 的搜索空间、Operator、MCTS 变体与执行反馈。
- Meta-Harness 的代码表示、历史候选和轨迹反馈。
- Prompt、Skill、Workflow、Harness 的优化边界。
- 简单案例：串行生成、反馈修订及并行聚合的结构变化。
- 可调仿真：计算图拓扑、执行时序、模型调用次数及 Token 成本。

### 递归自我改进 RSI

- Gödel Machine 与经验驱动的自修改机制。
- Darwin Gödel Machine 的自修改研究、Archive 与版本谱系。
- 开放式探索与线性进化的区别。
- Hyperagents 的 Task-Agent 与 Meta-Agent 统一表示。
- DGM-H 与 Meta-Level Improvement。
- 任务能力与改进能力的独立评价。
- RSIFlow 与自适应改进工作流。
- Self-Improvement Memory 与改进经验继承。
- 具身智能中的 Harness 改进研究。
- 有限递归改进、跨任务迁移和通用能力增长的证据边界。

### 模型与系统联合进化

- 模型权重与 Harness 的相互影响。
- SEAL 的 Self-Edit、内层模型适配与外层优化。
- RSI-Env 的持续研究环境与模型—Harness 联合演进。
- Model-only、Harness-only 与 Joint Evolution。
- RSIGym 的训练、推理、Rollout 与评价基础设施。
- 多模态、Diffusion、视频、语音与世界模型的相关研究方向。
- 模型权重更新算法引用第二章，不重复后训练内容。

### 进化稳定性与系统仿真

- 评价噪声、进化过拟合与复杂度增长。
- RRSI 的候选生成与选择正则化。
- Evolution Set、Validation Set、Held-out Set 与 OOD Set。
- 可调仿真：候选数量、评价样本量与选择偏差。
- LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 的候选生成、Rollout 与评价计算成本。
- Token 消耗、理论 FLOPs、执行延迟及训练资源分析。
- 独立验证、受控执行、预算限制与版本可靠性。
- 能力收益、泛化能力与系统成本的关系。

### 关联章节

- 第二章：后训练、强化学习、持续学习与模型权重更新。
- 3.1 任务规划与推理决策：单任务搜索与决策。
- 3.2 上下文与知识增强：信息组织与上下文管理。
- 3.2 记忆与经验学习：经验积累与复用。
- 3.4 多 Agent 协同：多智能体执行与协作机制。
- 4.3 后训练数据与自我对话：数据生成与训练数据生产。

### 仿真与可视化要求

- 所有性能曲线必须来自原论文数据、实际实验、数学模型或可执行算法。
- 不允许预先指定能力增长曲线和算法性能排名。
- 仿真应包含明确的初始条件、搜索规则、可调参数和评价预算。
- 随机算法应支持固定随机种子及多次重复实验。
- Agent 计算图、版本谱系及结构变化应尽可能由程序生成。
- 区分论文结果、真实模型实验、数学仿真与教学示例。
- 图表使用白色或透明背景，减少装饰性图标，突出计算过程、结构关系与系统资源变化。

## 正式写作前的工作

目前还有三个需要在正式写作前完成的工作：逐篇核验核心论文的算法细节和实验数据；将上述交互仿真落实为可重复执行的 Python 代码；核对最新 GitHub 目录与第二章、第三章的完整正文边界。本次主要核验了公开论文资料，尚未完成全部源码复现。

## 4.5 正文修订使用的一手资料与配图许可

正文保留六节主线和开篇案例。以下为本轮实际核验的图源与补充证据。论文原图保留作者署名，许可按所列**论文版本**核对。原图链接供读者回到原作者站点查看。

| 研究与版本 | 原始图源、证据定位 | 许可与使用方式 |
|---|---|---|
| [TextGrad v1](https://arxiv.org/abs/2406.07496v1) | [Fig. 1](https://arxiv.org/html/2406.07496v1/figure_1.png)，[官方实现](https://github.com/zou-group/textgrad) | CC BY 4.0，正文使用原图 |
| [GEPA v2](https://arxiv.org/abs/2507.19457v2) | [Fig. 3](https://arxiv.org/html/2507.19457v2/FullGepa.png)，Fig. 1 [HotpotQA](https://arxiv.org/html/2507.19457v2/HotpotQABench_qwen3-8b_True_rollout_vs_score.svg)、[IFBench](https://arxiv.org/html/2507.19457v2/IFBench_qwen3-8b_True_rollout_vs_score.svg)，Fig. 2 与附录 D/G/K，[Artifact](https://github.com/gepa-ai/gepa-artifact) | 论文页使用 arXiv 非独占分发许可。[候选生成与评价](images/rsi-gepa-selection.png)对应 §3。量化曲线来自 MIT 授权的作者 Artifact |
| [AlphaEvolve 官方文章](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | [官方架构图](https://lh3.googleusercontent.com/mUd0dQneyWkX6ohzKGk0dE4-vJaSgvgYGPFjWC2krhVWILtIiMFkSxz8OWA3ug17ZzUd61rKPuHFWafiuVJ2j9IVFzHSlklrd5ykNk3t_AZno9gXBfU=w1440)，48 次复数标量乘法及 Gemini Kernel 加速案例 | [程序库、候选生成与分阶段评价](images/rsi-alphaevolve.png) |
| [Dream-RSI v2](https://arxiv.org/abs/2609.14858v2) | [Fig. 1](https://arxiv.org/html/2609.14858v2/Dream-RSI-latest.png)，[Fig. 2](https://arxiv.org/html/2609.14858v2/HRS-latest.png)，[项目主页](https://dream-rsi.com/) | 正文采用[本地重放流程图](images/rsi-dream-replay.png) |
| [AFlow v4](https://arxiv.org/abs/2410.10762v4) | [Fig. 2](https://arxiv.org/html/2410.10762v4/FORMULATION.png)，[Fig. 6](https://arxiv.org/html/2410.10762v4/case_study.png)，§3 与附录 A.6/C | 正文用作者 MIT 仓库的[方法总图](images/aflow-method.jpg)，未改动图面 |
| [Meta-Harness v1](https://arxiv.org/abs/2603.28052v1) | [论文 Fig. 2](https://arxiv.org/html/2603.28052v1/autoharness_v3.png)，[官方 WebP](https://yoonholee.com/meta-harness/static/images/method.webp)，[早期 Demo 数据](https://yoonholee.com/meta-harness/static/data/evo.js)，[最终实验 Artifact](https://github.com/stanford-iris-lab/meta-harness-tbench2-artifact) | 论文 CC BY 4.0，正文采用论文版原图。19 任务 Demo 与最终全量实验分别引用 |
| [DGM v3](https://arxiv.org/abs/2505.22954v3) | [Fig. 1](https://arxiv.org/html/2505.22954v3/conceptual.png)，Fig. 3 [Archive](https://arxiv.org/html/2505.22954v3/dgm_archive.png)、[进程](https://arxiv.org/html/2505.22954v3/dgm_progress.png)，[Sakana AI 官方动画](https://sakana.ai/assets/dgm/dgm-animation.gif) | 论文 CC BY 4.0，正文使用 [draw.io 组合图源](images/dgm-results.drawio) 和 [导出图](images/dgm-results.png)，源图中的两个面板横向排列。官方动画独立许可待核验，正文链接 |
| [Hyperagents v2](https://arxiv.org/abs/2603.19461v2) | [Fig. 1](https://arxiv.org/pdf/2603.19461v2#page=4)，[Table 4](https://arxiv.org/pdf/2603.19461v2#page=39)，[官方源码](https://github.com/facebookresearch/HyperAgents) | CC BY 4.0，从 PDF 第 4 页裁出原图，保留两个面板 |
| [SEAL v2](https://arxiv.org/abs/2506.10943v2) | [论文 Fig. 1](https://arxiv.org/html/2506.10943v2/main_fig.svg)，[MIT 作者主页](https://jyopari.github.io/posts/seal) | 论文 CC BY 4.0，SVG 原图导出为 PNG |
| [RSI-Env v1](https://arxiv.org/abs/2611.01736v1) | [Fig. 1](https://arxiv.org/html/2611.01736v1/framework.svg)，分离沙箱研究环境与 Host Controller | 正文采用[本地环境边界图](images/rsi-env-boundaries.png) |
| [CoEvo-RSI（2026-10）v1](https://arxiv.org/abs/2610.25078v1) | [§3.1 TIMR、Fig. 8](https://arxiv.org/html/2610.25078v1)，接口违例计数 | CC BY 4.0，本节引用方法 |
| [CoEvo-RSI（2026-12）v1](https://arxiv.org/abs/2612.06756v1) | [Fig. 1](https://arxiv.org/html/2612.06756v1/fig_main.svg)、[Fig. 2](https://arxiv.org/html/2612.06756v1/fig_compat.png)、附录 N/O；40 轮留出曲线与 Terminal-Bench 2 兼容矩阵 | CC BY 4.0，使用两张原图。第 0/13 轮交互项为 3.6 个百分点 |
| [RRSI v3](https://arxiv.org/abs/2609.24972v3) | [Fig. 2](https://arxiv.org/html/2609.24972v3/pipeline.png)、[Fig. 3](https://arxiv.org/html/2609.24972v3/main_results.svg)、Table 2 与附录 D | 正文用作者 Apache 2.0 仓库的[总览图](images/rrsi-overview.png)，未改动图面。Table 2 消融数据仍用表格呈现 |

CC BY 4.0 的条款见 [Creative Commons](https://creativecommons.org/licenses/by/4.0/deed.zh-hans)。保留的作者图为开篇知识地图、任务执行与搜索的统一闭环、工作流结构变化，旧版图源仍在 images 中供查阅。

### 本地配图与上游许可

| 正文使用 | 原始出处 | 使用方式与许可 |
| --- | --- | --- |
| [AFlow 方法总图](images/aflow-method.jpg) | [作者仓库图档](https://github.com/FoundationAgents/AFlow/blob/main/assets/AFLOW-method.jpg) | 本地 JPEG，保留原图。[MIT 许可](images/aflow-figure-license.txt) |
| [RRSI 总览](images/rrsi-overview.png) | [作者仓库图档](https://github.com/google-research/rrsi/blob/main/assets/rrsi_overview.png) | 本地 PNG，保留原图。[Apache 2.0 许可](images/rrsi-figure-license.txt) |
| [GEPA 预算对照](images/gepa-budget.png) | 作者 Artifact 的 [HotpotQA](https://github.com/gepa-ai/gepa-artifact/blob/main/figures/HotpotQABench_qwen3-8b_True_rollout_vs_score_gepawmerge.pdf) 与 [IFBench](https://github.com/gepa-ai/gepa-artifact/blob/main/figures/IFBench_qwen3-8b_True_rollout_vs_score_gepawmerge.pdf) 原版 PDF | 300 DPI 栅格化，保留刻度和图例，内嵌于[组图源稿](images/gepa-budget.drawio)。[MIT 许可](images/gepa-figure-license.txt) |
| [GEPA 方法](images/rsi-gepa-selection.png)、[Dream-RSI 重放](images/rsi-dream-replay.png)、[RSI-Env 边界](images/rsi-env-boundaries.png) | 上文所列论文版本和对应图号 | 源稿包括 [GEPA 源稿](images/rsi-gepa-selection.drawio)、[Dream-RSI 源稿](images/rsi-dream-replay.drawio)、[RSI-Env 源稿](images/rsi-env-boundaries.drawio) |

### 待核验微信资料

评审附件仅有以下文章 ID，缺少可访问的正文或完整链接，主题和对应论文均待核验。

| 序号 | 文章 ID |
|---|---|
| 1 | 2247485654 |
| 2 | 2651076001 |
| 3 | 2652814567 |
| 4 | 2247483788 |
| 5 | 2247489294 |
| 6 | 2652734902 |
| 7 | 2247720064 |

### 终审新增图表与可复现算例

- GEPA 的两条实测曲线来自 MIT 授权的 [GEPA Artifact](https://github.com/gepa-ai/gepa-artifact/tree/main/figures)。作者分发的 Qwen3-8B 两份 PDF 含 GEPA+Merge 配置。将图栅格化后内嵌在 [draw.io 画布](images/gepa-budget.drawio)，保留双面板和原坐标，再一次性导出[正文图](images/gepa-budget.png)。论文 [Figure 1](https://arxiv.org/html/2507.19457v2#S1.F1) 保留作版本对照。P1–P4 散点按正文教学数据计算，图源为 [rsi-figures.py](images/rsi-figures.py)。
- Hyperagents v2 Table 4 五次运行的 Improvement@50 实验取中位数，图表沿用原表单位。计算见 [rsi-figures.py](images/rsi-figures.py)。
- [AlphaEvolve 技术报告 §3.3.2](https://arxiv.org/html/2506.13131#S3.SS3.SSS2) 报告多个 Kernel 的平均加速 23% 和端到端训练耗时减少 1%。Amdahl 公式在正文仅用于说明局部加速与端到端收益的关系。
- [Grounded RSI v2](https://arxiv.org/abs/2611.39595v2) 的 [Figure 1](https://arxiv.org/html/2611.39595v2/teaser.png) 对比同一留出仿真任务，预算为 14 次 LLM 请求。正文表格列出两版的任务结果与请求预算。
- [DGM 父本采样](images/rsi-lab.html?panel=dgm) 根据 v3 附录 C.2 计算，候选数据为教学设定。[固定评价预算](images/rsi-lab.html?panel=fixed) 用二项尾和给出最高值与选择偏差。[Decode 流量](images/rsi-lab.html?panel=decode) 单独作为扩展实验保留。

## 本版实验与复现

归档搜索在 40 个种子上给出分位带。噪声实验合并两种预算模式，章末跨任务实验只让改进器修改提案次序，在共同初始任务策略上测迁移。

[统一报告快照](../01-AgentWorkload/images/report-fixture.json) · [首要实验入口](../01-AgentWorkload/images/chapter-labs.html#noise) · [对照实验入口](../01-AgentWorkload/images/chapter-labs.html#recursive) · [数值校验](../01-AgentWorkload/images/chapter-labs-check.mjs)

## 正文配图去向

| 正文位置 | 图稿与用途 |
| --- | --- |
| 自我进化的基本原理 | [任务层与改进层闭环](images/rsi-two-levels.png) · [源稿](images/rsi-two-levels.drawio)。 |
| DGM 与 Hyperagents | DGM v3 [Figure 3 原址](https://arxiv.org/html/2505.22954v3#S4.F3)记录父本谱系，正文保留[组合图](images/dgm-results.png) · [源稿](images/dgm-results.drawio)。[Hyperagents 边界](images/hyperagents-boundary.png) · [源稿](images/hyperagents-boundary.drawio)保留在正文。 |
| Hyperagents 如何检验元层改进 | [任务能力与改进能力](images/rsi-metrics.png) · [源稿](images/rsi-metrics.drawio)在指标公式后展开，沿用正文符号和章末迁移对照。 |
| 自主研究与具身智能 | [Autoresearch](images/rsi-autoresearch.png) · [源稿](images/rsi-autoresearch.drawio)进入正文，解释可编辑训练文件、固定评价及试验记录。紧接 Grounded RSI v2 [Figure 1](https://arxiv.org/html/2611.39595v2/teaser.png) 的请求预算对照。 |

## 资料与阅读定位

以下资料按正文首次引用顺序排列。每条注明可核对的机制、数据或原图位置。

- **原始论文** [Self-Refine: Iterative Refinement with Self-Feedback](<https://arxiv.org/abs/2303.17651>) — 核查任务内反馈和回答改写。
- **原始论文** [Reflexion: Language Agents with Verbal Reinforcement Learning](<https://arxiv.org/abs/2303.11366>) — 核查语言经验如何进入后续尝试。
- **原始论文** [Self-Rewarding Language Models](<https://arxiv.org/abs/2401.10020>) — 核查生成偏好信号和权重更新。
- **原始论文** [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](<https://arxiv.org/html/2505.22954v3>) — 查 Figures 1、3、附录 C.2 和消融，区分归档与父本选择。
- **原始论文** [TextGrad: Automatic "Differentiation" via Text](<https://arxiv.org/abs/2406.07496v1>) — 对照 Figure 1 中的数值梯度与文字反馈。
- **原始论文** [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](<https://arxiv.org/html/2507.19457v2>) — 定位 Figures 1、3 和附录 K，核查预算、逐实例选择和实际修改。
- **开源项目** [GEPA Artifact](<https://github.com/gepa-ai/gepa-artifact>) — 定位训练与复现实验脚本。
- **原始论文** [Mathematical discoveries from program search with large language models](<https://www.nature.com/articles/s41586-023-06924-6>) — 查看固定骨架、程序库与候选评价。
- **工程文章** [AlphaEvolve: A Gemini-powered coding agent for designing advanced algorithms](<https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/>) — 查看程序库、数学发现和系统架构。
- **技术报告** [AlphaEvolve: A coding agent for scientific and algorithmic discovery](<https://arxiv.org/html/2506.13131>) — 读 §3.3.2 的局部 Kernel 运行时间与端到端训练耗时。
- **原始论文** [Dream-RSI: Recursive Self-Improvement through Evolving Worlds](<https://arxiv.org/html/2609.14858v2>) — 读 Figures 1–2 的搜索发现与离线重放。
- **原始论文** [Automated Design of Agentic Systems](<https://arxiv.org/abs/2408.08435>) — 核查 Meta Agent Search 的可编辑程序与验证。
- **原始论文** [AFlow: Automating Agentic Workflow Generation](<https://arxiv.org/html/2410.10762v4>) — 读 Figure 2、§3 和附录 C 的结构搜索与演进案例。
- **原始论文** [Meta-Harness: End-to-End Optimization of Model Harnesses](<https://arxiv.org/abs/2603.28052v1>) — 读 Figure 2 和跨模型迁移结果。
- **项目演示** [Meta-Harness Project Demo](<https://yoonholee.com/meta-harness/>) — 查看早期 Demo 的任务面板和候选版本。
- **实验数据** [Meta-Harness Demo Evolution Data](<https://yoonholee.com/meta-harness/static/data/evo.js>) — 复核早期 Demo 的逐轮候选数据，区分最后评测。
- **原始论文** [Gödel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements](<https://arxiv.org/abs/cs/0309048>) — 核查可证明自修改的条件。
- **工程文章** [The Darwin Gödel Machine: AI that improves itself by rewriting its own code](<https://sakana.ai/dgm/>) — 查看编辑、文件查看和候选生成的改动案例。
- **原始论文** [Hyperagents](<https://arxiv.org/pdf/2603.19461v2>) — 查 Figure 1、§5.2 和 Table 4，比较任务层与改进层迁移。
- **原始论文** [RSIFlow: Adaptive Self-Improvement Workflows with an Evolving Meta-Agent](<https://arxiv.org/abs/2610.21791>) — 查改进工作流派发和元层经验写入。
- **原始论文** [Self-Improvement Memory Enables Continual Recursive Self-Improvement](<https://arxiv.org/abs/2611.18856v2>) — 比较继承记忆和仅继承 Harness 的配对延续实验。
- **开源项目** [autoresearch](<https://github.com/karpathy/autoresearch>) — 核查固定训练时长、可修改文件和验证记录。
- **原始论文** [Grounded Recursive Self-Improvement of Robot Agents](<https://arxiv.org/abs/2611.39595v2>) — 对照 Figure 1 和留出任务的请求预算。
- **原始论文** [Self-Adapting Language Models](<https://arxiv.org/abs/2506.10943v2>) — 查 Figure 1 和 ReST-EM 内外层训练。
- **原始论文** [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](<https://arxiv.org/html/2611.01736v1>) — 核查 Host Controller 和可编辑研究环境的边界。
- **原始论文** [RSIGym: A Flexible Environment for Recursive Self-Improvement](<https://arxiv.org/abs/2610.10310>) — 核查服务结构、预算及 RSI-Index。
- **原始论文** [CoEvo-RSI: When Harnesses Evolve, Which Models Should Follow?](<https://arxiv.org/html/2610.25078v1>) — 读 §3.1 中的接口失配指标。
- **原始论文** [CoEvo-RSI: A Recursive Self-Improvement Framework for Long-Horizon Model–Harness Co-Evolution](<https://arxiv.org/html/2612.06756v1>) — 核查 Figures 1–2 与附录 N/O 的留出曲线和兼容矩阵。
- **原始论文** [RRSI: Regularized Recursive Self-Improvement of Agent Harnesses](<https://arxiv.org/html/2609.24972v3>) — 对照 Figure 2 的正则化、Table 2 消融和附录 D。

[Autoresearch 实验进度](https://github.com/karpathy/autoresearch/blob/master/progress.png)记录了各次试验。[Sakana AI 动画](https://sakana.ai/assets/dgm/dgm-animation.gif)展示了 DGM 的编辑循环。

## 第三方矢量图与 PNG 导出

| 配图 | 正文或图注使用 | 原始矢量文件 |
| --- | --- | --- |
| CoEvo-RSI Figure 1 的留出曲线 | [PNG](images/coevo-progress.png) | [SVG](images/coevo-progress.svg) |
| SEAL Figure 1 的内外层更新 | [PNG](images/seal.png) | [SVG](images/seal.svg) |

## 应用操作案例

[出图案例](../03-AgentApplications/section.html#绘图案例从失败观测到交付)区分一次改图、验收规则复用和接受可继承的改进机制。
