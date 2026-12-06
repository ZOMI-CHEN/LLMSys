<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.2 Planng 与 Decision

我认为本节最重要的不是介绍有哪些 Agent Planning 算法，而是回答一个根本问题：

**大模型如何将一个复杂目标转化为可执行、可验证、可动态调整的行动序列，并在有限计算资源下完成任务？**

整个章节应该围绕以下技术演进展开：

图 4.2-1　从单次模型生成到动态任务规划的能力演进（概念示意，并非严格的历史顺序）

![从单次模型生成到动态任务规划的能力演进（概念示意，并非严格的历史顺序）](images/ScreenShot_2026-12-06_010223_067@2x.png)

这条主线与第三章的区别在于：第三章研究模型如何学习推理和行动能力，第四章开始研究模型如何在实际运行过程中组织和使用这些能力。

## 与其他章节的内容边界

我核对了目前 GitHub 上 LLMSys 的公开目录，第四章共有 6 节，分别覆盖 Agent 计算范式、任务规划、上下文、记忆、多 Agent 和自我进化。这个结构本身是合理的，不需要调整。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

ZOMI-CHEN/LLMSys: 《大模型系统》日常工作的分享积累，欢迎贡献 · GitHub+1

但需要明确每一节拥有的核心技术问题。

| 章节                      | 核心技术问题                | 4.2 的内容边界                         |
| ----------------------- | --------------------- | --------------------------------- |
| 2.11 世界模型与具身智能          | 环境表示与未来状态预测           | 只讲如何利用预测结果进行规划                    |
| 3.4 奖励建模与偏好优化           | 评价信号如何学习              | 不重复 Verifier 的训练                  |
| 3.6 大模型 RL 算法           | 模型策略如何优化              | 不重复 RL 算法                         |
| 3.8 Agentic RL 与长轨迹学习   | 长程行动能力如何习得            | 不重复 Rollout 训练与 Credit Assignment |
| 4.1 Agent 计算范式          | Agent 的基本运行机制         | 不重复 Agent 定义与基础循环                 |
| **4.2 Planng 与 Decision**       | **目标分解、行动选择、搜索与动态决策** | **本节核心**                          |
| 4.3 上下文与知识增强            | 决策所需信息如何组织            | 不展开 RAG、Context Engineering       |
| 4.4 Memory 与 Experience             | 历史经验如何积累和复用           | 不展开长期记忆与经验学习                      |
| 4.5 Multi Agent          | 多个自主决策主体如何协作          | 聚焦单 Agent 的任务规划                   |
| 4.6 RSI 自我进化           | Agent 如何持续改进自身能力      | 不展开跨任务自我改进                        |
| 第14章 大模型推理引擎            | 模型计算如何高效执行            | 不展开算子、KV Cache 优化                 |
| 第15章 Agentic Infra 相关内容 | Agent 工作负载如何高效调度      | 不展开分布式 Runtime 实现                 |

特别需要区分三个容易混淆的概念：

- **Reasoning RL：** 通过训练提升模型推理能力。
- **Inference-time Reasoning：** 在推理阶段使用更多计算探索可能的解。
- **Agent Planning：** 面向环境、任务目标和约束，决定接下来应该采取什么行动。

另外，Reflection 可以保留在 4.2，但仅限于**当前任务内的纠错与重新规划**。跨任务的经验积累放到 4.4，跨任务的自主能力改进放到 4.6。

这样第三章和第四章就可以形成非常清晰的逻辑关系。

## 建议补充的重要技术方向

结合经典研究与 2025—2026 年的技术发展，我建议增加以下六个方向，并将其融入正文，而不是单独设置前沿技术小节。

| 技术方向    | 代表技术                                        | 重要程度  | 写作建议        |
| ------- | ------------------------------------------- | ----- | ----------- |
| 结构化任务规划 | ReWOO、LLMCompiler、Task DAG                  | 9/10  | 重点增加        |
| 层次化任务规划 | Hierarchical Planning、Subgoal Planning      | 9/10  | 重点增加        |
| 推理时计算扩展 | Best-of-N、ToT、MCTS、LATS                     | 9/10  | 统一数学表达      |
| 自适应计算预算 | Adaptive Test-Time Compute、Dynamic Planning | 10/10 | 作为技术演进重点    |
| 预测式规划   | World Model Planning、Lookahead、MPC          | 9/10  | 扩展到多模态与具身智能 |
| 可验证长程执行 | Verification、Local Replanning、Termination   | 10/10 | 作为闭环决策的核心   |

其中，我认为最值得增加的是下面三个内容。

### 从自然语言规划到结构化任务图

早期 Agent 的规划往往是一段自然语言：

> 第一步执行 A，第二步执行 B，第三步根据结果执行 C。

但对于大模型系统而言，真正有价值的是将自然语言规划转化为具有依赖关系的任务图。

图 4.2-2　从线性任务序列到具有依赖关系的有向无环图

![从线性任务序列到具有依赖关系的有向无环图](images/ScreenShot_2026-12-06_010301_205@2x.png)

LLMCompiler 就是非常适合《大模型系统》的一个案例，它将规划、任务依赖解析和并行执行联系起来，并支持根据执行结果重新规划。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+1

这部分可以自然引出任务并行度、关键路径、模型调用次数与执行延迟。

### 从固定推理预算到动态计算分配

传统 Agent 往往使用固定的规划深度、最大重试次数或者固定的搜索宽度。

但简单任务不需要大量推理，复杂任务又不能只依赖一次生成。

2026 年 2 月更新的论文 [Learning When to Plan](https://arxiv.org/abs/2509.03581?utm_source=chatgpt.com)，已经开始研究 Agent 在环境交互中何时进行规划、何时采取行动，以及如何动态分配 Test-Time Compute。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

我认为这是本节面向 2028 年最值得强调的方向之一。

图 4.2-3　根据任务状态动态选择推理计算路径

![根据任务状态动态选择推理计算路径](images/ScreenShot_2026-12-06_010313_644@2x.png)

未来 Agent 的核心问题不仅仅是 Think More，而是：

**When to Think、How Much to Think、When to Act、When to Stop。**

### 从反应式行动到预测式行动

这一点可以很好地将第二章的世界模型与第四章的 Agent 联系起来。

ReAct 更强调根据已经发生的环境反馈采取下一步行动，而基于世界模型的规划则允许 Agent 在真实行动之前预测多个可能的未来。

**Reactive Planning：反应式规划**

**Predictive Planning：预测式规划**

图 4.2-4　真实环境反馈与世界模型预测的区别

![真实环境反馈与世界模型预测的区别](images/ScreenShot_2026-12-06_010323_711@2x.png)

2026 年已经有研究探索将世界模型、图搜索、预测可信度和 Agent 决策结合，例如 GATS、WorldEvolver 等。不过这些仍属于探索中的研究路线，不宜描述为已经统一的行业技术标准。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+2

这里不需要重复世界模型的架构和训练原理，而是重点解释：

- 如何利用预测的未来状态进行行动选择。
- 如何在真实环境执行与虚拟环境搜索之间权衡。
- 为什么预测误差会随着规划长度增长。
- 为什么具身智能需要短期执行、滚动预测与重新规划。

## 正式章节 PLAN

建议采用 **6 个正文小节**，将基础原理、规划结构、推理搜索、反馈决策、计算扩展与系统仿真串联起来。

| 正文小节        | 核心解决的问题 |
| ----------- | --------------- |
| 任务规划与决策建模   | 将复杂目标转化为计算问题 |
| 任务分解与层次化规划  | 组织任务及其依赖关系 |
| 推理与行动搜索     | 探索并选择更优行动路径 |
| 验证反馈与动态重规划  | 修正错误并维持任务目标 |
| 长程规划与自适应计算  | 控制规划深度与计算成本 |
| 任务规划性能建模与仿真 | 揭示任务成功率与系统开销的关系 |

仿真并不是全部集中在最后一节，前面每个技术小节都应该包含对应的结构图与局部实验，最后一节进行端到端综合分析。

### 任务规划与决策建模

**核心问题：如何将一个复杂任务表示为大模型能够求解的决策问题？**

这一小节不需要太长，主要是建立后续内容统一使用的数学表达。

建议正文内容包括：

- 任务目标 Goal 与任务约束 Constraint。
- 环境状态 State 与可观察信息 Observation。
- 行动空间 Action Space。
- 子目标 Subgoal 与任务完成条件。
- 计划 Plan、策略 Policy 与执行轨迹 Trajectory 的区别。
- 任务效用与计算预算。

这里尤其需要区分 Plan 和 Policy。

计划是面向特定目标的行动安排：

\\[ \mathcal P=(a_1,a_2,\ldots,a_H) \\]

策略则根据当前可用信息决定下一步行动：

\\[ a_t\sim\pi\_\theta(a_t\mid h_t,g) \\]

其中 \\(h_t\\) 是当前可用的历史信息，\\(g\\) 是任务目标。

开放环境下，Agent 不一定知道完整的真实环境状态，因此不能简单地假设每一步都是确定性的。

最终将本节的规划问题统一表示为：

\\[ \mathcal P^\*= \arg\max\_{\mathcal P} \mathbb E\left[ U(\tau,g) -\lambda C(\tau) -\mu R(\tau) \right] \\]

其中：

| 符号                | 含义             |
| ----------------- | -------------- |
| \\(U(\tau,g)\\)   | 执行轨迹对任务目标的完成效用 |
| \\(C(\tau)\\)     | 计算、时间与工具调用成本   |
| \\(R(\tau)\\)     | 执行风险或约束违反代价    |
| \\(\lambda,\mu\\) | 成本与风险权重        |

这里不再推导 MDP、POMDP、Bellman Equation 和 RL 优化过程，直接引用 3.5 和 3.8 的知识。

**建议配图：** Goal、Plan、Policy、Action、Trajectory 的关系图。

### 任务分解与层次化规划

**核心问题：如何将复杂目标分解成可执行、可并行、有依赖关系的子任务？**

这一部分建议作为本节第一个重点。

#### 技术演进

**Sequential Planning**

线性任务分解，按顺序执行子任务。

Plan-and-Execute、Plan-and-Solve

**Hierarchical Planning**

从全局目标逐层细化到子目标与具体行动。

Subgoal、HTN、长程任务分解

**Graph-based Planning**

显式表示任务依赖关系与并行机会。

ReWOO、LLMCompiler、Task DAG

**Dynamic Planning**

执行过程中根据环境状态修改计划结构。

Conditional Plan、Replanning

图 4.2-5　不同的任务规划结构

建议这里加入少量传统 AI Planning 知识，例如 HTN（Hierarchical Task Network）、行动前置条件、行动效果和任务依赖关系。

不需要详细展开 STRIPS、PDDL 的语法，但应该让读者知道，任务规划并不是大模型出现后才诞生的技术。

#### 系统分析重点

设任务图为：

\\[ G=(V,E) \\]

其中 \\(V\\) 表示任务集合，\\(E\\) 表示任务依赖关系。

在不考虑调度开销和资源竞争的理想情况下：

\\[ T\_{\mathrm{serial}}=\sum\_{v\in V}t_v \\]

\\[ T\_{\mathrm{parallel}}\geq \max\_{p\in\mathrm{Paths}(G)} \sum\_{v\in p}t_v \\]

也就是任务的关键路径决定了理想并行执行的延迟下界。

#### 任务图执行时间仿真

固定任务依赖：A → (B, C) → D → E，假设无额外调度开销

串行执行2 个执行单元3 个执行单元

总工作量

**12 s**

完成时间

**9 s**

加速比

**1.33×**

图 4.2-6　任务并行度与关键路径的关系。此处为确定性教学仿真。

![任务并行度与关键路径的关系。此处为确定性教学仿真](images/ScreenShot_2026-12-06_010352_429@2x.png)

这个例子还能够说明一个重要问题：增加计算资源并不一定继续降低延迟，因为任务依赖关系限制了最大并行度。

### 推理与行动搜索

**核心问题：当存在多种可能的行动路径时，如何寻找更优的决策？**

这里不建议按照 CoT、ToT、GoT、LATS 的论文顺序逐一介绍，而应该从搜索空间的结构入手。

**Chain of Thought**

单条推理路径

**Best-of-N**

多条独立候选路径

**Tree of Thoughts**

分支探索与路径剪枝

**Graph of Thoughts**

候选状态关联与合并

图 4.2-7　不同推理搜索结构的对比示意

![不同推理搜索结构的对比示意](images/ScreenShot_2026-12-06_010403_613@2x.png)

建议按照以下技术层次展开。

| 方法               | 搜索对象   | 主要特点     | 主要代价      |
| ---------------- | ------ | -------- | --------- |
| CoT              | 中间推理步骤 | 单路径生成    | 容易累积错误    |
| Self-Consistency | 多条推理结果 | 一致性投票    | 重复生成      |
| Best-of-N        | 完整候选解  | 候选评分与筛选  | 多次推理及评分   |
| ReAct            | 环境行动轨迹 | 推理与行动交替  | 多轮模型调用    |
| ToT              | 中间推理状态 | 搜索与剪枝    | 搜索空间扩展    |
| GoT              | 推理状态图  | 状态关联与聚合  | 图维护及评价成本  |
| MCTS / LATS      | 潜在行动轨迹 | 探索、评价、回传 | 多轮搜索与环境模拟 |

其中 ReAct 本身不是树搜索算法，而是一种推理与行动交替的决策模式。应该明确区分。

ToT 原始论文主要研究中间推理状态的探索；LATS 则进一步将语言模型搜索与环境行动结合。这两者适合用同一个任务案例进行对比。

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

数字对象识别+1

#### 数学认知

如果每个节点平均产生 \\(b\\) 个分支，规划深度为 \\(d\\)，完整树搜索的节点数为：

\\[ N\_{\mathrm{nodes}}=\sum\_{i=0}^{d}b^i \\]

因此必须进一步引入 Beam Search、Pruning、Early Stopping、Value Estimation 等机制。

#### 推理搜索空间增长仿真

搜索分支数 b

**3**

搜索深度 d

**4**

完整搜索节点数

**121**

叶节点数

**81**

完整树搜索

仅保留单路径的逐层候选搜索

图 4.2-8　不同搜索策略的节点增长规律，纵轴为对数坐标

![不同搜索策略的节点增长规律，纵轴为对数坐标](images/ScreenShot_2026-12-06_010414_179@2x.png)

对于《大模型系统》，这张曲线图比单纯介绍 MCTS 算法更有价值，因为它直接说明了推理计算量增长的根本原因。

### 验证反馈与动态重规划

**核心问题：如何判断当前行动是否正确，以及发现错误后应该如何恢复？**

建议把原有大纲的 Reflection 与 Verifier 扩展为一个完整的决策反馈机制。

这一部分应该形成以下技术主线：

**行动验证 → 错误定位 → 局部修正 → 全局重规划 → 终止判断。**

图 4.2-9　具有验证、修正与终止机制的规划架构

![具有验证、修正与终止机制的规划架构](images/ScreenShot_2026-12-06_010423_638@2x.png)

#### Verifier 的分类

| 验证方式                         | 代表场景         | 主要特点     |
| ---------------------------- | ------------ | -------- |
| Rule-based Verification      | 格式、约束检查      | 确定性强     |
| Execution-based Verification | 代码测试、模拟执行    | 依赖真实执行反馈 |
| Model-based Verification     | 文本、图像、视频质量评价 | 可以处理复杂语义 |
| Process Verification         | 中间步骤与行动检查    | 提前发现错误   |
| Outcome Verification         | 最终任务完成检查     | 检查最终结果   |

这里需要强调，Verifier 不是 Reward Model 的简单同义词。两者可以共享模型结构，但前者在这里承担的是运行时验证和决策功能。

另外，也不能默认模型的 Self-Reflection 一定能够纠正错误。缺少外部证据的自我反思可能强化原有错误，Verifier 本身也可能出现误判。

#### 建议增加的技术内容

这里建议重点增加：

- Self-Refine 与 Reflexion 的当前任务修正机制。
- Local Repair 与 Global Replanning 的区别。
- Verifier 误判、漏判及错误反馈。
- Checkpoint、任务里程碑与局部恢复。
- Budget Exhaustion、Early Stopping 与失败终止。
- 不可逆行动的执行前验证。

2026 年 3 月 Anthropic 发布的长程任务 Harness 设计实践，可以作为工程案例，重点分析生成、评价与任务完成检查，而不展开 Harness 的基础设施实现。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

Anthropic+1

#### 仿真方向：Verifier 可靠性与重试收益

#### 验证能力对任务成功率的影响

理想 Verifier中等可靠性 Verifier低可靠性 Verifier

0%25%50%75%100%012345

图 4.2-10　示意性仿真曲线，非真实模型测试结果。假设初始成功率相同，但错误检出和修复能力不同。

这部分正式实验还应该同时输出平均重试次数、错误接受率、正确结果拒绝率和任务延迟，而不能只显示成功率。

### 长程规划与自适应计算

**核心问题：任务越来越复杂时，如何有效分配规划、搜索和行动所需的计算资源？**

我建议将这一小节作为整篇文章的技术高潮，也是区别于一般 Agent 教程的重点。

#### 长程任务的误差累积

假设每一步行动独立成功的概率为 \\(p\\)，且所有行动都必须成功，则长度为 \\(H\\) 的任务成功率为：

\\[ P\_{\mathrm{task}}=p^H \\]

#### 长程任务的成功率衰减

单步成功率

**95%**

10 步任务

**59.87%**

50 步任务

**7.69%**

100 步任务

**0.59%**

当前 95%

99%

90%

图 4.2-11　独立行动且没有错误恢复机制时的理论成功率

![独立行动且没有错误恢复机制时的理论成功率](images/ScreenShot_2026-12-06_010438_101@2x.png)

即使单步成功率达到 99%，在上述简化假设下，连续 100 步的任务成功率也只有约 36.6%。

这不是实际 Agent 成功率的预测模型，因为真实任务中存在错误相关性、可选行动和恢复机制，但它非常适合解释为什么 Long-Horizon Agent 需要分层规划与持续验证。

#### 预测式规划与滚动规划

这里引入以下内容：

| 技术                                 | 核心机制               |
| ---------------------------------- | ------------------ |
| Lookahead Planning                 | 在执行之前探索未来状态        |
| Model-based Planning               | 使用世界模型预测行动后果       |
| Receding Horizon Planning          | 规划多个步骤，只执行近期行动     |
| Model Predictive Control           | 基于最新状态重复求解有限时域规划问题 |
| Hierarchical Long-Horizon Planning | 将长任务分解为多个短期子目标     |

实际执行

未来预测

图 4.2-12　滚动时域规划与动态环境反馈

![滚动时域规划与动态环境反馈](images/ScreenShot_2026-12-06_010447_903@2x.png)

这部分对于视频生成、具身智能、机器人行动以及世界模型尤其重要。

#### Adaptive Test-Time Compute

这里可以将推理计算扩展分为五种不同的维度。

| 计算扩展维度 | 扩展方式                | 计算负载变化                |
| ------ | ------------------- | --------------------- |
| 推理深度   | 增加 Reasoning Tokens | Decode 长度增加           |
| 推理宽度   | 增加候选数量              | 并行生成请求增加              |
| 规划深度   | 增加未来行动步数            | 长轨迹与状态搜索增加            |
| 验证频率   | 增加 Verifier 调用      | 额外模型计算                |
| 重新规划   | 修改或重建任务计划           | Prefill 与 Decode 重复发生 |

建议引入一个计算预算分配的基本模型：

\\[ B\_{\mathrm{total}}= B\_{\mathrm{plan}}+ B\_{\mathrm{search}}+ B\_{\mathrm{verify}}+ B\_{\mathrm{repair}} \\]

Agent 的优化目标不应该仅仅是最大化推理计算，而应该是在固定计算预算下实现尽可能高的任务效用。

#### 计算预算与任务成功率

固定单路径固定多候选搜索自适应计算分配

0%25%50%75%100%1×2×4×8×16×32×

图 4.2-13　预期研究趋势示意，数据仅用于说明实验设计，并不代表自适应规划必然优于其他方法。

需要注意，自适应计算分配也存在额外开销。如果任务难度判断错误，或者不断重新规划，也可能出现计算浪费和行动振荡。

### 任务规划性能建模与仿真

**核心问题：不同任务规划结构，最终会产生怎样的大模型系统计算负载？**

原本你提出的仿真方案是：

> 用同一工具集合比较单轮规划、多步分解和带 verifier 的重试，记录成功率与工具调用。

我认为这个方案还不够，因为它只能观察外部表现，不能解释任务结构和模型内部计算之间的联系。

建议将贯穿模型的仿真分成三个层次。

#### 统一贯穿模型

![50B Dense 层与 500B-A40 MoE 专家路由示意](images/ScreenShot_2026-12-06_010500_848@2x.png)

继续使用 LLMSys 全书已经确定的两个参考模型。

LLMSys Dense

**50B**

Dense Transformer

每 Token 激活全部 Dense 层中的相关权重。

LLMSys MoE

**500B-A40**

MoE Transformer

每 Token 按路由激活部分专家与共享参数。

两类参考模型不一定具有相同的规划能力，也不能仅根据 40B 与 50B 的激活参数判断任务成功率。

因此建议设计两组实验：

**实验组一：固定决策轨迹。** 对相同输入 Token、输出 Token、工具调用和规划路径，比较 Dense 与 MoE 的计算成本。

**实验组二：固定任务预算。** 根据可配置的模型决策能力，仿真不同策略的任务成功率与计算成本；有实际模型可用时，再替换为真实测量结果。

#### 统一贯穿任务

我建议采用一个具有环境反馈、任务依赖和多模态生成的案例，而不是只使用数学题或者简单的搜索问答。

例如：**多模态视频创作 Agent。**

用户目标：根据一组原始视频、图片和语音素材，生成符合主题要求的短视频，并通过质量与约束检查。

图 4.2-14　单 Agent 控制多模态模型与工具的任务图

![单 Agent 控制多模态模型与工具的任务图](images/ScreenShot_2026-12-06_010516_318@2x.png)

这里的片段筛选、语音分析、视觉风格模块都是可以调用的模型或工具，不定义为独立自主 Agent，避免提前进入 4.5 Multi Agent。

这样，一个贯穿案例就能够同时覆盖：

| 模型类型                   | 在任务规划中的作用      |
| ---------------------- | -------------- |
| Dense / MoE LLM        | 任务分解、决策、工具选择   |
| VLM                    | 视频与图像内容理解      |
| Speech Model           | 语音识别、音频分析、语音生成 |
| Diffusion / Flow Model | 图片或视频内容生成      |
| World Model            | 可选的未来状态与行动效果预测 |
| Verifier               | 评价结果、检查约束、触发修正 |

这能够体现 LLMSys 并不是一本仅仅讲语言模型的书。

#### 统一性能建模

对于 Agent 的整个任务执行过程，建议记录如下指标。

\\[ N\_{\mathrm{model}}= N\_{\mathrm{plan}}+ N\_{\mathrm{reason}}+ N\_{\mathrm{verify}}+ N\_{\mathrm{replan}} \\]

这里假设每次模型调用按主要功能互斥归类。

总模型计算成本为：

\\[ C\_{\mathrm{model}}= \sum\_{i=1}^{N\_{\mathrm{model}}} \left( C\_{\mathrm{prefill}}^{(i)} +C\_{\mathrm{decode}}^{(i)} \right) \\]

总系统成本进一步包括多模态生成与外部工具：

\\[ C\_{\mathrm{total}}= C\_{\mathrm{model}}+ C\_{\mathrm{generation}}+ C\_{\mathrm{tool}}+ C\_{\mathrm{runtime}} \\]

这些成本项需要使用统一的计量单位，例如费用或能耗，而不能直接将 Token 数、秒数与 FLOPs 相加。

任务延迟则应该沿任务执行图的实际关键路径计算，不能简单地把所有模型执行时间与工具执行时间相加，因为部分计算与工具调用可以并行。

#### 建议开展六组仿真实验

| 实验          | 自变量               | 观测指标                | 可视化形式       |
| ----------- | ----------------- | ------------------- | ----------- |
| 任务分解        | 子任务粒度、依赖关系        | 延迟、关键路径             | DAG + 甘特图   |
| 搜索空间        | 搜索宽度、深度           | 节点数、模型调用量           | 搜索树 + 对数曲线  |
| 长程决策        | 行动步数、单步错误率        | 任务成功率               | 多组衰减曲线      |
| 验证与修复       | Verifier 准确率、验证频率 | 重试率、错误恢复率           | 曲线 + 热力图    |
| 动态计算        | 计算预算、任务难度         | 成功率、单位成功成本          | Pareto 前沿   |
| Dense 与 MoE | 模型类型、规划策略         | Prefill、Decode、资源开销 | 堆叠柱状图 + 时序图 |

其中我特别建议增加单位成功任务成本：

\\[ C\_{\mathrm{success}}= \frac{\mathbb E[C\_{\mathrm{task}}]} {P\_{\mathrm{success}}} \\]

相比单 Token 成本，它更能够体现 Agent 工作负载的特点。

#### 任务成功率与系统成本的权衡

![任务成功率与归一化计算成本的教学对照](images/ScreenShot_2026-12-06_010529_220@2x.png)

示例：每种规划策略对应不同的成本与成功率图 4.2-15　质量与成本的 Pareto 权衡示意。所有点均为教学假设，不是方法的实测排名。

这个图最终应该回答：如果要达到同样的任务成功率，哪一种规划决策方式需要更少的系统资源？

## 多模态、Diffusion 与世界模型的内容融入

我不建议单独增加一个「多模态 Agent 规划」小节。这样容易导致文章割裂，也容易与 2.9、2.11 重复。

更合适的是在每种规划机制中使用不同类型的大模型作为案例。

| 技术小节   | LLM / MoE     | 多模态与生成模型        | 世界模型与具身智能     |
| ------ | ------------- | --------------- | ------------- |
| 任务决策建模 | 文本目标与工具行动     | 视觉目标与生成约束       | 环境状态与物理行动     |
| 任务分解   | 子任务与 Task DAG | Storyboard、生成流程 | 高层目标与低层动作     |
| 推理搜索   | 文本推理树         | 多候选图像与视频        | 未来行动轨迹搜索      |
| 验证反馈   | 单元测试、答案验证     | 视觉质量与语义验证       | 动作安全与状态验证     |
| 长程规划   | 长任务推理         | 跨镜头一致性与局部重生成    | Lookahead、MPC |
| 计算仿真   | Token、模型调用    | 去噪步数、生成帧数       | 预测时域、候选轨迹数    |

尤其需要区分：Diffusion 的迭代去噪过程不等同于 Agent 的任务规划过程。

一个 Diffusion 模型能够被 Agent 作为生成工具调用，也可以在特定设计下用于生成候选行动轨迹。但不能将普通的多步去噪直接描述为 Agentic Reasoning。

## 建议补充的 Reference 资料

你原来的 Reference 最大的问题是课程与工程博客重复出现，但几个重要的规划算法却缺少原始论文。

建议重新按照技术问题组织 reference.md。

### 任务分解与结构化规划

| 参考资料                                                                                                             | 年份        | 阅读重点          |
| ---------------------------------------------------------------------------------------------------------------- | --------- | ------------- |
| [ReAct](https://arxiv.org/abs/2210.03629?utm_source=chatgpt.com)                                                 | 2022      | 推理与行动交替       |
| [Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091?utm_source=chatgpt.com)                              | 2023      | 任务分解与规划       |
| [ReWOO](https://arxiv.org/abs/2305.18323?utm_source=chatgpt.com)                                                 | 2023      | 推理与环境观察解耦     |
| [LLMCompiler](https://arxiv.org/abs/2312.04511?utm_source=chatgpt.com)                                           | 2023–2024 | DAG、依赖关系与并行执行 |
| [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents?utm_source=chatgpt.com) | 2024      | 规划结构的工程权衡     |

其中 LLMCompiler 建议作为重点参考，而不是可选阅读。

### 推理搜索与决策

| 参考资料                                                                                               | 年份        | 阅读重点       |
| -------------------------------------------------------------------------------------------------- | --------- | ---------- |
| [Self-Consistency](https://arxiv.org/abs/2203.11171?utm_source=chatgpt.com)                        | 2022      | 多候选采样与一致性  |
| [Tree of Thoughts](https://arxiv.org/abs/2305.10601?utm_source=chatgpt.com)                        | 2023      | 推理状态搜索与剪枝  |
| [Graph of Thoughts](https://arxiv.org/abs/2308.09687?utm_source=chatgpt.com)                       | 2023      | 图结构推理      |
| [Language Agent Tree Search](https://arxiv.org/abs/2310.04406?utm_source=chatgpt.com)              | 2023–2024 | 搜索、推理与行动结合 |
| [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314?utm_source=chatgpt.com) | 2024      | 推理计算预算分配   |

### 验证、反馈与长程任务

| 参考资料                                                                                                                                                 | 年份   | 阅读重点        |
| ---------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | ----------- |
| [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168?utm_source=chatgpt.com)                                            | 2021 | 候选生成与验证选择   |
| [Self-Refine](https://arxiv.org/abs/2303.17651?utm_source=chatgpt.com)                                                                               | 2023 | 迭代反馈与修正     |
| [Reflexion](https://arxiv.org/abs/2303.11366?utm_source=chatgpt.com)                                                                                 | 2023 | 任务失败反馈      |
| [Effective Harnesses for Long-Running Agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents?utm_source=chatgpt.com) | 2025 | 长程任务恢复与进度管理 |
| [Harness Design for Long-Running Apps](https://www.anthropic.com/research/harness-design-long-running-apps?utm_source=chatgpt.com)                   | 2026 | 生成与评价反馈机制   |

### 动态计算与预测式规划

| 参考资料                                                                                                         | 年份        | 阅读重点           |
| ------------------------------------------------------------------------------------------------------------ | --------- | -------------- |
| [Learning When to Plan](https://arxiv.org/abs/2509.03581?utm_source=chatgpt.com)                             | 2025–2026 | 动态规划与自适应计算     |
| [Agent Planning Benchmark](https://arxiv.org/abs/2606.04874?utm_source=chatgpt.com)                          | 2026      | 长程规划、环境噪声与推理修正 |
| [Self-Evolving World Models for LLM Agent Planning](https://arxiv.org/abs/2606.30639?utm_source=chatgpt.com) | 2026      | 预测状态与规划        |
| [GATS](https://arxiv.org/abs/2607.08894?utm_source=chatgpt.com)                                              | 2026      | 世界模型与图搜索       |
| [What Must a World Model Distinguish for Planning?](https://arxiv.org/abs/2609.33030?utm_source=chatgpt.com) | 2026      | 预测精度与决策需求      |

最后几篇 2026 年的论文适合作为前沿研究入口，不建议直接将其中的实验结论推广到所有 Agent。

### 基础教学资料

保留 Stanford CS224N、UC Berkeley LLM Agents MOOC 作为基础课程资料即可。另外推荐补充经典 AI 教材 [Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu/?utm_source=chatgpt.com)，重点阅读 Search、Planning、Sequential Decision Making。

这样可以避免读者误认为 Agent 的规划、搜索、层次决策等技术全部起源于大模型。

## 最终建议冻结的 PLAN

以下版本可以作为后续撰写 reference.md 和 main.md 的依据。

**大纲范围**　任务决策建模：Goal、State、Action、Plan、Policy、Trajectory；任务分解与层次化规划：Task Decomposition、Subgoal、Hierarchical Planning、Plan-and-Execute、ReWOO、Task DAG、LLMCompiler；推理与行动搜索：ReAct、CoT、Self-Consistency、Best-of-N、Tree of Thoughts、Graph of Thoughts、MCTS、LATS；验证与动态决策：Reflection、Verifier、Local Repair、Replanning、Termination；长程规划与计算扩展：Lookahead、World Model Planning、Receding Horizon Planning、Adaptive Test-Time Compute、Dynamic Planning。

**核心技术问题**　在环境状态、任务约束与有限计算预算下，将复杂目标转化为可执行、可验证、可动态调整的行动序列。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为核心决策模型，构造统一的多模态任务及工具环境，对比直接决策、任务分解、推理搜索、验证反馈与自适应规划。跟踪 Prefill、Decode、模型调用次数、搜索节点、工具调用、关键路径、重试率、任务成功率与单位成功任务成本。

### 任务规划与决策建模

任务目标、环境状态、行动空间、计划、策略、轨迹与任务约束；任务效用与计算成本的统一数学建模。

### 任务分解与层次化规划

Sequential Planning、Plan-and-Execute、Hierarchical Planning、Subgoal、ReWOO、Task DAG、LLMCompiler；任务依赖关系、并行度与关键路径。

### 推理与行动搜索

ReAct、CoT、Self-Consistency、Best-of-N、ToT、GoT、MCTS、LATS；推理状态、候选行动、搜索宽度、搜索深度、剪枝与计算复杂度。

### 验证反馈与动态重规划

Rule-based、Execution-based 与 Model-based Verification；Process/Outcome Verification、Reflection、Local Repair、Global Replanning、Early Stopping；错误定位、任务恢复与终止机制。

### 长程规划与自适应计算

长程任务误差累积、Hierarchical Long-Horizon Planning、World Model Planning、Lookahead、Receding Horizon Planning；动态推理深度、搜索宽度、验证频率与计算预算分配。

### 任务规划性能建模与仿真

统一多模态任务图与参考模型，分析不同规划策略的任务成功率、搜索复杂度、任务并行度、计算负载、执行延迟及单位成功任务成本；通过模型结构图、搜索树、甘特图、热力图、计算扩展曲线与 Pareto 前沿进行可视化。

**章节边界**　不重复第三章的模型训练、RL 优化与长轨迹学习；不重复 4.1 Agent 基本计算范式、4.3 上下文工程、4.4 长期记忆、4.5 Multi Agent及 4.6 自我进化。世界模型只讨论其规划和决策用途，不重复模型架构与训练原理。

**技术演进方向**　将结构化规划、预测式规划、动态计算预算与长程任务验证融入对应技术小节，不单独设置技术趋势小节。

我认为 4.2 应该是第四章的算法核心之一。它真正的价值不是教会读者如何使用某个 Agent 框架，而是建立一种新的计算认知：

**传统大模型推理的基本计算单位是 Token，而 Agent 的最终优化对象是具有目标、依赖关系、环境反馈和计算预算的完整任务。**

由 Token-level Computation 走向 Task-level Computation，正是第四章与后续大模型推理系统、Agentic Infra 建立联系的重要基础。
