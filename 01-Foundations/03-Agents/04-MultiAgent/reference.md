<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.4 多 Agent 协作

**大纲范围**　多 Agent 架构与组织、任务分工与动态委派、协同推理与决策、Agent 通信与协议、动态协作与组织演进、Multi-Agent Scaling 与能力边界。

## 多 Agent 架构与组织

### 从单 Agent 到协同智能

### Agent 组织拓扑与执行模式

### 任务依赖图与协作计算图

## 任务分工与动态委派

### 角色专业化与异构 Agent

### 能力感知与任务路由

### 动态委派与控制权转移

## 协同推理与决策

### 并行推理与结果聚合

### 交叉反馈与层次化融合

### 协商、仲裁与一致性决策

## Agent 通信与协议

### 信息表示与共享状态

### MCP 与外部能力访问

### A2A 与跨 Agent 任务交互

### 潜空间通信与模型状态传递

## 动态协作与组织演进

### Agent 节点选择与连接优化

### 任务感知的协作拓扑生成

### 协作架构搜索与动态执行

## Multi-Agent Scaling

### 协作规模与计算预算

### 协作收益与错误传播

### 质量、延迟与计算成本

## 总结与思考

## **2.1 正文技术主线**

| 小节    | 核心技术问题         | 技术演进                |
| ----- | -------------- | ------------------- |
| 架构与组织 | 建立多 Agent 计算结构 | 单体 → 多节点 → 协作图      |
| 任务分工  | 建立任务与能力的映射     | 固定角色 → 动态路由 → 委派    |
| 协同推理  | 将局部智能融合为系统智能   | 独立聚合 → 交叉反馈 → 协同决策  |
| 通信协议  | 实现信息与能力的跨系统流动  | 文本 → 结构化协议 → 连续状态   |
| 动态组织  | 根据任务改变协作计算结构   | 静态图 → 稀疏图 → 自适应图    |
| 规模扩展  | 确定协作能力与计算边界    | 增加计算 → 优化协作 → 自适应预算 |

注意，表格中的箭头表示正文的知识递进关系，不代表业界各种技术存在严格的替代顺序。

## **2.2 全书关联与内容边界**

| 关联章节            | 已经解决的问题                   | 4.5 新增的技术问题         |
| --------------- | ------------------------- | ------------------- |
| 1.2 Scaling Law | Multi-Agent Scaling 的基本认知 | 协作规模、组织结构与实际收益      |
| 2.6 MoE         | 模型内部专家选择                  | 模型外部的任务级能力路由        |
| 3.8 Agentic RL  | 轨迹学习、策略优化、环境反馈            | 推理时多 Agent 协同       |
| Agent 循环与决策     | 单 Agent 的规划与行动            | 多 Agent 的任务分工和控制权转移 |
| Agent 知识与记忆     | 知识获取、上下文与记忆管理             | 跨 Agent 信息交换与共享状态   |
| Agent Harness   | 单 Agent 的运行环境与能力组织        | 多执行实体的协作组织          |
| 第 14 章 推理引擎     | 模型内部计算、KV Cache 管理        | 多 Agent 产生的模型推理负载   |
| 第 15 章 分布式计算    | 调度、资源池、通信与部署              | 逻辑协作图与系统计算需求        |

不再展开 MARL 的训练过程、RAG 的检索算法、Memory 的长期存储、单 Agent 的 ReAct 循环及具体推理引擎实现。

## **2.3 全文核心参考模型与案例**

继续采用 LLMSys-50B Dense、LLMSys-500B-A40 MoE 作为统一参考模型池，并区分真实产业案例和教学分析案例。

| 案例                        | 主要用途                              |
| ------------------------- | --------------------------------- |
| Anthropic Claude Research | 协作架构、并行研究、动态委派、成本收益               |
| OpenAI Codex / Agents SDK | 子 Agent、控制权转移、并行执行                |
| Claude Code Agent Teams   | 独立上下文、团队协作、任务共享                   |
| Microsoft Magentic-One    | 状态反馈、动态协调、任务终止                    |
| Google ADK / A2A          | 跨 Agent 通信与互操作                    |
| 字节跳动 DeerFlow             | 开源 Harness 与实际执行机制                |
| 多模态视频生成                   | VLM、Diffusion、Audio Model 的异构能力组合 |
| LLMSys 参考模型               | Token、FLOPs、KV Cache、延迟和通信量分析     |

不再强制所有小节使用同一个虚构的视频生成系统。真实产品案例用于讲解已经存在的工程机制，视频与具身智能案例用于扩展读者对异构模型协同的理解。

# **三、正文详细 PLAN**

## **开篇：从真实 Agent 产品理解协同智能**

建议以 Anthropic Claude Research 的公开工程实践切入。用户提出一个复杂研究任务后，主 Agent 不再独自完成全部搜索、分析与验证，而是动态分配给多个子 Agent 并行处理，再根据结果继续补充研究或生成最终报告。

[How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)

(a) Anthropic Claude Research

[Leon Lin (@LexnLin) on X](https://images.openai.com/static-rsc-4/gCb3b_YfOqlnis6s2F3drLO8dsYmw3S60MnoZ5ZxTDClTQdVS8csma_8xJIyhjeovTpAOlzhJ0tRbx04VNq9RCOiMFjApgb70H1fa7qAaWbuhOaZ9GbcjtKZ-BOhvv5Hj1AHzuSMwOOnqYmutxUFURXZHIqPeaqK_q5dPjkxqa0?purpose=inline)

(b) OpenAI Codex

[Claude Code の agent team を使ってみた｜Ryo｜AI 開発 × Vibe Coding](https://images.openai.com/static-rsc-4/XT9A1B7Wmo4F2TibJI6TmwscgmgV0muCuhEb_4U5dwoNJWiDQo06byk_8WX_C9RBwIbtGZkbgA2PvAKH1ZFAC7YTJB_rFND1ALlOiUNr5wVAFW_wCy9iMWtESrbhagAmsxAnicOkj_NRtVrbhV7dLRlKMRamCMx2MpjztvT2nPs?purpose=inline)

(c) Claude Code Agent Teams

[DeerFlow 2.0 Review: ByteDance's Open SuperAgent | Awesome Agents](https://images.openai.com/static-rsc-4/KQDLQA6O3gtAeAADLsLPS3PRMIAD__B1jl-cJecO9Ds8vG9K0yvAN9YY9lGDyFLWXVx0rw2HpJRRDCYRHH6swM_Hsc4EU3Qk51Q0lGDkKyy18a-FFKq-CFWZFrvLAp-BqV5w4JAUSuknBC971j4O2OyASgPq35UE96PvryAoq3o?purpose=inline)

(d) 字节跳动 DeerFlow

Fig 4.5-01：业界 Multi-Agent 产品与工程实践，四张同类图片合并为一张组图。

**正式图片来源：**

| 分图  | 官方来源                                                                                                                    |
| --- | ----------------------------------------------------------------------------------------------------------------------- |
| (a) | [Anthropic Multi-Agent Research](https://www.anthropic.com/research/multi-agent-research-system) |
| (b) | [OpenAI Codex](https://openai.com/codex/)                                                        |
| (c) | [Claude Code Agent Teams](https://code.claude.com/docs/en/agent-teams)                           |
| (d) | [DeerFlow GitHub](https://github.com/bytedance/deer-flow)                                        |

开篇不介绍每个产品的全部功能，只引出三个核心问题：多个 Agent 的能力来自哪里、Agent 之间怎样协作、协作又需要付出什么计算成本。

这四张产品图只出现一次，后文引用对应机制时不再重复放产品截图。

## **4.5.1 多 Agent 架构与组织**

### **从单 Agent 到协同智能**

首先解释单 Agent 的能力边界，包括上下文容量、工具复杂度、任务执行时间和专业能力差异。进一步介绍多 Agent 的四种主要能力来源：任务可分解性、能力互补、并行探索、信息多样性。

这里保留 V1 的单 Agent 与多 Agent 对比图。

Fig 4.5-02：单 Agent 与多 Agent 的计算结构。保留 V1 的原理图。

需要明确 Multi-Agent 与多采样、模型集成、普通模型流水线之间的区别。

多个 Agent 可以使用相同的大模型权重，但是具备不同的局部上下文、任务状态、角色描述、工具和权限。因此，增加 Agent 数量不必然意味着增加模型权重副本数量。

### **Agent 组织拓扑与执行模式**

组织结构与执行模式是两个独立的维度。

组织结构决定 Agent 之间允许建立哪些协作关系；执行模式决定这些关系如何被实际激活。

这里直接保留 V3 的基础拓扑图，并加入 V1 的 Independent 与 Hybrid 两种模式。

Independent

Centralized

Decentralized

Hierarchical

Hybrid

Dynamic

Fig 4.5-03：多 Agent 的典型组织拓扑与动态组织。复用 V1/V3；Dynamic 是组织调整机制，而非一种固定拓扑。

在此基础上引入 Google 官方的执行模式图，而不再自行绘制另一套相似架构。

(a) Sequential

(b) Parallel

(c) Coordinator

(d) Hierarchical Decomposition

Fig 4.5-04：Google 官方 Agent 执行设计模式组图。

原图统一来源：Google Cloud — Choose a design pattern for your agentic AI system。

该官方指南同时提供 Parallel、Loop、Coordinator、Hierarchical 和 Swarm 等架构图及适用条件，适合作为这一部分的主要工程技术依据。

[image](https://www.google.com/s2/favicons?domain=https://docs.cloud.google.com\&sz=32)

Google Cloud Documentation



Fig 4.5-03 解释组织关系，Fig 4.5-04 解释实际执行方式，两张图各自解决不同问题，不属于重复绘图。

### **任务依赖图与协作计算图**

这是本小节从概念走向数学和实现的核心。

定义任务依赖图：

\\[ G_T=(V_T,E_T) \\]

定义 Agent 协作图：

\\[ G_A=(V_A,E_A) \\]

再定义任务分配关系：

\\[ \phi:V_T\rightarrow 2^{V_A} \\]

一个任务可以被分配给一个或多个 Agent，一个 Agent 也可以处理多个不同任务。

Fig 4.5-05：任务依赖图与 Agent 协作图。完整保留 V1 的核心技术图。

进一步介绍 DAG Executor、Ready Queue、Running Task、Event-driven Execution、同步屏障和异步任务完成事件。

建议正文包含一段最小执行器伪代码：

```
while not graph.finished():    for task in graph.ready_tasks():        agent = select_agent(task)        # 防止同一任务被重复提交        graph.mark_running(task)        dispatch_async(agent, task)    event = await next_completion_event()    graph.update(event)    if event.requires_replanning:        graph.modify(event)
```

实际程序还需加入并发限制、失败处理、预算检查与循环终止。

### **技术依据及参考资料**

- [Anthropic — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)：组织模式与自主执行。
- [Anthropic — Multi-Agent Research System](https://www.anthropic.com/research/multi-agent-research-system)：真实的 Orchestrator–Worker 系统。
- Google — Agentic AI Design Patterns：组织与执行模式原图。
- [AutoGen](https://arxiv.org/abs/2308.08155)：消息驱动与可编程 Agent。
- [MetaGPT](https://arxiv.org/abs/2308.00352)：SOP 与结构化协作。

### **仿真要求**

在相同任务 DAG 下，对比串行、固定并行、异步并行及中心协调执行。输出真实的任务甘特图、关键路径、Agent 空闲时间与总执行时间。

复用此前建立的工作量与关键路径理论模型：

\\[ T_N\geq\max(W/N,L) \\]

其适用前提为同等执行能力的 \\(N\\) 个并行资源，忽略额外协调开销。

## **4.5.2 任务分工与动态委派**

### **角色专业化与异构 Agent**

从多 Agent 的组织结构进一步引出角色专业化。

首先解释为什么不同 Agent 可以具备不同能力，以及这些能力并不完全来自模型参数本身。

| 专业化维度   | 实现方式       | 实际例子                      |
| ------- | ---------- | ------------------------- |
| Prompt  | 不同角色与任务指令  | Planner、Critic            |
| Context | 独立上下文及专业知识 | Research Agent、Code Agent |
| Tool    | 不同工具与访问权限  | Search Agent、Executor     |
| Model   | 不同模型能力与架构  | Dense、MoE、VLM             |
| Runtime | 不同执行环境     | Sandbox、Browser、Robot     |

完整保留 V1 中同构与异构 Agent 的对比结构。

Fig 4.5-06：同构 Agent 与异构模型能力协作。复用 V1，保留 Dense、MoE、多模态及生成模型。

需要强调，Diffusion、VLM、World Model 本身不一定具备 Agent 的完整决策能力。如果仅承担模型计算，则应作为 Agent 的模型工具；只有具备任务状态、行动接口和决策逻辑的执行实体，才将其视为独立 Agent。

### **能力感知与任务路由**

这一部分保留 V3 的能力感知路由图和数学模型。

任务分工不是简单地给 Agent 设置不同的角色名称，而是根据任务需求、模型能力、可用工具及运行状态，选择适合的执行实体。

Fig 4.5-07：任务级能力感知路由。完整保留 V3 的核心技术图。

定义任务 \\(i\\) 与 Agent \\(j\\) 之间的匹配得分：

\\[ s\_{ij}=q\_{ij}-\lambda_c c\_{ij} -\lambda_t t\_{ij}-\lambda_r r\_{ij} \\]

其中 \\(q\_{ij}\\) 表示预期任务完成质量，其他项分别表示计算成本、执行延迟与失败风险。各项归一化后进行计算。

进一步讲解四种实现路径。

| 路由方式             | 实现逻辑             |
| ---------------- | ---------------- |
| Rule-based       | 根据角色及能力标签进行匹配    |
| Score-based      | 根据能力、成本与状态计算匹配得分 |
| Semantic Routing | 对任务和能力描述进行向量匹配   |
| Model-based      | 由协调模型根据上下文决定执行者  |

伪代码需要体现先检查硬约束，再进行能力评分和选择的过程：

```
def select_agent(task, agent_pool, budget):    candidates = [        agent for agent in agent_pool        if agent.supports(task.required_capabilities)        and agent.is_available()        and agent.estimated_cost(task) <= budget    ]    if not candidates:        return None    return max(        candidates,        key=lambda agent: score(task, agent)    )
```

这只是局部贪心选择的教学实现，并不保证具有全局最优的任务分配结果。

### **动态委派与控制权转移**

在完成任务选择后，需要进一步明确 Agent 之间的执行控制权。

OpenAI 官方 Agents SDK 提供了两种具有代表性的技术模式：Agents-as-Tools 和 Handoff。前者由主 Agent 负责最终结果，后者将当前分支的执行控制权转移给专业 Agent。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



Fig 4.5-08：两类任务委派与控制权转移机制。复用前序版本。

在此基础上，引入 Claude Code Agent Teams、OpenAI Codex 和 DeerFlow 的实际任务创建与执行方式，讲解 Spawn、Delegate、Wait、Resume、Cancel、Retire 等操作的语义。

这里应引用其实际 API 或源码，而不是再次展示开篇的产品界面。

### **产业案例组图**

[Claude CodeのAgent Teamsを徹底解説 — Subagentsとの違いから使い所まで](https://images.openai.com/static-rsc-4/twD-HMtHBT6cEr8_qF3-F84FufuHOW_qWbXu1ryfQUchu1A046CWeHVfeYQLnFpntdWro6gkPkVo6oV7SIsR8ulqfgIFIbJXEPaFhF3An90mpNCdhZyqw3ar_FVYn0WdnBmwjg56kBBiBU9q8T3XAqtuaarS6FTzE3on62TMuY0?purpose=inline)

(a) Claude Code：团队任务与状态组织

[五萬顆星背後的 Agent 設計：ByteDance DeerFlow 2.0 的架構拆解 · BridgeCraft](https://images.openai.com/static-rsc-4/AILSzm5JTXwESZ73_7VSVTNhmyeC-RZ0W6dAID6REDAV-HD8cwOqYvItYP-6vl7uMtl6reOYBQ_QKt9Oy6Oym_2otSytrw6JFjirNCdr1Xz1V7dzr0vJwLGiQWEsmaXd8x4FML4JzptH2AQTJ9pzKrb7ZcN4jhJNDr_k0zDQUY0?purpose=inline)

(b) DeerFlow：子 Agent 与执行环境

Fig 4.5-09：实际 Multi-Agent 系统的角色分工与子 Agent 执行结构。

图片来源：[Claude Code Agent Teams](https://code.claude.com/docs/en/agent-teams)、[DeerFlow Architecture](https://github.com/bytedance/deer-flow/blob/main/docs/ARCHITECTURE.md)。

### **技术依据及参考资料**

- OpenAI — Agent orchestration：Agents-as-Tools、Handoff 与代码编排。
- OpenAI — Agents SDK：Agent 定义与运行时接口。
- [Anthropic — Multi-Agent Research System](https://www.anthropic.com/research/multi-agent-research-system)：动态委派与子任务描述。
- [DeerFlow](https://github.com/bytedance/deer-flow)：源码级任务分工及 Subagent 执行。
- [MetaGPT](https://arxiv.org/abs/2308.00352)：角色专业化与结构化交付。

### **仿真要求**

固定任务集合、Agent 模型池和计算预算，比较固定角色分工、规则路由、能力评分路由。

输出任务—Agent 匹配矩阵、实际任务分配结果及模型负载热力图。能力评分可以来自明确假设，但如果要报告任务完成率，则需要实际模型运行或具有清晰概率模型的模拟实验。

## **4.5.3 协同推理与决策**

这是 V2 和 V3 中质量比较高的部分，应该完整保留四类基础协同机制、Multi-Agent Debate、MoA、DyLAN，以及协商、仲裁与终止的技术内容。

### **并行推理与结果聚合**

从最简单的多个 Agent 独立生成结果开始，解释信息多样性、推理路径多样性以及能力互补带来的潜在收益。

设多个 Agent 分别生成候选结果：

\\[ y_i=f_i(x,s_i),\quad i=1,\ldots,N \\]

最终结果由聚合函数产生：

\\[ y^\*=\operatorname{Aggregate}(y_1,\ldots,y_N) \\]

聚合函数可以是 Majority Voting、Weighted Voting、Verifier Selection 或模型驱动的语义融合。

这里应该解释一个重要问题：多个 Agent 的结果如果高度相关，增加 Agent 数量未必能够获得更高质量。

### **交叉反馈与层次化融合**

完整复用 V3 的四种基础协同机制图。这张图比单独介绍四篇论文更容易帮助读者建立统一认知。

**(a) 并行聚合**

独立生成、投票或结果融合

**(b) 迭代反馈**

多轮交叉验证与推理修正

**(c) 层次融合**

逐层整合不同 Agent 的信息

**(d) 协商与仲裁**

冲突处理、验证与一致性提交

Fig 4.5-10：四种基础协同推理机制。完整复用 V3 的优秀组图。

建立统一的 Agent 状态更新方程：

\\[ s_i^{(r+1)} =F_i\left( s_i^{(r)}, \operatorname{Agg} \\{m\_{ji}^{(r)}\\} \right) \\]

通过改变消息来源、聚合函数、状态更新方式和终止条件，构建不同的协同推理机制。

例如，Multi-Agent Debate 可以表示为：

\\[ y_i^{(r+1)} =f_i\left(x,y_i^{(r)}, \\{y_j^{(r)}:j\in\mathcal N_i\\}\right) \\]

每个 Agent 根据其他 Agent 的上一轮结果修正自身判断。

为了进一步解释具体实现，建议将 V2 中的三张算法图与对应论文原图进行组合。

[\[논문 리뷰\] 50. Improving Factuality and Reasoning in Language Models through Multiagent Debate :: Memorize](https://images.openai.com/static-rsc-4/zLPaF_d79W8iRJuzYpxGvpgLJ2VL65yAowK9g6-AlEDtshpWUWwxsNGF2gg4kgHrMmqK9Q8XlBkvKP_UMUvQMeRRa2ZrfZiqfkdAhBl_XZyOPkj3U9DosazrYZD2tcE1EwXq8BVUp-_HYf0ogOczxbjKrxPfNrDP-eUUFCs8K2U?purpose=inline)

(a) Multi-Agent Debate：多轮交叉反馈

[mixture-of-agents enhances large language model capabilities](https://images.openai.com/static-rsc-4/C0NIOaxl6eN0hcMOQbhLeJmm5a8KuyC_88p-On9Ur4r1Zc_f-lsAB2VNyU4knvwb2MBwBKsGbgyNPm8QB2Y6wMAKMcO64AV5--fr3KRZb9FCuEJFmgS5mhwbcW-Oa3ufffUgNcytUdAulQj4OjoMjp5fxTlboQRAoOXQjzWemZ4?purpose=inline)

(b) MoA：层次化结果融合

[추론, 계획 및 도구 사용을 위한 AI 에이전트 구조에 대한 서베이 논문 - 읽을거리&정보공유 - PyTorchKR](https://images.openai.com/static-rsc-4/5l1ZbZr0haLhwoCO72gQiBjBAQY6BgQA8xnvsXCqfUVjHHqVUdWxwc9fk0tZmOY5c8cGHFzYpRLM9CO1ODANZvEpems3t3m2eK6gtG5kIExiiwKhMJXKoLD1tHn5JmD-KZz_C1pwZId-sqLmgYywmSEEdY1qcgw3ZXXGGOAqQyw?purpose=inline)

[discuss.pytorch.kr](https://discuss.pytorch.kr/t/ai/4327)

(c) DyLAN：动态参与与提前终止

Fig 4.5-11：三种代表性协同推理算法的论文原图组图。

| 分图  | 原始技术来源                                                                               |
| --- | ------------------------------------------------------------------------------------ |
| (a) | [Multiagent Debate](https://arxiv.org/abs/2305.14325)         |
| (b) | [Mixture-of-Agents](https://arxiv.org/abs/2406.04692)         |
| (c) | [Dynamic LLM-Agent Network](https://arxiv.org/abs/2310.02170) |

Fig 4.5-10 建立统一技术认知，Fig 4.5-11 说明这些机制在实际研究中如何实现。

不要将两张图理解为重复：前者是教材的知识抽象，后者是算法的真实结构。

### **协商、仲裁与一致性决策**

多个 Agent 之间的协作并不只是生成更多答案，还需要解决行动冲突、状态不一致以及无法有效终止等问题。

建议完整保留 V1 中的视频生成协商案例。例如分镜 Agent、构图 Agent 和色彩 Agent 对同一场景提出不同修改方案，由协调 Agent 结合硬约束、质量评价和已有任务状态决定最终提交的版本。

Fig 4.5-12：多模态 Agent 的协商、仲裁与提交机制。复用 V1 原图并增加步骤编号。

实际系统中的协作终止需要考虑任务完成状态、验证结果、最大交互轮数、Token 预算及连续多轮无有效进展。

这里引入 Microsoft Magentic-One 的实际系统设计。

[マゼンティック エージェント オーケストレーション | Microsoft Learn](https://images.openai.com/static-rsc-4/3XHrYfE-0Wz762O7QSTKSeS5Ot5aKdcF8xL3s2ffUXwXsEOpHXn3OTD-al-sf95nQMihHCVBSPxi4KJndosNEYVTNIxAzYTmIi-BOFmphXmNqVKvbGgHA4pSTD2JqZByBOBxzCuhE-gYo3P8Cspb7bD0BVQM2rGo049iewh5qnk?purpose=inline)

[learn.microsoft.com](https://learn.microsoft.com/ja-jp/semantic-kernel/frameworks/agent/agent-orchestration/magentic)

Fig 4.5-13：Microsoft Magentic-One 的任务状态管理与双层协调循环。

**原始图片链接：** [Magentic-One 技术报告，第 5 页 Figure 2](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf#page=5)

这张原图值得完整保留，不需要重新绘制。它提供了非常具体的 Task Ledger 和 Progress Ledger 实现，包括计划、任务完成判断、停滞检测、执行者选择以及下一步指令。

[image](https://www.google.com/s2/favicons?domain=https://www.microsoft.com\&sz=32)

微软



由此可以自然引出实际协作控制算法：

```
while not task.completed():    progress = evaluate_progress(task.state)    if progress.goal_achieved:        break    if budget.exhausted():        break    if progress.stalled:        task.replan()    agent = select_next_agent(task.state)    result = agent.execute(task.next_instruction)    task.update_state(result)
```

这段代码用于解释协调机制，不是 Magentic-One 原始源码。

### **技术依据及参考资料**

| 参考资料                                                                                                                                                                       | 支撑的技术原理                 |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| [Self-Consistency](https://arxiv.org/abs/2203.11171)                                                                                                | 独立生成与结果聚合基线             |
| [Multiagent Debate](https://arxiv.org/abs/2305.14325)                                                                                               | 多轮交叉反馈                  |
| [Should We Be Going MAD?](https://proceedings.mlr.press/v235/smit24a.html)                                                                          | Debate 的收益与局限           |
| [Mixture-of-Agents](https://arxiv.org/abs/2406.04692)                                                                                               | 层次化信息融合                 |
| [DyLAN](https://arxiv.org/abs/2310.02170)                                                                                                           | 动态参与和提前终止               |
| [Microsoft Magentic-One](https://www.microsoft.com/en-us/research/articles/magentic-one-a-generalist-multi-agent-system-for-solving-complex-tasks/) | 实际协调与状态管理               |
| Google Agentic Design Patterns                                                                                                                                             | Generator–Critic、迭代修正机制 |

### **仿真要求**

固定模型、任务集合和总计算预算，对比 Single Agent、Self-Consistency、Debate、Proposer–Critic、分层 Aggregation。

重点输出：

| 图形       | 横轴          | 纵轴          |
| -------- | ----------- | ----------- |
| 协同推理收益曲线 | 协作轮数        | 实测任务成功率     |
| 相关性分析    | Agent 错误相关性 | 聚合正确率       |
| 协作成本曲线   | Agent 数量    | 输入、输出 Token |
| 终止机制分析   | 最大协作轮次      | 完成率与平均执行成本  |

错误相关性可以使用可控概率模型进行 Monte Carlo 仿真，但实际模型准确率必须来自真实执行结果。

## **4.5.4 Agent 通信与协议**

这是本次 PLAN 的重点内容，完整保留 V2 的 MCP、A2A、LatentMAS、KVCOMM，以及 V3 的统一通信体系。

### **信息表示与共享状态**

先解释 Agent 之间到底需要交换什么信息，再介绍这些信息通过什么协议进行交换。

Fig 4.5-14：Agent 通信的五个技术维度。完整保留 V3 的统一认知图；不是正式标准协议栈。

不同信息对象具有不同的生命周期与处理方式。

| 信息对象         | 主要内容                          |
| ------------ | ----------------------------- |
| Message      | 请求、意见、反馈、推理结果                 |
| Task         | 任务目标、依赖、状态、计算预算               |
| Artifact     | 文档、代码、图片、视频、音频                |
| Shared State | 当前进度、版本、全局约束                  |
| Latent State | Hidden State、KV Cache 等连续模型状态 |

接下来进一步介绍对话通信与共享工作空间通信。

Fig 4.5-15：对话通信与共享工作空间通信。复用 V1。

这张图可以结合 Anthropic Research 的真实工程经验进行解释。Anthropic 发现，让子 Agent 将大型报告、代码与图表直接保存到外部工作空间，再将轻量引用交给主 Agent，可以减少逐级转述造成的信息损失和上下文开销。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

anthropic.com



因此，在这里需要引出两个重要概念：**信息传递不等于信息复制，Agent 共享状态也不等于共享全部上下文。**

### **MCP 与外部能力访问**

MCP 的核心不是提供更多工具，而是建立模型应用与外部能力之间的标准接口。

[M06 工具系统、MCP 与 Skills – 李文周的个人站点](https://images.openai.com/static-rsc-4/rD2DZBC3HjBmXFS6Y5bIP2GaWi2yAiZ-4auvPIlKl7eUOx4C40YQ6mUQU3tcWAadGKi1uFC6GGDTD23oK3TkcOcWe-uQS1odc3z03wDv0wNva0LwW7Fpw1igsoHwTltp2e4afdmlT6jEC6YXJyAvfu-m0O63pxZity9PQeAh3pU?purpose=inline)

[liwenzhou.com](https://liwenzhou.com/courses/ai-agent/06-tools-mcp-skills/)

Fig 4.5-16：MCP 官方 Host–Client–Server 架构。

原始图源：MCP 2026-07-28 Architecture 官方源码。

正文按一次工具调用的实际执行路径展开：

① Host 根据任务选择可用能力；② Client 构造 MCP 请求；③ Server 验证请求并执行工具；④ 返回结构化结果；⑤ Host 将必要结果加入模型上下文。

重点讲解 Tools、Resources、Prompts、能力描述、JSON Schema、JSON-RPC、传输机制、身份认证和授权边界。

继续保留 V2 的视频分析工具示例：

```
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "analyze_video",
    "arguments": {
      "video_uri": "workspace://clip_01.mp4",
      "task": "identify_keyframes"
    }
  }
}
```

该示例为教学用核心请求载荷，不包含完整 HTTP Header、版本和能力信息。

正式正文应统一使用选定版本的规范与 SDK。MCP 2026-07-28 版的无状态核心设计与此前版本的有状态会话设计存在区别，不应该混用。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **A2A 与跨 Agent 任务交互**

A2A 主要解决独立 Agent 系统之间的互操作问题。

Agent 之间不必了解对方使用的模型参数、Prompt、内部工具和推理方式，只需要通过公开能力描述、任务接口和结果结构完成协作。

[🦸🏻#17: What is A2A and why is it – still! – underappreciated?](https://images.openai.com/static-rsc-4/sb9H0h9R3OIGC7kQbos_85Asa5LIOTPhGd2qPsrv1SKhzTd7532M89lN8kBXAzLBheETa3YN0VKP0yr8QvwcahDKHpmelkN9iURjBqpFRVHvpktdEmzCU70alnZXnD8W_lT81jf3IGA1wFK10v9jP8pjqdwJsBwrVL9XAYum-EY?purpose=inline)

(a) A2A 的交互对象

[How to Set Up OpenClaw and Design an A2A Plugin Bridge](https://images.openai.com/static-rsc-4/crMA1ca4IFu5c-oWMVkDNIfSHzKcmFbsT9ZHMB-K7gdmu-VAfn1kB6gPbFiP_ASV2DAPXB2UEgJw3bCXn4PKyrUnDgtE2uty5jsIHpDFVNqfZl9BfDzhfDjSIjk33R3opEgg4-C8QKvAR28rO0JNOVAKiEOqnlnkC-Tz0L04mq0?purpose=inline)

(b) A2A 的任务生命周期

Fig 4.5-17：A2A 官方协议对象与任务生命周期组图。

**原始资料：**

[A2A — Key Concepts](https://a2a-protocol.org/latest/topics/key-concepts/)

[A2A — Life of a Task](https://a2a-protocol.org/latest/topics/life-of-a-task/)

[A2A — Specification](https://a2a-protocol.org/latest/specification/)

完整保留 V2 的 A2A 交互时序图。

Fig 4.5-18：A2A 长任务交互时序。复用 V2，保留步骤编号。

这里需要结合实际消息结构讲解 Agent Card、Message、Part、Task、Artifact、Context ID、Task ID 等对象。

另外需要讲清楚：

- 任务发现、委派、查询、流式状态反馈和结果交付。
- 任务取消、失败重试、断线恢复及应用层幂等。
- 跨 Agent 身份与权限管理。
- Artifact 的访问控制及版本管理。

例如，同一任务经过多个 Agent 修改后，产物版本的一致性不应简单假设由 A2A 协议自动保证。客户端应用仍需要管理实际接受的产物版本。

[image](https://www.google.com/s2/favicons?domain=https://a2a-protocol.org\&sz=32)

A2A Protocol



### **MCP 与 A2A 的联合实现**

原来的 V2、V3 都有不错的联合架构图。这次保留两张图，并组合为一个完整的技术解释。

(a) MCP 与 A2A 的互补通信关系，复用 V3

(b) 多模态视频生成的 MCP + A2A 协作，复用 V2

Fig 4.5-19：从协议通信原理到异构多模态系统的完整实现。

结合 Google 官方云端架构，再展示真正的跨系统部署方式。

[Build a Multi-Agent Creative Studio with Google’s Agent Stack](https://codelabs.developers.google.com/ai-creative-studio-adk-a2a)

[codelabs.developers.google.com](https://codelabs.developers.google.com/ai-creative-studio-adk-a2a)

Fig 4.5-20：Google Cloud Multi-Agent AI System 参考架构。

图源：[Google Cloud — Multi-agent AI system](https://docs.cloud.google.com/architecture/multiagent-ai-system)。

ANP、ACP、AGNTCY 等其他协议和基础设施保留简短比较，但不另行展开多个协议教程。

### **潜空间通信与模型状态传递**

这一部分是 V2 中非常有特色的技术内容，必须保留。

传统 Agent 通信需要经过离散语言：

\\[ h_A\rightarrow y_A \rightarrow \operatorname{Embed}(y_A) \rightarrow h_B \\]

潜空间通信则尝试直接使用模型的连续表示：

\\[ h_A\rightarrow\mathcal P(h_A)\rightarrow h_B \\]

其中 \\(\mathcal P\\) 表示必要的特征映射或对齐过程。

Fig 4.5-21：离散文本通信与潜空间通信的模型计算路径。完整保留 V2 的模型结构图。

在这张统一原理图后，再引入两张论文原图进行对比。

[(논문 요약) Latent Collaboration in Multi-Agent Systems | Jaemin’s Arxiv](https://images.openai.com/static-rsc-4/YFt3GzgwCPaY4BEs7Js8QRGK7WU82ZUXmEMrAG7loRbGuAdnd4HADwYUF16kOxYNXYliRM2G7xZ_7u0fx6ML-3CfLLaU_bmK4JP8Y5vqT-I64Nst-20AdRvBZvbkPjQf-iYGfY_LK8onE1myxYg5zuSg2bge4-JP4hC0Iooanjk?purpose=inline)

(a) LatentMAS：连续潜空间协作

[KVCOMM：让多 Agent 系统的 KV Cache 真正“通起来”，TTFT 直接砍掉 7.8 倍 | HE Xin](https://images.openai.com/static-rsc-4/gow3h3QZuVyuy8sfvPl1g2Sxvnz5rAUYr4b4v1smE0byoj8A6_ZuxuALf2S1HKeR8xdr-kOMOe9C8wqTiSoBp_hWIhRb3SL1DntWlRACosPfmU7LO4xJho8KIJf2CCetGipcuLXiCPqbAViSvV43YuMfknb-RyinZccI3RwZoiI?purpose=inline)

(b) KVCOMM：跨上下文缓存复用

Fig 4.5-22：两种基于模型内部状态的协作技术。

原图及代码来源：

| 技术        | 原始论文                                                                        | 开源代码                                                                                 |
| --------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| LatentMAS | [arXiv:2511.20639](https://arxiv.org/abs/2511.20639) | [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS) |
| KVCOMM    | NeurIPS 2025                                                                | [FastMAS/KVCOMM](https://github.com/FastMAS/KVCOMM)           |

这里需要明确区分两个技术方向。

LatentMAS 通过连续隐状态生成和共享潜空间工作记忆改变 Agent 的协作信息表示。KVCOMM 则主要利用缓存偏移估计和调整，减少不同 Agent 对重叠上下文的重复 Prefill 计算。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



进一步保留 V2 的计算分析：

\\[ B\_{\mathrm{KV}} =2LSH\_{\mathrm{KV}}d_hb \\]

标准 GQA 的完整 KV Cache 传输量与模型层数、序列长度、KV Head 数量、Head Dimension 及缓存精度成正比。

Latent Communication 可能减少重复 Prefill 与文本 Decode，但并不意味着一定减少网络传输数据量。不同模型的内部状态也不能默认直接互换。

### **仿真：潜空间通信的数据量**

### **复用 V2：KV Cache 通信量分析**

传递序列长度

512 Tokens

模型层数

64

KV Heads

148

缓存精度

INT8BF16

完整 KV Cache

# **128.0 MiB**

Token ID（INT32）

# **2.0 KiB**

完整 KV

25% 层

12.5% 层

Fig 4.5-23：标准 GQA 状态通信量理论模型。Head Dimension 固定为 128，不代表不同表示具有相同的语义能力。

正式仿真需要进一步读取 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 的实际模型配置，分别处理 GQA、MLA 与混合 Attention 的状态结构，不使用同一个公式强行计算所有架构。

### **本小节技术资料汇总**

| 类型   | 参考来源                                                                                                                   |
| ---- | ---------------------------------------------------------------------------------------------------------------------- |
| 官方规范 | [MCP Specification](https://modelcontextprotocol.io/specification/)                             |
| 官方教程 | [Build an MCP Server](https://modelcontextprotocol.io/docs/develop/build-server)                |
| 官方规范 | [A2A Specification](https://a2a-protocol.org/latest/specification/)                             |
| 官方教程 | [A2A Key Concepts](https://a2a-protocol.org/latest/topics/key-concepts/)                        |
| 工程架构 | [Google Multi-Agent AI System](https://docs.cloud.google.com/architecture/multiagent-ai-system) |
| 工程实现 | [Google ADK](https://google.github.io/adk-docs/)                                                |
| 工程实践 | [Anthropic Research](https://www.anthropic.com/research/multi-agent-research-system)            |
| 前沿研究 | [LatentMAS](https://arxiv.org/abs/2511.20639)                                                   |
| 前沿研究 | [KVCOMM](https://arxiv.org/abs/2510.12872)                                                      |

## **4.5.5 动态协作与组织演进**

这是 V2 最具有算法深度的部分。应该完整保留节点选择、连接剪枝、拓扑生成、Agentic Supernet 和动态组织，但不按论文设置目录。

### **Agent 节点选择与连接优化**

首先从固定组织的局限出发：不同任务需要的 Agent 数量、专业能力、推理轮次与通信路径并不相同。

定义第 \\(r\\) 轮的协作图：

\\[ G_A^{(r)}=(V^{(r)},E^{(r)}) \\]

根据任务及执行反馈动态更新：

\\[ G_A^{(r+1)} =\mathcal U(G_A^{(r)},x,s^{(r)}) \\]

继续保留 V3 的四种动态组织机制图。

**(a) 节点选择**

减少低价值 Agent 参与

**(b) 连接剪枝**

减少冗余消息传递

**(c) 拓扑生成**

按任务生成协作关系

**(d) 动态扩展**

根据反馈增加执行节点

Fig 4.5-24：动态 Agent 组织的四种基础机制，完整保留 V3。

对通信连接进行参数化：

\\[ A\_{ij}\sim\operatorname{Bernoulli}(p\_{ij}) \\]

然后在任务质量与计算代价约束下优化连接选择：

\\[ \max\_\theta \mathbb E\_{G\sim p\_\theta} [Q(G)-\lambda C(G)] \\]

这不是重新讲第三章的强化学习优化过程，而是重点解释邻接矩阵、节点掩码、连接概率与协作计算图之间的关系。

### **任务感知的协作拓扑生成**

从固定图优化进一步发展到针对不同任务生成不同的协作组织：

\\[ G_A=g\_\theta(x,\mathcal A) \\]

其中 \\(x\\) 是当前任务，\\(\mathcal A\\) 是 Agent 池。

这里引入 GPTSwarm、AgentPrune 和 G-Designer 的研究，但重点仍然是计算图生成机制。

### **协作架构搜索与动态执行**

当系统不仅可以改变 Agent 之间的连接，而且能够改变调用的模型、工具、协作算子及执行路径时，就可以进一步形成任务相关的协作架构。

这一部分完整保留 V2 的 Agentic Supernet 原理图。

Fig 4.5-25：Agentic Supernet 与执行子图采样。保留 V2 的教学结构图。

这个图可以自然连接第二章 MoE：MoE 选择模型内部专家，而 Agentic Architecture Search 选择系统级计算节点、协作算子及执行路径。

### **代表性论文原图组图**

不再为 GPTSwarm、AgentPrune、G-Designer、MaAS 各自设置一张独立的大图，而是将四个研究放在同一个技术演进组图中。

[DeAI IV: The Agentic Economy - Delphi Digital](https://images.openai.com/static-rsc-4/vTBiPpAAnaBClwmfOEBWZ8tddshtuau7GSvx8XAYqNZiv_EPRRp5Gpwu_ImNfeZDPIsBJahR5cd1xeXGwx5G2MgAEl-NLLGlCxqrhc9Da_SnUQxP8NVzbHHi14nr28K0nrSj2mnl2CU6PRsbkXg8WUwjvJcfNCHqc4kXUjdwBIA?purpose=inline)

(a) GPTSwarm：计算图优化

[Token刺客来袭！AgentPrune一键屏蔽废话智能体，成本暴降60%性能翻盘-CSDN博客](https://images.openai.com/static-rsc-4/NgyOybjJk98ERfFB_admoyMB-kxIWQVWgXrYYMoeMAD-gP2zp2652ggkwjcXPZqK0I1YXfsCWFSBmdpVJN1PIeoMYlxSGJUKlK1krc4kaasCNNB3jQLeJGXxn8XEgt9EMCyb1OdWbcn8eRZ5fjXUrt6Xdv-QRh7PjvhXS7FQL8E?purpose=inline)

(b) AgentPrune：通信剪枝

[ICML Poster G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks](https://images.openai.com/static-rsc-4/Mk7PUz7EiNysC4PGwZp7Jff_LFZSpnxdBlkvyM-U166Ee40Mp-TqVyIV9YkKkiqVZvj8MuOoe7yqBgU1Q_VlDt6S9FWzY6-XAjD-S1q-z-W_kv64PAZ635eRi_GqdAXCi8l2V0V0aDtTQhBnaICeKyoHgbsmdV6h5YqS_xoKi2s?purpose=inline)

(c) G-Designer：任务感知拓扑

[The Future of Multi-Agent Systems: Introducing MaAS - Fusion Chat](https://images.openai.com/static-rsc-4/remd8hbltNfr5ifoiURBHFpRaieu4JIe9-iwwEgSgfO1YzEmko497tkszlhlUU0jQ8_QOML-Xofw3J0C97hUHyjeSiHmD-wsCFAHLioYzKOW77VAuKBibunnprszKBBV8f5IInMqJ1X7LIF6f98m7XcTueDSm2qLJfjMpZUPAVw?purpose=inline)

(d) MaAS：协作架构搜索

Fig 4.5-26：多 Agent 组织优化与动态架构的代表性研究原图。

| 分图  | 论文原始来源                                                                              | 核心算法                   |
| --- | ----------------------------------------------------------------------------------- | ---------------------- |
| (a) | [GPTSwarm](https://proceedings.mlr.press/v235/zhuge24a.html) | 节点与通信图优化               |
| (b) | AgentPrune                                                                          | 时空通信图的一次性剪枝            |
| (c) | G-Designer                                                                          | 变分图自编码器与任务相关拓扑         |
| (d) | MaAS                                                                                | 概率化 Supernet 与任务相关架构采样 |

这些研究分别提供了四种不同层次的组织优化实现，不需要逐篇介绍完整论文。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research+2



实际产品层面，则结合 OpenAI Subagents、Claude Code、DeerFlow 的源码和技术文档，介绍动态创建、失败重规划、执行恢复与 Agent 退出。

需要明确：实际产品能够动态委派任务，不代表其内部已经采用 G-Designer、MaAS 等研究算法。

### **仿真：动态计算图的结构变化**

保留 V2 中的协作图结构对比，并将其改成程序生成的真实拓扑图。

### **协作图连接优化仿真**

Agent 数量

8

连接保留比例

35%

全连接协作图

# **56**

有向通信边数

稀疏协作图

# **20**

有向通信边数

原始邻接矩阵

剪枝后邻接矩阵

Fig 4.5-27：协作图及其邻接矩阵的同步变化。使用确定性的示例连接选择规则，不代表 AgentPrune 的学习算法或实际任务质量。

这个仿真比单纯绘制 Token 消耗曲线更加直观，因为它可以同时展示：

Agent 计算结构变化 → 邻接矩阵变化 → 通信边数量变化 → 实际通信成本变化。

正式实验需要进一步加入基于任务贡献度的连接选择策略，再使用真实模型任务检验剪枝后是否保留必要信息。

## **4.5.6 Multi-Agent Scaling**

前五个小节介绍多 Agent 的技术实现，最后统一分析协作带来的收益与代价。

### **协作规模与计算预算**

首先建立四个扩展维度。

| Scaling 维度           | 控制变量             |
| -------------------- | ---------------- |
| Agent Scaling        | Agent 数量         |
| Model Scaling        | 单个 Agent 的基础模型能力 |
| Interaction Scaling  | 交互轮数、推理深度、消息密度   |
| Organization Scaling | 协作拓扑及动态组织程度      |

沿用 V1 中的计算预算分解：

\\[ C\_{\mathrm{total}}= C\_{\mathrm{task}}+ C\_{\mathrm{coord}}+ C\_{\mathrm{verify}}+ C\_{\mathrm{retry}} \\]

并定义协调计算占比：

\\[ \rho\_{\mathrm{coord}} =\frac{C\_{\mathrm{coord}}}{C\_{\mathrm{total}}} \\]

这里将 Multi-Agent Scaling 与第一章 Scaling Law 联系起来，但避免将特定实验规律描述为已经成熟的普适 Scaling Law。

### **协作收益与错误传播**

首先使用 Google Research 的实际研究结果，而不是重新绘制假设性的准确率曲线。

[Towards a Science of Scaling Agent Systems — Read with an AI tutor](https://images.openai.com/static-rsc-4/OlgCZ76nnB0QiIob-hggvcYMUH-ZmSMpmfAoQPyuP0wfY62V8ZcUK2Ke4BhUkYaexYf07HcUiwkWX-Es4-aa6-TMMH_m4HGp3yBOlNebY8PXEZGzbVQ93BYwdD3XKwldzVIxYWpXMd8qYVRMdDH3CTUQgLa04YRblxr7JHnLhTU?purpose=inline)

(a) 任务类型与协作收益

[Towards a science of scaling agent systems: When and why agent systems work](https://images.openai.com/static-rsc-4/56efPSn7WxoMn_bvat8c_kJ5mdJdtXXkTSlmLVFj6XiDzMIlpYdTY4o_ctPVZLp_Gnl4om1tXavtNHdfHyZj9828H6ncvDjPKIbGnUkSsbYS4K1_60DCmxpIHAUKFvmJPzgTP8DNbXJWpmO0tXDTiOzTcNzcMrE4tRo_NLALiPo?purpose=inline)

(b) 模型能力与协调成本

Fig 4.5-28：Google Research 对 Agent Scaling 的受控实验研究。

图源：Google Research — Towards a science of scaling agent systems

论文：[Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296)。

Google Research 在其技术解读中报告了 180 种 Agent 配置的受控评估，发现任务的并行性和顺序依赖关系会显著影响多 Agent 的协作效果。

[image](https://www.google.com/s2/favicons?domain=https://www.research.google\&sz=32)

Google Research



这部分是本节最重要的真实研究证据之一。

进一步引入 MAST 的失败分类。

[MAST: A Failure Taxonomy for Multi-Agent Systems – synesis](https://images.openai.com/static-rsc-4/9zYHCVtxJ3arbGEaF12J4EryyoroEGG3SMwrGeraaCsb_2yFvzix0ferTEgxA367WjtQ89CcfBi5yy6ZpCqzf2HjQ_Yktx6DCGZU7Uy_vYfUfvu3BIdjX8QPS3fCNrSoqFRr3HCLD6DKKBP9EoPNiA-oDCiSpkY6un314835b6o?purpose=inline)

[benjaminhan.net](https://benjaminhan.net/posts/20250802-mast-multi-agent-failures/)

Fig 4.5-29：Multi-Agent System Failure Taxonomy。

原图：[Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)

通过真实失败轨迹说明角色定义不一致、信息丢失、错误传播、错误终止等问题。

然后保留 V1 的错误传播结构图和理论模型。

(a) 无独立验证

(b) 引入独立验证

Fig 4.5-30：协作错误传播与验证阻断机制。复用 V1。

统一采用简化错误传播模型：

\\[ e\_{r+1}=b\tau(1-v)e_r \\]

\\[ R_e=b\tau(1-v) \\]

其中 \\(b\\) 表示传播分支数，\\(\tau\\) 表示传播概率，\\(v\\) 表示验证成功阻断错误的概率。

### **多 Agent 错误传播仿真**

验证成功率

60%

错误传播分支数

3

错误传播系数

# **0.84**

错误衰减

无验证

引入验证

Fig 4.5-31：错误传播理论仿真，复用 V1。假设传播概率为 70%，采用未饱和分支过程，不是实测 Agent 错误率。

### **质量、延迟与计算成本**

保留 V1 的多 Agent Prefill/Decode 执行时间线。这是连接 Agent 技术原理与大模型推理系统的重要图片，之前几版都没有充分重视。

Fig 4.5-32：多 Agent 协作产生的 Prefill、Decode 与等待时间线。复用 V1。

多 Agent 不仅增加模型调用，还改变了系统负载的组织方式，包括：

多个独立上下文的 Prefill、多条并发 Decode 序列、独立及共享 KV Cache、消息等待、任务关键路径以及不同模型之间的执行时间差异。

具体的分布式调度与部署优化留到第十四、十五章。

接下来保留 V1 的 Amdahl 扩展模型。

\\[ S(N)= \frac{1}{(1-p)+p/N+h(N)} \\]

### **任务可并行性与协作加速比**

任务可并行比例

90%

单位 Agent 协调时间

2%

当前假设下的最优规模

# **7 Agents**

最大理论加速比

# **2.87×**

无协调开销

考虑协调开销

Fig 4.5-33：协作规模与理论加速收益。复用 V1，采用线性协调时间假设。

最后保留 V1 的通信规模分析。

### **Agent 数量与通信成本**

Agent 数量

16

每条消息 Token 数

512

中心化通信

# **15.4K**

Tokens / Round

全连接通信

# **122.9K**

Tokens / Round

中心化

全连接

Fig 4.5-34：中心化与全连接通信开销理论曲线。假设每条有向连接每轮发送一次消息，不含历史重读。

最终建立统一的系统优化问题：

\\[ \min\_{\mathcal A,G_A} C\_{\mathrm{total}} \\]

满足：

\\[ Q\geq Q\_{\min}, \qquad T\_{\mathrm{e2e}}\leq T\_{\max} \\]

实际工程目标不是最大化 Agent 数量，而是在给定质量约束下寻找合适的模型能力、Agent 规模、协作组织及计算预算。

质量—成本 Pareto Frontier 保留为最终实验图，但必须使用真实模型结果或者可复核论文数据，不再沿用 V1 的假设性准确率数值。

### **技术依据及参考资料**

| 来源                                                                                                    | 主要用途         |
| ----------------------------------------------------------------------------------------------------- | ------------ |
| Google Research Agent Scaling                                                                         | 真实受控实验与产业研究图 |
| [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296) | 协作收益与任务结构    |
| Anthropic Multi-Agent Research                                                                        | 产品级协作成本分析    |
| [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657)       | 失败分类与错误传播    |
| [Should We Be Going MAD?](https://proceedings.mlr.press/v235/smit24a.html)     | 协作推理能力边界     |

## **总结与思考**

本节最后只需要一个简短段落，不再增加新技术、新案例或额外架构图。

建议表达：

> 多 Agent 协同将大模型计算从单个模型驱动的决策过程，扩展为多个 Agent 之间的任务分工、信息交换与协同决策。协作能力既取决于基础模型能力和任务可分解性，也受到组织拓扑、通信机制、错误传播与计算预算的约束。多 Agent 技术的核心并不是创建更多 Agent，而是根据任务需求构建合适的协作计算结构，在质量、成本与延迟之间获得有效平衡。

# **四、统一仿真与工程实现 PLAN**

此前各版本已经设计了不少很好的仿真，这次不再增加相互独立的实验，而是将它们统一到同一个可执行工程中。

## **4.1 统一参考模型与工作负载**

| 类型         | 配置                                 |
| ---------- | ---------------------------------- |
| 单 Agent 基线 | LLMSys-50B Dense                   |
| 单强模型基线     | LLMSys-500B-A40 MoE                |
| 同构多 Agent  | 多个 50B Dense Agent                 |
| 异构多 Agent  | 500B-A40 Coordinator + 50B Workers |
| 多模态扩展      | VLM、Diffusion、Audio、World Model 能力 |
| 实际模型实验     | 可获得的开源模型或模型 API                    |
| 系统理论分析     | 使用 LLMSys 参考模型真实配置                 |

LLMSys-50B 与 LLMSys-500B-A40 是假想参考模型，不能直接声称已经运行了对应模型并测得准确率。

## **4.2 统一实验设计**

| 实验             | 控制变量              | 可视化输出                        |
| -------------- | ----------------- | ---------------------------- |
| E01：任务组织       | 固定任务 DAG，改变执行方式   | 甘特图、关键路径                     |
| E02：动态委派       | 固定任务与模型池，改变路由策略   | 匹配矩阵、负载热力图                   |
| E03：协同推理       | 固定计算预算，改变协作算法     | 成功率、Token、推理轮次曲线             |
| E04：协议通信       | 固定任务，改变消息表示       | 通信时序、字节数与延迟                  |
| E05：潜空间通信      | 改变序列长度、状态表示和精度    | KV Cache 通信量曲线               |
| E06：动态组织       | 改变 Agent 数量与通信稀疏度 | 拓扑变化、邻接矩阵热力图                 |
| E07：协作 Scaling | 改变任务并行性与协调时间      | 加速比、最优 Agent 数量              |
| E08：错误传播       | 改变传播概率与验证成功率      | 错误传播曲线                       |
| E09：联合评估       | 固定质量或计算约束         | Quality–Cost Pareto Frontier |

## **4.3 统一记录 Schema**

建议每一次模型执行和 Agent 任务交互都记录结构化事件，而不是只记录最终任务成功率。

```
{
  "experiment_id": "exp_004",
  "task_id": "task_001",
  "agent_id": "worker_02",
  "parent_agent_id": "coordinator",
  "model_id": "llmsys-50b-dense",
  "event": "task_completed",
  "round": 2,
  "input_tokens": null,
  "cached_input_tokens": null,
  "output_tokens": null,
  "message_bytes": null,
  "prefill_ms": null,
  "decode_ms": null,
  "tool_wait_ms": null,
  "coordination_ms": null,
  "retry_count": 0,
  "success": null,
  "artifact_uri": "workspace://result_002.json",
  "measurement_type": "simulation"
}
```

以上是数据结构示例，`null` 表示尚未取得数据，而不是人为填写的实验结果。

实际记录需要进一步区分模型推理、协调决策、工具执行、任务等待和网络传输，并避免重复统计存在包含关系的时间指标。

## **4.4 工程目录**

```
4.5-MultiAgent/
├── reference.md
├── main.md
├── images/
│   ├── original/
│   ├── composed/
│   └── generated/
├── configs/
│   ├── model_pool.yaml
│   └── experiments.yaml
├── scripts/
│   ├── task_graph.py
│   ├── agent_router.py
│   ├── collaborative_reasoning.py
│   ├── protocol_demo.py
│   ├── latent_cost.py
│   ├── graph_optimization.py
│   ├── error_propagation.py
│   ├── scaling_analysis.py
│   └── plot_results.py
└── results/
    ├── traces.jsonl
    ├── metrics.csv
    └── experiment_metadata.json
```

这是建议的工程结构，正式目录名称和文件位置应以 LLMSys 当前仓库规范为准。

# **五、最终图片组织与继承方案**

这次 PLAN 共保留了 34 个候选图例，但我并不建议正式正文放置 34 张彼此独立的图片。

你提出的多张同类型图片合并成一张组图非常有必要。可以在不丢失技术内容的前提下，将图片压缩为 **16 组核心图例和 3 组可选实验图**。

## **5.1 最终核心图片清单**

| 最终编号       | 图片主题                | 继承候选图    | 来源           |
| ---------- | ------------------- | -------- | ------------ |
| Fig 4.5-01 | 大厂 Multi-Agent 产品   | 01       | 业界原图，2×2     |
| Fig 4.5-02 | 单 Agent、协作拓扑与任务图    | 02、03、05 | V1/V3        |
| Fig 4.5-03 | 典型协作执行模式            | 04       | Google 官方组图  |
| Fig 4.5-04 | 同构与异构 Agent、能力路由    | 06、07    | V1/V3        |
| Fig 4.5-05 | 动态委派与实际系统           | 08、09    | V2、业界原图      |
| Fig 4.5-06 | 四种基础协同推理机制          | 10       | V3           |
| Fig 4.5-07 | Debate、MoA、DyLAN    | 11       | 论文原图组图       |
| Fig 4.5-08 | 协商仲裁与 Magentic-One  | 12、13    | V1、Microsoft |
| Fig 4.5-09 | 通信维度与共享工作空间         | 14、15    | V1/V3        |
| Fig 4.5-10 | MCP、A2A 架构与任务时序     | 16、17、18 | 官方原图、V2      |
| Fig 4.5-11 | MCP+A2A 异构协作实例      | 19、20    | V2/V3、Google |
| Fig 4.5-12 | Text、Latent、KV 通信机制 | 21、22    | V2、论文原图      |
| Fig 4.5-13 | 动态组织与架构搜索           | 24、25、26 | V2/V3、论文原图   |
| Fig 4.5-14 | 协作图与邻接矩阵变化          | 27       | 可复现仿真        |
| Fig 4.5-15 | Agent Scaling 与错误传播 | 28、29、30 | Google、论文、V1 |
| Fig 4.5-16 | Multi-Agent 模型执行时间线 | 32       | V1           |

合并是候选排版方案，不应机械地将所有子图塞入一张超大图片。如果两张技术图的字体过小或信息层次不同，应继续保留为独立图，而不是为了减少图号牺牲可读性。

## **5.2 三组实验曲线**

(a) KV Cache 通信量

(b) Agent 消息通信量

(c) 理论并行加速比

(d) 错误传播与验证

实验组图排版示意。这里只表达四类子图的布局，正式曲线必须由前述公式或实验数据生成。

| 实验组图       | 包含内容                         |
| ---------- | ---------------------------- |
| Fig 4.5-17 | 通信量与 KV Cache 数据量            |
| Fig 4.5-18 | 并行加速、错误传播与协作规模               |
| Fig 4.5-19 | 实际任务成功率、成本分解、Pareto Frontier |

图 19 必须在真实实验完成后才能生成，不能人为构造质量数据。

## **5.3 图片处理规范**

建议直接在 `reference.md` 中增加以下执行要求，避免 Codex 再次重新生成已经存在的图片。

### 图片继承与引用要求

1. 保留此前 V1、V2、V3 已确认的技术原理图、模型结构图、计算图和仿真模型。未经明确必要性判断，不得重新生成同类图片。
2. 业界技术文章、官方文档和论文中已经存在清晰且能够解释技术机制的原始图片时，优先引用原图。
3. 官方原图与教材原理图承担不同作用：原理图用于建立统一知识认知，官方图用于说明实际产品架构或算法实现。不得仅因引入官方图而删除具有独立教学价值的原理图。
4. 同类业界图例优先采用 1×2、2×2 或 2×3 的分图布局，统一添加 (a)、(b)、(c)、(d) 编号及中文图注。避免将每张来源图片独立占据整页。
5. 组合图片应保持原图比例、字体可读性及技术语义。不同来源图片的版权、来源与许可分别记录，不得删除原图中的必要署名。
6. 优先获取 SVG、PDF 矢量图或原始高清 PNG。禁止直接使用搜索引擎缩略图作为正式教材图片。
7. 保留已有自绘图片的颜色语义、节点结构和信息表达，背景统一为白色或透明，线条适当加粗，复杂时序图增加步骤编号。
8. 仿真曲线必须由公式、可执行程序、实际测量数据或可核查的论文数据生成。禁止使用人工构造的准确率、性能提升或质量曲线。
9. 图片应建立统一清单，记录最终编号、原始编号、来源 URL、论文 Figure 编号、使用目的、图片许可和组合关系。
10. 每张图片必须对应正文中的明确技术解释，不为增加图片数量而绘图。

# **六、参考资料的最终优先级**

不建议继续无上限增加论文数量。当前内容已经足够支撑这篇文章。

| 优先级 | 参考资料                              | 主要价值         |
| --- | --------------------------------- | ------------ |
| P0  | Anthropic Multi-Agent Research    | 实际产品、任务分工、成本 |
| P0  | Google Agentic AI Design Patterns | 官方架构图与组织原理   |
| P0  | OpenAI Agents SDK Orchestration   | 任务委派和控制权     |
| P0  | Microsoft Magentic-One            | 动态协作与状态管理    |
| P0  | Claude Code Agent Teams           | 实际团队协作机制     |
| P0  | DeerFlow                          | 开源工程实现       |
| P0  | MCP Specification                 | 能力发现与工具调用    |
| P0  | A2A Specification                 | 跨 Agent 任务交互 |
| P0  | Google Agent Scaling              | 真实协作收益与边界    |
| P1  | Multi-Agent Debate、MoA、DyLAN      | 协同推理算法       |
| P1  | GPTSwarm、AgentPrune               | 协作图优化        |
| P1  | G-Designer、MaAS                   | 动态拓扑与架构搜索    |
| P1  | LatentMAS、KVCOMM                  | 模型状态通信       |
| P1  | MAST                              | 协作失败与错误分析    |
| P2  | AutoGen、MetaGPT                   | 基础机制与历史演进    |
| P2  | ANP、AGNTCY、其他新研究                  | 扩展阅读         |

建议参考资料比例保持产业技术文章、官方文档与开源实践占多数，学术论文集中支撑协同推理、动态组织、潜空间通信及 Scaling 四个关键技术方向。

# **七、最终评价与 Gate 1**

V1 数学与系统分析

8.1

V2 算法与实现

8.4

V3 技术原理主线

9.1

V4 产业资料增强

8.3

V5 完整融合规划

9.4

Gate 1

建议 READY

建议冻结正文大纲、技术内容和图片继承清单，再进入 reference.md 整理与正文撰写阶段。

这一版还有两个需要说明的限制：上面业界图片的在线预览属于定位参考，我没有逐张下载核验原始文件及图片许可；此前对话中的自绘图也尚未形成可直接复用的 SVG 源文件。因此，在正式落实到仓库时，应根据本 PLAN 的图号和结构进行归档、提取与复用，而不是声称图片文件已经全部准备完成。

**我认为 V5 最值得保留的，是以下五项内容形成了一个完整体系：**

| 来源 | 最终保留内容                                          |
| -- | ----------------------------------------------- |
| V1 | 统一计算模型、任务依赖图、异构模型结构、系统仿真                        |
| V2 | Debate、DyLAN、Agentic Supernet、MCP、A2A、潜空间通信     |
| V3 | 六个技术原理小节、统一数学认知、动态协作结构                          |
| V4 | Anthropic、OpenAI、Google、Microsoft、DeerFlow 工程实践 |
| V5 | 完整三级目录、原图组图、图片继承清单、统一实验工程                       |

后续不建议再大幅修改章节结构。重点应该转向把已经确定的技术内容讲扎实、把官方图片处理清楚、把仿真程序真正运行起来。

**V3 是正文骨架，V2 是技术深度，V1 是系统分析，业界原图与案例是技术实践。四者融合，而不是相互替换。**
## 第一稿修订后的图源与实验核对

原图随各自许可使用。Apache-2.0 仓库许可不覆盖这些第三方图。图中文字和原图署名保留，中文分图说明由 Quarto 排版。

| 来源及定位 | 图片或正文位置 | 许可或处置 |
| --- | --- | --- |
| [Du 等，Multiagent Debate v1，Figure 2](https://arxiv.org/html/2305.14325v1#S2.F2) | [PNG 单图](images/multiagent-debate.png)，[Draw.io 组图](images/reasoning-papers.png)分图 (a) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，由原始 SVG 导出 PNG |
| [Wang 等，Mixture-of-Agents v1，Figure 2](https://arxiv.org/html/2406.04692v1#S1.F2) | [PNG 单图](images/moa-layered.png)，[Draw.io 组图](images/reasoning-papers.png)分图 (b) | CC BY 4.0，由原始 SVG 导出 PNG |
| [Fourney 等，Magentic-One，Figure 2，技术报告第 5 页](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf#page=5) | `images/magentic-one-ledgers.png`，双层循环独立图 | [arXiv 版本许可](https://arxiv.org/abs/2411.04468)为 CC BY 4.0，从 Microsoft 发布的同图以 300 dpi 提取，仅裁到图边界 |
| [Zou 等，LatentMAS v4，Figure 3](https://arxiv.org/html/2511.20639v4#S2.F3) | `images/latentmas-method.png`，潜状态机制 | CC BY 4.0，原始 PNG |
| [Zhang 等，G-Designer v3，Figure 3](https://arxiv.org/html/2410.11782v3#S3.F3) | `images/g-designer-framework.png`，任务感知拓扑生成 | CC BY 4.0，原始 PNG |
| Anthropic Research、Codex、Claude Code Agent Teams、DeerFlow | 开篇官方案例和动态委派小节 | 产品或架构图的转载授权未核实，入口保留官方链接 |
| [Google Cloud 四种执行模式](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system) 与 [实际系统参考架构](https://docs.cloud.google.com/architecture/multiagent-ai-system) | 组织拓扑与协议联合实现小节 | 官方 SVG 下载未成功，保留生成在先的教材图及参考架构原页链接 |
| [MCP Architecture](https://modelcontextprotocol.io/docs/learn/architecture) 与 [A2A 0.3.0](https://a2a-protocol.org/v0.3.0/specification/) | MCP、A2A、联合实现 | 使用已有教材图和规范链接，消息示例锁定 MCP 2025-06-18 与 A2A 0.3.0 JSON-RPC |
| [DyLAN](https://arxiv.org/html/2310.02170#S3)、[GPTSwarm](https://arxiv.org/abs/2402.16823)、[AgentPrune](https://arxiv.org/html/2410.02506)、[MaAS](https://arxiv.org/html/2502.04180)、[KVCOMM](https://github.com/FastMAS/KVCOMM) | 相应算法小节 | 保留原图入口。arXiv 非独占分发许可或项目授权未核实的资产仅链接 |
| [Agent Scaling v3](https://arxiv.org/html/2512.08296v3)、[MAST Figure 1](https://arxiv.org/html/2503.13657) | Multi-Agent Scaling | 前者为 arXiv 非独占分发许可，后者为 CC BY-NC-ND 4.0。用原图链接和论文实测数据，不将论文结果重画成假设曲线 |

调度与路由图保留在原位置。共享答案、消息扇出、状态传输、拓扑变化及扩展曲线分别随其技术问题排版。协议示例的工具返回来自固定输入数据，性能和质量结论来自已标注的概率仿真、解析值或外部研究。缺测的是本章工作负载在同预算下的真实模型成功率及质量—成本前沿。

## 教材图及实验输出

下列技术示意均可直接打开同名 Draw.io 源稿。[多页源稿](images/screenshot-reconstructions.drawio)保留作者的原始画布。[拓扑与邻接矩阵](images/topology.svg)解释有向边的计数，[协作拓扑与通信仿真](../01-AgentWorkload/images/chapter-labs.html#topology)对照每轮通信负载与节点失效。潜状态一节新增 [带宽与结构联动实验](images/transfer-lab.html)。

- [单 Agent 与多 Agent](images/agent-coordination.png) · [Draw.io 源稿](images/agent-coordination.drawio)
- [六种组织拓扑](images/organization-topologies.png) · [Draw.io 源稿](images/organization-topologies.drawio)
- [任务图与协作图](images/task-agent-mapping.png) · [Draw.io 源稿](images/task-agent-mapping.drawio)
- [同构与异构 Agent](images/heterogeneous-model-pool.png) · [Draw.io 源稿](images/heterogeneous-model-pool.drawio)
- [任务路由](images/capability-router.png) · [Draw.io 源稿](images/capability-router.drawio)
- [委派与控制交接](images/agent-handoff.png) · [Draw.io 源稿](images/agent-handoff.drawio)
- [四类协同推理](images/reasoning-mechanisms.png) · [Draw.io 源稿](images/reasoning-mechanisms.drawio)
- [协商与提交](images/proposal-arbitration.png) · [Draw.io 源稿](images/proposal-arbitration.drawio)
- [通信维度](images/communication-dimensions.png) · [Draw.io 源稿](images/communication-dimensions.drawio)
- [共享工作区](images/shared-workspace.png) · [Draw.io 源稿](images/shared-workspace.drawio)
- [A2A 与 MCP 端到端核验](images/a2a-mcp-report-trace.png) · [Draw.io 源稿](images/a2a-mcp-report-trace.drawio)
- [异构多模态协作](images/multimodal-cooperation.png) · [Draw.io 源稿](images/multimodal-cooperation.drawio)
- [文本与潜空间协作](images/latent-state-handoff.png) · [Draw.io 源稿](images/latent-state-handoff.drawio)
- [动态协作机制](images/dynamic-graph-operations.png) · [Draw.io 源稿](images/dynamic-graph-operations.drawio)
- [Agentic Supernet](images/agentic-supernet.png) · [Draw.io 源稿](images/agentic-supernet.drawio)
- [验证阻断错误](images/independent-validation.png) · [Draw.io 源稿](images/independent-validation.drawio)
- [执行时序](images/prefill-decode-timeline.png) · [Draw.io 源稿](images/prefill-decode-timeline.drawio)


## 第二稿精修记录

- Google Cloud [执行模式指南](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system) 的四幅官方 SVG 保留原比例，合入 [可编辑排版画布](images/google-execution-patterns.drawio) 并导出 [一张组图](images/google-execution-patterns.png)。Cloud 文档页面标明 CC BY 4.0。
- [Google Cloud Multi-agent AI system](https://docs.cloud.google.com/architecture/multiagent-ai-system) 的 [研究助手用例](images/google-multiagent-research.png) 放在开篇，[官方部署图](images/google-multiagent-deployment.png) 放在协议联合实现小节。原始文件随文，CC BY 4.0。Anthropic Research 和产品界面保留官方链接，未核实转载许可的图未复制。
- [MCP 架构图](images/mcp-host.png)依据 [MCP 2025-06-18 架构规范](https://modelcontextprotocol.io/specification/2025-06-18/architecture)（[可编辑源稿](images/mcp-host.drawio)）。A2A 0.3.0 以 [版本化任务生命周期](https://a2a-protocol.org/v0.3.0/topics/life-of-a-task/) 核对状态说明，并以内嵌 MCP 调用的 [端到端时序](images/a2a-mcp-report-trace.png) 表示成功路径。协议程序仍为本地契约夹具。
- 原图不可复用时保留正文索引。DyLAN、AgentPrune、MaAS 和 Google Scaling v3 的 arXiv 分发许可未给出本书转载授权；KVCOMM 与 GPTSwarm 对应原图的可复用依据尚未核实；MAST 图的 CC BY-NC-ND 条款与可公开分发的仓库许可边界不同，因此沿用真实案例和原图入口。现有教学图不作为原图。
- 已锁定的调度、路由、相关性、缓存容量、动态拓扑与错误传播数值继续由原脚本复现。32K token 状态传输例明确采用实验默认固定开销 0.35 ms。模型实测质量和 Pareto 前沿继续标为缺测。

## 本版实验与复现

七节点 DAG 和拓扑模块支持调度与通信复算。六组规则在 42 个逐报告注入故障的任务上比较验收。计算完整路径后按所选上限截断对应统计量，收益归于整套配置。

[统一报告快照](../01-AgentWorkload/images/report-fixture.json) · [首要实验入口](../01-AgentWorkload/images/chapter-labs.html#schedule) · [对照实验入口](../01-AgentWorkload/images/chapter-labs.html#scaling) · [数值校验](../01-AgentWorkload/images/chapter-labs-check.mjs)

## 正文配图去向

| 正文位置 | 图稿与证据 |
| --- | --- |
| 任务依赖图与协作计算图 | [七节点 DAG 与甘特图](../01-AgentWorkload/images/chapter-labs.html#schedule)为本节主图，由离散事件仿真绘制。[导出轨迹](images/schedule.csv)。 |
| A2A 与跨 Agent 任务交互 | [生命周期](images/a2a-task-lifecycle.png) · [源稿](images/a2a-task-lifecycle.drawio)位于 JSON 前。规范为 [A2A 0.3.0](https://a2a-protocol.org/v0.3.0/topics/life-of-a-task/)。 |
| MCP 与 A2A 的联合实现 | [联合时序](images/a2a-mcp-report-trace.png)留在正文。追踪 `task-001`、MCP 调用 3 和 `spec-001`。 |
| 交叉反馈与层次化融合 | [Debate 与 MoA 组图](images/reasoning-papers.png)留在正文。图注链接 [Debate 单图](images/multiagent-debate.png)和 [MoA 单图](images/moa-layered.png)。 |
| 协作收益与错误传播 | Kim 等 arXiv v3 §4.2 分项成绩在正文简表，成本由 [Figure 3 原址](https://arxiv.org/html/2512.08296v3#S4.F3)读取。Figure 3 使用 180 个完整成本配置，论文六项基准共 260 个配置。 |
| 潜空间通信与模型状态传递 | [KVCOMM 实现](https://github.com/FastMAS/KVCOMM)从正文直接链接。 |

## 资料与阅读定位

以下资料按正文首次引用顺序排列。每条注明可核对的机制、数据或原图位置。

- **工程文章** [How we built our multi-agent research system](<https://www.anthropic.com/research/multi-agent-research-system>) — 核查 Research 的委派与独立取证、内部评估及 token 比较对象。
- **官方文档** [Codex Subagents](<https://developers.openai.com/codex/subagents>) — 核查创建子 Agent、等待结果和发送补充指令。
- **官方文档** [Claude Code Agent Teams](<https://code.claude.com/docs/en/agent-teams>) — 核查共享任务列表、独立会话和消息。
- **开源文档** [DeerFlow Architecture](<https://github.com/bytedance/deer-flow/blob/main/docs/ARCHITECTURE.md>) — 检查工作线程、任务工作区和多模态工具架构。
- **架构文档** [Multi-agent AI System](<https://docs.cloud.google.com/architecture/multiagent-ai-system>) — 区分 A2A 委派、MCP 工具调用和独立部署。
- **架构文档** [Choose a Design Pattern for Your Agentic AI System](<https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system>) — 对照顺序、并行、协调与层次化模式。
- **原始论文** [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](<https://arxiv.org/abs/2308.08155>) — 查可编程会话与消息驱动的协作。
- **原始论文** [MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework](<https://arxiv.org/abs/2308.00352>) — 查角色、SOP 与产物交接。
- **官方文档** [Handoffs](<https://openai.github.io/openai-agents-python/handoffs/>) — 核查历史传递与 input_filter。
- **原始论文** [Self-Consistency Improves Chain of Thought Reasoning in Language Models](<https://arxiv.org/abs/2203.11171>) — 区分候选采样和投票聚合。
- **原始论文** [Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs](<https://proceedings.mlr.press/v235/smit24a.html>) — 对照辩论配置和超参数的实测差异。
- **原始论文** [Improving Factuality and Reasoning in Language Models through Multiagent Debate](<https://arxiv.org/html/2305.14325v1#S2.F2>) — 定位 Figure 2 的多轮反馈。
- **原始论文** [Mixture-of-Agents Enhances Large Language Model Capabilities](<https://arxiv.org/html/2406.04692v1#S1.F2>) — 定位 Figure 2 的提议器和聚合器。
- **原始论文** [A Dynamic LLM-Powered Agent Network for Task-Oriented Agent Collaboration](<https://arxiv.org/html/2310.02170v2#S3>) — 核查 DyLAN 的动态参加与提前停止。
- **技术报告** [Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks](<https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf#page=5>) — 用 Figure 2 区分 Task Ledger 与 Progress Ledger。
- **协议规范** [Architecture](<https://modelcontextprotocol.io/specification/2025-06-18/architecture>) — 核对 Host、Client 与 Server 之间的协议边界。
- **协议规范** [Tools](<https://modelcontextprotocol.io/specification/2025-06-18/server/tools>) — 核查工具发现、调用和返回字段。
- **协议规范** [Lifecycle](<https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle>) — 核查初始化与能力协商。
- **协议规范** [Transports](<https://modelcontextprotocol.io/specification/2025-06-18/basic/transports>) — 比较 stdio 与 Streamable HTTP。
- **协议规范** [Authorization](<https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization>) — 核查基于 HTTP 的授权和访问范围。
- **协议文档** [Life of a Task](<https://a2a-protocol.org/v0.3.0/topics/life-of-a-task/>) — 核查等待、终态和后续修订。
- **协议规范** [Agent2Agent Protocol Specification](<https://a2a-protocol.org/v0.3.0/specification/>) — 核查 Task、Artifact 与 JSON-RPC 字段。
- **协议规范** [Changelog](<https://modelcontextprotocol.io/specification/2026-07-28/changelog>) — 核查新版能力发现和无状态流程。
- **协议文档** [What's New in A2A v1.0](<https://a2a-protocol.org/v1.0.1/whats-new-v1/>) — 查新版流式接口和状态事件格式。
- **工程示例** [Build a Multi-Agent Creative Studio with Google's Agent Stack](<https://codelabs.developers.google.com/ai-creative-studio-adk-a2a>) — 定位创作任务的分派、工具及产物交接。
- **原始论文** [Latent Collaboration in Multi-Agent Systems](<https://arxiv.org/html/2511.20639v4#S2.F3>) — 查看 Figure 3 的状态对齐和协作路径。
- **原始论文** [KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems](<https://arxiv.org/abs/2510.12872v2>) — 核查匹配锚点和重用前缀状态的偏移校正。
- **开源项目** [KVCOMM](<https://github.com/FastMAS/KVCOMM>) — 复核跨前缀状态复用的公开实现。
- **原始论文** [Language Agents as Optimizable Graphs](<https://arxiv.org/abs/2402.16823>) — 核查 GPTSwarm 的节点、边及优化对象。
- **原始论文** [Cut the Crap: An Economical Communication Pipeline for LLM-based Multi-Agent Systems](<https://arxiv.org/html/2410.02506>) — 查看通信边剪枝和评价口径。
- **原始论文** [G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks](<https://arxiv.org/html/2410.11782v3#S3.F3>) — 读 Figure 3 的任务条件化拓扑生成。
- **原始论文** [Multi-agent Architecture Search via Agentic Supernet](<https://arxiv.org/html/2502.04180>) — 定位按任务选择算子和搜索反馈。
- **原始论文** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/html/2512.08296v3>) — 读 §4.2–4.4、Figures 3–4 和 Table 5，区分样本范围、任务表现及成本。
- **原始论文** [Why Do Multi-Agent LLM Systems Fail?](<https://arxiv.org/html/2503.13657v3#A14>) — 对照 MAST 的失效分类、案例与验收边界。

## 第三方矢量图与 PNG 导出

| 配图 | 正文或图注使用 | 原始矢量文件 |
| --- | --- | --- |
| Google Cloud 多 Agent 研究助手 | [PNG](images/google-multiagent-research.png) | [SVG](images/google-multiagent-research.svg) |
| Multiagent Debate Figure 2 | [PNG](images/multiagent-debate.png) | [SVG](images/multiagent-debate.svg) |
| Mixture-of-Agents Figure 2 | [PNG](images/moa-layered.png) | [SVG](images/moa-layered.svg) |

## 应用操作案例

[出图案例](../03-AgentApplications/section.html#绘图案例从失败观测到交付)提供独立验收的交接样例。验收者需要同版图源、预览与正文约束。
