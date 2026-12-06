<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.4 Memory 与 Experience

对于大模型而言，模型参数决定了它已经具备什么能力，而对于 Agent 而言，Memory 在很大程度上决定了它如何利用过去的经验解决未来的问题。

传统的大模型推理通常可以被视为一次独立的计算过程。即使采用长上下文、Context Compression 或 RAG，其核心仍然是为当前推理过程提供足够的信息。而 Agent 需要面对持续交互、跨会话任务、环境变化、失败反馈和个性化需求，仅仅依赖上下文窗口是不够的。

因此，本节应该回答五个具有实际工程价值的问题：

| 核心问题                 | 对应技术                               |
| -------------------- | ---------------------------------- |
| Agent 如何建立记忆？        | Memory Construction                |
| Agent 如何操作和修改记忆？     | Memory Operations                  |
| Agent 如何从成功与失败中学习？   | Experiential Learning              |
| Agent 如何将经验转化为可复用能力？ | Procedural Memory & Skill Learning |
| Agent 如何优化自身的记忆管理机制？ | Adaptive Memory & Self-Evolution   |

本节的核心技术问题可以统一为：

**在基础模型参数保持不变或相对稳定的条件下，Agent 如何通过外部记忆的构造、动态更新、经验反思和技能抽象，实现跨任务的能力积累与持续适应，并在任务质量、推理开销和存储成本之间取得平衡？**

图 4.4-1：从上下文压缩到自适应记忆与经验学习的技术演进。各机制可以并存，并非严格替代关系。

![从上下文压缩到自适应记忆与经验学习的技术演进。各机制可以并存，并非严格替代关系](images/ScreenShot_2026-12-06_093146_299@2x.png)

这条演进主线既能够覆盖传统 Memory 的基本知识，又能够自然引入 A-MEM、ACE、ReasoningBank、Memory-R1、Mem-α、MemSkill 等近年来的技术发展。

## 与其他章节的知识边界

### 与第三章：后训练与模型学习

第三章和 4.4 都会涉及学习、反馈、经验迁移和能力提升，但两者的学习对象不同。

图 4.4-2：参数学习与非参数经验学习的区别

![参数学习与非参数经验学习的区别](images/ScreenShot_2026-12-06_093203_192@2x.png)

第三章重点讨论：

\\[ \theta\_{t+1}=\theta_t+\Delta\theta_t \\]

4.4 重点讨论：

\\[ M\_{t+1}=\mathcal U(M_t,\tau_t,r_t) \\]

其中 \\(M_t\\) 是 Agent 的记忆状态，\\(\tau_t\\) 是执行轨迹，\\(r_t\\) 是任务反馈，\\(\mathcal U\\) 是记忆更新机制。

需要特别说明，Memory Manager 本身可以通过强化学习训练，因此两者并非完全割裂。但是 4.4 主要解释训练后的 Memory Manager 如何工作、如何选择操作，以及如何改变记忆状态，不再展开 PPO、GRPO、RLVR、Credit Assignment 等第三章的算法原理。

### 与第四章及后续系统章节

![上下文构建、任务执行和长期经验更新的关系](images/ScreenShot_2026-12-06_080544_638@2x.png)

| 关联内容             | 4.4 应该讲什么                 | 不应该重复什么                         |
| ---------------- | ------------------------- | ------------------------------- |
| Agent 计算范式       | Memory 在执行闭环中的位置          | Agent 基本运行流程                    |
| 任务规划与决策          | 历史经验如何改变规划                | Planning、ReAct、Tree Search      |
| 上下文工程与 RAG       | 记忆如何进入当前上下文               | Chunking、Embedding、Reranking 原理 |
| 工具与技能            | 技能如何从经验中产生和演进             | Skill 文件规范、工具协议                 |
| 多 Agent 系统       | 共享记忆与经验传递                 | 多 Agent 协作与调度                   |
| 8.9 Agent 存储     | 记忆容量与访问需求                 | 存储介质、数据库底层实现                    |
| 14.5 KV Cache 管理 | 区分模型计算状态与 Agent 记忆        | KV Cache 管理算法                   |
| 15.5 Agent 执行架构  | Task State、Checkpoint 的概念 | 持久化执行、故障恢复、Replay               |

原 PLAN 中独立的 **Task State 与 Checkpoint** 建议取消，将其合并到记忆架构小节。

本节真正应该重点研究的是 Memory 的语义和行为变化，而不是 Agent Runtime 的持久化机制。

## 建议采用的整体章节结构

建议最终安排六个正文小节。

| 正文小节        | 核心技术问题 |
| ----------- | ---------------------- |
| 记忆架构与运行机制   | Memory 如何进入 Agent 计算闭环 |
| 记忆构造与动态管理   | Memory 如何增删改查、关联与演进 |
| 经验反思与推理学习   | 如何从历史轨迹提炼行动策略 |
| 技能抽象与经验迁移   | 如何将经验转化为可执行能力 |
| 自适应记忆与持续演进  | 如何学习记忆管理策略本身 |
| 记忆系统仿真与性能分析 | 如何评价记忆收益和系统成本 |

这里有一个写作上的关键要求：**每个小节至少完整拆解一个真实系统或论文的实现机制，不能仅仅介绍技术概念和罗列论文。**

每个核心技术案例建议统一按照如下顺序展开：

问题与局限 → 系统架构 → 数据结构 → 操作流程 → 具体输入输出 → 记忆状态变化 → 技术收益与局限。

数学分析、代码和可视化应该融入各个小节，而不是全部堆积到最后的仿真部分。

## 记忆架构与运行机制

从读者容易理解的 Context Compression 出发，逐步解释为什么 Agent 需要独立的 Memory Runtime，以及这个 Runtime 到底是如何实现的。

建议先讲一个真实的大模型系统问题。

![无持久记忆与有长期记忆的 Agent 的跨任务对照](images/ScreenShot_2026-12-06_080614_983@2x.png)

建议按照五种架构逐步展开。

图 4.4-3：五种记忆使用架构的变化，重点展示模型输入和外部状态如何逐渐解耦。

![五种记忆使用架构的变化，重点展示模型输入和外部状态如何逐渐解耦](images/ScreenShot_2026-12-06_093217_313@2x.png)

| 架构                  | 如何实现            | 主要局限         |
| ------------------- | --------------- | ------------ |
| Full Context        | 保留并重新输入全部历史     | 输入成本持续增长     |
| Context Compression | 使用模型将历史压缩为摘要    | 多次压缩可能导致信息丢失 |
| External Memory     | 将历史保存到外部存储，按需检索 | 记忆可能重复、过时    |
| Dynamic Memory      | 对记忆进行结构化管理和更新   | 管理策略更加复杂     |
| Experience Memory   | 将轨迹提炼为策略、规则或技能  | 经验可能错误泛化     |

这里应该让读者明确，Context Compression 不需要一定切换到另一个模型才能实现，既可以由当前模型完成，也可以由独立的 Summarizer 完成。

同时，压缩后的历史只是原始信息的一种近似表示，不意味着模型原生 Context Window 变长，而是系统能够有效处理更长的累计交互历史。

图 4.4-4：Agent Memory Runtime 参考架构。模型执行、记忆控制和记忆存储彼此解耦。

![Agent Memory Runtime 参考架构。模型执行、记忆控制和记忆存储彼此解耦](images/ScreenShot_2026-12-06_093238_746@2x.png)

建议明确划分五个模块：

| 模块                | 功能                |
| ----------------- | ----------------- |
| Trace Collector   | 收集任务、工具调用、环境观测及反馈 |
| Memory Manager    | 提取、组织和修改记忆        |
| Memory Controller | 决定采用哪一种记忆管理操作     |
| Memory Store      | 保存结构化事实、事件、经验及技能  |
| Memory Retriever  | 选择对当前任务有帮助的历史记忆   |

Memory Manager 与 Memory Controller 在简单系统中可以是同一个模块，但在学习式记忆系统中可以进一步拆分。

对于第 \\(t\\) 个任务的第 \\(k\\) 个执行步骤：

\\[ m\_{t,k}=\mathcal R(M\_{t,k},q\_{t,k}) \\]

\\[ a\_{t,k}\sim \pi\_\theta(a\mid o\_{t,k},s\_{t,k},m\_{t,k}) \\]

记忆控制器根据新观测、执行轨迹和已有记忆，选择记忆操作：

\\[ u\_{t,k}\sim \mu\_\phi(u\mid M\_{t,k},\tau\_{t,k},r\_{t,k}) \\]

\\[ M\_{t,k+1} =\mathcal U(M\_{t,k},u\_{t,k}) \\]

其中：

- \\(\theta\\)：任务执行模型参数；
- \\(\phi\\)：记忆控制器参数；
- \\(M\\)：外部记忆状态；
- \\(m\\)：当前读取的记忆；
- \\(u\\)：具体的记忆操作；
- \\(\tau\\)：当前执行轨迹；
- \\(r\\)：已经获得的任务反馈。

后续所有论文和系统案例都映射到这个框架。

例如，Mem0 重点是 \\(\mathcal U\\)，A-MEM 同时涉及记忆结构和 \\(\mathcal U\\)，ReasoningBank 重点是从 \\(\tau\\) 与 \\(r\\) 提炼经验，而 Memory-R1 和 MemSkill 则重点研究 \\(\mu\_\phi\\)。

![工作记忆与情景、语义、程序记忆的关系](images/ScreenShot_2026-12-06_080625_537@2x.png)

Working、Episodic、Semantic、Procedural Memory 重点介绍各自的数据表示形式。

| 记忆类型       | 具体数据结构                   | 例子          |
| ---------- | ------------------------ | ----------- |
| Working    | Context、任务状态对象           | 当前目标、待执行步骤  |
| Episodic   | Event、Trajectory、时间序列    | 某次任务如何执行及结果 |
| Semantic   | Fact、Key-Value、Graph     | 用户偏好、项目规范   |
| Procedural | Rule、Code、Workflow、Skill | 已验证的执行策略    |

Checkpoint 作为 Working Memory 和 Task State 的持久化机制，在这里简要解释即可，不需要另设正文小节。

**核心参考资料：** MemGPT、Generative Agents、Anthropic Context Engineering、Letta 的可编辑记忆机制。

## 记忆构造与动态管理

### 写作目标

重点不是介绍 Agent 有一个 Memory Store，而是让读者能够看懂、甚至实现一个 Memory Manager。

### Memory Item 的实际数据结构

建议先定义一个贯穿全文的 Memory Item。

```
memory_id: M001

type: semantic
content: "新建后端服务使用 Go"

scope:
  project: backend
  applicability: new_services

timestamp: 2026-12-01
version: 2
status: active

confidence: 0.95
source:
  - interaction_021

relations:
  supersedes: M000
  related_to:
    - M005
    - M009
```

这是本书用于统一教学的参考数据结构，不是某个框架的原始 Schema。

特别强调 Memory 不只有 Content 和 Embedding，还可以包含：

- 来源与证据；
- 适用范围；
- 时间有效性；
- 置信度与版本；
- 与其他记忆的关联；
- 历史使用记录。

没有这些属性，后续很难实现高质量的更新、冲突处理和经验迁移。

### Memory 的核心操作

![写入、巩固、遗忘、检索和更新组成的记忆生命周期](images/ScreenShot_2026-12-06_080732_191@2x.png)

| 操作          | 记忆状态变化           | 代表性技术          |
| ----------- | ---------------- | -------------- |
| Insert      | 增加新条目            | Mem0           |
| Update      | 修改已有条目的内容或属性     | Mem0、A-MEM     |
| Link        | 增加或修改记忆之间的关系     | A-MEM          |
| Invalidate  | 将已有事实标记为失效       | Zep / Graphiti |
| Consolidate | 将多个记忆条目提炼为新记忆    | ACE、Memora     |
| Forget      | 淘汰或删除不应继续保留的记忆   | Memory-R1      |
| Skip / NOOP | 不改变当前记忆          | Memory-R1      |
| Retrieve    | 读取相关记忆，必要时更新使用统计 | 各类 Memory 系统   |

不要把这些操作只写成概念，建议提供一个可运行的简化 Memory Manager。

```
def apply_operation(memory, operation):    op = operation["type"]    mid = operation.get("memory_id")    if op == "ADD":        memory[mid] = operation["item"]    elif op == "UPDATE":        memory[mid].update(operation["changes"])    elif op == "LINK":        memory[mid]["links"].append(            operation["target"]        )    elif op == "INVALIDATE":        memory[mid]["status"] = "inactive"    elif op == "DELETE":        memory.pop(mid, None)    elif op == "NOOP":        pass    return memory
```

然后解释真正困难的并不是实现这些 CRUD 操作，而是：

**如何根据新输入、已有记忆和任务环境，正确地选择操作及其作用对象。**

这就是后面 Memory-R1、Mem-α、MemSkill 所研究的问题。

### 真实案例一：Mem0——事实提取与冲突更新

重点介绍 Mem0 的信息提取、相关记忆检索、记忆操作判断和外部存储流程。

例如依次输入：

| 交互 | 用户信息              | 合理操作                |
| -- | ----------------- | ------------------- |
| T1 | 我们的后端使用 Python    | ADD                 |
| T2 | 新服务使用 Go          | ADD 或范围细化           |
| T3 | 所有旧服务已经迁移到 Go     | UPDATE / INVALIDATE |
| T4 | 再次说明后端使用 Go       | NOOP                |
| T5 | 有一个历史项目仍使用 Python | ADD，限定项目范围          |

这里不能将所有新信息简单理解为覆盖旧信息。

例如 T2 中“新服务使用 Go”，并不意味着旧服务已经不再使用 Python。Memory Manager 必须理解信息的适用范围。

### 真实案例二：A-MEM——动态关联与记忆结构演进

![线性历史、层次化摘要与动态图记忆的结构对照](images/ScreenShot_2026-12-06_080742_681@2x.png)

[A-MEM](https://arxiv.org/abs/2502.12110?utm_source=chatgpt.com) 的核心技术不只是向量检索，而是允许新记忆的加入触发已有记忆的关联及属性更新。

建议重点拆解：

Note Construction → Neighbor Retrieval → Link Generation → Memory Evolution。

图 4.4-5：新记忆 M6 加入后，旧记忆 M2、M3 的属性发生改变，同时增加新的记忆关联。根据 A-MEM 思想重新绘制的教学示意。

![新记忆 M6 加入后，旧记忆 M2、M3 的属性发生改变，同时增加新的记忆关联。根据 A-MEM 思想重新绘制的教学示意](images/ScreenShot_2026-12-06_093300_084@2x.png)

这一节可以直接分析节点的 Keywords、Tags、Contextual Description、Embedding 和 Links 如何随新记忆发生变化。

建议增加一个小规模 Python 图结构实验，使用 NetworkX 将 Memory Store 中的节点与边动态可视化。

### 真实案例三：Zep / Graphiti——时序记忆与事实失效

[Zep / Graphiti](https://github.com/getzep/graphiti?utm_source=chatgpt.com) 适合讲解新旧事实冲突的问题。

例如某个服务的数据库迁移过程：

图 4.4-6：时序记忆保留历史有效区间，临时测试事件不会自动覆盖当前生产环境事实。

![时序记忆保留历史有效区间，临时测试事件不会自动覆盖当前生产环境事实](images/ScreenShot_2026-12-06_093310_789@2x.png)

重点介绍 `valid_at`、`invalid_at`、`created_at` 等时间属性，以及为什么事实失效不等于物理删除。

这一部分能够解决实际 Agent 中非常常见的问题：同一条知识在不同时间可能具有不同的正确答案。

### 新增案例：Memora——如何兼顾记忆抽象与原始细节

这次重新核对最新研究时，我发现微软在 ICML 2026 发表的 **Memora: A Harmonic Memory Representation Balancing Abstraction and Specificity** 也非常值得加入。

它将丰富的记忆内容与轻量的抽象检索线索分离，试图解决原始历史过于冗长、摘要又容易丢失细节之间的矛盾。

[image](https://www.google.com/s2/favicons?domain=https://www.microsoft.com\&sz=32)

Microsoft Research

建议将它与 Context Compression 对比：

| 技术                  | 检索对象        | 原始细节           |
| ------------------- | ----------- | -------------- |
| Recursive Summary   | 历史摘要        | 可能在重复压缩中丢失     |
| Raw Chunk Retrieval | 原始文本片段      | 保留，但可能存在大量噪声   |
| Memora              | 抽象线索与丰富记忆内容 | 可通过检索机制恢复更详细信息 |

这个方向正好回应了你最开始提出的上下文压缩问题。

另外，需要注意微软的 Memora 记忆系统与 2026 年同名的 Memora 长期记忆 Benchmark 是不同研究，正文中应该使用完整论文标题避免混淆。

## 经验反思与推理学习

### 写作目标

前面解决的是如何正确记住信息，这一节开始解决：

**如何让 Agent 从历史执行轨迹中提炼能够改变未来推理行为的经验。**

建议按照 Reflexion → ExpeL → ReasoningBank → ACE 的技术脉络展开，Dynamic Cheatsheet 作为补充案例。

这里不需要讲完整的强化学习训练流程，重点是如何在模型参数不变的情况下进行运行时经验学习。

### 从执行轨迹到经验记忆

建议使用软件部署 Agent 作为贯穿案例。

图 4.4-7：通过成功与失败轨迹构造候选经验。候选经验还需要验证，不能仅凭轨迹相关性推断因果关系。

![通过成功与失败轨迹构造候选经验。候选经验还需要验证，不能仅凭轨迹相关性推断因果关系](images/ScreenShot_2026-12-06_093322_134@2x.png)

定义统一轨迹：

\\[ \tau_t= \\{(o_k,a_k,y_k)\\}\_{k=1}^{K} \\]

其中 \\(o_k\\) 为观测，\\(a_k\\) 为行动，\\(y_k\\) 为执行结果。

通过评价与反思得到候选经验：

\\[ e_t=\mathcal F(\tau_t,r_t,M_t) \\]

再根据经验的可信度、适用范围和实际效果决定是否写入记忆：

\\[ M\_{t+1}=\mathcal U(M_t,e_t) \\]

重点说明：

- 轨迹是原始记录；
- 反思是模型对轨迹的解释；
- 经验是经过筛选的可复用信息；
- 技能是进一步具有执行条件和操作流程的经验抽象。

四者不能混为一谈。

### Reflexion 与 ExpeL：经验学习的基本机制

![成功与失败轨迹经评价反思后转为可复用经验](images/ScreenShot_2026-12-06_080751_679@2x.png)

[Reflexion](https://arxiv.org/abs/2303.11366?utm_source=chatgpt.com) 重点讲语言反馈如何进入 Episodic Memory，并改善后续尝试。

[ExpeL](https://arxiv.org/abs/2308.10144?utm_source=chatgpt.com) 则重点讲跨任务经验提取，尤其是如何从成功与失败案例中归纳可迁移的规则。

这两篇作为技术基础。

### ReasoningBank：成功与失败经验的构造

![ReasoningBank 从成功与失败轨迹构建推理记忆](images/ScreenShot_2026-12-06_093335_330@2x.png)

[ReasoningBank](https://arxiv.org/abs/2509.25140?utm_source=chatgpt.com) 应该作为本小节的重点案例。

核心流程：

**Task Execution**

生成一条或多条执行轨迹

**Successful Trace**

提炼有效推理策略

**Failed Trace**

提炼错误模式与教训

**Reasoning Memory Construction**

Title · Description · Content

**ReasoningBank**

检索、构造、巩固与经验复用

**Next Task**

改变后续推理与工具调用策略

要讲清楚 ReasoningBank 的记忆究竟保存什么。

```
title: Verify operation completion

description: >
  Tool execution success does not
  guarantee task success.

content: >
  After executing an operation,
  inspect the resulting environment state.
  Verify that the expected state transition
  actually occurred before ending the task.
```

这样一条经验可以从 Web Agent 的历史任务中提炼出来，并迁移到其他工具调用任务。

进一步引入 Memory-aware Test-Time Scaling（MaTTS），分析增加探索计算如何产生更丰富的经验信号。

需要注意，更多探索轨迹并不必然产生更好的记忆，关键仍然是反馈质量、轨迹评价和经验筛选。

### ACE：从整体重写到增量记忆更新

[Agentic Context Engineering](https://arxiv.org/abs/2510.04618?utm_source=chatgpt.com) 应当重点讲三个技术问题：

1. 为什么反复进行整体摘要可能造成 Context Collapse？
2. 如何将历史经验组织为独立的记忆条目？
3. 如何通过增量更新和去重机制不断维护记忆？

图 4.4-8：整体重写可能丢失有效信息；增量更新以记忆条目为单位维护原有内容。教学示意，并不表示增量更新一定只增不减。

![整体重写可能丢失有效信息；增量更新以记忆条目为单位维护原有内容。教学示意，并不表示增量更新一定只增不减](images/ScreenShot_2026-12-06_093345_940@2x.png)

重点介绍 Generator、Reflector、Curator 三个角色，以及增量 Delta 的生成、合并和维护过程。

在这个部分可以加入一个非常有价值的仿真实验：

连续进行 100 次 Memory Update，对比整体摘要、增量更新、增量更新加证据追踪三种策略的信息保留率。

相比单纯分析输入 Token，这个实验更加贴近 Memory 的核心问题。

### Dynamic Cheatsheet：经验可以是代码和算法

[Dynamic Cheatsheet](https://github.com/suzgunmirac/dynamic-cheatsheet?utm_source=chatgpt.com) 作为本小节最后一个案例。

重点解释一个模型可以将过去任务中发现的解题策略、有效算法或代码保存下来，在后续任务中直接复用。

例如：

- 数学任务中保存通用搜索算法；
- Coding Agent 保存经过测试的调试方法；
- 视频 Agent 保存特定镜头的质量判断规则；
- 工具 Agent 保存复杂接口的正确调用顺序。

通过这个案例自然过渡到下一节的 Procedural Memory 与 Skill Learning。

## 技能抽象与经验迁移

### 写作目标

这一节要解决的是：Agent 如何从“知道应该怎么做”，进一步变成“能够复用一套经过验证的操作能力”。

经验和技能之间存在明显区别。

| 记忆形式              | 内容示例               | 使用方式   |
| ----------------- | ------------------ | ------ |
| Episodic Memory   | 上次数据库迁移失败          | 回顾历史   |
| Semantic Memory   | 生产数据库使用 PostgreSQL | 获取事实   |
| Experience Memory | 迁移前需要验证回滚条件        | 改变决策   |
| Procedural Memory | 数据库安全迁移流程          | 复用操作步骤 |
| Executable Skill  | 可运行的迁移检查脚本与验证器     | 执行具体操作 |

这一部分应该重点关注 Procedural Memory 如何形成，而不是再次介绍 Skill 的定义和调用协议。

### 从多次执行轨迹中抽象技能

图 4.4-9：多条任务轨迹经过抽象与验证，形成可复用的 Procedural Memory。

![多条任务轨迹经过抽象与验证，形成可复用的 Procedural Memory](images/ScreenShot_2026-12-06_093359_737@2x.png)

统一定义技能：

\\[ S_j=\mathcal A(\tau_1,\tau_2,\ldots,\tau_n) \\]

进一步定义：

\\[ S_j=(g_j,p_j,f_j,v_j,E_j) \\]

其中 \\(g_j\\) 是技能目标，\\(p_j\\) 是前置条件，\\(f_j\\) 是执行过程，\\(v_j\\) 是验证机制，\\(E_j\\) 是支持该技能的历史证据。

这样就能够从数学、数据结构和执行机制三个维度解释 Skill Memory。

### Voyager：从环境交互中构建可执行技能

[Voyager](https://arxiv.org/abs/2305.16291?utm_source=chatgpt.com) 虽然是 2023 年的研究，但仍然值得保留，因为它提供了非常直观的技能学习机制。

Agent 在 Minecraft 环境中不断探索，从简单任务逐步扩展到更复杂的任务，并将成功完成任务的代码保存至 Skill Library。

建议重点分析以下机制：

- 根据当前环境状态选择新的探索任务。
- 生成可以执行的代码。
- 通过环境反馈反复修正代码。
- 将通过验证的代码保存为技能。
- 在未来任务中检索并组合已有技能。

图 4.4-10：基础技能可以被检索和组合，支持更复杂的任务。根据 Voyager 技能组合思想构造的示意图，不是原论文的技能依赖图。

![基础技能可以被检索和组合，支持更复杂的任务。根据 Voyager 技能组合思想构造的示意图，不是原论文的技能依赖图](images/ScreenShot_2026-12-06_093411_354@2x.png)

同时引入 [Agent Workflow Memory](https://arxiv.org/abs/2409.07429?utm_source=chatgpt.com)，将技能抽象从具身环境拓展到通用 Web Agent 与工作流执行。

### Zep Agent Skills：生产环境中的经验技能化

2026 年 11 月 1 日发布的预印本 [Learning by Doing: Autonomously Compiling and Curating Agent Skills from Verified Traces](https://arxiv.org/abs/2611.01386?utm_source=chatgpt.com)，是目前非常适合本书的工程案例。其对应产品于 11 月 5 日发布，重点是将经过验证的 Agent 执行轨迹转化为可维护的技能。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

建议详细拆解五个阶段。

**Capture**

轨迹采集

保存任务目标、工具调用、动作与实际结果

**Compile**

技能编译

将成功轨迹抽象为可复用的操作流程

**Curate**

技能整理

比较新旧技能，识别重复、冲突与改进

**Admit**

技能准入

根据证据、验证结果及审核策略决定是否发布

**Serve**

技能服务

在新的任务中检索并使用适用技能

图 4.4-11：从实际执行轨迹到生产环境技能库的生命周期。

这一案例尤其需要介绍技能的版本管理、证据追踪、准入和淘汰，而不是仅仅展示如何自动生成一个 SKILL.md 文件。

例如：

```
skill_id: safe_database_migration
version: 2

preconditions:
  - production_environment
  - human_approval_received
  - backup_verified

procedure:
  - inspect_schema
  - validate_rollback
  - execute_migration
  - verify_service_health

evidence:
  - trace_001
  - trace_008
  - trace_015

supersedes: version_1
status: active
```

建议配套展示技能库随任务执行发生变化的过程。

图 4.4-12：技能库的新增、更新、版本演进与退休过程。

![技能库的新增、更新、版本演进与退休过程](images/ScreenShot_2026-12-06_093429_424@2x.png)

需要明确，这种 Teacher-Executor 技能复用不等于第三章的知识蒸馏。前者主要通过外部程序性记忆传递能力，后者通常通过训练改变学生模型参数。

## 自适应记忆与持续演进

### 写作目标

这是本节最前沿的部分，也是区别于普通 Agent Memory 教程的关键。

前面介绍的 Memory Manager 大多依赖人为定义的操作规则、Prompt 和固定流程。

那么，Memory Manager 能不能自己学习：

- 哪些信息值得记忆？
- 哪些记忆应该合并？
- 什么时候应该选择 NOOP？
- 哪些旧经验已经不再适用？
- 当前记忆操作集合是否需要扩展？

建议将其组织为三个技术阶段。

图 4.4-13：从人工设计记忆规则，到学习记忆控制策略，再到记忆管理技能的持续演进。

![从人工设计记忆规则，到学习记忆控制策略，再到记忆管理技能的持续演进](images/ScreenShot_2026-12-06_093438_285@2x.png)

### Memory-R1：学习记忆操作策略

[Memory-R1](https://arxiv.org/abs/2508.19828?utm_source=chatgpt.com) 将记忆管理和记忆使用划分为 Memory Manager 与 Answer Agent 两个部分，通过结果反馈学习 ADD、UPDATE、DELETE、NOOP 等结构化操作。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

这里重点介绍它的状态、动作和反馈机制，而不是重新讲强化学习算法。

| 元素         | 对应记忆系统                 |
| ---------- | ---------------------- |
| State      | 当前输入与已有 Memory         |
| Action     | ADD、UPDATE、DELETE、NOOP |
| Transition | Memory Store 状态变化      |
| Reward     | 后续任务或问答结果              |
| Policy     | Memory Manager         |

例如：

```
Existing Memory:
M01: User prefers short responses.

New Observation:
User requests a detailed technical report.

Candidate Operations:
A. ADD new long-term preference
B. UPDATE M01
C. DELETE M01
D. NOOP
```

合理的操作可能是 NOOP，因为一次要求详细报告不一定代表用户的长期偏好发生了改变。

这个例子非常适合说明为什么 Memory Management 本质上也是一个决策问题。

### Mem-α：学习如何构造高质量记忆

[Mem-α](https://arxiv.org/abs/2509.25911?utm_source=chatgpt.com) 进一步通过下游问答结果评价 Memory Construction，让模型学习如何处理连续输入、提取信息及更新不同类型的记忆。

其论文报告在最大 30K Token 的训练序列上学习后，可以泛化到超过 400K Token 的测试序列。这里指的是借助记忆机制处理的累计信息长度，不是原生上下文窗口直接扩展到 400K。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

建议重点分析优化目标：

\\[ \max\_\phi \mathbb E\left[ Q\_{\mathrm{task}}(M_T) -\lambda C\_{\mathrm{memory}} \right] \\]

这是本书统一的教学抽象，并非 Mem-α 原论文的完整奖励公式。

核心问题是：不能仅根据摘要是否简洁评价 Memory 的好坏，而应该根据最终任务能否正确使用记忆来评价它。

### MemSkill：记忆管理技能本身的演进

[MemSkill](https://arxiv.org/abs/2602.02474?utm_source=chatgpt.com) 于 2026 年 2 月发布，其研究对象进一步从固定记忆操作转向可学习、可演进的记忆管理技能。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

图 4.4-14：MemSkill 的 Controller、Executor、Designer 与技能库演进机制。

![MemSkill 的 Controller、Executor、Designer 与技能库演进机制](images/ScreenShot_2026-12-06_093450_234@2x.png)

需要重点区分两种学习对象：

| 学习对象         | 内容             |
| ------------ | -------------- |
| Task Skill   | Agent 如何完成具体任务 |
| Memory Skill | Agent 如何管理已有记忆 |

例如，Agent 发现自己经常把用户的临时需求错误地保存为长期偏好，就可以形成一种新的记忆管理技能：

```
memory_skill: detect_temporary_intent

trigger:
  - one_time_request
  - temporary_preference
  - time_limited_plan

operations:
  - detect_temporal_scope
  - classify_information_type
  - store_as_episodic_if_needed
  - avoid_unverified_preference_update
```

这里真正值得强调的是，Agent 不仅积累任务经验，还可以积累如何管理任务经验的方法。

### 多模态记忆：以 M3-Agent 为核心案例

![文本、视觉和行动经验的通用多模态记忆表示](images/ScreenShot_2026-12-06_080813_510@2x.png)

这次我建议补充一篇此前规划中缺少的重要论文：

[Seeing, Listening, Remembering, and Reasoning: A Multimodal Agent with Long-Term Memory（M3-Agent，ICLR 2026）](https://arxiv.org/abs/2508.09736?utm_source=chatgpt.com)。

M3-Agent 在线处理视频与音频流，构造 Episodic Memory 和 Semantic Memory，并通过长期记忆支持后续多模态推理。它还提供了相应的开源实现和 M3-Bench 评估数据。

[image](https://www.google.com/s2/favicons?domain=https://m3-agent.github.io\&sz=32)

m3-agent.github.io+2

这篇论文对于《大模型系统》非常重要，因为它将 Agent Memory 从纯文本历史拓展到了连续环境观测。

图 4.4-15：多模态 Agent 从连续的视频与音频观测中构建事件记忆和语义记忆。

![多模态 Agent 从连续的视频与音频观测中构建事件记忆和语义记忆](images/ScreenShot_2026-12-06_093501_108@2x.png)

建议进一步扩展到以下应用，但不需要逐个展开成独立论文介绍。

| 模型或系统           | Memory 内容      | 如何影响未来任务       |
| --------------- | -------------- | -------------- |
| 视频编辑 Agent      | 镜头特征、编辑动作、用户反馈 | 调整后续构图、节奏和编辑策略 |
| Diffusion Agent | 参考图像、生成配置、编辑轨迹 | 选择生成条件和编辑策略    |
| 语音 Agent        | 音频事件、交互历史、发音反馈 | 改善后续语音交互       |
| 世界模型 Agent      | 环境观测、动作与状态转移   | 修正环境预测及行动选择    |
| 具身 Agent        | 空间关系、操作轨迹、技能   | 复用操作经验         |

2026 年 10 月发布的综述 [Seeing, Maintaining, and Learning: The Evolution of Multimodal Agent Memory](https://arxiv.org/abs/2610.19366?utm_source=chatgpt.com)，也可以作为这一部分的前沿参考资料。它从静态记忆、动态管理和自进化管理等角度讨论多模态记忆。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

## 记忆系统仿真与性能分析

### 仿真的整体设计

这次建议不再将仿真局限于 Memory Token、存储空间和检索延迟。

应当建立一套统一的、能够持续接收事件并修改内部状态的 **Agent Memory Simulator**。

仿真分成三个层次：

| 层次    | 仿真对象           | 实现方式                |
| ----- | -------------- | ------------------- |
| 数据结构层 | 记忆条目、属性、关系、版本  | Python、NetworkX     |
| 算法策略层 | 写入、更新、巩固、遗忘    | 可执行的 Memory Manager |
| 系统性能层 | Token、访存、计算、延迟 | 分析模型与运行统计           |

涉及真实模型能力的任务成功率、推理质量、经验迁移效果，需要实际模型实验，或者明确标注为假设性仿真。

不能直接编造一条不断上升的成功率曲线来证明 Memory 的有效性。

### 仿真实验一：Context Compression 与 Memory 架构

**核心问题：** 如何在有限上下文窗口中处理持续增长的历史信息？

设定每轮任务产生 2,048 Token 历史记录，比较：

- Full History；
- Sliding Window；
- Recursive Summary；
- Hierarchical Memory。

#### Memory 输入开销仿真

![四种记忆架构的输入 Token 开销随历史任务数量变化](images/ScreenShot_2026-12-06_080823_705@2x.png)

每轮新增历史 Token

**2,048**

累计任务轮数

**100**

层次化记忆固定读取预算

4K8K16K

Full History

Sliding Window

Recursive Summary

Hierarchical Memory

完整历史输入

**204,800**

Token

层次化记忆输入

**8,192**

Token · 减少 96.0%

计算模型：滑动窗口保留最近 8 轮；摘要采用假设的对数增长函数；层次化记忆限制单次检索预算。不包含当前任务本身的 Token。

同时增加累计 Prefill Token、外部记忆容量和摘要计算开销曲线，避免只展示单次模型输入。

### 仿真实验二：Memory Mutation 与动态结构变化

**核心问题：** Agent 如何真正修改 Memory？

建议构造 500—1,000 条带时间戳的事件序列，其中包含新增事实、重复事实、事实修改、临时事件、冲突信息和明确删除请求。

下面是一个可以用于正文的交互式结构演示。

#### Memory Mutation Simulator

事件处理进度

1 / 5

Current Event

**初始记忆：后端使用 Python，数据库使用 MySQL**

Memory Store

M01

后端使用 Python

ACTIVE

M02

数据库使用 MySQL

ACTIVE

有效记忆

**2**

失效记忆

**0**

总条目

**2**

上一事件下一事件

预定义事件与状态转移演示，用于说明记忆更新逻辑，不是 Mem0 或 Graphiti 的实际运行结果。

正文中应该进一步比较四种真实可实现的更新策略：

| 策略                    | 实现逻辑         |
| --------------------- | ------------ |
| Append-only           | 所有事件直接新增     |
| Last-write-wins       | 同类事实由最新记录覆盖  |
| Scope-aware Update    | 根据适用范围判断是否覆盖 |
| Temporal Graph Update | 保留时间有效性和历史关系 |

建议生成的仿真图包括记忆节点增长曲线、有效记忆比例、错误覆盖率、过时信息召回率，以及不同时间点的 Memory Graph 快照。

这一组实验应该作为全文最重要的可视化实验之一。

### 仿真实验三：记忆更新与 Context Collapse

**核心问题：** 多次摘要和记忆重写后，原始知识是否逐渐丢失？

采用可解释的数学模型：每次整体摘要独立保留每条有效事实的概率为 \\(p\\)，且不考虑已经丢失的信息被重新找回。

则经过 \\(n\\) 次重写后：

\\[ R(n)=p^n \\]

#### 重复记忆重写的信息保留率

单次重写保留率

**98%**

整体重写

理想无损增量更新上界

重写 10 次后

**81.7%**

期望保留率

重写 50 次后

**36.4%**

期望保留率

重写 100 次后

**13.3%**

期望保留率

基于独立信息丢失假设的数学示例，不是 ACE 的实测结果；真实增量更新同样可能出现删除、冲突和信息损失。

这个实验具有很好的教学价值。例如，每次摘要即使保留 98% 的原始事实，连续 100 次重写后，在该假设下期望保留率也只有约 13.3%。

随后可以使用真实模型对同一组事实进行重复摘要和增量更新，检验数学模型与真实行为之间的差异。

### 仿真实验四：经验学习与技能复用

**核心问题：** 在固定基础模型权重时，Agent 能否通过历史经验减少重复探索？

建议采用可控的任务环境，而不是人为设定成功率。

例如构造一个简化的软件部署环境，包含：

- 10 种任务类型；
- 20 种基础工具；
- 多种执行依赖与前置条件；
- 可以自动验证的任务完成状态；
- 动态变化的工具版本和环境约束。

设置四组实验。

| 实验组 | Memory 机制                         |
| --- | --------------------------------- |
| A   | No Memory                         |
| B   | Raw Trajectory Memory             |
| C   | Reflection & Reasoning Memory     |
| D   | Procedural Memory & Skill Library |

绘制的核心曲线包括累计任务数量与成功率、平均执行步骤、重复错误次数、技能复用率和单位任务 Token 消耗。

#### 经验学习曲线的预期形态

假设性实验设计示意，非实测数据

No MemoryRaw TrajectoryReasoning MemorySkill Library

0%25%50%75%100%0255075100

同时展示技能库结构随任务数量发生的变化，例如某类任务的多条经验逐渐被归纳为一个参数化技能。

要注意，上面曲线只是预期研究问题的可视化，并不能提前假定 Skill Library 一定优于 Reasoning Memory。

真实仿真应通过明确的状态转移规则或实际模型执行产生结果。

### 仿真实验五：环境变化与负向经验迁移

这是我认为不能缺少的一组实验。

在第 100 个任务时改变环境规则，例如：

- 工具接口发生改变；
- 用户偏好发生变化；
- 原本可执行的操作需要人工审批；
- 旧任务的成功策略不再成立。

观察不同 Memory Manager 如何识别、修正和淘汰旧经验。

#### 任务环境变化后的记忆适应过程

假设性趋势示意

无记忆

静态经验库

自适应经验库

建议重点测量以下指标：

\\[ G\_{\mathrm{transfer}} =Q\_{\mathrm{memory}}-Q\_{\mathrm{baseline}} \\]

\\[ L\_{\mathrm{negative}} =\max(0,Q\_{\mathrm{baseline}}-Q\_{\mathrm{memory}}) \\]

再加入环境变化后的恢复任务数、过时技能使用率、错误记忆失效率等。

这里可以引入 [From Recall to Forgetting](https://arxiv.org/abs/2604.20006?utm_source=chatgpt.com) 提出的 Memora Benchmark，它专门关注长期记忆修改和遗忘能力，而不仅仅是历史事实召回。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

### 仿真实验六：记忆收益与系统成本

最后回到《大模型系统》的统一计算视角。

总任务成本：

\\[ C\_{\mathrm{task}}= \sum\_{i=1}^{N\_{\mathrm{call}}} (C\_{\mathrm{prefill}}^{(i)} +C\_{\mathrm{decode}}^{(i)}) +C\_{\mathrm{memory}} +C\_{\mathrm{tool}} \\]

其中：

\\[ C\_{\mathrm{memory}}= C\_{\mathrm{retrieve}} +C\_{\mathrm{write}} +C\_{\mathrm{reflect}} +C\_{\mathrm{consolidate}} \\]

最终评价指标采用单位成功任务成本：

![任务成功率与归一化成本的教学 Pareto 图](images/ScreenShot_2026-12-06_080921_491@2x.png)

\\[ C\_{\mathrm{success}}= \frac{\sum\_{i=1}^{N}C_i} {\sum\_{i=1}^{N}\mathbb 1[\mathrm{success}\_i]} \\]

#### 不同 Memory 架构的任务成本分解

归一化成本示意，非真实模型性能

无记忆

**85**

20

35

30

历史记忆

**82**

27

26

23

经验记忆

**62**

18

17

16

技能记忆

**46**

12

11

10

检索

Prefill

Decode

工具执行

记忆更新

特别需要讨论 Memory Manager 是否需要调用额外的大模型进行反思、更新和技能验证。

Memory 可能降低未来任务的成本，却增加当前任务或后台处理的成本。因此应同时绘制累计成本曲线和 Memory 投资回收点。

#### 记忆学习的成本回收点

教学模型：构建初始记忆需要 200 单位成本；普通任务成本为 10，记忆增强任务成本为 6。

无记忆累计成本记忆增强累计成本

030060090012000255075100

在该假设下，记忆构建成本在第 50 个任务达到盈亏平衡。

这个成本回收模型很适合体现 Agent Memory 在持续运行场景中的系统价值。

## 贯穿模型与贯穿案例设计

### LLMSys 贯穿模型

沿用全书统一的 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE。

| 配置                | LLMSys-50B   | LLMSys-500B-A40 |
| ----------------- | ------------ | --------------- |
| 总参数               | 50B          | 500B            |
| 激活参数              | 50B          | 40B             |
| 基础模型权重            | 固定           | 固定              |
| Memory Controller | 可独立配置        | 可独立配置           |
| 单次 Memory Budget  | 1K—32K       | 1K—32K          |
| 跨任务累计历史           | 10K—1M Token | 10K—1M Token    |
| 记忆操作              | 相同           | 相同              |
| 任务环境              | 相同           | 相同              |

建议进一步比较三种 Memory Manager 部署方式。

![主模型、独立 Memory Manager 与分层 Controller 的架构对照](images/ScreenShot_2026-12-06_093529_344@2x.png)

**架构 A：主模型管理记忆**

50B / 500B-A40

任务执行 + Memory 管理

Shared Memory Store

架构简单，但记忆更新也需要调用主模型。

**架构 B：独立轻量 Memory Manager**

50B / 500B-A40

任务执行

1B—8B

记忆提取与更新

Shared Memory Store

降低记忆管理开销，但需要评价小模型的记忆质量。

**架构 C：分层记忆管理**

主模型

执行与复杂反思

轻量 Controller

日常记忆操作

规则与验证器

冲突检查和准入

Shared Memory Store

将高频操作与复杂经验提炼解耦。

这部分可以分析任务执行模型与记忆管理模型之间的计算资源分配，形成第四章与后续推理系统章节的关联。

不过，50B Dense 和 500B-A40 MoE 是全书的教学贯穿模型。当前并没有可直接用于这些实验的真实模型权重，因此可以计算分析理论成本，但不能声称已经获得对应的实际任务成功率或端到端延迟。

### 贯穿任务案例

建议使用一个主案例和一个多模态扩展案例，而不是每介绍一种论文就更换一种业务场景。

| 案例            | 主要作用                                                   |
| ------------- | ------------------------------------------------------ |
| 软件工程与部署 Agent | 贯穿 Memory Write、Update、Reflection、Skill Learning 和环境变化 |
| 多模态视频编辑 Agent | 展示视觉记忆、编辑轨迹、用户偏好和多模态经验学习                               |

主案例在六个正文小节中的演进关系如下：

| 正文小节  | 贯穿案例的变化                 |
| ----- | ----------------------- |
| 记忆架构  | Agent 建立初始 Memory Store |
| 记忆构造  | 记忆新增、修改、关联与失效           |
| 经验反思  | 从部署失败中提炼经验              |
| 技能抽象  | 将成功部署过程转为可复用 Skill      |
| 自适应记忆 | 调整记忆管理策略与技能版本           |
| 仿真分析  | 环境变化、经验迁移、质量与成本比较       |

这样能够保证整篇文章具有连续的技术逻辑。

## 参考文献与技术资料规划

建议 reference.md 围绕六个正文小节分别组织，不再简单堆积 Memory 相关论文。

P0 表示需要深入阅读原始论文、算法、架构与实验；P1 表示用于补充技术演进和工程实现。

| 参考资料                                                                                                                                                                | 时间        | 优先级 | 主要用途                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | --- | ---------------------- |
| [Generative Agents](https://arxiv.org/abs/2304.03442?utm_source=chatgpt.com)                                                                                        | 2023      | P1  | Memory Stream          |
| [MemGPT](https://arxiv.org/abs/2310.08560?utm_source=chatgpt.com)                                                                                                   | 2023      | P0  | 层次化记忆与运行机制             |
| [Letta](https://docs.letta.com/?utm_source=chatgpt.com)                                                                                                             | 工程资料      | P1  | 可编辑记忆实现                |
| [Anthropic Context Engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents?utm_source=chatgpt.com)                           | 2025      | P1  | 上下文压缩与管理               |
| [Mem0](https://arxiv.org/abs/2504.19413?utm_source=chatgpt.com)                                                                                                     | 2025      | P0  | 事实提取与记忆更新              |
| [A-MEM](https://arxiv.org/abs/2502.12110?utm_source=chatgpt.com)                                                                                                    | 2025      | P0  | 动态关联与记忆演进              |
| [Zep](https://arxiv.org/abs/2501.13956?utm_source=chatgpt.com)                                                                                                      | 2025      | P0  | 时序知识图谱                 |
| [Memora：微软研究院](https://www.microsoft.com/en-us/research/blog/memora-a-harmonic-memory-representation-balancing-abstraction-and-specificity/?utm_source=chatgpt.com) | 2026      | P1  | 抽象与原始细节兼顾              |
| [Reflexion](https://arxiv.org/abs/2303.11366?utm_source=chatgpt.com)                                                                                                | 2023      | P1  | 自然语言反思                 |
| [ExpeL](https://arxiv.org/abs/2308.10144?utm_source=chatgpt.com)                                                                                                    | 2023      | P1  | 跨任务经验提炼                |
| [ReasoningBank](https://arxiv.org/abs/2509.25140?utm_source=chatgpt.com)                                                                                            | 2025—2026 | P0  | 推理经验与 MaTTS            |
| [ACE](https://arxiv.org/abs/2510.04618?utm_source=chatgpt.com)                                                                                                      | 2025—2026 | P0  | 增量更新与 Context Collapse |
| [Dynamic Cheatsheet](https://github.com/suzgunmirac/dynamic-cheatsheet?utm_source=chatgpt.com)                                                                      | 2025—2026 | P1  | 代码与推理策略记忆              |
| [Voyager](https://arxiv.org/abs/2305.16291?utm_source=chatgpt.com)                                                                                                  | 2023      | P0  | 可执行技能库                 |
| [Agent Workflow Memory](https://arxiv.org/abs/2409.07429?utm_source=chatgpt.com)                                                                                    | 2024      | P1  | 工作流经验抽象                |
| [Zep Agent Skills](https://arxiv.org/abs/2611.01386?utm_source=chatgpt.com)                                                                                         | 2026.11   | P0  | 技能构造、验证与维护             |
| [Memory-R1](https://arxiv.org/abs/2508.19828?utm_source=chatgpt.com)                                                                                                | 2025—2026 | P0  | 学习记忆管理策略               |
| [Mem-α](https://arxiv.org/abs/2509.25911?utm_source=chatgpt.com)                                                                                                    | 2025      | P0  | 学习记忆构造                 |
| [MemSkill](https://arxiv.org/abs/2602.02474?utm_source=chatgpt.com)                                                                                                 | 2026      | P0  | 记忆管理技能演进               |
| [M3-Agent](https://arxiv.org/abs/2508.09736?utm_source=chatgpt.com)                                                                                                 | 2025—2026 | P0  | 多模态长期记忆                |
| [Multimodal Agent Memory Survey](https://arxiv.org/abs/2610.19366?utm_source=chatgpt.com)                                                                           | 2026.10   | P1  | 多模态记忆发展趋势              |
| [From Recall to Forgetting](https://arxiv.org/abs/2604.20006?utm_source=chatgpt.com)                                                                                | 2026      | P0  | 记忆更新与遗忘评价              |
| [LongMemEval](https://arxiv.org/abs/2410.10813?utm_source=chatgpt.com)                                                                                              | 2024      | P1  | 长期记忆评估                 |
| [MemoryAgentBench](https://arxiv.org/abs/2507.05257?utm_source=chatgpt.com)                                                                                         | 2025      | P1  | Agent 记忆综合评价           |

其中建议深入拆解的核心方法控制在十个左右：

**MemGPT、Mem0、A-MEM、Graphiti、ReasoningBank、ACE、Zep Agent Skills、Memory-R1、MemSkill、M3-Agent。**

其余研究根据正文需要补充，不必每篇论文都占据独立段落。

## 图片与可视化规划

建议最终形成约 20 张核心图片，分散到正文各小节。

| 编号     | 图片内容                     | 类型        |
| ------ | ------------------------ | --------- |
| Fig.01 | Agent Memory 技术演进        | 技术演进图     |
| Fig.02 | 参数学习与非参数经验学习             | 原理对比图     |
| Fig.03 | 五种 Memory 使用架构           | 结构对比图     |
| Fig.04 | Agent Memory Runtime     | 系统架构图     |
| Fig.05 | Memory Item 的生命周期        | 状态转移图     |
| Fig.06 | A-MEM 动态图结构              | 前后结构变化图   |
| Fig.07 | Zep 时序记忆与事实失效            | 时间轴与关系图   |
| Fig.08 | 原始记忆与抽象检索线索              | 数据结构图     |
| Fig.09 | 成功、失败轨迹到经验               | 数据流图      |
| Fig.10 | ACE 整体重写与增量更新            | 结构对比图     |
| Fig.11 | ReasoningBank 与 MaTTS    | 经验学习闭环    |
| Fig.12 | 从历史轨迹到可执行技能              | 算法流程图     |
| Fig.13 | Skill Library 版本演进       | 动态结构图     |
| Fig.14 | Memory-R1、Mem-α、MemSkill | 架构对比图     |
| Fig.15 | 多模态长期记忆                  | 模型架构图     |
| Fig.16 | Memory Token 与历史增长       | 仿真曲线      |
| Fig.17 | Memory Graph 动态演进        | 仿真结构快照    |
| Fig.18 | 重写次数与信息保留率               | 数学曲线      |
| Fig.19 | 经验学习与负向迁移                | 学习曲线      |
| Fig.20 | Memory 收益与系统成本           | 成本分解与累计曲线 |

所有架构图使用白色或透明背景，以数据流、模块关系和结构变化为主，尽量减少装饰性图标。

所有定量仿真图建议通过 Python 生成。动态记忆结构使用 NetworkX，统计曲线使用 Matplotlib，必要时使用 Graphviz 生成技能依赖结构。仿真脚本、输入事件和结果数据均应可复现。

## 最终建议锁定的 PLAN

下面这份可以直接作为 4.4 的新版 PLAN，后续据此组织 reference.md、main.md 和 images。

**大纲范围**　Agent Memory 架构、记忆表示与运行机制；Memory Construction、Write、Retrieve、Update、Link、Invalidate、Consolidate、Forget；历史轨迹评价、经验反思、Reasoning Memory、增量经验更新；Procedural Memory、技能抽象、技能验证与经验迁移；学习式 Memory Manager、Adaptive Memory、Memory Skill Evolution；多模态长期记忆、记忆一致性与系统成本分析。

**核心技术问题**　在基础模型参数保持不变或相对稳定的条件下，Agent 如何构造、操作和持续演进外部记忆，从历史成功与失败轨迹中提炼经验，将经验转化为可复用技能，并学习更有效的记忆管理策略，实现跨任务的能力积累与持续适应。

**技术演进主线**　Context Compression → Persistent Memory → Dynamic Memory → Experiential Learning → Procedural Memory → Adaptive Memory。

**贯穿模型写作切入点**　基于 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，保持基础模型权重固定，构建独立 Memory Runtime。比较主模型管理记忆、轻量 Memory Manager 与分层 Memory Controller 等架构。以软件部署 Agent 为主案例、多模态视频编辑 Agent 为扩展案例，展示记忆的构造、增删改查、动态关联、经验反思、技能抽象、版本演进和环境适应。分析 Memory Token、记忆质量、重复推理、工具调用、存储读写、计算开销与单位成功任务成本。

### 记忆架构与运行机制

- 从 Full Context、Context Compression 到 Persistent Memory
- Stateless Model 与 Stateful Agent
- Parametric Memory 与 Non-parametric Memory
- Working、Episodic、Semantic、Procedural Memory
- Memory Store、Memory Manager、Memory Controller、Memory Retriever
- Agent Memory Runtime 与统一数学框架
- Task State 与 Checkpoint 的概念边界
- MemGPT、Generative Agents、Letta

**写作重点**　通过真实数据流、模型调用和记忆状态说明 Agent Memory 如何运行，避免以人类记忆分类作为主要叙事结构。

### 记忆构造与动态管理

- Memory Item 的数据结构、来源、证据与适用范围
- 选择性记忆写入与事实提取
- ADD、UPDATE、DELETE、NOOP
- Memory Link 与动态关联
- Temporal Memory 与 Fact Invalidation
- Memory Consolidation、Abstraction 与 Forgetting
- 记忆检索与原始细节恢复
- 记忆冲突、时间有效性、记忆污染与隐私
- Mem0、A-MEM、Zep / Graphiti、Memora

**写作重点**　完整展示记忆条目如何新增、修改、关联、合并、失效和淘汰。给出真实系统接口、简化实现代码和 Memory Graph 动态结构变化。

### 经验反思与推理学习

- Execution Trace 与 Outcome Evaluation
- Reflection-based Learning
- 成功与失败经验的提炼
- Cross-task Experiential Learning
- Reasoning Memory 与 ReasoningBank
- Memory-aware Test-Time Scaling
- ACE 与 Incremental Delta Update
- Context Collapse 与信息保留
- Dynamic Cheatsheet 与算法经验记忆
- Reflexion、ExpeL、ReasoningBank、ACE

**写作重点**　从具体执行轨迹出发，展示原始历史如何形成可复用的行动策略，以及这些策略如何改变后续推理过程。

### 技能抽象与经验迁移

- Episodic-to-Procedural Memory
- Skill Abstraction 与参数化技能
- 从成功轨迹构造可执行 Skill
- 技能验证、证据追踪与准入
- Skill Library 与技能组合
- 技能版本管理、退休与回滚
- 经验复用、跨任务迁移与负向迁移
- Voyager、Agent Workflow Memory、Zep Agent Skills

**写作重点**　分析经验如何转化为可验证、可执行、可维护的能力，不重复工具调用协议和 Skill 文件规范。

### 自适应记忆与持续演进

- Rule-based Memory Manager
- Learned Memory Controller
- Memory-R1 与记忆操作策略学习
- Mem-α 与下游任务驱动的记忆构造
- MemSkill 与 Memory Skill Evolution
- Task Skill 与 Memory Skill 的区别
- 记忆管理模型与执行模型解耦
- 多模态长期记忆与 M3-Agent
- 视频、语音、Diffusion 和世界模型 Agent 的经验表示
- 个性化适应与记忆管理策略演进

**写作重点**　介绍记忆系统如何从固定规则演进到学习式控制器，以及记忆管理技能本身如何持续变化。强化学习训练算法引用第三章，不重复展开。

### 记忆系统仿真与性能分析

- Agent Memory Simulator 与统一事件序列
- 历史增长、Context Compression 与 Memory Token 成本
- Memory Mutation：记忆状态转移与动态图结构
- Memory Evolution：整体重写与增量更新的信息保留
- Experience Learning：经验积累与重复探索
- Skill Learning：技能生成、复用与版本变化
- Distribution Shift：旧记忆失效与负向经验迁移
- Memory Quality、Consistency 与 Forgetting
- Memory Manager 部署方式与计算成本
- 单位成功任务成本、累计成本与 Pareto Frontier

**仿真要求**　提供可执行的 Python 仿真脚本、可复现的输入数据和计算过程。除统计表格外，重点输出记忆图结构快照、状态转移图、技能库演进图、信息保留曲线、经验学习曲线、环境变化曲线和系统成本曲线。数学仿真、合成任务实验和真实模型实验必须明确区分，不得用假设性成功率证明真实模型能力。

### 关联章节

- 第三章：后训练、Agentic RL 与持续学习
- 第四章：Agent 计算范式、任务规划、上下文工程、工具与技能、多 Agent 系统
- 8.9 Agent 存储
- 14.5 KV Cache 管理
- 15.5 Agent 执行架构
