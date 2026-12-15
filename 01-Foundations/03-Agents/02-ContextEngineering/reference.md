<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.2 Agent 知识与记忆

## 章节定位与整体设计

以技术原理为主线，结合业界实际架构、工程实践和自绘结构图讲解机制，用可复现实验分析系统开销。核心技术问题是如何将模型参数之外的知识、任务状态与历史经验转化为可访问、可更新、可验证的运行时信息，在有限上下文与计算预算下支持 Agent 完成长程任务。

整篇文章围绕三个问题展开：

- **知识从哪里来：** 模型参数知识、外部知识检索与主动获取。
- **知识怎样参与计算：** 上下文装配、压缩、换出、恢复与动态管理。
- **知识怎样持续积累：** 记忆写入、召回、更新、巩固与跨会话复用。

最终从大模型系统的角度，建立 Agent 的知识供给架构。

**大纲范围**　知识表示：Parametric Knowledge、External Knowledge、Task State、Working Context；知识获取：BM25、Embedding、Hybrid Retrieval、Reranker、Contextual Retrieval、Agentic Retrieval、Graph Retrieval；上下文工程：Context Budget、Context Packing、Compaction、Offloading、Context Isolation、Progressive Disclosure；记忆管理：Memory Write、Recall、Update、Consolidation、Dreaming、Temporal Memory；多模态知识与记忆；知识供给的系统开销与质量权衡。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为核心模型，跟踪 Agent 在长程任务中获取外部知识、组织工作上下文、维护任务状态以及形成跨会话记忆的过程。分析不同知识供给策略下的证据召回率、逻辑输入 Token 与未缓存输入 Token、Prefill 计算量、辅助模型与记忆更新开销及任务完成质量。

总览图从任务状态、外部知识和长期记忆跟踪到 Context Builder，再到模型输入、行动与观测。左侧虚线回到任务状态，说明新观测会影响下一轮装配。[运行时知识供给架构](images/knowledge-runtime.png)

**正文结构与篇幅**

| 正文目录           | 核心技术问题               | 篇幅  |
| -------------- | -------------------- | --- |
| Agent 的知识表示与管理 | 参数知识、任务状态、外部知识与记忆的分工 | 10% |
| 外部知识检索与主动获取    | 从固定 RAG 到任务驱动的动态知识访问 | 25% |
| 上下文装配与动态管理     | 有限上下文窗口中的信息选择与调度     | 25% |
| 记忆架构与生命周期      | 跨会话记忆的读写、更新与巩固       | 25% |
| 知识与记忆的系统开销     | 知识质量、计算负载与任务成本       | 12% |
| 总结与思考          | 建立完整的 Agent 知识供给认知   | 3%  |

建议正文中采用约 15～18 张图，其中业界技术文章及论文原图占约一半，自绘原理图和实验图占另一半。这是初步的篇幅控制目标，不是强制配图数量。

## Agent 的知识表示与管理

### 参数知识与非参数知识

从 4.1 的技术报告核验任务继续引入：Agent 正在整理两个模型的技术规格，其中一份报告缺少关键页面，用户此前还指定过报告的格式与参数统计口径。

虽然模型本身具备一定的知识和推理能力，但要完成这个任务，还必须知道当前工作进度、获取原始技术证据，并恢复此前确认的用户要求。

由此引出四种信息来源：

| 知识类型                 | 存储位置        | 更新机制       | 典型内容      |
| -------------------- | ----------- | ---------- | --------- |
| Parametric Knowledge | 模型权重        | 预训练与后训练    | 通用知识、基础能力 |
| Task State           | 外部状态存储      | 任务执行事件     | 进度、约束、检查点 |
| External Knowledge   | 文件、数据库、互联网  | 外部数据变化     | 技术报告、实时数据 |
| Persistent Memory    | 记忆文件、数据库、索引 | 提取、巩固、增量更新 | 偏好、事实、经验  |

配图对照模型权重中的参数知识与本轮装入 Working Context 的任务状态、外部知识和历史记忆。[参数知识与运行时知识共同参与模型计算](images/knowledge-inference.png)

这里结合 RAG 原始论文 [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) 建立参数知识与非参数知识的基本认知，但不需要花费大量篇幅介绍早期 RAG 模型。

### 工作上下文与持久化状态

OpenAI 2026 年发布的 [Building Reliable Agents with Memory and Compaction](https://developers.openai.com/cookbook/examples/agents_sdk/building_reliable_agents_memory_compaction)，提供了一套比较完整的长程证据审查实现。

其核心设计是将原始证据、任务上下文、跨任务记忆以及最终交付物分别管理，而不是将所有信息放入一个不断增长的对话序列。

将这一工程架构映射到 LLMSys 的规格表核验任务：

沿工作空间图的四个分区辨认原始证据、可恢复状态、跨任务记忆和独立交付物。[LLMSys Agent 工作空间](images/agent-workspace.png)

正文给出实际的数据组织结构：

```
workspace/
├── task_state.json
├── evidence_manifest.json
├── documents/
│   ├── report_A.pdf
│   └── report_B.pdf
├── artifacts/
│   └── comparison_table.md
└── memory/
    └── user_preferences.json
```

通过这个结构建立几个重要区别：

Context 是本次模型调用的输入，Task State 是可恢复的任务状态，Memory 是能够在未来任务中复用的信息，Artifact 是独立保存的结果，而 KV Cache 是模型推理过程中产生的计算状态。

这些机制之间不能相互替代。

## 外部知识检索与主动获取

这部分重点讲清楚知识是怎样被表示、索引、检索、筛选，并最终参与模型计算的。

### 知识索引与混合检索

直接从 Anthropic 的 Contextual Retrieval 工程架构切入。

**配图**　传统混合 RAG 检索架构。图源：Anthropic，Introducing Contextual Retrieval，2024。

[原始技术文章及架构图](https://www.anthropic.com/research/contextual-retrieval)

该架构将文档的稀疏索引与稠密向量索引结合起来，在查询阶段融合两路检索结果。这是理解现代知识检索系统的一个较好起点。

正文重点讲解：

| 检索机制                 | 实现原理                | 适用场景         |
| -------------------- | ------------------- | ------------ |
| Sparse Retrieval     | BM25、倒排索引           | 精确术语、型号、标识符  |
| Dense Retrieval      | Embedding、ANN       | 语义匹配         |
| Hybrid Retrieval     | 多路召回与排序融合           | 同时包含术语和语义的问题 |
| Structured Retrieval | SQL、Graph Traversal | 数值条件、实体关系    |
| Reranking            | 对候选结果重新计算相关性        | 精细筛选证据       |

BM25 的原理可以通过一个公式介绍：

\\[ s\_{\mathrm{BM25}}(q,d)= \sum\_{w\in q} \operatorname{IDF}(w) \frac{f(w,d)(k_1+1)} {f(w,d)+k_1(1-b+b|d|/\overline{|d|})} \\]

Dense Retrieval 则通过编码器将查询和文档映射到向量空间：

\\[ \mathbf q=f_q(Q),\qquad \mathbf d_i=f_d(D_i) \\]

\\[ s(Q,D_i)= \frac{\mathbf q^\top\mathbf d_i} {\\|\mathbf q\\|\\|\mathbf d_i\\|} \\]

不需要详细介绍向量数据库产品，也不需要展开 HNSW、IVF 等全部索引算法，但应说明 ANN 在候选召回阶段的计算作用。

### Embedding 与 Reranker 的模型结构

这一部分保留自绘模型结构图，因为需要直观解释两种模型在张量组织与计算路径上的差异，而不仅仅是检索流程。

**Bi-Encoder**

文档向量可以预计算，适用于大规模候选召回。

**Cross-Encoder**

查询与文档联合编码，具有更细粒度的交互计算。

左图在独立编码之后比较向量相似度，右图将查询和文档联合编码后计算相关性分数。[Bi-Encoder 与 Cross-Encoder 的模型计算结构](images/retrieval-encoders.png)

如果知识库中有 \\(N\\) 个文档，召回阶段得到 \\(K\\) 个候选，则 Reranker 只需要对 \\(K\\) 个查询—文档组合进行评分，而不是对整个知识库逐一进行联合编码。

然后结合 Anthropic 实际提出的 Contextual Retrieval，解释普通 Chunk 切片为何可能丢失文档背景，以及在建立索引前为 Chunk 补充上下文的作用。

**配图**　Contextual Retrieval 的上下文化索引架构，Anthropic 原图。

该方法不是简单增加查询阶段的 Prompt 长度，而是在索引构建阶段增强切片的语义完整性。

接着直接使用原技术文章的真实评测结果。

**配图**　Contextual Retrieval 与 Reranking 的检索效果，Anthropic 原始实验图。

在该技术报告的实验设置下，上下文化检索带来的相对检索失败率降幅约为 49%，进一步结合 Reranking 后约为 67%。这些结果用于解释不同检索技术的组合价值，而不是将其泛化为所有知识库和所有任务的性能提升。

### 从固定 RAG 到 Agentic Retrieval

现代 Agent 的知识获取不一定发生在任务入口，而是可能由任务执行过程中出现的知识缺口触发。

**Fixed RAG**

预先确定检索流程

**Multi-hop Retrieval**

中间证据驱动后续查询

**Agentic Retrieval**

任务状态决定检索时机、来源与粒度

依次跟踪三条检索路径，重点看中间证据如何改写下一跳查询，以及观测如何反馈到任务状态以决定后续搜索或读取。[固定 RAG、多跳检索与 Agentic Retrieval](images/retrieval-path-comparison.png)

Anthropic 的 [Effective Context Engineering for AI Agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) 将这种方式描述为 Just-in-time Context Retrieval。

其关键思想是，Agent 可以先持有文件路径、文档编号、网页链接等轻量级引用，在任务真正需要时，再使用工具将相关内容加载到上下文中。

这里使用一个具体的知识获取轨迹：

```
当前任务：核对模型 A 和模型 B 的激活参数量

1. 查询已有规格表
2. 发现参数统计口径不一致
3. 搜索模型架构与专家数量
4. 定位技术报告附录
5. 读取共享专家与路由配置
6. 更新证据清单
7. 重新完成参数量计算
```

重点不是重新介绍 ReAct，而是分析 Agent 如何识别知识缺口，并逐步缩小知识访问范围。

**技术演进观点：RAG 并没有消失，而是逐渐从固定的知识注入流水线，扩展为 Agent 可以主动调用的知识访问能力。**

### 分层知识访问与 GraphRAG

对于大规模知识库，检索粒度可以是 Chunk、完整文档、实体关系、社区摘要或者具体的证据位置。

**配图**　Microsoft GraphRAG 知识索引架构。

[Microsoft GraphRAG 官方架构与 Dataflow](https://microsoft.github.io/graphrag/index/architecture/)

GraphRAG 将文档处理、实体与关系提取、社区发现以及社区摘要组织成索引构建过程，使知识访问可以沿实体关系进行，也可以使用更高层的知识摘要。

在正文中给出一个小型实体关系案例即可：

从全章共享快照的 Orion v2 出发，沿 shared 字段、附录参数表到第 12 页。源片段标注教学证据 ID `Orion/v2/p12/shared`，并排除 v1 路径。[模型规格核验的实体、关系与证据关联](images/evidence-graph.png)

需要客观说明 GraphRAG 的局限：建图、摘要生成和持续更新均需要额外计算，对于简单文件读取和精确数值查询，并不一定比普通检索更高效。

### 多模态知识获取

这一部分不再使用泛化的多模态流程图，而是直接引入具有实际模型结构的 ColPali。

**配图**　ColPali 多模态文档检索模型结构，论文原图。

[ColPali 论文及模型架构](https://arxiv.org/abs/2407.01449)

ColPali 将文档页面作为视觉输入，利用视觉语言模型生成多向量表示，再通过 Late Interaction 计算查询与页面之间的相关性。这样能够利用表格、图片和版面结构等传统文本抽取方式可能遗漏的信息。

其匹配机制可以用 MaxSim 简化表示：

\\[ s(Q,D)= \sum\_{i=1}^{|Q|} \max\_{j\in[1,|D|]} \mathbf q_i^\top\mathbf d_j \\]

这与将整页文档压缩为单个 Embedding 向量具有不同的存储及匹配开销。

正文进一步将这一技术思想扩展到多模态 Agent：

| 知识类型    | 索引方式                 | 实际使用方式              |
| ------- | -------------------- | ------------------- |
| 文本      | Sparse / Dense Index | 加载文本证据              |
| 图片与文档页面 | Visual Embedding     | 加载原始图像              |
| 视频      | 时序特征与片段索引            | 定位并读取关键片段           |
| 音频      | 音频特征、时间戳             | 加载语音或音频证据           |
| 生成素材    | 多模态特征与元数据            | 作为 DiT、Flow 模型的生成条件 |
| 物理环境    | 状态、事件与轨迹索引           | 提供 VLA 或世界模型的历史观测   |

这里的核心是知识表示与访问，不重复第二章的多模态编码器和生成模型架构。

## 上下文装配与动态管理

这一小节应该成为连接知识检索与长期记忆的技术桥梁。

Context Engineering 不应被描述为 Prompt Engineering 的简单升级，而应该理解为**大模型运行时的工作集管理问题**。

### 上下文长度与有效信息容量

首先需要解释为什么在大模型支持越来越长上下文的情况下，Context Engineering 反而越来越重要。

直接使用 Chroma 于 2025 年发布的技术报告 [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot)。

**配图**　Chroma Impact of Distractors，固定目标证据，比较零、一个与四个干扰项。

Chroma 对 18 个大模型进行了不同任务和上下文长度下的实验，发现模型利用长上下文的能力受到干扰信息、任务类型和输入结构的影响。

这一结果说明：

模型支持 128K、256K 甚至 1M Token 的输入，并不意味着这些 Token 都能得到同样有效的利用。

建议正文在这里建立三个不同的概念：

| 概念                | 含义                     |
| ----------------- | ---------------------- |
| Context Window    | 模型能够接受的最大序列长度          |
| Effective Context | 模型在特定任务中能够可靠利用的信息范围    |
| Context Budget    | Agent 为不同信息类型分配的实际计算预算 |

不要将 Effective Context 描述为一个固定的模型规格，因为它与任务类型和输入分布有关。

### Context Builder 与计算预算

将 Agent 第 \\(t\\) 次调用模型时的上下文定义为：

\\[ X_t=\operatorname{Pack} (I,G,S_t,K_t,M_t,H_t,O_t) \\]

其中：

| 符号        | 含义        |
| --------- | --------- |
| \\(I\\)   | 系统指令与工具接口 |
| \\(G\\)   | 当前任务目标    |
| \\(S_t\\) | 当前任务状态    |
| \\(K_t\\) | 本轮检索的外部知识 |
| \\(M_t\\) | 本轮召回的长期记忆 |
| \\(H_t\\) | 必要的历史交互   |
| \\(O_t\\) | 工具返回的观察结果 |

模型的输入需要满足：

\\[ |X_t|+B\_{\mathrm{output}}\leq L\_{\max} \\]

这里将 Context Packing 抽象为一个具有容量约束的信息选择问题：

\\[ \mathcal S^\*= \arg\max\_{\mathcal S} \left[ U(\mathcal S\mid G,S_t) -\lambda R(\mathcal S) \right] \\]

\\[ \text{s.t.}\quad \sum\_{i\in\mathcal S}l_i\leq B\_{\mathrm{context}} \\]

其中 \\(U\\) 表示信息对当前任务的效用，\\(R\\) 表示冗余、过期信息和冲突信息带来的代价。

正文配合一个可交互的上下文装配实验。

**64K Context Window 动态装配**

默认装配为系统指令与工具 5K、任务状态 2K、历史交互 12K、外部知识 14K、长期记忆 2K、工具观测 8K，合计 43K 输入。加上 8K 输出预留，共占 51K，剩余 13K。正文用三个滑块改变历史、外部知识与工具观测，观察各部分的 Token 占用和剩余空间。[上下文预算交互仿真](images/agent-lab.html#budget)

这部分不需要再绘制一个独立的 Context Builder 流程图，因为文章总览图已经给出了对应结构。这里通过具体的 Token 装配变化解释模型输入如何受到预算约束。

### 上下文压缩、换出与恢复

上下文管理与操作系统的工作集管理存在一定相似性：模型只能在有限的工作空间中直接处理信息，而其可访问的外部信息可以远大于这一空间。

这里采用 MemGPT 的原始系统架构图。

**配图**　MemGPT 的分层上下文管理架构，论文原图。

[MemGPT 论文 Figure 3](https://arxiv.org/html/2310.08560#S2)

MemGPT 将模型可直接访问的上下文与外部记忆解耦，并通过显式的管理机制在不同存储层之间移动信息。虽然这一研究发表于 2023 年，但它建立的系统抽象仍然具有很强的教学价值。

随后结合 OpenAI 2026 年的 Compaction 工程实现，以及 Anthropic 的长程上下文管理实践，介绍现代 Agent 中的不同工作集管理策略。

**Sliding Window**

只保留最近的交互历史

**Extractive Compression**

抽取原始内容中的必要证据

**Abstractive Compaction**

将历史重写为紧凑的语义状态

**Offloading & Recall**

原文独立存储，保留轻量引用

逐行比较四种策略保留的内容，最后一行的 File Store 虚线表示从工作上下文中的引用回读外置原文。[上下文压缩、换出与恢复策略](images/context-strategy-comparison.png)

正文需要解释这些策略之间真正的技术区别。

| 策略                     | 信息变化      | 新增开销    | 主要风险     |
| ---------------------- | --------- | ------- | -------- |
| Sliding Window         | 删除较早历史    | 较低      | 遗忘早期约束   |
| Extractive Compression | 选择原始信息子集  | 筛选计算    | 证据遗漏     |
| Compaction             | 生成紧凑状态    | 额外模型调用  | 摘要错误     |
| Offloading             | 外置原文与引用   | 检索、I/O  | 回读延迟     |
| Latent Compression     | 压缩为内部连续表示 | 编码与模型适配 | 信息难以直接复核 |

Latent Compression 仅作为模型级路线简要介绍，与软件层的文本压缩机制区别开来。

尤其需要说明，Compaction 之后的上下文不一定能够完整恢复所有历史细节。因此，规格表核验任务中的原始数据和证据文件不能被摘要替代。

### Context Isolation 与 Progressive Disclosure

不同的子任务不需要共享全部上下文。

在模型规格核验任务中：

架构核验只需要模型参数与结构证据；性能核验主要需要硬件规格、测试条件与测量结果；最终报告生成则需要已核验的结论与引用索引。

Anthropic 的上下文工程文章将按需加载与渐进式信息发现作为长程任务的重要实践。正文进一步采用 Progressive Disclosure，将知识访问组织为三个层次：

默认加载轻量索引，按子任务加载工作上下文，需要核验时再读取完整原文和证据。[渐进式知识加载的三层工作集](images/progressive-context.png)

这里不展开 Agent Skills 的发现协议、技能生成及技能演化，也不展开多 Agent 上下文通信。它们属于第四章后续内容。

同时应明确：上下文隔离是减少信息干扰的一种机制，不等同于真正的安全与权限隔离。

## 记忆架构与生命周期

这是本节另一个技术重点。这里不应该花费大量篇幅按照人类记忆理论划分 Short-term、Long-term、Episodic 和 Semantic Memory，而是从真正的 Agent 记忆实现出发，讲解存储结构、管理机制和跨会话知识积累。

### 从会话历史到独立记忆系统

Agent 的记忆架构可以归纳为五种逐步扩展的形态。

1\. Conversation History

完整历史直接参与推理

2\. Summary Memory

通过摘要维持有限工作上下文

3\. Retrieval-based Memory

外部存储与按需召回

4\. Agent-managed Memory

主动控制记忆读写与更新

5\. Consolidated Memory

跨会话纠错、巩固与分层组织

上半图比较完整历史、摘要和外部检索，下半图沿用外部检索作为衔接，再展示控制器写入和 Dreaming 巩固。五种形态可以在同一系统中并存。正式排图可合并重叠的检索行。[记忆架构演进上半图](images/memory-evolution-1.png) · [记忆架构演进下半图](images/memory-evolution-2.png)

这张图重点表现模型与外部存储之间的结构变化。

从最初的历史消息追加，到独立的外部记忆存储，再到模型主动管理记忆，最终发展为利用额外计算对跨会话经验进行整理。

这里可以承接前面 MemGPT 的分层存储机制，但不重复介绍其论文内容。

### Memory Runtime 与记忆读写

记忆系统至少需要解决五个基本操作：Write、Recall、Update、Consolidate 和 Forget。

沿 Write 和 Recall 两条路径观察模型与 Memory Manager 的交互，再说明事件日志、记忆索引与知识图谱的分工，以及底部作用域、来源、版本、有效期和权限的约束。[LLMSys Memory Runtime](images/memory-runtime.png)

Memory Manager 可以由模型通过工具调用控制，也可以由独立的小模型、规则引擎和后台处理任务共同实现，不一定需要额外部署自主 Agent。

正文给出统一的记忆数据结构：

```
{
  "memory_id": "mem_001",
  "type": "semantic",
  "subject": "user",
  "predicate": "preferred_table_language",
  "value": "Chinese",
  "scope": "internal_report",
  "source": "session_018",
  "valid_from": "2026-12-10",
  "valid_to": null,
  "version": 2,
  "status": "active"
}
```

这套数据结构是 LLMSys 的教学实现，并非某个商业产品的内部接口。

| 记忆操作        | 实现逻辑             |
| ----------- | ---------------- |
| Write       | 提取候选记忆，验证来源与作用域  |
| Recall      | 检索相关记忆，过滤失效记录    |
| Update      | 修正旧记忆或创建新版本      |
| Consolidate | 去重、合并、提炼、纠错      |
| Forget      | 使记忆失效或按要求删除内容及索引 |

记忆召回可以采用多维评分机制：

\\[ s(m,q)= \alpha s\_{\mathrm{semantic}}(m,q) +\beta s\_{\mathrm{recency}}(m) +\gamma s\_{\mathrm{importance}}(m) \\]

但时间有效性、作用域和访问权限应该作为召回前的过滤条件，而不是简单加入相似度评分。

这部分还需要讲解 Memory Write 的选择性：并非每一次交互都值得形成长期记忆，也不是每一条由模型总结出来的信息都值得信任。

### Dreaming 与跨会话记忆巩固

这里直接采用 Anthropic 于 2026 年 11 月 6 日发布的技术文章 [The Components of Agent Memory](https://www.anthropic.com/research/components-of-agent-memory) 作为核心技术依据。

**配图**　Claude 的分层记忆架构及 Dreaming 机制。图源：Anthropic，Figure 1。

其记忆架构包含四个不同的信息层次：

| 层次                     | 信息表示           | 访问方式      |
| ---------------------- | -------------- | --------- |
| Transcripts            | 原始交互与执行日志      | 历史搜索      |
| Memory Notes           | 重要观察与记忆笔记      | 按需读取      |
| Memory Representations | Wiki、知识文件及关联表示 | 分层访问      |
| Injected Context       | 高价值的精简记忆       | 会话启动时主动加载 |

Dreaming 可以在任务结束后重新审查历史日志、修正错误记忆、更新知识表示，并将高价值内容提升到更容易访问的层次。

Claude Code 的 Auto Memory 就采用了类似的分层加载思想：只将 `MEMORY.md` 的有限前部内容主动加载到上下文中，更详细的信息通过索引按需访问。

**配图**　Dreaming 计算预算、Wiki 知识结构演进与任务表现。图源：Anthropic，Figure 10。

读图时沿 Dreaming 预算轴对照 Wiki 结构，并分别比较仅用 Wiki、Wiki 与搜索结合、仅用搜索三种配置。

Anthropic 在一个约 4.2 亿 Token 的文档集合上构建 Wiki，并通过 25 个问题进行评价。随着记忆整理计算量增加，仅使用 Wiki 的表现由 13% 上升到 48%；Wiki 与搜索工具结合时由 54% 上升至 61%，而仅使用搜索工具的基线为 53%。

额外的记忆整理计算可以在模型权重固定的条件下改善后续任务表现。比较 Wiki 与搜索的组合效果时，同时记录整理开销、复用频率和回读原始证据的成本。

这里将这种额外计算称为 **Memory-time Compute**，作为 LLMSys 的教学分析维度，与 Inference-time Compute 区分，但不把它描述为已经形成统一定义的行业 Scaling Law。

### 增量记忆更新与时序知识图谱

长期记忆真正困难的地方不是存储，而是保证信息在长期使用过程中依然正确。

这里直接采用 Zep 的 [A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/html/2501.13956) 及其 Graphiti 工程实现。

[Zep 的知识图谱工程图解](https://blog.getzep.com/a-visual-guide-to-knowledge-graphs-for-ai-agents/)

**配图**　Zep Graphiti 的时序知识图谱与记忆表示结构。

Graphiti 将原始事件、实体事实和社区信息关联起来，并对事实的时间有效性进行管理。它解决的是动态知识更新与历史事实访问问题，而不仅是语义相似度检索。

这里重点介绍两种时间：

- Valid Time：某个事实在现实世界中成立的时间。
- Transaction Time：系统记录或者获知这个事实的时间。

例如某项业务规则在 12 月 1 日生效，但 Agent 到 12 月 10 日才收到相关通知。这两个时间不能混为一谈。

接着回到 LLMSys 中的用户偏好案例。

从全局英文偏好结束，跟踪内部中文与外部英文规则分别生效，再用本次任务的日文要求说明临时例外的作用域。[记忆版本、有效期与作用域](images/temporal-memory.png)

需要明确四种不同的记忆更新方式：

| 更新类型    | 存储操作                  |
| ------- | --------------------- |
| 新事实     | 新建记忆记录                |
| 旧事实发生变化 | 关闭旧记录有效区间             |
| 用户更正    | 修订记录并保留来源关系           |
| 单次任务例外  | 写入 Task State，不污染长期记忆 |

涉及用户要求删除的信息时，不能仅仅标记过期，还需要依据实际的数据管理策略处理原始记录、索引和派生记忆。

### 多模态记忆与世界模型

这一小节不宜篇幅过长，但必须保留，避免整篇文章重新退化为纯文本 Agent。

对于持续观察环境的视觉 Agent 或机器人，记忆可以包含视觉事件、空间位置、历史动作和执行结果。

由连续视觉帧进入事件检测，顺着三条分支区分原始观测片段、物体状态关系和历史动作结果，再跟踪这些记忆怎样被模型召回。[多模态事件、语义与轨迹记忆](images/multimodal-memory.png)

以机器人寻找曾经观察过的工具为例：除了保存工具的位置描述，还需要保留原始视觉片段、观察时间和空间关系，以便在未来任务中重新核验。

对于视频生成 Agent，则可以持久化角色参考图像、历史镜头、视觉风格和音频素材，而不是全部转化为自然语言摘要。

这部分仅讨论历史知识表示、召回与更新，不重复 2.11 世界模型的状态预测和动作生成技术。

## 知识与记忆的系统开销

前面四个小节已经解释了知识获取、上下文装配和记忆管理的实现机制。这里不再增加新的算法，而是从系统角度分析这些机制带来的计算收益与额外成本。

建议设计四组实验，并将实验代码、参数和结果一并纳入 LLMSys 的章节目录。

### 上下文增长与累计计算负载

首先对比四种上下文管理方式：

- Full History：完整历史不断追加。
- Sliding Window：固定保留最近六轮历史。
- Compaction：周期性压缩历史。
- On-demand Retrieval：只加载任务状态与当前相关证据。

固定初始输入为 7K Token，每轮产生 2.5K Token 的新增历史，最大上下文窗口为 64K，预留 8K 输出空间。

**Agent 上下文管理仿真**

默认运行 80 轮，压缩周期与历史窗口均为 6 轮。

| 策略 | 最后一轮逻辑输入 | 累计 Token 处理量 |
| --- | ---: | ---: |
| 完整历史 | 204.5K | 8.460M |
| 滑动窗口 | 22.0K | 1.708M |
| 定期压缩 | 11.5K | 1.534M |
| 按需加载 | 8.0K | 0.640M |

**配图**　确定性数学仿真。包含假设的摘要调用输入与输出开销，不包含检索模型开销和 Prefix Cache 收益；超出窗口的完整历史仅表示理论需求。

完整历史不断追加时，累计输入 Token 数量为：

\\[ N\_{\mathrm{input}}(T) =TL_0+\frac{\Delta L\cdot T(T-1)}{2} \\]

因此：

\\[ N\_{\mathrm{input}}(T)\in O(T^2) \\]

而固定窗口和定长工作集策略，在单轮输入长度有界的情况下，其累计逻辑输入量为：

\\[ N\_{\mathrm{input}}(T)\in O(T) \\]

但必须注意，逻辑输入 Token 数量不等于实际重新执行 Prefill 的 Token 数量。具有 Prefix Cache 的推理系统可能复用此前已经处理的前缀。

### 上下文管理对参考模型计算的影响

这里引入全书的两个参考模型，而不是重新构造其他模型规格。

**配图**　相同知识上下文进入 Dense 与 MoE 主干的计算路径。层数与专家数量仅为结构示意，正式参数使用 1.6 的模型配置。

对于相同的知识获取轨迹，可以采用近似的线性投影计算模型：

\\[ F\_{\mathrm{linear}} \approx 2P\_{\mathrm{active,linear}} \sum\_{t=1}^{T}L_t^{\mathrm{new}} \\]

其中：

- \\(P\_{\mathrm{active,linear}}\\) 表示参与矩阵乘法的有效激活参数。
- \\(L_t^{\mathrm{new}}\\) 表示本轮需要实际执行 Prefill 的新增输入 Token。
- Attention、Embedding、输出层及 MoE 路由通信等开销应根据 1.6 的具体模型配置分别计算。

知识与记忆系统的完整计算成本为：

\\[ F\_{\mathrm{total}}= F\_{\mathrm{retrieve}}+ F\_{\mathrm{rerank}}+ F\_{\mathrm{compact}}+ F\_{\mathrm{prefill}}+ F\_{\mathrm{decode}}+ F\_{\mathrm{dream}} \\]

通过这组实验，使读者认识到：知识检索与记忆管理本身也会消耗模型计算，但可能通过减少后续重复 Prefill 获得系统收益。

正式实验固定知识访问轨迹，分别计算两个参考模型的：

| 指标                       | 分析目的                             |
| ------------------------ | -------------------------------- |
| Logical Input Tokens     | 上下文管理策略带来的输入需求                   |
| Uncached Input Tokens    | 考虑缓存后实际新增计算                      |
| Prefill FLOPs            | 上下文长度与模型计算量的关系                   |
| KV Cache Bytes           | 工作集大小对显存占用的影响                    |
| Auxiliary Model FLOPs    | Embedding、Reranker、Compaction 开销 |
| Memory Maintenance FLOPs | 记忆写入与 Dreaming 开销                |

不应仅根据 50B 和 40B 激活参数推断两个模型的任务成功率或者实际运行速度。

### 记忆整理计算的收益与摊销

承接前面 Anthropic Figure 10 的 Wiki 与 Dreaming 实验。

这里不再人为生成一条随 Dreaming 预算持续上升的任务成功率曲线，而是使用一个可复现的成本摊销模型，分析什么时候值得提前整理记忆。

设一次记忆整理的成本为 \\(C_d\\)，每次任务由于使用整理后的记忆而节省的成本为 \\(\Delta C_q\\)。

那么记忆整理的成本平衡点为：

\\[ N\_{\mathrm{break-even}}= \left\lceil\frac{C_d}{\Delta C_q}\right\rceil \\]

**Dreaming 计算成本摊销实验**

在统一计算单位下，设一次记忆整理成本为 2.0M 等效 Token，直接检索的单次任务成本为 50K，复用记忆后每次节省 20K。对照两种策略的累计成本，交点为第 100 次任务。

**配图**　记忆整理计算的成本摊销。教学数学模型，不代表 Claude 实测成本，假定任务质量相同且记忆无需再次更新。

这组实验可以形成一个很有价值的系统观点：

**一次性任务不一定值得构建复杂的长期记忆系统，但对于大量重复且具有相似知识需求的任务，提前整理记忆可能降低长期运行成本。**

当任务分布发生变化、记忆过期或者需要持续纠错时，还需要加入更新频率和维护成本。

### 检索质量、记忆正确性与任务完成质量

除了前面的确定性成本实验，还需要有真实的检索和记忆评测。

这里采用固定技术文档集合与固定问题集合，构造四类任务：

| 测试类型    | 示例            |
| ------- | ------------- |
| 精确事实查询  | 查找模型专家数量      |
| 跨文档信息整合 | 比较不同模型的参数统计口径 |
| 历史知识更新  | 查询更正前后的模型规格   |
| 多会话记忆   | 恢复用户此前确认的报告要求 |

实验对照组设定为直接长上下文、BM25、Dense Retrieval、Hybrid Retrieval、Hybrid + Reranker、Agentic Retrieval。记忆实验则比较完整日志检索、摘要记忆和版本化记忆。

评价指标包括：

\\[ \mathrm{Recall\@K}= \frac{|\mathcal R_K\cap\mathcal G|} {|\mathcal G|} \\]

\\[ \mathrm{EvidencePrecision}= \frac{|\mathcal R_K\cap\mathcal G|} {|\mathcal R_K|} \\]

其中 \\(\mathcal G\\) 为标注的相关证据集合，\\(\mathcal R_K\\) 为检索得到的 Top-K 证据集合。

建议最终输出四类可视化结果，并使用实际脚本输出的数据。

**Recall\@K 曲线**

比较不同检索策略的证据召回能力。

**证据覆盖热力图**

观察任务各阶段是否加载了必要证据。

**记忆版本结构**

观察事实变更及召回过程中选择的版本。

**质量—成本 Pareto 图**

比较相同任务质量所需的系统成本。

## 总结与思考

最后一小节只需要一到两段文字，不需要再引入新知识点，也不需要重复前面的实验图。

建议正文总结如下：

Agent 的知识并不完全存储在模型参数中，而是由参数知识、外部知识、任务状态与长期记忆共同构成。知识检索负责定位外部证据，上下文工程负责选择和组织当前计算所需的信息，记忆系统则负责将历史交互与任务经验转化为可持续复用的知识。随着任务时间不断延长，Agent 逐渐从依赖单次模型推理的计算方式，发展为具有动态知识访问、有限工作集管理和跨会话记忆积累的系统。其优化目标也由单次生成质量扩展为知识质量、任务完成能力与长期计算成本之间的综合权衡。

至此，4.2 已经建立了 Agent 的知识和记忆基础，下一节进入 4.3 Agent Harness，讨论工具、检查点、恢复和可观测性的运行时组织。

## 配图与来源

正式正文优先使用 Draw.io 绘制的教学图、业界原图和可复现的实验图。相近图可以合并，例如 Standard RAG 与 Contextual Retrieval 组成对照图。正文按配图的实际出现顺序编号。

### 业界原图

| 图 | 正文用途 | 来源 |
| --- | --- | --- |
| Standard RAG | 对照建索引与在线混合检索 | [Anthropic 原图](https://assets.claude.com/45603646e979c62349ce27744a940abf30200d57.png?w=2560) |
| Contextual Retrieval | 比较补充 Chunk 背景前后的索引流程 | [Anthropic 架构图](https://www.anthropic.com/research/contextual-retrieval#introducing-contextual-retrieval) |
| 混合检索实验 | 对比不同策略在同一评测中的失败率 | [Anthropic 原图](https://assets.claude.com/7f8d739e491fe6b3ba0e6a9c74e4083d760b88c9.png?w=2560) |
| GraphRAG 知识索引 | 解释实体、关系、社区发现与摘要 | [Microsoft 官方架构](https://microsoft.github.io/graphrag/index/architecture/) · [仓库 MIT 许可](https://github.com/microsoft/graphrag/blob/main/LICENSE) |
| ColPali 模型架构 | 比较文本解析和视觉文档检索 | [论文 Figure 1](https://arxiv.org/html/2407.01449v6) · [原图](https://arxiv.org/html/2407.01449v6/images/final_architecture.png) |
| Context Rot 干扰项实验 | arXiv 背景、Paul Graham 主题证据，比较零、一个与四个干扰项 | [Chroma 原实验](https://www.trychroma.com/research/context-rot#impact-of-distractors) · [原图](https://www.trychroma.com/img/context_rot/niah/distractors_num.png) |
| BSC-Nav 空间记忆 | Landmark Memory、Cognitive Map 与 Working Memory | [Nature Communications Figure 1](https://www.nature.com/articles/s41467-026-74358-5/figures/1) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| MemGPT 分层记忆 | 说明主上下文与外部存储的交互 | [论文 Figure 3](https://arxiv.org/html/2310.08560#S2) |
| Dreaming 分层记忆 | 说明会话之间如何整理日志、笔记和知识表示 | [Anthropic Figure 1 原图](https://assets.claude.com/a0bcfa203214d817d2b4261b7188aba8be6db5b2.png?w=2560) |
| Dreaming Wiki 结构与计算预算 | 对照知识结构的变化与三组任务表现 | [Anthropic Figure 10 原图](https://assets.claude.com/1d2dbef8673a89b6e02f9f64672a7a39f50d3884.png?w=2560) |
| Graphiti 时序记忆 | 解释事件、实体事实及事实有效期 | [Zep 论文及图示](https://arxiv.org/html/2501.13956) |

### 教学图与实验图

各技术小节已就地链接对应的 Draw.io 导出图。上下文增长、记忆成本摊销及质量—成本对照图由实验输出生成。Dense 与 MoE 主干优先复用 1.6 的既有模型图，自绘图聚焦知识上下文进入两个模型后的计算路径。正式取图时保留完整图例和来源，核对原图版本及转载许可。

## 正文实现与仿真交付要求

正文实施阶段可按以下结构归档素材、参数、脚本和结果。

```
02-ContextEngineering/
├── reference.md
├── section.qmd
├── images/
│   ├── industry/                        # 正文实施时归档已核对的业界原图
│   │   ├── anthropic_standard_rag.png
│   │   ├── anthropic_contextual_rag.png
│   │   ├── anthropic_retrieval_results.png
│   │   ├── microsoft_graphrag.svg
│   │   ├── colpali_architecture.png
│   │   ├── chroma_context_rot.png
│   │   ├── memgpt_architecture.png
│   │   ├── anthropic_dreaming.png
│   │   ├── anthropic_wiki_scaling.png
│   │   └── graphiti_temporal_memory.png
│   └── 自绘结构图、实验图与现有截图
├── configs/
│   ├── context_budget.yaml
│   ├── retrieval.yaml
│   └── memory.yaml
├── scripts/
│   ├── simulate_context.py
│   ├── simulate_memory_cost.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_memory.py
│   └── plot_results.py
└── results/
    ├── context_trace.csv
    ├── memory_trace.csv
    ├── retrieval_metrics.csv
    └── memory_metrics.csv
```

其中 `evaluate_retrieval.py` 和 `evaluate_memory.py` 应真正执行检索与记忆操作，而不是预先填写理想化的 Recall、Accuracy 或 Success Rate。

所有实验应统一记录：

```
{
  "task_id": "model_spec_verification_001",
  "model": "LLMSys-500B-A40",
  "turn": 12,
  "retrieval_strategy": "hybrid_rerank",
  "context_strategy": "compaction",
  "logical_input_tokens": 18000,
  "cached_input_tokens": 5000,
  "uncached_input_tokens": 13000,
  "output_tokens": 1000,
  "retrieved_evidence_ids": [],
  "memory_ids": [],
  "retrieval_calls": 0,
  "compaction_calls": 0,
  "memory_write_calls": 0,
  "dreaming_tokens": 0,
  "task_success": null
}
```

这里的数值只是 Schema 示例，不是实验结果。

正式图片要求保持 LLMSys 全书的统一风格：自绘图白色或透明背景、线条宽度约 1.6、减少装饰性图标、增加模型层结构、Token 块、张量关系和数据组织的可视化。业界原图则尽可能保留原始设计与完整图例，避免为了统一风格而损失原图信息。

## 与全书其他章节的边界

| 关联章节                    | 该章节重点                   | 4.2 的边界         |
| ----------------------- | ----------------------- | --------------- |
| 2.4 Attention           | Attention 与 KV Cache    | 不重复模型注意力计算      |
| 2.9 多模态大模型              | 多模态表示与融合                | 只讲知识索引与加载       |
| 2.11 世界模型               | 状态预测与行动生成               | 只讲历史知识与记忆访问     |
| 3.8 Agentic RL          | 长程行动能力训练                | 不展开 RL 与轨迹优化    |
| 3.10 持续学习               | 模型参数层面的能力更新             | 聚焦非参数化知识更新      |
| 4.1 Agent 循环与决策         | Agent 执行与行动选择           | 只讲知识供给机制        |
| 第4章后续 Agent Skills 相关内容 | 经验转化为可复用能力              | 本节只讲经验存储与管理     |
| 第4章后续多 Agent 内容         | 协作与通信                   | 不展开共享记忆并发协议     |
| 第4章后续自我进化内容             | 自主能力持续改进                | Dreaming 只讲知识整理 |
| 第5章 数据                  | 训练数据与评测体系               | 不重复训练数据流水线      |
| 第14章 推理引擎               | Prefill、Decode、KV Cache | 只分析由知识供给产生的负载   |
| 第15章 Agentic Infra      | Agent 系统基础设施            | 不展开分布式存储与资源调度   |

尤其要区分三个层面的学习：

| 学习层次              | 更新对象              |
| ----------------- | ----------------- |
| 第3章模型后训练          | 模型参数              |
| 4.2 Agent Memory  | 外部知识和记忆表示         |
| 第4章后续 Skill 与自我进化 | 可执行工作流程、技能与自主改进机制 |

## 第二轮正文的补充依据

- Agentic Retrieval 正文使用[三路检索比较](images/retrieval-path-comparison.png)和[源稿](images/retrieval-path-comparison.drawio)。三路共同从共享专家字段缺失出发。下节沿用共享快照，使用[证据追溯图](images/evidence-graph.png)和[源稿](images/evidence-graph.drawio)。旧[独立流程源稿](images/agentic-retrieval.drawio)留供参考。[Claude Code 工具说明](https://code.claude.com/docs/en/tools-reference)
- 上下文图保留附件的四行消息布局，分别对应原序列、工具结果清理、压缩和外部记忆。用占位表示工具返回被清理，存储读写和带路径回读由运行时管理。图稿见 [context-management.drawio](images/context-management.drawio)。[Claude Cookbook](https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools) · [上下文编辑与缓存](https://platform.claude.com/docs/en/build-with-claude/context-editing)
- 文件式工程例使用 Auto Memory 的入口加载和按需读主题文件机制，按评审附件保留 A 会话、写入、存储与 B 会话布局。偏好 diff、来源和版本是教学数据。图稿见 [memory-file-lifecycle.drawio](images/memory-file-lifecycle.drawio) 和 [memory-evolution.drawio](images/memory-evolution.drawio)。[Claude Code Memory](https://code.claude.com/docs/en/memory)
- 官方 GraphRAG 工作流直接采用文档里的 Mermaid。ColPali 论文 v6 原图使用 CC0，MemGPT 论文 v2 原图使用 CC BY 4.0。BSC-Nav 完整原图使用原刊的 CC BY-NC-ND 4.0，原图同时注明其中人物剪影来自 SciDraw（CC BY 4.0）。Anthropic 与 Chroma 原图来源见上表及正文图注，原文未列出单图开放转载许可。
- 联合仿真保留五条策略的逐轮 Token 记录，可从 [上下文实验](images/agent-lab.html#context) 下载 CSV。Dreaming 热力图按初始整理成本、单任务节省和维护成本计算，[摊销实验](images/agent-lab.html#amortize) 可修改参数。两个冻结参考模型与确定性检索、版本化记忆教学样例可用 [agent_experiment.py](images/agent_experiment.py) 复算，[原始结果](images/experiment-data.json) 含模型曲线与逐题轨迹。
- 真实模型依据采用公开评测。LongMemEval 提供信息提取、跨会话推理、时间推理、知识更新和拒答五类能力。Chroma 在其筛选的 306 道题上比较了完整历史与人工筛选证据，供区分历史定位和证据推理的开销。 [LongMemEval](https://github.com/xiaowu0162/LongMemEval) · [Chroma 公开结果](https://www.trychroma.com/research/context-rot#longmemeval)


## 最终工程核对

- OpenAI Cookbook 的强制压缩函数返回压缩前后条目数；其引用备忘录由应用作为产物另存。LLMSys 的任务检查点、证据清单和文件恢复约定属于教学设计。 [OpenAI Cookbook](https://developers.openai.com/cookbook/examples/agents_sdk/building_reliable_agents_memory_compaction)
- 上下文逐轮 CSV 分列逻辑输入、缓存前缀、未缓存输入、主模型输出、辅助模型输入和输出。累计量是 Token 处理量。参考模型输出记录单序列、末位置输出头、BF16 KV 与 FP32 GDN 循环状态的口径。Dense 前缀复用假定命中位置存在状态检查点。
- BSC-Nav Figure 1 的 CC BY-NC-ND 4.0 许可允许按条款非商业分享未改编原图。商业出版或发布改编版前需另核授权。厂商原图的转载权与来源记录分别核对。 [原图](https://www.nature.com/articles/s41467-026-74358-5/figures/1) · [许可](https://creativecommons.org/licenses/by-nc-nd/4.0/)

## 本版实验与复现

召回与字段正确性使用独立的 16 片段语料和可执行抽取器，Lyra、Cygnus、Draco、Pegasus 与全章三份报告使用不同金标。记忆时间轴分别约束事实时间与已知时间，压缩实验把逻辑输入、未命中 Prefill 和压缩处理量分开。

[统一报告快照](../01-AgentWorkload/images/report-fixture.json) · [首要实验入口](../01-AgentWorkload/images/chapter-labs.html#evidence) · [对照实验入口](../01-AgentWorkload/images/chapter-labs.html#memory) · [数值校验](../01-AgentWorkload/images/chapter-labs-check.mjs)

## 正文配图去向

| 正文位置 | 图稿与用途 |
| --- | --- |
| 分层与图结构知识访问 | 先用 [Microsoft 官方 GraphRAG 工作流](https://microsoft.github.io/graphrag/index/architecture/)解释建索引，再用正文的 [Orion 证据路径](images/evidence-graph.png)解释回查。数值按[共享快照](../01-AgentWorkload/images/report-fixture.json)，附录路径和证据 ID 为教学标记。 |
| 隔离与渐进式加载 | [渐进加载](images/progressive-context.png) · [源稿](images/progressive-context.drawio)。就地展开。 |
| 时序记忆与冲突管理 | [时间轴](images/temporal-memory.png) · [源稿](images/temporal-memory.drawio)。正文接版本实验，分别选择生效日与系统已知日。 |
| 多模态记忆 | BSC-Nav [论文 Figure 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13454140/pdf/#page=2) 完整原图留在正文。[教学图](images/multimodal-memory.png) · [源稿](images/multimodal-memory.drawio)就地展开。 |

## 资料与阅读定位

以下资料按正文首次引用顺序排列。每条注明可核对的机制、数据或原图位置。

- **原始论文** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](<https://arxiv.org/abs/2005.11401>) — 区分参数记忆和检索索引的角色。
- **工程示例** [Building Reliable Agents with Memory and Compaction](<https://developers.openai.com/cookbook/examples/agents_sdk/building_reliable_agents_memory_compaction>) — 结合 SDK 示例查证显式压缩、会话和外置产物如何衔接。
- **综述** [The Probabilistic Relevance Framework: BM25 and Beyond](<https://doi.org/10.1561/1500000019>) — 核查词频饱和与长度归一化。
- **原始论文** [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](<https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf>) — 核查按排名融合的规则。
- **工程文章** [Introducing Contextual Retrieval](<https://www.anthropic.com/research/contextual-retrieval>) — 查看上下文化切片、混合召回、重排和英文评测设置。
- **官方文档** [Claude Code Tools Reference](<https://code.claude.com/docs/en/tools-reference>) — 核查 Glob、Grep 和 Read 的职责。
- **官方文档** [GraphRAG Indexing Architecture and Dataflow](<https://microsoft.github.io/graphrag/index/architecture/>) — 跟踪实体、关系、社区摘要与原文片段的索引流程。
- **原始论文** [ColPali: Efficient Document Retrieval with Vision Language Models](<https://arxiv.org/html/2407.01449v6>) — 用 Figure 1 核对视觉页面检索与传统解析路径。
- **工程文章** [Effective context engineering for AI agents](<https://www.anthropic.com/research/effective-context-engineering-for-ai-agents>) — 对照单轮提示与 Agent 上下文装配。
- **技术报告** [Context Rot: How Increasing Input Tokens Impacts LLM Performance](<https://www.trychroma.com/research/context-rot>) — 比较不同干扰项和上下文长度下的结果，并定位 LongMemEval 的评测子集。
- **原始论文** [MemGPT: Towards LLMs as Operating Systems](<https://arxiv.org/html/2310.08560v2>) — 从 Figure 3 核查主上下文和外部存储的分层。
- **工程示例** [Context engineering: memory, compaction, and tool clearing](<https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools>) — 核对工具输出清理的峰值和轮次读数。
- **接口文档** [Context Editing](<https://platform.claude.com/docs/en/build-with-claude/context-editing>) — 区分服务端清理和应用侧的回读与恢复。
- **官方文档** [How Claude remembers your project](<https://code.claude.com/docs/en/memory>) — 核查 Auto Memory 中入口文件、按需读取和跨会话作用域。
- **工程文章** [The Components of Agent Memory](<https://www.anthropic.com/research/components-of-agent-memory>) — 对照 Figure 1 的记忆层次和 Figure 10 的 Wiki 整理实验。
- **原始论文** [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](<https://arxiv.org/html/2501.13956>) — 核查有效时间、记录时间和事实关系更新。
- **原始论文** [Brain-inspired spatial intelligence for embodied agents](<https://www.nature.com/articles/s41467-026-74358-5>) — 查看 Figure 1 的地标、空间地图和工作记忆。
- **项目规范** [LLMSys 贯穿参考模型技术规格](<../../../model-spec.md>) — 核对 Dense 与 MoE 的结构及本节计算假设。
- **原始论文** [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](<https://arxiv.org/abs/2410.10813>) — 核查 500 道查询的五类能力和评测条件。

[LongMemEval 题集与评测代码](https://github.com/xiaowu0162/LongMemEval)用于复现，[Chroma 对照](https://www.trychroma.com/research/context-rot#longmemeval)给出完整历史和人工筛选证据的对比。

## 第三方矢量图与 PNG 导出

| 配图 | 正文或图注使用 | 原始矢量文件 |
| --- | --- | --- |
| Graphiti 的事件与事实关系 | [PNG](images/graphiti-project.png) | [SVG](images/graphiti-project.svg) |
| MemGPT Figure 3 的分层上下文 | [PNG](images/memgpt-system.png) | [SVG](images/memgpt-system.svg) |

## 应用操作案例

[出图案例](../03-AgentApplications/section.html#绘图案例从失败观测到交付)用于说明截图、当前图源与正文约束如何共同进入修订工作集。
