<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.3 上下文与知识增强

从《大模型系统》的定位出发，本节不仅要介绍有哪些知识增强技术，还需要讲清楚这些技术为什么出现、核心算法原理是什么、如何在模型与 Runtime 中实现、不同技术路线如何演进，以及它们对模型计算、上下文容量和系统资源产生了什么影响。

建议采用五个核心小节，以一个完整的 LLMSys Writing Agent 长任务作为贯穿案例，以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为贯穿计算模型，将知识获取、知识管理、上下文构建及生命周期管理串联起来。

## 本节需要回答的五个问题

| 核心问题                  | 对应技术内容                                         |
| --------------------- | ---------------------------------------------- |
| 模型的知识从哪里来？            | 参数化知识、外部知识、环境观测、过程性知识                          |
| 如何从海量知识中获取需要的信息？      | RAG、向量检索、文件搜索、结构化查询、长上下文                       |
| Agent 为什么会在推理过程中主动搜索？ | Tool Calling、信息需求判断、Agentic Retrieval          |
| 获取的知识如何进入模型并被有效利用？    | Context Engineering、Knowledge Management、Skill |
| 长任务中如何持续管理有限的上下文？     | Compaction、Isolation、Offloading、Reload、Reuse   |

这五个问题形成完整的技术逻辑，而不是五组独立的知识点。

## 本节的总体架构

图1：4.3 总体技术架构。绿色部分是本节的重点，向上连接模型推理，向下连接异构知识环境。

![4.3 总体技术架构。绿色部分是本节的重点，向上连接模型推理，向下连接异构知识环境](images/ScreenShot_2026-12-06_093742_357@2x.png)

现代 Agent 的能力已经不能只用模型参数规模来描述。它还取决于模型能够访问什么信息、怎样获取信息，以及如何在有限的上下文窗口中利用这些信息。

这也是本节相对于传统大模型算法教材最值得深入讨论的地方。

## 与第三章、第四章及系统篇的边界

### 保持 4.2 与 4.3 的顺序

建议最终保持现有章节顺序，不进行交换。

图2：任务规划与上下文增强之间是反馈闭环，图中其他章节表示知识依赖关系，而非固定执行顺序。

![任务规划与上下文增强之间是反馈闭环，图中其他章节表示知识依赖关系，而非固定执行顺序](images/ScreenShot_2026-12-06_093800_377@2x.png)

在实际 Agent 中，上下文构建和推理决策并不是一次性的前后处理关系，而是反复交替的过程：

\\[ C_t \xrightarrow{\text{Reasoning}} a_t \xrightarrow{\text{Environment}} o_t \xrightarrow{\text{Context Update}} C\_{t+1} \\]

先在 4.2 建立规划、推理与决策的认知，再在 4.3 深入解释这些决策如何驱动外部知识获取，教学逻辑更加自然。

#### 明确技术归属

| 关联章节               | 负责的核心内容                      | 4.3 的处理方式         |
| ------------------ | ---------------------------- | ----------------- |
| 第二章模型架构            | Attention、长上下文模型、多模态架构       | 引用已有模型机制，不重新推导    |
| 第三章后训练             | SFT、RL、Agentic RL、知识蒸馏       | 只解释训练结果在推理时如何表现   |
| 4.1 Agent 计算范式     | Agent Loop、Runtime 基础        | 承接已有执行闭环          |
| 4.2 Planng 与 Decision      | Planning、Reasoning、Action    | 聚焦知识获取类 Action    |
| **4.3 上下文与知识增强**   | **动态知识获取与当前任务的信息管理**         | **本节核心**          |
| 4.4 Memory 与 Experience        | 长期记忆、经验写入与复用                 | 仅介绍当前任务的工作状态      |
| 4.5 Multi Agent     | 任务分解、跨 Agent 通信              | 仅介绍上下文隔离及信息作用域    |
| 4.6 自我进化           | Agent 能力与策略的持续改进             | 不展开自我训练           |
| 第14章推理引擎           | KV Cache、Prefix Caching 底层实现 | 分析应用侧上下文布局产生的计算负载 |
| 第15章 Agentic Infra | 执行环境、工具接入、分布式基础设施            | 分析知识访问接口，不深入协议实现  |

特别需要明确：

**第三章讲模型如何学会搜索，4.2 讲模型为什么决定搜索，4.3 讲搜索怎样真正发生，以及搜索获得的信息如何进入模型。**

## 建立全节的技术演进主线

本节开篇不建议直接介绍 Chunking、Embedding 和 Vector Database，而应先讲清楚知识增强技术为什么出现，以及为什么从传统 RAG 逐步发展出不同的技术路线。

### 从静态知识到动态知识环境

图3：知识增强技术的演进。不同路线长期共存，箭头表示能力扩展，而不是严格的技术淘汰关系。

![知识增强技术的演进。不同路线长期共存，箭头表示能力扩展，而不是严格的技术淘汰关系](images/ScreenShot_2026-12-06_093819_570@2x.png)

这一演进过程中存在四个重要变化。

| 演进维度  | 早期架构                 | 现代 Agent 架构           |
| ----- | -------------------- | --------------------- |
| 知识来源  | 模型参数、预建知识库           | 文件、互联网、数据库、工具、环境      |
| 知识表示  | 文本 Chunk 与 Embedding | 文本、向量、图、结构化数据、多模态特征   |
| 获取时机  | 模型推理前                | 推理前、推理过程中、验证阶段        |
| 获取控制权 | 固定程序                 | 模型、外部策略与 Runtime 共同控制 |

传统 RAG 的主要贡献是将知识获取与模型参数解耦；长上下文降低了部分文档分块和精细检索的必要性；Agentic Search 则进一步将知识获取变成了可以在执行过程中动态触发的行为。

最终，Context Engineering 不再只是 Prompt 优化，而是对整个信息工作集的管理。

#### Vector Database 的角色变化

我建议在正文中专门解释向量数据库从核心架构组件到可选知识访问后端的变化。

**传统 RAG 架构**

知识库统一转换为向量表示，在线推理依赖预构建索引。

**现代 Agent 架构**

根据知识类型和任务需求选择访问方式，向量数据库只是其中一种。

图4：向量数据库在不同知识增强架构中的角色。

![向量数据库在不同知识增强架构中的角色](images/ScreenShot_2026-12-06_093832_037@2x.png)

这一点很重要，但不能将它写成「Vector Database 已经被淘汰」。对于大规模非结构化企业知识库，向量索引和混合检索依然具有明显的工程价值。

真正的变化是，现代 Agent 不再需要将所有知识统一转换为向量才能访问。

## 最终推荐章节结构

建议将正文控制为五个主要二级标题。

| 小节    | 标题           | 核心技术问题 |
| ----- | ------------ | ------------ |
| 4.3.1 | 知识表示与信息获取    | 知识从哪里来，如何表示 |
| 4.3.2 | 知识检索与访问机制    | 不同技术路线如何实现 |
| 4.3.3 | Agent 主动知识获取 | 为什么搜索、如何搜索 |
| 4.3.4 | 知识管理与上下文构建   | 如何组织当前的信息工作集 |
| 4.3.5 | 上下文生命周期与模型仿真 | 如何支撑长程任务执行 |

### 知识表示与信息获取

#### 核心技术问题

模型参数能够存储知识，为什么还需要外部知识？不同知识类型又应该如何表示？

首先建立统一的知识认知。

图5：参数化知识与非参数化知识共同参与基础模型计算。

![参数化知识与非参数化知识共同参与基础模型计算](images/ScreenShot_2026-12-06_093843_570@2x.png)

#### 需要讲清楚的知识分类

| 知识类型  | 内容示例          | 典型访问方式           |
| ----- | ------------- | ---------------- |
| 事实性知识 | 模型规格、技术原理     | 文档检索、互联网搜索       |
| 过程性知识 | 量化方法、编译流程     | Skill、操作手册       |
| 关系性知识 | 模块依赖、实体关系     | Graph Query、代码分析 |
| 状态性知识 | GPU 显存、环境状态   | API、传感器、数据库      |
| 多模态知识 | 图像、视频、语音、空间地图 | 多模态检索、时序索引       |

这里应当将参数化知识与知识表示区分开。文本、向量、图和结构化数据是不同的外部知识表示方式，而模型参数是通过学习获得的内部知识载体。

#### 统一数学认知

对于自回归模型：

\\[ y_t\sim p\_\theta(y_t\mid C_t,y\_{\<t}) \\]

对于条件扩散模型：

\\[ \hat{\epsilon}\_t=\epsilon\_\theta(z_t,t,C) \\]

对于条件世界模型，可以使用简化表示：

\\[ \hat{s}\_{t+1}\sim p\_\theta(s\_{t+1}\mid s_t,a_t,C_t) \\]

这些模型的内部计算结构不同，但共享一个基本思想：在不更新基础模型参数的情况下，外部条件信息能够影响模型的理解、生成或预测结果。

不需要在本小节重新展开 Diffusion 或世界模型架构，只需要建立本节统一的信息增强认知。

### 知识检索与访问机制

#### 核心技术问题

为什么现代 Agent 存在多种知识获取技术路线？它们分别采用什么算法和数据结构，具有怎样的计算特性？

这是本节最需要深入算法原理的部分。

建议按照四种基础知识访问方式展开，而不是按照 RAG 论文发表时间展开。

#### 技术路线 A：基于索引的知识检索

这是传统 RAG 的核心，需要保留，但压缩原有正文中不必要的信息检索历史。

图6：传统 RAG 到 Hybrid RAG 的完整数据与计算流水线。

![传统 RAG 到 Hybrid RAG 的完整数据与计算流水线](images/ScreenShot_2026-12-06_093855_372@2x.png)

这一部分建议讲清楚四个核心计算过程。

**第一，知识分块与表示。**

包括 Fixed-size Chunking、Semantic Chunking、Hierarchical Chunking、Late Chunking，以及 Sparse、Dense 和 Multi-vector Representation。

建立文档编码与查询编码：

\\[ v_i=E_d(d_i),\qquad v_q=E_q(q) \\]

**第二，检索相关性计算。**

以 BM25 和向量相似度为两种主要代表。

\\[ s\_{\mathrm{dense}}(q,d_i)= \frac{v_q^\top v_i}{\\|v_q\\|\\|v_i\\|} \\]

BM25 建议给出完整公式并解释词频饱和、逆文档频率及文档长度归一化，不需要继续展开大量 BoW 和 One-hot 基础知识。

**第三，索引构建与近似搜索。**

重点介绍 HNSW、IVF-PQ 的核心数据结构和搜索流程，解释为什么大规模知识库无法简单依赖暴力搜索。

假设知识库有 \\(N\\) 个向量，每个向量维度为 \\(d\\)，每元素占用 \\(b\\) 字节，则原始向量存储量为：

\\[ M\_{\mathrm{vector}}=Ndb \\]

#### 向量知识库规模仿真

仅计算原始向量，不包含索引、原文、元数据与副本。

向量数量

**1,000,000**

Embedding 维度

38476810244096

存储精度

FP32FP16INT8

原始向量容量

**2.05 GB**

全量点积计算量

**2.05 GFLOP**

点积按每元素一次乘法和一次加法估算，假设每次查询扫描全部向量。

**第四，检索融合与重排序。**

介绍 RRF、Cross-Encoder Reranker 和 ColBERT 的计算原理，特别要体现 Bi-Encoder、Cross-Encoder 和 Late Interaction 的模型结构差异。

**Bi-Encoder**

查询和文档独立编码，适合大规模候选召回。

**Cross-Encoder**

查询和文档共同参与 Attention，适合精细重排。

**Late Interaction**

独立生成 Token 表示，再进行细粒度相似度计算。

图7：三类检索与重排序模型的计算结构对比。

![三类检索与重排序模型的计算结构对比](images/ScreenShot_2026-12-06_093913_720@2x.png)

对于 ColBERT，可以给出核心 Late Interaction 计算：

\\[ s(q,d)= \sum\_{i=1}^{|q|} \max\_{1\leq j\leq |d|} q_i^\top d_j \\]

通过这一组公式和模型结构图，读者能够理解为什么粗排和精排采用不同的计算架构，而不只是记住 Reranker 这个名词。

#### 技术路线 B：基于原始知识的直接搜索

这是建议新增并重点介绍的一条路线。

在 Coding Agent 和通用文件操作 Agent 中，原始文件本身具有非常强的结构性。模型可以通过文件系统工具直接探索知识，而不一定需要预先生成 Embedding。

图8：保留原始知识结构的 Agent 文件搜索与探索机制。

![保留原始知识结构的 Agent 文件搜索与探索机制](images/ScreenShot_2026-12-06_093924_979@2x.png)

建议讲清楚不同访问原语：

| 访问方式            | 实现原理            | 主要用途       |
| --------------- | --------------- | ---------- |
| List / Glob     | 目录遍历与路径模式匹配     | 发现文件及知识结构  |
| Grep / Regex    | 字符串与正则表达式匹配     | 精确定位关键词    |
| Inverted Index  | Term 到文档位置的倒排映射 | 加速大规模文本搜索  |
| AST / LSP       | 语法结构与代码符号解析     | 查找定义、引用、依赖 |
| File Read       | 根据路径、范围读取内容     | 获取完整原始证据   |
| Metadata Filter | 按时间、类型、权限过滤     | 限制候选知识范围   |

例如，Agent 为了检查 4.3 是否与 4.4 重复，可以执行：

```
files = glob("chapter04/**/*.md")matches = grep(    pattern="Memory|Context|Knowledge",    files=files)evidence = read(    path="chapter04/4.4/main.md",    lines=(80, 160))
```

这是教学伪代码，重点不是具体工具 API，而是展示知识获取如何从「搜索相关向量」变成「定位原始资源并读取需要的部分」。

需要进一步解释：

- 文件搜索可以避免不必要的 Embedding 更新成本。
- 直接搜索通常可以保留精确的原文、路径和位置。
- 语义模糊查询仍可能依赖向量检索。
- 文件系统访问和向量索引可以同时存在。

#### 技术路线 C：长上下文与完整知识读取

对于某些需要全局理解的任务，将完整文档直接输入模型，比传统 Chunk-level RAG 更合理。

\\[ y=F\_\theta(Q,D_1,D_2,\ldots,D_n) \\]

需要比较三种不同的信息粒度：

**Chunk-level Retrieval**

只选择局部相关片段，成本低但可能遗漏跨段关系。

**Document-level Retrieval**

先定位文档，再完整读取相关文档。

**Long Context**

直接输入全部候选知识，尽可能保留全局信息。

图9：从 Chunk 检索到完整文档读取的信息粒度变化。

![从 Chunk 检索到完整文档读取的信息粒度变化](images/ScreenShot_2026-12-06_093941_170@2x.png)

下面的合成曲线单独说明长上下文的利用效率随信息组织方式而异。

![直接拼接、相关性选择与理想证据保留的示意曲线](images/ScreenShot_2026-12-06_075609_202@2x.png)

这一部分不需要重复第二章长上下文 Attention 的算法实现，而需要解释：

- 为什么长上下文降低了部分 RAG 需求。
- 为什么长上下文仍然需要文档选择。
- 为什么更多输入 Token 不一定提高任务质量。
- 为什么现代系统可能采用搜索与完整阅读相结合的方式。

#### 技术路线 D：结构化与多模态知识访问

不是所有知识都应该被转换成文本或向量。

例如芯片功耗、实时 GPU 负载和数据库库存状态，更适合结构化查询。

建议介绍 SQL Query、Graph Query、GraphRAG、API Query，以及多模态检索。

**Vector Retrieval**

按照表示空间中的相关性查找知识。

**Graph Retrieval**

沿实体关系寻找跨文档、跨节点的证据。

图10：向量检索与图结构检索的基本原理。

![向量检索与图结构检索的基本原理](images/ScreenShot_2026-12-06_093954_692@2x.png)

GraphRAG 需要讲清楚实体抽取、关系构建、Community Summary、Local Search 和 Global Search，同时分析图索引构建成本。

多模态部分则需要覆盖以下不同机制。

图11：多模态知识检索与不同基础模型的条件增强。实际注入接口和表示空间由模型架构决定。

![多模态知识检索与不同基础模型的条件增强。实际注入接口和表示空间由模型架构决定](images/ScreenShot_2026-12-06_094005_821@2x.png)

| 模型类别      | 建议代表工作                            | 重点解释           |
| --------- | --------------------------------- | -------------- |
| LLM       | RAG、DPR                           | 文本证据注入         |
| VLM       | ColPali                           | 直接检索视觉文档页面     |
| 视频理解      | VideoRAG                          | 时序片段、关键帧及关系检索  |
| Diffusion | Re-Imagen                         | 检索参考图像及生成条件    |
| 语音生成      | Retrieval-conditioned Speech      | 发音、参考语音、领域条件   |
| 世界模型      | Retrieval-conditioned World Model | 环境状态、历史轨迹与条件预测 |

其中语音和世界模型建议作为前沿扩展，不必强行套用文本 RAG 的全部技术框架。

#### 四种技术路线的统一比较

| 维度             | 索引检索     | 原始知识搜索  | 长上下文  | 结构化查询   |
| -------------- | -------- | ------- | ----- | ------- |
| 是否需要 Embedding | 部分需要     | 不一定     | 不需要   | 通常不需要   |
| 预处理成本          | 中至高      | 低至中     | 低     | 取决于数据结构 |
| 语义模糊查询         | 强        | 相对受限    | 取决于模型 | 相对受限    |
| 精确字段定位         | 可结合过滤    | 强       | 不稳定   | 强       |
| 原始结构保留         | 取决于分块方式  | 强       | 强     | 强       |
| 知识更新           | 可能需要维护索引 | 可读取最新文件 | 重新读取  | 更新记录    |
| 模型输入成本         | 通常较低     | 动态变化    | 通常较高  | 通常较低    |

这张表应该作为 4.3.2 的总结，告诉读者不同技术路线并没有绝对的先进与落后，关键是知识类型、数据规模、任务复杂度和系统约束。

### Agent 主动知识获取

#### 核心技术问题

大模型为什么在生成过程中会突然停止回答，转而搜索互联网、读取文件或查询数据库，然后继续推理？

这是整节最应该详细讲解的内容，也是区分传统 RAG 与现代 Agent 的关键。

#### 从固定 RAG 到主动知识获取

图12：固定式检索、多跳检索与主动知识获取的架构差异。

![固定式检索、多跳检索与主动知识获取的架构差异](images/ScreenShot_2026-12-06_094018_750@2x.png)

建议从三个方面介绍这一演进：

- 检索时机从生成前扩展到生成过程中。
- 检索查询从用户原始问题扩展到模型动态生成的查询。
- 检索停止条件从固定 Top-K 扩展到证据充分性、任务完成度及成本约束。

#### 模型如何产生知识获取动作

假设模型当前正在完成一个技术分析任务，已经获得部分模型配置，但发现缺少某个关键算子的实现信息。

模型可能生成如下结构化工具调用：

```
{
  "name": "web_search",
  "arguments": {
    "query": "MLA KV cache implementation latent dimension"
  }
}
```

需要明确解释，模型本身并没有直接访问互联网。

在典型自回归 Tool Calling 实现中，工具调用由模型生成或由服务端根据生成结果解析得到，Runtime 再执行对应工具。

图13：主动搜索的模型计算、工具调用与 Runtime 实现边界。

![主动搜索的模型计算、工具调用与 Runtime 实现边界](images/ScreenShot_2026-12-06_094031_317@2x.png)

在正文中必须从 Token 级别讲明白以下过程：

1. 模型接收当前上下文与可用工具描述。
2. 模型执行 Prefill 和 Decode。
3. 生成工具名称及调用参数，或者生成被外部路由器识别的动作。
4. Runtime 解析调用、检查权限并执行搜索。
5. 搜索结果经过选择、清洗或重新组织。
6. Runtime 将工具返回结果构造成新的上下文。
7. 模型继续下一轮推理。

典型串行系统在等待工具结果时，不会持续对同一个请求执行普通 Decode。异步 Agent 系统则可能同时执行其他任务或并行工具调用。

#### 信息需求判断与搜索触发

可以采用统一表达式描述知识获取策略：

\\[ a_t\sim\pi\_\theta(a\mid C_t,Q,\mathcal{T}) \\]

其中：

- \\(C_t\\)：当前上下文。
- \\(Q\\)：原始任务目标。
- \\(\mathcal{T}\\)：可用知识访问工具集合。
- \\(a_t\\)：搜索、阅读、验证或继续生成等动作。

知识获取动作可以表示为：

\\[ a_t=(s_t,q_t,k_t) \\]

其中 \\(s_t\\) 表示知识源，\\(q_t\\) 表示查询内容，\\(k_t\\) 表示检索范围或信息获取粒度。

例如，Agent 首先通过 Web Search 找到论文标题，再通过网页读取工具获取正文，最后根据论文中的引用继续搜索其他资料。

这里还必须解释，模型并不具备完全可靠的知识边界判断能力。因此需要结合：

| 触发机制 | 实现逻辑                  |
| ---- | --------------------- |
| 指令触发 | 系统要求时效性信息必须搜索         |
| 模型生成 | 模型根据上下文主动生成 Tool Call |
| 规则路由 | 外部程序识别必须查询的信息类型       |
| 证据验证 | 当前证据不充分时触发重新搜索        |
| 预算约束 | 根据检索收益与剩余预算决定是否继续     |

SFT、RL、奖励函数和搜索行为的训练数据构建只引用第三章，不在本节重新展开。

#### 多跳搜索与分层知识获取

建议重点介绍 IRCoT、Self-RAG、CRAG、Search-R1、A-RAG 等代表工作，但按照技术机制归类，而不是逐篇介绍论文。

图14：以 A-RAG 类分层访问机制为例，将知识发现与完整内容读取解耦。

![以 A-RAG 类分层访问机制为例，将知识发现与完整内容读取解耦](images/ScreenShot_2026-12-06_094043_142@2x.png)

这里还应该补充现代 Agent 的搜索策略：Just-in-Time Retrieval、Query Decomposition、Iterative Search、Knowledge Source Routing、Evidence Grounding。

本小节结束时，读者需要真正理解 Agent 的主动搜索行为是如何落实到模型输出、工具接口和下一轮模型输入中的。

### 知识管理与上下文构建

#### 核心技术问题

Agent 获得大量知识之后，如何组织这些知识？为什么 Agent 可以访问海量文件，却不需要将全部文件放入上下文？

我认为这一部分应该独立建立一个类似计算机存储层次的认知框架。

#### Agent 的知识层次结构

图15：Agent 的逻辑知识层次。该图是本书建议采用的教学抽象，不是固定的物理存储层次或业界统一标准。

![Agent 的逻辑知识层次。该图是本书建议采用的教学抽象，不是固定的物理存储层次或业界统一标准](images/ScreenShot_2026-12-06_094053_078@2x.png)

建议明确区分以下五种对象。

| 对象                  | 功能            | 实际形式                   |
| ------------------- | ------------- | ---------------------- |
| Knowledge Store     | 存储原始知识        | PDF、Markdown、数据库、视频    |
| Knowledge Index     | 定位知识          | 倒排索引、向量索引、图索引          |
| Knowledge Reference | 记录知识的位置与来源    | URL、路径、文档 ID、段落位置      |
| Working State       | 保存当前任务进度与中间结论 | JSON、YAML、任务状态文件       |
| Active Context      | 当前真正输入模型的信息   | 文本 Token、视觉 Token、条件特征 |

核心设计原则是：**Agent 可以保留知识的引用，而不必一直保留知识的全部内容。**

例如 Agent 阅读了一篇 20K Token 的论文，随后只需要保留以下结构化信息：

```
source_id: paper_001
path: references/attention.pdf
section: "3.2"
version: "v2"

key_findings:
  - KV representation is compressed
  - Additional projection is required

evidence_refs:
  - page: 6
    section: "Attention Architecture"

status: verified
```

当后续推理需要核实细节时，再读取原始证据。

这比简单讨论 Context Summary 更接近实际 Agent 系统，因为摘要只是其中一种知识表示，文件引用和可重新获取的原始资源同样重要。

#### Context Engineering 的统一表达

可以将 Agent 第 \\(t\\) 步的上下文表示为：

\\[ C_t=\mathcal{P}(S,Q,H_t,K_t,O_t,A_t) \\]

| 符号                | 含义                 |
| ----------------- | ------------------ |
| \\(S\\)           | 全局指令和系统约束          |
| \\(Q\\)           | 当前任务               |
| \\(H_t\\)         | 对话与执行历史            |
| \\(K_t\\)         | 已获取的外部知识           |
| \\(O_t\\)         | 当前环境观测与工具结果        |
| \\(A_t\\)         | 当前可用工具、Skill 及操作约束 |
| \\(\mathcal{P}\\) | 信息选择、压缩、组织和注入策略    |

对于自回归模型：

\\[ L(C_t)+B\_{\mathrm{out}} \leq B\_{\mathrm{window}} \\]

上下文构建的目标不是尽可能填满窗口，而是在有限预算中选择最有价值的信息。

进一步可以建立统一的系统优化目标：

\\[ \max\_{\mathcal{P},\pi} \mathbb{E}[U(y)] -\lambda_1 C\_{\mathrm{compute}} -\lambda_2 T\_{\mathrm{e2e}} -\lambda_3 C\_{\mathrm{retrieval}} \\]

这里的公式是本书的统一分析框架，而非某一篇论文的既定优化目标。

#### Context Budget 与 Context Packing

#### 上下文预算动态分配

![64K 窗口内各类上下文的预算分配](images/ScreenShot_2026-12-06_075559_456@2x.png)

教学仿真 · 单位 K Token

32K64K128K

全量加载

按需加载

总预算需求

**43K**

剩余预算

**21K**

4

3

8

12

8

8

系统指令与任务

4K

工具与技能

3K

历史状态

8K

外部知识

12K

工具执行结果

8K

生成预留

8K

按需加载不意味着所有信息都需要压缩，而是让任务相关的信息优先占用窗口。

本部分还需要覆盖信息选择、证据排序、重复内容消除、冲突证据处理，以及来源、版本和访问权限的保留。

#### Skill 与 Progressive Disclosure

Skill 建议放在知识管理，而不是单独作为 Prompt 工程介绍。

Skill 本质上是过程性知识的组织与按需加载机制。它与 RAG 不同，不只是帮助模型获得事实，还可以告诉模型如何执行特定类型的任务。

图16：Skill Progressive Disclosure 的分层知识供给机制。

![Skill Progressive Disclosure 的分层知识供给机制](images/ScreenShot_2026-12-06_094105_612@2x.png)

建议同时介绍 Dynamic Tool Loading、Tool Search、MCP Resources 和 Prompts。

但是不要展开 MCP 通信协议、Transport、Sandbox 或服务器开发，这些不是本节知识管理的核心。

### 上下文生命周期与模型仿真

#### 核心技术问题

Agent 执行几十轮甚至几百轮任务时，如何避免上下文无限增长、知识干扰和重复计算？

#### 上下文生命周期管理

图17：长程 Agent 的知识与上下文生命周期管理。

![长程 Agent 的知识与上下文生命周期管理](images/ScreenShot_2026-12-06_094115_490@2x.png)

建议从四类核心机制进行介绍。

#### Context Compression 与 Compaction

需要从信息表示变化和实际实现出发，区分三类压缩方法。

**Extractive Compression**

保留原文中的重要 Token 或证据片段。

**Abstractive Compaction**

将原始历史重新组织为结构化摘要。

**Latent Compression**

将输入编码为更短的连续向量表示，需要模型适配。

图18：三类上下文压缩方法的信息表示变化。

![三类上下文压缩方法的信息表示变化](images/ScreenShot_2026-12-06_094125_836@2x.png)

代表技术包括 LLMLingua、LLMLingua-2、AutoCompressor、ICAE、Context Summarization、Tool Result Clearing 等。

需要分析的不仅是压缩率，还包括关键证据保留率、多次压缩误差累积、压缩模型自身的开销。

#### Context Offloading 与 Reload

上下文卸载不等同于删除知识。

现代 Agent 可以将当前不需要的内容从 Active Context 中移除，同时保留文件路径、文档 ID 和相关摘要。

后续信息需求出现时，可以通过知识引用重新加载。

例如，写作 Agent 完成 reference.md 之后，不必在每轮正文生成中保留所有论文全文，而可以根据写作进度按需读取。

#### Context Isolation

图19：通过信息作用域降低任务干扰。真正的数据权限隔离还需要 Runtime 层的访问控制。

![通过信息作用域降低任务干扰。真正的数据权限隔离还需要 Runtime 层的访问控制](images/ScreenShot_2026-12-06_094136_074@2x.png)

本部分主要讲 Context Scoping、Task-local Context、Context Pollution，不重复多 Agent 的协商与通信协议。

#### Context Reuse 与 Prefix Caching

图20：共享前缀结构与计算状态复用。

![共享前缀结构与计算状态复用](images/ScreenShot_2026-12-06_094146_360@2x.png)

重点讲应用侧 Context Layout 如何影响 Prefill 计算量和 Prefix Cache Hit Rate。

\\[ L\_{\mathrm{new}} =L\_{\mathrm{input}}-L\_{\mathrm{cached}} \\]

需要注意，压缩上下文虽然减少了 Token 数量，但如果改变了原本可复用的前缀，也可能导致缓存失效。

因此，Context Compression 与 Context Reuse 存在真实的系统权衡。

RadixAttention、PagedAttention、Block Hash、Cache Eviction 等底层技术统一放到第14章。

## 贯穿案例：LLMSys Writing Agent

这是本次重构最重要的写作方式变化。

我建议不要在每个技术点中重新构造一个孤立的问答案例，而是让一个真实的长任务贯穿整个 4.3。

### 统一任务设计

任务设定：

> 给定《大模型系统》的全书目录、已有章节、写作规范和可用知识工具，让 Agent 完成一篇关于大模型 Attention 演进的技术文章，包括最新资料检索、技术原理分析、参考文献整理、正文撰写、计算仿真及图片生成。

选择 Attention 作为示例，而不是让 4.3 的案例继续解释 4.3 自身，可以减少自我引用，也方便引入真实的模型结构和计算公式。

图21：LLMSys Writing Agent 的完整知识环境。

![LLMSys Writing Agent 的完整知识环境](images/ScreenShot_2026-12-06_094157_854@2x.png)

### 贯穿整节的知识获取轨迹

下面这一组模拟执行步骤，应该分散融入前面五个小节，并在章节最后完整汇总。

#### 长程 Agent 知识获取轨迹

教学案例 · 展示每一步的知识需求、访问行为和上下文变化

1

**初始化任务**

Direct Access

需要了解章节定位及写作限制。

`read(AGENTS.md, book-toc.md)`

获得信息：全局约束、任务目标

2

**探索已有知识**

File Search

需要知道已有章节写了什么。

`glob() → grep() → read()`

获得信息：Attention 相关章节及重复边界

3

**发现外部知识需求**

Agentic Search

已有资料可能无法覆盖最新架构。

`web_search(latest attention architectures)`

获得信息：论文和工程文档候选列表

4

**读取原始论文**

Progressive Retrieval

摘要不足以确定模型内部结构。

`read_pdf(section, figures)`

获得信息：公式、结构图与模型配置

5

**核实冲突信息**

Evidence Grounding

不同资料中的 KV 维度定义不一致。

`search() → read_source_code()`

获得信息：统一后的模型参数与证据

6

**加载过程性知识**

Skill Loading

需要按全书规范生成计算仿真。

`load_skill(LLMSys-writing)`

获得信息：仿真方法、配图规范

7

**保存已确认知识**

Knowledge Persistence

后续无需每轮携带全部论文全文。

`write(reference.md, evidence)`

获得信息：引用、摘要、参数及来源

8

**重构工作上下文**

Context Management

检索历史与工具结果已占用大量窗口。

`compact() → offload()`

获得信息：任务状态及知识引用

9

**生成仿真与正文**

Observation Injection

需要验证计算公式与模型配置。

`python() → read(results)`

获得信息：计算结果、曲线和正文内容

10

**最终事实核查**

Just-in-Time Reload

需要核实关键数据是否与原文一致。

`reload(source_refs)`

获得信息：重新获得原始证据并修订

这个案例具备很强的完整性，因为它包含了几乎所有本节需要解释的技术：

| 执行行为            | 对应技术机制              |
| --------------- | ------------------- |
| 搜索本地目录与章节       | 原始知识访问              |
| 搜索最新论文          | Agentic Search      |
| 读取论文公式与架构图      | 多模态知识获取             |
| 比较多个信息来源        | 多跳检索与证据验证           |
| 加载写作规范          | Skill 与过程性知识        |
| 保存 reference.md | 知识持久化               |
| 卸载原始论文          | Context Offloading  |
| 重新核实原始资料        | Just-in-Time Reload |
| 执行仿真脚本          | 环境观测与信息注入           |

这个案例还可以在 4.4 继续使用，例如讨论 Agent 如何从本次写作经验中提取长期可复用的知识。不过，本节仅分析当前任务，不延伸到长期经验学习。

## 统一贯穿模型与计算分析

继续沿用全书已经建立的两种参考模型，而不是重新定义新的模型规模。

LLMSys-50B Dense

**50B**

模型类型

Dense Transformer

每 Token 激活参数

**约 50B**

LLMSys-500B-A40

**500B**

模型类型

MoE Transformer

每 Token 激活参数

**约 40B**

本节的计算重点并不是再次比较两种模型的内部结构，而是比较相同长任务在不同知识获取策略下产生的计算负载。

### 单轮上下文计算

对于主要参数化线性层，简化计算量为：

\\[ F\_{\mathrm{linear}}\approx 2P\_{\mathrm{active}}L\_{\mathrm{new}} \\]

实际 Attention 计算量则依赖模型采用的 Attention 架构。

以标准 Causal Full Attention 为例，设新输入长度为 \\(L_n\\)，已缓存前缀长度为 \\(L_c\\)，Query Head 数量为 \\(H_q\\)，Head Dimension 为 \\(d_h\\)，层数为 \\(N_l\\)，则 Attention 主体计算量可近似表示为：

\\[ F\_{\mathrm{attn}} \approx 4N_lH_qd_h \left( L_nL_c+\frac{L_n(L_n+1)}{2} \right) \\]

该公式仅用于标准 Attention 中 QK 和 AV 的主要矩阵乘法，不包含投影、Softmax 等额外操作。对于 MLA、稀疏 Attention 或混合架构，需要使用对应章节定义的计算公式。

### 长任务累计计算

假设 Agent 执行 \\(T\\) 次模型调用：

\\[ F\_{\mathrm{total}} = \sum\_{t=1}^{T} \left( F\_{\mathrm{linear},t} +F\_{\mathrm{attn},t} +F\_{\mathrm{decode},t} \right) \\]

另外还需要统计：

\\[ L\_{\mathrm{logical}} =\sum\_{t=1}^{T}L_t \\]

\\[ L\_{\mathrm{new}} =\sum\_{t=1}^{T}(L_t-L\_{\mathrm{cached},t}) \\]

两者分别代表逻辑累计输入量与实际需要重新计算的输入 Token 数。

这能够将上下文管理和第14章推理引擎自然连接起来。

### 上下文计算负载交互仿真

#### 两类贯穿模型的上下文计算量

简化线性层 FLOPs 模型，不含 Attention、通信、检索与压缩开销。假设每轮采用相同长度及复用率。

每轮原始输入长度

**64K Token**

上下文压缩率

**50%**

压缩后实际前缀复用率

**25%**

模型调用次数

**20 次**

每轮新计算 Token

**24.00K**

累计新计算 Token

**480.0K**

**50B Dense**

**48.00 PFLOP**

无压缩、无复用基线：128.00 PFLOP

**500B-A40 MoE**

**38.40 PFLOP**

无压缩、无复用基线：102.40 PFLOP

采用十进制 K Token 与 PFLOP 口径。实际 MoE 性能还取决于专家路由、通信及硬件效率，不能直接根据 FLOPs 判断延迟。

## 仿真与可视化实验设计

本节不能只有静态架构图，也不能只有简单的数据表。

建议将仿真划分为三类：

| 仿真层次     | 关注点                        | 输出形式              |
| -------- | -------------------------- | ----------------- |
| 算法机制     | 检索质量、索引成本、压缩损失             | 曲线、热力图、模型结构图      |
| Agent 行为 | 搜索轮次、知识源选择、状态变化            | Timeline、知识流图、堆叠图 |
| 系统性能     | Token、FLOPs、KV Cache、端到端延迟 | 成本曲线、Pareto 图     |

下面七组仿真建议作为完整的实验体系。曲线中的示意数值仅用于确定图形形式和教学目标，不能作为正式模型实验结果使用。

### 不同知识访问路线的对照实验

在统一知识库与任务集合中实现以下五种基线。

| 基线             | 实际执行方式                          |
| -------------- | ------------------------------- |
| Static RAG     | Embedding + ANN + Top-K         |
| Hybrid RAG     | BM25 + Vector Search + Reranker |
| Direct Search  | Grep + File Read                |
| Long Context   | 完整相关文档输入                        |
| Agentic Hybrid | 动态选择搜索与读取方式                     |

扫描变量包括知识库规模、知识更新比例、任务类型、查询复杂度和访问粒度。

#### 知识库规模与维护成本

解析计算示例 · 假设每天更新 10% 的知识片段

初次 Embedding 数量每日新增或更新 Embedding 数量

0300万600万900万1200万1K10K100K1M10M

实际成本还取决于增量更新方式、分块变化、索引维护和编码器吞吐。

推荐最终输出检索延迟曲线、知识更新成本曲线、不同任务的访问策略选择热力图，而不是预先规定 Agentic Search 必须优于向量检索。

### 检索深度与知识质量

#### Retrieval Top-K 与任务质量

假设性趋势数据，正式写作需要真实检索实验校准

Recall\@KPrecision\@KAnswer Accuracy

0%25%50%75%100%248163264

需要验证：随着检索深度增加，证据覆盖率与信息噪声如何共同影响任务质量。

还建议同步绘制 Chunk Size 与召回率曲线，以及 Reranker 候选数量与重排延迟曲线。

### 长任务中的知识访问轨迹

这是本节最有特色的一组可视化。

#### LLMSys Writing Agent 知识访问 Timeline

![写作 Agent 的文件、网络、Skill 与仿真访问时间线](images/ScreenShot_2026-12-06_094213_800@2x.png)

模拟执行日志 · 横轴为逻辑执行时间正式仿真应根据 Runtime 工具日志生成，观察模型推理、知识访问、等待和并行执行之间的关系。

建议进一步记录每次工具调用的输入、输出、数据大小、延迟以及触发原因。

### Active Context 与外部知识容量

#### 长任务中的上下文增长与重构

![直接追加、定期压缩和按需加载的上下文增长曲线](images/ScreenShot_2026-12-06_075719_497@2x.png)

合成教学示例 · 单位 K Token

直接追加全部历史

周期性 Compaction

按需加载与卸载

64K 窗口限制

03060901200123456781012141618202224262830

直接追加超过窗口容量的部分是反事实基线，真实系统必须截断、拒绝或重构输入。

还需要增加一张图，描述外部持久化知识与当前 Active Context 之间的变化。

#### 知识累计量与模型工作集

合成趋势示例 · 单位 K Token

外部知识累计量Active ContextWorking State

05511016522012345678910

知识容量可以持续增长，而模型当前可见的信息工作集保持相对有限。

这是非常重要的一组图，它将 Knowledge Management 与 Context Engineering 真正区分开来。

### 证据位置、上下文长度与信息干扰

#### 证据位置与上下文有效性热力图

![不同上下文长度与证据位置的示意热力图](images/ScreenShot_2026-12-06_094229_823@2x.png)

Lost in the Middle 现象的教学示意，不代表某个模型的测试结果实际实验需要固定必要证据，独立扫描证据位置、总长度、干扰信息数量和冲突信息比例。

这一实验应该用来解释为什么 Context Packing 不只是拼接 Token，而涉及信息排序与结构设计。

### 压缩率、证据保留率与上下文重载

#### 不同压缩策略的证据保留率

假设性趋势，需通过真实模型实验验证

直接截断证据抽取语义摘要

0%25%50%75%100%0%20%40%60%80%90%

这一组实验还需要加入 Reference-based Reload 对照策略。

对于被卸载的信息，如果能够通过知识引用恢复，就不应该只将其视为压缩信息损失，而应该同时分析恢复成功率、重新获取延迟与额外 Token 成本。

### 统一系统成本与质量 Pareto 分析

最终需要将不同知识访问方式和上下文管理策略映射到同一系统成本空间。

#### 知识增强策略的质量—成本比较

![多种知识访问策略的质量与计算成本示意](images/ScreenShot_2026-12-06_075731_218@2x.png)

示意性散点图，不代表实验排名正式实验需要分别比较不同任务类型下的 Pareto Frontier，而非预设某种方案全面最优。

端到端成本可以按照以下阶段进行拆解：

\\[ \begin{aligned} T\_{\mathrm{e2e}}={}& T\_{\mathrm{search}} +T\_{\mathrm{read}} +T\_{\mathrm{rerank}}\\\ &+T\_{\mathrm{context}} +T\_{\mathrm{prefill}} +T\_{\mathrm{decode}} \end{aligned} \\]

以上是串行假设。具有异步工具调用和并行搜索的系统，需要按实际关键路径计算端到端延迟。

## reference.md 参考资料规划

建议现有 reference.md 不再沿用「高级检索与上下文工程」「RAG 与检索增强生成」「Prompt、Tool 与 Skill 工程」三个主题，而是与新版正文五个小节一一对应。

下表以此前讨论的论文、官方资料及用户提供的参考材料为基础进行重新归类，本轮不把资料整理等同于逐篇重新核实全文。

| 对应小节         | 核心参考资料                                                                                                                                                  | 阅读重点                         |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| 知识表示与信息获取    | [Context Engineering Survey](https://arxiv.org/abs/2507.13334?utm_source=chatgpt.com)                                                                   | 上下文获取、处理与管理                  |
| 知识表示与信息获取    | [Effective Context Engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents?utm_source=chatgpt.com)               | Just-in-Time Retrieval、知识工作集 |
| 知识检索与访问机制    | [RAG](https://arxiv.org/abs/2005.11401?utm_source=chatgpt.com)                                                                                          | 参数化知识与非参数化知识                 |
| 知识检索与访问机制    | [DPR](https://arxiv.org/abs/2004.04906?utm_source=chatgpt.com)                                                                                          | Dense Retrieval、Bi-Encoder   |
| 知识检索与访问机制    | [ColBERT](https://arxiv.org/abs/2004.12832?utm_source=chatgpt.com)                                                                                      | Late Interaction             |
| 知识检索与访问机制    | [Late Chunking](https://arxiv.org/abs/2409.04701?utm_source=chatgpt.com)                                                                                | 分块与上下文表示                     |
| 知识检索与访问机制    | [Microsoft GraphRAG](https://arxiv.org/abs/2404.16130?utm_source=chatgpt.com)                                                                           | 实体关系及全局知识组织                  |
| 知识检索与访问机制    | [ColPali](https://arxiv.org/abs/2407.01449?utm_source=chatgpt.com)                                                                                      | 视觉文档检索                       |
| 知识检索与访问机制    | [VideoRAG](https://arxiv.org/abs/2502.01549?utm_source=chatgpt.com)                                                                                     | 长视频多模态知识                     |
| 知识检索与访问机制    | [Re-Imagen](https://arxiv.org/abs/2209.14491?utm_source=chatgpt.com)                                                                                    | 检索增强图像生成                     |
| 知识检索与访问机制    | [RAG or Long-Context LLMs?](https://arxiv.org/abs/2407.16833?utm_source=chatgpt.com)                                                                    | 长上下文与检索的取舍                   |
| Agent 主动知识获取 | [IRCoT](https://arxiv.org/abs/2212.10509?utm_source=chatgpt.com)                                                                                        | 推理与检索交替                      |
| Agent 主动知识获取 | [Self-RAG](https://arxiv.org/abs/2310.11511?utm_source=chatgpt.com)                                                                                     | 自适应知识获取                      |
| Agent 主动知识获取 | [Search-R1](https://arxiv.org/abs/2503.09516?utm_source=chatgpt.com)                                                                                    | 搜索与推理策略                      |
| Agent 主动知识获取 | [A-RAG](https://arxiv.org/abs/2602.03442?utm_source=chatgpt.com)                                                                                        | 分层知识访问接口                     |
| Agent 主动知识获取 | [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling?utm_source=chatgpt.com)                                              | 工具调用与结果注入                    |
| 知识管理与上下文构建   | [Agent Skills Specification](https://agentskills.io/specification?utm_source=chatgpt.com)                                                               | 技能组织与按需加载                    |
| 知识管理与上下文构建   | [Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents?utm_source=chatgpt.com) | 长任务状态与知识持久化                  |
| 知识管理与上下文构建   | [MCP Specification](https://modelcontextprotocol.io/specification?utm_source=chatgpt.com)                                                               | Resources、Tools、Prompts      |
| 上下文生命周期      | [Lost in the Middle](https://arxiv.org/abs/2307.03172?utm_source=chatgpt.com)                                                                           | 长上下文中的证据位置影响                 |
| 上下文生命周期      | [LLMLingua](https://arxiv.org/abs/2310.05736?utm_source=chatgpt.com)                                                                                    | 输入 Token 压缩                  |
| 上下文生命周期      | [LLMLingua-2](https://arxiv.org/abs/2403.12968?utm_source=chatgpt.com)                                                                                  | 高效上下文压缩                      |
| 上下文生命周期      | [SGLang](https://arxiv.org/abs/2312.07104?utm_source=chatgpt.com)                                                                                       | 结构化生成与前缀复用                   |
| 上下文生命周期      | [vLLM Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/?utm_source=chatgpt.com)                                                     | 输入布局与缓存复用边界                  |

后续补充资料的优先级应该是现代 Coding Agent 的原始知识搜索、多知识源 Agentic Search、知识卸载与重载机制，以及长程 Agent 的 Runtime 工程实现，而不是继续大量搜集传统 RAG 变体。

## 最终 PLAN（可直接用于后续写作）

以下是整合后的独立版本，可以作为下一阶段 reference.md 与 main.md 重构的统一依据。

**核心技术问题**　大模型在固定参数与有限上下文预算下，如何主动获取、组织、管理和使用外部知识，支撑长程任务的持续推理与执行。

**技术演进主线**　参数化知识 → 固定式检索增强 → 长上下文与多种知识访问机制 → Agent 主动知识获取 → 动态知识与上下文生命周期管理。不同知识增强路线长期共存，不简单定义为相互淘汰。

**贯穿案例**　以 LLMSys Writing Agent 完成 Attention 演进技术章节为例，贯穿本地知识探索、互联网搜索、论文阅读、证据验证、Skill 加载、知识持久化、上下文构建、压缩、卸载与重新获取的完整过程。

**贯穿模型**　LLMSys-50B Dense 与 LLMSys-500B-A40 MoE。在相同知识库、任务目标和质量约束下，分析不同知识获取与上下文管理机制产生的检索开销、累计 Token、Prefill 计算、KV Cache 与端到端延迟。

### 知识表示与信息获取

- 参数化知识与非参数化知识。
- 事实性、过程性、关系性、状态性及多模态知识。
- 外部知识的文本、向量、图、结构化数据及连续特征表示。
- 从 Naive RAG、Long Context 到 Agentic Search 的技术演进。
- 知识获取控制权、知识访问时机及信息粒度的变化。
- LLM、VLM、Diffusion、语音及世界模型的外部条件增强。

**核心原理**　统一建立模型参数、外部知识与动态上下文之间的条件计算关系。

**核心图示**　知识增强总体架构；知识获取技术演进；参数化知识与非参数化知识；Vector Database 的架构角色变化。

### 知识检索与访问机制

- 传统 RAG 的离线知识构建与在线检索生成。
- Fixed-size、Semantic、Hierarchical 与 Late Chunking。
- Sparse、Dense、Multi-vector Representation。
- BM25、Dense Retrieval、ANN、HNSW、IVF-PQ。
- Hybrid Search、RRF、Bi-Encoder、Cross-Encoder、ColBERT。
- Vector Database 的核心功能、局限与架构演进。
- File System、Glob、Grep、Regex、倒排索引、AST 与 LSP。
- Long Context、Document-level Retrieval、原始文档读取。
- SQL、Graph Query、GraphRAG 与 API Query。
- 文本、图像、视频、语音与多模态条件检索。

**核心原理**　详细解释知识表示、相似度计算、近似搜索、候选融合、重排序与原始知识访问的数据结构及计算过程。

**核心图示**　RAG 端到端架构；Bi-Encoder、Cross-Encoder 与 Late Interaction；原始文件搜索；不同知识读取粒度；向量和图检索；多模态知识增强。

**仿真分析**　知识库规模与索引容量；Chunk Size；Recall\@K、Precision\@K；检索深度与任务质量；知识更新成本；不同知识访问方式的质量与效率。

### Agent 主动知识获取

- 从 Static RAG 到 Multi-hop Retrieval 与 Agentic Search。
- 信息需求判断与知识缺口。
- Tool Calling 的模型生成、结构化输出与 Runtime 执行。
- Query Rewriting、Query Decomposition、Iterative Retrieval。
- IRCoT、Self-RAG、CRAG、Search-R1、A-RAG。
- Web Search、File Search、Tool Search 与多知识源选择。
- Just-in-Time Retrieval 与分层知识获取。
- 证据充分性、来源核查、冲突处理和搜索停止条件。
- 搜索、读取、验证、上下文更新与继续推理的执行闭环。

**核心原理**　从 Token 生成和 Runtime 两个层面解释 Agent 为什么产生知识获取动作、工具如何执行、结果如何重新进入模型。

**核心图示**　静态检索、多跳检索与主动检索对比；模型与工具调用边界；分层知识访问接口；长程 Agent 知识获取轨迹。

**仿真分析**　检索轮次、知识访问粒度、证据覆盖率、工具调用数量、访问延迟及不同策略的任务完成率。

### 知识管理与上下文构建

- Knowledge Store、Knowledge Index 与 Knowledge Reference。
- Active Context、Working State、Local Knowledge 与 External Environment。
- 知识发现、获取、验证、组织、持久化与引用。
- Context Engineering 的统一信息构成。
- Context Budget、Context Selection、Context Packing。
- 知识来源、版本、权限与信息可信度。
- Skill、Dynamic Tool Loading 与 Progressive Disclosure。
- MCP Resources、Prompts 与知识访问接口。
- 多模态知识粒度与上下文组织。

**核心原理**　区分外部知识空间与当前信息工作集，解释如何利用知识引用、结构化状态及按需加载控制模型输入。

**核心图示**　Agent 知识层次结构；知识管理与上下文构建；上下文预算分配；Skill 分层加载；LLMSys Writing Agent 知识环境。

**仿真分析**　知识库容量与 Active Context；Skill 数量与上下文开销；信息预算分配；全量加载与动态加载对比。

### 上下文生命周期与模型仿真

- Context Window、Effective Context、Context Rot。
- Lost in the Middle 与证据信息干扰。
- Extractive Compression、Abstractive Compaction、Latent Compression。
- LLMLingua、AutoCompressor、ICAE。
- Context Offloading、Knowledge Reference 与 Reload。
- Context Isolation、Context Scoping、Context Pollution。
- Stable Prefix、Dynamic Suffix 与 Context Reuse。
- 上下文压缩、知识重载与缓存复用之间的关系。
- LLMSys 两种参考模型的完整长任务计算负载。

**核心原理**　建立有限窗口下的上下文生命周期管理，分析知识质量、输入长度、压缩成本、重载成本、Prefill 计算及 KV Cache 的耦合关系。

**核心图示**　知识生命周期；压缩前后的信息表示变化；上下文隔离；共享前缀；长任务知识访问时间线；Active Context 与外部知识容量变化。

**仿真分析**　上下文长度动态曲线；Compaction 锯齿曲线；证据位置热力图；压缩率与证据保留率；知识重新获取开销；两种参考模型累计 Token 与 FLOPs；系统质量—成本 Pareto Frontier。

**章节边界**　第二章负责基础模型架构；第三章负责知识获取策略的训练；4.2 负责任务规划与推理决策；4.3 负责外部知识获取及当前任务的上下文管理；4.4 负责长期记忆与经验学习；4.5 负责多 Agent 协同；第14章负责底层推理缓存和计算优化；第15章负责 Agentic Infra 及知识访问基础设施。

正式进入正文写作前，还需要完成三项核实：参考文献的原始技术细节、两个参考模型的完整计算配置，以及仿真任务的真实数据与日志。本次提供的是完整的章节规划和教学图示，没有执行真实模型 Benchmark，也没有直接修改仓库文件。

我希望读者读完整节之后，最终能够建立这样一种认知：

**模型参数决定了模型已有的能力，外部知识环境决定了模型能够获取的信息，而上下文管理决定了模型当前能够有效使用哪些信息。**
