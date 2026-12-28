<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.7 Agent 与 Memory

## 本轮整合计划与依据

**图文分工**　state-lifetime 上半图按执行、任务、工作区、知识划分恢复边界，下半图用 T42 时区偏差区分核验后的知识与模型发布。

**原课件对照**　ZOMI，[05Challenge.pdf，第 15、23 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/05Challenge.pdf#page=15)的日志和业务数据回流按 T42 的时间戳校验分成知识发布和后训练采样。对照[08Future.pdf，第 11、17 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/08Future.pdf#page=11)收束本章。

从 T42 的任务日志追到沙箱文件、外部挂载、版本和工具回执。[Filestore agent volumes](https://cloud.google.com/blog/products/storage-data-transfer/filestore-agent-volumes) 以 2026-11-09 更新为准。[OpenAI Sandboxes](https://developers.openai.com/api/docs/guides/agents/sandboxes) 的挂载条目单独恢复。两者语义分开说明，扩展 shared-task 教学图，沿用企业节点图的设备。以 一波 64 项任务比较 75% 和 100% 远端命中。

---

**大纲范围**　RAG 知识数据和向量索引；Agent 长短期记忆、Experience、执行轨迹与任务快照；多 Agent 共享数据及任务状态。计划占全章 5%，只讨论持久化、共享与恢复。

# **7.7 Agent 与 Memory：章节规划与写作建议**

## **一、总体评价：8/10**

我阅读了你提供的 `reference.md`，这节目前的方向是正确的，尤其是将范围限定在**持久化、共享与恢复**，而不是重新讲解 RAG 和 Agent 算法。

但是，作为第七章 AI 存储系统的最后一节，目前的内容还存在一个比较明显的问题：**偏向 Agent 软件框架和数据管理，而没有充分体现存储系统的架构、硬件层次以及 I/O 负载的变化。**

具体来说：

- **RAG 知识存储**：有向量索引，但缺少 DRAM、NVMe SSD、分布式对象存储之间的分层关系。
- **Agent 记忆存储**：有记忆分类，但缺少不同数据的生命周期、容量、访问频率和持久化要求。
- **多 Agent 共享存储**：有任务恢复案例，但缺少共享数据、私有状态、并发写入与版本一致性的存储架构。
- **真实架构图不足**：目前的参考资料主要来自算法论文和软件框架，应该增加实际向量数据库、分层存储系统的原始架构图。
- **缺少定量分析及实验**：尚未建立知识规模、存储容量、访问延迟和任务恢复成本之间的关系。

不过，我不建议大幅扩充篇幅。原先占第七章约 5% 的规划基本合理，可以继续维持。

## **二、本节真正应该讲什么？**

前面几节已经覆盖了 AI 系统的主要存储对象，而 7.7 应该进一步回答：当大模型从单次推理走向持续运行的 Agent 系统时，存储系统会发生什么变化？

第七章的存储对象演进：从训练状态、推理状态扩展到外部知识和长期任务状态。介质映射为典型示意，并非固定部署方式。

Agent 带来的不是一种全新的物理存储介质，而是四种新的系统负载：

1. **知识外部化**：模型知识不再完全依赖模型权重，外部文档、多模态数据和索引成为推理的数据来源。
2. **状态长期化**：一次推理结束后，任务状态、经验及工具执行结果仍需要保留。
3. **数据共享化**：多个 Agent 需要读取共同知识、交换任务产物并维护各自状态。
4. **访问动态化**：不同于模型权重相对规律的访问，知识检索、工具调用和任务状态读写具有更强的随机性和突发性。

这四点应该成为全文的技术主线。

## **三、建议调整后的章节目录**

建议采用 **4 个二级标题**，不再细分过多三级目录。

## **7.7 Agent 与 Memory**

1\. Agent 系统的存储架构

知识数据、执行状态、长期记忆、任务产物与分层存储

2\. RAG 知识与向量索引存储

数据组织、索引容量、DRAM/SSD 分层、存算分离

3\. Agent 记忆与任务状态存储

记忆持久化、Experience、Checkpoint、增量日志与恢复

4\. 多 Agent 共享存储

共享知识、私有状态、任务产物、版本控制与一致性

### **1. Agent 系统的存储架构（15%）**

开篇直接给出完整 Agent 系统的存储架构图，而不是介绍 Agent 或 RAG 的基本概念。

建议作为本节开篇的技术主线图。四类存储对象是逻辑分类，可共享底层存储设施，不一定需要四套独立系统。

重点回答三个问题：

- Agent 产生和读取哪些数据？
- 哪些数据可以重新计算，哪些必须持久化？
- 不同数据应该放在哪一层存储中？

这里还应当简单区分四类容易混淆的数据。

| 数据对象                | 核心作用      | 丢失后的影响   |
| ------------------- | --------- | -------- |
| KV Cache            | 加速推理      | 通常可以重新计算 |
| Knowledge           | 提供外部知识    | 可能丢失原始知识 |
| Memory / Experience | 保留历史信息与经验 | 丢失跨任务积累  |
| Agent Checkpoint    | 保存任务执行进度  | 无法正确恢复任务 |

尤其需要强调：**Agent Memory 不等于 GPU Memory，Agent Checkpoint 也不等于训练 Checkpoint。**

### **2. RAG 知识与向量索引存储（35%）**

这是本节最值得展开的部分，因为它与实际存储硬件和 I/O 性能的关系最直接。

#### **2.1 知识数据如何组织**

[A beginner's guide to building a Retrieval Augmented Generation (RAG) application from scratch](https://images.openai.com/static-rsc-4/fIomv84CeWNSrbe45oHCTgg3y9Gqb70VH8xbjLcdfmIWueP6EtZ2uE5tr2MELZlbiz_NT11DvtB_NfGVrki26f8mbiV51lE6MjrmvTZzaGLOjEcYEeY0jM_aGay2BxqtT_M4csjHoIwRmv6hS3CHI-Hr92nGbN-YkDv9HaAyD3E?purpose=inline)

[learnbybuilding.ai](https://learnbybuilding.ai/tutorial/rag-from-scratch/?utm_source=chatgpt.com)

推荐论文原图：RAG，NeurIPS 2020，Figure 1。[论文原文](https://arxiv.org/abs/2005.11401?utm_source=chatgpt.com)

原始 RAG 论文使用外部文档向量索引作为非参数化知识存储。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+1



但是本节应当沿着论文架构图，进一步追踪数据在存储系统中的实际形态：

**原始知识数据**

PDF、网页、图片、音频、视频

对象存储

**知识切片与元数据**

Chunk ID、文档版本、来源、时间戳

文档 / 元数据存储

**Embedding 向量**

文本向量、视觉向量、音频向量

DRAM / SSD

**向量索引**

HNSW、IVF、DiskANN 等

DRAM / SSD

**检索结果**

Top-K 文档与原始内容引用

Agent 上下文

不要只讲文本 RAG，也要纳入多模态知识的存储形态：

- 图像：原始图像、视觉 Embedding、区域特征。
- 视频：原始视频、关键帧、时间切片、视频 Embedding。
- 音频：原始音频、时间片段、音频 Embedding。
- 知识图谱：实体、关系、属性和原始证据引用。

不需要展开 GraphRAG、视频 RAG 等算法，只需说明它们带来的数据组织和存储访问差异。

#### **2.2 向量存储容量**

建立最基本的容量模型：

\\[ S\_{\mathrm{embedding}}=N\times d\times b \\]

考虑索引结构、元数据、副本之后：

\\[ S\_{\mathrm{total}}=r(S\_{\mathrm{embedding}} +S\_{\mathrm{index}}+S\_{\mathrm{meta}}) \\]

其中 \\(S\_{\mathrm{index}}\\) 仅计算额外的索引结构空间，避免重复计算索引内部已包含的向量数据；原始文档容量还需要单独核算。

以向量维度为 1024 的知识库为例：

### **向量知识库存储容量**

向量数量

**10 百万条**

向量维度1024

副本数

123

FP32

40.96 GB

FP16

20.48 GB

INT8

10.24 GB

理论原始向量容量，采用十进制 GB，不含额外索引结构、量化参数、元数据及原文。不同精度的检索准确率不一定相同。

这部分可以使用 Faiss 的官方资料作为索引容量的计算依据。例如 IndexFlat 的基础空间为每条向量 \\(4d\\) 字节，而 HNSW 还需要存储额外的图连接结构。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



#### **2.3 DRAM 与 SSD 分层索引架构**

这是原大纲中最应该补充的知识点。

**DRAM 内存索引**

检索工作集主要驻留内存，容量受 DRAM 约束。

**SSD 分层索引**

通过压缩表示、热点缓存以及 SSD 按需访问扩大知识库容量。

**重点推荐 DiskANN。**

DiskANN 在 NeurIPS 2019 的论文中，展示了在 64 GB DRAM 和 SSD 的单节点系统上进行十亿规模向量检索的能力。它是一个非常适合说明向量索引如何突破内存容量限制的真实研究案例。

[image](https://www.google.com/s2/favicons?domain=https://www.microsoft.com\&sz=32)

microsoft.com



这里与传统存储系统不同的核心问题是：

- 向量检索产生不规则的索引访问。
- SSD 的随机读取延迟与 IOPS 会影响检索效率。
- 热点缓存、索引压缩和并行读取能够缓解 I/O 瓶颈。
- 需要在容量、Recall、QPS、P99 延迟和成本之间进行权衡。

不要深入推导 HNSW 和 DiskANN 的算法细节，而是关注两者的存储布局及数据访问路径。

#### **2.4 分布式向量数据库架构**

[Milvus Architecture Overview | Milvus Documentation](https://images.openai.com/static-rsc-4/-FXRYXdzJ7FvBJzO2J_nrru9Abkn_gtki8fAfQY03ovcz6hc9yrvN8cIliF4Au9-hdwZGNObYMUwj94vEdy_yPpUR1b87HOUf9V8iZI1jR4Lg_GeOZwXpLicm8Sr4aYoAH7k8Tt3oPqSR5HTpDm3zNxRL8LVITlyGrbJzsAU6-Q?purpose=inline)

[milvus.io](https://milvus.io/docs/architecture_overview.md?utm_source=chatgpt.com)

推荐使用 Milvus 官方 Architecture Overview 中的原始架构图。

Milvus 是这里比较合适的工程案例，其架构将查询计算、数据处理与持久存储分离，通过对象存储保存数据和索引，并利用 WAL 和元数据存储支持持久化与恢复。

[image](https://www.google.com/s2/favicons?domain=https://milvus.io\&sz=32)

Milvus Documentation+2



建议围绕原图说明两条数据通路：

- **写入通路**：文档 → Embedding → WAL → 数据分段 → 索引构建 → 对象存储。
- **读取通路**：查询 → 查询节点 → 内存或本地缓存 → 必要时访问底层数据、索引文件 → 返回检索结果。

这就很好地把 7.1 存储介质、7.3 分布式存储与 AI I/O 串联起来。

### **3. Agent 记忆与任务状态存储（30%）**

这一部分不要再次介绍 Agent 短期记忆、长期记忆的算法，而是重点讲**记忆数据的生命周期和任务状态持久化机制**。

Agent 数据的生命周期示意。持久化、经验提取与归档均由策略决定，并非所有工作状态都会逐级转换。

建议重点说明：

- **Checkpoint**：保存任务执行状态与进度。
- **Event Log**：记录任务事件以及工具调用结果。
- **Memory Store**：跨任务保留长期记忆。
- **Experience Store**：保存经过筛选的经验、历史任务及其反馈。
- **Artifact Store**：保存代码、文档、图像、视频等任务产物。

LangGraph 的 Checkpointer 和 Store 正好对应线程内任务状态持久化与跨线程长期数据保存，可以作为实际系统案例。

[image](https://www.google.com/s2/favicons?domain=https://docs.langchain.com\&sz=32)

Docs by LangChain



另一个值得加入的工程案例是 Anthropic 的长时运行 Agent Harness。它利用进度文件和 Git 历史帮助 Agent 在新的上下文窗口中延续工作。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

anthropic.com



需要明确区分：

**恢复 Agent 任务，并不是恢复整个大模型推理现场。**

可以丢弃原有 KV Cache，但必须保留已经完成的任务进度、工具调用结果和相应的产物引用。

### **4. 多 Agent 共享存储（20%）**

多 Agent 的逻辑共享存储架构：共享知识与产物，同时隔离各 Agent 的私有执行状态。

原大纲中两个 Agent 共同完成报告的案例值得保留，而且可以贯穿全文。

主要讨论：

- 多 Agent 如何共享同一份知识库，而不复制所有外部知识。
- 并发写入任务产物时，如何保证版本一致性。
- 一个 Agent 发生故障后，另一个 Agent 能否接续任务。
- 如何避免任务恢复时重复产生外部副作用。

A2A 协议中的 Task、Message、Artifact 可以作为数据对象分类的参考，但 A2A 本身并不提供底层存储一致性保证。

[image](https://www.google.com/s2/favicons?domain=https://a2a-protocol.org\&sz=32)

A2A Protocol



这里可以增加 Temporal 的 Event History 作为持久化事件与状态回放的工程参考。需要注意，保存事件和 Checkpoint 并不自动保证工具调用的 Exactly-Once，外部操作仍需通过幂等键、状态查询或事务机制处理重复执行问题。

[image](https://www.google.com/s2/favicons?domain=https://docs.temporal.io\&sz=32)

Temporal Documentation+1



## **四、推荐增加的第三方原图**

这节不需要再重复大量 SSD、CXL、HBF 的物理硬件产品图，这些在前面已经有专门章节。更应该使用**真实存储系统架构图、数据布局图和论文性能曲线**。

[减少 95% 资源的向量搜索 | 使用云搜索的 DiskANN_vamana图-CSDN博客](https://images.openai.com/static-rsc-4/Za4X50MbuNZdndT4JjeScTc2K2_UXblLtHisxxXsRv6t0hJe4oG-3CglQKWjBzABwY6epYQuO0jUx8f6pdwsXHG9GMH7pIWFyTGBUIvwIpNFulzyF4SZhYOPlnKtx6msgqhqtvWLEJqHXi9viX6AZPtbLnaGomlVdTmeZC8iDd0?purpose=inline)

**1. Microsoft DiskANN**

重点推荐

展示十亿级向量如何突破 DRAM 容量限制，以及 SSD 索引的性能权衡。\
[微软原始论文](https://www.microsoft.com/en-us/research/publication/diskann-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node/?utm_source=chatgpt.com)

[Milvus Architecture Overview | Milvus Documentation](https://images.openai.com/static-rsc-4/-FXRYXdzJ7FvBJzO2J_nrru9Abkn_gtki8fAfQY03ovcz6hc9yrvN8cIliF4Au9-hdwZGNObYMUwj94vEdy_yPpUR1b87HOUf9V8iZI1jR4Lg_GeOZwXpLicm8Sr4aYoAH7k8Tt3oPqSR5HTpDm3zNxRL8LVITlyGrbJzsAU6-Q?purpose=inline)

**2. Milvus 分布式存储架构**

重点推荐

真实的向量数据库存算分离架构，重点解释对象存储、元数据、WAL 和查询节点。\
[官方架构文档](https://milvus.io/docs/architecture_overview.md?utm_source=chatgpt.com)

[summary](https://images.openai.com/static-rsc-4/1jER2pyQtNT79NT56Ibc2rNhokHifisfQd5CRSuN6I32mDNMgCdpaCEoXkp1ZuVUUO5y4O6hD2_JSl_nH1LCkKOQYV_rEv0HwhLep1CSVYpbk8tlMPlqZTkLZOgnTLEcRFrtTRuAKfajW2W_cRpv0_ybPgWcAjS3TOXH31OLxMw?purpose=inline)

**3. RAG 原始模型架构**\
解释模型参数与外部知识索引之间的联系。\
[NeurIPS 论文原文](https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf?utm_source=chatgpt.com)

[How Durable Execution works | Temporal](https://images.openai.com/static-rsc-4/zGazqvyf3LpH6-D4xUgf73yb9qB-Ze7e4wLSpGb9lEy63xg3JqPGZqXnYWnad6OkvBZ8KTFK9dAohAOfxiwRNyTnFRw8gV1GiKaA4JfBqIgELT-m90GU1UoLxTLW5HSwmjmBDEc_8zAzEPHD-nQXrgXdVD8Q1AN5yS_XqtDv7Ao?purpose=inline)

**4. Temporal 持久化任务架构**\
解释执行事件如何被持久化，以及任务故障后的状态回放机制。\
[官方技术文档](https://docs.temporal.io/workflow-execution/event?utm_source=chatgpt.com)

上述图片预览用于辅助选图，正式写作时应当由 Codex 从原始论文或官方文档中核对并提取对应原图，检查图片的引用许可及版本。

建议全文控制在 **4～6 张架构与原理图，再加上两个实验的可视化图组**。

## **五、两个仿真实验建议**

### **实验一：知识库规模与分层存储性能**

**实验目的：** 为什么大规模 RAG 知识库需要 DRAM + SSD 分层存储，而不是无限增加 DRAM？

实验变量：

- 向量数量：100 万、1000 万、1 亿、10 亿。
- 向量维度：768、1024、1536。
- 向量精度：FP32、FP16、INT8。
- DRAM 容量与热点缓存命中率。
- SSD 随机读取延迟与 IOPS。

建议生成三个子图。

**图 A：知识库规模与向量容量**

FP32FP16INT8

0 GB1500 GB3000 GB4500 GB1M10M100M1B

基于 1024 维向量的理论计算，不包含索引开销和副本。

**图 B：热点命中率与平均存储访问延迟**

0 μs30 μs60 μs90 μs120 μs0%20%40%60%80%90%99%100%

单次访问的简化模型：假设 DRAM 访问为 0.1 μs、SSD 为 100 μs。该曲线不是完整向量检索延迟，也不是 P99 实测值。

**图 C：索引存储结构变化**

展示不同规模下索引从内存驻留向分层存储演进。

如果具备条件，可以通过 Faiss 或 DiskANN 进行小规模真实实验，测量 Recall\@K、QPS、P50/P99 延迟，理论容量曲线和实际性能曲线分开呈现，不要直接把小规模性能外推为十亿级性能。

### **实验二：Agent 持久化与故障恢复成本**

**实验目的：** 在长时间、多步骤的 Agent 任务中，Checkpoint 和增量日志如何降低重复计算、工具调用与恢复开销？

对比三种策略：

1. 不持久化，发生故障后重新执行。
2. 周期性保存完整 Checkpoint。
3. Checkpoint + 增量事件日志。

### **Agent 任务故障恢复模拟**

故障发生位置

**第 73 步完成后**

Checkpoint 间隔（步）

5102050

无持久化

重执行 73 步

周期 Checkpoint

重执行 3 步

Checkpoint + 完整事件日志

重执行 0 步

可恢复进度

需重新执行

尚未完成

故障位置

假设每个已完成步骤的结果均可被完整事件日志持久化，且回放正确。日志回放自身仍有开销，因此零步重执行不代表零恢复延迟。

最终建议生成：

- **恢复成本曲线**：Checkpoint 间隔与重新执行计算量的关系。
- **存储写入量曲线**：完整快照与增量日志的累计写入量对比。
- **执行时间轴**：故障、状态恢复、日志回放、任务继续执行的过程。

这样两个实验分别对应本节的两个核心技术问题：**知识存储的容量与性能、Agent 状态存储的可靠性与恢复成本。**

## **六、可直接交给 Codex 的修改 Prompt**

请重新规划 LLMSys 第 7.7 节《Agent 与知识存储》的 reference.md，并据此制定文章 PLAN。

### 1. 章节定位

本节属于第七章 AI 存储系统，重点不是重新介绍 RAG、Agent Memory、多 Agent 协同等算法，而是从存储系统角度讨论 Agent 带来的知识外部化、状态长期化、数据共享化和动态 I/O 负载。

保留原 reference.md 中已有的论文、官方文档和双 Agent 任务恢复案例。

### 2. 调整章节结构

采用以下四个二级标题，尽可能减少零碎的三级标题。

**1 Agent 系统的存储架构**

- 开篇提供完整的 Agent 存储系统技术架构图。
- 区分知识存储、记忆存储、任务状态存储、产物存储。
- 说明 DRAM、NVMe SSD、分布式对象存储与归档存储之间的关系。
- 区分 KV Cache 与 Agent 持久化状态。

**2 RAG 知识与向量索引存储**

- 使用 RAG 原始论文 Figure 1。
- 介绍原始文档、Chunk、Embedding、索引、元数据的物理存储组织。
- 兼顾文本、图像、视频、音频等多模态知识存储。
- 建立向量及索引容量计算模型。
- 重点增加 DRAM/SSD 分层索引架构，使用 DiskANN 原始论文和性能曲线。
- 使用 Milvus 官方架构图，讲清楚存算分离、WAL、对象存储和冷热数据加载机制。
- 重点说明数据访问路径、随机 I/O、容量、延迟与检索质量的关系。

**3 Agent 记忆与任务状态存储**

- 说明短期工作状态、长期记忆、Experience、执行日志、Checkpoint 和任务产物的生命周期。
- 区分可重新计算的数据与必须持久化的数据。
- 引用 LangGraph Persistence、Anthropic 长时运行 Agent Harness 等实际工程案例。
- 说明完整快照、增量日志、故障恢复和任务状态回放。

**4 多 Agent 共享存储**

- 使用原大纲中的双 Agent 协作案例贯穿全文。
- 说明共享知识库、私有任务状态、共享任务产物的存储架构。
- 说明任务 ID、数据版本、访问权限、并发写入与幂等恢复。
- 引用 A2A 数据对象和 Temporal Event History，但不展开通信协议或工作流框架实现。

### 3. 图形要求

- 优先采用 RAG、DiskANN、Milvus、Temporal 等论文或官方文档的原始图。
- 标明原图来源、论文 Figure 编号或官方文档版本，并检查引用许可。
- 不要重复前面章节已经介绍过的 SSD、CXL、HBM 等硬件产品图。
- 自绘图主要用于串联完整存储架构、数据访问路径和任务恢复过程。
- 背景白色或透明，减少装饰性图标、表格和重复流程图。

### 4. 实验要求

只保留两个实验：

实验一：向量知识库规模与 DRAM/SSD 分层存储性能。生成容量曲线、缓存命中率与 I/O 延迟曲线、分层存储结构变化图。有条件时进行小规模真实向量检索测试。

实验二：Agent Checkpoint 与事件日志故障恢复。对比无持久化、周期快照、快照加增量日志三种策略，生成存储写入量曲线、重复计算与工具执行成本曲线、故障恢复时间轴。

所有实验注明参数、假设、数据来源，区分理论计算、仿真结果和真实测试，不得编造实测数据。

### 5. 内容边界

- RAG、Memory、Experience 的算法原理留给 Agent 算法章节。
- 存储介质原理留给 7.1 和 7.2。
- 分布式存储通用原理留给 7.3。
- KV Cache 的压缩、调度和卸载留给 7.6 及后续推理软件章节。
- Agent Sandbox、工具执行环境和调度机制留给 Agentic Infra 章节。

维持本节较短篇幅，不将其扩展为独立的向量数据库或 Agent 软件框架教程。

先完成 reference.md 和独立 PLAN，完成资料和原图核验，达到 PLAN/READY 后再进入正文撰写。

## **七、总结**

我认为这节最重要的修改只有三个：

1. **强化 RAG 知识存储的硬件与系统架构**，特别是 DiskANN、Milvus、DRAM/SSD 分层索引。
2. **将 Agent Memory 从算法概念转化为实际存储对象**，讲清楚数据如何持久化、共享和恢复。
3. **控制篇幅和技术边界**，不要与 Agent 算法章节及 Agentic Infra 章节重复。

7.7 不一定要成为第七章最长、最深入的一节，但它应该很好地把 AI 存储系统从传统训练与推理负载，延伸到长期运行的 Agentic AI 系统。