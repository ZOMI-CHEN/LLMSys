<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.5 模型权重

## 本轮整合计划与依据

**图文分工**　沿 v42 核对读盘、跨机与机内复制。切换到 v43 后，以 expert-path 的双路径区分常驻 E37 的激活传输与未驻留时额外的权重调入。

**原课件对照**　ZOMI，[05Challenge.pdf，第 15、23 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/05Challenge.pdf#page=15)的检查点聚合与分发沿 E37 追踪。结合 [PyTorch DCP](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) 和 Safetensors 索引区分训练布局、仓库分片与部署布局。

以 v42 为线索追踪 E37。合并 DGX B200 后面板与 PCIe 通路，拓扑详图放入扩展阅读。提交与 GDS 分别回指 7.4、7.3。按 model-spec.md 的三块专家矩阵核算跨机派发、复制和冷加载的时间边界，用专家分布实验验证负载偏斜。

---

**大纲范围**　Dense 与 MoE 权重组织、分片、量化存储、模型加载与冷启动；热点专家、冷专家、Expert Cache 与预取；N-gram Embedding；HBM、HBF、主机 DDR 和 SSD 分层。计划占全章 15%。

**贯穿模型写作切入点**　按 LLMSys-50B Dense 和 LLMSys-500B-A40 的完整 Backbone 参数计算模型加载量，将两者各自的 80B 查找表单列。对 MoE 再列单 Token 的激活专家数、一个 Batch 实际访问的专家并集和设备常驻专家数。三个数分别决定计算量、潜在读取量和驻留容量。

# **一、整体评价**

我阅读了当前的 `reference.md`，给这一稿大纲打 **8/10**。

技术选题基本准确，特别是已经纳入了 Expert Cache、HBF、N-gram Embedding，这使得本节区别于传统的模型文件存储介绍。不过，目前还是偏向于罗列存储机制与参考论文，缺少一条贯穿全文的 AI 系统架构主线。

我认为，7.5 最核心的问题是：

**当大模型的参数规模远远超过计算芯片的片上或近端存储容量时，如何组织、放置、读取和复用模型权重，让计算单元持续获得所需要的数据？**

建议把整篇文章围绕三个变化展开：

- **Dense → MoE：** 从完整权重常驻，演进到专家权重的选择性访问与分布式放置。
- **HBM → 异构存储：** 从单一高带宽存储，演进到 HBM、HBF、DDR、SSD 的协同。
- **稠密计算 → 条件计算与条件查表：** MoE 与 N-gram Embedding 形成两类不同的稀疏权重访问机制。

这三个变化才是本节相较于传统存储系统真正值得展开的内容。

# **二、建议的章节技术主线**

7.5 技术主线：从模型参数的访问特征出发，推导存储架构与系统性能约束。各存储层的具体连接关系因硬件方案而异。

建议压缩成四个一级小节，不再继续增加零碎的三级目录。

# **三、重新规划章节目录**

## **1. 大模型权重组织与访问特征**

### **1.1 Dense 与 MoE 权重组织**

[\[Paper Review; Transformer Inference\] Transformer Architecture - 구조와 연산 소개 | think big, act small](https://images.openai.com/static-rsc-4/HA3sM20oV9rb82DyE5v558vHszpR3k9TBuSTrjBUMyDCSS6rBmkxzzNcroEedAXHf9y_G2cs4uRo61uS9L_C8dk9D_ej0I0IWQUu9ye5F-yXcPqrfWHJk-9JhWzuRVmKZijqSqiK0pbmh_MfMFrl5Xlm65wJY1HG3tBvPQteQ0A?purpose=inline)

**Dense 模型**

每次完整执行模型时，各层稠密权重都参与计算。

[The Architecture Behind Open-Source LLMs](https://images.openai.com/static-rsc-4/GEb46jj-Rh2OQBa5WA_X6OaekGveSomQy925rXz__Hm0tLl1N8jkB9vY6CxyEiX5zI8aS2rhSPXFKaiw5oJXDUjfTQdcxWb_wMgMLg3hk4PqZF7BRXt-6L0086DbRBEdGBb-9kBHODQRdGzLHcbiX1A2TOqUAyg4TewZ9ok4QTM?purpose=inline)

**MoE 模型**

完整参数需要被存储，但每个 Token 仅选择部分路由专家参与计算。

我建议开篇不要直接进入 Safetensors、weight_map 和文件分片，而是先从模型结构出发，解释为什么 Dense 和 MoE 对存储系统提出了不同的要求。

这里继续使用全书的统一参考模型：

Backbone 权重容量对比（不含独立 N-gram 查找表及量化元数据）

**LLMSys-50B Dense**

BF16

100 GB

FP8

50 GB

INT4

25 GB

**LLMSys-500B-A40 MoE**

BF16

1000 GB

FP8

500 GB

INT4

250 GB

按十进制 GB 计算，实际容量还需要计入缩放因子、填充、混合精度参数和运行时缓冲。

尤其要强调：

- 500B 决定完整 Backbone 的权重容量。
- A40 描述单 Token 的激活参数规模。
- Batch 内实际访问的不同专家集合决定潜在的权重读取规模。
- 专家放置、缓存和副本策略决定每颗芯片实际承担的容量。

**A40 并不意味着只需要存储 40B 参数，也不意味着每个 Decode Step 都只需要读取 40B 参数。**

这是本节必须讲清楚的核心认知。

### **1.2 权重布局、分片与量化存储**

保留原稿中的内容，但压缩其篇幅，重点讨论：

- 文件中的 Tensor 如何映射到设备内存。
- 文件分片与 TP、EP 运行时分片的区别。
- 权重矩阵、专家权重和量化 Scale 的物理布局。
- 分块量化如何影响实际存储容量、读取粒度和带宽利用率。
- 存储格式与计算格式不一致时的解量化开销。

Safetensors 只作为真实工程案例，不需要展开到文件头字段、API 使用方法等过多的软件细节。

数据格式本身已经在 5.2 讲过，本节只讨论**精度格式如何影响权重存储和读取**。

另外，可以用一小段说明 DiT、视频生成和世界模型中的权重复用：同一组模型权重可能在多个去噪步或生成步中反复参与计算，权重常驻与逐层 Offload 的性能差距会被迭代次数进一步放大。不建议单独增加小节。

## **2. 模型权重加载与异构存储架构**

这是我认为当前大纲需要重点强化的部分。

### **2.1 从持久化权重到计算芯片**

[Nvidia finalizes GPUDirect Storage 1.0 to accelerate AI, HPC | TechTarget](https://images.openai.com/static-rsc-4/Cwrbgo7F-XG55mB-Lw_jCwim_idQZ1XL615QrS0bthAfvBHHbXFYozmH7wIOLwDi1-l1D66ZasvVhI71p37riv6K31b0qtqXOj6uLKyMn_kG3zG79ehPSTSJOqImJxdEsbr5Da81VcJsEhN-lCsePHMhmDiGvBNZGbMSHqZD7_A?purpose=inline)

**NVIDIA GPUDirect Storage**

对比经过主机内存中转的权重加载，与存储设备直接 DMA 到 GPU 内存的路径。

[NVIDIA 官方架构文档](https://docs.nvidia.com/gpudirect-storage/overview-guide/?utm_source=chatgpt.com)

[第一视角下关于 ServerlessLLM 的故事（上） - Chivier's Blog](https://images.openai.com/static-rsc-4/58VLUZ1v1wehoMMRMuGPwsEXVIiI_oCrHu7yODgdteng7PuNfjZ96sPny7lcqpmlf-Cmh3LiST_VieyheBTI3Ed_u8HFaPoiG0fJUMTP8K4-RUjL1YpKmSuTImX7z_2lWSdxE_gT-Y8d-ooIBu6HMRVHVrXjU8KeS8aSOZJq99o?purpose=inline)

**ServerlessLLM｜OSDI 2024**

展示多层存储之间的模型加载、流水线和模型冷启动优化。

[论文原文与演讲材料](https://www.usenix.org/conference/osdi24/presentation/fu?utm_source=chatgpt.com)

这里建议重点讲清楚三种实际的数据通路：

- SSD / 远端存储 → CPU DDR → GPU HBM。
- SSD / 远端存储 → GPU HBM 的直接数据搬移。
- 一个节点加载权重后，通过计算互联向其他节点分发权重。

第三种模式可以引入上海交大与华为云的 **AITurbo（FAST 2026）**。该系统利用主机 DRAM 作为缓冲区，并借助计算网络分发重复读取的数据，能够把第六章的 AI 互联与本章存储真正串联起来。

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

usenix.org+1



推荐直接引用：

- [AITurbo 论文 PDF](https://www.usenix.org/system/files/fast26-hao.pdf?utm_source=chatgpt.com) Figure 1：计算节点与存储网络架构。
- Figure 17：不同存储带宽和设备数量下的模型加载时间。

冷启动应围绕权重容量、各级有效带宽、数据搬移流水线和多副本部署进行分析，而不应只介绍模型加载的软件流程。

### **2.2 HBM、HBF、DDR 与 SSD 的权重分层**

[High Bandwidth Flash Unlocks Massive Model Storage - IEEE Spectrum](https://images.openai.com/static-rsc-4/gCKUZJCW4_fw5CIPuQVClD5qnihsT6pMhZhr9jYNahVzr21jLTbX38hJaeSGdCRqLMjHkKJWJVB_0ghKp5qxnbb18xD0t7QWczGdQAntAH1OnMDdudCSYF3xJWabRFtLFWGI7p6MqZMfoPPDUsV9uRNpynPSTq5RHlMLg1wCRZA?purpose=inline)

**Sandisk HBF 封装结构**

展示 NAND Die Stack、Logic Die、TSV、PHY、Interposer 与计算芯片之间的连接关系。

[Sandisk HBF 官方技术资料](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/collateral/company/Sandisk-HBF-Fact-Sheet.pdf?utm_source=chatgpt.com)

[SanDisk's new High Bandwidth Flash memory enables 4TB of VRAM on GPUs, matches HBM bandwidth at higher capacity | Tom's Hardware](https://images.openai.com/static-rsc-4/fahsHHq_CNrHueb_-XjtW-_qEVLkYGb9-etcKzCfkGCX7KuRF3i7YVJEXqsDVCA-62bpOrFM7_guOPFO7bHLHYs5C6-yI-QhCp1Ijal5NI1hRvh2J_wRTNQWKHEjgCdmhh6JvkUeHo08xQkK1KWraIjLSk7U3is5q2bJsAE8j5A?purpose=inline)

**混合 HBM + HBF 架构**

分析高频访问权重与大容量权重的放置方式，以及数据搬移所需要的硬件通路。

[OCP HBF Architecture Specification](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/?utm_source=chatgpt.com)

HBF 的器件设计原理在 7.2 已经讲过，所以这里应该重点关注 HBF **怎样改变大模型权重存储架构**。

建议分析以下四种方案：

| 架构        | 权重放置方式             | 主要约束         |
| --------- | ------------------ | ------------ |
| 全 HBM     | 完整权重分片常驻           | 容量与成本        |
| HBM + HBF | 高频权重放入 HBM，其余按架构放置 | 访问延迟与实际读取效率  |
| HBM + DDR | 主机存储完整权重或专家池       | PCIe、CXL 等链路 |
| HBM + SSD | 持久化及按需分块加载         | I/O 带宽与访问延迟  |

需要客观说明，HBF 虽然面向高容量、高读取带宽的需求，但其实际访问粒度、随机读取延迟、控制器映射机制与 HBM 并不相同。不能因为厂商宣布拥有接近 HBM 的峰值读取带宽，就认为 MoE 专家加载性能等同于 HBM。

[image](https://www.google.com/s2/favicons?domain=https://documents.sandisk.com\&sz=32)

JULY, 202+1



## **3. MoE 专家分层存储与 Expert Cache**

**建议作为本节篇幅最大、技术深度最高的部分，占全文约 35%～40%。**

### **3.1 从稀疏计算到专家存储**

当前 reference 中 Batch 专家并集的算例非常值得保留，甚至可以成为整个小节的核心。

假设每层包含 256 个路由专家，每个 Token 激活 16 个专家。在各 Token 独立、均匀选择路由专家的简化条件下，\\(T\\) 个 Token 实际访问的不同专家数量期望为：

\\[ \mathbb E[U_T] =256\left[1-\left(1-\frac{16}{256}\right)^T\right] \\]

## **Batch 扩大后，专家稀疏性迅速下降**

不同专家的期望覆盖数量 · 单个 MoE 层

实际访问专家数完整专家池

06412819225613671106128

1 Token

# **6.25%**

专家覆盖率

32 Tokens

# **87.3%**

专家覆盖率

64 Tokens

# **98.4%**

专家覆盖率

以上为均匀独立路由假设下的解析结果，不代表真实模型的实测路由分布。

这个算例实际上揭示了 MoE 存储系统的一个重要矛盾：

**MoE 在计算上具有稀疏性，但在大 Batch 场景下，权重访问未必具有同等程度的稀疏性。**

接下来再结合 Prefill 和 Decode 解释：

- Prefill：一次处理大量 Token，专家覆盖率可能较高。
- 小 Batch Decode：可能具有更大的专家缓存优化空间。
- 大 Batch Decode：不同请求的专家访问集合可能迅速扩大。
- 多步生成：专家访问可能出现时间局部性和请求相关性。

实际模型必须进一步使用真实路由轨迹验证，不能直接把均匀分布当成生产环境。

### **3.2 热点专家、冷专家与 Expert Cache**

[DAC'26 | ExpertFlow：让 MoE 大模型在单卡上跑起来，内存省 93%、速度快 10 倍 | HE Xin](https://images.openai.com/static-rsc-4/xik6BfQ44Kezozlndh2kg3SUwBdoLQM_oargMtzAcPhQ7OZ8U0gm-mL8BhZrNZbajG7OT74inLencucUzrZjoHMbORrmeLoYcnJv3WRcY0Zs5uOht7R2a3fZb7azuvFs4mzOO7sCnbpd7_5YNsYKKvVxwiWzO18CoIS2tBTNfH4?purpose=inline)

**MoE-Infinity**

根据专家激活轨迹进行专家缓存、热度预测与预取。

[论文原文](https://arxiv.org/abs/2401.14361?utm_source=chatgpt.com)

[Fast Inference of Mixture-of-Experts Language Models with Offloading - AAA (All About AI)](https://images.openai.com/static-rsc-4/z-hrMe_VbBLsLBOMptnlbchyUk1hVrVw0ROw4IjPhadUwqU69AN2gJgvLC3md69b9GNiccYV87SCV-cLLJ8yCSy1fuVMSgvHzXlAP8tZXJQfcufMAqeHbMoglp1V2IH0W0NoAcPSEvR2ZbHrtaVYrFJJ4_mGQhAU7iz2k2x1G-g?purpose=inline)

**Mixtral Expert Offloading**

专家权重的按需加载、混合量化及设备间搬移策略。

[论文原文](https://arxiv.org/abs/2312.17238?utm_source=chatgpt.com)

[DeepSeek 大型 MoE 模型大规模部署压测学习_sglang moe 解析-CSDN博客](https://images.openai.com/static-rsc-4/NjfPNRqXqe_AvNS6XBBKmcKmoLPThldrUDqCIIsqGxkRR7bqU3j0qMkJKnGZZpOnpzbjFMEB7LcD7EPlaTOOjgFg669Fa9-PfVroRYxY594aRgaw4cBWC0CX_UVmRcZJVP9eXzv7HRrlSz978Or65lInrnSBwGBUomLR4f_ogIs?purpose=inline)

**大规模 Expert Parallelism**

通过热点专家复制和跨设备放置，减少专家负载不均衡。

[LMSYS 工程案例](https://www.lmsys.org/blog/2025-05-05-large-scale-ep?utm_source=chatgpt.com)

这里需要区分三种完全不同的优化方式：

专家权重迁移、Token 派发和专家冗余复制不能混为同一种存储优化。

尤其是在云端 AI 超节点场景下，专家分布在不同计算芯片的 HBM 中，通过 TP/EP 组织执行；在边缘设备或显存受限的场景下，才更需要积极考虑专家 Offloading。

不能把 Expert Cache 描述成所有 MoE 推理系统都必然采用的方案。

另外，建议增加两篇有针对性的研究：

- [Not All Models Suit Expert Offloading](https://arxiv.org/abs/2505.16056?utm_source=chatgpt.com)：解释为什么不同 MoE 模型的路由局部性不同，不是所有模型都适合专家 Offloading。
- [In-depth Analysis on Caching and Pre-fetching in Mixture of Experts Offloading](https://arxiv.org/abs/2511.05814?utm_source=chatgpt.com)：进一步分析专家访问轨迹、缓存策略及预取效率。

这样就不会停留在传统的 LRU Cache 原理，而是结合 MoE 模型本身的路由特征分析缓存机制。

## **4. N-gram Embedding 与条件存储**

我建议保留这个独立小节。它代表了另一种值得关注的模型参数存储架构。

[DeepSeek Engram: A Second Brain for LLMs | rewire.it](https://images.openai.com/static-rsc-4/jt2vx7x-5lXWGVx3oSCD728WvLfPApGgdb23F4CIedehXYSiPSvEnxby2Jk0Ld5QUDIIVtrHWxWfty0NYPEhVQ_HjQYP5_zWlbzGRTdgyI6ccHBUFbswEOcjBRy6wmiYl_h71Kw6KDYyJr8He8Oru2Nl7cOSHUSSt7_y-3QEFcc?purpose=inline)

[rewire.it](https://rewire.it/blog/engram-how-deepseek-added-second-brain-to-llm?utm_source=chatgpt.com)

推荐直接引用：[Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372?utm_source=chatgpt.com) 的 Figure 1，分析 N-gram Hash、Embedding Table Lookup、上下文融合模块及确定性预取机制。

### **4.1 MoE 与 N-gram 的两种稀疏访问**

两者虽然都是选择性访问模型参数，但对硬件存储系统的要求明显不同。

**MoE 条件计算**

- 地址依赖当前层的隐藏状态
- 读取大块专家矩阵
- 需要预测或等待路由结果

**N-gram 条件查表**

- 给定 Token 后确定映射地址
- 读取小粒度 Embedding 行
- 能够更早发起预取

这正是 Engram 论文值得从存储系统角度关注的地方：确定性的地址生成机制带来了与 MoE 不同的主机内存访问和预取机会。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



### **4.2 大容量查找表的存储架构**

继续沿用 reference 中的四张 N-gram 表、80B 参数和主机 DRAM 放置方案。

如果 80B 表参数采用 BF16：

\\[ M\_{\text{table}}=80\times10^9\times2 =160\ \text{GB} \\]

而每个 Token 的逻辑查表数据量为：

\\[ V\_{\text{lookup}} =4\times512\times2 =4096\ \text{Bytes} \\]

这里可以形成一个非常直观的对比：

完整查找表容量

# **160 GB**

单 Token 逻辑读取

# **4 KiB**

巨大的参数容量与较小的单次访问量，使得大容量主机内存、确定性预取和小粒度随机访问成为重要的架构设计因素。

进一步讨论：

- Embedding 行的布局与访问粒度。
- 多 Token 查表请求合并与去重。
- DDR、HBM Cache 及候选新型存储的放置方式。
- NUMA、PCIe 访问和页面读取放大。
- 主机查表与芯片计算的流水重叠。

这里不建议展开 Linux NUMA 内存策略的具体配置命令。

另外，80B 查找表是否独立于 50B/500B Backbone，需要再次核对全书 0.5 的参考模型定义，保证不重复计算参数。

# **四、实验规划：仅保留两个实验**

建议两个实验直接融入第 2、3 小节正文，不再单独建立一个仿真实验章节。

## **实验一：异构存储下的模型加载与权重驻留**

**放置位置：2.2 HBM、HBF、DDR 与 SSD 的权重分层之后。**

核心问题：随着模型参数规模增长，单一 HBM 架构什么时候无法满足容量需求？其他存储层如何参与权重部署，又会引入什么性能代价？

**实验变量**

- LLMSys-50B Dense、LLMSys-500B-A40 MoE。
- BF16、FP8、INT4。
- 1、2、4、8、16 颗计算芯片，并检查每种配置是否满足实际容量要求。
- 全 HBM、HBM + DDR、HBM + SSD、候选 HBM + HBF 架构。
- 各级有效带宽与数据搬移的流水线重叠程度。

**要求输出三类可视化：**

权重容量堆叠图

显示各层如何承担模型参数

冷启动时间曲线

读取带宽与加载延迟的关系

I/O 流水时序图

对比串行加载与重叠执行

基本性能模型可以采用：

\\[ T\_{\text{serial}}=\sum_i\frac{V_i}{B_i} \\]

理想分块流水下，当各阶段可以充分重叠时：

\\[ T\_{\text{pipeline}}\gtrsim \max_i\left(\frac{V_i}{B_i}\right) \\]

还应考虑启动与排空时间、共享链路争用及初始化开销。

需要区分模型冷启动时间和常驻后的推理性能。不能把一次性的加载成本直接等同于每一步 Decode 的权重读取成本。

## **实验二：MoE 专家访问、缓存与预取性能**

**放置位置：3.2 Expert Cache 之后。**

核心问题：当 Batch Size 增大或者专家热度发生变化时，有限的高速存储容量还能支撑多大的模型推理负载？

**实验变量**

- 每层 256 个路由专家，每 Token 激活 16 个。
- Batch Size 从 1 到 128。
- 高速层专家缓存比例从 6.25% 到 100%。
- 均匀分布、Zipf 偏斜分布、真实模型专家路由轨迹。
- 静态热点常驻、LRU、LFU、预测预取。

**要求输出四类可视化：**

**专家访问热力图**

展示不同请求、生成步骤与专家的激活关系。

**Cache 命中率曲线**

比较不同容量与缓存管理策略。

**专家调入流量曲线**

观察 Batch 增大后 Cache Miss 带来的读取量。

**TPOT 可行域热力图**

找出带宽、缓存容量及 Batch 的性能拐点。

以上均为预期出图形式，并非已经运行的实验结果。

这个实验不应该仅仅输出 Cache Hit Rate，还必须将 Cache Miss 转化为权重调入流量，并进一步转换为暴露在关键路径上的延迟：

\\[ V\_{\text{miss}} =\sum\_{e\in U_T\setminus C}S_e \\]

\\[ T\_{\text{stall}} \approx \max\left(0,\ T\_{\text{fetch}}-T\_{\text{overlap}}\right) \\]

其中 \\(C\\) 是当前常驻的专家集合，\\(S_e\\) 是实际专家权重字节数。错误预取、共享带宽争用等额外成本也需要计入。

最终输出的结论应该是：**怎样的专家容量、访问局部性和带宽组合能够满足目标 TPOT，而不是简单地证明某种缓存算法更好。**

# **五、章节之间的技术边界**

为了避免重蹈第五章、第六章部分技术内容重复的情况，建议明确以下边界。

| 章节      | 主要内容            | 7.5 不再展开的内容           |
| ------- | --------------- | --------------------- |
| 5.2     | 数值精度格式          | FP8、FP4 等格式编码原理       |
| 6.3     | PCIe 与 CXL      | 互联协议与控制器原理            |
| 7.1     | 存储介质与分层         | SRAM、DRAM、NAND 基础原理   |
| 7.2     | 新型 AI 存储架构      | HBF、3D RAM 的器件设计      |
| 7.3     | 分布式存储与 AI I/O   | 通用文件系统与分布式 I/O        |
| 7.4     | 训练数据及训练状态       | 优化器状态、梯度和训练恢复         |
| **7.5** | **模型权重及稀疏参数存储** | **权重组织、加载、放置、读取与复用**  |
| 7.6     | KV Cache 与推理状态  | 动态推理状态的存储管理           |
| 第10章    | 分布式执行与并行        | EP、TP、All-to-All 通信算法 |

7.5 最应该突出的，是模型权重在推理期间相对静态，而其访问模式会随着模型架构、Token、Batch 和路由发生变化。这恰好可以为下一节动态增长的 KV Cache 存储做好铺垫。

# **六、可直接给 Codex 的修改指令**

请重新规划 LLMSys 第 7.5 节《模型权重与专家存储》的 reference.md，先完成 PLAN，不直接撰写正文。

本节站在 AI 系统与大模型存储架构的角度，围绕模型权重的组织、加载、异构存储、专家稀疏访问及条件查表展开，不重复传统存储原理、文件格式细节和软件接口。

将正文调整为四个一级小节：

## 1. 大模型权重组织与访问特征

- 1.1 Dense 与 MoE 权重组织
- 1.2 权重布局、分片与量化存储

## 2. 模型权重加载与异构存储架构

- 2.1 从持久化权重到计算芯片
- 2.2 HBM、HBF、DDR 与 SSD 的权重分层

## 3. MoE 专家分层存储与 Expert Cache

- 3.1 从稀疏计算到专家存储
- 3.2 热点专家、冷专家与 Expert Cache

## 4. N-gram Embedding 与条件存储

- 4.1 MoE 与 N-gram 的两种稀疏访问
- 4.2 大容量查找表的存储架构

**核心修改要求：**

1. 开篇从 Dense、MoE 的模型架构图切入，而不是从 Safetensors 或传统权重文件格式切入。
2. 统一使用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，区分完整参数量、激活参数量、Batch 专家覆盖率、设备常驻容量及实际读取字节数。核对 80B N-gram 查找表是否独立计入。
3. 强化真实硬件数据通路，包括 SSD、DDR、PCIe、CXL、HBM、HBF、计算互联，区分模型冷启动与推理过程中的权重读取。
4. 增加 ServerlessLLM、AITurbo FAST 2026、NVIDIA GDS、Sandisk HBF、OCP HBF、FlexGen 的原始架构图及硬件资料。
5. 第 3 小节作为全文重点，结合 MoE-Infinity、Mixtral Offloading、真实专家访问轨迹及专家冗余放置案例，说明模型稀疏计算与存储访问稀疏性之间的区别。
6. 区分专家权重 Offloading、Expert Parallelism 的 Token 派发及热点专家复制，不混淆三者。
7. 保留 N-gram Embedding 作为独立小节，引用 Engram Figure 1，重点分析确定性地址生成、小粒度随机读取及预取窗口。
8. 只保留两个实验，分别融入第 2、3 小节。实验一分析模型加载与权重驻留，实验二分析专家访问、缓存、预取与 TPOT。
9. 实验必须包含热力图、曲线、容量堆叠图、数据通路或流水时序图，不能只有表格和数值。
10. 优先引用第三方官方产品图、芯片封装图、论文原始架构图。核实出处、图号及引用许可，尽可能采用白色背景，避免使用过多自行绘制的抽象流程图。
11. HBF 性能使用可配置参数，明确区分厂商公布的目标规格、原型指标及实际系统性能；仿真结果不得冒充实测。
12. 不增加过多三级标题，整体按照 20%、30%、35%、15% 的建议篇幅分配展开。

**最终建议：** 章节名称《模型权重与专家存储》不需要修改。原稿的核心资料也基本可以保留，真正需要修改的是叙事顺序和重点分配。

我更希望读者读完这一节后，能够真正理解一个问题：为什么一个仅激活 40B 参数的 500B MoE 模型，仍然可能需要数百 GB 的高速存储容量，以及 HBF、Expert Cache 和 N-gram Embedding 为什么提供了不同的解决思路。

这一轮评审基于你上传的 `reference.md` 和检索到的原始资料；Hot Chips 38 教程的具体第 7–10 页尚未逐页核实，上面的图片预览也仅用于选图参考，Codex 正式写作时应从对应的论文或官方文件中提取核实后的原图。