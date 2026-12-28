<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.6 推理与 KV Cache

## 本轮整合计划与依据

**图文分工**　复用 choices、cluster-path 和现有部署表。分开记录历史恢复的首字时延、逐层补取的生成时延和相同负载下的达标吞吐。

**原课件对照**　ZOMI，[05Challenge.pdf，第 15、23 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/05Challenge.pdf#page=15)的在线数据访问落实到 16K 回填。按 7.1 的平均在途量比较块组与 4096 B 请求，按 7.6 的整请求时序验收。

在 32K 路径上分开标记历史驻留、稀疏读取和回填。以 [DeepInfer 问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) 对照 3FS Figure 7 的延迟口径。Maurya 等，[KVStream v1](https://arxiv.org/abs/2610.31827v1)，2026-10-22 预印本。取 [PDF](https://arxiv.org/pdf/2610.31827v1) p.3 Figure 4 与 p.10 Figure 12，配合 §4.1、§6.2 和 Figure 24 区分双路读取与主存命中。arXiv v1 标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，按原面板裁取，图注保留作者、图号及许可链接。

---

**大纲范围**　KV Cache 的布局和容量；Active KV、Prefix Cache、会话状态与跨请求复用；分层和分布式缓存；迁移、卸载与重计算；Diffusion、视频生成、SSM 和世界模型的 Latent 与 Recurrent State。计划占全章 20%。

# **一、总体评价：8.0/10**

**Gate 1：建议修改后通过，不建议直接进入正文撰写。**

我完整看了你提供的 `reference.md`。这一稿的技术基础比较扎实，尤其是采用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 两个参考模型，考虑了混合注意力架构、递归状态、DSA 索引缓存，以及非自回归模型的推理状态，这些内容值得保留。

但是，当前大纲有一个比较明显的定位问题：**更接近一篇推理引擎的 KV Cache 管理文章，而不是一篇 AI 存储系统的架构文章。**

| 评价维度      | 评分     | 主要问题                     |
| --------- | ------ | ------------------------ |
| 技术准确性     | 9/10   | 参考模型容量计算比较完整             |
| AI 存储架构主线 | 7/10   | 缺少从单机到集群的存储架构演进          |
| 技术深度      | 8.5/10 | 状态容量与迁移分析较好              |
| 硬件与真实产品   | 6/10   | 缺少最新的专用推理上下文存储产品         |
| 图文结合      | 7/10   | 软件原理图较多，硬件数据通路图不足        |
| 实验设计      | 7.5/10 | 有计算和实验判据，但没有形成两个完整的可视化实验 |
| 全书章节边界    | 7.5/10 | 容易与后续推理引擎、推理解耦章节重复       |

特别是 2026 年，NVIDIA CMX、华为 OceanStor M900 等专门面向推理上下文的存储架构已经相继发布。KV Cache 正在从推理引擎内部的显存管理对象，演变为可以在 AI 集群中独立组织、存储和共享的上下文数据资源。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1



**这才是 7.6 最值得重点讲解的技术变化。**

# **二、重新确立 7.6 的技术主线**

这一节不应该从 PagedAttention 或 Prefix Cache 的具体算法出发，而应该回答五个系统级问题。

1. **为什么推理状态成为一种新的 AI 存储负载？**
2. **不同模型架构产生的推理状态，在容量、访问频率和生命周期上有什么区别？**
3. **为什么仅依靠 GPU/NPU 的 HBM 或 LPDDR 已经不够？**
4. **推理状态如何从片上、单机存储扩展到超节点和集群级共享存储？**
5. **什么时候应该保存状态、迁移状态、读取状态或者重新计算状态？**

建议形成如下贯穿全节的体系架构图。

## **AI 推理状态存储架构**

建议的全节主线图。层级编号为本书的统一抽象，并非某个厂商的标准；实际系统可以跳过部分层级，或采用不同的访问路径。

这里最重要的转变是：

> 从以模型权重为中心的存储系统，进一步发展为同时管理模型权重、运行时状态和可复用上下文的 AI 存储系统。

传统存储系统主要确保数据能够被可靠地保存和访问；推理状态存储还需要判断数据是否值得保存、能否及时用于计算，以及失去数据后重新计算的代价。

# **三、建议重新调整章节大纲**

建议将原来的四个主体小节调整为五个，三级标题也适当收敛。

## **7.6 推理与 KV Cache**

**1. AI 推理状态与存储负载**

- 推理状态的生命周期
- 不同模型架构的状态容量与访问特征

**2. KV Cache 的存储组织与复用**

- KV Cache 物理布局与容量
- 分块、前缀共享与跨请求复用

**3. 推理状态的分层与分布式存储**

- GPU/NPU、DRAM、SSD 分层架构
- 超节点与集群级 KV Cache Pool

**4. 新型推理上下文存储架构**

- NVIDIA CMX 与 BlueField-4
- 华为 OceanStor M900 与 UnifiedBus
- 新型存储介质及硬件数据通路

**5. 推理状态存储的系统性能分析**

- 状态保存、回填、迁移与重计算
- 容量、带宽、延迟与 Goodput 的权衡

内容组织上，建议分配如下：

AI 推理状态与存储负载

20%

KV Cache 的存储组织与复用

15%

推理状态的分层与分布式存储

25%

新型推理上下文存储架构

25%

推理状态存储的系统性能分析

15%

其中，分层存储和新型上下文存储架构应该占到全文的 **50% 左右**，因为这是第七章与后续推理软件章节的核心区别。

# **四、各小节具体应该怎么写**

## **1 AI 推理状态与存储负载**

原有的「非 KV 推理状态」不建议放在全文最后，应该前置，融入这一小节。

既然《大模型系统》并不局限于 LLM，就应该先建立统一的推理状态认知，再以 KV Cache 作为最主要的案例深入展开。

### **1.1 不同模型的推理状态**

[MLS-Bench](https://images.openai.com/static-rsc-4/bzquBvDSfp-coBeEIbchfN5Hf_DKiwmf0Fo0EMlTi0X1uFvpRY061LqQBJuOtCl5ZDy1wTd8XvB5CXmo8AljrFFcv43r_2pYte3fqNB-x2Aq84DRD4kO3Ox2xdod6c5yPXQnYEI9RaXT8Fj1QDsPAMHPSt463XqnmPPRK30lVSg?purpose=inline)

**Transformer / GQA / MLA / DSA**

历史状态随序列长度增长，需要关注完整历史保留量、每次计算的实际读取量、缓存共享和分块存储。

[From Transformer to Mamba. No doubt you have heard, used, even… | by Manav Gupta | Medium](https://images.openai.com/static-rsc-4/Y23D-MCwMVHWhYbRZTkmqdIdBKSuAF07ftUGiIL9PfNp9sKz9f65kDbI_I8tbl5s8G-rOecVuihVgT-B2s8tZeMpb9w03p8L0J6Nc0AGyRDpPeyBX4K9kzK4g1I9THGeTkr9bXbbXPjJeY4L5hwV6LYDPhpZqyWberfQSAG86SY?purpose=inline)

**SSM / Gated DeltaNet / Hybrid**

递归状态通常不随历史长度线性增长，但支持前缀复用、分支和回滚时，可能需要额外保存状态快照。

[Coding Self-Attention From Scratch | Sebastian Raschka, PhD](https://images.openai.com/static-rsc-4/FX5ggSHY_QQn8Kg6A4BSv3KvImwu0fkmahDZPwsSEBuEdgvevD0YnsnLi2svmDfz_AD94vVXbEcM-iTkJQgN1lb1SXOHgeUhT--SqqrGJomn3UIV1VTpPHvDua3RukGNeMRJSQ2LVhPupmYt_zVxJDAJWJl2ndN6v-pcul9a_uw?purpose=inline)

**Diffusion / 视频生成**

关注 Latent、条件特征、采样器状态和视频生成中间缓存。容量与空间分辨率、时间维度、采样策略有关。

[World Models | Rohit Bandaru](https://images.openai.com/static-rsc-4/Ws-QPV5ellAowY2-kX0osWXsjQn7YNk4UfD-nNOBOFy9NO8dpHVUAP0-CA7-CT88ferwVNB2TZzEqSGdN1W7gdkKYCb4v_umSb55e7BH245A4wkcByic-1qoubhjiJnvnakjkG8wxwHe1nCpzMD082mSYg53FaDMcXpG-k-JN-A?purpose=inline)

**World Model**

关注环境状态、预测 Latent、时序历史以及多条想象轨迹的状态存储。

这里要从存储视角，将推理状态划分成四种基本类型：

| 状态类型  | 容量特征       | 存储行为             |
| ----- | ---------- | ---------------- |
| 历史累积型 | 随历史长度增长    | Append、Read      |
| 递归更新型 | 相对固定       | Read、Update      |
| 迭代更新型 | 与张量形状相关    | Read、Overwrite   |
| 分支快照型 | 随保留分支和快照增长 | Snapshot、Restore |

这四类并不是与模型架构一一对应的。一种混合模型可以同时包含多种状态。

### **1.2 统一参考模型的容量分析**

原稿的这部分比较好，建议保留。我核算了现有公式，两种参考模型在给定精度和缓存布局假设下，数值是成立的。

单序列 32K Token，按 reference.md 给定的状态布局

LLMSys-50B Dense

# **2.192 GiB**

LLMSys-500B-A40 MoE

# **1.781 GiB**

50B Dense

2.192 GiB

500B-A40 MoE

1.781 GiB

GQA KV

递归状态

卷积缓冲

DSA 主缓存

DSA 索引缓存

逻辑状态容量，不含分页空洞、额外元数据、并行副本及预留空间。

需要额外强化三个技术认知：

- 参数量与推理状态容量并不成正比。
- 稀疏注意力减少实际读取量，不代表按同样比例减少历史存储量。
- 线性注意力与递归模型降低了历史状态容量，但并不意味着完全不需要状态存储。

统一单位建议采用 KiB、MiB、GiB，不要再用 GB 表示 \\(1024^3\\) 字节。

## **2 KV Cache 的存储组织与复用**

这一小节应该缩小篇幅。

原稿中的 PagedAttention、Block Table、Prefix Hash、引用计数等都是有价值的，但不需要在存储硬件章节展开具体的软件实现。

建议重点解释三种容量：

\\[ C\_{\mathrm{logical}} \\]

模型理论上需要保存的状态容量。

\\[ C\_{\mathrm{allocated}} \\]

考虑物理分块、对齐和内部碎片后的实际分配容量。

\\[ C\_{\mathrm{cluster}} \\]

考虑共享、跨节点副本、并行复制、缓冲区和预留空间后的集群实际占用容量。

### **从请求私有状态到共享存储块**

这里重点讲清楚：

- 分块改变的是物理存储组织方式。
- 前缀共享改变的是状态副本的数量。
- 分层缓存改变的是状态所在的位置。
- 压缩改变的是实际存储和传输的字节数。

这四种技术最后都可以回归到容量、带宽、延迟三个系统指标，而不必深入具体的内存分配器设计。

## **3 推理状态的分层与分布式存储**

这是我认为需要重点强化的第一部分。

建议按照三个阶段进行架构演进讲解。

### **KV Cache 存储架构演进**

### **推荐重点讲解三个真实系统**

[HiCache 系统设计与优化 — SGLang 中文网 sglang.org](https://images.openai.com/static-rsc-4/3rvxNzoc9UzV1hQuIeA_QiBY1LK0lNJU_T1wH4WhVJA6tNEax2kYHeWywi3IRfINZEmDX3rc8oq3w9iBIsYnMXgofKV1bpUHbFrY_I5ztZCQ2mTuRqLJvpjJe6LxtrjvBZ29aDaRi2qnP_aLJii5PYWodeIaSxofBGJbVmdga10?purpose=inline)

**SGLang HiCache**

重点讲解 GPU 显存、CPU 内存、外部存储的三级架构，以及预取和写回的数据流。

原始资料：[HiCache System Design and Optimization](https://docs.sglang.io/docs/advanced_features/hicache_design?utm_source=chatgpt.com)

HiCache 通过 HiRadixTree 管理前缀匹配与缓存位置，结合多级存储实现被淘汰出显存的前缀复用。

[image](https://www.google.com/s2/favicons?domain=https://www.sglang.io\&sz=32)

SGLang Blog+1



[探秘Transformer系列之（26）--- KV Cache优化---分离or合并 - 罗西的思考 - 博客园](https://images.openai.com/static-rsc-4/MqmXP14zQVNLeW_ccHBUbLO4DsZis5q3BHYV2m-u815adLa9kVeoPE_CvEnQSsYfrHEaNmYQaOaqf5JrHPL8nYJsYdtML4lE8_0tazBsMHCvMJXXDYdftGX88Fic1cJG39KdIH1tq0ku2pIC9Rqc6JNL8BZ_rSJ4Zw277OYDE6E?purpose=inline)

**Mooncake**

重点讲解分布式 KVCache Pool，以及借助 CPU、DRAM、SSD、NIC 构建共享缓存资源的架构。

原始资料：[FAST 2025 Mooncake](https://www.usenix.org/conference/fast25/presentation/qin?utm_source=chatgpt.com)

尤其推荐论文 Figure 2，这张图能够将 Prefill、Decode、共享 KV Pool 串联起来。

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

usenix.org+1



[Beyond Prefix Caching: How LMCache Turns KV Cache into Composable LEGO Blocks](https://images.openai.com/static-rsc-4/zs8cUATIzX6yX1yf6e8z9Oalk8Og2T9niyiIqKj5W0kcPjC6m0E-EkWeG3URQlw71eaLWonRKznRPuF0ucW7gFTaKQHCOMH0kZTVD18bC8M_oIjn6sco3z_31erR9fIi6GCYCzwsHHWycCmzcHRP8-x-3fgZHup4C9EiDhuGMNw?purpose=inline)

**LMCache**

重点讲解推理引擎与外部缓存系统的解耦、分块传输、CPU 暂存、NVMe GDS 与远端存储后端。

原始资料：[LMCache Architecture Overview](https://docs.lmcache.ai/developer_guide/architecture.html?utm_source=chatgpt.com)

相比简单的节点内卸载，LMCache 更适合用于解释如何将状态存储形成一个独立的系统层。

[image](https://www.google.com/s2/favicons?domain=https://docs.lmcache.ai\&sz=32)

LMCache+1



三者不要写成软件框架的使用教程，而是通过各自的原始架构图说明三个不同的存储架构关注点：

- HiCache：层次化状态存储。
- Mooncake：集群级状态共享。
- LMCache：推理引擎与状态存储层解耦。

## **4 新型推理上下文存储架构**

**这是原稿最大的内容缺失，也是本节最值得新增的部分。**

以前 KV Cache 主要通过软件优化解决，但到了 2026 年，已经出现了针对推理上下文存储设计的专用硬件与基础设施。

### **4.1 NVIDIA CMX 与 BlueField-4**

[Nvidia's basic context memory extension infrastructure](https://images.openai.com/static-rsc-4/lPvRXm1xkNcbQEq6hE3fWRJwiHUSXVMQwSkUrhVk2wMs2XXNi4yTpWuf0EbdisX7PM07YtMXnDTTptEFUFR_dAlOy0HCEE7LQpvCyxwBv9gIkZee1DijFFgmWwHHbPNGiygTABl8g31rPmu9zmXX1rVzEJuKUkVyHwb2ItgOfrA?purpose=inline)

[Nvidia and its partners' KV Cache extenders](https://images.openai.com/static-rsc-4/l7BzmKIYMBHHoVcc6MWEzDK0_QuNN8Cve_pk07sU0atWQtjF0Knnxn7vTe_aWz09yuy3NF7lnjx8yEUeeKa70LaaMBTNxu35JvowEzgvlTAS7N2HklBmqY7-_aDdcoC0Q9Ovm6Rv5gNsca8djosv9F2b5h31E6x7cKfbdLXlyh8?purpose=inline)

[AI ネイティブなデータ プラットフォーム アーキテクチャ | NVIDIA STX](https://images.openai.com/static-rsc-4/uBjvNjOnxCF8ImZ0PVEVoWmDGruL9JE_grbw3cM90-uDUTG-CvrtE3GomPlZ2XCYIQsqIgdW0M6kIaTdX4yN0OsI42Xz_MXr40kvfPMVswYl9WoEeV9j8ukbOQfEg5QBPR-nQoAJZTlQbY6Cs7VNu1fSj0xrYRUtk7ZZ-CE3vMM?purpose=inline)

9

NVIDIA CMX（Context Memory Storage）提出了面向 AI Pod 的共享上下文存储层，使用 BlueField-4、STX 参考架构、以太网和 Flash 存储构建额外的 G3.5 存储层。

与传统企业级存储相比，它重点针对可复用、可重新计算的推理上下文，而不是要求长期可靠保存的通用业务数据。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1



建议通过官方架构图讲解以下内容：

- HBM、Host DRAM、本地 SSD、CMX、企业级存储之间的层次关系。
- BlueField-4 在存储数据处理路径中的作用。
- Spectrum-X 以太网如何连接推理计算节点与 CMX 存储节点。
- Dynamo 与 NIXL 如何协同完成上下文数据迁移。
- 专用上下文存储为什么可以采用区别于通用持久存储的可靠性和生命周期策略。

原始资料：[NVIDIA CMX 技术架构](https://developer.nvidia.com/blog/introducing-NVIDIA-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/?utm_source=chatgpt.com)

### **4.2 华为 OceanStor M900**

[华为推出OceanStor M900 AI记忆存储，加速超大规模数据中心AI推理-华为企业业务](https://images.openai.com/static-rsc-4/F6aJtYdqT1u3Nxg_jA-jP_Ryii31y9VMWZl-tPLW64WAuWUnEuV2XK7pXoO85j8z_kLn96Yq7tEh_SgNoSKvGLtzZL5XxtXC6d7FVlJG8qLM6BcPUUPmIEqw4csmwTR2mmSMs2IGykfWHrHyycDk9RabnC9PuzhJrKVr70CC_MA?purpose=inline)

[华为CMS上下文记忆存储亮相华为云INSPIRE，助力Token成本断崖式下降_中华网](https://images.openai.com/static-rsc-4/j0TLy9XeZh5d0N-9NwF8W1DACTiSCaXBUXZa1iKsqdYoTaN5pwvc-bolqy0lh-d4ZXpc9XHkb1BT084-cNW4nPh5dCHZo4YwHPzShVU26-BnqiT9RRwP78bTa8E763g-5TaG0_YNXT9NllpgECLyDbtiQ-KlgwZ11uAUaeWOy6o?purpose=inline)

华为在 2026 年 9 月发布的 OceanStor M900 也非常值得加入。

按照华为官方披露的方案，其特点包括：

- 利用 UnifiedBus 构建共享 KV Cache Pool。
- 集成 CPU、网络控制单元和 NAND 控制单元。
- 缩短 NPU 与 SSD 之间的数据访问路径。
- 针对 KV Cache 生命周期进行存储组织与 SSD 寿命优化。

  [image](https://www.google.com/s2/favicons?domain=https://www.huawei.com\&sz=32)

  Huawei



建议重点解释 M900 的硬件数据通路及其与昇腾超节点互联的关系。

特别是，它还能够与第六章讲过的 UnifiedBus、Scale-Up 互联、SSD 与加速器之间的数据传输形成呼应。

原始资料：[Huawei OceanStor M900 官方发布](https://www.huawei.com/en/news/2026/9/hc-context-memory-storage?utm_source=chatgpt.com)

### **4.3 从微观 SSD 到宏观存储集群**

[Kioxia Introduces First PCIe® 6.0 Enterprise SSDs Utilizing Newest BiCS FLASH™ Generation 10 Flash Memory | KIOXIA - Japan (English)](https://images.openai.com/static-rsc-4/OuVwcBlAv-y785BUQG3xoZupQx1bP5leX8pvZuRwueVmRI0m6XrqtyowTOS8SN3Ryd-uEbpTQdiSbE9_DduwNHFlAwZgH5oxRyTa6-zXzpEKkpvj4iZPEYWFNkl03kCNOC0pQZ99TRyW0HNqEBgSY3zUeq_kYxnA1pieHjeG5WE?purpose=inline)

**KIOXIA CM10 PCIe 6.0 SSD**

KIOXIA 已发布面向 AI 推理和上下文缓存、支持 NVIDIA CMX 架构的 CM10 企业级 SSD，可作为本节具体存储介质的产品案例。

[image](https://www.google.com/s2/favicons?domain=https://www.kioxia.com\&sz=32)

KIOXIA - Japan (English)



这里建议把真实产品图、硬件内部架构图和数据通路图串联起来，而不是重新介绍 NAND、FTL、ECC 等传统存储原理。

### **GPU 与共享上下文存储之间的数据通路（架构抽象）**

此图是通用架构抽象，具体产品可能采用直达、主机中转、DPU 卸载等不同的数据路径，需要以厂商公开架构为准。

这一部分有三个值得深入的硬件问题：

1. KV Cache 的回填带宽是否被 PCIe、网络、SSD，还是存储控制器所限制？
2. GPU 产生的 KV Block 如何匹配 SSD 的访问粒度和批量传输行为？
3. 大量可丢弃、频繁淘汰的缓存数据是否会给 Flash 带来写放大和寿命问题？

### **HBF 是否应该加入？**

应该加入，但不宜在本节重复介绍 HBF 的器件原理。

建议与 7.2 联动，讨论 HBF、3D RAM、CXL Memory 等新型存储技术是否能够承载热 KV、冷前缀或模型状态。

尤其要区分：

- **模型权重**：部署后通常以读取为主。
- **活跃 KV Cache**：持续追加，计算阶段高频读取。
- **冷 Prefix Cache**：保留期间可能主要是读取，但仍有插入、淘汰和更新压力。

HBF 是否适合存储 KV Cache，不能仅根据容量和理论带宽判断，还必须结合更新频率、写入耐久性、访问粒度，以及实际产品接口。现阶段建议作为候选架构分析，不要把它描述成已经普遍部署的 KV Cache 存储方案。

## **5 推理状态存储的系统性能分析**

保留原稿中的「回填与重计算的临界点」，但建议统一到系统成本模型。

一次状态回填的简化耗时为：

\\[ T\_{\mathrm{restore}} = T\_{\mathrm{lookup}}+ T\_{\mathrm{queue}}+ \frac{D}{B\_{\mathrm{eff}}}+ T\_{\mathrm{convert}} \\]

如果：

\\[ T\_{\mathrm{restore}} < T\_{\mathrm{recompute}} \\]

那么，从本次请求的延迟角度来看，复用已有状态优于重新计算。

但是从整个 AI 集群的角度，还必须考虑：

- 之前将该状态写入存储系统的成本。
- 状态在被再次使用之前是否已经被淘汰。
- 多请求并发导致的带宽争抢。
- 跨节点缓存读取对其他推理任务的影响。
- 是否满足 TTFT、TPOT 和 P99 等 SLO。
- 流水线能够隐藏多少传输时间。

不要简单地认为 Cache Hit Rate 越高越好。

**真正有价值的 Cache Hit，是能够及时回填并减少有效计算成本的 Cache Hit。**

# **五、实验设计：两个实验足够**

## **实验一：不同模型架构的状态容量与分层存储需求**

### **实验目标**

回答下面的问题：

> 不同模型计算架构如何改变推理状态的容量、增长速度与存储层级需求？

使用两个统一参考模型：

- LLMSys-50B Dense
- LLMSys-500B-A40 MoE

分别扫动：

- 上下文长度：1K、4K、8K、16K、32K、64K、128K、256K。
- 并发序列数：1～128。
- 可共享前缀比例。
- KV Block 的分块粒度。

### **可视化 1：历史长度与状态容量**

### **交互示例：推理状态容量增长曲线**

依据 reference.md 的参考模型状态公式计算，默认未考虑分块碎片、状态共享与并行副本。

并发序列数

1832128

可用状态存储预算

**64 GiB**

50B Dense

500B-A40 MoE

状态存储预算

32K 上下文、1 条不共享状态的序列

50B Dense

# **2.19 GiB**

预算内

500B-A40 MoE

# **1.78 GiB**

预算内

### **可视化 2：不同层级的存储占用变化**

建议增加堆叠面积图，展示并发数不断增加时，状态如何从 HBM 扩展到 DRAM、SSD 或共享上下文存储。

同时用堆叠柱状图表达：

- 唯一状态容量。
- 分页空洞。
- 共享减少的容量。
- 额外副本及缓冲容量。

这样不仅可以看到数字，还能看到存储系统结构随着工作负载变化的过程。

## **实验二：状态回填与重新计算的性能拐点**

### **实验目标**

回答：

> 在何种前缀长度、回填带宽和并发条件下，从低层级存储中读取 KV Cache 比重新 Prefill 更划算？

### **对照方案**

1. 不使用缓存，重新 Prefill。
2. GPU HBM 命中。
3. CPU DRAM 命中。
4. 本地 NVMe SSD 命中。
5. 远端共享上下文存储命中。

### **可视化 1：回填与重计算的临界曲线**

### **交互示例：KV 回填带宽与重计算的拐点**

采用 500B-A40 MoE 每 Token 57 KiB 的逻辑缓存假设，不含分块放大、带宽重叠和其他请求影响。

前缀长度

8K32K64K128K

重新 Prefill 耗时（假设值）

350 ms

固定查找、排队与转换开销

15 ms

状态回填

重新 Prefill

前缀状态容量

# **1.78 GiB**

理论临界回填带宽

# **5.32 GiB/s**

在当前简化条件下，有效回填带宽超过 5.32 GiB/s 时，读取缓存的耗时低于重新 Prefill。

### **可视化 2：带宽、并发数与 Goodput 热力图**

建议再绘制一张二维热力图：

- 横轴：存储系统有效回填带宽。
- 纵轴：并发请求数。
- 颜色：满足 SLO 的 Goodput 相对提升。
- 边界线：回填相对重计算的性能收益拐点。

最终用 P50、P99 TTFT 曲线验证不同缓存层级在高并发情况下是否仍然产生收益。

上述交互图是根据原稿公式构造的参数化示例，**不是实际产品或模型的性能实测**。正式实验需要引入 Prefill 性能模型、请求到达过程、共享带宽与排队模型，才有依据输出 P99 和 Goodput。

# **六、与其他章节的边界**

这一点必须在 reference.md 中明确，否则后面写推理引擎时会大量重复。

| 关联章节              | 本节保留               | 留给关联章节                                |
| ----------------- | ------------------ | ------------------------------------- |
| 7.1 存储介质与分层架构     | 推理状态的层级映射          | 通用存储介质原理                              |
| 7.2 新型 AI 存储架构    | HBF、CXL 等对状态存储的适用性 | 器件、封装与微观架构                            |
| 7.3 分布式存储与 AI I/O | KV Pool 专用的存储行为    | 通用分布式存储与 I/O 机制                       |
| 第六章互联             | 状态迁移的数据通路          | RDMA、Scale-Up 具体协议                    |
| 推理引擎 KV Cache 管理  | 容量、存储组织、层级         | PagedAttention、RadixAttention、淘汰与调度算法 |
| 推理解耦              | 状态迁移字节数和存储代价       | PD/AF 解耦策略、负载均衡与请求调度                  |
| Agent 记忆          | 可复用的计算状态           | 语义记忆、知识检索和长期经验                        |

特别注意，**KV Cache 与 Agent Memory 不是一个概念**。

KV Cache 保存的是模型计算产生的中间状态，Agent Memory 保存的是可以被检索和使用的语义信息。二者可能采用同一套物理存储基础设施，但访问语义和生命周期不一样。

# **七、推荐配图清单**

建议全文约 12～16 张图，优先采用论文和厂商官方资料。

| 位置  | 推荐图片                 | 来源                |
| --- | -------------------- | ----------------- |
| 第1节 | GQA、MLA、DSA 状态结构图    | 对应模型论文            |
| 第1节 | SSM 递归状态结构图          | Mamba 论文          |
| 第1节 | Latent Diffusion 架构图 | LDM 论文            |
| 第1节 | 世界模型状态图              | DreamerV3 论文      |
| 第2节 | 逻辑块与物理块映射图           | PagedAttention 论文 |
| 第3节 | GPU/CPU/外部存储分层图      | SGLang HiCache    |
| 第3节 | 分布式 KV Pool 架构图      | Mooncake Figure 2 |
| 第3节 | 多存储后端架构图             | LMCache           |
| 第4节 | G1～G4、G3.5 存储层级图     | NVIDIA CMX        |
| 第4节 | 存储处理器架构与产品图          | BlueField-4、STX   |
| 第4节 | 超节点上下文存储架构及产品图       | 华为 OceanStor M900 |
| 第4节 | PCIe 6.0 SSD 产品图     | KIOXIA CM10       |
| 第5节 | 容量增长与层级变化图           | 实验一               |
| 第5节 | 临界曲线与 Goodput 热力图    | 实验二               |

其中，华为 M900 的芯片内部微架构图是否已经完整公开，还需要 Codex 进一步核查。如果没有公开原图，应采用官方公开的系统架构资料，并明确标注自行绘制的数据路径为原理抽象，不能将推测的内部架构当作真实产品架构。

# **八、可以直接交给 Codex 的修改指令**

请重新修改《LLMSys》第七章 7.6《KV Cache 与推理状态存储》的 reference.md，暂不进入正文撰写阶段。

## 一、核心定位

本节属于 AI 存储系统，而非推理引擎软件优化章节。

围绕推理状态如何产生、组织、存储、共享、迁移和回填展开，重点分析大模型、生成式 AI 和 Agentic AI 对存储硬件、分层架构和集群存储系统带来的变化。

压缩 PagedAttention、Prefix Hash、RadixAttention、缓存淘汰等具体软件算法，将其留给推理引擎章节。

## 二、调整正文目录

采用五个二级标题：

1. AI 推理状态与存储负载
2. KV Cache 的存储组织与复用
3. 推理状态的分层与分布式存储
4. 新型推理上下文存储架构
5. 推理状态存储的系统性能分析

每个二级标题原则上控制在 2～3 个三级标题。

将原有非 KV 推理状态前置到第一小节，统一比较 Transformer、MLA/DSA、SSM、Gated DeltaNet、Diffusion、视频生成与世界模型的状态形状、精度、容量增长规律和访问行为。

## 三、强化贯穿案例

保留 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE。

使用全书统一参考模型参数，统一采用 KiB、MiB、GiB 等二进制容量单位。

明确区分：

- 逻辑状态容量。
- 物理分配容量。
- 实际计算读取量。
- 跨节点迁移字节量。
- 集群共享与复制后的状态容量。

32K Token 时，按现有参考模型假设，50B Dense 逻辑状态容量约为 2.192 GiB，500B-A40 MoE 约为 1.781 GiB。

不得将 DSA Top-K 实际读取量直接等同于完整历史存储容量。

## 四、强化真实系统及硬件架构

重点补充：

1. SGLang HiCache 的分层存储架构。
2. Mooncake 的分布式 KV Cache Pool。
3. LMCache 的独立状态存储层。
4. NVIDIA CMX、BlueField-4、STX 与 Spectrum-X。
5. 华为 OceanStor M900、UnifiedBus 与共享上下文存储。
6. KIOXIA CM10 等面向 AI 上下文缓存的 SSD。
7. HBF、3D RAM、CXL Memory 等候选存储技术的适用边界。

必须使用真实论文架构图、厂商官方产品图及公开硬件架构图。

沿 GPU/NPU、HBM/LPDDR、DMA、互联、DPU/存储控制器、DRAM Buffer、SSD/NAND 串联端到端数据通路。

不得依据营销资料推测未公开的芯片微架构。

分层与分布式存储、新型上下文存储架构合计约占全文 50%。

## 五、仅保留两个实验

实验一：不同模型架构的推理状态容量与分层存储需求。

输出上下文长度—容量曲线、并发数—容量曲线、物理容量分解图、分层存储占用变化图。

实验二：状态回填与重新计算的性能拐点。

输出回填带宽—延迟曲线、并发数—P99 TTFT 曲线、带宽与并发数—Goodput 热力图、存储与重计算的性能临界线。

仿真实验需要注明参数来源、假设、单位及适用边界，提交可复现代码。没有真实测量依据的参数不得标注为实测。

## 六、配图及写作规范

以一张完整的 AI 推理状态存储系统架构图作为全节主线。

每张图必须对应明确的技术问题，将宏观架构、微观硬件数据通路、工作负载变化以及实验结果串联起来。

优先第三方原图，减少文字堆砌及大表格。传统存储、网络与软件基础概念只做必要引用，不重复展开。

修改完成后，输出新版 reference.md、原图来源清单、两个实验的详细设计以及与其他章节的边界检查，提交 Gate 1 评审。

# **九、最终建议**

我认为 7.6 不应该仅仅是一节介绍如何节省显存的文章。

它真正应该讲清楚的是 AI 存储系统中的一次架构变化：

### **GPU/NPU 本地 KV Cache**

计算设备内部的中间状态

### **多级推理状态存储**

显存、内存与 Flash 协同

### **超节点共享上下文存储**

计算与状态存储部分解耦

### **集群级推理状态资源池**

上下文跨节点共享和复用

建议保留原有章节名称 **7.6 KV Cache 与推理状态存储**，不必再拆分新的章节。增加硬件架构的比重，同时压缩软件管理算法，即可使这一节更符合《大模型系统》第七章的整体定位。

按上述方向修改后，我预计大纲可以达到 **9/10** 的水平，再进入正文撰写。