<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.3 分布式存储与 AI I/O

## 本轮整合计划与依据

**图文分工**　以 fabrics 图作为 7.4–7.7 共用的物理路径参照。计算与存储共网时按方向核算，保留 3FS vnext 原文单位和十进制换算。

**原课件对照**　ZOMI，[03Connect.pdf，第 6–15 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/03Connect.pdf#page=6)与[04Object.pdf，第 6–16 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/04Object.pdf#page=6)分别讨论接入和寻址。对照[02Hardware.pdf，第 20–29 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/02Hardware.pdf#page=20)与 SNIA、NVMe、S3 的接口定义，按 A:70 的区间比较三种读法。硬件例图复用 7.1 的 Micron 9550 和本节 DDN、A800，产品不与三种接口逐列绑定。

先看 [3FS vnext 论文](https://github.com/deepseek-ai/3FS/blob/vnext/docs/3fs_paper.pdf) Figure 3 的后训练与评估，再从最慢 Rank 回查客户端、分片与副本。§5 的训练集群与 Figure 7 的 KV 集群分开统计。原图按 TiB/s，网口按十进制 GB/s。以 Ceres 实物与 DBox 接线对照盘到网络的路径，转入 7.6 时只带入整请求读取的计时边界。

---

**大纲范围**　从芯片、节点、超节点到数据中心的存储扩展；本地 NVMe SSD、CXL 内存扩展与池化；分布式文件系统、对象存储和 AI 存储集群；GPU、NIC 与存储设备之间的 I/O 路径。计划占全章 10%。

# **7.3 分布式存储与 AI I/O：章节规划与写作建议**

但目前还存在一个比较明显的问题：**大纲是按照存储技术分类来组织的，而不是按照 AI 系统的存储架构和端到端数据通路来组织的。**

考虑到第七章是《大模型系统》的硬件篇，我建议本节重点回答以下五个问题：

- AI 节点、超节点和数据中心如何组织存储硬件？
- 为什么 AI 集群需要专门的高性能存储网络？
- 分布式存储如何同时向成百上千张 GPU 提供数据？
- 数据如何从远端 NVMe SSD 经过网络直接进入 GPU 显存？
- 当 GPU 集群规模增加时，存储容量、带宽、IOPS 和尾延迟如何影响系统性能？

本节不应该成为 Ceph、Lustre、NVMe-oF 等技术的知识合集，而应该讲清楚 **AI 存储系统的宏观架构、微观数据通路以及规模化扩展能力**。

## **一、当前大纲需要调整的地方**

| 当前内容              | 修改建议                       |
| ----------------- | -------------------------- |
| 本地 NVMe SSD       | 保留，讲清其在 AI 节点中的缓存和暂存作用     |
| CXL 内存扩展与池化       | 大幅压缩，避免重复第 6.3 节及前面的存储介质内容 |
| DeepSeek 3FS      | 强化，作为真实 AI 集群的贯穿案例         |
| Ceph、Lustre       | 压缩，不展开传统文件系统内部机制           |
| AI 存储集群           | 大幅强化，补充真实硬件产品及集群架构         |
| GPUDirect Storage | 强化，从硬件拓扑和实际 DMA 数据通路展开     |
| MLPerf Storage    | 保留，用于验证系统级性能，而不是单独介绍基准测试   |

我认为最需要补充的是两个内容：

1. **AI 存储网络（Storage Fabric）**：它与 Scale-Up、Scale-Out 计算互联是什么关系？为什么有的 AI 数据中心独立建设存储网络，有的则采用计算和存储融合网络？
2. **现代 AI 存储硬件架构**：存储服务器内部是什么样的？CPU、DPU、NIC、PCIe Switch、NVMe SSD 如何组织？存储系统为什么能够独立扩展容量和 I/O 性能？

这两个内容也是本节区别于传统分布式存储教程的关键。

## **二、建议修改后的章节目录**

建议控制在 **4 个二级小节、9 个三级小节**，不再继续拆分。

## **7.3 分布式存储与 AI I/O**

**1. AI 集群存储架构**

- 1.1 从 AI 节点、超节点到数据中心
- 1.2 计算网络与存储网络

  **2. AI 分布式存储系统**
- 2.1 存储节点与全闪存硬件架构
- 2.2 分布式文件与对象的并行访问
- 2.3 存算分离与 AI 存储集群

  **3. AI I/O 与 GPU 直通**
- 3.1 传统 I/O 与 GPUDirect Storage
- 3.2 端到端硬件数据通路与带宽瓶颈

  **4. AI 存储集群的规模化扩展**
- 4.1 并发 I/O 与存储带宽扩展
- 4.2 存储瓶颈与 GPU 利用率

四个部分分别对应：**系统拓扑 → 存储架构 → 数据通路 → 性能扩展**。

## **三、各小节的核心内容与写作建议**

### **1. AI 集群存储架构**

这是本节的开篇，建议不要从 NVMe、Ceph 或文件系统的定义开始，而是直接从一个完整的 AI 数据中心架构展开。

### **AI 数据中心的计算与存储架构**

建议的章节主线示意图。正式正文应结合真实 AI 集群的原始拓扑图，而不是仅使用此类抽象示意图。

#### **1.1 从 AI 节点、超节点到数据中心**

结合第 5 章芯片、第 6 章互联，解释不同层次的存储组织：

- **芯片内**：SRAM、HBM，提供计算过程中的高速工作集访问。
- **节点内**：Host DRAM、本地 NVMe SSD，提供缓存、模型装载和数据暂存。
- **超节点内**：多个计算节点的存储资源与访问路径，必要时引入内存池化。
- **数据中心**：独立部署的分布式全闪存存储集群、对象存储和容量型存储。

CXL 在这里只需要讲清楚一个关键区别：CXL 内存扩展属于内存语义，而 NVMe SSD 属于存储 I/O 语义。不能简单将二者看作同一种存储池，也不能默认 CXL 内存池可以被所有 GPU 透明共享。

[image](https://www.google.com/s2/favicons?domain=https://docs.kernel.org\&sz=32)

The Linux Kernel documentation



#### **1.2 计算网络与存储网络**

我建议这是本节新增的一个重点。

一方面，第六章讲的主要是 GPU 之间的通信；另一方面，第七章需要研究数据如何在 GPU 集群与存储系统之间流动。

[Network Fabrics — NVIDIA DGX SuperPOD: Next Generation Scalable Infrastructure for AI Leadership Reference Architecture Featuring NVDIA DGX GB200](https://images.openai.com/static-rsc-4/3jUYadgYJ0OE2gbKfigE_fxbm_lCZk4L1F1OKh7vkqvedzEuE7Hk2LPwwHyNjU3Bl7Mre8N7YY-YI3F2aan5cRTHxfkll8JVlixZGJI1gTYpKdWREBVMkFWJ66ZKfo7MmZdNsRlS3JFUFpsxPzpavomFUS4aCepnBYUKBl_gPgk?purpose=inline)

**独立存储网络**

NVIDIA DGX SuperPOD

[幻方 AI DeepSeek 模型背后的万卡集群建设_幻方ai-CSDN博客](https://images.openai.com/static-rsc-4/5hXsE7so4Y65mrWzYhT_f6YVpX0Eif4mnl12ApEsqFBHSZiTVVWxMnWiB7p51MAU5YBXMJFzevIvDdF980sv7pSEmvzZG41xK37Akwk9nUA6f6zNrnawTCHLy2JEfv_eigqEDFPN0GTh-DlJoKbjDxru2eupxA3y8owsD9poYsk?purpose=inline)

**计算与存储融合网络**

DeepSeek Fire-Flyer 2

这两个方案非常值得对照分析：

- **NVIDIA GB200 SuperPOD**：计算 InfiniBand Fabric 与存储 Ethernet Fabric 分开组织，存储网络承担独立的高速数据访问任务。
- **DeepSeek Fire-Flyer 2**：采用计算与存储融合的网络架构，通过拓扑设计及流量管理缓解不同类型数据之间的竞争。

这不是简单的方案优劣问题，而是网络成本、带宽利用率、拥塞隔离、业务负载之间的系统设计取舍。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

docs.nvidia.com+1



建议直接引用：

- [NVIDIA GB200 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html?utm_source=chatgpt.com)：Figure 13、14、15。
- [Fire-Flyer AI-HPC 原论文](https://arxiv.org/html/2408.14158v1?utm_source=chatgpt.com)：Figure 5。

### **2. AI 分布式存储系统**

这是整个章节另一个需要重点展开的地方。建议篇幅占本节约 35%。

#### **2.1 存储节点与全闪存硬件架构**

目前的 `reference.md` 对存储服务器本身的硬件结构讲得还不够。

建议选择真实的 AI 存储产品，展示其内部的：

- CPU、DRAM 和存储控制器。
- PCIe Switch 与多块 NVMe SSD。
- 高速 NIC、DPU 与 RDMA 网络。
- SSD 数量、控制器带宽、网络出口带宽之间的匹配关系。
- 多节点独立扩展容量与带宽的方式。

[OceanStor A800 - Next-Gen High-Performance Distributed File Storage - Huawei Enterprise](https://images.openai.com/static-rsc-4/ucd1LDFnSHBKm4qSFbxis1KPAqHMEc9Y9rjoOiYzz2v05BCX_jo4HELeDIr8d6TL5De-xNy8SGv3vpwDPYDdenA_jVI9aVh0G9I6DfOiMp5_ksKuHOm3mKGM54z36fmqXSqXljcowaAK2P22JoPQyX-he4stno7NFXCLOuGPm0Y?purpose=inline)

**华为 OceanStor A800**

国产 AI 全闪存存储系统，适合介绍高密度存储硬件、多控制器扩展及 AI I/O 加速。

[官方产品资料](https://e.huawei.com/en/products/storage/ai-storage/oceanstor-a800?utm_source=chatgpt.com)

[The 21 Hottest Products At Nvidia GTC 2024](https://images.openai.com/static-rsc-4/jd_RoYfROdvIdRSpLJv-JgDmhw0n781cefXWJVHehcy5rWcz0RVblFTjkUa3g3nyhnpLamEdS9OeNU7zqkb-e1GzijBjbHTW293dKZqCFJrQupezgAgguaoz1hBfC8RDWCbnbCJI8NEYW8FbcbrsUBavANAUGO_vjnc8NJbWQJ0?purpose=inline)

**DDN AI400X2**

适合讲解面向 AI/HPC 的全闪存存储设备、并行文件系统与集群部署方式。

[官方产品手册](https://www.ddn.com/wp-content/uploads/2024/09/ddn-a3i-data-sheet-2024-rebrand-v4-1.pdf?utm_source=chatgpt.com)

[The VAST Platform White Paper - VAST Data](https://images.openai.com/static-rsc-4/StpV7jbV7lO0oKH5b0Zacex3ao3Vq6jouz5HBpwsd2XUehBSzSuITRGBAq8oaKZjqKJye9GwFosodRyey22Cds8MoGRPB52M2FnE03Cq1eGONCplyMh_Gljv8mXVa_nfu_OXY5X-098ilKPZLjKYbv97BnhKUeIZwrOSInJ2Bw8?purpose=inline)

**VAST Data DASE**

适合讲解存储服务计算节点与 SSD 资源分离、共享后端 NVMe Fabric 的架构。

[官方架构及产品资料](https://www.vastdata.com/technology/supermicro?utm_source=chatgpt.com)

与第六章的互联交换机类似，我希望这里不只是展示产品外观，还要尽可能找到真实的控制器硬件框图、机箱内部结构和数据通路图。

如果厂商没有公开内部芯片架构，不应自行推测其内部实现。

#### **2.2 分布式文件与对象的并行访问**

这里没有必要详细讲解 Ceph 的 CRUSH 算法、Lustre 的元数据管理、RAID 算法或者分布式一致性协议。

只需要讲清楚三个层面的区别：

- **块存储**：向客户端提供逻辑块设备，例如 NVMe-oF。
- **文件存储**：提供共享文件命名空间，例如 Lustre、3FS、WEKA。
- **对象存储**：以对象为数据访问单位，适用于大规模数据集和容量存储等场景。

真正值得展开的是：一个模型文件或者数据集如何分布在多个存储节点上，多个 GPU Rank 如何并发访问这些分片。

### **并行文件访问与数据条带化**

虚线表示元数据访问，蓝色实线表示并行数据访问。实际副本及条带策略根据具体文件系统决定。

建议将 DeepSeek 3FS 作为这里的主案例，解释其四个部分：

- Cluster Manager
- Metadata Service
- Storage Service
- Client

重点讲清元数据与数据访问路径分离，以及文件 Chunk 如何映射到不同的存储设备，使并行读取充分利用 SSD 与 RDMA 网络的能力。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



主要参考：[3FS Design Notes](https://github.com/deepseek-ai/3FS/blob/main/docs/design_notes.md?utm_source=chatgpt.com)。

#### **2.3 存算分离与 AI 存储集群**

建议基于三个代表性的架构展开，不需要堆砌更多厂商。

| 代表方案          | 核心架构特点                   |
| ------------- | ------------------------ |
| DeepSeek 3FS  | 面向大规模 AI 集群的高吞吐分布式文件系统   |
| DDN EXAScaler | 并行文件系统与专用全闪存硬件           |
| VAST DASE     | 存储服务计算资源与存储容量独立扩展，共享后端存储 |

其中 VAST 的 DASE 架构特别值得加入，因为它不仅仅是把 SSD 放到远程服务器，而是通过 NVMe Fabric 将存储服务计算节点与底层存储设备解耦。

[image](https://www.google.com/s2/favicons?domain=https://www.vastdata.com\&sz=32)

VAST Data



[The VAST Platform White Paper - VAST Data](https://images.openai.com/static-rsc-4/StpV7jbV7lO0oKH5b0Zacex3ao3Vq6jouz5HBpwsd2XUehBSzSuITRGBAq8oaKZjqKJye9GwFosodRyey22Cds8MoGRPB52M2FnE03Cq1eGONCplyMh_Gljv8mXVa_nfu_OXY5X-098ilKPZLjKYbv97BnhKUeIZwrOSInJ2Bw8?purpose=inline)

[vastdata.com](https://www.vastdata.com/whitepaper?utm_source=chatgpt.com)

推荐原图来源：[VAST Data 官方架构白皮书](https://www.vastdata.com/whitepaper?utm_source=chatgpt.com)。

### **3. AI I/O 与 GPU 直通**

这是本节最具有 AI 硬件技术特色的部分，应当重点保留。

#### **3.1 传统 I/O 与 GPUDirect Storage**

建议从三个真实的数据通路展开，对照 GPU、CPU、Host Memory、PCIe Switch、NIC 和 SSD 在每条路径上的作用。

[Nvidia finalizes GPUDirect Storage 1.0 to accelerate AI, HPC | TechTarget](https://images.openai.com/static-rsc-4/Cwrbgo7F-XG55mB-Lw_jCwim_idQZ1XL615QrS0bthAfvBHHbXFYozmH7wIOLwDi1-l1D66ZasvVhI71p37riv6K31b0qtqXOj6uLKyMn_kG3zG79ehPSTSJOqImJxdEsbr5Da81VcJsEhN-lCsePHMhmDiGvBNZGbMSHqZD7_A?purpose=inline)

[techtarget.com](https://www.techtarget.com/searchstorage/news/252503292/Nvidia-finalizes-GPUDirect-Storage-10-to-accelerate-AI-HPC?utm_source=chatgpt.com)

这张 NVIDIA 官方的 GDS 架构图非常适合直接引用，原图就对比了传统 I/O、本地直通和远端直通三种方案。

[image](https://www.google.com/s2/favicons?domain=https://developer.download.nvidia.com\&sz=32)

developer.download.nvidia.com



原图来源：[NVIDIA GPUDirect Storage Technical Overview，Figure 1](https://developer.download.nvidia.com/public-files/magnum-io/accelerating-gpu-storage-communication-with-nvidia-magnum-io-gpudirect-storage-technical-overview.pdf?utm_source=chatgpt.com)。

### **三种 I/O 数据通路**

传统 I/O：Host DRAM 中转

NVMe SSD

Host DRAM

GPU HBM

本地 GDS：PCIe P2P 直通

NVMe SSD

PCIe Fabric

GPU HBM

远端 GDS：存储网络与 GPU Direct RDMA

远端存储

RDMA 网络

本地 NIC

GPU HBM

这里有几个细节需要特别注意：

- GDS 绕过的是计算节点的 Host Memory 中转，不代表完全绕过 CPU 控制。
- GPUDirect RDMA 与 GPUDirect Storage 不是同一项技术。
- 远端存储服务器是否存在自己的内存中转，需要根据具体存储系统实现判断。
- GPU 直通不意味着数据预处理自动消失，例如视频解码、图像增强、压缩数据处理仍然有相应的计算开销。
- PCIe 拓扑、P2P 支持、文件系统和驱动兼容性会影响直通路径能否真正生效。

#### **3.2 端到端硬件数据通路与带宽瓶颈**

建议将本节与第 6.3 节 PCIe、第 6.9 节 RDMA 串起来。

对于远端存储的读路径，应当建立统一的带宽模型：

\\[ B\_{\mathrm{I/O}}\leq\min \begin{cases} B\_{\mathrm{SSD}}\\\ B\_{\mathrm{Storage\ Controller}}\\\ B\_{\mathrm{Storage\ NIC}}\\\ B\_{\mathrm{Fabric}}\\\ B\_{\mathrm{Compute\ NIC}}\\\ B\_{\mathrm{PCIe}}\\\ B\_{\mathrm{GPU\ ingress}} \end{cases} \\]

实际上还需要考虑共享链路、并发请求、读写竞争、协议开销和数据分布偏斜。

这一公式的意义不在于数学复杂度，而是让读者理解：**存储集群的总带宽很高，不等于每张 GPU 都能够获得足够的有效 I/O 带宽。**

### **4. AI 存储集群的规模化扩展**

建议使用 DeepSeek Fire-Flyer 2 的真实硬件数据来建立直观的系统量级认知。

### **Fire-Flyer 2 AI 存储集群**

2024 年技术报告披露的 3FS 集群配置

存储服务器

# **180 台**

NVMe SSD

# **2,880 块**

存储容量（镜像冗余后）

# **>20 PiB**

实际聚合读取带宽

# **8 TB/s**

理论网络出口带宽

9 TB/s

实际聚合读取吞吐

8 TB/s

原论文 Section VI-B、Table IV。实际读取吞吐约为理论网络出口带宽的 89%。

每台存储节点配置 16 块 15.36 TB NVMe SSD、两张 200 Gbps InfiniBand NIC。这个案例能够很好地将单盘、单节点、网络出口和整个分布式存储集群的性能串联起来。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



此外，应该明确区分不同 AI 负载：

- **LLM 训练**：通常更应关注 Checkpoint 的突发读写和恢复效率，不能笼统认为训练数据读取始终是主要瓶颈。
- **多模态、视频生成、世界模型**：大规模图像和视频数据可能产生持续的高吞吐读取需求，同时涉及数据解码及预处理。
- **大模型推理**：模型冷启动、权重装载、模型切换与外部缓存访问。
- **Agent 系统**：检索、向量数据、记忆及大量不规则数据访问。

NVIDIA GB200 SuperPOD 的存储设计指南也区分了 LLM 与多模态训练的存储负载需求，而非采用统一的 GPU 带宽指标。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

docs.nvidia.com



这里简单建立不同负载与存储系统的关系即可，具体的数据组织和缓存管理留给后续章节。

## **四、实验规划：只保留两个实验**

建议两个实验分别讨论**单节点的数据通路**和**整个集群的规模化扩展**，并且直接融入对应正文，不要集中放在文章末尾。

### **实验一：不同 I/O 路径下的模型加载与带宽瓶颈**

放在第 3 小节。

以全书统一的 LLMSys-500B-A40 MoE 为例，假设完整模型采用 FP8 权重存储，权重约为 500 GB，暂不计量化元数据及其他额外开销。

注意：**这里是装载全部专家权重，因此按 500B 总参数量计算，而不是按 40B 激活参数量计算。**

实验比较：

1. Host DRAM 中转。
2. 本地 NVMe + GDS。
3. 远端分布式存储 + GDS。
4. 不同比例的本地缓存命中。

下面是参考大纲中 8 GPU 带宽算例的交互式表达：

### **AI 节点 I/O 带宽仿真**

假设每张 GPU 的目标 I/O 带宽为 4 GB/s，本地缓存及其他链路带宽暂时不构成瓶颈。

GPU 数量

4816

远端存储可用带宽

**24 GB/s**

本地缓存命中率（字节）

**0%**

远端读取需求

# **32.0 GB/s**

每 GPU 有效读取带宽

# **3.00 GB/s**

500 GB 权重装载估计

# **20.83 s**

目标带宽满足程度

# **75.0%**

远端存储带宽不足

在其他路径带宽充足的理想条件下，本地缓存命中率至少需要达到 25.0%。

简化理论模型，不是硬件实测；不包含文件打开、数据转换、调度、尾延迟及 GPU 容量限制，假设权重可以由目标设备完整接收。

正式实验建议输出三类图：

- 三种 I/O 路径的硬件数据通路对比图，标记每跳实际传输字节数。
- I/O 请求大小（4 KiB～16 MiB）与有效带宽的关系曲线。
- 缓存命中率与权重装载时间的关系曲线。

NVIDIA 官方 GDS 技术白皮书的 Figure 2 已经提供了 I/O 请求大小与 GDS 带宽之间关系的实际基准测试，可以作为仿真模型的参考依据，不能直接把厂商性能倍数设定为通用常数。

### **实验二：分布式存储集群的扩展效率与热点**

放在第 4 小节。

以 GPU 集群和存储集群数量作为两个独立变量：

- GPU 规模：8、32、64、256、512、1024。
- 存储节点：2、4、8、16、32、64。
- 存储网络带宽。
- 均匀条带与热点访问。
- 不同程度的并发读写竞争。

建议至少提供以下三张可视化结果。

### **图 A：存储集群扩展曲线**

以下为两种假设扩展模型的示意数据，并非实测值。

理想线性扩展受网络上限限制

0 GB/s700 GB/s1400 GB/s2100 GB/s2800 GB/s248163264

### **图 B：GPU 数量与存储节点数量的匹配**

示意假设：每存储节点 40 GB/s，每 GPU 需求 4 GB/s，暂不考虑其他链路瓶颈。

### **图 C：存储访问偏斜导致 Rank 等待**

每个 Rank 的模拟读取完成时间

Rank 0

40ms

Rank 1

42ms

Rank 2

38ms

Rank 3

44ms

Rank 4

41ms

Rank 5

100ms

Rank 6

43ms

Rank 7

39ms

对于需要等待全部 Rank 完成 I/O 的同步阶段，最慢 Rank 决定该阶段的完成时间。

这三个图比单纯输出一个仿真的结果表格更有意义，分别表达：

1. 增加存储节点为什么不能一直线性提高吞吐。
2. GPU 集群与存储集群的资源配比。
3. 为什么聚合带宽达标了，GPU 仍然可能因为局部 I/O 热点出现等待。

实验基准可以参考 [MLPerf Storage](https://mlcommons.org/benchmarks/storage/?utm_source=chatgpt.com)，但需要注意区分模拟加速器负载与实际 GPU 训练利用率，不能将二者直接等同。

[image](https://www.google.com/s2/favicons?domain=https://mlcommons.org\&sz=32)

MLCommons V3.0 Results



## **五、建议重点引用的第三方原图**

建议正式文章中优先加入以下原图，减少自行绘制通用概念图的数量。

| 原图来源                                   | 主要用途                | 优先级 |
| -------------------------------------- | ------------------- | --- |
| NVIDIA GB200 SuperPOD Figure 13、15     | AI 存储网络真实拓扑         | 必选  |
| Fire-Flyer AI-HPC Figure 5             | 计算与存储融合网络           | 必选  |
| DeepSeek 3FS 官方设计文档                    | 文件分片与并行访问           | 必选  |
| NVIDIA GDS Technical Overview Figure 1 | 三种 GPU I/O 数据通路     | 必选  |
| NVIDIA GDS Technical Overview Figure 2 | I/O 请求大小与性能曲线       | 必选  |
| VAST DASE Whitepaper                   | 存算分离与 NVMe Fabric   | 高   |
| 华为 OceanStor A800                      | 国产 AI 存储硬件          | 高   |
| DDN AI400X2 Datasheet                  | AI 全闪存存储设备          | 高   |
| DAOS Architecture                      | 用户态 I/O 与 NVMe 存储架构 | 可选  |

DAOS 也有不错的官方硬件与软件架构图，可以作为补充，但不建议再单独增加一个小节。

[DAOS 官方架构文档](https://docs.daos.io/latest/overview/architecture/?utm_source=chatgpt.com)

图源链接和核心资料已经进行了检索核对；不过个别厂商内部硬件框图的公开程度及图片再发布授权，还需要 Codex 在实际整理图片时逐一确认。上面的图片预览仅用于选图参考，应以官方链接中的原图为准。

## **六、与全书其他章节的边界**

这是重构本节时需要特别明确的。

| 内容                            | 应当放置的位置       |
| ----------------------------- | ------------- |
| SRAM、HBM、DRAM、HBF、SSD 介质技术    | 7.1 等前置存储介质章节 |
| PCIe、CXL 的协议与互联原理             | 6.3           |
| InfiniBand、Ethernet、RDMA 协议机制 | 6.8、6.9       |
| 分布式存储硬件、存储网络、GPU I/O          | **7.3 本节**    |
| 数据集组织、训练数据读取流水线、Checkpoint    | 7.4           |
| KV Cache 的分层存储及调度策略           | 后续推理存储相关章节    |
| 大规模集群硬件实际压测                   | 第 8 章         |

尤其不要在 7.3 中重新详细展开第六章的 RDMA、PCIe 和 CXL 协议。

## **七、可直接交给 Codex 的修改指令**

请重新规划 LLMSys 第 7.3 节《分布式存储与 AI I/O》的 reference.md，并据此生成独立的写作 PLAN。

本节属于 AI 系统硬件篇，以 AI 节点、超节点及数据中心的存储硬件架构、存储网络、端到端 I/O 数据通路和规模化扩展为核心，不要编写传统分布式存储技术教程。

### 一、调整章节结构

1. AI 集群存储架构
   - 从 AI 节点、超节点到数据中心
   - 计算网络与存储网络
2. AI 分布式存储系统
   - 存储节点与全闪存硬件架构
   - 分布式文件与对象的并行访问
   - 存算分离与 AI 存储集群
3. AI I/O 与 GPU 直通
   - 传统 I/O 与 GPUDirect Storage
   - 端到端硬件数据通路与带宽瓶颈
4. AI 存储集群的规模化扩展
   - 并发 I/O 与存储带宽扩展
   - 存储瓶颈与 GPU 利用率

### 二、核心写作要求

- 使用 NVIDIA GB200 SuperPOD 和 DeepSeek Fire-Flyer 2 的真实集群拓扑，对比计算网络与存储网络的分离、融合两种架构。
- 强化存储节点内部 CPU、DRAM、NIC/DPU、PCIe Switch、NVMe SSD 的硬件连接及数据通路。
- 增加华为 OceanStor A800、DDN AI400X2、VAST DASE 的真实产品图与官方架构图。
- 以 DeepSeek 3FS 为贯穿案例，讲清元数据访问、数据条带化、并行读取和规模化扩展。
- 重点分析传统 I/O、本地 GDS、远端 GDS 的硬件数据通路，并明确 GPU 直通的实际生效条件。
- 压缩 Ceph、Lustre、RAID、一致性算法等传统技术内容。CXL 仅用于说明内存扩展与存储 I/O 的区别。
- 保持对 LLM、多模态、视频生成、Diffusion、世界模型及 Agent 等 AI 负载的覆盖，明确不同负载的存储需求差异。

### 三、图文要求

优先引用官方原图：

- NVIDIA GB200 SuperPOD Network Fabrics：Figure 13、14、15。
- Fire-Flyer AI-HPC（arXiv:2408.14158）：Figure 5、Section VI-B、Table IV。
- DeepSeek 3FS Design Notes。
- NVIDIA GPUDirect Storage Technical Overview：Figure 1、Figure 2。
- VAST DASE 官方白皮书。
- 华为 OceanStor A800、DDN AI400X2 官方产品资料。

优先使用真实产品图、硬件框图及论文原图。无法获得公开内部架构的部分，不得推测或伪造内部实现。所有原图标注出处并检查引用许可。
