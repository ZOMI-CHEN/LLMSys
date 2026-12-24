<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.8 InfiniBand 与 AI Ethernet

**规划与性能分析**　沿 HCA、Switch、Subnet Manager 比较 InfiniBand 分层、Virtual Lane、Service Level、信用流控、路由、QoS、HDR/NDR/XDR、Quantum 与 SHARP。对照 Ethernet 二三层转发、TCP/IP、RoCEv2、无损以太网、Spectrum-X、Broadcom、中国移动 GSE 和 UEC/UET 的 Scale-Out 方案。按训练与 MoE 流量比较传输语义、可靠性、端网协同、多路径、拥塞反馈、有效带宽、时延、规模与成本。执行通路见 6.9，交换与拥塞机制见 6.10。

**大纲范围**　InfiniBand、Ethernet、网络协议栈、Ultra Ethernet、UET、多路径传输与拥塞遥测。

**面对大模型的训练和推理负载，为什么数据中心需要专门的 AI 网络？InfiniBand 和 AI Ethernet 分别如何通过协议、硬件架构和端网协同解决这些问题？**

目前有五个地方值得优化：

- **技术分类需要调整。** InfiniBand 是完整的互联体系，RoCEv2 和 UET 是传输方案，Spectrum-X 是端网协同产品体系，GSE 则是全调度以太网技术架构，不能简单地放在同一层级比较。

- **增加真实硬件架构。** 不能仅仅讨论协议栈，需要结合 ConnectX、Quantum、Spectrum、Tomahawk、Jericho 等实际芯片和设备。

- **突出数据通路。** 同一笔数据进入 InfiniBand 和 Ethernet 网络后，经过哪些协议层和硬件组件，如何转发、流控、重传和完成交付。

- **加强新一代 AI Ethernet。** 不应止步于 RoCEv2、PFC 和 ECN。UEC 已于 2026 年 10 月发布 1.1 规范，需要纳入最新的协议演进。

  [image](https://www.google.com/s2/favicons?domain=https://ultraethernet.org\&sz=32)

  Ultra Ethernet Consortium

- **明确与前后章节的技术边界。** 6.7 已讨论网络拓扑，6.9 将讨论 RDMA 执行通路，6.10 将讨论交换与拥塞控制，本节重点是协议架构及实际产品如何组织成完整的 AI 网络系统。

## **二、推荐的技术主线**

我建议采用从传统 Ethernet 到 AI Ethernet 演进，同时与 InfiniBand 对照的方式组织全文。

建议作为 6.8 开篇技术主线图。两条技术路线最终服务于相同的大模型通信需求。

这张图也明确了本节的写作顺序：

**模型负载 → 网络协议 → 硬件架构 → 传输机制 → 实际产品 → 系统性能。**

## **三、推荐章节目录**

考虑到前面几节三级标题过于零碎的问题，本节建议只保留 **5 个二级标题、10 个三级标题**，两个实验分别融入正文，不单独设置实验章节。

**6.8 InfiniBand 与 AI Ethernet**

**1. InfiniBand 与 Ethernet 协议体系**

- 1.1 从传统数据中心网络到 AI 网络
- 1.2 InfiniBand、TCP/IP、RoCE 与 UET

**2. InfiniBand 架构与数据传输**

- 2.1 HCA、Switch 与 Subnet Manager
- 2.2 虚拟通道、信用流控与网络内计算

**3. Ethernet 与 RoCE 网络**

- 3.1 Ethernet 转发架构与 RoCEv2
- 3.2 无损网络与端网协同

**4. 新一代 AI Ethernet 架构**

- 4.1 Spectrum-X 与 Broadcom AI Ethernet
- 4.2 Ultra Ethernet、UET 与 GSE

**5. 大模型网络性能与工程选型**

- 5.1 训练与推理负载的网络性能
- 5.2 扩展能力、部署与成本

其中，第 2、3、4 节是技术主体，第 1 节负责建立直观认识，第 5 节负责回归系统分析。

# **四、具体写作规划**

## **1. InfiniBand 与 Ethernet 协议体系**

### **1.1 从传统数据中心网络到 AI 网络**

承接 6.1 的通信负载和 6.7 的 Scale-Out 网络拓扑。

传统数据中心网络和 AI 后端网络具有不同的流量特征：

| 传统数据中心    | AI 后端网络         |
| --------- | --------------- |
| 大量独立业务连接  | 大量同步集合通信        |
| 流量相对分散    | 突发性、同步性较强       |
| 主要关注请求响应  | 关注整组通信完成时间      |
| TCP/IP 为主 | RDMA 等低开销传输     |
| 单流性能与业务延迟 | 最慢通信参与者可能拖慢整体计算 |

特别需要解释为什么 AI 网络不仅需要高带宽，还需要：

- 低 CPU 参与度的数据传输。
- 高效的 GPU 显存之间通信。
- 大规模多路径负载均衡。
- 对乱序、丢包和拥塞的高效处理。
- 稳定的集合通信完成时间。

建议采用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为贯穿案例，同时说明 DiT、视频生成和多模态模型中的集合通信同样面临这些问题。

### **1.2 InfiniBand、TCP/IP、RoCE 与 UET**

这里需要一张非常直观的协议栈对比图。

协议栈概念对比。正式正文建议进一步使用 IBTA 和 UEC 的原始协议分层图。

这里需要讲清楚几个基础关系：

- RDMA 是一种远程内存访问机制，而不是某一种物理网络。
- InfiniBand 拥有原生的 RDMA 传输体系。
- RoCEv2 将 IB Transport 语义承载在 UDP/IP 和 Ethernet 之上。
- UET 是面向 AI/HPC 工作负载设计的新一代传输协议，不只是 RoCEv2 加上多路径。
- Ethernet 本身并不等于 TCP/IP。

建议增加一个很小的报文结构对比，将同一笔 RDMA Write 数据封装为 InfiniBand Packet 和 RoCEv2 Packet，展示各协议头部的区别。

**参考原图：**

- [IBTA RoCE Deployment Guide](https://www.roceinitiative.org/wp-content/uploads/2017/01/Demartek_IBTA_RoCE_Deployment_Guide_2017-01.pdf?utm_source=chatgpt.com)：包含 RDMA 与传统 TCP/IP 数据传输路径、RoCEv1 与 RoCEv2 协议栈对比图。
- [IBTA Volumes 1 and 2, Release 2.1](https://infinibandta.org/wp-content/uploads/2026/08/Whats-New-in-Vol.-1-and-2-Release-2.1-2026-07-31.pdf?utm_source=chatgpt.com)
- [Ultra Ethernet Specification History](https://ultraethernet.org/specification-history/?utm_source=chatgpt.com)

## **2. InfiniBand 架构与数据传输**

### **2.1 HCA、Switch 与 Subnet Manager**

建议按照三个层次展开：

| 层次  | 核心内容                         |
| --- | ---------------------------- |
| 端侧  | HCA、GPU/CPU 接口、传输引擎          |
| 网络侧 | InfiniBand Switch、端口、路由表、VL  |
| 管理侧 | Subnet Manager、地址分配、路由配置、QoS |

[NVIDIA InfiniBand アダプター | NVIDIA](https://images.openai.com/static-rsc-4/5TXgKPOzsXwRUx34qphaxj1DrYdlZV-7xkX6bQxdD3GY3eAN-uvu_z9_pE7PYxITzsVLmqv2r0vmnkVBxDOJTN5hEPPOe6yE4mV2UPtUBTmYa1cEK9a780-hCFdY6vYewFqfEIagaPZMXbE7nCkx_wYakc_ajrWncuNt6YSS_yE?purpose=inline)

**ConnectX-8 SuperNIC**

端侧网络适配器

[Q3400-RA Quantum-3 XDR 800Gb/s InfiniBand Switch | FiberMall](https://images.openai.com/static-rsc-4/A-d1zmqjcT7nE3hdAXsKJySP4xiPQgwJHpzyuknGiEGzRikrIW4FYlvDLAaUaDT9ON77o0L3zVUY049Bj5tYaGEXb6jqjq9bJ5bp8q5ZmFUnqT-ShPpRy0n_7pR0L7WVo8Td3AMxkk0Xvh3E3huEhyrXz-DDkLMhoheWO1AqFq4?purpose=inline)

**Quantum-X800**

IB 交换机系统

[InfiniBand Fabric Managed by UFM | NVIDIA UFM Enterprise User Manual](https://images.openai.com/static-rsc-4/qdNNV-R2EZlskSEjmIXz0FE5RmRLoz01tlJ_Tamhf9Dm1eUyk12ITdiD4SIlf3KtRRgsBU509fHV_nZcxayzJUuFYBzbkrg5fn56JeaVqIhzLZRbj0G-CLNfxChHaYlkZleKXuANlI_WiZOEN5WwTG37J9H-RtGiWXokzB3V0r0?purpose=inline)

**UFM / Subnet Manager**

网络管理与配置

正文必须有一张真实的 InfiniBand 集群架构图，从 GPU、HCA、交换机到远端 HCA 和 GPU 串联数据通路。

然后解释：

- HCA 如何承担传输协议的硬件处理。
- Switch 如何依据报文的目的信息完成转发。
- Subnet Manager 如何发现设备、配置路由和 QoS。
- 为什么 Subnet Manager 属于控制与管理路径，不直接参与每个数据包的转发。

再简要介绍硬件演进。

| InfiniBand | 典型 4-lane 端口速率 | 典型交换平台       | 典型端侧芯片     |
| ---------- | -------------- | ------------ | ---------- |
| EDR        | 100 Gb/s       | Switch-IB 时代 | ConnectX-4 |
| HDR        | 200 Gb/s       | Quantum      | ConnectX-6 |
| NDR        | 400 Gb/s       | Quantum-2    | ConnectX-7 |
| XDR        | 800 Gb/s       | Quantum-X800 | ConnectX-8 |

注意区分 SerDes Lane 速率、逻辑端口速率、物理连接器数量、芯片交换容量以及双向聚合带宽。以 Quantum-2 为例，其 64 个 400 Gb/s 端口对应 32 个 OSFP 连接器，双向聚合吞吐为 51.2 Tb/s。

[image](https://www.google.com/s2/favicons?domain=https://www.nvidia.com\&sz=32)

nvidia.com



**参考资料与产品原图：**

- [NVIDIA Introduction to InfiniBand Architecture](https://network.nvidia.com/pdf/whitepapers/IB_Intro_WP_190.pdf?utm_source=chatgpt.com)
- [NVIDIA RDMA Aware Networks Programming User Manual](https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17?utm_source=chatgpt.com)
- [NVIDIA DGX SuperPOD A100 Reference Architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf?utm_source=chatgpt.com)
- [NVIDIA Quantum-2 InfiniBand Architecture](https://www.nvidia.com/en-gb/networking/quantum2/?utm_source=chatgpt.com)
- [NVIDIA Quantum-X800 XDR Clusters](https://networking-docs.nvidia.com/nvidia-quantum-x800-xdr-clusters?utm_source=chatgpt.com)
- [NVIDIA Subnet Manager](https://networking-docs.nvidia.com/mlnxosum/3112006/subnet-manager?utm_source=chatgpt.com)

### **2.2 虚拟通道、信用流控与网络内计算**

这一部分是 InfiniBand 的技术核心，建议重点讨论四项能力。

[从零学习 InfiniBand-network架构（六）—IB协议链路层QoS如何实现-CSDN博客](https://images.openai.com/static-rsc-4/lKpXmJ5ZgF8-LHbOWIvecNJZ1oKG1dmSd0TNKbVWoOOFExdvhm2dFLR5ixPd2UYK_TLNTSRGcSjj_nNWHFCdLWHgue17hhMkKeJCGOX4t7VN6stYPYbQj78YHyq-DX8_QGM4jJNtqsvUO8fwx46oWdvZytP_apaIZd2j8UiC0D4?purpose=inline)

**Virtual Lane 与 Service Level**

不同服务等级如何映射到端口虚拟通道，实现逻辑队列隔离与 QoS。

[InfiniBand Essentials Every HPC Expert Must Know | PDF](https://images.openai.com/static-rsc-4/2ZnLR3X9vGMAx4SSXuCJfC8xGhCnaZcmDSb0ihcRAOzTjAW-ySQpeVutS-eo7ZYvLJ0vs2iTWa4L5uToorSOONZM68OYGQBF05axD0Hkpmrd2sdCLeqxQu-nfPOVpZMCZr5CWuIJW99JjxK9INN0ur0lHbISPrFTb4HLutQQO8Y?purpose=inline)

**Credit-based Flow Control**

接收端可用缓冲如何约束发送端的数据发送。

[NVIDIA Self-Healing Network Technology Enables Unbreakable Data Centers | Revolutionary Technology - Seattle IT Consulting, Quantum Networks, Certified Fiber Optic Technician](https://images.openai.com/static-rsc-4/nUUaIqEgFJx6LmJhAXJ_QT3sMHzIp1R5iK1hCsw4FVxGFJVV1_OeqDeDOcL2SKnRw7xWCVD7AaMFO8RVRPPrj9j76YHFHWCO_WI4ruuPoKqzywDlFsaXHfc_MkrBMT5C6MYD1z5YLvIr-1CSnCzkNWi-XImBYSB_wJWElnx5P-Y?purpose=inline)

**Adaptive Routing**

多条可用路径如何根据网络状态进行流量分布。

[InfiniBand 800Gb網路駕到！輝達在臺公開4U、72埠交換器 | iThome](https://images.openai.com/static-rsc-4/T7gurWLjwrhNFja52pdPeAB3Fjx0hbFGe7vFn1KDvOjY9lsT9-hUX0hpkPLPNoAeecnLKFeR92dz8PhUrNDyFSSXjZiA0Gj44pzom-LSWcfoQip2_7LMzPMk5OWRjE4-ii-3Ew3bHaNFCJXISmQ-jLO9tVpSP-bUsaj12Gk7mVk?purpose=inline)

**SHARP 网络内计算**

将支持的归约操作卸载至网络中的聚合节点。

SL 与 VL 的关系必须说清楚：SL 并不直接等于一个物理队列，而是通过配置映射至具体端口的 VL。各 VL 的信用和缓冲组织可以帮助实现流量隔离，但不代表整个网络完全不存在拥塞。

[image](https://www.google.com/s2/favicons?domain=https://networking-docs.nvidia.com\&sz=32)

DOCA

[image](https://www.google.com/s2/favicons?domain=https://network.nvidia.com\&sz=32)

network.nvidia.com



SHARP 非常值得单独用一张图解释。以 8 个 GPU 的 Reduce 为例，对比端侧归约与交换机内归约。

逻辑归约示意，省略结果分发阶段。端侧归约具体经过哪些路径取决于集合通信算法，SHARP 也并非对任意算子都适用。

需要强调，SHARP 对支持的集合归约操作具有价值，但不能直接解决 MoE All-to-All 中的一般 Token 路由和数据搬运问题。

**参考资料：**

- [NVIDIA InfiniBand QoS](https://networking-docs.nvidia.com/doca/archive/2-9-4/infiniband-qos?utm_source=chatgpt.com)
- [Deploying QoS with InfiniBand](https://network.nvidia.com/files/related-docs/whitepapers/deploying_qos_wp_10_19_2005.pdf?utm_source=chatgpt.com)
- [NVIDIA SHARP Documentation 3.1.3](https://networking-docs.nvidia.com/sharpum/3130/nvidia-sharp-installation?utm_source=chatgpt.com)
- [NVIDIA SHARP Documentation 3.5](https://networking-docs.nvidia.com/sharpum/350?utm_source=chatgpt.com)

## **3. Ethernet 与 RoCE 网络**

### **3.1 Ethernet 转发架构与 RoCEv2**

不建议花大量篇幅介绍传统 Ethernet、ARP、VLAN 和 TCP/IP 的完整协议知识，只需要解释与 AI 网络有关的核心部分：

- 二层 MAC 转发与三层 IP 路由。
- Ethernet Switch 的端口、交换、缓存和队列。
- 基于 ECMP 的多路径转发。
- RoCEv2 如何复用 Ethernet 和 IP 网络。
- RDMA NIC 如何承担相应的传输协议处理。

应采用与前面 InfiniBand 相同的一笔数据，形成镜像对比。

采用相同的端到端数据传输案例，对比两种网络的数据通路。PCIe 仅代表典型独立网卡的主机接口。

这里不要重复介绍 WQE、CQE、Doorbell、DMA Engine、MR、P2P 等内部执行细节，因为这些是 6.9 的重点。

建议引用 Meta 实际大规模训练网络作为 RoCEv2 的工程案例，而不是仅使用概念性拓扑图。

[RoCE networks for distributed AI training at scale - Engineering at Meta](https://images.openai.com/static-rsc-4/IusOn370R9AJImoy7xalLcwwCLMT6GKlUt21-YIGWWLQW-BCu9bgkrF_6zwcyfgyHEcntwAcbkotapqglj52Ds4-JnbSgjETv0jOuKQCOeKIu7AZmEUTeIHU8LPCm-8mCOcoTt8ygtVv3lHyex0WISUR0twCmTWgoTCY0_ak3RY?purpose=inline)

[engineering.fb.com](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/?utm_source=chatgpt.com)

Meta 在 2023 年末建设了两个约 24K H100 GPU 的集群，分别采用 InfiniBand 和 RoCE，这是非常适合本节使用的工程背景案例。但不能将其直接视为控制全部变量后的 IB 与 RoCE 性能对比实验。

[image](https://www.google.com/s2/favicons?domain=https://engineering.fb.com\&sz=32)

Engineering at Meta



**重点参考资料：**

- [RDMA over Ethernet for Distributed AI Training at Meta Scale，SIGCOMM 2024](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf?utm_source=chatgpt.com)
  - 优先引用论文 Figure 6：Backend Network Topology。
  - 阅读论文中的流量特征、路径选择及实际部署经验。
- [Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/?utm_source=chatgpt.com)
- [NVIDIA: Network I/O in the Modern Data Center](https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/?utm_source=chatgpt.com)

### **3.2 无损网络与端网协同**

这是从传统 RoCEv2 向 AI Ethernet 演进的桥梁。

重点解释三个层次：

- **PFC**：逐跳流控，主要用于保护相应优先级的接收缓冲。
- **ECN/CNP**：将拥塞状态反馈给发送端。
- **DCQCN 等拥塞控制算法**：发送端根据反馈调整速率。

需要明确：

- 无损网络不代表没有拥塞。
- PFC 不等于端到端拥塞控制。
- RoCEv2 不等于必须开启 PFC；具体取决于网络设计及端侧能力。
- 高带宽不代表高有效带宽。

本节讲清楚机制及彼此关系即可，不展开阈值配置、PFC Headroom、速率收敛过程和缓冲区模型，这些留给 6.10。

**推荐引用原始论文图：**

- [Congestion Control for Large-Scale RDMA Deployments，SIGCOMM 2015](https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/?utm_source=chatgpt.com)
- [DCQCN 原始论文 PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/lossless.pdf?utm_source=chatgpt.com)
- [NVIDIA Cumulus: RDMA over Converged Ethernet](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/?utm_source=chatgpt.com)

## **4. 新一代 AI Ethernet 架构**

**这一节应该是 6.8 最有价值的部分，也是目前原始大纲最需要加强的地方。**

传统 RoCEv2 可以运行大模型训练，但在大规模、高并发、突发性流量下，网络仍可能面临：

- ECMP 哈希冲突。
- Elephant Flow 路径利用不均。
- MoE 动态流量与网络热点。
- 多路径传输中的乱序。
- 转发拥塞与接收端拥塞。
- 同步集合通信中的长尾延迟。

AI Ethernet 的演进本质上是通过改进传输协议、端侧和交换侧的协作方式，解决这些问题。

### **4.1 Spectrum-X 与 Broadcom AI Ethernet**

建议选择三种具有代表性的真实硬件架构。

[Spectrum-X: NVIDIA's Answer to AI Ethernet Challenges - NADDOD Blog](https://images.openai.com/static-rsc-4/qmqCpFgAz6T-e3JBvr7TuHtZ24FdXbGjMNMoxIRt8S0gknNo6nubru91ikhcdLMS43lFlD7e7LmU-K51aIMWEWbEuwbZGOc5CHOzf6Yapc6a6EFhxX72b0wG5PKSF1KsDnSgkMRvet2cR89SkT88bS-hGP-pUEu0WWFZaUFWOKE?purpose=inline)

**NVIDIA Spectrum-X**

- Spectrum Switch 与 SuperNIC 协同。
- 细粒度 Adaptive Routing。
- 接收端报文乱序处理。
- 拥塞遥测与性能隔离。

重点理解端网协同。

[Broadcom’s CPO Strategy and Its Implications for the Future of Optical Interconnects](https://images.openai.com/static-rsc-4/VeMZQ4Mp9XX-MyfWWtCutw1VAa6iLYQZ_frCf-_xEhlTxT5mz5MlONubD9P0EmVU1GGYmhr3OKi2XN4_0WNNq9-QJ6Zxq33zbQzDdua8S8EJNYMc6wZU8Y1OHmiKnzx33pTVqLO81EufzkzF58IDXHMs5fMHSTIglzOr00LGRDk?purpose=inline)

**Broadcom Tomahawk**

- 高 Radix Ethernet Switch 芯片。
- 大容量交换结构。
- AI 流量感知与负载均衡。
- 支持不同网络拓扑。

重点理解高带宽分组交换。

[Broadcom Takes On InfiniBand With Jericho3-AI Switch Chips](https://images.openai.com/static-rsc-4/IujxJOGfEuFYbpUOOzZXdn8bT_0XqS7aLHkyzjPMVi5-D7jHELKivEIISCqWgSfCCsiqlgIBaTusN91V830VI5nhSNTKTGxFY8mbElwOuJqd3v-O7xDOcsB1OVVK8umU0fqnr461e4jNCicj_82tIVp4GRnXOkb3unLFPdXc8f8?purpose=inline)

**Broadcom Jericho3-AI / Ramon**

- Scheduled Fabric。
- 报文切分为内部 Cell。
- Cell 级分发与目的端重组。
- 调度及信用机制。

重点理解全调度交换体系。

这里尤其要说明 Tomahawk 与 Jericho 并不是简单的不同速率产品，而是代表不同的交换体系及流量组织思路。

Spectrum-X 使用交换侧细粒度自适应路由，并在端侧进行相应的乱序处理；Jericho Scheduled Fabric 则可在交换体系内部进行 Cell 分发和重组。两者处理多路径和顺序性的所在位置有所不同。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog

[image](https://www.google.com/s2/favicons?domain=https://docs.broadcom.com\&sz=32)

docs.broadcom.com



Broadcom Tomahawk 6 已达到 102.4 Tb/s 的芯片交换容量，可以作为高 Radix Ethernet 芯片的产品案例，但详细的芯片内部 Pipeline 和 Buffer 架构留给 6.10。

[image](https://www.google.com/s2/favicons?domain=https://www.broadcom.com\&sz=32)

broadcom.com



**建议引用原图：**

- [NVIDIA Spectrum-X Technical Blog](https://developer.nvidia.com/blog/optimize-large-scale-ai-workloads-with-nvidia-spectrum-x/?utm_source=chatgpt.com)：端网协同、Adaptive Routing 和性能隔离图。
- [Broadcom Tomahawk 6](https://www.broadcom.com/company/news/product-releases/63146?utm_source=chatgpt.com)
- [Broadcom Jericho3-AI BCM88890](https://www.broadcom.com/products/ethernet-connectivity/switching/stratadnx/bcm88890?utm_source=chatgpt.com)
- [Broadcom: Unleashing the Power of AI/ML White Paper](https://docs.broadcom.com/doc/Unleashing-the-Power-of-AI-ML?utm_source=chatgpt.com)：传统路径负载均衡与 Scheduled Fabric 对比图。

Broadcom 白皮书中的性能比较属于厂商资料，可以引用架构图和机制说明，但不应直接将厂商的比较结论当作中立的性能评测。

### **4.2 Ultra Ethernet、UET 与 GSE**

UEC 与 GSE 建议放在同一个三级标题下，但需要分别说明各自体系，避免将不同层次的技术混淆。

#### **Ultra Ethernet Consortium（UEC）**

截至 2026 年 12 月，UEC 的最新公开规范为 **Ultra Ethernet Specification 1.1**，发布于 2026 年 10 月 12 日，其中还增加了面向 Scale-Up 的协议优化。6.8 应主要讨论其 Scale-Out 能力，与 6.6 中的 Scale-Up 内容保持边界。

[image](https://www.google.com/s2/favicons?domain=https://ultraethernet.org\&sz=32)

Ultra Ethernet Consortium



重点介绍 UET 的五个技术方向：

1. 灵活的消息及报文交付语义。
2. 基于多路径的 Packet Spraying。
3. 对乱序报文的处理能力。
4. 选择性确认与高效重传机制。
5. 面向 AI/HPC 的拥塞控制。

建议优先使用 UEC 规范中的原始协议层次图、Transport Context 图、Libfabric Provider 架构图和多路径传输图。

[Ultra Ethernet for Scalable AI Network Deployment - Cisco Blogs](https://images.openai.com/static-rsc-4/pVbDHKxilJ890vQnDudHPb_HsfOMEVAvTBPXEOLG76oXkVkuRdErn9WuPV4dNHzbDWQHQ8Lm5oA40Bf1PyCqpNNJLrv5IWHdvJRpGRyY5fOsn6RSJx3HQc8H3KjLCLQfV0xjL8MmXMm224KeF6oYGjfIOqMM_Rpm6lb_2WldjWs?purpose=inline)

[blogs.cisco.com](https://blogs.cisco.com/datacenter/ultra-ethernet-for-scalable-ai-network-deployment?utm_source=chatgpt.com)

**参考资料：**

- [Ultra Ethernet Specification History](https://ultraethernet.org/specification-history/?utm_source=chatgpt.com)
- [Ultra Ethernet Specification 1.1 Release](https://ultraethernet.org/ultra-ethernet-consortium-releases-specification-1-1-advancing-ai-and-hpc-networking/?utm_source=chatgpt.com)
- [Ultra Ethernet Specification Update](https://ultraethernet.org/ultra-ethernet-specification-update/?utm_source=chatgpt.com)
- [Flexible Ordering and Multipath Packet Spraying](https://ultraethernet.org/uec-progresses-towards-v1-0-set-of-specifications/?utm_source=chatgpt.com)

#### **中国移动 GSE**

GSE（Global Scheduling Ether，全调度以太网）建议重点介绍：

- GSP、GSF、GSOS 等设备的角色。
- 定长内部数据单元与全调度机制。
- 网络反压与多路径负载均衡。
- 纯网侧优化与端网协同方案的区别。
- 与现有 Ethernet 物理生态的关系。

[【秒懂承载】热点技术名词 -“全调度以太网GSE”\_RoCEv_网络_负载](https://images.openai.com/static-rsc-4/iGKecJ6MYp9Ob0faYCRS7Cp2g4o6KNq5gopspE1FQ3KgQb2rb-UPeUDyU5VgVx-hKRQ58ExHD2APTJ18Mfg1ngGk5l4SFFZHV3wvKBH8158MfxpuJop8kbcjJ3YO9ThBnbzu7pSDFMfgvuyvh7Ycfvl5XuBrw-7m062ARJVOkIg?purpose=inline)

[sohu.com](https://www.sohu.com/a/849130939_121124371?utm_source=chatgpt.com)

GSE 1.0 与 2.0 已包含算网协同、纯网侧优化和端网协同等标准方向。建议获取正式技术白皮书或规范中的原图后再展开细节。

[image](https://www.google.com/s2/favicons?domain=https://www.ruijie.com.cn\&sz=32)

ruijie.com.cn



**参考资料：**

\- [GSE 商用智算中心网络标准发布](https://www.ruijie.com.cn/gy/xw-gs/94069/?utm_source=chatgpt.com)

另外，可以补充一个较短的前沿阅读：

\- [MetaRoCE: A New RDMA Transport Built for AI-Scale Ethernet](https://engineering.fb.com/2026/08/24/networking-traffic/metaroce-rdma-transport-ai-ethernet/?utm_source=chatgpt.com)

它可以作为 2026 年端侧 RDMA 传输继续演进的案例，说明 AI Ethernet 并非只有 UET 一条技术路线，但没有必要再为它单独增加三级标题。

## **5. 大模型网络性能与工程选型**

### **5.1 训练与推理负载的网络性能**

这里不建议简单比较 IB 和 Ethernet 的标称带宽、延迟，而应该使用不同模型负载解释各种机制的价值。

| 大模型负载     | 主要通信特征         | 网络关注点       |
| --------- | -------------- | ----------- |
| Dense 预训练 | 规则集合通信         | 持续带宽、归约卸载   |
| MoE 训练与推理 | 动态 All-to-All  | 多路径、热点、尾延迟  |
| PD 分离推理   | 大块 KV Cache 传输 | 有效带宽、传输完成时间 |
| DiT、视频生成  | 同步通信、大张量       | 带宽、通信长尾     |
| 多模态混合负载   | 不同大小和频率的消息     | 流量隔离与 QoS   |

性能统一使用本书的几个核心指标：

\\[ B\_{\mathrm{eff}}=\frac{D\_{\mathrm{payload}}}{T\_{\mathrm{completion}}} \\]

\\[ \eta\_{\mathrm{network}}=\frac{B\_{\mathrm{eff}}}{B\_{\mathrm{line}}} \\]

其中，分母必须保持单向或双向统计口径一致。

再进一步解释单笔消息的完成时间包含哪些部分：

\\[ T\_{\mathrm{completion}}\approx T\_{\mathrm{endpoint}}+ T\_{\mathrm{fabric}}+ T\_{\mathrm{serialization}}+ T\_{\mathrm{queue}}+ T\_{\mathrm{recovery}} \\]

该公式作为延迟分解模型使用，而不是将所有流水线步骤机械地串行相加。

### **5.2 扩展能力、部署与成本**

建议最后使用一张简洁的技术对比表总结全文。

| 体系                        | 技术重点             | 主要性能机制                |
| ------------------------- | ---------------- | --------------------- |
| InfiniBand                | 原生完整互联体系         | Credit、VL、AR、SHARP    |
| RoCEv2                    | Ethernet 上的 RDMA | ECN/CNP、可选 PFC、ECMP 等 |
| Spectrum-X                | 端网协同产品体系         | AR、乱序处理、遥测            |
| Broadcom Scheduled Fabric | 交换网络组织           | Cell 分发、全调度           |
| UEC/UET                   | 开放传输规范           | 多路径、乱序、可靠性、拥塞控制       |
| GSE                       | 全调度以太网架构         | 全调度、反压、端网协同           |

工程成本主要从以下因素分析：

- NIC 和交换机端口成本。
- 光模块、线缆与网络建设成本。
- 网络部署及运维复杂度。
- 软件生态与多厂商互操作性。
- 网络对 GPU 利用率的影响。

不能简单得出 Ethernet 一定便宜、InfiniBand 一定快的结论。真正需要比较的是给定工作负载与 SLA 下的系统成本和有效性能。

# **五、仿真实验设计（仅保留两个）**

建议这两个实验分别解决**端到端传输效率**和**大规模多路径传输效率**。与 6.7 的拓扑实验、6.10 的拥塞控制实验区分开。

## **实验一：不同网络协议的数据传输效率**

**放置位置：第 3 节末尾。**

核心问题：在同样的物理链路带宽下，报文封装、端侧处理时延和链路效率如何影响实际数据传输？

### **实验设置**

使用 LLMSys-500B-A40 MoE 的 KV Cache 传输作为贯穿案例，建立可配置的端到端消息传输模型。

- 链路速率：400 Gb/s、800 Gb/s。
- 消息大小：256 B～64 MiB。
- 可配置 MTU、协议头部开销及链路效率。
- 可配置 NIC 处理延迟、网络固定延迟。
- 固定网络拓扑、不引入复杂的拥塞控制模型。
- 对比 Native IB、RoCEv2，以及依据规范配置的 UET 封装情形。

协议负载大小与实际消息大小需要明确区分，不能直接假设每个协议的数据包都完全相同。

### **必须输出的可视化**

预期图形示意 · 非真实实验结果

图 1：实际协议报文结构与 Payload 占比变化。示意方块不是实际字节比例。

━━ 协议配置 A━━ 协议配置 B━━ 协议配置 C

图 2、3：小消息区间的固定延迟瓶颈，以及大消息区间的带宽瓶颈。曲线仅用于展示计划中的图形形式，不预设协议优劣。

实验最后应该回答：

- 在小消息场景下，端侧固定处理延迟影响有多大？
- 在大块 KV Cache 传输中，协议和链路开销如何影响有效带宽？
- 800 Gb/s 相对 400 Gb/s 的应用收益为什么可能低于两倍？

不允许使用人为编造的三种协议固定时延，进而得出某种网络一定更快的结论。缺少硬件测量值时，应进行参数敏感性分析。

## **实验二：MoE 动态流量与多路径传输**

**放置位置：第 4 节末尾。**

这是我认为本节最值得做的一个实验。

核心问题：面对相同的 MoE Token 路由流量，为什么不同的路径组织方式会产生不同的网络利用率和通信完成时间？

### **实验设置**

- 参考 LLMSys-500B-A40 MoE。
- 使用固定的 32 节点或 64 节点 Leaf-Spine 网络。
- 固定链路速率、网络规模、端口配置和总传输数据量。
- 引入 Expert 热点与 Token 路由不均衡程度参数。
- 生成对应的 Token Dispatch / Combine 流量矩阵。

对比四种抽象传输机制：

1. Per-flow ECMP。
2. 多队列流或多路径分配。
3. 感知链路负载的 Adaptive Routing。
4. Packet-level / Cell-level Spraying。

注意，这四种机制是为了研究原理建立的网络模型，不能将其直接分别标记为 InfiniBand、Spectrum-X、UET 或 GSE 的真实产品性能。

### **必须输出的可视化**

实验交互原型 · 合成流量模型

**MoE Expert 路由与流量矩阵**

Expert 热点程度

**0.90**

分散

集中

正式实验中应使用实际的模型配置、专家放置和 Top-K 路由生成流量矩阵。上图仅展示交互及可视化形式。

除了模型结构与流量矩阵，还应该展示流量真正进入物理网络后的变化。

网络映射示意

同样的物理网络，不同的流量分布。正式绘图应使用仿真得到的实际链路利用率，而非手工指定颜色。

预期曲线形式 · 非实验结果

━━ ECMP━━ 多路径分配━━ Adaptive Routing━━ Spraying

正式实验需验证曲线趋势，并考虑接收端拥塞、乱序重组的开销与多路径无法解决的目标端口瓶颈。

实验最终需要输出：

- 模型专家放置与 Token 路由结构图。
- 节点间流量矩阵热力图。
- 物理网络链路利用率热力图。
- 路由不均衡程度与通信完成时间曲线。
- 代表性负载下的 Flow Completion Time CDF 或 P99 曲线。

特别注意：多路径只能缓解网络路径上的负载不均，**不能消除某个 Expert 接收端自身的带宽瓶颈**。这个结论应该通过实验中的曲线变化体现出来。

# **六、建议优先补充的第三方原图**

这一节建议采用 **8～10 张核心原图或组合图，加上两个实验的可视化结果**。不要每介绍一个概念就自行绘制一张图。

| 优先级 | 图的内容                          | 原始资料                                                                                                                                                           |
| --- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0  | IB、RoCEv1/v2 协议栈及数据路径         | [IBTA RoCE Deployment Guide](https://www.roceinitiative.org/wp-content/uploads/2017/01/Demartek_IBTA_RoCE_Deployment_Guide_2017-01.pdf?utm_source=chatgpt.com) |
| P0  | InfiniBand 系统架构               | [Introduction to InfiniBand](https://network.nvidia.com/pdf/whitepapers/IB_Intro_WP_190.pdf?utm_source=chatgpt.com)                                            |
| P0  | Quantum-X800、ConnectX-8 产品与组网 | [Quantum-X800](https://networking-docs.nvidia.com/nvidia-quantum-x800-xdr-clusters?utm_source=chatgpt.com)                                                     |
| P0  | SHARP 网络内归约架构                 | [SHARP Documentation](https://networking-docs.nvidia.com/sharpum/350?utm_source=chatgpt.com)                                                                   |
| P0  | Meta 真实 RoCE 后端网络             | [SIGCOMM 2024 Figure 6](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf?utm_source=chatgpt.com)                                   |
| P0  | Spectrum-X 端网协同架构             | [NVIDIA Spectrum-X](https://developer.nvidia.com/blog/optimize-large-scale-ai-workloads-with-nvidia-spectrum-x/?utm_source=chatgpt.com)                        |
| P0  | Jericho Scheduled Fabric      | [Broadcom White Paper](https://docs.broadcom.com/doc/Unleashing-the-Power-of-AI-ML?utm_source=chatgpt.com)                                                     |
| P0  | UET 协议架构及多路径机制                | [UEC Specification](https://ultraethernet.org/specification-history/?utm_source=chatgpt.com)                                                                   |
| P1  | GSE 设备及全调度架构                  | 中国移动 GSE 正式白皮书、技术规范                                                                                                                                            |
| P1  | ECN、CNP 与 DCQCN               | [DCQCN Paper](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/lossless.pdf?utm_source=chatgpt.com)                                         |

上述链接主要是已查到的官方资料及原论文入口。其中 GSE 的正式白皮书原图，以及部分芯片内部 Block Diagram，还需要 Codex 在正式撰写前进一步核实；前面展示的图片属于选图参考，不应未经来源核对就作为正式插图使用。

# **七、与第六章其他章节的技术边界**

这一点需要在 `reference.md` 中明确，避免 Codex 写作时不断重复。

| 章节                               | 重点回答的问题                       |
| -------------------------------- | ----------------------------- |
| 6.7 Scale-Out 网络拓扑               | 网络怎样连接，容量与规模如何计算？             |
| **6.8 InfiniBand 与 AI Ethernet** | **采用什么协议、硬件体系及端网协同机制实现数据传输？** |
| 6.9 RDMA 与网络执行通路                 | GPU、NIC 和远端显存之间的数据实际怎样搬运？     |
| 6.10 网络交换与拥塞控制                   | 交换芯片内部怎样转发、排队、调度和控制拥塞？        |

因此，6.8 中可以介绍信用流控、PFC、ECN、Adaptive Routing 等机制，但不需要展开详细算法和硬件实现；可以介绍 NIC 和 HCA 产品，但不需要深入 Doorbell、WQE、CQE 和 DMA 执行流水线。

# **八、给 Codex 的统一写作要求**

以下要求建议直接加入 `reference.md` 末尾：

1. 全文以 **LLMSys-50B Dense、LLMSys-500B-A40 MoE** 为统一参考模型，不引入新的虚构模型配置。
2. 以宏观网络体系、协议架构、硬件设备、数据传输为技术主线，而不是按照厂商逐一罗列产品。
3. 保留上述五个二级标题，尽量不继续拆分三级、四级目录。
4. 优先引用官方技术规范、Hot Chips、芯片厂商白皮书及原始论文的真实架构图。
5. 同一笔数据在 InfiniBand 和 RoCEv2 中的传输路径必须形成直观对比。
6. UEC 使用 1.1 规范，区分 Scale-Up 和 Scale-Out 的内容，协议特性需标明版本。
7. 每张图必须对应正文中的具体技术问题，避免仅仅作为产品装饰图。
8. 只保留两个仿真实验，分别融入第 3 节和第 4 节，提供可复现代码、模型参数、曲线、热力图及结构变化图。
9. 实验结果必须区分原理模型、公开硬件参数、第三方实测数据及实际产品性能。
10. 尽量减少表格，避免重复 6.7 的拓扑推导及提前展开 6.9、6.10 的详细内容。

**最终建议：** 这一节最重要的不是让读者记住 InfiniBand、RoCE、UEC、GSE 的各种名词，而是让读者理解 AI 网络面对同一种大模型通信负载时，数据在不同的协议架构和硬件体系中，为什么会以不同的方式传输，以及这些差异最终如何影响整个计算集群的有效性能。