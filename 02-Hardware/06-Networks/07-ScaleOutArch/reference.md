<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.7 Scale-Out 网络架构

**规划与性能分析**　从计算节点、超节点、机柜、Scalable Unit（SU）到整个 AI 数据中心，沿 GPU/NPU、NIC、Leaf、Spine、Super-Spine/Core 建立完整的 Scale-Out 硬件架构与数据通路。基于交换芯片端口数量、链路速率和交换层级，推导千卡、万卡乃至十万卡集群的网络规模、跳数、直径、二分带宽、超额订阅和无阻塞条件。重点分析 Rail-Optimized、Rail-Only、Multi-Rail 与 Multi-Plane 的硬件组织、通信路径及故障隔离，并对比 Clos、Dragonfly、Torus 和光交换可重构网络的设计取舍。面向大模型训练与推理的不同运行场景，分析网络带宽、延迟、流量分布、可靠性及资源池互联需求，以 Dense、MoE 和分离推理为量化案例，核算有效通信带宽、通信完成时间与系统扩展效率。

**大纲范围**　Scale-Out 硬件架构与数据通路；Compute Fabric 与多网络平面；Switch Radix、Leaf-Spine、Super-Spine/Core、Clos、Fat-Tree；Hop Count、Diameter、Bisection Bandwidth、Oversubscription、Non-blocking Network；Rail-Optimized、Rail-Only、Multi-Rail、Multi-Plane 与故障隔离；Dragonfly、Mesh、Torus、OCS；千卡、万卡及十万卡集群扩展；训练与推理网络需求、网络拓扑与流量组织、有效带宽与扩展效率。

**章节定位**

本节承接 6.4～6.6 的 Scale-Up 网络架构、NVLink 与 NVSwitch、开放 Scale-Up 互联方案，进一步讲解大型 AI 计算集群如何通过 Scale-Out 网络实现跨节点、跨超节点和跨机柜互联。

本节不是传统计算机网络拓扑综述，而是面向大模型训练与推理的硬件网络架构章节。参考 ZOMI 酱 AISystem 中基于 NVIDIA 一手技术资料的讲解方式，以 NVIDIA DGX SuperPOD 为主要案例，并结合 Google TPU、Meta 大规模 GPU 集群及相关原始论文。

全文围绕五个问题展开：

- 计算节点和超节点如何接入 Scale-Out 网络？
- 如何通过交换芯片构建千卡、万卡及十万卡集群？
- 为什么现代 AI 集群需要 Rail-Optimized 网络架构？
- 不同网络拓扑的硬件设计取舍是什么？
- 训练和推理集群分别需要怎样的网络架构？

**统一技术主线**

计算芯片与 HBM → Scale-Up 互联域 → 计算节点与超节点 → NIC/SuperNIC → Leaf → Spine → Core/Super-Spine → Scalable Unit → 大规模 AI 数据中心 → 训练与推理工作负载。

开篇需要绘制一张完整的技术主线架构图，从宏观上展示 Scale-Up 与 Scale-Out 的关系，后续各小节沿着该图的不同硬件模块逐步深入。

优先使用 GB200 NVL72 → 576 GPU SU → 9,216 GPU SuperPOD 作为贯穿全文的真实工程案例，辅以 H100、Rubin、Google TPU 和 Meta 集群说明不同设计方案。

**章节结构**

| 小节 | 核心内容 | 建议篇幅 |
|---|---|---|
| Scale-Out 硬件架构 | 宏观架构、物理连接、数据通路、网络平面 | 20% |
| 交换网络与集群扩展 | Clos、Fat-Tree、端口预算、千卡万卡扩展 | 25% |
| Rail-Optimized 网络 | Rail-Optimized、Rail-Only、Multi-Rail、故障隔离 | 25% |
| 多样化网络拓扑 | Dragonfly、Mesh、Torus、OCS | 10% |
| 训练与推理网络架构 | 场景需求、拓扑匹配、实际带宽与扩展效率 | 20% |

全文仅保留上述五个主要小节，原则上不再拆分独立的三级标题。每一小节内部采用自然段、加粗关键词、原始架构图和定量案例组织知识。

---

## Scale-Out 硬件架构

从 Scale-Up 互联域扩展至 Scale-Out 网络，建立读者对完整 AI 数据中心的宏观硬件架构认知。

**核心内容**

- 从 GPU/NPU、计算板卡、服务器、超节点、机柜、SU 到整个 AI 数据中心的物理架构与组织层级。
- Scale-Up 与 Scale-Out 的功能边界、互联范围及连接关系，说明超节点并不简单等价于传统服务器或机柜。
- GPU/NPU、NIC、SuperNIC、DPU、Leaf、Spine、Core 等硬件模块的功能和物理连接。
- 计算芯片如何通过 PCIe 或其他硬件接入链路连接网络接口，网络接口如何连接外部交换网络。
- 沿 GPU HBM → NIC → Leaf → Spine/Core → 远端 NIC → 远端 GPU HBM，讲解典型跨节点数据完整硬件通路。
- 同机柜、跨机柜、跨 SU 等不同通信路径的交换层级、链路带宽与延迟差异。
- Compute Fabric、Storage Fabric、In-Band Management、Out-of-Band Management 以及 Scale-Up Fabric 的功能和物理组织关系。

**写作建议**

以 HGX H100、GB200 NVL72、DGX SuperPOD 为主要案例，展示计算单元从服务器级 Scale-Up 域向机柜级 Scale-Up 域的演进，以及不同计算单元如何接入统一的 Scale-Out 网络。

需要同时展示三个层级的硬件图：

- 服务器或超节点内部 GPU 与 NIC 的连接关系。
- 计算节点、NIC 与 Leaf 交换机之间的物理接入关系。
- 多个机柜和 SU 通过 Spine、Core 构成完整 AI 数据中心的宏观架构。

对于跨节点数据传输，沿用前面章节的硬件数据通路讲解方式，选择一笔数据传输，在真实硬件架构图中标注数据经过的具体模块、端口和链路。

重点是连接关系、硬件数据通路及系统边界，不重复 GPU 微架构、NVSwitch 内部架构，也不提前展开 NIC 内部协议处理和 RDMA 实现。

**核心资料与原始架构图**

- **课程参考** [ZOMI 酱 AISystem](https://github.com/ZOMI-CHEN/AISystem) — 参考基于真实硬件产品和 NVIDIA 一手架构资料的系统讲解方式。写作前定位相关网络及集群章节。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf) — 保留为历史架构案例，分析计算、管理、存储及 InfiniBand 网络平面。
- **工程参考架构** [NVIDIA DGX H100 SuperPOD Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/dgx-superpod-architecture.html) — 引用 Figure 2、Figure 3，展示实际计算机柜和管理机柜布局。
- **原始硬件及网络图** [NVIDIA DGX H100 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html) — Figure 4 展示网络端口，Figure 5 展示实际 Compute Fabric，后续图片展示存储、管理网络及交换机产品。
- **工程参考架构** [NVIDIA DGX GB200 SuperPOD Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-architecture.html) — 展示 GB200 NVL72 机柜与单 SU 的宏观组织。
- **原始架构图** [NVIDIA DGX GB200 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html) — Figure 8 展示 NVLink 域，Figure 9 展示 Compute Fabric；用于串联 Scale-Up 与 Scale-Out。
- **工程参考架构** [NVIDIA HGX AI Factory Network Logical Architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/network-logical-architecture) — 分析 GPU East-West 网络与 CPU North-South 网络。
- **真实物理拓扑** [NVIDIA HGX AI Factory Networking Physical Topologies](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/networking-physical-topologies) — 展示基于 Spectrum-X、SuperNIC 的实际数据中心物理网络。

---

## 交换网络与集群扩展

从交换芯片端口数量及交换容量出发，讲解 Scale-Out 网络的构建原理，以及如何将计算集群从百卡扩展到千卡、万卡和十万卡。

**核心内容**

- Clos、多级交换网络、Folded Clos、Leaf-Spine 与 Fat-Tree 的结构关系。
- 单层交换、两层 Leaf-Spine、三层 Clos/Fat-Tree 的结构变化与数据通路。
- Switch Radix、Downlink、Uplink、交换容量及端口速率之间的关系。
- 网络跳数、网络直径、最短路径、最坏路径与路径多样性。
- 网络可达性、物理 Full-Mesh、全二分带宽和无阻塞条件之间的区别。
- Bisection Bandwidth、Oversubscription 对全网吞吐量及跨节点通信能力的影响。
- 在固定交换芯片端口数量和链路速率条件下，推导不同网络层级的最大端点规模。
- 千卡、万卡和十万卡集群扩展时，交换机、端口、物理链路和光模块数量的变化。
- 规模进一步扩大后，交换芯片 Radix、长距离光链路、网络层级及物理布线带来的限制。

**写作建议**

Clos、Leaf-Spine 和 Fat-Tree 具有明确的结构关联，不应该简单作为三个互相独立的网络拓扑分别讲解。

建议先从一颗 64 端口、400 Gbps 的交换芯片切入，通过端口划分解释网络接入容量与上行网络容量的关系。

例如：

- 32 个 Downlink 和 32 个 Uplink：1:1 端口带宽比。
- 48 个 Downlink 和 16 个 Uplink：3:1 超额订阅。
- 56 个 Downlink 和 8 个 Uplink：7:1 超额订阅。

从交换机端口预算推导超额订阅：

R_os = 下行聚合带宽 / 上行聚合带宽。

进一步通过两层 Clos 与经典三层 k-ary Fat-Tree 推导网络支持的端点规模、交换机数量和链路数量。

所有公式必须说明拓扑假设、端口连接方式及带宽统计方向。不能直接将 NIC 端点数量等价为 GPU 数量，也不能直接将理想 Fat-Tree 的规模公式套用到实际商业集群。

完成基本原理推导后，使用 NVIDIA GB200 SuperPOD 的实际网络架构进行验证：

- 72 GPU：单个 NVL72 Scale-Up 域。
- 576 GPU：单 SU 的 Compute Fabric。
- 2,304 GPU：4 SU 的 Scale-Out 网络。
- 9,216 GPU：16 SU 的 Scale-Out 网络。

重点展示网络层级、SLG、Core Group、交换机和物理链路随规模变化的实际组织。

进一步结合 Meta 万卡及更大规模的计算集群案例、公开网络研究材料，对十万卡规模进行分析模型推演。区分真实部署参数和理论扩展结果，不虚构未公开的商业集群硬件结构。

**核心资料与原始架构图**

- **经典论文** [A Scalable, Commodity Data Center Network Architecture, SIGCOMM 2008](https://cseweb.ucsd.edu/~vahdat/papers/sigcomm08.pdf) — 原始 Fat-Tree 拓扑、路径多样性、交换机端口组织及全二分带宽设计。
- **课程** [Stanford CS144: Introduction to Computer Networking](https://web.stanford.edu/class/cs144/) — 交换、路由及网络性能分析的辅助基础资料。
- **历史工程资料** [NVIDIA DGX SuperPOD A100 Reference Architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf) — 早期 SuperPOD 的多层网络和规模扩展。
- **真实拓扑图** [NVIDIA DGX H100 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html) — Figure 5、Table 4，分析 SU、Leaf、Spine 和网络链路数量。
- **真实拓扑图** [NVIDIA DGX GB200 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html) — Figure 9：576 GPU Compute Fabric；Figure 10：16 SU Scale-Out Fabric；Table 3：不同集群规模下的 Leaf、Spine、Core 数量。
- **工程参考架构** [NVIDIA DGX Rubin NVL8 SuperPOD with Spectrum-X Ethernet](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/dgx-superpod-architecture.html) — 补充新一代 Ethernet SuperPOD 的集群扩展、交换机和链路数量。
- **真实集群案例** [How Meta Trains Large Language Models at Scale](https://engineering.fb.com/2024/06/12/data-infrastructure/training-large-language-models-at-scale-meta/) — 对比 24K GPU InfiniBand 与 RoCE 集群的网络工程实践。

**实验一：集群规模扩展与网络硬件资源分析**

实验目标：研究不同交换网络层级、交换芯片端口数量、链路速率和超额订阅比例下，千卡、万卡到十万卡集群的拓扑结构、网络容量及物理资源变化。

实验参数：

- 网络规模：256、512、1,024、2,048、4,096、8,192、16,384 个端点，进一步进行十万级端点扩展分析。
- 交换机 Radix：32、64、128。
- 端口速率：400 Gbps、800 Gbps。
- 网络拓扑：两层与三层 Clos/Fat-Tree。
- 超额订阅：1:1、2:1、4:1。

实验需要输出：

1. 从单层到两层、三层网络的实际拓扑结构变化图。
2. 交换芯片 Downlink、Uplink 资源分配与物理端口连接图。
3. 集群规模与交换机数量、网络物理链路数量的关系曲线。
4. 集群规模与网络平均跳数、最坏路径跳数的关系曲线。
5. 超额订阅比例与理论可用带宽、实际有效带宽的关系曲线。

采用理论推导与 Python 拓扑分析相结合的方式，使用真实 NVIDIA 参考架构数据验证部分结果。成本分析优先统计交换机、网络端口、链路、光模块等物理资源数量，缺少器件价格时不虚构采购成本。

---

## Rail-Optimized 网络

从 AI 集群的计算端点组织与结构化通信规律出发，讲解 Rail-Optimized 网络的设计原理和物理架构。

本小节是区别于传统数据中心网络的重要内容，需要重点展开。

**核心内容**

- 普通 Clos 网络与 Rail-Optimized 网络在计算端点接入方式上的区别。
- GPU 与 NIC 的硬件亲和性、Rail 对齐及相同位置计算端点的组织方式。
- 同 Rail 通信、跨 Rail 通信与跨 SU 通信的物理数据路径。
- 通过 Rail 对齐减少特定流量经过上层交换网络的机会。
- Rail-Optimized 与 Rail-Only 在交换层级、链路数量、全局通信能力及资源成本上的差异。
- Multi-Rail 的多网络连接及带宽聚合方式。
- Multi-Plane 的网络平面组织与隔离方式。
- Scale-Up 域与 Scale-Out Rail 网络的协同设计。
- 单链路、单 Leaf、单 Rail 与网络平面故障对可达性、剩余带宽和通信路径的影响。

**写作建议**

使用相同的一组计算节点，分别展示普通 Clos、Rail-Optimized 和 Rail-Only 的硬件拓扑。

每一种拓扑图必须明确标注：

- GPU/NIC 对应关系。
- Rail 编号。
- Leaf、Spine 与计算节点内部 Scale-Up 网络。
- 同 Rail 与跨 Rail 数据通路。
- 网络故障前后的可用通信路径。

重点解释为什么大模型通信并非总是均匀的任意端点互联，以及为什么特定通信模式可以通过 Rail 网络减少上层交换资源。

同时强调，Rail-Only 的性能与成本优势依赖并行策略、通信分组和流量规律，不能直接泛化到所有 MoE 动态流量及分离推理场景。

Rail-Optimized、Rail-Only、Multi-Rail、Multi-Plane 不是互相排斥的四种拓扑，分别对应拓扑组织、交换层级优化、多网络连接以及网络平面组织等不同设计维度。

**核心资料与原始架构图**

- **真实 Rail 拓扑** [NVIDIA DGX H100 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html) — Figure 5 展示 127 节点的 Rail-Aligned Compute Fabric。
- **真实 Rail 与 SU 拓扑** [NVIDIA DGX GB200 SuperPOD Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html) — Figure 9、Figure 10 展示 Rail、SLG、Leaf、Spine 与 Core Group 的组织方式。
- **Ethernet Rail 参考架构** [NVIDIA HGX AI Factory Networking Physical Topologies](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/networking-physical-topologies) — Spectrum-X Rail-Optimized Fat-Tree 网络及 SuperNIC 接入方式。
- **核心论文** [Rail-only: A Low-Cost High-Performance Network for Training LLMs with Trillion Parameters](https://arxiv.org/abs/2307.12169) — 分析大模型结构化通信规律与 Rail-Only 网络设计。
- **原论文 PDF** [Rail-only, HOTI 2024](https://people.csail.mit.edu/ghobadi/papers/rail_only_hoti_2024.pdf) — 优先引用普通 Clos、Rail-Optimized 和 Rail-Only 的原始拓扑对比图、故障分析及性能曲线。
- **补充研究** [RailX: A Flexible, Scalable, and Low-Cost Network Architecture for Hyper-Scale LLM Training Systems](https://arxiv.org/abs/2507.18889) — 面向更大规模 AI 集群的可重构 Rail 网络设计与光交换连接。
- **工程分析** [Cisco Outshift: Efficient GPU Traffic Routing with Rail-Only Connections](https://outshift.cisco.com/blog/ai-ml/training-llms-efficient-gpu-traffic-routing) — 补充 Rail-Only 流量组织的工程分析。

---

## 多样化网络拓扑

从典型 HPC 与专用 AI 计算系统出发，说明 Clos 和 Rail 网络并非构建大规模计算集群的唯一方式。

**核心内容**

- Dragonfly：由高连接度的局部 Group 和跨组 Global Link 构建大型网络，分析组内、组间数据通路。
- Mesh 与 Torus：通过规则的多维近邻连接组织计算芯片，分析拓扑维度、回绕链路、直径及二分带宽。
- Optical Circuit Switch（OCS）：利用光交换实现连接关系重构，改变计算端点之间的物理拓扑。
- 通过 FPGA/ASIC 路由器或专用加速器互联控制器组织网络的方式，与传统 NIC 加交换机架构进行区分。
- 不同网络拓扑在网络直径、长距离物理链路数量、扩展能力、流量适应性及硬件成本方面的取舍。

**写作建议**

以真实原始论文中的拓扑图为核心，不要写成对传统 HPC 网络拓扑的百科式介绍。

重点分析三个案例：

- Dragonfly 原始论文：组内与全局链路的连接关系、跨组通信路径。
- Google TPU v4：计算芯片的 3D Torus、Twisted Torus，以及借助 OCS 实现拓扑重构的方式。
- Google Jupiter：从 Clos 到光交换辅助的可重构直连网络的架构演进。

Google TPU 的 ICI 属于专用加速器互联，不能简单等价于 GPU 集群基于 NIC 的 Scale-Out Fabric。这里主要从系统拓扑、物理连接和扩展能力角度进行对比。

控制本小节的篇幅，不需要分别对所有拓扑进行完整仿真或复杂公式推导。重点通过原始架构图、数据路径和关键指标解释不同设计思想。

**核心资料与原始架构图**

- **经典论文** [Technology-Driven, Highly-Scalable Dragonfly Topology, ISCA 2008](https://doi.org/10.1109/ISCA.2008.19) — 原始 Dragonfly 拓扑、Group、Global Link 及自适应路由设计。
- **原始论文 PDF** [Dragonfly Architecture Paper](https://www.cs.umd.edu/class/fall2019/cmsc714/readings/Kim-Dragonfly.pdf) — 提取 Dragonfly 原始架构图及网络规模分析。
- **经典论文** [TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings, ISCA 2023](https://arxiv.org/abs/2304.01433) — 引用 TPU v4 Pod、3D Torus、Twisted Torus、OCS 结构及相关性能曲线。
- **工程论文** [Resiliency at Scale: Managing Google's TPUv4 Machine Learning Supercomputer, NSDI 2024](https://www.usenix.org/system/files/nsdi24-zu.pdf) — TPUv4 集群拓扑重构、故障恢复与可用性设计。
- **原始论文** [Jupiter Evolving: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking, SIGCOMM 2022](https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/) — Google 大规模数据中心从 Clos 到光电混合网络的演进。
- **源码与仿真工具** [BookSim 2.0: A Cycle-Accurate Interconnection Network Simulator](https://github.com/booksim/booksim2) — 用于理解 Mesh、Torus、路由、流控及网络性能仿真；作为可选验证工具，不要求单独增加实验。
- **辅助课程** [MIT 6.5900: Accelerators II](https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf) — 保留原始参考资料，用于理解专用加速器计算与数据流约束，不作为本小节网络拓扑的主要参考依据。

---

## 训练与推理网络架构

从 AI 系统实际运行场景出发，分析训练与推理对 Scale-Out 网络的不同需求，以及物理网络拓扑、网络资源与计算资源的匹配方式。

不再以 Dense、MoE、多模态等模型类别作为章节组织主线。应以训练集群和推理集群的系统目标为主线，模型结构作为产生不同网络流量的量化案例。

**训练集群的网络需求**

- 大模型预训练：大规模同步训练、集体通信、持续高聚合带宽与扩展效率。
- 大模型后训练：训练资源池、Rollout 资源池之间的权重更新、数据交换及不同计算阶段的通信差异。
- 梯度、参数分片、激活值、Expert Token 等不同数据的通信量、通信频率和通信时间窗口。
- 不同并行策略形成的计算分组和网络流量如何映射到 Scale-Up 域、Rail、SU 和跨 SU 网络。
- Dense 规则通信与 MoE 动态 All-to-All 对二分带宽、上行网络及热点链路的不同压力。
- 千卡、万卡规模条件下，通信时间、有效带宽、网络故障及尾延迟对长时间训练效率的影响。
- Checkpoint 保存、训练数据读取等对独立 Storage Fabric 的带宽需求及其与 Compute Fabric 的关系。

训练场景重点关注持续聚合带宽、集体通信完成时间、跨节点扩展效率和大规模任务的可靠性。

**推理集群的网络需求**

- 独立推理副本、节点内分布式推理、跨节点分布式推理以及资源池分离部署的通信差异。
- Prefill/Decode 分离与 Attention/FFN 分离架构中的跨资源池数据传输。
- KV Cache、激活值、Expert Token 等数据的传输规模、频率与延迟约束。
- MoE Expert 路由不均匀、在线请求突发和不同请求长度产生的动态网络流量。
- 多租户、网络资源隔离、资源池弹性伸缩与故障影响。
- 网络有效带宽、排队时间、拥塞与尾延迟对 TTFT、TPOT、P99 和 Goodput 的影响。

推理场景重点关注服务级目标约束下的有效吞吐量、低延迟与资源利用率。需要明确，并不是所有推理集群都需要构建大规模全二分带宽网络。例如采用完全独立推理副本时，高强度计算通信可能主要位于单节点或超节点内部。

**训练与推理的网络架构对比**

| 网络设计维度 | 训练集群 | 推理集群 |
|---|---|---|
| 系统目标 | 训练时间与扩展效率 | 满足 SLO 的 Goodput |
| 通信特征 | 同步、周期性与集体通信 | 动态、突发、场景差异大 |
| 带宽需求 | 持续聚合带宽与全局通信能力 | 按推理阶段与资源池配置 |
| 延迟约束 | 通信完成时间与同步尾延迟 | TTFT、TPOT、请求级 P99 |
| 网络组织 | 大规模计算域、Rail 与并行分组 | 灵活资源池及分级网络 |
| 故障影响 | 任务同步、恢复与训练效率 | 服务容量、尾延迟与连续性 |

**统一工作负载分析方法**

沿用 6.1 中的五个问题：

- 传输什么数据？
- 数据量有多大？
- 多久传输一次？
- 允许多长时间完成？
- 经过哪些硬件链路？

采用全书统一的 LLMSys-50B Dense、LLMSys-500B-A40 MoE 作为量化参考模型。同时适度考虑多模态、视频生成、语音、Diffusion、世界模型等工作负载产生的通信特征，但不需要为每个模型类型增加独立小节。

通过训练和推理场景推导流量矩阵，将其映射至实际物理网络，分析交换端口、Rail、链路及网络层级的负载变化。

**统一性能分析主线**

交换机端口速率与链路带宽 → 物理网络容量 → 二分带宽与超额订阅 → 路由及流量分布 → 实际网络有效带宽 → 通信完成时间 → 训练扩展效率或推理 Goodput。

本节主要分析硬件网络约束与工作负载之间的关系，不重复讲解 TP、DP、PP、EP 等并行算法本身，也不提前展开通信库、调度算法及推理引擎软件实现。

**核心资料与原始工程案例**

- **真实集群案例** [How Meta Trains Large Language Models at Scale](https://engineering.fb.com/2024/06/12/data-infrastructure/training-large-language-models-at-scale-meta/) — 两套 24K GPU 集群的 InfiniBand、RoCE 网络建设，以及并行策略、网络拓扑和集体通信的匹配。
- **工程演进** [Meta’s Infrastructure Evolution and the Advent of AI](https://engineering.fb.com/2025/09/29/data-center-engineering/metas-infrastructure-evolution-and-the-advent-of-ai/) — 大规模 AI 集群对网络、计算、存储和数据中心基础设施的系统要求。
- **超大规模集群** [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster](https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/) — 补充超大规模、跨数据中心的网络架构及分层组织，引用前核查实际集群参数。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/) — 重点引用多网络域、Rail 和跨数据中心拓扑图，说明实际通信路径和拓扑感知。
- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](https://build.nvidia.com/playbooks/nccl) — 多节点性能验证与实际工程基准的辅助资料。
- **核心论文** [Rail-only: A Low-Cost High-Performance Network for Training LLMs with Trillion Parameters](https://arxiv.org/abs/2307.12169) — 结合训练流量规律分析不同网络架构的适用边界。
- **推理参考工作负载** 沿用全书已有的 P/D 分离、A/F 分离及 KV Cache 通信分析，不重复建立新的参考模型。

**实验二：训练与推理场景的网络拓扑匹配分析**

实验目标：采用全书统一参考模型及典型训练、推理工作负载，研究不同通信模式下 Scale-Out 网络的流量分布、硬件链路压力、有效带宽和通信完成时间。

实验对比网络：

- 普通 Clos。
- Rail-Optimized Clos。
- Rail-Only。
- 不同超额订阅配置。

实验工作负载：

- Dense 训练的规则分组通信与同步集体通信。
- MoE 训练或推理的均匀、非均匀 All-to-All。
- Prefill/Decode 分离推理的跨资源池 KV Cache 传输。
- 具有突发性或动态路由的在线推理流量。

控制计算端点数量、端点注入带宽等基础参数。对同一类流量的拓扑比较，应保持通信总量一致，同时单独报告不同网络架构的交换机、链路及端口资源消耗。

对于 Rail-Only 的跨 Rail 流量，需要显式建模节点内部 Scale-Up 转发路径及其容量，不能默认跨 Rail 通信没有额外开销。

采用流量矩阵及有向链路容量模型进行分析：

设 D_ij 为端点 i 到端点 j 的通信数据量，f_ij,e 为经过链路 e 的流量比例，则链路负载为：

L_e = Σ D_ij × f_ij,e

网络通信完成时间的链路容量下界为：

T_comm ≥ max(L_e / C_e)

其中 C_e 为对应有向链路的有效容量。

在此基础上分析流量倾斜、跨 Rail 比例、上行网络超额订阅及不同网络拓扑对通信瓶颈的影响。

实验需要输出：

1. 训练与推理计算资源池、模型并行分组和物理网络的映射图。
2. Dense 训练、MoE 动态通信、分离推理的流量矩阵及其变化。
3. 不同网络架构的实际通信路径与链路利用率热力图。
4. 网络注入负载与有效通信带宽、通信完成时间的关系曲线。
5. Expert 流量倾斜程度或推理请求突发程度与网络拥塞的关系曲线。

可以附加单链路或单 Rail 失效前后的拓扑结构变化与剩余容量对比，但不单独建立第三个实验。

如果进一步输出 P99、TTFT、TPOT、Goodput 或训练扩展效率，需要明确建立计算阶段、请求到达、通信重叠、排队及拥塞模型。不能将静态链路带宽下界直接作为真实端到端性能结果。

---

**全文图片规划**

优先引用原厂产品图、官方 Reference Architecture、原始论文架构图及性能曲线，不要大量使用自行重绘的低信息密度示意图代替第三方原始资料。

| 图片主题 | 建议来源 | 用途 |
|---|---|---|
| Scale-Up 到 Scale-Out 总体架构 | 原创教学主线图 | 建立全文宏观认知 |
| H100 服务器网络端口 | H100 SuperPOD Figure 4 | GPU/NIC 网络接入 |
| H100 Compute Fabric | H100 SuperPOD Figure 5 | Rail 与 Leaf-Spine |
| GB200 NVL72 与 SU 布局 | GB200 SuperPOD 官方架构图 | 超节点与数据中心组织 |
| GB200 576 GPU 网络拓扑 | GB200 Network Fabrics Figure 9 | Scale-Up 到 Scale-Out |
| GB200 16 SU 网络拓扑 | GB200 Network Fabrics Figure 10 | 万卡级网络扩展 |
| 经典 Fat-Tree | SIGCOMM 2008 原始论文 | 端口与拓扑结构推导 |
| Rail-Optimized 与 Rail-Only | Rail-Only 原始论文 | 不同 Rail 架构对比 |
| Dragonfly | ISCA 2008 原始论文 | 组内与全局链路 |
| TPU 3D Torus/Twisted Torus | TPU v4 原始论文 | 多维拓扑与 OCS |
| 光电混合网络 | Google Jupiter 原始论文 | 网络拓扑演进 |
| 训练与推理集群示意 | Meta、NVIDIA 工程资料与原创教学图 | 场景需求分析 |
| 链路热力图、拓扑变化及性能曲线 | 两个可复现实验 | 硬件与负载定量分析 |

获取图片时从上述官方页面或原始论文提取，核查实际图号、技术参数、图片清晰度和引用许可。每张图片应有明确来源、图注以及相应正文分析。

**全文实验要求**

全文只保留两个实验，分别融入“交换网络与集群扩展”和“训练与推理网络架构”，不设置独立实验章节，不增加零碎的小实验。

实验以拓扑结构变化图、通信数据路径、流量矩阵、网络链路热力图和连续性能曲线为主要结果。避免仅使用表格展示数据。

所有仿真需要明确模型参数、硬件参数、拓扑假设、链路容量、流量分布、路由策略及实验局限，提供可复现代码。

**技术边界与写作要求**

- 全文保持五个二级标题，原则上不增加三级标题。
- 以真实宏观硬件架构贯穿全文，并通过微观数据通路建立对网络性能的理解。
- 以 NVIDIA GB200 SuperPOD 为主要案例，不要对每一代 NVIDIA 产品进行重复的规格介绍。
- 保留 H100、Rubin、Google TPU、Meta 等案例，用于说明不同规模及设计方案。
- 强调交换芯片端口预算、网络容量、物理链路及数据通路之间的定量关系。
- 不重复前面 Scale-Up、NVLink、PCIe/CXL 等章节中的具体协议与芯片内部结构。
- InfiniBand、Ethernet、RDMA 协议、PFC、ECN、拥塞控制等内容留给后续专门章节。
- Collective 通信仅用于解释网络流量及拓扑匹配，不深入展开通信库的算法及软件实现。
- 减少重复总结、无实际信息的示意图、过多表格及碎片化小标题。
- 全文需要做到深入浅出，读者在阅读后能够理解、分析并推导一个千卡、万卡乃至十万卡 AI 集群的基本 Scale-Out 硬件架构。