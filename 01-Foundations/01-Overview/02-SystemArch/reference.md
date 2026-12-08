<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.2 大模型系统架构

## 目录大纲

**大纲范围**　计算硬件：CPU、GPU、NPU、专用 AI 加速器与存算架构；存储体系：Register、SRAM、HBM、DDR、NVMe 与分布式存储；互联体系：片上互联、PCIe、CXL、Scale-up、Scale-out、RDMA；计算基础设施：AI 服务器、超节点、千卡与万卡集群、计算网络与存储网络；系统软件：驱动、运行时、算子库、集合通信、AI 编译器、训练框架与推理引擎；软硬件映射与协同设计。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为参考模型，从模型参数、计算特征与通信需求出发，分析其对计算芯片、存储容量、互联带宽、超节点及系统软件的架构要求。不展开具体训练与推理执行流程。

本节围绕三个核心问题展开。

- **硬件体系**：大模型运行在什么样的计算、存储和互联硬件上？
- **系统软件**：编译器、算子库、集合通信、运行时如何连接上层模型和底层硬件？
- **软硬件协同**：为什么大模型的发展会推动芯片、存储、互联以及系统软件架构的共同演进？

### 大模型系统的层次架构

从同一个模型负载出发，串起算子、设备、服务器、超节点和集群，并解释各层的职责。

### AI 芯片与计算架构

按计算阵列、片上存储和数据流比较 GPU、NPU 与专用加速器的负载适配。

### 存储体系与数据移动

追踪权重、激活和缓存穿过 Register、SRAM、HBM、DDR 与 NVMe 的数据移动。

### 高速互联与集群架构

对照片内、节点内、超节点内和节点间互联，说明带宽与通信域如何约束并行映射。

### 大模型系统软件栈

沿驱动、运行时、算子库、编译器、集合通信到框架，说明模型操作如何落到设备执行。

### 软硬件协同设计

用训练和服务架构对照软硬件分工，并以 MoE 的 router、dispatch 和 combine 标出依赖。

## 各小节的详细写作建议

### 大模型系统的层次架构

**核心问题：现代大模型计算系统究竟由哪些软硬件组成？**

开篇直接建立全局架构认知。

建议用一张横向和纵向相结合的架构图作为本节总图。

图 1.2-1　大模型软硬件系统的总体架构

![大模型软硬件系统的总体架构](images/ScreenShot_2026-12-06_200115_483@2x.png)

这里强调硬件系统的三个基本组成：**计算、存储、互联**。系统软件则负责抽象、管理和使用这些硬件资源。

后面的五个小节就是对这张图逐层展开。

训练框架、推理引擎、Agent 等在总图中交代位置即可，不再单独展开。

### AI 芯片与计算架构

**核心问题：为什么不同类型的 AI 芯片能够加速大模型计算？**

上一版直接从软件栈进入集群，缺少芯片内部计算架构的基本认知。

#### 从 CPU 到 AI NPU

建议从计算架构的差异出发，而不是按照芯片厂商分类。

| 计算架构      | 核心设计特点           | 典型应用        |
| --------- | ---------------- | ----------- |
| CPU       | 通用指令、复杂控制、低延迟处理  | 系统控制、数据处理   |
| GPU       | 大规模并行线程、向量与矩阵计算  | 通用 AI 训练与推理 |
| NPU / TPU | 面向张量计算和数据流优化     | AI 训练与推理    |
| 专用 ASIC   | 针对特定负载设计         | 高效率专用计算     |
| 近存与存算架构   | 缩短计算与存储之间的数据移动距离 | 特定访存密集型负载   |

需要说明这些类别存在交叉，NPU 本身也可以是 ASIC，GPU 同样具有专用矩阵计算单元。

图 1.2-2　不同计算架构的设计侧重（概念示意，非真实芯片面积比例）

![不同计算架构的设计侧重（概念示意，非真实芯片面积比例）](images/ScreenShot_2026-12-06_200133_915@2x.png)

#### AI 芯片的内部组成

建议建立一个统一的抽象 AI 芯片架构，后续 GPU、NPU、存算芯片章节都可以引用。

图 1.2-3　通用 AI NPU的逻辑组成

![通用 AI NPU的逻辑组成](images/ScreenShot_2026-12-06_200148_769@2x.png)

技术点包括矩阵计算单元、向量计算单元、标量控制单元、片上存储、NoC、DMA、存储控制器和设备互联接口。

成书图沿底稿扩展为封装级视图。区分 Compute Die、可选 I/O Die 和封装内的 HBM Stack，片上寄存器与 SRAM 位于计算裸片内。

在这里不需要深入 GPU SM、Warp、Systolic Array 的具体微架构设计，但应该让读者知道 AI 芯片内部并不是只有计算核心。

#### 数值精度与硬件计算能力

结合现代大模型对低精度计算的需求，介绍 BF16、FP8、FP4、INT8、INT4，以及混合精度计算的硬件支持。

重点不是浮点格式的编码细节，而是解释为什么芯片需要提供不同精度的计算能力，以及为什么计算精度、权重存储精度和累加精度并不一定相同。

#### AI 芯片的架构演进

将以下技术自然融入芯片架构部分，而不是独立写一个未来趋势章节：

| 技术方向                | 主要解决的问题       |
| ------------------- | ------------- |
| Chiplet             | 大规模芯片集成与制造约束  |
| 2.5D / 3D Packaging | 计算芯片与存储的高密度集成 |
| HBM4 等高带宽存储         | 算力与存储带宽增长不匹配  |
| 低精度矩阵计算             | 提高计算密度与能效     |
| 近存计算、存算一体           | 降低部分负载的数据移动成本 |
| 专用互联接口              | 扩大紧耦合计算域      |

以上内容以建立架构认知为主，详细的芯片设计放到后续硬件章节。

### 存储体系与数据移动

**核心问题：为什么大模型系统需要多层次的存储体系，而不是单纯增加计算算力？**

这部分建议独立成节，不要与芯片架构合并。因为存储问题从片上 SRAM 一直延伸到万卡集群的分布式存储。

图 1.2-4　从片上存储到数据中心的存储层次

![从片上存储到数据中心的存储层次](images/ScreenShot_2026-12-06_200200_962@2x.png)

#### 存储层次与访问特征

| 存储层次     | 主要特点        | 典型存储对象              |
| -------- | ----------- | ------------------- |
| Register | 极低延迟、小容量    | 中间计算结果              |
| SRAM     | 高带宽、低延迟     | Tile、局部张量           |
| HBM      | 高带宽、大容量设备内存 | 权重、Activation、Cache |
| DDR      | 较大容量        | Host 数据、卸载状态        |
| NVMe SSD | 本地持久化       | 数据缓存、模型文件           |
| 分布式存储    | 容量与吞吐横向扩展   | Dataset、Checkpoint  |
| 对象存储     | 持久化、可扩展     | 大规模原始数据、模型版本        |

#### 数据移动路径

需要把 DMA、P2P、RDMA、GPUDirect Storage 等技术放在一张图中，建立数据如何在不同资源之间移动的认知。

图 1.2-5　典型硬件数据移动路径，具体路径依赖平台支持

![典型硬件数据移动路径，具体路径依赖平台支持](images/ScreenShot_2026-12-06_200211_609@2x.png)

#### 大模型对存储架构的影响

用两种参考模型简单分析权重容量。

**模型权重理论容量对比**

单位：GB，仅计算参数本身

50B Dense · BF16

100 GB

50B Dense · FP8

50 GB

500B MoE · BF16

1,000 GB

500B MoE · FP8

500 GB

通过这个例子，只需要说明总参数容量与激活参数量的区别，以及为什么模型规模增长会推动 HBM 容量、互联域和存储系统发展。

不需要在这里计算训练显存、KV Cache 生命周期或 Prefill/Decode 的访存开销，统一交给 1.3、1.4 和 1.5。

### 高速互联与集群架构

**核心问题：如何将多个独立的 AI 芯片组织成一个大规模计算系统？**

从单芯片到超节点，再到万卡集群，是大模型时代区别于传统 AI 系统最显著的架构变化之一。

#### 不同层次的互联

| 互联层次      | 代表技术                               | 主要连接对象              |
| --------- | ---------------------------------- | ------------------- |
| 片上互联      | NoC、Crossbar                       | 计算核心、片上存储           |
| 芯粒互联      | UCIe、专有 Die-to-Die                 | Compute Die、I/O Die |
| 主机设备互联    | PCIe、CXL                           | CPU、NPU、扩展内存        |
| Scale-up  | NVLink、UALink、UB、Scale-up Ethernet | 紧耦合NPU              |
| Scale-out | InfiniBand、RoCE、Ultra Ethernet     | 服务器、超节点与集群          |

这里尤其需要强调 PCIe、CXL、Scale-up Fabric 和 Scale-out Network 不是完全处于同一技术分类维度，它们在协议语义、连接范围与应用场景上存在差异。

#### 从服务器到超节点

图 1.2-6　从服务器级互联向大规模高速互联域扩展

![从服务器级互联向大规模高速互联域扩展](images/ScreenShot_2026-12-06_200234_833@2x.png)

这里建议采用两个实际案例进行对比，而不是只介绍 NVIDIA。

[NVIDIA Delivers First Vera Rubin Samples — AI Enters the “Supercomputing-Class” Single-Chip Era - LoveChip](https://images.openai.com/static-rsc-4/b4u4ciIapfZ7GbgyNIIDPuebq5Bsu3XcxbXeDI543e1aihLYK7wSm0USvEhJ0n6SZOxv9hVssylYCV1yRtC5PrLg1qO9UQJ4H8Z-UfZjsMm7JSOZuEI83jFFq3RqamWHtj7IPEkv28Wj7pTFav9S31klPQ0NA81VSF2pDonOaKg?purpose=inline)

**NVIDIA Vera Rubin NVL72**

72 GPU 高速互联域，NVLink 6，机柜级计算架构。

重点分析 Compute Tray、Switch Tray、NIC 以及机柜内部互联。

[Huawei's new AI CloudMatrix cluster beats Nvidia's GB200 by brute force, uses 4X the power | Tom's Hardware](https://images.openai.com/static-rsc-4/IuQM8p36KnXQRoNUQR1MmKEeerACnzSpzBUqfashPERpL6cyldjgBpb-ZFhWSSudiWFxishlAQ7QTKDrV73QpNuEc4TTm4xG7BPniudsBZLoHUpGg4ECm3uHsz2Pak-siSizYvznX2T6T6WLWI0KZJDu-9dhPqSjSuYKe6dC7tY?purpose=inline)

**华为 CloudMatrix 384**

384 NPU、192 CPU，Unified Bus 超节点架构。

重点分析跨机柜高速互联、大规模计算域与资源组织。

两个案例分别代表机柜级 GPU 系统和跨机柜 NPU 超节点的不同设计形态，适合用于建立超节点的架构认知。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1

#### Scale-up 与 Scale-out

图 1.2-7　超节点内部与集群外部的两级互联

![超节点内部与集群外部的两级互联](images/ScreenShot_2026-12-06_200255_481@2x.png)

主要介绍两类互联各自的目标、拓扑、带宽、延迟、通信语义和扩展范围。

面向 2028 年，应该将 NVLink、UALink、UB、Scale-up Ethernet 等架构放在统一框架下讨论。同时介绍 InfiniBand、RoCE 和 Ultra Ethernet 等 Scale-out 技术。

UALink 与 Ultra Ethernet 联盟的技术方向也体现了这一分工，前者主要面向 Scale-up，后者主要面向 Scale-out。

[image](https://www.google.com/s2/favicons?domain=https://ualinkconsortium.org\&sz=32)

UALink Consortium+2

不需要在这里详细分析 TP、EP、DP 应该怎么配置，因为这是执行范式和分布式计算章节的内容。

#### 千卡与万卡集群的物理架构

这里应该画真实工程意义上的集群架构，而不是训练流程图。

图 1.2-8　大规模 AI 集群的硬件基础设施

![大规模 AI 集群的硬件基础设施](images/ScreenShot_2026-12-06_200314_407@2x.png)

主要介绍计算节点、存储节点、管理节点、交换网络、NIC、DPU、供电和散热系统。

其中，供电和液冷值得简单提及。超节点规模扩大以后，功耗密度和散热能力已经成为硬件资源组织的重要约束，而不仅仅是数据中心建设的外围问题。

NVIDIA 的 Vera Rubin 参考架构也包含计算、网络、高性能存储、管理、供电和冷却等系统组成，可以作为这部分的实际工程参考。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA Reference Architectures+2

### 大模型系统软件栈

**核心问题：系统软件如何屏蔽底层硬件差异，并提供可编程、可优化、可扩展的计算能力？**

前面介绍的是硬件，这里开始介绍如何使用硬件的软件基础。

我认为系统软件应该重点讲四件事情：**编译器、算子库、运行时、集合通信。**

图 1.2-9　大模型系统软件与底层硬件的逻辑关系

![大模型系统软件与底层硬件的逻辑关系](images/ScreenShot_2026-12-06_200326_674@2x.png)

这是可并存的调用路径。成书图补充 Eager、编译、库分派、自定义内核和集合通信入口。

#### AI 编译器

主要介绍编译器的输入、输出与职责。

- 输入：模型计算图、Tensor Program。
- 中间表示：Graph IR、Tensor IR、Loop IR。
- 优化：算子融合、内存布局、计算切分、指令选择。
- 输出：设备 Kernel、可执行图或编译产物。

代表性技术可以选择 MLIR、XLA、TorchInductor、Triton、TVM。

不需要展开 Pass 实现、编译算法与代码生成细节。

#### 算子库

介绍通用算子库与模型专用算子库的区别。

| 类型           | 代表性技术                     | 主要功能      |
| ------------ | ------------------------- | --------- |
| 基础数学库        | cuBLAS、hipBLAS            | 矩阵与向量计算   |
| 深度学习算子库      | cuDNN、MIOpen、CANN 算子库     | 神经网络基础计算  |
| Attention 算子 | FlashAttention、FlashInfer | 注意力相关计算   |
| 低精度算子        | FP8 / FP4 GEMM、DeepGEMM   | 低精度矩阵计算   |
| MoE 算子       | Grouped GEMM、Fused MoE    | 专家计算与数据组织 |

重点解释为什么同样一个数学运算，在不同硬件上需要不同的高性能实现。

#### 运行时与驱动

我认为运行时应该独立介绍，而不是简单归入编译器。

| 软件组件             | 主要职责                 |
| ---------------- | -------------------- |
| Device Runtime   | 设备管理、Kernel 提交、内存分配  |
| Stream / Queue   | 组织设备任务               |
| Event            | 管理任务依赖与同步            |
| Memory Allocator | 设备内存分配与回收            |
| Driver           | 与设备、操作系统进行底层交互       |
| HAL              | 在采用硬件抽象层的系统中提供统一硬件接口 |

这里可以使用 CUDA Runtime、HIP Runtime、Ascend ACL 等技术作为不同软硬件生态的参考。

#### 集合通信库与数据传输

这一部分重点解释通信软件与物理网络之间的关系。

图 1.2-10　通信软件到物理互联的抽象关系

![通信软件到物理互联的抽象关系](images/ScreenShot_2026-12-06_200340_208@2x.png)

这里交代 AllReduce、AllGather、ReduceScatter、All-to-All 和 P2P 的基本功能即可。至于 Ring、Tree、通信流水线、拥塞控制算法等，全部留给后续专门章节。

同时需要区分集合通信与通用数据传输机制，不能将 NCCL、RDMA、NIXL 都简单归为同一类通信库。

#### 上层框架与硬件生态

最后用一张表介绍完整的软件生态，不需要详细讲解框架。

| 软件层     | NVIDIA        | AMD            | 昇腾                  |
| ------- | ------------- | -------------- | ------------------- |
| 上层框架    | PyTorch       | PyTorch        | PyTorch / MindSpore |
| 编译与编程体系 | CUDA、Triton 等 | HIP、Triton 等   | CANN、Ascend C 等     |
| 算子库     | cuBLAS、cuDNN  | hipBLAS、MIOpen | CANN 算子库            |
| 集合通信    | NCCL          | RCCL           | HCCL                |
| 运行时接口   | CUDA Runtime  | HIP Runtime    | ACL 等               |
| 硬件      | GPU           | GPU            | NPU                 |

这张表只是代表性生态对照，并不意味着各组件之间严格一一对应，也不是完整产品清单。

通过这部分让读者理解，AI 芯片的竞争为什么不仅仅是芯片本身的竞争，也是系统软件生态的竞争。

### 软硬件协同设计

**核心问题：模型算法的变化，如何推动硬件和系统软件的变化？**

作为本节的收尾，不再增加大量独立技术点，而是通过三个实际例子串联前面所有内容。

#### 案例一：低精度计算与软硬件协同

图 1.2-11　低精度计算的软硬件协同

![低精度计算的软硬件协同](images/ScreenShot_2026-12-06_200359_140@2x.png)

低精度算法需要相应的数值格式、编译支持、算子实现与硬件计算单元，任何一层缺失都可能无法获得预期收益。

#### 案例二：MoE 与超节点架构

图 1.2-12　MoE 算法对系统软件和硬件架构的影响

![MoE 算法对系统软件和硬件架构的影响](images/ScreenShot_2026-12-06_200408_197@2x.png)

这个案例重点解释 MoE 为什么会推动大容量存储、高速互联、专家算子以及通信库的发展。

不需要分析专家并行的执行流程。

#### 案例三：大规模 Embedding 与存储架构

结合参考模型的 N-gram Embedding 设计，说明部分模型结构的扩展主要增加存储容量与随机访问需求，而不是同比增加矩阵计算。

由此引出：

- 为什么 AI 芯片不能只追求 TOPS 和 FLOPS。
- 为什么 HBM、DDR、扩展内存等不同存储技术具有不同价值。
- 为什么近存计算、存算一体与异构存储架构值得研究。

这个例子比单纯介绍 GPU 与 NPU 的优缺点更有技术意义，因为它建立了模型特征与硬件架构之间的因果关系。

成书正文保留低精度、MoE 与 Embedding 三个架构案例。通用算术强度及网络切面推导见 1.4，参考模型的专家覆盖、跨域载荷、查表敏感度和交互算例见 1.5。截图中旧图号为底稿标识，书页图号以 Quarto 自动生成结果为准。

## 贯穿全文的参考模型如何融入

这里不需要为两个模型单独绘制训练系统和推理系统，而是围绕它们的**硬件需求画像**展开。

| 架构维度       | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
| ---------- | ---------------- | ------------------- |
| 计算         | 规则矩阵计算           | 动态专家矩阵计算            |
| 权重存储       | 50B 级            | 500B 级              |
| FP8 权重理论容量 | 50 GB            | 500 GB              |
| 片上存储       | 张量分块与复用          | 增加专家计算数据组织          |
| 设备互联       | 张量数据交换           | 增加动态专家数据交换          |
| 算子库        | GEMM、Attention   | 增加 Grouped GEMM、MoE |
| 通信库        | 常规集合通信           | 增加专家数据交换能力          |
| 运行时        | 张量与内存管理          | 增加动态负载管理            |
| 硬件组织       | 单机或多设备系统         | 更关注大容量与高速互联域        |

同样，可以在各小节中穿插多模态模型、视频生成模型和世界模型对硬件的不同需求，但不需要展开模型本身。

## REFERENCE 资料与阅读定位

- **大学课程** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 定位 Systems 与 Parallelism 课次，对照模型层、运行时和集群层。降低优先级。

- **官方文档** [PyTorch torch.compile Tutorial](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 查 basic usage、图中断、重编译和性能比较。保留。

- **官方工程指南** [The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 架构节作快速索引，性能与并行细节见 1.4。移至 1.4 为主。

- **官方技术文档** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://docscontent.nvidia.com/67/d5/e40a7c5c45368111458d846abfe3/tme123-ra09950001-dspa100-refarch.pdf#page=11>) — §2 作为 A100 时代的集群架构案例，核对计算与存储网络。作为历史架构案例。

- **原始论文** [Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](<https://arxiv.org/abs/2408.14158>) — 查集群网络、存储和软件控制面如何协同。保留。

- **原始论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 按软件栈与部署部分查具体设备映射，算法细节留给第 2 章。不作为本节核心资料。

- **原始论文** [DistServe: Disaggregating Prefill and Decoding](<https://arxiv.org/html/2401.09670>) — 关联 GPU 资源池与跨池 KV 传输，性能建模详见 1.4。移至 1.4。

- **官方工程文章** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 查 Engine、Scheduler 和 worker 之间的职责，执行细节对应 1.3。移至 1.3 或推理章节。

- **官方工程文章** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 查看固定 Workflow 与 Agent 控制的分界，第四章展开。移至第四章。

- **官方技术资料** [NVIDIA Vera Rubin Architecture](<https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/?utm_source=chatgpt.com>) — 原文对应：芯片、HBM、超节点协同。

- **官方文档** [NVIDIA Vera Rubin 系统硬件](<https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware?utm_source=chatgpt.com>) — 原文对应：计算节点与基础设施。

- **原始论文** [CloudMatrix384 技术论文](<https://arxiv.org/abs/2506.12708?utm_source=chatgpt.com>) — 原文对应：国产超节点架构。

- **技术资料** [UALink Specifications](<https://ualinkconsortium.org/specification/?utm_source=chatgpt.com>) — 原文对应：Scale-up 互联。

- **技术资料** [Ultra Ethernet Consortium](<https://ultraethernet.org/?utm_source=chatgpt.com>) — 原文对应：Scale-out 互联。

- **技术资料** [UCIe Consortium](<https://www.uciexpress.org/?utm_source=chatgpt.com>) — 原文对应：芯粒互联。

- **技术资料** [CXL Consortium](<https://computeexpresslink.org/?utm_source=chatgpt.com>) — 原文对应：内存与设备互联。

- **官方文档** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/?utm_source=chatgpt.com>) — 原文对应：芯片与运行时抽象。

- **技术资料** [MLIR](<https://mlir.llvm.org/?utm_source=chatgpt.com>) — 原文对应：编译器基础架构。

- **技术资料** [Triton](<https://triton-lang.org/?utm_source=chatgpt.com>) — 原文对应：算子编译与硬件映射。

- **官方文档** [NCCL Documentation](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/?utm_source=chatgpt.com>) — 原文对应：集合通信系统。

- **开源项目** [DeepSeek 3FS](<https://github.com/deepseek-ai/3fs?utm_source=chatgpt.com>) — 原文对应：集群级分布式存储。

- **大学课程** [UC Berkeley，Scalable AI, Lecture 2 — All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf#page=3>) — 讲义第 3–6 页，从算术强度定义读到 Roofline。定位 Roofline 和峰值带宽的讲解，将芯片计算、存储与算子负载对应起来。保留架构相关内容。

- **官方技术文章** [PyTorch，PyTorch 2.x](<https://pytorch.org/get-started/pytorch-2-x/>) — 定位 TorchDynamo、AOTAutograd 与 TorchInductor，沿图捕获、前后向图生成、代码生成追踪框架到执行内核。

- **官方规格** [NVIDIA，GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>) — 「Rack-Scale Architecture」和「Technical Specifications」。核对 NVL72 的 GPU/NVLink 域与网络规格，标注单机架边界，避免把内部带宽直接套到跨机架网络。

- **原文图源** [NVIDIA Delivers First Vera Rubin Samples — AI Enters the “Supercomputing-Class” Single-Chip Era - LoveChip](<https://images.openai.com/static-rsc-4/b4u4ciIapfZ7GbgyNIIDPuebq5Bsu3XcxbXeDI543e1aihLYK7wSm0USvEhJ0n6SZOxv9hVssylYCV1yRtC5PrLg1qO9UQJ4H8Z-UfZjsMm7JSOZuEI83jFFq3RqamWHtj7IPEkv28Wj7pTFav9S31klPQ0NA81VSF2pDonOaKg?purpose=inline>) — 原文「从服务器到超节点」中的图源或展示入口。

- **原文图源** [Huawei's new AI CloudMatrix cluster beats Nvidia's GB200 by brute force, uses 4X the power | Tom's Hardware](<https://images.openai.com/static-rsc-4/IuQM8p36KnXQRoNUQR1MmKEeerACnzSpzBUqfashPERpL6cyldjgBpb-ZFhWSSudiWFxishlAQ7QTKDrV73QpNuEc4TTm4xG7BPniudsBZLoHUpGg4ECm3uHsz2Pak-siSizYvznX2T6T6WLWI0KZJDu-9dhPqSjSuYKe6dC7tY?purpose=inline>) — 原文「从服务器到超节点」中的图源或展示入口。

- **原文图标链接** [站点图标：https://developer.nvidia.com](<https://www.google.com/s2/favicons?domain=https://developer.nvidia.com&sz=32>) — 原文「从服务器到超节点」中的图源或展示入口。

- **原文图标链接** [站点图标：https://ualinkconsortium.org](<https://www.google.com/s2/favicons?domain=https://ualinkconsortium.org&sz=32>) — 原文「从服务器到超节点」中的图源或展示入口。

- **原文图标链接** [站点图标：https://docs.nvidia.com](<https://www.google.com/s2/favicons?domain=https://docs.nvidia.com&sz=32>) — 原文「千卡与万卡集群的物理架构」中的图源或展示入口。

- **编写说明** [选材与写作说明](#目录大纲) — 根据新的章节定位，上一版参考资料需要进行较大的调整。尤其要减少推理服务系统、RL 训练系统和 Agent 相关的参考资料，增加芯片、存储、网络和系统软件的一手资料。 建议重点补充以下资料。

- **核对说明** [资料核对与适用边界](#目录大纲) — 本轮核实了超节点、现代集群和开放互联技术的主要参考资料，其余软件官方文档作为后续 reference.md 的检索入口，尚未逐篇完成审查。

- **技术文章** Yuzong Chen，[Quantization for LLM: A HW/SW Co-Design Perspective](<https://yc2367.github.io/blog/2026/quant-codesign/>)，2026，§II.3、§III，对照低精度 GEMM、块缩放和设备指令
