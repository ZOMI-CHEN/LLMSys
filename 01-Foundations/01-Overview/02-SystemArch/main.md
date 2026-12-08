<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.2 大模型系统架构

上一节讨论了怎样分配模型、数据和计算预算。预算落到机器上，首先要回答三个问题：权重放在哪里，激活怎样送到计算单元，多台设备怎样交换中间结果？以本书的两种参考模型 [[1]](#ref-1) 为例，50B Dense 的Backbone用 BF16 存放需要约 101 GB，500B-A40 MoE 则要约 1 TB。后者每个 token 只选中少量专家，但其他 token 可以选择不同的专家，系统仍须为所有专家安排存放位置。**每个 token 用到多少参数、机器需要存下多少参数、设备之间要搬多少数据，是三个不同的问题。**

## 大模型系统的层次架构 {#sec-system-layers}

@fig-system-stack 从上往下读。模型定义张量及其依赖关系，训练框架和推理引擎组织这些操作，系统软件把操作映射成设备指令、内存访问和通信，底层硬件提供计算、存储和互联资源。多模态模型、扩散 Transformer（DiT）和世界模型也使用这些资源，只是张量形状、调用方式与数据流不同。

Agent 位于更上层，通过模型服务发起推理，并把结果接入工具和环境。

![大模型软硬件系统的总体架构。根据 Reference 底稿重绘。](images/system-stack.png){#fig-system-stack width=82%}

用一个线性层看这些层次如何配合。模型写下 $Y=XW$，框架可以直接调用矩阵乘库，也可以交给编译器与邻近操作一起优化。设备运行时安排内存和队列，把内核（kernel）提交给加速器。设备从 HBM 取张量分块，暂存在片上存储中，供矩阵单元反复使用。如果权重横跨多个设备，部分结果还要按切分方式交换或归约。同一个数学式在设备内引出数据复用问题，跨设备后又引出通信问题。

物理组织也有几层。**服务器**把主机、加速器、内存、网卡和本地盘装进一个可管理单元。**超节点**把多台设备组织进一个紧耦合的高速互联域，范围可覆盖一个或多个机柜。**集群**再用网络连接服务器或超节点，提供成规模的计算、存储与运维能力。一台服务器里可以有高速设备互联，一个机柜里也可以同时有设备互联与集群上联。判断任务能否高效跨越这些边界，要看数据实际经过的路径。

## AI 芯片与计算架构 {#sec-system-compute}

### 从 CPU 到 AI 加速器

@fig-compute-architectures 的三幅图分别突出通用控制、大规模并行和面向张量的数据流，方块的数量和面积用于示意。CPU 可以有向量指令，GPU 也可以有专用矩阵单元。NPU 指面向神经网络的加速器，TPU 是 Google 对其张量处理器的命名。

![CPU、GPU 与 NPU 的设计侧重，方块数量和面积为概念示意。根据 Reference 底稿重绘。](images/compute-architectures.png){#fig-compute-architectures}

| 处理器类别 | 设计侧重 | 大模型系统中的典型职责 |
| --- | --- | --- |
| CPU | 通用指令、分支处理和缓存层次 | 处理数据、运行控制面、提交任务 |
| GPU | 大规模并行线程、向量和矩阵计算 | 执行 GEMM、注意力、归约和自定义内核 |
| AI 加速器（NPU、TPU 等） | 面向张量的计算单元、局部缓冲和数据流 | 执行映射到设备的训练或推理计算 |

### 从计算裸片到加速器封装

矩阵单元需要连续获得数据。沿 @fig-accelerator-layout 从 HBM 堆栈往上看，内存控制器接收请求，片上互联（NoC）在计算簇及其与 I/O 的接口之间转发数据。矩阵单元负责乘加，向量单元处理逐元素运算和部分归约。寄存器紧贴执行单元，SRAM 则可用作缓存或软件管理的局部缓冲。用矩阵乘举例，一块权重进入片上缓冲后可以服务多行输入，减少从 HBM 反复取数。

![加速器封装示意。计算裸片包含寄存器、SRAM 和 NoC。I/O 功能可放在独立裸片上，也可集成到计算裸片。HBM 堆栈在封装内、计算裸片之外。根据 Reference 底稿扩展。](images/accelerator-layout.png){#fig-accelerator-layout}

图中外框是 **Package**。**Compute Die** 承载计算及片上存储。采用独立 **I/O Die** 的设计可以把部分 DMA、内存控制器、PCIe 或设备互联接口放在那里，模块归属由具体产品决定。**HBM Stack** 是与计算裸片并排集成的堆叠 DRAM，通过封装内连接接入内存控制器。加速器的片上 SRAM 则直接位于裸片内。

### 数值精度、封装与数据供给

同一个矩阵乘可以用 BF16 存储输入、用支持低精度乘法的矩阵指令计算、再用较高精度的累加器保存部分和。输入和权重的存储格式、矩阵指令的输入格式、累加精度以及输出格式都可以不同。FP8 和 FP4 通常需要缩放，INT8 和 INT4 的实现还要根据方案处理缩放因子和可能的零点。权重以 INT4 存放、加载时反量化给 BF16 内核，依然可以节省权重流量。原生低精度算力则取决于芯片指令是否支持这套数据格式和布局。BF16、FP8 和低比特格式各自牺牲的数值范围或精度不同，模型能用哪一种还需验证精度。

处理器类别说明设备擅长什么，下面几种设计选择说明功能怎样实现、器件怎样集成、计算放在哪里。多种选择可以同时用于一款芯片。Rubin GPU 采用 HBM4 [[2]](#ref-2)，就是封装集成服务于设备侧数据供给的例子。

| 架构方向 | 解决的问题 | 实现方式与约束 |
| --- | --- | --- |
| 专用化与 ASIC | 提高目标负载的计算密度或能效 | ASIC 是专用集成电路的实现方式，可围绕特定算子、精度或延迟目标设计 |
| Chiplet | 按功能组织和集成多个裸片 | 采用 UCIe [[3]](#ref-3) 或专有裸片互联，需要安排跨裸片的数据路径 |
| 2.5D / 3D 封装 | 在有限空间内连接计算、I/O 和存储 | 可用 2.5D 连接并排器件，或用垂直互联堆叠裸片。带宽、供电和散热要一并设计 |
| 近存计算 | 减少在处理器与存储之间反复搬运数据 | 把部分操作放到存储附近，适用性取决于数据路径和算子 |
| 存算一体 | 在存储阵列内部完成部分运算 | 阵列支持的运算、数据格式及外围电路决定可用范围 |

## 存储体系与数据移动 {#sec-system-storage}

### 存储层次与访问特征

@fig-storage-hierarchy 上半部分靠近计算，下半部分提供容量和持久化。一次 GEMM 可以从 HBM 取权重和激活，把小块暂存在 SRAM，在寄存器中累加结果。主机 DRAM 可以容纳输入数据和卸载状态，本地 NVMe 与远端存储可以提供持久化副本。访问路径可能跨过某些层，例如网卡可在条件允许时直接访问设备内存。

![从片上存储到数据中心的存储层次。根据 Reference 底稿重绘。](images/storage-hierarchy.png){#fig-storage-hierarchy width=88%}

| 层次 | 主要特征 | 典型对象 |
| --- | --- | --- |
| 寄存器（Register） | 极小、紧邻执行单元 | 操作数与累加值 |
| SRAM / Cache | 低延迟、高带宽 | Tile、局部张量、热点数据 |
| HBM | 设备侧大容量、高带宽 | 权重、激活、KV 缓存等状态 |
| DDR / LPDDR | 主机内存，容量和带宽依平台组织 | 主机张量、卸载状态、查表数据 |
| 本地 NVMe SSD | 服务器内持久化 | 数据缓存、模型文件 |
| 分布式存储 | 多存储节点提供容量、吞吐与容错 | 数据集、检查点 |
| 对象／归档存储 | 持久保存，供各类服务通过对象接口访问 | 原始语料、模型版本 |

分布式文件系统与对象存储还体现了访问接口和一致性语义的差异。它们可以依赖相同的物理介质，图中的位置用于说明典型用途。把一个对象存下来和在大量加速器同时读取时按时送到，是两个不同的系统指标。

### 数据移动路径

@fig-data-paths 左右分别是主机和设备。常见离散式系统通过 PCIe 提交主机与设备间的数据传输 [[4]](#ref-4)，DMA 引擎搬运数据，CPU 负责设置缓冲区和依赖。设备间 P2P 能在拓扑和权限允许时直接访问对端缓冲区，底层路径可以走 PCIe 或专用互联。跨节点时，RDMA 网卡可对已注册的远端内存发起读写或消息传送。需要访问加速器 HBM 时，还要具备相应设备内存注册、驱动和拓扑支持。

![主机、设备、NVMe 与网卡间的典型数据移动路径。虚线表示受平台支持约束的直接存储路径。根据 Reference 底稿重绘。](images/data-paths.png){#fig-data-paths}

GPUDirect Storage [[5]](#ref-5) 的直接路径可在符合条件时把本地或远端存储的数据送进 GPU 缓冲区，省去主机 DRAM 的中转复制。CPU 仍要提交 I/O 并参与控制，数据仍受 PCIe 拓扑、存储吞吐、对齐和访问粒度约束。图中 SSD 与 NIC/DPU 的横线表示平台可能组织出的存储 I/O 路径，能否直接访问要结合具体系统看。对大模型而言，先画出缓冲区和经过的链路，才能确定哪个带宽与这次传输有关。

### 权重与状态放在哪一层

权重的理想容量可用 $C_w=Nb_w$ 快速估算，其中 $N$ 是参数数目，$b_w$ 是每个参数的存储字节数。切分主干时要为全部权重安排驻留位置，设备内存还要留给请求状态和工作区。本书参考模型默认把 N-gram 表放在主机 DRAM，主干权重放在设备侧。具体精度和设备容量下界见[第 1.5 节「系统资源与性能分析」](../05-Models/section.qmd#sec-reference-system-resources)。

## 高速互联与集群架构 {#sec-system-fabric}

### 不同层次的互联

一块权重从 HBM 进入计算单元，与一段激活从设备 A 送到设备 B，走的是不同的链路。即使都叫“设备间通信”，跨主机总线、跨高速交换域、跨机房网络时，寻址方式、数据传输语义和可用带宽也会改变。

| 连接范围 | 代表技术 | 连接对象与主要职责 |
| --- | --- | --- |
| 单个裸片内 | NoC、Crossbar | 连接计算簇、片上存储和控制器 |
| 同封装不同裸片 | UCIe、专有 Die-to-Die | 连接计算裸片、I/O 裸片等组件 |
| 主机与设备 | PCIe、CXL | PCIe 承载设备 I/O。CXL 在 PCIe 物理基础上提供设备一致性与内存访问协议 |
| 紧耦合设备域 | NVLink、UALink、UB、Scale-up Ethernet | 连接加速器并支持频繁的数据交换 |
| 跨服务器或超节点 | InfiniBand、RoCE 以太网、Ultra Ethernet | 通过 NIC、交换机与传输协议扩展可连接规模 |

PCIe 和 CXL [[6]](#ref-6) 可以从接口及协议语义理解，Scale-up 和 Scale-out 描述的是系统扩展目标。UALink [[7]](#ref-7) 的规范用于组织紧耦合的设备域。同一系统可同时使用多种接口，例如通过 PCIe 连接 NIC，再由 NIC 接入 Scale-out 网络。InfiniBand 是一套网络体系，RoCE 是以太网上实现 RDMA 的方式，Ultra Ethernet [[8]](#ref-8) 是面向规模化 AI/HPC 的以太网互联规范体系。

### 从服务器到超节点

@fig-server-to-supernode 的上半部分画一台服务器内的加速器，下半部分把多个承载单元接入更大的高速交换域。增加同域设备的价值，在于扩大可共同承载一个模型或一次频繁通信的范围。物理边界究竟是一台服务器、一个机柜还是多个机柜，要看互联如何接线和交换。

![从服务器级互联扩展到机柜级或跨机柜的高速设备域。下图连线代表设备组接入交换域。根据 Reference 底稿重绘。](images/server-to-supernode.png){#fig-server-to-supernode}

- **NVIDIA Vera Rubin NVL72** 的参考架构 [[2]](#ref-2) 以 18 个计算托盘承载 72 块 Rubin GPU，每个托盘有 2 颗 Vera CPU、4 块 GPU。机柜内的 9 个 NVLink 6 交换托盘组织 GPU 间的紧耦合交换。计算托盘上的 ConnectX-9 SuperNIC 提供机柜外 Scale-out。该参考架构也列出独立客户和存储网络接入以及供电与液冷设计。机柜内 NVLink 聚合带宽与跨柜 NIC 吞吐分别统计。
- **华为 CloudMatrix384** 技术论文 [[9]](#ref-9) 给出的超节点包含 384 个昇腾 NPU 和 192 个鲲鹏 CPU。Unified Bus（UB）设备域横跨多个计算机柜，借助交换设备和光互联组织更大的紧耦合资源范围。域内走 UB，域间 RDMA 平面用 RoCE，另外的 VPC 平面承担管理、持久存储和外部服务接入。

| 架构维度 | Vera Rubin NVL72 | CloudMatrix384 |
| --- | --- | --- |
| 计算资源 | 72 块 Rubin GPU、36 颗 Vera CPU | 384 个昇腾 NPU、192 颗鲲鹏 CPU |
| 高速域边界 | 单机柜，NVLink 6 交换托盘连接 GPU | 跨机柜，UB 交换网络连接超节点内计算与内存资源 |
| 域外接入 | ConnectX-9 SuperNIC 接入 Scale-out 计算网络 | 独立的 RoCE RDMA 平面连接超节点 |
| 管理与存储接入 | 参考架构单列带外管理及客户、存储接入 | VPC 平面承载管理、持久存储和外部服务 |
| 架构观察点 | 计算托盘、交换托盘和机柜基础设施怎样协同 | 设备域怎样跨柜扩展，以及不同网络平面怎样分工 |

对照时先确定高速域的物理边界，再看域外流量从哪个接口出去。NVL72 的边界是单柜，CloudMatrix384 的 UB 域跨越多个柜。同样一次跨柜传输，在两种系统中可能经过不同的网络。

### Scale-up 与 Scale-out

@fig-fabric-tiers 把两级互联分开画。每个超节点内部有自己的 Scale-up 域，超节点再通过端点和 Leaf 接入 Scale-out 网络。下方的域内交换和上方的跨域交换可能分别使用不同的接口、拥塞机制及带宽等级。

![超节点内的 Scale-up 与集群侧的 Scale-out。上方 Leaf–Spine 为简化拓扑，设备域通过端点上联。根据 Reference 底稿重绘。](images/fabric-tiers.png){#fig-fabric-tiers}

| 维度 | Scale-up | Scale-out |
| --- | --- | --- |
| 目标 | 扩大紧耦合设备域，服务频繁的小块或大块张量交换 | 在服务器和超节点之间扩大连接规模 |
| 拓扑 | 直连、域内交换或分层交换 | Leaf–Spine、多轨等网络拓扑 |
| 通信语义 | 依协议可支持对端内存访问或设备间传输 | 通过网络端点和传输协议收发，也可支持 RDMA |
| 性能关注 | 设备注入带宽、跳数、访存或同步延迟 | NIC 吞吐、上联比例、网络割带宽、拥塞与尾延迟 |
| 代表技术 | NVLink、UALink、UB、面向 Scale-up 的以太网方案 | InfiniBand、RoCE、Ultra Ethernet |

从域内换到域外，数据还要经过网络端点和交换层。即使设备两侧链路很快，如果大量流量集中在同一组上联端口，跨域传输也会受那组端口限制。并行任务怎样组织设备见[第 1.3 节「大模型计算范式」](../03-Execution/section.qmd)，割带宽和通信时间见[第 1.4 节「大模型性能建模」](../04-Performance/section.qmd#sec-performance-network)。

### 千卡与万卡集群的物理架构

@fig-cluster-infrastructure 中间的计算机柜同时接入计算网络与存储网络。计算网络承载设备间张量交换。存储网络连接数据集、检查点和模型文件所在的存储节点。两类流量可以物理隔离，也可以在共享网络中通过队列、限速和服务等级隔开。需要回答的是，大量计算节点同时读数据或写检查点时，计算通信是否还能获得足够的带宽和稳定的延迟。

![计算、存储、管理、供电与散热组成的集群基础设施。根据 Reference 底稿重绘。](images/cluster-infrastructure.png){#fig-cluster-infrastructure width=86%}

管理节点负责资源发现、调度、监控与故障恢复，通常还有独立的带外管理路径。计算节点通过 NIC 注入流量，DPU 可以在特定平台卸载网络、存储和部分基础设施功能。供电与冷却决定每个机柜能装多少设备、光模块和交换机，也会限制故障或维护时还能使用多少资源。Fire-Flyer AI-HPC [[10]](#ref-10) 把计算与存储网络、分布式文件系统和作业管理放在同一设计中讨论，说明了集群的有效吞吐有赖于这些资源共同工作。其分布式文件系统可对照开源 3FS [[11]](#ref-11) 的设计。

## 大模型系统软件栈 {#sec-system-software}

同一个 $Y=XW$ 可以直接调用矩阵乘库，也可以作为图的一部分参与融合。@fig-software-stack 给出几条常见路径。运行时在这些路径下共同负责设备内存、任务提交和同步。

![框架可直接分派算子和集合通信，也可调用编译产物或自定义内核。实线示意可用调用路径，虚线表示编译器可以调用已有库。根据 Reference 底稿扩展。](images/software-stack.png){#fig-software-stack}

| 路径 | 做什么 | 怎样与其他路径配合 |
| --- | --- | --- |
| Eager Execution | 框架随程序运行逐项分派操作 | 可进入已有库或注册的自定义算子 |
| Graph Compilation | 捕获可分析的图，进行融合、布局变换和代码生成 | 编译产物可以混用新生成的内核和已有库调用 |
| Kernel Programming | 用 Triton [[12]](#ref-12)、CUDA 或 Ascend C 编写设备内核 | 可注册为框架算子，也可供编译后的程序调用 |
| Library Dispatch | 按设备、形状、类型和布局选择已调优的库实现 | Eager 路径与编译路径均可使用 |

### AI 编译器

图或张量程序进入编译器后，首先保留能分析的操作及其依赖。较高层的中间表示（IR）可以描述算子、数据类型和张量形状，较低层的 IR 可以描述切分、循环、内存布局和目标设备操作。融合、布局变换、计算切分及指令选择发生在适合表达这些问题的层次。结果可能是一段设备内核，也可能是调用库函数的可执行图或其他编译产物。

以 PyTorch 2.x [[13]](#ref-13) 的默认编译路径为例，TorchDynamo 捕获可追踪的图，训练时 AOTAutograd 可生成相关的前向和反向图，TorchInductor 按目标执行后端生成代码或调用库。不能捕获的部分可能导致图中断 [[14]](#ref-14)，变化的输入也可能使已有编译结果不再适用。MLIR [[15]](#ref-15) 提供分层 IR 基础设施，XLA、TVM 提供各自的编译体系，Triton [[12]](#ref-12) 则常用于编写与编译张量内核。这些项目覆盖的软件层次各有侧重。

### 算子库

算子库把数学操作落实成针对目标平台调优的执行实现。即便两个内核做同一个矩阵乘，输入布局、分块大小、访存合并程度和可用矩阵指令也会决定它们在哪种形状上更快。固定形状的大 GEMM、许多行数不同的小专家 GEMM、需要在线归约的注意力，有不同的调优重点。

| 类型 | 代表实现 | 主要职责 |
| --- | --- | --- |
| 基础数学 | cuBLAS、hipBLAS | 矩阵与向量计算 |
| 深度学习算子 | cuDNN、MIOpen、CANN 算子库 | 归一化等深度学习操作 |
| Attention | FlashAttention [[16]](#ref-16)、FlashInfer | 针对注意力形状、布局和缓存组织优化 |
| 低精度矩阵乘 | FP8／FP4 GEMM、DeepGEMM | 低精度输入、缩放与累加 |
| MoE 专家计算 | Grouped GEMM、Fused MoE | 批量安排多个专家矩阵乘以及相关的数据整理 |

### 运行时与驱动

框架或编译产物把内核和参数提交给运行时。运行时负责选择设备、组织队列和管理内存。一个 stream 或 queue 按其语义保证提交的顺序，event 让另一条队列等到数据可用。多个队列是否能重叠，仍取决于依赖和设备资源。例如某个 DMA 任务要等输出缓冲区可以写入，GEMM 则要等对应输入块复制完成。若依赖表达不准，轻则让本可并行的工作串行，重则读到尚未写好的数据。

驱动负责与操作系统和设备交互，办理底层映射、提交和设备管理。采用 HAL（硬件抽象层）的栈还会为上层组件提供统一接口。运行时暴露的 API 与分配器的具体落点因平台而异。

### 集合通信与数据传输

多设备共同执行一个张量运算时，框架要描述谁发送、谁接收、怎样合并。@fig-communication-stack 自上而下把通信操作映射到传输机制、设备接口和物理互联。一个通信库可以按拓扑选择不同路径，进程组的逻辑成员顺序也不一定等于机器连线顺序。

![从分布式接口到物理互联的通信抽象。根据 Reference 底稿重绘。](images/communication-stack.png){#fig-communication-stack width=86%}

| 操作 | 数据怎样变化 |
| --- | --- |
| AllReduce | 各 rank 对应元素归约，每个 rank 得到完整结果 |
| AllGather | 各 rank 提供一片数据，每个 rank 得到全部分片 |
| ReduceScatter | 先归约对应元素，再把结果分片交给各 rank |
| All-to-All | 每个 rank 按目的 rank 拆分发送，各 rank 收到发给自己的数据 |
| P2P | 直接描述一对端点间的发送或接收 |

| 技术 | 核心定位 | 典型职责 |
| --- | --- | --- |
| NCCL [[17]](#ref-17) / RCCL / HCCL | 集合通信与设备间通信接口 | 组织一组设备的归约、拼接、分片和收发 |
| RDMA | 网络数据传输机制 | 由网卡在已注册内存之间传输，减少远端 CPU 的数据面参与 |
| NIXL [[18]](#ref-18) | 跨资源的缓冲区传输抽象 | 搬运缓冲区，例如服务组件之间的状态迁移 |
| DeepEP [[19]](#ref-19) | MoE 专家并行的数据交换库 | 按专家分发变长 token 批次，并将结果送回来源侧 |

集合通信描述参与设备之间的数据关系，RDMA 提供其中可能使用的一条传输路径。NIXL 面向缓冲区搬运，DeepEP 则理解专家路由和分桶所需的数据组织。

### 上层框架与硬件生态

| 软件层 | NVIDIA 生态 | AMD 生态 | 昇腾生态 |
| --- | --- | --- | --- |
| 代表框架 | PyTorch | PyTorch | PyTorch / MindSpore |
| 编程与编译 | CUDA、Triton | HIP、Triton | CANN、Ascend C |
| 算子库 | cuBLAS、cuDNN | hipBLAS、MIOpen | CANN 算子库 |
| 集合通信 | NCCL | RCCL | HCCL |
| 运行时接口 | CUDA Runtime | HIP Runtime | AscendCL |
| 加速设备 | GPU | GPU | NPU |

一套软件生态的实际覆盖度，要用目标模型的算子和形状来检查。低精度内核、运行时、框架后端和通信能力共同决定能否有效使用芯片。训练系统通常更关注反向算子、跨设备归约和持续的数据读写，服务系统更关注动态请求、设备状态驻留与响应时延。第 1.3 节会以执行流程对照这些不同目标。

## 软硬件协同设计 {#sec-system-codesign}

### 低精度计算与矩阵单元

@fig-low-precision-stack 从左到右追踪低精度进入系统的四个环节。模型需要确定 FP8 或 FP4 的数值格式与缩放方式。布局和编译路径要把数值及其缩放因子排成内核能读取的形式。算子库负责按设备能力选择实现，矩阵单元执行支持的乘加并按所需精度累加。

![从模型数值精度到矩阵单元的低精度协同。根据 Reference 底稿重绘。](images/low-precision-stack.png){#fig-low-precision-stack}

同一份低精度权重可以由原生低精度矩阵指令消费，也可以先在内核中解码再用较高精度计算。前者需要指令和布局支持，后者仍可减少权重存储。块缩放的格式及算术实现可参看 Chen 的量化综述 [[20]](#ref-20)。矩阵形状与数据复用对性能的影响见[第 1.4 节的 GEMM 算例](../04-Performance/section.qmd#sec-performance-ffn-intensity)。

### MoE 与高速互联

@fig-moe-system-mapping 对照路由、专家计算与数据交换。Router 选择目标专家，运行时和内核据此安排变长缓冲区。不同专家收到的 token 数往往不同，Grouped GEMM 把这些形状各异的矩阵乘组织在一起提交。

![MoE 的动态路由、专家计算和专家数据交换对应的软硬件资源。根据 Reference 底稿重绘。](images/moe-system-mapping.png){#fig-moe-system-mapping}

全量专家需要分布在可用设备内存上。路由选中远端专家时，Dispatch 把激活送到该设备，Combine 将结果送回并汇合。专家放置决定这些交换是在设备内、同一高速域内，还是要经过域外网络。DeepSeek-V3 的跨节点 All-to-All [[21]](#ref-21) 展示了路由与通信实现怎样联合设计。路由宽度、专家覆盖和跨域流量的定量对照见[第 1.5 节](../05-Models/section.qmd#sec-reference-routing-sensitivity)。

### Embedding 与异构存储

条件查表 [[22]](#ref-22) 让模型从大表中按地址取少数行。表的行数可以增加，而每次送到设备的数据形状保持原样。这样一来，系统既要找地方容纳整张表，也要保证小块数据能在使用前送达。

HBM 适合放经常访问的行，DDR 可以为整表提供主机侧容量。支持 CXL 扩展内存的平台还能扩充主机侧容量，设备访问要看具体接入和数据路径。若反复跨链路传送候选数据，近存过滤或查找可以把一部分工作留在数据附近。行数、行宽与实际传输量的关系见[第 1.5 节「条件记忆与运行状态」](../05-Models/section.qmd#sec-reference-ngram-sensitivity)。

## 总结与思考 {.unnumbered}

面对新的模型结构，先看数据放在哪一层，哪些操作能在同一设备上完成，哪些结果必须通过互联交换。芯片、存储和互联决定可用的资源与数据路径，编译器、算子库、运行时和通信库让上层框架能够使用这些资源。

如果一个超节点的专家可以放下，为什么仍要关心哪些专家同域？如果表能放到主机内存，为什么仍要检查设备怎样拿到查表结果？接下来的[第 1.3 节](../03-Execution/section.qmd)讨论如何组织资源完成任务，[第 1.4 节](../04-Performance/section.qmd)再讨论怎样判断资源用得是否高效。

## 参考与引用 {.unnumbered}

1. []{#ref-1}**模型规范** LLMSys，[参考模型与计算规范](../../../model-spec.md)，V1.2，§2–4
2. []{#ref-2}**官方参考架构** NVIDIA，[Vera Rubin NVL72 AI Factory: System Hardware](<https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware>)，表 2、计算托盘与设备互联
3. []{#ref-3}**标准资料** UCIe Consortium，[UCIe](<https://www.uciexpress.org/>)，封装内芯粒互联
4. []{#ref-4}**官方文档** NVIDIA，[CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>)，§2.5–2.6、§3.3、§4.3
5. []{#ref-5}**官方文档** NVIDIA，[GPUDirect Storage Overview Guide](<https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>)，Functional Overview
6. []{#ref-6}**标准资料** CXL Consortium，[Compute Express Link](<https://computeexpresslink.org/>)，CXL 设备与一致性内存接口
7. []{#ref-7}**标准资料** UALink Consortium，[UALink 200G 1.0 Specification Overview](<https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/>)，2025
8. []{#ref-8}**标准资料** Ultra Ethernet Consortium，[Ultra Ethernet Specification](<https://ultraethernet.org/>)，规模化 AI/HPC 网络
9. []{#ref-9}**原始论文** Zuo 等，[Serving Large Language Models on Huawei CloudMatrix384](<https://arxiv.org/html/2506.12708#S3.SS2>)，arXiv:2506.12708v3，2025，§3.2、图 2
10. []{#ref-10}**原始论文** An 等，[Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](<https://arxiv.org/html/2408.14158>)，arXiv:2408.14158v2，2024，§III、§VI–VII
11. []{#ref-11}**开源项目** DeepSeek，[3FS](<https://github.com/deepseek-ai/3fs>)，分布式文件系统
12. []{#ref-12}**官方文档** Triton，[Triton Language](<https://triton-lang.org/>)，张量内核编程
13. []{#ref-13}**官方技术文章** PyTorch，[PyTorch 2.x](<https://pytorch.org/get-started/pytorch-2-x/>)，TorchDynamo、AOTAutograd 与 TorchInductor
14. []{#ref-14}**官方文档** PyTorch，[Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>)，图中断、重编译
15. []{#ref-15}**官方文档** LLVM，[MLIR](<https://mlir.llvm.org/>)，多层中间表示基础设施
16. []{#ref-16}**原始论文** Dao 等，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/abs/2205.14135>)，NeurIPS 2022，§3
17. []{#ref-17}**官方文档** NVIDIA，[NCCL Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>)，集合操作语义
18. []{#ref-18}**开源项目** NVIDIA Dynamo，[NVIDIA Inference Xfer Library](<https://github.com/ai-dynamo/nixl>)，缓冲区传输抽象
19. []{#ref-19}**开源项目** DeepSeek，[DeepEP](<https://github.com/deepseek-ai/DeepEP>)，专家并行通信
20. []{#ref-20}**技术文章** Yuzong Chen，[Quantization for LLM: A HW/SW Co-Design Perspective](<https://yc2367.github.io/blog/2026/quant-codesign/>)，2026，§II.3、§III
21. []{#ref-21}**原始论文** DeepSeek-AI，[DeepSeek-V3 Technical Report](<https://arxiv.org/html/2412.19437#S3.SS2>)，arXiv:2412.19437，2024，§3.2.2
22. []{#ref-22}**原始论文** Cheng 等，[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](<https://arxiv.org/abs/2601.07372>)，arXiv:2601.07372，2026
