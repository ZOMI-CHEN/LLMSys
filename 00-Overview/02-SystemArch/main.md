<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 0.2 大模型系统架构 (DONE)

::: {.source-credit}
By ZOMI
:::

同样是让加速器执行一次前向计算，50B Dense 和 500B-A40 MoE 对系统资源的要求差别很大。Dense 层反复使用同一组权重。MoE 层为每个 token 选出少量专家，但不同 token 可能用到不同专家，因此大模型系统仍要为整套专家分配存储。如果目标专家位于另一块加速器，还要把激活传过去。**一个 token 要算多少、整个大模型要存多少、每次计算要移动什么数据，分别决定了对算力、存储容量与互联的要求。** 这三类需求共同决定大模型系统架构如何分层。

## 大模型系统的层次架构 {#sec-system-layers}

本节用一次 Linear + GELU 说明 AI 框架和系统软件如何执行模型中的运算，以及计算、存储和互联分别在哪些步骤发挥作用。

考虑一个不带偏置的线性层，随后接 GELU 激活函数。模型规定先对输入 $X$ 做矩阵乘，再逐元素变换结果。框架据此选择实现。计算前，设备通常需要将所需的权重和激活分块加载到片上存储。如果线性层横跨多个设备，部分结果还要按切分方式交换或归约。模型中相邻的两次张量运算，执行时就可能涉及存储、计算和通信三类资源。

系统软件负责协调计算、存储和通信。如 @fig-system-stack 所示，训练框架或推理引擎组织张量操作，算子库和编译器提供面向设备的实现，运行时管理内存，并根据任务之间的依赖安排执行顺序。通信库负责跨设备交换数据。图中下方的计算、存储和互联资源可以组织成服务器、超节点或集群。服务和 Agent 则通过模型接口调用模型，并把输出交给其他组件或工具。

![大模型系统的逻辑分层与基础硬件资源](images/system-stack.png){#fig-system-stack width=82%}

同一个模型接口可以运行在单台服务器，也可以由一个超节点或集群承载。执行一个线性层时，计算芯片和它周围的硬件决定怎样切分矩阵、片上能保留多少数据，以及哪些中间结果需要发到其他设备。

## AI 芯片与计算架构 {#sec-system-compute}

这一节从 CPU、GPU 和 NPU 的设计取舍讲起，跟踪权重如何进入矩阵计算单元，再看计算裸片、HBM 和加速器模组如何装进服务器。

### CPU、GPU 与 AI 加速器

一台服务器既要接收请求并提交任务，也要执行大量规则的张量运算。CPU、GPU 与以 NPU 为代表的专用 AI 处理器在控制逻辑、并行方式和数据复用上作了不同取舍。GPU 和专用 AI 处理器都可用作 AI 加速器。

| 处理器类别 | 设计侧重 | 大模型系统中的典型职责 |
| --- | --- | --- |
| CPU | 通用指令、分支处理和缓存层次 | 处理数据、运行控制面、提交任务 |
| GPU | 大规模并行线程、向量和矩阵计算 | 执行 GEMM、注意力、归约和自定义内核 |
| NPU、TPU 等专用 AI 处理器 | 面向张量的计算单元、局部缓冲和数据流 | 执行映射到设备的训练或推理计算 |

例如，服务器要检查请求是否超长、选择后端并处理错误。各请求触发的分支可能不同，CPU 的通用指令、分支预测和缓存更适合这类控制工作。接下来要计算 $XW^\top$，输出矩阵中许多元素可以独立求取。GPU 能同时运行大量线程，并用矩阵单元做分块乘加。同一线程组中的线程如果走不同的分支，硬件可能需要分别执行这些分支，降低执行单元的利用率。

如 @fig-compute-architectures 所示，左侧 CPU 用通用控制逻辑配合缓存处理控制任务，中间 GPU 将可编程并行计算单元与专用矩阵单元（Matrix Core）结合。右侧 NPU 的示例突出张量数据流，局部缓冲区（Local Buffer）可以保留输入块，供矩阵阵列反复使用。CPU 也可配备向量单元，GPU 的矩阵单元同样依赖片上数据复用。图中的方块只表示设计侧重。

![CPU、GPU 与 NPU 的控制、并行计算及张量数据流设计示意](images/compute-architectures.png){#fig-compute-architectures}

计算单元的设计会影响数据如何送入阵列、结果在哪里累加，以及后续运算能否直接在片上完成。

### 计算单元、数值精度与芯片封装

在线性层的矩阵乘中，同一块权重可以与多行输入相乘。只要这块权重能留在片上缓冲区，计算簇就可以反复使用它，减少从 HBM 重新读取的次数。矩阵单元执行乘加，寄存器保存操作数和部分和。随后，向量或通用计算单元可以逐元素执行 GELU。如果 GELU 可以直接读取片上的矩阵乘结果，中间张量就可以省去一次写回设备内存和一次读回。

片上 SRAM 离计算单元近，可以用作硬件缓存，也可以用作由计算程序管理的局部缓冲区，具体取决于芯片设计。整个模型通常需要容量更大的高带宽内存（High Bandwidth Memory，HBM）。在 @fig-accelerator-layout 的示意架构中，权重从 HBM 堆栈经内存控制器进入计算裸片，再由片上互联（Network-on-Chip，NoC）送往计算簇。

![AI 加速器的封装级逻辑示意。计算裸片包含计算簇、寄存器、SRAM 和 NoC。HBM 堆栈位于计算裸片之外、封装之内](images/accelerator-layout.png){#fig-accelerator-layout}

**计算裸片（Compute Die）**与 **封装（Package）**是两层物理边界。计算裸片集成计算簇和片上 SRAM，封装还包括独立的 HBM 堆栈，堆栈通过封装内的宽接口连接内存控制器。采用独立 **I/O 裸片（I/O Die）** 的产品还可以将内存控制器、DMA 引擎或对外互联接口放到 I/O 裸片上。实际产品会按设计需要将这些功能分配到不同裸片，或集成在计算裸片上。

具体产品采用的封装布局各有取舍。Rubin GPU 将计算裸片与 HBM4 共同集成 [[2]](#ref-2) [[25]](#ref-25)。CloudMatrix384 使用的昇腾 910 采用两颗计算裸片，通过封装内互联交换数据 [[10]](#ref-10)。在 @fig-package-comparison 中，(a) 可辨认 Rubin 封装上并排布置的计算部分和 HBM，(b) 用放大的展品展示 HBM DRAM 的垂直堆叠，(c) 则画出了昇腾 910 两颗计算裸片之间的连接。

![Rubin GPU 封装、SK hynix HBM4 展示模型与昇腾 910 双裸片结构](images/package-comparison-local.png){#fig-package-comparison}

同一个矩阵乘可以用 BF16 存储输入、用支持低精度乘法的矩阵指令计算、再用较高精度的累加器保存部分和。输入和权重的存储格式、矩阵指令的输入格式、累加精度以及输出格式都可以不同。FP8 和 FP4 通常需要缩放，INT8 和 INT4 的实现还要根据方案处理缩放因子和可能的零点。权重以 INT4 存放，在加载时反量化为 BF16 供内核计算，仍可以减少读取权重的数据量。原生低精度算力则取决于芯片指令是否支持这套数据格式和布局。BF16、FP8 和更低位宽的格式在数值范围和表示精度之间有不同的取舍。选择格式时，还需验证模型输出的精度。

处理器类别说明设备擅长什么，下面几种设计选择说明功能怎样实现、器件怎样集成、计算放在哪里。多种选择可以同时用于一款芯片。采用多个裸片时，还需要规划跨裸片的数据路径与封装的散热条件。

| 架构方向 | 解决的问题 | 实现方式与约束 |
| --- | --- | --- |
| 专用化与 ASIC | 提高目标负载的计算密度或能效 | ASIC 是专用集成电路的实现方式，可围绕特定算子、精度或延迟目标设计 |
| Chiplet | 按功能组织和集成多个裸片 | 采用 UCIe [[3]](#ref-3) 或专有裸片互联，需要安排跨裸片的数据路径 |
| 2.5D / 3D 封装 | 在有限空间内连接计算、I/O 和存储 | 可用 2.5D 连接并排器件，或用垂直互联堆叠裸片。带宽、供电和散热要一并设计 |
| 近存计算 | 减少在处理器与存储之间反复搬运数据 | 把部分操作放到存储附近，适用性取决于数据路径和算子 |
| 存算一体 | 在存储阵列内部完成部分运算 | 阵列支持的运算、数据格式及外围电路决定可用范围 |

### 从芯片到服务器：AI 计算硬件的物理层次 {#sec-physical-hardware-layers}

封装将计算裸片与 HBM 集成在一起。要把封装装进服务器，还需要为它提供供电、信号连接和散热通道。通常会将封装焊到电路板上，再加上稳压与机械固定结构。标准 PCIe 加速卡通过板边连接器插入主板或转接板，并用挡板固定在机箱上。SXM 或 OAM 模组则通过各自的板间连接器接到兼容底板。以 OAM 2.0 为例，电路板约为 102 × 170 毫米，两个板间连接器位于底面 [[26]](#ref-26)。沿 @fig-physical-hardware-layers 的 (a) 和 (b) 看下去，封装先装到电路板上。沿箭头可以看到，模组从底部接计算底板，扩展卡的金手指则插入插槽。

![从芯片封装到数据中心的物理层次示意。各幅以典型布局分别展示安装接口、设备组织与设施连接](images/physical-hardware-layers.png){#fig-physical-hardware-layers}

一台服务器要安装多块高功耗模组时，计算底板（Baseboard）为各模组提供安装位置，并通过板上布线接入设备交换芯片。计算托盘（Tray）可以承载一块或多块电路板，导轨和固定结构使其能够装入或抽出机箱。以 DGX B200 [[9]](#ref-9) 为例，八块 GPU 和 NVSwitch 装在 GPU 托盘，CPU 和 DDR 内存位于主板托盘。底板负责连接器件，托盘是装配和维护的单位。在 @fig-physical-hardware-layers 的 (c) 和 (d) 中，可顺着底板上的 GPU 模组找到机箱中的 GPU 托盘。对照 @fig-physical-equipment-gallery 的 (c) 和 (d)，能分别看到底板上加速器的散热器，以及完整服务器的前面板。

![AI 计算硬件的六种物理尺度。各子图来自不同系统，独立缩放](images/physical-hardware-local.png){#fig-physical-equipment-gallery}

如 @fig-physical-hardware-layers 的 (e) 和 (f) 所示，机柜内可由供电母排、液冷歧管和背板统一连接多个托盘，多个机柜再接入机房的交换网络、配电和冷却水路。机柜规定设备装在哪里、怎样供电和冷却。超节点的边界则由哪些设备接入同一高速互联域决定，可以覆盖一个机柜，也可以跨越多个计算柜和通信柜。扩展到机房时，交换机端口、配电容量和冷却能力都要跟随计算设备增加。更换一个托盘通常只涉及机箱或机柜内的维护，增加一排机柜则需要重新核对机房侧的端口、供电和冷却容量。

矩阵单元只有在数据到达后才能开始计算。存储系统既要让频繁复用的数据靠近计算单元，也要提供足够的容量保存模型权重和运行状态。

## 存储体系与数据移动 {#sec-system-storage}

这一节先看权重、激活和运行状态放在哪一级存储，再跟踪数据怎样在Host内存、加速器、SSD 和网卡之间移动。

### 存储层次与数据放置

矩阵单元每次只消耗当前分块的数据，但服务器必须容纳整套权重和运行状态。从存储器件看，寄存器、SRAM、HBM 或 DDR DRAM、NAND 闪存分别提供不同的容量、访问延迟和带宽。从大模型系统架构看，数据可以放在设备内存、Host内存、本地盘、共享文件系统或对象存储里。下表按访问位置组织。NVMe 是访问存储设备的接口协议，共享文件系统与对象存储是组织和访问数据的服务，两者都可以用 NVMe SSD 作为后端。

| 层次 | 主要特征 | 典型对象 |
| --- | --- | --- |
| 寄存器（Register） | 极小、紧邻执行单元 | 操作数与累加值 |
| SRAM / Cache | 低延迟、高带宽 | Tile、局部张量、热点数据 |
| HBM | 设备侧大容量、高带宽 | 权重、激活、KV 缓存等状态 |
| DDR / LPDDR | Host内存，容量和带宽依平台组织 | Host张量、卸载状态、查表数据 |
| 本地 NVMe SSD | 服务器内持久化 | 数据缓存、模型文件 |
| 分布式存储 | 多存储节点提供容量、吞吐与容错 | 数据集、检查点 |
| 对象／归档存储 | 持久保存，供各类服务通过对象接口访问 | 原始语料、模型版本 |

从检查点加载一块权重时，可以在 @fig-storage-hierarchy 中对照它经过的位置。共享存储保存检查点，服务器可在本地 NVMe SSD 留一份缓存，执行时把权重载入设备 HBM。片上 SRAM 只保留当前要复用的分块，寄存器保存计算单元正在用的操作数与部分和。是否经过本地 SSD 取决于权重是否会重复读取，以及共享存储能否及时提供数据。

![从计算单元旁的寄存器到数据中心持久化存储的访问层次](images/storage-hierarchy.png){#fig-storage-hierarchy width=78%}

安装位置决定了器件与谁交换数据。如 @fig-storage-equipment 所示，(a) 的 HBM 堆栈与计算裸片集成在同一封装内，通过宽接口传输数据。(b) 的 DDR 内存条沿长边有一排触点，通过主板内存插槽连接Host。(c) 的 U.2 NVMe SSD 可以插入匹配的盘位，经背板接入 PCIe。

![HBM4 堆栈、DDR5 内存条与 U.2 NVMe SSD](images/storage-equipment-local.png){#fig-storage-equipment}

参考模型规格 V1.2 [[1]](#ref-1) 给出主干参数量。理想权重容量为 $C_w=Nb_w$，其中 $N$ 为参数数目，BF16 和 FP8 每元素分别按 2 字节和 1 字节计。

| 模型主干 | BF16 理论容量 | FP8 理论容量 |
| --- | ---: | ---: |
| LLMSys-50B Dense | 约 101 GB | 约 50 GB |
| LLMSys-500B-A40 MoE | 约 1,003 GB | 约 501 GB |

假设每块设备可分给主干权重 80 GB，使用未取整的权重容量除以单设备预算，再向上取整。理想均分且权重不复制时，BF16 的 50B Dense 至少需要 2 块设备，500B-A40 MoE 至少需要 13 块；FP8 分别至少需要 1 块和 7 块。这里用的是十进制 GB。实际部署还要检查分片是否可行、公共权重是否复制，以及运行状态、工作区和量化元数据占用多少额外空间。

两个模型各有一套 80B 参数的 N-gram 查表模块。按参考放置方式，主干权重常驻设备 HBM，四张哈希表放在Host DDR。整套表在 BF16 下占约 160 GB，计算时只传被选中的行。因此设备权重容量和Host查表容量需要分别核算。完整配置见[第 0.5 节](../05-Models/section.qmd#sec-reference-system-resources)。

<iframe title="权重精度与驻留容量" src="../03-Execution/labs/execution-lab.html?view=weights" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

### 数据移动路径与访问机制

以Host向 GPU 传输输入为例，CPU 经运行时指定源、目的缓冲区与执行依赖 [[4]](#ref-4)。直接内存访问（Direct Memory Access，DMA）允许硬件搬运数据，CPU 可以继续准备后续工作，无需逐字节复制。设备间 P2P 能在拓扑和权限允许时直接访问对端缓冲区，底层路径可以走 PCIe 或专用互联。跨节点时，RDMA 网卡可对已注册的远端内存发起读写或消息传送。需要访问加速器 HBM 时，还要具备相应设备内存注册、驱动和拓扑支持。@fig-data-paths 上方的双向箭头对应Host内存与加速器内存之间的 PCIe/DMA 传输，右侧连线标出了网卡通过 RDMA 路径访问设备内存的可能性，下方斜虚线则标出受平台支持约束的直接存储访问。

![Host、设备、NVMe 与网卡间的典型数据移动路径。虚线表示受平台支持约束的直接存储路径](images/data-paths.png){#fig-data-paths}

GPUDirect Storage [[5]](#ref-5) 的直接路径可在符合条件时把本地或远端存储的数据送进 GPU 缓冲区，省去Host DRAM 的中转复制。CPU 仍要提交并控制 I/O。直接传输还受 PCIe 拓扑、存储吞吐、地址对齐和访问粒度的约束。图中 SSD 与 NIC/DPU 之间的连线表示一种可能的存储 I/O 路径，能否直接访问取决于平台支持。当整套权重需要分布到多块加速器时，一部分数据移动会变成设备之间的交换。此时，缓冲区位于哪台Host、属于哪个高速互联域，会决定一次传输经过设备链路还是外部网络。

## 高速互联与集群架构 {#sec-system-fabric}

这一节从网卡、交换机与线缆讲起，区分超节点内的 Scale-up 和跨超节点的 Scale-out，再看计算、存储和设施如何支撑大规模集群。

### 互联层次与物理设备

一块权重从 HBM 进入计算单元，与一段激活从设备 A 送到设备 B，走的是不同的链路。即使都叫“设备间通信”，跨Host总线、跨高速交换域、跨机房网络时，寻址方式、数据传输语义和可用带宽也会改变。

| 连接范围 | 代表技术 | 连接对象与主要职责 |
| --- | --- | --- |
| 单个裸片内 | NoC、Crossbar | 连接计算簇、片上存储和控制器 |
| 同封装不同裸片 | UCIe、专有 Die-to-Die | 连接计算裸片、I/O 裸片等组件 |
| Host与设备 | PCIe、CXL | PCIe 承载设备 I/O。CXL 在 PCIe 物理基础上提供设备一致性与内存访问协议 |
| 紧耦合设备域 | NVLink、UALink、UB、Scale-up Ethernet | 连接加速器并支持频繁的数据交换 |
| 跨服务器或超节点 | InfiniBand、RoCE 以太网、Ultra Ethernet | 通过 NIC、交换机与传输协议扩展可连接规模 |

PCIe 和 CXL [[6]](#ref-6) 可以从接口及协议语义理解，Scale-up 和 Scale-out 描述的是大模型系统扩展目标。UALink [[7]](#ref-7) 的规范用于组织紧耦合的设备域。同一互联可同时使用多种接口，例如通过 PCIe 连接 NIC，再由 NIC 接入 Scale-out 网络。InfiniBand 是一套网络体系，RoCE 是以太网上实现 RDMA 的方式，Ultra Ethernet [[8]](#ref-8) 是面向规模化 AI/HPC 的以太网互联规范体系。

Host为跨节点通信准备好数据之后，需要有端点负责收发。网卡（Network Interface Card，NIC）或 InfiniBand Host通道适配器（Host Channel Adapter，HCA）承担这个职责。数据处理器（Data Processing Unit，DPU）还可将部分网络、存储或隔离功能从Host CPU 卸载下来。交换机连接多个端点。端口既可使用符合规格的铜缆，也可插入光模块接光纤。选择时要核对端口形态、速率和传输距离 [[27]](#ref-27)。

沿着 @fig-network-equipment 的跨服务器传输路径看，(a) 的 HCA 负责收发，线缆把网络端点接到 (c) 的交换机。光链路可以用 (d) 这类独立光模块配合光纤，也可以用 (e) 的有源光缆，把两端的光电模块和光纤做成一体。(b) 的 DPU 则用于需要额外卸载处理的场景。

![Host网卡、DPU、交换机、可插拔光模块与连接线缆](images/network-equipment-local.png){#fig-network-equipment}

网卡、线缆和交换机共同构成服务器之间的数据传输路径。如果一组加速器需要频繁交换中间结果，还要看它们能否使用同一套设备级交换网络。

### AI 服务器与超节点 {#sec-server-supernode}

以八路 DGX B200 为例，NVLink 把同一机箱内的八块 B200 GPU 接到两颗 NVSwitch。GPU 和交换芯片在 GPU 托盘上，CPU 和 DIMM 归主板托盘。机箱前部可接触本地数据盘，后部提供网络、电源与管理连接。10U 机箱约高 44 厘米、深 90 厘米，实际部署还要给电源线和网线留出空间 [[9]](#ref-9)。在 @fig-b200-chassis-views 的 (b) 可以找到 GPU 和 NVSwitch，(c) 可辨认主板托盘上的 CPU 与内存插槽，(d) 则能看到这两个托盘从机箱后部维护时的相对位置。

![DGX B200 整机、GPU 托盘、主板托盘与后部模块。NVIDIA 硬件手册](images/b200-chassis-local.png){#fig-b200-chassis-views}

这台服务器的 NVLink 只连接机箱内的 GPU。两块 GPU 在同一机箱内时可以由 NVSwitch 转发；如果目标 GPU 位于另一台 DGX B200，数据就要经网卡和外部交换网络传输。超节点将更多计算托盘接入同一设备互联域，跨托盘交换可以继续使用这套高速互联。

**Vera Rubin NVL72。** 一个机柜用 18 个 1U 计算托盘承载 72 块 Rubin GPU 和 36 颗 Vera CPU，每个计算托盘装 4 块 GPU 和 2 颗 CPU。机柜内的被动铜缆背板把各托盘接到 9 个 1U NVLink 6 交换托盘。跨出这一 NVLink 域的计算流量可由 ConnectX-9 SuperNIC 接入外部网络。机柜内部还布置电源托盘、母排和液冷歧管，为计算和交换托盘集中供电、分配冷却液 [[2]](#ref-2) [[24]](#ref-24)。

**Atlas 900 A3 SuperPoD 与 CloudMatrix384。** Atlas 900 A3 SuperPoD 是实体产品。CloudMatrix384 在论文中指超节点架构，华为也用这个名字指基于该硬件提供的云服务 [[10]](#ref-10) [[11]](#ref-11) [[28]](#ref-28)。论文的 384 个昇腾 NPU、192 颗鲲鹏 CPU 分布在 48 个计算节点，每节点包含 8 个 NPU 和 4 颗 CPU。节点内使用板载 UB 交换芯片，节点经上联接入通信柜内的第二级交换。论文配置包含 12 个计算机柜和 4 个通信机柜。跨超节点的计算网络使用 RoCE，另有独立 VPC 平面承载管理、持久存储及外部服务接入。

@fig-supernode-products 的 (a) 可辨认 NVL72 单柜上的计算托盘和交换托盘，(c) 和 (d) 展示了这两类托盘。(b) 的 Atlas 实物则展示跨柜部署的外观。

![Vera Rubin NVL72 官方机柜与托盘图，以及 Atlas 900 A3 SuperPoD 展出实物](images/supernode-products-local.png){#fig-supernode-products}

比较这两种系统时，机柜界定了哪些设备共用安装、供电和冷却设施，高速域则界定了哪些设备能通过同一套高速互联通信。跨柜系统还要单独维护计算柜到通信柜的光连接。确定各设备属于哪个高速互联域后，就能判断哪些张量可以在域内交换，哪些需要跨域传输。

| 架构维度 | Vera Rubin NVL72 | Atlas 900 A3 SuperPoD / CloudMatrix384 |
| --- | --- | --- |
| 计算资源 | 每托盘 4 GPU、2 CPU，整柜 18 个计算托盘 | 每节点 8 NPU、4 CPU，论文配置 48 个计算节点 |
| 设备互联 | 被动铜缆背板接 9 个 NVLink 6 交换托盘 | 板载 UB 交换和通信机柜中的第二级交换 |
| 高速域边界 | 单机柜 | 跨多个计算柜与通信柜 |
| 域外网络 | ConnectX-9 SuperNIC 接入 Scale-out 网络 | 独立的 RoCE RDMA 平面，另设 VPC 平面 |
| 基础设施与维护 | 计算与交换托盘分开，柜内共用供电与液冷设施 | 按计算柜和通信柜布置设备，额外维护跨柜光链路 |

判断一次张量交换是否跨出超节点，可以沿 @fig-supernode-connections 追踪连接。(a) 中的 GPU 通过 NVLink 交换芯片在同一机柜内互通。(c) 和 (d) 中的 NPU 经计算节点上的第一级 UB 交换接入通信柜的第二级交换，这条路径跨机柜但仍属于同一个 UB 域。(b) 另画出跨超节点的 RDMA 网络和承担管理、存储及服务接入的 VPC 平面。

![Vera Rubin NVL72 的柜内 NVLink 拓扑与 CloudMatrix384 的节点、UB 交换和网络平面](images/supernode-connections-local.png){#fig-supernode-connections}

### Scale-up 与 Scale-out

Scale-up 扩大紧耦合的设备域，Scale-out 把设备域或服务器接入更大的集群。两级网络可采用不同的端点接口、交换协议和拓扑。

| 维度 | Scale-up | Scale-out |
| --- | --- | --- |
| 目标 | 扩大紧耦合设备域，支持设备之间频繁交换张量 | 在服务器和超节点之间扩大连接规模 |
| 拓扑 | 直连、域内交换或分层交换 | Leaf–Spine、多轨等网络拓扑 |
| 通信语义 | 依协议可支持对端内存访问或设备间传输 | 通过网络端点和传输协议收发，也可支持 RDMA |
| 性能关注 | 加速器接入链路带宽、交换跳数、访存或同步延迟 | NIC 吞吐、上联比例、网络割带宽、拥塞与尾延迟 |
| 代表技术 | NVLink、UALink、UB、面向 Scale-up 的以太网方案 | InfiniBand、RoCE、Ultra Ethernet |

以 MoE 专家的激活为例，源设备和目标设备同属一个高速域时，激活可以沿 @fig-fabric-tiers 底部超节点内的 Scale-up 互联送达。如果目标专家位于另一组叶交换机下的超节点，激活先经网卡进入本地叶交换机，再经上方脊网络转到对端叶交换机。只有发往域外专家的激活才需要经过外部网络。

![超节点 Scale-up 互联与集群 Scale-out 网络拓扑](images/fabric-tiers.png){#fig-fabric-tiers}

即使域内链路很快，如果跨域流量集中在同一组叶交换机的上联端口，跨域传输也会受这组端口限制。并行任务怎样组织设备见[第 0.3 节「大模型计算范式」](../03-Execution/section.qmd)，割带宽和通信时间见[第 0.4 节「大模型性能建模」](../04-Performance/section.qmd#sec-performance-network)。

<iframe src="../05-Models/labs/architecture-lab.html?experiment=traffic" title="参考模型结构变化与跨域流量" style="width:100%;height:600px;border:0;display:block" loading="lazy"></iframe>

### 千卡与万卡集群架构

一批训练任务开始前，服务器要从存储系统读入训练数据或模型权重。计算过程中，加速器之间还要交换张量。大集群通常会对计算、存储和管理流量分别规划。可以用独立网络物理隔离，也可以在共享设备上用队列、带宽配置和访问控制降低干扰。管理节点还要发现资源、调度任务并监测故障。Fire-Flyer AI-HPC [[12]](#ref-12) 把计算、存储网络和作业协调作为同一套系统设计，开源 3FS [[13]](#ref-13) 展示了其中的分布式文件系统设计。

沿 @fig-cluster-infrastructure 中的两条网络看，计算机柜之间经上方的计算网络交换张量，读取训练集或写入检查点时则使用下方的存储网络访问存储节点。管理系统负责调度和监测这两类资源，机房设施为它们提供电力和冷却。

![大规模集群中的计算、存储、管理、供电与冷却](images/cluster-infrastructure.png){#fig-cluster-infrastructure width=86%}

服务器增加时，机房供电和排热也要随之扩容。以 @fig-cooling-equipment 为例，(a) 中托盘里的冷板把芯片热量传给冷却液。回液由 (b) 的机柜歧管汇集，该分图也能辨认出为各托盘供电的母排。(c) 的冷却液分配单元（Coolant Distribution Unit，CDU）维持设备侧流量与压力。采用液对液 CDU 时，热量经内部换热器传到设施侧，由 (d) 这类机房管路送往后续冷却设备 [[24]](#ref-24) [[29]](#ref-29)。电力和冷却的可用容量都会影响还可以安装多少计算和交换设备。

![冷板与托盘、机柜供电与歧管、CDU 及机房设施侧液冷管路](images/cooling-infrastructure-local.png){#fig-cooling-equipment}

这些硬件为多块加速器协作提供了路径。一次实际的模型调用还要明确在哪个设备分配内存、什么时刻启动矩阵乘、何时才可传送结果，以及哪些设备要一起参加归约。系统软件负责按这些条件安排执行。

## 大模型系统软件栈 {#sec-system-software}

回到前面的线性层。PyTorch 程序描述的是把输入与权重做矩阵乘，再对结果逐元素应用 GELU。设备需要的是具体计算程序、输入和输出缓冲区及执行顺序。这一节沿着这段程序比较直接执行与图编译，再看运行时、驱动和通信库怎样让计算按依赖关系在设备上完成。

### AI 编译器与算子库

**算子（Operator）**定义一次张量操作，例如线性层或 GELU。**计算内核（Kernel）**是 GPU、NPU 等加速器实际执行的程序，例如一段执行分块矩阵乘的代码。操作系统内核负责管理系统资源，这里的 Kernel 则完成特定的设备计算。同一个算子可以由不同计算内核实现，也可以调用一组程序完成。

~~~python
import torch
import torch.nn.functional as F


def forward(x, weight):
    return F.gelu(F.linear(x, weight))


compiled_forward = torch.compile(forward)
~~~

这里的权重按 PyTorch 的约定排成「输出特征数 × 输入特征数」。表达式为 $Z=\operatorname{GELU}(XW^\top)$，省略了偏置。沿 @fig-software-stack 的左支运行 Eager 版本时，框架依次调用线性层和 GELU 的算子实现。框架按设备和输入选择实现的过程常称为算子分派。矩阵乘可由已调优的库来做，GELU 也可使用已有的逐元素计算程序。

图的右支是编译路径。编译器把能捕获的运算连成图，一起分析线性层与 GELU 的依赖 [[14]](#ref-14)。例如，后端可以保留库里的矩阵乘，再生成一个程序完成 GELU。如果目标库或生成的程序支持在矩阵乘的输出阶段完成 GELU，GELU 就可以直接处理矩阵乘结果，减少中间张量的读写。具体是否采用这种实现，由后端、输入形状、类型和布局共同决定。

![Linear + GELU 的直接执行和编译执行路径](images/software-stack.png){#fig-software-stack}

图中两支路径汇合到运行时和驱动，由它们安排内存和执行队列，再交给底部的 GPU 或 NPU 执行。使用算子库时，库会根据设备、数据类型、张量形状和布局选择适用的实现。手写的 CUDA、Triton 或 Ascend C 程序也可以封装成框架算子，供直接执行或编译后的程序调用。

| 路径 | 做什么 | 怎样与其他路径配合 |
| --- | --- | --- |
| Eager Execution | 框架随程序执行依次调用算子实现 | 可进入已有库或注册的自定义算子 |
| Graph Compilation | 捕获可分析的图，进行融合、布局变换和代码生成 | 编译产物可以混用新生成的内核和已有库调用 |
| Kernel Programming | 用 Triton [[15]](#ref-15)、CUDA C++ 或 Ascend C 编写计算内核 | 可注册为框架算子，也可供编译后的程序调用 |
| Library Dispatch | 按设备、形状、类型和布局选择已调优的库实现 | Eager 路径与编译路径均可使用 |

对这个例子，PyTorch 的 TorchDynamo 可以捕获两项运算及其依赖，TorchInductor 再安排库调用或生成代码。输入条件变化可能触发重编译，遇到无法捕获的 Python 操作也可能出现图中断。编译器用中间表示（Intermediate Representation，IR）描述程序。较高层表示矩阵乘和 GELU 的输入、形状与依赖。接近硬件的表示可以继续描述矩阵分块、循环和内存布局，供后端选择库调用或生成内核。训练还涉及反向图的捕获，后端的中间表示基础设施也各不相同，例如 MLIR 提供构建多层中间表示的能力 [[16]](#ref-16)。

算子库为常见张量运算提供针对目标平台优化的实现。即便两个内核做同一个矩阵乘，输入布局、分块大小、访存合并程度和可用矩阵指令也会决定它们在哪种形状上更快。固定形状的大型 GEMM、各专家处理的 token 数不同的小型 GEMM，以及需要在线归约的注意力算子，各有不同的优化重点。

| 类型 | 代表实现 | 主要职责 |
| --- | --- | --- |
| 基础数学 | cuBLAS、hipBLAS | 矩阵与向量计算 |
| 深度学习算子 | cuDNN、MIOpen、CANN 算子库 | 归一化等深度学习操作 |
| Attention | FlashAttention [[17]](#ref-17)、FlashInfer | 针对注意力形状、布局和缓存组织优化 |
| 低精度矩阵乘 | FP8／FP4 GEMM、DeepGEMM | 低精度输入、缩放与累加 |
| MoE 专家计算 | Grouped GEMM、Fused MoE | 批量安排多个专家矩阵乘以及相关的数据整理 |

### 运行时与驱动

矩阵乘与 GELU 的执行需要设备上已分配的输入和输出空间，也要遵守两项运算的先后关系。设备运行时负责选择设备、管理内存，并将数据复制与计算任务加入设备的执行队列。以 CUDA 为例，流（Stream）是按序安排任务的队列。一条流可以先复制输入，再执行矩阵乘，随后执行 GELU。

如果复制和矩阵乘分别在两条流中提交，程序需要用事件（Event）表达依赖。复制后的事件标记输入已可用，计算流等待这个事件后才读取相应缓冲区。调用非阻塞复制可以让 CPU 提前继续工作，Host要读取结果时，仍需确认相关任务已完成。

驱动负责与操作系统及设备交互，例如建立进程可用的设备上下文和地址映射，并将任务交给硬件处理。运行时为框架提供内存、队列及同步接口，驱动落实这些操作所需的底层映射与设备管理。此时两项计算都发生在一块设备上。如果矩阵乘被拆分到多块设备，每块设备只持有局部结果，运行时还需要借助通信库组织设备之间的协作。

### 集合通信与数据传输

假设按输入特征拆分线性层，两个设备各自计算同一输出张量的一份部分和。GELU 要作用于完整的线性层输出，因此需要先对两份部分和逐元素求和。若两个设备都要继续执行 GELU，可以用 AllReduce 让两者都得到完整的求和结果。集合通信规定一组参与者怎样组合输入并取得输出。每个参与者在通信组内有一个逻辑编号，称为 rank。在常见的一进程一 GPU 配置中，可以用 rank 0 和 rank 1 指代下文的两块设备。rank 编号本身不说明设备之间的物理连接。

| 操作 | 数据怎样变化 |
| --- | --- |
| AllReduce | 各 rank 对应元素归约，每个 rank 得到完整结果 |
| AllGather | 各 rank 提供一片数据，每个 rank 得到全部分片 |
| ReduceScatter | 先归约对应元素，再把结果分片交给各 rank |
| All-to-All | 每个 rank 按目的 rank 拆分发送，各 rank 收到发给自己的数据 |
| P2P | 直接描述一对端点间的发送或接收 |

例如设备 0 持有 [1, 2]，设备 1 持有 [10, 20]。求和 AllReduce 让两个设备都拿到 [11, 22]。ReduceScatter 也先求和，再分别交付 [11] 和 [22]。AllGather 则让两台设备都得到拼接结果 [1, 2, 10, 20]。如果做 All-to-All，约定每个向量的第一项发给设备 0、第二项发给设备 1，那么设备 0 收到 [1, 10]，设备 1 收到 [2, 20]。同一个求和例子可沿 @fig-communication-stack 自上而下理解。框架通过分布式接口请求 AllReduce，集合通信库组织分块与归约，再根据设备的位置选用传输路径。同域 GPU 可以走底部的 NVLink，跨Host时也可以由网卡经支持 RDMA 的网络传输。

![从分布式通信接口、集合通信库到传输机制与物理互联的映射](images/communication-stack.png){#fig-communication-stack width=80%}

同样的数据传输机制也可用于复制缓冲区，或支持特定模型的数据交换。NCCL、RCCL、HCCL 处理通用集合通信。RDMA 让网卡直接访问已注册的远端内存，NIXL 为不同资源上的缓冲区提供传输接口，DeepEP 则把 MoE 专家交换中变长的 token 批次组织起来。

| 技术 | 核心定位 | 典型职责 |
| --- | --- | --- |
| NCCL [[18]](#ref-18) / RCCL / HCCL | 集合通信与设备间通信接口 | 组织一组设备的归约、拼接、分片和收发 |
| RDMA | 网络数据传输机制 | 由网卡在已注册内存之间传输，减少远端 CPU 的数据面参与 |
| NIXL [[19]](#ref-19) | 跨资源的缓冲区传输抽象 | 搬运缓冲区，例如服务组件之间的状态迁移 |
| DeepEP [[20]](#ref-20) | MoE 专家并行的数据交换库 | 按专家分发变长 token 批次，并将结果送回来源侧 |

以两台Host分别持有一片模型状态为例，如果下一个阶段只需要把片段搬到新的缓冲区，提交缓冲区传输即可，这类操作可以使用 NIXL。如果两台设备必须各拿到完整的一组分片，接口才需要描述 AllGather 的参与者和结果。如果输入来自 MoE 的路由，目的地与每个专家收到的 token 数随输入变化，DeepEP 提供面向这种分发与汇合的实现。这些接口可以共用 RDMA 等传输机制，但各自规定的数据移动和结果组织方式不同。

一套软件生态要让框架识别设备后端、让后端找到合适的内核，并提供运行时和通信服务。以 Linear + GELU 为例，矩阵乘和逐元素操作可以由不同的库或内核提供，再由同一设备运行时处理提交与依赖。

| 软件层 | NVIDIA 生态 | AMD 生态 | 昇腾生态 |
| --- | --- | --- | --- |
| 代表框架 | PyTorch | PyTorch | PyTorch / MindSpore |
| 加速计算软件体系 | CUDA 平台 | ROCm 平台 | CANN 软件体系 |
| 计算内核编程 | CUDA C++、Triton | HIP C++、Triton | Ascend C |
| 算子库 | cuBLAS、cuDNN | hipBLAS、MIOpen | CANN 算子库 |
| 集合通信 | NCCL | RCCL | HCCL |
| 运行时接口 | CUDA Runtime | HIP Runtime | AscendCL |
| 加速设备 | GPU | GPU | NPU |

要判断一套软件生态对模型的实际支持程度，需要检查它是否支持目标模型所用的算子、张量形状和数据类型。低精度内核、运行时、框架后端和通信能力共同决定能否有效使用芯片。训练通常更关注反向算子、跨设备归约和持续的数据读写，服务更关注动态请求、设备状态驻留与响应时延。当模型开始采用更低位宽、将专家分布到不同设备，或在主干之外引入大规模查表，硬件和软件也要适应随之改变的数据位置、格式和路径。

## 软硬件协同设计 {#sec-system-codesign}

低精度改变数据格式，MoE 改变张量的去向，Embedding 查表改变存储需求。下面用这三个例子说明模型设计怎样影响芯片、互联和系统软件。

**低精度计算。** 权重采用较低位宽后，计算程序和硬件要一致地解释低位宽数值及其缩放因子。沿 @fig-low-precision-stack 从左到右，模型先确定 FP8 或 FP4 的数值格式和缩放方式，编译器据此安排数值与缩放因子的存储布局，再选择相应的低精度 GEMM 内核。右侧的矩阵单元负责执行硬件支持的乘加，并按所需精度累加。

![从模型数值精度到矩阵单元的低精度协同](images/low-precision-stack.png){#fig-low-precision-stack}

计算时可以用原生低精度矩阵指令直接读取低精度权重，也可以先在内核中解码再用较高精度计算。前者需要指令和布局支持，后者仍可减少权重存储。Chen 的量化文章 [[21]](#ref-21) 给出了块缩放格式和硬件运算的例子。矩阵形状与数据复用对性能的影响见[第 0.4 节的 GEMM 算例](../04-Performance/section.qmd#sec-performance-ffn-intensity)。

**MoE 与高速互联。** 专家权重存放在哪块设备上，决定了专家在哪里计算，以及激活需要发往哪里。如 @fig-moe-system-mapping 所示，左列的路由器（Router）为每个 token 选择目标专家，运行时据此安排变长缓冲区。中列的算子库用 Grouped GEMM 组织多个专家的矩阵乘，各专家的输入行数由它们收到的 token 数决定。右列的通信库负责将激活发往目标专家，再把结果送回并汇合。

![MoE 的动态路由、专家计算和专家数据交换对应的软硬件资源](images/moe-system-mapping.png){#fig-moe-system-mapping}

系统需要在可用的设备内存中为所有专家存放权重。路由选中远端专家时，右列的 Dispatch 和 Combine 会产生跨设备的数据交换。若目标设备与源设备同域，可以使用图中的 Scale-up 互联。如果跨域，就需要使用更外层的网络。DeepSeek-V3 的跨节点 All-to-All [[22]](#ref-22) 展示了路由与通信实现怎样联合设计。路由宽度、专家覆盖和跨域流量的定量对照见[第 0.5 节](../05-Models/section.qmd#sec-reference-routing-sensitivity)。

**Embedding 与异构存储。** 条件查表 [[23]](#ref-23) 让模型从大表中按地址取少数行。表的行数可以增加，而每次送到设备的数据形状保持原样。这样一来，系统既要找地方容纳整张表，也要保证小块数据能在使用前送达。

HBM 适合放经常访问的行，DDR 可以为整表提供Host侧容量。支持 CXL 扩展内存的平台还能扩充Host侧容量，加速器能否访问这部分内存，取决于 CXL 设备的接入方式及平台支持的数据路径。若反复跨链路传送候选数据，近存过滤或查找可以把一部分工作留在数据附近。行数、行宽与实际传输量的关系见[第 0.5 节「条件记忆与运行状态」](../05-Models/section.qmd#sec-reference-ngram-sensitivity)。

## 总结与思考 {.unnumbered}

回到开篇的 Dense 和 MoE，用三个问题可以检查模型与大模型系统架构是否匹配。面对新的模型结构，先看数据放在哪一层，哪些操作能在同一设备上完成，哪些结果必须通过互联交换。芯片、存储和互联决定可用的资源与数据路径，编译器、算子库、运行时和通信库让上层框架能够使用这些资源。

如果一个超节点能放下全部专家，为什么部署时还要确认哪些专家位于同一高速互联域？如果表能放到Host内存，为什么仍要检查设备怎样拿到查表结果？

## 参考与引用 {.unnumbered}

以下资料支撑本节的模型配置、硬件规格和软件实现，硬件配图另附来源与许可记录。

1. []{#ref-1}**模型规范** LLMSys，[参考模型与计算规范](../../model-spec.md)，V1.2
2. []{#ref-2}**官方参考架构** NVIDIA，[Vera Rubin NVL72 AI Factory: System Hardware](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware)
3. []{#ref-3}**标准资料** UCIe Consortium，[UCIe](https://www.uciexpress.org/)
4. []{#ref-4}**官方文档** NVIDIA，[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
5. []{#ref-5}**官方文档** NVIDIA，[GPUDirect Storage Overview Guide](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)
6. []{#ref-6}**标准资料** CXL Consortium，[Compute Express Link](https://computeexpresslink.org/)
7. []{#ref-7}**标准资料** UALink Consortium，[UALink™ 200G 1.0 Specification Overview](https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/)，2025
8. []{#ref-8}**标准资料** Ultra Ethernet Consortium，[Ultra Ethernet Specification](https://ultraethernet.org/)
9. []{#ref-9}**官方手册** NVIDIA，[Introduction to NVIDIA DGX B200 Systems](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)
10. []{#ref-10}**系统报告** Zuo 等，[Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/html/2506.12708v3#S3.SS2)，arXiv:2506.12708v3
11. []{#ref-11}**官方产品资料** 华为，[Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)
12. []{#ref-12}**原始论文** An 等，[Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://arxiv.org/html/2408.14158)，arXiv:2408.14158v2，2024
13. []{#ref-13}**开源项目** DeepSeek，[3FS](https://github.com/deepseek-ai/3fs)
14. []{#ref-14}**官方文档** PyTorch，[Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
15. []{#ref-15}**官方文档** Triton，[Triton Language](https://triton-lang.org/)
16. []{#ref-16}**官方文档** LLVM，[MLIR](https://mlir.llvm.org/)
17. []{#ref-17}**原始论文** Dao 等，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)，NeurIPS 2022
18. []{#ref-18}**官方文档** NVIDIA，[NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
19. []{#ref-19}**开源项目** NVIDIA Dynamo，[NVIDIA Inference Xfer Library](https://github.com/ai-dynamo/nixl)
20. []{#ref-20}**开源项目** DeepSeek，[DeepEP](https://github.com/deepseek-ai/DeepEP)
21. []{#ref-21}**技术文章** Yuzong Chen，[Quantization for LLM: A HW/SW Co-Design Perspective](https://yc2367.github.io/blog/2026/quant-codesign/)，2026
22. []{#ref-22}**原始论文** DeepSeek-AI，[DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437#S3.SS2)，arXiv:2412.19437，2024
23. []{#ref-23}**原始论文** Cheng 等，[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)，arXiv:2601.07372，2026
24. []{#ref-24}**官方手册** NVIDIA，[DGX Vera Rubin NVL72 Hardware](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)
25. []{#ref-25}**官方产品资料** [Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)、[SK hynix HBM4](https://product.skhynix.com/products/dram/hbm/hbm4.go)、[AMD Instinct MI300](https://www.amd.com/en/blogs/2023/introducing-the-amd-instinct-mi300-series-acceler.html)
26. []{#ref-26}**开放规范** OCP，[OAM Base Specification R2.0](https://www.opencompute.org/documents/oai-oam-base-specification-r2-0-v1-0-20230919-pdf/)
27. []{#ref-27}**官方参考架构** NVIDIA，[HGX AI Factory Networking Hardware](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/networking-hardware)、[NVIDIA Quantum-X800 InfiniBand Platform](https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/)
28. []{#ref-28}**厂商发布** 华为，[Groundbreaking SuperPoD Interconnect: Leading a New Paradigm for AI Infrastructure - Huawei](https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech)
29. []{#ref-29}**工程资料** Meta，[Closed-Loop Cooling Explained: The Plumbing Behind Meta's AI](https://about.fb.com/news/2026/08/closed-loop-cooling-explained-the-plumbing-behind-metas-ai/)
