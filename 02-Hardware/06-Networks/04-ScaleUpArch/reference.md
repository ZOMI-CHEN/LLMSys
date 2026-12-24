<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.4 Scale-Up 互联原理

- **缺乏贯穿全文的硬件主线。** Load/Store、Atomic、DMA、Memory Mapping、Credit Flow Control 目前更像是知识点罗列，没有围绕一次完整的跨芯片数据访问展开。
- **Scale-Up 的核心价值没有突出。** 除了降低通信延迟、提高通信带宽，还应该讲清楚为什么大模型需要将多颗 AI 芯片组织成一个紧耦合的计算域。
- **参考资料有所偏离。** 当前 NCCL、跨数据中心通信、Fire-Flyer AI-HPC 等资料偏向集合通信软件和 Scale-Out 系统，缺少 Scale-Up 控制器、内存事务、交换芯片及物理拓扑的一手资料。
- **与后面 6.5、6.6 的技术边界需要进一步明确。** 6.4 应当讲共性原理，而不是提前展开 NVLink、UALink、UB、SUE、OISA 的协议细节。
- **缺少模型结构与物理互联结构的对应关系。** Dense 的 TP、MoE 的 EP、多模态及视频模型的序列并行，究竟对 Scale-Up 提出了哪些不同要求，需要通过结构图和实验回答。

我的建议是：**将 6.4 写成 Scale-Up 互联的硬件体系结构基础，而不是 Scale-Up 协议的技术百科。**

让读者从 AI 芯片出发，理解数据如何跨越芯片、板卡、节点乃至机柜，以及为什么不同的模型并行方式对互联架构提出了不同要求。

## **二、本节的定位与技术主线**

结合前后章节，建议明确以下分工：

| 章节                    | 核心问题                           |
| --------------------- | ------------------------------ |
| 6.1 大模型网络通信建模         | 大模型需要传输什么数据                    |
| 6.2 物理层与高速互联          | 比特如何经过物理链路传输                   |
| 6.3 PCIe 与 CXL 互联架构   | 通用设备互联与内存访问                    |
| **6.4 Scale-Up 互联原理** | **多颗 AI 芯片如何组成紧耦合计算域**         |
| 6.5 NVLink 与 NVSwitch | NVIDIA 专用 Scale-Up 的工程实现       |
| 6.6 新型 Scale-Up 互联架构  | UALink、SUE、UB、OISA 等技术路线的实现与比较 |

6.4 的主线建议采用下面这张图。

建议作为 6.4 的开篇技术主线图：从模型并行、访问语义一直延伸到物理互联及系统性能。

全文最终需要回答六个问题：

1. 为什么仅依靠 PCIe 和传统 Scale-Out 网络难以满足某些大模型通信需求？
2. 一颗芯片如何直接访问另一颗芯片上的内存？
3. 跨芯片的读、写和原子操作如何通过硬件完成？
4. 多颗芯片如何通过直连、环、网格及交换网络形成计算域？
5. 为什么单芯片互联带宽很高，不代表整个计算域的通信性能就高？
6. Dense、MoE、Diffusion 等模型分别适合什么样的 Scale-Up 拓扑与规模？

## **三、建议修改后的完整目录**

建议保留五个一级小节，不要把每个互联术语都拆成一个独立小节。

**6.4 Scale-Up 互联原理**

**1. Scale-Up 紧耦合计算域**

- 1.1 从单芯片到多芯片计算域
- 1.2 Scale-Up 与 Scale-Out 的体系结构差异

**2. 跨芯片内存访问与数据通路**

- 2.1 地址映射与远端内存访问
- 2.2 Load/Store、Atomic 与 DMA
- 2.3 内存序、一致性与同步

**3. 互联控制器与事务传输**

- 3.1 事务、传输、链路与物理层
- 3.2 信用流控、拥塞与可靠传输
- 3.3 互联带宽与访问时延建模（实验一）

**4. Scale-Up 拓扑与交换架构**

- 4.1 直连、Ring、Mesh 与 Torus
- 4.2 Switch Fabric 与 Multi-plane
- 4.3 二分带宽、链路竞争与故障域

**5. 大模型通信与 Scale-Up 扩展效率**

- 5.1 Dense 模型的张量并行
- 5.2 MoE 模型的专家并行
- 5.3 多模态、Diffusion 与视频模型
- 5.4 模型并行规模与互联性能分析（实验二）

不建议再单独设立一个实验章节。两个实验分别融入第 3 节和第 5 节，使实验成为前面硬件原理的验证手段。

# **四、各小节的详细写作规划**

## **1. Scale-Up 紧耦合计算域**

### **1.1 从单芯片到多芯片计算域**

这一部分不要从 Scale-Up 的标准定义开始，而是从第五章已经讲过的 AI 芯片硬件架构自然过渡。

一颗 AI 芯片内部，计算单元可以通过片上互联访问本地 SRAM 和 HBM。但当模型的参数容量、计算量或中间状态超出单芯片的承载能力时，必须引入其他芯片的计算和存储资源。

这时就出现了三个问题：

- 如何使用远端芯片的计算能力？
- 如何访问或搬运远端芯片的内存数据？
- 如何减小跨芯片通信带来的计算流水线停顿？

[硬件尺度图](images/scale-up.png)从机柜级计算域放大到计算托盘和 GPU A，沿 NoC、端点控制器和 PHY 找到片外链路。[产品组图](images/domain.png)对照 MI300X、HGX H100、DGX GB200。机柜正视图中每柜的 10 + 8 个计算托盘和 9 个交换托盘分别计数。

需要强调一点：Scale-Up 并不是简单地让多颗芯片变成一颗拥有统一缓存和内存的虚拟芯片。其内存访问能力、地址空间和一致性范围取决于具体的硬件及协议实现。

### **1.2 Scale-Up 与 Scale-Out 的体系结构差异**

建议集中讲五个维度：

- **访问语义：** 内存事务与消息传递。
- **访问粒度：** 细粒度的远端访问与大块数据搬运。
- **控制路径：** AI 计算单元、DMA、互联控制器与 NIC 的关系。
- **拓扑范围：** 板内、节点内、跨节点、跨机柜。
- **系统边界：** 地址访问域、通信域、同步域和故障域。

这里尤其需要避免一种常见但不准确的定义：

> 节点内就是 Scale-Up，节点间就是 Scale-Out。

随着机柜级互联的发展，Scale-Up 已经能够跨越传统服务器的物理边界。反过来，PCIe 也可以承担一定规模的 Scale-Up 通信；Scale-Out 的 RDMA 同样支持远端内存访问。

因此应该从**访问语义、性能特征及紧耦合计算域的组织方式**综合判断，而不是仅根据物理距离或协议名称判断。

[DGX H100/H200 官方拓扑](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#dgx-h100-200-system-topology) 可沿 GPU 0 同时追踪域内 NVLink 交换路径、经 PCIe 接入的后端计算网络和独立的存储管理网络。把[托盘和后面板](images/dgx-h100-tray.png)与[官方整机拓扑](images/dgx-h100-topology.png)对照，用指南表 6 将 GPU 0、7 分别定位到 OSFP4P2、OSFP1P1。

## **2. 跨芯片内存访问与数据通路**

**这一节应该是全文技术深度的重点之一。**

第五章已经讲解了芯片内部的计算与存储结构，这里应该把计算单元至存储单元的数据通路进一步延伸到另一颗芯片。

### **2.1 地址映射与远端内存访问**

建议以两颗配备 HBM 的 AI 芯片为例，完整展示三种访问路径：

[双端点读写路径](images/path.png)中 A 保留 Tag，B 发回读数据。在逐跳链路流控示例中，A 和交换芯片分别向上一跳返还响应通道信用。实际芯片的地址转换位置、缓存及控制器组织会有所不同。

正文沿着这张图讲清楚：

1. 计算单元产生地址。
2. 硬件及软件建立的映射关系确定访问目标。
3. 本地地址进入本地存储系统，远端请求进入互联控制路径。
4. 互联控制器生成对应的事务。
5. 数据通过 PHY、物理链路及可选交换芯片传输。
6. 远端控制器将请求送入目标存储系统。
7. 读请求产生返回数据；写请求和原子操作则根据协议具有各自的完成语义。

**重点是区分：**

- 统一虚拟地址空间。
- 远端内存可访问性。
- 物理内存的分布。
- 硬件缓存一致性。

这四件事情不能混为一谈。

### **2.2 Load/Store、Atomic 与 DMA**

建议使用同一个双芯片案例，绘制四种操作的时序图。

图 3：四类远端操作的逻辑事务。DMA 是事务的批量发起与搬运机制，不是与 Read/Write 同层次的基本内存操作。

应当重点讲清楚它们的适用场景：

| 机制         | 典型用途                      |
| ---------- | ------------------------- |
| Load/Store | 细粒度远端数据访问                 |
| Atomic     | 计数器、同步标志、原子更新             |
| DMA        | 大块 Tensor、激活值、KV Cache 搬运 |
| 消息传递       | 显式组织数据交换和通信任务             |

P2P、DMA、远端 Load/Store 之间不是互相排斥的关系。P2P 描述端点之间的访问关系，DMA 描述搬运机制，Load/Store 描述访问语义。

### **2.3 内存序、一致性与同步**

不需要把这一部分写成计算机体系结构教材中的缓存一致性专章，但一定要区分：

- **Memory Ordering：** 多次操作以什么顺序被观察到。
- **Memory Consistency：** 系统对不同执行主体观察内存操作的顺序有哪些保证。
- **Cache Coherence：** 多个缓存中的同一内存位置如何维持一致的视图。
- **Atomicity：** 对指定内存位置的特定操作是否具有不可分割的语义。
- **Completion 与 Visibility：** 操作完成和结果对目标执行主体可见是否等价。

建议使用 MoE 中的远端 Token Buffer 举例：

芯片 A 先将 Token 数据写入芯片 B，然后更新 Ready Flag，芯片 B 观察到标志后开始专家计算。

如果没有正确的顺序或同步保证，芯片 B 可能先看到 Ready Flag，却没有看到完整的 Token 数据。

**缺少顺序保证**

**正确的同步语义**

图 4：生产者—消费者通信中的数据可见性与同步。具体所需的 Fence、完成等待和 Acquire/Release 操作应由对应协议的内存模型决定。

例如，UALink 1.0 支持直接读、写、原子访问，但其官方介绍强调的是软件维护的一致性，并非整个计算域天然具有全局硬件缓存一致性。

[image](https://www.google.com/s2/favicons?domain=https://ualinkconsortium.org\&sz=32)

UALink Consortium+1



这个例子足以说明为什么访问语义、保序和缓存一致性需要分别讨论，不需要在这里深入展开 MESI、MOESI 的状态机。

## **3. 互联控制器与事务传输**

这是本节另一个需要深入的硬件知识点。建议避免从 TCP/IP 或 OSI 七层模型出发，而是直接讲解加速器之间的互联控制器。

### **3.1 事务、传输、链路与物理层**

图 5：Scale-Up 控制器的抽象协议栈。不同标准的分层名称和功能边界并不完全相同。

[端点微架构](images/stack.png) 以读请求和响应为例，区分 Tag 表读槽 $Q$、信用窗口 $W$ 与逐跳重放记录的释放条件。[通道图](images/channels.png) 对读 UALink 白皮书图 7 和规范图 5-7、表 5-26，分别核对请求与响应的命令和数据信用。

正文需要围绕一次 Memory Write 解释：

- 目标地址与操作类型如何编码。
- Tensor 如何拆分成 Packet 或 Flit。
- 事务标识及请求、响应如何匹配。
- 接收缓冲区如何分配。
- 物理传输出现错误时由哪一层处理。
- 多条链路如何并行承载流量。

[UALink 白皮书图 7](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL_UPDATED.pdf#page=7) 展示 Originator、Completer、Request、Read Response/Data、Write Response 与收发 TL Flit。

这里可以引用 UALink 的真实架构图作为共性原理的实例，但不需要提前详细讲解其包格式、具体字段和完整协议状态机，这些留给 6.6。

### **3.2 信用流控、拥塞与可靠传输**

Credit-based Flow Control 建议作为重点讲解，而不是简单给出定义。

它实际上解决的是：

> 发送端如何知道远端缓冲区仍然有足够的空间，避免持续发送数据导致接收端缓冲区溢出？

### **Credit 流控示意**

发送一个 Flit释放一个缓冲区

剩余 5 个 Credit，简化模型中最多还可以发送 5 个 Flit。

进一步从硬件角度讲清楚：

- Credit 如何初始化、消耗和返还。
- Credit 往返时间如何限制链路利用率。
- 为什么需要多个 Virtual Channel。
- Head-of-Line Blocking 如何产生。
- 拥塞如何通过 Backpressure 向上游传播。
- 链路级重传与端到端事务完成的区别。
- 为什么仅有 Credit 流控并不能自动保证无死锁。

[UALink 规范图 5-7 与表 5-26](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink200_Specification_v1.0_Evaluation_Copy.pdf#page=126) 展示 FC 字段与四类通道授信。一个数据信用预留 64 B。© 2024–2025 ULTRA ACCELERATOR LINK CONSORTIUM, INC. ALL RIGHTS RESERVED.

### **3.3 互联带宽与访问时延建模**

建议在这里建立全文统一的数学模型，而不是到最后实验才引入数学公式。

#### **有效带宽**

\\[ B\_{\mathrm{eff}} =B\_{\mathrm{raw}} \cdot\eta\_{\mathrm{phy}} \cdot\eta\_{\mathrm{protocol}} \cdot\eta\_{\mathrm{util}} \\]

其中分别考虑物理层编码开销、协议开销和链路实际利用率。这里的原始带宽必须统一为单向带宽，避免厂商双向聚合带宽的统计口径干扰比较。

#### **远端访问时延**

对于一个简化的远端读事务：

\\[ T\_{\mathrm{read}} = T\_{\mathrm{issue}} +T\_{\mathrm{req}} +T\_{\mathrm{mem}} +T\_{\mathrm{rsp}} \\]

进一步考虑链路中的传输、传播、交换及排队：

\\[ T\_{\mathrm{path}} = T\_{\mathrm{serialization}} +T\_{\mathrm{propagation}} +\sum\_{h=1}^{H} (T\_{\mathrm{switch},h}+T\_{\mathrm{queue},h}) \\]

注意 Cut-through 与 Store-and-forward 的逐跳串行化开销并不相同，不能对所有交换结构使用完全一样的时延公式。

#### **Credit 窗口与带宽时延积**

\\[ B\_{\mathrm{credit}} \leq \frac{N\_{\mathrm{credit}}S\_{\mathrm{credit}}} {T\_{\mathrm{credit}}} \\]

\\[ W\_{\min}=B\_{\mathrm{target}}\cdot T\_{\mathrm{credit}} \\]

这里非常适合融入第一个实验，让读者看到互联控制器缓冲区深度、远端读并发数与实际带宽之间的关系。

## **4. Scale-Up 拓扑与交换架构**

这部分不建议按芯片厂商分别介绍，而应该按**拓扑结构**介绍，再将业界产品放到相应的拓扑中。

### **4.1 直连、Ring、Mesh 与 Torus**

Ring

固定端口数，多跳传输

Full Mesh

直接互访，端口数随规模增长

2D Mesh

规则局部连接

2D Torus

首尾回绕，减小网络直径

Switch Fabric

集中或分级交换

Multi-plane

多平面并行传输

AI 芯片

交换芯片

互联链路

图 6：典型 Scale-Up 拓扑抽象示意，Multi-plane 是网络组织方式，可与多种拓扑组合。

建议统一使用以下参数比较不同拓扑：

- 芯片数量 \\(P\\)。
- 每颗芯片的端口数 \\(d\\)。
- 单向链路带宽 \\(b\\)。
- 单芯片总注入带宽 \\(B\_{\mathrm{inj}}\\)。
- 最短及平均通信跳数。
- 网络直径。
- 二分带宽。
- 总链路数及交换芯片数量。

对于全互联 Full Mesh：

\\[ d=P-1 \\]

\\[ N\_{\mathrm{link}}=\frac{P(P-1)}{2} \\]

这能直接说明为什么 8 芯片全互联比较容易实现，而 64、128 芯片的全互联很难通过简单增加直连链路实现。

### **结合真实业界架构**

**八卡全互联与局部直连**

[AMD CDNA 3 白皮书图 9](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf#page=16)核对每卡七条直连。[MI300X 组图](images/mi300-ubb.png)将 SC23 基板现场照片与 ROCm 节点架构原图并置，红线为 Infinity Fabric，黄色为 PCIe。

以 [DGX Station 白皮书图 6](https://www.nvidia.com/content/g/pdfs/dgx-station-wp.pdf#page=14) 的四颗 V100 对照邻居数与物理链路数。每卡三个直连邻居、四条 NVLink，六对 GPU 之间有八条物理链路。用[整机与桥接组件组图](images/dgx-station.png)定位白皮书图 2 的 3 号组件，再对读[昇腾 HCCL 四点 Mesh 原图](images/hccs-mesh.png)。每对仅一条链路时才能将邻接对数直接当链路数。

[DGX-1 P100 图 4](https://developer.nvidia.com/blog/dgx-1-fastest-deep-learning-system/#attachment_7688) 与图 2、3 合为[系统、模组及电气连接图](images/dgx1-system.png)，按原图 GPU 0、2、6 讨论两跳路径。[relay](images/relay.png) 区分直接访问、经计算端点显式搬运和硬件转发。DGX H100 全域互通经交换芯片实现。

**Google TPU ICI**

代表规则多维互联方案。重点讲 4×4×4 Cube、3D Torus 和 OCS 可重构光交换之间的关系。引用 TPU v4 ISCA 论文 Figure 1、Figure 5。

[image](https://www.google.com/s2/favicons?domain=https://neuronad.com\&sz=32)

neuronad.com+1



[四 NPU Mesh 原图](https://www.hiascend.com/p/resource/202409/508110c5bd6b4f7eaae05d72216e3422.png)

**昇腾 HCCS**

结合昇腾官方 HCCL 开发案例中的 Mesh 拓扑，解释不同 NPU 之间的数据交换路径。具体端口、缓存一致性范围需要根据相应产品资料说明。

[image](https://www.google.com/s2/favicons?domain=https://www.hiascend.com\&sz=32)

hiascend.com



### **4.2 Switch Fabric 与 Multi-plane**

在[交换芯片内部图](images/switch-compare.png)中跟踪输入 0、2 竞争出口 1。查表、VC、仲裁和 Crossbar 可对照 [Garnet 2.0](https://www.gem5.org/documentation/general_docs/ruby/garnet-2/)。[第三代 NVSwitch 图 3、4](https://developer.nvidia.com/blog/?p=53977) 对照[芯片布局和端口逻辑](images/nvswitch-hopper.png)。[转发与归约对照图](images/reduction.png)只统计公共上行段，网络内归约可合并同一分块的部分和，普通转发保持各消息独立。

图 7：直接互联和分级交换的扩展方式。右图仅为交换网络的一种抽象实现。

建议讲清楚：

- Crossbar 与多级交换。
- Switch Radix 与交换容量。
- Cut-through 与 Store-and-forward。
- 单级、两级及多级交换。
- 多平面通信与流量分散。
- 链路故障后剩余的连通性与容量。

这里要特别明确：**端点之间可以互相通信，不代表网络就是无阻塞网络（Non-blocking Fabric）。**

即使每颗 AI 芯片都连接到 Switch，交换机内部容量、上行链路、路径选择以及共享资源仍然可能限制实际通信性能。

### **4.3 二分带宽、链路竞争与故障域**

这一节建议使用一个 8 芯片扩展至 64 芯片的例子，解释为什么单芯片总互联带宽不能代表整个系统性能。

[八卡同预算选型](images/eight-way.png)固定每颗芯片单向注入 256 GB/s。双向环、全互联、理想单级交换的单向二分带宽依次为 256、585.14、1024 GB/s。交换结构本身需承接 2048 GB/s 单向总输入。对照单链路、单端点注入、交换结构、最小均分切面和工作负载有效带宽时，分别注明方向、聚合范围及计时边界。

图 8：32 芯片网络的一个简化均分切面示意。实际二分带宽需要考察所有平衡切分的最小跨切面容量。

二分带宽可以表达为：

\\[ B\_{\mathrm{bisect}} = \min\_{\substack{S\subset V\\\\|S|=P/2}} \sum\_{e\in\delta(S)}b_e \\]

这里 \\(b_e\\) 采用统一的单向跨切面容量。

从而得到通信时间下界：

\\[ T\_{\mathrm{comm}} \geq \max\left( \max_i\frac{V\_{\mathrm{send},i}}{B\_{\mathrm{inj},i}}, \frac{V\_{\mathrm{cross}}}{B\_{\mathrm{cut}}}, \max_e\frac{V_e}{b_e} \right) \\]

该表达式分别说明了三种瓶颈：

1. 单芯片注入带宽。
2. 网络切面容量。
3. 热点链路的实际流量。

同时，还应该讨论故障域：交换芯片或互联链路故障是否导致部分芯片不可达、带宽下降，或者导致整个并行任务无法继续执行。

网络的物理连通域、内存访问域以及实际任务故障域可能并不完全重合。

## **5. 大模型通信与 Scale-Up 扩展效率**

这一部分是 LLMSys 区别于传统计算机网络教材的核心。

需要把模型结构、通信形式、硬件架构真正联系起来，而不能停留在 AllReduce、AllToAll 的定义。

### **5.1 LLMSys-50B Dense：张量并行**

图 9：典型张量并行子模块的计算与跨芯片归约。实际 Transformer 中 Attention 和 FFN 各自可能包含相应的通信边界。

采用全书统一的参考模型参数，计算一次激活通信的逻辑数据量：

\\[ S\_{\mathrm{act}}=M H q \\]

其中：

- \\(M\\) 为本次处理的 Token 数。
- \\(H\\) 为隐藏维度。
- \\(q\\) 为激活数据每元素字节数。

采用 Ring AllReduce 时，每个 Rank 的发送量为：

\\[ V\_{\mathrm{AR}}= 2\frac{P-1}{P}S\_{\mathrm{act}} \\]

如果是每个 Transformer Block 内含两次 AllReduce 的典型 TP 实现，则：

\\[ V\_{\mathrm{TP,layer}}=2V\_{\mathrm{AR}} \\]

但需要注明这不是所有 Transformer 实现的固定通信形式；启用 Sequence Parallelism 或其他融合策略之后，可能使用 AllGather 和 ReduceScatter。

正文需要回答：

- TP 从 4 扩展到 8、16、32 时，单芯片计算量如何变化？
- 每层通信量是否跟随计算量同比减小？
- Prefill 与 Decode 的通信粒度有什么差异？
- 为什么小 Batch Decode 更容易受到固定时延影响？
- 为什么 TP 的逐层同步会对 Scale-Up 时延提出较高要求？

### **5.2 LLMSys-500B-A40 MoE：专家并行**

图 10：MoE 专家并行产生的动态跨芯片通信，彩色连线表示不同来源的 Token，粗线表示示意性的热点通信。

在一个简化的 EP 模型中，每个 Rank 的远端 Dispatch 数据量可以写为：

\\[ V\_{\mathrm{dispatch}} \approx M\_{\mathrm{local}}\cdot k\cdot H\cdot q_d \cdot r\_{\mathrm{remote}} \\]

Combine 的数据量则为：

\\[ V\_{\mathrm{combine}} \approx M\_{\mathrm{local}}\cdot k\cdot H\cdot q_c \cdot r\_{\mathrm{remote}} \\]

其中：

- \\(k\\) 为每个 Token 的 Top-k 专家数。
- \\(r\_{\mathrm{remote}}\\) 为专家路由项需要跨 Rank 传输的比例。
- \\(q_d,q_c\\) 分别为 Dispatch 和 Combine 的数据精度。

上述模型暂时忽略路由元数据、Padding、Token 重排及通信优化，需要在正文中明确。

MoE 的关键问题与 Dense TP 并不相同：

- Token 路由动态变化。
- 不同芯片之间的通信量不均衡。
- 某些专家或链路出现热点。
- AllToAll 性能受到二分带宽以及最大 Rank 负载限制。
- EP 扩展可以降低单芯片专家权重容量压力，但不保证端到端性能持续上升。

建议这里不要简单强调 MoE 的通信量，而要重点强调 **MoE 通信矩阵的动态性和不均衡性**。

### **5.3 多模态、Diffusion 与视频模型**

[视频 DiT](images/dit.png) 将 108,256 个联合 token 分成四份，Q 固定，KV 沿环交换。每层每卡发送 $2(P-1)nH_{\mathrm{KV}}q$，$H_{\mathrm{KV}}$ 为单个 K 或 V 的总宽度。实验使用 48 个 head 的 MHA，每个 128 维。GQA、MQA 要按实际传输宽度计算。

[【AI学习】Lilian Weng：What are Diffusion Models?-CSDN博客](https://images.openai.com/static-rsc-4/Gvp0Fy514cvAuY6TorR-mEVT-hOTVFbBF0ti0I92aO-ckNO9gE4kNwvwF68FaQHyiSEH6eLlVSFx6zccqIK9PedBIKSQZP1qY1biRhAb5j2vszv2LVjI_yEjy87ygOO-SlUdtoJdyByB3_hnNchu5nII6yiLma0ddoC6VHVVFKg?purpose=inline)

**DiT / 图像生成**

图像 Latent Patch 形成大量 Token；TP 或序列并行会引入跨芯片激活通信，去噪迭代又使通信重复发生。

[Diffusion Training Framework — NVIDIA NeMo Framework User Guide](https://images.openai.com/static-rsc-4/yKnAgSvb1tE4MzziGtKd1EDJ3vkmXsaPFeXZQ0aNbbEm_9n768zWi-Zrhk7L5t-XdVvffMdFCI6LKNMkmBaVoLX_O6k_DwalFdsK55onHjl-Rs9uB9syTmNe-OZAvwzHOqmxEvI2wB2qxoE_yuehRX4CbMHSrlcBhBQx8V4cpsw?purpose=inline)

**视频生成 / 世界模型**

时空 Token 数增长，使 Attention 的跨分片数据交换成为重要通信需求。自回归与扩散式世界模型还具有不同的通信频率。

这一小节建议选择 DiT 作为补充案例，把隐藏维度相同但 Token 数和计算迭代次数不同的情况纳入统一性能模型。

同时强调：

- 文本生成的 KV Cache 通信不是所有模型的通用通信模式。
- 视频模型与 Diffusion 的大块 Tensor 通信不能简单套用逐 Token Decode 模型。
- 不同序列并行、Context Parallelism 或空间并行策略会生成不同的通信流量。

这里不必重复第一章的模型结构原理，重点是从结构中提取通信负载。

# **五、两个仿真实验的设计**

我建议严格控制为两个实验：**第一个实验解释互联硬件自身的性能，第二个实验解释互联硬件对大模型的影响。**

不要再额外做多个独立的小实验。

## **实验一：Scale-Up 互联带宽与时延特性**

**融入位置：3.3 互联带宽与访问时延建模。**

### **实验目标**

回答三个问题：

1. 为什么峰值互联带宽不等于实际数据传输带宽？
2. 为什么细粒度的远端读需要足够多的并发请求？
3. 为什么链路速率提高后，互联控制器也需要更大的 Credit 窗口和缓冲区？

### **实验变量**

- 消息大小：64 B～64 MB。
- 单芯片单向互联带宽：64、128、256、512 GB/s。
- 固定访问时延：0.5、1、2、4 μs。
- Credit Window：1～1024 KB。
- 远端未完成读事务数量。
- 协议报文开销。

这些参数是用于探索架构规律的假设参数，不对应具体商业芯片的实测规格。

### **建议输出三张曲线图**

下面提供一个可以交互调整的简化理论模型，作为 Codex 实现实验时的参考。

## **Scale-Up 带宽与访问时延仿真**

简化理论仿真，不是设备实测数据。

单向带宽（GB/s）

64128256512

固定时延 / Credit RTT（μs）

**1.0**

填满链路所需窗口

# **250.0 KB**

64 KB 窗口的理想利用率

# **25.6%**

**(a) 消息大小与有效带宽**

0.50 μs

1.00 μs

2.00 μs

4.00 μs

**(b) Credit Window 与链路利用率**

64 GB/s

128 GB/s

256 GB/s

512 GB/s

**(c) 远端读并发数与有效带宽**

64 B/请求

256 B/请求

1024 B/请求

4096 B/请求

以上曲线采用固定时延、理想流水线和带宽上限模型。正式仿真还需加入请求响应开销、协议效率、控制器队列及接收端服务能力。

这三张图属于同一个实验，分别从消息大小、流控窗口和访问并发度解释互联带宽利用率。

它的价值在于把 6.2 的 SerDes 物理速率、6.3 的总线访问机制与本节的互联控制器设计串起来。

## **实验二：Scale-Up 拓扑与大模型扩展效率**

**融入位置：5.4 模型并行规模与互联性能分析。**

这是本节最重要的实验，建议采用基于拓扑图和通信流量矩阵的轻量级离散事件仿真，或者基于链路容量和通信调度的近似仿真。

### **实验对象**

采用全书现有的统一模型参数：

- LLMSys-50B Dense：TP 通信。
- LLMSys-500B-A40 MoE：EP 通信。
- DiT 或视频生成：作为长序列通信的补充负载。

Dense 和 DiT 采用 4、8、16、32、64、128 卡，EP 按容量约束从 8 卡开始。

比较 Ring、Mesh、Torus、理想单级 Switch 与两级 Leaf-Spine，Full Mesh 只到 16 卡。各中间节点均假定能硬件转发，按最短路计负载，跨 Leaf 按源 Rank 的奇偶选 Spine。忽略端点显式中转。128 口各注入 256 GB/s，理想交换需 32.768 TB/s 单向输入，须另核算 Radix、SerDes、功耗及封装。

[单环调度](images/schedule.png) 只使用部分物理链路。Dense 固定逻辑 Ring AllReduce，不搜索各拓扑最优算法。EP 以种子 6400 至 6499 的 100 批同步完成时间统计 Batch Completion P99，不作请求级推断。详见[复算说明](labs/README.md)。

### **第一组可视化：模型切分与物理拓扑的变化**

实验图 A：模型分片数增加时，计算负载、通信边界及硬件拓扑的变化。正式实验应使用具体模型的层数、隐藏维度和专家映射。

### **第二组可视化：通信矩阵与链路拥塞热力图**

### **不同模型的通信矩阵**

Dense Ring均匀 AllToAllMoE 热点

这是用于说明不同通信模式的合成数据示意，不代表参考模型的真实路由统计。正式实验需要使用可复现的流量生成与路由方法，并把流量映射到具体物理链路。

建议正式实验进一步绘制物理拓扑链路热力图：

- 颜色表示链路利用率。
- 线宽表示通过链路的数据量。
- 节点颜色表示芯片的专家负载或通信等待时间。

这样就能够直观看到 MoE 的 Token 路由如何最终影响硬件互联的热点和拥塞。

### **第三组可视化：并行规模与模型性能曲线**

建议输出三组曲线：

| 曲线            | 横坐标     | 纵坐标                                |
| ------------- | ------- | ---------------------------------- |
| Dense TP 扩展效率 | TP Size | 层执行时延、TPOT、计算占比                    |
| MoE EP 扩展效率   | EP Size | Dispatch/Combine 时延、Batch Completion P99 |
| 拓扑扩展能力        | 芯片数量    | 有效二分带宽、并行扩展效率                      |

同时绘制计算与通信时延的堆叠柱状图，显示不同并行规模下：

- 计算时间。
- 通信时间。
- 被计算掩盖的通信时间。
- 同步与拥塞等待时间。

统一的层执行时间模型可写为：

\\[ T\_{\mathrm{layer}} = T\_{\mathrm{compute}} +T\_{\mathrm{comm}} -T\_{\mathrm{overlap}} +T\_{\mathrm{sync}} \\]

\\[ \eta(P)=\frac{T(P_0)P_0}{T(P)P} \\]

这里采用可运行的最小规模 \\(P_0\\) 作为强扩展效率基准，避免对无法装入单芯片的 500B 模型虚构单芯片运行时间。

### **实验公平性要求**

这一点非常重要，否则容易得出没有意义的“Switch 一定比 Ring 好”的结论。

建议控制两类比较条件：

1. **相同单芯片注入带宽：** 对比拓扑本身带来的跳数、二分带宽和链路竞争差异。
2. **相同单链路带宽：** 对比不同拓扑为了获得性能需要付出的端口数量、链路数量及交换资源成本。

同时，MoE 需要设置均匀路由与非均匀路由两种条件。

最终不要预先设定某种架构一定更优，而应该让实验说明：**什么样的通信负载、并行规模和硬件资源约束适合什么样的 Scale-Up 架构。**

# **六、建议重点引用的第三方原始图**

原图页、许可及对应 draw.io 解析图见[配图来源](images/sources.md)。TPU v4 使用出版版图 1、2、5。

| 原始资料                                                                                                                                                                     | 推荐图或内容                                                       | 插入位置 |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ | ---- |
| [MI300X 基板](https://www.servethehome.com/amd-instinct-mi300-is-the-chance-to-chip-into-nvidia-ai-share/)与 [SC23 实拍](https://www.servethehome.com/giagantic-amd-apu-at-sc23-meet-the-amd-mi300a-and-mi300x/2/) | 两种视角，对读 ROCm 直连图与 CDNA 3 图 9 | 1.1、4.1 |
| [HGX H100](https://developer.nvidia.com/blog/introducing-nvidia-hgx-h100-an-accelerated-server-platform-for-ai-and-high-performance-computing/)与 [DGX GB200](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) | 节点交换基板、机柜与计算和交换托盘 | 1.1 |
| [DGX H100/H200 User Guide](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-system-topology.png) | GPU 托盘、后面板、整机拓扑及表 6 | 1.2、4.2 |
| [DGX Station Architecture](https://www.nvidia.com/content/g/pdfs/dgx-station-wp.pdf#page=14) | 图 2 互联组件、图 6 NVLink Bridge 全互联 | 4.1 |
| [DGX-1 P100](https://developer.nvidia.com/blog/dgx-1-fastest-deep-learning-system/#attachment_7688) | 图 2、3、4，系统分解图、P100 和 Hybrid Cube Mesh | 4.1 |
| [NVIDIA 第三代 NVSwitch](https://developer.nvidia.com/blog/?p=53977) | 图 3、4，PHY、Port Logic、XBAR 与归约单元 | 4.2 |
| [Google TPU v4 原论文](https://arxiv.org/abs/2304.01433?utm_source=chatgpt.com)                                                                                             | Figure 1，4×4×4 Cube 与 OCS；Figure 2，芯片及板卡实物；Figure 5，Torus 拓扑 | 4.1  |
| [Google TPU v5p 官方文档](https://docs.cloud.google.com/tpu/docs/v5p?utm_source=chatgpt.com)                                                                                 | Mesh、Torus 与不同 TPU Slice 的组织方式                               | 4.1  |
| [UALink 1.0 官方白皮书](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL_UPDATED.pdf#page=7)                                         | Figure 7，事务层接口                                               | 3.1  |
| [UALink 200G 正式规范](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink200_Specification_v1.0_Evaluation_Copy.pdf#page=126)                      | Figure 5-7 和 Table 5-26，四类信用                                         | 3.2  |
| [昇腾 HCCL 官方技术文章](https://www.hiascend.com/developer/techArticles/20240903-1?envFlag=1\&utm_source=chatgpt.com)                                                           | HCCS 拓扑及 NPU 间数据交换图                                          | 4.1  |
| [NVSHMEM Memory Ordering](https://docs.nvidia.com/nvshmem/api/latest/cuda-interactions.html?utm_source=chatgpt.com)                                                      | 内存操作、同步与完成语义                                                 | 2.3  |

现有 `reference.md` 中的 NCCL 和 Fire-Flyer 文章可以保留部分内容作为延伸阅读，但不再作为这一节的主要参考资料。

前面展示的第三方图片检索预览主要用于选图参考，正式书稿应从上述文档中定位准确原图，核查图号、版本和使用许可，不宜直接使用检索缩略图。

# **七、给 Codex 的完整写作指令**

下面这段可以直接交给 Codex，用于修改 `reference.md`、生成章节 PLAN 并开展后续写作。

# LLMSys 6.4 Scale-Up 互联原理

请站在 LLMSys 大模型系统全书知识体系的角度，重新规划并撰写第六章的 6.4 Scale-Up 互联原理。

## 一、章节定位

本节聚焦 AI 芯片 Scale-Up 互联的共性硬件原理，承接 6.1 大模型通信建模、6.2 物理层、6.3 PCIe/CXL，并为 6.5 NVLink/NVSwitch、6.6 新型 Scale-Up 互联架构提供基础。

不要将本节写成厂商协议综述或集合通信软件教程。NVLink、UALink、SUE、UB、OISA 的具体协议及产品架构细节留给后续章节。

## 二、章节结构

### 1. Scale-Up 紧耦合计算域

1.1 从单芯片到多芯片计算域\
1.2 Scale-Up 与 Scale-Out 的体系结构差异

### 2. 跨芯片内存访问与数据通路

2.1 地址映射与远端内存访问\
2.2 Load/Store、Atomic 与 DMA\
2.3 内存序、一致性与同步

### 3. 互联控制器与事务传输

3.1 事务、传输、链路与物理层\
3.2 信用流控、拥塞与可靠传输\
3.3 互联带宽与访问时延建模，融入实验一

### 4. Scale-Up 拓扑与交换架构

4.1 直连、Ring、Mesh 与 Torus\
4.2 Switch Fabric 与 Multi-plane\
4.3 二分带宽、链路竞争与故障域

### 5. 大模型通信与 Scale-Up 扩展效率

5.1 Dense 模型的张量并行\
5.2 MoE 模型的专家并行\
5.3 多模态、Diffusion 与视频模型\
5.4 模型并行规模与互联性能分析，融入实验二

## 三、技术深度要求

重点讲清楚：

- 计算单元、DMA、MMU、片上互联、互联控制器、PHY、交换芯片、远端内存之间的完整数据路径。
- Read、Write、Atomic 的请求与响应时序，及 DMA 批量搬运机制。
- 地址空间、远端内存可访问性、内存序、缓存一致性、事务完成及数据可见性的区别。
- Packet/Flit、Credit、Virtual Channel、Backpressure、可靠传输及链路重传。
- Switch Radix、Crossbar、拓扑直径、注入带宽、二分带宽及热点链路。
- 不同物理拓扑的端口、带宽、时延及故障域扩展。
- 不同模型的通信行为如何影响 Scale-Up 硬件设计。

不能以节点内外作为 Scale-Up 与 Scale-Out 的绝对划分，不能将 Scale-Up 等同于全局缓存一致性，也不能将全互联与无阻塞交换混为一谈。

## 四、参考文献与配图

优先引用以下原始资料的硬件架构图：

- NVIDIA DGX H100/H200 User Guide 的托盘、端口和系统拓扑，以及第三代 NVSwitch 芯片布局与功能框图。
- NVIDIA DGX Station Architecture 图 2、图 6，DGX-1 P100 图 2、3、4。
- TPU v4: An Optically Reconfigurable Supercomputer，Figure 1、2、5。
- Google TPU v5p 官方拓扑文档。
- UALink 1.0 White Paper，Figure 7。
- UALink 200G 1.0 Specification，Figure 5-7。
- 华为昇腾 HCCL 官方文档的 HCCS Mesh 互联图。

原图能够说明问题的情况下，不要重复自绘。对图中相关通路采用正文说明或必要的中文标注，核查原图引用许可。

自绘图包括：

1. 单芯片至 Scale-Up 计算域的技术主线。
2. 双芯片远端内存访问数据通路。
3. Read/Write/Atomic/DMA 时序。
4. MoE Token Buffer 写入与同步。
5. 典型互联拓扑对比。
6. 二分带宽与热点链路。
7. Dense TP、MoE EP 与实际硬件拓扑的映射关系。

使用白色或透明背景，明亮低饱和度配色，统一符号、线条和中文技术标注，保持与第五章的图形风格一致。

## 五、仿真实验

全文严格控制为两个实验，不设立独立实验大章。

实验一：Scale-Up 互联带宽与时延特性。

输出消息大小与有效带宽曲线、Credit Window 与带宽利用率曲线、Outstanding Read 数与读取带宽曲线。明确区分理论模型、假设参数和实际测量数据。

实验二：Scale-Up 拓扑与大模型扩展效率。

采用全书统一的 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，补充 DiT 或视频生成负载。

输出模型结构及模型分片变化图、通信矩阵热力图、物理链路利用率热力图、TP/EP 扩展效率曲线、计算与通信时延分解图。

实验需提供可复现的 Python 代码、模型参数、随机种子、拓扑生成、路由算法和结果图。分别按照相同端点注入带宽及相同单链路带宽比较拓扑，并说明比较条件的差异。

不要虚构实际产品测试数据，不要为证明某种硬件架构的优越性预设仿真结果。

## 六、写作要求

以全文技术主线为基础，将数学模型、原始架构图、模型结构和仿真结果融入各个小节。

减少表格、术语罗列及重复定义，重点围绕真实硬件数据通路展开。

不规定固定字数，以技术原理讲清楚为准，但避免跨章节重复。

先修订 reference.md，生成端到端 PLAN，给出每一小节的核心知识点、配图原始来源及实验设计。完成 PLAN/READY Gate，由作者确认后再撰写正文。

## **八、最终建议**

整篇文章最值得深入讲解的，是这三个技术层次：

**内存访问语义与硬件数据通路**

多颗芯片为什么可以形成紧耦合的计算域。

**互联控制器、流控与交换拓扑**

数据如何跨芯片传输，什么因素限制带宽和时延。

**模型并行与 Scale-Up 扩展效率**

互联架构为什么会影响不同大模型的实际执行性能。

如果是我来控制篇幅，会将约 30% 放在内存访问与数据通路，25% 放在互联控制器，25% 放在拓扑与交换架构，剩余 20% 用于模型映射和性能分析，开篇概念尽量简短。

**6.4 必须讲清楚 Scale-Up 为什么这样设计，而 6.5 和 6.6 才去研究各家具体是怎样实现的。** 这样整个第六章的知识体系才不会出现大量重复。

本次规划基于你上传的最新 `reference.md` 和已核查的业界技术资料；GitHub 及在线第六章目录未能直接读取，因此相邻章节边界以你提供的大纲为准。文中的实验曲线为简化理论模型示范，而非真实芯片性能结果。