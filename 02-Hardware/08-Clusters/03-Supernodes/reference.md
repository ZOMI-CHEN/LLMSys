<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.3 超节点架构

**Gate 1 待评审**　[独立 PLAN](PLAN.md)　·　[实验参数与复算](#lab-design)　·　[图组与来源](#figures)　·　[参考文献](#sources)

**设计问题**　给定数十到数千颗计算芯片，设计者怎样决定每块板上放什么、多少块板共享一组资源、哪些设备必须一起扩容，以及在哪一级开始为距离、供电和故障付出代价？

**讲解顺序**　认出硬件 → 查清资源归属 → 比较物理形态 → 沿真实路径追踪数据 → 用负载检验配比 → 改动硬件清单并复算。每次给系统增加一组加速器，都要逐项检查哪些资源必须随之增加。

| 五个问题 | 建议落点 | 可核对的结果 |
|---|---|---|
| 计算单元怎样形成 | 1.2、2.1 | CPU、加速器、内存及 I/O 在板上和板间的归属 |
| 板、托盘和机柜怎样组合 | 2.2、3 | 一份由下至上闭合的设备清单 |
| 算力、内存和 I/O 怎样池化 | 2.3、4 | 资源的管理者、访问者、路径和共享上限 |
| 架构形态有何异同 | 3、5.1 | 分开判断集成范围、安装方向、配置依赖及拓扑约束 |
| 什么时候必须改变架构 | 5.2、5.3、6 | 负载需求与端口、机位、功率、可用资源之间的差额 |

**章节分工**　[8.2](../02-ServerIO/main.md) 已拆解计算托盘、机柜和工程接口，本节只追踪它们组合后的依赖。[第六章](../../06-Networks/main.md) 负责 NVLink、UB、UALink、RDMA 与光交换原理。[第七章](../../07-Storage/main.md) 负责数据放置与存储算法。这里把数据追到设备、端口和故障边界为止。[8.4](../04-ClusterExecution/main.md) 讲集群运行、作业管理和服务编排，[8.5](../05-PowerCooling/reference.md) 讲供配电和散热。实验只使用柜级可用功率，不在这里推演设施设计。并行策略只用于说明硬件需求。

## 1 超节点的硬件架构

开篇直接出现实物。比较标准是设备如何合成一套能协同工作的计算系统。保留厂商用语及机型，采用统一的分析尺度。

### 1.1 从服务器到超节点

**观察起点**　图组 1 并排放八卡 HGX 基板、NVL72 整柜、Atlas 900 A3 多柜系统，明确第一幅是服务器内部的计算部件。先让读者在三个尺度上寻找计算模块与交换模块，再问交换设备放在了哪里，哪些加速器能共享它。

**解释次序**　把九个独立的八卡域与一个 72 卡域作为等卡数的逻辑对照，不假定九台服务器能装进一柜。保持芯片数不变，移动域边界。随后展示计算柜和互联柜分离的系统，引出机柜既可容纳整个高速域，也可只容纳其中一部分。超节点在本节指多个计算单元经高速互联组成、可以联合使用的一组硬件资源。按柜交付、能否联合分配、是否共享地址空间分别核验。

**资料**　[DGX H100 系统拓扑](#r01)、[DGX GB 整柜配置](#r02)、[Atlas 900 A3 产品规格](#r03)。[课程视频](#r05) 仅参考实物观察顺序。

### 1.2 超节点的基本硬件组成

**图组 2**　让三种系统共用三条横向参照线，分别标出计算资源、高速交换资源、host 与 I/O。先画归属框，再画连接。对着真实机型解释下面四种关系。

| 部件 | 在系统中承担的职责 | 扩容或更换时要核对什么 |
|---|---|---|
| Compute Board | 容纳 CPU 或加速器及其近端内存，板边引出 I/O 与高速端口 | CPU 与加速器是否同板，整板更换会带走哪些内存 |
| Compute Tray / Blade | 集成一块或多块板及配套接口 | 一次安装、供电、管理或维修影响多少设备，是否对应一个 host |
| Switch Board / Tray | 汇聚多个计算端点，可能集成于节点或作为独立模块 | 每板芯片数、每芯片端口、上行预留及有无冗余 |
| 背板、中板、正交连接器、线缆盒 | 将连接器位置与目标端口对应起来 | 信号是否经板上走线，拔出模块时需要动哪些线 |
| NIC、DPU、本地盘和管理控制器 | 提供集群、存储、业务及带外入口 | 哪些功能共享端口，哪些有独立故障边界 |
| 计算柜与交换柜 | 固定板位、供电、互联距离与维护范围 | 新增一柜计算设备后，现有上层交换能否容纳其全部上行 |

**读图重点**　以 [GB200 后视分解图](#r02) 的 Cable Cartridges 为例，线缆盒负责物理连接，交换芯片承担转发。对照 [CloudMatrix384 Figure 4](#r04)，板载一级交换随计算节点成组增加。两者都能支持大域，最小维修单元和可扩展的端口位置不同。

## 2 超节点的计算资源组织

技术重点放在三种粒度的差异上。硬件按板或托盘成组安装，软件可以按设备或内存区间分配，故障又可能迫使整组设备退出。把三个范围画在同一组设备上，再讨论资源池化。

### 2.1 CPU 与 AI 加速器的组织方式

**比较方法**　固定“CPU 准备输入、加速器读入并计算、结果从网卡发出”这条任务链。图组 3 中每一栏都画 CPU、DRAM、加速器、HBM、I/O 和可替换部件边框。分别询问谁管理设备、数据经过谁、增加一种资源时哪些部件必须一起买。

| 方式 | 真实结构与证据 | 要讲清的取舍 |
|---|---|---|
| host 中心式 | [DGX H100/H200 System Topology](#r01) 的双 CPU、PCIe 分支、GPU、NIC 和本地盘 | 从 CPU 侧观察设备管理及 I/O 归属。具备对等通路时，数据可以避开 CPU 内存中转。该机同时具备专用 GPU 互联 |
| CPU–加速器紧耦合式 | [Grace Blackwell Superchip](#r06) 的 1 CPU 对 2 GPU，结合 [GB](#r02) 与 [Vera Rubin](#r09) 的 2 CPU、4 GPU 托盘 | 近端主存与加速器协同更紧，按托盘增加 GPU 时也增加 CPU 与主存。核对 C2C、设备间交换和外部 I/O 的不同位置 |
| 计算资源解耦式 | [A5 的 CPU、NPU、I/O 与互联刀片](#r11)，结合[组网图及配置选项](#r12) | 模块有各自的安装位置，I/O 可按已列配置选配。CPU 与 NPU 分板不保证任意配比，也不保证在线热插拔 |

**配比算例**　用每颗 CPU 服务的加速器数 $r=N_A/N_C$ 消除柜数差异。GB200 托盘为 $4/2=2$，CloudMatrix384 节点为 $8/4=2$，A5 所列整柜为 $64/16=4$。若每卡要求 CPU 每秒完成 $w$ 单位的预处理，平均每 CPU 至少承担 $rw$。相同的 $r$ 可以来自完全不同的物理结构。跨处理器比较还须测每 CPU 的实际处理能力、DRAM 带宽和接口亲和性。

**反向设计题**　保持 NPU 数量不变，只增加 I/O。A5 公开示例有两块 I/O 转换刀片，每块可配 8 或 16 个 UB 网卡。将此作为有文档支持的可变项。没有提供可选料号和配置矩阵的部分只列为待验证能力。

### 2.2 计算单元与计算域

**图组 4**　沿 Chip / Package → Compute Board → Compute Tray / Blade → Rack / Supernode → AI Cluster 标出每一步增加的资源。板、托盘和节点在不同产品中没有固定的一一关系。未披露的板数留空，不能根据宣传照片补齐。

| 案例 | 起始计算单元 | 汇聚到什么范围 | 进一步扩展时新增什么 |
|---|---|---|---|
| [GB200 NVL72](#r02) | Superchip → 4 GPU 计算托盘 | 18 个托盘共用 9 个交换托盘 | 连接独立域要用集群网，扩大同一域另需跨柜交换结构 |
| [CloudMatrix384](#r04) | 双 die 封装 → 每节点 8 NPU、4 CPU | 48 节点分布在 12 个计算柜，另有 4 个通信柜 | L1 随节点增加，L2 和跨柜线路需同时配套 |
| [Helios](#r21) | 每托盘 4 GPU，含 CPU 和网络部件 | 18 个计算托盘合计 72 GPU | 按[参考设计](#r15)核对共享交换组件与独立集群网络 |
| [Ironwood](#r17) | 4 芯片 host → 16 个 host 构成 64 芯片 Cube | 4 个 Cube 构成 256 芯片示例，144 个构成 9,216 芯片 Superpod | 除了增加 Cube，还需配置可用邻接关系和切片形状 |

**边界检查**　抽出一只 4 GPU 托盘。物理域看哪些器件随之消失，通信域看剩余路径，内存访问域看哪些映射失效，分配域看软件能够交付哪些完整资源，故障域看受影响的共享服务与任务。用 [MNNVL](#r07) 说明多个操作系统可共享高速互联，用[分配块示例](#r08) 解释可分配范围，点到为止。

### 2.3 内存资源与 I/O 资源组织

**从所有者到使用者**　让读者给每一类资源填四列。图组 9 在第 4 节沿同一张表追踪实际访问。

| 资源 | 物理归属 | 其他设备使用它的前提 | 共享时的约束 |
|---|---|---|---|
| 本地 HBM | 封装及其内存控制器 | 设备本地分配成功 | 容量、读写带宽、工作区预留 |
| 对端 HBM | 另一加速器 | 通路、映射权限、完成同步与生命周期 | 远端控制器和共享出口，路径失效后需重建 |
| host DRAM | CPU 内存通道 | 可采用拷贝、已支持的远端读写或显式缓存服务 | CPU 侧带宽与其他任务竞争，跨节点访问增加路径 |
| NIC / DPU | 板卡、托盘或 I/O 刀片 | 设备可达、端口分配及服务网络配置 | 独占、共用和冗余端口不能按同一种方法相加 |
| NVMe 与外部存储 | 本地盘位或独立存储系统 | 本地控制器或存储网络 | 本地盘故障边界、存储出口及外部服务带宽 |

**容量推导**　总 HBM 是 $\sum_i H_i$。若第 $i$ 张卡需放权重 $W_i$、状态 $K_i$、工作区 $A_i$ 和保留空间 $R_i$，还须逐卡满足 $W_i+K_i+A_i+R_i\le H_i$。给两张各 80 GB 的卡放 90 GB 和 60 GB 两份不可拆数据，总量 150 GB 仍无法完成放置。换成 75 GB、75 GB 且其余开销每卡不超过 5 GB 才能放下。用 [CloudMatrix384 Figure 9](#r04) 的 CPU 侧缓存池解释逻辑池化需要服务层和数据路径。主存可参与供给，不能直接算作同速 HBM。

## 3 超节点的典型硬件形态

图组 5–8 是实物与原始结构图的主体。各组均标出最小计算单元、共享部件和扩展接口。先比较组织关系，再用数量校验图中的连线。

### 3.1 托盘式单机柜架构

**控制变量**　固定 72 GPU 和 18 只四卡计算托盘，横向对齐 [DGX GB](#r02) 与 [AMD Helios](#r21)。前者有 9 只独立交换托盘及后部铜缆盒，后者采用 ORW 机柜并披露 4 个 Scale-Up Cartridge。两者由不同的组件完成汇聚。不能把 Cartridge、交换托盘和芯片当作同一计量单位。

**带着图查物料**　沿 GB200 的 GPU 端口追到后部连接器、线缆盒和交换托盘。按 [GB200 端口说明](#r06)，设备侧 $72\times18$，交换侧 $9\times2\times72$，均为 1,296 个端口。这个等式只验证端口配对，不证明每种通信模式都有相同的有效带宽。

**同一柜型的反例**　[GB300](#r02) 改变了每托盘的集群网卡，[Vera Rubin](#r09) 仍有 18 只计算托盘与 9 只交换托盘，但每交换托盘 4 颗 ASIC，每计算托盘列出 2 张 ConnectX-9 I/O 卡和 1 张 BlueField-4。按手册分别数板卡、控制器与连接端口。此处只说明哪些资源在相同 GPU 数下仍会改变。

### 3.2 分布式多机柜架构

**读图路径**　图组 6 先从 [CloudMatrix384 Figure 3、4](#r04) 区分 die、NPU 与计算节点，再沿 Figure 5 的一种颜色追到通信柜，回到 Figure 2 检查整套系统。节点有 7 颗板载 L1，各接一个子平面，每个子平面有 16 颗 L2，每颗提供 48 个下行端口。两端复算得到 $48\times7\times16=7\times16\times48=5\,376$ 条连接。每条链路只数一次。

**单柜能否独立使用**　[Atlas 900 A3](#r03) 的产品级柜数和逻辑划分与论文实现分开引用。CloudMatrix384 的计算柜有本地计算能力，跨节点路径依赖通信柜，不能按每柜 32 颗 NPU 推断孤立机柜仍具备完整互联。与 [A5 的单柜选项](#r12) 对照。若某一子平面退出，先核对剩余可达性和转发能力，再谈受影响的计算任务。

**跨柜的另一种起点**　[Polyphe Figure 8](#r10) 展示基于 GB200 的跨柜原型。八柜组成 576 GPU 域的 Rubin Ultra 方案和 Kyber 后续设计单独标注。Intel SC25 的 Canister 图只作历史形态备选，不能用它说明原型的实际接线。

### 3.3 正交式与解耦式架构

**两项独立判断**　先画水平方向的计算板与竖直方向的交换板在哪里相交，再把 CPU、加速器和 I/O 的可配置边界框出来。前一个问题靠连接器和机械剖面回答，后一个问题靠物料表、安装选项与软件支持回答。保留同一块紧耦合计算板也能改变其插入方向，分离 CPU 与加速器也不要求某种特定角度。

**图组 7 的三个观察点**

1. [A5 产品介绍](#r11) 披露水平与竖直板卡、OD 正交、盲插、CPU/NPU/I/O 等模块。按公开资料画几何关系，未证实的槽位和板向只在通用示意中标明。拔插方便、故障可隔离、支持带电更换是三项不同能力。
2. [Kyber 结构说明](#r20) 描述竖装计算刀片、后部交换刀片和无缆中板。对照 GB200 后部铜缆盒，看哪些连接随刀箱一起装配。无缆中板依然有中板。不能由前后安装推断两组板一定正交。
3. [Molex 正交直连设计](#r22) 给出连接器穿过中板开窗的例子。区分高速信号经中板布线、连接器穿窗直连、取消该处中板三种做法。即使数据路径不经中板，结构定位、供电或管理仍可能需要它。柜内电连接受连接距离与装配公差限制，跨柜用光还要给模块、光纤弯曲和维护留位。

**规模边界**　[华为云 A5](#r12) 以 64 NPU 模组为一柜，示例 16 个计算柜加 2 个互联柜共 1,024 NPU。每柜 4 块互联刀片各 32 口，$16\times4\times32=2\,048$ 个上行，对应 16 台 128 口 L2。8 个平面各两台。将这一工程配置与[产品发布的 8,192 NPU 上限](#r13) 分开，不从前者线性外推后者的布线。新一代[近封装光学案例](#r14)只用于说明光电边界可以移动。

### 3.4 拓扑原生的计算架构

**从面看邻接**　图组 8 用 [TPU v4 Figure 1–3](#r16) 把封装、四芯片板、机柜和 $4\times4\times4$ Cube 对齐。一个面有 16 个位置，三对相对端面共 48 对。明确哪些邻接在本地形成，哪些回环需要外部光路。光交换原理回链 [6.10](../../06-Networks/10-Optical/section.qmd)。

**从 Cube 看切片**　[Ironwood](#r17) 的 64 芯片 Cube 是扩大系统的构建单元。以官网三种切片展示扩展方向。再取两个教学形状 $4\times4\times16$ 和 $4\times8\times8$，同为 256 端点，规则三维环面的最远最短跳数分别为 $2+2+8=12$ 和 $2+4+4=10$。只作为拓扑推导，不声称平台提供这两种配置。芯片直连邻居和全域可达是两种关系。重构可以绕开故障 Cube，丢失的计算状态仍需另行恢复。

## 4 超节点的系统级数据通路

沿一批输入追踪数据。外部存储把数据交到可用缓冲区，计算设备从本地读取，按需访问其他设备或 host 内存，异柜计算单元接手，结果经外部网络送出。这是五类路径的组合示例，具体负载可以跳过其中若干步。

### 4.1 域内计算与内存访问

**图组 9**　并排放 [DGX GB200 Compute Tray Block Diagram](#r02) 与 [CloudMatrix384 Figure 3、4](#r04)。两幅图统一高亮以下前三条路径。若原图未画内存颗粒，在旁边独立标注接口终点，避免往原图添加未经验证的直连。

| 路径 | DGX GB200 NVL72 | CloudMatrix384 | 观察量 |
|---|---|---|---|
| ① 自身 HBM | GPU → 本地内存控制器 → HBM | 以一个 die 为起点，先读本侧内存 | 本地工作集与设备内存带宽，不占用机柜出口 |
| ② 对端加速器内存 | GPU → 后部线缆盒 → 交换托盘 → 对端 GPU → HBM | 同节点经板载 L1 到对端 NPU，异节点再经 L2 | 目标内存归属、发送权限、共享交换资源 |
| ③ CPU 内存 | GPU → 配对 Grace 的 C2C 路径 → host DRAM | NPU → UB 交换 → 鲲鹏 CPU 侧内存，按节点位置确定交换级数 | 目标内存控制器、近端与远端代价、访问完成条件 |

**证据与算例**　[MNNVL Overview](#r07) 区分跨操作系统的映射信息和实际 GPU 数据流。CloudMatrix384 v2 Table 1 给出按 die 的 NPU 读 CPU 内存结果。节点内和跨节点单向读带宽分别为 151、147 GB/s，512 B 读延迟分别为 1.0、1.7 μs。用小读与批量搬移说明池化仍保留位置差异，不能把这组数据当作 HBM 带宽或 A5 实测。

### 4.2 跨机柜资源协同

**路径 ④**　用图组 10 的实物位置与逻辑路径对照图追踪同一份中间结果。CloudMatrix384 跨计算柜时，源 NPU → 源节点 L1 → 通信柜同一子平面的 L2 → 目标节点 L1 → 目标 NPU。路径仍在总线面内。两柜各自独立的 GB200 NVL72 则从源端经计算网络 NIC 和外部交换设备到目标端 NIC，再到 GPU。把这两条路线各自叠加在本机型拓扑中。

**辨别方法**　以相同字节数测试域内与域外两对端点，同时记录域标识、两端 NIC、相关交换端口的增量。计数时区分有效载荷和沿途多段链路的重复统计。若一条上行退出，先检查备用路径是否连通，再检查剩余带宽是否满足服务所需的门槛。若整个计算托盘退出，还要从资源清单移除它携带的 CPU、主存和 I/O。

### 4.3 超节点与外部系统的连接

**路径 ⑤**　保持图组 10 的边界，分出计算、存储和业务三种出口。图例标明实线数据、虚线控制，分图不跨产品连线。使用 [DGX GB Hardware](#r02)、[Networking](#r23)、[CloudMatrix384 Figure 2 与 Figure 4](#r04) 及 [A5 表 1](#r12) 核对。

| 目的地 | 计算单元一侧的接入点 | 读者要判断的共享关系 |
|---|---|---|
| 其他超节点 | GB200 计算托盘的 ConnectX-7，CloudMatrix384 的 NPU 侧 RDMA，A5 的 I/O 转换刀片与参数面 | 计算网络出口和域内互联分别计数。一个进程需要跨域时会增加哪组端口的负载？ |
| 外部存储 | DGX 的 BlueField 存储与管理接口，A5 独立存储面 | 本地 NVMe 命中与远端读取的分叉在哪里？若存储与管理共用设备，哪个部件退出会同时影响两者？ |
| 业务和管理 | CloudMatrix384 中 CPU 侧擎天卡接入 VPC，DGX 管理口和 BMC 按手册区分 | 哪些是业务数据，哪些只用于管理和发现？带外网络能否在计算操作系统失效时工作？ |

**收束**　从图上删掉一个部件，让读者判断五条路径哪些仍成立。这份依赖关系直接用于实验二的故障注入。具体网络协议和作业编排留给各自主讲节。

## 5 超节点架构对比与演进

前面出现的机型只用于验证结构。现在固定一个设计需求，例如“加速器数量不变，把可供预处理的 CPU 内存增加一倍”，看哪些方案需要增配完整计算单元、哪些能利用现有内存池、哪些还需补接入口。

### 5.1 硬件资源配比与架构差异

| 比较维度 | 托盘式单机柜 | 分布式多机柜 | 正交式与资源解耦 | 拓扑原生 |
|---|---|---|---|---|
| 基本构建单元 | 计算托盘 | 节点、计算柜、互联柜 | 计算刀片、I/O 刀片、互联模块 | 芯片、Cube、切片 |
| 集成范围 | 柜内统一装配 | 柜间协同、分柜维护 | 板位与模块接口，可能跨柜 | 按邻接几何组合 |
| 交换组织 | 集中交换托盘或组件 | 节点内交换加上层交换 | 正交直连或中板，另查交换功能在哪块板 | 芯片邻接与光路重构 |
| 配比约束 | 常以整托盘为增量 | 计算和交换增量不同步 | 受刀片料号、槽位、整柜配置支持约束 | host、芯片与可用切片形状共同约束 |
| 扩展方向 | 提高单柜密度 | 增加可联合使用的柜数 | 单独调整模块数量、布线与更换范围 | 扩大或重构拓扑 |
| 先查的瓶颈 | 剩余 U 位与柜级功率 | 上联端口和通信柜 | 连接器、主存与 I/O 服务能力 | 可构成完整切片的健康单元 |

**同一系统允许多重描述**　A5 可以同时是多柜、正交和分刀片系统。把可变的 CPU、内存、NIC 数量对照产品配置表逐项验证。横向比较时统一分母为每加速器的 CPU 份额、HBM、本地主存配额、外部端口和整套系统的每柜能力。不同宽度机柜还要按占地归一，避免把双宽柜直接当同面积单柜。

### 5.2 面向不同 AI 负载的架构设计

**定量起点**　以 [V1.2 模型规范](../../../model-spec.md)、[Dense 配置](../../../configs/llmsys-50b.yaml)、[MoE 配置](../../../configs/llmsys-500b-a40.yaml)、[N-gram 配置](../../../configs/llmsys-ngram.yaml) 及[参数脚本](../../../scripts/verify_model_params.py) 为准。两者均为教学模型。权重容量按 BF16 和十进制 GB 换算。

- LLMSys-50B Dense 的主干有 50,416,609,280 个参数，约 100.833 GB。LLMSys-500B-A40 的主干有 501,384,950,784 个参数，约 1,002.770 GB，名义激活参数 39,340,422,144。两者各有额外 80B 参数的 N-gram 表，默认另占 host DRAM 160 GB，融合投影已计入主干。
- 若 HBM 为每卡 80 GB，仅就主干容量下界分别为 2 和 13 卡。再检查 MoE 路由专家，$48\times256\times3\times6\,144\times2\,176\times2$ B 约为 985.695 GB，已包含在主干中。13 卡不能均分 256 个完整专家。用这个冲突引出物理分配粒度，避免从激活参数或总显存直接推断合适域大小。

| 负载 | 硬件压力来源 | 值得试验的设计变化 |
|---|---|---|
| Dense 训练与推理 | 训练伴随梯度和优化器状态，推理常驻权重且反复读取 | 分别查驻留余量、本地带宽和合适的最小计算单元 |
| MoE 训练与推理 | 专家总量大、活跃分布不均、输入和输出跨设备 | 比较可容纳专家的域、最忙目标的入口与共享上行 |
| 大 batch、长上下文 | 更多状态同时驻留，聚合带宽和工作区同时增长 | 先看每卡容量与可用内存池，再查访问出口 |
| 小 batch | 细粒度访问与固定开销占比提高 | 看能否保留本地工作集、按较小单元供给 |
| 视频、DiT、多模态和世界模型 | 大激活、跨帧特征和多轮状态复用 | 对照一次性输入交接与反复跨设备访问的物理距离 |
| RL 后训练 | 生成、打分和训练需要不同的计算、缓存、I/O 配比 | 考察异构资源单元能否独立分配与隔离，避免只比较加速器总数 |

### 5.3 超节点的规模与扩展边界

**从约束推出四种变化**

1. 当 CPU 或 DRAM 先耗尽，继续按固定配比添卡可能留下闲置 HBM 和算力。比较增大单元、独立选配、借用远端资源三种处理方式。
2. 当柜内电力或机位先耗尽，扩到多柜还要预留上级交换端口和容纳交换设备的空间。用端口守恒判断原来那一级是否还可沿用。
3. 当板边面积、布线或维修空间先耗尽，可以改变托盘方向、引入中板或正交连接。改变物理布置后再查配比是否真的可变。
4. 当更大的共享部件一次影响更多端点，用故障后的服务能力复核扩容收益。扩展的结果至少同时报告安装资源、可用资源、总功耗和性能密度。

## 6 实践：超节点架构分析

[]{#lab-design}

**共同输入与范围**　两项实验采用同一份可复算的抽象物料表，所有假设均可替换。此处给出规划基准与验收读数，正式交互在写作阶段实现。将一次计算固定为装机快照，所有设备按指定工作功率计，包含计算、内存、I/O 和域内交换。外部存储、外部网络交换设备、制冷与供电转换损耗不计。成本指物料、空间、功率和故障影响，不推算采购价格。

| 模块 | 默认配置与档位 | 计量方法 |
|---|---|---|
| 加速器 | 每卡 96 GB HBM，800 W 含 HBM | 总数 $N$，容量十进制 |
| CPU | 每颗 512 GB DRAM，350 W 含 DRAM | 每颗配 $r=2$ 或 4 张卡，柜内不跨托盘摊分 |
| 计算托盘 | 每托盘 $a=4$ 或 8 卡，分别占 2U 或 3U | 每托盘额外 250 W，含板级开销、1 个 DPU 和 1 个存储出口 |
| 计算网络 NIC | 每 $j=2,4,8$ 张卡共用 1 张单口卡，50 W/张 | 在托盘内向上取整，默认 $j=4$ |
| 叶交换托盘 | 每 16 张卡配 1 台，1U、400 W | 32 口，16 个下行位与 16 个上行位，末组可不满 |
| 上层交换托盘 | 单叶无需上层，多叶配 4 台，每台 2U、800 W、128 口 | 每叶向每台接 4 条链路，4 台组成并行平面 |
| 域内连接 | 每条已接链路增量 10 W，含两端 | 加速器到叶、叶到上层分别计数，基础设备功率不含此增量 |
| 单柜可用预算 | 默认 32U、66 kW，可切换 36U | 已扣除保留机位，全部机柜同一尺寸，比较时同时约束空间与功率 |

**装柜规则**　完整叶组含一台叶交换托盘和它所接的全部计算托盘。按组顺序装柜，加入下一组后任一预算会超出就开新柜。将该组全部连接增量记在叶所在柜。最后把上层 4 台作为一个 8U、3.2 kW 的整体，若末柜放不下就开独立交换柜。单组本身超限须报告不可行。结果是这条确定性规则的柜数，不声称全局最优。

### 6.1 实验一：超节点硬件资源配比与架构变化

**控制变量**　固定 $N=64$，比较相同卡数下 CPU 比例、托盘密度和 NIC 共享。可选档位都能整除本实验总卡数。令 $T$ 为计算托盘数、$C$ 为 CPU 数、$J$ 为计算网络 NIC 数，则

$$
T=N/a,\quad C=T\lceil a/r\rceil,\quad J=T\lceil a/j\rceil.
$$

DPU 和存储出口各 $T$ 个。HBM 恒为 $96N$ GB，DRAM 为 $512C$ GB。加速器、CPU、托盘、NIC 的功率与实验二的域内交换开销合计后逐柜检查。图组 11 对照两套机柜立面，区分计算托盘、叶交换、上层交换和空位。热力图以柜为行，以 U 位利用率、功率利用率、HBM、DRAM、计算网口及存储出口为列。容量和端口按各自列的统一上限着色，同时显示原始数值。

**验收值**　固定 $j=4$，均有 16 张计算网络 NIC、4 个叶交换托盘、4 个上层交换托盘和 6,144 GB HBM。下表 U 位和功率均含上层交换。

| 每托盘卡数 / 每 CPU 卡数 | 计算托盘 / CPU | DRAM (GB) | 合计 U / kW | 32U 预算总柜数 | 36U 预算总柜数 |
|---|---|---:|---|---:|---:|
| 4 / 2 | 16 / 32 | 16,384 | 44 / 73.28 | 2 | 2 |
| 4 / 4 | 16 / 16 | 8,192 | 44 / 67.68 | 2 | 2 |
| 8 / 2 | 8 / 32 | 16,384 | 36 / 71.28 | 2 | 2 |
| 8 / 4 | 8 / 16 | 8,192 | 36 / 65.68 | 2 | 1 |

**解读任务**　最后一行的计算与叶交换只占 28U，32U 柜留下 4U，放不下 8U 的上层交换。36U 时空间和功率均满足。再把 $j$ 从 4 调到 8，计算网络 NIC 从 16 张降到 8 张，省 0.4 kW，但每个出口服务的卡数翻倍。保持四卡托盘时重复这一步，仍需每托盘一张，验证不能把跨托盘闲置端口虚算进来。

### 6.2 实验二：超节点规模与硬件系统成本

**扫描方式**　固定 $a=4,r=2,j=4$ 以及 32U、66 kW，取 $N=8,32,64,128,512$。设 $L=\lceil N/16\rceil$，上层设备数 $S$ 在 $L=1$ 时为 0，其他情况为 4。多叶时上行连接数 $E=16L$，单叶为 0。验证每台上层的 $4L\le128$，超出时返回“需重新设计交换层”。不在超限后继续外推。四个平面按最大预留规模一次配齐，小规模时会有空口。由 8 卡到 32 卡的设备开销跃迁来自这一选型，不能推断所有多级架构都需要同样的固定投入。

**端口与功率口径**　交换侧在用端口为 $N+2E$，装机交换端口为 $32L+128S$。两端都是交换机的上行连接占用两个交换端口，但功率只按一条连接计算。另有 $N$ 个加速器侧端口，外部计算和存储出口单列。

$$
\begin{aligned}
P_{\mathrm{fabric}}&=400L+800S+10(N+E),\\
P_{\mathrm{IT}}&=800N+350C+250T+50J+P_{\mathrm{fabric}}.
\end{aligned}
$$

两式均为 W。以 64 卡为例，4 台叶交换设备共需 64 条上行。域内链路共 128 条，交换侧占用 $64+2\times64=192$ 个端口，互联功率为 $4\times400+4\times800+128\times10=6\,080$ W。按上述装柜规则得到 $R$ 个柜，按以下健康基准复算。

| 卡数 | 计算托盘 | 叶 / 上层 | 交换口在用 / 装机 | 总柜数 | 互联 kW | 总 kW |
|---:|---:|---|---|---:|---:|---:|
| 8 | 2 | 1 / 0 | 8 / 32 | 1 | 0.48 | 8.88 |
| 32 | 8 | 2 / 4 | 96 / 576 | 1 | 4.64 | 38.24 |
| 64 | 16 | 4 / 4 | 192 / 640 | 2 | 6.08 | 73.28 |
| 128 | 32 | 8 / 4 | 384 / 768 | 3 | 8.96 | 143.36 |
| 512 | 128 | 32 / 4 | 1,536 / 1,536 | 11 | 26.24 | 563.84 |

**有效能力的定义**　以独立单卡工作单元为例，每单元需要 1 张卡、80 GB HBM、1/4 颗 CPU、96 GB 本地主存配额和 1/4 个计算网络端口的服务份额，还要求所在托盘的存储出口可用。要求可达同一高速域的其余健康叶组。只对通过可达性、HBM 和出口检查的托盘 $t$ 计数，令 $n_t,c_t,m_t,j_t$ 分别为托盘内的健康卡数、CPU 数、DRAM 容量（GB）和可用计算网卡数。

$$
u_t=\min(n_t,4c_t,\lfloor m_t/96\rfloor,4j_t),\qquad N_{\mathrm{usable}}=\sum_t u_t.
$$

同一精度下，假设每卡峰值 1 PFLOP/s、给定负载持续利用系数 0.5。可服务算力估值为 $0.5N_{\mathrm{usable}}$ PFLOP/s，密度再除以全部机柜数 $R$。该系数只用于把可用资源换算到同一负载，不能解释为产品性能或训练加速比。将 $j$ 改为 8 的八卡托盘每只仅能服务 4 个工作单元，即使所有卡都在线。

**故障验收**　按一次只注入一个故障，保持机柜和装机成本不变。64 卡基准健康时 64 个工作单元、32 PFLOP/s、16 PFLOP/s/柜。一只计算托盘退出余 60 个。第一台叶交换退出，其下 16 卡仍可上电，但符合域内连通要求的只剩 48 个。多叶系统失去一台上层设备仍有 3/4 的上行，若任务要求至少 3 个平面则 64 个仍可服务，若要求 4 个则 0 个满足条件。单叶场景禁用上层故障。无故障概率输入，不声称年可用率。

**图组 12**　设备与端口阶梯图、机柜数与功耗分解、有效算力与每柜密度曲线、故障前后资源映射。横轴注明离散规模，量纲各异的曲线分面展示。突出 32 到 64 卡时柜数翻倍、健康基准的每柜能力持平，以及 512 卡端口用满这两个不同的限制。所有曲线由清单推算，禁止预设拐点。

**后续实现验收**　两项实验共用配置、装柜和资源计数函数。独立入口与复算脚本放 `labs/`。逐点检查每卡只归属一个托盘、每条链路两端配平、逐柜不超预算、分项功率之和闭合、不可达设备不计入任务。输出默认配置和改动后的差值，支持恢复默认值与键盘读数。

## 图组与图源清单 {#figures}

**版面顺序**　图组编号用于评审，1–8 建立硬件形态，9–10 合并真实结构与数据路径，11–12 是实验的动态视图。2.3 先提出资源归属问题，4.1 再呈现图组 9。每组只解决一个判断，照片和结构图在同一视图按 (a)、(b)、(c) 编组。分图中的部件按实物方向对齐，跨机型对照明确标出比例差异。

| 图组与落点 | 正式分图方案及原始定位 | 要在图中找到什么 |
|---|---|---|
| 1 · 1.1 设备尺度 | (a) 八卡 HGX 基板 (b) NVL72 机柜 (c) Atlas 900 A3 展陈。对照[现有组图](images/hardware.png)、[A3 现场](images/atlas-a3.jpg)及本轮俯视照片 | 八卡属于一块板，72 卡以整柜为域，384 卡跨多个物理柜。标明基板与整机的区别 |
| 2 · 1.2 硬件模块 | 在[三层概念图](images/evolution.drawio)上补齐三列相同功能标识。依据 [H100 System Topology](#r01)、[GB Rack Configuration](#r02)、[CM Figure 2](#r04) | 计算与 host 资源仍在局部，交换功能沿服务器、机柜、多柜向外移动。方块不代表实装数量 |
| 3 · 2.1 三种组织 | (a) [DGX H100 官方拓扑原图](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-system-topology.png) (b) [Superchip 与托盘](images/gb-components.jpg) (c) [A5 图 2 与刀片说明](#r11) | 为相同功能着色，分开标出管理关系、数据路径和可替换边界。外观照片不能证明内部板向 |
| 4 · 2.2 层级映射 | (a) [GB200 计算托盘俯视图](https://docs.nvidia.com/dgx/dgxgb200-user-guide/_images/hardware-compute-tray-top.png) (b) [Helios 四卡单元](images/helios-tray.jpg) (c) A5 刀片示意。辅以四种系统的层级对照条 | 用括号圈出一块板、一只托盘、一个 host 和一个域。未公开的刀片内部结构不补画成产品剖面 |
| 5 · 3.1 单柜共享 | (a) [GB200 交换托盘和线缆盒](images/switch-cabling.png) (b) [Vera Rubin 机柜及托盘](images/rubin.png) (c) [Helios Rackscale 前后视图及 Scale Up Cartridges](#r15) | 统一画 18 × 4 的计算单元，在边上单列交换组件与机柜出口。按产品区分连接盒、交换芯片与托盘 |
| 6 · 3.2 多柜分层 | [论文原版](https://arxiv.org/pdf/2506.12708v2) 第 10–13 页。(a) [Figure 3](images/cm-fig3.png) 双 die (b) [Figure 4](images/cm-fig4.png) 节点 (c) [Figure 5](images/cm-fig5.png) 子平面 (d) [Figure 2](images/cm-fig2.png) 全系统 | 沿同一子平面由板上 L1 到通信柜 L2，再回到 48 节点总图。Polyphe 优先看 [Figure 8](#r10)，可作旁注，不混用[历史设计图](images/prototype.png)的计数 |
| 7 · 3.3 正交与解耦 | (a) [A5 现场](images/atlas-950.jpg)与[官方图 1、3](#r12) (b) [Kyber 中板](#r20)与[Figure 9](#r10) (c) [正交直连示意依据](#r22) | 画出插入方向、信号是否经过中板、盲插位置和可选配置。跨柜端口可用[单平面图](images/a5-planes.drawio)核对，不能代替机械剖面 |
| 8 · 3.4 拓扑原生 | (a) [TPU v4 原版](https://arxiv.org/pdf/2304.01433) 第 2–3 页 Figures 1–3 (b) [Ironwood 实物](images/ironwood.jpg) (c) [切片图](images/ici-slices.jpg) | 用同色轴追踪一个面上的 16 个位置。区分论文代际、实体柜和逻辑切片 |
| 9 · 4.1 内存与 I/O | (a) [DGX GB200 框图](images/gb200-board.png) (b) [CM 节点](images/cm-fig4.png)的局部及 [Figure 9](images/cm-fig9.png) 的内存池标注。以 [GB300](images/gb300-board.png)、[Vera Rubin](images/rubin-board.png) 检查代际差异 | 给路径 ①②③ 标出发起端、控制器、终点与跨越的边界。CPU、DRAM、HBM、NIC、DPU 各自有明确归属 |
| 10 · 4.2–4.3 端到端路径 | (a) [DGX GB 计算与存储出口](#r23) (b) [CM Figure 2](images/cm-fig2.png) 与 Figure 4 的接合处 (c) [A5 组网图 2、4–6](#r12) 的外部终点 | 延续 ①②③，补齐 ④⑤。保持各产品拓扑独立。用同色路径比较不同柜、同一域与不同域，区分外部计算、存储、业务和管理 |
| 11 · 6.1 资源配比 | 两套机柜立面、逐柜资源热力图、CPU 与加速器份额。以 MNNVL 机柜图作版式参考 | 每个机位由清单生成，热力图可查原值，容纳不下的共享交换设备另开柜 |
| 12 · 6.2 规模与成本 | 同一输入联动设备数、端口、功耗、密度和失效范围。横轴采用五档离散规模 | 在曲线读数处回看该规模的物理清单，区分装机量、健康量和满足任务要求的数量 |

**图源与许可**　[CloudMatrix384 许可入口](https://arxiv.org/abs/2506.12708)和 [TPU v4 许可入口](#r16) 标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。正式采用时保留作者、原题、链接、版本、图号、许可及节选或标注说明，核对分图独立权利声明。厂商资料、课程、产品展示、媒体和二手平台图片按各自条款核实，未取得复用依据的只作选图线索。A5 正文与端口表可核查，独立图片链接此前返回站点验证页，需从可用的官方版本核对后再选取。没有可靠原图时依公开结构独立绘制并注明简化范围。

**绘图约定**　实物和论文图保留原貌。新增逻辑图与标注使用 draw.io，白底、英文部件名、少量中文解释。计算、host、内存、域内交换与外部出口使用统一图例，颜色之外保留路径序号。原图与标注分别编组，连接线两端绑定节点。实验曲线从输入实时生成，概念图不提供性能读数。

### 作者例图索引

按画面用途合并重复链接。来源名用于追溯选图线索，临时图片链接不作为正式构建依赖。下表与图组清单共同记录拟用位置、读图重点和替代依据。

| 图组 | 例图链接 | 采用范围与核对重点 |
|---|---|---|
| 1 | [eBay 俯视图](https://images.openai.com/static-rsc-4/zKotCM54KaM1VwUL4dWeyTIqMUY3scRYNJQMDqxHZqXnAZUpfRU0nZ70__0x6E_oVoRTh40xVF5l_rAHeCFHHjQQk3An5LSv1Js_x7Gvsblq8i7CAYV8fA9VOA6aJH_TeZS2FoCvZPK7OxvsipJRPv7QUD8KLjP4OmEF5-1vfs8?purpose=inline)、[eBay 斜视图](https://images.openai.com/static-rsc-4/R_tqX1p_LHxEDhEZCGND5fffAZMSe1P35EuxqNU68N1Y63O44G5mk_uQMij6HPBBLVuLLJQxgaxA4bo_x09bP1beoQdIN2-GgqOLpVdKlRYrJgUaQvEcEWwaGyAobxQ6YkxiAdjvdvXWJKKcZ63T0j1GWBCyzJ_SaHSwSrtpNRY?purpose=inline)、[Thinkmate 基板](https://images.openai.com/static-rsc-4/_0tdQidMEh-McFO72MSXX9FCT55T9v4u3zCNlOZMfHZKB-Lw2vWEoIEBF47-QcoUImIr-zoWq3UqpnKAQjtXypVtu0YRCm1TTwH50fdaUTHDvd_Yy2bnv6Sg1NljG4lN5I3Yko18Enshb4-N0L2z8jKngKIU5Dtqek1uv75tfYI?purpose=inline) | 可见八个模组，按基板选图。实物料号与原作者待核，不用卖家标题证明系统型号。 |
| 1 | [Skyline 机柜](https://images.openai.com/static-rsc-4/6RmfytSP9_Zm-pr-jbUzyfhS51vt36YCkneFTLQ-idZ5ikftIxBDH68lPLiyyKEerfCGmJMyY_EnaDYE_EzCPry15hWfiKgDEXAf6Xwc-xOqssvkfyE08kso0xJZLhmT7oYu77K5x6NlX9R7B_dmXcKk-EjTMz7InH8Ja-0EKH8?purpose=inline)、[ChinaTalk 展台](https://images.openai.com/static-rsc-4/dQtLqn3hTOjJx2ikCKGhDhbqZ7RHBc7yVyELxSRGyRGSe9tjJ-Wsod6fBrcEJhslh-3dYVHEL5yki1Po8YJITfubzJ0NCEd_UqQmrFAk_ciXeuDM9lLwMz8c3SWhH3X2sVzDr9uNcIfnRaF7HFlyr2Ogd4yvwdZ3JVE11jKWARo?purpose=inline)、[快科技 A3 展台](https://images.openai.com/static-rsc-4/5mLw2k-KeMT0f4FLKnuEEhuKoiAsPUqBeWUSTdARxIQL6o3pJoRtnGUjvVEyh77hadxkGEZLL6WiA3iTzDpHHW9-0eSZITHmHZ4gOPMZC2j8ZFl-Sq8n1oq_ldmmK_6n5PzXNGfjj4JSd-1qrx-CNNhCytXV6gTGlQ2bNexwDxk?purpose=inline) | 用于尺度对照。后两幅同一产品取其一，图组 6 需要展陈时回引。 |
| 3 | [Cornell 标注板卡](https://images.openai.com/static-rsc-4/mJCHfxm61Cuub7YRWq6VnsFEcyeiSCn05uOPz4yqgStFBStJ-pQ1ssyn5bnGoiYBhUU0tkMLZtTiT2nRcQyHbkKW3MHcaOcXnb2gCwKrrVKwERIeMbKN7GDTakiLwQn5pqO27fc9CZ8SHtm59kYBOKVZByJZH5tatlQ7e3l2PlU?purpose=inline)、[财经头条展陈](https://images.openai.com/static-rsc-4/gnvLFbTTv8iOkvI6XDy4jdgeBIrDciwkQoi3tXKatHTbJztgb-5I00FqDYmlcdSS0tMWRmk8EcqOV1X2P3YeN5G3Il-GVjHXE4KDo6bikG1FoqYn5zA6wpomNiYgMs1rKsIZvFNqOyxP7_GrkrnsDGR7KKUVa_Q7XvmEdObzHUY?purpose=inline) | 前者画面标出 Grace、两颗 Blackwell 及 ConnectX-8，不能由课程栏目名定为 B200 服务器。后者可见 Atlas 950 字样，只能证明展陈外观。 |
| 4 | [Blackwell 托盘](https://images.openai.com/static-rsc-4/jh1vLyAY8ptL-r5FxWfbJKr_i_mbEemaT7a4B8BdPJA8FNaPaQlteQMiMHNwXWWBTIgHfXpjF1Io5U2HNvQn0NmQsertQFY3Q9sjQSioaWYDmrg6Pq1WDZCGUhHxVWq8jqQZ3RyshSpZwkjv7tHLK9JHuutfXiEj5R77068E58s?purpose=inline)、[The Next Platform 组件](https://images.openai.com/static-rsc-4/tI-zVPZiDOfPlbRsmARxg0i4vd4TVM8GkKIqzwPRRkpNexlX5pHafdSJrlTj3lOygwx1BRoL5QSUzB_Kkhs29mipMhj5VttG-So_HbjB9TaQ-tUF55qqQxwFs_tJ0MVPwbzrv82zXAKausMc_JvK8IY7bVqOW9ul92vEDhIRmmQ?purpose=inline)、[Tom’s Hardware 的 Helios](https://images.openai.com/static-rsc-4/K4TF7lBytNNC31Fg6nrb-_qxDn85MawVXUBSkvluzVmkI4e0k_db4Un7Pt7GQJvxkge_pguflJmYrHJydPmLwApATPMaSe3ZOOkv8BfiBKDguyDYl1vNwrOy35U_aoVh0w6LLEEqRT9g7lIx0P3rSLpA9S1a7wjcJaqXFSlrC44?purpose=inline) | 对照冷板、四个 GPU 位置与 CPU、NIC。按对应代际的手册核对板卡。 |
| 5 | [东方财富整柜分解](https://images.openai.com/static-rsc-4/-oNgqYU9CFELGpJ7WDk6qbCWcfx28TOi7kcDJOeUhkoOhLfjV_viixq3UmnkFrQddreEMduk0NQ-2Y_HI1-MZ29VB0gXp9QnkKKBH_a6XpPD-AsBkIgDji4d1ghBZjjtQ8Gr8TblEysKtWA2jyWx4W3bt_ArkbqNB98T07TlSss?purpose=inline)、[Helios 背部](https://images.openai.com/static-rsc-4/lYDituITSBlIt680E1V4naHCjw6VvGd6uS9K6IdJ_28A7mT1f2rOnU9UiFe2yrEn4TN7hkEakJULCXb9fUm8WNUkQcgZ4pF8yrXY5uQPQ60fjamBxjrkKdePb4nZvBWamXck0Hk6l3eM-xI-pZINKpoJv1J7cVaCGUX4I8P9aV0?purpose=inline)、[GB200 机柜与计算板](https://images.openai.com/static-rsc-4/EIqVbfSS9tE59k0wangLyLA2wCjZ3EThbTKdg_ddJR63_8__gBCUMQp5zTyxkiy0qPulDsBOzMEahzE9GgrN30qH7G8jiThTCDNBQDrCXnKG5fZCjedeDf1-uaVGa9bKTZVriKBnhLC6QhIPz5Qh4a4FbahtUDbiy5zB4px9Z-M?purpose=inline) | 第一幅是装配关系示意，第二幅只见部分接线，第三幅有前后视图。正式选图优先对照原厂手册。 |
| 5 | [Habr 线缆盒](https://images.openai.com/static-rsc-4/VG8Vs3dj_lNHqAUz8-vlYmoKrxGkwIhw8LW_gZmvNeHLCR7EkWyNyLu1T1WFemEe66svDo4yLnZ9u_ymjQtndtVaIPebxnO_EFZEUZWDvDCcVvJR2pLWlh-NSLonwuHRKo08oWQyshquTFwmqm4uY2KYmgvcIg-lniqxfeGiYrM?purpose=inline)、[NVIDIA Vera Rubin](https://images.openai.com/static-rsc-4/BVvTkBpETmyIpznBs3hFN0THS_eAdAIgqHmp_cz4hRw7EspyyRv-Fo4zfItlYgx7y12xm8S3fiRE7YzOyNd4M2XtYe5CKV6mapV2nj5MWrMUb4t1k3qjgHJPhl3FR1m8wa9wHulvdpQ8mYYywyVDlX2Wfx_VtrsRAqbWXCpwuck?purpose=inline) | 对照柜后卡匣和整柜外观，跨代不拼接成同一套设备。 |
| 6 | [智东西 910C](https://images.openai.com/static-rsc-4/kc_Ai749ltjeEwT1OG4A-60qQ15X-v7-KHRJmrv9oVaVrev02205AWEct4Ivwq3Xm26Pyw_7X917YQxm7vK9r-bfAGahod1cES3R8ksT65Rmw_ZJ4vj38ndEI3f6s37q6pDdO7K-HPrr2LIq8g4bxTpHuQCgY6odPz5taJboTPU?purpose=inline)、[证券之星节点图](https://images.openai.com/static-rsc-4/FMCdbr2-bUR-vEo3dqBbRGRfTFr7luKrju4ZoHRAmigeakv0elNbaWxZaWK7bCs89tUA4Svsj2lqrxDHDuTPNBmzPYso2gAurirsFlgliormz7KD1N3_YSo-dBf0gcivOGgigk4lApvwJ9RAwaAaYABOE30hhjLo4plkmukv1R8?purpose=inline)、[Intel SC25 刀箱页](https://images.openai.com/static-rsc-4/Fi0wBXDR16hlM8p9_e74anNcQwLj20beX6Y67d2P5a1P5X9BisoqohTJFbrWIhHadGG5XKVObj3xJLZGzZkC2dSSk7TQozVMbkckmOsc6QfaqWWSTvhbIuycbH1iQ2ZPY3KsKyhm3nJFfo-b3XtyyfPR6w2EqG8py5e-iilGZGM?purpose=inline) | 前两幅回溯到论文 Figure 3、4。第三幅标有 4 Canisters 与刀片设计，仅作历史备选。 |
| 7 | [Atlas 950 海外展陈](https://images.openai.com/static-rsc-4/0ILiChp5mnmQwHeOMOmvwTQblIBVdDC9hmT4PuL3P_v4MjHqWlAnZplKdBYZG5rbZMbSgUu4Qj3GDEQOVH-A97HznTg6U94UFmuBicXpCbWwQyW0IUCwDiu5uolgX4sguZarbNa_isNDpdDqmaH8BopYG8DSnhC1sH8wRvhdCzo?purpose=inline)、[Kyber 候选实物](https://images.openai.com/static-rsc-4/7un4U2hdA2gyTdGlgOTZCDjd-7uONLN_3o80SdJjWncfr4t7x0Y7I-zkH0elKnZinVG-A09sqia6Ebcogm4MB068vPkqyCC4lhr9A1HKXK6T5FJJbnRts60bbC2E_tEBodEz9ryo49YKjRAJ_GWqcr45O8f5cOKA5vYrY6JPrgU?purpose=inline)、[Kyber 候选框图](https://images.openai.com/static-rsc-4/Jy5HN0onpnYKLvbOXL-y6FXarvznr_tIe43_RxS_i0_49PjHZP1S-SMtPZz40syM06YGdZhwemyHefCZHFbAYU0hSWgnAXP2aB6BrtaSjh6wYPPuAaMcfNXI_pVECcBG2PMeErIrAKvto0sych1UXZViKPPPW1rrEiWST2OiNe0?purpose=inline) | 首幅同时用于计算柜与跨柜展陈定位。后两张分别展示内部组件和 Compute Blade–Midplane–Switch Blade，具体型号、代际与转载许可待核。 |
| 8 | [Google Cloud 机房](https://images.openai.com/static-rsc-4/lixoIqzrZtT1_bpxzSTNC13l_mAQ97n5QKY9wYOcyhS_Pw2n9lU1B4n7awLlolIxDjinxXVYhKoEaUWhd6sB22LnxVkEE1pDNvoAB_vZCMOdY-Qrpaiem6ZJ-Pdxez3Jmvxk8MEXX3pYExmsW6raZw6TKYh0BkIbs3qs4srknBE?purpose=inline)、[TPU v4 光路转载](https://images.openai.com/static-rsc-4/zR5qxKZcMXPpWkbDarLzEOKzJAnDREuoZta-ByJSnT-L7qLTWzWz7iL3ipcUB8mFGebOdklYWPgWp-gasB1DOuAx1yCaqZmtC9clEWaFQnNPBeWk5mweMXaYY0l9m9GsQsHjk8RE2fCTXpO38q3EfBaF-U08OA1kgFRtpVTRQWg?purpose=inline) | 实物图用来观察设备排列。光路图优先回到论文完整 Figure 1，保留坐标与面标记。 |
| 11–12 | [MNNVL 机柜](https://images.openai.com/static-rsc-4/qo-hAlQIPJcK_lGhFwDZceqaiDwQwYSAMA2MRdxI6mIg3k9kldYjR2TkU6vsls_-u7eRBqCYOCraAX8bIqmxoi7bNIKJ9fgCaHlmMxwvO3px0rwRIgRxE5o1hIRyMKklEATMbxYhD3PbcqW9e6buat5sykZtW6QuBv0wx7smTUE?purpose=inline)、[Digitalization and Datacenter Interplay](https://images.openai.com/static-rsc-4/Ee6cdd0sQDhwYSkfEfNaDJ7ri8iYgFTpPh6NHRA6GwaPeKBRb7s7w45RP6jIL8P3Lo6kcTFmHQG88SMgVMk3jhkKr5i9sAnhneFLGEuDqTtJZFezAoEa1WhcRFaYgRo53NSV724DxRjvMV2lBYAiKUxKbG2VGRowMsRPVSN2MNg?purpose=inline) | 前者用于机位与托盘放大布局。后者是异构设备和用途的分类示意，只取分区方法，热力数值来自逐柜复算。 |

## 参考文献与工程资料 {#sources}

R01–R23 是本规划的查证编号。各节按证据类型使用，正式书页按首次引用顺序另行编号。

- []{#r01}**R01 · 硬件手册** NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，DGX H100/H200 User Guide。1.1、2.1，DGX H100/200 System Topology。辨认 CPU、PCIe Switch、GPU、NVSwitch、网卡和本地盘的归属。
- []{#r02}**R02 · 硬件手册** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)，NVIDIA DGX GB Rack Scale Systems User Guide。1.2、3.1、4，Rack Configuration、Compute Trays、NVLink Switch Trays。对读正面、后部、计算托盘框图和俯视图，按 GB200、GB300 分栏。
- []{#r03}**R03 · 产品规格** 华为，[Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)。1.1、3.2，产品规格与逻辑超节点划分。核对 12 个计算柜、4 个总线设备柜与 384 NPU。
- []{#r04}**R04 · 系统论文** Zuo 等，[Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/html/2506.12708v2)，arXiv:2506.12708v2，2025。2–4，§3.2–3.3、Table 1、Figures 2–5，§4.1 Figure 9。系统结构采用 v2，区分按 die 测量和按封装计数。
- []{#r05}**R05 · 课程视频** ZOMI酱，[AI 服务器爆炸图鉴！了解 AI 服务器/GPU服务器长什么样子！](https://www.bilibili.com/video/BV1DktBzLEvb/)。1.2，观察视角从实物进入板卡和托盘，型号与配置以原厂手册为准。
- []{#r06}**R06 · 技术文章** NVIDIA，[NVIDIA GB200 NVL72 Delivers Trillion-Parameter LLM Training and Real-Time Inference](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/)。2.1、3.1，Grace Blackwell Superchip 与第五代 NVLink 端口计数，分清端口数与带宽。
- []{#r07}**R07 · 系统文档** NVIDIA，[Overview](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/overview.html)，MNNVL User Guide。2.2、4.1，Internode Memory Exchange Service。区分设备间的数据路径与跨操作系统的访问许可。
- []{#r08}**R08 · 技术文章** NVIDIA，[Achieving Peak System and Workload Efficiency on NVIDIA GB200 NVL72 with Slurm Block Scheduling](https://developer.nvidia.com/blog/?p=116606)。2.2 延伸，调度块与实际通信需求的边界。只用资源分配反例。
- []{#r09}**R09 · 硬件手册** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)，NVIDIA DGX VR NVL72 User Guide。3.1，Rack Configuration、Compute Tray Block Diagram、NVLink Switch Trays。核对 I/O 卡数、DPU 和每托盘交换 ASIC 数。
- []{#r10}**R10 · 架构说明** NVIDIA，[NVIDIA Vera Rubin POD: Seven Chips, Five Rack-Scale Systems, One AI Supercomputer](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer/)，2026。3.2、3.3，Figure 8 Polyphe、Figure 9 Kyber。区分原型照片、后续平台设计与实际交付。
- []{#r11}**R11 · 工程文档** 华为云，[A5超节点介绍](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html)，2026-12-15。2.1、3.3，图 1 为封装，图 2 为 1,024 超节点外观，产品特点第 3 和第 5 项说明盲插、配比与正交结构。
- []{#r12}**R12 · 工程文档** 华为云，[A5的组网拓扑](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html)，2026-12-15。2.1、3.3、4.3，图 1–3、表 1–2 对齐 8 个平面与设备数，图 4–6 查参数、业务和存储出口。
- []{#r13}**R13 · 产品发布** 华为，[华为发布新一代算力底座，为世界提供新选择](https://www.huawei.com/cn/news/2026/3/mwc-superpod-ai)，2026-03-02。3.3，64 卡基本单元与 8,192 卡产品上限，仅支持发布口径。
- []{#r14}**R14 · 产品发布** Huawei，[Huawei Launches the World's First NPO-based SuperPoD – the Atlas 960E SuperPoD](https://www.huawei.com/en/news/2026/9/hc-ascend960-supernode)，2026-09-17。3.3 延伸，NPO 光引擎的物理位置与新平台发布状态。
- []{#r15}**R15 · 参考设计** AMD，[AMD Helios™](https://www.amd.com/en/products/rackscale-solutions/helios.html)。3.1，Scale Up Cartridges、计算托盘部件、前后视图与 FAQ。区分参考设计和整机厂商交付配置。
- []{#r16}**R16 · 系统论文** Jouppi 等，[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/abs/2304.01433)，ISCA 2023，arXiv:2304.01433。3.4，§2.2 及 Figures 1–3。Figure 5 可作形状和邻接关系备选，避免复述光交换原理。
- []{#r17}**R17 · 架构说明** Google Cloud，[From silicon to softmax: Inside the Ironwood AI stack](https://cloud.google.com/blog/products/compute/inside-the-ironwood-tpu-codesigned-ai-stack)。2.2、3.4，Cubes and ICI、Pods and Superpods 与切片图。按 Ironwood 一代核对 host 和 Cube 对应关系。
- []{#r18}**R18 · 产品规格** 新华三，[H3C UniPoD S80000 超节点](https://www.h3c.com/cn/Products_And_Solution/Server/H3C/Products/GPU_Server/Products_Series/Application_Optimization_GPU/S80000/)。3.1 备选，核对 32 卡与 64 卡整柜外观，按需使用，不独立成节。
- []{#r19}**R19 · 技术发布** 新华三，[新华三亮相2025开放数据中心大会 以超节点加速智算基础设施演进](https://www.h3c.com/cn/d_202509/2641760_30008_0.htm)，2025。5.1 备选，F80000 的可选规模和光互联。与 S80000 分开核实。
- []{#r20}**R20 · 结构说明** NVIDIA，[NVIDIA, Partners Drive Next-Gen Efficient Gigawatt AI Factories in Buildup for Vera Rubin](https://blogs.nvidia.com/blog/gigawatt-ai-factories-ocp-vera-rubin/)。3.3，NVIDIA Kyber Rack Server Generation。只取计算刀片竖装、中板和背部交换刀片描述。后续平台数量按对应代际资料核对。
- []{#r21}**R21 · 产品发布** AMD，[AAI 2026: AMD Launches AMD Helios Rackscale Solution for Frontier AI](https://newsroom.amd.com/news/aai-2026-helios-update/)。3.1，Scalable AI 与 Open Infrastructure。核对 18 个四卡计算托盘及系统应用范围。
- []{#r22}**R22 · 连接器参考设计** Molex，[IMPACT Reference Design — Orthogonal Direct System Tolerance Comparison Analysis](https://www.molex.com/content/dam/molex/molex-dot-com/en_us/pdf/product-reference-guides/Impact_OD_Tolerance_Analysis.pdf?inline=)。3.3，第 19 页，连接器处取消中板或在中板开窗。仅用作通用机械原理，不据此断定具体机型。
- []{#r23}**R23 · 硬件手册** NVIDIA，[Networking](https://docs.nvidia.com/dgx/dgxgb200-user-guide/networking.html)，NVIDIA DGX GB Rack Scale Systems User Guide。4.2–4.3，核对计算、存储、带内管理、带外管理与外部连接。与 R02 的 NIC、DPU 位置交叉检查。
