<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.3 超节点架构

假设把 9 台八卡服务器装进同一个机柜，就有了 72 张 GPU。把一份模型的专家分到这些卡上，GPU 0 要把一个 token 的激活发给 GPU 8，数据会从哪里出去？

如果每台服务器各有一套八卡互联，GPU 8 就在另一台服务器上。这次传输要占用网卡和集群交换机。换成一柜 GB200 NVL72，GPU 8 仍在另一个操作系统管理的计算托盘里，数据却可以经柜内的 NVLink 交换托盘抵达。再换一种系统，即使两张卡分别位于机房过道两侧，也可能仍在同一个高速通信域内。

这三种布置可以运行完全相同的专家代码。区别出现在下一步，发出 token 的设备要等各个专家把结果送回来，才能合并输出。只要有一路在较慢的网络上排队，其余设备提前算完也得等。**超节点把哪些设备连在一起，决定了模型的哪些等待可以留在高速互联内部。**

## 从 AI 服务器到超节点

[上一节](../02-ServerIO/section.qmd)把服务器拆到基板和托盘。这一节把设备接回去，沿一次数据交换，找出服务器、机柜和计算系统各自的边界。

### 超节点的形成与架构演进

以 DGX H100 [[1]](#ref-1) 为例，8 张 GPU 共用机内的 NVSwitch。两张卡交换激活时，数据可以留在服务器里。若一层的专家权重需要分到 32 张卡，按每台 8 张卡放置，同一个专家并行组就横跨 4 台服务器。即便四台机器紧挨着，机内交换芯片也接不到另三台的 GPU。

如 @fig-hardware (a) 所示，八块计算模组紧靠在同一块基板上。(b) 中的 GB200 NVL72 [[2]](#ref-2) 把交换部件从计算板上独立出来，让整柜托盘接入同一个交换系统。(c) 中展出的 Atlas 900 A3 SuperPoD [[3]](#ref-3) 又把一部分交换设备移进专门的机柜。在相同的 384 卡规模下，华为云披露的 CloudMatrix384 [[4]](#ref-4) 进一步给出了每个计算节点到通信柜的端口分配。

![高速互联的物理尺度，(a) 八卡基板，Thinkmate，(b) NVL72 机柜，Skyline，(c) 昇腾 384 超节点展台，ChinaTalk](images/hardware.png){#fig-hardware}

把 GPU 连到其他机器有两条思路。一条保留每台服务器的高速通信域，用 [Scale-Out 网络](../../06-Networks/07-ScaleOutArch/section.qmd)连接这些域。另一条把原来局限在服务器内的 [Scale-Up 互联](../../06-Networks/04-ScaleUpArch/section.qmd)延伸出去。后者需要计算板引出足够的端口，交换系统容纳所有端点，运行时能够发现这些连接，且通信库确实选择这条路径。缺了最后一步，应用仍有可能绕道网卡。

如 @fig-evolution 所示，灰色区域里的每台服务器都有自己的 Local Fabric。绿色区域里的计算托盘共同连接一组交换设备，蓝色区域里的各柜再通过上一级互联组成更大的域。实际系统往往同时保留 Scale-Out 出口，供域间同步和更大规模的集群作业使用。

![从服务器内互联到跨柜 Scale-Up。方块表示部件类别，数量不代表产品规格](images/evolution.png){#fig-evolution width=74%}

本节把能跨多个计算单元、通过高速互联紧密协作，并能由软件联合分配和使用的一组资源称为**超节点**。它可以按整柜集成和交付，也可以跨柜部署。厂商使用的 Pod、SuperPoD、NVL 等名称各有含义，判断一套系统的协作范围时，仍要查清端点接到哪里、允许哪些操作，以及程序能分到多大的连续资源。

### 超节点的资源组织与系统边界

考虑一项已经拿到 32 张卡的作业。调度器交给它一组设备编号，通信库根据设备位置建立通信组，进程再申请显存、交换可访问的内存句柄。作业中途若有一只托盘掉电，直接消失的也许只有 4 张卡，正在等待集合通信完成的却可能有 32 个进程。这几个数字描述了不同的边界。

| 系统边界 | 具体要查的对象 | 容易误判的情形 |
|---|---|---|
| 物理域 | 板卡、托盘、机柜及可独立更换的部件 | 同柜的两台服务器可能各有独立的八卡域 |
| 高速通信域 | 端点间能否沿目标互联完成传输，沿途共享哪些端口 | 跨柜流量也可能走 Scale-Up |
| 内存访问域 | 哪些进程、设备能映射哪段内存，可执行拷贝、读写还是原子操作 | 网络可达时，目标页仍可能未授权 |
| 调度与分配域 | 软件能发现、隔离并同时交付哪些设备 | 物理域有 72 张卡，作业可能只获分配其中 8 张 |
| 故障域 | 失效部件、受影响的路径、被迫同步恢复的进程 | 一条路径降速也可能拖慢整组并行任务 |

以 @fig-domain-mapping 为例，按安装位置看，第一柜装有 A、C，第二柜装有 B、D。按通信关系看，A 与 B、C 与 D 分别组成两个跨柜计算域。停一柜电会同时影响两个域。检修前要从物理部件追到受影响的作业，单看计算域编号无法确定影响范围。

![同一批设备的两种组织方式，(a) 按安装位置分柜，(b) 按协作关系跨柜分域。字母标识同一台机器](images/domain-mapping.png){#fig-domain-mapping .lightbox}

这也解释了为什么一个大的通信域可以运行多份操作系统。每个 host 管理本地进程、页表和设备。跨 host 访问 GPU 内存时，仍要解决地址如何翻译、访问权何时生效、谁负责通知数据已经写完等问题。把多个 host 接进同一张网，并不会自动得到一台对称多处理机（SMP）。

工程上可以先做一个很小的检查。让两个进程交换一块固定大小的缓冲区，依次把接收方放到同托盘、异托盘和域外。记录两端的物理设备编号、通信库选择的传输方式，以及交换端口和网卡的字节增量。三组结果合在一起，才能分清软件选路、硬件可达性和应用实际获得的带宽。

## NVIDIA Rack-Scale 超节点

从八卡机内交换走到整柜交换，机柜后部多出一套让每张 GPU 都能接入的线缆系统。理解这套结构，可以沿用《AI 服务器爆炸图鉴》[[5]](#ref-5) 的拆解顺序，先辨认计算板，再沿板边连接器追到交换芯片，最后看操作系统如何使用这些路径。

### HGX 到 GB200/GB300 NVL72

如 @fig-hgx (a) 所示，HGX H100 基板承载 8 个 GPU 模组。服务器厂商还要给这块板配上 CPU、内存、网卡和电源等部件。(b) 中 GB200 计算托盘的冷板覆盖了两组处理器，托盘前缘还要为 I/O 器件留出空间。单只托盘里的 GPU 数量从熟悉的 8 变为 4，整套系统中能彼此高速交换的 GPU 数量却增加到 72。

![计算部件的变化，(a) HGX H100 基板实物，eBay，(b) GB200 液冷计算托盘，Blackwell AI Factories 展示图](images/hgx-to-tray.png){#fig-hgx}

从 @fig-gb-parts 的单个 Superchip 开始数。GB200 Grace Blackwell Superchip [[6]](#ref-6) 把一颗 Grace CPU 和两颗 Blackwell GPU 通过 NVLink-C2C 相连。两组这样的计算部件连同网络和本地存储装进一只 Compute Tray。图中的 NVLink Switch Tray 有独立的机箱和连接器，计算托盘抽出后，交换托盘仍留在机柜中。

![Grace Blackwell Superchip、计算托盘与交换托盘的装配关系，The Next Platform 所载 NVIDIA 图 [[6]](#ref-6)](images/gb-components.jpg){#fig-gb-parts}

计算板的逻辑结构更能说明这些接口的分工。如 @fig-gb-board 所示，Grace 和 GPU 之间的 C2C 让 CPU 与配对的 GPU 交换数据。GPU 通往整柜交换系统的 NVLink 从图中的 GPU 一侧向外引出。另一路 PCIe 连接到网卡，承担域外通信。一次跨托盘的 GPU 到 GPU 传输，无需把整个激活先搬进源端的 Grace 内存。

![DGX GB200 计算托盘的 C2C、PCIe 和 NVLink 连接，Compute Tray Block Diagram-NVIDIA [[2]](#ref-2)](images/gb200-board.png){#fig-gb-board}

在真实机柜里，18 只 1U 计算托盘提供 $18\times4=72$ 张 GPU 和 $18\times2=36$ 颗 CPU。另有 9 只 1U 交换托盘。如 @fig-gb-switch (a) 所示，每只交换托盘内有两颗 NVSwitch。(b) 中可以抽出的 Cable Cartridges 把分散在不同高度的计算托盘和交换托盘接起来。机柜顶部还有管理交换机，管理端口的数量不能用来推算 GPU 数据带宽。

![DGX GB200 的交换与布线，(a) NVLink Switch Tray，(b) Rack Configuration，后部组件分解-NVIDIA [[2]](#ref-2)](images/switch-cabling.png){#fig-gb-switch}

如 @fig-cables 所示，从背板中取出一组线缆盒，可以看到密集的无源铜缆。这里的背板负责把连接送到指定端口，转发发生在交换托盘内。这样设计以后，维修一块计算板无需把它到所有交换芯片的线缆逐条拆装。相应地，一只连接器的接触问题也可能只影响部分通道，设备仍能枚举出来。

![GB200 NVL72 背板、线缆盒、铜缆与交换托盘，Habr 所载结构图 [[2]](#ref-2)](images/gb-backplane.jpg){#fig-cables}

**从两端数端口**，可以检查机柜里是否还缺一级交换。GB200 的每张 GPU 有 18 个 NVLink 端口，每颗 NVSwitch 有 72 个端口。按这套全连接设计，一张 GPU 各用一个端口接到 18 颗交换芯片，交换侧和设备侧正好配平。

$$
\begin{aligned}
N_{\mathrm{GPU\ ports}}&=72\times18=1\,296,\\
N_{\mathrm{switch\ ports}}&=9\times2\times72=1\,296.
\end{aligned}
$$

因此，从 GPU 0 到 GPU 8 的一条交换路径经过两段物理链路和一颗交换芯片。18 颗芯片提供并行路径。若把 18 解释成串行跳数，会把一次转发的时延算上 18 遍。

第五代 NVLink [[6]](#ref-6) 的每 GPU 双向合计带宽为 1.8 TB/s。按收发对称折算，单向注入上限为 900 GB/s。把 72 个端点的双向速率相加得到 129.6 TB/s，对应产品资料常见的约 130 TB/s。若把 GPU 等分成两组，只看前 36 张卡发往后 36 张卡的单向流量，发送端给出的上界为 $36\times900=32\,400$ GB/s。这个上界还要受交换容量、流量分布和实际传输效率约束。

**同一张卡发出的三条路径**可以在 @fig-paths 中逐一辨认。绿色和橙色都画出经过 NVSwitch 的 GPU 间传输。绿色的两张卡属于同一个 host，橙色的接收卡在另一个 host 上。蓝色的目标落到另一个独立的 NVL72 域，数据要经本地 NIC、Scale-Out 网络和对端 NIC。图里只画数据搬移，进程之间交换地址和建立连接还有自己的控制路径。

![两个独立 NVL72 机柜中的三种 GPU 通信路径。每行只展开一个方向，GPU 编号为示例](images/paths.png){#fig-paths}

跨操作系统的橙色路径多了一道准备工作。以 NVIDIA 的 Internode Memory Exchange（IMEX）服务 [[7]](#ref-7) 为例，源进程导出一段允许共享的显存，目标进程获得导入权限后建立映射。IMEX 经 TCP/IP 交换映射所需的信息，GPU 对已映射区域的数据读写走 NVLink。写入结束后，读方仍需按程序约定等待完成信号。传输字节走哪条线和谁有权访问这段内存，可以分别验证。

分配资源也有类似的层次。Slurm 的 `topology/block` 插件 [[8]](#ref-8) 可以把一个多节点 NVLink 域描述成调度块。若作业的 16 个节点必须位于同一个块内，两个各空闲 8 个节点的机柜就无法满足它。若作业实际运行两组独立的八节点副本，只要求每组内部连通，调度器就有机会利用这两块空闲资源。约束提得比通信依赖更强，会直接延长排队时间。

回到蓝色路径。DGX GB200 每托盘有 4 张单端口 400 Gb/s ConnectX-7，DGX GB300 则配 4 张 800 Gb/s ConnectX-8。如 @fig-gb300 所示，蓝色符号标出的 BlueField-3 和计算网络的 ConnectX 各有连接，托盘另有本地 NVMe。以单向线速求和，两代计算网络出口分别为 $4\times400/8=200$ GB/s 和 $4\times800/8=400$ GB/s。两代的域大小都为 72，跨域流量可用的出口预算已经不同。

![DGX GB300 计算板、ConnectX-8 与 BlueField-3 的连接，Compute Tray Block Diagram-NVIDIA [[2]](#ref-2)](images/gb300-board.png){#fig-gb300}

这给出了一个有用的排查顺序。若只有跨柜测试变快，先查 NIC、PCIe 和上联。若异托盘变慢而柜外流量同时增加，先确认分配到的节点属于同一域、映射服务正常，再核查通信库有无回退。即便使用 GPU 直接收发，域外流量仍消耗 NIC 端口预算。

### Vera Rubin 与多机柜 Scale-Up

Vera Rubin NVL72 的工程手册 [[9]](#ref-9) 仍列出 18 只计算托盘和 9 只交换托盘。如 @fig-rubin (a) 至 (c) 所示，同样的机柜分层容纳了不同的部件。每只计算托盘含两块计算板，共 2 颗 Vera CPU、4 张 Rubin GPU。交换托盘内 NVSwitch ASIC 的数量从 2 增到 4，每颗提供 72 个 NVLink 6 端口。整柜有 $9\times4\times72=2\,592$ 个交换侧端口，端点数量保持不变。

![Vera Rubin，(a) NVL72 机柜，(b) 计算托盘，(c) 交换托盘-NVIDIA [[9]](#ref-9)](images/rubin.png){#fig-rubin}

如 @fig-vr-board 所示，沿两个 CPU 分别向外追踪，一侧是 GPU 和机柜交换，另一侧是 I/O。该 DGX 配置按托盘列出 2 张 ConnectX-9 **I/O 卡**和 1 张 BlueField-4 DPU，后者承担以太网存储和系统管理。框图上方画出了 8 个橙色 ConnectX-9 符号，底部按 9 只托盘分组。核算前要区分 I/O 卡、控制器、端口和交换 ASIC，物料数量以对应机型的配置表为准。仅凭 I/O 卡从 4 张变成 2 张，推不出域外带宽减半。

![DGX Vera Rubin 计算托盘的 GPU、I/O 与柜内交换路径，Compute Tray Block Diagram-NVIDIA [[9]](#ref-9)](images/rubin-board.png){#fig-vr-board}

到这里，更换交换托盘和计算板提高了每个端点的连接能力。要把 8 个机柜合成一个域，还要解决另一个问题。在前面那张端口表中，交换芯片的 72 个端口已经全部接到 GPU。如果需要给上一级交换预留端口，就要增加交换资源、改变端口分配或接受收敛。把八柜计算网络的网线接通，只能说明八个域可以通信。

NVIDIA 公布的两层 NVLink 方案 [[10]](#ref-10) 让源柜的第一级交换把远端流量送到第二级，再从目标柜的第一级交换下行。目标规模是 $8\times72=576$ 张 GPU。柜内流量与跨柜流量开始占用不同的链路组合，即使全体 GPU 都能相互访问，应用也需要知道有多少字节会穿过柜间切面。

如 @fig-prototype (a) 所示，Intel 在 SC25 研讨会展示的历史设计图标出了四组 Canister 和计算、交换刀片，图内还单列了 die 计数。(b) 是 NVIDIA 披露的 Polyphe 原型照片。两张图中的「576」不能直接互换，尤其不能拿 (a) 的刀片数量去解释 (b) 的柜间接线。

![不同设计阶段的 NVL576，(a) Intel 研讨会材料第 15 页，腾讯云开发者社区转载，(b) 基于 GB200 的 Polyphe 原型，NVIDIA Figure 8 [[10]](#ref-10)](images/prototype.png){#fig-prototype}

Polyphe 验证了用 GB200 构建多柜域的可行性。Vera Rubin Ultra NVL576 是厂商披露的后续产品设计，Kyber 则进一步改变单柜的计算密度。原型能工作、产品有参考配置、数据中心里的某个作业能申请到完整的域，是三种不同的证据。

## 华为多机柜超节点

把计算机柜排成一列，沿 GPU 或 NPU 的线缆找到交换设备，只能看清系统的一半。CloudMatrix384 还把 CPU 接到高速互联上。现在一批 token 在不同计算节点间交换时，缓存服务也能通过同一张网，从远端 CPU 挂接的内存里取回历史状态。

### Atlas 900 A3 与 CloudMatrix384

如 @fig-atlas 所示，Atlas 900 A3 以一组机柜呈现。产品规格 [[3]](#ref-3) 列出 12 个计算柜和 4 个总线设备柜，最大支持 384 张 NPU，并允许划分不同规模的逻辑超节点。这里的 384 描述整套设备的互联规模，一个模型副本可以只占其中一部分。

![Atlas 900 A3 SuperPoD 展示现场，快科技。展台外观和设备规格分别见现场图与华为产品资料 [[3]](#ref-3)](images/atlas-a3.jpg){#fig-atlas width=78%}

要知道这 16 个机柜里一次访存要经过哪些部件，可以沿华为云 CloudMatrix384 论文 [[4]](#ref-4) 给出的三个通信平面追踪。以下芯片、链路、性能和服务配置均对应论文中的系统。12 个计算柜容纳 48 个计算节点，平均每柜 4 个节点。每节点 8 颗昇腾 910C 和 4 颗鲲鹏 CPU，合计 384 颗 NPU、192 颗 CPU。

如 @fig-cm2 所示，先挑一个红色 NPU，向上经过绿色的两级 Unified Bus（UB）交换，可以访问其他计算节点的 NPU 和 CPU。向下则有独立的 RDMA 平面接到超节点外。CPU 侧的擎天卡提供虚拟私有云（VPC）出口，承担管理、业务和持久存储访问。于是，同一批请求触发的专家交换、跨超节点数据传输和模型文件读取，可以分别出现在三组端口的计数器上。

![CloudMatrix384 的 UB、RDMA 与 VPC 三个平面，Zuo 等，Figure 2 [[4]](#ref-4)](images/cloudmatrix-planes.png){#fig-cm2}

**先把芯片和裸片分开计数。** 如 @fig-cm3 所示，910C 的两个计算 die 各有 64 GB 本地存储，每个 die 向 UB 平面提供 196 GB/s 单向带宽，向 RDMA 平面提供 200 Gb/s。两个接口的单位不同。合到一颗 NPU 上，UB 单向为 392 GB/s，RDMA 单向为 400 Gb/s，即 50 GB/s。即使在同一个封装上，计算访问哪一侧的存储、通信从哪个接口发出，仍然会改变路径。

![昇腾 910C 的双 die 与两类网络接口，Zuo 等，Figure 3 [[4]](#ref-4)](images/cm-fig3.png){#fig-cm3 width=64%}

接着把视野移到整台计算节点。如 @fig-cm4 所示，红线把 8 颗 NPU 连向 7 颗板上 UB 交换芯片，蓝线从 4 颗 CPU 接入同一组交换芯片。NPU 访问另一节点的 CPU 内存时，可以沿 UB 抵达目标 CPU 侧。RDMA 的橙色路径则只从 NPU 引出，8 个端口单向合计 $8\times400=3\,200$ Gb/s。

![CloudMatrix384 计算节点内的 CPU、NPU、板上交换及外部接口，Zuo 等，Figure 4 [[4]](#ref-4)](images/cm-fig4.png){#fig-cm4}

::: {.callout-note collapse="true" title="从芯片接口追到节点出口"}

如 @fig-die-detail 所示，两个 die 各有一组 UB 端口和一组 RDMA 端口。把 196 GB/s 与 200 Gb/s 换到相同单位，前者约为后者的 7.84 倍。

![910C 单 die 接口速率，智东西所载 CloudMatrix384 Figure 3 [[4]](#ref-4)](images/ascend-die.jpg){#fig-die-detail width=64%}

把同一条 RDMA 路径延伸到 @fig-node-detail 中的 Driver，8 颗芯片在节点处合计 3.2 Tb/s。CPU 侧另有 VPC 出口，因此不应把 VPC 的速率再加到 RDMA 上。

![计算节点的三类出口，半导体行业观察、证券之星所载 CloudMatrix384 Figure 4 [[4]](#ref-4)](images/ascend-node.jpg){#fig-node-detail}
:::

节点内的 7 颗一级交换芯片（L1）各负责一个子平面。跟着 @fig-cm5 中一种颜色的线走，源节点的一颗 L1 向这个子平面的 16 颗二级交换芯片（L2）各接一条链路。每颗 L2 又有 48 个端口，恰好每个计算节点占一个。跨节点通信可以沿源 L1、某颗 L2、目的 L1 抵达目标。省略号省掉的是平行的路径，中间没有隐藏新的交换级。

![7 个 UB 子平面与 48 个计算节点的连接，Zuo 等，Figure 5 [[4]](#ref-4)](images/cm-fig5.png){#fig-cm5}

按单方向每条链路 28 GB/s 计算，从计算节点往上数 L1 上行端口，从通信柜往下数 L2 下行端口，得到相同的连接数。

$$
\begin{aligned}
N_{\mathrm{L1}}&=48\times7\times16=5\,376,\\
N_{\mathrm{L2}}&=7\times16\times48=5\,376,\\
B_{\mathrm{node}}&=7\times16\times28\\
&=8\times392=3\,136\ \mathrm{GB/s}.
\end{aligned}
$$

这个等式给出了论文所说 L2 无收敛的具体条件。单节点上行足够承接 8 颗 NPU 的额定注入，L2 有与之匹配的端口。现在让 4 颗 CPU 也各自向其他节点发送约 160 GB/s，源端名义需求就到了 $3\,136+640=3\,776$ GB/s。如果这些流量同时争用那 7 组上行，端口不会凭空增加。CPU 内存池与专家交换并发时，应该测量两者的相互影响。

**网络配平后，距离还重要吗？** 论文 Table 1 [[4]](#ref-4) 把同一节点内和不同节点间的操作分开测量。表中 NPU 一侧按单个 die 统计，带宽为单向值，延迟列使用 512 B 消息。它们和前面整颗 NPU 的接口速率有不同的测量边界。

| 操作 | 节点内带宽 (GB/s) | 跨节点带宽 (GB/s) | 节点内延迟 (μs) | 跨节点延迟 (μs) |
|---|---:|---:|---:|---:|
| NPU 读 NPU | 167 | 164 | 1.2 | 1.9 |
| NPU 写 NPU | 137 | 135 | 1.3 | 2.1 |
| NPU 读 CPU 侧内存 | 151 | 147 | 1.0 | 1.7 |
| NPU 写 CPU 侧内存 | 110 | 107 | 1.1 | 1.9 |

第一行的读带宽保留了 $164/167\approx98\%$，小消息延迟却增加了约 $58\%$。如果下一次读的地址要等上一次读完才能确定，连续 100 次这样的依赖读，单看两种位置的差值就约有 $100\times0.7=70$ μs。若地址已知，可以合并成块或并发发出，时间就不能再按 100 次串行相加。这正是 KV 块的批量搬移与零散元数据访问需要分别设计的原因。

**同一套硬件还可以分成不同的服务单元。** 如 @fig-cm9 所示，CloudMatrix-Infer 给 DeepSeek-R1 的 Prefill 实例分配 16 颗 NPU，按 32 个 die 组织 EP32。Decode 实例用 160 颗 NPU，按 320 个 die 组织 EP320。缓存服务则使用 CPU 挂接的 DRAM。图中几个实例的大小由各阶段的工作量决定，不要求每个阶段都占满整套设备。

![CloudMatrix-Infer 的 Prefill、Decode 与缓存资源分配，Zuo 等，Figure 9 [[4]](#ref-4)](images/cm-fig9.png){#fig-cm9}

为什么 256 个路由专家要用 320 个 rank？论文给出的这组 Decode 配置中，256 个位置放不同的路由专家，32 个位置放冗余路由专家，另有 32 个位置执行共享专家。热点专家有副本以后，调度程序可以把原先排在同一设备上的 token 分流。代价是多驻留一份权重，还要维护副本选择和负载统计。这里的一个 rank 对应一个 die，把 EP320 理解成 320 颗双 die NPU，会把所需设备数算大一倍。

### Atlas 950 与新一代超节点架构

Atlas 950 的 A5 工程配置 [[11]](#ref-11) 以一整个计算柜作为基本构建单元。其组网文档 [[12]](#ref-12) 把计算柜和互联柜分别计数。如 @fig-a5 所示，Atlas 950 的海外发布展台 [[13]](#ref-13) 同时展示了整柜和内部组件。按华为云采用 950DT 的配置，每柜有 16 颗鲲鹏 CPU 和 64 颗 NPU，平均每颗 CPU 对应 4 颗 NPU。CloudMatrix384 中这一比例为 1 比 2。如果输入预处理、查表和缓存管理承担的每 NPU 工作量相同，CPU 侧每颗处理器就要服务更多设备。

![Atlas 950 SuperPoD 及计算部件展陈，华为海外产品发布现场 [[13]](#ref-13)](images/atlas-950.jpg){#fig-a5 width=75%}

柜内把 CPU 计算刀片、NPU 计算刀片、灵衢互联刀片和 I/O 转换刀片分开。正交结构让横向和纵向的板卡在相交位置对接，柜内走电互联。互联刀片把需要跨柜的流量送往灵衢互联柜，I/O 转换刀片则为跨超节点的参数网络提供接口。整柜可以在工厂完成集成，现场更换部件时仍需定位到具体刀片和端口。

950DT 芯片内部的统一内存访问、UB Memory 支持的远程 Load/Store，以及 URMA 的异步拷贝，是三个不同层次的能力。前者限定在封装内，后两者要经过互联，分别适合发起远端读写和安排一块数据的搬移。应用即使能用地址直接引用远端数据，也要在使用前确认写入完成，并决定高频复用的数据是否应当先搬到本地。

**从一柜接到十六柜。** 华为云 2026 年 12 月 15 日的组网文档 [[12]](#ref-12) 以 64 个 NPU 模组为一个 PoD。单柜可以独立工作，16 个计算柜组成 1,024 NPU 的示例。每柜 4 块 L1 互联刀片，每块 32 个 800 Gb/s 端口，共有 128 个端口，分到 8 个平面。每块刀片负责其中两个平面。

如 @fig-a5planes 所示，只取一个平面，每柜有 16 个端口。其中 8 个接入第一台 L2 设备，另 8 个接入第二台。以其中一台为例，16 个柜各给它 8 条连接，恰好用满 128 个端口。实际接线还规定了 PIC 子卡和端口行号，布线时只核对光模块总数，仍可能把不同平面的线接错。

![A5 的一个 L1–L2 平面，按华为云多柜互联图、超平面组网图和表 2 简化。省略中间 13 个 PoD，其余 7 个平面同构 [[12]](#ref-12)](images/a5-planes.png){#fig-a5planes}

再把 8 个平面合起来，就可以核对通信机柜的数量。下式每条连接只在一端计一次，每台 L2 设备有 128 个端口，每个互联柜装 8 台设备。

$$
\begin{aligned}
N_{\mathrm{uplink}}&=16\times4\times32=2\,048,\\
N_{\mathrm{L2}}&=2\,048/128=16=8\times2,\\
N_{\mathrm{rack}}&=16+16/8=18.
\end{aligned}
$$

因此，这套工程配置有 16 个计算柜和 2 个互联柜。单计算柜总线面上行单向线速合计 $128\times800/8=12\,800$ GB/s。若每柜另配 16 或 32 个 800 Gb/s RoCE 参数面端口，跨超节点的单向线速合计只有 1,600 或 3,200 GB/s。两组端口服务的对象不同。把一个专家并行组从总线面内拆到两个超节点上，哪怕总卡数没变，承担同步的网络预算也会改变。

组网文档还把存储面、业务面和带外管理面分别列出。训练读样本和写检查点走存储面，作业控制和镜像分发使用业务面，设备带外管理即使在业务操作系统失效时也要能工作。故障排查时，先沿丢失的那类数据找平面，再定位到柜、刀片、子卡、端口，能避免在不承载该流量的网络上反复测试。

这里有两个容易混用的规模。华为在 MWC 2026 的产品发布 [[13]](#ref-13) 给出 Atlas 950 最多互联 8,192 张 NPU 的目标。上面的端口推导只覆盖华为云公开的 1,024 NPU 方案。即使按每柜 64 张卡换算出 128 个计算柜，也无法据此确定另一方案的交换级数和端口配比。随后发布的 Atlas 960E [[14]](#ref-14) 引入近封装光学（NPO），把光电转换移近芯片，改变了高速电信号必须在板上行进的距离。发布资料描述的是新系统的设计能力，不能据此反推 A5 机房的实装拓扑。

## 多样化超节点架构

前两种系统都把大量加速器接到专用交换芯片上。接下来比较另外两个设计选择。整柜接口能否让不同厂商分工实现？如果加速器本身就能沿多个方向转发数据，交换设备又该放在哪里？

### AMD Helios 开放式超节点

AMD 将 Helios [[15]](#ref-15) 定位为供整机厂商实现的机柜参考设计。它采用 OCP Open Rack Wide（ORW）双宽机柜，设计配置为 72 张 Instinct MI455X 或 MI450X。如 @fig-helios 所示，拆到计算板一级，能辨认出 EPYC Venice、4 个 Instinct GPU 位置和 Pensando Vulcano AI NIC。按这个四卡单元计算，72 张 GPU 需要 18 组。

![Helios 计算部件及四个 GPU 位置，AMD 在 CES 展示的 MI455X 配置，Tom’s Hardware 所载 [[15]](#ref-15)](images/helios-tray.jpg){#fig-helios width=85%}

Helios 在机柜内部使用 4 个 Scale-Up 交换组件，AMD 的公开设计具体标作 UALink over Ethernet（UALoE）。柜外的 Vulcano 则承担 AI 集群的 Scale-Out 流量。两条路径都出现 Ethernet 这个词，端点、上联和承担的任务却不同。若要确定一组 All-to-All 实际占用哪些端口，应先查看整机厂商的连线图和运行时设备映射。

开放接口把协作问题留给集成方。ORW 约束机柜和模块如何装配，互联接口约束设备如何连接，固件、驱动和通信库还得对同一套拓扑有一致的认识。验收一台具体整机时，需要按该机型检查满配的可达矩阵、并发带宽和单模块退出后的行为。参考设计的规模只是这组测试的起点。

### Google TPU Pod 与 Superpod

Google TPU v4 [[16]](#ref-16) 给出了另一种连法。先把 64 颗芯片排成 $4\times4\times4$ 的 Cube，相邻芯片通过 ICI（Inter-Chip Interconnect）连接。取其中一条轴，每个端面有 $4\times4=16$ 个位置。两端同编号的链路经光路交换机（OCS）配对，可以把一排芯片首尾接起来，也可以把这排延伸到另一个 Cube。

如 @fig-ocs 所示，蓝、绿、红三组光路分别对应三个方向。每个方向有 16 对端点，三个方向一共 48 对。OCS 配置好连接关系后，一次传输沿既定光路通过。它不需要在每个数据包到来时重新决定目的地。一次拓扑重构能改变哪些节点相邻，数据在新拓扑上走几跳仍由源、目的坐标和路由决定。

![TPU v4 的 Cube 与三组 OCS，Jouppi 等，ISCA 2023 图 1 [[16]](#ref-16)](images/tpu-optical.png){#fig-ocs width=63%}

以三个维度都首尾闭合的规则 Torus 为例，某一维长度为 $n$，两个位置相差 $\Delta$，最短距离为 $\min(\Delta,n-\Delta)$。三个方向的距离相加，在 $4\times4\times4$ 环面中，从 $(0,0,0)$ 到 $(2,2,2)$ 最少仍要走 6 跳。即使 64 颗芯片全部互通，一颗芯片也只有 6 个相邻方向。沿某一维做相邻交换和让所有芯片彼此发送，给中间链路带来的压力很不一样。

如 @fig-iron 所示，Ironwood 的实体系统 [[17]](#ref-17) 由许多机柜构成。每个 host 带 4 颗芯片，每柜 16 个 host 组成 64 芯片 Cube。4 个 Cube 可以构成 256 芯片 Pod，144 个 Cube 对应 9,216 芯片 Superpod。照片里的机柜排列不能直接当作程序看到的相邻关系。

![Ironwood TPU 系统的机柜与布线，Google Cloud [[17]](#ref-17)](images/ironwood.jpg){#fig-iron}

如 @fig-slices 所示，$4\times4\times4$、$4\times8\times4$ 和 $8\times8\times8$ 切片把回环放在不同位置。程序可将通信频繁的并行维度映射到较短的轴。遇到故障时，若有可替换的健康 Cube，控制系统还可以通过 OCS 绕开失效单元，重新构成完整切片。重新建立物理连接后，原先驻留在故障设备里的计算状态仍要恢复。

![Ironwood 的三种切片形状与回环连接-Google Cloud [[17]](#ref-17)](images/ici-slices.jpg){#fig-slices}

因此，TPU 切片要同时说明芯片数和形状。若只给程序一个 512 芯片的数字，程序既不知道哪个方向适合放置相邻通信，也不知道哪些链路会同时被多条路径穿过。

### 国产开放式超节点探索

新华三 UniPoD S80000 [[18]](#ref-18) 给出了 32 卡和 64 卡的整柜配置。如 @fig-unipod 所示，产品正面能看到重复的计算单元，背面集中接入供电、液冷和互联组件。对于整机厂商，计算单元可替换以后，仍要保证板卡引出的高速通道与机柜交换组件匹配。

![UniPoD S80000 的前后视图-新华三 [[18]](#ref-18)](images/unipod.png){#fig-unipod width=60%}

同系列的 F80000 在开放数据中心大会披露的方案 [[19]](#ref-19) 采用 PCIe 光互联，支持按 16、32 或 64 卡组织拓扑。把高速电信号转到光介质上，首先解决的是距离问题。实际能否跨板卡直接访问对端、是否需要经过 host 中转，仍取决于交换层次、地址窗口、设备驱动和 P2P 支持。不能把 F80000 的互联方式直接套到 S80000 的机柜照片上。

对于支持多种加速卡的系统，兼容性可以落实为一张有方向的设备对矩阵。先记录每对设备能否直接读写，再测一对独占时的带宽，最后同时启动多对传输。前两项相近、第三项差距明显，通常意味着要继续检查共享上行和端口分组。这样的矩阵也给模型放置提供了比「整柜全互联」更具体的输入。

## 超节点的系统协同与架构对比

现在把四种拓扑画到同一张图中。给定一对端点，在 NVL72 中要找共同连接的交换芯片，在 CloudMatrix384 中还要找子平面，在 Helios 中需要确认整机采用的交换组件，在 TPU 上则要找到这两个坐标之间可走的路径。判断一份模型能否从超节点获益，需要再把模型产生的数据放到这些路径上。

### 计算、内存与通信资源组织

如 @fig-families 所示，NVL72 和 Helios 都将多只计算托盘接到机柜交换系统，区别之一在于集成界面。华为的计算节点通过 L1 接入跨柜的 L2。Google 用芯片间的邻接链路承担转发，借助光路改变 Cube 之间的连接。图中简化了端口和交换平面数量，ICI 只画出三维结构的一个截面。

![四种超节点的连接方式。GPU 和 N 分别表示图中抽取的 GPU 与 NPU 端点，圆点表示 TPU](images/families.png){#fig-families}

把每种拓扑交给同一个任务，首先要问它分配到了什么。比如一个请求需要访问历史 KV Cache，可以把后续计算安排到缓存所在的设备，也可以把缓存搬到空闲设备。前一种选择可能要等设备空出来，后一种选择要占用源端读带宽、路径带宽和目标端写带宽。如 @fig-resources 所示，本地 HBM、host DRAM、其他加速器上的 HBM 和持久化存储分别有自己的访问入口。

![计算、存储与网络的协作关系。实线表示局部连接，虚线表示域与外部服务的关系，NIC 的实际接入点依机型而定](images/resources.png){#fig-resources}

**先查能否驻留。** 对第 $i$ 张卡，把常驻权重 $W_i$、活跃序列的缓存 $K_i$、通信与算子工作区 $A_i$、运行时保留空间 $R_i$ 逐项列出。设物理容量为 $H_i$，放置方案必须满足

$$
\max_i\frac{W_i+K_i+A_i+R_i}{H_i}\leq 1.
$$

总容量相加只给出必要条件。若为了分流热点而在某张卡上多放一份专家，可能只有这一张卡超过容量限制。即使其他卡还有空位，运行时也要显式移动权重、重分配缓存或调整并行组。

用全书 V1.2 的 LLMSys-50B Dense 和 LLMSys-500B-A40 计算。两者都是假想模型。权重按 BF16、每元素 2 B 计，权重容量取 $1\ \mathrm{GB}=10^9\ \mathrm{B}$。两者各有一张逻辑规模为 80B 参数的 N-gram 表，实际由 4 张子表组成，默认在 host DRAM 中驻留 160 GB。融合投影已计入主干（Backbone），名义激活参数只统计每个 token 激活的主干部分。

| 计量项 | 50B Dense | 500B-A40 |
|---|---:|---:|
| 主干参数 | 50,416,609,280 | 501,384,950,784 |
| 名义激活参数 | 50,416,609,280 | 39,340,422,144 |
| 主干权重 | 100.833 GB | 1,002.770 GB |
| 含表权重 | 260.833 GB | 1,162.770 GB |

若每卡有 80 GB HBM，单看 Backbone，Dense 至少需要 2 张，MoE 至少需要 13 张。13 张是容量下界。要把 256 个路由专家等量分给 13 张卡，就会碰到整除问题。再看 N-gram，完整表有 160 GB，每个 token 却只从 4 张子表各查 512 个 BF16 元素，有效读数为 $4\times512\times2=4\,096$ B。查表能否及时赶上第二个 Transformer 块，取决于地址生成、预取、DRAM 和 host 到设备的通路。

**再看长上下文占用。** 沿用 [7.6 的 KV Cache](../../07-Storage/06-KVStorage/section.qmd) 计量方法。MoE 的 DSA 在全部 48 层为每个位置保留 $512+64$ 个主缓存元素，每 4 层共用一次索引，另有 12 份宽度 128 的索引缓存。单序列长度为 $S$ 时，BF16 逻辑容量为

$$
\begin{aligned}
K_{\mathrm{MoE}}(S)&=2S\,[48\times576+12\times128]\\
&=58\,368S\ \mathrm{B}.
\end{aligned}
$$

缓存算例沿用二进制换算，$1\ \mathrm{KB}=1\,024$ B，$1\ \mathrm{GB}=1\,024^3$ B。每个 token 占 57 KB，32,768 个位置占 1.78125 GB，1,048,576 个位置占 57 GB。选出 2,048 个位置参与当前 Attention，只减少这一步需要计算的条目。未来 token 可能选择不同的位置，未被选中的历史状态仍需保留。

若要搬走一条完整的 32,768 token 序列，假设路径可持续提供 50 GB/s，速率按十进制换算，则仅传输就需至少 $1.78125\times1\,024^3/(50\times10^9)\approx38.25$ ms。若本地队列只要再等 10 ms 就空出来，整段搬迁可能得不偿失。若目标设备已有相同前缀，只缺最后的 1,024 个位置，传输下界降到约 1.20 ms。这时缓存目录能否准确告诉调度器哪些块已驻留，就会影响放置决定。

### 模型负载与超节点架构映射

在小 batch 的 Dense 推理中，假设用 TP2 把计算沿张量维度切到两张卡，4 个 KV head 可以均分。若权重也理想均分，每卡约 50.42 GB。长到 32,768 个位置时，16 层 GQA 的 BF16 K、V 占 $16\times2\times4\times256\times32\,768\times2$ B，恰为二进制口径的 2 GB。其余 48 层再加约 0.192 GB 的递归和卷积状态。即便如此，仍要按本地实际副本数检查每卡驻留。若两张卡已经满足单请求延迟目标，剩余卡常可用于独立副本，扩大 TP 还会引入更多同步。

训练时相同的 Dense 权重要同时容纳梯度和优化器状态。以 BF16 权重和梯度、FP32 主权重及两份矩估计为例，每参数共 16 B，单份 Backbone 就需要约 806.67 GB，尚未计入激活和 N-gram 训练状态。此时把参数分片放到更多设备上能缓解容量压力，却要在计算前取回相应的分片、在反向后汇总梯度。前向赶不及取回权重时，空闲算力就在等网络。

对于 MoE，先算一份路由专家到底多大。隐藏宽度 $d=6\,144$，专家中间宽度 $e=2\,176$。SwiGLU 的两次上投影和一次下投影共有 $X=3de=40\,108\,032$ 个参数。每层有 256 个路由专家和 1 个共享专家，48 层的路由部分共需

$$
\begin{aligned}
W_{\mathrm{routed}}&=48\times256\times X\times2\\
&=985\,694\,994\,432\ \mathrm{B}.
\end{aligned}
$$

把路由专家按 EP128 放置，每卡每层存两个，跨 48 层共约 7.70 GB。若改为 EP32，每卡每层存八个，共约 30.80 GB。同样是 128 张卡，后者能组成 4 份独立的专家组，整套系统多保存了三份路由权重。Attention、共享专家和其他公共部分另有约 17.07 GB 的单份权重，它们可以有自己的分片和复制策略。只用 A40 中的激活参数估算整份权重，会漏掉大量下一批 token 可能访问的专家。

**扩域究竟能省下哪些字节？** 假设每层有 $T$ 个 token，每个 token 选择 $k=16$ 个不同的路由专家，每次发送一条宽度为 $d$ 的 BF16 向量，专家也返回同样大小的向量。共享专家在本地执行。暂不合并同一目的卡的重复输入，每项专家分配的 Dispatch 和 Combine 各传一份。记 $n_{ij}$ 为源卡 $i$ 分给目标卡 $j$ 的次数，$g(i)$ 为卡所在的域，$q$ 为每元素字节数。则

$$
\begin{aligned}
\sum_{i,j}n_{ij}&=Tk,\qquad V_{\mathrm{logical}}=2Tkdq,\\
V_{\mathrm{local}}&=2dq\sum_i n_{ii},\\
V_{\mathrm{in}}&=2dq\!\!\sum_{i\ne j,\ g(i)=g(j)}\!\! n_{ij},\\
V_{\mathrm{out}}&=2dq\!\!\sum_{g(i)\ne g(j)}\!\! n_{ij}.
\end{aligned}
$$

三项相加等于逻辑总量。对角线上的本卡命中无需过网，实际网络载荷为 $V_{\mathrm{in}}+V_{\mathrm{out}}$。图表用 $V_{\mathrm{out}}/V_{\mathrm{logical}}$ 表示跨域比例。若监控只统计网卡和交换端口，分母要扣除本卡命中。若再把沿途每跳的计数器相加，同一份载荷还会被统计多次。

取一个均匀路由的对照。专家均分在 $P$ 张卡上，源卡所在域内有 $m$ 张同组卡，则一次专家分配落到本卡、域内其他卡和域外的概率依次为 $1/P$、$(m-1)/P$、$1-m/P$。EP128 进入 32 卡域时，均匀分配约有 75% 跨域。若某一批请求持续偏好同一小组专家，改变专家所在的位置就能改变这个比例。若所有源卡都均匀访问所有专家，单纯重排专家编号的期望收益为零。

模型中反复等待的对象也可能是空间分块、历史状态或另一阶段的结果。把它们列在一起，可以看出哪些任务值得优先占用一个大域。

| 负载 | 正在等待的数据 | 放置时需要检查的约束 |
|---|---|---|
| Dense 预训练 | 分片参数、每层激活归并、反向梯度 | 高频 TP 组能否留在域内，较大梯度同步能否与反向重叠 |
| MoE 预训练与推理 | 路由输入和专家输出 | 大 batch 的切面流量、小 batch 的启动延迟、最忙专家的完成时间 |
| 长上下文推理 | KV 块、索引和跨设备归并结果 | 缓存命中地点、迁移字节数及剩余显存 |
| 多模态理解与视频生成 | 视觉编码后的长序列或跨帧特征 | 编码器输出交接一次，还是每层都需要交换时空分块 |
| DiT 与 Diffusion | 每轮去噪依赖的激活 | 一次空间交换的开销会随去噪轮次累积 |
| 世界模型 | 滚动预测所需的历史状态 | 状态能否留在负责后续时空片段的设备附近 |
| RL 后训练 | Actor 权重版本、Rollout 轨迹和 Reward 结果 | 训练组内部同步频率与阶段间交接频率是否相同 |

以 Rollout 为例，一批独立轨迹可以分散到多个小域。若生成阶段很长，偶尔同步一次新权重的成本可以摊薄。若 Actor 频繁更新，副本数越多，同一个版本要分发的字节就越多。把所有角色分配到同一个大域会减少一部分交接，却也可能让等待数据的角色占住训练急需的设备。

### 跨机柜扩展与系统边界

总流量相同的两次 All-to-All，完成时间可能相差很远。如果 8 张卡各发 1 MB，目标也分布在 8 张卡上，接收端可以并行工作。若全部发给同一张卡，单个接收端要收 8 MB。无论交换芯片有多少条空闲路径，最后这段接收链路都绕不开。

对一次单向阶段，令 $M_{ij}=n_{ij}dq$ 表示从 $i$ 到 $j$ 的网络载荷，先将 $M_{ii}$ 清零。$B_i^+$ 和 $B_j^-$ 分别表示发送、接收有效带宽。把设备分成集合 $S$ 和其余设备，$C_S$ 表示从 $S$ 向外的单向切面容量。忽略启动开销，任何传输安排至少需要

$$
\begin{aligned}
t_{\mathrm{tx}}&=\max_i\frac{\sum_j M_{ij}}{B_i^+},\\
t_{\mathrm{rx}}&=\max_j\frac{\sum_i M_{ij}}{B_j^-},\\
t_{\mathrm{cut}}&=\max_S\frac{\sum_{i\in S,j\notin S} M_{ij}}{C_S},\\
t_{\mathrm{data}}&\geq\max(t_{\mathrm{tx}},t_{\mathrm{rx}},t_{\mathrm{cut}}).
\end{aligned}
$$

三项依次约束最忙发送卡、最忙接收卡和最拥挤的网络切面。同一份数据同时占用端点和交换链路，流水传输时取最大值。只有一个阶段必须等另一个阶段结束才能开始，才把两段时间相加。实际建模通常只枚举已知的叶交换上行、机柜出口和二分切面，所得下界可能漏掉具体路由导致的拥塞。

例如，一个 32 卡域对半划分，每卡单向注入 200 GB/s，每侧能够同时发出 3,200 GB/s。若二分带宽只有这一数值的一半，某一方向同时跨过 1.6 GB 的数据至少需要 1 ms。若流量集中到了一个只有 200 GB/s 的接收端，端点下界又会变成 8 ms。扩建二分带宽对后一种情况没有帮助。

端口失效也要按同样的方法分析。若 4 条等速路径退出 1 条，且流量可以均匀重分配，剩余容量是原来的 $3/4$。仅当这组路径已经限制传输时，对应数据时间才会接近原来的 $4/3$。若失去的是唯一可达路径，就要重新建组、迁移状态或从检查点恢复，不能继续套用带宽折减公式。

## 实践：超节点架构与扩展效率

下面只改变能写进流量矩阵和带宽预算的变量。第一个实验固定 128 张卡，逐个产生专家分配，区分改变域边界和移动专家的效果。第二个实验固定 512 张卡，比较网络切面、热点与服务目标。两者都是教学仿真，速率为假设的单向有效带宽，结果不代表任何厂商的实测性能。

### 实验一：模型映射与通信域扩展

如 @fig-placement 所示，保持 128 张卡的顺序不变，每个绿色方格代表连续 4 张卡。将域大小 $D$ 从 8 改成 32、64、128，分别得到 16、4、2、1 个域。单独移动蓝框时，源卡和目标卡都没有改变，所以本卡命中数和逻辑总量必须相同。

![128 张卡的四种域划分。每行 16 张卡，虚线框内为一个八卡域](images/placement.png){#fig-placement}

默认每卡每步有 $b=16$ 条序列各生成一个 token，$T=128b=2\,048$。每条专家输入向量为 $6\,144\times2=12\,288$ B。于是一次 MoE 层的往返逻辑量是 $2\times2\,048\times16\times12\,288=805\,306\,368$ B，即 768 MB，取 $1\ \mathrm{MB}=1\,024^2$ B。

为了让专家放置有可观察的作用，实验构造了带亲和性的请求。每连续 8 张源卡偏好一段连续编号的专家。每个 token 从这段中不重复抽 8 个，再从其余专家中不重复抽 8 个。按亲和性放置时，优先访问的专家恰好在这 8 张卡上。随机策略只打乱专家到卡的映射，每卡持有的专家数和每个 token 已选定的专家都不变。切换 EP 会改变每份模型的卡数和偏好集合，属于另一次分组实验。

对域内异卡和跨域两类流量分别求一次 Dispatch 中最忙端点的字节数 $Q_c$，即该类矩阵最大行和、列和中的较大值。Combine 将矩阵转置，收发对称时两阶段的 $Q_c$ 相同。假设两类传输依次执行，非空类别各启动一次，每次域内启动 1 μs、跨域启动 7 μs，有效带宽分别为 200、25 GB/s，则单层通信时间为

$$
t_{\mathrm{comm}}=2\sum_{c\in\{\mathrm{in,out}\},\,Q_c>0}
\left(\alpha_c+\frac{Q_c}{B_c}\right).
$$

本卡命中不计网络时间。下方热力图的每一行代表一张源卡，每一列代表一张专家所在的目标卡。蓝框外的色块会占用跨域链路。把指针移到权重图的卡上，还能读出具体专家编号。

<iframe src="labs/map.html" title="实验一　专家放置、流量矩阵与单层通信时间" width="100%" height="1320" style="border:0"></iframe>

默认的 EP128、32 卡域下，本卡、域内异卡、跨域分别占 47.77、413.39、306.84 MB。最忙端点在后两类中的单向载荷分别为 2,002,944 B 和 1,560,576 B。将启动时间换成毫秒、$1\ \mathrm{GB/s}$ 换成 $10^6$ B/ms，得到

$$
\begin{aligned}
t_{\mathrm{in}}&=0.001+\frac{2\,002\,944}{200\times10^6},\\
t_{\mathrm{out}}&=0.007+\frac{1\,560\,576}{25\times10^6},\\
t_{\mathrm{comm}}&=2(t_{\mathrm{in}}+t_{\mathrm{out}})\\
&=0.16087552\ \mathrm{ms}.
\end{aligned}
$$

固定 32 卡域，切换成随机放置，跨域量升至 572.53 MB，单层通信变为 0.28793 ms。恢复亲和放置后只扩大域，从 32 到 64，跨域量降至 205.01 MB。前一次改变了数据目标，后一次改变了到目标的路径。若把两项优化同时打开，就无法判断应该先改放置策略，还是先调整硬件。

再把 EP 改为 32。只要每组按连续编号放置，32 卡域已经能容纳整个组，继续扩域不会消掉更多跨域字节。曲线中的 $128b/t_{\mathrm{comm}}$ 仅表示这一层通信阶段的等效 token 速率，下一步还要把专家计算、其余层和延迟约束算回来。

### 实验二：超节点规模与系统收益

把 512 张卡分给两份 EP256 副本，每卡每层放一个路由专家。连续放置时，卡 0 到 255 属于第一组，余下 256 张属于第二组。交错放置时，偶数卡和奇数卡各成一组。两种方案使用相同的模组数、权重副本数和 batch。域大小依次取 8、16、32、64、128、256、512。

这次直接求期望流量。每张源卡有比例 $h$ 的 token 都选择组内前 16 个专家，其余 token 均匀选择 16 个不同的专家。对同组的源卡 $i$ 和目标卡 $j$，令 $I_j$ 表示目标是否在这 16 个热点位置中，命中取 1，否则取 0。于是

$$
\mathbb E[n_{ij}]=b\left[(1-h)\frac{16}{256}
+h I_j\right].
$$

异组之间为零。每行仍有 $16b$ 次分配，最忙专家却要收到 $b[16(1-h)+256h]$ 次。即使只有 5% 的 token 在同一组专家上聚集，最忙专家的工作量也会变为均匀情况的 1.75 倍。这里先求平均矩阵，再求最忙端点，忽略了有限 batch 的随机波动，因而无法预测尾延迟。

**给交换系统加上容量限制。** 设域内单卡单向带宽为 $U$，二分比例为 $\rho$，两半之间每方向的容量为 $(D/2)U\rho$。单级模型只核算端点和这一条二分切面。两级模型还为每 8 张卡设置一台叶交换机，每个方向的上行预算为 $8U\rho$。只把域内跨叶的流量计入该上行，跨域流量另走独立的 Scale-Out 网络。八卡域无需上行到第二级。这里允许改变交换端口规模，未给单级交换预设一颗现实芯片的端口上限。

令 $t_p$ 为域内端点的数据时间下界，$t_b$ 为域内对半切分的两个方向中较慢的一侧，$t_l$ 为所有叶上行收发时间的最大值。没有第二级时取 $t_l=0$。图中的「争用等待」按下式估计，它只衡量共享链路比端点多出来的时间。

$$
t_{\mathrm{wait}}=\max(0,t_b-t_p,t_l-t_p).
$$

默认 $U=200$ GB/s，跨域 25 GB/s，$\rho=0.5$，本卡读写按 2,000 GB/s 的有效载荷速率折算。域内单级、两级和跨域每个非空方向分别启动 1、3、7 μs。域内时间为启动加 $t_p$，跨域时间为启动加跨域最忙端点时间。假设各阶段串行，48 层使用相同的流量分布，往返共计 96 个方向阶段。减小激活字节数只改变传输量，权重和计算精度固定。

**从通信时间得到每步时间。** 一次路由专家的矩阵计算约需 $2X$ FLOPs，假定每张卡有效算力为 120 TFLOP/s。最慢的专家完成后才能继续。将 Attention、共享专家、访存及其他服务时间合并为可替换的教学基线 $t_0=(8+0.2b)$ ms，用来表示固定开销和随并发增加的工作量。这个基线没有拟合具体硬件，也没有模拟上下文增长。

$$
\begin{aligned}
n_{\mathrm{max}}&=b[16(1-h)+256h],\\
t_{\mathrm{expert}}&=\frac{48\times2X\times n_{\mathrm{max}}}{120\times10^{12}},\\
t_{\mathrm{move}}&=t_{\mathrm{local}}+t_{\mathrm{in}}+t_{\mathrm{out}}+t_{\mathrm{wait}},\\
t_{\mathrm{step}}&=t_0+t_{\mathrm{expert}}+96t_{\mathrm{move}}.
\end{aligned}
$$

各项相加前统一换成秒。假设稳态同步 Decode 每步每条序列都产生一个 token，则每输出 token 的时间（TPOT）等于步时。系统总吞吐为 $R=512b/t_{\mathrm{step}}$。若服务要求每条序列至少每秒输出 40 个 token，预算 $\tau=1/40$ s，即 25 ms。只统计满足预算的 token，得到 $G=R\,\mathbf 1(t_{\mathrm{step}}\leq\tau)$。所有序列在这个模型里同步进退，所以曲线可能突然归零。线上不同请求的 TPOT 各异，应逐请求判断是否达标。

<iframe src="labs/scale.html" title="实验二　二分带宽、热点、链路故障与 Goodput" width="100%" height="1400" style="border:0"></iframe>

默认每卡 16 条活跃序列，连续分组。128 卡域内每组一半的目标在域外，跨域阶段合计 6.712 ms，步时 27.830 ms，超过预算。扩大到 256 卡后，域外流量归零，域内交换和争用等待合计约 3.214 ms，专家计算 8.214 ms，其余服务 11.2 ms，加上本卡搬移约 0.0006 ms，步时为 22.628 ms。全系统每步交付 8,192 个 token，达标吞吐约 36.2 万 token/s。

再扩大到 512 卡，两个副本不交换专家输入。对半切面已没有流量，但同一副本内部跨叶的字节依然要走原来的上行，步时保持 22.628 ms。切到奇偶交错，256 卡域里每组只剩一半成员，步时变为 27.877 ms，512 卡域才容纳完整的两组。这时每台叶交换机下只有 4 张卡属于同一副本，跨叶流量略多，步时为 22.675 ms，仍比连续放置多约 0.047 ms。**吞吐曲线何时变平，取决于还剩哪些通信跨过正在改变的边界。**

回到默认配置，把 TPOT 预算收紧到 23 ms。实验把卡 0 的域内注入和域 0 的交换容量各拆为四份。让一条注入链路退出，卡 0 还剩 150 GB/s，原本更慢的叶上行仍决定步时。改为退出一个交换平面，域 0 的二分和叶上行容量同时降到原来的 $3/4$，步时增至 23.603 ms，刚好越过预算。这里只模拟重路由完成后的降速，未模拟断连、重建通信组和恢复检查点。

最后把每卡并发从 16 增到 32。默认网络下原始吞吐从约 36.2 万升到 44.3 万 token/s，TPOT 却升到 36.968 ms。若仍要求每秒 40 个 token，新增吞吐无法按期交付。这时可以先用切面热力图检查增加域内带宽能否解决问题，再比较专家计算与其余服务的时间之和。此时仅专家计算和其余服务就需要 $16.428+14.4=30.828$ ms，已经超过 25 ms。即使通信瞬间完成，扩建网络也无法达标。

两个实验共用[计算代码](labs/model.js)和[校验脚本](labs/verify.cjs)。以下代码在本节目录用 Node.js 运行，固定所有默认参数，只改变域大小和分组方式。输出依次是域大小、分组方式、步时（ms）和达标吞吐（token/s）。

```javascript
const { scaling, scale } = require('./labs/model.js')
for (const D of [128, 256, 512]) {
  for (const layout of ['packed', 'striped']) {
    const r = scale({ ...scaling, D, layout })
    console.log(D, layout, r.ms.toFixed(3), Math.round(r.good))
  }
}
```

把实验移到真实系统时，可以保留这套比较顺序。先记录 rank 所在的托盘、叶交换机和通信域，再从一次真实路由统计 $n_{ij}$，分别测单对、并发多对和跨切面的持续带宽。用设备时间线量出计算结束后还暴露出来的通信等待，替换串行相加的假设。最后在相同请求长度、batch 和模型精度下比较达标吞吐，并把作业等待分配和故障恢复时间另行记账。

## 总结与思考

开头的 GPU 0 和 GPU 8，可能只隔着一颗交换芯片，也可能要经过两张网卡和多级集群网络。要判断哪一种路径值得扩建，可以先标出一次模型执行中必须等待的结果，查清结果存在哪里、由谁计算、经哪组端口返回，再看最慢的端点或切面。对两份连续放置的 EP256，扩大到 512 卡已经没有额外收益。换成交错放置，原来消失的跨域等待又出现了。这个差别提醒我们，在增加机柜之前，先检查能否用一次放置调整，让最频繁的通信留在已有的高速域里。


::: {.callout-note collapse="true" title="产品图与架构图来源"}

CloudMatrix384 的 Figure 2–5 和 Figure 9 由 Zuo 等 [[4]](#ref-4) 绘制，取自论文第 10–13 页和第 19 页。TPU v4 的光路图取自 Jouppi 等 [[16]](#ref-16) 的 Figure 1。两篇论文采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，此处节选图面并调整显示尺寸。厂商手册中的结构图按图注所列机型和视图定位。下列链接保留产品图及转载版本的来源，部分图片服务的链接可能失效。

- 设备形态　[八卡基板 · Thinkmate](https://images.openai.com/static-rsc-4/_0tdQidMEh-McFO72MSXX9FCT55T9v4u3zCNlOZMfHZKB-Lw2vWEoIEBF47-QcoUImIr-zoWq3UqpnKAQjtXypVtu0YRCm1TTwH50fdaUTHDvd_Yy2bnv6Sg1NljG4lN5I3Yko18Enshb4-N0L2z8jKngKIU5Dtqek1uv75tfYI?purpose=inline)、[NVL72 · Skyline](https://images.openai.com/static-rsc-4/6RmfytSP9_Zm-pr-jbUzyfhS51vt36YCkneFTLQ-idZ5ikftIxBDH68lPLiyyKEerfCGmJMyY_EnaDYE_EzCPry15hWfiKgDEXAf6Xwc-xOqssvkfyE08kso0xJZLhmT7oYu77K5x6NlX9R7B_dmXcKk-EjTMz7InH8Ja-0EKH8?purpose=inline)、[昇腾 384 · ChinaTalk](https://images.openai.com/static-rsc-4/dQtLqn3hTOjJx2ikCKGhDhbqZ7RHBc7yVyELxSRGyRGSe9tjJ-Wsod6fBrcEJhslh-3dYVHEL5yki1Po8YJITfubzJ0NCEd_UqQmrFAk_ciXeuDM9lLwMz8c3SWhH3X2sVzDr9uNcIfnRaF7HFlyr2Ogd4yvwdZ3JVE11jKWARo?purpose=inline)
- Grace Blackwell　[HGX H100 · eBay](https://images.openai.com/static-rsc-4/R_tqX1p_LHxEDhEZCGND5fffAZMSe1P35EuxqNU68N1Y63O44G5mk_uQMij6HPBBLVuLLJQxgaxA4bo_x09bP1beoQdIN2-GgqOLpVdKlRYrJgUaQvEcEWwaGyAobxQ6YkxiAdjvdvXWJKKcZ63T0j1GWBCyzJ_SaHSwSrtpNRY?purpose=inline)、[GB200 托盘 · Blackwell AI Factories](https://images.openai.com/static-rsc-4/jh1vLyAY8ptL-r5FxWfbJKr_i_mbEemaT7a4B8BdPJA8FNaPaQlteQMiMHNwXWWBTIgHfXpjF1Io5U2HNvQn0NmQsertQFY3Q9sjQSioaWYDmrg6Pq1WDZCGUhHxVWq8jqQZ3RyshSpZwkjv7tHLK9JHuutfXiEj5R77068E58s?purpose=inline)、[背板与铜缆 · Habr](https://images.openai.com/static-rsc-4/VG8Vs3dj_lNHqAUz8-vlYmoKrxGkwIhw8LW_gZmvNeHLCR7EkWyNyLu1T1WFemEe66svDo4yLnZ9u_ymjQtndtVaIPebxnO_EFZEUZWDvDCcVvJR2pLWlh-NSLonwuHRKo08oWQyshquTFwmqm4uY2KYmgvcIg-lniqxfeGiYrM?purpose=inline)、[计算和交换托盘 · The Next Platform](https://images.openai.com/static-rsc-4/tI-zVPZiDOfPlbRsmARxg0i4vd4TVM8GkKIqzwPRRkpNexlX5pHafdSJrlTj3lOygwx1BRoL5QSUzB_Kkhs29mipMhj5VttG-So_HbjB9TaQ-tUF55qqQxwFs_tJ0MVPwbzrv82zXAKausMc_JvK8IY7bVqOW9ul92vEDhIRmmQ?purpose=inline)
- Rubin 与跨柜设计　[Vera Rubin · NVIDIA](https://images.openai.com/static-rsc-4/BVvTkBpETmyIpznBs3hFN0THS_eAdAIgqHmp_cz4hRw7EspyyRv-Fo4zfItlYgx7y12xm8S3fiRE7YzOyNd4M2XtYe5CKV6mapV2nj5MWrMUb4t1k3qjgHJPhl3FR1m8wa9wHulvdpQ8mYYywyVDlX2Wfx_VtrsRAqbWXCpwuck?purpose=inline)、[刀箱设计 · Intel，腾讯云开发者社区转载](https://images.openai.com/static-rsc-4/Fi0wBXDR16hlM8p9_e74anNcQwLj20beX6Y67d2P5a1P5X9BisoqohTJFbrWIhHadGG5XKVObj3xJLZGzZkC2dSSk7TQozVMbkckmOsc6QfaqWWSTvhbIuycbH1iQ2ZPY3KsKyhm3nJFfo-b3XtyyfPR6w2EqG8py5e-iilGZGM?purpose=inline)
- 昇腾　[Atlas 900 A3 · 快科技](https://images.openai.com/static-rsc-4/5mLw2k-KeMT0f4FLKnuEEhuKoiAsPUqBeWUSTdARxIQL6o3pJoRtnGUjvVEyh77hadxkGEZLL6WiA3iTzDpHHW9-0eSZITHmHZ4gOPMZC2j8ZFl-Sq8n1oq_ldmmK_6n5PzXNGfjj4JSd-1qrx-CNNhCytXV6gTGlQ2bNexwDxk?purpose=inline)、[910C · 智东西](https://images.openai.com/static-rsc-4/kc_Ai749ltjeEwT1OG4A-60qQ15X-v7-KHRJmrv9oVaVrev02205AWEct4Ivwq3Xm26Pyw_7X917YQxm7vK9r-bfAGahod1cES3R8ksT65Rmw_ZJ4vj38ndEI3f6s37q6pDdO7K-HPrr2LIq8g4bxTpHuQCgY6odPz5taJboTPU?purpose=inline)、[计算节点 · 半导体行业观察、证券之星](https://images.openai.com/static-rsc-4/FMCdbr2-bUR-vEo3dqBbRGRfTFr7luKrju4ZoHRAmigeakv0elNbaWxZaWK7bCs89tUA4Svsj2lqrxDHDuTPNBmzPYso2gAurirsFlgliormz7KD1N3_YSo-dBf0gcivOGgigk4lApvwJ9RAwaAaYABOE30hhjLo4plkmukv1R8?purpose=inline)、[Atlas 950 计算柜](https://images.openai.com/static-rsc-4/0ILiChp5mnmQwHeOMOmvwTQblIBVdDC9hmT4PuL3P_v4MjHqWlAnZplKdBYZG5rbZMbSgUu4Qj3GDEQOVH-A97HznTg6U94UFmuBicXpCbWwQyW0IUCwDiu5uolgX4sguZarbNa_isNDpdDqmaH8BopYG8DSnhC1sH8wRvhdCzo?purpose=inline)、[Atlas 950 跨柜展陈（同一现场图）](https://images.openai.com/static-rsc-4/0ILiChp5mnmQwHeOMOmvwTQblIBVdDC9hmT4PuL3P_v4MjHqWlAnZplKdBYZG5rbZMbSgUu4Qj3GDEQOVH-A97HznTg6U94UFmuBicXpCbWwQyW0IUCwDiu5uolgX4sguZarbNa_isNDpdDqmaH8BopYG8DSnhC1sH8wRvhdCzo?purpose=inline)
- Helios 与 TPU　[Helios · AMD，Tom’s Hardware 所载](https://images.openai.com/static-rsc-4/K4TF7lBytNNC31Fg6nrb-_qxDn85MawVXUBSkvluzVmkI4e0k_db4Un7Pt7GQJvxkge_pguflJmYrHJydPmLwApATPMaSe3ZOOkv8BfiBKDguyDYl1vNwrOy35U_aoVh0w6LLEEqRT9g7lIx0P3rSLpA9S1a7wjcJaqXFSlrC44?purpose=inline)、[Ironwood · Google Cloud](https://images.openai.com/static-rsc-4/lixoIqzrZtT1_bpxzSTNC13l_mAQ97n5QKY9wYOcyhS_Pw2n9lU1B4n7awLlolIxDjinxXVYhKoEaUWhd6sB22LnxVkEE1pDNvoAB_vZCMOdY-Qrpaiem6ZJ-Pdxez3Jmvxk8MEXX3pYExmsW6raZw6TKYh0BkIbs3qs4srknBE?purpose=inline)、[TPU v4 光路 · 博客园转载](https://images.openai.com/static-rsc-4/zR5qxKZcMXPpWkbDarLzEOKzJAnDREuoZta-ByJSnT-L7qLTWzWz7iL3ipcUB8mFGebOdklYWPgWp-gasB1DOuAx1yCaqZmtC9clEWaFQnNPBeWk5mweMXaYY0l9m9GsQsHjk8RE2fCTXpO38q3EfBaF-U08OA1kgFRtpVTRQWg?purpose=inline)
:::

## 参考与引用

1. []{#ref-1}**硬件手册** NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，DGX H100/H200 User Guide
2. []{#ref-2}**硬件手册** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)，NVIDIA DGX GB Rack Scale Systems User Guide
3. []{#ref-3}**产品规格** 华为，[Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)
4. []{#ref-4}**系统论文** Zuo 等，[Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/html/2506.12708v2)，arXiv:2506.12708v2，2025
5. []{#ref-5}**课程视频** ZOMI酱，[AI 服务器爆炸图鉴！了解 AI 服务器/GPU服务器长什么样子！](https://www.bilibili.com/video/BV1DktBzLEvb/)
6. []{#ref-6}**技术文章** NVIDIA，[NVIDIA GB200 NVL72 Delivers Trillion-Parameter LLM Training and Real-Time Inference](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/)
7. []{#ref-7}**系统文档** NVIDIA，[Overview](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/overview.html)，MNNVL User Guide
8. []{#ref-8}**技术文章** NVIDIA，[Achieving Peak System and Workload Efficiency on NVIDIA GB200 NVL72 with Slurm Block Scheduling](https://developer.nvidia.com/blog/?p=116606)
9. []{#ref-9}**硬件手册** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)，NVIDIA DGX VR NVL72 User Guide
10. []{#ref-10}**架构说明** NVIDIA，[NVIDIA Vera Rubin POD: Seven Chips, Five Rack-Scale Systems, One AI Supercomputer](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer/)，2026
11. []{#ref-11}**工程文档** 华为云，[A5超节点介绍](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html)，2026-12-15
12. []{#ref-12}**工程文档** 华为云，[A5的组网拓扑](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html)，2026-12-15
13. []{#ref-13}**产品发布** 华为，[华为发布新一代算力底座，为世界提供新选择](https://www.huawei.com/cn/news/2026/3/mwc-superpod-ai)，2026-03-02
14. []{#ref-14}**产品发布** Huawei，[Huawei Launches the World's First NPO-based SuperPoD – the Atlas 960E SuperPoD](https://www.huawei.com/en/news/2026/9/hc-ascend960-supernode)，2026-09-17
15. []{#ref-15}**参考设计** AMD，[AMD Helios™](https://www.amd.com/en/products/rackscale-solutions/helios.html)
16. []{#ref-16}**系统论文** Jouppi 等，[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/abs/2304.01433)，ISCA 2023，arXiv:2304.01433
17. []{#ref-17}**架构说明** Google Cloud，[From silicon to softmax: Inside the Ironwood AI stack](https://cloud.google.com/blog/products/compute/inside-the-ironwood-tpu-codesigned-ai-stack)
18. []{#ref-18}**产品规格** 新华三，[H3C UniPoD S80000 超节点](https://www.h3c.com/cn/Products_And_Solution/Server/H3C/Products/GPU_Server/Products_Series/Application_Optimization_GPU/S80000/)
19. []{#ref-19}**技术发布** 新华三，[新华三亮相2025开放数据中心大会 以超节点加速智算基础设施演进](https://www.h3c.com/cn/d_202509/2641760_30008_0.htm)，2025
