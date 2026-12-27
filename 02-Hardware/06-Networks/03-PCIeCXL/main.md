<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.3 PCIe 与 CXL 互联架构 (DONE)

训练时，服务器通常会一边计算当前这批样本，一边从存储中读入下一批。两件事能重叠，GPU 就可以少等一会儿。可在一台八卡服务器上，提前加载样本有时反而会拖慢当前的训练步。问题可能出在 GPU 接收数据的最后一段路上。

样本要从存储写入显存，梯度要在 GPU 与网卡之间传输，GPU 之间还要交换激活。三笔数据的来源和用途各不相同，途中却可能经过同一个端口。**它们是否在同一时间、沿同一方向占用这段链路？** 这决定了预取能否真正节省时间。

## PCIe 在 AI 系统中的角色

如果 GPU 之间经 NVLink 交换激活，样本和梯度还会争用带宽吗？会。存储、网卡和 host 仍可能经同一条 PCIe 链路访问 GPU。若问题变成本地内存放不下所有数据，还要考虑能否通过 CXL 扩展 host 可寻址的内存，以及哪些处理器有权访问它。

### PCIe AI 节点与现代 AI 超节点 {#节点内部互联与拓扑}

多个设备共用一颗 PCI Express（PCIe）交换芯片，GPU 就可以通过同一组接口访问不同的设备。代价是发往不同目的地的数据在分流前可能先要排队。以 Astera Labs 的八卡参考设计 [[22]](#ref-22) 为例，@fig-scorpio (a) 中每张 GPU 卡通往 host、相邻 GPU 和后端网卡（NIC）的路径都先到达交换芯片。分图 (b) 还把部分端口留给本地存储。

![单颗 320 Lane 交换芯片的八卡拓扑，(a) 扩展 GPU 间的互联; (b) 接入本地存储-Astera Labs [[22]](#ref-22)](images/s4.png){#fig-scorpio width=100%}

例如，GPU 0 一边向 GPU 7 发送激活值，一边让网卡取走梯度。两笔数据会在交换芯片内分流，却要先挤过 GPU 0 的同一个发送口。若改成 SSD 把样本写入 GPU 0，样本走接收方向，PCIe 全双工链路允许两边同时工作。此时若接收梯度也要写入 GPU 0，争用又出现在接收方向。

换成 @fig-dual 的两颗 160 Lane 芯片，每组四张卡仍有就近的网卡。分图 (a) 两颗芯片之间没有直连，跨组流量必须另找平台允许的路径。分图 (b) 增加交换芯片间连接，却要在两端各花一组端口。多张卡同时向另一组的网卡发数据时，这条连接又成为共享资源。

![两颗 160 Lane 交换芯片的八卡拓扑，(a) 两组设备各自接入; (b) 两颗交换芯片之间增加直连-Astera Labs [[22]](#ref-22)](images/s5.png){#fig-dual width=100%}

把网卡分到两颗交换芯片下，可以让每组 GPU 就近发送。要是所有训练进程仍绑定第一组网卡，另一组的梯度就要跨组。多装一颗交换芯片，只在流量也能分散到新端口时才有帮助。这种以 PCIe 为主的方案仍适用于私有云推理节点、多芯片 NPU 板卡和没有专用计算接口的加速器。

**八张卡也可以分两套网络。** 对照 AMD ROCm 的两代平台图 [[2]](#ref-2) [[59]](#ref-59)，从 @fig-amdnode (b) 任意一张 MI355X 出发，红线经过哪里，黄线又经过哪里？

![两代 AMD 八卡平台，(a) MI300X 的模组互联; (b) MI350X 与 MI355X 的节点架构-AMD [[2]](#ref-2) [[59]](#ref-59)](images/amd-system.png){#fig-amdnode width=100%}

沿红线能直接数到七个计算对端。再沿黄色的 PCIe 5.0 x16 链路，穿过 Retimer 和板边连接器，才会到达 host 侧及可选的交换芯片。图中 GPU 0 给 GPU 7 的激活值可走 Infinity Fabric，网卡仍可通过 PCIe 取梯度。这样两笔数据不再平分同一个 PCIe 发送口，但仍可能同时读取源卡显存。判断瓶颈时，还要检查它们在芯片内部共享哪些资源。

**把计算域扩大到一整柜。** NVIDIA DGX GB200 和 GB300 NVL72 都用 18 个计算托盘容纳 72 颗 GPU。厂商的[两代托盘框图](https://docs.nvidia.com/dgx/dgxgb200-user-guide/dgxgb200-user-guide.pdf#page=14) [[57]](#ref-57) 分别见图 7 和图 8。先对照 [GB300 托盘俯视图和接线图](../05-NVLink/section.qmd#fig-compute) [[58]](#ref-58) 找到 GPU、CPU 和网卡，再用 @fig-compute-tray 比较这三类系统。

![三种系统的 GPU 互联、host 接入与网卡通路-Astera Labs、NVIDIA [[22]](#ref-22) [[57]](#ref-57) [[58]](#ref-58)](images/node-paths.png){#fig-compute-tray width=100%}

Grace CPU 通过 NVLink-C2C 连接本地 GPU。GPU 之间经 NVLink 和独立的 NVSwitch 交换托盘通信，即使对端在另一个计算托盘，也可以留在这个计算域。发往另一柜的数据则要经过网卡。每个计算托盘有四个集群网络端口，GB200 用 ConnectX-7，GB300 用 ConnectX-8，另外还配有 BlueField-3 DPU 和 NVMe SSD。托盘内的 PCIe 交换芯片与柜内的 NVSwitch 各有自己的端口预算。

三种架构的差别，落在**谁占用了 GPU 的 PCIe 端口**。高频的卡间同步可以转到专用计算互联，权重加载、网络收发和外围设备访问仍可能受 PCIe 限制。反过来，通信量较小的系统若用通用端口就能满足时限，可以把成本与功耗留给计算和内存。

### AI 加速卡与 I/O 硬件形态

要判断一条链路经过哪块板，先看加速器从哪里接入系统。PCIe 插卡（AIC）通过板边金手指接入主板或转接板，数据中心推理卡 [NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s/) [[62]](#ref-62) 就采用这种形式。@fig-boards (a) 中卸下外壳的插卡 [[47]](#ref-47) 露出了这排触点。分图 (b) 的 MI325X [[48]](#ref-48) 则采用开放加速器模组（OAM），(c) 所示的通用底板（UBB）[[49]](#ref-49) 通过板对板连接器接入这类模组。

[]{#fig-hgx}

![加速器插卡、模组与八卡底板，(a) PCIe 插卡的板边触点; (b) MI325X 模组; (c) UBB 2.0 的八组模组接口; (d) HGX B200 NVL8 底板 [[27]](#ref-27) [[47]](#ref-47) [[48]](#ref-48) [[49]](#ref-49)](images/accelerator-fit.png){#fig-boards width=100%}

AMD [MI300X 模组](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)和[八卡平台](https://www.amd.com/en/products/accelerators/instinct/mi300/platform.html) [[3]](#ref-3) 把八个 OAM 装在一块 417 mm × 553 mm 的 UBB 2.0 上。host 接口和卡间接口都能从模组引到底板。再看分图 (d) 的 HGX B200 [[27]](#ref-27)，同样是八卡，它用的是 SXM。照片能告诉我们模组装在哪里，判断两张 GPU 能否直接通信，还得看接线与访问权限。

**交换板在服务器的哪一层？** 沿 @fig-zion 从左往右看。Facebook Zion [[52]](#ref-52) 可以在 CPU 托盘与加速器托盘之间插入 Clear Creek。它用四颗 Gen4 交换芯片接入网卡和存储。右侧 Emerald Pools 自己还有四颗交换芯片。数服务器里的交换芯片和数一条路径经过的交换芯片，会得到不同的答案。

![Zion 系统的三类托盘，(a) Angels Landing host 托盘; (b) Clear Creek I/O 托盘; (c) Emerald Pools 加速器托盘-OCP [[52]](#ref-52)](images/zion-trays.png){#fig-zion width=100%}

在更大的系统里，交换芯片还可以集中装到独立托盘上。Meta Grand Teton 的[机械结构](https://www.opencompute.org/documents/grand-teton-switch-tray-specification-v1-0-pdf/#page=9) [[53]](#ref-53) 把网卡、存储与交换板放在一起。稍后会对着这块板，数一数八张加速卡还需要多少个 host 端口和外设端口。

## PCIe 芯片与交换架构

网卡能从显存读多快，既取决于网卡连在哪个端口，也取决于 GPU 内部能以多快的速度把数据送到这个端口。沿这条路从计算芯粒走到交换芯片，可以分清哪些带宽留在封装内，哪些带宽能供外部设备使用。

### 从 GPU Compute Die 到外部 I/O {#axi-d2d}

计算芯粒增加后，更多计算单元可以同时产生结果。这些结果要送到封装外，仍需汇入有限的 I/O 芯粒（IOD）。AMD ROCm [[2]](#ref-2) 的 @fig-dies (a) 给出了两种组合，左侧 MI300A 同时包含 CPU 芯粒和加速器计算芯粒（XCD），右侧 MI300X 有八颗 XCD。对照 CDNA 3 白皮书 [[1]](#ref-1) 的 [Figure 1、2](https://www.amd.com/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf#page=3)，可以辨认各颗 XCD 与下方 IOD 的连接。

[]{#fig-xcd}

![MI300 的封装与芯粒，(a) MI300A 与 MI300X 的封装布局; (b) I/O Die 连接计算芯粒和 HBM; (c) XCD 内部计算单元-AMD [[1]](#ref-1) [[2]](#ref-2)](images/mi300-views.png){#fig-dies width=100%}

从 @fig-dies (c) 的计算单元沿共享 L2 走到 (b) 的 IOD。每颗 XCD 通过 16 条各宽 64 B 的通道连接 IOD，合计宽 1024 B。每颗 IOD 上方有两颗 XCD，下接 Infinity Cache 和 HBM3 接口。这里给出的是封装内的数据宽度，估算对外吞吐还得查实际启用的 PCIe 端口。

MI300X 使用 AMD 自己的 Infinity Fabric。白皮书第 15 页指出，IOD 上的多用途链路可配置为 PCIe 5.0 x16。这里要区分两段传输。计算芯粒把结果写进 HBM 时可能已经跨过一次 Die 边界。之后若负责搬运的引擎和 HBM 控制器都在 I/O Die 一侧，向外发送同一块数据时就可以就地取数。

**跟踪一份 64 MB 激活值。** 回到 @fig-scorpio 的 PCIe 节点，假定 GPU 0、GPU 7 已开通对等访问（Peer-to-Peer，P2P）。以下用独立 I/O Die 举例，实际产品也可以把这些模块放在同一颗 Die。GPU 0 产生连续的 BF16 张量，大小为 $8192\times4096\times2=67{,}108{,}864$ B。算例中 KB、MB、GB 分别按 $2^{10}$、$2^{20}$、$2^{30}$ B 换算，带宽按 $1\ \mathrm{GB/s}=10^9\ \mathrm{B/s}$ 计算，产品标称容量沿用厂商口径。

![跨 GPU 传输 64 MB 激活的数据路径](images/activation.png){#fig-chiplet width=100%}

一块计算结果刚在寄存器里产生时，网卡还读不到它。@fig-chiplet 顶端的 AI Core 先把结果累积在寄存器或片上 SRAM，再按程序约定的布局写出。只要待搬运的数据连续，搬运引擎就只需知道地址和长度，无须理解张量的行列。图中两次 HBM 写入分别发生在哪里，决定了下一层开始前需要等待哪些操作。

1. **产生与驻留，① 至 ③。** 计算芯粒（Compute Die）的缓存按行处理访存，片上网络（NoC）把请求送往负责该地址的内存控制器。图中内存控制器在 I/O Die，写出的数据要经两侧 Die-to-Die（D2D）适配器和物理层接口（PHY）跨过封装内的连接，才能进入 HBM。此时数据仍在 GPU 0 上。
2. **发起与搬运，③ 至 ⑤。** 驱动事先建立对端地址映射，提交描述符并设置依赖。等生产者的写入对直接内存访问引擎（DMA Engine）可见，DMA 才按地址读回数据、发起对等写。I/O NoC 把数据送到协议桥，PCIe 控制器组织事务，PHY 把链路层交下来的内容串行送上各条 Lane。信号经过封装引脚和板上走线，途中可能还有连接器和 Retimer。
3. **交换与消费，⑥ 至 ⑦。** 独立交换芯片接收分组，按目标地址选择出口，缓冲并调度可发送的数据。第二条 PCIe 链路把它送到 GPU 7。接收控制器把对等窗口内的地址映射到本地缓冲区，经 NoC 和内存控制器写入 HBM。等写入对消费方可见、同步依赖满足，GPU 7 的 AI Core 才能安全读取。若片上缓存未命中，内存控制器从 HBM 取回的数据还要经 I/O NoC 和 D2D 送回计算芯粒。

若下一层在 1.5 ms 后要用到这份数据，应该从源缓冲区就绪计到目标任务可读。只量 DMA 提交到返回的时间，会漏掉交换队列里的数据和接收端的等待。只量板上链路，也看不到目标计算芯粒从 HBM 读回数据时的开销。

**在芯片和封装内，地址怎样传到 I/O Die？** 在一类通用设计中，AXI [[46]](#ref-46) 用一次突发请求描述一段连续访问，片上网络（NoC）把请求送到对应端口。若其他缓存可能持有更新的副本，还需要 CHI 等协议传递一致性请求。跨 Die 时，两端必须约定哪些信息跟着数据一起传。

同一笔写入，在哪颗芯粒上才成为 PCIe 请求？这决定了在封装内观察到的流量能否直接按 PCIe 报文计数。Synopsys 的通用 UCIe 协议栈 [[4]](#ref-4) 在 @fig-ucie 中给出两种接法。一种把 AXI 或 CHI C2C 事务通过 Streaming 送入 I/O Die，再由协议桥生成 PCIe 请求。另一种在计算侧就生成 PCIe 或 CXL 流量 [[5]](#ref-5)，I/O Die 接手外部链路。两种划分都不能直接套到 MI300X 上。

![UCIe 适配器承载的 Streaming、CXL 与 PCIe 协议-Synopsys [[4]](#ref-4)](images/ucie.png){#fig-ucie width=54%}

[]{#pcie-协议栈与事务传输}

**把同一个 4 KB 块推过去，或让对方拉回来。** 固件、操作系统和驱动先通过根复合体（Root Complex，RC）枚举交换桥与设备，配置设备地址窗口（BAR）和沿途的桥窗口，再建立允许 P2P 的地址映射 [[23]](#ref-23)，完成控制面的配置。之后只需按任务提交地址和长度，数据面就能在硬件中反复搬运，CPU 无须逐包处理。

- **源端主动写。** GPU 0 的 DMA 从显存取出 4 KB，控制器把地址和有效数据拆进若干 Memory Write（MWr）事务层包（TLP）。普通 Posted Write 没有逐笔返回的事务层完成包。GPU 7 何时能使用这 4 KB，取决于写入顺序、可见性和完成通知。
- **接收端主动读。** GPU 7 发出带地址的 Memory Read（MRd），GPU 0 从 HBM 读出数据，用带数据的完成包（CplD）返回。GPU 7 用 Tag 匹配在途请求 [[7]](#ref-7)，把返回的数据写入目的缓冲区。请求和数据走相反方向，交换芯片只需识别事务与路由信息。

读写两种情况下，PCIe 控制器都要组织事务并管理链路，PHY 负责把链路数据变成串行信号。控制器怎样接到片内总线，可看 AMD PG194 [[6]](#ref-6) 的 [Figure 1](https://www.xilinx.com/support/documents/ip_documentation/axi_pcie3/v3_0/pg194-axi-bridge-pcie-gen3.pdf#page=8)。对照 Altera 用户指南 [[8]](#ref-8) 的[请求头格式](https://cdrdv2-public.intel.com/654377/ug_pci_express_10_1.pdf#page=301)，还可以看到控制器要填写哪些字段。AMD 的示例是 FPGA Gen3 桥接 IP，只用于说明接口分工。封装和物理链路的实现分别见 [5.10 节](../../05-Chips/10-Chiplets/section.qmd)与 [6.2 节](../02-PhysicalLayer/section.qmd)。

### PCIe Switch 芯片与板卡架构 {#pcie-switch-硬件架构}

一颗交换芯片要接多少设备？先把 GPU、host、网卡和存储各自需要的端口列出来，再把端口宽度相加。芯片的 Lane 数给出可分配的物理通道总数，Port 数和允许的拆分方式决定哪些插槽能同时接出来。例如 x16 需要 16 条 Lane，却只占一个端口。

**为什么用四颗交换芯片？** 沿 Grand Teton 规范 [[53]](#ref-53) 的[端口接线](https://www.opencompute.org/documents/grand-teton-switch-tray-specification-v1-0-pdf/#page=10)看，托盘接八张加速卡、八个 OCP NIC 3.0 和十六块 E1.S SSD。四颗 Broadcom PEX89144 [[14]](#ref-14) 各有 144 条 Gen5 Lane。沿 @fig-teton 从两条 CPU 连接向下数，每颗还接两张加速卡、两张网卡和四块 SSD。三类 x16 连接各占 32 条，加上四条 x4，共用 112 条。余下 32 条未计入这些数据口，其中 PEX0 另用 x4 管理加速器托盘。

![Grand Teton 的 PCIe 交换分区与 144 条 Lane 分配-Meta、Broadcom [[14]](#ref-14) [[53]](#ref-53)](images/grand-teton.png){#fig-teton width=100%}

物理上接到同一颗交换芯片，也未必能互相访问。在 Synthetic Mode 下，片内管理核（MCPU）建立两个虚拟交换分区（Virtual Switch Partition）。从左侧 Root Port 枚举，只能看到本分区的一张加速卡、一张网卡和两块 SSD。左侧加速卡向同侧网卡发送数据，仍要检查对端映射和 ACS 策略。若改发给右侧加速卡，还要确认两个分区之间有可路由、已授权的访问窗口。

**管理面如何改变数据面的可达性？** Broadcom PEX89000 [[13]](#ref-13) 在 Base 模式下可关闭嵌入式 Arm CPU，作为普通扇出交换芯片运行。切到 Synthetic 模式，Arm CPU 运行固件，利用片上 RAM 为各 host 构造可枚举的层级，分配端口、物理功能或虚拟功能，并处理热插拔和错误事件。建立路由后，数据面硬件按配置转发 TLP，管理核无须逐包执行拷贝。

例如把 GPU 0 至 3 和一张 NIC 分给 host A，其余设备分给 host B。分区决定各自能枚举和访问的资源。两个独立的 PCIe 地址域需要通信时，可通过非透明桥（NTB）设置对端窗口及地址转换，限定允许穿越的范围。两边可以各自使用相同的总线号，不能直接把 A 的总线地址交给 B 使用。分区提供可见性边界，内部缓冲、链路和带宽配额还需分别核查。

**两个源同时写向 GPU 7，谁先通过？** 以 Marvell Structera S 50256 [[11]](#ref-11) 为例，假设 GPU 0 与 GPU 7 分别接到 @fig-fabric 左上和左下的 x16 端口。沿一笔写入从入口看到出口，可以找到三处可能等待的地方。

![Structera S 50256 的端口、共享存储与调度-Marvell [[11]](#ref-11)](images/s50256.png){#fig-fabric width=70%}

1. **入口与路由。** 在 PPL0（Port Logic）一侧，GPU 0 依据相邻端口通告的 Posted Header 和 Posted Data 信用发送。包处理单元（PPU）结合地址窗口、分区和转发策略确定目标出口。这里假设出口为端口 7。
2. **缓冲与调度。** 端口 7 忙时，需要有地方保存等待的包。图中的 MMF（Shared Multi-bank Memory Fabric）把共享缓冲分成多个存储体，便于不同端口并行存取。多个访问集中在同一存储体时，内部带宽也可能成为约束。虚拟输出队列（VOQ）按目标出口区分待发工作。若 GPU 0 紧接着还有一包发往空闲的 NIC，调度器 SCH 可以在顺序规则允许时先选这条队列，减轻队首阻塞。
3. **出口与背压。** 端口 7 一侧的 PPU7、PPL7 对应发往 GPU 7 的处理与链路接口。即便调度器已选好数据，出口也要有对端授予的信用。GPU 7 暂停接收，相关队列就会积压，入口释放缓冲并返还信用的速度随之下降。再加一张卡同时写 GPU 7，两条流最终仍要分同一个出口。

交换芯片的管理与服务单元负责配置和维护，具体的仲裁策略取决于实现。即使交换结构允许多对设备同时满速传输，两个源写向 GPU 7 时仍得共享同一个出口。把 GPU 7 移到较空闲的交换芯片下之前，还需确认新路径不会引入更窄的公共上行。

板上有两个插座，能否同时满速使用？先从封装丝印认出交换芯片，再对照原理图确认每条 Lane 的去向。@fig-asic (a) 以 PLX PEX8747 [[15]](#ref-15) 为例展示了丝印。(b) 和 (c) 是另一块板的两面。对照 Antmicro 原理图 [[16]](#ref-16)，右侧方形器件 U4 是 PI7C9X3G606GP。翻面能看到两个 M.2 插座，其中一路 x2 可在第二个 M.2 与 OCuLink 之间切换，两者的带宽不能相加。

[]{#fig-board}

![PCIe 交换芯片与扩展板，(a) PEX8747 封装; (b) 板卡正面的交换芯片; (c) 背面的 M.2 接口 [[15]](#ref-15) [[16]](#ref-16)](images/pcie-views.png){#fig-asic width=100%}

Microchip 的 [Switchtec PFX Gen5 封装与型号表](https://ww1.microchip.com/downloads/aemDocuments/documents/DCS/ProductDocuments/Brochures/Switchtec-PFX-Gen-5-Sell-Sheet-00003776.pdf) [[50]](#ref-50) 和[评估板](https://ww1.microchip.com/downloads/en/DeviceDoc/00003835.pdf#page=1) [[51]](#ref-51) 展示了两个层次。PM50052 的 52 指 Lane 数。评估板把交换芯片放在 RC 与端点之间，给链路配上连接器、时钟和供电。

[HighPoint Rocket 1608A](https://www.highpoint-tech.com/nvme-switch-aic/gen5/rocket-1608a) [[17]](#ref-17) 采用 PEX89048 [[18]](#ref-18)，用掉 $16+8\times4=48$ 条 Gen5 Lane。八块 NVMe SSD 各接 x4，却共享一条通往 host 的 x16。八盘同时读，若上行有效带宽为 55 GB/s，均分后每盘只有 6.875 GB/s。

Astera Labs 的 Scorpio P-Series [[19]](#ref-19) 也能独立做成交换板。NVIDIA、Wistron 与 Astera Labs 在 [MGX 服务器演示](https://www.asteralabs.com/videos/optimizing-nvidia-mgx-platforms-with-scorpio/) [[20]](#ref-20) 中展示了平台集成。[交换板近景](https://www.asteralabs.com/videos/nvidia-gtc-2025-scorpio-switch-board-for-the-mgx-platform/) [[21]](#ref-21) 用来辨认连接器，开篇的两种接线则是厂商应用方案，不能据此反推演示机的端口分配。

<details>
<summary>查看硬件演示 · Rocket 1608A 与 Scorpio MGX 交换板</summary>
<div style="display:flex;gap:1rem;flex-wrap:wrap;margin:0.75rem 0">
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/9jGkHCypitc" title="HighPoint · M.2 安装与板卡接口" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=9jGkHCypitc">HighPoint · M.2 安装与板卡接口</a></div>
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/uR1AziVF7ko" title="Astera Labs · MGX 交换板" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=uR1AziVF7ko">Astera Labs · MGX 交换板</a></div>
</div>
</details>

### PCIe 拓扑与带宽瓶颈 {#多加速器拓扑与带宽瓶颈}

**先算端口，再算总带宽。** 回到 @fig-scorpio，把下面这组假想设备接到一颗芯片上。它们需要的 Lane 数是多少？

假设采用 Gen5，八张 GPU、两条 CPU 连接、四张 NIC 都用 x16，八块 SSD 各用 x4，交换芯片需要 22 个端口，共计

$$
L_{\mathrm{total}}=8\times16+2\times16+4\times16+8\times4=256.
$$

这份预算恰好用完 256 条 Lane，却不能照单接到 S 50256 上。简报列出 16 个 x16 或 32 个 x8 口，没有列出这里需要的 x4 拆分。若另加存储交换芯片，SSD 就会共享新的上行。简报的最高 2 TB/s 交换容量也要与单向有效载荷分开看。单按 Gen5 原始线速相加，256 条 Lane 单向为 1024 GB/s，双向合计为 2048 GB/s。

假设找到支持该拆分的芯片，内部交换足够快，各 x16 单向有效带宽为 55 GB/s，端点与路由都允许相应操作。不同流量会先打满不同端口。

| 同时传输的内容 | 首先受限的资源 | 单向合计上限 | 均分结果 |
|:--|:--|--:|--:|
| 两个 host 端口各供四张 GPU | 2 个 host 端口 | 110 GB/s | 每卡 13.75 GB/s |
| 四对互不重叠的 GPU 单向复制 | 4 个发送口和 4 个接收口 | 220 GB/s | 每对 55 GB/s |
| 每两张 GPU 向一张 NIC 写 | 4 个 NIC 接收口 | 220 GB/s | 每卡 27.5 GB/s |

第三行若把八张卡都绑到同一张 NIC，合计就只剩 55 GB/s。改变设备亲和性可以改变满载的出口，物理 Lane 数始终没变。

厂商资料往往同时给出 Lane 数、可配置端口数和应用拓扑。以 @fig-pex [[12]](#ref-12) 为例，分图 (a) 的两颗 PEX88000 分别接入 host，分图 (b) 则在 GPU 和 NIC 所在的下层交换芯片与上层之间增加了交叉连接。在多 host 系统中还需要配置设备归属和 I/O 共享关系，不能按一棵透明桥树任意选路。

![PEX88000 的两种应用，(a) 多 host 共享 I/O; (b) 多级交换扩展-Broadcom [[12]](#ref-12)](images/pex.png){#fig-pex width=55%}

把上层交换芯片、中间级联端口和两端设备放到同一张路径图上。每条级联链路都要在两端各占一个端口。与 @fig-dual 的两组直连相比，经上层芯片跨组多走一跳，也多了与其他组汇合的机会。判断加一颗芯片能否带来额外带宽，要看它是否给最拥挤的方向增加了独立出口。

**同一条 x16 有几种带宽？** @fig-budget 把每代链路的原始单向速率与两档网卡放在同一条数轴上。PCIe 5.0 每条 Lane 为 32 GT/s，十六条合计 $32\times16/8=64$ GB/s。PCIe 6.0 和 7.0 的标称速率已包含多电平信号带来的比特率变化 [[10]](#ref-10)，无需再乘二。

![PCIe x16 与网卡端口的单向标称速率](images/io-budget.png){#fig-budget width=100%}

PCIe 5.0 x16 扣除 128b/130b 编码后只剩约 63.02 GB/s。PCIe 6.0 x16 原始带宽为 128 GB/s，扣除固定的链路开销后，留给 TLP 的上限是 118 GB/s。两者还要扣除包头、流控和空闲时间。以下用 **55 GB/s** 作为一条 Gen5 x16 的教学有效带宽。64 MB 激活值独占端口需要 1.22 ms，若还要满足 1.5 ms 的时限，留给启动、排队与同步的时间就只剩 0.28 ms。

<details>
<summary>从链路开销推算 PCIe 6.0 的有效空间</summary>

从 @fig-phy-flit (a) 可以算出 PCIe 6.0 x16 的 TLP 区域上限为 $128\times236/256=118$ GB/s。看分图 (b) 的 x8 字节布局，第一行分发字节 0 到 7，第二行分发 8 到 15。同一列相邻的两个字节相隔 8 个位置。接收端按 FLIT 边界重组这些字节，再检查完整性。即使错误只集中在一条 Lane 上，也可能触发整个 FLIT 的重放。

![PCIe 6.0 的 FLIT 传输，(a) 256 B FLIT 的字段布局; (b) 字节在八条 Lane 上的分发-PCI-SIG [[9]](#ref-9)](images/flit-lanes.png){#fig-phy-flit fig-alt="上方标出 256 B FLIT 内的各类字段，下方按八条 Lane 展开字节顺序"}

对照 PCI-SIG 讲座第 16 页的[重放示例](images/flit.png) [[9]](#ref-9)，事务包可以跨越 FLIT 边界。236 B 的 TLP 区域还有包头和填充，因此 118 GB/s 仍高于应用能拿到的速率。

</details>

**升级插槽后，端到端能快多少？** 假设某条路径依次经过一条 512 bit、1 GHz 的 AXI 通道、96 GB/s 的跨 Die 接口、160 GB/s 的 I/O Die 和外部 PCIe。片内通道每拍最多传 64 B。把外部有效带宽从 55 换成 112 GB/s，端到端上限只会从 55 升到 64 GB/s。再增加一条同样的 AXI 通道，瓶颈才移到 96 GB/s 的跨 Die 接口。若 DMA 就在连接 HBM 的 I/O Die 上，这次搬运可能绕过前两段，取最小值前先确认数据实际经过哪些接口。

对任意拓扑，把每一跳拆成两条有向边。记流 $f$ 经过的边集合为 $P_f$，有效速率为 $b_f$，边容量为 $C_e$。所有可行的同时传输都满足

$$
\sum_{f:e\in P_f} b_f \le C_e,\qquad
U_e=\frac{\sum_{f:e\in P_f} b_f}{C_e}.
$$

若一次交换中每条流携带 $D_f$ 字节，忽略启动和依赖，仍有一个无法突破的时间下界

$$
T_{\mathrm{round}}\ge
\max_e\frac{\sum_{f:e\in P_f}D_f}{C_e}.
$$

例如，一条上行先后服务四张卡。即使四个下行各有 55 GB/s，只要四份数据都从同一条上行经过，整轮时间就必须按四份字节相加。若链路一边发送一边接收，反向数据则单独累计。这个下界忽略流量到达时刻和算子依赖，适合先排除无论如何都赶不上的方案。

长流能跑满，不保证小消息能及时到达。令 $H$ 为沿途经过的交换芯片数（Switch Hop），$t_i$ 为第 $i$ 跳的固定转发开销，$q_i$ 为它等待出口的时间。若沿途可以流水转发单向消息，最后一个字节到达的时间可近似为

$$
T_{\mathrm{msg}} \approx t_{\mathrm{src}}+
\sum_{i=1}^{H}(t_i+q_i)+\frac{S}{B_{\mathrm{path}}}+t_{\mathrm{dst}}.
$$

直通转发（Cut-through）允许读出路由信息后就启动下一跳。存储转发（Store-and-forward）要等一整个包，首包每跳还要等相应的收包时间。多包流水时不能把整个 Tensor 的 $S/B$ 重复加到每一跳。若做非流水读，还需另计反向请求与等待完成的开销。

## AI 系统中的 PCIe 数据通路

[6.1 节](../01-NetworkModel/section.qmd)给出了每次通信的数据量和允许时限。现在给 @fig-workloads 中的每条流再标两个量，**经过哪个端口，走哪个方向**。同样一份梯度，接收时可能推迟权重加载，发送时却可能和权重加载并行。

![大模型计算中的节点内数据路径](images/workloads.png){#fig-workloads width=100%}

### host-GPU 与 GPU-SSD 数据搬运 {#训练推理与多模态的数据通路}

样本从 SSD 读入显存时，可以先送到 host 内存，再由 GPU 取走，也可以在平台支持时走设备间的对等路径。两种走法在哪一段开始分开？@fig-server 中的两颗 CPU 分别连接本地 DRAM，每侧画出根复合体的一个根端口（Root Port，RP），接到交换芯片朝向 host 的上行口。GPU、网卡和 NVMe SSD 则连在不同下行口。

![双路八卡节点的 PCIe 上行共享](images/server.png){#fig-server width=100%}

沿左半边看，GPU 0 加载 CPU 0 本地的权重时，数据依次经过内存控制器、RC、RP、Switch 0 和 GPU 的 PCIe 控制器，最后进入高带宽内存（HBM）。把目标换成 GPU 3，最后一段链路变了，RP 到 Switch 0 这一段没变。若改从 CPU 1 的 DRAM 取数，还要经过图上方的处理器间互联。非一致内存访问（NUMA）带来的远近差异，在 DMA 读取 host 内存页时同样存在。

“上行端口”描述端口在树中的位置。host 到设备（H2D）的数据通过这个端口**向下**传输，设备到 host（D2H）的数据则向上。PCIe 是全双工链路，两个方向可以同时工作。统计多卡流量时，应当为每个方向各记一笔。

**Dense 权重与稀疏查表。** 按 [全书参考模型 V1.2](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md)，LLMSys-50B Dense 有 50,416,609,280 个 Backbone 参数。BF16 权重约 $100.83\times10^9$ B，沿一条 55 GB/s 的路径加载，至少需要 1.83 s。若权重常驻，这笔传输开销只在启动时发生。若每一步都要从 host 重新读取相同的权重，单靠扩大 host 可用内存就无法维持交互式生成。两个参考模型还各有独立的 80B 参数 N-gram 表，默认在 host DRAM。BF16 表占 $160\times10^9$ B，但每个文本 token 只取四行，每行 512 个元素，共 4096 B。分散的地址、请求并发和预取时机对这类访问尤其重要。

**训练数据与训练状态。** 假设每个训练步需从 host 输入 $10^9$ B 数据，步间隔为 100 ms，平均需要 10 GB/s。如果数据可提前准备，就有机会通过双缓冲与上一轮计算重叠。若同一时刻还在执行梯度通信、写出检查点或从 host 取回优化器状态，需要把它们分别计入经过的有向链路。

**如果数据直接来自存储呢？** @fig-io-directions 把同一张 GPU 的两条入站路径和两条出站路径对齐。先只看上半图，沿箭头找到两笔数据汇合的位置。

![GPU 端口的双向数据流，(a) 加载权重; (b) 接收梯度; (c) 发送梯度; (d) 写出检查点](images/io-directions.png){#fig-io-directions width=100%}

**GPU 从 SSD 读权重，谁来写显存？** 对照 @fig-scorpio (b)。在 GPUDirect Storage [[26]](#ref-26) 支持的本地直达路径上，软件提交 NVMe 读命令，SSD 控制器从介质取数，再发出携带权重的 PCIe MWr，经交换芯片写入映射好的 GPU 缓冲区。应用看到的是一次文件读，GPU 端口看到的却是入站写。若文件系统、驱动、对齐或拓扑条件不满足，传输可能经过暂存区。验证时可固定文件和读粒度，同时测量数据到达显存的时间与 host DRAM 流量。

假设每 20 ms 要读入 1 GB 权重，存储阵列至少要持续提供 53.69 GB/s。若通往 GPU 的交换出口只能提供 55 GB/s，传完权重就要 19.52 ms。此时接收网卡再向**同一张 GPU** 写入 64 MB 梯度，两批数据共需至少 $(1024+64)\times2^{20}/(55\times10^9)\approx20.74$ ms。若改成网卡从 GPU **读取**梯度，大块载荷就走反方向。全双工链路的两个方向要分开算，不能把这两笔流量照样相加。

**写出检查点时，争用换到了另一侧。** 假设训练每秒写出一个 1 GB 分块，平均只占 1.07 GB/s。若显存缓冲区必须在 20 ms 内腾空，存储侧就得以至少 53.69 GB/s 接走这批数据。再对照下半图，恰好就绪的梯度与检查点都在读同一张卡。两笔数据的最后期限若重叠，就该先检查这张卡的发送口。

**把通信放回模型的时间表。** 下面沿用[参考负载 W09 至 W12](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/reference-workloads.yaml) 的输入规模。模块如何分卡、每次通信能用多久，先给出一组便于复算的部署假设。

**视频 Diffusion。** 按 LLMSys-Video 的 5 秒、24 fps、720×1280 算例，经过时间 4 倍、空间各 8 倍的压缩，单样本 Latent 的五维形状为 $[1,16,30,90,160]$。BF16 下是 13,824,000 B。若算子在 GPU 上、暂存区在 host DDR，单向跨 PCIe 就需 251.35 μs。每步若只留 0.5 ms 给往返，连两次传输都容纳不下。若 30 步去噪每步都串行写出并读回，累计 829,440,000 B，55 GB/s 下至少占用 15.08 ms。

**流式语音。** 语音生成卡每秒给 host 侧解码器发送 50 个音频 token，假设用单个 16 bit 编号表示一个 token，10 秒合计只有 1000 B。若每 20 ms 都要交付一个编号，攒满 4 KB 再做 D2H 会让整段语音都等在队列里。此时要量的是编号产生到解码器收到通知的时间，包括写入 host 环形缓冲区和唤醒线程的延迟。

### GPU-NIC 与 Scale-Out 通信

**GPU 把梯度发往另一台机器，数据走哪条路？** 在 @fig-scorpio (a) 找到与 GPU 同挂一颗交换芯片的网卡。启用 GPUDirect RDMA [[25]](#ref-25) 后，发送端 NIC 用 MRd 读取显存，GPU 经 CplD 返回梯度。接收端 NIC 可用 MWr 写入目标显存。先检查两端的 P2P 路径与可用带宽，谁提交请求、何时可用数据见 [6.9 的 GPU-NIC 数据通路](../09-RDMANIC/section.qmd#rdma-基本概述)。

**800G 网卡能从这张 GPU 拿到多少数据？** 回看 @fig-budget。400 Gb/s 与 800 Gb/s 分别折合单向 50 和 100 GB/s。即使完全不计开销，网卡若只有一条 Gen5 x16 host 接口，最多也只得到 64 GB/s。换成 Gen6 x16，原始上限提高到 128 GB/s。还要检查 GPU 一端的代际、途经的交换上行和实际请求并发，才能判断能否持续供数。

设每个 100 ms 训练步有一个 64 MB 梯度桶，平均只需 0.67 GB/s。若这个桶在步尾才就绪，只剩 1.5 ms，单是 GPU 到 NIC 就要求 $64\times2^{20}/0.0015\approx44.74\times10^9$ B/s。400 Gb/s 网口的单向线速折合 50 GB/s。即使取数和发包充分流水，若网卡最多维持 32 个 512 B 请求在途，往返耗时 0.5 μs，供数上限也只有 $32\times512/500=32.768$ GB/s。网卡拿齐数据也至少要 2.048 ms。此时换更快的网口无法追回延迟。

换成推理服务，Prefill 卡完成一个请求后，若要在 5 ms 内交给另一台机器的 Decode 卡 256 MB KV Cache，单向至少需要 53.69 GB/s。这个目标已经超过单口 400G 的线速。分批传送能否奏效，取决于首批数据能提前多久就绪。这里先算显存与网卡之间的开销，跨机网络与网卡实现见 [6.8 节](../08-IBEthernet/section.qmd)和 [6.9 节](../09-RDMANIC/section.qmd)。

真实机器上，四张卡未必共用一个根端口。在 NVIDIA DGX A100 的整机拓扑 [[28]](#ref-28) 中，沿每颗 CPU 向下能找到两条通向 GPU 交换芯片的分支。@fig-branches 按这四个局部连接域重新分组。每组两张 GPU、两张网卡和 NVMe 共用一颗交换芯片。图中只数连接这些分支的根端口，整机还有其他 I/O 连接。

![DGX A100 的四组 PCIe 连接-NVIDIA [[28]](#ref-28)](images/branches.png){#fig-branches width=100%}

先选一张 GPU 和同组 NIC。若两端允许对等访问，网卡取走梯度时可以在这一组内完成转发。换成同一颗 CPU 下另一组的 NIC，数据就可能上行至根复合体再下行，甚至需要 host 暂存。换到另一颗 CPU 一侧，还要检查跨处理器路径。给训练进程绑定网卡时，值得先确认这三种位置关系。

<details>
<summary>在实机上核对 GPU、网卡与父桥</summary>

在 Linux 服务器上，可以先用以下只读命令 [[24]](#ref-24) 把实机端口和拓扑图对齐。将示例设备地址替换为实际的域、总线、设备和功能号，并沿父桥向上逐跳检查。最后两条用于安装了相应 NVIDIA 工具的机器。

```bash
lspci -D -t
lspci -D -s 0000:41:00.0 -vv | grep -E 'LnkCap:|LnkSta:|DevCtl:|MaxPayload|ACSCtl:'
cat /sys/bus/pci/devices/0000:41:00.0/numa_node
nvidia-smi topo -m
nvidia-smi topo -p2p r
```

把 `lspci` 的父桥与 @fig-branches 中的分组对齐。`nvidia-smi topo -m` 中，`PIX` 表示至多经过一颗 PCIe 桥接芯片，`PHB` 表示经过 host bridge，`SYS` 还要经过 NUMA 节点间的处理器互联。核对 `LnkCap` 与 `LnkSta`，区分端口能力和已协商速率。再固定 host 内存页所属 NUMA 节点、传输块长与方向，预热后分别测单卡、四卡并发、单对以及两对不相交的 P2P。多卡总吞吐用公共时间窗内的总有效字节除以墙钟时间。若四卡合计接近一张卡、两对 P2P 却能并行，优先检查共享上行。若单卡也慢，先查降速、降宽和读窗口。还要排除设备实际通过 NVLink 等其他互联传输的情况。单看拓扑标签无法证明某次传输选择了哪条路。

</details>

### GPU-GPU 与多加速器互联

对于没有专用计算互联的推理服务器、多芯片 NPU 板卡和异构加速器，PCIe 还要承担卡间通信。先判断端点能否直接互访，再看每次传输能否赶上下一步计算。

回到开篇的 GPU 0 和 GPU 7。假如平台没有开放 P2P，源卡仍可用 DMA 把激活值写入 host 暂存区，再由 GPU 7 读回。CPU 核心无须逐字节复制，但 host 内存子系统要接收一次写、服务一次读。

一份 64 MB 的数据，从 GPU 0 送到 GPU 7，源和目的端口都避不开这 64 MB。两种走法的区别在于公共上行要不要再承担一来一回的流量。@fig-paths 左边的橙色箭头各携带 64 MB，公共上行两个方向累计传输 128 MB 有效数据。右边的绿色箭头经交换芯片直接进入 GPU 7 暴露的窗口，省去了 host 路径上的两次传输。

![GPU 间的数据搬运，(a) 经 host 内存暂存; (b) 同一交换芯片下的 P2P 直传](images/paths.png){#fig-paths width=95%}

假定每段有效带宽均为 55 GB/s，忽略启动开销。一整块写完才开始读，约需 $2\times 1.22=2.44$ ms。直接转发且各跳流水工作时，理想稳态成本约为 1.22 ms。若把 host 暂存区做成双缓冲，上一块向下读、下一块向上写可以同时进行，长流也可能接近单程吞吐。因此，直接路径带来的收益要同时看首块时延、host 内存流量和其他设备得到的剩余带宽。

能否走绿色路径需要逐层核验。目标设备要能暴露可访问的 BAR 窗口，两端控制器和软件要支持相应方向的访问。Linux 的 P2P DMA 文档 [[23]](#ref-23) 解释了桥层级如何影响可达性。桥上的访问控制服务（ACS） [[24]](#ref-24) 可能把对等请求重定向到上游。IOMMU 的映射、隔离域和设备对地址翻译的支持决定源设备能否使用目标地址。跨越 Root Port 甚至跨 Socket 的 P2P 还依赖平台是否支持转发。重定向经过 RC 与显式写入 host 暂存区是两种不同的情况。Linux 对无法确认的跨桥路径会采取保守策略。

**视觉特征。** 按 [LLMSys-Omni](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/llmsys-omni.yaml) 的空间配置，将 32 帧 $448\times224$ 图像逐帧编码，按边长 14 切块，每 $2\times2$ 块合并，不做时间压缩。这样得到 $32\times32\times16/4=4096$ 个位置。投影到 MoE 主干的 6144 维后，BF16 特征共 48 MB。若编码卡和语言模型分开部署，GPU 间经 PCIe P2P 只需送一次，后续生成可以复用。若必须在 Prefill 启动前的 1 ms 内交付，独占端口已需 0.915 ms，几乎没有排队余量。

**世界模型与动作。** 设 [LLMSys-World](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/llmsys-world.yaml) 每轮把一份 1024 维 BF16 状态从预测卡送给另一张卡上的动作头，得到 16 步、每步 32 维的计划。前一段 P2P 传 2048 B，后一段向 host 回传 1024 B。若每 20 ms 重规划一次，两段传输之间还有动作头的计算依赖。单次端口阻塞就可能推迟控制器读到新动作的时刻。

**同一条路径也可能来不及送完更小的消息。** LLMSys-500B-A40 MoE 的一个路由层一次处理 32 个 token，每个 token 选择 16 个专家。若每份派发（Dispatch）都发送完整的 6144 维 BF16 激活，逻辑发送量为

$$
D_{\mathrm{dispatch}}=32\times16\times6144\times2=6{,}291{,}456\ \mathrm{B}=6\ \mathrm{MB}.
$$

设这一批远端专家都在同一交换出口之后，没有本地命中或同卡合并。按 55 GB/s，单向至少要 $6\times2^{20}/(55\times10^9)\approx114.39$ μs。若等全部结果产生后再等量返回（Combine），两次传输合计 228.78 μs。假设每层只留 200 μs 给通信，即使没有其他流量也已经超时。把同卡的多个专家请求合并，或把常用专家移到本地，才有机会改变经过该出口的字节数。

**把专家搬到本卡会更快吗？** 以同一模型中间维度为 2176 的路由专家为例。

每个 SwiGLU 专家有门控、上投影和下投影三个矩阵，参数量为 $3de=3\times6144\times2176=40{,}108{,}032$。单个 BF16 专家占 76.5 MB，经过 55 GB/s 链路仅传输就需约 1.46 ms。若再从 32 GB/s 的扩展内存串行读到 host DDR，总时间增至约 3.97 ms。

另一个选择是把 token 发往已经持有该专家的 GPU。每份 BF16 激活只有 $6144\times2=12{,}288$ B，送去再取回共 24 KB。单看字节数，$80{,}216{,}064/24{,}576=3264$ 次这样的往返才相当于搬一次权重。这个交点要求权重取回后能一直复用，且两条路径带宽相同。实际还要比较远端计算是否排队、多个专家是否在同一卡上、Dispatch 和 Combine 是否跨越共享出口。

**实验一 · PCIe 拓扑与混合业务流量。** 先保留默认八卡全互发。矩阵按行读出每个源发往各个对端的速率，颜色共用同一标尺。上方的链路负载则随所选业务变化。每条普通链路每个方向可用 55 GB/s。N 表示网卡，D 表示存储阵列，二者分别接在第一组和最后一组。单片和双片的连接方式参考 @fig-scorpio 与 @fig-dual，端口宽度与速率为教学假设。

<iframe src="labs/lab.html?topo" title="实验一 · PCIe 拓扑与混合业务流量" width="100%" height="1300" style="border:0"></iframe>

切换到两级交换，八卡分成两组，每个方向有 $4\times4=16$ 条流穿过同一条 55 GB/s 的组间链路，跨组每流分到 $55/16=3.4375$ GB/s。每张卡有四条这样的流，剩下的 $55-4\times3.4375=41.25$ GB/s 由三条组内流均分，每条 13.75 GB/s。单级无阻塞交换时，每条流为 $55/7\approx7.86$ GB/s。两个拓扑的总发送速率都能达到 440 GB/s，**最慢一条流的速度却差了一倍多**。

**整轮要等多久？** 让每对 GPU 在每个方向各发 64 MB。组内流先结束，稳态份额随之改变。实验按前面的链路下界逐方向累加字节数。单级每卡要发 $7\times64=448$ MB，至少 **8.541 ms**。两级每方向跨组要送 $16\times64=1024$ MB，至少 **19.523 ms**。两级拓扑的时间下界是单级的 $16/7\approx2.29$ 倍。MoE 派发若要等最后一批 token 到齐，规划计算起点就得看最忙的出口。实际消息长度不同，还应按每条流的真实字节数重算。

把业务切换到**权重、激活与梯度同入 GPU 0**。三笔等长的 64 MB 消息从存储阵列、末卡和网卡发往同一接收口，每流约 18.33 GB/s，整轮至少 3.66 ms。再让 GPU 0 改为向网卡发梯度。入站只剩两笔，每流 27.5 GB/s，出站梯度可独占 55 GB/s，整轮下界缩至 2.44 ms。对照热力图，改变的是方向和竞争者，端口数量没有变。

实验下方单独扫描 1 至 3 次交换转发（图中每跳计一次转发），固定端点合计 0.5 μs、每跳转发 0.1 μs，先令排队为零。55 GB/s 下，64 B 从一跳的 0.601 μs 增至三跳的 0.801 μs，256 KB 则从 5.366 增至 5.566 μs。多出的 0.2 μs 相同，对短控制消息的影响大得多。将排队调到每跳 0.5 μs，三跳还要多等 1.5 μs。这里的等待是外部输入，仅凭稳态利用率无法推算突发到达时的队长。

再想想开篇的停顿。若梯度和样本都在入卡，调整发起时间或分散目的卡可能有用。若每层卡间派发独占端口仍赶不上下一次计算，就要重新选择计算互联。

## CXL 内存互联与容量扩展

扩展层可以放下更多权重、查找表和 KV Cache。推理能否按时完成，还取决于每一步必须取回多少数据，以及其中多少能提前取回。

### CXL 内存语义与硬件架构 {#cxl.iocxl.cache-与-cxl.mem}

模型和会话多到本地内存装不下时，可以把一部分数据放得更远。但对计算单元来说，给 DMA 一块可复制的缓冲区，与给程序一段能直接读写的内存，是两种不同的使用方式。

**CPU 能像读本地内存一样读一张扩展卡吗？** 在支持 Compute Express Link（CXL）的 host 上，固件和操作系统通过 CXL.io 发现并配置设备。系统把设备内存映射到 host 物理地址空间，host 管理的设备内存（HDM）解码器 [[33]](#ref-33) 负责匹配地址范围并选择目标。CPU 读取这样一页内存，缓存未命中时，host 可以通过 CXL.mem 取回所需的缓存行，无须程序为每一行提交 DMA。

反过来，加速器也可能希望在本地缓存 host 内存。CXL.cache 让这类设备参与 host 的一致性协议。host 侧的 Home Agent 协调同一地址的副本。对支持反向失效的设备内存区域 [[30]](#ref-30)，设备也能要求 host 处理缓存副本。应用仍须用同步机制确定谁先写、谁后读。

把前面的两次访问放回控制器框图，可以看到不同设备省去了哪些电路。@fig-types 是 CXL 3.0 规范 [[29]](#ref-29) 的 Figure 2-1。三列右侧都有 I/O Bridge，区别集中在中间的 Coh Bridge 和左侧通向设备内存控制器（MC）的通路。

![三类 CXL 设备，(a) Type 1 缓存 host 数据; (b) Type 2 兼有设备内存; (c) Type 3 提供内存扩展-CXL Consortium [[29]](#ref-29)](images/types.png){#fig-types width=100%}

左侧 **Type 1** 支持 CXL.io 和 CXL.cache。设备可以一致地缓存 host 数据，图中没有向 host 暴露的 HDM。中间 **Type 2** 同时支持三种协议，可以有自己的设备内存，也能参与 host 一致性事务。图中的 Optional Coh Cache 表明具体缓存组织仍由设备实现决定。右侧 **Type 3** 支持 CXL.io 和 CXL.mem，典型实现是带内存控制器的扩展设备。host 能缓存从它读出的数据，并不要求它通过 CXL.cache 缓存 host 内存。

在 Arm Neoverse CMN S3(AE) [[31]](#ref-31) 中，CXL Gateway 把片内 CHI Mesh 接到 CXS 接口。网关处理请求及一致性事务，外侧仍需协议控制器和 PHY。手册的 [Figure 2-26](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=79) 给出网关位置，[Figure 2-17](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=61) 展开其内部分工。

再看另一个独立的 IP 实现。Rambus CXL 3.1 Controller [[32]](#ref-32) 的 @fig-ram 顶部左侧是 Tx/Rx，右侧是两组 CPI。这里展示的是控制器内部的合流点，Arm 图中的 CXS 与这里的 CPI 不能按引脚直接相连。

![CXL 控制器的事务接口与物理层连接-Rambus [[32]](#ref-32)](images/ram.png){#fig-ram width=94%}

现在让 GPU 读取 Type 3 上的一个 KV 块。@fig-routes 的 (a)、(b)、(c) 分别对应下文的路径 A、B、C，箭头都沿**数据返回方向**。判断走哪条路径，先看 GPU 发出什么请求，再看这批字节是否在 host DDR 落地。

![扩展内存向加速器供数的三条路径，(a) host DDR 暂存; (b) 通过 host 映射页发起 DMA; (c) 设备原生直访](images/routes.png){#fig-routes width=99%}

- **A，host DDR 暂存。** host 把扩展页复制到本地 DDR 缓冲区，再让 GPU 读这块缓冲区。每取回 $D$ 字节，host 暂存区逻辑上多出 $D$ 字节写和 $D$ 字节读。两段可以用双缓冲重叠，第一块仍要等源数据就绪。
- **B，host 映射页 DMA。** 若 host 允许把扩展页注册并映射给 GPU，GPU 可发出普通 PCIe MRd。RC 和 host 地址路由把访问送往相应的 CXL 内存，GPU 收到 CplD 并写入 HBM。这里省去了显式 DDR 副本，host bridge 和 GPU 的 PCIe 链路仍承担流量。
- **C，设备原生直访。** 只有请求方能发出相应的对等内存事务，Fabric 支持转发，目标区域也已授权时，才能沿这条路径取数。还要核对一致性与同步语义。普通 PCIe GPU 不能凭系统里装了 Type 3 就获得这种能力。

验证 B 时，可把相同大小的源页分别绑定在本地 DDR 和扩展层，确认实际页位置与设备注册结果，再对照 GPU 接收、host DDR 和 CXL 端口的字节计数。若读扩展页时 host DDR 又多出接近整块的一写一读，应排查驱动回退或隐式暂存。同样地，host DDR 流量很低也无法单独证明走了 C，B 同样可能出现这种现象。

[]{#cxl-内存扩展与分层}

在路径 A 和 B 上，host 发出的读最终都要落到存储介质。Marvell Structera X 2504 [[34]](#ref-34) 把 CXL 2.0 接口与四个 DDR5 控制器集成在一起。@fig-xmem 的上沿只有一组 x16 接口，下沿却有四条内存通道。通道增加带来了更大的容量和介质并行度，host 能读出多少还取决于中间各级。

![Structera X 2504 的 host 接口与 DDR5 通道-Marvell [[34]](#ref-34)](images/x2504.png){#fig-xmem width=84%}

沿一次 host 缓存未命中的 CXL.mem Read 往下看。右上的协议控制器接收请求，端点完成地址解码，片上网络把请求送往设备内存子系统。若标称 56 MB 的末级缓存能提供有效数据，就有机会避免访问 DIMM。需要读介质时，内存控制器按设备地址选择通道，调度 DRAM 命令。数据准备好后经片上网络和 CXL 端口返回 host。每通道支持两条 DIMM，装满八条也只有四个通道。

**扩容时换什么？** Astera Labs 的 Leo 控制器 [[35]](#ref-35) 可以装在 Aurora A-Series 扩展卡 [[36]](#ref-36) 上。@fig-aurora 的四个插槽可装 DDR5 RDIMM，底部金手指接支持 CXL 的 x16 端口。@fig-sam 的 Samsung CMM-D MD220 [[37]](#ref-37) 把控制器和内存封装进 E3.S 2T 模块，扩容时按整个模块插拔。背板即使能插入同尺寸 NVMe 盘，也要另查 CXL 支持和地址窗口。

::: {layout-ncol=2}

![Aurora A-Series 内存扩展卡的 DIMM 插槽-Astera Labs [[36]](#ref-36)](images/aurora.png){#fig-aurora width=100%}

![CMM-D MD220 内存模块与 host 连接器-Samsung [[37]](#ref-37)](images/sam.png){#fig-sam width=100%}

:::

同一种 CXL 接口下，控制器、介质、CPU 预取和交换跳数都会改变延迟与带宽。Liu 等人的 Melody 研究 [[38]](#ref-38) 考察了 140 至 410 ns 等不同延迟条件，分析了多种设备和处理器上的负载敏感性与尾延迟。这个范围描述论文的研究条件，不能当作任意平台上的单次 CXL 访问时延。工程上应分别测试依赖链上的随机读、足够并发的顺序读和有背景写流量时的延迟。

### CXL 内存池化与 AI 推理

**池化让容量可以重新分配。** 例如，两个运行推理任务的 host 各占一组互不重叠的内存。一个实例退出，管理软件可以收回它的容量，再分配给另一个实例。Fabric Manager 管理这种绑定关系，后续每次访存由硬件按已配置的路径转发。

把一段内存从一个 host 分给另一个 host，除了接通链路，还得让新使用者有权访问，并把 host 物理地址映射到正确的设备范围。对照 @fig-fabric 与 @fig-cswitch，Marvell Structera S 20256 [[39]](#ref-39) 和 S 50256 都有 256 条 Lane、端口处理逻辑、共享缓冲与调度器。S 20256 还支持 CXL 2.0 及 Fabric Manager。即使接入同一颗交换芯片，各个 host 也不会自动组成一个缓存一致性域。

![Structera S 20256 的 CXL 交换结构-Marvell [[39]](#ref-39)](images/s20256.png){#fig-cswitch width=68%}

**一台 4U 机箱能给 host 多大带宽？** Liqid EX-5410C 的后面板有五个 CDFP 口和两个管理网口，前面板有十个双宽内存槽，分别见 @fig-poolhw (a) 和 (b)。机内的 XConn XC50256 [[56]](#ref-56) 有 16 个端口、256 条 Lane，五个外接口和十个模块各按 x16 计，合计占用 $15\times16=240$ 条。SNIA 的早期参考系统 [[54]](#ref-54) 展示了这颗交换芯片的封装。

![EX-5410C 的端口分配，(a) 后面板的 host 连接; (b) 前面板的内存模组插槽-Liqid [[56]](#ref-56)](images/liqid-ports.png){#fig-poolhw width=100%}

五个口承载 CXL 2.0，可接 host 的 CXL 适配卡或上级交换机。每口按 Gen5 x16 算，单向原始带宽为 $32\times16/8=64$ GB/s。五口同向合计 **320 GB/s**，收发相加才是 640 GB/s。只接一口的 host 即使分到全部模块，读流量也要挤过这一口。扣除编码、协议开销和争用后，实际可用带宽还会下降。

每槽最高 2 TB，满配可达 **20 TB**。Marvell 的[机箱与板卡实拍](https://www.marvell.com/blogs/5x-more-queries-per-second-cxl-compute-accelerators-for-ai.html)中，展示的 Structera A 模块 [[55]](#ref-55) 装了 128 GB DDR5。若十槽都装这种模块，标称容量合计 1,280 GB。估算容量先看装了什么，估算时间再看数据从哪个口出来。

<details>
<summary>查看硬件演示 · XConn 池化与 Marvell 内存加速模块</summary>
<div style="display:flex;gap:1rem;flex-wrap:wrap;margin:0.75rem 0">
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/klDJt0ofsHk" title="XConn · 通过交换机分配内存" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=klDJt0ofsHk">XConn · 通过交换机分配内存</a></div>
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/fReDVXgfs7g" title="Marvell · Samsung 与 Liqid 联合演示" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=fReDVXgfs7g">Marvell · Samsung 与 Liqid 联合演示</a></div>
</div>
</details>

**共享（Sharing）**允许多个 host 同时访问同一物理区域。对照 CXL 白皮书 [[40]](#ref-40) 中的 @fig-share，H1 和 H3 都能访问 D4 上的 S1。硬件一致性可以处理缓存副本的失效，应用仍需协调并发写入。八个 host 各读一遍共享权重，省下的是副本容量，设备端仍要服务八份读取。

![CXL Fabric 中的共享区域与独占分片-CXL Consortium [[40]](#ref-40)](images/share.png){#fig-share width=64%}

在 Marvell 展示的 16 TB 内存池案例 [[41]](#ref-41) 中，@fig-mf (a) 展示了两颗 CPU 分别接入 PCIe 交换芯片的方式。两颗 CXL 交换芯片连接内存盒。沿 GPU 向上追，能找到 host 路径，却看不到 GPU 原生直连内存池的证据。分图 (b) 中的吞吐与首 token 延迟数字是厂商案例结果，不能直接作为单条链路的加速比。

![双路八卡的内存池应用，(a) CXL 交换拓扑; (b) 厂商报告的吞吐与首 token 延迟-Marvell [[41]](#ref-41)](images/mf.jpg){#fig-mf width=100%}

还要区分**池化与链路聚合**。前者改变容量归属，后者增加同一逻辑连接的传输资源。CXL 4.0 的 Bundled Ports [[42]](#ref-42) 需要两端支持并启用，不能直接用来估算前面 CXL 2.0 机箱的单机带宽。

CXL 扩展卡可以增加单个 host 的可用内存，交换芯片还能把设备容量分配给不同 host。能否让多个推理实例共用一个池，要分别核实硬件、系统软件和负载时限。以 Marvell 的产品为例，2026 年 3 月的公告 [[60]](#ref-60) 将 S 20256 列为量产产品。10 月的公告 [[61]](#ref-61) 则把新一代 CXL 3.2 扩展控制器 X 3406、X 3506 的送样时间列为 2027 年第一季度。这些公告说明了器件的供应进度，无法据此推断已有多少超节点把推理数据放进 CXL 内存池。

**哪些数据值得放远一点？** 暂停会话的状态、可复用的前缀缓存和暂时不用的权重可以先按恢复时限评估。稀疏查表、冷门专家和历史 KV 则要量每步实际取回多少。每层反复读取的 Dense 权重、每步全量扫描的活跃 KV，若搬运已经超过计算窗口，扩容也不能让它们及时到达。

[]{#从容量溢出到-decode-关键路径}

**实验二 · HBM/CXL 内存分层与性能边界。** 在 @fig-instance 中给八张 GPU 各留 4 GB 缓存预算，合计 32 GB，权重、工作区与传输缓冲区另计。缓存均匀分片。八卡合用一条有效带宽 55 GB/s 的 host 链路。

![Decode 实验中的共享端口与带宽约束](images/instance.png){#fig-instance width=100%}

host 还有一组 CXL 连接，经同一颗 CXL 交换芯片访问 512 GB 扩展层。把这一路的总有效带宽设为 16、32、64 或 128 GB/s，代表不同配置，不能给每卡各算一份。纯 DDR 对照组可用 128 GB host 内存。路径 C 另假设以支持原生直访的设备替换图中 PCIe GPU，直接接入内存 Fabric，仍共享上述扩展层带宽。

固定状态或索引占用 $P$，优先驻留，主 KV 容量为 $M_a$，本步实际选中的主 KV 为 $R_a$。主 KV 的溢出量为 $E=\max(0,P+M_a-32\times2^{30})$。若 $P$ 本身超过预算，或扩展层容不下 $E$，当前策略不可行。

继续用两个参考模型。每条 Dense 序列有 206,045,184 B 固定状态，每个历史位置另占 65,536 B，每步扫描全部主 KV。MoE 每个历史位置有 3072 B 索引和 55,296 B 主 KV，每步扫描索引，主 KV 最多选 2048 个位置。先算容量，再算流量。若选中位置均匀分布，每步远端读取量的期望为 $D=R_a E/M_a$。全量扫描时，每步都要读回全部溢出量。

接下来按四层一组推算时间。Dense 有 $G=16$ 组，MoE 有 $G=12$ 组。设每步新写的主 KV、索引及状态为 $W$，host 中转时，远端数据先写入 HBM 暂存区，再由计算单元读取一次。路径 A 和 B 的本地流量均为 $P+R_a+W+D$。假设加速器能直接消费远端数据且无须回填，改为 $P+R_a+W-D$。路径 C 因此少了一次暂存写入和一次本地读取。

每组执行时间 $C$ 等于全步本地耗时除以 $G$。全步耗时按本地字节数除以 3000 GB/s，再加 8 ms。两模型的权重访问、计算等固定工作统一假设为 8 ms，以隔离缓存差异。

令 $B_c$ 和 $B_p$ 分别表示共享 CXL 和 H2D 带宽，$\delta$ 是单段启动时间。沿用 @fig-routes 的三种接法，当 $D>0$ 时，各路径的单组传输时间为

$$
\begin{aligned}
X_A &= 2\delta+\frac{D}{G}\left(\frac{1}{B_c}+\frac{1}{B_p}\right),\\
X_B &= \delta+\frac{D}{G\min(B_c,B_p)},\\
X_C &= \delta+\frac{D}{G B_c}.
\end{aligned}
$$

A 等整组进入 DDR 才开始 H2D。B 把映射 DMA 视为一次提交，两段充分流水，较慢的一段决定持续带宽。A 和 B 都计入 HBM 暂存写。实验中的 **C 是支持原生直访且无需 HBM 暂存的理想上限**。能发出原生请求的设备仍可能选择缓存或暂存，若需要将数据写入 HBM 再读出，就要把这两笔流量加回来。每段启动取 2 μs，DDR 对照只计算 H2D，$D=0$ 时三者均无远端启动。

没有预取时，每组先传再算。若能提前一组获知所需地址，第一组仍要等待 $X$，从第二组起，下一组传输与上一组计算并行。最后一组计算完成时才产出 token。均匀分组下，两种每步耗时分别为

$$
T_{\mathrm{serial}}=G(X+C),\qquad
T_{\mathrm{prefetch}}=X+(G-1)\max(X,C)+C.
$$

$X>C$ 时，稳态每组仍要等 $X-C$。若下一组地址依赖当前计算，预取未必能实现。实验用固定的 Decode 快照估计平均输出 token 间隔（TPOT），计入本地状态更新，忽略历史增长、逐出、远端写回、Prefill 与排队。

<iframe src="labs/lab.html?kv" title="实验二 · HBM/CXL 内存分层与性能边界" width="100%" height="1040" style="border:0"></iframe>

默认 8 条 128K（每条 131,072 个 token） 的 MoE 序列共占 57 GB，其中索引 3 GB，主 KV 54 GB。可用于本地主 KV 的空间还剩 29 GB，溢出 25 GB。均匀选择时，每步共读 $8\times108=864$ MB 主 KV，远端只需提供 $864\times25/54=400$ MB。32 GB/s 的 CXL 加 55 GB/s 的 H2D 给出 $X_A\approx1.732$ ms，而 $C\approx0.793$ ms。串行约 30.30 ms，预取后约 21.57 ms，仍然超过 20 ms 目标。

把三条无跨组预取的时间线放在同一刻度上。映射 DMA 约 22.65 ms，理想直访约 22.37 ms，都慢于能预取的 DDR 暂存方案。再把路径 B 的 CXL 带宽从 64 提高到 128 GB/s，TPOT 仍约 17.17 ms。回到接线图，经过 host 的最后一段只剩 55 GB/s。

[]{#并发收益与实测边界}

在 TPOT 不超过 20 ms、每请求生成 128 个等成本 token 的假设下，枚举 $1\le B\le32$ 的可行批次。到达率为 $\lambda$ 时，有效吞吐上限为

$$
\mathrm{Goodput}(\lambda)=
\min\left(\lambda,\ \max_{B:\,T(B)\le20\,\mathrm{ms}}
\frac{1000B}{128T(B)}\right).
$$

$T(B)$ 以 ms 计，无可行批次时吞吐为零。默认 MoE 算例中，纯 HBM 最多容纳 4 条序列，达标吞吐上限约 3.60 请求/s。用 32 GB/s 扩展层并预取，最多 7 条达标，峰值却出现在 6 条，约 4.76 请求/s。关闭预取，吞吐最优点退回 4 条。

<details>
<summary>对照实测结果时，先看哪个处理器在读取 KV</summary>

改变算子位置，还会改变链路上运的内容。Wang 等人 [[43]](#ref-43) 评估的 FlexGen 在 Prefill 时由 GPU 执行 Attention 和 MLP。看 @fig-flex 虚线右侧，Decode 时 Attention 移到了 CPU，可以就近读 host 侧 KV，GPU 继续执行 MLP。

![FlexGen 的 Prefill 与 Decode 分层数据搬运-Wang 等 [[43]](#ref-43)](images/flow.png){#fig-flex width=82% fig-alt="按编号对照 Prefill 和 Decode 时 GPU、CPU 与各级存储之间的数据流向"}

在论文标注的 324 GB 配置下，输入长 2048，输出长 256，GPU 只保留 8% KV。@fig-rates 对比本地 DRAM 分别搭配远端 NUMA DRAM、CXL 内存和 NVMe 的结果。Prefill 和 Decode 都以 token/s 计，纵轴量程不同。

![LLaMA 65B 与 OPT 66B 的实测吞吐，(a) Prefill; (b) Decode; (c) 整体推理-Wang 等 [[43]](#ref-43)](images/rates.png){#fig-rates width=86% fig-alt="分别比较两种模型在不同存储配置下的 Prefill、Decode 和整体吞吐"}

看最右侧的整体吞吐，论文报告本地 DRAM 加 CXL 与加远端 DRAM 的差距小于 3%，相对加 NVMe 则分别提高 24% 和 20%。这组结果包含具体的算子放置、硬件和卸载策略。前面仿真让加速器消费 KV，数据必须及时送到加速器，两组数字不能直接横向比较。

</details>

Beluga [[44]](#ref-44) 探索改变共享池的访问路径，CXL-NDP [[45]](#ref-45) 则尝试在设备侧减少实际传输的字节。回到本文的时间式，前者改变经过的链路，后者改变分子。存储分层与容量规划见 [7.1 节](../../07-Storage/01-StorageModel/section.qmd)，专家放置和 KV 存储分别见 [7.5 节](../../07-Storage/05-ExpertStorage/section.qmd) 和 [7.6 节](../../07-Storage/06-KVStorage/section.qmd)。

## 总结与思考

开篇的训练步为什么会停顿？加载样本与接收梯度可能共用 GPU 的接收口。把梯度改为向外发送，两笔有效载荷就能利用不同方向。即使 GPU 间通信已经移到专用计算网络，存储与网卡之间的这种竞争仍可能存在。

CXL 解决的是另一类问题。默认 MoE 算例把 25 GB 历史主 KV 放到扩展层，每步仍要取回 400 MB。容量够用，预取后的 21.57 ms 却仍超过 20 ms 目标。决定活跃工作集能否移出 HBM 的，是每步实际读取量和可用时间。

再看实验一。八张卡全互发时，两种 PCIe 拓扑的聚合带宽都是 440 GB/s，等长消息的整轮时间下界却从 8.541 ms 变成了 19.523 ms。张量并行和专家并行往往每层都要等慢路径。**要让更多芯片一起算同一层，怎样增加同时可用的路径，减少汇聚到同一出口的流量？** [6.4 节](../04-ScaleUpArch/section.qmd) 从这个问题进入 Scale-Up 互联原理，[6.5 节](../05-NVLink/section.qmd) 和 [6.6 节](../06-OpenScaleUp/section.qmd) 再分别讨论 NVLink 及 UALink、SUE、UB 等技术路线。

1. 在实验一中，保持每个 GPU 端口为 55 GB/s。若把跨组的两条叶交换机上行都加宽一倍，哪条链路决定整轮通信时间？增加网卡流量后呢？
2. 在实验二中，同一批会话已经装入扩展层，为什么仍可能达不到 20 ms 的目标？如何用两次带宽调整判断瓶颈在 CXL 端口还是 host 链路？

## 参考与引用

1. []{#ref-1}**白皮书** AMD，[Introducing AMD CDNA™ 3 Architecture](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf)，2258402-B，2025，Figures 1–3，第 10、15 页
2. []{#ref-2}**架构文档** AMD，[AMD Instinct MI300 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi300.html)，ROCm
3. []{#ref-3}**产品图** AMD，[Instinct MI300X Accelerator](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf#page=1) 与 [Instinct MI300X Platform](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-platform-data-sheet.pdf#page=1)，产品简报第 1 页
4. []{#ref-4}**白皮书** Shekhar Kapoor，[How Multi-Die Systems Are Transforming Electronic Design: A Comprehensive Approach for Integrating Heterogeneous Dies](https://www.synopsys.com/content/dam/synopsys/solutions/multi-die/white-papers/multi-die-wp.pdf#page=3)，Synopsys，2023，Figure 3
5. []{#ref-5}**控制器资料** Synopsys，[UCIe Controller IP](https://www.synopsys.com/designware-ip/interface-ip/die-to-die/ucie-controller-ip.html)
6. []{#ref-6}**产品指南** AMD Xilinx，[AXI Bridge for PCI Express Gen3 Subsystem v3.0](https://www.xilinx.com/support/documents/ip_documentation/axi_pcie3/v3_0/pg194-axi-bridge-pcie-gen3.pdf#page=8)，PG194，2022-11-16，Figure 1
7. []{#ref-7}**应用说明** Intel，[AN 708: Application Note - PCI Express DMA Reference Design Using External Memory](https://cdrdv2-public.intel.com/666800/an708-683390-666800.pdf#page=17)，683390，2017
8. []{#ref-8}**用户指南** Altera，[PCI Express Compiler User Guide](https://cdrdv2-public.intel.com/654377/ug_pci_express_10_1.pdf#page=301)，2010，Appendix A
9. []{#ref-9}**技术讲座** PCI-SIG，[PCIe 6.0 Specification: The Interconnect for I/O Needs of the Future](https://pcisig.com/sites/default/files/files/PCIe%206.0%20Webinar_Final_.pdf#page=16)，2020，第 15–16 页
10. []{#ref-10}**技术问答** Debendra Das Sharma、Mohiuddin Mazumder，[PCIe 7.0 Specification: Next-Generation Performance to Meet the Needs of Advanced AI Applications Webinar Q&A](https://pcisig.com/blog/pcie-70-specification-next-generation-performance-meet-needs-advanced-ai-applications-webinar)，PCI-SIG，2025
11. []{#ref-11}**产品简报** Marvell，[Structera S 50256 PCIe Switch](https://www.marvell.com/content/dam/marvell/en/public-collateral/switching/marvell-structera-s-50256-PCIe-switch-product-brief.pdf)，XC51256_3，06/26
12. []{#ref-12}**产品简报** Broadcom，[PEX88000 Series Managed PCIe 4.0 Switches](https://docs.broadcom.com/doc/BC-0484EN)，BC-0484EN，2019
13. []{#ref-13}**产品简报** Broadcom，[PEX89000 Series Managed PCI Express 5.0 Switches Ranging from 144 to 24 Lanes](https://docs.broadcom.com/doc/PEX89000-Managed-PCI-Express-5.0-Switches)，PEX89000-PB102，2023
14. []{#ref-14}**产品规格** Broadcom，[PEX89144](https://www.broadcom.com/products/pcie-switches-retimers/expressfabric/gen5/pex89144)，PCIe Gen5
15. []{#ref-15}**封装照片** [PEX8747.jpg](https://commons.wikimedia.org/wiki/File:PEX8747.jpg)，Wikimedia Commons，2023
16. []{#ref-16}**开源硬件** Antmicro，[PCIe Switch Expansion for Antmicro Baseboard for NVIDIA Jetson Orin](https://github.com/antmicro/job-pcie-switch-expansion/tree/753b86c4d2aa397214f0034f7df3e523d91dfd05)，PCB 渲染图及原理图
17. []{#ref-17}**产品资料** HighPoint，[Rocket 1608A](https://www.highpoint-tech.com/nvme-switch-aic/gen5/rocket-1608a)
18. []{#ref-18}**产品简报** HighPoint，[Rocket 1608A PCIe 5.0 x16 to 8-M.2x4 NVMe Switch AIC](https://download.highpoint-tech.com/www/HighPoint-Download/Document/Datasheet/Rocket/R1600%267600/Rocket%201608A_Datasheet_v1.01_24_04_25.pdf)，v1.01，2024
19. []{#ref-19}**产品资料** Astera Labs，[Scorpio Smart Fabric Switch](https://www.asteralabs.com/products/scorpio-smart-fabric-switch/)
20. []{#ref-20}**服务器演示** Astera Labs，[Optimizing NVIDIA MGX Platforms with Scorpio](https://www.asteralabs.com/videos/optimizing-nvidia-mgx-platforms-with-scorpio/)，GTC 2025
21. []{#ref-21}**交换板演示** Astera Labs，[NVIDIA GTC 2025: Scorpio Switch Board for the MGX Platform](https://www.asteralabs.com/videos/nvidia-gtc-2025-scorpio-switch-board-for-the-mgx-platform/)，2025
22. []{#ref-22}**应用拓扑** Astera Labs，[Scorpio Topologies](https://www.asteralabs.com/products/scorpio-smart-fabric-switch/scorpio-topologies/)，P-Series 8 GPU AI Server
23. []{#ref-23}**内核文档** Linux Kernel，[PCI Peer-to-Peer DMA Support](https://docs.kernel.org/driver-api/pci/p2pdma.html)
24. []{#ref-24}**工程指南** NVIDIA，[GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)，NCCL 2.32.3
25. []{#ref-25}**开发指南** NVIDIA，[GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)
26. []{#ref-26}**设计指南** NVIDIA，[Design Guide](https://docs.nvidia.com/gpudirect-storage/design-guide/index.html)，GPUDirect Storage
27. []{#ref-27}**底板照片** [Nvidia DGX-B200-HGX.jpg](https://commons.wikimedia.org/wiki/File:Nvidia_DGX-B200-HGX.jpg)，Wikimedia Commons，2025
28. []{#ref-28}**用户指南** NVIDIA，[NVIDIA DGX A100 User Guide](https://docs.nvidia.com/dgx/dgxa100-user-guide/dgxa100-user-guide.pdf#page=22)，2026-09-08，第 1.3 节
29. []{#ref-29}**规范** Compute Express Link Consortium，[Compute Express Link (CXL) Specification](https://computeexpresslink.org/wp-content/uploads/2024/02/CXL-3.0-Specification.pdf#page=58)，Revision 3.0，Version 1.0，2022
30. []{#ref-30}**论文** Debendra Das Sharma、Robert Blankenship、Daniel S. Berger，[An Introduction to the Compute Express Link (CXL) Interconnect](https://arxiv.org/abs/2306.11227v3)，arXiv:2306.11227v3，2024
31. []{#ref-31}**技术手册** Arm，[Arm Neoverse CMN S3(AE) Coherent Mesh Network Technical Reference Manual](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=79)，r0p1，107858_0001_03_en，2024
32. []{#ref-32}**控制器资料** Rambus，[CXL 3.1 Controller](https://www.rambus.com/interface-ip/cxl/cxl3-controller/)
33. []{#ref-33}**内核文档** Linux Kernel，[CXL Driver Operation](https://docs.kernel.org/driver-api/cxl/linux/cxl-driver.html)
34. []{#ref-34}**产品简报** Marvell，[Structera X 2504 Memory-Expansion Controller](https://jp.marvell.com/content/dam/marvell/en/public-collateral/assets/marvell-structera-x-2504-memory-expansion-controller-product-brief.pdf)，07/24
35. []{#ref-35}**产品简报** Astera Labs，[Leo CXL Smart Memory Controllers](https://www.asteralabs.com/wp-content/uploads/2024/05/231220_Product_Brief_Leo_CXL_Smart_Memory_Controllers.pdf)，2023 年 12 月，预生产版本
36. []{#ref-36}**产品图** Astera Labs，[Aurora A-Series CXL Smart Memory Add-in Card](https://www.asteralabs.com/product-details/aurora-a-series/)，A1000-1P4AA
37. []{#ref-37}**产品资料** Samsung，[CMM-D](https://semiconductor.samsung.com/cxl-memory/cmm-d/)，MD220
38. []{#ref-38}**论文** Jinshu Liu 等，[Systematic CXL Memory Characterization and Performance Analysis at Scale](https://www.microsoft.com/en-us/research/publication/systematic-cxl-memory-characterization-and-performance-analysis-at-scale/)，ASPLOS 2025，Vol. 2
39. []{#ref-39}**产品简报** Marvell，[Structera S 20256 CXL Switch](https://www.marvell.com/content/dam/marvell/en/public-collateral/switching/marvell-structera-s-20256-cxl-switch-product-brief.pdf)，XC50256_3，05/26
40. []{#ref-40}**白皮书** Debendra Das Sharma、Ishwar Agarwal，[Compute Express Link 3.0](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)，CXL Consortium
41. []{#ref-41}**厂商案例** Jianping Jiang，[Structera S: Scaling the AI Memory Wall with CXL Switching](https://www.marvell.com/blogs/structera-s-scaling-the-ai-memory-wall-with-cxl-switching.html)，Marvell，2026-03-17
42. []{#ref-42}**白皮书** Tony Benavides、Mahesh Wagh，[Introducing Compute Express Link® (CXL®) 4.0: Significant Improvements in Bandwidth, Connectivity, Memory Maintenance, and Security](https://computeexpresslink.org/wp-content/uploads/2025/11/CXL_4.0-White-Paper_FINAL.pdf)，CXL Consortium，2025
43. []{#ref-43}**论文** Xi Wang 等，[Performance Characterization of CXL Memory and Its Use Cases](https://pasalabs.org/papers/2025/IPDPS25_CXL.pdf#page=6)，IPDPS 2025
44. []{#ref-44}**预印本** Xinjun Yang 等，[Beluga: A CXL-Based Memory Architecture for Scalable and Efficient LLM KVCache Management](https://arxiv.org/abs/2511.20172v2)，arXiv:2511.20172v2，2025
45. []{#ref-45}**预印本** Rui Xie 等，[Amplifying Effective CXL Memory Bandwidth for LLM Inference via Transparent Near-Data Processing](https://arxiv.org/abs/2509.03377v1)，arXiv:2509.03377v1，2025
46. []{#ref-46}**技术手册** Arm，[Introduction to AMBA AXI4](https://developer.arm.com/-/media/Arm%20Developer%20Community/PDF/Learn%20the%20Architecture/102202_0100_01_Introduction_to_AMBA_AXI.pdf?revision=369ad681-f926-47b0-81be-42813d39e132#page=17)，102202_0100_01
47. []{#ref-47}**实拍** [PNY Nvidia Quadro P1000.jpg](https://commons.wikimedia.org/wiki/File:PNY_Nvidia_Quadro_P1000.jpg)，Wikimedia Commons
48. []{#ref-48}**展台实拍** [超级核显来袭！AMD新品现场体验](https://commons.wikimedia.org/wiki/File:%E8%B6%85%E7%BA%A7%E6%A0%B8%E6%98%BE%E6%9D%A5%E8%A2%AD%EF%BC%81AMD%E6%96%B0%E5%93%81%E7%8E%B0%E5%9C%BA%E4%BD%93%E9%AA%8C_%282160p_60fps_VP9-128kbit_AAC%29-00.06.51.561.png)，CES 2025，06:51.561
49. []{#ref-49}**设计规范** OCP OAI Workstreams，[Open Accelerator Infrastructure (OAI) – Universal Baseboard (UBB) Base Specification](https://www.opencompute.org/documents/oai-ubb-base-specification-r2-0-v1-0-20230919-pdf/#page=12)，r2.0 v1.0，Figure 5
50. []{#ref-50}**产品简报** Microchip，[Switchtec™ PFX/PSX Gen 5 Fanout PCIe® Switch Family](https://ww1.microchip.com/downloads/aemDocuments/documents/DCS/ProductDocuments/Brochures/Switchtec-PFX-Gen-5-Sell-Sheet-00003776.pdf)，DS00003776E，2024
51. []{#ref-51}**参考设计** Microchip，[Switchtec™ Gen 5 PCIe® Switch Evaluation Board Reference Design](https://ww1.microchip.com/downloads/en/DeviceDoc/00003835.pdf)，DS00003835C，2022
52. []{#ref-52}**系统规范** Hao Shen 等，[Facebook Zion System Specification](https://www.opencompute.org/documents/facebook-zion-system-spec-1-0-pdf/#page=10)，1.0，2021，Figures 2–4
53. []{#ref-53}**系统规范** Meta，[Grand Teton Switch Tray Specification](https://www.opencompute.org/documents/grand-teton-switch-tray-specification-v1-0-pdf/#page=10)，1.0，2023，第 9–10、13 页
54. []{#ref-54}**会议资料** Kurtis Bowman 等，[Explore the Compute Express Link™ (CXL™) Device Ecosystem and Usage Models](https://www.snia.org/sites/default/files/cmss/2023/SNIA-CMSS23-Bowman-Explore-the-CXL-Device-Ecosystem-and-Usage-Panel.pdf#page=21)，SNIA CMSS 2023，第 21 页
55. []{#ref-55}**厂商演示** Khurram Malik，[5 Times More Queries per Second: What CXL Compute Accelerators Can Do for AI](https://www.marvell.com/blogs/5x-more-queries-per-second-cxl-compute-accelerators-for-ai.html)，Marvell，2025
56. []{#ref-56}**产品手册** Liqid，[EX-5410C overview](https://docs.liqid.com/products/cec/overview#specifications)，Key specifications、Ports 与 Connections
57. []{#ref-57}**硬件指南** NVIDIA，[NVIDIA DGX GB Rack Scale Systems User Guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/dgxgb200-user-guide.pdf#page=14)，2026-09-17，Figures 7–8，另见 [Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html#compute-trays)
58. []{#ref-58}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，GB300 NVL72，Figures 2–3 及 NVLink Switch Tray
59. []{#ref-59}**架构文档** AMD，[AMD Instinct MI350 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html#node-level-architecture)，ROCm 10.2.0，Node-level architecture，另见 [MI355X Platform](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x/platform.html)
60. []{#ref-60}**产品公告** Marvell，[Structera S 30260 CXL Switch](https://www.marvell.com/company/newsroom/marvell-next-gen-cxl-switch-memory-pooling-breaks-ai-memory-wall.html)，2026-03-17
61. []{#ref-61}**产品公告** Marvell，[Structera X 3406 and 3506 CXL 3.2 Memory Expanders](https://www.marvell.com/company/newsroom/marvell-structera-x-cxl-3-2-memory-expanders-ai-inference.html)，2026-10-12
62. []{#ref-62}**产品资料** NVIDIA，[L40S GPU for AI and Graphics Performance](https://www.nvidia.com/en-us/data-center/l40s/)
