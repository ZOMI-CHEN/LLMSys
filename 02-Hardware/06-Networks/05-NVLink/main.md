<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.5 NVLink 与 NVSwitch

GPU A 位于机柜最上层，GPU B 位于最下层。A 要从 B 的显存中读取 4 KB 权重，数据一路上要经过几颗交换芯片？

在 GB300 NVL72 中，**只需经过一颗 NVSwitch**。看 @fig-gb300-system 的分图 (a)，A 和 B 都用 NVLink 连到中间的 18 颗交换芯片。任选其中一颗，就能从 B 直接转发给 A。分图 (b) [[1]](#ref-1) 展示了这种布线的代价。为了让 72 颗 GPU 都能这样互访，连接计算托盘与交换托盘的铜缆几乎占满了机柜背面。

![GB300 NVL72 的逻辑连接与实物。左侧为逻辑拓扑，右侧为机柜、背部互联组件、铜缆与交换托盘。NVIDIA，Hot Interconnects 2025 [[1]](#ref-1)](images/gb300-system.png){#fig-gb300-system width=100%}

如果另外 70 颗 GPU 也同时读取 B 上的不同权重，每条路径依然只有一跳，A 却可能等得更久。原因在于，**请求可以从各处发来，数据都得从 B 发出**。即使交换机有空闲端口，B 的发送带宽也要由 71 颗 GPU 共享。

## NVLink 与 NVSwitch 协同演进 {#nvlink-与-nvswitch-技术演进}

[]{#从单-gpu-到多-gpu-计算系统}在一颗 GPU 内，线程可以通过片上互联访问不同的 L2 缓存分区。把模型拆到多颗 GPU 上，线程需要的权重就可能落在另一颗 GPU 的显存中。NVLink 为 GPU 之间的读写提供高速链路。每颗 GPU 能引出的链路有限，该接给谁？

@fig-generations 第一排给出了两种接法。DGX-1 用 NVLink 直接连接相邻的 GPU。每颗 P100 只有四条链路，最多直连其余七颗 GPU 中的四颗。DGX-2 把链路接到 NVSwitch，由交换芯片根据请求的目标选择出口。这样，同一条链路就能先后访问不同的 GPU。

![2016—2026 年的 NVLink 系统。第一排为节点内连接，中排为两种 256 GPU 网络，末排为两代 NVL72。跳数只计沿途的交换芯片。NVIDIA 拓扑图组合，分图独立缩放。DGX 系列及 H100 跨节点网络 [[2]](#ref-2)、DGX GH200 [[3]](#ref-3)、GB300 [[1]](#ref-1) [[4]](#ref-4)、Rubin [[5]](#ref-5)](images/evolution.png){#fig-generations width=100%}

第一排的 DGX-2 跨基板要过两颗交换芯片，A100 和 H100 在同一基板上只过一颗。中排把互联延伸到多个节点，跨组要过三颗。末排的 NVL72 跨越整个机柜，又回到一跳。

决定跳数的关键是**一颗交换芯片能直接连到哪些 GPU**。当交换芯片的端口数（Radix）足够多，一颗芯片就能接入全柜 GPU，独立构成一个交换平面。再并排接入更多这样的芯片，数据就能分多路同时传输，每一路仍只经过一颗芯片。

[]{#nvlink-与-nvswitch-的协同演进}NVLink 和 NVSwitch 的代际编号相差一代。2017 年的 Volta 已经支持 NVLink 2，第一代 NVSwitch [[2]](#ref-2) 到 2018 年才随 DGX-2 推出。

| 年份 | GPU 架构 | NVLink 代际 | Link / GPU | 双向 GB/s / GPU | 交换芯片与典型系统 |
|---|---|---:|---:|---:|---|
| 2016 | Pascal | 1 | 4 | 160 | P100 直连，DGX-1 |
| 2017–2018 | Volta | 2 | 6 | 300 | 第一代 NVSwitch，DGX-2 |
| 2020 | Ampere | 3 | 12 | 600 | 第二代 NVSwitch，DGX A100 |
| 2022 | Hopper | 4 | 18 | 900 | 第三代 NVSwitch，DGX H100 |
| 2024–2025 | Blackwell / Blackwell Ultra | 5 | 18 | 1,800 | NVLink 5 Switch，GB200 / GB300 NVL72 [[1]](#ref-1) |
| 2026 | Rubin | 6 | 36 | 3,000 | NVLink 6 Switch，Vera Rubin NVL72 [[6]](#ref-6) |

## NVLink 协议与控制器架构 {#nvlink-协议与控制器架构}

GPU A 上的线程只需执行一条加载指令，就能读取 GPU B 上的一个数。要让这个数回到正确的线程，NVLink 控制器需要把读请求装进报文，通过物理链路发出去，还要记住哪些请求仍在等待响应。

### 物理链路与协议演进 {#nvlink-16-的协议与链路演进}

以 Pascal 的 GP100 [[7]](#ref-7) 为例。一对差分线构成一条单向通道（Lane），速率为 20 Gb/s。8 条 Lane 并行发送，组成一个方向的 Sub-Link，合计 160 Gb/s，即 20 GB/s。另有 8 条 Lane 负责接收。收发两组放在一起，就构成一条全双工链路（Link）。芯片上连接这条链路的接口叫端口（Port）。

@fig-gp100 的四行对应四条 Link，每条都有自己的物理层和数据链路层。左侧的事务层能同时使用这四条 Link，单向合计 80 GB/s。若它们分别接到四颗 GPU，单独访问其中一颗就只能用一条 Link，最多 20 GB/s。

![GP100 的四条 NVLink 和两端的控制器。下方 80 GBps 标明每个方向的总量。NVIDIA，图 25 [[7]](#ref-7)](images/gp100.png){#fig-gp100 width=92%}

把 @fig-gp100 的一行展开成物理 Lane，就得到 @fig-lanes 第一行。往下读时，先看一条 Link 用了多少条 Lane，再看 GPU 引出了多少条独立 Link。

![六代 NVLink 的发送方向。每个色块代表一条 Lane。Volta 的 Lane 标注原始线速，Link 标注标称容量。NVIDIA [[7]](#ref-7) [[8]](#ref-8) [[9]](#ref-9) [[2]](#ref-2) [[10]](#ref-10) [[5]](#ref-5) [[6]](#ref-6)](images/lanes.png){#fig-lanes width=100%}

Volta [[11]](#ref-11) 把每 GPU 的 Link 数增至 6。按 Hot Chips 2018 给出的物理速率 [[8]](#ref-8)，每方向 8 条 Lane，每条约 25.78 Gb/s。折合每条 Link 单向原始线速约 25.78 GB/s，产品对照通常按 25 GB/s 计。两者的差别在复算实测效率时会用到。

接下来两代保留了每条 Link 约 25 GB/s 的单向容量，却改变了布线。A100 [[9]](#ref-9) 用 4 条 50 Gb/s 的 Lane，H100 [[2]](#ref-2) 用 2 条 100 Gb/s 的 Lane。于是 V100、A100、H100 每方向分别需要 48、48、36 条 Lane，能接出的 Link 却从 6 条增加到 12 条、18 条。固定单条 Link 的带宽，提高 SerDes 速率就能腾出引脚，给 GPU 更多独立的连接选择。

Blackwell 则提高了单条 Link 的带宽。GTC 2024 的交换芯片规格 [[10]](#ref-10) 列出每端口两路 200 Gb/s SerDes，对应每方向 50 GB/s。GPU 仍接 18 条 Link，单向总量已经从 450 增至 900 GB/s。Rubin [[5]](#ref-5) 将每颗 GPU 的 Link 数增至 36，分别接入 36 颗交换芯片。

同样是把每 GPU 带宽翻倍，V100 到 A100 靠的是让相同数量的引脚承载两倍的 Link，H100 到 Blackwell 靠的是把原来的 18 条 Link 逐条加宽。前者改变了基板能分给不同邻居的连接数，后者让一条已经布好的逻辑通路能传更多数据。

### 控制器架构与跨 GPU 访存 {#nvlink-controller-硬件架构}

把开头的 4 KB 权重看作 1,024 个连续的 FP32 数。GPU B 写完数据、GPU A 获得访问权限并确认写入完成后，A 就可以直接读取。在[完整 CUDA 示例](labs/peer.cu)中，A 启动一个含 256 个线程的线程块。每个线程读四次，每次读一个数，再把结果写回 A 的本地数组。

```cuda
__global__ void read_peer_4kb(const float* peer_b, float* local_a) {
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        local_a[i] = peer_b[i];
    }
}
// 在 GPU A 上执行，peer_b 指向 GPU B 的可访问分配
read_peer_4kb<<<1, 256>>>(peer_b, local_a);
```

**从指令到事务。** 每轮有 8 个 Warp，每个 Warp 的 32 个线程读取连续、对齐的 128 B。四轮共 32 组访问，合计 4,096 B。@fig-packet 上排的访存单元可以合并相邻访问。边界和有效线程掩码会影响事务数，32 组访问不能直接换算成 32 个报文。

事务层（Transaction Layer，TL）把地址、操作类型和访问范围组织成报文（Packet）。**谁携带数据，取决于操作类型。** Load 发出读请求，数据随响应返回。Store 把要写入的值随请求一起发出。Atomic Add 把加数发给目标 GPU，由目标 GPU 原子地更新数据并返回旧值。如果两个线程各自先读、再加、再写，它们可能读到同一个旧值，最后只保留一次更新。

TL 还负责同步、链路聚合、流控与虚通道（VC）。虚通道共用物理链路，分别维护等待状态。一类报文缺少下游缓冲时，调度器有机会先发送另一类，链路总速率不变。

![从访存事务到交换出口。上两行沿箭头阅读，展示带交换机的路径。下方比较 GP100 的两个包长，绿色和橙色按数据与开销的等效容量分组，不表示字段在线上的位置。依据 NVIDIA [[7]](#ref-7) [[8]](#ref-8) 绘制](images/packet.png){#fig-packet width=100%}

**从报文到 Lane。** 链路按 Flit 依次传送变长的 Packet。GP100 白皮书 [[7]](#ref-7) 中，简单读命令只占 1 个 Flit，带地址扩展、写入 256 B 的请求则占 18 个。每个 Flit 为 128 bit，后者合计 288 B，数据占 16 个 Flit 的等效容量，另有 32 B 开销。这个例子不能用来推断其他报文的头部大小。

@fig-gp100 中，每条链路的数据链路层（Data Link Layer，DL）用 25 bit 循环冗余校验（CRC）保护报文。GP100 的校验范围跨过包的边界，覆盖当前报文头和前一段载荷（若有）。发送端把已发送的包留在重放缓冲区，收到相邻接收端的确认（ACK）才回收。校验失败时接收端不发确认，发送端超时后重放。收到 ACK 只说明相邻设备收到了报文。要完成一次读，GPU A 还得等 B 把数据送回来。

GP100 的 PHY 与控制器之间以 1.25 GHz 传递 128 bit Flit，恰好是单向 20 GB/s。物理层逻辑（PL）处理成帧、扰码和 Lane 对齐，串行器把并行数据转换为每条 Lane 上依次发送的比特，接收端的解串器再将它们还原。两者合称 SerDes。接收端从各条差分线恢复数据和时钟，消除 Lane 之间的到达偏差，再把对齐的内容交给 DL。Flit 描述这里的传输粒度，Lane 描述信号实际经过的物理通路。

**从片内互联到物理端口。** @fig-volta 左图的流式多处理器（SM）位于图形处理簇（GPC）内。两颗 V100 各通过交叉开关（XBAR）接入 NVLink，访问对端 HBM2 无须经 CPU 中转。Copy Engine 也能独立发起搬运，即使搬同样的 4 KB，其并发度和发起开销也可能不同。

![左侧为 Volta 的两颗 GPU 与片上通路，右侧为 H100 SXM 模组及 NVLink 端口。NVIDIA，Hot Chips 2018 第 6 页 [[8]](#ref-8)、Hopper 图 1 [[12]](#ref-12) 和 Hot Chips 2022 第 3 页 [[2]](#ref-2)](images/endpoint.png){#fig-volta width=100%}

[]{#fig-interface}右下图把 Hopper 的线程块、SM、L2 与 NVLink 端口连在一起。接口尽量贴近 L2 的访问语义，让大量线程块能并发发出小请求。图中没有规定每次远端读都在请求方 L2 分配缓存行。

**把报文放回机柜。** 沿 @fig-remote-read 上排追踪其中一笔请求。A 的内存管理单元（MMU）解析地址，片上互联把请求送入 NVLink 控制器。SerDes 把报文送上铜缆，信号从计算托盘进入交换托盘。入口分类并查路由，通过 XBAR 从另一端口发出，再经一段铜缆进入 B。

![一次跨托盘读取的功能路径。蓝色为读请求，绿色为合计返回 4 KB 的读响应。橙色虚线仅在目标 L2 未命中时经过。上下两行共用硬件，省略其他平面与报文重排。模块位置不代表实际芯片布局](images/remote-read.png){#fig-remote-read width=100%}

B 能从 L2 取到数据时，直接沿绿色路径返回。未命中时，内存控制器从 HBM 取数。响应经交换托盘回到 A，与未完成的读匹配，依赖这些值的指令才能继续。逐跳 ACK 只能释放重放缓冲，不能替代这一步。普通 Load 也不会自动触发交换机归约。

沿 @fig-remote-read 再看一次方向。如果 A、C 同时读取 B 上的不同数据，去程的短请求从两个入口汇向 B，回程两份载荷却要先共用 B 的发送口，到了交换芯片才分开。测量时只看 A 的发送计数器，就会漏掉大部分流量。

如果 A 一次只能发起一笔 4 KB 读取，等 1 µs 收到数据后才发下一笔，那么即使链路完全空闲，吞吐量也只有 4.096 GB/s。要用满 H100 的单向 450 GB/s，A 在这 1 µs 内需要同时等待约 110 个 4 KB 块返回。这些已经请求但尚未返回的数据，称为**在途数据**。

### 地址映射、一致性与 NVLink Network {#跨-gpu-访存与数据通路}

**指针怎样指向另一颗 GPU？** 第一轮中，线程 37 使用的 `peer_b + 37` 与 `local_a + 37` 都从各自基址偏移 148 B。两个虚拟地址（VA）分别映射到 B 和 A 的存储。MMU 通过地址转换缓存（TLB）和页表取得目标位置与访问属性。以 DGX-2 为例，发起侧 GPC 执行 VA 到物理地址（PA）的转换 [[8]](#ref-8)，报文携带 PA。NVSwitch 按地址和 Fabric Manager 配置的表项 [[13]](#ref-13) 选择获准的出口。

统一虚拟寻址（UVA）让同一进程中的 A 和 B 可以用同一个指针标识 B 上的内存。**知道地址，还得有权访问。** 程序先用 CUDA [[14]](#ref-14) 的 `cudaDeviceCanAccessPeer` 检查 A 能否直接访问 B，再在 A 上调用 `cudaDeviceEnablePeerAccess(b, 0)`。这只开通 A 访问 B 的方向。数据仍在 B 的 HBM 中，实际走 NVLink 还是 PCIe 取决于两颗 GPU 的连接方式。

::: {.callout-note collapse="true" title="双卡读取校验与显式地址映射"}

在支持 P2P 的双卡机器上，从本节目录运行下面两条命令。第一个参数指定发起读取的 GPU A，第二个参数指定存放数据的 GPU B。

```bash
nvcc -O2 labs/peer.cu -o peer
./peer 0 1
```

程序在 GPU 0 的上下文中查询两个指针。对本例的设备内存，`cudaPointerAttributes` [[15]](#ref-15) 的 `device` 字段应分别给出 1 和 0。再看 `cudaDeviceGetP2PAttribute` [[16]](#ref-16) 返回的原生原子能力。即使这一项为 0，也不据此判定普通读失败。最后逐项核对 1024 个值，才知道这次读是否正确。属性查询不会给出物理页号或经过的交换芯片。

CUDA 的虚拟内存管理接口 [[17]](#ref-17) 可以把这几步拆开观察。用 `cuMemAddressReserve` 预留一段虚拟地址，用 `cuMemCreate` 指定设备 B 并取得物理分配的句柄，再用 `cuMemMap` 把两者关联。此时还要用 `cuMemSetAccess` 给设备 A 赋予相应权限。分配与映射需满足设备查询到的粒度，可以远大于这次读取的 4 KB。这是显式建立映射的另一种编程方式，示例中的 `cudaMalloc` 已经替应用处理了其中的工作。

:::

[]{#nvlink-network-与-nvlink-c2c}两台独立启动的服务器可能使用数值相同的物理地址。Hopper 的 NVLink Network [[12]](#ref-12) 为导出的存储引入独立的网络地址空间。

沿 @fig-network 的红箭头，源 GPU 的 MMU 将 VA 转成网络地址。蓝箭头带着这个地址穿过交换网络，目标端的 Link TLB 再把它译为本地 PA，沿紫箭头访问 HBM。

![Hopper NVLink Network 中的源虚拟地址、网络地址和目标物理地址。NVIDIA，图 9 [[18]](#ref-18)](images/network.png){#fig-network width=100%}

**跨节点共享要传什么？** IMEX 指南 [[19]](#ref-19) 的 @fig-imex 调换了 A、B 的角色。左侧 GPU A 拥有数据，连续的绿色 VA 可以映射到分散的粉色物理页。B 和 C 各自预留不同的 VA，映射到同一组灰色 Fabric Address（FA）。

![一份导出分配与两个独立导入映射。虚线表示映射关系，图中三列分别是进程地址、物理存储与网络地址。NVIDIA，IMEX Overview [[19]](#ref-19)](images/imex.png){#fig-imex width=88%}

只把 A 的指针数值发给 B，B 仍然缺少页表项。A 需导出可共享的分配句柄，驱动和 IMEX 协调导入，B 建立映射并设置访问权限。指令使用 B 的本地 VA，后续数据沿硬件路径往返，无须 IMEX 逐条转发。

**两颗处理器都能读到一块内存，缓存中的副本也会自动保持一致吗？** 这取决于它们之间的互联协议。@fig-c2c 中间的 NVLink-C2C 把 Grace CPU 和 Hopper GPU 接成硬件缓存一致的系统 [[20]](#ref-20)，左侧 LPDDR5X 与右侧 HBM 仍挂在各自的控制器上。右边伸出模组的 18 条 NVLink 4 才是通向其他 GPU 的端口。两处都标了双向 900 GB/s，访问的对象和一致性范围却不同。

![Grace Hopper Superchip 的两种 NVLink。灰色边界内为 CPU、GPU 与 C2C，右侧为 GPU 网络。NVIDIA，图 2 [[20]](#ref-20)](images/c2c.png){#fig-c2c width=100%}

**访问语义怎样随代际改变？** Pascal 就支持对等 GPU 原子操作。在搭配 Volta 的 POWER9 系统 [[11]](#ref-11) 上，CPU 可以直接访问 GPU HBM2，并支持原子操作和缓存，GPU 也可通过地址转换服务（ATS）利用 CPU 页表。这些能力依赖主机配合。把同一型号的 GPU 换到另一种 CPU 平台，必须重新核对主机侧支持。

Ampere 八卡互通仍要逐对检查权限和原子能力。Hopper 的网络地址扩展了可寻址范围，Grace Hopper 的 C2C 则在一个 Superchip 内维护 CPU 与 GPU 的缓存一致性。到 Blackwell 和 Rubin，即使 72 颗 GPU 全部可达，每颗 GPU 仍有自己的 HBM 控制器。共享地址不能保证全柜缓存一致，生产者和消费者也仍需同步。

## NVSwitch 交换芯片架构 {#nvswitch-交换芯片架构演进}

放大 @fig-remote-read 中的交换托盘。能接多少 GPU，先看每颗交换芯片（ASIC）有多少端口。@fig-switch-generations 中，前四列的端口数从 18 增至 72，最后两列保持不变。Rubin 把每个托盘能装下的 ASIC 从两颗增至四颗，给同一批 GPU 提供了更多并行通路。

![五代 NVSwitch。每格代表一个 ASIC 端口，底部标出对应系统的主要变化。端口计数取自 NVIDIA [[8]](#ref-8) [[21]](#ref-21) [[18]](#ref-18) [[10]](#ref-10) [[22]](#ref-22)](images/switch-generations.png){#fig-switch-generations width=100%}

### 从十八端口到七十二端口 {#第一代与第二代-nvswitch-的端口扩展}

第一代 NVSwitch 的芯片布局与逻辑图可以相互核对。@fig-first 上图两侧反复排列的是 PHY 和端口逻辑，中央是 XBAR，下方是管理逻辑。下图把 18 个端口中的首尾两个展开。沿右上角 NVLink 0 的输入箭头向左走，先过 PHY、DL 和 TL，再进入 Port Logic 0。蓝色 PCIe I/O 旁的管理逻辑 [[8]](#ref-8) 负责配置、维护和错误报告。

![第一代 NVSwitch 的芯片布局与 18×18 Crossbar。下图省略中间 16 个端口。NVIDIA，Hot Chips 2018 第 9、10 页 [[8]](#ref-8)](images/first.png){#fig-first width=100%}

第二代 NVSwitch 把端口数从 18 提到 36，每端口仍为单向 25 GB/s。GTC 2020 披露的规格 [[21]](#ref-21) 对应每方向 900 GB/s、收发合计 1.8 TB/s。@fig-ampere 上图是 DGX A100 基板上的交换芯片 [[23]](#ref-23)，下图则把八颗 GPU 接到六颗交换芯片。沿任意一颗交换芯片的连线看，每颗 GPU 都接入两条 Link。八颗 GPU 一共只用掉了这颗芯片 36 个端口中的 16 个。

![第二代 NVSwitch 实物与 HGX A100 八卡连接。上图为 DGX A100 白皮书图 9 [[23]](#ref-23)，下图为 GTC 2020 第 34 页 [[21]](#ref-21)](images/ampere.png){#fig-ampere width=100%}

**第三代开始面向跨节点网络。** @fig-hopper-die 左图上下各有 64 条 PHY Lane，每端口两条，共 64 个端口。按每端口单向 25 GB/s 计算，单向聚合 1.6 TB/s，收发合计 3.2 TB/s。右图把端口逻辑展开，普通转发与网络内归约共用同一套物理接口。

![第三代交换芯片与端口逻辑。左侧紫色区域包含 SHARP，右侧下排给出控制器、ALU 和 Scratch SRAM。NVIDIA，图 3、4 [[18]](#ref-18)](images/sharp-asic.png){#fig-hopper-die width=100%}

[]{#fig-sharp}当不同服务器共用交换设备时，还要限定哪些端口可以互通。NVIDIA [[18]](#ref-18) 为这一代加入了安全处理器，保护数据和芯片配置。端口分区可以把不同端口子集隔离成独立的 NVLink 网络。新增的前向纠错（FEC）模式则处理外部链路上的传输错误。三者分别作用于配置保护、连通范围和传输可靠性。

[]{#nvlink-5-与-nvlink-6-的机柜级交换芯片}**第四、五代都采用 72 端口。** @fig-switch5 上图的 Blackwell NVLink 5 Switch 两侧各有 36 个端口，中间是核心逻辑。GTC 2024 [[10]](#ref-10) 公布了 500 亿晶体管和 3.6 TFLOPS FP8 SHARP 算力。下图的 Rubin 托盘可见四个芯片位置和冷板管路。硬件指南 [[22]](#ref-22) 列出每颗 72 个端口，每托盘共 288 个。

![上图为一颗 Blackwell 交换 ASIC，下图为整个 Vera Rubin 交换托盘。NVIDIA，GTC 2024 第 16 页 [[10]](#ref-10) 与 DGX VR NVL72 硬件指南 [[22]](#ref-22)](images/switch-pair.png){#fig-switch5 width=100%}

[]{#fig-switch6}这里有两个容易重复计数的地方。Blackwell 的 72 个端口各能单向收发 50 GB/s，入口合计 3.6 TB/s，出口也为 3.6 TB/s。收发相加为 7.2 TB/s，同一份转发数据会被计两次。Rubin 的每个交换托盘 [[5]](#ref-5) 集成四颗 ASIC，合计提供 14.4 TFLOPS 的 FP8 网络内算力。

### 交换数据通路、缓冲与流控 {#交换芯片内部数据通路与容量分析}

读请求到达 NVSwitch 后，怎样找到通往 B 的出口？@fig-first 下图中，入口逻辑先识别报文类型，转成芯片内部使用的格式，再由路由逻辑（Routing）选出目的端口。交叉开关（XBAR）负责把入口接到这个出口。出口逻辑跟踪事务，并把数据重新组织成下一段链路上的报文。

沿 @fig-reliability 从右向左，外部链路用 CRC 检错、重放，进入芯片后的 SRAM 和 XBAR 数据通路由 ECC 保护。Port Logic 还要检查访问权限并分配缓冲。若请求通过了 CRC 却没有访问权限，重放不能解决问题。

![首代 NVSwitch 的可靠性边界。右侧链路执行 CRC 与重试，中央 SRAM 和左侧 XBAR 数据通路受 ECC 保护。NVIDIA，Hot Chips 2018 第 12 页 [[8]](#ref-8)](images/reliability.png){#fig-reliability width=92%}

**无阻塞交换也会拥塞。** 给 NVLink 5 Switch 的三个入口各送入 50 GB/s。若出口分别为 4、5、6，XBAR 可同时建立三条通路。若都去端口 4，三个入口合计送来 150 GB/s，出口只能送走 50 GB/s。持续 1 µs 就会积压 100,000 B。这些字节可能在 ASIC 内等待，也可能留在上游。

**出口先让谁走？** @fig-contention 采用通用交换模型。设三个入口都在等待，按等长的传输单元轮转仲裁（Arbitration），每个时隙只给一个入口发送许可。看底部的九个时隙，三个入口各获准三次，各自只有约 16.7 GB/s。若入口 2 先发完，另外两个可以各得 25 GB/s。改变优先级可以让某个入口更早结束，三个入口合计仍受制于同一个端口。

![三个满速入口争用一个出口。方格表示待发送数据，底部彩色条为一种轮转顺序，虚线表示反压。采用教学模型，未指定实际 NVSwitch 队列位置、深度或仲裁策略](images/contention.png){#fig-contention width=100%}

**缓冲能争取多少时间？** 假设这三股流还有 50,000 B 可用缓冲。开始时每纳秒进入 150 B，只能离开 50 B。若输入速率不变，500 ns 后空间就会耗尽。即使三个入口此刻同时停止，端口 4 还需 1 µs 才能排空积压。若 B 一时不能接收，实际出口速率更低，缓冲消耗得更快。

**缓冲快满时，怎么让上游慢下来？** 在信用流控（Credit-based Flow Control）中，下游每腾出一个可用的缓冲位置，就能给上游一份发送额度。上游每发一个传输单元就要花掉一份额度。端口 4 排空得慢，额度也就归还得慢。额度耗尽后，上游只能暂停发送。等待沿路径向上游传递，就形成了反压（Backpressure）。缓冲还要容纳额度往返期间已经发出的数据。

如果不同目的地的报文排在同一条队列里，队首报文在等端口 4，后面去空闲端口 5 的报文也得等。这叫队头阻塞。按目的地分开排队能让去端口 5 的报文先走，端口 4 的带宽仍是 50 GB/s。

MoE 的不同 token 若都选中了 B 上的专家，多个平面最终都要把数据交给 B。去程最忙的接收口，回程就可能变成最忙的发送口。

再看开头的 71 颗 GPU 同时读取 B 的情形。即使 GB300 上 B 的 18 条 Link 全部满速发送，71 颗 GPU 平分 900 GB/s，平均每颗也只能读到约 12.68 GB/s。把不同的权重块分散到多颗 GPU 上，就可以让多个发送端同时提供数据。

### SHARP 与网络内计算 {#第三代-nvswitch-的-sharp-与网络内计算}

现在让数据反向流动。七颗 GPU 分别向 B 发送不同的 token，交换机必须把七份数据都送到 B。若七份数据恰好是同一个梯度向量的部分和，B 可能只需拿到一份相加后的结果。这两种流量即使字节数、起点和终点都相同，交换芯片能做的工作也不同。

看 @fig-hopper-die 右侧下排。只有建立了归约组并由通信库或指令明确提交相应操作，交换芯片才会调用这里的计算单元。普通报文仍按地址转发。

SHARP（Scalable Hierarchical Aggregation and Reduction Protocol）控制器管理并发归约组，第三代公开上限 [[18]](#ref-18) 为 128 组。归约 ALU 支持加法、最小值、最大值和部分逻辑操作，支持的格式包括整数、FP16、BF16、FP32 和 FP64，FP32 峰值为 400 GFLOPS。Scratch SRAM 给计算提供临时工作空间。例如先到的部分和要有地方保存，才能和后到的贡献合并。这里的组数不能用来推算每组缓存容量。

以四颗 GPU 的分块求和为例。把结果按位置切为四段，每颗 GPU 负责一段。负责第 0 段的 GPU 需要合并各方第 0 段的贡献。如果交换机能先求和，通往负责方的出口只需送一份归约结果。反过来，负责方要把结果分给多个接收者时，可以提交一次组播写（Multicast），让交换机在路径分叉处复制。每个接收端仍要收一份，节省的是公共路径上重复发送的字节。

@fig-reduce 的上排对比谁来做加法，下排对比谁来复制。沿用原图的计数，设每个接口涉及 $N$ 份等长分块，传统示例在两个步骤合计各发送、接收 $2N$ 份。归约读把一侧的 $N$ 份接收缩为 1 份，组播写把另一侧的 $N$ 份发送缩为 1 份，合计变为各 $N+1$ 份。取 $N=8$，从 16 份降至 9 份，节省 43.75%。图底接近两倍的结论来自大 $N$ 时的接口流量比。

![两步 All-Reduce 的接口流量。右列把求和与复制移入交换芯片。NVIDIA，图 7 [[18]](#ref-18)](images/reduce.png){#fig-reduce width=100%}

这个比较限定了算法和计数位置。对短消息，建立操作和同步的时间可能更长。浮点求和顺序改变也可能影响末位结果。尤其在专家并行的 All-to-All 中，不同 token 的内容和去向都可能不同，不能把图里的流量折扣乘到所有消息上。

## Scale-Up 拓扑与超节点架构 {#scale-up-网络拓扑演进}

[]{#从计算节点到机柜级超节点}看一张 GPU 互联图，可以先选两颗 GPU，沿着连线走一遍。路上经过几颗交换芯片（ASIC），就是几跳。再看这两颗 GPU 之间有几组可以独立转发的通路，这就涉及**交换平面**。一个平面可以跨两块基板，一个交换托盘也可以装下几颗属于不同平面的 ASIC。

要估计多颗 GPU 同时通信的带宽，可以把系统分成数量相等的两组，找出连接两组的链路。沿一个方向把这些链路的带宽加起来，就能算出这条分界线上的单向容量。

### GPU 直连与节点内交换 {#gpu-点对点直连拓扑}

[]{#dgx-1dgx-2-与-dgx-a100}[]{#fig-cube}**DGX-1 的邻居由基板布线决定。** @fig-dgx1 的分图 (a) 展示八颗 P100 在机箱中的位置，分图 (b) 是其中一个模组。在分图 (c) 中，绿色的 NVLink 将八卡连成 Hybrid Cube-Mesh [[24]](#ref-24) 拓扑。GPU 0 至 3 和 GPU 4 至 7 各组成一个四卡全连接子图，每颗 GPU 剩一条 Link 连向另一组。紫色 PCIe 树另接 CPU 和网卡。

![DGX-1 系统分解、P100 模组与基板连接。NVIDIA，DGX-1 白皮书图 2、3、4 [[24]](#ref-24)](images/dgx1.png){#fig-dgx1 width=100%}

GPU 0 可直接读 1、2、3、4，不能沿纸面上的 0 → 4 → 7 让 GPU 4 自动中继。软件可以显式分两次搬运并同步，或在平台允许时走 PCIe P2P。八卡共 56 个有序对，32 对有直连，实验把其余 24 对留白。两组之间仅有四条 Link，每条单向 20 GB/s，单向二分带宽为 80 GB/s。

[]{#单级与多级交换拓扑}[]{#fig-signal}**DGX-2 用两块基板连通 16 颗 V100。** @fig-boards 的分图 (a) 中，上下两块基板各装有 8 颗 GPU 和 6 颗 NVSwitch。分图 (b) 高亮了上层基板的 GPU 1 和下层基板的 GPU 8。沿任意一条彩线看，数据先到本板的 NVSwitch，再到另一块基板上与它配对的 NVSwitch，最后到达目标 GPU。两块基板上的 12 颗交换芯片组成六对，每对之间有 8 条 Link，共 48 条。

![DGX-2 的双基板互联。上排对照实物装配与六个交换平面，下排展示基板走线、连接板和收发引脚分区。NVIDIA，Hot Chips 2018 第 20、23 页 [[8]](#ref-8) 与技术概览图 1 [[13]](#ref-13)](images/board-path.png){#fig-boards width=100%}

这 48 条 Link 由两块连接板（Plane Card）各承载 24 条。分图 (a) 前方的绿色电路板就是其中一块。分图 (c) 用亮蓝色标出基板上的 NVLink 走线。设计者缩短了交换芯片到连接板的走线，把更多布线长度留给 GPU 到交换芯片这一段，省去了中继器和重驱动器。分图 (d) 右侧还标出了发送（TX）和接收（RX）引脚各自的区域，分区布置有助于降低串扰。

[]{#并行交换平面与全互联拓扑}每块基板各取一颗相互连接的 ASIC，加上它们之间的 8 条 Link，就得到一个覆盖 16 颗 GPU 的交换平面。**同板一跳，跨板两跳，两个方向都能使用六个平面。** 按有序 GPU 对计，112 对同板，128 对跨板。每颗 ASIC 用 8 个端口接 GPU、8 个端口跨板，余下 2 个。板间单向容量为 48×25 = 1,200 GB/s，刚好匹配一侧八颗 V100 的总注入能力。多走一跳增加转发延迟，带宽却可以保持不变。

**48 条跨板链路实际能传多快？** @fig-bisection 记录了 NVIDIA 的跨板测试 [[8]](#ref-8)，其中每个 GPU 都从对侧基板读取数据。横轴为参与的 GPU 数，最右侧 16 颗同时读，双向有效读带宽约 1.98 TB/s。按每条 Link 单向约 25.78 GB/s 的原始线速计算，48 条 Link 的双向总线速约为 2.475 TB/s，读效率约为 80%。若以双向标称带宽 2.4 TB/s 为分母，同一次测试的读效率为 82.5%。

![DGX-2 跨基板并发读，厂商实测。柱高为各参与 GPU 的合计读带宽。NVIDIA，Hot Chips 2018 第 24 页 [[8]](#ref-8)](images/bisection.png){#fig-bisection width=100%}

**DGX A100 的八颗 GPU 共用一块基板。** @fig-ampere 中的八颗 GPU 各向六个平面接两条 Link。每颗 ASIC 只需连接本板八卡，一次读只过一颗 ASIC。四颗 A100 各发 300 GB/s，单向二分仍为 1.2 TB/s，与 16 卡 DGX-2 相同。

HGX H100 [[25]](#ref-25) 将每 GPU 的 18 条 Link 分成 5、4、4、5 四组，分别接入四颗芯片。若把流量四等分，较窄的组在 100 GB/s 就会饱和，整颗 GPU 只能发出 400 GB/s。按 Link 数分流，让较宽的组各分担 5/18，才有机会用满 450 GB/s。

### 多节点 NVLink Switch System {#dgx-h100-与跨节点-nvlink-network}

八颗 H100 的 144 条 Link 都已经接到机内的交换芯片上，怎样再连接另一台服务器？DGX H100 的跨节点方案 [[2]](#ref-2) 用到了机内交换芯片上剩余的端口。看 @fig-hopper 的分图 (b)，蓝线通往 ConnectX-7，绿线通向 GPU，下方紫色 OSFP 接口才通往外部 NVLink 交换设备。这里讨论带外部网络的设计，普通八卡主机未必装有这组接口。

![DGX H100 的跨节点扩展。上排为服务器与端口，下排为机外双 ASIC 交换设备及 32 节点系统。NVIDIA，Hot Chips 2022 第 16–19 页 [[2]](#ref-2)](images/h100-system.png){#fig-hopper width=100%}

[]{#fig-pod}[]{#fig-external}**先数机内，再数机外。** 四颗 ASIC 的 GPU 侧分别接 40、32、32、40 条 Link，外侧接 20、16、16、20 条。每四条外连 Link 合用一个 OSFP，合计 18 个接口。每台服务器可注入 3.6 TB/s，出机箱却只有 1.8 TB/s，上行收敛比为 2∶1。八颗 GPU 同时向外发送，均分后每颗只有 225 GB/s。

32 台服务器共有 128 颗一级 ASIC，引出 32×72 = 2,304 条 Link。分图 (c) 中的 1U 交换设备每台装两颗 64 端口 ASIC。分图 (d) 的 32 节点系统需要 18 台这样的设备，合计 36 颗二级 ASIC。请求先经过源服务器内的一级交换芯片，再经过机外的二级交换芯片，最后进入目标服务器内的一级交换芯片。这样就能看出，**两级网络中的一次跨节点访问要经过三颗交换芯片**。一侧 16 台服务器的上行合计 28.8 TB/s，双向二分为 57.6 TB/s。

**DGX GH200 也有 256 颗 GPU，却把上行加宽了一倍。** @fig-gh200 底部每八颗 Grace Hopper Superchip 通过专用线缆接到一级设备，LinkX 线缆再连到顶部的 36 台二级设备。这里的 36 按设备计。NVIDIA [[3]](#ref-3) 将这套网络定义为两级无阻塞胖树。

![DGX GH200 的两级 NVLink Switch System。下方为两个八颗 Superchip 的端点组，省略其余同构连接。NVIDIA，图 2 [[3]](#ref-3)](images/gh200.png){#fig-gh200 width=98%}

DGX GH200 白皮书第 9 页 [[26]](#ref-26) 说明每台二级交换设备通过 32 个 OSFP 接口引出 128 个 NVLink 端口。36 台合计 4,608 个端口，恰好等于 256 颗 GPU 各接 18 条 Link。与前一方案相比，二级设备从 18 台增至 36 台，跨组容量也增加了一倍。

**同一个系统为什么有三个带宽数字？** 让一侧 128 颗 GPU 各以 450 GB/s 向另一侧发送，得到单向 NVLink 二分容量 **57.6 TB/s**。反方向也同时跑满，得到双向 **115.2 TB/s**。白皮书第 6 页 [[26]](#ref-26) 还列出 **128 TB/s**，其中另有 12.8 TB/s 来自 InfiniBand。把第三个数用在一笔 NVLink 远端读上，就把另一张网络也算进来了。

**同一条 Load 可以访问哪种存储？** 把 4 KB 分别放进另一颗 Superchip 的 Hopper HBM3 和 Grace LPDDR5X。扩展 GPU 内存（Extended GPU Memory，EGM）让 GPU 能经 NVLink 访问映射好的远端系统内存。@fig-egm 左侧的 Hopper 发起读取，右侧拥有数据。箭头指向访问目标，数据反向返回。

![Grace Hopper 跨 Superchip 访存。橙色通向对端 HBM3，蓝色长箭头通向对端 LPDDR5X，蓝色短箭头只访问本地 Grace。中央 NVLink 省略了交换层。NVIDIA，图 11 [[20]](#ref-20)](images/egm.png){#fig-egm width=100%}

- **读远端 HBM3。** 源 GPU 的 MMU 解析映射，读请求经 GPU NVLink、@fig-gh200 中的 NVSwitch 网络和目标 GPU 的 NVLink 端口，进入目标 Hopper 的内存子系统。若 L2 未命中，由 HBM 控制器取数。路径在 Hopper 一侧结束。
- **读远端 LPDDR5X。** 前半程相同。到达目标 Hopper 后，请求还要经这颗 Superchip 内的 NVLink-C2C 进入 Grace 的片上互联，再由 Grace 的内存控制器访问 LPDDR5X。返回的 4 KB 还要穿过这段 C2C。图左侧的短蓝箭头则只过本地 C2C，无须占用机外交换端口。

两次读的差别在建立映射时就已确定。CUDA 的 EGM 指南 [[27]](#ref-27) 用主机 NUMA 节点标识选择系统内存的位置。它与 GPU 编号不同。分配和映射完成后，程序可以用相似的指针访问两份数据，性能分析却要分别检查目标 HBM，或目标 C2C 与 LPDDR 的可用带宽。

### Blackwell 与 Rubin 机柜级互联 {#blackwell-gb200-与-gb300-nvl72}

[]{#fig-rack}把 @fig-gb300-system 中间的 9 个交换托盘作为分界，上下分别是 10 个和 8 个计算托盘。Blackwell 与 Rubin 都保留了这 18 个计算托盘，每个装两颗 CPU 和四颗 GPU，整柜共 72 颗 GPU。两代系统的 GPU 数量相同，为什么 Rubin 能提供更多带宽？关键在于每个交换托盘容纳了多少颗交换芯片。

把一个计算托盘抽出来。@fig-compute 上图 [[28]](#ref-28) 标出 GB300 上的四颗 Blackwell Ultra GPU、两颗 Grace CPU、ConnectX-8 和 BlueField-3。下图的紫色双箭头是 NVLink-C2C，连接 Grace 与两侧 GPU。蓝色和橙色路径通向网卡、存储及其他 I/O。读取本托盘 CPU 内存和读取另一托盘的 GPU 内存，在离开 GPU 时就选择了不同的接口。

![GB300 计算托盘俯视图 [[28]](#ref-28) 与逻辑设计。下图为 NVIDIA 参考架构图 3 [[4]](#ref-4)，重点显示 C2C 和 PCIe 分工](images/compute.png){#fig-compute width=100%}

[]{#vera-rubin-nvl72-与异构超节点}[]{#fig-rubin}沿 @fig-gb300-plane 左侧的 GPU 1 向上走，Blackwell 每颗 GPU 用 18 条 Link 接入 18 颗 ASIC。右侧 Rubin 的一颗 GPU 接到 36 颗 ASIC。两图中每颗芯片都独立连通 72 颗 GPU，因而这里每颗 ASIC 恰好构成一个平面。DGX-2 要用两颗 ASIC 才构成一个平面。

![左侧为 GB300 交换托盘与 18 个平面，右侧为 Vera Rubin 的 36 个平面。NVIDIA，参考架构图 4 [[4]](#ref-4) 与 Rubin 图 11 [[5]](#ref-5)](images/plane-compare.png){#fig-gb300-plane width=100%}

- **GB200 / GB300。** 9 个交换托盘，每托盘 2 颗 ASIC，共 18 个平面。每平面 72 个 GPU 端口，合计 1,296 条 Link。72 颗 GPU 各发 900 GB/s，总注入为 64.8 TB/s，收发合计 129.6 TB/s。取一半 GPU 发送，单向二分为 32.4 TB/s。
- **Vera Rubin。** 9 个交换托盘，每托盘 4 颗 ASIC，共 36 个平面。每平面仍有 72 个 GPU 端口，合计 2,592 条 Link。每颗 GPU 的双向带宽为 3.0 TB/s [[6]](#ref-6)，单向可发送 1.5 TB/s。72 颗 GPU 的总注入带宽为 108 TB/s，收发合计 216 TB/s，单向二分带宽为 54 TB/s。

再沿 @fig-remote-read 的两段铜缆回看实物。@fig-cartridges 中的 Cable Cartridges 将大量连接装成无源铜缆背板，与液冷歧管和供电母排共用机柜背面。A 到 B 只需经过中央托盘的一颗 ASIC，中途的计算托盘不转发。Link 是双向电气连接，不能按 Link 数直接采购同样多的独立线束。

![DGX GB200 机柜背部的铜缆组件、液冷歧管和供电母排。NVIDIA，DGX GB Rack Scale Systems User Guide [[28]](#ref-28)](images/cartridges.png){#fig-cartridges width=94%}

相同托盘高度里放入更多芯片，还要为 @fig-switch5 下图的冷板、供电和管理部件留出空间。Rubin [[5]](#ref-5) 支持交换托盘热插拔和流量重路由。若按等宽平面估算，Rubin 损失一颗 ASIC 影响 1/36 的端点容量，损失一整托盘却会同时带走四个平面，即 1/9。实际降级取决于隔离和重配置。

**再接一柜，哪里还有端口？** NVIDIA 在 GB200 的架构介绍 [[29]](#ref-29) 中给出单域最多 576 颗 GPU 的扩展规模。单柜 72 端口 ASIC 已全部接给 GPU，把八柜并排放置并不会自动得到 576 GPU 的一跳网络。

试算一个连接 144 颗 GPU 的平面。沿 @fig-leaf-spine 从下向上看，每颗下层交换芯片（Leaf）用掉 36 个端口连接 GPU，余下 36 个端口分成两束，各用 18 条 Link 接向一颗上层交换芯片（Spine）。每颗 Spine 收到四束，正好用完 72 个端口。

![假想的 144 GPU 两级交换平面。蓝线与橙线分别通向两颗 Spine，每条斜线代表 18 条 Link。全图有 4 颗 Leaf、2 颗 Spine 和 144 条层间 Link。此图为容量模型，未对应已发布产品](images/leaf-spine.png){#fig-leaf-spine width=100%}

让 Leaf 0 下的 36 颗 GPU 同时向 Leaf 3 下的 36 颗 GPU 发送。若所有流都选蓝线，Spine 0 方向只有 18 条 Link，另一半上行闲置。两束各承担一半才有机会用满 36 条上行。**上下行总容量匹配只是无超额订阅的必要条件。** 具体流量能否跑满，还取决于目的端分布、路由、分流和交换调度。

每个平面需要六颗 ASIC。复制 18 个平面要用 108 颗 ASIC、2,592 条层间 Link 和同样多的 GPU 侧 Link。两套独立的 Blackwell NVL72 合计只有 36 颗交换芯片，还缺少这套层间网络。

[]{#拓扑性能指标与仿真分析}**实验一 · 拓扑、带宽与延迟。** 先看 @fig-cuts 左侧的端点，再看右侧的切面。GH200 的 256 颗 GPU 提供了更宽的单向切面，但每颗只能注入 450 GB/s，跨组需三跳。Blackwell NVL72 只有 72 颗 GPU，每颗却能注入 900 GB/s，任意一对只隔一跳。

![八套系统的理论二分容量。对数横轴从 0.01 TB/s 起，绿条只表示单向。各系统仅计 NVLink 标称容量 [[2]](#ref-2) [[26]](#ref-26) [[4]](#ref-4) [[6]](#ref-6)](images/cuts.png){#fig-cuts width=100%}

假设一个任务只用八颗 GPU。在 DGX GH200 上，若八颗 GPU 都在同一组，数据就不经过二级交换设备，再宽的跨组链路也帮不上忙。若把它们分到不同组，跨组通信要多经过两颗交换芯片。在 Blackwell NVL72 上，无论这八颗 GPU 分布在几个托盘里，彼此都只隔一跳。对频繁同步的 Decode 来说，每一步都可能要等最慢的那条路径。

对一笔读，带宽还取决于发起方能同时维持多少请求。@fig-read-curve 固定每流 128 个 4 KB 在途块和 1 µs 的窗口周转时间。DGX-2 跨板读从 4 KB 增至 4 MB，每流有效带宽由 3.34 升至 143.83 GB/s，逐渐逼近 150 GB/s 的路径上限。

![实验一默认单对读。横轴为每流消息量，对数刻度。纵轴为仿真有效带宽。两款 NVL72 的曲线重合。八卡系统取末卡为接收端，DGX-1 的这对 GPU 无直连，故不画线](images/read-curve.png){#fig-read-curve width=100%}

**为什么两款 NVL72 的带宽不同，曲线却重合？** 每条流最多同时等待 128 个块，1 µs 内只能收回 512 KB 数据，折合约 524 GB/s。这个速度足以用满 A100 和 H100 的链路，却低于两款 NVL72 的端点带宽。把窗口扩大到 256 个块，GB300 就有机会达到 900 GB/s。Rubin 要达到 1,500 GB/s，至少需要 367 个块。

如果多颗 GPU 一起向同一颗 GPU 发送，瓶颈还会转移。即使每个发送端都能保持足够多的请求，所有数据最后仍要共用一个接收端。

::: {.callout-note collapse="true" title="展开实验一 · 拓扑、带宽与延迟"}

[单独打开拓扑实验](labs/lab.html?topology)。先看直连矩阵的空白和各路径的跳数，再比较单对与多对一。

<iframe src="labs/lab.html?topology" title="实验一，NVLink 物理路径、端口竞争与二分带宽" width="100%" height="1500" style="border:0;padding:0;display:block;box-sizing:content-box"></iframe>

:::

::: {.callout-note collapse="true" title="实验一的有向图、窗口模型与实机对照"}

实验一把每条物理连接拆为两条有向边，同一对端口组里的并行 Link 合并计容量。每条数据流按 Link 数比例分配到各平面，经过同一有向边的份额相加，再检查每颗 GPU 的发送和接收上限。所有并发流等长、同时开始，按相同速率推进。这样，任一条边或一个接收端先满载，就决定了每流上限。

对远端读，还要看并发窗口。把每流可维持的在途数据记为 $W$，周转时间记为 $L$，容量竞争后能分到的速率记为 $B_{\rm path}$。假定远端内存供数充足，每流有效载荷 $S$ 的完成时间近似为

$$
t(S)=\alpha+\frac{S}{\min(B_{\rm path},\,W/L)}.
$$

这里的 $\alpha$ 只付一次，代表从发起到开始取得数据的固定开销。实验假设基础开销 0.9 µs，每段物理链路单程另加 0.05 µs。$L$ 只用来限制长流的稳态速率，默认 1 µs。窗口按 4 KB 等效块计，短消息按连续传输近似处理。若 B 的 L2 或 HBM 只能以更低速度供数，还应把这个速率加入分母的最小值。所有时延参数都是教学假设。

**分离布线和线速的贡献。** 把所有端点固定为单向 80 GB/s，DGX-1 从 G0 到 G1 只能用一条直连 Link，得到 20 GB/s。HGX H100 可以集中多个平面的容量，单对上限为 80 GB/s。若七个源同时发往 G1，每流只剩 11.43 GB/s，瓶颈转到接收端。

在自己的机器上，可以先记录拓扑，再分别测 SM 和 Copy Engine。NVIDIA 的 nvbandwidth [[30]](#ref-30) 提供这两组测试。读矩阵要按工具输出的箭头确认方向，比较同一设备对、同一缓冲区大小和同一测量方式。

```bash
nvidia-smi topo -m
nvbandwidth -l
nvbandwidth -t device_to_device_memcpy_read_sm
nvbandwidth -t device_to_device_memcpy_read_ce
```

单对测试能检查某两颗 GPU 间的有效带宽。把矩阵里各自独占路径时的峰值相加，无法重现 @fig-bisection 的并发实验。后者要求所有参与者在同一个测量窗口跨板取数，还要校验各自的接收内容。两项实验的仿真结果也都没有使用上述跨板测试的 80% 读效率 去校准后续产品。

在本节目录运行 `node labs/check.js`，可分别核对六套系统的固定端点与标称配置。

:::

### NVLink Fusion 异构互联 {#nvlink-fusion-与异构超节点兼容架构}

NVLink Fusion [[31]](#ref-31) 给出了两种接入点。@fig-fusion-endpoints 左侧换掉与 Rubin 配套的 CPU，右侧保留 Vera CPU，换成定制加速器（XPU）。两种方案对开篇那次读取的影响不同。

![NVLink Fusion 的两条接入路径。左侧的定制 CPU 对接 Rubin，右侧的定制 XPU 通过 Chiplet 接入交换网络。NVIDIA，依次为图 7、图 6 [[31]](#ref-31)](images/fusion-endpoints.png){#fig-fusion-endpoints width=100%}

**定制 CPU。** 左图从 CPU 片上互联经 CHI 接口、C2C Hub 和 NVLink-C2C PHY 到达 Rubin。集成方要让逻辑 IP、I/O、主机内存控制器和一致性机制配合，处理地址范围、原子操作和内存顺序。通往其他 GPU 的机柜网络仍由 Rubin 接入。

**定制 XPU。** @fig-fusion-stack 左图中，计算核心（PE）和 HBM 控制器接入片上网络（NoC）。封装内与 UCIe 兼容的链路层和物理层承载类 CHI 事务。NVLink Chiplet 转换事务表示，经控制器和高速 PHY 接入交换网络。UCIe 只覆盖两个裸片间的连接。

![左侧为 XPU 与 NVLink Chiplet，右侧为计算托盘和交换托盘的软件接口。NVIDIA，Hot Interconnects 2025 第 11、13 页 [[1]](#ref-1)](images/fusion-stack.png){#fig-fusion-stack width=100%}

以读取 4 KB 权重为例。如果只有 DMA 引擎能访问对端内存 [[1]](#ref-1)，它需要先把权重搬到本地缓冲区，计算核心才能读取。若计算核心也能直接访问这段映射，便可用 Load 指令取数。两种接法都需要明确支持哪些原子操作，以及何时能看到对方写入的数据。

右图的驱动与 NVL Bridge Library 负责映射管理，Fabric Management 负责发现端点、配置转发和故障隔离。NCCL 分列 GPU 与 XPU 的硬件抽象层（HAL）。验收应分别验证互读、同步、归约类型及所选算法。接入同款交换托盘，不能保证 XPU 可以执行 CUDA 二进制或使用 GPU 的 SHARP 路径。

UALink 联盟 [[32]](#ref-32) 发布多厂商共同遵循的协议、链路与管理规范。Fusion 让合作方在 NVIDIA 平台集成 IP、芯粒和软件接口，支持范围取决于端点与版本。它没有把 NVLink 变成完全开放的通用协议，也不意味着 UALink 端口可以直接连接 NVLink Switch。

## Scale-Up 与大模型性能 {#scale-up-架构与大模型性能}

两颗 GPU 各送来一行数字，交换机能不能把它们加成一行再发出去？这取决于两行数字各自代表什么。

### TP、EP 与模型通信模式 {#模型通信模式与物理拓扑映射}

**张量并行（TP）如何合并部分和？** @fig-tp-ep 左侧是 Megatron-LM [[33]](#ref-33) 的前馈层。上投影按列切分，两个分支用同一输入 $X$，分别乘 $A_1$ 和 $A_2$。激活后，两个分支分别与下投影矩阵中对应的行相乘。对同一个输出位置，两个分支各算出一部分，分别记为 $Z_1$ 和 $Z_2$。

绿色的 $g$ 表示前向的 All-Reduce。它把 $Z_1$ 和 $Z_2$ 逐元素相加，再让两颗 GPU 都拿到完整输出。通信库若选用 SHARP，交换机可以先合并对应元素。若下一层只需要自己的序列分片，还可先做 Reduce-Scatter，等需要完整输入时再做 All-Gather。

![TP 和 EP 经过交换网络的两类数据。左侧取自 Megatron-LM 图 3(a) [[33]](#ref-33)，右侧示意一次 MoE 分发中的两条独立传输，省略其余分支](images/tp-ep.png){#fig-tp-ep width=100%}

右图中，GPU 16 上的 token A 要交给专家 0，GPU 17 上的 token B 要交给专家 8。即使两行向量形状相同，把它们相加也会让两个专家都拿不到正确输入。这时 NVSwitch 要做的是按目标转发并缓解出口竞争。

训练还要沿分片边界传回梯度。Megatron Core [[34]](#ref-34) 中前向的 All-Gather 可以对应反向的 Reduce-Scatter。多个微批反复经过同一边界，持续带宽和通信能否与矩阵乘重叠都会影响训练时间。

**专家并行（EP）怎样形成热点？** 路由器为每个 token 选择专家，专家的部署位置决定数据要发给哪颗 GPU。即使每颗 GPU 放置的专家数量一样，只要几个热门专家恰好在同一颗 GPU 上，它的接收端口就可能比其他端口忙得多。

MoE 预训练用 All-to-All 分发器 [[35]](#ref-35) 时，Dispatch 送出激活，Combine 送回专家输出。反向还要送出输出梯度、取回输入梯度。数据并行副本间的参数梯度归约应与这四次交换分别计账。

以 @fig-dispatch 为例。32 颗 GPU 连续分配 256 个专家，专家 0 至 7 都在 GPU 0。GPU 16 上的同一个 token 选中了其中四个。按专家逐份发送，需要四行 BF16 激活。若把同一目的 GPU 的请求合并，GPU 16 只送一行和相应路由信息，GPU 0 在本地把它交给四个专家。图中只画这四个分支，其余十二个按各自的目的地处理。

![EP 32 的热点样例。左侧按专家发送 48 KB，右侧按目的 GPU 发送 12 KB 后在本地分发。两种方式均执行四次专家计算](images/dispatch.png){#fig-dispatch width=100%}

若 GPU 0 拿到了路由权重，还可以在当地对四份输出做加权求和，回程只发一份。这个优化在专家端完成，依赖 token 与权重的对应关系，不能交给交换机自动合并。

**推理时，Prefill 和 Decode 为什么会选不同的并行度？** 设有 256 条序列，Prefill 每条处理 64 个 token，常规自回归 Decode 每条每步只处理一个。当隐藏层宽度为 6144、数据类型为 BF16 时，每个 token 对应一行 12 KB 的激活。一次 TP 归约中，每个参与进程（Rank）在 Prefill 阶段要处理 16,384 行，共 192 MB。Decode 每步只处理 256 行，共 3 MB。实际传输量还取决于归约算法。若只剩一条序列在生成，后一个数会降到 12 KB，但这一层依然要等归约结果，后续层才有完整输入。

EP 还要把这些行分给多个目的地。Prefill 容易形成注入突发。Decode 每个目的地可能只收到几行，打包和等待最慢专家的开销却会逐步重复。扩大 EP 能减少单卡驻留的专家，也可能让传输更零散。

| 工作负载 | 常见的通信边界 | 拓扑映射时先查什么 |
|---|---|---|
| Dense 预训练 TP | 部分和归约、序列分片收集与散发 | 大张量的持续带宽，归约组能否留在同一高速域 |
| MoE 预训练 EP | 前向分发与回收、反向梯度交换 | 热门专家的收发口，副本同步是否与其争用 |
| Prefill TP / EP | 成批激活归约、token 分发 | 端点注入带宽和跨域切面能否承受突发 |
| Decode TP | 每步逐层执行短消息集合操作 | 启动、交换跳数和同步等待 |
| Decode EP | 分散的短消息与回程合并 | 非空目的地数、最忙 Rank 和最晚返回的分支 |
| 多模态与视频 DiT | 长序列重排、激活交换 | 跨组大张量传输与每轮同步 |

在视频扩散 Transformer（DiT）中，长序列并行 [[36]](#ref-36) 也会用到 All-to-All。沿 @fig-ulysses 的两个红箭头，DeepSpeed-Ulysses [[37]](#ref-37) 先把按序列切分的 Q、K、V 重排成按 head 切分，让每张卡看到部分 head 的完整序列。Attention 结束后，第二次交换恢复原来的序列分片。

![DeepSpeed-Ulysses 的两次 All-to-All。左侧输入沿序列切分，中间各卡并行计算不同 head，右侧恢复序列分片。Jacobs 等，图 2 [[37]](#ref-37)](images/ulysses.png){#fig-ulysses width=100%}

以四卡、四个 head 为例。第一次交换前，每卡看到四分之一序列上所有 head 的数据。交换后，每卡拿到一个 head 在全部位置上的数据，可以独立算出完整的注意力。第二次交换后，每个位置的四个 head 又回到同一张卡，后续投影就能按原来的序列分片继续计算。

帧数增加会同时放大两次重排的张量。与 @fig-dispatch 的 MoE 不同，均匀分片时 Ulysses 的目的地可由张量布局预先确定，MoE 的热列要等路由器选出专家才知道。两者都要保留不同的输入内容，不能套用 SHARP 的归约加速比。

### MoE 通信仿真与超节点设计 {#llmsys-500b-a40-moe-仿真分析}

**同样是 32 颗 GPU，把它们连成一个高速通信域，和分成四个八卡域，跑一层 MoE 要差多久？**

LLMSys-500B-A40 v1.2 共有 48 层，实验二选取其中一层。模型隐藏层宽度为 6144，每层有 256 个路由专家和 1 个本地共享专家，每个路由专家的中间层宽度为 2176。每个 token 选中 16 个不同的路由专家，实验只模拟这些分支。当 EP 规模分别为 8、16、32、64 时，每颗 GPU 分别放置 32、16、8、4 个编号连续的专家。

先看 EP 32。将 16,384 个 token 平均分给 32 颗 GPU，每颗分到 512 个。按专家逐份发送，BF16 每行 12 KB，每个 token 有 16 个分支，所以 Dispatch 的逻辑数据量为 3,072 MB。均匀路由时 1/32 留在原卡，剩余 2,976 MB 进入网络。每颗 GPU 平均发送 93 MB，也接收 93 MB。

换成四个八卡域后，只有四分之一的专家在发送方所在的域内。每四份数据就有三份需要跨域，合计 2,304 MB。平均到每个域，八颗 GPU 要共用一个出口发出 576 MB。

均匀路由按全局 token 编号循环选择专家。热点路由则让指定比例的 token 优先选择专家 0 至 3，仍保持每个 token 命中 16 个不同的专家。两种路由的总计算分支数相同，区别在于最忙的 GPU 要接收多少行、执行多少次专家计算。

**怎样找出最慢的链路？** 先把每条链路承担的数据量除以它的带宽，再找出耗时最长的那条。用矩阵 $M$ 记录各颗 GPU 之间的流量，$M_{ij}$ 是 GPU $i$ 发给 GPU $j$ 的字节数。留在本地的数据不经过交换网络，因此对角线记为零。若流量中有比例 $r_{ij,e}$ 经过有向链路 $e$，就把这部分字节累加到该链路。这样就得到了链路的总传输量 $D_e$。设链路的单向带宽为 $B_e$，传完这些数据至少需要 $D_e/B_e$ 的时间。

$$
D_e=\sum_{i,j} M_{ij}r_{ij,e},
\qquad
T_{\mathrm{phase}}\geq\max_e\frac{D_e}{B_e}.
$$

以单域中的一颗 GPU 为例。它要发出 93 MB 数据（97,517,568 字节），在 900 GB/s 的单向带宽下至少需要 108.35 µs。如果 18 条 Link 均匀分担，每条传约 5.17 MB，单向带宽为 50 GB/s，18 条并行传输也需要 108.35 µs。

发送端的时间只是下限。如果许多 GPU 同时发给同一个目标，还得看目标接收端能否及时收完。跨域传输还要检查源域出口和目的域入口，只有留在域内的数据才不占用这两处带宽。

**比较条件。** 两种方案都用 32 颗 GPU，每颗单向 900 GB/s。分域方案中，每八卡域有独立的全双工出口，单向 400 GB/s，域间核心无额外收敛。端点、域出口和入口允许流水传输，每阶段取最慢资源。Dispatch 和 Combine 各加 5 µs 启动开销。模型不另计协议头、路由元数据、填充、排队或随参与方数量变化的同步成本。

**计算假设。** 一次路由专家调用包括门控、上投影和下投影，按一次乘加计两次浮点操作，每个分支约需 $6\times6144\times2176$ 次浮点操作。假设每颗 GPU 持续提供 **250 TFLOPS**，用调用次数最多的 GPU 估计计算时间。均匀 Prefill 时每卡处理 8,192 个分支，约需 2.63 ms。这个算力是可调的教学假设。

@fig-moe-time 中的两条绿色区段一样长。扩大通信域缩短的是两端的蓝色和橙色区段。四个八卡域中，两次通信合计约 3,029.90 µs。改成单域后只需 226.71 µs。把相同的计算时间加回去，单层串行时间从 5.66 ms 降至 2.86 ms。**分域与单域的通信时间比为 13.36 倍，单层串行时间比为 1.98 倍。**

![实验二的默认 Prefill 结果。两行共用线性时间尺度，依次为 Dispatch、路由专家矩阵乘和 Combine。比值由未舍入的仿真结果计算，仅覆盖本层的三个串行阶段](images/moe-time.png){#fig-moe-time width=100%}

在[实验热力图](labs/lab.html?moe)中，每行对应一颗发送 GPU，每列对应一颗接收 GPU。若分发和回收都用 BF16，去程发给谁，回程就从谁那里收回等量数据，所以 Combine 矩阵恰好是 Dispatch 矩阵的转置。若去程用 FP8，每行从 12 KB 减至 6 KB，单域去程链路占用从 108.35 降至 54.18 µs，回程仍需 108.35 µs。忽略量化开销，两阶段合计只省下四分之一的链路时间。

::: {.callout-note collapse="true" title="展开实验二 · 比较通信域、专家热点与 Prefill / Decode"}

<iframe src="labs/lab.html?moe" title="实验二，Prefill 与 Decode 的 MoE 路由、端口负载和单层执行时间" width="100%" height="1800" style="border:0;padding:0;display:block;box-sizing:content-box"></iframe>

:::

::: {.callout-note collapse="true" title="实验二的路由、代码与复算"}

token 0 从专家 0 开始，相邻候选间隔 17，超过 255 就回绕。下一个 token 把起点移后 73 位，每 256 个 token 的起点恰好遍历全部专家。热点模式取每个周期的前一部分 token，强制先选专家 0 至 3，再沿原顺序补齐 16 个。全组不足 256 个 token 时按全组取比例。

源 Rank 连续分配 token。EP 32、Decode 共 256 个 token 时，每卡只有 8 个，前 25% 的强制命中集中在前 8 个源 Rank。这个确定性分布与随机采样的真实负载会有差异。

下面是实验中从单阶段矩阵累加有向负载的核心循环。连续八个 Rank 构成一域。循环结束后，分别取四组计数器的最大值，除以各自容量。单域对照只需要前两组计数器。

```javascript
for (let i = 0; i < n; i++) {
  for (let j = 0; j < n; j++) {
    const bytes = M[i][j];
    const src = Math.floor(i / 8), dst = Math.floor(j / 8);
    tx[i] += bytes;
    rx[j] += bytes;
    if (src !== dst) {
      up[src] += bytes;
      down[dst] += bytes;
    }
  }
}
```

在本节目录运行 `python3 labs/sync.py --check` 核对模型配置，再运行 `node labs/check.js` 复算两个实验。[仿真核心](labs/engine.js)与[校验用例](labs/check.js)覆盖六代拓扑路径、二分容量、分发与回收的字节守恒、热点路由、精度切换、两种负载和单层时间比。

:::

**跨域出口要多宽？** 先扣除启动时间，单域两阶段链路下界为 216.71 µs。分域时每个出口的 576 MB 要占用 1,509.95 µs，两阶段为 3,019.90 µs。若想与单域同时结束，出口要能在 108.35 µs 内发完 576 MB，约需 5,574 GB/s。

EP 8 时数据留在一个域，通信下界约 783 µs。EP 16 首次跨域，每域发送 768 MB，两阶段下界升到约 4,027 µs。到 EP 64，跨域总量仍在增加，分摊流量的出口却更多了。每域只发 336 MB，时间回落到约 1,762 µs。

**热点改变了哪一段？** EP 32 时让 25% 的 token 优先选择前四个专家。@fig-dispatch 的 token 8192 就属于这组。Dispatch 总量仍为 2,976 MB，最忙接收端却从 93 MB 增至 268.10 MB。分发时接收数据最多的 GPU，在回收时也要发出最多的数据。单域两阶段链路下界从 216.71 增至 624.72 µs。按目的 GPU 合并后，最忙端口降到 113.34 MB，下界回落到 264.11 µs。GPU 0 承担的专家计算仍需约 7.58 ms，缩短这段时间要调整专家放置、复制或路由。

**同样的 256 条序列进入 Decode。** 保持 EP 32、均匀路由和每阶段 5 µs 的固定开销。在 Decode 中，每对发生通信的 GPU 之间，单向平均只发送 4 行 BF16 激活，共 48 KB。

| 同一层的通信读数 | Prefill | Decode |
|---|---:|---:|
| 本次全组 token | 16,384 | 256 |
| 非空 GPU 对平均 Dispatch 数据 | 3 MB | 48 KB |
| 最忙端点的 Dispatch 数据 | 93 MB | 约 1.45 MB |
| 单域 Dispatch 链路占用 | 108.35 µs | 1.69 µs |
| 单域两阶段通信估计 | 226.71 µs | 13.39 µs |
| 其中固定开销占比 | 4.4% | 74.7% |
| 四个八卡域的两阶段通信估计 | 3,029.90 µs | 57.68 µs |

端点单向带宽为 900 GB/s，5 µs 恰好能送 4,500,000 B，约合 4.29 MB。把最忙端点的一次传输量与这个数比较，Prefill 主要在传数据，Decode 则要花更多时间启动。若端点带宽翻倍，单域 Decode 的两阶段估计时间只从 13.39 µs 降到 11.69 µs。若把每阶段开销从 5 µs 降到 2 µs，原端点也能做到约 7.39 µs。换到四个八卡域，Decode 又要等窄出口，不能一概将小批量归为延迟受限。

保持 Decode，让 25% 的 token 命中前四个专家。EP 从 32 增至 64，单域估计从 19.15 µs 降到 17.89 µs。观察矩阵的第 0 列，GPU 0 从托管八个专家变成四个，但最热的四个仍全部留在这里。多出的 GPU 分走了其他专家，最忙的接收口没有随卡数翻倍而减半。

[]{#超节点扩展与硬件设计权衡}在 EP 32、均匀路由的 Prefill 中，假设 32 颗 GPU 接入同一个无拥塞的单级网络。NVLink 4、5、6 的端点单向带宽分别为 450、900、1,500 GB/s，两阶段通信的传输时间下界依次为 433.41、216.71、130.02 µs。若将端点单向带宽提高到 1,800 GB/s [[5]](#ref-5)，下界可降至 108.35 µs。这个算例只改变端点带宽，实际的八卡 HGX H100 无法单独容纳这个 EP 组。

在四个八卡域中，共享出口只有 400 GB/s，三代端点都要等出口。扩大域可以绕开窄切面，提升端点带宽主要帮助已具备充分并发的传输，重新安排专家则可能同时减轻通信和计算偏斜。

每项选择都要付出物理代价。增加单级域内的 GPU 数需要更多交换端口，增加平面需要更多引脚、铜缆、电力与冷却。时间线只串行计算路由专家的三个阶段，未模拟 Attention、共享专家、通信重叠或跨层调度，不能把时间比外推成端到端 Goodput。

## 总结与思考

回到机柜顶部的 GPU A。它读取底部 GPU B 的 4 KB 权重，只需经过一颗 NVSwitch，因为每个交换平面都连到了全部 72 颗 GPU。**一跳说明路径短，却没有告诉我们还要等多久。** A 发出的请求太少，链路就会闲置。其他 GPU 也在读 B，A 就要和它们分享 B 的发送带宽。

一层 MoE 也会遇到同样的问题。即使 Dispatch 总量一直是 2,976 MB，几个热门专家集中到一颗 GPU 上，就能让它的接收量从 93 MB 增至约 268 MB。评估 [Scale-Up 架构](../06-OpenScaleUp/section.qmd) 时，先找出最后传完数据的端口。若许多 GPU 争用同一个跨域出口，可以调整通信组的部署。若数据都汇入同一颗 GPU，则可以分散热门专家，或把发往同一目的地的重复数据合并。

## 参考与引用

1. []{#ref-1}**会议报告** Krishnan Geeyarpuram，[Building Custom AI Infrastructure with NVLink Fusion](https://hoti.org/assets/slides/2025_08_21_day2_Invited_talk_NVIDIA_NVLink_Fusion.pdf)，Hot Interconnects，2025
2. []{#ref-2}**会议报告** Alexander Ishii、Ryan Wells，[THE NVLINK-NETWORK SWITCH: NVIDIA’S SWITCH CHIP FOR HIGH COMMUNICATION-BANDWIDTH SUPERPODS](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)，Hot Chips 34，2022
3. []{#ref-3}**技术文章** Pradyumna Desale，[Announcing NVIDIA DGX GH200: The First 100 Terabyte GPU Memory System](https://developer.nvidia.com/blog/announcing-nvidia-dgx-gh200-first-100-terabyte-gpu-memory-system/)，2023
4. []{#ref-4}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，NVIDIA NVL72 AI Factory
5. []{#ref-5}**技术文章** Kyle Aubrey，[Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)，2026
6. []{#ref-6}**产品规格** NVIDIA，[NVIDIA Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)
7. []{#ref-7}**白皮书** NVIDIA，[NVIDIA Tesla P100: The Most Advanced Datacenter Accelerator Ever Built Featuring Pascal GP100, the World’s Fastest GPU](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper-v1.2.pdf)，WP-08019-001_v01.2，2016
8. []{#ref-8}**会议报告** Alex Ishii、Denis Foley 等，[NVSWITCH AND DGX-2: NVLINK-SWITCHING CHIP AND SCALE-UP COMPUTE SERVER](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf)，Hot Chips 30，2018
9. []{#ref-9}**白皮书** NVIDIA，[NVIDIA A100 Tensor Core GPU Architecture: UNPRECEDENTED ACCELERATION AT EVERY SCALE](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)，V1.0，2020
10. []{#ref-10}**主题演讲** NVIDIA，[NVIDIA GTC 2024 Keynote](https://s201.q4cdn.com/141608511/files/doc_events/2024/Mar/18/nvidia-gtc-2024-keynote.pdf)，2024
11. []{#ref-11}**白皮书** NVIDIA，[NVIDIA TESLA V100 GPU ARCHITECTURE: THE WORLD’S MOST ADVANCED DATA CENTER GPU](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)，WP-08608-001_v1.1，2017
12. []{#ref-12}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022
13. []{#ref-13}**技术概览** NVIDIA，[NVIDIA NVSWITCH: The World’s Highest-Bandwidth On-Node Switch](https://images.nvidia.com/content/pdf/nvswitch-technical-overview.pdf)，2018
14. []{#ref-14}**编程指南** NVIDIA，[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html)，CUDA 12.6.0
15. []{#ref-15}**接口文档** NVIDIA，[cudaPointerAttributes Struct Reference](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/structcudaPointerAttributes.html)，CUDA Runtime API 12.6.0
16. []{#ref-16}**接口文档** NVIDIA，[Device Management](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__DEVICE.html)，CUDA Runtime API 12.6.0
17. []{#ref-17}**技术文章** Cory Perry、Nikolay Sakharnykh，[Introducing Low-Level GPU Virtual Memory Management](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)，2020
18. []{#ref-18}**技术文章** Ashraf Eassa、Alex Ishii、Ryan Wells，[Upgrading Multi-GPU Interconnectivity with the Third-Generation NVIDIA NVSwitch](https://developer.nvidia.com/blog/?p=53977)，2022
19. []{#ref-19}**管理指南** NVIDIA，[Overview — NVIDIA IMEX Service for NVLink Networks](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)
20. []{#ref-20}**技术文章** Jonathon Evans 等，[NVIDIA Grace Hopper Superchip Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth/)，2022
21. []{#ref-21}**会议报告** Ronny Krashinsky、Olivier Giroux，[Inside the NVIDIA Ampere Architecture](https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf)，GTC 2020
22. []{#ref-22}**硬件指南** NVIDIA，[Hardware — NVIDIA DGX VR NVL72 User Guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)
23. []{#ref-23}**白皮书** NVIDIA，[NVIDIA DGX A100 System Architecture: The Universal System for AI Infrastructure](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/dgx-a100/dgxa100-system-architecture-white-paper.pdf)，WP-10083-001_v01，2020
24. []{#ref-24}**白皮书** NVIDIA，[NVIDIA DGX-1 System Architecture: The Fastest Platform for Deep Learning](https://images.nvidia.com/content/pdf/dgx1-system-architecture-whitepaper1.pdf)，WP-08437-001_v02
25. []{#ref-25}**管理指南** NVIDIA，[NVIDIA Fabric Manager](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)
26. []{#ref-26}**白皮书** NVIDIA，[NVIDIA DGX GH200 AI Supercomputer: AI Supercomputer for the Generative AI Era](https://www.zhaocs.info/wp-content/uploads/2024/04/dgx-gh200-whitepaper.pdf)，WP-11400-001_v01，2023
27. []{#ref-27}**编程指南** NVIDIA，[4.20. Extended GPU Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/extended-gpu-memory.html)，CUDA Programming Guide
28. []{#ref-28}**硬件指南** NVIDIA，[Hardware — NVIDIA DGX GB Rack Scale Systems User Guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)
29. []{#ref-29}**技术文章** Ivan Goldwasser 等，[NVIDIA GB200 NVL72 Delivers Trillion-Parameter LLM Training and Real-Time Inference](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/)，2024
30. []{#ref-30}**开源工具** NVIDIA，[nvbandwidth](https://github.com/NVIDIA/nvbandwidth)
31. []{#ref-31}**技术文章** Joe DeLaere，[Scaling AI Inference Performance and Flexibility with NVIDIA NVLink and NVLink Fusion](https://developer.nvidia.com/blog/scaling-ai-inference-performance-and-flexibility-with-nvidia-nvlink-and-nvlink-fusion/)，2025
32. []{#ref-32}**标准目录** UALink Consortium，[Specifications](https://ualinkconsortium.org/specification/)
33. []{#ref-33}**论文** Mohammad Shoeybi 等，[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)，arXiv:1909.08053v4，2020
34. []{#ref-34}**软件文档** NVIDIA，[core.tensor_parallel.mappings](https://docs.nvidia.com/megatron-core/developer-guide/0.20.1/apidocs/core/core.tensor_parallel.mappings.html)，Megatron Core 0.20.1
35. []{#ref-35}**软件文档** NVIDIA，[Mixture of Experts](https://docs.nvidia.com/megatron/0.21.0/moe)，Megatron Core 0.21.0
36. []{#ref-36}**技术文章** Peter Kisfaludi 等，[Scaling AI Inference Across Multiple GPUs Using NVIDIA TensorRT with Multi-Device Inference Support](https://developer.nvidia.com/blog/?p=118972)，2026
37. []{#ref-37}**论文** Sam Ade Jacobs 等，[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)，arXiv:2309.14509v2，2023
