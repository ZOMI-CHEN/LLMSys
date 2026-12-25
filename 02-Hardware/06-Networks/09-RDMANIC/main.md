<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.9 RDMA 与智能网卡架构

::: {.source-credit}
By 张万豪, 焦方正, ZOMI
:::

一台服务器有八张 GPU。做梯度归约时，八张网卡可以一起向外发数据。换成 MoE 专家派发，即使每张 GPU 发送的字节数没变，接收端也可能只剩一张网卡满载。此时，把每张发送网卡的速率翻倍，专家能提前多久开工？

## AI 节点与网卡架构

先看 NVIDIA DGX H100/H200 的真实布线。沿 @fig-rdma-dgx 中 GPU 0 的两组连线分别往下、往上走，可以找到两套交换网络。它们在 GPU 处衔接，服务于同一轮计算的不同阶段。

![DGX H100/H200 系统拓扑。橙色为计算网络模块，蓝色为另外配置的 ConnectX-7，底部青色为 NVSwitch [[1]](#ref-1)](images/nvidia-dgx.png){#fig-rdma-dgx}

### 从节点内交换到跨节点注入

往下看，八张 GPU 通过 NVLink 接入四颗 NVSwitch。张量并行组可以在这个 Scale-Up 域内交换中间结果。若路由器选中的专家在另一台服务器上，源 GPU 还要把相应 token 的激活交给跨节点的 Scale-Out 网络。沿 GPU 0 向上，紫色的 PCIe Switch 把 GPU 和对应的 ConnectX-7 网卡（NIC）接在一起。平台允许对等访问时，网卡可以经这颗交换芯片直接读显存。CPU 负责建立通信环境，载荷无须绕到 CPU 内存。

**一次派发可能先经过 NVSwitch，再经过网卡。** 假设同一节点的四张 GPU 各有一小批 token 要去同一个远端节点。它们可以分头使用就近的 NIC，也可以先在节点内归并，再由指定 GPU 打包发送。前者能并用多个网络出口，后者可以减少跨机请求次数，却多了一次节点内搬运。若远端的四个专家分布在不同 GPU 上，还要决定到达以后从哪里分发。

DGX 的两个网络模块各集成四张单口 ConnectX-7，机箱背面四个 OSFP 接口承接八路计算网络连接 [[1]](#ref-1)。以每路 400 Gb/s 计，单向合计 3.2 Tb/s，即 400 GB/s。这里的**节点注入带宽**指节点每秒能送入外部网络的数据量。要接近这个总数，八路都得有待发数据，GPU 到网卡的路径、对端接收能力和沿途链路也都得跟上。

取[章首算例](../main.md)的 64 MB 激活。忽略启动与协议开销，八个独立出口等分时，每路 8 MB，按 50 GB/s 发送只需约 168 μs。只用一个出口，同一批数据至少需要 1342 μs。即使源端用了八张卡，只要所有数据仍从对端同一个 400 Gb/s 端口进入，接收时间的下限仍是 1342 μs。全节按 1 KB = 1024 B、1 MB = 1024 KB 换算容量，带宽按 1 GB/s = $10^9$ B/s 计算。

### 计算、存储和管理各走哪条路

回看 @fig-rdma-dgx 顶部，两侧蓝色适配器与 NVMe 设备接在另外的 PCIe 分支上。把这些网口也算进梯度归约带宽，会高估训练可用的资源。计算网络在几乎同时开始的通信阶段承受突发，存储网络要持续读取样本、写入检查点。若两者共用出口，后台写盘就可能占掉下一轮归约需要的带宽。即使物理端口分开，也要查它们是否共用 PCIe 上行链路。

@fig-rdma-node 展示另一种部署。左侧四张 GPU 各有一条通往计算网络的路径。右侧的数据处理器（Data Processing Unit，DPU）通过 PCIe 接入主机，承担虚拟网络、存储和安全服务。图中省略了 CPU 到 GPU 的控制连接。这种分工可以让存储流量和专家派发使用不同的队列、处理器与物理端口。

![四 GPU 节点的一种网络分工。绿色连接节点内计算，蓝色连接跨节点计算，橙色承载基础设施服务。这里的 DPU 为可选配置](images/ai-node.png){#fig-rdma-node}

管理网络还要考虑故障时能否访问。计算网络拥塞，运维人员仍需读取遥测、登录主机。主机操作系统失去响应时，带外管理控制器（BMC）还要能独立上报硬件状态。把管理流量放到另一条逻辑队列可以减少竞争，独立管理端口和供电则能覆盖更多故障情形。DPU 可以管理网络策略，整机带外管理仍有自己的硬件路径。

### PCIe 交换功能移入网卡

在 DGX H100/H200 中，GPU 与 NIC 可以挂在同一颗外置 PCIe Switch 下。到了 @fig-rdma-cx8 的 GB300 平台，ConnectX-8 本身集成了 PCIe 交换功能。上图左半边的粉色线把 Blackwell Ultra GPU、Grace CPU 和 SSD 接到 CX8。这样，GPU 的网络流量有了直接通往网卡的路径，可以减少对 CPU 与 GPU 之间 NVLink-C2C 带宽的占用。

![上图为 NVIDIA 的 GB300 与 ConnectX-8 架构图，下图为 DirectNIC 指南中的一组设备地址。两图分别给出平台连接和系统枚举结果 [[2]](#ref-2) [[3]](#ref-3)](images/gb300-cx8.png){#fig-rdma-cx8}

下图有一个容易误判的地方。GPU 与 Data Direct Interface 位于左侧根端口下，操作系统看到的 CX8 NIC 却与 SSD 同在右侧。图中的三串地址分别标识 GPU、数据直连接口和网卡功能。只比较 GPU 与 NIC 的总线地址，会漏掉真正靠近显存的那条路径。部署时应按平台指南 [[3]](#ref-3) 核对三者的对应关系，再做并发读写测试。

内置交换机也让接口带宽的计算更容易出错。某些板卡的一组 PCIe 通道接主机，另一组接下游设备 [[4]](#ref-4)。两组 x16 分属路径的不同位置，不能相加后作为一张 GPU 的可用带宽。PCIe 事务与链路预算见[6.3](../03-PCIeCXL/section.qmd)。接下来要看的是，即使布线已经允许直连，谁能及时告诉网卡该搬哪些数据。

## GPU-NIC 数据通路演进 {#rdma-基本概述}

激活先在 GPU 上产生。网卡从哪里读取它，决定了大块数据要搬几次。谁通知网卡某一块已经就绪，决定了小块数据还要等多久。

### 从主机中转到显存直连 {#rdma-架构原理}

按 [LLMSys-500B-A40 的冻结配置](../../../model-spec.md)，隐藏维度为 6144，BF16 下一个 token 的激活向量占 $6144\times 2=12\,288$ B。路由器从 256 个路由专家中选 16 个。若每个被选专家各取一份，共享专家在本地计算，512 个 token 的逻辑派发量为

$$
\begin{aligned}
V_{\mathrm{logical}}&=512\times16\times6144\times2\ \mathrm{B}\\
&=100\,663\,296\ \mathrm{B}\\
&=96\ \mathrm{MB}.
\end{aligned}
$$

同一向量若发给远端同一节点的三个专家，可以只跨机传一份，在目的节点分发。实验固定取打包后跨节点字节流中的 64 MB，单独比较传输路径。

[]{#什么是-rdma}远程直接内存访问（Remote Direct Memory Access，RDMA）让网卡在事先授权的缓冲区之间传输数据 [[5]](#ref-5)。生产方知道远端槽位时可以直接写入，消费方知道需要的块号时也可以主动读取。若使用 Send，接收端要预先提供接收缓冲区。选哪种操作，取决于谁先知道数据就绪、谁掌握空闲槽位。

@fig-rdma-proxy 画出了 NCCL 的两种跨机传输路径。沿红线走，数据从发送 GPU 经主机内存进入网卡，到达后还要从主机内存搬回 GPU。沿绿色线走，支持 GPUDirect RDMA 的网卡可以直接读写 GPU 高带宽显存（HBM）。此时下方的 CPU 代理线程仍在安排传输。

![Hu 等分析的 NCCL 跨节点通信。红色为 Socket 中转路径，绿色为支持显存直连的 IB 路径，灰色为控制关系 [[6]](#ref-6)](images/nccl-proxy.jpg){#fig-rdma-proxy width="68%"}

对于这 64 MB 激活，两端中转各多一次 64 MB 的 GPU 与主机之间的复制。即使网络段已经使用 RDMA，只要 NIC 还在读写主机缓冲区，这两次复制就依然存在。GPUDirect RDMA 让 NIC 通过 PCIe 对等访问直接搬运显存中的载荷。应用仍要维持缓冲区映射的有效期，等网卡用完源数据再复用空间。

### GPU 如何把请求交给网卡 {#rdma-工作流程}

对照 @fig-rdma-initiator 的三行。第一行到第二行省去了主机内存中转。第二行和第三行的载荷都经过 PCIe 对等路径，差别在于 GPU 的流式多处理器（SM）能否直接提交请求。对解码时的小批量专家派发，第一块激活早已就绪，等待 CPU 代理线程发现它的时间可能比网卡读取这块数据还长。

![三种发送路径。比较前两行的载荷位置，再比较后两行的请求发起者](images/initiator.png){#fig-rdma-initiator width="89%"}

[]{#rdma-协议实现}沿 @fig-rdma-engines 的上半部看，支持 RDMA 的网卡（RNIC）从队列对（QP）的工作队列里读取工作队列项（WQE）。它描述要做的操作、数据位置和长度。提交者写好描述符后更新门铃记录（DBR），再通过门铃（Doorbell）通知网卡。右侧的直接内存访问（DMA）引擎据此读写显存。下半部负责可靠传输和发送调度，完成状态可由网卡写回完成队列（CQ）。

![沿一次 GPU 请求划分的 RNIC 功能。提交者决定何时发布请求，网卡决定何时从队列取出并发送](images/nic-datapath.png){#fig-rdma-engines width="81%"}

将这几个动作放回 NVSHMEM 的一次发送。观察 @fig-rdma-ibgda 的 A 图。GPU 用步骤 2 把意图写入主机的 Proxy Buffer，CPU 代理线程取出请求、填写工作队列和 DBR，再于步骤 6 写门铃。步骤 8 的深绿色线已经让 NIC 直接访问 GPU 数据。代理线程处理的是每次传输的控制工作。

![NVSHMEM 中的 CPU 代理与 IBGDA。A、B 分别为 Markthub 等原文图 1、图 2，保留原始步骤编号 [[7]](#ref-7)](images/ibgda.png){#fig-rdma-ibgda width="83%"}

B 图给出 NVSHMEM 的 InfiniBand GPUDirect Async（IBGDA）路径。工作队列（WQ）、DBR 和 CQ 移到 GPU 可直接访问的位置。SM 在步骤 2、3 更新描述符和门铃记录，步骤 4 通知 NIC，步骤 8 由网卡回写完成状态。初始化仍可由 CPU 负责。省下的是每次细粒度请求经过代理线程的往返。

这项变化允许通信跟着路由结果走。一个线程块完成发往 E0 的打包，就能发布相应请求，其他线程块继续准备发往 E1、E2 的激活。若每个 token 都单独提交，门铃和队列争用又会增加。可行的折中是按目的地聚合，凑满一块立即发送，派发结束时再发剩余部分。块越大，提交次数越少，最先到达的 token 等待凑批的时间也越长。

[]{#rdma-双边操作sendreceive}[]{#rdma-单边操作readwrite}接收侧还有一道边界。源端查到写请求成功完成，无法据此判断目的 GPU 的常驻内核已经读到新激活。CUDA 文档 [[8]](#ref-8) 指出，并发读取可能观察到旧值或部分更新。通信库必须保证数据写入和就绪通知的顺序，接收端再按平台约定完成可见性同步。若 E0 的输入来自四个源，还要等齐相应的四份通知，或只启动已具备全部输入的子任务。

### 并行提交的收益与代价

Markthub 等在两台 DGX A100 之间运行 shmem_put_bw，每个线程块（CTA）分配一条 QP，块内只有一个线程负责通信。原文图 3、4 [[7]](#ref-7) 中，使用 CPU 代理的 IBRC 路径用 4 个 CTA、每条消息 16 KB 即可跑满链路。继续增加 CTA 也没能让更小的消息达到峰值。换成 IBGDA，64 个 CTA 并行提交时，2 KB 的消息就能达到峰值。

并行提交要占用 GPU 线程和网卡上的连接状态。多个线程块共用一条队列时，要协调槽位分配和发布顺序。给每个线程块单独分配 QP，争用减少了，网卡要反复访问的状态却增多了。再乘上远端的专家组数量，连接工作集很容易超过片上缓存。

@fig-rdma-scaling 左图中，ConnectX-6 的活跃 QP 从 128 条增至 16,384 条时，吞吐从 97 降到 52 Gb/s。右图绿色曲线和蓝色虚线分别显示额外的 PCIe 流量和缓存未命中。这个拐点与设备及访问模式有关。

![活跃 QP 数与吞吐、额外 PCIe 带宽和缓存未命中，Wang 等图 2，论文实测 [[9]](#ref-9)](images/scaling.png){#fig-rdma-scaling width="86%"}

实测时可以先固定对端数量，增加提交线程块，再把流量分散到更多对端。若第一轮小消息吞吐上升，第二轮反而下降，就应同时检查活跃 QP、队列争用和额外的 PCIe 流量。

### 消息粒度与通信 Roofline {#rdma-优劣势}

先假设网络中间无争用，收发两端取较慢一侧。把可以分配给网络 DMA 的显存带宽、PCIe 有效带宽和 NIC 载荷带宽分别记作 $B_{\mathrm{HBM,avail}}$、$B_{\mathrm{PCIe}}$ 和 $B_{\mathrm{NIC}}$。三段可以流水工作时，直连数据通路的上限为

$$
B_0=\min(B_{\mathrm{HBM,avail}}, B_{\mathrm{PCIe}}, B_{\mathrm{NIC}}).
$$

若每秒最多提交 $R_{\mathrm{req}}$ 条请求，每条搬 $S$ 字节，提交带宽上限为 $R_{\mathrm{req}}S$。设数据通路带宽为 $B$，固定时延为 $L_0$，每条请求至少占用 $L_0+S/B$ 秒。在途窗口容纳 $D$ 条请求，因而有效带宽同时受三个上限约束。

$$
B_{\mathrm{eff}}(S)\ \leq\
\min\left(B,\ R_{\mathrm{req}}S,\ \frac{DS}{L_0+S/B}\right).
$$

直连时 $B=B_0$。若中转的两次复制与网络传输完全串行，复制带宽为 $B_c$，则 $B=(1/B_0+2/B_c)^{-1}$。双缓冲可以让不同块的复制与传输重叠，实际性能可能更高。

当 $D>1$ 时，让后两项都至少达到 $B$，解得饱和所需的最小载荷

$$
S_{\mathrm{sat}}=\max\left(\frac{B}{R_{\mathrm{req}}},\
\frac{B L_0}{D-1}\right).
$$

只留一条在途请求时，下一条必须等上一条完成，只要固定时延大于零，有限消息就无法达到这个带宽上限。

**实验一　GPU-NIC 数据通路与通信 Roofline。** 下面用三个上限的最小值作乐观估计。PCIe Gen4、Gen5、Gen6 x16 的单向基准分别取 31.5、63、120 GB/s，再乘 85% 的可用系数。端口按标称速率的 94% 计载荷，可用 HBM 默认 180 GB/s，复制带宽取 PCIe、HBM 与 42 GB/s 的最小值。三条路径的固定时延依次设为 4.05、2.75、2.00 μs，请求率依次设为每秒 600 万、1200 万、4000 万。它们都是教学参数，单请求时间线也使用这组假设。

<iframe src="labs/roof.html" title="实验一 GPU 与网卡的通信 Roofline" width="100%" height="1730" style="border:0"></iframe>

在默认的 800 Gb/s 端口和 Gen5 x16 上，端口可提供 94 GB/s，PCIe 只能提供 $63\times0.85=53.55$ GB/s。把两种直连路径都调到 64 KB，带宽曲线会重合。换成 Gen6 x16 后，PCIe 预算升到 102 GB/s，这时才轮到 94 GB/s 的网络端口限制大消息。若四张 GPU 均分一张网卡的带宽，Gen5 下每张 GPU 发送 64 KB 消息时只能分到约 13.39 GB/s。

保持默认的 32 条在途请求，把消息缩到 4 KB。CPU 提交的直连路径有 $12\times10^6\times4096=49.152$ GB/s 的请求率上限，窗口却只能支撑 46.37 GB/s。按整字节向上取整，GPU 发起路径把饱和点从 4751 B 移到 3455 B，此时已经达到 53.55 GB/s。再把窗口加深到 64，CPU 提交路径会先碰到 49.152 GB/s 的上限。**缩短等待、提高请求率和升级 PCIe 分别改变了曲线的不同部分。**

在实机上用 perftest [[10]](#ref-10) 对比主机缓冲区与显存时，前者不含两次 GPU 复制。要单独验证 GPU 发起的收益，应保持显存位置不变，切换提交路径，并记录代理开销与专家计算时间。

## AI 网络传输与拥塞控制 {#rdma-congestion}

许多在线服务可以先处理已经到达的独立请求。同步训练的一次集合通信却把多台机器的进度绑在一起。梯度桶在相近的时刻就绪，多个发送端随即开始归约。MoE 的 All-to-All 还叠加了一层不确定性，每轮 token 选中哪些专家，决定了哪张网卡会在这一轮收到最多数据。

### 同步突发和专家热点 {#无损网络的必要性}

@fig-rdma-traffic 左图中，三股数据分到三个出口。中图多源同时发往一个出口，形成汇聚（Incast）。右图强调另一个时间尺度。如果连续多轮都偏向同一组专家，那个出口就会成为持续热点（Hotspot）。即使整轮流量均衡，GPU 在同一计算阶段结束时一起提交请求，也可能产生持续数微秒的微突发（Microburst）。

![均衡、同步汇聚与持续热点。每条上行省略源 RNIC，红线标出多路流量共用的目的出口](images/traffic.png){#fig-rdma-traffic}

四个 400 Gb/s 源同时灌入一个等速出口，忽略协议开销，净增长率为 $3\times 50=150$ GB/s。若持续 8 μs，队列就会增加 1,200,000 B，约 1172 KB。此后即使所有源立即停发，出口也需要 24 μs 才能排空。这段等待会落到突发末尾的报文上，端口的平均利用率未必能反映出来。

用 $V_{ij}$ 表示源 $i$ 发往目的 $j$ 的字节数，$B_i$、$C_j$ 分别为源和目的的可用带宽。即便交换网络内部完全无阻塞，整轮派发时间 $T_{\rm d}$ 也受最忙的发送端和接收端约束

$$
T_{\rm d}\geq\max\left(
\max_i\frac{\sum_j V_{ij}}{B_i},
\max_j\frac{\sum_i V_{ij}}{C_j}
\right).
$$

看发送端时按行求和，看接收端时按列求和。若每行一样大，某列却特别重，给源节点增配网卡只能降低第一项。此时把热门专家复制到其他节点、重新分配 token，或让同一向量在目标节点内复用，才可能降低第二项。

### 逐包多路径与乱序放置

如果各列总量相近，交换网络内部却有一条链路排长队，问题就变了。[6.8](../08-IBEthernet/section.qmd) 介绍了等价多路径选路。按流哈希能让一条流沿同一路径前进，但几个同步的大流一旦碰到同一条上行链路，旁边的空闲带宽就用不上。逐包分散（Packet Spraying）让同一条流的不同包有机会走不同路径，尤其适合流数少、单流很大的通信阶段。

代价是接收网卡要能处理乱序。把 64 KB 激活块分成 16 个 4 KB 包，编号从 0 到 15。若第 5 包走了慢路径，6 到 15 已经到达，知道目标基址与包偏移的网卡可以先把这十个包直接写到对应的显存位置，记下还缺第 5 包。**放置可以乱序，整个块的就绪通知仍要等缺口补齐。** 若寻址信息尚未到达，接收端还需要暂存数据或按协议恢复。

Ultra Ethernet 传输协议（UET）把这个分工放在端点。规范中的可靠无序交付（RUD）允许包交付子层（PDS）向语义子层（SES）可靠地交付乱序请求包并去重。SES 根据操作和消息边界处理数据放置与完成。规范第 3.5.11.14 节 [[11]](#ref-11) 定义的 64 位选择确认位图可以报告缺口之后已收到哪些包。后续位图中的零不能撤销先前的确认。

发送端还要区分迟到和丢失。若第 5 包随后到达，空洞自然消失。若判定它确实丢失，保留了其余包的接收端只需要源端补发 4 KB。采用 Go-Back-N 且丢弃越过缺口报文的实现可能从第 5 包重发到第 15 包，一次补发 44 KB。多路径把原来由网络路径维持的顺序，换成了网卡上的接收记录、去重和重传状态 [[9]](#ref-9)。

### 反馈到达时，队列已经多长 {#pfc-协议原理和特点}

@fig-rdma-feedback 中蓝线是数据，三种反向信号各有用途。橙色箭头每次只跨一跳。InfiniBand 用信用额度限制相邻端口的发送 [[12]](#ref-12)。以太网的优先级流控（PFC）在入口缓冲达到阈值后暂停上游对应优先级 [[13]](#ref-13)。若去往 E0 和 E1 的流共用这一优先级，即使 E1 空闲，发往 E1 的数据也可能一起被挡住。

![逐跳流控、端到端拥塞反馈和可靠传输确认。箭头表示信号的作用范围，各种网络采用的信号组合不同](images/fabric-feedback.png){#fig-rdma-feedback width="89%"}

[]{#pfc-协议存在的问题}红线以 RoCEv2 的 DCQCN [[14]](#ref-14) 为例。交换机给支持显式拥塞通知（ECN）的报文打上 CE 标记，目的网卡看到标记后回送拥塞通知包（CNP），源网卡再降低相关流的速率。绿色的 ACK 或 NAK 则用于报告传输进展或异常。CNP 无法告诉发送者第 5 包是否需要补发。

若从标记到降速经过 $T_f$，这段时间的总输入速率 $R$ 高于出口速率 $C$，队列还会增加约 $(R-C)T_f$。减速过晚会耗尽缓冲，多个源同步减速又可能让出口无包可发。@fig-rdma-convergence 中两条流共用 40 Gb/s 链路。图（c）里两条流的平均份额接近，速率仍剧烈波动。图（d）同时调整标记和恢复参数后，曲线才平稳下来。

![两流竞争下标记和速率恢复参数的影响，Zhu 等图 13，论文实测 [[14]](#ref-14)](images/convergence.png){#fig-rdma-convergence width="88%"}

### 专家派发的尾延迟与计算依赖

**实验二　MoE 专家派发与网络拥塞控制。** 固定 64 MB 跨节点载荷，四个目的网卡各服务一组专家。@fig-rdma-experts 左图把载荷平均分成四份，右图把全部流量引向 E0。每个出口按 400 Gb/s 纯载荷速率计算，先忽略帧头与链路间隙。最忙出口的串行化时间从 $16\times2^{20}/(50\times10^9)=335.54$ μs 增到 1342.18 μs。这个实验单独观察网络竞争，未沿用实验一的 94% 效率折扣。

![四个源到四个专家组的两种极端路由。浅灰虚线代表本轮没有分到激活的出口](images/experts.png){#fig-rdma-experts}

每个源发出等量数据，发往 E0 的比例为 $p$，其余三个出口各取 $(1-p)/3$。源端轮转发送，较轻的队列先发完，后半程就可能只剩 E0。把路由份额调到 62.5%，此时 E0 要接收 40 MB。即使其余三个出口都有余量，这轮派发也至少需要 838.86 μs。

仿真把 64 MB 分成 1024 块，每块含 16 个 4 KB 包。每拍 81.92 ns，每个源最多发一包，各出口分别按先入先出服务一包。出口容量默认 4096 KB，满时丢弃新包，40 μs 后允许选择性补发。无控制基线也执行补发。模型只有一跳，不模拟逐包多路径或完整协议栈。

PFC 按入口同优先级的积压计数，暂停和恢复阈值为 384 KB 和 192 KB，均延迟 2 μs 生效。ECN 在出口达到 128 KB 时标记，出队后默认再过 8 μs 反馈到源端。每流通知至少间隔 8 μs。这里使用简化的降速与恢复模型，参数独立于上面的论文实测。

**统计口径。** 从本轮统一起点算起，记录每个 64 KB 块最后一包到达的时刻，包括源端错峰、等待和补发。将 1024 个时刻升序排列，块完成时间 P99 取第 $\lceil0.99\times1024\rceil=1014$ 个。整轮派发看第 1024 个。这里的 P99 描述一轮内各块的差异，不代表重复运行多轮得到的作业 P99。

<iframe src="labs/dispatch.html" title="实验二 MoE 专家派发、队列水位、反馈速率与尾延迟" width="100%" height="2260" style="border:0"></iframe>

**先看队列，再看吞吐。** 默认四源全部发向 E0 时，无控制基线把队列填到 4096 KB，重复补发累计 42,126 包。仅用 PFC，峰值降至 1836 KB，补发为零。两种方案都在 1342.18 μs 交付最后一包，因为出口一直有有效数据可发。前者在源侧和上行链路上浪费了大量带宽，后者让源端经历 136 次暂停触发。只按有效交付量除以整轮时间，两者都是 50 GB/s。

**再沿反馈路径读时间。** 在队列曲线上方切换到前 64 μs。默认同时开启 PFC 和 ECN，首次 CE 标记出现在 0.82 μs，入口在 10.40 μs 触发暂停，第一条 CNP 到 11.47 μs 才让源端调速。相同速率的多个源接连降速，随后输入总量一度低于出口能力。峰值只有 1756 KB，块 P99 却达到 2058.81 μs，整轮用时 2069.46 μs。把出队后的反馈延迟缩到 1 μs，峰值进一步降至 1096 KB，整轮缩到 1908.74 μs。这组参数下，过度降速和恢复等待抵消了部分缓冲收益。

**最后回到专家计算。** 若层内必须收齐所有块，再同步、计算并返回结果，设准备、可见性同步、专家计算与 Combine 分别用 20、4、180、90 μs。时间线上各段串行，默认组合策略的层耗时为 $20+2069.46+4+180+90=2363.46$ μs。计算时间固定是为了隔离网络因素，真实的路由偏斜还会改变各专家的工作量。

若各专家组可以独立开工，设第 $j$ 组收齐输入的时刻为 $t_j$，可见性同步耗时为 $v_j$，计算资源最早空闲时刻为 $a_j$。从同一派发起点计时，它最早能在 $\max(t_j+v_j,a_j)$ 开工。只有落在最长依赖路径上的等待，才会把整层结束时刻向后推。具体的分块与重叠策略见[第 10 章](../../../03-Software/10-Collectives/07-ComputeOverlap/section.qmd)。

## AI NIC 与 DPU 架构 {#rdma-硬件厂商}

为上面的 MoE 作业配置网络，先找出等待发生的位置。数据已在 HBM 中排好，网卡取数跟不上时，要检查接入带宽。交换网络有空闲路径，几个大流却挤在同一条链路上，需要端点更灵活地选路。若派发只在其他租户写检查点时变慢，还得检查资源隔离和存储流量。

@fig-rdma-cards 从左到右给出三个观察角度。ConnectX 系列可以用来考察 GPU 如何接入高速计算网络，Pollara 400 适合讨论可编程传输，BlueField 则能说明哪些服务可以从主机迁到网卡侧。三类产品都有硬件传输能力，实际机型的功能有所交叠。

![NVIDIA ConnectX、AMD Pensando Pollara 400 与 NVIDIA BlueField 板卡。照片分别来自 NVIDIA、Fusion Worldwide 和 NVIDIA，未按实物比例排列 [[15]](#ref-15) [[16]](#ref-16) [[17]](#ref-17)](images/ai-cards.png){#fig-rdma-cards}

### ConnectX 与多 GPU 网络注入

对大块梯度归约，先把网口线速换成 GPU 需要供给的字节数。@fig-rdma-dgx 所用的 ConnectX-7 有单口 400 Gb/s 配置 [[18]](#ref-18)。按实验一的有效载荷比例，一路需要 47 GB/s，PCIe Gen5 x16 的 53.55 GB/s 预算还有余量。换成最高 800 Gb/s 的 ConnectX-8 SuperNIC [[19]](#ref-19)，需求增加到 94 GB/s。同样的主机接口只能满足约 57%。

再看 @fig-rdma-cx8 上图右侧。PCIe Switch 把 GPU 接到网卡，RDMA 引擎负责数据搬运，报文处理器执行网络侧的处理，DPA 可以响应传输事件。CPU、GPU 与网卡上的执行单元各自处理不同频率的工作。大块消息要让供数和发送并行起来，小块消息还要让队列持续有可用请求。这也是为什么给计算网络选 SuperNIC 时，要把 GPU 局部连接、每张 GPU 可用的端口带宽和设备端提交能力放在一起看。

实机上先固定消息大小，用同一张 GPU 分别访问本地和跨分支网卡，再让所有 GPU 同时发送。若单对读写达标，整机总吞吐却停在两三路的水平，就沿共享的 PCIe 分支和外部上行查找瓶颈。反过来，只有小块派发偏慢时，应先像实验一那样改变提交路径和队列深度，再决定是否需要升级端口。

### Pollara 与可编程传输

AMD Pensando Pollara 400 AI NIC [[20]](#ref-20) 将 PCIe Gen5 x16、最高 400 Gb/s 的以太网接口、第三代 P4 可编程引擎与硬件加速单元集成在一张卡上。它的产品简报同时列出逐包分散、面向 GPU 的有序交付、选择性重传与路径感知拥塞规避。把四项能力连起来，才能解释一条流如何使用多条路径。

回到第 5 包迟到的例子。发送端依据路径状态选择下一包的去向，接收端记录已经到达的范围，恢复逻辑只补确实丢失的数据。网卡可以在网络侧利用乱序，又按约定的顺序向 GPU 交付。若接收端每遇到空洞都退回整段重发，发送端争取来的多路径带宽就会被重复传输消耗掉。

P4 可以表达报文解析、查表与动作，传输状态保存在何处、调度器何时采纳更新则取决于硬件实现。评估可编程网卡时，可以先问，**某条路径拥塞后，设备能否在下一批激活发出前改变路径或发送速率？** 产品支持一组传输功能，不能据此认定用户可以改写全部状态机。

固定派发总量做两次测试就能分辨收益。第一次保持各目的端总量均衡，只让网络内部发生路径碰撞。第二次把流量集中到 E0。比较最忙上行的利用率、乱序深度、补发字节与整轮完成时间。第一种情况有机会用到空闲上行，第二种情况仍受 E0 的接收带宽约束。

### BlueField 与基础设施卸载

在多租户系统中，运营方还需要隔离不同主机、维护虚拟交换规则、执行存储与安全服务。@fig-rdma-bluefield 左侧的 ConnectX 子系统连接网络端口，eSwitch 中的流表决定哪些报文走硬件转发路径。右侧 Arm 子系统 [[21]](#ref-21) 可以运行驱动、协议和虚拟交换软件，通过控制接口维护规则。主机通过 PCIe 接入，常用流量可以直接命中已经安装的硬件规则。

![BlueField 功能分区，NVIDIA DOCA 2.5.4 原图。右侧内存标注属于该通用示意，具体代际以板卡手册为准 [[21]](#ref-21)](images/nvidia-dpu.png){#fig-rdma-bluefield width="88%"}

以 BlueField-3 DPU Controller 的文档配置 [[22]](#ref-22) 为例，芯片集成 16 个 Arm 核、最高 400 Gb/s 的 RDMA 网络适配器和 PCIe 交换功能，板上使用 DDR5。Arm 核运行管理与控制软件，适合维护连接、规则和策略。若每次小包到达都要跨越通用处理器的软件栈，事件处理本身又会变成瓶颈。

哪些处理必须更靠近报文？@fig-rdma-dpa 左图把主机 CPU、DPU 上的 Arm 核和 NIC 子系统里的数据通路加速器（DPA）分开，右图放大了 DPA 核、缓存及收发接口。Arm 核适合运行控制软件。要求及时响应的传输事件可以交给更靠近队列的 DPA，常规载荷仍由专用引擎搬运。

![BlueField-3 上的系统模型与 DPA 架构，Zhao 等依据厂商公开资料绘制的图 1 [[23]](#ref-23)](images/dpa.png){#fig-rdma-dpa width="86%"}

Zhao 等在 BlueField-3 上实现的 SCR 原型 [[23]](#ref-23) 给出了一个具体例子。沿 @fig-rdma-qp 的红线读，可编程处理器消费事件、计算允许的发送速率，再影响 QP 调度器何时放行下一条请求。两个租户可以各有队列和速率状态，避免所有策略都由主机线程逐条执行。

![RNIC 的 QP 调度模型，Zhao 等图 3。红线标出论文提出的出队控制 [[23]](#ref-23)](images/qp.png){#fig-rdma-qp width="80%"}

事件也要占用算力。以 400 Gb/s 的纯载荷预算计算，若每包 4096 B，满速时每秒约有 1221 万包。若每包只有 256 B，这个数字升到约 1.95 亿。实际还要扣除线上开销。合并相邻事件能缓解处理压力，却会推迟下一次控制更新。对照实验二，反馈多等几微秒，就足以改变 PFC 是否触发。这也是评估可编程卸载时必须同时测量事件处理率和反馈时延的原因。

### 按模型的等待位置选硬件

@fig-rdma-evolution 上面两行可以逐项验证。固定显存位置，换掉 CPU 代理，观察小块就绪到网卡开始发送的时间。固定请求发起者，换掉主机中转，观察大块传输的有效带宽。下三行则必须在多 GPU 同时工作时检查，尤其要保留真实的专家路由和各个源的启动时差。

![大模型通信中的五项架构变化。每行下方的问题可以用来选择相应的测量点](images/ai-evolution.png){#fig-rdma-evolution width="89%"}

回到开篇，若 64 MB 激活全部送往同一个 400 Gb/s 端口，单是接收就至少要 1342 μs。只要这个端口一直在接收有效载荷，给八个发送端提速也无法让最后一块提前到达。把专家分散到不同端口以后，才有机会用足多网卡带宽。若数据已经到齐，专家仍未开工，下一步应把接收通知、显存可见时刻和 GPU 计算时间线对齐，找出真正阻塞这一层的依赖。

## 参考与引用

1. []{#ref-1}**系统手册** NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，NVIDIA DGX H100/H200 User Guide
2. []{#ref-2}**技术报道** Hassan Mujtaba，[NVIDIA's ConnectX-8 Is A SuperNIC Designed For Blackwell Systems With PCIe G6 & 800GbE Speed](https://wccftech.com/nvidia-connectx-8-supernic-designed-for-blackwell-systems-pcie-g6-800gbe-speed/)，Wccftech，2025
3. []{#ref-3}**平台指南** NVIDIA，[GPUDirect RDMA Testing](https://docs.nvidia.com/multi-node-nvlink-systems/grace-blackwell-cx8-gpudirect-rdma-guide/gpudirect_rdma_testing.html)，DirectNIC
4. []{#ref-4}**硬件手册** NVIDIA，[PCIe Bifurcation Configuration Options](https://networking-docs.nvidia.com/connectx8hw/pcie-bifurcation-configuration-options)，NVIDIA ConnectX-8 SuperNIC User Manual
5. []{#ref-5}**开发手册** NVIDIA，[RDMA Aware Networks Programming User Manual](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf)，v1.7
6. []{#ref-6}**论文** Zhiyi Hu 等，[Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms](https://arxiv.org/abs/2507.04786)，arXiv:2507.04786，2025
7. []{#ref-7}**技术文章** Pak Markthub、Jim Dinan、Sreeram Potluri、Seth Howell，[Improving Network Performance of HPC Systems Using NVIDIA Magnum IO NVSHMEM and GPUDirect Async](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/)，NVIDIA Technical Blog，2022
8. []{#ref-8}**开发文档** NVIDIA，[GPUDirect RDMA](https://docs.nvidia.com/cuda/archive/12.6.3/gpudirect-rdma/index.html)，CUDA Toolkit 12.6.3
9. []{#ref-9}**论文** Zilong Wang 等，[SRNIC: A Scalable Architecture for RDMA NICs](https://www.usenix.org/system/files/nsdi23-wang-zilong.pdf)，USENIX NSDI，2023
10. []{#ref-10}**测试工具** linux-rdma，[perftest](https://github.com/linux-rdma/perftest)
11. []{#ref-11}**规范** Ultra Ethernet Consortium，[Ultra Ethernet™ Specification v1.0.2](https://ultraethernet.org/wp-content/uploads/sites/20/2026/01/UE-Specification-1.0.2-1.pdf)，2026
12. []{#ref-12}**白皮书** Crupnicoff、Das、Zahavi，[Deploying Quality of Service and Congestion Control in InfiniBand-based Data Center Networks](https://network.nvidia.com/files/related-docs/whitepapers/deploying_qos_wp_10_19_2005.pdf)，Mellanox，Rev 1.0，2005
13. []{#协议-标准}[]{#ref-pfc}[]{#ref-13}**技术文档** NVIDIA，[Buffer and Queue Management](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-43/Layer-1-and-Switch-Ports/Buffer-and-Queue-Management/)，Cumulus Linux 4.3
14. []{#ref-dcqcn}[]{#ref-14}**论文** Yibo Zhu 等，[Congestion Control for Large-Scale RDMA Deployments](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/lossless.pdf)，ACM SIGCOMM，2015
15. []{#ref-15}**产品资料** NVIDIA，[High-Performance AI Networking | NVIDIA Ethernet SuperNICs](https://www.nvidia.com/en-us/networking/products/ethernet/supernic/)
16. []{#ref-16}**产品目录** Fusion Worldwide，[Shop AMD Pollara-400-1Q400P Network Interface Cards](https://www.fusionww.com/shop/product/4269629/Pollara-400-1Q400P)
17. []{#ref-17}**产品资料** NVIDIA，[BlueField Networking Platform | NVIDIA](https://www.nvidia.com/en-us/networking/products/data-processing-unit/)
18. []{#ref-18}**硬件手册** NVIDIA，[Introduction](https://networking-docs.nvidia.com/connectx7hw/introduction)，NVIDIA ConnectX-7 Adapter Cards User Manual
19. []{#ref-19}**硬件手册** NVIDIA，[Introduction](https://networking-docs.nvidia.com/connectx8hw/introduction)，NVIDIA ConnectX-8 SuperNIC User Manual
20. []{#ref-20}**产品简报** AMD，[AMD Pensando™ Pollara 400 AI NIC](https://www.amd.com/content/dam/amd/en/documents/pensando-technical-docs/product-briefs/pollara-product-brief.pdf)
21. []{#ref-21}**开发文档** NVIDIA，[DPU Functional Diagram](https://networking-docs.nvidia.com/doca/archive/2-5-4/dpu-functional-diagram)，DOCA SDK 2.5.4
22. []{#ref-22}**硬件手册** NVIDIA，[NVIDIA BlueField-3 DPU Controller User Manual](https://docs.nvidia.com/networking/display/nvidia-bluefield-3-dpu-controller-user-manual.pdf)
23. []{#ref-23}**论文** Chenxingyu Zhao、Jaehong Min、Ming Liu、Arvind Krishnamurthy，[White-Boxing RDMA with Packet-Granular Software Control](https://www.usenix.org/system/files/nsdi25-zhao-chenxingyu.pdf)，USENIX NSDI，2025
