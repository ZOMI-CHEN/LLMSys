<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.9 RDMA 与智能网卡架构 (DONE)

::: {.source-credit}
By 张万豪, 焦方正, ZOMI
:::

一台服务器有八张 GPU。做梯度归约时，八张网卡可以一起向外发数据。换成 MoE 专家派发，即使每张 GPU 发送的字节数没变，接收端也可能只剩一张网卡满载。此时，把每张发送网卡的速率翻倍，专家能提前多久开工？

## AI 节点与网卡架构

专家和输入在同一台服务器上时，激活可以沿 GPU 之间的高速互联送达。专家在另一台服务器上时，数据还得从显存送到网卡。即使两次派发的字节数相同，能用上的链路也不同。NVIDIA DGX H100/H200 的布线恰好能说明这个区别。@fig-rdma-dgx 中，GPU 0 向下连接节点内的交换网络，向上则通往跨节点的网络接口。

![DGX H100/H200 的计算网络与存储网络-NVIDIA [[1]](#ref-1)](images/nvidia-dgx.png){#fig-rdma-dgx}

### 从节点内交换到跨节点注入

节点内，八张 GPU 通过 NVLink 接入四颗 NVSwitch，张量并行组可以直接交换中间结果。跨节点派发时，GPU 0 和对应的 ConnectX-7 网卡（NIC）接在同一颗 PCIe Switch 上，图中用紫色标出。平台允许对等访问时，CPU 建立通信环境后，网卡就能经这颗交换芯片直接读取显存，省去在 host 内存中暂存激活的步骤。

**一次派发可能先经过 NVSwitch，再经过网卡。** 假设同一节点的四张 GPU 各有一小批 token 要去同一个远端节点。它们可以分头使用就近的 NIC，也可以先在节点内归并，再由指定 GPU 打包发送。前者能并用多个网络出口，后者可以减少跨机请求次数，却多了一次节点内搬运。若远端的四个专家分布在不同 GPU 上，还要决定到达以后从哪里分发。

DGX 手册 [[1]](#ref-1) 列出的两个网络模块各集成四张单口 ConnectX-7，机箱背面四个 OSFP 接口承接八路计算网络连接。以每路 400 Gb/s 计，单向合计 3.2 Tb/s，即 400 GB/s。这里的**节点注入带宽**指节点每秒能送入外部网络的数据量。要接近这个总数，八路都得有待发数据，GPU 到网卡的路径、对端接收能力和沿途链路也都得跟上。

取[章首算例](../main.md)的 64 MB 激活（1 KB = 1024 B，1 MB = 1024 KB，1 GB/s = $10^9$ B/s）。忽略启动与协议开销，八个独立出口等分时，每路 8 MB，按 50 GB/s 发送只需约 168 μs。只用一个出口，同一批数据至少需要 1342 μs。即使源端用了八张卡，只要所有数据仍从对端同一个 400 Gb/s 端口进入，接收时间的下限仍是 1342 μs。

### 计算、存储和管理各走哪条路

存储系统在写检查点时也会向外发数据。若它和梯度归约争用同一个出口，写盘就可能拖慢下一轮计算。即使两个网口彼此独立，它们仍可能在 PCIe 上行链路上相遇。@fig-rdma-dgx 顶部两侧的蓝色适配器与 NVMe 设备接在另外的 PCIe 分支上，这些网口的速率不能算进梯度归约带宽。

要进一步减少干扰，可以把虚拟网络、存储和安全服务交给独立的数据处理器（Data Processing Unit，DPU）。在 @fig-rdma-node 中，左侧四张 GPU 各有通往计算网络的路径，右侧的 DPU 通过 PCIe 接入 host。这样，存储流量和专家派发可以使用不同的队列、处理器与物理端口。图中省略了 CPU 到 GPU 的控制连接。

![四卡节点的网络分工](images/ai-node.png){#fig-rdma-node}

管理网络还要考虑故障时能否访问。计算网络拥塞，运维人员仍需读取遥测、登录主机。host 操作系统失去响应时，基板管理控制器（BMC）还要能独立上报硬件状态。把管理流量放到另一条逻辑队列可以减少竞争，独立管理端口和供电则能覆盖更多故障情形。DPU 可以管理网络策略，整机带外管理仍有自己的硬件路径。

### GPU-NIC 直连架构演进

网卡读显存时，如果数据绕经 CPU 一侧，就会和 CPU 访问显存争用带宽。DGX H100/H200 用外置 PCIe Switch 在 GPU 和网卡之间提供直达路径。GB300 则把交换功能集成进 ConnectX-8（CX8）。@fig-rdma-cx8 (a) 中的粉色连线表示 Blackwell Ultra GPU 与 CX8 之间的 PCIe Gen6 x16 连接，网络载荷可以沿此路径进出显存，减少对 Grace CPU 与 GPU 之间 NVLink-C2C 带宽的占用。

![GB300 的网卡接入，(a) ConnectX-8 的功能分区; (b) DirectNIC 的 GPU、数据接口与网卡拓扑 [[2]](#ref-2) [[3]](#ref-3)](images/gb300-cx8.png){#fig-rdma-cx8}

分图 (b) 把同一张 CX8 的两项职责分开了。右侧的 CX8 NIC 提供网络收发功能，左侧的 **Data Direct Interface** 与 GPU 位于同一 PCIe 分支。NVIDIA 的平台指南 [[4]](#ref-4) 说明，在 Grace 平台上，CX8 通过这个独立的 DMA 接口读写 GPU 显存。它为载荷提供就近的访问路径，不会增加一个网络出口。

[6.3 的 GPU-NIC 接入路径](../03-PCIeCXL/section.qmd#gpu-nic-与-scale-out-通信) 讨论了 PCIe 的带宽预算。网卡有了直访显存的路径，GPU 刚算完一块激活时，又由谁通知网卡？

## GPU-NIC 数据通路演进 {#rdma-基本概述}

激活先在 GPU 上产生。网卡从哪里读取它，决定了大块数据要搬几次。谁通知网卡某一块已经就绪，决定了小块数据还要等多久。

### 从 host 中转到显存直连 {#rdma-架构原理}

按 [LLMSys-500B-A40 的冻结配置](../../../model-spec.md)，隐藏维度为 6144，BF16 下一个 token 的激活向量占 $6144\times 2=12\,288$ B。路由器从 256 个路由专家中选 16 个。若每个被选专家各取一份，共享专家在本地计算，512 个 token 的逻辑派发量为

$$
\begin{aligned}
V_{\mathrm{logical}}&=512\times16\times6144\times2\ \mathrm{B}\\
&=100\,663\,296\ \mathrm{B}\\
&=96\ \mathrm{MB}.
\end{aligned}
$$

同一向量若发给远端同一节点的三个专家，可以只跨机传一份，在目的节点分发。实验固定取打包后跨节点字节流中的 64 MB，单独比较传输路径。

[]{#什么是-rdma}远程直接内存访问（Remote Direct Memory Access，RDMA）[[5]](#ref-5) 让网卡在事先授权的缓冲区之间传输数据。生产方知道远端槽位时可以直接写入，消费方知道需要的块号时也可以主动读取。若使用 Send，接收端要预先提供接收缓冲区。选哪种操作，取决于谁先知道数据就绪、谁掌握空闲槽位。

省去一次中转，改变的是载荷走过的路径。以 NCCL 为例，@fig-rdma-proxy 中的红线经过两端的 host 内存，发送前和接收后各要搬一次数据。绿色路径上，支持 GPUDirect RDMA 的网卡可以直接读写 GPU 高带宽显存（HBM）。但图中下方的 CPU 代理线程仍在安排传输。**数据可以绕过 CPU，请求却仍可能在等 CPU。**

![NCCL 跨节点通信的 host 中转与显存直连-Hu 等 [[6]](#ref-6)](images/nccl-proxy.jpg){#fig-rdma-proxy width="68%"}

对于这 64 MB 激活，两端中转各多一次 64 MB 的 GPU 与 host 之间的复制。即使网络段已经使用 RDMA，只要 NIC 还在读写 host 缓冲区，这两次复制就依然存在。GPUDirect RDMA 让 NIC 通过 PCIe 对等访问直接搬运显存中的载荷。应用仍要维持缓冲区映射的有效期，等网卡用完源数据再复用空间。

### GPU 如何把请求交给网卡 {#rdma-工作流程}

解码时，一小批激活从显存读出的时间可能很短。若 GPU 算完后还要等 CPU 代理线程发现数据已就绪，等待提交就可能比搬运本身更慢。让 GPU 的流式多处理器（SM）直接提交请求，可以缩短这段等待。对照 @fig-rdma-initiator，第一行到第二行省去了 host 内存中转，第二行到第三行保留了同一条 PCIe 对等路径，改变的是谁发起请求。

![载荷搬运与请求提交，(a) host 暂存; (b) 网卡直接读写显存; (c) GPU 直接提交请求](images/initiator.png){#fig-rdma-initiator width="89%"}

[]{#rdma-协议实现}沿 @fig-rdma-engines 的上半部看，支持 RDMA 的网卡（RNIC）从队列对（QP）的工作队列里读取工作队列项（WQE）。它描述要做的操作、数据位置和长度。提交者写好描述符后更新门铃记录（DBR），再通过门铃（Doorbell）通知网卡。右侧的直接内存访问（DMA）引擎据此读写显存。下半部负责可靠传输和发送调度，完成状态可由网卡写回完成队列（CQ）。

![RNIC 处理 GPU 通信请求的数据通路](images/nic-datapath.png){#fig-rdma-engines width="81%"}

门铃由谁来写，决定了 GPU 是否需要等待 CPU 代理。在 @fig-rdma-ibgda (a) 的步骤 2，GPU 把请求写入 host 的 Proxy Buffer，CPU 代理线程取出请求、填写工作队列和 DBR，再于步骤 6 写门铃。深绿色的步骤 8 显示 NIC 已能直读显存，控制路径仍经过 CPU。

![NVSHMEM 的请求发起方式，(a) CPU 代理提交; (b) GPU 通过 IBGDA 提交-Markthub 等 [[7]](#ref-7)](images/ibgda.png){#fig-rdma-ibgda width="83%"}

分图 (b) 中，GPUDirect Async 让 GPU 可以直接通知网卡。NVSHMEM 的 InfiniBand GPUDirect Async（IBGDA）把工作队列（WQ）、DBR 和 CQ 放在 GPU 可直接访问的位置。SM 在步骤 2、3 更新描述符和门铃记录，步骤 4 通知 NIC，步骤 8 由网卡回写完成状态。初始化仍可由 CPU 负责。省下的是每次细粒度请求经过代理线程的往返。

这项变化允许通信跟着路由结果走。一个线程块完成发往 E0 的打包，就能发布相应请求，其他线程块继续准备发往 E1、E2 的激活。若每个 token 都单独提交，门铃和队列争用又会增加。可行的折中是按目的地聚合，凑满一块立即发送，派发结束时再发剩余部分。块越大，提交次数越少，最先到达的 token 等待凑批的时间也越长。

[]{#rdma-双边操作sendreceive}[]{#rdma-单边操作readwrite}接收侧还有一道边界。源端查到写请求成功完成，无法据此判断目的 GPU 的常驻内核已经读到新激活。CUDA 文档 [[8]](#ref-8) 指出，并发读取可能观察到旧值或部分更新。通信库必须保证数据写入和就绪通知的顺序，接收端再按平台约定完成可见性同步。若 E0 的输入来自四个源，还要等齐相应的四份通知，或只启动已具备全部输入的子任务。

### 并行提交的收益与代价

Markthub 等在两台 DGX A100 之间运行 shmem_put_bw，每个线程块（CTA）分配一条 QP，块内只有一个线程负责通信。原文图 3、4 [[7]](#ref-7) 中，使用 CPU 代理的 IBRC 路径用 4 个 CTA、每条消息 16 KB 即可跑满链路。继续增加 CTA 也没能让更小的消息达到峰值。换成 IBGDA，64 个 CTA 并行提交时，2 KB 的消息就能达到峰值。

并行提交要占用 GPU 线程和网卡上的连接状态。多个线程块共用一条队列时，要协调槽位分配和发布顺序。给每个线程块单独分配 QP，争用减少了，网卡要反复访问的状态却增多了。再乘上远端的专家组数量，连接工作集很容易超过片上缓存。

@fig-rdma-scaling (a) 中，ConnectX-6 的活跃 QP 从 128 条增至 16,384 条时，吞吐从 97 降到 52 Gb/s。分图 (b) 的绿色曲线和蓝色虚线分别显示额外的 PCIe 流量和缓存未命中。这个拐点与设备及访问模式有关。

![活跃队列对数量的影响，(a) 持续吞吐; (b) 缓存未命中与额外 PCIe 流量-Wang 等 [[9]](#ref-9)](images/scaling.png){#fig-rdma-scaling width="86%"}

可先固定对端数量，增加提交线程块，再把流量分散到更多对端，比较这两轮的吞吐和 PCIe 流量。

### 消息粒度与通信 Roofline {#rdma-优劣势}

同一张网卡，传梯度时能跑满，传解码阶段的专家输入时却可能空闲。@fig-rdma-workloads 把四类负载放在一起。训练时，梯度可以攒成大桶再归约。小批量 MoE Decode 每步都要派发和收回数据，消息短，下一步生成又得等最慢的一组专家。

![四类大模型负载的网卡需求](images/workload-demands.png){#fig-rdma-workloads}

Prefill 与 Decode 分离时，长上下文的 KV Cache 交接需要高有效带宽。若接收端能按层消费，先传下一步计算需要的 KV 块，可以让后续搬运与计算重叠。视频生成的扩散模型和世界模型若跨节点切分时空特征，还可能在多个迭代步反复交换大块张量。

设显存可分给通信的带宽为 $B_{\rm HBM}$，PCIe 与网口的有效带宽为 $B_{\rm PCIe}$ 和 $B_{\rm NIC}$。每秒最多处理 $R_{\rm req}$ 条请求，每条平均携带 $S$ 字节，直连路径的有效带宽满足

$$
B_{\rm eff}\leq \min\bigl(
B_{\rm HBM}, B_{\rm PCIe}, B_{\rm NIC}, R_{\rm req}S
\bigr).
$$

**实验一　GPU-NIC 数据通路与通信 Roofline。** 三条曲线分别对应 host 中转、CPU 提交的显存直连和 GPU 发起。模型按 PCIe 基准带宽的 85%、网口线速的 94% 估算可用带宽，另计中转复制和在途窗口限制。以下是教学仿真，采用独立于论文实测的参数。

<iframe src="labs/roof.html" title="实验一 GPU 与网卡的通信 Roofline" width="100%" height="1730" style="border:0"></iframe>

从默认的 4 KB 开始看。CPU 提交的直连路径约为 46 GB/s，GPU 发起可达约 54 GB/s。把在途请求从 32 条加到 64 条，前者升到约 49 GB/s 后就碰到请求率上限。继续加深队列，提交者也来不及补充请求。

把消息调到 64 KB，两条直连曲线重合在约 54 GB/s。此时限制来自 PCIe Gen5 x16。换用 Gen6 x16，才轮到 800 Gb/s 端口约 94 GB/s 的载荷带宽限制吞吐。用 perftest [[10]](#ref-10) 做显存测试时仍可能由 CPU 提交，验证 GPU 发起的收益还需固定显存位置并切换提交路径。

## AI 网络传输与拥塞控制 {#rdma-congestion}

许多在线服务可以先处理已经到达的独立请求。同步训练的一次集合通信却把多台机器的进度绑在一起。梯度桶在相近的时刻就绪，多个发送端随即开始归约。MoE 的 All-to-All 还叠加了一层不确定性，每轮 token 选中哪些专家，决定了哪张网卡会在这一轮收到最多数据。

### 同步突发和专家热点 {#无损网络的必要性}

一张网卡整轮只忙了一半时间，队列也可能在几微秒内堆满。关键在于发送端是否同时启动，以及它们选中了哪些接收端。@fig-rdma-traffic (a) 中三股数据各走一个出口，(b) 中多个源同时发往同一个出口，形成汇聚（Incast）。短时间内集中到达的流量会形成微突发（Microburst）。如果连续多轮都偏向同一组专家，就会出现 (c) 中的持续热点（Hotspot）。

![三种流量分布，(a) 均衡发送; (b) 同步汇聚; (c) 持续热点](images/traffic.png){#fig-rdma-traffic}

四个 400 Gb/s 源同时灌入一个等速出口，忽略协议开销，净增长率为 $3\times 50=150$ GB/s。若持续 8 μs，队列就会增加 1,200,000 B，约 1172 KB。此后即使所有源立即停发，出口也需要 24 μs 才能排空。这段等待会落到突发末尾的报文上，端口的平均利用率未必能反映出来。

用 $V_{ij}$ 表示源 $i$ 发往目的 $j$ 的字节数，$B_i$、$C_j$ 分别为源和目的的可用带宽。即便交换网络内部完全无阻塞，整轮派发时间 $T_{\rm d}$ 也受最忙的发送端和接收端约束

$$
T_{\rm d}\geq\max\left(
\max_i\frac{\sum_j V_{ij}}{B_i},
\max_j\frac{\sum_i V_{ij}}{C_j}
\right).
$$

矩阵的行和给出各源的发送量，列和给出各目的端的接收量。即使各列一样大，网络内部仍可能有一条链路在排队。

### 逐包多路径与乱序放置

**逐包分散（Packet Spraying）能绕开拥塞路径，却不能提高最后一个接收端口的带宽。** [6.8](../08-IBEthernet/section.qmd) 介绍了按流哈希选路。若两个同步大流恰好选中同一条上行链路，旁边的等价路径就会闲置。

![逐包分流的适用条件，(a) 路径拥塞时可分散流量; (b) 接收口饱和时仍受端口带宽限制](images/path-or-port.png){#fig-rdma-bottlenecks}

分流能缩短多少时间，取决于两条路径在哪里重新汇合。@fig-rdma-bottlenecks (a) 中，红色的 Path 0 原本独自承载 64 MB。两条等速路径各承担 32 MB 后，这一段传输的时间下限减半。但在 (b) 中，红色的 E0 仍须接收全部 64 MB。要缩短接收时间，需要增加接收带宽、分散热门专家或减少跨机字节数。

以 Ultra Ethernet 传输协议（UET）为例，规范第 3.6.16.1 节 [[11]](#ref-11) 允许源网卡逐包改变报头中的熵值，交换机用它参与路径哈希。源端可以伪随机选值，也可以依据目的端反馈，少用那些反复遇到拥塞的值。熵值影响选路，无法保证不同的值一定走不同链路。

代价是接收网卡要能处理乱序。把 64 KB 激活块分成 16 个 4 KB 包，编号从 0 到 15。若第 5 包走了慢路径，6 到 15 已经到达，知道目标基址与包偏移的网卡可以先把这十个包直接写到对应的显存位置，记下还缺第 5 包。**放置可以乱序，整个块的就绪通知仍要等缺口补齐。** 若寻址信息尚未到达，接收端还需要暂存数据或按协议恢复。

在接收端，UET 的可靠无序交付（RUD）允许包交付子层（PDS）将请求包去重后乱序交给语义子层（SES）。SES 根据操作和消息边界处理数据放置与完成。规范第 3.5.11.14 节 [[11]](#ref-11) 定义的 64 位选择确认位图可以报告缺口之后已收到哪些包。后续位图中的零不能撤销先前的确认。

选择性重传 [[9]](#ref-9) 还要区分迟到和丢失。若第 5 包随后到达，空洞自然消失。若判定它确实丢失，保留了其余包的接收端只需要源端补发 4 KB。采用 Go-Back-N 且丢弃乱序包的实现可能从第 5 包重发到第 15 包，一次补发 44 KB。多路径把原来由网络路径维持的顺序，换成了网卡上的接收记录、去重和重传状态。

### 反馈到达时，队列已经多长 {#pfc-协议原理和特点}

交换机发现队列增长时，源网卡还在按原速发包。从拥塞发生到发送端减速，反馈必须走完一段路。先看这段时间里仍在前进的数据。沿 @fig-rdma-feedback 的蓝线，源 GPU 提交请求，源 RNIC 取出激活并发包，交换芯片将报文转给目的 RNIC，后者把数据写入显存。目的 GPU 要等写入可见并满足同步条件，才能使用这块激活。

![GPU 发起的 RoCEv2 写入与端网反馈](images/fabric-feedback.png){#fig-rdma-feedback width="100%"}

**橙线只跨一段链路。** InfiniBand 用信用额度 [[12]](#ref-12) 约束相邻端口。图中的以太网优先级流控（PFC）[[13]](#ref-13) 则在入口缓冲达到阈值后要求相邻上游暂停对应优先级。若积压继续向上游扩散，上游设备可能独立触发下一次暂停。去往 E0 和 E1 的流共用同一优先级时，即使 E1 空闲，发往 E1 的数据也可能被挡住。

[]{#pfc-协议存在的问题}红线以 RoCEv2 的 DCQCN [[14]](#ref-14) 为例。交换机给支持显式拥塞通知（ECN）的报文打上 CE 标记，目的网卡看到标记后回送拥塞通知包（CNP），源网卡再降低相关流的速率。绿色的 ACK 或 NAK 报告传输进展或异常。发送端结合确认状态和超时判断是否补发。第 5 包缺失时，即使降速后队列已经排空，接收端仍要等这个空洞补齐。

若从标记到降速经过 $T_f$，这段时间的总输入速率 $R$ 高于出口速率 $C$，队列还会增加约 $(R-C)T_f$。减速过晚会耗尽缓冲，多个源同步减速又可能让出口无包可发。@fig-rdma-convergence 中两条流共用 40 Gb/s 链路。图（c）里两条流的平均份额接近，速率仍剧烈波动。图（d）同时调整标记和恢复参数后，曲线才平稳下来。

例如四个源各以 400 Gb/s 持续发送，共用一个 400 Gb/s 出口。若 8 μs 内发送速率不变、没有暂停或丢包，新增积压为 $(4-1)\times 50\times10^9\times8\times10^{-6}=1{,}200{,}000$ B。这个估算只覆盖反馈在途的时间，实际峰值还取决于标记前已有的积压和各源降速的先后。

![两条流竞争时的速率收敛，(a) 初始参数; (b) 定时器主导速率恢复; (c) 启用 RED-ECN; (d) 联合调整标记与恢复参数-Zhu 等 [[14]](#ref-14)](images/convergence.png){#fig-rdma-convergence width="88%"}

### 专家派发的尾延迟与计算依赖

**实验二　反馈和重传怎样影响派发尾延迟？** [6.8 的多路径实验](../08-IBEthernet/section.qmd#ibe-routing-lab)改变流量经过的上联。这里固定交换路径和 64 MB 跨节点载荷，逐包统计队列积压、补发次数和块完成时间。四张目的网卡各服务一组专家。@fig-rdma-experts (a) 把载荷平均分成四份，分图 (b) 把全部流量引向 E0。每个出口按 400 Gb/s 纯载荷速率计算，先忽略帧头与链路间隙。最忙出口的串行化时间从 $16\times2^{20}/(50\times10^9)=335.54$ μs 增到 1342.18 μs。这个实验单独观察网络竞争，未沿用实验一的 94% 效率折扣。

![专家派发的两种路由，(a) 均匀分发到四个专家组; (b) 集中发往同一个专家组](images/experts.png){#fig-rdma-experts}

默认四个源各发 16 MB，其中 62.5% 发往 E0。矩阵每行依次为 10、2、2、2 MB，按列相加得到 40、8、8、8 MB。源端轮转发送，轻载出口约在 168 μs 时收齐，此后四个源才同时集中到 E0。仅接收 40 MB 就需要约 839 μs。

仿真把 64 MB 分成 1024 块，每块含 16 个 4 KB 包。每拍 81.92 ns，每个源最多发一包，各出口分别按先入先出服务一包。出口容量默认 4096 KB，满时丢弃新包，40 μs 后允许选择性补发。无控制基线也执行补发。模型只模拟一级交换，不模拟逐包多路径或完整协议栈。

PFC 按入口同优先级的积压计数，暂停和恢复阈值为 384 KB 和 192 KB，均延迟 2 μs 生效。ECN 在出口达到 128 KB 时标记，出队后默认再过 8 μs 反馈到源端。每流通知至少间隔 8 μs。这里使用简化的降速与恢复模型，参数独立于上面的论文实测。

**统计口径。** 从本轮统一起点算起，记录每个 64 KB 块最后一包到达的时刻，包括源端错峰、等待和补发。将 1024 个时刻升序排列，块完成时间 P99 取第 $\lceil0.99\times1024\rceil=1014$ 个。整轮派发看第 1024 个。这是单轮内的块 P99，与多轮作业 P99 口径不同。

<iframe src="labs/dispatch.html" title="实验二 MoE 专家派发、队列水位、反馈速率与尾延迟" width="100%" height="2260" style="border:0"></iframe>

**先固定通信矩阵。** 保持 E0 的份额为 62.5%，对照无控制和仅启用 PFC 两条曲线。两者都在约 839 μs 传完，但前者累计补发 17,550 个包，后者没有补发。只看整轮时间会漏掉源端为补发消耗的带宽。

**复位后放大队列曲线。** 默认窗口覆盖 160 至 224 μs。第一处 CE 标记出现在约 169 μs，入口在约 178 μs 触发暂停，CNP 到约 179 μs 才让源端降速。仅用 PFC 时，整轮约 839 μs。叠加 ECN 调速后，峰值从 1836 KB 降至 1776 KB，多个源同时降速却让总发送速率一度低于出口带宽，整轮延至约 1485 μs。较低的队列峰值并不保证专家更早开工。

**只缩小出口缓冲。** 保持 PFC 与 ECN 同时启用，把每出口容量从 4096 KB 调到 1024 KB。补发次数从 0 增至 345，块完成时间 P99 从 1461.21 μs 升至 1473.74 μs，整轮完成时间从 1485.37 μs 升至 1494.06 μs。比较两次结果时，接收端口的线速和有效载荷总量都没有变化。

**再看计算依赖。** 若整层串行执行，准备、可见性同步、专家计算和 Combine 分别取 20、4、180、90 μs，默认组合策略的层耗时约为 1779 μs。这里固定了计算量，实际专家负载也会随路由变化。

若各专家组可以独立开工，设第 $j$ 组收齐输入的时刻为 $t_j$，可见性同步耗时为 $v_j$，计算资源最早空闲时刻为 $a_j$。从同一派发起点计时，它最早能在 $\max(t_j+v_j,a_j)$ 开工。只有落在最长依赖路径上的等待，才会把整层结束时刻向后推。具体的分块与重叠策略见[第 10 章](../../../03-Software/10-Collectives/07-ComputeOverlap/section.qmd)。

## AI NIC 与 DPU 架构 {#rdma-硬件厂商}

为上面的 MoE 作业配置网络，先找出等待发生的位置。网卡从 HBM 取数太慢时，要检查接入带宽。交换网络有空闲路径，几个大流却挤在同一条链路上，需要端点更灵活地选路。若派发只在其他租户写检查点时变慢，还得检查资源隔离和存储流量。

这三种等待对应网卡上不同的工作。搬运数据要有足够的 PCIe 带宽，随拥塞改变路径要能及时处理反馈，隔离租户还要维护转发规则。@fig-rdma-cards 中的 ConnectX、Pollara 400 和 BlueField 分别用来观察这三项工作。实际设备可以同时承担其中多项。

![计算网卡与基础设施处理器，(a) NVIDIA ConnectX; (b) AMD Pensando Pollara 400; (c) NVIDIA BlueField [[15]](#ref-15) [[16]](#ref-16) [[17]](#ref-17)](images/ai-cards.png){#fig-rdma-cards}

### ConnectX 与多 GPU 网络注入

对大块梯度归约，先把网口线速换成 GPU 需要供给的字节数。@fig-rdma-dgx 所用的 ConnectX-7 [[18]](#ref-18) 有单口 400 Gb/s 配置。按实验一的有效载荷比例，一路需要 47 GB/s，PCIe Gen5 x16 的 53.55 GB/s 预算还有余量。换成最高 800 Gb/s 的 ConnectX-8 SuperNIC [[19]](#ref-19)，需求增加到 94 GB/s。同样的 host 接口只能满足约 57%。

再看 @fig-rdma-cx8 (a) 右侧。PCIe Switch 把 GPU 接到网卡，RDMA 引擎负责数据搬运，报文处理器执行网络侧的处理，DPA 可以响应传输事件。CPU、GPU 与网卡上的执行单元各自处理不同频率的工作。大块消息要让供数和发送并行起来，小块消息还要让队列持续有可用请求。这也是为什么给计算网络选 SuperNIC 时，要把 GPU 局部连接、每张 GPU 可用的端口带宽和设备端提交能力放在一起看。

实机上先固定消息大小，用同一张 GPU 分别访问本地和跨分支网卡，再让所有 GPU 同时发送。若单对读写达标，整机总吞吐却停在两三路的水平，就沿共享的 PCIe 分支和外部上行查找瓶颈。反过来，只有小块派发偏慢时，应先像实验一那样改变提交路径和队列深度，再决定是否需要升级端口。

### Pollara 与可编程传输

交换网络有多条路可走时，发送端要根据反馈决定下一包走哪条路，接收端则要区分迟到和丢失。把这些决策交给网卡上的可编程引擎，可以在报文收发过程中调整策略。AMD Pensando Pollara 400 AI NIC [[20]](#ref-20) 将第三代 P4 可编程引擎与 400 Gb/s 以太网接口集成在一起。@fig-rdma-pollara 中，host 经 PCIe Gen5 x16 接入片上互联，两个 P4DMA 模块负责在片上互联和报文缓冲区（Packet Buffer）之间传送数据，P4NET 则位于缓冲区与以太网 MAC 之间。

![Pollara 400 可编程网卡的芯片架构-AMD [[21]](#ref-21)](images/pollara-architecture.png){#fig-rdma-pollara}

即使后续报文已经到达，第 5 包的位置也可能仍然空着。接收端保留已到达的范围，确认丢失后就可以只补缺失的数据。图左侧的门铃、定时器与调度器负责处理请求和安排发送时机。要判断产品资料所列的逐包分散、路径感知和选择性重传能否一起缩短等待，需要同时测量路径利用率、补发字节和整轮完成时间。

### BlueField 与基础设施卸载

在多租户系统中，运营方还需要隔离不同主机、维护虚拟交换规则、执行存储与安全服务。@fig-rdma-bluefield 左侧的 ConnectX 子系统连接网络端口，eSwitch 中的流表决定哪些报文走硬件转发路径。右侧 Arm 子系统 [[22]](#ref-22) 可以运行驱动、协议和虚拟交换软件，通过控制接口维护规则。host 通过 PCIe 接入，常用流量可以直接命中已经安装的硬件规则。

![BlueField 的网卡与 Arm 子系统-NVIDIA [[22]](#ref-22)](images/nvidia-dpu.png){#fig-rdma-bluefield width="88%"}

以 BlueField-3 DPU Controller 的文档配置 [[23]](#ref-23) 为例，芯片集成 16 个 Arm 核、最高 400 Gb/s 的 RDMA 网络适配器和 PCIe 交换功能，板上使用 DDR5。Arm 核运行管理与控制软件，适合维护连接、规则和策略。

哪些处理必须更靠近报文？@fig-rdma-dpa (a) 把 host CPU、DPU 上的 Arm 核和 NIC 子系统里的数据通路加速器（DPA）分开，分图 (b) 放大了 DPA 核、缓存及收发接口。Arm 核适合运行控制软件。要求及时响应的传输事件可以交给更靠近队列的 DPA，常规载荷仍由专用引擎搬运。

![BlueField-3 的数据路径加速，(a) 系统模型; (b) DPA 架构-Zhao 等 [[24]](#ref-24)](images/dpa.png){#fig-rdma-dpa width="86%"}

Zhao 等在 BlueField-3 上实现的 SCR 原型 [[24]](#ref-24) 给出了一个具体例子。沿 @fig-rdma-qp 的红线读，可编程处理器消费事件、计算允许的发送速率，再影响 QP 调度器何时放行下一条请求。两个租户可以各有队列和速率状态，避免所有策略都由 host 线程逐条执行。

![RNIC 的队列对调度与出队控制-Zhao 等 [[24]](#ref-24)](images/qp.png){#fig-rdma-qp width="80%"}

线速越高、包越小，控制事件越容易积压，因此 AI NIC 适合让专用引擎持续搬运数据、让可编程单元及时调度，DPU 则还能用独立处理器运行存储、安全和管理服务。

## 总结与思考

归约能用满八张网卡，专家派发却可能卡在一个接收端。要解释这种差别，先把一笔传输拆成等待提交和搬运数据两段。固定显存位置、换掉 CPU 代理，观察小块就绪到网卡发包的间隔。固定请求发起者、省去 host 中转，再观察大块传输的有效带宽。这两组对照对应 @fig-rdma-evolution 的前两行。检验其余三行时，要让多张 GPU 同时工作，保留真实的专家路由和各个源的启动时差。

![大模型通信的五项架构变化](images/ai-evolution.png){#fig-rdma-evolution width="89%"}

若 64 MB 激活全部送往同一个 400 Gb/s 端口，单是接收就至少要 1342 μs。只要这个端口一直在接收有效载荷，给八个发送端提速也无法让最后一块提前到达。把专家分散到不同端口以后，才有机会用足多网卡带宽。若数据已经到齐，专家仍未开工，下一步应把接收通知、显存可见时刻和 GPU 计算时间线对齐，找出真正阻塞这一层的依赖。

把计算域扩到更远的机柜，传播时间还会占用反馈预算。[6.10 节](../10-Optical/section.qmd#光交换硬件架构)继续讨论两个选择，在哪里把电信号转成光，以及在哪里改变端点之间的连接。

## 参考与引用

1. []{#ref-1}**系统手册** NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，NVIDIA DGX H100/H200 User Guide
2. []{#ref-2}**技术报道** Hassan Mujtaba，[NVIDIA's ConnectX-8 Is A SuperNIC Designed For Blackwell Systems With PCIe G6 & 800GbE Speed](https://wccftech.com/nvidia-connectx-8-supernic-designed-for-blackwell-systems-pcie-g6-800gbe-speed/)，Wccftech，2025
3. []{#ref-3}**平台指南** NVIDIA，[GPUDirect RDMA Testing](https://docs.nvidia.com/multi-node-nvlink-systems/grace-blackwell-cx8-gpudirect-rdma-guide/gpudirect_rdma_testing.html)，DirectNIC
4. []{#ref-4}**平台指南** NVIDIA，[Platform Software and Configuration](https://docs.nvidia.com/multi-node-nvlink-systems/grace-blackwell-cx8-gpudirect-rdma-guide/platform_software_and_configuration.html)，DirectNIC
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
21. []{#ref-21}**会议报告** Kevin Chu，[AMD Pensando Pollara 400 AI NIC Architecture and Application](https://hc2025.hotchips.org/assets/program/conference/day1/HC%20Pollara%20400%20Final%2020250824.pdf)，Hot Chips，2025
22. []{#ref-22}**开发文档** NVIDIA，[DPU Functional Diagram](https://networking-docs.nvidia.com/doca/archive/2-5-4/dpu-functional-diagram)，DOCA SDK 2.5.4
23. []{#ref-23}**硬件手册** NVIDIA，[NVIDIA BlueField-3 DPU Controller User Manual](https://docs.nvidia.com/networking/display/nvidia-bluefield-3-dpu-controller-user-manual.pdf)
24. []{#ref-24}**论文** Chenxingyu Zhao、Jaehong Min、Ming Liu、Arvind Krishnamurthy，[White-Boxing RDMA with Packet-Granular Software Control](https://www.usenix.org/system/files/nsdi25-zhao-chenxingyu.pdf)，USENIX NSDI，2025
