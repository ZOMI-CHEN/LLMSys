<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.8 InfiniBand 与 AI Ethernet (DONE)

::: {.source-credit}
By 张万豪, ZOMI
:::

一次跨柜的梯度归约刚开始，几张 GPU 几乎同时把数据交给网卡。第一台交换机有多条通往上层的链路，其中一条已经排起长队，旁边的链路却还空着。**既然有空闲带宽，为什么后到的包不能换条路走？** 要回答这个问题，得先弄清哪些路径能到达目的地，谁有权改变路径，以及报文先后次序变了，接收端能否正确处理。

以 GB300 NVL72 为例，NVIDIA 的计算托盘图 [[1]](#ref-1) 给出了分界。柜内的 72 张 GPU 经 NVLink 和 NVSwitch 组成一个 Scale-Up 计算域。需要跨柜交换的数据，则从 GPU 经过 PCIe 交给 ConnectX-8 网络适配器，进入 Scale-Out 网络。

[上一节](../07-ScaleOutArch/section.qmd)给出了 Leaf 和 Spine 之间有哪些路可走。即使机柜数和端点总带宽相同，报文在这些路径上的走法也可能不同。下面比较两套各有 8 柜 GB300 的设计。DGX SuperPOD 参考架构 [[2]](#ref-2) 采用 Quantum-X800 InfiniBand，AI Factory 企业参考架构 [[3]](#ref-3) 采用 Spectrum-X Ethernet。

## AI 数据中心网络硬件与协议体系

服务器要把一块显存中的数据写到另一台服务器，至少要解决两个问题。网卡得让数据落到对端指定的内存位置，交换机得把每个包送到正确的网卡。即使两台交换机的端口速率相同，只要它们识别的报头或转发规则不同，就未必能互换。

### 从 AI 超节点到数据中心网络

目的 GPU 在另一柜时，发送端首先要把数据送出本地计算域。@fig-ibe-routes 中的两条路径都从顶部的 GPU 出发，由 ConnectX-8 经 PCIe 从显存取数。从网卡发出第一个包开始，两套网络对目的地的表示方式就不同了。

![GB300 NVL72 的柜内互联与跨柜路径-NVIDIA [[1]](#ref-1) [[2]](#ref-2) [[4]](#ref-4)](images/rack-fabrics.png){#fig-ibe-routes}

沿蓝线走，源网卡发出原生 InfiniBand（IB）报文，经过 Quantum Leaf、Spine 和目的 Leaf，到达另一柜的网卡。沿绿线走，网卡将远程写入封装进以太网帧，Spectrum 交换机按所配置的 IP 路径转发。图中画的是需要跨 Leaf 的传输，同一 Leaf 下的两个端点可以在本地完成交换。

[6.7 的 Clos 网络](../07-ScaleOutArch/section.qmd#fig-so-four)给出了可选路径。现在把其中一台交换机放大，检查它根据哪些字段选择出口，以及多路输入同时请求这个出口时，数据在哪里等候。

### 网络适配器、交换机与 RDMA 协议

同一只 800 Gb/s 接口，接到不同位置，承担的工作也不同。**网卡**连接计算设备与网络，**交换芯片**（Switch ASIC）在多个端口间查表、排队和调度，**交换机整机**再把芯片、端口、线卡、电源及管理软件组合起来。普通以太网交换机已有转发 IP 报文的能力。面向 AI 的设计还要应对多台服务器同时启动的长流和汇聚突发，因而格外关注缓冲如何分配、能否把流量移出繁忙出口、接收网卡能否处理换路引起的乱序。

远程直接内存访问（RDMA）[[5]](#ref-5) 允许网卡在授权范围内访问内存。@fig-ibe-memory 中间一行仍经 host 缓冲，最下方的 GPUDirect RDMA [[6]](#ref-6) 让网卡直接访问显存。两条路径都由网卡处理传输状态，交换芯片负责转发。

![GPU 向网络发送数据的三条路径，(a) TCP Socket; (b) 经 host 内存的 RDMA; (c) GPUDirect RDMA](images/rdma-memory.png){#fig-ibe-memory}

一次集合通信会产生许多次远程操作。操作相同，线上传送的报文格式却可以不同。@fig-ibe-stack 左边两列分别用原生 IB 和基于以太网的 RDMA（RoCEv2）承载相近的传输语义。[部署指南的封装图](images/roce-guide.png) [[7]](#ref-7) 用红色标出了两者复用的传输层。右列 Ultra Ethernet Transport（UET）[[8]](#ref-8) 有自己的交付规则，不能直接与 RoCEv2 端点互通。

![集合通信、远程操作与网络承载](images/rdma-stack.png){#fig-ibe-stack}

例如，同一次 NCCL AllReduce [[9]](#ref-9) 在两套网络上都要求各参与者拿到归约结果。这里取其中一次跨柜数据交换，假设后端用 RDMA Write 搬运 8,192 B。至于网卡内部如何执行这笔请求、集合通信库如何安排这些交换，分别见 [6.9 RDMA 与智能网卡架构](../09-RDMANIC/section.qmd)和[第 10 章的集合通信原语与算法](../../../03-Software/10-Collectives/02-Primitives/section.qmd)。

## InfiniBand 网络架构

如果四张 GPU 同时向柜外发送梯度，能否各用一个高速端口？答案取决于它们在托盘里如何连接网卡。把前面板上所有端口的速率相加，还会误把存储和管理流量的带宽算进去。

### ConnectX、Quantum 与 InfiniBand 硬件

在 DGX GB300 SuperPOD 的计算托盘里，四张 GPU 各有一条 PCIe Gen6 x16 路径接入对应的网卡芯片。@fig-ibe-dgx 下方的黄色连线标出了这种一一对应的关系。左上方的计算托盘装有两块网络夹层板（Mezzanine Board）[[10]](#ref-10)，每块集成两颗 ConnectX-8 ASIC，实物见图中右上方。最右侧的 BlueField-3 B3240 另接存储和管理流量。图下方标出的两条 400 Gb/s 是以太网参考设计中每颗 ConnectX-8 的拆分方式。

![GB300 计算托盘的网络接口，(a) 计算托盘; (b) 双 ConnectX-8 夹层板; (c) GPU、CPU 与网卡的逻辑连接-NVIDIA [[1]](#ref-1) [[10]](#ref-10)](images/gb-tray.png){#fig-ibe-dgx}

在 SuperPOD 的 IB 配置中，每颗 ConnectX-8 作为主机通道适配器（HCA），提供一个 800 Gb/s 的 XDR 接入端口。每托盘的计算网络端口单向合计 3.2 Tb/s。按 18 个托盘计，一柜有 36 块夹层板、72 颗 HCA，单向标称注入上限为 57.6 Tb/s，即 7,200 GB/s。这个数要求所有端口同时供满数据，未计封装、host 侧瓶颈和接收端限制。

要让多柜同时发出的数据分散到不同交换机上，可以把各托盘相同位置的 HCA 接入同一条 rail。@fig-ibe-pod 底部只画了首尾两柜，中间省略六柜。每条橙线代表一柜 18 个托盘同一位置的 18 条 XDR 链路。四条 rail 各有两台 Leaf，红线上联 Spine，灰线通向 UFM 管理系统。一次跨 Leaf 写入只走其中一条路径，依次经过源 GPU、源 HCA、Quantum Leaf、Spine、对端 Leaf、对端 HCA 和目标 GPU。

![DGX GB300 SuperPOD 的八柜计算网络-NVIDIA [[2]](#ref-2)](images/gb-pod.png){#fig-ibe-pod}

按图中的分配，一台 Leaf 下接四柜同一 rail 的 72 个端口，另有 72 个端口可向上联。Quantum-X800 的 Q3400-RD 在这里提供 144 个 XDR 端口。参考架构把 8 柜作为一个扩展单元（Scalable Unit，SU），表 3 给出的最大两层配置为 16 个 SU、128 台 Leaf、72 台 Spine，共 9,216 张 GPU。图中顶部画的是扩展后的共享 Spine 层，不能把这 72 台都算到一个 SU 里。

端口预算还有个容易混淆的地方。一个物理笼位可以引出多个逻辑端口。@fig-ibe-hw 左侧是独立的 ConnectX-8 适配器，右侧是 Quantum-X800 交换系统。以同系列 Q3400-RA 为例，XDR 组网清单 [[11]](#ref-11) 中的 72 个 OSFP 笼位引出了 144 个端口，单向速率之和为 115.2 Tb/s。

![InfiniBand 硬件，(a) ConnectX-8 网卡; (b) Quantum-X800 交换机-NVIDIA [[12]](#ref-12)](images/hardware.png){#fig-ibe-hw}

### InfiniBand 交换、虚拟通道与网络内计算 {#infiniband-协议信用流控与网络内计算}

回到那笔 8,192 B Write。两端在同一个 IB 子网中使用可靠连接（Reliable Connection，RC），每包最多携带 4,096 B 有效数据。网卡把它拆成两包，交换机要为每包找到出口，出口还要判断下游有没有空间。

源 HCA 按 IB 传输规则 [[13]](#ref-13) 写入目的队列对（Queue Pair，QP）编号和包序号（Packet Sequence Number，PSN）。首包还携带远端地址、密钥和写入长度。目的 HCA 用 QP 找到传输上下文，依据包序号处理这两段数据。

交换机需要知道的是**下一跳从哪个端口出去**。在经典 IB 子网内，报文的本地路由头（Local Routing Header，LRH）携带目的本地标识符（DLID）。交换机查单播转发表找到出口，或在允许自适应路由的配置中选择一个合格出口。目的 QP 由远端 HCA 解释。把 DLID 理解成目的端口的子网地址，把 QP 理解成该端点上的传输上下文，就能区分这两次查找。

子网管理器（Subnet Manager，SM）[[14]](#ref-14) 在建网时发现端口和连接，分配本地标识符（LID），计算路径并下发转发表、分区和服务质量（QoS）配置。链路变化后，管理面可以重新配置网络。正常传输中，上述两包各自查交换机本地的表，途中无须请求 SM 批准。UFM 等管理软件还能承担监控和运维，管理服务覆盖的设备范围与单个数据包的路径是两回事。

两包查到出口也未必能立即发送。假设队首的存储包因为下游缓冲已满而停住，排在它后面的训练包也得等。IB 用服务等级（Service Level，SL）标记服务要求，用虚拟通道（Virtual Lane，VL）在每一跳组织独立的流控与仲裁。

选定出口后，同一出口上的多类流量还要决定共用哪一组队列和信用额度。这两个决定分别对应 @fig-ibe-vl 中的两张表。下方的转发表 FDB 用 DLID 找到输出端口，上方的 SL to VL Map 再把输入端口、输出端口和 SL 映射为本跳输出 VL。按 IB QoS 的映射规则 [[15]](#ref-15)，同一个 SL 在两跳上可以得到不同的 VL，多个 SL 也可以共用一条 VL。这样，支持不同 VL 数量的交换机仍能互联，但共用 VL 的流量也可能一起受阻。

![从目的地址与服务等级到输出端口与虚拟通道-Crupnicoff 等 [[16]](#ref-16)](images/sl-vl.png){#fig-ibe-vl width="72%"}

以 Quantum Leaf 的一条上联为例。出口仲裁器可以从多条 VL 中挑选下一包。普通数据 VL 必须有足够的下游缓冲额度（Credit）才有发送资格。VL 0 额度不足时，VL 1 仍有机会发包。这项检查只涉及相邻端口，无法据此判断远端写入是否完成。

如果两条上联都通向同一 DLID，且交换机和子网配置支持自适应路由（Adaptive Routing，AR）[[14]](#ref-14)，交换机还可以参考路径的繁忙程度，为后续报文选另一条上联。这里有两个独立的决定。选路确定走哪个端口，仲裁决定该端口现在服务哪条 VL。

还有一类流量可以在到达拥塞点以前就减少字节数。设八张 GPU 分别持有等长向量 $x_0,\ldots,x_7$，目标是逐元素求和。NVIDIA SHARP [[17]](#ref-17) 把支持的归约运算放到交换网络中的聚合节点执行。@fig-ibe-sharp 左侧的交换机只转发，端点按集合算法处理数据。右侧两台下层交换机先各算一个部分和，上层节点再把两个部分和合并。

![八卡归约的计算位置，(a) 端点执行归约; (b) SHARP 在交换网络中执行归约](images/sharp.png){#fig-ibe-sharp}

每个下层聚合节点接收四份 $D$ 字节的输入，只向父节点发送一份 $D$ 字节的部分和。相比直接转发，单条上行边少传 $3D$。端侧分层归约也能先合并再上行，这个比例不能直接换算成 AllReduce 加速比。实际还要分发结果，核对聚合树资源、数据类型、运算与归约顺序。MoE Dispatch 则要把每份激活值分别交给专家，不能用求和缩减流量。

## RoCE 与 Ethernet 网络架构

换到 GB300 的 Ethernet 计算网络，仍然追踪这笔写入。一帧数据穿过 Leaf，要经过哪些处理？当多帧数据争用同一出口时，芯片还能同时转发哪些数据？

### RoCEv2 协议与 Ethernet 交换数据通路

RoCEv2 [[18]](#ref-18) 把 IB 传输报文封装进 UDP/IP，UDP 目的端口 4791 标识服务，交换机可以用源端口区分不同的流。RC 的可靠交付仍由两端网卡负责。

@fig-ibe-paths 将两条路径按硬件位置对齐。蓝色路径上的交换机查 DLID，绿色路径上的三层交换机查目的 IP。两端网卡看到的是同一笔写入，交换机看到的是需要逐跳转发的两个包。

![GPU 间的 RC Write，(a) 原生 InfiniBand 转发; (b) 以太网承载 RoCEv2](images/paths.png){#fig-ibe-paths}

要算首帧需要多久才能穿过交换机，先得知道帧长。Linux 的头部定义 [[19]](#ref-19) 给出了 LRH、基本传输头（BTH）等字段的长度。软件 RoCE 的操作码表 [[20]](#ref-20) 把 `WRITE_FIRST` 和 `WRITE_LAST` 区分开来。首包多一个远程地址扩展头（RETH）[[21]](#ref-21)，其中地址占 8 B，远端密钥和写入长度各占 4 B。以下取子网内 IB、无 VLAN 的 IPv4 RoCEv2，省略可选头，载荷已对齐，字段后标字节数。

```text
IB      LRH 8 | BTH 12 | [RETH 16] | Payload 4096 | ICRC 4 | VCRC 2
RoCEv2  MAC 14 | IPv4 20 | UDP 8 | BTH 12 | [RETH 16] | Payload 4096 | ICRC 4 | FCS 4
```

方括号中的 RETH 只出现在首包。IB 的逐跳 VCRC 与端到端 ICRC 覆盖范围不同，Ethernet 帧有自己的帧校验序列（FCS）。RoCEv2 首包的 IP 长度为 $20+8+12+16+4{,}096+4=4{,}156$ B，沿途的 IP MTU 必须容纳它。加上 14 B 的 MAC 头和 4 B 的 FCS，首帧长 **4,174 B**，末帧长 4,158 B。

计算链路占用时，每个以太网帧还要加上 8 B 前导码和帧起始定界符，以及 12 B 帧间隙的等效时间。这样，RoCEv2 两帧共占 $4{,}174+4{,}158+2\times20=8{,}372$ B 的发送时间。同一笔写入走 IB 时按上面的字段合计 $8{,}192+2\times26+16=8{,}260$ B。两者都只计正向数据，未计反向确认和物理层编码等开销。

**首帧进入交换芯片。** 沿 @fig-ibe-switch 上方的实线看，接收端口的 SerDes 和物理层电路恢复数据，MAC 识别帧边界。入口流水线（Ingress Pipeline）的解析器从帧头提取查表字段。以跨子网转发为例，目的 IP 查表得到下一跳或下一跳组，选路逻辑确定出口，分类规则给出服务等级。后续各级可以传递这些结果，载荷不必参与每一次查表。

![交换 ASIC 的转发、缓冲与调度](images/switch-asic.png){#fig-ibe-switch}

流量管理器（Traffic Manager）检查可用缓冲和队列限额。内部交换结构（Switch Fabric）负责把数据从入口送到选定出口。同一出口有多个就绪队列时，调度器可按优先级或权重选出下一帧。出口流水线（Egress Pipeline）按转发决定改写帧头并送交端口。经过一次 IPv4 路由转发，发出的帧使用本跳的源 MAC 和下一跳的目的 MAC，IP 头的 TTL 减一，头部校验和随之更新，发送 MAC 为新帧生成 FCS。目的 QP 和写入地址仍指向原来的远端。

图中橙色虚线连接管理模块与转发硬件。管理软件负责下发表项、配置门限、读取计数器，转发硬件可以在处理前一帧的出口动作时解析下一帧。对照 Cisco 公布的 ASIC 流水线 [[22]](#ref-22) 可以看到，查表阶段就能确定报头改写内容，实际执行改写和缓存数据的位置因芯片而异。

**收到多少字节才能开始发？** 按 Cisco 交换模式指南 [[23]](#ref-23) 的定义，存储转发（Store-and-Forward）收齐整帧并检查 FCS 后再转发。直通转发（Cut-Through）在已能决定如何转发、出口又能连续发送时，就可以让帧头先离开芯片。代价是入口收到帧尾、发现 FCS 错误时，部分数据可能已经发到了下一跳。

从入口收到目的 MAC 的第一位开始计时。设收发端口等速，速率为 $R$ Gb/s，收到 $x$ 字节后还需 $t_p$ ns 的处理，出口最早在 $t_{\mathrm{free}}$ ns 可用。把前导码等共同开销略去，首位数据离开出口的时刻可近似写成

$$
t_{\mathrm{first}}(x)=\max\left(\frac{8x}{R}+t_p,\ t_{\mathrm{free}}\right)\quad (\mathrm{ns}).
$$

在 400 Gb/s 端口上，收齐首帧的 4,174 B 需要 83.48 ns。假设直通模式收到前 64 B 就能开始处理，等待时间降至 1.28 ns。取相同的 $t_p$，出口空闲时，直通模式可以提前 82.20 ns 开始发送。若出口直到 $t_p+100$ ns 才空出来，两种模式就同时起发。这里的 64 B 是算例假设，82.20 ns 是收发重叠节省的等待时间，发完整帧仍要占用同样长的出口时间。

### 交换结构、缓冲队列与多路径选路 {#无损网络拥塞反馈与多路径}

**出口空闲，为什么还要排队？** 把芯片内部的 Switch Fabric 简化成一个交叉开关（Crossbar）。它在输入和输出之间设置可选通的交叉点。假设有两个等速输入和两个等速输出，内部按固定大小的信元（Cell）传输，每个时隙每个输入最多送出一个信元，每个输出最多接收一个。调度器要从所有请求里挑出一组输入和输出都不冲突的连接。

@fig-ibe-crossbar 左侧，每个输入只有一个先进先出队列（FIFO），队首在右。输入 I0 的 A 和输入 I1 的 C 都请求 O0。假定本时隙 O0 选中 C，橙色虚线表示 A 的请求未获准。B 要去的 O1 明明空着，B 却排在 A 后面，连请求 O1 的机会也没有。这就是队首阻塞（Head-of-Line Blocking，HOL）。

![交叉开关的入口排队方式，(a) 单一 FIFO 发生队首阻塞; (b) 虚拟输出队列允许不同出口并发转发](images/crossbar.png){#fig-ibe-crossbar}

右侧采用虚拟输出队列（Virtual Output Queue，VOQ）[[24]](#ref-24)，在每个输入端按目的出口分别排队。O0 仍然选 C，I0 却可以同时把 B 送往 O1。两个交叉点同时接通，A 继续等待。VOQ 让去往不同出口的请求可以独立参与仲裁，争用 O0 的 A 和 C 仍需分时通过。

**队列分开，存储空间可以共享。** VOQ 决定哪些数据排在一起，共享缓冲（Shared Buffer）决定这些队列从哪里取得存储空间。芯片可以为不同队列分别维护队首、队尾指针，从公共池按需分配存放数据的空间。这样，某个队列突发增长时可以借用空闲空间，也需要配额或门限，防止它占满其他队列所需的缓冲。

例如，两路 400 Gb/s 数据同时涌向一个 400 Gb/s 出口。忽略帧开销，若持续 4 μs 且没有丢包或反压，队列每微秒增加 50,000 B，共积压 200,000 B。两路输入同时停下后，出口仍要用 4 μs 才能排空队列。共享池能吸收这次突发，排空速度则取决于出口带宽。

**换一条上联能否消除积压？** 这取决于两路流量在哪里汇合。如果目的地不同，只是碰巧选中了同一条 Leaf 上联，另一路上联也能到达两个目的地，就有机会把负载分开。若两路流量最终都要进入同一张网卡的单个 400 Gb/s 端口，换路只能改变在哪里等待。

等价多路径（Equal-Cost Multipath，ECMP）提供一组代价相同的下一跳。常见的逐流实现 [[25]](#ref-25) 对源和目的 IP、协议号、UDP 源和目的端口等字段做哈希。组成员和哈希配置稳定时，同一流通常走同一出口。少数大流即使哈希值不同，也可能落到同一条上联。

自适应路由还把出口负载等动态信息用于选择后续流量的路径。在两段突发的间隔大于路径时延差时换路，有助于保序，却很难及时拆开持续不停的长流。逐包选择可以更快用上空闲上联，但同一笔 Write 的末包可能比首包先到。交换机能以多细的粒度分流，还取决于接收网卡能处理多大的乱序。

[]{#无损网络与端网协同}**队列积压时，交换芯片能做什么？** 沿 @fig-ibe-feedback 的蓝线看，入口缓冲吃紧时，端口可用优先级流控（PFC）暂停相邻上游的对应优先级。出口队列积压时，交换芯片可在支持显式拥塞通知（ECN）的 IP 包上置 CE 标记，数据继续向前传送。

![逐跳暂停与端到端拥塞反馈](images/feedback.png){#fig-ibe-feedback}

橙色虚线止于相邻端口，紫色虚线则连接两端网卡。在 Cumulus Linux 的配置示例 [[27]](#ref-27) 中，启用 ECN 时可以按需选择是否同时启用 PFC。接收网卡何时发送拥塞通知包（CNP）、源网卡怎样按 DCQCN [[26]](#ref-26) 调速，见 [6.9 的反馈与队列分析](../09-RDMANIC/section.qmd#pfc-协议原理和特点)。

在真实集群里，怎样判断一条上联繁忙是否源于哈希碰撞？@fig-ibe-meta 中，绿色的训练服务器先接灰色机架交换机 RTSW，再经橙色的 CTSW 互联。跨 AI Zone 还要经过蓝色的 ATSW。跨区上联存在超额订阅，同一批训练流放在哪些机架、哈希到哪些端口，会同时影响排队。

![训练后端的区内与跨区连接-Gangidi 等 [[28]](#ref-28)](images/meta.png){#fig-ibe-meta width="76%"}

Meta 发现多个 QP 有时仍使用相同的 UDP 源端口，于是让交换芯片额外提取目的 QP 编号参与哈希，称为增强 ECMP（E-ECMP）。网卡怎样使用这些 QP 同样重要。看 @fig-ibe-qp 中原图标作 128 MB 的一组柱子。默认单 QP 归一化带宽约为 34%，把一条消息拆给 16 个 QP 后约为 22%，把连续的完整消息轮流交给 16 个 QP 则约为 66%。这些读数同时受哈希输入与消息分配影响。

![AllReduce 中队列对数量与分配策略的实测效果-Gangidi 等 [[28]](#ref-28)](images/meta-qp.png){#fig-ibe-qp width="73%"}

另一种办法是由流量工程（TE）控制器按流量矩阵指定路径。论文第 4.4.2 节在 16 条上联上测得，E-ECMP 的各链路利用率约为 40% 到 90%，TE 下集中在 80% 左右。@fig-ibe-te 对比 AlltoAll 与 AllReduce，红线为 TE，蓝线在图例中简写为 ECMP，正文称为 E-ECMP。作者报告这组基准改善约 5% 到 10%。

![路径分配对集合通信带宽利用率的影响，(a) All-to-All; (b) AllReduce-Gangidi 等 [[28]](#ref-28)](images/meta-te.png){#fig-ibe-te}

Meta 也建过两座各有 24,576 张 GPU 的集群 [[29]](#ref-29)，分别采用 RoCE 和 Quantum-2 IB。两者端口均为 400 Gb/s，但软硬件配置并非受控对照。回到 RoCE 集群，多链路同时故障时，控制器还得及时重算路径。Meta 在排序模型的 AI Zone 用 TE、以 E-ECMP 兜底，数据中心级部署则优先选择 E-ECMP。论文第 5.2 节还记载了 400G 升级中固件与 CNP 计数问题。该批部署保留 PFC 和通信库的接收端准入控制，没有启用 DCQCN。仅凭一张拓扑图无法判断生产集群实际打开了哪些能力。

**实验一　不同协议及网络端口配置的有效传输性能。** 先排除拥塞与恢复，把正向消息的固定成本和逐包成本拆开。LLMSys-500B-A40 用 DSA 存储潜空间 KV。每层每个 token 保留 512 维潜向量和 64 维位置分量，每四层另有一份 128 维索引 key。按 BF16 计算，交接 $S$ 个 token 的逻辑缓存为

$$
\begin{aligned}
D(S)&=2S(48\times576+12\times128)\\
    &=58{,}368S\ \mathrm{B}.
\end{aligned}
$$

所以一个 token 对应 57 KB，连续 1,024 个 token 刚好组成 57 MB 的块。这里缓存与消息大小按 $1\ \mathrm{KB}=2^{10}\ \mathrm{B}$、$1\ \mathrm{MB}=2^{20}\ \mathrm{B}$、$1\ \mathrm{GB}=2^{30}\ \mathrm{B}$ 换算，链路的 Gb/s 和带宽的 GB/s 按十进制。实验把一块视作一次连续写入，未计索引临时结果、分页元数据和重新分片。

设消息有 $D$ 字节，传输层每包最多携带 $M$ 字节，重复开销为 $H$，只在首包出现的开销为 $H_0$。最后一包只发剩余数据。链路标称速率为 $R$ Gb/s，$\rho$ 是扣除显式计费项目后其余链路因素的效率。令两端处理与网络固定时间之和为 $T_0$，以微秒计，有

$$
\begin{aligned}
n&=\left\lceil D/M\right\rceil,\\
W&=D+nH+H_0,\\
C&=10^3\rho R/8\quad(\mathrm{B}/\mu\mathrm{s}),\\
T&=T_0+W/C,\\
B_{\mathrm{eff}}&=\frac{D}{10^3T}\quad(\mathrm{GB/s}).
\end{aligned}
$$

沿用上面的组包方式，IB 和 RoCEv2 的 $(H,H_0)$ 分别为 $(26,16)$、$(82,16)$ B。另按 UET 1.1 [[8]](#ref-8) 图 3-11、3-12、3-66 取 IPv4/UDP 可靠无序交付示例，每包带 12 B 交付头和 44 B 语义头，未启用可选 CRC 和安全封装，取 $(122,0)$ B。三者共用相同的固定时间与剩余链路效率，假设帧长预算足够。

把单卡结果换成整批 KV Cache 的交接时间。设有 $K=32$ 个等长块，已经均匀分布在能并行发送的 GPU 上，$N$ 张网卡各有独立路径和匹配的接收端口。单卡逐块串行，每块单独支付固定成本。按整块轮流分配，最忙的网卡需要发送 $\lceil K/N\rceil$ 块，因此

$$
\begin{aligned}
B_{\mathrm{port\ sum}} &= NR/8,\\
T_{\mathrm{batch}} &= \lceil K/N\rceil T,\\
B_{\mathrm{batch}} &= \frac{KD}{10^3 T_{\mathrm{batch}}}.
\end{aligned}
$$

两个带宽均以 GB/s 计。前者是端口单向标称速率之和，后者只统计整批有效载荷。若所有块都在同一张 GPU 上，还要计入分发成本。若接收端只接了一条链路，发送端增加网卡也无法绕过这个出口。

<iframe src="labs/transfer.html" title="实验一　不同协议及网络端口配置的有效传输性能" width="100%" height="2520" style="border:0"></iframe>

[独立操作传输实验](labs/transfer.html)。默认 RoCEv2 每块 57 MB，单卡 400 Gb/s，$\rho=0.95$，$M=4{,}096$ B，固定时间为 3 μs。单块分成 14,592 包，占用 60,965,392 B，耗时 1,286.48 μs。4 张网卡发送 32 块要 8 轮，合计 10.29 ms，有效带宽为 185.84 GB/s。升至 800 Gb/s 后约需 5.16 ms。

再把网卡数从 16 调至 18。第二轮只剩 14 张网卡发送，完成时间仍是两轮。即使选择一整柜的 72 张网卡，32 个不可再拆的块也只用得上 32 张。曲线中的平台来自分块粒度。它没有模拟多条流争抢同一条上联。

沿单卡曲线把消息调回 8,192 B。切回 400 Gb/s，从 RoCEv2 换成 IB 的示例封装只少了 112 B，约省 0.00236 μs。此时固定时间占总时间的 94.45%。当固定时间与串行化时间相等，有 $W=CT_0$。忽略末包取整，交点为 $D_*\simeq(CT_0-H_0)/(1+H/M)$，默认约 136.4 KB。消息远小于交点时，增加线速很难缩短单笔等待。

## AI Ethernet 技术与硬件演进

两条流争用一条上联，换到空闲上联就可能缩短等待。两条流若注定要从同一个满载端口发出，在中间换多少条路也提高不了这个端口的发送速率。区别在于竞争发生在哪里。下面分别考察多平面接入怎样分散流量、交换机怎样吸收突发，以及整网调度还能利用哪些局部看不到的路径。

### NVIDIA Spectrum-X

一张网卡提供 800 Gb/s 带宽，可以接入一条 800 Gb/s 链路，也可以把两条 400 Gb/s 链路分别接入两个网络平面。总带宽相同，后一种接法多了一个可以独立选路的入口。@fig-ibe-spectrum 右上角的两个 GPU 网络平面各接收每张 GPU 的一条链路，因此一柜 72 张 GPU 共引出 144 条计算链路。左侧 CPU 与存储网络、带外管理网络各自独立。这套设计以一柜为一个 SU。

![GB300 NVL72 的双平面 Spectrum-X 计算网络-NVIDIA [[3]](#ref-3)](images/gb-ethernet.webp){#fig-ibe-spectrum}

下表按两份参考架构 [[2]](#ref-2) [[3]](#ref-3) [[4]](#ref-4) 统一到相同的计算规模。只统计网卡发往第一跳的单向容量，链路的接收方向和交换机间上联均不重复计入。

| 硬件与配置 | DGX GB300 SuperPOD | GB300 NVL72 AI Factory |
|---|---|---|
| 8 柜、144 个托盘 | 1 个 SU，576 张 GPU | 8 个 SU，576 张 GPU |
| 每张 GPU 的计算端口 | ConnectX-8，1 × 800 Gb/s XDR | ConnectX-8，2 × 400 Gb/s，每平面一条 |
| 第一跳交换设备 | Quantum-X800，按 rail 接入 | Spectrum-X，两个平面分别接入 Leaf |
| 8 柜接入链路 | 576 × 800 Gb/s | 每平面 576 × 400 Gb/s |
| 单向标称注入带宽 | 460.8 Tb/s | 每平面 230.4 Tb/s，合计 460.8 Tb/s |
| 逐跳流控与选路 | VL 信用，按 DLID 选择合格出口 | 按 IP 路径转发，按配置使用 PFC、ECN 与自适应路由 |

两者都能提供相同的标称注入带宽，链路故障的影响却不同。双平面设计中，若只断开一条 400 Gb/s 支路，网卡仍有另一条物理路径。能否继续当前传输取决于故障检测、重选路径和恢复方式。若整颗 ConnectX-8 失效，接在这颗芯片上的两条支路都会受影响。

有了两个平面，还要处理每个平面内部的突发。以 @fig-ibe-spectrumhw 上方的 Spectrum-4 SN5000 系列 SN5600 为例，硬件手册 [[30]](#ref-30) 给出的 64 个 800 Gb/s 端口单向合计 51.2 Tb/s。短时间内某个出口来不及发送时，动态共享缓冲允许它借用空闲空间。若改走图下方另一条路径，交换机要重选下一跳，接收端则要处理路径时延差。发送端仍需控制注入速率。

![Spectrum-X 端网协同，(a) SN5600 的前面板端口; (b) RoCE 自适应路由与速率反馈-NVIDIA [[30]](#ref-30) [[31]](#ref-31)](images/spectrum-hw.png){#fig-ibe-spectrumhw}

下半图采用 NVIDIA 另一个公开组合 [[31]](#ref-31)，用 BlueField-3 SuperNIC 说明逐包选路。假设 11 号包遇到排队，交换机把 12 号包送往另一条上联。接收 SuperNIC 要能处理先到的 12 号包，源端则结合反馈调整注入。这套分工有助于理解 Spectrum-X 的端网协同。上表 GB300 的计算网卡仍是 ConnectX-8。

同是 800 Gb/s 端口，提高交换芯片容量可以改变单台设备接入的链路数。Spectrum-6 SN6000 系列 [[32]](#ref-32) 中，风冷 SN6600 用 64 个 OSFP 笼位支持最多 128 个 800 Gb/s 端口，单向合计 102.4 Tb/s。若各用一半等速端口上下联，SN5600 和 SN6600 分别能提供 32 和 64 个下联。扩容时还得核对 Spine 侧能否接下新增的上联。

NVIDIA 的 Vera Rubin NVL72 参考架构 [[33]](#ref-33) [[34]](#ref-34) 又改变了端侧配置。每张 Rubin GPU 对应两颗 ConnectX-9 SuperNIC，经不同 OSFP 笼位分别以 800 Gb/s 接到两个 Spectrum-X 平面，单向合计 1.6 Tb/s。对照 GB300 的单颗网卡拆分方式，变化既在带宽，也在两条支路共享哪些器件。更多平面的连接方式可对照[厂商多平面示例](images/spectrum.webp) [[35]](#ref-35) 理解。

### Broadcom 与 Ethernet 交换机生态

给每个端口预留相同大小的缓冲，可能出现一个端口已经丢包、另一个端口的缓冲却一直空着的情况。把缓冲集中起来，突发流量就有机会借用其他端口暂时用不到的空间。@fig-ibe-arista (a) 是《Microprocessor Report》[[36]](#ref-36) 刊载的 Tomahawk 4 芯片框图。报文从左侧黄色 Port Block 进入，Ingress Pipeline 处理头部，中央的流量管理器分配共享缓冲，再经 Egress Pipeline 和目标端口发出。若到达速率长期高于出口速率，增加缓冲只能推迟反压或丢包。

![交换芯片与整机架构，(a) Tomahawk 4 的芯片结构; (b) 采用 Tomahawk 5 的 7060X6 叶交换机; (c) 7800R4 脊交换机 [[36]](#ref-36) [[37]](#ref-37) [[38]](#ref-38) [[39]](#ref-39)](images/tomahawk-arista.png){#fig-ibe-arista}

当一颗芯片就能接下全部链路时，转发和排队可以在这颗芯片内完成。端口分散到多块线卡后，入口还要知道远端出口何时能继续接收。Arista 的 Etherlink 公告 [[39]](#ref-39) 给出了图中两类整机的实现。7060X6 AI Leaf 使用 Tomahawk 5，7800R4 AI Spine 使用 Jericho3-AI。Tomahawk 5 [[40]](#ref-40) 单芯片容量为 51.2 Tb/s，可提供 64 个 800 Gb/s 端口，Tomahawk 6 [[41]](#ref-41) 提高到 102.4 Tb/s。上方的 Tomahawk 4 框图可以解释分组交换原理，端口块数量和流水线布局则随代际变化。

Broadcom 的分组交换方案 [[42]](#ref-42) 允许设备根据本地出口负载选择路径。要保持同一流的包序，可等两段突发之间的间隔超过路径时延差再换路。若一条长流持续不断，中途几乎没有这样的机会。另一种做法是把内部多路径分发和重组都交给交换设备。

Broadcom 把 Jericho3-AI 与 Ramon3 组织成 Scheduled Fabric。@fig-ibe-jericho 中左下角两个发送端都从 TOR0 进入网络，右下角两个接收端都连在 TOR3。红、蓝两种流量各自经过两个 Spine，颜色代表流的归属，沿途的小方块表示内部单元。

![Jericho 调度网络的多路径分发-Broadcom [[42]](#ref-42)](images/jericho.png){#fig-ibe-jericho width="76%"}

入口 Jericho3-AI 按目的出口维护 VOQ。目的侧按可排出的能力提供额度，获准发送的数据被切成 Cell，经多条 Ramon3 路径分发，再由出口重组为完整分组。入口需要存储等待授权的报文，出口要维护重组状态。外部网卡无须识别这些 Cell。

@fig-ibe-aristafabric 把范围缩到一台 7800R4 机框内。左侧线卡的 VOQ 对应不同出口，中间交换网板分担传输，右侧线卡恢复要发出的报文。左上角的 WAIT 与 SEND 表示入口的等待与放行，取决于远端出口能接收多少数据。两台盒式 Leaf 通过 Ethernet 接入这样的 Spine 时，机框内调度仍止于 Spine 边界，外面的两条上联是否发生哈希碰撞要单独检查。

![7800R4 的线卡、交换网板与分布式调度-Arista [[38]](#ref-38)](images/arista-fabric.png){#fig-ibe-aristafabric width="76%"}

### 华为 AI Fabric 与国产智算网络

一台 Leaf 能看到自己的出口排了多长的队，却很难仅凭这条队列判断另一个机柜接下来要往哪里发数据。如果调度系统知道哪些设备正在合作，就有机会在多条流相遇前分开它们。在采用 RoCEv2 的昇腾集群中，HCCL [[43]](#ref-43) 组织各 rank 间的数据交换，华为 AI Fabric [[44]](#ref-44) 通过控制器和网络设备协同调整路径。

@fig-ibe-ce (a) 是华为网络级负载均衡（NSLB）[[45]](#ref-45) 在 NPU 集群中的工作方式。底部的计算节点接入 Leaf，彩色路径经过上层交换机。左侧调度平台分配任务，交换机上报信息，顶部 iMaster NCE 根据通信关系算路并下发配置。具体信息来源因模式而异。例如面向昇腾的 NSLB-DP 可由交换机从数据面还原通信关系，无须依赖调度平台提供任务信息。

![AI 集群的负载均衡与交换，(a) NSLB 选择网络路径; (b) CloudEngine 16800 的跨线卡转发-华为 [[45]](#ref-45) [[46]](#ref-46)](images/ce-fabric.png){#fig-ibe-ce}

分图 (b) 画的是 CloudEngine 16800 [[46]](#ref-46) 内部的跨线卡路径。机框采用三级 Clos 正交架构，业务线卡通过正交连接器直接与交换网板相连。入口线卡按目标出口组织 VOQ，将报文拆成信元，分担到多个交换网板，再送往出口线卡。若出口 A 繁忙，面向出口 B 的队列仍有机会被服务。这里的网板选择只决定信元怎样穿过机框，它不能改变外部 Leaf 选了哪台 Spine。

如果两条流的终点本来就是同一个忙碌端口，NSLB 能调整的空间就有限。iLossless 方案 [[47]](#ref-47) 中的 AI ECN [[48]](#ref-48) 根据流量变化调整标记门限，影响端侧何时收到拥塞反馈。运维时把 Telemetry 采集的端口流量、队列、标记和暂停时间对齐到同一次通信，才能区分上联碰撞与接收端持续满载。

端口增多以后，先要判断新增链路能否由一颗芯片承接，还是需要跨线卡交换。@fig-ibe-cn (a) 中的 CloudEngine 9800 系列采用固定配置，以 CE9875-64EO [[49]](#ref-49) 为例，64 个 800GE 业务口集中在一台设备上。换成分图 (b) 中 CloudEngine 16800 系列的三种机框 [[50]](#ref-50)，业务线卡要经交换网板彼此通信，因而还须按实装线卡、交换网板及冗余配置核算容量。

![国产 AI 以太网交换设备，(a) 华为 CloudEngine 9800; (b) 华为 CloudEngine 16800; (c) 新华三 S9827; (d) 新华三 S9828; (e) 锐捷 RG-S9510; (f) 中兴 ZXR10 9900X [[46]](#ref-46) [[49]](#ref-49) [[51]](#ref-51) [[52]](#ref-52) [[53]](#ref-53) [[54]](#ref-54)](images/switch-lineup.png){#fig-ibe-cn}

分图 (c) 至 (f) 的设备还说明，端口数相同，扩容和验收方法也会不同。

| 设备 | 公开配置与能力 | 组网时要核对的问题 |
|---|---|---|
| 新华三 S9827、S9828 [[51]](#ref-51) [[52]](#ref-52) | S9827-64EO 支持 64 × 800GE 或 128 × 400GE，S9828-128EP 支持 128 × 800GE。系列资料列有无损队列和负载均衡能力 | 拆分后的上下联是否仍等速，动态调路需要哪些软件版本？ |
| 锐捷 RG-S9510-128OC2VS [[55]](#ref-55) | 4U 盒式设备，128 × 800GE，支持 PFC、ECN、多种负载均衡及 RoCE 遥测 | 在长流持续发送时能否改路，改路后端侧重传是否增加？ |
| 中兴 ZXR10 9900X [[54]](#ref-54) | 框式核心交换机系列，接口类型覆盖至 800GE，支持无损 RoCE 与 Telemetry | 实配线卡和交换网板能否支撑目标流量，单板失效后还剩多少容量？ |

光连接也要查完整料号。新华三明确标注共封装光学（CPO）的型号是 S9827-64EO-LC [[56]](#ref-56)，图中的 S9827-64EO 按其本身的产品资料标注。光引擎的位置见[6.10 光互联与光交换](../10-Optical/section.qmd)。整机品牌、交换 ASIC 来源和支持的调度协议是三个独立问题。没有对应型号和版本的证据，无法由国产整机推定芯片产地，也无法从厂商参与标准工作推定一台交换机支持全部特性。

### Ultra Ethernet 与全调度网络

如果一条长流等不到合适的换路间隔，逐包分流能更早利用空闲链路，代价是后发的包可能先到。要在不等待前一个包的情况下接收它，网卡得知道这段数据该写在哪里、前面还缺哪些字节。Ultra Ethernet Consortium（UEC）发布的规范 [[57]](#ref-57) 为此定义了相应的交付规则。@fig-ibe-uet 右侧将应用请求与逐包交付分开。以可靠无序交付为例，接收端按偏移放置已到数据、记录缺口，判定丢失后再补传。拥塞控制还要限制在途数据。

![UET 的子层与接口-UEC [[8]](#ref-8)](images/uet.png){#fig-ibe-uet width="81%"}

规范提供了一种表达顺序与可靠性要求的方式。实际部署要核对网卡、软件和交换设备支持的模式。MetaRoCE [[58]](#ref-58) 也探索独立定位写入数据，具体包格式和互通条件各有约束。

全调度以太网（GSE）[[59]](#ref-59) 则改变了交换网络内的调度范围。沿 @fig-ibe-gse 从下向上看，网卡先接边缘处理节点 GSP，GSP 经核心交换节点 GSF 互联，GSOS 负责全局配置与管理。吕勇介绍的实现 [[60]](#ref-60) 由源 GSP 向目的侧申请授权，出口拥塞时收紧相关队列的额度。调度按逻辑容器分担字节量，线上分组不一定要切成定长物理信元。

![GSE 的控制层、网络层与计算层-吕勇 [[60]](#ref-60)](images/gse.png){#fig-ibe-gse}

[]{#ibe-routing-lab}**实验二　多路径转发能释放多少交换容量？** 固定 32 个节点之间的 MoE 派发矩阵，比较 ECMP 与逐包分散（Spray）两种选路方式。先看四条等价路径中最忙的一条，再看它的传输时间能否降到端点接入下界以下。

固定 32 个节点，每节点一个专家并行 rank，四个节点接一台 Leaf，每台 Leaf 各有一条链路通往四台 Spine 中的每一台。全部链路全双工，单向均为 400 Gb/s。在 LLMSys-500B-A40 的一层里，每个节点处理 32 个 token，256 个路由专家每节点放 8 个，共享专家在本地执行。

固定每个 token 的 16 个选择都要跨节点。为每个 token 生成同一组随机分数，排除两种放置中任一会命中本机的专家。先从 E0 到 E7 优先选入至多 $h$ 个合格专家，再从其余合格专家中按分数补足。$h=0$ 时没有额外偏好。这样，两种放置的专家选择与总字节数保持一致。

记节点 $i$ 的第 $t$ 个 token 选中的专家集合为 $A_{it}$，专家 $e$ 所在节点为 $g(e)$。每份激活值宽 $d=6{,}144$，每元素 $b=2$ B。按每个专家各发一份、同一目标节点上的多份输入不去重的实现，Dispatch 流量矩阵为

$$
D_{ij}=db\sum_{t=1}^{32}\sum_{e\in A_{it}}\mathbf{1}\{g(e)=j\}.
$$

一份激活值占 12 KB，单阶段合计 $32\times32\times16\times12$ KB，即 192 MB。若每个专家返回同宽的结果，Combine 矩阵就是 $D^\mathsf{T}$。以下代码把一个节点对的字节数累加到行主序矩阵里，交换索引就能重放返回方向。

```javascript
function addToken(matrix, src, chosen, stripe, combine) {
  for (const e of chosen) {
    const dst = stripe ? e % 32 : Math.floor(e / 8);
    const index = combine ? 32 * dst + src : 32 * src + dst;
    matrix[index] += 6144 * 2;
  }
}
```

同一台 Leaf 内的消息只占用源、目的接入链路。跨 Leaf 的每条流再经过一条上联和一条下联。以下四种策略只改变跨 Leaf 的部分，所有流同时开始。

- **ECMP** 对每个有向节点对做一次哈希，整条流经过同一台 Spine。
- **4 QP** 采用前面 Meta 实测中的拆分思路，按 4 KB 单元尽量均分成四份，各自哈希。不同份仍可能选中相同路径。
- **Adaptive** 按流量从大到小处理，为整条流选择两段交换链路中较忙一段的累计分配量最小的路径。这里已知整批流量，模拟的是理想化的负载感知分配。
- **Spray** 把同一条流的 4 KB 单元轮转分给四条路径。这个粒度用来研究细粒度分流，不对应某款设备的内部 Cell 大小。

先不决定队列如何服务。若链路 $\ell$ 上通过的字节数为 $L_\ell$，单向容量为 $C_\ell$，任何调度都要满足

$$
\begin{aligned}
T_{\mathrm{tx}}&=\max_i\frac{\sum_j D_{ij}}{C_i^{\mathrm{tx}}},\\
T_{\mathrm{rx}}&=\max_j\frac{\sum_i D_{ij}}{C_j^{\mathrm{rx}}},\\
T_{\mathrm{net}}&=\max_{\ell\in\mathrm{fabric}}\frac{L_\ell}{C_\ell},\\
T_{\min}&=\max(T_{\mathrm{tx}},T_{\mathrm{rx}},T_{\mathrm{net}}).
\end{aligned}
$$

阶段完成时间至少为 $T_{\min}$。前两项的最大值构成接入下界，第三项是给定分配后的交换层下界。

实验进一步按 1 μs 步长推进流体模型。每条节点对流的初始权重为 1，各路径按分到的字节比例拆分权重。在每条链路上按活跃子流权重分配容量，子流取沿途最小的份额作为速率。步内完成的子流按剩余字节插值计时，释放的份额下一步再分。跨多条路径的流在最后一份到齐后，另加可调的重组时间，默认 2 μs。模型忽略传播、报头、丢包和真实交换机的队列调度，适合比较分配结果和下界。

<iframe src="labs/routing.html" title="实验二　MoE 专家放置、流量矩阵与多路径传输" width="100%" height="2180" style="border:0"></iframe>

[独立操作 MoE 多路径实验](labs/routing.html)。先看默认的连续放置、种子 68、Dispatch 和 $h=0$。此时 ECMP 最忙的交换链路需要 153.85 μs，超过了 132.71 μs 的接入下界。换成 Spray，最忙交换链路的时间降到 116.16 μs，阶段完成时间从 155.53 μs 缩短到 137.81 μs。交换层节省的时间只有一部分传到了阶段末尾，因为此时已经要等接入端口了。

把 $h$ 调到 4，观察 N1 的第一个 token。它优先选中了 E4、E2、E0 和 E7，四份激活值都发往 N0。矩阵第 0 列出现一条深色竖带。N0 共收 48,758,784 B，即使一直满速接收，也需要 $48{,}758{,}784/50{,}000\approx975.18$ μs。ECMP 和 Spray 分别耗时 979.76 和 977.18 μs。把阶段切换到 Combine，竖带变为横带，同一个端口开始受发送带宽约束。

现在切回 Dispatch，保持 $h=4$，只把专家放置改成轮转。刚才的四个专家分布到了 N4、N2、N0 和 N7，接入下界降到 218.24 μs，Spray 的完成时间降到 221.59 μs。两次都搬运 192 MB，区别在于最忙的目标端口分到了多少字节。实际迁移专家还要核算权重搬迁、专家计算负载和跨机流量变化。

P99 统计同一阶段所有非空节点对的流完成时间（FCT）。默认 992 条流，升序第 983 条为 P99。$h=0$ 时 ECMP 的 P99 为 150.61 μs，仍早于阶段结束。按[复算说明](labs/README.md)切换种子 63 至 73，Spray 相对 ECMP 的阶段加速比在 1.08 到 1.30 之间。24 个工作点将模拟步长缩至 0.25 μs 后，阶段时间最大相对变化约 1.01%。这些差异只能用于分析合成流量，不宜给产品排名。

## AI 网络性能与工程选型

选型时，先从作业允许的通信时间反推带宽，再沿数据路径确认哪些端口可以并行，最后用真实负载测量整批数据的完成时间。

假设一台 Prefill 服务器要在 25 ms 内把一份 KV Cache 交给 Decode 服务器。可以给两端各配一条 800 Gb/s 链路，也可以保留两条 400 Gb/s 链路。两套方案的标称带宽相同，什么条件下值得换网卡？

**先从交付期限反推带宽。** 沿用实验一，32,768 个 token 对应 32 块数据，每块 57 MB，合计 1,912,602,624 B。从发送端提交数据开始，直到接收端可以使用全部数据，留给这次交接的时间只有 0.025 s。所需的最低有效带宽为

$$
\begin{aligned}
B_{\mathrm{req}}&=\frac{1{,}912{,}602{,}624}{0.025\times10^9}\\
&\approx 76.50\ \mathrm{GB/s}.
\end{aligned}
$$

一条 400 Gb/s 链路的单向带宽上限是 50 GB/s，单靠调整选路无法达标。换成一条 800 Gb/s 链路，按实验一的 RoCEv2 参数，逐块发送需要 20.63 ms，留给额外排队、同步等开销的时间还有 4.37 ms。保留两条 400 Gb/s 链路时，先要确认两端能否同时用上它们。

**两条链路能否同时传输？** @fig-ibe-budget 上方用 ConnectX-8 和 SN5600 展示端口所在的网卡与交换机。沿中间的蓝、绿两条路径看，发送端的两张网卡分别接入 Leaf A，经不同的 Spine 到达 Leaf B，最后从两个端口交给接收端。若两条路径在 Leaf B 汇入同一个 400 Gb/s 端口，前面增加多少条上联都无法满足这次交接。

![双路接入的端口预算，(a) ConnectX-8 网卡; (b) SN5600 交换机; (c) 两条并行的 400 Gb/s 路径; (d) KV 块传输时间与交付期限-NVIDIA [[12]](#ref-12) [[30]](#ref-30)](images/port-budget.png){#fig-ibe-budget}

即使两条路径都有足够的带宽，交接也要等较慢的一路。假设数据已按块放在对应 GPU 上，收发两端都能并行读写，两路同时启动。每条 400 Gb/s 链路传一块需要 1.28648 ms。设两路分别承担 $k_0$ 和 $k_1$ 块，$k_0+k_1=32$，则完成时间约为

$$
T_{\mathrm{KV}}=\max(k_0,k_1)\times1.28648\ \mathrm{ms}.
$$

图下方的橙色虚线标出了 25 ms 的期限。两路各发 16 块，20.58 ms 就能完成。若一路分到 20 块，另一路只分到 12 块，后者在 15.44 ms 已经空闲，前者的最后一块却要到 25.73 ms 才能送完。按这个模型，每路最多能发 19 块，且第 19 块发完只剩 0.56 ms。

**如果两端已经能均分数据，现有双路就值得保留。** 它与单路 800 Gb/s 的估算时间只差约 0.05 ms。若数据集中在一张 GPU 上，分发、同步和排队合计超过 4.42 ms，均分后的双路也会超时。此时应优先测试能直接读取这张 GPU 显存的单路 800 Gb/s 网卡。

**按瓶颈所在的位置选择设备。** 先固定 GPU 与网卡的 PCIe 亲和性，核对 NCCL 的显存直达配置 [[61]](#ref-61)，分别测单路和双路。若同时启用两张网卡后，发送带宽仍停在单路水平，先看两张卡各自读了多少数据、是否共用受限的 PCIe 上行链路。若两张卡都在发，只有一条 Leaf 上联持续排队，就要看交换机怎样分配流量。

在 Quantum 网络里，可以从目的 LID 对应的候选出口查起，结合各 VL 的信用等待和端口利用率判断有没有可用的替代路径。在 RoCEv2 网络里，先检查大流是否哈希到同一出口。若考虑启用 Spectrum-X 逐包选路，就用同一组流量复测上联负载与接收端完成时间。若换成框式 Spine，还要沿入口线卡的 VOQ、交换网板和出口线卡检查积压发生在哪里。

实验二里，均匀选路有机会消除部分上联冲突。若最忙上联的传输时间已经低于接收端下界，继续增加 Spine 就很难让这一轮更早结束。

**用作业完成时间验收。** 比较两套网络时，固定数据量、传输方向和计时边界。设 $D_{\mathrm{payload}}$ 是交付给应用的有效字节数，$B_{\mathrm{line}}$ 是参与发送的端口单向标称带宽之和。两种带宽采用相同单位时，有

$$
\begin{aligned}
B_{\mathrm{eff}}&=\frac{D_{\mathrm{payload}}}{T_{\mathrm{completion}}},\\
\eta_{\mathrm{network}}&=\frac{B_{\mathrm{eff}}}{B_{\mathrm{line}}}.
\end{aligned}
$$

实验一的单路效率为 $46.46/50\approx92.9\%$。实验二默认 ECMP 配置有 32 个发送端口，聚合效率为 $1{,}294/1{,}600\approx80.9\%$。同一份数据经过多跳，在应用侧只计一次。检查单条链路时，另用该链路的字节增量 $L_\ell$ 和容量 $C_\ell$ 计算利用率 $u_\ell=L_\ell/(C_\ell T_{\mathrm{completion}})$。

训练时固定全局工作量，设备数从 $p$ 增至 $q$，强扩展效率为 $\eta_{\mathrm{scale}}=pT_p/(qT_q)$。每步耗时分别为 $T_p$ 和 $T_q$。设备翻倍、每步时间从 100 ms 降到 60 ms，效率为 83.3%。要解释比理想值多出的 10 ms，可以把最后一份数据到达的时刻与下一段计算开始的时刻对齐，再排查小批量计算效率和专家负载差异。

推理时，用开头的 25 ms 预算验收。在正常负载、混部和单链路故障下，分别记录交接时延的 P99、超时比例和首 token 延迟。双路方案失去一条接入链路后，即使服务能继续运行，剩下的 400 Gb/s 也无法按时交付这份 KV Cache。若故障期间仍须满足同一期限，就得为接管流量的路径预留足够带宽。

通过验收后，再把主机、网络设备、光模块、布线、供电和运维折算到相同服务周期。设集群每小时成本为 $C_h$，满足服务目标的吞吐为 $G$ token/s，每百万合格 token 的成本为 $10^6 C_h/(3600G)$。若升级使整套集群每小时成本增加 5%，合格吞吐就要提高超过 5%，这笔投入才能降低单位成本。

## 总结与思考

开篇那条空闲的上联，只有满足几个条件，才能帮忙分担流量。空闲链路要能到达目的地，转发规则要允许选择它，接收端还得能处理换路带来的时延差。若队首的包被阻塞，后面的包甚至可能没有机会申请空闲出口。给不同出口分别排队可以解除这层牵连。若所有包最终都要经过同一个满载的接收端口，换路就只能改变它们在哪里等。

实验一里，32 块数据用不满 72 张网卡。实验二里，同样的激活量换一种选路方式，就能改变最忙上联的负载。还有一种等待发生在路径已经选定之后。出口开始积压，到源网卡真正减速，其间又有多少数据进入队列？[6.9 节](../09-RDMANIC/section.qmd#rdma-congestion)将沿反馈路径计算这段等待。

## 参考与引用

1. []{#ref-1}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，NVIDIA NVL72 AI Factory
2. []{#ref-2}**参考架构** NVIDIA，[NVIDIA DGX SuperPOD: Next Generation Scalable Infrastructure for AI Factories](https://docs.nvidia.com/pdf/dgx-spod-gb300-ra.pdf)，Reference Architecture Featuring NVIDIA DGX GB300 Systems
3. []{#ref-3}**参考架构** NVIDIA，[Network Logical Architecture](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/network-logical-architecture)，NVIDIA NVL72 AI Factory
4. []{#ref-4}**参考架构** NVIDIA，[Networking Physical Topologies](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/networking-physical-topologies)，NVIDIA NVL72 AI Factory
5. []{#ref-5}**开发手册** NVIDIA，[RDMA Aware Networks Programming User Manual](https://docs.nvidia.com/rdma-aware-networks-programming-user-manual-1-7.pdf)，1.7
6. []{#ref-6}**开发文档** NVIDIA，[1. Overview](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)，GPUDirect RDMA 13.5
7. []{#ref-7}**部署指南** Demartek 与 IBTA，[Demartek RoCE Deployment Guide](https://www.roceinitiative.org/wp-content/uploads/2017/01/Demartek_IBTA_RoCE_Deployment_Guide_2017-01.pdf)，2017
8. []{#ref-8}**规范** Ultra Ethernet Consortium，[Ultra Ethernet™ Specification v1.1](https://ultraethernet.org/wp-content/uploads/sites/20/2026/10/UE-Specification-1.1.pdf)，2026
9. []{#ref-9}**开发文档** NVIDIA，[Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，NCCL 2.32.3
10. []{#ref-10}**硬件文档** NVIDIA，[Networking Hardware](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/networking-hardware)，NVIDIA NVL72 AI Factory
11. []{#ref-11}**技术文档** NVIDIA，[NVIDIA Quantum-X800 (XDR) Clusters](https://networking-docs.nvidia.com/nvidia-quantum-x800-xdr-clusters)
12. []{#ref-12}**产品资料** NVIDIA，[NVIDIA Quantum-X800 InfiniBand Platform](https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/)
13. []{#ref-13}**白皮书** Mellanox Technologies，[Introduction to InfiniBand™](https://network.nvidia.com/pdf/whitepapers/IB_Intro_WP_190.pdf)，2003WP，Rev 1.90
14. []{#ref-14}**技术文档** NVIDIA，[Subnet Manager](https://networking-docs.nvidia.com/mlnxosum/3112006/subnet-manager)，MLNX-OS 3.11.2006
15. []{#ref-15}**技术文档** NVIDIA，[InfiniBand QoS](https://networking-docs.nvidia.com/doca/archive/2-9-4/infiniband-qos)，DOCA 2.9.4
16. []{#ref-16}**白皮书** Crupnicoff、Das、Zahavi，[Deploying Quality of Service and Congestion Control in InfiniBand-based Data Center Networks](https://network.nvidia.com/files/related-docs/whitepapers/deploying_qos_wp_10_19_2005.pdf)，Mellanox，2379，Rev 1.0
17. []{#ref-17}**技术文档** NVIDIA，[NVIDIA Scalable Hierarchical Aggregation and Reduction Protocol (SHARP) Rev 3.5.0](https://networking-docs.nvidia.com/sharpum/350)
18. []{#ref-18}**技术文档** NVIDIA，[RDMA over Converged Ethernet](https://docs.nvidia.com/doca/sdk/rdma-over-converged-ethernet.pdf)，DOCA SDK
19. []{#ref-19}**源码** Linux，[include/rdma/ib_pack.h](https://codebrowser.dev/linux/linux/include/rdma/ib_pack.h.html)，v6.19-rc8-185-g2687c848e578
20. []{#ref-20}**源码** Linux，[drivers/infiniband/sw/rxe/rxe_opcode.c](https://codebrowser.dev/linux/linux/drivers/infiniband/sw/rxe/rxe_opcode.c.html)，v6.19-rc8-185-g2687c848e578
21. []{#ref-21}**源码** Linux，[drivers/infiniband/sw/rxe/rxe_hdr.h](https://codebrowser.dev/linux/linux/drivers/infiniband/sw/rxe/rxe_hdr.h.html)，v6.19-rc8-185-g2687c848e578
22. []{#ref-22}**白皮书** Cisco，[Cisco Nexus 9500 Cloud Scale Line Cards and Fabric Modules](https://www.cisco.com/c/en/us/products/collateral/switches/nexus-9000-series-switches/white-paper-c11-737199.pdf)，图 22、图 23，2025
23. []{#ref-23}**技术文档** Cisco，[Configuring Switching Modes](https://www.cisco.com/c/en/us/td/docs/dcn/nx-os/nexus9000/102x/configuration/layer-2-switching/cisco-nexus-9000-nx-os-layer-2-switching-configuration-guide-102x/m-configuring-switching-modes.pdf)，Nexus 9000 NX-OS 10.2(x)
24. []{#ref-24}**论文** Nick McKeown，[The iSLIP Scheduling Algorithm for Input-Queued Switches](https://yuba.stanford.edu/~nickm/papers/ToN_April_99.pdf)，IEEE/ACM Transactions on Networking，1999
25. []{#ref-25}**技术文档** NVIDIA，[Equal Cost Multipath Load Sharing - Hardware ECMP](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-44/Layer-3/Routing/Equal-Cost-Multipath-Load-Sharing-Hardware-ECMP/)，Cumulus Linux 4.4
26. []{#ref-26}**论文** Zhu 等，[Congestion Control for Large-Scale RDMA Deployments](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/lossless.pdf)，ACM SIGCOMM，2015
27. []{#ref-27}**技术文档** NVIDIA，[RDMA over Converged Ethernet - RoCE](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/)，Cumulus Linux 5.19
28. []{#ref-28}**论文** Gangidi 等，[RDMA over Ethernet for Distributed AI Training at Meta Scale](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf)，ACM SIGCOMM，2024
29. []{#ref-29}**工程文章** Lee、Gangidi、Oldham，[Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，Meta，2024
30. []{#ref-30}**硬件手册** NVIDIA，[NVIDIA Spectrum-4 SN5000 2U Switch Systems Hardware User Manual](https://networking-docs.nvidia.com/sn5000hw/introduction)，Introduction
31. []{#ref-31}**技术文章** Schultz，[Optimize Large-Scale AI Workloads with NVIDIA Spectrum-X](https://developer.nvidia.com/blog/optimize-large-scale-ai-workloads-with-nvidia-spectrum-x/)，NVIDIA，2024
32. []{#ref-32}**硬件手册** NVIDIA，[NVIDIA Spectrum-6 SN6000 Switch Systems Hardware User Manual](https://networking-docs.nvidia.com/sn6000hw/introduction)，Introduction
33. []{#ref-33}**参考架构** NVIDIA，[Networking Physical Topologies](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/networking-physical-topologies)，NVIDIA Vera Rubin NVL72 AI Factory
34. []{#ref-34}**硬件文档** NVIDIA，[Networking Hardware](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/networking-hardware)，NVIDIA Vera Rubin NVL72 AI Factory
35. []{#ref-35}**技术文章** Schultz，[Giga-Scale AI and the Ethernet Evolution: How Spectrum-X Ethernet Rewrites the Rules](https://developer.nvidia.com/blog/giga-scale-ai-ethernet-evolution-spectrum-x-ethernet-rewrites-rules/)，NVIDIA，2026
36. []{#ref-36}**技术报告** Bob Wheeler，[Tomahawk 4 Switch First to 25.6Tbps: Broadcom Doubles 400Gbps Ports With Unprecedented 512 Serdes](https://docs.broadcom.com/doc/12398014)，Microprocessor Report，2019
37. []{#ref-37}**硬件手册** Arista Networks，[Quick Start Guide: 7060X6 Series Data Center Switches](https://www.arista.com/assets/data/pdf/qsg/qsg-books/QS_7060X6.pdf)，DOC-07163-02，2026
38. []{#ref-38}**产品数据表** Arista Networks，[7800R4 Series AI Spine Switch](https://www.arista.com/assets/data/pdf/Datasheets/7800R4-Series-AI-Spine-Datasheet.pdf)，2025
39. []{#ref-39}**产品公告** Arista Networks，[Arista Unveils Etherlink AI Networking Platforms](https://www.arista.com/en/company/news/press-release/19493-pr-20240605)，2024
40. []{#ref-40}**芯片资料** Broadcom，[BCM78900 | 51.2 Tb/s StrataXGS® Tomahawk® 5 Ethernet Switch Series](https://www.broadcom.com/products/ethernet-connectivity/switching/strataxgs/bcm78900-series)
41. []{#ref-41}**产品公告** Broadcom，[Broadcom Ships Tomahawk 6: World’s First 102.4 Tbps Switch](https://www.broadcom.com/company/news/product-releases/63146)，2025
42. []{#ref-42}**白皮书** Broadcom，[Unleashing the Power of AI/ML: Why Ethernet Reigns Supreme over InfiniBand for Large-Scale Networks](https://docs.broadcom.com/doc/Unleashing-the-Power-of-AI-ML)，AI-ML-Ethernet-WP100，2023
43. []{#ref-43}**开发文档** 华为，[HCCL概述](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/hccl/hcclug/hcclug_000001.html)，CANN 8.0.RC2
44. []{#ref-44}**解决方案** 华为，[数据中心网络](https://e.huawei.com/cn/solutions/enterprise-network/data-center-network)，星河 AI Fabric 2.0
45. []{#ref-45}**技术文档** 华为，[什么是NSLB？为什么需要NSLB？](https://info.support.huawei.com/info-finder/encyclopedia/zh/NSLB.html)
46. []{#ref-46}**产品手册** 华为，[华为 CloudEngine 16800 数据中心交换机详版彩页](https://e.huawei.com/marketingcloud/pep/asset/20000001/Material/febdebe3cd4b4707ac45a8c99562e4c5/M3T1A590N1170050243418284097/%E5%8D%8E%E4%B8%BACloudEngine%2016800%E7%B3%BB%E5%88%97%E6%95%B0%E6%8D%AE%E4%B8%AD%E5%BF%83%E4%BA%A4%E6%8D%A2%E6%9C%BA%E8%AF%A6%E7%89%88%E5%BD%A9%E9%A1%B5.pdf)，2025
47. []{#ref-47}**解决方案** 华为，[智能无损高性能计算网络解决方案](https://e.huawei.com/cn/solutions/enterprise-network/data-center-network/hpc)
48. []{#ref-48}**技术文档** 华为，[What Is an Intelligent Lossless Network?](https://info.support.huawei.com/info-finder/encyclopedia/en/detail?action=queryEntityDetail&keyword=Intelligent+Lossless+Network)
49. []{#ref-49}**产品资料** 华为，[CloudEngine 9800数据中心交换机](https://e.huawei.com/cn/products/switches/data-center-switches/ce9800)
50. []{#ref-50}**产品资料** 华为，[CloudEngine 16800数据中心交换机](https://e.huawei.com/cn/products/switches/data-center-switches/ce16800)
51. []{#ref-51}**产品资料** 新华三，[H3C S9827系列数据中心交换机](https://www.h3c.com/cn/Products_And_Solution/InterConnect/Products/Switches/Products/Data_Center_Switch/Aggregation_Switch/S9800/S9827/)
52. []{#ref-52}**产品资料** 新华三，[H3C S9828系列数据中心交换机](https://www.h3c.com/cn/Products_And_Solution/InterConnect/Products/Switches/Products/Data_Center_Switch/Aggregation_Switch/S9800/S9828/)
53. []{#ref-53}**产品公告** 锐捷网络，[锐捷网络推出128口800G交换机：让AIDC算力集群建设更省心！](https://www.ruijie.com.cn/jszl/929768/)，2025
54. []{#ref-54}**产品资料** 中兴通讯，[ZXR10 9900X系列核心交换机](https://www.zte.com.cn/china/product_index/ip_network/item03/zxr10-9900x/zxr10_9900x.html)
55. []{#ref-55}**产品资料** 锐捷网络，[RG-S9510-128OC2VS](https://www.ruijie.com.cn/cp/jh-shjzhx-sjzxhx/rg-s9510-128oc2vs/)
56. []{#ref-56}**产品图册** 新华三，[交换机](https://www.h3c.com/cn/Service/Document_Software/Document_Center/Home/3D/Switches/?id=switches)，S9827-64EO-LC
57. []{#ref-57}**规范公告** Ultra Ethernet Consortium，[Ultra Ethernet Consortium Releases Specification 1.1, Advancing AI and HPC Networking](https://ultraethernet.org/ultra-ethernet-consortium-releases-specification-1-1-advancing-ai-and-hpc-networking/)，2026
58. []{#ref-58}**工程文章** Srinivasan 等，[MetaRoCE: A New RDMA Transport Built for AI-Scale Ethernet](https://engineering.fb.com/2026/08/24/networking-traffic/metaroce-rdma-transport-ai-ethernet/)，Meta，2026
59. []{#ref-59}**标准发布资料** 锐捷网络，[GSE-中国首个商用智算中心网络标准发布](https://www.ruijie.com.cn/gy/xw-gs/94069/)，2024
60. []{#ref-60}**技术文章** 吕勇，[GSE关键技术及产品实现](https://www.zte.com.cn/content/dam/zte-site/res-www-zte-com-cn/mediares/magazine/publication/tech_cn/pdf/202504.pdf#page=29)，《中兴通讯技术（简讯）》，2025 年第 4 期
61. []{#ref-61}**开发文档** NVIDIA，[Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)，NCCL 2.32.3
