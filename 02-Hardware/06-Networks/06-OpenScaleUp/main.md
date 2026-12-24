<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.6 新型 Scale-Up 互联架构

当一张加速卡的显存装不下模型的全部权重时，可以把权重分散到多张卡上。这样做解决了容量问题，也带来了新的挑战。计算所需的数据，可能就在另一张卡上。

假设加速器 A 正准备做一次矩阵乘法，还差一块 4 KB 的权重，恰好存在加速器 B 的显存里。A 怎样才能尽快读到这块权重？如果十几颗加速器同时向 B 读取数据，又会在哪里排队？

Scale-Up 互联通过高速链路把多颗加速器连成一个计算域。设计这样的系统，既要缩短**一次访问的等待时间**，也要让**多颗加速器能同时高效地交换数据**。

## 从专用互联到开放互联

先看这 4 KB 权重走过的路。@fig-su-path 中的 XPU 是各类加速器的统称。左边的 A 发出请求，右边的 B 保存权重，两者通过下方的交换芯片相连。

![一笔远端读经过的端点、链路和交换芯片。端口名称按请求方向标注，回程交换入口与出口。图中方框表示逻辑功能](images/remote-read.png){#fig-su-path width=83%}

**去程送的是请求。** A 的计算核心给出要读的地址和长度，片上网络（NoC）把请求送到互联控制器。控制器记下这笔请求，再把它发给交换芯片。交换芯片选出通往 B 的端口，将请求转发过去。此时，4 KB 权重还在 B 的显存里。

**回程送的是数据。** B 的控制器接到请求，从本地内存系统取出权重，经交换芯片送回 A。如果多颗加速器都在读 B 的显存，而返回的数据要共用 B 的一个发送端口，来不及发出的数据就得排队。

在 NVIDIA 的 NVLink 和 NVSwitch [[1]](#ref-1) 系统中，加速器和交换芯片由同一家厂商配套设计。如果两者来自不同厂商，怎样才能协同工作？开放互联规范把双方需要遵守的规则写清楚，包括怎样表示读请求、交换芯片根据什么选择出口，以及怎样把返回的数据与原来的请求对应起来。

@fig-su-routes 中的四条技术路线，正是从这些问题的不同侧面入手。UALink [[2]](#ref-2) 规定加速器和交换机怎样传递读写请求与响应。Scale-Up Ethernet 通过 SUE [[3]](#ref-3) 等端点技术，让以太网承载芯片间的访问。灵衢 UnifiedBus（UB）[[4]](#ref-4) 进一步把计算、内存和 I/O 设备纳入同一套资源管理体系。全向智感互联 OISA [[5]](#ref-5) 则为不同厂商的加速器定义共同的通信接口。

![四条互联路线及其设计对象。上排分别从加速器事务和以太网入手，下排分别扩展资源组织与异构接入能力](images/routes.png){#fig-su-routes width=94%}

这些选择可以组合。例如，两颗加速器可以按同一套规则表达读写请求，再借助以太网传送。比较不同方案时，先看它们怎样完成同一次 4 KB 远端读，再把范围扩大到混合专家模型（MoE）的一层计算，看看许多加速器同时交换数据时，等待发生在哪里。

## UALink 开放加速器互联

给 A 和 B 装上 UALink 控制器后，A 需要发出几笔请求才能取回这 4 KB 权重？答案还取决于这块权重的起始地址。

### UALink 协议与控制器架构

UALink 200G 1.0 规范第 2 章 [[2]](#ref-2) 限定单笔 Read 最多 256 B，且不能跨过 256 B 边界。按 1 KB = 1024 B 换算，4 KB 就是 4096 B。若起始地址落在 256 B 边界上，A 需要发出 $4096/256=16$ 笔读请求。若每次都等上一笔的数据回来再发下一笔，就得依次等完 16 次往返。

为了让多笔请求同时在路上，A 的控制器给每笔尚未完成的读分配一个编号，称为**请求标签（ReqTag）**。响应带回这个编号，A 就知道数据属于哪笔读。只要有 16 个可用标签，且下游能接收，A 就有机会在第一笔数据回来前发完全部请求。

现在把起点后移 64 B。首笔只能取 192 B，中间 15 笔各取 256 B，末笔再取 64 B，共 17 笔。如果控制器只有 16 个标签，末笔就得等某一笔读完成、归还标签后才能发出。哪怕链路完全空闲，张量切片的起始位置也可能引入一次等待。

把这两种情况写成一个式子。设起始地址相对边界的偏移为 $\delta$，长度为 $L$，按边界尽量取满，所覆盖的区间数为

$$
N_{\mathrm{read}}=\left\lceil\frac{\delta+L}{256\ \mathrm B}\right\rceil,
\qquad 0\leq \delta<256\ \mathrm B.
$$

速率和事务规则可以分开演进。联盟的规范目录 [[6]](#ref-6) 把 Common 2.0 中的网络内计算与 128G DL/PL 1.0、200G DL/PL 2.0 分开。前者影响交换设备理解的操作，后两份规范分别约束数据链路层和物理层。Chiplet 1.01 把接口、流控和管理延伸到符合 UCIe 3.0 的封装内集成，Manageability 1.0 则引入集中控制与管理接口。选一颗 200G PHY 并不能据此判定交换机支持哪种归约，或者运维软件能否配置计算域。

**地址如何穿过两个系统？** 跨操作系统域时，A 上有效的指针拿到 B 上未必指向相同位置。@fig-ua-address 中，源端 Accelerator MMU 将虚拟地址变成网络物理地址（NPA），中间的交换机把请求送到 B，B 的 Link MMU 再把 NPA 映射成本域的系统物理地址（SPA）。这是联盟给出的分区寻址示例 [[7]](#ref-7)，采用全局平坦地址空间时，映射路径可以更短。

![跨域读的两次地址转换。源端和目的端各自持有本域映射，交换网络连接两端。UALink Consortium，图 5 [[7]](#ref-7)](images/ualink-address.png){#fig-ua-address width=100%}

在 @fig-ua-stack 上方找到 A 的 UPLI Originator 和 B 的 UPLI Completer。发起端沿请求通道交出地址、长度、源和目的标识及 ReqTag，完成端沿读响应通道返回状态与数据。这个分离式接口允许请求 1 在请求 0 返回前就出发。A 按端口和标签查表，哪怕后发的读先完成，也能找到正确的写回位置。

![UALink 两端的协议接口、事务层、数据链路层与物理层。两侧均可发起和完成事务。UALink Consortium，图 6 [[7]](#ref-7)](images/ualink-stack.png){#fig-ua-stack width=100%}

UPLI 每拍最多传 64 B，一笔 256 B 读可以有四拍响应数据。规范第 2.7.4.2 节 [[2]](#ref-2) 要求同一端口的请求标签保持唯一，最后一拍返回前不得复用。B 处理 Read 时还要参与目的加速器本地的一致性协议。这解释了一个容易混淆的边界。B 必须返回本地一致的值，A 和 B 的全部缓存之间是否自动维持一致，仍须看系统提供的保证。

再往下，事务层（TL）用信用量管理接收空间，将控制和数据装进 64 B 的 TL Flit。联盟技术讲座第 13、14 页 [[8]](#ref-8) 把它画成两个 32 B 半块。数据链路层（DL）重新组织为 640 B 的传输单元，其中 3 B 头、5 B 段头和 4 B CRC 留出 628 B，$628/640=98.125\%$。这里的 628 B 仍含上层控制信息。物理层还有 FEC 编码，不能把这个比例直接乘到应用数据上。图底部复用改进的以太网 PCS 和 SerDes，线上传送的仍是 UALink 自己的链路单元。

### UALink 交换架构与超节点拓扑

在 A 和 B 之间接入一颗交换芯片，原来的一条链路就分成了两段。沿 @fig-ua-switch 的绿色箭头，从左上角的 A 出发，依次经过 UPLI、TL、DL 和物理层（PHY）。入口 PHY 接收信号，DL 负责本跳的校验和重放，TL 解析事务，将转发所需的信息交给交换核心。对 A 发出的这笔请求，交换机入口扮演 UPLI Completer，出口则扮演 UPLI Originator。

![原生 UALink 读事务的逻辑路径。绿色表示请求，蓝色表示携带数据的响应。下方分别标出发起端与每跳发送端回收状态的条件。依据 UALink 200G 1.0 第 2.3、2.7.4.2 和 6.6 节 [[2]](#ref-2)](images/ualink-switch.png){#fig-ua-switch width=100%}

交换核心选出通往 B 的端口，出口按下一跳的信用量调度，由 TL 和 DL 重新封装。B 经 PHY、DL、TL、UPLI 把请求交给本地 NoC，缓存未命中时再访问 HBM。沿蓝色箭头折返，B 的 Completer 发出读响应，交换机 B 侧的 Originator 接收，交换核心把响应送回 A 侧的 Completer，最终由 A 的 Originator 收齐数据。

**收到第一跳的 ACK，能归还标签吗？** 先看第一跳，A 的 DL 收到本跳 ACK，就能从 TxReplay 缓冲区移除该确认序号所覆盖的重放副本。此时请求可能还在等交换机的出口。再看 A 的 UPLI，一笔 256 B 读即使已收到三拍 64 B 数据，也要等第四拍到齐才能复用这笔读的 ReqTag。开头那 4 KB 若拆成 16 笔独立读，标签就可以逐笔归还。回程的两段链路也各自确认，各自回收重放副本。

[UALink 200G 1.0 第 91 页图 3‑7、3‑8](https://ualinkconsortium.org/wp-content/uploads/2025/12/UALink200_Specification_v1.0_Evaluation_Copy-v2.pdf#page=91) [[2]](#ref-2) 画的是 A 与交换机之间整条链路失效的情形。两侧 PHY 通知各自的 TL。A 的 TL 对所有端口进入 Drop Mode，交换机的 TL 仅对故障端口进入该状态，以免牵连未使用该链路的虚拟 Pod。按第 3.1.4.3 节，受影响应用要终止并从检查点恢复。逐跳重放能处理的单次误码，恢复范围要小得多。

**把交换端口放回机柜。** UALink 200G 1.0 给出的每 lane 200 Gb/s 和每 Pod 最多 1,024 颗加速器 [[6]](#ref-6)，分别描述链路速率和协议规模。多平面连接 [[9]](#ref-9) 还要求每个平面有足够的端口接入同一组成员。AMD Helios [[10]](#ref-10) 给出了一个具体的取舍。@fig-ua-pod 上方左侧机柜中间是 6 个交换托盘，上下两组计算托盘共 18 个。右侧只展开首尾两个计算托盘，每个托盘有 4 颗 Instinct MI455X 和一颗 EPYC CPU。

![上方为 AMD Helios 机柜和两颗代表性 GPU 的可达路径，取自 AMD ROCm [[11]](#ref-11) 的图 2、3。下方对照原生 UALink 与 UALoE 的功能边界，依据规范和产品说明 [[2]](#ref-2) [[10]](#ref-10)](images/helios.png){#fig-ua-pod width=100%}

沿右图下方一颗 GPU 的连线向上数，可以找到 12 颗交换芯片。72 颗 GPU 通过这些并行路径彼此单跳可达。AMD 的架构说明 [[11]](#ref-11) 给出单卡双向合计 3.6 TB/s 的上限。如果各路径等宽，损失一颗交换芯片约损失 $1/12$ 的容量，整托盘退出则损失 $2/12$，分别对应厂商图 5、6 中约 8% 和 17% 的带宽影响。应用是否按同样比例变慢，还取决于原先最忙的是哪段路径。

**两条路径从哪里开始分开？** 看图下方。原生 UALink 200G 用自己的事务层和数据链路层把请求送入 UALink Switch。Helios 采用 **UALink over Ethernet（UALoE）**，在端点的事务语义和以太网承载之间需要适配。图中的 Adaptation 只表示这项功能。仅凭机柜连线，无法确定适配逻辑放在哪里、报文携带哪些字段，也不能把 @fig-ua-switch 的逻辑接口、640 B 链路单元或断链处理流程当作 Helios 交换芯片的实现细节。

可以直接核算的是端口预算。AMD 的交换托盘规格 [[10]](#ref-10) 给出每颗交换芯片有 512 条 200 Gb/s lane，启用 216 条双 lane 链路。按单向线速汇总，$216\times2\times200/8=10{,}800$ GB/s，双向合计 21.6 TB/s。12 颗交换芯片合计 259.2 TB/s，与 72 颗 GPU 各 3.6 TB/s 的总数相符。机柜图中的一条连线表示通往一颗交换芯片的路径，不能直接按一条物理 lane 计数。

## Scale-Up Ethernet 互联

如果 A 的芯片团队已经有高速以太网端口，能否沿用它连接 B？先看这 16 笔读在哪里进入网络。端口只能发送帧，计算核却在等待有地址、有顺序、有完成条件的事务。把两者接起来，需要分别设计端点和交换网络。

### SUE、SUE-T 与 ESUN 协议架构

@fig-su-ether 左边是一种常见的分立网卡部署。GPU 准备好缓冲区和工作请求，网卡经 PCIe 访问数据，RDMA 传输层管理操作，RoCEv2 [[12]](#ref-12) 用 UDP/IP 封装。直接数据通路可以绕开 CPU 的逐包复制，分立设备之间仍要传送描述符、数据和完成状态。大块传输容易分摊这些开销，频繁而细小的访问则更在意一次交接要花多少时间。

![分立 RoCEv2 网卡与片上 Scale-Up Ethernet 端点的两种典型路径。绿色部分直接衔接片上事务。RoCE 也可以采用集成实现](images/ethernet.png){#fig-su-ether width=94%}

右边把入口前移到片上 NoC。端点能在看到多笔读写时决定哪些可以合并，哪些必须保序。OCP 的 Scale-Up Ethernet Transport（SUE-T）工作组 [[13]](#ref-13) 沿着 SUE 1.0 的端点工作继续定义北向接口和传输架构。与它配合的 Ethernet for Scale-up Networking（ESUN）工作组 [[14]](#ref-14) 解决交换设备如何识别包、表达拥塞和控制逐跳传输。SUE Lite 是既有 SUE 规范中的精简配置。

另一个经常一起出现的缩写 UEC 指 Ultra Ethernet Consortium。其规范第 3 章 [[15]](#ref-15) 定义 Ultra Ethernet Transport（UET），涉及通信操作、可靠投递、多路径和拥塞控制，可通过 libfabric 编程。ESUN 可以引用 UEC 的链路机制。交换机支持这些机制，并不能推出 XPU 北侧使用 UET，或已实现某种特定的远端 Load 指令。

以 ESUN 1.0 第 5.1 节 [[16]](#ref-16) 为例，@fig-su-eh 上排红色的 IP Header 在下排被蓝色的 4 B EH 替换。交换设备可以用静态配置的 48 位以太网目的地址转发。去掉 IP 后仍然要区分业务、反馈拥塞、选择路径和限制环路，因而 EH 里重新安排了 CoS、ECN、Flow Label 和 TTL 等字段。

![ESUN 的封装变化。两排右侧仍有端到端传输头、载荷、端到端校验与 FCS。OCP ESUN 1.0，第 11 页 [[16]](#ref-16)](images/esun-header.png){#fig-su-eh width=100%}

对一份 64 B 数据，若把 20 B 的 IPv4 头和 8 B 的 UDP 头换成 4 B 的 EH，就省下 24 B，相当于载荷的 37.5%。线上却还要传源地址、目的地址、EtherType、端到端控制字段和校验。链路占用还可能包括填充、前导码和帧间隙。因此 $64/(64+4)$ 只回答了一个字段的分摊问题，不能用作链路有效率。

**端点能送进多少数据？** 把视线移到 @fig-su-ports 上方。左边用一个命令接口连接 XPU，底部是四条 200G lane。右边把片上入口扩成四个 400G 接口，线侧扩成八条 200G lane。两侧横向伸出的管理接口用于配置和读状态。即使线侧翻倍，NoC 仲裁器每拍只能喂给一个入口，其他入口仍然会空着。

![SUE IP 的命令、管理和以太网接口。红色箭头为数据，黑色箭头为命令与信用量。Broadcom，OCP SUE 1.0.0 图 5 [[3]](#ref-3)](images/sue-ports.png){#fig-su-ports width=74%}

根据 SUE 第 6.3 节，片上命令接口可以采用 AXI4，或使用带信用量的 FIFO 信号接口。后者允许 XPU 携带自己的命令格式。SUE 需要知道目的 XPU、虚通道（VC）、控制字段和数据的长度，却可以把许多操作位原样送到对端。比如 A 的读命令要告诉 B 读哪个地址，交换机只需要知道要把包交给 B。能交换以太网帧的两颗异构芯片仍需约定命令含义。

**从命令到包。** 假设 B 的回程队列里依次有给 A、A、C、A 的四份结果，发往 A 的三份属于同一 VC。Mapping/Packing 可以把这三份放入同一协议数据单元（PDU），C 的结果单独排队。按目的和 VC 分开排队，还能避免 C 暂时缺少信用量时挡住后面的 A。若所有目的共用一条严格 FIFO，队首发不出去，即使 A 的出口空着也只能等，这就是队头阻塞。

@fig-su-sue 上图的绿色区域在打包层下方保留了 Transport。SUE 第 6.3.3 节给出的打包上限为 4096 B，调度发送时还要加可靠性头和 32 位 R-CRC。每条命令携带的控制信息也占打包空间。由此不能假定 16 份 256 B 的纯数据恰好能装进一个 4096 B 的 PDU。

![两种端点栈共用下方的 Ethernet MAC、Link 和 PHY。下图移去了端到端 Transport。Broadcom，OCP SUE 1.0.0 图 3、4 [[3]](#ref-3)](images/sue-stacks.png){#fig-su-sue width=82%}

**从包到完成。** 完整 SUE 给包分配序号（PSN），接收端检查是否为期望的下一包。若期望 17 却收到 18，接收端可以发出否定确认，发送端从缺失处按 Go-Back-N 重传。即便 18 完好，它也可能需要再走一次。包序号用于恢复传输，读标签用于匹配请求与结果。一个 PDU 可以带多个事务，收到这个包的 ACK 无法代替各笔读的返回数据。

分图（b）中的 SUE Lite 把打包上限降到 1 KB，仅保留信号式命令入口，去掉端到端可靠传输和相应的固定窗口拥塞控制，依靠链路级重试（LLR）恢复逐跳差错。节省的是片上缓冲、连接状态以及相关控制逻辑，MAC 和 PHY 仍要按目标线速实现。若错误发生在两段可靠链路之间，例如交换芯片复位丢失了已确认的包，上一跳可能已经释放重放副本。选用 Lite 前就要约定这时由谁报告失败、哪些操作可以安全重做。

### Tomahawk Ultra 交换架构

Broadcom 给 Tomahawk Ultra（BCM78920 系列）[[17]](#ref-17) 列出的三种端口组织是 64 个 800GbE、128 个 400GbE 或 256 个 200GbE。按每个端口的单向线速求和，三种都是 51.2 Tb/s。把端口拆细能接更多设备，芯片总容量不变。厂商给出的 250 ns 属于交换芯片时延，读请求和回包会分别经过交换流水线，目标显存、队列与两端控制器也都占用时间。

@fig-su-tupod 的 (a) 是 Broadcom 在 Hot Chips [[18]](#ref-18) 上展示的芯片与测试台，(b) 是该公司在 MUG [[19]](#ref-19) 上给出的 256 XPU 组网示例。先看 (b) 中间的一颗黄色交换芯片。它把 51.2 Tb/s 分成 256 个 200 Gb/s 端口，每颗 XPU 各接一个。再沿 XPU 0 的不同颜色向右看，每接入一个这样的平面，就需要再拿出一个 200 Gb/s 端口。

![Tomahawk Ultra 的芯片与测试平台 (a)，以及 256 XPU 多平面参考设计 (b)。© 2025 Broadcom，Hot Chips 第 17 页、MUG 第 6 页 [[18]](#ref-18) [[19]](#ref-19)](images/tu-system.png){#fig-su-tupod width=100%}

换算到单卡，一个平面最多提供 25 GB/s 的单向注入。若给每卡配置四个这样的端口，四个平面合计 100 GB/s，恰好等于单个 800 Gb/s 端口的线速。差别在于一颗 64 口的 800GbE 交换芯片只能直接接入 64 个这样的端点。把每条路径做窄、把路径数做多，可以在保持单卡注入的同时扩大单跳计算域，代价是更多交换芯片和端点接口。

从 Broadcom 在 Hot Chips 2025 [[18]](#ref-18) 公布的 @fig-su-tu 左上角沿箭头向右走。Ingress MAC 之后的 Parser 分离需要识别的字段，Forwarding Lookup 查出可达出口，Filter Processor 应用规则，AR/DLB 引擎参与路径和负载选择。右侧 Traffic Management/Buffer 负责排队，沿下排向左经过出口解析、头部改写和发送 MAC。中间另列集合运算卸载和遥测模块。

![Tomahawk Ultra 报文转发流水线。上下两排在右侧衔接，图中没有展开内部交换矩阵。© 2025 Broadcom，Hot Chips 2025 第 6 页 [[18]](#ref-18)](images/tu-pipeline.png){#fig-su-tu width=100%}

这张图能确定转发决策与出口调度的位置，无法据此确定内部交换矩阵的级数、缓存分片方式或每个队列有多深。工程上可以从端口反推它至少要承受的压力。以每个 64 B 帧另占 8 B 前导码及起始定界符、12 B 帧间隙的简化口径计算，满速包率约为

$$
\begin{aligned}
R_{\mathrm{pkt}}&=\frac{51.2\times10^{12}}{8(64+8+12)}\\
&\approx 76.19\times 10^9\ \mathrm{packet/s}.
\end{aligned}
$$

这个数量级与讲稿第 5 页的 77 BPPS 相近。这里的 64 B 是整个帧长，和前面的 64 B 应用载荷含义不同。短帧把压力集中在每秒要做多少次解析、查表和调度上。该芯片第 11、12 页展示的 AI Fabric Header（AFH）在 MAC 头空间上组织字段，与 ESUN 的 EH 有相似的节省头部目标，不能据此认定两种线格式兼容。

**信用量解决空间问题。** 假设四个 800 Gb/s 入口同时把数据送往同一个 800 Gb/s 出口。若持续 100 ns 且没有反压，队列净增 $(4-1)\times100\ \mathrm{B/ns}\times100\ \mathrm{ns}=30{,}000$ B。这种多对一汇聚称为 Incast。端口的总容量再高也不能让这个出口同时发出四份数据。

讲稿第 10 页的 CBFC 由接收端按业务类别提供可用缓冲的信用量，发送端有额度才调度。按流体近似，若信用更新绕一圈要 $\tau$，要让速率 $B$ 的链路不断流，需要至少 $B\tau$ 的可循环额度。100 GB/s、200 ns 对应 20,000 B，实际实现还要考虑信用粒度。PFC 则在队列接近阈值时按优先级通知对端暂停，需要为暂停生效前已在路上的数据留空间。同一优先级上无关的流也可能一起停下。

**重放解决正确性问题。** 讲稿第 9 页的 LLR 发送端先保留副本，收到 ACK 再释放。接收端检查链路序号与传输错误，必要时回 NACK，发送端也可以超时重放。信用量回答“还有地方放吗”，ACK 回答“上一份收对了吗”。ESUN 1.0 第 6 节要求交换侧支持 PFC、CBFC 和 LLR，端点侧则要求 PFC，CBFC 和 LLR 可选。两端只要有一端没有启用所需机制，就不能把它计入路径保证。

**多平面传输与网络内计算。** 把同一对端点接入两个交换平面，B 可以把独立的结果分散到两条返回路径。但如果第二个平面的包先到，接收端就需要能按标签放置，或者等缺失的前序包。SUE 在严格模式下约束特定源、目的和 VC 间的交付顺序，多端口无序模式则允许跨端口分流。链路利用率的提高可能要用接收缓冲和重排逻辑来换。

若四颗 XPU 需要的是四份向量的和，交换机还可以直接改变要搬运的数据。@fig-su-inc 左图仅转发，归约由端点完成。右图中，交换机按操作和分片对应关系收齐贡献，形成部分和，再把归约结果送给各参与者。Tomahawk Ultra 的 In-Network Collectives（INC）[[18]](#ref-18) 和第三代 NVSwitch 的 SHARP [[1]](#ref-1) 都利用了归约可以在途中进行的性质。

![相同分片的四份输入，左边由端点处理部分向量，右边由交换芯片归约后分发。箭头表示一种分片的数据依赖](images/reduction.png){#fig-su-inc width=96%}

考虑两个机柜，每柜有四个参与者。若机柜间只需要交换每柜的部分和，在本柜就可以把四个同形分片缩成一个，再占用上行链路。交换机为此要保存分片标识、参与者进度和累加状态，还得支持相应的数据类型与运算。MoE 的两个 token 即使用同一条上行链路，目的专家也可能不同。相加会破坏输入，打包时必须保留各自的边界。

### 远端访问与链路效率

B 拿到第一份 256 B 数据后，是立即发给 A，还是等几份数据凑成一个包再发？立即发送能让 A 早点收回标签，合并发送则能让更多数据分摊同一个包头。要比较这两种做法，先算一算只传权重本身要用多久。

本节带宽默认按单向统计，速率采用十进制，1 GB/s = 1 B/ns。一条 200 Gb/s 的链路每纳秒能发送 25 B。即使链路空闲，忽略所有协议开销，把 4 KB 权重依次送上链路也要 $4096/25=163.84$ ns。这段时间还没有算上请求去程、显存读取和排队。

设每笔事务返回 $s=S_{\mathrm{txn}}$ 字节，一个响应包合并 $q$ 笔，载荷 $S_{\mathrm{payload}}=qs$。用 $h$ 表示这个包在所选链路口径内的**全部等效额外字节**，包括控制、封装、校验、填充与间隔。已在线速口径里扣掉的编码开销不再重复扣。实验把 $h$ 固定为 0、16、32 或 64 B，假设请求方向有余量，等待打包的额外时间为零。这些档位用于隔离变量，不对应某款芯片的真实包格式。

$$
\eta_{\mathrm{pkt}}=\frac{S_{\mathrm{payload}}}
{S_{\mathrm{payload}}+S_{\mathrm{overhead}}}
=\frac{qs}{qs+h}.
$$

当载荷只有 64 B 时，64、32、16 B 开销分别留下 50%、66.7%、80% 的有效占比。把载荷增至 1024 B，64 B 开销下也能达到 94.1%。这是链路忙起来以后的效率。若 A 同时最多保留 $N_{\mathrm{out}}$ 笔读，每次往返最多换回 $N_{\mathrm{out}}s$ 字节。再把可用于这条通路的 HBM 和 NoC 带宽计入，把窗口上界记为 $B_{\mathrm{win}}$，通路上界记为 $C$。有效带宽 $B_{\mathrm{eff}}$ 同时受这两项限制

$$
\begin{aligned}
B_{\mathrm{win}}&=\frac{N_{\mathrm{out}}S_{\mathrm{txn}}}{T_{\mathrm{RTT}}},\\
C&=\min(B_{\mathrm{link}}\eta_{\mathrm{pkt}},B_{\mathrm{HBM}},B_{\mathrm{NoC}}),\\
B_{\mathrm{eff}}&\le\min(C,B_{\mathrm{win}}).
\end{aligned}
$$

先把完整往返时间固定为 500 ns，忽略开销和其他限制。25 GB/s 的链路在一个往返内能传 12,500 B，按 256 B 一笔，至少要 $\lceil12500/256\rceil=49$ 笔在途请求。单块 4 KB 权重最多给出 16 笔，后面的独立读也得提前发出，才能维持这个窗口。

接下来的实验把往返拆开。固定传播和处理时间为 $R_0$，单程经过 $H$ 颗交换芯片，每多一颗在去、回程各增加假设的 100 ns。沿用上式的通路上界 $C$，假设各段完全流水化，响应服务时间 $t_s=qs/C$，空载往返为 $T_{\mathrm{RTT}}=R_0+2(H-1)\times100\ \mathrm{ns}+t_s$。若每个整包到齐才归还这一组标签，可用满包数和饱和所需标签数分别为

$$
\begin{aligned}
W&=\left\lfloor\frac{N_{\mathrm{out}}}{q}\right\rfloor,\\
B_{\mathrm{stream}}&=\min\left(C,\frac{Wqs}{T_{\mathrm{RTT}}}\right),\\
N_{\mathrm{sat}}&=q\left\lceil\frac{T_{\mathrm{RTT}}}{t_s}\right\rceil.
\end{aligned}
$$

把固定往返部分记为 $D=T_{\mathrm{RTT}}-t_s$。第 $j$ 包除了要等自己的标签和固定时延，还要等上一包用完返回通路。下面的递推从零开始编号，能直接算出这一次 4 KB 读的完成时刻。

```python
def finish(packets, slots, delay_ns, service_ns):
    end = []
    for j in range(packets):
        issue = 0 if j < slots else end[j - slots]
        ready = issue + delay_ns
        end.append(max(ready, end[-1] if end else 0) + service_ns)
    return end[-1]

print(round(finish(16, 16, 500, 288 / 25), 2))  # 684.32 ns
```

[单独打开远端读实验](labs/lab.html?read)。先把事务调到 64 B，观察不同开销的橙色占比。再复位，把每包合并数从 1 调到 4。上方时间线只跟踪一块 4 KB，下面两条横轴分别扫描事务大小和在途请求上限，连续读假设后续始终有独立的数据块可读。

<iframe src="labs/lab.html?read" title="远端读的封包、请求流水线与有效带宽" width="100%" height="1300" style="border:0"></iframe>

默认 $s=256$ B、$h=32$ B、$N_{\mathrm{out}}=16$。逐笔发送时，16 个包各用 11.52 ns，整块在 684.32 ns 到齐。四笔合发时，四个包各用 42.24 ns，整块在 668.96 ns 到齐。节省的 15.36 ns 正好来自少发的 12 份开销。

**连续读却变慢了。** 逐笔发送的第一个标签在 511.52 ns 归还，四笔合发要等到 542.24 ns 才归还第一组。相同的 16 个标签，连续带宽从 8.01 降到 7.55 GB/s。把标签数调到 52，两个方案都能饱和，四笔合发才以 24.24 GB/s 超过逐笔发送的 22.22 GB/s。若把 NoC 降到 15 GB/s，二者又都停在 15 GB/s。能否提前逐笔释放、缓冲是否够深，和包头省了几个字节同样值得在 IP 选型时追问。

## 灵衢 UnifiedBus 互联

前面假设 B 已经把这 4 KB 开放给了 A。如果 B 是一台可供多个作业使用的内存设备，今天借给 A，明天要收回再分给 C，系统还得知道谁拥有这块资源、授权如何生效，以及撤销授权前还有多少访问在路上。灵衢把这些问题放进了互联域的设计。

### UB 协议与控制器架构

[6.4 节的 HCCS 示例](../04-ScaleUpArch/section.qmd#fig-hccs)用四颗直连的 NPU 说明邻接关系。灵衢进一步要回答，一颗 NPU 能使用哪台设备上的哪段内存？华为在 2025 年的主题演讲 [[20]](#ref-20) 中宣布开放灵衢 2.0 技术规范。按 UB 2.1 的定义 [[4]](#ref-4)，能执行 UB 协议栈、提供特定功能的处理单元称为 UBPU。一个 UBPU 可以把资源细分为不同的 Entity，分配给作业的资源可以小于一台物理设备。

先让 A 用两种方式取回同一块数据。@fig-su-ubctl 左上角是 Load/Store。片上总线把命中远端映射的访问交给 UB Controller，后者转换为相应的内存事务。读响应沿片上路径交回，依赖数据的指令才能继续。同步描述的是指令与结果之间的依赖，处理器仍可并发发起其他独立访问。

![UBPU 的两种访问入口。蓝色连线为请求与返回通路，虚线表示控制器所需的地址与权限服务。功能关系依据 UB 2.1 [[21]](#ref-21)](images/ub-controller.png){#fig-su-ubctl width=86%}

右上角是统一远程内存访问（Unified Remote Memory Access，URMA）。以规范给出的事务队列实现为例，应用获取实体标识 EID，创建上下文、通信单元 Jetty 和完成相关对象，按通信关系导入对端资源及内存段。Jetty [[22]](#ref-22) 连接的是一组通信关系和事务队列。它可以承载内存操作，也可以承载消息操作。

按 URMA 异步访问流程 [[23]](#ref-23)，A 将“从 B 的指定地址读 4096 B”连同顺序和通知要求提交到发送队列 SQ。控制器把这个队列项调度成一次或多次事务。应用可以先计算上一块数据，随后通过与完成队列 CQ 绑定的 JFC 查询结果，或利用事件通知处理完成与异常。因此，一条提交记录、线上若干事务和应用看到的一次完成，数量可以各不相同。接收缓冲区从提交到完成期间必须保持有效。

在启用 UMMU 的路径上，控制器使用相应的地址空间上下文。UB 2.1 的地址转换示例 [[24]](#ref-24) 支持虚拟化场景下的两阶段转换，先把 UB 地址（UBA）变成中间物理地址（IPA），再变成物理地址（PA），两阶段可分别配置。开启权限校验 [[25]](#ref-25) 时，UMMU 还可以根据 UBA 查内存访问权限表（MAPT），将权限与请求携带的信息比较。即使地址转换成功，只读授权也不能放行写操作。

再看 @fig-su-ubstack 顶部。UMMU 和管理组件 UBFM 在功能层旁边，真正承载读写、消息、维护和管理操作的是下方的事务层。应用选定的顺序要求与传输层是否负责重传，是两项可以分开考察的选择。

![灵衢 UB 2.1 协议栈。两种编程模式共用事务层，下方依次为传输、网络、数据链路和物理层。灵衢社区，图 2‑3 [[21]](#ref-21)](images/ub-stack.png){#fig-su-ubstack width=80%}

例如，可靠传输模式 RTP 提供面向连接的端到端可靠服务，轻量模式 CTP 更多借助下层的可靠性。另有不可靠模式 UTP 和传输旁路。网络层可以逐流或逐包分配路径，链路层提供虚通道、信用流控和点到点重传。逐包分流可能让完成次序发生变化，要求有序的事务就必须在所选服务模式约定的位置恢复顺序。若只测空载下的单包往返，既看不到重排压力，也看不到端到端恢复需要保留多少状态。

### UB Fabric 与资源池化

前面讨论 NVLink、UALink 和 SUE 时，我们从两颗加速器开始，问 A 如何取得 B 上的权重。看 @fig-su-ubdomain 的 (a)，可以先为作业挑选一组资源。上排的 NPU 提供算力，下排的 Memory UBPU 提供额外容量，DPU 可以承担 I/O 处理。三者各有自己的控制器，作业通过同一个 UB Fabric 使用获准访问的资源。

![从 UB 资源到 Atlas 950 SuperPoD。上图取自灵衢社区 UB 2.1 [[4]](#ref-4) 的图 2‑1。下图为华为产品图库中的计算柜、L1 互联刀片、L2 互联设备和灵衢互联柜，各部件独立缩放 [[26]](#ref-26) [[27]](#ref-27)](images/ub-hardware.png){#fig-su-ubdomain width=100%}

在 (a) 中，UB Controller 处理事务，UMMU 提供地址转换与权限校验，UB Switch 负责端口间转发。交换功能既可以集成在 UBPU 内，也可以由独立设备提供。由 UB Link 相连的 UBPU 集合构成 UB Domain，域内的交换组件与链路构成 UB Fabric。两个域还可以通过以太网或 IP 网络承载 UB 事务（UBoE），两边仍各自管理资源。

再看 (b) 中的 Atlas 950 SuperPoD（A5）。华为云的产品介绍 [[28]](#ref-28) 给出了昇腾 950DT 的 UB 2.0 接口。沿一次跨柜读的请求方向，从左侧计算柜里的 NPU 出发，先经过本柜的 L1 互联刀片，再到右侧灵衢互联柜里的 L2 设备，最后经目标柜的 L1 抵达另一颗 NPU。中间两张面板图对应这两级交换。这里数的是设备和端口，一块刀片里有几颗交换 ASIC、缓存如何分片，都不能从面板反推。

UBFM 管理计算、通信和互联资源。以借用 B 的内存为例，管理面先安排可分配的 Entity、可达路径和访问权限，数据面才能逐次执行读写。若要回收内存，系统需要阻止新的使用者继续提交旧访问，处理已经下发的事务，再撤销旧映射并重新分配。否则，晚到的写可能落入下一位使用者的数据区。这是资源复用必须满足的生命周期约束，具体的停发和失效流程取决于设备实现。

**资源可以组合，访问仍有远近。** 与 [6.3 节的 CXL 内存池](../03-PCIeCXL/section.qmd)对照，给主机扩展内存时，CXL Type 3 设备可以经交换结构分配容量，由主机映入物理地址空间。UB 还要组织计算和 I/O 资源。即使给两个作业映射了同一页，能否共同更新仍取决于读写权限、共享方式和一致性作用域。即使只读，把热权重从本地 HBM 移到另一柜的内存，也会让每次未命中的访问多走一段往返路径。

华为云的 A5 组网样例 [[27]](#ref-27) 中，16 个计算柜分列两侧，中间有两个灵衢互联柜。@fig-su-a5 的 (a) 将计算柜画在上排，只展开第 1、第 2 和第 16 个 PoD。每个 PoD 有 64 颗 NPU，全域共有 $16\times64=1024$ 颗。每柜四块 L1 刀片，每块的 32 个 800 Gb/s 上联端口分属两个平面。下排每个互联柜容纳八台 L2 设备。

![A5 的八个超平面与单平面接线。(a) 保留华为云原图 3，(b) 放大 PoD 1 第一块刀片的 PIC 1，并按表 2 展开平面 1 的接线。箭头指向对接端口，链路全双工。华为云 [[27]](#ref-27)、华为产品图库 [[26]](#ref-26)](images/a5-detail.png){#fig-su-a5 width=100%}

在 (b) 中先读面板丝印。PIC 1 的四个端口从左到右依次为 4、3、2、1。沿蓝线，右边的 1、2 口接 Switch 1。沿绿线，左边的 3、4 口接 Switch 2，两台设备都用第 1、2 行。PIC 2 到 PIC 4 沿用同样的接法，依次占据第 3、4 行，第 5、6 行和第 7、8 行。于是平面 1 从一个 PoD 引出 16 条链路，两台 L2 各接 $4\times2=8$ 条。

对每台 L2，16 个 PoD 恰好接满 $16\times8=128$ 个端口。再把八个平面合起来，L1 侧的 $16\times4\times32$ 个接口与 L2 侧的 $8\times2\times128$ 个接口一一对应，共 2,048 条上联。

这些端口属于超节点内部的总线面。跨超节点的参数面另有 RoCE 端口，不能把两者相加当成单颗 NPU 的注入带宽。部署专家时，把经常互发数据的分片放进同一 PoD，可以少占用 L2 路径。若热门专家也随之挤在同一张卡上，瓶颈就可能移到那张卡的接收口。

## OISA 开放异构互联

现在让 A 来自一家 GPU 厂商，B 来自另一家 NPU 厂商。两颗芯片都能收发数据，仍可能在“这笔读算不算完成”上给出不同答案。OISA 的协议分层提供了安排跨厂商验证的起点。

### OISA 协议与端点架构 {#oisa-协议与-ip-core-架构}

中国移动的 OISA 2.0 核心规范 [[5]](#ref-5) 将端点分成事务层（TL）、数据层（DL）和物理层（PL）。沿 @fig-su-oisa 左上角往下看，GPU 核心可以用 Load/Store 指令直接发起访问，也可以交给 OISA 直接内存访问引擎（ODMA）搬运。以开头的 4 KB 为例，前一种方式要跟踪哪些指令在等返回值，后一种方式要跟踪哪次搬运已经完成。两条路都要把片上请求转换成对端能理解的事务。

![OISA 两端的一次访问。上方补充发起和完成访问的功能，下方两端的三层协议栈、收发接口与链路为中国移动 OISA 2.0 第 2.3 节图 2‑3 原图 [[5]](#ref-5)](images/oisa-endpoints.png){#fig-su-oisa width=96%}

**从片上命令到链路报文。** 左侧事务层根据操作类型、地址映射和事务上下文构造事务层报文（TLP）。把几个小事务聚合成一个逻辑 TLP 后，B 仍需分解出各自的请求。具体拆成多少条命令取决于上层接口和所选操作，不能直接套用 UALink 的 256 B 边界。

沿左侧向下的箭头，数据层添加 CRC，按缓存或优先级实施流控，并通过数据层重传（DLR）恢复逐跳差错。物理层经 T(X) 发出请求，B 从 R(X) 收到后逐层向上解析，交给本地内存系统。返回数据走图中另一条线，从 B 的 T(X) 回到 A 的 R(X)。A 再根据未完成事务的上下文放置数据。图中省略了途中可能经过的交换芯片。

中国移动研究院在 2026 年 5 月发布的商用级 OISA IP Core [[29]](#ref-29) 为芯片集成提供了具体选择。图中黄色框概括事务层要做的工作，公开规范没有规定这款 IP 如何划分内部流水级。

集成 IP 时，可以先给每个返回片段填上可验证的偏移模式，再让多个地址的请求交错到达。若整包校验都通过，写回结果里却有两段位置互换，优先查 NoC 事务标识与 IP 上下文的映射。若只在接收端反压时出错，再检查信用归还和缓冲生命周期。这样不必猜测某个商业 IP 的队列深度或内部流水级数，也能定位接口两侧应该一起查的信号。

### OISA 交换网络与超节点

OISA 第 2.4 节从直接连接、单级交换一直讨论到机柜背靠背和叶脊互联。单级示例让每颗 GPU 的第 $i$ 个端口连接第 $i$ 颗交换芯片。只要同一平面能接下所有成员，源端选定平面后就有一跳路径。扩到 @fig-su-oisa-clos 的规模，端口还要留给上行链路。

![OISA 叶脊互联示例。上排是 GPU，中排是 Pod 内的叶交换芯片，下排是跨 Pod 的脊交换芯片。中国移动，OISA 2.0 图 2‑7 [[5]](#ref-5)](images/oisa-clos.png){#fig-su-oisa-clos width=100%}

每个 Pod 有 64 颗 GPU，各带八个 400 Gb/s 端口，接入八颗叶交换芯片。每颗叶芯片有 128 个 400 Gb/s 端口，64 个向下，余下 64 个分别连到 64 颗脊芯片。16 个 Pod 共用 $16\times8=128$ 颗叶芯片，正好填满每颗脊的 128 个端口。从叶端和脊端分别清点，都得到 8,192 条叶脊链路。每颗交换芯片的单向容量也与端口速率相符。

$$
\begin{aligned}
128\times64&=64\times128=8192,\\
128\times400\ \mathrm{Gb/s}&=51.2\ \mathrm{Tb/s}.
\end{aligned}
$$

同一 Pod 可以只经过一颗叶芯片，跨 Pod 则依次经过叶、脊、叶。上下行端口配平以后，如果许多源都选到了同一颗脊，其他脊有余量，这些包仍会排队。因此互通测试还要从两卡读写扩展到多对多并发，检查多路径下的顺序、错误返回和最慢接收端。

最后才是跨设备计算。驱动需要能建立和撤销映射，运行时要把对端完成事件传递给等待它的计算流，集合通信库还要约定数据类型、分片顺序与参与者编号。可以先在 B 上写入带序号的数据，由 A 读取并验证，再在两端交换角色，最后让多颗异构设备完成一次有已知结果的归约。每增加一步，验证的范围都比链路训练成功更大。

## Scale-Up 架构对比与规模扩展

4 KB 读的最后一段数据回到 A，单次访问就结束了。MoE 层却要等许多这样的传输汇合。为了把单次读的经验用到整个计算域，先从各协议找出端点能提供多少并发，再看最忙的出口需要服务多少字节。

### 互联架构与拓扑对比

纵向读 @fig-su-stacks，每一列都从片上逻辑走到 PHY。横向读黄色一行，原生 UALink 200G 和 OISA 有明确定义的事务层，SUE 1.0 在这里处理打包后命令的传输，UB 把事务服务与传输模式分别定义。NVLink 一列展示[控制器与链路的分工](../05-NVLink/section.qmd#fig-first)。颜色相同表示功能相近。Helios 的以太网承载路径见 @fig-ua-pod 下方。

![五种数据通路的功能对照。SUE 列采用完整配置，UB 将六层中的相邻功能合并展示。依据各协议与芯片资料 [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3) [[21]](#ref-21) [[5]](#ref-5)](images/stacks.png){#fig-su-stacks width=100%}

横向比较的价值在于找出集成边界。拿到一个 UALink 端口，NoC 侧要能承接分离的请求、响应与标签。拿到一套 SUE IP，仍要和对端约定被透明携带的命令。接入 UB，还需配置 Entity、内存段和权限上下文。集成 OISA，要把 TLP 的事务上下文与片内访问通路接起来。这些状态放在 IP 内或留给 XPU 自己管理，都会占用片上存储，区别在于谁负责分配、回收和异常处理。

可以把这笔成本换成一个容量下限。若每个在途读在端点保留 $c$ 字节上下文，$N$ 个表项就要 $Nc$ 字节。再假定某条链路按速率 $B$ 发送，最早要到 $\tau_{\mathrm{ack}}$ 后才能释放重放副本，持续满速至少还要保留 $B\tau_{\mathrm{ack}}$ 字节。在 100 GB/s、200 ns 的例子里，这是另一个 20,000 B。它位于发送端，保存已经发出的内容，和接收端为信用量预留的空间用途不同。按端口和虚通道复制这些状态，面积与功耗就会随并行度一起增长。

**端点接到哪一级交换设备？** @fig-su-topo 前两行是 [6.5 节的 GB300 NVL72](../05-NVLink/section.qmd#fig-gb300-system) 和 Helios。两者都是 72 颗 GPU，任选一个可达平面都只经过一颗交换芯片。NVIDIA 的系统图 [[30]](#ref-30) 画出了 18 颗 NVLink 交换芯片，Helios 则把 12 颗 UALoE 交换芯片分到 6 个托盘。中间的线表示路径，右侧另列链路预算和带宽的统计对象。

![五种计算域的代表路径。前两行为机柜产品，第三行为交换芯片厂商的参考设计，末两行分别为 A5 组网指南与 OISA 规范中的跨柜、跨 Pod 路径。依据 NVIDIA [[30]](#ref-30)、AMD [[10]](#ref-10) [[11]](#ref-11)、Broadcom [[19]](#ref-19)、华为云 [[27]](#ref-27) 与中国移动 [[5]](#ref-5) 的资料绘制](images/systems.png){#fig-su-topo width=100%}

第三行采用 Tomahawk Ultra 的参考设计，每颗 XPU 在每个平面各接一个 200 Gb/s 端口，单向为 25 GB/s。前两行给出的是每颗 GPU 的双向总带宽，比较前还得统一方向和每卡接入的平面数。实际部署还要看交换芯片的端口数（Radix）。假设要把 EP 从 64 扩到 128，Tomahawk Ultra 用 128 个 400GbE 端口可以接下全组，但单卡只剩 50 GB/s。若还想保留每卡 100 GB/s 的单向注入，就要给每卡两个 400GbE 端口，接到两个这样的平面，或者改用更大容量的交换设备。

最后两行同为 1,024 个端点，跨组路径都要经过三台交换设备。OISA 示例给每颗 GPU 八个 400 Gb/s 端口，单卡单向线速合计 400 GB/s。A5 的 128 个 800 Gb/s 端口却是整个 PoD 的上联，单向合计 12.8 TB/s。即使平均分给 64 颗 NPU，得到的 200 GB/s 也只是一颗 NPU 平均可分到的跨柜上行份额。部署专家时，只有跨柜的分支才需要占用这份带宽。

下面的 MoE 实验把这两类约束分开。设 $P$ 为卡数，$R$ 为基准端口的单向速率，单位为 GB/s。表中交换容量按启用的交换端口求和，二分带宽按两半端点之间最窄切面的单向容量计算。两层网络每叶下挂四卡，各上行分别接到不同的脊，脊连接全部叶。假定交换芯片内部无阻塞，流量能均匀分到并行路径。

| 拓扑 | 交换端口组织 | 每卡注入 | 交换容量之和 | 单向二分带宽 |
|---|---|---:|---:|---:|
| 单层 | 一颗 $P$ 口芯片 | $R$ | $PR$ | $PR/2$ |
| 双平面，固定总带宽 | 两颗 $P$ 口芯片，每口 $R/2$ | $R$ | $PR$ | $PR/2$ |
| 双平面，新增链路 | 两颗 $P$ 口芯片，每口 $R$ | $2R$ | $2PR$ | $PR$ |
| 两层 1∶1 | $P/4$ 颗八口叶，四颗 $P/4$ 口脊 | $R$ | $3PR$ | $PR/2$ |
| 两层 4∶1 | $P/4$ 颗五口叶，一颗 $P/4$ 口脊 | $R$ | $1.5PR$ | $PR/8$ |

同一份跨叶数据要依次占用叶、脊、叶三个端口的发送能力。两层 1∶1 的交换容量之和因此是单层的三倍，二分带宽却相同。以 $P=32$、$R=100$ GB/s 为例，八颗叶中有四颗在切面一侧。每叶四条上行时，单向二分带宽为 1,600 GB/s，每叶只留一条就降到 400 GB/s。实验允许交换芯片的端口数随 $P$ 增长，实际部署还得逐颗核对端口速率和容量。

### MoE 计算域与通信性能

取全书 LLMSys-500B-A40 参考模型 v1.2 的一个 MoE 前向层。隐藏维度 $d_{\mathrm{model}}=6144$，256 个路由专家，每个 token 选择 $k=16$ 个，另有一个始终在本地执行的共享专家。每个专家的中间维度为 2176。通信使用 BF16，每元素 $b=2$ B。于是一个分支就要搬 $6144\times2=12{,}288$ B，正好相当于开头三块 4 KB 数据。

@fig-su-place 把同一组路由专家放到两种规模的计算域里。每个小色块表示八个专家，左边每颗 XPU 放四块，右边只放一块。扩到 EP 128，每卡还剩两个路由专家。容量按 1 MB = 1024 KB、1 GB = 1024 MB 换算。以 BF16 权重为例，一个专家三组矩阵共有 $3\times6144\times2176=40{,}108{,}032$ 个参数，占 76.5 MB。EP 从 8 增到 32，单层每卡路由专家权重从 2,448 MB 降至 612 MB。共享专家另占 76.5 MB，未计其他层和运行时缓冲。

![固定 256 个路由专家，改变每卡分片数。浅绿框是一颗 XPU，色块表示专家组。两侧均为 32 组](images/placement.png){#fig-su-place width=92%}

权重少了，token 发往远端的概率却上升了。沿 @fig-su-dispatch 的绿色路径看，四个源端都有分支要交给 Expert 0。它处理完这批输入，还要把不同的结果分别还给四个源端。Combine 由原 token 所在端按路由权重合并各分支。下半幅的回程与上半幅的去程正好转置，最忙的接收端到了回程会变成最忙的发送端。

![四个代表性目的专家的 Dispatch、专家计算和回程。颜色随目的专家保持，底部编号对应原始 XPU。模型实际每个 token 选择 16 个路由专家](images/dispatch.png){#fig-su-dispatch width=94%}

设每卡起初有 $T_{\mathrm{local}}$ 个 token，专家均匀放置，每个专家被选中的边际概率相同。本地占 $1/P_{\mathrm{EP}}$，其余分支逐份发送。去程和回程的行宽相同，按每卡发送量求平均，两阶段合计为

$$
V_{\mathrm{remote}}\approx
2T_{\mathrm{local}}k d_{\mathrm{model}}b
\left(1-\frac{1}{P_{\mathrm{EP}}}\right).
$$

例如全组有 1,024 个 token，EP 32 时每卡起初有 32 个。去程平均有 $32\times16\times31/32=496$ 份发往远端，两阶段合计 $992\times12$ KB，即 11.625 MB。这里没有再加接收量。若多个分支恰好去同一张卡，实验仍按多份计。把它们放进同一个包只摊薄头部，若要省去重复的激活值，还需要目的端本地分发和相应的回程合并逻辑。

**从分支矩阵计算通信时间。** 平均发送量无法反映哪张卡最晚收齐数据。设一轮路由中，$M_{ij}$ 是从卡 $i$ 发往卡 $j$ 的分支数。对角线留在本地，参与计算但不占链路。取最忙的发送口或接收口，得到分支数 $A$。对同一叶下的四张卡合并统计，只保留跨叶分支，再取最忙的上行或下行，得到 $U$。两个方向可同时工作，所以取最大值。

$$
\begin{aligned}
A&=\max_i\left\{\sum_{j\ne i}M_{ij},\ \sum_{j\ne i}M_{ji}\right\},\\
U&=\max_g\left\{\sum_{i\in g,\,j\notin g}M_{ij},\
\sum_{i\notin g,\,j\in g}M_{ij}\right\}.
\end{aligned}
$$

设每个分支在每个方向另带 $m$ 字节元数据，$S=d_{\mathrm{model}}b+m$。取注入带宽 $B_{\mathrm{inj}}$、每叶上行合计带宽 $B_{\mathrm{up}}$，在公式中都换为 B/s。链路可用于分支及元数据的比例假设为 $\eta=0.8$。给最远路径加固定启动时间 $\alpha$，单层和双平面取 0.5 µs，两层取 1.5 µs。把整个阶段近似为最忙资源持续工作，单层和双平面省去上行项，则

$$
\begin{aligned}
t_D&=\alpha+\max\left(\frac{AS}{\eta B_{\mathrm{inj}}},\
\frac{US}{\eta B_{\mathrm{up}}}\right),\\
t_R&=t_D,\\
B_{\mathrm{up}}^*&=\frac{U}{A}B_{\mathrm{inj}}.
\end{aligned}
$$

$B_{\mathrm{up}}^*$ 是这一轮不再受上行限制的临界值。默认 EP 32 的第一轮，最忙端口有 556 份，最忙叶有 1,829 份跨叶分支。每卡注入 100 GB/s 时，临界值为 $1829/556\times100\approx328.96$ GB/s。给叶加到三条 100 GB/s 上行仍不够，第四条才让瓶颈移回端口。这个判断来自当轮流量矩阵，换一批 token 就应重算。

专家计算也由最慢的卡决定。用 $N_{\mathrm{calls}}$ 表示最忙卡的专家调用总数。每次专家调用有三个矩阵乘，每次乘加计两次浮点运算。设 $F$ 为每卡有效算力，$d_f=2176$，将共享专家的本地调用计入，忽略逐元素操作与路由开销，取

$$
\begin{aligned}
N_{\mathrm{calls}}&=\max_j\sum_i M_{ij}+T_{\mathrm{local}},\\
t_E&=\frac{6d_{\mathrm{model}}d_f N_{\mathrm{calls}}}{F},\\
t_{\mathrm{layer}}&=t_D+t_E+t_R.
\end{aligned}
$$

实验假设 $F=200$ TFLOP/s，三个阶段在同一微批内依次执行。默认 $m=8$ B，无路由专家复制，不丢弃分支。每个 token 从 256 个专家中不放回抽取 16 个，以反映有限批次的波动。调高热点比例后，按指定概率先选专家 0，再补足其余不同专家。这是对路由结果的受控扰动，模型权重和 Top-K 保持不变。

[单独打开 MoE 实验](labs/lab.html?moe)。上半部显示第一轮的放置与分支矩阵。下方四幅图沿同一组 $P\in\{8,16,32,64,128\}$ 扫描。强扩展固定全组 1,024 个 token，弱扩展固定每卡 128 个 token，两者在 EP 8 具有相同的起点。

**先固定每卡的 SerDes 总带宽。** 将“双平面 SerDes 预算”切到“固定”，基准速率保持 100 GB/s。单层使用一个 100 GB/s 端口，双平面各用一个 50 GB/s 端口。两者的 $B_{\mathrm{inj}}$ 和启动时间相同，模型又假设均匀分流，所以曲线重合，EP 32 强扩展的平均通信时间都是 166.88 µs。此时两套网络的交换芯片数和端口数仍有差别，实验没有模拟路径故障。

<iframe src="labs/lab.html?moe" title="MoE 专家放置、交换带宽、强弱扩展与通信排队" width="100%" height="1750" style="border:0"></iframe>

**再增加链路。** 复位回默认的“扩容”，双平面每卡接入两条 100 GB/s 链路。相同的分支矩阵下，传输时间减半，Dispatch 和回程各自仍有 0.5 µs 的启动开销。因而 EP 32 的通信时间为 $1+(166.88-1)/2=83.94$ µs。这里的收益来自新增的注入带宽。

**最后只改变叶的上行。** 每个点对 48 轮路由取平均，左上图统计 $t_D+t_R$，右上图用全组实际发出的远端激活字节数除以所有卡在这段时间内的注入容量，元数据占时间却不算有效载荷。EP 32 强扩展时，两层 4∶1 需要 571.45 µs，利用率仅 21.33%。改回 1∶1，时间降到 168.88 µs，利用率升到 72.18%。两者端点线速一样。上行越堵，端点等得越久，端点的平均利用率反而越低。

**吞吐提高多少？** 令 $T$ 为全组 token 数，单层串行吞吐 $X_P=T/\overline{t_{\mathrm{layer}}}$，左下图的效率为 $E_P=(X_P/X_8)(8/P)$，每条线以自己的 EP 8 为基准。默认 EP 32 两层 1∶1 的专家计算仍要 236.44 µs。即使把通信时间从 168.88 µs 降到扩容双平面的 83.94 µs，单层时间也只是从 405.32 µs 降到 320.38 µs。换成 100% 强制选择专家 0，最忙卡的路由工作量平均达到均值的 2.82 倍，两层 1∶1 的计算时间升到 592.35 µs。增加上行无法把专家 0 的计算分给别的卡。

**右下角为什么有的点消失了？** 这一幅单独加入微批到达和排队。微批按泊松过程到达，平均间隔 $I$ 默认为 2,000 µs，每批从同一组 48 轮样本中有放回抽样。Dispatch 和回程共用一个先到先服务的网络队列，专家计算使用另一个先到先服务的队列。不同微批可以同时占用不同资源。先预热 256 批，再统计 2,048 批，每批只累加两次网络排队与服务时间，排序后取第 $\lceil0.99\times2048\rceil$ 项。无丢弃、失败和超时，计算排队会改变回程的入队时刻，但不直接计入通信 P99。

固定随机种子 6606，在默认 EP 32 强扩展下，两层 4∶1 和 1∶1 的通信 P99 分别为 1,750.99 和 247.53 µs。切到弱扩展，4∶1 的平均网络服务时间增至 2,244.46 µs，已经超过平均到达间隔。实验按 $\rho=\max(\overline{t_D+t_R},\overline{t_E})/I$ 判断负载，$\rho\ge1$ 时不报告稳态分位数。把间隔增至 4,000 µs，尾时延点会重新出现，前三幅图保持不变。这里的分位数来自有限样本的两队列模型，不能据此承诺硬件服务时延。逐包竞争、重传、小矩阵算力下降和计算通信重叠都可能改变结果。

同样的方法还可以分析多模态模型、视频 DiT 和世界模型的序列并行。先把 $M_{ij}$ 换成各序列分块之间实际交换的字节，重算最忙端口和跨叶切面。若张量并行产生的是可归约的同形分片，再检查能否在交换机内合并。保留数据的目的地与运算语义，才能判断是调整分块、迁移分片，还是增加交换端口。

## 总结与思考

开头那 4 KB 权重，合成四个响应包可以让最后一段早到 15.36 ns，却也让第一组标签更晚释放。放大到机柜，端口报出的低利用率有时恰恰来自上行拥塞。设计 Scale-Up 计算域时，可以先跟踪一笔请求从分配标签到归还标签的全过程，再用一轮真实路由分别统计最忙的端口、上行和专家。前者决定单卡有没有能力把链路喂满，后者告诉我们，额外的带宽放在哪一段才能让下一层更早开始。

## 参考与引用

1. []{#ref-1}**技术文章** Ashraf Eassa、Alex Ishii、Ryan Wells，[Upgrading Multi-GPU Interconnectivity with the Third-Generation NVIDIA NVSwitch](https://developer.nvidia.com/blog/upgrading-multi-gpu-interconnectivity-with-the-third-generation-nvidia-nvswitch/)，2022
2. []{#ref-2}**技术规范** Ultra Accelerator Link Consortium，[UALink_200 Rev 1.0 Specification](https://ualinkconsortium.org/wp-content/uploads/2025/12/UALink200_Specification_v1.0_Evaluation_Copy-v2.pdf)，Evaluation Copy，2025，© 2024-2025 ULTRA ACCELERATOR LINK CONSORTIUM, INC. ALL RIGHTS RESERVED.
3. []{#ref-3}**技术规范** Broadcom Corporation，[Scale Up Ethernet (SUE)](https://www.opencompute.org/documents/ocp-sue-spec-final-pdf-1)，OCP，Version 1.0.0，2025
4. []{#ref-4}**技术规范** 灵衢社区，[架构 - 概述](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/architecture/overview.html)，灵衢®基础规范 2.1.0
5. []{#ref-5}**技术规范** 中国移动，[OISA 全向智感互联 Technology Specification](https://www.oisa.org.cn/wp-content/uploads/2025/09/%E5%85%A8%E5%90%91%E6%99%BA%E6%84%9FOISA%E6%A0%B8%E5%BF%83%E8%A7%84%E8%8C%83Version-2.0.pdf)，Version 2.0，2025
6. []{#ref-6}**规范目录** UALink Consortium，[Specifications](https://ualinkconsortium.org/specification/)
7. []{#ref-7}**技术文章** Anish Mathew、Arif Khan、Joe Chen、Gautam Singampalli，[UALink™ 200G 1.0 Specification Overview](https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/)，UALink Consortium，2025
8. []{#ref-8}**技术讲座** Peter Onufryk、Nathan Kalyanasundharam、Chris Petersen，[UALink 200G 1.0 Specification Overview](https://staging.ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-Specification-Webinar_FINAL.pdf)，UALink Consortium，2025
9. []{#ref-9}**白皮书** TASK Consultancy，[UALink™: An Open, High-Efficiency Scale-Up Interconnect for AI](https://ualinkconsortium.org/wp-content/uploads/2026/01/UALink_White_Paper_Publication_Candidate_FINAL_VERSION.pdf)
10. []{#ref-10}**产品资料** AMD，[AMD Helios™](https://www.amd.com/en/products/rackscale-solutions/helios.html)
11. []{#ref-11}**技术文章** Michael Roy 等，[Introducing AMD CDNA™ 5 and the AMD Helios™ Rackscale Solution](https://rocm.blogs.amd.com/ecosystems-and-partners/cdna5-helios/README.html)，AMD ROCm Blogs，2026
12. []{#ref-12}**技术文档** NVIDIA，[RDMA over Converged Ethernet](https://docs.nvidia.com/doca/sdk/rdma-over-converged-ethernet.pdf)
13. []{#ref-13}**工作组** Open Compute Project，[Scale-Up Ethernet Transport](https://www.opencompute.org/projects/semi-private-workstreams/scale-up-ethernet-transport/)
14. []{#ref-14}**工作组** Open Compute Project，[Ethernet for Scale-up Networking](https://www.opencompute.org/projects/semi-private-workstreams/ethernet-for-scale-up-networking/)
15. []{#ref-15}**技术规范** Ultra Ethernet Consortium，[Ultra Ethernet™ Specification v1.0.1](https://ultraethernet.org/wp-content/uploads/sites/20/2025/09/Updated-9.5.25-UE-Specification-1.0.1.pdf)，2025
16. []{#ref-16}**技术规范** Manoj Wadekar、Rajesh Sankaran，[OCP ESUN - Network Operator Requirements - Base Specification 1.0](https://www.opencompute.org/documents/ocp-esun-network-operator-requirements-base-specification-rev-1-0-final-pdf)，OCP，2026
17. []{#ref-17}**产品资料** Broadcom，[Tomahawk Ultra / BCM78920 Series](https://www.broadcom.com/products/ethernet-connectivity/switching/strataxgs/bcm78920-series)
18. []{#ref-18}**会议报告** Mohan Kalkunte、Asad Khamisy，[Tomahawk Ultra – Ultra Low Latency, High Bandwidth Ethernet Switch for HPC & AI/ML applications](https://hc2025.hotchips.org/assets/program/conference/day1/TU-HotChips-2025-Final-2025-08-25-v1.pdf)，Hot Chips，2025
19. []{#ref-19}**会议报告** Mohan Kalkunte，[High Performance Ethernet Solutions for HPC/AI Clusters](https://mug.mvapich.cse.ohio-state.edu/static/media/mug/presentations/25/mug25-High-Performance-Ethernet.pdf#page=6)，MUG，2025
20. []{#ref-20}**主题演讲** 徐直军，[以开创的超节点互联技术，引领AI基础设施新范式](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)，华为全联接大会，2025
21. []{#ref-21}**技术规范** 灵衢社区，[架构 - 协议栈](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/architecture/protocol-stack.html)，灵衢®基础规范 2.1.0
22. []{#ref-22}**技术规范** 灵衢社区，[功能层 - Jetty概述](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/function-layer/basic-concepts/jetty/jetty-overview.html)，灵衢®基础规范 2.1.0
23. []{#ref-23}**技术规范** 灵衢社区，[功能层 - URMA异步访问](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/function-layer/urma-asynchronous-access.html)，灵衢®基础规范 2.1.0
24. []{#ref-24}**技术规范** 灵衢社区，[内存管理 - UMMU地址转换](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/memory-management/ummu-functions-and-working-process/ummu-address-translation.html)，灵衢®基础规范 2.1.0
25. []{#ref-25}**技术规范** 灵衢社区，[内存管理 - UMMU权限校验 - 一般要求](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/memory-management/ummu-functions-and-working-process/ummu-permission-check/general-requirements.html)，灵衢®基础规范 2.1.0
26. []{#ref-26}**产品图库** 华为，[Atlas 950 SuperPoD](https://info.support.huawei.com/computing/tools/gallery/enterprise/ascend-computing/detail?currentProduct=224&name=Atlas+950+SuperPoD)，2026
27. []{#ref-27}**组网指南** 华为云，[A5的组网拓扑](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html)，ModelArts
28. []{#ref-28}**产品资料** 华为云，[A5超节点介绍](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html)，ModelArts
29. []{#ref-29}**发布报道** C114通信网，[中国移动研究院推出商用智算卡间互联全向智感（OISA）IP，构建开放智算互联新生态](https://www.c114.com.cn/news/118/a1309911.html)，2026
30. []{#ref-30}**会议报告** Krishnan Geeyarpuram，[Building Custom AI Infrastructure with NVLink Fusion](https://hoti.org/assets/slides/2025_08_21_day2_Invited_talk_NVIDIA_NVLink_Fusion.pdf)，Hot Interconnects，2025
