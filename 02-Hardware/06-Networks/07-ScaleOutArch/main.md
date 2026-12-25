<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.7 Scale-Out 网络架构

::: {.source-credit}
By 张万豪, ZOMI
:::

给 16,384 个计算端点铺 49,152 条全双工链路，能建出两张截然不同的网。一张网把端点接入三层交换机，最远走 6 条链路。另一张网把端点排成 $32\times32\times16$ 的立体网格，再把三个方向的首尾接起来，最远要走 40 条链路。如果任务只和相邻芯片交换数据，第二张网却可以一步直达。决定这次传输快慢的，是线怎样接，以及数据要去哪里。

在[大模型通信负载](../01-NetworkModel/section.qmd)中，我们算出了需要传送的字节数。现在把这些字节放回**物理网络拓扑**（Physical Network Topology）。沿 @fig-so-goals 左路走，服务器把数据交给独立交换机。沿右路走，计算芯片本身带有通向近邻的端口。Dragonfly 则把很多端点接到一组路由器上，再让各组直接相连。在 HPC 文献里，从路由器的角度看，它也常归入直接网络。

![先看谁负责转发，再看端点接到哪里、哪些连接可以重配。Dragonfly 一行分别标出端点接入和路由器组间连接](images/topology-map.png){#fig-so-goals}

图下方的两种操作可以叠加在已有网络上。把同位置的网卡接到同一组交换机，改变的是端点接入。把光路从一对机柜改接到另一对机柜，改变的是物理邻接关系。后面会看到，NVIDIA 的 Rail 优化和 Google 的光交换分别利用了这两种自由度。

## Scale-Out 硬件架构

把两张 GPU 放进同一个 Scale-Up 域，它们可以经专用互联访问彼此的数据。把其中一张移到另一个域，即使两张卡物理上只隔一个机柜，数据也可能要离开加速器互联，先到网络接口卡（NIC），再进入由多级交换机构成的 **Scale-Out 网络**。从这里开始，同一条上行链路可能承载几十张卡的流量。

### 从计算节点到数据中心

从 @fig-so-fabric 底部往上看。每个计算节点里的绿色交换机连接本地 GPU，蓝色和青色 NIC 把不同位置的 GPU 接入外部网络。对于采用独立网卡的 NPU 集群，也可以按加速器、主机 I/O、网卡和交换机逐段检查。若计算芯片集成了网络接口，就从芯片的出网端口开始计数。直接面对端点的交换机称为 Leaf，多台 Leaf 通过 Spine 互通，更上层的 Core 或 Super-Spine 再连接不同的交换机组。图中虚线框称为可扩展单元（Scalable Unit，SU），工程上可以把计算设备、接入交换机和布线按一组来规划、安装与验收。

![从 Scale-Up 域到跨 SU 的计算网络。颜色区分两组接入路径，省略了部分端口和链路](images/fabric.png){#fig-so-fabric}

**服务器、超节点、机柜和 SU 分别描述不同的边界。** 服务器按主机组织计算资源，机柜按空间、供电和散热安装设备。超节点强调一组加速器能在同一个高速域内协作，可以覆盖服务器内的多张板卡，也可以跨计算托盘甚至跨柜。SU 则围绕集群部署来划分，可能把多个独立高速域组织在一起。

以八卡 HGX H100 平台为例，服务器内部的 GPU 通过 NVLink 和 NVSwitch 互联。具体到 DGX H100，NVIDIA 给出的[计算与管理机柜布局](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/dgx-superpod-architecture.html) [[1]](#ref-1) 中，一个计算机柜可放四台系统。这四台系统仍有各自的高速域。两台服务器即使上下相邻，彼此的 GPU 通信也要考虑出机链路。

再走到一台 DGX H100 背后。对照 NVIDIA 的[后面板原图 4](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html#figure-4) [[2]](#ref-2) 看 @fig-so-h100 上半部，中间一排有四个 OSFP 插笼，每个放入一个双端口收发器，合计八路计算连接。两翼各有一组带内管理和存储接口。靠下单独标出的 OOB 接到基板管理控制器（BMC），主机操作系统还没启动时就能访问它。

把中间八路分别接到八台 Leaf，再给下一台服务器重复这套接线。@fig-so-h100 下半部省去了中间两个 SU，每个 SU 只画出第一、第二和第八台 Leaf。沿第一台 Leaf 向下看，它汇聚了多台服务器的同一位置。沿它向上看，16 台 Spine 则由四个 SU 共享。这就是[原图 5 的 127 节点计算网络](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html#figure-5)中两种连线各自承担的任务。

![DGX H100 后面板与计算网。N0–N7 为示意编号，下方每条线表示一组接入或上行关系。依据 NVIDIA 图 4、5 绘制](images/h100-access.png){#fig-so-h100}

把高速域从服务器扩大到机柜，Scale-Out 接入点随之分散到各个托盘。DGX GB200 NVL72 [[3]](#ref-3) 的一个计算托盘装有两颗 GB200 Superchip，每颗含一颗 Grace CPU 和两颗 B200 GPU。18 个计算托盘共 $18\times4=72$ 张 GPU。另有 9 个 NVLink 交换托盘，每托盘 2 颗交换芯片，每张 GPU 各用一条链路连到这 18 颗芯片。这样，托盘内四张卡是一个物理安装单元，72 张卡才构成完整的高速互联域。

在 Pokiiri 的机柜实拍 [[4]](#ref-4)（[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)）中，@fig-so-rack 正面的两种托盘很容易区分。中间连续九层、面板较平整的是交换托盘，上方 10 层和下方 8 层带有密集接口和驱动器槽位的是计算托盘。机柜顶部另有管理交换设备。仅凭正面很容易漏看连接 GPU 的那张网，它的大量线缆都在背面。

![DGX GB200 机柜正面。摄影 Pokiiri，CC BY-SA 4.0，原图未改动](images/gb200-rack.jpg){#fig-so-rack width=33%}

取出其中一个计算托盘，对照原厂[正面图 3](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html#gb200-front-tray)与[背面图 4](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html#gb200-rear-tray)。面向机房的接线一侧可以找到计算、存储和管理接口，朝向柜内的一侧则通过盲插连接器接入 NVLink 线缆组件。再看[硬件框图 5](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html#gb200-tray-block)，就能把这两面接回同一张 GPU。

先在 @fig-so-tray 顶部找出前面板左右两翼的插笼。对照[端口类型与设备名](https://docs.nvidia.com/dgx/dgxgb200-user-guide/networking.html)，每侧下排两个青色标记对应 ConnectX-7 的 OSFP，上排两个蓝色标记对应同一张 BlueField-3 的两个 QSFP。两侧共四个计算插笼，恰好与 DGX H100 后面板中间那一排一样多。但这里每个插笼只有一个计算口，合计四路，H100 则有八路。

再从左侧的 G0 出发。向下沿九条青色线分别到九个交换托盘，每条线代表两条 NVLink，分别接入托盘里的两颗交换芯片。通过这些芯片，G0 能到达同柜的其他 GPU。向上经 NVLink-C2C 到本地 Grace 一侧，再经 PCIe 到 ConnectX-7，才到达跨柜计算网的入口。托盘的四张 ConnectX-7 各提供一路 NDR，另两张 BlueField-3（BF3）连接存储和带内管理网络。数跨柜计算带宽时，只加前四路。

![GB200 计算托盘的前面板和两条数据通路。R1–R4 为示意编号，底部展开柜内九个 NVLink 交换托盘，省略其余 17 个计算托盘](images/gb200-tray.png){#fig-so-tray}

在这套配置下，每个托盘有四条每个方向各 400 Gb/s 的计算网络链路，一柜的单向注入线速合计 $18\times4\times400=28\,800$ Gb/s，即 3.6 TB/s。8 个这样的机柜组成一个 SU [[5]](#ref-5)，共 576 张 GPU，向外接入 576 路 NDR 端口。这个总和只说明所有源同时发出数据的上限。目的端能否接收、途中会不会争用，还取决于后面的交换层级。

### 网络平面与硬件数据通路

取独立单 SU 设计，源是第 1 柜某个托盘的 G0，目标是第 8 柜另一托盘的 G0。按 NVIDIA 的 [576 GPU 单 SU 原图 9](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576) [[6]](#ref-6)，两端都选第一路网卡。@fig-so-path 从左上角出发，经过 Leaf-01-01、任选的一台 Spine 和 Leaf-08-01，最后沿右侧向上写入目标 HBM。

![GB200 单 SU 内跨柜的一条可选数据路径。NIC 从 0 编号，Rail 从 1 编号，图中选取 Spine 03](images/path.png){#fig-so-path width=88%}

网卡从源 GPU 的显存读取数据，网络送到对端后，目标网卡再写入目标显存。支持 GPUDirect RDMA 的平台 [[7]](#ref-7) 可以省去经主机内存暂存整份数据的过程。沿图中的路径看，C2C、PCIe、两个网卡和中间四条网络链路仍要承载这些字节。

若传的是 $4096\times6144$ 个 BF16 激活值，共 48 MB。沿用 6.1 的口径，容量按 $1\ \mathrm{KB}=2^{10}$ B、$1\ \mathrm{MB}=2^{20}$ B、$1\ \mathrm{GB}=2^{30}$ B 换算，Gb/s、GB/s 和 TB/s 按十进制换算。假设端口有效载荷占线速的 90%，400 Gb/s 对应 $400/8\times0.9=45$ GB/s，光把数据送出这个端口就要约 1.118 ms。

一笔长消息经过四段串联网络链路，后续分组可以跟着前面的分组在不同链路上同时传输。把首包的端侧开销、传播与逐跳转发延迟合记为 $\alpha_P$，无竞争下，大消息的流水传输时间近似为

$$
T_P \simeq \alpha_P+\frac{V}{\min_{e\in P} C_e}.
$$

这里 $V$ 是有效字节数，$C_e$ 是路径上各段同方向的有效字节率。路径加长会增加首包延迟和排队机会，把 1.118 ms 乘上四会重复计算流水中重叠的时间。若数据必须全部落地再由另一张 GPU 转发，两阶段的时间就可能要相加。

**同一组设备还有多套网络。** 计算网络（Compute Fabric）承载 GPU 之间的东西向通信。Storage Fabric 负责训练数据、模型加载和 Checkpoint。带内管理网络连接主机操作系统、调度与集群服务，带外管理网络（OOB）让运维人员在主机系统失效时仍能访问 BMC、电源等设备。再加上机柜内的 NVLink，GB200 参考架构 [[6]](#ref-6) 共区分五种功能，实际铺设四套物理网络，存储和带内管理共享以太网。

不同系统可以把相同功能分配给不同接口。HGX AI Factory 的 Spectrum-X 参考设计 [[8]](#ref-8) 用 BlueField-3 SuperNIC 接入计算网。认清设备接入哪个平面，才能确定一次跨节点传输会占用哪些端口。

## 数据中心交换网络拓扑

先把 GPU 换成普通服务器。一个机柜能接多少台机器，取决于接入交换机有多少下行口。数十个机柜能否同时向外发数据，则取决于机柜上方如何汇聚、每一层留了多少并行路径。这两个问题贯穿了从企业数据中心到万卡集群的组网设计。

### 传统三层网络与 Leaf-Spine

最简单的**星形网络**（Star）把所有端点接在一台中心交换机上。任意两个端点之间都只经过一台交换机、两条物理链路。端点数超过设备端口数，或者一次设备故障不能影响全网，就需要把接入分散到多台设备上。

先看 @fig-so-dc 左侧。传统数据中心在每个机柜附近部署接入交换机（Access），机架顶部的设备也称 ToR。汇聚层（Aggregation）把一批接入交换机组织成一个模块，核心层（Core）连接多个模块，并通过边界设备通向其他网络。Cisco 的 VMDC 2.1 架构 [[9]](#ref-9) 还在汇聚与核心交界处接入共享服务。汇聚层让核心只需面对每个模块的一组出口，无须为每个机柜单独配线。

![从传统三层到两层 Leaf-Spine。橙线追踪同一对虚拟机之间的一条可选路径，灰线保留其他物理连接。依据 Cisco ACI 白皮书图 1、2 简化](images/dc-evolution.png){#fig-so-dc}

客户端从外部访问服务器，请求和响应主要在边界与服务器之间往返，这类流量称为**南北向流量**（North-South）。如果各机柜的峰值错开，汇聚出口可以小于所有接入带宽之和。代价是多个机柜同时满速外发时，它们要争用同一批上行。

虚拟机迁移以后，原本在一台服务器内完成的调用可能要跨机柜。一次搜索还可能同时访问许多缓存和存储分片。此类服务器之间的**东西向流量**（East-West）在物理网络上走多远，取决于这些服务落在哪里。沿左图从 VM 0 出发，到 VM 1 经过三台交换机，到 VM 3 则要上到 Core，经过五台。每跨一个模块，就多占用一段两边共同依赖的汇聚容量。

Cisco ACI [[10]](#ref-10) 的两层接法见右图。所有 Leaf 都连到所有 Spine。只要源、目的分属不同 Leaf，无论在哪两个机柜，路径都经过入口 Leaf、一台 Spine 和出口 Leaf。图中有三条等长最短路。跳数一致减少了部署位置造成的路径差异，实际时延仍会受线长、负载和排队影响。

假设有 32 台 Leaf，原来各用 8 条 400 Gb/s 上行连接 8 台 Spine。每台 Leaf 若还留着 4 个端口，就能再加 4 台 Spine，向每台新设备各铺一条线。新增 $32\times4=128$ 条链路后，每台 Leaf 的上行从 3.2 增到 4.8 Tb/s。若原来的 32 台 Leaf 已经满口，只在机房里摆进四台交换机，并不能增加这 1.6 Tb/s。

**Meta 的通用网络与训练后端。** @fig-so-meta 上半部按 Meta 2014 年公开的通用数据中心 Fabric [[11]](#ref-11) 绘制。图中每个 Pod 有 48 台 ToR，每台有四个上联方向，分别接入四台 Fabric Switch（FS）。每台 FS 只连接自己所在平面的所有 Spine。沿青线看，Pod 1 和 Pod 2 的 FS 0 可以通过平面 0 的任一台 Spine 互通。增加服务器时复制 Pod，增加跨 Pod 带宽时向四个平面增配 Spine，单个平面最多规划 48 台。

![Meta 通用数据中心 Fabric 与训练后端。上图抽出两个 Pod，下图按三个建设阶段展开，最右侧每个 AI Zone 只画一条代表性分支](images/meta-fabric.png){#fig-so-meta}

再看下半部。Meta 的训练后端 [[12]](#ref-12) 起初只用一台中心交换机连少数 AI 机柜。规模增大后，机柜训练交换机 RTSW 用铜缆接主机，再用单模光纤接多台集群训练交换机 CTSW。前者承担 Leaf 的角色，后者承担 Spine 的角色，两层 Clos 构成一个 AI Zone。两柜之间的传输只需上到 CTSW。

单个 Zone 放不下整个作业时，Meta 又在 CTSW 之上加了一层 ATSW。同一份数据跨 Zone 要依次经过 RTSW、CTSW、ATSW、CTSW、RTSW。Zone 内按无阻塞目标建设，Zone 间有意保留超额订阅。调度器于是尽量把通信密集的节点放在同一个 Zone，让较少的字节经过 ATSW。这里多铺上行和调整作业位置，解决的是同一处带宽限制。

### Clos 与 Fat-Tree 的组网原理

单台 $k$ 口交换机能接 $k$ 个端点。要再接更多端点，可以把输入和输出分别放在两侧，中间提供多条并行交换路径，这就是 Clos 的基本构造。在双向链路上，让同一批交换机兼做入口和出口，就得到折叠 Clos（Folded Clos）。一条跨 Leaf 路径依次通过入口 Leaf、Spine、出口 Leaf，共经历三级转发，物理上只用了两层设备。

先只接四个端点。@fig-so-four 左边的 A 要发给 C，B 要发给 D。假设每条链路单向都能跑 400 Gb/s，两条流都选 Spine 0 时，Leaf 0 到 Spine 0 的上行和 Spine 0 到 Leaf 1 的下行都要承受 800 Gb/s。旁边两条虚线明明空着，等量平分时每条流却只能拿到 200 Gb/s。

![四端点折叠 Clos。左边两条流共用一条上行和一条下行，右边为两条流各选一台 Spine](images/clos-routing.png){#fig-so-four}

右边只改 B 到 D 的选路。现在两条流各有一条独立上行和下行，可以同时跑满。两张图的端口数、二分带宽和最短路径长度完全相同。

Leaf-Spine 描述设备怎样分层，Clos 描述入口、出口怎样共享一组中间路径。把 Leaf 和 Spine 逐一相连得到典型的两层折叠 Clos。接下来用端口预算求这张网的规模上限。

交换芯片按指定速率工作时能够提供的端口数称为 Radix，记为 $k$。取 $k=64$、每口 $b=400$ Gb/s，全体端口同时接收的总速率为 25.6 Tb/s。同时把接收和发送相加则为 51.2 Tb/s。核对设备规格时，要确认交换容量的统计方向，还要确认高速端口拆分后能否在目标速率下同时工作。

端口数要按目标速率清点。将 @fig-so-qm 与 NVIDIA 的[产品面板](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html#figure-7)和端口手册 [[13]](#ref-13) 对照。QM9700 上下两排共 32 个 OSFP 插笼，每笼提供两路 400 Gb/s 连接。橙框中一路还可拆为两路 200 Gb/s，另一路维持 400 Gb/s。拆分（Breakout）增加了独立连接数，单笼总带宽仍为 800 Gb/s。

![QM9700 的插笼编号与拆分方式。下方只拆分第 5 个插笼的第一个 NDR 端口，管理接口从略](images/qm9700.png){#fig-so-qm}

因此后文按每条独立全双工链路计一次。交换机侧一只双端口模块、对侧两只单端口模块就可以连成两条链路。模块和线缆数量还取决于封装、分支和距离。

留出 $d$ 个下行端口接网卡、$u$ 个上行端口接上层交换机。如果上下行端口的单向速率分别为 $b_d,b_u$，**超额订阅比**（Oversubscription）为

$$
R_{\rm os}=\frac{d\,b_d}{u\,b_u},\qquad d+u\le k.
$$

这里比较的是同一批从端点进入 Leaf、再向上离开的流量。按 32 下、32 上分，下行和上行端口组各提供 12.8 Tb/s，比例为 1∶1。改成 48 下、16 上，19.2 Tb/s 的输入只有 6.4 Tb/s 的上行出口，比例为 3∶1。再改成 56 下、8 上，比例就变成 7∶1。接入量从 32 增到 56，外发能力却只剩原来的四分之一。

设端点实际注入速率为各自线速的 $\rho$，其中比例 $x$ 要离开本 Leaf。若各端口的载荷效率相同，上行总量不超限需要 $\rho x R_{\rm os}\le1$。所以 3∶1 网络上，即使端点满速发送，只要至少三分之二的字节留在本 Leaf，汇总上行仍够用。反过来，即使总量符合这个条件，流量集中在某个目的端口也会排队。后面 Rail 接线直接改变的就是 $x$ 和每个目的端口的负载。

假定端口等速，每台 Leaf 都用一条线连到每台 Spine。一台 Spine 最多接 $k$ 台 Leaf，$u$ 个上行需要 $u$ 台 Spine。设实际装了 $l$ 台 Leaf、接入 $N$ 个端点，计入端点接入线，每条全双工链路只数一次，有

$$
\begin{aligned}
l&=\lceil N/d\rceil\le k, & N_{\max}^{(2)}&=kd,\\
S_2&=l+u, & E_2&=N+lu.
\end{aligned}
$$

取 $d=u=k/2$，两层满配能接 $k^2/2$ 个端点。64 口交换机的上限是 2,048 个端点，用 64 台 Leaf、32 台 Spine。每对不同 Leaf 之间有 32 条等长最短路。若改成每对 Leaf、Spine 连接两条并行线，一台 Spine 最多接 32 台 Leaf，每台 Leaf 仍有 32 条上行，独立的 Spine 却只剩 16 台。端口总数相同，网络规模和故障影响都变了。

回到每对交换机只连一条线的 64 口设计。继续添加第 65 台 Leaf 会发生什么？每台 Spine 已用完 64 个端口，新增一台 Spine 也只能提供一组新的中间路径，原有的 64 台 Leaf 没有空闲上行接它。要保留相同的无超订阅接入，就需要把网络分组，让上层交换机的一个端口代表组内的一条出口。

**第三层把多个局部交换组连起来。** 胖树（Fat-Tree）的思想是让靠近根部的链路组具备足够的聚合带宽，常用多台并行交换机来实现。Al-Fares 等人 [[14]](#ref-14) 给出的 $k$ 叉胖树就是一种规则的三层折叠 Clos。先看 @fig-so-fat 中 $k=4$ 的小网络，从端点 0 出发，到 1 只需经过本 Leaf，到 2 要经过聚合交换机（Agg），到 12 则沿橙线经过 Core。

![四个 Pod 组成的四叉胖树。每台 Core 从每个 Pod 接一条线，橙色为 0 到 12 的一条最短路](images/fat-tree.png){#fig-so-fat}

令 $a=k/2$。每个 Pod 内有 $a$ 台 Leaf 和 $a$ 台聚合交换机，两层之间全互连。每台 Leaf 余下 $a$ 个端口接端点，一个 Pod 便容纳 $a^2$ 个端点。每台聚合交换机还有 $a$ 条上行，通往专属于该位置的 $a$ 台 Core。同一台 Core 从每个 Pod 只接一条线，因而最多连接 $k$ 个 Pod。逐层相乘可得

$$
\begin{aligned}
N_{\max}^{(3)} &= ka^2=k^3/4,\\
S_3 &= ka+ka+a^2=5k^2/4,\\
E_3 &= ka^2+ka^2+ka^2=3N_{\max}^{(3)}.
\end{aligned}
$$

最后一行的三项依次是端点到 Leaf、Leaf 到聚合层、聚合层到 Core。接入链路只占一个交换端口，交换机间链路占两个，满配时共占 $N+2(2N)=5N$ 个交换端口，与 $kS_3$ 一致。若所有链路都使用两端独立的光模块，需要 $6N$ 只。柜内改用铜缆、两个端口共用封装、长距离连接增加中间配线后，都要回到实际物料表重新计算。

**跳数与直径。** 以下把 NIC 之间经过的交换机台数记为 $H$，对应物理链路数 $H+1$。同 Leaf、同 Pod 不同 Leaf、跨 Pod 的最短路径分别经过 1、3、5 台交换机。网络直径是所有端点对最短距离的最大值，三层满配时为 6 条链路。绕路和故障后的最长实际路径可能更长。跨 Pod 时，源 Leaf 有 $a$ 种聚合层选择，每个选择又有 $a$ 种 Core 选择，所以有 $a^2$ 条最短路，但它们共享源端只有 $a$ 条的上行。

对任一源端点，从其余 $N-1$ 个端点中等概率选一个目的。满配时有 $a-1$ 个同 Leaf 目的、$a^2-a$ 个同 Pod 其他目的和 $N-a^2$ 个跨 Pod 目的。每条路径至少经过一台交换机，离开 Leaf 多两台，离开 Pod 再多两台，故

$$
\begin{aligned}
\mathbb E[H]&=1+2\Pr(H>1)+2\Pr(H>3)\\
&=1+2\frac{N-a}{N-1}+2\frac{N-a^2}{N-1}.
\end{aligned}
$$

真实任务的通信对很少均匀分布。若只在本 Leaf 内交换分片，实际平均值可以降到 1。若大部分字节跨 Pod，按字节加权的平均值又会接近 5。距离影响启动与转发开销，网络能否同时承载许多对通信，还得看把两边分开时有多少容量。

**二分带宽和无阻塞。** 将偶数个端点对半划分，允许交换机归入任一侧，求所有平衡划分中最小的跨割带宽，得到二分带宽（Bisection Bandwidth）。按单向计，$N/2$ 个端点同时向另一半各发 $b$，最多需要 $Nb/2$。满配、等速的上述胖树可提供这一容量。64 口三层胖树接入 65,536 个端点，按 400 Gb/s 计算，单向全二分带宽为 13.1072 Pb/s。双向同时传输的合计另乘二。

可达只要求存在路径。物理全连接要求每对端点直接相连，需要 $N(N-1)/2$ 条线。全二分带宽描述割的容量。@fig-so-four 的两条流说明，即使割上的总容量够用，选路也可能让一半容量闲置。

对于上面每对 Leaf、Spine 只有一条等速链路的两层 Clos，若每个输入端口和输出端口各至多使用一次，$d$ 个下行配 $d$ 个上行就能为任意一一配对找到满速路由。关键在于允许重排已有路径。这叫**可重排无阻塞**。部署时还要问，选路算法能否找到这种分配，是否允许改变已经建立的路径。

::: {.callout-note collapse="true" title="为什么 d 台 Spine 足以承载任意一一配对？"}

把每台 Leaf 拆成发送和接收两个副本，左边只发，右边只收。每个跨 Leaf 连接画一条边。同一对 Leaf 之间可以有多条边，所以得到的是二分多重图。每个顶点至多连 $d$ 条边。同 Leaf 的通信不占上行，可以先拿掉。

左右两侧的总度相等，顶点数也相等。将两侧不足 $d$ 的位置逐一配成虚边，直至每个顶点都有 $d$ 条边。左侧任取 $s$ 个顶点，共有 $ds$ 条边通向右侧。右侧每个顶点最多接住 $d$ 条，因而至少有 $s$ 个不同的邻居。根据 Hall 婚配定理，这张图存在一组覆盖所有顶点的完美匹配。

取走这组匹配，余图每个顶点的度都少一。重复下去，恰好分出 $d$ 组匹配。删除虚边后让每组使用一台 Spine，同一台 Leaf 在这台 Spine 上至多发一次、收一次，恰好符合全双工端口的限制。

如果要求保持已有连接不动，新连接到达时，源侧和目的侧最多各有 $d-1$ 个中间选择被占用，提供 $2d-1$ 个中间选择即可保证至少一个空闲。这个经典电路交换条件不能直接当作分组网络的吞吐保证。
:::

### 千卡、万卡与十万卡集群扩展

回到 @fig-so-h100 中的接入设计，四个 SU 原本各有 32 个节点位置。为了接入统一网络管理平台 UFM，实际留出一个节点位置。NVIDIA 表 4 [[2]](#ref-2) 列出 127 台 DGX、1,016 张 GPU、32 台 Leaf、16 台 Spine。计算端口和 UFM 共用 $127\times8+4=1\,020$ 条接入连接，Leaf 到 Spine 则有 $32\times16\times2=1\,024$ 条。空出的连接不会让上层网络自动缩小。

原图中一条 Leaf 到 Spine 的连线代表两条 NDR。对每台 Leaf 而言，上行正好是 $16\times2=32$ 路。对每台 Spine 而言，来自四个 SU 的连接是 $32\times2=64$ 路。分别从两端数一次，可以交叉检查有没有把并行链路漏掉。

GB200 把接入单位换成了托盘。把 @fig-so-gb 左侧与[独立单 SU 原图 9](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-576) 对照，4 个 Rail 各有 8 台 Leaf，每台 Leaf 对应一个机柜里的 18 个同位置网卡。每台 Leaf 向 9 台共享 Spine 各连两条线，恰好补足 18 条上行。于是 $32\times18=576$ 条接入对应 $9\times64=576$ 条上行，计算网络共有 41 台交换机和 1,152 条链路，不计管理接入。

![GB200 独立单 SU 与多 SU 的接线差异。彩色连线旁的乘积分别表示每台 Leaf 的上行分配和每组 Spine 的上行总数，依据 NVIDIA 图 9、10](images/gb200-scale.png){#fig-so-gb}

右侧的[9,216 GPU 多 SU 原图 10](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html#compute-fabric-scale) [[6]](#ref-6) 将每个 SU 拆成 4 个 Spine-Leaf Group（SLG），每组 8 台 Leaf、6 台 Spine。每对 Leaf、Spine 之间连 3 条线，每台 Spine 从下方收 $8\times3=24$ 条线，再向上接 24 条线。6 个 Spine 位置分别接入 6 个 Core Group。每个 SU 向每个 Core Group 提供 $4\times24=96$ 条连接。

设有 $s$ 个 SU，每台 Core 用 64 口接入 Spine。按公开的 2、4、8、16 SU 配置，每组需要 $96s/64$ 台 Core，六组合计 $9s$ 台。下表按 Leaf、Spine、Core 的顺序列出交换机台数，可与 NVIDIA 表 3 逐项核对。最后一列按单条 NDR 链路统计接入和各级互连，不含 UFM、存储和柜内 NVLink。独立单 SU 的两段各有 576 条，多 SU 的三段各有 $576s$ 条。

| 计算范围 | GPU | Leaf / Spine / Core | 总链路数 |
|:--|--:|:--|--:|
| NVL72 域 | 72 | 域内用 NVLink | 72 路待接入 |
| 独立 1 SU | 576 | 32 / 9 / 0 | 1,152 |
| 2 SU | 1,152 | 64 / 48 / 18 | 3,456 |
| 4 SU | 2,304 | 128 / 96 / 36 | 6,912 |
| 8 SU | 4,608 | 256 / 192 / 72 | 13,824 |
| 16 SU | 9,216 | 512 / 384 / 144 | 27,648 |

9,216 张 GPU 需要 1,040 台计算交换机和 27,648 条链路。若从独立单 SU 开始扩容，原来的 9 台共享 Spine 要切换到每 SU 24 台分组 Spine 的组织，配线位置也要改变。采购首批设备时就要考虑最终拓扑，尤其要预留跨排、跨机房的光纤路径。

从一台 Core 反推还能再检查一次。在 16 SU 设计里，每个 Core Group 有 24 台 Core，下面恰有 $16\times4=64$ 个 SLG。每组同一位置的 Spine 拿出 24 条上行，各接一台 Core。于是每台 Core 接到全部 64 个 SLG，每个 SLG 恰好占它一个端口。跨柜路径能否留在 SLG 内，就取决于两端如何接入这张网。

**为什么另一套 16 SU 设计能省下一层？** 对照 @fig-so-rubin 两边的底部。左边一台 Leaf 只接一个机柜的 18 个同位置网卡，同一个 Rail 覆盖八个机柜要用八台 Leaf。右边的 Rubin NVL8 Spectrum-X 参考架构 [[15]](#ref-15) 把 64 台八卡节点编为一个 SU，共 512 张 GPU。每台节点的八个计算口分给八台 Leaf，任一台 Leaf 都接齐这个 SU 的 64 台节点。这样，同一 Rail 内的另外 63 台节点只隔一台交换机。

![两套 16 SU 计算网的局部展开。左侧只画每个 SU 的第一个 SLG，右侧抽取第 1 和第 8 条 Rail。连线省略并行度，CG 表示 Core Group](images/rubin-fabric.png){#fig-so-rubin}

往上看 NVIDIA 的[Rubin 计算网原图 7](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/network-fabrics.html#rubin-spx-compute-fabric) [[16]](#ref-16)，所有 SU 共享 64 台 Spine。每个 [ConnectX-9](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/dgx-superpod-components.html) 计算接口最高 800 Gb/s。[图 8 的 SN6600](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/network-fabrics.html#rubin-spx-sn6600) 在这个速率下，64 个数据 OSFP 插笼提供 128 路以太网端口 [[17]](#ref-17)，足够一台 Leaf 分出 64 下、64 上。每台 Spine 从 $16\times8=128$ 台 Leaf 各收一条线，也恰好用完 128 口。

因此 8,192 张 GPU 只需 128 台 Leaf 和 64 台 Spine，接入与上行各 8,192 条。它正好达到 $128^2/2$ 的两层上限。同 SU 跨 Rail、跨 SU 同 Rail 都走 Leaf、Spine、Leaf。对比 GB200 时，端口速率影响每条链路传得多快，端口密度和接线分组才直接决定两端需要穿过几台交换机。

**扩到十万端点。** 先固定每个端点一条独立接入线。自动选层时优先选择能容纳全部端点的最少层级。为精确实现下行与上行之比 $r:1$，取 $u=\lfloor k/(r+1)\rfloor$、$d=ru$，不足一组的端口留空。三层网络仅在 Leaf 超额订阅，每个 Pod 最多放 $a=k/2$ 台 Leaf、固定放 $u$ 台聚合交换机，每台聚合交换机配 $a$ 条上行，Core 共 $au$ 台。已启用的 Pod 铺齐到 Core 的线，最后一台 Leaf 可以不满。

令 $l=\lceil N/d\rceil$、$m=\lceil l/a\rceil$，三层网络需要 $l+mu+au$ 台交换机和 $N+lu+mua$ 条链路。

取端点数为 100,000，64 口的 1∶1 三层网络无法容纳。改用 128 口，$d=u=a=64$，需要 1,563 台 Leaf、25 个 Pod、1,600 台聚合交换机。这里选择**预先装齐全部 $64^2=4\,096$ 台 Core**，每启用一个 Pod，就让它的 64 台聚合交换机各铺 64 条上行。每台 Core 此时只接了 25 个 Pod，还空着 103 个端口。

最后一个 Pod 只有 $1\,563-24\times64=27$ 台 Leaf，末台 Leaf 下挂 32 个端点，仍给这个 Pod 铺齐 4,096 条通往 Core 的线。于是接入、Leaf 上行、聚合上行分别是 100,000、100,032、102,400 条，合计 302,432 条独立链路。若仅交换机之间的 202,432 条链路都采用两端各一只独立光模块，就要 404,864 只。按需建设上层、共享双端口模块或在短距段采用铜缆，都会改变这份物料清单。

这份十万卡预算还假定每张卡独占一个端点。Meta 曾建设两套约 24K GPU 的集群 [[18]](#ref-18)，一套采用 RoCE，优先考虑部署速度，另一套采用 InfiniBand，优先考虑全二分带宽。更大规模的 Prometheus [[19]](#ref-19) 在楼内用多层以太网连接最多 20,736 张 GPU，再由后端聚合网络连接各楼，跨度从 2 km 到超过 100 km。它还用两个各有 36 张 GPU 的机柜组成一个 NVL72 域，每张 GPU 配两张 400 Gb/s 网卡。这里既不能把一柜当成一个域，也不能把十万张 GPU 当成十万个网络端点。

## 多样化计算网络拓扑

在交换网络里，服务器每多一条出网链路，通常也要在 Leaf 上多占一个端口。如果芯片能直接把数据交给下一颗芯片，或者一组路由器只用少量长线就能到达其他组，端口可以怎样重新分配？下面改用**端点之间经过的物理链路数**计跳。两台 NIC 经过一台 Leaf 算两跳，两颗直接相邻的芯片算一跳。

### Mesh 与 Torus 网络

把 16 颗芯片排成四行四列，先连接每行中的相邻芯片，再连接每列中的相邻芯片。@fig-so-mesh 左边的每行只需三条边，横纵合计 $2\times4\times3=24$ 条。内部芯片有东、西、南、北四个近邻，角上的芯片只有两个。沿同一行传送一份数据，不用先把它送到外部交换机。若要从一个角传到对角，沿途的芯片就得为它中转。

![从平面网格叠成立方体，再用回绕边闭合。蓝色高亮跨平面连接，橙色只画三条代表性的回绕边](images/mesh-torus.png){#fig-so-mesh}

把四张平面网格叠起来，相邻两层的相同坐标之间各加一条线。中图增加了 $3\times16=48$ 条跨层边，总数为 $4\times24+48=144$。内部芯片现在可以沿 $+X,-X,+Y,-Y,+Z,-Z$ 六个方向发送。将每条坐标线的两个端点相连，右图又增加 $3\times16=48$ 条回绕边，得到有 192 条链路的三维环面（Torus）。每颗芯片的六个近邻口全部用上。

**六个方向能提供多少带宽？** 若每个端口单向线速为 $b$，芯片能同时送往六个邻居的总速率上限是 $6b$。沿一个轴单向前进的那条边仍只有 $b$。摊开 $X\times Y\times Z$ 的长方体，垂直于 $X$ 轴的一个截面有 $YZ$ 条边，垂直于另两个轴则各有 $XZ$ 和 $XY$ 条。将环面沿 $X$ 轴对半切开还要切断回绕边，单向容量是 $2YZb$。所以在 $4\times4\times8$ 的环面上，沿长轴平分只有 32 条跨割边，沿任一短轴平分却有 64 条。相同的端口数并不能保证三个方向的整面带宽相同。

在边长为 $q$ 的 $d$ 维网格中，每个内部节点有 $2d$ 个近邻。Mesh 最远的两个角相距 $d(q-1)$ 跳。沿每个维度把首尾连起来，得到 Torus，任一维可从更短的一侧绕回，直径降至 $d\lfloor q/2\rfloor$。对于偶数 $q\ge4$，沿一个维度从中间对半切开，Mesh 切断 $q^{d-1}$ 条边，Torus 还要切开回绕边，共 $2q^{d-1}$ 条。端点数却按 $q^d$ 增长，跨越这个切面的平均每端点带宽会随边长增加而下降。

例如把 64 个节点排成 $4\times4\times4$。从坐标 $(0,0,0)$ 到 $(3,3,3)$，Mesh 要沿三个轴各走三步。换成 Torus，每个轴都能反向绕一步，三步就到。此时最远的点变成 $(2,2,2)$，要走六步。沿任一轴切成两半，跨割链路从 16 条增至 32 条。若每条链路都与一个注入端口等速，后者正好够一侧的 32 个节点同时向外发。把边长翻倍到 8，跨割链路增至 128 条，一侧却有 256 个节点，传完相同的每节点数据量至少需要两倍的时间。

若每个目的端点等概率出现，还可以直接算出平均距离。令第 $i$ 维长度为偶数 $q_i$，$N=\prod_i q_i$。在一条直线上，相距 $j$ 的有序坐标对有 $2(q_i-j)$ 个。把距离乘上对数再除以 $q_i^2$，就得到这一维的平均贡献。闭环后，除自身和正对面外，每种最短距离各有两个目的。各维相加，再去掉源与目的相同的样本，得到

$$
\begin{aligned}
\bar H_{\rm mesh}
&=\frac{N}{N-1}\sum_i\frac{q_i^2-1}{3q_i},\\
\bar H_{\rm torus}
&=\frac{N}{N-1}\sum_i\frac{q_i}{4}.
\end{aligned}
$$

回到 64 颗芯片的例子。闭环增加了三分之一的链路，直径从 9 降到 6，平均最短距离从 3.81 降到 3.05。对只访问原有近邻的任务，增加的回绕边并不会缩短那一跳。

Google TPU v4 [[20]](#ref-20) 把这类近邻连接做进专用加速器互联 ICI。@fig-so-racks 只有整套 4,096 芯片系统的八分之一。每柜有 64 颗芯片，组成一个 $4\times4\times4$ 的立方体。这里的转发由专用互联控制器承担。其他系统也可以用 FPGA 或 ASIC 路由器构造近邻网络。与前面从 GPU 经 PCIe 到 NIC 的路径相比，端点和转发设备的边界已经改变。

![一套 TPU v4 系统的 64 个机柜中的 8 个。Jouppi 等，图 3，CC BY 4.0](images/tpu-racks.png){#fig-so-racks width=82%}

Google Cloud 的 TPU v4 [[21]](#ref-21) 和 v5p [[22]](#ref-22) 文档都把完整立方体组成的三维环面与没有回绕的小分区分开描述。以 v5p 为例，规格表中每芯片 ICI 双向合计为 1,200 GB/s，另外列出的数据中心网络（DCN）为 50 Gb/s。前者连接计算近邻，后者通向更大的数据中心网络。两项规格的统计方向和单位不同，应分别核算。

NVIDIA 的外部交换网把中转工作交给独立设备，换一组服务器通常仍可沿原有 Leaf 和 Spine 互通。TPU 把规则的近邻关系直接做进芯片互联，可以在片间布置大量短线。代价是作业需要一个形状合适的计算分区，远距离数据也会占用中间芯片的互联资源。两者对比的是组织物理连接的办法，ICI 的边界与 GPU 经 NIC 出域的边界并不重合。

### Dragonfly 网络

**Dragonfly 用整个组提供远距离端口。** Kim 等人 [[23]](#ref-23) 把一组路由器看成一个高端口数的虚拟路由器。设组内有 $a$ 台路由器，每台连 $p$ 个计算端点，拿出 $a-1$ 个端口与组内其他路由器全互连，再拿出 $h$ 个端口做全局连接。这样每台只需 $p+a-1+h$ 个端口，整个组却有 $ah$ 个全局端口。若每对组之间恰有一条直连，最多有 $ah+1$ 个组，容纳 $ap(ah+1)$ 个端点。

@fig-so-dragon 取原论文图 5 的 $a=4,p=h=2$，每台路由器有 7 个端口，9 组共接 72 个端点。源路由器 R0 没有去目标组的直连线，就在组内先走到 R1，经过一条全局链路到对侧 R2，再走到 R3。这条路径有三段路由器间链路，加两端接入共五跳，其中只有一段跨组。若两个组之间突然产生大量通信，它们之间的直连便可能饱和。借第三组绕行能分担热点，代价是占用第二条全局链路。

![Dragonfly 两个组之间的最短路径。蓝色方块为路由器，橙色为组内转发，青色为组间直连，省略了到其他组的线](images/dragonfly.png){#fig-so-dragon}

现在清点全部九个组的线缆。每组的四台路由器之间需要六条短线，九组共 54 条。组间每对只布一条长线，全网需要 $9\times8/2=36$ 条，另有 72 条端点接入。若每个端点都要同时向组外注入一份线速流量，这个例子的每组八个全局端口在总量上刚好够用。相比为每个端点安排一条独立的长距上行，组间直连让一条长线同时终结在两个计算组，省去中间的远端汇聚点。实际节省多少取决于哪些链路必须用光纤，以及每对组要铺几条并行线。

端口总量够用也可能有热点。让组 0 的八个端点同时向组 1 发送，每个端点都以 $b$ 注入。若只用两组间速率为 $b$ 的直连，均分时每端点只有 $b/8$。若目的均匀分到其余八组，八条全局链路才有机会同时工作。对于偶数个组 $g$，沿整组平分时有 $g^2/4$ 条跨割全局链路。这个切面回答的是两半之间共有多少容量，无法保证一对热门组能独占它。

**实际机柜如何分组？** NERSC 的 Perlmutter [[24]](#ref-24) 采用 Slingshot。一个 GPU 机柜有 32 块交换板，分成两个各有 16 块板的 Dragonfly 组。节点到交换机用 L0 铜缆，组内 L1 铜缆把每对交换机直接相连，每对有四条链路。跨组的 L2 使用光缆。于是同柜内也可能有跨组光路。前面的单链路算例便于清点端口，不能直接当作 Perlmutter 的物料表。

### 光交换与可重构拓扑

Google 有两种容易混淆的网络。沿 @fig-so-google 左边从服务器机柜往上看，Jupiter 面对的是不同业务共享的数据中心。右边从一颗芯片出发，TPU Pod 面对的是计算分区内的近邻。两边都可以引入光路交换机（Optical Circuit Switch，OCS），但它们改接的对象相差很大。

![左侧为早期 Jupiter 的多级 Clos，右侧为 TPU v4 两个立方体的局部连接。橙线仅示意一个维度的边界端口](images/jupiter-ici.png){#fig-so-google}

**Jupiter 改变汇聚块之间的容量。** Google 在 Jupiter Rising [[25]](#ref-25) 中总结了五代数据中心网络。早期 Jupiter 用多级 Clos 把机柜组织成汇聚块，再用多个 Spine Block 提供块间路径。服务器从 A 块访问 B 块时，先在 A 内向上汇聚，经选定的 Spine Block 到 B，再向下到达目的机柜。规则布线让不同块之间都有多条等价路径，但每条跨块路径都要在中间层再占一组端口。

后续 Jupiter Evolving [[26]](#ref-26) 的重构对象是汇聚块之间的连接。块内部仍有分组交换机，块间则由光交换层配置直连容量。以 @fig-so-ocs 为例，每块最多拿出四个光端口。左边三对汇聚块各分两条电路。右边 A 到 B 的需求上升，从 A–C 和 B–C 各取回一条电路，空出的 A、B 端口正好再接一条 A–B，C 则有两个空闲端口。

![三块之间的光电路再分配。数字表示并行电路数，线宽表示分配给该对汇聚块的容量](images/ocs.png){#fig-so-ocs width=94%}

如果 A 和 B 之间的直连不够，也可以经 C 中转。Google 论文报告的生产流量中，约 60% 直接到达目的块，其余经过一个中间块，平均块间距离为 $0.6+0.4\times2=1.4$ 跳。这个数字以汇聚块为单位，块内部的交换转发没有算进去。固定光路时分配直达和中转流量，改变的是选路。把原先通向 C 的两个端口接到一起，改变的才是物理拓扑。

**TPU 改变芯片的近邻。** 回到 @fig-so-google 右边，立方体内部的短线保持固定，走到边界的链路可以接回自身，也可以通向别的立方体。

一个立方体有六个面，每面向外提供 $4\times4=16$ 条连接。@fig-so-cube 上半部用不同颜色区分三个维度，下半部把同一维度相对的两个面接到相应的 OCS。按维度和面内位置分组，一共需要 $3\times16=48$ 个光交换位置。每个位置从 64 个立方体各取一对端口，合计 128 个数据端口。

![TPU v4 的立方体边界与分维度光交换。每种颜色表示一个维度的 16 台 OCS。Jouppi 等，图 1，CC BY 4.0](images/tpu-cube.png){#fig-so-cube width=55%}

OCS 建立的是输入与输出之间持续一段时间的光路。把相对的面接回本柜，可以闭合一个小环面；接向相邻机柜，则可以拼成更大的作业分区。Zu 等人 [[27]](#ref-27) 还分析了这种接法的共同故障域。一台 OCS 故障可能同时影响多个立方体上同一维度、同一位置的链路。选择可用的计算块时，控制系统还要检查它们之间能否拼出可用路径。

如果一条回绕边把长轴末端接回原来的同一行，跨越长轴中部的流量仍集中在少量切面上。让部分回绕边错开行或平面，就给这些流量增加了借其他方向绕行的机会。@fig-so-twist 左侧用二维示意三维网络，红色虚线代表保留的电连接，蓝色回绕线改变了邻接关系。这种接法称为 Twisted Torus。右侧的 TPU v4 稳态 All-to-All 测量 [[20]](#ref-20) 给出了两种分区的结果。在 $4\times4\times8$ 的分区上，每芯片吞吐从 40.0 增至 65.4 GB/s，在 $4\times8\times8$ 上则从 39.6 增至 51.7 GB/s。两种形状收益不同，不能用同一个比例换算整个训练任务的加速比。

![普通与扭转环面的回绕边及两种分区的实测吞吐。蓝柱为实测，红框标出距理想值的差额。Jouppi 等，图 5、6，CC BY 4.0](images/tpu-twist.png){#fig-so-twist}

**把七种接法放在一起比较。** 下表统一从一个计算端点数到另一个计算端点，计入两端的接入线。假定链路等速，讨论最短路。传统三层以两个汇聚模块共用核心为例，Dragonfly 按每对组至少一条直连计算。

| 接法 | 典型或最远链路数 | 扩容时增加的资源 | 首先检查的约束与使用场景 |
|:--|:--|:--|:--|
| Star | 2 | 中心端口和接入线 | 小集群受中心设备容量与故障影响 |
| 三层数据中心 | 跨模块 6 | 汇聚模块、核心出口 | 企业机房按模块扩建，跨模块争用上行 |
| Leaf-Spine | 跨 Leaf 4 | 每增一台 Spine 要连遍 Leaf | 多租户东西向通信，受两端端口数限制 |
| 三层胖树 | 跨 Pod 6 | Pod、并行上行和 Core | 大规模 GPU 交换，满配可提供全二分带宽 |
| Mesh | $d(q-1)$ | 边长为 $q$ 的网格向外加行或平面 | 局部计算，远端流量占用中间节点 |
| Torus | $d\lfloor q/2\rfloor$ | 近邻端口和各维回绕线 | 规则计算分区，长轴的二分容量偏小 |
| Dragonfly | 跨组至多 5 | 路由器组、到旧组的全局链路 | HPC，组对热点可能先耗尽直连 |

表中几种接法可以组合。两层 Leaf-Spine 可以按胖树的容量原则布线，Torus 的回绕边也可以通过 OCS 建立。比较代价时，要把接入端口、转发设备和长距离线路分开计数。

**实验一　不同物理拓扑的扩展能力。** 保持默认的 16,384 个端点，先看结构图，再从表格横向比较。交换网络按指定 Radix 清点交换机端口，Mesh 与 Torus 按每颗计算芯片的四个或六个近邻口计，Dragonfly 则给组内、组间和接入分别预留路由器端口。直连网络的一颗芯片、一个网卡端点和一台交换机代表不同的物理成本。

<iframe src="labs/scale.html" title="实验一　物理拓扑的规模、链路、距离和二分带宽" width="100%" height="2180" style="border:0"></iframe>

[独立打开拓扑实验](labs/scale.html)，先把端点数从 1,024 拉到 2,048，再到 4,096。64 口、1∶1 的 Leaf-Spine 在第二档用尽每台 Spine 的 64 个端口。下一档切到三层，自动选层模型一次配齐 1,024 台 Core，设备曲线会跳升。把端口速率从 400 调到 800 Gb/s，二分带宽翻倍，接入规模不变。改用 128 口，4,096 个端点则可以回到两层。

再把端点数调回 16,384，固定 64 口、1∶1。三层胖树的平均距离为 5.87 跳，直径为 6。切到三维 Torus，芯片分成 $32\times32\times16$，平均距离为 20.00 跳，直径为 40。两者都有 $3N=49\,152$ 条链路，原因不同。胖树有三段各 $N$ 条连线，环面有 $6N$ 个近邻端口，两端配成一条线。沿最长维度切开环面只穿过 $2\times32\times16=1\,024$ 条边，胖树的最小平衡割却有 8,192 条。将两种端口都设为 400 Gb/s，差距恰好八倍。这个对照单独考察布线，没有假定芯片口和交换机口的成本相同。

最后选 Dragonfly，保持每组 16 台路由器，每台 8 个端点口、15 个组内口、最多 8 个全局口。128 组之间每对拉一条线，整组对半切开有 $64^2=4\,096$ 条边。规模再翻一倍，每组需要 255 条全局连接，现有 128 个全局口放不下。实验只画能实际接出的点。图中的二分值按单向线速计算，各类型的速率可独立调整，平均距离按不同端点的有序对等权统计。

## AI 集群网络的拓扑优化

把一张现成的 Clos 接线图交给装机团队，仍有一个问题没有确定。一台八卡服务器引出的八路计算连接，是就近接到同一台 Leaf，还是分别接入八台 Leaf？换一种分配，交换机数量可以完全不变，跨 Spine 的字节数却会改变。

### Rail-Optimized 与 Rail-Only

看 @fig-so-alignment 的左半边。两台服务器各有四张 GPU，G0 优先使用与自己 I/O 路径相近的 N0，其余依此类推。按主机位置布线时，节点 0 的 N0、N1 接到 Leaf 0，节点 1 的 N0、N1 接到 Leaf 2。两台服务器的 G0 交换梯度，需要先上 Spine。即使 G0 和 G1 物理上共用 Leaf，它们彼此通信往往已有更快的机内 Scale-Up 路径。

![相同的两台四卡节点。左侧按主机接入，右侧按 GPU 与 NIC 的位置重新接线，保留上层互通](images/rail-alignment.png){#fig-so-alignment}

沿右图的青色连线看，两端的 N0 接到同一台 Leaf，构成 Rail 0。其余三组网卡各占一条 Rail。现在 G0 到对端 G0 只经一台交换机，G0 到对端 G2 则要经过 Rail 0 的 Leaf、某台 Spine 和 Rail 2 的 Leaf。这样的 **Rail-Optimized** 接入仍然可以用 Clos 作为上层网络。Rail 描述的是一组对应位置的网络接口及其连接关系，可以由一台 Leaf 实现，也可以跨越多台交换机。

**为什么对应位置会经常通信？** 假设四卡共同计算一个模型副本，每张卡负责不同的参数分片。第二个副本按相同顺序放置，两个副本同步第 0 份梯度时，通信双方自然是两台服务器上的 G0。若调度器在第二台服务器上把分片顺序循环移动一位，通信双方就变成 G0 与 G1。两种放置使用完全相同的模型、并行度和网线，第二种却让每份梯度都要经过上层。

NVIDIA 的 H100 SuperPOD [[2]](#ref-2) 在胖树上按位置对齐八组接口。GB200 [[6]](#ref-6) 把四个计算接口位置映射到四个 SLG，HGX Spectrum-X [[8]](#ref-8) 也在 Leaf-Spine 上采用 Rail 优化。这三份参考设计说明同一种接入思路可以配合不同的交换层级和链路技术。

Wang 等人的 Rail-only 研究 [[28]](#ref-28) 给出了一幅能看清这种规律的流量矩阵。@fig-so-map 的行列都是 GPU 编号。左侧深色小方块对应高速域内的张量并行通信，较远的浅色斜带把不同域中相同位置的 GPU 连在一起。右侧扩大到四个流水段后，又能看到流水段之间的依赖。网络工程师可以沿这些条带选出最值得对齐的一批端点。

![GPT-1T 的通信矩阵。左侧放大一个流水段，右侧覆盖四个流水段。Wang 等，图 3，CC BY 4.0](images/rail-map.png){#fig-so-map width=82%}

在真实机器上，要让这些条带留在目标 Rail，既要核对逻辑 rank 对应哪张 GPU，也要核对这张 GPU 实际使用哪个 NIC。跨 CPU 根复合体访问一张看似空闲的网卡，可能先在主机侧付出额外代价。即使网卡选择正确，还要问同一 Rail 的两个端点是否落在同一个 Leaf 或 SLG。

**同一条 Rail 究竟有多长？** 回到 @fig-so-gb 的多 SU 设计，固定源为 SU 1、第 1 柜、第一个托盘的 R1 接口。先找机柜和 Rail 决定的 Leaf，再找所在 SLG，最后看两边的 Spine 能否在同一 Core Group 相遇。@fig-so-routes 四幅图都从左下角的 A 出发，每个小组内的 A、B 代表第 1 柜的两个计算托盘，C 代表第 2 柜的一个托盘。相同字母在不同组中对应各自的 SU 和 Rail。

![GB200 多 SU 计算网的四条最短路。橙色标出参与转发的设备和链路。L1、L2 按柜区分，R1、R2 按托盘接口区分，各组仅画第 1 台 Spine 及其连接的一台 Core](images/gb200-routes.png){#fig-so-routes}

- **A　同柜、同 Rail。** 从 A 到同组的 B，两张网卡同接 L1。若指定走计算网，只经过 1 台 Leaf。通常同柜 GPU 会优先走 NVLink，这时没有 Scale-Out 交换跳。
- **B　同 SU、同 Rail、跨柜。** 目标改为 C。L1 和 L2 在同一 SLG，任选组内一台 Spine 就能接通，经过 3 台交换机。每台 Leaf 有 6 台 Spine 可选，每对 Leaf 和 Spine 之间又有 3 条并行链路可用。
- **C　同 SU、跨 Rail。** 从 R1 的 A 发往 R2 的 A，两个端口分属不同 SLG。源 L1 经本组 Spine 1 上到第 1 个 Core Group（CG1），再经另一组 Spine 1 下到目标 L1，共 5 台交换机。这里特意选同柜的两个不同接口，单独观察指定使用计算网时跨 Rail 的代价。
- **D　跨 SU、同 Rail。** 目标改成 SU 2 的 R1。两边的 R1 名字相同，SLG 却各自独立，仍须经过 Leaf、Spine、Core、Spine、Leaf，共 5 台。

在满配的 16 SU 网络中，后两类路径都可以先选 6 个 Spine 位置之一，再从对应 Core Group 的 24 台 Core 中选一台。忽略并行线的区别，共有 $6\times24=144$ 种交换机序列。它们仍共享两端的 NIC 和 Leaf。固定源网卡，从其余 9,215 个端点中数一遍，同 Leaf 有 17 个，同 SLG 的其他 Leaf 有 $7\times18=126$ 个，其余 $63\times144=9\,072$ 个都要上 Core。若流量主要集中在同柜或同组，实际上行字节占比就会远低于按目的个数估算的比例。

**同 Rail 表示接口位置对齐，能否一跳直达要看接入的 Leaf 是否相同。**

**什么时候可以撤掉公共交换层？** Rail-Only 是 Wang 等人针对特定训练流量研究的进一步简化。如果几乎所有高频跨节点流量都留在各自 Rail 内，用于 Rail 间互通的 Spine 可能长期空闲。@fig-so-only 左侧的交换机仍能把任意两个 Rail 连起来，右侧去掉了这层互连。每条 Rail 可以把更多端口留给计算节点。规模增大后，某条 Rail 自己仍然可以用多层 Clos，省掉的是不同 Rail 之间的公共交换资源。

![保留公共 Spine 和分离各 Rail 的两种组织。Wang 等，图 1、6，CC BY 4.0](images/rail-paper.png){#fig-so-only}

让节点 A 的 G0 向节点 B 的 G1 发送数据。在左图可以从 A 的 N0 发出、经 Spine 到 B 的 N1。在右图，A 的 N0 只能到 B 的 N0。可以先把数据交给 B 的 G0，再借 B 的 Scale-Up 域转给 G1。也可以先在 A 内从 G0 交给 G1，再走 Rail 1。两种顺序消耗不同位置的域内带宽，也会改变哪张网卡成为热点。软件和硬件必须显式支持这条转发路径。

以四个高速域、每域四卡为例。假设每个跨域源、目的卡对各传 $D$ 字节，每张卡发到三个远端域共 $12D$，其中 $9D$ 需要在目的域交给不同槽位。若域外带宽为 $C_S$，域内每卡剩余带宽为 $C_F$，两段串行，总时间为

$$
T_{\rm only}=\frac{12D}{C_S}+\frac{9D}{C_F}.
$$

若原交换网可以直接满速送到目的卡，$C_S=45$ GB/s、$C_F=150$ GB/s 时，额外转发占原时间的 22.5%。论文还计入本域内三个同伴原有的 $3D$，在域外主导且原先两路并行的条件下，串行模型的增幅为 30%。若原来的跨 Rail 流量已在 Spine 上排队，去掉这段争用也可能抵消转发代价。

@fig-so-sweep 中的 GPT-1T 迭代时间模型 [[28]](#ref-28) 分别考察了两种域大小。域内只有 8 张卡时，横轴的域外带宽从 100 增至 400 Gb/s，几条曲线都明显下降。扩大到 256 张卡后，曲线平缓得多，几种域内带宽之间的间距却更显著。扩大高速域改变了需要离开它的通信量，网络投资的收益也跟着变了。

![GPT-1T 估算迭代时间随域外带宽的变化。两图纵轴范围不同，HBD 表示高速域。Wang 等，图 9，CC BY 4.0](images/rail-sweep.png){#fig-so-sweep}

### Multi-Rail 与多平面网络

Multi-Rail 讨论一个节点怎样同时利用多组网卡和网络。若四个不同分片能独立发送，每条 Rail 的有效带宽都是 45 GB/s，节点可聚合到 180 GB/s。单个不可拆分的数据流仍可能只走一张网卡。Multi-Plane 则把链路与交换设备按平面组织。一个 Rail 可以分散到两个交换平面，一个平面也可以承载多个 Rail。计算与存储的功能划分又是另一个维度。

假设节点有四条等速接入，两个物理平面各承载两条。断掉一条接入线，受影响节点剩 135 GB/s，对应的 GPU 还需要能经本地其他 NIC 发送。失去一台 Leaf，所有只接到它的端点同时断开，其他 Spine 无法绕过失效的最后一跳。若失去的是一条 Leaf 上行，通常可以改走其他 Spine，不过原先按 32 条线分摊的负载现在只剩 31 条承担。失去整个平面时，节点剩 90 GB/s。若两个平面共用供电或同一线槽，还要考虑两个平面同时中断的可能性。

@fig-so-relay 把故障缩小到两个槽位。左边从源 G0 沿 Rail 0 到目的 G0，再转给 G1。右边假设 Rail 0 整体不可用，虚线失效，源 G0 先把数据交给 G1，再经 Rail 1 到达。目标仍然可达，但两张源 GPU 要分同一个 N1。若本地转发不可用，或者失效的是持有状态的 GPU 本身，恢复还涉及重新放置任务和恢复状态。

![同一条 G0 到远端 G1 的消息，在 Rail 0 可用和失效时分别在目的侧与源侧重排](images/rail-relay.png){#fig-so-relay}

因此，在决定能否移除公共交换层之前，要把正常作业、专家分布变化、故障迁移后的流量矩阵都映射到接线上。RailX 预印本 [[29]](#ref-29) 进一步研究了利用光电路重新组织不同 Rail 的连接，使规则环通信和更密集的交换可以采用不同拓扑。这样做又引入了重构时间与作业持续时间是否匹配的问题。

## 训练与推理的网络拓扑选择

端点数相同的作业，可能要求完全不同的接线。要决定哪些链路值得加宽，先画出必须同时完成的通信，再把每一对端点放回机柜、Rail 和交换层级中。同步训练要等最后一个参与者，在线推理则要看哪些跨池传输会阻塞下一步生成。

### 训练集群的网络需求与数据路径

先看 @fig-so-train 上半部的四个计算节点。每个节点有四张 GPU，绿色横条表示域内互联。沿青色的 N0 看，四个节点能通过同一条 Rail 同步第一个参数分片。若把热门专家也都放在 G0，四个节点发往这些专家的 token 就可能汇聚到这条 Rail。

![预训练与 RL 后训练。上图各色 NIC 分别接入相应 Rail，下图两池之间的箭头表示越过资源池边界的流量](images/training-pools.png){#fig-so-train}

预训练中，频繁交换小分片的计算尽量留在高速域内，跨节点的同分片同步适合对齐 Rail。若训练网采用 Torus，可以把频繁交换边界激活的流水段放在相邻坐标，把需要更多跨切面带宽的并行组沿短轴排布。若一个作业要跨越两个 AI Zone，可以先试着把交互频繁的专家留在同一个 Zone，让穿过 ATSW 的流量尽量少。跨数据中心时，NVIDIA 的多出口方案 [[30]](#ref-30) 还把剩余的跨域连接分散到不同出口，避免把流量压在一条长线上。

@fig-so-train 下半部的 RL 后训练多了一层资源池之间的依赖。采样池（Rollout）用当前策略生成序列，训练池读入样本和反馈，完成更新后再发布新权重。取全书 LLMSys-50B Dense 的 50,416,609,280 个 Backbone 参数，仅一份 BF16 权重就有约 93.91 GB（约 $100.83\times10^9$ 字节）。每十秒更新一次，平均只有 10.08 GB/s。若采样池最多等 0.5 s，接收端就需要 201.67 GB/s。即使有四张有效带宽各 45 GB/s 的网卡，合计 180 GB/s 仍不够。可以分批预取、增加并行接收路径，或减少每次必须发布的字节。

@fig-so-train-time 上半部假定梯度桶一就绪就可以发送。若每张卡需发送约 $50.22\times10^9$ 字节梯度，45 GB/s 下的 1.116 s 传输可以落在 1.6 s 的反向计算窗口内。下半部的策略发布只能用 0.5 s。即使把接收路径增至五条，合计 225 GB/s，还得确认它们共用的上行和目标写入端也能持续提供 201.67 GB/s。

![梯度重叠和策略发布的时间预算。上下两幅的时间刻度不同，下图两条横带传输的字节数相等，均假设窗口内匀速传输](images/training-window.png){#fig-so-train-time}

### 推理集群的网络需求与数据路径

@fig-so-infer 上半部的两种部署，从外面看都有两组 GPU。沿请求入口看，左边的路由器只选一组，右边的两个分片却要一起完成同一次生成。下半部再把一次请求拆开，左边按处理阶段交接状态，右边把同一层的两部分计算分给不同资源池。这是两个可独立选择的切分维度。

![推理网络的四种组织。上方区分独立副本和跨节点分片，下方分别画出 P/D 与 A/F 的跨池数据方向](images/inference-pools.png){#fig-so-infer}

独立副本可以把一次请求留在一个高速域。若同一副本的计算跨节点，每次生成都可能等待远端分片，宜优先缩短反复经过的路径。Prefill/Decode（P/D）分离更关心一批状态能否按时到达。以全书教学模型的 32K 上下文为例，LLMSys-50B 的注意力缓存、递归与卷积状态共 2,244.5 MB，LLMSys-500B-A40 的 DSA 主缓存与索引共 1,824 MB。若两个资源池的分片按槽位对应，可以直接利用同 Rail 接入。若扩容后分片轮转到其他槽位，就要同时检查 Spine 或目的域内的转发能力。

Attention/FFN（A/F）分离则会反复跨池传递激活。假设每层将 256 个 token 的 6,144 维 BF16 表示整体送出，FFN 聚合后按相同形状返回，一次单向 3 MB。经过 48 层，往返累计 288 MB，沿关键路径有 96 次交接。若在专家池外就按专家复制 token，跨池字节还会放大。

看 @fig-so-infer-time 的第一条时间轴。两个请求同时结束 Prefill，每个请求要传 2,244.5 MB。若状态均分在四张网卡上，四条同 Rail 路径各有 45 GB/s，交接一轮用 $2244.5\times2^{20}/(4\times45\times10^9)\approx13.08$ ms。第二个请求在灰色区间等完第一轮，才轮到自己。下方的 A/F 则在第一层的结果返回之后才能进行下一层的依赖计算。即便每次只传 3 MB，多出来的每次启动延迟也会被反复计入。

![P/D 的同批排队与 A/F 的层间依赖。上图画一对节点，Decode 色块只计到首 token。下图只表示先后顺序，各块宽度不代表实测时长](images/inference-window.png){#fig-so-infer-time}

**把流量矩阵投到有向链路上。** 取一个通信阶段，用 $D_{ij}$ 表示端点 $i$ 发给 $j$ 的有效字节数。若有多条路径，令 $f_{ij,e}$ 为其中经过有向链路 $e$ 的流量比例。串联的两段链路会各承担一份完整的数据，只有分叉时才按路径份额拆分。对方向相反的两条边分别计数，得到

$$
\begin{aligned}
L_e&=\sum_{i,j}D_{ij}f_{ij,e},\\
T_{\rm comm}&\ge \max_{e:C_e>0}\frac{L_e}{C_e}.
\end{aligned}
$$

$C_e$ 是链路单向可用带宽，$L_e/C_e$ 是它传完这批字节至少需要的时间。若跨节点和域内转发必须先后执行，分别取两段各自的最大值再相加。实验按原始需求字节除以总时间计算聚合有效带宽，转发不重复记入有效载荷。

::: {.callout-note collapse="true" title="用给定路径复核最忙的有向链路"}

若某条必经链路容量为零且无法另选路径，该需求不可达。对一组已选定的可行路径，可按下面的方式把逻辑需求逐条累加到物理边上。每对端点的 `routes` 给出若干条路径及份额，份额和为 1。

```python
from collections import defaultdict
from math import isclose

def capacity_bound(demand, routes, capacity):
    load = defaultdict(float)
    for pair, volume in demand.items():
        if not volume:
            continue
        paths = routes[pair]
        assert isclose(sum(f for f, _ in paths), 1.0)
        for fraction, path in paths:
            for edge in path:
                load[edge] += fraction * volume
    if any(capacity[e] <= 0 for e in load if load[e]):
        return float("inf")
    return max((v / capacity[e] for e, v in load.items() if v), default=0.0)
```

:::

**实验二　相同流量经过三种接线。** 四个节点各有四张 GPU，每卡独占一个有效载荷速率为 45 GB/s 的全双工端口。普通 Clos 每节点接一台 Leaf，Rail-Optimized 每个槽位接一台 Leaf。两者都有四台 Leaf，每台以一条线连到每台 Spine，按 1∶1、2∶1、4∶1 分别配 4、2、1 台 Spine。不同 Leaf 之间均匀分流。Rail-Only 保留四台独立 Leaf，跨槽位的数据先送到目的节点的同槽位 GPU，再经域内网络转交。域内用每卡独立的发送和接收容量约束，默认各剩 150 GB/s。

**先跟踪一批规则流量。** 每个节点的四张卡持有四个分片。默认梯度同步取 48 MB 桶，每卡向下一节点的同槽位卡发送合计 72 MB。这里仅用通信算法生成流量矩阵，观察同一矩阵怎样占用不同的物理链路。

<iframe src="labs/traffic.html" title="实验二　训练与推理的流量矩阵、链路利用率和完成时间" width="100%" height="1760" style="border:0"></iframe>

[独立打开流量实验](labs/traffic.html)后，切换观察拓扑，矩阵中的 1,152 MB 不会变。在按主机接入的 Clos 上，每台 Leaf 需要向外送 $4\times72=288$ MB，2∶1 时只能分给两条上行，用时 $288\times2^{20}/(2\times45\times10^9)=3.36$ ms。Rail 对齐后，全部通信都在各自的 Leaf 内完成，时间降到 1.68 ms。若将发送限速调至 50%，普通 Clos 的两条上行刚好够用，三种接线的通信时间相同。这时限制发送的是端点，换接线也无法提速。

**再看专家热点。** 切到 MoE Dispatch，每卡有 256 个 token，每个 token 向另外三个节点各发四份 6,144 维 BF16 激活，合计 36 MB。均匀分配时，Rail 对齐能让四分之一留在本 Leaf，余下数据均分到两条上行，每条承担 54 MB。Rail-Only 直接注入 36 MB，再在目的域转交 27 MB。看 @fig-so-moe-relay，橙线与青线相交时，省下的 18 MB 上行服务时间刚好等于域内转发时间，故剩余带宽须达到 $27\times45/18=67.5$ GB/s。

![均匀 MoE Dispatch 的解析时间。16 卡、2∶1 上行，Rail-Only 采用串行转发，横轴为每卡每方向留给转发的有效带宽](images/moe-relay.png){#fig-so-moe-relay}

现在每个目的节点将比例 $z$ 的字节定向交给槽位 0，其余均分。最热网卡收到平均值的 $1+3z$ 倍。按主机接入时，四张热门网卡分挂在不同 Leaf 下，每条上行先承担 72 MB。按 Rail 接入时，四张热门网卡共享 Rail 0 的两条下行，每条承担 $54(1+3z)$ MB。@fig-so-moe-skew 中两条线第一次相交在 $54(1+3z)=72$，即 $z=1/9$。把滑条移到 50%，两者分别要 2.097 和 3.146 ms。重新分散热门专家的位置，交点也会改变。

![固定各目的节点的总字节，把其中一部分定向送往槽位 0，其余均分。横轴为定向比例，四个节点的热门专家均在同一槽位](images/moe-skew.png){#fig-so-moe-skew}

**最后改变推理池的分片位置。** 复位后选择 P/D Dense、32K、每对两个请求。两对节点并行传输，每对需要两轮。分片对齐时，Rail 接入每轮需要 13.08 ms，整批 26.15 ms。按主机接入的 Clos 每个源 Leaf 下有四张发送网卡，只能共用两条上行，整批需要 52.30 ms。

把轮转比例调到 100%，观察矩阵的亮点从同槽位移到下一槽位。Rail 接入的 8,978 MB 现在全部经过 Spine，**整批仍只用 26.15 ms**。从热力图看，每条 Rail 下只有两张发送网卡，另外两张在接收。两条全双工上行刚好可以承接这两路发送和反向的两路接收。在忽略逐跳时延的容量模型中，多走两跳尚未增加最忙链路的服务时间。

把超额订阅调到 4∶1，每台 Leaf 只剩一条上行。轮转后的 Rail 接入耗时升到 52.30 ms，Rail-Only 虽要在目的域内转发整份状态，按每卡剩余 150 GB/s 计算仍只需 34.00 ms。保持 4∶1，把轮转比例拨回零，Rail 接入又回到 26.15 ms。此时给新副本重新安排网卡位置，就能省下扩建上行的开销。

这些结果来自固定流量、均匀分流与两阶段串行的容量模型。67.5 GB/s 和 11.1% 都依赖这里的接线和放置，不能当作商用网络的通用阈值。

在实际集群上，可以先用相同长度的消息测同 Leaf、跨 Leaf 和跨 SU 三组点对点基线，再按原始 rank 映射同时发流。每轮记录源 NIC 发出的有效字节、目标 NIC 收到的字节和各级交换端口的计数器增量。先扣除背景流量并统一有效载荷与线上字节的口径，再将同方向端口的增量与 $L_e$ 对照。若总量相符、同一 Leaf 的上行却明显不均，应先核对选路。若单流基线就偏低，则应回到 GPU 与 NIC 的亲和性和主机接入路径。最后只改变槽位映射重测，对比同步结束时刻或达标请求数，才能判断网络变化带来了多少应用收益。

## 总结与思考

从传统三层网络到 Leaf-Spine，服务器之间多了等长的并行路径。NVIDIA 用多级 Clos 扩大可互通的端点集合，再按 GPU 槽位安排接入，减少真正需要穿过上层的字节。Meta 把训练网络分成多个 Zone，允许跨区带宽低于区内带宽，因此任务放置也成了组网设计的一部分。

Google 的两张网展示了另一种取舍。Jupiter 重配汇聚块之间的容量，以适应业务流量变化。TPU 把近邻端口放在芯片上，通过重接边界改变计算分区。Dragonfly 则让一组路由器共享长距离出口，远端路径短，但一对组突然集中通信时仍可能只有一条直连可用。

回到开头的 49,152 条链路。如果每一步都要让半数端点把数据送给另一半，先算最窄的平衡切面。如果主要沿固定维度交换，先把相邻计算放到相邻芯片。如果远端目的随 token 改变，就用实际流量矩阵检查最忙的下行。判断一张网是否合用，需要同时说清它接得下多少端点、这些端点之间有多少路，以及在最紧的时间窗口里哪些路会被一起占用。

::: {.callout-note collapse="true" title="配图来源与复用说明"}

端口与接线图为教学示意。传统数据中心图对照 Cisco [[9]](#ref-9) 第 2 页和 [[10]](#ref-10) 图 1、2。Meta 上图按 [[11]](#ref-11) 图 1、2 展开，下图依据 [[12]](#ref-12) 的 AI Zone 与跨区连接。DGX H100 对应 NVIDIA [[1]](#ref-1) 图 2、3 和 [[2]](#ref-2) 图 4、5。GB200 对应 [[3]](#ref-3) 图 2–5、[[6]](#ref-6) 图 8–10 与表 3，选路为示例。四叉胖树、Dragonfly 和汇聚块的电路分配分别依据 [[14]](#ref-14) 图 3、[[23]](#ref-23) 图 5、[[26]](#ref-26) 图 5 的机制绘制，简化了端口与部署细节。Rubin 计算网按 [[16]](#ref-16) 的图注 6–8 和架构表 3 绘制。厂商插图的使用条件见 [H100](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/notices.html)、[GB200](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/notices.html) 和 [Rubin NVL8](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/notices.html) 文档声明。本文链接原图，以自绘示意分解接口和路径。机柜实拍的作者及许可随图标出。

Wang、Ghobadi、Shakeri、Zhang 和 Hasani [[28]](#ref-28) 的图 1、3、6、9 与 Jouppi 等 [[20]](#ref-20) 的图 1、3、5、6 取自作者发布的 arXiv 版本，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。截取图面，图 1 与 6（Rail）、图 5 与 6（TPU）分别并排组合并添加分图标题，保留原始图例和数值。
:::

## 参考与引用

1. []{#ref-1}**参考架构** NVIDIA，[DGX SuperPOD Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/dgx-superpod-architecture.html)，DGX H100，2025
2. []{#ref-2}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)，DGX H100，2025
3. []{#ref-3}**硬件文档** NVIDIA，[Key Components of the DGX SuperPOD](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html)，DGX GB200，2025
4. []{#ref-4}**实物照片** Pokiiri，[Nvidia DGX GB200](https://commons.wikimedia.org/wiki/File:Nvidia_DGX_GB200.jpg)，Wikimedia Commons，2025，CC BY-SA 4.0
5. []{#ref-5}**参考架构** NVIDIA，[DGX SuperPOD Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-architecture.html)，DGX GB200，2025
6. []{#ref-6}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html)，DGX GB200，2025
7. []{#ref-7}**开发文档** NVIDIA，[1. Overview](https://docs.nvidia.com/cuda/gpudirect-rdma/)，GPUDirect RDMA 13.5
8. []{#ref-8}**参考架构** NVIDIA，[Networking Physical Topologies](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/networking-physical-topologies)，NVIDIA HGX AI Factory (H100, H200, B200)
9. []{#ref-9}**技术讲义** Brian Kvisgaard，[SP Datacenter fabric technologies](https://www.cisco.com/c/dam/global/da_dk/assets/pdfs/SP_Datacenter_Fabric_Technologies.pdf)，Cisco，2014
10. []{#ref-10}**白皮书** Cisco，[Cisco ACI Multi-tier Architecture White Paper](https://www.cisco.com/c/en/us/solutions/collateral/data-center-virtualization/application-centric-infrastructure/white-paper-c11-742214.pdf#page=3)，2026
11. []{#ref-11}**工程实践** Alexey Andreyev，[Introducing data center fabric, the next-generation Facebook data center network](https://engineering.fb.com/2014/11/14/production-engineering/introducing-data-center-fabric-the-next-generation-facebook-data-center-network/)，Engineering at Meta，2014
12. []{#ref-12}**工程实践** Adi Gangidi、James Hongyi Zeng，[RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)，Engineering at Meta，2024
13. []{#ref-13}**硬件手册** NVIDIA，[QM97XX 1U NDR 400Gbps InfiniBand Switch Systems User Manual](https://docs.nvidia.com/networking/display/qm97xx-1u-ndr-400gbps-infiniband-switch-systems-user-manual.pdf#page=31)，端口拆分与逻辑编号，PDF 第 31–33 页
14. []{#ref-14}**会议论文** Mohammad Al-Fares、Alexander Loukissas、Amin Vahdat，[A Scalable, Commodity Data Center Network Architecture](https://cseweb.ucsd.edu/~vahdat/papers/sigcomm08.pdf)，SIGCOMM 2008
15. []{#ref-15}**参考架构** NVIDIA，[DGX SuperPOD Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/dgx-superpod-architecture.html)，DGX Rubin NVL8 with Spectrum-X Ethernet，2026
16. []{#ref-16}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/network-fabrics.html)，DGX Rubin NVL8 with Spectrum-X Ethernet，2026
17. []{#ref-17}**硬件文档** NVIDIA，[Networking Hardware](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/networking-hardware)，Spectrum-6 SN6600 交换机端口规格
18. []{#ref-18}**工程实践** Adi Gangidi、KR Kishore、Jenya Lee，[How Meta trains large language models at scale](https://engineering.fb.com/2024/06/12/data-infrastructure/training-large-language-models-at-scale-meta/)，Engineering at Meta，2024
19. []{#ref-19}**工程实践** Kevin Lee、Yashar Bayani、Ahmed Sharif、Yee Jiun Song，[Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster](https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/)，Engineering at Meta，2026
20. []{#ref-20}**会议论文** Norman P. Jouppi 等，[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/abs/2304.01433v3)，ISCA 2023，arXiv:2304.01433v3
21. []{#ref-21}**硬件文档** Google Cloud，[TPU v4](https://docs.cloud.google.com/tpu/docs/v4)
22. []{#ref-22}**硬件文档** Google Cloud，[TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p)
23. []{#ref-23}**会议论文** John Kim、William J. Dally、Steve Scott、Dennis Abts，[Technology-Driven, Highly-Scalable Dragonfly Topology](https://www.cs.umd.edu/class/fall2019/cmsc714/readings/Kim-Dragonfly.pdf)，ISCA 2008
24. []{#ref-24}**系统文档** NERSC，[Architecture](https://docs.nersc.gov/systems/perlmutter/architecture/)，Perlmutter
25. []{#ref-25}**会议论文** Arjun Singh 等，[Jupiter Rising: A Decade of Clos Topologies and Centralized Control in Google’s Datacenter Network](https://research.google/pubs/jupiter-rising-a-decade-of-clos-topologies-and-centralized-control-in-googles-datacenter-network/)，SIGCOMM 2015
26. []{#ref-26}**会议论文** Leon Poutievski 等，[Jupiter Evolving: Transforming Google’s Datacenter Network via Optical Circuit Switches and Software-Defined Networking](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/fab3f179641c4a568fa09ceb9c41cc2db381815b.pdf)，SIGCOMM 2022
27. []{#ref-27}**会议论文** Yazhou Zu 等，[Resiliency at Scale: Managing Google’s TPUv4 Machine Learning Supercomputer](https://www.usenix.org/system/files/nsdi24-zu.pdf)，NSDI 2024
28. []{#ref-28}**会议论文** Weiyang Wang 等，[Rail-only: A Low-Cost High-Performance Network for Training LLMs with Trillion Parameters](https://arxiv.org/abs/2307.12169v5)，HOTI 2024，arXiv:2307.12169v5
29. []{#ref-29}**预印本** Yinxiao Feng 等，[RailX: A Flexible, Scalable, and Low-Cost Network Architecture for Hyper-Scale LLM Training Systems](https://arxiv.org/abs/2507.18889)，2025，arXiv:2507.18889
30. []{#ref-30}**技术文章** Thomas Gillis、Misbah Mubarak、Matthew Nicely，[NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/)，NVIDIA Technical Blog，2025
