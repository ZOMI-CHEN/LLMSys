<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.2 AI 服务器与机柜结构

::: {.source-credit}
By 陈悦孜, ZOMI
:::

把大模型每一层的矩阵运算分给八颗 GPU，一台八卡服务器就能容纳这组设备。要是改成十六路并行，再买一台同样的服务器，接上网线就够了吗？如果两台机器各跑一个独立副本，确实可以这样做。可如果十六颗 GPU 在同一层里要交换中间结果，下一步计算就要等跨机的数据到齐。原来在一块板上完成的传输，有一部分要经过网卡和外部交换机。

这就给硬件设计提出了一个问题。能否把一组频繁协作的加速器接到同一套高速互联上，又不把所有芯片、电源和散热器都塞进一只机箱？从 PCIe 插卡到加速器底板，再到计算托盘和整柜系统，每次改变装配方式，都重新划分了哪些部件彼此靠近、哪些资源可以共享。

## AI 服务器的硬件演进

先看 @fig-server-evolution 的四种整机形态。沿每列从上往下读，实物图给出设备的外形，框图标出主要计算部件接到了哪里。分图 (a) 中，CPU 和两侧成排的内存插槽占据主板中央。分图 (b) 的 Dell PowerEdge R760xa [[1]](#ref-1) 则把两个 PCIe 扩展笼移到了机箱前端，每笼最多容纳两张双宽卡。CPU 仍负责准备输入和提交工作，大部分矩阵运算已转到加速卡上。

![四种系统形态与主要连接，(a) 双路 CPU 服务器，(b) PowerEdge R760xa，(c) 技嘉 G593-ZD1-AAX3，(d) Vera Rubin NVL72 与计算托盘。下方为装配关系示意，产品图来源 [[2]](#ref-2)](images/server-evolution.png){#fig-server-evolution}

在课程的 1U 双路服务器 [[3]](#ref-3) 上，对照[盘位配置](images/01Server01.png)、[前后面板](images/01Server02.png)和[通用服务器爆炸图](images/01Server04.png)，可以看到磁盘、风扇、处理器和扩展槽沿机箱深度排开。转接板（Riser）让扩展卡平行于主板放置。换成双宽加速卡后，既要给卡身腾出相邻槽位，也要给它留出进风通道。

分图 (c) 中，技嘉 G593-ZD1-AAX3 把八颗 H200 和 GPU 间的交换芯片装在 HGX 底板上，host 主板通过 PCIe 与底板相连。每颗 GPU 从封装内的高带宽内存（HBM）读取本地分片，GPU 之间交换中间结果的通路留在底板上。同系列的 AAX1 [[4]](#ref-4) 搭载 HGX H100，下一节就用它拆解这两块板怎样连接。

到了分图 (d) 的 DGX Vera Rubin NVL72 [[5]](#ref-5)，四颗 GPU 和两颗 CPU 同处一只计算托盘，GPU 间的交换芯片则装进柜内独立的交换托盘。此时扩大高速互联范围需要同时解决三个安装问题。高速线缆在哪里汇合，电源怎样送到每层，冷却液又怎样分到每只托盘？

对照 @fig-ai-machines 的前两张照片，双路服务器的主板上主要排列着处理器插座和内存槽，DGX H100 则为加速器单独配置了计算组件。到图 (c)，一组高速互联设备的安装范围已经扩展到整柜。

![(a) Broadberry 双路服务器 [[36]](#ref-36)，(b) DGX H100 计算组件，iThome [[37]](#ref-37)，(c) NVIDIA GB200 NVL72 机柜 [[38]](#ref-38)](images/ai-machines.png){#fig-ai-machines .lightbox}

**加速卡与加速器模组。** 如 @fig-accelerator-form (a) 所示，PCIe 插卡（Add-in Card，AIC）有挡板和沿长边布置的金手指。卡插入主板或 Riser 后，经 PCIe 接入 CPU，按型号从插槽和辅助电源取电。卡上散热器需要机箱提供足够的风量。为邻近两张卡安装专用互联桥时，还要核对槽间距。即使电气接口相同，双宽卡也可能挡住旁边的插槽。

![三种加速器安装形态，(a) H100 PCIe 插卡，(b) H100 SXM 模组，(c) AMD OAM 模组与散热器 [[6]](#ref-6)](images/accelerator-form.png){#fig-accelerator-form}

@fig-accelerator-form (b) 中的 SXM 模组平放在专用底板上，GPU 周围可布置供电器件，板间连接器把 PCIe、NVLink 等信号引到底板。厂商在设计底板时就能确定 GPU 与交换芯片的位置、互联路径和散热器的固定点。相应地，更换模组要打开托盘、处理散热组件，还要核对底板和固件支持的型号。

分图 (c) 中的 OCP Accelerator Module（OAM）也采用板上安装。AMD Instinct MI300X 平台 [[7]](#ref-7) 将八个 OAM 固定在一块通用加速器底板（Universal Baseboard，UBB 2.0）上。OAM 约定模组怎样接到底板，具体怎样实现 GPU 间互联仍取决于平台。采购清单里的“八卡”只给出了数量，没说明机箱里究竟有八张独立插卡，还是一套需要整体配套的底板。

## AI 服务器硬件架构

要看清一台服务器，可以把爆炸图和逻辑框图放在一起，沿着同一个接口往返查找。先从板上找到插槽和线缆，再顺着框图确认它接在哪颗 CPU、哪一级交换芯片上。反过来，框图上的一条线也可能要经过转接板、线束和两端的连接器。

### 从机箱到加速器底板

先比较两台八卡整机。@fig-gpu-server (a) 的 Dell PowerEdge XE9680 [[8]](#ref-8) 是 6U 机箱，从顶部能看到 host 主板区域和导风罩。Dell 的三维拆装图 [[9]](#ref-9) 还显示了独立的 GPU 托盘。分图 (b) 的技嘉 G593-ZD1-AAX1 Rev. 3.x 则在 5U 机箱中拉出托盘，露出一排排散热器。托盘负责固定和承载，散热器下面的底板才负责供电和信号连接。

![从机箱定位到 PCIe 分支，(a) Dell XE9680 [[10]](#ref-10)，(b) 技嘉 G593-ZD1 的 GPU 托盘，(c) 爆炸图，(d) 逻辑拓扑。彩色编号沿用爆炸图部件号，后三图据技嘉 [[4]](#ref-4) 与课程 [[3]](#ref-3) 加注](images/gpu-server.png){#fig-gpu-server}

从 @fig-gpu-server (b) 的绿色 14 出发，在 (c) 找到整块 HGX H100 底板，再到 (d) 找到最下方的八颗 GPU。将视线移到蓝色 8，爆炸图上的一块 PCIe 交换板，在拓扑图里展开成四颗 PEX89104。每颗向下接两颗 GPU 和两个后置半高扩展槽，向上归属一颗 EPYC 处理器。于是可以从任一对 GPU 反查，哪些槽位适合安装与它们配对的计算网卡。

深灰色 9 标出处理器所在的主板区域，紫色 12 对应八个前置盘位。两颗 CPU 各有本地 DDR5 内存，彼此通过 xGMI 相连。分图 (d) 中，NVMe 盘位的连线与后置扩展槽并不相同，左右两侧的全高半长槽（FHHL）还各经过一颗 PEX89048。网卡即使能插进两个不同位置，也可能只有一个位置能让它和目标 GPU 在同一颗交换芯片下通信。

**同样八颗 GPU，板内连线可以完全不同。** 在 @fig-baseboards (a) 和 (b) 中，绿色 1 分别圈出一处散热器覆盖的模组和一处露出的模组。把它们对应到 (c) 和 (d) 的八颗 GPU，再看蓝色 2 标出的 PCIe 分支，就能把板内互联与接入 host 的路径分开。

![底板与电气连接，(a) HGX H100/H200 底板 [[11]](#ref-11)，(b) MI300X 平台 [[12]](#ref-12)，(c) NVIDIA HGX 八卡参考节点 [[11]](#ref-11)，(d) AMD MI300X 节点互联 [[13]](#ref-13)](images/baseboards.png){#fig-baseboards}

@fig-baseboards (c) 的 HGX 参考节点把八颗 GPU 与 NVSwitch 组织在绿色底板内。上方六颗 PCIe Switch 中，居中的四颗各接两颗 GPU 和两个计算网络端点，两侧分支连接 NVMe、DPU 等设备。这里画出了具体的网卡配置，前一张技嘉拓扑图画的是可供装卡的槽位。比较整机时，先确认槽位的上游归属，再核对实际装卡清单。

分图 (d) 的 MI300X 采用另一种连接方式。从任一 GPU 沿红线可以找到另外七颗 GPU，交点处没有交换芯片。每对直连关系在两端各计一次，八颗共有 $8\times7/2=28$ 对。黄色 PCIe 线向外通往 host 一侧，蓝框里的 PCIe 交换层标为可选。即使整机厂在这里加上交换芯片，也不会改变底板内的两两直连关系。

### NPU 载板与外部接口

华为 Atlas 800T A2 训练服务器 [[14]](#ref-14) 在 4U 机箱中安装四颗鲲鹏 920，提供 32 个 DDR4 内存插槽。按用户指南的部件编号 [[15]](#ref-15)，@fig-atlas-boards (a) 中 14 是 CPU 主板，5 是 NPU 载板，2 是八个 NPU 模组，6 是四张参数面接口卡。参数面承载训练设备之间交换的数据，单独的管理网口用于远程管理。

![昇腾服务器的载板与端口，(a) Atlas 800T A2 爆炸图 [[16]](#ref-16)，(b) A2 载板接口，(c) NPU 与参数面接口卡映射，取自华为用户指南图 2-19、2-20 [[15]](#ref-15)，(d) Atlas 800T A3 [[17]](#ref-17)](images/atlas-boards.png){#fig-atlas-boards}

在 @fig-atlas-boards (a) 的深灰色 5 处找到载板，再把它与 (b) 的裸板对照。绿色 2 对应两排共八个模组的安装位置，蓝色 6 对应四张参数面接口卡的插接位置。彩色标记沿用整机部件号，裸板原图的黑色细线则单独给连接器编号。八颗 NPU 在板内通过 HCCS 两两直连，每颗还能引出一路 200GE，四张双口卡正好承接八路外部连接。

分图 (c) 给出了一条可核对的路径。按手册表 2-12，`npu-smi` 的逻辑编号 3 对应 iBMC 的物理位置 NPU4。沿橙色 UBC4 的连线可以找到端口 4，它和端口 3 共用一张接口卡。模组编号、工具编号和面板端口号各有含义，实际连线表把三者对应起来。

分图 (d) 的 Atlas 800T A3 仍有八颗 NPU 和四颗 CPU，机箱变为 10U。它引出 8 个运行 RoCE 的 400GE QSFP-DD 接口，另有 56 个同形态的总线协议接口。两类插口外形相同，去向和用途不同。把高速域从机内扩展出去，增加的是面板开口、光模块、内部布线和外部线束等一整套需求。仅凭机箱高度，无法把新增空间全部归因于其中某一项。

### 四条数据通路与设备亲和性

以 @fig-baseboards (c) 的 HGX 节点为例，保留两颗 CPU、四条连接 GPU 的 PCIe 分支和一条存储分支，得到 @fig-node-io。为便于追踪，按从左到右的顺序给 GPU 和交换芯片编号。灰线表示物理连接，彩色箭头只画出一次操作的方向。四条路径可以先后使用同一颗 GPU，也可以同时占用不同的硬件。

![HGX 八卡节点的四条路径，据 NVIDIA 参考拓扑 [[11]](#ref-11) 简化。橙色虚线表示控制提交，绿色、蓝色和紫色实线分别表示板内交换、网卡发送和经 host 暂存的加载](images/node-io.png){#fig-node-io}

**CPU 到 GPU。** 沿橙色虚线，CPU 0 经 PCIe Switch 0 向 GPU 0 提交计算任务。假设图像已经解码并拷入 HBM，启动算子时就不需要 CPU 再把整幅图像送一遍。若拷贝还未完成，运行时可以提前排入计算，读取图像的算子必须等待数据就绪。

**GPU 到 GPU。** GPU 0 完成本地矩阵乘后，GPU 4 需要它的部分结果。绿色路径经 NVLink 和 NVSwitch 把数据送到另一颗 GPU。两颗 GPU 虽然挂在不同 CPU 下，这次传输却不经过两颗 CPU 之间的互联。

**GPU 到 NIC。** 沿蓝线，GPU 1 的梯度分片经 Switch 0 交给同一分支上的计算网卡。平台和驱动允许网卡直接访问显存 [[18]](#ref-18) 时，数据可在这一级转发。若把网卡移到其他分支，可能需要经过上游端口或者借助 host 内存中转。GPU 与网卡共享哪一级上游设备，决定了它们的拓扑亲和性。

**存储到 GPU。** 紫线分成两段。NVMe SSD 先将权重分片写入 DRAM 0，随后 DMA 经 Switch 1 把数据送入 GPU 2 的 HBM。若缓冲区改在 DRAM 1，第二段还可能跨过 CPU 间互联。这是非一致内存访问（NUMA）对供数路径的影响。平台即使用 CXL 增加了 host 内存容量，GPU 接收口的带宽也不会随之增加。

还有一条带外管理路径。回看 @fig-gpu-server (d)，BMC 与管理网口相连。即使 host 操作系统尚未启动，具有待机供电的管理控制器也能采集传感器读数和告警。管理面可以识别一块板，业务数据能否通过仍要单独验证。

同样的连接图，用在不同负载上，先遇到的资源限制会不一样。选型时可以先找出下一步计算在等什么，再决定把有限的板上空间留给谁。

| 负载 | 关键依赖 | 硬件配置重点 |
|---|---|---|
| 大模型训练与后训练 | 更新前要汇合梯度，保存检查点时还有集中写入 | 板内互联、与 GPU 配对的计算网卡和存储 I/O |
| 大规模推理 | 权重和会话状态要驻留，分片要逐层交换结果 | 每颗 GPU 的 HBM 容量、同一高速域能容纳的设备数 |
| 多模态与视频生成 | 解码、预处理和输入搬运要跟上后续计算 | CPU、host 内存、数据入口和多卡互联 |
| 小规模推理 | 单机能放下完整副本时，跨机交换可能很少 | 满足显存需求后，按实际输入量配置插卡与网络端口 |
| Agent 执行 | 模型调用之间可能等待检索、工具执行和外部服务 | CPU 并发能力、host 内存、本地盘和外部网络 |

### 实验一　AI 服务器的硬件拓扑与资源配置

把网卡从 GPU 所在的 PCIe 分支移到另一组槽位，八颗 GPU 还能同时收到多少数据？实验按 @fig-baseboards (c) 和 @fig-gpu-server (d) 建立连接。两张图里每颗 CPU 都管理两组 GPU，每组两颗。把这四个分支记为 S0 至 S3，技嘉两颗 PEX89048 所在的全高半长扩展分支记为 E0、E1。

**先选接线，再选端口。** HGX 方案在每个 S 分支启用一张或两张单口网卡，两个端口都启用时对应参考图的八个计算端点。另两种方案假设在技嘉的每个 E 分支装一张或两张单口网卡，分别让 GPU 接收本地 CPU 或对侧 CPU 所连网卡的数据。亲和性矩阵按物理接线着色，橙框标出本次实际选择。切换后两种方案时，接线不变，改变的只是 GPU 与网卡的配对。

假设同一 S 下可以直接接收，跨分支时数据先写入网卡所属 CPU 的内存，再由 GPU 读取。编号从 0 到 $n-1$ 的 GPU 同时接收，按 GPU 编号在选定网卡分支的可用端口间轮流分配。每颗需求为 $d$，接收口上限为 $B$。若 $n$ 颗只共享容量为 $C$ 的一条链路，则共同速率与能满速工作的设备数为

$$
\begin{aligned}
b&=\min(d,B,C/n),\\
n_{\mathrm{full}}&=\lfloor C/\min(d,B)\rfloor .
\end{aligned}
$$

有多条路径时，沿选中的连接逐段累计负载。若每颗 GPU 每接收 1 B 有效输入，所有并发设备合计要在资源 $j$ 上传输 $a_j$ B，那么这项资源每秒要承担 $a_jb$。令 $C_j$ 表示该方向的容量，就能求出共同速率与利用率

$$
\begin{aligned}
b&=\min\left(d,\min_{j:a_j>0}\frac{C_j}{a_j}\right),\\
\rho_j&=a_j b/C_j,\qquad T=S/b.
\end{aligned}
$$

实验采用十进制 MB 和 GB/s，$S$ 以 MB 计时，$T$ 的数值为毫秒。每颗 GPU 的 PCIe 输入和每个 NIC 端口各限 32 GB/s，网卡分支上行、GPU 分支下行、每颗 CPU 向 GPU 供数、CPU 间单方向传输分别限 64、48、96、32 GB/s。混合模式下一半输入来自 host，一半来自网络。每接收 1 B 输入，还要从其他 GPU 接收 2 B 数据。同一 S 下的两颗 GPU 共享 96 GB/s 的对等接收预算。并发度只统计接收端，发送端可以是其余 GPU。以上带宽均为教学假设，模型允许各段流水重叠，忽略启动、排队及协议开销。

<iframe src="labs/io.html" title="实验一　AI 服务器的硬件拓扑与资源配置" width="100%" height="1500" style="border:0"></iframe>

默认八颗同时收数，每个 S 分支启用一个端口。两颗 GPU 平分 32 GB/s，每颗得到 16 GB/s，接收 32 MB 需要 2 ms。把端口数调到两个，八颗各有一个端口，每颗达到 32 GB/s。切到本地扩展槽，每颗 CPU 下四颗 GPU 共享两个端口，每颗降到 16 GB/s。再切到对侧扩展槽，端口数没变，但每个方向有四颗 GPU 共用 32 GB/s 的 CPU 间连接，每颗只剩 8 GB/s。

还可以固定全机四个端口，对比每个 S 启用一个端口与每个 E 启用两个端口。八路并发时两者都是每颗 16 GB/s，只有 GPU 0 和 GPU 1 接收时，前者共享一个网口，每颗 16 GB/s。后者可以各用一个网口，却要共用 S0 的 48 GB/s 下行，每颗只能达到 24 GB/s。可见，配置网卡还要知道任务会同时用到哪几颗 GPU。切到 host 送数模拟权重加载，网卡利用率归零，瓶颈随之转到 CPU 与 GPU 之间。

## 模块化计算托盘

八卡服务器里的 GPU 托盘和整柜系统里的计算托盘（Compute Tray），从外观上都像抽屉。区别在于，前者只有加速器子系统，后者还带有运行操作系统所需的 CPU、内存和启动盘。要在托盘里放下这些器件，需要把原来占据机箱空间的部分功能移到柜内。

**从 Superchip 到托盘。** GB200 Grace Blackwell Superchip [[19]](#ref-19) 把一颗 Grace CPU 和两颗 Blackwell GPU 通过 NVLink-C2C 连接起来。@fig-compute-tray (a) 展示了这组芯片所在的计算板。对照 DGX GB200 的俯视图 (b)，可以看到托盘中有两组这样的计算资源，还留出了网卡、启动盘、风扇和电源分配板的位置。DGX GB200 和 GB300 的硬件指南 [[20]](#ref-20) 都按每托盘两颗 CPU、四颗 GPU 计数。

![计算托盘的物理结构，(a) GB200 计算板 [[21]](#ref-21)，(b) DGX GB200 俯视图 [[20]](#ref-20)，(c) Vera Rubin 计算与交换托盘展品 [[21]](#ref-21)，(d) DGX Vera Rubin 俯视图 [[5]](#ref-5)](images/compute-tray.png){#fig-compute-tray}

观察 @fig-compute-tray (c)，两只托盘有类似的外廓和把手，揭开上盖后却很容易区分。计算托盘需要给 CPU、GPU、内存和多种 I/O 部件留出位置。交换托盘的冷板和管路集中在交换芯片附近。将交换芯片单独装入托盘，可以让它们服务多个计算托盘，代价是原来止于加速器底板的高速信号现在要穿过托盘边界。

在 Vera Rubin NVL72 参考架构 [[22]](#ref-22) 中，HPM 指 Host Processor Motherboard。一个 HPM 上有一组由一颗 Vera CPU 和两颗 Rubin GPU 构成的 Superchip，一只计算托盘有两个 HPM。分图 (d) 中，16 个 SOCAMM 分布在两颗 CPU 附近。它们是承载 LPDDR5X 的可拆卸内存模组，通过压接安装在板上。按参考配置，每颗 CPU 配八个 96 GB 模组，共 768 GB。这里的容量属于 host 内存，GPU 封装内的 HBM 另计。

**从前面板追到背板。** @fig-compute-tray (d) 有把手的一端是前面板。计算网络从 ConnectX-9 接出，BlueField-4 数据处理单元（DPU）承担存储和管理网络相关工作。系统管理模组（SMM）附近有启动盘，另外四块 E1.S NVMe 盘用于数据缓存。沿 @fig-tray-io (a) 从 GPU 向下看，越过 Cable Cartridge 的线束通往柜内交换托盘。网卡与交换托盘都能把数据送出计算托盘，走的却是不同接口。

![计算托盘的两种视图，(a) DGX Vera Rubin 的 CPU、GPU 与柜内交换托盘 [[5]](#ref-5)，(b) Vera Rubin 以太网参考设计中的两组 HPM 与网络端点 [[22]](#ref-22)](images/tray-io.png){#fig-tray-io}

设备清单还要说明在数哪一级。DGX 硬件指南的 InfiniBand 配置列出两张 ConnectX-9 I/O 卡。@fig-tray-io (b) 的以太网参考设计则画出四个浅绿色模块，每模块含两个 CX-9 控制器，合计八个 SuperNIC。两张卡、四个模块和八个控制器来自不同配置或不同计数层次。确定布线数量前，还要查所选配置的插笼与端口映射。

**哪些功能移到了柜内？** 以独立风冷 HGX 服务器和 DGX Vera Rubin 为例，沿用同一项功能逐行对照，可以看出机箱边界怎样移动。

| 功能 | 独立八卡服务器 | 计算托盘保留的部件 | 柜级分工 |
|---|---|---|---|
| 计算与内存 | host 主板和 GPU 底板 | 两块 HPM、CPU、GPU、SOCAMM 与 HBM | 各托盘仍各自启动 |
| GPU 间交换 | 底板上的 NVSwitch | GPU 侧接口和后部连接器 | 铜缆背板与交换托盘 |
| 供电 | 机箱内电源模块（PSU） | 取电触点、配电板和本地稳压电路 | 电源框与垂直母排 |
| 散热 | 散热器、风扇和机箱风道 | 冷板、内部管路与接头 | 供液和回液歧管 |

这种划分使多只计算托盘能共用一套交换设备，同时也把托盘能装在哪里、能接入哪些资源，交给了柜背固定的电气和机械接口。

一只 DGX Vera Rubin 计算托盘运行一个 host 操作系统实例，板上的 BMC 和 Host Management Controller（HMC）共同提供带外管理。两块 HPM 没有把它分成两个独立的 host。反过来，八路并行若占用两只这样的托盘，进程已分布在两个 host 上，GPU 仍可以处于同一个高速域内。做故障恢复时，操作系统的重启范围与模型需要重建的并行组也就可能不同。

## AI 机柜与整柜架构

把独立服务器装入机柜时，通常先选导轨和机位，再接机柜配电单元（PDU）与网络。换成柜级集成系统，沿导轨推入托盘的最后一段行程，还要让后部的高速连接器、取电触点与冷却接头对准各自的位置。机柜框架、后部支架和托盘必须按同一套机械尺寸设计。

@fig-dgx-system (a)(b) 展示了 GPU 底板和容纳它的托盘。将多台服务器组成一个可扩展单元（SU）时，设备清单还要计入 (c)(d) 中的交换设备和管理机柜。按单台服务器的高度折算整组机位，容易漏掉这部分空间。

![NVIDIA 的硬件组织示例。(a) HGX H100/H200 底板，参考架构图 1 [[39]](#ref-39)。(b) DGX H100/H200 的 GPU 托盘 [[40]](#ref-40)。(c)(d) DGX SuperPOD H100 的单个 SU 与管理机柜示例，参考架构图 2、3 [[41]](#ref-41)](images/dgx-system.png){#fig-dgx-system .lightbox}

### 安装空间与开放机柜

传统 19 英寸机柜按安装面宽度归类，19 英寸没有规定整柜的外宽或深度。竖直方向按机架单元 RU（通常简写为 U）[[23]](#ref-23) 计量，$1\,\mathrm{U}=44.45\,\mathrm{mm}$。@fig-rack-forms (a) 中上下相邻的设备各有线缆，机柜后方必须留出理线和开门空间。沿机柜高度数出来的空位，只能回答设备面板能不能排下。

![三种安装空间，(a) 传统机柜后部布线，(b) Open Rack 框架，(c) 基于 Open Rack Wide 的 AMD Helios [[24]](#ref-24)](images/rack-forms.png){#fig-rack-forms}

Open Compute Project（OCP）的 Open Rack [[25]](#ref-25) 把典型设备安装宽度扩到 21 英寸，采用高度为 48 mm 的 OpenU（OU）。以 @fig-rack-forms (b) 中的立柱和承托结构为参照，10 OU 的节距总高是 480 mm，10 RU 只有 444.5 mm。即使两套设备的标称高度都写作“10”，也不能直接混排。还要核实导轨、孔距和背部接口的位置。

Eaton 的 Open Rack V3（ORV3）实现 [[26]](#ref-26) 允许上下两组安装轨分别适配 21 英寸或传统 19 英寸设备。选装集中电源框和垂直母排后，设备可以通过盲插取电。可见，设备安装宽度、机位节距和供电方式可以分别选择，不能看到 Open Rack 字样就认定所有配置完全相同。

分图 (c) 中的 AMD Helios [[27]](#ref-27) 采用 Meta 提交给 OCP 的双宽 Open Rack Wide（ORW）设计。加宽后，同一高度上可以并排组织更多计算和 I/O 部件，同时为线缆转弯、歧管和维护操作分配横向空间。比较双宽与单宽机柜时还要看占地。若一柜容纳的加速器数量翻倍，含维护通道的占地也翻倍，单位面积的设备密度就没有提高。

### 计算托盘、交换托盘与线缆背板

@fig-rack-backplane (a) 把一套整柜设备的前后视图并列起来。正面靠近中段的是交换托盘，计算托盘在其上下分布，电源框布置在两端。转到背面，能看到贯穿多层机位的线缆组件和歧管。分图 (b) 标出了 GB200 的盲插歧管和线缆盒，分图 (c) 则给出一只 Vera Rubin 交换托盘的内部实物。它们分别对应柜体上的固定部分和可沿导轨抽出的部分。

![整柜连接与拆分，(a) 机柜正反面，(b) GB200 背部连接，(c) Vera Rubin 交换托盘 [[28]](#ref-28)，(d) Lenovo GB300 上下进液方案 [[29]](#ref-29)，(e) DGX Vera Rubin 后部爆炸图，(f) 交换托盘接口，(g) 电源框 [[5]](#ref-5)](images/rack-backplane.png){#fig-rack-backplane}

**高速数据。** 从 @fig-rack-backplane (e) 的柜体向外拆看，支架给线缆盒（Cable Cartridge）、供电母排和液冷歧管分别定位。这里的背板（Backplane）由多组无源铜缆和固定连接器组成。线缆盒把大量点到点铜线约束在保护结构内，线两端分别通向计算托盘和交换托盘的插接位置。抽出托盘时，柜背的线束留在原位。重新插入时，导向件保证两端配合，维护人员无须逐根触及背面的连接器，这种对接方式称为盲插（Blind Mate）。

在 Vera Rubin NVL72 的布线方案中，每颗 GPU 有 36 条 NVLink 6 连接，分别到达 36 颗 NVSwitch。分图 (f) 的一只交换托盘有四颗交换芯片，九只托盘正好提供 $9\times4=36$ 颗。每颗交换芯片接 72 个 GPU 端点，因而可以从两端核对连接数

$$
\underbrace{18\times4}_{\text{GPU}}\times36
=\underbrace{9\times4}_{\text{NVSwitch}}\times72
=2\,592.
$$

这里数的是 GPU 到交换芯片的逻辑链路，每条只计一次。单个连接器可以承载多条链路，一条链路也可能占用多对差分线。采购铜缆、连接器或整套线缆盒时，仍要查看线束表。线缆盒本身只负责连通，真正选择转发路径的是交换托盘里的芯片。

**供电。** 分图 (g) 的电源框（Power Shelf）包含六个电源模块。DGX Vera Rubin 的电源框把交流输入转换成 54 V 直流，经柜背的垂直母排（Busbar）送到各机位。分图 (f) 中间的 Power connector 从母排取电，托盘内的配电板再向各部件分配。母排减少了为每个计算托盘单独布置交流输入线的需要，同时把供电触点位置和额定能力变成机柜与托盘的共同约束。

**液冷。** 分图 (f) 的进水口和回水口位于电源连接器两侧，分别接入供液和回液歧管（Manifold）。冷却液在托盘内流经冷板，再汇入回液侧。分图 (d) 的 Lenovo GB300 方案允许从柜底或柜顶接入设施侧管道。这里变化的是管道进柜的位置，托盘仍要对准柜内的接头。该产品采用盲插歧管 [[30]](#ref-30)，具体维护时能否隔离单个支路要查相应机型的服务说明。

**管理与外部网络。** 柜顶的管理交换机（Management Switch）连接计算托盘、DPU 和交换托盘的管理控制器，方便在业务网络异常时查明哪一层设备告警。它与中部的 NVLink 交换托盘承担不同职责。前面板上的计算网线、存储网线和管理线也不会因为背面采用盲插而自动接好。

### 单宽、双宽与分柜集成

同一套高速互联里的计算设备和交换设备，究竟装在几个柜体内？@fig-rack-systems 把三种设计按这个问题并列。绿色代表计算设备，蓝色代表交换或总线设备。(a)、(b) 的数字按托盘计，(c) 按机柜计，色块只表示分组，不代表实际高度或安装顺序。

![计算与交换的安装边界，(a) NVIDIA Vera Rubin NVL72 单宽柜 [[22]](#ref-22)，(b) AMD Helios 双宽柜 [[27]](#ref-27)，(c) 华为 Atlas 900 A3 SuperPoD 计算柜与总线设备柜 [[31]](#ref-31)](images/rack-systems.png){#fig-rack-systems}

**单宽整柜。** @fig-rack-systems (a) 中，九只交换托盘上方有十只计算托盘，下方有八只。十八只计算托盘容纳 36 颗 CPU 和 72 颗 GPU。把交换托盘放在中部，机柜上下两组计算托盘都可以经柜背的线缆盒接入。电源框分布在两端，母排和液冷歧管沿高度方向向各层供电、供液。NVIDIA 在业绩公告 [[32]](#ref-32) 中披露了出货与合作伙伴运行情况。

**双宽整柜。** 分图 (b) 的 Helios 同样把计算和交换放在一柜，ORW 框架为托盘提供更宽的安装面。按 AMD 的 MI455X 方案 [[27]](#ref-27)，18 只计算托盘配 6 只交换托盘，四组线缆盒承载柜内互联，后部冷却接头随托盘盲插，电源框支持多种冗余配置。展品照片 [[33]](#ref-33) 可用于观察柜体外形，具体托盘数以该版设计为准。AMD 在业绩说明 [[34]](#ref-34) 中披露了首批客户机柜上线情况。

**计算柜与总线设备柜分离。** 分图 (c) 的 Atlas 900 A3 SuperPoD [[31]](#ref-31) 最大配置把 384 颗 NPU 分布在 12 个计算柜中，另设 4 个总线设备柜，每柜均为 47U。此时连接从计算柜引出，还要给柜间线束和总线端口留出空间。两类柜体均宽 600 mm，供电采用三相交流输入，计算柜用液冷，总线设备柜用风冷。不能把前面那台 10U 风冷服务器直接当作计算柜的装配单元。

若只按计算柜平均，每柜有 $384/12=32$ 颗 NPU。把总线设备占用的柜位也计入，平均数就变为 $384/16=24$ 颗。柜位决定机房要为这套系统留出多少空间，互联范围则决定哪些设备可以共同执行任务。后者见 [8.3 超节点架构](../03-Supernodes/section.qmd)。

## AI 服务器与机柜的工程约束

机柜里还有 14U 空位，能不能再装一台 6U 服务器？假设已有三台服务器，每台按 12 kW 规划，留给服务器的总功率只有 40 kW。第四台在导轨上放得下，通电后却会把规划负载推到 48 kW。下面先按可以逐台增减的服务器计算，再回到整柜产品核对成套部件。

### 实验二　机位、供电与加速器密度

以 XE9680 为尺寸参照。Dell 给出的最大机箱质量为 107 kg，不带面板时深度为 995 mm，装上理线臂后达到 1,075 mm。即使两架机柜都是 42U，较浅的一架也可能关不上后门。承重还要分别核对导轨的单台载荷、机柜的静态和移动载荷以及机房地面条件。这里假设深度和导轨已经满足要求，只把分给服务器的剩余承重纳入计算。

把 42U 中留给交换与配套设备的高度记为 $U_0$。扣除配套设备、冗余和运行余量后，可分给服务器的功率、散热能力、承重和交换端口分别为 $P,Q,M,L$。每台同构服务器需要 $u$ U、$p$ kW 电功率、$q$ kW 排热能力、$m$ kg 承重和 $\ell$ 个端口。若有 $k$ 台，机位要求 $ku+U_0\le42$，其他资源也必须同时满足对应的不等式。因此

$$
\begin{aligned}
k_U&=\left\lfloor\frac{42-U_0}{u}\right\rfloor,\\
k_P&=\left\lfloor\frac{P}{p}\right\rfloor,\quad
k_Q=\left\lfloor\frac{Q}{q}\right\rfloor,\\
k_M&=\left\lfloor\frac{M}{m}\right\rfloor,\quad
k_L=\left\lfloor\frac{L}{\ell}\right\rfloor,\\
k_{\max}&=\min(k_U,k_P,k_Q,k_M,k_L),\\
N_{\mathrm{XPU}}&=8k_{\max}.
\end{aligned}
$$

实验取 $u=6$、$U_0=10$、$m=107$，假设每台有八颗加速器、占用八个交换端口。按稳态输入电功率全部转成热量估算，取 $p=q=12$ kW。功率和冷却净预算分别为 40 kW、64 kW，另有 600 kg 剩余承重、48 个可用端口。除机箱尺寸、最大质量和八卡配置外，这些数值均为教学假设。切换机箱高度时保持其他参数不变，以便单独观察空间的影响。

```python
# 依次计算机位、供电、散热、承重与交换端口允许的整机数
limits = [(42 - 10) // 6, 40 // 12, 64 // 12, 600 // 107, 48 // 8]
k = min(limits)
print(limits, k, 8 * k)  # [5, 3, 5, 5, 6] 3 24
```

五项上限中最小的是 3。机位占用 $10+3\times6=28$ U，服务器共消耗 36 kW，安装质量按上限算是 321 kg。图中按低位优先排放服务器，预留区放在顶部，中间的空位可以直接看出。

<iframe src="labs/rack.html" title="实验二　机柜正视布局、五项资源占用与功率阶梯" width="100%" height="1200" style="border:0"></iframe>

把功率预算从 40 kW 提到 47 kW，仍然只有 24 颗加速器。到 48 kW 才能放入第四台，60 kW 时达到五台。此后即使提高到 72 kW，第六台仍缺 4U、8 kW 散热能力和 42 kg 承重，曲线停在 40 颗。若承重降至 534 kg，离五台所需的 535 kg 只差 1 kg，设备数却会退回 32 颗。把机箱压到 4U 也补不回这一台。

默认 40 kW 下，4U 和 6U 方案都能装三台。两者的功率占用率都是 90%，含预留区的机位占用率却分别是 $22/42\approx52\%$ 和 $28/42\approx67\%$。节省的 6U 会成为空位，只有增加其他资源的预算，才可能把这些空位转化为计算能力。

阶梯曲线还可以反过来读。在其余条件允许时，第 $k+1$ 台需要的最低功率是 $(k+1)p$。若当前限制来自端口，先装交换机可能增加 $L$，但也会增大 $U_0$、减少服务器可用功率。实验将它们列作独立输入，实际修改方案时要同步更新所有受影响的预算。不同代际或精度下的每颗算力不相同，只有设备和负载口径一致时，加速器数量才适合用来比较算力密度。

**整柜的反向校验。** 回到 @fig-rack-systems (a)，按 DGX Vera Rubin 硬件指南计算，18 只 1 RU 计算托盘、9 只 1 RU 交换托盘和 4 个 3 RU 电源框已占 $18+9+4\times3=39$ RU。还要计入两台管理交换机和其余安装结构。这个小计没有给出整柜高度，更不能据此向柜里再塞一只计算托盘。即使机械空间足够，线缆背板上也必须有相应的接点和空闲的交换端口。电源框额定输出的总和同样不能代替考虑冗余后的可用 IT 功率。

两项实验的[Python 计算与枚举校验](labs/integration.py)可以单独运行。[浏览器计算代码](labs/model.js)读取[同一组输入](labs/inputs.js)，[交叉校验脚本](labs/verify.cjs)比较两端的计算结果。在本节的 `labs/` 目录中运行 `python3 integration.py --check` 可复算两项实验，运行 `node verify.cjs` 可逐项比对。

机位算例假设空位连续、设备同构、每个端口均可用，尚未考虑导轨冲突、液冷分支流量和线缆弯曲半径，因而给出的是这些条件下的数量上限。

### 从现场更换到业务恢复

以一次八路任务中的 GPU 故障为例。现场可更换单元（Field Replaceable Unit，FRU）规定了服务人员可以更换的部件粒度。Dell 的 XE9680 A100 底板维修演示 [[9]](#ref-9) 中，风扇笼后面是 GPU 托盘，托盘内部还有散热组件和 HMC 卡。即使最终更换的只有底板，也要给抽出托盘和复装组件留出空间。

同一个八路任务若运行在两只 DGX Vera Rubin 计算托盘上，抽出其中一只，就会同时移走它的两颗 CPU、四颗 GPU、本地盘和 I/O 设备。另一只托盘的操作系统即使仍在运行，缺少一半参与者的同步操作也无法按原计划完成。后训练任务可能要从检查点恢复，在线推理则需要健康副本接手请求。若要继续已有的 Agent 会话，还得恢复上下文或重放输入。

交换托盘的影响范围更广。一只交换托盘上的四颗 NVSwitch 都接到全柜 GPU。若它们全部退出，每颗 GPU 都会少四条对应连接。布线图可以判断受影响的设备，作业能否继续则取决于隔离、路由重配置与通信软件的恢复能力。

因此，模块化说明部件怎样组合，盲插说明接口怎样对接，FRU 说明现场允许更换什么。带电热插拔还需要硬件和固件明确支持，业务连续性取决于冗余和恢复机制。实际操作应遵循具体机型的断电、隔离和维护要求。供电与冷却的容量设计见 [8.5 集群供配电与散热](../05-PowerCooling/section.qmd)，上架和验收见 [8.6 万卡集群建设与交付](../06-ClusterDelivery/section.qmd)。

## 本节视频

课程《AI 服务器爆炸图鉴》 [[3]](#ref-3) 从通用服务器拆到加速器底板，配套的[机柜拆解课程](https://www.bilibili.com/video/BV1DwtSzGE7Q/) [[35]](#ref-35) 继续沿托盘追踪柜内连接。

<iframe src="https://player.bilibili.com/player.html?isOutside=true&aid=114988018571687&bvid=BV1DktBzLEvb&cid=31551195779&p=1&danmaku=0&t=30&autoplay=0" width="100%" height="500" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"></iframe>

## 总结与思考

两个独立副本可以分别放在两台服务器上。若十六颗 GPU 必须逐层交换结果，就要先追踪这些数据会经过哪些接口。加速器底板把频繁的板内传输留在 GPU 之间，计算托盘把 CPU、GPU 和本地 I/O 组织成可以独立启动的节点，机柜再把多只托盘接到共享的交换、供电和冷却设备上。当计算柜和总线设备柜分开，高速域就能跨越多个柜体。设备怎样装、系统在哪里启动、哪些 GPU 能直接协作、任务依赖哪些节点，是四个需要分别核对的问题。

## 参考与引用

1. []{#ref-1}**产品分析** Dell，[PowerEdge “xs” vs. “Standard” vs. “xa” vs. “xd2”](https://www.dell.com/en-us/infohub/articles/poweredge-xs-vs-standard-vs-xa-vs-xd2)
2. []{#ref-2}**产品图** [FusionServer 1288H V6](https://images.openai.com/static-rsc-4/BTzAYhhbQBdnWsEImVWQ641xS2ukIoEMASi-tPedQ35mYoAnmbOTh6AbGhw70FqL6sxggUJ8zBYafoel8G_v6Zv1FCN4zqB9hqOOTatxWZ6lFi0ZiMjr0jKhVXLMJwPVFJI185UMINmvYzSaJVlFNJYmCDNvPj5qI93xeOptCMg?purpose=inline)、ETB Technologies [PowerEdge R760xa](https://images.openai.com/static-rsc-4/Be6C6g9x4qu8ap4Luip4Iu8mf22Ce09GQSQLJh7vuK5e2tm164hNi8YL0Y6wG-fTfIXmn2M4BgePCDEayEmkF0cnjdv8Ilj5RNHbY7X6SEF_Zhn3QmXFb0bl1vau1VbAgiSVezp6Wt2R5kYr2PlLStLlNo_hQLLZAS0km6Wl0OM?purpose=inline)、Standard Matter [HGX B200](https://images.openai.com/static-rsc-4/YpkObwd_Se46rizxuZgM4HDf-9f3MyeDw3atMT__g1DZA1hBhhpYNYa7ySZmhqkQV_-1ZYIZ3knDWWDlYVE5Z_oqhaAEBqTEyLsINOXuG-tPkoRN9y6mtT6Fm33CcTMzawZ79kn0L6y4Qtf-n3fGkfoj7YdEHwR2kFkgVtVutEE?purpose=inline)、DELTA [Vera Rubin](https://images.openai.com/static-rsc-4/-5k2dwS96zfJ8Vzr966iOvNp6riNYnSH9YhJkVgVrvXLvSjCsIYJxR_BZyTLljjWgtRG9zerq9OC0QwILljsDawCSUKoNHy2jhjVJPs5bKNxOZrmoiRZDD5C8uuJQNuG0Fu5M3_4DCC8lgyxyCH7YSGIeX1DkpZ2s-rEzZ9iFXU?purpose=inline)，[1288H V6 俯视图](https://images.openai.com/static-rsc-4/pkYO9l6mhyGLlmRNaJjP4NotSPt89aOnQ3vnfOVOr0CCEfi4nIUEFMB0SPa9FgonjfFnxAJAl4wp7CNC5IehSgSstmLiHudh2E7J1Q9xgYHiUMO8wRgNr2dim1E-U6RTYqoxpzQ7_32JMwHcW0YnNGUe22P7PF7VRSEWX-lwwXg?purpose=inline)、[G593-ZD1-AAX3 整机](https://images.openai.com/static-rsc-4/G5MBDz29mi8_ccw-cVFvulSjaPECAWBHYJLHKZ4dQJm_cI3_IVMrI0HTJrNG7KrBN12SVCXJsyDnDRBLs0qVc5a86Gx152LxN86tHi9xYrKPxUiUtphj2Y8MBs7amY8fzSTNcTdqywRcwTAbHmMJzWn1NY5rXN3U5BN9JlAN9_0?purpose=inline)、[Vera Rubin 整柜与托盘](https://images.openai.com/static-rsc-4/Jbfmq6C0cNLFHZ0PXWxTvu3YFpYuRtzhbVMm7NElGX94W4HEsgBK2bz6vGol3r290weok8Un_5Q1n1rsM-psb8df7fML8BcY4raBminMtA9B_r7m-uFMiOZlEzbyh0-sLQleWXj7RV3q8Y-VkjqXMlnSPiv_Doq8R-c-YgzXg2g?purpose=inline)
3. []{#ref-3}**课程** ZOMI，[AI 服务器爆炸图鉴](https://www.bilibili.com/video/BV1DktBzLEvb/)，[配套课件](01Server.pptx)
4. []{#ref-4}**产品规格** GIGABYTE，[G593-ZD1-AAX1 (Rev. 3.x) GPU Server](https://www.gigabyte.com/Enterprise/GPU-Server/G593-ZD1-AAX1-rev-3x)，另见 [G593-ZD1-AAX3 (Rev. 3.x) GPU Server](https://www.gigabyte.com/Enterprise/GPU-Server/G593-ZD1-AAX3-rev-3x)
5. []{#ref-5}**硬件指南** NVIDIA，[Hardware — NVIDIA DGX VR NVL72 User Guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)，2026-11-05
6. []{#ref-6}**模组图** ASK [NVIDIA H100](https://images.openai.com/static-rsc-4/kwkBYvdUY8Z2GobOxCEFXybxclpnPOitE5_zc2RyXuJ93HsN8CF7uwapGeOx-Bi7jkzp16Y2M5nQB1c054HMJJJ8WGbHM1bc3P1ofw36NkZeBJtJqxFZ1sAGEAcSt-UMZyoSr3zldMjP8PYiWb39rJdFNOQA65e5BvhsN9zU6ow?purpose=inline)、Express Computer Systems [H100 SXM5](https://images.openai.com/static-rsc-4/G6Yt1QfMrsJqLlcLMHBSEFEzMIw-d_oT1QxA7nT-hZM2Ox_F6kVgJZ2pChsGScTp2KCzHRQXZIaIWuXCNsF-2GVnVFChJIwIozQFI4FRLRn1pgUN7uUMPDkjfUzP4Bd3CuGXYyAkIFVQc9HNM-2pxR27lqGcrrWC1A5NZNMHr9I?purpose=inline)、[HPC-Lösungen](https://images.openai.com/static-rsc-4/HPnnG8G2kjeQYufDaO-xMpUCrBROe8IwAVb3jCTAAdjPWJTSQMkCypoLWxxjHsGo6ECCAHlgld0mxhChr0z1ZNudrgOUTFdamoRAk2sPSFzEjKSAmfVnQ_FfDFiM3wkM8Ot5l3U4BVXq0Evn1fhiaT-G8lM1ou3Q_hbcN3DhKoM?purpose=inline)
7. []{#ref-7}**验收指南** AMD，[AMD Instinct MI300X — AMD Instinct Customer Acceptance Guide](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi300x.html)
8. []{#ref-8}**安装指南** Dell，[PowerEdge XE9680 Rack Integration](https://www.dell.com/en-us/infohub/articles/poweredge-xe9680-rack-integration)
9. []{#ref-9}**维修演示** Dell，[How to replace the GPU Base board on a PowerEdge XE9680](https://www.dell.com/support/resources/en-us/3dviewer/ic140xe9680012204a/how-to-replace-the-gpu-base-board-on-a-poweredge-xe9680)，A100 配置
10. []{#ref-10}**机箱图** Toprated，[Dell PowerEdge XE9680 AI Server in Pakistan](https://images.openai.com/static-rsc-4/vQnyqMmrHQlReGd5pkwWUHyxFiCL087AVHdlu4K6biutbQ5vGS3TdOmTC6h3zliygFDMnaaicf5kf5Zo-vXiywo7LK_giCFMT2gRwTva06y2sL0wIQU8-YYi5mZ97LqOHyzduU9v90SMLyFzZNoQ0LaEp983y0FblhVT7RsYJ-I?purpose=inline)
11. []{#ref-11}**参考架构** NVIDIA，[Components | NVIDIA Reference Architectures](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)，HGX H100/H200/B200，图 1–3
12. []{#ref-12}**平台图** [GZX MI300X | G593-ZX1-AAX1](https://images.openai.com/static-rsc-4/JmcP9CDKdw--rDuwDiakUP2F31NnqVNoGQuByu3RrA7hv8flJac7H91xc0pYujNYLA3MxHLIPBsZeSd77FKcS3TplDzQuT2skuTewlEDYVC8Uwod_IGqUuQtIEYMYNDLLh9MwjTFDemn469g59fA33EamE4vKHNtpgaLa4be-Zo?purpose=inline)
13. []{#ref-13}**节点架构** AMD，[AMD Instinct MI300 series microarchitecture](https://github.com/ROCm/legacy-rocm-build/blob/63fd8390bf645ae3c0c715537025137127f892e3/docs/reference/gpu-arch/mi300.md)，[MI300X 八卡原图](https://github.com/ROCm/legacy-rocm-build/blob/63fd8390bf645ae3c0c715537025137127f892e3/docs/images/shared/mi300-node-level-arch.png)
14. []{#ref-14}**产品规格** 华为，[Atlas 800T A2 训练服务器](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a2)
15. []{#ref-15}**用户指南** 华为，[Atlas 800T A2 训练服务器 用户指南](https://serverflow.ru/upload/iblock/3bf/q2u89s80gevj3m17qvilz9qxunjf4x9e/%D0%A0%D1%83%D0%BA%D0%BE%D0%B2%D0%BE%D0%B4%D1%81%D1%82%D0%B2%D0%BE%20%D0%BF%D0%BE%D0%BB%D1%8C%D0%B7%D0%BE%D0%B2%D0%B0%D1%82%D0%B5%D0%BB%D1%8F%20Huawei%20Atlas%20800T%20A2.pdf#page=35)，文档版本 20，2025-11-17，图 1-2、2-19、2-20，表 2-12、3-2
16. []{#ref-16}**部件图** 天翼云开发者社区，[华为昇腾 Atlas 800T A2 服务器简介](https://images.openai.com/static-rsc-4/2CR558RhPNtn5-3nI7kd-gyjMDCFGmV0aKyCwMCLmm5QQW5C3QT3asNba08UIPBIcrNBMCVhhVHtFvoP91OJGlnZ1mbET_g8NzDf6rwtVmcMQLPytFrqZqnJcMHJvwypW-wham0K2xda57Ce-lKIl2Kz4I-Thomz9rI8sRYVpuk?purpose=inline)，部件编号见华为用户指南
17. []{#ref-17}**产品规格与设备图** 华为，[Atlas 800T A3](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a3)
18. []{#ref-18}**开发指南** NVIDIA，[GPUDirect RDMA](https://docs.nvidia.com/cuda/pdf/GPUDirect_RDMA.pdf#page=29)，Supported Systems
19. []{#ref-19}**系统指南** NVIDIA，[The NVIDIA Grace Blackwell Superchip — NVIDIA GB200 NVL Multi-Node Tuning Guide](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/overview.html)
20. []{#ref-20}**硬件指南** NVIDIA，[Hardware — NVIDIA DGX GB Rack Scale Systems User Guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)
21. []{#ref-21}**板卡与展品图** Continuum Labs [NVIDIA GB200 NVL72](https://images.openai.com/static-rsc-4/DX5MU6bDYDTIp0PrFzdhcUapSRKGhlEinf_kdSxPFAAfbOWU38KZE0rOG_vvYzYmQPnkv-W1apiQC1cpHxoExDY7ZPH8Pua1tW_wYDqCH9FESKEUltoJUv0Or7Z4VPM5L34tMbWgxri_oA9F9RDbWZgngW7bft9f5zboa9L7Oes?purpose=inline)、[NVIDIA Holds Berlin GTC](https://images.openai.com/static-rsc-4/l8X0A5k-dqDl8FjXGjIBqBOV1S8_BDCN6pfxAp2P4ZD7U_9L8mvyTvU0GZQ2sHnGAfjuGU79h_iPY9P2yhVtKXH66PxzwpIaDF7yGlvunhYMcPneD9XVa9C9tppqEiXDlblpHdaQggrfjkQZ9pLxfnXOI3YKtwgzJkiiKHG4f5x_Ok60ztTBm9DDpRkvrS-K?purpose=inline)
22. []{#ref-22}**参考架构** NVIDIA，[System Hardware | NVIDIA Reference Architectures](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware)，Vera Rubin NVL72，图 1–3 和表 2
23. []{#ref-23}**安装手册** APC，[NetShelter CX Installation Manual](https://iportal2.schneider-electric.com/Contents/docs/UPS-JKUR-7SGPQX_R0_EN.PDF#page=5)
24. []{#ref-24}**机柜图** Habr [7 шагов по организации пространства в серверной стойке](https://images.openai.com/static-rsc-4/SpSUBaQN2YuDb0VtF8EUkPxykZN1NbKXOMHGaZRtQ-nKWVgrk8UMCddUpspBQKZZddmga-vha7arnZCCvfy-tPZd2SNIBDP9PWuF-3aSYPnEOB0PqMVOKAgHfElE6I6aXvCYGYGwmnN2uNeZLDxArKIinC3u_NItCzCJJ92OZAo?purpose=inline)、[Deploying Open Compute Rack](https://images.openai.com/static-rsc-4/g54Nf-kB3BXhcn5kC00BELYleI7Ez5N9aDfOt3Gy3RFl5TGPdLF364XIFx0JupqTGzCjNyPxwkycBUFwva1ZjsqiHnN_Ve9dsvMQ9u5ddLDyOfk8rT7pOXBE_rm5A7UNYuCO3WrVSpYUl5CgLIZp0STJbl599PsJM9nn-1EGajk?purpose=inline)、AMD [Helios](https://images.openai.com/static-rsc-4/sMsj9rrL_zEMiDLTNlWi1TVC1ArP5sEJAzIyJ2Q-uJ2uLOM9JRqh88yTGbjdFk2yH2M97R80BXKPBWKhg6yC3-sLINvcvovHnQDFGQ1RJedGeE_y4PC8aQQYkJLToQ6HEpOwCtP6UCgQ1kN3f6rZtS_f9Ids61UbgPAvm8tn7is?purpose=inline)
25. []{#ref-25}**机柜规范说明** Open Compute Project，[Introducing the Open Rack](https://www.opencompute.org/news/introducing-the-open-rack/)
26. []{#ref-26}**开放机柜产品资料** Open Compute Project，[Eaton Open Rack v3 (ORV3)](https://www.opencompute.org/marketplace/facilities-physical-infrastructure/eaton-open-rack-v3-orv3/)
27. []{#ref-27}**整柜参考设计** AMD，[AMD Helios™](https://www.amd.com/en/products/rackscale-solutions/helios.html)，另见 [Introducing AMD CDNA™ 5 and the AMD Helios™ Rackscale Solution](https://rocm.blogs.amd.com/ecosystems-and-partners/cdna5-helios/README.html)
28. []{#ref-28}**结构图与展品图** 大数跨境 [GB200/300 Power Shelf](https://images.openai.com/static-rsc-4/6upGYFrWZE31A0QPDtPwobcL_Djch2xZxJ6C8ytwCk9xsoxMo5Z2qSx-EP0LJ-XjibWYAF_kaIFBVAZ-NzHJFhp3YnMwarWxTfrXjua2epoxhDk66TEHmy2fmqmaFNkf2Xt5-satNMf--ovnncFenv6ae_88_hd-pLjsqdTo7lo?purpose=inline)、易微帮 [NVIDIA GB200 Superchip 及各厂家液冷服务器和液冷机柜介绍](https://images.openai.com/static-rsc-4/nzN-ksFxSqX9Ove2RUgh3svpSmjY3dYQ5VrlRrFE6diwG_ra0Pkjw5R27UwcJmgBsmEygI2Eepeyke0YDJYWpcGhVao4XUuC-O6jLHTx2Px3axoGL5HjYOK0AaPdFRo9ozXie33nY6usIeCcLr8-RLQ52SA70x5WVOtJB_c7gjc?purpose=inline)、LoveChip [Vera Rubin NVL72 交换托盘](https://images.openai.com/static-rsc-4/WtvKZSUp1jgtSqdIGdfeXLwDuVp_qHzyvBt3vRWw9MVl66JW9IRTumbd2omqU-xYttDDEpprR5nEG3WM07QzXEDW6cCiGddZLazc52IdZ0VdgEgJuCnAjv2BuggX4ZW-skWDAaysTwCTqSCDtl4lCydG7EU0zYfv0nE0O_AeURA?purpose=inline)
29. []{#ref-29}**产品指南** Lenovo Press，[Lenovo NVIDIA GB300 NVL72 Rack Scale AI](https://lenovopress.lenovo.com/lp2357-lenovo-nvidia-gb300-nvl72-rack-scale-ai)，[歧管与母排原图](https://images.openai.com/static-rsc-4/5VERfwj18cXsZNKexijFpwL1xc-XITsSuFwsa28WJHYDYx_uSPniKEqwEIl2-s755CB_dWhh-kVHyiKmow9SbmJkonfHjhM85ubzMV-KXmy4Dt8TzCWlfMlgMNaYOiEGm1Hwce6Cq4KbJm5MrxSLQhDfD75LIORZ_Xty9nHbeO4?purpose=inline)
30. []{#ref-30}**数据表** Lenovo Press，[Lenovo NVIDIA GB300 NVL72](https://lenovopress.lenovo.com/datasheet/ds0207-lenovo-nvidia-gb300-nvl72)
31. []{#ref-31}**产品规格** 华为，[Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)，[整机原图](https://e-file.huawei.com/marketingcloud/pep/asset/2000000101/images/products/computing/ascend/atlas-900-a3-superpod/overview.png)
32. []{#ref-32}**业绩公告** NVIDIA，[NVIDIA Announces Financial Results for Third Quarter Fiscal 2027](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2027/)
33. []{#ref-33}**展品与彩页** CDS News [AMD Helios MI450 rack stole the spotlight at OCP Summit 2025](https://images.openai.com/static-rsc-4/ZqvfOr6DjfBBu4Az0IXj2kgpD5MIU9xLC97quenNFxyyhyU7gU5bC8vYZjq_9pmD7GMIftvmQbYIS3K9k_Nt_TL_XgmlI7-qnewGHnehvRgpm2WWZigjKEuCV3Hm3upwDypOaTOOmStrfiFDyndIn_rGkY0aHttZurIepRakXUU?purpose=inline)、华为 [Atlas 900 A3 SuperPoD 超节点](https://images.openai.com/static-rsc-4/E_o9sK5BiUDlgQ_4dRMmw9Duoz8u4xXVxO7Kv7NRtJiEUmehjyscgtSbKMJKia5zNKHBNPA_pEqxROQNu9uSduAVr8VuR18QIfzlqZTVm__zHfkc8xUg0p2uvJPs0mBj3r3qrwGPOPHhH8kulEx_2-NC7Jxpod_IIFBjL6wWXT0?purpose=inline)，25H2
34. []{#ref-34}**业绩说明** AMD，[AMD Third Quarter 2026 Financial Results Prepared Remarks](https://newsroom.amd.com/documents/2026/11/84f4476b-f064-4f0f-957c-fe484853e178.pdf#page=3)，2026-11-03
35. []{#ref-35}**课程** ZOMI，[AI 机柜、服务器机柜爆炸图鉴](https://www.bilibili.com/video/BV1DwtSzGE7Q/)
36. []{#ref-36}**产品照片** [Broadberry，Configure Online Dual Processor Socket Server](https://www.broadberry.fr/dual-processor-sockets-rackmount-servers)
37. []{#ref-37}**产品照片** [iThome，搭 H100 與第四代 Xeon-SP，輝達 AI 整合應用設備今年上半登場](https://www.ithome.com.tw/review/155129)
38. []{#ref-38}**产品资料** [NVIDIA，GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
39. []{#ref-39}**硬件架构** [NVIDIA，HGX H100/H200 8-GPU Baseboard，图 1](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components.html)
40. []{#ref-40}**用户手册** [NVIDIA，DGX H100/H200 User Guide，GPU Tray Components](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)
41. []{#ref-41}**参考架构** [NVIDIA，DGX SuperPOD Architecture，H100 版，图 2、3](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/dgx-superpod-architecture.html)
