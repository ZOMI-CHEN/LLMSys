<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.3 PCIe 与 CXL 互联架构 (DONE)

GPU 0 算完一层，要把激活值交给 GPU 7。如果两张卡装在同一台服务器里，数据会经过 PCIe 交换芯片吗？把接收方换成另一台服务器里的 GPU，答案又会怎样变化？

在传统的 PCI Express（PCIe）八卡服务器里，CPU 加载权重、GPU 之间交换激活值、网卡读取梯度，都可能经过同一颗 PCIe 交换芯片。到了 NVIDIA GB200 和 GB300 NVL72，72 颗 GPU 可以通过 NVLink 和 NVSwitch 组成一个计算域。即便 GPU 7 在另一个计算托盘里，域内传输仍可走 NVLink。若 GPU 7 在另一台超节点上，数据通常还要经过两端的网卡和中间的网络。

**为什么要把计算通信与通用 I/O 分开？** 张量并行时，一层计算可能多次等待其他 GPU 的结果。如果这些数据和网卡、存储流量争用同一出口，一次权重加载就可能拖慢整组 GPU。专用计算互联让高频同步流量绕开这个出口，PCIe 仍可能决定网卡多久能取走梯度、SSD 多快能把样本送入显存。

对照 NVIDIA [两代计算托盘](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html#compute-trays) [[57]](#ref-57) 和 [GB300 逻辑接线图](../05-NVLink/section.qmd#fig-compute) [[58]](#ref-58) 可以看到这种分工。Grace CPU 与本地 GPU 通过 NVLink-C2C 相连。每个托盘另有四个集群网卡端口，DGX GB200 用 ConnectX-7，DGX GB300 用 ConnectX-8。托盘里还有 BlueField-3 DPU 和 NVMe SSD。

| 数据经过哪里 | 典型互联 | PCIe 与 CXL 承担的工作 |
|:---|:---|:---|
| 封装内的两颗 Die | 专用 D2D、UCIe | 可跨 Die 承载片内事务或 PCIe、CXL 协议流量 |
| CPU 与 GPU | PCIe、NVLink-C2C | 主机常通过 PCIe 配置设备和搬运数据，部分平台另有一致性接口 |
| 节点内的 GPU 之间 | PCIe P2P、Infinity Fabric、NVLink | 没有专用接口或通信量较小时，可用 PCIe 对等传输 |
| 超节点计算域内 | NVLink、UALink、采用 SUE 的以太网、UB 等 | 专用互联承担密集的层间或层内通信，PCIe 可同时服务外围设备 |
| GPU 与网卡 | PCIe、平台专用接口 | 网卡通过可访问的显存窗口读写数据 |
| GPU 与本地 SSD | PCIe 上的 NVMe | 存储控制器通过 DMA 搬运数据，能否直达显存取决于平台 |
| 主机与扩展内存 | CXL、专用内存互联 | CXL 提供内存访问语义，可用于扩容、分层和池化 |
| 跨计算域 | InfiniBand、以太网 | PCIe 常负责节点内到网卡的一段，跨节点传输由网络承担 |

表中列的是架构选择，不能只凭卡数判断实际路径。AMD MI355X 八卡平台 [[59]](#ref-59) 用 Infinity Fabric 连接 GPU，每卡另有一条 PCIe 5.0 x16 接主机。Astera Labs 的 Scorpio P-Series 则可以用 PCIe 连接八张卡，@fig-scorpio 展示了具体接线。厂商的应用拓扑 [[22]](#ref-22) 还展示了单颗 320 Lane 交换芯片单跳连接 16 张卡的方案。为四到八卡推理节点或多芯片 NPU 板选型时，可以先算共享端口能否满足通信时限，再权衡专用接口的面积、功耗和成本。

**内存扩容要另看一条路径。** Compute Express Link（CXL）让主机可以访问扩展内存，并按需组织内存池。上面的高端计算域仍以 GPU 本地高带宽内存（HBM）承载活跃数据。评估超节点时，不能默认 GPU 可直接读写共享的 CXL 内存。

## PCIe 互联架构

沿用 [6.1 节](../01-NetworkModel/section.qmd) 的通信量与时限、[6.2 节](../02-PhysicalLayer/section.qmd) 的物理链路，下面先看**基础 I/O 互联如何搬运数据**，再看**异构内存互联如何让主机访问设备内存**。本节容量按 1 KB、1 MB、1 GB 分别为 $2^{10}$、$2^{20}$、$2^{30}$ B 换算，厂商与论文规格沿用原标称，带宽按 $1\,\mathrm{GB/s}=10^9\,\mathrm{B/s}$ 计算。

回到 GPU 0 和 GPU 7。为了看清 PCIe 的能力边界，假定两卡接在同一颗 PCIe 交换芯片下，已开通对等访问（Peer-to-Peer，P2P），这次由 GPU 0 通过 PCIe 主动写入 GPU 7。激活值是连续的 BF16 Tensor，形状为 $[8192,4096]$，大小为 $8192\times4096\times2=67{,}108{,}864$ B，即 64 MB。

如果下一层在 1.5 ms 后就要读到全部数据，独占一条有效带宽为 55 GB/s 的路径，光传数据就要 1.22 ms。剩下的 0.28 ms 够不够发起搬运、等待交换端口和通知 GPU 7？回答这个问题，需要知道**计时开始时数据在哪里，计时结束时谁已经能看见它**。

### 加速器内部互联与节点拓扑 {#节点内部互联与拓扑}

从 @fig-chiplet 顶端的 GPU 0 开始。AI Core 按小块产生结果，先在寄存器或片上 SRAM 中累积，再按程序的布局写到输出缓冲区。假定这次输出最终落在源卡的高带宽内存（HBM）里。搬运引擎看到的是源地址、目的地址和长度。只要内存连续，把这个 Tensor 重新解释成 $[4096,8192]$ 并不会改变线上传输的字节。若要在内存中转置，或只传每行的一部分，就得先重排、打包或提交多段搬运。

![一份 64 MB 激活值从 GPU 0 到 GPU 7 的路径。两端都以 I/O Die 连接 HBM 为例](images/activation.png){#fig-chiplet width=100%}

沿箭头往下看，先定位两次 HBM 写入，再找出启动下一层所需的同步点。

1. **产生与驻留，① 至 ③。** 计算芯粒（Compute Die）的缓存按行处理访存，片上网络（NoC）把请求送往负责该地址的内存控制器。图中控制器在 I/O Die，写出的数据要经两侧 Die-to-Die（D2D）适配器和 PHY 跨过封装内的连接，才能进入 HBM。此时数据仍在 GPU 0 上。
2. **发起与搬运，③ 至 ⑤。** 驱动事先建立对端地址映射，提交描述符并设置依赖。等生产者的写入对直接内存访问引擎（DMA Engine）可见，DMA 才按地址读回数据、发起对等写。I/O NoC 把数据送到协议桥，PCIe 控制器组织事务，PHY 把链路层交下来的内容串行送上各条 Lane。信号经过封装引脚和板上走线，途中可能还有连接器和 Retimer。
3. **交换与消费，⑥ 至 ⑦。** 独立交换芯片接收分组，按目标地址选择出口，缓冲并调度可发送的数据。第二条 PCIe 链路把它送到 GPU 7。接收控制器把对等窗口内的地址映射到本地缓冲区，经 NoC 和内存控制器写入 HBM。等写入对消费方可见、同步依赖满足，GPU 7 的 AI Core 才能安全读取。若片上缓存未命中，内存控制器从 HBM 取回的数据还要经 I/O NoC 和 D2D 送回计算芯粒。

CPU 负责建立访问关系，P2P 有效载荷可直接在两张卡之间传输。这里把 1.5 ms 的起点放在**源 HBM 中的数据已就绪**。按图中的部署，源卡的 DMA 和 HBM 控制器都在 I/O Die 一侧。发出数据时可以绕过源卡的 Compute Die，目标卡读回数据时却可能再次跨 Die。若从第一块计算结果产生时开始计时，或 DMA 位于另一颗 Die，就要重新画出跨 Die 的字节流。单片式 GPU 可以完全省去这段封装内连接。

**在真实 GPU 上找到这些边界。** AMD 的 CDNA 3 白皮书 [[1]](#ref-1) 在 [Figure 1](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf#page=3) 标出计算芯粒、I/O 芯粒和 HBM3 堆栈的相对位置。该图也画了 CPU 芯粒，区分型号要看 Figure 2。看 @fig-dies (a) 中 AMD ROCm [[2]](#ref-2) 给出的两种布局。左侧 MI300A 有三颗 CPU 芯粒（CCD）和六颗加速器计算芯粒（XCD），右侧 MI300X 则有八颗 XCD。

[]{#fig-xcd}

![从封装到计算芯粒。左上和下方为 AMD ROCm 原图，右上示意一颗 IOD 与计算芯粒、HBM3 的关系，各图独立缩放。[查看大图](images/mi300-views.png)](images/mi300-views.png){#fig-dies width=100%}

把 MI300X 的任意一颗 XCD 放大，看 @fig-dies (c)。左侧硬件调度器与中间四个异步计算引擎（ACE）负责分派工作，顶部的计算单元（CU）执行运算。图中从 CU0 排到 CU39，MI300X 每颗 XCD 实际启用 38 个 CU，八颗合计 304 个。沿一次访存往右看，这些 CU 共享 4 MB L2（16 个 256 KB 通道）。

再沿 @fig-dies (b) 从 XCD 走到下方的 I/O Die（IOD）。白皮书第 10 页给出从 L2 往外的接口。每颗 XCD 以 16 条各宽 64 B 的通道连接 IOD，接口合计宽 1024 B。MI300X 有四颗 IOD，每颗上方堆叠两颗 XCD。IOD 集成 Infinity Cache 和 HBM3 接口，访问可以在缓存中得到满足，也可以继续到内存。这里的通道宽度缺少时钟、占用率和访问模式，不能直接换算成 PCIe 带宽。

**封装怎样接到底板？** 从 @fig-boards 左图底部的一排触点看起。PCIe 插卡（AIC）靠金手指插入插槽，开放加速器模组（OAM）通过板对板连接器装到通用底板（UBB）上。两种外形都能承载 PCIe。图中用 Quadro P1000 [[47]](#ref-47) 和 MI325X [[48]](#ref-48) 的实拍辨认外形，再到 OCP 的 UBB 2.0 参考图 [[49]](#ref-49) 上找两排模组位置。

![PCIe 插卡、OAM 模组与八模组底板。前两幅为不同产品实拍，右图为 OCP 参考布局，各自独立缩放。[查看大图](images/accelerator-boards.png)](images/accelerator-boards.png){#fig-boards width=100%}

回到 [MI300X 模组](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)和[八卡平台](https://www.amd.com/en/products/accelerators/instinct/mi300/platform.html)。AMD 的平台简报 [[3]](#ref-3) 给出八个 OAM 在底板上的布局。它们共用一块 $417\times553$ mm 的 UBB 2.0。白皮书第 15 页说明，IOD 的多用途互联可配置为 PCIe 5.0 x16。对照 [MI300X 节点图](images/mi300-node-level-arch.png) 与 @fig-amdnode 中的 MI355X，可以看到两代平台如何分开连接计算和 I/O 设备。

![AMD MI350 系列八卡平台原图，适用于 MI350X 与 MI355X。红线连接其他 GPU，黄线通向主机与 I/O 设备，浅蓝线连接两颗 CPU。AMD ROCm [[59]](#ref-59)](images/mi350_platform.png){#fig-amdnode width=88%}

从左侧任取一个 OAM，沿红线能直接数到另外七个模组。再沿黄色 PCIe 链路穿过 Retimer 和板边连接器，才会到达下方可选的交换芯片和网卡、存储分支。**给网卡换一个 PCIe 插槽，可能改变跨节点通信的路径，却不会改变这七条红线。** 测量时要先确认拷贝选中了哪套互联。

以上是 AMD 的实际设计。下面换成一套采用 AXI 和 UCIe 的通用设计，说明片内请求怎样到达片外端口。

### AXI 片内事务与跨 Die 传输 {#axi-d2d}

假设 DMA 引擎要从主机读取连续的 4 KB 权重数据，它需要逐个地址发起读取吗？在采用 Arm AMBA AXI4 接口 [[46]](#ref-46) 的设计中，DMA 可以用一次突发（Burst）描述一串传输。它在读地址通道 `AR` 上给出起始地址、每拍字节数、拍数和读 ID，数据经读数据通道 `R` 分拍返回。写入则使用写地址 `AW`、写数据 `W` 和写响应 `B` 三个通道。

设起始地址按 4 KB 对齐，数据通道宽 256 bit。每拍传满 32 B，地址逐拍递增，这块权重恰好需要 $4096/32=128$ 拍。DMA 设置 `ARSIZE=5`（每拍 $2^5$ B）和 `ARLEN=127`（拍数减一）。返回的 `RID` 对应请求的 `ARID`，最后一拍带有 `RLAST`。

**128 拍需要多少个周期？** 每个通道独立握手。只有在时钟上升沿同时采到 `RVALID` 和 `RREADY`，DMA 才接收一拍。若 DMA 的缓冲区已满，拉低 `RREADY`，发送端就要保持当前有效数据。即便数据源能连续供数，返回期间暂停 16 个周期，也得用 144 个周期才能收完，尚未计入首拍等待。

AXI 规定接口两端如何交接，NoC 负责把事务送往相应目标。若多个计算单元还要缓存同一地址的数据，就需要跟踪副本与写权限。AMBA CHI 等一致性协议提供探查与响应机制，单靠 AXI 的握手无法判断其他缓存是否持有更新的副本。

**跨 Die 要保留什么？** 在 Synopsys 的 UCIe 协议栈 [[4]](#ref-4) 中，@fig-ucie 的三类协议流量都可经 FDI 交给适配器，再经 RDI 交给 PHY。适配器按协商模式处理复用、检错和重试。这段连接只跨封装内的两颗 Die，传输成功也无法证明 GPU 7 已经收到数据。

![Synopsys 白皮书 Figure 3。Streaming、CXL 和 PCIe 共享 UCIe 适配器与物理层](images/ucie.png){#fig-ucie width=54%}

Synopsys UCIe Controller IP [[5]](#ref-5) 支持通过 Streaming 适配 AXI、CXS 或 CHI C2C，也支持 PCIe 与 CXL 协议流量。沿 @fig-partition 上下两条路径各走一次，就能看到**同一次读请求由哪颗 Die 负责跟踪**。

![两种教学划分。箭头沿出站请求方向从左上走到右上，响应反向返回](images/partition.png){#fig-partition width=94%}

- **A，桥在 I/O Die。** Compute Die 的适配器把 AXI 地址、属性、ID 和必要的数据封装到 Streaming 上，对侧恢复事务，交给 I/O Die 的桥。发往 PCIe 的请求到这里才获得 Tag。若要跨 Die 保持一致性，可由两端匹配的 CHI C2C 网关传递一致性消息，保留探查与响应所需的状态。
- **B，协议处理前移。** Compute Die 先生成 PCIe 或 CXL 协议流量，经 UCIe 交给 I/O Die 的适配逻辑，后者处理外部链路与 PHY。若读请求在计算侧分配 Tag，相应的完成信息也必须送回计算侧。具体在哪一端终止链路、怎样分配缓冲和信用，需要两侧共同约定。

两种划分都可以实现同一个软件接口，芯片调试时观察的计数器却不同。A 可以比较跨 Die 的 AXI 突发数和外部读请求数，B 则要看已经分包的协议流量。这里采用通用设计举例，封装和 PHY 见 [5.10 节](../../05-Chips/10-Chiplets/section.qmd)。

### PCIe 控制器与事务传输 {#pcie-协议栈与事务传输}

**刚上电的 GPU 0 怎么知道往哪里写？** @fig-init 上排先建立通路。链路训练确定速率和宽度，固件或操作系统通过根复合体（RC）枚举桥和端点，分配总线号、设备基址寄存器（BAR）所需的地址空间，并配置沿途的桥窗口。驱动按平台的 P2P 规则 [[23]](#ref-23) 核对两端能力、交换端口重定向策略与地址转换条件，才为 GPU 0 建立可用的对端映射。

![GPU 0 主动写向 GPU 7。上排的映射在有效期内可复用，下排随搬运任务重复执行](images/peer-setup.png){#fig-init width=100%}

上排属于**控制面**。CPU、固件和驱动建立并维护映射与权限，映射有效时可以反复使用。下排从一次任务提交开始。驱动填好源地址、对端地址和长度，通过内存映射 I/O（MMIO）写门铃。接下来由**数据面**搬运激活值，DMA 发包，交换芯片选出口，GPU 7 将窗口内的偏移映射到本地缓冲区。CPU 无须逐包处理数据。

例如把这份激活值按 4 KB 分成 16,384 块。若对等窗口从 $A$ 开始，偏移从零起算，第 $j$ 块的目的地址为 $A+4096j$。在片内，这可以是 AXI 写地址通道的一次突发，数据在写数据通道上分拍到达。源端的事务层负责把这段写拆成一个个 Memory Write（MWr）事务层包（TLP）。目标设备接收后把地址和字节使能还原成本地写事务。交换芯片无需知道 $j$ 对应矩阵的哪几行。

AMD PG194 的 [Figure 1](https://www.xilinx.com/support/documents/ip_documentation/axi_pcie3/v3_0/pg194-axi-bridge-pcie-gen3.pdf#page=8) [[6]](#ref-6) 展示了两个方向。Slave Bridge 接受片内发起的请求，Master Bridge 把入站 PCIe 请求还原为片内访问。二者从 AXI 一侧命名。AXI4-Lite 负责寄存器访问，AXI4-Stream 衔接 PCIe 集成模块。这是 FPGA Gen3 IP 的分工示例，以下参数另行设定。

**接收方主动读时，先走的是请求。** 沿用 4 KB 权重读，假设 GPU 0 从主机取数。@fig-layers 省略了中间的交换芯片，每跳分别完成链路确认和重放。按 @fig-partition 的方案 A，设 DMA 在 Compute Die，PCIe 桥和 HBM 控制器在 I/O Die。

![GPU 主动读取主机内存。蓝色请求和绿色数据完成包方向相反，链路确认和重放逐跳进行](images/layers.png){#fig-layers width=95%}

1. **发请求。** DMA 取出描述符，通过 NoC 发起 AXI 读突发。UCIe 适配器把请求送到 I/O Die。桥拆分请求，PCIe 控制器分配 Tag。Memory Read（MRd）包携带地址、长度和请求方信息，此时线上还没有权重数据。
2. **取数据。** 交换芯片按地址将请求转到主机。启用 IOMMU 时，平台按映射翻译地址并检查权限。主机从内存子系统取数，在支持 I/O 一致性的平台上，最新副本也可能来自 CPU 缓存。
3. **收数据。** 主机把权重放入带数据的完成包（Completion with Data，CplD）。交换芯片按请求方标识送回 GPU 0。桥按 Tag 和偏移重组数据，经 UCIe 将 AXI 读响应送回 DMA。
4. **让计算接着跑。** 这颗 DMA 再经 NoC 和跨 Die 接口把数据写到 I/O Die 所连的 HBM。待写入可见、消费任务等到相应同步事件，AI Core 才能安全读取。若 DMA 也在 I/O Die，回填 HBM 就可省去这次跨 Die 往返。

若 GPU 7 主动向 GPU 0 请求激活值，GPU 0 的控制器将窗口地址映射到本地 HBM，取数后向 GPU 7 返回 CplD。包的去向由地址或请求方标识决定，交换芯片无需区分激活值和权重。

读请求 [[7]](#ref-7) 需要等待 Completion，属于 Non-Posted 事务。反过来，GPU 也可以把计算结果连同目的地址装进 Memory Write（MWr）发往主机。这种 Posted Write 无须等对端为每次写返回事务层完成包。链路层确认只能说明相邻接收端收到了相应数据，不能据此断言另一颗处理器上的线程已经可以安全消费结果。生产者写数据、发布完成标志和消费者读取之间仍有顺序要求。

还有两个容易混淆的等待条件。**流控信用（Credit）**代表接收侧可接纳的包头和数据空间。发送端按事务类别检查额度，接收端释放空间后再通告更新。**重放缓冲区（Replay Buffer）**则在发送侧保留尚未确认的内容，供出错后重传。在传统非 FLIT 模式下，接收端检查链路序号和 LCRC，通过 ACK/NAK 等机制协助恢复。FLIT 模式把保护和重放的粒度改到固定长度的传输单元。信用耗尽时，即便没有误码，发送端也得暂停。

回到 4 KB 的读操作。最大读请求长度（MRRS）约束单个请求能索取多少数据，最大有效载荷（MPS）约束一个携带数据的 TLP 能装多少。设地址按 4 KB 对齐，MRRS 为 512 B，MPS 为 256 B，且每次按上限打包。GPU 发出 8 个读请求，主机返回 16 个 CplD。若改为等量的 Posted Write，可以用 16 个 MWr 送完。实际还要看地址对齐、请求不可跨越的 4 KB 边界、读完成边界及完成方的拆分策略。把 MRRS 调大一倍，完成包数量未必减少。

回到 [AXI 算例](#axi-d2d)。在 @fig-burst 左侧，DMA 只发出一次 128 拍的读突发。在桥的另一侧，同一块 4 KB 数据已拆成 8 个请求。桥若要同时发出全部请求，就需要 8 个可区分的在途 Tag。

![4 KB 读取的请求与返回。虚线表示桥内保存的关联状态，右侧从下往上读](images/burst.png){#fig-burst width=96%}

对照传统 TLP 的[读请求头格式](https://cdrdv2-public.intel.com/654377/ug_pci_express_10_1.pdf#page=301) [[8]](#ref-8)，地址决定去向，Requester ID 标识谁在等数据，Tag 区分该请求方尚未完成的多次读取。桥可以为每个 Tag 记录原 AXI ID、突发内偏移和待收字节数。例如第 3 个请求对应偏移 1024 至 1535 B。即使它的两包数据先于第 2 个请求到齐，也只能先放进对应位置。桥须遵守 AXI 的顺序要求，用 `RID` 返回原读 ID，在最后一拍置 `RLAST`。一个 AXI ID 可以复用，不能直接拿来替代所有 PCIe Tag。

若 DMA 持续拉低 `RREADY`，积压的完成数据先占满桥内缓冲，随后可能限制新读请求的发出和链路信用的返还。写方向则分别接收 `AW` 地址和 `W` 数据，根据 MPS 与地址边界形成 MWr。AXI 的 `B` 通道返回桥侧写响应，远端 PCIe 设备并没有为每个 Posted Write 发回 Completion。

把对齐、满包的假设沿用到整个 64 MB。**Push** 时 GPU 0 主动写，按 256 B 一包，共 $2^{26}/256=262{,}144$ 个 MWr。**Pull** 时 GPU 7 先向 GPU 0 发 $2^{26}/512=131{,}072$ 个 MRd，再收 262,144 个 CplD。只有在一笔读的所有完成包都收齐后，才能把它的 Tag 交给后续读复用。两种方法中，64 MB 数据都从 GPU 0 流向 GPU 7，只有 Pull 还要让读请求逆向穿过交换芯片。

把其中一次写入放大到 @fig-formats。这里用 @fig-partition 的方案 A，假设数据从计算侧跨 Die 发往 I/O Die 上的桥。每个 4 KB 突发有 128 拍数据，桥按 256 B 拆成 16 个 MWr。交换芯片能看到目标地址和载荷长度，无法从包头得知这段字节原来是几行激活值。

![同一份激活值在六层接口上的表示。AXI 各通道分开握手，图中只列出部分拍和包。FLIT 与 Lane 以 PCIe 6.0 的 64 GT/s 模式为例，波形仅作示意](images/formats.png){#fig-formats width=100%}

在 FLIT 模式下，单个传输单元只留 236 B 给 TLP，连一个满载 256 B 的写包都装不下。PCI-SIG 的示例 [[9]](#ref-9) 中，@fig-flit 下方的 FLIT 10 装进了 TLP 4 和 5，TLP 7 却延续到后面的多个 FLIT。重放定位到链路传输单元，桥匹配的仍是读事务。因此 16 个 CplD 不能直接折算成 16 个 FLIT。

![PCI-SIG 教学材料第 16 页。下方分段示意 TLP 与 FLIT 边界，红叉表示链路错误](images/flit.png){#fig-flit width=100%}

### PCIe 链路带宽与传输效率

链路上有三种值得分开计量的带宽。$B_{\mathrm{raw}}$ 是按标称传输速率得到的单向原始带宽，$B_{\mathrm{link}}$ 是扣除线路编码或固定封装后可供事务使用的上限，$B_{\mathrm{payload}}$ 只计应用需要的有效数据。令 $R$ 为每 Lane 标称 GT/s 数值，$w$ 为 Lane 数，按 PCIe 公布的传输速率口径，有

$$
B_{\mathrm{raw}}=\frac{Rw}{8},\qquad
B_{\mathrm{link}}=B_{\mathrm{raw}}\eta_{\mathrm{link}},\qquad
B_{\mathrm{payload}}\le B_{\mathrm{link}}\eta_{\mathrm{TLP}}.
$$

带宽用十进制 GB/s，$1\ \mathrm{GB/s}=10^9\ \mathrm{B/s}$。PCIe 6.0 和 7.0 的 GT/s 数值已经反映 PAM4 带来的比特率，不再乘 2。参考 PCI-SIG 对 FLIT 的说明 [[10]](#ref-10)，下表把常见的 x16 单向标称值和能留给 TLP 的空间并列，便于辨别资料中的统计口径。

| PCIe | 每 Lane（GT/s） | 原始单向（GB/s） | 扣除的固定开销 | TLP 空间上限（GB/s） |
|:--|--:|--:|:--|--:|
| 3.0 | 8 | 16 | 128b/130b | 15.75 |
| 4.0 | 16 | 32 | 128b/130b | 31.51 |
| 5.0 | 32 | 64 | 128b/130b | 63.02 |
| 6.0 | 64 | 128 | 256 B FLIT | 118 |
| 7.0 | 128 | 256 | 256 B FLIT | 236 |

在 64 和 128 GT/s 下，一个 256 B FLIT 中有 236 B 用来容纳 TLP，另有 6 B 链路层载荷、8 B CRC 和 6 B 前向纠错（FEC）信息。接收端先尝试纠错，再用 CRC 检错，必要时重放。TLP 可以跨 FLIT，一个 FLIT 也能容纳多个 TLP 的内容。236 B 里面仍然有包头、可能的填充和其他非应用字节。PCI-SIG 发布的 7.0 规范给出的 x16 双向合计 512 GB/s，对应上表最后一行的两倍原始单向值。具体服务器能协商到哪一代、多少条 Lane，取决于整条路径的产品支持和部署情况。

在非 FLIT 链路上，若把一个数据包的固定开销合计为 $H$ 字节，数据为 $P$ 字节，连续满包时可粗估 $\eta_{\mathrm{TLP}}=P/(P+H)$。仅作敏感性分析，取 $H=20$ B，$P$ 从 64 B 提到 256 B，效率就从 76.2% 提到 92.8%。这个算例没有计入周期性的链路维护、反向请求、流控停顿和重传。短包尤其容易受包处理速率限制。

外部端口加宽后，片内能否跟上？设单方向 AXI 数据通道宽 $W$ bit，时钟 $f$ Hz，能并行工作的通道数为 $k$。每条通道每拍传一次，理想上限为 $B_{\mathrm{AXI}}=Wfk/8$ B/s。若每段都要通过同一份有效数据，且各段能流水工作，则

$$
B_{\mathrm{eff}}\le\min\left(
B_{\mathrm{NoC,compute}}, B_{\mathrm{AXI}}, B_{\mathrm{UCIe}},
B_{\mathrm{NoC,IO}}, B_{\mathrm{external}}, B_{\mathrm{target}}
\right).
$$

只把数据确实经过的段列入最小值。各段按同方向的有效数据计，AXI 握手有空拍时还要乘实际占用率。512 bit、1 GHz 的单通道理想带宽为 64 GB/s，恰好等于 Gen5 x16 原始单向速率，只及 Gen6 x16 的一半。即使把通道增到两条，若 UCIe 只分到 64 GB/s，瓶颈也只是移到了封装内。

这一差别在开篇的计时中很重要。若 64 MB 已经驻留在 I/O Die 直连的 HBM，只需考察从该内存到目标的剩余路径。若改成从计算侧缓冲区连续输出，数据必须经过 AXI、D2D、I/O Die 和外部端口，就要把这四段全部计入。不能先假设拷贝绕开 D2D，又用 D2D 速率限制它。

即使数据包够大，读带宽还可能卡在**在途字节数**上。若每个请求平均取回 $Q\le\mathrm{MRRS}$ 字节，从发出到相应请求资源可复用的平均时间为 $RTT$，最多有 $N$ 个请求在途，那么一个往返周期内最多周转 $NQ$ 字节。令 $B_{\mathrm{eff}}$ 表示没有读窗口限制时的持续有效带宽，则

$$
B_{\mathrm{read}}\lesssim\min\left(B_{\mathrm{eff}},\frac{NQ}{RTT}\right),\qquad
N_{\min}=\left\lceil\frac{B_{\mathrm{eff}}RTT}{Q}\right\rceil .
$$

例如 $B_{\mathrm{eff}}=55$ GB/s，$RTT=0.5$ μs，链路要维持 27,500 B 在途。每次读 512 B，至少需要 54 个请求。32 个请求只能支撑 32.768 GB/s。可用 Tag 数 [[7]](#ref-7)、DMA 队列、完成缓冲空间以及请求发射速率中的任何一项都可能限制这个窗口。写入也会受信用和缓冲约束，但不需要靠读请求的 Tag 周转来供数。

对于一次大小为 $S$ 的独立传输，再加上提交、启动和首批数据返回等固定开销 $\alpha$。用 $B_\infty$ 表示该方向最终能维持的稳态吞吐，读方向取上述两项的较小值，写方向在本例中取 $B_{\mathrm{eff}}$。于是

$$
T(S)=\alpha+\frac{S}{B_\infty},\qquad
B_{\mathrm{app}}(S)=\frac{S}{T(S)}
=\frac{B_\infty}{1+\alpha B_\infty/S}.
$$

当 $S=\alpha B_\infty$ 时，固定开销恰好等于数据传输时间，应用吞吐达到稳态的一半。要达到 90%，块长需增至 $9\alpha B_\infty$。这里 $\alpha$ 只计一次，$RTT$ 用来估算稳态窗口，不再为每个读包串行加一次往返。该近似忽略了首尾不满批和短传输的离散效应。

下面的实验把 4.0、5.0、6.0 x16 的持续有效带宽分别设为 28、55、112 GB/s，均为教学输入。除厂商标称容量外，本节数据块与缓存容量按 $1\ \mathrm{KB}=1024$ B、$1\ \mathrm{MB}=1024$ KB、$1\ \mathrm{GB}=1024$ MB 换算。先观察默认 4 KB 的读操作，再把在途请求从 32 调到 128，最后切换成写操作。

<iframe src="labs/lab.html?link" title="AXI 与 UCIe 带宽匹配、PCIe 读窗口及事务分段" width="100%" height="1390" style="border:0"></iframe>

默认两条 512 bit 通道在 1 GHz 下并行，UCIe 也有 128 GB/s 可用。此时 5.0 和 6.0 的数据块吞吐曲线重合。两条链路同受 32.768 GB/s 限制，4 KB 传输用时约 $1+0.125=1.125$ μs，应用吞吐仅为 3.64 GB/s。放宽窗口后，两代链路在大块端才拉开距离。若把应用改成连续异步提交，多个小块还可能分摊启动成本，此时需要测整个队列的完成时间。

切换到 Posted Write，令 512 bit、1 GHz 的 AXI 只开一条通道，D2D 设为 96 GB/s，I/O Die 设为 160 GB/s。实验上方始终追踪 64 MB 的完整四段通路。选 Gen6 x16，未计协议开销的路径上限是 $\min(64,96,160,128)=64$ GB/s，理想时间下限为 1.049 ms。加开一条 AXI 通道后，瓶颈移到 D2D，路径上限提高到 96 GB/s。换回 Gen5，端口原始上限为 64 GB/s，扣除编码后约为 63.02 GB/s，持续有效带宽取 55 GB/s，实际预算应按后者计算。

最下方的业务对照把同一条链路换成不同数据量。这里 28、55、110 GB/s 是独立给定的载荷速率。把 4 KB 除以 55 GB/s 只有 0.074 μs，远小于上面带启动的 1.125 μs。相反，64 MB 对启动开销不敏感，想在 1.5 ms 内送完，至少要持续获得 $2^{26}/(1.5\times10^{-3})\approx44.74$ GB/s。实验另列的 CXL.mem 对照复用片内配置，只比较各段可提供的带宽，不套用 PCIe 读窗口。接下来就看交换端口能否留出这份带宽。

## PCIe 交换与设备间互联

源卡已经把第一个 MWr 送上板。它经过封装引脚、PCB 差分走线和可能存在的连接器，到达独立交换芯片的接收端。这里的第一件事是弄清楚，哪一个芯片有权决定这个包下一步往哪里走。

### PCIe Switch 芯片与板卡架构 {#pcie-switch-硬件架构}

@fig-chiplet 的第 ⑤ 段仍属于同一条 PCIe 链路。PHY 和 SerDes 在并行数据与串行信号之间转换，Retimer 恢复信号和时钟。走到第 ⑥ 段的交换端口，链路层的确认和重放范围在这里结束，交换芯片才会为 TLP 选择下一条独立链路。

普通透明交换配置下，主机枚举到的是一组相连的 PCI-to-PCI 桥。上行端口连接根端，下行端口各自引出新的总线层级。枚举时建立的桥窗口告诉交换芯片，哪些地址属于某个下行子树。来自 GPU 0 的内存写如果命中 GPU 7 的对等窗口，且转发策略允许，就可以从另一个下行端口送出去。访问主机内存则通常走上行。配置请求和返回的完成包还会用到总线、设备和功能标识。

**跟踪 262,144 个写包中的第一个。** 在 Marvell Structera S 50256 [[11]](#ref-11) 上，假设两张卡分别接到 @fig-fabric 左侧最上和最下的 x16 口。GPU 0 把 Tensor 拆成一串 MWr。即使 CPU 此后完全不参与搬运，每个包仍要解决三个问题，即能否接收、送到哪里、什么时候能发。

![Marvell Structera S 50256 的芯片功能框图。两侧为端口与包处理单元，中央为共享存储、调度和服务模块](images/s50256.png){#fig-fabric width=70%}

1. **入口与路由。** 在 PPL0（Port Logic）一侧，GPU 0 依据相邻端口通告的 Posted Header 和 Posted Data 信用发送。与入口相连的 PPU0（Packet Processor Unit）对应包处理功能。交换芯片要根据地址窗口、分区和转发策略确定目标为端口 7。另一张 GPU 即使发出同样长度的包，目标地址不同，排队的位置也会不同。
2. **缓冲与调度。** 端口 7 忙时，需要有地方保存等待的包。图中的 MMF（Shared Multi-bank Memory Fabric）把共享缓冲分成多个存储体，便于不同端口并行存取。多个访问集中在同一存储体时，内部带宽也可能成为约束。虚拟输出队列（VOQ）按目标出口区分待发工作。若 GPU 0 紧接着还有一包发往空闲的 NIC，调度器 SCH 可以在顺序规则允许时先选这条队列，减轻队首阻塞。
3. **出口与背压。** 端口 7 一侧的 PPU7、PPL7 对应发往 GPU 7 的处理与链路接口。即便调度器已选好数据，出口也要有对端授予的信用。GPU 7 暂停接收，相关队列就会积压，入口释放缓冲并返还信用的速度随之下降。再加一张卡同时写 GPU 7，两条流最终仍要分同一个出口。

图中还有中央服务单元 CSU 和中央管理单元 CMU。I²C、UART、Flash 与调试接口接在管理侧。产品简报给出的是功能分工，没有给出每个包在 MMF 的读写次数、仲裁算法或精确流水级数，也没有依据把 CSU 或 CMU 画成所有 Tensor 必经的处理器。

这也解释了为什么“内部无阻塞”和“主机侧超售”可以同时成立。无阻塞描述内部能否承载符合端口限制的并发连接，多个源争用同一个出口仍受出口线速限制。对主要访问主机的负载，可用同一方向的下行总需求与主机上行容量之比估算超售程度。若只知道规格，可用下行端口容量之和替代需求，得到最坏满载比。

最后一包从 PPL7 离开，沿第二条链路进入 GPU 7 的接收控制器。此时 @fig-chiplet 第 ⑦ 段才刚开始。若目的 HBM 还要服务本地算子，写入也可能在内存控制器排队。源卡的 DMA 完成、最后一包到达交换出口和目标算子可以安全读取，是三个需要分别定义的时刻。

厂商资料往往同时给出 Lane 数、可配置端口数和应用拓扑。以 @fig-pex [[12]](#ref-12) 为例，上图的两颗 PEX88000 分别接入主机，下图则在 GPU 和 NIC 所在的下层交换芯片与上层之间增加了交叉连接。多主机下还需要配置设备归属和 I/O 共享关系，不能按一棵透明桥树任意选路。

![Broadcom PEX88000 的多主机 I/O 共享与多级交换应用，产品简报 Figure 3](images/pex.png){#fig-pex width=55%}

**管理面如何改变数据面的可达性？** Broadcom PEX89000 [[13]](#ref-13) 在 Base 模式下可关闭嵌入式 Arm CPU，作为普通扇出交换芯片运行。切到 Synthetic 模式，Arm CPU 运行固件，利用片上 RAM 为各主机构造可枚举的层级，分配端口、物理功能或虚拟功能，并处理热插拔和错误事件。建立路由后，数据面硬件按配置转发 TLP，管理核无须逐包执行拷贝。

例如把 GPU 0 至 3 和一张 NIC 分给主机 A，其余设备分给 B。分区决定各自能枚举和访问的资源。两个独立的 PCIe 地址域需要通信时，可通过非透明桥（NTB）设置对端窗口及地址转换，限定允许穿越的范围。两边可以各自使用相同的总线号，不能直接把 A 的总线地址交给 B 使用。分区提供可见性边界，内部缓冲、链路和带宽配额还需分别核查。

**如何从实物确认连接？** @fig-asic (a) 的 PLX PEX8747 [[15]](#ref-15) 展示了如何从封装丝印认型号。(b) 和 (c) 是另一块板的两面。对照 Antmicro 原理图 [[16]](#ref-16)，右侧方形器件 U4 是 PI7C9X3G606GP。翻面能看到两个 M.2 插座，其中一路 x2 可在第二个 M.2 与 OCuLink 之间切换，不能把两个插座的带宽都加进去。

[]{#fig-board}

![从封装丝印到 PCB 两面。左为 Phiarc 实拍（CC BY-SA 4.0），中、右为 Antmicro 设计渲染图。[查看大图](images/pcie-views.png)](images/pcie-views.png){#fig-asic width=100%}

Microchip 的 [Switchtec PFX Gen5 封装与型号表](https://ww1.microchip.com/downloads/aemDocuments/documents/DCS/ProductDocuments/Brochures/Switchtec-PFX-Gen-5-Sell-Sheet-00003776.pdf) [[50]](#ref-50) 和[评估板](https://ww1.microchip.com/downloads/en/DeviceDoc/00003835.pdf#page=1) [[51]](#ref-51) 展示了两个层次。PM50052 的 52 指 Lane 数。评估板把交换芯片放在 RC 与端点之间，给链路配上连接器、时钟和供电。

[HighPoint Rocket 1608A](https://www.highpoint-tech.com/nvme-switch-aic/gen5/rocket-1608a) [[17]](#ref-17) 采用 PEX89048 [[18]](#ref-18)，用掉 $16+8\times4=48$ 条 Gen5 Lane。八块 NVMe SSD 各接 x4，却共享一条通往主机的 x16。八盘同时读，若上行有效带宽为 55 GB/s，均分后每盘只有 6.875 GB/s。

**交换板在服务器的哪一层？** 沿 @fig-zion 从左往右看。Facebook Zion [[52]](#ref-52) 可以在 CPU 托盘与加速器托盘之间插入 Clear Creek。它用四颗 Gen4 交换芯片接入网卡和存储。右侧 Emerald Pools 自己还有四颗交换芯片。数服务器里的交换芯片和数一条路径经过的交换芯片，会得到不同的答案。

![Zion 同一系统的主机、I/O 和加速器托盘。OCP 设计渲染图，已移去上盖。[查看大图](images/zion-trays.png)](images/zion-trays.png){#fig-zion width=100%}

**同一颗交换芯片下，两张卡能直接互写吗？** 对照 Meta Grand Teton 的[托盘结构（第 9 页）](https://www.opencompute.org/documents/grand-teton-switch-tray-specification-v1-0-pdf/#page=9)和[端口接线（第 10 页）](https://www.opencompute.org/documents/grand-teton-switch-tray-specification-v1-0-pdf/#page=10)。托盘 [[53]](#ref-53) 上有四颗 PEX89144 [[14]](#ref-14) 交换芯片，每颗支持 144 条 Gen5 Lane。沿 @fig-teton 数其中一颗，CPU、加速器、网卡各占两条 x16，四块 SSD 各占 x4，共 $3\times32+16=112$ 条 Lane。余下 32 条未计入这些数据口，其中仅 PEX0 另用 x4 管理加速器托盘。

![Grand Teton 单颗 PEX89144 的两个虚拟分区。下方按 144 条 Lane 计数，Other 包含未列入数据口的资源。依据 OCP 规范绘制](images/grand-teton.png){#fig-teton width=100%}

在 Synthetic Mode 下，片内管理核（MCPU）建立两个虚拟交换分区（Virtual Switch Partition）。从左侧 Root Port 枚举，只能看到本分区的一张加速卡、一张网卡和两块 SSD。左侧加速卡向同侧网卡发送数据，仍要检查对端映射和 ACS 策略。若改发给右侧加速卡，首先要确认跨分区是否存在可路由、已授权的窗口。同一片硅上的两个端口可以分属不同的 PCIe 层级。规范没有说明这两张卡之间已配置 NTB，不能凭物理接线认定 P2P 可用。

Astera Labs 的 Scorpio P-Series [[19]](#ref-19) 也能独立做成交换板。NVIDIA、Wistron 与 Astera Labs 在 [MGX 服务器演示](https://www.asteralabs.com/videos/optimizing-nvidia-mgx-platforms-with-scorpio/) [[20]](#ref-20) 中展示了平台集成。[交换板近景](https://www.asteralabs.com/videos/nvidia-gtc-2025-scorpio-switch-board-for-the-mgx-platform/) [[21]](#ref-21) 用来辨认连接器，下面两种接线则是厂商应用方案，不能据此反推演示机的端口分配。

<details>
<summary>查看硬件演示 · Rocket 1608A 与 Scorpio MGX 交换板</summary>
<div style="display:flex;gap:1rem;flex-wrap:wrap;margin:0.75rem 0">
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/9jGkHCypitc" title="HighPoint · M.2 安装与板卡接口" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=9jGkHCypitc">HighPoint · M.2 安装与板卡接口</a></div>
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/uR1AziVF7ko" title="Astera Labs · MGX 交换板" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=uR1AziVF7ko">Astera Labs · MGX 交换板</a></div>
</div>
</details>

**八张卡要用多少端口？** Astera Labs 的八卡服务器拓扑 [[22]](#ref-22) 给出了两种接法。@fig-scorpio 中一颗 320 Lane 的 Scorpio P-Series 连接八张卡。左图的 Scale-Out 网卡和 GPU 都在这颗芯片下，允许 P2P 时只过一颗交换芯片。最上方 Front-End 网卡却直接接 CPU。右图把一部分连接资源留给 SSD。

![Astera Labs 八卡应用拓扑，单颗 320 Lane 交换芯片。左右分别展示扩展互联和存储连接](images/s4.png){#fig-scorpio width=100%}

换成 @fig-dual 的两颗 160 Lane 芯片，每组四张卡仍有就近的网卡。左图两颗芯片之间没有直连，跨组流量必须另找平台允许的路径。右图增加交换芯片间连接，却要在两端各花一组端口。多张卡同时向另一组的网卡发数据时，这条连接又成为共享资源。

![Astera Labs 八卡应用拓扑，两颗 160 Lane 交换芯片。右侧方案可配置芯片间连接](images/s5.png){#fig-dual width=100%}

单独做一次 Gen5 预算。设八张 GPU、两条 CPU 连接、四张 NIC 都用 x16，八块 SSD 各用 x4，交换芯片需要 22 个端口，共计

$$
L_{\mathrm{total}}=8\times16+2\times16+4\times16+8\times4=256.
$$

这份预算恰好用完 256 条 Lane，却不能照单接到 S 50256 上。简报列出 16 个 x16 或 32 个 x8 口，没有列出这里需要的 x4 拆分。若另加存储交换芯片，SSD 就会共享新的上行。简报的最高 2 TB/s 交换容量也要与单向有效载荷分开看。单按 Gen5 原始线速相加，256 条 Lane 单向为 1024 GB/s，双向合计为 2048 GB/s。

假设找到支持该拆分的芯片，内部交换足够快，各 x16 单向有效带宽为 55 GB/s，端点与路由都允许相应操作。不同流量会先打满不同端口。

| 同时传输的内容 | 首先受限的资源 | 单向合计上限 | 均分结果 |
|:--|:--|--:|--:|
| 两个主机口各供四张 GPU | 2 个主机口 | 110 GB/s | 每卡 13.75 GB/s |
| 四对互不重叠的 GPU 单向复制 | 4 个发送口和 4 个接收口 | 220 GB/s | 每对 55 GB/s |
| 每两张 GPU 向一张 NIC 写 | 4 个 NIC 接收口 | 220 GB/s | 每卡 27.5 GB/s |

第三行若把八张卡都绑到同一张 NIC，合计就只剩 55 GB/s。改变设备亲和性可以改变满载的出口，物理 Lane 数始终没变。

### DMA 与 Peer-to-Peer 数据通路

回到开篇的 GPU 0 和 GPU 7。假如平台没有开放 P2P，源卡仍可用 DMA 把激活值写入主机暂存区，再由 GPU 7 读回。CPU 核心无须逐字节复制，但主机内存子系统要接收一次写、服务一次读。

@fig-paths 左边的橙色箭头各携带 64 MB，公共上行链路一上一下共承载 128 MB 有效数据。右边的绿色箭头沿交换芯片直接把数据送入 GPU 7 暴露的窗口。两个端点各自的链路仍要承载 64 MB，省下的是主机路径上的两次传输。

![主机暂存与同一交换芯片下的直接 P2P。箭头只追踪数据，不画反向读请求](images/paths.png){#fig-paths width=95%}

假定每段有效带宽均为 55 GB/s，忽略启动开销。一整块写完才开始读，约需 $2\times 1.22=2.44$ ms。直接转发且各跳流水工作时，理想稳态成本约为 1.22 ms。若把主机暂存区做成双缓冲，上一块向下读、下一块向上写可以同时进行，长流也可能接近单程吞吐。因此，直接路径带来的收益要同时看首块时延、主机内存流量和其他设备得到的剩余带宽。

能否走绿色路径需要逐层核验。目标设备要能暴露可访问的 BAR 窗口，两端控制器和软件要支持相应方向的访问。Linux 的 P2P DMA 文档 [[23]](#ref-23) 解释了桥层级如何影响可达性。桥上的访问控制服务（ACS） [[24]](#ref-24) 可能把对等请求重定向到上游。IOMMU 的映射、隔离域和设备对地址翻译的支持决定源设备能否使用目标地址。跨越 Root Port 甚至跨 Socket 的 P2P 还依赖平台是否支持转发。重定向经过 RC 与显式写入主机暂存区是两种不同的情况。Linux 对无法确认的跨桥路径会采取保守策略。

**用什么事件启动下一层？** 生产者先发布源缓冲区，复制队列等待生产者完成，再提交搬运。若运行时为这次对等拷贝提供跨设备可见的完成事件，GPU 7 的计算队列可以等待这个事件。换成由另一设备直接写入显存的路径，就要按驱动约定执行必要的刷新、屏障和通知。用 GPU 0 提交描述符的时间作为终点，会把仍在途中的数据也算成已交付。

**同一条路径也可能来不及送完更小的消息。** LLMSys-500B-A40 MoE 的一个路由层一次处理 32 个 token，每个 token 选择 16 个专家。若每份派发（Dispatch）都发送完整的 6144 维 BF16 激活，逻辑发送量为

$$
D_{\mathrm{dispatch}}=32\times16\times6144\times2=6{,}291{,}456\ \mathrm{B}=6\ \mathrm{MB}.
$$

设这一批远端专家都在同一交换出口之后，没有本地命中或同卡合并。按 55 GB/s，单向至少要 $6\times2^{20}/(55\times10^9)\approx114.39$ μs。若等全部结果产生后再等量返回（Combine），两次传输合计 228.78 μs。假设每层只留 200 μs 给通信，即使没有其他流量也已经超时。把同卡的多个专家请求合并，或把常用专家移到本地，才有机会改变经过该出口的字节数。

**GPU 把梯度发往另一台机器，谁来读显存？** 对照 @fig-scorpio 左图，先找与 GPU 同挂一颗交换芯片的 Scale-Out 网卡（NIC）。在支持 GPUDirect RDMA [[25]](#ref-25) 的路径上，驱动先注册显存，发送队列等到梯度就绪。NIC 发出 MRd，GPU 返回的 CplD 把梯度送进 NIC。随后网卡经 InfiniBand 或以太网发往对端。接收侧的 NIC 可以用 MWr 写入目标显存，消费任务仍要等到写入可见。网络报文到达、显存写入完成、下一层开始计算，是三个不同的计时点。

设每个 100 ms 训练步有一个 64 MB 梯度桶，平均只需 0.67 GB/s。若这个桶在步尾才就绪，只剩 1.5 ms，单是 GPU 到 NIC 就要求 $64\times2^{20}/0.0015\approx44.74\times10^9$ B/s。400 Gb/s 网口的单向线速折合 50 GB/s。即使取数和发包充分流水，若 PCIe 读窗口把供数限制在前面算出的 32.768 GB/s，网卡拿齐数据也至少要 2.048 ms。此时换更快的网口无法追回延迟。

**GPU 从 SSD 读权重，谁来写显存？** 对照 @fig-scorpio 右图。在 GPUDirect Storage [[26]](#ref-26) 支持的本地直达路径上，软件提交 NVMe 读命令，SSD 控制器从介质取数，再发出携带权重的 PCIe MWr，经交换芯片写入映射好的 GPU 缓冲区。应用看到的是一次文件读，GPU 端口看到的却是入站写。若文件系统、驱动、对齐或拓扑条件不满足，传输可能经过暂存区。验证时可固定文件和读粒度，同时测量数据到达显存的时间与主机 DRAM 流量。

假设每 20 ms 要读入 1 GB 权重，存储阵列至少要持续提供 53.69 GB/s。若通往 GPU 的交换出口只能提供 55 GB/s，传完权重就要 19.52 ms。此时接收网卡再向**同一张 GPU** 写入 64 MB 梯度，两批数据共需至少 $(1024+64)\times2^{20}/(55\times10^9)\approx20.74$ ms。若改成网卡从 GPU **读取**梯度，大块载荷就走反方向。全双工链路的两个方向要分开算，不能把这两笔流量照样相加。

### 多加速器拓扑与性能瓶颈 {#多加速器拓扑与带宽瓶颈}

[]{#fig-hgx}

只看 [HGX B200 的底板实拍](https://commons.wikimedia.org/wiki/File:Nvidia_DGX-B200-HGX.jpg) [[27]](#ref-27)，无法判断相邻 GPU 是否共用 PCIe 交换芯片。NVSwitch 承载的 NVLink 连接也不能代替 PCIe 拓扑。要从两个设备沿 PCIe 端口向上找第一个公共节点，再查它能否转发对等请求。

在 @fig-server 中，两颗 CPU 分别连接本地 DRAM。处理器一侧的 Root Complex（RC，根复合体）把处理器和内存子系统接入 PCI Express（PCIe）层级。一个 RC 可以有多个 Root Port（RP，根端口），每个 RP 向下引出一条独立链路。图中每侧只画出一个 RP，它连接交换芯片朝向主机的上行端口。交换芯片再通过多个下行端口连接终端设备（Endpoint）。GPU、NPU、网络接口卡（NIC）、DPU 和 NVMe SSD 都可以是终端设备。

![双路八卡教学拓扑。每侧四张 GPU、一张网卡和一块 SSD 共用一条通往主机的 x16 链路](images/server.png){#fig-server width=100%}

沿左半边看，GPU 0 加载 CPU 0 本地的权重时，数据依次经过内存控制器、RC、RP、Switch 0 和 GPU 的 PCIe 控制器，最后进入高带宽内存（HBM）。把目标换成 GPU 3，最后一段链路变了，RP 到 Switch 0 这一段没变。若改从 CPU 1 的 DRAM 取数，还要经过图上方的处理器间互联。非一致内存访问（NUMA）带来的远近差异，在 DMA 读取主机页时同样存在。

“上行端口”描述端口在树中的位置。主机到设备（H2D）的数据通过这个端口**向下**传输，设备到主机（D2H）的数据则向上。PCIe 是全双工链路，两个方向可以同时工作。统计多卡流量时，应当为每个方向各记一笔。

真实机器上，四张卡未必共用一个根端口。对照 NVIDIA DGX A100 的[整机原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/dgxa100-user-guide.pdf#page=22) [[28]](#ref-28)，沿每颗 CPU 向下能找到两条通向 GPU 交换芯片的分支。@fig-branches 按这四个局部连接域重新分组。每组两张 GPU、两张网卡和 NVMe 共用一颗交换芯片。图中只数连接这些分支的根端口，整机还有其他 I/O 连接。

![DGX A100 的四组 PCIe 连接。依据用户指南第 14 页整理，省略独立的 NVLink 与 NVSwitch 网络及管理连接](images/branches.png){#fig-branches width=100%}

先选一张 GPU 和同组 NIC。若两端允许对等访问，网卡取走梯度时可以在这一组内完成转发。换成同一颗 CPU 下另一组的 NIC，数据就可能上行至根复合体再下行，甚至需要主机暂存。换到另一颗 CPU 一侧，还要检查跨处理器路径。给训练进程绑定网卡时，值得先确认这三种位置关系。

回到 @fig-server，GPU 0 和 GPU 7 分处两个处理器下。即使软件给出的仍是同一条复制命令，也要重新核对根端口、处理器间互联以及是否需要暂存。下面把这些影响分开考察。

@fig-trees 每个子图都连接四张卡。左上角用四个 x16 根端口直连，占用主机 64 条 Lane。右上角把主机端压缩到 16 条 Lane。左下角分成两个 NUMA 域，若页都分配在 CPU 0 一侧，右侧两卡需要越过处理器间互联。右下角的两组 GPU 可以分别就近交换，跨组数据则必须经过上层交换机。

![四种四卡连接方式。橙色标出可能发生争用的公共链路](images/trees.png){#fig-trees width=98%}

只看右上角。四张 PCIe 5.0 x16 卡同时读取主机数据，若上行也是同代 x16，端口容量比为 $4:1$。编码后主机到 GPU 的总上限约为 63.02 GB/s，均分约 15.75 GB/s。换用前面 55 GB/s 的持续有效带宽，均分就只有 13.75 GB/s。再把 @fig-server 右侧的四张卡分成两对，分别从 GPU 4 发往 5、从 GPU 6 发往 7。若交换机内部无阻塞且允许本地 P2P，两对各跑 55 GB/s 也不会占用 CPU 侧上行。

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

这个下界特别适合检查 MoE 路由矩阵。先按专家放置把 token 计数换成有向字节数，再把同一条边上的字节累加。若多个专家集中到同一张卡，最紧的约束可能从组间链路转移到这张卡的接收端口。

**实验二把卡间流量固定在 PCIe 上。** 若实机的集合通信走 NVLink 或 Infinity Fabric，应沿实际路径另算。这里考察持续发送的长流，每条 PCIe 链路每方向 55 GB/s，双 CPU 的 Socket 间链路每方向假定为 32 GB/s，主机内存和交换芯片内部没有额外瓶颈。假定所选路径均允许转发，所有 GPU 共用一张 NIC。在“本地 H2D”模式下，一条共享上行供给 $n$ 张卡时每卡分得 $55/n$ GB/s，两条独立上行各供一半时为 $110/n$ GB/s。在双 CPU 拓扑中改用“CPU 0 供数”，另一半卡还要共享 32 GB/s 的处理器间链路。

程序按最大最小公平原则分配速率，先让所有流等速增长，某条边满载时固定经过它的流，其余流继续增长。核心一步可以写成下面的 Python 代码，`paths[i]` 给出第 $i$ 条流经过的有向边。

```python
from collections import Counter

def next_increment(paths, active, capacity, used):
    count = Counter(e for i in active for e in paths[i])
    return min((capacity[e] - used.get(e, 0)) / n
               for e, n in count.items())
```

长流能跑满，不保证小消息能及时到达。令 $H$ 为沿途经过的交换芯片数（Switch Hop），$t_i$ 为第 $i$ 跳的固定转发开销，$q_i$ 为它等待出口的时间。若沿途可以流水转发单向消息，最后一个字节到达的时间可近似为

$$
T_{\mathrm{msg}} \approx t_{\mathrm{src}}+
\sum_{i=1}^{H}(t_i+q_i)+\frac{S}{B_{\mathrm{path}}}+t_{\mathrm{dst}}.
$$

直通转发（Cut-through）允许读出路由信息后就启动下一跳。存储转发（Store-and-forward）要等一整个包，首包每跳还要等相应的收包时间。多包流水时不能把整个 Tensor 的 $S/B$ 重复加到每一跳。若做非流水读，还需另计反向请求与等待完成的开销。

实验下方单独扫描 1 至 3 跳，固定端点合计 0.5 μs、每跳转发 0.1 μs，先令排队为零。55 GB/s 下，64 B 从一跳的 0.601 μs 增至三跳的 0.801 μs，256 KB 则从 5.366 增至 5.566 μs。多出的 0.2 μs 相同，对短控制消息的影响大得多。将排队调到每跳 0.5 μs，三跳还要多等 1.5 μs。这里的等待是外部输入，仅凭稳态利用率无法推算突发到达时的队长。

默认的两张矩阵使用同一色标。沿第 0 行从左到右读，单级交换下七个目标得到相同带宽，两级交换下从 GPU 4 开始颜色变浅。把流量改为 GPU 0 单独发送时，上方链路图随之改变，矩阵保留全互发作为对照。单级八卡方案加一张 NIC 和一个主机口，正好用掉 $10\times16=160$ 条 Lane。把卡数改成 16，需求就增至 288 条，已经超过单颗 S 50256 的预算。此时曲线代表假想的更大交换芯片。

<iframe src="labs/lab.html?topo" title="PCIe 拓扑负载、全互发矩阵与逐跳时延" width="100%" height="1300" style="border:0"></iframe>

**把实验中的高亮路径对回板卡。** 选择 Scorpio 单片或双片方案，分别对应 @fig-scorpio 左图与 @fig-dual 右图的简化连接。保留八张 GPU、两个主机接口 H 和 J、第一组的一张 NIC（N），把每条画出的边都设为一条可用 55 GB/s 的 x16 链路。双片间只留一条直连。这里借用厂商的连接关系，不推断实际布线宽度、端口策略或 Gen6 实测吞吐。

先选 GPU 0 到末卡。高亮路径从 $0\to A\to7$ 变成 $0\to A\to B\to7$，A、B 表示交换芯片。只有一条流时，两个方案送完 64 MB 的序列化时间都是 1.22 ms，后者多一跳转发。再让 GPU 0 同时向末卡、NIC 和主机发送。三个出口各自空闲，三条流却全都经过 $0\to A$。在持续积压且公平分配的条件下，每条只得 $55/3\approx18.33$ GB/s，激活值至少需要 3.66 ms。即使把两颗交换芯片合成一颗，也解决不了源端口争用。

八卡分成两组时，每个方向有 $4\times4=16$ 条流穿过同一条 55 GB/s 的组间链路，跨组每流分到 $55/16=3.4375$ GB/s。每张卡有四条这样的流，剩下的 $55-4\times3.4375=41.25$ GB/s 由三条组内流均分，每条 13.75 GB/s。单级无阻塞交换时，每条流为 $55/7\approx7.86$ GB/s。两个拓扑的总发送速率都能达到 440 GB/s，**最慢一条流的速度却差了一倍多**。

**整轮要等多久？** 让每对 GPU 在每个方向各发 64 MB。组内流先结束，稳态份额随之改变。实验按前面的链路下界逐方向累加字节数。单级每卡要发 $7\times64=448$ MB，至少 **8.541 ms**。两级每方向跨组要送 $16\times64=1024$ MB，至少 **19.523 ms**。两级拓扑的时间下界是单级的 $16/7\approx2.29$ 倍。MoE 派发若要等最后一批 token 到齐，规划计算起点就得看最忙的出口。实际消息长度不同，还应按每条流的真实字节数重算。

在 Linux 服务器上，可以先用以下只读命令 [[24]](#ref-24) 把实机端口和拓扑图对齐。将示例设备地址替换为实际的域、总线、设备和功能号，并沿父桥向上逐跳检查。最后两条用于安装了相应 NVIDIA 工具的机器。

```bash
lspci -D -t
lspci -D -s 0000:41:00.0 -vv | grep -E 'LnkCap:|LnkSta:|DevCtl:|MaxPayload|ACSCtl:'
cat /sys/bus/pci/devices/0000:41:00.0/numa_node
nvidia-smi topo -m
nvidia-smi topo -p2p r
```

把 `lspci` 的父桥与 @fig-branches 中的分组对齐。`nvidia-smi topo -m` 中，`PIX` 表示至多经过一颗 PCIe 桥接芯片，`PHB` 表示经过主机桥，`SYS` 还要经过 NUMA 节点间的处理器互联。核对 `LnkCap` 与 `LnkSta`，区分端口能力和已协商速率。再固定主机页所属 NUMA 节点、传输块长与方向，预热后分别测单卡、四卡并发、单对以及两对不相交的 P2P。多卡总吞吐用公共时间窗内的总有效字节除以墙钟时间。若四卡合计接近一张卡、两对 P2P 却能并行，优先检查共享上行。若单卡也慢，先查降速、降宽和读窗口。还要排除设备实际通过 NVLink 等其他互联传输的情况。单看拓扑标签无法证明某次传输选择了哪条路。

## CXL 内存语义互联

前面是设备通过 PCIe 写显存。反过来，CPU 能否像读取主机 DRAM 一样，用一条普通的 Load 读取扩展卡上的权重？如果加速器缓存了一行主机数据，CPU 修改它时，又由谁通知加速器？CXL [[29]](#ref-29) 分别用 CXL.mem 和 CXL.cache [[30]](#ref-30) 处理这两种访问。这里关心的是异构内存的可达性和一致性，前面 NVL72 的 GPU 计算域并不依赖 CXL 内存池。

### 从 PCIe I/O 到内存语义

考虑一个 CPU 产生、加速器消费的索引表。用 PCIe DMA，可以让 CPU 填好一批记录，发布描述符，再由设备读到本地。后续 CPU 更新了原表，先前搬到显存的那份副本并不会因此自动更新。软件需要安排何时重新读取，以及新旧批次如何交接。

传统 PCIe 支持内存读写事务，CPU 也可以用 Load/Store 访问映射的 BAR。有些主机平台还能保证设备 DMA 与 CPU 缓存之间的 I/O 一致性。这些能力各有作用。把设备本地缓存纳入主机的一致性协议，则要求系统能够跟踪设备持有哪些缓存行、谁可以写以及何时必须撤销旧副本。

@fig-semantics 从左向右分别给出了设备写回一个缓冲区、设备请求缓存一行主机数据、CPU 读取设备内存。中间和右边的箭头表示请求发起方向，返回的数据沿相反方向流动。CXL 与 PCIe 复用物理层技术，兼容的端口协商工作模式后，由控制器在链路上复用相应的协议流量。

![PCIe DMA 的数据方向与 CXL 两类内存请求的发起方向](images/semantics.png){#fig-semantics width=100%}

这种差异会改变访问粒度的选择。若设备要顺序扫描整个索引表，连续 DMA 可以摊薄每次提交的开销。若只访问少数分散的记录，按缓存行取数可以省掉大量无用拷贝。但若 CPU 和设备反复写同一行的不同字段，所有权可能在两端来回转移。此时把独立更新的字段分到不同缓存行，往往比增加链路宽度更直接。

### CXL 控制器与协议数据通路 {#cxl.iocxl.cache-与-cxl.mem}

**CXL.io** [[29]](#ref-29) 承担 PCIe 风格的枚举、配置、寄存器访问、中断和传统 I/O。主机需要先发现设备、了解其能力并建立可用的地址范围。之后，主机和设备可以在同一物理连接上通过 CXL.cache 或 CXL.mem 进行内存交互。三种协议分别定义了参与者的职责，共用链路时也会争用传输资源。

沿着刚才的 AXI 桥继续追踪，哪一种片内请求可以直接交给 I/O 桥，哪一种需要一致性代理？@fig-gateway 第一行的门铃只要求把一次 MMIO 访问送达寄存器。中间一行的内存控制器要把主机的缓存行请求交给介质。最后一行则要能反向接收探查，必要时交出数据并撤销副本。

![设备侧三类功能接口的教学示例。双箭头包含请求与响应，左侧接口由芯片设计选择](images/gateway.png){#fig-gateway width=96%}

在 Arm Neoverse CMN S3(AE) [[31]](#ref-31) 中，CXL Gateway 把片内 CHI Mesh 接到 CXS 接口。网关处理请求及一致性事务，外侧仍需协议控制器和 PHY。手册的 [Figure 2-26](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=79) 给出网关位置，[Figure 2-17](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=61) 展开其内部分工。

回到 Chiplet，网关放在计算侧时，跨 Die 可以承载已经转换的消息。若网关放在 I/O Die，跨 Die 通道就要能传递计算侧需要的一致性信息。两种情况下都要先确定哪个代理跟踪缓存状态、探查如何到达持有者。只把 AXI 地址通道拓宽，无法补上缺失的探查路径。

再看另一个独立的 IP 实现。Rambus CXL 3.1 Controller [[32]](#ref-32) 的 @fig-ram 顶部左侧是 Tx/Rx，右侧是两组 CPI。这里展示的是控制器内部的合流点，Arm 图中的 CXS 与这里的 CPI 不能按引脚直接相连。

![Rambus CXL 3.1 Controller 官方框图。上方是事务接口，下方通过 PIPE 接 PHY](images/ram.png){#fig-ram width=94%}

从上往下读，CXL.io 复用了该厂商 PCIe 6.1 控制器的事务层与数据链路层。缓存与内存流量分别从 CPI (.cache) 和 CPI (.mem) 接入，共用图右侧的 cache/mem 协议处理路径。两侧的链路逻辑在仲裁与复用模块（Arbiter and MUX）会合。沿图中的 LPIF 接口往下，逻辑子块通过 PIPE 接到 PHY。反向接收时，控制器要把流量分送回相应模块。三个协议入口可以同时有工作，却只能分享协商好的物理带宽。这也是为什么一张卡上有三个协议名，性能预算里仍只能数一次端口。

**加速器通过 CXL.cache 读取主机内存。** 假设 CPU 刚修改索引表，最新的 64 B 缓存行还在某个核心的私有缓存中。设备查自己的 Device Cache，发现未命中，向主机请求一份可共享的副本。主机的一致性代理（Home Agent）查询该地址的一致性状态。若另一缓存拥有最新数据，主机需要发起探查（Snoop），取得或促成转发最新副本，并协调原持有者的状态变化。设备收到数据及相应的权限授予后，才能按获准状态使用该行。

稍后 CPU 要再次写这条记录。若设备还保留共享副本，主机必须让相应副本失效，完成必要的确认后才能授予独占写权限。设备下一次访问就得重新取数。缓存一致性约束的是同一地址的副本。先填表、再发布“表已就绪”涉及两个地址，生产者和消费者仍需通过合适的原子操作、内存序或同步原语建立顺序。

**CPU 通过 CXL.mem 读取设备内存。** 现在把索引表放进主机管理的设备内存（Host-managed Device Memory，HDM）。CPU 执行 Load，经地址翻译得到主机物理地址（HPA）。缓存命中时，读取可以在主机侧结束。缓存未命中且需要访问介质时，主机按地址范围把请求送往相应的 CXL 主桥和端口。沿途的 HDM Decoder [[33]](#ref-33) 根据范围、交织粒度与目标列表选路，端点解码器再把 HPA 映射为设备物理地址（DPA）。设备内存控制器访问介质，经 CXL.mem 返回数据，主机完成填充。

以两个等容量设备、256 B 粒度、按模交织为例。设窗口基址为 $A_0$，访问地址相对基址的偏移为 $x=A-A_0$。略去设备内部的保留范围和各自的 DPA 基址，条带号 $i$、目标设备 $d$ 与设备内偏移 $o$ 分别为

$$
i=\left\lfloor\frac{x}{256}\right\rfloor,\qquad
d=i\bmod 2,\qquad
o=256\left\lfloor\frac{i}{2}\right\rfloor+(x\bmod256).
$$

偏移 0、256、512、768 B 依次落到设备 0、1、0、1。偏移 832 B 对应设备 1 内的 320 B。若程序每隔 512 B 取一条记录，从 0 开始就始终命中设备 0。两块设备都装好了、容量也都可见，访问模式却只用到一块的带宽。平台也可以采用其他交织和地址选择规则，实机应以解码器配置为准。

### CXL 设备与缓存一致性

把前面的两次访问放回控制器框图，可以看到不同设备省去了哪些电路。@fig-types 是 CXL 3.0 规范 [[29]](#ref-29) 的 Figure 2-1。三列右侧都有 I/O Bridge，区别集中在中间的 Coh Bridge 和左侧通向设备内存控制器（MC）的通路。

![CXL Device Types。© 2019-2022 COMPUTE EXPRESS LINK CONSORTIUM, INC. ALL RIGHTS RESERVED.](images/types.png){#fig-types width=100%}

左侧 **Type 1** 支持 CXL.io 和 CXL.cache。设备可以一致地缓存主机数据，图中没有向主机暴露的 HDM。中间 **Type 2** 同时支持三种协议，可以有自己的设备内存，也能参与主机一致性事务。图中的 Optional Coh Cache 表明具体缓存组织仍由设备实现决定。右侧 **Type 3** 支持 CXL.io 和 CXL.mem，典型实现是带内存控制器的扩展设备。主机能缓存从它读出的数据，并不要求它通过 CXL.cache 缓存主机内存。

Type 2 引入了一个额外的问题。若主机和加速器都可能修改设备内存，每次本地访问都要往返主机确认权限，设备的本地带宽优势就会打折。CXL 规范 [[29]](#ref-29) 为不同 HDM 区域规定了一致性管理方式。例如在采用偏置管理的场景下，可以把一段数据的密集访问集中到设备侧，切换访问方时再完成必要的状态转换。对于支持反向失效（Back Invalidation，BI） [[30]](#ref-30) 的 HDM-DB 区域，设备侧的一致性逻辑可以向主机发出失效探查，由主机处理缓存副本并返回响应。BI 针对设备所管理的地址，前面 CXL.cache 例子中的探查则由主机发向缓存了主机数据的设备。

现在让 GPU 读取 Type 3 上的一个 KV 块。@fig-routes 的三排箭头都沿**数据返回方向**。判断走哪一排，先看 GPU 发出什么请求，再看这批字节是否在主机 DDR 落地。

![扩展内存向加速器供数的三条路径。A 有显式暂存，B 保留主机路由，C 需要原生访问能力](images/routes.png){#fig-routes width=99%}

- **A，主机 DDR 暂存。** 主机把扩展页复制到本地 DDR 缓冲区，再让 GPU 读这块缓冲区。每取回 $D$ 字节，主机暂存区逻辑上多出 $D$ 字节写和 $D$ 字节读。两段可以用双缓冲重叠，第一块仍要等源数据就绪。
- **B，主机映射页 DMA。** 若主机允许把扩展页注册并映射给 GPU，GPU 可发出普通 PCIe MRd。RC 和主机地址路由把访问送往相应的 CXL 内存，GPU 收到 CplD 并写入 HBM。这里省去了显式 DDR 副本，主机桥和 GPU 的 PCIe 链路仍承担流量。
- **C，设备原生直访。** 只有请求方能发出相应的对等内存事务，Fabric 支持转发，目标区域也已授权时，才能沿这条路径取数。还要核对一致性与同步语义。普通 PCIe GPU 不能凭系统里装了 Type 3 就获得这种能力。

验证 B 时，可把相同大小的源页分别绑定在本地 DDR 和扩展层，确认实际页位置与设备注册结果，再对照 GPU 接收、主机 DDR 和 CXL 端口的字节计数。若读扩展页时主机 DDR 又多出接近整块的一写一读，应排查驱动回退或隐式暂存。同样地，主机 DDR 流量很低也无法单独证明走了 C，B 同样可能出现这种现象。

因此要分别核实两个事实。主机 DDR 计数可以帮助判断是否发生暂存，GPU 侧的请求类型才告诉我们它具备什么访问语义。即便路径 B 和 C 的 DDR 流量都很低，B 在 GPU 一侧依然是 PCIe 读。要确认 C，还需要端点能力、Fabric 配置和目标区域授权的证据。

## CXL 内存扩展与池化

CXL 扩展卡可以增加一台主机的可用内存，交换芯片还能把设备容量分配给不同主机。能否让多个推理实例共用一个池，要分别核实硬件、系统软件和负载时限。以 Marvell 的产品为例，2026 年 3 月的公告 [[60]](#ref-60) 将 S 20256 列为量产产品。10 月的公告 [[61]](#ref-61) 则把新一代 CXL 3.2 扩展控制器 X 3406、X 3506 的送样时间列为 2027 年第一季度。这些公告说明了器件的供应进度，无法据此推断已有多少超节点把推理数据放进 CXL 内存池。

### CXL Memory Controller 与内存扩展 {#cxl-内存扩展与分层}

在路径 A 和 B 上，主机发出的读最终都要落到存储介质。Marvell Structera X 2504 [[34]](#ref-34) 把 CXL 2.0 接口与四个 DDR5 控制器集成在一起。@fig-xmem 的上沿只有一组 x16 接口，下沿却有四条内存通道。通道增加带来了更大的容量和介质并行度，主机端能读出多少还取决于中间各级。

![Marvell Structera X 2504 内存扩展控制器功能框图。右上为主机接口，下方为四个 DDR5 控制器](images/x2504.png){#fig-xmem width=84%}

沿一次主机缓存未命中的 CXL.mem Read 往下看。右上的协议控制器接收请求，端点完成地址解码，片上网络把请求送往设备内存子系统。若标称 56 MB 的末级缓存能提供有效数据，就有机会避免访问 DIMM。需要读介质时，内存控制器按设备地址选择通道，调度 DRAM 命令。数据准备好后经片上网络和 CXL 端口返回主机。每通道支持两条 DIMM，装满八条也只有四个通道。

例如沿路径 B 取回一个对齐的 4 KB 块，若主机按 64 B 行取数且逐行未命中，就需要设备提供 64 行数据。假设该块已完整映射到这颗 X 2504，设备内部再按 256 B 轮转到四条 DDR 通道，16 个条带便会让每条通道各服务 1 KB。若程序改为每隔 1 KB 只读一行，四次访问可能全落到同一通道。这里假定的条带映射只为说明通道并行性。前面 HDM 解码器选择设备，设备内部再选通道、存储体和行列，二者可以采用不同规则。

图上还有内联 LZ4 压缩与解压模块、内存侧 AES-XTS 引擎和多通道 DMA。启用相应功能时，返回给主机的数据需要恢复为可用的原始内容。DMA 可用于批量搬运，不能据此给每个缓存行读取都额外加一次 DMA。左侧 Arm 核负责启动与配置。图中没有披露每种工作模式的缓存查找顺序或命中时延。

若只看持续的未命中读，把每一级都折算成每秒能交给主机的有效字节，有

$$
B_{\mathrm{expand}}\le\min\left(
 B_{\mathrm{CXL}}, B_{\mathrm{NoC}}, B_{\mathrm{DDR,eq}}, B_{\mathrm{process}}
\right).
$$

例如四条 DDR5-3200 通道各按 64 bit 有效数据计算，原始带宽合计 $4\times3.2\times8=102.4$ GB/s。若主机侧协商为 32 GT/s x16，原始单向上限只有 64 GB/s。压缩可能减少介质流量，主机仍要收到展开后的内容。评估压缩收益时，$B_{\mathrm{DDR,eq}}$ 要按实际压缩率折算，$B_{\mathrm{process}}$ 则计入启用的处理引擎。没有启用的阶段可以删去。

**扩容时换什么？** Astera Labs 的 Leo 控制器 [[35]](#ref-35) 可以装在 Aurora A-Series 扩展卡 [[36]](#ref-36) 上。@fig-aurora 的四个插槽可装 DDR5 RDIMM，底部金手指接支持 CXL 的 x16 端口。@fig-sam 的 Samsung CMM-D MD220 [[37]](#ref-37) 把控制器和内存封装进 E3.S 2T 模块，扩容时按整个模块插拔。背板即使能插入同尺寸 NVMe 盘，也要另查 CXL 支持和地址窗口。

::: {layout-ncol=2}

![Aurora A-Series · 四个空 DIMM 插槽](images/aurora.png){#fig-aurora width=100%}

![CMM-D MD220 · 左侧为模块连接器](images/sam.png){#fig-sam width=100%}

:::

[]{#fig-tiers}

**哪些数据值得搬出 HBM？** 先看下次使用的时刻，再看要搬回多少字节。对大小为 $D$ 的数据，若回读时间下界 $D/B$ 已超过可用空档 $\Delta t$，扩容再多也赶不上计算。实际预算还要扣除写出、排队和启动时间。

- **优先考虑低频数据。** 暂停会话、闲置权重和训练检查点可以等需要时再恢复。可复用的 Prefix Cache 若能以一次回读省去更长的 Prefill，也值得保留。
- **按访问模式判断。** MoE 专家权重取决于路由命中率与预取提前量。Embedding 和 DSA 历史 KV 要看选中页数、读放大与并发度。反向传播所需的激活值则有明确的回迁期限。
- **高频工作集优先留在本地。** 每步全扫的 KV、反复参与 GEMM 的 Dense 权重和每层同步的 TP、EP 数据都会重复消耗共享带宽。哪怕是最早生成的一页 KV，只要每步都读，它仍然是热页。

同一种 CXL 接口下，控制器、介质、CPU 预取和交换跳数都会改变延迟与带宽。Liu 等人的 Melody 研究 [[38]](#ref-38) 考察了 140 至 410 ns 等不同延迟条件，分析了多种设备和处理器上的负载敏感性与尾延迟。这个范围描述论文的研究条件，不能当作任意平台上的单次 CXL 访问时延。工程上应分别测试依赖链上的随机读、足够并发的顺序读和有背景写流量时的延迟。

### CXL Switch、Memory Pool 与 Fabric

对照 @fig-fabric 与 @fig-cswitch，Marvell Structera S 20256 [[39]](#ref-39) 和 S 50256 都有 256 条 Lane、端口处理逻辑、共享缓冲与调度器。S 20256 还支持 CXL 2.0 及 Fabric Manager。主机要读取远端内存，必须先获得逻辑设备的访问权，并把主机物理地址映射到正确的设备范围。交换芯片不会自动把所有主机并入同一缓存一致性域。

![Marvell Structera S 20256 的 CXL 交换结构，保留原图端口标注](images/s20256.png){#fig-cswitch width=68%}

**一台 4U 机箱能给主机多大带宽？** 从 [Liqid EX-5410C 的正背面原图](https://docs.liqid.com/products/cec/overview#appearance) 找到正面的十个双宽内存槽，再看背后的五个 CDFP 口。[端口特写](https://docs.liqid.com/products/cec/overview#ports) 右侧两个网口用于管理。沿[开盖图](https://docs.liqid.com/products/cec/overview#inside) 对照 @fig-poolhw，机内的 XConn XC50256 [[56]](#ref-56) 有 16 个端口、256 条 Lane，五个外接口和十个模块各按 x16 计，合计占用 $15\times16=240$ 条。SNIA 的[早期参考系统](https://www.snia.org/sites/default/files/cmss/2023/SNIA-CMSS23-Bowman-Explore-the-CXL-Device-Ecosystem-and-Usage-Panel.pdf#page=21) [[54]](#ref-54) 可用来辨认芯片封装。

![EX-5410C 的接口预算。按 Liqid 规格绘制，左为后面板，右为前面板。下方标出机内交换芯片，省略部分管理接口](images/liqid-ports.png){#fig-poolhw width=100%}

五个口承载 CXL 2.0，可接主机的 CXL 适配卡或上级交换机。每口按 Gen5 x16 算，单向原始带宽为 $32\times16/8=64$ GB/s。五口同向合计 **320 GB/s**，收发相加才是 640 GB/s。只接一口的主机即使分到全部模块，读流量也要挤过这一口。扣除编码、协议开销和争用后，实际可用带宽还会下降。

每槽最高 2 TB，满配可达 **20 TB**。Marvell 的[机箱与板卡实拍](https://www.marvell.com/blogs/5x-more-queries-per-second-cxl-compute-accelerators-for-ai.html)中，展示的 Structera A 模块 [[55]](#ref-55) 装了 128 GB DDR5。若十槽都装这种模块，标称容量合计 1,280 GB。估算容量先看装了什么，估算时间再看数据从哪个口出来。

<details>
<summary>查看硬件演示 · XConn 池化与 Marvell 内存加速模块</summary>
<div style="display:flex;gap:1rem;flex-wrap:wrap;margin:0.75rem 0">
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/klDJt0ofsHk" title="XConn · 通过交换机分配内存" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=klDJt0ofsHk">XConn · 通过交换机分配内存</a></div>
<div style="flex:1 1 280px;min-width:0"><iframe loading="lazy" src="https://www.youtube-nocookie.com/embed/fReDVXgfs7g" title="Marvell · Samsung 与 Liqid 联合演示" style="width:100%;aspect-ratio:16/9;min-height:200px;border:0" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe><a href="https://www.youtube.com/watch?v=fReDVXgfs7g">Marvell · Samsung 与 Liqid 联合演示</a></div>
</div>
</details>

先看内存归谁使用。@fig-regions 左边的两台主机各自连接一块扩展内存。中间的两台主机从同一资源池分别获得 Region 0 和 Region 1。右边两条绿色路径终止在同一区域，两台主机能在受支持的共享模式下同时访问它。

![单机内存扩展、跨主机分配和同一区域共享。中图表示某一时刻的分配结果](images/regions.png){#fig-regions width=100%}

**扩展（Expansion）**改变一台主机的可用容量。**池化（Pooling）**改变分配的灵活性。例如两台主机的额外峰值需求各为 192 GB，另一台在对方峰值期只需 64 GB。静态各配 192 GB 需要 384 GB。若峰值始终错开且资源能及时收回，256 GB 的池即可覆盖这两个时刻。两台同时达到峰值时仍然差 128 GB。

[]{#fig-pool}

例如两台主机各取 128 GB。**Fabric Manager 负责配置归属**，它可以把一个多逻辑设备（MLD）的 LD 0、LD 1 分别绑定到两台主机的虚拟交换层级。主机各自设置 HDM 映射，后续由硬件转发 CXL.mem 请求，共享链路用 LD-ID 区分逻辑设备。管理器无须逐条处理读取。重新分配前要先停用旧映射并迁出仍在使用的页。

**共享（Sharing）**允许多台主机同时访问同一物理区域。对照 CXL 白皮书 [[40]](#ref-40) 中的 @fig-share，H1 和 H3 都能访问 D4 上的 S1。硬件一致性可以处理缓存副本的失效，应用仍需协调并发写入。八台主机各读一遍共享权重，省下的是副本容量，设备端仍要服务八份读取。

![共享区域与独占分片共存的 CXL Fabric，CXL 3.0 白皮书 Figure 4](images/share.png){#fig-share width=64%}

在 Marvell 展示的 16 TB 内存池案例 [[41]](#ref-41) 中，@fig-mf 上半部两颗 CPU 分别连接 PCIe 交换芯片，下半部两颗 CXL 交换芯片连接内存盒。沿 GPU 向上追，能找到主机路径，却看不到 GPU 原生直连内存池的证据。右侧的吞吐与首 token 延迟数字是厂商案例结果，不能直接作为单条链路的加速比。

![Marvell 八卡双 CPU 内存池应用拓扑与厂商报告的推理结果。图中未指定每颗交换芯片的型号](images/mf.jpg){#fig-mf width=100%}

[]{#fig-bundle}

还要区分**池化与链路聚合**。前者改变容量归属，后者增加同一逻辑连接的传输资源。CXL 4.0 的 Bundled Ports [[42]](#ref-42) 需要两端支持并启用，不能直接用来估算前面 CXL 2.0 机箱的单机带宽。

## 大模型系统中的 PCIe 与 CXL

同一条 55 GB/s 链路，能否满足训练和推理的需要，取决于数据多久搬一次、搬多少，以及计算最晚何时需要它。把数据放置决策写成时间约束，可以将预训练、稀疏推理和视频生成放在一起比较。

### 大模型业务负载与硬件路径 {#训练推理与多模态的数据通路}

沿 @fig-workloads 找到每笔传输的起点和终点。图中假定 GPU 0 发往 GPU 7 的激活值与交给网卡的梯度都走 PCIe，因而会争用源端口。若两卡像 @fig-amdnode 那样通过 Infinity Fabric 交换激活值，这笔流量就不再占用 PCIe 端口。网卡取数、SSD 加载和主机回填仍要逐笔核算。

![大模型业务与节点内的数据路径。下方箭头表示数据流向，独立的 PCIe GPU 通过主机访问 CXL 内存](images/workloads.png){#fig-workloads width=100%}

**训练数据与训练状态。** 假设每个训练步需从主机输入 $10^9$ B 数据，步间隔为 100 ms，平均需要 10 GB/s。如果数据可提前准备，就有机会通过双缓冲与上一轮计算重叠。若同一时刻还在执行梯度通信、写出检查点或从主机取回优化器状态，需要把它们分别计入经过的有向链路。只有在参数更新结束后才能产生的新权重，即使字节更少，也可能因为下一轮前向立即要用而延长整个训练步的执行时间。

**Dense 权重与稀疏查表。** 按 [全书参考模型 V1.2](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md)，LLMSys-50B Dense 有 50,416,609,280 个 Backbone 参数。BF16 权重约 $100.83\times10^9$ B，沿一条 55 GB/s 的路径加载，至少需要 1.83 s。若权重常驻，这笔传输开销只在启动时发生。若每一步都要从主机重新读取相同的权重，单靠扩大主机可用内存就无法维持交互式生成。两个参考模型还各有独立的 80B 参数 N-gram 表，默认在主机 DRAM。BF16 表占 $160\times10^9$ B，但每个文本 token 只取四行，每行 512 个元素，共 4096 B。分散的地址、请求并发和预取时机对这类访问尤其重要。

**MoE 权重与激活值。** LLMSys-500B-A40 的每层有 256 个路由专家，每个 token 选择 16 个，另有一个常开的共享专家。@fig-experts 只展开其中四个候选。虚线标出权重的驻留位置，紫色实线标出取回 E3 权重时经过的主机路径。若 E3 不常用，它可以暂时让出 HBM 空间。一旦路由器选中了 E3，执行这部分计算的 GPU 就要等权重就绪。

![路由专家与设备放置的局部映射。E0 至 E2 常驻，E3 经主机取回后仍由加速器执行](images/experts.png){#fig-experts width=100%}

每个 SwiGLU 专家有门控、上投影和下投影三个矩阵，参数量为 $3de=3\times6144\times2176=40{,}108{,}032$。单个 BF16 专家占 76.5 MB，经过 55 GB/s 链路仅传输就需约 1.46 ms。若再从 32 GB/s 的扩展内存串行读到主机 DDR，总时间增至约 3.97 ms。

另一个选择是把 token 发往已经持有该专家的 GPU。每份 BF16 激活只有 $6144\times2=12{,}288$ B，送去再取回共 24 KB。单看字节数，$80{,}216{,}064/24{,}576=3264$ 次这样的往返才相当于搬一次权重。这个交点要求权重取回后能一直复用，且两条路径带宽相同。实际还要比较远端计算是否排队、多个专家是否在同一卡上、Dispatch 和 Combine 是否跨越共享出口。

即便一个 token 只选出 16 个专家，整批涉及的权重也可能很大。若 $T$ 个 token 独立均匀地各选 16 个不同的专家，一个指定专家整批未被选中的概率是 $(1-16/256)^T$，因此期望命中的路由专家数为

$$
\mathbb E[N_{\mathrm{expert}}]=256\left[1-\left(1-\frac{16}{256}\right)^T\right].
$$

$T=32$ 时，期望已接近 224 个。批量增大可以提高权重复用，也会缩小“长期冷专家”的集合。每层单向 Dispatch 的逻辑数据量约为 $T\times16\times6144\times2$ B，本地命中和同卡合并会减少线上流量。判断能否跨交换机，应把实际目的卡计数放入前面的 $D_f$，并扣除路由结果产生之前无法使用的时间。

**把通信放回模型的时间表。** 下面沿用[参考负载 W09 至 W12](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/reference-workloads.yaml) 的输入规模。模块如何分卡、每次通信能用多久，先给出一组便于复算的部署假设。

**视觉特征。** 按 [LLMSys-Omni](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/llmsys-omni.yaml) 的空间配置，将 32 帧 $448\times224$ 图像逐帧编码，按边长 14 切块，每 $2\times2$ 块合并，不做时间压缩。这样得到 $32\times32\times16/4=4096$ 个位置。投影到 MoE 主干的 6144 维后，BF16 特征共 48 MB。若编码卡和语言模型分开部署，GPU 间经 PCIe P2P 只需送一次，后续生成可以复用。若必须在 Prefill 启动前的 1 ms 内交付，独占端口已需 0.915 ms，几乎没有排队余量。

**视频 Diffusion。** 按 LLMSys-Video 的 5 秒、24 fps、720×1280 算例，经过时间 4 倍、空间各 8 倍的压缩，单样本 Latent 的五维形状为 $[1,16,30,90,160]$。BF16 下是 13,824,000 B。若算子在 GPU 上、暂存区在主机 DDR，单向跨 PCIe 就需 251.35 μs。每步若只留 0.5 ms 给往返，连两次传输都容纳不下。若 30 步去噪每步都串行写出并读回，累计 829,440,000 B，55 GB/s 下至少占用 15.08 ms。以 $1\times2\times2$ 分块后，108,000 个视频位置的一份 6144 维 BF16 隐藏特征就有 1,327,104,000 B。把反复更新的中间特征留在计算侧，比单看原始视频文件大小更有助于控制传输时间。

**流式语音。** 语音生成卡每秒给主机侧解码器发送 50 个音频 token，假设用单个 16 bit 编号表示一个 token，10 秒合计只有 1000 B。若每 20 ms 都要交付一个编号，攒满 4 KB 再做 D2H 会让整段语音都等在队列里。此时要量的是编号产生到解码器收到通知的时间，包括写入主机环形缓冲区和唤醒线程的延迟。

**世界模型与动作。** 设 [LLMSys-World](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/llmsys-world.yaml) 每轮把一份 1024 维 BF16 状态从预测卡送给另一张卡上的动作头，得到 16 步、每步 32 维的计划。前一段 P2P 传 2048 B，后一段向主机回传 1024 B。若每 20 ms 重规划一次，两段传输之间还有动作头的计算依赖。单次端口阻塞就可能推迟控制器读到新动作的时刻。

这些小消息还会与控制流相遇。以每次拷贝提交一条 64 B 描述符、一次 4 B MMIO 门铃为例，驱动把描述符写进主机队列，设备收到门铃后拉取描述符，完成后发布状态。两者合计仅 68 B 有效内容，但若门铃先于描述符可见，队列就可能读到旧地址。队列发布顺序、设备取指往返和完成通知都要在本次任务的时限内考虑。枚举 Switch 和配置地址窗口则多发生在初始化或重配置阶段。

### KV Cache 容量与跨链路读取量 {#kv-cache-的驻留容量与每步读取量}

评估扩展内存，要分开计算保存一段历史需要的容量和每步必须跨链路读取的字节数。记 $B$ 为等长序列数，$S$ 为每条序列已有的历史长度，$q$ 为每个元素的字节数。标准 GQA 有 $L$ 层，每层存储 $n_{\mathrm{kv}}$ 个 KV head，每个 head 的维度为 $d_h$。每个位置各存一份 Key 和 Value，故

$$
M_{\mathrm{KV}}=2LBSn_{\mathrm{kv}}d_hq.
$$

对于 LLMSys-50B，64 层中只有 16 层使用 Gated GQA。代入 4 个 KV head、256 维和 BF16，每条序列每增加一个位置需要 $2\times16\times4\times256\times2=65{,}536$ B。剩余 48 层 GDN 保存固定尺寸的 FP32 递归状态和 BF16 卷积状态。按四个卷积槽计算，单序列固定部分为

$$
F=48(64\times128\times128\times4+12{,}288\times4\times2)
=206{,}045{,}184\ \mathrm{B}.
$$

因此 $M_{\mathrm{Dense}}=B(F+65{,}536S)$。若 GQA 每步读取全部历史，GDN 每步读取一次旧状态，这也是一次 Decode 的逻辑历史读取量。新 KV 追加和 GDN 状态写回要另计。只把 16 层改成 64 层，会把长上下文部分高估四倍。

LLMSys-500B-A40 的 48 层使用 DSA。每层每个原始 token 存 512 维潜向量和 64 维旋转位置分量。每四层运行一次索引器，12 份独立索引缓存各存 128 维 Key。四层复用选中的**位置**，主 KV 仍逐层独立保存。以 BF16 为例，驻留容量 $M$ 和每步逻辑读取量 $R$ 分别为

$$
\begin{aligned}
M_{\mathrm{DSA}} &= 2BS[48(512+64)+12\times128],\\
R_{\mathrm{DSA}} &= 2B[48(512+64)\min(S,2048)+12\times128S].
\end{aligned}
$$

取 128K 上下文，即每条序列 $S=131{,}072$ 个 token，每条序列占 7.125 GB，其中主 KV 为 6.75 GB，索引为 384 MB。每步只读选中的 108 MB 主 KV，却仍需扫描 384 MB 索引。若索引常驻 HBM，492 MB 的逻辑读取中，至多 108 MB 主 KV 需要从扩展层取回。

### Decode 关键路径与性能边界 {#从容量溢出到-decode-关键路径}

**实验三考察一个可选的分层方案。** 把 128K 的例子放到 @fig-instance 的八卡实例里。权重、工作区和暂存区已经另留空间。每卡给缓存 4 GB，合计 32 GB，只保存一份均匀分片的逻辑缓存。取八卡合计有效 HBM 带宽 3000 GB/s。八张卡同挂一颗 PCIe 交换芯片，共用一条通向主机的 Gen5 x16 链路，合计 55 GB/s。

![Decode 实验的教学拓扑。路径 A 和 B 共用主机的 CXL 端口和 PCIe 上行，图内带宽均按实例合计](images/instance.png){#fig-instance width=100%}

主机另外有一组 CXL 连接，经同一颗 CXL 交换芯片访问 512 GB 扩展层。把这一路的总有效带宽设为 16、32、64 或 128 GB/s，代表不同配置，不能给每卡各算一份。纯 DDR 对照组可用 128 GB 主机空间。路径 C 另假设以支持原生直访的设备替换图中 PCIe GPU，直接接入内存 Fabric，仍共享上述扩展层带宽。

固定状态或索引占用 $P$，优先驻留，主 KV 容量为 $M_a$，本步实际选中的主 KV 为 $R_a$。主 KV 的溢出量为 $E=\max(0,P+M_a-32\times2^{30})$。若 $P$ 本身超过预算，或扩展层容不下 $E$，当前策略不可行。

均匀访问下，远端读取量的期望为 $R_aE/M_a$。若热点放置能把这一项减少比例 $h$，还必须满足一个物理下界。即使每个本地字节都被选中，本地也只能提供 $M_a-E$ 字节。设本步远端读取量为 $D$，则

$$
D=\max\left[(1-h)R_a\frac{E}{M_a},\ R_a-(M_a-E)\right].
$$

当 $R_a=M_a$ 时，无论怎样提高热点命中率，都有 $D=E$。这个下界解释了为什么同一个优化滑条对 DSA 有效，对全历史扫描的 GQA 无效。实验把 $h$ 作为假设的访问偏斜收益，不预测真实路由或检索命中率。

接下来按四层一组推算时间。Dense 有 $G=16$ 组，MoE 有 $G=12$ 组。设每步新写的主 KV、索引及状态为 $W$，主机中转时，远端数据先写入 HBM 暂存区，再由计算单元读取一次。路径 A 和 B 的本地流量均为 $P+R_a+W+D$。假设加速器能直接消费远端数据且无须回填，改为 $P+R_a+W-D$。路径 C 因此少了一次暂存写入和一次本地读取。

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

<iframe src="labs/lab.html?kv" title="模型缓存、CXL 路径与逐组解码时间线" width="100%" height="1040" style="border:0"></iframe>

默认 8 条 128K 的 MoE 序列共占 57 GB，其中索引 3 GB，主 KV 54 GB。可用于本地主 KV 的空间还剩 29 GB，溢出 25 GB。均匀选择时，每步共读 $8\times108=864$ MB 主 KV，远端只需提供 $864\times25/54=400$ MB。32 GB/s 的 CXL 加 55 GB/s 的 H2D 给出 $X_A\approx1.732$ ms，而 $C\approx0.793$ ms。串行约 30.30 ms，预取后约 21.57 ms，仍然超过 20 ms 目标。

沿同一条毫秒刻度看四条时间线。上排只改变 A 是否提前取下一组，下排比较 B 与理想直访 C。深色竖线标出完成时刻。32 GB/s 时，A 预取比 C 串行还早结束约 0.79 ms，收益来自重叠。下表固定每步远端读 400 MB，TPOT 以 ms 计。

| 共享 CXL（GB/s） | A 暂存 | B 映射 DMA | C 直访无暂存 | A 提前一组预取 |
|--:|--:|--:|--:|--:|
| 16 | 43.40 | 35.75 | 35.47 | 34.68 |
| 32 | 30.30 | 22.65 | 22.37 | 21.57 |
| 64 | 23.74 | 17.17 | 15.81 | 15.02 |
| 128 | 20.47 | 17.17 | 12.54 | 11.74 |

从 64 提到 128 GB/s，B 仍是 17.17 ms，因为 400 MB 经过 PCIe 就需要约 7.63 ms。保持容量不变，把热点减少的远端读比例调到 50%，每步只取 200 MB，A 预取后约 11.20 ms。换成 Dense，八条序列占约 65.54 GB，每步要读约 33.54 GB 的溢出历史，预取后仍需约 1.78 s。

[]{#并发收益与实测边界}

在 TPOT 不超过 20 ms、每请求生成 128 个等成本 token 的假设下，枚举 $1\le B\le32$ 的可行批次。到达率为 $\lambda$ 时，有效吞吐上限为

$$
\mathrm{Goodput}(\lambda)=
\min\left(\lambda,\ \max_{B:\,T(B)\le20\,\mathrm{ms}}
\frac{1000B}{128T(B)}\right).
$$

$T(B)$ 以 ms 计，无可行批次时吞吐为零。默认 MoE 算例中，纯 HBM 最多容纳 4 条序列，达标吞吐上限约 3.60 请求/s。用 32 GB/s 扩展层并预取，最多 7 条达标，峰值却出现在 6 条，约 4.76 请求/s。关闭预取，吞吐最优点退回 4 条。

改变算子位置，还会改变链路上运的内容。Wang 等人 [[43]](#ref-43) 评估的 FlexGen 在 Prefill 时由 GPU 执行 Attention 和 MLP。看 @fig-flex 虚线右侧，Decode 时 Attention 移到了 CPU，可以就近读主机侧 KV，GPU 继续执行 MLP。

![FlexGen 的 Prefill 与 Decode 数据路径。编号箭头标出加载、计算、卸载和设备间传输，原论文 Figure 10](images/flow.png){#fig-flex width=82%}

在论文标注的 324 GB 配置下，输入长 2048，输出长 256，GPU 只保留 8% KV。@fig-rates 对比本地 DRAM 分别搭配远端 NUMA DRAM、CXL 内存和 NVMe 的结果。Prefill 和 Decode 都以 token/s 计，纵轴量程不同。

![LLaMA 65B 与 OPT 66B 的实测吞吐。三组柱分别表示 Prefill、Decode 和整体结果，原论文 Figure 11](images/rates.png){#fig-rates width=86%}

看最右侧的整体吞吐，论文报告本地 DRAM 加 CXL 与加远端 DRAM 的差距小于 3%，相对加 NVMe 则分别提高 24% 和 20%。这组结果包含具体的算子放置、硬件和卸载策略。前面仿真让加速器消费 KV，数据必须及时送到加速器，两组数字不能直接横向比较。

Beluga [[44]](#ref-44) 探索改变共享池的访问路径，CXL-NDP [[45]](#ref-45) 则尝试在设备侧减少实际传输的字节。回到本文的时间式，前者改变经过的链路，后者改变分子。专家放置、KV 管理与容量规划分别见 [7.7 节](../../07-Storage/07-ExpertStorage/section.qmd)、[7.8 节](../../07-Storage/08-KVStorage/section.qmd) 和 [7.10 节](../../07-Storage/10-StoragePerformance/section.qmd)。

## 总结与思考

开篇问 GPU 0 怎样把 64 MB 激活值交给 GPU 7。沿 PCIe P2P 路径，独占 55 GB/s 端口要 1.22 ms，三条长流均分端口就要 3.66 ms。若两张卡改走专用计算互联，这笔流量可以绕开 PCIe。下一步还要检查网卡取梯度、SSD 送权重时会在哪个端口相遇。

CXL 解决的是另一类问题。默认 MoE 算例把 25 GB 历史主 KV 放到扩展层，每步仍要取回 400 MB。容量够用，预取后的 21.57 ms 却仍超过 20 ms 目标。决定活跃工作集能否移出 HBM 的，是每步实际读取量和可用时间。

再看实验二。八张卡全互发时，两种 PCIe 拓扑的聚合带宽都是 440 GB/s，等长消息的整轮时间下界却从 8.541 ms 变成了 19.523 ms。张量并行和专家并行往往每层都要等慢路径。**要让更多芯片一起算同一层，怎样增加同时可用的路径，减少汇聚到同一出口的流量？** [6.4 节](../04-ScaleUpArch/section.qmd) 从这个问题进入 Scale-Up 互联原理，[6.5 节](../05-NVLink/section.qmd) 和 [6.6 节](../06-OpenScaleUp/section.qmd) 再分别讨论 NVLink 及 UALink、SUE、UB 等技术路线。

1. 保持八卡两级拓扑不变，若把跨组的两条叶交换机上行都加宽一倍，跨组每流会立即翻倍吗？此时哪一个端口先饱和？
2. 在默认 MoE 实验中，若索引缓存也移到扩展内存，每步需要增加多少远端字节？即使所有选中的主 KV 都能本地命中，能否达到 20 ms 目标？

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
15. []{#ref-15}**封装照片** Phiarc，[PEX8747.jpg](https://commons.wikimedia.org/wiki/File:PEX8747.jpg)，Wikimedia Commons，2023，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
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
27. []{#ref-27}**底板照片** Pokiiri，[Nvidia DGX-B200-HGX.jpg](https://commons.wikimedia.org/wiki/File:Nvidia_DGX-B200-HGX.jpg)，Wikimedia Commons，2025，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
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
47. []{#ref-47}**实拍** Robbie Klinkenberg，[PNY Nvidia Quadro P1000.jpg](https://commons.wikimedia.org/wiki/File:PNY_Nvidia_Quadro_P1000.jpg)，Wikimedia Commons，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
48. []{#ref-48}**展台实拍** 极客湾 Geekerwan，[超级核显来袭！AMD新品现场体验](https://commons.wikimedia.org/wiki/File:%E8%B6%85%E7%BA%A7%E6%A0%B8%E6%98%BE%E6%9D%A5%E8%A2%AD%EF%BC%81AMD%E6%96%B0%E5%93%81%E7%8E%B0%E5%9C%BA%E4%BD%93%E9%AA%8C_%282160p_60fps_VP9-128kbit_AAC%29-00.06.51.561.png)，CES 2025，06:51.561，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
49. []{#ref-49}**设计规范** OCP OAI Workstreams，[Open Accelerator Infrastructure (OAI) – Universal Baseboard (UBB) Base Specification](https://www.opencompute.org/documents/oai-ubb-base-specification-r2-0-v1-0-20230919-pdf/#page=12)，r2.0 v1.0，Figure 5
50. []{#ref-50}**产品简报** Microchip，[Switchtec™ PFX/PSX Gen 5 Fanout PCIe® Switch Family](https://ww1.microchip.com/downloads/aemDocuments/documents/DCS/ProductDocuments/Brochures/Switchtec-PFX-Gen-5-Sell-Sheet-00003776.pdf)，DS00003776E，2024
51. []{#ref-51}**参考设计** Microchip，[Switchtec™ Gen 5 PCIe® Switch Evaluation Board Reference Design](https://ww1.microchip.com/downloads/en/DeviceDoc/00003835.pdf)，DS00003835C，2022
52. []{#ref-52}**系统规范** Hao Shen 等，[Facebook Zion System Specification](https://www.opencompute.org/documents/facebook-zion-system-spec-1-0-pdf/#page=10)，1.0，2021，Figures 2–4
53. []{#ref-53}**系统规范** Meta，[Grand Teton Switch Tray Specification](https://www.opencompute.org/documents/grand-teton-switch-tray-specification-v1-0-pdf/#page=10)，1.0，2023，第 9–10、13 页
54. []{#ref-54}**会议资料** Kurtis Bowman 等，[Explore the Compute Express Link™ (CXL™) Device Ecosystem and Usage Models](https://www.snia.org/sites/default/files/cmss/2023/SNIA-CMSS23-Bowman-Explore-the-CXL-Device-Ecosystem-and-Usage-Panel.pdf#page=21)，SNIA CMSS 2023，第 21 页
55. []{#ref-55}**厂商演示** Khurram Malik，[5 Times More Queries per Second: What CXL Compute Accelerators Can Do for AI](https://www.marvell.com/blogs/5x-more-queries-per-second-cxl-compute-accelerators-for-ai.html)，Marvell，2025
56. []{#ref-56}**产品手册** Liqid，[EX-5410C overview](https://docs.liqid.com/products/cec/overview#specifications)，Key specifications、Ports 与 Connections
57. []{#ref-57}**硬件指南** NVIDIA，[DGX Grace Blackwell Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html#compute-trays)，Compute Trays，DGX GB200 与 DGX GB300
58. []{#ref-58}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，GB300 NVL72，Figures 2–3 及 NVLink Switch Tray
59. []{#ref-59}**架构文档** AMD，[AMD Instinct MI350 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html#node-level-architecture)，ROCm 10.2.0，Node-level architecture，另见 [MI355X Platform](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x/platform.html)
60. []{#ref-60}**产品公告** Marvell，[Structera S 30260 CXL Switch](https://www.marvell.com/company/newsroom/marvell-next-gen-cxl-switch-memory-pooling-breaks-ai-memory-wall.html)，2026-03-17
61. []{#ref-61}**产品公告** Marvell，[Structera X 3406 and 3506 CXL 3.2 Memory Expanders](https://www.marvell.com/company/newsroom/marvell-structera-x-cxl-3-2-memory-expanders-ai-inference.html)，2026-10-12
