<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.10 先进封装与 Chiplet (DONE)

::: {.source-credit}
By ZOMI
:::

GPU 的一组计算核心正在等下一块权重。数据就在同一个封装的高带宽存储器（HBM）里，可它连着另一片硅上的存储控制器。若把 HBM 的带宽翻一倍，计算核心等这块权重的时间就能减半吗？

在[第 5.5 节](../05-GPUMacroArch/section.qmd)的 GPU 框图上，计算簇、共享缓存和存储控制器可以直接用线连接。若把框图从中切开，分别做成两块硅，信号就得引出第一块硅，穿过封装布线，再由第二块硅上的电路接收。**切在哪里，决定了哪些数据要过界。怎样封装，决定了这条边界能通过多少信号。**

## 大模型芯片与先进封装

假设下一块权重没有命中缓存。要让乘加阵列连续工作，存储器得按时读出数据，沿途的接口也得按时把数据送到阵列。前者受限时，增加算术单元只会让更多单元等内存。后者受限时，即使存储器还有余力，数据也会堵在片间接口前。区分这两种瓶颈，先要知道一颗 GPU 里的计算和存储分别落在哪块硅上。

### 晶体管缩微与裸片尺寸限制

芯片设计中有三个容易混淆的尺度。器件和标准单元的尺寸影响每平方毫米能容纳多少逻辑。裸片（Die）是从晶圆上切下来的单块芯片，常规单次曝光能够覆盖的图形大小受到光刻机曝光场的限制。封装还要容纳其他裸片、连接它们的布线和对外引脚，封装的占地可以远大于任何一片裸片。

以 ASML 的 TWINSCAN NXE:3600D [[1]](#ref-1) 为例，其最大曝光场为 $26\,\mathrm{mm}\times 33\,\mathrm{mm}$，面积为 $858\,\mathrm{mm^2}$。这是这款设备的曝光场规格。实际设计还要考虑长宽、划片道和边缘留量，面积小于这个数也可能有一条边放不下。跨场拼接又有额外的对准和布线要求。

NVIDIA 的 GH100 [[2]](#ref-2) 已把 800 亿个晶体管集成在一片 $814\,\mathrm{mm^2}$ 的硅上。若把这块裸片的面积再扩大一倍，单次曝光就放不下了。如 @fig-packages 所示，(a) 中 H100 的计算裸片占据封装中央，(b) 中 Blackwell B200 的中央则多了一道接缝。两块接近曝光场尺寸的计算裸片并排放置，HBM 堆栈沿上下两边展开。

![从单片到双片。(a) 为 CNET 拍摄的 H100 样片 [[3]](#ref-3)，(b) 为 NVIDIA 发布 B200 时的封装示意 [[4]](#ref-4)](images/packages.png){#fig-packages}

两片计算裸片各自都能连到附近的 HBM。问题出在一侧的计算单元需要另一侧的数据时。原先在片内金属线上传递的信号，现在要从中央接缝的一侧发出，在另一侧重新采样。多出来的电路也要占面积、耗电，还会改变数据到达的时间。

### 芯片良率与异构工艺集成

即使大裸片能放进曝光场，也未必经济。设随机致命缺陷均匀且独立地落在晶圆上，密度为 $D_0$，裸片的有效敏感面积为 $A$。缺陷数 $K$ 服从均值为 $D_0 A$ 的 Poisson 分布。若没有冗余修复，一个致命缺陷就会使整片报废。此时，良率就是零缺陷的概率。

$$
Y_{\mathrm{die}}=\Pr(K=0)=e^{-D_0 A}.
$$

取 $D_0=0.1\,\mathrm{cm^{-2}}$ 作算例。面积为 $800\,\mathrm{mm^2}$ 的裸片良率约为 $44.9\%$，拆成两片各 $400\,\mathrm{mm^2}$ 后，每片良率约为 $67.0\%$。若两片事先固定配对，要求同时完好，概率仍是 $e^{-0.4}e^{-0.4}=e^{-0.8}$。那么拆分的制造收益从哪里来？

关键在于**能否把好片挑出来重新配对**。忽略边缘损失和接口面积，一块能切出 100 片大裸片的有效区域也能切出 200 片小裸片。前者平均约有 45 片可用，后者约有 134 片可用。若小片可互换，足够大批量下可组成约 67 套。这里还没计入装配损失，也没有考虑缺陷聚集、屏蔽部分计算单元后降档销售等实际措施。

拆分还给了各类电路不同的工艺选择。逻辑门缩小后，相同面积可以容纳更多计算单元。大容量 SRAM 还要满足读写稳定性，模拟电路和高速 I/O 要满足电压摆幅、噪声和阻抗要求，换用更先进的节点未必能按同一比例节约面积。AMD CDNA 4 [[5]](#ref-5) 将计算裸片放在 N3P 上、I/O 裸片留在 N6 上，就是分别权衡性能、功耗与面积（PPA）的实例。

## 先进封装技术原理

从信号发出的一端看，封装是片内布线的延伸。从制造的角度看，封装得把间距相差很大的几套接点连起来。沿一根线走一遍，就能看清中介层、凸点和硅通孔各自解决了哪一段连接。

### 中介层、硅桥与 CoWoS

两块裸片并排放置时，相邻边上的大量信号需要从一块硅片横跨到另一块。硅中介层在两者下方提供了连续的布线平面。如 @fig-cross-sections 的 (a) 所示，Die A 上的驱动器输出先接入芯片后端互连（Back End of Line，BEOL）。不同金属层靠层间过孔相连，信号从局部细线逐层引到顶层焊盘。裸片倒装后，这个焊盘朝下，经凸点下金属层和微凸点（Microbump）接到硅中介层表面。红线在这里转向，沿绝缘介质中的铜线走到 Die B 下方，再经微凸点、焊盘和对端 BEOL 进入接收电路。

![相邻裸片间的一根信号线。红箭头从驱动端指向接收端，橙色为垂直导体。图中省略了回流导体和部分布线层，尺寸不按比例 [[6]](#ref-6) [[7]](#ref-7)](images/cross-sections.png){#fig-cross-sections}

**横向互联与垂直引出。** 在 (a) 中，横向传输只用到了硅中介层（Silicon Interposer）表面的金属布线。旁边贯穿中介层的硅通孔（Through-Silicon Via，TSV）把电源、地和需要向外引出的信号送到另一面，再通过较大的 C4 焊凸点接到封装基板。基板下方还有一层通往电路板的焊球。相邻裸片之间的一次通信不必走完这条向下的路径。像这样把有源裸片并排放置，通过下方的精细布线平面互联，通常称为 2.5D 集成。

为何不直接在有机基板上横向走线？靠近裸片内部的焊盘要先从外排焊盘之间把线引出去，这一步叫逃逸布线。焊盘和过孔的禁布区占去一部分通道，剩余宽度才可以排线。若一层走不通，就得打过孔换层或向外绕。图 (b) 只在接缝下嵌一块硅桥，靠桥的微凸点接细线，远离接缝的粗间距接点直接落在基板上。这样可以节约硅面积，代价是两个端口的位置要与桥对齐。

图 (c) 把两片有源裸片叠起来，构成 3D 集成。两片的正面金属层相对，信号从一侧 BEOL 经界面上对接的铜焊盘直接进入另一侧 BEOL。这里的混合键合负责**跨过两片之间的界面**，下层的 TSV 负责**穿过一片硅的厚度**。同一堆叠可以两者都用，而图中这条局部信号线只经过键合界面。设计者因此能在两片重叠的内部区域设置端口，省去从芯片中央绕向边缘的那段线。

重布线层（Redistribution Layer，RDL）用金属线、介质和过孔把一组接点重新排到另一组位置。例如，上层的密集焊盘可通过 RDL 向外展开，接到下层较疏的凸点阵列。中介层描述的是承接两侧裸片的结构，RDL 描述的是布线方法。多层 RDL 也可以独立构成中介层。

当密集连线只集中在裸片接缝附近时，是否还值得用整片硅覆盖整个封装？台积电 CoWoS（Chip on Wafer on Substrate）[[6]](#ref-6) 的三种实现给出了不同选择。如 @fig-cowos 所示，沿 HBM 和逻辑裸片之间的缝向下看，(a) 是连续的硅中介层，(b) 是重布线层，(c) 则只在局部嵌入硅互联块。

![CoWoS-S 的整片硅与 CoWoS-L 的局部硅互联取自台积电讲义第 21、27 页 [[8]](#ref-8)，中间是 Bruker 的 CoWoS-R 重布线剖面 [[9]](#ref-9)](images/cowos.png){#fig-cowos}

**CoWoS-S** 使用完整硅中介层。看图 (a) 中 SoC 与 HBM 下方连续的细条，信号从上方一排小接点进入这层布线，无须绕到下方蓝色的大凸点。多片逻辑和多组 HBM 可以利用同一个高密度布线平面，硅中还可以集成深沟槽电容，就近向瞬态负载提供电荷。台积电给出的中介层尺寸可达约 3.3 倍曝光场。这里放大的是承载多片芯片的互联平面，单片逻辑的曝光场约束依然存在。

**CoWoS-R** 用聚合物介质和铜线构成 RDL 中介层。沿[台积电产品页的 CoWoS-R 剖面](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm)从逻辑裸片向下看，横向连接已不需要一块贯穿整个封装的硅。台积电列出的最小布线节距为 $4\,\mu\mathrm m$，由 $2\,\mu\mathrm m$ 线宽和 $2\,\mu\mathrm m$ 线距组成。柔性介质还有助于缓和硅与基板热膨胀不同给焊点带来的应力。这个节距描述同层相邻走线的中心距，不能拿来当作两片裸片间的键合点间距。

**CoWoS-L** 将两类布线分开。图 (c) 的 LSI 正对 HBM 和 ASIC 的接缝。模塑中介层正反面的 RDL 负责大范围信号与电源分配，局部硅互联（Local Silicon Interconnect，LSI）在逻辑与逻辑、逻辑与 HBM 的相邻边缘提供多层细铜线。扩大封装时可以增加局部互联块，远离接缝的区域仍用较疏的布线。这样，封装覆盖面积和最密区域的线距可以分别选择。

Intel 的嵌入式多裸片互联桥（Embedded Multi-die Interconnect Bridge，EMB）[[10]](#ref-10) 也把硅用在高密度连接处。沿 @fig-eMB 两片 Die 之间的缝隙向下看，蓝色小桥嵌在绿色有机基板内，裸片其余区域的凸点可以直接接到基板。与 CoWoS-L 相比，应看桥嵌在什么结构里，以及离开桥以后的供电和信号怎样走。

![Intel EMB-T 的局部桥及放大剖面。放大区标出电容和 TSV [[10]](#ref-10)](images/emib.png){#fig-eMB width=90%}

以图中的 EMB-T 为例，若信号从左侧裸片发往右侧，沿桥顶面的细线横穿接缝即可。放大图中的竖直 TSV 则让电源等连接可以穿桥而过，旁边的电容就近补充电荷。这两条路径的位置相邻，承担的任务不同。也有不含 TSV 的桥，不能只凭“硅桥”二字推断供电方式。

### 三维堆叠与混合键合

横向连接的密度受可用边长限制。把有源裸片叠起来后，两片重叠区域都可以布置连接点，位于裸片中央的缓存也有机会直接向下访问逻辑。此时要分别说明拿什么去键合、哪两个面相对、接点如何形成。

**装配对象。** 上层晶圆上的一颗坏片会不会连累下层的好片，取决于两层以什么粒度贴合。如 @fig-bonding 所示，(a) 的裸片对晶圆（Die-to-Wafer，D2W）可以先测试和挑选上层裸片，再逐片放到目标位置，适合尺寸不同的芯片。(b) 的晶圆对晶圆（Wafer-to-Wafer，W2W）一次对准两整片晶圆，适合阵列位置匹配、良率高的设计。前面算例中好片可以自由配对的假设，在整片晶圆按固定位置贴合时就受到限制。

![键合对象与有源面朝向。黄色为正面金属层，橙色为铜接点与穿硅导体 [[11]](#ref-11)](images/bonding.png){#fig-bonding}

**有源面朝向。** (c) 和 (d) 中的 Face 指带器件和金属布线的一面。面对面（Face-to-Face，F2F）让两片金属布线层直接相邻，信号穿过键合界面就可接到另一面的金属。下层裸片仍需从背面接入外部供电和 I/O，图 (c) 给出了一种 TSV 引出方式。面对背（Face-to-Back，F2B）让一片的正面对着另一片的背面，图 (d) 中下层的正面对着上层的背面，上层的信号要穿过减薄的硅体才能到达自己的正面布线。多层堆叠可以组合这些朝向。

**接点形成方式。** 两个正面相对时，既可以在焊盘之间焊接微凸点，也可以把两片表面做得足够平整，直接键合。因此，知道采用 D2W 和 F2F，仍需另查接点材料与节距。

台积电 SoIC-X [[11]](#ref-11) 提供 Chip-on-Wafer 与 Wafer-on-Wafer 等集成方式。看 @fig-soic 右上方，Chip 2 与 Chip 3 并排键合在同一片 Chip 1 上。右侧的 Via 通向 Chip 1 的金属层，Chip 2 与 Chip 3 之间也能看到垂直引出。先把逻辑与缓存叠成一个器件，再把它放到 CoWoS 上与 HBM 横向连接，就能在同一封装内组合 3D 和 2.5D 两种通路。

![台积电 SoIC 的键合界面与垂直引出，原厂讲义第 28 页 [[8]](#ref-8)](images/soic.png){#fig-soic width=86%}

Intel 的 Foveros Direct 3D [[12]](#ref-12) 采用直接铜互联。在 @fig-foveros 中，若左上方裸片要访问基底上的缓存，请求从放大圆内的一排接点向下进入有源基底，命中后原路返回。若目的地在右上方裸片，还需要基底上的互联电路把请求转到右边，再穿过一次键合界面。这个例子说明有源基底可以处理和转发事务，而被动硅桥主要提供导线。

![Foveros Direct 3D 的上层裸片、有源基底与直接铜连接 [[12]](#ref-12)](images/foveros.png){#fig-foveros width=78%}

混合键合（Hybrid Bonding）的“混合”来自同一界面的两种结合。先把嵌有铜焊盘的介质表面平坦化、清洁并对准，介质之间形成机械结合。退火过程中，对应的铜焊盘接触并形成导电连接。省去焊料以后，表面颗粒、铜凹陷和套刻偏差就格外重要。局部空洞可能使一片区域的接点同时失效。

![两种层间接点的实际剖面。(a) 为 TechInsights 的 DRAM 微凸点与硅通孔 [[13]](#ref-13)，(b) 为 imec 的 D2W 混合键合透射电镜图 [[14]](#ref-14)，两图放大倍率不同](images/contacts.png){#fig-interface}

在 @fig-interface (a) 中，穿过灰色 DRAM 裸片的直柱是 TSV，跨过两片之间暗色底填胶（Underfill）的收腰结构才是微凸点。信号从一片的 TSV 经焊点进入下一片，焊盘、焊料和邻近导体共同影响这段连接的电阻与电容。图 (b) 的铜焊盘在中部水平界面直接相接，省去了凸起的焊点及其所需的间隔。寄生参数究竟降低多少，还得看实际焊盘面积、介质和引线。

(b) 的 $2\,\mu\mathrm m$ 标尺跨越相邻两列接点的中心。把它与 CoWoS-R 的 $4\,\mu\mathrm m$ 放在一起，能否说前者可以多传一倍数据？先看两个数字各自量的是哪一层。

| 节距 | 相邻的两个中心 | 首先限制的资源 |
|---|---|---|
| Metal Pitch | 同一 BEOL 金属层的两条线 | 片内能够引到端口的布线轨道 |
| RDL Pitch | 同一重布线层的两条线 | 穿过焊盘间隙、横越接缝的走线 |
| Bump Pitch | 同一连接面上的两个凸点 | 能放下的焊盘阵列和逃逸空间 |
| Hybrid Bonding Pitch | 键合面上的两个铜接点 | 单位重叠面积可以容纳的跨层连接 |

对同一层、同一方向的平行线，净宽 $w$ 的走廊大约能排下 $w/p$ 根节距为 $p$ 的线。对面积 $A$ 的方形点阵，节距为 $p$ 时约有 $A/p^2$ 个位置。两式中的 $p$ 各有物理含义。只把接点节距减半，可以得到约四倍位置，原来的走廊却连一条线也没有多出来。若把线也挤得更密，窄线电阻、邻线耦合、回流路径、焊盘对准和缺陷容限又会限制速率和良率。

### HBM 与三维存储集成

读取一块不在缓存中的权重时，存储控制器要先选定通道和存储体，按 DRAM 时序发出命令。返回的权重如何从堆栈中间的一层送到计算单元？如 @fig-hbm4 的 (a) 所示，红线从标黄的存储体出发，先沿 TSV 下行至基底，再横穿中介层进入计算裸片。蓝色箭头接着把数据从 HBM PHY 送回片上存储层次，最终交给矩阵或向量单元。

![HBM 读数据从 DRAM 返回计算核心。(a) 展开内部通路 [[15]](#ref-15)，(b) 为 Rambus 的 HBM4 接口与封装剖面 [[16]](#ref-16)](images/hbm4.png){#fig-hbm4}

**纵向从 DRAM 到基底。** 选中行的数据经过感应放大、列选择和片内 I/O，沿 TSV 与层间接点组成的通道到达逻辑基底（Base Die）。增加 DRAM 层数可以容纳更多数据，底部能同时向外传多少位仍取决于接口。多层数据若都要经过同一组对外引脚，就得分时使用。

**横向从基底到计算侧。** 图 (b) 标出的 2048 位接口连接 DRAM 堆栈和 SoC。数据沿橙色走线从堆栈底部穿过中介层表面的短线，到达加速器的 HBM 物理层（PHY）。PHY 按随路时序采样数据，控制器将返回数据与未完成的读请求匹配，片上网络再把它送往缓存和等待它的计算单元。这里有两段不同的电气接口，外部数据线与贯穿各层的 TSV 并不需要逐根一一对应。

设单堆栈有 $W$ 根数据线，每根的比特率为 $R$，则连续朝同一方向传输时的理论峰值为 $WR/8$ 字节每秒。HBM4 将 HBM3E 的 1024 位接口扩展到 2048 位。以 Micron 的 HBM4 [[17]](#ref-17) 为例，按每引脚 $11\,\mathrm{Gb/s}$ 换算，$2048\times11/8=2816\,\mathrm{GB/s}$，与其每引脚超过 $11\,\mathrm{Gb/s}$、每堆栈超过 $2.8\,\mathrm{TB/s}$ 的规格一致。

数据线数翻倍，还要给命令、地址、时钟、供电与回流留出位置。如果每层能从堆栈边缘引出的线数不变，就得增加可用边长、增加布线层，或把最密集的走线集中到更细的局部硅互联上。扩大中介层可以摆下更多堆栈，却不能自动疏通每个堆栈正下方的走线。

基底恰好处在这两段连接的交汇处。它要把纵向通道接到外部接口，还可以集成测试和修复逻辑。SK hynix 与台积电公布的 HBM4 合作计划 [[18]](#ref-18) 提出以先进逻辑工艺制造基底，为客户定制功能。基底能集成更多逻辑，并不意味着负责调度 DRAM 命令的控制器一定在基底上。

若把图 (a) 左边的控制器和 PHY 一起移到独立 I/O 裸片，HBM 到 PHY 的横向短线仍在。变化发生在 PHY 后面。返回数据还得通过 I/O 裸片的内部网络和片间接口，才能回到计算裸片的 L2。即使再加一组 HBM，这段共用的返回路径每秒能通过的字节数也可能保持不变。

## Chiplet 架构与裸片互联

一块封装里有几片硅，只能说明它怎样装配。要理解架构，还要找到每片硅独立承担的功能，以及原先留在片内的哪些事务被移到了裸片之间。

### 裸片功能划分与 D2D 数据通路

把同一颗芯片拆开，哪几笔原本在片内完成的访存会变成跨片传输？这取决于划分后，计算单元和存储控制器是否还在同一块功能裸片（Chiplet）上。@fig-partition 保留两组计算单元和各自的局部 L2，改变它们访问内存时经过的边界。黑框代表独立裸片，橙色表示裸片间接口。

![相同计算资源的三种组织。(a) 单片集成，(b) 两片同构计算裸片，(c) 两片计算裸片共享一片 I/O 裸片](images/partition.png){#fig-partition}

图 (a) 的两个计算单元通过片上网络（Network on Chip，NoC）共用存储子系统。图 (b) 中两片同构 Chiplet 各有计算和 I/O，本地数据可以就近访问，只有请求访问对方资源时才需要走两片之间的链路。即使两片硬件完全相同，一侧繁忙、另一侧空闲的情况仍可能发生。

图 (c) 中两个计算裸片都把本地 L2 之外的请求交给 I/O 裸片。一次共享缓存命中可以省掉 HBM 访问，但计算裸片和 I/O 裸片之间已经发生了传输。于是，**把缓存放在接口的哪一边，决定了命中时能省掉哪一段流量。**

判断两片 Chiplet 是否同构，先比较它们承担的功能。再分别问它们采用什么工艺、在封装中怎样相连。例如 AMD 可以把多片相同的计算裸片垂直叠到有源 I/O 裸片上，再将几片 I/O 裸片横向互联。于是同一封装里既有同构复制，也有异构分工。功能不同的两片硅可以采用相同工艺，承担同一功能的模块也能随产品迭代迁往新工艺。

回到两片同构裸片。Die A 的缓存未命中，地址由 Die B 的存储控制器负责。沿 @fig-read-path 左侧向下，片上网络送来的读请求包含地址、操作类型和事务标识。协议逻辑把它编码成对端能解释的消息，裸片间（Die-to-Die，D2D）适配层在支持的模式下把消息装入流控单元（Flit）。若两边的时钟不同，接口还需用异步队列等电路跨越时钟域。

![一笔读请求的发送与接收。红线展开正向数据通道，蓝虚线是随路时钟，灰虚线是边带。绿色箭头概括独立的反向收发路径 [[19]](#ref-19)](images/read-path.png){#fig-read-path}

**并行数据怎样变成电压。** PHY 将数据分配给多条并行通道（Lane）。若内部一次给每条线准备多个比特，串行器（SER）按顺序把它们送到驱动器。驱动器切换输出级，使焊盘、走线与接收输入的等效电容充放电。线路越长，损耗和反射越容易让前一个比特的波形拖到下一拍。发送端可以用前馈均衡（FFE）根据相邻比特调整驱动强度，抵消一部分拖尾。

数据电流还需要回路。@fig-channel 左侧是 ISSCC 2025 论文 36.1 [[20]](#ref-20) 的硅互联布线。沿 M5 横向数，信号线 S 之间穿插了地线 G，下一层的 S 与 G 又错开。地线给高频回流提供邻近路径，也把相邻信号隔开。把所有 G 换成 S，理论线数会增加，接收端能分辨的电压和时序余量却可能变小。

![硅互联的五层布线及频率响应。P、G、S 分别表示电源、地和信号。Lin 等，ISSCC 2025 报告第 20 页 [[21]](#ref-21)](images/channel.jpg){#fig-channel}

这条通道以每线 32 Gb/s 传送二进制数据，一个比特时间（UI）只有 $1/(32\times10^9)=31.25\,\mathrm{ps}$。连续交替的 0 和 1 每两个 UI 重复一次，对应 16 GHz。看右图虚线，插入损耗曲线在这里为 $-4.6\,\mathrm{dB}$，串扰低于 $-32.5\,\mathrm{dB}$。前者衡量本线传过去的信号衰减，后者衡量邻线耦合。两项都影响采样，却不能单凭这个频点推断误码率。

**怎样知道在什么时候采样。** 短距接口可以把时钟沿与数据一起送出，让两者经历相似的通道和环境变化。板级长距离高速串行链路常要从数据跃迁中恢复时钟，还需补偿连接器、过孔和较长走线的损耗。封装内若有足够多的短线，就可以用更宽的并行接口分摊吞吐要求。它仍可能有串并转换和均衡，还多了几十条线要同时对齐的问题。

在 @fig-receiver 的数据通路中，RXDATA 经过前端放大、可调延迟和采样触发器（SAFF），再由两级解串器恢复成较宽的并行字。与数据并行传输的 RXCKP、RXCKN 是随路差分时钟。占空比和正交相位校正电路（DCC、QEC）调整采样边沿。接收端要让每条通道的采样沿落在数据稳定窗口中，再把属于同一拍的各路数据拼回去。

![接收器的数据与时钟路径。右下表比较电压、温度变化引起的延迟漂移，ISSCC 2025 报告第 14 页 [[21]](#ref-21)](images/receiver.jpg){#fig-receiver}

这张图最值得细读的是右下表第一行。供电从 0.75 V 降至 0.73 V 时，数据和时钟延迟分别增加 11.3 ps 和 11.5 ps。单看数据，漂移已超过三分之一个 UI。对采样位置起直接作用的却是两者的差，绝对值仅 0.2 ps。作者让数据与时钟前端的延迟随电压尽量同步变化，正是为了在时钟门控解除、大量电路同时开始翻转时仍能采准第一批数据。这个差值只涵盖该项扰动，抖动、串扰和各通道原有的偏差还要另算。

**从上电到运行，三种机制各管一件事。** 以 UCIe 的短距并行接口 [[19]](#ref-19) 为例，主数据通道还没有工作时，两端先用边带（Sideband）协调初始化。链路训练发送已知图样，寻找可靠的采样位置，逐通道去偏斜（Deskew）。若某条线始终不能通过测试，支持备用通道的实现可以让两端一致地重映射这条线（Lane Repair）。进入正常传输后，循环冗余校验（CRC）用于发现一组数据中的错误，支持重试的模式可以请求重发。持续开路靠反复重发无法排除。

**从凸点阵列复算带宽。** @fig-shoreline 左侧是试验芯片的一个 x64 模块。沿 Die Edge 向内看，黄色 TX 和浅蓝 RX 各有 64 条主数据通道，另有边带、时钟、供电与地。图中标出的 $45\,\mu\mathrm m$ 是斜向相邻凸点的中心距。右下角展示相邻的两个 x64 模块。计算一个模块的带宽密度时，只能取这一个模块的带宽和它占用的那一段边长。

![UCIe-A 试验接口的凸点分配、硅桥剖面和俯视图。TSMC 与 AMD，ISSCC 2025 报告第 5 页 [[22]](#ref-22)](images/bump-map.jpg){#fig-shoreline}

设单向数据通道数为 $N_{\mathrm{lane}}$，每条线的比特率为 $R_{\mathrm{lane}}$，在观测时间内，有效载荷占可用原始比特数的比例为 $\eta$。端口占用边长为 $L_{\mathrm{edge}}$，则单向有效带宽与边缘带宽密度为

$$
B=\frac{N_{\mathrm{lane}}R_{\mathrm{lane}}\eta}{8},
\qquad D_B=\frac{B}{L_{\mathrm{edge}}}.
$$

把报告第 26 页 [[23]](#ref-23) 的参数代入。每线 32 Gb/s，一个方向的原始带宽为 $64\times32/8=256\,\mathrm{GB/s}$。模块宽度为 $388.8\,\mu\mathrm m$，单向原始密度约为 $256/0.3888=658\,\mathrm{GB/s/mm}$。把两个方向相加，再把字节换回比特，得到

$$
\frac{2\times64\times32}{0.3888}
\approx 10\,535\,\mathrm{Gb/s/mm}.
$$

这就对上了论文标题中的 $10.5\,\mathrm{Tb/s/mm}$。读响应使用其中一个方向，反方向的空闲带宽不能借给它。换成面阵垂直连接，端口的自然尺度还会从边长变成重叠面积，带宽密度的分母也要换成平方毫米。

**哪些电路消耗功率？** 看 @fig-phy-power 的左半边，一排排微凸点下方对应不同的数据和时钟电路。右图中 TX Driver 占 17.6%，发送端串行化、均衡和去偏斜合计占 31.2%，接收端的匹配延迟前端占 22.7%。即使封装线再短，产生相位、分配时钟和恢复并行字的电路也要消耗能量。

![微凸点、探测焊盘和收发电路功耗分解。图中 0.6 pJ/bit 对应突发传输工作点，ISSCC 2025 报告第 25 页 [[23]](#ref-23)](images/phy-power.jpg){#fig-phy-power}

若 $E_{\mathrm{bit}}$ 只计传输活动引起的增量能耗，$R_{\mathrm{total}}$ 是同一范围内实际传输的总比特率，则 $P_{\mathrm{dynamic}}\approx E_{\mathrm{bit}}R_{\mathrm{total}}$。若采用报告的接口能效，乘积对应的是该测试口径下的接口功率。按图中突发工作点折算，每持续传送 $1\,\mathrm{Tb/s}$ 原始比特，对应约 $0.6\,\mathrm W$。这个折算不能给出空闲功耗，也不能拿有效载荷速率代替包含协议开销的线速。

回到 @fig-read-path 的绿色返回箭头。读请求只带少量控制信息，返回端却可能要传一整条缓存行。采用信用流控时，发送端先扣除接收端通告的缓冲额度，等接收端释放空间再归还。额度用完，即使电气链路空闲也得停发。另一种限制来自计算侧，已发出但还没拿到数据的读请求都要占一个跟踪槽。

要把带宽用满，还要有足够多的在途请求。设每笔读返回 $S$ 字节，允许同时在途的请求为 $M$ 笔，从占用到释放一个请求槽的平均时间为 $T_{\mathrm{rt}}$。在稳态下，每秒完成的请求数至多约为 $M/T_{\mathrm{rt}}$。对于一条返回路径，先取存储端、两侧 NoC 与返回链路四段有效带宽的最小值 $B_{\min}$，再检查请求槽数量给出的上限。

$$
\begin{aligned}
B_{\min}&=\min(B_{\mathrm{mem}}, B_{\mathrm{NoC,B}},\\
 &\qquad B_{\mathrm{D2D,B\to A}},B_{\mathrm{NoC,A}}),\\
B_{\mathrm{read}}&\le\min\left(B_{\min},\frac{MS}{T_{\mathrm{rt}}}\right).
\end{aligned}
$$

换一条假设的返回链路。要以 $512\,\mathrm{GB/s}$ 连续接收数据，若每笔返回 128 B、往返占槽时间为 100 ns，就需要至少 $512\times10^9\times100\times10^{-9}/128=400$ 笔在途请求。只有 128 个槽时，即便所有通道都足够宽，也只能达到约 $163.84\,\mathrm{GB/s}$。这里假定请求通路足够快，且往返时间已包含目标工作点的排队。扩大队列后若排队时间也上升，就要重新计算。

最后还有数据的正确性。普通传输只要求把指定字节可靠地送到对端。若另一片缓存持有更新过、尚未写回内存的副本，一致性读还需要找到持有者，必要时由它提供最新数据。写入前可能要使其他副本失效并等候确认。重传只能解决链路上的误码，无法判断哪份缓存数据最新。

### UCIe、BoW 与专用互联

刚才跟踪的读请求在两处需要双方事先达成一致。一处是哪些电压、在哪个时刻代表有效数据，另一处是这些数据组合起来表达了什么操作。UCIe（Universal Chiplet Interconnect Express）白皮书 [[19]](#ref-19) 在 @fig-ucie 左侧把这两类约定分给不同层，右侧则把它们放回基板、硅桥和中介层几种环境。

![UCIe 早期规范的协议分层和封装选择。左侧虚线标出 FDI 和 RDI 两个接口 [[19]](#ref-19)](images/ucie.png){#fig-ucie}

协议层可以承载 PCIe、CXL 或流式协议。以 CXL 为例，内存访问和缓存一致性分别有相应的事务语义。适配层管理链路状态、参数协商和多个协议之间的仲裁，在相应模式下以流控单元（Flit）组织数据并执行 CRC 和重试。物理层处理引脚映射、时钟、训练和电气收发。图中 FDI 是协议层与适配层之间的接口，RDI 是适配层与物理层之间的接口。

UCIe-S 面向标准封装，UCIe-A 面向短通道、密凸点的先进封装。联盟规范 [[24]](#ref-24) 从 2.0 起还定义了面向垂直连接的 UCIe-3D，3.0 增加了 48 和 64 GT/s 档位。GT/s 表示每秒传输次数，要换成带宽仍需知道每次传多少位、启用了多少条数据线。

**UCIe 4.0 把存储控制器放在哪一端？** 联盟在 2026 年 12 月 8 日研讨会 [[25]](#ref-25) 中将封装内存储扩展列为主题。配套技术文章 [[26]](#ref-26) 的 @fig-memory-link 给出了 UCIe.mem 的连接方式。左侧的 HBM 和右侧的 LPDDR 采用不同的物理接口，计算 SoC 看到的却都是一条通向存储逻辑裸片（Memory Logic Die）的 UCIe 链路。

![UCIe.mem 的两种存储端点。下方框图把 UCIe 与存储控制器外侧的 HBM 或 LPDDR 接口分开，联盟原图 Figure 1 [[26]](#ref-26)](images/memory-link.png){#fig-memory-link width=78%}

对照 @fig-read-path，计算端通过 UCIe-S 或 UCIe-A 发出带地址的读请求，存储逻辑裸片上的控制器负责把它变成具体的 DRAM 命令。数据准备好以后再发响应。请求和响应分开传送，等待第一笔数据时可以继续发后续请求。这样，跨片接口只需表达读写事务，DRAM 的命令时序和引脚组织留在存储端。

UCIe.mem 在 256 B 的 Flit 内用 16 B 槽位紧凑编码控制信息。联盟的规格说明 [[24]](#ref-24) 给出特定配置下最高 $93.75\%$ 的传输效率，以及约 $2.5\,\mathrm{TB/s/mm}$ 的边缘带宽密度。前者描述载荷占比，后者要核对封装、方向与边长。不能把两项上限直接相乘，更不能把 4.0 的效率套到前面的 UCIe 1.1 试验接口上。

BoW（Bunch of Wires）则可以从一组并行线理解。公开的 PHY 规范草案 1.9d [[27]](#ref-27) 定义了由 16 根单端数据线和一对差分时钟等组成的 Slice，在时钟双沿传输。知道两片芯片电气上怎样收发这组比特，仍然需要另行约定地址、排序和一致性行为。

专用互联也有同样的区别。Grace Hopper 的 NVLink-C2C [[28]](#ref-28) 把 CPU 与 GPU 连入一致性域。AMD 的 Infinity Fabric 连接计算、缓存和 I/O 等多种模块。同样叫片间互联，一端要处理的可能是缓存一致性事务，也可能只是某段数据的传输。先找到两端承担的功能，才能决定用哪个接口的带宽来估算时间。

## AI 芯片先进封装实践

沿同一笔权重读取往回找，先确定 L2 属于哪片硅，再找负责目标地址的控制器。在 NVIDIA 的双裸片 GPU 里，这两个位置可能隔着一道接缝。在 AMD 的加速器里，数据从存储控制器回到计算核心，还要从下层进入上层。

### NVIDIA Blackwell 与 Rubin

同一颗 GPU 内的两次显存读取，也可能有一次需要跨片，另一次却不用。如 @fig-packages 的 (b) 所示，Blackwell 中部的接缝连接两片计算裸片，HBM 则在它们的外围。若本侧缓存未命中且数据由另一侧的 HBM 提供，返回数据要先走 HBM 接口，再经过中部的 NV-HBI。若目标在另一颗 GPU 上，还要使用设备间互联。不能从封装照片上某个计算簇离哪组 HBM 较近，推断地址交织或缓存路由。

[第 5.5 节的 Blackwell Ultra 架构图](../05-GPUMacroArch/section.qmd#fig-ultra)和 [Rubin 架构图](../05-GPUMacroArch/section.qmd#fig-rubin)给出了这些端口的位置。NVIDIA 为 Blackwell Ultra [[29]](#ref-29) 列出的 10 TB/s NV-HBI 与 8 TB/s HBM3E 峰值分别属于上述两段路径。对一笔要经过两段的读取，两者不能相加。即使比较大小，也得先确认内部接口有多少带宽能用于目标方向的返回数据。

### AMD MI300X 与 MI350X 的三条读路径

从 MI300X 到 MI350X，计算裸片和 HBM 堆栈的数量都没变，连接两者的 I/O 裸片却从四片减到两片。为什么改动中间这一层，有机会让同样数量的计算裸片得到更多数据？

先从 AMD CDNA 3 白皮书 [[30]](#ref-30) 的 @fig-cdna3 看清上下层。悬起的是计算裸片，下面是有源 I/O 裸片（IOD），外围黑色矩形是 HBM。图中还画了 CPU 核心复合裸片（CCD），因为它展示的是 MI300 系列能组合的部件。

![MI300 系列三维封装的部件关系。XCD 和 CCD 表示可组合的不同计算裸片 [[30]](#ref-30)](images/cdna3.png){#fig-cdna3 width=88%}

MI300A 将 6 片 GPU 加速计算裸片（Accelerator Complex Die，XCD）与 3 片 Zen 4 CCD 组合，CPU 和 GPU 共用 HBM。MI300X 将计算位置用于 8 片 XCD，不含图中的 CPU CCD。两者都可以复用下层 IOD 的存储和互联功能。改变顶层组合，整颗处理器的功能就随之改变。

看 @fig-xcd 下方的两片 XCD，每片都有独立 L2。L2 同时是 XCD 对外的访存出口。按 CDNA 3 白皮书第 10 页 [[30]](#ref-30) 的描述，L2 与下方 IOD 之间有 16 条通道，每条宽 64 B，合计 1024 B。这是并行接口的宽度。要换算成每秒传送的字节数，还得知道时钟、每周期可用的传输次数和通道利用率。许多请求若集中在同一通道，其余通道空着也帮不上忙。

![CDNA 3 的局部 L2、IOD 上的 Infinity Cache 与 HBM3。原图图例中的带宽是聚合值 [[30]](#ref-30)](images/xcd.png){#fig-xcd width=82%}

沿红线找两端，一端是 HBM3，另一端是 IOD。原图红色图例重复写成了 LLC 与 XCD，白皮书第 11 页把 5.3 TB/s 列为 MI300X 的 HBM3 理论峰值。按图中实际连接，四片 IOD 各接两组 24 GB HBM3，共 $4\times2\times24=192$ GB。图中的 Infinity Cache 是靠近存储控制器的末级缓存。读请求在这里命中可以省掉一次 HBM 读取，但数据仍要向上穿过 XCD 与 IOD 之间的界面。

同样是八片 XCD 和八组 HBM，改变下层 IOD 的划分，就能改变每片 XCD 就近访问的范围。如 @fig-iods 所示，(a) 中 MI300X 的每片 IOD 连接两片 XCD 和两组 HBM。(b) 中 MI350X 改用两片更大的 IOD，每片连接四片 XCD 和四组 HBM。这样，一片 XCD 无须跨 IOD 就能访问四组 HBM。每组 HBM3E 为 36 GB，总容量变为 $2\times4\times36=288$ GB。

![MI300X 与 MI350 系列的资源归属。每个小框代表一片 XCD 或一个 HBM 堆栈，红线仅表示组间可达，省略物理布线与路由 [[30]](#ref-30) [[5]](#ref-5)](images/iods.png){#fig-iods}

现在固定发出请求的 XCD，只改变数据实际从哪里返回。@fig-cdna4 在 AMD 的原图上标出三条读路径。A 留在左上角的 XCD，B 到达 IOD0 直接连接的 HBM，C 穿过中间的 Infinity Fabric，目标由 IOD1 服务。为看清路径，假定 B 和 C 都未命中 Infinity Cache，也没有其他缓存需要提供更新的副本。

![MI350 系列的三种访问。底图为 AMD CDNA 4 白皮书 Figure 5 [[5]](#ref-5)，彩色箭头标注请求的逻辑去向，返回方向相反，未表示实际布线](images/amd-paths.png){#fig-cdna4}

**A，XCD 内部 L2 命中。** L2 读出一行数据，沿 XCD 内部的返回通路交给发起请求的计算单元。此时可能排队的是 L2 的存储体、读端口和返回总线。即使右边的 IOD 和八组 HBM 全都空闲，也不能替这个 L2 多提供一个读端口。

**B，本地 IOD 访存。** 请求从 L2 出口向下到达 IOD0，经过 Infinity Fabric 查找目标地址对应的 Infinity Cache 分片。未命中后，本地控制器向 HBM 发命令。数据横向返回 IOD0，再向上填入 XCD。按 CDNA 4 白皮书第 11 页 [[5]](#ref-5) 的组织，每个堆栈对应 16 个并行缓存通道，每通道关联 2 MB 存储阵列。八组加起来正好是 $8\times16\times2=256$ MB。容量能够合计，某一地址能用到的端口却受其映射位置限制。

**C，远端 IOD 访存。** L2 出口仍在 IOD0 一侧，负责该地址的缓存分片和控制器却在 IOD1 一侧。请求必须换边，返回的数据也要换回来。此时左侧多个 XCD 读右侧 HBM，即使目标分散在不同控制器上，返回流量也会在同一个方向争用 IOD 间的通路。如果命中远端 Infinity Cache，就能跳过右边的 HBM，仍然省不掉穿过中线的那次返回。

下表以 MI350X 的一次简化请求和一次返回为单位。把 XCD–IOD、IOD–IOD 和 IOD–HBM 接口各算一道边界，每经过一个方向计一次。对 HBM 只计一次命令下发和一次数据返回，忽略堆栈内部、突发分拍、重试和一致性消息。

| 路径 | 一次往返经过的接口 | 跨界次数 | 返回数据占用的资源 |
|---|---|---:|---|
| A | 仅 XCD 内部 | 0 | L2 与片内返回通路 |
| B | XCD–IOD、IOD–HBM 各一往一返 | 4 | A 的返回通路、垂直接口、本地控制器和 HBM |
| C | 在 B 的基础上增加 IOD–IOD 往返 | 6 | 垂直接口、跨 IOD 链路、远端控制器和 HBM |

次数相同也不代表搬运能耗相同。设一次读返回 $S$ 字节，跨 IOD 的请求占 $h$ 字节，两个方向的每比特传输能耗分别为 $e_{\mathrm{req}}$ 和 $e_{\mathrm{ret}}$。只计算路径 C 多经过的这条链路，摊到每个返回字节上的开销为

$$
\frac{E_{\mathrm{cross}}}{S}
=8e_{\mathrm{ret}}+8\frac{h}{S}e_{\mathrm{req}}.
$$

读得越多，固定请求头分摊到每字节的能耗越小，返回数据本身的代价却始终在。若读回一整行权重却只用其中一部分，按实际用到的字节计算，搬运代价还会更高。这一式只描述多出的一段传输，未给两代产品假设相同的 PHY，也没有给未公开的路径延迟或能耗赋值。

**减少 IOD 的收益有两部分。** 先看有多少数据需要换边。假设所有访问都到达 HBM，八个堆栈等概率提供相同大小的数据。MI300X 中需要跨 IOD 的比例为 $1-2/8=3/4$，MI350X 中为 $1-4/8=1/2$。因此每取回 1 TB 数据，需要其他 IOD 提供的部分从 750 GB 降到 500 GB。这个数只统计远端字节，未假设 MI300X 上每笔远端访问都经过同一条链路。

若请求本来就集中在本地的两组 HBM，上述收益可以消失。反过来，把所有请求都挤到本地，又可能先用完本地控制器的带宽。AMD 的 MI350 文档 [[31]](#ref-31) 就列出了跨八组 HBM 交织的 NPS1 和划为两个内存域的 NPS2。能否同时用好多个控制器，与减少跨片流量是两个需要一起考虑的目标。

再看换边的通路本身。@fig-cdna4 标出的 5.5 TB/s 是两片 IOD 之间的二分带宽，8 TB/s 是全部 HBM3E 接口的峰值。B 和 C 都使用 HBM，只有 C 穿过中线。AMD 在白皮书第 10–11 页 [[5]](#ref-5) 报告直接连接简化了内部网络，其中约 **14%** 的提高按注释 MI350-051 指 **MI355X 相对 MI300X 的 IOD 峰值理论二分带宽**。它不能用来推断 MI350X 的单次远端访问延迟或模型加速比。

MI350 首席架构师 Alan Smith 在访谈 [[32]](#ref-32) 中还解释了这项选择的功耗目标。在 GPU 总功耗固定时，从 HBM 向核心交付同样多的字节，传输消耗得越少，就有越多功率可以分给计算。对一边读权重一边做乘加的计算单元，减少跨片搬运既能减轻返回链路的竞争，也可能给计算核心留下更高的持续工作频率。

### Intel Ponte Vecchio

如果缓存容量和计算单元数量需要分别调整，可以把缓存单独做成一块裸片。Ponte Vecchio 就把计算和缓存分到不同的 Tile 上。Intel 在 Hot Chips 33 公布的封装分解图 [[33]](#ref-33) 标出 47 个有源 Tile 和 5 种工艺。@fig-ponte 右侧从上往下列出 Compute Tile、Rambo Tile、Foveros 和 Base Tile。分解图把各部件拉开以便辨认，Foveros 标的是连接技术，不能把每一行都数成串联的一层逻辑。

![Ponte Vecchio 的计算、缓存、基底、HBM 与 Xe Link Tile，以及基板内的 EMB [[33]](#ref-33)](images/ponte.png){#fig-ponte}

Compute Tile 承担计算，Rambo Cache Tile 提供缓存容量，两者经 Foveros 接入有源 Base Tile。需要访问 HBM 时，流量再由基底侧通过基板中的 EMB 到达旁边的存储堆栈。Xe Link Tile 承担对外互联。底部橙色小块是局部互联桥，不能把它们当成额外的计算核心。

把分解图中的部件合回 @fig-tiles 的照片，外围的 HBM 和角上的 I/O Tile 仍容易辨认，基底和桥已经被上层遮住。右边表格列了 63 个 Tile，其中 47 个承担功能，另有 16 个 Thermal Tile。这里多出的 16 个计入封装结构，不会增加 16 组计算资源。

![Ponte Vecchio 封装照片与组成，Intel ISSCC 2022 Figure 2.1.7 [[34]](#ref-34)](images/tiles.jpg){#fig-tiles width=76%}

Intel 在 Hot Chips 34 [[35]](#ref-35) 列出的双堆栈配置中，L2 容量为 408 MB，峰值读带宽为 13 TB/s，HBM 的对应数字为 128 GB 和 3.2 TB/s。如果相邻两次计算之间的中间结果能留在 L2，第二次读取就有机会避开通向 HBM 的桥。若数据只流过一次，扩大缓存未必有帮助。这里的收益取决于复用能否发生在那条昂贵的路径之前。

这些设计都能把计算、缓存或 I/O 作为具有独立接口的单元来划分。若再往细处分，一条连接的两端可能只是两个逻辑门。此时为每次传输都组包、发包再解包，接口本身的延迟就可能超过布线缩短带来的收益。

## 韬定律与逻辑折叠

在 MI350X 上，一笔跨片读请求仍有明确的发起者、地址和响应。把划分的位置移到两个触发器之间，越过界面的可能只是一位组合逻辑结果。它不能等到下一次链路仲裁，必须赶上下一个采样沿。

### 时间缩微与 LogicFolding

当一条长连线占去大半个时钟周期时，即使逻辑门切换得更快，下一拍也可能采不到正确的结果。要判断垂直堆叠能否提速，就要比较缩短水平连线省下的时间和新增跨层连接花掉的时间。

华为在 ISCAS 2026 的主旨演讲 [[36]](#ref-36) 中提出韬（$\tau$）定律。何庭波在 2026 年 7 月在线发表的立场论文 [[37]](#ref-37) 中，把韬定律写成一个分层的时间缩微框架。器件层看晶体管开关与局部寄生延迟，电路层看信号沿门和互联传播的时间，芯片层看计算和存储访问延迟，系统层看消息传递和同步时间。用原文的记号，可以写成

$$
\begin{aligned}
\tau&=f(\tau_{\mathrm{transistor}},\tau_{\mathrm{circuit}},
        \tau_{\mathrm{chip}},\tau_{\mathrm{system}}),\\
\tau_{n+1}&=\frac{\tau_n}{\alpha}.
\end{aligned}
$$

这里的 $f$ 表达层间依赖，论文没有给出一个把四个时间相加就能预测运行时的通式。$\alpha$ 表示所考察应用和阶段的时间缩短倍数。例如一个流水级的周期缩短了，若下一批数据仍要等同样长的 HBM 访问，整项任务便很难按相同比例加速。韬定律提供了一种选择优化目标的思路，固定的年度倍数和跨产品普遍成立的加速规律都需要另外的证据。

把问题缩小到两个触发器（Flip-Flop，FF）之间。一拍内，发射端要先送出数据，信号经过逻辑门和连线，还要在下一个采样沿前留出建立时间。把不利的时钟偏斜和抖动计入余量，单周期路径需满足

$$
\begin{aligned}
t_{\mathrm{path}} &\approx \sum_i t_{\mathrm{gate},i}
                         +\sum_j t_{\mathrm{wire},j},\\
T_{\mathrm{clk}} &\ge \max_{\mathrm{paths}}\big(t_{\mathrm{cq}}+t_{\mathrm{path}}\\
 &\qquad +t_{\mathrm{setup}}+t_{\mathrm{margin}}\big).
\end{aligned}
$$

其中 $t_{\mathrm{cq}}$ 是发射端从时钟沿到数据输出的延迟，$t_{\mathrm{setup}}$ 是接收端需要的建立时间。约束最紧的路径就是关键路径，它决定了时钟周期的下限，缩短其他线可能只省电。最快路径还要满足保持时间，不能让新数据过早到达。

长线为什么特别值得优化？设均匀导线长 $L$，单位长度电阻、电容为 $r,c$。距驱动端 $x$ 处的一小段电阻 $r\,\mathrm dx$ 要给下游电容 $c(L-x)$ 充电。把驱动电阻 $R_d$ 和末端负载 $C_L$ 也计入，可得这根无中继导线的 Elmore 延迟近似

$$
\begin{aligned}
t_{\mathrm{wire}}(L)&=R_d(cL+C_L)+rLC_L\\
&\quad+\underbrace{\int_0^L rc(L-x)\,\mathrm dx}_{rcL^2/2}.
\end{aligned}
$$

只有线自身的那一项随长度平方增长。即使消掉一半线长，门延迟、负载和时钟开销仍在。若沿途插入中继器，各线段由不同的门驱动，需分段计算。

LogicFolding 把数字、模拟和存储电路分配到上下有源层，联合优化性能、功耗与面积。@fig-logicfolding 是原论文的电路示意。灰色 FF0 至 FF3 保存状态，Comb 表示组合逻辑，下面一层还留有 Cache。顺着红色连接看，有些组合逻辑位于下层，而它所连接的触发器仍在上层。一次寄存器到寄存器的传递可以多次穿过键合界面。

![LogicFolding 的跨层电路划分。Tingbo He，原论文 Figure 2 [[37]](#ref-37)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/logicfolding.png){#fig-logicfolding width=82%}

三种设计的区别可以用“切开后两边还能否独立工作”来理解。按功能划分的 Chiplet 通过约定好的接口交换事务。把一片完整的 SRAM 叠到逻辑上面，可以缩短地址和数据线，阵列内部的译码、读出仍可留在原层。LogicFolding 进一步允许把同一个流水级的组合逻辑分到上下层，设计工具需要同时处理两层的单元位置、布线和时钟树。三者可以出现在同一颗芯片里。

保持逻辑功能不变，只改变两个触发器之间的走线，就能单独估算折叠的收益。如 @fig-critical 所示，(a) 中两个绿色逻辑块之间有一条长度为 $L$ 的水平长线。(b) 把第二个逻辑块和接收触发器移到上层，信号经过两段水平线和一对铜接点。水平长度缩短为 $L'=L_1+L_2$，代价是多了一次垂直传输。

![同一寄存器路径的平面与折叠布局。红色为待分析路径，铜接点处没有额外的流水寄存器](images/critical.png){#fig-critical}

接点处没有驱动器，第一段线的电阻还要给第二段的电容充电。即使接点本身完全理想，线自身的延迟仍有交叉项 $rL_1cL_2$。

$$
\begin{aligned}
\tau'_{\mathrm{wire}}
&=\tfrac12rcL_1^2+rcL_1L_2+\tfrac12rcL_2^2\\
&=\tfrac12rc(L_1+L_2)^2.
\end{aligned}
$$

令接点的等效串联电阻为 $R_b$，把其附加电容 $C_b$ 集中在接点的接收侧。在上述一阶模型中，跨层额外付出的时间约为

$$
\begin{aligned}
t_{\mathrm{via}}&=(R_d+rL_1)C_b\\
&\quad+R_b(C_b+cL_2+C_L).
\end{aligned}
$$

第一项表示上游电阻给新增电容充电，第二项表示接点电阻驱动下游负载。若两层线材相同、逻辑门和时钟余量不变，水平线缩短节省的时间 $\Delta t$ 必须大于接点开销，折叠才会改善这条路径。

$$
\begin{aligned}
\Delta t&=(R_dc+rC_L)(L-L')\\
&\quad+\tfrac12rc(L^2-L'^2),\\
\Delta t&>t_{\mathrm{via}}.
\end{aligned}
$$

当 $L'=L$ 时，即使上下两段各占一半，$\Delta t$ 仍然是零。实际选点时，可以先找一对被大块 SRAM 隔开的逻辑簇。若平面布线要绕过阵列，移到另一层就能在驱动端附近穿过界面，接收端也能靠近落点，这条线就值得折叠。若信号沿途还得驱动许多分散在原层的负载，跨层后可能多出一条支路，原有长线仍得保留。

长线原本可能每隔一段就要插入中继器，避免远端信号边沿过慢。缩线后，若较少的驱动级就能在负载端满足转换时间和扇出要求，可以撤掉一部分缓冲器，连同它们的输入电容和门延迟一起省下。反之，若接点离端口太远，或者跨层电容迫使驱动器加大，收益就会缩小。此时要重新提取寄生参数，连同两层的时钟偏斜一起检查建立和保持时间。即使全芯片平均线长下降，只要最慢的那条路径没变，时钟周期的下限就没变。

![麒麟 SoC 分层示意与键合界面剖面。Tingbo He，原论文 Figure 3 [[37]](#ref-37)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/kirin.png){#fig-kirin}

@fig-kirin 左侧的彩色区域表示上下层的电路划分，右侧的两组金属布线在 Hybrid bonding 处相接。原论文第 4 页 [[37]](#ref-37) 比较了相同器件工艺节点上的麒麟 9030 Pro 和麒麟 2026。后者只对部分关键路径做了折叠。可以从四个尺度看这次变化。

**逻辑密度。** 论文摘要将提升概括为 55%。第 4 页列出的 155 和 $238\,\mathrm{MTr/mm^2}$ 按显示值计算增幅约为 $53.5\%$。作者给出的密度定义为 $2/(\mathrm{CPP}\times h_{\mathrm{cell}})$，其中 CPP 是接触栅极节距，$h_{\mathrm{cell}}$ 是标准单元高度，另注明 SoC 设计面积利用率为 68%。该指标不能乘以封装面积来反推整颗 SoC 的晶体管数。

**片上网络。** 一条分布在上下两层的高速全局 NoC 数据通路，投影占地减少了 55%。两组并行数据线可以分层占用相同的平面投影，未必需要减少路由器跳数。论文没有将这个面积变化归到整张 NoC，也未给出等比例的延迟缩短。

**SRAM 访问。** 论文报告 SRAM 工作频率提高超过 40%。理解这一结果，可以从读出时间入手。字线越长，译码器需要驱动的栅电容越大。若位线电容为 $C_{\mathrm{BL}}$，近似恒定的读电流 $I$ 建立可辨电压差 $\Delta V$ 需要约 $C_{\mathrm{BL}}\Delta V/I$。把长列分段、让感应放大器靠近阵列，可能降低这一项，但要扣除选择器和引线的开销。仅仅堆叠完整的 SRAM 并不会缩短内部位线。这里解释的是电路机制，论文没有公开该芯片如何切分阵列。

**处理核心。** 一个代表性核心的线长减少约 30%，时钟缓冲器数量减少超过一半，时钟偏斜减少约 25%。线长会影响数据到达时间，后两项涉及采样沿能否按计划到达。线长的统计值无法替代逐条路径的时序检查。

有了时序余量，可以提高频率，也可以降低电压。论文表 1 在 $25\,^\circ\mathrm C$ 下比较等性能点，性能核电压由 1.1 V 降到 0.9 V，频率由 2.75 GHz 降到 2.5 GHz，归一化功耗为 0.59，即等性能功耗降低 41%。表 2 讨论另一组频率工作点，将麒麟 2026 的 3.1 GHz 和麒麟 2027 的 3.39 GHz 列为硅片结果（Silicon），将 2028 的 3.71 GHz 和 2029 的 4 GHz 列为硅前结果（Pre-silicon）。摘要中面向 2035 年的 AI 系统硬件集成规模增长超过百倍是预测，所讨论的系统范围也远大于这颗移动 SoC。

### 混合键合密度与 Gear Ratio

逻辑门可以分到上下两层，但每切开一条网络，就要找到合适的接点。如果接点太稀，设计工具得先把密集金属线向外扇出，绕到空闲焊盘，再在另一面绕回目标。刚才节省的 $L-L'$ 很容易消失。限制细粒度划分的往往是局部有没有位置过界。

论文用 Gear Ratio [[37]](#ref-37) 衡量键合节距与顶层金属布线节距的匹配程度。记二者分别为 $p_{\mathrm{bond}}$ 和 $p_{\mathrm{metal}}$，对于方形点阵有

$$
\begin{aligned}
g&=\frac{p_{\mathrm{bond}}}{p_{\mathrm{metal}}},\\
\rho_{\mathrm{bond}}&\approx \frac{1}{p_{\mathrm{bond}}^2}
=\frac{1}{g^2p_{\mathrm{metal}}^2}.
\end{aligned}
$$

为比较节距对接点数量的影响，@fig-pitches 的三幅图固定了一个 $30\,\mu\mathrm m\times30\,\mu\mathrm m$ 的窗口，最外排接点中心距边界半个节距。从 (a) 到 (b)，键合节距由 10 降到 $3\,\mu\mathrm m$，每边从 3 个位置增至 10 个。(c) 再把节距缩小一半至 $1.5\,\mu\mathrm m$，同一窗口里就有 400 个位置。圆点只标中心，未画焊盘直径。

![相同面积内理想方形阵列的几何上限。三个窗口分别有 9、100、400 个位置，尚未扣除电源、地和冗余](images/pitches.png){#fig-pitches}

取文中约 $720\,\mathrm{nm}$ 的顶层金属节距和 $1.5\,\mu\mathrm m$ 的键合节距，$g\approx2.08$，每平方毫米几何上约有 $(1000/1.5)^2=44.4$ 万个接点位置。若节距为 $10\,\mu\mathrm m$，则只有 1 万个。论文把 $g$ 小于约 3 作为其逻辑折叠实践中的经验条件，接近 1 时更容易直接对接。不同布线层的方向、可用轨道和设计规则不同，不能拿 3 作为所有工艺的分界线。

何庭波 9 月的预印本 [[38]](#ref-38) 进一步报告，麒麟 2026 约 5000 万个垂直连接中，10% 至 15% 用于信号，折合约 500 万至 750 万个。供电、地、冗余和布线禁布区都会影响信号资源。即使是信号接点，其中也有时钟和控制线，不能把几何接点数乘上核心时钟就当作有效数据带宽。

即使 $g$ 接近 1，一条顶层金属线正下方也未必有可用接点。相邻层布线方向可能不同，金属线还要绕开电源网格和过孔。铜焊盘必须在最坏对准偏差下保持足够重叠，扩大焊盘又会压缩相邻接点的间隔。imec 的混合键合研究 [[7]](#ref-7) 展示了用不同尺寸的上下焊盘换取对准容限的做法。

若同一区域还有穿硅引出，TSV 本体及周边禁布区（Keep-Out Zone，KOZ）会进一步限制器件放置与布线。设计者还得留出电源、地、时钟和失效修复所需的冗余。对重叠面积 $A_{\mathrm{ov}}$，若最终只有比例 $u$ 的位置能给目标信号，接点上限约为 $uA_{\mathrm{ov}}/p_{\mathrm{bond}}^2$。局部不够用，就得向外绕行。绕行增加的线长必须算回 @fig-critical 的 $L_1$ 或 $L_2$，再判断能否赶上接收端的时钟沿。

### 三维逻辑集成与存算集成

可以把前面的判断用在一块反复读取的权重上。AMD 3D V-Cache [[39]](#ref-39) 通过堆叠 SRAM 扩大 L3，改变下一次访问能否命中。MI300 把有源 XCD 叠在有源 IOD 上，改变缓存与控制器之间的物理路径。若把 HBM 叠到计算逻辑上方，还能缩短逻辑到主存的连线。这几种方案都可以保留完整的存储模块。

LogicFolding 讨论的是另一个问题。即使访问始终命中同一块缓存，译码、选择、读出和后续计算之间的信号能否更早到达？韬定律给出以时间为目标的分析框架，LogicFolding 是跨层安排电路的方法，混合键合提供足够密的物理连接。芯片仍受晶体管开关时间、负载、供电和散热约束。

从制造顺序看，麒麟论文 [[37]](#ref-37) 采用晶圆对晶圆混合键合，把分别制造的有源层连接起来。另一条路线是顺序式三维集成（Sequential 3D Integration），在已有器件上继续制造下一层器件。它可以把连接做得更细，却要求后续工艺的温度和持续时间都在下层器件能承受的热预算内。这是加工阶段的约束，和芯片运行时怎样排热是两个问题。

与[第 5.9 节](../09-LLMCIM/section.qmd)的存算芯片对照，还要追问一次乘加在哪里完成。如果权重依旧从存储阵列中读出，经垂直连接送到独立的计算阵列，变化的是传输距离和接口宽度。只有算术操作本身进入存储阵列或相应的存储计算电路，才涉及存内计算（CIM）的机制。单看一张堆叠剖面，无法判断这一点。

## 先进封装的系统设计约束

多留一排凸点，可以接更多数据线，也可以给电源和地多开几条并联路径。要判断这排凸点怎么用，得先算清楚哪段接口会先饱和，再看接口同时翻转时能否稳住电压、持续运行时能否排出热量。

### 互联带宽与通信能效

即使 HBM 能持续供数，跨片链路也可能先达到带宽上限。限制总读带宽的究竟是哪一段，取决于有多少数据需要跨片。以 @fig-cdna4 中的 B、C 两条路径为例，先不考虑缓存命中，只统计由 HBM 返回的数据。若两条路径都经过同一个垂直返回端口，这个端口必须承受 B、C 的合计流量。两片 IOD 之间的链路只承担 C 的跨片流量。

设两条路径每秒向计算侧交付 $B$ 字节，其中比例 $q$ 需要跨同一条片间链路。记 $B_H$ 为所用 HBM 可同时提供的带宽，$B_D$ 为该方向的片间有效载荷带宽。在控制器负载均衡、垂直端口和在途请求足够的简化条件下，必须同时满足 $B\le B_H$ 和 $qB\le B_D$。因此，当 $q>0$ 时有

$$
B\le\min(B_H,B_D/q),\quad q_*=\frac{B_D}{B_H}.
$$

取 $B_H=4\,\mathrm{TB/s}$、$B_D=1\,\mathrm{TB/s}$，拐点在 $q_*=25\%$。当 $q=0$ 时没有跨片流量，直接取 HBM 上限。随着跨片比例增加，每秒 4 TB 的读取中恰好有 1 TB 需要跨片时，两段同时达到上限。再往右走，每多读一块数据，都要为其中跨片的那部分腾出链路带宽。

![跨片字节比例与读带宽上限。蓝段受 HBM 限制，红段受单向返回链路限制。由上式直接作图](images/ceiling.png){#fig-ceiling width=92%}

在 @fig-ceiling 的 50% 处，计算端每读 2 B 就得从远端取回 1 B，供给上限是 2 TB/s。将跨片比例降到 25%，同一条链路就能支撑 4 TB/s。这是手算例子，不能把 AMD 的整颗 GPU 聚合峰值直接填到一个 XCD 的返回端口上。

若所有返回数据还要经过带宽为 $B_V$ 的垂直接口，就要再加一个约束 $B\le B_V$。若读取的权重有一部分在远端 Infinity Cache 命中，那部分字节依然用片间链路，却不再用 HBM。此时应分别统计到达 HBM 和跨过 IOD 边界的字节，不能再用一个未命中率代替两者。

还可以把带宽约束换成功耗预算。用前面路径 C 的口径，只算返回数据，跨片功率约为 $8qB e_{\mathrm{ret}}$。目标吞吐不变，降低 $q$ 可以同时减轻链路占用和搬运功耗。若把省下的功耗用来提高计算频率，还要重新检查供电电流和热源分布。

### 供电、散热、测试与良率

**供电要形成回路。** @fig-pdn 的 (a) 中，蓝线从印制电路板（PCB）出发，经板侧焊球、封装基板的电源平面和过孔、C4 凸点进入中介层，再通过 TSV 和微凸点接到逻辑裸片的片内电网。绿色是经接地网络返回的电流。片上看到的有效供电电压，既受电源端压降影响，也受本地地电位抬升影响。电源和地的这些导体一起构成供电网络（Power Delivery Network，PDN）。

![底部供电、顶部散热的两种结构。蓝色供电，绿色回流，红色表示通往散热盖的主要热流。TIM 为导热界面材料 [[40]](#ref-40) [[41]](#ref-41)](images/pdn.png){#fig-pdn}

图 (b) 中，一组连接在下层供电，另一组经下层的穿硅导体和键合接点向上送电。若两层在基板上共享一段导体，这一段就要承受两层电流之和。增加并联电源和地可以降低回路电阻、缩短回流路径，但要占用接点与金属轨道，还会在下层留下 TSV 禁布区。背面供电等设计 [[40]](#ref-40) 可以把部分电源布线与正面信号分开，引入的垂直连接仍要占据实际空间。

**从空闲突然转入满速。** 把电源和地的共享路径近似为串联的等效电阻 $R$ 和电感 $L$，取负载电流上升时的压降为正。在忽略分布效应、以流过这段路径的电流 $I$ 为准时，

$$
\Delta V\approx IR+L\frac{\mathrm dI}{\mathrm dt}.
$$

稳态时主要看 $IR$，导体本身耗散 $I^2R$。在给定负载功率下，降低电压还会提高所需电流。启动瞬间，即使平均电流很小，许多驱动器同时打开也可能让第二项占主导。把去耦电容放在负载附近，可以先由电容提供部分瞬态电流，减缓远端供电路径中的电流变化。

回到 @fig-receiver 的时钟门控问题。Lin 等在报告第 19 页 [[21]](#ref-21) 中把片上金属电容方案与增加嵌入式深沟槽电容的方案放在一起比较。图示电压纹波峰峰值从 102 mV 变为 32 mV。峰峰值包含向下和向上的摆动，不能把它当成接收器表格里的 20 mV 电压阶跃。去耦降低扰动幅度，时钟与数据延迟匹配降低采样对残余扰动的敏感度。两种办法共同决定端口能否可靠工作。

短线可以减少充放电电容。把节点每周期发生充电的平均次数记为 $a$，等效电容为 $C$，电压为 $V$，工作频率为 $f_{\mathrm{clk}}$，动态功耗近似为 $P_{\mathrm{dyn}}=aCV^2f_{\mathrm{clk}}$。另一方面，平均功耗密度按堆叠投影面积 $A_{\mathrm{foot}}$ 计算。比较折叠前后的工作点，有

$$
\frac{p_{\mathrm{3D}}}{p_{\mathrm{2D}}}
=\frac{P_{\mathrm{3D}}/P_{\mathrm{2D}}}
       {A_{\mathrm{foot,3D}}/A_{\mathrm{foot,2D}}}.
$$

这条式子直接给出条件，若占地和功耗都下降，功耗的降幅要超过占地的降幅，平均功耗密度才会降低。前面性能核等性能例子中，归一化面积为 0.625，因而 $0.59/0.625=0.944$。功耗下降了 41%，单位投影面积上的功耗只下降了 5.6%。

何庭波的预印本 [[38]](#ref-38) 报告了麒麟 9030 Pro 与麒麟 2026 的分模块实测。@fig-power 每行从左到右依次给出性能、频率、电压、归一化功耗和归一化功耗密度。各行灰柱是平面版基准，青色是折叠后的等性能点，橙色是 Turbo 点。各模块分别归一化，不能根据柱高判断 NPU 和 GPU 谁消耗的瓦数更多。

![麒麟 NPU、GPU 与 CPU 性能核的不同工作点。CPU 分列 HNX 和 Geekbench 6，数据由论文作者报告 [[38]](#ref-38)](images/power.png){#fig-power}

看第一行，NPU 在同为 29 TOPS 时，电压由 0.85 V 降到 0.55 V，频率由 1.2 GHz 降到 0.442 GHz，功耗与功耗密度分别为原来的 0.34 和 0.27。图中还标明折叠后该模块的投影面积为基准的 1.27 倍，$0.34/1.27\approx0.27$。这个模块用上了更多投影面积，不能把功耗密度的全部改善归给线长。

把同一 NPU 切到 Turbo，性能达到 70 TOPS，功耗和功耗密度分别变成 1.37 和 1.07 倍。按图上数据，单位操作能耗约为基准的 $1.37\times29/70\approx0.57$，即便如此，单位面积要排出的热量仍然增加了。这是厂商作者在特定移动 SoC 上报告的结果，不能外推成千瓦级 AI 加速器的降温幅度。

结温还取决于热源的位置。稳态线性近似下，可用 $\Delta T_i\approx\sum_j R_{\theta,ij}P_j$ 描述第 $j$ 个热源对第 $i$ 个位置的温升贡献，$R_{\theta,ij}$ 的单位是 K/W。上下两层高功耗区重合会使彼此加热，远离冷却面的中间层还要通过其他材料散热。即使平均功耗密度相同，最高结温也可能很不一样。

沿 @fig-pdn 的红线看，2.5D 里的逻辑和 HBM 可以分别经导热界面材料把热送向散热盖。右侧的下层逻辑离散热盖更远，其热量要穿过层间界面和上层硅。若两层的高活动区上下重合，靠近散热盖的那段路径还要同时导走两个热源的热量。换成发热较低的存储层，自身增加的热流较小，但它占据的厚度和界面热阻仍在。麒麟论文 [[37]](#ref-37) 在布局时就避开高功耗电路的折叠，并把高功耗子系统错开。

imec 的 HBM-on-GPU 研究 [[41]](#ref-41) 把 4 组各含 12 层 DRAM 的 HBM 放在 GPU 上面，冷却面位于 HBM 一侧。@fig-stco 最左边是同一冷却条件下的 2.5D 基线，第二列是直接改成 3D 的结果。GPU 与冷却面之间多出存储堆栈，模型给出的峰值温度从 $69.1\,^\circ\mathrm C$ 上升到 $141.7\,^\circ\mathrm C$。

![imec 的 HBM-on-GPU 热模型结果。后续各点累积采用图中措施，包含 GPU 降频与双面冷却 [[41]](#ref-41)](images/stco.jpg){#fig-stco}

从图中间的 $120.0\,^\circ\mathrm C$ 到 $99.2\,^\circ\mathrm C$，采用的措施是把 GPU 核心频率减半，研究同时报告训练步出现约 28% 的性能代价。再结合导热硅结构优化与双面冷却，模型才达到 $70.8\,^\circ\mathrm C$。这是原研究的热分析结果，最后一点的运行频率和散热条件都变了。评价三维方案要同时给出允许结温下可以持续维持的吞吐。

**在哪一步筛出坏片，决定了还要损失哪些器件。** @fig-screening (a) 的第一行从带 TSV 的晶圆开始，依次贴装裸片、模塑、转移到载片并从背面露出 TSV。第二行形成 C4 凸点，再把组件接到基板上。沿这条工艺路径，最初能直接探测的焊盘会逐渐埋入内部。

![CoWoS Die-Middle 制造流程 [[42]](#ref-42) 与可安排的测试环节 [[43]](#ref-43) [[44]](#ref-44)，右侧是通用测试顺序，具体插入点随工艺调整](images/screening.png){#fig-screening}

图 (b) 从晶圆探针测试开始。先检查逻辑、存储阵列和可独立访问的接口，再按测试结果分档、选片。已知良裸片（Known Good Die，KGD）表示通过了规定的筛选。此时对端尚未贴装，无法验证完整的跨片路径。键合后要检查开路、短路、通道偏斜和冗余修复，封装完成后还要在目标供电、温度与频率下复测。

IEEE 1838-2019 的测试访问架构 [[44]](#ref-44) 让堆叠中的各层协同接入外部测试设备，保留逐片诊断的能力。若能在装上昂贵的 HBM 之前发现一个失效的键合界面，损失就可以停在当前装配阶段。服役中的热循环还会反复拉伸不同膨胀系数的材料，初测通过仍需结合可靠性验证。

设装入的第 $i$ 片裸片通过筛选后仍满足要求的条件概率为 $s_i$，第 $j$ 道装配工序的通过率为 $y_j$。在独立近似下，先假设任何部件失效都会导致整套报废，且不返修或降档。把中介层和基板合计成本记为 $C_{\mathrm{base}}$，组装与测试合计成本记为 $C_{\mathrm{AT}}$，则每颗合格品的平均成本可从每次装配的投入 $C_{\mathrm{in}}$ 推得。

$$
\begin{aligned}
Y_{\mathrm{pkg}}&\approx\prod_i s_i\prod_j y_j,\\
C_{\mathrm{in}}&=\sum_i C_{\mathrm{KGD},i}+C_{\mathrm{base}}+C_{\mathrm{AT}},\\
C_{\mathrm{good}}&\approx C_{\mathrm{in}}/Y_{\mathrm{pkg}}.
\end{aligned}
$$

这里把 HBM 堆栈也作为已筛选器件计入分子，成本按每次装配的平均投入计。裸片制造良率已经反映在取得一片 KGD 的成本里，分母只能再计筛选后残留的风险。若提前测试可以中止装配，后续工序成本还应按进入该工序的概率加权。

回到 $800\,\mathrm{mm^2}$ 的例子。设每平方厘米的加工成本为 $k$，只看硅成本，一片合格大裸片约需 $8k/e^{-0.8}$，两片合格小裸片约需 $8k/e^{-0.4}$，后者是前者的 $e^{-0.4}\approx67\%$。这约 33% 的差额是留给额外接口面积、筛选、基板、互联和装配损失的预算。把各自的封装投入和通过率代回上式，才知道哪一种方案每交付一颗合格芯片花费更少。

## 总结与思考

开头那组计算核心若有一半权重需要跨片，单向返回链路每秒只能送出 1 TB，把 HBM 从 4 TB/s 提到 8 TB/s，供给上限仍是 2 TB/s。若把原来一半的远端字节改由本侧 HBM 提供，同一链路就能支撑 4 TB/s。即便如此，第一笔读取能否更早到达，还取决于控制器排队、采样和缓存查找等环节。

现在可以回答那排凸点该怎么用。若返回链路已饱和，且还有逃逸空间和时序余量，增加数据线才有机会提高吞吐。若最差电压出现在一组通道同时恢复时钟的瞬间，多留电源和地、缩小回路，可能比再加一组驱动器更有用。若限制来自热点或装配损失，就要重新权衡上下层放哪些电路、在哪一步测试。最高接点密度和最低合格品成本未必出现在同一种划分上。

回到[章首的 FFN 上投影](../main.md)。从 4096 个 token 减到一个，乘加次数降到原来的 1/4096，BF16 权重仍占 360 MB。若每步都从 HBM 读取一次，其中一半还要跨裸片返回，链路就得传 180 MB，解码时间很难同比缩短。GPU 和 NPU 用分块与片上复用减少重复读取，存算一体把部分乘加移到存储阵列中，Chiplet 与三维集成又改变了数据跨片的距离和可用带宽。判断哪种设计更快，要在容量、面积和功耗约束下，逐段核对数据在哪里、要移动多少、能与多少计算重叠。等数据离开这颗封装，竞争同一条链路的就可能是多颗计算设备。[第 6 章](../../06-Networks/01-NetworkModel/section.qmd)将把同样的带宽分析扩展到设备之间。

## 参考与引用

1. []{#ref-1}**设备规格** ASML，[TWINSCAN NXE:3600D](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d)
2. []{#ref-2}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，NVIDIA，2022
3. []{#ref-3}**实物报道** Hassan Mujtaba，[NVIDIA Hopper H100 GPU Pictured In All Its Glory: The World's Fastest 4nm GPU & World's First With HBM3 Memory](https://wccftech.com/nvidia-hopper-h100-gpu-pictured-worlds-first-4nm-hbm3-chip-for-datacenters/)，Wccftech，2022
4. []{#ref-4}**产品报道** HardwareZone，[NVIDIA’s new 200-billion transistor Blackwell B200 GPU will tackle XXXL-sized generative AI models](https://www.hardwarezone.com.sg/pc/components/feature-nvidia-blackwell-b200-gpu-will-tackle-xl-sized-generative-ai-models-secure-accelerated-computing/)，2024
5. []{#ref-5}**白皮书** AMD，[INTRODUCING AMD CDNA™ 4 ARCHITECTURE: Breakthrough AI and HPC Acceleration with Enhanced AI Capabilities, Advanced Precisions, and High Efficiency](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)，2026，PID#2258402-D
6. []{#ref-6}**技术资料** TSMC，[CoWoS®](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm)
7. []{#ref-7}**工艺研究** Soon Aik Chew、Joeri De Vos、Eric Beyne，[Wafer-to-wafer hybrid bonding: pushing the boundaries to 400nm interconnect pitch](https://www.imec-int.com/en/articles/wafer-wafer-hybrid-bonding-pushing-boundaries-400nm-interconnect-pitch)，imec，2024
8. []{#ref-8}**技术讲义** Douglas Yu，[TSMC Packaging Technologies for Chiplets and 3D](https://hc33.hotchips.org/assets/program/tutorials/2021%20HotChips%20TSMC%20Packaging%20Technologies%20for%20Chiplets%20and%203D_0819%20publish_public.pdf)，Hot Chips 33，2021
9. []{#ref-9}**技术文章** Anne Meixner，[Screening For Known Good Interposers](https://semiengineering.com/screening-for-known-good-interposers/)，Semiconductor Engineering，2025
10. []{#ref-10}**技术资料** Intel Foundry，[Intel is the World Leader in Differentiated Packaging and Test Technologies](https://www.intel.com/content/www/us/en/foundry/packaging.htm)
11. []{#ref-11}**技术资料** TSMC，[TSMC-SoIC®](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/SoIC.htm)
12. []{#ref-12}**技术简报** Intel Foundry，[Foveros Direct 3D revolutionizes chip integration for AI and HPC](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2025-11/foveros-direct-3d-tech-brief.pdf)，2025
13. []{#ref-13}**技术文章** Vikram Sekar，[Why is HBM so Hard to Manufacture?](https://www.viksnewsletter.com/p/why-is-hbm-so-hard-to-manufacture)，2025
14. []{#ref-14}**研究资料** imec，[3D integration](https://www.imec-int.com/en/expertise/cmos-advanced/connect/3d-integration)
15. []{#ref-15}**技术文章** Uksong Kang，[Creating New Values in DRAM Using Through-Silicon-Via Technology for Continued Scaling in Memory System Performance and Capacity](https://news.skhynix.com/en/creating-new-values-in-dram-using-through-silicon-via-technology-for-continued-scaling-in-memory-system-performance-and-capacity/)，SK hynix，2019
16. []{#ref-16}**技术文章** Rambus，[High Bandwidth Memory (HBM): Everything You Need to Know](https://www.rambus.com/blogs/hbm3-everything-you-need-to-know/)，2026
17. []{#ref-17}**产品规格** Micron，[HBM4](https://www.micron.com/products/memory/hbm/hbm4)
18. []{#ref-18}**技术公告** SK hynix，[SK hynix Partners with TSMC to Strengthen HBM Technological Leadership](https://news.skhynix.com/sk-hynix-partners-with-tsmc-to-strengthen-hbm-technological-leadership/)，2024
19. []{#ref-19}**白皮书** Debendra Das Sharma，[Universal Chiplet Interconnect Express (UCIe)®: Building an open chiplet ecosystem](https://www.uciexpress.org/_files/ugd/0c1418_c5970a68ab214ffc97fab16d11581449.pdf)，UCIe Consortium，2022
20. []{#ref-20}**会议论文** Mu-Shan Lin 等，[36.1 A 32Gb/s 10.5Tb/s/mm 0.6pJ/b UCIe-Compliant Low-Latency Interface in 3nm Featuring Matched-Delay for Dynamic Clock Gating](https://doi.org/10.1109/ISSCC49661.2025.10904767)，ISSCC 2025
21. []{#ref-21}**会议报道** 大原雄介，[実現困難と思われていたUCIe互換のチップレット間インターコネクトをTSMCとAMDが共同で発表　ISSCC 2025詳報（2/3）](https://weekly.ascii.jp/elem/000/004/260/4260098/2/)，週刊アスキー，2025
22. []{#ref-22}**会议报道** 大原雄介，[実現困難と思われていたUCIe互換のチップレット間インターコネクトをTSMCとAMDが共同で発表　ISSCC 2025詳報](https://weekly.ascii.jp/elem/000/004/260/4260098/)，週刊アスキー，2025
23. []{#ref-23}**会议报道** 大原雄介，[実現困難と思われていたUCIe互換のチップレット間インターコネクトをTSMCとAMDが共同で発表　ISSCC 2025詳報（3/3）](https://weekly.ascii.jp/elem/000/004/260/4260098/3/)，週刊アスキー，2025
24. []{#ref-24}**规范索引** UCIe Consortium，[Specifications](https://www.uciexpress.org/specifications)，UCIe 2.0、3.0、4.0
25. []{#ref-25}**技术研讨会** UCIe Consortium，[The UCIe 4.0 Specification: Advancing Memory-Centric, Secure, and Reliable Heterogeneous Chiplet Systems](https://www.uciexpress.org/webinars)，2026 年 12 月 8 日
26. []{#ref-26}**技术文章** Debendra Das Sharma，[UCIe® 4.0 Specification: Advancing Memory-Centric, Secure, and Reliable Heterogeneous Chiplet Systems](https://www.uciexpress.org/_files/ugd/0c1418_55e50874214047c3b5474016aa5a4784.pdf)，UCIe Consortium，2026
27. []{#ref-27}**规范草案** The Open Domain-Specific Architecture BoW Workstream，[Bunch of Wires (BoW) PHY Specification](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html)，DRAFT Version 1.9d，2023
28. []{#ref-28}**技术文章** Jonathon Evans 等，[NVIDIA Grace Hopper Superchip Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth)，NVIDIA，2022
29. []{#ref-29}**技术文章** Kyle Aubrey、Nick Stam，[Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era)，NVIDIA，2025
30. []{#ref-30}**白皮书** AMD，[AMD CDNA™ 3 ARCHITECTURE: The All-New AMD GPU Architecture for the Modern Era of HPC and AI](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf)，2025，PID#2258402-B
31. []{#ref-31}**技术文档** AMD，[AMD Instinct MI350 Series microarchitecture](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html)，ROCm 10.2.0
32. []{#ref-32}**架构师访谈** George 与 Alan Smith，[AMD’s Freshly-baked MI350: An Interview with the Chief Architect](https://old.chipsandcheese.com/2025/06/20/amds-freshly-baked-mi350-an-interview-with-the-chief-architect/)，Chips and Cheese，2025
33. []{#ref-33}**教程** Ravi Mahajan、Sandeep Sane，[Advanced Packaging Technologies for Heterogeneous Integration (HI)](https://hc33.hotchips.org/assets/program/tutorials/Tutorial_Mahajan_Sane_HotChips_2021_Talk_final_Formatted_1.pdf)，Hot Chips 33，2021
34. []{#ref-34}**会议报道** Andreas Schilling，[ISSCC 2022: Wie Intel für Ponte Vecchio 63 Tiles in ein Package bringt](https://www.hardwareluxx.de/index.php/news/hardware/grafikkarten/58176-isscc-2022-wie-intel-fuer-ponte-vecchio-63-tiles-in-ein-package-bringt.html)，Hardwareluxx，2022
35. []{#ref-35}**会议报告** Hong Jiang，[Intel’s Ponte Vecchio GPU Architecture, Systems & Software](https://hc34.hotchips.org/assets/program/conference/day1/GPU%20HPC/Intel_s%20Ponte%20Vecchio%20GPU%20-%20Architecture%20Systems%20and%20Software%20FINAL.pdf)，Hot Chips 34，2022
36. []{#ref-36}**主旨演讲报道** 华为，[华为发表韬(τ)定律，实现晶体管密度与系统性能突破](https://www.huawei.com/cn/news/2026/5/ieee-iscas-tau-scaling)，ISCAS 2026
37. []{#ref-37}**立场论文** Tingbo He，[A time scaling theory for multi-layer electronic systems](https://link.springer.com/content/pdf/10.1007/s11432-026-5028-5.pdf)，Science China Information Sciences，2026，69(8)，183401
38. []{#ref-38}**预印本** Tingbo He，[Huawei’s $\tau$ Chip Was Supposed to Melt?](https://arxiv.org/pdf/2609.04287)，arXiv:2609.04287v1，2026
39. []{#ref-39}**技术资料** AMD，[AMD 3D V-Cache™ Technology](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html)
40. []{#ref-40}**工艺研究** imec，[Backside power delivery options: a DTCO study](https://www.imec-int.com/en/articles/backside-power-delivery-options-dtco-study)，2023
41. []{#ref-41}**研究通报** imec，[Imec mitigates thermal bottleneck in 3D HBM-on-GPU architectures using a system-technology co-optimization approach](https://www.imec-int.com/en/press/imec-mitigates-thermal-bottleneck-3d-hbm-gpu-architectures-using-system-technology-co)，IEDM 2025
42. []{#ref-42}**技术教程** Latitude Design Systems，[Heterogeneous Integration Technology Tutorial](https://www.latitudeds.com/post/heterogeneous-integration-technology-tutorial)，2024
43. []{#ref-43}**技术文章** imec，[New solution for testing chips prior to 3D stacking](https://www.imec-int.com/en/imec-magazine/imec-magazine-june-2017/new-solution-for-testing-chips-prior-to-3d-stacking)，2017
44. []{#ref-44}**标准解读** imec，[A design-for-test standard for test access in 3D integrated circuits](https://www.imec-int.com/en/imec-magazine/imec-magazine-march-2020/a-design-for-test-standard-for-test-access-in-3d-integrated-circuits)，2020
