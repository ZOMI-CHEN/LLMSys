<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.10 先进封装与 Chiplet

::: {.source-credit}
By ZOMI
:::

GPU 中的一组计算核心要读取下一块权重。假设这块数据已经在同一封装的高带宽存储器（HBM）里，却要先经过另一片计算裸片才能送到。把 HBM 带宽翻一倍，这组核心拿到数据所需的时间就能减半吗？

在[第 5.5 节](../05-GPUMacroarchitecture/section.qmd)讨论 GPU 宏架构时，我们可以把计算簇、共享缓存和存储控制器画在同一张框图上。现在给框图加一条分界线，把两侧的电路分别做成独立裸片。原本可以直接布线的信号，必须找到出片的位置，在对面配置相应的接收电路，还要穿过两片硅之间的物理连接。**切在哪里，决定了哪些数据要过界。怎样封装，决定了这条边界能通过多少信号。**

把两片硅上下叠放，情形又有变化。原来只有两条相邻的边可以用来连接，现在有两个相对的面。如果连接足够密，设计者甚至可以把同一条计算路径上的逻辑门放到不同层。要判断这样做是否值得，我们要从一整块 GPU 的尺寸，一直看到两个寄存器之间的连线。

## 单片芯片的集成极限

给 GPU 多放一组计算簇，同时还要给它配寄存器、缓存、片上网络端口和足够宽的访存通路。这些电路争用同一块硅上的面积和布线资源。

### 晶体管缩微与光刻尺寸限制

芯片设计中有三个容易混淆的尺度。器件和标准单元的尺寸影响每平方毫米能容纳多少逻辑。裸片（Die）是从晶圆上切下来的单块芯片，常规单次曝光能够覆盖的图形大小受到光刻机曝光场的限制。封装还要容纳其他裸片、连接它们的布线和对外引脚，封装的占地可以远大于任何一片裸片。

以 ASML 的 TWINSCAN NXE:3600D [[1]](#ref-1) 为例，其最大曝光场为 $26\,\mathrm{mm}\times 33\,\mathrm{mm}$，面积为 $858\,\mathrm{mm^2}$。这是这款设备的曝光场规格。实际设计还要考虑长宽、划片道和边缘留量，面积小于这个数也可能有一条边放不下。跨场拼接又有额外的对准和布线要求。

NVIDIA Hopper 的 GH100 [[2]](#ref-2) 把 800 亿个晶体管集成在一片 $814\,\mathrm{mm^2}$ 的裸片上。沿 @fig-hopper 中部横向的蓝色 L2 Cache 看，上下两侧分布着计算簇，左右两端排列着 HBM 控制器。新增计算簇还会增加访问 L2 和控制器的流量。复制绿色的计算阵列之前，设计者还得检查原有的数据通路能否供得上。

![完整 GH100 的计算簇、L2 与 HBM 控制器。图中为全配置设计，各产品启用的单元数有别 [[2]](#ref-2)](images/hopper.png){#fig-hopper}

到了 Blackwell Ultra [[3]](#ref-3)，NVIDIA 把两片接近曝光场尺寸的计算裸片连成一个 GPU。与 @fig-hopper 对读后文的 @fig-blackwell，可以看到同样的一组功能在中缝两侧各出现一次。新的设计问题是，如何让一侧的计算簇用得上另一侧的存储带宽。

### 芯片良率与异构工艺集成

即使大裸片能放进曝光场，也未必经济。设随机致命缺陷均匀且独立地落在晶圆上，密度为 $D_0$，裸片的有效敏感面积为 $A$。缺陷数 $K$ 服从均值为 $D_0 A$ 的 Poisson 分布。在一个缺陷就会报废整片、没有冗余修复的简化条件下，良率就是零缺陷的概率。

$$
Y_{\mathrm{die}}=\Pr(K=0)=e^{-D_0 A}.
$$

取 $D_0=0.1\,\mathrm{cm^{-2}}$ 作算例。面积为 $800\,\mathrm{mm^2}$ 的裸片良率约为 $44.9\%$，拆成两片各 $400\,\mathrm{mm^2}$ 后，每片良率约为 $67.0\%$。若两片事先固定配对，要求同时完好，概率仍是 $e^{-0.4}e^{-0.4}=e^{-0.8}$。那么拆分的制造收益从哪里来？

关键在于**能否把好片挑出来重新配对**。忽略边缘损失和接口面积，一块能切出 100 片大裸片的有效区域也能切出 200 片小裸片。前者平均约有 45 片可用，后者约有 134 片可用。若小片可互换，足够大批量下可组成约 67 套。这里还没计入装配损失，也没有考虑缺陷聚集、屏蔽部分计算单元后降档销售等实际措施。

拆分还给了各类电路不同的工艺选择。逻辑门缩小后，相同面积可以容纳更多计算单元。大容量 SRAM 还要满足读写稳定性，模拟电路和高速 I/O 要满足电压摆幅、噪声和阻抗要求，换用更先进的节点未必能按同一比例节约面积。AMD CDNA 4 [[4]](#ref-4) 将计算裸片放在 N3P 上、I/O 裸片留在 N6 上，就是分别权衡性能、功耗与面积（PPA）的实例。

### 从几何缩微到系统集成

一条权重读取路径可以在四个尺度上优化。晶体管开关更快，可以减少单个门的延迟。把频繁互访的计算单元与 SRAM 排得更近，可以缩短片内连线。把 HBM 移到计算裸片旁边，可以在封装内铺开更宽的数据接口。若最慢的一段仍在计算模块内部，还可以把部分电路移到另一有源层，从垂直方向连接。

华为在 ISCAS 2026 提出的韬（$\tau$）定律 [[5]](#ref-5) 用各层级的特征时间来描述这些选择。以读权重为例，接口加宽能缩短整块数据的传输时间，却未必缩短第一笔请求的往返时间。要决定优化哪一项，先得看信号实际经过哪些材料和电路。

## 2.5D 与 3D 先进封装

从封装底部向上看，外部焊球连接电路板，封装基板（Package Substrate）把电源和信号分配给上方的裸片。两片相邻裸片通信时，如果也要先走到基板深处再绕回来，最短的一段距离反而要经过最粗的布线。先进封装把密集互联移到了离裸片更近的位置。

### Interposer、RDL 与硅桥

先看 @fig-cross-sections 的 (a)。两片裸片倒装在有机基板上，焊凸点下方的金属走线要从焊盘之间穿出去，再通过层间过孔换层。焊盘越大、线宽和线距越大，同一段边缘能引出的并行信号就越少。两片裸片即使紧挨着放，布线也可能先要向外绕行。

![基板直连与三种中介层的剖面示意。橙色表示凸点或垂直导体，黄色表示承担密集布线的硅，尺寸与连接数不按比例 [[6]](#ref-6)](images/cross-sections.png){#fig-cross-sections}

在 (b) 中，裸片与基板之间多了一层硅中介层（Silicon Interposer）。裸片用小而密的微凸点（Microbump）接到它的表面，信号可以沿表面金属线横向到达邻片，再经另一组微凸点进入对端。外部供电和需要引到基板的信号则可以经过硅通孔（Through-Silicon Via，TSV）穿过硅体，接到下方较大的凸点。**相邻裸片间的一次横向传输，通常不必先穿透整块硅。** 这种在精细布线平面上并排集成裸片的方式常称为 2.5D 封装。

重布线层（Redistribution Layer，RDL）指利用介质层、金属走线和过孔重新安排接点位置的布线结构。例如裸片边缘有两排密集焊盘，下面的基板只能接较疏的阵列，RDL 可以把它们向外展开。中介层描述结构在封装中承担的角色，RDL 描述怎样布线。图 (c) 中，多层 RDL 本身就构成了中介层。

若只有两片裸片相对的边缘需要数千根短线，把精细布线铺满整个封装就会用掉大量硅。图 (d) 把高密度连线集中在两边接缝下方的一小片硅上。这样做对布局提出了新的要求，两个端口必须靠近同一座硅桥，边缘还得为时钟、供电和回流路径留出位置。

### CoWoS 与 EMIB 封装

台积电 CoWoS（Chip on Wafer on Substrate）[[6]](#ref-6) 的三种实现分别对应 @fig-cross-sections 的 (b)、(c)、(d)。选择时可以先在平面图上标出流量最密集的几段，再看这些区域是否需要一块连续的精细布线平面。

**CoWoS-S** 使用完整硅中介层。多片逻辑和多组 HBM 可以利用同一个高密度布线平面，硅中还可以集成深沟槽电容，就近向瞬态负载提供电荷。台积电给出的中介层尺寸可达约 3.3 倍曝光场。这里放大的是承载多片芯片的互联平面，单片逻辑的曝光场约束依然存在。

**CoWoS-R** 用聚合物介质和铜线构成 RDL 中介层。台积电列出的最小布线节距为 $4\,\mu\mathrm m$，由 $2\,\mu\mathrm m$ 线宽和 $2\,\mu\mathrm m$ 线距组成。柔性介质还有助于缓和硅与基板热膨胀不同给焊点带来的应力。这个节距描述同层相邻走线的中心距，不能拿来当作两片裸片间的键合点间距。

**CoWoS-L** 将两类布线分开。模塑中介层正反面的 RDL 负责大范围信号与电源分配，局部硅互联（Local Silicon Interconnect，LSI）在逻辑与逻辑、逻辑与 HBM 的相邻边缘提供多层细铜线。扩大封装时可以增加局部互联块，远离接缝的区域仍用较疏的布线。这样，封装覆盖面积和最密区域的线距可以分别选择。

Intel 的嵌入式多裸片互联桥（Embedded Multi-die Interconnect Bridge，EMIB）[[7]](#ref-7) 也把硅用在高密度连接处。沿 @fig-emib 两片 Die 之间的缝隙向下看，蓝色小桥嵌在绿色有机基板内，裸片其余区域的凸点可以直接接到基板。与 CoWoS-L 相比，应看桥嵌在什么结构里，以及离开桥以后的供电和信号怎样走。

![Intel EMIB-T 的局部桥及放大剖面。放大区标出电容和 TSV [[7]](#ref-7)](images/emib.png){#fig-emib width=90%}

图中的 TSV 属于 EMIB-T 的设计。Intel 还区分了在桥中加入金属–绝缘体–金属电容的 EMIB-M 和再引入 TSV 的 EMIB-T。只看到“硅桥”这个名称，还无法断定某一代产品的供电是否穿桥。

### SoIC、Foveros 与混合键合

横向连接的密度受可用边长限制。把有源裸片叠起来后，两片重叠区域都可以布置连接点，位于裸片中央的缓存也有机会直接向下访问逻辑。此时要分别说明拿什么去键合、哪两个面相对、接点如何形成。

@fig-bonding 上排比较装配粒度。裸片对晶圆（Die-to-Wafer，D2W）可以先测试和挑选上层裸片，再逐片放到目标位置，适合尺寸不同的芯片。晶圆对晶圆（Wafer-to-Wafer，W2W）一次对准两整片晶圆，适合阵列位置匹配、良率高的设计。前面算例中好片可以自由配对的假设，在整片晶圆按固定位置贴合时就受到限制。

![键合对象与有源面朝向。黄色为正面金属层，橙色为铜接点与穿硅导体 [[8]](#ref-8)](images/bonding.png){#fig-bonding}

下排的 Face 指带器件和金属布线的一面。面对面（Face-to-Face）让两片金属布线层直接相邻，信号穿过键合界面就可接到另一面的金属。下层裸片仍需从背面接入外部供电和 I/O，图 (c) 给出了一种 TSV 引出方式。面对背（Face-to-Back）让一片的正面对着另一片的背面，图 (d) 上层的信号要穿过减薄的硅体才能到达自己的正面布线。多层堆叠可以组合这些朝向。

台积电 SoIC-X [[8]](#ref-8) 提供 Chip-on-Wafer 与 Wafer-on-Wafer 等集成方式。设计者可以先将逻辑和缓存垂直键合，再把整个堆叠单元作为一个器件放上 CoWoS，与旁边的 HBM 横向连接。一个封装里由此同时有了 3D 和 2.5D 两种路径。

Intel Foveros 家族中也要分清具体连接方式。传统微凸点需要焊料、焊盘和相邻焊点之间的工艺间隙。Foveros Direct 3D [[9]](#ref-9) 改用直接铜互联。@fig-foveros 中两个上层裸片都接到有源基底，放大圆内的一排细接点才是上层逻辑进入基底电路的入口。有源基底可以承担片上网络等功能，被动硅桥主要提供布线。

![Foveros Direct 3D 的上层裸片、有源基底与直接铜连接 [[9]](#ref-9)](images/foveros.png){#fig-foveros width=78%}

混合键合（Hybrid Bonding）的“混合”来自同一界面的两种结合。先把嵌有铜焊盘的介质表面平坦化、清洁并对准，介质之间形成机械结合。退火过程中，对应的铜焊盘接触并形成导电连接。省去焊料以后，表面颗粒、铜凹陷和套刻偏差就格外重要。局部空洞可能使一片区域的接点同时失效。

![imec 裸片对晶圆混合键合测试结构的透射电镜剖面 [[10]](#ref-10)](images/interface.jpg){#fig-interface width=73%}

在 imec 的 @fig-interface 中，沿中部水平界面找上下对接的亮色铜结构。黄色标尺的 $2\,\mu\mathrm m$ 跨越相邻两列的中心，表示接点节距（Pitch）。它既不表示上下两片硅之间的距离，也不表示铜线的宽度。节距减半，沿一条边可以排下约两倍接点，而相同面积理论上能排下约四倍。这个差别决定了电路能拆到多细。

### HBM 与三维存储集成

高带宽存储器（High Bandwidth Memory，HBM）把垂直和水平两种连接用在了一次访问中。先看 SK hynix 的 @fig-tsv。右边橙色的多片 DRAM 叠在一片 Base Die 上，竖直的 TSV 柱与层间接点共同连接各层。左边的 3D-TSV DRAM 也能叠多片，却保留了窄得多的对外接口。堆叠层数首先影响容量，外部带宽还要看底部实际引出多少根数据线。

![普通 3D-TSV DRAM 与早期 HBM 的堆叠及外部位宽 [[11]](#ref-11)](images/tsv.png){#fig-tsv width=78%}

再沿 @fig-hbm 中的 1024 根数据线向右走，它们通过硅中介层连到 SoC 的 HBM 物理层（PHY）。这段距离短，线可以铺得很宽，信号无须逐根越过封装外部焊球和主板走线。GPU 发起读操作时，片上网络把缓存未命中的请求送到存储控制器，控制器按通道和存储体状态安排命令，PHY 负责电信号收发。选中的 DRAM 层把数据送到底部接口，再横向返回 GPU。

![同一代 HBM 与 SoC 的封装内连接。白色平面是硅中介层，紫色层是封装基板 [[11]](#ref-11)](images/hbm.png){#fig-hbm width=78%}

设单堆栈有 $W$ 根数据线，每根的比特率为 $R$，则连续朝同一方向传输时的理论峰值为 $WR/8$ 字节每秒。HBM4 将 HBM3E 的 1024 位接口扩展到 2048 位。以 Micron 的 HBM4 [[12]](#ref-12) 为例，按每引脚 $11\,\mathrm{Gb/s}$ 换算，$2048\times11/8=2816\,\mathrm{GB/s}$，与其每引脚超过 $11\,\mathrm{Gb/s}$、每堆栈超过 $2.8\,\mathrm{TB/s}$ 的规格一致。

这个结果没有再乘一次 DRAM 层数。各层共享对外的数据引脚，读写还要占用不同的时间段。增加堆栈数可以增加独立接口，但要同时在计算侧留出控制器、PHY、布线和供电资源。接下来需要决定，这些资源应当和计算核心放在同一块硅上，还是分给专门的裸片。


## Chiplet 架构与硬件互联

一块封装里有几片硅，只能说明它怎样装配。要理解架构，还要找到每片硅独立承担的功能，以及原先留在片内的哪些事务被移到了裸片之间。

### 同构与异构 Chiplet

Chiplet 是可以与其他裸片组合成系统的功能裸片。划分时可以沿着计算阵列切，也可以沿着存储层次切。@fig-partition 保留两组计算单元和各自的局部 L2，改变它们访问内存时经过的边界。黑框代表独立裸片，橙色表示裸片间接口。

![相同计算资源的三种组织。右图将共享缓存与存储控制器移到独立 I/O 裸片，示意功能归属](images/partition.png){#fig-partition}

图 (a) 的两个计算单元通过片上网络（Network on Chip，NoC）共用存储子系统。图 (b) 中两片同构 Chiplet 各有计算和 I/O，本地数据可以就近访问，只有请求访问对方资源时才需要走两片之间的链路。即使两片硬件完全相同，一侧繁忙、另一侧空闲的情况仍可能发生。

图 (c) 中两个计算裸片都把本地 L2 之外的请求交给 I/O 裸片。一次共享缓存命中可以省掉 HBM 访问，但计算裸片和 I/O 裸片之间已经发生了传输。于是，**把缓存放在接口的哪一边，决定了命中时能省掉哪一段流量。** 计算和 I/O 的异构分工与混合工艺是两个维度，功能不同的裸片可以用同一工艺，一颗芯片中也可以同时有重复的计算裸片和不同工艺的 I/O 裸片。

### Die-to-Die 数据通路

假设左侧计算单元读取一个地址，本地缓存未命中，该地址由右侧裸片的存储控制器负责。@fig-read-path 画出一条需要访问内存的完整路径。沿蓝色箭头向下，请求从缓存和 NoC 到达裸片间（Die-to-Die，D2D）适配层，再由 PHY 把数字信号送上封装走线。右侧沿蓝色箭头向上恢复出请求，经对端 NoC 到达存储控制器。绿色箭头沿相反方向送回数据。

![一笔跨裸片读事务的请求与响应。对端共享缓存若命中，绿色返回路径可从缓存处开始](images/read-path.png){#fig-read-path}

这两条路径的负载很不对称。请求携带地址、操作类型和事务标识，返回端可能要传一整条缓存行。接收队列有多少空位，决定了发送端还能发多少笔。采用信用流控时，发送端消耗接收端预先通告的缓冲额度，接收端释放空间后再归还额度。即使电气链路空闲，额度耗尽也要停发。

短距离、密集接点适合用大量并行数据线和随路时钟，同时发送许多位。接收端需要把到达时刻略有不同的信号对齐，还要在链路时钟和本地 NoC 时钟之间安全地传递数据。可用引脚减少或走线变长时，提高单线速率、增加串并转换比可以节省引脚，但发送与接收要承担更严的时序、信号完整性和功耗约束。链路训练负责找到可靠的工作状态，运行中还可通过循环冗余校验（CRC）发现传输错误，在支持重试的模式下重发相应数据。

要把带宽用满，还要有足够多的在途请求。设每笔读返回 $S$ 字节，允许同时在途的请求为 $M$ 笔，从占用到释放一个请求槽的平均时间为 $T_{\mathrm{rt}}$。在稳态下，每秒完成的请求数至多约为 $M/T_{\mathrm{rt}}$。对于一条返回路径，先取存储端、两侧 NoC 与返回链路四段有效带宽的最小值 $B_{\min}$，再检查请求槽数量给出的上限。

$$
\begin{aligned}
B_{\min}&=\min(B_{\mathrm{mem}}, B_{\mathrm{NoC,B}},\\
 &\qquad B_{\mathrm{D2D,B\to A}},B_{\mathrm{NoC,A}}),\\
B_{\mathrm{read}}&\le\min\left(B_{\min},\frac{MS}{T_{\mathrm{rt}}}\right).
\end{aligned}
$$

要以 $512\,\mathrm{GB/s}$ 连续接收数据，若每笔返回 128 B、往返占槽时间为 100 ns，就需要至少 $512\times10^9\times100\times10^{-9}/128=400$ 笔在途请求。只有 128 个槽时，即便所有通道都足够宽，也只能达到约 $163.84\,\mathrm{GB/s}$。这里假定请求通路足够快，且往返时间已包含目标工作点的排队。扩大队列后若排队时间也上升，就要重新计算。

最后还有数据的正确性。普通传输只要求把指定字节可靠地送到对端。若另一片缓存持有更新过、尚未写回内存的副本，一致性读还需要找到持有者，必要时由它提供最新数据。写入前可能要使其他副本失效并等候确认。重传只能解决链路上的误码，无法判断哪份缓存数据最新。

### UCIe、BoW 与专用互联

开放互联标准要让两端对电信号和事务含义达成一致。UCIe（Universal Chiplet Interconnect Express）白皮书 [[13]](#ref-13) 把这两类约定分层处理。@fig-ucie 左侧由上向下是协议层、D2D 适配层和物理层，右侧则把同样的分层放回基板、硅桥和中介层几种环境。

![UCIe 早期规范的协议分层和封装选择。左侧虚线标出 FDI 和 RDI 两个接口 [[13]](#ref-13)](images/ucie.png){#fig-ucie}

协议层可以承载 PCIe、CXL 或流式协议。以 CXL 为例，内存访问和缓存一致性分别有相应的事务语义。适配层管理链路状态、参数协商和多个协议之间的仲裁，在相应模式下以流控单元（Flit）组织数据并执行 CRC 和重试。物理层处理引脚映射、时钟、训练和电气收发。图中 FDI 是协议层与适配层之间的接口，RDI 是适配层与物理层之间的接口。

UCIe-S 面向标准封装，UCIe-A 面向走线更短、凸点更密的先进封装。沿 UCIe 联盟的规范版本 [[14]](#ref-14) 看，2.0 加入管理、测试和调试机制，并为混合键合等垂直连接定义 UCIe-3D。3.0 在此前 32 GT/s 的基础上增加 48 和 64 GT/s 档位。4.0 又扩展了封装内存储连接。GT/s 计量每秒传输次数，必须知道每次承载的位数、每方向的数据线数和有效载荷比例，才能换成应用可用的 GB/s。

BoW（Bunch of Wires）则可以从一组并行线理解。公开的 PHY 规范草案 1.9d [[15]](#ref-15) 定义了由 16 根单端数据线和一对差分时钟等组成的 Slice，在时钟双沿传输。知道两片芯片电气上怎样收发这组比特，仍然需要另行约定地址、排序和一致性行为。

专用互联也要看端点。Grace Hopper 的 NVLink-C2C [[16]](#ref-16) 连接 CPU 和 GPU，支持硬件缓存一致性。Blackwell Ultra 的 NV-HBI 连接一个 GPU 内的两片计算裸片。GPU 之间另有 NVLink。AMD Infinity Fabric 则贯穿计算、缓存和 I/O 等多个模块，具体带宽要落实到其中一段连接。把这些名称放在一起比较时，首先要找的是接口两端各自维护什么状态。

## AI 芯片的多裸片架构

把同一笔读请求放进三种产品，可以看到三种不同的切法。NVIDIA 保留两侧相似的计算和存储子系统，AMD 将局部缓存与共享缓存分在上下两层，Intel 则把计算、缓存、基底和外部连接进一步拆成多种 Tile。

### NVIDIA Blackwell 与 Rubin

对照 @fig-hopper 看 @fig-blackwell，最明显的变化在正中间。两条窄长的 NV-HBI 接口沿裸片相邻边缘展开。两边都有图形处理簇（GPC）、L2 和上下边缘的 HBM CTRL。NVIDIA 为 Blackwell Ultra [[3]](#ref-3) 公布的晶体管总数为 2080 亿，NV-HBI 带宽为 10 TB/s，对 CUDA 呈现为一个 GPU。

![Blackwell Ultra 双裸片及各自的 L2、HBM 控制器与中央 NV-HBI [[3]](#ref-3)](images/blackwell.webp){#fig-blackwell}

假设左侧 GPC 所需的数据在本侧 L2 命中，就可以在本侧完成访问。若缓存未命中，且地址对应右侧 HBM 控制器，读请求及其返回数据就需要跨过中间的边界。图中标出的 HBM CTRL 是控制器，实际 HBM 堆栈在计算裸片外面。具体地址交织方式和缓存路由要看实现，不能单凭图中某个 GPC 离哪组控制器近就判断数据归属。

Rubin [[17]](#ref-17) 延续了这条中缝。@fig-rubin 左侧的 NVLink-C2C 通向 CPU，右侧的 NVLink 6 通向 GPU 互联，内部仍由 NV-HBI 连接两片计算裸片。图的上下两边是 HBM4 控制器，NVIDIA 给出的单 GPU 配置上限为 288 GB HBM4 和 22 TB/s 峰值存储带宽。

![Rubin GPU 原始架构图。中间是裸片边界，两端是对外接口，上下是 HBM4 控制器 [[17]](#ref-17)](images/rubin.webp){#fig-rubin}

Blackwell Ultra 的 HBM3E 同样可达 288 GB，峰值为 8 TB/s。两代芯片的容量上限相同，读完整块连续数据所需的理想时间却不同。要估计远端访问能得到多少带宽，还缺两个数，即实际需要跨片的字节比例，以及对应方向可以承载的有效带宽。不能用 Blackwell Ultra 的 10 TB/s 填入 Rubin 的内部链路，更不能把 HBM 峰值与 NV-HBI 数字相加。

### AMD MI300 与 MI350

AMD 的划分把一次访问分成了更容易辨认的三段。先从 CDNA 3 白皮书 [[18]](#ref-18) 的 @fig-cdna3 识别部件。上方悬起的是计算裸片，下方靠近基板的是有源 I/O 裸片（IOD），外围黑色矩形是 HBM 堆栈。图中还能看到 CPU 核心复合裸片（CCD），因为这是一张 MI300 系列的组合示意。

![MI300 系列三维封装的部件关系。XCD 和 CCD 表示可组合的不同计算裸片 [[18]](#ref-18)](images/cdna3.png){#fig-cdna3 width=88%}

MI300A 将 6 片 GPU 加速计算裸片（Accelerator Complex Die，XCD）与 3 片 Zen 4 CCD 组合，CPU 和 GPU 共用 HBM。MI300X 将计算位置用于 8 片 XCD，不含图中的 CPU CCD。两者都可以复用下层 IOD 的存储和互联功能。改变顶层组合，整颗处理器的功能就随之改变。

再把 MI300X 放大到一个 IOD。@fig-xcd 中两片 XCD 各有自己的 L2，下方长条形的 Infinity Cache 是位于 IOD 的末级缓存。一次读取先在 XCD 内查找，L2 命中时不必下到 IOD。未命中才通过垂直互联进入 Infinity Fabric，由负责相应地址的缓存分片处理。若目标在另一个 IOD，还要经过 IOD 之间的横向连接。

![CDNA 3 的局部 L2、IOD 上的 Infinity Cache 与 HBM3。原图图例中的带宽是聚合值 [[18]](#ref-18)](images/xcd.png){#fig-xcd width=82%}

图中红色连线的一端接 HBM3，另一端接 IOD。原图红色图例把端点重复写成了 LLC 与 XCD，白皮书第 11 页将 5.3 TB/s 明确列为 MI300X 的 HBM3 理论峰值。按连接端点核对，4 片 IOD 各连接 2 组 24 GB HBM3，总容量为 $4\times2\times24=192$ GB。共享的 256 MB Infinity Cache 可以过滤重复访问，降低这 8 组 HBM 的读压力，但由它返回的数据仍需回到 XCD。

到了 MI350X 和 MI355X，继续只数 XCD 会漏掉最重要的变化。@fig-cdna4 中部的竖条把系统分成 IOD0 和 IOD1 两半，每半连接 4 片 XCD 和 4 组 HBM3E。AMD 将原来的 4 片较小 IOD 改成 2 片直接相连的大 IOD [[4]](#ref-4)，计算裸片数仍为 8，HBM 总容量变为 $2\times4\times36=288$ GB。

![CDNA 4 的两片 IOD、八片 XCD 和八组 HBM3E。中线标注 IOD 间的二分带宽 [[4]](#ref-4)](images/cdna4.png){#fig-cdna4}

这个变化可以用一个简单的局部性问题来理解。假设一片 XCD 对八组 HBM 等概率访问，且每次都要到达相应的控制器。MI300X 有 $2/8$ 的目标在本 IOD，MI350 有 $4/8$。需要越过 IOD 边界的比例便从 $3/4$ 降到 $1/2$。若访问始终集中在本 IOD 下的两组 HBM，两个方案跨 IOD 的比例都可以是零。这个推算只考察连接关系，实际流量还受地址交织、缓存和负载分布影响。

图中 5.5 TB/s 是将系统沿两片 IOD 之间切开后，穿过这条切面的二分带宽（Bisection Bandwidth）。8 TB/s 是所有 HBM3E 接口的峰值。前者由需要换边的流量消耗，后者由实际到达 HBM 的流量消耗。两项指标描述的访问集合不同。

### Intel Ponte Vecchio

Ponte Vecchio 进一步把缓存也做成独立 Tile。Intel 在 Hot Chips 33 公布的封装分解图 [[19]](#ref-19) 标出 47 个有源 Tile 和 5 种工艺。@fig-ponte 右侧从上往下列出 Compute Tile、Rambo Tile、Foveros 和 Base Tile。分解图把各部件拉开以便辨认，Foveros 标的是连接技术，不能把每一行都数成串联的一层逻辑。

![Ponte Vecchio 的计算、缓存、基底、HBM 与 Xe Link Tile，以及基板内的 EMIB [[19]](#ref-19)](images/ponte.png){#fig-ponte}

Compute Tile 承担计算，Rambo Cache Tile 提供缓存容量，两者经 Foveros 接入有源 Base Tile。需要访问 HBM 时，流量再由基底侧通过基板中的 EMIB 到达旁边的存储堆栈。Xe Link Tile 承担对外互联。底部橙色小块是局部互联桥，不能把它们当成额外的计算核心。

Intel 在 Hot Chips 34 [[20]](#ref-20) 列出的双堆栈配置中，L2 容量为 408 MB，峰值读带宽为 13 TB/s，HBM 的对应数字为 128 GB 和 3.2 TB/s。如果相邻两次计算之间的中间结果能留在 L2，第二次读取就有机会避开通向 HBM 的桥。若数据只流过一次，扩大缓存未必有帮助。这里的收益取决于复用能否发生在那条昂贵的路径之前。

三种架构虽然把边界放在不同位置，却都可以先把模块封装成有独立接口的单元。再往细处分，一条连接的两端可能只是两个组合逻辑门。若这时还要求每个信号都先组包、过链路再解包，接口本身的延迟就可能超过布线缩短带来的收益。


## 韬定律与三维逻辑折叠

如果把两片计算裸片叠起来，却仍让每片内部最长的那根线绕过一整块 SRAM，那么芯片占地变小了，时钟周期却可能原封不动。三维逻辑折叠进一步追问，能否把这根线两端的电路放到上下相邻的位置？

### 从几何缩微到时间缩微

何庭波在 2026 年 7 月在线发表的立场论文 [[21]](#ref-21) 中，把韬定律写成一个分层的时间缩微框架。器件层看晶体管开关与局部寄生延迟，电路层看信号沿门和互联传播的时间，芯片层看计算和存储访问延迟，系统层看消息传递和同步时间。用原文的记号，可以写成

$$
\begin{aligned}
\tau&=f(\tau_{\mathrm{transistor}},\tau_{\mathrm{circuit}},
        \tau_{\mathrm{chip}},\tau_{\mathrm{system}}),\\
\tau_{n+1}&=\frac{\tau_n}{\alpha}.
\end{aligned}
$$

这里的 $f$ 表达层间依赖，论文没有给出一个把四个时间相加就能预测运行时的通式。$\alpha$ 表示所考察应用和阶段的时间缩短倍数。例如一个流水级的周期缩短了，若下一批数据仍要等同样长的 HBM 访问，整项任务便很难按相同比例加速。韬定律提供了一种选择优化目标的思路，固定的年度倍数和跨产品普遍成立的加速规律都需要另外的证据。

把目标缩小到同步数字电路。触发器（Flip-Flop，FF）在时钟沿保存状态，两个触发器之间的组合逻辑决定下一个状态。对同一时钟域的一条单周期路径，数据从发射端时钟沿到达输出要用 $t_{\mathrm{cq}}$，接收端要求数据在下一个有效沿之前至少 $t_{\mathrm{setup}}$ 稳定。把不利的时钟偏斜、抖动等余量记为 $t_{\mathrm{margin}}$，建立时间约束为

$$
\begin{aligned}
t_{\mathrm{path}} &\approx \sum_i t_{\mathrm{gate},i}
                         +\sum_j t_{\mathrm{wire},j},\\
T_{\mathrm{clk}} &\ge \max_{\mathrm{paths}}\big(t_{\mathrm{cq}}+t_{\mathrm{path}}\\
 &\qquad +t_{\mathrm{setup}}+t_{\mathrm{margin}}\big).
\end{aligned}
$$

关键路径是使这项约束最紧的路径。优化一条非关键路径可以省电，却未必允许提高时钟频率。实际时序分析还要检查最快路径能否满足保持时间，连线缩得太短也可能需要补延迟。

为什么长线特别值得优化？取长度为 $L$ 的均匀金属线，单位长度电阻为 $r$、电容为 $c$。距驱动端 $x$ 处的一小段电阻 $r\,\mathrm dx$ 要给下游 $c(L-x)$ 的电容充电。将各段的电阻与下游电容乘积相加，得到分布 RC 线自身的 Elmore 延迟一阶矩

$$
\tau_{\mathrm{wire}}=\int_0^L r\,c(L-x)\,\mathrm dx
=\frac{1}{2}rcL^2.
$$

若驱动电阻为 $R_d$，末端负载为 $C_L$，还要加上 $R_d(cL+C_L)+rLC_L$。只有线自身这一项随长度平方增长。插入中继器会把长线变成若干由不同驱动器隔开的线段，延迟还会受到中继器本身、耦合电容和信号转换时间的影响。把线缩短一半，不能直接推断主频变成四倍。

### LogicFolding 电路结构与关键路径

LogicFolding 把数字、模拟和存储电路分配到上下有源层，联合优化性能、功耗与面积。@fig-logicfolding 是原论文的电路示意。灰色 FF0 至 FF3 保存状态，Comb 表示组合逻辑，下面一层还留有 Cache。顺着红色连接看，有些组合逻辑位于下层，而它所连接的触发器仍在上层。一次寄存器到寄存器的传递可以多次穿过键合界面。

![LogicFolding 的跨层电路划分。Tingbo He，原论文 Figure 2 [[21]](#ref-21)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/logicfolding.png){#fig-logicfolding width=82%}

这与把整个 L2 放在计算裸片下面有本质的粒度差别。前者的设计工具要同时处理两层标准单元的位置、时钟树和跨层网络，信号经过一个接点时可以仍处在同一拍的组合逻辑中。若额外插入寄存器，操作就可能多等一拍，还要重新验证流水线和控制逻辑。只有把这些条件固定下来，才好比较两种布线。

@fig-critical 抽出一个只有一次跨层的例子。两个绿色逻辑块和两端触发器的功能保持不变，长线两端由逻辑门驱动和接收。把后一段逻辑连同接收触发器移到上层，让两段水平走线的总长度从 $L$ 缩短到 $L'=L_1+L_2$。图中线段只表示连接关系。

![同一寄存器路径的平面与折叠布局。红色为待分析路径，铜接点处没有额外的流水寄存器](images/critical.png){#fig-critical}

一个容易高估收益的算法，是直接把 $L^2$ 换成 $L_1^2+L_2^2$。铜接点没有放大能力，第一段线仍要给第二段线的电容充电。即使先忽略接点自身的寄生，第一段也要多承担 $rL_1cL_2$，所以线自身的延迟为

$$
\begin{aligned}
\tau'_{\mathrm{wire}}&=\tfrac12rcL_1^2+rcL_1L_2+\tfrac12rcL_2^2\\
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

当 $L'=L$ 时，即使上下两段各占一半，$\Delta t$ 仍然是零。真正有价值的划分能消掉原有绕线，或让多个负载离驱动端更近。若设计还改变了门尺寸、缓冲级数或时钟偏斜，则要重新检查整条路径，尤其要看优化后是否由另一条路径接替成为瓶颈。

![麒麟 SoC 分层示意与键合界面剖面。Tingbo He，原论文 Figure 3 [[21]](#ref-21)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/kirin.png){#fig-kirin}

@fig-kirin 左侧的彩色区域表示上下层的电路划分，右侧显微剖面中两组金属布线在中间的 Hybrid bonding 处相接。论文报告麒麟 2026 在与麒麟 9030 Pro 相同的器件工艺节点上，选择部分关键路径做折叠。一个代表性处理核心的线长减少约 30%，时钟缓冲器数量减少超过一半，时钟偏斜减少约 25%。这些数值属于该核心的不同指标，不能把 30% 当成每条关键线的缩短比例。

时序余量有两种用法。维持电压可以争取更高频率，维持目标性能则有机会降低电压。原论文表 1 的性能核等性能比较在 $25\,^\circ\mathrm C$ 下进行，电压从 1.1 V 降到 0.9 V，频率从 2.75 GHz 降到 2.5 GHz，归一化功耗为 0.59。表 2 中麒麟 2026 的 3.1 GHz 是另一个工作点。表内还明确区分已有硅片和 Pre-silicon，2029 年的 4 GHz 及更远期的多层集成目标都属于路线图。

### 三维互联密度与 Gear Ratio

逻辑门可以分到上下两层，但每切开一条网络，就要找到合适的接点。如果接点太稀，设计工具得先把密集金属线向外扇出，绕到空闲焊盘，再在另一面绕回目标。刚才节省的 $L-L'$ 很容易消失。限制细粒度划分的往往是局部有没有位置过界。

论文用 Gear Ratio [[21]](#ref-21) 衡量键合节距与顶层金属布线节距的匹配程度。记二者分别为 $p_{\mathrm{bond}}$ 和 $p_{\mathrm{metal}}$，对于方形点阵有

$$
\begin{aligned}
g&=\frac{p_{\mathrm{bond}}}{p_{\mathrm{metal}}},\\
\rho_{\mathrm{bond}}&\approx \frac{1}{p_{\mathrm{bond}}^2}
=\frac{1}{g^2p_{\mathrm{metal}}^2}.
\end{aligned}
$$

取文中约 $720\,\mathrm{nm}$ 的顶层金属节距和 $1.5\,\mu\mathrm m$ 的键合节距，$g\approx2.08$，每平方毫米几何上约有 $(1000/1.5)^2=44.4$ 万个接点位置。若节距为 $10\,\mu\mathrm m$，则只有 1 万个。论文把 $g$ 小于约 3 作为其逻辑折叠实践中的经验条件，接近 1 时更容易直接对接。不同布线层的方向、可用轨道和设计规则不同，不能拿 3 作为所有工艺的分界线。

何庭波 9 月的预印本 [[22]](#ref-22) 进一步报告，麒麟 2026 约 5000 万个垂直连接中，10% 至 15% 用于信号，折合约 500 万至 750 万个。供电、地、冗余和布线禁布区都会影响信号资源。即使是信号接点，其中也有时钟和控制线，不能把几何接点数乘上核心时钟就当作有效数据带宽。

设计时还要逐个区域检查。若一片重叠区域面积为 $A_{\mathrm{ov}}$，其中可供目标信号使用的位置比例为 $u$，能分给这些信号的接点数最多约为 $uA_{\mathrm{ov}}/p_{\mathrm{bond}}^2$。整片芯片的接点总数足够，某个高扇出的局部网络仍可能布不通。此时要移动单元、复制驱动器或退回更粗的划分，再检查时序、功耗和热分布。

### 三维逻辑集成与存算集成

沿着垂直连接看两端的功能，可以区分几种常见的三维设计。AMD 3D V-Cache [[23]](#ref-23) 用独立 SRAM 裸片扩展 L3 容量，主要收益来自更多数据可以留在缓存。MI300 的 XCD 与 IOD 都包含有源电路，垂直通路承担局部计算与共享存储之间的访问。LogicFolding 还可以让同一个电路模块跨层布置，优化的是模块内部信号到达的时间。

imec 在 @fig-soc 中把这些选择放到了同一个未来系统构想里。左上方的存储直接放在高性能裸片上面，下方的有源中介层承担数据连接，右侧的存储堆栈仍可通过横向布线与其他逻辑通信。把主存也移到逻辑上方，有望减少横向传输距离，却会改变靠近冷却面的器件和热流路径。

![imec 的高性能系统概念图。上层为堆叠存储，中间为逻辑，下方为数据互联平面 [[24]](#ref-24)](images/soc.jpg){#fig-soc}

与[第 5.9 节](../09-LLMCIM/section.qmd)的存算芯片对照，还要追问一次乘加在哪里完成。如果权重依旧从存储阵列中读出，经垂直连接送到独立的计算阵列，变化的是传输距离和接口宽度。只有算术操作本身进入存储阵列或相应的存储计算电路，才涉及存内计算（CIM）的机制。单看一张堆叠剖面，无法判断这一点。


## 封装级计算系统的工程约束

回到开头的权重读取。先沿数据路径逐段算出带宽和传输功耗，再检查供电、散热与制造能否支撑这个工作点。峰值规格只回答了其中一部分。

### 带宽密度与通信能效

设一个方向共有 $N_{\mathrm{lane}}$ 条数据线，单线比特率为 $R_{\mathrm{lane}}$，有效载荷比例为 $\eta$。从每秒传送的比特数中扣除协议开销和空闲时间，再把 bit 换成 byte，得到

$$
\begin{aligned}
B_{\mathrm{D2D}}&=\frac{N_{\mathrm{lane}}R_{\mathrm{lane}}\eta}{8},\\
P_{\mathrm{link}}&=R_{\mathrm{bit}}E_{\mathrm{bit}}.
\end{aligned}
$$

功率式里的 $R_{\mathrm{bit}}$ 要与每比特能耗 $E_{\mathrm{bit}}$ 使用相同的计数口径。若能耗以物理传输的比特计，就要包括协议开销。若按有效数据计，就用有效载荷的比特率。比较两个接口时还要说明是否包括两端收发器、时钟和静态功耗。

| 指标 | 常用单位 | 需要核对的边界 |
|---|---|---|
| 总互联带宽 | TB/s | 每方向还是双向合计，原始还是有效载荷 |
| 边缘带宽密度 $B/\ell$ | GB/s/mm | 端口占用的裸片边长 $\ell$ |
| 面积带宽密度 $B/A$ | GB/s/mm² | 分配给接口的键合面积 $A$ |
| 单位传输能耗 | pJ/bit | 数据与功耗计量的起止位置 |

以 Grace Hopper 的 NVLink-C2C [[16]](#ref-16) 为例，单向上限为 450 GB/s，双向合计 900 GB/s，NVIDIA 给出的能耗为 1.3 pJ/bit。按同一比特口径估算，两个方向同时满速时，数据传输对应 $900\times10^9\times8\times1.3\times10^{-12}=9.36$ W。若只有一个方向在传，另一方向空出的带宽不能借给它。这个乘积也不等于整颗 Superchip 的供电预算。

现在令计算侧每秒消耗 $B$ 字节的读数据，全部由 HBM 提供，其中比例 $q$ 需要跨同一条返回链路。假设各 HBM 通道可以均衡利用，则 HBM 侧要提供 $B$，跨片链路要提供 $qB$。用 $B_H$、$B_D$ 分别表示可用的 HBM 聚合带宽和该方向的 D2D 有效带宽，当 $q>0$ 且忽略其他瓶颈时，带宽上限和临界跨片比例分别为

$$
B\le\min(B_H,B_D/q),\quad q_*=\frac{B_D}{B_H}.
$$

$q=0$ 时无需跨片，$q_*\ge1$ 时这条链路足以承受全部返回流量。用一组整数检查边界，设 $B_H=4\,\mathrm{TB/s}$，$B_D=1\,\mathrm{TB/s}$，则临界比例为 $25\%$。若一半数据跨片，最多只能持续供给 $2\,\mathrm{TB/s}$。此时把 HBM 翻倍，供给上限依旧是 $2\,\mathrm{TB/s}$。把跨片比例从一半降到四分之一，才有机会用满原来的 HBM。若两侧都在读，要分别计算两个方向的返回流量。

**从模型张量核对跨片流量。** 全书 V1.2 的[参考模型配置](../../../model-spec.md)中，LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 的隐藏维度都是 6144。一个 token 的 BF16 隐藏向量占 12 KiB。Dense 的一次层间交接，若结果仍在本片缓存，跨片量可以为零。若下一层在另一片执行且只传一份结果，这次交接便要送出 12 KiB。权重块是否也要过界，取决于读请求落在哪个控制器上。

历史状态走的是另一条路径。Dense 有 16 层 Gated GQA，每个历史位置合计保存 $16\times2\times4\times256\times2=65536$ B 的 KV，另外 48 层 GDN 维护固定大小的递归状态和卷积缓存。MoE 的 48 层 DSA 主缓存与 12 组索引缓存合计每个位置 $2[48(512+64)+12\times128]=58368$ B。前者的 KV 为 64 KiB，后者为 57 KiB。它们表示增加一个位置的驻留量，下一步实际读取哪些位置、哪些数据命中本地缓存，还要分别核算。

MoE 每层从 256 个路由专家中选择 16 个，另有一个共享专家。若专家权重驻留在计算它的裸片，每次路由就有机会只搬运输入和结果。设有 8 个选中专家位于对端，各自收到完整输入并单独送回同宽结果，不做复制合并或局部聚合，则两个方向各传 96 KiB。若对端只接收一份输入，再向本地 8 个专家分发，最后在对端完成加权求和，则跨片可以压到每方向 12 KiB，代价是对端要承担分发、权重处理和归约。这里都忽略了路由元数据，并假定跨片结果为 BF16。

用下面几行 Python 可以核对同一层的一次交接。计算只包括一个 token 的有效数据，专家权重另列，不假定整套模型驻留在一个封装。

```python
d, e, bf16 = 6144, 2176, 2
vector = d * bf16
expert = 3 * d * e * bf16  # SwiGLU 的 gate、up、down 三个矩阵
remote = 8
assert vector == 12 * 1024
assert expert == 80_216_064
assert remote * vector == 96 * 1024
print(expert // vector, remote * vector // 1024)  # 6528 96
```

一个专家的三块权重相当于 6528 个这样的输入向量。这个比值解释了为什么专家权重的驻留位置如此重要。若权重已经缓存，或者同一批中大量 token 复用一次读取，平均到每个 token 的权重流量会大幅下降。两套参考模型还各有独立的 80B N-gram 表，默认驻留在主机内存，不能将整张表计作每步的封装内流量。

多模态模型要看视觉或语音编码器产生的中间表示在哪里交给语言模块。Diffusion 和 DiT 要数同一中间张量在多轮去噪中反复穿过边界的次数。对视频生成和世界模型，更长的时空序列还会扩大活跃数据集，原本在缓存内完成的复用可能变成持续的 HBM 流量。这时就要从短时带宽转向考察持续功耗。

### 三维集成的供电与散热

信号可以走捷径，电源和热量也要有通路。若上层从基板取电，电流要经过基板、电源凸点、垂直导体和层内电网。等效路径电阻为 $R$ 时，直流压降为 $IR$，导体损耗为 $I^2R$。对于相同负载功率，降低供电电压反而要提高电流。多留一些并联电源和地接点能减小压降，却也会挤占前面计算的信号接点。

短线可以减少充放电电容。把节点每周期发生充电的平均次数记为 $a$，等效电容为 $C$，电压为 $V$，工作频率为 $f_{\mathrm{clk}}$，动态功耗近似为 $P_{\mathrm{dyn}}=aCV^2f_{\mathrm{clk}}$。另一方面，平均功耗密度按堆叠投影面积 $A_{\mathrm{foot}}$ 计算。比较折叠前后的工作点，有

$$
\frac{p_{\mathrm{3D}}}{p_{\mathrm{2D}}}
=\frac{P_{\mathrm{3D}}/P_{\mathrm{2D}}}
       {A_{\mathrm{foot,3D}}/A_{\mathrm{foot,2D}}}.
$$

这条式子直接给出条件，若占地和功耗都下降，功耗的降幅要超过占地的降幅，平均功耗密度才会降低。前面性能核等性能例子中，归一化面积为 0.625，因而 $0.59/0.625=0.944$。功耗下降了 41%，单位投影面积上的功耗只下降了 5.6%。

何庭波的预印本 [[22]](#ref-22) 报告了麒麟 9030 Pro 与麒麟 2026 的分模块实测。@fig-power 每行从左到右依次给出性能、频率、电压、归一化功耗和归一化功耗密度。各行灰柱是平面版基准，青色是折叠后的等性能点，橙色是 Turbo 点。各模块分别归一化，不能根据柱高判断 NPU 和 GPU 谁消耗的瓦数更多。

![麒麟 NPU、GPU 与 CPU 性能核的不同工作点。CPU 分列 HNX 和 Geekbench 6，数据由论文作者报告 [[22]](#ref-22)](images/power.png){#fig-power}

看第一行，NPU 在同为 29 TOPS 时，电压由 0.85 V 降到 0.55 V，频率由 1.2 GHz 降到 0.442 GHz，功耗与功耗密度分别为原来的 0.34 和 0.27。图中还标明折叠后该模块的投影面积为基准的 1.27 倍，$0.34/1.27\approx0.27$。这个模块用上了更多投影面积，不能把功耗密度的全部改善归给线长。

把同一 NPU 切到 Turbo，性能达到 70 TOPS，功耗和功耗密度分别变成 1.37 和 1.07 倍。按图上数据，单位操作能耗约为基准的 $1.37\times29/70\approx0.57$，即便如此，单位面积要排出的热量仍然增加了。这是厂商作者在特定移动 SoC 上报告的结果，不能外推成千瓦级 AI 加速器的降温幅度。

结温还取决于热源的位置。稳态线性近似下，可用 $\Delta T_i\approx\sum_j R_{\theta,ij}P_j$ 描述第 $j$ 个热源对第 $i$ 个位置的温升贡献，$R_{\theta,ij}$ 的单位是 K/W。上下两层高功耗区重合会使彼此加热，远离冷却面的中间层还要通过其他材料散热。即使平均功耗密度相同，最高结温也可能很不一样。

imec 的 HBM-on-GPU 研究 [[25]](#ref-25) 把 4 组各含 12 层 DRAM 的 HBM 放在 GPU 上面，冷却面位于 HBM 一侧。@fig-stco 最左边是同一冷却条件下的 2.5D 基线，第二列是直接改成 3D 的结果。GPU 与冷却面之间多出存储堆栈，模型给出的峰值温度从 $69.1\,^\circ\mathrm C$ 上升到 $141.7\,^\circ\mathrm C$。

![imec 的 HBM-on-GPU 热模型结果。后续各点累积采用图中措施，包含 GPU 降频与双面冷却 [[25]](#ref-25)](images/stco.jpg){#fig-stco}

从图中间的 $120.0\,^\circ\mathrm C$ 到 $99.2\,^\circ\mathrm C$，采用的措施是把 GPU 核心频率减半，研究同时报告训练步出现约 28% 的性能代价。再结合导热硅结构优化与双面冷却，模型才达到 $70.8\,^\circ\mathrm C$。这是原研究的热分析结果，最后一点的运行频率和散热条件都变了。评价三维方案要同时给出允许结温下可以持续维持的吞吐。

### 封装良率、测试与制造成本

开头的小裸片算例假设能准确挑出好片。实际生产中的已知良裸片（Known Good Die，KGD）指通过规定测试的裸片。晶圆测试可以覆盖逻辑、存储阵列和部分接口，却无法在对端尚未装上时验证完整的跨片通路。键合以后还要检查开路、短路、通道偏斜和冗余修复，封装完成后再验证供电、温度与目标频率下的稳定性。

三维堆叠还会把原本可探测的焊盘埋到内部。IEEE 1838-2019 的测试访问架构 [[26]](#ref-26) 让堆叠中的各层协同接入外部测试设备，保留逐片诊断的能力。若能在装上昂贵的 HBM 之前发现一个失效的键合界面，损失就可以停在当前装配阶段。服役中的热循环还会反复拉伸不同膨胀系数的材料，初测通过仍需结合可靠性验证。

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

开头那组计算核心只能以整条路径允许的速度拿到权重。一半数据需要跨片、单向链路只能送出 1 TB/s 时，即使把 HBM 从 4 TB/s 提高到 8 TB/s，供给上限仍是 2 TB/s。改变缓存和计算的位置，却可能让一半跨片数据留在本地。把同样的思路推进到两个寄存器之间，逻辑折叠的价值也取决于消掉的绕线能否抵偿新增的接点开销。评价一颗 AI 芯片时，除了数算术单元，还可以挑一块反复使用的数据，沿途标出它在哪里驻留、经过哪些裸片、在哪一级得到复用，再检查这条路径能否在供电、散热和良率约束下持续工作。

## 参考与引用

1. []{#ref-1}**设备规格** ASML，[TWINSCAN NXE:3600D](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d)
2. []{#ref-2}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，NVIDIA，2022
3. []{#ref-3}**技术文章** Kyle Aubrey、Nick Stam，[Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era)，NVIDIA，2025
4. []{#ref-4}**白皮书** AMD，[INTRODUCING AMD CDNA™ 4 ARCHITECTURE: Breakthrough AI and HPC Acceleration with Enhanced AI Capabilities, Advanced Precisions, and High Efficiency](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)，2026，PID#2258402-D
5. []{#ref-5}**主旨演讲报道** 华为，[华为发表韬(τ)定律，实现晶体管密度与系统性能突破](https://www.huawei.com/cn/news/2026/5/ieee-iscas-tau-scaling)，ISCAS 2026
6. []{#ref-6}**技术资料** TSMC，[CoWoS®](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm)
7. []{#ref-7}**技术资料** Intel Foundry，[Intel is the World Leader in Differentiated Packaging and Test Technologies](https://www.intel.com/content/www/us/en/foundry/packaging.htm)
8. []{#ref-8}**技术资料** TSMC，[TSMC-SoIC®](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/SoIC.htm)
9. []{#ref-9}**技术简报** Intel Foundry，[Foveros Direct 3D revolutionizes chip integration for AI and HPC](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2025-11/foveros-direct-3d-tech-brief.pdf)，2025
10. []{#ref-10}**研究资料** imec，[3D integration](https://www.imec-int.com/en/expertise/cmos-advanced/connect/3d-integration)
11. []{#ref-11}**技术文章** Uksong Kang，[Creating New Values in DRAM Using Through-Silicon-Via Technology for Continued Scaling in Memory System Performance and Capacity](https://news.skhynix.com/en/creating-new-values-in-dram-using-through-silicon-via-technology-for-continued-scaling-in-memory-system-performance-and-capacity/)，SK hynix，2019
12. []{#ref-12}**产品规格** Micron，[HBM4](https://www.micron.com/products/memory/hbm/hbm4)
13. []{#ref-13}**白皮书** Debendra Das Sharma，[Universal Chiplet Interconnect Express (UCIe)®: Building an open chiplet ecosystem](https://www.uciexpress.org/_files/ugd/0c1418_c5970a68ab214ffc97fab16d11581449.pdf)，UCIe Consortium，2022
14. []{#ref-14}**规范索引** UCIe Consortium，[Specifications](https://www.uciexpress.org/specifications)，UCIe 2.0、3.0、4.0
15. []{#ref-15}**规范草案** The Open Domain-Specific Architecture BoW Workstream，[Bunch of Wires (BoW) PHY Specification](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html)，DRAFT Version 1.9d，2023
16. []{#ref-16}**技术文章** Jonathon Evans 等，[NVIDIA Grace Hopper Superchip Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth)，NVIDIA，2022
17. []{#ref-17}**技术文章** Eduardo Alvarez、Vishal Mehta、Farshad Ghodsian，[Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai)，NVIDIA，2026
18. []{#ref-18}**白皮书** AMD，[AMD CDNA™ 3 ARCHITECTURE: The All-New AMD GPU Architecture for the Modern Era of HPC and AI](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf)，2025，PID#2258402-B
19. []{#ref-19}**教程** Ravi Mahajan、Sandeep Sane，[Advanced Packaging Technologies for Heterogeneous Integration (HI)](https://hc33.hotchips.org/assets/program/tutorials/Tutorial_Mahajan_Sane_HotChips_2021_Talk_final_Formatted_1.pdf)，Hot Chips 33，2021
20. []{#ref-20}**会议报告** Hong Jiang，[Intel’s Ponte Vecchio GPU Architecture, Systems & Software](https://hc34.hotchips.org/assets/program/conference/day1/GPU%20HPC/Intel_s%20Ponte%20Vecchio%20GPU%20-%20Architecture%20Systems%20and%20Software%20FINAL.pdf)，Hot Chips 34，2022
21. []{#ref-21}**立场论文** Tingbo He，[A time scaling theory for multi-layer electronic systems](https://link.springer.com/content/pdf/10.1007/s11432-026-5028-5.pdf)，Science China Information Sciences，2026，69(8)，183401
22. []{#ref-22}**预印本** Tingbo He，[Huawei’s $\tau$ Chip Was Supposed to Melt?](https://arxiv.org/pdf/2609.04287)，arXiv:2609.04287v1，2026
23. []{#ref-23}**技术资料** AMD，[AMD 3D V-Cache™ Technology](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html)
24. []{#ref-24}**研究文章** imec，[Imec highlights benefits of 3D-SOC design and backside interconnects for future high-performance systems](https://www.imec-int.com/en/articles/imec-highlights-benefits-3d-soc-design-and-backside-interconnects-future-high-performance)，2021
25. []{#ref-25}**研究通报** imec，[Imec mitigates thermal bottleneck in 3D HBM-on-GPU architectures using a system-technology co-optimization approach](https://www.imec-int.com/en/press/imec-mitigates-thermal-bottleneck-3d-hbm-gpu-architectures-using-system-technology-co)，IEDM 2025
26. []{#ref-26}**标准解读** imec，[A design-for-test standard for test access in 3D integrated circuits](https://www.imec-int.com/en/imec-magazine/imec-magazine-march-2020/a-design-for-test-standard-for-test-access-in-3d-integrated-circuits)，2020
