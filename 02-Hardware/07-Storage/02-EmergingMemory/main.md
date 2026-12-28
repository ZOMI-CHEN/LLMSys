<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.2 新型 AI 存储架构 (DONE)

大模型读一段提示词和生成一段回答，用的是同一套权重，访问显存的方式却很不同。处理提示词时，模型可以同时为多个位置做线性投影，读进来的一块权重能用很多次。生成回答时，下一个 token 依赖上一步的结果。若同时服务的请求很少，片上又留不住这些权重，每生成一个 token 就得从显存重读一遍。

随着模型规模扩大、上下文变长，存储系统要在有限的功耗下，既能装下更多数据，又能及时把它们送到计算单元。@fig-routes 所示的四条路线，分别从加宽接口、缩短传输距离、减少重复搬运和扩大近端容量入手。

![AI 存储墙与四种硬件组织方式](images/memory-routes.png){#fig-routes width=100%}

## HBM4/4E 与定制化 HBM

模型已经全部放进显存，为什么计算单元还会等数据？以注意力层的一次线性投影为例，输入向量可以在片上反复使用，算出不同的输出分量却需要读取权重矩阵的不同部分。计算单元加倍，每一轮就能同时算出更多分量，前提是显存也能同时送来更多权重。

高带宽内存（High Bandwidth Memory，HBM）把多片 DRAM 叠在加速器（xPU）旁边，利用封装内的短连线，让大量数据位同时传输。这样，设计者就能分别调整**一颗堆栈能存多少数据**和**每秒能向 xPU 送出多少数据**。

例如，@fig-hbm-products (a) 中三星 HBM4E 样品的“12 层”，指的是 12 片存放数据的 DRAM 裸片（Core Die）。它们共用下方的逻辑底座（Base Die）。在 SK hynix 的封装示意图 @fig-hbm-products (b) 中，各层数据沿硅通孔（TSV）和微凸点下到底座，再横穿中介层送往 xPU。多叠一片 DRAM，可以增加容量，最后这段接口的宽度却保持不变。

![(a) Samsung 12 层 HBM4E 样品 [[1]](#ref-1) [[2]](#ref-2)　(b) SK hynix 的 MR-MUF 堆叠与连接示意，首尔经济新闻 [[3]](#ref-3)](images/hbm-products.png){#fig-hbm-products width=100%}

### HBM 容量与带宽演进

比较 @fig-hbm-bars 前两行，三星 HBM3E 和 HBM4 的蓝色容量条一样长，绿色带宽条却相差一倍多。两款产品都叠了 12 层，每层 24 Gbit，合计 36 GB。对照两代产品的接口参数 [[4]](#ref-4) [[5]](#ref-5)，数据线从 1024 根增至 2048 根，每根线的速率从 9.2 提到 11.7 Gb/s。按每字节 8 bit 换算，HBM4 单栈理论带宽接近 3 TB/s，是前者的 2.54 倍。

![Samsung 单堆栈标称容量与理论单向带宽。表中给出位宽和每引脚速率，HBM4E 取送样工作点 [[1]](#ref-1) [[4]](#ref-4) [[5]](#ref-5)](images/hbm-bars.png){#fig-hbm-bars width=100%}

HBM4E 样品 [[1]](#ref-1) 保持 2048 bit 位宽，把每引脚速率提高到 14 Gb/s，单栈带宽达到 3.584 TB/s。与此同时，每层密度增至 32 Gbit，整栈容量从 36 GB 增至 48 GB。对装有八颗堆栈的系统，前一项改进能缩短读取同一批权重的时间，后一项则多出 96 GB 空间，可以容纳更多请求的 KV Cache，或留给训练时反复更新的优化器状态。

读取一块权重时，能用上多少带宽，取决于有多少条通道同时工作。在 @fig-hbm-section 的剖面中，数据先从上层 DRAM 向下汇到底座，再沿硅中介层上的走线横向送到处理器。在底座放大图中，物理接口（PHY）周围标着 CHa 到 CHp，分别对应 16 个通道。按 Micron 的通道表 [[6]](#ref-6)，HBM3E 的 1024 根数据线分给这 16 个通道，每个通道占 64 bit。HBM4 将通道数增至 32 个，每个通道仍分成两个 32 bit 伪通道。

![HBM 底座、堆栈及通向处理器的中介层布线。图示为 16 通道、1024 I/O 的封装，SK hynix，Hot Chips 38，第 2 页局部 [[7]](#ref-7)](images/hbm-section.png){#fig-hbm-section width=100%}

仍以投影矩阵为例。按每引脚 11.7 Gb/s 计算，单个 64 bit 通道的理论带宽只有 **93.6 GB/s**。如果同时参与投影的计算块恰好都从同一通道取数，它们就得分享这 93.6 GB/s。把权重分片交错放到不同通道，控制器才能并行读出它们。单栈的 3 TB/s，正是 32 条通道都忙起来时的总和。

更多通道也要占用更多芯片边缘和中介层走线。若凸点间距与布线层数不变，多颗堆栈围绕同一 xPU 布置时，往往要扩大封装，才能同时容纳数据线、供电和其他芯粒。功耗同样敏感。八栈都以 3.584 TB/s 传输时，每 bit 的接口能耗只要增加 0.1 pJ，封装内就会多出约 23 W 的热负荷。

### Custom HBM 与逻辑底座

通道越多，xPU 上就要有越多逻辑来跟踪各个存储体的忙闲、安排读写和刷新。其中不少决定只涉及一颗堆栈内部的状态。例如，一个存储体正在刷新，另一个已经准备好读数据，安排后者先读就不需要知道其他堆栈在做什么。这部分工作可以移到 HBM 的逻辑底座。

底座与上层 DRAM 分开制造，可以单独选用适合数字逻辑的工艺。三星 HBM4E 样品 [[1]](#ref-1) 就采用了 4 nm 逻辑底座，为接口和测试电路之外的功能腾出了空间。三星展示的定制化 HBM（Custom HBM，cHBM）[[8]](#ref-8) [[9]](#ref-9) 就利用了这部分空间。@fig-foundry 中的两种方案都保留了橙色的 HBM4 Core，定制方案将它下方的标准底座换成了蓝色的定制底座。放大图中，定制底座既有管理上层 DRAM 的控制器（Mem. Ctrl），还可以加入扩容逻辑，接入基板上的额外存储器（Extended Memory）。

![标准 HBM4 与采用逻辑工艺的定制底座，Samsung Foundry [[10]](#ref-10)](images/chbm-foundry.jpg){#fig-foundry width=100%}

以读取一块权重为例。在 @fig-custom (a) 的标准方案中，xPU 上的内存控制器（Memory Controller，MC）要选定存储体（Bank），判断目标行是否已经打开，再按 DRAM 时序发出命令。底座负责将命令送到相应的裸片。

![(a) 标准 HBM 与 (b) 一种控制器下移的定制方案，依据 Samsung 的底座架构报告 [[11]](#ref-11)](images/custom-hbm.png){#fig-custom width=100%}

换成 @fig-custom (b) 的定制方案，xPU 只需把面向这颗堆栈的读请求送上裸片间互联（Die-to-Die，D2D）。具体先服务哪个 Bank、何时插入刷新，都由底座上的控制器安排。跨堆栈的数据分配仍由 xPU 统筹，两端还要约定请求队列满时如何暂停发送、出错后怎样上报。

这项调整首先改变的是芯片面积分配。@fig-floorplan 中蓝色的 HBM Ctrl 移到 TSV PHY 旁，xPU 原来放控制器的位置变成了可供其他逻辑使用的区域（Reclaimed Area）。底座则多了一组队列和控制电路，产生的热量要从 DRAM 下方导出去。至于那块权重，它仍要完整地跨过中介层。

![控制器迁移前后的 xPU 与底座平面图，Samsung，Hot Chips 38，第 13 页局部 [[11]](#ref-11)](images/mc-layout.png){#fig-floorplan width=100%}

要让跨片传输的字节数也降下来，就得让底座处理一部分数据。例如，xPU 需要的是多行向量逐元素相加的结果。如果在底座增加处理单元（PE），就可以在本地读出各行、完成归约，只把一行结果送回去。DRAM 内部仍要读完全部输入，节省的是底座到 xPU 这一段的流量。这也是 @fig-options (a) 和 @fig-options (b) 的区别。cHBM 和 aHBM 都通过 D2D 连接 xPU，aHBM 的紫色方框里多了一个能就地处理数据的 PE。

![Samsung 的三种设计方向。(a) cHBM 下移控制器，(b) aHBM 在底座增加处理单元，(c) zHBM 分布式布置垂直端口，层数示意 [[11]](#ref-11)](images/hbm-options.png){#fig-options width=100%}

但如果矩阵乘需要每一个权重，底座就不能先把多行合成一行。即便控制器已经下移，这些数据仍要从阵列各处汇集到边缘，再送到 xPU 内部的计算块。此时，缩短传输距离比继续往底座里加功能更直接。

在 @fig-zhbm 的俯视图里，传统堆栈的 Bank 分列在中央 TSV 区两边，离得远的 Bank 也得把数据送到这条狭长的区域。zHBM 将端口分散到各组 Bank 附近。再看封装剖面，黄色连线从存储层向下穿过中间层（Interlayer），直达绿色的 xPU。这样，整个重叠面都能用来布置 I/O，代价是上下两层的供电和散热要一起设计。

![从集中式 TSV 区域到分布式垂直 I/O，Samsung，Hot Chips 38，第 22 页局部 [[11]](#ref-11)](images/z-io.png){#fig-zhbm width=100%}

这样看，cHBM 主要改变控制器放在哪里，aHBM 进一步改变哪些数据需要送出去，zHBM 则改变数据到达计算单元的路径。这三个名称来自三星的技术报告。SK hynix 的技术路线 [[12]](#ref-12) 也将接口代际和客户定制分开讨论。同样标着 HBM4E 的产品，控制器的位置和底座上的功能可能不同。

## 3D DRAM 与垂直集成

即使 HBM 接口足够快，一块权重从芯片边缘走到远端的计算单元，仍会占用片上网络。若许多计算单元同时取数，拥塞就可能从封装接口转移到芯片内部。把 DRAM 与计算逻辑直接叠在一起，目的就在于让各个计算区域都能就近读到自己的数据。

这里容易混淆的是“叠”的对象。@fig-levels (a) 把多片 DRAM 叠成 HBM，@fig-levels (b) 把 DRAM 和使用它的计算逻辑叠在一起。@fig-levels (c) 则深入一片 DRAM 内部，在不同高度制造存储单元，解决的是单位面积能存多少位的问题。

![(a) HBM 封装、(b) 裸片级垂直集成与 (c) 单元级堆叠](images/dram-levels.png){#fig-levels width=100%}

### 3D DRAM 硬件架构

把一层投影矩阵按输出维度切成四份，交给四个计算块（Compute Tile）。它们可以共用同一个输入向量，却各自需要不同的权重。在 @fig-tile-io (a) 的布局中，四个 Bank 即使同时读完，数据也要先汇到边缘接口，再经片上网络分送给四个 Tile。只要其中一份迟到，下一道需要完整输出的运算就得等。

![同一组 Bank 与 Tile 的(a) 侧向供数和 (b) 垂直供数，示意两种端口布局](images/tile-io.png){#fig-tile-io width=100%}

@fig-tile-io (b) 把存储裸片和计算裸片面对面连接，让每个 Tile 都有一组通往附近 Bank 的短连线。原来集中在芯片边缘的端口可以铺到整个重叠面上。设计者由此可以增加并行线数、降低单线速率，还能把片上网络留给真正需要共享的输入向量。

这种布局有一个前提。把同一矩阵的四个分片都放进 Bank 0，另外三组垂直连线就会闲着。只有把分片分别放到对应 Tile 附近，硬件提供的四条短路径才能一起工作。矩阵怎么切、切完放在哪里，直接决定了垂直互联能省下多少等待。

### 典型 AI 芯片与存储产品

小批量解码很适合观察这种取舍。每一步都要读很多权重，读进来却只能给少量请求共用。把经常访问的分块放到计算单元下方，可以加快读取，但一片逻辑裸片下面能放的 DRAM 有限。

以 d-Matrix 的 Raptor 为例，@fig-raptor-card (a) 中每个 Chiplet 有 4 GB 近端 DRAM，读带宽为 12.5 TB/s。八个 Chiplet 同时读取本地数据，整卡合计可达 **100 TB/s，容量却只有 32 GB**。四张卡组成一个计算托盘。在 @fig-raptor-card (b) 的 NVLink Fusion 集成方案 [[13]](#ref-13) 中，跨卡交换数据还得经过互联网络，不能按卡内的 100 TB/s 估算传输时间。

![(a) 从 Chiplet 到机架的配置，d-Matrix 与 Meta，Hot Chips 38，第 13 页 [[14]](#ref-14)　(b) Raptor 计算托盘、NVLink 交换托盘和 MGX 机架方案，d-Matrix，经 DIGITIMES [[15]](#ref-15)](images/raptor-system.png){#fig-raptor-card width=100%}

为了容纳其余权重，Raptor 还在同一封装里放入了容量更大的 LPDDR5X。Nair 等的早期硅片论文 [[16]](#ref-16) 描述了每卡 2 至 4 个多芯片模块（MCM）的设计。每个模块里，4 个 Chiplet 还连着 **8 颗 LPDDR5X-9600，合计 128 GB**。图中的八芯粒配置因此另有 256 GB 存放模型参数和 KV Cache。若每一步都得临时从 LPDDR5X 取回同一块权重，解码速度就会受这条较慢的路径限制。

再看 100 TB/s 来自哪里。@fig-raptor-package (a) 中，计算逻辑位于定制 DRAM 上方，两者直接相连。@fig-raptor-package (b) 的硅片截面上有两排大小不同的凸点。权重通过上方间距仅 36 μm 的微凸点进入逻辑裸片，下方较大的 C4 凸点连接封装。这样，计算裸片的一面可以密集取数，另一面靠近散热器。

![(a) d-Matrix Raptor 封装分解，The Next Platform [[17]](#ref-17)　(b) 芯片定位与 X 射线截面，Nair 等，图 1 [[16]](#ref-16)](images/raptor-package.png){#fig-raptor-package width=100%}

要让这么多连接同时工作，还得把它们分给足够多的计算单元。沿 @fig-raptor-arch 的箭头逐级放大，一个 Chiplet 的逻辑裸片分成 4 个 Gang，每个 Gang 又分成 4 个 Slice。每个 Slice 里，排成四行四列的黄色方块各代表一个带权重缓冲的张量引擎（Tensor Engine，TE），下方还有一个 SIMD 核。这样算下来，逻辑侧共有 256 个 TE，存储裸片则有 840 个物理 Bank。

![Raptor 的逻辑与 DRAM 堆叠，以及 Gang、Slice、TE 和 Bank 的组织，Nair 等，图 4 [[16]](#ref-16)](images/raptor-arch.png){#fig-raptor-arch width=100%}

每个 TE 都有自己的一条权重通道。以 @fig-bank 中的虚线框为例，Bank 0、1、2 通过 Channel 0 把数据送进 Weight Buffer 0。每条通道占用三个 Bank，256 条通道就用去 768 个，余下 72 个用作备件。另一份操作数走的是共享路径。论文第 IV-A 节描述了输入激活如何从 Slice 的 SRAM 分发给各个 TE。于是，同一个 Slice 内的 16 个引擎既能共用输入向量，又能各自并行读权重。

![三个 Bank 对应一个通道，通道直达独立的权重缓冲，Nair 等，图 5 [[16]](#ref-16)](images/raptor-bank.png){#fig-bank width=100%}

三个 Bank 一次能并行读出 96 B，TE 却按 128 B 接收。在 @fig-block 下方的两张表里，每格代表 32 B，四个粉色格子正好组成一个传输块。在 @fig-block (a) 中，它们分散在不同列，控制器要在 192 B 缓冲里移位拼接。在 @fig-block (b) 的 Stream Blocking 布局中，三个粉色格子在同一列（Column 1）对齐，一次就能读出 96 B。剩下的 32 B 与另外两个块的尾部共用一列（Column 3），可以一起读入缓存。顺序读这三个块时，只需额外读一次就能补齐三份数据。

![(a) 普通列错位与 (b) Stream Blocking 的布局，Nair 等，图 6 [[16]](#ref-16)](images/raptor-block.png){#fig-block width=100%}

这也解释了整卡带宽的测试条件。@fig-raptor-limits (a) 的橙线对应每通道三个 Bank。DRAM 在 700 MHz 下连续读完整行时，多个传输块分摊了一次行激活的开销，平均每个 128 B 块约需 2.5 ns，整卡约 **105 TB/s**。这与系统图标出的 100 TB/s 相符，却不能用来估算随机跳到另一行后首块数据要等多久。

![(a) 连续传输时间与带宽　(b) I/O 能耗　(c) 两层的模拟温度分布，Nair 等，图 9、10、12 [[16]](#ref-16)](images/raptor-limits.png){#fig-raptor-limits width=100%}

带宽相同，接口的耗电量还会随数据变化。相邻两次传输中，取值发生变化的位越多，需要翻转的信号线就越多。@fig-raptor-limits (b) 的实测采用 500 MHz、只读、突发长度 BL128，两路供电分别为 2.5 V 和 1.1 V。8 个 Bank 活跃时，从每位都翻转的最坏输入出发，采用类似数据总线反转（DBI）的流式编码，翻转率降至 40%–48%。I/O 能耗随之从 0.455 降至 0.376 pJ/bit，按读数复算下降 17.4%，论文概括为约 **18%**。

垂直堆叠缩短了连线，也把 DRAM 放到了计算热点旁边。@fig-raptor-limits (c) 是**热模型结果**。每个 Chiplet 约 106 W、环境温度 35 °C、优化散热器热阻 0.10 °C/W 时，TE 阵列热点约为 92 °C。沿裸片中心截线，DRAM 层平均比逻辑表面低约 3.5 °C。逻辑层朝向散热器，热量可以从上方导出。估算高温刷新开销时，直接套用计算层的最高温度就会失真。

垂直连接还让存储和逻辑可以各自选择制造工艺。把 DRAM 嵌入逻辑芯片时，存储单元要做得密、能长时间保持数据，控制和接口电路却需要速度更快的逻辑晶体管。把两种电路做在同一片晶圆上，工艺选择就得兼顾两边。

西安紫光国芯团队的 SeDRAM 把两片晶圆分开制造，再将对应区域混合键合。看 @fig-sedram (a) 下方，两列存储阵列之间的触点与逻辑裸片上的触点一一对齐。两片晶圆面对面贴合后，阵列就能就近接入逻辑电路。@fig-sedram (b) 展示了一个 LPDDR4/4X 实例，沿晶圆旁的引线放大，能看到存储层的 1 Gbit 单元和逻辑层的 A、B 两个通道。

![(a) SeDRAM 阵列与逻辑　(b) 晶圆及版图，Wang 等，图 1、15，组合排版，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) [[18]](#ref-18)](images/sedram-bond.png){#fig-sedram width=100%}

以其中一个 1 Gbit 单元为例，8 个 128 Mbit 阵列块各有独立的行列地址、读写控制和 128 bit 数据线。每根线每秒只需传送约 2.66 亿次，八块并行就能提供约 34 GB/s。这里的带宽主要来自同时工作的接口数量。

再叠一层阵列，远端数据就要穿过靠近逻辑的那一层。@fig-minitsv 中，混合键合连接相邻表面，mini-TSV 则贯穿中间裸片。VLSI 2023 论文与厂商公告 [[19]](#ref-19) [[20]](#ref-20) 给出的多层原型指标为 135 GB/s/Gbit 和 0.66 pJ/bit。前一个数字按存储密度归一化，和 Raptor 整卡带宽的统计范围不同。

![SeDRAM 多层阵列中的混合键合与 mini-TSV，西安紫光国芯 [[20]](#ref-20)](images/sedram-tsv.jpg){#fig-minitsv width=100%}

:::::: {.callout-note collapse="true" title="SeDRAM 工艺代次与阵列层数"}

@fig-roadmap 标出 SeDRAM 的技术代次。两层阵列若共用已饱和的逻辑端口，多叠一层能扩容，却不能给乘加单元多送数据。

![SeDRAM 工艺与产品路线，西安紫光国芯 [[21]](#ref-21)](images/sedram-roadmap.png){#fig-roadmap width=100%}

::::::

机器人相机连续送帧，前一层的输出很快就会成为下一层的输入。怎样减少特征图往返板上内存的功耗？

Winbond 的 CUBE（Customized Ultra-Bandwidth Elements）[[22]](#ref-22) [[23]](#ref-23) 将存储器集成到 SoC 附近。在 @fig-cube (a) 的堆叠方案中，SoC 经微凸点访问存储层，TSV 和 C4 凸点连接基板。特征图仍要写入和读出，但这段往返可以留在封装内。

![(a) CUBE 与 SoC 的一种堆叠剖面 [[22]](#ref-22)　(b) 容量与带宽的设计范围，Winbond 产品资料第 1 页 [[24]](#ref-24)](images/cube-stack.png){#fig-cube width=100%}

对反复处理大幅特征图的加速器，容量决定能留下多少特征图，带宽决定下一层能多快读完它们。在 @fig-cube (b) 中，横轴表示容量，纵轴表示带宽。沿红色箭头看，增加堆叠规模可以同时扩展两者。厂商列举的 CUBE 典型配置容量超过 8 GB、带宽超过 1 TB/s。实际能铺开多少并行通路，还取决于可用面积。

电池供电的摄像头只要能按帧率处理图像，就更关心连续运行时的功耗。CUBE-Lite 省去了独立的 LPDDR PHY。早期产品资料 [[24]](#ref-24) 列出 8–16 GB/s 的带宽范围，2026 年 11 月发布公告 [[25]](#ref-25) 给出的具体工作点是最高 8 GB/s、约 70 mW。

### 新型 DRAM 存储单元

如果封装里已经没有空间再叠一片 DRAM，继续增加容量就得从单元本身入手。传统 DRAM 在平面上重复排列存储单元，每个单元用一个选通晶体管连接电容与位线。@fig-cell (a) 中的垂直沟道晶体管（VCT）把沟道竖起来，缩小晶体管的平面占地。三星在 ISSCC 2026 展示的 16 Gbit 实例 [[26]](#ref-26) 采用了这种思路，存储节点仍可排在同一层。

![(a) 常规单元与 Samsung VCT，ISSCC 2026，经 SemiWiki [[26]](#ref-26)　(b) 垂直位线连接多层单元，Kioxia [[27]](#ref-27)](images/cell-stack.png){#fig-cell width=100%}

另一种做法是让同一块平面上方容纳多层独立的存储节点。在铠侠的研究结构 @fig-cell (b) 中，同一根垂直位线（VBL）连接着不同高度的单元，字线（WL）可以分别选通它们。前一种方案缩小了单个晶体管在平面上的投影，后一种则在同一投影范围内增加了可分别读写的电容。Kang 等的综述 [[28]](#ref-28) 指出，层数增加后，深孔加工、层间一致性和读出可靠性仍会限制实际密度。

## 大容量 SRAM 与 3D SRAM

把 DRAM 叠到计算单元附近，可以缩短每次读取的距离。小批量解码时，相邻两步要用的往往是同一块权重。如果矩阵乘结束后能把它留在计算单元旁的静态随机存储器（SRAM）里，下一步就能省去一次 DRAM 访问。

难处在于，SRAM 每存一位数据都要占用更多硅面积。把更多面积分给权重，留给计算单元、激活和中间结果的空间就少了。要让有限的 SRAM 发挥作用，得先弄清楚由谁反复使用这块数据，两次使用之间又隔了多久。

### SRAM-centric AI 芯片

仍以按输出维度切分的投影矩阵为例。负责同一组输出的核心，每一步都要用到同一组权重。只要把权重和计算任务一起分给各个核心，后续每一步就只需把新的输入向量送过去，权重可以留在原地。

Cerebras 将这种分工扩展到整片晶圆。@fig-wse (a) 中的 WSE-3 有约 90 万个核心，共 44 GB SRAM。早期架构图 @fig-wse (b) 展示了这类晶圆如何分配存储空间。沿引线看，绿色网格中的一格是一颗裸片，放大后是由许多 Tile 组成的红色网格。再放大一个 Tile，才看到并排的路由器和计算单元，本地 SRAM 就在计算单元内。

![(a) WSE-3 晶圆实物，Cerebras，经 TIME [[29]](#ref-29)　(b) Cerebras 在 WSE-2 时期展示的网格结构，经 Tom’s Hardware [[30]](#ref-30)](images/wse-scale.png){#fig-wse width=100%}

这样，每个核心就在原地读取自己的权重，网格负责传递共享输入和计算结果。处理单元（PE）通过网格与邻居相连，具体连接方式见 Cerebras SDK [[31]](#ref-31) 中的示意图 @fig-wafer (a)。一个 PE 无法直接读取邻居的 SRAM。若两个 PE 需要同一份输入，数据可以经 @fig-wafer (b) 中的 Fabric Router 转发，接收端再交给本地处理器或写入自己的 SRAM。

![(a) 晶圆上的 PE 网格　(b) 路由器、处理器与本地存储，Cerebras SDK [[31]](#ref-31)　(c) WSE-3 单核资源，Jiahan Xie [[32]](#ref-32)](images/wse-pe.png){#fig-wafer width=100%}

分配任务时，单个 PE 能用的空间只有 @fig-wafer (c) 中的 **48 KB**，按 SDK 的内存布局 [[33]](#ref-33)，代码、数据和栈都要占用它。按每 KB 为 1024 B 计算，90 万份本地存储合计约 44.2 GB。Cerebras [[34]](#ref-34) 报告的 **21 PB/s** 也来自大量核心同时读取各自的 SRAM。若权重集中在少数核心上，再逐份发给其他核心，瓶颈就会转移到这些核心的发送端口。

若分块放不下，跨系统通信可能抵消本地读取的收益。Cerebras 在 Hot Chips 2026 披露的 CS-6 路线 [[35]](#ref-35) 计划用堆叠 DRAM 扩容，前面的实物与规格均对应 WSE-3。

@fig-sram-products 对比两种取数办法。@fig-sram-products (a) Groq 把读数时刻排进计算流水，@fig-sram-products (b) d-Matrix Corsair 用板上内存为片上 SRAM 换入权重。

![(a) Groq 处理器裸片图，Цифровой океан [[36]](#ref-36)　(b) d-Matrix Corsair 整卡，Pathfounders [[37]](#ref-37)](images/sram-products.png){#fig-sram-products width=100%}

@fig-slices (a) 的每个 Tile 兼有访存和计算单元。@fig-slices (b) 的 Groq TSP 将同类单元集中成列。指令沿蓝色箭头下发，数据沿灰色箭头横穿存储列和计算列。

![(a) 二维 Tile 网格与 (b) 按功能划分的切片，Abts 等，ISCA 2020，图 1 [[38]](#ref-38)](images/groq-slices.jpg){#fig-slices width=86%}

@fig-groq (a) 的 Groq TSP 中，220 MB SRAM 分布在向量单元两侧，外侧是矩阵乘单元。已知传输拍数，编译器就能从乘加时刻倒推读数时刻。若专家地址要等路由结果出来才能确定，可提前排程的时间就短得多。

[]{#fig-corsair}

![(a) Groq TSP 的存储分区与执行单元，Groq 2020 年资料，经 Cambrian AI Research [[39]](#ref-39)。(b) Corsair 的片上 SRAM、板上 LPDDR5 与卡间接口，d-Matrix，经 Vik’s Newsletter [[41]](#ref-41)](images/sram-feed.png){#fig-groq .lightbox width=92%}

@fig-groq (b) 中 d-Matrix Corsair 的两个封装各有 4 个 Chiplet。8 个 Chiplet 共用板上最多 256 GB、400 GB/s 的 LPDDR5，片上 SRAM 合计仅 2 GB，标称聚合带宽却达 150 TB/s [[40]](#ref-40) [[41]](#ref-41)。

例如，把 1 GB 权重从 LPDDR5 搬进 SRAM，即使跑满 400 GB/s 也要 2.5 ms。此后若能在本地连续用十步，每步平均只分摊 0.25 ms 的搬入时间。若每一步都要换一批权重，这 2.5 ms 就得反复支付，再快的 SRAM 也消除不了首次装入的等待。

这种复用也发生在流式语音和视觉处理中。语音模型可以把上一段音频的循环状态留给下一段，图像卷积可以保留相邻几行像素供下一个窗口使用。小批量解码中，AWS 公布的 Trainium3SR [[42]](#ref-42) 也利用大容量片上 SRAM 加速 Decode，与 Trainium3 配合。

### SRAM Chiplet 与垂直堆叠

有时，SRAM 只要能多容纳一块权重，就能让计算和搬运同时进行。如果缓冲区只够放一块权重，计算单元必须用完它，搬运单元才能覆盖这块空间。有两块缓冲时，计算单元在读第一块，搬运单元就能开始填充第二块。

这块新增的 SRAM 放在哪里，会影响下一批数据能否及时到达。@fig-sram 中，同片扩容要和计算阵列争面积，横向增加独立裸片要经过片间接口，垂直堆叠则把布线和散热问题带到两片裸片的重叠区域。

![同一逻辑裸片内扩容、横向增加独立 SRAM Chiplet、垂直堆叠 SRAM](images/sram-layout.png){#fig-sram width=100%}

::: {.table-responsive}

| 物理组织 | 面积与容量扩展 | 带宽与能耗 | 封装约束 |
|---|---|---|---|
| 同片 SRAM | 扩容直接占用逻辑面积，可能挤掉计算阵列 | 本地连线短，跨区访问和大阵列漏电仍会耗能 | 无需增加裸片，容量受单片面积和良率限制 |
| 横向 SRAM Chiplet | 能独立选择工艺和片数，增加封装占地 | 访问新增容量要经过 D2D，两端 PHY 都会耗能 | 占用芯片边缘、凸点和中介层走线 |
| 3D SRAM | 利用逻辑上方或下方的面积，按重叠区扩容 | 密集短连线支持并行读写，局部功率密度上升 | 要协调键合间距、供电、测试和散热 |

:::

垂直堆叠可以在保留计算阵列的同时增加 SRAM。以 AMD Milan-X [[43]](#ref-43) [[44]](#ref-44) 为例，@fig-cache (a) 拆解照片里覆盖在 CPU 核心裸片（CCD）上方的硅，有一部分只是用来补齐高度的垫片（Shim）。真正扩展 L3 缓存的是 @fig-cache (b) 中通过铜互联接到 CCD 的那片 SRAM。

![(a) AMD 3D V-Cache 结构与 Tom Wassick 拆解图，经 Tom’s Hardware [[44]](#ref-44)　(b) 早期堆叠方案的连接剖面示意 [[43]](#ref-43) [[44]](#ref-44)](images/cache-section.png){#fig-cache width=100%}

物理上多了一片 SRAM，软件能否把它当作第二块缓冲，还要看**谁决定数据何时进出**。Milan-X 的 L3 由硬件自动填充和替换缓存行。AI 加速器若提供显式管理的 SRAM，编译器就能为两块权重指定不同的地址，安排交替读写。即便如此，也只有在当前计算结束前能搬完下一块，才能把等待完全隐藏起来。

除了铜互联，研究人员也在探索其他层间连接。Shiba 等在面向推理加速器的研究 [[45]](#ref-45) 中，用层间线圈的电感耦合传送数据，在 40 nm CMOS 测试芯片上验证了堆叠 SRAM 的读写和发射器的 0.40 V 工作点。这类试验回答了两层之间能否传送数据。要判断实际推理能快多少，还需知道它能容纳多大的分块，以及持续读取能否赶上计算进度。

**实验一　不同存储组织的容量与供数时间**

**目的。** 固定同一批解码请求，比较六种存储组织。先找出哪些能容纳完整工作集，再观察并发增加时，每步的访存时间和搬运能耗如何变化。

**配置。** 每套系统都有 8 个存储域，分别采用三代 HBM、3D DRAM、同片 SRAM 或 SRAM 与 3D DRAM 的组合。默认选择 HBM4E，总容量为 384 GB，带宽利用率为 75%，每步访存预算为 10 ms。

**假设。** 默认 Batch 为 8，上下文长 32K（1K 为 1024 个 token）。按十进制计，LLMSys-500B-A40 的权重占 **290.692 GB**。这里把约 501.385B 的主干（含融合投影）和 80B 的 N-gram 表都按理想 FP4 计，每两个参数共用 1 B。[7.1 的连续加载实验](../01-StorageModel/section.qmd#连续访问与数据搬移)中的 160 GB 只计 BF16 表，[7.5 冷启动](../05-ExpertStorage/section.qmd#fig-w-map)只分发 FP8 主干（约 501.38 GB），表另行部署。三处均未计量化尺度、对齐与副本。

同样算法下，LLMSys-50B 的 50.417B 主干加表共占 65.208 GB。两种模型均另留 8 GB 运行时空间。能耗系数为教学假设。曲线给出**单步访存时间下界**，实际输出一个 token 的时间（TPOT）还受计算、通信和调度影响。

[独立操作实验一](labs/limits.html) · [参数、推导与复算示例](labs/notes.html) · [计算代码](labs/memory.js)

<iframe src="labs/limits.html" title="实验一　存储组织的容量、有效带宽与搬运能耗" width="100%" height="1450" style="border:0"></iframe>

**工程结论**

1. 默认 MoE 需要 313.994 GB。从 HBM3E 换到 HBM4，带宽增加了，八栈容量却仍是 288 GB。这批请求依然放不下。
2. 换到 HBM4E，容量足够了。默认每步搬运 104.956 GB，至少需 4.881 ms，搬运能耗约 3.023 J。继续增大 Batch，容量能支持到 44，10 ms 的时间预算却只允许到 27。
3. 切换到 Dense，默认工作集降到 92.037 GB，刚好能用 96 GB SRAM 容纳。把 Batch 从 9 调到 10，随请求增加的状态就会用完剩余空间。

## HBF 与异构存储

实验一里，HBM4 的八个堆栈连 290.692 GB 的 MoE 权重都装不下。可在一次解码中，每个 token 只会用到一部分专家。那些很少用到的权重虽然不常占用带宽，却一直占着本可以留给活跃请求的 HBM 空间。

对这类长期不变、用到时可以整块读出的权重，有一种折中办法。把它们存进封装内的 NAND，让 HBM 负责频繁读写的状态，再设法让 NAND 在计算开始前送到下一块权重。这是高带宽闪存（High Bandwidth Flash，HBF）希望解决的问题。

容量上的吸引力很直观。12 层 HBM4E 样品的标称容量为 **48 GB**。开放计算项目（OCP）的 HBF 底座规范 v0.7.0 [[46]](#ref-46) 在表 3 中给出的 16 层 NAND 堆栈示例为 **512 GB**，按规范每 GB 为 2³⁰ B 换算，约为十进制 **550 GB**。一边是厂商样品，另一边是规范示例。能否用上这些额外容量，关键在于取回权重时要等多久。

### HBF 硬件架构

同样把权重存进 NAND，为什么要把闪存放进加速器封装？以读出一个矩阵分块为例，使用普通 NVMe SSD 时，host 软件提交块请求，命令经 PCIe 到达 SSD 控制器，再由控制器完成地址映射、纠错和多通道访问。即使数据能通过 DMA 直接送入加速器，仍要走完这条设备访问路径。

相比之下，访问本地 HBM 时，xPU 的内存控制器可以直接经宽并行 PHY 向 DRAM 发命令。@fig-access 中的第三条路径保留 NAND 的容量优势，把请求入口移到 xPU 旁边，由封装内的 UCIe（Universal Chiplet Interconnect Express）连接 xPU 和 HBF 底座。

![常规 HBM、PCIe SSD 与 OCP HBF 的典型访问路径。箭头表示请求与返回，省略中间缓存](images/access-routes.png){#fig-access width=100%}

缩短连接还不够。一次 NAND 读取需要等待阵列感测，后面的请求若只能排队等它完成，链路大部分时间都会空着。@fig-hbf-products (a) 展示了一种提高并行度的做法，把原本紧密排列的大阵列分成更多能独立工作的区域，让它们交替交付数据。

![(a) 从成本优先到带宽优先的 NAND 组织　(b) 16 层 HBF 的 TSV、微凸点、逻辑底座和 PHY，Sandisk Investor Day 2025，第 97、98 页局部 [[47]](#ref-47)](images/hbf-products.png){#fig-hbf-products width=100%}

各区域读出的数据沿 @fig-hbf-products (b) 中的 TSV 汇到底座，再经 PHY 和中介层送往处理器。Sandisk 当时提出的目标是在相近成本下提供 8 至 16 倍的容量，并接近 HBM 带宽。2026 年 Sandisk 与 SK hynix 公布的首版 OCP 技术规范 [[48]](#ref-48) 进一步明确了接口和通道组织。从计算单元实际收到的字节来看，这个目标能否实现，很大程度上取决于权重怎样分页、这些页又怎样分布到各条通道。

先看一页里的数据能用上多少。沿 @fig-hbf-path 的蓝色箭头，xPU 发出的读请求经 UCIe 进入底座。按底座规范 [[46]](#ref-46)，中间的控制器先查页缓冲。若命中，所需片段就能沿绿色箭头返回。若未命中，请求还要经过 NAND PHY，再沿橙色虚线所示的 TSV 到达上方的存储层。此时哪怕计算只需要几十个字节，也要等阵列完成感测，控制器将整页读入缓冲并完成纠错。

![HBF 读请求与数据返回路径，依据 OCP HBF v0.7.0 [[46]](#ref-46)](images/hbf-path.png){#fig-hbf-path width=100%}

再看有多少页可以一起读。@fig-ocp-base 中，每条通道有自己的 UCIe 链路、控制器和 NAND 侧 PHY，共享的是测试、修复等功能。一颗堆栈最多有 16 条通道。若一批请求都指向同一条通道，另外十五条即使空闲，也不能替它读取所连接的 NAND。

![HBF Base Die 的独立通道与共享管理模块，OCP v0.7.0，图 1 [[46]](#ref-46)](images/ocp-base.png){#fig-ocp-base width=100%}

以注意力层的 QKV 投影矩阵为例。@fig-stripe 上半部分把矩阵切成多个权重页。顺着 Page 0 的箭头往下看，整条蓝色横带才对应一个权重页，它横跨 CH0 至 CH15，每条通道里的小块各占 4 KB。这样布局，连续读一个权重页就能让 16 条通道一起工作。若请求在不同小块间随机跳转，每个 4 KB 只用 64 B，且页缓冲都未命中，那么即使所有通道都在忙，阵列读出的数据也只有 1/64 参加计算。这里 1 KB 按 1024 B 计。

![投影矩阵按页分散到多个 HBF 通道，OCP v0.7.0，图 47 [[46]](#ref-46)](images/ocp-stripe.png){#fig-stripe width=100%}

如果连续读取投影矩阵，下一页的地址已知，控制器可以提早把请求分散到各通道。换成稀疏专家，路由结果可能只选中一页中的部分权重。要拿到同样多的有效字节，页内利用率从 75% 降至 50% 时，读取的页数约增至 1.5 倍。

**页布局会改变能否按时交付。** 用[实验二](labs/tiers.html)的教学模型，Batch 为 12、上下文为 32K，每层 256 个路由专家中 224 个常驻 HBM，预取最多与 4 ms 本地工作重叠。只把页内利用率从 75% 降到 50%，单步访存时间就从 **9.278 ms 增至 12.881 ms**，越过 10 ms 预算。这里的 3.072 TB/s 是乐观的接口载荷上限，实际 NAND 供数不足或在途请求过少都会延长等待。

### HBM + HBF 异构架构

闪存适合成块读取，而解码中的 KV Cache 每一步都要追加数据。若这些小更新也走 NAND，就得先凑齐页，还要承担编程、擦除和写放大的开销。把两种存储器接到同一个 xPU 上，就可以让 HBM 接住频繁更新的状态，让 HBF 专门读取大块权重。

从 @fig-attach (a) 的多堆栈连接出发，将一侧换成 HBM，就得到 @fig-attach (b) 的候选布局。HBM 路径由控制器和宽并行 PHY 负责读写，另一条路径经 UCIe PHY 访问 HBF。两边可以独立发出请求，返回的数据仍要共用片上网络和计算单元附近的 SRAM。

![(a) 多个 HBF 堆栈接入 xPU，OCP v0.7.0，图 2 [[46]](#ref-46)　(b) HBM 与 HBF 共封装的候选俯视布局，数量和尺寸示意，非商用芯片版图](images/hbf-attach.png){#fig-attach width=100%}

**增加闪存首先要在封装里腾出位置。** 按规范列出的单栈尺寸 10.975 mm × 16 mm 估算，图中三颗 HBF 的投影面积约为 527 mm²，还没算间距和走线。中介层面积固定时，每多放一颗 HBF，都可能挤占 HBM 的位置，还要分走一部分芯片边缘、供电凸点和散热余量。若因此少接了 HBM，留给活跃状态的带宽反而会下降。

权重抵达 xPU 后，暂存在哪里也很关键。若能直接填入计算端的 SRAM，就不必经过 HBM。若要先写入 HBM，等计算时再读出来，同一批权重还会额外占用一次 HBM 写带宽和一次读带宽。

另一项容易低估的开销是等待数据返回期间要维持的请求数量。规范表 2–4 的最高档有 16 条 64 bit 通道，每线 32 GT/s，单向原始带宽为 4.096 TB/s。扣除协议开销，按 75% 效率得到的 **3.072 TB/s 是接口载荷上限**。只有 NAND 持续把数据送到底座，链路才有可能跑到这个速率。

假设读请求发出 20 μs 后才收到首批数据。在这 20 μs 内，一条满速链路可以送出 61.44 MB，相当于 15,000 个 4 KB 页。要让前一批数据传完时后一批正好接上，稳态下就要有这么多数据同时在途。硬件需要足够的队列和并行通道，程序也得提前知道下一批页的地址，才有机会把这些请求发出去。

同样是只读权重，有的地址容易提前确定，有的却要等上一道运算结束。视频扩散模型（Diffusion）每轮去噪都使用同一组权重，通常可以在计算当前分块时预取下一块。逐轮改写的潜变量和世界模型滚动更新的时序特征，则更适合留在可频繁写入的存储层。

MoE 的专家权重也很少改写，但哪几个专家会被选中，要等路由结果出来才知道。在 @fig-tiers 中，HBM 与 xPU 之间的双向箭头表示活跃的 KV Cache 可以随生成过程不断读写。HBF 路径则把读请求（Read）和返回的权重（Data）分开画出。若选中的专家只在 HBF 里，计算块就得等权重送到本地 SRAM 才能开工。把常用专家留在 HBM 可以减少这样的等待。多移一些专家到 HBF，又能腾出空间接纳更多请求。Hot Chips 38 的系统分析 [[49]](#ref-49) 比较了不同的部署方案。HBM 的剩余容量决定至少要移走多少权重，每一步的时间预算则限制了最多能移走多少。

![面向推理的分层放置示例。两条独立路径分别向片上 SRAM 提供活跃状态和只读分块](images/hbf-tiers.png){#fig-tiers width=100%}

**实验二　HBM + HBF 的扩容范围与延迟拐点**

**目的。** 从热力图上找出全 HBM 方案容量不足，而增加 HBF 后仍能在 10 ms 内完成单步访存的区域。

**配置。** 本地 HBM 固定为 320 GB、24 TB/s。另两种方案分别增加 host DRAM 或 HBF，外置容量均约为 549.76 GB，按规范示例的 512 GB、每 GB 为 2³⁰ B 换算。host 路径取 128 GB/s、每层启动等待 2 μs，HBF 初始取 3.072 TB/s、每层启动等待 20 μs。

**假设。** MoE 权重仍为 290.692 GB。默认 Batch 12、32K 上下文，每层 256 个路由专家中有 224 个常驻 HBM。实验按均匀路由估算访问量，不额外假定常驻专家更容易被选中。外置权重直达片上缓冲，页内利用率为 75%，每步最多能用 4 ms 本地工作掩盖外置读取。初始带宽取乐观的接口上限，启动时间与并发能力均为假设。

[独立操作实验二](labs/tiers.html) · [放置、重叠与带宽推导](labs/notes.html#tier) · [参数扫描](labs/check.cjs) · [模型交叉校验](labs/verify.py)

<iframe src="labs/tiers.html" title="实验二　HBM、host DRAM 与 HBF 的数据放置和延迟拐点" width="100%" height="1500" style="border:0"></iframe>

**工程结论**

1. 默认全 HBM 需要 321.644 GB，只差 1.644 GB。把每层 32 个专家移到外置层，共腾出 30.803 GB。走 HBF 的单步访存时间估算为 9.278 ms，走 host 路径约为 130.928 ms。
2. 固定页内利用率为 75%，取消预取与本地工作的重叠，时间增到 13.278 ms。与 @fig-stripe 后的低利用率情形对照，一种损失来自少了 4 ms 重叠，另一种来自多读了无用字节。
3. 切到 Batch 16、32K。每层留 224 个专家需要 11.658 ms，留 240 个降至 7.767 ms，留 247 个又超出容量。只有每层留 231 至 246 个，才能同时满足容量和时间两项约束。

## 总结与思考

回到开头那块反复读取的权重。沿 @fig-fit 逐行看，HBM 在封装内加宽接口，3D DRAM 把分片放到相应计算块下方。前者要让多个通道同时忙起来，后者要把权重排到负责消费它的计算块附近。若分块能留在 SRAM 中反复使用，下一轮就能省去一次外部读取。

最后两行还可以配合使用。以扩散模型为例，静态权重按页放到 HBF，反复更新的潜变量留在 HBM，多个图像块复用已调入 SRAM 的权重。若下一页的地址知道得太晚，腾出的 HBM 容量仍要以计算等待为代价。

![四种架构怎样改变权重的存放位置与交付方式，并给出判断收益的条件](images/architecture-fit.png){#fig-fit width=100% .lightbox}

这些设计的证据各有适用范围。Milan-X 的堆叠缓存是商用产品 [[43]](#ref-43)，三星 12 层 HBM4E 的指标来自厂商样品 [[1]](#ref-1)，多层 mini-TSV 数据来自研究原型 [[19]](#ref-19)。OCP v0.7.0 [[46]](#ref-46) 描述 HBF 接口，@fig-attach (b) 是候选布局，端到端时间还要给定页利用率和并发度才能估算。

**为什么芯片要把计算与存储放得更近，集群却把二者分开？** 答案取决于同一份权重要搬多少次，谁还要用它。

在**芯片与封装内**，@fig-raptor-arch 把 DRAM Bank 放到计算逻辑下方，缩短的是每次供数的连线，乘加仍由计算单元执行。比较能效时，还要计入额外逻辑的功耗和堆叠散热的代价。

在**节点与超节点内**，沿 [Grace 与 GPU 的连接](../01-StorageModel/section.qmd#fig-sm-gb)，活跃分片可以留在 HBM，后备数据经 C2C 从主存调入。[UnifiedBus 上的共享缓存](../06-KVStorage/section.qmd#fig-kv-m900)也扩大了可用容量。每次跨设备访问仍要核算带宽、延迟与一致性开销。

在**数据中心内**，模型仓库需要在推理节点退出后继续保留权重。把仓库放到共享存储池，扩容时就能只增加计算节点，让新副本从已有版本加载。代价出现在一批节点同时冷启动时，它们可能共用同一个出口。[下一节](../03-DistributedIO/section.qmd#fig-io-levels)沿这个出口追到存储服务器，看看计算、文件服务和介质分别能怎样扩展。

## 参考与引用

1. []{#ref-1}**产品公告** Samsung Electronics，[Samsung Electronics Begins Shipment of Industry-First HBM4E Samples](https://news.samsung.com/global/samsung-electronics-begins-shipment-of-industry-first-hbm4e-samples)，Samsung Global Newsroom，2026
2. []{#ref-2}**产品图片** Samsung Electronics，[삼성전자, 세계 최초 HBM4E 12단 샘플 출하](https://news.samsung.com/medialibrary/kr/photo/62513)，Samsung Newsroom Korea Media Library，2026
3. []{#ref-3}**技术报道** 강해령，[3년 뒤 등장할 'HBM4' 세 가지 포인트 체크하기](https://news.nate.com/view/20231004n16632)，서울경제，经 Nate News，2023
4. []{#ref-4}**产品资料** Samsung Semiconductor，[HBM](https://semiconductor.samsung.com/dram/hbm/)
5. []{#ref-5}**产品公告** Samsung Electronics，[Samsung Ships Industry-First Commercial HBM4 With Ultimate Performance for AI Computing](https://news.samsung.com/global/samsung-ships-industry-first-commercial-hbm4-with-ultimate-performance-for-ai-computing)，Samsung Global Newsroom，2026
6. []{#ref-6}**会议教程** Raghu Sreeramaneni，[Evolving Memory Architectures for AI](https://hc2026.hotchips.org/assets/program/tutorials/HC2026.MicronTechnology.RaghuSreeramaneni.v03.pdf)，Micron，Hot Chips 38，2026
7. []{#ref-7}**会议教程** Jaesik Lee，[Advanced Packaging for High Bandwidth Memory (HBM)](https://hc2026.hotchips.org/assets/program/tutorials/HC2026.SK%20hynix.Jaesik_FINAL1.pdf)，SK hynix，Hot Chips 38，2026
8. []{#ref-8}**新闻报道** 김민지，[HBM4로 돌아온 삼성전자, 차세대 cHBM·zHBM 등 언급하며 자신감(종합)](https://www.yna.co.kr/view/AKR20260210161600003)，연합뉴스，2026
9. []{#ref-9}**新闻报道** ZDNet Korea，[송재혁 삼성전자 CTO "커스텀 HBM으로 AI 메모리 벽 깬다"](https://zdnet.co.kr/view/?no=20260211122505)，2026
10. []{#ref-10}**技术文章** Samsung Foundry，[Advancing High-Performance Compute with Customized Foundry Logic-Memory Integration](https://semiconductor.samsung.com/news-events/tech-blog/advancing-high-performance-compute-with-customized-foundry-logic-memory-integration/)，Samsung Semiconductor，2026
11. []{#ref-11}**会议教程** Sangwook Han，[HBM Base Die: How HBM Will Evolve Using Advanced Logic Processes](https://hc2026.hotchips.org/assets/program/tutorials/HC2026.HBMBaseDie.SangwookHan.v20.pdf)，Samsung，Hot Chips 38，2026
12. []{#ref-12}**技术文章** SK hynix，[From HBM to eSSD: How SK hynix is charting the future of full-stack memory](https://news.skhynix.com/en/hbm-to-essd/)，2026
13. []{#ref-13}**厂商公告** d-Matrix，[d-Matrix Adopts NVIDIA NVLink Fusion Rackscale Infrastructure for Ultra-Low Latency AI Inference](https://www.d-matrix.ai/announcements/d-matrix-rackscale-nvidia/)，2026
14. []{#ref-14}**会议教程** Sudeep Bhoja、Aayush Ankit，[Raptor: The First 3D-DRAM Accelerator for Generative Inference](https://hc2026.hotchips.org/assets/program/tutorials/hc2026.dmatrix.SudeepBhoja.v3.0.pdf)，d-Matrix、Meta，Hot Chips 38，2026
15. []{#ref-15}**技术报道** DIGITIMES，[d-Matrix brings Raptor chips to Nvidia racks as falling token prices pressure GPU economics](https://www.digitimes.com/news/a20260910VL222/gpu-ai-inference-nvidia-dram-data-center.html)，2026
16. []{#ref-16}**会议论文** Prashant J. Nair 等，[Early Silicon of Raptor: The First 3D-DRAM Accelerator for Generative Inference](https://ramyadhadidi.github.io/files/dMatrix-Raptor-ISCA.pdf)，ISCA，2026
17. []{#ref-17}**技术报道** Jeff Burt，[Startup d-Matrix Will Pair Its Raptor Memory-Based XPU To Nvidia Rackscale Iron](https://www.nextplatform.com/compute/2026/09/10/startup-d-matrix-will-pair-its-raptor-memory-based-xpu-to-nvidia-rackscale-iron/5295601)，The Next Platform，2026
18. []{#ref-18}**期刊论文** Song Wang 等，[A True Process-Heterogeneous Stacked Embedded DRAM Structure Based on Wafer-Level Hybrid Bonding](https://www.mdpi.com/2079-9292/12/5/1077)，Electronics，2023，12(5)，1077
19. []{#ref-19}**会议论文** Song Wang 等，[A 135 GBps/Gbit 0.66 pJ/bit Stacked Embedded DRAM with Multilayer Arrays by Fine Pitch Hybrid Bonding and Mini-TSV](https://doi.org/10.23919/VLSITechnologyandCir57934.2023.10185427)，IEEE Symposium on VLSI Technology and Circuits，2023
20. []{#ref-20}**技术公告** 西安紫光国芯，[西安紫光国芯在VLSI 2023发表嵌入式多层阵列DRAM论文](https://www.unisemicon.com/index.php?c=show&id=378)，2023
21. []{#ref-21}**产品资料** 西安紫光国芯，[三维堆叠DRAM(SeDRAM)](https://www.unisemicon.com/wow_dram/qrsdram.html)
22. []{#ref-22}**技术白皮书** Winbond，[White Paper: Revolutionizing Edge AI Computing with CUBE](https://www.winbond.com/hq/support/online-learning/articles-item/White-Paper-Revolutionizing-Edge-AI-Computing-with-CUBE?__locale=en)
23. []{#ref-23}**产品公告** Winbond，[Winbond Introduces Innovative CUBE Architecture for Powerful Edge AI Devices](https://www.winbond.com/hq/about-winbond/news-and-events/news/2023_0927_winbond_innovative_cube_architecture_edge_ai.html)，2023
24. []{#ref-24}**产品资料** Winbond，[CUBE – Revolutionizing Edge AI Computing](https://www.winbond.com/productResource-files/CUBE%20Flyer.pdf)，2025
25. []{#ref-25}**产品公告** Winbond，[Winbond Introduces CUBE-Lite for Edge AI Applications](https://winbond.com/hq/about-winbond/news-and-events/news/2026_1104_winbond_cube_lite_edge_ai_applications?__locale=en)，2026-11-04
26. []{#ref-26}**技术讨论** Daniel Nenni，[ISSCC 2026 Samsung Electronics demonstrated a 16Gb DRAM](https://semiwiki.com/forum/threads/isscc-2026-samsung-electronics-demonstrated-a-16gb-dram.24808/)，SemiWiki，2026
27. []{#ref-27}**研究公告** Kioxia Corporation，[Kioxia Develops Core Technology that Will Allow the Practical Implementation of High-density, Low-power 3D DRAM](https://www.kioxia.com/en-jp/about/news/2025/20251212-1.html)，2025
28. []{#ref-28}**综述论文** Joon Young Kang 等，[Three-dimensional dynamic random-access memory beyond two-dimensional scaling limits](https://www.nature.com/articles/s44287-026-00347-x)，Nature Reviews Electrical Engineering，2026
29. []{#ref-29}**产品图片** TIME，[Cerebras Systems Wafer-Scale Engine 3](https://time.com/collections/best-inventions-2024/7094929/cerebras-systems-wafer-scale-engine-3/)，The Best Inventions of 2024，2024
30. []{#ref-30}**技术报道** Tom’s Hardware，[Cerebras Second-Gen Wafer Scale Chip: 2.6 Trillion 7nm Transistors, 850,000 Cores, 15kW of Power](https://www.tomshardware.com/news/cerebras-wafer-scale-engine-2-worlds-largest-chip-7nm-850000-cores)，2021
31. []{#ref-31}**开发文档** Cerebras，[Wafer-Scale Engine Architecture](https://sdk.cerebras.ai/computing-with-cerebras)，Cerebras SDK
32. []{#ref-32}**技术文章** Jiahan Xie，[Cerebras Systems and the Wafer-Scale Engine: Scaling AI by Making the Chip Bigger](https://jiahanxie353.github.io/posts/cerebras-wse/)，2026
33. []{#ref-33}**开发文档** Cerebras，[Architecture Notes](https://labs.cerebras.ai/reference/architecture/)，Labs SDK
34. []{#ref-34}**技术文章** Sarah Chieng、Halley Chang，[How Cerebras serves GPT-5.6 Sol at up to 750 tokens per second](https://www.cerebras.ai/blog/how-cerebras-serves-gpt-5-6-sol-at-up-to-750-tokens-per-second)，Cerebras，2026
35. []{#ref-35}**技术文章** Jessica Liu，[Ultrafast Frontier Inference: Cerebras Deep Dive at Hot Chips 2026](https://www.cerebras.ai/blog/ultrafast-frontier-inference-cerebras-deep-dive-at-hot-chips-2026)，Cerebras，2026
36. []{#ref-36}**技术文章** Цифровой океан，[Как работает новый процессор LPU от GROQ](https://digitalocean.ru/n/novyj-yazykovoj-processor)，2024
37. []{#ref-37}**新闻报道** Pathfounders，[Generative AI chipmaker d-Matrix hits $2bn valuation with $275m Series C](https://pathfounders.com/p/d-matrix-2bn-valuation)，2025
38. []{#ref-38}**会议论文** Dennis Abts 等，[Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads](https://doi.org/10.1109/ISCA45697.2020.00023)，ISCA，2020
39. []{#ref-39}**技术文章** Karl Freund，[The Cambrian AI Landscape: GROQ](https://cambrian-ai.com/the-cambrian-ai-landscape-groq/)，Cambrian AI Research，2021
40. []{#ref-40}**产品资料** d-Matrix，[d-Matrix® Corsair™ Performance and Efficiency for AI Inference in Datacenters](https://d-matrix.ai/pdf/d-Matrix-Corsair-Product-Brief-FINAL.pdf)，2024
41. []{#ref-41}**技术文章** Vikram Sekar，[How d-Matrix's In-Memory Compute Tackles AI Inference Economics](https://www.viksnewsletter.com/p/d-matrix-in-memory-compute)，Vik’s Newsletter，2025
42. []{#ref-42}**产品资料** Amazon Web Services，[AWS Trainium](https://aws.amazon.com/ai/machine-learning/trainium/)
43. []{#ref-43}**技术资料** AMD，[AMD 3D V-Cache™ Technology](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html)
44. []{#ref-44}**技术报道** Mark Tyson，[Epyc AMD Milan-X Delidding Reveals Intricate 3D-Stacked Design (Updated)](https://www.tomshardware.com/news/epyc-amd-milan-x-delidding-reveals-a-surprising-lack-of-separate-silicon-shims)，Tom’s Hardware，2022
45. []{#ref-45}**会议论文** Kota Shiba、Tatsuo Omori、Mototsugu Hamada、Tadahiro Kuroda，[A 3D-Stacked SRAM Using Inductive Coupling Technology for AI Inference Accelerator in 40-nm CMOS](https://tsys.jp/aspdac/2021/program/program_abst.html)，ASP-DAC 2021，2A-4，[DOI](https://doi.org/10.1145/3394885.3431642)
46. []{#ref-46}**架构规范** Chinnakrishnan Ballapuram、Dongsop Lee，[HIGH BANDWIDTH FLASH (HBF™) HIGH-LEVEL BASE DIE SPECIFICATION](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)，Open Compute Project，v0.7.0，2026
47. []{#ref-47}**投资者报告** Sandisk，[Sandisk Investor Day 2025](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/corporate/Sandisk-Investor-Day_2025.pdf#page=98)，第 97–98 页，2025
48. []{#ref-48}**联合公告** Sandisk、SK hynix，[Sandisk and SK hynix Advance Global Standardization of High Bandwidth Flash with Release of First OCP Technical Specification](https://www.sandisk.com/company/newsroom/press-releases/2026/2026-08-03-Sandisk-and-sk-hynix-advance-global-standardization-of-hbf)，2026
49. []{#ref-49}**会议教程** Anurag Agrawal、Radhakrishna Giduthuri，[HBF in AI Compute – A System Architect's View](https://hc2026.hotchips.org/assets/program/tutorials/HC2026.OXMIQ.AnuragAgrawal.v03.pdf)，OXMIQ Labs、PRAXMATI，Hot Chips 38，2026
