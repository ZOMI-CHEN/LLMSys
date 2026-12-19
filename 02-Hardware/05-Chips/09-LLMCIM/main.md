<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.9 大模型存算芯片架构

::: {.source-credit}
By ZOMI
:::

给 [5.8 节](../08-DigitalCIM/section.qmd) 的数字存算宏（CIM Macro）接上第二个完全相同的宏，能把一次矩阵乘法的时间减半吗？

可以先让两个宏各算一半输出通道。它们需要相同的输入，芯片得把一份激活同时送到两处。也可以让两个宏各算一半输入通道。这次只需各送半份激活，但两边都算不出一个完整的输出，得再接一个加法器。**多放一个宏，芯片设计者就要在输入分发和部分和归约之间做一次选择。**

下面沿用[本章参考负载](../01-ChipWorkloads/section.qmd) LLMSys-50B 的 FFN 上投影。跟着它的一个权重块，先看芯片如何组织计算核心，再看一次乘法如何穿过内存控制器、片上互联和阵列，最后把这条路径延伸到另一颗裸片。

## 存算一体芯片体系结构

一块权重可以在设备内存中保存很久，却只在执行乘加的单元旁停留几个周期。比较两种芯片时，先把观察点固定在同一级接口，然后问下一行输入到达时，哪些连线还要再传一遍权重。

### GPU 与 CIM 芯片架构

[]{#从计算中心到存储中心}@fig-nm-projection 两边都从加速器自己的内存开始。左边以 NVIDIA Hopper H100 为例，右边是一种数字 SRAM-CIM 芯片。沿蓝线看，两边都要分发激活。沿橙线看，左边会把操作数送入 Tensor Core，右边先把权重写进参与计算的 SRAM。只要这一块没有被覆盖，后续输入就可以直接使用它。

![同一设备边界内的两条矩阵计算路径。橙色虚线表示换块时写入，紫色为结果。左侧依据 Hopper 架构 [[1]](#ref-1)，右侧为教学结构](images/compare.png){.lightbox #fig-nm-projection}

看清 GPU 一侧的复用，需要把视野从整颗裸片缩小到流式多处理器（Streaming Multiprocessor，SM）。@fig-gh-full 左图中，靠近裸片两边的内存控制器连接 HBM，中间的 L2 Cache 为多个计算簇服务。两个 SM 若在相近时间读取同一片权重，后一个请求有机会在 L2 命中。权重无需绕道 CPU。图中是含 144 个 SM 的完整 GH100 设计 [[1]](#ref-1)，H100 SXM5 启用其中 132 个。

![从完整 GH100 到单个 Hopper SM。左图橙框标出一个 SM，虚线连接右侧放大图。原图来自 NVIDIA，Fig. 3、4 [[1]](#ref-1)](images/hopper-zoom.png){.lightbox #fig-gh-full}

沿橙色虚线看右图，底部的 L1 与共享内存由整个 SM 共用，上方四个执行分区各有自己的寄存器文件和 Tensor Core。以分块 GEMM 为例，Tensor Memory Accelerator（TMA）可异步把下一片数据搬入共享内存，当前线程组继续在已有数据上运算。多组指令能复用同一块共享内存，寄存器可以跨多次乘加保留部分和。具体指令能从哪些位置取操作数，还要看所用的矩阵指令形式。

假设两边片上都没有权重副本，数据按 INT8 存放，不压缩，且每块恰好读一次。完成这次上投影，两边的设备内存接口都要送出 180 MiB 权重。若再给一行输入，GPU 能否少读 HBM 取决于数据是否仍在片上，CIM 能否免去装填还取决于权重是否仍在阵列。把左边的冷启动和右边的热阵列放在一起相除，无法得到芯片的带宽优势。

### CIM Macro、Core 与计算引擎

一个 Macro 能在本地完成有限行、有限列的乘加。把多个宏接成矩阵计算单元，可以沿输出维 $N$ 铺开更多列，也可以沿归约维 $K$ 同时处理更多行。前一种接法给多个宏送同一段输入，每个宏存放不同列的权重。后一种接法分别送入不同段的输入，每个宏存放同一组列的不同权重行。若要沿输入行数 $M$ 同时处理多行，还需要独立的数据通路或权重副本。若只求提高权重复用率，多行可以在时间上轮流使用同一阵列。

顺着 @fig-soc-path 的一个 Core 往下看。DMA（Direct Memory Access）接收地址和长度，把来自内存控制器的权重交给片上网络（Network-on-Chip，NoC）。权重按目的地址写入各宏，输入缓冲则可以接到一棵广播树上。图中两个宏若划分 $K$，它们的同名通道先在核内相加。若划分 $N$，两组结果分别写到不同地址，归约器不应把它们加在一起。

![从权重入口到两个 CIM Core。绿色为阵列，蓝色为缓冲与分发，紫色为部分和路径。框数仅表示连接关系](images/hierarchy.png){.lightbox #fig-soc-path}

当一个 Core 的归约器收不齐一列，另一核产生的部分和还得经过 NoC。此时一个包至少需要能辨明输出块和累加轮次。可以给每个输出块指定一个接收核，由它维护累加器和到达计数。最后一份结果到达前，后级向量单元不能读取这一列。若接收端没有空槽，发送核也会停下来。这样，片上网络的拥塞就沿着结果通路传回阵列。

Xue 等人的 AccelCIM [[2]](#ref-2) 把这几级画在同一张图里。沿 @fig-acc-hier 从宏阵列向外读，右边一个 Core 包含多个 Macro、Core Buffer、SIMD 和局部控制器。回到中间，路由器 R 把多个 Core 连成一个 CIM Engine，再通过 NoC 与左侧的全局缓冲交换数据。这里的 Engine 指整个多核引擎，和一些产品在 Tile 内命名的 Tensor Engine 范围不同。顶层控制器只需把工作分派到核，核内控制器再按行列地址、剩余次数和完成事件驱动本地宏阵列。厂商也常把一组可独立执行的资源叫作 Tile。判断一个 Tile 能否独立工作，可以找它的指令入口、局部存储和同步边界。

![CIM Core 内部的宏阵列与多核 CIM Engine 的片上网络，Xue 等，AccelCIM Fig. 1 [[2]](#ref-2)](images/acc-hierarchy.png){.lightbox #fig-acc-hier}

[5.8 节的四种宏间数据流](../08-DigitalCIM/section.qmd#fig-dc-flow)解释了权重和部分和各自能留在哪里。把视野扩大到整颗芯片，还要看这份数据能留多久。例如，两个 Core 分先后使用同一块权重。即使第一个 Core 已经覆盖了阵列，只要全局缓冲还保留副本，第二个 Core 就能经 NoC 装填，省下一次外存读取。

### 片上存储层级与异构计算单元

本章按乘加发生的位置区分几类结构。@fig-position 左边的存算一体（Compute-in-Memory，CIM）把存储阵列与计算电路紧密耦合。SRAM-CIM 描述存储介质，Digital CIM 描述用数字逻辑执行乘加，两个属性可以同时成立。采用三维集成的 CIM 称为 3D-CIM。

![按计算位置辨认阵列、存储芯片内部处理单元和相邻逻辑裸片。虚框内列出不同分类维度或实例](images/positions.png){.lightbox #fig-position}

部分文献把 PIM 用作广义统称。本章用 PIM（Processing-in-Memory）特指在存储芯片内部集成处理逻辑，如 DRAM Bank 旁的 HBM-PIM。计算逻辑相对独立、紧邻存储阵列时，用近存计算（Near-Memory Processing，NMP）描述，如与 DRAM 键合的逻辑裸片。混合键合说明两层怎样连接，是否属于 CIM 还要沿线找到乘加电路。

在数字 SRAM-CIM 芯片里，矩阵引擎本身就能承担高并行度、高复用的 GEMM，无须另配一套独立的 NPU 矩阵阵列。向量处理器（VPU）处理逐元素乘法、缩放和类型转换，特殊函数单元（SFU）可参与指数等运算。累加寄存器要持续接住阵列输出，普通 SRAM 则允许 DMA、VPU 和下一个算子按地址交换数据。三者争用同一端口，足以让一条本来可以连续运行的流水线停下来。

说一份权重“已驻留”，需要指明下次执行时能跳过哪一步。

| 驻留位置 | 下次调用可省去 | 仍需完成 | 典型失效原因 |
|:---|:---|:---|:---|
| 设备 DDR | 从主机或模型库重新装入 | 读取 DDR、片上分发、阵列装填 | 切换模型或换出专家 |
| 普通 SRAM | 访问片外权重源 | 片上分发、格式转换、阵列装填 | 其他层或激活占用缓冲 |
| CIM Macro | 再次取数与重写当前权重块 | 输入驱动、乘加、归约、输出 | 下一块权重覆盖当前位置 |

外部供数可以选 DDR 或 LPDDR。若许多 Core 同时换块，所需持续带宽超过这些通道的能力，才需要考虑更宽的接口、更多通道或 HBM。高带宽闪存 HBF [[3]](#ref-3) 则用并行的 NAND Flash 路径为推理提供大容量读带宽。可将较少改写的专家权重放在那里，用 SRAM 暂存即将计算的块，让频繁追加的 KV Cache 留在可快速改写的存储层。评估 HBF 要看一次读取的粒度、并发度和首批数据到达时间，不能直接套用 DRAM 的随机读写模型。

还可以把驻留分开计数。对一组总计 $D$ 字节的权重需求，先扣除仍在 Macro 的 $D_c$，再从剩余需求中扣除能从普通 SRAM 取到的 $D_s$。若每个缺失块只传一次且格式相同，则

$$
\begin{aligned}
D_{\rm fill}&=D-D_c,\\
D_{\rm DDR}&=D-D_c-D_s .
\end{aligned}
$$

例如 180 MiB 中有 20 MiB 仍可计算，另外 40 MiB 在普通 SRAM。只需读 120 MiB DDR，却还得写入 160 MiB 阵列。即使两个副本都在片上，也只能按最靠近执行端的有效副本扣减一次。

## SRAM-CIM 芯片架构

读一颗实际芯片的框图，可以从两个方向入手。后摩的文档适合从控制端往下追，找出谁能独立启动任务。d-Matrix 则公开了 Core 内部的输入、权重和反馈路径，可以从乘加器往外追，找出哪个缓冲区限制了下一次计算。

### 后摩智能 M30 与 M50

后摩漫界 M30 [[4]](#ref-4) 的产品页给出 INT8 100 TOPS 和 128 GB/s 内存带宽。M30 Profiler 手册 [[5]](#ref-5) 从调试视角描述处理器，一颗 SoC 最多有四个 IPU 核，每核四个 Tile，Tile 内有 RISC-V 处理器。工具能逐 Tile 观察指令执行，同时记录 DDR 平均和峰值带宽。若几个 Tile 同时停在搬运指令上，先观察这一段的 DDR 流量，才能判断增加计算线程有没有帮助。

@fig-m30 把 M30 的三级结构并排展开。左边是与 GDDR6 连接的整颗 SoC，中间是一个 IPU 核，右边的 Tile 已包含局部控制、矩阵运算、向量运算和共享存储。这种划分使得同一核里的 Tile 可以分别推进不同的权重块。只看 IPU 数量，无法判断每个 Tile 每拍能算多少列。

![后摩漫界 M30 的计算层级，按 M30 Profiler 指南图 1 简化重绘 [[5]](#ref-5)](images/m30-map.png){.lightbox #fig-m30}

**从 SoC 到 IPU。** M50 [[6]](#ref-6) 把主机接入、本地供数和芯片间交换分给三种接口。主机可通过 PCIe 4.0 ×4 连接设备，本地权重从 LPDDR5 控制器进入，跨芯数据可经过 HM-Link。@fig-m50-soc 左边保留这三条路径的入口，省去了定时器等外设。主机提交一次任务之后，设备可以连续搬运许多权重块。

![M50 SoC、IPU Core 和 Tile。虚线展开层级，实线沿用公开框图，SFU 和 DMA 据配套文字补入。依据芯片简介图 1.1 与 PostMo-Runtime 图 12 重绘 [[6]](#ref-6) [[7]](#ref-7)](images/m50-map.png){.lightbox #fig-m50-soc}

**从 IPU 到硬件线程。** 每颗 M50 [[7]](#ref-7) 最多有两个 IPU Core，每核四个 Tile。一个 Tile 对应一个硬件线程，可以独立运行，也能和其他 Tile 协作。图中间的相邻连接给出了数据交换的可能路径，图右侧只列功能单元。局部 CPU 负责控制，DMA 搬运数据，共享存储及控制器管理工作区，Tensor Engine 执行矩阵运算。矩阵输出可交给 Vector Processor 做逐元素运算，需要特殊函数时再用 SFU。

例如，把 30720 个输出通道均分给同一 IPU 的四个 Tile，每个线程负责 7680 列。Gate 和 Up 若按同样的列范围分配，每个 Tile 可以让两个分支共用一行输入，在本地计算 $\operatorname{SiLU}(G_j)\odot U_j$。若分开分配，就要等另一个 Tile 交付配对的结果。即便矩阵乘加次数完全相同，第二种安排也多了一次跨 Tile 读写和一次等待。这是根据功能分工构造的例子。

**从控制命令到阵列。** M50 的芯片手册 [[8]](#ref-8) 单列 DMA 子系统，列出 16 个带优先级的硬件通道、链表传输及握手机制。链表可以预先描述多段搬运，握手可以让接收端在有空间时再接数据。手册这一处的通道数不能按每个 Tile 再乘一次。一个 Tile 拥有自己的控制流，也不能保证内存通道始终为它独占。

后摩 [[9]](#ref-9) 将第二代方案描述为双端口 SRAM-CIM。可以用 @fig-ports 中的两组地址来理解它的作用。假设本轮还要使用第 3 行，前一轮的第 2 行已经用完。如果计算端口能选中第 3 行，写入端口能同时更新第 2 行，下一块的准备时间就有一部分藏在当前计算里。

![双端口 SRAM-CIM 的两种访问情形。橙色虚线是尚不能提交的写请求。图为原理示意，行号、端口和连线只用于教学](images/ports.png){.lightbox #fig-ports}

右图只改了写地址。写口要覆盖正在参与乘加的第 3 行，就得等最后一次使用结束。即便地址不同，若两行争用同一 Bank 的外围驱动、写口还在等 DMA，或缓冲区无法暂存新块，控制器也得推迟写入。普通 SRAM 能否一边读一边填、阵列能否一边算一边写，是两个独立问题。公开材料没有给出 M50 的 Macro 数量、尺寸、完整指令编码和内部总线时序。

**从引脚速率推到扫描时间。** M50 功能手册 [[8]](#ref-8) 列出 INT8、INT16、bFP16 和 bFP24，最高弹性算力 160 TOPS，bFP16 最高 100 TFLOPS。bFP16 的名称不足以确定其与某个 MX 格式的编码兼容性。六个独立的 32 bit LPDDR5 通道，每引脚最高 6.4 Gbit/s，因而

$$
\begin{aligned}
B_{\rm peak}&=6\times\frac{32}{8}\times6.4\\
&=153.6\ \mathrm{GB/s}.
\end{aligned}
$$

48 GB 是芯片支持的最大配置。本书 LLMSys-50B 的 Backbone 连同 N-gram 投影共 50,416,609,280 个参数，查找表另计。若按 4 bit 紧密打包，每两个权重占一字节，载荷约 25.21 GB。即便连续占满上述引脚，完整扫描一次也要约 164.1 ms。这只估算读取时间。手册所列格式未直接确认原生 INT4 乘加，真实路径还可能要读 Scale、解包、反量化并缓存转换后的数据。若再把 80B 参数的 N-gram 表放在同一设备，即使该表也压到 4 bit，还要 40 GB，两者相加已超过 48 GB。

### d-Matrix Corsair Chiplet

Corsair [[10]](#ref-10) 将控制也分成多级。沿 @fig-cor12 从外向内看，Chiplet 有全局 RISC-V 控制核、LPDDR、PCIe 和 Die-to-Die（D2D）接口。四个 Quad 各有局部 RISC-V 控制核与指令分派单元 DE。每个 Quad 管四个 Slice，每个 Slice 的两个 Core 共享一块 Global Memory（GM）。一颗 Chiplet 合计 $4\times4\times2=32$ 个 Core。

![Corsair 从 Chiplet 到 Quad、Slice 和 Core 的控制层级，Bhoja，Hot Chips 2025，第 12 页 [[10]](#ref-10)](images/corsair-12.png){.lightbox #fig-cor12}

假设同一 Slice 的两个 Core 分别计算 Gate 和 Up。两个 Core 要用同一行激活，却各自需要一组权重。沿 @fig-cor15 的上边看，GM 可通过单播或多播向 64 KB Input Buffer 送数。再沿左边看，存权重的 Stash 经过解压器接入数字存算（Digital In-Memory Compute，DIMC）单元。两条路径在矩阵单元相遇。把两个 Core 放在同一 Slice，恰好可以共享输入又分别取权重。

![Corsair Core 的输入缓冲、八组 DIMC、部分积归约与反馈，Bhoja，Hot Chips 2025，第 15 页 [[10]](#ref-10)](images/corsair-15.png){.lightbox #fig-cor15}

从 DIMC 0 到 DIMC 7 往下读，先经过浮点对齐，再按配置做部分积归约。图中 128 KB Output Buffer 上方的回路允许先前结果参与累加。只要一列还没有算完，保留本地部分和就能少走一趟 NoC。下面的四槽超长指令字（VLIW）向量 SIMD 单元负责阵列外的计算，通路还支持在线量化和格式转换。这样可以在高精度累加结束后再缩小输出位宽。

报告第 14 页 [[10]](#ref-10) 区分了存储格式和计算格式。若每字节压缩数据可还原 $c$ 字节权重，Stash 实际读速率为 $B_r$，解压器输出上限为 $B_d$，则阵列入口最多得到 $\min(cB_r,B_d)$ 字节每秒。压缩率要把位置、尺度和填充一起算进去。如果解压器已满负荷，稀疏编码即使省下更多容量，也不会让阵列更快得到下一块。

![Slice 内的两份 Stash、共享 GM 和片外 LPDDR，Bhoja，第 17 页 [[10]](#ref-10)](images/corsair-17.png){.lightbox #fig-cor17}

@fig-cor17 左上角给出一个 Slice 的实际存储组织。每个 Core 各有标称 6 MB 的 Stash，两个 Core 共享由四个 Bank 组成的 4 MB GM。按报告同一套单位，一颗 Chiplet 合计 192 MB Stash 和 64 MB GM。即使 GM 空着，也不能直接把它当作某个 Core 新增的 Stash 读端口。两核同时从同一个 GM Bank 取不同地址，还可能让其他三个 Bank 空闲。

右侧给出 GM 和 Stash 的带宽 307 和 614 GB/s，两者都按 64 B 向量寻址。DMA 支持带步长的四重嵌套循环，Data Reshape Engine（DRE）可做转置、张量插入和抽取。例如按列切分行主序权重，取完一段连续列后需要跨过同一行余下的数据，下一次读才能回到目标列。用步长描述这个过程，能省去控制核逐行发命令。

图下方的两个 LPDDR 接口每个 25.6 GB/s，每颗 Chiplet 合计 51.2 GB/s，可用于前缀缓存、暂停请求的 KV Cache 以及 Prefill 和 Decode 之间的状态交接。片外接口与 Stash 服务于不同阶段，只有预取跟得上，Core 才能持续按本地速率取数。

**一份上投影能放进 32 份 Stash 吗？** 先做理想的均分下界。每核分到 960 列，BF16 需要 11.25 MiB，INT8 只需 5.625 MiB。若借用 OCP MXINT8 每 32 个权重配一个字节尺度的规则 [[11]](#ref-11)，每核要存

$$
\begin{aligned}
D_{\rm data}&=6144\times960\\
&=5\,898\,240\ \mathrm B,\\
D_{\rm scale}&=D_{\rm data}/32\\
&=184\,320\ \mathrm B,\\
D_{\rm total}&=6\,082\,560\ \mathrm B .
\end{aligned}
$$

若 6 MB 表示 600 万字节，已经差 82,560 B。若它表示 6 MiB，还余 208,896 B。若只能按 256 列整块分，最忙的核需要四块、共 1024 列，光整数载荷就有 6 MiB。报告中的标称容量、实际压缩编码、地址对齐、换块保留区和分块自由度共同决定答案。这里的 OCP 格式只用来检验容量对元数据有多敏感。

### CIM 芯片计算与存储组织

把两张产品图放回同一个问题。M50 的 Tile 给了控制线程一个局部工作区，公开资料可据此判断哪个线程负责启动搬运。Corsair 则明确画出了供权重的 Stash 和两核共享的 GM，可以据此判断哪些输入适合多播。把 M50 的 Shared Memory 改叫 GM，再给它配一个与 Corsair 等大的 Stash，就超出了公开结构。

设计一个新 Core 时，还要决定给每个宏多少存储行、每拍选通多少行。加深存储、每次只选一组行，增加的是两次覆盖之间可保留的权重数。增加同拍参与计算的行，才会扩大当拍的点积规模，同时也会加宽归约树和布线。@fig-acc-freq 横轴统计按位乘法器数量，不能直接当作 SRAM 字节数。

![不同计算规模的宏设计在能效与频率上的分布，AccelCIM Fig. 2 [[2]](#ref-2)](images/acc-frequency.png){.lightbox #fig-acc-freq width=88%}

沿左图从小宏走向大宏，更多乘法器分摊了驱动和控制开销，能效中位数上升。右图中频率中位数却从约 3 GHz 降至约 1 GHz。一次能合并更多项，也意味着信号要穿过更深的逻辑或更长的线。插入流水寄存器可以缩短一拍的路径，又会增加面积和第一项结果的等待时间。相同横坐标上箱体仍有高度，说明相同计算规模也有多种电路实现。

另一个选择是给计算和权重更新各留一条通路。@fig-acc-penalty 比较成对宏设计启用重叠后的相对变化。横轴零点表示效率不变，负值表示下降。左图不少设计损失了两三成以上的能效，右图的面积效率也有损失。额外驱动和选通电路占用面积，切换时还要充放电。

![计算与 I/O 重叠对单个宏能效和面积效率的影响，AccelCIM Fig. 3 [[2]](#ref-2)](images/acc-penalty.png){.lightbox #fig-acc-penalty width=88%}

这些是 AccelCIM 针对具体设计空间的电路评估。要知道整颗芯片是否值得付出这笔代价，还得算出有多少时间花在等待权重更新上。下面把每一次读、写和乘加放回同一条时间线上。

## 存算芯片数据通路

把一个权重块送进阵列，只完成了上投影中的一次局部乘法。要把结果交给下一层，还要确定哪些输出已经加齐，哪些缓冲区可以覆盖，以及哪一拍能发起下一次 DMA。

### DDR、SRAM 与 CIM 权重分块

回到 $Y=XW$。先算一行，取 $X\in\mathbb R^{1\times6144}$，$W\in\mathbb R^{6144\times30720}$。下面用对称量化的 INT8 整数表示输入和权重，暂时各用一个全张量尺度。中间保留 INT32，最后恢复尺度，舍入到 BF16。整份权重有 $6144\times30720$ 个元素，INT8 占 180 MiB，换回 BF16 就是 360 MiB。

令一个逻辑块覆盖 $256\times256$ 个权重。沿 $K$ 有 24 块，沿 $N$ 有 120 块。@fig-weight-grid 中间只画了部分行列。蓝箭头指向深绿色的 $W_{ij}$，它读入 $X_i$ 后，只能给第 $j$ 个输出块贡献一次部分和。还要把同一列上另外 23 块的贡献加进来。

![一次逻辑块乘法及其所属的输出列。深色块的坐标由输入段和输出段共同确定](images/weight-grid.png){.lightbox #fig-weight-grid}

这里的 $24\times120=2880$ 是逻辑块数。一个物理宏可以分时接收多个块，一个块也可以拆给若干较小的宏。后续实验把能同时承接一个逻辑块的硬件称作一个并行槽位。256 行、256 列和槽位数都属于教学假设。

**跟踪一次换块。** @fig-block-path 截取同一列连续两次计算之间的状态。实线表示本轮有效数据，橙色虚线指向预取区，灰色虚线代表控制事件。先沿橙色路径向下读，再看右边的输入什么时候能进入阵列。

![数字 SRAM-CIM 上投影的数据通路。① 到 ⑤ 依次为权重源、双缓冲、阵列、累加和输出。尺寸按一行输入、一个逻辑块计算](images/block-path.png){.lightbox #fig-block-path}

1. **DDR 取数。** 控制核给 DMA 一段源地址、目的地址和传输形状。内存控制器将请求排到具体通道和 Bank。若矩阵按块连续存放，一块有效载荷是 $256^2=65\,536$ B。若按常规行主序存放，每行取 256 B，下一段起点却相隔 30720 B，需要带步长搬运或事先重排。
2. **普通 SRAM 暂存。** 当前块占用 64 KiB 的 Ping。DMA 可以同时向另一个 64 KiB 的 Pong 发起下一次传输。地址生成完成只说明请求已发出，最后一笔写入可见后，缓冲区才置为就绪。
3. **写入与乘加。** 阵列写口从 Ping 接收 64 KiB 权重。写入完成后可以释放 Ping，但阵列中的这一份仍要保留。输入端从激活 SRAM 取出 $X_i$ 的 256 B，送入持有同一行权重的各槽位。阵列产生 256 个整数点积。
4. **本地累加。** 这 256 个 INT32 值占 1 KiB，按输出通道更新本地累加器。第一块清零起算，最后一块完成才发出列就绪事件。最坏情况下，每个通道的绝对值不超过 $6144\times128^2=100\,663\,296$，在本例有符号 INT32 范围内。
5. **输出处理。** VPU 将累加结果乘以激活和权重尺度的乘积，按目标精度舍入，再把 256 个 BF16 数写入输出 SRAM。每列块交付 512 B，120 块合计 60 KiB。若下一算子能在片上接走，这一步没有 DDR 写回。

换成 MXINT8，DMA 还要知道尺度存在哪里。沿 $K$ 每 32 个元素共用一个 8 bit Scale [[11]](#ref-11)，一个块就有 $256^2/32=2048$ 个尺度。采用无填充的分离存储时，控制器要给同一块匹配 64 KiB 整数和 2 KiB 尺度。若两份都经过双缓冲，仅权重就需 132 KiB。一个原本刚好够用的 128 KiB 工作区会少 4 KiB。

设第 $g$ 组的整数点积为 $p_g$，同组输入与权重尺度分别为 $s_{x,g}$、$s_{w,g}$。恢复的点积是 $\sum_g s_{x,g}s_{w,g}p_g$。若两组整数点积都是 8，尺度乘积分别为 1 和 $1/4$，正确的和是 10。直接累加得到 16 后，已经分不清哪一项该除以 4。因此尺度必须随组号到达对齐电路，先统一指数或缩放，再跨组归约。下文的纯 INT32 累加仍使用前面的统一尺度。

### 激活广播与部分和归约

**切分维度决定了链路上传什么。** 回到 $Y=XW$。沿输出维 $N$ 分列，$W=[W_1,W_2]$，两颗芯片各自算 $Y_i=XW_i$，结果按列拼回 $Y=[Y_1,Y_2]$。沿归约维 $K$ 分行，输入也跟着拆开，两颗芯片都要产生全部输出通道的部分和。

$$
\begin{gathered}
X=[X_1,X_2],\quad W=\begin{bmatrix}W_1\\ W_2\end{bmatrix},\\
Y=X_1W_1+X_2W_2 .
\end{gathered}
$$

![绿色为各处理单元持有的权重区域。按列切分后拼接，按行切分后逐元素相加](images/split.png){.lightbox #fig-nm-split}

@fig-nm-split 左图两个接收端都要完整输入，右图每端只要一半。右侧的加法却要求两端发来的第 $j$ 列代表同一个输出，还要在最终舍入前完成。把这个二选一的问题扩大到片内 2880 个块，就能比较两类连线各要承受多少流量。

对第 $i$ 段输入，广播树的根只需取一次 256 B，120 个叶子却都要接收它。若所有目的地一次到齐，源端为整行读 6 KiB，接收端合计 $120\times6=720$ KiB。若每次只有 16 个槽位，便要分八组，输入 SRAM 可能要读八遍。**广播能减少源端重复读取，末端驱动和分组重放仍要计入带宽。**

![同一行输入经总线分发，同一列的 24 份部分和分别按三种方式归约。底部为全部输出的回传量](images/tiles.png){.lightbox #fig-nm-tiles}

@fig-nm-tiles 左下角的 $S_j$ 是尚未恢复尺度的整数和。令 $P_{ij}=X_i W_{ij}$ 表示整数块乘法，$S_j=\sum_{i=0}^{23}P_{ij}$。右侧每种方案都算出这 120 个 $S_j$，观察点放在局部计算组通向上一级的出口。

若每块先产生 INT32 部分和，再把它们全送到同一个归约点，单行就产生 $24\times30720\times4=2.8125$ MiB，是最终 BF16 输出的 **48 倍**。若每 6 块先局部相加，跨组接口只需承接 4 份，降到 480 KiB。加法总数没有变化，改变的是长连线上出现的中间值数量。最右侧一直在本地累加，最后舍入到 BF16，只回传 60 KiB。这里最后一步同时获得了归约与位宽缩减两种收益。

代价可以从累加器反推。若有 $u$ 个并行列块，每块宽 $n$，同时处理 $M$ 行，则光 INT32 部分和就要 $4Mun$ 字节。取 $M=64,u=16,n=256$，恰好需要 1 MiB。若这块空间要和权重双缓冲共享，必须先扣除它，再算一次能装多少权重。否则局部累加溢出到更远的 SRAM，又会把刚省下的流量加回来。

### 双缓冲与计算搬运流水

下面五条伪指令描述局部控制器可以发起的操作。假设 Ping 内已有当前块，Pong 空闲。第一行异步启动，第二行能否同时执行，取决于这两个缓冲区是否有独立的访问路径。

~~~text
DMA_LOAD    W_next     -> SRAM_Pong    wait free(Pong)
CIM_WRITE   SRAM_Ping  -> Array        wait ready(Ping), last_use(Array)
CIM_MAC     X_i, Array -> P_ij         wait written(Array), ready(X_i)
ACCUMULATE  P_ij       -> Acc_j        wait valid(P_ij), writable(Acc_j)
STORE       Acc_j      -> Output_SRAM  wait count(j) == 24, free(output)
~~~

DMA 完成后发布 ready 事件。写口读完 Ping 就可以释放它，乘加完成后才能覆盖相应阵列位置。累加器则一直占用到最后一行 STORE 读走结果。前 23 轮跳过 STORE，交换 Ping 与 Pong 的角色继续计算。这里有三个不同的释放时刻，单用一个“块已完成”信号会让流水过早覆盖数据，或平白多等几个周期。这组操作只描述资源依赖，不对应任何厂商的 ISA。

先用四个各自能独立输出的任务校准时序。设装载、计算、输出分别耗时 $t_l,t_c,t_o$，有 $q$ 个等长任务，三段资源独立、缓冲充分。第一项必须走完三段，此后每隔最慢一段的时间交付一项，故有

$$
\begin{aligned}
t_{\rm cycle}&=\max(t_l,t_c,t_o),\\
T_{\rm pipe}&=t_l+t_c+t_o\\
&\quad +(q-1)t_{\rm cycle}.
\end{aligned}
$$

代入 8、5、2 μs，串行需要 $4\times15=60$ μs。理想流水在第 15、23、31、39 μs 交付，得到 $60/39\approx1.54$ 倍。若装载和输出共用一条总线，每个任务至少占用它 10 μs，稳态间隔就不可能只有 8 μs。

**实验一　权重装填与阵列利用率。** 现在回到完整投影。普通 SRAM 预算 $C$ 只存流过的权重，输入、累加器和足够深的输出队列另配。每个槽位一次算 $256\times n$ 个权重，$P$ 个槽位共享 DDR 和写口。单、双缓冲分别令 $b=1,2$。把一组列块在同一轮 $K$ 分块上的并行工作称作一波。各槽位同步推进，每波发一条 DMA 命令，最多并行的块数 $u$ 和命令数 $Q$ 满足

$$
\begin{aligned}
u&=\min\left(P,\left\lfloor\frac{C}{256bn}\right\rfloor,N/n\right),\\
Q&=24\left\lceil\frac{N}{un}\right\rceil .
\end{aligned}
$$

这里 $C$ 以字节计。假设权重已经排成连续块，DDR 每条命令启动 0.1 μs，有效带宽 $B$ 以 GB/s 计。一次实际覆盖 $v$ 列，最后一组可少于 $un$。共用阵列写口为 1024 GB/s，每槽每纳秒执行 4096 次 MAC，输出转换按 256 GB/s 计。以微秒表示时间，

$$
\begin{aligned}
t_d&=0.1+256v/(1000B),\\
t_w&=256v/1\,024\,000,\\
t_c&=256nM/4\,096\,000,\\
t_o&=2Mv/256\,000 .
\end{aligned}
$$

每波 DMA 等待上一条 DMA 完成和目标缓冲释放。写阵列要等本波 DMA 和上一波乘加都完成，随即启动本波乘加。这样即便单缓冲，写完阵列也能预取下一块。双缓冲多获得的是 **DDR 读下一波与阵列写本波** 的重叠。模型保守地让阵列写和乘加互斥，每组只有第 24 波才排入一次输出转换。未计输入广播停顿与累加器溢出，所得利用率是这组假设下的估算。

<iframe src="labs/lab.html?path" title="实验一　DDR、SRAM 与 CIM 权重装填和计算时序" width="100%" height="1590" style="border:0"></iframe>

[独立操作实验一](labs/lab.html?path)

默认 $M=64$、16 个槽位、256 列、2048 KiB 权重 SRAM 和 256 GB/s DDR。满波 1 MiB，DDR 用 4.196 μs，写入和乘加各用 1.024 μs。双缓冲在稳态仍要等 DDR，直到带宽约为 $1\,048\,576/[1000(2.048-0.1)]\approx538.3$ GB/s，限制才转到写入和乘加。末组只有八个块，因而全程曲线在这个点附近逐渐变平。

一次投影发出 192 条命令。单缓冲用 942.85 μs，双缓冲用 759.04 μs。用有效 MAC 数除以全部槽位在这段时间能完成的 MAC 数，双缓冲利用率为 $MKN/(T P\times4\,096\,000)=24.28\%$。把容量减半，双缓冲只能并排放八块，命令增至 360 条，耗时 775.84 μs。三种情形都只读 180 MiB。这里容量改变了搬运次数和并行宽度，跨调用缓存命中需要另外建模。

## 多芯互联与三维存算架构

一个核可以在本地消化 24 份部分和，多核协作时却未必能沿用这条路径。扩大芯片有两种常见做法。横向连接更多裸片，让每颗裸片持有一部分权重。纵向把更多存储放近计算逻辑，让每个计算单元获得一条更短的供数路径。两者都需要重新决定哪些数据跨过边界。

### 多 Core、Chiplet 与 D2D 互联

同一裸片（Die）上的 Core 通常经 NoC 交换数据。将一部分功能独立成可组合的裸片（Chiplet），可以在同一封装里通过 D2D 互联。跨封装时，数据还可能经过板级互联或 PCIe。每跨一级，接收端数量、协议开销和可用带宽都可能改变。

多放一颗芯片，先要弄清新增的内存接在哪里。@fig-duo 中两颗封装各自连接本地内存。力擎 LQ50 Duo M.2 板卡 [[12]](#ref-12) 配置的是**整板** 48 GB LPDDR5/LPDDR5X，聚合带宽 307.2 GB/s。若数据全在一侧，另一颗芯片要先跨芯取数，就用不到两套内存通道的全部带宽。

![后摩双芯模组的封装与板端接口，LQ50 Duo M.2 产品简介图 1.1 [[12]](#ref-12)](images/duo.png){.lightbox #fig-duo width=38%}

M50 芯片手册 [[8]](#ref-8) 给出两路 HM-Link，每路四个通道，单向最高 4 GB/s、双向合计最高 8 GB/s，可连接不同芯片的 IPU 本地内存与 DDR。即使忽略启动开销，通过一路单向链路传 60 KiB 也要 $61440/(4\times10^9)=15.36$ 微秒。把计算安排到权重所在的芯片，往往只需送一行输入。

Corsair 把低延迟互联先做到封装内。@fig-cor20 左图的六对连接让四颗 Chiplet 两两直连，右图是它们在同一基板上的位置。报告给出的每对 128 GB/s 对应两条 D2D 链路，不能把这个数字乘以所有边数当成一次归约的可用带宽。

![封装内四颗 Chiplet 的全互联与基板布局，Bhoja，第 20 页 [[10]](#ref-10)](images/corsair-20.png){.lightbox #fig-cor20}

把容量也标到同一张图上，就能看出哪些数字可以相加。@fig-scopes 下方的一颗 Chiplet 有 16 个 Slice，两路 LPDDR 接口各为 25.6 GB/s。上方两个四芯封装组成的 PCIe 卡，报告 [[10]](#ref-10) 给出的整卡规格是 2 GB SRAM、150 TB/s 内部带宽、256 GB LPDDR5 和 400 GB/s 外存带宽。板级汇总采用报告标称值。即使每个 Core 都在用本地 SRAM，数据一旦要离开本地，仍要按实际经过的 D2D 或板级端口计算时间。

![Corsair 的 Slice、Chiplet、封装和板卡。封装内绿线表示直连，蓝线只示意跨封装通信，橙线连接板载内存。依据报告第 6、10、12、17、20 页整理 [[10]](#ref-10)](images/scopes.png){.lightbox #fig-scopes}

报告第 19 页 [[10]](#ref-10) 进一步列出 D2D、桥接 PCIe、交换 PCIe 的延迟，分别为 115、400、650 ns。消息只有几千字节时，启动延迟已不可忽略。若每个 Core 都分别发送零散部分和，单纯提高链路速率只能缩短传输载荷的时间。

@fig-reduce 中四个 Core 各有一份等长部分和。左边让四份都跨过组边界，交给独立的接收器。右边先在每对 Core 内完成一次加法，只让两份跨组。两种接法都做三次向量加法。若两对加法能并行，右边既减少跨组字节，也缩短了接收器排队时间。

![独立归约器前的四条输入，与组内先相加再发送的两条输入。蓝线留在组内，紫线跨组](images/reduce.png){.lightbox #fig-reduce}

**实验二　多芯互联与归约。** 为了单独观察互联，设权重已在各芯片就位。第 0 颗芯片既持有输入，也负责接收完整结果。它自身的贡献无需经过链路，因此这里 $p$ 个参与者最多只有 $p-1$ 个远端。按 256 个通道为一块均分，余块依次给编号靠前的参与者。切分维有 $L$ 块时，根端和最忙芯片各持 $a=\lceil L/p\rceil$ 块。

记一批 INT8 输入为 $D_X=6144M$ 字节，BF16 输出为 $D_Y=61440M$ 字节，一份全宽 INT32 部分和为 $D_P=122880M$ 字节。根端逐个发送输入。沿 $N$ 切分时 $L=120$，根端要发 $p-1$ 份完整输入，再收回其他列的结果。沿 $K$ 切分时 $L=24$，只发其余输入片段，随后收部分和。全网载荷分别为

$$
\begin{aligned}
D_N&=(p-1)D_X+(1-a/L)D_Y,\\
D_K&=(1-a/L)D_X+rD_P .
\end{aligned}
$$

集中归约把远端每个 $K$ 块都送回根端，$r=24-a$。本地预归约让每颗芯片先把自己的块加完，$r=p-1$。再改成二叉树，仍然有 $p-1$ 条边各传一份，只要同一轮的点对点链路独立，关键路径就只有 $\log_2 p$ 轮。这里区分了两种收益。预归约减少发送份数，树形互联让多条链路可以同时工作。

为便于复算，假设每芯片 32 TOPS，乘加一次计两次操作，最慢的乘加时间为 $2MKN(a/L)/(32\times10^{12})$ 秒。另设独立向量加法器每秒处理 $256\times10^9$ 个元素。沿 $N$ 切分时最忙芯片对本地列加 23 次。沿 $K$ 切分时，集中方案串行加 23 次，本地方案关键路径加 $(a-1)+(p-1)$ 次，树形方案加 $(a-1)+\log_2 p$ 次。这里将每个块的点积和块间加法分开计时。

每条消息启动 0.1 μs，单向有效带宽为 $B$。输入、乘加、归约和输出之间设屏障，不重叠计算与通信。若关键路径有 $h$ 条消息、载荷为 $D_*$ 字节，总时间及并行效率可写成

$$
\begin{aligned}
T_p&=T_{\rm MAC}+T_{\rm add}\\
&\quad+h\alpha+D_*/B,\\
\eta_p&=T_1/(pT_p).
\end{aligned}
$$

计算时统一时间单位。沿 $N$ 来回各有 $p-1$ 条消息，沿 $K$ 要在 $p-1$ 条输入消息上再加实际归约轮数。要快过单芯片，扣除乘加、加法和启动之后，留给传输的时间 $t_*=T_1-T_{\rm MAC}-T_{\rm add}-h\alpha$ 必须为正。此时还要满足 $B>D_*/t_*$。改变切分方式时，实验会按新的消息路径重算这条带宽门槛。

<iframe src="labs/lab.html?link" title="实验二　多芯切分、部分和归约和 D2D 扩展效率" width="100%" height="1490" style="border:0"></iframe>

[独立操作实验二](labs/lab.html?link)

默认八颗芯片、单行、64 GB/s。按 $K$ 切分，每芯片有三块。集中方案让根端接收 21 份部分和，共 2520 KiB。本地预归约将其压到七份、840 KiB，树形归约的全网部分和仍为 840 KiB，关键路径上只传三份。计入输入、乘加与归约，三种时间依次是 47.44、17.48、8.92 μs。单芯片只要 14.56 μs，加到八颗之后，前两种反而更慢。把芯片数调到 16，分配图里有八颗芯片各拿两块，另八颗各拿一块。后一半芯片提前算完，也要等前一半进入归约。

改按 $N$ 分列，根端发 42 KiB 输入，收 52.5 KiB 输出，总时间降为 4.73 μs。这个优势来自本例的输入窄、部分和宽。如果下游恰好需要分散的列，还能免掉最后一次收集。反过来，如果多对芯片共用一个窄桥，树上同轮的传输必须排队，实验给出的树形效率就过于乐观。

### DRAM-PIM 与 HBM-PIM

把更多 SRAM-CIM Core 连起来，可以分摊一份大矩阵，却要为每颗芯片复制局部控制和缓冲。另一个方向是保留 DRAM 的存储密度，把一部分处理逻辑放进存储芯片。关键变成每个 Bank 能以多快的速度给附近的算术单元供数。

UPMEM [[13]](#ref-13) 把可编程的 DPU（DRAM Processing Unit）放在 DRAM 数据旁。主机先决定哪段数据分给哪个 DPU，向设备装入程序和初始数据，然后启动执行。若下一轮仍由同一个 DPU 处理这段数据，就可以让数据继续留在本地。

![UPMEM 的主机、内存模组与单芯片内部结构，Gómez-Luna 等，Fig. 1 [[13]](#ref-13)](images/upmem.png){.lightbox #fig-nm-upmem}

@fig-nm-upmem 右边每个 DPU 都有自己的 64 MB 主存储体（MRAM）、64 KB 工作存储器（WRAM）和 24 KB 指令存储器（IRAM）。程序通过 DMA 把一段数据从 MRAM 调入 WRAM，再由流水线执行指令。各 DPU 可并行工作，跨 DPU 交换由主机协调。

DRAM 激活一行时，存储电容与位线共享电荷，感测放大器辨认并恢复微小的电压差，整行数据暂存在行缓冲中。普通读命令再选出其中一部分，通过共享通路送往接口。多个 Bank 各自打开一行时，内部同时可用的数据可能远多于外部接口一次能送走的数据。

![Samsung 的 HBM 与 HBM-PIM，左下放大 Bank 和 PCU [[14]](#ref-14)](images/samsung.jpg){.lightbox #fig-nm-samsung width=88%}

顺着 @fig-nm-samsung 的虚线看，权重从激活行的行缓冲送到附近的可编程计算单元（PCU）。这款 HBM2 原型 [[15]](#ref-15) 用 16 路 SIMD 并行做半精度运算。主机可以向多个计算单元分发相同输入，各单元用本地权重更新不同的部分和。

以 Samsung 公开模拟器 [[16]](#ref-16) 的一条 MAC 为例，控制寄存器文件 CRF 保存指令，局部通用寄存器提供输入，Bank 提供权重，累加结果可留在 GRF_B。后续指令继续更新它，最后把结果写回 Bank 供主机读取。若分片沿 $K$ 展开，主机或下一级还要把同一输出的部分和加起来。

当常规内存请求与计算命令都需要同一行缓冲时，切换行会打断连续乘加。多 Bank 带宽只有在权重分布均衡、多个 Bank 能同时推进时才能发挥出来。把每个 Bank 的计算单元做得更强，又会占用存储工艺上昂贵的逻辑面积。

这里要区分两个带宽计数器。一条 MAC 可能没有在外部 HBM 接口上送出权重，但它仍从 Bank 读出权重送到 PCU。若用外部接口的流量推算 PCU 的供数时间，会漏掉内部读端口和行缓冲的等待。这个区别也适用于逻辑层与存储层垂直相连的系统。

### Hybrid Bonding、3D-CIM 与 NAND-CIM

后摩智能的技术路线 [[17]](#ref-17) 将 SRAM-CIM 与三维堆叠结合。@fig-nm-houmo 左侧的权重就在参与计算的 SRAM 单元中，右侧增加了垂直供数的机会。一个可行的分工是让上层提供下一块权重，底层在当前块上连续计算。概念图没有规定上层介质、键合间距或控制器数量，不能据此认定 M50 采用了某种堆叠结构。

![后摩智能公开的 SRAM CIM 与 3D CIM 技术路线 [[17]](#ref-17)](images/houmo.png){.lightbox #fig-nm-houmo width=72%}

@fig-vertical 把两种可能的剖面并排放在一起。左边上层保存更多权重，垂直通路完成一次阵列装填后，下层可以用同一块 SRAM-CIM 连续计算。右边的逻辑层放置相对独立的 PE，数据从上层 Bank 经控制器进入 PE 的缓冲和运算单元。两边都可以缩短走线，但重复使用同一块权重时，垂直接口是否还要送数，取决于下层实际保存了什么。

![两种垂直供数路径。左侧为可选的 3D-CIM 教学结构，右侧为混合键合近存计算的简化结构，参照 H²-LLM [[18]](#ref-18)](images/vertical.png){.lightbox #fig-vertical}

北京大学、东南大学、后摩智能等团队提出的 H²-LLM [[18]](#ref-18) 采用右侧的 Hybrid-Bonding-Based NMP（HB-NMP）。研究者把 DRAM 容量和计算逻辑分开设计，然后用一个具体的面积问题决定接口能做多宽。

混合键合（Hybrid Bonding）允许把 DRAM 和逻辑电路分开制造，通过密集的垂直互联连接。@fig-h-bond 左侧的铜连接越多，越多数据可以并行送入逻辑层，控制器面积也随之增加。论文的 40 nm 设计中，每 Bank 管理 1024 个 HB I/O 引脚时，控制器约占逻辑层面积的 40%。继续加宽接口会挤压乘加器和缓冲区的空间。堆叠层数还要受功耗密度、散热、键合良率与封装成本约束。

![混合键合剖面与控制器面积占比，Li 等，Fig. 4 [[18]](#ref-18)](images/h-bond.png){.lightbox #fig-h-bond width=83%}

**一个 Bank 配一个 PE。** @fig-nm-hb-chip 左侧的集中式处理器既能访问普通 DRAM 通道，也能访问 HB-NMP 通道。中间的 HB-NMP 通道在上层放 DRAM Bank，下层放与各 Bank 配对的控制器和处理单元 PE。右侧每个 PE 都有自己的浮点单元、权重或 KV 缓冲及输出缓冲。所有 PE 共享一块输入缓冲。

![H²-LLM 的系统、存储与逻辑裸片、PE 内部结构，Li 等，Fig. 5 [[18]](#ref-18)](images/hb-chip.png){.lightbox #fig-nm-hb-chip}

一个 HB-NMP 通道在普通模式下接受集中式处理器的访存，在近存模式下把 Bank 交给本地 PE。两种模式互斥，保护同一行缓冲。若一个算子只用一半通道，其他通道可以服务另一项工作。能否找到这样的独立工作，取决于张量如何切分。

![输入的汇集、分发和按列计算，Li 等，Fig. 6 [[18]](#ref-18)](images/h-flow.png){.lightbox #fig-h-flow width=84%}

@fig-h-flow 左侧的输入沿 $K$ 分成多段存在各 Bank，权重却按输出列划分。右侧第 ① 步把输入拼入 Input Global Buffer，第 ② 步准备各 PE 的本地权重，第 ③ 步分发输入，第 ④ 步将输出写回各自的 Bank。每个 PE 都能独立完成一组输出列，不需要在 PE 之间交换部分和。这给设计者省下了一张 PE 间的 NoC，却要求软件遵守这种布局。

把这条路径和实验二的 $N$ 切分对照，二者都用完整输入换取本地独立的输出列。H²-LLM 在通道内用共享缓冲完成汇集和分发，省下 PE 之间的归约。若许多 PE 同时请求下一行输入，缓冲读口和广播线就会成为新的限制。论文的架构评估描述这种设计选择，不能据此反推商用芯片的堆叠层数。

很少被选中的专家平时只占容量，选中后才需要读取权重。若 NAND 只是模型库，命中后需把权重读到计算引擎。Near-NAND 把计算放到闪存附近，能减少经过主机接口的数据，仍须通过阵列读出路径取权重。In-NAND 则让阵列中的存储状态参与运算。判断一款高带宽闪存是否属于 NAND-CIM，要看乘加在哪里发生。

Liang 等人提出的 DIAMoND [[19]](#ref-19) 通过 2.5D 封装集成 In-NAND 和 Near-DRAM 计算，研究固定 NAND 阵列上的掩码映射与基于 In-NAND 的在线专家选择。@fig-nand 只示意这两类计算的位置。左边假设有八个候选专家，其中两个被选中，右边为可频繁更新的工作集提供近 DRAM 计算。专家数量、位置和颜色是教学示例。

![异构存储计算中的专家选择示意，橙色为本次选中的逻辑块，技术依据为 DIAMoND 公开摘要 [[19]](#ref-19)](images/nand.png){.lightbox #fig-nand width=88%}

以 $6144\times2176$ 的单专家矩阵为例，假设固定逻辑块为 $256\times256$。映射需要 $24\times9$ 块，最后一列块只有 128 列有效。对无效通道做掩码，结果就不会混入填充项，但有效位置占比仍只有 $2176/2304=94.44\%$。留空列能否再容纳其他专家，取决于两者能否分别选通、读出和累加。即使所有权重都放得下，在线选择仍有依赖，先得到专家编号，才能决定启动哪些块、收集哪些结果。

## 存算芯片设计与性能分析

同一个上投影里，180 MiB 是权重容量，720 KiB 是单行激活在所有逻辑块入口的合计接收量，2.8125 MiB 是没有先做局部归约时的部分和流量。三个数分属不同接口。要找出芯片的瓶颈，需要为每条通路各列一项时间预算。

### 存储容量、带宽与计算瓶颈

设有效操作量 $F=2MKN$，各硬件的 $P$ 表示相同精度下的峰值操作率。以下用资源占用时间的最大值给出延迟下界，只有独立资源充分重叠时才可能接近它。共享同一个端口的读写要先合并，存在严格先后关系的操作还要单独检查关键路径。

**GPU Tensor Core。** 设实际经过 HBM 的字节数为 $D_H$，经过所考察的片上操作数接口的字节数为 $D_O$，相应带宽为 $B_H,B_O$。每个接口的流量都按该级缓存和分块复用之后的实际次数计。

$$
T_{\rm GPU}\ge\max\left(
\frac{F}{P_{\rm TC}},\frac{D_H}{B_H},\frac{D_O}{B_O}\right).
$$

一片权重只从 HBM 读取一次，仍有可能被多个 SM 从 L2 分别取走。反之，若增加共享内存复用导致每个线程块占用更多空间，同时驻留的线程块变少，隐藏访存延迟的能力也会下降。

**SRAM-CIM。** 设 $D_e$ 是外存接口全部读写，$D_f$ 是实际装填字节，$D_n$ 是关键 NoC 链路的流量。已写进阵列的权重参与点积时，本地使用已经计入阵列吞吐率。相应的下界为

$$
T_{\rm CIM}\ge\max\left(
\frac{F}{P_c},\frac{D_e}{B_e},
\frac{D_f}{B_f},\frac{D_n}{B_n}\right).
$$

若同一块写入一次后使用 $R$ 次，每次平均承担 $1/R$ 块写入。若只在普通 SRAM 命中，外部读取可以消失，阵列写入仍在。实验一还限制了写阵列与乘加互斥，所以要把二者在同一阵列上的占用时间相加。这解释了为什么增加外存带宽后，阵列仍未达到满利用率。

**DRAM Bank-PIM。** 设 Bank $i$ 的本地读量和有效带宽为 $D_i,B_i$，外部命令和数据分别计入控制时间 $T_{\rm cmd}$ 与接口时间 $D_x/B_x$，有

$$
\begin{aligned}
T_{\rm read}&=\max_i\frac{D_i}{B_i},\\
T_{\rm io}&=\max(T_{\rm cmd},D_x/B_x),\\
T_{\rm bank}&\ge\max(F/P_b,T_{\rm read},T_{\rm io}).
\end{aligned}
$$

Bank 分布不均时，最慢的一个决定完成时间。用整堆 HBM 的总带宽去除总字节数，会把这一项平均掉。对于三类芯片，还要另外验证容量。若权重、尺度、激活、累加器和双缓冲在各自的存储区放不下，溢出流量会改变公式里的分子。

### 芯片面积、功耗与能效权衡

给定面积预算，增加 Macro 数量会挤占普通 SRAM、归约器和 NoC 的空间。若每个 Core 每隔 $\tau$ 秒需要换入 $d$ 字节，$c$ 个 Core 同时运转就要求外存持续提供 $cd/\tau$ 字节每秒。超过接口上限后，新 Core 只能分走其他 Core 的带宽。若削减缓冲导致同一输入要重放更多次，新增计算单元还可能降低总吞吐。

@fig-acc-array 把观察点从前面的单宏放大到 $2\times4$ 个宏。AccelCIM 在 28 nm 设计评估中以 4 TOPS 宏为基准，改变每个宏的 Bank 数量，分别考察广播、脉动传输和计算与 I/O 重叠。图中的 OL 表示支持重叠，NOL 表示不支持。应比较同一数据流、同一横坐标下的一对曲线。

![改变宏内 Bank 数量后的阵列能效和面积效率，AccelCIM Fig. 12 [[2]](#ref-2)](images/acc-overlap.png){.lightbox #fig-acc-array}

在这组设计中，支持重叠通常使能效下降约 25% 到 35%。但右图中 Bank 较多时，一些支持重叠的方案反而有更高的单位面积吞吐。多个 Bank 争用同一 I/O 端口时，更新权重占去的周期增加。新增电路虽然扩大了面积，却让已经铺好的乘加器少等了更多拍。这也解释了为什么单宏面积效率下降与阵列面积效率提高可以同时出现。

估算一次投影的能量，可以把有效 MAC 次数乘以每次能量，加上各级实际字节数乘以相应每字节能量，最后计入等待期间仍在消耗的静态功率，写成

$$
\begin{aligned}
E_{\rm move}&=\sum_l D_l e_l,\\
E&=MKN e_{\rm MAC}\\
&\quad+E_{\rm move}+P_{\rm static}T .
\end{aligned}
$$

各项必须使用互不重叠的能量边界。若宏的测量已经含本地权重访问，就不再把同一动作记入 SRAM 读能量。三维堆叠还要看功耗落在哪里。让上下层同一位置的 Bank 和 PE 同时繁忙，可以缩短连线，却会叠加局部热流。若热点要求降频或减少并发 Bank，持续带宽和持续算力要按降频后的工作点重新估算。

### 不同大模型工作负载的硬件需求

把不同负载放到同一张图，需要统一比较的算子。@fig-workload 只考察一次投影。横轴用总 MAC 数除以本次装入的不同权重元素数，纵轴是同时保留全部输入和输出时的字节数，不含权重、历史 KV 和临时部分和。普通稠密点都使用上文的 INT8 输入、BF16 输出和同一个矩阵，权重只装一次，因而横坐标为 $M$，纵坐标为 $66M$ KiB。

![统一投影下的权重复用与输入输出工作集，双对数坐标。底色标出优先检查的硬件资源，分界仅为教学参考](images/workloads.png){.lightbox #fig-workload}

单行 Dense Decode、四帧流式语音、32 个候选状态的世界模型分别取 1、4、32 行。ViT 取 $14\times14$ 个图像块，Prefill 取 512 行，Video DiT 取八帧、每帧 196 个位置。后者每个权重参与 1568 次 MAC，但同时保留输入和输出要 103488 KiB。分段计算能缩小激活工作区，若段间覆盖了权重，就得牺牲横轴上的复用。

MoE Decode 单独采用宽度 2176 的专家上投影。假定八行各选 16 个不同专家，所有选择互不重复，共 128 次专家调用，每份权重只用一次。将分发后的输入与专家输出全部物化，需 $128(6144+2\times2176)=1\,343\,488$ B，即 1312 KiB。若八行恰好选中相同的 16 个专家，横坐标会从 1 移到 8，物化条目数却可以不变。哪怕批大小相同，访问的专家集合也会改变硬件瓶颈。

图中用复用 16 次和工作集 2 MiB 作读图分界。实际交点要用前面的带宽、算力和可用容量重算。对照这些点，可以为不同负载选择首先检查的硬件计数器。

| 工作负载 | 优先检查 | 容易忽略的限制 |
|:---|:---|:---|
| 小 Batch Decode | 权重重装字节数、空闲槽位 | 长上下文会让不断追加和读取的 KV 占用同一外存接口 |
| Prefill、ViT | 每拍有效 MAC、广播树占用 | 多行能复用权重，输入和结果端口也要同步提速 |
| MoE Decode | 实际访问的专家并集、跨芯载荷 | 权重能放下时，偏斜访问仍会让个别 Core 排队 |
| 视频、DiT | 激活峰值、分块写回量 | 缓冲缩小可能迫使权重重新装填 |
| 流式语音 | DMA 启动和首项流水延迟 | 小块很难摊薄固定开销 |
| 世界模型 | 跨步权重保留时间、动态状态容量 | 下一步依赖上一步状态，未必能合成大矩阵 |

## 总结与思考

回到开头的两个宏。沿 $N$ 扩展，先检查能否同时送到两端的输入和两份独立的权重。沿 $K$ 扩展，先检查谁保留高精度部分和，谁负责最后一次相加。从一个 Tile 到多颗 Chiplet，接线虽然变长，这两个问题一直都在。

可以在实验一把并行槽位从 16 加到 32，保持 2048 KiB 双缓冲不变。为什么计算峰值翻倍，延迟却不变？再把 SRAM 翻倍，看看此时限制来自哪个端口。最后在实验二把八颗芯片增加到十六颗，24 个归约块不再能均分。即使给它们无限快的链路，最忙芯片承担的计算量又能降到单芯片的几分之一？

## 参考与引用

1. []{#ref-1}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022
2. []{#ref-2}**会议论文** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/pdf/2604.17692v1)，DAC 2026，arXiv:2604.17692v1
3. []{#ref-3}**技术文章** Sandisk，[Scaling the Memory Wall: Behind Sandisk’s High Bandwidth Flash for AI Inferencing](https://www.sandisk.com/company/newsroom/blogs/2025/scaling-beyond-the-wall-inside-sandisks-high-bandwidth-flash-for-ai)，2025
4. []{#ref-4}**产品资料** 后摩智能，[后摩漫界®M30](https://www.houmoai.com/55/ProductType.html)
5. []{#ref-5}**开发者文档** 后摩智能，[简介](https://developer.houmoai.com/hmdoc/m30/software-manual/latest/performance-evaluation-and-optimization/profiler_tool_guide/profiler/intro.html)，M30 Profiler 性能调试工具用户指南 2.6.0
6. []{#ref-6}**芯片手册** 后摩智能，[1. 概述](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/intro/index.html)，M50 芯片产品简介 1.0.0
7. []{#ref-7}**开发者文档** 后摩智能，[硬件特性](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/2_func/hardware.html)，PostMo-Runtime 运行时用户指南 1.6.0
8. []{#ref-8}**芯片手册** 后摩智能，[2. 功能介绍](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/latest/chip-manuals/M50_chip_introduction/functions/index.html)，M50 芯片产品简介 1.0.0
9. []{#ref-9}**厂商公告** 后摩智能，[后摩智能全系产品亮相中移合作伙伴大会，融入链长生态释放终端AI潜能](https://www.houmoai.com/1/41/NewsDetails.html)，2025
10. []{#ref-10}**会议报告** Sudeep Bhoja，[CORSAIR: An In-Memory Computing Chiplet Architecture for Inference-Time Compute Acceleration](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf)，Hot Chips 2025
11. []{#ref-11}**标准** Bita Darvish Rouhani 等，[OCP Microscaling Formats (MX) Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，Open Compute Project，v1.0，2023
12. []{#ref-12}**产品手册** 后摩智能，[1. 产品介绍](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-duo-m.2/LQ50_DUO_M.2_product_introduction/intro/index.html)，LQ50 Duo M.2 卡产品简介 1.0.6
13. []{#ref-13}**论文** Juan Gómez-Luna 等，[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814v7)，2022，arXiv:2105.03814v7
14. []{#ref-14}**技术文章** Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)
15. []{#ref-15}**会议论文** Young-Cheon Kwon 等，[25.4 A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021
16. []{#ref-16}**模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)
17. []{#ref-17}**技术资料** 后摩智能，[核心技术](https://www.houmoai.com/Technology.html)
18. []{#ref-18}**会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025
19. []{#ref-19}**会议论文** Ling Liang 等，[DIAMoND: Dynamic Inference for Adaptive Edge MOE with Heterogeneous In-NAND and Near-DRAM Compute Architecture](https://doi.org/10.1109/ISCA66397.2026.00078)，ISCA 2026
