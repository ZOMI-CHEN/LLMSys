<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.7 存算一体计算原理

::: {.source-credit}
By ZOMI
:::

做一次 $C\leftarrow A\times B+C$，乘法器要等多久？如果三个数都在寄存器里，下一条指令可能直接用上前一条的结果。如果 $B$ 还在内存里，处理器得先找到它，读出它，再把它送到乘法器面前。存算一体从这一步入手。能不能让保存 $B$ 的电路直接参与乘法？

## 从冯·诺依曼架构到存算一体 {#从存储墙到存算一体}

先沿着一次乘加找出三个位置。操作数保存在哪里，乘积在哪里形成，部分和又在哪里等下一项？

### 存算分离的计算机体系结构

经典冯·诺依曼计算机把指令和数据放在存储器中。控制器取指、译码，安排读写与执行。运算器接收操作数，完成算术或逻辑操作。对于这条乘加，旧 $C$ 与 $A,B$ 一起被使用，新 $C$ 还能成为下一次乘加的输入。

算一列点积时，累加器可以一直留住 $C$，等最后一项加完才写回。若接下来还要算另一列，$A$ 也可以复用。于是，三次读、一次写的逻辑依赖不一定产生四次外存访问。**存算分离**描述的是保存数据和形成乘积由不同电路承担，具体要搬多远，还取决于哪些操作数已经在近处。

### CPU、GPU 与 NPU 的数据通路

现代处理器有多级缓存、显式管理的缓冲区和专用阵列，控制方式各异。切换下图，先找保存权重的最后一级缓冲，再找乘加单元。特别留意哪些数据能直接留到下一拍。

::: {.panel-tabset}

#### Zen 4

![AMD Zen 4 执行引擎，Hot Chips 35，第 4 页 [[1]](#ref-1)](images/zen4.png){.lightbox #fig-nm-zen4}

从 @fig-nm-zen4 底部的 32K D-Cache 和 Load/Store Queues 开始。以浮点寄存器乘加为例，加载指令取得的数据成为物理寄存器中的操作数，右侧调度器在依赖满足后发射乘加。FP MAC 管线对寄存器操作数做乘加。结果可以转发给后续指令，只有保存结果时才经存储通路写回。

#### Hopper

![NVIDIA Hopper 的流式多处理器，Fig. 4 [[2]](#ref-2)](../04-GPUMicroarchitecture/images/sm.png){.lightbox #fig-nm-hopper width=68%}

@fig-nm-hopper 下方的 Tensor Memory Accelerator 能把全局内存中的张量块搬入共享内存（Shared Memory）。从 HBM 读取的分块先经过 L2。以异步矩阵指令 WGMMA [[3]](#ref-3) 的常用浮点形式为例，$B$ 来自共享内存，$A$ 可来自共享内存或寄存器，Tensor Core 执行乘加，累加结果由线程组的寄存器保存。同一块 $B$ 可以被多次使用，乘法仍在 Tensor Core 中完成。

#### TPU v1

![Google TPU v1 的功能模块与芯片布局，Fig. 1、2，沿用 5.6 组图 [[4]](#ref-4)](../06-NPUArchitecture/images/tpu-v1.png){.lightbox #fig-nm-tpu}

顺着 @fig-nm-tpu 的 Weight FIFO，权重从专用内存进入矩阵乘单元，在处理单元内停留。激活从 Unified Buffer 送来，乘积沿阵列累加，结果进入 Accumulators。权重驻留（Weight Stationary）让连续输入复用同一批局部权重。这里驻留的位置是乘加阵列中的寄存器。

#### Da Vinci

![华为 Da Vinci 数据通路，Hot Chips 31，第 9 页 [[5]](#ref-5)](../06-NPUArchitecture/images/davinci.png){.lightbox #fig-nm-davinci}

[上一节](../06-NPUArchitecture/section.qmd) 的昇腾 NPU 用多级缓冲组织分块。沿 @fig-nm-davinci 的矩阵路径，操作数经片上缓冲分送到 L0A、L0B，Cube 读它们做小矩阵乘，部分和留在 L0C。沿归约维换下一对输入块时，已有的结果可以接着累加，归约结束才交给后续处理。
:::

这四种实现都能减少外存访问。要判断是否发生存内计算，可以检查阵列读出的是权重，还是已经与输入有关的乘积。

### 移动 SoC 与统一内存

在移动系统里，一张图像可能先经图像处理器，再送往神经网络。让几个引擎访问同一份图像，可以省下引擎之间的整份复制。引擎内部如何取得每一块像素和权重，是另一个问题。

::: {.panel-tabset}

#### Hexagon

![Qualcomm Snapdragon 8 Gen 3 的 Hexagon NPU，白皮书 Fig. 4 [[6]](#ref-6)](images/hexagon.png){.lightbox #fig-nm-hexagon}

@fig-nm-hexagon 右侧的 Tensor、Scalar 和 Vector 单元都靠近 Large Shared Memory。矩阵任务由张量单元取得分块、完成乘加，向量单元可以接手逐元素处理。共享缓冲让中间张量有机会留在引擎内。图中没有展开累加寄存器的组织，不能据此推算每拍能读多少位。

#### Apple M1

![Apple M1 及同一封装上的内存，Apple Newsroom [[7]](#ref-7)](images/apple-m1.jpg){.lightbox #fig-nm-m1 width=80%}

@fig-nm-m1 右侧是内存封装。统一内存（Unified Memory）[[8]](#ref-8) 允许多个计算引擎共享同一份数据。部署到 Apple Neural Engine 的投影仍需读取张量，在引擎内完成乘加和累加，再供下一算子使用。Apple 的 Transformer 案例 [[9]](#ref-9) 里，短序列长度从 32 增到 128，部分配置的延迟变化很小，读取权重的时间掩盖了新增计算。封装照能说明器件位置，无法确定 ANE 内部的乘法器布线或累加器位宽。
:::

### 存储墙与数据搬运开销 {#计算能力与存储带宽的差距}

看 [5.1 的 LLMSys-50B](../01-ChipWorkloads/section.qmd)。在单请求 Decode 中，一块权重用完后，往往要等其余各层都算过一遍才会再用。即使上一拍的部分和能立刻复用，跨越几十层的权重也未必还在片上。

把一次共同使用权重的输入排成 $M$ 行，一行可以来自一个请求，也可以是 Prefill 中的一个 token。只取 FFN 的 Up Projection，暂时不算并行的门控分支。沿用行向量约定，

$$
\begin{aligned}
Y&=XW,\quad F=2MKN,\\
X&\in\mathbb R^{M\times K},\quad K=6144,\\
W&\in\mathbb R^{K\times N},\quad N=30720 .
\end{aligned}
$$

一次乘加计两个浮点操作。输入、权重和输出都以 BF16 存放，每个元素占 2 B。假设计算侧从外存各读一次输入和权重，写一次结果，没有中间值溢出到外存，则

$$
\begin{aligned}
D_W&=2KN=360\ \mathrm{MiB},\\
D_X&=2MK,\quad D_Y=2MN .
\end{aligned}
$$

![单行 BF16 上投影经过外部接口的两种路径](images/projection.png){.lightbox #fig-nm-projection}

[]{#从计算中心到存储中心}沿 @fig-nm-projection 的虚线统计一次调用。左图由主机从外存读 $X,W$、写 $Y$，右图由主机发 $X$、收 $Y$，权重已经在存储侧就位。两边都让输入和输出各过一次接口，不另计它们在上游的准备。若输入已经在主机片上，或结果直接供下一级存内算子使用，就要按实际位置改账。

当 $M=1$ 时，输入只有 12 KiB，输出只有 60 KiB。权重是两者之和的 **5120 倍**，两条路径的总流量之比则是 $5121:1$。两侧都要完成 188743680 次乘加。

沿用 5.1 的教学芯片，峰值为 1 PFLOP/s，外存带宽为 4 TB/s。算完这些乘加的理想时间仅为 $0.3775\ \mu\mathrm{s}$，按峰值带宽把权重读一遍就要 $94.37\ \mu\mathrm{s}$。若要求两者同时结束，单是供给权重就要 1 PB/s。这个差距说明了存储墙怎样出现在一条具体的指令流里。

[]{#数据搬运的时间与能量开销}搬运 $D$ 字节的时间为 $D/BW_{\mathrm{eff}}$。随机短读可能反复等行激活，有效带宽要按相同粒度和访问模式测量。路径越长，沿途需要充放电的位线、路由器和接口也越多。

![Horowitz 在 ISSCC 2014 给出的 45 nm 工艺下 64 bit 访问能量估算，横轴为对数刻度，按报告第 32 页数据绘制 [[10]](#ref-10)](images/energy.png){.lightbox #fig-nm-energy width=86%}

@fig-nm-energy 中绿色条从 8 KB 缓存的约 10 pJ 增长到 1 MB 缓存的约 100 pJ，最下方的红色区间对应 DRAM 的 1.3～2.6 nJ。即使读出同样的 64 bit，驱动的电路也相差很大。这组历史数据适合解释数量级，估算今天一颗 HBM 系统的功耗则需要重新测量。

把一次执行中第 $l$ 级实际搬运的字节数记为 $D_l$，对应单位字节能量为 $e_l$。在各级能量没有重叠计费的前提下，动态能量可分解为

$$
E_{\mathrm{total}}=N_{\mathrm{MAC}}e_{\mathrm{MAC}}+
\sum_l D_l e_l+E_{\mathrm{control}} .
$$

同一份权重可能只穿过外部接口一次，却从片上缓冲读出几十次。若再把静态功耗计入系统能量，执行时间延长也有代价。由此可以分别追问，哪些 $D_l$ 能靠复用降低，哪些 $e_l$ 能靠缩短连线降低？

## 近存计算与存内计算

把乘加单元放在存储控制器旁、放到每组 Bank 旁，或者让存储单元直接生成乘积，三种方案都能缩短数据路径。区分它们的一个办法是追踪第一次乘法发生在哪里。

### 计算位置与存算架构分类 {#存算架构的分类}

文献中 Processing-in-Memory（PIM）和 Computing-in-Memory（CIM）的用法有交叉。本书用**存算一体**统称这类设计。近存计算让独立逻辑靠近数据，Bank 级 PIM 进一步利用各存储体的局部通路。存内计算则让阵列及其紧耦合的读出电路参与运算。这里按数据路径划分，Bank 级 PIM 也可以归入广义近存计算。

![同一矩阵乘的四种计算位置。虚线为外部接口，粗箭头表示权重供给，右侧三列画出输入与结果的往返](images/positions.png){.lightbox #fig-nm-positions}

从 @fig-nm-positions 左边往右看，先是 MAC 移到外部接口的存储侧，再是行缓冲（Row Buffer）能直接给多个局部 MAC 供数。最右边蓝色格子表示乘积在阵列中形成，最先离开阵列的可能已经是列上的和。图中为便于比较省去了缓存层级和控制线，最右栏也不要求沿用 DRAM 的行缓冲结构。

讨论具体芯片还要另问两件事。**计算方式**决定在哪一步把信号解释成数字，数字逻辑、模拟运算和混合信号电路可以出现在同一颗芯片上。**存储介质**决定信息怎样保存，SRAM、DRAM、RRAM、PCM 和 Flash 都有各自的写入与保持条件。HBM 是以 DRAM 为基础的堆叠存储体系。看到 SRAM-CIM 这个名字，也还无法判断它用加法器还是电荷来累加。

### DRAM 近存计算与 UPMEM {#dram-近存计算}

UPMEM [[11]](#ref-11) 把可编程的 DPU（DRAM Processing Unit）放在 DRAM 数据旁。主机先决定哪段数据分给哪个 DPU，向设备装入程序和初始数据，然后启动执行。若下一轮仍由同一个 DPU 处理这段数据，就可以让数据继续留在本地。

![UPMEM 的主机、内存模组与单芯片内部结构，Gómez-Luna 等，Fig. 1 [[11]](#ref-11)](images/upmem.png){.lightbox #fig-nm-upmem}

@fig-nm-upmem 右边每个 DPU 都有自己的 64 MB 主存储体（MRAM）、64 KB 工作存储器（WRAM）和 24 KB 指令存储器（IRAM）。图中 MRAM 指 Main RAM。程序通过 DMA 把一段数据从 MRAM 调入 WRAM，再由流水线执行指令。图右下角的八份结构可以并行工作，跨 DPU 交换数据则需要主机协调。局部搬运、计算和汇总都进入执行时间。

以两个 DPU 为例。沿输出维 $N$ 分列，$W=[W_1,W_2]$，两个 DPU 各自算 $Y_i=XW_i$，结果按列拼回 $Y=[Y_1,Y_2]$。沿归约维 $K$ 分行，输入也跟着拆开，两个 DPU 都要产生全部输出通道的部分和。

$$
\begin{gathered}
X=[X_1,X_2],\quad W=\begin{bmatrix}W_1\\ W_2\end{bmatrix},\\
Y=X_1W_1+X_2W_2 .
\end{gathered}
$$

![绿色为各处理单元持有的权重区域。按列切分后拼接，按行切分后逐元素相加](images/split.png){.lightbox #fig-nm-split}

将 @fig-nm-split 扩展到 $P$ 个处理单元，不计传输协议，左图所有接收端合计收到 $P D_X$，右图只收到 $D_X$。代价出现在紫色区域。右图若把每份部分和都交回主机，按每元素 $s$ 字节计，主机要收 $PMNs$ 字节。输出较宽时，宁可多发几份窄输入，也可能比收回多份宽结果更划算。

接收端的字节数还不能直接换算成总线时间。给所有 DPU 发相同的输入，和给它们各发不同的权重分片，会走出不同的带宽曲线。

![UPMEM 主机传输实测，左图改变传输大小，右图改变同一 Rank 中的 DPU 数量，Gómez-Luna 等，Fig. 10 [[11]](#ref-11)](images/bandwidth.png){.lightbox #fig-nm-bandwidth}

@fig-nm-bandwidth 左图中，小块传输的持续带宽随长度增长。右图每个 DPU 传输 32 MB，64 个 DPU 并行时，主机下发不同数据约为 6.68 GB/s，回收约为 4.74 GB/s。红色三角形代表广播，同一缓冲区被多次使用，主机缓存局部性更好，有效带宽达到 16.88 GB/s。若拿这个数去估计不同权重分片的装入时间，就会低估开销。

这里借用矩阵分块分析通信。UPMEM 的 DPU 是可编程处理器，实测曲线描述主机传输，不能据此赋予 DPU 专用 BF16 矩阵引擎的吞吐量。

### HBM-PIM 与 Bank 级计算 {#hbm-pim-与-bank-级并行}

DRAM 激活一行时，存储电容与位线共享电荷，感测放大器辨认并恢复微小的电压差，整行数据暂存在行缓冲中。普通读命令再选出其中一部分，通过共享通路送往接口。多个 Bank 各自打开一行时，内部同时可用的数据可能远多于外部接口一次能送走的数据。

![Samsung 的 HBM 与 HBM-PIM，左下放大 Bank 和 PCU [[12]](#ref-12)](images/samsung.jpg){.lightbox #fig-nm-samsung width=88%}

顺着 @fig-nm-samsung 的虚线看，权重从激活行的行缓冲送到附近的可编程计算单元（PCU）。Kwon 等人的 HBM2 原型 [[13]](#ref-13) 用 16 路 SIMD 并行做半精度运算。主机可以向多个计算单元分发相同输入，各单元用本地权重更新不同的部分和。

以 Samsung 公开模拟器 [[14]](#ref-14) 的一条 MAC 为例，控制寄存器文件 CRF 保存指令，局部通用寄存器提供输入，Bank 提供权重，累加结果可留在 GRF_B。后续指令继续更新它，最后把结果写回 Bank 供主机读取。若分片沿 $K$ 展开，主机或下一级还要把同一输出的部分和加起来。

设每条内部通路每秒能提供 $b_i$ 字节，$u_i$ 为该通路真正提供所需权重的时间比例。对于每个权重占 $s_w$ 字节、只用一次的矩阵向量乘，可以写出

$$
\begin{aligned}
BW_{\mathrm{int,peak}}&=\sum_i b_i,\\
BW_{\mathrm{eff}}&\leq \min\left(\sum_i u_i b_i,\ \frac{s_w P_{\mathrm{PIM}}}{2}\right).
\end{aligned}
$$

第二项把存储侧每秒能做的浮点操作数换成能消化的权重字节数。若只有一半 Bank 持有当前所需的分片，其余通路再宽也帮不上忙。行冲突、刷新、共享命令和同步还会进一步降低 $u_i$。外部带宽 $BW_{\mathrm{ext}}$ 则限制输入、回传和重新装载，三种带宽不能互换。

### 三维近存计算与混合键合

如果 DRAM 的制造工艺不适合容纳复杂逻辑，可以让存储与逻辑各用一片裸片（Die），再把两片面对面连接。北京大学 Cong Li、上海交通大学 Chen Zhang、后摩智能 Qiang Wu、东南大学司鑫等人在 H²-LLM [[15]](#ref-15) 中研究了这种近存结构。

![混合键合截面与逻辑裸片面积开销，Li 等，Fig. 4 [[15]](#ref-15)](images/hb-io.png){.lightbox #fig-nm-hb-io width=76%}

@fig-nm-hb-io 左图的铜接点把 DRAM 引到下层逻辑。减小间距能放下更多并行连接。右图的面积开销随引脚数增加，因为逻辑层还要为接口配置控制与布线。把接口直接放到每个 Bank 下方后，还得决定各条通路给谁用。

![普通内存通道和混合键合近存通道，Li 等，Fig. 5 [[15]](#ref-15)](images/hb-chip.png){.lightbox #fig-nm-hb-chip}

@fig-nm-hb-chip 中间的 Memory Die 在上，Logic Die 在下。每个 Bank 经专属 HB Controller 接到近存处理单元（NMP PE）。右图的权重和输出各有局部缓冲，输入则有一份全通道共享的 Input Global Buffer。同一通道在普通访问与近存模式之间切换，避免两种请求同时争用行缓冲。

![按输出列切分的通道内执行顺序，Li 等，Fig. 6 [[15]](#ref-15)](images/hb-flow.png){.lightbox #fig-nm-hb-flow width=85%}

沿 @fig-nm-hb-flow 的编号读一次。① 各 Bank 先把分散的输入片段送到共享缓冲，拼成通道所需的输入。② 各 PE 从本地 Bank 取不同的权重列。③ 共享缓冲分发相同输入，浮点单元完成各自的点积。④ 输出经局部缓冲写回 Bank。按 $N$ 切分让 PE 之间无需彼此传部分和，跨通道结果仍由主机收集。整网的通道分配留到 [5.9](../09-LLMCIM/section.qmd)。

### 从近存计算到 SRAM 存内计算 {#从近存计算到存内计算}

Bank 旁的 PCU 仍要读到一串完整的权重位。再走近一步，可以利用存储单元里的状态控制一条读出支路。输入决定这条支路何时接通，权重决定接通后有没有贡献。这样，离开单元的信号已经包含两个操作数的信息。

![Bank 旁乘加、SRAM 阵列内计算与堆叠供数的路径示意，技术路线见 Samsung [[12]](#ref-12) 和后摩智能 [[16]](#ref-16)](images/hierarchy.png){.lightbox #fig-nm-hierarchy}

@fig-nm-hierarchy 左栏先读出完整权重，中栏的局部读出已经受输入控制。右栏再加一层存储，解决的是**下一批权重从哪里来**。堆叠方式和乘法位置可以分别选择。

![后摩智能官网的 SRAM CIM 与 3D CIM 概念图，原图并列 [[16]](#ref-16)](images/houmo.png){.lightbox #fig-nm-houmo width=76%}

@fig-nm-houmo 左边标出计算所在的存储层，右边增加了垂直堆叠。一种可能的数据流是上层供给权重块，底层反复使用。每次换块都要付出垂直传输和写入成本。公开图只展示技术路线，下面研究论文里的电路与通道数量各自属于论文方案。

![从全局缓冲、核心到存算宏，Xue 等，AccelCIM Fig. 1 [[17]](#ref-17)](images/acc-hierarchy.png){.lightbox #fig-nm-acc-hierarchy width=86%}

在北京大学 Chenhao Xue、东南大学 An Guo 和司鑫、后摩智能 Wei Gao 与 Qiang Wu 等人的 AccelCIM 中，@fig-nm-acc-hierarchy 左边是片外 DRAM，中央的路由器把分块送到各核心。放大一个核心，除了 SIMD 单元和缓冲，还有多个存算宏（CIM Macro）。宏封装了一组存储阵列和局部计算、读出电路。接下来先把它缩到只有四行。

## 存储阵列的计算原理

把一个点积分解成单元上的乘法和列方向的求和，就能看出存储器天然提供了哪些条件。每个单元已经保存一个操作数，一条行线可以把另一个操作数送到许多列，同一列上又有一条共享的读出路径。最难的一步是让共享路径上的信号保留足够多的信息。

### 存储单元与矩阵向量乘法 {#从存储单元到矩阵向量乘法}

先看一块只有 16 个单元的阵列。每个单元存一位，输入沿行送入，输出沿列读出。输入和权重都取无符号的 0 或 1，列上的和允许大于 1。

$$
\begin{gathered}
X=\begin{bmatrix}1&0&1&1\end{bmatrix},\\
W=\begin{bmatrix}
1&0&1&0\\
0&1&1&0\\
1&1&0&1\\
0&1&1&1
\end{bmatrix}.
\end{gathered}
$$

先只看第二列。四个单元存着 $[0,1,1,1]^\mathsf T$。第一行虽被选中，权重却是 0。第二行权重为 1，输入却没有选中它。只有第三行和第四行各贡献一个 1，所以 $y_2=0+0+1+1=2$。

![四行输入选通存储单元，蓝格贡献 1，右侧列出每行乘积，底部按列累加](images/binary.png){.lightbox #fig-nm-binary}

@fig-nm-binary 里橙色字线（Word Line）对应第 1、3、4 行，灰色虚线对应未选中的第 2 行。顺着紫色位线（Bit Line）往下数，第一列的两个 1 来自第 1、3 行，第三列的两个 1 来自第 1、4 行。虽然四列结果相同，参与计算的单元并不相同。把右边的行向量相加，就得到

$$
\begin{aligned}
Y&=[1,0,1,0]+[1,1,0,1]\\
 &\quad+[0,1,1,1]\\
 &=[2,2,2,2].
\end{aligned}
$$

把输入的第二个元素也改为 1，输出就增加 $W$ 的第二行，变成 $[2,3,3,2]$。这给出了一个检查硬件映射的简单办法。先依次只选一行，输出应还原对应的权重行，再同时选两行，检查输出能否区分一份贡献和两份贡献。

普通 SRAM 读端口只需要回答“这一位是 0 还是 1”。若两个单元都使同一根预充电位线放电，等它们把电压拉到底再读，只能知道至少有一路导通。**多行选通提供了并行性，读出电路决定这些贡献能否相加。** 要拿到整数 2，可以在汇合前分别判决每个乘积，也可以让两份电荷先汇合，趁它们仍可分辨时再测量。

### 数字存算与局部逻辑计算 {#数字存算的逻辑运算与累加}

普通 6T SRAM 存储单元（Bitcell）用两只交叉耦合的反相器保存 $Q,\bar Q$，另有两只访问管。读之前，预充电路把一对位线拉到相同电位。字线 WL 升高，访问管接通，一侧位线略微放电。感测放大器将微小差分再生为完整逻辑电平。若读出的仍是 $w_{ij}$，输入还要在后面的乘法器与它相遇。

以增加了独立读支路的单元为例，让一只晶体管受 $Q$ 控制，另一只串联晶体管受输入 $x_i$ 控制。先把读位线预充到高电平。输入为 0，支路截止，无论存什么都不放电。输入为 1，只有 $Q=1$ 的单元能放电。把检测到放电解释为逻辑 1，就得到一位乘积。

$$
p_{ij}=x_i\land w_{ij},\qquad y_j=\sum_{i=1}^{K}p_{ij}.
$$

物理低电平可经反相恢复成逻辑 1。普通 6T SRAM 的存储节点直接连着访问管，多行共用差分位线可能引起读扰，需要隔离读写路径、分组读出或先做局部逻辑。

也可以在一小组单元旁放置局部计算单元（Local Computing Cell，LCC）。字线选择参与本拍的权重，短局部位线把权重状态送到邻近逻辑。不同组保留彼此独立的节点，才有可能同时得到多个乘积。司鑫等人的 6T SRAM 宏 [[18]](#ref-18) 把权重逐位乘加、位线头部选择和增大感测裕量的放大器结合起来。其中紧凑的 6T LCC 执行乘法，权重逐位计算拉开了待读信号的间距，感测过程涉及模拟量。判断求和在哪个域进行，要看多个乘积汇合之前是否已经分别判决。

![同一列的数字计数、电流与电荷。三条路径均按一个有效乘积归一化，SRAM 路径参见 Houshmand 等 Fig. 3 [[19]](#ref-19)](images/domains.png){.lightbox #fig-nm-domains}

@fig-nm-domains 左图把各个乘积保留在独立的局部节点上。两两相加，第一层的结果可以是 0、1、2，需要两位。第二层可以得到 0 到 4，需要三位。一般地，$L$ 个一位乘积的精确计数需要 $\lceil\log_2(L+1)\rceil$ 位。并行加法树用更多布线和加法器换取较少的串行步骤，复用一个累加器则要多等几拍。若中途只保留最低位，前面的 2 会变成 0。

二值网络还常把位 $b$ 解释成 $2b-1$。此时两位相同，乘积为 $+1$，两位不同，乘积为 $-1$。设相同的位置有 $c$ 个，则点积为 $c-(K-c)$。令 $W_{:j}$ 表示第 $j$ 列的编码位，得到

$$
y_j=2\operatorname{Popcount}\bigl(\operatorname{XNOR}(X,W_{:j})\bigr)-K .
$$

再看第一列。输入位与权重位在前三个位置相同，最后一个位置不同，双极性点积恰好也是 2。换到第二列，两者只在后两个位置相同，双极性点积就是 0，而无符号点积仍是 2。选 AND 还是 XNOR，要从数值编码推导。

![AccelCIM 的数字存算宏模板，Xue 等，Fig. 4 [[17]](#ref-17)](images/acc-macro.png){.lightbox #fig-nm-acc-macro width=76%}

沿 @fig-nm-acc-macro 右边的输入缓冲向左读。先把一个 8 bit 权重切成四片，每片 2 bit，分放在不同 SRAM 子阵列。① 输入缓冲每拍广播两个输入位平面。② 字线驱动器在各子阵列各选一行，取出对应分片。③ 子阵列边缘的小乘法器同时得到局部乘积。这里一条物理字线能选出一整排数据，图中的逻辑点积长度不等于同时拉高的字线数。

④ 每片先由通道加法树（Channel-wise Adder Tree）将同一位权、不同输入通道的乘积相加。⑤ Bank 内的权重加法树（Weight-wise Adder Tree）按分片的位置对齐、合并这些和。若把无符号的第 $t$ 对输入位记为 $u_{it}$，第 $s$ 片权重记为 $v_{is}$，固定一个输出列，等价的寄存器更新是

$$
\begin{aligned}
P_{ts}&=\sum_i u_{it}v_{is},\\
H_t&=\sum_{s=0}^3 4^sP_{ts},\\
R_{t+1}&=R_t+4^t H_t,\quad R_0=0 .
\end{aligned}
$$

例如高一片权重乘出的 3 要按 12 加入 $H_t$。若这一项还来自第二对输入位，它最后贡献 48。移位累加寄存器在各轮之间保存已对齐的和。这个模板每拍接收两位，8 位输入要四拍送完，流水线填满后可每四拍接收一组新输入。首个结果还要等树上的流水级，带符号运算也要单独处理最高位。更细的电路优化放在 [5.8](../08-DigitalCIM/section.qmd)。

### 模拟存算与电流、电荷累加 {#模拟存算的电流与电荷计算}

回到 @fig-nm-domains 中栏。第三、四行各开一条支路，每条产生 $I_0$，读出 $2I_0$ 就代表 2。电阻交叉阵列与 SRAM 都能产生这种列电流，但决定每条支路电流的物理量不同。

电阻型交叉阵列可以把乘法本身也交给器件。先让第 $i$ 行的输入电压为 $V_i$，第 $j$ 列由感测电路维持在接近零电位。在读出范围内，若交叉点可近似为线性电导 $G_{ij}$，由欧姆定律和基尔霍夫电流定律分别得到

$$
\begin{aligned}
I_{ij}&=V_iG_{ij},\\
I_j&=\sum_i I_{ij}=\sum_i V_iG_{ij},\\
\mathbf I&=\mathbf V\mathbf G .
\end{aligned}
$$

例如把第二列两个有效的 1 都写成 $10\ \mu\mathrm S$，输入 1 对应 $0.1\ \mathrm V$，暂把关断电导视为零。每个单元贡献 $1\ \mu\mathrm A$，列端读到 $2\ \mu\mathrm A$。若列端电位升高到 $0.01\ \mathrm V$，仅看这两条正向支路就只贡献 $1.8\ \mu\mathrm A$。第二行输入为零却有非零电导，此时还会反向分流 $0.1\ \mu\mathrm A$，净电流只剩 $1.7\ \mu\mathrm A$。实际阵列还会有行线压降，离驱动端更远的单元看到的电压更低，误差也随同一时刻导通的支路数量改变。

**负权重怎样写入？** 电导通常非负。用一对器件的电导差表示权重，令 $w_{ij}=\alpha(G^+_{ij}-G^-_{ij})$，输入 $V_i=\beta x_i$。两条列电流之差满足

$$
y_j=\frac{\alpha}{\beta}(I_j^+-I_j^-).
$$

两边都很大的电流可能只相差一点。先分别量化再相减，需要两边的读出都保留这点差值。先在模拟域求差，能缩小转换器要覆盖的差分范围，却更依赖两侧匹配。差分编码还会占用额外单元和连线。

**SRAM 电流域。** 权重位控制晶体管是否导通。令各有效支路在短时间窗 $T$ 内近似提供 $I_0$，则位线移走的电荷为 $\sum_i\int_0^T I_i(t)\,\mathrm dt$。第二列有两条支路，贡献约 $2I_0T$。位线一旦放到底，延长时间就不能再分辨支路数。

**SRAM 电荷域。** 看右栏，每个有效乘积先在局部电容上留下电荷变化 $q$。读出时才把电容接到共同节点。假设 $L$ 个相同电容 $C$ 从同一参考电压开始，寄生电容为 $C_p$，总电容 $C_{\rm tot}=LC+C_p$，则

$$
|\Delta V_j|=\frac{\sum_i Q_i}{LC+C_p}
             =\frac{q}{LC+C_p}\sum_i p_{ij}.
$$

例如 $L=4$、$C=10\ \mathrm{fF}$、$C_p=10\ \mathrm{fF}$、$q=1\ \mathrm{fC}$，一个计数只差 20 mV。第二列测到 40 mV，除以 20 mV 仍得 2。再接入四只相同电容，即使没有新增有效乘积，读数也会降到约 22.2 mV。读出尺度必须跟着总电容变。

**输入怎样送进去？** 可以用数模转换器改变电压幅度，也可以固定电压 $V_0$，把脉宽设成 $t_i=\tau |x_i|$。后者在积分节点上得到 $Q_j=V_0\sum_i t_iG_{ij}$，再用极性或分相读出处理符号。位串行方案每轮只送一位，最后按位权合并。幅度精度、计时分辨率和执行轮数由此可以互相交换。

![IBM HERMES 芯片、核心互联、PCM 核心与全局数字处理单元，Le Gallo 等，Fig. 1 [[20]](#ref-20)](images/hermes.png){.lightbox #fig-nm-hermes}

@fig-nm-hermes 的 b 图中，64 个核心用红、紫两组连线交换数据。要看一个数字输入怎样穿过阵列再变回数字，先把 c 图单独放大。

![HERMES 核心内的 PCM 阵列、双侧转换与局部数字处理，Le Gallo 等，Fig. 1c [[20]](#ref-20)](images/pcm-col.png){.lightbox #fig-nm-pcm-col width=52%}

从 @fig-nm-pcm-col 的 ③ 出发，输入调制器把数值大小编码为脉冲宽度（PWM）。① 中 PCM 的电导决定脉冲持续期间流过的电流，同列电流汇合。④ 处分别得到正、负两路无符号 12 bit 转换结果。两路经一条 24 bit 总线送入 ⑤ 的 LDPU 寄存器，保留两份读数，方便分别校正增益和偏移。LDPU 通过 FP16 乘加完成校正与合并，按输出尺度量化到 INT8。两路各有误差，拼接后的总线宽度不能当成一次转换的有效精度。

![单相与四相 PWM 的连接和时序，Le Gallo 等，Extended Data Fig. 4 [[20]](#ref-20)](images/pcm-timing.png){.lightbox #fig-nm-pcm-timing}

@fig-nm-pcm-timing 的 a 图标出 PP、PN、NP、NN 四种极性组合。b 图在一个调制窗内同时施加正负输入。c 图把组合分开，四个窗依次测量，再按同号相加、异号相减恢复结果。分相便于隔离不同极性的误差，光是调制阶段就由 $T_{\rm PWM}$ 延长到 $4T_{\rm PWM}$。

### 多比特计算与跨阵列归约 {#多比特计算与部分和归约}

由一位乘积扩展到多位整数，可以沿用 [5.2 的数值编码](../02-NumericFormats/section.qmd)。设无符号输入和权重分别有 $b_x$ 和 $b_w$ 位，把各位拆开，先在同一对位平面上沿行累加，再恢复位权。

$$
\begin{aligned}
x_i&=\sum_{a=0}^{b_x-1}2^a x_{i,a},\qquad
w_{ij}=\sum_{b=0}^{b_w-1}2^b w_{ij,b},\\
y_j&=\sum_i\left(\sum_a 2^a x_{i,a}\right)
              \left(\sum_b 2^b w_{ij,b}\right)\\
&=\sum_{a,b}2^{a+b}\underbrace{\sum_i x_{i,a}w_{ij,b}}_{c_{abj}} .
\end{aligned}
$$

取输入 $[3,2]$ 和权重 $[1,3]^\mathsf T$。这次让输入每拍只送一位，权重的两个位平面并排放置。切换下图的两拍，绿色两组权重始终不变，蓝色部分随输入更新。

<iframe src="labs/diagram.html?cycle" title="两拍恢复无符号点积" width="100%" height="410" style="border:0"></iframe>

第一拍，输入低位 $[1,0]$ 与两组权重分别相与，得到 $[1,0]$ 和 $[0,0]$，加法树合成 $1+2\times0=1$。第二拍换成 $[1,1]$，计数变成 2 和 1，合成 4。它来自输入高位，累加器要加的是 $4\times2$，于是从 1 变成 9。若换成 4 位乘 4 位，16 对位平面可以用四组并排的读出电路分四拍处理。

补码的最高位权为负。以下代码把这个差别放在移位累加时处理，按低位开始取位。同一组比特按两位补码解释，输入变为 $[-1,-2]$，权重变为 $[1,-1]$，结果随之变成 1。

~~~python
def bit_dot(x, w, bits, signed=False):
    assert len(x) == len(w)
    scale = [1 << i for i in range(bits)]
    if signed:
        scale[-1] *= -1
    total = 0
    for a, sa in enumerate(scale):
        for b, sb in enumerate(scale):
            count = sum((u >> a) & (v >> b) & 1 for u, v in zip(x, w))
            total += sa * sb * count
    return total

assert bit_dot([3, 2], [1, 3], 2) == 9
assert bit_dot([3, 2], [1, 3], 2, signed=True) == 1
~~~

还有第二个维度需要归约。即使单元能精确表示一个完整权重，阵列也未必有足够多的行放下一个点积。回到 BF16 投影。假设每个逻辑块容纳 $256\times256$ 个权重，则

$$
\begin{aligned}
N_K&=\left\lceil\frac{6144}{256}\right\rceil=24,\\
N_N&=\left\lceil\frac{30720}{256}\right\rceil=120,\\
N_{\mathrm{tile}}&=24\times120=2880 .
\end{aligned}
$$

![同一行输入经总线分发，同一列的 24 份部分和分别按三种方式归约。底部为全部输出的回传量](images/tiles.png){.lightbox #fig-nm-tiles}

@fig-nm-tiles 中每个 $X_i$ 包含 256 个元素，要送到同一块行的 120 个目的地。一次广播可以只从源端读一遍，末端合计仍要接收 $120\times12\ \mathrm{KiB}=1.40625\ \mathrm{MiB}$。紫色的一列对应 256 个输出通道，来自 24 个行块的结果必须按相同通道编号相加，

$$
Y_j=\sum_{i=1}^{24}X_iW_{ij},\qquad j=1,\ldots,120 .
$$

若每块先产生 FP32 部分和，再把它们全送到同一个归约点，单行就产生 $24\times30720\times4=2.8125\ \mathrm{MiB}$，是最终 BF16 输出的 **48 倍**。若每 6 块先局部相加，跨组接口只需承接 4 份，降到 480 KiB。加法总数没有变化，改变的是长连线上出现的中间值数量。最右侧一直在本地累加，最后舍入到 BF16，只回传 60 KiB。

2880 是逻辑分块数。假设一个 4 bit 权重由四个一位单元存储，完全展开就需要四倍的单元容量。若每个位平面再用一对阵列做差分，容量还要翻倍。也可以用较少的物理阵列分批写入这些块，代价是多轮执行与编程。这个估算没有把 BF16 当成 16 位整数，浮点指数对齐和舍入还要由相应的数据通路完成。

### 数模混合存算

在一个 8 位乘 8 位的点积里，$c_{00}$ 多计一个 1，结果只差 1。若 $c_{66}$ 多计一个 1，结果会差 $2^{12}=4096$。能否让那些误差代价大的部分积走数字路径，另一些在模拟域合并，从而少用一些加法器？

东南大学与香港城市大学的 An Guo、北京大学与后摩智能的 Zhihang Yuan、东南大学的司鑫等人在一款 22 nm、64 kB 的混合宏 [[21]](#ref-21) 中给出了具体划分。它还解决了一个实际问题，一列只有 128 个通道，更长的点积得跨多拍才能算完。

![数字与模拟单元及阶梯状部分积分区，Guo 等，Fig. 4 [[21]](#ref-21)](images/hy-map.png){.lightbox #fig-nm-hy-map}

看 @fig-nm-hy-map 右侧的分界线。输入高四位配 $W[7:2]$ 走数字路径，配 $W[1:0]$ 走模拟路径。输入低四位只有配 $W[7:6]$ 时走数字路径，配 $W[5:0]$ 都走模拟路径。切换下表的编码，点选任一格，可以检查一次计数误差会向哪个方向传播。

<iframe src="labs/diagram.html?hybrid" title="八位输入和八位权重的部分积位权及误差贡献" width="100%" height="610" style="border:0"></iframe>

两域各占 32 格。分区没有沿等位权线切开，例如 $(4,2)$ 与 $(3,3)$ 都带 $2^6$ 的权重，却分属两侧。用 $\mathcal D,\mathcal A$ 表示两组格子，$s_a,t_b$ 表示两操作数各位的符号，补码最高位取 $-1$，其余取 $+1$。令 $d_{ab}=s_at_b2^{a+b}$，省略输出列下标，便有

$$
\begin{aligned}
\widehat y&=\sum_{\mathcal D}d_{ab}\widehat c_{ab}
           +\sum_{\mathcal A}d_{ab}\widehat c_{ab},\\
\widehat y-y&=\sum_{a,b}d_{ab}(\widehat c_{ab}-c_{ab}).
\end{aligned}
$$

这个分解用来追踪误差，电路可以一次读出一组加权和。两个符号位相乘又回到正号。某格位权大也不一定主导误差，还要看该格出错的频率，以及不同格的误差如何叠加。

![长点积的四个输入位组合与周期内累加，Guo 等，Fig. 5 [[21]](#ref-21)](images/hy-time.png){.lightbox #fig-nm-hy-time}

@fig-nm-hy-time 以 $128\times3\times3=1152$ 项卷积为例。一拍同时处理输入位 $m$ 和 $m+4$，先后换九组权重才覆盖 1152 项。一个周期组结束时，数字侧保存累加和，模拟侧只做一次最终精细转换。对 $m=0,1,2,3$ 重复，仍需 36 拍，但精细转换和相应的部分和保存从 36 轮减到 4 轮。换权重时还得避免预充电引起额外翻转。

::: {.panel-tabset}

#### 局部读出

![Bitcell、局部计算单元与两种工作时序，Guo 等，Fig. 6 [[21]](#ref-21)](images/hy-cell.png){.lightbox #fig-nm-hy-cell width=80%}

@fig-nm-hy-cell 左侧 16 个 Bitcell 共用局部位线 LBL。预充后选中字线，开关 SW 把稳定的权重传给 WDATA，下面的乘法单元读取这个节点。右上权重驻留模式（WSA）连续几拍沿用同一份 WDATA。右下多周期累加模式（MCA）每拍换行，必须先隔离 WDATA，再对 LBL 预充。否则预充和有效权重会先后驱动乘法单元，白白多翻转一次。

#### 数字压缩

![数字乘法、近似压缩与通道加法树，Guo 等，Fig. 7 [[21]](#ref-21)](images/hy-tree.png){.lightbox #fig-nm-hy-tree}

@fig-nm-hy-tree 中间先用 4∶2 压缩器减少同列待加的位数，再进加法树。右边真值表标出了使用 NOR 近似后可能出错的组合。即使走数字路径，这款宏的部分积归约也可能引入误差。上式两组计数都带估计符号，正是为了容纳两种误差。
:::

再看模拟侧。若每拍都把电荷舍入为一个码，许多小于半个步长的贡献可能反复被抹掉。若一直留在一只电容里，长点积又容易使它充满。模拟存储量化器（ASQC）把已经装满的份数交给计数器，把未满的部分继续留在电容上。

![模拟计算单元与储存余量的量化器，Guo 等，Fig. 10 [[21]](#ref-21)](images/hy-adc.png){.lightbox #fig-nm-hy-adc}

@fig-nm-hy-adc 左侧提供与乘积相关的充电电流。右边的 $C_{\rm even}$ 与 $C_{\rm odd}$ 交替工作，达到阈值就触发粗计数，切到另一只继续充电，已计数的电容放电复位。$C_{\rm dummy}$ 承接切换时的额外电荷。这样跨拍保留下来的状态既有数字计数，也有尚未转换的模拟余量。

![模拟存储、逐次逼近与复位，Guo 等，Fig. 11 [[21]](#ref-21)](images/hy-sar.png){.lightbox #fig-nm-hy-sar}

沿 @fig-nm-hy-sar 顶部从左向右读。模拟存储阶段结束，6 位逐次逼近型 ADC（SAR ADC）通过逐位试探把剩余电荷转换成细码 $Q_f$。一个粗单位相当于 32 个细单位，示例中高五位 $Q_c[5:1]=12$，最低位 $Q_c[0]=0$。先拼回粗计数，再计算这一组的部分和。

$$
\begin{aligned}
Q_c &= 2\times12+0=24,\\
P &= 32Q_c+Q_f\\
  &= 12\times2\times32+13=781 .
\end{aligned}
$$

结果锁存后，Reset 阶段清空三只电容、计数器与 SAR 状态。多周期累加省去了中间几次精细转换，代价是必须控制保持期间的漏电、切换注入和粗计数阈值误差。若少记一次触发，差的就是整整 32 个细单位。

## 存储介质与存算架构

同样是让权重留下来，保存一轮计算和保存数百万次推理对器件的要求很不一样。需要一起考虑容量、写入频率，以及读一次能完成多少有用的工作。

![五种存储结构的功能示意。由上到下分别为单元、保存的状态、读取信号与一种计算用法](images/cells.png){.lightbox #fig-nm-cells}

@fig-nm-cells 中 T 表示访问晶体管，INV 表示反相器。前两列用电路状态或电容上的电荷记住一位，后面三列即使断电也能保留信息。沿每一列往下看，读出的信号决定了哪一步可以顺便完成计算。

### SRAM 与 DRAM {#sram-与-dram-存算}

6T SRAM 的两只反相器在供电时维持状态，短位线可以接局部逻辑，也可以增加独立读端口。代价是晶体管和布线占去阵列面积。若待算的权重经常变化，快速改写的好处更容易体现。

1T1C DRAM 只需一只访问管和一个存储电容。读出时与位线共享电荷，感测后还要恢复，并定期刷新。把逻辑放到 Bank 旁，多个单元便能共用一套计算电路，同时要服从行激活和预充电时序。

### RRAM 与 PCM {#rram-与-pcm-存算}

电阻式存储器（RRAM）以导电状态记数。相变存储器（PCM）则通过改变相变材料的晶态比例调节电导，图中以锗锑碲（GST）为例。两者都能把目标权重写成电导等级。等级越密，越需要反复施加脉冲、读回校验，还要给长期漂移留下裕量。

![NeuRRAM 核心、突触单元与可配置的读出方向，Wan 等，Fig. 2 [[22]](#ref-22)](images/rram-cell.png){.lightbox #fig-nm-rram-cell width=85%}

@fig-nm-rram-cell 的 d、e 图把神经元电路分散到阵列内，沿蓝、红信号线可以找到与之相连的单元。底部展示正向、反向和循环运算。开关改变哪一端施加输入、哪一端接收输出，同一批权重就能支持不同方向的数据流。NeuRRAM 采用电压模式读出，不能把前面假定列端为虚地的电流公式原样套上去。

![NeuRRAM 的跨层设计、芯片照片和实测任务误差，Wan 等，Fig. 1 [[22]](#ref-22)](images/neurram.png){.lightbox #fig-nm-neurram}

@fig-nm-neurram 的 b 图是芯片，c 图把数据流方向、计算位宽和输入输出动态范围列为可配置项。e 图里蓝色为 4 bit 权重软件模型，红色为芯片实测。在 CIFAR-10 上分类错误率分别为 13.0% 和 14.3%，在语音命令识别上则为 15.1% 和 15.3%。相同硬件上的误差影响随任务而变。直接把器件电导误差换算成固定的准确率损失，会漏掉网络对扰动的敏感程度。

### Flash 与三维存储 {#flash-与三维存算}

3D NAND Flash 用不同阈值电压区间编码数据。读取垂直串时，选中层施加读电压，其他层施加通过电压，整串的导通情况决定读电流。以 LLMSys-500B-A40 的 5000 亿骨干参数粗估，即使用 INT4，未计额外嵌入和量化尺度就需 250 GB。一次只用部分专家，其余专家仍要有地方保存。

![NASiC 提出的专家匹配和串内计算，Xu 等，Fig. 4 [[23]](#ref-23)](images/nasic.png){.lightbox #fig-nm-nasic}

@fig-nm-nasic 左下把选中和未选中的专家分开。中间的内容寻址存储（CAM）层产生匹配信号 $M$，右边再用它控制对应的 $XW$ 是否有贡献。这个预印本方案让垂直串参与选择和计算。相比之下，@fig-nm-hb-chip 的堆叠缩短了供数路径，乘加仍由逻辑裸片执行。

### 存储密度与计算密度

假设面积预算固定，把芯片划为互不重叠的阵列、计算逻辑、外围电路及互联区域。若部分逻辑已嵌入单元，面积只计一次。用 $C_{\mathrm{usable}}$ 表示去除冗余编码后能放下的有效权重容量，

$$
\begin{aligned}
A_{\mathrm{total}}&=A_{\mathrm{array}}+A_{\mathrm{compute}}\\
 &\quad+A_{\mathrm{peripheral}}+A_{\mathrm{NoC}},\\
\rho_{\mathrm{storage}}&=\frac{C_{\mathrm{usable}}}{A_{\mathrm{total}}},\\
\rho_{\mathrm{compute}}&=\frac{\mathrm{Peak\ OPS}}{A_{\mathrm{total}}},\\
\eta_{\mathrm{energy}}&=\frac{\mathrm{Effective\ OPS}}{P_{\mathrm{power}}}.
\end{aligned}
$$

举例来说，原本能容纳 360 MiB 的区域若拿出四分之一给计算和读出，假设其余部分密度不变，只能留下 270 MiB。若缺少的 90 MiB 每次都要通过 4 TB/s 接口重新取得，光是这部分传输就需约 $23.59\ \mu\mathrm{s}$。增加并行读出通道虽然提高峰值计算密度，却可能因此失去整层驻留的条件。

计算密度还要扣掉未用满的行列。宽度 2176 的专家投影用 256 列的块要占 9 块，最后一块只有 128 列有效。若不能拼入别的任务，列利用率为 $2176/(9\times256)=94.44\%$。对照 Houshmand 等 [[19]](#ref-19) 的能效数据，还要固定工艺、位宽和面积范围。

## 存算一体的精度与能效

同时激活更多行可以减少部分和，却要让一次读出覆盖更多可能的结果。模拟读出能分清多少级？

### 输入编码与数据转换 {#数据转换与外围电路}

设一列有 256 个一位乘积，若要完整区分 0 到 256，共需要 257 个码。一个理想 8 bit 模数转换器（ADC）只有 256 个码。即使先忽略噪声，也得提高到至少 9 bit、减少同时选通的行数，或接受某些计数共用一个码。若每次只读 64 行，7 bit 就能容纳一组计数，但同一列要转换四次，再做数字累加。

转换器也会占面积。每列配一个 ADC 可以并行读出，多列共用一个则要先选列、等待输入稳定，再依次转换。还有一种办法是复用阵列里已有的电路。Wang 等 [[24]](#ref-24) 的 40 nm SRAM 存算宏单元（Macro）把 16 Kb 存储分成四个核心，每个核心有 16 个列向点积引擎，每个引擎保存 64 个 4 bit 权重。

![SRAM 列引擎与两种放电用途，Wang 等，Fig. 2 [[24]](#ref-24)](images/sram-mac.png){.lightbox #fig-nm-sram-mac width=84%}

@fig-nm-sram-mac 右上画了两次放电。第一次由存储的权重决定，留下两根读位线之间的电压差。右下把存储幅度的单元与保存符号的单元并排画出，后者在乘加时有闲置的放电支路。能否用它们产生与前一次放电同尺度的试探量？

![从预充、乘加和符号判决到二分搜索，Wang 等，Fig. 3 [[24]](#ref-24)](images/sram-adc.png){.lightbox #fig-nm-sram-adc width=84%}

@fig-nm-sram-adc 左上两条波形从相同预充电位开始。乘加（MAC）阶段把输入幅度编码为脉宽，权重低三位控制放电量，符号决定放电侧。第一次比较得到符号。转换（ADC）阶段对电位较高的一侧施加试探放电，重新比较，根据差分极性选择下一侧。若放电后电位次序反转，下一拍就换边。试探量从高位到低位逐次减半，比较结果依次锁存。

![复用 SRAM 放电支路完成乘加和逐位读出，工作阶段对应 Wang 等 Fig. 2、3 [[24]](#ref-24)](images/readout.png){.lightbox #fig-nm-readout}

把电路简化成 @fig-nm-readout，就能看出为什么第二阶段也要发脉冲。第一次得到待测量，第二次用符号单元中闲置的支路产生参考量。两者共享相近的放电特性，有利于减少信号与参考之间的失配。

这里的 9 bit 有符号输出描述的是读出码宽。即使只让 64 对操作数都取 7，精确点积也有 $64\times7^2=3136$，远超 9 bit 补码的正上限 255。设计者要在给定电压范围内选择每个码代表多大的数。让典型结果之间的电压差更大，更容易抗噪，却会把少数幅度大的结果推到量程之外。

### 多周期累加与精度恢复 {#计算误差与精度恢复}

用 $\Delta W$ 表示有效权重相对目标值的偏差，$n$ 表示折算到输出端的读出噪声。对一块阵列，先用一个包含饱和和舍入的函数 $Q_{\mathrm{ADC}}$ 表示转换过程，

$$
\begin{aligned}
\widehat Y&=Q_{\mathrm{ADC}}\!\left(X(W+\Delta W)+n\right),\\
\epsilon&=\frac{\|\widehat Y-Y\|_2}{\|Y\|_2}.
\end{aligned}
$$

对多行、多列输出，先把全部元素展成向量再取二范数，等价于对矩阵取 Frobenius 范数。它衡量整批输出的相对误差，避免逐个除以接近零的输出。若参考输出全零，则应单独报告绝对误差。

![HERMES 的器件状态、矩阵向量乘误差分布、权重误差与时间漂移，Le Gallo 等，Fig. 2 [[20]](#ref-20)](images/drift.png){.lightbox #fig-nm-drift}

先看 @fig-nm-drift 的 c 图。相同目标权重下，单器件编程（ODP）与双器件编程（TDP）的误差曲线不同，接近两端时差距尤其明显。d 图横轴是编程后的时间，误差棒表示 64 个核心间的标准差。随 PCM 电导漂移，总误差和线性误差逐渐增加。b 图还单独画出了残余误差。若主要偏差是增益和零点发生变化，可以用已知输入估计每列的比例与偏置，再做数字校正。已饱和的两个不同输入若只剩同一个码，线性校正就无法把它们分开。

为单独观察读出误差，下面令 $\Delta W=0,n=0$。输入和权重独立采自标准正态分布，固定随机种子 57，取 128 行输入和 256 个输出通道，保留完整的 $K=6144$。每块的行数为 $L$，第 $i$ 块产生 $Z_i=X_iW_i$。对 $b$ 位对称量化，取 $q=2^{b-1}-1$，只用 $-q$ 到 $q$，正负满量程为 $\pm A$。每块先量化，再用浮点数归约，

$$
\begin{aligned}
\delta&=A/q,\\
Q(z)&=\delta\operatorname{clip}\!\left(\operatorname{round}(z/\delta),-q,q\right),\\
\widehat Y&=\sum_{i=1}^{6144/L}Q(Z_i),\quad
Y=\sum_{i=1}^{6144/L}Z_i .
\end{aligned}
$$

为什么横轴用 $A/16$？每项乘积的均值为 0、方差为 1，独立的 $L$ 项相加后，标准差为 $\sqrt L$。默认 256 行对应 16。切换行数时仍以 16 为单位，就能观察固定电路量程能否覆盖变化后的分布。

再看延迟量化。设横轴系数为 $a$。逐块转换固定用 $A=16a$，延迟转换则让全部部分和无损相加，只在末尾用 $A_f=a\sqrt{6144}$ 转换一次。

$$
\widehat Y_{\rm late}
=Q_{A_f}\!\left(\sum_i Z_i\right).
$$

两边使用同一批双精度样本和相同位宽，各自按参考标准差定量程。逐块曲线保留改变行数后的量程失配，延迟曲线与分块数无关。实际的 ASQC 还要粗计数、保持电荷和切换电容，这条理想曲线没有模拟这些误差。

<iframe src="labs/lab.html?adc" title="阵列行数、ADC 位宽与量程对部分和及输出误差的影响" width="100%" height="960" style="border:0"></iframe>

[独立操作读出实验](labs/lab.html?adc)。先固定 256 行、6 bit，把半量程从 16 增加到 52.8。看直方图两端，超出量程的样本减少，输出相对误差从 39.01% 降至 3.27%。继续把半量程拉到 96，步长从约 1.70 增至 3.10，误差回升到 5.59%。饱和主要影响尾部，步长过大却会影响分布中心的大量样本。

默认条件下，逐块转换共需 $128\times256\times24=786432$ 次，延迟转换只需 32768 次，误差约 3.25%。为什么转换次数相差 24 倍，误差却很接近？在弱饱和、各块舍入误差近似独立时，24 次相加使误差标准差约增至 $\sqrt{24}$ 倍。而末尾一次转换的量程也扩大了 $\sqrt{24}$ 倍，相同位宽下步长随之增大。省转换次数和提高精度是两件事。

在同一组输入上，4、6、8 bit 的扫描最低误差分别约为 11.39%、3.27%、0.94%，对应的 $A/16$ 分别为 2.5、3.3、4.0。更高位宽允许保留更多尾部。反过来，固定 $A/16=1$，三条曲线几乎重叠，增加位宽也挽回不了已经截断的幅值。

把行数从 64 依次调到 128、256、512，每个输出需要 96、48、24、12 次转换。512 行时，6 bit 的最佳扫描点移到 4.7。若仍用 3.3，误差升到 6.89%。真实部署还需用各层的校准样本检查异常通道，并把误差带回任务验证。

### 从阵列能效到系统能效

按一次调用统计，设两次编程之间同一份权重被使用 $R$ 次。把输入驱动、阵列求值、读出、数字累加、互联和其余存储访问分别计费，模拟路径每次调用的平均能量为

$$
\begin{aligned}
E_{\mathrm{CIM}}={}&E_{\mathrm{input}}+E_{\mathrm{array}}+E_{\mathrm{ADC}}\\
&+E_{\mathrm{acc}}+E_{\mathrm{NoC}}\\
&+E_{\mathrm{memory}}+\frac{E_{\mathrm{program}}}{R}.
\end{aligned}
$$

数字路径相应计入逻辑判决、移位和加法树。将前六项之和记为 $E_0$。若常规路径的能量 $E_{\mathrm{base}}>E_0$，节能要求 $R>E_{\mathrm{program}}/(E_{\mathrm{base}}-E_0)$。若前六项已耗尽预算，再多复用也无法节能。

![不同阵列规模下宏外组件的功耗与面积占比，Xue 等，Fig. 10 [[17]](#ref-17)](images/acc-power.png){.lightbox #fig-nm-acc-power}

@fig-nm-acc-power 固定总计算能力，改变宏的组织。左图中宏外功耗占比一直低于 20%，右侧广播方案的面积占比却随规模明显上升。大量目的端需要更长的连线和更多缓冲，脉动传递则主要使用相邻连线。这里结合了布局布线后的分析和周期仿真，计算能量还需把各阶段功率分别乘以持续时间再求和。

Wang 等 [[24]](#ref-24) 的 [Fig. 7](https://arxiv.org/pdf/2307.05944v3#page=3) 给出芯片照片和面积、功耗分解。4 bit 输入、4 bit 权重、9 bit 读出的宏单元在不同输入稀疏度下报告 95.6～137.5 TOPS/W。

例如若投影只占原系统能量的 40%，即使把投影能量降到原来的四分之一，其他部分完全不变，整个系统也仍耗费 $0.6+0.4/4=0.7$ 倍能量。在相同输出数量下，系统能效提高到约 1.43 倍。若把节省下来的能量又花在重新编程上，增益还会继续缩小。

## 大模型计算中的存算选择

权重留在原地可以少走一段路，但常规处理器能让很多输入共享一次读取，还可能拥有更高的算力。需要把这两种优势放到同一次投影的时间线上比较。

### 权重复用与计算强度

令 $M$ 表示**一次调用内**共用同一矩阵的行数，$R$ 表示**两次额外装载之间**的调用次数。一个 Decode 服务可以每次只有一行，却让权重常驻成千上万步。一次很大的 Prefill 也可能因为马上切换模型，只用一次刚装入的权重。

按单次读取、BF16 存储估算，常规路径的算术强度为

$$
\begin{aligned}
I_{\mathrm{base}}&=\frac{2MKN}{2KN+2M(K+N)}\\
&=\frac{M}{1+M/5120}\quad\mathrm{FLOP/B}.
\end{aligned}
$$

这里先设常规侧没有跨调用的缓存命中。若已有比例 $h$ 的权重留在片上，且片上供数充足，常规路径的外部流量改为 $D_{\rm all}=(1-h)D_W+D_X+D_Y$。计算量仍是 $F=2MKN$。常规侧在发射后重叠外存读写与计算，近存侧依次执行控制、输入、内部运算和回传，只有内部权重读取与乘加能充分重叠。两边都按一次调用只读一遍权重估算。

$$
\begin{aligned}
T_{\mathrm{base}}={}&T_{\mathrm{launch}}\\
&+\max\left(\frac{F}{P_{\mathrm{base}}},\frac{D_{\mathrm{all}}}{BW_{\mathrm{ext}}}\right),\\
T_{\mathrm{PIM}}={}&T_{\mathrm{ctrl}}+\frac{D_X+D_Y}{BW_{\mathrm{ext}}}\\
&+\max\left(\frac{F}{P_{\mathrm{PIM}}},\frac{D_W}{BW_{\mathrm{int}}}\right)\\
&+\frac{T_{\mathrm{placement}}}{R}+T_{\mathrm{reduce}},\\
S={}&T_{\mathrm{base}}/T_{\mathrm{PIM}} .
\end{aligned}
$$

近存侧按同精度数字乘加估算，采用假设的 100 TFLOP/s 算力、16 TB/s 可用内部带宽和 $6\ \mu\mathrm{s}$ 控制时间。常规侧为 1 PFLOP/s、4 TB/s 和 $2\ \mu\mathrm{s}$ 发射时间。默认内部归约无额外延迟。装载一次取 $T_{\mathrm{placement}}=D_W/BW_{\mathrm{ext}}$，已就位时摊销为零。

<iframe src="labs/lab.html?placement" title="Dense 和单专家投影的权重驻留、装入间隔与加速比" width="100%" height="1080" style="border:0"></iframe>

[独立操作驻留实验](labs/lab.html?placement)。默认 $M=1$，常规侧用时约 $96.39\ \mu\mathrm{s}$。近存侧的内部读取需 $23.59\ \mu\mathrm{s}$，计算需 $3.77\ \mu\mathrm{s}$，取两者中较大的一项，加上控制和输入输出，合计 $29.61\ \mu\mathrm{s}$。这就是外部少读 360 MiB 最后只得到 **3.26 倍**投影加速的原因。

把装入间隔设为 4 次，平均每次多付 $23.59\ \mu\mathrm{s}$，加速比降到 1.81。若每次都重装，近存耗时达到 $123.98\ \mu\mathrm{s}$，加速比只剩 0.78。设不含额外装载的近存时间为 $T_0$。当 $T_{\mathrm{base}}>T_0$ 时，要使 $S>1$，严格要求

$$
R>\frac{T_{\mathrm{placement}}}{T_{\mathrm{base}}-T_0}.
$$

单行默认至少复用两次。把常规缓存比例调到 75%，外部读写只需约 23.61 微秒，常规侧凭较低的启动开销反超。这一档需缓存 270 MiB，超过 5.1 的 64 MiB 容量。

恢复默认设置，权重常驻且 $h=0$。第一张曲线有两个转折。近存内部读权重与计算等时，即 $2MKN/P_{\mathrm{PIM}}=2KN/BW_{\mathrm{int}}$ 时，$M=6.25$。从第 7 行起计算占主导。到两条路径等速时，常规侧仍受外存限制。消去共同的输入输出时间，近存计算可用的时间 $\Delta T$ 和交点为

$$
\begin{aligned}
\Delta T&=T_{\mathrm{launch}}-T_{\mathrm{ctrl}}+\frac{2KN}{BW_{\mathrm{ext}}},\\
M_*&=\frac{P_{\mathrm{PIM}}\Delta T}{2KN}\approx23.94 .
\end{aligned}
$$

23 行时还有约 1.04 倍，24 行时降到 0.998 倍。提高内部带宽主要抬高曲线左端。提高近存算力或缩短控制时间，才会移动当前的交点。

### Dense、MoE 与多模态计算

同一层内，不同投影收到的行数也可能不同。LLMSys-50B 每四层中有三层 GDN 和一层 gated GQA。以下选出其中的 gated GQA 层，保留两条残差路径和 FFN 的门控分支，省略 head 内部的归一化与位置编码。

![一层 gated GQA 的计算依赖，以及同一批输入进入 Dense FFN、路由专家和共享专家后的行数](images/block.png){.lightbox #fig-nm-block}

@fig-nm-block 上半部蓝色投影读取固定权重，绿色 Attention 还要访问随请求变化的 KV Cache。顺着两条 FFN 分支写下 SwiGLU，令 $U=XW_u$、$G=XW_g$，则

$$
Y_{\rm FFN}=(\operatorname{SiLU}(G)\odot U)W_d .
$$

假设输入和最终输出都在主机，每个迁移的算子所需权重已经就位。切换下图，绿色表示存储侧，蓝色表示主机，橙线只统计跨接口的 BF16 激活。

<iframe src="labs/diagram.html?fusion" title="SwiGLU 的三种迁移范围与跨接口激活量" width="100%" height="410" style="border:0"></iframe>

只迁移 Up，发 12 KiB、收 60 KiB。把 Gate 一起迁走，两支共用一份输入，若 SiLU 和逐元素乘法仍在主机，就得收两份 60 KiB，合计反而升到 132 KiB。迁移完整 FFN 时，两份宽向量都在本地消耗，只需 12 KiB 进、12 KiB 出。这要求存储侧也能执行激活、逐元素乘法和 Down，并为两支的汇合保留缓冲。

@fig-nm-block 下半部给同一批 128 行输入换了一个 FFN。LLMSys-500B-A40 每行从 256 个路由专家中选 16 个，另有一个共享专家。设 $M_e$ 是专家 $e$ 收到的行数，无丢弃时总分派量恒为 $16M$。在均匀路由下，

$$
\begin{aligned}
\mathbb E[M_e]&=\sum_{i=1}^M\Pr(e\text{ 被第 }i\text{ 行选中})\\
&=M\frac{16}{256}=\frac{M}{16} .
\end{aligned}
$$

共享专家得到 128 行，路由专家平均得到 8 行。若各行独立选择，指定专家空闲的概率为 $(15/16)^M$。单行时有 240 个专家空闲，其余各算一行。时间模型要代入实际行数。

把驻留实验切到单专家，$K=6144,N=2176$，权重为 25.5 MiB。取 $M=8$，在默认带宽、算力、无缓存且常驻时，常规侧与近存侧分别耗时 8.717952 和 8.172375 微秒。留给额外归约的预算只有

$$
T_{\rm base}-T_{\rm PIM}\big|_{T_{\rm reduce}=0}
\approx 0.546\ \mu\mathrm{s}.
$$

把归约滑条从 0.50 推到 0.55 微秒，加速比就从 1.0053 降到 0.9995。再把归约调回零，让常规侧命中 10% 的权重，节省约 0.668 微秒，同样足以改变选择。这里算的是一个专家，整层还要等最晚返回的分片。

**视觉编码器 ViT** 将 $224\times224$ 图像切成 $16\times16$ 的 patch。忽略额外 token，一幅图就有 196 行可以共享投影权重。

**视频生成 DiT** 若合并 8 个时间位置，投影一次就有 $8\times196=1568$ 行。去噪步骤之间有数据依赖，重复使用权重增大的是 $R$，不能把步数乘进 $M$。

**流式语音和世界模型** 等待下一次观测会增加响应延迟。若历史状态已在本地，可以让更新运算靠近状态。下面的图像描述模型也有类似的逐步依赖。

![图像描述网络、64 核映射、BLEU 分数及生成样例，Le Gallo 等，Fig. 5 [[20]](#ref-20)](images/caption.png){.lightbox #fig-nm-caption}

@fig-nm-caption 的 a 图从片外 CNN 提取的图像特征开始。b 图前四行核心保存 LSTM 权重，竖向绿线把局部结果送往归约位置，后四行保存输出层权重。选出的词写入缓冲，再经嵌入进入下一步。c 图把同一任务的软件基线、误差模型和芯片结果放在一起，d 图则给出逐句结果。只测一次阵列乘法，看不到词反馈产生的串行依赖，也无法判断输出句子的质量。

### 算子切分与存算收益边界 {#存算一体的适用边界}

![从解码块的两类矩阵操作到异构执行时间线，Heo 等，NeuPIMs Fig. 1 [[25]](#ref-25)](images/neupims.png){.lightbox #fig-nm-neupims}

@fig-nm-neupims 的 a 图把同一层拆成两类操作。不同请求可以合用 QKV 和 FFN 权重，各自的查询却要读取不同的历史键。合批提高了投影的复用率，也带来更多独立的历史数据读取。沿右侧时间线看，即使为两类工作各配一个引擎，前后依赖也会留下空白。

NeuPIMs 在模拟器中让 NPU 做矩阵乘、PIM 做注意力计算。注意力要等本批查询就绪，却可以和另一子批的投影交错。为减少争用，设计还给常规访存和 PIM 操作配了分开的行缓冲。

选取算子时，先标出 $M$ 与 $R$，再数清接口上省去的权重和新增的输入副本、部分和与输出。按依赖检查哪些时间能重叠，最后在相同精度和任务质量下测量整条路径。

## 总结与思考

单行投影的 12 KiB 输入确实可以送到权重旁边。近存处理器把 360 MiB 的读取留在存储侧，存内阵列更进一步，让存储状态直接决定一位乘积或一份电流。代价也沿着同一条路径出现。列上要分清相邻的计数，阵列间要归约 24 份部分和，装入的权重还要用得足够久。对同一个上投影，默认条件下单行可以快到 3.26 倍，24 行就已失去时间优势。

可以再试两个变化。把阵列行数减半，同时保持 ADC 位宽和量程不变，误差曲线上的工作点往哪里移动，跨阵列的部分和要增加多少？若让 8 行输入共享一个专家的权重，控制时间最多还能增加多少，才不会抵消常驻收益？

[下一节](../08-DigitalCIM/section.qmd) 将沿着数字路径继续拆开 SRAM 单元、位运算和累加结构，看看整数乘加怎样扩展到浮点计算。

::: {.callout-note collapse="true" title="配图来源与许可"}

Gómez-Luna 等 [[11]](#ref-11)、Xue 等 [[17]](#ref-17)、Le Gallo 等 [[20]](#ref-20) 的所引 arXiv 版本及 Wan 等 [[22]](#ref-22) 的期刊图采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，按图注摘取图面、裁边或放大局部。能量图按 Horowitz [[10]](#ref-10) 的估算绘制。

其余厂商图片、会议资料与论文图按图注署名，版权归各权利人。后摩智能两图裁去透明边距后并列，Guo 等 [[21]](#ref-21) 的图号与图面采用香港城市大学所藏作者接收稿。以上材料用于解释对应技术，不随本书另行授权。出版、转载或其他再利用须核对各来源的许可条件。
:::

## 参考与引用

1. []{#ref-1}**会议报告** Kai Troester、Ravi Bhargava，[AMD Next Generation “Zen 4” Core and 4th Gen AMD EPYC™ 9004 Server CPU](https://hc2023.hotchips.org/assets/program/conference/day1/CPU1/HC_Zen4_Epyc_Final_20230825%20-%20Embargoed%20until%20Aug%2029%202023.pdf#page=4)，Hot Chips 35，2023
2. []{#ref-2}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，NVIDIA，2022
3. []{#ref-3}**指令手册** NVIDIA，[Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/archive/12.5.1/parallel-thread-execution/index.html)，CUDA 12.5.1，Asynchronous Warpgroup Level Matrix Instructions
4. []{#ref-4}**会议论文** Norman P. Jouppi 等，[In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760)，ISCA 2017
5. []{#ref-5}**会议报告** Heng Liao，[DaVinci: A Scalable Architecture for Neural Network Computing](https://old.hotchips.org/hc31/HC31_1.11_Huawei.Davinci.HengLiao_v4.0.pdf#page=9)，Hot Chips 31，2019
6. []{#ref-6}**白皮书** Qualcomm，[Unlocking on-device generative AI with an NPU and heterogeneous computing](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Unlocking-on-device-generative-AI-with-an-NPU-and-heterogeneous-computing.pdf#page=8)，2024
7. []{#ref-7}**厂商资料** Apple，[Apple unleashes M1](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/)，2020
8. []{#ref-8}**技术报告** Apple，[Explore the new system architecture of Apple silicon Macs](https://developer.apple.com/videos/play/wwdc2020/10686/)，WWDC20
9. []{#ref-9}**技术文章** Apple，[Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers)，2022
10. []{#ref-10}**会议报告** Mark Horowitz，[Computing’s Energy Problem: (and what we can do about it)](https://osmarks.net/assets/misc/2014-horowitz-2.pdf)，ISSCC 2014，1.1
11. []{#ref-11}**论文** Juan Gómez-Luna 等，[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814v7)，2022，arXiv:2105.03814v7
12. []{#ref-12}**技术文章** Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)
13. []{#ref-13}**会议论文** Young-Cheon Kwon 等，[A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021，25.4
14. []{#ref-14}**模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)，PIM Block 与 PIM ISA
15. []{#ref-15}**会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025
16. []{#ref-16}**技术资料** 后摩智能，[核心技术](https://www.houmoai.com/Technology.html)
17. []{#ref-17}**预印本** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/abs/2604.17692v1)，2026，arXiv:2604.17692v1
18. []{#ref-18}**期刊论文** Xin Si 等，[A Local Computing Cell and 6T SRAM-Based Computing-in-Memory Macro With 8-b MAC Operation for Edge AI Chips](https://doi.org/10.1109/JSSC.2021.3073254)，IEEE JSSC，2021
19. []{#ref-19}**论文** Pouya Houshmand 等，[Benchmarking and modeling of analog and digital SRAM in-memory computing architectures](https://arxiv.org/abs/2305.18335v1)，2023，arXiv:2305.18335v1
20. []{#ref-20}**论文** Manuel Le Gallo 等，[A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep neural network inference](https://arxiv.org/abs/2212.02872v1)，2022，arXiv:2212.02872v1
21. []{#ref-21}**期刊论文** An Guo 等，[A 22-nm 64-kB lightning-like hybrid computing-in-memory macro with a compressed adder tree and analog-storage quantizers for transformer and CNNs](https://doi.org/10.1007/s11432-025-4642-0)，Science China Information Sciences 68，222401，2025，[作者接收稿](https://scholars.cityu.edu.hk/ws/portalfiles/portal/418140296/371269602.pdf)
22. []{#ref-22}**论文** Weier Wan 等，[A compute-in-memory chip based on resistive random-access memory](https://www.nature.com/articles/s41586-022-04992-8)，Nature 608，504–512，2022
23. []{#ref-23}**预印本** Weikai Xu 等，[NASiC: 3D NAND-based CAM-Selected Multibit CIM Architecture for Efficient On-Device Mixture-of-Experts LLM Inference](https://arxiv.org/abs/2605.23294v1)，2026，arXiv:2605.23294v1
24. []{#ref-24}**论文** Xiaomeng Wang 等，[A 137.5 TOPS/W SRAM Compute-in-Memory Macro with 9-b Memory Cell-Embedded ADCs and Signal Margin Enhancement Techniques for AI Edge Applications](https://arxiv.org/abs/2307.05944v3)，2023，arXiv:2307.05944v3
25. []{#ref-25}**会议论文** Guseul Heo 等，[NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing](https://arxiv.org/abs/2403.00579v3)，ASPLOS 2024，arXiv:2403.00579v3
