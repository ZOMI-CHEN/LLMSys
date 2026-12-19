<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.9 大模型存算芯片架构

::: {.source-credit}
By ZOMI
:::

[5.8 节](../08-DigitalCIM/section.qmd)介绍了数字存算宏（CIM Macro）怎样完成点积。一颗面向大模型的芯片还要把许多这样的宏组织起来。以 LLMSys-50B 的 FFN 上投影为例，一行 INT8 输入只有 6 KiB，却要访问 180 MiB 权重，最终产生 60 KiB 的 BF16 输出。

同一行输入可以广播给多个宏，分散在不同宏上的权重却需要分别装填。如果各宏只完成一个点积的一部分，芯片还要在舍入之前合并高精度部分和。**权重驻留在哪一级、激活在哪里复制、部分和在哪里归约**，共同决定了阵列之外的带宽和存储需求。

## 存算一体芯片体系结构

矩阵计算的操作数要经过多级存储。下一行输入到达时，权重若仍在片上，可以省去外存读取。能否进一步省去阵列装填，则取决于乘加电路和权重存储的连接方式。

### GPU 与 CIM 芯片架构

[]{#从计算中心到存储中心}如 @fig-nm-projection 所示，NVIDIA Hopper GPU 的 Tensor Core 从操作数入口接收权重和激活，乘加阵列将结果写入累加器。数字 SRAM-CIM 把乘加逻辑与存放权重的 SRAM 阵列紧密耦合。权重装填后，多个输入向量可以连续使用同一组存储单元中的值。

**两者的差异在于乘加发生的位置和操作数的传输路径。** 图中 Hopper 使用 HBM，SRAM-CIM 芯片也可以使用 HBM，或按容量、带宽和成本选择 DDR、LPDDR。更换外存不会改变计算单元与片上权重的连接方式。

![同一设备边界内的两条矩阵计算路径。橙色虚线表示换块时写入，紫色为结果。左侧依据 Hopper 架构 [[1]](#ref-1)，右侧为教学结构](images/compare.png){.lightbox #fig-nm-projection}

GPU 也能在多个层级复用权重。@fig-gh-full 展示了 NVIDIA 的完整 GH100 设计 [[1]](#ref-1)，全芯片共有 144 个流式多处理器（Streaming Multiprocessor，SM），其中 H100 SXM5 启用 132 个。多个计算簇共享 L2 Cache，两个 SM 先后访问同一片权重时，后一个请求可能在 L2 命中，无需再次读取 HBM。

![从完整 GH100 到单个 Hopper SM。左图橙框标出一个 SM，虚线连接右侧放大图。原图来自 NVIDIA，Fig. 3、4 [[1]](#ref-1)](images/hopper-zoom.png){.lightbox #fig-gh-full}

单个 SM 的四个执行分区各有寄存器文件和 Tensor Core，共用 L1 与共享内存。执行分块 GEMM 时，Tensor Memory Accelerator（TMA）可以在当前分块计算期间将下一块数据异步搬入共享内存。多条矩阵指令可以复用共享内存中的操作数，部分和则可跨指令保留在寄存器中。

以[本章参考负载](../01-ChipWorkloads/section.qmd)的上投影为例，若两种芯片启动时都没有片上权重副本，INT8 权重未经压缩且每块只读取一次，两者都要从设备内存读取 180 MiB。比较第二行的外存流量时，应分别统计各自片上还能命中多少权重。CIM 还需区分普通 SRAM 命中与阵列命中。

### CIM Macro、Core 与计算引擎

一个宏可以保存多行权重，每拍只选通其中一部分。增加存储深度，可以减少权重被覆盖的频率。增加同拍参与运算的行数，才会扩大当拍的点积规模，也会增加归约树和局部布线的负担。存储容量与计算并行度可以分别设计。

在 @fig-soc-path 的教学结构中，直接内存访问引擎（DMA）按地址和长度发起搬运，片上网络（Network-on-Chip，NoC）将权重分发到目标 Core。每个 Core 的输入缓冲通过广播网络向多个宏提供相同的激活。归约器按输出通道合并部分和，独立通道的结果则分别写入输出缓冲。

![从权重入口到两个 CIM Core。绿色为阵列，蓝色为缓冲与分发，紫色为部分和路径。框数仅表示连接关系](images/hierarchy.png){.lightbox #fig-soc-path}

跨核归约还需要明确结果的归属。一种做法是为每个输出块指定接收核，用块号和轮次匹配来自不同 Core 的部分和。接收核维护累加器与到达计数，只有全部贡献到达后才通知向量单元。如果累加器尚未释放，接收核就必须暂停接收，压力会经 NoC 传回发送端。

Xue 等人的 AccelCIM [[2]](#ref-2) 给出了这种分层控制的实例。@fig-acc-hier 中，每个 Core 包含宏阵列、Core Buffer、SIMD 和控制器，路由器 R 将多个 Core 连接成 CIM Engine。顶层控制器向各核分派任务，局部控制器根据地址、循环计数和完成事件驱动宏阵列。

![CIM Core 内部的宏阵列与多核 CIM Engine 的片上网络，Xue 等，AccelCIM Fig. 1 [[2]](#ref-2)](images/acc-hierarchy.png){.lightbox #fig-acc-hier}

**模块名称只在具体架构内有明确的层级含义。** 按从小到大的顺序，AccelCIM 的层级是 Macro → Core → CIM Engine，后摩 M50 是 Tensor Engine → Tile → IPU Core → SoC，d-Matrix Corsair 则是 Core → Slice → Quad → Chiplet。比较两种架构时，应先确认指令由谁分派、哪些缓冲区能够共享，以及结果跨过哪一级互联。

### 片上存储层级与异构计算单元

普通 SRAM 为 DMA 和执行单元提供可按地址读写的工作区。权重缓冲暂存待装填的分块，激活缓冲为多个宏重放输入，输出缓冲保存下一算子需要的结果。CIM SRAM 则保留直接参与乘加的权重。本地累加器负责在整个归约期间保存高精度中间值，容量和端口需求都与普通权重缓冲不同。

在数字 SRAM-CIM 芯片中，矩阵引擎（Tensor Engine）可以承担高并行度、高复用的 GEMM，无须再配一套独立的 NPU 矩阵阵列。向量处理器（VPU）执行缩放、类型转换和逐元素乘法，特殊函数单元（SFU）参与指数等运算。矩阵与向量单元若争用同一个 SRAM 端口，后处理也可能阻塞下一轮乘加。

[5.8 节的四种宏间数据流](../08-DigitalCIM/section.qmd#fig-dc-flow)讨论了阵列内部保留哪些数据。对整颗芯片而言，判断权重驻留的直接方法是列出下一次使用它时仍要执行的操作。

| 驻留位置 | 下次调用可省去 | 仍需完成 | 典型失效原因 |
|:---|:---|:---|:---|
| 设备 DDR | 从主机或模型库重新装入 | 读取 DDR、片上分发、阵列装填 | 切换模型或换出专家 |
| 普通 SRAM | 访问片外权重源 | 片上分发、格式转换、阵列装填 | 其他层或激活占用缓冲 |
| CIM Macro | 再次取数与重写当前权重块 | 输入驱动、乘加、归约、输出 | 下一块权重覆盖当前位置 |

设本次计算需要 $D$ 字节权重，其中 $D_c$ 字节已在目标 Macro 中就绪。对剩余需求，再统计能从普通 SRAM 取得的 $D_s$ 字节。**两者都是本次访问的有效命中量，不能用硬件标称容量代替。** 假设各级格式相同、每个缺失块只传一次，阵列装填量和 DDR 读取量分别为

$$
\begin{aligned}
D_{\rm fill}&=D-D_c,\\
D_{\rm DDR}&=D-D_c-D_s .
\end{aligned}
$$

例如，180 MiB 权重中有 20 MiB 仍在目标阵列，另外 40 MiB 仅在普通 SRAM 命中。DDR 需要读取 120 MiB，阵列却要写入 160 MiB。同一块权重即使在两级都有副本，也只按离执行端最近的有效副本统计一次。

## SRAM-CIM 芯片架构

后摩 M50 以 Tile 为独立执行任务的硬件线程，d-Matrix Corsair 在同一 Slice 内让两个 Core 共享激活存储。两种架构分别展示了局部控制与存储共享如何支持并行计算。

### 后摩智能 M30 与 M50

后摩漫界 M30 [[3]](#ref-3) 的标称 INT8 算力为 100 TOPS，内存带宽为 128 GB/s。根据 M30 Profiler 手册 [[4]](#ref-4)，一颗 SoC 最多有四个 IPU 核，每核包含四个 Tile，每个 Tile 内有 RISC-V 处理器。M50 沿用了 SoC、IPU 核和 Tile 这三级组织。比较两代芯片时，除了核数，还要看每个 Tile 如何取数、执行矩阵运算并交付结果。

**从 SoC 到 IPU。** M50 芯片简介 [[5]](#ref-5) 区分了三类接口。PCIe 4.0 ×4 连接主机，LPDDR5 控制器服务本地内存访问，HM-Link 支持芯片间通信。主机提交任务后，设备可以直接从本地内存连续读取权重块。

![M50 的 SoC、IPU Core 与 Tile。上方按芯片简介图 1.1 和 PostMo-Runtime 图 12 重绘，SFU 与 DMA 据文档补入。下方为逻辑数据依赖示例，未表示物理总线拓扑 [[5]](#ref-5) [[6]](#ref-6)](images/m50-map.png){.lightbox #fig-m50-soc}

**从 IPU 到硬件线程。** 每颗 M50 [[6]](#ref-6) 最多有两个 IPU Core，每核四个 Tile。一个 Tile 对应一个硬件线程，可独立执行任务，也可与其他 Tile 协作。@fig-m50-soc 下方以一次带后处理的投影为例。局部 CPU 安排 DMA 将 LPDDR5 中的数据搬入共享存储，Tensor Engine 执行矩阵运算，向量处理器（VP）与 SFU 按算子需要处理结果，再写入输出缓冲。

例如，把 30720 个输出通道均分给同一 IPU 的四个 Tile，每个线程负责 7680 列。Gate 和 Up 若按同样的列范围分配，每个 Tile 可以让两个分支共用一行输入，在本地计算 $\operatorname{SiLU}(G_j)\odot U_j$。若分开分配，就要等另一个 Tile 交付配对的结果。即便矩阵乘加次数完全相同，第二种安排也多了一次跨 Tile 读写和一次等待。这是根据功能分工构造的例子。

**控制与数据依赖。** M50 芯片手册 [[7]](#ref-7) 单列的 DMA 子系统支持 16 个可配置优先级的硬件通道、链表传输和握手。链表描述连续多段搬运，握手允许接收端在有可用空间时接收数据。这一规格对应手册中的 DMA 子系统，不能据此给每个 Tile 各分配 16 个独立通道。

后摩公开的第二代双端口 SRAM-CIM [[8]](#ref-8) 涉及阵列自身的读写能力。从设备内存到阵列，有三种可以独立分析的重叠机制。

- **DDR 搬运与乘加。** 当前权重已在阵列中时，即使普通 SRAM 只有一块暂存区，只要该区已释放，DMA 就可以在计算期间预取下一块。
- **普通 SRAM 双缓冲。** 写口从 Ping 读取权重装填阵列时，DMA 可向 Pong 写入后续权重。两组缓冲解决暂存区的覆盖冲突，实际并发还需要独立的访问带宽。
- **阵列写入与乘加。** 当计算端口仍在使用一组权重时，写端口可尝试更新另一组已释放的位置。只有阵列支持并发访问，且选通、驱动和写入资源无冲突，才能隐藏这段装填时间。

![双端口 SRAM-CIM 的两种访问情形。橙色虚线是尚不能提交的写请求。图为原理示意，行号、端口和连线只用于教学](images/ports.png){.lightbox #fig-ports}

@fig-ports 对比了写地址不同的两种情形。第 3 行参与计算时，已释放的第 2 行有机会同时更新。若写入目标也是第 3 行，就必须等最后一次读取结束。即使地址不同，共用 Bank 外围电路也可能阻止并发。公开资料未披露 M50 的完整端口时序、宏尺寸和总线拓扑，图中不假定任意两行都能同时读写。

**从引脚速率推到扫描时间。** M50 功能手册 [[7]](#ref-7) 列出 INT8、INT16、bFP16 和 bFP24，最高弹性算力 160 TOPS，bFP16 最高 100 TFLOPS。bFP16 的名称不足以确定其与某个 MX 格式的编码兼容性。六个独立的 32 bit LPDDR5 通道，每引脚最高 6.4 Gbit/s，因而

$$
\begin{aligned}
B_{\rm peak}&=6\times\frac{32}{8}\times6.4\\
&=153.6\ \mathrm{GB/s}.
\end{aligned}
$$

芯片最大支持 48 GB，实际容量取决于板卡配置。本书 LLMSys-50B 的 Backbone 连同 N-gram 投影按 4 bit 紧密打包约 25.21 GB，若再按同一位宽加入 80B 查找表，总容量将超过 48 GB。仅按峰值带宽连续扫描前者就需约 164.1 ms。这里的 4 bit 是存储假设，功能手册未直接列出原生 INT4 乘加，实际部署还要考虑尺度、解包和反量化。

### d-Matrix Corsair Chiplet

Corsair [[9]](#ref-9) 采用分层指令分派。@fig-cor12 中，一颗 Chiplet 包含全局 RISC-V 控制核、LPDDR、PCIe 和 Die-to-Die（D2D）接口。四个 Quad 各有局部 RISC-V 控制核与指令分派单元 DE。每个 Quad 管理四个 Slice，每个 Slice 含两个 Core，共 $4\times4\times2=32$ 个 Core。

![Corsair 从 Chiplet 到 Quad、Slice 和 Core 的控制层级，Bhoja，Hot Chips 2025，第 12 页 [[9]](#ref-9)](images/corsair-12.png){.lightbox #fig-cor12}

同一 Slice 的两个 Core 可以共享输入激活，并分别读取自己的权重。例如两个 Core 分别计算 Gate 和 Up 时，Global Memory（GM）可以把同一行激活多播到两个 64 KB Input Buffer。@fig-cor15 中，权重从各核的 Stash 经解压器进入数字存算（DIMC）单元，在此与激活汇合。

![Corsair Core 的输入缓冲、八组 DIMC、部分积归约与反馈，Bhoja，Hot Chips 2025，第 15 页 [[9]](#ref-9)](images/corsair-15.png){.lightbox #fig-cor15}

八组 DIMC 的部分积经过浮点对齐和局部归约，累加结果写入 128 KB Output Buffer。反馈通路允许后续乘加继续使用已有的部分和，减少未完成结果在 NoC 上的传输。四槽超长指令字（VLIW）向量 SIMD 单元承担阵列外运算，在线量化和格式转换可以推迟到高精度累加结束之后。

报告第 14 页 [[9]](#ref-9) 区分了存储格式和计算格式。若每字节压缩数据可还原 $c$ 字节权重，Stash 实际读速率为 $B_r$，解压器输出上限为 $B_d$，则阵列入口最多得到 $\min(cB_r,B_d)$ 字节每秒。压缩率要把位置、尺度和填充一起算进去。如果解压器已满负荷，稀疏编码即使省下更多容量，也不会让阵列更快得到下一块。

![Slice 内的两份 Stash、共享 GM 和片外 LPDDR，Bhoja，第 17 页 [[9]](#ref-9)](images/corsair-17.png){.lightbox #fig-cor17}

@fig-cor17 中，每个 Core 各有标称 6 MB 的 Stash，两个 Core 共享由四个 Bank 组成的 4 MB GM。按报告标称单位，一颗 Chiplet 合计 192 MB Stash 和 64 MB GM。GM 的空闲容量不能直接增加 Stash 的读端口。两核同时读取同一 GM Bank 的不同地址，还可能发生访问冲突。

报告列出的 GM 和 Stash 带宽分别为 307 和 614 GB/s，两者都按 64 B 向量寻址。DMA 支持带步长的四重嵌套循环，Data Reshape Engine（DRE）可做转置、张量插入和抽取。例如从行主序矩阵抽取连续几列时，相邻两段的起点间距等于整行宽度。控制核只需提交一次步长描述，无须逐行发出搬运命令。

每颗 Chiplet 有两个 25.6 GB/s 的 LPDDR 接口。换到整张 PCIe 卡的统计范围，Corsair 报告 [[9]](#ref-9) 给出 2 GB SRAM、150 TB/s 内部带宽和 400 GB/s LPDDR5 带宽。两级标称带宽相差 **375 倍**。内部数字汇总了大量局部端口，不能将这个比值解释为算子加速比。

这也解释了 Corsair 为何把大量 SRAM 分布在各核附近。权重常驻 Stash 时，计算可以持续利用本地带宽，LPDDR5 可承载前缀缓存、暂时不用的 KV 等动态数据。若权重只能分块换入，每一块都要通过外部接口。上一块的计算时间不足以覆盖下一块的装载时，DIMC 就要等待，片上带宽再高也无法补足这段缺口。

**每核容量预算。** 将一次上投影的权重理想均分给 32 个 Core，每核分到 960 列，BF16 需要 11.25 MiB，INT8 需要 5.625 MiB。若采用 OCP MXINT8 每 32 个权重配一个字节尺度的规则 [[10]](#ref-10)，每核需要

$$
\begin{aligned}
D_{\rm data}&=6144\times960\\
&=5\,898\,240\ \mathrm B,\\
D_{\rm scale}&=D_{\rm data}/32\\
&=184\,320\ \mathrm B,\\
D_{\rm total}&=6\,082\,560\ \mathrm B .
\end{aligned}
$$

若标称 6 MB 指 600 万字节，容量还差 82,560 B。若按 6 MiB 计算，则余 208,896 B。分块粒度也会改变结论。若每核只能接收 256 列的整数倍，负载最大的核要保存 1024 列，仅整数载荷就达 6 MiB。判断权重能否常驻，还需确认实际编码、对齐、压缩率和换块预留空间。这里采用 OCP 格式检验元数据开销，未假定 Corsair 采用这种存储布局。

## 存算芯片数据通路

上投影由一系列块乘法组成。每轮计算都有三个明确的完成条件，分别是权重写入可见、当前输出的归约完成，以及相关缓冲区可以复用。

### DDR、SRAM 与 CIM 权重分块

对上投影 $Y=XW$，取 $X\in\mathbb R^{1\times6144}$，$W\in\mathbb R^{6144\times30720}$。输入与权重均对称量化为 INT8，各用一个全张量尺度。中间结果保留 INT32，恢复尺度后舍入到 BF16。整份权重有 $6144\times30720$ 个元素，INT8 占 180 MiB，BF16 占 360 MiB。

每个逻辑块覆盖 $256\times256$ 个权重，沿 $K$ 分成 24 段，沿 $N$ 分成 120 段。@fig-weight-grid 中的深色块 $W_{ij}$ 与输入段 $X_i$ 相乘，贡献第 $j$ 个输出块的部分和。同一列其余 23 块的贡献全部到达后，才能确定这 256 个输出值。

![一次逻辑块乘法及其所属的输出列。深色块的坐标由输入段和输出段共同确定](images/weight-grid.png){.lightbox #fig-weight-grid}

这里的 $24\times120=2880$ 是逻辑块数。一个物理宏可以分时接收多个块，一个块也可以拆给若干较小的宏。后续实验把能同时承接一个逻辑块的硬件称作一个并行槽位。256 行、256 列和槽位数都属于教学假设。

**一个权重块的生命周期。** @fig-block-path 以同一列连续两次计算为例。橙色实线对应当前权重，橙色虚线表示预取，灰色虚线代表就绪与完成事件。蓝色通路传递激活，紫色通路保留高精度部分和。

![数字 SRAM-CIM 的五步数据通路。主图按单行 INT8 输入与统一尺度计算，右下角单独演示 MXINT8 分组缩放，逻辑块可映射到一个或多个物理宏](images/block-path.png){.lightbox #fig-block-path}

1. **DDR 取数。** 控制核给 DMA 一段源地址、目的地址和传输形状。内存控制器将请求排到具体通道和 Bank。若矩阵按块连续存放，一块有效载荷是 $256^2=65\,536$ B。若按常规行主序存放，每行取 256 B，下一段起点却相隔 30720 B，需要带步长搬运或事先重排。
2. **普通 SRAM 暂存。** 当前块占用 64 KiB 的 Ping。DMA 可以同时向另一个 64 KiB 的 Pong 发起下一次传输。地址生成完成只说明请求已发出，最后一笔写入可见后，缓冲区才置为就绪。
3. **写入与乘加。** 阵列写口从 Ping 接收 64 KiB 权重。写入完成后可以释放 Ping，但阵列中的这一份仍要保留。输入端从激活 SRAM 取出 $X_i$ 的 256 B，送入持有同一行块权重的各槽位。阵列产生 256 个整数点积。
4. **本地累加。** 这 256 个 INT32 值占 1 KiB，按输出通道更新本地累加器。第一块清零起算，最后一块完成才发出列就绪事件。最坏情况下，每个通道的绝对值不超过 $6144\times128^2=100\,663\,296$，在本例有符号 INT32 范围内。
5. **输出处理。** VPU 将累加结果乘以激活和权重尺度的乘积，按目标精度舍入，再把 256 个 BF16 数写入输出 SRAM。每列块交付 512 B，120 块合计 60 KiB。若下一算子能在片上接走，这一步没有 DDR 写回。

换成 MXINT8，DMA 还要知道尺度存在哪里。沿 $K$ 每 32 个元素共用一个 8 bit Scale [[10]](#ref-10)，一个块就有 $256^2/32=2048$ 个尺度。采用无填充的分离存储时，控制器要给同一块匹配 64 KiB 整数和 2 KiB 尺度。若两份都经过双缓冲，仅权重就需 132 KiB。一个原本刚好够用的 128 KiB 工作区会少 4 KiB。

设第 $g$ 组的整数点积为 $p_g$，同组输入与权重尺度分别为 $s_{x,g}$、$s_{w,g}$。恢复的点积是 $\sum_g s_{x,g}s_{w,g}p_g$。若两组整数点积都是 8，尺度乘积分别为 1 和 $1/4$，正确的和是 10。直接累加得到 16 后，已经分不清哪一项该除以 4。因此尺度必须随组号到达对齐电路，先统一指数或缩放，再跨组归约。下文的纯 INT32 累加仍使用前面的统一尺度。

### 激活广播与部分和归约

两个 Core 协作完成 $Y=XW$ 时，切分维度决定了互联上的数据类型。沿输出维 $N$ 分列，$W=[W_1,W_2]$，各核使用同一份输入计算 $Y_i=XW_i$，按列拼接得到 $Y=[Y_1,Y_2]$。沿归约维 $K$ 分行，输入也要分段，两个 Core 各自产生全部输出通道的部分和。

$$
\begin{gathered}
X=[X_1,X_2],\quad W=\begin{bmatrix}W_1\\ W_2\end{bmatrix},\\
Y=X_1W_1+X_2W_2 .
\end{gathered}
$$

![绿色为各处理单元持有的权重区域。按列切分后拼接，按行切分后逐元素相加](images/split.png){.lightbox #fig-nm-split}

@fig-nm-split 中，按列均分时每个 Core 接收完整输入，输出通道互不相交。按行均分时，每核只接收一半输入，但两核同一通道的部分和必须在最终舍入前相加。

对第 $i$ 段输入，广播树的根只需读取一次 256 B，120 个目的端各接收一份。若一次覆盖所有目的端，源端为整行读取 6 KiB，接收端合计 $120\times6=720$ KiB。若每波只有 16 个槽位，120 个列块需要分八组，输入 SRAM 可能要重复读取八次。广播减少了源端读取次数，仍需为末端驱动和分组重放预留带宽。

![单行输入在 120 个列块间广播。各列底部的流量均按全部输出通道、同一上行接口计算，最后一列单独计入格式转换](images/tiles.png){.lightbox #fig-nm-tiles}

@fig-nm-tiles 中，$P_{ij}=X_i W_{ij}$ 是整数块乘法的结果，$S_j=\sum_{i=0}^{23}P_{ij}$ 是尚未恢复尺度的整数和。以局部计算组通向上一级的接口为观察点，一份覆盖全部 30720 个输出通道的 INT32 向量占 120 KiB。

直接回传 24 份部分和需要 **2880 KiB**。每 6 份先在组内相加，接口只需传 4 份，即 **480 KiB**。在本地完成全部归约后，跨接口的仍是 INT32，流量降到 **120 KiB**。至此归约网络贡献了 **24 倍**的流量缩减。若在传输前恢复尺度并舍入到 BF16，输出再减半至 **60 KiB**。两项收益合计 48 倍，其中只有后一个 2 倍来自位宽变化。

设 $u$ 个并行列块各宽 $n$ 列，同时处理 $M$ 行，则本地 INT32 累加器需要 $4Mun$ 字节。取 $M=64,u=16,n=256$，恰好需要 1 MiB。若与权重缓冲共用一块 SRAM，必须先预留这部分空间，否则部分和溢出到更远的存储层，又会增加跨接口流量。

### 双缓冲与计算搬运流水

假设 Ping 已存入当前块，Pong 空闲，局部控制器可以按下列依赖发起操作。$r$ 表示目标阵列区域。写入前既要确认该区域上一次使用已结束，也要取得写端口。若整个阵列读写互斥，还要等待其他区域的乘加结束。

~~~text
DMA_LOAD    W_next     -> SRAM_Pong    wait free(Pong)
CIM_WRITE   SRAM_Ping  -> Array[r]     wait ready(Ping), last_use(r)
CIM_MAC     X_i, Array[r] -> P_ij      wait written(r), ready(X_i)
ACCUMULATE  P_ij       -> Acc_j        wait valid(P_ij), writable(Acc_j)
STORE       Acc_j      -> Output_SRAM  wait count(j) == 24, free(output)
~~~

DMA 完成后发布就绪事件。写口读取完毕就可以释放 Ping，乘加结束后才能覆盖对应的阵列位置。累加器则一直占用到 STORE 读出结果。前 23 轮不执行 STORE，每轮交换 Ping 和 Pong 的角色。若三种资源共用一个释放信号，要么过早覆盖仍在使用的数据，要么延迟后续搬运。上述伪指令只描述硬件依赖。

先用四个各自能独立输出的任务校准时序。设装载、计算、输出分别耗时 $t_l,t_c,t_o$，有 $q$ 个等长任务，三段资源独立、缓冲充分。第一项必须走完三段，此后每隔最慢一段的时间交付一项，故有

$$
\begin{aligned}
t_{\rm cycle}&=\max(t_l,t_c,t_o),\\
T_{\rm pipe}&=t_l+t_c+t_o\\
&\quad +(q-1)t_{\rm cycle}.
\end{aligned}
$$

代入 8、5、2 μs，串行需要 $4\times15=60$ μs。理想流水在第 15、23、31、39 μs 交付，得到 $60/39\approx1.54$ 倍。若装载和输出共用一条总线，每个任务至少占用它 10 μs，稳态间隔就不可能只有 8 μs。

**实验一　权重装填与阵列利用率。** 完整投影的 24 轮乘加共享一组累加器。实验把同一轮并行处理的列块称为一波，每波发出一条 DMA 命令。每个槽位处理 $256\times n$ 个 INT8 权重，$P$ 个槽位共享 DDR 和阵列写口。普通 SRAM 中有 $C$ 字节专用于权重暂存，单缓冲时 $b=1$，双缓冲时 $b=2$。每波最多并行的列块数 $u$ 和整次投影的命令数 $Q$ 满足

$$
\begin{aligned}
u&=\min\left(P,\left\lfloor\frac{C}{256bn}\right\rfloor,N/n\right),\\
Q&=24\left\lceil\frac{N}{un}\right\rceil .
\end{aligned}
$$

假设每波权重连续存放，DDR 每条命令启动耗时 0.1 μs，有效带宽 $B$ 以 GB/s 计。每波实际覆盖 $v$ 列，末组可以少于 $un$ 列。阵列写口为 1024 GB/s，每槽每纳秒执行 4096 次 MAC，输出转换按 BF16 写出速率 256 GB/s 计。DDR 读取、写入阵列、乘加和输出转换的耗时分别为（单位 μs）

$$
\begin{aligned}
t_d&=0.1+256v/(1000B),\\
t_w&=256v/1\,024\,000,\\
t_c&=256nM/4\,096\,000,\\
t_o&=2Mv/256\,000 .
\end{aligned}
$$

**普通 SRAM 与阵列的等待条件。** DMA 只能写入已释放的普通 SRAM 缓冲区。单缓冲时，预取要等上一波权重写入阵列，双缓冲时，DMA 可与这次写入并行。两种模式都可能在乘加期间预取。

为单独检验阵列端口，实验给每个槽位都配置两个交替使用的权重区。互斥模式下，上一波乘加结束才允许写入。异址重叠模式下，只要目标区空闲，就能在另一区乘加时写入。两次写入仍串行，两次乘加也仍串行。忽略组末转换，等长满波在稳态下的阵列占用间隔 $t_a$ 和发起间隔 $\Delta$ 为

$$
\begin{aligned}
t_a&=\begin{cases}
t_w+t_c & \text{互斥}\\
\max(t_w,t_c)&\text{异址重叠}
\end{cases}\\
\Delta&=\begin{cases}
\max(t_d+t_w,t_a)&\text{单缓冲}\\
\max(t_d,t_a)&\text{双缓冲}
\end{cases}
\end{aligned}
$$

仿真按事件逐波计算，保留启动、末组和输出转换。每组第 24 波结束后，转换单元读完累加器，下一组才能开始乘加。输入已在片上，输出保留在片上，未计广播停顿和额外 Bank 冲突。异址重叠代表理想硬件条件，不能用来推断 M50 的实际时序。

**容量预算。** 默认 $M=64$、$P=16$、$n=256$。权重双缓冲占 2 MiB，INT32 累加器另需 1 MiB。保留全部输入和输出又需要 384 KiB 和 3840 KiB，四项合计 7296 KiB。每槽两个阵列权重区合计另占 $2P\times256n$ 字节，即 2048 KiB。五项共 9344 KiB，不含控制与格式元数据。累加器可以由寄存器实现，以上容量不能相互替代。

<iframe src="labs/lab.html?path" title="实验一　DDR、SRAM 与 CIM 权重装填和计算时序" width="100%" height="1590" style="border:0"></iframe>

[独立操作实验一](labs/lab.html?path)

默认 DDR 带宽为 256 GB/s，满波装入 1 MiB，$t_d=4.196$ μs，$t_w=t_c=1.024$ μs。双缓冲下，阵列互斥时的稳态间隔由 DDR 决定。令 $t_d=t_w+t_c$，可得带宽转折点约为 538.3 GB/s。末组只有八块，因此完整投影的曲线在转折点附近逐渐变平。

阵列互斥时，单缓冲耗时 942.85 μs，双缓冲耗时 759.04 μs。两者均发出 192 条命令。以实际完成的 MAC 数除以全部槽位在 $T$ 微秒内的理论容量，双缓冲的有效利用率为 $MKN/(T P\times4\,096\,000)=24.28\%$。权重 SRAM 减半后，双缓冲每波只能容纳八块，命令增至 360 条，耗时 775.84 μs。三种配置都从 DDR 读取 180 MiB。

保持默认双缓冲，开启异址重叠，延迟仍为 **759.04 μs**。此时两次 DMA 之间的时间足以完成写入与乘加。把 DDR 提高到 1024 GB/s，满波读取只需 1.124 μs，已短于串行的 2.048 μs。此时开启重叠会把整次投影从 **390.76 μs 降至 228.42 μs**。新增写端口能缩短多少等待，取决于上一级实际提供数据的速度。

## 多芯互联与三维存算架构

当单颗裸片的 SRAM 无法容纳工作集时，可以用横向互联让多个计算核分担权重，也可以把计算电路布置到高密度存储附近。两种方案都会改变权重、激活和部分和经过的接口。

@fig-position 按乘加位置区分本章使用的术语。存算一体（Compute-in-Memory，CIM）将存储阵列与计算电路紧密耦合。SRAM-CIM 描述介质，Digital CIM 描述计算方式，3D-CIM 描述集成结构，三种属性可以同时成立。

![按计算位置辨认阵列、存储芯片内部处理单元和相邻逻辑裸片。虚框内列出不同分类维度或实例](images/positions.png){.lightbox #fig-position}

部分文献把 PIM 用作广义统称。本章用 PIM（Processing-in-Memory）特指在存储芯片内部集成处理逻辑的架构，例如在 DRAM Bank 旁加入计算单元的 HBM-PIM。计算逻辑紧邻存储、又相对独立时，称为近存计算（Near-Memory Processing，NMP），例如在与 DRAM 键合的逻辑裸片上配置处理单元。

### 多 Core、Chiplet 与 D2D 互联

同一裸片（Die）上的 Core 通常经 NoC 交换数据。将一部分功能独立成可组合的裸片（Chiplet），可以在同一封装里通过 D2D 互联。跨封装时，数据还可能经过板级互联或 PCIe。每跨一级，接收端数量、协议开销和可用带宽都可能改变。

力擎 LQ50 Duo M.2 板卡 [[11]](#ref-11) 的 48 GB LPDDR5/LPDDR5X 和 307.2 GB/s 带宽均为整板规格。@fig-duo 以两颗 M50 分别计算上投影的不同输出列为例。若两份权重各自在本地内存中，两个控制器可以并行读取。若权重集中在一侧，即使两颗芯片都有空闲算力，读取仍受这侧内存接口的限制。

![LQ50 Duo M.2 外观与双芯任务划分示意。外观取自产品简介图 1.1，HM-Link 标注板间级联接口，不推定板内布线 [[11]](#ref-11)](images/duo-path.png){.lightbox #fig-duo}

M50 芯片手册 [[7]](#ref-7) 给出两路 HM-Link，每路四个通道，单向最高 4 GB/s、双向合计最高 8 GB/s，可连接不同芯片的 IPU 本地内存与 DDR。通过一路单向链路传输 60 KiB 输出，即使忽略启动开销也至少需要 $61440/(4\times10^9)=15.36$ μs。若让接收端直接使用本地权重计算，传输一行 6 KiB 输入，所需的载荷传输时间仅为前者的十分之一。

Corsair 在同一封装内实现了四颗 Chiplet 两两直连，共六对连接（@fig-cor20）。报告给出的 128 GB/s 对应一对 Chiplet 之间的两条 D2D 链路。一次点对点传输只能使用实际路径上的链路。

![封装内四颗 Chiplet 的全互联与基板布局，Bhoja，第 20 页 [[9]](#ref-9)](images/corsair-20.png){.lightbox #fig-cor20}

@fig-scopes 中，两个四芯封装组成一张 PCIe 卡。每颗 Chiplet 从自己的两路 25.6 GB/s 接口访问本地 LPDDR5。位于其他 Chiplet 的数据需要经互联转移，本地读取和跨芯片读取的路径不同。板卡标称的 256 GB LPDDR5 和 400 GB/s [[9]](#ref-9) 是汇总规格，单个请求不能任意使用八颗 Chiplet 的全部内存通道。

![Corsair 的分布式本地内存与互联。橙线连接本地 LPDDR5，绿线表示封装内直连，蓝线仅示意跨封装通信。依据报告第 6、10、12、17、20 页整理 [[9]](#ref-9)](images/scopes.png){.lightbox #fig-scopes}

报告第 19 页 [[9]](#ref-9) 进一步列出 D2D、桥接 PCIe、交换 PCIe 的延迟，分别为 115、400、650 ns。消息只有几千字节时，启动延迟已不可忽略。若每个 Core 都分别发送零散部分和，单纯提高链路速率只能缩短传输载荷的时间。

@fig-reduce 中，四个 Core 的部分和交给独立归约器时，四份向量都要跨组传输。若每对 Core 先在组内相加，跨组载荷便减半。两种方案都需要三次向量加法，差异在于前两次加法能否在数据源附近并行完成。

![独立归约器前的四条输入，与组内先相加再发送的两条输入。蓝线留在组内，紫线跨组](images/reduce.png){.lightbox #fig-reduce}

**实验二　多芯互联与归约。** 为了单独观察互联，设权重已在各芯片就位。第 0 颗芯片既持有输入，也负责接收完整结果。它自身的贡献无需经过链路，因此这里 $p$ 个参与者最多只有 $p-1$ 个远端。按 256 个通道为一块均分，余块依次给编号靠前的参与者。切分维有 $L$ 块时，根端和最忙芯片各持 $a=\lceil L/p\rceil$ 块。

记一批 INT8 输入为 $D_X=6144M$ 字节，BF16 输出为 $D_Y=61440M$ 字节，一份全宽 INT32 部分和为 $D_P=122880M$ 字节。根端逐个发送输入。沿 $N$ 切分时 $L=120$，根端要发 $p-1$ 份完整输入，再收回其他列的结果。沿 $K$ 切分时 $L=24$，只发其余输入片段，随后收部分和。全网载荷分别为

$$
\begin{aligned}
D_N&=(p-1)D_X+(1-a/L)D_Y,\\
D_K&=(1-a/L)D_X+rD_P .
\end{aligned}
$$

集中归约把远端每个 $K$ 块的部分和逐份传回根节点，$r=24-a$。本地预归约先在各芯片内合并，$r=p-1$。二叉树同样传输 $p-1$ 份向量。对于实验中的二次幂规模，只要同轮各对链路能并发，关键路径便只需 $\log_2 p$ 轮。**本地预归约减少全网传输量，树形归约进一步缩短串行传输路径。**

为便于复算，假设每芯片 32 TOPS，乘加一次计两次操作，最慢的乘加时间为 $2MKN(a/L)/(32\times10^{12})$ 秒。另设独立向量加法器每秒处理 $256\times10^9$ 个元素。沿 $N$ 切分时最忙芯片对本地列加 23 次。沿 $K$ 切分时，集中方案串行加 23 次，本地方案关键路径加 $(a-1)+(p-1)$ 次，树形方案加 $(a-1)+\log_2 p$ 次。这里将每个块的点积和块间加法分开计时。

模型令每条消息的启动延迟 $\alpha=0.1$ μs，$B$ 表示单链路单向有效带宽。根节点逐个发送输入，不使用硬件多播。集中和本地预归约都由根节点串行接收，未叠加多个接收端口的带宽。树形方案允许同轮相互独立的芯片对各以 $B$ 传输，下一轮等本轮完成后才开始。

输入分发、乘加、归约和结果收集之间不重叠。按 $N$ 切分时在各芯片上转换成 BF16 再传输，按 $K$ 切分时在根节点归约后才转换。实验按传输位宽计算载荷，两种路径都忽略格式转换时间。记串行关键路径上的消息数为 $h$、载荷为 $D_*$ 字节，总时间与并行效率为

$$
\begin{aligned}
T_p&=T_{\rm MAC}+T_{\rm add}\\
&\quad+h\alpha+D_*/B,\\
\eta_p&=T_1/(pT_p).
\end{aligned}
$$

公式中 $B$ 换算为字节每秒，所有时间统一为秒。沿 $N$ 分发与收集各有 $p-1$ 条消息，$D_*=D_N$。沿 $K$ 分发仍有 $p-1$ 条消息，树形归约只在关键路径上增加 $\log_2 p$ 条消息，故 $D_*=(1-a/L)D_X+D_P\log_2 p$。其余两种方案均有 $D_*=D_K$。

若期望多芯片快于单芯片，扣除乘加、向量加法和消息启动之后，允许传输载荷的时间 $t_*=T_1-T_{\rm MAC}-T_{\rm add}-h\alpha$ 必须为正。此时所需带宽满足 $B>D_*/t_*$。

<iframe src="labs/lab.html?link" title="实验二　多芯切分、部分和归约和 D2D 扩展效率" width="100%" height="1490" style="border:0"></iframe>

[独立操作实验二](labs/lab.html?link)

默认八颗芯片、单行输入、单链路 64 GB/s。按 $K$ 切分，每芯片有三块。集中归约需回传 21 份部分和，共 2520 KiB。本地预归约和二叉树的全网部分和均为 840 KiB，树形关键路径上只有三份，共 360 KiB。加上 5.25 KiB 输入片段，树形全网载荷为 **845.25 KiB**，关键路径载荷为 **365.25 KiB**。

三种路径的总时间依次为 47.44、17.48、8.92 μs。单芯片耗时 14.56 μs，只有允许多链路并发的树形方案获得加速。若多个芯片对共用一座 PCIe 桥，同轮传输就可能排队。增加到 16 颗芯片还会出现负载不均，八颗芯片各分得两块，其余各分得一块，后者要等待前者完成乘加。

在同样的八芯配置下改按 $N$ 分列，根节点发送 42 KiB 输入，收回 52.5 KiB 输出，总时间为 4.73 μs。本例中，复制窄输入的代价低于传输全宽 INT32 部分和。若后续算子能直接使用分布在各芯片上的列，还可省去结果收集。

### DRAM-PIM 与 HBM-PIM

DRAM 的存储密度高于 SRAM。在 DRAM 芯片内集成处理单元，能让部分数据留在本地完成计算。UPMEM [[12]](#ref-12) 为每个可编程 DPU 配置 64 MB 主存储体（MRAM）、64 KB 工作存储器（WRAM）和 24 KB 指令存储器（IRAM）。@fig-nm-upmem 中，DPU 通过 DMA 把数据从 MRAM 调入 WRAM 处理，跨 DPU 交换则需要主机协调。

![UPMEM 的主机、内存模组与单芯片内部结构，Gómez-Luna 等，Fig. 1 [[12]](#ref-12)](images/upmem.png){.lightbox #fig-nm-upmem}

**Samsung HBM-PIM 的一次乘加。** DRAM 激活一行后，感测放大器恢复位线上的微小电压差，整行数据保留在行缓冲。普通读命令从中选择一段，经共享接口传出。Samsung [[13]](#ref-13) 在 Bank 附近加入可编程计算单元（PCU），使多个 Bank 能同时向各自的计算通路提供权重。其 HBM2 原型 [[14]](#ref-14) 采用 16 路 SIMD 执行半精度运算。

![Samsung HBM-PIM 的 Bank 与 PCU。原图取自 Samsung，编号依据 PIMSimulator 的 MAC 示例补充，表示数据依赖 [[13]](#ref-13) [[15]](#ref-15)](images/samsung-mac.png){.lightbox #fig-nm-samsung}

在 @fig-nm-samsung 的示例中，执行前先将程序写入控制寄存器文件（CRF），将激活预载到通用寄存器 GRF_A。进入计算模式后，内存控制器发出的命令与地址选择目标 Bank 和行列，并触发 PCU 从 CRF 取出 MAC 指令。行缓冲提供权重，GRF_A 提供激活，两者的乘积累加到 GRF_B。

连续 MAC 可以在 GRF_B 中更新同一组部分和。归约结束后，程序用搬移指令将结果写回 Bank，供后续访问。若多个 PCU 分担同一输出的不同 $K$ 段，仍需要在 PCU 之外合并结果。图中各项依赖可能跨越多条内存命令和多个周期。

当常规内存请求与计算命令都需要同一行缓冲时，切换行会打断连续乘加。多 Bank 带宽只有在权重分布均衡、多个 Bank 能同时推进时才能发挥出来。把每个 Bank 的计算单元做得更强，又会占用存储工艺上昂贵的逻辑面积。

因此需要分别统计 HBM 对外接口流量和 Bank 到 PCU 的内部流量。即使权重从未经过外部接口，内部读端口和行缓冲也会限制乘加速率。

### 三维存算与异构存储架构

**从平面互联到垂直互联。** 后摩智能的技术路线 [[16]](#ref-16) 将 SRAM-CIM 与三维堆叠结合（@fig-nm-houmo）。在计算层上方增设存储层，可以让许多局部接口并行传输下一批权重。路线图没有规定上层介质、键合间距或控制器数量，不能据此推断 M50 的堆叠结构。

![后摩智能公开的 SRAM CIM 与 3D CIM 技术路线 [[16]](#ref-16)](images/houmo.png){.lightbox #fig-nm-houmo width=72%}

混合键合（Hybrid Bonding）通过介质键合与铜对铜连接，把分别制造的存储裸片和逻辑裸片连在一起。@fig-vertical 中，实线示意本次选通的垂直路径，虚线表示未选通的路径。若逻辑层含 SRAM-CIM，权重跨过键合面写入阵列后，下一行输入可直接复用这块权重。若逻辑层是相对独立的处理单元（PE），权重从上层 Bank 经控制器进入 PE，能否省去下一次垂直传输取决于 PE 的本地缓冲。

![两种垂直互联剖面。Memory Die 与 SRAM-CIM Logic Die 组合是 3D-CIM 的一种可选结构。另一种结构参照 H²-LLM 的混合键合近存计算 [[17]](#ref-17)](images/vertical.png){.lightbox #fig-vertical}

**H²-LLM 的 Bank 与 PE。** 北京大学、东南大学、后摩智能等团队提出的 H²-LLM [[17]](#ref-17) 采用基于混合键合的近存计算（HB-NMP）。乘加由逻辑层的 PE 执行，DRAM Bank 通过垂直接口提供操作数。

增加铜连接能提高并行传输宽度，每个 Bank 的控制器也要管理更多信号。@fig-h-bond 给出的 40 nm 设计中，每个 Bank 配置 1024 个 HB I/O 引脚时，控制器合计约占逻辑层面积的 40%。继续加宽接口会挤压乘加器和缓冲区的空间。

![混合键合剖面与控制器面积占比，Li 等，Fig. 4 [[17]](#ref-17)](images/h-bond.png){.lightbox #fig-h-bond width=83%}

@fig-nm-hb-chip 中，集中式处理器既能访问普通 DRAM 通道，也能访问 HB-NMP 通道。每个 HB-NMP 通道为上层的每个 DRAM Bank 配置下层控制器和 PE。各 PE 独立拥有浮点单元、权重或 KV 缓冲及输出缓冲，在通道内共享一块输入缓冲。

![H²-LLM 的系统、存储与逻辑裸片、PE 内部结构，Li 等，Fig. 5 [[17]](#ref-17)](images/hb-chip.png){.lightbox #fig-nm-hb-chip}

同一 HB-NMP 通道在普通模式下接受集中式处理器的访存请求，在近存模式下由本地 PE 访问 Bank。两种模式互斥，因而该通道的外部访问和本地计算不能同时使用行缓冲。不同通道可以处于不同模式。

![输入的汇集、分发和按列计算，Li 等，Fig. 6 [[17]](#ref-17)](images/h-flow.png){.lightbox #fig-h-flow width=84%}

@fig-h-flow 给出了按输出列划分权重时的数据依赖。输入沿 $K$ 分散在多个 Bank，先汇集到共享输入缓冲。各 PE 从配对的 Bank 读取本地权重，接收完整输入，独立完成一组输出列并写回各自的 Bank。

这与实验二按 $N$ 切分的原理相同。完整输入的分发消除了 PE 间的部分和交换，也使共享缓冲的读端口和广播线承担了全部输入分发压力。增加 PE 数量之前，需要验证这些端口能否及时提供下一行激活。

**NAND 与异构存储。** 高带宽闪存（High Bandwidth Flash，HBF）[[18]](#ref-18) 通过并行 NAND 读路径为推理提供大容量权重存储。较少改写的专家权重可按需读入 SRAM，频繁追加的 KV Cache 则更适合留在便于改写的存储层。评估 HBF 要考虑读取粒度、并发度和首批数据到达时间。

HBF 描述存储技术，不能单凭带宽判断计算位置。Near-NAND 将处理逻辑布置在闪存附近，权重仍需经过阵列读出通路。In-NAND 让阵列中的存储状态直接参与运算，可在读出之前完成部分计算。

Liang 等人提出的 DIAMoND [[19]](#ref-19) 通过 2.5D 封装集成 In-NAND 和 Near-DRAM 计算。固定 NAND 阵列通过掩码选择参与运算的区域，支持在线选择专家。@fig-nand 用八选二示意激活哪些阵列块，频繁更新的工作集由近 DRAM 通路处理。块数与布局仅用于说明两类计算的位置。

![异构存储计算中的专家选择示意，橙色为本次选中的逻辑块，技术依据为 DIAMoND 公开摘要 [[19]](#ref-19)](images/nand.png){.lightbox #fig-nand width=88%}

## 存算芯片设计与性能分析

同一上投影中，180 MiB 是整份权重的容量，720 KiB 是单行激活在各逻辑块入口的合计接收量，2880 KiB 是没有局部归约时的上行部分和流量。三者对应不同的硬件资源。只有结合每个接口的带宽和实际经过次数，才能判断哪一段耗时最长。

### 存储容量、带宽与计算瓶颈

一次投影的有效操作量为 $F=2MKN$，用 $P$ 表示相应精度下的峰值操作率。记资源 $r$ 完成本次任务所需的占用时间为 $T_r$。即使不同资源可以完全并行，端到端延迟 $T$ 也不能小于最长的资源占用时间。

$$
T\ge T_{\rm lower}=\max_r T_r .
$$

同一资源承担的互斥操作应先相加。例如实验一关闭阵列重叠时，$T_{\rm array}=T_{\rm fill}+T_{\rm MAC}$。即使其他资源始终可用，首波仍要先装填再乘加，末波仍要等归约后才可输出。此类依赖会使实际延迟高于资源下界。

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

同一块写入一次、使用 $R$ 次，每次平均分摊 $1/R$ 块的装填量。若仅在普通 SRAM 命中，外存读取量减少，阵列装填量不变。公式中写口与乘加分别计时，若两者互斥，应用两者之和替换相应两项。实验一在高 DDR 带宽时显示的两种延迟，正对应这两种资源约束。

**DRAM Bank-PIM。** 设 Bank $i$ 的本地读量和有效带宽为 $D_i,B_i$，外部命令和数据分别计入控制时间 $T_{\rm cmd}$ 与接口时间 $D_x/B_x$，有

$$
\begin{aligned}
T_{\rm read}&=\max_i\frac{D_i}{B_i},\\
T_{\rm io}&=\max(T_{\rm cmd},D_x/B_x),\\
T_{\rm bank}&\ge\max(F/P_b,T_{\rm read},T_{\rm io}).
\end{aligned}
$$

Bank 分布不均时，最慢的 Bank 决定读取时间。将总字节数除以整堆 HBM 的汇总带宽会掩盖局部拥塞。三类架构还需分别核对权重、尺度、激活、累加器和双缓冲容量。任何一级发生溢出，都要把额外传输量计入相应接口。

### 芯片面积、功耗与能效权衡

芯片面积需要在宏阵列、普通 SRAM、归约器和 NoC 之间分配。若每个 Core 每隔 $\tau$ 秒要换入 $d$ 字节权重，$c$ 个 Core 就需要 $cd/\tau$ 字节每秒的持续带宽。超过外存上限后，增加 Core 只能分摊现有带宽。若为此缩小激活缓冲，反复读取输入还可能降低吞吐。

**固定计算规模下的宏尺寸。** [5.8 节的单宏频率分布](../08-DigitalCIM/section.qmd#fig-dc-frequency)说明，增加单宏位乘法器数量可能延长关键路径。AccelCIM [[2]](#ref-2) 进一步固定整组阵列共有 512K 个位乘法器，改变每个宏承担的份额，比较权重驻留和输出驻留分别搭配广播或脉动传输的四种设计。

![固定阵列总计算规模，改变每个宏的位乘法器数量。能效按 TOPS/W 计，面积效率按单位面积吞吐计，AccelCIM Fig. 11 [[2]](#ref-2)](images/acc-size.png){.lightbox #fig-acc-size}

@fig-acc-size 中，大宏的能效较高，单位面积吞吐却在中等规模附近达到峰值。小宏需要重复配置更多宏间接口和外围逻辑。扩大单宏能分摊这些开销，但同一个输入要驱动更多内部计算单元，广播布线与驱动器也占用面积。两种成本随规模反向变化，能效最高的设计未必能在给定面积内提供最高吞吐。

**增加写端口的代价。** @fig-acc-penalty 比较单个宏启用计算与 I/O 重叠前后的相对效率。零点表示不变，负值表示下降。为了在计算期间更新另一组权重，宏内需要额外的选通和驱动电路。这些电路占用面积，切换时也消耗动态能量。

![计算与 I/O 重叠对单个宏能效和面积效率的影响，AccelCIM Fig. 3 [[2]](#ref-2)](images/acc-penalty.png){.lightbox #fig-acc-penalty width=88%}

**Bank 数量与更新时间。** 在单个 Bank 深度和位宽固定时，增加 Bank 可以保留更多权重。若多组 Bank 共用一个 I/O 端口，全部更新所需时间至少随总字节数成比例增长。@fig-acc-array 是 AccelCIM 的 28 nm 设计评估，以 4 TOPS 宏为基准构建 $2\times4$ 宏阵列，改变每宏 Bank 数量。OL 与 NOL 分别表示支持和不支持重叠。

![改变宏内 Bank 数量后的阵列能效和面积效率，AccelCIM Fig. 12 [[2]](#ref-2)](images/acc-overlap.png){.lightbox #fig-acc-array}

对同一数据流和 Bank 数量，启用重叠通常使能效下降约 25% 至 35%。Bank 较多时，部分设计的单位面积吞吐反而上升。共享写口引起的更新等待越长，在更新期间继续乘加的收益就越大，足以抵消部分新增面积。同样的端口在实验一默认带宽下几乎没有延迟收益。实际设计要先测量能够被隐藏的等待时间，再决定是否增加电路。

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

@fig-workload 只比较一次投影的权重复用与激活工作集。横轴为总 MAC 数除以本次装入的权重元素数，纵轴为同时保留全部输入和输出所需的字节数，不含权重、历史 KV 和临时部分和。稠密负载统一采用 INT8 输入、BF16 输出及同一个投影矩阵，权重只装一次。因此复用次数 $R=M$，输入输出工作集 $C_{\rm IO}=66M$ KiB。稠密点落在同一条线上，反映的是输入行数的变化。

![不同输入规模下的一次投影。双对数坐标上的点由张量尺寸和专家访问次数计算，未包含完整模型的执行时间](images/workloads.png){.lightbox #fig-workload}

单行 Dense Decode、四帧流式语音、32 个候选状态的世界模型分别取 1、4、32 行。ViT 取 $14\times14$ 个图像块，Prefill 取 512 行，Video DiT 取八帧、每帧 196 个位置。后者每个权重参与 1568 次 MAC，但同时保留输入和输出要 103488 KiB。分段计算能缩小激活工作区，若段间覆盖了权重，就得牺牲横轴上的复用。

MoE Decode 使用宽度 2176 的专家上投影。八行输入各选 16 个专家，若选择完全分散，128 份专家权重各使用一次。若八行共享同一组专家，只需装入 16 份权重，每份复用八次。两种情形都完整保留分发后的输入与专家输出，工作集同为 $128(6144+2\times2176)=1\,343\,488$ B，即 1312 KiB。

这两个 MoE 点说明，同样的激活容量可以对应不同的权重流量。真实芯片的瓶颈还取决于可用带宽、片上容量和其他常驻状态。长上下文会增加 KV 读写，视频和世界模型可能跨步保留状态，流式输入还受每次启动延迟影响。

| 工作负载 | 优先检查 | 容易忽略的限制 |
|:---|:---|:---|
| 小 Batch Decode | 权重重装字节数、空闲槽位 | 长上下文会让不断追加和读取的 KV 占用同一外存接口 |
| Prefill、ViT | 每拍有效 MAC、广播树占用 | 多行能复用权重，输入和结果端口也要同步提速 |
| MoE Decode | 实际访问的专家并集、跨芯载荷 | 权重能放下时，偏斜访问仍会让个别 Core 排队 |
| 视频、DiT | 激活峰值、分块写回量 | 缓冲缩小可能迫使权重重新装填 |
| 流式语音 | DMA 启动和首项流水延迟 | 小块很难摊薄固定开销 |
| 世界模型 | 跨步权重保留时间、动态状态容量 | 下一步依赖上一步状态，未必能合成大矩阵 |

## 总结与思考

一次投影能否高效执行，取决于各级存储和计算单元能否配合。权重留在普通 SRAM 可以减少 DDR 读取，留在阵列还可以省去装填。沿 $N$ 扩展要为输入广播预留带宽，沿 $K$ 扩展则要为高精度部分和安排累加器和归约链路。多芯与三维集成改变了这些数据经过的物理接口，仍须逐级核对容量、端口和等待时间。

在实验一中，保持 2048 KiB 双缓冲，把并行槽位从 16 增至 32，每波仍只能装入 16 块。若再将权重 SRAM 扩至 4096 KiB，哪个接口限制了吞吐？在实验二中，16 颗芯片分担 24 个归约块，即使传输不耗时，最忙芯片的乘加时间最多能缩短到单芯片的几分之一？

## 参考与引用

1. []{#ref-1}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022
2. []{#ref-2}**会议论文** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/pdf/2604.17692v1)，DAC 2026，arXiv:2604.17692v1
3. []{#ref-3}**产品资料** 后摩智能，[后摩漫界®M30](https://www.houmoai.com/55/ProductType.html)
4. []{#ref-4}**开发者文档** 后摩智能，[简介](https://developer.houmoai.com/hmdoc/m30/software-manual/latest/performance-evaluation-and-optimization/profiler_tool_guide/profiler/intro.html)，M30 Profiler 性能调试工具用户指南 2.6.0
5. []{#ref-5}**芯片手册** 后摩智能，[1. 概述](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/intro/index.html)，M50 芯片产品简介 1.0.0
6. []{#ref-6}**开发者文档** 后摩智能，[硬件特性](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/2_func/hardware.html)，PostMo-Runtime 运行时用户指南 1.6.0
7. []{#ref-7}**芯片手册** 后摩智能，[2. 功能介绍](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/latest/chip-manuals/M50_chip_introduction/functions/index.html)，M50 芯片产品简介 1.0.0
8. []{#ref-8}**厂商公告** 后摩智能，[后摩智能全系产品亮相中移合作伙伴大会，融入链长生态释放终端AI潜能](https://www.houmoai.com/1/41/NewsDetails.html)，2025
9. []{#ref-9}**会议报告** Sudeep Bhoja，[CORSAIR: An In-Memory Computing Chiplet Architecture for Inference-Time Compute Acceleration](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf)，Hot Chips 2025
10. []{#ref-10}**标准** Bita Darvish Rouhani 等，[OCP Microscaling Formats (MX) Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，Open Compute Project，v1.0，2023
11. []{#ref-11}**产品手册** 后摩智能，[1. 产品介绍](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-duo-m.2/LQ50_DUO_M.2_product_introduction/intro/index.html)，LQ50 Duo M.2 卡产品简介 1.0.6
12. []{#ref-12}**论文** Juan Gómez-Luna 等，[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814v7)，2022，arXiv:2105.03814v7
13. []{#ref-13}**技术文章** Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)
14. []{#ref-14}**会议论文** Young-Cheon Kwon 等，[25.4 A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021
15. []{#ref-15}**模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)
16. []{#ref-16}**技术资料** 后摩智能，[核心技术](https://www.houmoai.com/Technology.html)
17. []{#ref-17}**会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025
18. []{#ref-18}**技术文章** Sandisk，[Scaling the Memory Wall: Behind Sandisk’s High Bandwidth Flash for AI Inferencing](https://www.sandisk.com/company/newsroom/blogs/2025/scaling-beyond-the-wall-inside-sandisks-high-bandwidth-flash-for-ai)，2025
19. []{#ref-19}**会议论文** Ling Liang 等，[DIAMoND: Dynamic Inference for Adaptive Edge MOE with Heterogeneous In-NAND and Near-DRAM Compute Architecture](https://doi.org/10.1109/ISCA66397.2026.00078)，ISCA 2026
