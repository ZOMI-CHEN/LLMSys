<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.9 大模型存算芯片架构

::: {.source-credit}
By ZOMI
:::

假设一颗芯片有 64 MiB 可用于存放权重的 SRAM。把 [5.8 节](../08-DigitalCIM/section.qmd) 的数字存算阵列铺满这块空间，能让 LLMSys-50B 的一个上投影在片上连续算两步吗？

这个投影有 360 MiB 的 BF16 权重。第一步可以分六轮装入，每轮算一部分输出。等第二步的输入到来，芯片已经跑过其余几十层，第一轮的权重很可能早已被覆盖。反过来，如果一开始就有 128 行输入，每轮装入的权重都可以连续使用 128 次。**同一块存算阵列能省下多少次权重读取，取决于下一行输入到达时，这块权重还在哪里。**

## 大模型存算芯片的体系结构

先跟随一行输入走过上投影。沿途有三处可以停放权重，设备内存、片上缓冲和直接参与乘加的存算阵列。每跨过一处边界，带宽、可用容量和权重的复用次数都要重新计算。

### 大模型计算与存储需求

沿用[本章参考负载](../01-ChipWorkloads/section.qmd)，令 $M$ 为本次调用共用一个权重矩阵的输入行数。FFN 的 Up Projection 将每行的 $K=6144$ 个元素扩展成 $N=30720$ 个元素。一次乘加计两次操作，输入、权重和输出都用 BF16 表示，则

$$
\begin{aligned}
Y&=XW,\quad F=2MKN,\\
X&\in\mathbb R^{M\times K},\quad W\in\mathbb R^{K\times N},\\
D_W&=2KN=360\ \mathrm{MiB},\\
D_X&=2MK,\qquad D_Y=2MN .
\end{aligned}
$$

单请求 Decode 只有一行。@fig-nm-projection 左侧从存储器读出输入与权重，再将结果写回。右侧让权重留在存储侧，主机发送输入，收回输出。两边都只统计穿过竖虚线的有效载荷，各张量只传一次。

![单行 BF16 上投影的两种执行位置，橙色箭头对应整块权重读取](images/projection.png){.lightbox #fig-nm-projection}

[]{#从计算中心到存储中心}右侧来回只传 $12+60=72$ KiB，左侧多传 360 MiB。两者之比是 $1+360\times1024/72=5121$。这个数字限定在**权重已就位之后的主机接口**。两边都要执行 188,743,680 次乘加，存储侧仍要驱动阵列、合并部分和，首次把权重写进去也要花时间。

把范围扩大到完整模型，$P$ 个参数以每个 $b$ bit 紧密排列，至少需要 $Pb/8$ 字节。下表用十进制 GB，列出两个假想参考模型的精确 Backbone 预算和另配的查找表。LLMSys-50B 和 LLMSys-500B-A40 的 Backbone 分别有 50,416,609,280 和 501,384,950,784 个参数。16 bit 对应 BF16，8 bit 可表示 INT8 或 FP8。各行按统一位宽估算，尚未计入块尺度、零点、对齐填充和运行时空间。

| 对象（GB） | 16 bit | 8 bit | 4 bit |
|:---|---:|---:|---:|
| 50B Dense | 100.83 | 50.42 | 25.21 |
| 500B-A40 MoE | 1,002.77 | 501.38 | 250.69 |
| 80B N-gram 表 | 160 | 80 | 40 |

即使压到 4 bit，Dense 的 Backbone 与表同放也需要 65.21 GB。不过每个 token 只查 2048 个 N-gram 元素，按 4 bit 计算有效数据仅 1 KiB。把表放在容量较大的存储层，按索引预取，可能比挤占矩阵的常驻空间更划算。判断的依据是随机访问延迟和实际读出的页数，不能用 40 GB 除以顺序带宽来估计一次查表。

### 以 CIM 为矩阵引擎的异构架构

NPU 描述面向神经网络的处理器，CIM 描述存储单元与计算电路的组织方式。一颗 NPU 可以用 CIM 构造矩阵引擎。@fig-soc-path 直接让 SRAM-CIM 承担高并行度、高复用率的 GEMM，省去另一套独立的通用矩阵阵列。主机提交计算图和张量地址，片上控制器据此安排数据传输和计算。

![以 SRAM-CIM 为主矩阵引擎的教学 SoC。底部列出可选的外部供数路径，右下为可选的近存计算](images/soc-path.png){.lightbox #fig-soc-path}

沿图中绿色 Core 的上边看，NoC 可以把同一段激活广播给多个 Macro。每个 Macro 持有不同的权重列，同时产生不同输出通道。接着再送下一行激活，权重原地复用。若一个点积跨越多个 Macro，局部加法器先合并部分和，减少需要穿过 NoC 的宽数据。共享 SRAM 还要保存残差、等待另一分支的中间值和 DMA 预取的数据。

右侧向量处理器（VPU）和特殊函数单元（SFU）处理归一化、旋转位置编码、指数和逐元素门控。以 Softmax 为例，求最大值、指数、求和和除法有先后依赖，矩阵阵列再宽也不能免掉这些步骤。若右下方的存储器还集成了 PIM，可以把随请求变化的长向量留在 Bank 附近，仅发送查询和回收结果。是否值得多走这条路径，要把命令与同步时间一起计入。

### 存储层级与权重驻留

说一份权重“已驻留”，需要指明下次执行时能跳过哪一步。

| 驻留位置 | 下次调用可省去 | 仍需完成 | 典型失效原因 |
|:---|:---|:---|:---|
| 设备内存 | 从主机或模型库重新装入 | 读出权重分块、跨内存接口 | 切换模型或换出专家 |
| 片上 SRAM | 访问片外权重源 | 片上分发、格式转换、阵列装填 | 其他层或激活占用缓冲 |
| CIM Macro | 重写当前权重块 | 输入驱动、乘加、归约、输出 | 下一块权重覆盖当前位置 |

这里的 SRAM 有两种用途。阵列中的单元保存参与乘加的权重，普通 SRAM 为 DMA、向量处理器和归约器提供可读写的工作区。即使阵列容量足够，两条 FFN 分支也要有地方暂存中间结果。划给常驻权重的空间越大，能留给双缓冲和并发请求的空间就越少。

外部供数可以选 DDR 或 LPDDR。若许多 Core 同时换块，所需持续带宽超过这些通道的能力，才需要考虑更宽的接口、更多通道或 HBM。高带宽闪存 HBF [[1]](#ref-1) 则用并行的 NAND Flash 路径为推理提供大容量读带宽。可将较少改写的专家权重放在那里，用 SRAM 暂存即将计算的块，让频繁追加的 KV Cache 留在可快速改写的存储层。评估 HBF 要看一次读取的粒度、并发度和首批数据到达时间，不能直接套用 DRAM 的随机读写模型。

设权重块大小为 $D$，重用前有 $t$ 秒可供预取，源端有效带宽为 $B_s$，每次启动需 $\alpha$。要在旧块算完前装好新块，至少要求

$$
\alpha+D/B_s\le t,\qquad C_{\rm free}\ge 2D .
$$

第二个条件针对两个等大的权重缓冲区。以 64 MiB 专用空间为例，若两区平分，单块只剩 32 MiB，360 MiB 就要分 12 轮。只有读写能并行且预取窗口足够时，多分几轮才可能缩短总时间。

## SRAM 存算芯片架构

把一个分块送到阵列，有的芯片用硬件线程协调一组引擎，有的芯片在每个计算核心旁配专用权重存储。两种组织的差异，沿着一条 DMA 搬运路径就能看清。

### 后摩智能 M30 与 M50 存算芯片

后摩漫界 M30 [[2]](#ref-2) 的产品页给出 INT8 100 TOPS 和 128 GB/s 内存带宽。M30 Profiler 手册 [[3]](#ref-3) 从调试视角描述处理器，一颗 SoC 最多有四个 IPU 核，每核四个 Tile，Tile 内有 RISC-V 处理器。工具能逐 Tile 观察指令执行，同时记录 DDR 平均和峰值带宽。若几个 Tile 同时停在搬运指令上，先观察这一段的 DDR 流量，才能判断增加计算线程有没有帮助。

@fig-m30 左侧的两组 GDDR6 接口向四个 IPU 核供数。沿虚线放大其中一个核，每个 Tile 都有自己的控制、矩阵与向量单元。把每个 Tile 的时间线与内存带宽对齐，才能区分计算负载不均和所有 Tile 同时缺数据。

![M30 的 SoC、IPU 与 Tile，后摩智能 Profiler 指南图 1 [[3]](#ref-3)](images/m30.png){.lightbox #fig-m30}

M50 的第二代天璇 IPU [[4]](#ref-4) 可以按负载调整参与运算的单元数。@fig-m50-soc 中部是 IPU，左边是连接主机与其他芯片的接口，右边是内存和电源管理模块。下方还有独立的系统控制逻辑。主机经 PCIe 提交任务之后，后续每一块权重可以从板上内存取出，无须再经主机往返。

![M50 的计算、连接与存储子系统，后摩智能《M50 芯片产品简介》图 1.1 [[4]](#ref-4)](images/soc.png){.lightbox #fig-m50-soc width=82%}

把系统框图中的 IPU 展开，运行时手册 [[5]](#ref-5) 给出每颗 M50 最多两个 IPU 核，每核四个 Tile。@fig-m50-ipu 中间的四个方块各对应一个硬件线程，可以分别处理不同任务，也可以合作执行一次投影。M30 与 M50 文档给出的核数上限不同，单核内部的并行度和可用数据类型也会影响总算力，不能按核数给两代芯片排序。

![从 IPU 核展开到 Tile 内的执行单元，后摩智能 PostMo-Runtime 图 12 [[5]](#ref-5)](images/ipu.png){.lightbox #fig-m50-ipu}

例如，把 30720 个输出通道均分给同一 IPU 的四个 Tile，每个线程负责 7680 列。控制核安排 DMA 将相应权重和输入搬到本地，Tensor Engine 承接矩阵运算，向量与特殊函数单元可以就地执行 SiLU 和乘法。Gate 与 Up 若按相同的列范围分配，两个分支在本地就能配对。图右列概括了计算和共享存储，DMA 由配套文字说明。这是按公开功能构造的映射例子，具体阵列的行列数、端口时序和线程分派策略并未在图中给出。

**更新权重时能否继续计算？** M50 的双端口 SRAM-CIM [[6]](#ref-6) 为权重更新提供了并行通路。从系统调度看，独立读写通路让控制器有机会在当前块计算时装入下一块。假设装载、计算、输出分别占用独立资源，耗时 $t_l,t_c,t_o$，共 $q$ 个等长块，忽略冲突，流水时间为

$$
\begin{aligned}
t_{\rm cycle}&=\max(t_l,t_c,t_o),\\
T_{\rm pipe}&=t_l+t_c+t_o\\
&\quad +(q-1)t_{\rm cycle}.
\end{aligned}
$$

这里的 $t_{\rm cycle}$ 是稳定输出相邻两块的间隔。第一块要经历三个阶段，之后每过一个最慢阶段的时间才能交出下一块。若三段分别为 8、5、2 微秒，12 块串行用 180 微秒，理想流水用 103 微秒。此时再把计算时间减半，稳态仍然每 8 微秒出一块。弹性调整参与计算的单元数可以适配不同矩阵形状，能否继续提高吞吐取决于下一块何时可用。

**从引脚速率推到模型容量。** M50 功能手册 [[7]](#ref-7) 列出 INT8、INT16、bFP16 和 bFP24，最高弹性算力 160 TOPS，bFP16 最高 100 TFLOPS。bFP16 的名称不足以确定其与某个 MX 格式的编码兼容性。六个独立的 32 bit LPDDR5 通道，每引脚最高 6.4 Gbit/s，因而

$$
BW_{\rm peak}=6\times\frac{32}{8}\times6.4=153.6\ \mathrm{GB/s}.
$$

芯片最大支持 48 GB。用 50B 整数预算估算，4 bit 权重占 25 GB，余 23 GB。假如每步按峰值完整扫描一次，仅此就要 $25/153.6=162.8$ ms，单请求至多约 6.14 token/s。换成精确 Backbone，容量变成 25.21 GB。这里的 4 bit 只是装箱和顺序读取的假设，实际部署还需确认低位权重的解包路径、算子支持、缓存和板卡容量。

### d-Matrix Corsair 数字存算 Chiplet

Corsair [[8]](#ref-8) 将控制也分成多级。沿 @fig-cor12 从外向内看，Chiplet 有全局 RISC-V 控制核、LPDDR、PCIe 和 Die-to-Die（D2D）接口。四个 Quad 各有局部 RISC-V 控制核与指令分派单元 DE。每个 Quad 管四个 Slice，每个 Slice 的两个 Core 共享一块 Global Memory（GM）。一颗 Chiplet 合计 $4\times4\times2=32$ 个 Core。

![Corsair 从 Chiplet 到 Quad、Slice 和 Core 的控制层级，Bhoja，Hot Chips 2025，第 12 页 [[8]](#ref-8)](images/corsair-12.png){.lightbox #fig-cor12}

假设两个 Core 分别算 Gate 和 Up。两者可以在 GM 读取同一行激活，权重则来自各自的 Stash SRAM。进入数字存算阵列（DIMC）之前，权重还要恢复为计算通路接受的块格式。@fig-cor14 左边把计算格式和存储格式并列，右边给出不同格式相对于基准的压缩比。稀疏格式要同时搬运非零值和位置元数据。

![存储格式、计算格式与在线解压，Bhoja，第 14 页 [[8]](#ref-8)](images/corsair-14.png){.lightbox #fig-cor14}

压缩可以让一块 Stash 装进更多权重。若解压器每秒只能还原 $B_d$ 字节，压缩比为 $c$，存储端每秒交付 $B_r$ 字节，则计算端最多得到 $\min(cB_r,B_d)$ 字节的还原数据。Core 内部的部分积归约、向量 SIMD 和在线格式转换接续 [5.8 节](../08-DigitalCIM/section.qmd) 的块浮点计算，块尺度随相应数据参与运算，归约结果再转为后续算子需要的格式。

![Slice 内的两份 Stash、共享 GM 和片外 LPDDR，Bhoja，第 17 页 [[8]](#ref-8)](images/corsair-17.png){.lightbox #fig-cor17}

@fig-cor17 左上角把容量标在资源旁。每个 Core 旁有 6 MB Stash，两核共享由四个 Bank 组成的 4 MB GM。按图中标称单位，一颗 Chiplet 有 $32\times6=192$ MB Stash 和 $16\times4=64$ MB GM。这个加法只回答总容量。一个 Core 无法把另一核空闲的 Stash 当作自己同延迟的读端口。即使把 360 MiB 的上投影均匀铺开，BF16 每核仍需 11.25 MiB，超过 6 MB。若按每权重 1 B 计，每核降到 5.625 MiB，已经接近上限，还要为尺度和换块留空间。

右侧给出 GM 和 Stash 的带宽 307 和 614 GB/s，两者都按 64 B 向量寻址。DMA 支持带步长的四重嵌套循环，Data Reshape Engine（DRE）可做转置、张量插入和抽取。例如按列切分行主序权重，取完一段连续列后需要跨过同一行余下的数据，下一次读才能回到目标列。用步长描述这个过程，能省去控制核逐行发命令。

图下方的两个 LPDDR 接口每个 25.6 GB/s，每颗 Chiplet 合计 51.2 GB/s，可用于前缀缓存、暂停请求的 KV Cache 以及 Prefill 和 Decode 之间的状态交接。片外接口与 Stash 服务于不同阶段，只有预取跟得上，Core 才能持续按本地速率取数。

### 多芯互联与计算扩展

多放一颗芯片，先要弄清新增的内存接在哪里。@fig-duo 中两颗封装各自连接本地内存。力擎 LQ50 Duo M.2 板卡 [[9]](#ref-9) 配置的是**整板** 48 GB LPDDR5/LPDDR5X，聚合带宽 307.2 GB/s。若数据全在一侧，另一颗芯片要先跨芯取数，就用不到两套内存通道的全部带宽。

![后摩双芯模组的封装与板端接口，LQ50 Duo M.2 产品简介图 1.1 [[9]](#ref-9)](images/duo.png){.lightbox #fig-duo width=38%}

M50 芯片手册 [[7]](#ref-7) 给出两路 HM-Link，每路四个通道，单向最高 4 GB/s、双向合计最高 8 GB/s，可连接不同芯片的 IPU 本地内存与 DDR。即使忽略启动开销，通过一路单向链路传 60 KiB 也要 $61440/(4\times10^9)=15.36$ 微秒。把计算安排到权重所在的芯片，往往只需送一行输入。

Corsair 把低延迟互联先做到封装内。@fig-cor20 左图的六对连接让四颗 Chiplet 两两直连，右图是它们在同一基板上的位置。报告给出的每对 128 GB/s 对应两条 D2D 链路，不能把这个数字乘以所有边数当成一次归约的可用带宽。

![封装内四颗 Chiplet 的全互联与基板布局，Bhoja，第 20 页 [[8]](#ref-8)](images/corsair-20.png){.lightbox #fig-cor20}

扩展到双卡四封装共 16 颗 Chiplet，通信还要经过桥接 PCIe。@fig-cor19 列出的 D2D、桥接 PCIe、交换 PCIe 延迟分别为 115、400、650 ns。几千字节的 Decode 消息对这段固定时间十分敏感。Prefill 一次交接许多行，才更容易使链路接近持续带宽。

![从 16 到 64 颗 Chiplet 的分级互联与并行策略，Bhoja，第 19 页 [[8]](#ref-8)](images/corsair-19.png){.lightbox #fig-cor19}

当数据越过节点，@fig-cor21 左边的网卡在右侧分出两条通路。上方对 PCIe 事务做协议处理，下方 Bridge Port 提供旁路。透明网卡将 PCIe 通信语义延伸到以太网，软件可以沿用设备间的通信操作，物理路径却多了协议处理和网络传输。

![从 PCIe 到以太网的透明网卡，Bhoja，第 21 页 [[8]](#ref-8)](images/corsair-21.png){.lightbox #fig-cor21}

把视角再拉远，@fig-cor22 中每个节点先接入机架交换网络，再经上方交换机连接其他机架。频繁交换部分和的张量并行宜优先落在短路径上。按层切开的流水线并行只在阶段边界发送激活，专家并行则要按本轮路由决定目的地。后两者能否跨节点扩展，取决于阶段是否均衡、热点专家是否集中在同一条上行链路。

![多节点与多机架扩展路径，Bhoja，第 22 页 [[8]](#ref-8)](images/corsair-22.png){.lightbox #fig-cor22}

**切分维度决定了链路上传什么。** 回到 $Y=XW$。沿输出维 $N$ 分列，$W=[W_1,W_2]$，两颗芯片各自算 $Y_i=XW_i$，结果按列拼回 $Y=[Y_1,Y_2]$。沿归约维 $K$ 分行，输入也跟着拆开，两颗芯片都要产生全部输出通道的部分和。

$$
\begin{gathered}
X=[X_1,X_2],\quad W=\begin{bmatrix}W_1\\ W_2\end{bmatrix},\\
Y=X_1W_1+X_2W_2 .
\end{gathered}
$$

![绿色为各处理单元持有的权重区域。按列切分后拼接，按行切分后逐元素相加](images/split.png){.lightbox #fig-nm-split}

将 @fig-nm-split 扩展到 $P$ 个处理单元，不计传输协议，左图所有接收端合计收到 $P D_X$，右图只收到 $D_X$。代价出现在紫色区域。右图若把每份部分和都交回主机，按每元素 $s$ 字节计，主机要收 $PMNs$ 字节。输出较宽时，宁可多发几份窄输入，也可能比收回多份宽结果更划算。

**同样的选择也出现在片内。** LLMSys-50B 上投影的一个输出要沿 $K$ 加足 6144 项。如果每块阵列只有 256 行，每列就只能先交出 256 项的部分和。用 $256\times256$ 个权重为一个逻辑块，整层要分成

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

2880 表示逻辑权重块数。物理阵列可以在时间上复用，但每次覆盖都要付出写入成本。若跨芯片边界必须通信，可以先在芯片内合并同一列的部分和，再把更少的结果送上长链路。Corsair 的软件栈就把这一步编进了计算图。

## 三维存算与异构存储架构

用更多芯片容纳权重，代价是芯片之间需要交换数据。还有一条路可以利用存储器内部已经存在的并行性。多个 Bank 可以同时打开不同的行，若能在各自的行缓冲旁完成乘加，就只需把少量输入和归约结果送出存储器。

### DRAM-PIM 与 HBM-PIM

UPMEM [[10]](#ref-10) 把可编程的 DPU（DRAM Processing Unit）放在 DRAM 数据旁。主机先决定哪段数据分给哪个 DPU，向设备装入程序和初始数据，然后启动执行。若下一轮仍由同一个 DPU 处理这段数据，就可以让数据继续留在本地。

![UPMEM 的主机、内存模组与单芯片内部结构，Gómez-Luna 等，Fig. 1 [[10]](#ref-10)](images/upmem.png){.lightbox #fig-nm-upmem}

@fig-nm-upmem 右边每个 DPU 都有自己的 64 MB 主存储体（MRAM）、64 KB 工作存储器（WRAM）和 24 KB 指令存储器（IRAM）。程序通过 DMA 把一段数据从 MRAM 调入 WRAM，再由流水线执行指令。各 DPU 可并行工作，跨 DPU 交换由主机协调。

广播同一输入和分别装入权重，在总线上能达到的带宽不同。

![UPMEM 主机传输实测，左图改变传输大小，右图改变同一 Rank 中的 DPU 数量，Gómez-Luna 等，Fig. 10 [[10]](#ref-10)](images/bandwidth.png){.lightbox #fig-nm-bandwidth}

@fig-nm-bandwidth 左图中，小块传输的持续带宽随长度增长。右图每个 DPU 传输 32 MB，64 个 DPU 并行时，主机下发不同数据约为 6.68 GB/s，回收约为 4.74 GB/s。红色三角形代表广播，同一缓冲区被多次使用，主机缓存局部性更好，有效带宽达到 16.88 GB/s。若拿这个数去估计不同权重分片的装入时间，就会低估开销。

DRAM 激活一行时，存储电容与位线共享电荷，感测放大器辨认并恢复微小的电压差，整行数据暂存在行缓冲中。普通读命令再选出其中一部分，通过共享通路送往接口。多个 Bank 各自打开一行时，内部同时可用的数据可能远多于外部接口一次能送走的数据。

![Samsung 的 HBM 与 HBM-PIM，左下放大 Bank 和 PCU [[11]](#ref-11)](images/samsung.jpg){.lightbox #fig-nm-samsung width=88%}

顺着 @fig-nm-samsung 的虚线看，权重从激活行的行缓冲送到附近的可编程计算单元（PCU）。这款 HBM2 原型 [[12]](#ref-12) 用 16 路 SIMD 并行做半精度运算。主机可以向多个计算单元分发相同输入，各单元用本地权重更新不同的部分和。

以 Samsung 公开模拟器 [[13]](#ref-13) 的一条 MAC 为例，控制寄存器文件 CRF 保存指令，局部通用寄存器提供输入，Bank 提供权重，累加结果可留在 GRF_B。后续指令继续更新它，最后把结果写回 Bank 供主机读取。若分片沿 $K$ 展开，主机或下一级还要把同一输出的部分和加起来。

当常规内存请求与计算命令都需要同一行缓冲时，切换行会打断连续乘加。多 Bank 带宽只有在权重分布均衡、多个 Bank 能同时推进时才能发挥出来。把每个 Bank 的计算单元做得更强，又会占用存储工艺上昂贵的逻辑面积。

### Hybrid Bonding 与 3D-CIM

后摩智能的技术路线 [[14]](#ref-14) 将 SRAM-CIM 与三维堆叠结合。@fig-nm-houmo 左侧的权重就在参与计算的 SRAM 单元中，右侧增加了垂直供数的机会。一个可行的分工是让上层提供下一块权重，底层在当前块上连续计算。概念图没有规定上层介质、键合间距或控制器数量，不能据此认定 M50 采用了某种堆叠结构。

![后摩智能公开的 SRAM CIM 与 3D CIM 技术路线 [[14]](#ref-14)](images/houmo.png){.lightbox #fig-nm-houmo width=72%}

**带宽足够大时，瓶颈会转向逻辑层。** Li 等人的 H²-LLM [[15]](#ref-15) 研究低 Batch 推理。@fig-h-roof 中横轴是每读写一个字节可做的浮点操作，橙色水平线代表存储芯片内部计算单元的算力上限。蓝色三角形对应不同 Batch 的全连接层，绿色圆点对应不同 KV 共享程度的注意力。随着权重复用增加，点向右移，原先受外存限制的集中式处理器逐渐能提供更高的性能。

![存储芯片内近存单元与集中式处理器的 Roofline，Li 等，Fig. 3 [[15]](#ref-15)](images/h-roof.png){.lightbox #fig-h-roof width=78%}

混合键合（Hybrid Bonding）允许把 DRAM 和逻辑电路分开制造，通过密集的垂直互联连接。@fig-h-bond 左侧的铜连接越多，越多数据可以并行送入逻辑层，控制器面积也随之增加。论文的 40 nm 设计中，每 Bank 管理 1024 个 HB I/O 引脚时，控制器约占逻辑层面积的 40%。继续加宽接口会挤压乘加器和缓冲区的空间。堆叠层数还要受功耗密度、散热、键合良率与封装成本约束。

![混合键合剖面与控制器面积占比，Li 等，Fig. 4 [[15]](#ref-15)](images/h-bond.png){.lightbox #fig-h-bond width=83%}

**一个 Bank 配一个 PE。** @fig-nm-hb-chip 左侧的集中式处理器既能访问普通 DRAM 通道，也能访问 HB-NMP 通道。中间的 HB-NMP 通道在上层放 DRAM Bank，下层放与各 Bank 配对的控制器和处理单元 PE。右侧每个 PE 都有自己的浮点单元、权重或 KV 缓冲及输出缓冲。所有 PE 共享一块输入缓冲。

![H²-LLM 的系统、存储与逻辑裸片、PE 内部结构，Li 等，Fig. 5 [[15]](#ref-15)](images/hb-chip.png){.lightbox #fig-nm-hb-chip}

一个 HB-NMP 通道在普通模式下接受集中式处理器的访存，在近存模式下把 Bank 交给本地 PE。两种模式互斥，保护同一行缓冲。若一个算子只用一半通道，其他通道可以服务另一项工作。能否找到这样的独立工作，取决于张量如何切分。

![输入的汇集、分发和按列计算，Li 等，Fig. 6 [[15]](#ref-15)](images/h-flow.png){.lightbox #fig-h-flow width=84%}

@fig-h-flow 左侧的输入沿 $K$ 分成多段存在各 Bank，权重却按输出列划分。右侧第 ① 步把输入拼入 Input Global Buffer，第 ② 步准备各 PE 的本地权重，第 ③ 步分发输入，第 ④ 步将输出写回各自的 Bank。每个 PE 都能独立完成一组输出列，不需要在 PE 之间交换部分和。这给设计者省下了一张 PE 间的 NoC，却要求软件遵守这种布局。

**先绑定数据，再决定执行位置。** @fig-h-bind 从左到右给出一个并行 Transformer 的例子。先把算子图分成依次推进的访存组 MAG。每组再沿依赖关系分成互不相连的子图 MPG，同一 MAG 内各 MPG 独占互不相交的通道集合，合起来覆盖可用通道。最后在子图内部按依赖分层，把同一层可并行执行的算子分到不同通道。

![算子图、访存组、粗粒度与细粒度通道绑定，Li 等，Fig. 7 [[15]](#ref-15)](images/h-bind.png){.lightbox #fig-h-bind}

图中有两个普通通道和六个近存通道。Prefill 由集中式处理器执行，可以从两类通道读取权重。Decode 时，只绑定普通通道的算子交给集中式处理器，只绑定近存通道的交给 PE。横跨两类通道的 GEMM 沿 $N$ 拆开，让两侧算不同的列。这样，同一份权重的物理位置可以服务两个阶段，无须在阶段切换时把整层重新分发。

![两组访存在 Decode 中的逻辑执行次序，Li 等，Fig. 8 [[15]](#ref-15)](images/h-time.png){.lightbox #fig-h-time width=86%}

再看 @fig-h-time 左端，灰色 K 在普通通道上执行，蓝色 Q 在近存通道 4、5 上执行，下面的 V 和 F3 也能同时推进。黄色 QK 要等到 Q 和 K 都准备好。深色竖条标出同步位置。Q、K 的汇合是组内同步，QK 的两部分还要在集中式和近存引擎之间同步。进入下一组前，QK、V、F3 都须完成。图中假设有八个向量处理单元来承接各子图的结果，若无法独立分配，原本并行的子图还要等同一组向量资源。这里的横轴表达逻辑次序，无法从色块宽度直接读出微秒数。若一味增加某个 Decode 算子的通道数，可能压缩其他算子可用的带宽，也可能限制 Prefill 并行读权重，因而需要把两阶段放在同一映射上评估。

### NAND-CIM 与异构存储计算

一枚冷专家的权重平时只占容量，路由命中的那一刻才开始占带宽。若 NAND 只是模型库，命中后需把权重读到计算引擎。Near-NAND 把计算放到闪存附近，能减少经过主机接口的数据，仍须通过阵列读出路径取权重。In-NAND 则让阵列中的存储状态参与运算。判断一款高带宽闪存是否属于 NAND-CIM，要看乘加在哪里发生。

Liang 等人提出的 DIAMoND [[16]](#ref-16) 通过 2.5D 封装集成 In-NAND 和 Near-DRAM 计算，研究固定 NAND 阵列上的掩码映射与基于 In-NAND 的在线专家选择。@fig-nand 只示意这两类计算的位置。左边假设有八个候选专家，其中两个被选中，右边为可频繁更新的工作集提供近 DRAM 计算。专家数量、位置和颜色是教学示例。

![异构存储计算中的专家选择示意，橙色为本次选中的逻辑块，技术依据为 DIAMoND 公开摘要 [[16]](#ref-16)](images/nand.png){.lightbox #fig-nand width=88%}

以 $6144\times2176$ 的单专家矩阵为例，假设固定逻辑块为 $256\times256$。映射需要 $24\times9$ 块，最后一列块只有 128 列有效。对无效通道做掩码，结果就不会混入填充项，但有效位置占比仍只有 $2176/2304=94.44\%$。留空列能否再容纳其他专家，取决于两者能否分别选通、读出和累加。即使所有权重都放得下，在线选择仍有依赖，先得到专家编号，才能决定启动哪些块、收集哪些结果。

换成其他非易失介质也需要数字配套电路。IBM 的 64 核相变存储器（PCM）芯片 [[17]](#ref-17) 把模拟存算核、数字激活函数与片上通信网络集成到一起，验证了 ResNet 和 LSTM。它说明了阵列外逻辑如何支撑完整网络，不能据此推算长上下文 LLM 的性能。

## 大模型映射与异构数据流

同一层中，权重由所有请求共享，KV Cache 却通常属于各自的上下文。进入 MoE 后，连权重也只有一部分能被同一批请求共同使用。映射到芯片之前，需要分别计算这些张量的有效复用次数。

### Prefill 与 Decode 计算映射

令 $M$ 表示**一次调用内**共用同一矩阵的行数，$R$ 表示**两次额外装载之间**的调用次数。一个 Decode 服务可以每次只有一行，却让权重常驻成千上万步。一次很大的 Prefill 也可能因为马上切换模型，只用一次刚装入的权重。

按单次读取、BF16 存储估算，常规路径的算术强度为

$$
\begin{aligned}
I_{\mathrm{base}}&=\frac{2MKN}{2KN+2M(K+N)}\\
&=\frac{M}{1+M/5120}\quad\mathrm{FLOP/B}.
\end{aligned}
$$

上式假定每次都读外存。若已有比例 $h$ 的权重留在片上，且片上供数充足，常规路径的外部流量改为 $D_{\rm all}=(1-h)D_W+D_X+D_Y$。计算量仍是 $F=2MKN$。常规侧在发射后重叠外存读写与计算，近存侧依次执行控制、输入、内部运算和回传，只有内部权重读取与乘加能充分重叠。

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

先把这笔账算到模型一级。设一步用到的矩阵参数并集大小为 $P_a$，其紧密存储量为 $D_a=P_ab/8$。实验从 Backbone 扣除输入 Embedding，对 MoE 再扣除本批未触达的路由专家，剩余部分近似按矩阵计费。若常驻比例 $h$ 在各权重上均匀分布，Batch 为 $B$，理想重叠时每步的时间下界为

$$
\begin{aligned}
t_s&=\frac{(1-h)D_a}{B_s},\quad
t_l=\frac{D_a}{B_{\rm local}},\\
t_c&=\frac{2BP_{\rm row}}{P_{\rm eff}},\\
T_{\rm step}&\ge\max(t_s,t_l,t_c).
\end{aligned}
$$

这里 $P_{\rm row}$ 是单行实际使用的参数量（同样扣除输入查表）。多行可能激活不同的专家，所以计算量用单行参数量乘行数，读取量用全批权重的并集。均匀独立路由时，每层并集的期望专家数为 $256[1-(15/16)^B]$。状态占用计入容量，曲线只估权重路径，未计历史状态访问、注意力运算与通信。

**实验一　从模型容量到单次投影。** 先看容量条，再看两条曲线。第一条改变权重源带宽，第二条改变常驻比例。四种预设改变的是有效供数能力、常驻预算与算力，均为教学假设。Bank PIM 的源带宽指 Bank 内部可用带宽。模型假设常驻空间单独提供，设备内存中仍保留权重原件。若以 $t_*=\max(t_l,t_c)$ 表示片上阶段用时，源带宽的收益边界就是 $(1-h)D_a/t_*$。切到“单投影驻留与复用”可单独复算前面的 BF16 时间模型。

<iframe src="labs/lab.html?memory" title="模型容量、供数带宽与单投影驻留" width="100%" height="1580" style="border:0"></iframe>

[独立操作实验一](labs/lab.html?memory) · [直接进入单投影](labs/lab.html?placement)

默认 4 bit Dense、Batch 1、32K 上下文，常驻预算 1 GB。扣除输入查表后，一步扫描 24.45 GB，其中 23.48 GB 经过 512 GB/s 的源接口，耗时 45.85 ms。把片上带宽从 8 TB/s 减半，当前点几乎不动。只有把源带宽提高到约 7.68 TB/s，或者把常驻预算提高到约 23.59 GB，原来的片上供数能力才会成为限制。打开同设备 N-gram 表，容量立即超限，曲线仍能用来分析供数需求，却已不能作为这台设备的部署方案。

回到单投影视图。默认 $M=1$，常规侧用时约 $96.39\ \mu\mathrm{s}$。近存侧的内部读取需 $23.59\ \mu\mathrm{s}$，计算需 $3.77\ \mu\mathrm{s}$，取两者中较大的一项，加上控制和输入输出，合计 $29.61\ \mu\mathrm{s}$。这就是外部少读 360 MiB 最后只得到 **3.26 倍**投影加速的原因。

把装入间隔设为 4 次，平均每次多付 $23.59\ \mu\mathrm{s}$，加速比降到 1.81。若每次都重装，近存耗时达到 $123.98\ \mu\mathrm{s}$，加速比只剩 0.78。设不含额外装载的近存时间为 $T_0$。当 $T_{\mathrm{base}}>T_0$ 时，要使 $S>1$，严格要求

$$
R>\frac{T_{\mathrm{placement}}}{T_{\mathrm{base}}-T_0}.
$$

单行默认至少复用两次。把常规缓存比例调到 75%，外部读写只需约 23.61 微秒，常规侧凭较低的启动开销反超。这一档需缓存 270 MiB，超过开篇假设的 64 MiB 容量。

恢复默认设置，权重常驻且 $h=0$。第一张曲线有两个值得观察的位置。近存内部读权重与计算等时，即 $2MKN/P_{\mathrm{PIM}}=2KN/BW_{\mathrm{int}}$ 时，$M=6.25$。从第 7 行起计算占主导。到两条路径等速时，常规侧仍受外存限制。消去共同的输入输出时间，近存计算可用的时间 $\Delta T$ 和交点为

$$
\begin{aligned}
\Delta T&=T_{\mathrm{launch}}-T_{\mathrm{ctrl}}+\frac{2KN}{BW_{\mathrm{ext}}},\\
M_*&=\frac{P_{\mathrm{PIM}}\Delta T}{2KN}\approx23.94 .
\end{aligned}
$$

23 行时还有约 1.04 倍，24 行时降到 0.998 倍。提高内部带宽主要抬高曲线左端。提高近存算力或缩短控制时间，才会移动当前的交点。

大 Prefill 有足够多的行，CIM 可以在换块前连续执行 GEMM。小 Batch Decode 更依赖跨调用驻留。若一块权重在两步之间总被覆盖，运行时看到的 $R$ 就是 1，无论同一段对话持续多久。

### KV Cache 与 Attention 数据流

把一层 gated GQA 的投影拆开看。@fig-nm-block 上方蓝色 QKV 和输出投影使用固定权重，绿色 Attention 读取每个请求自己的历史。下方沿两条支路展开 FFN。残差连接使得层输入在后面仍要使用，编译器不能在投影一结束就回收这块 SRAM。

![一层 gated GQA 的计算依赖及两种 FFN 的输入行数](images/block.png){.lightbox #fig-nm-block}

LLMSys-50B 的 64 层按三层 GDN、一层 gated GQA 排列。每个 GQA 层有 32 个 query head 和 4 个 KV head，每个 head 宽 256。一条序列每增加一个 token，每层只追加 $2\times4\times256\times2=4096$ B。同组 8 个查询若共享一次读取，也只需读一份历史。GDN 的递归矩阵和短卷积缓存则保持固定大小。令 $S$ 为可见长度，按参考实现保留四个卷积槽，单序列状态字节数为

$$
\begin{aligned}
D_{\rm GDN}&=64\cdot128^2\cdot4\\
&\quad +12288\cdot4\cdot2,\\
D_{\rm Dense}(S)&=16\cdot4096S\\
&\quad+48D_{\rm GDN}.
\end{aligned}
$$

$S=32768$ 时总计约 2.192 GiB。若每步完整读一遍 GQA 历史，光这 16 层就要读 2 GiB。12 个请求合批已经要读 24 GiB，超过实验一中单份 Dense 矩阵权重的约 24.45 GB。继续增加 Batch，投影按行分摊的权重字节下降，每个请求自己的历史读取量却没有下降。

LLMSys-500B-A40 的 DSA 采用不同的缓存布局。48 层各自保存 512 维潜向量和 64 维旋转位置分量，每四层中的首层另外保存 128 维索引键。按 BF16 计，

$$
\begin{aligned}
D_{\rm MoE}(S)&=2S\cdot48(512+64)\\
&\quad+2S\cdot12\cdot128.
\end{aligned}
$$

每个查询至多选择 2048 个位置做主注意力。同组四层可以重用位置编号，仍需读取各层自己的潜向量。索引层还要对可见历史评分。把上式的 $S$ 换成 2048 会低估容量，把全部历史都当成每层主注意力的必读数据又会高估流量。

**让查询到历史旁边去。** NeuPIMs [[18]](#ref-18) 选择常规 NPU 配合 PIM 的架构。@fig-nm-neupims 左侧把解码块拆成共享权重的矩阵乘和按请求执行的矩阵向量乘，右侧展示直接串行调度留下的空档。后一类运算依赖当前查询，不能提前到本请求的 QKV 投影之前。

![解码块的矩阵形状与异构资源空档，Heo 等，Fig. 1 [[18]](#ref-18)](images/neupims.png){.lightbox #fig-nm-neupims}

顺着 @fig-neu-sys 从请求表往左读，调度器根据请求长度和通道分配组成子批。NPU 的脉动阵列生成 QKV，PIM 利用本地 K 做 $qK^\top$，NPU 向量单元对分数做 Softmax，PIM 再用归一化权重对 V 加权求和。结果回到 NPU 做输出投影和 FFN。这里采用独立 NPU 是该研究的设计选择。

![编译器、NPU、PIM 通道和请求调度器，Heo 等，Fig. 7 [[18]](#ref-18)](images/n-system.png){.lightbox #fig-neu-sys}

即使张量分配正确，PIM 在计算下一个 head 时，上一组分数也要能返回向量单元。@fig-neu-bank 左边只有一个行缓冲，普通读写可能破坏 GEMV 正在使用的行。右边把 MEM 与 PIM 行缓冲分开，让两种请求保留各自的行状态。控制器仍需协调命令、地址总线和 Bank 时序。

![单行缓冲与双行缓冲的访问路径，Heo 等，Fig. 8 [[18]](#ref-18)](images/n-bank.png){.lightbox #fig-neu-bank width=74%}

多个 head 的流水可以填充向量单元的空档，矩阵阵列仍可能闲着。@fig-neu-time 下半部将请求分成浅色和深色两个子批。浅色子批进入注意力阶段时，矩阵阵列开始生成深色子批的 QKV。反过来，浅色子批的输出投影和 FFN 又能覆盖一部分深色注意力时间。

![串行执行与子批交错，斜纹为空闲时间，Heo 等，Fig. 11 [[18]](#ref-18)](images/n-time.png){.lightbox #fig-neu-time width=84%}

交错的代价是每次 GEMM 的 $M$ 变小。如果两个子批各自重新装入权重，多读一遍权重的时间可能大于原先的空档。长短请求混排时，还要按历史读取量平衡子批，简单地把请求数平分并不能保证两边同时结束。

### MoE 专家驻留及动态调度

@fig-nm-block 下半部将同一批 128 行输入分别送入 Dense 和 MoE。LLMSys-500B-A40 每行从 256 个路由专家中选 16 个，另有一个共享专家。设 $M_e$ 是专家 $e$ 收到的行数，无丢弃时总分派量恒为 $16M$。在均匀路由下，

$$
\begin{aligned}
\mathbb E[M_e]&=\sum_{i=1}^M\Pr(e\text{ 被第 }i\text{ 行选中})\\
&=M\frac{16}{256}=\frac{M}{16} .
\end{aligned}
$$

共享专家得到 128 行，路由专家平均得到 8 行。若各行独立选择，指定专家空闲的概率为 $(15/16)^M$。单行时有 240 个专家空闲，其余各算一行。时间模型要代入实际行数。

把实验一的单投影视图切到单专家，$K=6144,N=2176$，权重为 25.5 MiB。取 $M=8$，在默认带宽、算力、无缓存且常驻时，常规侧与近存侧分别耗时 8.717952 和 8.172375 微秒。留给额外归约的预算只有

$$
T_{\rm base}-T_{\rm PIM}\big|_{T_{\rm reduce}=0}
\approx 0.546\ \mu\mathrm{s}.
$$

归约从 0.50 增至 0.55 微秒，加速比从 1.0053 降到 0.9995。整层还要等最晚返回的专家。

**一个专家放在哪里？** 包含 Gate、Up 和 Down 的完整专家有 $3\times6144\times2176=40{,}108{,}032$ 个参数，INT8 占 38.25 MiB。单层 256 个路由专家共占 9.5625 GiB，另有一个共享专家。单行只访问 16 个路由专家，若这 16 个都未命中，仍要读 612 MiB。若下一批恰好命中相同专家，可以让热专家留在片上，冷专家从更大容量的存储层按块调入。

对于 128 行独立均匀路由，虽然每个专家平均只算 8 行，却有约 $256[1-(15/16)^{128}]\approx255.93$ 个专家至少被访问一次。以单行激活参数量估计整批读取会漏掉大部分专家，以 128 倍单行激活量估计又会重复收费。下面的代码直接从路由结果统计行数和未命中的权重，比较两组有相同平均行数的极端情况。

~~~python
from collections import Counter

def dispatch(routes, resident):
    rows = Counter(e for group in routes for e in group)
    misses = rows.keys() - resident
    return len(rows), max(rows.values()), len(misses) * 3 * 6144 * 2176

cache = set(range(16))
uniform = [[(16*i+j) % 256 for j in range(16)] for i in range(128)]
hot = [list(range(16)) for _ in range(128)]
assert dispatch(uniform, cache) == (256, 8, 240 * 40108032)
assert dispatch(hot, cache) == (16, 128, 0)
~~~

后一批没有冷装载，却让 16 个专家各算 128 行。若这些专家都在同一芯片上，其余芯片就只能等待。专家并行可复制热专家或把大专家沿矩阵维切分，前者占额外空间，后者增加归约。缓存与副本应按层和时间窗口更新，既看访问频率，也看本轮最晚完成的设备。

若每行有比例 $\rho$ 的路由目标在远端，Dispatch 和 Combine 各传一个 BF16 隐向量，不做同目的设备的合并，则两程有效载荷约为 $2\rho M\cdot16\cdot6144\cdot2$ B。$M=128,\rho=0.75$ 时是 36 MiB。若同一 token 的多个专家在同一远端，发送端可以合并输入，远端也可以先加权合并再回传。节省了链路字节，却更依赖专家放置和本地缓冲。

### 多模态、视频、语音与世界模型

**视觉编码。** ViT [[19]](#ref-19) 将图像切分为 patch。$224\times224$ 的图像按 $16\times16$ 切分，忽略额外 token 后，一幅图就有 196 行可共享投影权重。若分辨率在两个方向上各翻倍，输入变为 784 行。矩阵引擎更容易填满，完整注意力的配对数却增至 16 倍。是否分窗，会改变中间状态的峰值和可用的复用窗口。

**视频与扩散。** 将 DiT [[20]](#ref-20) 的空间分块扩展到视频，假设合并 8 个时间位置，一次投影可得到 $8\times196=1568$ 行。假设每行隐藏宽度 6144，单份 BF16 输入就占 18.375 MiB。若再展开到 30720 维，单个分支要 91.875 MiB。64 MiB SRAM 已放不下这份中间结果，编译器需要分块消费。多步去噪之间有依赖，若权重能跨步保留，增加的是 $R$，单步的 $M$ 仍是 1568。

**流式语音与世界模型。** 假设每 20 ms 才到达一段新语音，等四段一起投影会让第一段多等 60 ms。即使批处理把计算从 10 ms 压到 4 ms，也无法补偿这段等待。世界模型在一次观测后可以并行预测多个候选动作的后果，下一次真实观测仍要等传感器和执行器。共享的模型权重适合持续驻留，分叉后的预测状态则要按候选轨迹分别分配。设计时应从响应期限中先扣掉采集、排队和动作下发的时间，再分配每次状态更新的带宽。

## 软硬件协同与系统性能

模型图只规定哪些结果必须先算出来，并没有规定它们在哪一块 SRAM 相遇。编译器要选定切分、布局与融合范围，运行时要等数据和执行资源同时就绪。最终决定延迟的是这两类约束共同形成的时间线。

### 编译器、运行时与算子融合

后摩大道 M30 TCIM [[21]](#ref-21) 基于 MLIR，用专用中间表示描述计算图。以 Gate 和 Up 为例，在图级可以识别两条分支共用输入，在算子级可以让两者沿同一输出维切块，到生成指令时才需要落实每块的地址、DMA 步长和等待条件。每向下一层，原本只表示数学依赖的边就多了一项物理约束。

在后摩软件平台 [[22]](#ref-22) 中，@fig-stack 中央的 PostMo-Compiler 接收量化后的 HMONNX，做图优化、算子优化和代码生成。PostMo-Runtime 加载生成的二进制模型，管理内存分配、输入搬运、任务启动和完成同步。右侧的量化、性能评测与设备管理工具为下一轮调整提供依据。

![后摩软件平台的编译、运行与工具链，平台概览图 1 [[22]](#ref-22)](images/stack.png){.lightbox #fig-stack}

模型部署到多颗芯片时，编译结果还得包含通信。@fig-aviator 从上方输入模型定义、生成配置与分布式配置，经模型工厂进入下方的工具、执行和优化组件。Corsair 的 Aviator [[8]](#ref-8) 将拓扑相关的集合通信嵌入执行图，设备可以在依赖满足时发起通信，省去每次等待主机介入的开销。

![Aviator 接收模型与分布式配置，Bhoja，第 23 页 [[8]](#ref-8)](images/corsair-23.png){.lightbox #fig-aviator}

例如，沿 $K$ 切开的投影在每颗 Chiplet 上留下大小为 $T$ 的部分和。@fig-collective 先在四颗 Chiplet 间通过 D2D 做 Reduce-Scatter，每颗只保留归约后的四分之一。再让四个封装中位置相同的 Chiplet 通过 PCIe 做第二层 Reduce-Scatter，块大小降到 $T/16$。随后反向做两层 AllGather。图中的 $T/4$ 和 $T/16$ 对应一次分片交换的粒度，累计通信量还要乘上实际发送次数。

![四封装分层归约与收集，Bhoja，第 32 页 [[8]](#ref-8)](images/corsair-32.png){.lightbox #fig-collective}

**SwiGLU 的融合边界。** 顺着 @fig-nm-block 两条分支，令 $U=XW_u$、$G=XW_g$，则

$$
Y_{\rm FFN}=(\operatorname{SiLU}(G)\odot U)W_d .
$$

沿每个分支的输出通道切块，记第 $j$ 块为 $U_j,G_j$，Down 权重按相同边界分行。展开后得到

$$
Y_{\rm FFN}=\sum_j(\operatorname{SiLU}(G_j)\odot U_j)W_{d,j}.
$$

这条等式给出了一种节省空间的执行顺序。每得到一对同编号的块，向量单元就能算门控乘积，立刻交给 Down 累加。只需保留当前块对和窄输出的部分和。若 Gate 按列切而 Up 按行切，两者必须先重新分布或归约，融合就可能需要额外通信。

假定输入和最终结果都在主机，权重已就位。只迁移 Up，发 12 KiB、收 60 KiB。把 Gate 一起迁走，两支共用一份输入，若 SiLU 和逐元素乘法仍在主机，就得收两份 60 KiB，合计反而升到 132 KiB。迁移完整 FFN 时，两份宽向量都在本地消耗，只需 12 KiB 进、12 KiB 出。这要求存储侧也能执行激活、逐元素乘法和 Down，并为两支的汇合保留缓冲。实验二的“迁移边界”把这三种路径标在同一张计算图中。另一个控制项“融合”统计的是设备内部是否写回宽向量。若三个 BF16 中间张量 $U,G,\operatorname{SiLU}(G)\odot U$ 各写一次、读一次，融合每行可少传 $3\times2\times30720\times2=360$ KiB。这笔流量与主机接口的 72、132、24 KiB 分属不同位置。

### 存算芯片设计空间探索

如果将一个 Macro 的存储深度加倍，减少了换块次数，却可能增加单次访问延迟、布线面积和功耗。在固定芯片面积内，还可能因此少放几个并行 Core。AccelCIM [[23]](#ref-23) 将 Macro 组织、阵列数据流与权重更新重叠放在同一搜索空间，用周期级模拟评估执行时间，并用布局布线后的功耗和面积约束候选设计。

先看部分和放在哪里。权重驻留（WS）让连续输入共享同一组权重，部分和需要沿归约方向移动。输出驻留（OS）让同一位置不断累加，权重更新更频繁。广播可以同时启动多个 Macro，却可能使它们同拍请求同一个归约端口。脉动传递错开局部结果到达的时间，代价是填充和排空流水线。能重叠更新的 OL 设计还要为读写并发付出面积，短任务可能根本填不满流水。

![不同 LLM 负载下的最优设计点，Xue 等，AccelCIM 表 3 [[23]](#ref-23)](images/a-optima.png){.lightbox #fig-optima}

@fig-optima 将输入长度、Core 数、数据流和最终指标并排列出。论文第 4.4 节限制总计算能力不超过 20 TOPS，以 $T^2 P_{\rm power} A$ 比较延迟、功耗和面积，$T$ 取 Prefill 的首 token 时间。8192 长度下，Qwen3-0.6B、Llama-3-8B 和 70B 分别选用 1、4、8 个 Core，均采用 OS-Systolic-OL。GPT-3 175B 在 2048 和 131072 长度下分别用 16 和 64 个 Core，两个设计点都选了不重叠更新的 WS-Systolic-NOL。扩大到几十个 Core 时，每核附加的缓冲与控制代价也被复制了几十次。

因此，给服务芯片选设计点还要再做一次筛选。先用完整权重、状态和运行时空间淘汰装不下的配置，再对余下配置分别扫描 $M$、$R$ 和上下文长度。若时间主要耗在外存，继续增加 Macro 并行度只会增加闲置资源。若时间耗在归约，优先试局部合并和不同的切分维度。论文的首 token 目标不能直接给出逐 token 生成时的最优解。

### 大模型端到端性能与能效分析

对每个算子，先把计算量 $F$、指定接口字节 $D$ 和跨芯有效载荷 $V$ 转换为时间。$P_{\rm eff}$ 和 $BW_{\rm eff}$ 都取该形状下的有效值，$\alpha$ 是一轮通信的启动时间。

$$
\begin{aligned}
T_{\rm compute}&=\frac{F}{P_{\rm eff}},\\
T_{\rm memory}&=\frac{D}{BW_{\rm eff}},\\
T_{\rm comm}&\simeq\alpha+\frac{V}{BW_{\rm link}} .
\end{aligned}
$$

若计算与搬运充分重叠，可以取两者较大值。若两次传输争用同一条总线，就要排队。设 $a_r$ 为资源 $r$ 下一次可用的时间，$f_j$ 为前驱完成时间，$t_i$ 是任务占用资源的时长。每次选择一个就绪任务，按以下规则更新结束时间及资源状态，

$$
\begin{aligned}
s_i&=\max\left(a_{r(i)},\max_{j\in{\rm pred}(i)} f_j\right),\\
f_i&=s_i+t_i,\quad a_{r(i)}\leftarrow f_i .
\end{aligned}
$$

**实验二　一个 Transformer Block 怎样占用不同引擎。** 为了只改变 FFN，保留 gated GQA 和两条残差，切换 30720 维 Dense 与 256 选 16 加共享专家的 MoE。再把这个块重复 $L$ 次。这里的 MoE 仍用 GQA，便于控制变量，完整参考模型的 GDN、DSA 与 N-gram 容量由实验一处理。下表列出仿真的教学参数，所有吞吐率均按一次乘加计两次操作折算。

| 资源 | 单芯有效算力 | 有效带宽 | 负责的操作 |
|:---|---:|---:|:---|
| AI | 100 TOPS | 1 TB/s | 单引擎基线，或保留 Attention |
| CIM | 200 TOPS | 1 TB/s | 固定权重投影、Router 与专家矩阵 |
| VPU | 10 TOPS | 1 TB/s | 归一化、旋转、门控、残差与合并 |
| PIM | 25 TOPS | 2 TB/s | 可选的整段 Attention 等效资源 |

例如，Q、K、V 和输出门的合并投影宽度为 $2(32+4)\times256=18432$。输入 $M$ 行时，矩阵乘计 $2M\times6144\times18432$ 次操作，读取 $6144\times18432$ B 权重，输入输出合计 $2M(6144+18432)$ B。展开时间线下的第一层明细，可以对照这个投影的时长。

每组算子收取 1 微秒启动时间，内部取计算与搬运时间的较大值。权重按 INT8，激活和 KV 按 BF16。不同引擎假定有独立带宽，PIM 时间包含等效 Softmax 成本，未逐条模拟 NeuPIMs 的往返命令。Prefill 计 $BS(S+1)/2$ 个因果位置对，假定 KV 分块充分复用，只从所计接口读一遍。Decode 计 $BS$ 对，另追加每请求一行 KV。

子批按请求平分，各自读一次所需权重。轮转路由每行连续分派 16 个不同专家，热点路由固定其中 4 个，其余 12 个轮转。缓存命中率用于折算本次触达的路由权重中免装载的比例。张量并行假设计算和本地带宽理想均分，仅在输出投影和 Down 之后做环形 AllReduce。$p$ 颗芯片归约大小为 $D_y$ 的张量，每芯发送 $2(p-1)D_y/p$ 字节，另计 $2(p-1)$ 轮、每轮 0.5 微秒的启动时间。没有模拟专家并行的跨设备 Dispatch、存储容量限制和负载不均的额外排队。

<iframe src="labs/lab.html?block" title="Transformer 算子映射、子批交错、多芯通信与能效" width="100%" height="2200" style="border:0"></iframe>

[独立操作实验二](labs/lab.html?block)

默认 16 层、8 个请求、4096 个可见位置。整批 Decode 一步读 11.68 GB 权重，耗时 12.99 ms。打开子批交错，时间线上蓝绿两色开始重叠，权重读取却翻倍到 23.35 GB，耗时增至 23.50 ms。把时序切到 Prefill，同样的交错反而把耗时从 5.36 秒降到 3.89 秒。输入行数足够多时，矩阵计算可以覆盖更多读取开销，阶段之间可填补的空档也更长。

恢复整批，把芯片数调到 4，单向链路取 64 GB/s。每芯每步累计发送 4.5 MiB，Decode 降到 3.56 ms，加速约 3.65 倍，并行效率约 91%。将带宽降到 4 GB/s，Decode 增至 4.67 ms，Prefill 则需 6.17 秒，已经慢于单芯。两次归约的张量都包含 $M$ 行，长提示词会把链路传输时间一起放大。

**从时间线到服务指标。** 若请求在 $t_0$ 到达，第 $i$ 个输出在 $t_i$ 返回，共生成 $n>1$ 个 token。再以 $T_p$ 表示 $p$ 颗芯片完成同一任务的时间，首 token 延迟、后续 token 平均间隔和并行效率分别为

$$
\begin{aligned}
{\rm TTFT}&=t_1-t_0,\\
{\rm TPOT}&=\frac{t_n-t_1}{n-1},\\
\eta_p&=\frac{T_1}{pT_p}.
\end{aligned}
$$

实验用重复块的 Prefill 时间和稳态一步时间近似前两项，省去了排队、输入查表、LM Head、采样和网络。固定 Batch 且每轮每请求生成一个 token，稳态吞吐 $Q=B/T_{\rm step}$。若平均功率为 $\bar P$，每焦耳产出 $Q/\bar P$ 个 token。默认教学功耗为固定 40 W 加每芯 100 W，单芯约 616 token/s、4.40 token/J。若每小时租金为 $c$ 美元，单位费用可生成 $3600Q/c$ 个 token。购置成本口径的每美元吞吐则为 $Q/C_{\rm purchase}$，两者的时间单位不同。

按一次调用统计，设两次编程之间同一份权重被使用 $R$ 次。把输入驱动、阵列求值、读出、数字累加、互联和其余存储访问分别计费，模拟路径每次调用的平均能量为

$$
\begin{aligned}
E_{\mathrm{CIM}}={}&E_{\mathrm{input}}+E_{\mathrm{array}}+E_{\mathrm{ADC}}\\
&+E_{\mathrm{acc}}+E_{\mathrm{NoC}}\\
&+E_{\mathrm{memory}}+\frac{E_{\mathrm{program}}}{R}.
\end{aligned}
$$

数字路径相应计入逻辑判决、移位和加法树。将前六项之和记为 $E_0$。若常规路径的能量 $E_{\mathrm{base}}>E_0$，节能要求 $R>E_{\mathrm{program}}/(E_{\mathrm{base}}-E_0)$。若前六项已耗尽预算，再多复用也无法节能。

如果投影只占原系统能量的 40%，即使把投影能量降到原来的四分之一，其他部分完全不变，整个系统也仍耗费 $0.6+0.4/4=0.7$ 倍能量。在相同输出数量下，系统能效提高到约 1.43 倍。若把节省下来的能量又花在重新编程上，增益还会继续缩小。

工程验证时，先固定模型精度、输入输出长度分布和服务并发，再收集三组相互校验的数据。按 Tile 对齐 DMA 与矩阵指令，检查权重是否按计划复用。把内存控制器和链路计数器的字节数与分块公式对照，定位重复装载、填充或溢出。最后在相同的时间窗统计完成的 token 和整机能量，连同首 token 和逐 token 的尾延迟一起报告。宏级 TOPS/W、论文模拟值、厂商峰值与这个整机结果各有不同的计量边界。

## 总结与思考

64 MiB SRAM 可以分块完成 360 MiB 的投影，却不能让整份权重留到下一步。若 128 行输入已经就绪，最直接的安排是让它们在每块被覆盖前全部用完。若必须等下一次 Decode 才有输入，就要决定哪些块值得常驻，哪些可以预取，哪些留在大容量存储旁计算。最后还要看结果在哪里汇合。一次多余的宽向量回传，或一次为填满流水线而重复的权重装载，都可能抵消阵列省下的时间。

## 参考与引用

1. []{#ref-1}**技术文章** Sandisk，[Scaling the Memory Wall: Behind Sandisk’s High Bandwidth Flash for AI Inferencing](https://www.sandisk.com/company/newsroom/blogs/2025/scaling-beyond-the-wall-inside-sandisks-high-bandwidth-flash-for-ai)，2025
2. []{#ref-2}**产品资料** 后摩智能，[后摩漫界®M30](https://www.houmoai.com/55/ProductType.html)
3. []{#ref-3}**开发者文档** 后摩智能，[简介](https://developer.houmoai.com/hmdoc/m30/software-manual/latest/performance-evaluation-and-optimization/profiler_tool_guide/profiler/intro.html)，M30 Profiler 性能调试工具用户指南 2.6.0
4. []{#ref-4}**芯片手册** 后摩智能，[1. 概述](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/intro/index.html)，M50 芯片产品简介 1.0.0
5. []{#ref-5}**开发者文档** 后摩智能，[硬件特性](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/2_func/hardware.html)，PostMo-Runtime 运行时用户指南 1.6.0
6. []{#ref-6}**厂商公告** 后摩智能，[后摩智能全系产品亮相中移合作伙伴大会，融入链长生态释放终端AI潜能](https://www.houmoai.com/1/41/NewsDetails.html)，2025
7. []{#ref-7}**芯片手册** 后摩智能，[2. 功能介绍](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/latest/chip-manuals/M50_chip_introduction/functions/index.html)，M50 芯片产品简介 1.0.0
8. []{#ref-8}**会议报告** Sudeep Bhoja，[CORSAIR: An In-Memory Computing Chiplet Architecture for Inference-Time Compute Acceleration](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf)，Hot Chips 2025
9. []{#ref-9}**产品手册** 后摩智能，[1. 产品介绍](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-duo-m.2/LQ50_DUO_M.2_product_introduction/intro/index.html)，LQ50 Duo M.2 卡产品简介 1.0.6
10. []{#ref-10}**论文** Juan Gómez-Luna 等，[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814v7)，2022，arXiv:2105.03814v7
11. []{#ref-11}**技术文章** Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)
12. []{#ref-12}**会议论文** Young-Cheon Kwon 等，[25.4 A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021
13. []{#ref-13}**模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)
14. []{#ref-14}**技术资料** 后摩智能，[核心技术](https://www.houmoai.com/Technology.html)
15. []{#ref-15}**会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025
16. []{#ref-16}**会议论文** Ling Liang 等，[DIAMoND: Dynamic Inference for Adaptive Edge MOE with Heterogeneous In-NAND and Near-DRAM Compute Architecture](https://doi.org/10.1109/ISCA66397.2026.00078)，ISCA 2026
17. []{#ref-17}**期刊论文** Manuel Le Gallo 等，[A 64-core mixed-signal in-memory compute chip based on phase-change memory for deep neural network inference](https://research.ibm.com/publications/a-64-core-mixed-signal-in-memory-compute-chip-based-on-phase-change-memory-for-deep-neural-network-inference)，Nature Electronics，2023
18. []{#ref-18}**会议论文** Guseul Heo 等，[NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing](https://arxiv.org/abs/2403.00579v3)，ASPLOS 2024，arXiv:2403.00579v3
19. []{#ref-19}**会议论文** Alexey Dosovitskiy 等，[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)，ICLR 2021，arXiv:2010.11929
20. []{#ref-20}**会议论文** William Peebles、Saining Xie，[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)，ICCV 2023，arXiv:2212.09748
21. []{#ref-21}**开发者文档** 后摩智能，[2. 概述](https://developer.houmoai.com/hmdoc/m30/software-manual/latest/model-build-and-inference/tcim_user_guide/1_intro/index.html)，M30 TCIM 用户手册 2.6.0
22. []{#ref-22}**开发者文档** 后摩智能，[后摩软件平台概览](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/rjptgl/latest/software_stack_architecture/index.html)，1.6.0
23. []{#ref-23}**会议论文** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/pdf/2604.17692v1)，DAC 2026，arXiv:2604.17692v1
