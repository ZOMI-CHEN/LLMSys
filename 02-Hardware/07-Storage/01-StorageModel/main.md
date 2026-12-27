<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.1 存储介质与存储分层

模型已经全部装进显存，为什么 GPU 还会等数据？

以神经网络中最常见的矩阵乘为例。算完输出矩阵左上角的第一个数，紧接着算它右边的数，右矩阵换了一列，左矩阵用的却还是刚才那一行。如果每次都从 HBM 重新读这一行，计算阵列越大，越容易把时间花在等数据上。把这一行留在片上，多算几列，就能让同一次片外读取支持更多次乘加。

把整层权重都留在片上当然更方便，芯片却很难腾出这么大的空间。第七章讨论的 AI 存储系统，正是从这个矛盾出发。**容量决定哪些数据能留下，复用的机会决定哪些数据值得留下。**

本节沿着权重从 SSD 到计算阵列的路径，先看 SRAM、DRAM 和 NAND Flash 为什么要分层配合，再看控制器如何把一次读取分派到不同通道。通过整表加载和随机查表两个实验，我们会看到，有时需要让接口每秒多传一些数据，有时则需要让请求更早出发。最后再把这两种情况放回云端训练、云端推理、边缘 dNPU 和端侧 SoC，分析数据在哪里等待、等待又如何影响计算。

## AI 存储分层架构

假设一台推理服务器重启了。断电前留在 GPU 上的权重已经丢失，服务得从持久存储重新加载模型。加载完毕后，只要有足够的显存，后续请求就可以共用这份权重。执行到某一层时，每个计算簇又只需处理分给它的那一小块。**从一次重启、一次请求到一次乘加，数据被反复使用的时间尺度变了，值得保留的副本也随之改变。**

### 存储层级与硬件组织

把整份模型放进片上 SRAM，绝大多数芯片都没有足够的面积。只在 SSD 上保留一份，又会让每次推理都付出重新加载的代价。@fig-sm-tiers 把这两个极端之间的选择画成了六层。左侧向上的箭头表示更低的访问延迟、更高的本地带宽和单位容量成本，向下则指向更大的可用容量。

![AI 存储层次与典型用途。各层表示数据可能驻留的位置，箭头表示一般趋势，实际访问可以跨层](images/tiers.png){#fig-sm-tiers .lightbox width=100%}

顺着右侧的用途栏（Typical role）从下往上读。底层的共享存储保存数据集和训练状态（Dataset / Checkpoint），本地 NVMe SSD 可以缓存一份副本（Local cache）。启动时，主机侧的 DDR 或 LPDDR 可以暂存数据（Staging），显存用来容纳正在计算的张量（Active tensors）。到了顶部，同一块权重在 SRAM 里反复使用（Reuse），寄存器只需留住当前指令的操作数（Operands）。

这些是数据可能停留的位置。服务器若能从本地 SSD 直接读到模型，就不用再去访问共享存储。要看清哪些路段可以省去，可以从 @fig-sm-hierarchy 底部的两条支路出发，沿箭头追踪一次加载。

![独立加速器服务器的典型读取路径。紫色虚线表示 Host Memory 到 HBM 的逻辑复制，实际传输经过 host 接口](images/hierarchy.png){#fig-sm-hierarchy .lightbox width=100%}

- **先找到权重。** 从虚线框外的共享存储（Shared Storage）出发，数据经网络进入网卡（NIC / DPU），再沿灰线到达 CPU 一侧。若本地已有副本，从左下方的 Local NVMe SSD 出发即可。两条支路都能借助 CPU 一侧的内存控制器（Memory Controller），把权重暂存在右边的 DDR 或 LPDDR 中。
- **再跨过设备边界。** 紫色虚线（DMA via host link）标出了从 Host Memory 到 HBM 的复制。图中真正跨入加速器板卡（Accelerator PCB）的接口在左边，标为 PCIe / C2C。进入封装（Accelerator Package）后，数据才写入右侧紫色的 HBM 堆栈。
- **最后取出当前分块。** 顺着 HBM 左侧的紫色实线，读出的数据经 HBM Controller 进入计算芯片（Compute Die）内的 L2 Cache / NoC。再沿绿色箭头向上，经过寄存器或片上缓冲区（Register File / SRAM Buffer），最终送到乘加阵列（Tensor Core / MAC Array）。

把封装边界放回实物上看。@fig-sm-gb 上方两条绿色引线分别指向一颗 Blackwell Ultra GPU，中间的引线指向 Grace CPU，底部的两条则指向网卡（ConnectX-8 SuperNICs）。刚才图中的加速器、主机处理器和网络入口，在这里装到了同一块模组上。

![Grace Blackwell Ultra Superchip 上的 GPU、Grace CPU 和网卡。NVIDIA，原图 7 [[1]](#ref-1)](images/gb300.webp){#fig-sm-gb .lightbox width=100%}

照片里两颗 GPU 紧挨着，容易让人误以为它们共用一套显存。再看 [Blackwell Ultra 的芯片布局](images/blackwell.webp) [[1]](#ref-1)，每颗 GPU 的 L2 Cache 都通过自己芯片边缘的控制器访问本地 HBM。若权重在 Grace 管理的 LPDDR5X 中，读请求还得越过 GPU 与 CPU 之间的互联。模组照片给出了相对位置，访问路径要结合控制器的归属来判断。

### AI 存储对象与访问特征

显存装不下整个模型时，优先考虑移走那些占用空间很大、每次计算却只读一小部分的数据。@fig-sm-access 用四组方格表示一次 Decode 中不同的访问范围。读图时，先看深色区域占了多大一部分，再看下一步计算会不会继续用到同一批数据。

![一次 Decode 中的四种访问模式。(a) Dense 权重分块，(b) MoE 专家选择，(c) N-gram 分散选行，(d) KV Cache 追加。方格表示逻辑分块，面积不代表实际容量](images/access.png){#fig-sm-access .lightbox width=100%}

在 (a) 中，权重块（weight tile）全部涂蓝，Dense 层会用到整块权重。将多个输入合成一批，可以让它们共享一次装入的权重（batch reuse）。再看 (b)，浅紫色格子对应未被本次路由选中的专家，深紫色格子代表本次选中的路由专家（routed experts）。随着批内请求增加，top-k routing 选中的专家并集可能扩大，原先不用读取的权重也要调入。

转到 (c)，每一列代表一张表（4 tables），四个绿色格子落在不同高度，表示从各表取出的行号不同。把四行汇集起来（gather rows）之后才能继续计算，最后一行何时到达就很关键。(d) 从左到右表示从历史到当前（past → new）。每步只往右端追加一列深橙色的 K、V，但全注意力还要读回左侧浅色的历史。只数新增的一列，会低估后续每一步的读取量。

权重可以长期保留，中间结果则要在最后一次使用后尽快释放。@fig-sm-streams 中每一行都从左向右读。先找产生数据的模块，再沿箭头找到最后使用它的模块，就能判断原来的缓冲区什么时候可以覆盖。

![从输入到下一次使用的数据依赖。(a) 视频特征分块，(b) Diffusion 去噪，(c) 世界模型的状态递推，(d) VLA 的帧缓冲区交接](images/streams.png){#fig-sm-streams .lightbox width=100%}

- **(a) 视频生成。** 左侧叠放的平面表示时间、高度和宽度（T × H × W）。从这三个维度切出一块放进 Tile buffer，就可以先计算右侧的 Activation。若下一块也依赖当前块的边界，边界数据还得留下或重新读取。
- **(b) Diffusion。** 去噪器（Denoiser）同时读左边的 Latent t 和上方的权重（Weights）。右边输出的 Latent t − 1 会成为下一步的输入。权重跨步复用，Latent 则逐步更新。
- **(c) 世界模型。** 当前状态（State t）和动作（Action）一起送入预测模块（Predict）。从同一起点试两种动作，可以共用左侧状态，右侧两份预测结果（State t + 1）却要分别保存。
- **(d) VLA。** 相机和图像处理器（Camera / ISP）把帧写入 LPDDR 中的环形缓冲区（ring buffer）。右侧的视觉与策略模型（Vision → Policy）必须在写指针绕回之前读完仍需使用的数据。

### 存储特性与控制器

以相机帧为例。让相机和视觉编码器交替使用两个缓冲区，前者就能在后者处理上一帧时写入下一帧。代价是两帧要同时占用内存。若编码器长期跟不上相机，多加一个缓冲区也只能推迟溢出的时刻。**容量可以吸收短时波动，持续供需之间的差额最终还得靠提高处理速率或减少数据量来消除。**

选用哪种存储，还取决于数据丢失的后果。丢一帧图像可以等下一帧，丢失训练状态却可能要重算很多步。SRAM 和 DRAM 断电后会丢失内容，NAND Flash 可以在断电后保留数据。下表把三类介质和常用的硬件实现放在一起比较。DDR、LPDDR、GDDR 和 HBM 都以 DRAM 为基础，SSD 则把 NAND、控制器与固件组合成存储设备。

::: {.table-responsive}

| 介质或设备 | 访问特征与典型用途 | 主要功耗来源与约束 |
|:--|:--|:--|
| SRAM | 低延迟、多 Bank 并行，复用片上分块 | 译码、读写与漏电，容量受芯片面积限制 |
| DDR | 用多通道和 DIMM 扩展 Host Memory | 开关行、刷新和 I/O，受插槽和通道负载限制 |
| LPDDR | 紧凑、低功耗，适合共享内存或模组本地存储 | 阵列、I/O 与功耗状态切换，多单元共用带宽 |
| GDDR | 每 Pin 速率高，适合板载显存 | 高速 PHY 与阵列，受布线和供电限制 |
| HBM | 封装内超宽接口，适合高吞吐计算 | 阵列、TSV、Base Die 与 PHY，受封装和散热限制 |
| NAND Flash | 高密度、非易失，适合长期保存模型和样本 | 页读写与块擦除，受编程延迟和擦写寿命限制 |
| NVMe SSD | 多通道并行访问 NAND，按逻辑块持久化 | 控制器、纠错、介质访问与后台回收 |

:::

**容量、带宽和延迟。** 容量按每个物理内存域的峰值占用核算。已释放的区域可以复用，双缓冲需要同时留出两份空间。在 $T$ 秒内向算子交付 $D$ Byte 有效数据，平均有效带宽为 $B_{\rm eff}=D/T$。对齐填充和未使用的数据占用接口，却不计入 $D$。即使平均带宽达到要求，最后一个必需分块晚到也会让算子等待。

在 @fig-sm-scale (a) 中，向右看容量（Capacity），向上看带宽（Bandwidth），两轴每跨一个主刻度都相差 10 倍。左上角的 WSE-3 [[2]](#ref-2) 只有 44 GB SRAM，却汇总了整片晶圆的并行端口。右下角的 9550 PRO 能保存 15,360 GB，标出的 14 GB/s 则是一块 SSD 的顺序读上限。中间的 DRAM 各点取本地内存接口峰值，例如绿色的 EPYC 9654 [[3]](#ref-3) 按单颗 CPU 的 12 条通道各配一条 64 GB DDR5-4800 估算。这些点可以帮助判断量级，不能当作同一负载下的性能排名。

![(a) 容量与带宽量级，圆点半径随容量的对数增大。(b) 有效带宽，(c) 访问延迟，(d) 相对功耗 [[4]](#ref-4) [[5]](#ref-5) [[6]](#ref-6)](images/scale.png){#fig-sm-scale .lightbox width=100%}

右侧每对横条只改变一组条件。三组横条分别使用 GB/s、周期和相对功率，长度只能在同组内比较。

- **(b) GB200 · Triad。** Graddon 等 [[4]](#ref-4) 用GB200 上的同一颗 GPU 处理相同规模的数据。绿色的本地显存（Local HBM）有效带宽中位数为 3963 GB/s，蓝色的主机映射内存（Host mapped）只有 304 GB/s。后者多走了一段 CPU 与 GPU 之间的互联。
- **(c) H100 · DRAM access。** Liu 等 [[5]](#ref-5) 测得经本地和远端 L2 节点（Local / Remote L2 node）访问 DRAM 的延迟分布分别集中在约 554 和 728 个周期。这里的两个节点都在同一颗 H100 上，蓝条更长意味着等待更久。
- **(d) 128 GB 模组功耗（module power）。** Micron [[6]](#ref-6) 固定总容量 128 GB 和总位宽 128 bit，以两条 RDIMM 的功耗为 1，一条 SOCAMM2 约为 0.33。这个比例只适用于该配置。

**功率与单位传输能耗。** 功率以 W 计，表示每秒消耗的能量。单位数据能耗以 pJ/bit 等单位表示，数值越低，传输同样多的数据越省能。比较时应在同一时间窗口、同一硬件范围内，用平均功率除以实际交付的有效 bit 速率。HBM 的短连线有助于降低每 bit 的传输能耗，但大量数据线同时工作时，总功率仍可能高于 LPDDR。

若只估算搬移数据产生的动态能耗，记路径段 $i$ 实际传输量为 $D_i$ Byte，每 Byte 的动态能耗为 $e_i$，则 $E_{\rm memory}=\sum_i D_i e_i$。SRAM 复用和共享缓冲区可以减少 $D_i$，缩短连线或降低 I/O 摆幅有助于降低 $e_i$。估算整机能耗时还要考虑运行时间、刷新和漏电。容量、利用率与温度都会影响结果。

**控制器如何决定先处理哪次读取？** 两个读取请求同时到达，若各有独立的端口，就有机会并行完成。若共用一个端口，或者必须先改变存储阵列的状态，其中一个请求就得等。@fig-sm-controllers 中三条路径的中间部分，正是硬件决定先服务哪个请求的地方。

![(a) SRAM 片上控制逻辑，(b) DRAM 内存控制器，(c) SSD 存储控制器。箭头表示读请求的处理顺序，省略数据回传。参考 OpenRAM、AMD DDR 与 HBM 控制器 IP、Microchip Flashtec [[7]](#ref-7) [[8]](#ref-8) [[9]](#ref-9) [[10]](#ref-10)](images/controllers.png){#fig-sm-controllers .lightbox width=100%}

- **(a) SRAM 片上控制逻辑。** 端口请求（Port request）先交给 Bank 仲裁器（Bank arbiter）。若两个请求争用同一单端口 Bank，仲裁器只能放行一个。行列译码电路（Row / column decode）再从 SRAM array 中选出目标字。
- **(b) DRAM 内存控制器。** 地址映射（Address map）确定通道、Bank 和行列。调度器（Scheduler）从请求队列（Request queue）中选择可执行的操作，经 PHY 发出激活、读取或预充电命令（ACT、RD、PRE）。若后到的请求恰好能读当前打开的行，先处理它就能少换一次行。AMD 的 HBM 控制器 [[9]](#ref-9) 支持这样的重排。
- **(c) SSD 存储控制器。** 控制器从 NVMe queues 取出命令。闪存转换层 FTL 先把逻辑块地址映射到物理页（LBA → page），通道调度器（Channel scheduler）才知道哪些 NAND Die 可以并行读取。读出的数据经纠错后由 DMA 送回。图中只画了从左到右的请求路径。

沿数据线还能看到其他芯片。物理层（PHY）负责信号收发与采样，DDR 模组上的 RCD 转发命令、地址和时钟，MRDIMM 的 MDB 复用数据线，常规 HBM 的 Base Die 把封装接口接到堆栈内部。要判断哪些请求可以换序执行，还得回到持有请求队列的控制器。

下文容量采用十进制 KB、MB、GB，1 GB 为 $10^9$ Byte，带宽采用 GB/s 或 TB/s。涉及行宽、请求和对齐时直接标注 Byte。产品容量沿用厂商标称值。

## 存储介质与硬件架构

从计算阵列向外看，最先遇到的限制是每个周期能读出多少个操作数。把更多数据留在片上，接着又会碰到芯片面积的限制。再往外，就要考虑有限的引脚和布线能送进来多少数据。SRAM、几种不同组织的 DRAM 和 NAND，正好让我们看到每向外走一层，硬件用什么代价换来了更大的容量。

### SRAM

回到开头的矩阵乘。两个 $64\times64$ 的 BF16 矩阵块相乘，左矩阵的每个元素都要和右矩阵同一行的 64 个元素分别相乘。若每次乘加都从片外取两个操作数，又没有缓存命中，仅输入就要读 $64^3\times4=1{,}048{,}576$ Byte。若把两个矩阵块各读一次，片外只需传 $2\times64^2\times2=16{,}384$ Byte。多用一块片上空间，就有机会把片外输入流量降到原来的 $1/64$。

这些乘加仍然要取得操作数。**在片外省下的重复读取，现在要由片上的存储和连线来承担。** 在 @fig-sm-openram 的虚线框内，右上方占据最大面积的是存储阵列（Bit Cell Array）。每个 SRAM 单元在供电时保持 1 bit 状态，无需周期性刷新。要从阵列中取出一个字，还要用到它左边和下边的电路。

![OpenRAM 的 Bank 组织。Bit Cell Array 之外还需要译码、列选择、读出和写入电路。Batten 与 Brzozowski，Cornell ECE 5745 [[7]](#ref-7)](images/openram.png){#fig-sm-openram .lightbox width=80%}

从左下方地址总线（ADDR）进入，行地址经预译码和译码（Predecoder、Decoder），由字线驱动器（Wordline Driver）选中一行。沿阵列下方看，列选择器（Column Mux）选出所需的列，感测放大器（Sense Amp Array）读出数据，最后经底部双向总线（DATA）送出。写入时，同一条总线接收数据，写驱动器（Write Driver Array）负责把它们写入选中的单元。

图中的一个 Bank 已经包含这一整套电路。设计 SRAM Macro 时，可以给阵列增加端口，也可以配置多个独立访问的 Bank，让不同的字同时读出。

以每周期能读或写一个 256 bit 字的单端口 Bank 为例，1 GHz 下连续读的上限是 32 GB/s。换成一个读口和一个写口的 1R1W SRAM，可以边读当前块边写下一块，但同一周期仍只能读出一个字。若两个操作数同时要读，就得再有一个可读端口，或者让它们落在不同的 Bank。

@fig-sm-banks (a) 中，Port 0 和 Port 1 分别连到 Bank 0、Bank 1，两个深蓝色格子可以同时读出。把这种组织扩展到四个单端口 Bank，按字地址除以 4 的余数选择 Bank。顺着矩阵的一行读地址 0、1、2、3，一个周期就能取齐四个字。改为沿列读取，情况就变了。

![(a) 深色格表示两个并行访问的字，(b) 绿色条表示各 Bank 当前打开的行，(c) 比较四个单端口 Bank 在两种行跨度下读取一列所需的周期。参考 NVIDIA 与 RowClone [[11]](#ref-11) [[12]](#ref-12)](images/banks.png){#fig-sm-banks .lightbox width=100%}

看 (c) 的第一行。相邻两行起点相隔 4 个字（Row stride），同一列的地址 0、4、8、12 全落在橙色的 Bank 0 一格内，其余三个 Bank 空闲。最右列（Cycles）显示，读完这四个字至少需要四个周期。

这种 Bank 冲突（Bank Conflict）[[11]](#ref-11) 可以用空间换取并行度。第二行在每个矩阵行末尾补一个字，行跨度变成 5，地址 0、5、10、15 恰好分到四个绿色格子里，一个周期就能读齐。代价是矩阵多占四分之一的空间。如果为此装不下下一块输入，就可能失去预取的机会。

能否这样改变布局，取决于谁在管理这块存储。Scratchpad 由程序或编译器安排数据放置和覆盖时机，适合显式分块。Cache 由硬件按地址标签判断命中并负责回填和替换。最靠近计算阵列的 Register File 则按指令给出的寄存器号提供操作数。

即使已经选好了片上布局，装入下一块数据也可能和当前计算争用寄存器。@fig-sm-ampere 的两幅图都从全局内存（Global Memory）经 L2 Cache 向下读。区别在于，数据经过 L1 Cache 之后，怎样到达左边的共享内存（Shared Memory）。

![Ampere 上的两条路径。(a) 寄存器中转，(b) 异步复制。NVIDIA，原图 1、2 [[13]](#ref-13)](images/ampere.png){#fig-sm-ampere .lightbox width=100%}

在 (a) 中，箭头先向下进入寄存器（Registers），再沿弧线折回 Shared Memory。Ampere 的异步复制 [[13]](#ref-13) 在 (b) 中用一条短弧线绕过了寄存器。下方的寄存器框变浅，表示这次复制无需寄存器中转，线程仍然可以用寄存器执行当前计算。

异步复制让搬运与计算有机会重叠，使用新数据前仍要确认复制完成。前面算出的 64 倍输入流量差则来自操作数复用。若每个数只用一次，即使搬运完全隐藏在计算之后，片外仍要传同样多的数据。

当计算簇越来越多，让所有簇共用一块 SRAM 虽然便于调剂空间，跨簇布线和端口仲裁却越来越难。另一种做法是把 SRAM 分散到计算单元附近。[Cerebras 的处理单元](images/pe-banks.jpg) [[14]](#ref-14) 就把多个 Bank 接到邻近的乘加单元。WSE-3 的 44 GB SRAM 合计带宽达到 21,000 TB/s，前提是各处的计算都能用上各自的端口。若数据集中在少数单元上，其他单元的空闲端口帮不上忙。

### DRAM：DDR、LPDDR 与 GDDR

当下一层的权重和当前层的中间结果无法同时放在片上时，继续扩大 SRAM 会挤占计算和布线面积。DRAM 用更小的存储单元换取密度，靠电荷多少区分状态。代价是电荷会逐渐流失，必须刷新。读出时还要感测微小的电荷变化，并恢复存储单元的原值。

为了分摊感测和恢复的开销，DRAM 一次打开整行，再从中选取需要的列。于是，**两次读取即使传输相同数量的数据，第二次要等多久，还取决于第一次打开了哪一行。**

判断两次访问能否共用一次开行，先看地址落在哪里。@fig-sm-rank 左上方是一组协同工作的器件（Rank）。控制器在选定的通道上向这一组器件发出命令，各颗芯片（Chip / Device）分别提供数据字的一部分。沿虚线放大到右下方，一颗器件内部又划分为多个 Bank。

![从 Rank、DRAM Device 到 Bank 和子阵列的逐级放大。左下为阵列的局部读出结构，右侧显示片内分区 [[15]](#ref-15)](images/dram-rank.jpg){#fig-sm-rank .lightbox width=100%}

从图中右下角的 Bank 沿虚线向左看，标成 MAT 的小阵列里，红色的局部字线（Local Wordline）横向选中一行，蓝色的局部位线（Local Bitline）纵向接到感测放大器（Sense Amplifier）。控制器发出 ACT 命令后，感测放大器暂时保留整行数据，构成行缓冲区（Row Buffer）。RowClone [[12]](#ref-12) 讨论的片内数据搬移也利用了这种整行操作。

回到 @fig-sm-banks (b)，两条深绿色横带位于不同高度，表示两个 Bank 可以各自打开不同的行。下方各有一个 Row Buffer，上方却共用数据总线（shared DQ bus）。列命令从已经打开的行中选取数据。能否立即发出列命令，取决于目标 Bank 的状态。

- **Row Hit**。目标行已打开，满足列命令间隔后即可读取。
- **Row Miss**。这里特指 Bank 尚未打开任何行，须先激活，再等到允许发出列命令。部分文献用 Miss 泛指所有未命中情形。
- **Row Conflict**。同一 Bank 已打开另一行，要等旧行满足关闭条件，预充电后再激活目标行。

若连续两次读取命中同一行，第二次可以直接利用行缓冲区。若要读不同的行，把它们安排在不同 Bank，控制器就有机会在传输第一段数据时准备第二段。即使如此，两个 Bank 的列命令还需要隔开一定时间。@fig-sm-group 左侧把一颗 DDR5 器件的 32 个 Bank 画成 8 个组（Bank Group），右侧单独放大了第 5 号组。

![DDR5 Bank Group 及组内、跨组时序约束。右侧放大一个含四个 Bank 的组。Micron，原图 1 [[16]](#ref-16)](images/bankgroup.png){#fig-sm-group .lightbox width=100%}

右侧四个蓝色小块共用一部分组内通路，灰色双箭头标为 Long Timings。以连续列读取为例，同组两次命令的间隔受 $t_{\rm CCD,L}$ 约束。左侧跨组的箭头标为 Short Timings，对应较短的 $t_{\rm CCD,S}$。图中的箭头比较命令间隔，并不表示数据在 Bank 之间移动。

队列中有足够多的独立请求时，控制器可以交错选择不同组，减少数据线空闲的时间。如果必须等前一次读取返回才能算出下一个地址，再多的 Bank 也无法提前准备这次读取。

**从阵列到接口。** 多个 Bank 同时准备数据，最终仍要通过有限的数据线传输。设 $N_{\rm channel}$ 条数据通道可以并行工作，每条提供 $W_{\rm channel}$ 根有效数据线，每根线的数据率为 $R_{\rm pin}$ bit/s。三者相乘得到每秒传输的 bit 数，除以 8 即得接口理论峰值带宽。

$$
B_{\rm peak}=\frac{N_{\rm channel}\,W_{\rm channel}\,R_{\rm pin}}{8}.
$$

计算时只数有效数据位。若规格已经给出每 Pin 的 Gb/s，不再乘一次双沿系数。若从符号率出发，先按信号编码换成数据率。使用一整颗器件的总位宽时，也不能再乘器件内部的通道数。读写切换、刷新、行冲突和负载不均衡都会使持续有效带宽低于峰值。

增加通道、加宽接口和提高每根线的速率都能提升带宽。实际能用哪种办法，取决于芯片周围留给接口的空间。@fig-sm-dram (a) 中的 CPU 可以连接多个 DDR 通道（more channels per CPU），(b) 中的 SoC 则以多条窄通道（many narrow channels）连接附近的 LPDDR。

![四类 DRAM 接口。(a) DDR DIMM，(b) 短走线 LPDDR，(c) 高引脚速率 GDDR，(d) 宽接口 HBM。线条代表一组数据线，模块数仅示意组织方式](images/dram.png){#fig-sm-dram .lightbox width=100%}

再比较 (c) 和 (d) 中 GPU 周围的连线。(c) 的四组 GDDR 分别连向 GPU，点对点连接（point-to-point）有利于提高单线速率。(d) 的 GPU 和两组 HBM 共用下方的中介层（Interposer），可以在封装内并排引出大量短线。图中的一条线代表一组连接，不能用线条数计算位宽。

把这些连接方式和 @fig-sm-products 对照。(a)、(b) 的 DDR 模组沿长边排布金手指，插入主板上的 DIMM 插槽。(c)、(d) 都是可更换的 LPDDR 模组，板上能看到固定孔。(e)、(f) 展示单颗 LPDDR5X 与 GDDR7 器件，翻到背面可以看到焊球阵列。焊球还承担供电和控制等任务，不能把焊球总数当成数据位宽。

![DRAM 模组与器件。(a) DDR5 RDIMM，(b) MRDIMM，(c) LPCAMM2，(d) SOCAMM2，(e) LPDDR5X，(f) GDDR7。Micron 产品图，按版面等比缩放，不表示相对尺寸 [[17]](#ref-17) [[18]](#ref-18) [[19]](#ref-19) [[20]](#ref-20)](images/dram-family.png){#fig-sm-products .lightbox width=100%}

**DDR 扩容时，为什么多插一条内存未必会更快？** 给 CPU 的空闲通道装上 DIMM，可以同时增加容量和可用数据线。给已有的通道增加一个 Rank，只是让更多器件轮流使用原来的线。@fig-sm-rd 用绿色和黄色双箭头标出两个可独立调度的子通道（Subchannel A、B）。沿箭头向上看，左右两组 DRAM 分列在 RCD 和 PMIC 两边。

![DDR5 2Rx4 RDIMM 的两个独立子通道。箭头标出的 40 bit 包括校验位。Micron，原图 1 [[21]](#ref-21)](images/subchannel.png){#fig-sm-rd .lightbox width=100%}

箭头上的 40 Bit 包含 32 bit 有效数据和 8 bit 校验信息。每颗 x4 器件提供 4 bit，同一子通道内选中的一组器件用 8 颗传数据、2 颗传校验。默认突发长度为 16，一次突发可传 $32\times16/8=64$ Byte 有效数据。控制器可以让另一子通道同时服务不同地址。模组上的 ECC 保护范围与 DRAM 芯片内部纠错不同，后者无法覆盖芯片外的数据传输。

在普通 RDIMM 上，RCD 降低控制器驱动大量器件的电气负担，PMIC 在模组上完成供电转换。选中的 Rank 直接使用相应子通道的数据线。增加 Rank 可以扩容并增加可调度的 Bank，不能增加共享的数据线数。

以 Micron 教程 [[22]](#ref-22) 第 10 页的 8 通道 DDR5-4800 为例，每个通道按两个 32 bit 数据子通道计算，峰值为 $8\times(2\times32)\times4.8/8=307.2$ GB/s。如果插入更多 DIMM 后平台需要降低传输速率，容量增加的同时，峰值带宽甚至可能下降。

如果插槽已经用尽，仍有两种不同的需求。需要装下更大的模型时，3DS RDIMM [[23]](#ref-23) 在单个封装里堆叠多层 DRAM Die，通过 TSV 连接并选择不同的逻辑 Rank。相同板面积能装下更多数据，插槽的有效数据位宽保持不变。

若模型已经装得下，但 CPU 还在等数据，就要设法让同一组引脚每秒多传一些 bit。@fig-sm-mux 中，橙线从 CPU Memory Controller 向下传递命令、地址和时钟（CA / CLK），绿线表示双向数据通路（DQ）。先沿绿线从底部的 Rank 0 和 Rank 1 往上看。

![(a) RDIMM 与 (b) MRDIMM 的一个子通道。橙色为命令与时钟，绿色为数据。参考 Micron 白皮书图 1 [[18]](#ref-18)](images/mux.png){#fig-sm-mux .lightbox width=100%}

在 (a) 中，两条绿线直接汇合。即使两个 Rank 都已准备好数据，同一时刻也只能由其中一个使用共享总线（Shared DQ）。(b) 的 MRDIMM [[18]](#ref-18) 在汇合处增加了数据缓冲器（MDBs）。MRCD 沿橙线向不同 Rank 分派命令，MDB 在器件侧接收多路数据，再以更高的数据率交错发往 CPU。写入时则反向拆分。图中把多颗缓冲器合画为一个方框。

[澜起科技的模组图](images/montage.jpg) [[24]](#ref-24) 显示了中央的 MRCD 和沿连接器分布的 MDB。以第一代 8800 MT/s MRDIMM 为例，两个 32 bit 子通道在 host 侧的合计峰值为 70.4 GB/s。若队列里只有一次读取，另一个 Rank 没有数据可传，复用也就帮不上忙。

在多 Socket 服务器中，物理页还归属于具体的 NUMA 节点。若 GPU 挂在 CPU 0 一侧，DMA 缓冲区却分配在 CPU 1 的内存中，数据可能先经过处理器间互联再进入本地 PCIe。此时增加 CPU 0 的 DIMM 并不能直接加快对 CPU 1 上这批页面的访问。

**功耗受限时，LPDDR 如何维持带宽？** 在同时运行视觉、视频和推理任务的 SoC 上，单条通道很难满足所有单元的需求，增加通道又会增加 I/O 功耗。将 LPDDR 焊在处理器附近，可以缩短连线、减轻电气负载。较低的 I/O 电压和低功耗状态有助于节能，多条窄通道并行则补足总带宽。例如总位宽 256 bit、每 Pin 8.533 Gb/s，合计约 273 GB/s。

服务器 CPU 也面临同样的取舍。[Grace CPU](images/grace-mc.jpg) 既要给计算核心留出功率，又要容纳数百 GB 数据。读 NVIDIA 的设计对照 [[25]](#ref-25) 时，可以先沿 @fig-sm-grace 第二行带宽（BW）横向看，再回到第一行容量（Capacity）。四堆 HBM2e 可达 1.8 TB/s，容量却只有 64 GB。中间的 8 通道 DDR5 能扩展到 4 TB，设计带宽为 358 GB/s。

![Grace CPU 设计时比较的三种内存配置。NVIDIA，原图 3 [[25]](#ref-25)](images/grace-memory.png){#fig-sm-grace .lightbox width=100%}

右列 32 通道 LPDDR5X 的两项上限是 512 GB 和 546 GB/s。再看单位容量功耗（Power / GB），同一行中 DDR5 标为 8×，LPDDR5X 为 1×。在这一组设计假设下，LPDDR5X 既容得下所需数据，又能给计算核心留出更多功率。这个比值和前面比较相同总位宽、相同总容量时的模组功耗采用了不同配置。

把内存直接焊在板上，日后扩容或维修就得连同板卡一起考虑。@fig-sm-products (c) 的 LPCAMM2 用压接式连接器保留了可更换性。[PC 拆解图](images/lpcamm2.jpg) [[26]](#ref-26) 展示了模组的安装方式，Micron 的一款 64 GB LPCAMM2 [[27]](#ref-27) 提供 128 bit 数据接口。服务器也有类似需求，(d) 的 SOCAMM2 已有 256 GB 配置。更换高容量模组时，带宽仍要看平台支持的位宽和速率。

**GDDR 用较少的数据线传输更多数据。** @fig-sm-palit 中央印有 NVIDIA 的是 GPU，紧靠它的上方排着四颗黑色封装，左右各有两颗。这八颗才是要计入显存容量的 GDDR7。从照片中可以数出器件数量。结合拆解资料 [[28]](#ref-28)，这块板每颗 16 Gb，合计 16 GB。每颗提供 32 bit 独立数据线，总位宽为 256 bit。

![Palit RTX 5070 Ti GamingPro OC 的 GPU 与八颗 GDDR7，四颗在上方，两侧各两颗。iXBT 拆解图 [[28]](#ref-28)](images/palit.jpg){#fig-sm-palit .lightbox width=100%}

这个位宽与前面的 LPDDR 示例相同。差别在于每根线的速率。该板按每 Pin 28 Gb/s 运行，理论峰值为 896 GB/s。若 GPU 和 @fig-sm-products (f) 这类器件都支持 32 Gb/s [[20]](#ref-20)，同样的位宽就能提供 $8\times32\times32/8=1024$ GB/s。

继续提高速率，PCB 走线长度、串扰和供电的限制会越来越严。改为加宽接口，又要为每一组新数据线增加控制器通路、PHY、封装引脚和板上走线。提高单颗器件的存储密度能增加显存容量，却无法缓解这两种限制。

### HBM

如果把 GPU 和显存之间的连线从板上移到封装里，能在很短的距离内排下更多根线，就不必把每根线都推到很高的速率。HBM 采用的正是这种组织。为了在计算芯片旁有限的面积里放下足够多的 DRAM，又把多层芯片叠在一起。**横向加宽接口和纵向堆叠芯片，解决的是两个不同的问题。**

**宽接口也要能服务小请求。** @fig-sm-stack 左上角从 HBM3 每个堆栈的 16 条通道中选了一条放大。64 bit 通道分成两个 32 bit 伪通道（Pseudo channel 0、1），各自访问一组 Bank 和数据线，共享部分命令与地址资源。以突发长度 8 为例，一个伪通道传输 $32\times8/8=32$ Byte，其他伪通道仍可服务不同地址的请求。

再从左下角的计算芯片（Compute Die）出发。内存控制器（Memory Controller）通过 PHY 发出信号，经橙色微凸点（Micro-bumps）接到绿色的中介层（Interposer）。灰色的封装基板（Package Substrate）位于它的下方。短而密的走线横向延伸到右侧堆栈底部的 Base Die。图中间的 1024 DQ 指一个堆栈的对外数据位宽。

![常规 HBM 的封装剖面。左侧分别展示通道划分与计算芯片上的控制器和 PHY，右侧显示一个 Stack 内的 DRAM Die、TSV 与 Base Die。依据 Micron 教程第 8、9 页和 SK hynix 封装资料绘制 [[22]](#ref-22) [[29]](#ref-29)](images/stack.png){#fig-sm-stack .lightbox width=100%}

沿右边橙色的硅通孔（TSV）向上看，DRAM Die 0 到 Die 7 叠在同一颗 Base Die 上。层间触点连接相邻芯片，底部的接口由整个堆栈共用。不能把 1024 bit 再乘以 8。

在每层容量相同的条件下，8 层改成 12 层可使容量增加 50%。只要堆栈对外的位宽和每 Pin 速率不变，峰值带宽就不变。对照 [SK hynix 16Hi 48 GB 样品外观](images/sk-stack.jpg) [[30]](#ref-30) 与[展会上的内部模型](https://news.skhynix.com/en/tsmc-technology-symposium-2026/) [[31]](#ref-31)，可以辨认出堆叠的 DRAM Die 和底部的 Base Die。

要让同一时刻有更多数据传出，可以在封装内并排放置多个堆栈。GPU 边缘的多个 HBM 控制器将访问分散到不同的 Stack 和 Channel。[imec 的封装示意图](images/imec.jpg) [[32]](#ref-32) 则展示了从计算芯片经硅中介层到堆栈的连线。增加 Stack 时，只有同时配备独立的控制器通路、PHY 和封装连线，新增接口才可并行传输。

以 Micron 讲义 [[22]](#ref-22) 第 10 页的 8 堆 HBM3 为例，每堆有 16 个通道，每通道按两个 32 bit 伪通道计算，每线 5.2 Gb/s。合计带宽为

$$
\begin{aligned}
W_{\rm stack} &=16\times2\times32=1024\ \text{bit},\\
B_{\rm peak} &=8\times1024\times5.2/8\\
&=5324.8\ \mathrm{GB/s}.
\end{aligned}
$$

单个加速器的 8 个堆栈各有 24 GB，合计 192 GB。对照前面的 8 通道 DDR5 配置，每 Pin 数据率只从 4.8 提升到 5.2 Gb/s，总数据位宽却从 512 bit 扩大到 8192 bit。这才是峰值带宽相差约 17.3 倍的主要原因。代价是更复杂的封装、更高的制造成本，以及更集中的散热需求。

如果一个矩阵被切成许多可独立读取的分块，控制器能同时用上这些通道。如果任务是沿一串索引逐项查找，必须读回第一个结果才能知道下一项地址，其他通道就只能等待。每一步仍要排队、访问阵列并返回数据。**峰值带宽提高 17 倍，单条依赖链的执行时间并不会因此缩短到原来的十七分之一。**

### NAND Flash

推理服务重启时，需要找回整份模型。前面几种存储一旦断电，连同 HBM 里的权重都会丢失。NAND Flash 能在断电后保留数据，每个单元用不同的阈值电压区间表示存储状态。对于规模越来越大的模型文件和训练数据集，接下来的问题是怎样在有限的芯片面积里保存更多数据。

一种办法是沿垂直方向排列存储单元。@fig-sm-nand 左侧的平面 NAND（Planar NAND）从漏端（Drain）到源端（Source）横向排布，中间的控制栅（Control Gate）沿芯片表面依次展开。中间的 V-NAND 把通道竖了起来，同一条竖直通道（Poly Channel）依次穿过不同高度的控制栅。最右边从 1、2 到 32 的编号，表示沿这个方向叠放的存储层。

![平面 NAND 与早期 V-NAND 的单元排列和堆叠。Samsung，原图 9 [[33]](#ref-33)](images/v-nand.png){#fig-sm-nand .lightbox width=100%}

这里的“层”和 HBM 的“层”含义不同。HBM 堆叠多颗 DRAM Die，3D NAND 在一颗 Die 内就有许多层存储单元。将刚才的示意图与 @fig-sm-bics 的实物截面对照，黄色虚线以上是存储阵列（Cell array），下方是外围电路（CMOS）。白色引线指向键合界面（Bonding interface）上的铜焊盘（Cu bonding pad）。第八代 BiCS FLASH 的 218 层字线 [[34]](#ref-34) 位于上方的阵列中，黄色虚线标出的只是阵列与外围电路的分界。

![第八代 BiCS FLASH 的截面。顶部为 Cell Array，底部为 CMOS 外围电路。KIOXIA 技术文章图 4，© 2023 IEEE [[34]](#ref-34)](images/bics.png){#fig-sm-bics .lightbox width=100%}

从截面能看出单元怎样堆叠，却看不出程序只改几个 Byte 时，芯片要动多少数据。@fig-sm-flash 左边是一颗 NAND Die，图中画出两个可以分别准备数据的平面（Plane 0、Plane 1）。每个平面包含多个擦除块（Block），下方各有一组页缓冲区（Page buffer）。一个封装还可以容纳多颗这样的 Die。

![NAND Die 内的 Plane、Block 与 Page。右侧放大一个 Block 中的页，绿色表示一次页操作，橙色表示擦除范围。数量仅示意 [[35]](#ref-35)](images/flash.png){#fig-sm-flash .lightbox width=100%}

沿橙色引线把 Plane 1 的 Block 1 放大。若读取右边绿色的 Page 2，芯片先把这一页感测到左下方的 Page buffer 1，再从缓冲区输出所需数据。编程也以页为基本单位（read / program），但要擦除这一页，右侧边框中的其他页也会一起被擦除（Block 1 · erase）。这正是更新一小段数据也可能触发其他数据搬移的原因。

另一种提高密度的办法是让每个单元保存更多 bit。按常见产品命名，SLC、MLC、TLC 和 QLC 分别保存 1、2、3 和 4 bit。从 TLC 到 QLC，容量只多了三分之一，要辨别的电压区间却从 8 个增加到 16 个。写入时要更精细地控制目标电压，读出时也更容易因磨损而需要重试。同代工艺和相近纠错条件下，多 bit 单元通常能承受的擦写次数更少。长期只读的数据集和反复改写的训练暂存区，对这个代价的敏感程度就很不同。

要缩短加载时间，还得让多页数据同时准备。以采用六个 Plane 的 232 层 NAND [[36]](#ref-36) 为例，满足命令和地址限制时，多个 Plane 可以并行感测。若共用一组 I/O 引脚，准备好的页仍要排队输出。把读取分散到多条独立的 NAND 通道上，才能让更多数据同时到达控制器。

### SSD 与嵌入式存储

文件系统允许程序覆盖同一个逻辑块，可 NAND 擦除时会连同邻近的有效页一起清掉。若每次小更新都要求应用程序先保存整块数据，再擦除和写回，一次小更新就会牵涉大量无关数据。SSD 把这件事交给控制器。host 继续使用原来的逻辑地址，控制器可以把新内容写到另一个空闲页。

@fig-sm-devices 三列的底部都是紫色的 NAND Flash，向上一层都是绿色的设备控制器。沿左列向上，NVMe Controller 通过 PCIe 与主机侧的 PCIe 根端（Host · PCIe root）相连。NVMe 规定命令和队列的用法，PCIe 负责传输。中间的 UFS 走串行物理接口（Serial · M-PHY），右侧的 eMMC 走并行总线（Parallel bus），两者的主机控制器都在 SoC 一侧。

![从 host 到 NAND 的三种连接。左侧示例为本地 PCIe NVMe SSD，中间和右侧为集成控制器的嵌入式器件 [[37]](#ref-37) [[38]](#ref-38) [[39]](#ref-39)](images/devices.png){#fig-sm-devices .lightbox width=100%}

三列最下方的 Module / Drive 和 BGA package 对应不同的装配方式。@fig-sm-drives (a) 的 SATA SSD 裸板能看见连接器和多颗黑色封装。(b) 前景是两块长度不同的 M.2 板，后面竖着的是带外壳的 U.3 设备。(c) 换成了 E3.S 外形，和 (b) 一样都能使用 NVMe。U.2、U.3 常用于带背板的 2.5 英寸盘位，E3.S 属于 EDSFF 系列。再看 (d) 右边翻过来的 UFS 器件，底面密排的焊球直接焊到系统板上，省去了插槽。

![基于 NAND 的存储设备。(a) Samsung 840 PRO，Tom’s Hardware [[40]](#ref-40)。(b) Micron 7450，M.2 与 U.3 [[41]](#ref-41)。(c) Micron 9550 E3.S [[42]](#ref-42)。(d) Samsung UFS 4.0 [[38]](#ref-38)](images/drives.png){#fig-sm-drives .lightbox width=100%}

**沿一次读取看控制器怎样利用并行性。** host 把逻辑块地址和目标缓冲区描述写入 NVMe 提交队列，通知控制器。控制器通过 FTL 查找物理页，盘内 DRAM 若缓存了相应的映射，就能省下一次读取映射的开销。读出的数据经 ECC 校验和纠错，再由 DMA 送入目标缓冲区。控制器向完成队列写入结果，host 据此确认读取是否成功。

Samsung 白皮书 [[37]](#ref-37) 中的 @fig-sm-ftl 从写入一侧展示了盘内的并行组织。顶部 Host 下方的蓝色区域是控制器（SSD Controller ASIC），其中的 Host Write Resource 表示分配给主机写入的资源。沿竖线向下，每一列都有多颗 NAND Die 挂在同一通道（Channel）上。

![常规 NVMe SSD 的控制器、通道、NAND Die 与超级块。Samsung，原图 1 [[37]](#ref-37)](images/nvme.png){#fig-sm-ftl .lightbox width=100%}

读写都要经过这些通道。不同列可以同时传数据。同一列中，一颗 Die 还在感测下一页时，另一颗准备好的 Die 可以先输出。再横向看颜色，分散在多颗 Die 上的红色 Block 0 共同组成下方图例中的 Superblock 0，绿色块对应另一个超级块。竖线表示物理连接，颜色表示控制器如何把不同位置的块组织起来。

**写入会影响后续读取。** 异地更新让新数据不用等待整块擦除，但旧页只是失效，空间并没有立即释放。空闲页逐渐减少时，控制器要把一个 Block 中仍有效的页搬走，更新映射，再擦除整块。这就是垃圾回收。

假设 host 写入 1 GB 新数据，回收过程中又搬写了 0.5 GB 有效数据，忽略其他写入，写放大系数 $W_{\rm NAND}/W_{\rm host}$ 就是 1.5。额外写入消耗擦写寿命，还可能与前台读请求竞争通道。训练时反复改写 Checkpoint 和推理时反复读取同一份权重，即使文件一样大，对 SSD 的压力也不同。

异地更新还要求新数据和映射在掉电后能对应起来。以带掉电保护的 Micron 7450 M.2 2280 [[41]](#ref-41) 为例，判断保护范围要看数据已经走到哪一步。常见的硬件掉电保护方案 [[43]](#ref-43) 用电容短时供电，让控制器把受保护的数据及映射元数据写入 NAND。若 Checkpoint 还在 Host Memory 中，这部分数据就不在盘内掉电保护的范围内。

多通道和多 Die 并行，也解释了 SSD 规格里一组容易误读的数字。一块盘每秒可以完成几百万次读取，单个请求为什么还要等几十微秒？

Micron 9550 系列规格书 [[44]](#ref-44) 给出的 4096 Byte 随机读上限是 330 万 IOPS。高并发下，平均每隔约 0.30 μs 就有一个请求完成，折合约 13.52 GB/s，接近其 131,072 Byte 顺序读的 14 GB/s 上限。但这些请求的等待时间互相重叠。若应用每次只提交一个请求，等它返回后才发下一个，就要看 Queue Depth 为 1 的读延迟，规格书给出的 4096 Byte 读取中位数是 60 μs。**相邻两次完成的间隔，和同一个请求从发出到完成的时间，可以相差两个数量级。**

换到空间紧张的端侧设备，控制器还要尽量少占板面积。@fig-sm-drives (d) 的 UFS 4.0 [[38]](#ref-38) 把 V-NAND 和控制器封装在一起，经串行接口接入 SoC。eMMC [[39]](#ref-39) 采用并行总线，也把闪存管理留在封装内。两者都省去了插槽。只要模型启动时能完整读入共享 LPDDR，后续每帧推理就可以直接从内存取权重。此时提高 UFS 读速率主要缩短启动时间。

## AI 存储数据通路

第七章开篇的四张查找表把上面两种时间尺度放在了同一个模型里。把四张表全部搬进设备，启动时要连续传输 160 GB。把表留在设备外，每个 Token 只需取回 4096 Byte 有效数据，却要在下一段计算开始前凑齐四行。两种安排都能得到相同的输入，计算单元等待的原因却不同。

### 连续访问与数据搬移

先看整表加载。SSD 控制器按文件对应的逻辑块读出数据，经 PCIe DMA 写入 Host Memory，GPU 复制引擎随后读走这些数据并写入 HBM。这样，每搬进 HBM 一份权重，Host Memory 就承担了一次写和一次读。

用两块缓冲区交替接收数据，SSD 写下一块时，GPU 可以读上一块。两段传输在时间上重叠，却仍要分享 Host Memory 带宽。若同一时刻读写已经用完这段带宽，多加几块缓冲区也不会让数据更快到达。

GPUDirect Storage（GDS）[[45]](#ref-45) 可以在拓扑、驱动和文件系统均支持时建立存储与 GPU 内存之间的直接 DMA 路径。直接传输省去了 Host Memory 中的一写一读，仍要占用 PCIe 和目标端的写带宽。若两台设备共用上行端口，需要按拓扑核对经过该端口的方向和流量，参见[第 6.3 节](../../06-Networks/03-PCIeCXL/section.qmd)。

设加载 $N$ 个参数，每个参数占 $b$ bit，紧凑存储量为 $D=Nb/8$ Byte。每搬入一份数据，资源 $j$ 上产生 $a_jD$ Byte 流量，持续带宽为 $B_j$。每项资源的忙碌时间都是总耗时的下界，因此即使各段完全重叠，也有

$$
\begin{aligned}
T_{\rm load}&\geq\max_j\frac{a_jD}{B_j}\\
&=\frac{D}{B_{\rm bottleneck}},\\
B_{\rm bottleneck}&=\min_{j:a_j>0}\frac{B_j}{a_j}.
\end{aligned}
$$

例如，Host Memory 读写合计带宽为 200 GB/s，每份数据写入、读出各一次，所以暂存路径至多支持 100 GB/s 的加载率。假定 SSD 聚合读、单向 GPU 链路和 HBM 接收端分别可持续提供 25、50、500 GB/s，传输 160 GB 数据至少需要 6.4 秒。若必须等整份文件读完才能开始复制，还应把不能重叠的阶段逐段相加。

实验一把这 160 GB 具体化为参考模型的四张 BF16 表，目标是单个配有 192 GB HBM 的假设加速器，运行时预留 16 GB。保持 GPU 链路不变，逐渐提高 SSD 读带宽。曲线第一次变平的位置，就是继续增加 SSD 带宽开始失去收益的地方。

<iframe src="labs/load.html" title="实验一　模型容量、连续加载与带宽瓶颈" width="100%" height="1480" style="border:0"></iframe>

[独立打开连续加载实验](labs/load.html)

将 SSD 提高到 50 GB/s，传输下界降至 3.2 秒。继续提高到 100 GB/s 时，GPU 链路仍将下界限制在 3.2 秒。再把链路提高到 200 GB/s，SSD 和 Host Memory 共同将下界限制在 1.6 秒。此时切换为直达路径虽能释放 Host Memory 带宽，加载时间下界依然受 SSD 限制。

若所选模型超过设备可用容量，曲线仅表示分块搬完一遍的时间。实际部署还要计入量化元数据、解包、初始化和临时空间。

### 随机访问与数据预取

表留在设备外时，最有价值的信息是**什么时候能确定要读哪几行**。在 Engram 论文 [[46]](#ref-46) 的 @fig-sm-engram (a) 中，两侧紫色的 Engram 模块之间画了双向虚线（All2All）。训练时，表分片放在不同设备上，请求可能需要到另一侧取回对应的行。

![Engram 的训练分片与推理预取。Cheng 等，原图 2 [[46]](#ref-46)](images/engram.png){#fig-sm-engram .lightbox width=100%}

推理时，从 (b) 底部的 Input IDs 出发，会看到两条同时开始的路径。左边实线沿设备计算路径（On Device Computation）经过 Vocab Embedding 和普通的 Transformer Block。右边虚线沿主机通信路径（On Host Communication）到达紫色圆柱（Offloaded Engram），再把查表结果送到带 Engram 的层。两条路径第一次汇合的位置，就是最早一批结果必须到齐的地方。相比之下，MoE 路由往往要等本层输入就绪，留给预取的时间更短。

以参考模型的 N-gram Embedding 为例，当前 Token 和历史 ID 确定后，CPU 即可并行定位四张表中的四行。第一层 Transformer 计算期间，CPU 取出设备侧未命中的行，回传到 GPU。四行拼接后才能执行投影，因而决定投影启动时间的是**最后一行到达的时刻**。

每行包含 512 个 BF16 元素，行宽为 1024 Byte，合计 4096 Byte/Token。假设四行都未命中、地址对齐且落在不同的 4096 Byte 请求块中，下层要读 16,384 Byte，读取放大为 4 倍。若 CPU 先选行再回传，设备链路只传 4096 Byte。这里计量的是下层接口的请求量，NAND 内部还可能有额外读取。

若每条请求至少占用一个队列槽位 $\tau$ 秒，同时最多有 $q$ 条请求在途，持续完成速率就不超过每秒 $q/\tau$ 条。这里的 $q$ 同时受 Queue Depth 和可独立发出的请求数限制。多条请求可以重叠等待介质响应，随后仍需争用下层数据接口和设备链路。增大队列可改善持续吞吐量，单个 Token 却只有四个独立地址可发。为了判断预取能否隐藏访问延迟，实验二同时显示持续流带宽和单个 Token 的四行就绪时间。

实验二把这段可重叠的时间称为预取窗口，从地址就绪算到投影需要输入为止。为了观察迟到的请求，默认用 SSD 作后备层，设固定时延 80 μs、下层带宽 10 GB/s、回传带宽 25 GB/s，窗口只有 40 μs。此时只要有一行需要从 SSD 取回，投影就得等。切换到 Host Memory 预设可以对照粒度、时延和带宽同时改变后的结果。两组参数都是教学假设。

<iframe src="labs/lookup.html" title="实验二　四行查找、请求并发、缓存命中与预取" width="100%" height="1640" style="border:0"></iframe>

[独立打开随机读取实验](labs/lookup.html)

行命中率为 90% 时，平均每个 Token 只从下层读 1638.4 Byte，但仍有 $1-0.9^4=34.39\%$ 的 Token 至少缺一行。平均就绪时间为 27.79 μs，P99 达到 80.96 μs，平均额外等待为 13.97 μs。**即使平均就绪时间短于 40 μs 的预取窗口，尾部请求仍会让计算等待。** 对提前完成的请求，等待时间已经为零，提前量无法抵扣其他请求的超时。

把队列加深，能提高一批请求的吞吐量，却消不掉上面这 80 μs。默认配置下，32 个在途请求对应的持续有效带宽上界约为 0.407 GB/s，至少需要 197 个在途请求才有机会达到 2.5 GB/s。单个 Token 只能发出四个独立地址。切换到 Host Memory 预设，即使四行全部未命中也只需约 1.27 μs，留给单次查找的时间就宽裕得多。

::: {.callout-note collapse="true" title="实验说明　队列并发度、完成时间递推与 P99 复算"}

**持续流带宽。** 设下层按每次 $g$ Byte 读取，有效行宽为 $r$ Byte。每个请求先经历可与其他请求重叠的固定时延 $L$，然后在共享的下层数据接口传输 $g$ Byte，CPU 选行后在另一条链路传回 $r$ Byte。设两段带宽分别为 $B_s,B_x$，对应服务时间 $a=g/B_s$、$b=r/B_x$。有 $C$ 个独立请求可发，允许同时在途的 Queue Depth 为 $Q$，实际最多占用 $q=\min(C,Q)$ 个槽位。每个槽位到回传完成才释放。

一个请求至少占用槽位 $L+a+b$，所以每秒至多完成 $q/(L+a+b)$ 个。下层和回传链路每秒又至多分别服务 $1/a$、$1/b$ 个。设单次无排队的往返时间为 $\tau=L+a+b$。把三种速率取小，再乘每次真正有用的 $r$，得到持续未命中流的有效行带宽 $B_u$ 的上界。要填满较慢的接口，还得让 $q/\tau$ 至少达到 $1/\max(a,b)$。

$$
\begin{aligned}
B_u&\le\min\left(\frac{qr}{\tau},\frac{r}{g}B_s,B_x\right),\\
q_{\rm sat}&=\left\lceil\frac{\tau}{\max(a,b)}\right\rceil .
\end{aligned}
$$

持续流的速率无法直接回答一个 Token 的四行何时到齐。对一个空队列，令 $t_0$ 为并行探测缓存的时间。按发出顺序，用 $u_i$ 记录第 $i$ 个未命中请求读完下层数据的时间，用 $v_i$ 记录该行到达设备的时间。第 $i$ 个请求最早在 $v_{i-q}$ 拿到槽位。它经过固定时延后，若前一项还占着下层接口，就要继续等。回传时同样要等上一行离开链路。

$$
\begin{aligned}
u_i &= \max(v_{i-q}+L,\ u_{i-1})+a,\\
v_i &= \max(u_i,\ v_{i-1})+b,\\
u_j &=v_j=t_0\quad(j\le 0).
\end{aligned}
$$

下面用微秒为单位复算四次独立请求。1 GB/s 等于每微秒 1000 Byte。把 Queue Depth 改为 1，可以看到后一个请求必须等前一个完整返回才能发出。

```python
def completion(q, misses=4, latency=80, grain=4096, source=10, link=25):
    read = 0.1
    done = [0.1]  # 0 行未命中时，探测完成即可使用
    for i in range(1, misses + 1):
        issue = done[max(0, i - q)]
        read = max(issue + latency, read) + grain / (1000 * source)
        done.append(max(read, done[-1]) + 1024 / (1000 * link))
    return done

print([round(t, 5) for t in completion(32)])
# [0.1, 80.55056, 80.96016, 81.36976, 81.77936]
```

**就绪时间分布。** 令 $W$ 为预取窗口。假设每行以概率 $h$ 独立命中 HBM 热点缓存，四行中未命中的行数 $K$ 服从二项分布。令 $v_0=t_0$，就绪时间为 $T=v_K$。平均就绪时间和平均额外等待分别为

$$
\begin{aligned}
p_k&=\binom{4}{k}(1-h)^k h^{4-k},\\
\mathbb E[T]&=\sum_{k=0}^4 p_kv_k,\\
\mathbb E[T_{\rm wait}]&=\sum_{k=0}^4 p_k\max(0,v_k-W).
\end{aligned}
$$

按 $v_k$ 从小到大累加概率，首次达到 0.99 的时刻就是模型中的 P99。这里枚举了全部五种情形，无需抽样。若想让 P99 也落在全命中的 $t_0$ 上，必须有 $h^4\ge0.99$，即单行命中率至少约为 99.749%。如果四张表总是一起命中或一起失效，就应从实际请求中统计联合分布。

:::

工程验证时，应在同一条请求上记录地址就绪、提交、下层完成、设备收到最后一行和算子实际使用的时刻。对齐 CPU 与设备时钟，再分别统计下层读取量和链路回传量。若行返回很快仍发生等待，应检查发出地址的时机。若并发上升时最后一行明显推迟，还需纳入背景流量、命中相关性和设备抖动。实验分位数只反映确定性服务时间与随机命中，线上 P99 需要用实际请求测量。

## 不同 AI 系统的存储架构

前面的实验可以单独调节一条链路的带宽。真正部署时，另一项任务也可能在用这条链路。训练刚写出一批状态，下一批样本就要进来。相机还在写下一帧，动作模型已经开始读权重。沿着这些同时发生的读写，找到它们第一次共用的端口，就能解释许多单独测试时看不到的等待。 下文按典型场景讨论边缘 dNPU 和端侧 SoC，实际设备也可以在边缘使用 SoC，或在端侧外接 dNPU。

### 云端训练

假设训练平时从不缺样本，每到保存 Checkpoint 时，GPU 却要停下来等下一批数据。即使写入已经放到后台，停顿也可能发生。GPU 在读写当前训练步的状态，节点在准备下一批数据，上一轮的状态还在向共享存储传输。三件事在软件中可以并行，经过的 Host Memory 和 PCIe 端口却可能重合。

在 @fig-sm-dgx 中选定左下方绿色的 GPU 0，分别向上、向下追踪。上方橙色方框代表 ConnectX-7 网络模组（Network Module），紫色细线标出了这一侧通往 CPU 0 的 PCIe 连接。继续向左上方看，四块 NVMe 接到紫色的 PCIe 交换芯片（PCIe Switches），蓝色的 BlueField-3 也接在这一侧。右半部的 GPU 4 到 GPU 7 则靠近 CPU 1。

![DGX B200 单节点系统拓扑。绿色方框为 GPU，底部为 NVSwitch，上方为 CPU、NVMe 和网卡 [[47]](#ref-47)](images/dgx-b200.png){#fig-sm-dgx .lightbox width=100%}

从 GPU 0 向下，成束的连线通向底部两颗青绿色的 NVSwitch。8 颗 GPU 都接入这一交换网络，训练时可以经此交换参数和梯度。对照硬件指南 [[47]](#ref-47) 的图例，紫色 PCIe 交换芯片和青色 NVSwitch 服务于不同的通路。即使 GPU 间交换没有拥塞，流向网卡或 SSD 的数据也可能在上半部排队。

**先看设备内存。** 以常见混合精度 AdamW 布局为例，BF16 权重和梯度、FP32 权重副本及两个 FP32 矩合计 16 Byte/参数。仅 LLMSys-50B 约 504.17 亿个 Backbone 参数的训练状态就要约 807 GB。乍看之下，图中节点的 1440 GB HBM 足够容纳它们。问题在于这份容量分属 8 颗 GPU。每颗 GPU 都要给本地分片、临时聚合的参数、Activation 和通信缓冲区留出空间。只要有一颗在聚合时超出容量，其他 GPU 上的空闲空间也无法直接补上。

**再看样本进入节点后的路径。** 节点用 8 块 3.84 TB NVMe SSD 缓存数据，两颗 CPU 合计配有 2 TB 内存。压缩样本从本地 SSD 读入 Host Memory，经 CPU 解码、拼批，再通过 PCIe 送到 GPU。假如缓冲区和目标 GPU 分属两颗 CPU，数据还会跨过处理器间互联。只有能直接交给 GPU 的数据块，才有机会通过 GDS 省去这次 host 暂存。

**本地没有命中的样本还要走存储网络。** 在 SuperPOD 的拓扑 [[48]](#ref-48) 中，可以从 @fig-sm-pod 右下方的高速存储（HS Storage）选一条路走到左下方的 B200-001。先沿黑色虚线到存储侧叶交换机 SLeaf-90，再沿橙线上行到脊交换机（Spine），从那里经计算侧的 SLeaf-01 下行到节点。

![DGX SuperPOD 存储网络。黑色虚线表示配置可变的存储接入，橙线表示 400 Gbps NDR，蓝绿色线表示 200 Gbps NDR。NVIDIA，原图 6 [[48]](#ref-48)](images/superpod.png){#fig-sm-pod .lightbox width=100%}

图例把黑色虚线标为 Varies。即使橙色链路每条都标着 400 Gbps，也不能据此推算共享存储的实际读速率。蓝绿色线路接到管理系统（Management），不应计入样本读取带宽。数据到达计算节点后，在文件系统、网卡和驱动支持时，还可以由网卡直接 DMA 到 GPU 内存，省去 Host Memory 中转。

假设 64 个节点各需在 0.5 秒内取得下一批 2 GB 输入，全部从共享层读取时需要 256 GB/s。若本地 NVMe 命中 75% 的输入数据量，共享层的读需求就降到 64 GB/s。节点仍须处理每批完整的 2 GB。此时即使存储网络有余量，解码线程、Host Memory 或 GPU 入口也可能限制吞吐量。

保存 Checkpoint 时流向反转。训练状态从 HBM 转入 Host Memory 或本地 NVMe 暂存，再经 NIC 写入共享层。若要求在 10 秒内保存 800 GB，写入窗口需要 80 GB/s。暂存完成后训练可以提前恢复，只有各分片和相应元数据都按恢复协议提交，才能把这一版计入可恢复进度。后台写出还可能与下一批样本争用相同的接口。

回到保存期间的停顿。可以分别记录训练恢复、各分片完成持久化、下一批样本到达 GPU 的时刻。如果训练很快恢复，随后几步却都在等样本，值得先检查后台写出与样本读取共用的端口。MLPerf Storage v3.0 [[49]](#ref-49) 分别测试训练供数与 Checkpoint，部署时还要观察两者重叠的那段时间。

### 云端推理

推理服务扩大并发时，权重可以在请求间共享，每条会话却要保存自己的状态。空闲显存逐渐用尽后，移走同样大小的一块数据，可能只在下一次请求到达时读回一次，也可能在每轮 Decode 都要读回。两种选择释放的容量相同，对生成速度的影响却很不一样。

看 @fig-sm-cloud 时要先区分物理尺度。(a) 是一块 GPU 模组，中央可以看到计算芯片和周围的显存封装。(b) 是整柜系统，包含多层计算和交换托盘。(c) 是一张带外壳的推理卡，底边的金手指接入服务器。三幅照片分别能帮助辨认封装、机架与板卡，不能把机柜总容量和一颗 GPU 的本地容量直接比较。

![云端推理硬件的三种形态。(a) NVIDIA H200 SXM 模组 [[50]](#ref-50)。(b) GB300 NVL72 机柜，Kvantech 产品图 [[51]](#ref-51)。(c) Qualcomm Cloud AI 100 Ultra 加速卡 [[52]](#ref-52)](images/cloud-hardware.png){#fig-sm-cloud .lightbox width=100%}

**把低频访问的数据留在 Host Memory。** 在独立 GPU 服务器上，模型从 NVMe SSD 读入后，可以在 CPU 的 DDR 中保留一部分数据，只把频繁使用的部分装入 GPU 本地的 HBM 或 GDDR。例如 @fig-sm-cloud (a) 所示的 H200 SXM [[50]](#ref-50) 有 141 GB HBM3E，CPU 即使再增加几百 GB 内存，也不会改变这颗 GPU 的本地容量。

这时可以用实验一的办法做一次反推。假设每轮计算留给预取的时间只有 1 ms，单向 PCIe 链路能持续交付 50 GB/s，那么一轮至多取回 50 MB。这个上限还假定地址早已确定，链路完全空闲。如果每轮都要读回一大块权重，增加 Host Memory 容量很难改善生成速度。若只有少数离散行需要取回，则要像实验二那样检查最慢请求能否赶上计算。

::: {.callout-note collapse="true" title="单设备驻留示例 · 192 GB HBM 与会话状态"}

以实验一的**单设备 192 GB** 配置另作估算，模型选用 LLMSys-50B。若把 N-gram 表留在 Host Memory，BF16 Backbone 占约 100.83 GB，运行时预留 16 GB。按参考模型的 KV Cache、递归状态和卷积缓存合计每条 32,768 Token 会话约 2.354 GB 计，最多容纳 31 条。第 32 条还差约 0.15 GB。若再给热点行划出 8 GB，逻辑上限降至 28 条。实际并发还需扣除分页、对齐与碎片损失。热点缓存是否值得保留，取决于它能减少多少次跨 PCIe 的等待。
:::

在离线推理中，FlexGen [[53]](#ref-53) 的[分块调度](images/flexgen.png)让多个批次复用一次搬入的权重，减少了跨接口传输量，但部分请求需要等待更久才能进入下一层。

**让多个 GPU 分担模型。** 如果把部分权重放在另一颗 GPU 上，执行到这一层时，可以把权重取回来，也可以把输入送过去。两种方案要跨互联传输的分别是权重和激活值，数据量可能相差很大。@fig-sm-cloud (b) 的 GB300 NVL72 [[54]](#ref-54) 把 72 颗 GPU 接入同一 NVLink 域。[机架布局](images/nvl72.jpg) 中间的 9 个交换托盘连接上下共 18 个计算托盘。

将机架中的一个计算托盘（Compute Tray）展开，就得到 @fig-sm-tray。上方大框内左右各有一颗 Grace CPU，每颗 CPU 配两颗 GPU。从左边的 GPU 0 发起读取，沿图中标出的 A、B、C 三条路径比较同一份权重放在不同位置时的访问开销。

![GB300 NVL72 单个计算托盘的存储拓扑。A 为本地 HBM，B 为配对 Grace 的内存，C 为对端 GPU 显存。依据 NVIDIA 参考架构图 2、3 绘制，省略 CPU 间互联与外设 [[54]](#ref-54)](images/gbtray.png){#fig-sm-tray .lightbox width=100%}

- **A，读本地显存（Local HBM）。** 沿紫色短线向下，GPU 0 直接访问自己的 Local HBM3e，无需其他 GPU 参与。
- **B，读配对 CPU 的内存（Grace LPDDR5X）。** 沿蓝线向上走 NVLink-C2C，到 Grace CPU 0 后再沿绿色连线读 LPDDR5X。GPU 1 也连接这颗 CPU，两个 GPU 同时取数时会共享 CPU 一侧的内存带宽。
- **C，读另一颗 GPU 的显存（Peer GPU HBM）。** 沿橙线向下离开计算托盘，经过交换托盘（NVLink Switch Trays），再向上到 GPU 2，由它访问自己的 HBM。虽然 GPU 0 和 GPU 2 同在一个计算托盘里，这次读取仍要经过外部交换网络。

同一份权重沿这三条路径到达 GPU 0，能用的带宽不同。Blackwell Ultra 的架构资料 [[1]](#ref-1) 给出每颗 GPU 本地 HBM3E 峰值 8 TB/s，NVLink 则是每颗 GPU 收发双向合计 1.8 TB/s。不能把后一个数当成单向远读带宽。走蓝色路径时，还得给 CPU 自身的访存和一致性流量留出余量。走橙色路径时，对端 GPU 也可能正在读同一组 HBM。

::: {.table-responsive}

| GPU 所需数据的位置 | 主要访问路径 | 需要核算的资源 |
|:--|:--|:--|
| A · 本地 HBM | 本地 L2 → HBM 控制器 | 本地 HBM 读写带宽 |
| B · 配对 Grace 的 LPDDR5X | NVLink-C2C → CPU 内存控制器 | C2C 带宽、CPU 同时访问 LPDDR 的流量 |
| C · 对端 GPU 的 HBM | GPU NVLink → NVLink Switch → 对端内存系统 | 发起端与接收端链路、交换路径、对端 HBM 负载 |

:::

Grace 与配对 GPU 支持一致性访问。统一虚拟地址方便程序找到数据，一致性机制约束各处理器看到的缓存内容，物理页的位置仍决定访问要经过哪条路径。若每一步都要远读同一分片，且本地能留出空间，提前复制一次就可能省下后续多次远读。若本地空间紧张，且输入和输出都远小于权重，就值得让持有权重的 GPU 完成这一层，再检查额外的同步会不会抵消收益。

**在片上交接中间结果。** 假设两个相邻算子先后使用同一块中间结果。若第一个算子把结果写回板载 DRAM，第二个再读进来，这份张量就会两次穿过片外接口。只要能在片上交接，便可同时省下一次写和一次读。

@fig-sm-cloud (c) 的Qualcomm Cloud AI 100 Ultra 推理卡 [[52]](#ref-52) 把 128 GB 板载 DRAM 与全卡合计最高 576 MB 的片上 SRAM 配合使用。前者提供模型驻留空间，后者用于复用权重块、激活值和部分和。能否省去上面的两次传输，要看生产者和消费者能否使用同一块片上空间，以及两次访问之间还有多少数据需要保留。把全卡 SRAM 加起来与一个张量比较，会高估单个计算核心可用的空间。

### 边缘 dNPU

把一个视觉模型从 CPU 迁到独立 dNPU 后，单个算子可能快了很多，处理一帧图像的时间却变化不大。一个常见原因是模型中间有个算子仍在 CPU 上执行。前一层算完要把特征图传回 host，后一层开始前又要把结果送回设备。此时，每帧跨接口传输的可能是两张很大的中间特征图，远多于最初的图像和最后的识别结果。

@fig-sm-dnpu 左边的 Host 框内，CPU 配置传输（CPU / DMA setup），CPU 一侧的内存控制器（Memory Controller）负责访问下方的 DDR 或 LPDDR。沿 PCIe / C2C 向右看，两种设备都有从 DMA 到 SRAM 再到计算阵列（NPU Array）的通路。差别在于，当前分块用完之后，下一块从哪里来。

![独立 dNPU 的两种存储组织。(a) 由设备控制器管理本地 LPDDR，(b) 主要使用片上 SRAM。PCIe 与 C2C 表示可选连接，箭头表示可能的数据交换](images/dnpu.png){#fig-sm-dnpu .lightbox width=100%}

在 (a) 中，设备内存控制器（Device MC）连着独立的 Device Memory · LPDDR。只要模型和工作区装得下，初始化时传一次权重，后续分块就可以从本地 LPDDR 调入 SRAM，每帧只需传入新图像、取回结果。

对应到 @fig-sm-hailo，顶部金手指连接主机，中间较大的方形封装标有 Hailo-10H，下方长方形封装是模组上的存储器件。具体容量需要查型号。M.2 Key M ET 的产品简报 [[55]](#ref-55) 列出 4 GB 或 8 GB LPDDR4/4X，主机接口为 PCIe Gen3 ×4。

![Hailo-10H M.2 模组。芯片下方可见独立存储封装，具体容量和接口以对应型号的产品简报为准 [[55]](#ref-55)](images/hailo10h.jpg){#fig-sm-hailo .lightbox width=80%}

加载时，驱动为编译后的模型建立传输缓冲区和设备映射，经 PCIe 把数据送入设备内存。执行时，本地控制器从 LPDDR 取出当前分块送往 SRAM。host 进程中的指针能否供设备使用，取决于地址翻译、映射和访问权限。换成 C2C 连接也需要核对这些条件。

因此，划分算子时要检查跨设备的边界在哪里。若将前述回退算子及相邻层一起放在同一侧，可以把传输边界移到特征图较小的位置。生成任务还要检查 KV Cache 能否跨调用留在设备端。同样大小的数据，在初始化时搬一次和在每个 Token 生成时都搬一次，对延迟和电量的影响相差很大。

再看 @fig-sm-dnpu (b)，DMA 和 SRAM 下方少了整条本地 DRAM 支路（Local reuse · no external DRAM）。Hailo-8 的产品说明 [[56]](#ref-56) 就指出，依靠片上存储即可运行。省下外部存储器和相关 I/O 后，执行计划必须让当前分块及中间结果适配片上空间。超出空间时，有的设备能分段装入，有的只支持按计划接收输入流。能否在运行中按需从 Host Memory 读取权重，还要看寻址、DMA 和运行时支持，单凭 PCIe 接口无法判断。

### 端侧 SoC

仍然跟踪同一帧图像。这次 ISP 与推理单元集成在同一颗 SoC 上，外部也只有一套共享的 LPDDR。若 ISP 写出的缓冲区正好能作为视觉编码器的输入，驱动只需在写入完成后把它交给编码器，就能省去整帧复制。但编码器读取这帧时，相机可能已经开始写下一帧。省下了跨设备搬移，两个单元却开始争用同一套内存。

沿 [QCS8550 功能框图](images/qcs8550.jpg) 中的相机、计算和视频处理单元追踪这帧数据，可以看到多个潜在的读写者。选型手册 [[57]](#ref-57) 列出的 4 × 16 bit LPDDR5/5X 接口由系统共用。CPU、GPU、NPU、ISP 与 Codec 可以各有缓存或专用缓冲区，需要访问外部内存时，请求经片上互联汇入内存控制器。

以相机送入视觉编码器为例，ISP 完成写入后，推理设备需要能映射同一组物理页、识别像素格式和行跨度，并在写入完成后再读取。Linux 的 dma-buf [[58]](#ref-58) 支持在驱动之间共享缓冲区，fence 用来协调异步工作，CPU 访问还需遵循相应的缓存同步协议。若模型要求另一种布局或精度，仍可能需要一次格式转换和新的输出缓冲区。**共享物理内存提供了 Zero-Copy 的条件，地址映射、数据格式和同步协议决定它能否实现。**

即使两个单元使用同一个缓冲区，读取也不一定发生在同一层。若生产者写入的缓存行可由一致性互联直接提供给消费者，就可能省去一次外部访问。如果两者之间只有共享的 DRAM，生产者仍须让写入对消费者可见，消费者再经自己的端口读回数据。省去一次显式复制与省去所有 LPDDR 流量是两件事。

要判断哪段流量会影响帧率，可以先分清模型加载与逐帧计算。@fig-sm-thor 顶部是散热器与风扇（Heatsink and Fan）。下方斜放的 T5000 模组 [[59]](#ref-59) 包含 SoC 和 LPDDR5X，左侧标出了 128 GB 容量与 273 GB/s 带宽。右侧的 1 TB NVMe SSD 引线指向更下面的载板。对照模组手册 [[60]](#ref-60) 的[系统框图，图 2-1](https://developer.nvidia.com/downloads/assets/embedded/secure/jetson/thor/docs/jetson-thor-series-modules-datasheet_ds-11945-001.pdf#page=13)，可以看到 SSD 位于模组之外。只要权重已装入内存并保持驻留，逐帧推理就不必再从 SSD 读取。

![Jetson AGX Thor 开发套件的散热器、T5000 模组、载板与 NVMe SSD。NVIDIA [[59]](#ref-59)](images/jetson-thor.jpg){#fig-sm-thor .lightbox width=100%}

把模组内部放大到 @fig-sm-thorchip。中间一列的三个 GPC 属于 GPU，下方标有 32 MB L2。右列 ACCEL 中的 HDR ISP 处理相机图像，VIDEO DECODE 和 VIDEO ENCODE 负责视频编解码。左列的 CPU 核心也有各自的 L2。

![Thor SoC 的 CPU、GPU、图像与视频加速单元，以及底部的系统缓存和 LPDDR5X 接口。NVIDIA 开发者论坛所载架构图 [[61]](#ref-61)](images/thor-soc.jpg){#fig-sm-thorchip .lightbox width=100%}

底部的 16 MB System Cache 和 256-bit LPDDR5X 标出了系统缓存与外部内存接口。图中左下角的 273 GB/s 对应整套 LPDDR5X 接口。图像写入、GPU 读取权重、编码器读取上一帧，凡是需要访问外部内存的流量，都要分享这一带宽。哪些请求会经过一致性处理，还需看内存子系统的实际路径。

NVIDIA 在模组手册[第 2.8 节 Memory Subsystem](https://developer.nvidia.com/downloads/assets/embedded/secure/jetson/thor/docs/jetson-thor-series-modules-datasheet_ds-11945-001.pdf#page=24) 说明了这些请求怎样汇合。@fig-sm-mss 顶部的四个入口分别强调 CPU 的低延迟（Low latency）、GPU 的吞吐量（Throughput）、相机输入的实时性（Real time）和视频编解码的连续传输（Streaming）。沿灰色箭头向下，它们先汇入 MSS Data Backbone，再由 MSS Hub 仲裁并通过 SMMU 做地址翻译。

![Jetson Thor 内存子系统的请求路径。按 NVIDIA 模组手册第 2.8 节绘制，简化了响应方向与特殊通路 [[60]](#ref-60)](images/mss.png){#fig-sm-mss .lightbox width=100%}

在内存控制器互联（Memory Controller Fabric）处，右边紫色支路通向一致性互联（Scalable Coherence Fabric）。需要 I/O 一致性处理的请求才走这条支路。沿主路向下，通道控制器（MC Channels）负责行调度和 DRAM 命令，底部绿色箭头表示请求分散到多个通道，最终经 DRAM I/O 访问 LPDDR5X。

这就给内存调度带来了矛盾。假如 GPU 的下一次读取正好命中已经打开的行，继续服务 GPU 有利于提高吞吐量。此时相机的输入缓冲区若已接近满载，再多等一会儿却可能丢帧。Thor 通过虚拟通道隔离不同类别的流量，为实时流提供带宽保障。要为这类流量设置合适的 QoS，得从缓冲区剩余空间和输入速率反推相机还能等多久。

以机器人上的四路 $1920\times1080$、30 帧/秒相机为例，按每像素 3 Byte 计算，仅写入图像需要约 0.75 GB/s。预处理再读一次、写出等大结果，合计约 2.24 GB/s。视觉编码器的多层特征、视频编码和 VLA 权重读取还会增加流量。即便省去跨设备复制，生产者写入和消费者读回仍可能分别访问 LPDDR。

每帧间隔约 33.3 ms。按 273 GB/s 峰值计算，即使把全部带宽分给一个任务，一帧也只能传约 9.1 GB。假如动作模型每帧重读 10 GB 权重，权重能放进共享内存，读取却赶不上帧周期。调度时可让视觉前端按相机帧率处理，动作模型按控制周期更新。结合 Jetson Linux 开发指南 [[62]](#ref-62) 中的内存频率管理机制，可以对照多路输入下的帧延迟、丢帧、内存控制器利用率和频率变化。这比单独测一次模型吞吐量更能识别共享带宽竞争。

## 总结与思考

模型装进了显存，计算单元仍可能等数据。开篇的矩阵乘能把片外输入流量降至原来的 $1/64$，靠的是同一批数在片上反复使用。若四个操作数落在同一个单端口 Bank，计算阵列又会在片内等。把这一点放大到整台机器，连续加载时要找出哪段接口最忙，随机查表时要找出哪次读取最晚完成。**判断一次优化有没有用，可以从正在等待的算子出发，沿它缺少的那份数据往回追。**

::: {.table-responsive}

| 系统 | 内存归属 | 数据搬移 | 带宽共享 |
|:--|:--|:--|:--|
| 云端训练 | 设备、节点与集群分层管理 | 读入样本，反向写出训练状态 | PCIe、网卡与存储网络 |
| 云端推理 | 本地显存、主存与对端显存 | 预取分块或对等读取 | 本地内存、C2C 与跨 GPU 互联 |
| 边缘 dNPU | host 与设备各自管理 | 装入模型，尽量就地复用中间结果 | 跨设备链路与本地端口 |
| 端侧 SoC | 共享 LPDDR，各有片上缓冲区 | 同步后交接共享缓冲区 | 实时流与计算竞争 NoC 和内存通道 |

:::

回到一帧图像的处理过程。若将一个算子迁到 dNPU 能节省 2 ms 计算时间，却因此多出两次各 1.5 ms、无法与计算重叠的传输，在其他条件相同的情况下，整帧反而慢了 1 ms。把同一算子移到共享内存的 SoC 上，若能直接交接原缓冲区，这两次传输就可能消失。此时还需要观察哪些请求在争用 LPDDR，才能判断相机能否按时交付下一帧？

::: {.callout-note collapse="true" title="配图、原图链接与实验代码"}

**可编辑图源**　[存储层次](images/tiers.drawio) · [SRAM 与 DRAM](images/banks.drawio) · [独立 dNPU](images/dnpu.drawio) · [Thor 内存子系统](images/mss.drawio) · [访问模式](images/access.drawio) · [Ampere 路径对照](images/ampere.drawio) · [旧版 DRAM 组图](images/products.drawio) · [四类接口](images/dram.drawio) · [服务器存储分层与数据通路](images/hierarchy.drawio) · [时空状态与访问](images/streams.drawio) · [模组复用](images/mux.drawio) · [HBM 剖面](images/stack.drawio) · [NAND 层级](images/flash.drawio) · [设备接口](images/devices.drawio) · [产品量级对照](images/scale.drawio) · [计算托盘](images/gbtray.drawio) · [控制器](images/controllers.drawio) · [DRAM 模组与器件](images/dram-family.drawio) · [存储设备](images/drives.drawio) · [云端推理硬件](images/cloud-hardware.drawio)

**原始例图**　下列各项先链接本地图片，括号内保留原始地址。NewMaxx 的 NAND 层级图用可编辑示意图代替。GB300 和 FlexGen 的本地版本分别取自 NVIDIA 技术文章和 ICML 论文。器件图用于辨认部件，具体规格以文末的产品文档为准。

- 芯片与缓存　[TechSpot · GA102 存储层次](images/ga102.jpg)（[原链接](https://images.openai.com/static-rsc-4/8tx6Alc0plOD0aX5cw9bUXI-i_PFZ9-1tL56n2AUWju9PbglQIjXyUMitgZFVCsDd8ClZ8Fkb5YC2a8C60Tvqm9f6J1sh4JGUV6rrJEW6W9IKZyGxCjpS1fiAh8TULbq6MEw2SSzqgD9EkZuxZgJ6GQKGdt1rNoRGnQOeX2ktb8?purpose=inline)）、[SoC Labs · SRAM 与计算单元](images/die-sram.jpg)（[原链接](https://images.openai.com/static-rsc-4/hx83h5YDTSJG8izQjgJ_I0SAATcesXTQKohoMPmxLD86S_Wt1O3vD466eEIsBqr4fKbNxZpVOeHmMguqvacdcGn7OG-HXNQ3pgs_cPUhjvEhBDT6s0GtSedZFq0AnuVPV_mca5O9xeLbepd8NBvBUKsyCT6lq5sJpcx0PhbR4RI?purpose=inline)）
- DRAM 器件　[Micron · DDR5 RDIMM](images/rdimm.jpg)（[原链接](https://images.openai.com/static-rsc-4/AzulFbEZbfw6V2TV_ibbm_NPDOej3CqjAbVmzADCTxb4m3mBbTgIjQFdQ6S8neVF9ZtCmQkMuUlcKpeO2QjzrdrzOETAU54PKqPdmlclv4-tyeOk9vs6NCIRRinb-FjRt2zTR5GFZ8BmEelqLixSssIr8WgBvj3DGYq1t0GXQKA?purpose=inline)）、[Micron · LPDDR5X](images/lpddr5x.jpg)（[原链接](https://images.openai.com/static-rsc-4/2UV0m6gAmfaMVpaghGs6_djyJupwbiyRr-8o9DVa1fI-XXF1nxqoENs47VkeAQipmWDR7Fe-r5HKNOSLiRXjXGJFhXfkMKu-Y_A7yA5RZ9f4Hswpwwq1VSNenah-YFz5Sc9A1RlDLwd7J3eFPDifByna3Eg6c1UfCsd6pXas1XY?purpose=inline)）、[Micron · GDDR7](images/gddr7.jpg)（[原链接](https://images.openai.com/static-rsc-4/xgUUchfCHphoTJ_ydImZZgMu19gTr1XJW_bJJ9Sr8kOPNV-_1gBiHoFr2Sw7w7N3riD5usdMCuMJrTA0cj2xz_kuQozs4Fi5WbznpJ3l_cwXlXF80iKWyeyb5iFked1Ey0X1reaD2tnhJraDyRD5ls4gra53wrm_dBVgReB7xJ4?purpose=inline)）、[Hardwareluxx · Micron HBM4](images/hbm4.jpg)（[原链接](https://images.openai.com/static-rsc-4/aAc_6-y7vZcs0qryEQE0CXl98sIJLjYLDVs9pYaF9LnhpkifnudHQmhnfY2S7TQHIFYXotHTN7NtgD7cMj6E8qEhVPsdrLT8hUIaC61f1iUyCBzz7pwo9wtEOYFqA_mLYxVmBK6BXvHP3RIynK8TytC1FPN3L5xOxpIrMr-Uq5A?purpose=inline)）
- 闪存与设备　[ComputerBase · 三维 NAND 单元](images/vertical-nand.jpg)（[原链接](https://images.openai.com/static-rsc-4/deB-tgni-66l6qkc0fW8hhU_8awv3cZQ9q1BBTV2sD3D1mI-1jaXefD5Vf4aBHjzvk-9zN3QwjSSvN9PXuOL_DozYU2qDf9pg30syBC_W-XthbIeiuFNxp-AMcTzknjvLDx2q-VqkKA-woVLg8kRX_lbA49SHwbnS__HdPE0s1E?purpose=inline)）、[Micron · 7450 SSD](images/micron-7450.jpg)（[原链接](https://images.openai.com/static-rsc-4/yG-bY2nSaxdXMMc3N9wX8LEkXEGek1AlZGK-YzO5jzb5NLXnXFm2LJTx_kluINu928sU_LFx8Y9QoR8YL43RjFEDqDje-AqAQjI-sNBOPb1kXN6jAxMfHong_MaQ4ByBCx1BhwqtcS1D3gLOk7KoffVSgr7J3Lb53n2zAIDTnBA?purpose=inline)）
- 服务器与推理　[Grace Blackwell Ultra 模组](images/gb300.webp)（[原链接](https://images.openai.com/static-rsc-4/KPgNqrA_b7M0b13roIAIgQA70qufrmHv60y3t0QR4mO7fEN7qwtrp8U65R58ZTeKsIRQsRS45HHIpFwCsRuoOjMWPcdrwXU0bEBjrEpdzqxfBcrvcm9PjfE4senuaWo1lIP35FaQN-vX6WofR6_0MLhxX6UA6UmVo0jRsdgcJ8U?purpose=inline)）、[DGX B200 俯视图](images/b200-top.jpg)（[原链接](https://images.openai.com/static-rsc-4/3j1QUaBwYlLNiJGPuXw4f9gthUFbYbQZh_abIX9kp0JlpU9kE6lZzVkCwS3Y1TWSs5zxYk-bT97Jr1Lv41t9bww_ZlIYcWC9JEKFrqpRceO8dF_Q1XE8m5MMUYi42P6CYrcb0aaAedF639p3-vnmY8c5-hrWvOCmz_YG7PH7J5Y?purpose=inline)）、[FlexGen 调度](images/flexgen.png)（[原链接](https://images.openai.com/static-rsc-4/D_cOYJkiqDq36lHmupysNdKNIz4leGnAErMo64xEIF9hQ_CcH7ne5GDnMeNdvhWu_fzGPnIxT-v-rIfWbBxeXdIOed0o_zU6DcYbIq8Wr6fgBbyKLrC-c6LSRN_boCIOdvXZutlkOfi46Bi3F4aQrwWzsKHQ9XXvVZC8qfz3dYc?purpose=inline)）
- 边缘模组　[Jetson AGX Thor 分解图](images/thor-alt.jpg)（[原链接](https://images.openai.com/static-rsc-4/KRiRa0qiuIy20kGEhiOEXEX4DbxLTkfnssRUmkVz_8u6bTiyIkHN64X3z-WGRp76PgSSESosfi7-WKPIgztvx-XutUhza59ZylfNNaijGnDfS-N3MgFELEDCc0potQGCN-Mz0w3oVeYq6L2YWdd8tg1mzKVO7lkmsJKcSEKZo5g?purpose=inline)）
- 存储阵列　[Huang、Lai · SRAM Memory Architecture，第 4 页](images/sram-macro.jpg)（[原链接](https://images.openai.com/static-rsc-4/a2S4khQQ5Q_rZZ-A1g9XYCRQ1-e_E2o8Hv7kevOklmfbLzO57Osu66vl6OdOssiXQZdD5YzEE78WiVasrjLoWASD8cHQ6t9ZULMxanW-rDSgPEopz-CHv8w6HtdUFe4hB4Wvesc_-otrqgkuiFy6EKu-0Fz3FfLFAFOK-F86tMA?purpose=inline)）、[RowClone · DRAM Chip Organization，第 11 页](images/rowclone.jpg)（[原链接](https://images.openai.com/static-rsc-4/Rawdhp26HhHH8q7aWXL55cLE876Q1XHqO0seLERx7ouFymlA090JeUY9TKoPBCAYaFYp5kj_XoOZmnpY3_UrKaL4UJdAod_Xp8Ws-wPSaJ7lk8vSBAN4_EJDNy27joCBEmyeSSzlDWp8u2sgL-m2698aFyE30ulXNYXFM-cOsaA?purpose=inline)）
- 云端设备　[H200 SXM](images/h200-sxm.jpg)（[原链接](https://images.openai.com/static-rsc-4/X_PXUu3ompIJZJNQQIVvfln0slZi6G12qryU2_LRJQo7rDJ3enFd-mFwYVGe8LU_h6jFhAszPVl8CBzi2v6SXP_sn44i50xj9udZdo3iucS-0xHNHsUhYKYZxy2GX0RvCYoOKL6UoDGtRP6oG0XvrlD7LO0ZMn4LFEICJgGOJYA?purpose=inline)）、[NVIDIA · NVL72](images/nvl72.jpg)（[原链接](https://images.openai.com/static-rsc-4/W7VNkQdlP6QIXmcda4aDpj0hpdg12xCMBFDDHiktbqWb4KDtTVX6U06EvYL7Av0fDQi9IrDa-xBY906aFEKzrP9OBtHnFHXvMJb00htiN9exhu7SOHz_YIJvyJ437Lwo4MWtwL8WLgwQbguUwkmZLpJu8yia_a5Pdkg9aoPnCek?purpose=inline)）、[Qualcomm · Cloud AI 100 Ultra](images/cloud-ai100.jpg)（[原链接](https://images.openai.com/static-rsc-4/qXrsM3B_9wl_wMp1kBEQNM-g4p8psQU0kxGTYG60L4yUqmBKlOz6YHjd7uMJ4E1geFJjgqKvYYGSAfiIDxhnIoYDi-EX4aXzsiGloi2L0ScB20H-K2i9nd2v5y9mdwCwPIpZ5nebEXXITxImrTWCKWLOeVokE0_MRsjOs_iwr2c?purpose=inline)）
- 端侧设备　[Hackster.io · Hailo-10H](images/hailo10h.jpg)（[原链接](https://images.openai.com/static-rsc-4/x3ZNiaU-cIzoCM2k5dLqOQJe08wUhNuptq05xkZ_3gYEmLXeALxGa4ZZ3T4a-RxRjxh_Y0znGw3Z3_GBj65JFlrWEnQG-fekqacjhgasZKLPCImXIRH9dSg4lARKSN60V9MoEblph4EM7i58T80zREV6iqnbwFDeWxZgvaR_dys?purpose=inline)）、[Qualcomm · QCS8550](images/qcs8550.jpg)（[原链接](https://images.openai.com/static-rsc-4/xBlaj_drzGF43xR0-aEQ5luoJ7JXvXW8hZMzx4W9-tMGK9-yOCQ7bCRyyMpW48xRtapJsEZoCztwOv38QBc3JNVSQ6w5iFneygLH5qN0bM_VwwCTLxS_GkpXwTW_l0aLeUe3ZDAhZAPc-UMdaiFLD5QXozuNtiswYhdKO5fpAHU?purpose=inline)）、[NVIDIA 开发者论坛 · Thor SoC](images/thor-soc.jpg)（[原链接](https://images.openai.com/static-rsc-4/3mHmzWJZ7mwwAgw_-q4zosqSGca8M4HK0ZQE7xEqYj9bDh8kICS7C_pSolMX3IOtmKw8dt4g1QTLLkR8mPxl1ItpeaJY91nc-PBZCY9w7tpBhirG9YhALkssyCjaCpr0UxAPbaM96hYfTW1niVzvBaEOu0oH4i8exfAvTXuKXV0?purpose=inline)）
- SRAM　[Cornell · OpenRAM](images/openram.png)（[原链接](https://images.openai.com/static-rsc-4/OqBjMThFTfY0Qnc8N6hiwfU7R1s049aNB0p64r3c0IuC9abbFqu9jSSXOgHtCLY7glkbEFHs1JngJFywnFK-SJykfF2n6yyWut0OFMQ_usOScYOcuYHzBiQhRnaQZ1ZQb_nR035p0ZIUEOURpltOxKrS3ee2cYU7l0JUauyIw0Y?purpose=inline)）、[Cerebras · PE](images/pe-banks.jpg)（[原链接](https://images.openai.com/static-rsc-4/uGobf-8yDnx09xonvRFUgRCmNZ99W-DFTiOmiNpB3jIgPReevQx3m_oPHao3tLJhqPUX1d3vMaKVI_Q4jFiRc-VA8X_bzZDmpX-eIGGKBAj7e2BhTzcNQB-gFx0wZwV8gi1kMQYmOB75inKWWcpLKJ5JJMRqE1UXaMl_1SnKcGQ?purpose=inline)）、[Untether AI · Memory Bank](images/speedai.jpg) [[63]](#ref-63)（[原链接](https://images.openai.com/static-rsc-4/oYde8sI4laOB1KtG3HG46bC9EsJBGiyE6aMz_OGODMjaIcInwXGp1BsYRvyF_qEGDma6OOMChQt-UyCWxkU1dsWR9Nq19iYfUqi4B4544qG1vbCUEpU660Ol3lugMQ4VCnLwX3anykFh4iAyLeN61ciY2J1l3_w2XJEUePaAGQw?purpose=inline)）
- DRAM　[Algorithmica · 列选择](images/row-path.jpg) [[64]](#ref-64)（[原链接](https://images.openai.com/static-rsc-4/OyHOfCtY445OB7USHQz1xtOsfwNh2pz9OHRvrME7lXVEnK2GplDTlQBAqu_xgmF8u6pnrf5tpKgLnae3Qwp7z3EwUFmn8i2tRZD8wkY7ZuOEN5--zsOjCKggXXo345WueR5FDz034qAEf8jiHOQuB4gMIJk8oncxfvaCo2btSSM?purpose=inline)）、[DRAM 层级](images/dram-rank.jpg)（[原链接](https://images.openai.com/static-rsc-4/wnYNfZcGqJAvC7SpmlyRDEY5ZfpaH1bkcyY9TWCq5_rWs159oDVq0ZvyClrJk6ydD6VnXqxf6S1onp3Q75Wk2o-JKVu3Zp36Rb-tTA3f0lQ1Eo272zOa3dGyvo7H7MPli_Uwfko49uqlms0lyZL_5H9qoGVDvggmAiuX8_Si4UA?purpose=inline)）、[SK hynix · DDR5 Die](images/ddr-die.jpg) [[65]](#ref-65)（[原链接](https://images.openai.com/static-rsc-4/kMyKtEG_MazCJB83KdYdzGfPyNvwBkpPRLV4h9977PsuJX9UYMlHAVF6A8NSShZZP4Wop1nBRDv0L7lirj5hOGo7aoAPMfNeJON5hq_SRvLydjUQDS6HSPTsklvHT8z53QUm5BTnF-M8vKoZMkQyyVWppq9RL4e-FxEYrWBTiR4?purpose=inline)）
- DDR　[DDR5 数据缓冲](images/dimm-db.jpg) [[66]](#ref-66)（[原链接](https://images.openai.com/static-rsc-4/MT9ZB9neDqOp38N0LQggAp9KRtR1XOtvVa1IE7XQoabyNM6SXVYiURwidIcBvQwfrV-piYE5q3QGkNPb53dfu_uWEdhtw9gmostkywD7EqEY11ctsVRvVZWRgH9nuRh8rhyXqJCVHn783i66FpqjrHHErrQLkUOqsEIvgmSnNXw?purpose=inline)）、[Lenovo · 复用](images/rank-mux.jpg) [[67]](#ref-67)（[原链接](https://images.openai.com/static-rsc-4/6Q4wUkhSg_VTdkdifrbxKvHCoA1J18mk7dlYnSZNsfhZ-8PRQfrdHdYuQGXuDzNl9Vmu2e_D8XVFuB5MvH7q3kyXLL3_9oz8DHobvgvxBNdyhhya5GnujXEbzrdX0ibsvg8aRLaEacaMl6tZbnPk-jJNfhTgRG2JU3ASaTD9Jos?purpose=inline)）、[澜起科技 · MDB](images/montage.jpg) [[24]](#ref-24)（[原链接](https://images.openai.com/static-rsc-4/h75G6wUUfJe94556VMoWju5Gs3XedbPLeWJXxs8ATSE8UVZiTuIwJm7q8phinXjmK584rJP9CgNkQL5YZmYUwpX6YEXrL02AV1C4VMNxjIN0cu0SZ8BCt70EKLk1-XQuQydzE-QuqJmSvwBCMjwFwtfuVjUd_i0bY90uAlmV-sY?purpose=inline)）
- LPDDR　[Grace 控制器](images/grace-mc.jpg)（[原链接](https://images.openai.com/static-rsc-4/Q11JW9Nj3c-DOKCM13svBLTBk7MJxszaZJJH2djnS1CGreo_PEXV5RLh5O2X9GB7jNYxMgImAJc7LBmYEBfzQePZ9zh04xxHagNdJoXbFB3Wii8CHfF2xCxSFLEcx3UjxhcUzoJMCO28rjuJwf31IpbyZXLFtaS-5ZgTQ4UiyCQ?purpose=inline)）、[SOCAMM2](images/socamm2.jpg)（[原链接](https://images.openai.com/static-rsc-4/Mo6knqbTyXhlZmS7fu4WZEQTlkx-w6sVYfFbsaSsKodDr3PNPodyK4DMCkurfpLnXbZNBeE_ploekK5Uzx-4884_gx1G0IFjz3kuDxkGyTVjvJKfNBl70U76rFpsL-bUbNRYkC2XcZjmRjjVE8Un7G4KJzsUnda9VNriMWKaAOM?purpose=inline)）、[Grace 双 CPU](images/grace-pair.jpg) [[68]](#ref-68)（[原链接](https://images.openai.com/static-rsc-4/u1ub-QtP9IkrPhg4NinyNn8yFZN6wt4Rzli9BJz8nt_iUVfEaSD3TRP7_HMZsO9BCSg7ecxjRiHjQelCai4JhpIJmohBFUfmOejtKUMtsNEhcb1Le1_PnOeu0KZQBX5-JF-EJwJkqv4vENGxAqCi05ip6prGx1M4FESOxLVKQrc?purpose=inline)）
- GDDR　[Palit · 显存 PCB](images/palit.jpg)（[原链接](https://images.openai.com/static-rsc-4/4Q33jAC_HtMESVK5Gx9Q7ZyIDPA76bIHQmpv2t5PPom6u2Dx3bLkjjSgi4kSzAQyJtGojBMQjVLkRfrJRdvtioJVbt7D-Gd65IcEX9sLXaB7yk6A8FGwOm7cPxp-FVGeJ-d9YMLqjwxjAOv9j4MJPKcBGkajp-_F6P30-nhLlWs?purpose=inline)）、[Micron · GDDR7](images/gddr-pair.jpg)（[原链接](https://images.openai.com/static-rsc-4/uBUfBO6hl8tOKzfkRhc5livi9LSyzFRJs1yq3_4q6iqTARnvospykmqgA5VUtfFpsScPU6lZHsJgvzGiRguOobK_cK0gwrgx6h8YoChEPEovCiTtsqWNVLftuI7YkanAH8a5R2S_AimPUf56vorlGQoSTWtatxHkvQqf7CfOwB0?purpose=inline)）、[GPU 封装周边布局](images/gpu-memory.jpg)（[原链接](https://images.openai.com/static-rsc-4/4lga5On1OCZEX66Eb2L6IEcT23fzTrPTdZE381zh21zGY0e8gN9r_50DLXbe1eNYWFXzZEKSTNAoT3B-qeCULtNZVRDY1LoP8bRrkWbnuIsdCuda_8eM8oG4Kwra9-X_QZQ3AlyG3OiEPIfqbTbfRqjeytus23SuxGMR9avEpgU?purpose=inline)）
- HBM　[Eliyan · 封装图](images/tsv.jpg)（[原链接](https://images.openai.com/static-rsc-4/4ecupdced2sihng0KOLgUBwPtqHx1j3hmAZjjda8xzaJ2QqZD_4Z0_xvTui9pbCAu00m2jXRrcRmRRqz-1Dl_Q7WRu7ysQ8IjboHDhj9o3xDVDMhbExiKugRCxDBycifAc608wLYWRCJK_llajBrUWeYUkuc9tp31sU0h1yrEXs?purpose=inline)）、[SK hynix · 16Hi](images/sk-stack.jpg)（[原链接](https://images.openai.com/static-rsc-4/KKuPtw00mefNhSgTpNU2dnygNsFYjx5HzxW2vCD-OemDuDpKvkgmXuOkFJErPx9RcSO0Vvke08dxacJfdXLSLz4FLwo7hnbvA9NFn_zjw1B356lyAf7HbfUYej8xVl0t7BcVO7z9djycRGSmbchSfxhxrf7Uu4NvEMdt3Z6FnVU?purpose=inline)）、[imec · 中介层](images/imec.jpg)（[原链接](https://images.openai.com/static-rsc-4/gL-y6qXuFbeg-iKXnygGxuQjWea96rHb3usyVaqhAd-RxsMR9YS6nhe_2pD5iNDliKEXozVKp3J-_6p_Q3K-P6i8S29JZaX6_oeXVGVEd61bYWNK_8l_FJ7DLBmiP5DEg8g7yMF9V9ZXT21wDU-DwcfLf07o0GvHT09SamFo88c?purpose=inline)）
- NAND　[NAND 垂直通道](images/v-channel.jpg)（[原链接](https://images.openai.com/static-rsc-4/bmMJuUL4sR0ng1C1tyhNYcfKLczcG3wk0F1PtAq1_5cpeFmZ_8r_0YHT2PNnMIcHCXCFGhCbP1epExExqWfDNB_-O2jB5UvDcXMhJEqyuMlKas3PT6oAgiMXWtWB9JPmfnbLa46f8g-vW4cvcoR8zoqkoA5NY0cXI_CcocdVQtM?purpose=inline)）、[NewMaxx · NAND 层级](images/flash.png)（[原链接](https://images.openai.com/static-rsc-4/_DfuOBtvoGvFwM_zXfTPePMU4HoSdD2mQALbgaelnq-pJJVRaTho1HvsqvU_B55VkkUgSgV-obypeshtXlXstNWda7GW1It2dfWEfpTD1Ni1XdkLbHcPi2FFrLI1E33vDj59hRz30PLug6ie-NK5xeihQXRVVH2LFN-wjulb1iM?purpose=inline)）、[TechInsights · 32 层剖面](images/techinsights.jpg)（[原链接](https://images.openai.com/static-rsc-4/-hCgOE6Vka3OWP4OE8NyYZ6aBtzYf-NDhLYuHj0cqUuglcB06KWI6xqVgpbPinyILAvJ5iK4l7v4gWKgvfI1z9VwYbjGAVGn9Vv4M3fW1M1OzO9JIfOSHMBLHsoe2EQJAOYTWm_JobN4XTtDsAFRiHSBtMYsiUJ_mqr4J_yAwAw?purpose=inline)）
- 存储设备　[Micron · 7450](images/micron-7450.jpg)（[原链接](https://images.openai.com/static-rsc-4/OlW6craakNNwnHOknEqZAIb2XC-A03VhoIKek3yoZAwF9Xln3Oppi73WC_pCt55OP2n_eIgwuNvVIv6iarT3dWmtBcOr2Ns2nRyC969rP7dY5DiCCiUTvGe9KXuDsqW_tRjDnQsydj7mfKzADfFMxZrm1uEzHWiLYNJ5z84Y74s?purpose=inline)）、[Micron · 9550](images/micron-9550.jpg)（[原链接](https://images.openai.com/static-rsc-4/ixoNrf0aPLYK9EXI_Nb0-IIBQwi8omqo3FZj-E4vTPJIgRpyo7tiGDPlTiFxXSLpOz3isrKc-WWtilDQc6An55-aiZpFsuGJL_0vsX68Cf0oqm5NFPO8CrhR0kwrMlp_UAnPBZJjQT6b8VdmCE1yMDhfPwOAbfhDGfCggKecWwY?purpose=inline)）、[Samsung · UFS 4.0](images/ufs4.jpg)（[原链接](https://images.openai.com/static-rsc-4/asFCXhCuDNQHQWwHMm-DRmd4PUWTIvlJEX0mQYG-J_xtXHDo1E6tbjL1EruBebhcnvbnQ6sOVqZUcjrSM0Ka0U5yvjgvidnhu_9XDsRd5j4sTErnS3XEKTDWiDnVWvOod5UMsffBEuPbwo54M0zfsCtLdbOnVNuvr5sm_GotVkk?purpose=inline)）
- 模组与封装　[Micron MRDIMM](images/mrdimm-pair.jpg)（[原链接](https://images.openai.com/static-rsc-4/TkN_4LiEiE2f5rX02GYYHs9s9ausc8TAUCqlVq3XtuqnncSG5GQvOCVjx5Sd_RjWd2GsqgikbfF09LC0gnHuLXYud16s02U7ceKqY-eTltUYO5vI7aNM9JqWdTLUEDSV9s9pcKJA1cQZF9CXv25gJbWLhXZZtYlJqaLrh5U5nH0?purpose=inline)）、[LPCAMM2](images/lpcamm2-module.jpg)（[原链接](https://images.openai.com/static-rsc-4/O5yOSeZJnWV2X_Pow-nLCWFpsMYrp9T5GFAg5Hme4SE2Yxg-JHRQp_AzjnlqKK5eNPu7U31z7t6Yr4ri6eoazJYY7mG-BhzNLHo4pTI4FckJgtqukbH-Nk-llx8w0A45t4BmyyLRT5hzUydjkhDS7DPCWEZjYOUTb-2dTsytVt4?purpose=inline)）、[LPDDR5X](images/lpddr5x-package.jpg)（[原链接](https://images.openai.com/static-rsc-4/B_cb27jvlhjM8jjEEClQOsagwRGZDpj3U9nx8qBl1PgGCIoNf-4SoEQ0Kem-O1bHTMPvBpYxH0Ene9HXYNwmcNWwcwCsmwor0s2YDFHnqAKPovvP2GaXIgPc-1AGiYcldxTephy1PJvqWs_fZlWx7bqlXxuYtRpuCObNq-f7mis?purpose=inline)）、[GDDR7](images/gddr7-package.jpg)（[原链接](https://images.openai.com/static-rsc-4/jh4OP8CPJk-MR-rFSvDC2dvbhKv9Op53QfECv-89pgX2eqWXciv3Dot2pF-99aufcHJZ5KGyxuv5FwXhXH1i0Tx0NsCYEBF1CF7qxMJZQHe_HQWjaitDObEtSVsVezm7n6SMRVmqk3oF6VUeGjMs0lZdL2PU-KNn4B4M-JwTYec?purpose=inline)）
- 固态存储　[Tom’s Hardware · Samsung 840 PRO](images/sata-board.jpg)（[原链接](https://images.openai.com/static-rsc-4/KuWrdMWfgUzP-8Tjk7-vK6RVpGvHvPqwCXki7lbRc5qtynz8Sf6laTrjlz45rfmlijSc7d37_34QtZDvKpzzRsIo4zlLoKOQhP_TlhfC2wqSwsdOyBwEqvxLbxYu6N5wMiatiI-jfTGenXsh8jeDVKgzbPbg7wOXdQRHpFhEpMw?purpose=inline)）、[Micron 7450 产品系列](images/7450-family.jpg)（[原链接](https://images.openai.com/static-rsc-4/fowfpGqW-pOSGVl7HvIOiBDNtjSZTYu8blOdyfxzTbl1nj0j7QDPNZpoJCbMiQVhXCOsi4LuQZeDgiCTt_DABSEjp_cPpJNx5orFVpORac4MsXv891waC6yYtdzR6wXbkj1zRlYMox5zq_wJEPgNBjHaFzrKx5XVa2_P0Fc3bic?purpose=inline)）
- 机架与板卡　[Kvantech · GB300 NVL72](images/gb300-rack.jpg)（[原链接](https://images.openai.com/static-rsc-4/4aOefyH2-oEnL2Zyc3RzwUAUVtEcED5eZlVIq3fRDKYTwJ0QIj2ZbUXm8yc5vL8AwTwhzn_8f_-oaBeSaIXLkwAx2spXC6aD9rfgrZpdLQNaayiTLH1nca87p1ziJCMOA7iJJpMuyHT0jKbc8Ptv8c5pvOntSJOI0u5aP77_gG4?purpose=inline)）、[Qualcomm · Cloud AI 100 Ultra](images/ai100-pair.jpg)（[原链接](https://images.openai.com/static-rsc-4/PVUtrM1xYhEAzeABjDeDUMqs8j-RBmiAbSFGNpsxPGGvf5viWOPgxkQ5Xanx1YlIhGu665eUXestgLXQZS0UwAHm-XImrHrVpJNo-zNdAKKgrFaKRvP6oM8iul-xMcT5kFsikaYNHZAc2sYkETUPW7jRNwBDJMd-OtOgvi_76fI?purpose=inline)）
- 结构对照　[旧版 DRAM 组图](images/products.png) · Micron 技术简报 [[69]](#ref-69) 的 [Grace Hopper 系统图，图 1](https://assets.micron.com/adobe/assets/urn%3Aaaid%3Aaem%3A5a10a15d-ae6c-40f9-8fc2-e522e7c6749f/original/as/lp-in-data-center-technical-brief.pdf#page=2) · [StorageReview 的 Samsung 840 Pro 拆解](images/ssd-pcb.jpg) [[70]](#ref-70)

**图源与署名**　以下厂商图和拆解照片的权利归原作者。组图中各分图等比缩放。论文与白皮书仅截取相应图区，保留原有图例。

- NVIDIA [[13]](#ref-13) 的 [Figure 1](https://developer.nvidia.com/blog/wp-content/uploads/2020/09/long-journey-through-memory-hierarchy-1.png)、[Figure 2](https://developer.nvidia.com/blog/wp-content/uploads/2020/09/journey-through-memory-hierarchy-1.png)，[[25]](#ref-25) 的 [Figure 3](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/image7-1.png)，[[1]](#ref-1) 的 [Figure 1](https://developer-blogs.nvidia.com/wp-content/uploads/2025/08/NVIDIA-Blackwell-Ultra-GPU-chip-png.webp)、[Figure 7](https://developer-blogs.nvidia.com/wp-content/uploads/2025/08/ConnectX-8-SuperNICs-png.webp)，以及 [DGX B200 系统拓扑](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-system-topology.png)、[SuperPOD 存储网络](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image9.png)、[Jetson AGX Thor 分解图](https://www.nvidia.com/content/nvidiaGDC/gb/en_GB/autonomous-machines/embedded-systems/jetson-thor/_jcr_content/root/responsivegrid/nv_container_copy/nv_container_1143095/nv_container_852351204/nv_image.coreimg.jpeg/1796836088235/jetson-thor-highlights-ari-1920x1080.jpeg)。
- Samsung 的 [950 PRO 第 12 页](https://download.semiconductor.samsung.com/resources/white-paper/Samsung_SSD_950_PRO_White_paper.pdf#page=12)和 [FDP 白皮书第 3 页](https://download.semiconductor.samsung.com/resources/white-paper/FDP_Whitepaper_102423_Final_10130020004613.pdf#page=3)。[840 Pro 电路板](https://www.storagereview.com/wp-content/uploads/2012/09/StorageReview-Samsung-SSD-840-Pro-Circuit-Board.jpg)来自 Mark Kidd，StorageReview，2012。Micron 产品图见 [[17]](#ref-17)，[9550 产品图](https://dmassets.micron.com/is/image/microntechnology/product-9550-e3-right-white%3A3-2-all-others?ts=1795121785329&dpr=off)按 Micron 图库 [[42]](#ref-42) 的使用条件保留完整画面。
- Cheng 等，[Engram 原图 2](https://arxiv.org/pdf/2601.07372v2#page=5)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。Sheng 等，[FlexGen，ICML 2023，PMLR 202](https://proceedings.mlr.press/v202/sheng23a.html)，[原图 3](https://proceedings.mlr.press/v202/sheng23a/sheng23a.pdf#page=5)，[PMLR 出版协议](https://proceedings.mlr.press/pmlr-license-agreement.html)。
- Jetson Thor 手册 [[60]](#ref-60) 的系统框图通过原文链接查看。内存子系统示意图依据第 2.8 节的技术描述独立绘制，论坛图单独列明出处。第三方产品图、课件与论坛插图的来源链接用于核对出处，转载授权以权利人的许可为准。
- Micron [产品图库及使用条件](https://www.micron.com/about/press/image-gallery/products-technology)允许在规定范围内完整署名使用图库照片，仅作等比缩放。该许可范围限于图库。Micron 白皮书与简报分别摘取 [Bank Group 图 1](https://www.mouser.com/pdfDocs/ddr5_new_features_white_paper.pdf#page=1) 和 [RDIMM 图 1](https://www.mouser.com/pdfDocs/ddr5_key_module_features_tech_brief2.pdf#page=1) 供结构对照。
- [SK hynix 新闻室使用条款](https://news.skhynix.com/en/terms-of-use/)对再发布有单独要求，展会内部模型直接链接原文。NAND 层级图按通用结构重绘，原始示例中的页大小、每块页数仅适用于特定器件。早期 32 层剖面与第八代 BiCS FLASH 按各自代际标注。
- 产品量级图左侧各点的圆半径随容量的对数线性增长，坐标由规格计算。实测对照依据 Graddon 等图 2 的 1,073,741,824 Byte 测试规模、Liu 等的 H100 DRAM 延迟分布及 Micron SOCAMM2 发布说明脚注 1。

**实验代码**　[模型与时间递推](labs/model.js) · [交互图表](labs/view.js) · [独立复算与检查](labs/verify.py) · [复现说明](labs/README.md)
:::

## 参考与引用

1. []{#ref-1}**技术文章** Kyle Aubrey、Nick Stam，[Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)，NVIDIA，2025
2. []{#ref-2}**技术文章** Cerebras，[Introducing Cerebras Inference: AI at Instant Speed](https://www.cerebras.ai/blog/introducing-cerebras-inference-ai-at-instant-speed)
3. []{#ref-3}**产品规格** AMD，[AMD EPYC™ 9654](https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9654.html)
4. []{#ref-4}**论文** Nathan Graddon、Aaron Jarmusch、Sunita Chandrasekaran，[Understanding NVIDIA Grace-Blackwell Unified Memory Through Placement-Controlled Microbenchmarks](https://arxiv.org/abs/2610.20354)，2026，arXiv:2610.20354，图 2
5. []{#ref-5}**论文** Changxi Liu、Yun Chen、Trevor E. Carlson，[DGNA: Dissecting GPU NUMA Architecture through Microbenchmarking and Data Analysis](https://arxiv.org/pdf/2607.19922#page=12)，2026，arXiv:2607.19922
6. []{#ref-6}**产品公告** Micron，[Micron Sets New Benchmark With the World's First High-Capacity 256GB LPDRAM SOCAMM2 for Data Center Infrastructure](https://investors.micron.com/news/press-release/2026/Micron-Sets-New-Benchmark-With-the-Worlds-First-High-Capacity-256GB-LPDRAM-SOCAMM2-for-Data-Center-Infrastructure-03-03-2026/default.aspx)，2026
7. []{#ref-7}**课程讲义** Christopher Batten、Jack Brzozowski，[ECE 5745 Tutorial 8: SRAM Generators](https://cornell-ece5745.github.io/ece5745-tut8-sram/)，2021
8. []{#ref-8}**IP 文档** AMD，[Versal Adaptive SoC Soft DDR4 SDRAM Memory Controller LogiCORE IP Product Guide · Memory Controller](https://docs.amd.com/r/en-US/ddr4_pl/Memory-Controller)，PG353
9. []{#ref-9}**IP 文档** AMD，[AXI High Bandwidth Memory Controller LogiCORE IP Product Guide · HBM Reordering Options](https://docs.amd.com/r/en-US/pg276-axi-hbm/HBM-Reordering-Options)，PG276
10. []{#ref-10}**控制器资料** Microchip，[Flashtec® NVMe® Controllers](https://www.microchip.com/en-us/products/storage/flashtec-nvme-controllers)
11. []{#ref-11}**技术文章** Mark Harris，[Using Shared Memory in CUDA C/C++](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)，NVIDIA
12. []{#ref-12}**论文** Vivek Seshadri 等，[RowClone: Accelerating Data Movement and Initialization Using DRAM](https://arxiv.org/pdf/1805.03502)，2018
13. []{#ref-13}**技术文章** Matthieu Tardy、Carter Edwards，[Controlling Data Movement to Boost Performance on the NVIDIA Ampere Architecture](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/)，NVIDIA，2020
14. []{#ref-14}**会议报告** Cerebras，[Cerebras Architecture Deep Dive](https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HC2022_Cerebras_Final_v02.pdf#page=9)，Hot Chips 34，2022
15. []{#ref-15}**技术插图** DRAM 디램 소자 동작 및 구성，[Rank、Chip 与 Bank 组织图](https://images.openai.com/static-rsc-4/wnYNfZcGqJAvC7SpmlyRDEY5ZfpaH1bkcyY9TWCq5_rWs159oDVq0ZvyClrJk6ydD6VnXqxf6S1onp3Q75Wk2o-JKVu3Zp36Rb-tTA3f0lQ1Eo272zOa3dGyvo7H7MPli_Uwfko49uqlms0lyZL_5H9qoGVDvggmAiuX8_Si4UA?purpose=inline)
16. []{#ref-16}**白皮书** Randall Rooney、Neal Koyle，[Micron® DDR5 SDRAM: New Features](https://www.mouser.com/pdfDocs/ddr5_new_features_white_paper.pdf)，Micron，2019
17. []{#ref-17}**产品资料** Micron，[Micron memory transforms how the world uses information](https://www.micron.com/products/memory)
18. []{#ref-18}**白皮书** Micron，[Pioneering the Next Generation of High-Speed Data Storage with Micron® MRDIMM](https://tw.micron.com/content/dam/micron/global/public/products/memory/dram-modules/mrdimm/documents/mrdimm-white-paper.pdf#page=3)
19. []{#ref-19}**产品图库** Micron，[Gallery - SOCAMM2](https://www.micron.com/about/press/image-gallery/products-technology/dram-modules/socamm2)
20. []{#ref-20}**产品资料** Micron，[GDDR7](https://www.micron.com/products/memory/graphics-memory/gddr7)
21. []{#ref-21}**技术简报** Micron，[Micron® DDR5: Key Module Features](https://www.mouser.com/pdfDocs/ddr5_key_module_features_tech_brief2.pdf)
22. []{#ref-22}**会议教程** Raghu Sreeramaneni，[Evolving Memory Architectures for AI](https://hc2026.hotchips.org/assets/program/tutorials/HC2026.MicronTechnology.RaghuSreeramaneni.v03.pdf)，Micron，Hot Chips 38，2026
23. []{#ref-23}**技术简报** Micron，[96GB Monolithic RDIMM](https://assets.micron.com/adobe/assets/urn%3Aaaid%3Aaem%3A1d27c113-b5b3-453e-ae2d-d14417e04aac/original/as/ddr5-96gb-monolithic-rdimm-technical-brief.pdf)
24. []{#ref-24}**产品资料** 澜起科技，[M88MR5DB01 (Gen1 DDR5 MDB)](https://www.montage-tech.com/Memory_Interface/DDR5_Server/M88MR5DB01)
25. []{#ref-25}**技术文章** Jonathon Evans、Ashraf Eassa，[Inside NVIDIA Grace CPU: NVIDIA Amps Up Superchip Engineering for HPC and AI](https://developer.nvidia.com/blog/inside-nvidia-grace-cpu-nvidia-amps-up-superchip-engineering-for-hpc-and-ai/)，NVIDIA，2022
26. []{#ref-26}**产品拆解** Carsten Frauenheim，[LPCAMM2 Is Finally Here, and It’s a Big Deal](https://www.ifixit.com/News/95078/lpcamm2-memory-is-finally-here)，iFixit，2024
27. []{#ref-27}**产品规格** Micron，[MTD32C20326N8FN023CV LPCAMM2](https://in.micron.com/products/memory/lpddr-modules/lpcamm2/part-catalog/part-detail/mtd32c20326n8fn023cv)
28. []{#ref-28}**产品拆解** iXBT，[Обзор видеокарты Palit GeForce RTX 5070 Ti GamingPro OC (16 ГБ)](https://www.ixbt.com/3dv/palit-geforce-rtx-5070-ti-gamingpro-oc-review.html)
29. []{#ref-29}**封装技术** SK hynix，[Advanced Memory Package Architecture](https://research.skhynix.com/research-areas/advanced-package/advanced-memory-package-architecture)
30. []{#ref-30}**产品报道** iPon，[Világrekorder HBM4-es memóriachip-szendviccsel jelentkezik az SK hynix: 48 GB-os kapacitás, 16 DRAM lapka, 2,9 TB/s](https://ipon.hu/magazin/cikk/vilagrekorder-hbm4-es-memoriachip-szendviccsel-jelentkezik-az-sk-hynix-48-gb-os-kapacitas-16-dram-la)
31. []{#ref-31}**产品展示** SK hynix，[“Overcoming Technological Limits Requires the Integration of Memory and Logic”: SK hynix Presents Vision at TSMC Symposium](https://news.skhynix.com/en/tsmc-technology-symposium-2026/)，2026
32. []{#ref-32}**技术文章** imec，[The history and future of DRAM architectures in different application domains – an analysis](https://www.imec-int.com/en/imec-magazine/imec-magazine-june-2020/the-history-and-future-of-dram-architectures-in-different-application-domains-an-analysis)
33. []{#ref-33}**白皮书** Samsung Electronics，[Samsung SSD 950 PRO — Upgrade to unmatched performance, power efficiency and endurance](https://download.semiconductor.samsung.com/resources/white-paper/Samsung_SSD_950_PRO_White_paper.pdf)，2015
34. []{#ref-34}**技术文章** KIOXIA，[Development of CMOS directly Bonded to Array (CBA) Technology for 3D Flash Memory](https://www.kioxia.com/en-jp/rd/technology/topics/topics-64.html)，图 4，原图 © 2023 IEEE
35. []{#ref-35}**技术文章** KIOXIA，[Flash Memory Matters: The Alphabet Soup of NAND Flash - From SLC to QLC and Everything in Between](https://blog-us.kioxia.com/post/2025/01/22/flash-memory-matters-the-alphabet-soup-of-nand-flash-from-slc-to-qlc-and-everything-in-between)
36. []{#ref-36}**技术文章** Micron，[First to market, second to none: The world’s first 232-layer NAND](https://www.micron.com/about/blog/memory/nand/first-to-market-second-to-none-the-worlds-first-232-layer-nand)
37. []{#ref-37}**白皮书** Samsung Electronics，[Introduction to Flexible Data Placement: A New Era of Optimized Data Management](https://download.semiconductor.samsung.com/resources/white-paper/FDP_Whitepaper_102423_Final_10130020004613.pdf)，2023
38. []{#ref-38}**产品资料** Samsung Semiconductor，[UFS 4.0](https://semiconductor.samsung.com/estorage/ufs/ufs-4-0/)，[Samsung Develops First UFS 4.0 Storage Solution](https://semiconductor.samsung.com/news-events/tech-blog/samsung-develops-first-ufs-4-0-storage-solution-compliant-with-new-industry-standard/)
39. []{#ref-39}**产品简报** KIOXIA，[e-MMC Managed Flash](https://americas.kioxia.com/content/dam/kioxia/shared/business/memory/mlc-nand/asset/productbrief/KIOXIA_e-MMC_Product_Brief.pdf)
40. []{#ref-40}**产品拆解** Tom’s Hardware，[Samsung 840 Pro SSD: More Speed, Less Power, And Toggle-Mode 2.0](https://www.tomshardware.com/reviews/840-pro-ssd-toggle-mode-2%2C3302.html)，2012
41. []{#ref-41}**产品资料** Micron，[7450 NVMe SSD](https://www.micron.com/products/storage/ssd/data-center-ssd/7450-ssd)
42. []{#ref-42}**产品图库** Micron，[9550 Product Line](https://www.micron.com/about/press/image-gallery/products-technology/ssd/9550)
43. []{#ref-43}**技术文章** Kingston，[SSD Power Loss Protection: How Hardware & Firmware PLP Prevent Data Loss](https://www.kingston.com/en/blog/servers-and-data-centers/ssd-power-loss-protection)
44. []{#ref-44}**产品规格** Micron，[Micron 9550 SSD Series Technical Product Specification](https://assets.micron.com/adobe/assets/urn%3Aaaid%3Aaem%3A8c1e2b9b-d81a-45f0-9a9f-8edcd6c23ec9/original/as/9550-nvme-ssd-tech-prod-spec.pdf)，Rev. A，2025
45. []{#ref-45}**技术文档** NVIDIA，[GPUDirect Storage Overview Guide](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)，v1.20
46. []{#ref-46}**论文** Xin Cheng 等，[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372v2)，2026，arXiv:2601.07372v2
47. []{#ref-47}**硬件指南** NVIDIA，[Introduction to NVIDIA DGX B200 Systems](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)，NVIDIA DGX B200 User Guide
48. []{#ref-48}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html)，NVIDIA DGX SuperPOD，DGX B200
49. []{#ref-49}**基准报告** MLCommons，[MLCommons Releases New MLPerf Storage v3.0 Benchmark Results](https://mlcommons.org/2026/09/mlperf-storage-v3-0-results/)，2026
50. []{#ref-50}**产品规格** NVIDIA，[NVIDIA H200 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h200/)
51. []{#ref-51}**产品图片** Kvantech，[NVIDIA GB300 NVL72 机柜](images/gb300-rack.jpg)，硬件配置见 NVIDIA 参考架构
52. []{#ref-52}**产品简报** Qualcomm，[Cloud AI 100 Ultra](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Prod-Brief-QCOM-Cloud-AI-100-Ultra.pdf)
53. []{#ref-53}**论文** Ying Sheng 等，[FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](https://proceedings.mlr.press/v202/sheng23a.html)，ICML 2023，PMLR 202，31094–31116
54. []{#ref-54}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，[GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)
55. []{#ref-55}**产品简报** Hailo，[Hailo-10H M.2 Key M ET AI Acceleration Module](https://hailo.ai/hailo-files/hailo-10h-m-2-et-product-brief-en/)
56. []{#ref-56}**产品资料** Hailo，[Hailo-8 AI Accelerator](https://hailo.ai/products/ai-accelerators/hailo-8-ai-accelerator/)
57. []{#ref-57}**选型手册** Qualcomm，[Application Processors Selection Guide，第 4 页](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/application-processors-selection-guide.pdf#page=4)，[QCS8550/QCM8550 Processors Product Brief，第 2 页](https://docs.qualcomm.com/doc/87-61717-1/87-61717-1_REV_A_QUALCOMM_QCS8550_QCM8550_PROCESSORS_PRODUCT_BRIEF.pdf#page=2)
58. []{#ref-58}**内核文档** Linux，[Buffer Sharing and Synchronization (dma-buf)](https://docs.kernel.org/driver-api/dma-buf.html)
59. []{#ref-59}**产品规格** NVIDIA，[NVIDIA Jetson Thor](https://www.nvidia.com/en-gb/autonomous-machines/embedded-systems/jetson-thor/)
60. []{#ref-60}**硬件手册** NVIDIA，[Jetson Thor Series Modules Data Sheet](https://developer.nvidia.com/downloads/assets/embedded/secure/jetson/thor/docs/jetson-thor-series-modules-datasheet_ds-11945-001.pdf)，DS-11945-001 v1.5，图 2-1、第 2.8 节
61. []{#ref-61}**架构图** NVIDIA Developer Forums，[Performance Benchmarking on Jetson Thor](https://forums.developer.nvidia.com/t/performance-benchmarking-on-jetson-thor/349494)
62. []{#ref-62}**开发指南** NVIDIA，[Jetson Thor Product Family](https://docs.nvidia.com/jetson/archives/r38.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html)，Jetson Linux Developer Guide，r38.4
63. []{#ref-63}**会议报告** Untether AI，[The Memory Bank](https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips_Boqueria_Presentation_v15.pdf#page=7)，Hot Chips 34，2022
64. []{#ref-64}**技术文章** Algorithmica，[AoS and SoA](https://en.algorithmica.org/hpc/cpu-cache/aos-soa/)
65. []{#ref-65}**产品报道** Notebookcheck，[SK Hynix releases details on the upcoming DDR5-6400 RAM standard](https://www.notebookcheck.net/SK-Hynix-releases-details-on-the-upcoming-DDR5-6400-RAM-standard.410879.0.html)
66. []{#ref-66}**技术插图** FPGA 技术网，[牛芯 DDR5 IP 取得突破性进展](https://images.openai.com/static-rsc-4/MT9ZB9neDqOp38N0LQggAp9KRtR1XOtvVa1IE7XQoabyNM6SXVYiURwidIcBvQwfrV-piYE5q3QGkNPb53dfu_uWEdhtw9gmostkywD7EqEY11ctsVRvVZWRgH9nuRh8rhyXqJCVHn783i66FpqjrHHErrQLkUOqsEIvgmSnNXw?purpose=inline)
67. []{#ref-67}**技术文章** Lenovo Press，[Introduction to MRDIMM Memory Technology](https://lenovopress.lenovo.com/lp2028-introduction-to-mrdimm-memory-technology)
68. []{#ref-68}**技术插图** Grace Superchip，[双 CPU 与 LPDDR5X 连接示意](https://images.openai.com/static-rsc-4/u1ub-QtP9IkrPhg4NinyNn8yFZN6wt4Rzli9BJz8nt_iUVfEaSD3TRP7_HMZsO9BCSg7ecxjRiHjQelCai4JhpIJmohBFUfmOejtKUMtsNEhcb1Le1_PnOeu0KZQBX5-JF-EJwJkqv4vENGxAqCi05ip6prGx1M4FESOxLVKQrc?purpose=inline)
69. []{#ref-69}**技术简报** Micron，[The role of low-power (LP) memory in data center workloads](https://assets.micron.com/adobe/assets/urn%3Aaaid%3Aaem%3A5a10a15d-ae6c-40f9-8fc2-e522e7c6749f/original/as/lp-in-data-center-technical-brief.pdf#page=2)
70. []{#ref-70}**产品拆解** Mark Kidd，[Samsung SSD 840 Pro Review](https://www.storagereview.com/review/samsung-ssd-840-pro-review)，StorageReview，2012
