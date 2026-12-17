<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.4 GPU 微架构 (DONE)

下面这个 CUDA Kernel 只做一件事。每个线程读三个 FP32 数，做一次浮点融合乘加，再写回一个结果。假设数组互不重叠，启动的线程总数恰好等于数组长度，下标在 `int` 范围内。

```cpp
__global__ void vector_fma(const float* A, const float* B,
                           const float* C, float* D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    D[i] = fmaf(A[i], B[i], C[i]);
}
```

一个 Warp 有 32 个线程。若全部参与，一次乘加要取 96 个源值，产生 32 个结果。它们在哪里等齐？一条指令发出时，需要立即有 32 个乘法器可用吗？如果下一条指令马上要拿这个结果做乘加，它又要等多久？

换成一条矩阵乘加指令，一个线程可能拿到四个输出，却连计算其中一个输出所需的输入都凑不齐。沿着这两种乘加从发射到写回的路径，可以看清 GPU 怎样让一组线程共享控制、怎样在执行单元之间分配数据，以及为什么矩阵计算最终需要一套专门的累加存储。

## SM 与指令执行微架构

先把线程编号、指令和执行硬件分开。编号决定谁负责哪一个元素，程序计数器决定下一步做什么，流式多处理器（Streaming Multiprocessor，SM）里的调度器则决定哪组线程能在这一拍开始下一步。

### SM Partition 与执行单元

@fig-gpu-index 将向量乘加分给三个 Thread Block，也称协作线程数组（CTA）。每块 256 个线程，块内编号从零开始。中间一块的线程 0 和最左一块的线程 0 执行相同的程序，前者处理 `D[256]`，后者处理 `D[0]`。把编号连续的 32 个线程编成一个 Warp，每块恰有八个 Warp。一个线程在 Warp 内的位置称为 lane。

![线程块内的局部编号和跨块的输出地址，改绘自 AISystem [[1]](#ref-1)](images/threads.png){#fig-gpu-index}

CTA 获得足够的寄存器、共享内存和 Warp 槽位后，可以在一个 SM 上驻留。@fig-gpu-chip 中央蓝色 L2 上下密排着计算簇，完整 GH100 设计有 144 个 SM，H100 SXM5 [[2]](#ref-2) 启用 132 个。如果只启动向量例子中的三个 CTA，即便每个块都满负荷工作，能同时分到工作的 SM 也至多三个。下面把视野缩到其中一个。

![完整 GH100 的计算簇、L2 和显存接口，NVIDIA Figure 3 [[2]](#ref-2)](images/gh100.png){#fig-gpu-chip}

放大 @fig-gpu-sm，顶部是共享的 L1 指令缓存，中间四个相似区域各有 L0 指令缓存、Warp Scheduler、Dispatch Unit 和 Register File。AISystem [[3]](#ref-3) 将这样的 SM Partition 称为 Sub-Core。沿着橙色调度器向下读，FP32 和 INT32 通路处理普通算术，Tensor Core 承接矩阵乘加，LD/ST 处理加载与存储，特殊函数单元（SFU）支持部分倒数、指数等近似运算。一个高级数学函数还可能需要多条普通算术指令。

![Hopper SM 的四个执行分区与共享资源，NVIDIA Figure 4 [[2]](#ref-2)](images/sm.png){#fig-gpu-sm width=80%}

分区让几组 Warp 可以同时被选择和推进。若把所有候选 Warp、寄存器读端口和执行单元集中在一处，每次选择和操作数路由都要面对更大的范围。将调度与寄存器资源分布在执行单元附近，可以缩小局部选择范围，代价是某个分区的空闲算力未必能为另一个分区排队的 Warp 所用。四个分区是这些具体 SM 的设计选择，不能从 Warp 宽度 32 推出分区数。

Hopper 这张图还可以用来做一次容量核对。每个分区标有 $16384\times32$ 位，合计 $4\times16384\times4=256$ KiB 的寄存器。底部另有 256 KiB 的 L1 数据缓存与共享内存组合资源。二者数字相同，用法却不同。线程通常用寄存器保存自己的地址和部分和，多个 Warp 可以通过共享内存传递一个输入块。Warp 被切换出去等待时，仍然占着它的寄存器。

### Warp 调度与指令流水线

跟踪开篇的乘加。编译器先把 CUDA C++ 的计算表达为 PTX 虚拟指令，再为目标架构选择机器指令，反汇编中常把后者称为 SASS。`fma.rn.f32 %d, %a, %b, %c;` 表示以最近偶数方式舍入的 FP32 融合乘加。实际程序还需要计算地址、加载和存储。下面用 **SASS 风格的教学序列** 表示关键依赖，省略地址生成、缓存修饰和指令控制字段，寄存器编号只在这个例子中有效。

```asm
LDG.E  R2, [R8]
LDG.E  R3, [R10]
LDG.E  R4, [R12]
FFMA   R5, R2, R3, R4
STG.E  [R14], R5
```

前三条都有独立的源地址，LD/ST 单元可以在第一笔数据返回之前继续接收后面的请求。`R2` 对应 32 个线程各自的值，一次访问可能分解成多个内存请求。第四条必须等三个源都能用。第五条虽然已经知道写到哪里，却还缺 `R5`。这里的依赖有两种典型情形，加载可能命中不同层级的缓存，返回时间不定；普通算术的结果可用时间通常更容易由编译器调度。

@fig-gpu-front 上半部画出一个 SM 的四个分区，下半部沿虚线放大 Sub-Core 1。先看浅黄色的 Warp Scheduler。指令缓冲区（I-buffer）保存候选指令，记分牌（Scoreboard）跟踪尚未解除的依赖。例如，等待 `R2` 的 FFMA 即使已经取到也不能发射。寄存器和同步条件满足后，还要有可接收指令的目标通路。下方的蓝色条带是寄存器文件，珊瑚色的 Operand Collector 负责收齐源操作数，再交给绿色的计算单元。右侧的访存指令经 MIO Queue 送往 LD/ST。图中把依赖检查、寄存器仲裁和结果转发画成逻辑模块，具体实现还可利用指令编码中的等待与停顿信息。

![从经典 SIMT 前端放大到单个分区的发射与供数，依据 AISystem [[1]](#ref-1) [[3]](#ref-3) 和 Hopper 框图 [[2]](#ref-2) 改绘。Bank 数和端口为示意](images/partition.png){#fig-gpu-front}

在 Nsight Compute 的调度统计 [[4]](#ref-4) 中，可以把一次选择分成三层。**Active** 表示 Warp 已驻留且尚未结束。**Eligible** 表示下一条指令的依赖、同步及相应发射条件已经满足。**Issued** 表示调度器这一次选中了它。已经发射的加载可以过很多周期才写回结果。

看 @fig-gpu-issue 中红框标出的第 3 拍。调度器没有发出新指令，W1 正在等屏障，W2 在等数据，但 W1 先前发出的 FFMA 却刚进入 FP32 第一级，W0 的加载也还在进行。第 5 拍加载与 W1 的计算都返回，图中假定允许同拍转发，W0 发射依赖该加载的 FFMA，W2 虽已就绪仍得等。第 9 拍，W0 的结果终于可供 STG 使用。这里把 W0 的另两项输入视为早已就绪，W1 的加载独立于它此前的乘加。

![按拍对齐的发射、寄存器读取、执行和写回。图内只列部分候选 Warp，空白表示未跟踪，拍数为教学假设](images/issue.png){#fig-gpu-issue}

从发射行看，一拍只能选一条指令。从纵向看，同一拍可以有好几条指令在不同级工作。即使 SM 上还有很多驻留 Warp，如果它们都等同一个屏障，发射端仍会空下来。反过来，某个 Warp 等待较长，只要其他 Warp 能填上这些时隙，等待就不一定体现在总时间里。

读真实反汇编时，可以先沿同名寄存器找依赖。NVIDIA 的 Binary Utilities [[5]](#ref-5) 在 `acos_main` 的 `nvdisasm` 输出中给出了下面这条机器指令。它属于官方示例，和前面的向量 Kernel 来源不同。

```asm
/*01a0*/  FFMA.FTZ R7, R4, R7, R4 ;
```

这里旧 `R7` 是源，新 `R7` 是目的，`R4` 又用了两次。`.FTZ` 涉及次正规数的冲零处理。仅仅认出 FFMA 还不够，数值模式、源寄存器是否重复、目的寄存器是否参与下一条运算，都会影响这段代码该怎样分析。

## CUDA Core 与操作数供给

CUDA Thread 是带有执行状态的软件线程，CUDA Core 是普通算术的硬件执行资源。一个线程可以先后使用整数、加载、浮点等多条通路，同一个浮点单元也可以先后处理不同 Warp 的数据。开篇的索引乘加和指针偏移可落到整数或地址运算指令，参与寻址的寄存器就绪后，LD/ST 才能向数据缓存提交请求。若整数与浮点通路能并行工作，提前计算下一轮地址就有机会与这一轮 FFMA 重叠。下面从一条 FFMA 进入浮点通路的时刻开始，分别核算计算时间和供数要求。

### CUDA Core 与浮点乘加

FFMA 是浮点融合乘加（Floating-point Fused Multiply-Add）。先看有限的正规 FP32 数，将其写为 $(-1)^s m\,2^e$，其中 $1\le m<2$。乘积的符号由异或得到，指数相加，两个含隐含首位的 24 位有效数相乘，精确乘积最多需要 48 位有效数空间。整数乘法器可以把一组移位部分积压缩后再相加。乘积还没有舍入到 FP32。

沿 @fig-gpu-fma 的右路看加数 $C$。它的指数与乘积指数之差决定哪一侧需要右移。对齐后，同号相加可能进位，异号相减可能消去多位高位，需要检测前导零并重新规格化。舍入逻辑利用保留下来的低位以及更低位是否非零的信息决定是否进一。舍入又可能引起指数变化。图里省略了零、无穷、NaN 和次正规数的特殊处理。

![FP32 融合乘加的等效数据通路。指数控制与有效数运算并行展开，框的个数不代表流水级数](images/fma.png){#fig-gpu-fma}

这条通路最重要的数值约束是只对最终结果舍入一次。以最近偶数舍入 $\operatorname{RN}$ 为例，IEEE 754 的两种计算 [[6]](#ref-6) 分别为

$$
\begin{aligned}
D_{\rm sep}&=\operatorname{RN}(\operatorname{RN}(AB)+C),\\
D_{\rm fma}&=\operatorname{RN}(AB+C).
\end{aligned}
$$

取 $A=1+2^{-13}$、$B=1-2^{-13}$、$C=-1$。三个输入都可以用 FP32 精确表达。乘积 $1-2^{-26}$ 若先舍入就变成 1，再减 1 得 0。融合路径保留了低位，最终得到 $-2^{-26}$。如果想在 CUDA 里做这组对照，分离路径可用 `__fmul_rn` 和 `__fadd_rn` 明确两次舍入，避免编译器将普通表达式收缩为 FMA。

计算通路可以同时容纳多条指令。设某一范围内所有浮点单元合计每拍可完成 $P$ 次标量 FMA，频率为 $f$ Hz，则峰值为 $2Pf$ FLOP/s。以 Volta [[7]](#ref-7) 为例，四个调度分区各有 16 条 FP32 算术通路，一个满 Warp 的 32 个标量操作可以分两拍覆盖。独立指令的发射间隔、这批数据占用算术通路的时间、同一累加链再次使用结果的时间是三个量。Volta 调优指南给出的核心 FMA 依赖延迟为 4 拍。

考虑固定做 64 条 FFMA。第一段每次都读刚写过的 `x`，第二段每轮轮流更新四个结果，各循环 16 次。两段完成相同条数的乘加，数学结果属于不同的递推。为了让计时有效，调用者必须消费所有结果。

```cpp
for (int i = 0; i < 64; ++i)
    x = fmaf(x, a, b);

for (int i = 0; i < 16; ++i) {
    x0 = fmaf(x0, a, b);
    x1 = fmaf(x1, a, b);
    x2 = fmaf(x2, a, b);
    x3 = fmaf(x3, a, b);
}
```

在一个 Warp 内，设有 $p$ 条独立累加链，依赖延迟为 $L$ 拍，目标通路每隔 $J$ 拍最多接收一条 Warp 指令。每条链每 $L$ 拍最多贡献一条，于是指令级并行（ILP）给出的稳态上限为

$$
\mathrm{IPC}\le\min(1/J,\ p/L).
$$

下面先把独立链数从 4 改到 1。设 $L=4,J=1$，单链在第 0、4、8 拍发射。四链可以占满第 0 至 3 拍，轮回到第一条链时结果刚好可用。再把发射间隔调至 2，达到该通路的上限只需两条链。

<iframe src="labs/lab.html?ilp" title="FFMA 依赖链与寄存器预算" width="100%" height="860" style="border:0"></iframe>

默认四链的第 64 条指令在第 63 拍发出，第 67 拍完成，因此含排空的平均值是 $64/67$ 条每拍。再增加链数并不会突破每拍一条的限制。底图却会出现一次跳变，基础开销 60 个寄存器加上四个累加器正好是 64，再多一条链就可能少放一块。这个跳变来自整数分配，实际还要核对编译器分配和硬件粒度。

### Register File 与 Operand Collector

假设 `FFMA R0, R1, R2, R3` 的 32 个 lane 全部活跃，三个不同的源和一个目的都是 FP32 寄存器。逐个数出指令要求的操作数，一次 Warp 乘加有

$$
\begin{aligned}
Q_{\rm read}&=32\times3\times4=384\ \mathrm B,\\
Q_{\rm write}&=32\times4=128\ \mathrm B,\\
I_{\rm FFMA}&=\frac{32\times2}{384+128}
=0.125\ \mathrm{FLOP/B}.
\end{aligned}
$$

如果每拍都接收一条这样的指令，稳态就要每拍交付 384 B 源值并接走 128 B 结果。这是**指令接口的逻辑需求**。刚产生的结果若能通过旁路交给下一条指令，可以省下一次重新读取。几条指令重复使用相同源时，操作数复用缓存（Operand Reuse Cache）也可以暂存最近用过的源值。两种机制都可能使物理寄存器文件的访问量低于按指令逐项相加的结果。

寄存器文件很大，给每个存储单元都提供许多并发读写端口会增加面积和布线代价。分成多个 Bank 后，不同 Bank 可以同时服务请求。若几个源争用同一 Bank 的有限端口，仲裁逻辑只能分批读取。Operand Collector 可以为待执行指令保存各个源槽及其有效位。先到的值留在槽里，待剩余请求满足后，再把一组完整操作数交给执行通路。

Jia 等对 V100 的微基准 [[8]](#ref-8) 发现，改变 FFMA 源寄存器编号的奇偶组合会改变冲突行为，并提出按编号模 2 分 Bank 的解释。@fig-gpu-rf 按这一观察搭建一个等效模型，每个 Bank 每轮可给同一个 lane 提供两个 32 位值，暂时关掉复用和转发。左侧 R2、R4、R6 全在偶数 Bank，第一轮只能取两个。右侧把一个源换到 R3，三个槽就能在一轮内填满。

![寄存器 Bank、读端口和操作数槽。依据 V100 微基准 [[8]](#ref-8) 构造的两个对照](images/collector.png){#fig-gpu-rf}

这个实验能支持特定架构上冲突模式的推断，不能据此确定 Hopper 的端口数量。前端的记分牌关心生产指令的结果是否已就绪，收集器关心已经就绪的值能否及时送到，两者都可能使算术管线断粮。还有第三个约束，寄存器总量决定能放下多少并发工作。

硬件能从多少 Warp 中选择，受驻留资源限制。记每块有 $T$ 个线程，$W_{\rm CTA}=\lceil T/32\rceil$。如果每块实际分配 $R_{\rm CTA}$ 个 32 位寄存器、$S_{\rm CTA}$ 字节共享内存，那么各项预算都要容得下整数个块。在暂不考虑集群和分区限制时，

$$
\begin{aligned}
B_W&=\left\lfloor W_{\max}/W_{\rm CTA}\right\rfloor,\\
B_R&=\left\lfloor R_{\rm SM}/R_{\rm CTA}\right\rfloor,\\
B_S&=\left\lfloor S_{\rm SM}/S_{\rm CTA}\right\rfloor,\\
B_{\rm resident}&=\min(B_{\max},B_W,B_R,B_S),\\
\mathrm{Occupancy}_{\rm theoretical}
&=\frac{B_{\rm resident}W_{\rm CTA}}{W_{\max}}.
\end{aligned}
$$

以计算能力 9.0 的 H100 [[9]](#ref-9) 为例，每 SM 最多 32 个 CTA、64 个 Warp、65536 个 32 位寄存器，最大共享内存配置为 228 KiB。CUDA 每块保留 1 KiB，用户每块最多申请 227 KiB。下方按每线程 $r$ 个寄存器估算 $R_{\rm CTA}=Tr$，共享内存计入保留量。硬件实际还要按粒度取整，超过默认静态容量的配置需要动态共享内存和相应的显式授权。

<iframe src="labs/lab.html?occ" title="寄存器与共享内存的理论驻留热力图" width="100%" height="580" style="border:0"></iframe>

沿 64 KiB 那一行读。每块 256 个线程，$r=96$ 时寄存器只够两块，共享内存够三块，最终驻留 16 个 Warp，理论 Occupancy 为 25%。把 $r$ 降到 64 后寄存器够四块，实际受共享内存限制只能放三块，升到 37.5%。继续压缩寄存器已经无助于驻留，还可能把临时值溢出到局部内存，增加加载和存储。

对于很小的 Grid，还要检查有没有那么多 CTA 可放。比如固定每块 64 行、每行带 32 个列块，256 行到 257 行会使 CTA 数从 128 跳到 160。若 132 个 SM 各只能放一块，就会多出一波尾块；能各放两块时，单凭数量就解释不了同样的时间跳变。下面讨论矩阵指令时固定一个 Warp 的工作，先将这种全芯片效应排除。

## Tensor Core 计算原理

标量乘加每次接收一对乘数和一个旧值。矩阵乘法中，同一个乘数会在多个点积里重复出现。如果执行接口能一次看到一整块计算，许多重复的源值就有机会在计算单元内部传递。

### 从标量 FMA 到矩阵 MMA

从 Volta 第一代 Tensor Core 的 $4\times4\times4$ 运算模型 [[10]](#ref-10) 开始。矩阵乘加（Matrix Multiply-Accumulate，MMA）计算 $D=AB+C$。先只取 @fig-gpu-matrix 中 A 的青绿色首行与 B 的紫色首列，配上 C 左上角的旧值，就能得到左上角的一个输出。

$$
\begin{aligned}
D_{00}={}&C_{00}+A_{00}B_{00}+A_{01}B_{10}\\
&+A_{02}B_{20}+A_{03}B_{30}.
\end{aligned}
$$

![FP16 输入与 FP32 累加的四阶矩阵乘加，改绘自 AISystem [[10]](#ref-10) [[11]](#ref-11)](images/matrix.png){#fig-gpu-matrix}

要得到 $D_{01}$，把 B 的第 0 列换成第 1 列，A 的第 0 行可以原样保留。要得到 $D_{10}$，则能保留刚才的 B 列，换入 A 的第 1 行。将这两个方向同时展开，整个输出为

$$
D_{ij}=C_{ij}+\sum_{k=0}^{3}A_{ik}B_{kj},
\qquad 0\le i,j<4.
$$

一共 16 个输出，每个输出做 4 次乘加，即 64 次标量乘加、128 FLOPs。也可以换个次序计算。先把所有部分和设为 $P_{ij}^{(0)}=C_{ij}$，固定一个 $k$，取 A 的一列和 B 的一行做外积。@fig-gpu-array 上方只需四个 B 值，左侧只需四个 A 值，阵列内就有十六处可以同时更新。

![单个归约下标的外积展开。横向传递 A，纵向传递 B，每个乘加单元下方的蓝格保留本地部分和](images/array.png){#fig-gpu-array}

以左上格为例，第一次用 $A_{00}B_{00}$ 更新，第二次用 $A_{01}B_{10}$ 更新，四轮后得到 $D_{00}$。若每个格子有本地累加器，部分和可以一直留在那里。若计算资源较少，也可以用同一组乘法通路分时更新不同的输出。图中箭头表示数据共享关系，没有规定各格之间是否逐拍移交。

对 $M\times N\times K$ 的 MMA，A、B 共有 $MK+KN$ 个不同输入，$MNK$ 次乘法一共引用 $2MNK$ 次乘数。于是每个乘数平均被使用

$$
\overline R=\frac{2MNK}{MK+KN}
=\frac{2MN}{M+N}
$$

次。这里把一次乘法的两个输入分别计数，不含 C、D。四阶例子得到 4。若 $M=1$，即便 $N$ 很大，平均值也不到 2，因为每个 B 元素只用一次。矩阵执行单元能够利用的复用程度取决于输出的两个维度。只增加归约长度 $K$，会延长部分和的寿命，却不会增加每个 A 在列方向的复用次数。

### 矩阵乘法阵列与部分和累加

把视野从整个阵列缩回一个点积。@fig-gpu-dot 为同一输出并列安排四路乘法。每一路先在有效数乘法器内部合并移位部分积，得到一个带符号和指数的乘积。接下来还要把四个乘积相加。这一次归约面对的是不同浮点数，不能把它们的有效数直接交给同一个整数加法树。

![一个点积的等效并行乘法与分层归约。C 在末级参与累加，图示为一种可行组织](images/dot.png){#fig-gpu-dot}

例如四项乘积为 $1,2^{-3},-1,2^{-10}$。若共同指数取 0，第二项和第四项的有效数要分别右移 3 位和 10 位。让每项保留足够低位，前两项和后两项分别相加，再合并，可得 $2^{-3}+2^{-10}$。假如硬件对齐窗口只保留到小数点后第八位，第四项会过早消失。最后即使用 FP32 保存结果，也不能找回已经丢掉的贡献。这里的八位是为说明误差来源选择的假设。

一种做法是每层使用浮点加法器，各自对齐、规格化和舍入。另一种做法是先比较一组指数，统一对齐后在较宽的定点通路中归约，到组边界再规格化。旧累加值可以参与共同对齐，也可以像图中那样在末级另作对齐和相加。后者若在归约出口收窄精度，抵消时就可能产生与前者不同的低位。Sun 等 [[12]](#ref-12) 通过构造特殊输入研究了不同矩阵指令的数值行为。测试能区分某些计算顺序和舍入假设，不能唯一还原门级电路。

[5.2 的数值格式](../02-NumericFormats/section.qmd)决定这些通路要保留什么。FP16 与 BF16 都占两个字节，BF16 将更多位用于指数，乘积之间可能出现更大的指数差。FP32 累加可以减轻长归约中反复把部分和写回低精度的损失。采用带块尺度的低精度输入时，还要让每组乘积关联正确的尺度。若归约块的尺度不同，就不能先把各块的未缩放整数结果直接相加，再随便选一个尺度还原。

@fig-gpu-reduce 把独立输出按到达时间错开。沿红框看第 5 拍，第一条在写回，第二条在累加，第三条在合并部分和，同时还有新输入在读。此时读操作数和写结果发生在同一拍，正是提高算术吞吐会增加寄存器端口压力的原因。若所有行都改为更新同一个 $D_{00}$，下一行就必须等上一个累加值可用，原有排法可能失效。

![独立点积的重叠执行，参考 AISystem [[11]](#ref-11) 的并行流水示例。六个逻辑阶段各取一拍，仅用于对照](images/reduce.png){#fig-gpu-reduce}

由此可以区分三个问题。MMA 规定更新哪些元素；输入可以广播、经寄存器交换网络分发，也可以在相邻计算单元间逐拍传递；乘法器还可以在多个周期中重复使用。只有知道数据在何处寄存、如何按拍传递，才能判断某个实现是否采用脉动阵列。仅凭 $16\times8\times16=2048$ 次乘法，既推不出芯片中有 2048 个物理乘法器，也推不出它们怎样连接。


## Tensor Core 指令与线程映射

在程序里，“一块矩阵”可能同时指 CTA 的输出范围、一个 Warp 持有的片段，或一条指令更新的元素集合。先看代码在哪一层规定了形状，再追踪一个具体元素由哪些线程提供。

### WMMA、MMA 与机器指令

CUDA 的 Warp Matrix Multiply-Accumulate（WMMA）接口 [[13]](#ref-13) 让程序员声明矩阵角色、形状、类型和内存布局。下面用一个完整 Warp 计算一个 $16\times16$ 的 FP32 结果。两个输入均为 FP16，A 行主序，B 列主序，输出行主序，初始累加值为零。

```cpp
#include <mma.h>
using namespace nvcuda;

__global__ void tile_half(const half* A, const half* B, float* D) {
    wmma::fragment<wmma::matrix_a, 16,16,16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16,16,16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16,16,16, float> d;
    wmma::fill_fragment(d, 0.f);
    wmma::load_matrix_sync(a, A, 16);
    wmma::load_matrix_sync(b, B, 16);
    wmma::mma_sync(d, a, b, d);
    wmma::store_matrix_sync(D, d, 16, wmma::mem_row_major);
}
```

这段代码按 `<<<1,32>>>` 启动，三个指针都要满足 256 位对齐。参数 16 表示相邻行首或列首之间隔了 16 个元素。对 `half`，这个间距必须是 8 个元素的整数倍，对 `float` 则是 4 个。各 lane 要用一致的参数共同进入相应操作，不能只让选中的几个线程调用 `mma_sync`。每个线程都声明了 `a,b,d`，它们合在一起才是完整矩阵。WMMA 没有承诺不同目标架构使用相同的内部元素布局。

换到 PTX 层，下面选择 **BF16 输入、$16\times8$ 输出** 的另一条路径。它有明确的片段约定，适合逐个元素研究。它和上面的 WMMA 例子既有形状差异又有类型差异，两段代码各自独立。

PTX 指令集 [[14]](#ref-14) 用 `m16n8k16` 指明一次更新的三个维度。下列指令中的花括号表示每个线程提供的寄存器组，省略了声明和装载。每个线程带来 4 个打包的 A 寄存器、2 个打包的 B 寄存器，每个寄存器容纳两个 BF16。全 Warp 合起来刚好是 $32\times8=256$ 个 A 元素和 $32\times4=128$ 个 B 元素。

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
    {d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {c0, c1, c2, c3};
```

`mma` 表示矩阵乘加，`sync` 要求参与线程会合，`aligned` 约束 Warp 内线程一致地执行同一条指令。这里的 `aligned` 不能替代内存指针的字节对齐要求。`row.col` 规定 A、B 的片段布局，最后的 `f32.bf16.bf16.f32` 依次描述 D、A、B、C 的类型。C 和 D 可以共用同一组读写寄存器，此时旧值被消费后，下一轮直接使用新部分和。

以 Ampere 上一种 BF16 输入、FP32 累加的映射为例。@fig-gpu-tiles 从左向右每次放大右上角的深蓝色区域。第一幅只画出输出的前四个 CTA 列块，深蓝色覆盖一个 $128\times128$ 块。第二幅把它分给四个 Warp，每个 Warp 负责 $64\times64$。第三幅的每个小格才对应一次 `m16n8k16` 指令在输出平面覆盖的范围。最右边放大一个片段，深绿色标出 lane 0 持有的四个累加值。

![从输出块到 Warp 的 MMA 输出片段。各层独立缩放，归约维垂直于输出平面](images/tiles.png){#fig-gpu-tiles}

把指令数乘回来。一个 Warp 覆盖 $(64/16)(64/8)=32$ 个输出片段。每轮归约宽度 $B_K=64$，每个片段还要更新 4 次。四个 Warp 合计发出 $4\times32\times4=512$ 次 Warp 级 MMA，每次做 $2\times16\times8\times16=4096$ FLOPs。乘积恰好等于 $2\times128\times128\times64$。这个核对能发现漏算某个维度的错误，却不能把 512 当成执行周期数。

机器指令要由编译目标确定。Sun 等 [[12]](#ref-12) 在 A100 上对 BF16 的 `m16n8k8` 和 `m16n8k16` 分别观察到了 `HMMA.1688.FP32.BF16` 和 `HMMA.16816.FP32.BF16`。换目标、换精度或使用更高层 API，都可能改变展开方式。读反汇编时，先定位具体 Kernel 和循环体，再看以下指令族。

|源码或 PTX|常见 SASS 助记符|在硬件上查什么|
|---|---|---|
|`fmaf`|`FFMA`|FP32 源与累加结果是否有依赖|
|全局加载、存储|`LDG`、`STG`|LD/ST 的地址和数据寄存器|
|普通共享加载|`LDS`|SMEM 中的行距与访问宽度|
|`ldmatrix`|`LDSM`|参与寻址和接收片段的线程|
|`cp.async`|`LDGSTS`|全局到共享的拷贝是否绕过数据中转寄存器|
|半精度系列 `mma.sync`|`HMMA` 等|形状、输入精度和累加寄存器组|

以 SM80 为例，可以将[配套 CUDA 源码](labs/bench.cu)编译到两层表示。下面的命令与 [CUDA Binary Utilities](#ref-5) 中的工具分工对应。`-lineinfo` 保留源码行信息，`-Xptxas=-v` 可检查寄存器分配及是否发生溢出。表中列出的是查找线索。本节源码尚未在 SM80 上编译，具体机器指令以目标环境的反汇编为准。

```bash
nvcc -std=c++17 -O3 -arch=sm_80 -ptx bench.cu -o bench.ptx
nvcc -std=c++17 -O3 -arch=sm_80 -lineinfo -Xptxas=-v \
     -cubin bench.cu -o bench.cubin
cuobjdump --dump-sass bench.cubin
nvdisasm -g bench.cubin
```

### LDMATRIX、Fragment 与寄存器布局

沿用 BF16 的 `m16n8k16`。对每个 lane，将花括号里的寄存器从零编号。A 有四个 32 位寄存器，每个装两个 BF16；B 有两个这样的寄存器；C 和 D 各有四个 FP32。下面三张图使用 PTX ISA 8.7 [[14]](#ref-14) 的元素编号。图中的 `a0` 至 `a7` 是八个半字元素，为避免与寄存器编号混淆，下文用 $R_A[r]$ 表示第 $r$ 个打包寄存器。

@fig-gpu-a 左上角每两个相邻列由一个 lane 持有。先只看第 0 行，lane 0 到 3 合起来覆盖前八列，同样四个 lane 又在右半边各拿两个值。向下移动八行，lane 编号不变，使用的寄存器变了。

![A 的两个行半区和两个归约半区，PTX ISA 8.7 Figure 78 [[14]](#ref-14)](images/mma-A.png){#fig-gpu-a width=82%}

令 $i$ 是输出行，$k$ 是归约下标，$h=\lfloor(k\bmod8)/2\rfloor$。A 的持有者及打包寄存器为

$$
\begin{aligned}
q_A&=4(i\bmod8)+h,\\
r_A&=\lfloor i/8\rfloor+2\lfloor k/8\rfloor.
\end{aligned}
$$

偶数 $k$ 在低 16 位，奇数 $k$ 在高 16 位。再看 @fig-gpu-b，B 的归约方向改成纵向。同一列由连续四个 lane 提供，向右换一列，线程组基址便加 4。列 $j$ 的元素 $B_{kj}$ 属于 $q_B=4j+h$，寄存器为 $r_B=\lfloor k/8\rfloor$，高低半字仍由 $k$ 的奇偶决定。

![B 的每列由四个 lane 分担，PTX ISA 8.7 Figure 80 [[14]](#ref-14)](images/mma-B.png){#fig-gpu-b width=78%}

同一个输出要消费 16 对输入，最终却只写一个 FP32。@fig-gpu-c 中 C 与 D 的坐标约定相同。固定行的上下半区，两个相邻列各占一个完整寄存器。由坐标反查，得到

$$
\begin{aligned}
q_D=q_C&=4(i\bmod8)+\lfloor j/2\rfloor,\\
r_D=r_C&=2\lfloor i/8\rfloor+(j\bmod2).
\end{aligned}
$$

![FP32 累加器在 32 个 lane 间的分布，PTX ISA 8.7 Figure 82 [[14]](#ref-14)](images/mma-C.png){#fig-gpu-c width=78%}

现在追踪 $D_{9,5}$。行 9 落在下半区，组内行号为 1；列 5 是第三对中的奇数列。目的地是 lane 6 的第 4 个 FP32 寄存器，即 `d3`。旧值来自该 lane 的 `c3`。整行 $A_{9,:}$ 分散在 lane 4 至 7，整列 $B_{:,5}$ 分散在 lane 20 至 23。取 $k=12$，$h=2$，A 来自 lane 6 的 $R_A[3]$ 低半字，B 来自 lane 22 的 $R_B[1]$ 低半字。

<iframe src="labs/lab.html?lane" title="按输出坐标追踪全部 16 对 MMA 操作数" width="100%" height="1500" style="border:0"></iframe>

先找输入矩阵中高亮的 A 行和 B 列，再看橙框内的两个 lane。把 $k$ 从 12 改成 13，只改变半字；再改到 14，两侧的 lane 都加一，输出归属仍然不变。点击相邻的 $D_{9,4}$，A 行不动，B 的整组提供者变成 lane 16 至 19，结果仍在 lane 6，位置改为 `d2`。这正是矩阵接口的价值，硬件可以共同消费这些片段，程序无需为每个点积手工编排十几次线程间交换。

还有一步，数据原来在共享内存中，怎样恰好落到这些寄存器？以 A 为例，先按左上、左下、右上、右下将 $16\times16$ 分成四个 $8\times8$ 的 16 位面板，依次编号 0 至 3。每个面板按行存放，每行 16 B，自然对齐。下面的 `addr` 是每个线程提供的共享地址。

```ptx
ldmatrix.sync.aligned.m8n8.x4.shared.b16
    {r0, r1, r2, r3}, [addr];
```

这里 `x4` 一次装入四个面板。lane 0 至 7 提供面板 0 的八个行首地址，后续每八个 lane 对应下一个面板。接收时，四个连续 lane 分一行，每人取相邻两个 16 位值。@fig-gpu-ld 中面板 3 的第 1 行由 lane $3\times8+1=25$ 提供地址，实际数据落到 lane 4 至 7 的第四个寄存器。绿色格正好是刚才要找的 $A_{9,12}$ 和 $A_{9,13}$。

![共享内存面板、LDSM 装载通路与 A 的打包寄存器。M3 的行地址来自 lane 25](images/ldmatrix.png){#fig-gpu-ld}

B 可以把两块逻辑 $8\times8$ 子矩阵按列连续存储，按上述分配方式给出地址，或者结合原有布局选择合适的 `.trans` 形式。`ldmatrix` 重排的是字在 Warp 内的归属，至于从共享内存读这些字会不会冲突，还要回到每个实际地址。

为了把地址问题单独拿出来，先看标量 FP32 转置。一次 Warp 访问 32 个不同字，若步长为 $s$，起点偏移为 $o$ 个字，Bank 编号为 $(o+is)\bmod32$。序列经过 $32/\gcd(s,32)$ 步重复，因此冲突度为 $\gcd(s,32)$。@fig-gpu-layout 每行只画前八个物理字，绿色标出逻辑列 0。左边行距 32，绿色全在 Bank 0。中间行距改成 33。右边保留 32 字行距，用行号异或列号来置换行内位置，读写两端须用相同变换。

![标量共享布局中的 Bank 编号。左为普通布局，中为 Padding，右为 XOR Swizzle，截取左上角](images/layout.png){#fig-gpu-layout}

全局内存的合并规则不同。以 32 B 对齐的基址为起点，一个扇区容纳八个 FP32 字，扇区编号为 $\lfloor(o+is)/8\rfloor$。将下方的步长从 32 改到 33，冲突度从 32 落到 1，全局访问却仍覆盖 32 个扇区。将步长改为 1，再把起点右移一个字，覆盖扇区就由 4 增至 5。

<iframe src="labs/lab.html?stride" title="全局扇区与共享内存 Bank 映射" width="100%" height="650" style="border:0"></iframe>

NVIDIA 的转置示例 [[15]](#ref-15) 用 `float tile[32][33]` 多付出 128 B 的容量消除列访问冲突。直接照搬到 BF16 面板却可能破坏 16 B 行首对齐。对 `ldmatrix`，可将 16 B 连续段作为置换单位，保持段内半字顺序，再按具体装载分组检查 Bank。标量公式不适用于把一次 `x4` 的全部字当成一笔请求，也不描述同地址广播。

## Tensor Core 微架构演进

把同一笔乘加放回不同代际的 SM，最值得比较的是三处接口。谁能发起计算，输入在哪一级被读取，跨轮累加状态又占用哪一类存储？这三件事决定了普通线程还要为矩阵计算做多少工作。

### Volta、Turing 与 Ampere

沿 @fig-gpu-early 的三列看，每列只画一个处理分区。每个深绿色小阵列表示每拍等效 64 次 FP16 输入、FP32 累加的乘加，格数不代表物理乘法器数量。Volta 的 GV100 在普通 FP32 和整数通路之外增加两个第一代 Tensor Core，四个分区每 SM 共八个。因此，整个 SM 每拍可完成 $8\times64=512$ 次乘加。程序从 Warp 层提交矩阵运算，较大的片段会分解到更小的机器操作。Jia 等 [[8]](#ref-8) 在 Volta 上观察到了分步执行的 HMMA 序列。

![三个架构的分区资源对照，参考 AISystem [[3]](#ref-3) 的 SM 与 Sub-Core 图。省略部分执行单元及连线](images/early.png){#fig-gpu-early}

Turing [[16]](#ref-16) 将矩阵操作扩展到 INT8 和 INT4 等推理格式。一个 32 位寄存器可打包两个 FP16、四个 INT8 或八个 INT4。若沿归约维增加一次指令消费的元素数，相同宽度的源接口可以交付更多标量乘数。不过整数矩阵乘加还要考虑较宽的累加值、溢出规则和量化尺度，不能只用数据位宽比预测端到端加速。

Ampere 的 GA100 [[17]](#ref-17) 每个 SM 只画四个第三代 Tensor Core，每个每拍却能做 256 次上述稠密混合精度乘加。合计 $4\times256=1024$ 次，是 GV100 的两倍。比较两代时，只数标有 Tensor Core 的模块就会得出相反的结论。GA100 还支持 BF16、TF32。对于符合 2:4 模式的结构化稀疏操作，压缩的一侧按规定的四元素分组保留两个值，再由元数据指明位置。按原始稠密规模报告的等效吞吐包含跳过的工作，不能和实际执行的稠密乘加次数混算。

计算端每拍能吃下更多输入，原来的中转路径就成为负担。@fig-gpu-copy 左侧从全局加载到寄存器，再写共享内存。右侧 `cp.async` 可让硬件把数据直接送进指定的共享地址，常见机器指令为 `LDGSTS`。上半部仍需把计算片段送入寄存器，`ldmatrix` 和 `mma.sync` 继续承担这两步。

![寄存器中转与 Ampere 异步加载。虚线表示发起控制，实线表示数据传送，改绘自 AISystem [[3]](#ref-3)](images/copy.png){#fig-gpu-copy}

现在用与 FFMA 相同的方式数一次 BF16 `m16n8k16` 的逻辑操作数。A 是 $16\times16$ 个 BF16，B 是 $16\times8$ 个 BF16，C、D 各有 $16\times8$ 个 FP32。即使二者使用同一物理位置，旧值仍要被消费，新值仍要被保留。

$$
\begin{aligned}
Q_{A,B}&=512+256=768\ \mathrm B,\\
Q_{C,D}&=512+512=1024\ \mathrm B,\\
I_{\rm MMA}&=\frac{2\times16\times8\times16}{1792}\\
&\approx2.29\ \mathrm{FLOP/B}.
\end{aligned}
$$

与前面的 0.125 FLOP/B 相比，指令接口每字节支持的计算量约提高 18.3 倍。这个比值同时包含输入精度变化、行列共享和多次更新合并。即使把标量例子的两个乘数也按 2 B 计，每个乘加仍要 $2+2+4+4=12$ B，只有 $2/12$ FLOP/B。再看矩阵指令，C 和 D 已占 $1024/1792$，超过一半。继续扩大计算规模时，长时间占用寄存器的部分和逐渐成为设计重点。

### Hopper 与 Blackwell

沿 @fig-gpu-gen 横向比较同一批输入到了 SMEM 以后发生什么。左列要把操作数按 Fragment 装入寄存器。中列可以把共享内存中的位置和布局编码成描述符，直接交给矩阵指令。右列连长时间存活的累加结果也有了专门的位置。图中选择两输入都来自 SMEM 的异步路径，描述符传递的是地址和布局信息，矩阵数据本身仍留在 SMEM 中供硬件读取。

![三代矩阵指令的供数路径。蓝色表示存储，绿色表示矩阵单元。中、右两列的弧线表示硬件直接从共享内存读取矩阵输入](images/generations.png){#fig-gpu-gen}

Hopper 的 `wgmma.mma_async` [[18]](#ref-18) 让四个连续且按组对齐的 Warp 共同发起一次操作，形成 128 线程的 Warpgroup。以 $64\times128\times16$ 的 BF16 更新为例，B 在 SMEM 中，A 可用 SMEM 描述符或规定的寄存器片段。描述符编码起始位置、步长和布局等信息，矩阵数据仍由硬件从对应位置读取。8192 个 FP32 结果分到 128 个线程，平均每线程 64 个。

把同一输出按行切给四个 Warp，每组各算 16 行，它们都要用到相同的 B。若各自把完整 B 片段装进私有寄存器，逻辑上就有四份。扩大协作范围后，操作可以共同引用 SMEM 中的 B，省去显式复制四套寄存器片段的要求。这个例子说明 Warpgroup 有利于哪些复用，不能由此断定四是唯一可行的组宽，也不能断言底层 SMEM 只读一次。

再看前面的四 Warp 映射。每个 Warp 同时保留 32 个输出片段，每线程要同时保存 $32\times4=128$ 个 FP32 部分和，整个 CTA 光累加器就需要 16384 个 32 位寄存器。若再给每线程 32 个寄存器放输入和临时值，每块要 $128\times160=20480$ 个寄存器。在 65536 个寄存器的预算下，单看这一项就从最多四块降为三块。这里用的是四个 Warp、128 个线程，和前面热力图默认的 256 线程配置不同。

固定由 128 个线程平均承担输出，把块继续放大。下表只核算 FP32 部分和的逻辑容量，最后两行用来检验假设是否还能成立。

|输出块|累加容量|每线程 32 位寄存器数|
|---|---:|---:|
|$64\times64$|16 KiB|32|
|$64\times128$|32 KiB|64|
|$128\times128$|64 KiB|128|
|$128\times256$|128 KiB|256|
|$256\times256$|256 KiB|512|

H100 每线程最多 255 个寄存器 [[9]](#ref-9)，最后两种映射只算部分和就已经超限。可以增加参与线程、缩小同时存活的输出区域，或改变累加位置。Blackwell SM100 采用了第三种办法。@fig-gpu-tmem 将专用的 Tensor Memory（TMEM）画成 128 条数据通路和 512 列，每格 32 位，共 256 KiB。左侧绿色四分之一区域是一个紧凑的 $128\times128$ FP32 累加块。图中网格按组缩略，横向每个大区表示 128 列。

![SM100 上的 TMEM 列预算与结果读出。Tensor Core 更新专用存储，后处理从寄存器取值](images/tmem.png){#fig-gpu-tmem}

TMEM 要按列分配，并按指令允许的布局寻址。不能把上表 $256\times256$ 的总字节数和 256 KiB 对上，就认为单次指令可以任意放下一块 256 行的矩阵。CUTLASS 的 `tcgen05` 指南 [[19]](#ref-19) 展示了先取得基址、再绑定累加器布局的方法。若把 A 也放进 TMEM，还要从剩余列中给它分配不重叠的范围。

下面按一次单 CTA 运算列出关键操作。代码为 **生命周期伪代码**，省略限定符、屏障初始化、具体形状和参与线程选择。分配、发起 MMA、读出、释放各有独立的参与规则。

```text
tcgen05.alloc     → reserve columns and publish base
tcgen05.mma       → update TMEM using A and B descriptors
tcgen05.commit    → signal an mbarrier after prior MMA work
wait for barrier  → observe completion with required ordering
tcgen05.ld        → transfer an output fragment to registers
tcgen05.wait::ld  → wait for the register values
epilogue          → convert, apply bias and store
tcgen05.dealloc   → release columns after all users finish
```

`tcgen05.mma` 采用单线程发起语义 [[18]](#ref-18)，一个选定线程就能启动整次矩阵操作。`cta_group::1` 使用当前 CTA 的相应资源，`cta_group::2` 允许集群内按规则配对的两个 CTA 协作。发起时对端必须仍活跃，双方要协调输入、TMEM 分配与退出。把 Warp 集体执行的习惯照搬到这里，让每个线程各自发起一次，会重复执行。分配和释放则仍需按各自规定由相应 Warp 协作。

还要区分两次完成。`tcgen05.commit` 关联的屏障可以通知矩阵操作完成，后处理从 TMEM 读到寄存器还要等待读操作完成。实现时必须按 PTX 插入相应的跨线程同步和 `tcgen05.fence` 顺序约束，管理分配许可。若要让下一块 MMA 和上一块的后处理重叠，还要给两份在途输出留下空间。**TMA 改变输入由谁搬，TMEM 改变跨轮结果存在哪里。** Hopper 已经有前者，Blackwell 可以让二者共同工作。


## 异步执行与微架构性能

前面追踪了一条指令何时可以消费一个寄存器。换成异步矩阵计算，还要追踪一块内存的最后一次读取。负责加载的线程可能早已走到下一轮，Tensor Core 却还在读上一轮的输入。

### TMA、WGMMA 与异步流水线

先把迭代展开两次。若只有一个 SMEM 缓冲槽，计算第 0 块时，第 1 块即便已经知道地址，也不能把数据写进同一位置。增加第二个槽后，计算读槽 0，搬运写槽 1。下一轮二者交换。再一般些，设有 $D$ 个槽，第 $i$ 块使用 $i\bmod D$，它只需要等第 $i-D$ 块的最后一个读者离开。

Ampere 可以由同一批线程交错执行拷贝和计算。每个线程发起若干 `cp.async`，用 `cp.async.commit_group` 划分提交组，`cp.async.wait_group` 等待必要的组完成。等待针对发起线程自己的拷贝组。如果接下来一个 Warp 会读另一个 Warp 搬来的值，还需要实现跨线程的可见性和同步。把等待紧跟在每一次拷贝后面，指令虽是异步的，程序却没有留下可重叠的独立工作。

Hopper 的 TMA [[2]](#ref-2) 把规则张量的多维寻址交给专用硬件。主机侧可以把基址、维数、各维大小与步长、搬运块形状以及共享内存布局变换等编码进 Tensor Map。设备端由选定线程给出本次块坐标、SMEM 目标地址和屏障地址。许多线程原先各自计算的地址，现在可由一份描述符和每轮变化的坐标表达。

读 @fig-gpu-tma 时，先找第 4 行的目标地址，再找第 5 行的 `tensorMap` 和 `tensorCoords`。第 6 行的 `mbar` 解释了为什么发起线程不必一直站在原地等。这里展示的是全局内存到共享内存的 TMA Load 形式，反向 Store 使用的完成协议另有规定。

![多维 TMA Load 的 PTX 操作数与完成机制，Colfax Research [[20]](#ref-20)](images/tma.png){#fig-gpu-tma width=88%}

有了独立的搬运引擎，CTA 内就可以做 Warp Specialization。一个生产者 Warp 负责维护坐标、选择槽、发起搬运，其中可只选一个线程执行 TMA 指令。消费者 Warpgroup 则保留累加器，准备描述符并发射 WGMMA。生产者不需要为每个元素分配一个线程，消费者也不必在矩阵乘加之间反复计算全局地址。

@fig-gpu-barrier 有两条方向相反的控制路径。左边生产者发起搬运，TMA 填入中间的共享槽，并通过下方的 Full 通知消费者输入已经**写完**。右边消费者等异步矩阵操作用完输入，经上方的 Empty 通知生产者旧内容已经**读完**。只保证前一条，程序可能在生产者跑得更快时才开始出错。

![两个 SMEM 槽及其完成通知。实线传递数据，虚线表示指令发起和 Full、Empty 两种通知](images/barrier.png){#fig-gpu-barrier}

具体看一个槽的一轮交接。初始化共享内存中的屏障并按异步访问规则使其可见后，程序维护两类事件，通常记为 Full 和 Empty。每次绕回同一槽还要区分阶段（Phase），否则消费者可能把上一次的完成信号当成本轮数据。

1. 生产者确认该槽为空。假设只由一个线程登记到达，它为 Full 执行一次带预期事务字节数的到达操作。A、B 各 16 KiB，若两次 TMA Load 共用一个屏障，本轮就要登记 32768 B。
2. TMA 完成传输时按实际事务更新计数。当前阶段的到达条件和事务条件都满足，Full 才完成。只搬完 A 还不能开始读 B。
3. 消费者等 Full 后发射使用该槽的矩阵指令。最后一次相关异步读取结束，所有参与的消费者按约定向 Empty 报告，生产者才能重新占用这个槽。

CUTLASS 3.5.1 的 `PipelineTmaAsync` [[21]](#ref-21) 把这三步写得很具体。`producer_acquire` 在未提前确认时等待 `empty_barrier_ptr_[stage]`，再由 leader 调用 `arrive_and_expect_tx`。相应的 `consumer_wait` 等待 `full_barrier_ptr_[stage]`。这条 TMA 主循环里，普通运行时的 `producer_commit` 无须另行模拟完成，更新事务的是硬件。若把这段代码移植到普通存储路径，必须重新处理完成通知。

还有一处等待在计算侧。`wgmma.fence` 按 PTX 的要求为寄存器访问建立顺序，`wgmma.commit_group` 把之前尚未提交的异步 MMA 组成一组，`wgmma.wait_group N` 等到至多还有 $N$ 个较新的组未完成。要读取全部最终累加值，可以等到 0。若要提前归还旧槽，就得知道哪些在途组还引用它。**等 TMA 完成只证明输入可读，等相关 WGMMA 完成才有依据交还输入。** 这也是程序会把缓冲槽号和计算组号分开跟踪的原因。

以下用一组 WGMMA 表示消费者端的顺序。这里 `descA` 和 `descB` 指向同一个槽内的两个区域。用伪代码省去较长的寄存器列表和立即数。`wait_group 0` 是便于检查正确性的保守写法，连续多组在途时可以把等待推迟到最后一个相关使用点。

```text
consumer_wait(slot, phase)
wgmma.fence.sync.aligned
wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16  D, descA, descB, ...
wgmma.commit_group.sync.aligned
wgmma.wait_group.sync.aligned 0
consumer_release(slot)
```

@fig-gpu-async 让两个消费者处理不同的输出，复用同一批输入中的公共部分。第 2 个时间单位，Full 放行槽 0。WG 0 用完后转去后处理，此时 WG 1 还要读取槽 0。直到红框标出的第 6 个时间单位才可以报告 Empty，下一笔写入才能开始。后处理可由消费者自己做，也可另设 Epilogue Warp 进行转换、加偏置和写回。后一种组织还要交接结果并保障其可见性。

![生产者、TMA、两组消费者和共享槽的重叠时序。每一格是抽象时间单位，MMA 区间覆盖对该槽的使用](images/async.png){#fig-gpu-async}

怎样判断第二个槽值不值得分配？先设有 $n$ 块，每次搬运耗时 $L$，每次计算耗时 $C$，搬运与计算各有一条串行通路，彼此可以并行。单缓冲下必须顺序执行。双缓冲下第一块仍要花 $L+C$，之后每隔 $\max(L,C)$ 就能完成一块，因此

$$
\begin{aligned}
T_1&=n(L+C),\\
T_2&=L+C+(n-1)\max(L,C),\\
T_1-T_2&=(n-1)\min(L,C).
\end{aligned}
$$

取 $n=8,L=3,C=4$，总时间从 $8(3+4)=56$ 降到 $3+4+7\times4=35$，加速 $1.6$ 倍。第 0 块在时刻 3 开始算，时刻 7 结束。第 1 块在时刻 6 就已到达，还要等一个单位才能开算。增加第三个槽，计算端仍只能每 4 个单位完成一块。

如果搬运引擎能同时维持多笔在途请求，情况会改变。用 $J$ 表示两次搬运最小发起间隔，$a_i$ 表示第 $i$ 次搬运开始，$f_i$ 表示计算结束。第 0 块在时刻 0 发起，负下标的完成时刻取 0。此后用下面两个约束逐块推进：

$$
\begin{aligned}
a_0 &= 0,\\
a_i &= \max(a_{i-1}+J,\ f_{i-D})\quad(i\ge1),\\
f_i &= \max(a_i+L,\ f_{i-1})+C,\\
T_D&=f_{n-1}.
\end{aligned}
$$

计算 $a_i$ 时比较搬运端何时可以再发和旧槽何时归还。计算 $f_i$ 时比较数据何时到达和计算端何时空闲。稳态每块的平均间隔至少为 $\max(J,C,(L+C)/D)$，因为每块至少占用一个槽 $L+C$ 个时间单位。要让计算连续推进，必须有 $J\le C$ 且 $DC\ge L+C$。如果 $J>C$，无限增加缓冲也不能提高搬运引擎的持续供数速率。

<iframe src="labs/lab.html?pipe" title="多级流水线的逐块时序、单块时间和驻留资源" width="100%" height="900" style="border:0"></iframe>

把搬运延迟调为 9，发起间隔改成每单位时间一次，保持 $C=4$。要让计算不断流，至少需要 $\lceil13/4\rceil=4$ 个槽。两槽时第 2 块得等到时刻 13 才能开始搬，时刻 22 才能算，此前第 1 块在时刻 17 就已完成。四槽时总时间降到 $9+8\times4=41$。曲线中的时间均为教学模型的抽象单位，未按 H100 周期标定。

再看实验下半部的驻留曲线。固定 $B_M=B_N=128$，只计两块 BF16 输入，一个槽需要

$$
\begin{aligned}
S_{\rm stage}&=(128\times64+64\times128)\times2\\
&=32768\ {\rm B}=32\ {\rm KiB}.
\end{aligned}
$$

以每块 256 线程、每线程 64 个寄存器作为独立的资源假设，寄存器允许四块驻留。两槽时按每 CTA 共 $64+1$ KiB 计，共享内存允许三块；四槽时要 $128+1$ KiB，只剩一块。八槽光输入就要 256 KiB，已经放不下。实际还要给屏障、对齐、布局填充和不能复用的后处理空间留余量。单 CTA 用时从曲线上降下来，整片 GPU 却可能因为可调度的其他 CTA 减少而出现更多空档。选级数时需要回到整个 Grid 计时。

将这条时间线放进 Attention，第一轮矩阵乘计算查询与键的分数，第二轮矩阵乘用局部概率加权 V。中间需要做行最大值、指数、归约和重缩放，依靠普通算术、特殊函数及线程间交换。若每个分数参与两次长度为 $d$ 的等效乘加工作，平均每个指数对应约 $4d$ 个矩阵 FLOPs。即使 $d=128$，也不能用 $1/512$ 估计指数的耗时比例，因为两种运算的每拍吞吐相差很大。

FlashAttention-3 [[22]](#ref-22) 在 Hopper 上进一步安排这两类工作的先后。@fig-gpu-ping 的两行是两个消费者 Warpgroup，同色代表同一迭代。第一组完成粉色 GEMM0 后做 Softmax，此时第二组接手矩阵计算。待第一组的局部权重可用，再用 GEMM1 更新 $U$。生产者还可以在此期间用 TMA 准备下一组输入。

![两个 Warpgroup 交错执行矩阵乘与 Softmax 的 Pingpong 调度，Tri Dao [[23]](#ref-23)](images/pingpong.png){#fig-gpu-ping}

图中错开的是两组独立查询的依赖链。同一组里，GEMM1 依然必须等到相应概率片段可用。还可以在一个 Warpgroup 内，把下一块分数的异步矩阵乘提前到当前块的 Softmax 期间。这样会同时保留更多分数和部分和。若寄存器已经紧张，增加重叠就可能触发溢出，或使可驻留的 Warpgroup 减少。这和前面多一级 SMEM 缓冲的取舍相似，区别在于这次延长寿命的是计算中间值。

### 指令延迟、吞吐与执行瓶颈

要验证 Tensor Core 在等什么，可以先把 TMA、共享加载和后处理移出内层循环。Sun 等 [[12]](#ref-12) 在论文 Figure 4 中用内联 PTX 控制累加依赖，同时改变独立累加组和 Warp 数。@fig-gpu-sun 给出他们在 **A100 上对 BF16 输入、FP32 累加的稠密 `m16n8k16`** 的结果。上图单位是每 SM 每拍的标量乘加数，下图是每轮的周期数，一轮可包含多条独立 MMA。

![A100 实测的矩阵吞吐与循环延迟，Sun 等 Figure 6 [[12]](#ref-12)](images/sun.png){#fig-gpu-sun width=72%}

先读下图第一列。单 Warp、单链约 24.7 拍，每条做 2048 次乘加，折合约 $2048/24.7=82.9$ FMA/拍。把独立累加组增至三组，一轮约 27.2 拍，吞吐为 $3\times2048/27.2\approx226$ FMA/拍。轮耗时略增，每拍工作量却明显提高。再看八个 Warp、两组累加器，一轮约 32.6 拍，对应 $8\times2\times2048/32.6\approx1005$ FMA/拍，接近该芯片的稠密峰值。多 Warp 的轮耗时包含资源竞争，不能当成单条指令的依赖延迟。

用一个简化模型解释上图中四个 Warp 附近的变化。假设四个分区，每个分区每 $J$ 拍最多接收一条该形状的 Warp 级 MMA。第 $s$ 个分区有 $w_s$ 个 Warp，每个 Warp 有 $p$ 组独立累加器，依赖延迟为 $L$。将四个分区分别限速，再相加，得到每 SM 每拍的指令数上限

$$
R_{\rm SM}^{\rm MMA}\le
\sum_{s=0}^{3}\min\left(\frac{1}{J},\frac{w_s p}{L}\right).
$$

下面假定 $L=24,J=8$，每个分区有三条独立链就能填满理想通路。默认四个 Warp 均分到四区，每 Warp 两条链，上限利用率约 66.7%。调到四个 Warp、三条链或八个 Warp、两条链，模型都会给出 100%。对照论文，上图这两点实际上还有差距。模型没有包含指令发射空档、同步和寄存器供给冲突。

<iframe src="labs/lab.html?mma" title="矩阵指令的独立累加组、Warp 饱和与寄存器预算" width="100%" height="1330" style="border:0"></iframe>

曲线按一个 SM 上只有一个参与测试的 CTA 计算，Warp 尽量平均分派到四区。设时钟频率为 $f$ Hz，将上式乘 $f$ 得到每秒的 Warp 级 MMA 数，再乘 4096 得到 FLOP/s。热力图把每个分区的最高接收率作为分母。提高频率会改变每秒吞吐，不会改变按拍计算的利用率。寄存器曲线把每组新增四个 FP32 累加器计入预算，若连一个 CTA 都放不下，该点就没有可执行的吞吐值。

要在自己的设备上区分这些现象，可以使用[微基准源码](labs/bench.cu)与[编译和反汇编脚本](labs/run.sh)。内层每轮展开八条指令，累加组数取 1、2、4、8，总指令数保持不变。下列片段展示计时代码里的读写约束，`+f` 表示旧值和新值共用寄存器。为隔离累加依赖，A、B 的所有半字都填入 BF16 的 1，复用相同的打包源。该测试不代表真实 GEMM 的输入带宽。

```cpp
asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a), "r"(b));
```

**依赖延迟。** 先只发一个 CTA、一个 Warp、一组累加器。每次都把上条指令的四个结果作为下条指令的 C。起始时间戳参与初值生成，读取结束时间戳前，先用所有链的校验和生成谓词。分别执行 2048 和 8192 条，预热后各取 21 次，先取块内最大的线程计时差，再取样本中位数。用两点斜率估计增加一条指令的代价，

$$
\widehat L=\frac{t_{8192}-t_{2048}}{8192-2048}.
$$

相减能抵消大致固定的计时、初始化和收尾成本，仍包含随迭代增长的分支、调度与等待。要从这个估计进一步逼近依赖延迟，需要检查 SASS 中是否确实形成目标依赖链，改变展开倍数检验分支影响。若出现溢出访问，先看 `ptxas` 和实际循环中的局部加载、存储。

**独立组吞吐。** 保持一个 Warp，轮流更新不同的 `d` 组。记录寄存器数量和每步耗时。若寄存器增加而耗时不再下降，可以检查矩阵管线是否已经饱和。多链时斜率表示每条指令分摊的时间，不能继续把它解释成单条依赖延迟。作为对照，脚本也用同样的展开方式运行普通 FFMA。

**Warp 并行度。** 将每个 CTA 的 Warp 数依次改为 1、2、4、8、16 和 32。在只发一个 CTA 的试验中，所有工作都在一个 SM 上，观察的是增加同时就绪的链能否填补空档。再单独用 CUDA Event 测量多 CTA Grid 的整卡吞吐。后一个试验按实际资源上限安排足够多的块，记录十次启动的总时间。若共启动 $G$ 个 CTA、每块 $W$ 个 Warp、每 Warp 执行 $N$ 条目标 MMA，整卡的有效矩阵吞吐为 $4096GWN/t$，$t$ 以秒计，$G$ 包括重复启动。这个数包含 Kernel 固定开销，不能直接与论文的单 SM 每拍读数相除。

最后用 Nsight Compute [[4]](#ref-4) 核对发射状态。若 Active 很高而 Eligible 很低，先追踪下一条指令等的是加载、前一轮累加还是屏障。若有就绪 Warp，却难以继续发射，检查目标管线和结构性等待。若独立组增加后速度反降，同时寄存器和局部访问增长，再检验是否发生溢出。计数器用于提出解释，最终用固定输入、相同精度和独立计时验证。

## 总结与思考

开篇的 32 个线程在一条 FFMA 上一共需要 96 个源值，做 64 FLOPs。换成一条 BF16 `m16n8k16`，整个 Warp 协作完成 4096 FLOPs，lane 6 只保留其中四个输出，却会用到其他线程交来的输入。矩阵计算的吞吐优势来自一次发射覆盖更多计算、行列操作数共享和部分和的持续复用。沿着硬件演进看，Ampere 减少拷贝中转，Hopper 扩大协作范围并允许矩阵单元从共享内存读取，Blackwell 又把长寿命部分和移入专用存储。分析下一代矩阵指令时，可以先追踪一个具体输出，再问三个问题。谁提供乘数，谁保留旧值，下一次更新究竟要等谁？

::: {.callout-note collapse="true" title="配图来源与使用说明"}

线程与 SIMT 前端改绘自 ZOMI 团队 AISystem [[1]](#ref-1) 的 02SIMT_SIMD09、06，分别改用向量乘加和分区内部的控制、供数路径。分区资源和异步搬运参考《Tensor Core 架构演进》[[3]](#ref-3) 的 02HistoryTC03–09。四阶矩阵、乘加和并行时序参考《Tensor Core 基本原理》[[10]](#ref-10) 的 01BasicTC06、08 与《Tensor Core 深度剖析》[[11]](#ref-11) 的 03DeepTC01、02、05–08，重新标注精度、时序假设和操作数归属。AISystem 版权归 ZOMI 团队，见 [Apache License 2.0](images/AISystem-LICENSE.txt)。

GH100 和 SM 原图来自 NVIDIA [[2]](#ref-2) Figure 3、4。A、B 和 C/D 布局为 NVIDIA [[14]](#ref-14) Figure 78、80、82。TMA Load 格式来自 Colfax Research [[20]](#ref-20)，Pingpong 时序来自 Tri Dao [[23]](#ref-23) 的调度示例。A100 曲线截自 Sun 等 [[12]](#ref-12) 第 6 页 Figure 6，保留坐标、图例与数据表。原图权利归相应作者和机构。
:::

## 参考与引用


1. []{#ref-1}**课程** ZOMI 团队，[SIMD & SIMT 与芯片架构](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/02SIMTSIMD.md)，AISystem，版本 0eb42d1
2. []{#ref-2}**技术文章** Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022
3. []{#ref-3}**课程** ZOMI 团队，[Tensor Core 架构演进](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/02HistoryTC.html)，AISystem
4. []{#ref-4}**工具文档** NVIDIA，[Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，Nsight Compute
5. []{#ref-5}**工具文档** NVIDIA，[CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)，CUDA 13.5
6. []{#ref-6}**技术指南** NVIDIA，[Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html)，CUDA 13.5
7. []{#ref-7}**技术指南** NVIDIA，[Volta Tuning Guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html)，CUDA 13.5
8. []{#ref-8}**技术报告** Jia 等，[Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](https://arxiv.org/pdf/1804.06826)，2018，arXiv:1804.06826
9. []{#ref-9}**技术指南** NVIDIA，[NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)，CUDA 13.5
10. []{#ref-10}**课程** ZOMI 团队，[Tensor Core 基本原理](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/01BasicTC.html)，AISystem
11. []{#ref-11}**课程** ZOMI 团队，[Tensor Core 深度剖析](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/03DeepTC.html)，AISystem
12. []{#ref-12}**论文** Sun 等，[Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors](https://arxiv.org/pdf/2206.02874)，2023，arXiv:2206.02874v3
13. []{#ref-13}**编程指南** NVIDIA，[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html)，CUDA 12.8
14. []{#ref-14}**指令集规范** NVIDIA，[PTX ISA](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html)，8.7
15. []{#ref-15}**技术指南** NVIDIA，[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)，CUDA 13.5
16. []{#ref-16}**技术文章** NVIDIA，[NVIDIA Turing Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-turing-architecture-in-depth/)，2018
17. []{#ref-17}**技术文章** NVIDIA，[NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)，2020
18. []{#ref-18}**指令集规范** NVIDIA，[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)，9.5
19. []{#ref-19}**编程指南** NVIDIA，[tcgen05 MMA Programming Guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/tcgen05_programming.html)，CUTLASS 4.8.1
20. []{#ref-20}**技术文章** Colfax Research，[CUTLASS Tutorial: Mastering the NVIDIA® Tensor Memory Accelerator (TMA)](https://research.colfax-intl.com/tutorial-hopper-tma/)，2024
21. []{#ref-21}**源码** NVIDIA，[sm90_pipeline.hpp](https://raw.githubusercontent.com/NVIDIA/cutlass/v3.5.1/include/cutlass/pipeline/sm90_pipeline.hpp)，CUTLASS v3.5.1
22. []{#ref-22}**论文** Shah 等，[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)，2024，arXiv:2407.08608
23. []{#ref-23}**技术文章** Dao，[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://tridao.me/blog/2024/flash3/)，2024
