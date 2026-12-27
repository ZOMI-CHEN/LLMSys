<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.3 并行计算与数据流 (DONE)

[上一节](../02-NumericFormats/section.qmd)算过，LLMSys-50B 的一个 FFN 上投影有 $6144\times30720$ 个权重，BF16 下占 360 MB。只送进一个 token，输出就有 30720 个元素，足够分给上万个乘加单元。可要是把它交给一块 $128\times128$ 的阵列，规定一行固定对应一个 token，暂不允许阵列分区，也不拆分归约维 $K$。这时第一行忙着算，其余 127 行都在等。明明有这么多独立的输出，为什么还会空出这么多计算单元？

这里有两个容易混淆的数。一个是问题里有多少工作可以同时做，另一个是硬件能把哪些工作放在一起做。如果把同一行输出拆给多行硬件，输入就要送到更多地方。如果把一个点积拆开算，最后还得把部分和加回来。**怎样分配计算，同时也决定了哪些数据需要相遇，在哪里相遇。**

以 NVIDIA GPU [[1]](#ref-1) 的矩阵乘为例。沿 @fig-map 第一行读，程序把工作分给线程块，线程以 Warp 为单位协作。再读下面四行，调度器选择哪组工作先走，矩阵指令规定一次做多少乘加，SM 内的 Tensor Core 执行它们，寄存器和共享存储决定输入能用几次。SIMT 和 Tensor Core 可以同时出现在一条执行路径上，一个描述程序怎样表达并行，另一个说明乘加落在什么硬件上。

![从执行模型、调度、计算粒度、硬件组织和数据映射观察同一条 GPU 路径。每行独立阅读 [[1]](#ref-1)](images/map.png){#fig-map}

给任何一张芯片框图，都可以先问四个问题。**计算放在哪里？数据留在哪里？数据怎样到达？谁决定何时开始？** 从一个乘加器扩展到一组设备，这四个问题依然适用，变化的是需要跨越的距离和等待的代价。

## 并行计算的基本原理

先把存储和互联拿掉。假设所有输入已经就位，给定一组乘加，增加硬件能把执行时间缩短多少？

### 标量、向量与矩阵计算

从 $y=ax+b$ 开始。乘累加（Multiply-Accumulate，MAC）描述乘积加到累加器上的工作量。浮点融合乘加（Fused Multiply-Add，FMA）还规定了数值语义，乘积和加法结果之间不单独舍入，只对最终结果舍入。统计浮点计算量时，通常把一次浮点乘加计作 2 FLOPs。指令条数、舍入次数和 FLOPs 各有各的计数方法。

把 $x$ 换成八个元素，共用同一个 $a$，就得到 $\mathbf y=a\mathbf x+\mathbf b$。这八个输出互不依赖。再把 $a$ 换成矩阵 $A$，写成 $Y=AX+B$，每个输出都要沿一个维度做归约。依赖来自运算定义。比如三维逐元素乘法 $Y_{ijk}=A_{ijk}B_{ijk}$ 的各个输出仍能独立计算。矩阵乘法的同一个 $Y_{ij}$ 却要收齐沿 $k$ 产生的多个乘积。下标告诉我们工作沿哪些方向展开，求和符号告诉我们哪些工作最后还得汇合。

| 粒度 | 运算实例 | 独立工作与协作范围 | 典型执行资源 |
|---|---|---|---|
| 标量 | $y=ax+b$ | 一次乘加 | 标量算术单元 |
| 向量 | $y_i=ax_i+b_i$ | 不同 $i$ 独立 | 向量通道 |
| 矩阵 | $Y_{ij}=B_{ij}+\sum_k A_{ik}X_{kj}$ | $(i,j)$ 独立，$k$ 归约 | 矩阵乘加单元 |
| 张量 | $S_{bhij}=\sum_d Q_{bhid}K_{bhjd}$ | 批次、head 和位置对可分，head 内沿 $d$ 归约 | 批量矩阵乘与向量单元 |

最后一行正是多头注意力里未缩放的分数。固定批次 $b$ 和 head $h$，剩下的是一次二维矩阵乘。张量有四个下标，硬件仍然可以用二维阵列处理。究竟把哪些下标合并、哪些分批执行，还要看相邻元素在存储中的排列。

### 时间复用与空间并行

假设有 16 次独立乘加。@fig-mac 的三个面板都从左往右数周期，从上往下数 PE 编号。左图只有一个 PE，它要连续发射 16 拍。中图每列有四个蓝格，四拍就能发完。右图把 16 个操作排进同一列，第一拍就发完了。三幅图的蓝格总数相同。

![统一的 16 拍观察窗口。每个蓝格对应一次 MAC，灰格是已配备但空闲的单元，空白处没有部署 PE](images/mac.png){#fig-mac}

若每个单元每拍能接受一次新乘加，$P$ 个单元在 $T$ 拍内最多接收 $PT$ 次。要发完 $N$ 次独立操作，必须满足 $PT\ge N$。能任意分配任务时，下界可以取到：

$$
T_{\rm ideal}=\left\lceil\frac NP\right\rceil,\qquad
U_{\rm slots}=\frac{N}{P\lceil N/P\rceil}.
$$

这里算到最后一次发射为止。若单条流水线从接收到产出需要 $L$ 拍，最后的结果还要等 $L-1$ 拍。若 16 次乘加都更新同一个累加器，后一次还得等前一次的值可用。可以改成四路部分和，最后多做三次加法，代价是增加寄存器、归约路径，并改变浮点加法顺序。

| 维度 | 时间复用 | 空间展开 |
|---|---|---|
| 资源 | 同一单元反复接受操作 | 不同单元同时承担操作 |
| 中间值 | 跨指令保存在寄存器或缓冲区 | 留在局部寄存器或送到相邻节点 |
| 控制 | 依次发射，更新索引 | 安排位置、连接与到达时刻 |
| 主要开销 | 重复取指、读写与依赖等待 | 面积、布线、同步与尾部空闲 |

即使有足够的面积放下 16 个单元，也得在同一拍把操作发给它们、提供输入、收集结果。若 16 次运算都用同一个系数，一条广播线就可能替代 16 个独立读端口。若连操作都相同，取指和译码也有机会共享。这正是向量计算的出发点。

## SIMD、SIMT 与矩阵计算

给两个数组做逐元素加法，程序可以直接说“把这两段向量加起来”，也可以说“每个线程把自己负责的两个数加起来”。两种写法到了算术通道上十分相似，差别要从指令和状态往回找。

### SIMD 与向量计算

单指令多数据（Single Instruction, Multiple Data，SIMD）让多个元素共用一条指令。下面的八次加法都按相同下标配对，没有跨迭代依赖。

```c
void add8(float *restrict C, const float *restrict A, const float *restrict B) {
    for (int i = 0; i < 8; ++i)
        C[i] = A[i] + B[i];
}
```

假设三个数组互不重叠，向量寄存器能容纳八个 FP32 元素。编译器可以将循环改写为以下向量指令序列。两次装载各取连续 32 字节，向量加法按元素位置配对，最后一次写回整段结果。

```text
VLOAD  V0, A
VLOAD  V1, B
VADD   V2, V0, V1
VSTORE C, V2
```

**向量长度描述一条指令处理的有效元素数，Lane 是执行这些操作的通道。** 即使指令指定八个元素，实现也可以用四条物理通道分两拍完成。CPU 处理循环时，让多个元素共享取指、译码和循环控制，可以在保留标量控制流的同时提高规则运算的吞吐。

要看清哪些资源可以共享，先从 @fig-classic 底部往上读。程序计数器（PC）指向要取的指令，指令寄存器（IR）保存当前指令。控制单元向上发出同一组控制信号。叠在一起的处理单元各有自己的算术逻辑单元（ALU）和寄存器，操作数可以不同。再沿最上面的实线看，多路计算还要共同访问存储器。

![经典 SIMD 共享控制结构。按 ZOMI《AI 系统》课程图 02 重绘 [[2]](#ref-2)，框叠表示重复的处理单元](images/simd-classic.png){#fig-classic width=69%}

把这张图里的四个处理位置放大。设输入是 $(2,4,-3,1)$，只把正数翻倍。@fig-lanes 中，紫色虚线把同一条乘法指令送到各个 Lane。沿蓝线往下读，第三个位置的掩码为 0，写回时保留 $-3$，其余三个位置选择乘积，得到 $(4,8,-3,2)$。掩码规定结果是否更新，不能仅凭它推断某个乘法器内部有没有翻转。

![四路合并掩码写回示例。紫虚线表示控制，蓝实线表示数据，橙色为计算，绿色为存储](images/simd-lanes.png){#fig-lanes}

复制 Lane 时，译码工作可以共享，但一个向量加法的每个有效位置仍需读两个数、写一个数。四路 FP32 加法若每拍都发射一组，仅操作数读取和结果写回就分别需要 32 B/拍和 16 B/拍。这里计算的是寄存器接口需求，不能将它当作外部存储带宽。

以 FP32 为例，Intel AVX-512 [[3]](#ref-3) 的 512 位向量能容纳 16 个元素，Arm Neon [[4]](#ref-4) 的 128 位向量能容纳 4 个。Arm SVE 的可伸缩向量循环根据实现宽度推进，用谓词标出当前有效元素。RISC-V Vector（RVV）[[5]](#ref-5) 可以根据剩余元素数和向量配置设置 `vl`，循环用实际返回的长度更新指针。处理 19 个元素时，固定 16 路的实现可以先算满一组，再只打开下一组的 3 路。

掩码（Mask）解决哪些元素有效的问题。若第 $i$ 路要读 `A[index[i]]`，还需要按索引收集（Gather），反向把结果写到各自地址则用分散写（Scatter）。一条 Gather 可以描述 16 个读请求，地址却可能落在 16 条不同的缓存行上。共享了控制，存储系统仍然要满足这些请求。

现代向量处理器怎样供给这些操作数？Perotti 等人的 Ara2 [[6]](#ref-6) 将向量寄存器文件（VRF）分布在多个 Lane 内。对照 [Ara2 原论文图 1](https://arxiv.org/pdf/2311.07493#page=3) 和 @fig-ara，标量核心 CVA6 把向量指令交给 Dispatcher，Sequencer 协调操作，MASKU 处理掩码。这里的一个 Lane 既包含一部分数据状态，也包含消费这些数据的计算资源。

![Ara2 标量前端、向量控制和分布式 VRF。依据 Perotti 等图 1（2024 年修订版）简化 [[6]](#ref-6)，省略跨通道交换网络](images/ara.png){#fig-ara}

再从图底部沿 VLSU 反向读。向量装载与存储单元在内存互联与各 Lane 的寄存器分片间搬运数据。算术指令从本地分片读取元素，经操作数队列送往整数算术单元 VALU 或浮点等运算使用的 VMFPU。逐元素加法可以在各 Lane 内完成，跨 Lane 的移位、排列和归约还需要交换数据。Lane 越多，这些路径的带宽和时延就越值得单独核算。

### SIMT 与线程并行

单指令多线程（Single Instruction, Multiple Threads，SIMT）把索引交给线程。CUDA 的编程模型 [[7]](#ref-7) 允许每个线程用自己的编号、寄存器和控制状态描述工作。下面的 kernel 使用一维网格，最后一个线程块可以超出数组长度，越界线程不读写数组。

```cpp
__global__ void add(const float* A, const float* B, float* C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i] + B[i];
}
```

每个线程块内的局部编号都从 0 开始。若每块 256 个线程，第 1 块的线程 7 负责下标 $1\times256+7=263$。当 $N=260$，这个线程会跳过写回，同块的前四个线程仍然要运行。

网格决定有多少工作要做，能同时开工的块数还取决于片上资源。假设网格有六个块，每块 64 个线程，两个流式多处理器（Streaming Multiprocessor，SM）各能驻留两块。如 @fig-grid 所示，紫色的逻辑块有六个，蓝色的驻留位置只有四个。任一 SM 腾出足够资源就可以接收后续块，无须等前四块一起结束。编号仅示意一种可能的分配顺序。

![六个线程块分批使用两个 SM。线程层次见 NVIDIA 编程指南图 3 [[7]](#ref-7)，驻留数为教学假设](images/grid.png){#fig-grid}

在 NVIDIA GPU [[1]](#ref-1) 上，每个 Warp 有 32 个线程。调度器选择就绪的 Warp，活跃掩码决定哪些线程参与这条指令。

一条指令要能发射，首先得知道它要读的寄存器是否已经写好。如 @fig-front 所示，绿色前端的 Scoreboard 跟踪依赖，就绪的指令经 Issue 送到橙色的 Operand Collector。此时才按参与执行的线程收集操作数，交给 ALU 或访存管线。线程可以共用发射逻辑，同时保留各自的寄存器状态。

![经典 SIMT 前端与 SIMD 数据通路。按 ZOMI 课程图 06 [[2]](#ref-2) 重绘，早期设计参见 Fung 与 Aamodt（2011）图 4 [[8]](#ref-8)](images/simt-classic.png){#fig-front}

Fung 与 Aamodt [[8]](#ref-8) 的经典 SIMT Stack 按 Warp 保存汇合状态。@fig-volta 下半部的 Volta [[9]](#ref-9) 则按线程维护程序计数器和调用栈，可将处于相同执行位置的活跃线程重新组合。跨线程通信仍需显式满足同步要求。

![从共享控制状态到独立线程调度。依据 NVIDIA Volta 白皮书（2017）图 21 示意 [[9]](#ref-9)，仅展开八个位置](images/volta.png){#fig-volta}

调度器选中一个 Warp 后，掩码只决定该 Warp 中哪些线程执行当前指令。如 @fig-dispatch 所示，W0 等访存，W2 等源操作数，只有 W1 就绪。发射框中的掩码 1101 让 T2 停用，底部只有 T0、T1 和 T3 写回。即使其他 Warp 此时有工作可做，也不能把它的线程临时填进 W1 的 T2。

![调度先选择 Warp，掩码再限定指令的参与者。RF 表示相应线程的寄存器状态，图中仅展开 W1 的四个位置](images/simt-select.png){#fig-dispatch}

::: {.callout-note collapse="true" title="沿 Volta GV100 的一个 SM 分区追踪指令"}
沿 @fig-sm 左上分区看 NVIDIA 的 Volta 设计 [[9]](#ref-9)，调度、发射和寄存器资源分布在各分区，底部 L1 和共享内存由四个分区共用。[5.4 节](../04-GPUMicroArch/section.qmd#fig-gpu-sm)用 Hopper 展开指令通路。

![Volta GV100 的四个 SM 内部分区。依据 NVIDIA（2017）图 5 简化 [[9]](#ref-9)，省略专用管线及单元数量](images/sm.png){#fig-sm}
:::

现在让两段程序处理完全相同的输入 $X=(2,4,-3,1,-2,-5,3,-1)$。先令 $Y=X$，只把正数翻倍。左侧的向量程序使用合并掩码，未选中的元素保留旧值。

```text
V0 = Load(X)
M  = CompareGT(V0, 0)
V1 = MaskedMultiply(V0, 2, M, passthrough=V0)
Store(Y, V1)
```

右侧每个线程只判断自己的元素。这里假定恰有八个有效线程，输出已初始化，实际 CUDA Warp 仍有 32 个线程。

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < 8 && x[i] > 0) y[i] = x[i] * 2;
```

@fig-control 左边的比较指令生成谓词，按下标从小到大读是 11010010。右边是线程 0、1、3、6 进入乘法路径，其他线程跳过写回。两边最终都得到 $(4,8,-3,2,-2,-5,6,-1)$。只看哪四个通道亮起来，能认出是哪种执行模型吗？不能，必须追溯谁生成了这组有效位置。

![同一输入和输出，左侧从向量谓词选择元素，右侧从线程控制流选择参与者](images/control.png){#fig-control}

结果相同，写入量也相同吗？上面的向量程序用一次整向量 Store 写八个元素。线程程序在 $Y$ 预先等于 $X$ 的条件下，只更新四个位置。若 $Y$ 是一个新数组，初始化所需的复制也得记账。即使只改四个位置，它们仍可能落在同一条缓存行上。数学结果、指令发出的有效写入和最终存储事务需要分开统计。

**SIMD 用一条指令表达多个数据元素的操作，SIMT 用多个逻辑线程表达同一段程序。** 两者可以使用相似的多通道硬件。再往上一层，多个 CPU 核各取自己的指令、处理各自的数据，形成多指令多数据（MIMD），每个核内部仍可执行 SIMD。

| 对比维度 | SIMD | SIMT |
|---|---|---|
| 编程抽象 | 向量 | 线程 |
| 计算表达 | 一次操作多个元素 | 描述单个线程的工作 |
| 并行状态 | 向量寄存器、谓词、有效长度 | 线程编号、寄存器、逻辑控制状态 |
| 控制流 | 向量指令序列 | 每个逻辑线程可有独立路径 |
| 分支处理 | 掩码、谓词 | 活跃线程掩码、分化与汇合 |
| 数据索引 | 向量元素位置、索引向量 | Thread ID 与地址运算 |
| 并行宽度 | 指令集、元素类型和向量配置 | 执行组宽度与具体实现 |
| 物理实现 | 一条向量指令可分多拍执行 | 一组线程的指令也可分多拍执行 |
| 典型接口 | AVX、Neon、SVE、RVV | CUDA |

### 分支发散与执行利用率 {#分支要占用多少槽位}

用一个条件把一组工作拆成两条路径。为便于手算，假设每条路径都花一拍，全组无人选择的路径可以跳过。编译器实际可能把除以 2 改成乘以 0.5，或者用选择指令消掉分支。这里研究的是下列代码保留两条互斥执行路径时的调度代价。

```cpp
if (x[i] > 0) y[i] = x[i] * 2.0f;
else          y[i] = x[i] / 2.0f;
```

假设八个线程的条件依次为 T、T、F、T、F、F、T、F。先执行乘法，线程 0、1、3、6 有效，再执行除法，另外四个线程有效。总共占用 16 个通道槽位，只有 8 个产生需要的结果。换成七真一假，第二拍只剩一个线程做事，总效率依然是 $8/16$。

若组宽为 $W$，各线程独立地以概率 $p$ 选择真路径，全真和全假的概率分别是 $p^W$ 和 $(1-p)^W$。两种事件互斥，其余情况都要执行两条路径。记分化概率为 $P_{\rm div}$，则

$$
P_{\rm div}=1-p^W-(1-p)^W,\qquad
\mathbb E[T]=1+P_{\rm div}.
$$

每一组贡献 $W$ 次有效操作，很多组累计占用的槽位趋近于组数乘 $W\mathbb E[T]$。于是长期有效率为

$$
U=\frac{1}{1+P_{\rm div}}.
$$

为什么不能直接平均各组的百分比？一个整齐组和一个分化组共用三拍，整体效率是 $2/3$。把 $100\%$ 和 $50\%$ 平均会得到 $75\%$，少算了分化组占用的第二拍。

[分支实验](labs/lab.html?branch)取 $W=8,p=0.5$，独立抽样时 256 种掩码中只有两种能省下一拍，长期有效率约 50.20%。若固定 8 个真、8 个假，按条件分成两个组只用两拍，交错排列却要四拍。同样的 $p$，组内相关性足以让效率从 100% 降到 50%。

若两条路径分别花 $c_T,c_F$ 拍，真路径只要有人选就得执行，平均占用 $c_T[1-(1-p)^W]$ 拍。假路径同理，因而

$$
U=\frac{pc_T+(1-p)c_F}
{c_T[1-(1-p)^W]+c_F(1-p^W)}.
$$

SIMD 用两条互补掩码执行同样的代码也会空出通道。若实现无条件发射两条掩码指令，分母还要换成 $c_T+c_F$。曲线比较的是执行策略，不能据此给 SIMD 和 SIMT 排名。

### 从线程并行到矩阵计算

向量加法里，一个线程独立读两个数、写一个数就能结束。换成 $D=AB+C$，同一行的线程会反复用到 $A$ 的同一行，同一列的线程又共享 $B$ 的同一列。若每个线程都独自完成一个点积，公共操作数的装载、地址计算和乘加指令会反复出现。

CUDA 的 Warp Matrix Multiply Accumulate（WMMA）接口 [[10]](#ref-10) 让整个 Warp 协作完成矩阵运算。一次 $16\times16\times16$ 更新包含 4096 次 MAC，矩阵片段（Fragment）到线程的分配由实现决定。

若只有正数分支中的四个线程执行 WMMA，行为未定义。处理尾块时，可逐线程检查地址，把越界输入补零，同步后由整个 Warp 用一致参数加载对齐的片段并计算。结果先协作写入完整临时块，再逐元素检查写回边界。

沿 NVIDIA CUTLASS [[11]](#ref-11) 的 @fig-cutlass 从左向右读，先用线程块分割输出，再把块分给 Warp，最后把 Warp 的工作拆到[指令级片段](images/gemm.png)。沿归约维每走一步，只换入新的一对输入片段，累加器跟着同一块输出走。右端的 Epilogue 负责调整写回布局，也可以趁结果还在片上执行缩放或加偏置。

![GEMM 的线程块、Warp、指令分块和写回阶段。NVIDIA CUTLASS 4.2.1 [[11]](#ref-11)](images/gemm.png){#fig-cutlass}

这就解释了 GPU 有了 SIMT 为什么还需要 Tensor Core。线程负责寻址、边界、协作装载和写回，矩阵指令把规则的内层乘加密集地交给专门硬件。对写程序的人，仍然需要决定哪一组线程拿到哪一块矩阵。换到阵列设计者的位置，还得继续回答每一拍哪两个元素会相遇。

## 空间计算与脉动阵列

让乘加单元排成方阵，仍然有许多供数办法。可以每拍从寄存器文件读出所有操作数，也可以只在阵列边缘注入新数据，让每个单元用完之后继续传给邻居。后一种办法改变了存储端口需要承担的工作。

### PE Array 与空间映射

处理单元（Processing Element，PE）可以包含乘加器、局部寄存器和收发接口。把多个 PE 连接起来，让输入在本地使用后继续传向邻居，中间数据就不必每经过一次乘加都返回集中存储器。脉动阵列（Systolic Array）让这种接收、计算与转发按固定节拍发生。

@fig-inject 定格在第一次注入之前。沿左上角的 PE 反向看，最近的是 $A_{00}$ 和 $B_{00}$。第二行的 $A_{10}$ 向左多退了一格，第二列的 $B_{01}$ 向上也多退了一格。这里空出的一格表示晚一拍进入。这样，每一拍只需把输入向右或向下传递一跳，配对就能在阵列内部自然发生。

![三阶矩阵的错位注入与九个局部累加器。取自 Shaaban 的 EECC756 算例（2003）第 2 页 [[12]](#ref-12) 的数据排列，按本节记号重绘](images/inject.png){#fig-inject}

[EECC756 原课件第 2 页](https://web.cecs.pdx.edu/~mperkows/temp/May22/0020.Matrix-multiplication-systolic.pdf#page=2) 把这张注入前的快照标成 $T=0$。下文和实验从第一次乘加开始编号，第一拍是 $t=0$，对应课件中的 $T=1$。预先错开的距离，正好就是下面时间式里的行号和列号。

考虑 $A\in\mathbb R^{P\times K}$、$B\in\mathbb R^{K\times Q}$，先让输出块恰好覆盖 $P\times Q$ 个 PE。点积可以写成

$$
\begin{gathered}
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj},\\
(i,j,k)\mapsto\bigl(\mathrm{PE}(i,j),\ t=i+j+k\bigr).
\end{gathered}
$$

前两个下标决定位置。同一位置在连续 $K$ 拍更新自己的累加器，直到完成 $C_{ij}$。这叫输出驻留（Output Stationary，OS）。时间式里为什么多出 $i+j$？看 @fig-skew 中的一对操作数。以左上角第一次乘加为 $t=0$，蓝色 $A_{1,0}$ 在第 1 拍从左侧进入 PE(1,0)，橙色 $B_{0,1}$ 同拍从上方进入 PE(0,1)。第 2 拍两者相遇，中心 PE 将乘积加到 $C_{1,1}$。第 3 拍它们各自前进，分别到达 PE(1,2) 和 PE(2,1)，与其他操作数配对。

![从进入、相遇到继续转发。灰格仅表示没有正在追踪的两个元素](images/skew.png){#fig-skew}

$A_{ik}$ 在 $i+k$ 拍进入第 $i$ 行，再向右走 $j$ 跳。$B_{kj}$ 在 $j+k$ 拍进入第 $j$ 列，再向下走 $i$ 跳。每跳一拍，两者恰好在 $i+j+k$ 拍到达。因此 PE 只需要按拍转发，不必再为每个乘积查找配对的元素。若有一侧中途停顿，就需要同步停住相应数据，或加缓冲和握手来恢复配对。

### 脉动阵列的数据传播 {#波前怎样穿过阵列}

把上面的时间式倒过来，就能用 $k=t-i-j$ 还原任意一拍。$k<0$ 表示首对输入还没到，$k\ge K$ 表示本地累加已经结束。下面这段代码给出一拍内所有有效的乘加，坐标同时也是读写地址的一部分。

```python
def active_macs(P, Q, K, t):
    for i in range(P):
        for j in range(Q):
            k = t - i - j
            if 0 <= k < K:
                yield i, j, k  # C[i,j] += A[i,k] * B[k,j]
```

<iframe src="labs/lab.html?wave" title="脉动阵列逐拍执行" width="100%" height="540" style="border:0"></iframe>

[独立打开脉动阵列逐拍执行](labs/lab.html?wave)

实验同样从第一次乘加开始。拖到 $t=2$，左上角完成最后一项，中心才开始，右下角仍在等待。沿反对角线看，绿色格子的 $k$ 相同。七拍的活跃数依次是 $1,3,6,7,6,3,1$，加起来正好是 $3^3=27$。九个单元从未同时忙碌。

把 $K$ 调到 8，中部出现平台。稳态下每拍左边注入 $P$ 个元素，上边注入 $Q$ 个元素，内部完成 $PQ$ 次 MAC。每次乘法使用两个输入，平均每个边界输入贡献的操作数使用次数为

$$
R_{\rm input}=\frac{2PQ}{P+Q}.
$$

在 $128\times128$ 阵列里，256 个输入元素支持 16384 次 MAC，共计 32768 次乘法输入使用，平均每个输入被用 128 次。若输入为 BF16，两个边界合计每拍接收 512 B。阵列内部还要完成 $P(Q-1)+Q(P-1)=32512$ 次相邻转发。节省的是集中供数端口的压力，局部连线、寄存器翻转、结果移出仍要付出代价。边界的 512 B 也可能来自片上缓冲，不能直接当作 HBM 读数。

### 阵列形状与归约长度

最后一个有效乘积落在右下角，时间为 $(P-1)+(Q-1)+(K-1)$。从第 0 拍算起，一个满块占用 $K+P+Q-2$ 拍。每个 PE 真正做乘加的时间只有 $K$ 拍，剩下的时间分布在波前到达前和离开后。

将输出扩大为 $M\times N$。假设尾块补到完整尺寸，所有块依次经过同一阵列，每块都重新填充并排空，$K$ 不再切分，且输入从不停顿、结果移出没有额外开销。两个方向的块数分别为 $I=\lceil M/P\rceil$、$J=\lceil N/Q\rceil$，总周期与有效利用率为

$$
\begin{aligned}
T &= IJ(K+P+Q-2),\\
U &=\frac{MNK}{PQT}
=\underbrace{\frac{MN}{IP\,JQ}}_{U_{\rm space}}
 \underbrace{\frac{K}{K+P+Q-2}}_{U_{\rm time}}.
\end{aligned}
$$

第一项只数补齐后有多少输出位置有用。第二项只数每个位置分到的时间里有多少拍用于归约。要让第二项达到 90%，解不等式就得到 $K\ge9(P+Q-2)$。对 $128\times128$ 阵列，至少需要 2286 项。即使 $K$ 足够长，空间上空掉的 127 行仍然补不回来。

[比较阵列形状与归约长度](labs/lab.html?shape)

实验固定 $PQ=16384$，调节 $P$ 时 $Q$ 反向变化。默认 $M=129,N=256,K=128$。方阵要切 $2\times2$ 块，每块 382 拍，共 1528 拍。改成 $64\times256$ 后，每块延长到 446 拍，却只用三块，共 1338 拍。再把 $M$ 改成 128，两种阵列都是两块，方阵用 764 拍，长方形用 892 拍。这一行之差足以改变选择。

在 PE 数量相同、暂不考虑布线与端口面积时，方阵使 $P+Q$ 最小。前面算得方阵只需要 256 个边界输入元素。改成 $64\times256$，每拍需要 320 个，再拉长到 $32\times512$ 就需要 544 个。换成 BF16，三者分别需要 512、640 和 1088 B/拍。那 190 拍的优势隐含了能按时送到全部输入的前提。

把边界总供给限制为 $B_{\rm edge}$ 个元素每拍。长期连续处理满块、没有额外跨块复用或预先蓄积时，每推进一个完整稳态步都要消耗 $P+Q$ 个新元素。因此相对峰值的稳态利用率满足

$$
U_{\rm supply}\le \min\left(1,\frac{B_{\rm edge}}{P+Q}\right).
$$

把实验里的供数调到 256，$64\times256$ 的上界只有 80%。再调到 320，这个限制才解除。上界曲线描述长期满载供数，前面的周期曲线描述有限块的填排。填充期间边界并非每拍满载，真实缓冲还能平滑需求，不能直接拿 1338 除以 0.8 预测完成时间。进一步还要逐拍模拟两侧端口、缓存和停顿。

### GPU 与 TPU 的矩阵计算路径

切换到 Jouppi 等人 [[13]](#ref-13) 的 [TPU v1 论文图 4](https://arxiv.org/pdf/1704.04760#page=4)。图中 Data 从左边进入，Partial Sums 逐级向下，底边是阵列外的累加结构。读这张图时要把装载和计算分开。权重从上方预装，计算期间留在乘加单元旁。控制序列组织数据的读取和推进，同一份激活经过一行时，与各列不同的权重相乘。

把 $256\times256$ 的 INT8 矩阵单元缩成 @fig-tpu 的九个 PE，令 $Y=XW$。每个灰框里，绿色寄存器保存一个 $W_{kn}$，橙色乘法器把它与横向到达的 $X_{mk}$ 相乘。加法器把乘积计入上方传下来的部分和。图中的紫色控制线表示阵列统一推进，蓝色竖线表示部分和在行间流动。

![TPU v1 式权重驻留阵列，按 Jouppi 等（2017）图 4 [[13]](#ref-13) 的传播关系展开 PE 内部运算。上方只示意装载入口](images/tpu.png){#fig-tpu}

从 0 开始编号，固定输出列 $n=1$，即图中间一列。让输入依次与同一个 $m$ 的部分和相遇，沿三行向下读，得到

$$
\begin{aligned}
P_0 &= X_{m0}W_{01},\\
P_1 &= P_0+X_{m1}W_{11},\\
P_2 &= P_1+X_{m2}W_{21}.
\end{aligned}
$$

如果 $K=3$，$P_2$ 就是 $Y_{m1}$。如果 $K=6$，第一块只算完一半。换入下一块权重时，底部累加器保存第一块的贡献，再与下一块的贡献相加。换一个输入行 $m$，相同的权重还能继续用。**脉动描述数据怎样逐拍传递，驻留描述这段时间内谁留在原处。**

| 观察位置 | 输出驻留 OS | 权重驻留 WS |
|---|---|---|
| PE 坐标 | $(m,n)$ | $(k,n)$ |
| 时间轴 | 沿 $K$ 更新 | 沿 $M$ 换输入行 |
| 激活 | 横传 | 横传 |
| 权重 | 纵向传播 | 预装后驻留 |
| 部分和 | 在本地寄存器累加 | 沿归约方向逐级传递 |
| 输出完成位置 | 对应输出的 PE | 归约末端，必要时跨块累加 |

TPUv2 和 TPUv3 的 MXU [[14]](#ref-14) 也让右操作数驻留，采用 $128\times128$ 阵列、BF16 乘法和 FP32 累加。与 GPU 线程组协作不同，脉动阵列把矩阵下标映射到 PE 位置和传播时间。[5.6 节](../06-NPUArch/section.qmd#fig-npu-tc)再沿真实 TPU [[15]](#ref-15) 查看控制、向量与矩阵通路如何交接。

## 数据流与多级复用

同一个矩阵乘有三类天然的复用。一行输入参与多列输出，一列权重参与多行输出，一个输出在整个归约期间反复更新。局部存储有限时，保留其中一样，往往要让另外两样走得更远。

### 从三维循环空间推导驻留方式

把矩阵乘写成一组带坐标的事件，每个整数点 $(m,n,k)$ 做一次 $C_{mn}\mathrel{+}=A_{mk}B_{kn}$。先看下标中缺了谁。$C$ 没有 $k$，说明沿 $k$ 走，更新的一直是同一个地址。$B$ 没有 $m$，沿 $m$ 走，读的一直是同一个权重。$A$ 没有 $n$，沿 $n$ 走，输入也能复用。

横向读 @fig-loops 的三步。第一行始终更新 $C_{11}$，第二行始终读 $B_{11}$，第三行始终读 $A_{11}$。绿色格子标的是相同地址，累加器里的值仍可变化。把地址不变的三步安排在同一 PE 上，余下两个维度铺到空间，就得到了三种基本映射。

![相邻三次 MAC 的地址变化。绿色标出可驻留项，灰色项随时间步变化](images/loops.png){#fig-loops}

在下面的三阶切片里，先固定策略，移动时间步。每个格子的坐标只有一个分量变化，下方的驻留地址保持不动。再切换策略，观察同一个 $k$ 是留在时间轴上，还是已经分布到多个 PE。

<iframe src="labs/lab.html?loops" title="循环映射切换" width="100%" height="540" style="border:0"></iframe>

[独立打开循环映射切换](labs/lab.html?loops)

| 映射 | 空间轴 | 时间轴 | 局部保留 | 需要解决的通信 |
|---|---|---|---|---|
| Output Stationary（OS） | $M,N$ | $K$ | $C_{mn}$ 的部分和 | 行送 $A$、列送 $B$ |
| Weight Stationary（WS） | $K,N$ | $M$ | 权重 $B_{kn}$ | 送入不同行的激活，沿 $K$ 汇总 |
| Input Stationary（IS） | $M,K$ | $N$ | 输入 $A_{mk}$ | 送入不同列的权重，沿 $K$ 汇总 |

WS 和 IS 都把 $K$ 展开到空间。以 $K=4$ 为例，同一输出的四个乘积可能分布在四个 PE 上，必须经过串接累加或两级二叉树归约才能合成结果。OS 将这四项在本地依次加完，代价是累加器要被这个输出持续占用。这里的三种是基本映射，外层循环还可以采用另一种驻留策略。

### 从单播、多播到行驻留

片上全局缓冲（Global Buffer）供多个 PE 共享，局部缓冲（Local Buffer）服务一个 PE 或一小组 PE。一次单播（Unicast）只到一个目的地。若一份激活要给整行 PE，可以广播（Broadcast）给广播域内所有节点，也可以多播（Multicast）给选中的几个节点。邻接转发（Neighbor-to-Neighbor）让数据逐跳走，拉开各次使用的时间。归约（Reduction）则要在汇合时做加法，合并来自多个源的数值。

卷积里还有一种容易被矩阵形式掩盖的关系。给 $3\times3$ 输入按行编号 1 到 9。一个 $2\times2$ 窗口以步长 1 滑动四次，中心元素 5 每次都出现，依次占据右下、左下、右上、左上。把四个窗口显式展开成四列，9 个输入元素就占了 16 个位置。

Eyeriss 的行驻留（Row Stationary，RS）[[16]](#ref-16) 利用的正是这种重叠。把二维卷积拆成一维行卷积，一个 PE 在本地保留一行滤波器系数，随着窗口右移，只换入新到的像素。行宽为 3、步长为 1 时，相邻两个窗口共享两个像素。窗口完成后留下的是某一输出行的一部分。

沿 @fig-rs 看[原论文图 5、6](https://www.cs.cmu.edu/~15740-f20/papers/isca16-chen-eyeriss.pdf#page=7) 的三个方向。设逻辑 PE 坐标 $(r,y)$ 表示滤波器第 $r$ 行为输出第 $y$ 行贡献结果。它读取输入第 $r+y$ 行。固定 $r$，同一行权重横向复用。固定 $r+y$，同一行输入沿斜线复用。固定 $y$，部分和纵向归约。芯片再将逻辑 PE 组复制或折叠到物理阵列上，适应不同层的行数和通道数。RS 同时利用三类关系，直接把 GEMM 表中的时间轴再换一次得不到它。

![行驻留中的权重、输入与部分和路径，同色表示同一行。依据 Eyeriss（2016）图 6 改绘 [[16]](#ref-16)](images/rs.png){#fig-rs}

### 分块执行与数据重载 {#分块以后谁需要重新装入}

**评价一种数据流，先说明观察的是哪一级存储边界。** 同一颗芯片的 PE 可以一直更新自己的输出寄存器，外层 SRAM 却把权重块留给多组 token 使用。在一次请求的多个 Decode 步之间，HBM 又可能一直保存 KV Cache。这三项复用发生的时间尺度各不相同。

沿归约维换入下一对输入时，若部分和还在 SRAM，就能原地更新。若已经腾出空间装别的数据，就得把部分和从上级存储读回来。

为了把这种差别换成字节数，固定一条统计边界，只计上级存储与一块可管理 SRAM 之间的双向搬运。设 $M,N,K$ 均为 32 的倍数，按 $32\times32$ 切块，三个方向分别有 $m,n,k$ 块。每个 BF16 输入块占 2 KB，FP32 部分和与最终输出块各占 4 KB。$C$ 从零开始，结果只需写出。暂不计双缓冲、访存粒度、其他缓存命中与 PE 内部传递。

取 $M=N=256,K=512$，共 $8\times8$ 个输出块，归约走 16 步。64 KB 的 SRAM 能留下 $3\times4$ 个输出块，部分和占 48 KB，输入和权重占 14 KB。整次乘法读取输入 512 KB、权重 768 KB，写回 256 KB。改为 $4\times3$，两项读量互换，总量仍为 1536 KB。

占用相同，搬运总量也相同，传输时间就一定相同吗？若输入、权重和输出分别使用独立端口，数据量为 $D_A,D_B,D_C$，各端口的可持续带宽为 $B_A,B_B,B_C$，即使传输完全交叠，也要等最慢的端口结束。

$$
T\geq\max\left(\frac{D_A}{B_A},\frac{D_B}{B_B},\frac{D_C}{B_C}\right).
$$

令三个端口分别提供 16、8、64 KB/拍。第一组的三项是 32、96、4 拍，第二组是 48、64、4 拍，时间下界分别为 96 拍和 64 拍。把权重端口加宽到 16 KB/拍，两组的下界才都变成 48 拍。要知道为什么转一下矩形就能把压力从一个端口移到另一个端口，需要数清每块数据被装入几次。

推广到任意 OS 分组。一次留下 $a\times b$ 个输出块，每走一个归约块，读 $a$ 块输入和 $b$ 块权重。因此同时需要 $4ab+2a+2b$ KB。输出列方向分成 $\lceil n/b\rceil$ 组，每份输入跟着读这么多次。行方向有 $\lceil m/a\rceil$ 组，每份权重也跟着读这么多次。输出只写一次。

换到 WS，$a,b$ 现在沿 $K,N$ 取块。保留 $ab$ 个权重块，逐个遍历输入块行，每次配 $a$ 块输入和 $b$ 块部分和。若归约分成 $g=\lceil k/a\rceil$ 组，第一组从零开始写出，后续每组先读回再写出，每个输出块共有 $g+(g-1)=2g-1$ 次传输。把行、列对调即可得到 IS。三种策略的完整计数如下，容量与流量均以 KB 计，尾组只传有效块。

| 计数项 | OS | WS | IS |
|---|---:|---:|---:|
| 分组轴 | $M,N$ | $K,N$ | $M,K$ |
| 输入 | $2mk\lceil n/b\rceil$ | $2mk\lceil n/b\rceil$ | $2mk$ |
| 权重 | $2kn\lceil m/a\rceil$ | $2kn$ | $2kn\lceil m/a\rceil$ |
| 输出 | $4mn$ | $4mn(2g-1)$ | $4mn(2g-1)$ |
| SRAM 容量 | $4ab+2a+2b$ | $2ab+2a+4b$ | $2ab+4a+2b$ |

沿归约轴数分组，WS 的 $g=\lceil k/a\rceil$，IS 的 $g=\lceil k/b\rceil$。表中系数 4 对应 FP32 块。OS 要留下整个输出组，WS 和 IS 分别只留一行或一列输出。

### 存储容量与数据流选择 {#容量怎样改变最省搬运的策略}

给定容量 $S$，实验枚举表中每一种能放下的整数矩形 $(a,b)$，取总搬运量最小的一组。每组结束就释放缓冲，组间没有隐含缓存。堆叠条给出当前构成，曲线扫描容量。机器平衡点滑条表示峰值算力与可持续带宽之比，读数给出哪一项限制理想吞吐。热力图固定 $K,S$ 后重新搜索不同 $M,N$ 的最优分组。格中的等号表示至少两种策略并列。

<iframe src="labs/lab.html?traffic" title="驻留方式与 SRAM 容量" width="100%" height="540" style="border:0"></iframe>

[独立打开驻留方式与 SRAM 容量](labs/lab.html?traffic)

默认形状下，OS 搬运 1536 KB。WS 虽把权重读取降至 256 KB，分段归约却让输出流量增至 768 KB，再加 1024 KB 输入，共 2048 KB。

在实验中固定 A 端口，沿 B 端口的曲线移动工作点，可以重现前面的 96 拍和 64 拍。端口下界只比较同总量的 OS 分组，机器平衡点则用合计字节数与总带宽估计瓶颈。两项读数分别对应独立端口和共享带宽的假设。

把 $M,N,K$ 改成 $1024,64,256$，仍给 64 KB。此时完整权重只有 32 KB，WS 留下 $8\times2$ 个权重块，加一条输入和一条输出共占 56 KB。只搬 $512+32+256=800$ KB，正好达到两份输入各读一次、输出写一次的下界，OS 需要 960 KB。交换 $M,N$，原先权重的优势就转到了输入一侧。

可以直接从表里求出分界。WS 取 $a=k,b=n$，只要 $S\ge 2kn+2k+4n$ 就能达到上述下界。OS 则可以在 $S\ge4mn+2m+2n$ 时留下完整输出。默认形状下这两个阈值分别为 320 和 288 KB。把容量拉到 512 KB，三条线都落到 768 KB。此后再加容量已经省不掉这次矩阵乘的必需读写。

如果这条边界的可持续带宽为 $B_{\rm mem}$ 字节每秒、计算吞吐为 $F$ FLOP/s，总搬运为 $D$ 字节，即使完全重叠也有 $T\ge\max(2MNK/F,D/B_{\rm mem})$。默认 OS 的计算强度是 $2MNK/D\approx42.67$ FLOP/B，机器的 $F/B_{\rm mem}$ 高于它时，搬运项更大。这一判断只对所选边界成立。改变片上互联、保留跨组数据或允许部分和在别处累加，都可能改变排名。

## 计算架构与调度机制

把数据放对地方，仍可能让硬件空等。权重已经留在 PE 里，激活晚到十拍，谁知道这次乘加还不能做？谁能在这十拍里安排别的工作？从这个问题出发，可以区分几种常被统称为“数据流”的设计。

### 指令驱动与数据驱动

考虑四个已经就绪的输入和三个操作：

$$
X=A+B,\qquad Y=C\times D,\qquad Z=X\times Y.
$$

设加法一拍、乘法三拍，两个单元独立。$X,Y$ 同时启动，第 1 拍就绪的 $X$ 要等到第 3 拍才能与 $Y$ 相乘，第 6 拍得到 $Z$。若 $D$ 晚来十拍，$Z$ 也推迟到第 16 拍。用空档处理其他请求只能改善吞吐。

指令驱动的机器可以从指令流中取出最后一条乘法，检查它要读的两个寄存器是否已经可用。数据驱动的实现则可以给最后一个节点安排两个输入槽，先到的 $X$ 占住一个槽，另一个槽收到同一组任务的 $Y$，并且有输出空间和计算资源时，节点才触发。连续处理多组输入还要靠顺序约束或标签配对，避免把第一组的 $X$ 乘上第二组的 $Y$。

| 观察角度 | 机制 | 决定执行的条件 |
|---|---|---|
| 触发方式 | 指令驱动 | 指令进入可发射范围，依赖和资源条件满足 |
| 触发方式 | 数据驱动 | 所需数据到齐，节点可接收工作、可交付结果 |
| 决策时机 | 静态调度 | 编译期安排操作顺序、位置，部分机器还能排到具体周期 |
| 决策时机 | 动态调度 | 运行时根据实际就绪情况选择下一项工作 |

这两组问题可以交叉。编译器可以静态指定 $Z$ 在哪个核上，实际收到 $Y$ 才触发它。芯片也可以按指令流推进，同时动态挑选就绪指令。**Dataflow Mapping** 解释张量循环和存储的对应关系，**Dataflow Architecture** 关注操作怎样按数据依赖组织和触发。知道一块阵列采用 WS，仍然推不出是哪种触发方式。

### 动态调度与静态调度

把 $D$ 看作一次尚未返回的读请求。支持乱序执行的 CPU 可以在指令窗口中寻找无关的就绪操作。GPU 可以换一个 Warp。脉动阵列的处境不同，若只让一边的输入继续走，下一次乘加可能把两个不同的 $k$ 配到一起。可以在边界暂存先到的元素，或者同步停住相关传播路径，直到恢复对齐。是否能让其他分区继续工作，取决于分区是否共享推进信号和缓冲。

等待访存时，调度器可以把发射槽让给其他就绪的 Warp。如 @fig-warp 所示，假设只有一个发射槽，W0 在周期 0 发出读取，到周期 10 才能发射依赖它的下一条指令。只有 W0 时，周期 1 到 9 的发射槽全部空闲。有了 W1、W2 和 W3，调度器就能轮流发射它们的指令。**同样的十拍里，SM 完成了更多工作，W0 的等待时间没有缩短。**

![同一条依赖链，灰格空闲，绿色是其他 Warp 发出的独立指令。简化为单发射模型 [[1]](#ref-1)](images/warp.png){#fig-warp}

驻留 Warp 数占硬件上限的比例称为 Occupancy。若所有 Warp 都在等同一份输入，即使满驻留也无工作可发射。把更多部分和留在寄存器中能减少搬运，却可能降低并发块数，详见 [5.4 节](../04-GPUMicroArch/section.qmd)。

静态调度走另一条路。已知一条流从生产者到消费者要走 $h$ 跳，每跳一拍，生产者本身需要 $L$ 拍，那么第 $t$ 拍启动的操作可以和第 $t+L+h$ 拍的消费者对齐。两路输入路程不同，可以让近的一路晚出发，也可以给它增加缓冲。

### 从功能切片到分布式局部存储

在 Groq 的 Tensor Streaming Processor（TSP）[[17]](#ref-17) 上，指令和数据沿两个方向传播。打开 [Hot Chips 34 第 11 页右图](https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf#page=11) [[18]](#ref-18)，对照 @fig-slices 先从上往下看。指令控制单元（Instruction Control Unit，ICU）把指令沿功能切片纵向送下去，依次驱动各行的 SIMD 运算。再沿一行横着看，数据流穿过不同功能的切片，在指定的周期遇到相应的指令。

![Groq TSP 的两条传播路径。紫色虚线沿切片传递指令，蓝色实线横向传递操作数。依据 Abts 等，ISCA 2020 图 1、2 [[17]](#ref-17) 和 Hot Chips 34，2022 年第 11 页 [[18]](#ref-18) 绘制，省略重复切片](images/slices.png){#fig-slices}

以 $Y=\operatorname{GELU}(XW+B)$ 为例。存储切片（MEM）从 SRAM 读出数据，交换切片（SXM）调整元素排列，矩阵切片（MXM）计算点积，向量切片（VXM）加偏置并做激活，最后把结果写回 SRAM。这条示例路径只描述运算顺序。实际走哪几个切片、何时读偏置，要结合放置位置排定。

假设矩阵运算耗时 4 拍，结果还要走 3 跳，向量切片就在 $t+7$ 拍消费第 $t$ 拍启动的结果。偏置若在 $t+2$ 拍就到了，每拍一份，便要缓冲 5 份，或把偏置读取推迟 5 拍。GPU 的 Warp 调度器可以在运行时另选就绪指令，静态计划则要在编译时把这 5 拍安排好。

切片之间的冲突和到达时间可以预先计算，但外部输入迟到会打乱计划。一种办法是等入口缓冲就绪后再启动整段。例如 MoE 在路由后才能确定每个专家的输入行数，桶内的矩阵乘仍可使用预编译计划。

再看同样重视空间布局的 Cerebras。Sean Lie 在 [Hot Chips 34 第 11、12 页](https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HC2022_Cerebras_Final_v02.pdf#page=12) [[19]](#ref-19) 展示了互联消息如何驱动核心。沿 @fig-fabric 追踪一次 $z\leftarrow z+a\times w$。假设 $a$ 从 Fabric Input 到达，$w$ 和 $z$ 留在本地 SRAM。先看控制路径。消息的颜色（Fabric Color）标识逻辑通道，核心可以据此触发对应的任务。张量控制逻辑借助数据结构寄存器（Data Structure Registers）中的描述符，确定从哪里取得操作数、如何推进地址。再看数据路径。浮点乘加单元（FMAC）接收 $a,w,z$，更新后的部分和可以写回本地，等下一项到来，也可以交给 Fabric Output 送往别的核心。触发任务的消息和参与计算的数值可以分开传送。

![Cerebras 核心内的任务触发与乘加。虚线表示控制，实线表示数据，突出一条 16 位 FMAC 路径。依据 Lie，Hot Chips 34，2022 年第 12 页 [[19]](#ref-19) 和 IEEE Micro，2023 年图 6 [[20]](#ref-20) 绘制](images/fabric.png){#fig-fabric}

收到触发消息还不等于立刻占到计算单元。调度器要检查输入张量可用、输出有空间，并考虑优先级。如果等 $D$ 的任务暂时不能推进，核心可交错执行其他就绪张量的迭代。若下游队列也满了，阻塞会沿依赖反向传播。Groq 的例子把规则流上的相遇时刻交给编译器，Cerebras 的例子展示如何在核内按运行时可用性选工作。两者都需要规划数据路径，等待发生时的决策位置却不同。

假设按输出列切一层投影，每个核组可以留下各自的权重，代价是把同一批输入送到多个地方。若改按归约维切，各组拥有不同的输入和权重，但输出要跨组求和。两种方案的 MAC 数相同，前者考验多播，后者考验归约和等待最慢分片的时间。即使全片 SRAM 总量足够，也要检查每个核的局部容量和路径上最繁忙的链路。

### 并行计算架构的组织与执行

固定 $Y=\operatorname{GELU}(XW+B)$，只追踪 $Y_{ij}$。它用到输入第 $i$ 行、权重第 $j$ 列和一个偏置 $B_j$。无论乘积分给哪些执行单元，都有一个共同的问题。谁能最先拿到完整的点积，并在本地完成偏置和激活？

[同一输出的五种执行路径](labs/lab.html?five)把各阶段分开显示。沿着部分和找到最后一次归约的位置，就能判断激活能否和写回融合。

为什么要等部分和合并才能激活？取两个部分和 $s_1=2,s_2=-2$，偏置为 0。精确 GELU 定义为 $x\Phi(x)$，其中 $\Phi$ 是标准正态分布函数。先归约再激活得到 $\operatorname{GELU}(0)=0$。若两个 PE 先各自激活再相加，结果却是 $2\Phi(2)-2\Phi(-2)\approx1.909$。因此沿 $K$ 拆开的部分和必须在非线性之前汇合。能否把激活融合进写回，取决于最后一次归约在哪里完成。

演示中的 Split-K 是沿归约维拆分工作的映射方法，GPU 和阵列都能采用。SIMD、SIMT 描述指令如何组织并行工作，具体芯片还要决定状态存在哪里、数据如何传递。下表选取五种代表性实现，同一设计可以结合多种机制，例如 Groq 的切片内部也使用 SIMD。

::: {.table-responsive}

| 观察维度 | SIMD 向量处理器 | SIMT GPU | TPU MXU | Groq TSP | Cerebras WSE |
|---|---|---|---|---|---|
| 计算组织 | Lane | Warp 与执行管线 | MAC 阵列 | 功能切片 | 分布式核心 |
| 控制来源 | 向量指令与谓词 | 线程状态与 Warp 调度 | 阵列控制序列 | 编译排程与指令流 | 消息触发与本地调度 |
| 驻留位置 | 向量寄存器 | 寄存器、共享存储 | PE 与局部缓冲 | SRAM 切片 | 核内 SRAM |
| 数据传输 | 寄存器到运算单元 | 分层存储与线程协作 | 相邻 PE 传递 | 跨切片横向传输 | 片上网络 |
| 并行方式 | 向量元素并行 | 多个 Warp 交错执行 | 空间展开与流水 | 多条流同步推进 | 跨核并行 |
| 效率约束 | 向量长度与掩码 | 就绪 Warp 与资源占用 | 形状、填排与供数 | 路径时序与输入波动 | 局部容量与通信 |
| 优化对象 | 循环向量化 | 线程与分块 | 阵列映射 | 指令与数据排程 | 子图划分与消息路由 |

:::

还有一种改变数据路径的办法，把计算放到存储附近，甚至让存储阵列参与运算。前面算过一份权重要读多少次，近存与存算一体还要追问每次读要经过哪些接口、跨越多远的距离。第五章后面的 5.7 至 5.9 会把这条路径继续拆开。

## 大模型结构与系统数据流

现在回到开头的 360 MB。保持权重不变，只改变一次到达的 token 数，就能观察到两种同时发生的变化。阵列里有更多行可以工作，同一份权重也可以服务更多输入。

### Dense 投影的行维映射 {#dense-从训练到-decode}

固定 [5.1 节的上投影](../01-ChipWorkloads/section.qmd)，$K=6144,N=30720$。在 $128\times128$ 阵列上，训练的 4096 行正好排满 32 组，批量 Decode 的 128 行排满一组，单请求只有一行。

从阵列再看一次。对 $128\times128$ 的 OS 阵列，$N$ 恰好对齐，$K$ 足够长，时间利用率达到 $6144/6398\approx96.03\%$。$M=1$ 时乘上 $1/128$，综合利用率只有约 0.75%。若硬件支持把阵列分区，可以让不同分区算同一输入的不同列。若改为切 $K$，则得汇总部分和。这些调整提高阵列利用率，却不会自动减少 360 MB 的权重读取。

如果暂时不能组批，能否让一个 token 占满更多行？假想把原阵列切成 128 个独立的 $1\times128$ 计算组，输入广播到各组，每组接收不同的权重列。$30720/128=240$ 个列块，第一轮放满 128 组，第二轮再放 112 组。此时空间槽位利用率为

$$
U_{\rm space}=\frac{240}{2\times128}=93.75\%.
$$

公平比较的基线是原映射的空间利用率 $1/128\approx0.78\%$。前面的 0.75% 还包含填排损失。分区要求能独立寻址、同时供应不同权重列，还要把同一份激活广播到所有组。

以每个活跃乘加单元每拍消费一个 BF16 权重为例。原映射一行需要 $128\times2=256$ B/拍。分区后第一轮各组读取不同列，合计每拍需要 $128\times128=16384$ 个不同的权重，即 **32 KB/拍**，是原来的 128 倍。第二轮只开 112 组，仍需 28 KB/拍。两轮各走 6144 拍，总量恰好是 $(32+28)\times6144$ KB，即 360 MB。

这是计算端在满速推进时的供数需求。若没有本地预装、预取或复用，上游端口也得跟上这个速率。若权重已分散在各组的局部存储中，外部接口可以提前搬运，但各组的读端口仍要同时供数。空间利用率提高到 93.75% 并不能保证吞吐按比例增加。

### MoE 专家分组与负载分布 {#moe-把一个行维拆成一组分布}

沿用 [5.1 节](../01-ChipWorkloads/section.qmd)的稀疏路由。与 Mixtral [[21]](#ref-21) 一样，LLMSys-500B-A40 按 token 选择专家。这里只计从 256 个路由专家中选出的 16 路，每个专家的上投影为 $[T_e,6144]\times[6144,2176]$。

若有 $T$ 个 token，路由选择数为 $R$，专家总数为 $E$，则 $\sum_e T_e=TR$。每个专家独立按 $P$ 行分块，空专家不启动。把有效行数除以所有实际分配的行槽，得到

$$
\begin{gathered}
U_M=\frac{TR}{P\sum_{e=1}^{E}\lceil T_e/P\rceil},\\
\mathrm{FLOPs}_{\rm up}=2TR\cdot6144\cdot2176.
\end{gathered}
$$

[专家行块实验](labs/lab.html?route)将 512 个 token 展开为 8192 行。均匀轮转时，每个专家得到 32 行，64 行的块只填满一半。若一半 token 全部选前 16 个专家，另一半仍轮转，热门专家各有 272 行，其余各 16 行。共分配 $64(16\times5+240)=20480$ 行，利用率降至 40%。若所有 token 都选前 16 个专家，行块反而全满。

把专家放到 16 台设备上，每台放 16 个。连续放置让专家 $e$ 落在 $\lfloor e/16\rfloor$ 号设备，轮转放置则落在 $e\bmod16$ 号设备。定义设备的有效行数和峰均比为

$$
L_d=\sum_{e:\,\pi(e)=d}T_e,\qquad
R_{\rm load}=\frac{\max_d L_d}{TR/16}.
$$

热点占一半时，连续放置让首台设备接下 $16\times272=4352$ 行，峰均比为 8.5。轮转放置恰好给每台设备分到一个热门专家，峰均比降到 1，行块利用率仍为 40%。**设备间的负载均衡无法消除专家内部的尾块浪费。**

### Attention 的分块归约 {#attention-的矩阵乘之间夹着归约}

对一个 head，注意力输出为 $\operatorname{softmax}(QK^\mathsf T/\sqrt d)V$。第一段矩阵乘产生分数，第二段需要归一化后的权重。每行最大值和分母都依赖整行分数。若每个列块先各自做完 Softmax 就送往下一段乘法，不同块的分母并不一致。

FlashAttention [[22]](#ref-22) 把分数分块消费，关键问题随之变成由谁保留一行的状态。看 [FlashAttention-2 图 3](https://arxiv.org/pdf/2307.08691#page=9) [[23]](#ref-23) 和 @fig-attention 左侧。第一代典型的 Split-K/V 划分让四个 Warp 共享同一组查询行，各自只看一段序列中的键和值。同一行的局部输出分散在不同 Warp，必须借助共享存储交换信息、同步并合并。

![四个 Warp 如何分配查询行与键值行。左侧沿序列切分键和值，右侧切分查询行。依据 Dao，FlashAttention-2（2023）图 3 [[23]](#ref-23) 绘制](images/attention.png){#fig-attention}

右侧改为沿 $Q$ 切行，同一块 $K,V$ 供多个 Warp 读取。每个 Warp 维护自己查询行的最大值、归一化分母与输出向量，沿键块逐步更新。这样省去了为合并同一行局部输出而进行的跨 Warp 写读和同步。装入共享的键和值仍需协作，行内也仍有归约。

::: {.callout-note collapse="true" title="展开在线 Softmax 的状态更新"}

FlashAttention [[22]](#ref-22) 在片上维护每一行已经看过的最大值 $m$、归一化分母 $\ell$ 和未除分母的向量 $o$。对新分数块 $s_j$ 及其值向量 $v_j$，令初值为 $(-\infty,0,\mathbf0)$，跳过完全被掩蔽的块。遇到有效元素后更新

$$
\begin{aligned}
m'&=\max(m,\max_j s_j),\\
\alpha&=\exp(m-m'),\\
\ell'&=\alpha\ell+\sum_j\exp(s_j-m'),\\
o'&=\alpha o+\sum_j\exp(s_j-m')v_j .
\end{aligned}
$$

旧项原来带有因子 $\exp(-m)$，乘上 $\alpha$ 就改用了 $\exp(-m')$。例如前一块最大值是 2，新块最大值是 5，旧分母和旧向量都要乘 $e^{-3}$。所有块看完后输出 $o/\ell$。这样能让分数块算完就释放，无须向片外写出完整的平方级分数矩阵。
:::

### 视频 DiT、多模态与多步推理

沿用 [5.1 节](../01-ChipWorkloads/section.qmd)的视频 DiT [[24]](#ref-24) 计算方式。只取视频部分，30 个时间片各有 $45\times80=3600$ 个位置。固定 @fig-video 中的橙色查询，蓝色区域给出了可以共享同一组键值的范围。

![同一组视频 token 的三种可见范围。行表示时间片，列表示空间位置，橙色查询也能看到自身](images/video.png){#fig-video}

全时空注意力形成一个 $108000\times108000$ 的分数矩阵。按空间分解后有 30 个独立的 $3600\times3600$ 矩阵，按时间分解则有 3600 个 $30\times30$ 的小矩阵。前者可以按帧分配阵列，后者适合把多个位置并排映射，减少空槽。两步分解改变了连接关系和归一化范围，与只改变访问顺序的 FlashAttention 有别。

### 从片上驻留到跨设备交接

把两个计算阶段放到不同设备上，切分位置决定了哪些数据必须离开芯片，也决定了同一请求要跨设备多少次。如 @fig-pools 的 PD 路径所示，DistServe [[25]](#ref-25) 在 Prefill 完成后把前缀的 KV Cache 和请求状态交给 Decode 池。此后每生成一个 token，生成端只需在本地追加新的 K、V。

![上路按阶段交接请求状态，下路在层内往返。依据 DistServe（2024）图 6 [[25]](#ref-25) 与 MegaScale-Infer（2025）图 3、4 [[26]](#ref-26) 简化](images/pools.png){#fig-pools}

图中的 AF 路径却形成了一个往返。将 Attention 与 FFN 分开后，注意力状态和专家权重可以各自驻留，但每经过一个拆分的层，隐藏状态都要沿两池之间的箭头传递一次。MegaScale-Infer [[26]](#ref-26) 的 FFN 池接收激活，合并结果必须在下一层 Attention 开始前返回。

以 LLMSys-500B-A40 为例，假设路由、专家计算、共享专家与合并都在远端 FFN 池。每个 token 只发一份 BF16 隐藏状态，返回一份同宽结果。宽度 $D=6144$，单向 $6144\times2=12$ KB。忽略元数据、重传和协议开销，48 层的双向有效载荷为

$$
\begin{aligned}
Q_{\rm layer}&=2\times6144\times2=24\ \mathrm{KB},\\
Q_{\rm token}&=48\times24\ \mathrm{KB}\\
&=1.125\ \mathrm{MB}.
\end{aligned}
$$

每层每方向发一次，启动耗时 $\tau$，单向有效带宽为 $B$，合发 $b$ 个请求的串行时间为 $96\tau+bQ_{\rm token}/B$。合批摊薄启动开销，单个请求仍要等整批传完。只有独立微批 [[27]](#ref-27) 能在等待期间推进。多轮会话 [[28]](#ref-28) 还要考虑跨轮驻留。具体链路见 [5.5 节](../05-GPUMacroArch/section.qmd#moe-dispatchcombine-与数据局部性)。

## 总结与思考

开篇的 30720 个输出都能独立计算。把阵列行绑定到 token，空间利用率只有 0.78%。分区处理不同输出列可以提高到 93.75%，代价是要同时供应更多权重。若每拍只能读出 16 KB，又没有提前装载，第一轮的 128 个分区最多能同时用上几个？

::: {.callout-note collapse="true" title="配图来源与许可"}

NVIDIA [CUTLASS 4.2.1 原图](https://docs.nvidia.com/cutlass/4.2.1/_images/gemm-hierarchy-with-epilogue.png) 保留完整分块和写回路径，见 [BSD-3-Clause 声明](images/CUTLASS-LICENSE.txt)。其余机制图为教学示意，图注列出相应原始资料。GPU 线程层次参见 [NVIDIA 图 3](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#thread-blocks-and-grids)，Groq 的切片和数据传播见 [Abts 等图 1、2](https://doi.org/10.1109/ISCA45697.2020.00023)，Cerebras 的控制与载荷路径另见 Lie [[20]](#ref-20) 的图 6。

经典 SIMD 和 SIMT 图依据 ZOMI 团队 AISystem [[2]](#ref-2) 的 [02SIMT_SIMD02.png](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/images/02SIMT_SIMD02.png) 与 [02SIMT_SIMD06.png](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/images/02SIMT_SIMD06.png) 重绘，重新排印文字和连线，保留原图的组织结构。原图版权归原作者，参见 [Apache License 2.0](images/AISystem-LICENSE.txt)。
:::

## 参考与引用
1. []{#ref-1}**编程指南** NVIDIA，[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html)，12.6.0
2. []{#ref-2}**课程** ZOMI 团队，[SIMD & SIMT 与芯片架构](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/02SIMTSIMD.md)，AISystem，版本 0eb42d1
3. []{#ref-3}**技术文档** Intel，[Intel® AVX-512 Instructions](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-avx-512-instructions.html)
4. []{#ref-4}**技术文档** Arm，[SVE and Neon coding compared](https://developer.arm.com/-/media/Arm%20Developer%20Community/PDF/Learn%20the%20Architecture/102131_0100_01_SVE_and_Neon_coding_compared.pdf?revision=feaaf72e-a941-461c-bd92-0d960d0f8615)，Issue 0101，2020
5. []{#ref-5}**指令集规范** RISC-V International，[“V” Standard Extension for Vector Operations, Version 1.0](https://docs.riscv.org/reference/isa/unpriv/v-st-ext.html)
6. []{#ref-6}**论文** Perotti 等，[Ara2: Exploring Single- and Multi-Core Vector Processing with an Efficient RVV 1.0 Compliant Open-Source Processor](https://arxiv.org/abs/2311.07493v2)，arXiv:2311.07493v2，2024
7. []{#ref-7}**编程指南** NVIDIA，[1.2. Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)，CUDA Programming Guide
8. []{#ref-8}**论文** Fung、Aamodt，[Thread Block Compaction for Efficient SIMT Control Flow](https://people.ece.ubc.ca/~aamodt/papers/wwlfung.hpca2011.pdf)，HPCA 2011
9. []{#ref-9}**白皮书** NVIDIA，[NVIDIA Tesla V100 GPU Architecture](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)，WP-08608-001_v1.1，2017
10. []{#ref-10}**编程指南** NVIDIA，[5.4. C/C++ Language Extensions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)，CUDA Programming Guide
11. []{#ref-11}**工程文档** NVIDIA，[Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/4.2.1/media/docs/cpp/efficient_gemm.html)，CUTLASS 4.2.1
12. []{#ref-12}**课程讲义** Shaaban，[Systolic Architectures](https://web.cecs.pdx.edu/~mperkows/temp/May22/0020.Matrix-multiplication-systolic.pdf)，EECC756，2003
13. []{#ref-13}**论文** Jouppi 等，[In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760)，ISCA 2017，arXiv:1704.04760
14. []{#ref-14}**会议演讲** Norrie 等，[Google’s Training Chips Revealed: TPUv2 and TPUv3](https://hc32.hotchips.org/assets/program/conference/day2/HotChips2020_ML_Training_Google_Norrie_Patil.v01.pdf)，Hot Chips 32，2020
15. []{#ref-15}**架构文档** Google Cloud，[TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)
16. []{#ref-16}**论文** Chen 等，[Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks](https://www.cs.cmu.edu/~15740-f20/papers/isca16-chen-eyeriss.pdf)，ISCA 2016
17. []{#ref-17}**论文** Abts 等，[Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads](https://doi.org/10.1109/ISCA45697.2020.00023)，ISCA 2020
18. []{#ref-18}**技术演讲** Abts，[The Groq Software-defined Scale-out Tensor Streaming Multiprocessor](https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf)，Hot Chips 34，2022
19. []{#ref-19}**会议演讲** Lie，[Cerebras Architecture Deep Dive: First Look Inside the HW/SW Co-Design for Deep Learning](https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HC2022_Cerebras_Final_v02.pdf)，Hot Chips 34，2022
20. []{#ref-20}**论文** Lie，[Cerebras Architecture Deep Dive: First Look Inside the Hardware/Software Co-Design for Deep Learning](https://8968533.fs1.hubspotusercontent-na2.net/hubfs/8968533/IEEE%20Micro%202023-03%20Hot%20Chips%2034%20Cerebras%20Architecture%20Deep%20Dive.pdf)，IEEE Micro 43(3)，2023
21. []{#ref-21}**论文** Jiang 等，[Mixtral of Experts](https://arxiv.org/abs/2401.04088)，arXiv:2401.04088，2024
22. []{#ref-22}**论文** Dao 等，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)，NeurIPS 2022，arXiv:2205.14135
23. []{#ref-23}**论文** Dao，[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)，ICLR 2024，arXiv:2307.08691
24. []{#ref-24}**论文** Peebles、Xie，[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)，ICCV 2023，arXiv:2212.09748
25. []{#ref-25}**论文** Zhong 等，[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf)，OSDI 2024
26. []{#ref-26}**论文** Zhu 等，[MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/pdf/2504.02263)，arXiv:2504.02263，2025
27. []{#ref-27}**行业分析** Patel 等，[GTC 2026 – The Inference Kingdom Expands](https://newsletter.semianalysis.com/p/nvidia-the-inference-kingdom-expands)，SemiAnalysis，2026
28. []{#ref-28}**行业分析** Bennett 等，[Computation and Data Movement for Inference](https://newsletter.semianalysis.com/p/computation-and-data-movement-for)，SemiAnalysis，2026
