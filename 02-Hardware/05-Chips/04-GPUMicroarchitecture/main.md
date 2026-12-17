<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.4 GPU 微架构 (DONE)

一个线性层一次处理 256 个 token。现在多来一个 token，乘加量只增加了 $1/256$，约 0.39%。如果 GPU 原来一轮恰好能算完，多出来的这一行却可能要单独等上一轮。再把输入改回 256 行，按专家路由分成四组，乘加量没变，也可能出现同样的等待。

[上一节](../03-ParallelDataflow/section.qmd)讨论了计算怎样分给并行单元。这里沿着一块输出继续往下看。它在什么时候能分到一个流式多处理器（Streaming Multiprocessor，SM）？分到以后，哪些线程能发出下一条指令？当矩阵乘加还在进行时，谁能把下一块输入搬进来，又由谁决定上一块输入可以被覆盖？

## 从模型算子到 SM

先考虑一个没有偏置的线性层。输入 $X$ 的每一行和权重 $W$ 的每一列做一次点积，得到输出 $Y$ 的一个元素。

$$
\begin{aligned}
Y&=XW,\quad Y\in\mathbb R^{M\times N},\\
X&\in\mathbb R^{M\times K},\quad W\in\mathbb R^{K\times N}.
\end{aligned}
$$

固定 $K=N=4096$，一次乘加计两次浮点运算，数学工作量为 $2MNK$ FLOPs。这个数随 $M$ 线性增长。要知道 GPU 需要调度多少份工作，还得知道行从哪里来，哪些行能放进同一个分块。

### Dense、MoE 与输出分块

Dense 预训练常把 batch 和序列维展平，一批 token 共用一份 $W$。自回归 decode 时，每条活跃序列通常只贡献一行。MoE 又多了一道分组，送往专家 $e$ 的 $M_e$ 行只乘自己的 $W_e$。即使把几个专家的输入紧挨着存放，跨过专家边界，右侧矩阵就换了。

其他模型也可以沿着输入的行维追到硬件。下表讨论的是投影层收到的输入，变长序列按实现可能已经去掉 padding，视频和语音也可能已经过压缩。

|工作负载|投影的行来自哪里|影响执行的直接因素|
|---|---|---|
|Dense 预训练|本次参与投影的 token|同一权重块能供多少行复用|
|Dense decode|本步送入模型的 token|输出块能否铺开，权重读取能否摊薄|
|MoE|路由到同一专家的 token 副本|专家边界、空块和尾块|
|视频 DiT|时空 Patch|每次去噪要重复计算的块数|
|语音生成|音频帧或潜变量序列|长度差异与 padding 工作量|
|世界模型|参与更新的时空状态|可并行的状态数与跨步依赖|

一次普通 CUDA Kernel 启动产生一个 Grid，里面有多个 Thread Block，也称协作线程数组（Cooperative Thread Array，CTA）。@fig-gpu-index 中每个方框有 256 个线程，块内的 `threadIdx.x` 都从 0 开始。第 1 块的线程 0 通过 `blockIdx.x * blockDim.x + threadIdx.x` 得到全局下标 256。这里处理的是向量加法，每个线程写一个结果。

![一维 Grid 中的线程编号与向量元素，ZOMI 团队 [[1]](#ref-1)](images/02SIMT_SIMD09.png){#fig-gpu-index}

矩阵乘法（GEMM）通常让整个 CTA 合作完成一个输出块（Tile）。设块形状为 $B_M\times B_N$，块坐标为 $(i,j)$，这个 CTA 就要把 $X$ 的第 $i$ 个行带和 $W$ 的第 $j$ 个列带沿 $K$ 分段相乘、相加。先假设一个 CTA 只算一块输出，$K$ 维不拆给其他 CTA。覆盖输出需要的块数为

$$
\begin{aligned}
G_M&=\lceil M/B_M\rceil,\quad G_N=\lceil N/B_N\rceil,\\
G&=G_MG_N.
\end{aligned}
$$

向上取整在矩阵边缘留下空位。@fig-gpu-edge 左边的 $256\times256$ 输出用四块 $128\times128$ 正好覆盖。右边只加一列，虚线内就多出两个块。边界判断可以防止越界读写，落在边缘的矩阵指令却往往仍按完整形状执行。NVIDIA 的矩阵乘指南 [[2]](#ref-2) 将这种整块分配带来的离散变化称为 Tile Quantization。

![输出宽度从 256 到 257 时的覆盖范围，NVIDIA Figure 6 [[2]](#ref-2)](images/tiling-ex.svg){#fig-gpu-edge width=80%}

把边界从矩阵末尾移到每个专家末尾。取 $B_M=64,B_N=128$，先只看一个列块。Dense 的 256 行用 4 个行块。为了单独考察分组代价，假设每行只送往一个专家，各专家的 $K,N$ 相同，路由结果是 $(129,63,48,16)$。第一个专家的第 129 行就需要单独开一块。四个专家共用

$$
\begin{aligned}
G_M^{\rm MoE}&=\sum_e\left\lceil M_e/B_M\right\rceil\\
&=3+1+1+1=6,\\
\eta_{\rm tile}&=\frac{\sum_e M_e}{B_M G_M^{\rm MoE}}\\
&=\frac{256}{384}=66.7\%.
\end{aligned}
$$

这里 $N$ 正好整除，行填充率也就是输出位置的有效比例。把第一个专家的一行移给第二个，分布变成 $(128,64,48,16)$，立刻省掉一个行块，合计少了 32 个 CTA。真实路由由模型决定，不能为了凑整随意改派 token。Kernel 能做的是换块形状，或用 Grouped GEMM 把各专家的块放进同一个任务集合，让空闲的 SM 继续领下一块。

再看全芯片。假设有 $S$ 个 SM，每个 SM 同时处理一个等时 CTA，一批能同时处理的块称为一波（Wave）。按此假设，执行波数和所有波次合计的槽位利用率为

$$
\begin{aligned}
n_{\rm wave}&=\left\lceil G/S\right\rceil,\\
\eta_{\rm wave}&=\frac{G}{S\,n_{\rm wave}},\\
\eta_{\rm tile}\eta_{\rm wave}&=\frac{M}{B_M}\frac{G_N}{S\,n_{\rm wave}}.
\end{aligned}
$$

按 H100 SXM5 [[3]](#ref-3) 实际启用的 132 个 SM 计算，Dense 的 128 个 CTA 一波完成，MoE 的 192 个 CTA 需要两波。切回 Dense，把 $M$ 从 256 调到 257，CTA 数从 128 增至 160，第二波只有 28 个块。**蓝线的下降来自块内空位，橙线的下降来自末波空位。** 两者的乘积只在上述等时假设下度量有效工作比例。

<iframe src="labs/lab.html?tile" title="Dense 与 MoE 的分块和波次" width="100%" height="820" style="border:0"></iframe>

试着把行块缩到 32。默认 MoE 分布变成 $5+2+2+1=10$ 个行块，有效行升到 80%，却要调度 320 个 CTA。小块通常更快完成，单凭波数也就无法判断两个 Kernel 的快慢。真实设备上，先完成的 SM 可以立刻接手新工作，波与波之间没有全局屏障。

NVIDIA 在 A100-SXM4-80GB 上固定 $256\times128$ 输出块，得到两组很有区分度的结果。先看 @fig-gpu-quant 的右图，$M=27648$ 正好有 108 个行块，$N$ 每越过 128 的倍数，都会多出完整的 108 块。中图的执行时间随之跳升，左图按有效 FLOPs 计算的吞吐随之下降。在相邻两个台阶之间，列数逐渐填满，耗时变化小，吞吐又爬升。

![固定块形状时的吞吐、耗时与块数，CUDA 11.2、cuBLAS 11.4，NVIDIA Figure 7 [[2]](#ref-2)](images/tile-quant.svg){#fig-gpu-quant}

把 $M$ 改为 2304，每多一个列块只增加 9 个 CTA。@fig-gpu-wave 的右图几乎是一条斜线，中图仍有明显台阶。$N=1536$ 时有 $9\times12=108$ 个块，正好铺满这块 A100。增加到 1544 后，剩下 9 块只占下一波的 $1/12$，却几乎又花了一整波的时间。这就是 Wave Quantization。实际矩阵库可在形状变化时切换算法，锯齿的位置也会跟着变。

![块数缓慢增加时出现的整波耗时台阶，NVIDIA Figure 8 [[2]](#ref-2)](images/wave-quant-effects.svg){#fig-gpu-wave}

### CTA 驻留、Warp 调度与指令发射

一个 CTA 获得执行机会，首先要在一个 SM 上分到足够的资源。沿 @fig-gpu-chip 的绿色计算区看，完整 GH100 设计有 8 个图形处理簇（GPC），每个 GPC 有 9 个纹理处理簇（TPC），每个 TPC 内有两个 SM，共 144 个。中间蓝色区域是共享的 L2，两侧是通往 HBM 的接口。上面的算例采用实际产品 H100 SXM5 的 66 个 TPC，合计 132 个 SM。

![完整 GH100 的计算簇、L2 和显存接口，NVIDIA Figure 3 [[3]](#ref-3)](images/gh100.png){#fig-gpu-chip}

放大其中一个 SM。@fig-gpu-sm 的四个分区各有 Warp Scheduler、Dispatch Unit 和一组寄存器。一个 256 线程的 CTA 被拆成 8 个 Warp，每个 Warp 32 个线程。调度器从分配给自己的 Warp 中挑选指令，普通 FP32 乘加可以送往 CUDA Core，地址对应的加载和存储交给 LD/ST 单元，矩阵乘加走 Tensor Core。底部的共享内存使不同 Warp 能交换数据。

![Hopper SM 的四个执行分区与共享资源，NVIDIA Figure 4 [[3]](#ref-3)](images/sm.png){#fig-gpu-sm width=80%}

调度器面对的是指令之间的依赖。例如线程先执行 `x = A[i]`，再执行 `y = fmaf(x, w, y)`。加载发射后，结果可能还在路上。@fig-gpu-front 下方的指令缓冲区（I-Buffer）可以已有乘加指令，记分牌（Scoreboard）却仍记录着源寄存器的未完成写入。此时发射另一条独立指令，计算单元就不必陪着这次加载等待。

![经典 SIMT 前端中的取指、依赖检查、发射和操作数收集，ZOMI 团队 [[1]](#ref-1)](images/02SIMT_SIMD06.png){#fig-gpu-front}

这张经典图用 SIMT Stack 表示分支重汇合。Volta 引入独立线程调度（Independent Thread Scheduling）[[4]](#ref-4)，能为线程分别维护程序计数器等执行状态。Warp 仍然是重要的发射单位，但同一 Warp 内用共享内存传递结果时，也要按参与线程正确使用 `__syncwarp(mask)` 等同步原语。跨 Warp 的整块协作常用 `__syncthreads()`，所有应参与的线程都必须到达。

在 Nsight Compute 的调度统计 [[5]](#ref-5) 中，可以把一次选择分成三层。**Active** 表示 Warp 已驻留且尚未结束。**Eligible** 表示下一条指令的依赖、同步及相应发射条件已经满足。**Issued** 表示调度器这一次选中了它。已经发射的加载可以过很多周期才写回结果。

@fig-gpu-issue 用三个 Warp 演示一个发射槽。第 0 拍 W0 发出加载，绿色的 W1 和 W2 就绪但未被选中。第 1 至 3 拍，W0 等数据，另外两个 Warp 接着发射。这里假设只有 W0、W1 参加同一个局部屏障，第 6 拍两者都在等屏障放行，W2 又在等数据，发射槽空了一拍。第 7 拍三者都就绪，只选了 W2。色块表示调度状态，蓝色 FMA 只标发射时刻。

![单个调度器的发射示意。橙色为加载，灰色等数据，紫色等屏障，绿色就绪未选中](images/issue.png){#fig-gpu-issue}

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

以计算能力 9.0 的 H100 [[6]](#ref-6) 为例，每 SM 最多 32 个 CTA、64 个 Warp、65536 个 32 位寄存器，最大共享内存配置为 228 KiB。CUDA 每块保留 1 KiB，用户每块最多申请 227 KiB。下方按每线程 $r$ 个寄存器估算 $R_{\rm CTA}=Tr$，共享内存计入保留量。硬件实际还要按粒度取整，超过默认静态容量的配置需要动态共享内存和相应的显式授权。

<iframe src="labs/lab.html?occ" title="寄存器与共享内存的理论驻留热力图" width="100%" height="580" style="border:0"></iframe>

沿 64 KiB 那一行读。每块 256 个线程，$r=96$ 时寄存器只够两块，共享内存够三块，最终驻留 16 个 Warp，理论 Occupancy 为 25%。把 $r$ 降到 64 后寄存器够四块，实际受共享内存限制只能放三块，升到 37.5%。继续压缩寄存器已经无助于驻留，还可能把临时值溢出到局部内存，增加加载和存储。

反过来，如果多几个寄存器就能保留第二组独立累加器，程序可以在一条乘加等待前一轮结果时推进另一条依赖链。这是指令级并行，与切换 Warp 隐藏延迟可以互补。即使驻留达到 100%，所有 Warp 同时等数据，或者整个 Kernel 只在做归约，Tensor Core 仍可能空闲。实测 Occupancy 还会受到 Grid 大小、启动和收尾的影响。

## 数据进入 SM 的路径

回到一个正在执行的 CTA。它要反复取出两小块输入，更新同一块输出。一次加载能让多少次乘加受益，取决于数据进来时用了多少次访问，以及进来后能留多久。

### 从全局加载到共享内存复用

将输出块改为 $128\times128$，沿 $K$ 每次取 64 个元素。一次迭代读入 $128\times64$ 的激活块和 $64\times128$ 的权重块。每个激活元素与 128 个输出列相关，每个权重元素又用于 128 行。如果各线程各自从全局内存反复取同一元素，就要依赖缓存消除重复流量。让整个 CTA 合作把它们放进共享内存（Shared Memory，SMEM），程序就能明确安排哪些 Warp 重用这些数据。

@fig-gpu-copy 左边先用全局加载把值写进线程寄存器，再用共享存储指令把值放进 SMEM。右边从 Ampere 的 `cp.async` [[7]](#ref-7) 开始，硬件可以把全局内存中的数据直接送到指定的共享地址，省掉用来中转数据的寄存器。Hopper 的 Tensor Memory Accelerator（TMA）还能按张量描述符搬运整块。右侧留白的寄存器仍要保存地址、控制状态和参与计算的值。

![同一输入块的两条搬运路径。橙色表示传输，绿色表示存放数据的位置](images/copy.png){#fig-gpu-copy}

图中从全局内存出发的箭头表示地址空间。一次全局加载可能在缓存就得到响应。两个相邻 CTA 需要同一权重块时，后发的请求有机会命中 L2，即便它们运行在不同 SM 上。相比之下，一个 CTA 不能凭同一个普通共享地址直接读取相邻 CTA 的缓冲区。

|位置|这次 GEMM 保留的内容|复用条件或限制|
|---|---|---|
|HBM|完整权重、激活和最终输出的后备存储|从片外读入受带宽限制|
|L2 Cache|可能被其他 CTA 再次读取的缓存行|再次访问之前未被替换|
|L1 Cache|局部加载的数据|指令的缓存策略与局部性，部分路径可绕过|
|SMEM|当前块和预取的后续块|显式安排布局、同步及覆盖时机|
|Register File|线程操作数、地址、部分和|活跃值数量和每 SM 的寄存器预算|
|Tensor Memory（TMEM）|Blackwell SM100 上的矩阵累加状态等|显式分配和专门的访问指令|

把复用写成一个数。若输入元素各占 $b$ 字节，一轮归约宽度为 $B_K$，每块输入只从全局地址空间取一次，暂不计输出写回，则这一级的输入算术强度为

$$
\begin{aligned}
I_{\rm in}&=\frac{2B_MB_NB_K}{b(B_MB_K+B_KB_N)}\\
&=\frac{2B_MB_N}{b(B_M+B_N)}.
\end{aligned}
$$

BF16 下，上面的块每轮做 2,097,152 FLOPs，读取 32 KiB，得到 64 FLOP/B。把 $B_M$ 减半，变成 $128/3\approx42.7$ FLOP/B。现在可以解释为什么小专家用较小行块时，填充改善却可能遇到新的瓶颈。权重块大小没变，摊到的输出行却少了一半。单独加大 $B_K$ 会同时增加搬运量和计算量，公式里恰好消去，但每个缓冲槽需要的容量增长了。以上是 CTA 输入请求的口径，不能直接拿来推算 HBM 实际流量。

### 访存合并与 Bank Conflict

即使每次都读 32 个 FP32，线程地址的排列也会改变硬件工作量。先看全局内存。取一个 32 B 对齐的基址，加上 $o$ 个 32 位字的偏移，线程 $i$ 以正整数步长 $s$ 访问。按 CUDA 最佳实践指南 [[8]](#ref-8) 中计算能力 6.0 及以上设备的 32 B 扇区口径，一次 Warp 标量加载覆盖的扇区数为

$$
\begin{aligned}
A_i&=\mathrm{Base}+4(o+is),\\
n_{\rm sector}&=\left|\left\{\left\lfloor\frac{o+is}{8}\right\rfloor:
0\le i<32\right\}\right|.
\end{aligned}
$$

连续且对齐时，8 个字落在一个扇区，32 个线程只需 4 个扇区。整体右移一个字，最后一个线程伸进第五个扇区，有效比例从 $128/128$ 降至 $128/160=80\%$。其他 Warp 可能复用已经取来的扇区，比例描述的是本次请求的覆盖情况。

再把同一组相对地址用于 SMEM。按连续 32 位字轮流映射到 32 个 Bank 的规则，$\mathrm{Bank}_i=(o+is)\bmod32$。若间隔 $p$ 个线程第一次回到同一 Bank，则 $ps$ 是 32 的倍数。最小正解为 $p=32/\gcd(s,32)$，故一次 Warp 访问涉及 $p$ 个 Bank，每个 Bank 要服务的不同字数为

$$
c_{\rm bank}=\frac{32}{p}=\gcd(s,32).
$$

这个推导限定为每线程一个不同的 32 位字。同一字的共享读取可以广播，向量加载和矩阵加载也要按实际请求拆分分析。实验中调节起点偏移可以平移 Bank 分布，却不改变重复周期。

<iframe src="labs/lab.html?stride" title="全局扇区与共享内存 Bank 映射" width="100%" height="540" style="border:0"></iframe>

固定 $o=0$，取曲线中的几个点。步长达到 8 以后，每个线程已经独占一个全局扇区。橙线仍在剧烈变化，因为共享内存按余数分配访问。

|步长（字）|1|2|8|16|32|33|
|---|---:|---:|---:|---:|---:|---:|
|全局扇区数|4|8|32|32|32|32|
|每个被访问 Bank 的不同字数|1|2|8|16|32|1|

矩阵转置恰好能利用两套规则的差别。下面的 CUDA Kernel 用一个 $32\times8$ 线程块转置一块 $32\times32$ 的 FP32 数据，每线程分四次处理。输入和输出为两个独立的行主序数组，边长 $n$ 为 32 的正整数倍，Grid 两维均为 $n/32$。将模板参数 `Pad` 分别设为 0 和 1 即可对照。

```cpp
template<int Pad>
__global__ void transpose(float* out, const float* in, int n) {
    __shared__ float tile[32][32 + Pad];
    int x = threadIdx.x, y = threadIdx.y;
    int col = 32 * blockIdx.x, row = 32 * blockIdx.y;
    for (int j = 0; j < 32; j += 8)
        tile[y+j][x] = in[(row+y+j)*n + col+x];
    __syncthreads();
    for (int j = 0; j < 32; j += 8)
        out[(col+y+j)*n + row+x] = tile[x][y+j];
}
```

同一个 Warp 中 $x$ 连续变化，两次全局访问都沿行方向合并。交换下标发生在共享内存内部。读 `tile[x][y+j]` 时，行距 32 让所有线程落到同一 Bank，改成 33 后，每前进一步恰好多移一个 Bank。代价是每块多占 $32\times4=128$ B。若直接在全局地址上把步长改成 33，仍会覆盖 32 个扇区。

NVIDIA 的对照实验 [[8]](#ref-8) 在 Tesla V100 上计算 $C=AA^\top$。用共享内存使全局读取合并后，有效带宽为 140.2 GB/s，进一步消除转置块的 Bank Conflict 后达到 199.4 GB/s。这个数来自矩阵乘 Kernel，不能视作上面独立转置代码的实测结果。


## Tensor Core 与异步流水线

一次 $128\times128$ 的输出更新会产生 16384 个部分和。输入每前进 64 个元素就换一批，这些部分和却要一直留到 $K=4096$ 的归约全部结束。设计矩阵 Kernel 时有两种寿命相差很大的状态要安排。短寿命的输入需要尽早搬进来，长寿命的累加器则要找到足够大的常驻空间。

### 从矩阵指令到累加器

Tensor Core 执行矩阵乘加（Matrix Multiply-Accumulate，MMA）。用 $D=AB+C$ 描述一次更新，$A,B$ 是这一次的输入，$C$ 是先前的部分和。用 $C^{(0)}=0$ 开始，第 $t$ 轮将 $A_t=X_{i,t}$ 和 $B_t=W_{t,j}$ 送进来，计算

$$
\begin{aligned}
C^{(t+1)}&=A_tB_t+C^{(t)},\\
Y_{i,j}&=C^{(K/B_K)}.
\end{aligned}
$$

这里假设整除。相邻两轮写同一个 $C$，后一轮要读取前一轮刚写出的值，存在写后读依赖，下一轮的 $A,B$ 却可以独立准备。再把 $C$ 划成若干小块，不同小块的累加链也能交错推进。选择块大小，实际是在选择能同时保留多少条这样的链。

以 Ampere 上一种 BF16 输入、FP32 累加的映射为例。@fig-gpu-tiles 从左向右每次放大蓝色区域。第一幅只画出输出的前四个 CTA 列块，蓝色覆盖一个 $128\times128$ 块。第二幅把它分给四个 Warp，每个 Warp 负责 $64\times64$。第三幅的每个小格才对应一次 `m16n8k16` 指令在输出平面覆盖的范围。最右边放大一个片段，蓝格标出 lane 0 持有的四个累加值。

![从输出块到 Warp 的 MMA 输出片段。各层独立缩放，归约维垂直于输出平面](images/tiles.png){#fig-gpu-tiles}

PTX 指令集 [[9]](#ref-9) 用 `m16n8k16` 指明一次更新的三个维度。下列指令中的花括号表示每个线程提供的寄存器组，省略了声明和装载。每个线程带来 4 个打包的 A 寄存器、2 个打包的 B 寄存器，每个寄存器容纳两个 BF16。全 Warp 合起来刚好是 $32\times8=256$ 个 A 元素和 $32\times4=128$ 个 B 元素。

```ptx
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
    {d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {c0, c1, c2, c3};
```

输出 $16\times8=128$ 个 FP32，每线程分到四个。以 lane 编号 $q$ 为例，令 $g=\lfloor q/4\rfloor,\ h=q\bmod4$。这个线程持有第 $g$ 和 $g+8$ 行、第 $2h$ 和 $2h+1$ 列的四个交点。lane 0 更新第 0、8 行的前两列，lane 1 更新同两行的后续两列。这样分散在线程寄存器里的矩阵片段称为 Fragment。Warp 协同执行一条指令，单个线程手里的输入不足以独立完成这四个点积。

把指令数乘回来。一个 Warp 覆盖 $64/16\times64/8=32$ 个输出片段，每轮 $B_K=64$ 又要对每个片段更新 4 次。四个 Warp 合计发出 $4\times32\times4=512$ 次 Warp 级 MMA。每次做 $2\times16\times8\times16=4096$ FLOPs，乘积正好是前面算出的 2,097,152 FLOPs。这是 PTX 层的工作分解，不能把 512 当作硬件周期数，具体机器指令还要看目标架构和编译结果。

更紧的是寄存器。每线程要同时保存 $32\times4=128$ 个 FP32 部分和，整个 CTA 光累加器就需要 16384 个 32 位寄存器。若再给每线程 32 个寄存器放输入和临时值，每块要 $128\times160=20480$ 个寄存器。在 65536 个寄存器的预算下，单看这一项就从最多四块降为三块。这里用的是四个 Warp、128 个线程，和前面热力图默认的 256 线程配置不同。

沿 @fig-gpu-gen 横向比较同一批输入到了 SMEM 以后发生什么。左列要把操作数按 Fragment 装入寄存器。中列可以把共享内存中的位置和布局编码成描述符，直接交给矩阵指令。右列连长时间存活的累加结果也有了专门的位置。图中选择两输入都来自 SMEM 的异步路径，描述符传递的是地址和布局信息，矩阵数据本身仍留在 SMEM 中供硬件读取。

![Ampere、Hopper 和 Blackwell SM100 的典型矩阵计算路径，紫色为操作数的提供方式，底行为累加位置](images/generations.png){#fig-gpu-gen}

**Ampere 的 Warp 协作。** Volta [[4]](#ref-4) 已经引入 Tensor Core。到 Ampere，可以在同一循环中先用 `cp.async` 提前搬入后续输入，再用 `ldmatrix` 等指令按矩阵布局从 SMEM 装入当前片段。`mma.sync` 要求 Warp 内线程按规定共同执行。这里的 `sync` 限定指令参与关系，不能用它代替前面异步拷贝的完成等待。

**Hopper 的 Warpgroup 协作。** 四个连续且按组对齐的 Warp 组成一个 Warpgroup，共 128 个线程。以 `wgmma.mma_async` 的 BF16 路径为例，B 从 SMEM 读取，A 可用 SMEM 描述符，也有寄存器形式。一次 $64\times128\times16$ 更新的 8192 个 FP32 结果分布在 128 个线程中，平均每线程 64 个累加值。若要覆盖上下两块这样的输出并同时保留结果，平均又回到 128 个。减少输入中转并没有消除累加器压力。

**Blackwell SM100 的累加存储。** 第五代 Tensor Core 使用的 TMEM [[9]](#ref-9) 按 128 行、512 列组织，每格 32 位，合计 256 KiB。以一个紧凑的 $128\times128$ FP32 结果为例，逻辑上要 64 KiB，相当于占用 128 个完整列。把部分和从通用寄存器移到这里，地址计算、预取和后处理就能使用更多寄存器。新的限制是 TMEM 的列分配、生命周期和读出开销。

在 CUTLASS 的 `tcgen05` 编程示例 [[10]](#ref-10) 中，程序先取得分配的 TMEM 基址，再把累加器布局绑定到这段空间。B 使用 SMEM 描述符，支持的形式中 A 也能从 TMEM 读取。矩阵操作完成后，若要在普通算术单元上加偏置或做激活，线程需用 `tcgen05.ld` 等操作把片段取回寄存器，等待读出完成，再做后处理（Epilogue）。最后一个使用者结束后才能释放相应空间。分配两份输出让后处理和下一块 MMA 重叠，也会占用两份列预算。

这里还有一个容易从指令名字上读错的变化。`tcgen05.mma` [[9]](#ref-9) 由一个线程发起整次矩阵操作。`cta_group::1` 使用一个 CTA 的相应资源，`cta_group::2` 则让集群内按规则配对的两个 CTA 共同提供资源。发起时对端 CTA 必须仍然活跃，双方要协调输入准备、结果分布和退出时机。可用 `tcgen05.commit` 将先前操作的完成通知关联到 `mbarrier`，后续读者据此同步。若把 Warp 集体发射的习惯照搬过来，让 32 个线程各发一次，就会重复发起操作。

|架构|发起方式|输入与累加位置|结果使用条件|
|---|---|---|---|
|Ampere|一个 Warp 协作|输入和累加片段都在寄存器|满足指令数据依赖，另行等待拷贝|
|Hopper|四个 Warp 协作|从 SMEM 读输入，A 也可在寄存器中，结果累加到寄存器|等待相关异步矩阵指令组完成|
|SM100|一个线程发起，支持单 CTA 或 CTA 对|从 SMEM 读输入，部分形式的 A 可在 TMEM 中，结果累加到 TMEM|等待矩阵操作完成及后续读出完成|

把两种名称相近的硬件放回这张表就容易区分了。**TMA 负责搬运，TMEM 负责保存矩阵状态。** Hopper 已经能用 TMA 加载输入，累加器依然在寄存器中。到了 SM100，两者可以在同一个 Kernel 中同时工作。

### TMA、生产者与消费者

先把迭代展开两次。若只有一个 SMEM 缓冲槽，计算第 0 块时，第 1 块即便已经知道地址，也不能把数据写进同一位置。增加第二个槽后，计算读槽 0，搬运写槽 1。下一轮二者交换。再一般些，设有 $D$ 个槽，第 $i$ 块使用 $i\bmod D$，它只需要等第 $i-D$ 块的最后一个读者离开。

Ampere 可以由同一批线程交错执行拷贝和计算。每个线程发起若干 `cp.async`，用 `cp.async.commit_group` 划分提交组，`cp.async.wait_group` 等待必要的组完成。等待针对发起线程自己的拷贝组。如果接下来一个 Warp 会读另一个 Warp 搬来的值，还需要实现跨线程的可见性和同步。把等待紧跟在每一次拷贝后面，指令虽是异步的，程序却没有留下可重叠的独立工作。

Hopper 的 TMA [[3]](#ref-3) 把规则张量的多维寻址交给专用硬件。主机侧可以把基址、维数、各维大小与步长、搬运块形状以及共享内存布局变换等编码进 Tensor Map。设备端由选定线程给出本次块坐标、SMEM 目标地址和屏障地址。许多线程原先各自计算的地址，现在可由一份描述符和每轮变化的坐标表达。

读 @fig-gpu-tma 时，先找第 4 行的目标地址，再找第 5 行的 `tensorMap` 和 `tensorCoords`。第 6 行的 `mbar` 解释了为什么发起线程不必一直站在原地等。这里展示的是全局内存到共享内存的 TMA Load 形式，反向 Store 使用的完成协议另有规定。

![多维 TMA Load 的 PTX 操作数与完成机制，Colfax Research [[11]](#ref-11)](images/tma.png){#fig-gpu-tma width=88%}

有了独立的搬运引擎，CTA 内就可以做 Warp Specialization。一个生产者 Warp 负责维护坐标、选择槽、发起搬运，其中可只选一个线程执行 TMA 指令。消费者 Warpgroup 则保留累加器，准备描述符并发射 WGMMA。生产者不需要为每个元素分配一个线程，消费者也不必在矩阵乘加之间反复计算全局地址。

这种分工有两条方向相反的依赖。沿 @fig-gpu-barrier 上排向右，消费者必须等输入**写完**。再沿下排虚线回到左侧，生产者必须等上一次输入**读完**。只实现第一条，浅流水线可能偶然得到正确结果，一旦生产者跑得更快，就可能覆盖尚在读取的输入。

![一个循环槽的所有权交接。实线推进本轮工作，虚线把空槽交回下一轮](images/barrier.png){#fig-gpu-barrier}

具体看一个槽的一轮交接。初始化共享内存中的屏障并按异步访问规则使其可见后，程序维护两类事件，通常记为 Full 和 Empty。每次绕回同一槽还要区分阶段（Phase），否则消费者可能把上一次的完成信号当成本轮数据。

1. 生产者确认该槽为空。假设只由一个线程登记到达，它为 Full 执行一次带预期事务字节数的到达操作。A、B 各 16 KiB，若两次 TMA Load 共用一个屏障，本轮就要登记 32768 B。
2. TMA 完成传输时按实际事务更新计数。当前阶段的到达条件和事务条件都满足，Full 才完成。只搬完 A 还不能开始读 B。
3. 消费者等 Full 后发射使用该槽的矩阵指令。最后一次相关异步读取结束，所有参与的消费者按约定向 Empty 报告，生产者才能重新占用这个槽。

CUTLASS 3.5.1 的 `PipelineTmaAsync` [[12]](#ref-12) 把这三步写得很具体。`producer_acquire` 在未提前确认时等待 `empty_barrier_ptr_[stage]`，再由 leader 调用 `arrive_and_expect_tx`。相应的 `consumer_wait` 等待 `full_barrier_ptr_[stage]`。这条 TMA 主循环里，普通运行时的 `producer_commit` 无须另行模拟完成，更新事务的是硬件。若把这段代码移植到普通存储路径，必须重新处理完成通知。

还有一处等待在计算侧。`wgmma.fence` 按 PTX 的要求为寄存器访问建立顺序，`wgmma.commit_group` 把之前尚未提交的异步 MMA 组成一组，`wgmma.wait_group N` 等到至多还有 $N$ 个较新的组未完成。要读取全部最终累加值，可以等到 0。若要提前归还旧槽，就得知道哪些在途组还引用它。**等 TMA 完成只证明输入可读，等相关 WGMMA 完成才有依据交还输入。** 这也是程序会把缓冲槽号和计算组号分开跟踪的原因。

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

第一行比较搬运端何时可以再发和旧槽何时归还。第二行比较数据何时到达和计算端何时空闲。稳态每块的平均间隔至少为 $\max(J,C,(L+C)/D)$，因为每块至少占用一个槽 $L+C$ 个时间单位。要让计算连续推进，必须有 $J\le C$ 且 $DC\ge L+C$。如果 $J>C$，无限增加缓冲也不能提高搬运引擎的持续供数速率。

<iframe src="labs/lab.html?pipe" title="多级流水线的逐块时序、单块时间和驻留资源" width="100%" height="900" style="border:0"></iframe>

把搬运延迟调为 9，发起间隔改成每单位时间一次，保持 $C=4$。要让计算不断流，至少需要 $\lceil13/4\rceil=4$ 个槽。两槽时第 2 块得等到时刻 13 才能开始搬，时刻 22 才能算，此前第 1 块在时刻 17 就已完成。四槽时总时间降到 $9+8\times4=41$。曲线中的时间均为教学模型的抽象单位，未按 H100 周期标定。

再看下面的驻留曲线。固定 $B_M=B_N=128$，只计两块 BF16 输入，一个槽需要

$$
\begin{aligned}
S_{\rm stage}&=(128\times64+64\times128)\times2\\
&=32768\ {\rm B}=32\ {\rm KiB}.
\end{aligned}
$$

以每块 256 线程、每线程 64 个寄存器作为独立的资源假设，寄存器允许四块驻留。两槽时按每 CTA 共 $64+1$ KiB 计，共享内存允许三块；四槽时要 $128+1$ KiB，只剩一块。八槽光输入就要 256 KiB，已经放不下。实际还要给屏障、对齐、布局填充和不能复用的后处理空间留余量。单 CTA 用时从曲线上降下来，整片 GPU 却可能因为可调度的其他 CTA 减少而出现更多空档。选级数时需要回到整个 Grid 计时。


## 从 Attention 执行图到性能诊断

GEMM 的一块输出可以沿 $K$ 一直累加到结束。Attention 的第一轮矩阵乘却有一个麻烦，算完一小块分数，还不知道这一行里其他位置的分数有多大。若要趁数据仍在 SM 内就把它送进第二轮矩阵乘，必须允许后来的分数修正已经算过的结果。

### Attention 融合与非矩阵计算

考虑单个 head 的全局自注意力，序列长度为 $L$，head 维度为 $d$，$Q,K,V\in\mathbb R^{L\times d}$。这里 $K$ 表示键矩阵。先忽略掩码和 dropout，按行归一化，得到

$$
\begin{aligned}
S&=QK^\top/\sqrt d,\\
P&=\operatorname{Softmax}(S),\qquad O=PV.
\end{aligned}
$$

沿 @fig-gpu-attn 上排逐个启动 Kernel，第一个 Kernel 把 $S$ 写到全局内存，第二个读 $S$、写 $P$，第三个再读 $P$。当 $L=4096$，按 BF16 存储，一份分数矩阵占 $4096^2\times2=32$ MiB。独立物化的概率矩阵再占 32 MiB。如果两份中间结果都各写一次、读一次，就产生 128 MiB 的逻辑读写。复用同一段地址可以降低峰值容量，仍可能保留这四次访问，缓存命中也会改变实际 HBM 流量。

![分离执行时的两次中间物化，以及融合后随键值块更新的行状态](images/attention.png){#fig-gpu-attn}

下排固定一个查询块 $Q_i$，依次扫描 $K_j,V_j$。FlashAttention [[13]](#ref-13) 利用的是 Softmax 的同一行里所有权重共用一个分母。对一个查询行，设已看过的位置集合为 $A$，分数为 $s_k$，值向量为 $v_k$。保存一个最大值、一个归一化因子和一个未归一化的加权向量，

$$
\begin{aligned}
m&=\max_{k\in A}s_k,\\
\ell&=\sum_{k\in A}\exp(s_k-m),\\
U&=\sum_{k\in A}\exp(s_k-m)v_k .
\end{aligned}
$$

新块 $B$ 到达时，新的最大值 $m'$ 可能比 $m$ 大。每个旧权重都要从 $\exp(s_k-m)$ 改成 $\exp(s_k-m')$。二者只差一个与 $k$ 无关的公共因子 $\alpha=\exp(m-m')$，可直接乘到已经累好的 $\ell$ 和 $U$ 上。

$$
\begin{aligned}
m'&=\max(m,\max_{k\in B}s_k),\\
p_k&=\exp(s_k-m'),\\
\ell'&=\alpha\ell+\sum_{k\in B}p_k,\\
U'&=\alpha U+\sum_{k\in B}p_kv_k,\\
O_i&=U_{\rm final}/\ell_{\rm final}.
\end{aligned}
$$

例如两块各含一个位置，分数依次为 $0,\ln 3$，值为标量 2、6。第一块给出 $(m,\ell,U)=(0,1,2)$。第二块把最大值抬到 $\ln3$，旧状态要乘 $1/3$。于是 $\ell'=4/3$，$U'=2/3+6$，最后得到 5，与直接用概率 $(1/4,3/4)$ 加权相同。若只修正分母，旧值 2 在分子里的权重就过大了。

实际可以从 $(-\infty,0,0)$ 开始，在遇到首个有效块时建立有限的最大值。带掩码时要跳过全无效的块，避免 $-\infty-(-\infty)$。如果一行没有任何有效位置，需要按算子约定专门处理。上述递推在实数下与整行 Softmax 等价，浮点归约顺序和精度变化仍会带来误差。

@fig-gpu-flash 中间的虚线框把当前小块的计算限制在片上。原论文 Figure 1 外层沿 K、V 块移动，内层遍历 Q 块，和上面固定查询的讲法交换了循环顺序。两者都可以按行合并局部状态，区别在于哪块数据常驻、哪些状态要重新载入。右图的 GPT-2 时间分解中，矩阵乘之外的 Mask、Softmax 和 Dropout 也占据了相当一段时间。

![FlashAttention 的存储层次、分块循环与 GPT-2 时间分解，Dao 等 Figure 1 [[13]](#ref-13)](images/flash.png){#fig-gpu-flash}

若一个 CTA 保留 $B_Q=128$ 行查询的状态，$d=128$，FP32 的 $U$ 就要 64 KiB，另有 $m,\ell$ 共 1 KiB。它们只随查询块大小和 head 维度增长。代价是每个键块都要做最大值归约、指数、求和与缩放。对 $B_Q\times B_K$ 个分数，前后两次矩阵乘合计约 $4B_QB_Kd$ FLOPs，指数约有 $B_QB_K$ 次。取 $d=128$，每 512 个矩阵 FLOPs 就对应一次指数。矩阵运算和指数可用的执行单元与吞吐差异很大，不能拿操作数比例直接当作耗时比例。

FlashAttention-3 [[14]](#ref-14) 在 Hopper 上进一步安排这两类工作的先后。@fig-gpu-ping 的两行是两个消费者 Warpgroup，同色代表同一迭代。第一组完成粉色 GEMM0 后做 Softmax，此时第二组接手矩阵计算。待第一组的局部权重可用，再用 GEMM1 更新 $U$。生产者还可以在此期间用 TMA 准备下一组输入。

![两个 Warpgroup 交错执行矩阵乘与 Softmax 的 Pingpong 调度，Tri Dao [[15]](#ref-15)](images/pingpong.png){#fig-gpu-ping}

图中错开的是两组独立查询的依赖链。同一组里，GEMM1 依然必须等到相应概率片段可用。还可以在一个 Warpgroup 内，把下一块分数的异步矩阵乘提前到当前块的 Softmax 期间。这样会同时保留更多分数和部分和。若寄存器已经紧张，增加重叠就可能触发溢出，或使可驻留的 Warpgroup 减少。这和前面多一级 SMEM 缓冲的取舍相似，区别在于这次延长寿命的是计算中间值。

### 视频 DiT 的时空分块与并行度

对 LLM，单次投影的行数常由 batch、序列和路由决定。对视频 DiT，模型在切分时空 Patch 时就已经决定了大部分行数。取一段 $T\times H\times W=16\times32\times32$ 的视频潜变量，省略通道维，按无重叠、可整除的 $(p_t,2,2)$ 切块。每块投影成一个 token，单样本序列长度为

$$
L=\frac{T}{p_t}\frac{H}{2}\frac{W}{2}=\frac{4096}{p_t}.
$$

@fig-gpu-patch 每一列都是一种模型配置。保持隐藏宽度和后续投影宽度 $N=4096$ 不变，沿用 $64\times128$ 输出块，投影需要 $\lceil L/64\rceil\times32$ 个 CTA。中间一列把时间 Patch 加倍，后续线性层的行数减半，单 head 的全局分数位置却减少到四分之一。

![相同视频潜空间在三种时间 Patch 下的序列长度、全局分数规模与后续投影块数](images/patch.png){#fig-gpu-patch}

把每个 head 的分数元素数展开，可以直接看出是哪两维同时缩短了。即便融合实现没有显式保存这些分数，全局稠密 Attention 仍需处理相应的查询与键配对。

|Patch|token 数 $L$|分数元素 $L^2$|后续投影 CTA|132 个 SM 的理想波数|
|---|---:|---:|---:|---:|
|$1\times2\times2$|4096|16,777,216|2048|16|
|$2\times2\times2$|2048|4,194,304|1024|8|
|$4\times2\times2$|1024|1,048,576|512|4|

下面再把时间 Patch 调至 8，潜空间长度缩到 8 帧。此时只有一个时间块、256 个 token，后续投影剩 128 个 CTA，恰好回到开篇的情形。曲线按同一帧数下 $p_t=1$ 的工作量归一化，读数给出绝对规模。

<iframe src="labs/lab.html?video" title="视频时空分块与投影、Attention 工作量" width="100%" height="530" style="border:0"></iframe>

这个例子固定了 Patch 之后的网络。最初的 Patch 嵌入要接收更多帧拼成的输入向量，输入宽度随 $p_t$ 增长，不能直接照搬后续投影的比例。更大的时间 Patch 还会改变模型表达运动细节的方式，需要联合验证生成质量。相比之下，前面的 Attention 融合保持了数学目标，主要改变中间结果放在哪里、何时被读取。

### 从低吞吐到可验证的瓶颈

回到多一行 token 的问题。先用设备事件把同一 CUDA Stream 上的目标工作包起来，预热后重复计时，等结束事件完成再读取耗时。固定精度、布局和输入分布，记录 $M=255,256,257$ 的 Kernel 名称、Grid、Block 和每块资源。若库在 257 行时换了算法，新旧时间差就同时包含算法切换和形状变化。要验证波次假设，可以再固定同一实现做一次对照。

对单个 Kernel，可用 Nsight Compute [[5]](#ref-5) 的 LaunchStats 和 Occupancy 确定工作量与资源上限，SchedulerStats 检查可发射的 Warp 是否足够，再用 WarpStateStats 和 MemoryWorkloadAnalysis 追踪等待来自哪里。先确认是否有大量未利用的发射机会。若已经每拍都有可选的 Warp，其他 Warp 的 Not Selected 样本多，往往说明调度器有选择余地。

|现象|先找哪一项证据|怎样做对照|
|---|---|---|
|小专家 GEMM 吞吐低|分别算专家尾块，查 Grid 和 Waves Per SM|固定有效行总数，比较均分和偏斜路由，再换行块大小|
|Occupancy 高但发射少|比较 Active、Eligible 与 Issued，查长记分牌等待和屏障等待|保持块形状，提前独立加载或减少不必要的同步，观察空发射周期|
|Tensor Core 忙碌程度低|核对机器指令中是否有矩阵指令、Tensor 管线活跃度及普通算术占比|固定输入精度，分别计时矩阵主循环与后处理|
|SMEM 开销高|查看共享访问的额外服务轮次和 Bank 冲突|比较转置行距 32 与 33，同时复查驻留是否变化|
|加深流水线后变慢|比较每块共享内存、每线程寄存器、局部内存流量及驻留块数|只改变级数，检查等待减少能否抵消并行度损失|
|Attention 融合收益小|对照完整时间线、各 Kernel 的 DRAM 读写与非矩阵指令|固定 head 维度、掩码和长度，检查输出误差并比较整段耗时|

以 $M=257$ 为例，如果 Grid 确实从 128 块升到 160 块，但资源允许每个 SM 同时放两块，160 块就没有越过 $132\times2$ 的容量边界。此时开篇的一波变两波解释已经失去依据。若每块只能驻留一份，又看到少量 SM 持续运行的尾段，波次才是值得优先验证的原因。即使能放两块，它们也会共享执行管线和带宽，耗时仍要实测。

最后把优化放回原来的模型调用。Grouped GEMM 要连同路由重排一起计时，Attention 要覆盖原来所有被融合的 Kernel，并检查数值误差。性能分析器为收集计数器可能重放 Kernel，最终计时应回到正常运行环境。这样才能分清一次改动究竟省去了无效块、减少了数据移动，还是把原本串行的工作安排到了同一段时间里。再往外看，当多个 SM 同时向 L2 和显存请求数据，影响供数的范围就扩展到[整片 GPU 的组织与互联](../05-GPUMacroarchitecture/section.qmd)。

## 总结与思考

多一个 token 可能让投影从 128 个 CTA 增至 160 个，但只有在每波装不下新增工作时，才需要多跑一波。分块决定有多少份工作，寄存器和共享内存决定能同时容纳多少份，数据依赖又决定其中有多少能马上执行。把两个缓冲槽加到四个，单块内部的等待可能缩短，其他能用来隐藏延迟的 Warp 却可能更少。下次看到吞吐曲线突然下跌，可以先算跨过了哪个整数边界，再查发射槽空着时，下一条指令究竟在等谁。

::: {.callout-note collapse="true" title="配图来源与使用说明"}

线程编号与 SIMT 前端保留 ZOMI 团队 AISystem [[1]](#ref-1) 的 02SIMT_SIMD09、02SIMT_SIMD06 原图与署名，见 [Apache License 2.0](images/AISystem-LICENSE.txt)。分块边界和两组 A100 曲线取自 NVIDIA [[2]](#ref-2) Figure 6–8，GH100 和 SM 取自 Andersch 等 [[3]](#ref-3) Figure 3–4。Colfax Research [[11]](#ref-11) 提供了 TMA 指令格式图。FlashAttention 图截取自 Dao 等 [[13]](#ref-13) 第 2 页 Figure 1，保留三幅分图。Pingpong 时序取自 Tri Dao [[15]](#ref-15) 的 Inter-warpgroup overlapping with pingpong scheduling 一节。以上原图用于对应机制的讲解与对照，权利归各自作者或机构，未另授转载许可。
:::

## 参考与引用

1. []{#ref-1}**课程** ZOMI 团队，[SIMD & SIMT 与芯片架构](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/02SIMTSIMD.md)，AISystem，版本 0eb42d1
2. []{#ref-2}**技术指南** NVIDIA，[Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
3. []{#ref-3}**技术文章** Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022
4. []{#ref-4}**技术指南** NVIDIA，[Volta Tuning Guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html)，CUDA 13.5
5. []{#ref-5}**工具文档** NVIDIA，[Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)，Nsight Compute
6. []{#ref-6}**技术指南** NVIDIA，[NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)，CUDA 13.5
7. []{#ref-7}**技术指南** NVIDIA，[NVIDIA Ampere GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)，CUDA 13.5
8. []{#ref-8}**技术指南** NVIDIA，[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)，CUDA 13.5
9. []{#ref-9}**指令集规范** NVIDIA，[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)，9.5
10. []{#ref-10}**编程指南** NVIDIA，[tcgen05 MMA Programming Guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/tcgen05_programming.html)，CUTLASS 4.8.1
11. []{#ref-11}**技术文章** Colfax Research，[CUTLASS Tutorial: Mastering the NVIDIA® Tensor Memory Accelerator (TMA)](https://research.colfax-intl.com/tutorial-hopper-tma/)，2024
12. []{#ref-12}**源码** NVIDIA，[sm90_pipeline.hpp](https://raw.githubusercontent.com/NVIDIA/cutlass/v3.5.1/include/cutlass/pipeline/sm90_pipeline.hpp)，CUTLASS v3.5.1
13. []{#ref-13}**论文** Dao 等，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)，NeurIPS 2022，arXiv:2205.14135
14. []{#ref-14}**论文** Shah 等，[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608)，2024，arXiv:2407.08608
15. []{#ref-15}**技术文章** Dao，[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://tridao.me/blog/2024/flash3/)，2024
