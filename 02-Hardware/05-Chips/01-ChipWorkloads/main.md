<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.1 大模型计算负载 (DONE)

::: {.source-credit}
By ZOMI
:::

LLMSys-50B 的一个 FFN 上投影，训练时一次处理 4096 个 token，前向需要约 1.55 TFLOP。把同一份权重放进单请求的自回归生成循环，每一步只需要约 0.38 GFLOP。计算量缩小了 4096 倍，执行时间也能缩短 4096 倍吗？

![同一份上投影权重在训练和单请求 Decode 中的矩阵形状，网格仅表示行列关系](images/projection.png){#fig-chip-proj}

计算量随输入行数减少，权重却一字节也没少。如 @fig-chip-proj 所示，绿色的权重矩阵在两种情况下都占 360 MB。训练时，读入一个权重就有机会让 4096 行输入复用它。单请求 Decode 只有一行输入，若每步都得从显存重读权重，乘加单元很可能要等数据送来。

沿着这层投影再往回看，反向传播要做两次同等计算量的矩阵乘。一次输出 4096 行，另一次无论输入多少个 token，都要生成一张 $6144\times30720$ 的梯度矩阵。要判断芯片能把这些计算做多快，首先得知道**哪一维可以并行展开，哪一维必须归约，同一份数据能参与多少次乘加**。

## AI 计算的基本需求

从训练一万亿个 token 到机器人在下一个控制周期前给出动作，业务给出的是工作量和期限。把这两项翻译成芯片需求，需要先找出任务中反复执行的计算单元。

### 从模型能力到计算需求

以 1T token 的预训练任务为例。序列长度为 8192，全局每步处理 $2^{22}$ 个 token，满步相当于 512 条序列。训练 $10^{12}$ 个 token 需要 238419 次更新，最后一步不足一个满批。如果限期 30 天，平均每秒要完成约 38.58 万个有效 token，每次满步约有 10.87 秒。填充位置即使参与了乘加，也不能计入这个吞吐目标。

在还不知道每一层细节时，可以先做一次数量级估算。用 $P$ 表示参与主要稠密矩阵乘的参数规模，$T_{\rm tok}$ 表示训练 token 数。每个权重在一次前向中参与一次乘加，输入梯度和权重梯度各再用一次同样规模的计算，因而

$$
\begin{aligned}
F_{\rm train}&\approx6PT_{\rm tok}\\
&=6\times50\times10^9\times10^{12}=3\times10^{23}\ \mathrm{FLOP},\\
P_{\rm required}&\approx\frac{3\times10^{23}}{30\times86400}
\approx115.74\ \mathrm{PFLOP/s}.
\end{aligned}
$$

这给出了训练集群平均每秒要交付的有效工作量。它把 50B 暂时当成每个位置都要用到的矩阵参数，忽略了上下文长度。等拆完一层的计算，我们再沿一次更新逐项复算，看看这个近似在哪些地方多算、哪些地方少算。

在线推理的时间约束更细。Prompt 处理关系到首 token 时延，后续每个 token 的生成要等待上一步的结果。视频模型可以同时更新整幅时空网格，却要多次调用去噪网络。动作模型可能只输出十几行，错过控制周期后，再高的平均吞吐也无法补回这次决策。

### 计算、存储、搬运与时间

用 $F$ 表示一次任务执行的浮点操作数，$T$ 表示经过的时间。芯片在这段时间内交付的有效算力为 $F/T$。还需记录某一时刻同时存活的数据量 $C(t)$，以及这段时间内跨过指定边界的字节数 $Q$。一份权重保存一次、读取十次，对容量只计一份，对该边界的流量可能计十份。

::: {.callout-note title="本节的计量口径"}
浮点乘加（MAC）计 2 FLOP，FLOP/s 表示速率。张量大小默认按二进制换算，1 KB 为 1024 B，1 MB 为 1024 KB，1 GB 为 1024 MB。带宽按十进制换算，1 GB/s 为 $10^9$ B/s。按参数量估算的十进制容量另行注明。容量统计同时驻留的数据，流量统计指定接口传过的字节。同一份权重从 HBM 读一次，可以从片上缓冲读多次。
:::

要看清分母里的时间花在哪里，可以先看一次真实的训练。NVIDIA 在 Grace Hopper 上分析 Llama 2 微调任务 [[1]](#ref-1)，把 host 线程和设备活动放在了相同的时间轴上。

![Llama 2 微调的 Nsight Systems 时间线，来源为 NVIDIA [[1]](#ref-1)](images/trace.png){#fig-chip-trace}

在 @fig-chip-trace 中，竖线穿过的各条轨道对应同一时刻。对照绿色的 host 线程区间和 GPU 轨道就会发现，host 进入等待后，设备仍可能在执行内核。两个耗时各 1 ms 的内核若完全并行，墙钟只过去 1 ms。一次更新要沿依赖找到最后完成的路径。

下面采用全书 [模型规格](../../../model-spec.md) 的两套假想骨干。LLMSys-50B 使用 64 层 Dense FFN，LLMSys-500B-A40 使用 48 层 MoE，两者隐藏维度都是 6144。训练主例的矩阵输入采用 FP8、累加采用更高精度。为了单独观察形状的作用，矩阵形状对照实验固定 BF16 输入和输出。

## 张量表示与基本计算

同一个 token，在 FFN 里占输入矩阵的一行，在 Attention 里却被拆给多个 head。两种运算能否直接交接数据，取决于逻辑下标怎样对应实际地址。

### 张量形状与存储布局

线性层对每个位置使用相同权重，可把 $[B,S,D]$ 的批量与序列维合成 $M=BS$ 行，保留隐藏维 $D$。注意力再把投影结果看成 $[B,S,H,D_h]$，按序列配对，避免把不同样本的 token 混在一起。

以 50B 的 Gated GQA 为例，$B=2,S=128$ 时，键投影一次处理 256 行，输出宽度为 $4\times256=1024$。做注意力时再把输出看成两条序列，每条序列有 4 个 KV 头，每头包含 128 个位置。元素总数不变，BF16 键张量占 512 KB。能否只改视图就让同一头的相邻位置连续，取决于[物理布局与步长](../02-NumericFormats/section.qmd#fig-nf-layout)。

### 矩阵乘与归约计算

从这里起，矩阵形状里的 $K$ 表示归约长度。令 $X\in\mathbb R^{M\times K}$、$W\in\mathbb R^{K\times N}$。输出的每个坐标都可以独立计算，只有最后的求和需要汇集多个乘积。

$$
Y_{ij}=\sum_{p=1}^{K}X_{ip}W_{pj},\qquad F_{\rm GEMM}=2MKN.
$$

把 $M$ 压到 1，运算退化为向量与矩阵相乘，即 GEMV。每个 head 独立算一组形状相同的矩阵乘，可以组织成 Batched GEMM。若输入行数随专家变化，则可以用 Grouped GEMM 一次提交多种形状。三种组织方式的区别在于能否共享操作数，以及能否用同一套循环边界覆盖全部输出。

归约也会单独出现。RMSNorm 先沿隐藏维求平方和，得到行尺度后才能缩放各列。Softmax 需要行最大值与指数和。相比之下，残差相加的每个元素都能独立完成。即使这些操作的 FLOP 占比很小，等待整行结果的依赖也会让后续矩阵乘推迟启动。

一次归约的乘加很少，为什么有时值得专门为它写一个融合内核？下面把残差相加、RMSNorm 和量化串起来，观察每一份中间结果被读写几次。

对残差 $z=x+r$，考虑 RMSNorm 后用已知比例量化到 8 位。

$$
y_i=z_i w_i\left(\frac1D\sum_{j=1}^D z_j^2+\epsilon\right)^{-1/2}.
$$

设一份 BF16 激活为 $A=2MD$ 字节。分步实现的残差加法读两份写一份，平方读写两份，求和读一份，归一化读写两份，量化读一份写半份，共 $9.5A$。融合 Norm 后为 $6.5A$，合并残差后为 $4.5A$，最后直接输出量化结果只需 $2.5A$。这一估算假设权重向量已驻留，行统计量很小，后续不再需要单独的残差输出。

取 128 行、宽度 6144，分步执行在 HBM 边界读写 14.25 MB，完全融合只需 3.75 MB，还少发射四个内核。两者都要完成平方和。[归约与融合实验](labs/lab.html?F)假设一行能在片上驻留，把每 128 行的树形归约、内核发射和外存传输时间相加。把发射开销设为零，就能单独比较中间结果留在片上的收益。

### 数据复用与分块执行

一个输出块的计算需要反复取得输入行和权重列。沿下图中同一对操作数的路径，可以看出哪些数据只需暂存一轮，哪些数据要跨轮保留。

![从完整矩阵到双缓冲和寄存器部分和](images/tiles.png){#fig-chip-tiles}

在 @fig-chip-tiles 中，灰色缓冲接收下一轮的数据，彩色缓冲向矩阵单元供数。蓝色输入的一行可以供应多个输出列，绿色权重的一列可以供应多个输出行。选定输出块 $M_t\times N_t$ 后，沿 $K$ 每次取 $K_t$ 个元素，把局部乘积加进紫色部分和。一次装入两块操作数能完成 $2M_tN_tK_t$ FLOP。

若输入和权重每元素占 $b_x,b_w$ 字节，部分和用 FP32，每个工作块双缓冲的最低空间估算为

$$
C_t=2K_t(b_xM_t+b_wN_t)+4M_tN_t.
$$

扩大块可以增加复用，也会挤占同时在执行的其他块。取 $64\times128$ 输出块、$K_t=32$、BF16 双输入，两个缓冲区共 24 KB，部分和 32 KB。如果同时运行 32 块，仅这三项便需要 1.75 MB。实际资源可能分属寄存器和共享存储，这个合计只用于判断数量级。

一次加载的操作数可以换来多少乘加？只计从片上缓冲向矩阵单元提交的两块输入，忽略部分和写回，局部算术强度为

$$
I_{\rm tile}=\frac{2M_tN_tK_t}{b_xM_tK_t+b_wN_tK_t}
\overset{\rm BF16}{=}\frac{M_tN_t}{M_t+N_t}.
$$

例如 $K_t=32$ 时，输出块从 $128\times128$ 扩到 $256\times256$，局部强度从 64 提高到 128 FLOP/B，缓冲与部分和却从 96 增至 320 KB。并发块数可能因此下降。这里统计的是矩阵单元入口的流量，同一批数据从 HBM 读几次还取决于片上驻留方式。

固定块形状还会带来另一种浪费。NVIDIA 的矩阵乘指南 [[2]](#ref-2) 记录了输出宽度逐渐增加时，吞吐、耗时和块数之间的关系。

![固定分块下的矩阵乘实测吞吐、用时与块数，NVIDIA Figure 7 [[2]](#ref-2)](images/nvidia-tile.svg){#fig-chip-quant}

@fig-chip-quant 中，输出只多一列就可能增加一整列块。边缘块的空位降低块内填充率 $\eta_t$，最后一轮没有分到块的单元则降低波次利用率 $\eta_w$。两者分别取决于[阵列映射](../03-ParallelDataflow/section.qmd)和[全芯片任务分配](../05-GPUMacroArch/section.qmd#从-grid-到驻留-cta)。

下面的教学芯片可并发执行 32 个 $64\times128$ 块，BF16 矩阵峰值为 1 PFLOP/s，外存和片上带宽分别为 4、60 TB/s，片上缓冲 64 MB，每次发射需 2 μs。[分块与尾波实验](labs/lab.html?B)固定 $K=1024$，把输出从 $32\times1024$ 换成 $1024\times32$。前者有 8 块、填充率 50%，后者有 16 块、填充率 25%，两者的 $\eta_t\eta_w$ 都是 12.5%。

### 算术强度与 Roofline

定义算术强度 $I=F/Q$，单位为 FLOP/B。外存带宽 $B_h$ 每秒最多供应 $B_h$ 字节，即每秒最多支持 $IB_h$ 次浮点操作。再与矩阵峰值 $P$ 比较，得到

$$
P_{\rm eff}\le\min(P,IB_h),\qquad I_\ast=P/B_h.
$$

教学芯片的外存拐点为 250 FLOP/B。固定 $K=6144,N=30720$，对比单请求 Decode、批量 Decode 和训练或 Prefill，分别取 $M=1,128,4096$。权重裸码用 BF16、FP8、FP4 分别占 360、180、90 MB，不含尺度、填充和额外副本。$M=4096$ 时，$2MKN\approx1.546$ TFLOP。若只计 FP8 裸权重一次读取，$2MKN/(KN)=8192$ FLOP/B。这个比值只刻画权重复用，实际 HBM 流量还包括激活、输出、尺度及重载。

假设每个输入元素只读一次，输出只写一次，BF16 的理想流量为 $Q_0=2(MK+KN+MN)$。代入本节投影，有

$$
I_0(M)=\frac{2MKN}{Q_0}
=\frac{M}{1+M/5120},\qquad
M_\ast=\frac{250}{1-250/5120}\approx262.83.
$$

因此理论分界约为 263 行。输入只有一行时，几乎每读 2 B 权重只能完成一次乘加。随着行数增长，输入和输出本身也会占用带宽，强度的上限为 5120 FLOP/B。若硬件拐点超过这个上限，单纯加大 Batch 无法进入计算受限区。

实际流量还受分组影响。实验先扣除各工作块双缓冲和部分和，再用剩余空间存放若干行块的输入。每组流式读取一次未驻留的权重。令行、列块数为 $r,c$，每组可容纳 $g$ 个行块，$X_b,W_b,Y_b$ 为三张矩阵的字节数，$W_r$ 为跨调用驻留量，则

$$
\begin{aligned}
Q_h&=X_b+Y_b+(W_b-W_r)\lceil r/g\rceil,\\
Q_s&=cX_b+rW_b+Y_b.
\end{aligned}
$$

这里假设片上向计算单元供应数据时，输入跨列块重读，权重跨行块重读。若连一整个行块的输入都无法保留，模型仍按一组一块、沿归约轴流式处理估计，可能低估重读。

若权重有一部分已驻留，当前调用最少需要从外存取得的字节数和对应的两项时间下界为

$$
Q_{\min}=X_b+Y_b+W_b-W_r,\qquad
T_{\rm lb}=\max(F/P,Q_{\min}/B_h).
$$

完整冷读时间 $(X_b+Y_b+W_b)/B_h$ 单独画作参照，在 BF16 对照下即 $Q_0/B_h$。实际映射还要考虑上一小节的两种效率和片上带宽 $B_s$。

仿真采用 $T=t_{\rm launch}+\max(F/(P\eta_t\eta_w),Q_h/B_h,Q_s/B_s)$。三条路径按充分重叠估算，未模拟归约轴的指令粒度、转置开销与缓存冲突。

现在可以回答开篇的问题了。同一份权重从一行复用到 4096 行，时间在哪个区间开始跟着工作量增长？

<iframe src="labs/lab.html?A" title="权重复用、算术强度与执行时间" width="100%" height="820" style="border:0"></iframe>

面板默认的批量 Decode 有 128 行，做 48.32 GFLOP，外存读写 369 MB，强度约 124.9 FLOP/B。此时下界为 96.73 μs，计入发射后约 98.73 μs。回到两端的预设，单请求约 96.39 μs，训练投影约 1548.19 μs。

$$
\frac{F_{4096}}{F_1}=4096,\qquad
\frac{T_{4096}}{T_1}\approx\frac{1548.19}{96.39}=16.06.
$$

从 1 行到 128 行，权重依然只需冷读一次，增加的计算大多落在等待数据的时间里。到 4096 行时，矩阵乘本身已占据主要时间。这组结果说明，训练和生成即使用同一张权重矩阵，也可能分别受算力和带宽限制。

::: {.callout-tip collapse="true" title="动手实验 · 冷读与驻留"}
依次选择三个行数预设，保持 BF16。再为权重预留片上空间，比较当前下界与冷读参照。驻留减少了每组的冷读权重，也会挤占输入缓冲，改变每组能处理的行块数。
:::

## 大模型训练的前向与反向计算

训练时，同一份数据先参与预测，再为梯度提供依据。先从一个线性层推导三次矩阵乘，再把它们放回 FFN、Attention 和专家网络，便能把整个模型分解成可复算的工作量。

### 从一次线性变换到三次矩阵乘

令损失为 $\mathcal L$，用 $\bar X=\partial\mathcal L/\partial X$ 表示损失对 $X$ 的梯度。线性层输出的梯度简记为 $G=\bar Y$，求 $\bar X$ 的计算称为 Dgrad，求 $\bar W$ 的计算称为 Wgrad。

上游梯度 $G=\partial\mathcal L/\partial Y$ 与 $Y$ 同形。改变 $X_{ip}$ 会影响第 $i$ 行的全部输出，改变 $W_{pj}$ 会影响第 $j$ 列的全部输出。对这两组影响分别求和，得到

$$
\begin{aligned}
\bar X_{ip}&=\sum_j G_{ij}W_{pj}, &\bar X&=GW^\top,\\
\bar W_{pj}&=\sum_i X_{ip}G_{ij}, &\bar W&=X^\top G.
\end{aligned}
$$

![Forward、Dgrad 与 Wgrad 的输出平面及归约轴](images/grad.png){#fig-chip-grad}

沿 @fig-chip-grad 的橙色行列看 NVIDIA 指南 [[3]](#ref-3) 中的三个归约轴。前向沿 $K$ 求和，Dgrad 沿 $N$ 汇总传回上一层的梯度，Wgrad 沿 $M$ 汇总各位置对同一权重的贡献。沿归约轴拆块后还要合并部分和。

三个矩阵乘的形状确定后，下一步要判断它们什么时候能开始。把两个梯度放回计算图，会发现它们共享上游梯度，却依赖不同的前向操作数。

![线性层的两条梯度路径，虚线表示反向再次使用的前向数据](images/linear-backward.png){#fig-chip-linear}

@fig-chip-linear 中，Dgrad 沿虚线取回这次前向使用的 $W$，Wgrad 则需要当时的 $X$。两者都等 $G$，但彼此没有先后依赖。如果设备还有空闲资源，可以同时调度；资源紧张时，优先执行 Dgrad 能让前一层更早开始反向。

取 $M=4096,K=6144,N=30720$。前向计算 $1.5462$ TFLOP，两个梯度各做同样多的乘加，合计 $6MKN=4.6386$ TFLOP。若只冻结 $W$，前面仍有待训练层，就可以跳过 Wgrad，但仍要计算 Dgrad。只有当这条路径的输入也不需要梯度时，反向才在此结束。

反过来，若输入来自已截断梯度的编码器，但当前层仍需训练，就只计算 Wgrad。重计算又是另一种选择，它保留梯度路径，在反向之前重新生成 $X$，以缩短激活的保存时间。

下面用双精度小矩阵做方向导数检查。把 $G$ 固定，相当于构造标量损失 $\langle XW,G\rangle$。同时扰动输入和权重，可以检查转置方向以及两条梯度的求和范围。

```python
import numpy as np

rng = np.random.default_rng(51)
X, W, G, U, V = [rng.normal(size=s) for s in
                  [(3, 5), (5, 7), (3, 7), (3, 5), (5, 7)]]
def loss(t):
    return (((X + t*U) @ (W + t*V)) * G).sum()

eps = 1e-5
numeric = (loss(eps) - loss(-eps)) / (2*eps)
analytic = ((G @ W.T)*U).sum() + ((X.T @ G)*V).sum()
np.testing.assert_allclose(numeric, analytic, rtol=1e-8)
```

### FFN 的前向与反向计算

把 50B 的一层沿残差路径展开，能看到两类不同的计算。FFN 在同一位置混合通道，Attention 或递归模块在不同位置之间传递信息。@fig-chip-block 左侧的两个并行投影共享同一份输入，右侧则要先决定每一行去哪些专家。

![两种骨干的残差路径、门控分支和专家入口](images/backbones.png){#fig-chip-block}

设 FFN 中间维为 $D_f$，用 $A$ 表示门控投影，$\phi$ 表示 SiLU。SwiGLU 的前向为

$$
U=XW_u,\quad A=XW_g,\quad Z=\phi(A)\odot U,\quad Y=ZW_d.
$$

前两次投影从 $D$ 扩展到 $D_f$，最后一次投影收回 $D$。把三个 $2MDD_f$ 相加，再计入 Dgrad 与 Wgrad，可得

$$
F_{\rm FFN,fwd}=6MDD_f,\qquad F_{\rm FFN,train}=18MDD_f.
$$

50B 的 $D_f=30720=5D$。$M=4096$ 时，三个投影的前向合计 4.639 TFLOP，等于一个投影的前向和两次反向矩阵乘。64 层 FFN 每 token 训练约 217.43 GFLOP。

反向传播还会把已经汇合的路径拆开。先算 $\bar Z=\bar YW_d^\top$，随后

$$
\bar U=\bar Z\odot\phi(A),\quad
\bar A=\bar Z\odot U\odot\phi'(A),\quad
\bar X=\bar U W_u^\top+\bar A W_g^\top.
$$

每个线性分支还要提交自己的权重梯度。三次归约分别使用以下前向张量。

$$
\bar W_d=Z^\top\bar Y,\qquad
\bar W_u=X^\top\bar U,\qquad
\bar W_g=X^\top\bar A.
$$

![SwiGLU 的前向分叉、反向汇合与三个权重梯度](images/swiglu-backward.png){#fig-chip-swiglu}

沿 @fig-chip-swiglu 下半部从右向左读，$\bar Z$ 分成两路，两次输入梯度相加后才得到完整的 $\bar X$。绿色的三个权重梯度则各自完成归约。橙色标注给出反向必须能取得的数据。

| 前向值 | 反向消费者 | 不保存时怎样恢复 |
|---|---|---|
| $X$ | Up 和 Gate 的权重梯度 | 从上一个检查点重放 |
| $U$ | Gate 分支的 $\bar A$ | 重做 Up 投影 |
| $A$ | SiLU 导数和 $\bar U$ | 重做 Gate 投影 |
| $Z$ | Down 的权重梯度 | 由 $U,A$ 重做激活函数与乘法 |

$W_d$ 的梯度依赖 $Z$，上面两条支路依赖 $A,U$。把 SiLU 和乘法融合能减少中间写回，但训练时必须保留足以恢复这些值的信息。这个依赖也解释了为什么同一个前向融合方案在训练和推理中可能有不同收益。

### Attention 的训练计算

Attention 的规模来自位置配对。对一个 head，令 $L=QK^\top/\sqrt{D_h}$、$P=\operatorname{softmax}(L)$、$O=PV$。每对位置先做一次长度为 $D_h$ 的点积，再用概率加权同样宽的值向量。若有 $H_q$ 个查询 head，双向、因果和交叉注意力分别需要

$$
\begin{aligned}
F_{\rm full}&=4BH_qD_h S^2,\\
F_{\rm causal}&=4BH_qD_h S(S+1)/2,\\
F_{\rm cross}&=4BH_qD_h S_q S_{kv}.
\end{aligned}
$$

这些式子假设 Q、K、V 每个 head 等宽。因果式只计有效位置，要求内核能跳过被遮挡的区域。若先计算完整方阵再加 Mask，实际乘加仍接近第一行。保持总行数 8192 不变，把一条序列拆成 8 条互相独立的 1024 长序列，FFN 计算量不变，因果配对数却降至原来的 $1025/8193$。因此报告训练吞吐时还要给出序列分布。

反向从 $\bar V=P^\top\bar O$ 和 $\bar P=\bar OV^\top$ 开始。对每一行，Softmax 的导数可以写成一次内积和一次逐元素修正。

$$
\begin{aligned}
\bar L_i&=P_i\odot(\bar P_i-\langle P_i,\bar P_i\rangle),\\
\bar Q&=\bar L K/\sqrt{D_h},\qquad
\bar K=\bar L^\top Q/\sqrt{D_h}.
\end{aligned}
$$

在反向的四次矩阵乘之间，哪一步必须先得到整行的统计量？下图把可直接计算的值梯度与需要经过 Softmax 的路径分开。

![Attention 的反向计算与概率矩阵的两种来源](images/attention-backward.png){#fig-chip-abwd}

@fig-chip-abwd 左侧的 $\bar V$ 在概率块与输出梯度到齐后就能累加。右侧的 $\bar P$ 还要扣除行内积。利用 $O_i=P_iV$ 可得 $\langle P_i,\bar P_i\rangle=\langle O_i,\bar O_i\rangle$，从而先用输出和输出梯度算出校正量，再逐块恢复概率。FlashAttention-2 [[4]](#ref-4) 的反向算法正是利用这类分解安排不同块的工作。

前向两次矩阵乘，反向四次。若不保留概率，反向还要再次生成分数。FlashAttention [[5]](#ref-5) 利用分块与在线归一化，把重建概率的计算放在需要它的地方。

![FlashAttention 的分块访问与执行时间分解，原论文 Figure 1 [[5]](#ref-5)](images/flash.png){#fig-chip-flash}

@fig-chip-flash 中间的分块箭头说明，红色外循环分批装入 K、V，蓝色内循环逐块访问 Q。对每个查询块而言，每次读到新的 KV 块时都能更新先前的结果。若已处理部分的最大值为 $m$、指数和为 $\ell$，新块分数为 $s_j$，则 $m'=\max(m,\max_j s_j)$，更新为

$$
\ell'=e^{m-m'}\ell+\sum_j e^{s_j-m'}.
$$

加权和按同一比例修正，最后除以 $\ell'$，详见 [5.3 节](../03-ParallelDataflow/section.qmd#attention-的矩阵乘之间夹着归约)。图右侧的融合内核减少了 Mask、Softmax 和 Dropout 的往返读写。FlashAttention-4 [[6]](#ref-6) 进一步研究不同单元间的流水调度。

![50B 的 Gated GQA 和 Gated DeltaNet 计算路径](images/attention.png){#fig-chip-attn}

@fig-chip-attn 左侧每 8 个查询 head 共享一组 KV，32 个查询 head 仍各自计算分数，反向要把共享同一组 K、V 的梯度相加。右侧 GDN 则在每个值 head 上维护 $128\times128$ 的状态。给定衰减后状态 $\tilde S_t=\alpha_t S_{t-1}$，一次预测、修正和读取可写成

$$
e_t=v_t-\tilde S_t^\top k_t,\quad
S_t=\tilde S_t+\beta_t k_te_t^\top,\quad
o_t=S_t^\top q_t.
$$

逐步实现每个值 head 约需 $7d_kd_v+2d_v$ FLOP，包括衰减、两次矩阵向量乘和秩一修正。训练时按块组织，块内的更新可以转成矩阵运算，块间仍要传递边界状态。50B 每四层有三层 GDN、一层 Gated GQA，不能把 64 层全部套进 $S^2$，也不能把逐 token 递推的算量直接当成分块训练成本。

500B-A40 的 Attention 先做一次选择。@fig-chip-dsa 左侧的 Indexer 为候选位置打分，选择至多 2048 个位置。虚线表示各层自己的查询，橙色路径传递入选的位置编号。连续四层可以共用编号，每层仍要从自己的 KV 中取值。

![DSA 四层共享索引与各层独立的主 Attention](images/dsa.png){#fig-chip-dsa}

对长度 $S$ 的因果输入，设 $k_s=2048$。单层主 Attention 的有效配对数为

$$
A(S)=\sum_{t=1}^{S}\min(t,k_s)=
\begin{cases}
S(S+1)/2,& S\le k_s,\\
k_sS-k_s(k_s-1)/2,&S>k_s.
\end{cases}
$$

$S=8192$ 时，每层约 1468 万对，完整因果计算约 3356 万对。训练用展开形式，64 个 head 的非位置维、位置维和值维分别为 128、64、128，因此每对的两次矩阵乘共 $2\times64\times(128+64+128)$ FLOP。另有 12 组 Indexer 仍扫描完整前缀，仅 32 个 128 维索引 head 的点积就要按每对 $2\times32\times128$ FLOP 另计。序列翻倍后，主路径接近线性增长，索引路径却仍可能接近四倍。

[序列切分实验](labs/lab.html?P)中，8 条长度 4096 的序列合计 32768 行，一层 Dense FFN 前向约 37.11 TFLOP，一层 GQA 配对约 2.20 TFLOP。固定总行数，独立序列越多，GQA 配对越少，FFN 不变。固定序列数，长度翻倍，GQA 配对约增至四倍，DSA 主路径超过选择上限后逐渐接近两倍。Indexer 只计执行索引的 12 层。

### MoE 的稀疏计算与专家负载

DSA 决定一行查询读取哪些历史位置，MoE 决定这一行经过哪些网络。两者都有 Top-K，选择结束后的工作却不同。

| 特征 | DSA | MoE |
|---|---|---|
| 选择维度 | 历史位置 | 专家网络 |
| 动态数据 | 被选中的 KV | token 与专家权重 |
| 执行操作 | Top-K、Gather | Top-K、Dispatch、Grouped GEMM、Combine |
| 性能风险 | 索引扫描和不连续读取 | 专家不均衡和跨卡交换 |

FFN 里的选择沿另一个方向发生。每行送往 256 个路由专家中的 16 个，另有一个共享专家处理全部行。令 $M_e$ 为专家 $e$ 收到的行数，无丢弃时

$$
\sum_e M_e=16M,\quad \overline{M_e}=M/16,\quad
F_{\rm routed}=6DD_e\sum_e M_e.
$$

代入 $D_e=2176$，$M=4096$ 时平均每个专家只有 256 行。加上共享专家，每行经过的 FFN 中间宽度合计 $17\times2176=36992$，甚至超过 50B 的 30720。再乘各自层数，两个模型的 FFN 前向比值为 $48\times36992/(64\times30720)\approx0.903$。参数总量接近十倍，单 token 的 FFN 乘加却只差约一成。路由器的 $[M,6144]\times[6144,256]$ 投影、打分和选择仍需另计。

![固定容量与 Dropless MoE 的有效行、填充和溢出，来源为 NVIDIA [[7]](#ref-7)](images/drop.webp){#fig-chip-drop}

@fig-chip-drop 上半部三个专家各预留 10 行，实际到达 4、13、6 行。灰色的 10 个空位并不能接收红色的 3 行，因为它们对应别的权重。下半部把 23 行紧密排列，Grouped GEMM 通过偏移量找到每组起点。反向时必须沿相同映射将梯度送回原位置，对一个 token 的多条路径求和，还要用各专家输出计算路由权重的梯度。

如果保留全部路由行，只改变分配方式，总乘加不变，计算时间也会保持不变吗？实验把 256 个专家划成 16 组，每行从每组选一位。

<iframe src="labs/lab.html?D" title="专家行数分布与分组矩阵乘" width="100%" height="820" style="border:0"></iframe>

默认 128 行中有 32 行集中到各组第一位，其他行循环均分。热点专家得到 $32+96/16=38$ 行，其余各 6 行。按专家编号对 8 取模放置，最忙卡收到 704 行，达到均值的 2.75 倍。设备要等最后一组专家算完才能合并结果。

若全部集中，16 个热点按编号对 8 取模后落在同一张卡。单设备分组时间和均匀来源下的链路估计不能相加充当八卡实测。

NVIDIA 的 JAX 与 Transformer Engine 多机架实验 [[7]](#ref-7) 用 DeepSeek-V3 671B 测量 GB300 NVL72 的扩展效率。这里引用外部实测来观察负载不均的影响，本章的参数与流量估算仍采用 LLMSys-50B 和 LLMSys-500B-A40。

![Dropless MoE 训练的每卡吞吐与相对扩展效率，来源为 NVIDIA [[7]](#ref-7)](images/multirack.webp){#fig-chip-rack}

@fig-chip-rack 从 128 卡扩到 1024 卡，单卡从 1025 降到 990 TFLOP/s，相除约为 96.6%，与黑线末端的 97% 一致。这条曲线包含训练软件栈和并行布局的共同影响，不能只归功于某一个专家内核。

### 多模态与扩散模型的训练计算

视觉输入首先改变的是行数。高 $H$、宽 $W$ 的图像以边长 $p$ 切块，整除时形成 $HW/p^2$ 个 patch。视觉编码器在这些位置上做双向 Attention。合并相邻 $2\times2$ 个位置后，语言骨干只收到原来的四分之一，但已经完成的视觉计算不会随之减少。

![Qwen3-VL 的视觉编码、位置合并与多层特征注入，技术报告 Figure 1 [[8]](#ref-8)](images/qwen-vl.jpg){#fig-chip-vl}

@fig-chip-vl 从下往上读，图片和视频先进入 Vision Encoder，右侧 DeepStack 还把中间特征送到语言模型的不同层。若训练时只使用预提取特征，可以省掉在线视觉前向，但必须提前保存训练需要的各层特征。冻结编码器时仍要完成前向，端到端训练则还要沿这些注入点回传梯度。

视频生成进一步改变了参与配对的范围。Flow Matching 训练可在干净样本 $x_0$ 和噪声 $x_1$ 之间采样一个 $t$，构造 $x_t=(1-t)x_0+tx_1$，让网络拟合速度 $x_1-x_0$。一次训练样本通常只取一个噪声时间，采样器的迭代次数无需乘进每次训练的 FLOP。

以 Wan2.2 T2V-A14B 的公开配置 [[9]](#ref-9) 为例，81 帧、$720\times1280$ 的视频，按 $(4,8,8)$ 压缩，首帧单独保留，得到 $21\times90\times160$ 的网格。再按 $(1,2,2)$ 切块，

$$
S_v=\left(1+\frac{81-1}{4}\right)\frac{720}{16}\frac{1280}{16}=75600.
$$

单个 FFN 上投影为 $[75600,5120]\times[5120,13824]$，前向约 10.70 TFLOP。若做完整双向自注意力，40 个宽度 128 的 head 在一层就需要约 117.05 TFLOP 的配对计算。空间两轴各扩大一倍，投影增长四倍，配对增长十六倍。这里按完整网格估算，尚未计入文本交叉注意力。

![GR00T N1 的视觉语言条件和动作生成网络，原论文 Figure 2 [[10]](#ref-10)](images/groot.png){#fig-chip-groot}

机器人也可以用扩散模型生成一段动作。动作块的长度取决于控制任务，画面中有多少个视觉 token 并不直接决定要预测多少步动作。如 @fig-chip-groot 所示，图像和语言先经过 System 2，输出作为条件送入 System 1。机器人状态另走一条路径，在 System 1 中与待去噪的动作一起参与计算。训练时如果只更新动作网络，视觉语言条件可以在梯度边界处截断。若联合训练，动作损失也要通过交叉注意力传回视觉语言网络。

![动作与视频 DiT 的计算形状对照，左侧为依据 GR00T N1 机制构造的教学尺寸，右侧依据 Wan2.2 配置 [[9]](#ref-9) [[10]](#ref-10)](images/dit.png){#fig-chip-dit}

把 @fig-chip-dit 两侧的 Query 对齐，左边假设一行状态加 16 行动作、宽度 1536，右边有 75600 行。若左侧条件长度为 256，交叉注意力有 $17\times256$ 对，动作自注意力只有 $17^2$ 对。对短动作网络，改变条件长度可能比缩短动作块更值得先测。图中的动作宽度用于控制变量，论文实测的整网时延另行对照。

## 大模型训练的计算、存储与通信

现在把单个算子放回一次完整的预训练更新。每一步要在约 10.87 秒内交付一版新权重。要知道这个期限能否达到，需要同时检查各模块做了多少工作，以及哪些结果必须在下一段计算开始前准备好。

### 一次完整的训练迭代

预训练时，每个满批次有 $2^{22}$ 个有效 token，相当于 512 条长度 8192 的序列。假设按 128 个数据并行副本均分，每个副本每步处理 32768 行，可以分四个微批，每批一条序列。这里只分配工作量，还没有假定一张卡能够容纳一个副本。

![预训练中的模型层次与更新依赖，时间线仅示意先后关系](images/iteration.png){#fig-chip-iteration}

@fig-chip-iteration 上方的四层组合重复 16 次，每层都有一个 FFN。沿下方时间线看，前几个微批只累加梯度，最后一个微批的反向让各组梯度陆续就绪。图中以末次反向开始同步为例，橙色区域还在累积靠近输入端的梯度时，粉色区域已经可以同步靠近输出端的梯度。更新要等所需的梯度合并完毕。

| 阶段 | 主要计算 | 读取 | 交给下游的结果 |
|---|---|---|---|
| 数据准备 | 拼接、划分序列和位置 | 样本与边界 | token、标签和有效位置 |
| Embedding | Gather、哈希索引与投影 | 词表和 N-gram 表 | 输入表示与第 2 层附加输入 |
| Forward | 矩阵乘、注意力、递归、归一化 | 权重与输入 | 隐藏表示和待用激活 |
| Loss | 词表投影、Softmax、交叉熵归约 | 最后一层输出、标签 | 损失与 logits 梯度 |
| Dgrad | 转置乘法与逐元素求导 | 权重与上游梯度 | 上一层的梯度 |
| Wgrad 与累积 | 沿 token 归约、跨微批求和 | 激活、上游梯度与旧累积值 | 本副本的参数梯度 |
| Gradient Sync | 跨副本归约 | 各副本的局部梯度 | 聚合梯度或对应分片 |
| Optimizer Step | 更新矩、校正、衰减 | 梯度、主权重与优化器状态 | 新主权重与下一步计算副本 |

损失是前向与反向的交接点。对一个有效位置，若 logits 为 $z$、目标类别为 $y$，交叉熵的导数为 $\bar z_j=p_j-\mathbf1[j=y]$，其中 $p=\operatorname{softmax}(z)$。若取全局有效位置的平均，还需除以有效数量。把这些行拼起来，就是词表投影收到的 $G$。它产生的 Dgrad 穿过 64 层，最后回到输入表中用过的行。

在 @fig-chip-trace 中，用重复的内核定位迭代，再沿依赖检查等待。SemiAnalysis 的 Trainium3 案例 [[11]](#ref-11) 展示了 Neuron Explorer 中的追踪方法。

![Trainium3 的 Neuron Explorer 局部依赖视图，来源为 SemiAnalysis [[11]](#ref-11)](images/neuron.png){#fig-chip-neuron}

@fig-chip-neuron 中选中的白色区块与相邻轨道的操作由细线连接。横向空白可能意味着某个执行单元在等输入，同一时刻其他单元仍能运行。这张时间线来自另一套训练系统，用来说明如何读依赖，图中的区块不能直接当作上述预训练任务中某一层的实测时间。

接下来逐项计算预训练的算术量。用每 token 的训练 GFLOP 作单位，64 层 FFN 贡献 $64\times18DD_f$。16 层 GQA 每层要做 Q、K、V、输出门和输出投影，矩阵参数数目为 $D(3H_q+2H_{kv})D_h$。有效配对则要把三角形的面积除以 $S$。于是

$$
\begin{aligned}
f_{\rm FFN}&=64\times18\times6144\times30720,\\
f_{\rm GQA,proj}&=16\times6\times6144\times(3\times32+2\times4)\times256,\\
f_{\rm GQA,pair}&=16\times3\times4\times32\times256\times(S+1)/2.
\end{aligned}
$$

48 层 GDN 的键宽 $K_g=16\times128$、值宽 $U_g=64\times128$。Q、K 占两份键宽，V、输出门和输出投影占三份值宽，衰减和写入系数各占 64 列。因此该组投影每 token 需 $48\times6D(2K_g+3U_g+128)$ FLOP。再加上短卷积的 $48\times6\times4(2K_g+U_g)$，约为 50.975 GFLOP。词表输出按 $6D\times248320$ 计，N-gram 只把 $2048\times6144$ 的投影按矩阵计算。

如果只把 Dense 换成稀疏专家，容易漏掉另一个变化。500B-A40 还换用了 DSA，需要把主路径的 $A(S)$ 和 Indexer 的完整前缀分开。下面沿用前面的配对公式，先在 8192 长度下对齐两个模型，再看长度变化时哪些项决定增长速度。

[打开实验 · 单 token 训练构成与序列长度扫描](labs/lab.html?W)

50B 的 217.433 GFLOP 来自 FFN，15.703 来自 GQA 投影，6.443 来自 GQA 配对。加上 GDN 的 50.975、词表输出的 9.154、N-gram 投影的 0.0755 和已计输出归一化与门控的 0.002，合计约 299.786 GFLOP/token。**FFN 占已计工作量的 72.5%**。同一长度下，500B-A40 的小计为 242.985 GFLOP/token。其路由器投影只占约 0.453 GFLOP，但它决定了随后每个专家收到多少行。

将长度从 8K 增到 128K，50B 的小计增至 396.42 GFLOP/token，500B-A40 增至 262.52。前者只有 16 层完整 GQA，后者的主配对数受限，索引扫描仍会增长。这两个小计都没有计入 Softmax、Top-K、重计算和大部分逐元素操作。50B 还缺 GDN 分块核心及其反向、输出归一化与门控的反向。未知项没有按零成本推断。

现在可以把模型规模换回时间目标。一个满步约有 $299.786\times10^9\times2^{22}=1.2574\times10^{18}$ FLOP。全程按完整序列加最后 4096 个位置分别计算有效配对，得到

$$
F_{\rm pretrain,subtotal}\approx2.99786\times10^{23}\ \mathrm{FLOP},\qquad
\frac{F_{\rm pretrain,subtotal}}{30\times86400}\approx115.66\ \mathrm{PFLOP/s}.
$$

粗估的 115.74 PFLOP/s 与小计相近，是因为把 Embedding 查表计成稠密乘法，恰好抵消了部分漏算的配对。长度增至 128K 时，$6PT_{\rm tok}$ 无法反映新增配对。原例若扣除同步和更新后每步只剩 9 秒，所需持续算力就升至 139.7 PFLOP/s。

### 参数更新与激活重计算

总参数、激活参数和中间激活容易混淆。500B-A40 骨干共有约 501.38B 参数，按全书口径每 token 激活约 39.34B 参数。前者决定维护多少份模型状态，后者描述本次选择经过的参数集合。中间激活则是输入产生的张量，例如 $U,A,Z$，其大小随 $M$ 改变。两套骨干另配 80B N-gram 表，每 token 查 4 行，每行 512 个元素，不能按 80B 个矩阵权重计乘加。

一次 AdamW 更新对参数逐元素处理。以梯度 $g$ 为例，一阶矩累积 $g$，二阶矩累积 $g^2$，随后进行偏差校正、平方根、除法与权重衰减。它没有长归约轴，扩大矩阵阵列难以同比缩短这段时间。若 BF16 权重与梯度各占 2 B，FP32 主权重和两个矩各占 4 B，就要为每个参数维护 16 B。即使前面的矩阵乘采用 FP8，这些状态仍可保持原精度。

先把全模型按这一精度方案展开。下表用十进制 GB，每行独立计算，50B 取名义值，MoE 按 501384950784 个参数计，合计从未舍入的数值计算。

| 对象 | BF16 权重 | BF16 梯度 | FP32 主权重 | 两个 FP32 矩 | 总计 |
|---|---:|---:|---:|---:|---:|
| 50B Dense | 100 | 100 | 200 | 400 | 800 |
| 500B-A40 | 1002.77 | 1002.77 | 2005.54 | 4011.08 | 8022.16 |
| 80B N-gram 表 | 160 | 160 | 320 | 640 | 1280 |

按同一把尺子画出这些状态，可以直观看到按 token 激活的参数为什么无法用来决定整机容量。

![未分片训练状态的容量构成，N-gram 表按相同稠密更新方案单列](images/state-budget.png){#fig-chip-budget}

@fig-chip-budget 中紫色的两个矩占每行的一半。即使一次只调用少量专家，下一次仍可能访问其余专家的历史矩。80B 表若按行稀疏更新、使用独立优化器、分层放置或改变精度，各设备上的占用会随之改变。这里的 1.28 TB 只是统一方案下的对照。

训练时，送进矩阵单元的计算副本可以比长期维护的权重更窄。下面给出一种 FP8 混合精度安排，具体格式与缩放算法留到下一节。

| 对象 | BF16 对照 | FP8 混合精度示例 |
|---|---|---|
| 矩阵输入与部分计算权重 | BF16 | FP8 |
| 矩阵累加 | FP32 | 较高精度累加 |
| 待用激活 | BF16 | FP8 或 BF16 |
| 梯度 | BF16 | 按算子与累积策略选择 |
| 主权重 | FP32 | FP32 |
| 优化器状态 | FP32 | FP32 或单独配置 |

开篇的投影换成 FP8 计算副本，$6144\times30720$ 个权重的原始数据从 360 MB 降到 180 MB。Scale、对齐、额外的转置副本和量化转换会占用空间或时间。如果两种副本同时存在，应分别计入峰值。对中间激活，还需要知道它最后一次被使用的时间。

![相邻两层的前反向、激活使用区间与梯度就绪时间](images/lifetime.png){#fig-chip-life}

@fig-chip-life 中 A 的输入一直保留到 A 的 Wgrad，B 的输入反而先释放。若在 A 的入口设置检查点，反向时可以由它重算 B 的输入。PyTorch 的激活检查点机制 [[12]](#ref-12) 允许按算子选择保存或重算。选择时可比较每省下一字节需要重做多少计算，例如重做一次 SiLU 和重做整个上投影，代价差异很大。

若一段前向耗费 $F_0$，两个梯度合计 $2F_0$，重算其中比例 $r$ 的前向矩阵乘后，训练计算变为 $(3+r)F_0$。全量重算使这部分计算增加三分之一。峰值容量则要取 $\max_t\sum_{i\ \mathrm{live\ at}\ t} C_i$，只有缩短峰值时刻仍存活的张量寿命，才可能换来更大的微批。

按张量个数决定保留比例并不可靠。预算只够留下部分激活时，优先留下哪些结果能减少最多的重算？PyTorch [[12]](#ref-12) 给出了在一个 Transformer 上改变保存预算的实测曲线。

![选择性激活检查点的预算与速度，PyTorch 原图 [[12]](#ref-12)](images/checkpoint.png){#fig-chip-checkpoint}

@fig-chip-checkpoint 左端只需放宽少量预算，速度就明显上升，随后单位预算的收益逐渐减小。横轴是编译器配置的归一化预算。结合前面的 SwiGLU，保留昂贵投影的结果、在反向重做逐元素乘法，通常比为了省下同样字节而重做整次投影更合算。

### Microbatch 与梯度累积

令每卡每次更新固定处理 $R=8192$ 行，微批行数为 $M$，整除时累积 $a=R/M$ 次。数据并行副本数为 $p$ 时，全局每步处理 $paM$ 行。把大矩阵按行拆开，有

$$
\bar W=\sum_{j=1}^{a} X_j^\top G_j,\qquad
F_{\rm train}=a\cdot6MKN=6RKN.
$$

求和等价要求使用同一版参数，并对损失采用一致的归一化。各微批有效 token 数不同时，应按有效数量加权。拆分不会减少有效乘加，却会缩短每次 Wgrad 的归约长度，增加重复发射和累加次数。

以前面的 BF16 上投影为例，$C_W=360$ MB。每次前向和 Dgrad 各冷读一次权重，只保存一份输入 $X$，则 $C_X=2MK$，累计权重读取量为 $2aC_W$。

固定单卡每次更新处理 8192 行，[投影与梯度累积实验](labs/lab.html?G)只改变微批大小和累积次数，总乘加数相同。

微批从 128 行增至 512 行，累积次数从 64 降至 16，前向与 Dgrad 的权重冷读量从 45 降至 11.25 GB。三次矩阵乘在一次更新中的总用时从 18.96 降至 9.37 ms。微批再增到 8192 行，时间只降到 9.28 ms，单份输入却从 6 增至 96 MB。

Forward 和 Dgrad 的输出块数随行数增加。Wgrad 始终有 $96\times240=23040$ 块，变的是归约长度。上述估算按新写梯度计，旧梯度读回、累加和更新另算。

### 分布式训练的计算依赖

反向传播逐层产生梯度，已经算完的层可以先开始同步。如 @fig-chip-life 所示，通信行里的 Sync B 和计算行里的 Bwd A 在时间上重叠，只有超出这段计算窗口的同步才会让更新等待。若同步耗时为 $T_s$，能与它独立执行的计算窗口为 $T_w$，理想情况下最后还要等 $\max(0,T_s-T_w)$。矩阵计算提速后，窗口也会缩短。这是单个 Kernel 加速两倍、训练步却达不到两倍加速的一个原因。

假设有一段可与梯度同步同时开始的反向计算，原先需 8 ms，同步需 6 ms。把矩阵部分提速一倍，能否把这段时间缩到 4 ms？

![三种资源配置下的计算与同步，橙色为无法隐藏的通信](images/overlap.png){#fig-chip-overlap}

@fig-chip-overlap 第一组的同步全部隐藏在计算内，总时间为 8 ms。第二组计算缩短至 4 ms，仍要再等 2 ms，实际提速只有 $8/6=1.33$ 倍。第三组同步也缩至 3 ms，才实现两倍提速。这个例子假设两条路径并发时不互相抢占带宽。

把矩阵按输出列拆分，各设备能独立形成自身列块。沿归约轴拆分时，每张卡只得到部分和，必须等合并结束才能消费完整结果。专家并行则要等对应行到达才能执行。这里关注这些依赖改变了多少可并行的计算，具体的数据放置和集合通信算法留到后续章节。

扩展到更多设备，还要看固定的全局 Batch 能分给每张卡多少工作。MLCommons 在 MLPerf Training v6.1 分析 [[13]](#ref-13) 中按相同提交方与芯片系列整理了两组训练时间。

![同一任务内的相对训练加速比，MLCommons 根据 v6.1 提交结果整理 [[13]](#ref-13)](images/mlperf-scaling.png){#fig-chip-mlperf}

@fig-chip-mlperf 左侧 DeepSeek-V3 从 256 卡扩到 10240 卡，达标速度提高到 22.8 倍。右侧 Llama 3.1 8B 从 8 卡扩到 512 卡，提高到 9.2 倍。两者基线不同，达标时间也不能与 @fig-chip-rack 的单卡吞吐直接比较。

强化学习还会在一次更新里混入推理。以 MLPerf Training v6.1 收录的 Qwen3.5-397B GRPO 任务 [[13]](#ref-13) 为例，理解这类负载需要分别计量轨迹生成、验证、对数概率计算、策略更新和权重同步。长短不一的生成循环与整段轨迹的批量前向共享模型，却对应完全不同的矩阵行数。

## 大模型推理的计算负载

推理去掉了梯度计算，却引入了生成顺序。决定矩阵形状的关键问题是，在下一次调用模型之前，有多少个输入位置已经确定？

### Prefill 与多模态编码

Prompt 中各位置的输入都已知，Prefill 可以一次计算全部行的 Q、K、V 和 FFN。因果 Mask 限制一个位置能读取哪些历史信息，并不要求按位置逐个启动投影。如果有长度为 $L$ 的缓存前缀，只补算 $S$ 行，每个 head 需要处理 $SL+S(S+1)/2$ 对位置。前缀复用省去了旧行的投影，新行对旧行的注意力仍然存在。

以视频理解任务为例，32 帧 $448\times224$ 的图像按 $14\times14$ 切块，共 $32\times32\times16=16384$ 个视觉位置。空间合并后留下 4096 行，加上 256 个文本 token，语言骨干看到 4352 行。50B 主体矩阵前向约 412.13 TFLOP，16 层 GQA 的有效配对另需 4.97 TFLOP。若只在最后一个位置生成 logits，词表投影只算一行，约 3.05 GFLOP。把所有线性层都乘以 4352 会严重高估最后这一项。

比较两个视频输入时还要区分压缩发生的位置。编码之前减少帧数，视觉和语言两段都会少算。编码之后才合并 token，视觉前向已经执行完毕。端到端首 token 时间还包含输入处理、视觉编码、特征投影和等待调度的时间。

### Decode 与大小 Batch 推理

标准自回归 Decode 每个活跃请求贡献一行。对批内第 $i$ 个请求，令参与本步注意力的长度为 $L_i$，则同一层的两个主要项为

$$
F_{\rm proj}=2BKN,\qquad
F_{\rm GQA}=4H_qD_h\sum_{i=1}^{B}L_i.
$$

若一条请求的长度为 32768，单层 GQA 的配对约需 1.074 GFLOP，已经超过单个上投影的 0.377 GFLOP。前者按 32 个查询 head 计算，历史 K、V 却只按 4 个 KV head 保存。BF16 下每个位置为 $2\times4\times256\times2=4096$ B，单层 32K 历史共 128 MB。共享减少了重复提供的操作数，查询点积数保持不变。

增大 Batch 后，同一块 Dense 权重可应用到更多行，历史记录通常仍按请求分别处理。若生成 $J$ 个新位置，初始历史为 $L$，每步计入当前位置，则总配对数按 $JL+J(J+1)/2$ 增长。只测第一个 Decode 步会低估长输出请求的计算。

把单层的 128 MB 乘上 16 层，32K 历史就对应每请求 2 GB 的 GQA KV。若各请求互不共享历史，每步完整读取一次，Batch 为 1、8、32、64、128 时，仅此一项就有 2、16、64、128、256 GB。另有 48 层 GDN 的固定状态，每请求占用

$$
48(64\times128^2\times4+12288\times4\times2)=196.5\ \mathrm{MB}.
$$

每步完整读写一次固定状态需 393 MB。若把 50B 权重按每步冷读一次、约 100 GB（十进制）的名义值作比较，历史 KV 在 $100\times10^9/(2\times2^{30})\approx46.6$ 个请求时就与权重等量。实际稠密投影读取量还取决于词表查找、缓存、量化与分片。

MoE 的另一项变化来自不同请求的专家集合。一个 token 从 256 个专家中等概率、不重复地选 16 个。若不同 token 独立选择，某个专家连续 $B$ 次未入选的概率为 $(15/16)^B$。对所有专家的入选指示量求期望，得到

$$
\mathbb E[E_{\rm active}]=256\left[1-(15/16)^B\right].
$$

[单步状态访问实验](labs/lab.html?S)固定各请求的历史长度，对照权重复用与请求私有状态的增长。

默认 32K、8 个请求，GQA 历史读为 16 GB，GDN 读写约 3.07 GB。到 64 个请求，KV 一项已超过名义权重。500B-A40 的 48 层主记录每位置各有 576 个 BF16 元素，12 组索引各有 128 个元素。合计每位置 57 KB，32K 时每请求常驻 1.78125 GB。若每层只读 2048 个主记录，外加完整索引扫描，历史读取只有 $108+96=204$ MB。选中数据的物理读放大尚未计入。

每个路由专家的三个投影共 $3\times6144\times2176=40108032$ 个参数。每个非空专家只读一次，48 层 BF16 路由权重的期望读量为 $48\times\mathbb E[E_{\rm active}]\times40108032\times2$ B。请求数从 8 增至 32、再增至 128，每层平均覆盖 103.24、223.54、255.93 个专家。覆盖接近饱和后，新增请求更容易复用已有权重。真实路由若集中到少数专家，还要检查热点等待。

实际服务怎样选择 Batch，还要看用户能接受的输出速度。SemiAnalysis 的 InferenceX [[14]](#ref-14) 把系统总吞吐与单用户交互速度放在两个坐标轴上。

![DeepSeek R1 服务的单 GPU 输出吞吐与交互速度，来源为 InferenceX [[14]](#ref-14)](images/inference.png){#fig-chip-service}

@fig-chip-service 横轴越往右，单用户每秒收到的 token 越多，纵轴越高，每张 GPU 每秒交付的输出越多。给定交互速度下限，可以先在横轴画一条竖线，再找右侧最高的可行点。图中不同曲线还使用了不同引擎和推测解码配置，不能把曲线之间的差距全部归因于 Batch。

### 扩散生成、流式生成与闭环推理

视频 DiT 的每轮评估都有大量可并行位置，下一轮却要等待求解器更新样本。若网络评估次数为 $N_{\rm FE}$，视频交付时间可分解为

$$
T_{\rm video}=T_{\rm encode}+\sum_{j=1}^{N_{\rm FE}}T_{{\rm DiT},j}
+T_{\rm solver}+T_{\rm decode}.
$$

Wan2.2 配置默认 40 个采样步。若引导需要有条件和无条件两次预测，两支可以分开执行，也可以并成更大的 Batch。采样步数、执行调用次数、等价单样本评估次数要分别记录。GR00T N1 报告 [[10]](#ref-10) 中，在 L40、BF16 下生成 16 个动作的整块时间为 63.9 ms。把它除以 16 能得到平均每个动作分摊的时间，却无法说明第一个动作在 4 ms 内可用。

[重复投影实验](labs/lab.html?C)以 4096 行训练或 Prefill、单行及 128 行 Decode 为参照，分别统计每轮变化的 Query 与多轮共用的条件投影。

默认动作块有 16 步，状态和动作合成 17 行 Query，条件投影却有 256 行。视频的单次投影效率更高，总工作量也大得多。把网络评估次数乘进去，才能估计它们分别占用多少任务时间。

固定动作条件不变时，可以预先计算一次 K。评估 $R$ 次节省 $(R-1)T_K$，代价是保留条件投影结果。若缓存的额外管理与读取开销超过这段时间，收益就会消失。把视频从 81 帧调为 17 帧，时空网格从 21 层减至 5 层，单次上投影的工作量相应变为 $5/21$。累计曲线只包含列出的代表投影和外加常数，不预测完整视频或动作系统的延迟。

流式语音把时间约束进一步细化到帧。PersonaPlex [[15]](#ref-15) 在同一时间轴上组织用户语音、模型文本和输出语音。

![PersonaPlex 的双工输入与语音生成，论文 Figure 1 [[15]](#ref-15)](images/persona.png){#fig-chip-speech}

@fig-chip-speech 左侧混合提示提供音色与角色条件，右侧生成区的绿色输入与蓝色输出同时推进。实时率 $\mathrm{RTF}=T_{\rm compute}/T_{\rm audio}$ 小于 1，说明平均处理速度跟得上。若某一帧因排队而迟到，平均值仍可能合格，因此还要测帧间隔和尾延迟。

世界模型可以把并行维从请求扩展到候选动作。V-JEPA 2-AC [[16]](#ref-16) 编码当前观测，再用不同动作预测未来表征，与目标表征比较。

![V-JEPA 2-AC 的候选动作预测与目标比较，论文 Figure 7 [[16]](#ref-16)](images/mpc.png){#fig-chip-mpc}

@fig-chip-mpc 中蓝色预测器沿时间展开，红色损失决定下一轮保留哪些候选。若规划迭代 $I$ 次，每次评估 $C$ 条长度为 $H$ 的轨迹，预测工作量约为 $ICHF_{\rm predict}$。扩大 $C$ 可以把更多候选并入相同投影；扩大 $H$ 则可能增加必须依次完成的预测。两种设置即使 FLOP 一样，也对应不同的控制周期。

## 从计算负载到 AI 芯片架构

把实验中出现的形状放到一张芯片上，设计者要同时考虑长矩阵乘的持续吞吐、短矩阵的空闲比例和归约操作的响应时间。三者对芯片面积的使用方式并不相同。

### 训练与推理的架构需求

预训练的前向、Dgrad 和 Wgrad 轮换归约轴，阵列既要持续接收不同方向的操作数，也要合并局部梯度。短序列和稀疏专家则需要更小的块，或把独立矩阵合并调度。

长 Prompt 和视频 DiT 适合大规模矩阵并行。单请求 Decode 与动作 DiT 的行数少，每次发射和向量归约多等几十微秒，都会沿生成循环累积。

评价一种新设计时，可以对每类内核分别记录执行次数 $n_i$、有效计算量 $F_i$ 和实测速率 $P_i$。串行部分用 $\sum_i n_i F_i/P_i$ 估算，存在重叠时再沿依赖路径合并。若矩阵乘占原始时间的 75%，即使这一部分提速两倍，总加速比也只有 $1/(0.25+0.75/2)=1.6$。Softmax、路由和归约会占据新时间线的更大比例。

### 算力、存储与互联的平衡

按预训练每步 10.87 秒的时间预算倒推资源需求。先按各矩阵的实际形状估算计算时间，再检查工作集能否放下、HBM 能否持续供应操作数，最后把无法重叠的同步时间加回来。任何一项超出预算，都要回到相应的矩阵形状或调度窗口寻找原因。

为隔离 FFN 的九次矩阵乘，下面采用独立的 128 卡教学算例，每卡每次更新处理 8192 行，总计 $2^{20}$ 行，只有预训练全局批量的四分之一。投影采用 FP8 输入和 BF16 输出，峰值假设为 1 PFLOP/s。这种情况下，增加片上空间、提高算力和缩短同步，哪项更值得优先做？

<iframe src="labs/lab.html?T" title="FFN 训练负载与资源敏感性仿真" width="100%" height="820" style="border:0"></iframe>

Dense 的微批从默认的 128 行增加到 512 行，估算吞吐从每卡约 2536 提升至 2821 token/s，继续加到 2048 行只提高到约 2828 token/s。此时再扩大微批的主要结果是留下更多激活。切换到 MoE 后，最忙设备承担的行数直接进入专家矩阵，比较同一计算峰值下不同偏斜程度，能看出平均行数隐去了多少等待。

::: {.callout-note collapse="true" title="综合实验的估算边界"}

128 卡均分优化器状态，公共权重与梯度复制，路由专家均分。每卡两个路由专家，平均各处理 $8M$ 行，最忙卡按设定比例放大，共享专家处理 $M$ 行。保留每层输入和未重算的三份 FFN 中间值。公共参数每步按一次梯度分摊和一次权重收集估计，专家每层每微批计四次行交换。优化器按每参数 28 B 估算，来自梯度读取、主权重和两个矩的读写以及计算权重写回。

条形图将超过可重叠窗口的时间单列。热图不筛除容量超限点，预算内最高值只从可行组合中选择。曲线连接离散采样点，未计 Attention 执行、词表计算、临时区、N-gram 表及运行时开销。它适合比较局部参数敏感性，不能作为完整模型的交付吞吐。
:::

[架构对照实验](labs/lab.html?H)以教学芯片 A 为基线。B 只把矩阵峰值翻倍，C 把 HBM 带宽和 SRAM 容量同时翻倍。速度比取 A 的时间除以各自时间，未约束等面积或等功耗。

默认微批 512 行，B 的 Prefill 与视频上投影都接近两倍提速，单请求 Decode 几乎不变。C 在单请求与 128 行 Decode 上都接近 1.96 倍，但短动作投影只提高到约 1.14 倍，因为发射时间占比大。对同一架构 B，Dense 与 MoE 的 FFN 训练算例只提高到约 1.18 和 1.11 倍。计算窗口缩短后，更新和暴露的通信占比上升。

额定带宽也未必能被用足。SemiAnalysis uBenchX 的 Blackwell 微基准 [[17]](#ref-17) 中，同一颗芯片上，两种复制路径的快慢也会随在途数据量改变。如 @fig-chip-copy 所示，每个 SM 约有 16 KB 数据在途时，绿色的 LDGSTS 曲线高于橙色的二维 TMA 曲线。到 64 KB 时，前者已趋于平坦，后者仍在上升并超过了前者。每档取同组最高实测值，折线交点不能直接当作切换阈值。具体复制机制见 [5.4 节](../04-GPUMicroArch/section.qmd)。

![横轴为每个 SM 的在途数据量（KB），纵轴为 DRAM 带宽（TB/s）。绿色为 LDGSTS，橙色为二维 TMA。取自[原始数据对照实验](labs/lab.html?U) [[17]](#ref-17)](images/copy-bandwidth.png){#fig-chip-copy .lightbox width=75%}

### Google TPU 8t 与 TPU 8i

如果芯片设计者把更多资源分给乘加单元，什么样的负载才能用上这部分算力？第八代 TPU [[18]](#ref-18) 的两种设计恰好可以用来估算这条分界线。Google [[19]](#ref-19) 为大规模预训练设计的 8t 侧重持续矩阵吞吐，面向采样、服务和部分后训练的 8i 则增加了 HBM 带宽和片上容量。两者的[计算与互联路径](../06-NPUArch/section.qmd#fig-npu-eightt)将在 5.6 节展开。

| 单芯片规格与系统设计 [[19]](#ref-19) | TPU 8t | TPU 8i | 8i 相对 8t |
|---|---:|---:|---:|
| 主要负载 | 大规模预训练 | 采样、服务与部分后训练 | 侧重点改变 |
| FP4 峰值 | 12.6 PFLOP/s | 10.1 PFLOP/s | −19.8% |
| HBM 带宽 | 6528 GB/s | 8601 GB/s | +31.8% |
| HBM 容量 | 216 GB | 288 GB | +33.3% |
| Vmem | 128 MB | 384 MB | +200% |
| FP4 理论拐点 | 1930 FLOP/B | 1174 FLOP/B | −39.2% |

把 FP4 峰值和十进制 HBM 带宽代入同一套 Roofline。8i 在 $10.1/0.008601\approx1174$ FLOP/B 时先达到平台，8t 到 $12.6/0.006528\approx1930$ FLOP/B 才达到平台。两条曲线在正强度区间的交点位于 8t 的斜线与 8i 的平台之间。

$$
I_{\rm cross}=\frac{10.1\times10^{15}}{6528\times10^9}
\approx1547.18\ \mathrm{FLOP/B}.
$$

如果同一内核在两颗芯片上能维持相同的 HBM 算术强度，哪一侧会从更多乘加单元中获益？

<iframe src="labs/lab.html?R" title="TPU 8t 与 TPU 8i 的双 Roofline" width="100%" height="820" style="border:0"></iframe>

取 1500 FLOP/B，8t 的上界为 9.792 PFLOP/s，8i 已达 10.1 PFLOP/s。超过交点后，8t 仍能随复用增加而提速，直到 12.6 PFLOP/s。

这里比较的是相同 FP4 口径的理论上界。实际内核的精度支持、缩放开销、布局效率、片上复用、通信与调度都可能改变结果。前面的 BF16 工作点需要重新计算字节数与对应峰值，不能直接搬到这张图上。

### 算力密度与能效

设芯片上有 $n$ 个计算单元，每个单元每周期可执行 $m$ 次乘加，时钟频率为 $f$，则 $P_{\rm peak}=2nmf$。给定裸片面积 $A$，峰值密度与有效密度分别为

$$
\rho_{\rm peak}=\frac{2nmf}{A},\qquad
\rho_{\rm eff}=\frac{F}{TA}.
$$

若增加阵列使峰值提高 25%，利用率却从 80% 降到 60%，同面积的有效密度反而变成原来的 $1.25\times0.60/0.80=0.9375$。判断是否值得用阵列面积换取片上空间，可以重新运行宽投影、异形矩阵和专家分组实验，按实际任务中的调用次数汇总时间。

能效还要考虑功率。令瞬时功率为 $p(t)$，任务能量和每单位能量完成的有效计算为

$$
E=\int_0^T p(t)\,\mathrm dt,\qquad
\eta_E=\frac{F}{E}=\frac{P_{\rm eff}}{\bar p}.
$$

以归一化工作点为例，平均功率提高 20%，耗时缩短 10%，总能量会增加 8%。若耗时缩短 25%，总能量则下降 10%。因此在同等质量要求下，训练可以比较每个有效 token 的能量，视频生成比较每段视频的能量，闭环控制则要先筛掉无法按时完成的方案。没有功率测量时，$\sum_l Q_l e_l$ 只能估算各级搬运的能量贡献，还需另计计算与静态功耗。

## 总结与思考

同一份上投影权重，4096 行训练与单行 Decode 的计算量相差 4096 倍，教学芯片估计用时只差约 16 倍。解码省掉了乘加，仍要读完整份权重。提高并发能增加复用，代价是更多请求状态和可能更广的专家覆盖。[下一节](../02-NumericFormats/section.qmd)讨论精度和布局如何改变要搬运的字节数。

1. 两颗芯片的 BF16 峰值相同，其中一颗的 HBM 带宽翻倍。对单请求 Decode、4096 行训练投影和短动作投影，分别在什么条件下能接近两倍加速？
2. 500B-A40 每 token 激活的参数少于 50B Dense。若只允许查看专家行数直方图和矩阵执行时间，怎样区分边缘块浪费与热点专家拖尾？
3. 若片上 SRAM 翻倍需要削减四分之一的矩阵阵列，哪些矩阵的重复读取必须减少到什么程度，才足以抵消峰值损失？

## 参考与引用

1. []{#ref-1}**技术文章** Sevegnani、Fiameni，[Profiling LLM Training Workflows on NVIDIA Grace Hopper](https://developer.nvidia.com/blog/profiling-llm-training-workflows-on-nvidia-grace-hopper/)，2025
2. []{#ref-2}**技术指南** NVIDIA，[Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)，2023
3. []{#ref-3}**技术指南** NVIDIA，[Linear/Fully-Connected Layers User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-fully-connected/index.html)，2023
4. []{#ref-4}**论文** Dao，[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/pdf/2307.08691)，ICLR 2024
5. []{#ref-5}**论文** Dao 等，[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/pdf/2205.14135)，NeurIPS 2022
6. []{#ref-6}**论文** Zadouri 等，[FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451)，arXiv:2603.05451，2026
7. []{#ref-7}**技术文章** Lee 等，[Accelerating Dropless MoE Training in JAX with NVIDIA Transformer Engine](https://developer.nvidia.com/blog/accelerating-dropless-moe-training-in-jax-with-nvidia-transformer-engine/)，2026
8. []{#ref-8}**技术报告** Qwen Team，[Qwen3-VL Technical Report](https://arxiv.org/html/2511.21631v2)，arXiv:2511.21631v2，2025
9. []{#ref-9}**源码** Wan Team，[wan/configs/wan_t2v_A14B.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_t2v_A14B.py)，Wan2.2
10. []{#ref-10}**技术报告** NVIDIA，[GR00T N1: An Open Foundation Model for Generalist Humanoid Robots](https://arxiv.org/html/2503.14734v2)，arXiv:2503.14734v2，2025
11. []{#ref-11}**技术文章** Chen、Patel，[Amazon’s Trainium Takes a Strike at the Training King](https://newsletter.semianalysis.com/p/amazons-trainium-takes-a-strike-at)，2026
12. []{#ref-12}**技术文章** PyTorch Foundation，[Current and New Activation Checkpointing Techniques in PyTorch](https://pytorch.org/blog/activation-checkpointing-techniques/)，2025
13. []{#ref-13}**基准报告** MLCommons，[MLPerf Training v6.1: Bigger Clusters, Broader Hardware, and the Rise of Software-Driven Gains](https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/)，2026
14. []{#ref-14}**基准报告** SemiAnalysis，[InferenceX v2: NVIDIA Blackwell Vs AMD vs Hopper - Formerly InferenceMAX](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)，2026
15. []{#ref-15}**论文** Roy 等，[PERSONAPLEX: VOICE AND ROLE CONTROL FOR FULL DUPLEX CONVERSATIONAL SPEECH MODELS](https://research.nvidia.com/labs/adlr/files/personaplex/personaplex_preprint.pdf)，2026
16. []{#ref-16}**论文** Assran 等，[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/html/2506.09985v1)，arXiv:2506.09985v1，2025
17. []{#ref-17}**微基准** SemiAnalysis，[uBenchX: Blackwell Async Copy vs. TMA](https://inferencex.semianalysis.com/ubx/blackwell/async-copy-vs-tma)，Blackwell
18. []{#ref-18}**会议议程** Hot Chips，[Hot Chips 2026](https://hc2026.hotchips.org/)，2026
19. []{#ref-19}**技术文章** Gupta、Mugazambi，[Inside the eighth-generation TPU: An architecture deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)，2026
