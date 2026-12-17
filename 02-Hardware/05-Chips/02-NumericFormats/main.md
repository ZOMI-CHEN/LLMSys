<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.2 计算精度与数据格式 (DONE)

::: {.source-credit}
By 汪袁烁, ZOMI, 焦方正
:::

[上一节](../01-ChipWorkloads/section.qmd)算过 LLMSys-50B 的一次 FFN 上投影。只生成一个 token，芯片也要读完 $6144\times30720$ 个权重。用 BF16 存，恰好是 360 MiB。把每个权重压到 4 bit，矩阵只剩 90 MiB。现在给这次投影配一个 90 MiB 的缓冲区，能装下它吗？

如果用 NVFP4，还差 11.25 MiB 和一个浮点数。每 16 个权重共用一个 8 bit 的尺度，整张矩阵再配一个 FP32 尺度。即使装下这些数据，矩阵单元还得知道每段乘积应该放大多少，才能把它们加到一起。

把这笔账扩大到两套假想模型。先用名字里的 50B 和 500B 作为主干预算，每 GB 按 $10^9$ B 计。表内计入 MX 和 NVFP4 的块尺度，暂略张量级尺度、对齐、副本与保留高精度的层。

| 权重表示 | bit/参数 | LLMSys-50B（GB） | LLMSys-500B-A40（GB） | 相对 FP32 |
|---|---:|---:|---:|---:|
| FP32 | 32 | 200 | 2,000 | 100% |
| BF16 / FP16 | 16 | 100 | 1,000 | 50% |
| FP8 裸码 | 8 | 50 | 500 | 25% |
| MXFP8 / MXINT8 | 8.25 | 51.56 | 515.63 | 25.78% |
| MXFP6 / MXINT6（扩展） | 6.25 | 39.06 | 390.63 | 19.53% |
| MXFP4 / MXINT4（扩展） | 4.25 | 26.56 | 265.63 | 13.28% |
| NVFP4 | 4.5 | 28.13 | 281.25 | 14.06% |
| INT4 裸码 | 4 | 25 | 250 | 12.50% |

这里的 MXINT6、MXINT4 沿用每 32 个数共享 8 位尺度的研究设定。相同位宽下，两种 MX 编码的容量完全相同。为什么芯片还要为它们安排不同的乘加路径？

按全书配置逐层相加，两个主干分别有 50,416,609,280 和 501,384,950,784 个参数。后者每个 token 只激活约 39.34B，未选中的专家仍要有地方存放。两套配置另有 80B 的 N-gram 表，若用 BF16 常驻，还要各加 160 GB。一次查表只取其中一小部分，不能把整张表的容量当成每步流量。

@fig-nf-capacity 把主干和查表参数放在一起。蓝色主干从 BF16 压到 MXFP4，橙色的表没有缩小。在 50B 名义预算下，它已经占两者总容量的 $160/(160+26.5625)\approx85.8\%$。再把主干压小一半，整机也只少存约 7.1%。

![主干和独立 N-gram 表的常驻容量，两组横轴按各自模型缩放](images/capacity.png){#fig-nf-capacity}

芯片设计者也在改变乘加器。@fig-nf-evolution 中，NVIDIA [[1]](#ref-1) 用各代 GPU 支持的最低浮点位宽标注峰值。先沿灰柱看 A100 的 FP16、H100 的 FP8 和 B200 的 FP4，再看同代绿色的结构化稀疏峰值。灰柱之间还包含架构、频率和资源规模的变化，绿柱另有稀疏条件。MoE 选部分专家执行，也不会自动满足矩阵内部的稀疏条件。

![不同架构的低精度峰值，灰色为 Dense，绿色为 Sparse。NVIDIA，图 1 [[1]](#ref-1)](images/evolution.png){#fig-nf-evolution}

FP16 缩短了乘法输入，BF16 把更多位留给指数以适应训练的动态范围。进入 FP8，算子还要跟踪每个张量的峰值。到了块缩放 FP4，处理尺度的工作已经深入矩阵单元，数据在内存中怎样排列也会影响点积能否高效执行。

要从这些峰值走到一次可用的计算，先要解决一个矛盾。矩阵里的每个乘数只用几位，部分和却要接纳数千个量级不同的乘积。**一次矩阵乘法需要多少比特，取决于问的是哪一步。**

## 数值表示与计算误差

一串二进制码能表示哪些实数，决定了哪些输入在乘法开始前就已经相同。先把数轴上的点放好，再看计算结果落在两点之间时会发生什么。

### 浮点数与定点数表示

给一个 $b$ 位有符号整数 $q$ 约定 $f$ 位小数，便得到定点数 $x=q2^{-f}$。二进制补码的范围是 $[-2^{b-1},2^{b-1}-1]2^{-f}$。例如 8 位中留 4 位小数，步长为 $1/16$，上端到 7.9375。多留一位小数，步长减半，正端也缩到 3.96875。所有元素都受这一次选择约束。

设相邻的两组传感器数据分别在 $[-1,1]$ 和 $[-100,100]$ 之间。全用 8 位且 $f=0$，第一组只剩三个整数可用。若第一组取 $f_1=6$，第二组仍取 $f_2=0$，同样的整数 64 在两组中分别表示 1 和 64。把小数点的位置记录在块头，就得到 $x_{b,i}=q_{b,i}2^{-f_b}$。这个每块共用的幂次，正是块浮点的起点。

浮点数把小数点的位置也写进编码。设符号位为 $s$，指数域读成无符号整数 $E$，$m$ 位小数域对应整数 $F$，偏置为 $B$。正规数把二进制最高位的 1 隐去，

$$
x=(-1)^s(1.F)_2\,2^{E-B}
  =(-1)^s\left(1+\frac{F}{2^m}\right)2^{E-B}.
$$

例如 $-6.5=-(110.1)_2=-(1.101)_2\,2^2$。FP16 的偏置为 15，写成三段就是 `1 10001 1010000000`。同样 16 位，@fig-nf-fields 中 BF16 把绿色小数域的三位交给蓝色指数域。TF32 那一行只画乘法输入的有效位，张量在内存中仍可占 32 位。

![浮点位域按位宽等比例排列。红色表示符号，格内数字是位数](images/fields.png){#fig-nf-fields}

通常 $E=0$ 时去掉隐含的 1，指数固定在 $1-B$，于是 $x=(-1)^s F2^{1-B-m}$。$F=0$ 给出零，其余码点称为次正规数。它们填补了零到最小正规数之间的空隙。IEEE 型编码把全一指数留给无穷和 NaN。位数很少时，这一整排码点的代价很高，后面会看到几种不同的取舍。

### 动态范围与有效精度

把指数固定为 $e$，在 $[2^e,2^{e+1})$ 内让 $F$ 每次加一，相邻两个数相差 $2^e/2^m$。这就是该区间一个末位单位（ULP）的大小。特别地，从 1 向右走一步的间隔为机器 epsilon，

$$
\epsilon=2^{-m},\qquad \operatorname{ULP}(x)=2^{e-m}.
$$

最近舍入的最大距离通常是半个间隔。对没有上溢或下溢的正规结果，常用相对误差界 $u=2^{-m-1}$。跨过 2 的整数次幂时要分左右方向，1 左侧的间隔只有右侧的一半。表中使用 FP8 论文 [[2]](#ref-2) 与 OCP MX 规范 [[3]](#ref-3) 的低位编码，列出未缩放的正数。

| 格式 | 最大有限值 | 最小正规数 | 最小次正规数 | 1 向右的间隔 |
|---|---:|---:|---:|---:|
| FP32 | $3.40\times10^{38}$ | $2^{-126}$ | $2^{-149}$ | $2^{-23}$ |
| FP16 | 65,504 | $2^{-14}$ | $2^{-24}$ | $2^{-10}$ |
| BF16 | $3.39\times10^{38}$ | $2^{-126}$ | $2^{-133}$ | $2^{-7}$ |
| E4M3FN | 448 | $2^{-6}$ | $2^{-9}$ | 0.125 |
| E5M2 | 57,344 | $2^{-14}$ | $2^{-16}$ | 0.25 |
| E3M2 | 28 | 0.25 | 0.0625 | 0.25 |
| E2M3 | 7.5 | 1 | 0.125 | 0.125 |
| E2M1 | 6 | 1 | 0.5 | 0.5 |

输入 1.19 与两个相邻码点 1.125 和 1.25 的距离分别为 0.065 和 0.060，因此最近舍入选择 1.25。仅指定四位指数和三位小数还不足以确定范围。若保留全一指数，最大有限值只有 240；E4M3FN 则能表示 448。

### 舍入、溢出与误差传播

数值转换写作 $\hat x=Q(x)$。最近偶数舍入只在正好居中时检查保留部分的最低位。越过最大值后，饱和转换停在端点，另一些指令会产生无穷或 NaN。很小的数进入次正规区后绝对间隔固定，相对误差迅速上升。若执行路径把次正规数冲零，实际能用的范围还要缩小。

参数更新还会遇到一种更隐蔽的损失。令 $w_{t+1}=w_t-\eta g_t$，$w_t=1$，$\eta g_t=10^{-4}$。这个减量本身在 FP16 中是正规数，减完却落在 1 与左邻点的中点右侧，因为 $10^{-4}<2^{-12}$。每次把新权重写回 FP16 都得到 1。重复一万次，丢掉的更新也不会自行合并。

随机舍入（Stochastic Rounding）给小更新留下另一种机会。设两个相邻码点 $x_l\le x\le x_u$，且 $x_l<x_u$。按与另一端的距离分配概率，

$$
Q(x)=\begin{cases}
x_l,&\Pr=(x_u-x)/(x_u-x_l),\\
x_u,&\Pr=(x-x_l)/(x_u-x_l).
\end{cases}
$$

未饱和时，两项加权得到 $\mathbb E[Q(x)\mid x]=x$，条件方差为 $(x-x_l)(x_u-x)$。以从 1 减去 $10^{-5}$ 为例，FP16 向左跳一步的概率为 $10^{-5}/2^{-11}=2.048\%$。最近舍入一次也不动，随机舍入偶尔走一整格，FP32 主权重则逐步保留减量。一万次后的理想值是 0.9，单次随机轨迹不保证恰好落在这里。

<iframe src="labs/lab.html?A" title="浮点编码与随机舍入" width="100%" height="500" style="border:0"></iframe>

## 大模型数值分布与混合精度计算

同一个 Linear 层要同时应付突出的激活通道、反向传播的小梯度和长点积。把三个问题都交给同一种 16 位格式，会在哪一步先出错？

### 权重、激活与梯度分布

令 $X$ 有 $M$ 行、$K$ 列，$W$ 有 $K$ 行、$N$ 列。对损失求导，记输出梯度为 $dY$，由 $d(XW)=(dX)W+X(dW)$ 与链式法则得到三次矩阵乘。

$$
Y=XW,\qquad dX=dY W^\top,\qquad dW=X^\top dY.
$$

三次的归约长度分别是 $K,N,M$。在 50B 的上投影中，$dX$ 要加 30,720 项；换成 500B 的单个路由专家，这一维变成 2,176。反过来，$dW$ 的长度取决于实际送到该专家的 token 数。即使两层采用相同的权重格式，也要分开检查部分和与跨批梯度。

以一个注意力 head 为例，三个投影共享输入 $X$。@fig-nf-layer 上半部分的两条短边形成分数，较长的 V 分支绕过 Softmax，直到最后一次乘法才与概率相遇。

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad
S=QK^\top/\sqrt d,\quad P=\operatorname{Softmax}(S),\quad O=PV.
$$

反向从 $dO$ 分叉。$dV=P^\top dO$ 可直接计算，另一支先算 $dP=dOV^\top$，再按行求导。对第 $i$ 行有

$$
dS_{ij}=P_{ij}\left(dP_{ij}-\sum_l P_{il}dP_{il}\right),\qquad
dQ=dS K/\sqrt d,\quad dK=dS^\top Q/\sqrt d.
$$

括号里的和由整行共享。若这里提前丢掉有效位，误差会同时影响多个 $dS_{ij}$，再进入两个梯度投影。图中把分数和归约保留在 FP32，在矩阵边界使用 BF16，保存的 $P$ 同时供两条反向路径使用。

![单头注意力的关键数据依赖。绿色表示输入与保存值，橙色表示行归约，蓝色乘法以 FP32 累加](images/layer.png){#fig-nf-layer}

@fig-nf-distributions 上半部分对比了 SmoothQuant [[4]](#ref-4) 处理前后 OPT-13B 某线性层的实际分布。把 token 沿一个方向排开，少数特征通道形成连续的高脊。它们会反复支配整行最大值。下半部分来自 Micikevicius 等 [[5]](#ref-5)，统计的是 Multibox SSD 的反向激活梯度，横轴按二的幂分桶，左尾揭示了 FP16 下溢的风险。这两项观察分别指向通道缩放和损失缩放。

![上为 OPT-13B 通道幅度与缩放迁移，下为 SSD 激活梯度及 FP16 可表示范围。SmoothQuant 图 4 [[4]](#ref-4)，Mixed Precision Training 图 3 [[5]](#ref-5)](images/distributions.png){#fig-nf-distributions}

把同一条样本送进一次完整的前反向，可以直接比较权重、激活和梯度。我们按 Karpathy 的 microGPT [[6]](#ref-6) 实现单层、4 个 head、隐藏宽度 16 的字符模型，在公开姓名语料上训练 1,000 步。以 olivia 做下一字符预测，查询权重、查询向量和查询权重梯度的绝对峰值依次为 0.4404、1.699 和 0.01092。若用同一尺度覆盖三者，梯度能用的码点会明显减少。这组读数来自本地训练的教学模型，不代表两套 LLMSys 主干。

真实样本能显示幅度差异，人工分布则能分离原因。教学模式用种子 52 构造八组独立的 $32\times32$ 样本，从 FFN Up 起只放大第八列。它占 3.125%，足以抬高 P99。即使 $\max|X|/\operatorname{P99}(|X|)$ 很小，热图和 P50 仍能揭示一整列异常。

<iframe src="labs/lab.html?B" title="实测张量分布与动态缩放" width="100%" height="500" style="border:0"></iframe>

### FP16、BF16 与 TF32 的计算路径

先试 $10^5$，它超出 FP16 的有限范围，BF16 仍能给出有限近似。再试 1.001，FP16 得到 1.0009765625，BF16 却回到 1。梯度跨度大时，保住指数很有用；比较两个相近分数时，多三位小数可能更重要。

TF32 是另一种取舍。按 PyTorch 的数值说明 [[7]](#ref-7)，支持这条路径的 NVIDIA Tensor Core 可读取 FP32 张量，在乘法入口只保留十位小数，使用 FP32 累加。这样可沿用 FP32 存储与接口，权重读取量依然是每元素 4 B。排查误差时要同时记录矩阵乘精度开关、归约选项和设备，同一个张量类型可能走不同指令。

@fig-nf-compute 把四条路径的读写端对齐。TF32 与 FP32 两行从 HBM 读取同样的字节，只在乘法器入口分开。对 360 MiB 的 BF16 权重，换用 FP32 存储的 TF32 路径要读 720 MiB。乘法吞吐的收益在单行 Decode 中可能抵不过多读的字节。

::: {.callout-note collapse="true" title="四种乘法入口和写回路径"}
![存储格式、乘法输入、累加目标和写回格式的四种组合](images/compute.png){#fig-nf-compute}
:::

### 低精度乘法与高精度累加

以 $C_{ij}=\sum_{k=1}^K A_{ik}B_{kj}$ 为例，把读入、乘法、部分和与写回分别展开。令 $a_k=Q_A(A_{ik}), b_k=Q_B(B_{kj})$。顺序累加的一种模型为

$$
h_0=0,\quad h_k=Q_p(h_{k-1}+a_k b_k),\qquad
\hat C_{ij}=Q_{\rm out}(h_K).
$$

这里乘积与加法合并舍入一次。若乘积先截断，还需把 $a_k b_k$ 换成 $Q_{\rm mul}(a_k b_k)$。FP32 累加可以减少 $h_k$ 的舍入，却无法从 $a_k$ 找回原输入。把总误差拆开就能看清这条界线，

$$
\hat C-AB=(\hat C-\hat A\hat B)
 +(\hat A-A)B+\hat A(\hat B-B).
$$

最后两项来自操作数。第一项还取决于归约树。假定乘积精确、每次加法的相对误差至多为 $u$，一个早期乘积最多经历 $K$ 个 $(1+\delta)$ 因子。展开并以几何级数放大各阶系数，在 $Ku<1$ 时得到

$$
|h_K-\textstyle\sum_k a_k b_k|
\le \frac{Ku}{1-Ku}\sum_k |a_k b_k|.
$$

正负项抵消时，右边的绝对值和可以远大于结果。BF16 顺序累加 6,144 项甚至不满足这个界的前提。把长点积切成短段，先在局部求和，再用较宽的累加器归并，可以缩短误差反复传递的路径。具体硬件可能采用不同分组和内部位宽。

@fig-nf-train 最下一行还要处理跨迭代的误差。FP16 训练可先把损失乘以 $L$，反向得到 $L g$，转入高精度后除以 $L$，再做梯度裁剪和更新。遇到非有限梯度时跳过更新并减小 $L$。损失缩放保护反向的小量，FP32 主权重保护更新，两者解决的是不同环节。

::: {.callout-note collapse="true" title="FP16 混合训练与纯低精度更新"}
![三种训练路径。混合路径从主权重生成工作副本，更新结果留在 FP32](images/train.png){#fig-nf-train}
:::

数值实验取 $M=N=6$，便于逐格观察。每增加一项，读取两组均匀分布的随机数构成外积。所有配置复用相同前缀，以未量化的 FP64 顺序和为参考，报告 $\|\hat C-C_{\rm ref}\|_F/\|C_{\rm ref}\|_F$。默认 $K=1024$ 时，BF16 输入和 BF16 累加得到约 3.14%，只换 FP32 累加后约为 0.289%。

误差分解页分别比较精确量化输入的乘积、有限精度部分和、写回值与各自前一级结果，统一除以原始 FP64 结果的范数。不同误差可能抵消，三条分量的长度不能直接相加。成对归约把 1,024 项的最长加法链缩到 10 层。分段归约保留局部顺序，段间用 FP32 合并；当段长为 1，单个乘积仍经历一次局部舍入。

<iframe src="labs/lab.html?C" title="矩阵乘误差分解与归约顺序" width="100%" height="500" style="border:0"></iframe>

## FP8 数据格式与原生混合精度训练

从 BF16 再减八位，单靠调整指数和小数域已经很难兼顾前向和反向。FP8 训练增加了两个自由度，分别为不同张量选择编码，并让编码覆盖的实数区间随数据变化。

### E4M3 与 E5M2

E4M3FN 的偏置为 7。指数全一时仍可放有限数，只把小数全一的组合留给 NaN，最大值为 $(1+6/8)2^8=448$。E5M2 保留无穷和 NaN，最大值是 $(1+3/4)2^{15}=57344$。后者多覆盖了七个二进制数量级，在 1 附近却只有前者一半的码点密度。

同一个数 0.3952 落在 $[2^{-2},2^{-1})$ 内。@fig-nf-encoding 的两条 FP8 路径分别以 $1/32$ 和 $1/16$ 为间隔，得到 0.40625 和 0.375。多一位小数对这一项减小了误差，而更大的指数范围要等到数值跨出原来的上限才有用。

::: {.callout-note collapse="true" title="同一实数的四种编码"}
![同一实数的四种最近表示。NVIDIA Transformer Engine，图 1 [[8]](#ref-8)](images/encoding.png){#fig-nf-encoding width=65%}
:::

经典混合配方给权重和前向激活用 E4M3，给反向梯度用 E5M2。@fig-nf-loss 中同色的实线与虚线是一组模型的 BF16 和 FP8 训练曲线。比较同色曲线沿训练进度的距离，才能判断换精度的影响。论文 [[2]](#ref-2) 报告 175B 的对照困惑度时，BF16 基线只进行到 75%，不能把它读成两次完整训练的终值比较。

![GPT-3 系列不同规模的训练困惑度，横轴是归一化迭代进度。Micikevicius 等，图 1 [[2]](#ref-2)](images/loss.png){#fig-nf-loss width=78%}

### FP8 前向、反向与参数更新

原生 FP8 训练的关键在于，前向和反向的矩阵指令能直接消费 FP8 操作数。只把检查点存成八位，运行时展开为 BF16 送入乘法器，也能减少磁盘容量，却用不到 FP8 矩阵吞吐。回到 50B 的上投影，一次微批有 $X:[4096,6144]$、$W:[6144,30720]$、$Y:[4096,30720]$。下表采用经典 Hybrid 配方，E4 指 E4M3FN，E5 指 E5M2。

| 阶段 | 左输入 | 右输入 | 归约长度 | 累加目标 → 写回 |
|---|---|---|---:|---|
| Fprop | $X$，E4 | $W$，E4 | 6,144 | FP32 → BF16 $Y$ |
| Dgrad | $dY$，E5 | $W^\top$，E4 | 30,720 | FP32 → BF16 $dX$ |
| Wgrad | $X^\top$，E4 | $dY$，E5 | 4,096 | FP32 → FP32 $dW$ |
| 梯度累积 | 当前 $dW$ | 历史梯度 | 微批数 | FP32 → FP32 |
| Adam 更新 | 主权重、梯度 | 一阶矩、二阶矩 | 逐元素 | FP32 → FP32 主权重 |

@fig-nf-iteration 左侧有三个转换入口。前向把 BF16 工作权重和激活分别编码，矩阵单元用低位乘法、较宽的部分和完成 Fprop。$Y$ 写回后可以交给高精度非线性，$X$ 却不能立即释放，因为 Wgrad 还要读它。保留编码、保留源张量还是反向重算，决定了激活的峰值占用。

![一次 Hybrid FP8 更新。橙色转换产生数据和尺度，三路矩阵乘共享操作数，右下方完成跨微批累积与更新](images/iteration.png){#fig-nf-iteration}

反向到达的 $dY$ 同时供 Dgrad、Wgrad 使用。前者的输出要尽快返回上一层，后者可以直接累加到梯度缓冲。设每个微批等大，$g_t$ 为各微批梯度的平均，Adam 先更新 $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ 与 $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$。完成偏差修正后，主权重写为

$$
W_{t+1}=W_t-\eta\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
$$

更新前各微批看到同一版本的权重，可以复用其编码。更新后由新主权重生成 BF16 工作权重，旧 FP8 副本和对应尺度一起失效。若某一步因非有限梯度而跳过更新，还要协调各并行分片的更新决策，避免下一轮混用两个版本。

### 张量缩放与训练稳定性

给定 $X=[0.001,0.02,0.5,1.2,10,1000]$，直接转 E4M3FN 时饱和端点只有 448。若让峰值恰好落在这个端点，定义解码尺度 $s$、编码 $X_q$ 和重建值 $\hat X$ 为

$$
s=\frac{\max|X|}{q_{\max}},\qquad X_q=Q(X/s),\qquad \hat X=sX_q.
$$

这里 $s=1000/448$，最小非零重建幅度变成 $s2^{-9}\approx0.00436$，于是 0.001 被舍到零。尺度把整条数轴伸缩，却无法拉大最大值与最小非零值之比。全零张量可约定 $s=1$。有些库把乘到输入上的 $1/s$ 称为 scale，接入算子前要先确认方向。

下面的 Python 参考实现把正半轴按编码顺序列出，去掉末尾的 NaN。枚举 127 个候选值，先比距离，再用最低位打破平局。最高一位单独写入符号，零统一写为正零。输入取有限非空数组，返回紧密存放的字节和解码尺度。实际内核可用向量转换指令替代逐点搜索。

```python
def encode_e4m3(x):
    peak = max(map(abs, x))
    s = peak / 448 if peak else 1.
    levels = [(int(e > 0) + f / 8) * 2**(max(e, 1) - 7)
              for e in range(16) for f in range(8)][:-1]

    def encode(v):
        u = abs(v) / s
        i = min(range(127), key=lambda k: (abs(levels[k] - u), k % 2))
        return (int(v < 0) << 7) | i

    return bytes(encode(v) for v in x), s
```

静态校准把成本放到部署前。当前缩放必须先知道本次的绝对最大值（amax），若一块片上存储装不下张量，归约后可能再读一次。延迟缩放用历史值编码当前输出，同时记录新峰值供后续迭代使用。Transformer Engine [[9]](#ref-9) 把这些决策封装在低精度配方中。时间上的更新频率和空间上的共享粒度可以独立选择。

前文动态缩放页的第 20 步把峰值放大 32 倍。历史窗口来不及响应，256 个数中仅一个越界，占 0.390625%，却可能主导归一化均方误差 $\mathrm{NMSE}=\|X-\hat X\|_F^2/\|X\|_F^2$。从第 21 步起，旧峰值会继续占用范围。观察越界率和 NMSE，可以区分饱和与小值分辨率损失。

| 配方 | 共享范围 | 何时确定 | 主要代价 |
|---|---|---|---|
| Tensorwise Delayed | 整个张量 | 历史窗口 | 保存峰值，突变时可能饱和 |
| Tensorwise Current | 整个张量 | 本次归约 | 等待峰值，可能重读 |
| Rowwise FP8 | 行或列 | 本次局部归约 | 行列尺度的读写与广播 |
| Blockwise FP8 | 一维段或二维小块 | 生成块时 | 布局、局部归约与转置 |
| MXFP8 | 连续 32 个元素 | 生成块时 | 共享指数编码与方向副本 |

如果 $X$ 每行共享 $s_i^X$，$W$ 每列共享 $s_j^W$，一次点积里的尺度不随 $k$ 变化，可以在输出阶段恢复，

$$
\hat Y_{ij}=s_i^X s_j^W\left(\sum_k X^q_{ik} W^q_{kj}\right).
$$

50B 的 4,096 行投影只要读 4,096 个激活尺度和 30,720 个权重尺度。每个尺度若占 4 B，合计 136 KiB。

将共享范围缩短到行内一段会出现新问题。设矩阵为 $\left[\begin{smallmatrix}1&1\\64&64\end{smallmatrix}\right]$，为便于手算，每两项共享一个二次幂尺度，元素用 E2M1。按行取覆盖峰值的最小尺度，两行分别为 $1/4$ 和 16，原数全部精确。先转置再按行量化，每行都要容纳 64，较小的 1 被舍到零。因此一般有

$$
Q_{\rm block}(X)^\top\ne Q_{\rm block}(X^\top).
$$

@fig-nf-transpose 的绿色矩阵单元在前向和反向读取不同方向的编码。Transformer Engine [[8]](#ref-8) 可以从同一个高精度源产生两份副本，避免先解码已经损失信息的低位表示，再沿另一个方向做第二次近似。

![MXFP8 Linear 的行向和列向转换与复用。NVIDIA Transformer Engine，图 7 [[8]](#ref-8)](images/transpose.png){#fig-nf-transpose}

对这层 $6144\times30720=188743680$ 个参数，每个参数多留 1 B 就增加 180 MiB。若保留两份方向不同的 MXFP8 权重，两份裸码已等于一份 BF16，再加两套尺度就多出 11.25 MiB。

| 上投影的状态或候选副本 | MiB | 生命周期 |
|---|---:|---|
| FP32 主权重 | 720 | 跨优化步 |
| FP32 Adam 双矩 | 1,440 | 跨优化步 |
| FP32 梯度缓冲 | 720 | 跨微批累积 |
| BF16 工作权重 | 360 | 更新后刷新 |
| FP8 单份裸码 | 180 | 可按需生成 |
| MXFP8 单方向 | 185.625 | 含 $188743680/32$ B 尺度 |
| MXFP8 双方向 | 371.25 | 供不同归约方向复用 |

最后三行是不同的缓存选择。推理权重不变，常用方向可以离线打包；训练需把每次刷新的流量与跨微批复用次数放在一起衡量。若要重算前向，还需保证重放使用相同的尺度与随机舍入状态，避免无意中把重放当成新的历史样本。

### 大规模 FP8 训练实践

单卡节省一次转换时间，未必能缩短整个集群的训练步。分片权重在集合通信前完成低位转换，才有机会连同传输量一起降低；若接收端先收齐 BF16 再转换，这部分链路流量仍保持原样。尺度按哪些维度共享，也决定了各分片能否独立完成编码。

Wright 等 [[10]](#ref-10) 在 Crusoe 的 1,856 张 B200 集群上，用 TorchAO 与 TorchTitan 训练 Llama 3 70B，采用 HSDP2 和两路上下文并行。@fig-nf-cluster 左侧给出各规模的吞吐，右侧叠放多次运行的损失。比较吞吐要固定并行配置；比较收敛则要沿训练进度观察同一段下降趋势和波动。

![MXFP8 与 BF16 的训练吞吐和损失。Wright 等，图 3、4 [[10]](#ref-10)](images/cluster.png){#fig-nf-cluster}

原文概括的训练加速约为 1.22～1.28 倍。左表最大一行是 **1,504 卡**，由 $1577/1292\approx1.221$ 复算；128 卡一行的 $2163/1671\approx1.294$ 略高于摘要区间。作者另在 **1,856 卡**规模比较损失曲线。曲线大体重合说明这段训练的收敛趋势接近，不能据此推出全部下游任务等价。

## 块浮点与微缩数据格式

当同一行里既有 0.1 又有 400 时，逐行缩放也可能无能为力。把归约维切成小块，每一段使用自己的数轴，就能限制一个离群值影响的邻居数量。代价是矩阵乘的内部也要处理尺度。

### BFP、BBFP 与 DBFP

先看一张各行相差十倍的矩阵。用 E2M1 编码，非负半轴只有 $0,0.5,1,1.5,2,3,4,6$。为分清误差来源，先允许尺度取任意实数。

$$
X=\begin{bmatrix}
0.1&0.2&0.3&0.4\\
1&2&3&4\\
10&20&30&40\\
100&200&300&400
\end{bmatrix}.
$$

全局尺度 $400/6$ 使第一个正码点落在 33.33，前两行全归零。逐列缩放也保不住第一行，因为同列的首尾仍差一千倍。逐行缩放后，每行编码前都变成 $[1.5,3,4.5,6]$，只剩第三列需要舍入。决定共享方向的是幅度沿哪一维变化。

传统块浮点（BFP）把一块的表示写成 $x_i\approx2^{E_b}m_i$。若取 $E_b=\max_i E_i$，就要把各个有效数右移 $E_b-E_i$ 位，再截到固定宽度。原矩阵第一列的 0.1 与 100 的二进制指数分别为 $-4$ 和 6，前者要右移十位。若留下的位窗很窄，非零最高位也会移出窗口。

能否把窗口移到大多数元素附近？东南大学、后摩智能、南京大学和吉林师范大学合作的 BBAL [[11]](#ref-11) 引入双向块浮点 BBFP。@fig-nf-bbfp 左图中，上方的传统转换对齐到最大指数，下方把基准移到 Max−2。指数高于基准时左移，否则右移或保持。每元素的方向位选择高、低两段取位窗口，两段的重叠位用来减小跨越边界时的截断损失。

![BBFP 的编码与对齐、不同共享指数的误差、重叠位与硬件代价。Han 等，图 2、3、4 [[11]](#ref-11)](images/bbfp.png){#fig-nf-bbfp}

右上图的横轴是投影位置。Max−3 对若干层引入很大的均方误差，说明一味降低共享指数会挤掉大数的高位。右下图同时标出困惑度与硬件开销，论文的六位配置在三位重叠处标出精度最优点。方向位要随每个元素保存，不能只按尾数宽度估计容量。

如果幅度相近的元素并不相邻，固定分块本身也会产生误差。东南大学、后摩智能、南京大学和华中科技大学合作的 DB-Attn [[12]](#ref-12) 采用动态块浮点 DBFP。@fig-nf-dbfp 左图把相近幅度的数归入同一组，用接近分布中心的指数作对齐基准。论文采用中位指数平衡精度与开销。它改变了组员和基准，BBFP 则在组内给元素增加方向选择。

![从逐元素浮点到固定、动态分组，以及指数函数的分层查表。Wang 等，图 2、3 [[12]](#ref-12)](images/dbfp.png){#fig-nf-dbfp}

以 Softmax 为例，减去行最大值之后 $u_i\le0$，$\exp(u_i)$ 在零附近变化快，在负半轴远端很平缓。右图五个区间越接近零越窄。动态分层查找表 DH-LUT 先借共享指数选择子表，再由尾数定位表项。DBFP 引擎因此还要完成分组、索引、查表和归约。若只统计省下的浮点乘法，便漏掉了数据重排及查表资源。

### MXFP8、MXFP6、MXFP4 与 NVFP4

OCP 的 MicroXcaling 规范 v1.1 [[3]](#ref-3) 将原名 E8M0 的无符号尺度记作 UE8M0。MX 把一组元素表示成 $\hat x_i=s_bq_i$。UE8M0 块尺度只有指数，$s_b=2^{e_b}$，偏置 127，编码 255 留给 NaN，有限指数从 $-127$ 到 127。乘以二的幂可以化为指数调整。以下实验对非零块取 $e_b=\lceil\log_2(\max_{i\in b}|x_i|/q_{\max})\rceil$，保证覆盖峰值。这是一种保守策略，规范 [[3]](#ref-3) 也允许其他转换算法。

减少块长会增加尺度的密度。若每块有 $G$ 个元素，元素位宽为 $b$，块尺度占 $b_s$ 位，满块平均位宽为 $b+b_s/G$。下表只计逐块开销。

| 表示 | 元素 | $G$ | 块尺度 | bit/元素 |
|---|---|---:|---|---:|
| MXFP8 | E4M3 / E5M2 | 32 | UE8M0 | 8.25 |
| MXFP6 | E2M3 / E3M2 | 32 | UE8M0 | 6.25 |
| MXFP4 | E2M1 | 32 | UE8M0 | 4.25 |
| MXINT8 | INT8 | 32 | UE8M0 | 8.25 |
| NVFP4 | E2M1 | 16 | E4M3 | 4.5 |

MXFP6 在两个方向上折中。若块内最大幅度相对最小值仍很大，E3M2 能把小值留在数轴上；若幅度集中，E2M3 在同一指数区间多一位小数。但四个 6 位数占三个字节，读写端需要支持跨字节打包。展开成每元素一字节后，片上节省会小于文件里的节省。

@fig-nf-nvscale 展示 NVFP4 [[1]](#ref-1) 的两级表示。绿色元素只有四位，尺度的尾数为整块补充了可选的放大倍数。给整张张量一个 FP32 因子 $t$，块内用带小数的正 E4M3 值 $v_b$，令 $s_b=t v_b$。

::: {.callout-note collapse="true" title="NVFP4 的两级尺度动画"}
![NVFP4 的元素、块尺度和张量尺度。NVIDIA，图 2 [[1]](#ref-1)](images/nvscale.gif){#fig-nf-nvscale width=78%}
:::

先令整张量最大的块用满 E4M3 正端，再将其余块的峰值映射到同一尺度范围，就得到

$$
t=\frac{\max|X|}{448\times6},\qquad
v_b=Q_{\rm E4M3}\left(\frac{\max_{i\in b}|x_i|}{6t}\right),
\qquad \hat x_i=t v_b Q_{\rm E2M1}\left(\frac{x_i}{t v_b}\right).
$$

例如理想尺度为 1.375，向上选二的幂只能取 2，若 $t=1$，E4M3 可直接表示 1.375。小数尺度也有代价，块尺度向下舍入可能让最大元素饱和，极小的尺度还可能被舍到零，实验将这类块重建为零。@fig-nf-microblock 对齐相同数量的元素，MXFP4 每段只读一个尺度，NVFP4 则在中间多一次切换，局部峰值影响的范围也缩短一半。

::: {.callout-note collapse="true" title="微块边界动画"}
![32 元素与 16 元素微块的尺度边界。NVIDIA，图 5 [[1]](#ref-1)](images/microblock.gif){#fig-nf-microblock width=85%}
:::

还有一种途径可以改善已有格式的表示效果。后摩智能的 TORQ 预印本 [[13]](#ref-13) 把误差拆成两个尺度上的问题。@fig-nf-torq 第一排少数高方差块支配整体误差，第二排大量元素落在零附近，部分非零码点很少被选中。比较前后分布时应留意纵轴刻度。

![块间方差、块内码字占用与两级旋转。Xu 等，图 2、3、4 [[13]](#ref-13)](images/torq.png){#fig-nf-torq}

设正交矩阵 $R^\top R=I$，则 $XW=(XR)(R^\top W)$。TORQ 在块间用 Givens 旋转平衡方差，块内通过熵目标改善码字占用。图下方把权重一侧的旋转留给离线处理，激活一侧仍有在线代价。正交变换保持整体二范数，局部峰值和舍入误差却会改变。实际选择还要计入在线变换的读写与计算。

### MXINT8、MXINT6 与 MXINT4

相同的块头也可以带一组补码整数。对 $b$ 位补码 $q$，给定一个符号位、一个整数位和 $b-2$ 个小数位，令

$$
m=q\,2^{-(b-2)},\qquad \hat x=2^{E_b}m,\qquad
-2^{b-1}\le q\le2^{b-1}-1.
$$

在 MXINT8 中，字节 0xC0 作为补码是 $-64$，块指数为 3 时重建为 $-8$。共享尺度决定整块的量级，隐含的 $1/64$ 决定整数到定点尾数的换算。下表的六位和四位行是用于等容量比较的研究扩展，OCP v1.1 的标准整数项只有 MXINT8。

| 格式 | 未缩放步长 | 未缩放范围 | 32 个元素及一个尺度 |
|---|---:|---:|---:|
| MXINT8 | $1/64$ | $[-2,1.984375]$ | 33 B |
| MXINT6（扩展） | $1/16$ | $[-2,1.9375]$ | 25 B |
| MXINT4（扩展） | $1/4$ | $[-2,1.75]$ | 17 B |

@fig-nf-mxpath 把解码尺度固定为 1。E4M3 与 MXFP8 在 $[1,2)$ 中每隔 $1/8$ 有一个点，MXINT8 每隔 $1/64$ 就有一个。对 1.046875，MXINT8 可以精确表示，E4M3 会回到 1。若同块还有 $2^{-8}$，MXINT8 却会把它舍为零，E4M3 仍可保留。块内幅度集中时，等间隔网格用得更充分；长尾很长时，元素指数有独立价值。

![按相同尺度比较局部码点和数据通路。逐张量 FP8 可以在归约后恢复尺度，块格式需在归约内处理](images/mxpath.png){#fig-nf-mxpath}

预训练应分别统计 Fprop 的激活尾部和反向小梯度。即使前者适合整数网格，后者仍可能需要独立指数。长 Prefill 有充分的行复用，可以评估整数阵列吞吐；小批 Decode 的 MXINT8 与 MXFP8 同为 8.25 位，读权重并不天然更省。MoE 专家应逐个校准，避免高负载专家掩盖冷门专家的误差。KV Cache 还要查选中位置是否改变，Softmax 等非线性则另需转换或查表。

同一份 $8\times128$ 样本中，每行幅度翻倍，每隔 97 个元素放大 32 倍。MXFP4 与 NVFP4 的 NMSE 分别约为 0.0410 和 0.00914，差异同时来自块长与尺度编码。误差热图显示离群值影响的空间范围；平均位宽与 NMSE 的曲线中，若一个点左下方还有可选点，它就没有容量或误差优势。码本利用率只统计用过多少不同的值，不反映各码点的频率，不能替代 TORQ 的熵指标。

<iframe src="labs/lab.html?D" title="块浮点、整数网格与码本利用率" width="100%" height="500" style="border:0"></iframe>

### 块缩放矩阵计算与硬件实现

设 $A$ 形状为 $M\times K$，$B$ 为 $K\times N$，沿 $K$ 切为 $H=\lceil K/G\rceil$ 段。@fig-nf-blocks 中左下绿色矩阵每行分两段，配右边蓝色的 $M\times H$ 个尺度；右上绿色矩阵每列分两段，配下方 $H\times N$ 个尺度。黄色输出的一格要同时读取这两组蓝色数据。

![块缩放矩阵乘的数据与尺度形状。Colfax Research，图 1，引自 NVIDIA PTX 文档 [[14]](#ref-14)](images/blocks.png){#fig-nf-blocks width=78%}

把 $\hat A_{ik}=s^A_{i,b}A^q_{ik}$ 和 $\hat B_{kj}=s^B_{b,j}B^q_{kj}$ 代回点积，能提到括号外的因子只在当前段内不变，

$$
\hat C_{ij}=\sum_{b=1}^{H}s^A_{i,b}s^B_{b,j}
       \left(\sum_{k\in b}A^q_{ik}B^q_{kj}\right).
$$

若两段裸点积为 8 和 $-8$，尺度乘积分别为 1 和 4，正确结果是 $8-32=-24$。若先把裸点积加成零，任何输出尺度都救不回来。硬件可以在乘前恢复，也可以在分段累加途中对齐量级。指令要保证的是这些乘积在合并前获得各自的权重。

MXINT 的内层可以完全使用整数。若两边位宽分别为 $b_A,b_B$，记块内整数点积为 $T_h=\sum_{k\in h}q^A_kq^B_k$，则该块贡献为

$$
2^{E^A_h+E^B_h-(b_A-2)-(b_B-2)}T_h.
$$

例如 MXINT8 两侧的共享指数之和为 9，整数部分和 40 应贡献 $40\times2^{-3}=5$。下一块若指数和变成 11，同样的整数 40 就贡献 20。硬件可以移位对齐后相加，也可以把部分和转换到浮点累加器。选择前者时还要给移位、舍入和进位留出空间。

把一行与一列的四位数据解包成数值数组 $a,b$，尾块补零，尺度放在 $sa,sb$ 中。下面的参考实现把乘尺度放在内层循环外，两个输入的块边界必须对齐。

```python
def block_dot(a, b, sa, sb, group):
    total = 0.
    for h, (u, v) in enumerate(zip(sa, sb)):
        start = h * group
        partial = sum(a[k] * b[k] for k in range(start, start + group))
        total += u * v * partial
    return total
```

可以用另一条路径校验它。先逐个元素解码，再做普通点积。对两条路径输入同一组编码，差异应只来自浮点归约顺序。若误差总在块边界附近跳变，先检查半字节的高低顺序、尺度索引和尾块填充。

@fig-nf-mma 对比两条路径。上排普通 BF16 矩阵乘只画操作数供给，下排增加了独立的尺度通路。在 Colfax 分析的 Blackwell 实现 [[14]](#ref-14) 中，块尺度经共享内存（SMEM）暂存，再复制到 Tensor Memory（TMEM）。异步矩阵乘累加指令（MMA）需要两条路径的数据都就绪。即使尺度只有几个字节，等错一个阶段也会读到上一块的数据。

![以两个操作数都从 SMEM 读取为例，紫色通路把尺度送到块缩放 MMA](images/mma.png){#fig-nf-mma}

尺度的排布还取决于指令一次取多少操作数。沿 $K$ 取一个 32 B 的指令输入片段。它能放 32 个 FP8，或紧密打包的 64 个 FP4。前者按 32 个一组要一个尺度；后者若用 MXFP4 要两个，用 NVFP4 则要四个。对应的尺度向量长度分别是 1X、2X、4X。通用混合位宽路径还可能为子字节元素填充，只有选对打包指令才有上述密度。

@fig-nf-tmem 的每一行中，绿色区域按列和子列分布。每行的四个尺度必须落到指令约定的位置。沿纵向看，连续的逻辑矩阵行还要映射到不同 lane。若把普通行主序数组原样复制进去，地址连续也不能保证指令读对。

::: {.callout-note collapse="true" title="TMEM 子列布局详图"}
![Blackwell 的 4X 尺度在 TMEM 中的布局。Colfax Research，图 5，引自 NVIDIA PTX 文档 [[14]](#ref-14)](images/tmem.png){#fig-nf-tmem}
:::

以 $128\times128\times64$ 的 NVFP4 计算块为例，$A,B$ 各有 8,192 个元素，打包后各 4 KiB，每侧另有 $128\times4=512$ B 尺度。合计 9 KiB，双缓冲至少需要 18 KiB 的输入与尺度暂存。若完整输出片段以 FP32 驻留，还需 64 KiB 的累加空间。实际预算要按 SMEM 与 TMEM 分开检查，减少输入字节不一定能多驻留一个输出片段。

工程上可先在全局内存把尺度排成适合搬运的交错小块，让一个线程块所需的区域连续，再分阶段发起复制。

@fig-nf-bbal 展示了另一条数据路径。BBAL [[11]](#ref-11) 上半图将尾数送入乘法器，用方向位控制乘积的移位位置。下半图在累加端比较指数、移位对齐，再把新的部分和送回。Blackwell 的示例突出尺度如何送达指令，BBAL 则揭示改变编码会增加哪些选择器与移位逻辑。后者是论文提出的加速器设计，不能据此认定某款量产芯片已经实现了这条指令。

![BBFP 乘法、加法和部分和反馈。Han 等，图 5 [[11]](#ref-11)](images/bbal.png){#fig-nf-bbal width=82%}

注意力提供了一个比独立 GEMM 更严格的检验。在 $S=QK^\top/\sqrt{d}$、$P=\operatorname{softmax}(S)$、$O=PV$ 之间，$P$ 是第一段的归约结果，也是第二次乘法的输入。PyTorch 的低精度 Flash Attention 4 案例 [[15]](#ref-15) 在 FP32 Softmax 后生成 MXFP8 的 $P$ 和尺度。原本可复用的片上空间现在可能同时被另一阶段的累加器和尺度写入，需要额外同步。

反向还会同时使用 $dS$ 和它的转置。该实现以 $32\times32$ 区域求共同峰值，使两个方向可以复用转换。把量化融合进前一个生产算子的输出阶段，还能省下一次完整读写。

@fig-nf-fa4 上方把相邻轮次的 PV 和 QK 交错，填补等待 Softmax 的空隙。下方是反向的 TMEM 列分配，$dV$ 和 $dK$ 需要跨迭代保留，其他区域则在不同阶段复用。低位乘法越快，这些归约和同步就越容易落在关键路径上。

::: {.callout-note collapse="true" title="前向调度及反向累加器布局"}
![Flash Attention 4 的前向分块调度与反向常驻累加区。Shankar 等 [[15]](#ref-15)](images/fa4.png){#fig-nf-fa4 width=84%}
:::

Shankar 等 [[15]](#ref-15) 还在 Meta 内部的 GB300 上实测了内核吞吐。在文章的 LLM 测试形状下，前向吞吐从 BF16 的 2.00 PFLOP/s 提高到 MXFP8 的 2.85 PFLOP/s，约为 1.43 倍。反向保留 FP32 的 $dQ$ 累加时为 1.82 PFLOP/s，换成 FP16 累加为 1.98 PFLOP/s。后一个差值来自另一处精度选择。文章的模块集成则用于广告推荐的 Cross-Attention，换成短序列 Decode，需要重新测量归约、同步与布局开销。

## 整数量化与低比特推理

如果硬件擅长整数点积，还可以把实数映射到等间隔网格。这里首先要选的是零落在哪个整数上。这个选择会一直影响到矩阵乘的修正项。

### INT8、INT4 与非均匀量化

设尺度 $s>0$，零点 $z$ 为整数，采用仿射量化，

$$
q=\operatorname{clip}\left(\operatorname{round}(x/s)+z,q_{\min},q_{\max}\right),
\qquad \hat x=s(q-z).
$$

有符号 INT8 从 $-128$ 到 127，INT4 从 $-8$ 到 7。对称量化常取 $z=0$，用 $[-7,7]$ 对称覆盖 INT4 的两端。非对称量化可用 $s=(x_{\max}-x_{\min})/(q_{\max}-q_{\min})$，再把 $q_{\min}-x_{\min}/s$ 舍入并限制在整数范围内作为零点。区间要包含零，常数张量需单独处理。

对一个共享尺度的点积展开，得到

$$
\begin{aligned}
\hat y&=s_Xs_W\sum_k(q_{X,k}-z_X)(q_{W,k}-z_W)\\
&=s_Xs_W\left[\sum_k q_{X,k}q_{W,k}
-z_W\sum_k q_{X,k}-z_X\sum_k q_{W,k}+Kz_Xz_W\right].
\end{aligned}
$$

权重固定时可以预存列和。令 $z_W=0$，还可省去运行时的激活行和。整数累加也有上限，最坏情况下两个有符号 INT8 的乘积可达 16,384，连续累加 131,072 项就会超过 INT32 正端。分组、零点修正和偏置应一起做溢出检查。

给一个通用的保守预算。两个补码输入位宽为 $b_x,b_w$，单项最大绝对值不超过 $2^{b_x+b_w-2}$。有符号 $p$ 位累加器的正端是 $2^{p-1}-1$，故覆盖最坏情况需满足

$$
p\ge 1+\left\lceil\log_2\!\left(K\,2^{b_x+b_w-2}+1\right)\right\rceil.
$$

直接给完整乘积留 $b_x+b_w$ 位，再加 $\lceil\log_2 K\rceil$ 位，是更易布线的保守估计。对称输入的 INT8、INT6、INT4 在 $K=6144$ 时分别预留 29、25、21 位，在 $K=30720$ 时分别预留 31、27、23 位。这些是设计预算，精确下界在此各少一位。若只累加 32 项就恢复尺度，局部位宽可以缩短，但块间求和仍需单独核算。

@fig-nf-codebook 把三个码本缩到相近的区间。INT4 的步长固定，FP4 的步长随指数增大，正负零重合成一个点。QLoRA [[16]](#ref-16) 的 NF4 按近似正态权重的分位数构造非均匀码本，四位存的是索引。以块绝对最大值归一化后，小幅度权重密集的区域可以分到更多点。

![三种四位编码的重建位置。INT4 除以 8，E2M1 除以 6，NF4 使用归一化码本](images/codebook.png){#fig-nf-codebook}

NF4 的索引不能直接送进按 E2M1 解码的乘法器。典型路径先查表、乘块尺度，再用 BF16 参与矩阵乘。把一组尺度再量化一次可以进一步节省存储，也增加一级解码依赖。

### 权重、激活与 KV Cache 量化

W4A16 里，W 和 A 分别说明权重和激活的位宽。@fig-nf-linear 第二行给出一种融合路径。读取 INT4 后要拆出半字节，恢复有符号值、乘尺度，与 BF16 激活相乘。若先把整张矩阵写回 HBM 再交给另一个 GEMM，省下的流量很快就会被中间副本吃掉。

![同一 Linear 层的五种实现。橙色框为操作数准备，蓝色框为点积与累加，最右侧写回 BF16](images/linear.png){#fig-nf-linear}

回到开篇的矩阵。W4A16 每 128 个权重共用一个 FP16 尺度，紧密存放为 $90+2.8125=92.8125$ MiB。若每组再存一个字节的零点，加 1.40625 MiB。若另行物化 BF16 权重，还要写 360 MiB、读 360 MiB。融合内核把展开值留在寄存器或片上缓冲，才有机会保住这部分收益。

W8A16 同样可以只压缩权重。W8A8 能让两侧都以 INT8 进入点积，再把 INT32 结果按行列尺度恢复。W4A8 要检查内核能否直接处理异宽操作数，或者需要把权重展开到 8 位。W4A4 若选择前面的块浮点路径，还要为动态激活做分块归约。短 Decode 常受权重带宽限制，长 Prefill 才更有机会摊薄准备开销，发挥低位乘法阵列的吞吐。

KV Cache 的两个操作数位于 Softmax 两侧。令 $\hat K=K+\Delta K,\ \hat V=V+\Delta V$，固定查询 $Q$，则

$$
\Delta S=\frac{Q\Delta K^\top}{\sqrt d},\quad
\Delta P=\operatorname{Softmax}(S+\Delta S)-P,\quad
\Delta O=\Delta P\,V+P\,\Delta V+\Delta P\,\Delta V.
$$

对单行列向量 $p$，小扰动下一阶近似是 $\delta p\approx(\operatorname{diag}(p)-pp^\top)\delta s$。键的误差会重分配概率；值的误差按概率直接进入输出。若还有 Top-k 筛选，边界上的位置可能被替换，这时固定集合上的一阶近似就不够了。可分别只量化 K、只量化 V，再同时量化，记录位置一致率和输出误差。

### 模型结构与低精度计算

同一份权重误差 $\Delta W$ 在不同输入上造成的输出误差为 $X\Delta W$。若第 $j$ 个输入通道反复出现大值，第 $j$ 行权重上的舍入就格外显眼。SmoothQuant [[4]](#ref-4) 图 5 利用正对角矩阵 $S$ 做等价变换，

$$
Y=XW=(XS^{-1})(SW),\qquad
S_{jj}=\frac{(\max_i|X_{ij}|)^\alpha}{(\max_l|W_{jl}|)^{1-\alpha}}.
$$

非零通道上取 $\alpha=1/2$，若激活峰值为 64，权重峰值为 0.25，尺度就是 16。变换后两者峰值都为 4。可把逆尺度折进上游归一化的仿射参数，权重侧离线处理。若一份激活供多个投影共享，折叠前要协调各消费者的尺度。论文图 6 的算子映射说明，变换之后仍需在整数投影与高精度非线性之间转换。

AWQ [[17]](#ref-17) 依据校准激活选择需要保护的权重通道，GPTQ [[18]](#ref-18) 利用二阶信息把部分偏差补偿到未量化权重。进一步把权重压到一位时，激活的长尾仍在。Zhao 等的 BWLA [[19]](#ref-19) 研究二值权重与低位激活的组合，例如 W1A6，实际速度还取决于打包、转换与异宽乘法的支持。

当激活、权重都要压到 4 位时，迁移可能只是把离群值集中到权重一端。@fig-nf-pixart 中间两幅显示，平滑后激活的红色尖峰减少，权重却出现更高的峰。SVDQuant [[20]](#ref-20) 再从平滑后的权重中抽出主奇异方向，右侧剩余矩阵的范围随之收缩。

![PixArt-Σ 的输入、权重与残差分布，红色标注离群部分。Li 等，图 4 [[20]](#ref-20)](images/pixart.png){#fig-nf-pixart}

把变换后的操作数仍记为 $X,W$。令 $W=U_r\Sigma_rV_r^\top+R$，用 $\mathcal Q$ 表示含尺度恢复的低位近似。@fig-nf-residual 上方处理大矩阵，下方保留宽度为 $r$ 的中间表示，

$$
\hat Y=\mathcal Q(X)\mathcal Q(R)+(XU_r)(\Sigma_rV_r^\top).
$$

![低位残差主路与高精度低秩分支，两路在输出处相加](images/residual.png){#fig-nf-residual}

主路原需 $MKN$ 次 MAC，旁路增加 $Mr(K+N)$ 次。以视频 DiT 的 $K=5120,N=13824,r=32$ 为例，额外 MAC 约为 0.86%。但旁路要读高精度 $X$，若单独启动还要物化 $M\times r$ 和一份待合并的输出。把降维和输入量化融合、升维和输出合并融合，能让高精度输入及部分和就地复用。

下面用余弦正交基合成 $16\times16$ 矩阵，奇异值为 $(j+1)^{-p}$。为隔离权重误差，令 $X=I$，旁路用 FP64，残差以最大幅度除以 7 做对称 INT4 量化。默认 $p=1,r=4$ 时，旁路增加 128 次 MAC，相对误差约为 4.81%。把谱调平，比较同样的秩能移走多少能量。截断残差的范数随秩下降，重新选择尺度后的量化误差却不必逐点下降。

::: {.callout-note collapse="true" title="扩展观察：低秩旁路的精度与额外乘加"}
<iframe src="labs/lab.html?rank" title="扩展观察：低秩旁路的精度与额外乘加" width="100%" height="500" style="border:0"></iframe>
:::

当同一主干接收视觉和文本两类输入时，极值还会跨模态传播。后摩智能、东南大学和西安交通大学参与的 MQuant [[21]](#ref-21) 分别为视觉与文本校准静态激活尺度。@fig-nf-mquant 中两种颜色的 token 原本交错出现，重排后同一模态连续存放，便于成段应用尺度。

![MQuant 的模态特定静态量化与 AIFS。Yu 等，图 2 [[21]](#ref-21)](images/mquant.png){#fig-nf-mquant width=82%}

设重排矩阵为 $\Pi$，分数会变为 $\Pi S\Pi^\top$。因果掩码也须按相同的行列置换，位置编码保留原位置语义，最后恢复输出顺序。若只移动 token 仍使用普通下三角掩码，重排后的邻接关系会改变可见上下文。右侧两张掩码正好展示了这一约束。

在扩散模型上，另一种选择是把额外工作安排在部署前。伊利诺伊大学芝加哥分校、中佛罗里达大学、上海交通大学与后摩智能合作的 QuEST [[22]](#ref-22) 选择承载时间信息及对位宽敏感的层，在局部和全局监督下微调。@fig-nf-quest 上方区分冻结与可训练部分，下方在 W8A8 和 W4A4 两组中比较了实际生成结果。

![选择性微调与生成样例。Wang 等，图 1、4 [[22]](#ref-22)](images/quest.png){#fig-nf-quest}

右侧 W4A4 中，同样的低位预算可以得到完全不同的轮廓和纹理。单张图只能说明失真形态，评估还要固定采样器、提示和随机种子，并在多样本上统计质量。与 SVDQuant 增加推理旁路相比，QuEST 需要校准和微调资源，推理时不必为了这一补偿额外执行低秩分支。

## 计算精度与系统效率

到这里可以为每类张量分别记账。训练先查哪些状态必须跨步保存，推理先查哪些数据每步重读，分布式执行还要查跨设备发送的究竟是哪份表示。

### 计算单元与存储布局

浮点乘法要处理符号、阶码和有效数，归约前还要对齐乘积。整数点积可以共用一棵定宽加法树，块浮点则把一部分对齐工作移到树的出口。节省多少面积，取决于局部加法树、尺度缓冲、移位器和输出转换共同占用的资源。

@fig-nf-energy 给出了剑桥大学 Cheng 等 [[23]](#ref-23) 的定制数据流研究。柱形读左轴的能效，折线读右轴相对 FP32 的精度变化。混合精度方案按层选择位宽。不同模型上的排序和精度代价并不一致，不能直接把研究设计的能效换算成商业 GPU 的峰值。

::: {.callout-note collapse="true" title="各模型的能效与精度对照"}
![不同 MXInt 配置与混合精度的能效和精度。Cheng 等，图 8 [[23]](#ref-23)](images/energy.png){#fig-nf-energy width=75%}
:::

开篇的容量估算现在可以推广到真实缓冲区。设 $N_e$ 为逻辑元素数，$N_b$ 是逐行分组后实际块数。把零点、张量尺度和索引归入元数据，尾块无效元素和对齐字节归入填充，则

$$
D_{\rm total}=\frac{N_e b_{\rm data}}8+
\frac{N_b b_{\rm scale}}8+D_{\rm metadata}+D_{\rm padding}.
$$

例如 130 个 INT4 权重按 128 分组，若每组都补满，数据区为 128 B，其中 63 B 是填充；再加两个 FP16 尺度和两个单字节零点共 134 B。按裸码算只有 65 B。若换成多个短行，要对每行分别向上取整。

在实际部署中，目标设备的算子支持会反过来限制量化方案。后摩 M50 的公开软件流程 [[24]](#ref-24) 用 PostMo-Quant 将浮点模型转换为适配设备的定点模型。部署时应对照编译后的算子、转换节点和设备输出逐层验收。这里能确认的是工具与设备的部署关系，论文中的 BBFP、DBFP 和 TORQ 需分别核对后端支持。

### 训练、推理与通信精度配置

下表给出两套主干的一组训练基线。矩阵输入、乘法类型、累加目标和输出分开列，便于对照实际算子。FP32 目标表示希望保留的部分和精度，内部截断行为仍需按指令验证。

| 对象 | LLMSys-50B | LLMSys-500B-A40 |
|---|---|---|
| 工作权重与残差流 | BF16 | BF16 |
| 前向权重与激活输入 | FP8 E4M3 | 专家 FP8 或 MXFP8 |
| 反向梯度输入 | FP8 E5M2 | FP8 或 MXFP8 |
| 矩阵乘法 | FP8 乘法 | FP8 或块缩放乘法 |
| 局部累加与输出 | FP32 累加，BF16 写回 | 同左 |
| 梯度累积、主权重与更新 | FP32 | FP32 |
| Adam 一阶矩、二阶矩 | FP32 | FP32 |
| Softmax、Norm 关键归约 | FP32 | FP32，Router 关键路径也用 FP32 |
| 跨卡通信 | BF16 | BF16，另测 FP8 派发 |

未分片 Adam 的工作权重、主权重、梯度和双矩分别需要 2、4、4、8 B。$P$ 个参数仅常驻状态就要 $18P$ B，按名义主干为 900 GB 和 9 TB。即便用一份 FP8 权重完全替换 BF16，也只省 $1/18$。若 BF16 仍在，额外缓存正向与转置两份 MXFP8，理想满块下反而加 $2.0625P$ B。训练激活、重计算与临时工作区还需单列。

推理可释放梯度和 Adam 状态。小批量先考虑 W4A16 降低权重流量，长输入可以测试 W8A8 或具备块缩放支持的 W4A4。长上下文还要查 KV Cache。50B 有 16 层 GQA，每个位置存 $16\times2\times4\times256=32768$ 个 KV 元素。单序列 32K 用 BF16 占 2 GiB，加 48 层固定递归与卷积状态共约 2.192 GiB。只把 KV 裸码改为 8 位，总量约 1.192 GiB。

500B 的 DSA 每个位置存 $48(512+64)+12\times128=29184$ 个元素，BF16 下为 57 KiB。32K 时占 1.78125 GiB。一次只选部分历史位置参与注意力，未来查询仍可能选到其余位置。减少参与点积的位置数，不能按相同比例删掉缓存。压缩键还可能改变选中的位置，压缩值则直接影响聚合结果，两者应分开验证。

通信只计真正过链路的字节。500B 派发一行 6,144 维激活，BF16 为 12,288 B，MXFP8 为 $6144+192=6336$ B。4,096 个 token 各选 16 个路由专家，若每份都跨卡、逐份复制，单向载荷分别为 768 和 396 MiB。若先在源端还原 BF16，就要按 768 MiB 记。实际还应扣除本地路由和同卡复用，另加目的索引、对齐与返回流量。若链路有效带宽为 100 GB/s，节约的串行传输时间至多约 3.90 ms，可与编解码未被覆盖的时间比较。

### 分布差异、离散选择与多步误差

**分布差异。** 图像经 Vision Encoder、Projector 进入语言主干，语音经声学编码器进入同一残差流。不同模态占用的 token 数和幅度不一样。校准时可以分模态记录投影前后 P99、饱和率和零值率，再用混合序列复查。视频还要跨帧检查亮度和运动的一致性，语音可对照静音段与强音段的频谱误差。只统计整个序列的平均误差，很容易淹没短暂事件。

**离散选择。** MoE 的 Router 还存在离散边界。一般路由可用 $p=\operatorname{softmax}(xW_r)$ 后取 Top-k。全书 500B 基线用 sigmoid 打分，加专家校正偏置后从 256 个候选中选 16 个，再按所选原始分数归一化并乘 2.5，共享专家始终执行。令排序用的分数为 $p$，边界间隔为

$$
\Delta=p_{(k)}-p_{(k+1)}.
$$

若每个分数的误差不超过 $\varepsilon$，最坏情况下选中侧减 $\varepsilon$，落选侧加 $\varepsilon$，因此 $\Delta>2\varepsilon$ 足以保证集合不变。间隔更小时要实测切换率。集合不变也可能改变混合权重，集合改变则还会改变 All-to-All 的目的地和最忙专家的负载。

教学算例缩为 32 个专家，256 个 token，零偏置，只舍入 sigmoid 输出。按原始间隔排序后每 32 行一组。默认 BF16、Top-4 有 17 行改变集合。路由差分热图中同一行的两种颜色表示被移除和新增的专家。这个切换率不能外推到 256 个专家、Top-16 的主干。

::: {.callout-note collapse="true" title="扩展观察：专家路由差分热图与负载变化"}
<iframe src="labs/lab.html?router" title="扩展观察：专家路由差分热图与负载变化" width="100%" height="500" style="border:0"></iframe>
:::

**重复迭代。** 扩散模型的误差会沿时间传递。Q-Diffusion [[25]](#ref-25) 讨论了去噪各步激活分布的变化和跨时间步校准。对于 $x_{t-1}=f_\theta(x_t,t)$，早期一次量化会改变下一次网络的输入。若在视频 DiT 中反复执行同一个低位投影，单步重建误差无法直接预测最终画质。

@fig-nf-diffusion 左图沿去噪顺序从大时间步走向零，比较量化与浮点输出的均方误差。右图展示不同时间步的激活范围。固定一个时间步校准，可能让另一些时间步落在饱和区，或使小幅度变化难以分辨。前面的生成样例说明，误差经过反复反馈，最终可以表现为结构和纹理丢失。

::: {.callout-note collapse="true" title="去噪时间步与量化误差曲线"}
![Q-Diffusion 的逐步输出误差与 DDIM 激活范围。Li 等，预印本 v1 图 2、3 [[25]](#ref-25)](images/diffusion.png){#fig-nf-diffusion}
:::

**状态递推。** 世界模型还要考虑状态对扰动的放大。固定动作序列，令 $z_{t+1}=f_\theta(z_t,a_t)$，低精度路径为 $\hat z_{t+1}=f_\theta(\hat z_t,a_t)+\delta_t$。若在两条轨迹附近对状态满足 Lipschitz 条件，反复代入三角不等式得到

$$
\|e_{t+1}\|\le L\|e_t\|+\|\delta_t\|,\qquad
\|e_T\|\le L^T\|e_0\|+\sum_{t=0}^{T-1}L^{T-1-t}\|\delta_t\|.
$$

$L<1$ 时旧扰动衰减，$L>1$ 时上界允许放大。闭环策略若还根据预测改变动作，就要另计动作差异。工程验收应固定初态和动作测开环轨迹，再切回闭环测任务成功率。

### 计算效率与模型质量

沿用 5.1 的冷读模型，设输入、权重、输出的平均字节数为 $b_X,b_W,b_Y$，尺度已均摊进去，激活按预编码输入计。一次读入、一次写出时，

$$
F=2MKN,\quad D=KNb_W+M(Kb_X+Nb_Y),\quad
I=\frac FD,\quad P_{\rm roof}=\min(P_{\rm eff},I\,BW_{\rm eff}).
$$

令 $\rho=P_{\rm eff}/BW_{\rm eff}$，解 $I=\rho$ 得到从带宽受限转入计算受限的行数，

$$
M_*=\frac{\rho KNb_W}{2KN-\rho(Kb_X+Nb_Y)}.
$$

分母若不为正，行数再多也碰不到计算上限。分母为正时，压缩权重会减小分子，但提高峰值也会提高 $\rho$。以 50B 上投影为例，BF16 峰值 1 PFLOP/s、HBM 4 TB/s，分界约为 263 行。假设 NVFP4 两侧输入均为 0.5625 B，输出仍是 2 B，峰值提高到 4 PFLOP/s，分界反而升到约 340 行。

以下实验的时间只覆盖一次代表性前向投影。Training 显示未分片状态，并用 $M=BS$ 估算其前向；Prefill 使用相同行数；Decode 每条序列贡献一行。MoE 取路由均衡时单个活跃专家的近似行数 $\lceil M/16\rceil$，不含共享专家。DiT 固定为每样本 75,600 行的上投影。缓存曲线按裸位宽改变 KV，保留 Dense 固定状态。训练默认保留 BF16 工作权重，按需转换。状态页可比较直接替换、单方向和双方向常驻副本。N-gram 单列 BF16 表本身，未计该表的训练状态。

<iframe src="labs/lab.html?E" title="Roofline、状态与缓存、吞吐与收益" width="100%" height="500" style="border:0"></iframe>

Roofline 上两种颜色的散点分别对应 BF16 和当前配置，均按实际估计用时折算，包含 2 μs 发射开销。这里假设计算与搬运充分重叠，只有未融合、未隐藏的部分才另外计时，

$$
T_{\rm op}\approx\max\left(\frac F{P_{\rm eff}},\frac D{BW_{\rm eff}}\right)
 +T_{\rm scale}+T_{\rm cast}+T_{\rm layout}+T_{\rm launch}.
$$

默认低位额外开销取零。教学芯片的 BF16 和 W4A16 峰值设为 1 PFLOP/s，FP8 和 MXFP8 各为 2，MXFP4 和 NVFP4 各为 4。未配置原生路径的 MXFP6 和 MXINT 只估算容量，不给出速度。实验只取 HBM 和计算两项上限，暂不加入片上带宽、并行块尾波和容量导致的重读。比较同一组假设下的四个工作点，可以看到峰值倍数在哪些地方起作用。

| 前向工作点 | 行数 | BF16 用时 | NVFP4 用时 | 主要限制 |
|---|---:|---:|---:|---|
| Dense 训练投影或 Prefill | 4,096 | 1,548.19 μs | 388.55 μs | 计算 |
| Dense Decode | 1 | 96.39 μs | 28.56 μs | 权重读取 |
| MoE 单专家，4,096 个输入 token | 256 | 9.75 μs | 4.38 μs | 带宽与发射 |
| 视频 DiT 单轮 FFN 上投影 | 75,600 | 10.704 ms | 2.677 ms | 计算 |

单行时，权重容量比为 $16/4.5\approx3.56$，计入输入、输出和发射后，时间比降到 3.375。若未隐藏的格式转换再花 67.83 μs，收益就消失。单专家那一行只有约 5.37 μs 的余量。Grouped GEMM 可以合并发射，但还要看专家间行数不均、分组填充和尺度寻址。不能把单专家时间乘专家数当作并行执行时间。

最后把投影放回系统。若可替换的投影占原端到端时间的比例为 $f$，投影加速 $s$ 倍，额外串行开销占原时间的比例为 $c$，则

$$
S_{\rm end}=\frac{1}{(1-f)+f/s+c}.
$$

实验中的整网曲线取 $f=0.6,s=3.375,c=0.03$，整步只有约 1.65 倍。上下文变长后，KV 访问占比增加，$f$ 还会变化。对训练要分别计前向、两个梯度投影、优化器与通信；对视频要逐轮累加去噪时间，再加只执行一次的编码和解码。这个比例应从同一负载的时间线取得。

实际校验可以从同一个输入批次开始。固定权重、随机种子与生成策略，先记录每个算子输入的 amax、非有限值、归零比例和输出相对误差，再查训练损失、验证集困惑度、路由切换率或多步轨迹。性能侧先预热并同步设备，分别测打包、内核与整步延迟，检查指令类型、HBM 字节和峰值分配。若权重文件已经变小，硬件计数器却显示读取量上升，优先查中间副本和反量化位置。

## 总结与思考

开篇的 90 MiB 只装得下权重裸码。从数轴到矩阵乘，尺度决定哪些值能保留，累加与更新决定这些值能否在长归约和多步迭代中留下作用。从矩阵乘到整机，尺度又变成需要传送、寻址和同步的数据。选择精度时，先找出对误差最敏感的计算，再找出占用时间最多的路径，两者往往落在不同的张量上。

1. 若 FP4 峰值是 FP8 的两倍，哪些矩阵形状和尺度布局能让实测加速接近两倍？
2. 对 LLMSys-500B-A40，压缩专家权重和压缩 Router 分别能省多少字节？哪一项可能改变通信目的地？
3. 若缩小块能降低误差，为什么不让每个元素都带独立尺度？把尺度读取与解码算进去，答案会怎样变化？

::: {.callout-note collapse="true" title="配图来源与使用说明"}

原图用于分析具体实验和结构。NVIDIA 博客图 1、2、5，Transformer Engine 图 1、7，Colfax 图 1、5（源自 PTX 文档）及两篇 PyTorch 文章的图表均保留原标记。论文摘图保留图内坐标与图例，裁去页边和外置图注。组合图仅等比例排版，原号和作者见各图注。

- SmoothQuant [[4]](#ref-4) 与 TORQ [[13]](#ref-13) 的 arXiv 图源标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，此处分别与梯度图组排、按原顺序纵向组排。
- MQuant [[21]](#ref-21) 的 arXiv 图源标注 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，图 2 由 SVG 转为 PNG，保留署名、非商业及相同方式共享条件。
- SVDQuant [[20]](#ref-20) 与 Q-Diffusion [[25]](#ref-25) 的 arXiv 页面标注非独占分发许可。其余未明确开放转载的图片权利归对应权利人，未另取得独立转载授权。

交互中的 microGPT 为本地训练采集，其余数值为教学仿真或解析估计。
:::

## 参考与引用

1. []{#ref-1}**技术文章** Alvarez 等，[Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)，NVIDIA Technical Blog，2025
2. []{#ref-2}**论文** Micikevicius 等，[FP8 Formats for Deep Learning](https://arxiv.org/pdf/2209.05433)，arXiv:2209.05433，2022
3. []{#ref-3}**规范** Open Compute Project，[OCP MicroXcaling (MX) Specification](https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/)，Version 1.1，2026
4. []{#ref-4}**论文** Xiao 等，[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/pdf/2211.10438)，ICML，2023
5. []{#ref-5}**论文** Micikevicius 等，[Mixed Precision Training](https://arxiv.org/pdf/1710.03740)，ICLR，2018
6. []{#ref-6}**技术文章** Karpathy，[microgpt](https://karpathy.github.io/2026/02/12/microgpt/)，2026
7. []{#ref-7}**技术文档** PyTorch，[Numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)，main
8. []{#ref-8}**技术文档** NVIDIA，[Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)，Transformer Engine 2.21.0
9. []{#ref-9}**技术文档** NVIDIA，[Introduction](https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html)，Transformer Engine 3.1.0-dev.0
10. []{#ref-10}**技术文章** Wright 等，[Accelerating 2K scale pre-training up to 1.28x with TorchAO, MXFP8 and TorchTitan on Crusoe B200 Cluster](https://pytorch.org/blog/accelerating-2k-scale-pre-training-up-to-1-28x-with-torchao-mxfp8-and-torchtitan-on-crusoe-b200-cluster/)，PyTorch，2025
11. []{#ref-11}**论文** Han 等，[BBAL: A Bidirectional Block Floating Point-Based Quantisation Accelerator for Large Language Models](https://arxiv.org/pdf/2504.15721)，DAC，2025
12. []{#ref-12}**论文** Wang 等，[Pushing the Limits of BFP on Narrow Precision LLM Inference](https://arxiv.org/pdf/2502.00026)，AAAI，2025
13. []{#ref-13}**预印本** Xu 等，[TORQ: Two-Level Orthogonal Rotation for MXFP4 Quantization](https://arxiv.org/html/2605.19561v1)，arXiv:2605.19561v1，2026
14. []{#ref-14}**技术文章** Colfax Research，[CUTLASS Tutorial: Hardware-supported Block-scaling with NVIDIA Blackwell GPUs](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/)，2026
15. []{#ref-15}**技术文章** Shankar 等，[Low Precision Flash Attention 4: End-to-End Block-Scaled Attention for Blackwell](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/)，PyTorch，2026
16. []{#ref-16}**论文** Dettmers 等，[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/pdf/2305.14314)，NeurIPS，2023
17. []{#ref-17}**论文** Lin 等，[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)，MLSys，2024
18. []{#ref-18}**论文** Frantar 等，[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)，ICLR，2023
19. []{#ref-19}**论文** Zhao 等，[BWLA: Breaking the Barrier of W1AX Post-Training Quantization for LLMs](https://arxiv.org/abs/2605.00422)，ACL，2026
20. []{#ref-20}**论文** Li 等，[SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models](https://arxiv.org/html/2411.05007v1)，arXiv:2411.05007v1，2024
21. []{#ref-21}**论文** Yu 等，[MQuant: Unleashing the Inference Potential of Multimodal Large Language Models via Full Static Quantization](https://arxiv.org/html/2502.00425v1)，ACM MM，2025
22. []{#ref-22}**论文** Wang 等，[QuEST: Low-bit Diffusion Model Quantization via Efficient Selective Finetuning](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_QuEST_Low-bit_Diffusion_Model_Quantization_via_Efficient_Selective_Finetuning_ICCV_2025_paper.pdf)，ICCV，2025
23. []{#ref-23}**预印本** Cheng 等，[A Dataflow Compiler for Efficient LLM Inference using Custom Microscaling Formats](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2024_2025/papers/DFCom_ARXIV_2023.pdf)，arXiv:2307.15517v2，2024
24. []{#ref-24}**技术文档** 后摩智能，[使用流程](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/jcrjksrm/latest/quickstart_guide/workflow/index.html)，基础软件快速入门 1.6.0
25. []{#ref-25}**论文** Li 等，[Q-Diffusion: Quantizing Diffusion Models](https://arxiv.org/html/2302.04304v1)，ICCV，2023
