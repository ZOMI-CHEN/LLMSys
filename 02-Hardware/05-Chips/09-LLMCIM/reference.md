<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.9 大模型存算芯片架构

**大纲范围**　异构计算：NPU+CIM+PIM、HBM-PIM、DRAM-PIM、3D NAND-CIM；权重驻留、KV Cache、MoE 专家映射、Prefill/Decode 数据流；软硬件协同与设计空间探索；H2-LLM、AccelCIM、DIAMoND；参考模型的算力、容量、带宽与能效分析



## 计算位置与系统接口

### 一次投影需要搬多少数据

以 [LLMSys-50B](../01-ChipWorkloads/section.qmd) 的 FFN 上投影为例。单请求 Decode 每步只送来一行输入，同一层的权重到下一步才会再次用到。

把共用权重的输入排成 $M$ 行。每行可以来自一个请求，也可以是 Prefill 的一个 token。上投影的工作量和矩阵形状为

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

![一次单行 BF16 上投影的接口流量。虚线是主机与存储侧的分界，橙色粗箭头是整块权重的读取](images/projection.png){.lightbox #fig-nm-projection}

[]{#从计算中心到存储中心}@fig-nm-projection 的两个面板都把主机放在左边、存储放在右边。只数穿过竖虚线的字节。常规计算在主机执行，先读入 12 KiB 的输入和 360 MiB 的权重，再写回 60 KiB 的结果。换成存储侧执行，主机发出 12 KiB 的输入，收到 60 KiB 的结果。这里从权重已就位算起，首次装载的代价将在驻留实验中单独计入。

这样，一次调用的外部流量从 **360 MiB + 72 KiB 降到 72 KiB**。权重本身是输入输出之和的 5120 倍，两条路径的总流量之比为 $5121:1$。无论在哪里算，仍要完成 $6144\times30720=188743680$ 次乘加。

按教学芯片的 1 PFLOP/s 峰值，乘加只需 $0.3775\ \mu\mathrm{s}$。按 4 TB/s 外部带宽，仅读取权重就需 $94.37\ \mu\mathrm{s}$。

传输时间取决于实际带宽，局部读取、乘加和归约也要计时。搬运还有能量代价，Horowitz [[1]](#ref-1) 估算同样读 64 bit，片外 DRAM 的访问能耗远高于小型片上缓存。

### 从主机到存储体

UPMEM [[2]](#ref-2) 把可编程的 DPU（DRAM Processing Unit）放在 DRAM 数据旁。主机先决定哪段数据分给哪个 DPU，向设备装入程序和初始数据，然后启动执行。若下一轮仍由同一个 DPU 处理这段数据，就可以让数据继续留在本地。

![UPMEM 的主机、内存模组与单芯片内部结构，Gómez-Luna 等，Fig. 1 [[2]](#ref-2)](images/upmem.png){.lightbox #fig-nm-upmem}

@fig-nm-upmem 右边每个 DPU 都有自己的 64 MB 主存储体（MRAM）、64 KB 工作存储器（WRAM）和 24 KB 指令存储器（IRAM）。程序通过 DMA 把一段数据从 MRAM 调入 WRAM，再由流水线执行指令。各 DPU 可并行工作，跨 DPU 交换由主机协调。

DRAM 激活一行时，存储电容与位线共享电荷，感测放大器辨认并恢复微小的电压差，整行数据暂存在行缓冲中。普通读命令再选出其中一部分，通过共享通路送往接口。多个 Bank 各自打开一行时，内部同时可用的数据可能远多于外部接口一次能送走的数据。

![Samsung 的 HBM 与 HBM-PIM，左下放大 Bank 和 PCU [[3]](#ref-3)](images/samsung.jpg){.lightbox #fig-nm-samsung width=88%}

顺着 @fig-nm-samsung 的虚线看，权重从激活行的行缓冲送到附近的可编程计算单元（PCU）。这款 HBM2 原型 [[4]](#ref-4) 用 16 路 SIMD 并行做半精度运算。主机可以向多个计算单元分发相同输入，各单元用本地权重更新不同的部分和。

以 Samsung 公开模拟器 [[5]](#ref-5) 的一条 MAC 为例，控制寄存器文件 CRF 保存指令，局部通用寄存器提供输入，Bank 提供权重，累加结果可留在 GRF_B。后续指令继续更新它，最后把结果写回 Bank 供主机读取。若分片沿 $K$ 展开，主机或下一级还要把同一输出的部分和加起来。

### 广播输入与归约部分和

以两个 DPU 为例。沿输出维 $N$ 分列，$W=[W_1,W_2]$，两个 DPU 各自算 $Y_i=XW_i$，结果按列拼回 $Y=[Y_1,Y_2]$。沿归约维 $K$ 分行，输入也跟着拆开，两个 DPU 都要产生全部输出通道的部分和。

$$
\begin{gathered}
X=[X_1,X_2],\quad W=\begin{bmatrix}W_1\\ W_2\end{bmatrix},\\
Y=X_1W_1+X_2W_2 .
\end{gathered}
$$

![绿色为各处理单元持有的权重区域。按列切分后拼接，按行切分后逐元素相加](images/split.png){.lightbox #fig-nm-split}

将 @fig-nm-split 扩展到 $P$ 个处理单元，不计传输协议，左图所有接收端合计收到 $P D_X$，右图只收到 $D_X$。代价出现在紫色区域。右图若把每份部分和都交回主机，按每元素 $s$ 字节计，主机要收 $PMNs$ 字节。输出较宽时，宁可多发几份窄输入，也可能比收回多份宽结果更划算。

广播同一输入和分别装入权重，在总线上能达到的带宽不同。

![UPMEM 主机传输实测，左图改变传输大小，右图改变同一 Rank 中的 DPU 数量，Gómez-Luna 等，Fig. 10 [[2]](#ref-2)](images/bandwidth.png){.lightbox #fig-nm-bandwidth}

@fig-nm-bandwidth 左图中，小块传输的持续带宽随长度增长。右图每个 DPU 传输 32 MB，64 个 DPU 并行时，主机下发不同数据约为 6.68 GB/s，回收约为 4.74 GB/s。红色三角形代表广播，同一缓冲区被多次使用，主机缓存局部性更好，有效带宽达到 16.88 GB/s。若拿这个数去估计不同权重分片的装入时间，就会低估开销。

### 三维近存与 SRAM 存内计算

要让许多 Bank 同时做乘加，需要给每个 Bank 配置运算电路。DRAM 工艺适合密集排列存储单元，复杂逻辑可以单独制造，再通过混合键合贴在存储层下面。H²-LLM [[6]](#ref-6) 就采用这种上下两层的结构。

![普通内存通道和混合键合近存通道，Li 等，Fig. 5 [[6]](#ref-6)](images/hb-chip.png){.lightbox #fig-nm-hb-chip}

在 @fig-nm-hb-chip 中，上层是 DRAM，下层是逻辑电路。每个 Bank 都有一条垂直通路，经本地控制器连到下方的乘加单元。这样，许多 Bank 可以同时把各自的权重送到对应的乘加单元。外部访存和近存运算仍会用到同一行缓冲，因此同一通道一次只选一种工作模式。

各单元要算不同的输出列，却需要同一份输入。通道先把散布在各 Bank 的输入片段拼到共享缓冲里，再分发给各个单元。每个单元从本地 Bank 读权重，算完自己的列就写回。主机最后按列拼接结果。

Bank 旁的 PCU 仍要读到一串完整的权重位。再走近一步，可以利用存储单元里的状态控制一条读出支路。输入决定这条支路何时接通，权重决定接通后有没有贡献。这样，离开单元的信号已经包含两个操作数的信息。

![后摩智能官网的 SRAM CIM 与 3D CIM 概念图，原图并列 [[7]](#ref-7)](images/houmo.png){.lightbox #fig-nm-houmo width=76%}

@fig-nm-houmo 左侧把计算放在 SRAM 阵列里，右侧又加了一层堆叠关系。上层存储可以向下提供下一块权重，底层 SRAM 对已经装入的权重反复计算。若每来一行输入就换一次权重，垂直传输和阵列写入仍然会限制吞吐。

### 跨阵列的广播与归约

恢复位权以后，还可能只算完了点积的一段。LLMSys-50B 上投影的一个输出要沿 $K$ 加足 6144 项。如果每块阵列只有 256 行，每列就只能先交出 256 项的部分和。用 $256\times256$ 个权重为一个逻辑块，整层要分成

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

2880 是逻辑块数。若每个 4 bit 权重用四个一位单元表示，完全展开需四倍单元，差分编码再翻倍。复用较少阵列则需重新写入。BF16 运算还要处理指数对齐与舍入。

## 系统能效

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

## 大模型中的存算选择

当一行输入独占一份权重时，把计算移到存储侧可以省去一次大块读取。当许多行共用这份权重时，主机也只需读一次，就能让更快的矩阵单元连续工作。两条路径在多少行时会一样快？

### 权重驻留与单次调用的复用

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

### 专家、图像与视频的局部行数

同一层内，不同投影收到的行数也可能不同。LLMSys-50B 每四层中有三层 GDN 和一层 gated GQA。以下选出其中的 gated GQA 层，保留两条残差路径和 FFN 的门控分支，省略 head 内部的归一化与位置编码。

![一层 gated GQA 的计算依赖，以及同一批输入进入 Dense FFN、路由专家和共享专家后的行数](images/block.png){.lightbox #fig-nm-block}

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

归约从 0.50 增至 0.55 微秒，加速比从 1.0053 降到 0.9995。整层还要等最晚返回的专家。

**视觉编码器 ViT** 将 $224\times224$ 图像切成 $16\times16$ 的 patch。忽略额外 token，一幅图就有 196 行可以共享投影权重。

**视频生成 DiT** 若合并 8 个时间位置，投影一次就有 $8\times196=1568$ 行。去噪步骤之间有数据依赖，重复使用权重增大的是 $R$，不能把步数乘进 $M$。

**流式语音和世界模型** 往往要等下一段音频或下一次观测才能更新状态。为了凑齐一批而延迟处理，会把等待时间加到响应延迟里。若历史状态已经驻留在设备上，可以先估算一次更新要读写多少状态，再决定是否把更新运算放到存储侧。

### 算子切分与接口流量

@fig-nm-block 上半部蓝色投影读取固定权重，绿色 Attention 还要访问随请求变化的 KV Cache。顺着两条 FFN 分支写下 SwiGLU，令 $U=XW_u$、$G=XW_g$，则

$$
Y_{\rm FFN}=(\operatorname{SiLU}(G)\odot U)W_d .
$$

假设输入和最终输出都在主机，每个迁移的算子所需权重已经就位。切换下图，绿色表示存储侧，蓝色表示主机，橙线只统计跨接口的 BF16 激活。

<iframe src="labs/diagram.html?fusion" title="SwiGLU 的三种迁移范围与跨接口激活量" width="100%" height="410" style="border:0"></iframe>

只迁移 Up，发 12 KiB、收 60 KiB。把 Gate 一起迁走，两支共用一份输入，若 SiLU 和逐元素乘法仍在主机，就得收两份 60 KiB，合计反而升到 132 KiB。迁移完整 FFN 时，两份宽向量都在本地消耗，只需 12 KiB 进、12 KiB 出。这要求存储侧也能执行激活、逐元素乘法和 Down，并为两支的汇合保留缓冲。

![从解码块的两类矩阵操作到异构执行时间线，Heo 等，NeuPIMs Fig. 1 [[8]](#ref-8)](images/neupims.png){.lightbox #fig-nm-neupims}

@fig-nm-neupims 的 a 图把同一层拆成两类操作。不同请求可以合用 QKV 和 FFN 权重，各自的查询却要读取不同的历史键。合批提高了投影的复用率，也带来更多独立的历史数据读取。沿右侧时间线看，即使为两类工作各配一个引擎，前后依赖也会留下空白。

NeuPIMs 在模拟器中让 NPU 做矩阵乘、PIM 做注意力计算。注意力要等本批查询就绪，却可以和另一子批的投影交错。为减少争用，设计还给常规访存和 PIM 操作配了分开的行缓冲。

选取算子时，先标出 $M$ 与 $R$，再数清接口上省去的权重和新增的输入副本、部分和与输出。按依赖检查哪些时间能重叠，最后在相同精度和任务质量下测量整条路径。

## 参考与引用

1. []{#ref-1}**会议报告** Mark Horowitz，[Computing’s Energy Problem: (and what we can do about it)](https://osmarks.net/assets/misc/2014-horowitz-2.pdf)，ISSCC 2014，1.1
2. []{#ref-2}**论文** Juan Gómez-Luna 等，[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814v7)，2022，arXiv:2105.03814v7
3. []{#ref-3}**技术文章** Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)
4. []{#ref-4}**会议论文** Young-Cheon Kwon 等，[A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021，25.4
5. []{#ref-5}**模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)，PIM Block 与 PIM ISA
6. []{#ref-6}**会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025
7. []{#ref-7}**技术资料** 后摩智能，[核心技术](https://www.houmoai.com/Technology.html)
8. []{#ref-8}**会议论文** Guseul Heo 等，[NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing](https://arxiv.org/abs/2403.00579v3)，ASPLOS 2024，arXiv:2403.00579v3
