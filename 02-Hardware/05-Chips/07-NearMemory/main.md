<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.7 存算一体计算原理

::: {.source-credit}
By ZOMI
:::

## 从冯·诺依曼架构到存算一体 {#从存储墙到存算一体}

同一个点积 $y=\sum_i x_iw_i$，可以把权重读出来，送到乘法器，也可以把输入送到保存权重的地方。两条路径算的是同一个数。沿着数据线看，最先离开存储阵列的是一串权重、几个乘积，还是已经加过的部分和？

### 权重在哪里参与乘法

假设权重已经写入存储器。做一次乘法，权重还要走多远？

![左：冯·诺依曼计算机从主存取出权重，在 CPU 内做乘加。右：存内阵列接收输入，在保存权重的单元上形成乘积，沿列累加](images/LLMSys-5.7-architecture.png){#fig-nm-architecture .lightbox}

@fig-nm-architecture 左侧是经典的冯·诺依曼计算机。输入设备把数据送入主存，主存同时保存程序和数据。执行一条乘加指令时，CPU 的控制器先从主存取指并译码，再安排读取操作数。沿橙色箭头，输入 $X$ 和权重 $W$ 进入 CPU，由运算器相乘并累加。结果 $Y$ 沿紫色箭头写回主存，供后续指令或输出设备读取。

右侧把相同的乘法放进存储阵列。每个小格保存一个权重 $w_{ij}$，第 $i$ 行的驱动器把同一个输入 $x_i$ 送到这一行的各列。权重状态决定本格贡献多少，沿第 $j$ 列合并各行贡献，就得到 $y_j$。整个过程中，改变的是输入和列端的累加值，权重可以留在原来的小格里，等下一组输入。\n\n下排产品按乘加的位置对照。EPYC 的浮点执行单元 [[1]](#ref-1)、H100 的 Tensor Core [[2]](#ref-2) [[3]](#ref-3)、TPU v1 的脉动阵列 [[4]](#ref-4) 和昇腾的 Cube [[5]](#ref-5) 各用不同的方式取数，都要先把权重送进计算单元。Hexagon 的共享缓冲 [[6]](#ref-6) 和 M1 的统一内存 [[7]](#ref-7) [[8]](#ref-8) [[9]](#ref-9) 也属于这条路径。右下的后摩漫界和 Corsair 采用存内计算。Samsung HBM-PIM 则介于两种路径之间。权重留在存储芯片上，仍需从 Bank 的行缓冲读到旁边的乘加单元。[后摩产品资料](https://www.houmoai.com/55/ProductType.html) · [Corsair 产品说明](https://www.d-matrix.ai/wp-content/uploads/2024/11/d-Matrix-Corsair-Product-Brief-FINAL.pdf)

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

传输时间取决于实际带宽，局部读取、乘加和归约也要计时。搬运还有能量代价，Horowitz [[10]](#ref-10) 估算同样读 64 bit，片外 DRAM 的访问能耗远高于小型片上缓存。

## 近存与存内的数据通路

把运算移近权重后，输入从哪里到达，每份局部结果又由谁接收？一个 Bank 可以就地读取权重，多个 Bank 要一起完成投影，还得协调输入分发和结果回传。

### 从主机到存储体

UPMEM [[11]](#ref-11) 把可编程的 DPU（DRAM Processing Unit）放在 DRAM 数据旁。主机先决定哪段数据分给哪个 DPU，向设备装入程序和初始数据，然后启动执行。若下一轮仍由同一个 DPU 处理这段数据，就可以让数据继续留在本地。

![UPMEM 的主机、内存模组与单芯片内部结构，Gómez-Luna 等，Fig. 1 [[11]](#ref-11)](images/upmem.png){.lightbox #fig-nm-upmem}

@fig-nm-upmem 右边每个 DPU 都有自己的 64 MB 主存储体（MRAM）、64 KB 工作存储器（WRAM）和 24 KB 指令存储器（IRAM）。程序通过 DMA 把一段数据从 MRAM 调入 WRAM，再由流水线执行指令。各 DPU 可并行工作，跨 DPU 交换由主机协调。

DRAM 激活一行时，存储电容与位线共享电荷，感测放大器辨认并恢复微小的电压差，整行数据暂存在行缓冲中。普通读命令再选出其中一部分，通过共享通路送往接口。多个 Bank 各自打开一行时，内部同时可用的数据可能远多于外部接口一次能送走的数据。

![Samsung 的 HBM 与 HBM-PIM，左下放大 Bank 和 PCU [[12]](#ref-12)](images/samsung.jpg){.lightbox #fig-nm-samsung width=88%}

顺着 @fig-nm-samsung 的虚线看，权重从激活行的行缓冲送到附近的可编程计算单元（PCU）。这款 HBM2 原型 [[13]](#ref-13) 用 16 路 SIMD 并行做半精度运算。主机可以向多个计算单元分发相同输入，各单元用本地权重更新不同的部分和。

以 Samsung 公开模拟器 [[14]](#ref-14) 的一条 MAC 为例，控制寄存器文件 CRF 保存指令，局部通用寄存器提供输入，Bank 提供权重，累加结果可留在 GRF_B。后续指令继续更新它，最后把结果写回 Bank 供主机读取。若分片沿 $K$ 展开，主机或下一级还要把同一输出的部分和加起来。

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

![UPMEM 主机传输实测，左图改变传输大小，右图改变同一 Rank 中的 DPU 数量，Gómez-Luna 等，Fig. 10 [[11]](#ref-11)](images/bandwidth.png){.lightbox #fig-nm-bandwidth}

@fig-nm-bandwidth 左图中，小块传输的持续带宽随长度增长。右图每个 DPU 传输 32 MB，64 个 DPU 并行时，主机下发不同数据约为 6.68 GB/s，回收约为 4.74 GB/s。红色三角形代表广播，同一缓冲区被多次使用，主机缓存局部性更好，有效带宽达到 16.88 GB/s。若拿这个数去估计不同权重分片的装入时间，就会低估开销。

### 三维近存与 SRAM 存内计算

要让许多 Bank 同时做乘加，需要给每个 Bank 配置运算电路。DRAM 工艺适合密集排列存储单元，复杂逻辑可以单独制造，再通过混合键合贴在存储层下面。H²-LLM [[15]](#ref-15) 就采用这种上下两层的结构。

![普通内存通道和混合键合近存通道，Li 等，Fig. 5 [[15]](#ref-15)](images/hb-chip.png){.lightbox #fig-nm-hb-chip}

在 @fig-nm-hb-chip 中，上层是 DRAM，下层是逻辑电路。每个 Bank 都有一条垂直通路，经本地控制器连到下方的乘加单元。这样，许多 Bank 可以同时把各自的权重送到对应的乘加单元。外部访存和近存运算仍会用到同一行缓冲，因此同一通道一次只选一种工作模式。

各单元要算不同的输出列，却需要同一份输入。通道先把散布在各 Bank 的输入片段拼到共享缓冲里，再分发给各个单元。每个单元从本地 Bank 读权重，算完自己的列就写回。主机最后按列拼接结果。

Bank 旁的 PCU 仍要读到一串完整的权重位。再走近一步，可以利用存储单元里的状态控制一条读出支路。输入决定这条支路何时接通，权重决定接通后有没有贡献。这样，离开单元的信号已经包含两个操作数的信息。

![后摩智能官网的 SRAM CIM 与 3D CIM 概念图，原图并列 [[16]](#ref-16)](images/houmo.png){.lightbox #fig-nm-houmo width=76%}

@fig-nm-houmo 左侧把计算放在 SRAM 阵列里，右侧又加了一层堆叠关系。上层存储可以向下提供下一块权重，底层 SRAM 对已经装入的权重反复计算。若每来一行输入就换一次权重，垂直传输和阵列写入仍然会限制吞吐。

## 存储阵列的计算原理

把一个点积分解成单元上的乘法和列方向的求和，就能看出存储器天然提供了哪些条件。每个单元已经保存一个操作数，一条行线可以把另一个操作数送到许多列，同一列上又有一条共享的读出路径。最难的一步是让共享路径上的信号保留足够多的信息。

### 从一列权重到一个点积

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

依次只选一行，输出应还原该权重行。再同时选择两行，就能检查读出能否区分一份贡献和两份贡献。

普通 SRAM 读端口只需辨认一位。若等多条支路把位线完全放电再读，就只知道至少有一路导通。要区分 1 和 2，可以先逐个判决乘积，也可以在电荷变化尚可分辨时测量它们的和。

### 数字存算与位权恢复

以增加了独立读支路的单元为例，让一只晶体管受 $Q$ 控制，另一只串联晶体管受输入 $x_i$ 控制。先把读位线预充到高电平。输入为 0，支路截止，无论存什么都不放电。输入为 1，只有 $Q=1$ 的单元能放电。把检测到放电解释为逻辑 1，就得到一位乘积。

$$
p_{ij}=x_i\land w_{ij},\qquad y_j=\sum_{i=1}^{K}p_{ij}.
$$

读位线放电后可以反相恢复为逻辑 1。普通 6T SRAM 的多行共读可能引起读扰，实际宏需隔离、分组或做局部运算。

一组 SRAM 单元可以共用一个局部计算单元（LCC）。字线选中本拍的权重后，只需通过短位线把它送到本组的乘法电路。以一款 6T SRAM 宏 [[18]](#ref-18) 为例，LCC 完成局部乘法，权重逐位参与计算，以拉开相邻读数的间距。读出时还要靠感测放大器分辨位线电压。要判断一列怎样求和，就要追踪这些信号何时被判成独立的数字位。

二值网络还常把位 $b$ 解释成 $2b-1$。此时两位相同，乘积为 $+1$，两位不同，乘积为 $-1$。设相同的位置有 $c$ 个，则点积为 $c-(K-c)$。令 $W_{:j}$ 表示第 $j$ 列的编码位，得到

$$
y_j=2\operatorname{Popcount}\bigl(\operatorname{XNOR}(X,W_{:j})\bigr)-K .
$$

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

第一拍，低位 $[1,0]$ 与两组权重相与，计数为 1 和 0，累加器从 0 更新到 1。第二拍换成 $[1,1]$，计数为 2 和 1，局部和为 $2+2\times1=4$。恢复输入高位的位权后，寄存器更新为 $1+(4\ll1)=9$。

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

例如第二片权重乘出的 3 按 12 加入 $H_t$。若来自第二对输入位，它最终贡献 48。8 位输入分四拍送完，首个结果还要等加法树的流水级。

### 模拟存算中的电流与电荷

![同一列的数字计数、电流与电荷。三条路径均按一个有效乘积归一化，SRAM 路径参见 Houshmand 等 Fig. 3 [[19]](#ref-19)](images/domains.png){.lightbox #fig-nm-domains}

@fig-nm-domains 中栏仍算前面那一列。第三、四行各开一条支路，每条产生 $I_0$，读出 $2I_0$ 就代表 2。电阻交叉阵列与 SRAM 都能产生这种列电流，但决定每条支路电流的物理量不同。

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

两路大电流可能只相差一点。分别量化要求两路都保留这一差值，先求差再转换则更依赖两侧匹配。

**SRAM 电流域。** 权重位控制晶体管是否导通。令各有效支路在短时间窗 $T$ 内近似提供 $I_0$，则位线移走的电荷为 $\sum_i\int_0^T I_i(t)\,\mathrm dt$。第二列有两条支路，贡献约 $2I_0T$。位线一旦放到底，延长时间就不能再分辨支路数。

**SRAM 电荷域。** 看 @fig-nm-domains 右栏，每个有效乘积先在局部电容上留下电荷变化 $q$。读出时才把电容接到共同节点。假设 $L$ 个相同电容 $C$ 从同一参考电压开始，寄生电容为 $C_p$，总电容 $C_{\rm tot}=LC+C_p$，则

$$
|\Delta V_j|=\frac{\sum_i Q_i}{LC+C_p}
             =\frac{q}{LC+C_p}\sum_i p_{ij}.
$$

例如 $L=4$、$C=10\ \mathrm{fF}$、$C_p=10\ \mathrm{fF}$、$q=1\ \mathrm{fC}$，一个计数只差 20 mV。第二列测到 40 mV，除以 20 mV 仍得 2。再接入四只相同电容，即使没有新增有效乘积，读数也会降到约 22.2 mV。读出尺度必须跟着总电容变。

**输入怎样送进去？** 可以用数模转换器改变电压幅度，也可以固定电压 $V_0$，把脉宽设成 $t_i=\tau |x_i|$。后者在积分节点上得到 $Q_j=V_0\sum_i t_iG_{ij}$，再用极性或分相读出处理符号。位串行方案每轮只送一位，最后按位权合并。幅度精度、计时分辨率和执行轮数由此可以互相交换。

![HERMES 核心内的 PCM 阵列、双侧转换与局部数字处理，Le Gallo 等，Fig. 1c [[20]](#ref-20)](images/pcm-col.png){.lightbox #fig-nm-pcm-col width=52%}

从 @fig-nm-pcm-col 的 ③ 出发，输入调制器把数值大小编码为脉冲宽度（PWM）。① 中 PCM 的电导决定脉冲持续期间流过的电流，同列电流汇合。④ 处分别得到正、负两路无符号 12 bit 转换结果。两路经一条 24 bit 总线送入 ⑤ 的 LDPU 寄存器，保留两份读数，方便分别校正增益和偏移。LDPU 通过 FP16 乘加完成校正与合并，按输出尺度量化到 INT8。两路各有误差，拼接后的总线宽度不能当成一次转换的有效精度。

![单相与四相 PWM 的连接和时序，Le Gallo 等，Extended Data Fig. 4 [[20]](#ref-20)](images/pcm-timing.png){.lightbox #fig-nm-pcm-timing}

@fig-nm-pcm-timing 的 a 图标出 PP、PN、NP、NN 四种极性组合。b 图在一个调制窗内同时施加正负输入。c 图把组合分开，四个窗依次测量，再按同号相加、异号相减恢复结果。分相便于隔离不同极性的误差，光是调制阶段就由 $T_{\rm PWM}$ 延长到 $4T_{\rm PWM}$。

### 数模混合与跨拍累加

在一个 8 位乘 8 位的点积里，$c_{00}$ 多计一个 1，结果只差 1。若 $c_{66}$ 多计一个 1，结果会差 $2^{12}=4096$。能否让那些误差代价大的部分积走数字路径，另一些在模拟域合并，从而少用一些加法器？

一种做法是让两套电路分担同一次乘法。下面这款 22 nm、64 kB 的 SRAM 存算宏 [[21]](#ref-21) 把部分积划成两组，一组送入数字加法树，另一组用电荷累加。先看它如何分配同一次乘法的各个位，再看一列装不下整个点积时怎样接着算。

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

实际读出可以一次合并一组加权和。误差大小取决于位权、各格出错的频率和误差叠加方向。

![长点积的四个输入位组合与周期内累加，Guo 等，Fig. 5 [[21]](#ref-21)](images/hy-time.png){.lightbox #fig-nm-hy-time}

@fig-nm-hy-time 以 $128\times3\times3=1152$ 项卷积为例。一拍同时处理输入位 $m$ 和 $m+4$，先后换九组权重才覆盖 1152 项。一个周期组结束时，数字侧保存累加和，模拟侧只做一次最终精细转换。对 $m=0,1,2,3$ 重复，仍需 36 拍，但精细转换和相应的部分和保存从 36 轮减到 4 轮。换权重时还得避免预充电引起额外翻转。

数字侧用近似压缩器减少待加的位数，少数组合会产生计数误差。模拟侧还面临另一种误差。如果每拍都舍入，小于半个步长的贡献可能被反复抹掉。模拟存储量化器把充满的份数交给粗计数器，偶、奇电容交替充电，余量留给下一拍。

![模拟存储、逐次逼近与复位，Guo 等，Fig. 11 [[21]](#ref-21)](images/hy-sar.png){.lightbox #fig-nm-hy-sar}

沿 @fig-nm-hy-sar 从左向右读。模拟存储阶段结束时，6 位逐次逼近型 ADC 将剩余电荷转换为细码 $Q_f$。每个粗单位值 32 个细单位，粗计数高五位为 12，最低位为 0。拼回完整计数后得到

$$
\begin{aligned}
Q_c &= 2\times12+0=24,\\
P &= 32Q_c+Q_f\\
  &= 12\times2\times32+13=781 .
\end{aligned}
$$

结果锁存后，Reset 阶段清空三只电容、计数器与 SAR 状态。多周期累加省去了中间几次精细转换，代价是必须控制保持期间的漏电、切换注入和粗计数阈值误差。若少记一次触发，差的就是整整 32 个细单位。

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

## 存储介质、精度与能效

给存储阵列配上计算和读出电路，会同时改变有效容量、精度和能效。要分别算清芯片能装下多少权重，一列能区分多少种结果，以及最终每焦耳完成多少有效计算。

### 存储状态与有效容量

要让权重驻留，首先得放得下它。固定芯片面积后，多加一组乘法器或读出电路，就可能少放一块权重。

![五种存储结构的功能示意。由上到下分别为单元、保存的状态、读取信号与一种计算用法](images/cells.png){.lightbox #fig-nm-cells}

@fig-nm-cells 中 T 表示访问晶体管，INV 表示反相器。前两列用电路状态或电容上的电荷记住一位，后面三列即使断电也能保留信息。沿每一列往下看，读出的信号决定了哪一步可以顺便完成计算。

6T SRAM 用反馈维持逻辑状态，可以增加读支路或局部逻辑，代价是每位占用更多面积。1T1C DRAM 的电荷与位线共享，感测后还需恢复和定期刷新，Bank 附近的计算单元可以利用行缓冲供数。RRAM、PCM 用电导保存权重，导电支路可以参与列累加，多级电导则要写后校验并容忍漂移。NeuRRAM 通过可配置读出电路支持多个计算方向 [[22]](#ref-22)。3D NAND 用阈值电压区间编码，读电流受整条串的选通影响，NASiC 进一步用匹配信号选中参与计算的专家 [[23]](#ref-23)。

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

### 转换次数与读出误差

设一列有 256 个一位乘积，若要完整区分 0 到 256，共需要 257 个码。一个理想 8 bit 模数转换器（ADC）只有 256 个码。即使先忽略噪声，也得提高到至少 9 bit、减少同时选通的行数，或接受某些计数共用一个码。若每次只读 64 行，7 bit 就能容纳一组计数，但同一列要转换四次，再做数字累加。

![从预充、乘加和符号判决到二分搜索，Wang 等，Fig. 3 [[24]](#ref-24)](images/sram-adc.png){.lightbox #fig-nm-sram-adc width=84%}

在 @fig-nm-sram-adc 的列电路中，乘加留下的电压差会一直保留到转换阶段 [[24]](#ref-24)。左上两条波形从相同预充电位开始。乘加（MAC）阶段把输入幅度编码为脉宽，权重低三位控制放电量，符号决定放电侧。第一次比较得到符号。转换（ADC）阶段对电位较高的一侧施加试探放电，重新比较，根据差分极性选择下一侧。若放电后电位次序反转，下一拍就换边。试探量从高位到低位逐次减半，比较结果依次锁存。

用 $\Delta W$ 表示有效权重相对目标值的偏差，$n$ 表示折算到输出端的读出噪声。对一块阵列，先用一个包含饱和和舍入的函数 $Q_{\mathrm{ADC}}$ 表示转换过程，

$$
\begin{aligned}
\widehat Y&=Q_{\mathrm{ADC}}\!\left(X(W+\Delta W)+n\right),\\
\epsilon&=\frac{\|\widehat Y-Y\|_2}{\|Y\|_2}.
\end{aligned}
$$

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

单个宏的测试值也取决于输入。在一款采用 4 bit 输入、4 bit 权重、9 bit 读出的 SRAM 宏中，改变输入稀疏度，实测能效就在 95.6～137.5 TOPS/W 之间变化 [[24]](#ref-24)。推算整层能效时，还要加上宏外传输和其余算子的能耗。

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

![从解码块的两类矩阵操作到异构执行时间线，Heo 等，NeuPIMs Fig. 1 [[25]](#ref-25)](images/neupims.png){.lightbox #fig-nm-neupims}

@fig-nm-neupims 的 a 图把同一层拆成两类操作。不同请求可以合用 QKV 和 FFN 权重，各自的查询却要读取不同的历史键。合批提高了投影的复用率，也带来更多独立的历史数据读取。沿右侧时间线看，即使为两类工作各配一个引擎，前后依赖也会留下空白。

NeuPIMs 在模拟器中让 NPU 做矩阵乘、PIM 做注意力计算。注意力要等本批查询就绪，却可以和另一子批的投影交错。为减少争用，设计还给常规访存和 PIM 操作配了分开的行缓冲。

选取算子时，先标出 $M$ 与 $R$，再数清接口上省去的权重和新增的输入副本、部分和与输出。按依赖检查哪些时间能重叠，最后在相同精度和任务质量下测量整条路径。

## 总结与思考

同一个点积，沿列读出的可以是权重、乘积或部分和。权重留在原地以后，输入仍要分发，跨阵列的结果仍要归约。单行上投影的外部流量相差 5121 倍，教学模型把局部读取、控制和计算也计时，投影加速约 3.26 倍。若每块都把 FP32 部分和交回主机，或一个专家只分到几行，时间预算还剩多少？

[下一节](../08-DigitalCIM/section.qmd) 从数字点积继续，讨论位串行、并行乘加、压缩树和浮点对齐如何决定一颗数字存算芯片的吞吐。

::: {.callout-note collapse="true" title="配图来源与许可"}

UPMEM、AccelCIM 和 HERMES 的所引原图取自 CC BY 4.0 版本。其余原图的作者与出处见各图注，Guo 等的图号依香港城市大学保存的作者接收稿。首图左侧采用 AMD、NVIDIA、Google、华为、Qualcomm 与 Apple 公开资料，右侧采用后摩 M30、[M50](https://houmoai.com/60/ProductType.html) 官方产品图、Corsair 产品说明第 3 页及 Samsung 的 HBM-PIM 示意图。缩放与裁边用于对照阅读。厂商与论文素材的再利用依各来源许可。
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
