<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.8 数字存算计算架构

::: {.source-credit}
By ZOMI
:::

一块 SRAM 存着 128 KiB 的 INT8 权重，给它一个含 128 个元素的输入向量，一拍能算出多少个点积？单看容量，可以排下 1,024 个这样的权重向量。但如果这块 SRAM 分成 64 个 Bank，每个 Bank 一次只能选中一行，每拍又只送入激活的两个位平面，那么需要四拍才能送齐这一组 64 个点积的输入。即便权重一直留在原处，计算仍要等输入送齐、部分积合并、结果写回。

[5.7](../07-NearMemory/section.qmd) 解释了怎样在存储单元附近形成乘积。现在把这块 SRAM 做成一个数字存算宏（Digital Compute-in-Memory Macro，简称数字 CIM 宏），再把多个宏接成一个计算核心。**哪些数可以在本地直接相加，哪些数必须先移动、对齐或等待下一拍？**

## 数字存算宏的硬件组织 {#数字宏的计算组织与面积预算}

把乘法器移到 SRAM 旁，既改变权重走过的距离，也改变一次读取能触发的计算量。要看出变化，得从存储端口一直追到第一个能保存部分和的寄存器。

### 从 SRAM 阵列到 CIM Macro

考虑一层线性投影 $Y=XW$，其中 $X$ 有 $M$ 行、$K$ 列，$W$ 有 $K$ 行、$N$ 列。固定输入行 $m$，第 $n$ 个输出为

$$
y_{mn}=\sum_{i=0}^{K-1}x_{mi}w_{in}.
$$

把 $W$ 的一列按计算顺序写成 SRAM 的一行，就能把同一个输入向量送给多个输出通道。@fig-dc-path 左侧以权重缓存和乘加阵列分开的 NPU 为例，橙色箭头承载从 SRAM 读出的权重，阵列内还可以再复用它们。右侧把橙色乘法逻辑分散到绿色存储块旁，蓝色输入向下分发，局部乘积先归约，紫色寄存器接收不同拍的结果。两种组织都需要装入权重，区别在于每次使用权重时，哪些数据要穿过存储块的边界。

![分离的权重读出通路与数字 CIM 宏内的局部乘法](images/macro-path.png){.lightbox #fig-dc-path}

从一位权重向外看，Bitcell 保存一个比特，共用字线、位线的一组单元构成子阵列（Subarray）。把同一输出通道的若干子阵列接到一套归约电路，就得到这里的 Bank。多个 Bank 共用驱动、输入缓冲和控制接口，构成可重复放置的 Macro。核心（Core）再给多个宏配上共享缓冲、互联和向量单元。不同设计对 Bank 的命名并不统一，判断并行度时要看它能独立选中什么、输出什么。

AccelCIM [[1]](#ref-1) 把宏和核心分开建模。沿 @fig-dc-hierarchy 中央的路由节点 R 看向右侧，网络连接的是 Core，单个 Core 内部才是成组的宏、Core Buffer 和 SIMD。矩阵乘的结果还要交给向量单元做后处理，宏接口应当输出可继续累加的部分和，还是已经舍入的元素，会直接影响缓冲区宽度。

![CIM Engine、Core 与宏的层级，Xue 等，Fig. 1 [[1]](#ref-1)](images/acc-hierarchy.png){.lightbox #fig-dc-hierarchy}

### 存储单元与局部计算组织

把 @fig-dc-hierarchy 右侧的一片蓝色宏展开，得到 @fig-nm-acc-macro 的具体组织。先看右边的 Input Buffer，红线沿着多个子阵列广播同一组输入位。上方 Wordline Driver 用紫色线选定权重，绿色区域里的蓝色短线将选出的权重送到乘法器。左侧 I/O Interface 负责更新权重，计算期间无需每拍从这里再送入整行权重。

![数字宏的输入广播、选行、局部乘法及两级归约，Xue 等，Fig. 4 [[1]](#ref-1)](images/acc-macro.png){.lightbox #fig-nm-acc-macro width=84%}

图中第 ④ 步沿输入通道把同一权重分片的乘积加在一起，第 ⑤ 步再合并权重的高低分片。两棵树之间传递的已经是部分和。若将乘法器移近存储节点，能缩短蓝线，但每个单元多占一点面积，就要在整片阵列里重复付出这笔代价。

一种做法是保留代工厂提供的 6T SRAM 单元，在小阵列边缘共享数字逻辑。Fujiwara 等 [[2]](#ref-2) 的 3 nm 全数字宏用这种单元配合并行 MAC，支持 INT12 乘 INT12。另一种做法给单元增加独立读路径，例如利用某些 8T 设计的读出支路，让输入对读出的权重位进行门控。是否能得到所需的逻辑乘积，还取决于输入接在哪里、位线极性如何以及外围怎样读出。仅凭晶体管数无法判断计算功能。

Colonnade [[3]](#ref-3) 更进一步，在定制单元内放入 XNOR 和全加器，沿列组织位串行 MAC，再用多列完成点积。输入和权重都可在 1 到 16 bit 间配置。相应地，列内要传递进位和中间结果，设计者必须给这些信号留出连线和时序余量。

### 数字宏的计算与存储密度

回到开头的教学宏。沿用 AccelCIM 的三个参数，$PC$ 表示并行输出通道数，$AL$ 表示一次参与点积的输入项数，$LSL$ 表示每个 Bank 能轮流选用的本地权重行数。每行有 $AL$ 个 $b_w$ 位权重，在不计冗余、纠错和元数据的条件下，

$$
\begin{aligned}
C_{\mathrm{usable}}&=PC\cdot LSL\cdot AL\cdot b_w\quad(\mathrm{bit}),\\
&=64\times16\times128\times8\\
&=1{,}048{,}576\ \mathrm{bit}=128\ \mathrm{KiB}.
\end{aligned}
$$

选中一行时，全宏有 $64\times128=8{,}192$ 个权重参与计算，其余十五行可以留给后续输出。把 $LSL$ 加倍，容量也加倍，同一拍能参与乘法的权重数保持不变。把 $PC$ 加倍则需要更多同时工作的归约树。同样增加一倍容量，两种改动对外围电路的要求很不一样。

把宏内面积按互不重叠的区域拆开，嵌在单元中的逻辑只计一次。记峰值运算率为 $P_{\mathrm{peak}}$，则

$$
\begin{aligned}
A_{\mathrm{macro}}&=A_{\mathrm{array}}+A_{\mathrm{compute}}\\
 &\quad+A_{\mathrm{peripheral}}+A_{\mathrm{wire}},\\
\rho_{\mathrm{storage}}&=\frac{C_{\mathrm{usable}}}{A_{\mathrm{macro}}},\\
\rho_{\mathrm{compute}}&=\frac{P_{\mathrm{peak}}}{A_{\mathrm{macro}}}.
\end{aligned}
$$

这里的 $A_{\mathrm{wire}}$ 只计额外占用的布线区域。固定宏面积后，用更多面积换取并行读口、乘法器或流水寄存器，能留给权重的面积就会减小。即使乘法器数翻倍，计算密度还取决于新布局能跑到的频率。

![不同位乘法器规模下的能效和频率分布，Xue 等，Fig. 2 [[1]](#ref-1)](images/acc-frequency.png){.lightbox #fig-dc-frequency}

@fig-dc-frequency 的两个横轴都统计单宏的位乘法器数量。向右看，左图的能效中位数整体升高，右图的频率中位数却在下降。更大的阵列能摊薄共享电路的开销，也要驱动更远、更多的目的端。接下来先固定频率，单独考察位并行度能减少多少拍，最后再把时钟约束加回来。

## 整数存算计算架构

一次选行让 8,192 对操作数在空间上相遇，但乘法器每拍能看到的可能只有两个输入位和两个权重位。要从这些小乘积恢复完整点积，需要同时排好输入的时间顺序和权重的空间位置。

### 位串行与位并行计算

假设权重的所有位平面都能同时参与乘法，输入从低位到高位供给。输入宽度为 $b_x$，每拍处理 $p_x$ 位，送完一组向量所需的拍数为

$$
\begin{aligned}
T_{\mathrm{compute}}&=\left\lceil\frac{b_x}{p_x}\right\rceil,\\
P_{\mathrm{peak}}&=2f\frac{PC\cdot AL}{T_{\mathrm{compute}}}.
\end{aligned}
$$

这里把一次完整乘加计作两次运算。@fig-dc-bits 中每个浅蓝格占一拍，格内数字是位编号。第一行位串行（Bit-serial）连续送八拍，第二行每拍送两个位平面，对应 @fig-nm-acc-macro 的输入方式。最后一行全位并行（Bit-parallel），八个位一拍送齐。紫色的第七位在补码计算中带负权。

![同一组八位激活的三种供给时序，权重分片全部并行](images/bit-schedule.png){.lightbox #fig-dc-bits}

取第二行，输入缓冲每拍读 $128\times2=256$ bit，广播给 64 个 Bank。流水填满且每拍都能接收新分组时，每四拍完成 8,192 次 MAC，平均每拍 2,048 次。固定 $f=500\ \mathrm{MHz}$，峰值为 2.048 TOPS。这个数描述连续输入时的吞吐，第一组输出还要等最后两个输入位走完归约流水线。

若改成八位并行，输入端每拍要供给 1,024 bit。权重端可以继续选同一行，但每个权重位要与四倍数量的输入位形成部分积。驱动负载、压缩树入口数和开关活动都会变化。只要其中一段拖长时钟周期，四倍的拍数优势就会打折。

### 位切片与有符号乘法

以八位补码权重为例，写入时将相邻两位组成一片，分别写到四个子阵列的相同地址。令 $u_{i,j}$ 为权重的第 $j$ 个二进制位。前三片按无符号数解释，最高片按两位补码解释，

$$
\begin{aligned}
w_{i,s}&=u_{i,2s}+2u_{i,2s+1},\quad 0\le s<3,\\
w_{i,3}&=u_{i,6}-2u_{i,7},\\
w_i&=\sum_{s=0}^3 4^s w_{i,s}.
\end{aligned}
$$

例如 $-13$ 的位串从高到低为 $11\,11\,00\,11$。按低片到高片读出就是 $3,0,3,-1$，合并得到 $3+0+48-64=-13$。若把最高片也读作 3，就会得到 243。这个差错会随输入一起放大，无法在最终输出上简单补一个固定常数。

令 $x_{i,t}$ 为第 $t$ 拍送入的两位分组，最后一组同样带符号。省略输出通道下标，四个子阵列收到相同的 $x_{i,t}$，从各自选中的权重片形成局部乘积。把两个展开式代入点积并交换求和顺序，就得到了两棵树和一个反馈寄存器的分工，

$$
\begin{aligned}
P_{t,s}&=\sum_{i=0}^{AL-1}x_{i,t}w_{i,s},\\
Q_t&=\sum_{s=0}^{3}4^sP_{t,s},\\
A_0&=0,\qquad y=A_4,\\
A_{t+1}&=A_t+4^t Q_t.
\end{aligned}
$$

用 $x=5$ 乘刚才的 $-13$，前两拍都送入 1，两次 $Q_t$ 都是 $-13$，寄存器依次得到 $-13$ 和 $-65$。下面的代码也能处理负输入。把最高片视为带符号数的操作只发生一次，分片归约和跨拍移位都使用足够宽的整数。

```python
def slice2(v, j):
    u = (v >> (2 * j)) & 3
    return u - 4 if j == 3 and u >= 2 else u

def dot8(x, w):
    assert len(x) == len(w)
    acc = 0
    for t in range(4):
        q = 0
        for s in range(4):
            part = sum(slice2(a, t) * slice2(b, s) for a, b in zip(x, w))
            q += part << (2 * s)
        acc += q << (2 * t)
    return acc

assert dot8([5, -2], [-13, -128]) == 191
```

硬件里，负部分和向更宽的列移位，要把符号位复制到新增的高位。许多负项同时进入树时，这些重复位也占用压缩器输入。对单个负位权，可用 $-b2^j=(1-b)2^j-2^j$ 把负项改成取反位和已知修正项，多个修正项可以合并。这个恒等式说明消去重复符号位的思路，实际单元还要处理两个符号位相乘所得的正项。

司鑫等 [[4]](#ref-4) 在 28 nm、16 kb 的全数字宏中，把有符号运算落实到阵列乘法和移位累加两处，省去对部分和逐一转换成补码及带符号扩展的移位累加，并允许调节加法树的精度。论文给出的有符号八位输入与权重、23 位输出工作点，恰好可以用累加范围来理解。

### 加法树与流水累加

在 @fig-dc-reduce 中固定一拍、一个权重分片，顶端八个 $P_i$ 是八个通道的局部乘积。绿色节点只加相同位权的数，三级就从八项得到一个通道和。把多棵这样的树接到权重归约树，得到 $Q_t$ 后，底部紫色累加器才按输入拍次移位。若 $AL=128$，通道树要经过七级二合一，单拍内做完所有进位传播会限制频率。

![八路通道归约和跨拍累加，权重分片的合并位于两者之间](images/reduction.png){.lightbox #fig-dc-reduce width=85%}

进位保留加法器（Carry-Save Adder）把三个操作数压成和、进位两行，满足 $a+b+c=S+2C$。每一列只需产生本列的和与送往高一列的进位，直到最后两行才做一次全宽进位传播。精确的 4:2 压缩器还要安排列间进出位。Wallace 树尽早压低各列高度，Dadda 树按目标高度逐级压缩，两者都会改变连线密度和各路径的到达时间。

Guo 等 [[5]](#ref-5) 在混合存算宏的数字部分做了另一种取舍。@fig-dc-compress 中央的四个局部乘积进入含全加器和 NOR 门的近似压缩器。四个一位数的精确和可能为 4，至少需要三位。右侧真值表最后一行却把四个 1 映成二位的 11，即 3。少掉一个输出位可以减轻后级树的负担，同时产生了与输入分布有关的误差。

![局部数字乘法、近似压缩电路和真值表，Guo 等，Fig. 7 [[5]](#ref-5)](images/compressor.png){.lightbox #fig-dc-compress}

该电路在 $A_0=0$ 时不会出错，作者据此约束相应权重并配合训练。通用整数点积若要求逐位精确，就要完整保留进位。对于 $K$ 项无符号乘积，从零到最大和之间共有 $K(2^{b_x}-1)(2^{b_w}-1)+1$ 个整数，覆盖这一范围需要

$$
\begin{aligned}
U&=K(2^{b_x}-1)(2^{b_w}-1),\\
b_{\mathrm{acc}}&=\left\lceil\log_2(U+1)\right\rceil.
\end{aligned}
$$

代入 $K=128$ 和两个八位操作数，最大和为 8,323,200，需要 23 bit。补码乘法的最大正积来自 $(-128)(-128)$，128 项恰好达到 $2^{21}$。22 位补码的正上限只有 $2^{21}-1$，仍需 23 位。合并多段时还要按完整的 $K$ 定宽。

在树中插入流水寄存器能缩短每一级的组合路径。寄存器还要随数据传递拍号、有效位和输出地址，防止下一向量的低位覆盖上一向量的高位。尤其要检查累加器的反馈延迟。如果新和隔两拍才能取回，可以交错处理两个独立输出，各留一份状态，才有机会持续每拍发射。

[实验一](labs/integer.html) 固定一组补码向量，逐拍计算每个分片，再与直接点积对照。绿色条数表示每个 Bank 的权重分片数。曲线分别统计局部乘法器个数和展开后的单比特乘积数，后者作为逻辑预算的简化约束。扫描输入并行度时，两条吞吐曲线都假设时钟为 500 MHz，且供数和反馈能跟上。

<iframe src="labs/integer.html" title="整数数字存算宏的切片、逐拍归约和吞吐" width="100%" height="1600" style="border:0"></iframe>

默认第一拍四片的通道和为 $277,318,328,-120$，所以 $Q_0=277+4\times318+16\times328-64\times120=-883$。四拍后得到 $-40{,}875$。将每拍输入改为四位，点积保持不变，全并行吞吐升至 4.096 TOPS。但若每拍只允许形成 131,072 个位乘积，能工作的 Bank 从 64 个降到 32 个，吞吐仍是 2.048 TOPS。再把权重切片从两位改成四位，局部乘法器数减半，每个乘法器却更宽，位乘积总数不变。

## 浮点存算计算架构

整数树可以直接相加，是因为同一列导线代表同一个位权。换成浮点数，同一根尾数输出线这一次可能代表 2，下一次只代表 $1/16$。在把 128 个乘积送入树之前，必须先确定它们各自的小数点应当放在哪里。

### 浮点乘加与定点存算的差异

沿用 [5.2](../02-NumericFormats/section.qmd) 的记号，把有限非零数写成符号、有效数和无偏指数的乘积。下文说尾数乘法时，参与运算的 $m$ 包含恢复后的隐含位。对于正规数，$1\le m<2$。次正规数需要按其实际前导位和有效指数解码，零可以直接屏蔽。

$$
\begin{aligned}
x_i&=(-1)^{s_{x,i}}m_{x,i}2^{e_{x,i}},\\
w_i&=(-1)^{s_{w,i}}m_{w,i}2^{e_{w,i}},\\
s_i&=s_{x,i}\oplus s_{w,i},\qquad E_i=e_{x,i}+e_{w,i},\\
y&=\sum_i(-1)^{s_i}m_{x,i}m_{w,i}2^{E_i}.
\end{aligned}
$$

符号用异或得到，指数做加法，尾数阵列仍然可以沿用整数部分积。难点在最后一行。假设两个同号乘积的尾数都为 1，指数分别为 3 和 0，把尾数直接加成 2 就丢失了两项之间八倍的比例。即使给加法树再多的高位，也恢复不了正确结果 9。

设计时可以把确定公共位权的工作放在三个位置。**定点化存算**在进入宏之前按给定尺度量化，阵列只看到整数，输出端再乘回尺度。**指数预对齐**先扫描一组操作数，用公共指数把每个数改写成移位后的定点尾数，随后复用整数宏。两边的最大指数可能落在不同位置。

例如 $x=(2^8,1)$、$w=(1,2^8)$，两项乘积都只有 $2^8$。若两边各自对齐到 $2^8$，两个小数都要先变成 $2^{-8}$。尾数只留六位小数并就近舍入时，它们都变成零，整个点积也变成零。按乘积确定公共指数，两项根本不用相对移位，结果为 512。代价是必须先取得每对操作数的指数和。

**原生浮点存算**把逐项的指数、符号、尾数运算及浮点结果恢复纳入计算通路，允许内部使用共享指数和宽定点累加器。判断它实现了怎样的浮点语义，仍要查对齐发生的位置、保留位数、舍入次数以及特殊值处理。接口上标有 BF16，并不能保证计算结果与顺序执行 BF16 输入、FP32 累加的融合乘加逐位相同。

### 指数对齐与尾数阵列计算

一种直接的组织是先对乘积指数做最大值归约。保持尾数乘积未归一化，公共指数取 $E_{\max}$，每路右移 $d_i$ 位。把共同的二次幂提到点积之外，

$$
\begin{aligned}
E_{\max}&=\max_i E_i,\quad d_i=E_{\max}-E_i,\\
A&=\sum_i(-1)^{s_i}\big(m_{x,i}m_{w,i}2^{-d_i}\big),\\
y&=2^{E_{\max}}A.
\end{aligned}
$$

在无限精度下这里只是改写了求和顺序。硬件上，@fig-dc-fp 的橙色路径要保存每项 $E_i$，等比较树给出最大值后，才能将差值送给各路移位器。绿色阵列可以提前算出尾数积，但必须保留到对应的移位量和紫色符号位到达。若先把不同指数的尾数积加在一起，再移整个通道和，就已经失去了逐项校正的机会。

![逐项对齐的浮点点积通路及相邻分块的流水示意](images/fp-path.png){.lightbox #fig-dc-fp width=90%}

把这个方案放进教学宏，64 个 Bank 可以共享同一批激活指数，但各自选中的权重不同，每个输出的 128 个指数和也不同。若要维持全部输出通道并行，最大值归约、移位和临时存储就要有相应的处理能力。换成每 32 项一组，每组只需五级二叉比较，代价是每个输出会得到四个带独立指数的部分和，最后还得对齐一次。

Mai 等 [[6]](#ref-6) 的 FP16 设计给出了具体的先后关系。权重和激活分开保存指数与尾数，指数加法结果暂存于 SRAM，通过存内比较求最大值，再算各路右移量。输入尾数经 Booth 编码，与权重尾数逐位相乘，乘积移位后才能进入累加，最终输出 FP32。Booth 编码把相邻位组合成带符号的倍数选择，减少待处理的部分积行数，同时要增加编码与选通逻辑。

@fig-dc-fp 底部把每个阶段画成一个等长时隙。第二个时隙里，Tile 1 比较指数，Tile 0 使用上一时隙留下的移位量。分开存放两批数据，才不会在计算 Tile 0 时覆盖它的尾数。Mai 等的 Fig. 6 给出的稳态间隔是六个周期，图中的时隙只表示依赖关系，不能按一格一个时钟换算。

Guo 与司鑫等 [[7]](#ref-7) 的 28 nm、64 kb 宏展示了另一种分工。先用 ShareFloatv2 组织共享指数的数据，再由双位 6T SRAM 存储单元配合数字浮点计算单元（FCU）完成乘加。高位走全精度乘法单元 HFMC，低位走近似单元 LAMC，以降低内部带宽和面积开销，并用查找表辅助训练。共享指数和低位近似都可能带来误差，分析时需要分开。

要看清尾数分段能省下哪些乘法，可以沿 @fig-dc-segment 右侧的虚线框读。Zhou 等 [[8]](#ref-8) 将两个尾数分别拆成高低段 $A,B$ 和 $C,D$。若低段宽 $r$ 位，以整数编码表示的乘积满足

$$
\begin{aligned}
P&=(2^r A+B)(2^r C+D)\\
 &=2^{2r}AC+BD\\
 &\quad+2^r(AD+BC).
\end{aligned}
$$

![分段尾数乘法中的精确高位、交叉项选择与补偿，Zhou 等，Fig. 4 [[8]](#ref-8)](images/fp-segment.png){.lightbox #fig-dc-segment}

绿色的 $AC$ 总是精确计算，交叉项经过菱形选择节点后可能使用近似补偿，蓝色横条负责移位合并。这幅图处理的是**一个乘积内部**的位权，前面的 $d_i$ 则处理**不同乘积之间**的位权。即使能完全消除第二类移位误差，第一类近似也会保留。

### 浮点累加、归一化与精度恢复

用两个乘积跟踪公共指数下的加减。取 $y=1.5\times2.0-1.25\times1.0$，第一项为 $1.5\times2^1$，第二项为 $-1.25\times2^0$。最大指数为 1，第二项的二进制尾数从 $1.01_2$ 右移为 $0.101_2$。归约后得到

$$
\begin{aligned}
y&=(1.5-0.625)\times2^1\\
 &=0.875\times2^1=1.11_2\times2^0=1.75.
\end{aligned}
$$

加法树给出的 $0.111_2$ 还没有恢复到正规数范围。前导零检测器找出第一个 1，尾数左移一位，指数同时减一。若同号大数相加产生了高位进位，就要反向调整。精确抵消得到零时，应走零值通路，不能继续寻找前导 1。

两个各有 $p$ 位的有效数相乘，完整整数积最多需要 $2p$ 位。对齐时又可能向右移很多位。若最末保留位是 $L$，后面依次是保护位 $G$、舍入位 $R$，再后面所有位按位或得到粘滞位 $S$，就近舍入到偶数的进位条件为 $G\land(R\lor S\lor L)$。恰好位于中点时只在 $L=1$ 时进位。舍入若再次产生进位，还要重新调整指数。

这三个位能帮助一次舍入作出判断，却不能重建先前已被截掉、后来又因抵消而变得重要的低位。按 FP32 顺序累加 $2^{24},1,-2^{24}$，第一步遇到中点，结果舍回 $2^{24}$，最后得到零。若公共定点网格能精确保留个位，宽累加后只舍入一次，结果就是 1。反过来，公共网格过粗也可能一次抹掉整批小乘积。

Guo 等 [[9]](#ref-9) 在后续 128 kb 双宏中把指数计算 ECIM、指数与尾数对齐 EMA、尾数计算 MCIM 分开。EMA 对异常值设有提前退出机制，MCIM 采用两级近似加法树并配合离线训练。ECIM 还支持模拟整数 MAC，因此这里借鉴的是指数与尾数的分工。判断这些近似是否可接受，除了局部点积误差，还要看误差怎样穿过后续层，并在目标任务上验证。

## 低精度与混合精度存算

把权重从八位降到四位，原来装一行权重的空间可能装下两行。能否同时算这两行，要看两组乘积是否有各自的归约出口，还要看指数或尺度是否能跟上新的供数速度。

### FP8 与 FP4 存算架构

按 OCP MX 规范采用的元素编码 [[10]](#ref-10)，E4M3 正规数有四位有效数，E5M2 只有三位。若把尾数乘法完全展开，前者需要形成 $4\times4$ 个一位乘积，后者只需 $3\times3$ 个。但 E5M2 可能遇到更大的指数差。移位器可以在差值超过保留窗口时直接输出零并记录粘滞信息，仍需比较器识别这一条件。

| 输入与权重格式 | 正规数有效位或整数位 | 主要局部计算 | 归约前后的额外工作 |
|---|---:|---|---|
| INT8 / INT4 | 8 / 4 | 补码分片乘法 | 符号修正、按位权合并 |
| BF16 | 8 | 尾数乘法 | 八位指数字段解码、对齐与归一化 |
| FP8 E4M3 | 4 | 四位尾数乘法 | 对齐、饱和与特殊值处理 |
| FP8 E5M2 | 3 | 三位尾数乘法 | 更宽的指数范围、移位越界判断 |
| FP4 E2M1 | 2 | 两位尾数乘法 | 元素指数处理，使用块尺度时还要恢复尺度 |

以 E2M1 为例，正的非零有限值只有 $0.5,1,1.5,2,3,4,6$。可以用很小的选择电路生成对应倍数，也可以统一按半个单位把数译成整数，再按四分之一个单位还原乘积。后一方案省去逐项浮点移位，但最大值 6 要译成 12，连同符号需要比原始编码更宽的内部表示。

Bazzi 等 [[11]](#ref-11) 在同一数字宏里支持 INT4、INT8 和 FP8。整数模式可选择有符号或无符号运算，浮点模式增加尾数并行对齐。复用的关键是让存储阵列产生的部分积能按模式送往不同位置。整数高片按预定距离移位，浮点乘积则由本组指数决定偏移，写回前还要重新编码。

### MXFP 与 MXINT 块缩放计算

如果一组元素的数量级接近，可以把公共尺度单独保存。@fig-dc-formats 的最后三列给出了 OCP MX v1.0 规定的块长、尺度类型和尺度位宽。MXFP8、MXFP6、MXFP4 和 MXINT8 都由 32 个元素共享一个 E8M0 尺度。有限尺度是二的整数次幂，偏置为 127，全一编码保留给 NaN。

![OCP MX v1.0 的具体格式和块参数，Table 1 [[10]](#ref-10)](images/mx-formats.png){.lightbox #fig-dc-formats width=85%}

令 $g$ 表示沿归约维切出的块，$x_i=S_{x,g}p_{x,i}$，$w_i=S_{w,g}p_{w,i}$。当两路分块边界一致，尺度乘积在块内是常数，于是

$$
y=\sum_g S_{x,g}S_{w,g}
\underbrace{\sum_{i\in g}p_{x,i}p_{w,i}}_{\text{块内点积}}.
$$

@fig-dc-mx 中两组蓝色元素进入绿色点积通路，左边两个尺度先合并，在橙色节点才与块内结果相遇。若权重按 32 项分块，激活按 16 项分块，一个权重块里可能有两种尺度乘积，这时就要在第 16 项之后先取出一次部分和。能把尺度提出多大的求和范围，由两路共同的分界决定。

![两路独立块尺度与块内乘积的汇合位置](images/mx-path.png){.lightbox #fig-dc-mx}

MXINT8 的元素含隐式 $2^{-6}$ 因子。用补码整数 $q$ 存储时，$p=q\,2^{-6}$，两路块内整数点积要乘 $2^{-12}S_{x,g}S_{w,g}$。例如两路尺度分别为 4 和 $1/2$，整数和为 3,072，恢复后就是 1.5。硬件可以把这三个幂次合并为一次指数修正。MXFP4 的元素仍有自己的 E2M1 指数，要先完成元素解码或等价的定点展开，共享尺度只能移走公共的那一部分。

在教学宏中，一个 128 项点积恰好需要四个标准块。若每块结果直接进入同一棵树，必须先对齐四组尺度。若给每组留一个寄存器，便可复用一套对齐逻辑逐块合并，代价是寄存器和额外拍数。存储端只考虑紧密打包的元素与尺度时，

$$
b_{\mathrm{effective}}=b_{\mathrm{element}}+\frac{8}{32}.
$$

MXFP4、MXFP6、MXFP8 和 MXINT8 分别占 4.25、6.25、8.25、8.25 bit/元素。以最初的 131,072 个权重为例，MXFP4 需要 64 KiB 元素和 4 KiB 尺度。若硬件按整行读写，还要给尺度安排地址、端口和对齐空间。

d-Matrix 的 Corsair [[12]](#ref-12) 给出了块缩放整数进入数字阵列的实例。@fig-dc-dimc 左侧从输入寄存器横向驱动阵列，中间沿列布置加法树，底端连接累加器。厂商采用双路位串行与四位并行相结合的 MAC 组织，公布的矩阵规格为 MXINT8 下 $64\times64$，MXINT4 下 $64\times128$。两者的元素载荷同为 32,768 bit，这解释了低位宽为什么能容纳更大的矩阵，尚不能由此推出整层速度翻倍。

![双 Bank SRAM、输入驱动和列归约，d-Matrix，Hot Chips 2025，第 13 页 [[12]](#ref-12)](images/corsair-13.png){.lightbox #fig-dc-dimc}

沿 @fig-dc-blockflow 的红色箭头继续看，输入和权重旁的黑格保存附加信息，DIMC 输出标出了 int22 与 uint8，直到 Output Buffer 附近还保有比输入更宽的中间状态。结果经 SIMD 转换后才进入下一轮数据流。这里的位宽属于厂商展示的路径，不能用它反推所有 MX 格式的累加精度。

![块浮点数据从输入、DIMC 到输出缓冲和 SIMD 的流向，d-Matrix，第 16 页 [[12]](#ref-12)](images/corsair-16.png){.lightbox #fig-dc-blockflow}

### 混合精度与可重构计算通路

在 INT8 乘 INT8 模式中，教学宏用四个两位权重片、四拍输入完成点积。换成 INT4 乘 INT4，只需两片、两拍。空出的两片若能另选权重并接到第二个累加器，就能再算一路输出。若两组片仍共用一个不可拆分的权重归约出口，收益就只来自输入拍数减半。W4A8 保留八位激活，连这部分收益也要重新核算。

FP8 激活配 INT4 权重还有两种路径。先反量化的方案在读出后乘权重尺度，转成 FP8 或 BF16 再送入现有浮点单元。直接混算可以让激活尾数乘有符号整数，保留激活指数，按组恢复权重尺度。若权重量化还有非零零点 $z$，则 $\sum_i x_i(q_i-z)=\sum_i x_iq_i-z\sum_i x_i$，还得供应一条激活求和与修正路径。Bazzi 等 [[13]](#ref-13) 的可综合宏直接支持 FP8 乘 INT2、INT4、INT6，并用双缓冲重叠权重写入与计算。

[实验二](labs/float.html) 对同一组 128 项向量做两次比较。先将逐次乘法、加法均舍入到 FP32 的结果与量化后用双精度累加的结果比较，再把每个块内的乘积限制到同一张定点网格。默认激活每隔 32 项缩小八倍，首项改为 16。两路分别选取能覆盖块内最大绝对值的最小二次幂尺度，元素就近舍入到偶数并饱和。普通 FP8 和 FP4 不加块尺度。

为单独观察对齐，实验按非零乘积绝对值的最高有效位确定块内参考指数 $H$，即先把尾数积归一化。块长为 $B$，累加器宽 $b$，预留符号、整数位和 $\log_2 B$ 个增长位后，

$$
\begin{aligned}
F&=b-2-\log_2 B,\\
\Delta&=2^{H-F},\\
q_i'&=\operatorname{RNE}\!\left(\frac{p_{x,i}p_{w,i}}{\Delta}\right),\\
\widehat A_g&=\Delta\sum_{i\in g} q_i'.
\end{aligned}
$$

每个乘积在舍入前除以 $\Delta$，所得绝对值小于 $2^{F+1}$，就近舍入有可能触及边界，因此还要检查有符号和是否溢出。全零块直接输出零。跨块恢复尺度后用双精度求和，避免再引入一次窄累加。MXINT8 使用对称范围 $[-127,127]$。教学扩展 MXINT4、MXINT6 用 $b_e$ 位对称整数乘 $2^{2-b_e}$，同样共享八位尺度。这些扩展和其他块长都用于对照，不代表 OCP v1.0 的标准组合或 Corsair 的内部编码。

<iframe src="labs/float.html" title="浮点乘积指数分布、尾数位平面和块尺度误差" width="100%" height="2000" style="border:0"></iframe>

默认 FP32 结果约为 $-17.8998$，MXFP4 的首块激活尺度为 4，最小非零激活已经是 2。绝对值不超过 1 的首块激活在乘法前就舍成了零。宽累加与 14 位累加都得到约 $-25.6986$，误差约 43.57%。把累加器加宽到 22 位无济于事。把块长改成 8，异常值只影响另外七个元素，误差降到约 11.10%，尺度开销却从每元素 0.25 bit 升至 1 bit。

切到 E4M3，10 位累加器的相对误差约为 0.34%，22 位反而约为 0.70%。对照中间的宽累加结果，可以发现窄网格的舍入碰巧抵消了部分量化误差。再选成对抵消的输入，结果接近零时相对误差会被放大。比较硬件方案时，应分别看输入量化、对齐损失和最终绝对误差，单个点积上的偶然抵消不能证明窄累加器更精确。

## 宏阵列组织与 PPA 优化 {#从宏到核心的功耗}

单宏计算完 128 项，线性层的归约往往才刚开始。LLMSys-50B 和 LLMSys-500B-A40 的隐藏维度都是 6,144，一次向上投影沿输入维需要合并 48 段。把这些段放到不同宏可以同时计算，却也把部分和的传输和同步带进了关键路径。

### CIM Core 的阵列组织与数据流

@fig-dc-core 上方的 64 KB Input Buffer 向多个 DIMC 单元单播或多播输入，左侧 6 MB Stash 经解压通路提供权重。向下看，浮点对齐和部分积归约位于 DIMC 与 128 KB 输出缓冲之间。输出缓冲既能接收反馈，又连接 SIMD 和片上网络。相同的矩阵形状，若分块方向不同，经过中间归约单元的数据量也不同。

![Corsair 核心内的双路供数、归约与输出反馈，d-Matrix，第 15 页 [[12]](#ref-12)](images/corsair-15.png){.lightbox #fig-dc-core}

例如四个教学宏并排，沿输出维分工，一次共享输入便能产生 256 个不同通道的结果。沿归约维分工，四个宏要接收四段不同输入，产生的却是同一组 64 个输出的四份部分和。前者要检查广播扇出，后者还要给宽部分和安排归约位置。

把问题分成两步。首先决定连续计算时保留权重（Weight-stationary，WS）还是输出部分和（Output-stationary，OS），再决定输入经广播还是逐跳传递。@fig-dc-stationary 用绿色和紫色标出优先保留的状态，蓝线只画输入分发。OS 下权重仍要先写进数字宏，变化的是局部部分和在换权重时能否留下。

![驻留对象与输入分发方式的组合](images/stationary.png){.lightbox #fig-dc-stationary}

再沿 @fig-dc-flow 的蓝色权重线和橙色输出线检查时序。下排左侧的 WS 广播用树合并同列结果，各宏同步开始，换权重时却要在列内依次更新。右侧的 WS 脉动让激活错峰到达，部分和逐级传递，先完成的宏可以先更新。

![输入、权重和输出在四种数据流中的实际走向，Xue 等，Fig. 5 [[1]](#ref-1)](images/acc-flow.png){.lightbox #fig-dc-flow}

@fig-dc-flow 上排的 OS 在每个宏旁保留反馈环。广播时同列共享权重块，可以一起更新。脉动时权重从上邻传入，下一轮激活从左邻抵达。只有两者到达的节拍匹配，局部乘法器才能连续工作。宏内保存权重的行数和写入端口的速度，因而也会限制宏间数据流。

### 权重更新与计算流水

在 $LSL$ 行之间切换字线，只改变读出的地址。换入尚未驻留的权重则要经过写端口。选中一行后，若连续处理 $TL$ 个输入向量，计算窗口为 $T_c=TL\lceil b_x/p_x\rceil$ 拍。设更新这一组权重需要 $T_s$ 拍，共有 $J$ 组，忽略独立于两者的流水排空开销，则

$$
\begin{aligned}
T_{\mathrm{serial}}&=T_s+T_c,\\
T_{\mathrm{overlap}}&=\max(T_s,T_c),\\
T_{\mathrm{total}}&=T_s+(J-1)T_{\mathrm{overlap}}+T_c.
\end{aligned}
$$

前两式是稳态每组间隔，最后一式是双缓冲的总时间。@fig-dc-overlap 下半部分在计算 Tile 0 时，先把 W1 写进另一个缓冲区。三组任务从 $3(3+4)=21$ 拍缩到 $3+2\times4+4=15$ 拍，首轮装入和末轮计算仍在时间轴上。若结果还要经过额外的流水级，末尾还需加上相应延迟。

![装入三拍、计算四拍时的串行执行与交替缓冲](images/overlap.png){.lightbox #fig-dc-overlap}

同列若有 $BR$ 个宏串行占用更新端口，WS 广播要完全隐藏更新，就需要 $BR\,T_s\le T_c$。延续上例，两个宏要六拍，四拍的窗口会留下两拍空档。把 $TL$ 从 1 增至 2 可以提供八拍窗口，前提是有第二个输入可用且部分和有位置保存。双缓冲还要有独立读写能力，单纯多留一行 SRAM 无法解除端口冲突。

![并行通道数和更新重叠对阵列效率的影响，Xue 等，Fig. 12 [[1]](#ref-1)](images/acc-overlap.png){.lightbox #fig-dc-overlap-ppa}

@fig-dc-overlap-ppa 固定 $2\times4$ 阵列。左侧支持重叠的虚线通常低于同色实线，作者报告能效通常下降 25%～35%，额外的宏内电路也在耗电。右侧大 $PC$ 区域有些虚线反超实线。此时更多 Bank 竞争写口，减少等待带来的吞吐收益足以抵消新增面积。

### 数字存算的设计空间探索

判断功耗、性能和面积（PPA）时，先把宏参数落到可实现的时钟上。CIAL-CIMCompiler [[14]](#ref-14) 的公开说明要求 $\mathrm{WORDS}=\mathrm{SCR}\times PC\times\mathrm{WEIGHT\_BW}$，并给出权重全一、输入比特翻转率 50% 的评估条件。可见存储深度与通道数并不能任意组合，功耗也要注明活动假设。

![从宏表征到阵列综合和布局布线，Xue 等，Fig. 6 [[1]](#ref-1)](images/acc-design.png){.lightbox #fig-dc-design}

@fig-dc-design 上路从宏版图提取几何抽象 `.lef`，通过 SPICE 表征时序和功耗生成 `.lib`。下路将阵列 RTL 综合为网表，再进行布局布线。右边依次尝试不同利用率，80% 的方案违反时序，70% 的方案设计规则违例过多，示例在达到收敛条件的方案中选取更紧凑的 60%。

![八个 Bank 的宏版图及其在阵列中的位置，Xue 等，Fig. 7 [[1]](#ref-1)](images/acc-layout.png){.lightbox #fig-dc-layout}

@fig-dc-layout 左侧的输入驱动和字线驱动占据不同边缘。宏复制到右侧阵列后，端口朝向决定全局连线从哪里进入。AccelCIM 采用 28 nm 工艺做版图评估，结合周期仿真的活动轨迹估计功耗。以下数据是这套流程的结果，不能直接当作量产芯片实测。

![固定单宏规格、扩大阵列时的宏外功耗与面积占比，Xue 等，Fig. 10 [[1]](#ref-1)](images/acc-power.png){.lightbox #fig-nm-acc-power}

@fig-nm-acc-power 固定单宏计算能力为 4 TOPS。左边宏外功耗占比始终低于 20%，右边 $16\times16$ 的 WS 广播方案中，宏外面积却已超过一半。改成相邻传递，蓝线对应的面积占比约为 15%。布线需要留出空间，即使连线并不频繁翻转，也可能限制宏的排布密度。

![固定位乘法器总数后，不同单宏规模的能效与面积效率，Xue 等，Fig. 11 [[1]](#ref-1)](images/acc-size.png){.lightbox #fig-dc-size}

@fig-dc-size 改为固定全阵列共 512 K 个位乘法器。单宏越大，颜色越偏红。右侧高能效区域多为大宏，纵轴最高的一批点却多在中间规模。大宏减少宏间连接，也把更重的广播负担带回宏内。能效最高的点和面积效率最高的点因此分开。

最后还要用目标矩阵筛选。四个宏合成 256 列，LLMSys-50B 的 30,720 列 FFN 上投影恰好铺满 120 组，LLMSys-500B-A40 的单专家 2,176 列却要九组。末组只用一半，不能拼入其他任务时，列利用率为 $2176/(9\times256)=94.44\%$。对一次调用，若总拍数为 $T$、实际频率为 $f$，则有效运算率为 $2MKNf/T$。用它分别除以平均功率和布局面积，才能把空槽、更新等待和时钟下降都计入选择。

## 总结与思考

开头的 128 KiB 存储宏能同时选出 64 行权重，每四拍得到一组结果。决定这四拍能否兑现的，是输入能否按时抵达、部分积能否按正确位权合并，以及下一组权重能否及时写入。浮点数增加了对齐条件，分块缩放改变了归约边界，多宏又引入端口竞争。评估一个设计时，可以先沿一个输出追踪所有中间和，再用实际矩阵和布线后的时钟检查吞吐。至于这些宏能让多少权重持续驻留，以及换层时还要搬多少数据，留给 [5.9](../09-LLMCIM/section.qmd)。

::: {.callout-note collapse="true" title="配图来源与使用说明"}

AccelCIM 原图取自 Xue 等 [[1]](#ref-1) 的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 版本，按图注所列图号截取，去除页边及论文正文。数字压缩器取自 Guo 等 [[5]](#ref-5) 的[作者接收稿](https://scholars.cityu.edu.hk/ws/portalfiles/portal/418140296/371269602.pdf)，分段乘法取自 Zhou 等 [[8]](#ref-8) 的预印本，均裁至原图。MX 格式表取自 OCP 规范 [[10]](#ref-10) 第 10 页，规范列明 OWFa 1.0。Corsair 三页保留 d-Matrix [[12]](#ref-12) 原页及版权标记。所引图表用于说明对应电路和数据，其他用途请按原来源的许可处理。其余图为教学示意，时序按图中假设绘制。
:::

## 参考与引用

1. []{#ref-1}**会议论文** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/abs/2604.17692v1)，DAC 2026，arXiv:2604.17692v1
2. []{#ref-2}**会议论文** Hidehiro Fujiwara 等，[34.4 A 3nm, 32.5TOPS/W, 55.0TOPS/mm² and 3.78Mb/mm² Fully-Digital Compute-in-Memory Macro Supporting INT12 × INT12 with a Parallel-MAC Architecture and Foundry 6T-SRAM Bit Cell](https://doi.org/10.1109/ISSCC49657.2024.10454556)，ISSCC 2024
3. []{#ref-3}**期刊论文** Hyunjoon Kim 等，[Colonnade: A Reconfigurable SRAM-Based Digital Bit-Serial Compute-In-Memory Macro for Processing Neural Networks](https://doi.org/10.1109/JSSC.2021.3061508)，IEEE Journal of Solid-State Circuits，2021
4. []{#ref-4}**期刊论文** Xin Si 等，[A 28 nm 16-kb Sign-Extension-Less Digital-Compute-in-Memory Macro With Extension-Friendly Compute Units and Accuracy-Adjustable Adder-Tree](https://doi.org/10.1109/TVLSI.2024.3418888)，IEEE Transactions on Very Large Scale Integration (VLSI) Systems，2024
5. []{#ref-5}**期刊论文** An Guo 等，[A 22-nm 64-kB lightning-like hybrid computing-in-memory macro with a compressed adder tree and analog-storage quantizers for transformer and CNNs](https://doi.org/10.1007/s11432-025-4642-0)，Science China Information Sciences 68，222401，2025
6. []{#ref-6}**期刊论文** Yangzhan Mai 等，[An energy-efficient floating-point compute SRAM with pipelined in-memory bit-parallel exponent and bitwise mantissa processing](https://doi.org/10.1049/ell2.12885)，Electronics Letters 59，e12885，2023
7. []{#ref-7}**期刊论文** An Guo 等，[A 28-nm 64-kb 31.6-TFLOPS/W Digital-Domain Floating-Point-Computing-Unit and Double-Bit 6T-SRAM Computing-in-Memory Macro for Floating-Point CNNs](https://doi.org/10.1109/JSSC.2024.3375359)，IEEE Journal of Solid-State Circuits，2024
8. []{#ref-8}**预印本** Yiqi Zhou 等，[Accuracy-Configurable Floating-Point Multiplier Design for SRAM-Based Compute-in-Memory](https://arxiv.org/abs/2606.08430v1)，2026，arXiv:2606.08430v1
9. []{#ref-9}**期刊论文** An Guo 等，[A 28 nm 128-kb Exponent- and Mantissa-Computation-In-Memory Dual-Macro for Floating-Point and INT CNNs](https://doi.org/10.1109/JSSC.2025.3558322)，IEEE Journal of Solid-State Circuits，2025
10. []{#ref-10}**标准** Bita Darvish Rouhani 等，[OCP Microscaling Formats (MX) Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，Open Compute Project，v1.0，2023
11. []{#ref-11}**会议论文** Jinane Bazzi 等，[Reconfigurable Precision INT4-8/FP8 Digital Compute-in-Memory Macro for AI Acceleration](https://doi.org/10.1109/ISCAS56072.2025.11044064)，ISCAS 2025
12. []{#ref-12}**技术报告** Sudeep Bhoja，[CORSAIR: An In-Memory Computing Chiplet Architecture for Inference-Time Compute Acceleration](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf)，d-Matrix，Hot Chips 2025
13. []{#ref-13}**会议论文** Jinane Bazzi 等，[A Synthesizable Mixed-Precision DCIM Macro with Parallel Write and Compute](https://doi.org/10.1109/ISCAS66217.2026.11562594)，ISCAS 2026
14. []{#ref-14}**项目文档** Richard Hui，[CIAL-CIMCompiler](https://github.com/Richard-Hui/CIAL-CIMCompiler)，AIGCIM Cimulator v1.0
