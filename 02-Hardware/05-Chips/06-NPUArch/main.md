<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.6 NPU 架构 (DONE)

矩阵阵列刚算完一块 $64\times128$ 的数据，下一条矩阵指令能立即使用它吗？

如果这块数据是投影矩阵乘的部分和，下一轮乘加正好要接着累加，最好让它留在原处。如果它是 Attention 的分数，下一次矩阵乘要用的却是概率。硬件得先把分数送去求行最大值、算指数、求和、做归一化，再把概率送回矩阵单元。两种情形产生了同样大小的结果，阵列接下来等的东西完全不同。

[5.3 节](../03-ParallelDataflow/section.qmd)讨论了乘累加单元怎样组成阵列，[5.4 节](../04-GPUMicroArch/section.qmd)和 [5.5 节](../05-GPUMacroArch/section.qmd)沿着 GPU 的线程、存储和互联追踪了数据。现在把观察点放在神经网络处理器（Neural Processing Unit，NPU）的矩阵输出端。看一块结果由谁保存、下一个单元从哪里读、什么时候能覆盖原来的位置，就能把昇腾 Da Vinci 和 Google TPU 的计算、存储、搬运与控制连起来。

## NPU 的基本硬件组成

一条乘加指令只需要说明操作数和结果。要让数万个乘加单元连续工作，硬件还得保证每一拍有数据可取、有位置可写，并让计算结果及时离开阵列。

### 从矩阵阵列到完整处理器

读一张 NPU 框图，可以对着同一块数据问三个问题。先看**计算组织**，哪些乘法可以同时做，哪些求和必须等前一步完成？再看**存储组织**，激活和权重能复用多少次，归约结束前谁保存部分和？最后看**执行组织**，谁发出指令，谁提前搬下一块，谁通知下游可以取数？

这三个问题可以分开回答。即使两颗芯片采用相同的二维阵列，一颗允许向量单元直接消费片上结果，另一颗需要先把结果写到共享存储，两次矩阵乘之间的等待就可能相差很大。NPU 还需要在阵列周围安排逐元素计算、跨元素归约和标量控制，才能把这些不同的工作接起来。

一个乘累加单元（Multiply-Accumulate，MAC）计算 $c\leftarrow ab+c$。把它复制成二维阵列，沿行或列传递操作数，多处乘法便可分享一次取数的结果。阵列内部解决了相邻处理单元（Processing Element，PE）之间的复用，阵列边缘仍有两路输入，输出端还可能同时存在许多尚未算完的 $c$。

沿 @fig-npu-core 从左向右看，单个 MAC 的加法器需要读旧值，整片阵列则需要成组保存部分和。右侧核心把这项工作交给累加存储（Accumulator，图中的 Acc）。当一组结果完成归约，向量单元可以接手处理。为了让它取到数据，这幅教学图安排了一条经过局部 SRAM 的通路。紫色控制单元通过虚线所示的指令路径协调矩阵和向量运算。

![从乘加、二维阵列到含局部存储的计算核心。下方为多个核心共享的片上网络和存储接口](images/core.png){#fig-npu-core}

把相同核心复制多份，单核内部的复用问题会在芯片上再出现一次。例如两个核心处理同一批输入的不同输出列，每个核心都要读自己的权重，但它们要的激活相同。若激活能留在共享 SRAM 或末级缓存中，第二个核心可以少访问外部存储，片上网络（Network on Chip，NoC）仍要把它送到目的核心。Kwon 等人 [[1]](#ref-1) 分析数据流时把复用机会、计算利用率和硬件代价放在一起考察，原因就在这里。复用发生在哪一级，决定了哪一段链路能够少传数据。

### 矩阵、向量与标量计算单元

矩阵单元擅长一组具有相同归约长度的乘加。设左、右输入块分别为 $A\in\mathbb R^{m\times k}$ 和 $B\in\mathbb R^{k\times n}$，一次块更新为

::: {.overflow-auto}

$$
\begin{aligned}
C&=AB+C_{\mathrm{old}},\\
C_{ij}&=(C_{\mathrm{old}})_{ij}+\sum_{\ell=1}^{k}A_{i\ell}B_{\ell j}.
\end{aligned}
$$

:::

这次更新做了 $mnk$ 次乘加，却只有 $mn$ 个输出位置。只要完整的归约维还没走完，写入这些位置的是下一次更新的输入。走完以后，允许谁来读、能否改变精度，就取决于下游计算。

矩阵单元算完一块输出后，下一次矩阵乘常常还得等向量单元。如 @fig-npu-block 所示，蓝色的 QKV 投影完成后，查询参与第一次矩阵乘，键和值还要与橙色的 KV cache 交换数据。接下来绿色的 Softmax 把每一行变成概率，蓝色的 $PV$ 才具备左操作数。门控 FFN 接收自注意力与残差相加的结果。两路 FFN 投影即使同时结束，Down 投影也要等门控分支完成 SiLU，再与另一支逐元素相乘。

![采用 Pre-Norm 和门控 FFN 的 Transformer Block。蓝色为矩阵计算，绿色为向量计算，橙色为数据，虚线举例标出分块控制](images/block.png){#fig-npu-block width=88%}

向量单元让多个通道（lane）并行执行相同操作。残差相加可以逐位置独立完成，Softmax 的每个输出却依赖整行的统计量。两者都涂成绿色，所需的数据通路差别很大。

::: {.table-responsive}

| 向量功能 | 典型操作 | 在模型中处理的数据 |
|---|---|---|
| 算术逻辑单元（ALU） | Add、Sub、Mul | 残差、缩放和门控 |
| 比较与选择 | Max、Compare、Select | 掩码和激活 |
| 归约 | ReduceSum、ReduceMax | Softmax 行统计量、RMSNorm 平方和 |
| 函数求值 | Exp、Reciprocal、Rsqrt | 指数、倒数、平方根倒数 |
| 重排 | Shuffle、Transpose | 跨 lane 交换与布局转换 |
| 格式转换 | Cast、Round、Saturate | 累加精度与输出精度之间的转换 |

:::

表中的功能可以共享电路。指数运算可能使用专用硬件，也可能组合查表、近似多项式和多条向量指令。仅知道向量加法的峰值，还无法推算每秒能归一化多少行。

假如一个阵列每拍能完成数万次乘加，标量单元（Scalar）也要每拍发出数万条指令吗？一条矩阵指令可以描述一整组规则运算，阵列的局部控制逻辑负责展开。标量侧只需为这组工作计算基址、步长、循环次数和有效范围。例如最后一块只有 17 行有效，掩码和搬运长度可以按块设置。

在采用独立指令队列的设计中，标量侧取回并分发指令。矩阵引擎忙时，后续矩阵指令可以在队列中等待，搬运引擎则可以先取下一块。跨队列的消费者要等生产者发出完成事件才能读结果。分块越小，每次地址生成、分发和同步所覆盖的有效乘加越少。后面分析昇腾的指令流水时，就能看到这些等待分别发生在哪个队列。

### 片上存储与数据搬运单元

假设一个教学阵列每拍从边界接收 128 个 BF16 激活和 128 个 BF16 权重，时钟为 1 GHz。即使完全不计结果写回，仅输入接口就要求

::: {.overflow-auto}

$$
\begin{aligned}
q_{\mathrm{in}}&=(128+128)\times 2\ \mathrm{B/cycle},\\
BW_{\mathrm{in}}&=q_{\mathrm{in}}\times10^9\ \mathrm{cycle/s}\\
&=512\ \mathrm{GB/s}.
\end{aligned}
$$

:::

在相同假设下，八个阵列合计需要 4.096 TB/s。这里测量的是阵列入口。若两种输入从上一级各读一次后都能向阵列提供四次有效输入，上一级的理想平均需求就降到每阵列 128 GB/s。若仅权重能复用四次，需求则为 $256+256/4=320$ GB/s。把权重的复用倍数套给所有数据，会高估片上存储的收益。

@fig-npu-memory 把这两个统计位置分开了。沿输入复用路径，数据从 L2 中的缓存行变成片上暂存区中的分块，再拆成阵列需要的行列操作数。直接存储器访问（Direct Memory Access，DMA）引擎按描述好的地址和长度成批传输数据。局部累加路径上的蓝色双向箭头标出部分和的反复更新。只有归约完成的结果才沿橙色箭头走向写回端。

![阵列入口的局部带宽、输入分块复用和输出端的累加回路。512 GB/s 为假设的双路输入总和](images/memory.png){#fig-npu-memory}

SRAM 描述存储电路的实现，Scratchpad、Cache 和 Accumulator 则分别说明数据怎么管理或用来做什么。寄存器保存当前指令直接使用的操作数，累加器保存尚在更新的状态。显式管理的暂存器（Scratchpad）由指令指定分块放在哪里、何时覆盖。缓存（Cache）按地址查找缓存行，由硬件处理命中、填充和替换。几种结构都可能采用 SRAM，访问权限和端口却各不相同。昇腾把这些差别直接体现在多个有名字的 Buffer 上。

即使所有输入都能留在 SRAM 里，阵列仍可能等数据。假设局部 SRAM 分成 16 个可以独立访问的存储体（bank），每个 bank 有一个每拍读 32 B 的端口，时钟仍为 1 GHz。连续的 32 B 数据块按编号轮流分配到各个 bank。一次读连续 16 块，每个 bank 恰好收到一个请求，合起来正好满足前面阵列的需求。

$$
\begin{aligned}
BW_{\mathrm{all}}&=16\times32\times10^9\ \mathrm{B/s}\\
&=512\ \mathrm{GB/s}.
\end{aligned}
$$

改成每隔 128 B 读一块，从编号 0 开始，访问的 bank 编号就按 $0,4,8,12$ 循环。若请求指向不同地址，无法合并或广播，16 个请求至少要分四拍完成。此时

$$
\begin{aligned}
BW_{\mathrm{stride}}&\le 4\times32\times10^9\ \mathrm{B/s}\\
&=128\ \mathrm{GB/s}.
\end{aligned}
$$

前面靠四次复用把上一级需求降到 128 GB/s，这里却因为 bank 冲突把本级供给压到 128 GB/s。两个数字相同，对阵列的影响正好相反。若搬运引擎也要读取这四个 bank 的同一组端口，留给矩阵计算的带宽还会更低。

## 昇腾 Da Vinci 架构

从一块投影结果开始，先跟踪它在矩阵核内连续累加的过程，再把下游换成 Softmax。第二种情况下，即使所有数据都放得进片上存储，能否从矩阵侧走到向量侧仍取决于具体的硬件连接。

### AI Core 与计算单元组织

矩阵乘的两路输入要一起到达，输出的部分和却要留在片上，等下一轮乘加继续更新。为满足这两种访问需求，Liao 等人在 Hot Chips 31 公开的 DaVinci Core [[2]](#ref-2) 给输入和累加结果各自安排了缓冲。如 @fig-npu-davinci 所示，存储传输引擎（Memory Transfer Engine，MTE）从 L1 Buffer 搬出数据，经 Buffer A L0 和 Buffer B L0 两路送入红色的 Cube。图中这套 $16^3$ 配置给出了 4096 个 FP16 MAC，部分和沿右侧累加路径更新 Buffer C L0。

![DaVinci Core 的矩阵通路、向量通路和指令队列。华为 [DaVinci: A Scalable Architecture for Neural Network Computing，Hot Chips 31，第 9 页][src-davinci] [[2]](#ref-2)](images/davinci.png){#fig-npu-davinci .lightbox}

图中的 $16^3$ 对应一次块乘法的三个维度。把 $16\times16$ 的左矩阵乘以 $16\times16$ 的右矩阵，输出有 256 个位置，每个位置沿归约维累加 16 项。按一次乘加计两次浮点运算，工作量为

$$
\begin{aligned}
N_{\mathrm{MAC}}&=16\times16\times16=4096,\\
F_{\mathrm{block}}&=2N_{\mathrm{MAC}}=8192\ \mathrm{FLOP}.
\end{aligned}
$$

这三个 16 分别描述行、列和归约长度，无法据此推断芯片上堆叠了 16 层电路。算出一次块更新的工作量后，还要知道硬件能以多大间隔接收或完成这样的更新，才能换算成每拍吞吐。

再把 @fig-npu-davinci 上半部分的容量和下半部分的队列放在一起看。原图用 KB 标注容量，表中沿用原单位。这些数字只描述该报告展示的配置。

::: {.table-responsive}

| 图中资源 | 公开配置与分工 |
|---|---|
| L1 Buffer、MTE | 1 MB 暂存区和搬运引擎，供多轮装载复用 |
| Buffer A L0、Buffer B L0 | 各 64 KB，左右两路可分别准备当前激活与权重 |
| Buffer C L0 | 256 KB，保留跨轮更新的部分和与完成的结果 |
| Unified Buffer | 256 KB，容纳向量输入、临时量和输出 |
| Vector Unit | 图中标为 $8\times16$，与 UB 交换数据，靠近矩阵输出侧的转换路径 |
| Instr. Dispatch、Event Sync | 分发至 Cube、Vector、MTE 队列，按事件协调不同序列 |

:::

两个输入 Buffer 可以随着归约轮次反复换入新数据，右上角的 C 却可能要保留到最后一轮。原图给 C 留出的容量是任一输入 Buffer 的四倍。沿 C 向下还有精度转换和激活处理，向量单元左边则是另一块独立的 UB。底部的三条队列让搬运新输入和处理旧结果有机会同时进行。

华为的基本架构说明 [[3]](#ref-3) 按 Cube 和 Vector 是否同核部署区分耦合与分离两种组织。先看 @fig-npu-coupled 中同一个 AI Core 边界内的两条竖向通路。右侧 L0C 与 Unified Buffer（UB）相连，左侧 L1 与 UB 之间的箭头标出了不同方向的搬运引擎。

![同核部署的 Cube 与 Vector。华为 CANN 8.0 RC2 [《基本架构》耦合架构图][src-coupled] [[3]](#ref-3)](images/coupled.png){#fig-npu-coupled .lightbox width=100%}

现在把 Vector 移出矩阵核。@fig-npu-separated 上半部是矩阵核（AI Cube，AIC），下半部是向量核（AI Vector，AIV）。两处 Scalar 可以分别加载代码段。注意左侧贯穿上下的全局存储（Global Memory，GM），两套局部存储都有通往它的搬运路径。

![AIC 和 AIV 各有标量控制资源。华为 CANN 8.0 RC2 [《基本架构》分离架构图][src-separated] [[3]](#ref-3)](images/separated.png){#fig-npu-separated .lightbox width=100%}

拆开以后，矩阵计算与向量计算可以各自推进循环，分别组织执行资源。代价是原来的一次核内交接可能变成一个核写出、另一个核等待并读入。产品名也容易造成混淆。上述文档把 Atlas A2 训练系列和 Atlas 800I A2 推理产品列为分离架构，把 Atlas 200I/500 A2 推理产品列为耦合架构。下文用 Atlas A2 训练系列代表前一种情况。

### Cube 与多级矩阵存储

在 Atlas A2 训练系列的硬件图 [[4]](#ref-4) 中，从 GM 取得的数据可以先进入 L1。它容纳多个将要复用的输入分块，MTE1 再把本轮需要的部分放入 L0A 和 L0B。沿 @fig-npu-cube 上方的高亮区域看，Cube 左边的 L0A、L0B 各接一个输入，右边的 L0C 接收计算结果。图里还画有 MTE2 从全局存储向操作数缓冲区搬运的路径。选择经过 L1，主要是为了让同一份数据有机会被多次送入 L0。

![Cube 与操作数存储。华为 CANN 9.1.0 [Basic Architecture，图 3][src-cube] [[4]](#ref-4)](images/cube.png){#fig-npu-cube .lightbox}

右边的 L0C 还有一个不容易从单向箭头读出的作用。执行累加时，它保存的旧结果又成为输入。用 [0.5 节](../../../00-Overview/05-Models/section.qmd) 的 LLMSys-50B Dense 为例，FFN 的 Up 投影为

$$
X_{M\times6144} W_{6144\times30720}=Y_{M\times30720}.
$$

只取其中 64 行、128 列作为一个输出块 $C$。沿归约维每次取 128 个元素，左块 $A_i$ 与右块 $B_i$ 必须覆盖相同的输入通道区间 $[128i,128(i+1))$。更新次数为 $6144/128=48$，所以

::: {.overflow-auto}

$$
\begin{aligned}
C^{(0)}&=0,\\
C^{(i+1)}&=C^{(i)}+A_iB_i,\quad 0\le i<48,\\
C&=C^{(48)}=\sum_{i=0}^{47}A_iB_i.
\end{aligned}
$$

:::

回到 @fig-npu-cube，把一次更新放到图中的硬件路径上。输入用 BF16，累加用 FP32。这里的 $64\times128$ 和归约长度 128 是教学分块。若仅按前述 $16^3$ 的几何粒度分解，一轮包含 $(64/16)(128/16)(128/16)=256$ 次小块更新，不能由此推出实际指令数或周期数。

沿 @fig-npu-cube 的两条输入箭头，L1 把 $64\times128$ 的 $A_i$ 送到 L0A，把 $128\times128$ 的 $B_i$ 送到 L0B。两块分别为 16 和 32 KB。从 L0A、L0B 再读给 Cube 的仍是这 48 KB，统计 L1 出口流量时只计一次。

右侧 L0C 的 $64\times128$ 个 FP32 部分和占 32 KB。第二轮直接在 $A_0B_0$ 上加 $A_1B_1$，此后每轮只换左右输入。第 48 轮结束，Fixpipe 才取走结果，按目标格式写出。

若每轮都写出部分和、下一轮再读回，48 轮之间就多出 $47\times2\times32=3008$ KB 的逻辑流量，超过两组输入各装入一次的 $48\times(16+32)=2304$ KB。两种方案都要写最终结果，差额中不重复计入。

### Vector 与 Unified Buffer

把乘法换成 $QK^\top$，归约结束后，分数还要做 Softmax。@fig-npu-vector 中高亮区域移到了下方的 AIV。MTE2 把输入送入 UB，Vector 从 UB 取数、运算，再把向量结果放回 UB，必要时由 MTE3 写回 GM。华为的向量访问说明 [[4]](#ref-4) 还规定了起始地址和操作长度的对齐要求。即使有效元素数相同，连续的一行与分散在多行中的一列也未必能用同样的代价取出。

![向量指令与 UB。华为 CANN 9.1.0 [Basic Architecture，图 4][src-vector] [[4]](#ref-4)](images/vector.png){#fig-npu-vector .lightbox}

以一行有效分数 $x$ 为例，稳定形式的 Softmax 为

::: {.overflow-auto}

$$
\begin{aligned}
m&=\max_j x_j, & e_i&=\exp(x_i-m),\\
\ell&=\sum_j e_j, & p_i&=e_i/\ell.
\end{aligned}
$$

:::

从 UB 取出一行后，多个 lane 可以并行做比较。但在得到全行最大值之前，任何一个 lane 都不知道自己应该减去多少。@fig-npu-reduce 让八个 lane 各持有一个输入。相邻两路先得到 $3,7,5,6$，再合并成 $7,6$，最后得到 7。底部的广播把这一个数送回所有 lane，减法和指数计算才共享了同一基准。

![八路最大值归约和结果广播。三级二叉树为教学结构，实际归约宽度和级数随实现而变](images/reduce.png){#fig-npu-reduce}

指数计算结束后还要再归约一次，这一次用加法代替比较。求出 $\ell$ 后，一行只需形成一个倒数，便可广播给各 lane 做乘法。若一行分成多批处理，局部最大值还需要再合并。若保存不下所有 $e_i$，硬件就要重新取数或重算。于是一次 Softmax 同时消耗 UB 读写带宽、跨 lane 交换能力、函数求值吞吐和同步时间。

把几种常见向量运算放到这条路径上，差别主要出现在能否让每个元素独立结束计算。

::: {.table-responsive}

| 运算 | 主要输入与操作 | 局部依赖 | 主要硬件压力 |
|---|---|---|---|
| Residual Add | 两个向量，$x_i+y_i$ | 元素独立 | 两路读、一路写 |
| SiLU | 一个向量，$x_i\sigma(x_i)$ | 元素独立 | Sigmoid 求值与乘法 |
| RMSNorm | 输入和缩放权重 | 平方和、均值、Rsqrt 后广播 | 归约与原输入保留 |
| Softmax | 分数向量 | 最大值和指数和两次归约 | 归约、函数求值、临时数据 |
| Transpose | 矩阵块，交换行列位置 | 源、目标位置映射 | bank 冲突、跨通道交换与重排 |

:::

以 1024 个 BF16 元素的 Residual Add 为例。两路输入都从 UB 读，输出也按 BF16 写回 UB，每个元素只做一次加法。忽略填充和额外拷贝，在 UB 这个边界上有

$$
\begin{aligned}
Q&=1024\times(2+2+2)=6144\ \mathrm{B},\\
I&=1024/6144=\tfrac16\ \mathrm{FLOP/B}.
\end{aligned}
$$

向量单元每多完成一次加法，就要多读 4 B、多写 2 B。若读端口已经饱和，增加 ALU 也拿不到更多成对的输入。Transpose 甚至可以不做浮点运算，只改变元素排列就可能让连续访问变成跨步访问。

例如 RMSNorm 的比例因子为 $(\sum_i x_i^2/d+\epsilon)^{-1/2}$。若能在 UB 中保留原输入，就可以等因子算完再读同一行做缩放。SiLU 的前半行则可以在后半行尚未到达时完成。两者拥有相同的输入形状，能够提前释放的缓冲空间却不同。

### Cube 与 Vector 的数据通路

现在把两个单元接起来。Cube 已经把分数写进 L0C，Vector 需要从 UB 读取。判断两者能否直接交接，最简单的办法是从 L0C 出发，沿每一条允许的写出路径找 UB，再反过来查 UB 能否把结果送到下一次 Cube 计算的输入端。

在耦合架构的 @fig-npu-coupled 中，从 L0C 向下就能到同核 UB。Vector 在 UB 上读写，结果还可经 MTE3 送回 L1，再装入矩阵操作数缓冲区。即使数据全程留在一个核内，两次交接也会占用局部存储的端口。

换成 Atlas A2 训练系列，把 @fig-npu-cube 的矩阵出口与 @fig-npu-vector 的向量入口对照起来看。AIC 的结果输出引擎 Fixpipe 可以从 L0C 取数，按支持的方式完成格式或精度处理，再写到 GM 或 L1。写回 L1 适用于矩阵侧继续消费的情形。如果下一步在 AIV 上执行，L1 对它并不等同于 UB。此时典型的数据路径为

::: {.overflow-auto}

$$
\begin{aligned}
\mathrm{GM}&\to\mathrm{L1}\to\mathrm{L0A/L0B}\to\mathrm{Cube}
\to\mathrm{L0C}\to\mathrm{Fixpipe}\to\mathrm{GM},\\
\mathrm{GM}&\to\mathrm{UB}\to\mathrm{Vector}\to\mathrm{UB}\to\mathrm{GM}.
\end{aligned}
$$

:::

第二行的终点又是下一轮矩阵输入的起点。GM 是全局地址空间。一次对同一地址先写后读，可能在片上缓存中完成交接，也可能在读之前已经发生替换。@fig-npu-cube 左侧把 L2 Cache 单独画出，正好提醒我们，不能从一条 GM 箭头直接推断 HBM 控制器收到了多少字节。

如果向量侧紧接着就要消费矩阵结果，能否省去写回 GM 再读出的过程？在支持局部直传的分离架构上，华为文档 [[5]](#ref-5) 给出了一条更短的路径。如 @fig-npu-fixpipe 所示，L0C 中的结果可以经过底部的处理流水直接送入 UB。这样，搬运途中还可以完成部分后处理。

![矩阵结果输出时的转换、激活和写出路径。华为 CANN 9.1.0 beta2 [《Fixpipe》功能说明示意图][src-fixpipe] [[5]](#ref-5)](images/fixpipe.png){#fig-npu-fixpipe .lightbox width=100%}

左侧的 Fixpipe Pre 画出了 CONV（Quant_PRE）和激活单元。右侧的 Fixpipe Post 还有 Eltwise、激活、Quant_POST 和 Transform Unit。再看上方的支路，L1 可以为 Fixpipe Buffer 提供参数，另一条支路可经 AntiQuant 进入逐元素处理。图中的 Fixpipe Buffer 是参数存储，不能把它和整条执行流水混为一谈。

例如，若消费者只需要较窄的数据类型，且目标路径支持相应转换，就可以在送出结果时完成精度转换，省去先存一份宽结果、再由 Vector 读出转换的往返。类似地，支持的 ReLU 或 NZ 到 ND 的布局转换可以随输出完成。Softmax 仍要合并整行的信息，图里的逐元素处理无法单独完成这项归约。

图中通往 UB、再从 UB 返回 L1 的虚线有版本限制。文档明确限定这组接口仅在 NPU_ARCH 351x 上支持。结合 Ascend 950PR/950DT 的通信说明 [[6]](#ref-6)，满足条件时，正向可以从 L0C 经 Fixpipe 进入目标 UB，反向从 UB 到 L1，再装入 L0A 或 L0B。两种方向各有约束，既不能把这条路径套到 Atlas A2 训练系列上，也不能假定图中的所有处理单元可以同时启用。

看一个完整的 Attention 例子。为看清两次交接，取一个 head，使用 64 个 query、128 个 key，令 key 和 value 的维度均为 128。这是独立教学形状，LLMSys-50B 中 Gated GQA 的 head 维度为 256。假设这 128 个 key 覆盖每行的完整归一化范围，省略缩放和掩码，得到

::: {.overflow-auto}

$$
\begin{aligned}
Q&\in\mathbb R^{64\times128},\qquad K,V\in\mathbb R^{128\times128},\\
S&=QK^\top,\qquad P=\operatorname{Softmax}_{\mathrm{row}}(S),\\
O&=PV=\operatorname{Softmax}_{\mathrm{row}}(QK^\top)V.
\end{aligned}
$$

:::

第一次 Cube 运算形成 FP32 的 $S$，共 $64\times128\times4=32$ KB。Vector 逐行归一化后，把 $P$ 转为 BF16，共 16 KB。第二次 Cube 运算从左侧取 $P$、从右侧取 $V$，输出又是一个新的累加块。两次矩阵乘之间，数据形状没有改变，数值含义、精度和存储位置都变了。

沿 @fig-npu-fixpipe 追踪两次交接。若分数和概率都经 GM 中转，生产者各写一次，消费者各读一次，则

::: {.overflow-auto}

$$
Q_{\mathrm{GM}}=
\underbrace{32+32}_{S\text{ 写、读}}+
\underbrace{16+16}_{P\text{ 写、读}}
=96\ \mathrm{KB}.
$$

:::

两条直传路径都可用时，这两项 GM 流量可以降至零。跨单元仍需交付 $32+16=48$ KB 的有效数据，UB 内部读写、L1 到 L0 的装载、对齐填充和同步都还在。96 KB 是逻辑读写差额。要知道 L2 实际处理多少请求、HBM 少传了多少字节，需要分别观察对应层次的读写计数，还要把 $Q,K,V,O$ 和其他并发访问分开。

@fig-npu-split 的源矩阵为 $48\times32$，按 $16\times16$ 分块。单目标模式送往一个 UB，双目标模式可沿 $N$ 切为两个 $48\times16$，或沿 $M$ 切为两个 $24\times32$。图中的 stride 表示地址间距，着色区域才是有效载荷。

![相同的源矩阵分别按列、按行送入 UB0 和 UB1。华为 CANN 9.1.0 beta2 [《Fixpipe》图 2][src-split] [[5]](#ref-5)](images/split.png){#fig-npu-split .lightbox width=100%}

双目标分发还受处理模式约束。上述 Fixpipe 文档的双目标控制项仅支持普通搬运或 NZ2ND 场景，不支持随路处理。按 Ascend 950PR/950DT 的直传拆分约束 [[6]](#ref-6)，L0C 到 UB 的这两种拆分均要求 32 位元素，按行拆要求有效行数为偶数，按列拆要求有效列数为 32 的整数倍。反向 UB 到 L1 需另查对应维度的 32 B 对齐条件。不能从正向拆分合法直接推断反向布局也可用。

把 @fig-npu-split 的源矩阵换回 $64\times128$ 的 FP32 分数块，两种拆法都给每个 AIV 送入 16 KB。沿行切，每侧拿到 $32\times128$ 个元素，可独立完成 32 行 Softmax。沿列切，每侧拿到 $64\times64$ 个元素，若各自归一化再拼接，每行概率和就成了 2。

后一种情况为什么多出同步？设半行 $h\in\{0,1\}$ 的最大值为 $m_h$，局部指数和为 $\ell_h=\sum_{j\in h}\exp(x_j-m_h)$。把两个局部基准换成全行基准，可得

::: {.overflow-auto}

$$
m=\max(m_0,m_1),\qquad
\ell=e^{m_0-m}\ell_0+e^{m_1-m}\ell_1.
$$

:::

每个核都要获得合并后的统计量，才能用 $e^{x_i-m}/\ell$ 形成自己那半行的概率。两种拆法向每个 UB 传入了相同的 16 KB，按列切却多出跨核归约和结果通知。若长上下文的一行跨越多个 key 分块，同样需要合并统计量。已经乘过 $V$ 的局部加权和也要按相同基准重标定。由此可见，存储可达性决定能走哪条路，归约方向决定到达以后还要等谁。

### 指令控制与异步计算流水

当 Cube 正在计算当前块时，能否同时搬入下一块、送走上一块的结果？这取决于三个操作能否独立推进。如 @fig-npu-queues 所示，橙色虚线从指令缓存（ICache）通向 Scalar，再分叉到不同的执行队列。标量指令可以直接执行，其他指令由 Scalar 分发到相应的指令序列。AIC 一侧有 Cube、Fixpipe、MTE1 和 MTE2，AIV 一侧有 Vector、MTE2 和 MTE3。华为的指令分类说明 [[4]](#ref-4) 指出，同一序列按进入顺序执行，不同序列可以并行推进。与 GPU 从就绪的 Warp 中选择指令相比，这里更容易直接看到哪个引擎的队列在等数据。

![指令缓存、标量控制与分类指令序列。华为 CANN 9.1.0 [Basic Architecture，图 7][src-queues] [[4]](#ref-4)](images/queues.png){#fig-npu-queues .lightbox}

指令进了队列，不代表输入已经可读。以第 $i$ 块为例，MTE2 完成输入搬运后发出就绪事件，依赖这份数据的后续装载才可以开始。MTE1 把操作数放好后，Cube 才能使用相应的 L0A 和 L0B。若下一块使用另一套槽位，MTE 可以在 Cube 忙时提前搬入。若复用同一套槽位，搬运一侧还要等 Cube 结束读取。

输出侧有一组对称的约束。Cube 完成最后一次累加后通知 Fixpipe，Fixpipe 读完才能释放这块 L0C。如果结果写出变慢，下一块即使已经取齐输入，也可能因没有输出槽而停下来。对于跨核交接，还得分别保证生产者已写好、消费者已读完。通信说明 [[6]](#ref-6) 中的数据就绪通知与槽位释放就是这两个方向的依赖。一个序列等待期间，其他没有依赖且有可用端口的序列仍可工作。

因此，沿 @fig-npu-queues 排查一次 Cube 空闲，要分别确认输入是否就绪、下一个 L0C 槽位是否释放、相应事件是否送达。即使三者都满足，同一存储 Bank 的端口竞争仍会推迟访问。

**实验一**取 $n$ 个彼此独立的分块乘法，每块输入 48 KB、输出 32 KB。输入、计算与输出的教学用时分别为 $a=3,b=5,c=2$。这些任务不共享部分和，区别于前面连续累加同一个 $C$ 的 48 轮。

沿 MTE2、MTE1、Cube 和 Fixpipe 的路径，把输入槽保留到 Cube 读完，把输出槽从计算开始保留到 Fixpipe 写完。这里的时间单位只表示阶段相对长度。

严格串行时，每次都等上一块写完才启动下一块。若三个引擎各自独立且缓冲充足，第一块仍需走完三段，此后每隔最慢阶段的时间就可以交付一块。因此

::: {.overflow-auto}

$$
\begin{aligned}
T_{\mathrm{serial}}&=n(a+b+c),\\
T_{\mathrm{pipe}}&=a+b+c+(n-1)\max(a,b,c),\\
\lim_{n\to\infty}\frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}}
&=\frac{a+b+c}{\max(a,b,c)}.
\end{aligned}
$$

:::

下方实验按事件逐块排程。输入槽从开始加载一直占用到计算结束，输出槽从开始计算一直占用到写回结束。双缓冲时，偶数块与奇数块交替使用两个槽。先看 8 块的两条时间线，再把每侧槽位切换为 1，观察计算引擎中间的空档。

<iframe src="labs/pipeline.html" title="输入与输出槽位、流水排程和分块加速比" width="100%" height="1120" style="border:0"></iframe>

[独立打开分块流水实验](labs/pipeline.html)

默认配置下，第一块在时刻 10 完成，最后一块在时刻 $10+7\times5=45$ 完成。相对于串行的 80，加速比为 $1.78$ 倍。第一块加载所用的 3 个单位没有前序计算可以遮住，末块后面的 2 个单位也没有后续计算与它重叠。所以只有随着块数增加，曲线才逐渐逼近 2 倍。

单缓冲时，上一块计算结束，下一块的输入搬运就可以和上一块的输出搬运同时进行，但必须等两者都结束才能再次计算。此时稳态间隔为 $b+\max(a,c)=8$，八块共需 66。双缓冲把有效存储需求从 80 KB 提高到 160 KB，换来了输入提前准备和输出延后释放的自由。实际硬件还要分别检查各个 Buffer 能否放下两份数据。

双缓冲消除了等待同一槽位释放造成的部分空档，不能替代归约、事件通知，也不能给慢速引擎增加吞吐。最后把三段都调为 3。独立引擎的理想加速比趋近 3 倍。如果读和写共享一个无法双向并行的端口，每块仅搬运就需要 $a+c=6$，周期下界变成 $\max(b,a+c)=6$，加速比上限降至 1.5 倍。此时即使再加一套槽位，也不会增加端口每拍能传输的字节数。

## Google TPU 架构

在昇腾上，沿 L0C、UB 和 L1 追踪结果，能看到矩阵和向量之间的交接边界。换到 Google TPU，第一代芯片把权重、激活和部分和的分工直接画在芯片布局里。到了面向训练的 TensorCore，观察点又移到了矩阵单元和向量单元共同使用的数据通路上。

### TPU v1 与矩阵计算架构

矩阵阵列每拍都要用到激活和权重。若两者都从服务器经 PCIe 送入，阵列很快就会受限于同一条输入链路。Jouppi 等人 [[7]](#ref-7) 介绍的 TPU v1 将这两路数据分开。如 @fig-npu-vone 的 (a) 所示，host 经 PCIe 送来的激活可以保存在片上 Unified Buffer 中，权重则由独立的 DDR3 存储系统经 Weight FIFO 送入矩阵单元。

![TPU v1 的逻辑框图与芯片面积分布。Jouppi 等，[In-Datacenter Performance Analysis of a Tensor Processing Unit，ISCA 2017，图 1、2][src-tpu-v1] [[7]](#ref-7)](images/tpu-v1.png){#fig-npu-vone .lightbox}

(a) 中的三个带宽数字对应不同的复用范围。host 经 PCIe 接口传输数据，图上标为 14 GB/s。DDR3 到 Weight FIFO 的权重路径为 30 GB/s。片上 Unified Buffer 一侧经 Systolic Data Setup 向矩阵单元供给激活，带宽为 167 GB/s。host 一次传入的激活可以留在片上供后续层使用，后面两条路径也不必每次都向 host 重新取数。

权重入口只有 30 GB/s，为什么能配合 167 GB/s 的片上供数？Weight FIFO 提前排好下一块权重，当前权重装入阵列后，可以接连与多行激活相乘。若每换一行激活都要从 DDR3 装入一整块权重，FIFO 很快就会耗尽。复用降低了对外部权重带宽的持续需求，FIFO 则吸收短时的到达波动。小批量下复用次数不足，权重装载仍然会让阵列停下来。

这种复用需要付出芯片面积的代价。(b) 中黄色的矩阵单元占芯片面积的 24%，蓝色的 24 MB Unified Buffer 占 29%，仅这一块激活存储就比整个乘加阵列大。其下方还有占 6% 的 Accumulators。两处蓝色存储有不同的写入者。矩阵单元把部分和交给累加器，激活流水从累加器取出结果，做非线性或其他后处理，再把可供下一层读取的数据写进 Unified Buffer。这里的 Unified Buffer 服务于第一代 TPU 的激活复用，与昇腾向量侧同名存储的接口并不相同。

板卡每接收一批激活，阵列内部就要完成许多轮局部累加。@fig-npu-vboard 的 (a) 是接入服务器的 PCIe 板卡，(b) 展开了芯片内的脉动阵列。激活沿 Data 箭头横向流过已经装好权重的乘加单元，部分和则沿列向下传递。每列末端的加号把本轮结果加到下方小存储块里保留的旧值上，这些存储块就是前图中的累加器。

![TPU v1 板卡与脉动阵列输出端。Jouppi 等，[In-Datacenter Performance Analysis of a Tensor Processing Unit，ISCA 2017，图 3、4][src-tpu-board] [[7]](#ref-7)](images/tpu-board.png){#fig-npu-vboard .lightbox}

这套设计使用 $256\times256$ 个 8 位整数乘加单元。在持续供数的条件下，每拍可产生一组 256 元素的部分和。每个位置以 32 位累加，4096 组这样的状态需要

$$
4096\times256\times4\ \mathrm{B}=4\ \mathrm{MB}.
$$

如果每一组部分和刚产生就写回外部存储，每拍需要写 1024 B，下一段归约还要取回旧值。把 4 MB 留在阵列出口，使一次完整输出能跨多次权重装载累加，也使激活单元可以等一块数据真正完成后再消费它。面积图中的蓝色区域由此减轻了外部存储的带宽压力。

### TensorCore 与 MXU

现代 TPU 把执行矩阵、向量和标量操作的一组资源称为 TensorCore。Google 的架构文档 [[8]](#ref-8) 把矩阵乘单元（Matrix Multiply Unit，MXU）列为其中的一个组成部分。在 NVIDIA GPU 的语境中，Tensor Core 通常指 SM 内执行矩阵运算的专用资源。比较两者的数量前，先要看清这个名字包含了哪些硬件。

Austin 等人 [[9]](#ref-9) 的 @fig-npu-tc 用灰色边框标出了 TensorCore。左上方 Scalar Unit 控制指令执行，左侧中部的向量处理单元（Vector Processing Unit，VPU）与下方 MXU 交换数据。右侧两片蓝色存储分别是标量存储 SMEM 和向量存储 VMEM。红色双向箭头只跨过 HBM 与 VMEM 这一层边界，不能把这里的带宽当作 MXU 内部每拍取操作数的速度。

![TensorCore 的功能划分和 HBM 接口。Austin 等，《How to Think About TPUs》2025，[TensorCore 原图][src-tensorcore] [[9]](#ref-9)](images/tensorcore.png){#fig-npu-tc .lightbox}

先把注意力放在 MXU 的出口。@fig-npu-wave 左边把蓝色右操作数（RHS，权重）和红色左操作数（LHS，激活）画在一起，右边单独画出同一阵列的输出。权重从上方分批装入，最先用到的权重到位后，激活就可以从左侧进入。两者相遇的地方做乘加，新的部分和向下传给后续位置。

![输入波前与输出流的相对位置，左右是同一 MXU 的两个视图。Austin 等《How to Think About TPUs》2025，[附录 B 阵列输出动画原图][src-systolic-array2] [[9]](#ref-9)](images/systolic-array2.gif){#fig-npu-wave width=55% .lightbox}

当 @fig-npu-wave 标出 $\mathrm{Out}(0,0)$ 时，右下角还在累加。每个位置用完旧权重后即可准备下一组。沿 @fig-npu-flow 看，LHS0 和 RHS0 产生 Out0，只要供数及时、旧位置已经释放、输出端能接收，下一组装载就能与上一组结果送出重叠。

![连续三组左右操作数与对应的结果流。Austin 等《How to Think About TPUs》2025，[附录 B 连续矩阵流水原图][src-systolic-array-pipelining] [[9]](#ref-9)](images/systolic-array-pipelining.png){#fig-npu-flow width=78% .lightbox}

从 v4、v5p 的 $128\times128$ 到 v6e、TPU7x 的 $256\times256$，MXU 的阵列边长发生了变化。先用一个简单模型估算这项变化的几何代价。假设正方形阵列边长为 $P$，每个位置每拍做一次 MAC，乘和加各算一次运算，所有位置持续有效，则

$$
N_{\mathrm{MAC}}=P^2,\qquad F_{\mathrm{cycle}}=2P^2.
$$

两条边每拍各送 $P$ 个 BF16 元素，入口需要 $4P$ B/拍，一个 FP32 输出块占 $4P^2$ B。边长从 128 增至 256，供数从 512 增到 1024 B/拍，输出却从 64 增到 256 KB。阵列增加了空间复用，也延长了 [5.3 节](../03-ParallelDataflow/section.qmd#波前怎样穿过阵列)中的填排时间。

真实 MXU 的每拍运算量还需要另一个参数。若每个阵列位置平均每拍可执行 $\rho$ 次指定精度的乘加，峰值就是 $2\rho P^2$。Google [[8]](#ref-8) 给出的 v6e 和 TPU7x 口径为每个 $256\times256$ MXU 每拍 128K 次 BF16 **乘加**。用 Scaling Book [[9]](#ref-9) 中 TPU7x 的发射节奏复算，一次 $[8,256]$ 乘 $[256,256]$，每四拍完成一份，平均每拍 $8\times256\times256/4=131072$ 次乘加，即 262144 FLOP。这里等效的 $\rho=2$，它刻画的是按公开吞吐折算的平均倍率，无法反推单个物理 PE 内有几套乘法器。

还有一个常被忽略的条件。若硬件沿归约维 $K$ 和输出列 $N$ 按 $P$ 对齐，尾部补零，且没有其他任务填补空位，那么仅这两维的有效比例为

::: {.overflow-auto}

$$
\eta_{K,N}=\frac{KN}{\lceil K/P\rceil P\,\lceil N/P\rceil P}.
$$

:::

对 $K=N=128$ 的小块，$P=128$ 时比例为 1，$P=256$ 时只有 $1/4$。这里只比较填充浪费，没有计入供数停顿和流水气泡。更大的阵列能否提高有效吞吐，要看输入形状能否提供更多彼此独立的有效乘积。

### 向量计算与片上存储

从 HBM 读到一个分块之后，还需要区分“数据已经在核心里”和“下一条指令可以使用它”。JAX 的 TPU 硬件说明 [[10]](#ref-10) 描述了 DMA 在 HBM 与 VMEM 间搬运分块、向量指令从 VMEM 装入寄存器的过程。标量存储（Scalar Memory，SMEM）存放标量侧使用的数据，例如间接寻址所需的索引。VMEM 则是靠近向量和矩阵计算的数据暂存空间，能显式保留将被反复访问的分块。

在 @fig-npu-pointwise 中，跟着红、绿两片输入从底部 HBM 进入 VMEM，再向上装入向量寄存器（Vector Register，VREG）。向量单元消费两个输入片段，蓝色的结果经寄存器和 VMEM 分批返回 HBM。观察第一批结果开始写回时尚未处理的输入，便能看出，计算只需等到本批操作数就绪，无需等整张张量到齐。原动画演示的是逐元素乘法，不能从中读出矩阵乘或完整 Attention 的周期数。

![逐元素乘法中输入与结果分批移动。Austin 等《How to Think About TPUs》2025，[逐元素乘法动画原图][src-pointwise-product] [[9]](#ref-9)](images/pointwise-product.gif){#fig-npu-pointwise .lightbox width=82%}

谁在推动这些数据移动？按 Scaling Book 附录 A [[9]](#ref-9) 描述的 TPU7x 组织，一个标量核心取指、分发指令，并协调一个 VPU、两个 MXU、两个跨通道单元（Cross-Lane Unit，XLU）和多个 DMA 引擎。每个核心每拍至多创建一个 DMA 请求。这个限制作用在发起端，先前发出的请求仍可以在传输。把同样的数据拆成大量小请求，就可能在用满传输带宽之前先耗尽发起能力。

VPU 以二维 SIMD 方式组织计算。一个 FP32 向量由 8 个 sublane 和 128 个 lane 构成。同一个 lane 内有 8 个位置，128 个 lane 并排执行。两个同形向量做加法时，各位置从两个输入寄存器取出对应元素就能计算。即便 1024 个位置都在做加法，也没有一个位置需要等待邻居的计算结果。

换成归约，求和方向就很重要。沿 8 个 sublane 求和，可以在同一 lane 内按 4、2、1 的距离重排，再做三轮加法。沿 128 个 lane 求和，数据必须跨 lane 交换，涉及 XLU 等共享资源。相同数量的元素，仅仅换了归约轴，指令依赖和占用的执行单元就变了。

::: {.table-responsive}

| 任务 | 数据依赖和硬件分工 |
|---|---|
| Add、Mul、逐元素比较 | VPU 的 ALU 使用同位置操作数，结果仍分布在各位置 |
| SiLU | 各元素独立求值和相乘，不需要其他 lane 的行统计量 |
| 同一 lane 内的归约 | sublane 间重排，再由 VPU 比较或相加 |
| 跨 lane 的最大值或求和 | XLU 等资源合并不同 lane 的值，再将统计量供各位置使用 |
| 转置与重排 | 取决于源、目标布局，可能发生跨 lane 交换或经过局部存储 |

:::

回到 $64\times128$ 的分数块。若 128 列正好沿 lane 维排布，一份 $8\times128$ 的向量覆盖 8 个完整行。逐元素比较两份向量，只能得到 1024 个位置各自的较大值。Softmax 需要的是 8 个行最大值，因此还得横跨 128 个 lane 合并。减去最大值和求指数后，行求和会再次使用跨 lane 资源。RMSNorm 的平方运算可以在各位置独立执行，平方和同样需要跨越分散特征的那些 lane。

**矩阵结果何时对向量侧可见？** JAX 对矩阵结果取回 [[11]](#ref-11) 和结果 FIFO [[12]](#ref-12) 给出了两种可观察的硬件语义。沿归约维继续更新时，未完成的部分和属于矩阵侧的累加状态。走指定累加器的路径时，如果 MXU 尚未算完，取回操作会等待。取回结果后，该累加器清零。在支持结果 FIFO 的平台上，还存在从所选 MXU 的结果队列按顺序取出完成结果的路径。

这两种机制区分了三个时刻。阵列正在累加时，部分和不必每次都写入通用 VREG。完成矩阵运算后，消费者仍要通过相应的结果出口取得数据。到了向量指令可以消费的阶段，分数片段才按向量布局参与归约，暂时用不到的片段可以存入 VMEM。公开语义没有给出所有代际内部寄存器的物理连线，也不能把两种取回机制拼成所有 TPU 都要依次经过的两个阶段。

**VMEM 每拍能供应多少数据？** 用 Scaling Book 附录 A [[9]](#ref-9) 的 TPU7x 单核配置，可以同时算出两件事。寄存器能容纳多少份数据？将这些数据装入或写回需要多少拍？

::: {.table-responsive}

| 单核资源 | 数量或上限 | 对应的有效载荷 |
|---|---:|---:|
| 单个 32 位 VREG | $8\times128$ 个位置 | $8\times128\times4=4096$ B |
| 全部 VREG | 64 个 | 256 KB |
| VMEM 装入 | 最多 3 个 VREG/拍 | 12 KB/拍 |
| VMEM 写回 | 最多 2 个 VREG/拍 | 8 KB/拍 |
| 读写合计 | 最多 4 个 VREG/拍 | 16 KB/拍 |
| 矩阵及跨通道资源 | 2 个 MXU、2 个 XLU | 分别处理矩阵运算和跨通道操作 |

:::

设每拍装入 $R$ 份、写回 $W$ 份完整寄存器，需要同时满足 $R\le3$、$W\le2$ 和 $R+W\le4$。所以 3 读 1 写、2 读 2 写都能达到聚合上限，3 读 2 写却超出了总配额。若只从 VMEM 装入 32 KB 分数，8 份寄存器至少需要 $\lceil8/3\rceil=3$ 拍。若同时还要写回 8 份等宽结果，总访问数给出的下界就升到 $\lceil16/4\rceil=4$ 拍。这里仅统计传输资源，实际依赖和启动延迟可能使时间更长。

按相同的容量单位，$64\times128$ 个 FP32 分数占 8 份 VREG，若保留等长的指数结果就再占 8 份。得到 BF16 概率后，在支持紧密打包的布局下，16 KB 的有效载荷相当于 4 份 VREG。行统计量和预取数据还要另占位置。

这说明了重用和并行之间的矛盾。让更多分数留在寄存器中，可以减少对 VMEM 的往返。让更多输入块同时在途，有机会把 DMA 隐藏在 MXU 运算后面，却也会挤占相同的局部资源。寄存器压力过大时，中间量可能暂存到 VMEM。只要 VMEM 仍容得下，就不能把这一次寄存器溢出计成 HBM 访问。

回到两种硬件的对照。在 Atlas A2 的例子中，主要问题是将 AIC 的结果经 GM 交给 AIV 要等多久。在这个 TensorCore 的例子中，VPU 和 MXU 通过向量寄存器通路交换数据，主要问题变成哪些片段能在下一次消费前留在寄存器或 VMEM。两者的 Softmax 数学形式相同，决定等待时间的存储边界已经变了。

### 从 TPU v4 到 TPU 8t、8i

把视野从一个核心扩展到整颗芯片，首先会碰到矩阵阵列不擅长的访问。TPU v4 论文 [[13]](#ref-13) 描述了每芯片两个 TensorCore、每个 TensorCore 四个 $128\times128$ MXU 和一个 VPU 的配置。对于稠密投影，一块权重可以连续服务多行输入。Embedding 查表却要先读索引，才能知道下一次访问哪个地址，大量小块 gather 和 scatter 难以保持相同的阵列利用率。

从 TPU v2 开始，Google 就为 Embedding 这类负载引入了 SparseCore，随后在 v3 和 v4 上继续改进。@fig-npu-sc 左侧的 Sequencer 和 Dispatch 沿红色箭头分发控制信息，蓝色区域是 16 个计算 tile，黄色部分则是跨通道的专用单元。与 TensorCore 围绕大块矩阵供数不同，这里首先要让许多互不连续的小请求同时在途。

![SparseCore 的控制分发、分片存储与跨通道单元。Jouppi 等，[TPU v4，ISCA 2023，图 7][src-sparsecore] [[13]](#ref-13)](images/sparsecore.png){#fig-npu-sc .lightbox}

沿一个蓝色 tile 看，Fetch 从关联的 HBM 通道取回数据，放入 2.5 MB 稀疏向量存储（Spmem）中属于这个 tile 的分片。每个 tile 能保持多笔未完成的访问，由 8 路 SIMD 的 scVPU 处理取回的短向量，Flush 负责写回。需要跨分片处理时，Sort、Sparse Reduce、Fork、Concat 和 DMA 等单元可以在 16 个 bank 上协作。图中最右侧的 ICI 还把访存问题延伸到了其他芯片。

一次查表要先根据索引定位行，再取回对应向量。即使再增加一倍矩阵乘加资源，也无法提前知道下一行的地址。论文中 SparseCore 约占芯片面积和功耗的 5%。论文图 9 的推荐模型对照中，将 Embedding 放到 CPU 内存后，TPU v4 的性能下降到原来的约 $1/5$ 至 $1/7$。这个差距包含存储位置、带宽和专用处理能力的共同影响，不能照搬给稠密矩阵乘。

查表和矩阵乘有了各自的执行单元，还会互相拖慢吗？在 Google 第八代 TPU [[14]](#ref-14) 中，8t 面向大规模预训练。@fig-npu-eightt 中央 TensorCore 的蓝色 VPU + Vmem 两侧连接 MXU 和 XLU。向下看，TensorCore 和左侧的 SparseCore 都接入横向的 Memory and DMA Interconnect，再经下方的控制器访问 HBM3E，向右则可到达芯片间互联 ICI。

![TPU 8t 的逻辑芯粒、HBM3E 控制器与互联芯粒。Google Cloud，《Inside the eighth-generation TPU: An architecture deep dive》2026，[ASIC 原图][src-tpu8t] [[14]](#ref-14)](images/tpu8t.png){#fig-npu-eightt .lightbox}

在 8t 的这组 TensorCore 内，两侧的 MXU 执行矩阵计算，XLU 服务跨 lane 交换，中央的 VPU 和 Vmem 为向量计算和局部数据复用提供资源。沿下方六个 HBM3E 控制器向上追踪，多路请求最终都要经过中间的存储互联。假如预训练中的一次查表与一次大矩阵乘同时取数，SparseCore 可以独立处理索引，两个任务是否都能按时拿到输入，仍取决于共享的数据路径。扩大计算资源与保持供数能力需要一起设计。

在后训练和高并发推理中，生成下一个 token 还可能要等多个核心汇总本轮结果。即使每个核心都提前算完了自己的部分，归约没完成，下一步也无法开始。如 @fig-npu-eighti 所示，8i 的两组 TensorCore 各自接入存储与 DMA 互联，右侧芯粒中标为 SC-CAE 的集合通信加速引擎（Collectives Acceleration Engine，CAE）则为这类反复出现的汇总操作提供了专用通路。

![TPU 8i 的双 TensorCore 与 CAE 协作路径。Google Cloud，《Inside the eighth-generation TPU: An architecture deep dive》2026，[ASIC 原图][src-tpu8i] [[14]](#ref-14)](images/tpu8i.png){#fig-npu-eighti .lightbox}

沿 @fig-npu-eighti 的绿色连线看底部的放大图，TN1、TN2 各有一组 TC，两组都连接到下方芯粒上的同一个 SC-CAE。这里要分清两种归约。一个核心内横跨 lane 求行和，用的是前面讨论的向量和跨通道资源。若参与归约的局部结果已经分布在不同核心，就必须等相应的数据到达汇合点。CAE 专门承担这类集合操作中的聚合与同步。即使归约本身很快，最后一份输入晚到仍会推迟结果可用的时刻。

对照 [5.1 节的双 Roofline](../01-ChipWorkloads/section.qmd#google-tpu-8t-与-tpu-8i)，8t 和 8i 的 FP4 理论拐点分别为 1930 和 1174 FLOP/B。Google [[14]](#ref-14) 还把 8i 的 Vmem 从 128 MB 扩至 384 MB。带宽提高会改变拐点，片上复用则可能减少实际 HBM 流量，使同一个算子的工作点移动。

片上 SRAM 扩大到三倍，某个 head 能驻留的 KV 是否也能扩大三倍？要先限定一组计算实际能访问的存储区域，再扣除同一时刻仍然存活的状态。若各项互不重叠，可用空间为

::: {.overflow-auto}

$$
C_{\mathrm{available}}=C_{\mathrm{SRAM}}-C_{\mathrm{operand}}
-C_{\mathrm{temporary}}-C_{\mathrm{reserved}}.
$$

:::

假设一个计算任务在扣除操作数、归约临时量、预取槽和保留区之后，还能连续使用 8 MB。沿用前面的教学 head，每个位置的 K 和 V 各有 128 个 BF16 元素，合计 512 B。只放这一层、一个 KV head、一条序列时，上限是 $8\times2^{20}/512=16384$ 个位置。若四条序列等分这块空间，每条只剩 4096 个位置。在这个例子中，扩大可用空间可以减少重复装入 KV 的次数，也说明整颗芯片的 384 MB 不能直接换算成单核的上下文长度。

## NPU 的架构设计与性能瓶颈

一块数据走完了矩阵、向量和搬运通路，现在可以反过来做一次架构判断。如果芯片还有面积和功耗预算，把它用来扩展矩阵阵列、增加向量通道，还是多留一些片上存储，哪一种能让下一块结果更早完成？

### 计算单元与存储架构对比

固定同一块 Attention，$S=Q_{64\times128}K^\top_{128\times128}$，$P=\operatorname{Softmax}(S)$，$O=PV$。分数按 FP32 累加，概率按 BF16 交给第二次矩阵乘。第一个约束是**可达性**。沿一行分数，找到谁能读到全部 128 个值、在哪里完成归约、谁能把概率送回矩阵单元。

| 硬件路径 | $QK^\top$ 的结果 | 行归约与 Softmax | $P$ 如何进入 $PV$ |
|---|---|---|---|
| GPU，以 Warp 级 MMA 为例 [[15]](#ref-15) | Tensor Core 更新各线程持有的寄存器片段 | SIMT 线程交换行最大值与指数和，跨 Warp 可用共享内存 | 按下一条 MMA 的片段布局重排，必要时经共享内存交换 |
| 昇腾 Atlas A2 | Cube 累加到 L0C，Fixpipe 写 GM | AIV 搬入 UB，由 Vector 归约 | UB 写回 GM，矩阵侧重新装入 |
| 昇腾 950PR/950DT，满足直传条件 | L0C 经 Fixpipe 直达目标 UB | 沿行切可独立归约，沿列切需合并统计量 | UB 送 L1，再装入 L0A |
| TPU，单个 TensorCore 内 | MXU 结果进入向量侧数据通路 | VPU 处理行内元素，按布局交换并归约 | 重排后的概率经矩阵操作数通路送回 MXU |

沿 [GPU 的片段映射](../04-GPUMicroArch/section.qmd)、@fig-npu-split 和 @fig-npu-tc 分别检查一次交接。GPU 要核对一行分散在哪些线程，昇腾要核对两个 UB 如何分行，TPU 要核对向量布局和寄存器余量。GPU 表中只取寄存器片段方案，使用专用 Tensor Memory 的指令另有读出路径。

只看第一次交接，两种昇腾架构都要在 L0C 中保存 32 KB 的 FP32 分数。直传给两个 AIV 时，每个 UB 各要容纳 16 KB。换到 TPU7x，整个分数块按容量相当于 8 份 4 KB 的 VREG。前者要检查两个目标是否都能及时接收，后者要检查向量侧留给后续操作的寄存器还有多少。

若同时保留 FP32 分数、FP32 指数结果和紧密打包的 BF16 概率，有效数据共 $32+32+16=80$ KB，相当于 20 份 VREG，占单核 VREG 总容量的 $31.25\%$。若按 8 行一组推进，原始分数本身每组只需一份 VREG，消费后就可能复用。这里比较的是假设同时存活的容量，不含对齐、打包和寄存器分配约束。缩小行块会减少同时存活的行，却会增加发起和交接次数。若改为缩小列块，还会把一次完整的行归约拆成多次局部归约。

第二项约束是**同时驻留的容量**。若所有临时量共用一块可任意分配的存储，至少要满足

::: {.overflow-auto}

$$
S_A+S_B+S_C+S_{\mathrm{temporary}}\le S_{\mathrm{available}}.
$$

:::

换到独立 Buffer，就要逐项检查。以投影块为例，输入双缓冲、累加块单缓冲共需 $2(16+32)+32=128$ KB。假设某套教学硬件给 L0A、L0B、L0C 分别分配 48、48、64 KB，总计 160 KB，仍然放不下两份各 32 KB 的右操作数。闲置的累加空间无法借给 L0B。这里甚至还没有计入对齐和布局填充。

第三项约束是**端口和同步**。两条 DMA 指令可以进入不同队列，但若都要在同一组存储 bank 上读写，排队会出现在存储端。反过来，即使物理路径完全独立，Softmax 仍要等到同一行的最大值就绪，才能以共同的基准计算指数。

第四项约束是**资源配比**。若每处理一块数据都要依次经过矩阵、向量和搬运引擎，增加其中一种资源只会缩短它负责的那段时间。阵列粒度还决定同一个逻辑块需要多少条指令、多少填充。把这些条件叠在一起，就能解释同一模型为什么在一种 NPU 上适合保留大块结果，在另一种 NPU 上却可能需要更小的块、更早的交接或不同的归约方向。

### 矩阵算力与系统性能

设一次任务的矩阵工作量、向量工作量和指定接口的传输量分别为 $F_M,F_V,Q$，对应吞吐为 $P_M,P_V,BW$。若把它们看作三个独立阶段，服务时间为

::: {.overflow-auto}

$$
T_M=\frac{F_M}{P_M},\qquad T_V=\frac{F_V}{P_V},\qquad
T_D=\frac{Q}{BW}.
$$

:::

分子分母必须使用相同口径。统计 GM 逻辑读写得到的 $Q$ 不能直接除以 HBM 引脚带宽。向量阶段若包含 Exp、归约和乘法，单个 $P_V$ 需要按相同指令组合校准，或者拆开估算各部分的时间。代入理论峰值只能得到理想服务时间，实际测量还会包含阵列空位、冲突和等待。

对于必须串行执行的一块任务，把未被其他阶段覆盖的同步时间记作 $T_{\mathrm{sync}}$。当矩阵吞吐提高到原来的 $r$ 倍，其他阶段不变时，

::: {.overflow-auto}

$$
\begin{aligned}
T_{\mathrm{serial}}(1)&=T_M+T_V+T_D+T_{\mathrm{sync}},\\
T_{\mathrm{serial}}(r)&=T_M/r+T_V+T_D+T_{\mathrm{sync}},\\
S(r)&=\frac{T_{\mathrm{serial}}(1)}{T_{\mathrm{serial}}(r)}
=\frac{1}{(1-f_M)+f_M/r},\qquad
f_M=\frac{T_M}{T_{\mathrm{serial}}(1)}.
\end{aligned}
$$

:::

若多个分块能够流水执行，问题就变成相邻两个结果至少要隔多久才能完成。每块都要独占矩阵引擎 $T_M/r$，向量和搬运同理，所以稳态周期满足

$$
T_{\mathrm{steady}}\ge \max(T_M/r,T_V,T_D).
$$

这里按硬件资源汇总时间。以 Attention 为例，若 $QK^\top$ 和 $PV$ 共用同一矩阵引擎，每完成一块就必须在它上面工作两次，应取 $T_M=T_{QK^\top}+T_{PV}$。中间插入 Softmax 可以改变这两段在时间线上的位置，却不能消除任何一段占用。只有不同分块能独立推进、缓冲充足且同步可以隐藏，才有机会达到上述下界。这个下界也不包含流水启动和排空，不能直接用它预测单个请求的首块延迟。

**实验二比较资源扩展的收益。** 前四组负载各有 100 个串行时间单位，取下面的教学比例。后两组矩阵占比相同，却把其余时间花在不同的位置。只看矩阵加速曲线，能分辨它们吗？

::: {.table-responsive}

| 教学场景 | Matrix | Vector | 搬运 | 同步 |
|---|---:|---:|---:|---:|
| 大矩阵计算 | 80% | 10% | 8% | 2% |
| 矩阵与向量混合 | 50% | 25% | 20% | 5% |
| 带宽受限 | 20% | 10% | 65% | 5% |
| 向量与归约受限 | 20% | 55% | 20% | 5% |

:::

固定向量吞吐和带宽，把 $r$ 依次设为 $1,2,4,8,16$。串行模型只看 $f_M$，所以两条 20% 曲线完全重合。取 $r\to\infty$，剩余时间比例为 $1-f_M$。即使完全消去矩阵计算，最后两组也只能加速到 1.25 倍。

用 8t 和 8i 的参数看一个不同的情况。假设一段 FP4 矩阵计算每从 HBM 传输 1 B 就有 1500 FLOP 有效工作，两颗芯片的实际传输量相同，暂且忽略向量与同步。在理想模型 $P\le\min(P_{\mathrm{peak}},I\,BW_{\mathrm{HBM}})$ 中，1500 低于 8t 的平衡点，带宽给出的上限为 $1500\times6.528=9792$ TFLOP/s。它又高于 8i 的平衡点，8i 的上限由计算峰值 10.1 PFLOP/s 决定。矩阵峰值更高的 8t 在这一假设下反而先碰到带宽上限。这组数只比较理想上界，无法预测两个产品的实际快慢。

进一步把向量吞吐、带宽的倍率记为 $v,b$。实验中的堆叠图和热力图按 $T_M/r+T_V/v+T_D/b+T_{\mathrm{sync}}$ 计算串行时间，周期图按前三项的最大值绘制。于是矩阵阶段刚好追上其余两段时的倍率，以及搬运刚好追上较慢计算阶段所需的带宽分别为

::: {.overflow-auto}

$$
r_*=\frac{T_M}{\max(T_V/v,T_D/b)},\qquad
BW_*=\frac{Q}{\max(T_M/r,T_V/v)}.
$$

:::

若 $r_*<1$，在原有矩阵吞吐下限制稳态周期的已经是其他阶段。实验把 $BW_*$ 除以基线带宽显示为倍率。试着在两个矩阵占比为 20% 的场景之间切换，先把 Vector 提高到四倍，再恢复 Vector 并单独提高带宽。观察热力图哪个方向变化最大。

<iframe src="labs/scaling.html" title="矩阵与向量倍率、带宽边界、稳态周期和加速比热力图" width="100%" height="1500" style="border:0"></iframe>

[独立打开算力配比实验](labs/scaling.html)

例如，把矩阵和向量吞吐同时提高到四倍，带宽不变。带宽受限场景的串行时间为 $5+2.5+65+5=77.5$，仅加速 1.29 倍。向量受限场景则降为 $5+13.75+20+5=43.75$，加速 2.29 倍。后者的最大项也已经从向量变成搬运。只测一次矩阵加速前后的总时间，无法判断下一步该扩展哪种资源。

再选择“周期算例”。它使用 $T_M=8,T_V=3,T_D=4$，不另计同步。横向比较四个矩阵倍率，串行总时间与连续出块的周期会给出不同答案。

::: {.table-responsive}

| 矩阵倍率 | 矩阵时间 | 向量时间 | 搬运时间 | 串行时间 | 理想稳态周期 |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 3 | 4 | 15 | 8 |
| 2 | 4 | 3 | 4 | 11 | 4 |
| 4 | 2 | 3 | 4 | 9 | 4 |
| 8 | 1 | 3 | 4 | 8 | 4 |

:::

矩阵吞吐从两倍增加到四倍，单块串行延迟还能从 11 降到 9，连续出块的周期却保持在 4。要让周期降到 3，除了让矩阵阶段缩至 3 以内，还要把带宽提高到原来的 $4/3$，或在原带宽下把该接口的传输量减少四分之一。前面讨论的部分和驻留、直传、局部复用，只有减少了这条受限通路上的工作，才能兑现这部分收益。

### 不同工作负载下的硬件设计取舍

沿用 [5.1 节](../01-ChipWorkloads/section.qmd)的 360 MB 上投影。若只计一次 BF16 权重读取，$I_W=2MKN/(2KN)=M$ FLOP/B。128 行 Decode 可共享同一批权重，但阵列分块若导致重载，就要按实际通过接口的字节重算。

换到 [LLMSys-500B-A40](../../../00-Overview/05-Models/section.qmd)，128 个 token 每个选择 16 个路由专家，平均每个专家只得 $128\times16/256=8$ 行。Cube 或 MXU 的峰值相同，阵列填充率却会随专家分布改变。对长上下文 Attention，还要检查向量单元能否在下个分数块到达前完成本轮归约。

端侧的语音和控制任务还有截止时间。每帧在共享 LPDDR 上读写 120 MB，每秒 30 帧，平均只需 3.6 GB/s。如果每帧只有 10 ms 可搬运，窗口内就需要 12 GB/s，还要扣除同时工作的 ISP 和 GPU 占用的带宽。

::: {.table-responsive}

| 硬件资源 | 数据中心 NPU | SoC 内集成的 NPU | 独立端侧 NPU |
|---|---|---|---|
| 主要数据来源 | HBM 等 | 共享 LPDDR | 本地存储与 host |
| 搬运路径 | HBM 接口、NoC、芯片互联 | SoC 片上互联 | PCIe 等 host 接口及本地通路 |
| 共享资源 | 多核共用存储控制器和互联 | CPU、ISP、GPU 等共享内存带宽 | host 接口及上游带宽 |
| 主要限制 | 持续吞吐与功耗 | 持续功耗和实时带宽 | 接口传输、功耗和散热 |

:::

独立模块还要单独计算跨 host 接口的字节。例如 Hailo-8 M.2 模块 [[16]](#ref-16) 有 PCIe Gen 3 两条或四条通道的配置。若前面的 120 MB 大多在模块内部产生并消费，直接用它除以 PCIe 带宽会高估接口时间。若中间状态每帧都要返回 host 再送回模块，额外的往返和同步就会占用本来留给计算的时间。

## 总结与思考

矩阵阵列交出一个 $64\times128$ 的块之后，下一步能否立即开始，取决于消费者在哪里、还缺哪些数据、上一块占用的空间何时释放。投影的 48 轮累加让 32 KB 状态留在原处，就能避免 3008 KB 的往返。Attention 的两次交接即使避开了 96 KB 的 GM 逻辑读写，仍要传递分数与概率，并完成整行归约。当矩阵时间已经短于搬运时间，工程上最值得先查的是哪一段链路还在反复搬动同一份数据。

从 HBM 到片上 SRAM，再到阵列旁的操作数缓冲区，处理器把最频繁的访问留在了离计算最近的位置。局部复用减少重复取数，直传缩短交接路径，异步流水让一部分搬运与计算重叠。可只要存储阵列与计算阵列在物理上分开，操作数就仍要跨过两者的边界。当这段移动开始主导时间和能耗，能否进一步改变计算与存储的物理组织，让计算靠近存储器，甚至让存储阵列本身参与计算？这就是 [5.7 节](../07-NearMemory/section.qmd)要讨论的问题。

## 参考与引用

1. []{#ref-1}**论文** Kwon 等，[Understanding Reuse, Performance, and Hardware Cost of DNN Dataflows: A Data-Centric Approach Using MAESTRO](https://arxiv.org/abs/1805.02566)，MICRO 2019，arXiv:1805.02566v6
2. []{#ref-2}**技术报告** Liao、Tu、Xia、Zhou，[DaVinci: A Scalable Architecture for Neural Network Computing](https://old.hotchips.org/hc31/HC31_1.11_Huawei.Davinci.HengLiao_v4.0.pdf)，Hot Chips 31，2019
3. []{#ref-3}**开发文档** 华为，[基本架构](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)，CANN 8.0 RC2
4. []{#ref-4}**开发文档** 华为，[Basic Architecture](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md)，CANN 9.1.0
5. []{#ref-5}**开发文档** 华为，[Fixpipe](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0251.html)，CANN 9.1.0 beta2
6. []{#ref-6}**指令集文档** 华为，[TPUSH](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TPUSH.md)，PTO Virtual ISA，CANN 9.1.0
7. []{#ref-7}**论文** Jouppi 等，[In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/pdf/1704.04760)，ISCA 2017，arXiv:1704.04760
8. []{#ref-8}**架构文档** Google Cloud，[TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)
9. []{#ref-9}**技术专著** Austin 等，[How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)，How To Scale Your Model，Part 2，2025
10. []{#ref-10}**开发文档** JAX，[Writing TPU kernels with Pallas](https://docs.jax.dev/en/latest/pallas/tpu/details.html)
11. []{#ref-11}**开发文档** JAX，[jax.pallas.tpu.matmul_pop](https://docs.jax.dev/en/latest/_autosummary/jax.pallas.tpu.matmul_pop.html)
12. []{#ref-12}**开发文档** JAX，[jax.pallas.tpu.matmul_pop_fifo](https://docs.jax.dev/en/latest/_autosummary/jax.pallas.tpu.matmul_pop_fifo.html)
13. []{#ref-13}**论文** Jouppi 等，[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/abs/2304.01433)，ISCA 2023，arXiv:2304.01433v3
14. []{#ref-14}**技术文章** Gupta、Mugazambi，[Inside the eighth-generation TPU: An architecture deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)，Google Cloud，2026
15. []{#ref-15}**指令集文档** NVIDIA，[Parallel Thread Execution ISA Version 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
16. []{#ref-16}**产品资料** Hailo，[Hailo-8 M.2 AI Acceleration Module](https://hailo.ai/products/ai-accelerators/hailo-8-m2-ai-acceleration-module/)

[src-davinci]: https://old.hotchips.org/hc31/HC31_1.11_Huawei.Davinci.HengLiao_v4.0.pdf#page=9
[src-coupled]: https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/figure/zh-cn_image_0000001949484014.png
[src-separated]: https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/figure/zh-cn_image_0000001979723417.png
[src-cube]: https://raw.gitcode.com/cann/asc-devkit/raw/9.1.0/docs/en/guide/figures/cube_compute_unit_data_access.png
[src-vector]: https://raw.gitcode.com/cann/asc-devkit/raw/9.1.0/docs/en/guide/figures/vector_compute_unit_data_access.png
[src-fixpipe]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/figure/zh-cn_image_0000002618220853.png
[src-split]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/figure/zh-cn_image_0000002618220847.png
[src-queues]: https://raw.gitcode.com/cann/asc-devkit/raw/9.1.0/docs/en/guide/figures/instruction_classification_processing_mechanism.png
[src-tpu-v1]: https://arxiv.org/pdf/1704.04760#page=3
[src-tpu-board]: https://arxiv.org/pdf/1704.04760#page=4
[src-tensorcore]: https://jax-ml.github.io/scaling-book/assets/img/tpu-chip.png
[src-systolic-array2]: https://jax-ml.github.io/scaling-book/assets/img/systolic-array2.gif
[src-systolic-array-pipelining]: https://jax-ml.github.io/scaling-book/assets/img/systolic-array-pipelining.png
[src-pointwise-product]: https://jax-ml.github.io/scaling-book/assets/img/pointwise-product.gif
[src-sparsecore]: https://arxiv.org/pdf/2304.01433#page=6
[src-tpu8t]: https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png
[src-tpu8i]: https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png
