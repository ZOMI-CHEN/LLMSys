<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.10 超越传统 Transformer

::: {.source-credit}
By: 张嘉瑶, ZOMI
:::


## 超越 Transformer 的架构探索

一份长达 128K Token 的运维日志里，绝大多数行都在重复「健康检查正常」。第 2K Token 附近有一条配置记录，服务 A 的超时阈值为 30 秒。第 96K Token 附近发布了修订，将它改成 12 秒。最后一次请求耗时 15 秒。按当前配置，这次请求是否超时？如果还要查出最初的阈值，模型能指出依据在哪一行吗？

回答第一问，只要保留最新的有效配置，再做一次比较就够了。回答第二问，覆盖旧值恰好会毁掉所需的证据。若还要解释这次修订对过去一天告警数量的影响，模型就得把配置生效时间、请求时长和统计区间联系起来。**同一段历史，任务不同，值得保存的信息也不同。**

自回归 Transformer 给出了一个通用解法。每层把已经处理过的位置投影成键和值，追加到 KV Cache。等问题出现，Query 再决定读哪些位置。这个顺序很重要，写缓存时还不知道读者最后会问什么。代价也很明确，只要保留完整前缀，缓存就随序列增长，稠密注意力的每个新查询还要访问越来越多的历史。

如 @fig-axes 所示，沿蓝色一列可以改变位置之间交换信息的方式，沿紫色一列可以改变记忆的写入规则。橙色和绿色两列追问另外两个问题，哪些输入值得一次昂贵的全局计算，模型又该预测什么？例如，一个按字节分块的网络，完全可以在高层使用 Attention，在低层使用循环模块，最后仍然预测下一个字节。

![从 Transformer 出发的四个架构维度，底部汇合表示这些选择可以组合](images/axes.png){#fig-axes width=82%}

把第 $t$ 步输入记作 $x_t$，读完它后仍需保留的信息记作 $s_t$。在 @fig-read 中，左边的更新决定未来还能看到什么，中间的读取决定当前计算能用到什么，右边的预测决定训练信号从哪里来。

::: {.overflow-auto}
$$
s_t=\mathcal U_\theta(s_{t-1},x_t),\qquad
h_t=\mathcal R_\theta(s_t,x_t),\qquad
\hat z_{t+\Delta}=\mathcal P_\phi(h_t).
$$
:::

![输入同时参与状态更新和读取，预测头把读出结果映射到目标空间](images/read.png){#fig-read}

这三个操作是分析视角。一次融合的内核就可以完成更新和读取。对语言建模，$\Delta=1$ 时输出可以是词表分布。对遮挡预测，目标位置甚至可以在可见位置之间，此时用目标区域索引替换 $t+\Delta$ 更自然。接下来先保持预测任务不变，只改动历史的保存和访问方式。

## 状态空间模型（SSM）

如果只关心当前配置，能否让正常日志几乎原样传递记忆，只在遇到配置变更时更新它？状态空间模型（State Space Model，SSM）提供了一个起点，先写出状态随时间演化的方程，再让输入控制演化速度。

### 从连续动力系统到离散序列

设 $x(t)\in\mathbb R^m$，状态 $h(t)\in\mathbb R^N$，输出 $y(t)\in\mathbb R^p$。线性时不变系统可以写成

::: {.overflow-auto}
$$
\frac{\mathrm dh}{\mathrm dt}=Ah+Bx,\qquad y=Ch+Dx.
$$
:::

$A\in\mathbb R^{N\times N}$ 描述没有外部输入时状态怎样演化，$B$ 把 $m$ 维输入写到 $N$ 维状态，$C$ 从中读出 $p$ 维结果，$D$ 允许当前输入直达输出。只要给定起始状态和后续输入，方程就确定了后续轨迹。增加观测次数不会改变 $N$。

把区间起点移到 0，两边左乘 $e^{-A\tau}$，左侧整理为 $\frac{\mathrm d}{\mathrm d\tau}(e^{-A\tau}h(\tau))$。若长度为 $\Delta$ 的区间内保持输入为 $x_t$，积分便得到零阶保持（Zero-Order Hold，ZOH）的精确离散形式

::: {.overflow-auto}
$$
\begin{aligned}
h_t&=\bar A h_{t-1}+\bar B x_t,\qquad y_t=Ch_t+Dx_t,\\
\bar A&=e^{\Delta A},\qquad
\bar B=\int_0^\Delta e^{(\Delta-\tau)A}B\,\mathrm d\tau.
\end{aligned}
$$
:::

当 $A$ 可逆，$\bar B=A^{-1}(e^{\Delta A}-I)B$。积分式还覆盖 $A=0$，此时 $\bar B=\Delta B$。沿 @fig-ssm 中间一排向右走，输入 $x_1$ 到达 $y_4$ 要经过一次写入、三次转移和一次读取，贡献为 $C\bar A^3\bar Bx_1$。

![离散状态空间系统展开四步，省略直接通路和零初态](images/ssm.png){#fig-ssm}

对零初态逐步代入，得到 $y_t=Dx_t+\sum_{j=1}^t C\bar A^{t-j}\bar Bx_j$。系数只依赖间隔，因而可以预先生成卷积核 $K_\ell=C\bar A^\ell\bar B$，训练时整段做卷积，生成时只更新状态。难处在于让足够多的时间尺度共存，同时避免反复做昂贵的稠密矩阵运算。

S4 [[1]](#ref-1) 从 HiPPO 的历史函数投影出发，利用正规矩阵加低秩修正的结构，在合适基底中把转移生成元写成对角加低秩形式。计算核的生成函数时，对角部分的求逆退化为逐元素运算，低秩部分可用 Woodbury 恒等式修正，再从频域恢复卷积核。上面的 ZOH 用来解释离散化，S4 原文构造高效核时使用双线性变换 $\bar A=(I-\Delta A/2)^{-1}(I+\Delta A/2)$。两种方法都会保留时不变系统的卷积结构。

### Mamba 怎样选择写入时机

固定核适合按时间距离分配权重。日志却可能在两条配置之间插入任意多条心跳。以 Mamba 论文中的复制实验 [[2]](#ref-2) 为例，观察 @fig-copy 左侧，同色方块从输入移到输出的距离固定。右上角插入空白后，每次要跨过的距离都变了。右下角还要求认出再次出现的线索，再找回它后面的内容。这些任务要求模型识别内容和位置的关系。

![固定间隔复制、选择性复制和关联回忆。Gu 与 Dao，Mamba 图 2，CC BY 4.0](images/copy.png){#fig-copy}

Mamba 将一个通道的标量输入扩展为 $N$ 维状态。用 $u_t$ 表示投影、短因果卷积和激活后的特征，选择分支产生 $B_t=f_B(u_t)$、$C_t=f_C(u_t)$ 和正步长 $\Delta_t=\operatorname{softplus}(b_\Delta+f_\Delta(u_t))$。省略通道下标，有

::: {.overflow-auto}
$$
h_t=e^{\Delta_t A}h_{t-1}+\bar B_t u_t,\qquad
y_t=C_t h_t+D u_t.
$$
:::

令 $A=-1,B=1$，按 ZOH 离散化，得到 $h_t=e^{-\Delta_t}h_{t-1}+(1-e^{-\Delta_t})u_t$。当 $\Delta_t=0.001$，旧值保留约 99.9%；当 $\Delta_t=\ln 10$，旧值只剩 10%。若连续一万次都保留 99.9%，最早的贡献仍会衰减到约 $4.54\times10^{-5}$。长程保留需要检查一整段转移的乘积。这个标量例子用精确 ZOH，常见选择性扫描实现对输入项用 $\Delta_t B_tu_t$ 近似，两者在大步长时差别明显。

@fig-select 中橙线表示扩展后的状态，底部蓝线从输入生成选择参数。绿色的 $B_t$ 和 $C_t$ 分别控制写入方向和读取方向。完整 Block 还把输入投影出另一条门控分支，扫描输出与激活后的门逐元素相乘，经输出投影回到残差流。卷积负责相邻位置的局部关系，扫描负责跨更长距离传递状态。

![选择分支和扩展状态在内存层次中的位置。Gu 与 Dao，Mamba 图 1，CC BY 4.0](images/select.png){#fig-select}

现在 $x_j$ 的影响要经过中途所有输入决定的转移，单个固定卷积核无法描述整条序列。训练仍有并行机会。先把一步表示为仿射映射 $(a,b):h\mapsto ah+b$，两段按时间合成有

::: {.overflow-auto}
$$
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,\ a_2b_1+b_2).
$$
:::

函数复合满足结合律，可以先算局部前缀，再合并区间。对角转移只需要逐元素乘加，适合并行前缀扫描（Selective Scan）。实现时分块把输入载入片上存储，就地离散化、扫描和读出，反向按需重算，避免把每个位置、每个通道的 $N$ 个状态全部写回 HBM。若预先把所有状态物化，线性工作量也可能伴随很大的内存流量。

### Mamba-2 的状态空间对偶性

扫描解决了时间依赖，硬件上的另一个问题是大量逐元素操作难以用满矩阵单元。Mamba-2 的结构化状态空间对偶性（Structured State Space Duality，SSD）[[3]](#ref-3) 从状态矩阵的结构入手。取一个头，设 $x_t\in\mathbb R^P$，$b_t,c_t\in\mathbb R^N$，$H_t\in\mathbb R^{N\times P}$。把输入步长吸收到 $b_t$，转移约束为同一头内共享的标量乘单位阵，暂略直通项。

::: {.overflow-auto}
$$
H_t=a_t H_{t-1}+b_t x_t^\top,\qquad y_t^\top=c_t^\top H_t.
$$
:::

从 $H_0=0$ 展开，写入位置 $j$ 的外积被后续标量连乘，读取位置 $t$ 再从左侧乘 $c_t^\top$。把各位置向量按行叠成 $X,B,C$，便有

::: {.overflow-auto}
$$
\begin{aligned}
y_t^\top&=\sum_{j\le t}\underbrace{\left(\prod_{k=j+1}^{t}a_k\right)}_{L_{tj}}
(c_t^\top b_j)x_j^\top,\\
Y&=MX,\qquad M=L\odot(CB^\top).
\end{aligned}
$$
:::

这里 $L$ 上三角为零，对角空积为 1。形式上，$C,B,X$ 分别扮演 Query、Key、Value，$L$ 提供因果衰减。没有逐行 Softmax，系数可以为负。若每个状态维度各有一组衰减，连乘就不能从内积中统一提出，这正是标量约束带来的计算便利。

为什么只用 $N$ 维状态就能跨过任意长的前缀？在位置 $s$ 后切开矩阵，对 $j\le s<t$ 有

::: {.overflow-auto}
$$
M_{tj}=
\left[\Big(\prod_{k=s+1}^t a_k\Big)c_t^\top\right]
\left[\Big(\prod_{k=j+1}^s a_k\Big)b_j\right].
$$
:::

左因子只随行变，右因子只随列变。切口左下方整个矩形的秩至多为 $N$，这就是这里用到的半可分（semiseparable）结构。主对角线上的元素却可以全都非零，整个三角矩阵完全可能满秩。低秩约束作用于跨切口的信息传递。

沿 @fig-ssd 下半部的箭头读一次分块算法。橙色路径直接算块内输出，绿色路径把块内输入折算成块末状态，黄色路径传递块间状态，蓝色路径把入口状态投影到块内各位置。最后相加的两部分恰好覆盖 $j$ 在当前块内和当前块前的所有情形。

![半可分矩阵的四类子计算。Dao 与 Gu，Mamba-2 图 5，CC BY 4.0](images/ssd.png){#fig-ssd}

取块 $(s,e]$，令 $\alpha_{u:v}=\prod_{k=u}^v a_k$，把块当作一次较大的仿射变换。块末状态和任一块内输出满足

::: {.overflow-auto}
$$
\begin{aligned}
H_e&=\alpha_{s+1:e}H_s+\sum_{j=s+1}^e\alpha_{j+1:e}b_jx_j^\top,\\
y_t^\top&=\alpha_{s+1:t}c_t^\top H_s+
\sum_{j=s+1}^{t}\alpha_{j+1:t}(c_t^\top b_j)x_j^\top.
\end{aligned}
$$
:::

下面的 NumPy 实现只物化当前块的三角矩阵。用累乘直接形成每一列，避免用两个前缀积相除时遇到零衰减。实际内核还需要处理累乘精度、并行归约和反向传播。

~~~python
import numpy as np

def ssd(a, B, C, X, block):
    H = np.zeros((B.shape[1], X.shape[1]), dtype=X.dtype)
    Y = np.empty_like(X)
    for s in range(0, len(a), block):
        sl = slice(s, s + block)
        d, b, c, x = a[sl], B[sl], C[sl], X[sl]
        L = np.eye(len(d), dtype=X.dtype)
        for j in range(len(d)):
            L[j+1:, j] = np.cumprod(d[j+1:])
        Y[sl] = ((c @ b.T) * L) @ x + np.cumprod(d)[:, None] * (c @ H)
        H = d.prod() * H + b.T @ (L[-1:, :].T * x)
    return Y
~~~

将分块结果与逐步递推对照，在长度 1、16、31 和六种块长的 18 组测试中，包含零衰减与不完整尾块的结果也在浮点容差内一致。

在下面的实验中，$b_t=c_t=x_t=1$。把块长从 4 调到 8，第 12 行总输出仍为 $1+0.9+\cdots+0.9^{11}\approx7.1757$，但第 12 行在这两种划分中都恰好位于块内第 4 个位置。再把观察位置调到 8，就能看到同一个输出从两条路径汇合变成完全由块内计算得到。

<iframe src="images/lab.html#ssd" title="SSD 分块与跨块状态" width="100%" height="850"></iframe>

块长 $Q$ 增大，块间传递次数缩减到约 $T/Q$，块内因果配对却增加到约 $T(Q+1)/2$。实现可以用更多规则的矩阵乘换取更高吞吐。Decode 每次只来一个位置，直接维护 $H_t$ 即可。两种执行方式复用相同参数，浮点归约次序不同会带来数值误差。

### Mamba-3 的离散化、复数状态与 MIMO

SSD 把矩阵单元引入了整段计算。单步生成仍要把状态读出来、做一次外积更新、再写回去。Mamba-3 [[4]](#ref-4) 同时改变时间积分方式、状态的运动方式和一次状态访问能承载的计算量。

记 $u_t=B_tx_t$，$\alpha_t=e^{\Delta_t A_t}$。对积分中的被积函数取两端点加权，得到论文式 (5) 的指数梯形递推

::: {.overflow-auto}
$$
h_t=\alpha_t h_{t-1}
+(1-\lambda_t)\Delta_t\alpha_t u_{t-1}
+\lambda_t\Delta_t u_t.
$$
:::

左端点的输入要经过整个区间的转移，故多乘一次 $\alpha_t$。$\lambda_t=1$ 退化为只取当前输入，$\lambda_t=1/2$ 给出等权梯形。让模型学习权重后，不能对所有取值承诺经典梯形法的二阶精度。实现还要能取得前一端点的输入贡献，或把它等价地合入状态。

令一个复数模态的生成元为 $-\rho+i\omega$，它在一步中乘上 $e^{-\rho\Delta}e^{i\omega\Delta}$。在实坐标下，这等于把两个通道旋转 $\omega\Delta$ 再缩放。即使两个历史信号有相同幅度，也能以相位区分。实际布局可按实虚部成对存放，核算时要确认配置中的宽度按实数还是复数计。

多输入多输出（MIMO）进一步把单个外积换成多个外积之和。仅看一次写入与读取，令 $B,C\in\mathbb R^{N\times R}$、$X\in\mathbb R^{P\times R}$，则 $\Delta H=BX^\top$，$Y=C^\top H$。状态仍为 $N\times P$，单次写入秩上限从 1 提升到 $\min(N,P,R)$。投影、输入暂存和输出归并也会增加，收益取决于状态能否留在片上完成这 $R$ 路工作。原文 [[4]](#ref-4) 在 1.5B 规模报告 MIMO 的平均下游准确率比其 Gated DeltaNet 基线高 1.8 个百分点。这个实验只支持对应训练条件下的质量比较。

### 如何组合 SSM、Attention 与 MoE

如果最终问题要核对配置原文，最好仍有一条可以回到旧位置的路径。@fig-hybrid 前两行把序列层全部交给一种算子，第三行让若干层保留按位置检索的能力，第四行进一步把部分通道变换交给专家。增加专家数直接改变参数容量和路由开销，不能据此推断长程检索能力。

![四种层级组合，从左向右计算，每列先做序列混合再做通道变换，层数仅作示意](images/hybrid.png){#fig-hybrid}

Jamba [[5]](#ref-5) 在混合层序中引入稀疏专家，Nemotron-H [[6]](#ref-6) 探索 Mamba 与 Attention 的层间配比，Nemotron 3 Nano [[7]](#ref-7) 把混合序列模块与 MoE 结合起来。Falcon-H1 [[8]](#ref-8) 则在同一层中让注意力头与 SSM 分支并行处理特征。前者的调度单位可以是一层，后者在合并输出前要等两条分支都完成。

另一种选择是把局部工作交给短卷积。LiquidAI 的 LFM2.5-2.6B-Base [[9]](#ref-9) 在 30 层中使用 22 个双门控短卷积块和 8 个 GQA 块。短卷积只保留有限邻域，叠层逐渐扩展感受野。只要那 8 层仍保留完整历史，整网 KV 容量就仍有随长度增长的一项。

## 现代循环神经网络（RNN）

从动态系统看，关键是旧状态经过什么转移。从关联记忆看，更直接的问题是能否只改写「服务 A」对应的值，同时保留「服务 B」。要做到这一点，先得给读取和更新指定方向。

### 从门控单元到矩阵记忆

普通 RNN 的一步为 $h_t=f(W_hh_{t-1}+W_xx_t)$。反向传播跨越多步时，梯度要连续乘 $\operatorname{diag}(f'_t)W_h$。即使单步变化温和，连乘也可能迅速缩小或放大。训练时还得先得到 $h_{t-1}$ 才知道当前激活区间，很难像仿射扫描那样提前算好各步的合成参数。

LSTM 增加一条加法记忆通路。输入门 $i_t$、遗忘门 $f_t$、输出门 $o_t$ 和候选 $g_t$ 都由当前输入及上一步隐藏向量生成。沿 @fig-gates 顶部，旧记忆先乘遗忘门，再与下方候选写入相加，读出时另用输出门控制可见部分。

::: {.overflow-auto}
$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad
h_t=o_t\odot\tanh(c_t).
$$
:::

![LSTM 的加法记忆通路，三个门分别控制保留、写入和输出](images/gates.png){#fig-gates}

只看 $c$ 的直接路径，导数由遗忘门连乘决定，接近 1 时有利于长程传递。但门本身还依赖上一时刻的 $h$，完整计算仍有串行依赖。现代循环层常从可以并行取得的输入特征生成转移参数，再把历史保存在矩阵 $S\in\mathbb R^{d_v\times d_k}$ 中。给定键 $k$，$Sk$ 就是对应的值向量。不同方向共享同一块存储，也就有了互相干扰的可能。

### RWKV 的时间混合与通道混合

RWKV-4 [[10]](#ref-10) 先把当前位置和前一位置按通道混合。例如键分支使用 $\tilde x_t=\mu_k\odot x_t+(1-\mu_k)\odot x_{t-1}$，再投影成 $k_t$。值和接收门（Receptance）可以使用各自的混合系数。Time Mixing 通过 WKV 聚合较远的历史，Channel Mixing 则在移位混合后用非线性前馈网络重组通道。两者各有残差通路，增量生成还得保存移位所需的前一位置特征。

以单个通道说明 WKV。令 $w>0$ 为衰减速率，$u$ 为当前位置加成，$k_i$ 为对数权重，定义

::: {.overflow-auto}
$$
\operatorname{wkv}_t=
\frac{\sum_{i<t}e^{k_i-(t-1-i)w}v_i+e^{u+k_t}v_t}
{\sum_{i<t}e^{k_i-(t-1-i)w}+e^{u+k_t}}.
$$
:::

分子、分母中的历史和分别记为 $p,q$。读出后用 $p\leftarrow e^{-w}p+e^{k_t}v_t$、$q\leftarrow e^{-w}q+e^{k_t}$ 就能为下一步做好准备。$u$ 只改变当前读出。数值实现可以跟踪公共最大指数并重标定两项，避免直接指数运算溢出。接收门再决定哪些通道的聚合值通过输出投影。

RWKV-5 Eagle [[11]](#ref-11) 把逐通道累积改成每头一个矩阵，外积能够表达跨通道的键值关联。RWKV-6 Finch 进一步让衰减依赖当前内容，同一头遇到心跳和配置变更时可以有不同的保留时间。到 RWKV-7 Goose [[12]](#ref-12)，更新还可以沿特定方向消去已有的关联。

观察 @fig-goose 右侧，Token Shift 在底部准备相邻输入，Weight Prepare 产生递推所需的一组向量。横穿 WKV7 Kernel 的粉色箭头连接前后两步，竖向 Readout 则回到当前层的输出。这两条路径分别决定下一步保留什么、当前层暴露什么。

![RWKV-7 的残差块与 Time Mix 内部结构。Peng 等，原文图 1，CC BY 4.0](images/goose.png){#fig-goose width=84%}

### RWKV-7 如何定向改写关联

回到 1.5 的 Delta Rule。用列向量记号，$k_t\in\mathbb R^{d_k}$、$v_t\in\mathbb R^{d_v}$。更新前先用键读一次，再把误差沿同一个键写回。

::: {.overflow-auto}
$$
\begin{aligned}
S_t&=S_{t-1}+\beta_t(v_t-S_{t-1}k_t)k_t^\top\\
&=S_{t-1}(I-\beta_t k_tk_t^\top)+\beta_t v_t k_t^\top.
\end{aligned}
$$
:::

若 $\|k_t\|_2=1$ 且 $\beta_t=1$，右乘 $k_t$ 立刻得到 $S_tk_t=v_t$。对另一个键 $q$，读数变化为 $\beta_t(v_t-S_{t-1}k_t)(k_t^\top q)$。这解释了为什么写准一条配置不等于更新正确。两个服务的键若夹角为 $60^\circ$，一次单位误差修正也会在另一个服务上产生 0.5 的偏移。

把原论文式 (15)–(17) 的行向量改写成列向量，令 $w_t,a_t,\kappa_t,\tilde k_t\in\mathbb R^{d_k}$，非零 $\kappa_t$ 在每个头内归一化为 $\hat\kappa_t$。从 $S_0=0$ 出发，RWKV-7 的 WKV 状态更新为

::: {.overflow-auto}
$$
\begin{aligned}
A_t&=\operatorname{diag}(w_t)-
\hat\kappa_t(a_t\odot\hat\kappa_t)^\top,\\
S_t&=S_{t-1}A_t+v_t\tilde k_t^\top .
\end{aligned}
$$
:::

@fig-update [[12]](#ref-12) 中括号里的蓝色对角阵逐列衰减旧记忆，橙色外积提供秩一修正。实现可以先算 $S_{t-1}\hat\kappa_t$，再沿 $a_t\odot\hat\kappa_t$ 扣回，最后按右侧的 $\tilde k_t$ 写入新值。向量 $a_t$ 给各坐标不同的更新幅度，擦除与写入可以使用不同方向。核心读出为 $S_tr_t$，完整层还包括额外的当前输入贡献、归一化、门控与投影。

![对角衰减、定向擦除和新外积写入。Peng 等，RWKV-7 图 2，CC BY 4.0](images/update.png){#fig-update}

直接构造 $A_t$ 再做矩阵乘会掩盖这个结构。先做一次矩阵向量乘和两次外积，只需 $O(d_vd_k)$ 工作。一般矩阵的连乘虽有结合律，合成后却未必仍是对角加一个秩一项；将标量 SSD 内核直接用于这里会漏掉方向间的耦合。

### RetNet 与 xLSTM 的两种选择

RetNet [[13]](#ref-13) 让每个头使用自己的保留因子 $\gamma$。把位置相位吸收到查询和键中，略去归一化，可以把 Retention 写成 $S_t=\gamma S_{t-1}+v_tk_t^\top$、$y_t=S_tq_t$。展开后 $y_t=\sum_{j\le t}\gamma^{t-j}v_j(k_j^\top q_t)$。训练时一次形成带衰减掩码的分数矩阵，生成时维护递推状态，长序列也可以块内并行、块间递推。三种形式共享同一个几何衰减核。

xLSTM [[14]](#ref-14) 从 LSTM 的门控出发。指数输入门可以让后来的重要证据获得远大于旧写入的权重，因而需要配套的尺度稳定化。sLSTM 使用标量记忆单元并通过循环连接混合信息；mLSTM 通过外积写入矩阵。用简化的单头记号，$C_t=f_tC_{t-1}+i_tv_tk_t^\top$，归一化向量 $n_t=f_tn_{t-1}+i_tk_t$，读出用 $C_tq_t/\max(|n_t^\top q_t|,1)$，再施加输出门。归一化向量也是需要跨步保存的状态。

| 比较项 | 全注意力 Transformer | Mamba 系列 | RWKV-7 |
|---|---|---|---|
| 保存什么 | 各位置的 K、V | 动态系统状态与局部历史 | 每头 WKV 矩阵与移位历史 |
| 怎样更新 | 追加条目 | 输入控制转移和写入 | 衰减、秩一修正、外积写入 |
| 怎样读取 | 当前查询与保留的位置匹配 | 输入相关的状态投影 | 接收向量读取矩阵 |
| 追溯旧配置 | 可对两次记录分别给权重 | 依赖状态保留的模式 | 依赖键方向及覆盖程度 |

用固定形状的有限精度状态承载任意长输入，终究会有不同历史映射到同一状态。若两段日志在修订前不同，修订后落到了同一状态，后续再精妙的读出也无法区分它们。保留证据位置、增加独立记忆通道和允许覆盖旧值，对应三种不同的任务约束。

## 神经记忆与测试时学习

如果把 $S$ 当作一个小网络的权重，读出 $Sk$ 就是一次前向计算。刚才的更新又恰好使用了预测误差。这给出一种设计新记忆的办法，先规定内部模型要学会什么，再由损失函数推导写入规则。

### 快权重与内部梯度

预训练得到的投影矩阵在一次会话中通常保持不变，可称为慢权重。快权重（Fast Weights）[[15]](#ref-15) 则以更短的时间尺度随输入改变。@fig-memory 左侧给每个历史位置分配新条目，中间覆写同一张状态矩阵，右侧用一次学习过程改变可查询的函数。中间和右侧可以指向同一块物理张量。

![历史 KV、固定形状状态与可学习的参数化记忆](images/memory.png){#fig-memory}

Test-Time Training（TTT）层 [[16]](#ref-16) 将内部学习器的参数作为隐藏状态。设慢权重把输入投影成训练视图 $k_t$、监督视图 $v_t$ 和查询视图 $q_t$。当前序列自身提供监督，外部用户无需在每一步给出正确答案。以先更新再读取为例，

::: {.overflow-auto}
$$
\begin{aligned}
\ell_t(W)&=\tfrac12\|f_W(k_t)-v_t\|_2^2,\\
W_t&=W_{t-1}-\eta_t\nabla_W\ell_t(W_{t-1}),\qquad
y_t=f_{W_t}(q_t).
\end{aligned}
$$
:::

沿 @fig-learn 上排，把旧权重的预测与目标做差。下排查询看到的是完成这次更新后的函数。若任务要求预测当前位置本身，就必须把监督错开或先读取再写入，防止把目标直接交给预测器。

![测试时学习的一步，负梯度改变下方查询使用的权重](images/learn.png){#fig-learn}

对无偏置线性记忆 $f_W(k)=Wk$，设 $e=Wk-v$。利用标量微分的迹形式，

::: {.overflow-auto}
$$
\mathrm d\ell=e^\top(\mathrm dW)k
=\operatorname{tr}[(ek^\top)^\top\mathrm dW],
\qquad \nabla_W\ell=(Wk-v)k^\top.
$$
:::

代回得到 $W_t=W_{t-1}+\eta_t(v_t-W_{t-1}k_t)k_t^\top$。这正是 Delta Rule。普通外积累加会在重复读到同一配置时继续增加关联强度，误差写入在已经预测正确时自动停止。这个等价关系针对线性映射、平方损失和逐样本梯度下降，加入残差连接、LayerNorm 或非线性后需要重新求导。

实验把「30 秒」编码成基准 0，把「12 秒」编码成目标 1。对同一单位键写入 $n$ 次后，剩余误差为 $(1-\eta)^n$。将夹角从 60 度调到 90 度，另一条记录不再受影响。把学习率调到 2，连续增加修订次数，读数会在 0 与 2 之间来回跳动。

<iframe src="images/lab.html#delta" title="线性快权重的更新与键干扰" width="100%" height="520"></iframe>

TTT-Linear 和 TTT-MLP 分别使用线性层与小型多层网络作为内部学习器的主体。后者能学习非线性对应关系，写入时也要反传经过激活函数和各层权重。外层训练再通过整段更新轨迹优化投影、初始权重等参数。上线后即便冻结外层模型，内部梯度仍是推理计算的一部分。

逐样本更新形成串行依赖。TTT 的小批量形式允许块内各样本在同一个块首权重上计算梯度，再用因果前缀和形成各位置的更新。对线性例子，设块首为 $W_0$，则 $y_i=W_0q_i+\sum_{j\le i}\eta_j(v_j-W_0k_j)(k_j^\top q_i)$。后半项可用三角掩码和矩阵乘实现。它与同一小批量规则的直接实现等价，通常不同于每次都在最新权重上重算误差的在线更新。

### Titans 如何决定记住什么

短时间内反复出现的服务名适合留给局部 Attention，跨许多窗口仍要使用的配置可以尝试写入神经长程记忆。Titans [[17]](#ref-17) 还加入一组与当前输入无关、由训练获得的持久记忆向量。它们能承载任务先验，当前日志中的新阈值仍要通过动态路径进入模型。

若某条记录出乎内部预测器的预料，关联损失的梯度就给出修正方向。Titans 用 Surprise 描述这一信号。令 $\mathcal M_t$ 为记忆参数，$U_t$ 为动量，按论文式 (8) 改记符号，

::: {.overflow-auto}
$$
\begin{aligned}
U_t&=\mu_t U_{t-1}-\eta_t\nabla\ell_t(\mathcal M_{t-1}),\\
\mathcal M_t&=(1-\alpha_t)\mathcal M_{t-1}+U_t .
\end{aligned}
$$
:::

$\eta_t$ 调整本次惊讶信号的强度，$\mu_t$ 让过去的修正延续，$\alpha_t$ 直接衰减旧参数。重复心跳的瞬时梯度可能接近零，动量却仍可能使参数继续变化。反过来，随机乱码也可能产生大梯度。要让「惊讶」与任务相关，还要靠外层训练学好视图、门和读取方式。

@fig-mac [[17]](#ref-17) 下方粉色区域是持久参数，中部蓝色区域处理分段序列，上方黄色区域跨段传递神经记忆。先用已有记忆检索与当前段相关的表示，送回注意力，再把处理后的信息写入记忆。分段边界决定了何时可以看到一次新写入。

![Titans 的 Memory as Context。Behrouz 等，原文图 2，CC BY 4.0](images/mac.png){#fig-mac}

三种融合位置会改变执行顺序。**MAC** 把检索结果作为上下文，注意力可逐位置选择它，代价是序列中多出检索向量。**MAG** 用门融合局部注意力与长程记忆的输出，两个分支在融合前可分别计算。**MAL** 把记忆当成一层，先变换序列再交给后续注意力，后者依赖前者完成。仅统计记忆网络的参数量，无法区分这三种安排的关键路径。

### Nested Learning 与 Hope 的更新频率

一条临时请求、一次配置发布和长期稳定的业务规则有不同的有效期。Nested Learning [[18]](#ref-18) 把模型看成相互作用的多个优化问题，各自拥有上下文、更新规则和更新频率。其验证架构 Hope 将自修改的记忆机制与连续记忆系统（Continuum Memory System）结合，探索参数如何在多个时间尺度上吸收信息。

在 @fig-clocks 中，同一时间范围内蓝色模块有 16 个更新区间，绿色有 8 个，紫色有 4 个。底部基础权重在这次请求中保持不变。用 $\mathcal M=\{M^{(1)},\ldots,M^{(K)}\}$ 表示各级记忆，给第 $i$ 级设置周期 $\tau_i$，可以写出一个教学调度模型

::: {.overflow-auto}
$$
M_t^{(i)}=\begin{cases}
\mathcal U_i(M_{t-1}^{(i)},\,x_{t-\tau_i+1:t}),&t\bmod\tau_i=0,\\
M_{t-1}^{(i)},&\text{其他时刻}.
\end{cases}
$$
:::

![多时间尺度记忆的更新周期，色块宽度表示两次更新的间隔](images/clocks.png){#fig-clocks}

设三个模块每次更新分别需要 $F_1,F_2,F_3$ 次运算，周期为 1、2、4 步。平均更新成本是 $F_1+F_2/2+F_3/4$，但每四步仍有一次三者同时到期。低频更新未必减少每步读取，还可能要求暂存一段训练视图或累计梯度。调度器做批处理时应检查多个请求的周期是否对齐，否则平均算力充足也可能出现尾延迟尖峰。

这个周期模型省略了 Hope 各层的具体学习规则。允许某级记忆跨请求存在，还要决定归属、失效和删除方式。多频率本身不能保证永久保留，更不能保证新写入对旧任务没有干扰。

## 动态分块与分层架构

前面默认每个输入位置都触发一次状态更新。再看那份日志，数百行心跳几乎只有时间戳不同，而一条很短的配置变更里，数字、单位和生效时间都可能影响答案。可以先用较小的网络处理细节，再决定哪些表示送入昂贵的全局网络。

### 从固定字节块到内容边界

MEGABYTE [[19]](#ref-19) 把字节流按固定长度分成 Patch。全局模型处理块级表示，局部自回归模型根据全局上下文和块内已有字节生成下一个字节。固定分块使张量形状规则，却可能把一个数字切到两个块里，或为高度重复的内容分配过多全局位置。

@fig-patch 上下两排都有 16 个输入、4 个块。上排每块 4 个，下排分成 6、2、3、5 个。深绿色部分得到了更细的划分，**本例的全局序列长度没有变化**。动态分块先改变计算分配，只有实际块数减少才会降低全局配对数。

![固定边界和内容相关边界，同样的块数可以有不同的局部粒度](images/patch.png){#fig-patch}

Byte Latent Transformer（BLT）[[20]](#ref-20) 用轻量字节预测器估计下一个字节的不确定性。给定前缀 $x_{<t}$，令 $p_t(b)=p(b\mid x_{<t})$，则

::: {.overflow-auto}
$$
H_t=-\sum_{b=0}^{255}p_t(b)\log_2 p_t(b).
$$
:::

若下一个字节已确定，熵为 0；若 256 种可能等概率，熵为 8 bit。熵高可以触发新块，也可以根据相邻位置的熵突增切分。它衡量的是分布的不确定性，与看到实际字节后的惊讶量 $-\log_2p_t(x_t)$ 有区别。模型确信下一字符是 0 却遇到 2 时，前者可能很低，后者却很高。

下面取一段合成熵序列，用绝对阈值和块长上限决定边界。默认高熵点在第 7、9、12 位，得到图中的四段。把上限从 8 调成 4，前面的低熵区也会被截断。比较块数和配对数，可以分清边界移动与全局工作量变化。

<iframe src="images/lab.html#patch" title="熵驱动的字节分块" width="100%" height="560"></iframe>

### H-Net 如何恢复原始分辨率

沿 @fig-hierarchy 自上而下看，12 个字节经过局部编码后只向全局模型提供 4 个位置，底部再展开为 12 个局部位置。压缩隐藏了一个因果性问题。若一个块的摘要已经看过块尾，用它预测块首就泄漏了未来。生成时只能使用已经形成的全局信息，并由局部路径补充到当前时刻为止的细节。

![局部编码、全局序列建模和局部解码的分辨率变化，连线表示分组关系](images/hierarchy.png){#fig-hierarchy width=86%}

H-Net [[21]](#ref-21) 把边界检测放进网络。局部编码器产生 $\hat x_t$，令 $q_t=W_q\hat x_t$、$k_{t-1}=W_k\hat x_{t-1}$，对非零向量定义

::: {.overflow-auto}
$$
p_t=\frac{1-\cos(q_t,k_{t-1})}{2},\qquad
b_t=\mathbf 1[p_t\ge 0.5].
$$
:::

首位置单独设为边界。相邻投影方向越接近，越倾向于保留在同一块。下采样收集 $b_t=1$ 的位置送入内层网络。硬选择的梯度几乎处处为零，训练要通过直通估计等路径给路由器传递信号，并用压缩比例辅助损失约束边界数量。否则，全部保留可能给主任务带来最方便的解。

@fig-hnet 左边从下往上读，嵌套的内层网络在更短序列上继续分块。右下路由器输出概率和边界，右上恢复路径先根据置信度平滑相邻块的表示，再把最近已选边界对应的结果扩展到原始位置。跨过内层的局部残差保留字节细节，上采样无需从单个高层向量精确反演整个块。

![H-Net 的递归分层、路由、下采样与恢复。Hwang 等，原文图 1，CC BY 4.0](images/hnet.png){#fig-hnet width=88%}

设 $T$ 个字节压成 $M$ 个块，平均块长 $r=T/M$。同宽度、同层数的全局因果注意力，其有效配对比例是

::: {.overflow-auto}
$$
\frac{M(M+1)}{T(T+1)}\approx\frac1{r^2}.
$$
:::

当 $T=12,M=4$ 时，精确比例为 $10/78$，已经与大样本近似 $1/9$ 有差别。全局投影与 FFN 只按 $M/T$ 缩减，局部编码解码仍处理 $T$ 个位置。若块内做稠密注意力，局部二次项还取决于 $\sum_i l_i^2$，其中 $l_i$ 是块长。上面的等长划分得到 64，动态划分得到 74。即使全局工作量相同，长短不齐的块也可能提高局部成本。

工程上还要计算边界预测、索引压实、Gather、Scatter 和批内填充。若一批序列统一填充到最大的块数，少数难压缩的输入就会拖累整个批次。评估日志任务时应先固定同一批原始字节，再记录块长分布、有效块数和填充后的实际形状。128K Token 并不自动对应 128K 字节。

## 联合嵌入预测架构（JEPA）

改变序列长度之后，还可以改变监督本身。把镜头转向一个路口。一辆汽车正在接近弯道，下一帧车身反光可能随曝光变化，汽车的位置却受到惯性、道路形状和转向的约束。模型能否把主要学习能力用在后面这些关系上？

### 从预测观测到预测表示

在观测空间建模 $p_\theta(y\mid x)$，需要描述给定上下文 $x$ 时目标观测 $y$ 可能呈现的细节。若使用逐像素平方误差，多个同样可能的未来位置取平均还可能形成模糊轮廓。联合嵌入预测架构（Joint-Embedding Predictive Architecture，JEPA）把比较位置移到编码空间。沿 @fig-target 下方，真实帧也经过编码，误差在两组特征之间计算。

![观测预测与联合嵌入预测的监督位置，以连续路口画面为例](images/target.png){#fig-target}

设 $c$ 指定需要预测的区域、时间或其他条件。以 I-JEPA [[22]](#ref-22) 一类带目标编码器的架构为例，

::: {.overflow-auto}
$$
s_x=E_\theta(x),\qquad s_y=E_{\bar\theta}(y),\qquad
\hat s_y=P_\phi(s_x,c),\qquad
\mathcal L_{\rm pred}=d(\hat s_y,\operatorname{sg}(s_y)).
$$
:::

$\operatorname{sg}$ 在前向返回原值，反向阻断目标分支的梯度。预测器知道要预测哪一块，却看不到该块的原始输入。若目标编码对反光不敏感，同一辆车在不同光照下可以产生相近监督。若目标编码也丢掉了方向，训练损失就无法要求模型恢复转向。哪些因素能保留下来，取决于数据、掩码、编码器和训练约束。

### 目标编码器与表示坍塌

@fig-jepa 左上蓝格是可见上下文，右上绿格标出要取监督的位置。I-JEPA 的目标编码器先处理完整图像，再选取目标位置的表示，这使目标特征能带上周围场景的信息。上下文编码器只处理可见区域。预测器使用上下文表示以及带位置信息的掩码向量，为多个目标块产生预测。原文使用多块遮挡，目标块要足够大，分散的上下文也要保留可解释的场景线索。

![教师与学生分支，虚线表示参数更新，实线表示前向数据流。区域位置作了简化](images/jepa.png){#fig-jepa width=88%}

图中 EMA 虚线指向目标编码器。训练通过预测损失更新 $\theta,\phi$，然后以 $\bar\theta\leftarrow m\bar\theta+(1-m)\theta$ 更新教师。$m$ 越接近 1，教师变化越慢。Stop Gradient 阻止两端在同一步共同追逐损失，EMA 提供变化较慢的目标。即使如此，若所有输入都被编码成常量 $c_0$，预测器也固定输出 $c_0$，距离依然可以为零。

用一个可解析的反例看这种坍塌。令 $u_i$ 为单位圆上均匀分布的 12 个点，目标为 $s_i=a u_i$，预测为 $\hat s_i=a(u_i+(\epsilon,0))$。平均平方距离是 $a^2\epsilon^2$，目标总体协方差的迹是 $a^2$。先固定 $a=1$，把偏差调到 0。再恢复默认，单独把尺度调到 0。两次损失都归零，后一次所有样本却落在了同一点。

<iframe src="images/lab.html#jepa" title="预测误差与表示坍塌" width="100%" height="610"></iframe>

方差大也可能只是噪声大。即使协方差的迹保持不变，所有特征仍可能集中到一个方向上。因此还要检查协方差谱、下游任务上的线性可分性，以及预测器是否真正使用了上下文。可以在验证集随机打乱上下文和目标的配对，观察误差是否明显上升。

### 从空间遮挡到密集时空监督

I-JEPA 在静态图像中预测缺失区域。V-JEPA [[23]](#ref-23) 把遮挡扩展到时空块。若只遮住一帧的小区域，相邻帧可能直接提供近似副本。让遮挡跨越一段时间，模型就需要从更远的位置和时间推断运动关系。遮挡预测可以利用目标前后的可见信息，与只能看过去的未来预测有不同的因果条件。

V-JEPA 2 [[24]](#ref-24) 先从视频学习表示，再在动作条件下学习状态变化。返回路口例子，给定同一幅画面，继续直行和开始转向应产生不同的后续表示。V-JEPA 2.1 [[25]](#ref-25) 又把预测监督扩展到遮挡与未遮挡位置，通过多层级预测器给编码器中间层提供直接监督。要定位车轮或道路边界时，局部特征是否保留空间细节，比一个全局分类向量更重要。

LeJEPA [[26]](#ref-26) 从另一端解决稳定性问题。它把多视图表示的一致性与分布正则结合起来。SIGReg 随机选取单位方向 $u$，把一批嵌入投影为 $z_i=u^\top s_i$。标准各向同性高斯在每个方向上都投影成标准正态，可以用经验特征函数衡量偏离程度，例如比较

::: {.overflow-auto}
$$
\hat\varphi_u(\omega)=\frac1n\sum_{i=1}^n e^{\mathrm i\omega z_i}
\quad\text{与}\quad
\varphi_{\mathcal N(0,1)}(\omega)=e^{-\omega^2/2}.
$$
:::

在多个频率上对差值模方加权积分，再对随机方向平均，常量表示就会受到惩罚，因为其经验特征函数模长恒为 1。这条路线允许两端共同反传，无需依赖 EMA 教师和停止梯度。有限批次、有限投影只能抽样检查分布，也不能保证高斯形状自然对应物理语义。

LeWorldModel [[27]](#ref-27) 将潜在动力学预测与分布约束结合，从像素端到端学习。若表示能区分不同动作的后果，就可以继续讨论怎样利用预测选择动作。这里先停在学习目标上，动作规划和具身交互留到 1.11。

## 概念预测与潜空间推理

回到日志任务。把「阈值从 30 秒改到 12 秒」编码成一个向量，与让模型在内部多算几步再提交结论，是两个独立选择。前者改变一次预测覆盖多少内容，后者改变两次可见输出之间发生什么。

### Large Concept Model 怎样预测下一句话

如 @fig-concept 所示，上排把一句话拆成离散符号，下排则把「正在行驶」「接近弯道」「开始转向」组织成语义单元。Large Concept Models（LCM）[[28]](#ref-28) 选择句子作为可操作的概念边界，利用 SONAR 编码器将不同语言的句子映射到共享空间。一个句子可能包含多个事实，这里的概念粒度来自分句与编码方式。

![离散 Token 预测与连续句向量预测，色块表示向量分量](images/concept.png){#fig-concept}

设第 $i$ 个句子为 $s_i$。语义编码器生成 $z_i=E_{\rm semantic}(s_i)$，因果 Concept Transformer 根据 $z_{\le i}$ 产生条件表示，预测头给出 $\hat z_{i+1}$，最后由语义解码器恢复文本。

::: {.overflow-auto}
$$
\hat z_{i+1}=F_\theta(z_{\le i}),\qquad
\hat s_{i+1}=D_{\rm semantic}(\hat z_{i+1}).
$$
:::

直接回归配合平方损失，最优点预测是条件均值。汽车可能继续直行也可能转向，均值未必对应自然的一句话。扩散式 LCM 则对下一句向量加噪，在历史概念条件下学习去噪，推理时从噪声逐步生成一个可能的后续向量。与 1.8 的扩散建模类似，采样步数也会进入延迟预算。

若每句平均含 20 个 Token，高层序列位置可能只剩约二十分之一，文本编码与解码依然要处理原始内容。对运维日志还应先做一次编码再解码的往返测试。若 12 秒在这个阶段就变成「十几秒」，即使下一概念预测完全正确，也无法凭高层向量可靠恢复精确阈值。

### 从显式思维链到连续状态迭代

显式思维链先把中间结论变成离散 Token，再把选中的 Token 嵌入送回模型。Coconut [[29]](#ref-29) 在连续推理区间把最后一层隐藏向量直接作为下一位置的输入嵌入。@fig-latent 下排的三个圆表示这种反馈，离开潜空间区间后才恢复文本输出。

![显式语言步骤与连续隐藏状态反馈，虚线框内仍需多次模型计算](images/latent.png){#fig-latent}

可以把迭代抽象为 $h_{k+1}=F_\theta(h_k,c)$、$y=D_\psi(h_K)$。这里的 $c$ 可包含历史上下文，若实现沿序列追加潜在位置，KV 也会继续增长。Coconut 训练时逐阶段把显式推理步骤换成连续位置，让剩余语言步骤和答案提供监督。省掉中间采样并不会自动消除这 $K$ 次有先后依赖的前向计算。

NextLat [[30]](#ref-30) 给 Token 预测增加下一潜在表示的预测任务。用 $\mathcal L=\mathcal L_{\rm token}+\lambda\mathcal L_{\rm latent}$ 概括，前一项约束可见输出，后一项鼓励内部状态支持后续转移。联合训练目标本身没有规定上线后必须执行多少次隐式迭代。StepJEPA [[31]](#ref-31) 的预印本进一步把逻辑步骤编码成潜在状态，训练步骤间的表示预测、按需文本解码和自适应停止。能否在开放任务中可靠判断何时停止，仍需单独验证。

| 机制 | 主要改变什么 | 运行时要数什么 |
|---|---|---|
| 1.7 的循环 Transformer | 深度方向复用网络层 | 实际经过的层次数 |
| JEPA | 监督在哪个空间计算 | 编码位置与预测位置 |
| LCM | 自回归单元的粒度 | 句向量数、采样步和语义解码量 |
| 连续潜空间推理 | 中间状态怎样反馈 | 隐式迭代数和新增缓存位置 |

这些选择可以同时存在。对需要审计的配置判断，即使内部用连续状态完成比较，最终也应输出能核验的数值和原始证据。只看生成的文字变短，很难知道模型究竟节约了计算，还是把计算移到了不可见的内部步骤。

## 新架构的计算与系统分析

设日志已经读完，推理引擎正准备生成第一个回答 Token。它需要为这个请求保留多少数据？生成下一步要搬动多少数据？哪些操作能并行？这三个问题分别影响可容纳的请求数、带宽需求和执行时间。

### 训练、Prefill 与 Decode 的不同约束

记序列长度为 $T$，隐藏宽度为 $d$，每层循环状态有 $S$ 个元素，内部学习器有 $P_m$ 个参数。下表只比较序列核心，固定网络宽度与头数，省略共同的输入输出投影和 FFN。训练可以并行取得整段输入，Prefill 还要留下可供续写的状态，Decode 则从已有状态推进一步。

| 架构 | 整段序列的主要工作 | 单请求跨步保留 | 关键执行特征 |
|---|---|---|---|
| 全注意力 | $O(T^2d)$ | $O(Td_{\rm KV})$ | 分块矩阵乘、Softmax |
| 线性注意力 | 常见递推 $O(TS)$ | $O(S)$ | 外积、矩阵向量乘 |
| Mamba | 固定状态宽度下随 $T$ 线性增长 | SSM 与卷积状态 | Scan 或 SSD 分块 |
| RWKV-7 | $O(TS)$ 的结构化递推 | 矩阵与移位缓存 | 定向擦除与写入 |
| TTT | 每个内部批次的前向、求导和更新 | $O(P_m)$ 及更新所需数据 | 块内梯度与前缀归约 |
| Titans | 短程注意力加记忆读写 | 局部 KV、记忆和动量 | 融合位置约束执行顺序 |
| H-Net | 各分辨率上的工作量之和 | 各层状态与路由信息 | 变长压实与展开 |
| JEPA | 编码器和预测器各自的计算 | 由下游使用方式决定 | 训练可能另有目标分支 |
| LCM | 语义编码、概念序列计算与解码 | 取决于概念主干 | 生成一句话可能包含多步采样 |

这里 $d_{\rm KV}$ 表示每个位置的缓存宽度。固定大小的最终状态并不意味着训练激活也是常数。若反向要访问每一步的 $S$ 个元素，全部保存就是 $TS$ 个元素。每 $Q$ 步存一份边界状态，反向重算一块，可以把这部分峰值降到约 $(T/Q+Q)S$，代价是额外前向工作。这个估算假设逐块反向且块内保留全部状态，未计入投影激活和并发工作区。

### 128K 日志需要多少常驻状态

沿用全书的 LLMSys 参考规格 V1.2 [[32]](#ref-32) 中的冻结配置。LLMSys-50B Dense 与 LLMSys-500B-A40 是教学配置，分别有 50,416,609,280 和 501,384,950,784 个 Backbone 参数。后者每个 Token 名义激活 39,340,422,144 个参数。两者都另有 80B N-gram 表，融合投影已计入 Backbone。下文只统计每请求的动态状态，$1\mathrm K=1024$，容量按二进制单位计算。

Dense 的 64 层按三层 Gated DeltaNet（GDN）接一层 Gated GQA 的方式重复 16 次。矩阵状态按 64 个值头分配，不能用共享键的 16 个头代替。记 $T$ 为已经缓存的历史长度，单请求三项分别为

::: {.overflow-auto}
$$
\begin{aligned}
M_{\rm KV}&=16\times T\times 2\times4\times256\times2
=T\times64\ \mathrm{KiB},\\
M_{\rm rec}&=48\times64\times128\times128\times4
=192\ \mathrm{MiB},\\
M_{\rm conv}&=48\times12288\times4\times2=4.5\ \mathrm{MiB}.
\end{aligned}
$$
:::

第一行的两个 2 分别表示 K 与 V、BF16 每元素字节数。矩阵状态使用 FP32，卷积用 BF16 四槽。32K 时合计约 2.192 GiB；128K 时 KV 为 8 GiB，合计约 8.192 GiB。若为 32 个独立的等长请求分配状态，仅这一项就要约 262.14 GiB，尚未考虑权重、分页余量和设备间复制。

MoE 参考模型采用 48 层 DSA。每个位置每层保留 512 维潜在 KV 和 64 维位置分量，每四层共享一组索引位置，因而有 12 份独立的 128 维索引键缓存。BF16 下

::: {.overflow-auto}
$$
M_{\rm DSA}=2T[48(512+64)+12\times128]
=T\times57\ \mathrm{KiB}.
$$
:::

128K 时主缓存为 6.75 GiB，索引键为 0.375 GiB，共 7.125 GiB。Top-2048 限制的是一个查询实际选中的主缓存条数。下一次查询可能选中不同位置，因此整段历史还得保留。若索引键也逐层独立存储，斜率会升到每 Token 66 KiB。

下面蓝线把 Dense 的 64 层全部换成相同头配置的 Gated GQA，橙线只计 64 层矩阵状态，绿线采用可调的混合层数。默认 256K 时三者分别为 64、0.25 和约 16.192 GiB。尝试把 GQA 层数从 16 调到 4，再把矩阵从 32 bit 调到 16 bit。前一次主要改变长序列斜率，后一次改变截距。橙线省略附加缓存，只是容量下界示例。

<iframe src="images/lab.html#capacity" title="三种架构的容量与读写交点" width="100%" height="850"></iframe>

换用实数 Mamba-2 式状态时，按实际形状计算 $M_{\rm SSM}=LHPNb_s$，其中 $L,H,P,N,b_s$ 分别为层数、头数、每头通道数、状态维度和元素字节。Mamba-3 还要核对复数布局、上一步端点和 MIMO 投影暂存。快权重也有类似的附加项。假设每层每头有一个 $128\times128$ 的 FP32 线性记忆，48 层、64 头的权重就是 192 MiB，再为每个参数保存一个 FP32 动量就变成 384 MiB。若梯度原地消费，不必再常驻第三份同尺寸缓冲。

### 容量持平与流量持平为什么相差近一倍

每替换一层 GQA，就省下每个历史位置 4 KiB 的 KV，新增 4096 KiB 矩阵和 96 KiB 卷积缓存。容量交点为 $(4096+96)/4=1048$ 个 Token。这个交点与替换层数无关，因为节省量和新增量都正比于替换层数。

Decode 的算法逻辑流量换了一套计数。假定 GQA 读完历史并追加一项，GDN 把矩阵读写各一次，卷积读取四槽、写入一个新槽。每层每步按 KiB 计，

::: {.overflow-auto}
$$
D_{\rm GQA}=4(T+1),\qquad
D_{\rm GDN}=2\times4096+96+24=8312.
$$
:::

解得 $T=2077$。例如 $T=1536$ 时，一层 GQA 已占用 6144 KiB，大于 GDN 的 4192 KiB；但它每步只搬 6148 KiB，仍低于 GDN 的 8312 KiB。**容量更小和每步搬得更少，在这段区间内给出了相反的排序。**

128K 历史下，Dense 读 8192 MiB 旧 KV，写 0.0625 MiB 新 KV，另有 384 MiB 矩阵读写和 5.625 MiB 卷积读写，共 8581.6875 MiB。DSA 若每层读取 2048 条历史主 KV，仅需 $48\times2048\times576\times2=108$ MiB，但扫描 12 份索引键要读 384 MiB。两项共 492 MiB，再追加 57 KiB。主注意力稀疏后，索引访问反而占了历史读取的大头。

上述数字没有把逻辑字节直接折算成设备延迟。片上驻留可能减少 HBM 访问，非连续 Gather、重复加载和未融合中间结果又会放大流量。单请求 Decode 还要读大量权重，批处理可让多个请求复用同一组权重，却很难让无关请求复用各自的递推矩阵。需要分别观测权重、状态和临时缓冲的实际读写。

### 替换序列层后重新核算参数与 FLOPs

以全 GQA 对照为例，保留宽度 $d=6144$、FFN、词表和融合投影。GQA 的查询头数 $h=32$、KV 头数 $g=4$、头宽 $a=256$。GDN 的键宽 $K=2048$、值宽 $U=8192$、值头数 $h_v=64$。按参考配置，单层序列模块的参数量为

::: {.overflow-auto}
$$
\begin{aligned}
G&=d(3ha+2ga)+2a=163{,}578{,}368,\\
A&=d(2K+3U+2h_v)+4(2K+U)+2h_v+128\\
 &=176{,}996{,}608.
\end{aligned}
$$
:::

$G$ 中的 $3ha$ 覆盖查询、输出门和输出投影。$A$ 第二项来自四抽头深度卷积，最后两项计入衰减相关参数和归一化。替换后 Backbone 变为 $50{,}416{,}609{,}280+48(G-A)=49{,}772{,}533{,}760$，另加相同的 80B 表。即使层数相同，参数预算也已经变化。

令 $t$ 为本次查询可见的位置数，包含当前位置，乘加算两次 FLOP。GQA 核心每层为 $4h a t$，GDN 逐步递推为 $h_v(7d_kd_v+2d_v)$，其中 $d_k=d_v=128$。计入投影、短卷积与 GDN 输出端算术，单层对应的前向计数为

::: {.overflow-auto}
$$
\begin{aligned}
F_G(t)&=2(G-2a)+4h a t,\\
F_A&=2(A-2h_v-128)+h_v(7d_kd_v+2d_v)+h_v(5d_v+1).
\end{aligned}
$$
:::

$F_A$ 第一项中已含卷积乘加。全网沿用参考估算器的矩阵口径，包含一次完整词表输出和 N-gram 融合投影，查表不按稠密矩阵乘计算。下表取 $t=131072$，即已有 131071 个历史位置再推进一步。与上面按 128K 旧历史统计流量相差一个当前位置。

| 单请求单步 | Dense 混合 | 全 Gated GQA 对照 | MoE DSA |
|---|---:|---:|---:|
| 主注意力配对（GFLOPs） | 68.719 | 274.878 | 13.690 |
| GDN 递推核心（GFLOPs） | 0.353 | 0 | 0 |
| 索引打分（GFLOPs） | 0 | 0 | 12.885 |
| 全网估算（GFLOPs） | 166.855 | 371.370 | 103.644 |

全 GQA 总量由混合总量加 $48[F_G(t)-F_A]$ 得到。DSA 的 Decode 在潜在空间完成，每个入选位置计 $2h(2r+p)$，其中 $h=64,r=512,p=64$，主项为 $48\times2048\times2h(2r+p)$。每层另计 $2hr(n+v)$ 的等价投影，$n=v=128$。索引打分为 $12\times2\times32\times128\times t$，还会随历史增长。

这些估算省略 Softmax、Top-k 选择和部分归一化、门控非线性等操作，未给专家通信计时。Prefill 应对所有查询求和，GDN 默认采用分块路径，DSA 可显式展开 KV，两者都需要更换计算公式。纯递归橙线没有指定投影与读出结构，不能据它推导全网 FLOPs，更不能把表中计算量之比当作同质量的加速比。

### Roofline 与 MIMO 的状态复用

令一次内核执行 $F$ 次浮点运算，在选定存储层次搬动 $D$ 字节，算术强度为 $I=F/D$。带宽为 $BW$，相应精度的峰值为 $P_{\rm peak}$，Roofline 上界满足

::: {.overflow-auto}
$$
P_{\rm attainable}\le\min(P_{\rm peak},BW\cdot I),\qquad
I_*=\frac{P_{\rm peak}}{BW}.
$$
:::

看一个理想化的 MIMO 写入。$128\times128$ 的 FP32 矩阵读写一次共 128 KiB，累加 $R$ 个外积需要 $2R\times128^2$ FLOPs。忽略其他数据，强度为 $R/4$ FLOP/B。若每个外积都单独读写矩阵，分母也要乘 $R$，强度就退回 0.25 FLOP/B。**多路写入能否共享同一次状态访问，决定了提高秩有没有带来复用。**

实验默认峰值 120 TFLOP/s、带宽 3 TB/s，转折强度为 40 FLOP/B，秩为 4 时上界只有 3 TFLOP/s。把峰值调到 30、带宽调到 6，转折点移到秩 20。此后继续增加秩，性能上界变平，运算总量却继续增加。

<iframe src="images/lab.html#roof" title="状态复用与 Roofline 性能上界" width="100%" height="660"></iframe>

这条曲线只描述一次外积累加的理想上界。输入投影、寄存器压力、状态分片、同步与输出读出都可能改变实际时间。TTT-MLP 同样增加计算，却可能引入无法与前向重叠的内部求导。只有结合关键路径与实际带宽，才能判断多出来的算术能否利用原本空闲的计算单元。

### 推理引擎怎样管理可变状态

设推理引擎在 96K 处把请求分叉，分别试算「变更已生效」和「变更被撤销」。只追加的 KV 可以共享只读前缀，分叉后再分配新页。递推状态被原地覆盖，若两个分支共用一份可写矩阵，后执行的分支会看到另一个分支的修订。引擎需要在切口复制状态，或保存检查点并从最近的检查点重放。

以 Dense 为例，单份固定状态是 196.5 MiB。每隔 4096 个位置留一份，128K 内留下 32 份就要 6288 MiB，尚未计入 KV。检查点越稀，回滚要重放的前缀越长。对快权重还要恢复动量、未提交的内部批次及各级时钟。跨设备迁移时，传输一份最终状态和传输所有可回退的版本有完全不同的代价。

低精度写回也有时间效应。设一次量化引入 $\epsilon_t$，标量递推误差满足 $e_t=a_te_{t-1}+\epsilon_t$。当 $|a_t|\le\rho<1$、$|\epsilon_t|\le\epsilon$ 且初始误差为零，便有 $|e_T|\le\epsilon(1-\rho^T)/(1-\rho)$。越想长久保留状态，最坏情况下误差也可能保留越久。矩阵更新还要检查转移矩阵乘积的范数。Shin 的联合量化预印本 [[33]](#ref-33) 在所测 GDN 混合模型和 Mamba-2 混合对照上观察到不同的低比特敏感性。不能从 KV 可以用某个位宽，直接推出循环状态也可以。

对芯片和编译器，值得分别测量扫描、块矩阵乘、变长路由和内部梯度，检查融合后有没有额外写回。对服务端，先固定同一批原始日志，验证最新阈值、历史证据定位和推理结论，再报告首 Token 延迟、每步延迟分位数、峰值状态、每任务 FLOPs 与每秒正确完成的任务数。当模型一次输出一个字节、一个句子或一个潜在步骤时，单独比较 Token/s 已经失去了共同的分母。

回看 @fig-timeline，沿年份横向读，可以看到同一时期的研究分别在改变序列计算、记忆更新、信息粒度和监督空间。混合架构已经提供了可直接核算的层序和缓存布局。多频神经记忆、概念级生成和潜空间推理还要在相同任务质量和端到端成本下检验其适用范围。

![2023—2026 年的代表性研究方向，按公开工作与研究主题排列，非继承关系](images/timeline.png){#fig-timeline}

## 总结与思考

日志中的请求按新阈值超时了 3 秒，但仅保存 12 秒这个最新值，无法证明最初的设定是 30 秒。架构设计首先要决定哪些历史必须能追溯，哪些关联允许改写，哪些计算可以推迟到更高层。随后才轮到算力与存储的取舍。在本节的 Dense 配置中，单层替换在 1048 个历史位置达到容量持平，到 2077 个位置才达到每步逻辑流量持平。把同样的判断带到预测空间，还要多问一句，模型压缩掉的细节里，有没有下一次决策恰好需要的证据？

## 参考与引用

1. []{#ref-1}**论文** Gu 等，[Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)，2021，arXiv:2111.00396
2. []{#ref-2}**论文** Gu、Dao，[Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)，2023，arXiv:2312.00752
3. []{#ref-3}**论文** Dao、Gu，[Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)，2024，arXiv:2405.21060
4. []{#ref-4}**论文** Lahoti 等，[Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569)，2026，arXiv:2603.15569
5. []{#ref-5}**论文** Lieber 等，[Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)，2024，arXiv:2403.19887
6. []{#ref-6}**论文** NVIDIA 等，[Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624)，2025，arXiv:2504.03624
7. []{#ref-7}**论文** NVIDIA，[Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2512.20848)，2025，arXiv:2512.20848
8. []{#ref-8}**论文** Zuo 等，[Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance](https://arxiv.org/abs/2507.22448)，2025，arXiv:2507.22448
9. []{#ref-9}**模型卡** LiquidAI，[LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B-Base/blob/main/README.md)，main
10. []{#ref-10}**论文** Peng 等，[RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)，2023，arXiv:2305.13048
11. []{#ref-11}**论文** Peng 等，[Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence](https://arxiv.org/abs/2404.05892)，2024，arXiv:2404.05892
12. []{#ref-12}**论文** Peng 等，[RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456)，2025，arXiv:2503.14456
13. []{#ref-13}**论文** Sun 等，[Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)，2023，arXiv:2307.08621
14. []{#ref-14}**论文** Beck 等，[xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517)，2024，arXiv:2405.04517
15. []{#ref-15}**论文** Ba 等，[Using Fast Weights to Attend to the Recent Past](https://arxiv.org/abs/1610.06258)，2016，arXiv:1610.06258
16. []{#ref-16}**论文** Sun 等，[Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620)，2024，arXiv:2407.04620
17. []{#ref-17}**论文** Behrouz 等，[Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)，2025，arXiv:2501.00663
18. []{#ref-18}**技术文章** Behrouz、Mirrokni，[Introducing Nested Learning: A new ML paradigm for continual learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/)，Google Research，2025
19. []{#ref-19}**论文** Yu 等，[MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185)，2023，arXiv:2305.07185
20. []{#ref-20}**论文** Pagnoni 等，[Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871)，2024，arXiv:2412.09871
21. []{#ref-21}**论文** Hwang 等，[Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)，2025，arXiv:2507.07955
22. []{#ref-22}**论文** Assran 等，[Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)，2023，arXiv:2301.08243
23. []{#ref-23}**论文** Bardes 等，[Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471)，2024，arXiv:2404.08471
24. []{#ref-24}**论文** Assran 等，[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)，2025，arXiv:2506.09985
25. []{#ref-25}**论文** Mur-Labadia 等，[V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning](https://arxiv.org/abs/2603.14482)，2026，arXiv:2603.14482
26. []{#ref-26}**论文** Balestriero、LeCun，[LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544)，2025，arXiv:2511.08544
27. []{#ref-27}**论文** Maes 等，[LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312)，2026，arXiv:2603.19312
28. []{#ref-28}**论文** LCM team 等，[Large Concept Models: Language Modeling in a Sentence Representation Space](https://arxiv.org/abs/2412.08821)，2024，arXiv:2412.08821
29. []{#ref-29}**论文** Hao 等，[Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769)，2024，arXiv:2412.06769
30. []{#ref-30}**论文** Teoh 等，[Next-Latent Prediction Transformers Learn Compact World Models](https://arxiv.org/abs/2511.05963)，2025，arXiv:2511.05963
31. []{#ref-31}**论文** Elshabrawy 等，[StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models](https://arxiv.org/abs/2611.40377)，2026，arXiv:2611.40377
32. []{#ref-32}**参考规格** LLMSys，[LLMSys 参考模型与计算规范](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md)，V1.2
33. []{#ref-33}**论文** Shin，[Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968)，2026，arXiv:2611.38968
