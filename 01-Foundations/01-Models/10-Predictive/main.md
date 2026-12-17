<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.10 超越传统 Transformer (DONE)

::: {.source-credit}
By: 张嘉瑶, ZOMI
:::

## 长序列中的历史、状态与预测目标

一份 128K Token 的运维日志里，大多数行写着「健康检查正常」。第 17 行把服务 A 的超时阈值设为 30 秒。到 96K Token 附近，阈值改为 12 秒。最后一次请求耗时 15 秒。现在请模型交付三项可以逐一核验的结果。

| 问题 | 正确输出 | 需要保留的信息 |
|---|---|---|
| 现在用哪个阈值？ | 12 秒 | 服务 A 最后一次有效修订 |
| 最初的配置在哪里？ | 30 秒，第 17 行 | 旧值与来源的对应关系 |
| 请求是否超时？ | 是，超出 3 秒 | 将请求耗时与生效值比较 |

只保存最新值，就能回答第一问和第三问。把 30 覆盖成 12 的那次写入，却可能让第二问永远失去依据。反过来，保留全部日志也不保证模型选对记录。服务 A1 的配置、服务 AA 的告警，甚至旧阈值本身，都可能干扰最后一次检索。

这次取舍还有两笔不同的成本。在全书参考配置 [[1]](#ref-1) 中，把一层 GQA 换成 Gated DeltaNet（GDN），**已有历史达到 1048 Token 时，常驻状态容量持平。到 2077 Token，生成一步的逻辑读写量才持平。** 中间有一段上下文，换成递推层可以容纳更多请求，每个请求推进一步却要搬更多数据。

@fig-axes 把四个架构维度放在三条阅读路径上。沿左边的序列混合与记忆更新看，哪些历史还可以单独寻址？沿中间的信息组织看，成百上千条心跳是否都要参与全局计算？沿右边的预测目标看，怎样让训练信号奖励能定位证据的表示？三条路径可以组合，最终都要回到下面的三项输出检验。

![从同一份日志追踪历史更新、证据读取和预测结果](images/navigation.png){#fig-axes}

把输入记作 $x_t$，读完后保留的状态记作 $s_t$。更新 $\mathcal U$ 决定哪些信息能留到以后，读取 $\mathcal R$ 从状态取出当前所需的内容，预测头 $\mathcal P$ 把它转为任务输出。

::: {.overflow-auto}
$$
s_t=\mathcal U_\theta(s_{t-1},x_t),\qquad
h_t=\mathcal R_\theta(s_t,x_t),\qquad
\hat z_{t+\Delta}=\mathcal P_\phi(h_t).
$$
:::

这样分解还有一个好处。最新值和原始行号可以由两条路径给出，例如用一张按服务更新的表回答当前值，用保留行号的日志索引核对原文。判断是否超时只需消费最新值。后面会用同一批日志测试，把检索和判断交给同一个模型时，三项结果是否总是一起变好。

## 递推状态与混合序列层

1.5 已经介绍 Delta Rule、分块计算和 State Cache。这里比较两种不同的写入。Mamba 让输入决定旧状态沿时间保留多少，RWKV-7 还能沿键的方向擦除旧关联。对服务 A 的一次修订，前者要跨过漫长的心跳区间，后者还要避免误改 A1。

### Mamba 怎样选择写入时机

先看一维状态空间模型（SSM）。设 $\dot h=-h+u$，在长度为 $\Delta_t$ 的一段时间里保持输入 $u_t$ 不变。将方程乘 $e^\tau$ 后积分，就得到零阶保持（ZOH）下的一步更新。

$h_t=e^{-\Delta_t}h_{t-1}+(1-e^{-\Delta_t})u_t$。当 $\Delta_t=0.001$，旧值保留约 99.9%。当 $\Delta_t=\ln 10$，旧值只剩 10%。若连续一万次步长都为 0.001，最早的贡献仍会衰减到约 $4.54\times10^{-5}$。长程保留需要检查一整段转移的乘积。这个标量例子用精确 ZOH，常见选择性扫描实现对输入项用 $\Delta_t B_tu_t$ 近似，两者在大步长时差别明显。

:::: {.callout-note collapse="true" title="从连续系统到 S4 的固定卷积核"}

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

S4 [[2]](#ref-2) 从 HiPPO 的历史函数投影出发，利用正规矩阵加低秩修正的结构，在合适基底中把转移生成元写成对角加低秩形式。计算核的生成函数时，对角部分的求逆退化为逐元素运算，低秩部分可用 Woodbury 恒等式修正，再从频域恢复卷积核。上面的 ZOH 用来解释离散化，S4 原文构造高效核时使用双线性变换 $\bar A=(I-\Delta A/2)^{-1}(I+\Delta A/2)$。两种方法都会保留时不变系统的卷积结构。

::::

固定核适合按时间距离分配权重。日志却可能在两条配置之间插入任意多条心跳。以 Mamba 论文中的复制实验 [[3]](#ref-3) 为例，观察 @fig-copy 左侧，同色方块从输入移到输出的距离固定。右上角插入空白后，每次要跨过的距离都变了。右下角还要求认出再次出现的线索，再找回它后面的内容。这些任务要求模型识别内容和位置的关系。

![固定间隔复制、选择性复制和关联回忆。Gu 与 Dao，Mamba 图 2，CC BY 4.0](images/copy.png){#fig-copy}

Mamba 将一个通道的标量输入扩展为 $N$ 维状态。用 $u_t$ 表示投影、短因果卷积和激活后的特征，选择分支产生 $B_t=f_B(u_t)$、$C_t=f_C(u_t)$ 和正步长 $\Delta_t=\operatorname{softplus}(b_\Delta+f_\Delta(u_t))$。省略通道下标，有

::: {.overflow-auto}
$$
h_t=e^{\Delta_t A}h_{t-1}+\bar B_t u_t,\qquad
y_t=C_t h_t+D u_t.
$$
:::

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

扫描解决了时间依赖，硬件上的另一个问题是大量逐元素操作难以用满矩阵单元。Mamba-2 的结构化状态空间对偶性（Structured State Space Duality，SSD）[[4]](#ref-4) 从状态矩阵的结构入手。取一个头，设 $x_t\in\mathbb R^P$，$b_t,c_t\in\mathbb R^N$，$H_t\in\mathbb R^{N\times P}$。把输入步长吸收到 $b_t$，转移约束为同一头内共享的标量乘单位阵，暂略直通项。

::: {.overflow-auto}
$$
H_t=a_t H_{t-1}+b_t x_t^\top,\qquad y_t^\top=c_t^\top H_t.
$$
:::

把递推展开，位置 $j$ 的输入在位置 $t$ 的系数是 $c_t^\top b_j$ 乘以中间所有保留系数。若 $X,B,C$ 分别按行叠放输入、写入和读取向量，整段输出就是 $Y=[L\odot(CB^\top)]X$。其中 $L_{tj}=\prod_{k=j+1}^t a_k$ 对 $j\le t$ 成立，未来位置的系数为零。过去的输入跨越任意切口，只能经由切口处的 $N$ 维状态影响每个输出通道，因而矩阵左下方的跨段子块秩至多为 $N$。

沿 @fig-ssd 下半部的箭头读一次分块算法。橙色路径直接算块内输出，绿色路径把块内输入折算成块末状态，黄色路径传递块间状态，蓝色路径把入口状态投影到块内各位置。最后相加的两部分恰好覆盖 $j$ 在当前块内和当前块前的所有情形。

![半可分矩阵的四类子计算。Dao 与 Gu，Mamba-2 图 5，CC BY 4.0](images/ssd.png){#fig-ssd}

:::: {.callout-note collapse="true" title="SSD 推导与复算 · 半可分矩阵、块边界和 NumPy 实现"}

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

用长度 1、16、31 和六种块长交叉组成 18 组测试，覆盖零衰减和不完整尾块。与逐步递推对照，双精度输出的最大绝对误差约为 $2.66\times10^{-15}$。

::::

在下面的实验中，$b_t=c_t=x_t=1$。把块长从 4 调到 8，第 12 行总输出仍为 $1+0.9+\cdots+0.9^{11}\approx7.1757$，但第 12 行在这两种划分中都恰好位于块内第 4 个位置。再把观察位置调到 8，就能看到同一个输出从两条路径汇合变成完全由块内计算得到。

<iframe src="labs/lab.html#ssd" title="SSD 分块与跨块状态" width="100%" height="850"></iframe>

块长 $Q$ 增大，块间传递次数缩减到约 $T/Q$，块内因果配对却增加到约 $T(Q+1)/2$。实现可以用更多规则的矩阵乘换取更高吞吐。Decode 每次只来一个位置，直接维护 $H_t$ 即可。两种执行方式复用相同参数，浮点归约次序不同会带来数值误差。

### Mamba-3 的离散化、复数状态与 MIMO

SSD 把矩阵单元引入了整段计算。单步生成仍要把状态读出来、做一次外积更新、再写回去。Mamba-3 [[5]](#ref-5) 同时改变时间积分方式、状态的运动方式和一次状态访问能承载的计算量。

对照 @fig-mamba3 左右两列。右侧取消了左侧的短卷积分支，在进入 SSM 之前对 B、C 分支归一化并引入与输入相关的旋转。黄色投影把多路输入送入同一块状态，再将多路读出合并。改变的是一次访问里能完成的运算。

![Mamba-2 与 Mamba-3 的块结构。Lahoti 等 [[5]](#ref-5)，图 2，CC BY 4.0](images/mamba3.png){#fig-mamba3}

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

多输入多输出（MIMO）进一步把单个外积换成多个外积之和。仅看一次写入与读取，令 $B,C\in\mathbb R^{N\times R}$、$X\in\mathbb R^{P\times R}$，则 $\Delta H=BX^\top$，$Y=C^\top H$。状态仍为 $N\times P$，单次写入秩上限从 1 提升到 $\min(N,P,R)$。投影、输入暂存和输出归并也会增加，收益取决于状态能否留在片上完成这 $R$ 路工作。原文 [[5]](#ref-5) 在 1.5B 规模报告 MIMO 的平均下游准确率比其 Gated DeltaNet 基线高 1.8 个百分点。这个实验只支持对应训练条件下的质量比较。

### RWKV-7 如何定向改写关联

假设心跳中的 A 和 A1 有相近的键。若所有通道都按同一个标量衰减，A 的更新很难只擦掉自己的旧值。RWKV-7 Goose [[6]](#ref-6) 在时间混合分支里保留每头一个矩阵，并让输入决定哪些方向的关联该削弱。通道混合分支负责同一位置上的非线性变换。

观察 @fig-goose 右侧，Token Shift 在底部准备相邻输入，Weight Prepare 产生递推所需的一组向量。横穿 WKV7 Kernel 的粉色箭头连接前后两步，竖向 Readout 则回到当前层的输出。这两条路径分别决定下一步保留什么、当前层暴露什么。

![RWKV-7 的残差块与 Time Mix 内部结构。Peng 等，原文图 1，CC BY 4.0](images/goose.png){#fig-goose width=84%}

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

@fig-update [[6]](#ref-6) 中括号里的蓝色对角阵逐列衰减旧记忆，橙色外积提供秩一修正。实现可以先算 $S_{t-1}\hat\kappa_t$，再沿 $a_t\odot\hat\kappa_t$ 扣回，最后按右侧的 $\tilde k_t$ 写入新值。向量 $a_t$ 给各坐标不同的更新幅度，擦除与写入可以使用不同方向。核心读出为 $S_tr_t$，完整层还包括额外的当前输入贡献、归一化、门控与投影。

![对角衰减、定向擦除和新外积写入。Peng 等，RWKV-7 图 2，CC BY 4.0](images/update.png){#fig-update}

直接构造 $A_t$ 再做矩阵乘会掩盖这个结构。先做一次矩阵向量乘和两次外积，只需 $O(d_vd_k)$ 工作。一般矩阵的连乘虽有结合律，合成后却未必仍是对角加一个秩一项；将标量 SSD 内核直接用于这里会漏掉方向间的耦合。

其他循环层也可以用「更新是否随内容改变、读出需要什么」来比较。矩阵记忆能让不同键共享存储，但如果写入后两段不同的历史已经得到相同状态，任何后续查询都无法区分这两段历史。

| 循环层 | 写入或衰减 | 读取与执行 |
|---|---|---|
| RWKV-4 [[7]](#ref-7) | 按通道累计带时间衰减的加权值与权重和 | WKV 做归一化，接收门控制输出 |
| RWKV-5 Eagle、6 Finch [[8]](#ref-8) | Eagle 用多头外积，Finch 引入随输入变化的衰减 | 从各头的矩阵读出，另存移位历史 |
| RetNet [[9]](#ref-9) | 每头按 $\gamma$ 衰减，再加入 $v_tk_t^\top$ | 几何衰减核可并行、递推或分块执行 |
| xLSTM [[10]](#ref-10) | 指数门调节写入，sLSTM 用标量记忆，mLSTM 用矩阵 | mLSTM 用归一化向量校正矩阵读数，还要保留该向量 |

### 在哪些层保留逐位置访问

如果只给少数层保留访问原始位置的能力，服务端需要同时管理两类历史。以 @fig-nem 上排的 Nemotron-H-8B [[11]](#ref-11) 为例，从 1 开始数，最左边的 Mamba-2 与 FFN 重复三次，占第 1 到 6 层。中间 11 层为一组，第二个位置是粉色的 Attention，整组重复四次。末尾再加一对 Mamba-2 与 FFN。

![Nemotron-H 的真实层序，重复次数标在每组右下角。NVIDIA [[11]](#ref-11)，图 2，CC BY 4.0](images/nemotron.png){#fig-nem}

因此 52 层中，只有**第 8、19、30、41 层**按位置追加 KV。另有 24 个 Mamba-2 层维护递推和卷积状态，24 个 FFN 层不需要历史缓存。按论文表 1 的 8 个 KV 头、32 个查询头和 4096 维宽度，以每头 128 维、BF16 存储为例，四层每个位置合计 $4\times2\times8\times128\times2=16$ KiB。128K 历史对应 2 GiB KV，递推和卷积状态还要另计。

这些层保留的是历史位置的投影。若必须返回第 17 行原文，仍要让输出的行号能回查日志。MoE 可以改变同一个位置激活哪些参数，例如 Jamba [[12]](#ref-12) 和 Nemotron 3 Nano [[13]](#ref-13) 都采用这种组合。Falcon-H1 [[14]](#ref-14) 在层内并行组合分支，LFM2.5-2.6B-Base [[15]](#ref-15) 则穿插短卷积和 GQA。判断历史成本时，首先找出哪些分支保留了长度轴。

### 容量持平与流量持平为什么相差近一倍

现在换回 LLMSys-50B Dense 的教学配置。下面所有服务算例用 $T_{\rm past}$ 表示调用前的已缓存长度，本次查询可见 $t=T_{\rm past}+1$ 个位置。GQA 有 4 个 KV 头，每头 256 维，K 和 V 均为 BF16，每个历史位置需要 4 KiB。GDN 用 $64\times128\times128$ 个 FP32 元素保留矩阵，另有 $12288\times4$ 个 BF16 卷积元素。

每替换一层 GQA，就省下每个历史位置 4 KiB 的 KV，新增 4096 KiB 矩阵和 96 KiB 卷积缓存。容量交点为 $(4096+96)/4=1048$ 个 Token。这个交点与替换层数无关，因为节省量和新增量都正比于替换层数。

Decode 的算法逻辑流量换了一套计数。假定 GQA 读完历史并追加一项，GDN 把矩阵读写各一次，卷积读取四槽、写入一个新槽。每层每步按 KiB 计，

::: {.overflow-auto}
$$
D_{\rm GQA}=4(T_{\rm past}+1),\qquad
D_{\rm GDN}=2\times4096+96+24=8312.
$$
:::

解得 $T_{\rm past}=2077$。例如 $T_{\rm past}=1536$ 时，一层 GQA 已占用 6144 KiB，大于 GDN 的 4192 KiB；但它每步只搬 6148 KiB，仍低于 GDN 的 8312 KiB。**容量更小和每步搬得更少，在这段区间内给出了相反的排序。**

下面两幅图放大历史最短的 3072 个位置。图下的数值随滑条变化，默认是 **128K 已有历史、16 层 GQA、48 层 GDN、FP32 矩阵**。蓝色全 GQA、橙色纯矩阵下界和绿色混合模型的常驻状态分别为 32、0.25 和约 8.192 GiB。把滑条移到 1536，观察上下两幅图里蓝绿两点的顺序。再把矩阵精度改为 16 bit，两个交点分别移到 536 和 1053。

<iframe src="labs/lab.html#capacity" title="常驻状态与单步读写量的两个交点" width="100%" height="1290"></iframe>

这两个交点只比较历史状态。若内核把卷积四槽全部写回，第二个交点就会右移到 2095。若矩阵能驻留片上，HBM 流量又可能低于逻辑读写。交点回答了在什么长度下节省空间或读写，至于丢掉逐位置访问后还能否找到旧值，必须另做质量测试。

## 从递推状态到参数化记忆

如果把 $S$ 当作一个小网络的权重，读出 $Sk$ 就是一次前向计算。刚才的更新又恰好使用了预测误差。这给出一种设计新记忆的办法，先规定内部模型要学会什么，再由损失函数推导写入规则。

### 快权重与内部梯度

预训练得到的投影矩阵在一次会话中通常保持不变，可称为慢权重。快权重（Fast Weights）[[16]](#ref-16) 则以更短的时间尺度随输入改变。@fig-memory 左侧给每个历史位置分配新条目，中间覆写同一张状态矩阵，右侧用一次学习过程改变可查询的函数。中间和右侧可以指向同一块物理张量。

![历史 KV、固定形状状态与可学习的参数化记忆](images/memory.png){#fig-memory}

Test-Time Training（TTT）层 [[17]](#ref-17) 将内部学习器的参数作为隐藏状态。设慢权重把输入投影成训练视图 $k_t$、监督视图 $v_t$ 和查询视图 $q_t$。当前序列自身提供监督，外部用户无需在每一步给出正确答案。以先更新再读取为例，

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

<iframe src="labs/lab.html#delta" title="线性快权重的更新与键干扰" width="100%" height="520"></iframe>

TTT-Linear 和 TTT-MLP 分别使用线性层与小型多层网络作为内部学习器的主体。后者能学习非线性对应关系，写入时也要反传经过激活函数和各层权重。外层训练再通过整段更新轨迹优化投影、初始权重等参数。上线后即便冻结外层模型，内部梯度仍是推理计算的一部分。

逐样本更新形成串行依赖。TTT 的小批量形式允许块内各样本在同一个块首权重上计算梯度，再用因果前缀和形成各位置的更新。对线性例子，设块首为 $W_0$，则 $y_i=W_0q_i+\sum_{j\le i}\eta_j(v_j-W_0k_j)(k_j^\top q_i)$。后半项可用三角掩码和矩阵乘实现。它与同一小批量规则的直接实现等价，通常不同于每次都在最新权重上重算误差的在线更新。

### Titans 如何决定记住什么

短时间内反复出现的服务名适合留给局部 Attention，跨许多窗口仍要使用的配置可以尝试写入神经长程记忆。Titans [[18]](#ref-18) 还加入一组与当前输入无关、由训练获得的持久记忆向量。它们能承载任务先验，当前日志中的新阈值仍要通过动态路径进入模型。

以 Memory as Context（MAC）为例，设当前段刚读到「A 改为 12 秒」。@fig-mac 上方的黄色分支先用当前段的查询读取**上一段结束时**的神经记忆。检索结果、下方粉色持久向量和当前段一起进入中间的注意力分支。随后用处理后的表示更新记忆，让下一段可以取回新的关联。若要追溯最早的 30 秒，模型必须另外保存原始记录或给它分配独立的键。

![Titans 的 Memory as Context。Behrouz 等，原文图 2，CC BY 4.0](images/mac.png){#fig-mac}

:::: {.callout-note collapse="true" title="写入规则与融合位置对照"}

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

| 方案 | 读取与更新的顺序 | 需要管理的额外状态 |
|---|---|---|
| MAG | 局部注意力、神经记忆分别读出，再由门融合 | 局部 KV 和记忆的更新状态 |
| MAL | 记忆先变换序列，再送给注意力 | 记忆层状态及后续注意力的 KV |
| Nested Learning 与 Hope [[19]](#ref-19) | 让不同记忆模块按不同频率学习 | 各级参数、更新时钟和待提交的数据 |

例如三个模块每 1、2、4 步更新，单次代价为 $F_1,F_2,F_3$。平均每步更新成本为 $F_1+F_2/2+F_3/4$，每四步仍有一次三者同时到期。这是多频调度的教学例子，实际周期取决于模型。

::::

**恢复会话需要恢复写入进度。** 共享的基础权重和训练得到的持久向量可以由多个请求只读复用。当前会话的局部 KV、快权重、动量、未完成的小批量和对应位置则属于本次请求。若在修订时只保存了快权重，恢复后重复提交一次梯度，同一句配置就会生效两遍。暂停时应一起保存这些状态或保存可重放的边界，正常结束时释放会话私有副本。

## 动态分块与全局计算

前面默认每个输入位置都触发一次状态更新。再看那份日志，数百行心跳几乎只有时间戳不同，而一条很短的配置变更里，数字、单位和生效时间都可能影响答案。可以先用较小的网络处理细节，再决定哪些表示送入昂贵的全局网络。

### 从固定字节块到内容边界

MEGABYTE [[20]](#ref-20) 把字节流按固定长度分成 Patch。全局模型处理块级表示，局部自回归模型根据全局上下文和块内已有字节生成下一个字节。固定分块使张量形状规则，却可能把一个数字切到两个块里，或为高度重复的内容分配过多全局位置。

@fig-patch 上下两排都有 16 个输入、4 个块。上排每块 4 个，下排分成 6、2、3、5 个。深绿色部分得到了更细的划分，**本例的全局序列长度没有变化**。动态分块先改变计算分配，只有实际块数减少才会降低全局配对数。

![固定边界和内容相关边界，同样的块数可以有不同的局部粒度](images/patch.png){#fig-patch}

Byte Latent Transformer（BLT）[[21]](#ref-21) 用轻量字节预测器估计下一个字节的不确定性。给定前缀 $x_{<t}$，令 $p_t(b)=p(b\mid x_{<t})$，则

::: {.overflow-auto}
$$
H_t=-\sum_{b=0}^{255}p_t(b)\log_2 p_t(b).
$$
:::

若下一个字节已确定，熵为 0；若 256 种可能等概率，熵为 8 bit。熵高可以触发新块，也可以根据相邻位置的熵突增切分。它衡量的是分布的不确定性，与看到实际字节后的惊讶量 $-\log_2p_t(x_t)$ 有区别。模型确信下一字符是 0 却遇到 2 时，前者可能很低，后者却很高。

下面取一段合成熵序列，用绝对阈值和块长上限决定边界。默认高熵点在第 7、9、12 位，得到图中的四段。把上限从 8 调成 4，前面的低熵区也会被截断。比较块数和配对数，可以分清边界移动与全局工作量变化。

<iframe src="labs/lab.html#patch" title="熵驱动的字节分块" width="100%" height="560"></iframe>

### H-Net 如何恢复原始分辨率

假如把 12 个字节压到 4 个位置，预测第 2 个字节时能不能读第一个块的完整摘要？如果摘要包含第 3 个字节，就已经泄漏了未来。因果恢复要让每个位置只看到已经形成的高层状态，同时保留到当前位置为止的局部信息。

H-Net [[22]](#ref-22) 把边界检测放进网络。局部编码器产生 $\hat x_t$，令 $q_t=W_q\hat x_t$、$k_{t-1}=W_k\hat x_{t-1}$，对非零向量定义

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

把 $12\to4$ 放进一个两请求的批次，三笔开销可以分开数。

| 成本项 | 假设 | 实际要做的工作 |
|---|---|---|
| 全局配对 | 12 个字节，每 3 个压成 1 块 | 一个全局因果层从 78 对降到 10 对 |
| 局部编码与解码 | 两端各一层，每层处理所有字节 | 仍有 $12+12=24$ 次位置变换。若每端仅做一次 $d_l\times d_l$ 投影，合计 $48d_l^2$ FLOPs |
| 批内填充 | 同批另一请求有 6 块，统一填到 6 块 | 有效配对 $10+21=31$，若内核执行填充后的两个三角形，共做 42 对，多做 11 对 |

这三项单位不同，不能直接相加。Gather、Scatter 和边界预测也要花时间。若内核能按真实长度调度，最后一行的 11 对额外工作可以避免。实际部署应先固定原始字节，分别记录块数分布、填充后的形状和内核时间。

那么，节省的全局计算能换来更好的预测吗？@fig-bpb 的纵轴是验证集每字节比特数（BPB），用总负对数似然除以原始字节数，越低越好。左右两图分别匹配 GPT-3 Large 和 XL 的训练计算量与数据预算，横轴是已训练字节数。右图红色两阶段 H-Net 曲线在约 300 亿字节处越过使用 BPE 的 Transformer。橙色单阶段版本越过基线更晚。这个交叉点描述训练中的预测质量，和前面按历史长度求出的两个服务交点意义不同。

![匹配训练预算下的验证 BPB，红线为两阶段 H-Net。Hwang 等 [[22]](#ref-22)，图 3，CC BY 4.0](images/bpb.png){#fig-bpb}

## 表征预测与潜空间计算

改变序列长度之后，还可以改变监督本身。把镜头转向一个路口。一辆汽车正在接近弯道，下一帧车身反光可能随曝光变化，汽车的位置却受到惯性、道路形状和转向的约束。模型能否把主要学习能力用在后面这些关系上？

### 从预测观测到预测表示

对同一段路口视频，要求模型恢复缺失画面和要求它预测缺失画面的表示，会给出不同的学习信号。直接比较像素时，车身上的反光变化也会带来误差。把目标先编码成向量，哪些细节值得预测就取决于编码器保留了什么。

设 $c$ 指定需要预测的区域、时间或其他条件。以 I-JEPA [[23]](#ref-23) 一类带目标编码器的架构为例，

::: {.overflow-auto}
$$
s_x=E_\theta(x),\qquad s_y=E_{\bar\theta}(y),\qquad
\hat s_y=P_\phi(s_x,c),\qquad
\mathcal L_{\rm pred}=d(\hat s_y,\operatorname{sg}(s_y)).
$$
:::

$\operatorname{sg}$ 在前向返回原值，反向阻断目标分支的梯度。预测器知道要预测哪一块，却看不到该块的原始输入。若目标编码对反光不敏感，同一辆车在不同光照下可以产生相近监督。若目标编码也丢掉了方向，训练损失就无法要求模型恢复转向。哪些因素能保留下来，取决于数据、掩码、编码器和训练约束。

### 目标编码器与表示坍塌

读 @fig-ij 时先看下排。目标编码器接收整张图，从输出中取出蓝、红、黄框对应的特征作为监督。上排上下文编码器只看到可见块，三个预测分支复用同一组上下文表示，分别加入带目标位置的掩码向量。虚线把预测映射到对应位置的教师特征，预测器必须回答「指定位置有什么」，不能靠直接抄写该块的像素。

![I-JEPA 的上下文、位置条件和三个目标块。Assran 等 [[23]](#ref-23)，原文图 3](images/ijepa.png){#fig-ij width=70%}

教师的参数更新走另一条路径。训练通过预测损失更新 $\theta,\phi$，然后以 $\bar\theta\leftarrow m\bar\theta+(1-m)\theta$ 更新教师。$m$ 越接近 1，教师变化越慢。Stop Gradient 阻止两端在同一步共同追逐损失，EMA 提供变化较慢的目标。即使如此，若所有输入都被编码成常量 $c_0$，预测器也固定输出 $c_0$，距离依然可以为零。

用一个可解析的反例看这种坍塌。令 $u_i$ 为单位圆上均匀分布的 12 个点，目标为 $s_i=a u_i$，预测为 $\hat s_i=a(u_i+(\epsilon,0))$。平均平方距离是 $a^2\epsilon^2$，目标总体协方差的迹是 $a^2$。先固定 $a=1$，把偏差调到 0。再恢复默认，单独把尺度调到 0。两次损失都归零，后一次所有样本却落在了同一点。

<iframe src="labs/lab.html#jepa" title="预测误差与表示坍塌" width="100%" height="610"></iframe>

方差大也可能只是噪声大。即使协方差的迹保持不变，所有特征仍可能集中到一个方向上。因此还要检查协方差谱、下游任务上的线性可分性，以及预测器是否真正使用了上下文。可以在验证集随机打乱上下文和目标的配对，观察误差是否明显上升。

### 同一段视频，三种可见条件

I-JEPA 在静态图像中预测缺失区域。V-JEPA [[24]](#ref-24) 把遮挡扩展到时空块。若只遮住一帧的小区域，相邻帧可能直接提供近似副本。让遮挡跨越一段时间，模型就需要从更远的位置和时间推断运动关系。遮挡预测可以利用目标前后的可见信息，与只能看过去的未来预测有不同的因果条件。

**遮挡表征预测。** V-JEPA 2 [[25]](#ref-25) 的预训练在图像和视频上做遮挡预测。假设汽车在第 5 帧经过弯道，预测第 5 帧目标区域时，第 4 帧和第 6 帧都可能可见。学会根据两端补足中间过程，并不能证明模型能在第 4 帧结束时预测下一帧。

**因果未来预测。** 把输入截在第 4 帧，用 $P(s_{\le 4})$ 预测 $s_5$。训练时第 5 帧可以提供监督，推理时不可见。若道路容许直行和转向，仅凭过去可能有多个合理结果。此时验证集也必须按时间切断可见区域。

**动作条件预测。** 再提供一个动作 $a_4$，预测变为 $P(s_{\le4},a_4)$。V-JEPA 2-AC [[25]](#ref-25) 在后训练阶段冻结已训练的视频编码器，用机器人交互数据训练动作条件预测器，输入还包含末端执行器状态。路口的转向只用来解释条件变量。如何搜索动作候选、执行并根据新观测闭环修正，留给 1.11。

### V-JEPA 2.1 把监督送到哪些位置和层

设遮挡位置集合为 $M$，可见位置为 $V$，$d_i$ 是预测特征与目标特征之间的距离。V-JEPA 2.1 [[26]](#ref-26) 保留遮挡损失，又在可见区域加入上下文损失。简写成按集合平均的形式，

::: {.overflow-auto}
$$
\mathcal L_{\rm dense}
=\frac{1}{|M|}\sum_{i\in M}d_i+
\frac{1}{|V|}\sum_{i\in V}\lambda_i d_i,\qquad
\lambda_i=\frac{\lambda}{\sqrt{d_{\min}(i,M)}}.
$$
:::

$d_{\min}$ 衡量到最近遮挡块的时空距离。离缺口越近，邻域特征得到的监督就越强。若所有可见位置都被强烈要求复制自身表示，模型可能偏重局部连续性，忽略识别动作需要的全局语义。

看 @fig-v21 前三组柱。加上可见位置损失，ADE20K 分割 mIoU 从 22.2 升到 33.8，SSv2 动作分类准确率却从 72.8% 降到 62.5%。加入深层自监督后，两者分别达到 38.6 和 72.1%。动作分类收回了大部分损失，仍略低于起点。后面几组还改变了数据和模型规模，不能把全部增益归给监督位置。

![逐项加入训练组件的消融。蓝柱读左轴，橙柱读右轴。Mur-Labadia 等 [[26]](#ref-26)，图 5，CC BY-NC-ND 4.0](images/v21.svg){#fig-v21}

第三组改变的是梯度抵达编码器的路径。将三个中间层和最终层的特征沿通道拼接，经轻量 MLP 融合后送进预测器。预测器输出四组对应层的预测，每组都计算遮挡损失与上下文损失。中间层因此可以直接接收位置级监督。

:::: {.callout-note collapse="true" title="另一种防坍塌方法 · LeJEPA 的分布约束"}

LeJEPA [[27]](#ref-27) 从另一端解决稳定性问题。它把多视图表示的一致性与分布正则结合起来。SIGReg 随机选取单位方向 $u$，把一批嵌入投影为 $z_i=u^\top s_i$。标准各向同性高斯在每个方向上都投影成标准正态，可以用经验特征函数衡量偏离程度，例如比较

::: {.overflow-auto}
$$
\hat\varphi_u(\omega)=\frac1n\sum_{i=1}^n e^{\mathrm i\omega z_i}
\quad\text{与}\quad
\varphi_{\mathcal N(0,1)}(\omega)=e^{-\omega^2/2}.
$$
:::

在多个频率上对差值模方加权积分，再对随机方向平均，常量表示就会受到惩罚，因为其经验特征函数模长恒为 1。这条路线允许两端共同反传，无需依赖 EMA 教师和停止梯度。有限批次、有限投影只能抽样检查分布，也不能保证高斯形状自然对应物理语义。

LeWorldModel [[28]](#ref-28) 将潜在动力学预测与分布约束结合，从像素端到端学习。若表示能区分不同动作的后果，就可以继续讨论怎样利用预测选择动作。这里先停在学习目标上，动作规划和具身交互留到 1.11。

::::

### 预测单元与中间计算

日志里的「超时阈值由 30 秒改为 12 秒」可以编码成一个句向量，也可以保持原有输入粒度，在输出答案之前用连续状态计算几步。这两种设计节省的步骤不同。

| 方法 | 哪个环节发生变化 | 端到端成本 |
|---|---|---|
| LCM [[29]](#ref-29) | SONAR 把句子编码成概念向量，因果主干预测下一个概念 | 高层位置减少，仍需分句、语义编码与文本解码。扩散预测头还要多次去噪 |
| Coconut [[30]](#ref-30) | 把最后一层隐藏状态直接作为下一序列位置的输入嵌入 | 略去中间离散采样，仍需串行前向。每追加一个潜在位置，相应的 KV 也增长 |

对 LCM，可以先做一次句子编码与解码的往返实验。若「12 秒」在这里就变成「十几秒」，后续即使准确预测概念，也无法可靠复原配置。对 Coconut，关键计数是跨位置的反馈步数，1.7 讨论的深度方向复用属于另一维度。两者都要检查生成的原始行号能否回查。

NextLat [[31]](#ref-31) 给 Token 预测增加下一潜在表示的预测任务。用 $\mathcal L=\mathcal L_{\rm token}+\lambda\mathcal L_{\rm latent}$ 概括，前一项约束可见输出，后一项鼓励内部状态支持后续转移。联合训练目标本身没有规定上线后必须执行多少次隐式迭代。StepJEPA [[32]](#ref-32) 的预印本进一步把逻辑步骤编码成潜在状态，训练步骤间的表示预测、按需文本解码和自适应停止。能否在开放任务中可靠判断何时停止，仍需单独验证。

## 参考模型的状态、流量与服务代价

现在把三项答案放到一起。一次服务要先读完日志，找到有效修订和原始证据，最后完成比较。先看实测的回答，再用参考模型拆解如果把输入扩展到 128K，需要为不同的历史访问方式支付多少成本。

### 同一批日志上的质量与成本

用 48、192、768 行分别构造日志，每个长度对服务 A 修订 1 次或 4 次，每种组合安排 6 组不同的初值、末值和原始行号，共 36 个任务。每 7 行插入 A1 的配置，每 11 行插入 AA 的配置，冲突时按 A、AA、A1 的顺序取第一条。其余位置填入重复的心跳。每次请求固定为 15 秒，超时和未超时各占一半。

测量使用 MLX 社区的 Qwen2.5-0.5B-Instruct-4bit [[33]](#ref-33) 和 Qwen3.5-0.8B-4bit [[34]](#ref-34) 两套公开权重。每对请求使用相同的文本，各自分词。输入方式有三种。第一种给完整日志。第二种用精确服务名筛选器只保留第一条和最后一条 A 的配置，仍携带原始行号。第三种把相同证据标成「初始行、初值、末值」，再给四个与测试样本不同的格式示例。筛选器需要提前知道查询对象，不能用它回答任意历史问题。

打开下方默认样本。48 行日志中的第 4 行设为 12 秒，修订后为 30 秒。第一个模型返回「19, 19, 1, 0」，第二个返回「15, 19, 3, 0」。两者都答对了最后一位「未超时」，却都没有找到第 4 行。**判断正确、证据定位失败**在这里可以逐条复查，不能据此认定模型真的使用了最新配置。

<iframe src="labs/logs.html" title="同一批日志的质量、状态与延迟实测" width="100%" height="820"></iframe>

给完整日志时，两套模型的旧值与行号联合命中都是 0/36，超时判断分别命中 18 和 10 次。仅保留首末两行后，最新值分别命中 6 和 4 次，联合定位依然是零。短输入减少了 Prefill 工作，却没有解决字段对应关系。把输入改成带标签的字段和示例，两套模型的现值与历史证据都达到 36/36，判断仍只有 18/36。两者在这组条件下都在判断字段输出了「未超时」。标签和示例一起改变，不能把收益单独归给其中一项。

此时可以把最后一步交给确定性的比较操作。用第三组已经读出的阈值重算 $15>\text{阈值}$，36 个判断均可还原。这个对照只适用于结构明确、比较规则已知的任务。若还允许查询任一中间版本，应保留完整变更记录和原文偏移，首末两个槽就不够了。

:::: {.callout-note collapse="true" title="实测与复现口径"}

设备为 Apple M2（24 GB 统一内存），macOS 15.5，Python 3.13.18，MLX 0.32.5，MLX-LM 0.32.2，Transformers 5.27.1。两套权重均为 4 bit。缓存采用模型实现的默认类型。单请求、无跨请求缓存，每种输入先预热一次。英文纯文本补全，不套用聊天模板，贪心生成最多 20 个 Token，遇换行或 EOS 停止。首行按逗号拆为四个字段，字段数错误整条记错，非数字字段不命中。提示格式不合适也会导致失败。

Prefill 每块至多 512 个位置，含分块末尾的同步取样。Decode 报告增量前向到取出下一 Token 的平均时间。峰值是各步完成时跨层缓存已分配字节之和的最大值，包括分配余量，未计模型权重和临时工作区。正确任务数除以串行总时间，含输入构造、筛选、分词、推理和评分，排除模型加载。每个条件只跑一轮，没有隔离其他设备负载。不同批次的时延不能当作稳定的硬件排名。

完整日志的实际输入范围分别为 333–5189 和 335–5191 Token。两套模型大小、训练、提示适配和实现均不同，这些记录不能用来给架构排序，也没有测量 128K 下的质量。复现材料包括[输入生成与测量代码](labs/logs.py)、[状态与算术复算](labs/verify.py)及交互页读取的逐请求数据。

::::

### 128K 历史下的三种访问方式

沿用全书的 LLMSys 参考规格 V1.2 [[1]](#ref-1) 中的冻结配置。LLMSys-50B Dense 与 LLMSys-500B-A40 是教学配置，分别有 50,416,609,280 和 501,384,950,784 个 Backbone 参数。后者每个 Token 名义激活 39,340,422,144 个参数。两者都另有 80B N-gram 表，融合投影已计入 Backbone。下文只统计每请求的动态状态，$1\mathrm K=1024$，容量按二进制单位计算。

下表统一取 $T_{\rm past}=131072$，$t=131073$，单请求推进一步。常驻状态在推进前计量，单步逻辑读写包含新增条目，估算 FLOPs 以本次可见位置计。全 GQA 对照只替换 48 个 GDN 层，保留其余结构。

| 架构 | 常驻状态（GiB） | 单步逻辑读写（MiB） | 估算 FLOPs（GFLOPs/步） |
|---|---:|---:|---:|
| 50B 混合，48 GDN + 16 GQA | 8.1919 | 8581.6875 | 166.855 |
| 全 Gated GQA，64 层 | 32 | 32768.2500 | 371.372 |
| 500B-A40，48 层 DSA | 7.125 | 492.0557 | 103.644 |

全 GQA 的 64 层都能按位置检索。换回混合层序，追加 KV 的层数减到四分之一。128K 已经远超 1048 和 2077 两个交点，因而容量和单步读写都下降。固定部分仍要常驻并反复更新，所以这两项都略高于全 GQA 的四分之一。

Dense 的 64 层按三层 Gated DeltaNet（GDN）接一层 Gated GQA 的方式重复 16 次。矩阵状态按 64 个值头分配，不能用共享键的 16 个头代替。单请求三项分别为

::: {.overflow-auto}
$$
\begin{aligned}
M_{\rm KV}&=16\times T_{\rm past}\times 2\times4\times256\times2
=T_{\rm past}\times64\ \mathrm{KiB},\\
M_{\rm rec}&=48\times64\times128\times128\times4
=192\ \mathrm{MiB},\\
M_{\rm conv}&=48\times12288\times4\times2=4.5\ \mathrm{MiB}.
\end{aligned}
$$
:::

第一行的两个 2 分别表示 K 与 V、BF16 每元素字节数。矩阵状态使用 FP32，卷积用 BF16 四槽。32K 时合计约 2.192 GiB；128K 时 KV 为 8 GiB，合计约 8.192 GiB。若为 32 个独立的等长请求分配状态，仅这一项就要约 262.14 GiB，尚未考虑权重、分页余量和设备间复制。

### 保留全历史，为什么还要扫描索引

MoE 参考模型采用 48 层 DSA。每个位置每层保留 512 维潜在 KV 和 64 维位置分量，每四层共享一组索引位置，因而有 12 份独立的 128 维索引键缓存。BF16 下

::: {.overflow-auto}
$$
M_{\rm DSA}=2T_{\rm past}[48(512+64)+12\times128]
=T_{\rm past}\times57\ \mathrm{KiB}.
$$
:::

128K 时主缓存为 6.75 GiB，索引键为 0.375 GiB，共 7.125 GiB。Top-2048 限制的是一个查询实际选中的主缓存条数。下一次查询可能选中不同位置，因此整段历史还得保留。若索引键也逐层独立存储，斜率会升到每 Token 66 KiB。

128K 历史下，Dense 读 8192 MiB 旧 KV，写 0.0625 MiB 新 KV，另有 384 MiB 矩阵读写和 5.625 MiB 卷积读写，共 8581.6875 MiB。DSA 若每层读取 2048 条历史主 KV，仅需 $48\times2048\times576\times2=108$ MiB，但扫描 12 份索引键要读 384 MiB。两项共 492 MiB，再追加 57 KiB。主注意力稀疏后，索引访问反而占了历史读取的大头。

上述数字没有把逻辑字节直接折算成设备延迟。片上驻留可能减少 HBM 访问，非连续 Gather、重复加载和未融合中间结果又会放大流量。单请求 Decode 还要读大量权重，批处理可让多个请求复用同一组权重，却很难让无关请求复用各自的递推矩阵。需要分别观测权重、状态和临时缓冲的实际读写。

:::: {.callout-note collapse="true" title="复现区 · 替换层的参数、投影和单步 FLOPs"}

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

$F_A$ 第一项中已含卷积乘加。全网沿用参考估算器的矩阵口径，包含一次完整词表输出和 N-gram 融合投影，查表不按稠密矩阵乘计算。下表与主表使用相同的 131072 个已有位置，查询可见 131073 个位置。

| 单请求单步 | Dense 混合 | 全 Gated GQA 对照 | MoE DSA |
|---|---:|---:|---:|
| 主注意力配对（GFLOPs） | 68.720 | 274.880 | 13.690 |
| GDN 递推核心（GFLOPs） | 0.353 | 0 | 0 |
| 索引打分（GFLOPs） | 0 | 0 | 12.885 |
| 全网估算（GFLOPs） | 166.855 | 371.372 | 103.644 |

全 GQA 总量由混合总量加 $48[F_G(t)-F_A]$ 得到。DSA 的 Decode 在潜在空间完成，每个入选位置计 $2h(2r+p)$，其中 $h=64,r=512,p=64$，主项为 $48\times2048\times2h(2r+p)$。每层另计 $2hr(n+v)$ 的等价投影，$n=v=128$。索引打分为 $12\times2\times32\times128\times t$，还会随历史增长。

这些估算省略 Softmax、Top-k 选择和部分归一化、门控非线性等操作，未给专家通信计时。Prefill 应对所有查询求和，GDN 默认采用分块路径，DSA 可显式展开 KV，两者都需要更换计算公式。纯递归橙线没有指定投影与读出结构，不能据它推导全网 FLOPs，更不能把表中计算量之比当作同质量的加速比。

换用实数 Mamba-2 式状态时，按实际形状计算 $M_{\rm SSM}=LHPNb_s$，其中 $L,H,P,N,b_s$ 分别为层数、头数、每头通道数、状态维度和元素字节。Mamba-3 还要核对复数布局、上一步端点和 MIMO 投影暂存。快权重也有类似的附加项。假设每层每头有一个 $128\times128$ 的 FP32 线性记忆，48 层、64 头的权重就是 192 MiB，再为每个参数保存一个 FP32 动量就变成 384 MiB。若梯度原地消费，不必再常驻第三份同尺寸缓冲。

::::

:::: {.callout-note collapse="true" title="整段计算与单步状态的区别"}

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

::::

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

<iframe src="labs/lab.html#roof" title="状态复用与 Roofline 性能上界" width="100%" height="660"></iframe>

这条曲线只描述一次外积累加的理想上界。输入投影、寄存器压力、状态分片、同步与输出读出都可能改变实际时间。TTT-MLP 同样增加计算，却可能引入无法与前向重叠的内部求导。只有结合关键路径与实际带宽，才能判断多出来的算术能否利用原本空闲的计算单元。

把这个假设和真实内核对照。Mamba-3 论文表 6 [[5]](#ref-5) 测量了单张 H100 上 Batch 128 的一次 Decode 内核调用，模型规模 1.5B，模型宽度 2048。取状态维度 128，表中单位为毫秒。

| 内核 | BF16 | FP32 |
|---|---:|---:|
| Mamba-2 | 0.203 | 0.409 |
| GDN | 0.257 | 0.423 |
| Mamba-3 SISO | 0.156 | 0.399 |
| Mamba-3 MIMO，秩 4 | 0.179 | 0.431 |

BF16 下从 SISO 到四路 MIMO 增加了 0.023 ms，约 14.7%。额外写入并没有让内核延迟按秩成倍增长。论文使用 CuTe DSL 实现 Mamba-3 Decode，对照使用发布的 Triton 内核。这个实测包含实现差异，不能单独证明是算术强度带来了全部收益，也不能把 0.179 ms 当作单请求的整网延迟。

### 推理引擎怎样管理可变状态

设推理引擎在 96K 处把请求分叉，分别试算「变更已生效」和「变更被撤销」。只追加的 KV 可以共享只读前缀，分叉后再分配新页。递推状态被原地覆盖，若两个分支共用一份可写矩阵，后执行的分支会看到另一个分支的修订。引擎需要在切口复制状态，或保存检查点并从最近的检查点重放。

以 Dense 为例，单份固定状态是 196.5 MiB。每隔 4096 个位置留一份，128K 内留下 32 份就要 6288 MiB，尚未计入 KV。检查点越稀，回滚要重放的前缀越长。对快权重还要恢复动量、未提交的内部批次及各级时钟。跨设备迁移时，传输一份最终状态和传输所有可回退的版本有完全不同的代价。

低精度写回也有时间效应。设一次量化引入 $\epsilon_t$，标量递推误差满足 $e_t=a_te_{t-1}+\epsilon_t$。当 $|a_t|\le\rho<1$、$|\epsilon_t|\le\epsilon$ 且初始误差为零，便有 $|e_T|\le\epsilon(1-\rho^T)/(1-\rho)$。越想长久保留状态，最坏情况下误差也可能保留越久。矩阵更新还要检查转移矩阵乘积的范数。Shin 的联合量化预印本 [[35]](#ref-35) 在所测 GDN 混合模型和 Mamba-2 混合对照上观察到不同的低比特敏感性。不能从 KV 可以用某个位宽，直接推出循环状态也可以。

对芯片和编译器，值得分别测量扫描、块矩阵乘、变长路由和内部梯度，检查融合后有没有额外写回。对服务端，先固定同一批原始日志，验证最新阈值、历史证据定位和推理结论，再报告首 Token 延迟、每步延迟分位数、峰值状态、每任务 FLOPs 与每秒正确完成的任务数。当模型一次输出一个字节、一个句子或一个潜在步骤时，单独比较 Token/s 已经失去了共同的分母。

## 总结与思考

服务 A 的有效阈值为 12 秒，15 秒的请求超时 3 秒，初始的 30 秒来自第 17 行。为了同时交付这三项结果，可以把当前值压进按服务更新的状态，把变更记录、原文和行号留在可寻址的存储中，并把数值比较交给明确的规则。若还要解释哪条心跳触发了告警，就得扩大证据保留范围。1048 和 2077 两个交点告诉我们，在这组精度和读写假设下，何时能省下容量、何时能省下单步流量。最终是否值得替换，还要看节省这些资源之后，每秒能完成多少次经得起原文核对的回答。

## 参考与引用

1. []{#ref-1}**参考规格** LLMSys，[LLMSys 参考模型与计算规范](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md)，V1.2
2. []{#ref-2}**论文** Gu 等，[Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)，2021，arXiv:2111.00396
3. []{#ref-3}**论文** Gu、Dao，[Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)，2023，arXiv:2312.00752
4. []{#ref-4}**论文** Dao、Gu，[Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)，2024，arXiv:2405.21060
5. []{#ref-5}**论文** Lahoti 等，[Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569)，2026，arXiv:2603.15569
6. []{#ref-6}**论文** Peng 等，[RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456)，2025，arXiv:2503.14456
7. []{#ref-7}**论文** Peng 等，[RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)，2023，arXiv:2305.13048
8. []{#ref-8}**论文** Peng 等，[Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence](https://arxiv.org/abs/2404.05892)，2024，arXiv:2404.05892
9. []{#ref-9}**论文** Sun 等，[Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/abs/2307.08621)，2023，arXiv:2307.08621
10. []{#ref-10}**论文** Beck 等，[xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517)，2024，arXiv:2405.04517
11. []{#ref-11}**论文** NVIDIA 等，[Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624)，2025，arXiv:2504.03624
12. []{#ref-12}**论文** Lieber 等，[Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)，2024，arXiv:2403.19887
13. []{#ref-13}**论文** NVIDIA，[Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2512.20848)，2025，arXiv:2512.20848
14. []{#ref-14}**论文** Zuo 等，[Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance](https://arxiv.org/abs/2507.22448)，2025，arXiv:2507.22448
15. []{#ref-15}**模型卡** LiquidAI，[LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B-Base/blob/main/README.md)，main
16. []{#ref-16}**论文** Ba 等，[Using Fast Weights to Attend to the Recent Past](https://arxiv.org/abs/1610.06258)，2016，arXiv:1610.06258
17. []{#ref-17}**论文** Sun 等，[Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620)，2024，arXiv:2407.04620
18. []{#ref-18}**论文** Behrouz 等，[Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)，2025，arXiv:2501.00663
19. []{#ref-19}**技术文章** Behrouz、Mirrokni，[Introducing Nested Learning: A new ML paradigm for continual learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/)，Google Research，2025
20. []{#ref-20}**论文** Yu 等，[MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers](https://arxiv.org/abs/2305.07185)，2023，arXiv:2305.07185
21. []{#ref-21}**论文** Pagnoni 等，[Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871)，2024，arXiv:2412.09871
22. []{#ref-22}**论文** Hwang 等，[Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/abs/2507.07955)，2025，arXiv:2507.07955
23. []{#ref-23}**论文** Assran 等，[Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)，2023，arXiv:2301.08243
24. []{#ref-24}**论文** Bardes 等，[Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471)，2024，arXiv:2404.08471
25. []{#ref-25}**论文** Assran 等，[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)，2025，arXiv:2506.09985
26. []{#ref-26}**论文** Mur-Labadia 等，[V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning](https://arxiv.org/abs/2603.14482)，2026，arXiv:2603.14482
27. []{#ref-27}**论文** Balestriero、LeCun，[LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544)，2025，arXiv:2511.08544
28. []{#ref-28}**论文** Maes 等，[LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312)，2026，arXiv:2603.19312
29. []{#ref-29}**论文** LCM team 等，[Large Concept Models: Language Modeling in a Sentence Representation Space](https://arxiv.org/abs/2412.08821)，2024，arXiv:2412.08821
30. []{#ref-30}**论文** Hao 等，[Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769)，2024，arXiv:2412.06769
31. []{#ref-31}**论文** Teoh 等，[Next-Latent Prediction Transformers Learn Compact World Models](https://arxiv.org/abs/2511.05963)，2025，arXiv:2511.05963
32. []{#ref-32}**论文** Elshabrawy 等，[StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models](https://arxiv.org/abs/2611.40377)，2026，arXiv:2611.40377
33. []{#ref-33}**模型卡** MLX Community，[mlx-community/Qwen2.5-0.5B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3)，a5339a4
34. []{#ref-34}**模型卡** MLX Community，[mlx-community/Qwen3.5-0.8B-4bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462)，da28692
35. []{#ref-35}**论文** Shin，[Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968)，2026，arXiv:2611.38968
