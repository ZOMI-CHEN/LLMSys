<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.1 Transformer 基本原理 (DONE)

::: {.source-credit}
By ZOMI
:::

把一个请求的上下文从 8K 拉到 32K，和在 Decode 时把并发从 32 提到 128，都会让系统处理更多数据。这两种变化为什么对 Attention、FFN 和 KV Cache 的影响不同？回答这个问题，需要先区分三种计算。Attention 在序列内交换信息，FFN 沿特征维度变换表示，残差流沿深度承载两次更新。下面跟踪四个 token 中的第 3 个位置，再把同一组计算放大到单层和整模型。

## Transformer 架构

从序列张量的三个轴出发，跟踪信息如何沿 token 位置、特征维度和网络深度流动。

### 序列、特征与深度

@fig-transformer-three-axes 将三个计算维度并排放在一起。**Token Mixing** 通过 Attention 选择每个位置可以接收的信息。**Channel Mixing** 通过 FFN 逐位置变换特征。**Residual Stream** 沿深度承载表示，子层读取当前表示，并将更新加回去。三个维度描述的是计算职责。Attention 的投影也会变换特征，FFN 接收的则是已经包含上下文的表示。

![Transformer 的三个计算维度。根据作者示意图重绘。](images/transformer-compute-axes.png){#fig-transformer-three-axes .lightbox fig-alt="序列维度的 Attention、特征维度的 FFN 和网络深度上的 Residual 与 Norm 组成可堆叠的 Transformer block"}

循环网络必须先得到前一个位置的状态，才能处理下一个位置。Vaswani 等 [[1]](#ref-1) 以 Self-Attention 取代层内的序列递推。只要这一层的输入已经给定，多个 query 就可以并行计算，允许相互访问的位置也可以在同一层直接交换信息。全可见或因果 Attention 的有效配对数随长度二次增长。层之间仍有先后顺序，自回归生成也要等当前输出确定后才能开始下一轮。

### 从 Token ID 到词表 Logits

以现代 Pre-Norm Decoder-only 为主。令 $B,S,d,L,V$ 分别为 batch 的序列数、每条输入的长度、残差宽度、层数和词表大小。整数矩阵 $I$ 的形状为 $[B,S]$，每个 ID 从 $E\in\mathbb R^{V\times d}$ 查出一行。在 block 内，Attention 先生成跨位置的更新，FFN 再读取更新后的表示并生成逐位置的更新。每次相加都回到 $[B,S,d]$。掩码 $M$ 约束可见性，$\Pi$ 表示位置机制的接口，具体位置编码见 2.2。Jurafsky 和 Martin [[2]](#ref-2) 的逐位置推导可以和下列整张量表达对照阅读。沿《Dive into Deep Learning》[[3]](#ref-3) 的 @fig-transformer-forward 从下往上读。先用 Token ID 查 Embedding，再看 $L$ 个 block 如何保持残差流的形状，最后经过归一化和词表投影。图中词表投影与输入表绑定为 $E^\top$。下式用 $W_{\mathrm{LM}}$ 统一表示独立和绑定的输出投影。

![Decoder-only Transformer 的完整路径。Zhang 等 [[3]](#ref-3) 图 11.2.1，教材原图截图，CC BY-SA 4.0。](images/d2l-gpt-stack.png){#fig-transformer-forward width="72%" .lightbox fig-alt="从 Token ID 查输入表，沿 L 个因果 Transformer block 更新，最后经归一化与绑定的词表投影输出 logits"}

$$
\begin{aligned}
X_0 &= \operatorname{Embedding}(I;E),\\
U_\ell &= X_\ell+\operatorname{Attn}_\ell(\operatorname{Norm}_{\ell,1}(X_\ell);M,\Pi),\\
X_{\ell+1} &= U_\ell+\operatorname{FFN}_\ell(\operatorname{Norm}_{\ell,2}(U_\ell)),\qquad 0\le\ell<L,\\
Z &= \operatorname{Norm}_{\mathrm{final}}(X_L) W_{\mathrm{LM}} .
\end{aligned}
$$

$W_{\mathrm{LM}}$ 的形状为 $[d,V]$，全序列投影时 $Z$ 的形状为 $[B,S,V]$。每一行有 $V$ 个候选 token 的分数。2.3 解释这些分数怎样与训练标签对齐，以及生成时怎样从词表分布选取下一 token。

原始 Encoder–Decoder 保留了独立的源端和目标端。沿 @fig-transformer-original 中 Encoder 输出到 Decoder 中间 Attention 的连线，可以辨认三种连接。Encoder 的 self-attention 允许源端位置双向读取。Decoder 先做因果 self-attention，再由目标端提供 Q、源端提供 K/V 做 cross-attention，其分数形状为 $[B,h,S_{\mathrm{tgt}},S_{\mathrm{src}}]$。Encoder-only 保留源端上下文建模路径，典型 Decoder-only 则以一条因果序列承载输入和已生成的 token。原图的 Add & Norm 位于残差加法之后，和上面的现代前向互为对照。

![原始 Transformer 的 Encoder–Decoder 架构。Vaswani 等 [[1]](#ref-1) 图 1，署名复用。](images/vaswani-transformer-fig1.png){#fig-transformer-original width="62%" .lightbox fig-alt="左侧 Encoder 输出接入右侧 Decoder 的 cross-attention，Decoder 底部单独做 masked self-attention"}

## 多头注意力机制

注意力先按 Query 和 Key 计算位置之间的联系，再用这些权重汇总 Value。多头把这套计算分到多个表示子空间。

### 从信息混合到 Q、K、V

取某一层的归一化输入 $H$，先省略 batch 维。贯穿算例的输入 ID 为 $[0,2,4,6]$。本文追踪第 3 个位置，即输入 ID 为 4 的那一行。全部权重和中间结果见 @sec-transformer-four-token。若每个位置按一行权重聚合输入，可以写作 $Y=AH$。固定 $A$ 只能按预定规则聚合，而 $A=\operatorname{softmax}_{\mathrm{key}}(HH^\top)$ 让权重依赖当前输入。这里的 $HH^\top$ 使用同一个特征空间做匹配，聚合时又直接传递 $H$。可以把这两项职责拆开。

设 $Q=HW_Q$、$K=HW_K$、$\mathcal V=HW_V$。$W_Q$ 学习当前位置要匹配的特征，$W_K$ 学习各位置用来被匹配的特征，$W_V$ 学习实际传递的内容。独立投影也允许 query 和 key 扮演不同角色。$HH^\top$ 的原始相似度对称，逐行 softmax 后的权重仍会因各行分母而不同。Attention 的混合矩阵由输入和可见性共同决定。

### 缩放、掩码与并行 Head

令 $a$ 为每头宽度，$h$ 为 head 数。若 $q_r,k_r$ 的各分量独立、均值为零、方差为 1，则每个乘积 $q_rk_r$ 方差为 1，$\operatorname{Var}(\sum_{r=1}^{a}q_rk_r)=a$。因此除以 $\sqrt a$ 可以在这个假设下保持点积的典型统计尺度。训练后的分量可能相关，这个推导解释缩放的动机，也说明仅缩放不足以保证 logits 处于合适范围。

$$
A_j=\operatorname{softmax}_{\mathrm{key}}\!\left(Q_jK_j^\top/\sqrt a+M\right),
\qquad
Y=\operatorname{Concat}_{j=1}^{h}(A_j\mathcal V_j)W_O.
$$

在四 token 算例中，因果掩码把第 3 个 query 对第 4 个位置的分数设为 $-\infty$。第一个 head 对前三个位置的权重约为 $(0.286,0.435,0.279)$，最大权重落在第 2 个位置。第二个 head 的权重约为 $(0.143,0.101,0.757)$，最大值落在自身。两组权重分别聚合各头的 Value，经 $W_O$ 投影后把更新加回第 3 行。两个 head 共享同一可见性规则，仍然能够沿不同的匹配空间检索信息。已知整段输入时，各行仍能并行求值。@fig-transformer-attention-original 左图按自下而上的顺序给出点积、缩放、掩码、归一化和加权求和。右图将这条路径复制到多个投影子空间。不同 head 能对同一个 query 形成不同的分配，$W_O\in\mathbb R^{ha\times d}$ 再融合各头并写回残差宽度。恢复 batch 维后，Q/K/V 为 $[B,h,S,a]$，逻辑分数为 $[B,h,S,S]$，拼头后为 $[B,S,ha]$。只有在聚合头宽 $ha$ 固定时，改变 head 数才保持这些投影的参数量。

![缩放点积与多头 Attention。Vaswani 等 [[1]](#ref-1) 图 2，署名复用。](images/vaswani-attention-fig2.png){#fig-transformer-attention-original .lightbox fig-alt="左图从 QK 点积经缩放和掩码后对 V 加权，右图拼接多个 head 并作输出投影"}

## 前馈网络与特征变换

Attention 解决 Token 之间的信息交互，FFN 则对交互后的特征进行非线性变换。@fig-transformer-mixing 中，左侧第 3 个 query 只聚合前 3 个位置，第 4 行越过了因果边界。箭头强调沿序列取信息，Attention 的投影和加权计算仍作用于向量。右侧高亮第 3 行的特征变换，其余各行独立地使用同一组 FFN 权重。

![Attention 沿序列聚合，FFN 沿特征轴逐位置变换。图中高亮第 3 个位置及其读写范围，根据作者示意图重绘。](images/transformer-mixing-axes.png){#fig-transformer-mixing .lightbox fig-alt="同一 S 行 d 列的张量，Attention 跨行聚合，FFN 分别变换各行特征"}

令 $H=\operatorname{Norm}_{\ell,2}(U_\ell)$，中间宽度为 $f$。普通 FFN 用 $W_1$ 将每行展开成 $f$ 个中间特征，经 ReLU 或 GELU 等非线性后再经 $W_2$ 压回 $d$ 维。若去掉中间的非线性，$HW_1W_2$ 可以合并为一次线性变换。扩宽的价值来自更多可独立激活和重组的中间特征，矩阵量随 $f$ 增长。

Shazeer [[4]](#ref-4) 比较了 GLU 的多种非线性。SwiGLU 先从同一输入生成两路 $[B,S,f]$ 张量，再做逐元素相乘。

$$
G=\operatorname{SiLU}(HW_g),\qquad P=HW_u,\qquad
\operatorname{SwiGLU}(H)=(G\odot P)W_d,\qquad
\operatorname{SiLU}(x)=x\sigma(x).
$$

四 token 算例中，第 3 行加回 Attention 更新后得到 $U_0[3]\approx(0.046,0.258,0.356,0.236)$。归一化后，SwiGLU 的第一个中间通道在 gate 和 up 支路上的投影分别约为 $-0.241$ 和 $-0.105$。对前者施加 SiLU 得到 $-0.106$，相乘约为 $+0.011$，再通过 down 投影的第一行影响残差宽度上的各输出特征。这个通道的计算读取的是同一行里的特征，跨位置的信息已包含在 $U_0[3]$ 中。无 bias 时，普通 FFN 的两次投影使用 $2df$ 个权重，SwiGLU 的三次投影使用 $3df$。同预算比较可将 SwiGLU 的中间宽度取为普通 FFN 的 $2/3$，实际实现再考虑维度对齐和逐元素操作。2.6 从这个逐位置接口引出专家路由，把总参数容量与每个 token 的活跃计算分开。

## 残差流与数值稳定性

两个子层把各自的输出作为增量写回残差流。归一化的位置决定它如何约束各子层的输入和深层网络中的信号。

### 两次增量更新与归一化位置

对一个子层 $F$，Post-Norm 在加法后计算 $\operatorname{Norm}(x+F(x))$，Pre-Norm 计算 $x+F(\operatorname{Norm}(x))$。若子层暂时给出较小的更新，Pre-Norm 的主路径仍直接传递输入。其局部雅可比为

$$
J=\mathrm{Id}+J_F J_{\operatorname{Norm}}.
$$

回到算例，第 3 行进入 FFN 时的第一维约为 $0.046$，加回 FFN 更新后变为 $0.091$。原来的 $0.046$ 沿主路径直接到达加法点，归一化只作用在侧支路。对应到反向，雅可比中的恒等项提供直接路径，另一项保留子层及归一化的影响。Xiong 等 [[5]](#ref-5) 的图 1 给出两种拓扑，论文在特定初始化假设下分析了梯度差异。实际深层训练仍依赖初始化、学习率与子层尺度。

沿 @fig-transformer-prenorm 左右两侧的主路径分别追踪第一次和第二次相加。左侧 Post-Norm 的归一化在每次相加之后，位于残差主路径上。右侧 Pre-Norm 把归一化移入子层分支，中间状态 $U_\ell$ 直接送到第二处相加，同时作为 FFN 分支的输入。

![Post-Norm 和 Pre-Norm 的归一化位置。Zhang 等 [[3]](#ref-3) 图 11.1.1，教材原图截图，CC BY-SA 4.0。](images/d2l-block-anatomy.png){#fig-transformer-prenorm .lightbox fig-alt="左侧归一化在两次残差相加之后，右侧归一化位于 Attention 和 FFN 的输入分支"}

LayerNorm 与 RMSNorm 都在每个位置的最后一维上归约。LayerNorm 先减均值再按方差缩放，通常还有可学习增益和偏移。RMSNorm [[6]](#ref-6) 用均方根缩放并保留增益。以一行 $x\in\mathbb R^d$ 为例，

$$
\operatorname{RMSNorm}(x)_i
 = g_i\,x_i\Big/\sqrt{\tfrac1d\sum_{k=1}^d x_k^2+\epsilon}.
$$

$\epsilon$ 保护接近零的分母。应用到残差子层输入时，归约维是 $d$。应用到 Q/K 的逐头特征时，归约维是 $a$。

### Softmax 的数值范围

设一行掩码后的可见 logits 为 $s$，$m=\max_i s_i$。softmax 可以用 $\exp(s_i-m)/\sum_j\exp(s_j-m)$ 计算，有限可见项中的最大指数输入为零。减最大值控制指数上溢，实数算术下保留原来的分数差及概率。四 token 算例里，第 3 个 query 的第一头有三个可见分数，约为 $(-0.043,0.377,-0.069)$。减掉最大值后约为 $(-0.420,0,-0.446)$，两组分数都得到约 $(0.286,0.435,0.279)$。如果将原始分数乘 8，再做同样的稳定 softmax，第 2 个位置会取得约 94% 的概率。减最大值解决指数运算的范围问题，分数差才决定概率的集中程度。分布过度饱和时，softmax 对进一步改变 logits 的响应会减弱。

### QK-Norm 与 QK-Clip 的控制对象

隐藏状态归一化后，$W_Q$ 和 $W_K$ 仍可改变每头向量的尺度。Henry 等的 QK-Norm [[7]](#ref-7) 把每头 Q、K 归一化为 L2 单位向量，再乘可学习尺度 $\alpha$，因此对非零向量有 $|\alpha \hat q\hat k^\top|\le |\alpha|$。Qwen3 [[8]](#ref-8) 的公开实现 [[9]](#ref-9) 则在拆头后对 Q/K 做 RMSNorm，再应用 RoPE 并更新 KV Cache。若逐通道增益分别为 $g_q,g_k$，额外分数尺度为正数 $c$，Cauchy–Schwarz 给出上界 $c\,a\|g_q\|_\infty\|g_k\|_\infty$，保 L2 范数的旋转仍保留此界。可学习增益使这个界本身随参数变化。

Kimi K2 [[10]](#ref-10) 的 QK-Clip 作用在优化器更新后。对普通无 bias MHA，先从当前训练步的前向记录每头最大 logit $m_j$。反向和优化器更新之后，若 $m_j>\tau>0$，取 $\gamma_j=\tau/m_j$，把更新后的 $W_Q^{(j)}$ 与 $W_K^{(j)}$ 各乘 $\sqrt{\gamma_j}$。对固定输入和同一对待缩放权重，

$$
(\sqrt{\gamma_j}q)(\sqrt{\gamma_j}k)^\top
=\gamma_j qk^\top .
$$

观测值来自更新前，缩放施加到更新后，后续 batch 的 logits 仍取决于输入和新权重。沿执行时间看，QK-Norm 在前向点积前控制向量尺度，稳定 softmax 在点积后平移分数，QK-Clip 则在优化器更新后干预下一步使用的参数。Kimi K2 的 MLA 实现保留跨头共享的旋转 Key，按 head 调整非共享分量。原报告图 2 的两幅曲线对应不同训练条件和横轴尺度，分别用于观察 Muon 实验中最大 logit 的增长，以及 Kimi K2 使用 MuonClip 时的轨迹。

## Transformer 计算模型

用一组四 token 输入贯穿整个前向，把 Attention、FFN、归一化和残差更新对应到具体张量。

### 四个 Token 的完整前向 {#sec-transformer-four-token}

取 $B=1,S=4,d=4,L=1,h=2,a=2,f=8,V=8$，输入 ID 为 $[0,2,4,6]$。使用独立输入表和 LM Head，两处子层和末端都用 RMSNorm，增益为 1，$\epsilon=10^{-5}$。把位置变换设为恒等，独立观察因果 mask。所有矩阵采用确定性的 $W_{ij}=\sin((i+1)(j+2)+o)/2$，$i,j$ 从 0 开始，偏移 $o$ 按 Embedding、Q、K、V、输出、gate、up、down、词表的顺序从 0 到 8。

下面把先前追踪的第 3 行集中对齐。两头聚合后合并为长度 4 的向量，写回 $U_0[3]$。SwiGLU 将两个 8 维分支的乘积压回残差宽度，再写回 $X_1[3]$。末端归一化将这一行送进 LM Head，得到 8 个词表 logits。代码分别执行显式矩阵 mask 的整段前向和仅提供已缓存前缀的逐位置前向，对照所有 32 个 logits。

| 第 3 个位置 | 关键值 |
| --- | --- |
| Attention 两头对前 3 个位置的权重 | $(0.286,0.435,0.279)$ 与 $(0.143,0.101,0.757)$ |
| 加回 Attention 更新后的 $U_0[3]$ | $(0.046,0.258,0.356,0.236)$ |
| 加回 FFN 更新后的 $X_1[3]$ | $(0.091,0.223,0.135,0.170)$ |
| 词表 logits | $(-0.259,0.478,-0.443,-0.608,1.512,-0.621,-0.081,0.085)$ |

::: {.callout-note collapse="true"}
## 四 Token 前向的可执行复算

下面的 Python 代码复算四 token 前向，可逐步核对张量形状与中间结果。

~~~{.python}
from math import exp, isclose, sin, sqrt

def weight(rows, cols, offset):
    return [[sin((i + 1) * (j + 2) + offset) / 2 for j in range(cols)]
            for i in range(rows)]

def project(x, matrix):
    return [sum(a * b for a, b in zip(x, col)) for col in zip(*matrix)]

def add(x, y):
    return [a + b for a, b in zip(x, y)]

def rmsnorm(x):
    rms = sqrt(sum(v * v for v in x) / len(x) + 1e-5)
    return [v / rms for v in x]

E = weight(8, 4, 0)
Wq, Wk, Wv, Wo = [weight(4, 4, i) for i in range(1, 5)]
Wg, Wu, Wd, Wlm = weight(4, 8, 5), weight(4, 8, 6), weight(8, 4, 7), weight(4, 8, 8)

def attention_inputs(token):
    x = E[token]
    h = rmsnorm(x)
    return x, project(h, Wq), project(h, Wk), project(h, Wv)

def forward_row(row, visible):
    x, q, _, _ = row
    joined, scores, probabilities = [], [], []
    for head in range(2):
        dims = range(2 * head, 2 * head + 2)
        score = [sum(q[i] * k[i] for i in dims) / sqrt(2)
                 for _, _, k, _ in visible]
        exponentials = [exp(z - max(score)) for z in score]
        prob = [z / sum(exponentials) for z in exponentials]
        joined.extend(sum(p * v[i] for p, (_, _, _, v) in zip(prob, visible))
                      for i in dims)
        scores.append(score)
        probabilities.append(prob)
    u = add(x, project(joined, Wo))
    h_ffn = rmsnorm(u)
    gate, up = project(h_ffn, Wg), project(h_ffn, Wu)
    gated = [g / (1 + exp(-g)) * v for g, v in zip(gate, up)]
    x_next = add(u, project(gated, Wd))
    return project(rmsnorm(x_next), Wlm), (scores, probabilities, u, x_next)

def matmul(left, right):
    return [project(row, right) for row in left]

def normalize_score_row(scores):
    top = max(scores)
    values = [exp(score - top) for score in scores]
    return [value / sum(values) for value in values]

def matrix_forward(ids):
    # Build all head matrices and explicitly mask future keys.
    x = [E[token] for token in ids]
    hidden = [rmsnorm(row) for row in x]
    q, k, v = [matmul(hidden, w) for w in (Wq, Wk, Wv)]
    size = len(ids)
    head_outputs = []
    for head in range(2):
        start = 2 * head
        q_head, k_head, v_head = [
            [row[start:start + 2] for row in tensor] for tensor in (q, k, v)
        ]
        scores = matmul(q_head, list(zip(*k_head)))
        weights = [
            normalize_score_row([
                s / sqrt(2) if j <= i else -float("inf")
                for j, s in enumerate(row)
            ])
            for i, row in enumerate(scores)
        ]
        assert all(sum(p > 0 for p in row) == i + 1
                   for i, row in enumerate(weights))
        head_outputs.append(matmul(weights, v_head))
    joined = [left + right for left, right in zip(*head_outputs)]
    u = [add(row, delta) for row, delta in zip(x, matmul(joined, Wo))]
    hidden_ffn = [rmsnorm(row) for row in u]
    gate, up = matmul(hidden_ffn, Wg), matmul(hidden_ffn, Wu)
    activated = [[g / (1 + exp(-g)) * v for g, v in zip(gs, vs)]
                 for gs, vs in zip(gate, up)]
    result = [add(row, delta) for row, delta in zip(u, matmul(activated, Wd))]
    return matmul([rmsnorm(row) for row in result], Wlm)

ids = [0, 2, 4, 6]
full = matrix_forward(ids)
cache, incremental = [], []
for token in ids:
    row = attention_inputs(token)
    cache.append((None, None, row[2], row[3]))
    incremental.append(forward_row(row, cache))
assert len(full) == len(incremental) == 4
for matrix_row, (cached_row, _) in zip(full, incremental):
    assert len(matrix_row) == len(cached_row) == 8
    assert all(isclose(a, b, rel_tol=0, abs_tol=1e-12)
               for a, b in zip(matrix_row, cached_row))
assert full[:3] == matrix_forward([0, 2, 4, 7])[:3]
print("Token 3, scores / probabilities / U / X:", incremental[2][1])
print("All vocabulary logits:", full)
~~~
:::

### 参数、FLOPs、状态与数据移动

无 bias 的标准 MHA 有三组 $[d,ha]$ 输入投影和一组 $[ha,d]$ 输出投影，共 $4dha$ 个参数。$ha=d$ 时得到常见的 $4d^2$。SwiGLU 有 $3df$ 个投影权重。独立输入 Embedding 和 LM Head 各有 $Vd$ 个权重，绑定时共用一份矩阵。每个输入 ID 只查出一行，词表投影则对每个参与评分的位置执行完整的矩阵运算。

令 $t$ 为单步 Decode 的可见长度，含当前 token，$n_Z$ 为整个 batch 的评分位置数。按 MAC 计 2 FLOPs，点积和聚合在同宽 MHA 中每个 query–key 对合计约 $4ha$ FLOPs。无 padding 的因果 Prefill 有 $B S(S+1)/2$ 个有效配对，单步 Decode 有 $Bt$ 个。

| 理论有效矩阵运算 | 因果 Prefill | 单步 Decode |
| --- | ---: | ---: |
| QKV 与输出投影 | $8BSdha$ | $8Bdha$ |
| Attention 核心 | $2BhaS(S+1)$ | $4Bhat$ |
| SwiGLU 三次投影 | $6BSdf$ | $6Bdf$ |
| LM Head | $2n_ZdV$ | $2BdV$ |

全位置训练前向取 $n_Z=BS$，仅需每条序列末位置预测的 Prefill 则取 $n_Z=B$。要求 Prompt Logprobs 时按实际评分位置计。损失掩码所保留的标签数与 LM Head 实际计算的行数分别统计。表中没有计 softmax、逐元素门控、归一化和残差相加。实际矩阵乘还可能执行被 mask 的区域或 padding tile。

| 成本维度 | 可以从标准 block 推出的量 |
| --- | --- |
| 参数容量 | BF16 MHA 投影占 $8dha$ bytes，SwiGLU 权重占 $6df$ bytes。 |
| 计算量 | 有效配对与投影行数决定理论 FLOPs。实际执行量随内核分块和计算路径变化。 |
| 持久状态 | 标准 MHA 的 BF16 KV Cache 占 $4Btha$ bytes。分片副本、分页与对齐另计。 |
| 临时状态 | 若显式物化 BF16 分数，占 $2BhS^2$ bytes，SwiGLU 单路中间值占 $2BSf$ bytes。生命周期重叠决定峰值。 |
| 数据移动 | 按存储层逐项核算权重、激活与 KV 的读写字节。FlashAttention [[11]](#ref-11) 展示了分块绕开完整分数矩阵物化时，逻辑形状仍相同而 HBM 访问可以变化。 |

对 Decode 的一个 BF16 投影 $[B,d][d,f]$，一次矩阵乘为 $2Bdf$ FLOPs。若权重每步从所讨论的存储层读取一次，批内共享 $2df$ bytes，理想的权重读取口径算术强度就是 $B$ FLOPs/byte，每 token 分摊 $2df/B$ bytes。SwiGLU 的三个矩阵都采用这个读取假设时，分子、分母同乘 3。真正的算术强度还要把该层级的激活、KV 等物理流量计入。MoE 的单专家投影使用路由到该专家的行数 $T_e$。整批的历史状态也仍然分属各序列。

## LLMSys 模型负载分析

同一层 Transformer 在不同序列长度和 Batch 下会遇到不同瓶颈。下面用冻结规格比较权重复用与算子开销。

### 同一单层的交叉点与权重复用

按 LLMSys 模型规范 V1.2 [[12]](#ref-12)，取 50B Dense 中一个 Gated GQA block，固定 $d=6144,f=30720,h=32,a=256$，KV head 数为 4。此时 $ha=8192$，Attention 投影、输出门控投影和 Q/K RMSNorm 合计 163,578,368 个参数。下面只比较 Attention 的两次核心矩阵乘与 SwiGLU 的三次投影。

$$
\frac{C_{\mathrm{attn}}}{C_{\mathrm{ffn}}}
=\frac{2BhaS(S+1)}{6BSdf}
=\frac{S+1}{69120},\qquad
S^\ast=69{,}119.
$$

先在 Prefill 仿真中选 $S=8192$，Attention 核心只占两项计算之和的 10.6%。再选交叉点，两项各占 50%，移到 $S=131072$ 时 Attention 升到 65.5%。默认 $S=65{,}536$ 的 70.37 和 74.22 TFLOPs 可以逐项代回公式。虚线标出交叉点，实线标出当前长度。横轴按对数变化，超过 Dense 参考模型上下文目标的部分为数学外推。

<iframe id="transformer-prefill-lab" data-transformer-lab src="images/transformer-layer-lab.html?stage=prefill" title="单层 Prefill 的 Attention 与 FFN 计算交叉点仿真" width="100%" height="600" loading="lazy" style="display:block;border:0"></iframe>

Decode 每步每序列只有一个 query，使用 $4Bhat$ 与 $6Bdf$。用 Decode 仿真的默认点 $B=32,t=32768$ 核对两项合计 70.60 GFLOPs/步、2.21 GFLOPs/token。保持 $t$，把 $B$ 从 32 提到 128，对照每步量变为 4 倍而每 token 量不变，权重读取口径的算术强度从 32 提到 128 FLOPs/byte。再固定 $B$ 将 $t$ 从 8K 提到 32K，单层 KV 逻辑容量和 Attention 核心计算增加 4 倍，FFN 的矩阵形状保持相同。

<iframe id="transformer-decode-lab" data-transformer-lab src="images/transformer-layer-lab.html?stage=decode" title="单层 Decode 并发、上下文与权重复用仿真" width="100%" height="510" loading="lazy" style="display:block;border:0"></iframe>

### 整模型分项和换算口径

两个模型采用相同的隐宽 $d=6144$。Dense 有 48 个 GDN、16 个 Gated GQA 层，FFN 为各层共享规格的 SwiGLU。MoE 有 48 个 DSA 层、12 个独立 Indexer，每 token 每层执行 16 个 routed experts 和 1 个 shared expert。Backbone有 50.42B 与 501.38B 个参数，MoE 活跃Backbone为 39.34B。仅比较 FFN 的矩阵运算，每个处理 token 分别为 72.48 与 65.46 GFLOPs。两模型另有各自的 80B N-gram 表，按 BF16 容量各为 160 GB。每 token 有效查表 4096 bytes，融合投影按 $2\cdot2048\cdot6144$ FLOPs 计。

Dense 的 GDN 采用直接递推 [[13]](#ref-13) 作为统一的工作量基线。对参考模型每层 64 个 value head，状态读取的两次矩阵向量乘合计 $4\cdot64\cdot128^2$ FLOPs/token。另计输入、门控与输出的线性投影及因果卷积乘加。状态衰减、外积写回及逐元素工作另列于口径之外。真实 Prefill 可分块执行，分块内核的 FLOPs 和 Workspace 随实现而变。

DSA 按展开表示统计主 Attention [[14]](#ref-14) 的两次核心矩阵乘。在第 $i$ 个 query 的可见长度 $i$ 上，主 Attention 最多处理 $J_i=\min(i,2048)$ 条。一个 query 的核心运算为 $2h(n+p+v)J_i$，规范中的 $(h,n,p,v)=(64,128,64,128)$。Indexer 仍对 $i$ 条候选打分，独立执行层每个 query 的点积运算为 $2\cdot32\cdot128\cdot i$。整段 Prefill 对 $i=1,\dots,S$ 求和，单步 Decode 代入 $i=t$。仿真另列“展开 K/V”投影：Prefill 假设每个位置展开一次供各 query 复用，Decode 假设从 latent 缓存为当前 query 仅展开选中的条目。**吸收式 latent 对照。** DeepSeek-V2 [[15]](#ref-15) 给出 MLA 的投影交换关系。设每头非位置部分的 key 为 $W_K c_j$，value 为 $W_V c_j$，其中 $c_j\in\mathbb R^r$ 是共享的 latent。固定同一组索引与 Attention 缩放，内容点积可从 $q_i^\top(W_Kc_j)$ 移到 $(W_K^\top q_i)^\top c_j$，加权 value 可从 $\sum_j A_{ij}W_Vc_j$ 移到 $W_V\sum_j A_{ij}c_j$。因此可以每个 query 先映射一次 Q，在 latent 空间加权求和，再映射一次聚合结果。独立的 $p$ 维旋转分量继续参与打分。这个版本每个 query、每层的两次显式映射共 $2hr(n+v)$ FLOPs，每个有效配对的核心计算为 $2h(2r+p)$ FLOPs。本对照保留两次映射，未假定与前后投影合并。两种路径使用相同的逻辑 KV 和 Indexer 状态。

### Prefill 与 Decode 的负载变化

在下方仿真中切换参考模型和执行阶段。长文档 Prefill 取 $B=1$，扫描 8K、32K、128K，并保留末位置词表投影。云端 Decode 取 $B=32,128,256$，可见长度取 8K、32K。选择 MoE 后可切换 DSA 的计算表示。控件同时给出相同输入下两种表示的对照总量，分项表随所选路径变化。Decode 的每 token 分母为当步产生的 $B$ 个输出，Prefill 的分母为处理的 $BS$ 个输入 token。

<iframe id="transformer-load-lab" data-transformer-lab src="images/transformer-load-lab.html" title="LLMSys Transformer Prefill 与 Decode 负载仿真" width="100%" height="780" loading="lazy" style="display:block;border:0"></iframe>

~~~{=html}
<script>
window.addEventListener("message", (event) => {
  if (event.data?.type !== "transformer-lab-height" || !Number.isFinite(event.data.height)) return;
  const frame = [...document.querySelectorAll("[data-transformer-lab]")]
    .find((item) => item.contentWindow === event.source);
  if (frame) frame.height = Math.ceil(event.data.height);
});
</script>
~~~

**长文档 Prefill。** 以下运算量均以一个 batch 为单位，单位为 TFLOPs。两种 MoE 计算表示分别列出，显式展开 K/V 的成本单列。

| 长度（B=1） | Dense | MoE 吸收式 | MoE 显式展开 | 其中展开 K/V |
| --- | ---: | ---: | ---: | ---: |
| 8K | 795.27 | 719.59 | 650.32 | 6.60 |
| 32K | 3392.16 | 2959.98 | 2653.21 | 26.39 |
| 128K | 16946.33 | 12515.27 | 11258.53 | 105.55 |

**云端 Decode。** 以 32K、$B=128$ 为例，下表单位为 TFLOPs/步。显式展开总量为 221.80，其中 211.11 来自为当步的 query 重建所选 K/V。换为吸收式后，两次映射移到 query 和聚合结果上，但每个配对运算的 latent 维度增大。对照总量为 12.03，同一场景的 Dense 计算量为 14.74。只切换 MoE 的计算表示，计入运算量的相对大小就会反转，逻辑缓存容量保持相同。设备上的时延还受分块、访存及通信影响。

| 32K，B=128 | 其他计入的运算 | 主 Attention 核心 | K/V 展开或 query/输出映射 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| MoE 显式展开 | 10.17 | 0.52 | 211.11 | 221.80 |
| MoE 吸收式 | 10.17 | 1.75 | 0.10 | 12.03 |

Dense 的 GDN 递推和卷积状态每序列固定，16 个 Gated GQA 层的 KV 状态随长度线性增长。MoE 的每条原始位置仍保存主 latent KV 和独立 Indexer 的 Key，合计 57 KiB/token。以 $B=128,t=32768$ 为例，两者逻辑状态分别约 280.56 与 228.00 GiB。按同一层布局，两模型的 N-gram 表和Backbone权重都独立于这些状态。逻辑容量可用来比较部署需求，设备分配峰值仍需加上临时张量、对齐、分页与并行副本。

回到开篇的两种变化。Prefill 从 8K 拉到 32K，Dense 的 GQA 核心和 MoE 的 Indexer 评分都近似增加 16 倍，FFN 增加 4 倍。DSA 主 Attention 在前 2048 个位置之后，每个 query 的有效条目已经封顶，后续总量近似线性，因此必须把主 Attention 和 Indexer 拆开。反过来，固定历史长度把 Decode 并发从 32 提到 128，增加的是独立序列数。每步计算和全批逻辑状态增加 4 倍，每输出 token 的理论计算量不变，同时有更多 token 可以分摊同一次权重读取。

## 总结与思考

Transformer 用 Attention 沿序列交换信息，用 FFN 沿特征变换表示，用残差流沿深度组合更新。判断架构变化时，先查它改了哪些可见配对、逐位置投影或持久状态，再区分理论运算、逻辑容量与实际流量。单层的 69,119-token 交叉点是两项计算量相等的位置。整模型的时延还取决于层布局、内核与数据移动。MoE 的两种 DSA 表示则给出一个可复算的例子，同样的索引和持久状态可以对应不同的矩阵形状和计算量。2.2 和 2.3 分别接续输入表示与预测，2.4–2.7 再沿 Token Mixing、Channel Mixing 与 Residual Stream 讨论历史表示、专家化与深度演进。

## 本节视频

视频回顾 Transformer 中注意力、前馈网络和残差连接的组织方式。

<iframe title="Transformer 结构" data-poster="https://i2.hdslb.com/bfs/archive/60c82a97d44628a8bcfc6103dbe8af3906153480.jpg" src="https://player.bilibili.com/player.html?isOutside=true&aid=1801208097&bvid=BV1rt421476q&cid=1455010750&p=1&autoplay=0" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"></iframe>

<iframe title="Tokenizer 核心算法" data-poster="https://i0.hdslb.com/bfs/archive/a6de2d4e15b43e5cfda5e095f424d58e8e155278.jpg" src="https://player.bilibili.com/player.html?isOutside=true&aid=114625194497651&bvid=BV16pTJz9EV4&cid=30319903448&p=1&autoplay=0" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"></iframe>

<iframe title="Transformer 结构" data-poster="https://i2.hdslb.com/bfs/archive/60c82a97d44628a8bcfc6103dbe8af3906153480.jpg" src="https://player.bilibili.com/player.html?isOutside=true&aid=1801208097&bvid=BV1rt421476q&cid=1455010750&p=1&autoplay=0" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"></iframe>

## 参考与引用

以下资料对应 Transformer 的原始设计、关键变体和参考实现。

1. []{#ref-1}**原始论文** Vaswani 等，[**Attention Is All You Need**](https://arxiv.org/pdf/1706.03762)，2017，arXiv v7
2. []{#ref-2}**教材** Jurafsky 和 Martin，[**Speech and Language Processing，第 7 章**](https://web.stanford.edu/~jurafsky/slp3/7.pdf)
3. []{#ref-3}**教材** Zhang、Lipton、Li 和 Smola，[**Dive into Deep Learning: Transformer Block**](https://d2l.ai/chapter_transformers/transformer-block.html)、[**Decoder-Only Language Models**](https://d2l.ai/chapter_transformers/gpt.html)
4. []{#ref-4}**原始论文** Shazeer，[**GLU Variants Improve Transformer**](https://arxiv.org/pdf/2002.05202)，2020
5. []{#ref-5}**原始论文** Xiong 等，[**On Layer Normalization in the Transformer Architecture**](https://proceedings.mlr.press/v119/xiong20b.html)，ICML 2020
6. []{#ref-6}**原始论文** Zhang 和 Sennrich，[**Root Mean Square Layer Normalization**](https://arxiv.org/html/1910.07467)，NeurIPS 2019
7. []{#ref-7}**原始论文** Henry 等，[**Query-Key Normalization for Transformers**](https://aclanthology.org/2020.findings-emnlp.379/)，Findings of EMNLP 2020
8. []{#ref-8}**技术报告** Qwen Team，[**Qwen3 Technical Report**](https://arxiv.org/html/2505.09388#S2)，arXiv:2505.09388
9. []{#ref-9}**源码** Hugging Face，[**Qwen3 实现**](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)，Transformers v4.51.3
10. []{#ref-10}**技术报告** Kimi Team，[**Kimi K2: Open Agentic Intelligence**](https://arxiv.org/html/2507.20534v2#S2.SS1)，arXiv:2507.20534v2
11. []{#ref-11}**原始论文** Dao 等，[**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**](https://arxiv.org/html/2205.14135)，NeurIPS 2022
12. []{#ref-12}**项目规范** LLMSys，[**参考模型与计算规范**](../../../model-spec.md)，V1.2
13. []{#ref-13}**技术报告** Qwen Team，[**On the Design of Qwen3.8-Next Architecture**](https://arxiv.org/html/2608.30320)，arXiv:2608.30320
14. []{#ref-14}**技术报告** DeepSeek-AI，[**DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models**](https://arxiv.org/html/2512.02556)，arXiv:2512.02556
15. []{#ref-15}**技术报告** DeepSeek-AI，[**DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model**](https://arxiv.org/html/2405.04434#S2.SS1)，arXiv:2405.04434

<details>
<summary>配图来源与授权</summary>

- Dive into Deep Learning，Transformer Block 和 Decoder-Only Language Models 的原图，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

</details>
