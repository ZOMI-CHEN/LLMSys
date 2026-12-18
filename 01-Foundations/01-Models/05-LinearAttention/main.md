<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.5 Linear Attention 与混合架构 (DONE)

::: {.source-credit}
By：张嘉瑶，ZOMI
:::

当上下文从 4K 增长到 128K，甚至 1M token 时，大模型是否必须记住每一个历史 token，才能理解整个上下文？传统 Attention 通过保存历史 KV，在需要时重新检索历史信息。而 Linear Attention [[1]](#la-ref-kath) 尝试把历史信息压缩到一个固定维度的状态中，做法是读完一个 token 就更新状态，把以后要用的信息留在状态里。**这不仅是计算复杂度的优化，更是模型记忆机制的改变。**

@fig-la-memory-roadmap 给出了这条路线。Full Attention 为每个历史位置保留独立的 KV。Linear Attention 把这些记录合进同一个矩阵，相似 key 的写入干扰 [[2]](#la-ref-fast) 会影响先前关联的读出。GLA [[3]](#la-ref-gla) 决定哪些旧信息该淡出，DeltaNet [[4]](#la-ref-delta) 按误差改写指定的关联，GDN [[5]](#la-ref-gdn) 和 KDA [[6]](#la-ref-kimi) 把遗忘和改写放在一起。混合架构留下一部分全局层，遇到要找原记录的任务时，仍有逐条检索的路径。

![从逐 token KV 到递推状态，再到混合检索](images/la-memory-roadmap.png){#fig-la-memory-roadmap width="60%"}

## 从 Attention 到状态记忆

Full Attention 怎样查历史？以一份超长的部署手册为例，手册的开头先写着「端口是 8080」，后来修订为「端口改成 9090」。读到最后一句「现在应该用哪个端口？」时，Full Attention 让当前位置的 query 与可见位置的 key 逐个打分，再从对应的 value 里取出信息。两处配置都还在历史里，模型可以用措辞和位置给新版更高的分。@fig-la-explicit-retrieval 中顶部每条缓存记录都参与打分，「9090」只有在得分较高时，才会在读出中占更大权重。

![Full Attention 读取保存在 KV Cache 中的记录。图中的两处端口只用于演示，实际 query 会访问全部可见位置。](images/la-explicit-retrieval.png){#fig-la-explicit-retrieval}

生成时，先前 token 的 key 和 value 已经算过，模型把它们保存在 KV Cache 里。这样省了重复计算，但每处理一个新 token 仍要追加一组 KV，下一步还要扫描更长的历史。模型、精度和 batch 相同，上下文从 4K 到 128K，KV Cache 会线性增长 **32 倍**。Prefill 处理整段输入，第一个位置看 1 个位置，第二个看 2 个，合起来是 $N(N+1)/2$ 个配对，算量随长度平方增长。即使引入 GQA 结构可以减少每个 token 要存的 KV，Flash Attention 可以减少计算中间量的搬运。全局层的 query 依然要和整段可见历史配对。

怎样把历史融入状态记忆？如果每条记录对结果的贡献能够拆成「与当前查询有关的部分」和「历史自己就能累加的部分」，就可以先合并历史，再等 query 来读。这里用特征映射 $\phi$ 把原始 query 和 key 变成 $q_t=\phi(\tilde q_t)$、$k_i=\phi(\tilde k_i)$，用内积 $q_t^\top k_i$ 打分。Katharopoulos 等人 [[1]](#la-ref-kath) 采用 $\phi(x)=\operatorname{ELU}(x)+1$。换了打分函数，才有下面这种重排。结合律适用于这个核化算子，标准 Softmax Attention 另有自己的计算结果。

先看加权和。原来是用同一个 $q_t$ 给每个历史 value 打分，再把结果相加。把同一个 $q_t$ 提出来，就可以先累加历史的外积。再单独记一份 key 的总和，让输出除以总分，避免重复写入就把输出幅度成倍放大：

$$
\sum_{i=1}^{t}(q_t^\top k_i)v_i
=\left(\sum_{i=1}^{t}k_iv_i^\top\right)^\top q_t,
\qquad
S_t=\sum_{i=1}^{t}k_iv_i^\top,\quad z_t=\sum_{i=1}^{t}k_i .
$$

@fig-la-kernel 的下支路把当前 key 和 value 写进矩阵 $S_t$，上支路把当前 key 加进向量 $z_t$。两份状态从零开始，每步只加当前位置，所以不会读到未来。query 从矩阵读出加权和，再用自己与 $z_t$ 的内积归一化。

$$
S_t=S_{t-1}+k_tv_t^\top,\qquad
z_t=z_{t-1}+k_t,\qquad
o_t=\frac{S_t^\top q_t}{q_t^\top z_t}.
$$

![因果 Linear Attention 的两份状态。下支路累加 key–value 外积，上支路累加 key 并提供归一化分母。](images/la-kernel.png){#fig-la-kernel}

每个 Head 只需保留一份 $d_k\times d_v$ 矩阵和一个 $d_k$ 维向量。 Head 维度固定后，读入第 128K 个 token 和读入第 4K 个 token 更新的是同样大小的状态。每步核心算量为 $O(d_kd_v)$，整段为 $O(Nd_kd_v)$。训练还要为反向保存或重算中间量。

再看两个端口。假设两次写入用的是同一个 key，两个 value 分别编码 8080 和 9090。累加只记两项的和，先写 8080 还是先写 9090，最后的 $S_t$ 和 $z_t$ 都一样。后续 query 即使知道要找端口，也无法单凭这两份状态判断哪个值更晚写入。

即使两个 key 不完全相同，只要方向相近，也容易在同一次查询中一起被读出。例如，「端口」和「端口范围」的 key 若相近，查询端口时就可能混入端口范围的 value。模型可以学习让两者更容易分辨，但这两条记录仍叠加在同一份状态中。

## Linear Attention 记忆演进

把端口改成 9090 时，我们希望这个 key 的读出更接近新值。按 Schlag 等人 [[2]](#la-ref-fast) 的解释，$S_t$ 相当于一份临时的权重矩阵（fast weights）。每来一个 token，它就可能被改写。模型平时学习到的参数则负责生成 key、value 和门控。下文用 $S_t^\top q_t$ 表示矩阵的读出，先看矩阵怎样更新。用 $k_1=k_2=1$ 表示同一个「端口」查询方向，$v_1=(1,0)^\top$ 表示 8080，$v_2=(0,1)^\top$ 表示 9090。这两个坐标是为了看清旧值与新值各剩多少。第一次写满，得到 $S_1=(1,0)$。如果第二次也直接累加，$S_2=(1,1)$，两次写入的权重相同。

一种方法是每次写入前先把旧状态乘一个保留比例。以端口为例，如果旧值保留 65%，新值按原样写入，第二步的状态就变成 $(0.65,1)$，读出更偏向 9090。同一段历史中的其他关联也可能被压低。

RetNet [[7]](#la-ref-retnet) 为不同 Head 分配不同的衰减尺度。对一个给定 Head ，写入时刻为 $i$ 的内容到 $t$ 时刻会乘上 $\gamma^{t-i}$。Gated Linear Attention（GLA）[[3]](#la-ref-gla) 的 key 侧门控让当前输入产生 $\alpha_t\in(0,1)^{d_k}$，按 key 方向调节旧状态。记 $D_t=\operatorname{diag}(\alpha_t)$，则

$$
S_t=D_t S_{t-1}+k_tv_t^\top.
$$

左乘 $D_t$ 会逐行缩放状态矩阵。同一行叠加的关联会一起衰减。要只改端口对应的值，可以先用端口的 key 读出旧值，再按误差写回。

如果端口的 key 已经读出了 8080，这次写入就沿该 key 的方向把旧预测往 9090 推。改多少由更新率决定。用同一组值，第二次的误差是 $(-1,1)$，更新率取 $0.35$，加回 $(-0.35,0.35)$，状态就变成 $(0.65,0.35)$。

当前 key 从旧状态读出的预测为 $\hat v_t=S_{t-1}^\top k_t$。用平方误差 $\tfrac12\|S^\top k_t-v_t\|^2$，在 $S=S_{t-1}$ 处取梯度，得到 $k_t(\hat v_t-v_t)^\top$。一步学习率为 $\beta_t$ 的更新就是 Delta Rule：

$$
\begin{aligned}
S_t
&=S_{t-1}+\beta_t k_t(v_t-\hat v_t)^\top\\
&=(I-\beta_t k_tk_t^\top)S_{t-1}+\beta_t k_tv_t^\top.
\end{aligned}
$$

用同一个单位 key 查询，新读出为 $(1-\beta_t)\hat v_t+\beta_tv_t$。换成另一个 key $k^\prime$，读出的改变量随 $(k^\prime)^\top k_t$ 缩放，正交方向不受影响。用 $S_t=A_tS_{t-1}+B_t$ 分别表示旧状态的变换和当前写入。

用 $S_t=A_tS_{t-1}+B_t$ 回看这个例子，累加保留全部旧状态，遗忘缩放旧状态，Delta Rule 只沿 key 方向减去旧预测。三种写入的数值在 @fig-la-repeat 的前三组。接下来把遗忘和纠错放进同一次更新。

@fig-la-deltanet-paper 左边是一层 DeltaNet Transformer [[4]](#la-ref-delta)，右边展开 Delta Rule。沿底部输入向上，Q/K/V 经过投影、短卷积和 SiLU，Q/K 再做 L2 归一化。旁路生成写入率。Delta Rule 混合 token，SwiGLU 混合通道。

![DeltaNet Transformer 与 Delta Rule 模块。原图截取自 Yang 等人论文 Figure 2，CC0。](images/delta-net-paper-architecture.png){#fig-la-deltanet-paper width="72%"}

<iframe src="../10-Predictive/labs/lab.html#delta" title="线性快权重的更新与键干扰" width="100%" height="520"></iframe>

## GDA 与 KDA 模型结构

Gated DeltaNet（GDN）先按每 Head 的比例衰减旧状态，再做 Delta 更新。Kimi Delta Attention（KDA）把比例细化到每个 key 通道。两者都从**衰减后**的状态读旧值，按误差写回，query 再读新状态。

例如先保留旧关联的 65%，再改写保留下来的 35%，旧分量只剩 $0.65(1-0.35)=0.4225$。GDN 对一整个 Head 用同一个保留比例，KDA 可以让同一 Head 的两行分别保留 65% 和 25%。

令 $G_t=\alpha_t I$ 表示 GDN 的衰减，或令 $G_t=D_t$ 表示 KDA 的衰减。记 $P_t=I-\beta_t k_tk_t^\top$。先算衰减后的状态 $\bar S_t=G_tS_{t-1}$，再用当前 key 读出 $\hat v_t=\bar S_t^\top k_t$。把误差 $v_t-\hat v_t$ 沿 $k_t$ 写回，展开就能看出 $P_t$ 和 $G_t$ 的先后关系

$$
\begin{aligned}
S_t &= \bar S_t+\beta_t k_t(v_t-\bar S_t^\top k_t)^\top\\
    &= \bar S_t-\beta_t k_t k_t^\top\bar S_t+\beta_t k_tv_t^\top\\
    &= (I-\beta_t k_tk_t^\top)G_t S_{t-1}+\beta_t k_tv_t^\top.
\end{aligned}
$$

GDN 中 $G_t=\alpha_t I$，两项可以交换，得到 $\alpha_t P_t$。KDA 中 $G_t=D_t$，逐行缩放再沿 key 修正，通常只能按 $P_tD_t$ 的顺序做。$A_t$ 和 $B_t$ 分别为 $d_k\times d_k$ 和 $d_k\times d_v$。实际更新可拆成逐元素缩放、矩阵向量积和外积，无需显式构造稠密的 $A_t$。

| 算子 | 旧状态转移 $A_t$ | 当前写入 $B_t$ |
|---|---|---|
| 基础 Linear Attention | $I$ | $k_tv_t^\top$ |
| GLA（key 侧衰减） | $D_t$ | $k_tv_t^\top$ |
| DeltaNet | $P_t$ | $\beta_t k_tv_t^\top$ |
| GDN | $\alpha_t P_t$ | $\beta_t k_tv_t^\top$ |
| KDA | $P_tD_t$ | $\beta_t k_tv_t^\top$ |

回到端口例子，@fig-la-repeat 的第四组把前两种改进叠起来：GDN 先把旧值从 1 压到 0.65，再擦掉其中的 35%，剩下 0.4225；新值从 0 写到 0.35。每组的左格和右格分别是旧值和新值的分量。

![同一个 key 连写两次。四组矩阵分别显示累加、遗忘、误差更新和两者组合的结果。](images/la-repeat.png){#fig-la-repeat}

再取 $k_1=k_2=(1,1)^\top/\sqrt{2}$，使用相同的两个 value 和 $\beta_2$，给两个通道分别设保留率 $0.65$ 和 $0.25$。第一步的旧 value 列是 $k_1$。第二步先衰减，该列变为 $(0.65,0.25)^\top/\sqrt{2}$，此时读得的旧分量是 $0.45$。旧分量沿 key 方向扣掉 $0.35\times0.45$，新分量沿同一方向写入 $0.35$。@fig-la-gdn-kda-update 把旧值那一列逐步展开，图内数值均乘了 $\sqrt{2}$，便于对照。把两列放回矩阵，KDA 的第二步状态为

$$
S_2=\frac{1}{\sqrt{2}}
\begin{bmatrix}
0.4925 & 0.35\\
0.0925 & 0.35
\end{bmatrix}.
$$

![同一个二维 key 下，GDN 与 KDA 如何衰减并修正旧值列。两者使用相同的 key 和更新率。](images/la-gdn-kda-update.png){#fig-la-gdn-kda-update}

若把反过来的 $D_2P_2$ 用在旧状态上，旧 value 列会变成 $(0.4225,0.1625)^\top/\sqrt{2}$。沿当前 key 查询时两种旧分量的和相同，换一个查询方向即可区分。例如 $q=(1,0)^\top$ 会读取第一行。这里的顺序采用 KDA 原论文 [[6]](#la-ref-kimi) 式 (1) 及 §6.2 的递推定义。

@fig-la-gdn-paper 右侧放大 GDN 论文 [[5]](#la-ref-gdn) 中的一层网络。先看汇入 Gated Delta Rule 的 Q、K、V、衰减和更新率，再沿最右侧线看输出门接在哪里。左侧的 H1、H2 展示了论文里的滑动窗口混合层。

![Gated DeltaNet 的 H1、H2 混合结构与 token mixer。原图截取自 Yang 等人论文 Figure 1，CC BY 4.0。](images/gated-deltanet-paper-architecture.png){#fig-la-gdn-paper width="100%"}

底部的短卷积让 Q、K、V 带上邻近 token 的信息，随后对 Q、K 做归一化。最右侧的输出门接在读出归一化之后、输出投影之前。它影响下一层收到什么，状态已经在前面的递推中更新。要对照 KDA 的对应模块，可以沿 Flash Linear Attention v0.4.0 的 KDA 层实现 [[8]](#la-ref-fla) 查看投影和输出门的位置。

把 $k_t$ 归一化到单位长度后，$P_t$ 在 key 方向上的系数是 $1-\beta_t$，正交方向的系数为 1。这样可以控制一次修正沿 key 方向抹掉多少旧内容。GDN 同一个 Head 里不同 key 通道共用保留率，KDA 可以压低一行、同时保留另一行的信息。两者都存 $d_k\times d_v$ 矩阵。光看递推核心，衰减、读旧值、外积写回、读输出的工作量都随 $d_kd_v$ 增长；KDA 增加的是生成和应用每通道的衰减值。加宽 key 或 value 能给关联更多表示空间，也会增加状态容量和每步读写。

**扩展阅读。** Gated DeltaNet-2 [[9]](#la-ref-gdn2) 将擦除和写入分开。在 KDA 中，标量 $\beta_t$ 同时决定擦掉多少旧值、写进多少新值。Gated DeltaNet-2 为 key 通道引入擦除门 $b_t$，为 value 通道引入写入门 $w_t$。衰减后用 $b_t\odot k_t$ 读旧值，用 $w_t\odot v_t$ 作为目标，差值仍沿 $k_t$ 写回。两门都退化为同一个标量时，更新回到 KDA。论文初版发表于 2026 年 5 月，此处采用 v2 的式 (8)–(10)。

## 并行、递推与分块计算

同一条状态更新规则可以按序列并行计算、逐 token 递推，或按块处理。三种执行方式的差别在于中间结果和状态依赖怎样组织。

### 同一段输入的三种计算形式

@fig-la-compute-forms 用同一段六 token 序列对照三种形式。第一行把可见位置的配对放进一个矩阵。第二行每来一个 token 就更新一次状态。第三行采用分块计算 [[3]](#la-ref-gla)，把序列拆成三个块，块内并行，块间传递边界状态。训练和 Prefill 已知整段输入，可以按块组织矩阵运算。Decode 一步只有一个新 token，可以直接递推。

![同一序列的并行、递推和分块形式。中、下两行的横向箭头传递状态。顶行公式展示分子，归一化见前文](images/la-compute-forms.png){#fig-la-compute-forms}

把整段的 query、key、value 按行堆成 $Q,K,V$。并行形式先算因果得分矩阵 $A=(QK^\top)\odot M$，再算分子 $AV$ 和每行分母 $A\mathbf1$。这里的 $M$ 只保留对角线和下三角，$\mathbf1$ 为全 1 向量。递推形式用前面两份状态逐步累加。对任意第 $i$ 行，两种形式都在相同的特征映射、相同的初始状态和因果范围下，累加前 $i$ 个位置的相同贡献并除以同一个分母。零初始状态时直接得到上面的矩阵形式。有限精度下，两种求和顺序仍可能产生舍入差异。

以图中的第二块为例，第三、第四个 token 都可以从第一块传来的状态读历史。第四个还要看第三个，这部分留在当前块里算。把一个块的 $C$ 个 query、key、value 按行堆成 $Q,K,V$。设入块状态为 $S_{\mathrm{in}}$，因果掩码 $M$ 在对角线及其以下为 1，其他位置为 0。每个块内位置读取两部分，分别是块之前的历史与当前块中已经可见的位置：

$$
Y=QS_{\mathrm{in}}+\bigl((QK^\top)\odot M\bigr)V,
\qquad
S_{\mathrm{out}}=S_{\mathrm{in}}+K^\top V .
$$

$Y$ 是分子。令 $\mathbf 1$ 为长度 $C$ 的全一列向量，分母是 $Qz_{\mathrm{in}}+((QK^\top)\odot M)\mathbf 1$。块末做 $z_{\mathrm{out}}=z_{\mathrm{in}}+K^\top \mathbf 1$，输出按行除以分母。在零初始状态、同一因果掩码及特征映射下，全序列可作为一个块计算，也可逐位置递推。浮点加法的顺序和中间量精度可能带来数值差异。

@fig-la-gla-map 把 GLA [[3]](#la-ref-gla) 的因果依赖画成矩阵。白区由因果掩码排除，斜对角上的彩色区域在块内计算，灰色的跨块历史通过块首状态汇入。图中的二级分块和精度安排来自 GLA 的具体实现。

![GLA 的块内配对、跨块依赖与因果掩码。原图取自 Yang 等人 GLA 论文的图 3，CC BY 4.0。](images/gla-paper-chunk-map.png){#fig-la-gla-map width="76%"}

### Delta Rule 块内并行

还是同一个 key 连写两个 value。第二次写入前得知道第一次写进了什么，否则算不出误差。DeltaNet 论文采用的紧凑 WY 表示 [[4]](#la-ref-delta) 可以把这种先后关系放进一个块内的矩阵，用三角求解算出所需的修正，再用矩阵乘法生成输出。

DeltaNet 的写入量取决于之前的状态，无法直接把 $\beta_i k_iv_i^\top$ 求和来得到正确结果。块内先将 $S_i$ 写作

$$
S_i=S_{\mathrm{in}}+\sum_{j=1}^{i} k_j e_j^\top,
\qquad
e_i=\beta_i(v_i-S_{i-1}^\top k_i).
$$

代入 $S_{i-1}$，每个 $e_i$ 只依赖块内先前行的误差及入块状态。将 $e_i^\top$ 堆叠为 $E\in\mathbb R^{C\times d_v}$，令 $B=\operatorname{diag}(\beta_1,\ldots,\beta_C)$，$L=\operatorname{tril}(BKK^\top,-1)$，则

$$
(I+L)E=B(V-KS_{\mathrm{in}}).
$$

$I+L$ 是单位下三角矩阵。用相同的左端分别求解两个右端，得到 $(I+L)W=BK$ 与 $(I+L)U=BV$，于是 $E=U-WS_{\mathrm{in}}$。代回可把出块状态和块内读出写成

$$
\begin{aligned}
S_{\mathrm{out}} &=(I-K^\top W)S_{\mathrm{in}}+K^\top U,\\
Y &= QS_{\mathrm{in}}+\bigl((QK^\top)\odot M\bigr)E.
\end{aligned}
$$

其中 $I-K^\top W=P_C\cdots P_1$ 是紧凑 WY 形式。$K^\top$ 的形状是 $d_k\times C$，$W$ 是 $C\times d_k$，所以对单位阵的修正秩至多为 $\min(C,d_k)$。这两个因子保留了更新顺序，交换 token 通常会改变变换。$W$、$U$ 可以先用本块的输入算好，上一块的状态只在组合时用到。这样就能用块内矩阵计算代替逐 token 把整份状态写回 HBM。

@fig-la-wy-two-writes 只画块内第二次写入的那一行。若 $S_{\mathrm{in}}=0$，第一次写满，第二次 $\beta_2=0.35$，则 $(I+L)$ 的左下角是 $0.35$。第二行从 $\beta_2v_2$ 减去 $0.35e_1$，得到 $e_2=(-0.35,0.35)^\top$，块末状态即 $(0.65,0.35)$。逐步递推和块内三角求解得到同一个结果。

![用重复 key 跟踪两次 Delta 写入。连线显示第二行怎样使用第一行的误差。](images/la-wy-two-writes.png){#fig-la-wy-two-writes}

当状态每步还乘一个衰减门时，可以把块中从位置 $j$ 到 $i$ 的纯衰减写成 $D_iD_{i-1}\cdots D_{j+1}$。在 GDN [[5]](#la-ref-gdn) 中它是一个标量乘积，在 KDA [[6]](#la-ref-kimi) 中它对各通道分别连乘。展开状态后，三角系统中的历史 key 内积要先应用这段衰减，块首输入也带上到当前位置的累积衰减。例如对 $i>j$，原来的 $k_i^\top k_j$ 变为 $k_i^\top D_i\cdots D_{j+1} k_j$。GDN 的标量衰减可乘在整个 key 内积上。KDA 要先按通道给 key 乘权，再求内积，因此实现会把累积衰减吸收到分块矩阵的 key 因子里。

@fig-la-flash-paper 对照了 FlashLinearAttention [[3]](#la-ref-gla) 的两条数据流。(a) 串行推进块间状态，把状态暂留在片上。(b) 先生成并写出块边界状态，(c) 再让各块并行读取各自的入块状态并计算输出。图中的颜色标明 HBM 读写和片上中间量。

![FlashLinearAttention 的片上串行推进与写出块边界后并行计算。原图截取自 Yang 等人论文 Figure 1，CC BY 4.0。](images/flash-linear-attention-paper-execution.png){#fig-la-flash-paper width="70%"}

GPU 上，块内 $QK^\top$ 和与 $E$ 的乘积可以按矩阵形状分块，交给矩阵计算单元；下三角求解和状态交接仍然有依赖。块越小，块内配对越少，但状态交接越频繁。块越大，配对、三角求解和暂存量也随之增加。训练需要为反向保存或重算中间量，Prefill 为 Decode 留下块末状态即可。在 Transformers v4.57.1 的实现 [[10]](#la-ref-hf) 中，Qwen3-Next [[11]](#la-ref-qwen) 有缓存且本步输入为一个 token 时走融合递推，其余路径走 chunk。

## Hybrid 混合模型架构

固定大小的状态可以保留历史关联，长距离复制和精确检索仍可能受关联干扰。混合模型在递推层之间插入全局层，让网络重新访问逐 token 的历史。按层混合时，每层维护自己的状态。按 Head 混合则要在一层内执行两套算子。

@fig-la-layer-layout 把四种方案放在同一组层号下。上两行是纯 Full 和纯 Linear。Qwen3-Next [[11]](#la-ref-qwen) 和 Kimi Linear [[6]](#la-ref-kimi) 每四层开放一次全局访问，递推算子和全局注意力各不相同。

![纯 Full、纯 Linear、Qwen3-Next 与 Kimi Linear 的层序。前八层用于比较序列混合算子的位置。依据 Kimi Linear 论文与 Qwen 官方模型卡。](images/la-layer-layout.png){#fig-la-layer-layout}

Qwen3-Next-80B-A3B 有 48 层。@fig-la-qwen-paper 右上支路是 Gated GQA，SDPA 的结果先乘 sigmoid 输出门 [[12]](#la-ref-gate)，再做投影。右下支路是 GDN，$\alpha,\beta$ 进入递推公式，另一条门控支路调节当前读出。左侧画出了两种层的残差、归一化和 MoE。

![Qwen3-Next 的全局 Gated Attention、GDN 与 MoE 层。原图来自 Qwen 团队官方模型卡的 Model Overview。](images/qwen3-next-official-architecture.png){#fig-la-qwen-paper width="90%" style="background-color:white;"}

Kimi Linear 每三层 KDA 插入一层全局 MLA。@fig-la-kimi-paper 左侧的 $N\times$ 对应三层 KDA，右下角展开 KDA 的投影、短卷积和门控，右上角展开 MoE 的共享专家与路由专家。KDA 和 MLA 都负责 token 混合，随后由 MoE 混合通道。

![Kimi Linear 的 KDA／全局 MLA 混合层与 MoE 支路。原图截取自 Kimi Team Figure 3，CC BY-NC-ND 4.0。](images/kimi-linear-paper-architecture.png){#fig-la-kimi-paper width="80%"}

Kimi Linear 的消融实验 [[6]](#la-ref-kimi) 用相同训练 FLOPs 预算和超参比较了 16 层、16  Head 的配置。KDA 与 MLA 的比例取 $1:1$、$3:1$、$7:1$，验证困惑度分别为 5.66、5.65、5.70。这个实验里 $3:1$ 略优，换模型或任务仍需重测。

设计时先确定哪些任务必须找回远端原记录，再决定全局层的比例和位置。比例决定有多少层承担全量 KV 和二次配对，位置决定网络在哪些深度能访问原始历史。同样的 3:1 层数，均匀插入与只放在顶部，容量相同，信息可访问的层位不同，质量需要分别验证。按 Head 混合能在同一层分工，但单层要维护两套算子与状态。

## State Cache 与 KV Cache 区别

逐 token 保存 KV 与维护定长递推状态，在历史访问、缓存增长和更新带宽上各有代价。

### KV 追加与状态更新

@fig-la-cache 依据 Transformers 的 Qwen3-Next 实现 [[10]](#la-ref-hf) 绘制。左侧是 Prefill 完成时留下的东西。全局层保留每个位置的 KV，GDN 留下前缀末端的状态矩阵和短卷积历史。看右侧生成一个 token 后的变化：KV 多一条，递推层的两份状态换成更新后的版本。

![同一请求在全局层追加 KV，在递推层替换矩阵状态和卷积缓存。原创示意，依据公开实现。](images/la-cache.png){#fig-la-cache}

这个区别在回滚时尤其明显。假设推测 Decode写了四个候选 token，最后只接受前两个。全局层截断最后两条 KV 即可，GDN 得恢复到第二个 token 后的状态，可以用快照，也可以重算。vLLM v0.12.0 的 Qwen3-Next 实现 [[13]](#la-ref-vllm) 用接受的数量同时约束卷积和递推分支。前缀复用也是同理，需要找到正好停在前缀边界的两份状态。

张量也能看出这个区别。设 batch 为 $B$，已处理长度为 $N$，GQA 的 K 和 V 各为 $[B,h_{\mathrm{kv}},N,d]$。以本书参考模型 [[14]](#la-ref-spec) 的 GDN 布局为例，按 value  Head 保存的递推矩阵为 $[B,h_v,d_k,d_v]$。卷积另存一份 $[B,c,w]$ 的短历史，其中 $c$ 是合并后的 QKV 通道数，$w$ 是保留位置数。前者沿序列轴变长，后两者只随 batch 和固定配置变化。

矩阵每一步都要读、衰减再写回。把它从 FP32 降到更低精度可以节省缓存和搬运，但每步舍入会随反复更新累积，仍要检验长序列的数值误差。

### LLMSys-50B Dense 模型负载

按全书 V1.2 规范 [[14]](#la-ref-spec) 的配置，64 层 Dense 模型由 48 层 GDN 和 16 层 Gated GQA 组成。GDN 每层有 64 个 $128\times128$ 的 FP32 矩阵，以及容量按 4 个位置计的 BF16 短卷积缓存，QKV 合并通道宽 12,288。Gated GQA 每层保留每个 token 的 4 组 BF16 K/V，每向量 256 元素。以 64 层同 Head 配置 Full GQA 作教学对照，记前缀长度为 $N$，单序列缓存字节数为

$$
\begin{aligned}
C_{\mathrm{fixed}} &=48(64\cdot128^2\cdot4+12{,}288\cdot4\cdot2)=206{,}045{,}184,\\
C_{\mathrm{hybrid}}(N)&=C_{\mathrm{fixed}}+65{,}536N,\\
C_{\mathrm{full}}(N)&=262{,}144N .
\end{aligned}
$$

以下为逻辑常驻量，$1\,\mathrm{GiB}=2^{30}$ 字节。权重、执行临时量、分页与多卡复制单列。

| 单序列长度 | Hybrid（GiB） | 64 层 Full GQA（GiB） |
|---|---:|---:|
| 512 | 0.223 | 0.125 |
| 1,048 | 0.256 | 0.256 |
| 8,192 | 0.692 | 2.000 |
| 32,768 | 2.192 | 8.000 |

下面的模拟器直接用上面的公式。8K 时，Hybrid 的 0.692 GiB 由 0.1875 GiB 的矩阵状态、约 0.0044 GiB 的卷积缓存和 0.5000 GiB 的 KV 组成。切到 128K 可以比较增长斜率。放大短上下文，两条曲线在 $206{,}045{,}184/(262{,}144-65{,}536)=1{,}048$ token 相交。

<iframe src="labs/la-cache-simulator.html" title="混合 Attention 交互式缓存容量模拟" width="100%" height="780" style="display:block;border:0;" loading="lazy"></iframe>

[独立打开缓存容量模拟器](labs/la-cache-simulator.html)

**短上下文可能更贵。** 单层 GDN 的固定状态约 4.09 MiB，而单层 GQA 缓存 512 token 只用 2 MiB。叠到整模，Hybrid 用到 0.223 GiB，高于 Full GQA 的 0.125 GiB。过了 1,048 token 才开始节省。Hybrid 的 16 个全局层仍写逐 token KV，每增长一个 token 就增加 64 KiB。整模缓存是「固定项 + 线性项」，长度翻倍时，全局层的 KV 仍然翻倍。

**训练、Prefill、Decode 要分别算。** V1.2 规范 [[14]](#la-ref-spec) 给出的每层 Attention 参数量约为 177.0M（GDN）和 163.6M（Gated GQA）。48+16 层合计约 11.113B，64 层同配置 Full GQA 对照约 10.469B，均只统计 Attention 模块。训练取决于块内并行、反向要留多少激活和是否重算。Prefill 则有一个容易量化的差别。对全局层，因果打分与 value 聚合的前向核心算量是 $L_{\mathrm{full}}\cdot4h d\cdot N(N+1)/2$，其中 $h=32$、$d=256$，一次乘加计 2 FLOP。固定块长时，GDN 还要线性支付分块计算、投影和卷积成本。下表只列全局 Attention 的配对计算。

| Prefill 长度 | 64 层 Full GQA | Hybrid 的 16 个全局层 |
|---|---:|---:|
| 8,192 | 70.38 TFLOP | 17.59 TFLOP |
| 32,768 | 1,125.93 TFLOP | 281.48 TFLOP |
| 131,072 | 18,014.54 TFLOP | 4,503.63 TFLOP |

32K Decode 每步只处理一个新 token。16 个全局层的打分和聚合约为 17.18 GFLOP。GDN 的旧值预测、写回和读出三项约为 0.302 GFLOP，按 $48\times64\times6\times128^2$ 估算，衰减、卷积、归一化和投影另计。这些数字用于比较核心工作量，实际时延取决于 batch、硬件和实现。

**固定容量仍要付读写账。** 同一步 Decode 中，全局层历史 KV 理想地各读一遍，单序列约读 2 GiB。若 48 层 GDN 的 FP32 矩阵状态各读写一次，单序列约搬 384 MiB，另计卷积和新增 KV。这是逻辑访问量。算子融合、分片、片上复用、重读和 batch 共同决定实际 HBM 流量。长上下文首先放大全局扫描，短上下文可能更受权重读取与固定状态搬运影响。单步并行处理 $B$ 条同长度序列时，状态驻留和上述逻辑访问量大致乘以 $B$，权重则可以跨 batch 复用。

**混合比例也决定并发上限。** 若有 32 GiB 专供逻辑缓存，32K 时，64 层 Full GQA 对照可容纳 4 条等长序列，48+16 的 Hybrid 可容纳 14 条。将全局层减到 8 层、其余 56 层按同一 GDN 配置估算，单序列约 1.224 GiB，可容纳 26 条。这是只看容量的示例，质量仍需测量，实际并发还受权重、临时显存与带宽预算约束。

第 1.4 节的 DSA 在保留逐 token 历史的同时，用索引筛选参与主 Attention 的条目。V1.2 规范 [[14]](#la-ref-spec) 中的 LLMSys-500B-A40B 是 **48 层 DSA**，上面的 **64 层 Hybrid** 属于 LLMSys-50B Dense。表格比较的是检索和存储机制，容量数字不能直接作为不同模型整机效率的排名。

| 维度 | Full GQA | DSA | Hybrid Attention |
|---|---|---|---|
| 检索方式 | 全历史检索 | 稀疏历史检索 | 固定状态与显式检索结合 |
| 历史状态 | 逐 token KV | 逐 token 潜空间 KV 与 indexer 缓存 | 递推矩阵、卷积历史与逐 token KV |
| 主 Attention 访问 | 扫描全量可见历史 | 由 indexer 选 Top-k；索引评分也有开销 | 递推层读状态，全局层读逐 token 历史 |
| 缓存随长度增长 | 线性 | 线性；Top-k 不截断常驻缓存 | 固定项 + 全局层的线性项 |
| 精确找回远端记录 | 有逐条访问路径，仍依赖打分 | 依赖候选召回 | 保留全局层逐条访问，递推层只读聚合状态 |
| 系统瓶颈 | 长序列 KV 扫描 | 索引评分与稀疏读取 | 状态读写、全局 KV 和两类算子的调度 |

## 总结与思考

端口从 8080 改成 9090，递推层可以更新当前值；要查回原文，全局层保留了逐条检索的路径。全局层越多，长上下文的 KV 缓存也越大。选混合比例时，可以在目标上下文长度下同时测两件事：旧记录还能找回多少，显存能容纳多少条并发请求。

## 参考与引用

以下资料对应线性注意力的状态更新规则、混合架构与参考实现。

1. []{#la-ref-kath}**原始论文** Katharopoulos 等，[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf)，ICML 2020
2. []{#la-ref-fast}**原始论文** Schlag 等，[Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf)，ICML 2021
3. []{#la-ref-gla}**原始论文** Yang 等，[Gated Linear Attention Transformers with Hardware-Efficient Training](https://arxiv.org/html/2312.06635)，ICML 2024
4. []{#la-ref-delta}**原始论文** Yang 等，[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/html/2406.06484)，NeurIPS 2024
5. []{#la-ref-gdn}**原始论文** Yang 等，[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/html/2412.06464v3)，ICLR 2025
6. []{#la-ref-kimi}**技术报告** Kimi Team，[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/html/2510.26692v2)，arXiv:2510.26692v2
7. []{#la-ref-retnet}**原始论文** Sun 等，[Retentive Network: A Successor to Transformer for Large Language Models](https://arxiv.org/pdf/2307.08621)，arXiv:2307.08621
8. []{#la-ref-fla}**源码** Flash Linear Attention，[KDA 层实现](https://github.com/fla-org/flash-linear-attention/blob/v0.4.0/fla/layers/kda.py)，v0.4.0
9. []{#la-ref-gdn2}**原始论文** Hatamizadeh、Choi 和 Kautz，[Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](https://arxiv.org/html/2605.22791v2)，arXiv:2605.22791v2
10. []{#la-ref-hf}**源码** Hugging Face Transformers，[Qwen3-Next 实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py)，v4.57.1
11. []{#la-ref-qwen}**模型卡** Qwen Team，[Qwen3-Next-80B-A3B-Thinking](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking#model-overview)
12. []{#la-ref-gate}**原始论文** Qiu 等，[Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/html/2505.06708)，arXiv:2505.06708
13. []{#la-ref-vllm}**官方文档** vLLM，[Qwen3-Next 实现](https://docs.vllm.ai/en/v0.12.0/api/vllm/model_executor/models/qwen3_next/)，v0.12.0
14. []{#la-ref-spec}**项目规范** LLMSys，[参考模型与计算规范](../../../model-spec.md)，V1.2
