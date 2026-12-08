<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.7 残差连接与循环 Transformer (DONE)

::: {.source-credit}
By: ZOMI
:::

传统 Transformer 把一连串 Block 从下往上堆起来。每个 Block 执行一次 Attention 和 FFN，再分别把两次计算结果加回输入。这条将输入直接送到加法节点的旁路，就是标准残差连接。**标准残差已经是传统 Transformer 的一部分。** 本节讲的残差变体，改变的是这条旁路能保存什么、后面的层能读回什么。

循环 Transformer 改的是 Block 的执行方式。传统堆叠依次通过一组组独立权重，循环架构则把某段 Block 的输出接回这一段的入口，用同一组权重再算一次。一次生成里，模型可以多更新几轮隐藏状态，再输出下一个 token。以 64 次层执行为例，可以执行 64 组独立权重各一次，也可以执行 16 组权重各四次。两种方式的计算深度相同，权重容量不同。历史 KV 怎么存，则要看每轮是否有自己的缓存。

**本节的三大核心架构是 mHC、AttnRes、Loop Transformer。** mHC 把一条残差流扩成多条，AttnRes 让当前层挑选过去的输出，Loop Transformer 让共享层反复更新表示。把这三项连起来，就能回答本节的主问题。**如何突破传统 Transformer 固定的逐层计算结构，重新设计深度方向上的信息传播、参数组织与计算预算。**

设 $j$ 表示一次计算的位置，$\mathcal H_j$ 是这个位置可访问的状态，$g(j)$ 把执行位置映射到权重实例。把子层拆成读入、计算和写回三个动作：

$$
\begin{aligned}
z_j&=\mathcal R_j(\mathcal H_j),\\
u_j&=F_{\theta_{g(j)}}(z_j),\\
\mathcal H_{j+1}&=\mathcal W_j(\mathcal H_j,u_j).
\end{aligned}
$$

固定深度下，每个 token 都通过同一组执行位置。遇到早退或跳层时，用 $D(x)$ 表示输入 $x$ 实际走过的路径。

## 残差连接与深度信息传播

标准残差提供了从浅层通往深层的直接路径。要理解残差架构为何还会演进，需要区分直接路径能否传播信号，以及接收层能否从累加后的状态中辨认出某次更新。

ResNet [[1]](#ref-1) 把学习目标重写为对输入的增量。Pre-Norm Transformer [[2]](#ref-2) 把归一化放进计算分支，使 Attention、FFN 各自保留一条恒等旁路。这里用 $l$ 计一次子层更新，一个 Decoder Block 因而有两个这样的更新位置。固定一个 token，写成：

$$
x_{l+1}=x_l+F_l(\operatorname{Norm}(x_l)),\qquad
x_L=x_0+\sum_{l=0}^{L-1}F_l(\operatorname{Norm}(x_l)).
$$

先从底部的 $x_l$ 向上读 @fig-pre-post-norm。左侧 Post-Norm 的旁路绕过 Attention，却绕不过相加后的 Layer Norm。右侧 Pre-Norm 把 Layer Norm 移进 Attention 分支，旁路一直通到加法节点。上半段的 FFN 重复同样的安排。两边都有残差连接，区别在于旁路上有没有归一化。

![Post-LN 与 Pre-LN 的 Attention、FFN 和残差旁路。Xiong 等，Figure 1。](images/prenorm-postnorm-paper.png){#fig-pre-post-norm width="64%"}

前向的直接项对应局部 Jacobian 中的 $I$。令 $f_l=F_l\circ\operatorname{Norm}$，则 $\partial x_{l+1}/\partial x_l=I+J_{f_l}$。反向信号包含经过 $I$ 的路径，也包含经过各分支及它们的连乘项。Post-Norm 把 $\operatorname{Norm}$ 置于求和之后，局部 Jacobian 变为 $J_{\operatorname{Norm}}(I+J_{F_l})$，每条路径都经过归一化导数。相应的初始化梯度分析有具体的网络与参数分布假设。

例如四次更新的输出分别为 $v_1,\ldots,v_4$。若第一个子层写入一个方向，后续多个子层写入另一个方向，最终读取的 $x_L$ 仍含 $v_1$，但对累加状态归一化时，$v_1$ 在输入中的相对贡献可能下降。这个**信息稀释**问题与恒等支路的梯度路径可以同时存在。固定加法给分支的系数都是 1，分支的向量方向、范数和后续变换仍然不同。

一种思路是让残差更新带缩放，例如

$$
x_{l+1}=x_l+\alpha_lF_l(x_l).
$$

DeepNorm [[3]](#ref-3) 提供另一种面向深层训练的调整。它在 Post-Norm 中对旁路做缩放，计算 $\operatorname{LN}(\alpha x_l+F_l(x_l))$，同时用不同的初始化增益 $\beta$ 调整 FFN、Attention 的 V 投影和输出投影。论文针对不同架构给出不同的 $\alpha,\beta$。这类缩放控制层更新的量级，多流残差进一步改变状态中可以同时保留的表示。

**标准残差解决了深层网络的一部分可训练性问题，深度方向的信息组织仍取决于它怎样混合与保存中间结果。** 从单条旁路向多条残差流扩展，正是对后一个问题的回应。用 DepthBench [[4]](#ref-4) 一类受控任务，可以进一步区分模型声明的层数和任务真正需要、且模型实际学会使用的计算深度。

## 多流残差与超连接

多流残差把单个 token 的残差向量扩展成 $n$ 条流，Attention 和 FFN 仍接收宽度为 $d$ 的向量。额外的流提供了多条可读写路径，也引入了一个会跨深度连续相乘的混合矩阵。

### 从单流旁路到多流读写

Hyper-Connections（HC）[[5]](#ref-5) 问的是怎样把一条深度方向的旁路扩展成多条通路。设 $X_l$ 的每一行是一条残差流，$A_l$ 从这些流里合成子层输入，$B_l$ 把子层输出写回各流，$M_l$ 混合进入当前子层之前的状态。省略子层自身的归一化写作：

$$
z_l=A_lX_l,\qquad
X_{l+1}=M_lX_l+B_lF_l(z_l).
$$

$$
X_l\in\mathbb R^{n\times d},\qquad
A_l\in\mathbb R^{1\times n},\quad
B_l\in\mathbb R^{n\times1},\quad
M_l\in\mathbb R^{n\times n}.
$$

@fig-residual-streams 把作者给出的单流和四流架构放在同一张图。两边都从底部输入读起。右图从 $X$ 分出两路。左分支经过 $A$、$F$、$B$，携带本次计算的结果。右分支经过 $M$，携带混合后的原状态。两路在加法节点汇合，输出仍是四条流。对照 [HC 原论文图 2](https://arxiv.org/html/2409.19606v3) 的双流示意时，重点看同一份输入怎样同时进入子层和残差混合。

![标准残差与 HC / mHC 的多流读写。](images/residual-streams.png){#fig-residual-streams width="100%"}

取 $n=2$、$d=1$、$X_l=(2,0)^\top$。如果 $A_l=(1/2,1/2)$，则 $F_l$ 读到的是 $1$。若 $F_l(1)=0.6$，$B_l=(1,1/2)^\top$，而 $M_l$ 将原状态混为 $(1.5,0.5)^\top$，两流分别写成 $2.1$、$0.8$。下一子层可以换一组读取系数，对两条流给出不同权重。该例把多流能保留的差异落实到了可追踪的数值上。

### 双随机混合与约束成本

@fig-mhc-paper 从左到右给出标准残差、HC 和 mHC。对照中、右两个面板，蓝色的子层仍只执行一次，橙色的三个 HC 映射在右图换成绿色的约束映射。其中 Res Mapping 处理多流旁路，mHC 把这一映射约束到双随机矩阵集合，Pre/Post 两个映射分别使用各自的约束。用这张原图先找出受约束的支路，再用下面的乘积说明约束为何影响深层传播。

![标准残差、HC 与 mHC 的连接差异。原图来自 Xie 等《mHC》v2 Figure 1。](images/mhc-architecture-paper.png){#fig-mhc-paper width="100%"}

把残差更新展开，最早状态的一条直接传播分量为 $M_{L-1}\cdots M_0X_0$。若每层都沿同一个方向放大，例如 $M_l=1.1I$，经过 64 次混合后，该方向会在这个简化算例中被放大约 $446$ 倍。若矩阵是非负、行列和都为 1 的双随机矩阵，常量方向保持不变，行列绝对和所诱导的范数满足

$$
M\mathbf1=\mathbf1,\quad \mathbf1^\top M=\mathbf1^\top,\quad M\ge0,
\qquad
\|M\|_2\le\sqrt{\|M\|_1\|M\|_\infty}=1.
$$

多个这样的矩阵连乘仍为双随机矩阵。Manifold-Constrained Hyper-Connections（mHC）[[6]](#ref-6) 对 $M_l$ 使用 Sinkhorn–Knopp 约束。先对打分取指数使其为正，再交替把每行除以行和、每列除以列和。有限迭代近似得到双随机矩阵。这个界约束的是残差混合本身。完整网络还会经由 $F_l$ 写入新信号，动态混合系数对输入的导数同样进入反向传播。

mHC-lite [[7]](#ref-7) 换了一种实现。它用 softmax 产生置换矩阵的组合权重，两流时只需单位矩阵与交换矩阵：

$$
M(p)=pI+(1-p)\begin{bmatrix}0&1\\1&0\end{bmatrix}
=\begin{bmatrix}p&1-p\\1-p&p\end{bmatrix},
\quad 0\le p\le1.
$$

@fig-mhc-lite-paper 把两种 $M_l$ 构造并排。左边的行、列归一化作用于同一份打分矩阵，右边先对置换系数做 softmax，再用加权求和直接合成矩阵。这个差别决定了运行时要反复执行小矩阵归一化，还是计算一组系数与结构矩阵的组合。mHC-lite 和 MoR 原图采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

![mHC 与 mHC-lite 的残差混合矩阵构造。Yang、Gao，原论文 Figure 1，CC BY 4.0。](images/mhc-lite-paper.png){#fig-mhc-lite-paper width="60%"}

前例用的 $p=0.75$，常量方向特征值为 1，两流之差每次混合乘以 $2p-1=0.5$。直接构造在精确算术下满足双随机约束。对更多流枚举全部置换会引入 $n!$ 个候选，两个方案的实现开销需要按流数和具体 kernel 比较。

**mHC-lite 与 KromHC** [[8]](#ref-8) 都在改变小矩阵的构造方式。mHC-lite 显式混合置换，KromHC 把 $n$ 条流重排成多个轴，用较小的双随机因子做 Kronecker 积。两个因子的行和、列和都是 1，乘积仍满足这两组约束。因子化减少系数生成规模，也限制了单个混合矩阵可以表示的连接模式。部署时还需要检查小矩阵是否与流混合融合，以及张量重排会不会引入额外读写。

DeepSeek-V4 [[9]](#ref-9) 的架构图把 mHC 分别放在 Attention 与 FFN 周围。官方推理实现先把 $[B,T,n,d]$ 聚合为 $[B,T,d]$，子层计算后再把输出写回 $[B,T,n,d]$。多流使残差读写变宽，而权重大矩阵的输入宽度仍为 $d$。mHC 论文在单个后处理 kernel 的计数中，把读元素数从 $(3n+1)d$ 减到 $(n+1)d$，写元素数从 $3nd$ 减到 $nd$。收益来自把混合与写回融合，数字覆盖该 kernel 的中间张量。

## 跨层聚合与深度注意力

多流残差在每个位置维护几条当前状态。跨层聚合保存可独立读取的历史输出，让较深的子层可以重用某次浅层计算的结果。候选历史如何选择，决定了需要保存多少张量、每次读取多少向量。

### 从固定累加到内容相关的权重

把过去的输出记作 $v_i$，深度聚合可以依次从固定系数、学得的系数，推进到随当前样本变化的系数。下面的式子概括三种聚合机制。

$$
\underbrace{\sum_i v_i}_{\text{固定累加}}
\;\longrightarrow\;
\underbrace{\sum_i\alpha_{j,i}v_i}_{\text{可学习加权}}
\;\longrightarrow\;
\underbrace{\sum_i\alpha_{j,i}(x)v_i}_{\text{动态选择}}.
$$

**DenseFormer 是标准残差与动态深度聚合之间的桥梁。** DenseFormer [[10]](#ref-10) 在 Block 后对当前及过去的中间表示做 Depth-Weighted Average。不同输出深度有不同的权重行，这些权重由训练得到。同一组权重应用到不同 token。论文图 1(b) 的三角矩阵每行对应一个聚合位置，采用 dilation 后只有间隔选中的历史深度参与计算。

**DeepCrossAttention（DCA）是 AttnRes 的重要同类技术。** DCA [[11]](#ref-11) 把同一个历史输出栈交给三个独立的广义残差网络（GRN-v3），分别构造 token Attention 的 Query、Key 和 Value。每路可按输入调整从不同深度混入多少表示，三路的选择可以不同。论文图 4 还展示了 FFN 怎样读到当前 Attention 输出与相关残差输入。这样，DCA 在 Attention 入口做跨深度混合，Attention 自身仍沿 token 序列运行。

Google Research 的 DCA 技术解读 [[12]](#ref-12) 发布于 **2026 年 11 月 23 日**。DCA 的三个聚合分支分别决定 token Attention 的 Q、K、V 从哪些深度取材。AttnRes 则先用每个子层的 pseudo-query 汇聚出一份子层输入，随后才进入普通 Attention 或 FFN。阅读两种架构时要先认清深度聚合的输出，再区分后续 Attention 的计算轴。

@fig-dca-google 下半部分的 $w_{0,4}$、$w_{1,4}$、$w_{2,4}$、$w_{3,4}$ 都进入第 4 层前的汇合点。上半部分通过固定加法传递累计状态，下半部分把不同深度的候选保留到汇合时再加权。这张图画的是残差路由。DCA 论文图 4 才进一步把这一路由展开到 Q、K、V 的三个分支，不能从技术文章的示意图读出三个分支共用一组权重。

![标准残差与 DCA 的跨深度路由。原图来自 Google Research《Supercharging transformer residual connections》。](images/dca-google-research.png){#fig-dca-google width="100%"}

### AttnRes 如何读回一次历史计算

在 Full Attention Residuals（AttnRes）[[13]](#ref-13) 中，对同一个 token，定义 $v_0$ 为输入 embedding，$v_i$ 为第 $i$ 个已完成子层的输出。第 $j$ 个子层用自己的可学习 pseudo-query $w_j$，对历史值的 RMSNorm 结果计算分数，沿深度轴做 softmax：

$$
k_i=\operatorname{RMSNorm}(v_i),\qquad
\alpha_{j,i}=\frac{\exp(w_j^\top k_i)}
{\sum_{m<j}\exp(w_j^\top k_m)},\qquad
z_j=\sum_{i<j}\alpha_{j,i}v_i.
$$

$w_j$ 在同一子层内共享，$k_i$ 随 token 和输入变化，因此 $\alpha_{j,i}$ 随上下文变化。第 4 个子层若读到分数 $(0,0,\ln 3,0)$，四个历史值的权重是 $(1,1,3,1)/6$。这里的选择发生在同一 token 的过去深度。普通 causal Attention 读取同一逻辑层的过去 token，两者的历史轴不同。

@fig-attnres-paper 左侧只传递累计状态。中间的 Full 把各次子层输出保留为单独的候选，右侧的 Block 把结束的区段汇成块状态。看中间放大的 AttnRes Op，Q 参与计算深度权重，未经归一化的 V 经另一条路径进入加权和。下一张教学图把这个差别缩到 4 个位置，方便逐个核对候选。

![Standard、Full 和 Block Attention Residuals。截图自 Kimi Team 技术报告 Figure 1，保留原分图与图注。](images/attnres-architecture-paper.png){#fig-attnres-paper width="100%"}

@fig-depth-residual 的上、下两行都在计算 $z_4$。Full 保留 $v_1$、$v_2$ 两份张量。若每两个子层为一块，Block AttnRes 用 $v_1+v_2$ 替代这两个独立候选，保留 $v_0$ 和当前块部分和 $v_3$。若比分重新落在 $v_1+v_2$ 上，当前子层能提高这个块的权重，但已经无法单独提高 $v_2$ 的权重。每层的查询仍可改变，摘要则可被多个查询复用。

![第 4 个子层读取的候选。上图保留三个子层输出，下图把前两个合成一个块。](images/depth-attention.png){#fig-depth-residual width="100%"}

跨 Pipeline Stage 时，标准残差只需向下一段交付当前流状态。多流增加每次交付的残差宽度。AttnRes 则要求后续 Stage 能访问它所需的历史或块摘要，训练时还要处理梯度回传。官方 Block 方案利用 pseudo-query 与当前层输出解耦的特点， Batch 计算同一块各子层对已完成块的查询。当前块的部分和仍由前序子层产生，要依序更新。这样可把历史读取复用到同一批查询中。一台设备上的逻辑候选数和多台设备间的实际通信量需要分别建模。

**Depth-Attention** [[14]](#ref-14) 把跨层读取移进 Attention 子层。当前位置的查询先与较浅层同位置的 key 做深度选择，混合它们的 value，随后才做序列 Attention。论文在 1.5B 和 3B 配置中复用标准 KV 缓存槽位，用混合后的 value 替换原 value，持久状态容量与基线相同。跨层读仍会进入执行账本。

## 循环 Transformer 与潜空间推理

**Loop Transformer（循环 Transformer）是本节独立展开的核心架构。** 在共享核心内，一轮输出的隐藏状态会成为下一轮的输入。沿深度重复执行的次数可以改变，独立保存的核心权重仍是同一组。理解这类模型，要一起看循环拓扑（Loop Topology）、潜空间推理（Latent Reasoning）、循环扩展（Loop Scaling）和循环效率（Loop Efficiency）。

### 共享核心怎样展开成更深的网络

Universal Transformer [[15]](#ref-15) 用共享转移反复更新序列上各个位置。每轮内部的 self-attention 沿 token 轴交互，轮次之间沿深度轴依赖。原论文图 1 用两轮展开直接画出了这两条轴。ALBERT [[16]](#ref-16) 展示了在 Encoder 中跨层共享参数的另一种早期用途。它把权重量与架构深度分开，后续循环 LLM 则进一步把轮数当作可以调整的运行预算。

循环核心可以是一层或多层，也可以覆盖整个 Transformer Backbone。Prelude–Core–Coda 的三段式留出独立输入和输出段，让进入核心与离开核心的变换各自有专用权重。@fig-loop-transformer 中，左边使用六组独立层权重。右边把 $W_2,W_3$ 组成的共享核心执行两轮，依次经过 $W_1,W_2,W_3,W_2,W_3,W_4$。两边计算深度都为六层，右边只需四组层权重。Embedding 和 LM Head 在两边单列。

![标准 Transformer 与两轮共享核心。两条路径均从底部的 Embedding 读起。](images/loop-transformer.png){#fig-loop-transformer width="100%"}

**参数容量与计算深度的解耦**在图中有两个可以逐项数出的量：独立权重组数和实际通过计算模块的次数。固定前者可以研究多算一轮的收益与代价，固定后者可以单独比较权重容量。

令 $r$ 为执行轮数，$P$ 为独立参数个数，$L$ 为执行位置数，$C$ 为相同输入尺度下的工作量。在各轮核心成本相同、核心无额外逐轮权重时：

$$
\begin{aligned}
P_{\text{unique}}&=P_{\text{pre}}+P_{\text{core}}+P_{\text{post}},\\
L_{\text{exec}}&=L_{\text{pre}}+rL_{\text{core}}+L_{\text{post}},\\
C_{\text{exec}}&=C_{\text{pre}}+rC_{\text{core}}+C_{\text{post}}.
\end{aligned}
$$

有轮次专属门控、适配器或共享缓存时，相应的独立参数和每轮实际算量要另计。Relaxed Recursive Transformers [[17]](#ref-17) 的逐深度 LoRA 就放松了严格共享，使某些有效权重成为 $W+\Delta W_j$，基础矩阵共享，低秩增量随执行位置变化。循环拓扑本身也影响能学到什么。ICLR 2024 的 Looped Transformers [[18]](#ref-18) 用合成的 in-context learning 任务观察反复迭代能否逼近某些学习算法。

### 潜空间中反复更新什么

令 $c_r$ 表示本轮可用的条件，例如 Prelude 表示或显式轮次信号。用同一共享核心更新 $h^{(r)}$：

$$
h^{(r+1)}=G_\theta(h^{(r)},c_r),\qquad
p(x_{t+1}\mid x_{\le t})=\operatorname{softmax}(\mathrm{LMHead}(\mathrm{Coda}(h_t^{(R)}))).
$$

训练与推理都要规定何时调用输出头、哪些中间轮需要损失，以及轮数如何选取。显式思维链把中间步骤编码成新 token，前缀位置和历史状态随生成增长。潜空间循环可以在同一位置上反复更新隐藏状态，调整计算深度而不改变当步输出的 token 数。**Reasoning with Latent Thoughts** [[19]](#ref-19) 用加法、归纳等任务比较共享与不共享的等执行深度模型。某些合成任务上能逼近等深度独立层模型，实际任务的收益取决于训练和评测条件。

在普通两轮因果实现中，设共享核心内第 $i$ 层每轮保存独立的 $(K_{r,i},V_{r,i})$。Prefill 先为整个输入序列计算第一轮，再用第一轮输出计算第二轮，两轮各自建立自己的前缀 KV。Decode 时，当前 token 先用第一轮对应的历史完成本轮，再带着该轮输出进入第二轮并访问第二轮的历史。虽然两轮用同一个投影矩阵，投影输入 $h^{(r)}$ 不同，所以两份 KV 通常也不同。若旧 token 没有执行更深轮次，调高轮数前必须明确如何取得缺失的历史。

@fig-loop-kv 把两轮的缓存路径分开。左侧 Prefill 从空状态建立两份历史，右侧 Decode 让每轮读取自己的历史并追加当前位置，跨轮则传递本 token 的 hidden state。

![固定双轮的 Prefill 与 Decode。蓝色和绿色标出两个执行位置各自的 KV。](images/loop-kv-timeline.png){#fig-loop-kv width="100%"}

| 阶段 | 第 1 轮 | 第 2 轮 | 结果 |
|---|---|---|---|
| Prefill | 从输入段状态建立首轮全前缀 KV | 从首轮输出建立次轮全前缀 KV | 两轮的历史按执行位置独立保存 |
| 单步 Decode | 读取并更新首轮 KV，生成新的本 token 隐藏状态 | 用首轮输出继续计算，读取并更新次轮 KV | 最后一轮状态进入 Coda，产生下一个 token 的 logits |

### 训练循环、分配深度与扩展规模

**Huginn** [[20]](#ref-20) 把 Prelude、Core、Coda 分成三段。共享核心每轮将前一轮 latent 和 Prelude 表示拼接后投影回 hidden size；这样即使循环状态多次改写，输入条件仍会重新进入核心。训练时抽样执行轮数，反向传播只穿过末段循环，用来控制反向开销。原论文图 2 给出三段拓扑，图 7 显示随着推理轮数增加，不同任务达到收益饱和的速度不同。

@fig-huginn-paper 中，蓝色 Prelude 为输入生成固定条件。绿色 Recurrent Block 是唯一重复执行的区域，蓝色分支每轮向这一区域重新送入输入表示。最后一轮才进入红色 Coda。这样可以沿图分别辨认固定输入条件 $e=P(x)$、从 $\mathcal N(0,\sigma^2 I_{n\cdot h})$ 取得的初始状态 $s_0$，以及逐轮改写的 $s_r=R(s_{r-1},e)$。红色 Coda 只读取最终状态。

![Huginn 的 Prelude、Recurrent Block 和 Coda。Geiping 等，原论文 v2 Figure 2。](images/huginn-architecture-paper.png){#fig-huginn-paper width="100%"}

**Ouro / LoopLM 是循环计算与 Inference-Time Scaling 的重要连接点。** Ouro [[21]](#ref-21) 把循环更新和深度预算学习放进预训练，公开研究涵盖 1.4B 和 2.6B 模型，数据规模达到 7.7T tokens。假设第 $r$ 轮的条件退出概率为 $\lambda_r$，那么在该轮首次退出的概率为 $p_r=\lambda_r\prod_{i<r}(1-\lambda_i)$，最后一轮吸收剩余概率。训练按 $p_r$ 加权各轮的 next-token loss，并用熵项避免预算过早集中在某一个轮数。后续阶段冻结 LLM ，再校准停止门控。推理时可以在累计退出概率达到阈值后停止。这是决定循环轮数的门控。

**增加模型参数和增加循环次数，是否是两种等价的模型扩展方式？** 在等训练算量、等参数或等验证损失下，答案可能呈现不同的曲线。下文用两项研究界定可比较的条件。

**Parcae 与 Iso-Depth Scaling Laws** 从两个方面观察循环扩展。Parcae [[22]](#ref-22) 分析循环残差的动力系统，约束其中线性状态转移的谱范数，并对重新注入的输入做归一化。原论文图 1–3 把谱约束、状态范数与训练曲线对应，结论适用于所研究的模型与训练配置。Iso-Depth Scaling [[23]](#ref-23) 在受控训练设置下比较增加循环和增加独立参数的价值。在论文选取的一组训练预算和验证损失对照中，410M 参数、4 轮的模型约等于 580M 独立层模型的验证损失，训练计算量却接近 1B 独立层模型。循环 Step 、训练数据量和训练计算预算同时影响这条曲线。**循环计算可以降低参数存储成本，但不一定能同比降低计算成本。权重复用也并不意味着一次循环等价于增加一个独立参数层。**

### GLM-5.4 的双轮核心与稀疏状态

**GLM-5.4 是旗舰级 Loop Transformer 的落地案例。** GLM-5.4 [[24]](#ref-24) 是 Z.ai 首个采用 Loop Transformer 的旗舰模型。Z.ai 在 2026 年 11 月 23 日的技术文章中说明了共享核心与缓存的设计。Mistral Cloud [[25]](#ref-25) 在 12 月 2 日宣布上线该模型，循环架构由此进入可对外调用的商业模型。

公开方案在已预训练的底座上继续训练。官方原图 @fig-glm-original 给的是 26 层 Prelude、28 层共享核心和 24 层 Coda。图中的 78 个不同层位置展开后执行 $26+2\times28+24=106$ 层次，逐轮门控的独立参数另计。读图从左下角输入向上到第一轮，再沿中央的 $x_1$ 接到右下第二轮，最后沿右侧向上经 Coda、Final RMSNorm 和 LM Head。

![GLM-5.4 官方架构图。原图来自 Z.ai 技术文章 The Loop Architecture。](images/glm54-official.png){#fig-glm-original width="100%"}

原图把两轮的 Damp Gate 都画成按比例写回。令 $x_{r-1}$ 为本轮输入，$h_r$ 为共享核心的候选输出。图中给出

$$
\begin{aligned}
\beta_r &= \sigma\!\left(\operatorname{Linear}_r(\operatorname{RMSNorm}(x_{r-1}))\right),\\
x_1 &= x_0+\beta_1(h_1-x_0),\\
x_2 &= x_1+\beta_2(h_2-x_1).
\end{aligned}
$$

第一轮的 $\beta_1$ 在 $x_0$ 与 $h_1$ 之间插值，第二轮的 $\beta_2$ 在 $x_1$ 与 $h_2$ 之间插值。较小的门值保留更多本轮输入，门值靠近 1 时几乎写入完整候选。门值可以随 token 改变，两轮固定执行的拓扑不随门值改变。官方文章还报告了 30B 等参数对照与 750B 架构设计，两者应按各自规模和训练设定解读。

@fig-glm-loop 单独抽出两轮的状态路径。原图的绿色线从第一轮缓存送往第二轮，表示首轮保留的 KV latent 与 Top-k 位置，图示 $k=2048$。第二轮自身产生 Q 与 **128-token 滑窗 KV**，其 Attention 对首轮选中的稀疏历史与本轮局部窗口共同做一次 softmax。两个来源可覆盖同一个 token 位置，分别保留两轮的表示。复用索引省去第二轮重算 Indexer，Attention 读取与乘加仍要执行。仿真中的 512 窗口是用于比较的教学参数。

![GLM-5.4 的双轮写回与第二轮的两路 KV。](images/glm-two-pass.png){#fig-glm-loop width="100%"}

以两轮为例，若输出长度由 $N_1$ 变为 $N_2$，端到端工作量还需比较两种生成的 Prefill 开销与实际 Decode  Step 。每步计算更重的循环模型只有在少生成的步骤、状态复用或其他执行收益抵得上额外工作时，才可能降低总成本。这一比较需要同任务质量、同输出长度口径或受控评测。

## 自适应深度与循环加速

循环架构定义了下一轮可以怎样执行，自适应深度决定某个输入是否进入下一轮。路由、跨 token 重叠和状态共享分别改变工作量、关键路径和常驻容量。

### 停止、跳层与递归路由

ACT [[26]](#ref-26) 为每一步生成一个停止量，累加到接近 1 时停下。设停止前各步的量为 $a_i$，第 $n$ 步吸收余量 $1-\sum_{i<n}a_i$，用这些权重汇聚状态。训练损失再加上与执行次数相关的 ponder cost，模型需在改善预测和追加工作之间取舍。Universal Transformer 把这一类停止决策映射到序列位置的深度更新。

**Early Exit** 的另一条路径由 CALM [[27]](#ref-27) 展示。中间层给出 logits 与置信度，达到阈值就提前产出 token，阈值要按序列级效果校准。若历史 token 在浅层退出，后续 token 进入深层时缺少对应的历史表示。CALM 使用浅层退出状态近似更深的隐藏状态，随后用目标层的 K/V 投影生成对应条目。直接复制已投影的浅层 KV 是另一种近似，论文的消融结果明显不同。

**Mixture-of-Depths（MoD）把自适应计算落实到了 token 级。** MoD [[28]](#ref-28) 按层选入固定容量的 token 子集，在这个子集上执行 Attention 和 MLP，其余 token 通过旁路。跳过当前层的 token 仍可能被下层选中。训练时可按一段序列的 top-$k$ 分数选 token；自回归生成无法依赖未来 token 的分数，需用论文提出的适配策略满足因果性。**Mixture-of-Recursions（MoR）** [[29]](#ref-29) 把路由放到共享核心的递归轴上，按 token 选择更深的计算预算。

| 架构 | 路由对象 | 当前计算被跳过后 |
|---|---|---|
| MoE | token 使用哪些专家 | 仍经过本层 Attention、残差及已选专家路径 |
| MoD | token 是否经过当前计算层 | 仍可参加之后的层 |
| MoR | token 执行多少轮共享核心 | 后续轮的可见历史由模型采用的 KV 策略定义 |
| CALM | 当前 token 是否结束其深度计算 | 后续 token 的深层计算需要处理缺失历史 |

@fig-mor-paper 横轴是序列位置，纵轴是层位。深蓝表示该 token 在该层执行，浅蓝表示跳过。底部文本标出被展示的 token，沿同一列即可观察 token 在更深轮是否仍然活跃。

![Mixture-of-Recursions 的逐 token 执行深度。Bae 等，原论文 Figure 1 右侧面板，CC BY 4.0。](images/mor-overview-paper.png){#fig-mor-paper width="100%"}

### 跨轮 KV 共享与错位并行

MoR 论文图 2(c) 对照两种历史布局。若 token A 只执行首轮、token B 继续两轮，逐轮缓存下，B 的第二轮只能读取这一轮已有的因果历史。采用首轮共享的设计时，A 的首轮 KV 仍可用，但其深轮变换并未产生。表 2 分列缓存容量、IO 和 Attention FLOPs。首轮共享可以只存一份历史，后续查询依然可能重复读取它。Looped Prediction Transformer（LPT）[[30]](#ref-30) 进一步在训练中让后续轮同时利用首轮的共享记忆与本轮短窗口，为两路上下文同时可见提供了开放研究对照。

**Parallel Loop Transformer（PLT）** [[31]](#ref-31) 研究的是另一条路径。标准 Loop Transformer 在当前 token 完成首轮前无法执行同一 token 的第二轮。PLT 把跨轮状态向右错位，使一次 Decode 同时计算当前 token 的第一轮、上一个 token 的第二轮，以及更早 token 的第三轮。每个位置仍有因果输入，模型训练时已经采用这种重排定义。

@fig-plt 的每一列是一个 Decode step，循环深度从下往上增加。对角线把上一步存下的 latent 接到下一步。在 step $t+1$，第二行的 $h_t^{(2)}$ 可以使用 step $t$ 已生成的 $h_t^{(1)}$，无需等待同一列第一轮产生 $h_{t+1}^{(1)}$。PLT 还用首轮 KV 与门控滑窗降低重复驻留。论文图 4 并排给了训练和 Decode 时序：训练可并行遍历 token，沿循环轴依序建立输入；生成则把不同 token 的不同轮打包到一次前向。它改变了依赖与数据布局，单个 token 的多轮逻辑工作依然存在。

原论文 @fig-plt-original 还显示了教学图省略的加法。右侧的第一组 Decode 输入共用当前 token $t_3$，分别加上零、已存的 $h_2^1$、已存的 $h_1^2$，同一次核心调用输出 $h_3^1,h_2^2,h_1^3$，其中最深的状态用于预测 $t_4$。左侧训练图沿循环轴仍依序建立状态，虚线框把 Decode 能并行完成的输入和目标对应起来。

![PLT 三轮设定下的训练与推理流水。左为训练图，右为连续两个 Decode step。原图来自 PLT 论文 Figure 4。](images/plt-training-inference-paper.png){#fig-plt-original width="100%"}

![PLT 的 Decode 时序。横轴为生成步，纵轴为循环深度。](images/parallel-loop-decode.png){#fig-plt width="100%"}

## 深度架构的系统开销与仿真

同一次深度改造可能减少权重、增加计算，并让 KV 状态的变化取决于另一套存储策略。以下用 LLMSys V1.2 [[32]](#ref-32) 的冻结配置建立三组对照。LLMSys-50B Dense 有 64 层，每四层为三层 GDN 加一层 Gated GQA。LLMSys-500B-A40B 有 48 层 DSA，每四层执行一次 Indexer 并复用其位置。循环变体按完整四层组绑定权重。N-gram 查表仍在原位置注入一次，其 80B 表项与下表Backbone参数分开。

### 仿真 A：残差历史怎样扩大 Prefill 访存

设 $B$ 为 Batch Size，$T$ 为输入长度，$N$ 为残差更新位置数，$d$ 为 hidden size，$b$ 为每元素字节数。一个完整残差张量为 $Q=BTdb$ 字节。Dense 和 MoE 每层有 Attention、FFN 两个位置，故 $N$ 分别为 128 和 96。首次读 embedding 作为一个候选。第 $j$ 次聚合的 Full AttnRes 有 $j$ 个候选，Block AttnRes 在每块 $k$ 个位置时有

$$
H_j=1+\left\lfloor\frac{j-1}{k}\right\rfloor+
\mathbf 1\!\left[(j-1)\bmod k>0\right].
$$

式中的三项分别为 embedding、已完成块、当前块部分和。逻辑驻留看最大候选数，朴素候选读取按所有位置的 $H_j$ 求和。对多流混合，容量为 $nQ$，朴素读入矩阵 $A_l$ 和混合矩阵 $M_l$ 分别需要 $n$ 和 $n^2$ 次向量读取当量。这是假设逐乘加重新读输入的教学口径，核心写回、系数生成和实际 HBM 流量独立计。若复用同一批已加载流，单次逻辑算子搬运量小于这一直算当量。

| 残差机制 | 逻辑残差驻留量级 | 混合与聚合累计工作量级 |
|---|---:|---:|
| Standard | $O(BTdb)$ | $O(BTNd)$ |
| HC / mHC | $O(BTndb)$ | $O(BTNn^2d)$ |
| Full AttnRes | $O(BTNdb)$ | $O(BTN^2d)$ |
| Block AttnRes | $O(BTdb(N/k+1))$ | $O(BTd(N^2/k+N))$ |

Batch 1、32K、BF16、$n=4,k=8$ 时，Dense 的单流、多流、Full、Block 残差逻辑驻留分别为 **0.375、1.500、48.000、6.375 GiB**。MoE 的前两项相同，后两项为 **36.000、4.875 GiB**。固定统计口径把输入变为 8K，各项缩为原来的四分之一。这里计算的是深度聚合直接保留的状态。训练反向激活、算子工作区、输出张量与流水线复制都没有计入。

Block AttnRes 将逐子层历史压成块摘要，代价是丢掉块内区分。mHC 的读取量与流数及实现复用相关，无需随网络深度保留每一份历史。因此两种机制的访存优化方向不同。mHC 优先减少同一次混合内的重复读取和中间结果，Block AttnRes 优先减少参与查询的历史对象。

### 仿真 B：固定深度和固定权重是两种对照

在线 Decode 取 8K 或 32K 可见位置，活跃序列取 32、128 或 256。冻结模型作参照，变体用完整同构组进行共享。B1 固定逻辑执行深度，将独立权重绑定到同一实例。B2 固定唯一权重，以原基准一半的层组为核心，扫描 1、2、4 轮。两组都保持每轮的层类型和索引分组，暂按每个执行位置拥有自己的历史。设整组参数为 $P_g$，固定部分为 $P_0$，唯一组数为 $G$，执行组数为 $rG$，则独立Backbone参数为 $P_0+GP_g$。历史状态按执行组数计。

| 32K，单序列逻辑状态 | 独立层 / 执行层 | Backbone参数 B | TFLOP / token | 状态 GiB |
|---|---:|---:|---:|---:|
| Dense 基准 | 64 / 64 | 50.417 | 0.1150 | 2.192 |
| Dense B1，两轮 | 32 / 64 | 26.740 | 0.1150 | 2.192 |
| Dense B2，四轮 | 32 / 128 | 26.740 | 0.2268 | 4.384 |
| MoE 基准 | 48 / 48 | 501.385 | 0.0843 | 1.781 |
| MoE B1，两轮 | 24 / 48 | 251.504 | 0.0843 | 1.781 |
| MoE B2，四轮 | 24 / 96 | 251.504 | 0.1670 | 3.563 |

表中 FLOP 以一乘加计 2，包含Backbone与当步输出头的矩阵乘、N-gram 投影、GQA 的主要 Attention 乘加或 DSA 展开口径的稀疏 Attention 乘加，以及 DSA Indexer 的投影和评分。另有 GDN 核心递归、卷积、归一化、Top-k、softmax 等开销未计。MoE 每次执行按每 token 16 个 routed experts 加一个 shared expert 计，实际专家分布、HBM 读取与通信需单独测量。吸收投影的 latent kernel 需按实际张量另算。

**权重共享与计算深度的解耦**在四轮 B1 的 Dense 对照中尤其明显：**16 个独立层、64 层执行深度、25% 的核心层权重**。这里的 25% 以可共享的层组为分母。Embedding、LM Head 和 N-gram 融合投影仍各存一份，完整Backbone从 50.417B 变为 14.902B，约为原来的 29.6%。

再把循环权重和跨轮状态分开改一次。在一个独立的 DSA 教学例子中，令 $S$ 为历史长度、$W$ 为局部窗口，单个共享核心 Attention 位置的逐轮存储有 $rS$ 个 KV 条目。若后续轮保存自己的局部窗口、远端读取首轮历史，则只需 $S+(r-1)\min(S,W)$ 个条目。复用索引时再独立扣除后续轮的 Indexer key 和计算。取 MoE 两轮变体、$S=32768,W=512$，得到每序列 **1.781 GiB → 0.904 GiB** 的状态对照。$W=512$ 是仿真假设。两路位置重叠时保存的是不同轮表示，共享降低驻留量，读共享历史的工作仍然存在。

### 仿真 C：相同平均深度为何产生不同的 Batch 形状

考虑在 Prefill 前已决定轮次预算、并且整条请求在 Decode 沿用该预算的 8 条请求。集中分布采用 $(4,4,4,4,4,4,4,4)$，长尾采用 $(2,2,3,3,4,4,6,8)$。两组平均都是 **4 轮**、有效执行都是 **32 次**。若固定 Batch 形状锁步运行，长尾的最长请求将批次拉到 **8 轮**，一共需要 64 个槽位，32 个槽位无有效更新，槽位利用率为 **50%**。集中批只需 32 个槽位。

长尾组每轮的活跃数为 $8,8,6,4,2,2,1,1$。紧凑执行可让已完成请求退出，但需要在活跃集合变化时重组任务，例中共有四次。实际收益还受较小 batch 下 kernel 形状、状态地址映射与调度开销影响。这里的槽位利用率是执行计数。若改用逐 token 停止，还需指定更深轮次如何访问早退 token 的历史。

在仿真 A 拖动深度游标，可以看到当前子层究竟读到多少个候选。在仿真 B 选择曲线上的轮数，结构图会同步高亮已执行的一轮和可复用的层组。先固定执行深度比较权重容量，再固定唯一权重比较多跑几轮的算量和缓存。[独立打开仿真](images/depth-lab.html)

<iframe id="depth-lab" src="images/depth-lab.html" title="残差与循环深度仿真" width="100%" height="1250" style="display:block;border:0"></iframe>
<script>
(() => {
  const frame = document.getElementById("depth-lab");
  window.addEventListener("message", (event) => {
    if (event.source !== frame.contentWindow || !event.data) return;
    const height = event.data.depthLabHeight;
    if (Number.isFinite(height) && height > 0 && height < 6000) frame.height = String(Math.ceil(height));
  });
})();
</script>

## 总结与思考

**Attention 改变序列维度的信息交互，MoE 改变参数容量的组织方式，而深度连接与循环计算正在改变 Transformer 在网络深度维度上的信息传播和算力分配方式。** 一个 Decoder 的深度由状态读写、参数映射和执行预算共同决定。mHC 在当前状态中保留多条流，用受约束的混合控制传播幅度。AttnRes 让后续子层选择过去的表示，块化把历史保存和候选读回的粒度一起改变。Loop Transformer 让固定权重支持更多执行位置，也让不同轮次的 KV、状态更新和停止条件成为显式的架构决策。64 层 Dense 算例把这些量分开后，可以看到共享权重使独立Backbone参数从 50.417B 降为 26.740B，但相同执行深度下仍需 2.192 GiB 的单序列逻辑状态。若进一步改变缓存布局或循环并行方式，才会改变后两项的系统账本。

## 参考与引用

1. []{#ref-1}**原始论文** [K. He, X. Zhang, S. Ren, and J. Sun. Deep Residual Learning for Image Recognition. *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016.](<https://arxiv.org/abs/1512.03385>)
2. []{#ref-2}**原始论文** [R. Xiong et al. On Layer Normalization in the Transformer Architecture. *Proc. Int. Conf. Machine Learning (ICML)*, PMLR 119, 2020.](<https://proceedings.mlr.press/v119/xiong20b.html>)
3. []{#ref-3}**原始论文** [H. Wang et al. DeepNet: Scaling Transformers to 1,000 Layers. arXiv:2203.00555, 2022.](<https://arxiv.org/html/2203.00555>)
4. []{#ref-4}**原始论文** [K. Wang et al. DepthBench: Measuring How Residual Connections Enable More Computational Depth. arXiv:2609.32534, 2026.](<https://arxiv.org/abs/2609.32534>)
5. []{#ref-5}**原始论文** [D. Zhu et al. Hyper-Connections. *Int. Conf. Learning Representations (ICLR)*, 2025.](<https://arxiv.org/html/2409.19606v3>)
6. []{#ref-6}**原始论文** [Z. Xie et al. mHC: Manifold-Constrained Hyper-Connections. arXiv:2512.24880v2, 2026.](<https://arxiv.org/html/2512.24880v2>)
7. []{#ref-7}**原始论文** [Y. Yang and J. Gao. mHC-lite: You Don’t Need 20 Sinkhorn-Knopp Iterations. arXiv:2601.05732, 2026.](<https://arxiv.org/html/2601.05732>)
8. []{#ref-8}**原始论文** [W. Zhou, Y. Gu, G. Iacovides, and D. Mandic. KromHC: Manifold-Constrained Hyper-Connections with Kronecker-Product Residual Matrices. *Proc. Int. Conf. Machine Learning (ICML)*, PMLR 306, pp. 164897–164910, 2026.](<https://proceedings.mlr.press/v306/zhou26k.html>)
9. []{#ref-9}**技术报告** [DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. Technical report, arXiv:2606.19348, 2026.](<https://arxiv.org/html/2606.19348>) · [V4-Flash 推理源码](<https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py>)
10. []{#ref-10}**原始论文** [M. Pagliardini et al. DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging. *Advances in Neural Information Processing Systems*, vol. 37, 2024.](<https://arxiv.org/html/2402.02622>)
11. []{#ref-11}**原始论文** [M. Heddes et al. DeepCrossAttention: Supercharging Transformer Residual Connections. *Proc. Int. Conf. Machine Learning (ICML)*, PMLR 267, pp. 22881–22903, 2025.](<https://proceedings.mlr.press/v267/heddes25a.html>)
12. []{#ref-12}**技术文章** [K. Axiotis and T. Fu. Supercharging transformer residual connections. Google Research, Nov. 23, 2026.](<https://research.google/blog/supercharging-transformer-residual-connections/>)
13. []{#ref-13}**技术报告** [Kimi Team. Attention Residuals. Technical report, arXiv:2603.15031, 2026.](<https://arxiv.org/pdf/2603.15031>) · [作者公开版 PDF](<https://yzhang.site/assets/pubs/techreport/2026/attnres.pdf>) · [参考伪代码](<https://github.com/MoonshotAI/Attention-Residuals>)
14. []{#ref-14}**原始论文** [B. Zeng et al. Depth-Attention: Cross-Layer Value Mixing for Language Models. *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, pp. 47493–47514, 2026.](<https://aclanthology.org/2026.emnlp-main.2085/>)
15. []{#ref-15}**原始论文** [M. Dehghani et al. Universal Transformers. *Int. Conf. Learning Representations (ICLR)*, 2019.](<https://arxiv.org/html/1807.03819>)
16. []{#ref-16}**原始论文** [Z. Lan et al. ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. *Int. Conf. Learning Representations (ICLR)*, 2020.](<https://arxiv.org/abs/1909.11942>)
17. []{#ref-17}**原始论文** [S. Bae et al. Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA. arXiv:2410.20672, 2024.](<https://arxiv.org/abs/2410.20672>)
18. []{#ref-18}**原始论文** [L. Yang, K. Lee, R. Nowak, and D. Papailiopoulos. Looped Transformers Are Better at Learning Learning Algorithms. *Int. Conf. Learning Representations (ICLR)*, 2024.](<https://proceedings.iclr.cc/paper_files/paper/2024/hash/b8402301e7f06bdc97a31bfaa653dc32-Abstract-Conference.html>)
19. []{#ref-19}**原始论文** [N. Saunshi et al. Reasoning with Latent Thoughts: On the Power of Looped Transformers. *Int. Conf. Learning Representations (ICLR)*, 2025.](<https://proceedings.iclr.cc/paper_files/paper/2025/hash/2676109d49d1eb26d6bc584a8f556305-Abstract-Conference.html>)
20. []{#ref-20}**原始论文** [J. Geiping et al. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. arXiv:2502.05171v2, 2025.](<https://arxiv.org/abs/2502.05171v2>) · [Huginn-0125](<https://huggingface.co/tomg-group-umd/huginn-0125>)
21. []{#ref-21}**原始论文** [R.-J. Zhu et al. Scaling Latent Reasoning via Looped Language Models. arXiv:2510.25741v4, 2025.](<https://arxiv.org/html/2510.25741v4>) · [Ouro 技术导读](<https://ouro-llm.github.io/>)
22. []{#ref-22}**原始论文** [H. Prairie, Z. Novack, T. Berg-Kirkpatrick, and D. Y. Fu. Parcae: Scaling Laws for Stable Looped Language Models. arXiv:2604.12946, 2026.](<https://arxiv.org/html/2604.12946>)
23. []{#ref-23}**原始论文** [K. Schwethelm, D. Rueckert, and G. Kaissis. How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models. arXiv:2604.21106, 2026.](<https://arxiv.org/abs/2604.21106>)
24. []{#ref-24}**技术文章** [Z.ai. GLM-5.4: Toward Generalized Coding with Our First Loop Transformer. Technical article, Nov. 23, 2026.](<https://z.ai/blog/glm-5.4>)
25. []{#ref-25}**产品公告** [Mistral AI. GLM 5.4 is now available on Mistral Cloud. Product announcement, Dec. 2, 2026.](<https://mistral.ai/news/glm-5-4/>)
26. []{#ref-26}**原始论文** [A. Graves. Adaptive Computation Time for Recurrent Neural Networks. arXiv:1603.08983, 2016.](<https://arxiv.org/pdf/1603.08983>)
27. []{#ref-27}**原始论文** [T. Schuster et al. Confident Adaptive Language Modeling. *Advances in Neural Information Processing Systems*, vol. 35, 2022.](<https://arxiv.org/pdf/2207.07061>)
28. []{#ref-28}**原始论文** [D. Raposo et al. Mixture-of-Depths: Dynamically allocating compute in transformer-based language models. arXiv:2404.02258, 2024.](<https://arxiv.org/html/2404.02258>)
29. []{#ref-29}**原始论文** [S. Bae et al. Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation. *Advances in Neural Information Processing Systems*, vol. 38, 2025.](<https://arxiv.org/html/2507.10524v3>)
30. []{#ref-30}**原始论文** [G. Monea et al. The Surprising Effectiveness of Shared Memory in Looped Transformers. arXiv:2610.02383, 2026.](<https://arxiv.org/abs/2610.02383>)
31. []{#ref-31}**原始论文** [B. Wu et al. Parallel Loop Transformer for Efficient Test-Time Computation Scaling. arXiv:2510.24824, 2025.](<https://arxiv.org/html/2510.24824>)
32. []{#ref-32}**项目规范** [LLMSys. 参考模型与计算规范 V1.2. Book specification, v1.2.](<../../../model-spec.md>)
