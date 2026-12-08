<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.1 Transformer 基本原理 (DONE)

## 目录大纲

**大纲范围**　覆盖 Transformer 的序列混合、特征变换、残差流、数值稳定性及前向计算成本。

**贯穿模型写作切入点**　以四 token 前向为微观例子，再用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 对照整模型 Prefill、Decode、计算和状态容量。

**REFERENCE · Gate 1 已确认，Gate 2 待作者确认。** 依据根目录 [outline.md](../../../outline.md)、[model-spec.md](../../../model-spec.md) V1.2 与两份作者评审意见。本文承担第 2 章的共同架构语言和系统成本基线。

### Transformer 架构

**核心命题与开篇问题。** 给定一段序列，怎样让 token 交换信息、把交换结果转化为新的特征，并沿网络深度反复更新表示？用三个计算维度回答。Token Mixing 决定每个位置能从哪些位置接收什么信息。Channel Mixing 对每个位置独立做非线性特征变换。Residual Stream 让两个子层依次读取并更新同一表示，使每一层可以在已有表示上增量计算。三者是功能分工，Attention 内部的投影也会变换特征，FFN 的输入则已包含跨位置上下文。

先沿序列、特征、网络深度辨认 Attention、FFN 和残差更新。图中的并行指给定输入时同一层的多个位置，逐层计算和自回归生成仍有顺序依赖。

![Transformer 的三个计算维度。作者提供图 1。](images/author-transformer-three-axes.png){#fig-transformer-three-axes}

先用 RNN 的逐位置依赖说明 Self-Attention 的设计动机。已知输入的各个 query 可以并行计算，单层内允许相互访问的位置可以直接交换信息，代价是全可见或因果 Attention 的有效配对数随序列长度二次增长。自回归生成仍受输出之间的因果依赖约束。

以现代 Pre-Norm Decoder-only 为主模型。先用一张图贯通从 token ID 到 logits 的完整路径，标出两个子层读取与写回残差流的位置。令 $B$ 为序列数，$S$ 为等长输入的 token 数，$d$ 为残差宽度，$L$ 为层数，$V$ 为词表大小。$I\in[0,V)^{B\times S}$ 为整数 token ID，$E\in\mathbb R^{V\times d}$ 为输入表，$M$ 为因果掩码，$\Pi$ 表示位置机制的接口。教学表达把 $\Pi$ 放在 Attention 子层，具体位置机制交给 2.2。

$$
\begin{aligned}
X_0 &= \operatorname{Embedding}(I;E),\\
U_\ell &= X_\ell+\operatorname{Attn}_\ell(\operatorname{Norm}_{\ell,1}(X_\ell);M,\Pi),\\
X_{\ell+1} &= U_\ell+\operatorname{FFN}_\ell(\operatorname{Norm}_{\ell,2}(U_\ell)),\quad 0\le\ell<L,\\
Z &= \operatorname{Norm}_{\mathrm{final}}(X_L)W_{\mathrm{LM}}.
\end{aligned}
$$

$X_\ell,U_\ell\in\mathbb R^{B\times S\times d}$，$W_{\mathrm{LM}}\in\mathbb R^{d\times V}$。对全序列投影时 $Z\in\mathbb R^{B\times S\times V}$。用原始 Encoder–Decoder 作架构起源与对照。Encoder 的 self-attention 读取双向上下文，原始 Decoder 先做因果 self-attention，再以目标端提供 Q、源端提供 K/V 的 cross-attention 读取源序列，分数形状为 $[B,h,S_{\mathrm{tgt}},S_{\mathrm{src}}]$。由此定位 Encoder-only 与 Decoder-only 的连接差异。

看完现代残差流后，沿原图 Encoder 输出到 Decoder 中间 Attention 的连线，定位双向、因果及交叉 Attention。图中的 Add & Norm 属于原始 Post-Norm 拓扑。

![原始 Encoder–Decoder。Vaswani 等，图 1。](images/vaswani-transformer-fig1.png){#fig-transformer-original}

| 后续章节 | 从本节带走的问题 |
| --- | --- |
| 2.2 Tokenization 与位置编码 (DONE) | 什么进入 $I$，位置机制怎样为表示或匹配提供顺序信息？ |
| 2.3 序列建模与生成范式 | $Z$ 的哪些位置接受监督，预测与生成过程依赖哪些输出？ |
| 2.4 Attention 架构演进 | GQA、MLA 和 DSA 如何改变 Token Mixing 的历史表示、可见范围和数据访问？ |
| 2.5 Linear Attention 与混合架构 | 线性注意力与 GDN 如何改变 Token Mixing 的状态表示及执行路径？ |
| 2.6 MoE 专家与稀疏激活 | 如何让 Channel Mixing 的总参数容量与每 token 活跃计算采用不同规模？ |
| 2.7 残差连接与循环计算 | mHC、Gated Residual 和循环计算如何改变 Residual Stream 的读取、写回或深度复用？ |

后续每个机制按问题、设计动机、数学表达、张量计算、收益与局限推进。2.4–2.7 的机制在本节用于定位演进方向和负载分项。

### 多头注意力机制

**Token Mixing。** 以单序列、单层归一化输入 $H=\operatorname{Norm}_{\ell,1}(X_\ell)$ 为起点，先写 $Y=AH$，让 $A$ 表示各 query 对 key 的聚合权重。用 $\operatorname{softmax}_{\mathrm{key}}(HH^\top)$ 构造内容相关的权重，再拆解共享同一特征空间带来的限制。独立的 $W_Q,W_K$ 允许学习不同的查询、匹配角色，$W_V$ 使传递内容拥有独立的投影。该顺序用于构造机制。

$$
Q=HW_Q,\quad K=HW_K,\quad \mathcal V=HW_V,\qquad
A=\operatorname{softmax}_{\mathrm{key}}(QK^\top/\sqrt a+M),\qquad
Y=\operatorname{Concat}_{j=1}^{h}(A_j\mathcal V_j)W_O.
$$

$h$ 为 query head 数，$a$ 为标准 MHA 同宽 Q/K/V 的每头宽度，公式中 $QK^\top$ 按 head 计算。沿 $[B,S,d]\to[B,h,S,a]\to[B,h,S,S]\to[B,S,ha]\to[B,S,d]$ 追踪形状。用近零均值、方差有限且分量对近似独立的假设，解释未缩放点积的方差随 $a$ 增长。因果掩码在 softmax 前限制可见范围。用四 token 的第 3 行手算一个 head，再展示第二个 head 可以学到另一组权重，最后由 $W_O$ 融合各头并写回残差宽度。多头允许并行的匹配模式，具体增加多少参数取决于聚合头宽 $ha$。本节在完成前向追踪后提出长序列配对与历史状态的成本问题。

先看原图左侧 $QK^\top$、缩放、掩码与 softmax 的顺序，再看右侧的多组投影、拼头和输出投影。附件建议的教学推导从 $Y=AH$ 开始，以 $A=\operatorname{softmax}(HH^\top)$ 体现内容相关的动态混合，再将匹配特征和传递内容交给独立投影。$HH^\top$ 的原始相似度对称，逐行 softmax 后的矩阵一般可不对称。

![缩放点积注意力与多头注意力。Vaswani 等，图 2。](images/vaswani-attention-fig2.png){#fig-transformer-attention-original}

### 前馈网络与特征变换

沿用附件原句。“Attention 解决 Token 之间的信息交互，FFN 则对交互后的特征进行非线性变换。”纵向箭头表示沿序列轴聚合，可见方向由 mask 决定。横向箭头表示各行独立、共享参数的特征变换。

![同一张量上的 Token Mixing 和 Channel Mixing。作者提供图 2。](images/author-token-channel-mixing.png){#fig-transformer-mixing}

**Channel Mixing。** 用已更新的 $U_\ell$ 说明 token 已经获得上下文，接下来需要把这些信息转成位置内的新特征。令 $H=\operatorname{Norm}_{\ell,2}(U_\ell)$，$f$ 为 FFN 中间宽度。普通 FFN 的 $(\phi(HW_1))W_2$ 先建立 $f$ 维中间特征，再以非线性组合回 $d$ 维。去掉非线性时两次线性变换可合并，引出扩宽与非线性共同提供的表达空间。ReLU 与 GELU 仅作为普通 FFN 的激活例子。

SwiGLU 用 $(\operatorname{SiLU}(HW_g)\odot HW_u)W_d$ 引入输入相关的逐通道门控，一支产生门控因子，另一支提供待调制的特征。追踪 $[B,S,f]$ 的两路输入和乘积，再回到 $[B,S,d]$。同中间宽度时，三次投影比两次投影多一组权重与矩阵乘。无 bias、等投影参数预算时，普通 FFN 宽度 $f_{\rm plain}$ 与 SwiGLU 宽度满足 $f_{\rm swiglu}=2f_{\rm plain}/3$，实现对齐及门控逐元素成本单独计。逐位置并行与较大的 FFN 参数容量引出 2.6 的专家化接口。

### 残差流与数值稳定性

**Residual Stream 与隐藏状态尺度。** 从完全替换表示的风险引出 $x+F(x)$ 的增量更新。对单个子层，对照 Post-Norm 的 $\operatorname{Norm}(x+F(x))$ 与 Pre-Norm 的 $x+F(\operatorname{Norm}(x))$。在 Pre-Norm 局部雅可比中写出 $\mathrm{Id}+J_F J_{\mathrm{Norm}}$，解释恒等梯度路径与子层梯度的共同作用。说明归一化位置改变初始化时的尺度与梯度传播条件，深层稳定性仍受初始化和训练设定影响。沿单 token 的最后一维比较 LayerNorm 的去均值与方差缩放、RMSNorm 的均方根缩放，说明 $\epsilon$、增益和归一化轴。

对照两侧主路径中的加法点和 LayerNorm 位置，观察恒等路径经由哪里。原图用 LayerNorm，本节教学算例的 Pre-Norm 用 RMSNorm。

![Post-LN 与 Pre-LN。Xiong 等，图 1，研究审阅用。](images/xiong-prenorm-fig1.png){#fig-transformer-prenorm}

**Attention 的前向尺度。** 回看缩放点积和 stable softmax。对有限可见分数减去最大值控制指数上溢，分数差与概率分布在实数算术下保持一致。复用四 token 中同一行的有限分数，正比例缩放后比较最大权重与熵，展示过度集中与数值上溢的区别。残差流的隐藏状态归一化后，投影仍可改变 Q/K 的范数。原始 QK-Norm 对每个 head 的 Q/K 做 L2 归一化，配可学习尺度 $\alpha$，归一化点积绝对值至多 1，缩放后至多 $|\alpha|$。现代 RMSNorm 变体的界还取决于逐通道增益与实际额外缩放。

**训练更新尺度。** 以异常逐头最大 logit 为反馈引出 QK-Clip。当前训练步前向记录 $m_j$，反向及优化器更新后，对超过正阈值 $\tau$ 的 head 用 $\gamma_j=\tau/m_j$，分别将无 bias 的 $W_Q^{(j)},W_K^{(j)}$ 乘 $\sqrt{\gamma_j}$。对固定输入和同一对待缩放权重，两路缩放使点积乘 $\gamma_j$。观测值来自更新前的当前 batch，缩放作用于更新后的参数，后续 batch 的 logits 仍由输入与权重共同决定。Kimi K2 的 MLA 例子仅说明共享旋转 Key 保持原状，按 head 调整非共享分支。按控制对象和阶段归纳残差拓扑、隐藏尺度、Q/K 尺度、指数运算与优化器更新。[原始 QK-Norm](https://arxiv.org/abs/2010.04245) · [Kimi K2 §2.1](https://arxiv.org/html/2507.20534#S2.SS1)

先看两幅曲线各自的训练 Step 与纵轴。左图是中等规模 Muon 实验，右图是 Kimi K2 的 MuonClip 训练记录，用于解释监控逐头最大 logit 的动机。

![Muon 与 MuonClip 条件下的最大 Attention logit。Kimi K2 技术报告图 2，研究审阅用。](images/kimi-qk-clip-fig2.png){#fig-transformer-qk-clip}

### Transformer 计算模型

**微观完整 Forward。** 复用 $B=1,S=4,d=4,h=2,a=2,f=8,V=8,L=1$，固定 token ID、独立 Embedding/LM Head、全部矩阵权重和 RMSNorm 参数。教学版采用因果掩码，位置算子取恒等以隔离基本计算链。从 Embedding、两次归一化与残差更新到 Final Norm 和全序列 logits，保留四个位置的中间张量，正文手算第 3 个位置的关键步骤。后续以可执行代码复核四行各自的可见条目数 $1,2,3,4$、整块 Forward 与缓存逐位置 Forward 的 logits 一致性，以及改变第 4 个 token 时前三行保持一致。

**统一基线。** 忽略 bias，标准 MHA 的 Q/K/V 各有 $dha$ 个权重，输出投影有 $had$ 个，共 $4dha$，当 $ha=d$ 时为 $4d^2$。SwiGLU 权重 $3df$，独立 Embedding/LM Head 各有 $Vd$，绑定时共享一份权重。Embedding 是按 ID 查行，LM Head 对选定位置执行词表投影。设 Decode 的 $t$ 为单序列可见长度，含当前 token，$n_Z$ 为整个 batch 实际投影的 logits 位置数。每个 MAC 计 2 FLOPs。

| 理论有效矩阵 FLOPs | 因果 Prefill | 单步 Decode |
| --- | ---: | ---: |
| 标准 MHA 投影 | $8BSdha$ | $8Bdha$ |
| Attention 核心，配对数乘 $4ha$ | $2BhaS(S+1)$ | $4Bhat$ |
| SwiGLU 三次投影 | $6BSdf$ | $6Bdf$ |
| LM Head | $2n_ZdV$ | $2BdV$ |

全位置训练前向在投影全部位置时取 $n_Z=BS$，普通 Prefill 仅投影各序列末位置时取 $n_Z=B$，需要 Prompt Logprobs 时按实际位置数计。表内 Attention 核心仅计 $QK^\top$ 与 $AV$。归一化、softmax、门控、残差与后续模型的路由操作单列。数学窗口定义有效配对，实际执行还取决于 padding、分块实现和掩码区域是否参与硬件计算。

| 系统成本维度 | 核算问题与基础例子 |
| --- | --- |
| 参数容量 | 按独立权重元素数和精度计量。BF16 标准 MHA 权重为 $8dha$ bytes，SwiGLU 为 $6df$ bytes。完整、实际激活和实际参与乘法的权重采用各自口径。 |
| 计算量 | 报告理论有效 FLOPs、计数范围与每步或每 token 的分母。实际执行 FLOPs 由执行路径与实现确定。 |
| 持久状态 | 统计跨 Decode 步保留的张量。例如 MHA 的 BF16 KV Cache 为 $4Btha$ bytes。容量单列分配、对齐、分页和并行副本等部署开销。 |
| 临时状态 | 按形状、精度与生命周期分别计量。例如显式 BF16 Attention Score 为 $2BhS^2$ bytes，SwiGLU 单路中间张量为 $2BSf$ bytes。是否物化及峰值 Workspace 取决于实现。 |
| 数据移动 | 写清权重、激活、KV 的读写对象与存储层。有效张量字节可作理想核算，物理读写字节还依赖复用、分块、缓存和布局。实际时延需要执行或测量依据。 |

**Decode 权重复用。** 对 $[B,d][d,f]$ 的一组 BF16 权重投影，$F=2Bdf$。若从指定存储层每步读取一次权重并由 $B$ 个 token 复用，$M_W=2df$ bytes，故权重口径 $AI_W=F/M_W=B$ FLOPs/byte，均摊权重字节为 $2df/B$。SwiGLU 三个矩阵使用同一假设时分子分母同乘 3。实际算术强度需计入该存储层的激活、KV 与其他物理流量。历史状态仍需按序列访问，MoE 中单专家的输入行数使用实际路由到该专家的 $T_e$。

### LLMSys 模型负载分析

**中观单层控制变量。** 使用 LLMSys-50B Dense 的一个 Gated GQA block，固定 $d=6144,f=30720,h=32,a=256$ 与 4 个 KV heads。此处 $ha=8192$，投影参数使用冻结 Gated GQA 口径，单层 Attention 参数含输出门控和 Q/K RMSNorm 共 163,578,368。对比仅取有效 Attention 核心矩阵乘与 SwiGLU 三次投影。

$$
C_{\mathrm{attn}}=2BhaS(S+1),\qquad C_{\mathrm{ffn}}=6BSdf,\qquad
\frac{C_{\mathrm{attn}}}{C_{\mathrm{ffn}}}=\frac{S+1}{69120},\qquad S^*=69119.
$$

Prefill 扫 $S$，绘制两项 FLOPs 及其占比。$S=8192,32768,131072$ 时，Attention 核心占这两项总量约 10.6%、32.2%、65.5%。Decode 分别固定 $t$ 扫 $B$、固定 $B$ 扫 $t$，用 $4Bhat$ 与 $6Bdf$ 显示每步和每输出 token 的变化。例 $B=32,t=32768$ 时两项合计 70.60 GFLOPs/步、2.21 GFLOPs/token，理想 FFN 权重口径 $AI_W=32$ FLOPs/byte。交叉点和占比仅适用于指定单层及这两项矩阵运算。

先看对数横轴，再用 65,536 tokens 的读数复算占比。虚线标记 69,119 tokens 的理论交叉点，实线和圆点对应截图选中的 65,536 tokens。横轴右端是数学外推。

![单层因果 Attention 核心与 SwiGLU 的理论计算占比。作者提供图 3，静态截图，B=1。](images/author-prefill-crossover.png){#fig-transformer-prefill-crossover}

切换到每条序列每步只处理一个新位置的 Decode。固定 $t$ 扫 $B$ 时，总 FLOPs 与独立状态容量上升，每 token 理论矩阵运算量相同。图中的 32 FLOPs/byte 只计每步一次 BF16 FFN 权重读取。

![单层 Decode 两项计算与权重复用。作者提供图 4，静态截图。](images/author-decode-batch.png){#fig-transformer-decode-batch}

**宏观整模型业务负载。** 对 LLMSys-50B Dense 和 LLMSys-500B-A40B 各自按 V1.2 分项累计。Dense 计 64 层中 48 个 GDN、16 个 Gated GQA 及各层 SwiGLU。MoE 计 48 个 DSA、12 个执行独立 Indexer 的层，每层 16 个 routed experts 与 1 个 shared expert 的活跃计算。两模型另列词表投影、输入查表与 N-gram 表及融合投影，N-gram 融合投影为 $2\cdot2048\cdot6144$ FLOPs/token。用同一套符号区分如下两种业务场景。

| 场景 | 变量与控制 | 验证判断 |
| --- | --- | --- |
| 长文档 Prefill | 取 $B=1$，两模型共同扫描 $S=8192,32768,131072$，末位置词表投影。 | 用各层投影、Attention 或递推、Indexer、FFN 的分项曲线解释增长来源。DSA 主 Attention 每个 query 的有效条目为 $\min(t,2048)$，Indexer 评分仍随可见长度 $t$ 增长，Prefill 按各 query 累加。GDN 的持久状态与 chunk Workspace 分列。 |
| 云端并发 Decode | $B=32,128,256$，$t=8192,32768$，等长独立序列，每步每序列输出 1 token。 | 固定 $t$ 增大 $B$ 时，观察每步计算、逻辑状态和 GEMM token 维的变化。固定 $B$ 增大 $t$ 时，观察历史读取范围与状态增长。Dense 区分 GQA KV、GDN 递推和卷积状态，MoE 区分主 latent KV 与独立 Indexer 缓存。整模型不设硬件或吞吐假定。 |

**Gate 1 校验与待核实项。** 按冻结规范复算，Dense Backbone为 50,416,609,280 参数，MoE Backbone为 501,384,950,784，实际激活Backbone为 39,340,422,144，各模型另有 80,000,000,000 个 N-gram 表参数。仅计 FFN 矩阵乘，Dense 与 MoE 分别为 72.48 和 65.46 GFLOPs/token。单序列可见长度 32768 时，Dense 逻辑状态为 2.191895 GiB，MoE 为 1.78125 GiB。Dense 按 BF16 KV、FP32 递推和 BF16 四位置卷积状态计，MoE 按 BF16 主 KV 与 12 个 Indexer 缓存计。四 token 代用权重已做公式级前向核对。取 token ID $[0,2,4,6]$、单位 RMSNorm 增益和 $\epsilon=10^{-5}$，各矩阵采用 $W_{ij}=\sin((i+1)(j+2)+o)/2$（零基索引），按 Embedding、Q、K、V、输出、gate、up、down、词表顺序令 $o=0,\ldots,8$。纯 Python 验证四行各有 8 个 logits， Batch 按行计算与逐位置复用前缀一致，将末 token 改为 7 只影响第 4 行。本次是共享同一算子路径的公式校验。正文可执行示例与完整场景仿真留待后续。待核实 GDN Prefill 的 chunk 算法及 Workspace、DSA 展开计算与吸收式内核的投影执行口径、临时张量物化与物理流量。公式仿真只采用已明确的计算表示与逻辑容量。

### 总结与思考

回到序列、特征、深度的三项设计问题。以完整前向说明三者如何协作，用单层交叉点与 Decode  Batch 复用解释为什么处理位置数、可见配对数和存储层读写会给出不同的成本判断，再承接 2.2–2.7 的改动位置与代价。

## REFERENCE 资料与阅读定位

- **原始论文** [原始 QK-Norm](<https://arxiv.org/abs/2010.04245>) — · Kimi K2 §2.1。

- **原始论文** [Kimi K2，v2 §2.1](<https://arxiv.org/html/2507.20534v2#S2.SS1>) — 核对前向逐头最大 logit、优化器更新、阈值触发缩放的顺序。图 2 核对曲线条件，Algorithm 1 查非共享内容分量及旋转分量的缩放。正文沿用附件的普通 MHA 推导，MLA 仅说明共享旋转 Key 的处理。

- **原始论文** [Vaswani 等，Attention Is All You Need（NeurIPS 2017）](<https://arxiv.org/pdf/1706.03762#page=3>) — §3.1–3.3、图 1–2 和式 (1)，对照残差归一化、缩放点积、多头拼接与逐位置 FFN。

- **大学教材** [Jurafsky、Martin，Speech and Language Processing，第 7 章 Transformers and Pretraining](<https://web.stanford.edu/~jurafsky/slp3/7.pdf>) — 从 §7.1 的 self-attention 单位置示意读到矩阵形式及 Transformer block。定位自注意力、残差块和跨位置并行计算相关小节，将单行 query 的推导过渡到整张量形状。

- **技术教程** [The Annotated Transformer](<https://nlp.seas.harvard.edu/annotated-transformer/>) — （2022 版）。在 Model Architecture 逐行核对 DecoderLayer 的源端 K/V、subsequent_mask 与 MultiHeadedAttention.forward 的拆头、广播与拼头。教程的 SublayerConnection 为代码简洁把 norm 前移，原论文的位置以原图为准。

- **官方文档** [PyTorch 2.15 · scaled_dot_product_attention](<https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html>) — 核对 bool mask 的 True 代表可参与、默认缩放和 dropout 显式参数。非方形 Q×K 的 is_causal 使用左上对齐。微观的缓存逐位置验证应传入绝对位置掩码，或仅传入当前与过去的可见前缀。

- **原始论文** [GLU Variants Improve Transformer](<https://arxiv.org/pdf/2002.05202>) — （v1），§1–2 比较普通 FFN 与 GLU，§3 核对中间维度调整。采用 $\operatorname{SiLU}(x)=x\sigma(x)$。等预算比较依据 $2df_{\rm plain}=3df_{\rm swiglu}$，质量结果限于论文设置。

- **原始论文** [On Layer Normalization in the Transformer Architecture](<https://proceedings.mlr.press/v119/xiong20b.html>) — （ICML 2020）。图 1、表 1 与 §3 比较 norm 位置、残差相加和末端 norm，§4 的梯度结论有初始化假设。Zhang、Sennrich，Root Mean Square Layer Normalization，§3–4 式 (2)–(4) 对照均值、方差、均方根和增益。实现采用 $\sqrt{\operatorname{mean}(x^2)+\epsilon}$。

- **原始论文** [Root Mean Square Layer Normalization](<https://arxiv.org/html/1910.07467>) — ，§3–4 式 (2)–(4) 对照均值、方差、均方根和增益。实现采用 $\sqrt{\operatorname{mean}(x^2)+\epsilon}$。

- **原始论文** [Query-Key Normalization for Transformers](<https://aclanthology.org/2020.findings-emnlp.379/>) — （EMNLP 2020 Findings）。读逐头 L2 归一化和可学习尺度替代固定缩放。对逐通道增益 $g_q,g_k$ 的 RMSNorm 变体，若正 $\epsilon$ 且分数额外乘正标量 $c$，则 $|c\,q'k'^\top|\le c\,a\|g_q\|_\infty\|g_k\|_\infty$，其中 $q',k'$ 已含增益。后续保 L2 范数的变换保留此界。

- **原始论文** [Qwen3 Technical Report §2](<https://arxiv.org/html/2505.09388#S2>) — 与 Hugging Face Transformers v4.51.3 · modeling_qwen3.py。静态核对 DecoderLayer 两次 pre-norm 和残差、MLP 的 gate/up/down、Attention 的逐头 RMSNorm → RoPE → KV 更新 → attention backend → 输出投影。以具体版本说明现代 QK-Norm 的归一化轴和位置。

- **开源源码** [Hugging Face Transformers v4.51.3 · modeling_qwen3.py](<https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py>) — 静态核对 DecoderLayer 两次 pre-norm 和残差、MLP 的 gate/up/down、Attention 的逐头 RMSNorm → RoPE → KV 更新 → attention backend → 输出投影。以具体版本说明现代 QK-Norm 的归一化轴和位置。

- **原始论文** [FlashAttention](<https://arxiv.org/html/2205.14135>) — ，§2.2、§3.1–3.2。以分数和概率矩阵的物化路径及分块读写核对逻辑形状、峰值 Workspace 和 HBM 流量三种口径。内核实现归 14.6。

- **原始论文** [Qwen3.8-Next §2.1.1](<https://arxiv.org/html/2608.30320>) — ，式 (1)–(4)、图 2 和 kernel efficiency 段。直接递推的 $\tilde S^\top k$ 与 $S^\top q$ 各为一次状态矩阵向量乘，两项合计 $4\cdot64\cdot128^2$ FLOPs/token/层。外积写入、门控、卷积及投影单列。该式只适用直接递推的两项矩阵向量乘，chunk Prefill 算子及 Workspace 待按具体实现核实。

- **原始论文** [DeepSeek-V3.2 §2.1 与附录 A](<https://arxiv.org/html/2512.02556>) — 式 (1)–(2) 区分 Indexer 评分和主 Attention 的 top-k 可见条目。附录 A 比较展开与吸收式计算路径。冻结口径展开核心为 $2h(n+p+v)\min(t,2048)$ FLOPs/query/层，逐个独立 Indexer 为 $2\cdot32\cdot128\cdot t$ FLOPs/query，另计投影、筛选和 softmax。12 个 Indexer 与缓存宽度来自书内 V1.2。

- **技术资料** [CC BY-NC-ND 4.0](<https://creativecommons.org/licenses/by-nc-nd/4.0/>) — 后两张用于研究审阅。公开用途超出已确认范围时，可按技术事实另绘归一化路径，Kimi 曲线可链接原图并解释观察结果。

- **官方文档** [PyTorch 2.9，scaled_dot_product_attention](<https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html>) — 函数签名、等价 Python 表达、注意事项和参数表。定位等价实现和参数说明，核对缩放、布尔 mask 语义、dropout 与 GQA 的适用条件。

- **内部资料** [outline.md](../../../outline.md) — 、model-spec.md V1.2 与两份作者评审意见。本文承担第 2 章的共同架构语言和系统成本基线。

- **内部资料** [LLMSys 参考模型与计算规范 V1.2](../../../model-spec.md) — §§2–5。用统一 batch、可见长度、精度与层布局复算参数、两项核心运算和逻辑容量。实际 kernel 执行 FLOPs、峰值内存及物理流量按部署验证。图 3 的 $S=65536,B=1$ 对应 70.37、74.22 TFLOPs。图 4 的 $B=32,t=32768$ 对应 34.36、36.24 GFLOPs/步，合计 70.60 GFLOPs/步、约 2.21 GFLOPs/token。两图的 48.7% 和 51.3% 各按本图分母舍入。

- **同一资料的原文链接** [Kimi K2 §2.1](<https://arxiv.org/html/2507.20534#S2.SS1>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Attention Is All You Need](<https://arxiv.org/pdf/1706.03762>) — （arXiv v7）。§3.1、图 1 核对三处 Attention 的 Q/K/V 来源和原始 Post-Norm。§3.2、图 2、式 (1) 与脚注 4 追踪缩放、mask、拆头和拼头。§3.4 核对原始模型权重共享及输入 embedding 的缩放。§4 表 1 的复杂度、顺序操作数与路径长度分别解释，因果配对数用本节口径。

- **编写说明** [图表与引用说明](#目录大纲) — 按已确认的技术问题归档。正文引用按首次出现顺序就地编号。

- **编写说明** [算例与证据核对](#目录大纲) — 四张作者附件已按原图保存，并在对应内容之前安排介绍。两张负载图为静态截图。正式引用须保留图前引导、配套公式和口径，按正文实际顺序挂 Quarto 图号。 吸取 2.3 最终稿与资料映射的修订经验。逐节核对作者确认的标题、原图、相邻章节索引和覆盖的机制。分别数有效配对、实际投影位置和批次有效 token。公式、正文、图注与仿真使用同一输入、符号、分母和单位。正文完成时逐一检查源文件、Quarto 锚点、首次引用与书页渲染。
