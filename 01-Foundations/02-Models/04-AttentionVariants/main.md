<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 Attention 架构演进 (DONE)

::: {.source-credit}
By 张志达，ZOMI
:::

同样是 128K Token 的上下文，为什么两种模型的 KV 相关缓存都在 7–8 GiB，单步 Decode 的逻辑读取量却能相差一个数量级？Prefill 要为整段输入计算 Query 和历史位置的配对。Decode 每步只有一个新的 Query，但各层仍可能读取很长的历史。要解释这两个阶段的成本，得分别数清模型存什么、每步读什么，以及找出待读位置花多少工作。

@fig-attention-roadmap 按这几个问题组织技术路线。先看每条 KV 的宽度、每次访问的范围和历史的存储粒度，再看跨层复用能省掉哪些缓存副本或 Indexer 计算。

![从标准 Attention 到复合架构的技术路线。](images/attention-roadmap.png){#fig-attention-roadmap}

## Attention 负载回顾

标准 causal Attention [[1]](#ref-1) 在位置 $t$ 的第 $h$ 个 Head 上先计算 Query 与各可见 Key 的点积，在位置维度做 Softmax，再混合 Value。令 $t$ 包含当前 Token，$d_k,d_v$ 分别为每 Head Key 和 Value 的宽度，$\mathcal A_h(t)\subseteq\{1,\ldots,t\}$ 为这个 Head 的访问集合，$g(h)$ 为它使用的 KV Head，则

$$
z_{h,t,j}=\frac{q_{h,t}^{\mathsf T}k_{g(h),j}}{\sqrt{d_k}},\qquad
a_{h,t,j}=\frac{\exp z_{h,t,j}}{\sum_{i\in\mathcal A_h(t)}\exp z_{h,t,i}},\qquad
o_{h,t}=\sum_{j\in\mathcal A_h(t)}a_{h,t,j}v_{g(h),j}.
$$

每个配对含长度为 $d_k$ 的点积和长度为 $d_v$ 的加权累加。按每次乘加计 2 FLOPs，主 Attention 矩阵乘成本为 $2(d_k+d_v)\sum_h|\mathcal A_h(t)|$。若 $H_q$ 个 Query Heads 各读 $K_t$ 条，简化为 $2H_qK_t(d_k+d_v)$。MLA 吸收投影后，式中的宽度要换成实际执行的维度。完整前向中还要计入 Q/K/V 和输出投影、索引打分、Top-k、压缩及 Softmax 等操作。Top-k 涉及比较、归约和索引搬运，适合单列候选数与实现开销。

稠密 causal Attention 令 $K_t=t$，长度 $S$ 的 Prefill 有 $\sum_{t=1}^{S}t=S(S+1)/2$ 个有效配对（每 Head），而单步 Decode 只有一个长度为 $t$ 的分数行。训练也处理这套 causal mask 下的 Query–Key 配对，还要保留或重算反向所需的中间量。就 QK 和 AV 的矩阵乘而言，前向加反向约为前向的三倍。Prefill 的多个 Query 可以复用 Key/Value，Decode 的单 Query 则更容易受带宽约束。确切瓶颈还取决于 Batch、并行度、精度和实现。Stanford 的 KV Cache 推导 [[2]](#ref-2) 给出了从整段计算到增量读写的对应关系。

设 $B$ 为 Batch 中等长序列的数量，$\mathcal P$ 为主 KV 的独立缓存池，池 $p$ 每序列保存 $N_p$ 条，每条总宽度 $D_p$，每元素占 $b_p$ 字节，则

$$
M_{\mathrm{cache}}=B\sum_{p\in\mathcal P}N_pD_pb_p+M_{\mathrm{index}}+M_{\mathrm{aux}}.
$$

$M_{\mathrm{index}}$ 是全 Batch 的常驻 Indexer 状态，$M_{\mathrm{aux}}$ 包括单列的局部窗口、压缩器边界状态等。记 $L_{\mathrm{pool}}$ 为独立主 KV 池数，$L_{\mathrm{read}}$ 为读取主 KV 的层数，$L_{\mathrm{index}}$ 为运行 Indexer 的层数。容量按池计，逻辑读取按层计。同一池被四层读取，就计一份容量、四次逻辑读取。本文的逻辑读取量按每个消费者对相关 KV Head 的去重有效负载估算，不含临时张量、重复加载或访存放大。变长 Batch 应对请求分别求和。

FlashAttention [[3]](#ref-3) 通过分块和在线 Softmax 降低中间矩阵往返 HBM 的流量，稠密版仍计算同一组可见配对。模型架构还可以改变缓存的宽度、允许访问的条目、保留的历史条数和独立缓存池数。两种优化可叠加，例如分组的 KV 交给 IO 感知算子计算。@fig-attention-axes 用一叠缓存矩阵演示如何计数。四个池各存 8 行，每行 8 个元素，合计 $4\times8\times8=256$ 个。当前层只读第 2、5、7 行，因此读取 $3\times8=24$ 个元素。分别乘以每元素字节数 $b$，即可得到容量和单层逻辑读取量。

![Attention 历史信息的存储与访问空间。前平面上的蓝色行对应当前 Query 的访问集合，后方平面代表其他独立缓存池。](images/attention-axes.png){#fig-attention-axes}

@fig-attention-dimensions 的四格各只改变一个条件。逐格比较高亮部分的列宽、入选的行、保留的行数，以及不同层的连线是否汇入同一个池。

![Attention 的四个优化维度。](images/attention-dimensions.png){#fig-attention-dimensions}

## 特征维度优化

### MHA、MQA 与 GQA 的 KV 分组

每个 Query Head 都有一组 K/V，还是多个 Query Heads 共享一组 K/V？这直接决定要存多少数据。假设 Head 宽都为 $a$，缓存精度每元素 $b$ 字节，$L$ 层各自保存长度 $S$ 的 KV，$H_{\mathrm{kv}}$ 是每层 KV Heads 数。那么容量为 $2BLSH_{\mathrm{kv}}ab$。MHA 用 $H_{\mathrm{kv}}=H_q$，各 Head 可以学习独立的 Key 和 Value 特征。MQA [[4]](#ref-4) 令 $H_{\mathrm{kv}}=1$，所有 Query Heads 共享同一组 K/V。GQA [[5]](#ref-5) 取中间值，等分时每 $H_q/H_{\mathrm{kv}}$ 个 Query Heads 共享一组。GQA 论文还给出了从 MHA checkpoint 按组平均 K/V 投影后继续训练的路线，分组数与训练条件共同决定质量。

沿 @fig-paper-gqa 中的连线数一遍，同一组内的 Query 都连接到相同的 Key 和 Value。由左至右比较，共享的粒度改变了需要保留的历史投影数。

![MHA、GQA 和 MQA 的 Query 到 KV 分组（GQA，图 2）。](images/paper-gqa.png){#fig-paper-gqa}

原图出自[GQA，图 2](https://arxiv.org/html/2305.13245v3#S2.F2)。

以 8 个 Query Heads、2 个 KV Heads 为例，前四个 Query 共用一组 Key 和 Value，后四个共用另一组。即使第 1 和第 4 个 Head 读取同一个 Key，它们的 Query 向量也不同，各自产生一个分数行、一次 Softmax 和一个输出向量。把缓存里的 KV 组数由八降到二，省掉的是六组需要逐 Token 保存的投影结果。

固定 $H_q,a$ 和访问集合时，QK 和 AV 依旧逐 Query Head 计算。KV 投影和缓存会随 $H_{\mathrm{kv}}$ 变小，主 Attention 的 FLOPs 仍是每个位置对 $4H_qa$。理想的单 Query Decode 中，一组 K/V 只加载一次供组内各 Head 使用，主 Attention 的算术强度为 $2H_q/(H_{\mathrm{kv}}b)$ FLOP/byte。若在执行时显式复制 KV，或者多个并行分区各读一份，物理流量的收益会小于这个模型。

### MLA 的 KV latent 与矩阵吸收

读 @fig-paper-mla 时，先只看带阴影的缓存。前三栏的变化是减少 KV Head 数，最后一栏把多个 Head 的内容压进同一个 latent。再沿最后一栏的投影箭头 看，恢复各 Head 的表示仍然需要运算。下面的推导说明怎样把这些运算移出历史扫描。

![四种 Attention 的推理缓存（DeepSeek-V2，图 3）。](images/paper-mla.png){#fig-paper-mla}

原图出自[DeepSeek-V2，图 3](https://arxiv.org/html/2405.04434v5#S2.F3)。

GQA 用分组约束共享方式。MLA [[6]](#ref-6) 则让所有 Query Heads 读取一个共同的 KV latent，再用不同的线性映射取出各 Head 需要的特征。以一个 Head 为例，历史位置 $j$ 保存 $c_j\in\mathbb R^r$ 及旋转后的共享 Key $k_j^R\in\mathbb R^{d_R}$。内容 Key 与 Value 的展开分别为 $U_h^Kc_j$ 和 $U_h^Vc_j$。$U_h^K\in\mathbb R^{d_C\times r}$，$U_h^V\in\mathbb R^{d_v\times r}$，$d_C$ 是内容 Key 宽度。当前 Query 按内容和位置拆成 $q^C_{h,t}$ 与 $q^R_{h,t}$。把两个线性变换前移或后移，可以得到

$$
\begin{aligned}
z_{h,t,j}
&=\big[(q^C_{h,t})^{\mathsf T}U_h^Kc_j+(q^R_{h,t})^{\mathsf T}k_j^R\big]/\sqrt{d_C+d_R}\\
&=\big[((U_h^K)^{\mathsf T}q^C_{h,t})^{\mathsf T}c_j+(q^R_{h,t})^{\mathsf T}k_j^R\big]/\sqrt{d_C+d_R},\\
o_{h,t}
&=\sum_j a_{h,t,j}U_h^Vc_j=U_h^V\Big(\sum_j a_{h,t,j}c_j\Big).
\end{aligned}
$$

@fig-mla-absorption 的上路把 Key 上投影转成每个 Query 的一次变换，下路在 Softmax 后先对 latent 加权求和，再投影输出。RoPE 若施加在展开的整个 Key 上，位置 $j$ 的旋转会夹在 Query 和 $U_h^K$ 之间，使移到 Query 一侧的映射依赖历史位置。解耦 RoPE 把该依赖留在单独的位置分量，内容项因此可以直接吸收。DeepSeek-V3 的实现 [[7]](#ref-7) 在 `MLA.forward` 的 `absorb` 分支写入 latent 与位置 Key 两个缓存，以两次点积组装分数，再在 latent 空间聚合。每条常驻历史宽度为 $r+d_R$，吸收形式每 Head 每对的 QK+AV 约为 $2(2r+d_R)$ FLOPs。缓存压小的同时，若 $r$ 大于展开时的每 Head 内容或 Value 宽度，打分和累加的工作量可以增加。

![MLA 吸收投影后的两条路径。缓存保留共享 latent 与旋转位置 Key。原创示意，依据 DeepSeek-V2 与 DeepSeek-V3 源码。](images/mla-absorption.png){#fig-mla-absorption}

## 访问维度优化

@fig-attention-history 将同一个 Query 对齐到 24 个原始位置。先比较静态块与 MoBA，两行都读三个块，但 MoBA 可以随 Query 更换历史块。再比较 MoBA 与 CSA，一段四格在前者对应四个原始 KV，在后者只对应一个摘要。CSA 和 HCA 另外读取局部窗口，图中仅画其全局分支。

![同一个 Query 的七种访问模式。蓝色小格是原始 KV，橙色长格是一个压缩条目，灰色表示跳过。块长、压缩步长和入选位置为教学示例。原创示意。](images/attention-history.png){#fig-attention-history}

### Sliding Window 裁剪访问范围

只读取附近位置是最直接的缩减。Sliding Window Attention [[8]](#ref-8) 每层读最近 $\min(t,W)$ 个 Token，纯局部层只需滚动保留 $W$ 条。跨层可以逐步扩大间接感受野，但很早的 Token 无法在一层内被直接检索。静态 Block Sparse [[9]](#ref-9) 将允许访问的区域排列成预定的块，便于跳过整块计算，同时受固定 mask 的覆盖限制。

以宽度为 4 的 sliding window 为例，第 10 个位置能直接读到位置 7–10。若上一层也用同样的窗口，位置 7 已经混入位置 4–7 的信息，两层合起来便有一条从位置 4 到位置 10 的路径。这条路径要经过中间表示。固定跨步连接则可在一层里接触更远的位置，同时只覆盖预先安排的区域。

### MoBA 与 NSA 动态路由选择历史

长文档里，相关线索可能在任意一页。MoBA [[10]](#ref-10) 用当前 Query 与历史完整块的平均 Key 打分，选中后读取块里的原始 KV。当前块直接纳入，块内计算用 causal mask 屏蔽未来 Token。块路由只给已经完整可见的历史块打分。如果一个重要 Key 周围有大量不相关的 Key，块均值可能压低它对路由的贡献。一旦路由跳过整块，主 Attention 就看不到这个位置。

NSA [[11]](#ref-11) 把历史访问拆成学习式压缩摘要、依据压缩分支分数选择的原始 KV 块和近期窗口三路，再用输入相关的门控合并输出。摘要能覆盖大范围历史，原始块保留细粒度信息，近期窗口提供稳定的局部路径。这三路分别消耗计算，候选原始 KV 仍须可用。

@fig-paper-nsa 左侧的三个 Attention 各自完成归一化，再由门控合并输出。沿中间一路看，路由用压缩结果决定读哪些块，取值时回到原始 KV。右侧的三种 mask 因而有不同的粒度，估算主 Attention 工作量时要分别数配对。

![压缩、选择、滑窗三路 Attention 及其访问 mask（Native Sparse Attention，图 2）。](images/paper-nsa.png){#fig-paper-nsa}

原图出自[Native Sparse Attention，图 2](https://arxiv.org/html/2502.11089v2#S2.F2)。

### DSA 按 Token 选择历史

DSA [[12]](#ref-12) 将检索粒度缩到单个 Token。对所有可见候选 $j$，Lightning Indexer 用较小的 $H_I$ 个 Query Heads、共享的 Indexer Key 和每 Head 权重 $w_{t,i}$ 形成打分。每个 Indexer Head 宽 $d_I$：

$$
I_{t,j}=\sum_{i=1}^{H_I}w_{t,i}\operatorname{ReLU}\big((q^I_{t,i})^{\mathsf T}k^I_j\big),
\qquad
\mathcal A(t)=\operatorname{TopK}_j(I_{t,j},k).
$$

@fig-paper-dsa 中绿色分支输出的是位置。沿这些位置回到主缓存才能取出参与 Attention 的内容。因此单次 Decode 有两笔读取，一笔面向全部可见的索引 Key，另一笔面向选中的主 KV。

![Lightning Indexer 如何为 MLA 选择缓存条目（DeepSeek-V3.2，图 2）。](images/paper-dsa.png){#fig-paper-dsa}

原图出自[DeepSeek-V3.2，图 2](https://arxiv.org/html/2512.02556v1#S2.F2)。

在 DeepSeek-V3.2 中，Indexer 通过 KL 损失对齐主 Attention 的分布。它先在稠密阶段 warm-up，再切换到稀疏训练。选出位置后，模型以 MLA 的共享 latent 路径计算主 Attention。若 $k$ 固定，Prefill 的主 Attention 每 Head 只剩 $\sum_t\min(t,k)$ 个配对，对 $S\ge k$ 等于 $kS-k(k-1)/2$。执行 Indexer 的层仍对当前 Query 的全部可见位置做约 $2H_Id_I S(S+1)/2$ FLOPs 的点积，Decode 则是约 $2H_Id_It$ FLOPs。Top-k 的输入大小为 $t$，要独立预算。任意历史 Token 都有机会在未来被选中，主 KV 依然随 $S$ 增长。

### MSA 组内路由复用连续块

MiniMax Sparse Attention（MSA）[[13]](#ref-13) 补充了一个介于 GQA 和细粒度稀疏之间的实现。Index Branch 对每个 GQA 组先做轻量逐位置评分，再用块内最大分数排名，每组选自己的 Top-k 块并保留最近块。Main Branch 让同组 Query Heads 读取这些块的原始 KV，计算块内精确 Attention。若两个组分别选中块 $\{1,5\}$ 和 $\{2,5\}$，它们没有被绑定到一份全模型选址，组内仍能复用连续 KV。和 MoBA 先聚合 Key 再打分相比，MSA 先算 Token 分数再池化，块内显著位置可以直接影响路由，评分扫描仍随可见 Token 数增长。每组的 Indexer 有一个宽 $d_I$ 的 Query Head，各组共享单 Head Indexer Key，因此单 Query 点积约为 $2H_{\mathrm{kv}}d_It$ FLOPs，再分别对约 $\lceil t/b_k\rceil$ 个块做 Top-k，$b_k$ 为块长。块越大越容易组织连续访存，也越容易把一批与当前 Query 无关的邻近 Token 一起读入。

@fig-paper-msa 右侧的两个三角形对应同一段输入上的两组 Query。沿同一行横向比较，两组能保留不同的历史块；返回左图，每个组只生成一份块索引，供组内多个主 Attention Head 复用。若预算为 16 个、每块 128 个位置，硬件可按最多 16 段连续 KV 搬运，代价是主计算最多处理 2,048 个位置，即使其中只有少数 Token 与问题相关。

![MSA 的 Index Branch、Main Branch 与两组 Query 的 mask（MiniMax Sparse Attention，图 1）。](images/paper-msa.png){#fig-paper-msa}

原图出自[MiniMax Sparse Attention，图 1](https://arxiv.org/html/2606.13392v2#S0.F1)。

### 减少 Indexer 评分的候选数

HISA [[14]](#ref-14) 用均值 Key 粗筛历史块，再对入选块内的 Token 做细筛，节省逐 Token 的打分，但容易丢失被块均值冲淡的信号。SPIN [[15]](#ref-15) 从同一层过去的 Decode 步预测候选块，用随机探索和周期性全扫刷新判断。两者改变的是 Indexer 的候选范围。衡量效果时要同时记录评分开销、主 Attention 选中位置的召回率与下游任务质量。

设前缀有 131,072 个位置，按 128 个 Token 分块。作为 HISA 的教学例子，第一级只需比较 1,024 个块代表，若留下 32 块，第二级最多再给 4,096 个 Token 打分。对于一个只出现一次的实体，真正危险的是第一级漏掉它所在的块。SPIN 的误差则来自时间预测，例如新 Query 切换到此前没有持续关注的话题。因此测量索引稀疏化时，还需要记录漏选发生在哪个阶段。

## 序列维度优化

如果需要随时检索百万 Token，稀疏访问只能减少每次触达的内容，候选库仍然很大。序列压缩改写候选库本身。每隔 $m$ 个位置输出一条学习式摘要，历史有约 $\lfloor t/m\rfloor$ 条完整摘要。建模时要分清摘要的步长和摘要覆盖的窗口宽度，两者在重叠聚合时不同。

@fig-attention-compression 从同一张 $8\times8$ 的缓存矩阵出发。向右读，8 个历史位置各自保留一行，行宽从 8 降为 3；向下读，每 4 个位置合成一行，得到 2 行。两种压缩叠加后只剩 6 个元素。这个形状例子忽略局部窗口，实际模型还要给窗口和索引分别记账。

![沿列压缩特征与沿行聚合历史](images/attention-compression.png){#fig-attention-compression}

### CSA 的重叠聚合与 Top-k

DeepSeek-V4 [[16]](#ref-16) 的 CSA（Compressed Sparse Attention）在步长 $m$ 上为当前位置组和上一位置组计算映射及带位置偏置的逐通道权重，再在候选位置之间作归一化聚合。以一条摘要的有效输入集合 $\Omega_i$ 表示这两个组，$u_j$ 为其中的 KV 特征，$z_j$ 为相应的权重 logits，$\beta_{i,j}$ 为位置偏置，可以写成

$$
c_i=\sum_{j\in\Omega_i}
\operatorname{Softmax}_{j\in\Omega_i}(z_j+\beta_{i,j})\odot u_j.
$$

这是逐特征通道的加权，边界位置只使用有效输入。模型为 CSA 的主 KV 与 Indexer Key 分别构建摘要，Indexer 对当前 Query 能看到的摘要评分，主 Attention 读取选中的摘要及近期未压缩的滑窗 KV。

在 @fig-paper-csa 中沿底部的历史 hidden states 向上看，两条压缩路径分别生成供主 Attention 读取的摘要和供 Indexer 打分的 Key。Top-k 返回的索引指向前一池中的条目。设步长为 4，完整前缀从 7 增至 8 个 Token 时，可见摘要数从 1 增至 2；在此之前，最近几个 Token 仍能通过局部窗口被逐个读取。

![CSA 的主 KV 与索引压缩路径（DeepSeek-V4，图 3）。](images/paper-csa.png){#fig-paper-csa}

原图出自[DeepSeek-V4，图 3](https://arxiv.org/html/2606.19348v1#S2.F3)。

### HCA 读取全部可见摘要

HCA（Heavily Compressed Attention）用更大的步长 $m'$ 和非重叠聚合，直接读取全部可见摘要，再与局部窗口合并。公开参考实现 [[17]](#ref-17) 中，`Compressor` 负责增量更新，`Attention.forward` 为 CSA 调用 Indexer，为 HCA 枚举已完成且当前 Query 可见的摘要。两种路径都需要处理尚未完成的摘要和局部窗口状态。

把 @fig-paper-hca 与 CSA 的两条压缩路径并读。这里从压缩器到拼接节点只有一条历史路径，所有完整摘要都进入主 Attention。若证据跨越多个摘要，远处每个摘要都有直接参与的机会；若要辨认其中某个精确数值，能否取出它取决于压缩时写进摘要的信息。

![HCA 的压缩条目与局部窗口汇入同一次 Attention（DeepSeek-V4，图 4）。](images/paper-hca.png){#fig-paper-hca}

原图出自[DeepSeek-V4，图 4](https://arxiv.org/html/2606.19348v1#S2.F4)。

共享同一份原始历史，CSA 能在更细的摘要中选址，HCA 则以更粗的表示换取全历史覆盖。重叠有助于保留跨边界关系，但聚合本身可能抹去孤立细节。窗口补回近期的原始信息。V4-Flash 前两层为纯滑窗，后续交错使用 CSA/HCA，CSA 选 512 条。V4-Pro 前两层为 HCA，其余交错，CSA 选 1,024 条。两者报告中的 CSA 步长为 4，HCA 为 128。固定压缩率时，HCA 的全局容量随 $S$ 线性增长，Prefill 的全局配对数 $\sum_t\lfloor t/m'\rfloor$ 仍近似 $S^2/(2m')$。

## 网络深度优化

即使每层只存少量数据，几十层各保留一份也会累积成较大的常驻容量。跨层复用可以发生在主 KV、中间的 Indexer Key 或最终的选址上。这三者各有自己的生产者和消费者。

### CLA 与 YOCO 跨层共享减少副本

Cross-Layer Attention（CLA）[[18]](#ref-18) 让一组相邻层共享主 K/V，组内各层仍从自己的 hidden state 生成 Query。比如 CLA-2 每两层只分配一份主缓存，该组的两个层先后读取。每个 Query 仍能产生独立分数，受限的是两层可以从哪些 Key/Value 表示取信息。论文的共享因子消融也表明，质量与缓存的折中需要按模型和训练设置验证。

@fig-paper-cla 把共享因子取整的效果画得很清楚。十层网络每两层一组需要五份缓存，每三层一组则需要四份。容量统计应按实际分组数取整。

![十层网络在逐层缓存、CLA2 和 CLA3 下的连接方式（Reducing Transformer Key-Value Cache Size with Cross-Layer Attention，图 2）。](images/paper-cla.png){#fig-paper-cla}

原图出自[Reducing Transformer Key-Value Cache Size with Cross-Layer Attention，图 2](https://arxiv.org/html/2405.12981v1#S2.F2)。

YOCO [[19]](#ref-19) 将这种复用放到整个网络布局。Self-Decoder 用高效局部或固定状态机制编码历史，其输出用于构建一份全局 K/V；后半的 Cross-Decoder 各层以当前层的 Query 对可见的 K/V 做 Cross-Attention。建立 prompt 的全局 KV 时，早先位置可略过后半栈；要产出首个生成 Token 时，最后一个 prompt 位置仍需得到最终 logits。生成时新增位置继续经过 Self-Decoder 更新全局 KV，再由后半栈消费。

@fig-paper-yoco 中间的 KV Cache 接收前半网络的输出，随后向后半网络各层提供 K/V。沿右侧 Query 路径观察，后半各层仍然依次更新当前 Token 的 hidden state。如果一段有 8,192 个 Token 的 prompt 只需要末位置 logits，全局池一旦建好，后半栈便可以只传播最后一行 Query。若任务要求所有位置的 logits，所需的输出行也要相应增加。

![YOCO 的 Self-Decoder、共享全局 KV 和 Cross-Decoder（You Only Cache Once，图 2）。](images/paper-yoco.png){#fig-paper-yoco width="65%"}

原图出自[You Only Cache Once，图 2](https://arxiv.org/html/2405.05254v2#S2.F2)。

### IndexShare、CSA2 拆分复用

IndexShare [[20]](#ref-20) 则共享「读哪几个位置」。以某组首层得到 $\{13,48,79\}$ 为例，其余层按同样的三个位置读取**各自层**的主 KV，用各自 Query 重新计算主 Attention。少执行的步骤是 Indexer 的投影、评分、Top-k 以及对应索引状态；每层的主 KV 与输出仍然独立。GLM-5.2 公开说明以每四层一组执行 Indexer。对应的 IndexCache 论文 [[21]](#ref-21) 对冻结权重的模型还比较了固定间隔和基于校准损失的选层，可见共享比例相同也可能有不同的质量结果。

DeepSeek-V4.1-Flash 的 CSA2 [[22]](#ref-22) 将主 KV 和 Indexer Key 的共享与 Top-k 的共享分开。Full 生成主 KV，由主 KV 投影出 Indexer Key，并运行一次检索。Reindex 借用已有的两个缓存，使用本层 Indexer Query 重新排名。Reuse 再借用针对该缓存得到的最近一组选址。@fig-attention-depth 的第三行用 Full → Reindex → Reuse 示意这种依赖。各层仍用自己的主 Query 和局部窗口计算输出。报告中的 Decoder 首个 Full 可为后续 Reindex 建立候选池，首次全扫描仍在；深层在候选池中重排。该模型前两层仅用滑窗，其余层采用 CSA2。与 V4 的 CSA/HCA 交错方案相比，主要变化落在缓存生产者、候选评分范围和层间复用关系上。

在 @fig-paper-csa2 的三个面板里分别寻找绿色、黄色和红色节点。绿色表示本层生成，黄色表示复用先前 Full 层的表示，红色表示沿用上一个产生索引的层所选的位置。逐列追踪这三种对象，就可以分别数出主缓存份数、评分次数和主 Attention 次数。

![CSA2 三类层中主 KV、索引 Key 与 Top-k 位置的来源（DeepSeek-V4.1-Flash，图 4）。](images/paper-csa2.png){#fig-paper-csa2}

原图出自[DeepSeek-V4.1-Flash，图 4](https://arxiv.org/html/2609.19969v1#S2.F4)。

![跨层共享对照。CLA 共享主 KV，IndexShare 共享位置，CSA2 对两种依赖分别设定生产层。原创示意，依据 CLA、IndexCache 和 DeepSeek-V4.1-Flash 原文。](images/attention-depth.png){#fig-attention-depth}

把这些机制放回同一张表。$D$ 是每条主 KV 的宽度，$S$ 是每池保存的条目数，$K_t$ 是每层对当前 Query 的主 Attention 访问量。三个层数分别用来计算容量、读取和 Indexer 开销。表中「逐层」表示主 KV 由各层保存和读取。

| 架构 | 宽度 $D$ | 保存条目 $S$ | 单 Query 读取 $K_t$ | 层间复用或额外评分 |
|---|---|---|---|---|
| MQA / GQA、MLA | KV Head 共享或联合 latent | 每 Token 一条 | 全前缀 | 逐层 |
| Sliding Window | 随 KV 布局 | 滚动保留窗口 | 最近窗口 | 逐层 |
| Block Sparse、MoBA、MSA | 可与 GQA 组合 | 保留可选历史 | 固定块、动态块或按组选块 | 动态方案另计路由 |
| NSA | 各分支分别定义 | 摘要、可选原始 KV | 摘要、选中块、窗口 | 逐层 |
| DSA、HISA、SPIN | 主 KV 可用 latent | 保留可选前缀 | 主分支取 Top-k | HISA、SPIN 减少评分候选 |
| CSA / HCA | 区分摘要与局部 KV | 全局池约为原始长度的 $1/m$ | CSA 选摘要，HCA 读全部摘要，两者均加局部窗口 | CSA 另计 Indexer |
| CLA / YOCO | 随写入层 | 随共享池 | 各消费层分别读取 | 共享主 KV，减少 $L_{\mathrm{pool}}$ |
| IndexShare | 主 KV 随各层 | 各层独立保存主 KV | 各层按共享位置读取自己的主 KV | 减少 $L_{\mathrm{index}}$ |
| CSA2 | 主 KV 派生 Indexer Key | 完整摘要和局部窗口 | 各层按自己的或共享的位置读取 | 分别复用主 KV、Indexer Key 和位置 |

[2.5 Linear Attention 与混合架构](../05-LinearAttention/section.qmd) 讨论以固定形状状态递推的层。包含 Full Attention 的混合模型仍有随上下文增长的缓存部分。

## LLMSys 模型负载

贯穿模型按冻结的 [LLMSys Model Spec](../../../model-spec.md) 执行。下列对照只替换指定 Attention 变量，结果为理论账目。LLMSys-50B Dense 的 64 层中有 16 个 Gated GQA 层（$H_q=32,H_{\mathrm{kv}}=4,a=256$），其余 48 层的 GDN 递推及卷积状态在模型总账中另计。LLMSys-500B-A40B 的 48 层采用 GLM-style DSA，缓存每 Token 每层 512 维内容 latent 和 64 维位置 Key。12 层运行 Indexer，以 32 个宽 128 的 Indexer Query Heads 评分，Top-k 为 2,048。12 份独立 Indexer Key 各宽 128。范例以 BF16 为基线，主 KV 与 Indexer Key 都按每元素 2 bytes，主模型权重、N-gram 表、通信和辅助状态均有单独的账目。

### KV Head 分组与缓存写入

先为一个位置计算所有层新增的 K/V 字节，再乘以可见长度和并发序列数。改变 Head 分组时，观察同一个 Query Head 连到哪个 KV Head，以及每组缓存承担多少个查询。

**案例 A · 为什么减少 KV Heads 非常重要？** 用独立教学配置固定 64 层、64 个 Query Heads、Head Dimension 为 128，FP8 按每元素 1 byte 计，默认 Batch 为 1。长度为 128 Ki token 时，MHA 的缓存为 128 GiB，GQA-8 为 16 GiB，MQA 为 2 GiB。GQA-8 每序列每步写入 128 KiB KV，MHA 则写入 1 MiB。容量之比来自同样多的 Query Heads 连接到不同数量的 KV 组。以下交互图同步改变 Head 分组、容量和逻辑写入量。

<iframe class="attention-lab-frame" src="images/attention-lab.html?view=heads" title="KV Heads 缓存仿真" width="100%" height="765" style="border:0" loading="lazy"></iframe>

[独立打开 KV Heads 仿真](images/attention-lab.html?view=heads)


### Prefill 与 Decode 负载

@fig-attention-pairs 用 8 个位置演示下表的计数过程。Prefill 沿所有 Query 行求和，Decode 只数最后一行。绿色选中的是一种合法的 $k=3$ 访问方式；同一行也可以选更远的位置。数完配对，再乘每对 FLOPs、执行层数和 Batch，最后加上实际运行的 Indexer。

![从 causal mask 推导两个阶段的配对数。稠密计算覆盖蓝色和绿色区域，稀疏示例只计算绿色区域。原创示意。](images/attention-pairs.png){#fig-attention-pairs}

令 $A=S(S+1)/2$，$J=\sum_{t=1}^{S}\min(t,2048)$。Dense 的 16 个 GQA 层的主 Attention Prefill 为 $B\times16\times32768A$ FLOPs。MoE 采用展开宽度核算有效 QK+AV（每对 $2\times64\times(128+64+128)=40960$ FLOPs），另计 12 层 Indexer 点积，因此是 $B(48\times40960J+12\times8192A)$。这项 FLOP 口径对应展开的数学运算量，如改用吸收路径则须重算。表中逻辑读取按实际存储的 latent 与位置 Key 的有效负载记账，供单独比较容量和访问规模。

| 模型及可见长度 | Prefill TFLOPs（B=1 / 8） | Decode GFLOPs（B=1 / 32） | 主 KV 与 Indexer Key，GiB（B=1 / 32） | 单步逻辑读 GiB，B=1 / 32 |
|---|---:|---:|---:|---:|
| Dense 8 Ki | 17.59 / 140.75 | 4.29 / 137.44 | 0.50 / 16.00 | 0.50 / 16.00 |
| Dense 32 Ki | 281.48 / 2,251.87 | 17.18 / 549.76 | 2.00 / 64.00 | 2.00 / 64.00 |
| Dense 128 Ki | 4,503.63 / 36,029.07 | 68.72 / 2,199.02 | 8.00 / 256.00 | 8.00 / 256.00 |
| Dense 256 Ki | 18,014.47 / 144,115.74 | 137.44 / 4,398.05 | 16.00 / 512.00 | 16.00 / 512.00 |
| MoE 8 Ki | 32.16 / 257.31 | 4.83 / 154.62 | 0.45 / 14.25 | 0.13 / 4.12 |
| MoE 32 Ki | 180.60 / 1,444.79 | 7.25 / 231.93 | 1.78 / 57.00 | 0.20 / 6.38 |
| MoE 128 Ki | 1,368.08 / 10,944.61 | 16.91 / 541.17 | 7.12 / 228.00 | 0.48 / 15.38 |
| MoE 1 Mi | 58,261.25 / 466,090.00 | 107.11 / 3,427.38 | 57.00 / 1,824.00 | 3.11 / 99.38 |

开篇的问题可以直接用 128 Ki、Batch 1 的两行回答。Dense 的 16 个 GQA 层每步都读完整前缀，逻辑读取约 8.00 GiB。MoE 保留完整前缀以供未来选址，主分支每步只读 2,048 条，因此连同 Indexer 一共读约 0.48 GiB。两者的 KV 相关常驻容量分别为 8.00 和 7.125 GiB，容量接近，读取量相差约 17 倍。这个倍率来自逻辑读取字节数。

在规范的 MoE 长上下文目标 $S=2^{20}$ 下，单请求常驻缓存为 57 GiB。主分支每步仍读 $48\times2048\times576\times2=108$ MiB，12 层 Indexer 读取 $12\times2^{20}\times128\times2=3$ GiB。与 128 Ki 一行相比，历史增长八倍主要增加了索引扫描。此时若以固定 2,048 条主访问来估计整步带宽，会漏掉最大的读取项。

Prefill 的 FLOPs 覆盖主 Attention 的配对矩阵乘和 MoE 的 Indexer 点积。Decode 把 $A,J$ 分别替换为 $S,\min(S,2048)$。MoE 单步逻辑读取为 $B[48\,\min(S,2048)\times576\times2+12S\times128\times2]$ bytes，前一项是主 KV、后一项是 Indexer Key。投影、Softmax、Top-k 以及缓存写入不在表内。Prefill 的累计逻辑访问可把 Decode 读取式逐 Query 求和，物理 HBM 流量还取决于多 Query 分块复用。例如 Dense 32 Ki、Batch 1 的累计逐 Query KV 需求是 $16\times4096A$ bytes，约 32 TiB，同一个 2 GiB 常驻缓存可以反复被 Query 使用。

MoE 在 128 Ki 的每个执行 Indexer 的层为 $2\times32\times128\times131072$ FLOPs，约 1.07 GFLOPs。12 层合计约 12.88 GFLOPs，已经超过 48 层合计约 4.03 GFLOPs 的主 Attention 配对运算量。在这个区间，只缩小主 Attention 的 Top-k 会逐渐碰到评分和流量瓶颈。若把 0.4805 GiB/序列步的逻辑读取假定为从 HBM 各读一次，32 条活跃序列要求 20 ms 完成一次 Decode 步，仅这一部分就约需 0.83 TB/s 的聚合有效带宽。实际还要把权重和其他状态算入，并结合分片、缓存命中和布局验证。

选择模型、长度和 Batch 后，先数执行主 Attention 和 Indexer 的层，再根据各层访问范围累计配对运算和逻辑读取。图中的节点按层类型计数。对 MoE，第二行的 12 个索引执行层属于上方 48 个主 Attention 层。

<iframe class="attention-lab-frame" src="images/attention-lab.html?view=load" title="LLMSys Prefill 与 Decode 理论负载仿真" width="100%" height="700" style="border:0" loading="lazy"></iframe>

[独立打开 LLMSys 模型负载仿真](images/attention-lab.html?view=load)

### 核算稀疏成本

先确定压缩器已经写出的完整摘要数，再按 Top-k 截断主分支，最后单独加上局部窗口。索引分支需要给选择之前的候选打分。

**案例 B · 稀疏访问到底减少了多少计算？** 用统一教学预算 $k=2048,m=4,m'=128,W=128$，对同一个 Decode Query 计主 Attention 的访问条目。令 $C_m=\lfloor t/m\rfloor$，$W_t=\min(t,W)$，则 DSA 访问 $\min(t,k)$ 条，CSA 访问 $\min(C_m,k)+W_t$ 条，HCA 访问 $C_{m'}+W_t$ 条。两路表示分别计数，即使它们覆盖相同的原始 Token。访问对象的示意见 @fig-attention-history。


| 可见长度 | Full | DSA | CSA | HCA | Sliding Window |
|---:|---:|---:|---:|---:|---:|
| 8 Ki | 8,192 | 2,048 | 2,176 | 192 | 128 |
| 32 Ki | 32,768 | 2,048 | 2,176 | 384 | 128 |
| 128 Ki | 131,072 | 2,048 | 2,176 | 1,152 | 128 |
| 1 Mi | 1,048,576 | 2,048 | 2,176 | 8,320 | 128 |

若各方案有相同的 Query Heads 和执行宽度，表内条目之比也是 QK+AV FLOPs 之比。例如 8 Ki 时，DSA 的主 Attention 为 Full 的 25%，CSA 为 26.56%，HCA 为 2.34%。同一位置上，DSA 和 CSA 的 Indexer 还分别要对 8,192 和 2,048 个候选评分。走到 1 Mi 时，HCA 无需选择却要逐次读 8,192 条全局摘要，超过 CSA 的 2,048 条选择预算。比较总成本要再加入投影、压缩、不同宽度及评分和选择。交互图可切换长度并核对候选和主 Attention 的不同增长曲线。

<iframe class="attention-lab-frame" src="images/attention-lab.html?view=access" title="主 Attention 与 Indexer 访问仿真" width="100%" height="925" style="border:0" loading="lazy"></iframe>

[独立打开稀疏访问仿真](images/attention-lab.html?view=access)

### 四组控制变量

| 改变维度 | 固定项与对照 | 128 Ki token、Batch 1 的理论结果 |
|---|---|---|
| 特征宽度 | 取 Dense 的 16 个 Attention 层，固定 $H_q=32$、 Head 宽 256、稠密访问。MHA、GQA-4、MQA 分别保留 32、4、1 个 KV Heads；另设稠密 MLA 教学替换，$r=512,d_R=64,d_C=192,d_v=256$ | 主 KV 分别为 64、8、2、2.25 GiB。前三种每层每位置对均为 32,768 FLOPs；吸收 MLA 为 69,632 FLOPs，另计投影 |
| 访问预算 | 单层、同一组主 KV 与执行宽度，对照 Dense、16 个完整的 128-Token 块、2,048 个离散 Token。块路由例用一条块代表 Key，Token 路由用逐位置 Key，固定每候选评分宽度 | Dense 读 131,072 条，后两者主 Attention 均读 2,048 条。块路由评 1,024 个候选并选 16；Token 路由评 131,072 个候选并选 2,048。该块代表方案用于控制变量，MSA 的逐位置打分单独计 |
| 历史压缩 | 固定 128 的局部窗口及每条摘要宽度，分别用步长 4、16、128 写出摘要 | 全局条目分别为 32,768、8,192、1,024，另加 128 条局部 KV。读全量摘要就按这些条数计；压缩后再选 2,048 条时，先按全部摘要计候选评分 |
| 网络深度 | 取 MoE 的 48 层，固定 Top-k 与每条主 KV 宽度。先比较每层运行 Indexer 与每四层一次，再考察每四层共享一份主 KV 的教学配置 | Indexer 从 48 份变为 12 份后，主 KV+Indexer 容量从 8.25 降到 7.125 GiB，评分层数减少 75%。再共享主 KV 可降到 2.0625 GiB，48 个消费者的逻辑读取仍需逐层计 |

同一模型内的变化可以复算。以 MoE 的深度对照为例，独立主 KV 每 token 占 $48\times576\times2$ bytes。Indexer 从每层一份降到每组一份，可省 $(48-12)\times128\times2$ bytes/token。把主 KV 的生产层也从 48 减到 12，又会省 $(48-12)\times576\times2$ bytes/token。两项节省来自不同的数据依赖。作为另一个独立替代，全书的 V4-style 配置用 2 SWA、23 CSA、23 HCA 层和 512 维共享 KV。128 Ki 时按规范公式得到 0.92676 GiB 有效 BF16 缓存，其中已经计入 48 个局部窗口及 CSA Indexer Key，压缩器的边界状态另计。这个容量与 DSA 基线对应不同的信息表示和模型参数。

### 四维优化对缓存与读取的影响

以稠密 MHA 为基线。令 $\delta$ 为主 KV 宽度比例，$m$ 为序列压缩率，$\rho$ 为每层读取的摘要比例，$\lambda=L_{\mathrm{pool}}/L_{\mathrm{read}}$。同样的 Batch、精度与层数下，忽略尾块、窗口及索引，且每层都执行读取时，

$$
\frac{M'_{\mathrm{main}}}{M_{\mathrm{main}}}\approx \frac{\delta\lambda}{m},
\qquad
\frac{R'_{\mathrm{main}}}{R_{\mathrm{main}}}\approx \frac{\delta\rho}{m}.
$$

宽度取 $1/4$，序列压缩 $16\times$，只看一半摘要，再每四层共享一份主 KV。常驻容量约为原来的 $1/256$，单步逻辑读取约为 $1/128$。四个消费者仍分开读取共享池。这比把四个因子都乘到两个指标上更接近模型的数据流。交互图用一个小型层栈显示哪些层产生缓存、哪些层访问同一个缓存，以及每次读取哪几条。

<iframe class="attention-lab-frame" src="images/attention-lab.html?view=combined" title="四维 Attention 架构组合仿真" width="100%" height="950" style="border:0" loading="lazy"></iframe>

[独立打开四维组合仿真](images/attention-lab.html?view=combined)

```{=html}
<script>
const labs = Array.from(document.querySelectorAll('.attention-lab-frame'));
window.addEventListener('message', event => {
    const frame = labs.find(item => item.contentWindow === event.source);
    if (frame && event.data?.type === 'attention-lab-height' &&
        Number.isSafeInteger(event.data.height) && event.data.height > 0) {
        frame.style.height = event.data.height + 'px';
    }
});
for (const frame of labs) {
    const measure = () => frame.contentWindow?.postMessage('measure-attention-lab', '*');
    frame.addEventListener('load', measure);
    measure();
}
</script>
```

性能映射时，可以用 Roofline [[23]](#ref-23) 将有效算力和目标存储层带宽转换为上限。分母要使用对应层级的实际移动字节，表中的逻辑比值只描述架构压力。Prefill 主要看主 Attention 和 Indexer 分别有哪些大矩阵乘、稀疏后可并行的块是否足够；Decode 主要看 KV 能否在同组内复用，以及分散选址会造成多少额外传输。缓存池共享为存储层释放容量，也会让多层依赖同一份数据。引擎需要保持该池在消费者完成前可读，若跨卡存放，还要预算共享池的传输或复制。以固定 Batch、序列长度和精度分别测 TTFT、TPOT、HBM 读写和评分耗时，才能判断瓶颈转移到了哪一段。

## 总结与思考

缩小 KV 宽度能节省缓存容量和读取量，但 MLA 吸收投影后，每次 Query 与 Key 配对的计算量可能增加。限制访问范围能减少主 Attention 的计算，动态选址仍可能扫描整个前缀。把多个 Token 聚合成一个摘要能缩小历史库，但能否找回远处的细节，取决于摘要保留了什么。跨层共享能减少缓存副本或 Indexer 调用，各层仍需用自己的 Query 计算 Attention。这些取舍在 Prefill 和 Decode 中各有侧重。

## 参考与引用

1. []{#ref-1}**原始论文** [Vaswani et al. Attention Is All You Need. arXiv:1706.03762.](<https://arxiv.org/pdf/1706.03762>) · §3.1–3.2。
2. []{#ref-2}**课程讲义** [Anay Mehrotra. KV Caching, Sparse Attention, and Compression. Stanford MS&E 319 第 5 讲.](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) · §1。
3. []{#ref-3}**原始论文** [Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. arXiv:2205.14135v2.](<https://arxiv.org/html/2205.14135v2>) · §3.1–3.2。
4. []{#ref-4}**原始论文** [Noam Shazeer. Fast Transformer Decoding: One Write-Head is All You Need. arXiv:1911.02150v1.](<https://arxiv.org/pdf/1911.02150v1>) · §3–4。
5. []{#ref-5}**原始论文** [Ainslie et al. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.](<https://aclanthology.org/2023.emnlp-main.298.pdf>) · §2、图 1。
6. []{#ref-6}**技术报告** [DeepSeek-AI. DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model. arXiv:2405.04434.](<https://arxiv.org/html/2405.04434>) · §2.1。
7. []{#ref-7}**源码** [DeepSeek-AI. DeepSeek-V3 推理参考实现. `MLA.forward`.](<https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py>)
8. []{#ref-8}**技术报告** [Jiang et al. Mistral 7B. arXiv:2310.06825v1.](<https://arxiv.org/html/2310.06825v1>) · §2。
9. []{#ref-9}**原始论文** [Child et al. Generating Long Sequences with Sparse Transformers. arXiv:1904.10509.](<https://arxiv.org/pdf/1904.10509>) · §4.2–4.3。
10. []{#ref-10}**原始论文** [Lu et al. MoBA: Mixture of Block Attention for Long-Context LLMs. 块路由与 causal mask. arXiv:2502.13189v1.](<https://arxiv.org/html/2502.13189v1>)
11. []{#ref-11}**原始论文** [Yuan et al. Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention. arXiv:2502.11089v2.](<https://arxiv.org/html/2502.11089v2>) · §3.1–3.3。
12. []{#ref-12}**技术报告** [DeepSeek-AI. DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. arXiv:2512.02556v1.](<https://arxiv.org/html/2512.02556v1>) · §2.1、附录 A。
13. []{#ref-13}**原始论文** [Lai et al. MiniMax Sparse Attention. arXiv:2606.13392v2.](<https://arxiv.org/html/2606.13392v2>) · §2.3、§3.1–3.3。
14. []{#ref-14}**原始论文** [Xu et al. HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention. arXiv:2603.28458v5.](<https://arxiv.org/html/2603.28458v5>) · §4、附录 C.5。
15. []{#ref-15}**原始论文** [Fu et al. SPIN: Shadow Predictive Indexer for Sparse Attention. arXiv:2610.09025v3.](<https://arxiv.org/html/2610.09025v3>) · §2–3。
16. []{#ref-16}**技术报告** [DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence. arXiv:2606.19348v1.](<https://arxiv.org/html/2606.19348v1>) · §2.3、§4.2.1。
17. []{#ref-17}**源码** [DeepSeek-AI. DeepSeek-V4-Flash 推理参考实现. `Compressor`、`Indexer`、`Attention.forward`.](<https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py>)
18. []{#ref-18}**原始论文** [Brandon et al. Reducing Transformer Key-Value Cache Size with Cross-Layer Attention. arXiv:2405.12981v1.](<https://arxiv.org/html/2405.12981v1>) · §2、图 2。
19. []{#ref-19}**原始论文** [Sun et al. You Only Cache Once: Decoder-Decoder Architectures for Language Models. arXiv:2405.05254v2.](<https://arxiv.org/html/2405.05254v2>) · §2、表 1–2。
20. []{#ref-20}**技术文章** [Z.ai. GLM-5.2: Built for Long-Horizon Tasks. IndexShare for DSA.](<https://huggingface.co/blog/zai-org/glm-52-blog>)
21. []{#ref-21}**原始论文** [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse. arXiv:2603.12201.](<https://arxiv.org/html/2603.12201>) · §3.1–3.2。
22. []{#ref-22}**技术报告** [DeepSeek-AI. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression. arXiv:2609.19969v1.](<https://arxiv.org/html/2609.19969v1>) · §2.2–2.3、§4.2.1。
23. []{#ref-23}**教材** [Scaling Machine Learning Systems — Performance Engineering. Roofline.](<https://harvard-edge.github.io/cs249r_book_dev/vol2/09_performance_engineering/09_performance_engineering.html>)

**本节视频**

<iframe src="https://player.bilibili.com/player.html?isOutside=true&amp;aid=114682388093947&amp;bvid=BV1GzMUz8Eav&amp;cid=30498491822&amp;p=1&amp;autoplay=0" width="100%" height="500" title="Attention 架构演进 (DONE)课程视频" style="border:0" loading="lazy" allowfullscreen></iframe>
