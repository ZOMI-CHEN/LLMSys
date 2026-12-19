<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.6 MoE 专家与稀疏激活 (DONE)

::: {.source-credit}
By：张晓天，ZOMI
:::

训练样本如果包含不同子任务，同一个网络就得用一组权重拟合它们。一次更新可能改善一个子任务，却干扰另一个子任务。混合专家（Mixture of Experts，MoE）最初研究的就是这个问题。它为输入空间的不同区域提供多组独立权重，并学习如何把样本分给这些权重。随着 LLM 规模增长，同样的结构也可以扩展模型容量。模型可以拥有更多专家，每个 token 只执行其中几组。

路由决定哪些专家收到训练样本，也决定一次前向要执行多少矩阵乘，一个 Batch 会触达多少专家权重。

## MoE 的历史发展

最早的 MoE 想解决训练样本之间的干扰。后来，LSTM 和 Transformer 把专家做成网络中的一层，让一个 token 只调用少数几组权重。专家宽度和 Top-k 固定时，增加可用专家数不会增加单 token 的专家矩阵乘。

### 最初的局部专家分工

以元音识别为例，某些输入区域的类别边界可以用简单模型刻画，其他区域需要另一组边界。Jacobs、Jordan、Nowlan 与 Hinton [[1]](#ref-1) 在 1991 年让门控网络和多个专家一起学习。若直接优化加权预测的残差，各专家容易共同承担一个预测误差。论文用门控概率描述随机选单个专家的过程，并以混合概率模型来训练，让能较好解释该样本的专家获得更高的责任权重。Jordan 与 Jacobs [[2]](#ref-2) 随后把门控组织成树，输入沿多个层级获得混合权重，叶节点承担局部预测。@fig-moe-local 中，同一个输入 $x$ 进入 Gate 和各个 Expert。Gate 输出 $p_j(x)$，供 stochastic selector 选择专家输出。

![早期局部专家的 stochastic selector](images/moe-local-experts-paper.png){#fig-moe-local width="54%"}

### 稀疏 MoE 进入 RNN

2017 年，Shazeer 等人 [[3]](#ref-3) 把稀疏 MoE 放进堆叠 LSTM。LSTM 在序列位置上产生带上下文的 hidden state，插在 LSTM 层之间的 MoE 对每个位置分别执行门控与前馈专家。两个相邻位置可以选择不同的专家组合，递归状态仍由 LSTM 传递。若保持专家宽度和每次调用数不变，增加专家总数会扩大专家权重池，专家矩阵乘法的每位置开销仍受调用数控制。Router 计算 score、权重存储和数据搬移须另外计算。

@fig-moe-lstm 左侧的横向箭头沿时间轴传递 LSTM state，纵向箭头在同一 timestep 经过下层 LSTM、MoE 和上层 LSTM。右侧放大了其中一次 MoE 调用，显示 Gating Network 选中两个专家并加权合并它们的输出。

![MoE 插在堆叠 LSTM 之间，以及一次选择两个专家的放大视图](images/moe-lstm-paper.png){#fig-moe-lstm width="100%"}

### 从 GShard 到 Switch Transformers

GShard [[4]](#ref-4) 把 MoE 放到多语言翻译 Transformer 任务中，并在 Encoder 和 Decoder 中交替使用 Dense FFN 与稀疏专家层。路由先得到两个候选专家，第二个候选还要经过随机门控，两路都受组内 expert capacity 约束。超过上限的分配会发生 token overflow，因此训练时用辅助损失缓解分配集中。

Switch Transformers [[5]](#ref-5) 把路由简化为 Top-1。每个 token 最多进入一个专家，所选专家的输出仍乘以它在全体专家间算出的 softmax 概率。@fig-moe-switch 的右侧给出了两个 token 的不同执行路径。Top-1 简化了分发与加权，也降低了平均每个专家需要承接的分配数。多个 token 仍可能同时选择一个专家。当分配数超过 expert capacity 时，就会发生 token overflow。

![Switch Transformer Encoder block 的 Top-1 路由。截取自 Fedus 等人论文 Figure 2，CC BY 4.0。](images/moe-switch-paper.png){#fig-moe-switch width="100%"}

## Transformer 稠密 FFN 到稀疏 MoE

Dense FFN 用同一组权重处理整个 Batch。换成 MoE 后，先按专家 分组，算完再按原 token 顺序汇合。沿着这条路径就能看出，MoE 省掉了哪些矩阵乘，又多了哪些数据搬运。

### 稀疏性发生在哪一步

设一个 token 的 hidden state 为 $x_t\in\mathbb R^d$。@fig-moe-dense（b）中的单个专家可写成 $F_j(x_t)=W_{2,j}\operatorname{ReLU}(W_{1,j}x_t)$，其中 $W_{1,j}$ 和 $W_{2,j}$ 的 shape 分别是 $[e,d]$ 与 $[d,e]$。Dense FFN 对每个 token 使用同一组矩阵。MoE 层有 $E$ 组这样的矩阵，Router 为 token $t$ 选出集合 $S_t$，再用混合权重 $g_{tj}$ 合成 routed 分支的输出 [[4]](#ref-4) [[5]](#ref-5)。

$$
y_t^{\mathrm{routed}}=\sum_{j\in S_t}g_{tj}F_j(x_t).
$$

如果 $|S_t|=k$，这个 token 只执行 $k$ 组专家矩阵。Batch 中其他 token 可能选中相同的专家，这时把它们排成一块输入矩阵，就能用同一份权重处理多行。

@fig-moe-dense（a）中，ReLU 把第一次矩阵乘的负值置零，第二次矩阵乘仍属于这个 FFN。图（b）中，Router 在专家 FFN 开始前就选出 $S_t$，灰色的 Expert 2 连第一次矩阵乘都没有执行。

![Dense FFN 内部的 ReLU 与 Sparse MoE 的分支选择。](images/moe-dense-sparse.png){#fig-moe-dense width="100%"}

### 一次 MoE 前向怎样执行

分给同一个专家的 token 可以一起算，算完还得各回各的位置。先看一个只有三个候选专家的 Router。@fig-moe-route（a）从下往上画了 token A 的 Top-1 路径：A 对三个专家的 score 是 $(0.48,0.20,0.32)$，Top-1 选专家 1。如果保留 Switch 式的输出加权，结果是 $0.48F_1(x_A)$。图（b）再加入 token B，并把路由改成 Top-2。B 的 score 为 $(0.16,0.35,0.49)$，用 Top-2 和选中后归一化。A 的专家索引为 $(1,3)$，权重为 $(0.60,0.40)$。B 的索引按 score 排序为 $(3,2)$，权重为 $(7/12,5/12)$。

两个 token 共发出四条分配。专家 1 只拿到 A，专家 2 只拿到 B，专家 3 则把 A、B 堆成一个 $[2,d]$ 的输入矩阵。专家 3 虽然一次返回两行，汇合时仍分别写回原 token 位置，A 乘 $0.40$，B 乘 $7/12$。把同一位置的贡献加起来，最终输出仍是 $[2,d]$。

![用两个 token 表示 Top-1 与 Top-2。(a) 保留 Top-1 原始权重，(b) 展示 Top-2 专家输入 shape 与加权输出](images/moe-routing-flow.png){#fig-moe-route width="100%"}

## Router 怎样选专家

前面的例子直接给了 Router score。实际模型可以先给专家打分再选 Top-k，也可以按 token ID 查表。选好专家之后，Router 还可以为汇合单独计算权重。

### Router score 和混合权重

学习式 Router 通常先计算 $z_t=W_rx_t$，其中 $W_r$ 的 shape 为 $[E,d]$。设 $s_{tj}=\phi(z_{tj})$ 为原始 affinity score。@fig-moe-router（a）先用加了 correction bias $b_j$ 的 score 排序，再取出选中专家的原始 score，归一化并乘缩放因子 $\rho$。

$$
S_t=\operatorname{TopK}(s_t+b,k),\qquad
g_{tj}=\rho\frac{s_{tj}}{\sum_{i\in S_t}s_{ti}}\quad(j\in S_t).
$$

前面的 Top-2 算例没有加 bias，缩放因子 $\rho=1$。Switch 的 Top-1 保留全体专家 softmax 中的选中概率，因此 A 的输出权重仍为 $0.48$。如果把唯一一个选中 score 重新归一化，权重恒为 1，任务损失就失去了一条经混合权重传给 Router 的梯度路径。

原始 score 可用 softmax、sigmoid 或其他正值函数。Softmax 在整个专家轴上归一化，sigmoid 逐专家计算。DeepSeek-V4.1-Flash [[8]](#ref-8) 推理实现采用 $\sqrt{\operatorname{softplus}(z)}$，按校正后的 score 选 Top-6，再取未加 bias 的 score，归一化并缩放，一共有 384 个 routed experts 和 1 个 shared expert。

![Learned Top-k 与 Hash Routing](images/moe-router-comparison.png){#fig-moe-router width="100%"}

### Hash Routing 选择专家

如果专家编号由 token ID 决定，选择过程就可以变成查表。@fig-moe-router（b）中，同一个 ID $v$ 每次都送往 $h(v)$，所以选择阶段可以省去对全部专家打分和排序。专家实际处理的是当前 hidden state，输出仍会随上下文变化。模型也可以另算选中专家的混合权重。

设词项 $v$ 在当前 Batch 出现 $n_v$ 次，专家 $j$ 的分配数为 $\sum_{v:h(v)=j}n_v$。即使分给各桶的词项数相近，一个高频词项仍可能占用某个桶的大部分负载。Roller 等人 [[9]](#ref-9) 比较了固定随机分桶与按训练词频平衡的映射。DeepSeek-V4 [[7]](#ref-7) 在前三个 MoE 层按 token ID 查表选专家，后续层继续用学习式路由。这样，前几层可以用稀疏专家替换 Dense FFN，专家选择不必比较所有候选 score。训练时，同一个 ID 也会持续送到同一组专家，不会因为 Router 更新而换组。后续层仍能根据上下文改变专家选择。

## 新专家结构和组织方式

有了 Router，还可以改专家本身的组织方式。加一条每次都执行的 shared 路径，可以把共用的变换从 routed 路径里分出来。把专家拆细，可以在相近计算量下增加组合。LatentMoE 则动的是专家的输入宽度，借此减少跨设备传输。

### Routed Expert 与 Shared Expert

以 DeepSeekMoE [[10]](#ref-10) 为例，routed expert 处理 Router 选中的 token。Shared Expert 对每个 token 执行，可承担多个输入区域都需要的变换。共享分支在模型里只存一份权重，但每个 token 都要执行一次。若还想增加 routed 分支的组合，可以把单个专家做窄。

把 $E$ 个中间宽度为 $e$ 的 routed experts 拆成 $mE$ 个宽度为 $e/m$ 的专家，再把每 token 选择数从 $k$ 提到 $mk$。忽略 bias，采用两矩阵 FFN 时，总专家参数从 $E(2de)$ 变为 $mE(2de/m)$。每 token 执行的专家矩阵权重仍有 $k(2de)$ 个。可选组合由 $\binom{E}{k}$ 变为 $\binom{mE}{mk}$。例如从 4 选 2 变成 8 选 4，组合数从 6 增至 70。

DeepSeekMoE 将细粒度专家与共享专家放在同一结构中。比较时先对齐专家参数与计算，再算 Router 的 score 维度和每 token 的分配数。上述例子里，Router 要计算 score 的专家变多，每个 token 的路由条目也翻倍。@fig-moe-granularity 的（a）和（b）从 Top-2 切换到 Top-4，专家数翻倍。（c）把一个执行名额分给 shared expert，其余三个保留给 routed experts。

![从标准 Top-2 到细粒度专家和 shared expert。截取自 Dai 等人 ACL 2024 论文 Figure 1。](images/moe-expert-granularity-paper.png){#fig-moe-granularity width="100%"}

### LatentMoE 压缩 routed 路径

跨设备分发时，同一个 $d$ 维 hidden state 可能要发送多份。LatentMoE [[11]](#ref-11) 先把 routed 分支的输入投影到 $\ell$ 维，再 dispatch、执行专家和加权汇合，最后投影回 $d$ 维。@fig-moe-latent 两幅图的差别就在这两次投影。Router 和 shared expert 仍处理原始的 $d$ 维输入。

![（a）标准 MoE。（b）LatentMoE。截取自 Elango 等人论文 Figure 1，CC BY 4.0。](images/moe-latent-paper.png){#fig-moe-latent width="100%"}

固定 routed 专家数 $E$、Top-k 和中间宽度 $e$，采用无 bias 的两矩阵 FFN。原路径的专家权重池有 $2Ede$ 个元素，潜空间专家池有 $2E\ell e$ 个，再加两次投影的 $2d\ell$ 个权重。每次乘加计 2 FLOPs，两条 routed 路径的每 token 矩阵乘法开销分别为

$$
C_{\mathrm{standard}}=4kde,\qquad
C_{\mathrm{latent}}=4k\ell e+4d\ell.
$$

例如 $d=e=4096$、$\ell=1024$、$k=4$ 时，前者约为 268.4 MFLOPs/token，后者约为 83.9 MFLOPs/token，其中两次投影占约 16.8 MFLOPs/token。潜空间也是 routed 分支的表示瓶颈，缩到多窄需要结合模型质量验证。

只压宽度、保持 $k$ 不变时，dispatch 和 combine 的逻辑 payload 都缩到原来的 $\ell/d$。从 4096 维压到 1024 维时，传输量变为四分之一。如果同时增加 $k$，每个 token 的发送份数也会增加。Nemotron 3.5 Super 用较窄的 routed 向量减少专家并行通信 [[12]](#ref-12)。

## Expert Capacity 与负载均衡

假设一批 token 大多选中 Expert 3。它可能先填满预留 slots，其他专家却还空着。当前 Batch 得处理装不下的分配，训练还要让后续 Batch 少出现这种扎堆，否则少数专家会拿走大部分训练样本，其余专家很少收到任务梯度。

### Expert Capacity 限制专家输入

Expert capacity 是一次路由中每个专家最多接收的分配数。以 Switch 的 Top-1 为例，路由组有 $T$ 个 token 和 $E$ 个专家，平均每个专家会接到 $T/E$ 个 token。实现用这个均值乘以 capacity factor，再按实现的取整规则给每个专家预留固定 slots。固定 shape 便于预分配分发缓冲并 Batch 执行。如果某个专家收到的请求超过 slots，多出的分配就是 token overflow。提高 capacity factor 可以减少丢弃，但也会给冷门专家留下更多 padding。@fig-moe-capacity 左侧红色虚线标的是 overflow，右侧白色空槽是 padding [[5]](#ref-5)。

设 $S_t$ 是 token $t$ 的 Top-k 结果。施加 capacity 之前，专家 $j$ 收到的请求数为 $T_j=\sum_t\mathbf{1}[j\in S_t]$。对 $T$ 个 token 分配 $k$ 次，总请求数 $\sum_j T_j=Tk$，因此平均负载为 $Tk/E$。平均数只能告诉我们要处理多少分配，溢出要逐专家计算。

沿用 @fig-moe-route（b）的专家索引，令微批包含三个 A 和一个 B。A 各选专家 1 和 3，B 选专家 3 和 2，因此 $T_1,T_2,T_3=(3,1,4)$。若每个专家有 3 个 slots，专家 2 空着 2 个 slots，专家 3 却还要拒绝 1 条分配。丢弃该分配后各专家执行 $(3,1,3)$ 条。对 Top-1，Switch 让被丢弃的 token 直接走残差路径。对 Top-k，丢弃一条分配可能只少掉一路专家输出。MegaBlocks [[6]](#ref-6) 的 dropless 执行保留所有 $(3,1,4)$ 条分配，专家的计算行数随负载变化，热点专家仍要多算一行。

![两种 capacity factor 下的 token routing。截取自 Fedus 等人论文 Figure 3，CC BY 4.0。](images/moe-expert-capacity-paper.png){#fig-moe-capacity width="100%"}

### 专家获取训练信号

专家收到的训练信号来自任务 loss，通常在 LM Head 上计算，再从后续层反传到当前 MoE 的输出。用 @fig-moe-route（b）来看，A 的梯度在 weighted combine 处分成两路，乘 $0.6$ 后进入 Expert 1，乘 $0.4$ 后进入 Expert 3。Expert 3 还接到 B 的梯度，因此本次更新会累加 A 和 B 两项。Expert 2 没有执行 A 的前向，自然也没有来自 A 的任务梯度。以此为例，设 $\theta_j$ 为专家 $j$ 的参数，$L$ 为任务损失。令 $S_t^{\mathrm{exec}}$ 表示 token $t$ 实际经过的 routed experts，则专家参数的梯度可写为

$$
\nabla_{\theta_j}L
=\sum_{t:j\in S_t^{\mathrm{exec}}}
g_{tj}\left(\frac{\partial F_j(x_t)}{\partial\theta_j}\right)^\mathsf T
\nabla_{y_t}L .
$$

长期集中分配会让一些专家频繁更新，另一些专家很少获得样本。专家是否形成可解释的分工，需要结合模型、层和输入分布观察。ST-MoE [[14]](#ref-14) 在特定 Encoder 层观察到部分专家偏向哨兵 token、标点或专名，Decoder 的分工弱得多。

这里的梯度属于专家 FFN 参数。Router 仍可通过混合权重或额外的训练目标获得自己的梯度。一个专家在当前 Batch 收不到任务梯度，只说明它这一批没有参与对应的前向。

### 辅助损失和 bias 调节

**辅助损失**把负载均衡纳入训练目标。以 Switch 的 Top-1 为例，用施加 expert capacity 之前的选择结果定义 $f_j=T_j/T$，表示被分给专家 $j$ 的 token 比例。用 $P_j=T^{-1}\sum_t p_{tj}$ 表示专家 $j$ 在全体 token 上获得的平均 softmax 概率。令 $\alpha$ 为辅助损失系数，有

$$
L_{\mathrm{bal}}=\alpha E\sum_{j=1}^{E} f_jP_j.
$$

当专家频繁被选中，继续把概率质量分给它会付出更大的损失。对上面的四个 token 改用 Top-1，$f=(0.75,0,0.25)$，$P=(0.40,0.2375,0.3625)$，得到 $L_{\mathrm{bal}}=1.171875\alpha$。计算 $P_j$ 时使用全体专家的原概率，因此未进入 Top-1 的专家也能通过 softmax 获得这项损失的梯度 [[5]](#ref-5)。

**Auxiliary-Loss-Free** [[15]](#ref-15) 把纠正方向放到下一批的 Router 决策里。沿 @fig-moe-bias 上排实线看 Batch $n$ 的前向：先用 $s+b^{(n)}$ 选 Top-k，确定哪些专家要算，再按选中编号取原始 score $s$ 并归一化。比如某个冷门专家靠正 bias 挤进 Top-k，它会多接到训练样本，但输出权重仍由这个 token 对它的原始 score 决定。在这一批中，任务 loss 沿选中的专家分支反传，优化器更新专家和 Router 的可训练权重。下排虚线另走负载反馈，按分配次数更新下一批的 bias：

$$
b_j^{(n+1)}=b_j^{(n)}+u\,\operatorname{sign}(\overline T-T_j).
$$

同样用 $T_j=(3,1,4)$，$\overline T=8/3$，三个 bias 的调整量分别是 $(-u,+u,-u)$。新 bias 从 Batch $n+1$ 开始参与选择。$u$ 太小，专家长期偏冷时纠正得慢。$u$ 太大，几批之内可能把原先的冷门专家推成热点。DeepSeek-V4 [[7]](#ref-7) 还使用轻量的序列级辅助损失，抑制单个序列内部的极端偏斜。

![训练中一次前向和反向如何产生任务梯度，以及分配统计如何更新下一 Batch 的 expert bias。](images/moe-bias-feedback.png){#fig-moe-bias width="100%"}

## MoE 稀疏激活的业务负载

假设单条请求要以 **50 tokens/s** 持续生成，平均每个输出 token 只有 20 ms。先算一层 MoE 执行和读权重各需要多少，再乘上 48 层。这样可以在选 HBM、DRAM 或其他介质之前，先算出专家部分的算力、带宽和容量门槛。

### 一层 MoE 权重和计算量

LLMSys-500B-A40B [[16]](#ref-16) 的每层有 256 个 routed experts 和 1 个 shared expert。沿 @fig-moe-llmsys 自下往上看，Router 用 sigmoid score 加 correction bias 选出 16 个专家。实线把 hidden state 送到选中节点，黄色虚线则把原始 score 归一化、乘 2.5 后得到的权重送到各个乘法节点。右侧 shared expert 直接接收输入，输出绕过乘法节点，和 routed 分支相加。图中只展开 16 路中的两条。

![LLMSys-500B-A40B 的单层 MoE。黑色实线传张量，黄色虚线传混合权重。](images/moe-llmsys-layer.png){#fig-moe-llmsys width="100%"}

每个 SwiGLU 专家有两个 $6144\times2176$ 输入投影和一个 $2176\times6144$ 输出投影，共 $X=3\cdot6144\cdot2176=40{,}108{,}032$ 个矩阵权重。这个数同时决定权重容量和矩阵乘 FLOPs。

- **判断能否放下。** BF16 下每个专家占 $2X=80.22$ MB。一层存满 257 个专家需要 $257\cdot2X=20.62$ GB，Router 与运行缓冲另计。
- **估算每个 token 要算多少。** Top-16 加一个 shared expert，共执行 17 组 SwiGLU。一次乘加计 2 FLOPs，专家矩阵乘约为 $2\cdot17X=1.364$ GFLOPs/token。乘以本步处理的 token 数，就是这一层的专家计算量。

### Prefill 和 Decode 矩阵计算

Prefill 一次把 8192 个 prompt token 交给这层，Decode 则取 128 条活跃序列，每条在当前迭代提供一个 token。假定 Top-16 的分配在 256 个专家间均匀轮换，单个 routed expert 分别收到 512 行和 8 行。它的输入投影是 $[M,6144]\times[6144,2176]$，输出投影是 $[M,2176]\times[2176,6144]$，$M$ 就是它收到的行数。

以输出 tile 为 $64\times128$ 的教学 kernel 为例。输入投影的 2176 列刚好铺满 17 个列 tile。Prefill 的 512 行还能铺满 8 个行 tile，每次输入投影有 $8\times17=136$ 个完整输出 tile。Decode 的 8 行只有一个行 tile，行方向仅有 $8/64=12.5\%$ 有效。Grouped GEMM 可以把多个专家的小矩阵放进同一个 kernel，增加能同时调度的工作块。选较短的行 tile 则能减少单个专家的空算。要让同一份权重多服务几行，还得让更多 token 命中这个专家。例如按均匀轮换，要让 256 个专家各有 64 行，Decode Batch 得达到 $256\cdot64/16=1024$ 个 token。在线服务能否凑到这 Batch ，要看还有多少排队时间可用 [[17]](#ref-17)。

<iframe src="../../../00-Overview/05-Models/labs/architecture-lab.html?experiment=gemm" title="单专家矩阵乘与权重复用" style="width:100%;height:600px;border:0;display:block" loading="lazy"></iframe>

### 从 50 tokens/s 反推算力

50 tokens/s 指**单请求**速率。没有推测 Decode时，每条活跃序列每步产出一个 token，因此整个模型要平均每秒完成 50 步。先算 Batch 1，再看 128 条并发请求各自保持同样速率会怎样。后一种情况每步产出 128 个 token，服务总吞吐是 $128\times50=6400$ tokens/s。

@fig-moe-batch 从每份专家权重出发，在图上分开算计算量、读带宽和容量。每个 token 在每层执行 17 个专家，一个专家的三次矩阵乘共 $2X$ FLOPs。48 层合计 $48\times17\times2X=65.46$ GFLOPs/token。于是单请求要有 $65.46\times50=3.27$ TFLOP/s **有效专家算力**。128 条请求同时达标，要处理 6400 tokens/s，专家部分至少要提供约 419 TFLOP/s。

这笔账只覆盖 48 层 MoE 的专家矩阵乘。Attention、Router、通信和调度也在同一个生成步内。Prefill 则单独用首 token 时延倒推。例如 8192 个输入 token 经过 48 层专家共需 $8192\times65.46$ GFLOPs，约 536 TFLOPs。50 tokens/s 约束 Decode。若要为 Prefill 定算力，还需要首 token 时延目标。

![从专家矩阵权重、活跃序列数和 50 tokens/s 推出 MoE 算力、读带宽与容量。](images/moe-batch-workload.png){#fig-moe-batch width="100%"}

### 从每步读多少权重反推带宽

带宽看一整步涉及多少**不同**专家。若某层触达 $H$ 个 routed experts，加上一个 shared expert，并且每份权重每步读一次，这一层就读 $(H+1)\times80.22$ MB。将 48 层实际读量相加，再乘每秒 50 步，就得到所需有效读带宽。以下假定权重为 BF16、每层具有相同的覆盖数，不计跨步缓存命中。

| Decode 负载 | 每步读多少专家权重，48 层合计 | 50 步/s 所需读带宽 |
|---|---:|---:|
| Batch 1，每层选 16 个 routed experts | $48\times17\times80.22$ MB，约 65.46 GB | 3.27 TB/s |
| Batch 128，每层覆盖全部 routed experts | $48\times257\times80.22$ MB，约 989.55 GB | 49.48 TB/s |

为什么 Batch 128 要考虑全覆盖？如果每个 token 独立、均匀地选 16 个专家，某个专家在 128 行里一次也没被选中的概率是 $(1-16/256)^{128}$，所以期望触达 $256[1-(1-16/256)^{128}]\approx255.93$ 个 routed experts。实际路由可能集中。如果每层只触达 128 个 routed experts，加上 shared expert，每步读量约为 496.70 GB，50 步/s 需要约 24.83 TB/s。用了缓存时，只把需要从当前介质重新读取的权重算进去。

<iframe title="Batch 与专家覆盖仿真" src="../../../00-Overview/05-Models/labs/reference-model-lab.html?view=routing" loading="lazy" style="width:100%;height:470px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

算力和带宽都达标才有可能达到目标。以 Batch 128 全覆盖为例，$65.46$ GFLOPs/token 乘 128，除以每步的 $989.55$ GB，算术强度约为 **8.47 FLOPs/byte**。这里分母只算专家权重。若某个设备组能持续提供 200 TFLOP/s 和 3 TB/s，交点是 $200/3\approx66.7$ FLOPs/byte。8.47 低于交点，读权重更慢。直接拿 $989.55/3000$ 秒也能验算，一步光读权重就约 330 ms，已经超过 20 ms [[17]](#ref-17)。

### 容量和介质怎么选

上面的读量可以随路由变化，但如果要接住任意专家分配，就得为 48 层全部专家留出容量。BF16 下共 $48\times257\times80.22$ MB，约 **989.55 GB**。这是专家矩阵容量，Attention、Router、KV Cache 等还需另外留空间。多卡分片能分担容量和读取负载，设备之间再按实际路由核算 token 传输。

容量和目标读带宽先算清，再决定权重放在哪一层。若由 CPU 直接计算，就要看 DRAM 能持续送出多少字节。若由 GPU 计算而权重放在Host内存，就要同时看 DRAM 和Host到 GPU 链路，按更慢的一段估算。比如链路持续 50 GB/s，20 ms 只够传 **1 GB**，约 12 份 BF16 专家权重。Batch 1 每步就要用到 816 份专家权重，只能把绝大部分留在设备侧，或在进入这一步前预取。把专家放到容量更大的介质，解决的是能不能存，达到 50 tokens/s 还要看每一步能搬回来多少。

## 思考与小结

看一个 MoE 层，先问 Router 给每个 token 选了谁，再问这些选择叠到一个 Batch 里是什么分布。Top-k 告诉你一个 token 要算几份 FFN，按专家聚合以后才知道每份 FFN 能复用几次、谁会排队。比如参考模型的 Decode 一步只有 128 个 token，均匀路由仍接近扫遍所有 routed experts。单 token 只选 16 个专家，并不能保证这一步只搬 16 份权重。

同一条路由在训练时也决定谁收到梯度。负载均衡要防的是少数专家长期拿走大部分训练样本，同时还要给不同输入留下分工空间。这也是为什么解读一个 MoE 配置时，除了专家总数和 Top-k，还要看它怎样选专家、怎样训练 Router。

## 本节视频

视频从 token 选专家讲到路由负载，可以对照正文的 Top-1、Top-2 算例回看。

<iframe src="https://player.bilibili.com/player.html?isOutside=true&aid=113959675893393&bvid=BV17PNtekE3Y&cid=28253028746&p=1&as_wide=1&high_quality=1&danmaku=0&t=30&autoplay=0" width="100%" height="500" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>

## 参考与引用 {#moe-references}

模型结构和训练规则以论文及官方实现为准。矩阵乘的分块与带宽估算可对照文末的 NVIDIA 指南。

1. []{#ref-1}**原始论文** Jacobs、Jordan、Nowlan 和 Hinton，[Adaptive Mixtures of Local Experts](https://www2.bcs.rochester.edu/sites/robbie/jacobs.j.n.h.nc91.pdf)，Neural Computation 1991
2. []{#ref-2}**原始论文** Jordan 和 Jacobs，[Hierarchical Mixtures of Experts and the EM Algorithm](https://www.cs.toronto.edu/~fritz/absps/hme.pdf)，IJCNN 1993
3. []{#ref-3}**原始论文** Shazeer 等，[Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/html/1701.06538)，ICLR 2017
4. []{#ref-4}**原始论文** Lepikhin 等，[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/pdf/2006.16668v1)，2020
5. []{#ref-5}**原始论文** Fedus、Zoph 和 Shazeer，[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf)，JMLR 2022
6. []{#ref-6}**原始论文** Gale 等，[MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/html/2211.15841)，2022
7. []{#ref-7}**技术报告** DeepSeek-AI，[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/html/2606.19348)，2026
8. []{#ref-8}**模型卡** DeepSeek-AI，[DeepSeek-V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)、[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)、[参考推理源码，修订 314113f](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py)
9. []{#ref-9}**原始论文** Roller 等，[Hash Layers For Large Sparse Models](https://arxiv.org/html/2106.04426)，2021
10. []{#ref-10}**原始论文** Dai 等，[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://aclanthology.org/2024.acl-long.70/)，ACL 2024
11. []{#ref-11}**原始论文** Elango 等，[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/html/2601.18089)，2026
12. []{#ref-12}**技术报告** NVIDIA，[Nemotron 3.5 Super and Lightning Technical Report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)，2026
13. []{#ref-13}**开源项目** DeepSeek-AI，[Expert Parallelism Load Balancer](https://github.com/deepseek-ai/EPLB)
14. []{#ref-14}**原始论文** Zoph 等，[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/html/2202.08906)，2022
15. []{#ref-15}**原始论文** Wang 等，[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/html/2408.15664)，2024
16. []{#ref-16}**项目规范** LLMSys，[参考模型与计算规范](../../../model-spec.md)，V1.2
17. []{#ref-17}**官方文档** NVIDIA，[Matrix Multiplication Background User’s Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

<details>
<summary>配图来源与授权</summary>

- Fedus、Zoph 和 Shazeer，Switch Transformers 图 2（截取），[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Elango 等，LatentMoE 图 1（截取），[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

</details>
