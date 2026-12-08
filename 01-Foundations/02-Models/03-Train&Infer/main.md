<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 大模型生成范式 (DONE)

::: {.source-credit}
By: 管弘毅, ZOMI
:::

**为什么大模型训练时可以并行学习数十亿个 Token，而推理时却往往只能逐个 Token 生成？这种顺序依赖是否必须存在？**

先看同一段文本 A、B、C、D。训练时，A、B、C 都已经在样本里，模型可以同时用 A 预测 B、用 A B 预测 C、用 A B C 预测 D。生成时只给 A，模型要先选出第一个 Token，下一轮才能知道该用 A B 还是别的前缀。数十亿 Token 是训练在多个 batch 和多个 step 上累计处理的数据量。实际能同时算多少位置，取决于每个 batch 的形状和并行配置。

**预测多个 Token、并行计算多个 Token、一次提交多个 Token，是三件不同的事情。** MTP 可以在训练时给一个前缀布置多个预测目标。Teacher Forcing 可以在一次 forward pass 中给许多已知前缀评分。推测 Decode则可以在验证之后，一轮提交多个 Token。下文分别从概率分解、训练目标和生成依赖解释这三个动作。

## 概率建模与学习目标

自回归 LLM 用一系列下一 Token 的条件概率来描述整段文本。从这个分解出发，可以看出交叉熵在训练时究竟优化了什么。

### 从条件概率到交叉熵

令 $x_{1:T}$ 为一条待建模的序列，$c$ 为已知条件，例如 BOS 或用户输入。每步在词表 $\mathcal V$ 中定义一个归一化分布。用联合概率的链式法则展开，再对训练样本取负对数，得到自回归 LLM 的学习目标。Jurafsky 和 Martin [[1]](#ref-1) 从序列似然出发给出了这一推导。

$$
\begin{aligned}
p_\theta(x_{1:T}\mid c)&=\prod_{i=1}^{T}p_\theta(x_i\mid c,x_{<i}),\\
-\log p_\theta(x_{1:T}\mid c)&=-\sum_{i=1}^{T}\log p_\theta(x_i\mid c,x_{<i}).
\end{aligned}
$$

先算首位，再算给定首位的第二位，依次展开 $p(u,v\mid c)=p(u\mid c)p(v\mid u,c)$，便得到上式。若逐条保存长度为 $T$ 的序列概率，词表大小为 $V$ 时需要 $V^T$ 个条目。Transformer 让不同前缀共享一套参数，遇到哪个前缀，就为它计算一组 $V$ 项概率。每组条件概率都归一化，所以从最后一个位置起把所有取值逐层求和，整段序列的概率之和也为 1。

这里的 $T$ 固定。生成可变长度的文本时，EOS 表示停止。预测 EOS 依然可以利用整个可见前缀，例如远处的开头是否提出了一个尚未回答的问题。NTP 预测的是紧邻位置，能用多远的历史取决于模型的可见范围以及数据和训练。

训练时用输入位置 $t$ 的 hidden state 对下一位置计分。设 $h_t\in\mathbb R^d$ 是模型从 $c,x_{\le t}$ 得到的表示。LM Head 以 $W\in\mathbb R^{d\times V}$ 将其映射为 $z_t=h_t W$，其中 $V=|\mathcal V|$。标签取原序列的 $x_{t+1}$。设 $m_t\in\{0,1\}$ 表示该标签是否有效，且 $\sum_t m_t>0$。硬标签的词表交叉熵展开后只保留正确词项的一项。

$$
\begin{aligned}
p_t(v) &= \frac{\exp(z_{t,v})}{\sum_{u\in\mathcal V}\exp(z_{t,u})},\\
\ell_t &=-\sum_{v\in\mathcal V}\mathbf 1[v=x_{t+1}]\log p_t(v)\\
        &=\log\sum_{v\in\mathcal V}\exp(z_{t,v})-z_{t,x_{t+1}},\\
\overline{\mathcal L}_{\rm NTP}&=\frac{\sum_t m_t\ell_t}{\sum_t m_t}.
\end{aligned}
$$

对固定训练数据，最小化总负对数似然等价于最大化似然。平均损失的分母是纳入统计的标签数。原文本移位即可得到监督，所以这个过程属于自监督学习。用自然对数时，测试集的每 Token perplexity 为 $\exp(\overline{\mathcal L}_{\rm NTP})$。例如两个有效标签的概率为 $1/2$ 和 $1/4$，平均损失为 $\frac32\log 2$，PPL 为 $\sqrt 8$。跨模型比较要对齐语料、分词和有效位置，生成质量还要在目标任务上验证。

### 同一个概率模型，两种计算形态

@fig-seq-labels 将前缀、NTP 标签和未来偏移排在同一列。A 处可见 A，用 B 监督 LM Head。B 处可见 A、B，用 C 监督 LM Head。例子从已知 A 开始，EOS 之后没有监督目标。若加入 BOS 并对 A 计分，有效标签数也随之变化。

![同一序列的可见位置与两种预测偏移。实色格参与当前查询，横线表示该查询位置在该偏移下没有标签。](images/sequence-labels.png){#fig-seq-labels .lightbox fig-alt="causal visibility 矩阵与右移一位、两位的监督标签"}

Attention Mask 约束 hidden state 可读取哪些位置。Loss Mask 决定哪些标签进入交叉熵，因此屏蔽一个标签仍可能保留对应输入和 Backbone 计算。文档 packing 还需要明确两条边界规则。若样本要求文档相互独立，应阻断跨文档可见性，并屏蔽跨文档预测对。若按带分隔符的连续文本建模，则按该训练目标计分。

在 Transformers v4.57.1 [[2]](#ref-2) 中，Llama Backbone 使用 causal mask 限定可见范围，LM Head 再将选中的 hidden state 投影到词表。默认的 causal LM loss 把标签末尾补为 `ignore_index`，随后取 `labels[..., 1:]` 与原位置的 logits 对齐。PyTorch 的类别索引交叉熵 [[3]](#ref-3) 会忽略标记位置。要节省这些位置的词表投影，还需要在投影前筛选 hidden state，或者在融合算子中跳过对应行。

@fig-training-inference 上方的四个条件分布都有现成的输入。训练时把 A、B、C、D 一起送进模型。每一层的 causal mask 让位置 $t$ 只读取 $x_{\le t}$ 的上一层状态，因此同层的位置可以 Batch 计算。D 所在位置为 EOS 打分，也不会等待 C 所在位置先选出 D。这个做法称为 Teacher Forcing，模型读的是训练数据中的真实前缀。

![Teacher Forcing 与标准自回归采样。上方用一次 forward pass 计算四个已知前缀的条件分布。下方每轮把采样结果加入前缀，后续计算才能开始。](images/training-inference-paths.png){#fig-training-inference .lightbox fig-alt="真实前缀上的并行评分与生成前缀上的顺序采样"}

图的下方从 A 开始。模型先计算 $p_\theta(\cdot\mid A)$，从中选出 $\hat x_2$。如果选出 B，下一步计算 $p_\theta(\cdot\mid AB)$；如果选出 E，就应计算 $p_\theta(\cdot\mid AE)$。一般地，给定 Prompt $c$，采样和追加前缀依次执行

$$
\begin{aligned}
\hat x_{t+1}&\sim p_\theta(\cdot\mid c,\hat x_{\le t}),\\
\hat x_{\le t+1}&=(\hat x_{\le t},\hat x_{t+1}).
\end{aligned}
$$

模型在两条路径上都使用同一个条件概率。区别在于训练前缀在 forward pass 开始前就已知，生成前缀要等采样之后才成立。KV Cache 可以复用已读过的前缀计算，仍然要等下一 Token 被选出来。真实前缀和模型生成前缀的分布差异会带来 Exposure Bias。He 等 [[4]](#ref-4) 的实验还观察到某些前缀扰动能够被后续生成部分修复，误差是否扩大要看任务和采样方式。

顺序依赖成立的条件是：每一步都按标准自回归方法，从实际生成的前缀直接取样。若提前给出草稿，目标模型就能一次评分多个已知的候选前缀，再由采样规则决定能提交多少。还可以改变生成过程，让模型按块提交，或从带噪序列开始逐轮更新。下文会用这几种方式说明顺序依赖移到了哪里。

## 自回归预测

同一个前缀可以用来预测紧邻的 Token，也可以从更远的目标获得监督。本节比较 NTP 和两种 MTP 结构怎样利用这些信息。

### 从单步目标到多偏移监督

Next-Token Prediction（NTP）在每个位置拟合紧邻的条件分布。给定 A，主头预测 B。若希望 A 处的 hidden state 也为后续 C 提供学习信号，可以在主损失之外增加一个预测 $x_{t+2}$ 的分支。B 仍是主目标，对 C 的辅助梯度则经共享 Backbone 回传。Multi-Token Prediction（MTP）把这一设计扩展到多个未来偏移。

设 $K$ 为最远监督偏移，$\mathcal I_k$ 为偏移 $k$ 的有效预测位置，$y_{t,k}=x_{t+k}$。只计算有有效标签的偏移。给第 $k$ 个辅助任务设定权重 $\lambda_k$，再将各任务的损失按有效标签数归一化

$$
\begin{aligned}
\mathcal L&=\mathcal L_1+\sum_{k=2}^{K}\lambda_k\mathcal L_k,\\
\mathcal L_k&=-\frac{1}{|\mathcal I_k|}
               \sum_{t\in\mathcal I_k}\log p_{\theta,k}(y_{t,k}\mid \mathcal C_{t,k}).
\end{aligned}
$$

把两种 MTP 的训练条件代入同一个损失函数，差别就很清楚。并行 head 都读 $x_{\le t}$ 的表示。链式 head 每推进一级，就多读一个真实的中间 Token Embedding。下面写的是该 head 能用哪些信息，执行时仍复用前一级的状态。

$$
\begin{aligned}
\mathcal C_{t,k}^{\rm parallel}&=x_{\le t},\\
\mathcal C_{t,k}^{\rm sequential}&=x_{\le t+k-1}.
\end{aligned}
$$

把条件代回目标即可得到两种训练损失。记 $a_k=\lambda_k/|\mathcal I_k|$，其中 $\lambda_1=1$，只对 $\mathcal I_k$ 中的有效位置求和。

$$
\begin{aligned}
\mathcal L_{\rm par}
&=-\sum_{k=1}^{K}a_k\sum_{t\in\mathcal I_k}
   \log p_k(x_{t+k}\mid x_{\le t}),\\
\mathcal L_{\rm seq}
&=-\sum_{k=1}^{K}a_k\sum_{t\in\mathcal I_k}
   \log p_k(x_{t+k}\mid x_{\le t+k-1}).
\end{aligned}
$$

当 $k=1$ 时两者都用前缀 $x_{\le t}$。从 $k=2$ 开始，链式 head 的条件每次多推进一个位置，并行 head 的条件仍停留在同一个前缀。公式里的 $p_k$ 是第 $k$ 个预测分支，链式 head 即使和主分支看见相同的 Token，也可以用不同参数构造表示。这里用条件集合表达依赖，具体执行仍复用 Backbone 和前一级状态。

例如都从 A 出发预测 C，并行 head 要把 B 的各种可能性折进对 C 的分布，链式 head 则可以利用真实的 B。两者都会给 Backbone 增加梯度。如果将链式 head 用于生成草稿，原来由训练数据提供的 B，要换成模型刚生成的 B。

并行 MTP 中，各分支读取同一个前缀表示。Gloeckle 等 [[5]](#ref-5) 用独立 Transformer 层作为各偏移的预测模块，共享 Backbone 与 LM Head。沿 @fig-parallel-mtp-paper 中输入位置 1 的竖线向上看，Backbone 状态分到四个头，分别监督位置 2 至 5。固定一个预测头从左向右看，目标每次向前移动一个位置。这两条读图方向分别对应公式中的偏移 $k$ 和锚点 $t$。

![Gloeckle 等 [[5]](#ref-5) 的并行 MTP。](images/parallel-mtp-paper.png){#fig-parallel-mtp-paper .lightbox fig-alt="四个并行预测头从共享 Backbone 读取各位置的前缀表示"}

给定同一个前缀，若直接将各头输出的边缘分布相乘，就得到块内条件独立近似。假设两个未来位置只可能是 00 或 11，且各占一半。两个并行头即便都准确学到 0 和 1 各占一半，独立抽样仍会给 01、10 合计一半的概率。链式预测在第一个位置取 0 后，可以把第二个 0 的条件概率设为 1。

多 head 训练还涉及 logits 在显存中同时保留多久。各头可以一起物化 logits，也可以逐头完成前向与反向、释放 logits，再把累计的梯度传回共享 Backbone。后者降低多份词表张量同时驻留的峰值。

链式 MTP 让更远的预测显式依赖中间 Token。DeepSeek-V3 [[6]](#ref-6) 将上一级 hidden state 和右移后的真实 Token Embedding 分别归一化、拼接，再投影回 $d$ 维，经辅助 Transformer block 得到新的 hidden state。若用 $j\ge1$ 编号额外模块，主分支是 $h_t^{(0)}$，第 $j$ 个模块可写成

$$
\begin{aligned}
a_t^{(j)} &=\operatorname{RMSNorm}(h^{(j-1)}_t),\\
b_t^{(j)} &=\operatorname{RMSNorm}(\operatorname{Emb}(x_{t+j})),\\
u^{(j)}_t &=[a_t^{(j)};b_t^{(j)}]M_j,\\
h^{(j)}_{1:T-j} &= \operatorname{TRM}_j(u^{(j)}_{1:T-j}),\\
p_{\theta,j+1}(\cdot)&=\operatorname{softmax}(h_t^{(j)}W).
\end{aligned}
$$

这里使用行向量记法，$M_j\in\mathbb R^{2d\times d}$。$h^{(j)}_t$ 对应目标 $x_{t+j+1}$，A 的第一辅助模块读取真实 B 再预测 C。报告将每深度损失除以输入长度 $T$，再跨深度平均并乘辅助系数。@fig-mtp-paths 从下往上读。左图只做一次词表投影，中图从同一个 Backbone 状态分支，右图逐级传递 hidden state，并从侧边接入中间 Token Embedding。输入 Embedding 与输出投影各自和 Backbone 共享，辅助投影与 Transformer block 仍要付出参数和计算预算。推理可以保留主头逐 Token 生成，也可以用已输出的草稿 Token 替代真实中间 Token，为后续模块提供条件。

![NTP、并行 MTP 与链式 MTP 的三种监督结构。链式路径的虚线表示中间 Token 条件，训练取真实 Token，草稿生成取已产生的 Token。并行与链式辅助路径省略共享词表投影。根据作者草图重绘。](images/mtp-conditioning.png){#fig-mtp-paths .lightbox fig-alt="NTP 从 hidden state 预测下一位置，并行 MTP 分叉到多个偏移，链式 MTP 逐级引入中间 Token 条件"}

### 预测跨度与未来表示

拉长预测跨度会增加每个前缀的监督，但远端离散目标可能更难预测，近端和远端梯度也可能有不同效用。Aynetdinov 和 Akbik [[7]](#ref-7) 在小模型上按训练阶段调节活跃头数。@fig-mtp-curriculum-paper 的两列共用同一个训练进度轴。在三步预测示例中，正向方案把活跃头数从 1 加到 3，反向方案从 3 减到 1，因此每个偏移实际接受监督的训练阶段不同。论文的对照中，反向方案的主头表现更强，正向方案保留了自推测 Decode的收益。挑选训练日程时，需要分别量主头质量和后续草稿可用性。

![Aynetdinov 和 Akbik [[7]](#ref-7) 的正向与反向 MTP 训练日程。](images/mtp-curriculum-paper.png){#fig-mtp-curriculum-paper .lightbox fig-alt="正向训练逐阶段添加预测头，反向训练逐阶段移除"}

如果训练目标是让表示携带更远的信息，逐个预测准确的 Token 只是一个选择。比如 A 后面是 B、C、D，主 LM Head 仍然预测 B，辅助 head 可以只预测未来片段 C、D 的摘要。沿 @fig-future-summary-target 的四列看，输入前缀完全相同，变化的是监督目标。FSP-BoW 用一个 multi-hot 向量标出 C、D 是否出现，再做二元交叉熵。FSP-RevLM 用从右到左训练的 RevLM 读取真实后缀，把它的 hidden state 当训练目标，计算预测向量与目标向量的平方误差。Forward Backbone 只读前缀，真实后缀仅用于构造标签。

![Mahajan 等 [[8]](#ref-8) 对照了离散 Token 与摘要监督。FSP-BoW 预测 Token 集合，FSP-RevLM 预测 RevLM 的 hidden state。](images/future-summary-target.png){#fig-future-summary-target .lightbox fig-alt="并排比较 NTP、MTP、FSP-BoW 和 FSP-RevLM 的监督目标"}

未来监督也可以保留部分顺序信息。Zuhri 等 [[9]](#ref-9) 用排序损失学习后续 Token 的相对远近。其标准 NLP 对照显示，预测更多精确 Token 的辅助收益随任务与训练设置变化。词袋摘要、hidden state 摘要和相对次序对应不同的保留信息，也有不同的监督难度。

Apple 的 Latent Lookahead Training [[10]](#ref-10) 把前瞻放到提交前的计算过程。在选定位置，将连续 hidden state 递归写回上下文，迭代若干步后再选择下一个可见 Token。训练时，前瞻分支经词表投影接受真实未来 Token 的监督，同一锚点的隐空间更新有顺序依赖，不同锚点可以在 mask 约束下并行展开。FSP 改变预测什么，Latent Lookahead 改变何时把内部状态转成输出。后者的实验集中在规划任务及论文给出的微调设置，每多推演一步也会增加计算。以上方法都从完整前缀出发。遇到补全任务时，还可以换一种构造训练样本的方式，让模型同时利用缺口左右的信息。

## 去噪与条件预测

续写时只知道前文，补全时常常已经知道缺口两侧的内容。本节比较 MLM、Span Corruption 和 FIM 怎样构造输入与目标。

### 可见性、缺失粒度与目标

给定一段有缺口的文本，右侧内容可能比左侧更能说明缺的是什么。训练时可以从原序列构造一对样本 $(u,y)$，其中 $u$ 是模型能读到的内容，$y$ 是它要预测的内容。NTP 让模型看到前缀，去噪目标则遮住原文中的位置或片段。@fig-objective-visibility 统一用 A 至 F 标出哪些位置参与条件、哪些位置是当前目标。读到后两行时，要把原位置的可见性与实际送进模型的序列排列区分开。

![同一条 A–F 序列上的条件位置与监督目标。Span Corruption 和 FIM 虽选择同一缺失区间，但分别采用 sentinel 压缩和序列重排。根据作者草图重绘。](images/objective-visibility.png){#fig-objective-visibility .lightbox fig-alt="NTP、并行 MTP、MLM、片段破坏和 FIM 五行的可见位置及目标"}

如果任务要求恢复 C，右侧的 D 可以提供线索。令 $M$ 为选中的监督位置，$\widetilde x$ 为破坏后的输入。以逐位置 masking 为例，模型在给定 $\widetilde x$ 时对每个选中位置给出词表分布，训练代价为

$$
\mathcal L_{\rm MLM}
=-\frac{1}{|M|}\sum_{i\in M}\log p_\theta(x_i\mid \widetilde x,i),
\qquad |M|>0.
$$

BERT [[11]](#ref-11) 先抽取监督位置，再按训练策略替换或保留输入 Token。是否计入损失由监督位置决定。若 A、B、C、D、EOS 中选 B 和 D 且都替换为 `[MASK]`，两个预测位置都能读取 A、C、EOS。这个目标优化所选位置的条件分布，直接从全部位置都是 [MASK] 的序列开始生成还需要指定长度、更新顺序等决策。

Span Corruption 将缺失粒度从位置改为连续片段。T5 [[12]](#ref-12) 在输入端把每段缺失内容压成一个 sentinel，Decoder 再依次生成被移除的片段。若从样例中移除 B、C，Encoder 看到 A、`<X>`、D、EOS，Decoder 目标由 `<X>`、B、C、结束 sentinel 组成。@fig-t5-spans 的原论文示例包含两段，从下方目标序列可以看出每个 sentinel 对应哪一段。计算预算由压缩后的 Encoder 长度和重排后的 Decoder 长度共同决定。

![Raffel 等 [[12]](#ref-12) 在 T5 中使用的 Span Corruption。](images/t5-span-corruption.png){#fig-t5-spans width="75%" .lightbox fig-alt="两个缺失片段替换为 sentinel，原片段按 sentinel 顺序进入目标序列"}

Prefix LM 让输入前缀内部完全可见，生成后缀时按自回归顺序读取前缀和已生成后缀。Fill-in-the-Middle [[13]](#ref-13) 把原文中段的左右上下文用控制标记组织到生成段之前。以补 B、C 为例，把前缀 A 与后缀 D 放到输入区，随后按 B、C 的顺序生成。PSM 与 SPM 调换两段输入的先后。模型可以使用原文的右侧上下文，同时仍用重排后序列的 NTP 自回归生成中段。

UL2 [[14]](#ref-14) 用 Mixture of Denoisers 将这些学习目标组合到同一训练过程。R-Denoising 接近常规 span corruption，S-Denoising 从可见前缀续写，X-Denoising 引入较高破坏量或较长缺失片段。在同一序列上替换破坏规则，就能比较模型看见的上下文、需要恢复的目标，以及标签的长度和位置。

### 从缺失位置恢复到迭代生成

Mask-Predict [[15]](#ref-15) 将 mask 恢复变成可执行的生成过程。它先从源序列估计候选目标长度，将目标的所有位置初始化为 [MASK]。第一轮并行填充所有位置。后续轮次重新 mask 低置信度位置，在源序列和其余候选的条件下重新预测，并逐轮减少待修位置。看 @fig-mask-predict-paper 中两次重预测。$t=0$ 的候选里有两个相邻的 “completed”，第一次修正后重复消失，第二次又修正了句首和日期。黄色标的是生成下一行前要重新 mask 的位置，未标出的词仍可提供条件。对应到 A、B、B、D 这条例子，如果第三位置信度最低，下一轮就用 A、B、`[MASK]`、D 将其改为 C。

![Ghazvininejad 等 [[15]](#ref-15) 展示的 Mask-Predict 翻译轨迹。](images/mask-predict-paper.png){#fig-mask-predict-paper .lightbox fig-alt="翻译结果分三轮更新，黄色标出将在下一轮重预测的位置"}

Mask-Predict 展示了怎样利用当前候选反复修正一段文本。Masked Diffusion [[16]](#ref-16) 也会多轮更新，但它从定义好的加噪过程出发，训练模型恢复不同噪声水平的序列，再用相应的反向过程采样。

## 序列生成范式

训练目标决定模型学什么，采样过程决定如何把预测变成一段文本。本节对照逐 Token 生成、块级生成、扩散去噪和草稿验证。

### 生成粒度与轮间状态

生成依赖可以按单个位置或整个块定义。自回归模型沿前文的链式分解推进。一个如果已经知道源序列和目标长度，一种非自回归近似是让每个目标位置都只依赖共同条件 $c$，再把这些分布相乘。$c$ 也可以包含潜变量。若对该潜变量边缘化，各位置仍可能相关。

$$
p_\theta(x_{1:T}\mid c)=\prod_{t=1}^{T}p_\theta(x_t\mid c).
$$

@fig-generation-compute-shapes 用同一输出序列并排展示这些执行方式。逐 Token 采样依次扩展前缀，块级生成在块边界提交，一次性非自回归同时选择多个位置。最后一组的纵轴是更新轮次，橙色表示这一轮新恢复的位置，蓝色表示保留的候选。这个过程也可用于单个块内部，和块之间的自回归依赖可以同时存在。

![逐 Token 自回归、块级自回归、一次性并行和迭代精化。迭代路径只展示一条可能的恢复轨迹，具体方法也可以重新 mask 并修改旧候选。根据作者草图重绘。](images/generation-compute-shapes.png){#fig-generation-compute-shapes .lightbox fig-alt="前三行分别按单位置、两位置一组和整段提交，后四行展示逐轮修正的候选状态"}

在标准自回归生成中，模型用已提交前缀得到分布，选出 Token，再将其写回前缀并推进模型状态。Greedy 取概率最大的 Token。Sampling 根据分布随机抽取，temperature 缩放 logits，top-k 保留概率最高的 $k$ 项，top-p 保留达到累计概率阈值的最小候选集合，再归一化。Transformers 的生成文档 [[17]](#ref-17) 给出了这些配置的执行语义。即使下一步概率计算使用同样的 LM Head，输出选择规则发生变化时，生成序列的分布也随之变化。

在固定源输入和目标长度的条件下，一次性非自回归模型可并行选择各目标位置。Gu 等 [[18]](#ref-18) 用源 Token 的 fertility 估计每个源位置负责的目标长度，由此构造共同的条件信息。在半自回归生成中，可将 Token 分成连续块 $G_b$，先用链式法则得到组间依赖，再选择块内建模方式。Wang 等 [[19]](#ref-19) 在给定历史组的条件下对当前组的多个位置并行建模。沿 @fig-generation-dependencies 的红箭头看，顶行必须逐位置等待，中行每两个位置共享一个提交阶段，底行在已给定条件下没有目标位置间的生成依赖。

$$
p(x_{1:T}\mid c)=\prod_{b=1}^{B_g}p(G_b\mid c,G_{<b}),
$$

其中 $B_g$ 是块数，$G_{<b}$ 是当前块之前已生成的块。前一块要先提交，后一块才有条件开始。至于每个块内部是否要反复更新，则由块内模型决定。

![Wang 等 [[19]](#ref-19) 对逐 Token、分组并行与一次性并行的对照。红线表示最长依赖路径。](images/generation-dependencies-paper.png){#fig-generation-dependencies .lightbox fig-alt="逐词生成、两词一组和目标端位置并行的三种依赖路径"}

若每次提交长度为 $g$ 的块，生成 $L$ 个 Token 至少需要 $\lceil L/g\rceil$ 次块提交。块内可以一次生成全部候选，也可以反复更新，让后续轮次利用当前块的中间结果。

### Diffusion LLM 的并行去噪

自回归采样沿 Token 位置推进。Diffusion LLM 则沿噪声水平推进，每一轮都持有一份待更新的响应序列。以 LLaDA [[20]](#ref-20) 为例，在干净序列 $x_0$ 上抽取 $t$，每个目标位置独立以概率 $t$ 改成 [MASK]。令 $M$ 表示 [MASK]，第 $i$ 个位置的边缘分布是

$$
q(x_t^i\mid x_0^i)=
\begin{cases}
1-t,&x_t^i=x_0^i,\\
t,&x_t^i=M.
\end{cases}
$$

@fig-masked-diffusion-paths 上半部分画了一条加噪样本。A、C 被覆盖，B、D 仍在输入里。模型读取这份带噪序列，同时对 A、C 的原始取值评分。LLaDA 从不同噪声水平抽样，使用下面的 mask 交叉熵。$\mathbb E$ 对训练样本、$t$ 以及按该 $t$ 采样得到的 $x_t$ 求期望。

$$
\begin{aligned}
S_t &= \{i:x_t^i=M\},\\
\mathcal L_{\mathrm{diff}}
&=\mathbb E\!\left[
\frac{1}{t}\sum_{i\in S_t}
-\log p_\theta(x_0^i\mid x_t)
\right].
\end{aligned}
$$

$1/t$ 是 LLaDA 这个目标的权重。以长度 $L$ 的样本为例，给定 $t$ 平均有 $Lt$ 个监督位置，高噪声样本会出现更多交叉熵项，权重抵消了这种数量上的变化。各项仍因上下文可见性不同而有不同难度。一条训练样本可在这个 step 中只采样一个噪声水平来估计期望，无须对同一条样本逐步执行完整的采样链。

![Masked Diffusion 的训练与采样。训练时已知原文，随机覆盖位置后恢复原始 Token。采样时从全 [MASK] 的响应区开始，每轮沿用上一轮的序列。根据 LLaDA [[20]](#ref-20) 的流程绘制。](images/masked-diffusion-paths.png){#fig-masked-diffusion-paths .lightbox fig-alt="训练时 A C 被改成 mask，响应采样时先填 C，再并行填 A D，最后填 B"}

图的下半部分表示另一条路径。推理时 Prompt 固定，响应区从全 [MASK] 开始。第一轮给四个位置打分，示意采样先填入 C。第二轮读取 [MASK]、[MASK]、C、[MASK]，可以同时填入 A 和 D。第三轮根据 A、C、D 填入 B。对于最简单的随机反向步，从较高噪声 $t$ 到较低噪声 $s$ 时，仍处于 [MASK] 的位置以 $(t-s)/t$ 的概率被揭开。这个比例来自在 $t$ 被 mask 的位置中，预计到 $s$ 时有 $s/t$ 仍被 mask。实际采样器也可借助置信度选择揭开的位置，或者改写已填 Token。

因此每轮可以并行评分多个位置，多轮之间仍要等待更新后的序列。已填入一个位置也不等于应用已经收到一个可追加的 Token。比如第一轮填的是第三位，前两位尚未确定。衡量这一过程需要同时看去噪轮数、每轮评分位置以及最终提交时点。使用双向 Attention 时，如果当前段内容仍在变化，当前段的 KV 也不能像标准自回归 Decode 那样直接按位置追加复用。

Block Diffusion [[21]](#ref-21) 把块间和块内的依赖分开。当前块多轮去噪，完成后才提交，再用已完成块作为下一个块的条件。沿 @fig-block-diffusion-paper 的底行看，已完成的前缀继续保留，后面的候选区才进入下一轮更新。已完成块的 KV Cache 可以复用，块内仍要计入重复评分。Sequential Diffusion Language Models [[22]](#ref-22) 则在固定容量的候选块上选择本轮提交的连续长度。

![Arriola 等 [[21]](#ref-21) 对比了自回归、整段扩散与块扩散的采样轨迹。](images/block-diffusion-paper.png){#fig-block-diffusion-paper .lightbox fig-alt="逐词追加、整段迭代补词和保留已完成块后补下一个块的实际轨迹"}

近期设计进一步放宽了更新规则。LLaDA2.1 [[23]](#ref-23) 在填充 [MASK] 之外，还允许直接改写当前块中已经填入的 Token，两类操作分别使用置信度阈值。这使初始填充速度和后续纠错可以分开调节。扩散目标、噪声调度及采样器推导见 2.8 节，运行时调度见 14.12 节。

### 草稿生成与连续前缀提交

即使保留自回归模型，也可以把多个位置交给目标模型一起计算。推测 Decode [[24]](#ref-24) 先让草稿器给出连续候选，再用目标模型并行计算这些候选位置在各自前缀下的分布。在 @fig-speculative-prefix-commit 中，目标在给定 A、A B、A B C 的三个条件下对草稿位置打分。左到右连续接受 B、C 后，D 被拒绝，目标校正为 E。因此下一轮读到 A、B、C、E。若更早的位置被拒绝，后续草稿所依赖的前缀已经改变，只能重新起草。采用正确的接受与校正规则时，多位置验证可以保持目标自回归模型的采样分布。详细验收算法及 Runtime 实现见 14.8 节。

![一轮草稿验证。前缀 A 已提交，绿色 B、C 延续已验证路径，第三个位置用校正 Token E 替换被拒绝的 D。依据 Leviathan 等 [[24]](#ref-24) Algorithm 1 自绘。](images/speculative-prefix-commit.png){#fig-speculative-prefix-commit .lightbox fig-alt="草稿 B 和 C 被接受、D 被拒绝并校正为 E，提交后得到 A B C E"}

扩散也可以只用于起草。Uno [[25]](#ref-25) 是一个 2026 年的研究例子，由扩散分支并行提出草稿，原自回归分支负责验证。符合验收和校正采样条件时，最终样本仍服从原自回归目标分布。LLaDA 用扩散过程定义生成分布，Uno 用扩散过程提出候选，这两种方法中决定最终输出的过程不同。

| 生成路径 | 轮内评分对象 | 推进下一轮所需状态 | 输出提交单位 |
| --- | --- | --- | --- |
| 标准自回归 | 每请求一个下一位置 | 已提交 Token 与模型状态 | 一个 Token |
| 一次性非自回归 | 多个目标位置 | 可在单轮内完成目标评分 | 整个候选序列 |
| 全段 Masked Diffusion | 同一噪声水平下的多个位置 | 上一轮的带噪序列及采样进度 | 去噪完成的序列 |
| 迭代修正 | 待更新的候选位置 | 上轮候选序列及分数 | 停止修正后的序列 |
| 半自回归与块扩散 | 当前块内多个位置 | 已提交前序块及当前块状态 | 固定块或可变长子序列 |
| 推测 Decode | 草稿路径上的多个目标位置 | 通过验证的连续前缀及推进后的状态 | 接受前缀与校正或奖励 Token |

## LLMSys 模型仿真

多预测一个位置会增加多少训练成本？一次生成多个位置能省多少轮？下面用 LLMSys 参考模型的规格分别计算。

### 预测目标与监督密度

以冻结的 LLMSys 模型规范 [[26]](#ref-26) 为基准。训练样本长度 $S=8192$，全局 batch 包含 4,194,304 个输入 Token，相当于 512 条等长样本。单序列包含 BOS、EOS，不含 padding，并且没有跨文档标签。NTP 为 8191 对，MLM 用固定的 1229 个选中位置作为约 15% 的教学例子。令 $K$ 为含 NTP 的总预测跨度，则

$$
N_{\rm MTP}=\sum_{k=1}^{K}\max(S-k,0).
$$

当 $K\le S$ 时，和式为 $KS-K(K+1)/2$。$K=4$ 时共有 32,758 个监督对，是 NTP 的约 3.999 倍。每个偏移末尾有不同数量的无效位置，同一目标 Token 也可以监督多个前缀。这个倍率衡量损失拥有多少有效标签对，学习效率还要用等训练预算下的损失或下游质量衡量。

### 预测头参数、训练计算与逻辑激活

两款参考模型的隐宽均为 $d=6144$，词表分别为 248,320 和 131,072。选用一个 $d\times d$ 的无 bias 线性辅助模块，给第二偏移的 $N_{\rm score}=8190$ 行评分。这个扩展独立于基准模型，完整的 DeepSeek 式辅助 Transformer block 还需另计自身算子。设已有 LM Head 复用，前向矩阵乘按每次乘加 2 FLOPs，反向包括两个同等规模的矩阵乘，则

$$
\begin{aligned}
P_{\rm extra}&=d^2,\\
F_{\rm train,aux}&=6N_{\rm score}(d^2+dV),\\
M_{\rm logits}&=2N_{\rm score}V\ \mathrm{bytes}\quad\text{（BF16）}.
\end{aligned}
$$

| 每序列或单份权重的逻辑开销 | LLMSys-50B Dense | LLMSys-500B-A40B |
| --- | ---: | ---: |
| LM Head 参数量 | 1.526B | 0.805B |
| LM Head BF16 权重 | 2.842 GiB | 1.500 GiB |
| 单个额外偏移模块参数量 | 37.75M | 37.75M |
| 额外 BF16 logits 完整物化 | 3.788 GiB | 2.000 GiB |
| 额外前向及反向矩阵乘 | 76.83 TFLOPs | 41.43 TFLOPs |

在相同隐宽和投影行数下，Dense 的更大词表使这部分矩阵乘与 logits 容量更大。共享词表头节省的是独立的 $dV$ 权重和相关训练状态，各偏移仍需执行自己的词表投影。若 MLM 只投影 1229 个选中位置，词表评分约为其单步基线的 15%。如果先在全长投影再屏蔽损失，计算仍按全长计。CCE [[27]](#ref-27) 沿词表分块累加 log-sum-exp避免将完整 logits 写回显存，因此表中逻辑容量与运行时峰值需要分别测量。整模型训练开销还包含 Backbone 及 N-gram 路径。

### 生成粒度与理论盈亏平衡

用同样的 128 个输出位置比较顺序计算轮次。若每块为 4 个位置，一次并行生成每个块需要 32 轮，而块内做三次去噪则需 96 轮。全局迭代修正可设为三轮，依次更新 128、85、42 个位置。下表假定只在待更新位置上计算词表投影，并列出执行需要推进的状态。若实现对各轮完整张量投影，按实际评分行数重算。

| 路径 | 顺序评分轮次 | 累计评分位置 | 每次推进的状态 |
| --- | ---: | ---: | --- |
| 单 Token 自回归 | 128 | 128 | 追加一个已提交 Token |
| 一次性非自回归，长度已给定 | 1 | 128 | 形成整段候选 |
| 块级自回归，块内一次评分 | 32 | 128 | 追加当前块 |
| 块级自回归，块内三轮评分 | 96 | 384 | 更新块内状态，结束时追加当前块 |
| 全局迭代精化 | 3 | 255 | 逐轮修正整段候选 |

轮数减少可以缩短依赖链，实际耗时还取决于每轮的算子形状、评分位置和状态规模。不同生成分布的输出质量需要独立评价。同一个目标自回归模型上的推测 Decode，则可以只分析其额外轮次成本。设第 $j$ 位草稿在前序均已接受时的条件接受概率为 $p_j$，草稿长度为 $K$，每轮有一个校正或奖励 Token。足够远离 EOS 和输出上限时，

$$
\begin{aligned}
q_j &= \prod_{i=1}^j p_i,\\
\mathbb E[N] &= 1+\sum_{j=1}^{K}q_j,\\
\text{归一化吞吐倍率}&=\mathbb E[N]/c_K.
\end{aligned}
$$

$q_j$ 是本轮接受至少 $j$ 个草稿的概率，$c_K$ 是草稿、验证和提交的整轮耗时相对于单 Token 基线的比值。设各位置的条件接受概率同为 0.73，取 $K=8$，则 $\mathbb E[N]=3.486$。若整轮耗时是基线的 1.30 倍，稳态吞吐约为 2.68 倍。盈亏平衡点是 $c_K=\mathbb E[N]$。以 Batch $B$ 为例，一轮若为每个请求评分 $K+1$ 行，目标词表投影的输入就从 $B$ 行增至 $B(K+1)$ 行，$c_K$ 因此应按实际负载估计。验收机制、硬件实测和调度留在 14.8 节。

下方三个算例把数值放回结构图里。切换训练目标会改变 Backbone 和监督分支；切换参考模型或词表头共享方式会重排层组和投影路径；改变块大小、评分轮次或草稿长度会更新生成路径。接受率与耗时为教学输入。

[单独打开三组模型仿真](images/sequence-load-lab.html)

<iframe id="sequence-load-lab" src="images/sequence-load-lab.html" title="LLMSys 监督密度、训练成本和生成粒度仿真" width="100%" height="950" loading="lazy" style="display:block;border:0"></iframe>
<script>
(() => {
  const frame = document.getElementById("sequence-load-lab");
  if (!frame) return;
  window.addEventListener("message", (event) => {
    if (event.source !== frame.contentWindow || event.data?.type !== "llmsys-sequence-height") return;
    const height = event.data.height;
    if (Number.isFinite(height) && height >= 200 && height <= 5000) frame.height = height + 2;
  });
  frame.addEventListener("load", () => frame.contentWindow.postMessage("llmsys-sequence-measure", "*"));
})();
</script>

## 总结与思考

回到 A、B、C 的例子，训练时 B 在样本里，预测 C 的计算可以立即开始。生成时 B 由模型选出，C 的条件要等这一步确定。MTP 可以在 A 处增加对 C 的监督，FIM 可以把缺口右侧排到待生成片段之前，扩散模型可以一起给多个位置打分，再把填入的结果带到下一轮。推测 Decode则让自回归模型验证同一条草稿路径。几种做法分别改变了模型学什么、能看见什么、每轮能提交什么。算成本时，可以先数增加了多少词表投影，再判断省下的顺序轮次是否值得多做的验证。只有把这些变化落到具体位置和轮次，才能解释一种方法为什么有效，以及换了负载之后还会不会有收益。

## 参考与引用

以下资料对应文中的概率推导、训练目标、采样机制和工程算例。

1. []{#ref-1}**教材** [Jurafsky, D. & Martin, J. H. *Speech and Language Processing*, 2026-08-19 草稿。 第 3 章.](<https://web.stanford.edu/~jurafsky/slp3/3.pdf>) · [第 7 章](<https://web.stanford.edu/~jurafsky/slp3/7.pdf>)。
2. []{#ref-2}**源码** [Hugging Face. Transformers v4.57.1. modeling_llama.py.](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/llama/modeling_llama.py>) · [loss_utils.py](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/loss/loss_utils.py>)。
3. []{#ref-3}**官方文档** [PyTorch 2.15. CrossEntropyLoss.](<https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>)
4. []{#ref-4}**原始论文** [He, T. et al. Exposure Bias versus Self-Recovery: Are Distortions Really Incremental for Autoregressive Text Generation?. EMNLP 2021.](<https://aclanthology.org/2021.emnlp-main.415/>)
5. []{#ref-5}**原始论文** [Gloeckle, F. et al. Better & Faster Large Language Models via Multi-token Prediction. ICML 2024.](<https://arxiv.org/html/2404.19737v1>)
6. []{#ref-6}**技术报告** [DeepSeek-AI. DeepSeek-V3 Technical Report. arXiv v2. arXiv:2412.19437v2.](<https://arxiv.org/html/2412.19437v2#S2.SS2>)
7. []{#ref-7}**原始论文** [Aynetdinov, A. & Akbik, A. Pre-Training Curriculum for Multi-Token Prediction in Language Models. ACL 2025.](<https://aclanthology.org/2025.acl-long.1243/>)
8. []{#ref-8}**原始论文** [Mahajan, D. et al. Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries. arXiv:2510.14751.](<https://arxiv.org/html/2510.14751>)
9. []{#ref-9}**原始论文** [Zuhri, Z. M. K., Fuadi, E. H. & Aji, A. F. Predicting the Order of Upcoming Tokens Improves Language Modeling. ICML 2026.](<https://proceedings.mlr.press/v306/zuhri26a.html>)
10. []{#ref-10}**原始论文** [Noci, L. et al. Thinking into the Future: Latent Lookahead Training for Transformers. 2026.](<https://arxiv.org/html/2603.20219v1>)
11. []{#ref-11}**原始论文** [Devlin, J. et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.](<https://aclanthology.org/N19-1423/>)
12. []{#ref-12}**原始论文** [Raffel, C. et al. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. JMLR 2020.](<https://www.jmlr.org/papers/v21/20-074.html>)
13. []{#ref-13}**原始论文** [Bavarian, M. et al. Efficient Training of Language Models to Fill in the Middle. arXiv:2207.14255.](<https://arxiv.org/html/2207.14255>)
14. []{#ref-14}**原始论文** [Tay, Y. et al. UL2: Unifying Language Learning Paradigms. arXiv:2205.05131.](<https://arxiv.org/html/2205.05131>)
15. []{#ref-15}**原始论文** [Ghazvininejad, M. et al. Mask-Predict: Parallel Decoding of Conditional Masked Language Models. EMNLP-IJCNLP 2019.](<https://aclanthology.org/D19-1633/>)
16. []{#ref-16}**原始论文** [Sahoo, S. S. et al. Simple and Effective Masked Diffusion Language Models. NeurIPS 2024.](<https://arxiv.org/html/2406.07524>)
17. []{#ref-17}**官方文档** [Hugging Face. Generation. Transformers v4.57.1.](<https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation>)
18. []{#ref-18}**原始论文** [Gu, J. et al. Non-Autoregressive Neural Machine Translation. ICLR 2018.](<https://arxiv.org/html/1711.02281>)
19. []{#ref-19}**原始论文** [Wang, C., Zhang, J. & Chen, H. Semi-Autoregressive Neural Machine Translation. EMNLP 2018.](<https://aclanthology.org/D18-1044/>)
20. []{#ref-20}**原始论文** [Nie, S. et al. Large Language Diffusion Models. 2025.](<https://arxiv.org/html/2502.09992v3>)
21. []{#ref-21}**原始论文** [Arriola, M. et al. Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models. arXiv:2503.09573.](<https://arxiv.org/html/2503.09573>)
22. []{#ref-22}**原始论文** [Liu, Y. et al. Sequential Diffusion Language Models. arXiv v1. arXiv:2509.24007v1.](<https://arxiv.org/html/2509.24007v1>)
23. []{#ref-23}**原始论文** [InclusionAI et al. LLaDA2.1: Speeding Up Text Diffusion via Token Editing. 2026.](<https://arxiv.org/html/2602.08676v3>)
24. []{#ref-24}**原始论文** [Leviathan, Y., Kalman, M. & Matias, Y. Fast Inference from Transformers via Speculative Decoding. ICML 2023.](<https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf>)
25. []{#ref-25}**原始论文** [Sahoo, S. S. et al. Unlocking Lossless Speedups in LLMs via Discrete Diffusion. 2026.](<https://arxiv.org/abs/2609.04010>)
26. []{#ref-26}**项目规范** [LLMSys. 参考模型与计算规范 V1.2.](<../../../model-spec.md>)
27. []{#ref-27}**原始论文** [Wijmans, E. et al. Cut Your Losses in Large-Vocabulary Language Models. ICLR 2025.](<https://arxiv.org/html/2411.09009v2#S4>)

<details>
<summary>论文配图授权</summary>

Gloeckle 等图 1（上半部分）、Aynetdinov 和 Akbik 图 1、Raffel 等图 2、Ghazvininejad 等图 1、Wang 等图 1、Arriola 等图 1 均取自文中所引论文，并按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。仅裁出使用的面板。ACL 论文的授权见 [ACL Anthology](https://aclanthology.org/faq/copyright/)。

</details>
