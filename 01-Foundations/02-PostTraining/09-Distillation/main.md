<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.9 知识蒸馏与能力迁移 (DONE)

「查一下订单 17 的物流状态。」助手第一次把订单号写成数字，查询工具返回类型错误。它改用字符串重试，查到包裹已到站。同一次服务，可以留下三份不同的训练记录。

| 保存的记录 | 学生看到的内容 | 可以监督的选择 |
|---|---|---|
| 最终答复 | 「包裹已到站。」 | 怎样组织答复 |
| 成功调用 | `lookup(order_id="17")` → 已到站 → 答复 | 怎样传参、怎样引用结果 |
| 完整轨迹 | `lookup(order_id=17)` → 要求字符串 → 改参重试 → 已到站 → 答复 | 遇到哪一种错误，应当怎样改 |

失败调用可以保留在上下文中，并用掩码把它从模仿目标里排除。这样学生能读到报错，同时只为正确的重试和答复计算损失。三份记录都能从对话接口获得。**为什么只看对话就能蒸馏？如果学生犯的错与示范不同，值得再请教师为这些失败前缀打分吗？**

@fig-evolution 的前两层区分学习预测分布与学习可见行为。第三层把决定权交给学生，让它先走到实际会遇到的状态。最后两层改变教师的来源，既可以请多个专家，也可以让同一个模型多看一份解题资料。一轮训练可以同时采用这几种做法。

![从分布学习到多教师融合与自我改进](images/evolution.png){#fig-evolution width=72%}

## 知识蒸馏的基本原理与学习信号

把教师的预测用作学生的训练目标，称为知识蒸馏（Knowledge Distillation，KD）。Hinton 等人 [[1]](#ref-1) 的一个重要目标是用单个小模型承接大型模型或集成模型的预测能力。如果教师长于编程、学生长于交互，两者即便规模相当，迁移代码能力也有价值。要判断一次蒸馏能学到什么，先看学生能观察到哪些随机变量。

### 从一句回答到一个序列分布

给定问题 $x$，令 $y=(y_1,\ldots,y_L)$ 包含结束符，$s_t=(x,y_{<t})$。先考虑教师和学生共用词表。两者分别给出 $p_T(y\mid x)$ 和 $p_\theta(y\mid x)$。自回归分解把一条完整回答变成一串可监督的选择。序列蒸馏（Sequence KD）[[2]](#ref-2) 在教师给出的序列上计算

$$
\mathcal L_{\rm SeqKD}(x,y)
=-\log p_\theta(y\mid x)
=-\sum_{t=1}^L\log p_\theta(y_t\mid s_t).
$$

如果每次独立地从教师原分布抽样，且学生在教师支持集上赋予正概率，可以在期望中加减教师自己的对数概率。固定 $x$，省去条件记号，得到

$$
\begin{aligned}
\mathbb E_{y\sim p_T}[-\log p_\theta(y)]
&=-\sum_y p_T(y)\log p_T(y)
+\sum_y p_T(y)\log\frac{p_T(y)}{p_\theta(y)}\\
&=H(p_T)+D_{\rm KL}(p_T\Vert p_\theta).
\end{aligned}
$$

第一项与学生参数无关。这解释了黑盒蒸馏何以可行。只观察一次回答，学生拿到的是一个样本。反复观察不同输入下的回答，共享参数便能从相似前缀中学习可重复的选择规律。上式按序列求和，若先把每条损失除以各自长度，长短回答的相对权重也会改变。

实际接口常用贪心解码、Beam Search 或 Top-p 采样。设解码后的分布为 $q_{\rm dec}$，验证器以 $a(x,y)$ 的概率接受候选。在接受率非零时，留下的数据服从

$$
q_{\rm keep}(y\mid x)=
\frac{q_{\rm dec}(y\mid x)a(x,y)}
{\sum_{y'}q_{\rm dec}(y'\mid x)a(x,y')}.
$$

此时交叉熵分解依然成立，只需把 $p_T$ 换成 $q_{\rm keep}$。例如两条正确解法原本各占一半，其中一条总被格式检查误拒，学生就再也见不到它。若每题只保留通过者，难题还会因通过率低而在训练集中变少。

### 白盒、灰盒与黑盒

@fig-access 左边的蓝色柱子记录多个候选的概率，右边的横条记录实际输出的文本。两条路径都可以训练学生预测下一个 Token。区别在于，同一个位置上没有被选中的答案，还能否给学生提供梯度信息。

![白盒的分布监督与黑盒的序列监督](images/access.png){#fig-access width=80%}

白盒条件下可以运行教师前向，捕获 Logits、隐藏状态或层间关系。灰盒接口有时只返回前 $K$ 项对数概率，或只提供已采样 Token 的分数。黑盒接口可能只给出可见文本和工具事件。接口若不能对任意给定的前缀打分，拿到教师自己生成时的 Logprobs，也无法直接监督学生走出的另一条路径。

特征蒸馏（Feature KD）进一步约束中间表示。设学生第 $\ell$ 层第 $i$ 个位置的行向量为 $h^S_{\ell,i}$，对应教师层为 $m(\ell)$，用投影 $W_\ell\in\mathbb R^{d_S\times d_T}$ 补齐宽度。在对齐位置集合 $\mathcal I$ 上可取

$$
\mathcal L_{\rm feat}=\frac1{|\mathcal I|}
\sum_{(\ell,i)\in\mathcal I}
\left\|h^S_{\ell,i}W_\ell-\operatorname{sg}(h^T_{m(\ell),i})\right\|_2^2.
$$

$\operatorname{sg}$ 表示停止梯度。投影能改变维度，无法替我们确认两层表示的语义是否相近。深度不同可以按相对层深选取锚点，再用留出集比较仅对齐输出和加入特征约束的效果。若两个模型的表示坐标相差较大，还可以比较位置间的相似度矩阵，但长度为 $L$ 的稠密关系矩阵已有 $L^2$ 项。

### 温度怎样改变梯度

在同一前缀上，设教师与学生的 Logits 分别为 $u,z$。硬标签只指定一个目标，软目标保留各候选的相对可信度。经典 Logit KD [[1]](#ref-1) 令 $p^\tau=\operatorname{softmax}(u/\tau)$、$q^\tau=\operatorname{softmax}(z/\tau)$，其中 $\tau>0$。对每个有效位置计算

$$
\mathcal L_{\rm KD}=\tau^2 D_{\rm KL}(p^\tau\Vert q^\tau),\qquad
\mathcal L=\alpha\mathcal L_{\rm SFT}+(1-\alpha)\mathcal L_{\rm KD},\quad 0\le\alpha\le1.
$$

硬标签项通常在温度 1 上计算。利用 $\partial\log q_i^\tau/\partial z_j=(\mathbf 1_{i=j}-q_j^\tau)/\tau$，求和后有

$$
\frac{\partial\mathcal L_{\rm KD}}{\partial z_j}
=\tau(q_j^\tau-p_j^\tau).
$$

为什么要乘 $\tau^2$？高温下 $q_j^\tau\approx 1/V+(z_j-\bar z)/(V\tau)$，教师同理。原始 KL 求导带来一个 $1/\tau$，两组概率相减又给出一个 $1/\tau$。乘回平方后，梯度趋近两组中心化 Logits 之差除以词表大小 $V$。这是高温近似，不能保证所有温度的梯度范数恒定。

把三个候选依次理解为重试、追问和直接回答。教师给出 $(4,3,0)$，学生给出 $(3,1,0)$。温度从 1 升到 2，教师给「追问」的概率从 26.54% 上升到 34.82%。实验中的正向 KL 从 0.09546 降到 0.04467，乘回温度平方后却升到 0.1787。比较训练日志前，要先知道其中记录的是哪一个量。

<iframe src="images/kd.html#temp" title="温度、软目标与双向 KL" style="width:100%;height:740px;border:0;display:block"></iframe>

### 同一前缀上的硬目标与软目标 {#prefix-target}

考虑学生拆解 24 的一步，词表只保留四个候选 Token。设学生当前位置的未归一化分数为 $z$，概率为 $p_S=\mathrm{softmax}(z)$，目标分布为 $q$。将 $\log p_S(i)=z_i-\log\sum_j e^{z_j}$ 代入交叉熵，并用 $\sum_i q_i=1$，得到

$$
\begin{gathered}
\mathcal L=-\sum_i q_i z_i+\log\sum_j e^{z_j}, \\
 \frac{\partial\mathcal L}{\partial z_i}=p_S(i)-q_i.
\end{gathered}
$$

在下面的实验中，学生写到「24 = 20 +」。硬目标只保留教师首选的 4，软目标保留四项概率。两者从同一个学生分布出发，每步把 $z$ 减去梯度的 0.5 倍。横轴是更新步数，纵轴统一用教师到学生的 KL。把滑条推到 40 步，再切换到学生已经写错的前缀，看教师希望学生如何续写。

<iframe src="images/prefix-target.html" title="相同学生前缀上的硬目标与软目标" style="width:100%;height:780px;border:0;display:block"></iframe>

在第一个前缀上，硬目标把 4 的概率从 38% 推到 96.2%，已经超过教师的 65%，因此相对教师的 KL 会先降后升。软目标最终给 4 约 64.7%，还给 3 保留约 22.5%。知道教师把多少概率分给其他选项，与确信首选答案正确，是两种不同的训练要求。这里仅更新一个位置的四个分数，不能用 KL 的下降代替解题正确率。

切到「24 = 20 + 3。」后，教师把较高概率分给「等等」和「核对」。这个位置学到的是出错后如何恢复。只训练正确示范时，学生可能从未在这个前缀上收到反馈。实验中的两个前缀各自独立，真实 LLM 的不同位置则共享模型参数。

### Forward KL 与 Reverse KL

令 $p$ 为教师、$q$ 为学生。正向 KL 用教师概率加权，反向 KL 用学生概率加权。沿用上面的例子，把学生第三项 Logit 拉到 6，观察学生把大量概率分给教师几乎排除的动作时，哪一项增长更快。

$$
D_{\rm KL}(p\Vert q)=\sum_i p_i\log\frac{p_i}{q_i},\qquad
D_{\rm KL}(q\Vert p)=\sum_i q_i\log\frac{q_i}{p_i}.
$$

@fig-modes 是 MiniLLM [[3]](#ref-3) 的受限拟合实验。蓝色目标密度有三个峰，学生只能用一个高斯分布。正向 KL 的橙色虚线展宽，给两个小峰也留出概率。反向 KL 的绿色虚线集中在最高峰附近，避免在峰间低密度区域放置较多概率。这里横轴是连续变量，纵轴是概率密度，不能把曲线高度直接解释成重试的概率。

![单高斯拟合多峰混合分布时的两种选择，Gu 等，[图 2][original-1]](images/toy2.svg){#fig-modes width=78%}

如果学生能够精确表达教师，两种目标都在 $q=p$ 处取得最小值。覆盖与择峰取决于分布形状和学生容量。另一种选择是令 $m=\beta p+(1-\beta)q$，使用广义 Jensen–Shannon 散度 [[4]](#ref-4)

$$
J_\beta(p,q)=\beta D_{\rm KL}(p\Vert m)+(1-\beta)D_{\rm KL}(q\Vert m).
$$

在共同正支持上，$\beta\to0$ 时 $J_\beta/\beta$ 趋近正向 KL，$\beta\to1$ 时 $J_\beta/(1-\beta)$ 趋近反向 KL。未归一化的 $J_\beta$ 在两个端点都为零。实现里把混合权重直接设成端点容易让损失消失。

## 黑盒蒸馏与推理能力迁移

回到订单查询。决定学生能否学会重试的第一步，是在生成训练数据时保留足够的信息。仅有最终回答，损失函数里就没有一个位置要求学生修正参数。

### 从任务设计到拒绝采样

@fig-transfer 中间三支可以来自同一次交互。Response Distillation 保存可交付的回答，Reasoning Distillation 保留可读的推导与检查，Agent Trajectory Distillation 还要保存动作和环境返回的先后次序。若进一步让教师设计任务、构造约束与反例，指令蒸馏（Instruction Distillation）就连输入分布也一起改变了。

![授权任务、三类教师输出与学生训练之间的验证环节](images/transfer.png){#fig-transfer width=78%}

橙色框的任务随监督对象变化。代码可以运行单元测试，数学可以回代，工具调用还需要在同一环境快照中回放。若教师提供的是候选排序，偏好蒸馏要保留同题的两个回答、判断准则和胜负关系。只训练胜者会丢掉「它比谁好、好在哪里」这一层信息。

| 迁移目标 | 应保留的可观察信息 | 留出集怎样检验 |
|---|---|---|
| 指令遵循与表达 | 约束、回答、格式及翻译对 | 变换表述后检查格式与语义 |
| 数学与复杂推理 | 分解、反例、纠错、最终答案 | 换数字、换条件，分开核对步骤与答案 |
| 代码生成 | 接口约定、代码、测试反馈 | 隐藏测试及边界输入 |
| 偏好判断 | 同题候选与相对评价 | 随机交换位置后复核一致性 |
| Agent 操作 | 动作、参数、观察与终止条件 | 注入新报错，统计恢复率和调用次数 |
| 多模态理解 | 图像或视频、描述、区域与时间戳 | 替换视觉证据后检查答案是否跟随改变 |

假设每题独立采样 4 次，每次通过率 25%，至少得到一条合格轨迹的概率为 $1-0.75^4=68.36\%$。若总是生成四条、每题最多留一条，平均每条保留轨迹消耗约 $4/0.6836=5.85$ 次生成。相似采样的错误可能高度相关，应记录按题统计的实际通过率、重复率和生成长度。

数据准备还要核对教师服务、数据和输出各自允许的用途，移除敏感字段，按任务来源去重，并在生成变体前隔离评测题。大规模查询有可能被用于模型提取。即使行为模仿成功，普通文本接口也没有提供权重、隐藏状态或一份可逆的内部计算记录。

### 推理文本提供了哪些额外标签

以 $17\times24$ 为例。「408」只给出结果，写成 $17\times(20+4)=340+68=408$，学生还能学习拆分、部分积与合并。Hsieh 等人 [[5]](#ref-5) 在 Distilling Step-by-Step! 中用不同任务前缀分别要求预测标签和生成解释，使解释成为辅助任务。推断时可以只请求标签，部署成本便不必包括每次生成完整解释的开销。

@fig-step 上方从少量示例引出解释，下方把同一输入配上两种任务前缀。预测标签时只对标签计算损失，生成解释时才需要逐字复现理由。若把解释和答案直接串成一条序列，预测答案时可见的前缀也随之改变。

![标签预测与解释生成如何共享一个学生，Hsieh 等，[图 2][original-2]](images/framework.png){#fig-step}

DeepSeek-R1 技术报告 [[6]](#ref-6) 采用另一种设计。约 60 万条推理样本与 20 万条非推理样本一起用于六个 Qwen、Llama 系列 Dense 学生的 SFT。学生学习写出整理过的解题轨迹。固定到 32B 规模，[报告 v2 表 16](https://arxiv.org/html/2501.12948v2) 中 DeepSeek-R1-Distill-Qwen-32B 的 AIME 2024 pass@1 为 72.6%，直接做 RL 的 Qwen2.5-32B-Zero 为 47.0%，相差 25.6 个百分点。两组接触到的解法、奖励和训练预算不同，这组结果只能比较报告中的两套配方。

### 回答像教师，任务就做对了吗

Gudibande 等人 [[7]](#ref-7) 的实验给出了另一面。@fig-imitation 左图中，随着模仿数据增加，人工认为 13B 学生输出不逊于 ChatGPT 的比例维持在约七成。中图用同一数据量横轴，Natural Questions 三样本问答准确率却从约 20% 降到约 14%。右图改用模型规模作横轴，不能接着中图读成训练进度。

![人工偏好、事实问答与模型规模，Gudibande 等，[图 1][original-3]](images/imitation.png){#fig-imitation}

回到订单查询，一句流畅的「包裹已到站」可能完全没有查询依据。留出测试应当更换订单和物流状态，先查调用记录，再比对返回值和答复。对于推理任务，也应把步骤可验证性和最终正确率分开。生成的解释只能说明模型写了什么，无法完整还原内部计算。

2026 年 2 月，Anthropic 在报告 [[8]](#ref-8) 中指称 DeepSeek、Moonshot 和 MiniMax 通过合计超过 1600 万次交互获取 Claude 输出用于蒸馏。这是该公司的指控。调用记录本身无法给出某个公开模型的训练配方、样本占比或能力来源。

## On-Policy Distillation 与分布偏移

教师示范里总能正确填写参数，学生部署时却可能先写错一次。此后它需要解决的问题已经从「如何调用」变成「怎样读懂报错并恢复」。增加同一种成功示范的数量，未必能覆盖这个新问题。

### 谁生成前缀，谁给出监督

@fig-prefixes 上方蓝色轨迹在 $A$ 后接 $B$，学生却可能写出 $B'$。在 Teacher Forcing 下，即便学生本次预测错了，下一次训练输入仍是数据里的 $B$。这种训练与自由生成时接触不同历史的现象通常称为 Exposure Bias。多步累积后，前缀访问频率的变化构成一种分布偏移（Distribution Shift）。

![固定教师轨迹与学生自采样轨迹上的逐位置监督](images/prefixes.png){#fig-prefixes}

下半部的绿线由学生采样，蓝色虚线表示教师读取这些前缀后重新预测。例如对 $B'$ 后面的状态，教师给「改为字符串再试」较大权重。只要能读取完整轨迹，因果掩码就允许教师用一次并行前向给多个位置打分。学生生成仍需逐步解码，环境交互也必须遵守时间顺序。

@fig-acc 直接度量了生成过程中与教师的偏差。MiniLLM [[3]](#ref-3) 在 Dolly 测试集上以 GPT-2-1.5B 为教师、GPT-2-125M 为学生，每个提示采样 10 次。横轴是生成长度，纵轴 ExAccErr 比较学生自由生成与沿教师前缀生成时相对教师的累计误差。到约 250 个 Token，红线在 22% 附近，橙色 KD 曲线已超过 40%。这个百分数衡量额外误差，不能当作工具调用失败率。

![不同生成长度下的累计额外误差，Gu 等，[图 6][original-4]](images/acc.svg){#fig-acc width=78%}

订单场景还要区分一次偏离和持续偏离。设每步以概率 $e$ 离开正常状态，偏离后以概率 $r$ 恢复，$d_t$ 表示走完第 $t$ 步仍处于偏离状态的概率，$d_0=0$。

$$
d_{t+1}=e(1-d_t)+(1-r)d_t,\qquad
d_t=\frac{e}{e+r}\left[1-(1-e-r)^t\right]\quad(e+r>0).
$$

取 $e=2\%$、$r=10\%$，64 步内至少偏离一次的概率为 72.55%，**第 64 步仍处于偏离状态的概率为 16.66%**。若每次预测都有效，第 $t$ 个动作看到的是前一步的状态，故全程偏离前缀的期望占比为 $\sum_{t=0}^{63}d_t/64=14.50\%$。等长的正常示范与在线轨迹各占一半时，绿色曲线读作 7.25%。真实批次应按有效动作掩码汇总偏离位置数和总位置数。

<iframe src="images/kd.html#drift" title="前缀偏移、恢复与混合采样" style="width:100%;height:800px;border:0;display:block"></iframe>

### 从序列 KL 到 MiniLLM

把整条轨迹的概率比展开成逐步概率比，再对每一个前缀做条件期望。对拥有共同事件空间、包含终止条件的两个策略 $P,Q$，链式法则给出

$$
\begin{aligned}
D_{\rm KL}(P\Vert Q)
&=\mathbb E_{y\sim P}\sum_t\log\frac{P(y_t\mid s_t)}{Q(y_t\mid s_t)}\\
&=\sum_t\mathbb E_{s_t\sim d_P^t}
D_{\rm KL}(P(\cdot\mid s_t)\Vert Q(\cdot\mid s_t)).
\end{aligned}
$$

其中 $d_P^t$ 含尚未结束的前缀质量。正向序列 KL 由教师访问的状态加权，反向序列 KL 则由学生访问的状态加权。把局部散度反过来却仍只读取教师轨迹，就漏掉了这个访问分布的变化。

MiniLLM [[3]](#ref-3) 从反向序列 KL 出发。令 $P=p_\theta$、$Q=p_T$，定义 $r_t=\log p_T(y_t\mid s_t)-\log p_\theta(y_t\mid s_t)$。在教师固定、按学生原策略采样的条件下，对轨迹概率与对数比同时求导。利用 $\mathbb E_{p_\theta}\nabla\log p_\theta=0$，并去掉与当前动作无关的过去项，可以写成

$$
\nabla_\theta D_{\rm KL}(p_\theta\Vert p_T)=
-\mathbb E_{y\sim p_\theta}\sum_t
\nabla_\theta\log p_\theta(y_t\mid s_t)
\underbrace{\sum_{j=t}^L r_j}_{\text{当前选择及其后续影响}}.
$$

第一步的工具参数写错，可能让后面几十步都在处理报错。上式会把未来的差异传回这一步。MiniLLM 将单步项和后续项分开处理，并研究教师混合采样、长度归一化等稳定化手段。工程上也可仅用当前 Token 的对数概率差作局部优势 [[9]](#ref-9)，这样无需等待远期信号，但更新含义随之改变。

### GKD 怎样组合轨迹与散度

GKD（Generalized Knowledge Distillation）[[4]](#ref-4) 将两个选择分开。以概率 $\lambda$ 使用当前学生采样的序列，其余来自固定数据。令 $\theta^-$ 为生成本批轨迹的参数快照，可将一次更新写成

$$
\begin{aligned}
\mu_\lambda(\cdot\mid x)&=(1-\lambda)q_{\rm data}(\cdot\mid x)
+\lambda p_{\theta^-}(\cdot\mid x),\\
\mathcal L_{\rm KD}&=\mathbb E_{x\sim\mathcal D,\ y\sim\mu_\lambda}
\left[\sum_{t=1}^L D\big(p_T(\cdot\mid s_t),p_\theta(\cdot\mid s_t)\big)\right].
\end{aligned}
$$

$\lambda=0$ 对应固定轨迹，$\lambda=1$ 且及时刷新学生时对应 On-Policy，中间是混合训练。$D$ 可以是正向 KL、反向 KL 或广义 JS。按这种写法，每次更新把采到的前缀视作常量。即使局部选择反向 KL，也没有自动包含上一式中动作改变未来状态的梯度。若生成副本滞后，或使用截断采样，实际的 $\mu_\lambda$ 还要按真实采样器修正。

@fig-gkd 给出了 GKD 论文 [[4]](#ref-4) 图 1 的实测对照。横轴从 T5-Small 到 T5-Large，三个面板分别读 ROUGE-2、BLEU 与带计算器的准确率。绿色曲线在三个任务上都高于浅蓝色 Seq KD。即使固定学生规模，GKD 与 Seq KD 也同时换了轨迹来源和监督目标。这里比较的是整套方法。

![XSum、WMT 与 GSM8K 上的学生规模和蒸馏方法，Agarwal 等，ICLR 2024，[图 1][original-5]](images/gkd.png){#fig-gkd}

只改变轨迹来源，可以沿 @fig-gkd7 最左列从下向上读。Agarwal 等人 [[4]](#ref-4) 固定 T5-XL 教师、T5-Base 学生和正向 KL，学生轨迹占比从 0% 增到 50%、100% 时，GSM8K 准确率依次为 4.7%、6.8%、8.8%。最右列固定反向 KL，三档为 5.7%、6.9%、8.0%。在这个任务上，两种散度下增加学生轨迹都带来了改善。

![固定师生规模后，纵向比较学生轨迹占比，横向比较散度，Agarwal 等，[图 7][original-6]](images/gkd7.png){#fig-gkd7 width=65%}

### 订单查询中的纠错示范与学生自采样

用一个能枚举全部动作的小型工具环境检验同样的问题。学生由五组独立的 Softmax 参数组成，分别决定首次调用、三类报错后的重试和最终答复。首调可以传正确字符串、误传数字或使用旧字段，初始 Logits 为 $(0,0.2,-0.2)$。三种重试动作是转换类型、改字段名和原样重发。答复可以照抄返回值或给出无效答复。后四组参数从零开始，最多重试一次。

固定环境版本 v1，训练订单为 1 至 120，测试订单为 1001 至 1300。合法请求遇到 5 的倍数订单时首次超时，重发可成功。工具把类型错误、字段改名和超时映射到三个错误码。测试时另对每种故障单独注入，观察在相同故障下各组能否恢复。这里留出的是订单实例，错误码含义已知，实验不检验理解全新报错文本的能力。

| 组别 | 首调与纠错前缀 | 学生的预测目标 |
|---|---|---|
| A 最终回答 | 直接给定正确工具返回 | 只学答复 |
| B 成功轨迹 | 保存一次即成功的教师调用 | 正确调用和答复 |
| C 离线纠错 | 固定交替注入类型与字段错误，每第五单改为超时 | 正确首调、相应修复与答复的硬标签 |
| D 在线软目标 | 学生采样首次动作，工具返回实际结果 | 教师为首调、遇到的重试及答复位置打分 |
| E 固定软目标 | 沿用 C 的固定纠错前缀 | 与 D 完全相同的教师分布和损失 |

各组以步长 0.12 做逐位置交叉熵更新。软教师给正确动作 94% 的概率，其余均分。失败的首调只用于构造上下文，首调目标始终指向正确参数。D 只在首调采样，后面的修复和答复由教师指导，属于局部在线采样。启动 12 个固定种子对 D 取平均，其他组确定性更新。评测枚举动作概率，任务成功要求工具最终成功且答复正确。恢复率以首次失败为分母，每次成功的调用数则用所有请求消耗的调用总数除以成功任务数。

为比较总成本，给学生每次更新、一次教师评分、一次学生采样、一次工具调用各记 1 单位，生成一项硬标签记 2 单位。B 筛掉的超时调用也计生成和工具成本。下图横轴累加这四类开销。每个有效位置独立计费，固定前缀不另计在线采样费。这是用于比较的教学价格，实际接入时可替换成各环节的实测单价。

<iframe src="images/recovery.html" title="五种订单查询训练方式的成本与成功率" style="width:100%;height:870px;border:0;display:block"></iframe>

总成本上限为 1000 时，A 在拿到正确结果后有 98.72% 的概率能答对，端到端却只有 50.22%。B 把首次成功率从 26.31% 提到 76.24%，失败后的恢复率仍是随机选择的 33.33%。C 见过三类错误，恢复率提高到 73.18%，每次成功平均消耗 1.41 次调用。

把表格切到 360 次学生更新，A 至 E 的任务成功率依次为 50.27%、82.87%、91.30%、85.74% 和 86.51%。比较 C 和 D 会混入软硬目标差异。比较 D 和 E，在线组在相同更新数下低 0.77 个百分点，在总成本 1000 时也低于固定组（85.14% 对 86.81%）。检查字段改名一项，学生学会正确首调后，很少再触发旧字段错误，固定轨迹却一直在练习它。这个差距来自特定的错误注入与训练设置，不能据此给两种方法排出普遍优劣。

### 把轨迹变成训练张量

设输入为完整对话，模型返回形状 $[B,L,V]$ 的 Logits。位置 $t$ 预测的是 $t+1$ 的 Token。因而需要把输出末位裁掉，把目标掩码首位裁掉。下例计算固定前缀上的正向蒸馏损失，要求两端词表、模板和 Token 位置一致。调用方应将教师设为评估模式，在无梯度上下文中完成教师前向。

~~~python
import torch
import torch.nn.functional as F

def forward_kd(student, teacher, ids, action_mask, tau=2., alpha=0.2):
    valid = action_mask[:, 1:].bool()
    if not valid.any():
        raise ValueError("empty action batch")
    z = student[:, :-1][valid].float()
    u = teacher.detach()[:, :-1][valid].float()
    log_q = F.log_softmax(z / tau, dim=-1)
    log_p = F.log_softmax(u / tau, dim=-1)
    kd = F.kl_div(log_q, log_p, log_target=True,
                  reduction="batchmean") * tau**2
    if alpha == 0:
        return kd
    ce = F.cross_entropy(z, ids[:, 1:][valid])
    return alpha * ce + (1 - alpha) * kd
~~~

筛选后第一维是有效动作 Token 数，因而这里按 Token 平均。工具返回的报错要留在上下文里，掩码却应为零，否则学生会被要求自己编造环境响应。离线合格示范可以混入硬标签项。学生刚采到的失败动作若没有通过验证，应令上例的 $\alpha=0$，或另取独立示范计算硬标签项。

当词表很大时，直接展开两份 FP32 概率张量会占用大量显存。实际训练可沿位置分块，累加损失分子与有效 Token 数后统一归一化。分布式场景还要跨分片计算正确的归一化常数。NeMo RL 的算法说明 [[10]](#ref-10) 给出了在线采样、教师打分和学生更新的实现接口。

## 多教师蒸馏与模型自我改进

同一条任务链可能先要读图，再要写程序，最后还要根据程序输出修正答案。选谁提供监督，既会改变目标分布，也决定一条轨迹要经过多少次教师前向。

### 多教师路由与能力融合

MiMo-V2-Flash [[11]](#ref-11) 把教师选择放在任务层。@fig-routing 从左向右依次是通用 SFT、分领域强化训练和多教师在线蒸馏（MOPD）。搜索、代码、数学等教师分别训练。进入第三阶段，学生生成回答，按题目所属领域选择教师，教师在这条回答上逐位置打分。若把订单查询路由给工具教师，数学教师无需再读一遍相同的轨迹。

![从共同起点训练领域教师，再按任务监督学生，MiMo-V2-Flash [图 3][original-7]](images/mimo.png){#fig-routing}

记题目所属领域为 $k(x)$。对学生实际采到的动作 $y_t$，报告式（8）的局部优势为

$$
\hat A_t^{\rm MOPD}=\operatorname{sg}\!\left[
\log p_{T_{k(x)}}(y_t\mid s_t)-\log p_\theta(y_t\mid s_t)\right].
$$

若教师给「改参数后重试」的概率是 0.6，学生只给 0.2，采到该动作时优势就是 $\ln 3$。它能指导这一步，却无法保证最终查到正确订单。报告还引入结果奖励模型（ORM）给出的优势，并对生成策略与更新策略之间的概率比做区间筛选。

@fig-mopd 中深灰线只用结果奖励，浅灰线只用蒸馏，橙线合用两者。左侧 AIME 2025 上，两条蒸馏曲线后段接近且多次交叉。右侧 LiveCodeBench 上，橙线前期一度低于浅灰线，末段升到约 84%，浅灰线约 81%。只看最后一个点会遗漏这种训练动态。

![在数学与代码任务上加入结果奖励的影响，MiMo-V2-Flash [图 6][original-8]](images/mopd.png){#fig-mopd}

Nemotron 3.5 Super 的 MOPD 第一阶段配置 [[12]](#ref-12) 进一步区分了题目比例和服务资源。没有专家负责的环境路由到自锚定教师，即本阶段开始时冻结的学生。表中节点数对应教师服务，不含学生训练节点。

| 任务域与提示占比 | 教师节点数 | 自锚定回退 |
|---|---:|---|
| Agentic 35% | 16 | 第一阶段由专家评分，第二阶段转自锚定 |
| 推理 25% | 8 | 第二阶段同样转自锚定 |
| 对齐 20% | 4 | 指派给对齐教师 |
| 视觉工具使用 15% | 4 | 指派给视觉教师 |
| 自锚定 5% | 2 | 接收未分配给专家的环境 |

Agentic 与推理的题数比是 1.4，节点数比却是 2。容量规划还需要各域轨迹长度、教师吞吐与负载峰值。对于多轮查询，长工具返回即使不参与损失，也消耗教师的上下文处理能力。

### 同一前缀上的多教师融合

另一种需求是让代码教师和工具教师同时评价某次调用。前者关注参数类型，后者关注是否允许重试。只有当两者在同一状态上评价相同事件时，才需要把分布合在一起。

对学生访问的状态 $s$，设非负权重 $w_k(s)$ 之和为 1。令 $p_k=p_{T_k}(\cdot\mid s)$、$q=p_\theta(\cdot\mid s)$，则固定本轮前缀与权重时的加权目标为

$$
\mathcal L_{\rm multi}=\mathbb E_{s\sim d_\theta}
\sum_{k=1}^K w_k(s)D(p_k,q).
$$

若各教师在同一事件空间打分，且本次更新固定路由权重，令 $\bar p=\sum_k w_kp_k$，展开对数可得

$$
\sum_k w_k D_{\rm KL}(p_k\Vert q)
=D_{\rm KL}(\bar p\Vert q)+\sum_k w_kD_{\rm KL}(p_k\Vert\bar p).
$$

第二项量化教师分歧，与学生参数无关。正向 KL 可以先混合概率再训练。若换成 $\sum_k w_kD_{\rm KL}(q\Vert p_k)$，最优自由分布正比于 $\prod_k p_k^{w_k}$。例如两位等权教师对重试给出 0.9 和 0.4，算术平均为 0.65，归一化几何平均约为 0.710。直接平均 Logits 再做 Softmax 得到的是后一种结果。一位教师若因截断给正确动作置零，几何平均会把它一并排除。



### 同一个模型为何能教自己

离线自蒸馏可以让旧检查点多次作答，由测试或验证器选出成功样本，再让下一版模型拟合这些轨迹。另一种办法把额外信息只提供给教师。@fig-privileged 中，学生只看到原始问题，教师还看到参考解法。两边读取同一段学生已生成的文本，在相同预测位置比较

$$
p_T=p_{\bar\theta}(\cdot\mid s_t,z),\qquad
p_S=p_\theta(\cdot\mid s_t).
$$

![学生生成前缀，教师借助参考解法重新打分，Zhao 等，[图 1][original-9]](images/opsd.svg){#fig-privileged}

在 OPSD [[13]](#ref-13) 中，学生自主生成，教师借助解题资料评价其选择。$\bar\theta$ 可以取停止梯度的当前参数或固定快照。若输入、参数和确定性前向完全一样，两个分布相同，KL 与匹配点梯度都为零。额外上下文改变了条件分布，才使同一套权重有机会给出不同的目标。

SDFT [[14]](#ref-14) 让教师在上下文中看到示范，研究学习新技能时如何保留原有能力。SDPO [[15]](#ref-15) 将环境提供的丰富反馈交回模型，例如哪一行测试失败，让模型据此重新评价先前生成的 Token。两者都要检查教师拿到的信息是否可靠。失败日志若只说超时，教师未必能定位算法错误。

@fig-sdpo 把计算量限定为生成次数。用 Qwen3-8B 在 LiveCodeBench v6 上比较时，绿色 SDPO 曲线用约四分之一的生成次数就达到了蓝色 GRPO 曲线的最终准确率。回到订单工具，带有「期望字符串，实际为整数」的环境反馈可以帮助教师评价具体参数，单个失败标记则无法区分参数错误与超时。额外读取诊断和教师前向的代价仍要单算。

![Qwen3-8B 在 LiveCodeBench v6 上达到 GRPO 终点准确率所需的生成次数约为四分之一，Hübotter 等，[图 1][original-10]](images/sdpo.svg){#fig-sdpo width=72%}

特权信息蒸馏 [[16]](#ref-16) 还有一个统计边界。固定 $s$，以正向 KL 对各种 $z$ 取期望，沿用多教师分解，最优学生是 $\mathbb E_{z\mid s}p_T(\cdot\mid s,z)$。如果 $z$ 是可复用的参数类型规则，学生有机会学会规则。如果 $z$ 是刚刚变化的物流状态，学生只能学习何时去查，无法从旧订单中推断一条尚未发生的更新。评测要移除特权信息，同时追踪旧任务成功率、输出多样性和新环境下的恢复率，防止错误被反复放大或原有技能被遗忘。

## 跨架构与多模态能力迁移

只要双方能在同一问题上产生可比较的结果，教师与学生就不必共享内部结构。真正需要对齐的是事件的含义。它可以是下一段文本、图中的同一区域，也可以是一段连续生成过程的终点。

### 从 MoE 到 Dense，哪些信息可以带走

@fig-architectures 第一行把 MoE 输出交给 Dense 学生。教师本次激活了哪些专家，会影响输出分布，但学生完全可以用一组共享的 FFN 权重近似同一函数。若只监督最终概率，学生获得的是专家组合后的行为，无法据此唯一还原每位专家的分工。

![跨架构迁移时可比较的输出、特征与生成轨迹](images/architectures.png){#fig-architectures width=86%}

反过来用 Dense 初始化 MoE 时，多个专家若从相同权重出发又总收到相同输入，就缺少产生分工的条件。需要另外检查路由、各专家接收的 Token 数和负载均衡。两个 MoE 之间即使专家数相同，交换专家编号并同步交换路由列也不改变函数，逐编号匹配可能惩罚等价模型。



@fig-architectures 第二行的混合架构可能把部分注意力层换成递推层。此时学生未必显式存有一张可供对齐的注意力矩阵。更有意义的测试是在不同距离插入同一条订单约束，测学生到最后能否仍然遵守它。短上下文上的平均 KL 很小，也可能掩盖长距离信息丢失。

### 不同 Tokenizer 怎样比较概率

假设一个词表有 128000 项，另一个有 150000 项。把短向量补零无法让相同下标对应相同事件。即使两者都能拼出字符串 "2026"，教师可能一次给出 "2026"，学生却要依次给出 "20" 和 "26"。如果学生两步的条件概率是 0.6 和 0.5，这条分词路径的概率就是 0.3。

@fig-chunk 先让两套 Tokenizer 各自切分，再沿原字符串找到双方都结束一个片段的边界，最后比较彩色框中各条路径的似然。Minixhofer 等人 [[17]](#ref-17) 的 Approximate Likelihood Matching 允许同一片段在两边占用不同数量的预测位置。

![两套分词怎样形成可比较的文本片段，Minixhofer 等，[图 1][original-11]](images/chunk.png){#fig-chunk}

设 $\mathcal A_M(w)$ 是模型 $M$ 在约定边界内恰好解码成字符串 $w$ 的全部互斥路径，边界条件计入事件。严格比较相同文本需要计算

$$
P_M(w\mid s)=\sum_{\pi\in\mathcal A_M(w)}
\prod_{j=1}^{|\pi|}p_M(\pi_j\mid s,\pi_{<j}).
$$

只取默认分词路径是近似。若问的是「以某串字节开头」，还要处理最后一个 Token 跨过字符串边界的情况。工程上常先统一 Unicode、空白符和消息模板，按字节偏移找共同边界，再决定保留哪种信息。

- 只需要行为时，可以解码教师文本，用学生 Tokenizer 重新编码，再做序列训练。长短变化会影响截断和每条样本的计算量。
- 词表有稳定重叠时，可以把一一对应项映射到公共事件，将未映射质量单列。多对一映射要加概率，不能直接加 Logits。
- Universal Logit Distillation [[18]](#ref-18) 利用排序后的概率比较分布形状。两个模型把同样的最高概率给了不同词，排序后也可能完全一致，因而还需语义监督。
- Approximate Likelihood Matching [[17]](#ref-17) 转向匹配对应文本片段的似然。对齐时必须记录各自使用了多少步，不能把一方的一步概率与另一方的第一步直接相比。

LLMSys-50B 的 248320 项词表与 LLMSys-500B-A40 的 131072 项词表就有这个问题。若只迁移订单调用，可以把参数连同引号原样保留后重分词。若要比较分布，NeMo RL 的跨词表离线配方 [[19]](#ref-19) 提供另一条实现路径，用预先计算的投影矩阵把学生输出映射到教师词表空间。应用前应单测引号、数字与工具特殊标记的映射覆盖率。

### 视觉特征与行为怎样互相检验

LLaVA-KD [[20]](#ref-20) 把 @fig-architectures 第三行的视觉迁移拆成两条约束。@fig-vis 右上方的 MDist 在图文条件下对齐输出分布，右下方的 RDist 比较视觉 Token 之间的关系矩阵。第一条路径关心下一步回答什么，第二条路径关心哪些视觉位置在表示空间里彼此接近。左侧冻结标记还说明了预训练、指令微调与蒸馏微调时哪些模块会更新。

![图文输出分布与视觉特征关系的两条监督路径，Cai 等，[图 2][original-12]](images/vis.png){#fig-vis}

再做一个独立的缓存教学估算。假设大型 VLM 输出 $32\times32$ 个视觉位置，学生只保留 $16\times16$ 个位置，可以先在同一裁剪区域内做 $2\times2$ 池化，再投影通道。对动态分辨率输入，还需还原缩放、填充与裁剪变换，否则相同网格坐标可能已指向不同物体。

设一页物流单有两个日期，文本教师即使猜对了送达日期，也无法告诉学生它读的是哪一栏。可以同时监督框坐标、区域特征和最终回答，再交换两栏的位置检验学生是否仍读对。若一层视觉特征有 1024 个位置、每个位置 4096 维，BF16 缓存每张图为 $1024\times4096\times2=8$ MiB。缩为 256 个位置后降到 2 MiB，但小字和细线也可能在池化中丢失。

### Diffusion 与 Flow Matching 如何压缩生成过程

@fig-steps 上排有九个状态，对应八个时间区间。下排只保留起点、中点和终点，对应两次跨越。若每个区间都调用一次同样昂贵的网络，调用次数变为四分之一。实际时间还取决于求解器每步的函数评估次数、条件引导和固定编解码开销。

![多步教师的状态轨迹与少步学生的对应端点](images/steps.png){#fig-steps}

Progressive Distillation [[21]](#ref-21) 用教师两次确定性更新的合成结果构造学生一步的目标。写成状态映射，便是 $F^S_{t\to v}(x_t)\approx F^T_{u\to v}(F^T_{t\to u}(x_t))$。每轮减半并重新训练，逐渐走到更粗的时间网格。Consistency Models [[22]](#ref-22) 则要求同一条概率流 ODE 轨迹上的不同状态映射到一致的近数据端结果，并在靠近终点时满足边界条件。

分布匹配蒸馏（DMD）[[23]](#ref-23) 关注学生生成的整批样本。它借助预训练扩散模型和跟踪学生分布的模型，估计加噪后目标分布与生成分布的分数差，用来更新生成器。DMD2 [[24]](#ref-24) 调整了两者的更新节奏，引入对抗训练，并处理多步学生在推断时会看到自己中间结果的问题。分布相近并不要求每个噪声种子都复现教师的同一张图。

对于 Flow Matching，令 $\dot x=v(x,t)$，跨越区间 $[t,t+h]$ 的等效速度为

$$
\bar v=\frac{x(t+h)-x(t)}{h}
=\frac1h\int_t^{t+h}v(x(u),u)\,\mathrm du.
$$

少步学生要学的是整个区间的位移。Rectified Flow [[25]](#ref-25) 通过重新配对起点与生成终点、再学习连接它们的流来拉直轨迹，减轻粗步积分的困难。直接增大步长仍沿用起点速度，在弯曲轨迹上容易走偏。

@fig-sample 是 DMD2 [[24]](#ref-24) 作者展示的四步 SDXL 样张。单张图能展示输出细节，无法判断分布覆盖。论文表 6 在 COCO 2014 的一万条提示上报告，四次前向的 DMD2 与百次前向的 SDXL 教师（CFG 为 6）分别得到 19.32 和 19.36 的 FID，CLIP 分数均为 0.332。另测的多样性分数分别为 0.61 和 0.64。样本分布接近与同一种子下复现同一条轨迹，是两种不同的验收要求。

![四步生成器输出的滑板熊，Yin 等，[DMD2 项目样张][original-13]](images/sample2.jpg){#fig-sample width=56%}

::: {.callout-note collapse="true" title="交互推导：匹配教师端点后还剩多少积分误差？"}

下面用 $\dot x=-ax,\ x(0)=1$ 做可解的对照。教师在单位时间做 $M$ 步显式 Euler，终点 $x_T=(1-a/M)^M$。直接减到 $n$ 步得到 $(1-a/n)^n$，若学生每步乘 $x_T^{1/n}$ 则精确复现教师终点。默认 $a=1,M=32,n=2$，三者分别给出 0.3621、0.2500 和 0.3621。解析解却是 $e^{-1}\approx0.3679$。即便蒸馏误差为零，教师的离散化误差仍留在结果里。

<iframe src="images/kd.html#flow" title="直接减少步数与学习区间映射" style="width:100%;height:750px;border:0;display:block"></iframe>

:::

## 知识蒸馏的计算、存储与系统代价

同一批问题可以让教师先答好，也可以把教师每步的预测存下来，还可以让学生每轮重新作答。三种选择会把成本分别放在数据生成、存储读取和在线推理上。下面统一以有效监督位置计缓存，以实际处理的 Token 计计算量。

### 三条数据路径

沿 @fig-paths 的 A 行，教师生成和验证一次，学生在多轮 SFT 中重复读序列。B 行允许在已有序列上并行计算教师 Logits。缓存键至少应能区分教师版本、输入 Token、模板、位置及掩码。截断位置改变，后续的因果上下文就可能全部改变。

![离线序列、离线分布缓存与在线打分的三条数据路径](images/paths.png){#fig-paths}

C 行每次先用学生 Rollout，再把选定位置交给教师评分。学生更新后，下一批前缀开始变化，旧缓存的命中率通常下降。若只传已采样动作的一项对数概率，传输量很小，可以构造采样对数比，却不能凭这一项精确还原整个词表的 KL。

### 十亿个监督位置需要多少存储

令 $N$ 为需要监督的位置数，$V$ 为教师词表大小，$b$ 是每个分数的字节数，$b_i$ 是 ID 字节数。只计监督载荷，三种表示的空间为

$$
S_{\rm full}=NVb,\qquad S_K=NK(b+b_i),\qquad S_{\rm seq}=Nb_i.
$$

取十进制词表 $V=128000$、BF16 分数 $b=2$、32 位 ID $b_i=4$。单位置完整 Logits 就有 256000 B。$N=10^9$ 时全量为 256 TB，Top-64 的分数与 ID 为 384 GB，仅序列 ID 为 4 GB。稀疏缓存中分数占 128 GB，索引占 256 GB。只算分数会低估三倍。

假设有效读取带宽为 $B$ 字节每秒，学生每秒消费 $R$ 个位置。全量供应条件为 $B\ge RVb$，稀疏供应条件为 $K\le\lfloor B/[R(b+b_i)]\rfloor$。默认 25 GB/s、每秒 10 万个位置时，全量需要 25.6 GB/s，刚好超出预算。将带宽提高到 26 GB/s，再切换到 LLMSys-50B 的词表，观察为何又一次供不上。

<iframe src="images/kd.html#cache" title="蒸馏数据存储成本与读取带宽计算器" style="width:100%;height:850px;border:0;display:block"></iframe>

384 GB 仅包含 Top-64 分数和 ID。若每个位置另存一个 FP32 的全词表 `logsumexp`，十亿位置增加 4 GB，合计 388 GB。仅保存 Top-K 原始 Logits 后在集合 $A$ 内做 Softmax，得到的是 $p(i\mid i\in A)$。若还保存全词表 LogSumExp，或者直接保存归一化后的概率，就可以恢复 $p_A=\sum_{i\in A}p_i$。把尾部合成一个事件，可计算

$$
D_{\rm bucket}=\sum_{i\in A}p_i\log\frac{p_i}{q_i}
+(1-p_A)\log\frac{1-p_A}{1-q_A}.
$$

按 KL 链式法则，完整散度还要加 $(1-p_A)D_{\rm KL}(p_{\bar A}^{\rm cond}\Vert q_{\bar A}^{\rm cond})$。所以即使尾部总质量对齐，学生仍可能在尾部选错工具。缓存还应注明生成时的温度，单个归一化常数一般不足以在另一温度下重建尾部质量。

### Dense 与 MoE 教师的前向预算

先按模型名估算数量级。50B Dense 与 500B、每 Token 激活约 40B 的 MoE，BF16 主干权重约为 100 GB 与 1000 GB。一次乘加计两次浮点操作，线性层占主导时，$N_T$ 个教师处理位置的粗略前向量是 $C_T\approx2P_{T,\rm active}N_T$，即每 Token 约 100 与 80 GFLOPs。

沿用全书冻结的两套假想模型，把名称中的约数换成参数清单。下表中 Backbone 已计入 N-gram 融合投影，独立查表部分只在完整权重行加入一次。缓存行则只使用各自真实的词表长度。

| 指标 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---:|---:|
| 层数与隐藏宽度 | 64 × 6144 | 48 × 6144 |
| 词表大小 | 248320 | 131072 |
| Backbone 总参数 | 50.4166B | 501.3850B |
| 名义激活 Backbone 参数 | 50.4166B | 39.3404B |
| BF16 主干权重 | 100.83 GB | 1002.77 GB |
| 加上 80B N-gram 表后的完整 BF16 权重 | 260.83 GB | 1162.77 GB |
| 名义前向量 / Token | 100.83 GFLOPs | 78.68 GFLOPs |
| 十亿位置完整 BF16 Logits | 496.64 TB | 262.144 TB |

名义激活参数包含整张输入 Embedding，实际每步只查少数行。进一步按完整输出头的矩阵乘参数统计，计入融合投影后，两个模型分别约为 $2\times48.8878$ 和 $2\times38.5344$ GFLOPs/Token。这个修正仍未计注意力的上下文项、查表 IO、路由、KV Cache 与跨设备通信。MoE 每层从 256 个路由专家中选 16 个，另有 1 个共享专家。未选中的专家仍需存放，热门专家还可能让一组设备等待另一组设备完成。

### 学生生成、教师评分与反向传播

记学生实际生成和预填充的处理量为 $N_R$，训练前反向处理量为 $N_U$，教师 $k$ 处理 $N_{T,k}$ 个位置。全参数训练中，一次线性层前向对应输入梯度和权重梯度两次同阶矩阵乘，因而一轮在线预算可写为

$$
C_{\rm online}\approx
2P_{S,\rm active}N_R+
\sum_k2P_{T_k,\rm active}N_{T,k}+
6P_{S,\rm active}N_U.
$$

默认用 MoE 教师与 Dense 学生，三段各处理一千万个 Token，估算分别为学生生成 1008.33 PFLOP、教师评分 786.81 PFLOP、学生更新 3025.00 PFLOP。将评分教师增加到 4 位，评分量升到 3147.23 PFLOP，超过学生更新。若只是四个领域各自处理四分之一的数据，评分总量并不会这样翻倍，常驻的教师权重却仍可能有四份。

<iframe src="images/kd.html#compute" title="Dense、MoE 与多教师的结构及计算量对照" style="width:100%;height:840px;border:0;display:block"></iframe>

两套模型的词表不同。上面的等长假设用于隔离结构影响，跨模型训练时应记录重分词后的实际长度并使用可比较的监督目标。即便长度相同，学生逐步生成受内存带宽和串行依赖制约，教师整段评分往往能使用更大的矩阵乘。计算量占比不能直接当作墙钟时间占比。

### 同样达到约 70%，教师数据怎样计费

Thinking Machines Lab [[9]](#ref-9) 从同一份 OpenThoughts-3 的 40 万条 SFT 初始化出发，学生为 Qwen3-8B-Base。@fig-aime 左图中，绿色在线曲线从约 60% 提升到约 70%，用了约 150 步、7.7 万条提示，每题采样 4 次。蓝色虚线把离线 SFT 的趋势延长到约 200 万条提示。中、右图分别是秩为 128 和 32 的 LoRA，不应把它们的起点当成全参数训练的起点。

![AIME’24 准确率与追加计算量。SFT 达到约 70% 来自外推，横轴为对数计算量，不能直接换算为 GPU 小时或墙钟时间，见 [Lu 等的实验][original-14]](images/aime.svg){#fig-aime}

原文的计算表把初始化单列。离线示范来自 QwQ-32B，在线实验实际用 Qwen3-8B 教师，作者为了统一比较按 32B 教师估算 FLOPs。下表保留这一口径，后两行仅列从共同起点开始的追加量。

| 训练阶段 | AIME’24 | 教师 FLOPs | 学生 FLOPs |
|---|---:|---:|---:|
| 40 万条 SFT 初始化 | 60% | $8.5\times10^{20}$ | $3.8\times10^{20}$ |
| 继续 SFT 至 200 万条（外推） | 约 70% | $3.4\times10^{21}$ | $1.5\times10^{21}$ |
| 在线蒸馏 | 70% | $8.4\times10^{19}$ | $8.2\times10^{19}$ |

在线追加量为 $1.66\times10^{20}$ FLOPs。若离线数据已存在，比较学生训练的增量即可，离线与在线之比约为 $1.5\times10^{21}/(1.66\times10^{20})\approx9$。若新任务需要重新生成示范，分子升到 $4.9\times10^{21}$，比值约为 30。这两个倍数都依赖离线外推。对已有大量纠错日志的订单系统，第一种计费更接近新增开销。

在 NeMo RL [[10]](#ref-10) 中，可以从公开的数学任务入口追踪一次训练迭代。运行需要相应版本的 NeMo RL 环境、模型和 GPU 资源。

~~~bash
uv run python examples/run_distillation.py --config examples/configs/distillation_math.yaml
~~~

先记录学生生成了多少 Token，再核对教师读取的完整前缀长度，最后统计更新掩码覆盖的动作位置。把数学任务换成工具环境时，还应记下调用次数和等待时长。环境阻塞可能几乎不增加模型 FLOPs，却延长一轮训练的时间。

### 蒸馏、强化学习与部署回收

工具环境可以直接判定查询是否成功时，RLVR 能给教师未曾示范的新解法奖励。教师擅长纠错时，在线蒸馏能给中间动作更细的反馈。两者也可以合用，例如只在验证成功的轨迹上强化任务回报，同时对格式与工具选择加入教师约束。

| 维度 | Offline KD | On-Policy KD | RLVR |
|---|---|---|---|
| 学生在线生成 | 可省略 | 需要 | 通常需要 |
| 教师 | 预先生成或打分 | 当前前缀上打分，可用自教师 | 可省略 |
| 环境与验证器 | 可用于筛选 | 交互任务需要环境 | 提供可验证回报 |
| 学习信号 | 序列、特征或分布 | 局部分布或采样对数比 | 奖励与优势 |
| 主要开销 | 生成、缓存、重复读取 | 生成、评分和更新 | 多次探索、环境执行与更新 |
| 目标 | 拟合给定数据或教师 | 在学生访问的状态迁移能力 | 提高期望任务回报 |

在等长、无额外筛选的简化情形，训练 $E$ 轮、每轮 $N$ 个位置，离线序列成本约为 $2P_TN+6EP_SN$。在线单教师则约为 $E(2P_SN+2P_TN+6P_SN)$。RLVR 若每题生成 $G$ 条、只选其中一部分训练，就应单独统计 $N_R$ 与 $N_U$，再加上 $G$ 次环境执行。前面四选一的例子还说明，离线生成同样可能为被丢掉的候选付出大部分预算。

最终要用相同的质量门槛比较每次成功服务的成本。设数据、训练和评估的增量投入合计 $F$，教师与学生每次成功请求的平均成本分别为 $c_T,c_S$，包含重试、长回答和必要的教师回退。只有 $c_T>c_S$，才存在有限的回收点

$$
Q_*=\frac{F}{c_T-c_S}.
$$

例如投入 12 万元，每次成功请求由 0.08 元降至 0.02 元，需要 200 万次请求回收。若错误重试使学生成本升到 0.05 元，回收点就推迟到 400 万次。

## 总结与思考

只拿到教师的最终回答，可以学习怎样表达查询结果。要让学生在自己的失败前缀上恢复，就要让它见到报错和可执行的修复动作。订单实验中，固定纠错数据充分覆盖了三类故障，追加在线采样没有提高整体成功率。GKD 的消融则说明，当学生前缀提供了固定示范缺少的监督时，增加这部分样本有机会改善结果。工程上可以先用真实故障频率加权各类恢复率，再比较固定与在线两组每次成功请求的成本，据此决定哪些失败前缀值得请教师重评。

第 12.8 节再讨论如何安排教师服务、学生 Rollout、分布传输、异步流水线与多教师资源池。

[original-1]: https://arxiv.org/html/2306.08543v6#S1.F2
[original-2]: https://arxiv.org/html/2305.02301v2#S1.F2
[original-3]: https://arxiv.org/html/2305.15717v1#S1.F1
[original-4]: https://arxiv.org/html/2306.08543v6#S3.F6
[original-5]: https://arxiv.org/pdf/2306.13649#page=1
[original-6]: https://arxiv.org/pdf/2306.13649#page=8
[original-7]: https://arxiv.org/html/2601.02780v2#S4.F3
[original-8]: https://arxiv.org/html/2601.02780v2#S4.F6
[original-9]: https://arxiv.org/html/2601.18734v3#S1.F1
[original-10]: https://arxiv.org/html/2601.20802v2#S1.F1
[original-11]: https://arxiv.org/html/2503.20083v4#S1.F1
[original-12]: https://arxiv.org/html/2410.16236v1#S3.F2
[original-13]: https://tianweiy.github.io/dmd2/
[original-14]: https://thinkingmachines.ai/blog/on-policy-distillation/

## 参考与引用

1. []{#ref-1}**研究论文** Hinton、Vinyals、Dean，[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)，2015，arXiv:1503.02531
2. []{#ref-2}**研究论文** Kim、Rush，[Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)，EMNLP 2016，arXiv:1606.07947
3. []{#ref-3}**研究论文** Gu 等，[MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)，ICLR 2024，arXiv:2306.08543
4. []{#ref-4}**研究论文** Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)，ICLR 2024，arXiv:2306.13649
5. []{#ref-5}**研究论文** Hsieh 等，[Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://arxiv.org/abs/2305.02301)，2023，arXiv:2305.02301
6. []{#ref-6}**研究论文** DeepSeek-AI 等，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948v2)，2025，arXiv:2501.12948
7. []{#ref-7}**研究论文** Gudibande 等，[The False Promise of Imitating Proprietary LLMs](https://arxiv.org/abs/2305.15717)，2023，arXiv:2305.15717
8. []{#ref-8}**企业报告** Anthropic，[Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)，2026
9. []{#ref-9}**技术文章** Lu 等，[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)，Thinking Machines Lab，2025
10. []{#ref-10}**官方文档** NVIDIA，[On-policy Distillation](https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html)，NeMo RL
11. []{#ref-11}**技术报告** LLM-Core Xiaomi，[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780v2)，2026，arXiv:2601.02780v2
12. []{#ref-12}**官方文档** NVIDIA，[MOPD (Stage 2.3)](https://docs.nvidia.com/nemotron/latest/nemotron/super35/rl/mopd.html)，Nemotron 3.5 Super
13. []{#ref-13}**研究论文** Zhao 等，[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)，2026，arXiv:2601.18734
14. []{#ref-14}**研究论文** Shenfeld 等，[Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897)，2026，arXiv:2601.19897
15. []{#ref-15}**研究论文** Hübotter 等，[Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802)，2026，arXiv:2601.20802
16. []{#ref-16}**研究论文** Penaloza 等，[Privileged Information Distillation for Language Models](https://arxiv.org/abs/2602.04942)，2026，arXiv:2602.04942
17. []{#ref-17}**研究论文** Minixhofer、Vulić、Ponti，[Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching](https://proceedings.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html)，NeurIPS 2025
18. []{#ref-18}**研究论文** Boizard 等，[Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs](https://arxiv.org/abs/2402.12030)，2024，arXiv:2402.12030
19. []{#ref-19}**官方文档** NVIDIA，[Cross-Tokenizer (X-Token) Off-Policy Distillation](https://docs.nvidia.com/nemo/rl/latest/guides/xtoken-off-policy-distillation.html)，NeMo RL
20. []{#ref-20}**研究论文** Cai 等，[LLaVA-KD: A Framework of Distilling Multimodal Large Language Models](https://arxiv.org/abs/2410.16236)，2024，arXiv:2410.16236
21. []{#ref-21}**研究论文** Salimans、Ho，[Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)，2022，arXiv:2202.00512
22. []{#ref-22}**研究论文** Song 等，[Consistency Models](https://arxiv.org/abs/2303.01469)，2023，arXiv:2303.01469
23. []{#ref-23}**研究论文** Yin 等，[One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/abs/2311.18828)，2023，arXiv:2311.18828
24. []{#ref-24}**研究论文** Yin 等，[Improved Distribution Matching Distillation for Fast Image Synthesis](https://arxiv.org/abs/2405.14867)，2024，arXiv:2405.14867
25. []{#ref-25}**研究论文** Liu、Gong、Liu，[Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)，2022，arXiv:2209.03003
