<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.9 知识蒸馏与能力迁移

「查一下订单 17 的物流状态。」助手调用查询工具，得到一条报错，提示订单号必须是字符串。它把参数从 17 改成 "17"，重试后告诉用户包裹已到站。如果只保存最后一句话，学生可能学会怎样回答物流问题。把第一次调用、报错和重试一起留下，学生还有机会学会怎样修正参数。

这两份教材都可以从对话接口获得。我们既没读过教师的权重，也没见过它在「重试」「追问」「直接回答」之间如何分配概率。**为什么只看对话就能蒸馏？又为什么看过大量正确示范的学生，遇到自己的第一条报错时仍会束手无策？**

2026 年 2 月，Anthropic 在报告 [[1]](#ref-1) 中指称 DeepSeek、Moonshot 和 MiniMax 通过合计超过 1600 万次交互获取 Claude 输出用于蒸馏。这是该公司的指控。调用记录本身无法给出某个公开模型的训练配方、样本占比或能力来源。下面从公开方法出发，讨论在获得相应授权后，教师输出究竟能提供什么监督。

@fig-evolution 的前两层区分学习预测分布与学习可见行为。第三层把决定权交给学生，让它先走到实际会遇到的状态。最后两层改变教师的来源，既可以请多个专家，也可以让同一个模型多看一份解题资料。一轮训练可以同时采用这几种做法。

![从分布学习到多教师融合与自我改进](images/evolution.png){#fig-evolution width=72%}

## 知识蒸馏的基本原理与学习信号

把教师的预测用作学生的训练目标，称为知识蒸馏（Knowledge Distillation，KD）。Hinton 等人 [[2]](#ref-2) 的一个重要目标是用单个小模型承接大型模型或集成模型的预测能力。如果教师长于编程、学生长于交互，两者即便规模相当，迁移代码能力也有价值。要判断一次蒸馏能学到什么，先看学生能观察到哪些随机变量。

### 从一句回答到一个序列分布

给定问题 $x$，令 $y=(y_1,\ldots,y_L)$ 包含结束符，$s_t=(x,y_{<t})$。先考虑教师和学生共用词表。两者分别给出 $p_T(y\mid x)$ 和 $p_\theta(y\mid x)$。自回归分解把一条完整回答变成一串可监督的选择。序列蒸馏（Sequence KD）[[3]](#ref-3) 在教师给出的序列上计算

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

在同一前缀上，设教师与学生的 Logits 分别为 $u,z$。硬标签只指定一个目标，软目标保留各候选的相对可信度。经典 Logit KD [[2]](#ref-2) 令 $p^\tau=\operatorname{softmax}(u/\tau)$、$q^\tau=\operatorname{softmax}(z/\tau)$，其中 $\tau>0$。对每个有效位置计算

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

### Forward KL 与 Reverse KL

令 $p$ 为教师、$q$ 为学生。正向 KL 用教师概率加权，反向 KL 用学生概率加权。沿用上面的例子，把学生第三项 Logit 拉到 6，观察学生把大量概率分给教师几乎排除的动作时，哪一项增长更快。

$$
D_{\rm KL}(p\Vert q)=\sum_i p_i\log\frac{p_i}{q_i},\qquad
D_{\rm KL}(q\Vert p)=\sum_i q_i\log\frac{q_i}{p_i}.
$$

@fig-modes 用连续密度示意容量受限的情形。教师有两个相隔很远的峰，学生只能拟合一个单峰。左侧橙线若遗漏右峰，那里较大的 $p$ 会放大 $-\log q$ 的惩罚。右侧橙线若横跨两峰，就会在谷底给出显著的 $q$，为极小的 $p$ 付出代价。于是单峰学生可能选择其中一峰。

![蓝色实线为双峰教师，橙色虚线为受限学生的两种拟合倾向](images/modes.png){#fig-modes}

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

DeepSeek-R1 的技术报告 [[6]](#ref-6) 给出另一条路径。团队整理了约 60 万条推理样本和 20 万条非推理样本，用约 80 万条数据对 Qwen 与 Llama 系列的六个 Dense 学生做 SFT。蒸馏阶段从 1.5B 到 70B 跨越多个规模，报告中 DeepSeek-R1-Distill-Qwen-32B 的 AIME 2024 pass@1 为 72.6%。这一读数对应特定任务和采样设置，无法据此推断其他任务上的能力排序。

可观察的推理文本可能省略关键假设，也可能在结果正确时包含错误步骤。检验迁移时，可以固定学生初始化、题目和训练 Token 预算，比较只给答案、给验证过的解法、给带纠错过程的解法三组。再同时报告未见题正确率、平均输出长度与错误恢复率。这样才有机会分辨收益来自分解能力、额外计算，还是重复见过相似题目。

## On-Policy Distillation 与分布偏移

教师示范里总能正确填写参数，学生部署时却可能先写错一次。此后它需要解决的问题已经从「如何调用」变成「怎样读懂报错并恢复」。增加同一种成功示范的数量，未必能覆盖这个新问题。

### 谁生成前缀，谁给出监督

@fig-prefixes 上方蓝色轨迹在 $A$ 后接 $B$，学生却可能写出 $B'$。在 Teacher Forcing 下，即便学生本次预测错了，下一次训练输入仍是数据里的 $B$。这种训练与自由生成时接触不同历史的现象通常称为 Exposure Bias。多步累积后，前缀访问频率的变化构成一种分布偏移（Distribution Shift）。

![固定教师轨迹与学生自采样轨迹上的逐位置监督](images/prefixes.png){#fig-prefixes}

下半部的绿线由学生采样，蓝色虚线表示教师读取这些前缀后重新预测。例如对 $B'$ 后面的状态，教师给「改为字符串再试」较大权重。只要能读取完整轨迹，因果掩码就允许教师用一次并行前向给多个位置打分。学生生成仍需逐步解码，环境交互也必须遵守时间顺序。

用一个两状态模型衡量这种差异。设正常状态每步以 $e$ 的概率偏离，偏离后每步以 $r$ 的概率恢复。令 $d_t$ 表示走完 $t$ 步仍偏离的概率，从 $d_0=0$ 开始，有

$$
d_{t+1}=e(1-d_t)+(1-r)d_t,\qquad
d_t=\frac{e}{e+r}\left[1-(1-e-r)^t\right]\quad(e+r>0).
$$

取 $e=2\%$、$r=10\%$，64 步内至少一次偏离的概率是 $1-(1-e)^{64}=72.55\%$，此时仍偏离的概率却只有 16.66%。将恢复率调到零，两条曲线重合。再把在线占比从一半调到全部，绿色曲线表示的偏离状态监督占比从 8.33% 升到 16.66%。这里的恢复率是外部设定，实验没有假定多看到一次偏离就一定能修复它。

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

MiniLLM [[7]](#ref-7) 从反向序列 KL 出发。令 $P=p_\theta$、$Q=p_T$，定义 $r_t=\log p_T(y_t\mid s_t)-\log p_\theta(y_t\mid s_t)$。在教师固定、按学生原策略采样的条件下，对轨迹概率与对数比同时求导。利用 $\mathbb E_{p_\theta}\nabla\log p_\theta=0$，并去掉与当前动作无关的过去项，可以写成

$$
\nabla_\theta D_{\rm KL}(p_\theta\Vert p_T)=
-\mathbb E_{y\sim p_\theta}\sum_t
\nabla_\theta\log p_\theta(y_t\mid s_t)
\underbrace{\sum_{j=t}^L r_j}_{\text{当前选择及其后续影响}}.
$$

第一步的工具参数写错，可能让后面几十步都在处理报错。上式会把未来的差异传回这一步。MiniLLM 将单步项和后续项分开处理，并研究教师混合采样、长度归一化等稳定化手段。工程上也可仅用当前 Token 的对数概率差作局部优势 [[8]](#ref-8)，这样无需等待远期信号，但更新含义随之改变。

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

@fig-gkd 给出了 GKD 论文 [[4]](#ref-4) 图 1 的实测对照。横轴从 T5-Small 到 T5-Large，三个面板分别读 ROUGE-2、BLEU 与带计算器的准确率。绿色曲线在三个任务上都高于浅蓝色 Seq KD。右图从约 11% 上升到约 30%，其中同时包含学生规模变化。若要比较方法，就应在同一竖列内读差值。

![XSum、WMT 与 GSM8K 上的学生规模和蒸馏方法，Agarwal 等，ICLR 2024，图 1](images/gkd.png){#fig-gkd}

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

当词表很大时，直接展开两份 FP32 概率张量会占用大量显存。实际训练可沿位置分块，累加损失分子与有效 Token 数后统一归一化。分布式场景还要跨分片计算正确的归一化常数。NeMo RL 的算法说明 [[9]](#ref-9) 给出了在线采样、教师打分和学生更新的实现接口。

## 多教师蒸馏与模型自我改进

同一条任务链可能先要读图，再要写程序，最后还要根据程序输出修正答案。选谁提供监督，既会改变目标分布，也决定一条轨迹要经过多少次教师前向。

### 多教师路由与能力融合

@fig-routing 的四个蓝框表示数学、代码、Agent 与视觉专长。橙色的 Teacher Routing 可以在读到问题时选择一位教师，也可以等工具返回后再选择下一步的专家。前者可以把整条轨迹批量发给一个服务，后者需要保留每段的路由标识和共同上下文。

![多位专业教师通过任务路由指导同一通用学生](images/routing.png){#fig-routing width=82%}

对学生访问的状态 $s$，设非负权重 $w_k(s)$ 之和为 1。令 $p_k=p_{T_k}(\cdot\mid s)$、$q=p_\theta(\cdot\mid s)$，则多教师在线蒸馏（MOPD）可用下式刻画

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

MiMo-V2-Flash 的技术报告 [[10]](#ref-10) 将 MOPD 用于扩展后训练计算与融合专长。Nemotron 3.5 Super 的训练文档 [[11]](#ref-11) 给出具体的按域分配方式。第一阶段 Agentic、推理、对齐、视觉工具使用和自锚定提示分别占 35%、25%、20%、15% 和 5%。这些是批次里的提示占比，每条轨迹由相应领域教师评分。部署教师池时要按各域的 Token 长度和到达率估算负载，不能直接照搬题数比例。

### 同一个模型为何能教自己

离线自蒸馏可以让旧检查点多次作答，由测试或验证器选出成功样本，再让下一版模型拟合这些轨迹。另一种办法把额外信息只提供给教师。@fig-privileged 左边的学生看到原始问题，右边的教师还看到参考解法、示范或环境诊断。两边读取同一段学生已生成的文本，在相同预测位置比较

$$
p_T=p_{\bar\theta}(\cdot\mid s_t,z),\qquad
p_S=p_\theta(\cdot\mid s_t).
$$

![共享基础模型时，教师分支借助额外上下文提供逐 Token 目标](images/privileged.png){#fig-privileged width=82%}

在 OPSD [[12]](#ref-12) 中，学生自主生成，教师借助解题资料评价其选择。$\bar\theta$ 可以取停止梯度的当前参数或固定快照。若输入、参数和确定性前向完全一样，两个分布相同，KL 与匹配点梯度都为零。额外上下文改变了条件分布，才使同一套权重有机会给出不同的目标。

SDFT [[13]](#ref-13) 让教师在上下文中看到示范，研究学习新技能时如何保留原有能力。SDPO [[14]](#ref-14) 将环境提供的丰富反馈交回模型，例如哪一行测试失败，让模型据此重新评价先前生成的 Token。两者都要检查教师拿到的信息是否可靠。失败日志若只说超时，教师未必能定位算法错误。

特权信息蒸馏 [[15]](#ref-15) 还有一个统计边界。固定 $s$，以正向 KL 对各种 $z$ 取期望，沿用多教师分解，最优学生是 $\mathbb E_{z\mid s}p_T(\cdot\mid s,z)$。如果 $z$ 是可复用的参数类型规则，学生有机会学会规则。如果 $z$ 是刚刚变化的物流状态，学生只能学习何时去查，无法从旧订单中推断一条尚未发生的更新。评测要移除特权信息，同时追踪旧任务成功率、输出多样性和新环境下的恢复率，防止错误被反复放大或原有技能被遗忘。

## 跨架构与多模态能力迁移

只要双方能在同一问题上产生可比较的结果，教师与学生就不必共享内部结构。真正需要对齐的是事件的含义。它可以是下一段文本、图中的同一区域，也可以是一段连续生成过程的终点。

### 从 MoE 到 Dense，哪些信息可以带走

@fig-architectures 第一行把 MoE 输出交给 Dense 学生。教师本次激活了哪些专家，会影响输出分布，但学生完全可以用一组共享的 FFN 权重近似同一函数。若只监督最终概率，学生获得的是专家组合后的行为，无法据此唯一还原每位专家的分工。

![跨架构迁移时可比较的输出、特征与生成轨迹](images/architectures.png){#fig-architectures width=86%}

反过来用 Dense 初始化 MoE 时，多个专家若从相同权重出发又总收到相同输入，就缺少产生分工的条件。需要另外检查路由、各专家接收的 Token 数和负载均衡。两个 MoE 之间即使专家数相同，交换专家编号并同步交换路由列也不改变函数，逐编号匹配可能惩罚等价模型。

| 教师 → 学生 | 可用的对齐信号 | 需要实际检查的收益或代价 |
|---|---|---|
| Dense → Dense | Logits、解题与调用轨迹 | 缩层或缩宽后的质量、延迟 |
| MoE → Dense | 组合分布、专家处理过的任务 | 权重容量、跨设备派发、稠密计算量 |
| Dense → MoE | 输出行为、选定层特征 | 专家利用率与额外驻留权重 |
| MoE → MoE | 路由后的输出、功能相近的专家 | 专家规模、通信与热点 |
| Transformer → Hybrid | 共同前缀上的预测、层间关系 | 长程检索与增量状态大小 |
| VLM → VLM | 视觉语义、区域定位、图文回答 | 编码开销、视觉 Token 数与小目标召回 |
| Diffusion / Flow → 少步生成器 | 轨迹端点、速度场或样本分布 | 网络调用次数、单步代价与生成质量 |

@fig-architectures 第二行的混合架构可能把部分注意力层换成递推层。此时学生未必显式存有一张可供对齐的注意力矩阵。更有意义的测试是在不同距离插入同一条订单约束，测学生到最后能否仍然遵守它。短上下文上的平均 KL 很小，也可能掩盖长距离信息丢失。

### 不同 Tokenizer 怎样比较概率

假设一个词表有 128000 项，另一个有 150000 项。把短向量补零无法让相同下标对应相同事件。即使两者都能拼出字符串 "2026"，教师可能一次给出 "2026"，学生却要依次给出 "20" 和 "26"。如果学生两步的条件概率是 0.6 和 0.5，这条分词路径的概率就是 0.3。

设 $\mathcal A_M(w)$ 是模型 $M$ 在约定边界内恰好解码成字符串 $w$ 的全部互斥路径，边界条件计入事件。严格比较相同文本需要计算

$$
P_M(w\mid s)=\sum_{\pi\in\mathcal A_M(w)}
\prod_{j=1}^{|\pi|}p_M(\pi_j\mid s,\pi_{<j}).
$$

只取默认分词路径是近似。若问的是「以某串字节开头」，还要处理最后一个 Token 跨过字符串边界的情况。工程上常先统一 Unicode、空白符和消息模板，按字节偏移找共同边界，再决定保留哪种信息。

- 只需要行为时，可以解码教师文本，用学生 Tokenizer 重新编码，再做序列训练。长短变化会影响截断和每条样本的计算量。
- 词表有稳定重叠时，可以把一一对应项映射到公共事件，将未映射质量单列。多对一映射要加概率，不能直接加 Logits。
- Universal Logit Distillation [[16]](#ref-16) 利用排序后的概率比较分布形状。两个模型把同样的最高概率给了不同词，排序后也可能完全一致，因而还需语义监督。
- Approximate Likelihood Matching [[17]](#ref-17) 转向匹配对应文本片段的似然。对齐时必须记录各自使用了多少步，不能把一方的一步概率与另一方的第一步直接相比。

### 视觉特征与行为怎样互相检验

@fig-architectures 第三行的大型 VLM 若输出 $32\times32$ 个视觉位置，学生只保留 $16\times16$ 个位置，可以先在同一裁剪区域内做 $2\times2$ 池化，再投影通道。对动态分辨率输入，还需还原缩放、填充与裁剪变换，否则相同网格坐标可能已指向不同物体。

设一页物流单有两个日期，文本教师即使猜对了送达日期，也无法告诉学生它读的是哪一栏。可以同时监督框坐标、区域特征和最终回答，再交换两栏的位置检验学生是否仍读对。若一层视觉特征有 1024 个位置、每个位置 4096 维，BF16 缓存每张图为 $1024\times4096\times2=8$ MiB。缩为 256 个位置后降到 2 MiB，但小字和细线也可能在池化中丢失。

### Diffusion 与 Flow Matching 如何压缩生成过程

@fig-steps 上排有九个状态，对应八个时间区间。下排只保留起点、中点和终点，对应两次跨越。若每个区间都调用一次同样昂贵的网络，调用次数变为四分之一。实际时间还取决于求解器每步的函数评估次数、条件引导和固定编解码开销。

![多步教师的状态轨迹与少步学生的对应端点](images/steps.png){#fig-steps}

Progressive Distillation [[18]](#ref-18) 用教师两次确定性更新的合成结果构造学生一步的目标。写成状态映射，便是 $F^S_{t\to v}(x_t)\approx F^T_{u\to v}(F^T_{t\to u}(x_t))$。每轮减半并重新训练，逐渐走到更粗的时间网格。Consistency Models [[19]](#ref-19) 则要求同一条概率流 ODE 轨迹上的不同状态映射到一致的近数据端结果，并在靠近终点时满足边界条件。

分布匹配蒸馏（DMD）[[20]](#ref-20) 关注学生生成的整批样本。它借助预训练扩散模型和跟踪学生分布的模型，估计加噪后目标分布与生成分布的分数差，用来更新生成器。DMD2 [[21]](#ref-21) 调整了两者的更新节奏，引入对抗训练，并处理多步学生在推断时会看到自己中间结果的问题。分布相近并不要求每个噪声种子都复现教师的同一张图。

对于 Flow Matching，令 $\dot x=v(x,t)$，跨越区间 $[t,t+h]$ 的等效速度为

$$
\bar v=\frac{x(t+h)-x(t)}{h}
=\frac1h\int_t^{t+h}v(x(u),u)\,\mathrm du.
$$

少步学生要学的是整个区间的位移。Rectified Flow [[22]](#ref-22) 通过重新配对起点与生成终点、再学习连接它们的流来拉直轨迹，减轻粗步积分的困难。直接增大步长仍沿用起点速度，在弯曲轨迹上容易走偏。

下面用 $\dot x=-ax,\ x(0)=1$ 做可解的对照。教师在单位时间做 $M$ 步显式 Euler，终点 $x_T=(1-a/M)^M$。直接减到 $n$ 步得到 $(1-a/n)^n$，若学生每步乘 $x_T^{1/n}$ 则精确复现教师终点。默认 $a=1,M=32,n=2$，三者分别给出 0.3621、0.2500 和 0.3621。解析解却是 $e^{-1}\approx0.3679$。即便蒸馏误差为零，教师的离散化误差仍留在结果里。

<iframe src="images/kd.html#flow" title="直接减少步数与学习区间映射" style="width:100%;height:750px;border:0;display:block"></iframe>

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

还有一个更隐蔽的代价。仅保存 Top-K 原始 Logits 后在集合 $A$ 内做 Softmax，得到的是 $p(i\mid i\in A)$。若还保存全词表 LogSumExp，或者直接保存归一化后的概率，就可以恢复 $p_A=\sum_{i\in A}p_i$。把尾部合成一个事件，可计算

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

对话能传递知识，因为每条回答都记录了教师在一串条件下作出的选择。订单查询的例子也说明了这种监督的边界。只收集成功回答，学生就很少有机会练习报错后的重试。若线上主要损失来自参数错误，可以先在相同调用预算下比较两组学生，一组增加成功示范，另一组让教师为学生自己的失败前缀打分。比较两组的恢复率与每次成功请求成本，再决定是否值得维持在线教师。

第 12.8 节再讨论如何安排教师服务、学生 Rollout、分布传输、异步流水线与多教师资源池。

## 参考与引用

1. []{#ref-1}**企业报告** Anthropic，[Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)，2026
2. []{#ref-2}**研究论文** Hinton、Vinyals、Dean，[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)，2015，arXiv:1503.02531
3. []{#ref-3}**研究论文** Kim、Rush，[Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)，EMNLP 2016，arXiv:1606.07947
4. []{#ref-4}**研究论文** Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)，ICLR 2024，arXiv:2306.13649
5. []{#ref-5}**研究论文** Hsieh 等，[Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://arxiv.org/abs/2305.02301)，2023，arXiv:2305.02301
6. []{#ref-6}**研究论文** DeepSeek-AI 等，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)，2025，arXiv:2501.12948
7. []{#ref-7}**研究论文** Gu 等，[MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)，ICLR 2024，arXiv:2306.08543
8. []{#ref-8}**技术文章** Lu 等，[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)，Thinking Machines Lab，2025
9. []{#ref-9}**官方文档** NVIDIA，[On-policy Distillation](https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html)，NeMo RL
10. []{#ref-10}**技术报告** LLM-Core Xiaomi，[MiMo-V2-Flash Technical Report](https://raw.githubusercontent.com/XiaomiMiMo/MiMo-V2-Flash/main/paper.pdf)，2025
11. []{#ref-11}**官方文档** NVIDIA，[MOPD (Stage 2.3)](https://docs.nvidia.com/nemotron/latest/nemotron/super35/rl/mopd.html)，Nemotron 3.5 Super
12. []{#ref-12}**研究论文** Zhao 等，[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)，2026，arXiv:2601.18734
13. []{#ref-13}**研究论文** Shenfeld 等，[Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897)，2026，arXiv:2601.19897
14. []{#ref-14}**研究论文** Hübotter 等，[Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802)，2026，arXiv:2601.20802
15. []{#ref-15}**研究论文** Penaloza 等，[Privileged Information Distillation for Language Models](https://arxiv.org/abs/2602.04942)，2026，arXiv:2602.04942
16. []{#ref-16}**研究论文** Boizard 等，[Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs](https://arxiv.org/abs/2402.12030)，2024，arXiv:2402.12030
17. []{#ref-17}**研究论文** Minixhofer、Vulić、Ponti，[Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching](https://proceedings.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html)，NeurIPS 2025
18. []{#ref-18}**研究论文** Salimans、Ho，[Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)，2022，arXiv:2202.00512
19. []{#ref-19}**研究论文** Song 等，[Consistency Models](https://arxiv.org/abs/2303.01469)，2023，arXiv:2303.01469
20. []{#ref-20}**研究论文** Yin 等，[One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/abs/2311.18828)，2023，arXiv:2311.18828
21. []{#ref-21}**研究论文** Yin 等，[Improved Distribution Matching Distillation for Fast Image Synthesis](https://arxiv.org/abs/2405.14867)，2024，arXiv:2405.14867
22. []{#ref-22}**研究论文** Liu、Gong、Liu，[Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)，2022，arXiv:2209.03003
