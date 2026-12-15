<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 奖励建模与偏好优化

::: {.source-credit}
By: 潘江, ZOMI
:::

同一条 MoE 回答，写得更短会不会更好？评审者必须先知道用户要一句定义，还是要据此设计系统。把任务和评审理由保存在同一条记录里，就可以用它训练一个评分器，也可以直接更新生成回答的策略。

## 从候选回答到偏好数据

本次提示明确要求「解释 MoE 为什么能降低每个 Token 的计算量，并指出存储和通信代价」。保留下列三个候选。

|候选|回答|评审依据|
|---|---|---|
|A|每个 Token 只经过选中的部分专家，未选中的权重仍需存放，跨设备分发还会产生通信。|解释了节省项和系统代价|
|B|稀疏激活减少了每个 Token 的专家计算。|正确，遗漏存储和通信|
|C|选中十六个专家就只需要存十六个专家的参数。|混淆单次访问与总存储|

![同一 MoE 问题的候选回答与排序](images/moe-ranking.png){#fig-pref-ranking}

训练记录至少保存 `prompt`、`candidates`、`ranking=[A,B,C]` 和 `criteria`。把提示改成「用一句话定义稀疏激活」，B 可能排在 A 前面。若丢掉提示，同一对回答会留下看似冲突的标签。

从 $A\succ B\succ C$ 可以拆出 $(A,B),(A,C),(B,C)$ 三对。一个有 $K$ 条候选的全排序最多提供 $K(K-1)/2$ 对比较，八个回答就有 28 对。它们共享题目和回答，一次错误判断可能同时影响七对。InstructGPT [[1]](#ref-1) 将一道题的多条回答放在一起打分，复用分数计算各对损失，还能避免把高度相关的比较当作独立样本分散到多次更新中。

## 用偏好对训练奖励模型

### 从分差到概率

用 $x$ 表示原提示，奖励模型分别输出 $r_A=r_\phi(x,A)$ 和 $r_B=r_\phi(x,B)$。Bradley–Terry 模型 [[2]](#ref-2) 用分差预测评审者更喜欢 A 的概率。设一次前向得到 1.4 和 0.4，则

$$
P_\phi(A\succ B\mid x)=\sigma(r_A-r_B)=\frac{1}{1+e^{-1}}\approx0.731.
$$

训练时观察到 A 胜出，最小化 $-\log P_\phi(A\succ B\mid x)\approx0.3133$。两个分数同时加 10，概率不变。分差有训练约束，绝对零点却无法从这对比较中确定。在线使用时，新候选 D 只需一次评分前向就能得到 $r_\phi(x,D)$。它不需要评审者再拿 A 与 D 配对。

### 在哪里评分，评分器输出什么

过程监督 [[3]](#ref-3) 决定评价落在解答的哪些位置。生成式评审 [[4]](#ref-4) 决定评价过程是否也产生文本。两个选择可以组合。

|监督粒度|标量评分|生成式评审|
|---|---|---|
|整条回答|给 A 一个总体分|列出 A 涵盖的代价后给出选择|
|过程步骤|分别给路由解释和存储推断打分|指出 C 从激活数推到存储量时遗漏的前提|

同一回答还可以生成 $k$ 份评价。@fig-pref-grm 的横轴是评审采样数，红线用另一层 Meta RM 筛选评审，蓝线聚合投票。DeepSeek-GRM-27B [[5]](#ref-5) 在该实验中从一次增加到 32 次，红线约从 68 升到 73，蓝线升到约 71，其他模型的曲线更早趋平。

![DeepSeek-GRM 的评审采样次数与基准得分，论文原图](images/paper-deepseek-grm-sampling.png){#fig-pref-grm width=85%}

横轴每前进一格，采样次数翻倍。最后一次翻倍只使红线上升约半分，还要支付 Meta RM 的前向开销。系统可以共享相同评审前缀的 Prefill，分叉后的评语仍要各自 Decode、保存 KV Cache 或递归状态。把预算用于多写一个候选还是多评一次已有候选，要看错误主要来自候选集缺少好答案，还是评委没有认出好答案。

|反馈方式|如何复核|容易漏掉的错误|
|---|---|---|
|验证器|复算激活参数或运行程序|结果正确但推理错误|
|评分细则（Rubric）[[6]](#ref-6)|逐项检查计算、存储、通信|机械复述关键词|
|环境奖励|执行任务并读取最终状态|测试覆盖不足，详见[长轨迹学习](../06-AgenticRL/section.qmd)|

::: {.callout-note collapse="true"}
### 进阶复算：用两个路由样例检查候选 C

考虑下面这个仅检查访问集合大小的最小测试。两组输入的 Token 数与 Top-k 都相同，分别覆盖完全重叠和互不重叠的路由。令候选函数接收二维整数列表。

```python
def verify(count_experts):
    a, b = list(range(16)), list(range(16, 32))
    cases = [([a, a.copy()], 16), ([a.copy(), b], 32)]
    return int(all(count_experts(rows) == n for rows, n in cases))
```

只返回 Top-k 的实现能通过第一项。返回访问次数的实现能通过第二项。两项同时检查仍会放过「两行相同就返回 16，否则返回 32」的实现。加入部分重叠、空批次和随机排列后，再用独立集合运算复核，可以暴露这类捷径。真实提交还需要隔离执行，区分程序超时、测试服务故障和答案错误，避免把基础设施故障记为负奖励。
:::

## 用偏好对直接优化策略

奖励模型和 DPO [[7]](#ref-7) 可以从同一条偏好记录出发。前者学习给新候选打分，后者直接比较当前策略与参考策略在 A、B 上的序列概率。先固定提示和回答边界，只对回答 Token 的条件对数概率求和。

|回答|参考模型|当前策略|相对变化|
|---|---:|---:|---:|
|A，优选|−15|−12|+3|
|B，次选|−14|−16|−2|

相对偏好边际 $h=3-(-2)=5$。参考模型原来更偏向 B，当前策略已经转向 A。取 $\beta=0.2$，单对损失为

$$
-\log\sigma(\beta h)=\log(1+e^{-1})\approx0.3133.
$$

这里与前面奖励模型的损失碰巧相同，因为两次送入 $\sigma$ 的数都是 1。一个来自两个标量评分，另一个来自四个序列对数概率。若 A、B 的当前对数概率同时下降 2，边际仍为 5。DPO 奖励的是相对变化，不能保证 A 本身的概率一定上升。

::: {.callout-note collapse="true"}
### 推导：从 KL 正则目标反解奖励

固定 $x$，把完整回答当作一个动作。希望策略 $\pi$ 提高期望奖励，同时限制它偏离参考分布 $\pi_{\rm ref}$ 的程度。令 $\beta>0$，将策略限制在参考分布的支持集内，假定下文的配分函数有限。写 $\pi_y=\pi(y\mid x)$，$q_y=\pi_{\rm ref}(y\mid x)$，$r_y=r(x,y)$，则目标为

$$
\begin{aligned}
J(\pi)&=\mathbb E_{y\sim\pi}[r(x,y)]
-\beta D_{\rm KL}(\pi\Vert\pi_{\rm ref})\\
&=\sum_y \pi_y\left(r_y-\beta\log\frac{\pi_y}{q_y}\right).
\end{aligned}
$$

加上归一化约束 $\lambda(\sum_y\pi_y-1)$，对每个 $\pi_y$ 求导。驻点满足 $r_y-\beta(\log(\pi_y/q_y)+1)+\lambda=0$。把与 $y$ 无关的项归入归一化常数，得到

$$
\begin{gathered}
Z(x)=\sum_y q_y e^{r_y/\beta},\\

\pi^*(y\mid x)=\frac{\pi_{\rm ref}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
\end{gathered}
$$

代回原式可得 $J(\pi)=\beta\log Z(x)-\beta D_{\rm KL}(\pi\Vert\pi^*)$。KL 非负，证明这个解确实达到最大值。若两个回答相差一个奖励单位，相对于参考策略，最优策略把两者的概率比放大 $e^{1/\beta}$ 倍。因此给定外部奖励时，$\beta$ 越大，倾斜程度越小。

反过来解出让该策略最优的奖励，

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\rm ref}(y\mid x)}
+\beta\log Z(x).
$$

计算 $Z(x)$ 需要遍历可能的回答，但 Bradley–Terry 只需要同一问题的奖励差。第二项正好是先前无法辨识的题目常数。用参数化策略 $\pi_\theta$ 表示待学习的最优策略，定义

$$
\begin{gathered}
\Delta_\theta(x,y)=\log\pi_\theta(y\mid x)-\log\pi_{\rm ref}(y\mid x),
\\
 h=\Delta_\theta(x,y^+)-\Delta_\theta(x,y^-).
\end{gathered}
$$

两个 $\beta\log Z(x)$ 抵消，得到 DPO 论文第 4 节 [[7]](#ref-7) 的偏好似然目标。

$$
\boxed{\mathcal L_{\rm DPO}
=-\mathbb E_{(x,y^+,y^-)\sim\mathcal D}
\log\sigma\!\left(\beta h\right)}
$$

因此 $\beta\Delta_\theta$ 是选定零点后的一种隐式奖励。DPO 可以用固定偏好对直接训练，省去显式 RM 和训练环内的在线采样。推导依赖偏好模型与参考支持集，有限数据、受限模型容量和优化误差都会影响实际结果。仅凭这条等式不能保证两条训练路径最后生成相同的回答。
:::

[原论文图 2 左图](https://openreview.net/attachment?id=53HUHMvQLQ&name=pdf#page=6)比较情感控制任务的期望奖励和相对参考策略的 KL。先固定横轴上相近的 KL，再看各方法纵轴上的奖励。例如横轴 KL 接近 5 时，黄色 DPO 点接近 1.0，红色 PPO 点约为 0.7。这个比较限于图中的 IMDb 任务。右图使用摘要任务的胜率，不能把两个面板的读数混在一起。

::: {#fig-dpo-frontier layout-ncol=2}
![情感控制的奖励与 KL](images/dpo-frontier.svg)

![摘要胜率与温度](images/dpo-tldr.svg)

Rafailov 等原图 2 [[7]](#ref-7)，两个任务采用不同指标。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
:::

[调整四个序列对数概率，观察损失如何变化](images/dpo.html)

::: {.callout-note collapse="true"}
### 进阶实现：从回答掩码到 DPO 损失

对自回归 LLM，完整回答的对数概率来自每个真实目标 Token 的条件对数概率之和，

$$
\log\pi_\theta(y\mid x)=
\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

训练时已经知道两条回答，可以一次并行前向读出各位置分布。位置 $i$ 的 logits 预测位置 $i+1$，因此标签与回答掩码都要向前错一位。下面用 PyTorch 示意。输入批次前半为胜者、后半为对应败者，`answer` 在回答及约定计入的 EOS 上为真，Prompt 和 Padding 为假。两次模型前向都要传入正确的注意力掩码。

```python
import torch
import torch.nn.functional as F

def sequence_logp(logits, ids, answer):
    targets = ids[:, 1:]                 # 原始词表 ID
    mask = answer[:, 1:].bool()
    logp = logits[:, :-1].float().log_softmax(-1)
    token = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token.masked_fill(~mask, 0).sum(-1)

def pair_loss(policy_logp, reference_logp, beta=0.2):
    delta = policy_logp - reference_logp.detach()
    chosen, rejected = delta.chunk(2)
    return -F.logsigmoid(beta * (chosen - rejected)).mean()
```

例如拼接序列为 $[x_1,x_2,A_1,A_2,\mathrm{EOS},\mathrm{PAD}]$，目标掩码移位后为 $[0,1,1,1,0]$。第一个回答 Token 的概率来自 $x_2$ 位置。若把最后一个 Prompt 位置的 logits 一并删去，恰好漏掉了这一项。示例显式构造完整词表的 FP32 对数概率，长序列实现可分块计算目标 logit 与 log-sum-exp 的差，减少临时存储。

长度同样会影响结果。两条回答每 Token 相对参考都改善 0.01，长度分别为 100 和 500，累计改善就是 1 和 5。长回答也可能累积更多负项，偏差方向取决于逐项差值。应该按长度差分桶检查胜率，确认双方的终止、截断和模板规则一致。直接把求和换成平均会改变隐式奖励的定义。
:::

## 奖励可靠性与评分成本

成对准确率高也可能漏掉最重要的那一次错误。八条回答共有 28 对，仅把第一名和第二名排反，仍可答对 27 对，最终交付的答案却变了。RewardBench 2 [[8]](#ref-8) 用多技能评测和更有挑战性的候选比较检验奖励模型。训练服务还应按当前策略版本留出样本，分别报告完整候选集的正确答案覆盖率、选中答案的正确率，以及两者的差距。

位置偏差可以在交换顺序后把裁决映射回原回答，统计翻转率。长度偏差可以给同一内容添加不改变结论的冗余段落，检查分数增量。分布漂移则要在新旧策略的回答上用同一组题、同一批独立评审复测。若旧策略主要混淆激活和存储，新策略主要漏算通信，旧验证集上的高分就很难代表当前的区分能力。

模型学会利用测试遗漏或冗长偏好获取高分，称为 Reward Hacking。持续优化代理指标后，独立质量先升后降，是奖励过度优化（Reward Overoptimization）的一种表现。Gao 等 [[9]](#ref-9) 比较了 Best-of-$N$ 和 RL 两种优化方式，在可控实验中用更强模型充当独立奖励来源。下面用一个能精确计算的分布分离出筛选本身的影响。

假设每次独立生成有三种结果。普通回答的代理分与任务分均为 0.2，优质回答的两项分数为 0.8 和 1，能钻评分漏洞的回答为 1 和 0.1。设后两类概率分别为 $p,q$。按代理分选第一名，只要出现一次漏洞回答，它就会胜出。令 $a=(1-q)^N$ 为未遇到漏洞的概率，$b=(1-p-q)^N$ 为全部普通的概率，则

$$
\begin{aligned}
\mathbb E[R_{\rm proxy}]&=(1-a)+0.8(a-b)+0.2b,\\
\mathbb E[Q_{\rm task}]&=0.1(1-a)+(a-b)+0.2b.
\end{aligned}
$$

<iframe src="images/risk.html" title="候选筛选中的奖励过度优化" width="100%" height="660" style="border:0"></iframe>

Gao 等 [[9]](#ref-9) 的[原论文图 1](https://proceedings.mlr.press/v202/gao23h.html)中，随着优化继续，代理奖励仍可提高，独立强模型给出的奖励却开始回落。这是受控实验中两套模型的分歧。上面的教学分布只演示筛选怎样放大错误，不能据此估计人类偏好会下降多少。

|组件|每批需要执行什么|可复用的结果|主要成本|
|---|---|---|---|
|离线参考分数缓存|按固定模板计算 A、B 的对数概率和|权重、掩码和输入都不变时可跨轮读取|首次前向和缓存读写|
|在线 RM 前向|对每个新候选评分|完全相同的输入与模型版本|输入处理和权重驻留|
|生成式评审|读候选，再生成评语与判决|相同评审前缀|逐步 Decode 与 KV Cache|
|规则验证|运行判定程序|确定性输入、规则和环境均相同时的结果|执行时间和并发容量|

::: {.callout-note collapse="true"}
### 进阶复算：512 条候选的评分、生成与缓存

用全书的两种教学模型处理相同的 64 个 Prompt，每题 $K=8$ 条候选，Prompt 长度 $P=512$，回答长度 $L=2048$，平均评语长度 $J=512$。为单独观察评分成本，假设每条候选独立处理，无前缀复用，不计评审模板、Padding 和重试。模型名表示 Backbone 预算，存储按十进制 GB 和 BF16 每参数 2 字节计算。

| 模型规格 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---:|---:|
| 层结构 | 16 组，每组 3 层 GDN 加 1 层 GQA | 48 层 DSA |
| FFN | 每层稠密 | 256 选 16，另有 1 个共享专家 |
| Backbone 总参数 | 50.417B | 501.385B |
| 每 Token 激活 Backbone 参数 | 50.417B | 39.340B |
| BF16 Backbone | 100.833 GB | 1,002.770 GB |
| 独立 N-gram 表 | 160 GB | 160 GB |
| 整模 BF16 权重与表 | 260.833 GB | 1,162.770 GB |

MoE 每个 Token 只调用部分专家，同一批的不同 Token 却可能覆盖大多数专家。例如假设各 Token 独立均匀选 16 个不同专家，$m$ 个 Token 预计覆盖 $256[1-(1-16/256)^m]$ 个路由专家。$m=64$ 时已接近 252 个。真实路由可能集中在少数专家，但按 40B 激活量预算 80 GB 权重，无法容纳完整参考模型。表中的 N-gram 表默认驻留主机，整模存储也不能全部算作单卡 HBM。

令 $B$ 为 Prompt 数，$n=BK$。策略 Prefill 处理 $nP=262{,}144$ 个逻辑 Token，生成 $nL=1{,}048{,}576$ 个回答 Token。标量 RM 要把 Prompt 和回答重新读一遍，$F=n(P+L)=1{,}310{,}720$。生成式评委每条评审 $k$ 次时，

$$
\begin{gathered}
F_{\rm judge}=kF,\quad D_{\rm judge}=knJ,\\
\frac{F_{\rm judge}+D_{\rm judge}}{F}
=k\left(1+\frac{J}{P+L}\right).
\end{gathered}
$$

默认 $k=1$ 时多生成 262,144 个 Token，相当于标量评分工作量的 20%。这里统计输入和输出的逻辑长度，首个输出可由 Prefill 末位预测，实际 Decode 调用次数要按引擎的首 Token 约定统计。

下面切换模型和反馈路径，观察结构、权重和当前工作量。蓝绿两条曲线始终给出同一批候选分别采用标量与生成式评审的对照。额外模型按与策略同规格、独立存储算，标量模型用 6,145 参数的头替换独立词表投影。DPO 将现成候选两两配成不重叠的偏好对。有效率 $\eta$ 表示候选中最终有可用反馈的比例，DPO 按完整保留或丢弃一对计。

<iframe src="images/workload.html" title="两种骨干下的奖励计算工作负载" width="100%" height="1040" style="border:0"></iframe>

默认每条有效回答分摊 $(F_{\rm judge}+D_{\rm judge})/(n\eta)=3840$ 个额外逻辑 Token，标量路径为 3200。把评审次数从 1 提到 2，若有效率从 80% 提高到 100%，仍需 6144 个 Token。一般地，在长度不变且不共享前缀时，只有 $k_2/k_1<\eta_2/\eta_1$ 才会降低这项单位成本。有效率只衡量可用数量，若增加评审显著减少高分误判，还应把独立复核通过率纳入分母。

把模型从 Dense 换到 MoE，逻辑 Token 数不变，改变的是每个 Token 经过哪些矩阵、访问哪些状态、专家之间如何通信。若以实测聚合吞吐 $v_f,v_d$ 分别表示输入处理和生成速度，串行估计为 $T_{\rm judge}\approx kF/v_f+knJ/v_d$。当 $v_f/v_d>(P+L)/J=5$，仅占输入长度五分之一的评语反而耗时更长。并发服务还要实测排队、批大小和缓存占用，不能从 20% 直接推算延迟。

### 把参考模型移出训练循环

四种路径还需要完成策略更新。下表把已有离线偏好集作为 DPO 的起点，在线三列从策略采样开始。表中 Verifier 假设完全由外部程序实现。

| 系统组件 | Scalar RM + RL | Verifier + RL | Generative RM + RL | Offline DPO |
|---|---|---|---|---|
| 策略生成 | 需要 | 需要 | 需要 | 训练环内无需 |
| 参数化评审 | 标量模型 | 无 | 生成式评委 | 无 |
| 奖励 Decode | 无 | 无 | 有 | 无 |
| Reference | 依 RL 目标 | 依 RL 目标 | 依 RL 目标 | 经典目标需要参考值 |
| Critic | 依算法 | 依算法 | 依算法 | 无 |
| 外部执行 | 可选 | 必需 | 可选 | 可用于建对 |
| 策略反向 | 需要 | 需要 | 需要 | 需要 |
| 额外工作 | 奖励前向 | 执行与回放 | 评审生成及聚合 | 成对序列及参考计算 |

外部验证路径在实验中显示零个额外模型 Token，仍需执行 512 次验证。若每次占用一个工作进程 $t_v$ 秒，$W$ 个进程均匀分工且耗时相同，执行时间为 $\lceil512/W\rceil t_v$。真实代码任务还要记录超时率与最慢一批的尾延迟。预计算 DPO 路径的零值同样只表示当次更新不再运行参考模型。

对默认的 256 对离线样本，策略每轮读入 $2\times256\times2560=1{,}310{,}720$ 个位置。若把这批序列一次前向的矩阵计算量记为 $C$，前向加反向约为 $3C$。每轮现算同规格参考值需再加 $C$。训练 $E$ 轮，现算约 $4EC$，缓存后约 $(3E+1)C$。三轮对应 $12C$ 和 $10C$。这只是矩阵主导估计，不包括激活重算、优化器、注意力状态更新或通信。若展开每题全部 28 对并逐对执行，每题要读 56 条序列，恰好是当前 8 条的 7 倍。

对于冻结参考和固定序列，经典 DPO 每条只需一个 FP32 对数概率和。512 条共 2,048 字节，另计索引和版本元数据。TRL 的 `precompute_ref_log_probs` [[10]](#ref-10) 支持在训练前算好这些值。这样可以分阶段加载模型，释放约 1.003 TB 的 MoE 参考骨干存储，独立的 N-gram 表还可释放 160 GB。首轮即使没有减少总前向次数，也能避免两套完整权重同时驻留。

缓存键应包含参考权重版本、实际 Token 序列、回答掩码和规约方式。检查时抽取若干样本重新前向，逐条比较缓存值，再比较配对后的 $h$。换模板、改截断或刷新参考策略后必须重算受影响的记录。若改为逐 Token 加权，仅存一个序列和已不足以恢复每一项。
:::

## 总结与思考

如果只想让模型在已有 A、B 之间更偏好 A，可以先用固定偏好对训练 DPO。如果下一轮还要比较大量新回答，就要为评分器或验证器留出预算。把 C 改成一句更长、更流畅的错误解释，再交换候选顺序。哪一项独立检查会让你停止使用当前评分器？

## 参考与引用

1. []{#ref-1}**原始论文** Ouyang 等，[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，NeurIPS 2022，arXiv:2203.02155
2. []{#ref-2}**原始论文** Bradley、Terry，[RANK ANALYSIS OF INCOMPLETE BLOCK DESIGNS: THE METHOD OF PAIRED COMPARISONS](https://doi.org/10.1093/biomet/39.3-4.324)，Biometrika 39(3–4)，324–345，1952
3. []{#ref-3}**原始论文** Lightman 等，[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)，ICLR 2024，arXiv:2305.20050
4. []{#ref-4}**原始论文** Mahan 等，[Generative Reward Models](https://arxiv.org/abs/2410.12832)，2024，arXiv:2410.12832
5. []{#ref-5}**原始论文** Zijun Liu 等，[Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495)，2025，arXiv:2504.02495
6. []{#ref-6}**原始论文** Gunjal 等，[Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](https://arxiv.org/abs/2507.17746)，2025，arXiv:2507.17746
7. []{#ref-7}**原始论文** Rafailov 等，[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)，NeurIPS 2023，arXiv:2305.18290
8. []{#ref-8}**原始论文** Malik 等，[RewardBench 2: Advancing Reward Model Evaluation](https://arxiv.org/abs/2506.01937)，2025，arXiv:2506.01937
9. []{#ref-9}**原始论文** Gao 等，[Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)，ICML 2023，arXiv:2210.10760
10. []{#ref-10}**官方文档** Hugging Face TRL，[DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer)
