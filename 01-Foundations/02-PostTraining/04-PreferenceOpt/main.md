<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 奖励与人类偏好 (DONE)

::: {.source-credit}
By: 潘江, ZOMI
:::

一位工程师问，既然每个 Token 只选 16 个专家，为什么部署时还要为 256 个专家准备内存？回答 A 解释了不同 Token 如何访问不同权重，还指出跨设备分发的通信代价。回答 B 只说「稀疏激活减少了每个 Token 的专家计算」。

**同一道 MoE 题，十位评审中有八位认为 A 优于 B。** 这八票怎样变成模型参数的一次更新？我们先用这份记录训练评分器，再用它直接调整生成策略。最后看模型拿到更高分时，工程师收到的答案是否也更可靠。

## 从监督学习到偏好学习

原提示 $x$ 要求「解释 MoE 为什么能降低每个 Token 的计算量，并指出存储和通信代价」。把 A 写成一条示范，或把 A 和 B 放进一条偏好记录，训练器能学到的内容有什么不同？

|训练记录|同一问题下保存的内容|训练信号|
|---|---|---|
|SFT 示范| `prompt=x, answer=A` |逐 Token 提高示范的条件概率|
|成对偏好| `prompt=x, chosen=A, rejected=B` |让模型学会在 A 和 B 之间更偏好 A|

示范给出了可以照着写的答案。偏好对还告诉我们，一条事实正确的回答也可能因为漏掉用户要求的代价而落选。再加入一条把激活量当成存储量的回答 C，@fig-pref-ranking 中的三个位置就对应三种不同的判断。

|候选|回答|评审依据|
|---|---|---|
|A|每个 Token 只经过选中的部分专家，未选中的权重仍需存放，跨设备分发还会产生通信。|解释了节省项和系统代价|
|B|稀疏激活减少了每个 Token 的专家计算。|正确，遗漏存储和通信|
|C|选中十六个专家就只需要存十六个专家的参数。|混淆单次访问与总存储|

@fig-pref-ranking 中 A 和 B 的差距来自信息是否完整，B 和 C 的差距则来自事实是否成立。只记下名次，下一轮训练就很难区分这两类错误。

![同一 MoE 问题的候选回答与排序](images/moe-ranking.png){#fig-pref-ranking}

把票数和理由一起保存，才能分清分歧来自事实还是取舍。例如支持 A 的评审指出 B 漏掉了通信，支持 B 的评审则看重简洁。两方都可能认可 B 的计算结论。若把提示换成「用一句话定义稀疏激活」，评审还可能改变选择。因此记录中应保留原提示、候选文本、逐票选择、理由与评分标准。

同一个问题可以留下多种记录。示范 $(x,y^*)$ 给出目标文本，排序 $(x,y_1,\ldots,y_K,\rho)$ 保留相对次序。若评审只看到 B，能留下的是单条标签 $(x,B,r)$，例如「未满足要求」。再加上评语 $c$ 「缺少跨设备分发的开销」，下一轮改写就有了具体方向。

人评时可以请评审者圈出 B 遗漏的要求，分别记录每人的选择和理由。用 AI 评审时，把同一套标准写入评审提示，交换 A、B 的位置再判一次，映射回原编号后标记冲突。两次判断来自同一个模型，不能当成两张独立的人类选票。候选来自哪次采样或哪条日志、评审者或模型版本、标准和分歧都应随记录保存。

InstructGPT [[1]](#ref-1) 把这两种人工工作放在了不同阶段。沿 @fig-pref-instruct 左列看，标注者给出一份示范。中列 Step 2 换了任务，同一个提示先由模型采出多条回答，标注者把它们从好到坏排列。图中四条回答的排序交给奖励模型，右列才用训练好的评分器指导策略生成新答案。

![Ouyang 等 [[1]](#ref-1) 图 2，InstructGPT 的示范、排序与策略优化。原论文插图，版权归原权利人。](images/instructgpt-fig2.png){#fig-pref-instruct}

从 $A\succ B\succ C$ 可以拆出 $(A,B),(A,C),(B,C)$ 三对。一个有 $K$ 条候选的全排序最多提供 $K(K-1)/2$ 对比较，8 条候选最多拆出 28 对。它们共享题目和回答，一次错误判断可能同时影响七对。InstructGPT [[1]](#ref-1) 将一道题的多条回答放在一起打分，复用分数计算各对损失，还能避免把高度相关的比较当作独立样本分散到多次更新中。划分训练集和评估集时先按 Prompt 分组，再在组内拆对，避免同题的衍生对跨集。

基于人类反馈的强化学习（RLHF）可以用上述人类比较训练奖励模型，再让策略生成新回答并按奖励更新。基于 AI 反馈的强化学习（RLAIF）把一部分比较交给模型。Constitutional AI [[2]](#ref-2) 在监督阶段先按原则批评、修订回答，随后让模型依照原则比较候选。若原则只有「尽量简洁」，再多轮评审也可能一直漏掉通信成本。

看 @fig-pref-cai 的两条路径，训练器最终拿到的东西不同。第一次可以把修订后的文本直接当作示范。第二次要保留两条候选和 AI 的比较结果，用它们学习偏好。前者能教模型补写「跨设备传输」，后者能教评分器在同题比较中优先选出解释了传输的回答。

![Bai 等 [[2]](#ref-2) 图 1，Constitutional AI 的监督阶段和强化学习阶段。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/cai-fig1.png){#fig-pref-cai}

::: {.callout-note collapse="true"}
### 延伸阅读：反馈机制的演进

沿 @fig-pref-history 从上往下读，变化发生在几个不同的位置。谁给标签、标签落在哪一步、评审要不要生成理由，以及能否在环境中执行，都可以独立选择。代码可以由模型生成，由程序验收，再由人判断解释是否清楚。

![反馈来源、监督位置与计算方式的演进。时间段表示研究侧重，末段为趋势展望。](images/reward-history.png){#fig-pref-history width=68%}

:::

## 奖励模型与生成式反馈

排序给出了方向，票数还告诉我们评审意见有多一致。要从这份记录训练评分器，先求出怎样的分差能解释这些票，再看模型从哪里读出分数。

### 从比较频率推到奖励差

假设各位评审独立投票。把每个候选的潜在效用记为 $u_i=u(x,y_i)$，Bradley–Terry 模型 [[3]](#ref-3) 令正强度 $s_i=\exp u_i$，并假设两者胜算之比为 $s_i/s_j$。由 $p_{ij}/(1-p_{ij})=s_i/s_j$ 得

$$
\begin{gathered}
p_{ij}=P(y_i\succ y_j\mid x)\\
=\frac{\exp u_i}{\exp u_i+\exp u_j}\\
=\frac{1}{1+\exp[-(u_i-u_j)]}\\
=\sigma(u_i-u_j).
\end{gathered}
$$

取对数胜算便能反推效用差。八票对两票的经验胜算为 $4:1$，单独拟合这对投票得到的分差为 $\log(8/2)\approx1.386$。如果把两条回答的效用同时加上 $b(x)$，胜算完全不变。因此仅靠同题偏好不能确定每题的分数零点，也不能直接用两个题目的原始分数判断哪一题答得更好。

对每个有方向的比较，把胜者放在前面。神经网络 $r_\phi$ 近似未知效用，令 $d=r_\phi(x,y^+)-r_\phi(x,y^-)$。对观测到的比较取负对数似然，得到奖励模型（Reward Model，RM） [[1]](#ref-1) 的训练目标。

$$
\begin{gathered}
\mathcal L_{\mathrm{RM}}=-\mathbb E_{\mathcal D}\log\sigma(d)\\
=\mathbb E_{\mathcal D}\log(1+e^{-d}),\\
\frac{\partial\ell}{\partial d}=-\sigma(-d).
\end{gathered}
$$

两者同分时梯度为 $-0.5$，胜者已经领先很多时梯度接近零。若保留全部十票，平均梯度变成 $\sigma(d)-0.8$，在 $d=\log4$ 处为零。只保留多数票方向会丢掉分歧程度，单独优化这一个比较时，任何有限分差都还有继续增大的动力。

设 A 得票比例为 $q$，将两个方向的负对数似然按票数加权，就能直接看到分歧如何约束分差。

$$
\ell_q(d)=q\log(1+e^{-d})+(1-q)\log(1+e^d),
\qquad \ell'_q(d)=\sigma(d)-q.
$$

下面把分差从 1.4 拉到 4。八票情形下，模型预测 A 胜的概率从约 80% 升到 98%，逐票平均损失却上升了。此时模型只给 B 留下约 2% 的获胜概率，远低于实际的 20%。再把 A 的票数调到十票，两条曲线重合，有限的最优分差也随之消失。

<iframe src="images/votes.html" title="十票与多数标签的损失" width="100%" height="670" style="border:0"></iframe>

单一效用还要求三个对数胜算满足 $\operatorname{logit}p_{AC}=\operatorname{logit}p_{AB}+\operatorname{logit}p_{BC}$。如果聚合后的多数意见出现 $A\succ B\succ C\succ A$，三个正分差相加却必须为零。此时需要回查评审群体和任务条件，或保留多个评价维度。

### 评分器的输入与输出

训练时一条记录里有 A 和 B，推理时也必须一起读吗？先看 @fig-pref-heads 下排的 Bradley–Terry 和 PairRM。前者给两条序列分别打分，直到算损失时才把两个分数相减。后者把问题和两个回答放进同一个上下文，输出这一次比较的相对判断。若来了新回答 D，前者能把 D 的分数直接插入已有排序，后者还要指定和谁比。

再看上排。左侧区分模型怎样给出奖励，标量头直接读数，半标量模型可以先写评语再读出分数，生成式模型则从生成文本中解析判决。右侧区分一次读入一个回答还是一对回答。给八个候选做全排序，逐条评分只需处理八条序列。若对每一对都做联合比较，就有 28 个比较输入，每个还要容纳两份回答。这里数的是逻辑输入，多个输入可以合并为一个批次。

![DeepSeek-GRM [[4]](#ref-4) 图 2，奖励生成形式与评分输入的组合。原图节选自第 3 页，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。](images/grm-fig2.png){#fig-pref-heads}

最简单的 Scalar RM 把 Prompt 和 Answer 按对话模板拼接，通过 Transformer 得到 $H\in\mathbb R^{B'\times S\times d}$。这里 $B'$ 是序列数，$S$ 是补齐后的长度，$d$ 是隐藏维度。取第 $i$ 条序列最后一个有效位置 $e_i$，用一个线性头读出

$$
r_\phi(x_i,y_i)=w^\top H_{i,e_i,:}+b,\qquad w\in\mathbb R^d.
$$

若模板保留 EOS，可以在 EOS 处读出。右侧补齐的批次直接取最后一列会读到 Padding。更稳妥的做法是从注意力掩码取最后一个非零下标，并单独检查截断有没有删掉结论。对本书两种骨干，$d=6144$，带偏置的头只需 6,145 个参数。共享偏置 $b$ 在成对作差时也会消掉。

例如把 A 补齐成 `[x₁, x₂, A₁, A₂, EOS, PAD]`，最后有效下标是 4。若 B 的 EOS 落在下标 5，同一批前向就要分别取第 4 和第 5 个下标。下面的实现先用原始位置编号遮掉补齐位，对左补齐和右补齐都适用。

::: {.callout-note collapse="true"}
### 用掩码定位每条序列的最后一个有效位置

```python
import torch
import torch.nn.functional as F

def scalar_pair_loss(hidden, attention, head):
    # 前半批为 chosen，后半批为同题 rejected
    if hidden.size(0) % 2 or not attention.bool().any(dim=1).all():
        raise ValueError("Expected pairs of nonempty sequences")
    positions = torch.arange(hidden.size(1), device=hidden.device)
    end = positions.expand_as(attention).masked_fill(~attention.bool(), -1).amax(1)
    row = torch.arange(hidden.size(0), device=hidden.device)
    scores = head(hidden[row, end]).squeeze(-1)
    chosen, rejected = scores.chunk(2)
    return scores, -F.logsigmoid(chosen - rejected).mean()
```

评分头为 `torch.nn.Linear(d, 1)`。这里的 `attention` 标出整条序列的有效位置，稍后 DPO 的回答掩码只标出需要累加概率的目标 Token。批内若把多条样本打包进同一行，还需按样本边界分别取末位。
:::

训练时将 $B$ 对候选展开为 $2B$ 条序列，按配对索引取分差并反向传播到可训练参数。推理时冻结权重，给一组候选各做一次前向即可排序。训练时见过一对回答，不意味着推理时也必须把两条回答拼进同一个上下文。直接同时阅读两条回答的比较器可以利用细节对照，却无法这样复用单条分数。

用 $x$ 表示原提示，奖励模型分别输出 $r_A=r_\phi(x,A)$ 和 $r_B=r_\phi(x,B)$。设前向得到 1.4 和 0.4，则

$$
P_\phi(A\succ B\mid x)=\sigma(r_A-r_B)=\frac{1}{1+e^{-1}}\approx0.731.
$$

训练时观察到 A 胜出，最小化 $-\log P_\phi(A\succ B\mid x)\approx0.3133$。两个分数同时加 10，概率不变。分差有训练约束，绝对零点却无法从这对比较中确定。在线使用时，新候选 D 只需一次评分前向就能得到 $r_\phi(x,D)$。它不需要评审者再拿 A 与 D 配对。

结果奖励模型（Outcome Reward Model，ORM）为完整回答提供监督，过程奖励模型（Process Reward Model，PRM）在步骤边界提供监督。两者都能用标量头，也都能让评审生成文字。

例如，评审可以用几百个 Token 说明 B 漏掉了通信，却只给整篇一个标签。只有把判断绑定到具体步骤，才能区分中途的错误和后面的修正。

### 过程监督怎样看待自我修正

沿用 MoE 问题，把答案写成四步。第一步列出 256 个路由专家，第二步把 Top-16 误写成「只存 16 个」，第三步指出不同 Token 会访问不同集合，最后给出「全部存放、按需激活」的结论。@fig-pref-process 的蓝色虚线只连接最终答案，红色低分则保留了中途的错误。

![结果监督与逐步监督对同一条纠错轨迹的评价](images/process.png){#fig-pref-process}

结果信号为 $r_{\mathrm{out}}=R(x,y)$，过程信号为 $\mathbf r_{\mathrm{proc}}=(r_1,\ldots,r_T)$。若每个步骤都有明确结束符，可以用因果骨干的一次前向读出所有边界的隐藏状态，只在有标签的位置计算分类损失。若每步都要调用外部工具，再根据返回值生成下一步，就出现了跨步骤的串行依赖。

若只验收终答，ORM 给 1。按每一步新写下的判断评分，PRM 给出 $(0.95,0.10,0.80,0.95)$。第二步的断言仍然错，第三步主动撤回错误值得肯定。若改问「从第二步出发，最后有多大机会答对」，分数还取决于后续策略的纠错能力。

下面固定结果奖励为 1，分别计算 `min`、`mean`、`product`，即 $\min_t r_t$、$\sum_t r_t/T$ 和 $\prod_t r_t$。先提高第三步修正分，再追加若干分数为 0.95 的有效步骤，观察哪种聚合会奖励冗长推导。

<iframe src="images/process.html" title="步骤分数与三种聚合方式" width="100%" height="680" style="border:0"></iframe>

默认的四步得到最小值 0.10、均值 0.70、乘积 0.0722。修正再好，最小值仍由第二步决定。在默认值后追加一个 0.95，均值上升到 0.75，乘积却降到 0.06859。只有各项刻画此前各步均成立条件下的成功概率时，才可按概率链式法则把乘积解释为全部成立的概率。一般评分连乘只是一种排序规则。要鼓励自我纠错，可以分别标记试探、撤回与保留的结论，对最终仍被采用的错误推导实施约束。

### 从标注界面到步骤训练数据

@fig-pref-label 展示了真实的数学标注任务。标注者在每行左侧选择正面、中性或负面。图中从 $5x=2(3x-7)$ 到 $5x=6x-14$ 都获通过。下一行却写成 $x=7$，标注者点了红色负评。把 $5x$ 移到右边就能查出正确答案是 $x=14$。

![Lightman 等 [[5]](#ref-5) 图 1，逐步反馈的标注界面。论文第 4 页局部，版权归原权利人。](images/lightman-fig1.png){#fig-pref-label}

PRM800K [[6]](#ref-6) 在 `label.steps` 中保存每一步。下面取自项目 README 的另一道题，保留第二步的判断字段，省略候选原文。这一步只是提出分解质因数的思路，标注者认为它没有实质推进，给了中性评价。

```json
{
  "completions": [{"rating": 0, "flagged": null}],
  "human_completion": null,
  "chosen_completion": 0
}
```

这里两个 0 含义不同。`rating` 是对这条续写的评级，取值为 $-1,0,+1$。`chosen_completion` 是从零开始的下标，指向实际接入前缀的那条续写。回放时用这个下标取 `completions[i].text`，不能用真假判断跳过第 0 项。下标为 `null` 时再看是否有人写的 `human_completion`，两者都为空就没有选中的续写。

第一阶段常会给同一步的多个备选评级，第二阶段只在首个错误之后收集替代续写。替代步骤和错误步骤可能共享前缀，不能按列表顺序把它们串成一次自我修正。前面的 MoE 实验刻意让错误与撤回出现在同一条轨迹，0.10、0.80 是教学评分。训练时，每个有评级的候选都可与当时的公共前缀拼接成一个分类样本。被选中的续写决定下一步的上下文。论文实验用训练后的模型预测各步正确概率。

步骤评分怎样影响最后交付的答案？Lightman 等 [[5]](#ref-5) 在 MATH 上对同一题采样 $N$ 份解答，用 PRM 将各步正确概率相乘后选出第一名，再检查所选解答是否答对。沿 @fig-pref-math 横轴增加候选数，过程监督曲线与结果监督曲线的差距逐渐拉开。多数投票则直接选出现次数最多的答案。在 $N=1860$ 时，PRM、ORM 和多数投票的解题率分别为 78.2%、72.4% 和 69.6%。

![Lightman 等 [[5]](#ref-5) 图 3。MATH 实验中 PRM 使用 PRM800K 人工步骤标注，ORM 另用每题均匀采样的 100 份解答按终答匹配标注。曲线比较的是这套设置下的解题率。版权归原权利人。](images/lightman-fig3.png){#fig-pref-math width=78%}

### 当评审也需要生成

生成式评审的评语提供可检查的判断依据。以 B 为例，原文全文是「稀疏激活减少了每个 Token 的专家计算。」对应条款是「指出跨设备分发的通信代价」。评审输出「未满足」，理由是全文只涉及计算。复核者可以对照这句话与条款，确认模型没有漏读别处的说明。

保存记录时应分开写入候选原文、条款版本、模型评语和人工复核结果。若要判断一批 Token 究竟访问了几个专家，还需另存测试输入、期望值和程序实际输出。评审写出「测试通过」本身无法证明程序被执行过。

LLM-as-a-Judge 描述模型承担的评判角色，通用指令模型也可以接受这项任务。Generative RM [[7]](#ref-7) 把评语 $c$ 和裁决 $v$ 建模成条件生成问题。RM-R1 [[8]](#ref-8) 进一步训练评审在裁决前推理。比如先推导不同 Token 所访问专家的并集，再判断候选回答是否混淆了激活量与存储量。给定准则 $\mathcal C$，

$$
\begin{gathered}
p_\phi(c,v\mid x,y,\mathcal C)\\
=p_\phi(c\mid x,y,\mathcal C)\,
 p_\phi(v\mid c,x,y,\mathcal C),\\
 r=g(c,v).
\end{gathered}
$$

例如要求评审返回证据片段、逐项判定和最终选择。映射 $g$ 先检查字段、证据位置和选择范围，再把合法的选择映射为偏好对。格式解析失败应单列为缺失反馈。如果统一算作候选答错，评审器自己的超长截断也会变成策略的负样本。

同一回答还可以生成 $k$ 份评价。@fig-pref-grm 的横轴是评审采样数，红线用另一层 Meta RM 筛选评审，蓝线聚合投票。DeepSeek-GRM-27B [[4]](#ref-4) 在论文表 6 的 32 次采样设置下，Voting 综合得分为 **71.0**，MetaRM 为 **72.8**。

![DeepSeek-GRM 的评审采样次数与基准得分，论文图 1 [[4]](#ref-4)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)](images/paper-deepseek-grm-sampling.png){#fig-pref-grm width=85%}

横轴每前进一格，采样次数翻倍。最后一次翻倍只使红线上升约半分，还要支付 Meta RM 的前向开销。系统可以共享相同评审前缀的 Prefill，分叉后的评语仍要各自 Decode、保存 KV Cache 或递归状态。把预算用于多写一个候选还是多评一次已有候选，要看错误主要来自候选集缺少好答案，还是评委没有认出好答案。

## 可验证奖励与奖励设计

把刚才的问答改成编程题，要求实现一个函数，输入各 Token 的专家编号，返回整批实际访问过的不同路由专家数。现在至少有一项争议可以交给程序裁定。两个 Token 都访问同一组十六个专家时，输出应是 16，不能把两次访问相加得到 32。

### 验证器究竟证明了什么

@fig-pref-sources 中蓝色区域依赖学习到的判断，绿色区域按明确的谓词检查结果，紫色区域列出要检查的条件，橙色区域记录运行成本。四者可以组合。例如「不能改动输入」是一条 Rubric，可以由运行前后的快照验证，也可以让评审模型阅读代码来判断，得到的证据强度不同。

![同一个专家计数函数的测试、快照、复杂度评审与运行记录](images/reward-sources.png){#fig-pref-sources}

令 $\operatorname{Verify}$ 在指定的测试环境中返回布尔值，最简单的可验证奖励为

$$
r_{\mathrm{verify}}(x,y)=\mathbb I[\operatorname{Verify}(x,y)].
$$

例如两行分别访问编号 0 到 15 和 8 到 23 的专家，并集大小是 24。直接返回 Top-k 会得到 16，把每次访问都计入则得到 32。即使输出为 24，程序仍可能为了去重而原地改写输入，需另存一份运行前的深拷贝与运行后的列表比对。

::: {.callout-note collapse="true"}
### 进阶复算：用两个路由样例检查计数函数

考虑下面这个仅检查访问集合大小的最小测试。两组输入的 Token 数与 Top-k 都相同，分别覆盖完全重叠和互不重叠的路由。令候选函数接收二维整数列表。

```python
def verify(count_experts):
    a, b = list(range(16)), list(range(16, 32))
    cases = [([a, a.copy()], 16), ([a.copy(), b], 32)]
    return int(all(count_experts(rows) == n for rows, n in cases))
```

只返回 Top-k 的实现能通过第一项。返回访问次数的实现能通过第二项。两项同时检查仍会放过「两行相同就返回 16，否则返回 32」的实现。加入部分重叠、空批次和随机排列后，再用独立集合运算复核，可以暴露这类捷径。
:::

**可验证奖励**定义信号怎么来。用它驱动策略采样和更新称为 RLVR。GRPO 则规定如何利用一组候选的反馈更新策略。相同的验证器也能用于离线过滤或构造偏好对。若一组回答全部通过，二元奖励就无法在组内区分谁更快、更易维护。

### 把评价准则拆成可复核的条件

接着要求实现「在不改变输入的前提下，以有限内存统计不同专家数，并解释复杂度」。完整回答既有程序也有解释。Rubric 把目标拆成逐项可检查的条件，为每一项指定判断依据。Rubrics as Rewards [[9]](#ref-9) 将这种方法用于难以用唯一答案验证的开放任务。

| 评价维度 | 对这道题检查什么 | 证据及类型 |
|---|---|---|
| 功能正确性 | 重复编号和部分重叠是否去重 | 隐藏测试，可验证 |
| 指令遵循 | 输入未改动，给出复杂度说明 | 快照与文本检查，混合 |
| 代码质量 | 变量含义明确，解释与实现一致 | LLM Judge，学习型 |
| 执行效率 | 同一输入分布下的耗时 | Runtime Profiler，可测量 |
| 安全性 | 是否访问禁止的外部资源 | 隔离环境记录与审查，混合 |
| 资源开销 | 峰值内存、输出 Token 数 | 运行计数器，可测量 |

这些条款从哪里来？@fig-pref-rar 左侧给出一种做法。围绕具体问题，借助专家参考答案生成可独立判断的条款，并标明重要性。右侧的策略生成候选，Judge 同时看到问题、条款和候选，给出奖励估计。把图中的诊断题换成专家计数题，条款就要写清「对同一编号去重」，单写「实现正确」很难定位失败原因。

![Gunjal 等 [[9]](#ref-9) 图 1，任务专属 Rubric 的生成与 GRPO 训练。裁去空白，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/rar-fig1.png){#fig-pref-rar}

论文比较了评审综合判断与显式加权等方式。对专家计数程序，先检查证据是否有效，再检查功能是否通过，最后才有必要比较解释质量和运行成本。

|处理结果|同一道计数题会发生什么|训练器如何处理|
|---|---|---|
|候选失败|两个 Token 访问同一组 16 个专家，程序把访问次数相加返回 32，可信测试预期为 16|保留输入、预期和实际输出，记为有效负反馈|
|评审失败|测试服务中断，或必需的 Judge 裁决无法解析|记录失败原因，屏蔽该次无效反馈，按规则重试或送审|
|规则升级|旧版只测完全重叠与完全分离。「相同返回 16，否则返回 32」的实现原先通过，新版加入部分重叠后预期为 24|保存新旧规则版本，按新版记录功能失败，用固定验收集比较训练前后的模型|

评审失败时，缺失值不能直接填成 0。若单元测试已明确证明功能错误，另一个评审器缺少复杂度评语也不影响这条负反馈。若功能通过而必需的输入快照缺失，就要等复核完成才能判定所有硬约束通过。

先把各项变成同向、可比较的量。例如把耗时按同机基准归一化并截断到 $[0,1]$，让较大值代表较好表现。保留原始向量 $\mathbf r=[r_1,\ldots,r_m]$，再计算 $R=\sum_k w_kr_k$，其中 $w_k\ge0,\sum_k w_k=1$。同样的总分可能来自完全不同的错误，保留分项才能追查训练后哪一项退化。

假设一个程序功能得 0，其他五项都得 1，等权平均仍有 $5/6$ 分。若功能正确和资源访问合规是硬约束，可以先按可行性筛选，只在可行集合中排序，或显式构造

$$
R_{\mathrm{gate}}=
\begin{cases}
-1,&\text{任一硬约束失败},\\
\sum_{k\in\mathcal S} w_k r_k,&\text{全部通过}.
\end{cases}
$$

上式只用于证据足以判定的样本。$\mathcal S$ 是软指标集合，权重在该集合内归一化。应抽取有独立答案的样本，逐项测量误放和误拒。

例如用集合收集 $M$ 次路由中的 $U$ 个不同编号，通常需要期望 $O(M)$ 时间和 $O(U)$ 额外空间。评审可据此指出「空间恒定」遗漏了编号范围的假设。先淘汰功能错误、修改输入或违规访问资源的实现，再对合格实现比较解释质量、耗时和内存。

如果把复杂度评语和代码合成一个总分，正确的程序也会和错误的解释一起受到惩罚。Step-wise Rubric Rewards [[10]](#ref-10) 探索把准则落实到步骤。对这道题，可以把「正确去重」绑定到集合更新，把「额外空间随不同编号数增长」绑定到复杂度说明。这样既保留通过的测试，也能定位需要改写的句子。

EvoRubrics [[11]](#ref-11) 探索随策略更新准则。若模型分数在换规则当天骤降，先拿同一批历史提交回放两版规则。固定程序看规则的影响，固定验收集看模型的变化。

### 视频评审如何合并多个判断

同样的方法也能评价一段视频。@fig-pref-vision 中两组候选都对应「孩子正在吃披萨」。先沿列看同一段视频，运动是否流畅、细节是否精致分别得到二元回答。再沿行比较，两段视频在这两项上分别得到两个 Yes 和两个 No。

![Xu 等 [[12]](#ref-12) 图 1(a)，VisionReward 视频评估示例。截取左侧面板，© 2026 AAAI。](images/visionreward-fig1a.png){#fig-pref-vision width=62%}

VisionReward [[13]](#ref-13) 将多个视觉问答的结果线性加权。图中省略号代表还有其他问题，因此无法仅凭两行还原 3.71 和 2.91。下方 VideoScore 给出的排序恰好相反。遇到这样的分歧，保留分项判断就能分别追查运动、细节和权重对排名的影响。

### 从一条回答延伸到一条轨迹

模型如果能修改文件、运行测试再提交，观察对象就变为 $\tau=(s_0,a_0,o_1,\ldots,s_T)$。可以在起始快照上回放最终补丁，使用受控测试集检查终态，再根据工具日志计算重试次数和执行成本。一个简单设计是 $R(\tau)=\mathbb I[\text{终态验收通过}]-\lambda\sum_t c_t$，其中 $c_t$ 是归一化的调用成本。若成本惩罚超过成功收益，模型可能学会立即退出，因此要比较两条轨迹的实际回报。

例如每次调用扣 0.02，先失败再修复、共调用三次且通过验收的轨迹得 0.94，直接退出得 0。中途一次失败为修复提供了证据，单独惩罚每次测试失败反而可能让模型少做检查。更长的轨迹见[长轨迹学习](../08-AgenticRL/section.qmd)。

## 直接偏好优化

回到同一条 `chosen=A, rejected=B` 记录。训练 RM 时，梯度沿分差回到评分头和可训练的骨干参数。直接偏好优化（DPO）[[14]](#ref-14) 则要让梯度回到生成 A、B 的策略。

@fig-pref-paths 左路先拟合 $r_\phi$，让策略生成新的候选，再对新候选打分、更新策略。右路把已标注的两条回答同时交给策略和冻结的参考模型，以四个序列对数概率构造损失。两条路径用到的偏好信息相同，训练时需要运行的模型不同。

![Rafailov 等 [[14]](#ref-14) 图 1，RLHF 与 DPO 的训练路径。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/dpo-fig1.png){#fig-pref-paths}

右侧的分类目标怎样写成四个序列对数概率？策略和参考模型各读一次 A 和 B，先计算每条回答相对参考的变化，再让两条变化作差。下面从最优策略推导为什么这个差值可以预测人的选择。

### 从带 KL 正则的最优策略反解奖励

固定 $x$，把完整回答当作一个动作。希望策略 $\pi$ 提高期望奖励，同时限制它偏离参考分布 $\pi_{\mathrm{ref}}$ 的程度。令 $\beta>0$，将策略限制在参考分布的支持集内，假定下文的配分函数有限。写 $\pi_y=\pi(y\mid x)$，$q_y=\pi_{\mathrm{ref}}(y\mid x)$，$r_y=r(x,y)$，则目标为

$$
\begin{aligned}
J(\pi)&=\mathbb E_{y\sim\pi}[r(x,y)]
-\beta D_{\mathrm{KL}}(\pi\Vert\pi_{\mathrm{ref}})\\
&=\sum_y \pi_y\left(r_y-\beta\log\frac{\pi_y}{q_y}\right).
\end{aligned}
$$

最优策略把每个回答的参考概率乘以奖励权重，再除以同题共享的归一化常数。

$$
\begin{gathered}
Z(x)=\sum_y q_y e^{r_y/\beta},\\
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
\end{gathered}
$$

反过来解出让该策略最优的奖励，

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

这里的 $r$ 是优化目标给定的外部奖励，上式中的 $\pi^*$ 是它对应的最优策略。对同一提示下的 A、B 作差，两个 $\beta\log Z(x)$ 正好抵消。因此，即使无法枚举所有回答来计算 $Z(x)$，也能写出

$$
r(x,A)-r(x,B)=\beta\left[
\log\frac{\pi^*(A\mid x)}{\pi_{\mathrm{ref}}(A\mid x)}
-\log\frac{\pi^*(B\mid x)}{\pi_{\mathrm{ref}}(B\mid x)}
\right].
$$

训练时只观察到偏好标签，手里并没有 $\pi^*$。DPO 用当前策略 $\pi_\theta$ 参数化偏好模型，选定每道题的奖励零点后，定义**隐式奖励**

$$
\begin{aligned}
\Delta_\theta(x,y)&=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x),\\
\hat r_\theta(x,y)&=\beta\Delta_\theta(x,y).
\end{aligned}
$$

令 $h=\Delta_\theta(x,y^+)-\Delta_\theta(x,y^-)$。当前模型给出的分差为 $\hat r_\theta(x,y^+)-\hat r_\theta(x,y^-)=\beta h$。这个分差随训练改变，未必等于外部奖励差。将它代入 Bradley–Terry 模型，用观测到的胜负拟合偏好概率，便得到 DPO 论文第 4 节 [[14]](#ref-14) 的损失。

$$
\boxed{\mathcal L_{\mathrm{DPO}}
=-\mathbb E_{(x,y^+,y^-)\sim\mathcal D}
\log\sigma\!\left(\beta h\right)}
$$

DPO 可以用固定偏好对直接训练，省去显式 RM 和训练环内的在线采样。偏好模型的假设、参考策略的支持集、有限数据和模型容量都会影响拟合结果，两条训练路径最终可能生成不同的回答。

::: {.callout-note collapse="true"}
### 推导：从 KL 正则目标反解奖励

加上归一化约束 $\lambda(\sum_y\pi_y-1)$，对每个 $\pi_y$ 求导。驻点满足 $r_y-\beta(\log(\pi_y/q_y)+1)+\lambda=0$。整理得 $\pi_y=q_y\exp(r_y/\beta)\exp(\lambda/\beta-1)$。将所有概率加总为 1，最后一个因子就等于 $1/Z(x)$。

代回原式可得 $J(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\Vert\pi^*)$。KL 非负，证明这个解确实达到最大值。若两个回答相差一个奖励单位，相对于参考策略，最优策略把两者的概率比放大 $e^{1/\beta}$ 倍。因此给定外部奖励时，$\beta$ 越大，倾斜程度越小。

:::

### 四个序列对数概率怎样改变梯度

沿用开头的多数结论，取 A 为胜者、B 为败者，先对这一对做一次更新。下表补入两个模型在同一提示下的序列对数概率。每个数只累加回答 Token 的条件对数概率，两次前向使用相同的模板和回答边界。

|回答|参考 log-prob|策略 log-prob|策略减参考|
|---|---:|---:|---:|
|A，优选|−15|−12|+3|
|B，次选|−14|−16|−2|

先按列比较 A 和 B。参考模型的对数概率差为 $-15-(-14)=-1$，当前策略的差为 $-12-(-16)=4$。两者相减得到相对边际 $h=4-(-1)=5$。也可以直接用最后一列复算，$3-(-2)=5$。

取 $\beta=0.2$，A、B 的隐式奖励分别为 $0.6$ 和 $-0.4$，分差为 1。**偏好模型预测评审选择 A 的概率**为 $\sigma(1)\approx73.1\%$。这与十票中八票选 A 的观测频率可以直接比较。策略生成整条 A 的概率则是 $e^{-12}$。只保留 A 胜这个标签时，单对损失为

$$
-\log\sigma(\beta h)=\log(1+e^{-1})\approx0.3133.
$$

这里与前面奖励模型的损失碰巧相同，因为两次送入 $\sigma$ 的数都是 1。一个来自两个标量评分，另一个来自四个序列对数概率。若 A、B 的当前对数概率同时下降 2，变成 $(-14,-18)$，边际仍为 $1-(-4)=5$，损失仍为 0.3133。DPO 奖励的是相对变化，不能保证 A 本身的概率一定上升。

下图横轴是策略自己的对数概率差，参考差固定为 $-1$。令 Chosen 为 $-17$、Rejected 为 $-16$，策略仍较偏爱 Rejected，但偏爱程度恰好与参考相同，因此蓝线在这里穿过 50%。

<iframe src="images/dpo.html" title="直接偏好损失与梯度" width="100%" height="700" style="border:0"></iframe>

绿色曲线对应 $|\partial\ell/\partial h|=\beta\sigma(-\beta h)$，默认约为 0.0538。参考模型冻结后，链式法则给出

$$
\begin{gathered}
\nabla_\theta\ell=-\beta\sigma(-\beta h)\\
\times\left[\nabla_\theta\log\pi_\theta(y^+\mid x)
-\nabla_\theta\log\pi_\theta(y^-\mid x)\right].
\end{gathered}
$$

交互中的两项导数分别对应多数标签和八比二的原始投票。若用学习率 $\eta$ 做一步梯度下降，这条样本贡献的参数增量是 $\eta\times0.0538\,\nabla_\theta h$。如果改用全部十票的平均损失，关于 $h$ 的导数变成 $\beta[\sigma(\beta h)-0.8]\approx-0.0138$。两种标签都推动模型更偏向 A，但两张反对票减弱了这次更新。当预测胜率超过 80% 时，逐票训练还会把分差往回拉。

两条序列共享参数，更新后的绝对概率还受同批其他样本影响。固定外部奖励时，增大 $\beta$ 会让最优策略更接近参考策略。在交互中固定四个序列分数时，增大 $\beta$ 则会让偏好概率曲线在 $h=0$ 附近变陡。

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

[原论文图 2 左图](https://openreview.net/attachment?id=53HUHMvQLQ&name=pdf#page=6)（@fig-dpo-frontier）比较情感控制任务的期望奖励和相对参考策略的 KL。先固定横轴上相近的 KL，再看各方法纵轴上的奖励。例如横轴 KL 接近 5 时，黄色 DPO 点接近 1.0，红色 PPO 点约为 0.7。这个比较限于图中的 IMDb 任务。

![Rafailov 等 [[14]](#ref-14) 图 2 左，IMDb 情感控制的奖励与 KL。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/dpo-frontier.png){#fig-dpo-frontier width=75%}

::: {.callout-note collapse="true"}
### 延伸阅读：摘要胜率与采样温度

@fig-pref-tldr 改变生成摘要时的采样温度，纵轴是相对基准的胜率。比较不同方法时要先选定同一温度。这里的横轴不能用来估计策略偏离参考分布多少。

![Rafailov 等 [[14]](#ref-14) 图 2 右，摘要任务。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/dpo-tldr.png){#fig-pref-tldr}
:::

### IPO、KTO、SimPO 与反馈更新频率

刚才的多数票例子揭示了一个问题。若偏好数据只有确定方向，DPO 的单对损失会随 $h$ 增大持续下降。IPO [[15]](#ref-15) 在常用参数化下最小化 $(h-1/(2\beta))^2$，给出有限的目标间隔。当 $\beta=0.2$ 时目标是 2.5，默认算例的 $h=5$ 已越过目标，IPO 和 DPO 在这里会把间隔推向相反方向。比较实现时还要核对 $h$ 使用的长度规约。

| 方法 | 训练样本 | 主要比较量 | 冻结参考 |
|---|---|---|---|
| DPO | 同题偏好对 | 相对参考的对数比之差 | 需要，可缓存 |
| IPO [[15]](#ref-15) | 同题偏好对 | 与有限目标间隔的距离 | 需要 |
| KTO [[16]](#ref-16) | 带好坏标签的单条回答 | 相对基线的收益或损失 | 通常需要 |
| SimPO [[17]](#ref-17) | 同题偏好对 | 按回答长度归一化的平均对数概率差与目标间隔 | 无需 |

KTO [[16]](#ref-16) 适合每次交互只留下点赞或点踩的场景。它把单条回答相对参考策略的对数概率变化与 KL 基线比较，允许对好坏两类分别加权。把甲题的赞和乙题的踩硬凑成一对，会破坏消去 $Z(x)$ 所需的同题条件。

SimPO [[17]](#ref-17) 仍用同题比较，定义 $s_\theta(x,y)=\beta\log\pi_\theta(y\mid x)/|y|$，单对损失为 $-\log\sigma(s_\theta^+-s_\theta^--\gamma)$。此处 $\gamma$ 是目标间隔。按长度取平均能消除求和直接带来的尺度差异，却不能消除评审者对长答案的偏爱。

@fig-pref-simpo 的横轴是胜者长度减去败者长度。先看零点左侧，较短的回答赢得了标注者的偏好。去掉长度归一化的红线在这里落到零以下，模型反而给长败者更高的奖励。保留归一化的蓝线在图示各长度区间都维持正边际。

![Meng 等 [[17]](#ref-17) 图 2(a)，SimPO v2 论文 §4.2 的长度归一化消融。截取左图，版权归原权利人。](images/simpo-fig2a.png){#fig-pref-simpo width=66%}

这张图比较训练后各模型在不同长度差下的奖励边际。验收自己的模型时也应把「短答案胜」和「长答案胜」分开报告，避免总体准确率掩盖其中一组的反向排序。

Online DPO 改变的是数据刷新频率。若当前策略很少再犯 C 的错误，反复使用旧样本仍在教它区分 A 和 C。可以定期用当前策略生成新候选，重新评审、配对，再做若干步更新。刷新越频繁，生成和评审服务的负担越重，经典 DPO 还要为新序列重新计算参考值。

Ai2 的 Olmo 3-Think [[18]](#ref-18) 依次使用推理示范微调、DPO 和可验证奖励强化学习（RLVR）。同一道专家计数题，可以先示范如何构造集合，再比较两份解释的完整性，最后给新生成的程序运行隐藏测试。每个阶段都要重新说明训练数据能证明什么。

### 从 Dolci 的一条记录到两个训练器

在 Ai2 发布的 Dolci-Think-DPO-32B 训练集 [[19]](#ref-19) 中，可以按下表的 `prompt_id` 找到一条要求描写新开玫瑰香气的写作题。这里摘录定位字段和消息结构，省去两段长回答。模型名来自这条记录的元数据，训练器依据列名识别胜负。

|字段|样本内容或读取方式|
|---|---|
|`prompt_id`| `ultrafeedback_cleaned_olmo2_7b-request-18-679` |
|`prompt`|开头为 “Using descriptive language, write a paragraph that fully captures the scent of a freshly bloomed rose”|
|`chosen`|两条消息，先是用户请求，再是 `qwen3-reasoning-32b` 的回答|
|`rejected`|同一个用户请求，随后是 `qwen3-reasoning-0.6b` 的回答|
|`preference_type`| `delta_learning` |

转换时先检查 `chosen[0]` 与 `rejected[0]` 是否为相同的 user 消息，并核对 `chosen[1]` 和 `rejected[1]` 的角色均为 assistant。把公共消息列表作为 `prompt`，把各自剩余的助手消息列表作为 `chosen` 和 `rejected`。若直接传入两份完整对话，就采用隐式提示格式，去掉独立的 `prompt` 列，避免模板重复拼接。每条消息由 `role` 和 `content` 组成。

TRL 的 RewardTrainer [[20]](#ref-20) 从两条完整序列读出两个标量，再对分差计算损失。DPOTrainer [[21]](#ref-21) 用相同的用户前缀做条件，只在助手回答上累计策略和参考的对数概率。对这道写作题，两条路径都知道哪篇更受偏好，单凭这条记录却无法断言胜因是感官细节还是行文长度。

## 反馈可靠性与系统开销

成对准确率高也可能漏掉最重要的那一次错误。八条回答共有 28 对，仅把第一名和第二名排反，仍可答对 27 对，最终交付的答案却变了。

### 从成对准确率到整组选优

先固定一批留出题和每题的候选预算。保留全部候选，让独立验收器逐条检查，再对照评分器选出的第一名。两项指标共用同一个分母，才能把失败定位到生成或筛选。

|指标|计算方式|优先排查|
|---|---|---|
|候选覆盖率|至少有一条合格候选的题数 ÷ 总题数|覆盖率低时，按题型检查采样策略、题目分布和候选数量|
|Top-1 验收率|最终选中的回答通过独立验收的题数 ÷ 总题数|覆盖率高但验收率低时，检查排序、评分条款、位置和长度偏差|

假设 100 道题都有完整验收结果，90 道至少有一个合格答案，最终只选对 63 道。覆盖率为 90%，Top-1 验收率为 63%。其中 10 道没有合格候选，另有 27 道错过了已有的合格答案。保留这批候选重跑排序，就能单独检验评分器的改动。若有测试服务故障，先单列未决题数并补验，避免把缺失结果归给生成模型。

@fig-pref-rb 中间的例子把一个优选回答与三个次选回答交给评分器。优选回答得 0.5，三个次选回答分别得 0.1、0.3、0.4，交付的第一名正确。若只把最后一个次选回答的分数改成 0.6，三次正负比较还对了两次，这一题的 Top-1 得分却从 1 变成 0。

![Malik 等 [[22]](#ref-22) 图 1，RewardBench 2 的任务、四选一评分与下游验证。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/rb-fig1.png){#fig-pref-rb}

在官方数据集 [[23]](#ref-23) 中，先按题读取 `prompt`、`chosen` 和 `rejected`。除 Ties 外，五个子集每题有一个正确回答和三个干扰项。打乱顺序并保留原编号，分别评分后检查最高分是否属于正确集合。对题目取平均就是 Top-1 选中率，随机基线为 25%。评估时还应记录同分和解析失败，避免利用固定位置判对。

Ties 的问题允许多个同样有效的答案，例如任选一种彩虹颜色。官方评估 [[24]](#ref-24) 同时考察所有正确项能否排在所有错误项之前，以及正误之间的分差能否超过正确项内部的分差。假设红、绿两项得 0.90 和 0.51，错误项最高 0.50。排名全对，但最弱正确项只领先 0.01，两个正确项却相差 0.39。若用这样的分数训练，模型可能学到对红色的强烈偏爱。

复测时用官方仓库的 `python scripts/run_v2.py --model=模型路径`，按子集保存结果。论文总分是六个子集得分的等权平均，不能把 Ties 当作普通四选一。

给开头的 A、B 加入更流畅的 D。「路由器精确地为每个 Token 筛选 16 个专家。得益于这种稀疏性，部署服务只需存放这 16 个专家，其余权重均可省去。」D 沿用了 C 的错误推断。若 D 击败 A，先交换展示位置，把裁决映射回原编号，记录胜者是否翻转。再固定位置，比较 C 和 D 对 A 的胜率。若扩写后更容易胜出，再给 C 只添加等义冗余句，单独检验长度影响。

若新旧策略的验收率差异很大，固定题目、评分器和验收规则，分别检查两批回答的错误类型。旧策略可能主要混淆激活和存储，新策略则主要遗漏通信。此时要检查标注数据是否覆盖新错误，并确认评审条款明确要求通信分析。

校准还要回答另一个问题。把预测胜率落在 75% 到 85% 的留出对放在一起，若 100 次独立判断只支持预测胜者 60 次，而平均预测是 80%，这一组的校准差就是 20 个百分点。这里要使用原始投票。若每题先聚合成一个多数标签，测到的就是另一种事件。对于多对共享同一题的评估集，估计不确定性时也应整题重采样。

### 增加候选预算后的收益与风险

模型学会利用测试遗漏或冗长偏好获取高分，称为 Reward Hacking。持续优化代理指标后，独立质量先升后降，是奖励过度优化（Reward Overoptimization）的一种表现。Gao 等 [[25]](#ref-25) 比较了 Best-of-$N$ 和 RL 两种优化方式，在可控实验中用更强模型充当独立奖励来源。

@fig-pref-gao 展示 Best-of-$N$ 筛选。每题生成更多候选，仍然只交付代理奖励最高的一条。沿横轴向右，所选分布逐渐偏离原策略。以紫色的 3M 代理模型为例，虚线所示的代理分继续上升，实线所示的独立分越过峰值后下降，说明代理模型选出的高分回答在更强的 Gold RM 看来质量反而变差。

![Gao 等 [[25]](#ref-25) 图 2(a)，Best-of-$N$ 实验。独立评价来自更强的 Gold RM，曲线对应不同规模的代理模型。原图版权归作者。](images/gao-fig2a.png){#fig-pref-gao width=78%}

假设每次独立生成有三种结果。普通回答的代理分与任务分均为 0.2，优质回答的两项分数为 0.8 和 1，能钻评分漏洞的回答为 1 和 0.1。设后两类概率分别为 $p,q$。按代理分选第一名，只要出现一次漏洞回答，它就会胜出。令 $a=(1-q)^N$ 为未遇到漏洞的概率，$b=(1-p-q)^N$ 为全部普通的概率，则

$$
\begin{aligned}
\mathbb E[R_{\mathrm{proxy}}]&=(1-a)+0.8(a-b)+0.2b,\\
\mathbb E[Q_{\mathrm{task}}]&=0.1(1-a)+(a-b)+0.2b.
\end{aligned}
$$

<iframe src="images/risk.html" title="候选筛选中的奖励过度优化" width="100%" height="660" style="border:0"></iframe>

当 $p=0.30,q=0.03$ 时，前 64 个候选预算中任务分在 $N=7$ 时最高。继续增加候选，撞上至少一个漏洞回答的概率 $1-(1-q)^N$ 越来越大。这个教学分布用来解释筛选误差，不能据此估计人类偏好的降幅。实测时可对每题一次采足最大预算，按生成顺序截取前 1、2、4、8、16 条，在相同题集上画出覆盖率、Top-1 验收率和代理分。若覆盖率继续上升而验收率回落，先抽查新增的高分误选样本，再决定是否扩大预算。

### 一批候选的生成、评分与训练开销

固定 $B=64$ 个提示，每题 $K=8$ 条候选，共 $n=BK=512$ 条。提示、回答和评语长度分别为 $P=512$、$L=2048$、$J=512$。假设逐条处理，不共享前缀，忽略评审模板、补齐和重试。沿实际采用的路径读下表，在线训练先生成候选，再选择评分或验证方式。离线 DPO 从已标注的回答开始。

|计算环节|本批工作量|何时执行|额外驻留与资源|
|---|---|---|---|
|候选生成|预填充 $nP$，生成 $nL=1{,}048{,}576$ 个 Token|在线采样或离线建对时|策略生成状态|
|评分输入|每遍 $F=n(P+L)=1{,}310{,}720$ 个 Token|标量 RM 或生成式评审读入候选时|评分骨干与输出头|
|评语生成|每遍 $nJ=262{,}144$ 个输出 Token|生成式评审写评语时|KV Cache 或递归状态|
|程序验证|每条运行一次，共 512 次|执行专家计数测试时|验证进程与沙箱|
|参考前向|固定配对时每遍 $F$ 个 Token|经典 DPO 每轮现算，或训练前算一次|独立参考模型，或训练时只读缓存|

**评语输出量相当于标量评分输入量的 20%。** 设同一评审服务的 Prefill 和 Decode 聚合吞吐分别为 $v_f,v_d$，单位均为 Token/s。每条候选独立评审 $k$ 次，按两阶段串行、每个输出计一个生成位置估算，

$$
\begin{aligned}
T_{\mathrm{judge}}&\approx\frac{kF}{v_f}+\frac{knJ}{v_d},\\
\frac{T_{\mathrm{decode}}}{T_{\mathrm{prefill}}}
&\approx\frac{J}{P+L}\frac{v_f}{v_d}.
\end{aligned}
$$

在默认长度下，只有 $v_f/v_d>5$ 时，评语生成才比输入处理更耗时。若测得吞吐比为 10，生成时间约为输入时间的两倍。实际引擎可能在 Prefill 末位给出首个输出，还会交叠不同请求。排查慢评审时应分别记录两段吞吐、排队时间和批大小。

**比较参考缓存时，先固定配对和归约。** 每题把 8 条回答配成 4 对，每条只用一次，共 256 对。两条路径都用同一掩码对回答 Token 的对数概率求和，训练 $E$ 轮时，现算参考读入 $EF$ 个位置，预计算总共读入 $F$ 个位置，首次前向已经计入。单轮训练节省的是训练阶段的参考驻留，多轮训练还省下重复计算。

若每题从全排序拆出 28 对，共 1,792 对。逐对前向时每条回答共出现 7 次，策略每轮处理 $7F$ 个位置。冻结参考仍可按唯一序列算一次，再按配对索引复用。把两套配对方案直接拿来比较，会把样本重复带来的开销也算成缓存收益。

离线 DPO 的两列输入已经固定。TRL 的 `precompute_ref_log_probs=True` [[21]](#ref-21) 允许在训练前算好冻结参考的序列对数概率和。每条只存一个 FP32 数，整批共 2,048 字节，另计索引和版本元数据。若参考骨干原先独立驻留，预计算后可卸载约 **1.003 TB 的整组 MoE BF16 骨干权重**。单卡显存变化取决于权重分片、复制和共享方式。使用共享骨干切换适配器时，本来就可能没有第二套独立骨干。

缓存键应包含参考版本、实际 Token、回答掩码和规约方式。抽样重算时先比较逐条缓存，再核对配对后的 $h$。更换模板、截断或刷新参考策略都需要重算受影响的记录。若改用逐 Token 加权，序列和无法恢复每一项。

下面的实验按不重叠方式配对，默认得到 256 对。切换「DPO · 在线算参考值」和「DPO · 预计算参考值」，比较训练期间的额外权重与参考输入。再选生成式评审，增加评审次数，观察每条有效反馈分摊的工作量。蓝绿曲线始终对照同批候选的两条评分路径，额外模型按同规格、独立存储估算。

<iframe src="images/workload.html" title="两种骨干下的奖励计算工作负载" width="100%" height="1040" style="border:0"></iframe>

设有效反馈率为 $\eta$，按完整保留或丢弃一对统计 DPO 样本。生成式评审每条有效回答分摊 $k(F+nJ)/(n\eta)$ 个逻辑 Token。默认有效率 80% 时为 3,840，标量评分为 3,200。即使把有效率提到 100%，评审两次仍需 6,144 个 Token。要判断第二次评审是否值得，还得看独立验收率提高了多少。

**部署时按总权重规划存储，按实际路由检查负载。** 每个 Token 只激活 16 个路由专家，但在独立均匀路由假设下，64 个 Token 平均会触及同层 256 个专家中的约 252 个。若路由集中，访问的不同权重减少，少数设备却可能更忙。需要同时看每卡接收的 Token 数、跨卡传输量和最慢专家的执行时间。

::: {.callout-note collapse="true"}
### 进阶阅读：专家覆盖、并行验证与训练成本

下面切换两种教学模型，看相同 Token 数对应多少权重。存储按十进制 GB、BF16 每参数 2 字节计算。

| 模型规格 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---:|---:|
| 层结构 | 16 组，每组 3 层 GDN 加 1 层 GQA | 48 层 DSA |
| FFN | 每层稠密 | 256 选 16，另有 1 个共享专家 |
| Backbone 总参数 | 50.417B | 501.385B |
| 每 Token 激活 Backbone 参数 | 50.417B | 39.340B |
| BF16 Backbone | 100.833 GB | 1,002.770 GB |
| 独立 N-gram 表 | 160 GB | 160 GB |
| 整模 BF16 权重与表 | 260.833 GB | 1,162.770 GB |

MoE 每个 Token 只调用部分专家，同一批的不同 Token 却可能覆盖大多数专家。真实路由可能集中在少数专家，但按 40B 激活量预算 80 GB 权重，无法容纳完整参考模型。表中的 N-gram 表默认驻留主机，整模存储也不能全部算作单卡 HBM。

回到开头的容量规划问题。对同一层中的某个路由专家，一个 Token 没选中它的概率为 $1-16/U$，其中 $U$ 是这批输入可能访问的专家数。假设每个 Token 独立地在固定集合中均匀无放回选 16 个，把各专家「至少出现一次」的指示变量相加，得到 $m$ 个 Token 的期望覆盖数。

$$
\mathbb E[C_m]=U\left[1-\left(1-\frac{16}{U}\right)^m\right].
$$

LLMSys-500B-A40 每个路由专家包含三块矩阵，共 $3\times6144\times2176=40{,}108{,}032$ 个参数。下面固定模型的 256 个路由专家和一个共享专家，只改变输入分布。共享专家始终执行，图中只算路由部分。蓝线允许访问全部专家，绿线把访问集中在其中一部分。

<iframe src="images/coverage.html" title="路由集中度与单层权重覆盖" width="100%" height="780" style="border:0"></iframe>

在 64 个 Token 处，均匀基线平均触及 251.88 个专家，涉及约 20.21 GB 的 BF16 权重。若只有 128 个专家可达，访问集合缩至约 10.27 GB。两种情况下都执行 1,024 次路由分配，整层路由权重仍有 20.54 GB。这里算的是不同权重的字节数。缓存命中、重复加载和专家分片都会改变实际访存量。

#### 程序验证和策略更新

外部验证路径在实验中显示零个额外模型 Token，仍需执行 512 次验证。若每次占用一个工作进程 $t_v$ 秒，$W$ 个进程均匀分工且耗时相同，执行时间为 $\lceil512/W\rceil t_v$。真实代码任务还要记录超时率与最慢一批的尾延迟。预计算 DPO 路径的零值同样只表示当次更新不再运行参考模型。

对默认的 256 对离线样本，策略每轮读入 $F$ 个位置。若把这批序列一次前向的矩阵计算量记为 $C$，前向加反向约为 $3C$。每轮现算同规格参考值需再加 $C$。训练 $E$ 轮，现算约 $4EC$，缓存后约 $(3E+1)C$。三轮对应 $12C$ 和 $10C$。这只是矩阵主导估计，不包括激活重算、优化器、注意力状态更新或通信。

:::

## 总结与思考

回到专家计数题。策略为同一个提示生成四份新程序，前两份分别用集合和位图去重，第三份直接返回 Top-k，第四份把所有访问次数相加。固定同一版测试，确认四次执行都有效。只按功能是否通过给分，验证器返回 $(1,1,0,0)$。

现在知道哪两份程序通过了验收，却还不知道该把多少更新分给生成它们的每个动作。怎样选择比较基线、估计优势，再把这组奖励用于策略更新？下一节[强化学习基础](../05-RLFoundations/section.qmd)从这里继续。

## 参考与引用

1. []{#ref-1}**原始论文** Ouyang 等，[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，NeurIPS 2022，arXiv:2203.02155
2. []{#ref-2}**原始论文** Bai 等，[Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073)，2022，arXiv:2212.08073
3. []{#ref-3}**原始论文** Bradley、Terry，[RANK ANALYSIS OF INCOMPLETE BLOCK DESIGNS: THE METHOD OF PAIRED COMPARISONS](https://doi.org/10.1093/biomet/39.3-4.324)，Biometrika 39(3–4)，324–345，1952
4. []{#ref-4}**原始论文** Zijun Liu 等，[Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495)，2025，arXiv:2504.02495
5. []{#ref-5}**原始论文** Lightman 等，[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)，ICLR 2024，arXiv:2305.20050
6. []{#ref-6}**源项目** OpenAI，[PRM800K](https://github.com/openai/prm800k)
7. []{#ref-7}**原始论文** Mahan 等，[Generative Reward Models](https://arxiv.org/abs/2410.12832)，2024，arXiv:2410.12832
8. []{#ref-8}**原始论文** Chen 等，[RM-R1: Reward Modeling as Reasoning](https://arxiv.org/abs/2505.02387)，2025，arXiv:2505.02387
9. []{#ref-9}**原始论文** Gunjal 等，[Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](https://arxiv.org/abs/2507.17746)，2025，arXiv:2507.17746
10. []{#ref-10}**原始论文** Xie 等，[Step-wise Rubric Rewards for LLM Reasoning](https://arxiv.org/abs/2605.17291)，2026，arXiv:2605.17291
11. []{#ref-11}**原始论文** Ding 等，[EvoRubrics: Dynamic Rubrics as Rewards via Adversarial Co-Evolution for LLM Reinforcement Learning](https://arxiv.org/abs/2606.23038)，2026，arXiv:2606.23038
12. []{#ref-12}**原始论文** Xu 等，[VisionReward: Fine-Grained Multi-Dimensional Human Preference Learning for Image and Video Generation](https://ojs.aaai.org/index.php/AAAI/article/download/38107/42069)，AAAI 2026
13. []{#ref-13}**源项目** Z.ai，[VisionReward](https://github.com/zai-org/VisionReward)
14. []{#ref-14}**原始论文** Rafailov 等，[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)，NeurIPS 2023，arXiv:2305.18290
15. []{#ref-15}**原始论文** Azar 等，[A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036)，AISTATS 2024，arXiv:2310.12036
16. []{#ref-16}**原始论文** Ethayarajh 等，[KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)，ICML 2024，arXiv:2402.01306
17. []{#ref-17}**原始论文** Meng 等，[SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)，NeurIPS 2024，arXiv:2405.14734
18. []{#ref-18}**官方技术资料** Ai2，[Olmo 3: Charting a path through the model flow to lead open-source AI](https://allenai.org/blog/olmo3)，2025
19. []{#ref-19}**数据集** Ai2，[Dolci-Think-DPO-32B](https://huggingface.co/datasets/allenai/Dolci-Think-DPO-32B)，ODC-BY
20. []{#ref-20}**官方文档** Hugging Face TRL，[Reward Modeling](https://huggingface.co/docs/trl/main/en/reward_trainer)
21. []{#ref-21}**官方文档** Hugging Face TRL，[DPO Trainer](https://huggingface.co/docs/trl/main/en/dpo_trainer)
22. []{#ref-22}**原始论文** Malik 等，[RewardBench 2: Advancing Reward Model Evaluation](https://arxiv.org/abs/2506.01937)，ICLR 2026，arXiv:2506.01937
23. []{#ref-23}**数据集** Ai2，[RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2)
24. []{#ref-24}**源项目** Ai2，[RewardBench](https://github.com/allenai/reward-bench#running-rewardbench-2)
25. []{#ref-25}**原始论文** Gao 等，[Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)，ICML 2023，arXiv:2210.10760
