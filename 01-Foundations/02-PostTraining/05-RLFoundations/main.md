<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.5 强化学习基础

::: {.source-credit}
By: 潘江, ZOMI
:::

请 LLM 把「二加三」写成完整算式，依次生成 `2`、`+`、`3`、`=`、`5`。验证器等到最后才返回 1。第五个 Token 有直接反馈，第一个 Token 当时没有收到任何奖励。如果把这条回答交给优化器，第一次选中 `2` 的概率应该增加多少？模型已经学会这道题以后，同样的 1 分还值得让它改动这么多吗？

上一节讨论了怎样评价回答。现在把评分器固定下来，观察这个分数怎样改变下一轮采样。@fig-rl-roadmap 右侧前五行标出了从建模到更新的五个步骤。先写出生成这条回答的概率，再求出提高期望得分的方向。价值估计给出同一前缀下的比较基准，新旧策略的概率比决定旧样本还能提供多少更新信号。近端策略优化（Proximal Policy Optimization，PPO）[[1]](#ref-1) 把这些量组合成可反向传播的损失。

![从决策建模到策略更新](images/roadmap.png){#fig-rl-roadmap width=70%}

## 强化学习与决策建模

如果下一轮模型在第三步选了 `4`，它接下来就要在 `2+4` 这个前缀上预测。策略的一次选择同时改变了本步的输出和下一步的输入。把输入的变化写进训练过程，才能说明模型究竟在优化哪些样本上的表现。

### 谁产生下一批训练数据

预训练通常从语料中取出一段文字，监督微调（SFT）从示范中取出一段回答。两者都可以把已知前缀送入网络，对给定的下一个 Token 求负对数似然。即使模型此时倾向于输出 `4`，只要示范写的是 `3`，下一位置仍能看到 `2+3`。一条示范里的所有前缀在前向计算开始前就已经确定。

沿 @fig-rl-loops 下半部的回路走一遍。策略（Policy）先生成行为，环境（Environment）返回后果，评分器给出奖励（Reward）。更新后的策略再次出发。同一组题目可以反复使用，回答及其前缀分布却随参数变化。系统必须等一批回答生成、评分并完成更新，才能得到新策略下的下一批回答。

![固定示范上的监督学习与在线强化学习](images/loops.png){#fig-rl-loops width=85%}

一次从起点出发、按策略连续采样的过程称为 Rollout。在线训练允许学习者继续向环境采样。离线强化学习（Offline RL）则只能使用已有交互记录。后者仍然需要估计采取某个动作之后的长期收益，但不能随时让新策略试一次来验证估计。

### 从一次交互到一条轨迹

OpenAI Spinning Up [[2]](#ref-2) 用 @fig-rl-env 区分了两条方向相反的信息流。Agent 将动作送入 Environment，环境把状态和奖励交还给 Agent。算式任务里，动作是一个 Token，环境把它追加到前缀，验证器在回答完成时同时检查题意与计算结果。因此即使续写成了 `2+4=6`，也只能拿到 0 分。

![智能体与环境之间的动作、状态和奖励（OpenAI [[2]](#ref-2)，[MIT 许可](images/spinningup-LICENSE.txt)）](images/agent-env.png){#fig-rl-env width=72%}

如果给定当前状态与动作，下一状态及奖励的条件分布就与更早的历史无关，可以用马尔可夫决策过程（Markov Decision Process，MDP）描述任务。有限时域内，剩余步数也可能影响最优选择，此时要把它包含在状态中。记

$$
\mathcal M=(\mathcal S,\mathcal A,P,R,\gamma,\rho_0).
$$

| 符号 | 含义 | 算式生成中的实例 |
|---|---|---|
| $\mathcal S$ | 状态空间 | 题目、已生成前缀与剩余预算 |
| $\mathcal A$ | 动作空间 | 词表中允许选择的 Token |
| $P(s'\mid s,a)$ | 环境转移概率 | 把所选 Token 追加到前缀 |
| $R(s,a,s')$ | 即时奖励函数 | 完成时验证算式，其余步为零 |
| $\gamma\in[0,1]$ | 折扣因子 | 未来奖励每隔一步乘一次 $\gamma$ |
| $\rho_0$ | 初始状态分布 | 题目抽样分布 |
| $\pi_\theta(a\mid s)$ | 与环境交互的参数化策略 | 在给定前缀下的下一词分布 |

从 $s_0\sim\rho_0$ 开始，第 $t$ 步采样 $a_t\sim\pi_\theta(\cdot\mid s_t)$，环境返回 $s_{t+1}$ 和 $r_t$。一次完整的任务称为一个 Episode，记录下来的状态、动作及奖励组成轨迹（Trajectory）。设任务在第 $T$ 次动作后终止，奖励由转移确定。按条件概率逐项展开，

::: {.table-responsive}
$$
\begin{aligned}
\tau&=(s_0,a_0,r_0,s_1,\ldots,s_{T-1},a_{T-1},r_{T-1},s_T),\\
p_\theta(\tau)&=\rho_0(s_0)\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t).
\end{aligned}
$$
:::

若同一转移还能随机产生不同奖励，应将 $P$ 换成联合核 $P(s_{t+1},r_t\mid s_t,a_t)$。对确定性的前缀追加，合法转移的概率为 1。给定题目后，路径的随机性都来自模型选词。若允许自主结束，选择 EOS 的概率也属于这条路径。

**奖励与回报。** $r_t$ 只描述这一步收到的反馈。站在动作发生前看，从这一步开始还能拿到的折扣奖励之和称为回报（Return）。训练希望提高从初始状态出发的期望回报，

::: {.table-responsive}
$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k=r_t+\gamma G_{t+1},
\qquad G_T=0,\qquad
J(\theta)=\mathbb E_{\tau\sim p_\theta}[G_0].
$$
:::

下表记录一条成功轨迹。先读动作、即时奖励和回报三列，旧概率、当前概率和价值会在后面逐列用到。这里固定一个五步任务，约定第五步提交答案即终止，不再采样 EOS。为便于手算，每个字符占一个 Token，表中第 $i$ 行对应 $t=i-1$。旧策略生成这条回答，当前策略在相同前缀上重新计算同一动作的概率。价值列来自采样时的预测，稍后用它计算优势。所有概率和预测值均为教学设定。

::: {.table-responsive}
| Token | 动作 | 旧概率 | 当前概率 | $r_t$ | $G_t$（$\gamma=0.99$） | 动作前价值 |
|---:|:---:|---:|---:|---:|---:|---:|
| 1 | `2` | 0.40 | 0.44 | 0 | 0.960596 | 0.30 |
| 2 | `+` | 0.50 | 0.45 | 0 | 0.970299 | 0.35 |
| 3 | `3` | 0.20 | 0.25 | 0 | 0.980100 | 0.40 |
| 4 | `=` | 0.60 | 0.57 | 0 | 0.990000 | 0.55 |
| 5 | `5` | 0.40 | 0.52 | 1 | 1.000000 | 0.70 |
:::

第一步的即时奖励为 0，回报却是 $0.99^4$。如果两条回答都答对，较长那条要多乘几次折扣。一个相隔 4,095 步的终止奖励在 $\gamma=0.99$ 下只剩约 $1.34\times10^{-18}$。若任务只关心最终正确性，有限长度生成常取 $\gamma=1$，另行决定是否要惩罚冗长回答。

### 从 Token 到潜变量和工具调用

@fig-rl-trajectories 中，前两行都通过选词推进状态，差别在输入条件。第三行每一步更新一整个潜变量张量，第四行则要等待外部工具返回观测。沿任意一行走到绿色节点，都可以对最终结果评分。能否把途中每一步写成可求导的对数概率，取决于采样器。

![离散生成、多模态条件、连续采样和环境交互的决策轨迹](images/trajectories.png){#fig-rl-trajectories width=92%}

把每行展开成决策要素，先看策略能读到什么，再看它向环境输出什么。这个区分在有隐藏状态的工具任务中尤其重要。

| 决策要素 | Dense / MoE | 多模态模型 | Diffusion / Flow | Agent |
|---|---|---|---|---|
| 状态 | 题目与前缀 | 条件与生成进度 | 潜变量、时刻、条件 | 外部环境及任务进度 |
| 观测 | 当前上下文 | 图像、音视频、文本 | 当前潜变量与条件 | 返回值及可见历史 |
| 动作 | Token | Token 或连续向量 | 下一潜变量 | 工具调用或控制量 |
| 策略 | 词表分布 | 条件输出分布 | 随机核或确定映射 | 条件行为分布 |
| 轨迹 | 生成序列 | 跨模态生成过程 | 逐步采样路径 | 多轮交互记录 |
| 奖励 | 正确性、偏好 | 定位精度、跨模态一致性 | 样本质量 | 任务完成度 |
| 结束条件 | EOS、任务长度 | 输出完成 | 到达采样终点 | 完成或耗尽预算 |

Dense 和 MoE 都能给出一组词表 logits。MoE 的路由器决定哪些专家参与计算，通常由模型内部完成。只要环境收到的是 Token，计算动作概率时就按词表分布取值。视觉语言模型看图答题时，图像特征会改变每个词的条件概率，输出仍可逐词采样。

Black 等人 [[3]](#ref-3) 将扩散模型的随机去噪写成多步决策。给定条件 $c$，初始噪声为 $z_T$，动作产生下一个 $z_{t-1}$。对照自回归生成，可以看到两条路径的概率都由局部条件项相乘得到，

::: {.table-responsive}
$$
\pi_\theta(y\mid x)=\prod_{i=1}^T\pi_\theta(y_i\mid x,y_{<i}),
\qquad
p_\theta(\tau\mid c)=p(z_T)\prod_{t=1}^T p_\theta(z_{t-1}\mid z_t,t,c).
$$
:::

例如高斯转移的均值由网络预测，已知方差大于零，就能计算采样点的对数密度。若采用确定性去噪，或用常微分方程积分 Flow Matching 学到的速度场，固定初值和求解器后，每一步只落到一个点。随机初值可以带来多样的最终样本，却不能为每一步提供普通的高斯对数密度。直接套用后面的似然比推导会缺少关键一项。

**部分可观测性。** 工具返回“提交超时”，远端可能已经写入，也可能根本没收到请求。两种状态 $s_t$ 给出了同一个观测 $o_t$，再次提交的后果却不同。部分可观测马尔可夫决策过程（POMDP）用观测核 $O(o_t\mid s_t)$ 描述这种歧义。策略可基于历史 $h_t=(o_0,a_0,\ldots,o_t)$ 或对隐藏状态的后验分布做决定。后面公式中的策略输入也可替换成 $h_t$，训练记录需要保留动作发生前实际看到的信息。

## 策略梯度与信用分配

验证器可以是一个只返回真假值的程序。把最后的 `5` 改成 `6`，得分从 1 跳到 0，中间没有可供反向传播的连续变化。模型仍然能控制一件连续变化的量，即这两条路径各自出现的概率。

### 对轨迹概率求导

把上述五个旧概率相乘，这条正确路径的概率为 $0.40\times0.50\times0.20\times0.60\times0.40=0.0096$，自然对数为 $-4.645992$。提高正确率需要把所有正确路径的概率加起来。若只有终止处的二元奖励且 $\gamma=1$，这个和恰好等于 $J(\theta)$。

记 $R(\tau)=G_0$。暂设环境、初始分布和评分规则没有显式的 $\theta$ 依赖，并且支持集固定，可交换求导与积分。对正概率路径利用 $\nabla\log p=(\nabla p)/p$，用对数导数技巧（Log-Derivative Trick）[[4]](#ref-4) 把求导移到轨迹概率上。离散情形把积分换成求和即可。

::: {.table-responsive}
$$
\begin{aligned}
\nabla_\theta J
&=\nabla_\theta\int p_\theta(\tau)R(\tau)\,d\tau\\
&=\int R(\tau)\nabla_\theta p_\theta(\tau)\,d\tau\\
&=\int p_\theta(\tau)R(\tau)\nabla_\theta\log p_\theta(\tau)\,d\tau\\
&=\mathbb E_{\tau\sim p_\theta}
  [R(\tau)\nabla_\theta\log p_\theta(\tau)].
\end{aligned}
$$
:::

将轨迹概率取对数，初始分布、策略和环境转移三项相加。固定采到的轨迹求导时，首尾两类项的显式导数为零，剩下每个动作的对数概率梯度，

::: {.table-responsive}
$$
\begin{aligned}
\log p_\theta(\tau)
&=\log\rho_0(s_0)+\sum_t\log\pi_\theta(a_t\mid s_t)
+\sum_t\log P(s_{t+1}\mid s_t,a_t),\\
\nabla_\theta J
&=\mathbb E_\tau\left[G_0\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
$$
:::

环境仍决定哪些轨迹会被采到，只是求梯度时无需对它求导。对于随机去噪，网络控制的转移密度本身就是策略项，必须保留。若评分函数写成依赖当前参数的 $R_\theta$，乘积法则还会给出 $\mathbb E[\nabla_\theta R_\theta]$，能否省去要另行证明。

### REINFORCE 与 Monte Carlo 估计

Williams 提出的 REINFORCE [[5]](#ref-5) 可以直接用采样替代上述期望。独立生成 $B$ 条轨迹，分别把沿途所有动作的对数概率梯度相加，再用各自的回报加权，

::: {.table-responsive}
$$
\widehat{\nabla_\theta J}
=\frac1B\sum_{i=1}^{B}G_{i,0}
\sum_{t=0}^{T_i-1}\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t}).
$$
:::

这就是一次 Monte Carlo（MC）估计。对某个梯度分量，若每条轨迹贡献的方差为 $\sigma^2$，独立样本均值的方差为 $\sigma^2/B$。想把标准误减半，需要约四倍的独立轨迹。同一题采很多次可以减少给定题目下的噪声，题目本身的难度差异还要靠增加不同题目来覆盖。

具体到一次选词，设 $z_j$ 是词 $j$ 的 logit。将 $\log\pi(a)=z_a-\log\sum_j e^{z_j}$ 求导可得

$$
\frac{\partial\log\pi(a)}{\partial z_j}=\mathbf 1[j=a]-\pi(j).
$$

第一步选到 `2` 时，这一项对自身 logit 的导数是 $1-0.4=0.6$。乘上 $G_0$ 得到约 $0.57636$，其他候选则按各自概率分担负向变化。这只是该样本对局部 logit 的梯度贡献。共享网络还会叠加其他位置的梯度，实际概率改变量取决于学习率和优化器。

### 哪些奖励应当分给当前动作

设 $u_t=\nabla_\theta\log\pi_\theta(a_t\mid s_t)$，在选动作前固定全部历史 $\mathcal H_t$。对这一步所有可能的动作取平均，

::: {.table-responsive}
$$
\mathbb E[u_t\mid\mathcal H_t]
=\sum_a\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t)
=\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=0.
$$
:::

把总回报分成已发生的部分和未来的部分，$G_0=\sum_{k<t}\gamma^kr_k+\gamma^tG_t$。过去的奖励在 $\mathcal H_t$ 下是常数，乘以 $u_t$ 后期望为零。去掉这部分得到 Reward-to-Go [[4]](#ref-4) 形式，

::: {.table-responsive}
$$
\boxed{\nabla_\theta J=\mathbb E_\tau
\left[\sum_{t=0}^{T-1}\gamma^tG_t\,u_t\right]}.
$$
:::

$G_t$ 内部的折扣从当前步起算，外面的 $\gamma^t$ 把它折算回起点。在只有终止奖励的五步案例中，每步的 $\gamma^tG_t$ 都等于 $0.96059601$。这个变换排除了过去奖励的干扰，却还无法区分哪个动作对最后答对最关键。

@fig-rl-returns 临时取 $\gamma=1$，上下两条轨迹总分相同。上排仅在终点提供结果奖励（Outcome Reward），下排增加过程奖励（Process Reward），给第二、三、四步分别记 $+0.2,-0.5,+0.3$。从右向左累加绿色框，可以看到不同的信用分配（Credit Assignment）。

![终止奖励与过程奖励下的剩余回报，动作从 1 开始编号](images/returns.png){#fig-rl-returns width=88%}

第三步要承担本步的扣分，剩余回报是 $-0.5+0.3+1=0.8$。第四步作决定时，扣分已经发生，剩余回报是 $1.3$。它不会因为前一步犯错而被重复扣分。若过程奖励本身有误，优化目标也可能跟着变，不能把增加过程分一概看成无偏的降噪手段。

延迟奖励要等很久才能看到，稀疏奖励则可能在大量轨迹上都为零。假设独立尝试的成功率为 1%，一次采 64 条仍有 $0.99^{64}\approx52.6\%$ 的机会全部失败。此时纯二元回报加权的梯度整批为零。即使拿到一条成功轨迹，还需要判断在这个前缀上，成功究竟有多出乎意料。

## 价值函数与优势估计

生成 `2+3=` 后，模型已经很有把握答对。只看到题目时，它还可能选错算式。用同一个终止分数去奖励两处选择，会掩盖这种差别。我们需要在每次选词之前，先估计按当前策略继续生成通常能拿多少分。

### 状态价值、动作价值与 Bellman 方程

状态价值 $V^\pi$ 对当前位置及其后所有动作取平均。动作价值 $Q^\pi$ 先固定这一步选什么，后续仍按 $\pi$ 采样。两者的差称为优势（Advantage），衡量指定动作比策略通常的选择好多少。

::: {.table-responsive}
$$
\begin{aligned}
V^\pi(s)&=\mathbb E_\pi[G_t\mid s_t=s]
=\sum_a\pi(a\mid s)Q^\pi(s,a),\\
Q^\pi(s,a)&=\mathbb E_\pi[G_t\mid s_t=s,a_t=a],\\
A^\pi(s,a)&=Q^\pi(s,a)-V^\pi(s).
\end{aligned}
$$
:::

@fig-rl-adv 的三个分支各以 $1/3$ 的概率被选中，价值期望是 $(0.9+0.6+0.3)/3=0.6$。右侧动作未来仍有正回报，可它比平均水平低 0.3。若策略逐渐偏向左侧，把概率改成 $(0.8,0.1,0.1)$，在后续行为不变的条件下，基线会升到 0.81，中间动作的优势随之变成 $-0.21$。

![同一状态下三个等概率动作的价值与优势](images/advantage.png){#fig-rl-adv width=82%}

优势在当前动作分布下的均值恒为零，单批采样得到的估计值未必如此。把 $G_t$ 的递推代入定义，先对下一状态以后的随机性取条件期望，就得到 Bellman 期望方程，

::: {.table-responsive}
$$
\begin{aligned}
Q^\pi(s,a)&=\mathbb E[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s,a_t=a],\\
V^\pi(s)&=\mathbb E_\pi[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s].
\end{aligned}
$$
:::

在完全可观测的情形，给定 $s_t,a_t$ 后，用 $Q^\pi$ 代替策略梯度里的 $G_t$ 不改变期望，因为 $u_t$ 在这个条件下已经确定。Sutton 等人的策略梯度定理 [[6]](#ref-6) 把动作价值与策略参数的导数联系起来。工程上的困难在于，一次采样只能观察某一条后续路径，得不到所有可能回答的平均分。

### 从完整回报到多步自举

用网络 $V_\phi$ 估计价值。等到回答生成完，可以直接拿 $G_t$ 当回归目标。也可以只走一步，用 $r_t+\gamma V_\phi(s_{t+1})$ 代替剩余回报。后一种方法用已有估计构造新的学习目标，称为自举（Bootstrap）。五步例子的第一个位置，完整回报是 0.960596，一步目标却只有 $0+0.99\times0.35=0.3465$。

把两者之间的距离用步数 $n$ 表示。令 $V_t=V_\phi(s_t)$，真终止时 $V_T=0$。先观察 $n$ 个奖励，再从最后到达的状态接上价值估计，

::: {.table-responsive}
$$
G_t^{(n)}=\sum_{j=0}^{n-1}\gamma^jr_{t+j}+\gamma^nV_{t+n},
\qquad 1\le n\le T-t.
$$
:::

| 方法 | 价值目标 | 误差来自哪里 |
|---|---|---|
| Monte Carlo | $G_t$ | 完整后续路径的随机性 |
| TD(0) | $r_t+\gamma V_{t+1}$ | 一步采样噪声与下一状态的估值误差 |
| $n$ 步 TD | $G_t^{(n)}$ | 前 $n$ 步随机性与末端估值误差 |
| TD($\lambda$) | 多种步长目标的加权和 | 各步长估计的偏差、方差与协方差 |

如果固定估值器在所有状态的误差不超过 $\eta$，自举项引入的条件期望误差至多为 $\gamma^n\eta$。多看几步能减少对预测值的依赖，却也把后续随机选择带入目标。用完整终止轨迹做 MC 估计可以消除自举误差，代价是必须等到结尾，还可能被罕见的高分样本左右。

### 基线如何改变梯度方差

选动作前已知的量 $b(s_t)$ 同样可以利用对数概率梯度的零均值性质。条件于状态，对动作积分后 $\mathbb E[b(s_t)u_t\mid s_t]=0$。因此对同策略采样，可以把梯度写成

::: {.table-responsive}
$$
\nabla_\theta J=\mathbb E_\tau\left[\sum_t\gamma^t
\big(G_t-b(s_t)\big)u_t\right].
$$
:::

基线（Baseline）不改变这个期望，方差却会变化。固定状态后，梯度向量总方差等于二阶矩减去均值向量的平方范数。后者与 $b$ 无关，对前者求导即可找到最小化单步总方差的标量基线，

::: {.table-responsive}
$$
\begin{aligned}
\frac{d}{db}\mathbb E[(G_t-b)^2\|u_t\|^2\mid s_t]
&=2\mathbb E[(b-G_t)\|u_t\|^2\mid s_t],\\
b^*(s_t)&=\frac{\mathbb E[G_t\|u_t\|^2\mid s_t]}
{\mathbb E[\|u_t\|^2\mid s_t]}.
\end{aligned}
$$
:::

当分母非零且梯度平方范数与回报条件不相关时，$b^*=V^\pi$。一般情况下，价值函数提供了容易学习的近似。一个离真实回报很远的基线可能增加方差，逐步最优也没有考虑不同时间步梯度之间的协方差。

回到三个等概率动作。为了只测动作采样带来的波动，令三个分支的回报固定为 0.9、0.6、0.3，直接对三个 logits 求梯度。抽到动作 $i$ 时，梯度向量是 $(Q_i-b)(e_i-\pi)$，其中 $e_i$ 是第 $i$ 个单位向量。枚举三种结果就能精确求出总方差。

<iframe src="images/variance.html" title="基线如何改变三动作策略梯度的总方差" style="width:100%;height:660px;border:0"></iframe>

把基线从 0 调到 0.6，期望梯度保持在 $(0.1,0,-0.1)$，总方差却从 0.26 降至 0.02。切到 $(0.8,0.1,0.1)$ 后，状态价值升至 0.81，方差曲线的最低点却移到约 0.514。此时选中第一个动作很常见，$e_1-\pi$ 很短。罕见的另外两个动作一旦被选中，梯度向量更长，最优基线也更受这两个低分分支影响。

@fig-rl-base 左侧用网络从前缀预测价值，能在同一回答内部给每个位置不同的基准。右侧从同题的其他采样结果估计平均水平，省去价值网络，代价是要生成多份回答。

![学习式基线与基于同题采样的基线](images/baselines.png){#fig-rl-base width=86%}

例如同一题有 $m>1$ 条条件独立的回答，第 $i$ 条用其余 $m-1$ 条的均值 $b_{-i}$ 作基线。在固定题目下，其他回答的分数与本条动作独立。若直接使用含自身的组均值 $\bar R$，则 $R_i-\bar R=(1-1/m)(R_i-b_{-i})$。只改了平均值的分母和样本集合，梯度尺度就变了。进一步除以组内标准差还会引入随机缩放，后续讨论 RLOO 和 GRPO 时需要分别分析。

### Actor-Critic 与广义优势估计

Actor 给出动作分布，Critic 给出动作前的价值。以同策略更新为例，用 $\langle\cdot\rangle$ 表示对有效动作位置的平均，用 $\operatorname{sg}$ 表示停止梯度。若采用等权位置损失，可以分别最小化

::: {.table-responsive}
$$
\begin{aligned}
L_{\rm actor}&=-\left\langle\operatorname{sg}(\hat A_t)
\log\pi_\theta(a_t\mid s_t)\right\rangle,\\
L_{\rm value}&=\left\langle\left(V_\phi(s_t)-
\operatorname{sg}(\hat V_t^{\rm target})\right)^2\right\rangle.
\end{aligned}
$$
:::

两个网络可以独立，也可以共享骨干网络，分别接词表投影和标量价值头。共享时，两项损失都能更新骨干。停止优势的梯度可以避免 Actor 通过改变打分基准来减小自身损失。若严格估计前面的起点折扣目标，应在每条轨迹内按 $\gamma^t$ 加权求和，再对轨迹平均。逐 Token 等权平均是另一种训练权重，长度不等时，长回答还会占据更多位置。

时间差分（Temporal Difference，TD）残差 $\delta_t=r_t+\gamma V_{t+1}-V_t$ 衡量走了一步后对总收益的判断改变了多少。若估值准确，固定状态和动作后的残差期望就是 $A^\pi(s_t,a_t)$。连续两步相加时，中间的预测正好抵消，

::: {.table-responsive}
$$
\begin{aligned}
\delta_t+\gamma\delta_{t+1}
&=r_t+\gamma r_{t+1}+\gamma^2V_{t+2}-V_t,\\
\hat A_t^{(n)}=G_t^{(n)}-V_t
&=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\end{aligned}
$$
:::

Schulman 等人的广义优势估计（Generalized Advantage Estimation，GAE）[[7]](#ref-7) 给不同步长分配几何权重。令 $m=T-t$，将有限序列中剩余的全部权重留给最后一项，

::: {.table-responsive}
$$
\begin{aligned}
\hat A_t^{\rm GAE}
&=(1-\lambda)\sum_{n=1}^{m-1}\lambda^{n-1}\hat A_t^{(n)}
 +\lambda^{m-1}\hat A_t^{(m)}\\
&=\sum_{l=0}^{m-1}(\gamma\lambda)^l\delta_{t+l}
=\delta_t+\gamma\lambda\hat A_{t+1}^{\rm GAE}.
\end{aligned}
$$
:::

第二行来自交换求和顺序。$\delta_{t+l}$ 在所有 $n\ge l+1$ 的项中出现，这些项的权重和恰好为 $\lambda^l$。实现时令 $\hat A_T=0$，反向扫描一次即可。Critic 的回归目标可用采样时的 $V_t+\hat A_t$，它等于上述多步回报的同权混合。

### 五步轨迹上的误差传播

取 $\gamma=0.99,\lambda=0.95$，每向前传一步乘 $0.9405$。最后一步残差是 $1-0.70=0.30$。写等号时（第 4 步，$t=3$）虽然没有直接奖励，下一状态的估值却从 0.55 升到 0.70，折扣后残差为 0.143。于是 $\hat A_3=0.143+0.9405\times0.30=0.42515$。

沿 @fig-gae-five 从右向左读，等号接到的后续贡献为 $0.9405\times0.30=0.28215$。加上本步残差之后，再把 0.42515 乘以 0.9405 传向第三步。图中从 1 开始标记动作序号，公式中的时间下标从 0 开始。

![五步轨迹中 TD 残差与后续贡献相加得到 GAE](images/gae-five.png){#fig-gae-five}

实验中先把 $\lambda$ 调到 0，再缓慢增加到 1。横条按当前位置显示优势，曲线把第一、第三、第五个位置在全部 $\lambda$ 下的取值画在一起。保持价值预测固定，将终止奖励改为 0，可以观察一次意外失败怎样改变前面动作的权重。

<iframe src="images/gae.html" title="五步轨迹的 TD 误差与 GAE" style="width:100%;height:990px;border:0"></iframe>

第五步的曲线始终水平，因为已经没有后续残差。第一步从 0.0465 增至 $0.960596-0.30=0.660596$。默认设置下，第一步优势为 0.571266，价值目标约为 0.871266。只改最后一分时，首步优势变化量是 $(\gamma\lambda)^4$ 乘以分数变化量。这个实验展示信号传递距离，估计方差还需要对相同条件重复采样。

终点的语义也会影响整条曲线。任务真正结束时，后续价值为零。若只因采样窗口已满而切断仍可继续的任务，末步残差应接上切断处的价值预测，同时停止跨片段递推。把切断一律当作失败，会给长回答末尾引入系统性低估。

## 采样分布与策略约束

五步回答只生成了一次。优化器走完第一步以后，生成它的策略已经成了旧版本。如果继续用原来的动作和优势，必须分清哪些量在采样时固定，哪些量会随每一次前向计算而变。

### 四种策略角色

同策略学习（On-policy）用待评估策略自身产生的经验估计收益。异策略学习（Off-policy）允许行为策略 $\mu$ 与目标策略不同。在线和离线描述能否继续收集数据，同策略和异策略描述分布关系。例如持续采样的系统也可以从回放缓冲中取出早期数据，做在线的异策略学习。

@fig-rl-policies 左侧竖线比较实际采样概率与当前概率，右上方折线连接本轮更新前后的两个版本。右下角的参考策略可以在很多轮中都不变。实现时即使三组权重最初完全相同，也要按用途分别记录。

![行为、旧版、当前与参考策略之间的概率比较](images/policies.png){#fig-rl-policies width=87%}

以第三个位置为例，若直接从旧策略采样，左上和右上两处都给出 0.20，左下给出 0.25。右下的概率还需要单独运行参考模型才能得到。

| 角色 | 取值时机 | 五步案例中的用途 |
|---|---|---|
| Behavior $\mu$ | 采样当时 | 解释这条数据实际有多可能出现 |
| Old $\pi_{\rm old}$ | 本轮开始时 | 固定本轮代理目标的分母 |
| Current $\pi_\theta$ | 每个优化步 | 重算所选动作的概率并求导 |
| Reference $\pi_{\rm ref}$ | 按任务固定或低频刷新 | 衡量长期行为偏移 |

同步 PPO 在采样和训练使用同一概率定义时，通常有 $\mu=\pi_{\rm old}$。如果生成时按温度缩放 logits 或仅在 Top-k 内抽样，记录的概率必须能解释实际抽样过程。特别是把某个动作的概率截成零以后，采再多条轨迹也无法观察该动作的后果。

### 从一个动作的概率比到整条轨迹

对目标分布 $p$ 及采样分布 $q$，只要 $p$ 有质量的地方 $q$ 也有质量，就可以在积分中乘除同一个 $q$，得到重要性采样（Importance Sampling）恒等式，

::: {.table-responsive}
$$
\mathbb E_p[f(X)]=\int q(x)\frac{p(x)}{q(x)}f(x)\,dx
=\mathbb E_q\left[\frac{p(X)}{q(X)}f(X)\right].
$$
:::

若两条策略面对相同的初始分布和环境核，轨迹概率中的公共因子约去，留下的全是动作概率比，

::: {.table-responsive}
$$
\rho_t=\frac{\pi_\theta(a_t\mid s_t)}{\mu(a_t\mid s_t)},\qquad
\rho(\tau)=\frac{p_\theta(\tau)}{p_\mu(\tau)}=\prod_t\rho_t,\qquad
\log\rho(\tau)=\sum_t(\log\pi_\theta-\log\mu)(a_t\mid s_t).
$$
:::

第三步在同一个前缀 `2+` 上比较同一个动作 `3`，得到 $0.25/0.20=1.25$。它的条件概率相对提高了 25%。五步的比值依次为 $1.10,0.90,1.25,0.95,1.30$，乘积为 $1.5283125$。当前策略生成完整路径的概率从 0.0096 升到 0.0146718。若只看最后一个动作的 1.30，隐含条件是前缀 `2+3=` 已经给定。当前策略到达这个前缀的概率也发生了变化，前四项的乘积才描述这部分变化。

因此单步比可以在给定状态下修正动作期望，无法单独恢复目标策略访问各状态的频率。若只关心第 $t$ 步的奖励，未来动作在条件期望中可以积分掉，仍需保留截至 $t$ 的前缀概率比。直接对整条路径加权虽然形式简洁，却可能使少量轨迹支配整个批次。

### 长序列的数值范围与统计方差

先假设一条路径上每步的比值都是 1.001。长度为 4,096 时，累积权重已经达到 $1.001^{4096}\approx59.9765$。对数相加能避免在中途反复连乘很小的数，但没有改变轨迹之间的相对权重。所有可能动作的概率比也不可能同时恒为 1.001，因为两个策略都必须归一化。

要研究方差，需要补齐其余动作。另设每步独立，行为策略以各一半概率选两个动作，目标策略的概率为 $(p,1-p)$。单步权重等可能取 $2p$ 和 $2(1-p)$，均值为 1。独立性使整条路径的二阶矩等于单步二阶矩的乘积，

::: {.table-responsive}
$$
\mathbb E_\mu[\rho_t^2]=1+4(p-0.5)^2,\qquad
\operatorname{Var}_\mu[\rho(\tau)]=[1+4(p-0.5)^2]^T-1.
$$
:::

下面实验的第一幅图只改变一条给定路径的比值，第二幅图改变整个二元目标分布。两图的横轴共用同一个长度，纵轴分别对权重和权重二阶矩取常用对数。先固定 $p=0.51$，把长度从 4K 切到 32K。

<iframe src="images/ratio.html" title="固定路径概率比与独立二元采样的权重方差" style="width:100%;height:950px;border:0"></iframe>

常用的有效样本数估计为 $(\sum_i w_i)^2/\sum_i w_i^2$。在独立同分布且样本足够多时，除以样本数得到的比例趋于 $(\mathbb E w)^2/\mathbb E[w^2]$。这里它从约 19.4% 降到约百万分之二。真实生成的各步相互依赖，这个数值不能照搬到 LLM，却解释了为何单纯提高浮点精度解决不了样本利用率问题。

### KL 散度、参考策略与探索

只记录被选中的一个词，无法还原整个词表。离散分布的 KL 散度和熵都要对动作空间求和。以下使用自然对数，单位为 nat，

::: {.table-responsive}
$$
D_{\rm KL}(p\|q)=\sum_a p(a)\log\frac{p(a)}{q(a)},\qquad
H(p)=-\sum_a p(a)\log p(a).
$$
:::

以第五步为例，假设词表恰好只有“选中”和“其他”两个动作，旧分布为 $(0.40,0.60)$，当前分布为 $(0.52,0.48)$。此时 $D_{\rm KL}(\pi_{\rm old}\|\pi_\theta)=0.02894$，当前熵为 0.69235。单个样本的 $\log(0.40/0.52)$ 甚至是负数，只有按旧分布求期望才得到这个方向的 KL。

<iframe src="images/dist.html" title="完整二元动作分布上的双向 KL 与熵" style="width:100%;height:650px;border:0"></iframe>

拖动当前概率，两条 KL 曲线在新旧概率相等处同时触底，绿色熵曲线在 0.5 达到 $\log 2$。切到第三步，旧概率变为 0.20，两种极值的位置就明显分开了。真实词表中，合并“其他”会丢失其内部的概率重排。按 KL 的链式分解，完整 KL 还要加上旧策略“其他”的质量乘以该组内部的条件 KL。

在最大化目标中加上 $+\alpha H(\pi_\theta(\cdot\mid s))$，可以鼓励保留多种选择。探索让策略有机会发现另一条可行路径，利用则把采样预算集中在已有的高分解上。熵过低可能让一批样本几乎重复，若验证器只接受一个确定答案，终点处低熵也可能是学会任务的表现。需要同时看正确率和样本差异。

另一类需求是让策略在追求奖励的同时保留参考模型的行为。对固定输入 $x$，常用的序列级正则目标 [[8]](#ref-8) 为

::: {.table-responsive}
$$
J_{\rm reg}(\theta\mid x)=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-\beta D_{\rm KL}(\pi_\theta(\cdot\mid x)\|\pi_{\rm ref}(\cdot\mid x)).
$$
:::

把序列概率分解并对前缀逐层取条件期望，假设采用相同的结束规则且参考分布覆盖当前分布，可得

::: {.table-responsive}
$$
\begin{aligned}
D_{\rm KL}(\pi_\theta\|\pi_{\rm ref}\mid x)
&=\mathbb E_{y\sim\pi_\theta}\sum_t
\log\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\rm ref}(a_t\mid s_t)}\\
&=\sum_t\mathbb E_{s_t\sim\pi_\theta}
D_{\rm KL}(\pi_\theta(\cdot\mid s_t)\|\pi_{\rm ref}(\cdot\mid s_t)).
\end{aligned}
$$
:::

这里结束后的贡献为零。未折扣时可以把每步负的采样对数比乘以 $\beta$ 加进奖励。若用旧策略生成并固定整批奖励，这些样本估计的是采样时的偏移。重复更新后，不能再把原先的均值当成最新策略的精确 KL。若对奖励再施加时间折扣，得到的也是带时间权重的目标。

### 信赖域限制哪一次变化

长期参考约束以 $\pi_{\rm ref}$ 为锚点。一次更新内部还有另一个问题，优势和状态分布都从旧策略估计，新参数离旧参数越远，这些估计越难代表更新后的表现。信赖域策略优化（Trust Region Policy Optimization，TRPO）[[9]](#ref-9) 在实用近似中约束旧状态分布上的平均 KL，

::: {.table-responsive}
$$
\begin{aligned}
\max_\theta\quad &L_{\pi_{\rm old}}(\theta)
=\mathbb E_{s,a\sim\pi_{\rm old}}[\rho_t(\theta)\hat A_t],\\
\text{s.t.}\quad&
\mathbb E_{s\sim d_{\rm old}}
[D_{\rm KL}(\pi_{\rm old}(\cdot\mid s)\|\pi_\theta(\cdot\mid s))]
\le\delta .
\end{aligned}
$$
:::

$d_{\rm old}$ 表示旧策略的状态访问分布。平均约束仍允许个别状态变化很大。求解时还要估计局部曲率并检查候选步长是否可行，增加了每次更新的计算。PPO 保留旧批次上的代理目标，把更新控制放进适合小批量一阶优化的损失函数。

## PPO 与强化学习计算流程 {#ppo}

生成一批长回答很贵。若每批只做一次更新，许多计算都花在采样上。若对同一批回答训练很多轮，策略又会渐渐离开采样时的分布。PPO 把这两个问题放到一次迭代里处理，先固定采样依据，再决定每个样本还能给出多少优化激励。

### 从局部代理目标到 PPO-Clip

考虑同步情形 $\mu=\pi_{\rm old}$。把动作、旧概率和估计优势固定，定义保守策略迭代所用的代理目标

::: {.table-responsive}
$$
L^{\rm CPI}(\theta)=\mathbb E_t[\rho_t(\theta)\hat A_t],\qquad
\rho_t(\theta)=\exp\left(\log\pi_\theta(a_t\mid s_t)-
\log\pi_{\rm old}(a_t\mid s_t)\right).
$$
:::

为什么在这里用概率比？对分子求导有 $\nabla_\theta\rho_t=\rho_t\nabla_\theta\log\pi_\theta$。在 $\theta=\theta_{\rm old}$ 处，所有比值都等于 1，代理目标的梯度恰好恢复同一批次、同一位置权重下的优势加权策略梯度。离开这个点后，状态分布和优势仍固定在旧版本，代理目标的改善不能直接换算成真实收益的改善。

PPO 原论文 [[1]](#ref-1) 给出两种控制更新的方法。PPO-Penalty 把平均 KL 约束写成软惩罚，

::: {.table-responsive}
$$
L^{\rm KL}(\theta)=\mathbb E_t\left[\rho_t\hat A_t-
\beta_{\rm step}D_{\rm KL}\big(\pi_{\rm old}(\cdot\mid s_t)
\|\pi_\theta(\cdot\mid s_t)\big)\right].
$$
:::

实测 KL 远高于目标时可以增大 $\beta_{\rm step}$，远低于目标时则减小它。这个系数调节相邻版本间的步幅，前面用于约束参考模型的 $\beta$ 可以独立设置。

PPO-Clip 对每个样本同时计算原始目标和把概率比截入区间后的目标，选择其中较小的一项来最大化，

::: {.table-responsive}
$$
\boxed{L^{\rm CLIP}(\theta)=\mathbb E_t\left[
\min\big(\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\big)\right]}.
$$
:::

把优势的正负分开，就能解释为什么需要外层的最小值。记单个位置的目标为 $\ell_t$，

::: {.table-responsive}
$$
\ell_t=
\begin{cases}
\hat A_t\min(\rho_t,1+\epsilon),&\hat A_t\ge0,\\
\hat A_t\max(\rho_t,1-\epsilon),&\hat A_t<0.
\end{cases}
$$
:::

@fig-rl-adv 左侧动作具有正优势，应当提高它的概率。若新策略反而把概率比降到 0.6，只使用截断后的比值会把它固定在 0.8，连纠正下降的梯度也一同去掉。取较小值后，目标在这个方向仍然有斜率。负优势时不等号反转，平台出现在左侧。

### 正负优势与五步损失

@fig-ppo-original 的红点标出本轮更新的起点。横轴 $r$ 就是概率比 $\rho_t$，左图向右走会碰到上界，右图向左走会碰到下界。

![正负优势下的单样本代理目标，Schulman 等原论文图 1 [[1]](#ref-1)](images/ppo-fig1.png){#fig-ppo-original width=86%}

把斜率单独画出来，就能看出哪些位置还会参与更新。@fig-ppo-slope 左图用成功轨迹第三步的优势，右图假定末步预测 0.70 却得了零分，优势变为 $-0.70$。两侧水平平台对应的导数都是零。

![单样本目标对概率比的导数，虚线标出折点](images/ppo-slope.png){#fig-ppo-slope}

在下面的实验中先固定优势的绝对值为 1。取 $\epsilon=0.2$，先让 $A=+1,\rho=1.3$，蓝色实线停在 1.2。切到 $A=-1$，同一点的目标变为 $-1.3$。把概率比向左拖到 0.7，才会看到负优势的平台。

<iframe src="images/clip.html" title="PPO 的有符号裁剪与五步损失" style="width:100%;height:650px;border:0"></iframe>

平台只消除了这个样本在有利方向继续移动的激励。其他 Token、共享网络的价值梯度及熵项仍可能改变这个动作的概率。裁剪既不能把所有比值锁在区间内，也不能保证整个词表的 KL 低于某个阈值。Spinning Up 的 PPO 实现说明 [[10]](#ref-10) 因此还讨论了按近似 KL 提前结束本轮更新。

回到五步任务。固定 $\gamma=0.99,\lambda=0.95,\epsilon=0.2$，不做优势归一化，不加 KL 和熵项。下面按有效 Token 等权平均，表内取近似值，最终损失用未舍入值计算。

::: {.table-responsive}
| Token | TD 残差 | GAE | 概率比 | 未裁剪项 | $\ell_t$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0465 | 0.571266 | 1.10 | 0.62839 | 0.62839 |
| 2 | 0.0460 | 0.557965 | 0.90 | 0.50217 | 0.50217 |
| 3 | 0.1445 | 0.544354 | 1.25 | 0.68044 | 0.65322 |
| 4 | 0.1430 | 0.425150 | 0.95 | 0.40389 | 0.40389 |
| 5 | 0.3000 | 0.300000 | 1.30 | 0.39000 | 0.36000 |
:::

第三步的优势为正，概率比 1.25 已超过上界 1.20，目标从未裁剪的 0.68044 降至 0.65322。第五步也进入了平台。第四步虽然和第二步一样概率下降，正优势仍会推动它回升。此时最小化的策略损失及其对所选动作对数概率的局部导数为

::: {.table-responsive}
$$
L_{\rm actor}=-\frac15\sum_t\ell_t=-0.5095354,\qquad
\frac{\partial L_{\rm actor}}{\partial\log\pi_\theta(a_t\mid s_t)}
=\begin{cases}
-\rho_t\hat A_t/5,&\text{线性段},\\
0,&\text{平台内部}.
\end{cases}
$$
:::

第一步的导数约为 $-0.12568$，对当前选中词 logit 的导数还要乘 $1-0.44$，得到约 $-0.07038$。若只把这一个标量当作可训练参数，学习率取 0.1，梯度下降会把它调高约 0.00704。实际 Transformer 在所有位置共享权重，更新的是各项通过网络反传后相加的参数梯度。损失值本身无法告诉我们答对率提高了多少。

### 一批轨迹如何进入优化器

@fig-rl-cycle 中，前三级建立本轮固定的数据。第四、五级可以对同一批轨迹执行多次，每次重新前向得到当前策略概率和当前价值。左侧绿色回路跨过一次完整迭代，回到采样阶段才刷新旧策略。

![从采样、回报和优势计算到下一轮策略](images/ppo-cycle.png){#fig-rl-cycle width=74%}

对一个批次，Prompt、回答与填充可以拼成矩形张量。每个动作的旧对数概率、奖励、旧价值、优势和掩码都要按同一个位置对齐。因果语言模型位置 $j$ 的 logits 预测位置 $j+1$ 的 Token，第一枚回答 Token 要取最后一个 Prompt 位置的输出。价值也要从看见动作之前的状态读取，否则 Critic 已经知道了本次选择。若提示长 $m$，数组下标从 0 开始，就用位置 $m-1$ 的 logits 给位置 $m$ 的 `2` 打分。同一位置的价值为 0.30，向右错一位就成了 0.35。

下面的 Python 伪代码采用独立 Actor 和 Critic。`batch.valid` 只保留策略实际生成的动作，包括采样到的 EOS。`terminated` 指任务结束，`cut` 指片段边界。`next_value` 在非终止截断处来自最后一次观测。对齐后的填充位置预先置零。

```python
for iteration in range(iterations):
    with no_grad():
        batch = rollout(actor, prompts)  # 同时记录实际采样的 old_logp
        reward = evaluate(batch)
        v, next_value = critic.before_and_after(batch)
        adv = zeros_like(v)
        carry = zeros_like(v[:, 0])
        for t in reversed(range(v.shape[1])):
            live = ~batch.terminated[:, t]
            follow = live & ~batch.cut[:, t]
            delta = reward[:, t] + gamma * live * next_value[:, t] - v[:, t]
            carry = where(batch.valid[:, t], delta + gamma * lam * follow * carry, 0)
            adv[:, t] = carry
        batch.store(adv=adv, target=v + adv)

    for epoch in range(update_epochs):
        for mb in shuffled_minibatches(batch):
            mask = mb.valid
            logp, entropy = actor.evaluate_actions(mb)
            ratio = (logp[mask] - mb.old_logp[mask]).exp()
            a = mb.adv[mask]
            clipped = ratio.clamp(1 - eps, 1 + eps)
            policy_loss = -minimum(ratio * a, clipped * a).mean()
            value_loss = ((critic(mb)[mask] - mb.target[mask]) ** 2).mean()
            actor_optimizer.step_from(policy_loss - alpha * entropy[mask].mean())
            critic_optimizer.step_from(value_loss)
        if estimate_old_new_kl(actor, batch) > stop_kl:
            break
```

`step_from` 表示清梯度、反向传播和优化器更新。共享骨干时可以合并为 $L_{\rm actor}+c_vL_{\rm value}-\alpha\bar H$，对共享参数统一更新。若使用优势标准化，应先保存原始价值目标，再对有效位置统计均值和标准差。否则 Critic 学到的尺度会随批次统计量一起漂移。

第一次前向有一个成本很低的检查。关闭随机层并统一采样和重算的概率定义，在参数尚未更新时，所选词的概率比应接近 1。若一开始就出现大量越界项，先核对 Token 的错位、温度、结束标志和权重版本。调整 $\epsilon$ 只会改变异常在损失里的表现。

### 把更新后的权重送回采样端

用[五步更新程序](images/ppo_step.py)把这项检查做两次。第一次在采样后立即重算，第二次在训练结束、刷新采样权重后重算。每个前缀只有两个选择，写对当前字符或写错后结束。每个位置独立学习一个二元 logit 和一个价值标量。固定五次抽样用的均匀随机数，让两轮都经过相同前缀，便于比较概率。

前表的当前概率是为了比较裁剪分支而指定的。现在从旧概率出发，用原始优势训练 12 步，Actor 和 Critic 的学习率均为 0.5。Actor 对五个位置取平均，Critic 最小化均方误差。等号的价值从 0.55 升到 0.9459，逐渐接近固定目标 0.97515。第三步的概率从 0.20 升到约 0.2484，相对最初版本的比值为 1.2419。一次有限步长的更新可以跨过 1.2，下一次计算时才会落在平台上。

将更新后的权重交给采样器，再用同一版参数重算新一批的五个动作，概率比全部回到 1。第三步概率仍约为 0.2484，变化的是分母。这个检查可以区分两种故障。如果刚刷新就偏离 1，先查采样记录与权重同步。如果优化多步后每次重算仍恰好为 1，则要查旧概率是否被当前概率覆盖。

### RLHF-PPO 的四个模型角色

InstructGPT 论文图 2 [[11]](#ref-11) 将示范微调、奖励模型训练和策略优化分成三个阶段。进入第三阶段后，给定一条回答，奖励模型评估它有多受偏好，Critic 则要在答案尚未生成完时预测未来累计回报。前者给出学习信号，后者随生成策略一起变化。

@fig-rl-roles 顶部的四个角色汇入同一批轨迹。左支汇合外部分数与参考概率，右支估计每个前缀的价值。两支在优势计算处对齐。若终止时的模型评分是 $S(x,y)$，一种常用的采样时奖励构造为

::: {.table-responsive}
$$
r_t=\mathbf 1[t=T-1]S(x,y)
-\beta\left(\log\pi_{\rm old}(a_t\mid s_t)
-\log\pi_{\rm ref}(a_t\mid s_t)\right).
$$
:::

![典型 RLHF-PPO 的可训练角色与冻结角色](images/rlhf-roles.png){#fig-rl-roles width=90%}

NeMo RL 的 PPO 指南 [[12]](#ref-12) 展示了策略、价值模型和生成组件的配置关系。部署时更有用的问题是，每个角色要输出什么、何时需要反向传播，以及哪些结果可以缓存。

| 角色 | 针对同一回答的输出 | 参数及复用方式 |
|---|---|---|
| Actor | 回答、所选 Token 的对数概率 | 更新，采样时保存旧概率 |
| Critic | 每个动作前的标量价值 | 更新，旧预测固定用于本批目标 |
| Reward Model | 整段得分或过程分 | 通常冻结，可由规则验证器替代 |
| Reference Model | 参考策略下同一动作的对数概率 | 通常冻结，本批可提前计算 |

五个位置的旧概率足以提供五个 PPO 分母，整轮训练无需为此再常驻一个完整旧模型。若要随时计算精确的全词表旧新 KL，只留五个标量就不够了。同样，生成引擎为了吞吐可能另有一份 Actor 权重。逻辑角色数、同时驻留的权重份数和需要优化器状态的参数量必须分开统计。

### 从一个参数到一轮训练的存储量

先取整数量级，单独比较 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 的骨干。假设 Actor 全参数训练，BF16 权重和梯度各占 2 字节，FP32 主权重、Adam 一阶矩和二阶矩各占 4 字节，按十进制 GB、TB 计算，

$$
M_{\rm train}=P_{\rm total}(2+2+4+4+4)=16P_{\rm total}\ \text{bytes}.
$$

| 全局逻辑状态 | 50B Dense | 500B-A40 MoE |
|---|---:|---:|
| BF16 权重 | 100 GB | 1 TB |
| BF16 梯度 | 100 GB | 1 TB |
| FP32 主权重 | 200 GB | 2 TB |
| Adam 一阶矩 | 200 GB | 2 TB |
| Adam 二阶矩 | 200 GB | 2 TB |
| Actor 合计 | 800 GB | 8 TB |

单个 Token 只经过一部分专家，另一条回答却可能走进完全不同的专家。按全参数预分配时，未被当前 Token 选中的专家也保留训练状态。冻结的同规模参考模型若只保存 BF16 权重，分别再加 100 GB 和 1 TB。独立 Critic 的状态应按其自身规模计算，不能简单把 Actor 的数字乘以四。

全书 V1.2 配置 [[13]](#ref-13) 中，这两个名称指假想的骨干预算。精确骨干分别是 50.41660928B 和 501.384950784B，已含 N-gram 融合投影。两个模型还各有 80B 的 N-gram 表。假定整表也分配相同训练状态，每个模型额外增加 $80\times16=1{,}280$ GB。将完整参数统一按每参数 16 字节估算，分别得到 **2,086.7 GB 和 9,302.2 GB**。这是全局逻辑预算，未计激活、KV Cache、通信缓冲、分片副本和临时工作区，不能直接作为单卡显存需求。

### Rollout 与 Actor 更新的计算量

设 $B$ 为题目数，$G$ 为每题回答数，$L_p,L_o$ 分别是输入和输出长度，$K$ 为遍历本批数据的轮数。先假设回答都一样长，训练时每条都重新处理完整 Prompt，不做前缀复用，

$$
N_{\rm rollout}=BGL_o,\qquad
N_{\rm train}=KBG(L_p+L_o).
$$

即使 Prompt 上的策略损失被掩掉，后续回答仍要读取它的上下文。训练通常要处理输入和输出两段。采样端则把 Prompt 预填充和逐词解码分开统计。这里按每个输出 Token 一次等效解码前向计，忽略首个 Token 可由预填充直接预测的边界差异。

对于一个稠密矩阵，每个参与乘法的权重约对应一次乘加，按 2 FLOPs 计。训练还需计算输入梯度和权重梯度，两次矩阵乘的规模与前向相近。以 $P_{\rm active}$ 近似每个 Token 实际参与矩阵乘的参数量，

::: {.table-responsive}
$$
C_{\rm decode}\approx2P_{\rm active}N_{\rm rollout},\qquad
C_{\rm actor}\approx6P_{\rm active}N_{\rm train},\qquad
\frac{C_{\rm actor}}{C_{\rm decode}}\approx3K\left(1+\frac{L_p}{L_o}\right).
$$
:::

取 $B=128,G=4,L_p=1024,L_o=4096,K=1$。一次采样生成 512 条路径，共 2,097,152 个输出 Token，Actor 训练处理 2,621,440 个位置。按 50B 和 40B 的整数激活参数估算，更新的运算量是解码的 3.75 倍。

| 累计运算量（PFLOPs） | 50B Dense | 500B-A40 MoE |
|---|---:|---:|
| Rollout Decode | 209.7 | 167.8 |
| Actor Training | 786.4 | 629.1 |
| 两项合计 | 996.1 | 796.9 |

实验默认复现上表。把更新轮数从 1 调到 2，解码量不变，Dense 更新增至约 1,572.9 PFLOPs。再把轮数恢复为 1，切到完整配置，观察绿色专家格子和两条合计曲线。横轴为每条回答的生成长度，竖线标出当前长度。

<iframe src="images/cost.html" title="Dense 与 MoE 的采样、训练状态和专家激活计算量" style="width:100%;height:1040px;border:0"></iframe>

完整配置下，Dense 用 64 层混合注意力骨干，MoE 用 48 层 DSA，每层 1 个共享专家、256 个路由专家，默认选 16 个。全书标称激活骨干分别约为 50.417B、39.340B，其中包含整张输入嵌入。按完整词表输出的矩阵乘口径，剔除输入查表和非矩阵状态，计入融合投影后分别得到 48.887758848B、38.534381568B。80B 表每个 Token 只查 2,048 个元素，不能按整张表乘一遍。默认工作点的两项合计因此变为 974.0 和 767.7 PFLOPs。

**改变专家数。** 保持专家池大小、隐藏宽度 $d=6144$、专家中间宽度 $e=2176$ 和其他模块不变。一个 SwiGLU 专家有门控、上投影和下投影三块矩阵。每层多选一个专家，跨 48 层增加的矩阵参数为

::: {.table-responsive}
$$
\Delta P_{\rm mat}=48\times3de=1{,}925{,}185{,}536,\qquad
P_{\rm mat}(k)/10^9=38.534381568+(k-16)\times1.925185536.
$$
:::

在完整配置的第二张曲线图中，横轴改为每层选通的路由专家数。Dense 的用量固定，MoE 每增加一个专家都要在解码和训练两项中计入上式的增量。令 MoE 的矩阵参数量等于 Dense 的 48.887758848B，得到交点 $k\approx21.38$。从 21 调到 22，MoE 的计算量就超过 Dense，训练状态却保持不变。这个变化只是假设改变路由宽度后的算术结果，未评估模型质量。改变每题采样数会同时放大两条曲线，在相同长度和更新轮数下不会移动这个交点。

PFLOPs 在这里表示累计 $10^{15}$ 次浮点运算。上述两项尚未包括 Rollout 预填充、Critic、Reward、Reference、注意力分数与聚合、重计算和通信。解码还受串行生成和权重读取限制，训练则能沿序列并行。即使更新的 FLOPs 更多，解码仍可能占据更长的墙钟时间。与相同回答上的一次 SFT 相比，在线 PPO 至少多了获得这些回答和反馈的过程。

### 从训练指标定位异常

同一批数据上，代理目标提高可能只意味着优化器越来越熟悉旧样本。要判断下一轮是否真的变好，应把采样时的奖励分布、批内的策略变化和下一批独立评估分开记录。尤其要注明统计单位是一条回答、一个有效 Token，还是一次参数更新。

| 指标 | 建议统计口径 | 读数变化时优先核对 |
|---|---|---|
| Reward Mean / Std | 每条回答的原始得分及其标准差 | 题目难度、全对或全错比例、长度 |
| Advantage Mean / Std | 归一化前的有效位置 | 奖励尺度、终止掩码、基线偏差 |
| Value Loss | 预测与固定价值目标的均方误差 | 自举边界及目标是否随更新漂移 |
| Policy Entropy | 每个前缀上的词表熵再平均 | 采样多样性和任务所需的确定性 |
| KL Divergence | 分开记旧到当前、当前到参考 | 单轮更新过大或长期偏移 |
| Probability Ratio | 分位数及对数比的尾部 | 采样版本、重算一致性 |
| Clip Fraction | 有效位置中 $|\rho_t-1|>\epsilon$ 的比例 | 越界方向与优势符号 |
| Gradient Norm | 裁剪梯度之前的全局范数 | 异常批次、损失比例与数值稳定性 |

五步例子中第三、第五步越界，Clip Fraction 为 $2/5=40\%$，恰好都进入平台。若只把第五步优势改为负数，越界比例仍是 40%，真正进入平台的却只剩 20%。诊断时可以同时统计 $\hat A_t>0$ 且 $\rho_t>1+\epsilon$，或 $\hat A_t<0$ 且 $\rho_t<1-\epsilon$ 的比例。若多轮更新后平台比例持续升高、下一批正确率却没有改善，继续增加 $K$ 就要同时权衡剩余梯度信号与新增计算量。

## 总结与思考

验证器只打了一次分，第一步依然能收到梯度。原因在于早期动作改变了整条路径出现的概率，价值基线又把最终得分换算成相对于当前前缀的改善。五步案例中，首步优势为 0.571266，末步只有 0.30，更新后末步还先进入了裁剪平台。放大到 512 条长回答时，多训练一轮能复用已有采样，却要再处理 262 万个位置。决定是否值得复用这批轨迹，可以先看新旧策略还相距多远、有多少样本仍在提供梯度，再用下一批独立回答的收益检验这笔计算是否值得。

如果首轮重算时五个概率比就已经偏离 1，该先排查什么？可以冻结权重，固定同一批 Token，依次核对因果移位、温度、采样过滤和专家路由。等两端在同一权重版本上对齐后，再改变更新轮数，才容易把实现偏差与真实策略变化分开。

## 参考与引用

1. []{#ref-1}**原始论文** John Schulman 等，[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)，2017，arXiv:1707.06347
2. []{#ref-2}**官方教程** OpenAI，[Part 1: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)，Spinning Up
3. []{#ref-3}**原始论文** Kevin Black 等，[Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301)，ICLR 2024，arXiv:2305.13301
4. []{#ref-4}**官方教程** OpenAI，[Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)，Spinning Up
5. []{#ref-5}**原始论文** Ronald J. Williams，[Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696)，Machine Learning 8，1992，229–256
6. []{#ref-6}**原始论文** Richard S. Sutton 等，[Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)，NeurIPS 1999
7. []{#ref-7}**原始论文** John Schulman 等，[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)，ICLR 2016，arXiv:1506.02438
8. []{#ref-8}**在线教材** Nathan Lambert，[RLHF Book: Reinforcement Learning from Human Feedback and LLM Post-Training](https://rlhfbook.com/)
9. []{#ref-9}**原始论文** John Schulman 等，[Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477)，ICML 2015，arXiv:1502.05477
10. []{#ref-10}**官方教程** OpenAI，[Proximal Policy Optimization](https://spinningup.openai.com/en/latest/algorithms/ppo.html)，Spinning Up
11. []{#ref-11}**原始论文** Long Ouyang 等，[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，NeurIPS 2022，arXiv:2203.02155
12. []{#ref-12}**官方文档** NVIDIA，[An In-Depth Walkthrough of PPO in NeMo RL](https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html)，NeMo RL nightly
13. []{#ref-13}**模型规范** LLMSys，[LLMSys 参考模型与计算规范](../../../model-spec.md)，V1.2
