<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.5 强化学习基础

## 章节定位与核心目标

**3.5 的核心不是介绍强化学习算法，而是建立面向基础大模型的统一强化学习数学体系，以经典 PPO 串联完整的学习过程，为 3.6 大模型 RL 算法提供理论基础。**

传统强化学习的基础数学体系已经相对成熟，不需要为了追求技术时效性而引入大量新算法。真正需要重新设计的是知识组织方式、模型案例、数学认知和系统分析。

本节应当让读者在阅读完之后，能够回答五个核心问题：

1. 基础大模型的生成过程如何被描述为强化学习的决策过程？
2. 奖励信号通常不可微，为什么仍然能够优化模型参数？
3. 为什么需要价值函数、优势函数和信用分配？
4. 如何利用采样数据进行稳定的策略更新？
5. 强化学习相比预训练和 SFT，为什么增加了额外的计算、存储和系统开销？

这五个问题构成本节的完整技术主线。

3.5 不追逐算法数量，而是建立一套在未来数年仍然有效的基础知识体系。

## 完整目录大纲

**1. 强化学习与决策建模**

MDP、POMDP、State、Action、Policy、Trajectory、Reward、Return。

**2. 策略梯度与信用分配**

Policy Gradient、Log-Derivative Trick、REINFORCE、Monte Carlo、Reward-to-Go、Credit Assignment。

**3. 价值函数与优势估计**

Value Function、Q Function、Bellman Equation、Baseline、TD Learning、Actor-Critic、GAE。

**4. 采样分布与策略约束**

On-policy、Off-policy、Behavior Policy、Importance Sampling、KL Divergence、Entropy、Trust Region。

**5. PPO 与强化学习计算流程**

PPO-Penalty、PPO-Clip、完整训练闭环、模型角色、计算量、模型状态驻留、训练稳定性。

### 知识体系与逻辑主线

图 3.5-1 强化学习基础的知识递进关系

![强化学习基础的知识递进关系](images/ScreenShot_2026-12-05_225652_123@2x.png)

## 正文详细 PLAN

### 强化学习与决策建模

**核心技术问题：基础大模型的生成过程，为什么能够被描述为强化学习问题？**

#### 写作切入点

建议从预训练、SFT 与强化学习的区别切入，而不是从传统强化学习的游戏案例切入。

预训练和 SFT 通常利用给定数据学习目标分布，而在线强化学习允许模型通过自身策略生成行为、获得反馈，并利用反馈改变自身的行为分布。

图 3.5-2 监督学习与在线强化学习的学习闭环

![监督学习与在线强化学习的学习闭环](images/ScreenShot_2026-12-05_225720_726@2x.png)

这里需要建立一个基本认知：强化学习的特殊性不仅在于 Loss 的变化，还在于训练数据的生成分布会随着策略更新而变化。

同时说明 Offline RL 并不要求训练时在线交互，避免将在线采样描述为所有强化学习方法的必要条件。

#### 核心知识点

首先建立马尔可夫决策过程（Markov Decision Process，MDP）：

\\[ \mathcal M=(\mathcal S,\mathcal A,P,R,\gamma,\rho_0) \\]

| 数学符号              | 核心概念                 | 含义     |
| ----------------- | -------------------- | ------ |
| \\(\mathcal S\\)  | State Space          | 状态空间   |
| \\(\mathcal A\\)  | Action Space         | 动作空间   |
| \\(P\\)           | Transition Function  | 环境状态转移 |
| \\(R\\)           | Reward Function      | 奖励函数   |
| \\(\gamma\\)      | Discount Factor      | 奖励折扣因子 |
| \\(\rho_0\\)      | Initial Distribution | 初始状态分布 |
| \\(\pi\_\theta\\) | Policy               | 参数化策略  |
| \\(\tau\\)        | Trajectory           | 完整决策轨迹 |

进一步介绍状态、观测、动作、环境、策略、Episode 与终止条件之间的关系。

定义轨迹：

\\[ \tau=(s_0,a_0,r_0,\ldots,s_T) \\]

在环境转移不依赖策略参数的常见假设下，定义轨迹概率：

\\[ p\_\theta(\tau)= \rho_0(s_0) \prod\_{t=0}^{T-1} \pi\_\theta(a_t|s_t) P(s\_{t+1}|s_t,a_t) \\]

再引出奖励、回报和优化目标：

\\[ G_t=\sum\_{k=t}^{T-1}\gamma^{k-t}r_k \\]

\\[ J(\theta)=\mathbb E\_{\tau\sim p\_\theta}[G_0] \\]

这里需要严格区分 Reward 与 Return，以及即时奖励、过程奖励和结果奖励。

#### 基础大模型的统一决策建模

这是本小节区别于传统强化学习教材的重要内容。

| 决策要素        | Dense / MoE | 多模态模型            | Diffusion / Flow | Agent     |
| ----------- | ----------- | ---------------- | ---------------- | --------- |
| State       | 上下文序列       | 多模态输入及上下文        | Latent、时间步、条件    | 环境状态      |
| Observation | 当前上下文       | 文本、图像、音视频        | 当前 Latent 与条件    | 环境观测及历史   |
| Action      | Token       | Token 或连续动作      | 随机去噪转移           | 工具调用或控制动作 |
| Policy      | Token 分布    | 条件输出分布           | 随机转移分布           | 行为分布      |
| Trajectory  | 生成序列        | 多模态生成过程          | 去噪轨迹             | 多轮交互      |
| Reward      | 正确性、偏好      | Grounding、跨模态一致性 | 生成质量             | 任务完成度     |
| Termination | EOS、长度限制    | 生成结束             | 去噪结束             | 任务完成或预算耗尽 |

图 3.5-3 不同基础大模型的决策空间与轨迹建模

![不同基础大模型的决策空间与轨迹建模](images/ScreenShot_2026-12-05_225738_433@2x.png)

需要特别说明三个技术边界：

- Dense 与 MoE 的 Token 策略数学形式相同，MoE 专家路由通常是模型内部的计算机制，并不是外部环境中的独立动作。
- 多模态模型不一定改变强化学习的基本数学形式。图像输入、文本输出的 VLM 仍然可以采用自回归 Token 策略。
- Diffusion 和 Flow Matching 需要区分随机采样与确定性采样，不能认为所有去噪过程天然具备可直接用于 REINFORCE 的概率密度。

最后简述 POMDP，引出真实 Agent 的观测与环境完整状态之间的区别。

\*\*不展开内容：\*\*MoE Routing Replay、DDPO、Flow-GRPO、Agentic RL 算法。这些全部留给后续章节。

### 策略梯度与信用分配

**核心技术问题：奖励函数不可微时，为什么仍然能够利用奖励更新模型参数？**

这是整篇文章最重要的数学推导部分。

#### 从策略概率到优化目标

对于自回归基础大模型：

\\[ \pi\_\theta(y|x)= \prod\_{t=1}^{T} \pi\_\theta(y_t|x,y\_{\<t}) \\]

对于具有随机转移的 Diffusion 模型：

\\[ p\_\theta(\tau|c)= p(z_T)\prod\_{t=1}^{T} p\_\theta(z\_{t-1}|z_t,t,c) \\]

两者的生成过程虽然不同，但在适当的概率建模下，都能够利用轨迹概率建立期望奖励目标。

\\[ J(\theta)= \mathbb E\_{\tau\sim p\_\theta}[R(\tau)] \\]

其中 \\(R(\tau)\\) 在这里表示完整轨迹的累计奖励。

#### Policy Gradient 数学推导

不能直接给出 REINFORCE 公式，需要完整推导 Log-Derivative Trick。

\\[ \begin{aligned} \nabla\_\theta J(\theta) &=\nabla\_\theta \int p\_\theta(\tau)R(\tau)d\tau\\\ &=\int R(\tau)\nabla\_\theta p\_\theta(\tau)d\tau\\\ &=\int p\_\theta(\tau)R(\tau) \nabla\_\theta\log p\_\theta(\tau)d\tau\\\ &=\mathbb E\_\tau [R(\tau)\nabla\_\theta\log p\_\theta(\tau)] \end{aligned} \\]

进一步利用轨迹概率的分解：

\\[ \boxed{ \nabla\_\theta J(\theta)= \mathbb E\_\tau \left[ R(\tau) \sum_t\nabla\_\theta \log\pi\_\theta(a_t|s_t) \right] } \\]

这里假设奖励函数本身没有额外的显式参数依赖。

这个推导是 REINFORCE 以及后续众多策略梯度算法共同的数学基础。

[image](https://www.google.com/s2/favicons?domain=https://spinningup.openai.com\&sz=32)

Spinning Up documentation+1

需要让读者理解：

- 奖励函数不必可微。
- 环境状态转移不必可微。
- 模型需要能够计算所采样动作的策略概率及其梯度。
- 通过 Monte Carlo 采样，可以近似估计期望策略梯度。

#### REINFORCE 与 Monte Carlo 估计

从理论期望过渡到实际采样计算：

\\[ \widehat{\nabla\_\theta J} = \frac{1}{B} \sum\_{i=1}^{B} R(\tau_i) \sum_t \nabla\_\theta\log\pi\_\theta(a\_{i,t}|s\_{i,t}) \\]

解释为什么提高采样数量有助于降低估计方差，以及为什么强化学习需要大量 Rollout。

这里完整介绍经典 REINFORCE，但不展开面向大模型改进的 REINFORCE++、RLOO 等算法。

#### Reward-to-Go 与信用分配

当模型生成数千个 Token 后才获得最终奖励时，如何判断哪些行为对最终奖励产生了贡献？

图 3.5-4 即时奖励、终止奖励与 Reward-to-Go（示例中 γ=1）

![即时奖励、终止奖励与 Reward-to-Go（示例中 γ=1）](images/ScreenShot_2026-12-05_225753_599@2x.png)

定义：

\\[ G_t=\sum\_{k=t}^{T-1}\gamma^{k-t}r_k \\]

在折扣回报目标下，Reward-to-Go 形式的策略梯度可表示为：

\\[ \nabla\_\theta J(\theta)= \mathbb E\_\tau \left[ \sum_t\gamma^tG_t \nabla\_\theta\log\pi\_\theta(a_t|s_t) \right] \\]

这里需要明确折扣因子是否取 1，避免全文不同公式采用不同的目标定义。

重点分析：

- 长序列与延迟奖励。
- 稀疏奖励造成的有效学习信号不足。
- Outcome Reward 与 Process Reward 的区别。
- Reward-to-Go 可以排除过去奖励的干扰，但不能自动识别每个 Token 的真实因果贡献。

\*\*本小节结尾：\*\*REINFORCE 已经能够优化策略，但是直接使用采样回报会产生较大的梯度估计方差，因此需要进一步引入价值函数与优势估计。

### 价值函数与优势估计

**核心技术问题：如何判断一个动作比当前策略的平均表现好多少，并改善策略梯度估计？**

这部分建议按照以下顺序展开：

Value Function → Bellman Equation → MC / TD → Baseline → Advantage → Actor-Critic → GAE。

建立三个基础函数。

状态价值：

\\[ V^\pi(s)=\mathbb E\_\pi[G_t|s_t=s] \\]

动作价值：

\\[ Q^\pi(s,a)= \mathbb E\_\pi[G_t|s_t=s,a_t=a] \\]

优势函数：

\\[ A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s) \\]

#### 价值函数与优势函数的直观关系

图 3.5-5 假设三个动作等概率采样时的 Value、Q 与 Advantage

![假设三个动作等概率采样时的 Value、Q 与 Advantage](images/ScreenShot_2026-12-05_225805_869@2x.png)

这里要让读者理解，奖励高不等于优势一定为正，奖励低也不等于优势一定为负。优势描述的是相对于当前策略预期的表现。

介绍 Bellman Expectation Equation：

\\[ V^\pi(s)= \mathbb E\_\pi [r_t+\gamma V^\pi(s\_{t+1})|s_t=s] \\]

进一步介绍 Monte Carlo 和 Temporal Difference 两种估计方法。

| 方法                | 估计目标                         | 特点                   |
| ----------------- | ---------------------------- | -------------------- |
| Monte Carlo       | 完整采样回报 \\(G_t\\)             | 不依赖 Bootstrap，通常方差较高 |
| TD(0)             | \\(r_t+\gamma V(s\_{t+1})\\) | 使用价值估计进行 Bootstrap   |
| n-step TD         | 多步奖励与价值估计                    | 在偏差与方差之间进行权衡         |
| TD(\\(\lambda\\)) | 多种步长估计的组合                    | 通过参数调节估计特性           |

不需要展开 Q-Learning、DQN 等完整算法，只需要解释 Bellman Equation 对价值估计的基础作用。

![学习式价值基线与采样式基线](images/ScreenShot_2026-12-05_225817_078@2x.png)

从 REINFORCE 的数学公式出发，说明在适当条件下减去与当前动作无关的 Baseline，不会改变期望策略梯度。

\\[ \mathbb E\_{a\sim\pi\_\theta} [b(s)\nabla\_\theta\log\pi\_\theta(a|s)] =0 \\]

因此可以将梯度写为：

\\[ \nabla\_\theta J= \mathbb E\_\tau \left[ \sum_t\gamma^t (G_t-b(s_t)) \nabla\_\theta\log\pi\_\theta(a_t|s_t) \right] \\]

价值函数是一种常见的 Baseline，但不是唯一选择。

[image](https://www.google.com/s2/favicons?domain=https://spinningup.openai.com\&sz=32)

Spinning Up documentation+1

这里可以引出两条技术路线：

这是 3.5 与 3.6 最重要的衔接点之一。

3.5 讲清楚 Baseline 的数学条件，3.6 再分析不同采样基线的构造方式、偏差及计算成本。

讲清楚两个模型角色及其优化目标：

Actor 负责产生动作并优化策略，Critic 负责估计状态或动作价值。

Actor 目标：

\\[ L\_{\rm actor}= -\mathbb E_t[ \hat A_t\log\pi\_\theta(a_t|s_t)] \\]

Critic 目标：

\\[ L\_{\rm value}= \mathbb E_t[ (V\_\phi(s_t)-\hat V_t^{\rm target})^2] \\]

需要解释 Actor 和 Critic 可以共享模型 Backbone，也可以采用独立模型，并非必须驻留两个完全相同规模的大模型。

首先定义 TD Residual：

\\[ \delta_t= r_t+\gamma V\_\phi(s\_{t+1})-V\_\phi(s_t) \\]

然后引入 GAE：

\\[ \hat A_t^{\rm GAE} = \sum\_{l=0}^{T-t-1} (\gamma\lambda)^l\delta\_{t+l} \\]

GAE 的重点是通过组合不同步长的优势估计，在偏差与方差之间进行权衡。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

建议正文设计一个可复现的数值仿真实验。

#### GAE 数值仿真实验

![五步轨迹的 TD 误差与 GAE 仿真](images/ScreenShot_2026-12-05_225828_878@2x.png)

假设模型生成 5 个 Token，最后获得奖励 1，终止状态价值为 0。

| Token | Reward | Value | TD Error | GAE   |
| ----- | ------ | ----- | -------- | ----- |
| 1     | 0.0    | 0.30  | 0.046    | 0.571 |
| 2     | 0.0    | 0.35  | 0.046    | 0.558 |
| 3     | 0.0    | 0.40  | 0.144    | 0.544 |
| 4     | 0.0    | 0.55  | 0.143    | 0.425 |
| 5     | 1.0    | 0.70  | 0.300    | 0.300 |

λ=0 时仅使用单步 TD Residual；λ=1 时，在完整终止轨迹条件下退化为 Monte Carlo Return 减去状态价值。该单条轨迹示例只展示估计值变化，不能用来测量统计方差。

\*\*本小节结尾：\*\*优势估计解决了策略梯度的学习信号问题，但还没有解决策略更新之后采样数据分布发生变化的问题。

### 采样分布与策略约束

**核心技术问题：如何利用历史采样数据更新当前策略，并降低策略发生过度变化的风险？**

这一部分虽然属于经典强化学习基础，却与现代大模型强化学习的训练稳定性高度相关。

#### On-policy 与 Off-policy

先建立采样分布的基本概念。

| 学习方式       | 数据来源         | 基本特征                  |
| ---------- | ------------ | --------------------- |
| On-policy  | 当前或近期策略产生的数据 | 通常需要频繁重新采样            |
| Off-policy | 其他行为策略产生的数据  | 可以利用历史样本，但需要处理分布差异    |
| Offline RL | 固定的已有交互数据集   | 训练阶段不要求在线采样，面临分布覆盖等问题 |

需要区分四种策略角色。

图 3.5-6 强化学习中的四种策略角色

![强化学习中的四种策略角色](images/ScreenShot_2026-12-05_225840_005@2x.png)

需要强调：

- Behavior Policy 是实际采样策略。
- Old Policy 是本轮优化开始时的策略。
- Current Policy 是正在更新的策略。
- Reference Policy 用于施加长期行为约束。

在同步 PPO 的标准实现中，Behavior Policy 通常就是 Old Policy。但在复杂的大模型训练系统中，它们可能不同。

这为 3.6 的异步 RL、训练推理不一致、MoE 路由问题建立了统一的数学入口。

#### Importance Sampling

从不同分布下期望值的转换推导重要性采样：

\\[ \mathbb E\_{x\sim p}[f(x)] = \mathbb E\_{x\sim q} \left[ \frac{p(x)}{q(x)}f(x) \right] \\]

该关系要求采样分布覆盖目标分布相关的概率支持空间。

定义单步动作概率比：

\\[ \rho_t(\theta)= \frac{\pi\_\theta(a_t|s_t)} {\mu(a_t|s_t)} \\]

对于相同初始状态分布和环境转移的完整轨迹：

\\[ \rho(\tau)= \prod_t\rho_t(\theta) \\]

\\[ \log\rho(\tau)= \sum_t\log\rho_t(\theta) \\]

需要明确单步动作概率比并不自动等价于完整的状态访问分布修正。

建议加入长序列重要性权重的数学仿真。

#### 长序列概率比累积仿真

![固定单步概率比在长轨迹上的累积](images/ScreenShot_2026-12-05_225852_000@2x.png)

这是各步概率比恒定的数学示例，并非真实模型的概率分布。用于解释长轨迹下直接连乘概率比可能产生的数值问题。

这个例子能够自然解释后续大模型 RL 为什么关注 Token-level、Sequence-level 和 Trajectory-level 的概率比设计。

但是 GSPO 等具体算法留给 3.6。

#### KL Divergence 与策略正则化

定义离散概率分布的 KL 散度：

\\[ D\_{\rm KL}(p\\|q) = \sum_a p(a)\log\frac{p(a)}{q(a)} \\]

进一步给出基础大模型常见的 KL 正则化目标：

\\[ J\_{\rm reg}(\theta)= \mathbb E\_{y\sim\pi\_\theta}[R(x,y)] -\beta D\_{\rm KL} (\pi\_\theta(\cdot|x)\\|\pi\_{\rm ref}(\cdot|x)) \\]

需要说明这里是给定输入条件下的序列级目标，也可以在适当条件下分解为 Token 级 KL 项。

重点区分两类约束。

| 约束对象                       | 核心作用             |
| -------------------------- | ---------------- |
| Current 与 Old Policy       | 降低单次策略更新过大的风险    |
| Current 与 Reference Policy | 控制长期策略相对于参考行为的偏移 |

两者不能混为一谈。

#### Entropy 与探索

定义策略熵：

\\[ H(\pi\_\theta(\cdot|s)) = -\mathbb E\_{a\sim\pi\_\theta} [\log\pi\_\theta(a|s)] \\]

需要讲清楚：

- 策略熵衡量输出分布的不确定性。
- 熵正则化可以鼓励策略保持探索能力。
- 熵过低可能伴随探索不足，但熵高也不意味着模型能力更强。
- 探索与利用之间存在权衡。

为后续 Reasoning RL 中的 Entropy Collapse、探索能力下降等现象建立基础认知。

#### Trust Region

简述 TRPO 的基本优化思想：

\\[ \max\_\theta L\_{\pi\_{\rm old}}(\theta) \\]

\\[ \text{s.t.}\quad \mathbb E_s[ D\_{\rm KL}( \pi\_{\rm old}(\cdot|s) \\|\pi\_\theta(\cdot|s))] \leq\delta \\]

这里不需要展开 Natural Gradient、Fisher Information Matrix、共轭梯度等完整求解过程。

只需解释为什么严格的约束优化计算较为复杂，以及 PPO 如何尝试通过更容易实现的代理目标获得类似的更新控制效果。

[image](https://www.google.com/s2/favicons?domain=https://spinningup.openai.com\&sz=32)

Spinning Up documentation+1

\*\*本小节结尾：\*\*策略梯度提供优化方向，优势估计改善学习信号，重要性采样和策略约束控制更新过程。这些组件最终在 PPO 中形成一个完整的强化学习算法。

### PPO 与强化学习计算流程

**核心技术问题：如何将前面所有强化学习基础知识组织成一个完整、可运行的训练闭环？**

PPO 是本节的综合案例，而不是现代大模型 RL 算法的起点与终点。

#### 从 TRPO 到 PPO

首先介绍未裁剪的策略代理目标：

\\[ L^{\rm CPI}(\theta)= \mathbb E_t[ \rho_t(\theta)\hat A_t] \\]

对于标准 PPO：

\\[ \rho_t(\theta)= \frac{\pi\_\theta(a_t|s_t)} {\pi\_{\rm old}(a_t|s_t)} \\]

然后介绍 PPO-Penalty：

\\[ L^{\rm KL}(\theta)= \mathbb E_t[ \rho_t(\theta)\hat A_t -\beta D\_{\rm KL} (\pi\_{\rm old}\\|\pi\_\theta)] \\]

以及经典 PPO-Clip：

\\[ \boxed{ L^{\rm CLIP}(\theta)= \mathbb E_t \left[ \min\left( \rho_t\hat A_t, \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon) \hat A_t \right) \right] } \\]

这部分可以保留原稿中的 PPO 公式，但必须重新解释其数学来源。

PPO Clipping 的作用是消除某些方向上过度改变动作概率的优化激励，而不是严格限制所有概率比都位于裁剪区间。

[image](https://www.google.com/s2/favicons?domain=https://spinningup.openai.com\&sz=32)

Spinning Up documentation+1

#### PPO 正优势与负优势裁剪仿真

![正优势下 PPO 裁剪与未裁剪目标](images/ScreenShot_2026-12-05_225907_236@2x.png)

仿真支持正优势 A=+1 和负优势 A=−1 两种条件，截图展示正优势。

正优势：当概率比超过 1.20 时，进一步增加该动作概率不再提高对应的裁剪代理目标。

#### PPO 完整学习闭环

图 3.5-7 PPO 端到端强化学习计算流程

![PPO 端到端强化学习计算流程](images/ScreenShot_2026-12-05_225917_050@2x.png)

建议给出一个简洁的算法伪代码，帮助读者建立完整的执行顺序。

```
initialize actor_policyinitialize criticfor iteration in range(num_iterations):    # 1. 固定本轮采样策略    old_policy = snapshot(actor_policy)    # 2. Rollout：生成轨迹    trajectories = rollout(old_policy)    # 3. 计算奖励    rewards = evaluate(trajectories)    # 4. 估计价值与优势    values = critic(trajectories.states)    advantages = compute_gae(rewards, values)    value_targets = advantages + values    # 5. 多次使用本轮采样数据    for epoch in range(update_epochs):        ratio = compute_probability_ratio(            actor_policy, old_policy, trajectories        )        actor_loss = -ppo_clip(ratio, advantages)        critic_loss = value_loss(critic, value_targets)
```

实际实现还需要处理终止状态、Mask、Mini-batch、梯度分离、优势归一化、熵正则化及 KL Early Stopping 等问题。

本节伪代码不涉及具体训练框架。

#### 从经典 PPO 到基础大模型 PPO

这里保留原稿中的四模型架构，但应明确它是典型 RLHF-PPO 的实现，而不是 PPO 算法本身的必要条件。

图 3.5-8 典型 RLHF-PPO 的四模型逻辑角色

![典型 RLHF-PPO 的四模型逻辑角色](images/ScreenShot_2026-12-05_225931_421@2x.png)

| 模型角色            | 作用           | 参数状态 |
| --------------- | ------------ | ---- |
| Actor           | 生成轨迹、计算策略概率  | 更新   |
| Critic          | 估计未来累计回报     | 更新   |
| Reward Model    | 对生成结果或过程提供奖励 | 通常冻结 |
| Reference Model | 提供参考策略概率     | 通常冻结 |

额外说明 Old Policy 和 Rollout Policy 是逻辑角色，未必需要额外完整的模型权重副本。

这里不展开 PPO 与 GRPO 的四模型、三模型、双模型等不同实现对比，留给 3.6。

#### 强化学习基础计算分析

按照全书统一的贯穿模型规范，采用：

- LLMSys-50B Dense。
- LLMSys-500B-A40 MoE。

这一节只需要建立计算量与存储量的基础认知，不讨论复杂的 RL 集群并行策略。

**模型权重与训练状态**

假设使用 BF16 权重、BF16 梯度、FP32 Master Weight 及 FP32 Adam 优化器状态。

\\[ M\_{\rm train} = P(2+2+4+4+4) = 16P \\]

| 模型状态               | 50B Dense  | 500B-A40 MoE |
| ------------------ | ---------- | ------------ |
| BF16 权重            | 100 GB     | 1 TB         |
| BF16 梯度            | 100 GB     | 1 TB         |
| FP32 Master Weight | 200 GB     | 2 TB         |
| Adam 一阶状态          | 200 GB     | 2 TB         |
| Adam 二阶状态          | 200 GB     | 2 TB         |
| **Actor 训练状态合计**   | **800 GB** | **8 TB**     |

这是假设全部参数参与训练的全局逻辑状态总量，不是单卡显存需求，也不包括 Activation、KV Cache、通信缓冲区等额外开销。

通过这一计算让读者理解：MoE 的激活参数量影响计算量，但总参数量依然影响模型存储和优化器状态。

**Rollout 与策略更新的计算量**

定义：

\\[ B=\text{Prompt 数量} \\]

\\[ G=\text{每个 Prompt 的采样数量} \\]

\\[ L_p=\text{输入长度},\quad L_o=\text{输出长度} \\]

\\[ K=\text{每批轨迹重复更新次数} \\]

近似得到：

\\[ N\_{\rm rollout}=BGL_o \\]

\\[ N\_{\rm train}=KBG(L_p+L_o) \\]

采用线性层参数主导的简化 FLOPs 模型：

\\[ C\_{\rm decode}\approx 2P\_{\rm active}N\_{\rm rollout} \\]

\\[ C\_{\rm actor}\approx 6P\_{\rm active}N\_{\rm train} \\]

#### 强化学习基础计算量仿真

![Rollout Decode 与 Actor 更新计算量仿真](images/ScreenShot_2026-12-05_225945_829@2x.png)

固定 Prompt 长度为 1,024 Token，调整采样规模和策略更新次数。

| 累计 PFLOPs      | 50B Dense | 500B-A40 |
| -------------- | --------- | -------- |
| Rollout Decode | 209.7     | 167.8    |
| Actor Training | 786.4     | 629.1    |
| 上述两项合计         | 996.1     | 796.9    |

简化的理论计算量，不包括 Rollout Prefill、Critic、Reward、Reference、额外 Attention 计算、重计算及通信。PFLOPs 表示累计浮点运算次数，不代表每秒算力或实际训练时间。

这个计算案例只需要说明三个结论：

第一，强化学习相比 SFT 增加了生成与反馈计算。

第二，采样数量、生成长度和重复更新次数会直接影响强化学习计算开销。

第三，Dense 与 MoE 在权重存储、激活计算量和训练状态上具有不同的系统成本。

至于 PPO、GRPO、GSPO 等算法之间的具体资源开销对比，在 3.6 进一步计算。

#### 强化学习基础稳定性指标

最后简述几个通用指标，为 3.6 建立共同的评估口径。

| 指标                   | 主要观察对象       |
| -------------------- | ------------ |
| Reward Mean / Std    | 奖励分布及波动      |
| Advantage Mean / Std | 相对学习信号       |
| Value Loss           | 价值估计误差       |
| Policy Entropy       | 策略分布的集中程度    |
| KL Divergence        | 策略分布偏移       |
| Probability Ratio    | 新旧或行为策略的概率差异 |
| Clip Fraction        | PPO 裁剪生效情况   |
| Gradient Norm        | 参数更新的梯度幅度    |

不必在本节展开 Reward Hacking、训练推理不一致、异步采样、MoE Router Drift 等具体问题的解决方法。

## 统一贯穿案例设计

我建议本节不要每个小节都使用不同的独立案例，而是采用一个小型强化学习生成案例和两种系统规模模型贯穿全文。

### 案例 A：基础大模型生成一条推理序列

使用一个生成 5 个 Token、最终获得奖励的简化任务作为统一数学案例。

| 小节            | 使用同一案例解释                               |
| ------------- | -------------------------------------- |
| 强化学习与决策建模     | Token、状态、轨迹、奖励                         |
| 策略梯度与信用分配     | Log Probability、REINFORCE、Reward-to-Go |
| 价值函数与优势估计     | Value、TD Residual、GAE                  |
| 采样分布与策略约束     | 更新前后概率比、KL、Entropy                     |
| PPO 与强化学习计算流程 | Clipping、Loss、完整参数更新                   |

建议正式撰写时固定以下初始仿真数据。

| Token | Old Probability | New Probability | Reward | Critic Value |
| ----- | --------------- | --------------- | ------ | ------------ |
| 1     | 0.40            | 0.44            | 0      | 0.30         |
| 2     | 0.50            | 0.45            | 0      | 0.35         |
| 3     | 0.20            | 0.25            | 0      | 0.40         |
| 4     | 0.60            | 0.57            | 0      | 0.55         |
| 5     | 0.40            | 0.52            | 1      | 0.70         |

统一设置终止状态价值为 0、\\(\gamma=0.99\\)、\\(\lambda=0.95\\)、\\(\epsilon=0.2\\)。

### 贯穿案例：从 Rollout 到 PPO Loss

使用同一组假设数据，完整计算 TD、GAE、Probability Ratio 和 PPO 代理目标。

| Token | TD Error | GAE    | Ratio | PPO Obj. |
| ----- | -------- | ------ | ----- | -------- |
| 1     | 0.0465   | 0.5713 | 1.10  | 0.6284   |
| 2     | 0.0460   | 0.5580 | 0.90  | 0.5022   |
| 3     | 0.1445   | 0.5444 | 1.25  | 0.6532   |
| 4     | 0.1430   | 0.4251 | 0.95  | 0.4039   |
| 5     | 0.3000   | 0.3000 | 1.30  | 0.3600   |

平均 PPO 代理目标

**0.5095**

Actor Loss

**-0.5095**

不使用优势归一化、KL 惩罚和熵正则化。示例仅用于说明数学计算，不代表实际模型训练结果。仅有被采样动作的概率不能计算完整分布的精确 KL 或 Entropy，正式仿真应另外提供完整动作分布。

这个贯穿案例比每个小节单独使用一个数学例子更有教材价值。

### 案例 B：LLMSys-50B Dense 与 LLMSys-500B-A40 MoE

用于将上述小型数学案例扩展至真实基础大模型的计算规模，主要分析：

- Actor 权重驻留。
- Critic 与 Reference 的逻辑角色。
- Rollout 生成计算。
- 策略更新计算。
- 总参数量与激活参数量的区别。

多模态与 Diffusion 则作为统一数学框架的扩展案例，不在本节强行建立新的模型参数规范。

## Reference 完整规划

本节 Reference 不需要追求最新论文数量，应该以经典教材、原始论文、大学课程和工程教程为主。

### Reference 组织方式

| 对应小节      | 核心参考资料                                                                                                                                                                      | 阅读重点                               |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 强化学习与决策建模 | [Sutton & Barto: Reinforcement Learning, 2nd Edition](https://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)                                            | MDP、Return、Policy                  |
| 强化学习与决策建模 | [OpenAI Spinning Up: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html?utm_source=chatgpt.com)                                           | 决策建模与基础概念                          |
| 策略梯度与信用分配 | [REINFORCE，Williams, 1992](https://doi.org/10.1007/BF00992696?utm_source=chatgpt.com)                                                                                       | 策略梯度的原始数学基础                        |
| 策略梯度与信用分配 | [Policy Gradient Methods with Function Approximation](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html?utm_source=chatgpt.com) | Policy Gradient Theorem            |
| 策略梯度与信用分配 | [OpenAI Spinning Up: Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html?utm_source=chatgpt.com)                                         | REINFORCE、Baseline、Reward-to-Go 推导 |
| 价值函数与优势估计 | [Sutton & Barto, Chapters 3–7, 13](https://incompleteideas.net/book/the-book-2nd.html?utm_source=chatgpt.com)                                                               | Bellman、MC、TD、Actor-Critic         |
| 价值函数与优势估计 | [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438?utm_source=chatgpt.com)                                                                                 | GAE 原始论文及偏差方差权衡                    |
| 采样分布与策略约束 | [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477?utm_source=chatgpt.com)                                                                                 | Trust Region、KL Constraint         |
| 采样分布与策略约束 | [OpenAI Spinning Up: TRPO](https://spinningup.openai.com/en/latest/algorithms/trpo.html?utm_source=chatgpt.com)                                                             | 策略约束数学解释                           |
| PPO 与计算流程 | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347?utm_source=chatgpt.com)                                                                          | PPO-Penalty、PPO-Clip               |
| PPO 与计算流程 | [OpenAI Spinning Up: PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html?utm_source=chatgpt.com)                                                               | 算法伪代码、更新流程                         |
| PPO 与计算流程 | [NVIDIA NeMo RL: PPO](https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html?utm_source=chatgpt.com)                                                                       | 基础大模型计算流程                          |
| PPO 与计算流程 | [InstructGPT](https://arxiv.org/abs/2203.02155?utm_source=chatgpt.com)                                                                                                      | 大模型 RLHF-PPO 案例                    |
| 全文        | [Nathan Lambert: Reinforcement Learning from Human Feedback](https://rlhfbook.com/?utm_source=chatgpt.com)                                                                  | 经典 RL 与基础大模型的联系                    |
| 扩展阅读      | [Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301?utm_source=chatgpt.com)                                                            | Diffusion 决策建模                     |

不需要在 3.5 中单独增加最新技术趋势小节，也不需要在文章结尾集中罗列近几年的强化学习论文。

3.5 只需要把长期有效的强化学习基础讲透。

## 可直接使用的最终 PLAN

以下是建议放入 3.5 文章目录、用于后续 Reference 和 Main 撰写的精简版 PLAN。

**章节定位**　建立面向基础大模型的统一强化学习数学认知，以决策过程、策略梯度、信用分配、价值函数、优势估计、采样分布及策略约束为主线，最终通过经典 PPO 形成完整的强化学习计算闭环，为 3.6 大模型 RL 算法提供理论基础。

**核心技术问题**　基础大模型如何利用自主生成或环境交互获得奖励反馈，并将奖励转化为稳定、有效的策略参数更新？

**大纲范围**　MDP、POMDP、Reward、Return、Trajectory；Policy Gradient、REINFORCE、Monte Carlo、Credit Assignment；Value Function、Bellman Equation、Baseline、TD、Actor-Critic、GAE；On-policy、Off-policy、Importance Sampling、KL Divergence、Entropy、Trust Region；PPO-Penalty、PPO-Clip 与强化学习计算流程。

**贯穿模型写作切入点**　采用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为系统计算贯穿模型，同时将多模态、Diffusion、Flow Matching、Agent 纳入统一的决策与轨迹建模。使用固定的五步生成轨迹贯穿 Reward、Return、Policy Gradient、Value、GAE、Importance Ratio 与 PPO Loss 的数学计算。

### 强化学习与决策建模

从预训练、SFT 与在线强化学习的区别切入，介绍策略驱动的数据生成和学习闭环。建立 MDP、POMDP、State、Observation、Action、Policy、Transition、Reward、Return、Trajectory、Episode 等基本概念，定义轨迹概率与期望累计奖励优化目标。

统一分析 Dense、MoE、多模态、Diffusion、Flow Matching 和 Agent 的状态空间、动作空间、策略概率与轨迹空间。区分离散动作与连续动作、确定性生成与随机生成、完整环境状态与局部观测。

### 策略梯度与信用分配

从期望累计奖励目标出发，利用 Log-Derivative Trick 完整推导 Policy Gradient 与 REINFORCE，解释不可微奖励和环境反馈如何通过策略概率实现参数更新。

介绍 Monte Carlo 采样估计、Reward-to-Go、稀疏奖励、延迟奖励、Outcome Reward、Process Reward 与 Credit Assignment。结合生成序列和去噪轨迹理解统一的策略梯度数学形式。

### 价值函数与优势估计

建立 State Value、Action Value、Advantage Function 与 Bellman Equation，介绍 Monte Carlo、TD Learning、Bootstrap、n-step TD 及偏差方差权衡。

推导 Baseline 对策略梯度期望和方差的影响，介绍 Actor-Critic 的基本原理、Actor 与 Critic 的训练目标，并完整推导 TD Residual 与 GAE。

通过固定生成轨迹开展优势估计仿真。简述可学习 Baseline 与基于采样的 Baseline 两条技术路线，为 3.6 的 RLOO、GRPO 等算法建立理论基础。

### 采样分布与策略约束

介绍 On-policy、Off-policy 与 Offline RL，区分 Current Policy、Old Policy、Behavior Policy、Reference Policy。

推导 Importance Sampling、单步动作概率比与完整轨迹概率比，通过长序列仿真分析概率比累积及估计方差问题。

介绍 KL Divergence、KL Penalty、KL Constraint、Entropy、Exploration 与 Trust Region，区分单轮策略更新约束与长期参考策略约束。简述 TRPO 的基本思想，为 PPO 及现代大模型 RL 算法建立数学基础。

### PPO 与强化学习计算流程

从策略梯度代理目标出发，介绍 PPO-Penalty、PPO-Clip 的数学原理，分析正负优势下的裁剪行为及其局限性。

通过 PPO 串联 Rollout、Reward、Return、Value、Advantage、Policy Optimization、Actor/Critic Update 的完整计算过程，并给出算法伪代码。

以典型 RLHF-PPO 为例介绍 Actor、Critic、Reward、Reference 的逻辑角色，区分模型角色与物理权重副本。

基于 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 分析模型权重、优化器状态、Rollout Token 数量与 Actor Training FLOPs，建立强化学习计算和存储开销的基础认知。简述 Reward、Advantage、Entropy、KL、Clip Fraction 等稳定性指标。

**章节边界**　本节完整讲解经典强化学习数学基础与 PPO 原理，不展开 DPO、GRPO、DAPO、Dr.GRPO、GSPO、CISPO、DDPO、Flow-GRPO 等现代大模型算法，不展开 MoE Routing Replay、异步 RL 修正及分布式训练系统实现。相关算法演进和模型适配放在 3.6 或后续章节。

**图片规划**　强化学习知识体系、监督学习与强化学习闭环、不同基础模型的统一决策轨迹、奖励与信用分配、Value/Q/Advantage、四种策略角色、PPO Clipping 曲线、PPO 端到端计算闭环。

**仿真规划**　GAE 数值仿真、长轨迹重要性采样仿真、PPO Clipping 仿真、50B Dense 与 500B-A40 MoE 强化学习基础计算量分析。

**Reference 原则**　以 Sutton & Barto、REINFORCE、Policy Gradient Theorem、GAE、TRPO、PPO 等经典教材和原始论文作为数学依据，以 OpenAI Spinning Up、Nathan Lambert RLHF Book 和 NVIDIA NeMo RL 作为基础大模型及工程实现的参考。现代 RL 算法论文主要归入 3.6。

剩余的风险主要有三个：

- 数学推导较多，正式 Main 需要避免变成传统强化学习教材的公式堆砌。
- 第五小节的系统计算分析应与 3.6 的算法和资源开销对比保持边界。
