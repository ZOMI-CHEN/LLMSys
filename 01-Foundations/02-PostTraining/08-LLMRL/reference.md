<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.8 大模型 RL 算法

## 目录大纲

**大纲范围**　Critic-free RL、REINFORCE++、ReMax、RLOO、GRPO；RLVR、Verifier、Reasoning RL、Dynamic Sampling；Dr.GRPO、DAPO、GSPO、CISPO、SAPO、Token/Sequence-level Optimization、Loss Aggregation；Training-Inference Mismatch、Off-policy Correction、Importance Sampling Correction、Routing Replay；Multimodal RL；DDPO、DPOK、Flow-GRPO、DiffusionNFT、Advantage Weighted Matching。

**贯穿模型写作切入点**　采用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为定量系统分析模型，沿用 2.7 的基础参数及计算规范。将单条生成轨迹扩展为同一 Prompt 下多条不同奖励、不同长度的 Response，统一计算 RLOO、GRPO、Dr.GRPO、DAPO、GSPO、CISPO、SAPO 的优势估计、概率比、Loss 归约与梯度权重。多模态和 Diffusion 使用独立的生成任务及轨迹计算案例。

**章节定位**　承接 2.7 强化学习基础，围绕基础大模型强化学习的优势估计、有效采样、策略更新、优化粒度、分布修正和生成模型适配，建立现代大模型 RL 算法的统一数学框架与系统计算认知。

**核心技术问题**　经典强化学习算法应用于大规模基础模型时面临哪些计算、采样和优化问题？现代强化学习算法如何通过改变优势估计、采样策略、概率比、梯度权重及优化目标，提高学习效率并适配不同基础模型架构？

### 大模型策略优化与优势估计

沿 Critic 成本解释 REINFORCE++、RLOO 与 GRPO 的优势估计如何演进。

承接经典 PPO，分析 Critic 的模型状态、价值估计与计算成本。介绍 Critic-based 与 Critic-free 两条路线，以及 REINFORCE++、ReMax、RLOO 等基于采样的优势估计方法。

重点推导 RLOO 的 Leave-one-out Baseline、GRPO 的 Group Relative Advantage 与策略优化目标，比较不同优势估计方法的数学条件、计算成本和局限性。

### 可验证强化学习与高效采样

把验证器误差、组采样和 Dynamic Sampling 串成有效学习信号的分析。

介绍 RLHF、RLAIF、RLVR 的奖励来源区别，建立 Verifier 驱动的生成、验证、学习闭环。结合代表性推理模型介绍可验证奖励、Reasoning RL、组采样与学习信号。

分析组内奖励一致导致相对优势为零的问题，推导二值奖励条件下有效采样组概率，介绍 Dynamic Sampling、采样预算、有效训练轨迹与计算成本之间的关系。

### 策略更新与优化粒度

在相同轨迹上对照 Token 与 Sequence 粒度、梯度权重与 Loss 归约。

建立统一的策略梯度组件框架，从 Advantage、Sampling、Loss Aggregation、Importance Ratio、Gradient Weight 五个维度组织算法演进。

介绍 Dr.GRPO 的归一化偏差修正，DAPO 的 Clip-Higher、Dynamic Sampling、Token-level Loss 与 Overlong Reward Shaping，GSPO 的长度归一化序列概率比和序列级裁剪，CISPO 的重要性权重裁剪与 Stop Gradient，以及 SAPO 的平滑梯度门控。

通过统一数学仿真对比不同算法的梯度权重、优化粒度、序列长度影响与采样效率，避免将算法组织为彼此独立的论文介绍。

### 训练推理一致性与 MoE RL

把采样策略、更新策略的概率漂移与 MoE 路由重放的状态成本一起核算。

分析 Rollout Engine 与 Training Engine 的数值执行、采样分布和权重版本差异，区分 Numerical Mismatch、Sampling Mismatch 与 Policy Lag。

建立 Policy Update Ratio 和 Rollout Correction Ratio 的统一关系，介绍 Truncated Importance Sampling、Token/Sequence-level Correction、Masking、Effective Sample Size 等算法修正方法。

针对 MoE 模型介绍 Router Shift、Router Drift、Routing Replay、专家路由一致性及其对策略概率、梯度计算和训练稳定性的影响。结合 LLMSys-500B-A40 MoE 分析路由索引存储及算法额外开销。

### 多模态大模型 RL

跟踪视觉条件、动作 Token 和奖励生成在多模态强化学习中的负载。

建立文本、图像、视频、音频等条件下的统一多模态策略优化形式，分析视觉推理、视觉定位、视频时序理解、跨模态一致性等任务的奖励与动作空间。

结合代表性多模态模型介绍 GRPO、SAPO 等算法的适配，分析多模态 Encoder、条件特征复用、有效动作 Token、Reward Model 与训练计算成本。

不重复多模态模型基础架构，不展开 Agentic RL 的环境交互与长程信用分配。

### Diffusion 与 Flow Matching RL

对照随机去噪、流匹配采样及生成目标上的奖励加权。

承接随机去噪轨迹的强化学习数学建模，介绍 DDPO、DPOK 的反向去噪轨迹策略优化方法。

分析 Flow Matching 的 ODE/SDE 采样及概率建模，介绍 Flow-GRPO 的多样本生成、组相对优势估计与策略更新。

进一步介绍 DiffusionNFT、Advantage Weighted Matching 等奖励驱动的前向匹配方法，建立从反向采样轨迹优化向生成模型原有训练目标适配的演进认知。

比较自回归模型与 Diffusion/Flow 模型的轨迹长度、概率形式、生成计算量及轨迹存储开销。

**统一系统分析**　沿用 2.7 模型参数和计算规范，比较 PPO 与 Critic-free RL 的模型状态、Rollout 计算、有效采样比例、Actor/Critic Training FLOPs、MoE Routing Replay 数据量以及 Diffusion Latent 轨迹存储量。系统分析融入各算法小节，不单独重复基础计算公式。

**章节边界**　不重新推导 2.7 中的 MDP、Policy Gradient、Bellman Equation、GAE、经典 PPO、Importance Sampling 和 KL 数学基础。DPO 与奖励模型训练归入 2.6；Entropy Collapse、Reward Hacking、探索策略与训练稳定性归入 2.9；多轮环境交互、Agentic RL 和长轨迹信用分配归入 2.10；分布式 RL 调度与软硬件协同归入后续训练系统章节。

**图片规划**　大模型 RL 算法演进体系、Critic-based/Critic-free 路线、GRPO 组相对优势、RLVR 闭环、Dynamic Sampling、统一策略优化组件、Token/Sequence Loss、梯度裁剪与软门控、训练推理一致性、MoE Routing Replay、多模态 RL、Diffusion RL 演进路线。

**仿真规划**　统一优势估计、有效采样概率、Loss Aggregation、梯度裁剪与软权重、Dense/MoE 模型状态与路由成本、Diffusion 采样计算与轨迹存储。

**Reference 原则**　以代表性算法原始论文作为数学依据，以 verl、TRL、NeMo RL、OpenRLHF 和 verl-omni 作为工程实现依据。优先选择能够代表技术演进方向的经典工作，避免机械追逐最新算法数量。

- 第三小节和第六小节可通过统一公式及共享案例减少重复。
- **边界风险**：第四小节的算法修正必须与 2.9 的稳定性分析、后续训练系统实现保持边界。
- **技术验证风险**：部分 2026 年研究仍属于较新的研究成果，需要区分论文报告的效果、已经验证的工程实践与尚未形成共识的技术方向。

## 章节定位与写作思路

**以策略优化算法的演进为核心，同时覆盖 Dense、MoE、多模态、Diffusion 和 Flow Matching 基础模型。**

2.7 已经冻结了完整的强化学习基础数学体系，因此 2.8 不需要重新推导 MDP、Policy Gradient、REINFORCE、GAE、PPO、KL 和 Importance Sampling，而应该直接站在这些基础之上，回答一个更重要的问题：

**为什么经典强化学习算法在基础大模型上不再足够？现代大模型 RL 算法究竟改变了什么？**

我建议围绕六个演进驱动力组织整篇文章：

| 演进驱动力    | 需要解决的技术问题           | 代表性技术                            |
| -------- | ------------------- | -------------------------------- |
| 降低价值估计成本 | 是否必须训练 Critic？      | RLOO、GRPO                        |
| 提升采样有效性  | 如何避免大量无效 Rollout？   | RLVR、Dynamic Sampling            |
| 修正优化目标偏差 | 长短序列是否获得合理的梯度权重？    | Dr.GRPO、DAPO                     |
| 改进策略更新机制 | 应该裁剪目标函数、概率比还是梯度权重？ | GSPO、CISPO、SAPO                  |
| 修正采样分布偏移 | 训练和推理策略不一致如何处理？     | IS Correction、TIS、Routing Replay |
| 扩展生成模型空间 | RL 如何适用于非文本和非自回归模型？ | Multimodal RL、DDPO、Flow-GRPO     |

## 与前后章节的边界

除了已经冻结的 2.7，2.8 还必须考虑 2.9、2.10 的内容，否则强化学习相关章节会出现大量重复。

| 章节                    | 核心问题                | 内容边界                                  |
| --------------------- | ------------------- | ------------------------------------- |
| 2.6 偏好学习与奖励建模         | 如何定义学习信号？           | RM、ORM、PRM、DPO                        |
| 2.7 强化学习基础            | 强化学习为什么能够工作？        | MDP、Policy Gradient、GAE、PPO、IS、KL     |
| **2.8 大模型 RL 算法**     | 如何针对基础大模型改进策略优化？    | GRPO、DAPO、GSPO、CISPO、模型适配             |
| 2.9 RL 稳定性与探索         | 为什么 RL 会不稳定、失去探索能力？ | Entropy Collapse、Reward Hacking、训练稳定性 |
| 2.10 Agentic RL 与长轨迹学习 | 如何处理复杂环境和长程决策？      | Multi-turn RL、环境交互、长轨迹信用分配            |
| 2.4 知识蒸馏与能力迁移         | 如何迁移已经获得的能力？        | 蒸馏、能力迁移                               |
| 2.5 持续学习与能力演进        | 如何持续获得新能力？          | Continual Learning、能力保持               |

需要特别注意：RLVR 是奖励与验证机制驱动的强化学习范式，并不是一个独立的策略优化算法。PPO、GRPO、GSPO、CISPO 等都可以在 RLVR 场景中使用。

因此，2.8 应当介绍 RLVR 如何改变采样及策略优化过程，而不是重新讲解奖励建模，也不应该提前展开 2.9 的探索与稳定性问题。

图 2.8-1 现代基础大模型强化学习算法的知识体系

![现代基础大模型强化学习算法的知识体系](images/map.png)

与 2.7 不同，本节最重要的是第三小节，即不同算法如何改变策略优化目标、梯度权重、概率比和优化粒度。

## 各小节详细写作安排

### 大模型策略优化与优势估计

**核心技术问题：为什么大模型强化学习可以不再依赖独立的 Critic 网络？**

#### 从经典 PPO 到大模型 PPO

承接 2.7 的经典 PPO，不再重复数学推导，而是直接分析 PPO 应用到大模型之后面临的三个问题：

- Critic 网络可能引入大量额外训练状态。
- 长序列生成使得 Token 级价值估计更加困难。
- 对同一个 Prompt 可以并行生成多个 Response，为基于采样的价值估计提供了条件。

由此引出两条优势估计路线。

图 2.8-2 大模型强化学习的两类优势估计路线

![大模型强化学习的两类优势估计路线](images/GRPO.svg)

这里不能简单得出 Critic-free 优于 Critic-based 的结论。两者分别使用不同的计算资源估计学习信号。

Critic-based 需要价值网络的训练和推理；Critic-free 通常更依赖采样数量、奖励分布和基线构造。

#### REINFORCE++、ReMax 与 RLOO

这里的重点不是三个算法的完整发展历史，而是解释不同 Baseline 如何构造。

| 算法          | Baseline / Advantage 的主要来源 |
| ----------- | -------------------------- |
| PPO         | Critic 价值估计与 GAE           |
| REINFORCE++ | 采样回报及其标准化                  |
| ReMax       | Greedy Response 的奖励        |
| RLOO        | 同组其他 Response 的平均奖励        |
| GRPO        | 同组奖励的相对标准化                 |

重点推导 RLOO：

\\[ b_i=\frac{1}{G-1}\sum\_{j\ne i}R_j \\]

\\[ \hat A_i^{\rm RLOO}=R_i-b_i \\]

在同一 Prompt 下独立采样等适当条件下，Leave-one-out Baseline 不依赖当前被估计的动作轨迹，因此能够作为策略梯度的基线。

#### GRPO 核心原理

GRPO 应当是本小节重点。

从同一 Prompt 生成多个候选 Response：

\\[ \\{y_1,y_2,\ldots,y_G\\} \sim\pi\_{\rm old}(\cdot|x) \\]

得到对应奖励：

\\[ \mathbf R=(R_1,R_2,\ldots,R_G) \\]

构造组相对优势：

\\[ \hat A_i= \frac{R_i-\operatorname{mean}(\mathbf R)} {\operatorname{std}(\mathbf R)+\varepsilon} \\]

对于常见的 Outcome Reward 版本，将序列级优势分配到对应的生成 Token：

\\[ \hat A\_{i,t}=\hat A_i \\]

然后采用 PPO 风格的裁剪代理目标进行更新。

需要说明原始 GRPO 也包含过程监督形式，这里以结果奖励版本为主要讲解对象。GRPO 最早由 DeepSeekMath 提出，后来通过推理模型训练得到更广泛应用。


alphaXiv+1

图 2.8-3 GRPO 组采样与相对优势计算

![GRPO 组采样与相对优势计算](images/group.png)

#### 统一优势估计仿真

#### RLOO 与 GRPO 优势估计对比

[同一组四条回答的 RLOO 与 GRPO 优势估计](images/lab.html#advantage)

同一 Prompt 下采样 4 条 Response，使用总体标准差作为本示例的计算口径。

| Response | Reward | RLOO   | GRPO   |
| -------- | ------ | ------ | ------ |
| 1        | 1.00   | 0.667  | 1.213  |
| 2        | 0.80   | 0.400  | 0.728  |
| 3        | 0.20   | -0.400 | -0.728 |
| 4        | 0.00   | -0.667 | -1.213 |

本小节需要得到一个重要结论：

**现代大模型 RL 的第一个重要演进，是将一部分价值估计计算从独立神经网络转移到多样本采样及统计估计。**

### 可验证强化学习与高效采样

**核心技术问题：当基础大模型能够自主生成大量轨迹时，如何获得有效的强化学习样本？**

这一小节将 RLVR、Reasoning RL 与采样效率串联起来。

#### 从 RLHF 到 RLVR

| 训练范式    | 奖励来源                    | 典型应用        |
| ------- | ----------------------- | ----------- |
| RLHF    | 人类偏好训练的 Reward Model    | 通用对齐        |
| RLAIF   | AI Judge 或 AI 反馈        | 自动化偏好对齐     |
| RLVR    | 可验证奖励或任务结果              | 数学、代码、结构化任务 |
| 混合奖励 RL | Verifier 与 Reward Model | 通用推理、多模态    |

需要明确，这些是不同的奖励来源或训练范式，并不与 PPO、GRPO、GSPO 等策略优化算法一一对应。

RLVR 特别值得讲解，因为它使得模型能够在没有逐 Token 标注的情况下，通过生成与验证形成新的训练数据。

图 2.8-4 R1-Zero 的 AIME 训练评估

![R1-Zero 的 AIME 训练评估](images/r1-aime.png)

#### Reasoning RL 与学习信号

结合 DeepSeek-R1 / R1-Zero 等具有代表性的工作，讲解：

- Base Model、Cold Start SFT 与 RL 的关系。
- Rule-based Reward 与模型奖励的区别。
- Outcome Reward 如何驱动长推理序列学习。
- 多个候选推理路径如何形成相对优势。
- 正确性与推理过程质量并不完全等价。

注意，这里不需要重新介绍 Reasoning Scaling 的全部内容，也不应该展开模型是否获得真正的新能力等尚存在争议的问题。

#### Dynamic Sampling

这是 DAPO 的重要组成部分，但应该在采样效率这一小节介绍，而不是等到讲解 DAPO 时才一次性列出四项改进。

对于二值奖励，假设每次独立采样的成功概率为 \\(p\\)，每组生成 \\(G\\) 个 Response，则组内存在不同奖励的概率为：

\\[ P\_{\rm informative} =1-p^G-(1-p)^G \\]

其中：

\\[ p^G=P(\text{全部正确}) \\]

\\[ (1-p)^G=P(\text{全部错误}) \\]

当组内全部正确或全部错误时，标准组相对优势为零，无法产生基于组内奖励差异的策略梯度信号。

#### GRPO 有效采样概率仿真

[单次成功率与组大小对有效奖励差异组比例的影响](images/lab.html#sample)

绿色：有奖励差异；灰色：全部错误；黄色：全部正确。假设组内独立同分布采样，未考虑真实生成轨迹之间的相关性。

这个公式及仿真可以直接把 Dynamic Sampling 的技术动机讲清楚。

增加 \\(G\\) 可以提高组内出现奖励差异的概率，但也会增加 Rollout 计算、KV Cache、奖励计算及生成延迟。

所以真正需要优化的不是单纯的采样数量，而是：

\\[ \text{有效学习信号} \big/ \text{Rollout 计算成本} \\]

**本小节结论：基础大模型 RL 的第二个重要演进，是从单纯追求采样规模，转向优化采样数据的学习价值。**

### 策略更新与优化粒度

**这是整篇 2.8 最重要的技术小节。**

我不建议按照 GRPO → DAPO → GSPO → CISPO 的方式逐篇论文孤立介绍，而应该建立一个统一的策略优化框架，分析每个算法到底修改了哪些数学组件。

可以将现代自回归大模型 RL 的一大类策略梯度更新抽象为：

\\[ \boxed{ \hat g(\theta)= \frac{1}{Z} \sum\_{i=1}^{G} \sum\_{t=1}^{T_i} w\_{i,t}\hat A\_{i,t} \nabla\_\theta \log\pi\_\theta(y\_{i,t}|s\_{i,t}) } \\]

其中：

| 组件                  | 作用              |
| ------------------- | --------------- |
| \\(\hat A\_{i,t}\\) | 优势估计            |
| \\(w\_{i,t}\\)      | 概率比、裁剪及梯度权重     |
| \\(Z\\)             | Loss 归约与归一化     |
| \\(T_i\\)           | 不同 Response 的长度 |
| \\(G\\)             | 每组采样数量          |

这是一种用于比较策略梯度估计器的抽象形式，并不是所有强化学习算法都具有完全相同的 Loss。

建议围绕五个维度对比现代算法：

图 2.8-5 大模型策略优化算法的五个设计维度

![大模型策略优化算法的五个设计维度](images/axes.png)

这样，即使未来出现新的 RL 算法，读者也能够利用这个框架判断它修改了哪一个基础组件。

首先分析原始 GRPO 的序列级 Loss 归约：

\\[ L\_{\rm GRPO}= \frac{1}{G} \sum\_{i=1}^{G} \frac{1}{T_i} \sum\_{t=1}^{T_i}\ell\_{i,t} \\]

这里每条 Response 获得相同的总体归约权重，但不同长度的 Token 权重不同。

Dr.GRPO 主要讨论两个问题：

- 奖励标准差归一化对不同问题的梯度权重产生影响。
- 每条 Response 的长度归一化可能引入与目标不一致的长度偏差。

因此引出取消组内奖励标准差归一化，以及采用固定归一化分母的设计。

这里需要特别注意：不能笼统说 Dr.GRPO 消除了所有长度偏差，它针对的是原始目标中识别出的特定归一化偏差。

DAPO 的四个技术组件需要完整介绍，但分别放在对应的数学问题下理解。

| DAPO 技术                          | 对应问题        |
| -------------------------------- | ----------- |
| Clip-Higher                      | 非对称裁剪与探索    |
| Dynamic Sampling                 | 有效采样组不足     |
| Token-level Policy Gradient Loss | Loss 归约权重   |
| Overlong Reward Shaping          | 超长截断带来的奖励问题 |

DAPO 的 Token-level Loss：

\\[ L\_{\rm DAPO}= \frac{1}{\sum_i T_i} \sum\_{i=1}^{G} \sum\_{t=1}^{T_i}\ell\_{i,t} \\]

利用长短序列对比，解释两类 Loss 的梯度权重差异。

#### GRPO 与 DAPO 的 Loss 归约对比

[逐序列平均和逐 Token 平均对长短回答的权重差异](images/lab.html#length)

| 单 Token 归约系数 | A        | B        |
| ------------ | -------- | -------- |
| GRPO         | 9.766e-4 | 1.221e-4 |
| DAPO         | 2.170e-4 | 2.170e-4 |

仅比较 Loss 归约系数，实际梯度贡献还取决于 Advantage、Probability Ratio、Mask 及各 Token 的参数梯度。

这个案例非常适合《大模型系统》，因为它能够将数学公式直接映射到长序列训练中的梯度计算与有效 Token 数量。

首先回顾 2.7 已经建立的概率比定义：

\\[ \rho\_{i,t}= \frac{\pi\_\theta(y\_{i,t}|s\_{i,t})} {\pi\_{\rm old}(y\_{i,t}|s\_{i,t})} \\]

完整序列概率比：

\\[ \rho_i=\prod\_{t=1}^{T_i}\rho\_{i,t} \\]

GSPO 采用长度归一化的序列概率比：

\\[ s_i(\theta)= \exp\left( \frac{1}{T_i} \sum\_{t=1}^{T_i}\log\rho\_{i,t} \right) \\]

对应的裁剪目标可以写成：

\\[ L\_{\rm GSPO}= \frac{1}{G}\sum_i \min \left[ s_i\hat A_i, \operatorname{clip}(s_i,1-\epsilon_l,1+\epsilon_h) \hat A_i \right] \\]

这里必须强调：

**GSPO 的长度归一化概率比是完整序列概率比的几何平均形式，而不是精确的完整序列重要性采样权重。**

需要重点比较：

- Token 级概率比和序列级概率比。
- Token 级裁剪和序列级裁剪。
- 序列级奖励与优化粒度的关系。
- 长序列和 MoE 场景中的更新稳定性。
- GSPO-Token 对细粒度优势分配的支持。

GSPO 是连接策略优化算法与 MoE 训练稳定性的重要技术，但不能将其描述为解决所有 MoE 强化学习问题的方法。

PPO 与 GRPO 对代理目标进行裁剪，在某些条件下，被裁剪的 Token 不再贡献对应的策略梯度。

CISPO 则直接对重要性权重进行裁剪，并停止该权重的梯度传播：

\\[ \tilde\rho\_{i,t} = \operatorname{clip} (\rho\_{i,t},1-\epsilon_l,1+\epsilon_h) \\]

其代表性目标可写为：

\\[ L\_{\rm CISPO} = \frac{1}{Z} \sum\_{i,t} \operatorname{sg}(\tilde\rho\_{i,t}) \hat A\_{i,t} \log\pi\_\theta(y\_{i,t}|s\_{i,t}) \\]

其中 \\(\operatorname{sg}\\) 表示 Stop Gradient。

CISPO 的核心不在于调整裁剪阈值，而在于改变裁剪作用的位置，使被限幅的重要性权重仍然能够参与对数概率梯度更新。

这一点与 PPO 风格的裁剪机制有本质区别。

SAPO 建议纳入正文，而不是只作为扩展阅读。

它代表另一条比较清晰的策略优化演进路线：不再使用硬裁剪边界，而是通过具有温度控制的平滑门控函数调整策略梯度。

Qwen 团队的 SAPO 工作还报告了在 Qwen3-VL 多模态模型中的应用，因此它也能够作为后续多模态 RL 小节的连接点。


arXiv

#### 策略更新机制对比

图 2.8-6 正负优势下的对数概率梯度系数，SAPO 按公式（8）并乘概率比计算。

[正负优势下的对数概率梯度系数，SAPO 按公式（8）并乘概率比计算](images/lab.html#gate)

本小节最后使用一张统一算法对比表收束全部内容。

| 算法      | 优势估计                | Ratio 粒度 | 更新机制            | 主要改进           |
| ------- | ------------------- | -------- | --------------- | -------------- |
| PPO     | GAE                 | Token    | Hard Clip       | 经典策略优化         |
| RLOO    | Leave-one-out       | 依实现      | PG / IS         | 无独立 Critic     |
| GRPO    | Group Relative      | Token    | Hard Clip       | 组相对优势          |
| Dr.GRPO | Group Mean          | Token    | Hard Clip       | 归一化偏差          |
| DAPO    | Group Relative      | Token    | Asymmetric Clip | 采样与 Token Loss |
| GSPO    | Group Relative      | Sequence | Sequence Clip   | 优化粒度           |
| CISPO   | 可采用 Group Advantage | Token    | IS Weight Clip  | 保留限幅后的梯度       |
| SAPO    | 可采用 Group Advantage | Token    | Soft Gate       | 平滑更新权重         |

2025 年以来的这些工作已经形成了较为清晰的算法演进路线；2026 年的 ScaleRL 等研究则进一步从计算规模和训练效率角度对不同策略优化配置进行研究。



### 训练推理一致性与 MoE RL

**核心技术问题：为什么理论上属于 On-policy 的强化学习，实际运行时却可能变成 Off-policy？**

这一小节是《大模型系统》最应该体现差异化的地方。

#### 强化学习中的实际策略分布

2.7 已经定义四种策略：

\\[ \pi\_\theta,\quad \pi\_{\rm old},\quad \mu,\quad \pi\_{\rm ref} \\]

2.8 不再重复定义，而是将其映射到实际训练系统。

图 2.8-7 Rollout 与 Training Engine 的策略分布差异

![Rollout 与 Training Engine 的策略分布差异](images/mismatch.png)

实际分布偏移需要区分三类来源：

| 偏移来源               | 原因                            |
| ------------------ | ----------------------------- |
| Numerical Mismatch | 不同精度、Kernel、计算顺序、并行方式         |
| Sampling Mismatch  | Temperature、Top-k、Top-p 等采样策略 |
| Policy Lag         | Rollout 与 Trainer 使用不同版本的模型权重 |

需要特别强调：即使模型权重完全相同，数值执行差异也可能导致实际行为策略与训练侧重新计算的概率不同。

2026 年关于 Training-Inference Mismatch 的研究进一步区分了数值误差与异步权重滞后，说明两者未必适合采用完全相同的修正方法。



#### Importance Sampling Correction

建议建立一个统一的双概率比认知。

\\[ \frac{\pi\_\theta(a|s)}{\mu(a|s)} = \underbrace{ \frac{\pi\_\theta(a|s)} {\pi\_{\rm old}(a|s)} }\_{\text{Policy Update Ratio}} \cdot \underbrace{ \frac{\pi\_{\rm old}(a|s)} {\mu(a|s)} }\_{\text{Rollout Correction Ratio}} \\]

这样就能够区分：

- 策略优化过程中产生的新旧策略差异。
- 实际生成引擎和训练侧旧策略之间的差异。

进而介绍典型修正方法：

- Truncated Importance Sampling（TIS）。
- Token-level / Sequence-level Correction。
- Importance Weight Masking。
- Effective Sample Size（ESS）。
- 基于 Policy Lag 的轨迹过滤及权重同步。

不需要在这里详细展开异步 RL 系统调度，只需要讲清楚其算法上的分布修正机制。

2026 年的 Prefix-Normalized Policy Optimization、COPC 等工作也值得纳入扩展 Reference，作为长轨迹概率修正与异步采样研究的补充，但暂不建议升级为全文Backbone算法。



#### MoE RL 与专家路由一致性

MoE 强化学习必须单独讲清楚。

同一个 Token 在 Rollout Engine 与 Training Engine 中，可能因为数值误差或策略更新发生专家路由变化。

图 2.8-8 MoE 强化学习中的专家路由差异

![MoE 强化学习中的专家路由差异](images/route.png)

这里重点介绍：

- Router Shift / Router Drift。
- Rollout 与 Trainer 的专家选择不一致。
- Routing Replay：保存并重放专家路由。
- R2 / R3 等代表性实现。
- Router Gradient、Expert Load 与策略优化之间的关系。
- Routing Replay 的额外存储成本及潜在约束。

需要区分两种不同的现象：同一模型权重下的执行不一致，以及参数更新后模型路由本身发生的变化。后者不一定是错误，因为路由也可能需要随学习而改变。

2026 年 ACL 关于 MoE RL 的研究已经专门讨论了 Router Shift 与 Off-policy Mismatch 之间的关系。



#### Routing Replay 的系统成本

结合 LLMSys-500B-A40 MoE，建立一个简化的路由记录模型。

设：

- \\(N\\)：需要记录路由的 Token 数量。
- \\(L\_{\rm MoE}\\)：MoE 层数。
- \\(k\\)：每个 Token 激活专家数。
- \\(b_e\\)：每个专家索引的存储字节数。

则路由索引存储量近似为：

\\[ M\_{\rm route} = N L\_{\rm MoE} k b_e \\]

该公式只计算专家索引，不包括 Routing Weight、Mask、元数据以及传输缓冲区。

这个案例能够把算法与训练系统真正连接起来，而不需要在本节展开 Expert Parallelism 和 All-to-All 的全部实现细节。

### 多模态大模型 RL

**核心技术问题：当输入和输出从文本扩展到图像、视频、音频和连续动作时，哪些强化学习组件需要改变？**

我认为应该独立设置这一小节，而不是在 GRPO 之后简单补充几个多模态模型案例。

但是也不需要人为创造一套完全独立的多模态 RL 数学体系。

#### 多模态条件策略

以视觉 LLM 为例：

\\[ \pi\_\theta(y|x\_{\rm text},x\_{\rm image}, x\_{\rm video},x\_{\rm audio}) \\]

如果输出仍然是自回归 Token，则前面讨论的 PPO、GRPO、GSPO、CISPO 等策略优化机制原则上仍可适用。

真正发生变化的是观测、奖励、动作及训练计算路径。

| 任务                        | 输出形式            | 代表性奖励             |
| ------------------------- | --------------- | ----------------- |
| Visual Question Answering | 文本 Token        | 答案正确性             |
| Visual Grounding          | 坐标、Bounding Box | IoU、定位误差          |
| Video Reasoning           | 文本、时间区间         | 时序理解、Temporal IoU |
| Audio Reasoning           | 文本、音频 Token     | 正确性、音频质量          |
| Omni-modal Generation     | 多模态输出           | 跨模态一致性            |

#### 多模态强化学习的计算路径

图 2.8-9 多模态 GRPO 的奖励设计

![多模态 GRPO 的奖励设计](images/visual-reward.png)

重点讲解：

- Encoder 冻结与联合训练。
- 多模态条件特征的重复计算与复用。
- 多模态输入 Token 不参与动作 Loss，但影响前向和反向计算。
- 不同模态的奖励尺度与多目标组合。
- 生成 Token、视觉特征及多模态 Reward Model 的计算成本。

2026 年多模态推理研究也进一步关注模型是否真正利用视觉信息进行推理，而不是仅通过语言先验获得正确答案。


arXiv

#### 推荐模型案例

| 模型或研究方向             | 写作切入点          |
| ------------------- | -------------- |
| Qwen3-VL            | SAPO 与视觉语言策略优化 |
| Visual Reasoning RL | 图像理解和推理奖励      |
| Grounding RL        | 可验证的空间定位奖励     |
| Video RL            | 时序定位与视频理解奖励    |
| Omni-model RL       | 多种输入和输出模态的统一策略 |

建议使用两个完整案例即可：一个视觉推理，一个视频时序或视觉定位。

不需要罗列大量 VLM 的 benchmark 成绩，也不需要重复介绍第二章多模态模型架构。

### Diffusion 与 Flow Matching RL

**核心技术问题：当基础模型不再通过离散 Token 概率生成结果时，如何利用强化学习优化其生成过程？**

这是我认为需要重点增加的内容。

如果《大模型系统》只讲 GRPO、DAPO、GSPO 等 LLM 强化学习算法，实际上还不能完整覆盖基础大模型领域。

Diffusion RL 在近几年已经形成两条比较清晰的技术路线。

图 2.8-10 Diffusion RL 的两条主要技术路线

![Diffusion RL 的两条主要技术路线](images/method1-crop.png)

#### DDPO：将去噪过程转换为强化学习轨迹

承接 2.7 的随机去噪决策建模，定义：

\\[ \tau=(z_T,z\_{T-1},\ldots,z_0) \\]

\\[ p\_\theta(\tau|c)= p(z_T) \prod\_{t=1}^{T} p\_\theta(z\_{t-1}|z_t,t,c) \\]

最终生成样本获得奖励：

\\[ J(\theta)= \mathbb E\_{\tau\sim p\_\theta} [R(z_0,c)] \\]

对于具有可计算转移概率的随机去噪过程，可以构建策略梯度：

\\[ \nabla\_\theta J= \mathbb E\_\tau \left[ R(z_0,c) \sum_t \nabla\_\theta \log p\_\theta(z\_{t-1}|z_t,t,c) \right] \\]

需要讲清楚 DDPO 如何利用去噪过程的转移概率完成类似于 PPO 的优化。

DPOK 则作为带 KL 正则化的相关技术路线介绍。

#### Flow-GRPO

Flow Matching 模型通常通过 ODE 等方式实现生成，因此需要处理确定性采样与概率策略之间的关系。

这一节介绍：

- Flow Matching 的生成过程。
- ODE 与 SDE 采样的区别。
- 如何构造具有可计算转移概率的随机采样过程。
- 同一条件生成多个图像并进行 Group Advantage Estimation。
- 如何构建去噪步骤级的策略优化目标。

Flow-GRPO 是将在线强化学习扩展到 Flow Matching 模型的代表性工作。


arXiv

图 2.8-11 自回归模型与 Diffusion 模型的策略优化对应关系

![自回归模型与 Diffusion 模型的策略优化对应关系](images/paths.png)

#### DiffusionNFT 与 Advantage Weighted Matching

这里建议加入两个相对较新的技术方向，因为它们不是简单地在 Flow-GRPO 基础上修改 Clipping。

而是试图改变整个强化学习训练目标与生成轨迹的使用方式。

| 技术路线         | 核心优化对象                                   | 主要特点            |
| ------------ | ---------------------------------------- | --------------- |
| DDPO         | 反向去噪轨迹概率                                 | 直接策略梯度优化        |
| Flow-GRPO    | 随机 Flow 生成轨迹                             | 组相对优势与策略更新      |
| DiffusionNFT | Forward Process Matching                 | 奖励驱动的正负生成样本学习   |
| AWM          | Advantage Weighted Score / Flow Matching | 将优势估计融入生成模型训练目标 |

DiffusionNFT 尝试摆脱反向采样轨迹的显式似然计算；Advantage Weighted Matching 则试图将强化学习目标与生成模型本身的 Score / Flow Matching 训练目标统一。



2026 年还出现了从统一路径空间（Path Space）视角理解这些方法的研究，尝试建立 Flow-GRPO、AWM 和 DiffusionNFT 之间的数学联系。


arXiv

因此，我建议将这一小节的演进主线写成：

**反向去噪轨迹优化 → 组相对策略优化 → 奖励驱动的前向匹配优化。**

这比单独介绍 DDPO、Flow-GRPO 更有长期知识价值。

#### Diffusion RL 的计算与存储

设每个条件生成 \\(G\\) 个样本，每次生成需要 \\(S\\) 次模型求值，Batch 中包含 \\(B\\) 个条件。

那么：

\\[ N\_{\rm forward}=BGS \\]

如果需要存储每一步去噪 Latent：

\\[ M\_{\rm trajectory} \approx BG(S+1)D_zb_z \\]

其中 \\(D_z\\) 是 Latent 元素数量，\\(b_z\\) 是每个元素的字节数。

这能够直接体现两类模型强化学习的系统差异。

| 对比维度   | Autoregressive LLM  | Diffusion / Flow        |
| ------ | ------------------- | ----------------------- |
| 采样轨迹长度 | 生成 Token 数          | 去噪步骤数                   |
| 动作概率   | 离散概率                | 连续转移概率密度                |
| 主要轨迹数据 | Token、LogProb       | Latent、时间步、LogProb      |
| 生成缓存   | KV Cache            | Latent 与条件特征            |
| 额外计算   | Token Decode        | 多步模型求值                  |
| 优化机制   | Token / Sequence PG | Denoising PG / Matching |

不需要为 Diffusion 新增全书统一的参数规模模型，但需要通过一个实际 Latent Shape 和去噪 Step 的仿真案例讲清楚计算差异。

## 统一贯穿模型与数学案例

我建议 2.8 采用三个不同层次的贯穿案例，而不是为每一个算法重新创建一套示例。

### 案例 A：同一组 Response 的算法演进

承接 2.7 已经建立的五步生成轨迹，将单条 Response 扩展到同一 Prompt 下的四条 Response。

| Response | 奖励  | 长度    | 示例特征 |
| -------- | --- | ----- | ---- |
| A        | 1.0 | 512   | 简短正确 |
| B        | 0.8 | 1,024 | 基本正确 |
| C        | 0.2 | 2,048 | 部分正确 |
| D        | 0.0 | 4,096 | 冗长错误 |

使用同一组数据依次计算：

| 算法      | 需要计算的内容                |
| ------- | ---------------------- |
| RLOO    | Leave-one-out Baseline |
| GRPO    | Group Advantage        |
| Dr.GRPO | 归一化变化                  |
| DAPO    | 有效 Token 权重            |
| GSPO    | Sequence Ratio         |
| CISPO   | Clipped IS Weight      |
| SAPO    | Soft Gradient Weight   |

正式仿真中还需要增加每个 Token 的 Old / New / Behavior Log Probability，并固定相同的 Mask 和 Reward 数据，保证不同算法之间具有可比性。

这一部分最好编写一个统一的 Python 仿真脚本，而不是分别提供七份不相关的实现。

### 案例 B：50B Dense 与 500B-A40 MoE

2.7 已经计算过基础模型权重与训练状态，2.8 不需要重新推导，而是直接进行算法之间的资源开销比较。

假设：

- Actor 与 Critic 同参数规模，均进行全参数训练。
- 每参数训练状态占用 16 Bytes。
- 冻结模型使用 BF16 权重。
- Reference Model 保留。
- 暂不计 Reward Model、独立 Rollout 副本及 Activation。

### Critic-free RL 的模型状态节省

[500B-A40 MoE 示例中 PPO 与 GRPO 的全局逻辑模型状态](images/lab.html#state)

全局逻辑模型状态，非单卡显存。GRPO 移除独立 Critic 不代表整体训练成本同比例下降，因为它可能需要更多 Rollout。

除了显存，还需要计算以下指标。

| 系统指标                            | 计算目的       |
| ------------------------------- | ---------- |
| Rollout Token 数量                | 采样开销       |
| 有效奖励差异组比例                       | 采样有效性      |
| Actor Training Token 数量         | 策略更新开销     |
| Critic Forward / Backward FLOPs | 价值估计成本     |
| Reference Forward FLOPs         | KL 等约束成本   |
| Routing Replay Bytes            | MoE 额外数据开销 |
| 有效学习 Token / GPU-hour           | 算法与系统联合效率  |

特别是 PPO 与 GRPO 的对比，需要同时考虑 Critic 的节省和额外 Rollout 的增加，不能单纯按照模型数量判断哪个算法更便宜。

### 案例 C：多模态与 Diffusion 生成

多模态以视觉定位或视频时序推理任务为例，Diffusion 以文本生成图像任务为例。

统一追踪：

输入条件 → 多候选生成 → Verifier / Reward → Advantage → Policy Update。

重点体现不同模型之间强化学习计算路径的异同，而不是对不同模态的模型能力进行横向排名。

## REFERENCE 资料与阅读定位

- **原始论文** [Back to Basics: Revisiting REINFORCE](<https://arxiv.org/abs/2402.14740>) — 原文对应：优势估计；RLOO。

- **原始论文** [Shao 等，DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models（2024）](<https://arxiv.org/html/2402.03300#S4.SS1>) — §4.1.1–4.1.4 比较 PPO 和 GRPO、组内相对优势、结果/过程奖励及迭代训练。

- **原始论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 原文对应：RLVR；可验证奖励与推理训练。

- **原始论文** [Yu 等，DAPO: An Open-Source LLM Reinforcement Learning System at Scale（2025）](<https://arxiv.org/html/2503.14476>) — §3.1–3.4 和 §4.2。查 Dynamic Sampling、Clip-Higher、Token-Level Policy Gradient Loss 和过长样本处理，分开核对采样、裁剪与归约。

- **原始论文** [Understanding R1-Zero-Like Training](<https://arxiv.org/abs/2503.20783>) — 原文对应：目标偏差；Dr.GRPO。

- **原始论文** [Group Sequence Policy Optimization](<https://arxiv.org/abs/2507.18071>) — 原文对应：优化粒度；GSPO、GSPO-Token。

- **原始论文** [MiniMax-M1](<https://arxiv.org/abs/2506.13585>) — 原文对应：梯度权重；CISPO。

- **原始论文** [Soft Adaptive Policy Optimization](<https://arxiv.org/abs/2511.20347>) — 原文对应：软裁剪；SAPO。

- **原始论文** [The Art of Scaling RL Compute](<https://arxiv.org/abs/2510.13786>) — 原文对应：RL Scaling；ScaleRL。

- **原始论文** [Diagnosing Training Inference Mismatch](<https://arxiv.org/abs/2605.14220>) — 原文对应：训练推理一致性；数值执行差异。

- **原始论文** [On the Origin and Evolution of Training-Inference Mismatch](<https://arxiv.org/abs/2610.40945>) — 原文对应：分布修正；Numerical Gap、Policy Lag。

- **原始论文** [Towards Stable and Effective RL for MoE](<https://aclanthology.org/2026.acl-long.1165/>) — 原文对应：MoE RL；Router Shift。

- **原始论文** [Disentangling Perception and Reasoning in Multimodal LLMs via Reward Design](<https://arxiv.org/abs/2601.00215>) — 原文对应：多模态 RL；视觉推理与奖励。

- **原始论文** [Training Diffusion Models with Reinforcement Learning](<https://arxiv.org/abs/2305.13301>) — 原文对应：Diffusion RL；DDPO。

- **原始论文** [DPOK](<https://arxiv.org/abs/2305.16381>) — 原文对应：Diffusion RL；KL-regularized Diffusion RL。

- **原始论文** [Flow-GRPO: Training Flow Matching Models via Online RL（2025）](<https://arxiv.org/html/2505.05470>) — GRPO on Flow Matching 下的「From ODE to SDE」。定位从 ODE 到 SDE 的随机化、组优势及去噪步骤，比较连续生成轨迹与语言 token 轨迹的记账单位。

- **原始论文** [DiffusionNFT](<https://arxiv.org/abs/2509.16117>) — 原文对应：Forward Matching；Forward Process。

- **原始论文** [Advantage Weighted Matching](<https://arxiv.org/abs/2509.25050>) — 原文对应：Forward Matching；统一预训练与 RL 目标。

- **原始论文** [Designing RL for Diffusion Models](<https://arxiv.org/abs/2608.14430>) — 原文对应：统一数学视角；Path-space View。

- **开源项目** [verl](<https://github.com/verl-project/verl>) — 原文对应：大模型 RL 算法实现与训练流程。

- **官方文档** [Hugging Face TRL](<https://huggingface.co/docs/trl/>) — 原文对应：GRPO、策略 Loss、IS Correction。

- **官方文档** [NVIDIA NeMo RL](<https://docs.nvidia.com/nemo/rl/>) — 原文对应：大规模 RL 执行流程。

- **开源项目** [OpenRLHF](<https://github.com/OpenRLHF/OpenRLHF>) — 原文对应：PPO 与 REINFORCE 类算法。

- **开源项目** [verl-omni](<https://github.com/verl-project/verl-omni>) — 原文对应：多模态和 Flow-GRPO 实现。




- **同一资料的原文链接** [DeepSeekMath](<https://arxiv.org/abs/2402.03300>) — 原文对应：优势估计；GRPO 原始定义。

- **同一资料的原文链接** [DAPO](<https://arxiv.org/abs/2503.14476>) — 原文对应：采样与归约；四个核心技术组件。

- **同一资料的原文链接** [Flow-GRPO](<https://arxiv.org/abs/2505.05470>) — 原文对应：Flow RL；Flow Matching 策略梯度。

- **编写说明** [选材与写作说明](#目录大纲) — 建议以原始论文为主，训练框架文档为辅，按照数学组件组织，而不是单纯按照论文发表时间排序。 工程实现建议参考以下项目。


## 实现与复算

[DeepSeekMath 图 4](images/GRPO.svg) 放在基线对照与 GRPO 公式之间，保留论文图例。图中黄色为训练模块，蓝色为冻结模块。原图版权归原作者。

[路由记录](images/lab.html#route) 与 [去噪端点](images/lab.html#flow) 分别对应案例 B、C。使用 [统一复算脚本](images/replay.py) 的 --csv 选项导出七列上升系数。各列的分母和裁剪设置见正文逐位置复算表。执行侧 R2、R3 对照 [verl 文档](https://verl.readthedocs.io/en/latest/advance/deepseek_v4_integration.html)。

## 实验原图与实现定位

表中许可按对应版本的 arXiv 摘要页登记。非独占分发许可仅授权 arXiv 分发，未取得第三方图片的另行再授权。图片在正文中用于分析论文实验，版权归原作者。ScaleRL 与 VeXact 的分图在同名 draw.io 文件中保留原件，按原顺序并排并附分图标签。

|正文图与原图号|版本与许可来源|原始文件|许可记录|
|---|---|---|---|
|[DeepSeekMath 图 4](images/GRPO.svg)|[2402.03300v3](https://arxiv.org/abs/2402.03300v3)|[GRPO.svg](https://arxiv.org/html/2402.03300v3/GRPO.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[DeepSeek-R1 图 2](images/r1-aime.png)|[2501.12948v1](https://arxiv.org/abs/2501.12948v1)|[plot_aime_with_maj.png](https://arxiv.org/html/2501.12948v1/figures/plot_aime_with_maj.png)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[DAPO 图 6](images/dapo-sampling.svg)|[2503.14476v1](https://arxiv.org/abs/2503.14476v1)|[4.1.1.svg](https://arxiv.org/html/2503.14476v1/4.1.1.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[ScaleRL 图 6(a)](images/selection.png)|[2510.13786v1](https://arxiv.org/abs/2510.13786v1)|[0var_filtering.png](https://arxiv.org/html/2510.13786v1/paper_figs/0var_filtering.png)|[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)|
|[ScaleRL 图 6(b)](images/selection.png)|[2510.13786v1](https://arxiv.org/abs/2510.13786v1)|[noposresample.png](https://arxiv.org/html/2510.13786v1/paper_figs/noposresample.png)|[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)|
|[Dr.GRPO 图 5](images/dr-grpo.svg)|[2503.20783v2](https://arxiv.org/abs/2503.20783v2)|[exp1_algo_score_and_length_last.svg](https://arxiv.org/html/2503.20783v2/exp1_algo_score_and_length_last.svg)|[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)|
|[GSPO 图 2](images/clipping.svg)|[2507.18071v2](https://arxiv.org/abs/2507.18071v2)|[clipping.svg](https://arxiv.org/html/2507.18071v2/clipping.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[MiniMax-M1 图 2](images/minimax.svg)|[2506.13585v1](https://arxiv.org/abs/2506.13585v1)|[acc_compare_cropped.svg](https://arxiv.org/html/2506.13585v1/acc_compare_cropped.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[SAPO 图 1](images/sapo.svg)|[2511.20347v1](https://arxiv.org/abs/2511.20347v1)|[sapo.svg](https://arxiv.org/html/2511.20347v1/sapo.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[ScaleRL 图 5(a)](images/loss_type.png)|[2510.13786v1](https://arxiv.org/abs/2510.13786v1)|[loss_type.png](https://arxiv.org/html/2510.13786v1/paper_figs/loss_type.png)|[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)|
|[VeXact 图 1(a)](images/vexact.png)|[2605.14220v1](https://arxiv.org/abs/2605.14220v1)|[rollout_probs_diff_max.svg](https://arxiv.org/html/2605.14220v1/rollout_probs_diff_max.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[VeXact 图 1(b)](images/vexact.png)|[2605.14220v1](https://arxiv.org/abs/2605.14220v1)|[rollout_probs_diff_mean.svg](https://arxiv.org/html/2605.14220v1/rollout_probs_diff_mean.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[GSPO 图 3](images/routing_replay.svg)|[2507.18071v2](https://arxiv.org/abs/2507.18071v2)|[routing_replay.svg](https://arxiv.org/html/2507.18071v2/routing_replay.svg)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[Sharif 等图 1](images/visual-reward.png)|[2601.00215v3](https://arxiv.org/abs/2601.00215v3)|[main.png](https://arxiv.org/html/2601.00215v3/main.png)|[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)|
|[Time-R1 项目总图](images/time-r1.png)|[官方页面](https://xuboshen.github.io/Time-R1/)|[TimeR1v2.png](https://xuboshen.github.io/Time-R1/static/images/TimeR1v2.png)|项目页未见该图单独授权|
|[DiffusionNFT 图 2](images/method1-crop.png)|[2509.16117v1](https://arxiv.org/abs/2509.16117v1)|[method1-crop.png](https://arxiv.org/html/2509.16117v1/method1-crop.png)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[Flow-GRPO 图 2](images/flow-grpo.png)|[2505.05470v1](https://arxiv.org/abs/2505.05470v1)|[method.png](https://arxiv.org/html/2505.05470v1/method.png)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|
|[AWM 图 1](images/awm.png)|[2509.25050v2](https://arxiv.org/abs/2509.25050v2)|[teaser_v4.png](https://arxiv.org/html/2509.25050v2/teaser_v4.png)|[arXiv 非独占分发](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)|

- DAPO 的[配方](https://github.com/verl-project/verl-recipe/blob/main/dapo/README.md)与[启动脚本](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.7_32b.sh)分别解释方法与覆盖值。按 filter_groups、loss_agg_mode、clip_ratio_low/high、overlong_buffer 跟踪四项改动。
- [Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html) 对照加权与拒绝采样。VeXact 表 1 的 8B 单句回放和图 1 的 1.7B 批量统计使用不同模型。
- [Time-R1](https://xuboshen.github.io/Time-R1/#overall-contributions-and-illustration) 先读取菜板的时间边界，再看模板和时间戳奖励。Flow-GRPO 图 5(a) 的步数消融关闭 KL。AWM v2 图 1(a) 的 16.54 倍按表 1 及实验段落的 GenEval 0.95 口径。
