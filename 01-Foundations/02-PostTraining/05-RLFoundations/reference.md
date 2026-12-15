<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.5 大模型强化学习与训练稳定性

## 强化学习与决策建模

抽到 `4` 后，等号在哪个前缀上生成？把示范的 `2+3` 与实际访问的 `2+4` 对照，再沿动作和状态反馈两条箭头展开五步轨迹。题目始终属于状态，奖励检查题意和算式，第五步提交即终止。见 Sutton 与 Barto 第 3 章。

![固定示范与重新采样](images/loops.png) [可编辑图源](images/loops.drawio)

![状态、动作与奖励](images/agent-env.png)

- **官方教程** [OpenAI，Part 1: Key Concepts in RL（Spinning Up）](<https://spinningup.openai.com/en/latest/spinningup/rl_intro.html>) — 核对状态、动作、轨迹与回报的定义。

- **教材** [Sutton、Barto，Reinforcement Learning: An Introduction（第 2 版，2018）](<https://incompleteideas.net/book/the-book-2nd.html>) — 对照价值函数、时序差分学习和策略梯度的定义。

## 策略梯度与信用分配

第一步为什么有梯度？由条件概率连乘得到 0.0096，取对数后求导，固定评分器再对期望求导。先用总分说明 REINFORCE，再消掉过去奖励。手算 $G_1=0.99^4$，图中取 $\gamma=1$，比较加入过程奖励前后第三步的回报。见 Spinning Up 的 reward-to-go 推导。

![终局奖励与过程奖励](images/returns.png) [可编辑图源](images/returns.drawio)

- **原始论文** [Ronald J. Williams，Simple statistical gradient-following algorithms for connectionist reinforcement learning（Machine Learning 8，1992，229–256）](<https://doi.org/10.1007/BF00992696>) — 说明回报加权的采样梯度。

- **官方教程** [OpenAI，Part 3: Intro to Policy Optimization（Spinning Up）](<https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html>) — 「Deriving the Simplest Policy Gradient」「Reward-to-Go Policy Gradient」及 baseline 部分。按轨迹概率分解、Reward-to-Go 和 baseline 推导策略梯度，并对照页内代码的样本权重。

- **原始论文** [Richard S. Sutton 等，Policy Gradient Methods for Reinforcement Learning with Function Approximation（NeurIPS 1999）](<https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html>) — 检查价值基线与策略梯度的关系。

## 价值函数、优势与 GAE

为什么正回报也可能对应负优势？对三个等概率分支求均值得 0.6，再对动作概率求和证明状态基线项期望为零。GAE 论文第 3 节给出多步残差展开。用 $0.143+0.9405\times0.30$ 检查等号，再把 $\lambda$ 调到 0 和 1 核对两个端点。

![同一前缀的三种动作](images/advantage.png) [可编辑图源](images/advantage.drawio)

- **原始论文** [John Schulman 等，High-Dimensional Continuous Control Using Generalized Advantage Estimation（ICLR 2016，arXiv:1506.02438）](<https://arxiv.org/pdf/1506.02438#page=2>) — §3「Advantage Function Estimation」从 TD 残差推导 GAE，核对折扣因子、衰减系数和偏差–方差取舍。

![从右向左递推五步优势](images/gae-five.svg)

[可编辑 SVG](images/gae-five.svg) 与[交互实验](images/gae.html)共用[五步数据和计算口径](images/rl.js)。静态图逐列列出 TD 残差、折扣后的后续贡献和两者之和。

## 采样分布与策略约束

第三步的 0.20 来自哪里？先区分实际采样器和旧策略，二者一致时才直接用 0.25 除以 0.20 解释采样变化。把 100 个 1.01 连乘，区分逐步代理目标和整条轨迹换分布。TRPO 第 3 节讨论相邻策略，RLHF 的冻结参考跨轮保留。

![四份概率的用途](images/policies.png) [可编辑图源](images/policies.drawio)

- **原始论文** [John Schulman 等，Trust Region Policy Optimization（ICML 2015，arXiv:1502.05477）](<https://arxiv.org/abs/1502.05477>) — 核对信赖域对策略更新的限制。

- **官方技术资料** [OpenAI，Trust Region Policy Optimization](<https://spinningup.openai.com/en/latest/algorithms/trpo.html>) — 检查 KL 约束、共轭梯度与线搜索的实现步骤。

- **在线教材** [Nathan Lambert，RLHF Book: Reinforcement Learning from Human Feedback and LLM Post-Training](<https://rlhfbook.com/>) — 区分偏好奖励与参考策略约束。

## PPO 与强化学习计算流程

平台为什么换边？对照 [PPO 第 3 页式（7）与图 1](https://arxiv.org/pdf/1707.06347#page=3) 和[分段导数图](images/ppo-slope.svg)，复算正优势第三步的 0.65322 与负优势末步的 −0.56。再读第 5 节算法 1，区分批内重算和下一轮采样。第一枚回答取提示末位 logits，价值同样对齐动作前状态。

![Schulman 等图 1，原图裁出正负优势两幅子图](images/ppo-fig1.png)

![新权重回到采样端](images/ppo-cycle.png) [可编辑图源](images/ppo-cycle.drawio)

![更新与冻结的模型](images/rlhf-roles.png) [可编辑图源](images/rlhf-roles.drawio)

- **原始论文** [John Schulman 等，Proximal Policy Optimization Algorithms（2017，arXiv:1707.06347）](<https://arxiv.org/pdf/1707.06347#page=3>) — §3 的裁剪代理目标、§5 的算法流程；分辨采样旧策略、概率比和多轮优化。

- **原始论文** [Long Ouyang 等，Training language models to follow instructions with human feedback（NeurIPS 2022，arXiv:2203.02155）](<https://arxiv.org/abs/2203.02155>) — 追踪 SFT、奖励模型和 PPO 的衔接。

- **官方教程** [OpenAI，Proximal Policy Optimization（Spinning Up）](<https://spinningup.openai.com/en/latest/algorithms/ppo.html>) — 对照裁剪实现与 KL 提前停止条件。

- **官方文档** [NVIDIA，An In-Depth Walkthrough of PPO in NeMo RL（NeMo RL nightly）](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 核对采样、优势估计与更新的张量流向。

## 从 PPO 到 GRPO

去掉价值模型后，基线来自哪里？对照 [DeepSeekMath 第 13 页图 4 和式（3）](https://arxiv.org/pdf/2402.03300#page=13)。结果监督下，四答均值 0.5、总体方差 0.17，A 的优势约 1.213，广播到 512 个有效动作。用[四答实验](images/lab.html?adv)检查同奖时的退化。

![Shao 等图 4，沿两行追踪优势来源](images/deepseekmath-fig4.png)

- **原始论文** [Zhihong Shao 等，DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models（2024，arXiv:2402.03300）](<https://arxiv.org/html/2402.03300#S4.SS1>) — §4.1.1–4.1.4 比较 PPO 和 GRPO、组内相对优势、结果/过程奖励及迭代训练。

## 更新规则与训练预算

同一条回答内 1.25 与 0.75 交替时，先看逐位置裁剪，再看几何均值 0.968。用[复算程序](images/replay.py)核对归约分母。比较模型预算时分开统计生成、验证与训练。

- **原始论文** [Zichen Liu 等，Understanding R1-Zero-Like Training: A Critical Perspective（2025，arXiv:2503.20783）](<https://arxiv.org/abs/2503.20783>) — 分析长度与题目难度引入的偏差。

- **原始论文** [Qiying Yu 等，DAPO: An Open-Source LLM Reinforcement Learning System at Scale（2025，arXiv:2503.14476）](<https://arxiv.org/abs/2503.14476>) — §3.1–3.4 和 §4.2。查 Dynamic Sampling、Clip-Higher、Token-Level Policy Gradient Loss 和过长样本处理，分开核对采样、裁剪与归约。

- **原始论文** [Chujie Zheng 等，Group Sequence Policy Optimization（2025，arXiv:2507.18071）](<https://arxiv.org/abs/2507.18071>) — 从词元概率比推导序列级权重。

- **原始论文** [Ziniu Li 等，ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models（2023，arXiv:2310.10505）](<https://arxiv.org/abs/2310.10505>) — 核对贪心回答如何构成基线。

- **原始论文** [Arash Ahmadian 等，Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs（2024，arXiv:2402.14740）](<https://arxiv.org/abs/2402.14740>) — 比较无价值网络的策略梯度估计。

- **原始论文** [MiniMax 等，MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention（2025，arXiv:2506.13585）](<https://arxiv.org/abs/2506.13585>) — 追踪长序列训练的计算开销。

- **原始论文** [Chang Gao 等，Soft Adaptive Policy Optimization（2025，arXiv:2511.20347）](<https://arxiv.org/abs/2511.20347>) — 比较平滑门控与硬裁剪的梯度。

- **原始论文** [Devvrit Khatri 等，The Art of Scaling Reinforcement Learning Compute for LLMs（2025，arXiv:2510.13786）](<https://arxiv.org/abs/2510.13786>) — 核对训练算力和验证回报的统计口径。

- **模型规范** [LLMSys，LLMSys 参考模型与计算规范（V1.2）](<../../../model-spec.md>) — 复核生成量估算所用的模型配置。

- **原始论文** [Tan 等，Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study in Mathematical Reasoning（ACL 2026）](<https://aclanthology.org/2026.acl-long.1444/>) — 区分跨模型规模预测和单次训练的早期预测。

- **原始论文** [Cheng 等，IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL（ICML 2026）](<https://proceedings.mlr.press/v306/cheng26n.html>) — 固定采样预算后比较题量、每题候选数和迭代次数。

## 训练诊断

平均正确率 50% 为什么可能只留下 14.85% 的有效组？分难度计算全对和全错概率。DAPO 表 1 最后一步为 42% 到 50%。GSPO 图 3 比较路由重放条件，另按层数和动态专家数核对 192 MiB。

- **原始论文** [Cui 等，The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models（2025，arXiv:2505.22617）](<https://arxiv.org/abs/2505.22617>) — 检查词元概率变化对策略熵的影响。

- **原始论文** [Ma 等，Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers（ICML 2026，PMLR 306，85320–85343）](<https://proceedings.mlr.press/v306/ma26aw.html>) — 检查专家路由对齐如何改变训练稳定性。

## 多模态与扩散

哪些状态需要重新评分？视觉前缀是条件，坐标是动作。Flow-GRPO 图 2 用于定位随机转移，表 2 用于核对 GenEval、DeQA 和 ImageReward。20 次转移需要 21 个潜变量状态，完整轨迹和终点分别占 336 MiB 和 16 MiB。

- **原始论文** [Omar Sharif 等，Disentangling Perception and Reasoning in Multimodal LLMs via Reward Design（2026，arXiv:2601.00215）](<https://arxiv.org/abs/2601.00215>) — 区分感知错误与推理错误对应的奖励。

- **原始论文** [Jie Liu 等，Flow-GRPO: Training Flow Matching Models via Online RL（NeurIPS 2025，arXiv:2505.05470）](<https://arxiv.org/abs/2505.05470>) — GRPO on Flow Matching 下的「From ODE to SDE」。定位从 ODE 到 SDE 的随机化、组优势及去噪步骤，比较连续生成轨迹与语言 token 轨迹的记账单位。

- **原始论文** [Kevin Black 等，Training Diffusion Models with Reinforcement Learning（ICLR 2024，arXiv:2305.13301）](<https://arxiv.org/abs/2305.13301>) — 将去噪步骤映射为决策过程。

## 配图与复算

[PPO 进阶推导](advanced.qmd)保留五步 GAE、策略梯度及内存和算力估计。[策略更新与去噪推导](advanced-algorithms.qmd)配合[复算程序](images/replay.py)使用。[概率差与路由重放](advanced-diagnostics.qmd)单独核算重放成本。

[裁剪梯度](images/ppo-slope.svg)按本节两条优势的分段导数绘制。[Flow-GRPO 三类读数](images/flow-check.svg)按[图 1](https://arxiv.org/html/2505.05470#S0.F1)的三类指标和[表 2](https://arxiv.org/html/2505.05470#S5.T2)组合生成实验的 GenEval、DeQA 与 ImageReward 读数独立绘制。Cui 等[图 1](https://arxiv.org/abs/2505.22617)与 Liu 等[图 5](https://arxiv.org/html/2503.20783v2#S3.F5)沿用原稳定性章节的熵与长度对照。ScaleRL 与 DAPO 曲线的原图记录见[预算与训练配方](../01-PostTrainingFlow/reference.md)。

### 配图来源

[智能体与环境](images/agent-env.png) 取自 OpenAI [Part 1: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) 的 [交互原图](https://spinningup.openai.com/en/latest/_images/rl_diagram_transparent_bg.png)，© 2018 OpenAI，[MIT 许可](images/spinningup-LICENSE.txt)，保留原图。其余机制图按本节所附图例重绘，裁剪实验对应 Schulman 等人 PPO 论文图 1。

- [ScaleRL 的 AIME-24 曲线](images/100k_aime24.png) 为 Devvrit Khatri 等 [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786v1) 图 1 右侧的[独立分图文件](https://arxiv.org/html/2510.13786v1/paper_figs/100k_aime24.png)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原样使用，保留双对数刻度与模型图例。
