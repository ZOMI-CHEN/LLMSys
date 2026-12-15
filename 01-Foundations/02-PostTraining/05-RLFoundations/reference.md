<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.5 大模型强化学习与训练稳定性

## 内容与阅读顺序

模型依次写出 `2`、`+`、`3`、`=`、`5`，验证器只在最后给 1 分。第一个动作已经改变了后续能访问的前缀。怎样把最后的分数分给这五步？如果同一道题有四条回答，能否直接利用它们之间的差异？训练越跑越慢时，又怎样辨别是哪一步丢了信号？

- 从 PPO 到组相对优势
- GRPO、DAPO 与 GSPO 的更新差异
- RL 训练稳定性的诊断
- 多模态与扩散模型上的策略优化
- 总结与思考

## REFERENCE 资料与阅读定位

- **原始论文** [Ronald J. Williams，Simple statistical gradient-following algorithms for connectionist reinforcement learning（Machine Learning 8，1992，229–256）](<https://doi.org/10.1007/BF00992696>) — 说明回报加权的采样梯度。

- **原始论文** [John Schulman 等，Proximal Policy Optimization Algorithms（2017，arXiv:1707.06347）](<https://arxiv.org/pdf/1707.06347#page=3>) — §3 的裁剪代理目标、§5 的算法流程；分辨采样旧策略、概率比和多轮优化。

- **原始论文** [John Schulman 等，High-Dimensional Continuous Control Using Generalized Advantage Estimation（ICLR 2016，arXiv:1506.02438）](<https://arxiv.org/pdf/1506.02438#page=2>) — §3「Advantage Function Estimation」从 TD 残差推导 GAE，核对折扣因子、衰减系数和偏差–方差取舍。

- **原始论文** [Long Ouyang 等，Training language models to follow instructions with human feedback（NeurIPS 2022，arXiv:2203.02155）](<https://arxiv.org/abs/2203.02155>) — 追踪 SFT、奖励模型和 PPO 的衔接。

- **原始论文** [Zhihong Shao 等，DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models（2024，arXiv:2402.03300）](<https://arxiv.org/html/2402.03300#S4.SS1>) — §4.1.1–4.1.4 比较 PPO 和 GRPO、组内相对优势、结果/过程奖励及迭代训练。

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

- **原始论文** [Cui 等，The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models（2025，arXiv:2505.22617）](<https://arxiv.org/abs/2505.22617>) — 检查词元概率变化对策略熵的影响。

- **原始论文** [Ma 等，Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers（ICML 2026，PMLR 306，85320–85343）](<https://proceedings.mlr.press/v306/ma26aw.html>) — 检查专家路由对齐如何改变训练稳定性。

- **原始论文** [Omar Sharif 等，Disentangling Perception and Reasoning in Multimodal LLMs via Reward Design（2026，arXiv:2601.00215）](<https://arxiv.org/abs/2601.00215>) — 区分感知错误与推理错误对应的奖励。

- **原始论文** [Jie Liu 等，Flow-GRPO: Training Flow Matching Models via Online RL（NeurIPS 2025，arXiv:2505.05470）](<https://arxiv.org/abs/2505.05470>) — GRPO on Flow Matching 下的「From ODE to SDE」。定位从 ODE 到 SDE 的随机化、组优势及去噪步骤，比较连续生成轨迹与语言 token 轨迹的记账单位。

### 延伸阅读

- **官方教程** [OpenAI，Part 1: Key Concepts in RL（Spinning Up）](<https://spinningup.openai.com/en/latest/spinningup/rl_intro.html>) — 核对状态、动作、轨迹与回报的定义。

- **原始论文** [Kevin Black 等，Training Diffusion Models with Reinforcement Learning（ICLR 2024，arXiv:2305.13301）](<https://arxiv.org/abs/2305.13301>) — 将去噪步骤映射为决策过程。

- **官方教程** [OpenAI，Part 3: Intro to Policy Optimization（Spinning Up）](<https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html>) — 「Deriving the Simplest Policy Gradient」「Reward-to-Go Policy Gradient」及 baseline 部分。按轨迹概率分解、Reward-to-Go 和 baseline 推导策略梯度，并对照页内代码的样本权重。

- **原始论文** [Richard S. Sutton 等，Policy Gradient Methods for Reinforcement Learning with Function Approximation（NeurIPS 1999）](<https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html>) — 检查价值基线与策略梯度的关系。

- **在线教材** [Nathan Lambert，RLHF Book: Reinforcement Learning from Human Feedback and LLM Post-Training](<https://rlhfbook.com/>) — 区分偏好奖励与参考策略约束。

- **原始论文** [John Schulman 等，Trust Region Policy Optimization（ICML 2015，arXiv:1502.05477）](<https://arxiv.org/abs/1502.05477>) — 核对信赖域对策略更新的限制。

- **官方教程** [OpenAI，Proximal Policy Optimization（Spinning Up）](<https://spinningup.openai.com/en/latest/algorithms/ppo.html>) — 对照裁剪实现与 KL 提前停止条件。

- **官方文档** [NVIDIA，An In-Depth Walkthrough of PPO in NeMo RL（NeMo RL nightly）](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 核对采样、优势估计与更新的张量流向。

- **模型规范** [LLMSys，LLMSys 参考模型与计算规范（V1.2）](<../../../model-spec.md>) — 复核计算示例采用的模型层数与隐藏维度。

- **教材** [Sutton、Barto，Reinforcement Learning: An Introduction（第 2 版，2018）](<https://incompleteideas.net/book/the-book-2nd.html>) — 对照价值函数、时序差分学习和策略梯度的定义。

- **官方技术资料** [OpenAI，Trust Region Policy Optimization](<https://spinningup.openai.com/en/latest/algorithms/trpo.html>) — 检查 KL 约束、共轭梯度与线搜索的实现步骤。

## 配图与复算

[PPO 进阶推导](advanced.qmd)保留五步 GAE、策略梯度及内存和算力估计。[策略更新与去噪推导](advanced-algorithms.qmd)配合[复算程序](images/replay.py)使用。[概率差与路由重放](advanced-diagnostics.qmd)单独核算重放成本。

[裁剪梯度](images/ppo-slope.svg)按本节两条优势的分段导数绘制。[Flow-GRPO 三类读数](images/flow-check.svg)按[图 1](https://arxiv.org/html/2505.05470#S0.F1)的三类指标和[表 2](https://arxiv.org/html/2505.05470#S5.T2)组合生成实验的 GenEval、DeQA 与 ImageReward 读数独立绘制。Cui 等[图 1](https://arxiv.org/abs/2505.22617)与 Liu 等[图 5](https://arxiv.org/html/2503.20783v2#S3.F5)沿用原稳定性章节的熵与长度对照。ScaleRL 与 DAPO 曲线的原图记录见[预算与训练配方](../01-PostTrainingFlow/reference.md)。

### 配图来源

[智能体与环境](images/agent-env.png) 取自 OpenAI [Part 1: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) 的 [交互原图](https://spinningup.openai.com/en/latest/_images/rl_diagram_transparent_bg.png)，© 2018 OpenAI，[MIT 许可](images/spinningup-LICENSE.txt)，保留原图。其余机制图按本节所附图例重绘，裁剪实验对应 Schulman 等人 PPO 论文图 1。

- [ScaleRL 的 AIME-24 曲线](images/100k_aime24.png) 为 Devvrit Khatri 等 [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786v1) 图 1 右侧的[独立分图文件](https://arxiv.org/html/2510.13786v1/paper_figs/100k_aime24.png)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原样使用，保留双对数刻度与模型图例。
