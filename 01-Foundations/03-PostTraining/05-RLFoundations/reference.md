<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.5 强化学习基础

**大纲范围**　决策建模：MDP、Reward、Return；策略学习：Policy Gradient、REINFORCE；价值与优势估计：Value Function、Actor-Critic、GAE；策略更新：PPO、KL Constraint；On-policy 与 Off-policy

**贯穿模型写作切入点**　估算两类模型的 actor、critic、reference、reward 参数驻留以及 rollout 到更新的代价。

## Actor-Critic 与 GAE

- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **课程讲义** [UC Berkeley Scalable AI: RL Algorithms for Post-Training](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf>) — 大学讲义。并排核对 PPO、GRPO、GSPO 和 CISPO 的梯度与采样口径。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **工程教程** [OpenAI Spinning Up: PPO](<https://spinningup.openai.com/en/latest/algorithms/ppo.html>) — 官方教程。用伪代码追踪 rollout、优势估计和 actor/critic 更新。
- **论文** [High-Dimensional Continuous Control Using Generalized Advantage Estimation](<https://arxiv.org/abs/1506.02438>) — 原始论文。读优势估计的偏差–方差权衡。

## KL Constraint、Reward Modeling 与 Policy Optimization

- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程讲义** [UC Berkeley Scalable AI: RL Algorithms for Post-Training](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf>) — 大学讲义。并排核对 PPO、GRPO、GSPO 和 CISPO 的梯度与采样口径。
- **论文** [Proximal Policy Optimization Algorithms](<https://arxiv.org/abs/1707.06347>) — 原始论文。对比 clipped 和 KL-penalized objective。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。
