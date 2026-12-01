<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.1 后训练与学习范式

**大纲范围**　预训练与后训练的学习目标；监督学习、偏好学习、强化学习与知识蒸馏；SFT、RLHF、RLVR、Reasoning RL、Agentic RL；监督信号、采样分布、能力迁移与能力提升

**贯穿模型写作切入点**　为两类模型分别列出 SFT step、rollout、reward、policy update 与蒸馏的 GPU 时间和权重副本。

## SFT、Preference、RL 与计算链

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程视频** [Nathan Lambert: Post-Training Course](<https://rlhfbook.com/course>) — 按奖励模型、偏好训练和 RL 分讲授课，定位对应主题的视频和讲义。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。
- **官方资料** [Hugging Face TRL](<https://huggingface.co/docs/trl/index>) — 官方文档。对照 SFT、DPO、PPO、GRPO 和蒸馏训练器接收的数据与输出。

## Distillation 与 student rollout

- **工程教程** [Hugging Face TRL: GKD Trainer](<https://huggingface.co/docs/trl/gkd_trainer>) — 对照教师与学生采样、混合 on-policy 比例、loss 和训练配置。
- **工程解读** [NeMo RL: Multi-Teacher On-Policy Distillation](<https://github.com/NVIDIA-NeMo/RL/blob/main/docs/about/algorithms/mopd.md>) — 看 student rollouts、teacher routing 与 logits 比较中的吞吐、显存和打包开销。
- **论文** [On-Policy Distillation of Language Models](<https://arxiv.org/abs/2306.13649>) — 原始论文。读学生采样轨迹与不同 divergence 的影响。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。

## Rollout、Reward 与 Policy Update

- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **官方资料** [verl official documentation](<https://verl.readthedocs.io/en/latest/>) — 官方文档。对照 trainer、rollout、reward manager 与 FSDP/Megatron backend。
- **论文** [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](<https://arxiv.org/abs/2505.24298>) — 原始论文。看异步 rollout、staleness 与策略更新调度。
