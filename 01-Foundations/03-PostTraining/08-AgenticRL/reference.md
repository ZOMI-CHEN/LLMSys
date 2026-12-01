<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.8 Agentic RL 与长轨迹学习

**大纲范围**　环境交互：POMDP、Multi-turn Rollout、Environment Reward；长程优化：Hierarchical Credit Assignment、Trajectory Learning；能力扩展：Self-Play、Environment Scaling

**贯穿模型写作切入点**　按任务分解多轮轨迹成本，分开环境等待、模型 token、长度归一化和异步策略版本误差。

## Multi-turn Rollout、Environment Reward 与 Credit Assignment

- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/abs/2508.03680>) — 原始论文。定位解耦执行、轨迹分解和 credit assignment。

## Length Bias 与 Async Agent RL

- **官方资料** [verl fully asynchronous policy training](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 官方设计。查 rollout 队列、权重同步、staleness 条件和资源拆分。
- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **论文** [Understanding R1-Zero-Like Training](<https://arxiv.org/abs/2503.20783>) — 原始论文。读 GRPO 长度归一化和标准差带来的优化偏差。
- **论文** [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](<https://arxiv.org/abs/2505.24298>) — 原始论文。看异步 rollout、staleness 与策略更新调度。

## Self-Play

- **论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/abs/2508.03680>) — 原始论文。定位解耦执行、轨迹分解和 credit assignment。
- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **论文** [Self-playing Adversarial Language Game Enhances LLM Reasoning](<https://arxiv.org/abs/2404.10642>) — 原始论文。对照自博弈任务构建与迭代训练。

## 关联章节

- [13.7 RL 训练与长轨迹优化](../../../03-Software/13-RLSystems/07-LongTrajectoryTraining/reference.md)
- [15.8 Agentic RL 系统](../../../03-Software/15-DistributedServing/08-AgenticRLSystems/reference.md)
