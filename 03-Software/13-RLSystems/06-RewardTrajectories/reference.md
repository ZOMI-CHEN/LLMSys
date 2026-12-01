<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.6 奖励计算与轨迹管理

**大纲范围**　Reward Model、Rule-based Reward、Verifier；Outcome/Process Reward、Reward Aggregation、Advantage；Trajectory、Logprob、动态采样、有效样本筛选；Context Budget、Trajectory Truncation、数据回流与训练样本构建

**贯穿模型写作切入点**　定义包含 token IDs、logprobs、分步/结果奖和策略版本的记录，估算存储与重放成本。

## Reward Model、Code Executor 与 Math Verifier

- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **论文** [Let's Verify Step by Step](<https://arxiv.org/abs/2305.20050>) — 原始论文。对照过程监督、结果监督和步骤标注。
- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。
- **论文** [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](<https://arxiv.org/abs/2503.14476>) — 原始论文。读 Clip-Higher、Dynamic Sampling、token-level loss 和过长样本处理。

## Logprob 与 Trajectory Buffer

- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 原始论文。读控制流、训练–生成 resharding 与资源放置。
- **论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/abs/2508.03680>) — 原始论文。定位解耦执行、轨迹分解和 credit assignment。
