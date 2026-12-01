<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.7 RL 训练与长轨迹优化

**大纲范围**　训练序列组织：Sequence Packing、Token-balanced Batching、Response/Loss Mask；损失与梯度计算：Token-level/Sequence-level Loss、Loss Aggregation、Global Token Normalization、分布式梯度聚合；长上下文优化：Dynamic CP、Activation Recomputation；训练负载均衡、梯度计算正确性与学习稳定性

**贯穿模型写作切入点**　分别汇总 rollout 候选生成、环境/奖励时间、更新 step 和策略滞后。

## Rollout Tokens/s、Reward Cost 与 Update Time

- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 原始论文。读控制流、训练–生成 resharding 与资源放置。
- **论文** [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](<https://arxiv.org/abs/2505.24298>) — 原始论文。看异步 rollout、staleness 与策略更新调度。

## GPU Utilization 与 Policy Lag

- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **工程教程** [PyTorch Performance Tuning Guide](<https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide>) — 查看输入管道、内存和编译优化示例，配合实测排查训练瓶颈。
- **官方资料** [verl fully asynchronous policy training](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 官方设计。查 rollout 队列、权重同步、staleness 条件和资源拆分。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。
