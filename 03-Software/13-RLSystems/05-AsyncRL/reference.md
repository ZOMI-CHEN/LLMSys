<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.5 同步与异步强化学习

**大纲范围**　Synchronous/Asynchronous RL、Rollout-Training Pipeline；Weight Version、Policy Staleness、Bounded Staleness、Off-policy Correction；异步缓冲、Backpressure、动态调度；AReaL、DORA；训推流水线、有效学习吞吐与 Time to Quality

**贯穿模型写作切入点**　比较同步 barrier 和异步缓冲在两个模型上的空转、策略滞后和 off-policy 纠偏代价。

## Policy Staleness、Weight Version 与 Backpressure

- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **论文** [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](<https://arxiv.org/abs/2505.24298>) — 原始论文。看异步 rollout、staleness 与策略更新调度。
- **官方资料** [verl fully asynchronous policy training](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 官方设计。查 rollout 队列、权重同步、staleness 条件和资源拆分。

## Off-policy Correction 与 Token/Sequence Weight

- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **官方资料** [SkyRL: Off-Policy Correction](<https://docs.skyrl.ai/docs/algorithms/off_policy_correction>) — 官方算法文档。读推理–训练概率偏差、truncated ratio 及序列和 token 粒度的修正。
- **论文** [Group Sequence Policy Optimization](<https://arxiv.org/abs/2507.18071>) — 原始论文。对比 sequence-level 比值、clipping 和 MoE 训练稳定性。
