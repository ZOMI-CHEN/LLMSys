<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.1 后训练系统架构

**大纲范围**　50B Dense、500B-A40 MoE；SFT 与蒸馏执行路径简述；一次强化学习更新的完整执行：策略采样、奖励计算、优势估计、轨迹组织与参数更新；Trainer、Rollout Engine、Reward Worker、Trajectory Buffer；训练、推理与奖励资源池；控制流、计算依赖、轨迹流、权重流与执行闭环

## 后训练完整执行流程

**贯穿模型写作切入点**　给两模型画 SFT 与 RLVR 的进程图，标注 prompt、样本、reward 和权重的传输方向。

### SFT、RLVR 与 Reward

- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **工程案例** [Hugging Face Open R1](<https://github.com/huggingface/open-r1>) — 用 recipe 区分监督、GRPO、生成数据与评测四条流水线。
- **官方资料** [Hugging Face TRL SFT Trainer](<https://huggingface.co/docs/trl/sft_trainer>) — 官方文档。查 chat format、packing、loss mask 与 PEFT 集成。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。

### Rollout Worker、Trainer 与 Policy Update

- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 原始论文。读控制流、训练–生成 resharding 与资源放置。
- **官方资料** [verl official documentation](<https://verl.readthedocs.io/en/latest/>) — 官方文档。对照 trainer、rollout、reward manager 与 FSDP/Megatron backend。

## 强化学习训练框架

**贯穿模型写作切入点**　把两模型的 DP/TP/EP 放到实际框架进程图中，比较后端和 rollout 选择。

### VeRL、FSDP 与 Megatron

- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **工程解读** [NeMo RL: Training Backends](<https://docs.nvidia.com/nemo/rl/latest/design-docs/training-backends.html>) — 比较 Megatron 和 DTensor 后端的建模接口、状态分片和兼容性。
- **官方资料** [verl official documentation](<https://verl.readthedocs.io/en/latest/>) — 官方文档。对照 trainer、rollout、reward manager 与 FSDP/Megatron backend。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。

### OpenRLHF、Slime 与 Ray

- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **源码教程** [OpenRLHF](<https://github.com/OpenRLHF/OpenRLHF>) — 官方实现。查 Ray actor、vLLM rollout、并行模式和在线 RL。
- **源码教程** [slime: an LLM post-training framework](<https://github.com/THUDM/slime>) — 官方实现。看 Megatron 和 SGLang 间的权重、数据和资源组织。
- **官方资料** [Ray placement groups](<https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>) — 官方文档。比较 PACK、SPREAD 和成组预留。
