<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.2 训推共置与训推分离

**大纲范围**　Colocated、Disaggregated、Hybrid Engine；训练与推理资源池、显存复用、训推阶段切换；GPU/NPU/存算芯片异构训推、低精度 Rollout、资源配比与动态资源分配

## 训练与 Rollout 解耦

**贯穿模型写作切入点**　量化 colocated 资源切换和独立 GPU 池的空闲、权重同步与延迟。

### Colocated、Disaggregated 与 Weight Sync

- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **工程解读** [NeMo RL: Training Backends](<https://docs.nvidia.com/nemo/rl/latest/design-docs/training-backends.html>) — 比较 Megatron 和 DTensor 后端的建模接口、状态分片和兼容性。
- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 原始论文。读控制流、训练–生成 resharding 与资源放置。
- **官方资料** [verl fully asynchronous policy training](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 官方设计。查 rollout 队列、权重同步、staleness 条件和资源拆分。

### 资源池、GPU Allocation 与吞吐

- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **工程解读** [NeMo RL: Training Backends](<https://docs.nvidia.com/nemo/rl/latest/design-docs/training-backends.html>) — 比较 Megatron 和 DTensor 后端的建模接口、状态分片和兼容性。
- **官方资料** [Ray placement groups](<https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>) — 官方文档。比较 PACK、SPREAD 和成组预留。
- **论文** [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](<https://arxiv.org/abs/2505.24298>) — 原始论文。看异步 rollout、staleness 与策略更新调度。

## 后训练可靠性与资源优化

**贯穿模型写作切入点**　分开记录生成版本、环境可复现性、恢复时间和各资源池需求波动。

### Policy Consistency、Environment Replay 与 Checkpoint

- **代码教程** [PyTorch: Asynchronous Saving with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>) — 跟读 staging、异步写盘与 future 等待，核对保存吞吐和Host内存开销。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **官方资料** [verl fully asynchronous policy training](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 官方设计。查 rollout 队列、权重同步、staleness 条件和资源拆分。
- **官方资料** [LangGraph persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 官方文档。核对 thread、checkpoint、store 和 replay。
- **官方资料** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 官方文档。查并行读写、resharding、异步保存和恢复接口。

### 资源动态配比与成本

- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **工程解读** [NeMo RL: Training Backends](<https://docs.nvidia.com/nemo/rl/latest/design-docs/training-backends.html>) — 比较 Megatron 和 DTensor 后端的建模接口、状态分片和兼容性。
- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 原始论文。读控制流、训练–生成 resharding 与资源放置。
- **论文** [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](<https://arxiv.org/abs/2505.24298>) — 原始论文。看异步 rollout、staleness 与策略更新调度。
- **官方资料** [Ray placement groups](<https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>) — 官方文档。比较 PACK、SPREAD 和成组预留。
