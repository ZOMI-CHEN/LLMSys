<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.11 分布式训练控制与执行

**大纲范围**　训练控制架构：Controller、Launcher、Worker；集群资源组织、任务分发、分布式进程启动；Rank、World Size、Rendezvous、Process Group、DeviceMesh；模型初始化与分片、数据加载、全局训练执行；控制流、数据流、计算流与通信流；超节点与跨数据中心训练、Scale-Across、分层同步

## 分布式训练框架

**贯穿模型写作切入点**　用相同 global batch、数据和精度比较框架的状态布局、启动与 checkpoint 能力。

### PyTorch DDP/FSDP 与 TorchTitan

- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **工程教程** [PyTorch TorchTitan Project and Recipes](<https://github.com/pytorch/torchtitan>) — 把配置、并行组合、训练 loop 和接入新模型的入口与论文对应起来。
- **官方资料** [PyTorch DistributedDataParallel design note](<https://docs.pytorch.org/docs/stable/notes/ddp.html>) — 官方设计笔记。查 gradient bucket、reducer hook 与 allreduce 顺序。
- **官方资料** [PyTorch FSDP2 fully_shard](<https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>) — 官方文档。查参数分片、DTensor、all-gather 与 reshard 生命周期。
- **论文** [TorchTitan: One-stop PyTorch native solution for production ready LLM pretraining](<https://arxiv.org/abs/2410.06511>) — 原始论文。定位多维并行、异步 checkpoint 和性能对照。

### DeepSpeed 与 Megatron-Core

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **工程教程** [DeepSpeed ZeRO tutorial](<https://www.deepspeed.ai/tutorials/zero/>) — 官方教程。查配置、offload 与训练参数。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。

## 内存优化、稳定性与容错

**贯穿模型写作切入点**　预算两模型重计算、offload 和 checkpoint 对 step time 与重启时间的影响。

### Activation Checkpointing、Offload 与内存

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **论文** [Training Deep Nets with Sublinear Memory Cost](<https://arxiv.org/abs/1604.06174>) — 原始论文。推导 activation checkpoint 的显存–计算权衡。
- **工程教程** [DeepSpeed ZeRO tutorial](<https://www.deepspeed.ai/tutorials/zero/>) — 官方教程。查配置、offload 与训练参数。

### NaN/Loss Spike、Async Checkpoint 与 Elastic Training

- **代码教程** [PyTorch: Getting Started with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>) — 用实际代码展示分片 save/load、跨并行规模重新分片以及状态管理。
- **代码教程** [PyTorch: Asynchronous Saving with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>) — 跟读 staging、异步写盘与 future 等待，核对保存吞吐和Host内存开销。
- **论文** [Kimi K2: Open Agentic Intelligence](<https://arxiv.org/abs/2507.20534>) — 技术报告。查 MuonClip、QK-Clip、梯度和训练稳定性讨论。
- **官方资料** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 官方文档。查并行读写、resharding、异步保存和恢复接口。
- **官方资料** [PyTorch Elastic Run](<https://docs.pytorch.org/docs/stable/elastic/run.html>) — 官方文档。查看重启、节点成员变化和 rank 约束。
