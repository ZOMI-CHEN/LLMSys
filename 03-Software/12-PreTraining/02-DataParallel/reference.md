<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.2 数据并行与参数分片

**大纲范围**　DP、DDP；训练状态分片：Distributed Optimizer、ZeRO-1/2/3、FSDP/FSDP2、Hybrid Sharding；参数、梯度与优化器状态分布；通信重叠、显存优化与扩展效率

**贯穿模型写作切入点**　从复制到逐级分片，对照各 rank 的状态驻留、通信和峰值。

## DP 与 DDP

- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **官方资料** [PyTorch DistributedDataParallel design note](<https://docs.pytorch.org/docs/stable/notes/ddp.html>) — 官方设计笔记。查 gradient bucket、reducer hook 与 allreduce 顺序。

## FSDP2、ZeRO-1/2/3、DTensor 与 DeviceMesh

- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **官方资料** [PyTorch FSDP2 fully_shard](<https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>) — 官方文档。查参数分片、DTensor、all-gather 与 reshard 生命周期。
- **论文** [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](<https://arxiv.org/abs/1910.02054>) — 原始论文。分别推导三阶段显存减法和通信流量。
- **官方资料** [PyTorch Distributed Tensor](<https://docs.pytorch.org/docs/stable/distributed.tensor.html>) — 官方文档。查 DeviceMesh、placement、redistribute 和 collective。
