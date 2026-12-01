<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.5 上下文并行

**大纲范围**　CP、Ring Attention、Ulysses、Dynamic CP；Variable-length Training、Sequence Packing、Attention Load Balance；序列切分、Attention 通信、长上下文计算与混合架构并行

**贯穿模型写作切入点**　扫上下文长度与每 GPU 序列份额，对比每层 KV 传输和最长 rank 时延。

## CP 与 Ring Attention

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **官方资料** [Megatron Core context parallelism](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html>) — 官方文档。查看跨 rank KV、序列切分和通信。
- **论文** [Ring Attention with Blockwise Transformers for Near-Infinite Context](<https://arxiv.org/abs/2310.01889>) — 原始论文。推导分块 KV 环传递与 attention 重叠。

## Ulysses 与 Attention Load Balance

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。
- **论文** [DeepSpeed Ulysses](<https://arxiv.org/abs/2309.14509>) — 原始论文。对照沿序列和 attention heads 作 all-to-all 转置。
- **官方资料** [Megatron Core context parallelism](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html>) — 官方文档。查看跨 rank KV、序列切分和通信。
