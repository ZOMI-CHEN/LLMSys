<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.3 张量并行与序列并行

**大纲范围**　TP、SP；Column/Row Parallel、Attention 与 FFN 切分、Activation Sharding；前向与反向计算、AllGather、ReduceScatter；张量切分算法、通算重叠与硬件映射

**贯穿模型写作切入点**　标出 QKV 与 FFN 的列/行切分，追踪序列切分在两模型上增加或替换的操作。

## TP、Column/Row Parallel

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。
- **论文** [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](<https://arxiv.org/abs/2104.04473>) — 原始论文。看 TP/PP/DP 组合、1F1B、interleaving 和规模实验。

## SP、AllGather 与 ReduceScatter

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **论文** [Reducing Activation Recomputation in Large Transformer Models](<https://arxiv.org/abs/2205.05198>) — 原始论文。看 SP 与选择性重计算如何改变激活和通信。
- **官方资料** [NVIDIA NCCL User Guide: Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>) — 官方文档。查 rank 顺序、输入输出布局与各 collective 的 buffer 语义。
