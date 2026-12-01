<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.4 流水线并行

**大纲范围**　PP、Microbatch、GPipe、1F1B、Interleaved Pipeline、Zero Bubble、DualPipe；Pipeline Bubble、Stage Balance、激活存储；流水线调度算法、双向流水线与通算重叠

**贯穿模型写作切入点**　按 microbatch 数、stage 时延和不均匀 MoE 层计算 bubble。

## PP、GPipe、1F1B 与 Interleaved

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **论文** [GPipe: Efficient Training of Giant Neural Networks Using Pipeline Parallelism](<https://arxiv.org/abs/1811.06965>) — 原始论文。推导 microbatch flush、bubble 和重计算。
- **论文** [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](<https://arxiv.org/abs/2104.04473>) — 原始论文。看 TP/PP/DP 组合、1F1B、interleaving 和规模实验。

## Zero Bubble 与调度权衡

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **论文** [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](<https://arxiv.org/abs/2104.04473>) — 原始论文。看 TP/PP/DP 组合、1F1B、interleaving 和规模实验。
- **论文** [Zero Bubble Pipeline Parallelism](<https://arxiv.org/abs/2401.10241>) — 原始论文。看 B/W 分解和调度约束。
