<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.9 训练加速算法

**大纲范围**　Attention 加速：FlashAttention、稀疏 Attention；矩阵计算：DeepGEMM、Grouped GEMM、低精度 GEMM；激活优化：Activation Checkpointing、Selective Recomputation、Activation Offload；算子融合、内存复用、计算与访存优化

**贯穿模型写作切入点**　捕获 attention、grouped GEMM 与 dispatch 峰值，核对融合对整步关键路径的收益。

## FlashAttention、CUTLASS、DeepGEMM 与 Grouped GEMM

- **技术博客** [PyTorch: FlashAttention-3](<https://pytorch.org/blog/flashattention-3/>) — 用 H100 架构与时序图说明为什么 warp specialization、ping-pong 与 FP8 能带来收益。
- **技术博客** [Colfax Research: FlashAttention-4 Pipeline Co-Design](<https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/>) — 作者用数据流和分块表解释 Blackwell 上 matmul、softmax 与共享内存瓶颈。
- **论文** [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/abs/2205.14135>) — 原始论文。推导在线 softmax、分块和 HBM I/O。
- **官方资料** [NVIDIA CUTLASS: Efficient GEMM in CUDA](<https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md>) — 官方设计说明。读层次化 tiling、双缓冲和 Hopper warp specialization。
- **源码教程** [DeepSeek DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>) — 官方源码。看块尺度 GEMM、grouped masked/contiguous layout 与硬件支持。

## DualPipe 与 Gradient Overlap

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **源码教程** [DeepSeek DualPipe](<https://github.com/deepseek-ai/DualPipe>) — 官方实现。查双向 pipeline 与通算重叠次序。
- **官方资料** [PyTorch DistributedDataParallel design note](<https://docs.pytorch.org/docs/stable/notes/ddp.html>) — 官方设计笔记。查 gradient bucket、reducer hook 与 allreduce 顺序。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
