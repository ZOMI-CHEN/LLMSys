<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.1 大模型计算负载

**大纲范围**　50B Dense、500B-A40 MoE；Attention、FFN、MoE 的张量形状与计算特征；GEMM、GEMV、Reduction；前向与反向计算、大小 Batch 推理；计算量、数据复用、算术强度、算力与访存瓶颈；芯片性能上限、算力密度与能效

**贯穿模型写作切入点**　各取一个训练 GEMM、单 token decode 和 expert grouped GEMM，计算强度、带宽下限和峰值上限。

## GEMM、GEMV 与 Reduction

- **工程教程** [NVIDIA Matrix Multiplication Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html>) — 用 M/N/K 推导 GEMM 强度，阅读 tile quantization 和 GEMV 退化示例。
- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **工程教程** [CUDA C++ Best Practices Guide](<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>) — 官方指南。读有效带宽、访存合并、shared memory bank conflict 和 occupancy。

## Dense、MoE、FLOPs 与 Roofline

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **工程教程** [NVIDIA Matrix Multiplication Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html>) — 用 M/N/K 推导 GEMM 强度，阅读 tile quantization 和 GEMV 退化示例。
- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **官方资料** [Roofline: An Insightful Visual Performance Model](<https://escholarship.org/uc/item/78h8v7mr>) — 原始资料。用 operational intensity 与计算、带宽上限估计性能，并区分各存储层的字节。
