<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.7 模型权重与专家分层存储

**大纲范围**　Weight Residency、Model Loading、Cold Start；HBM/DRAM/HBF/SSD 分层；MoE Expert Residency、Expert Cache、Offloading、Prefetch；路由感知存储与权重访问优化

**贯穿模型写作切入点**　按 expert access 直方图比较驻留策略，测量冷专家拉取对 TPOT 的影响。

## Expert Residency、Hot/Cold Expert 与 Expert Cache

- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **论文** [MoE-Infinity: Activation-Aware Expert Offloading](<https://arxiv.org/abs/2401.14361>) — 原始论文。看专家访问分布、prefetch 与 expert-cache 命中。
- **论文** [Fast Inference of Mixture-of-Experts Language Models with Offloading](<https://arxiv.org/abs/2312.17238>) — 原始论文。看 Mixtral 专家访问时间局部性、混合量化和缓存。

## Weight Prefetch 与数据路径

- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **论文** [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](<https://arxiv.org/abs/2303.06865>) — 原始论文。读权重、激活和缓存的分层及预取调度。
- **官方资料** [NVIDIA GPUDirect Storage Overview](<https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>) — 官方文档。看 DMA 直达 GPU 的路径、兼容性与 fallback。
