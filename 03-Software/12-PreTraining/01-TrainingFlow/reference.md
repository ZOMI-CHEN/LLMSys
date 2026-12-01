<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.1 预训练执行流程

**大纲范围**　50B Dense、500B-A40 MoE；一次 Training Step 的完整执行：输入数据、Forward、Loss、Backward、Optimizer Step；模型权重、Activation、Gradient、Optimizer State 的生命周期；Global Batch、Microbatch、Gradient Accumulation；单设备执行与分布式训练需求

## 预训练完整执行流程

**贯穿模型写作切入点**　在两类模型的同一 microbatch 上画数据、Forward、Loss、Backward 和 optimizer 的依赖图。

### Dataset、Batch 与 Microbatch

- **代码教程** [PyTorch Data Loading Optimization](<https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>) — 逐项增加 worker、prefetch 和 pinned memory，通过测量辨识前台等待。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **官方资料** [PyTorch Data Loading](<https://docs.pytorch.org/docs/stable/data.html>) — 官方文档。查 DataLoader、DistributedSampler、worker prefetch 与 pinned memory。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。

### Forward、Loss、Backward、Optimizer 与 Gradient

- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **论文** [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](<https://arxiv.org/abs/2104.04473>) — 原始论文。看 TP/PP/DP 组合、1F1B、interleaving 和规模实验。

## 训练计算、显存与性能模型

**贯穿模型写作切入点**　两模型分别做每 GPU 内存预算和每 step FLOPs，显式列出重计算、通信和数据停顿。

### Weight、Activation、Gradient 与 Optimizer State

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **论文** [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](<https://arxiv.org/abs/1910.02054>) — 原始论文。分别推导三阶段显存减法和通信流量。
- **论文** [Reducing Activation Recomputation in Large Transformer Models](<https://arxiv.org/abs/2205.05198>) — 原始论文。看 SP 与选择性重计算如何改变激活和通信。

### FLOPs、MFU 与 Step Time

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **论文** [PaLM: Scaling Language Modeling with Pathways](<https://arxiv.org/abs/2204.02311>) — 技术报告。用训练效率讨论与附录区分 MFU、重计算及硬件利用口径。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。
