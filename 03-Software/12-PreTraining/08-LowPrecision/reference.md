<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.8 低精度训练与优化器

**大纲范围**　BF16、FP8、MXFP8、NVFP4、MXFP4；Mixed Precision、Block Scaling、Stochastic Rounding、Hadamard Transform；AdamW、Muon、MuonClip、Fused Optimizer；低精度计算、数值稳定性与收敛效率

**贯穿模型写作切入点**　用相同学习率和数据记录 loss spike、精度格式、通信字节与缩放粒度。

## BF16、FP8、NVFP4、Mixed Precision 与 Block Scaling

- **工程教程** [Colfax: Hardware-Supported Block Scaling on NVIDIA Blackwell](<https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/>) — 看块尺度布局怎样随矩阵数据进入 Tensor Core，核对实测与理论。
- **技术博客** [PyTorch: FlashAttention-3](<https://pytorch.org/blog/flashattention-3/>) — 用 H100 架构与时序图说明为什么 warp specialization、ping-pong 与 FP8 能带来收益。
- **工程教程** [NVIDIA Transformer Engine: Low Precision Training](<https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html>) — 官方教程。核对 BF16、FP8、MXFP8、NVFP4 量化粒度、布局及训练条件。
- **论文** [Mixed Precision Training](<https://arxiv.org/abs/1710.03740>) — 原始论文。看 master copy、高精度累加与 loss scaling。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

## AdamW、Muon、MuonClip 与 QK-Clip

- **课程讲义** [UC Berkeley Scalable AI, Lecture 10: Modern Optimizers and Architectures](<https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture10.pdf>) — 对照 AdamW、Muon、训练稳定性和实验比较中的超参数条件。
- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **论文** [Decoupled Weight Decay Regularization](<https://arxiv.org/abs/1711.05101>) — 原始论文。读 AdamW 参数更新和 weight decay 解耦。
- **论文** [Kimi K2: Open Agentic Intelligence](<https://arxiv.org/abs/2507.20534>) — 技术报告。查 MuonClip、QK-Clip、梯度和训练稳定性讨论。

## Gradient Compression

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **技术博客** [Microsoft Research: DeepSpeed and 1-Bit Adam](<https://www.microsoft.com/en-us/research/blog/deepspeed-extreme-scale-model-training-for-everyone/>) — 读 1-bit Adam 小节的误差补偿推导、预热和梯度压缩实测。
- **论文** [1-bit Adam: Communication Efficient Large-Scale Training](<https://arxiv.org/abs/2102.02888>) — 原始论文。核对压缩位置、误差补偿和收敛口径。
