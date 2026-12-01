<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.9 模型转换与推理量化

**大纲范围**　模型结构转换、权重 Layout、目标硬件适配；量化工具架构：QuantTool、Calibration、精度选择与量化策略；量化算法：PTQ、QAT、GPTQ、AWQ、SmoothQuant；量化对象：Weight-only、Weight-Activation、KV Cache Quantization；FP8、NVFP4、MXFP4、INT4；混合精度、已有量化模型适配、权重打包、低精度计算与量化精度验证

**贯穿模型写作切入点**　对两模型按权重和 KV 精度记录误差、字节、kernel 后端和实测吞吐。

## GPTQ、AWQ、FP8 与 FP4

- **技术博客** [Making LLMs Even More Accessible with bitsandbytes, 4-bit Quantization and QLoRA](<https://huggingface.co/blog/4bit-transformers-bitsandbytes>) — 通过权重精度、NF4、double quantization 和低秩适配的示例解释 QLoRA。
- **工程教程** [Colfax: Hardware-Supported Block Scaling on NVIDIA Blackwell](<https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/>) — 看块尺度布局怎样随矩阵数据进入 Tensor Core，核对实测与理论。
- **论文** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>) — 原始论文。查近似二阶补偿和量化 kernel 实验。
- **论文** [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](<https://arxiv.org/abs/2306.00978>) — 原始论文。读 salient channels、激活感知缩放和 INT4 验证。
- **工程教程** [NVIDIA Transformer Engine: Low Precision Training](<https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html>) — 官方教程。核对 BF16、FP8、MXFP8、NVFP4 量化粒度、布局及训练条件。

## FlashAttention-4、FlashMLA 与 FlashInfer

- **技术博客** [Colfax Research: FlashAttention-4 Pipeline Co-Design](<https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/>) — 作者用数据流和分块表解释 Blackwell 上 matmul、softmax 与共享内存瓶颈。
- **技术博客** [PyTorch: FlexAttention + FlashAttention-4](<https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/>) — 对照自定义 mask、layout 和生成代码，解释融合算子接口与执行后端。
- **论文** [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>) — 原始论文。看 Blackwell 下非对称吞吐与 kernel 流水重排。
- **源码教程** [DeepSeek FlashMLA](<https://github.com/deepseek-ai/FlashMLA>) — 官方源码。对照 dense/sparse MLA 和各 GPU 的 kernel。
- **论文** [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](<https://arxiv.org/abs/2501.01005>) — 原始论文。查 ragged/paged 数据结构和可组合 kernel。

## Grouped GEMM 与 CUDA Graph

- **技术博客** [PyTorch: Accelerating PyTorch with CUDA Graphs](<https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/>) — 用 capture 和 replay 示例说明 CPU launch 开销、静态地址与迭代速度。
- **技术博客** [NVIDIA: High-Performance Matrix Multiply in CUDA Tile](<https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/>) — 用逐步 tiling 示例讲 shared memory、Tensor Core 和数据复用。
- **源码教程** [DeepSeek DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>) — 官方源码。看块尺度 GEMM、grouped masked/contiguous layout 与硬件支持。
- **官方资料** [PyTorch CUDA semantics: CUDA Graphs](<https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs>) — 官方文档。查 capture、静态地址、replay 和 allocator pool。
