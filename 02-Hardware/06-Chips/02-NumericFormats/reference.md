<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.2 计算精度与数据格式

**大纲范围**　数值表示：FP32、TF32、FP16、BF16、FP8、FP4、INT8/INT4；低精度格式：MXFP8、MXFP6、MXFP4、NVFP4；Block Scaling、累加精度与混合精度

**贯穿模型写作切入点**　给两模型分别列权重、activation、梯度和累加精度，并把块尺度字节计入通信和容量。

## FP32、TF32 与 BF16

- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **工程教程** [Colfax: Hardware-Supported Block Scaling on NVIDIA Blackwell](<https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/>) — 看块尺度布局怎样随矩阵数据进入 Tensor Core，核对实测与理论。
- **官方资料** [PyTorch numerical accuracy](<https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html>) — 官方文档。理解 TF32、低精度归约和累加误差。
- **工程教程** [NVIDIA Transformer Engine: Low Precision Training](<https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html>) — 官方教程。核对 BF16、FP8、MXFP8、NVFP4 量化粒度、布局及训练条件。

## FP8、MXFP8、FP4 与 NVFP4

- **工程教程** [Colfax: Hardware-Supported Block Scaling on NVIDIA Blackwell](<https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/>) — 看块尺度布局怎样随矩阵数据进入 Tensor Core，核对实测与理论。
- **技术博客** [Low Precision Flash Attention 4](<https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/>) — 官方技术文章。读端到端块尺度、误差和 kernel 约束。
- **论文** [FP8 Formats for Deep Learning](<https://arxiv.org/abs/2209.05433>) — 原始论文。对比 E4M3、E5M2 的范围和训练设置。
- **标准规范** [OCP Microscaling Formats Specification](<https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf>) — 规范。查 MX 共享尺度及 MXFP8、MXFP4 的块布局。
- **工程教程** [NVIDIA Transformer Engine: Low Precision Training](<https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html>) — 官方教程。核对 BF16、FP8、MXFP8、NVFP4 量化粒度、布局及训练条件。

## INT8 与 INT4

- **技术博客** [Making LLMs Even More Accessible with bitsandbytes, 4-bit Quantization and QLoRA](<https://huggingface.co/blog/4bit-transformers-bitsandbytes>) — 通过权重精度、NF4、double quantization 和低秩适配的示例解释 QLoRA。
- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、加速器和部署讲次，概括资源受限场景中的软硬件取舍。
- **论文** [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](<https://arxiv.org/abs/2211.10438>) — 原始论文。看 W8A8 中激活和权重离群值的尺度迁移。
- **论文** [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](<https://arxiv.org/abs/2306.00978>) — 原始论文。读 salient channels、激活感知缩放和 INT4 验证。
- **论文** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](<https://arxiv.org/abs/2210.17323>) — 原始论文。查近似二阶补偿和量化 kernel 实验。
