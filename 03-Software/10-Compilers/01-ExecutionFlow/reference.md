<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.1 大模型编译与执行

**大纲范围**　从模型计算到设备执行；Attention/FFN 的计算表示与编译过程；训练算子库、动态推理与静态图执行路径；编译产物、运行时接口与软硬件映射

**贯穿模型写作切入点**　记录两模型从 Python graph 到设备 kernel 的时间线，把 launch 间隙和真实执行时间分开。

## PyTorch Graph、IR 与 Kernel

- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [PyTorch 2.0: Our Next Generation Release](<https://pytorch.org/get-started/pytorch-2-x/>) — 看 TorchDynamo、AOTAutograd、PrimTorch 和 Inductor 的分工。
- **官方资料** [PyTorch torch.compiler](<https://docs.pytorch.org/docs/stable/torch.compiler.html>) — 官方文档。跟随 Dynamo、AOTAutograd 和 Inductor，并查 graph break 与动态形状。
- **论文** [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](<https://pytorch.org/assets/pytorch2-2.pdf>) — 原始论文。追踪字节码捕获、IR 转换和后端融合。

## Device Runtime、Launch、Memory 与 Compute

- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **工程教程** [NVIDIA: Getting Started with Deep Learning Performance](<https://docs.nvidia.com/deeplearning/performance/dl-performance-getting-started/index.html>) — 用逐步流程区分硬件特征、运算精度、矩阵形状和端到端性能。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。
