<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.3 编译器架构与编译流程

**大纲范围**　编译分层：Graph Compiler、Tensor Compiler、Kernel Compiler；编译表示：多层 IR、计算图、张量与指令表示；编译流程：Frontend、Middle-end、Backend、Pass、Lowering、AOT/JIT；硬件抽象、目标架构描述、Schedule、Auto-tuning、Cost Model；自动优化与代码生成；LLVM、MLIR、Triton、TileLang、CuTe DSL、AI 辅助算子生成

## AI 编译器与 MLIR

**贯穿模型写作切入点**　用 dense attention 和专家 GEMM 举例，追踪 tracing、dialect、pass 和 codegen 中的形状变化。

### Tracing 与 Graph Capture

- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [PyTorch 2.0: Our Next Generation Release](<https://pytorch.org/get-started/pytorch-2-x/>) — 看 TorchDynamo、AOTAutograd、PrimTorch 和 Inductor 的分工。
- **官方资料** [PyTorch torch.export](<https://docs.pytorch.org/docs/stable/export.html>) — 官方文档。核对 tracing、shape constraints 和可导出 IR。
- **官方资料** [PyTorch torch.compiler](<https://docs.pytorch.org/docs/stable/torch.compiler.html>) — 官方文档。跟随 Dynamo、AOTAutograd 和 Inductor，并查 graph break 与动态形状。

### Dialect、Pass、Lowering 与 Code Generation

- **原理教程** [LLVM MLIR: Pass Infrastructure](<https://mlir.llvm.org/docs/PassManagement/>) — 从 pass manager、operation nesting 和 pipeline 写法理解 lowering 次序及作用域。
- **工程教程** [MLIR Toy Tutorial](<https://mlir.llvm.org/docs/Tutorials/Toy/>) — 官方教程。从 Toy dialect 到 affine/LLVM lowering 与 pass。
- **官方资料** [AscendNPU IR compiler: Introduction](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/AscendNPUIR/docs/source/en/introduction/introduction.md>) — 官方文档。核对 Ascend 编译层次、IR 目标和后端集成。
- **论文** [MLIR: A Compiler Infrastructure for the End of Moore's Law](<https://arxiv.org/abs/2002.11054>) — 原始论文。理解可组合 IR、dialect 与 lowering。

## 异 Step 据通路与 Kernel Pipeline

**贯穿模型写作切入点**　分别比较 dense 与较小 expert tile 上异步搬运、计算重叠及寄存器压力。

### TMA 与 Async Copy

- **工程教程** [Colfax: Mastering the Tensor Memory Accelerator](<https://research.colfax-intl.com/tutorial-hopper-tma/>) — 用张量描述符和共享内存示例解释异步搬运、同步以及布局选择。
- **工程教程** [NVIDIA CUTLASS: CuTe DSL Pipeline Types](<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/ts_general/ts_pipelines.html>) — 用生产者、消费者和 barrier 的状态变化解释异步 kernel pipeline。
- **官方资料** [NVIDIA PTX ISA](<https://docs.nvidia.com/cuda/parallel-thread-execution/>) — 官方 ISA。查 cp.async、bulk tensor copy、barrier 和 tensor 指令。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。

### Warp Specialization 与 Double Buffering

- **工程教程** [Colfax: Mastering the Tensor Memory Accelerator](<https://research.colfax-intl.com/tutorial-hopper-tma/>) — 用张量描述符和共享内存示例解释异步搬运、同步以及布局选择。
- **工程教程** [NVIDIA CUTLASS: CuTe DSL Pipeline Types](<https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/ts_general/ts_pipelines.html>) — 用生产者、消费者和 barrier 的状态变化解释异步 kernel pipeline。
- **官方资料** [NVIDIA CUTLASS: Efficient GEMM in CUDA](<https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md>) — 官方设计说明。读层次化 tiling、双缓冲和 Hopper warp specialization。
- **论文** [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>) — 原始论文。读 warp specialization、异步 tensor 操作和 FP8。
- **论文** [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>) — 原始论文。看 Blackwell 下非对称吞吐与 kernel 流水重排。

## Triton 与 Kernel DSL

**贯穿模型写作切入点**　使用相同输入、精度和容差，比较两类矩阵或 attention 融合算子的 DSL 表达和实测。

### Triton、Block Tensor 与 Autotuning

- **代码教程** [Triton Tutorial: Matrix Multiplication](<https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html>) — 从 block tensor、内存寻址和分组排序推导 kernel，并演示 autotuning。
- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [NVIDIA: High-Performance Matrix Multiply in CUDA Tile](<https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/>) — 用逐步 tiling 示例讲 shared memory、Tensor Core 和数据复用。
- **工程教程** [Triton Tutorials](<https://triton-lang.org/main/getting-started/tutorials/index.html>) — 项目教程。按向量加法、矩阵乘法、fused attention 与 autotuning 学习。

### TileLang、Layout 与 Fusion

- **代码教程** [Triton Tutorial: Matrix Multiplication](<https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html>) — 从 block tensor、内存寻址和分组排序推导 kernel，并演示 autotuning。
- **技术博客** [NVIDIA: High-Performance Matrix Multiply in CUDA Tile](<https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/>) — 用逐步 tiling 示例讲 shared memory、Tensor Core 和数据复用。
- **技术博客** [PyTorch: FlexAttention + FlashAttention-4](<https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/>) — 对照自定义 mask、layout 和生成代码，解释融合算子接口与执行后端。
- **论文** [TileLang: A Composable Tiled Programming Model for AI Systems](<https://arxiv.org/abs/2504.17577>) — 原始论文。比较 tile 抽象、layout 和 lowering。
- **论文** [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](<https://pytorch.org/assets/pytorch2-2.pdf>) — 原始论文。追踪字节码捕获、IR 转换和后端融合。
