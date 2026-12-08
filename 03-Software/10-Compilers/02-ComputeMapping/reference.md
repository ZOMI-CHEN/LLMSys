<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.2 计算架构与编译映射

**大纲范围**　SIMT 线程映射、SIMD 向量映射、Spatial Dataflow 张量阵列映射；指令与编程模型、Layout、显式数据搬运、片上存储管理；静态与动态调度；GPU、NPU 与数字存算架构对比

## AI 芯片软件栈

**贯穿模型写作切入点**　为两模型列出执行一次 GEMM、attention 或 expert dispatch 时经过的软件层。

### Driver、Firmware 与 Runtime

- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [Huawei CANN](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/index/index.html>) — 厂商栈入口。查看图引擎、算子库、编译器和运行时的层次。

### Compiler、Kernel Library 与 Framework

- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [PyTorch 2.0: Our Next Generation Release](<https://pytorch.org/get-started/pytorch-2-x/>) — 看 TorchDynamo、AOTAutograd、PrimTorch 和 Inductor 的分工。
- **官方资料** [OpenXLA XLA architecture](<https://openxla.org/xla/architecture>) — 官方文档。跟踪 StableHLO、优化、buffer assignment 和设备执行。
- **官方资料** [PyTorch torch.compiler](<https://docs.pytorch.org/docs/stable/torch.compiler.html>) — 官方文档。跟随 Dynamo、AOTAutograd 和 Inductor，并查 graph break 与动态形状。
- **官方资料** [NVIDIA cuBLASLt documentation](<https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublaslt-api>) — 官方文档。查 GEMM descriptor、layout、heuristic 和 epilogue。

## GPU 编程与执行模型

**贯穿模型写作切入点**　把同一 kernel 数据流映射到 CUDA、HIP、Ascend C 的执行和内存抽象。

### CUDA、SIMT 与 Memory Model

- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与NPU讲次，配合 slide 图示。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [NVIDIA PTX ISA](<https://docs.nvidia.com/cuda/parallel-thread-execution/>) — 官方 ISA。查 cp.async、bulk tensor copy、barrier 和 tensor 指令。

### HIP、Ascend C、Stream 与 Event

- **技术博客** [Huawei: Ascend Open Software Stack](<https://www.huawei.com/cn/huaweitech/publication/202503/new-ecology-of-ascend-computing-power>) — 用中文工程图理解图编译、算子和运行时层次及生态。
- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与NPU讲次，配合 slide 图示。
- **官方资料** [AMD HIP programming model](<https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html>) — 官方文档。比较 CUDA 与 HIP 的 kernel、stream 和执行层。
- **官方资料** [Ascend C operator development](<https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0063.html>) — 厂商文档入口。查异构计算核、Global/Local Tensor 与流水层。

## CUDA Kernel 与矩阵计算

**贯穿模型写作切入点**　按 dense 与专家 GEMM 的尺寸画 tile 分配，结合 occupancy 和有效吞吐选择形状。

### Thread Block、Warp 与 Tensor Core

- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与NPU讲次，配合 slide 图示。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [NVIDIA Blackwell Architecture](<https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/>) — 厂商架构页。核对 Tensor Core、显存、低精度和互联口径。

### Tiling、Shared Memory 与 GEMM

- **代码教程** [Triton Tutorial: Matrix Multiplication](<https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html>) — 从 block tensor、内存寻址和分组排序推导 kernel，并演示 autotuning。
- **技术博客** [NVIDIA: High-Performance Matrix Multiply in CUDA Tile](<https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/>) — 用逐步 tiling 示例讲 shared memory、Tensor Core 和数据复用。
- **官方资料** [NVIDIA CUTLASS: Efficient GEMM in CUDA](<https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md>) — 官方设计说明。读层次化 tiling、双缓冲和 Hopper warp specialization。
- **官方资料** [NVIDIA cuBLASLt documentation](<https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublaslt-api>) — 官方文档。查 GEMM descriptor、layout、heuristic 和 epilogue。
