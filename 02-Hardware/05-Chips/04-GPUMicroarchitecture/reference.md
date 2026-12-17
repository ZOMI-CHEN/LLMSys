<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.4 GPU 微架构

**大纲范围**　SM、Warp、Warp Scheduler、Register File、CUDA Core、Tensor Core；Shared Memory/L1、Tensor Memory、Load/Store、TMA；Instruction Pipeline、Occupancy 与异步执行

## GPU 微架构与执行模型

**贯穿模型写作切入点**　比较密集矩阵和小专家组的 thread block 排布，观察 occupancy、warp stall 和 Tensor Core 利用率。

### SM、Warp、Scheduler 与 Thread Block

- **配图参考** ZOMI，[SIMD & SIMT 与芯片架构](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/02SIMTSIMD.md)，[课程许可](images/AISystem-LICENSE.txt)。[线程索引图](images/02SIMT_SIMD09.png)用于对照块内编号与全局下标，[SIMT 前端图](images/02SIMT_SIMD06.png)用于追踪记分牌、操作数收集和指令发射。图中的 SIMT Stack 反映经典实现，讲解时区分支持独立线程调度的代际。

- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **课程讲义** [ANU Parallel Systems: GPU Memory Model and Management](<https://comp.anu.edu.au/courses/comp4300/assets/lectures/Lecture_GPUs_partIII.pdf>) — 查寄存器、shared memory 和全局内存的数据通路与访问代价。
- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与NPU讲次，配合 slide 图示。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。

### Tensor Core 与 Occupancy

- **工程教程** [NVIDIA Matrix Multiplication Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html>) — 用 M/N/K 推导 GEMM 强度，阅读 tile quantization 和 GEMV 退化示例。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [NVIDIA Blackwell Architecture](<https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/>) — 厂商架构页。核对 Tensor Core、显存、低精度和互联口径。
- **工程教程** [CUDA C++ Best Practices Guide](<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>) — 官方指南。读有效带宽、访存合并、shared memory bank conflict 和 occupancy。
- **官方资料** [Nsight Compute Profiling Guide](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>) — 官方手册。查 metric、memory workload、roofline 和 warp stall 的分析方法。

## GPU 片上缓存与内存层次

**贯穿模型写作切入点**　分别跟踪 attention 和 MoE dispatch 的每层读写，核对合并访问、shared memory 和 L2 hit。

### Register、Shared Memory、L1/L2 与 HBM

- **课程讲义** [ANU Parallel Systems: GPU Memory Model and Management](<https://comp.anu.edu.au/courses/comp4300/assets/lectures/Lecture_GPUs_partIII.pdf>) — 查寄存器、shared memory 和全局内存的数据通路与访问代价。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与NPU讲次，配合 slide 图示。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [NVIDIA Blackwell Architecture](<https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/>) — 厂商架构页。核对 Tensor Core、显存、低精度和互联口径。

### Memory Controller、Bank Conflict 与访问效率

- **课程讲义** [ANU Parallel Systems: GPU Memory Model and Management](<https://comp.anu.edu.au/courses/comp4300/assets/lectures/Lecture_GPUs_partIII.pdf>) — 查寄存器、shared memory 和全局内存的数据通路与访问代价。
- **工程教程** [Colfax: Mastering the Tensor Memory Accelerator](<https://research.colfax-intl.com/tutorial-hopper-tma/>) — 用张量描述符和共享内存示例解释异步搬运、同步以及布局选择。
- **工程教程** [CUDA C++ Best Practices Guide](<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>) — 官方指南。读有效带宽、访存合并、shared memory bank conflict 和 occupancy。
- **官方资料** [Nsight Compute Profiling Guide](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>) — 官方手册。查 metric、memory workload、roofline 和 warp stall 的分析方法。
