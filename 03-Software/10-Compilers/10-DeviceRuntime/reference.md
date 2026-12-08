<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.10 设备 Runtime

**大纲范围**　Driver、Firmware、Device Runtime；编译产物加载、输入输出绑定、Memory Allocator、Memory Pool；Stream、Event、Command Queue、Host-Device 交互、异步提交、执行开销与同步；算子正确性、数值一致性、执行时延与硬件利用率

**贯穿模型写作切入点**　把模型加载、allocator 峰值、stream 等待和单 kernel stall 做成两条对照时间线。

## Model Loading、Allocator、Stream 与 Event

- **技术博客** [PyTorch: Accelerating PyTorch with CUDA Graphs](<https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/>) — 用 capture 和 replay 示例说明 CPU launch 开销、静态地址与迭代速度。
- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [PyTorch CUDA semantics: CUDA Graphs](<https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs>) — 官方文档。查 capture、静态地址、replay 和 allocator pool。
- **官方资料** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 官方文档。查并行读写、resharding、异步保存和恢复接口。

## Nsight、Occupancy 与 Memory Stall

- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **工程教程** [NVIDIA: Getting Started with Deep Learning Performance](<https://docs.nvidia.com/deeplearning/performance/dl-performance-getting-started/index.html>) — 用逐步流程区分硬件特征、运算精度、矩阵形状和端到端性能。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。
- **官方资料** [Nsight Compute Profiling Guide](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>) — 官方手册。查 metric、memory workload、roofline 和 warp stall 的分析方法。
