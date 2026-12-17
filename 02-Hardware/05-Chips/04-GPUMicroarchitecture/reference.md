<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.4 GPU 微架构

## PLAN V2

追踪一个 Warp 的 FP32 FMA 与 BF16 矩阵乘加。以同一笔操作的源寄存器、发射条件、计算量、结果归属和下一次可用时刻为主线。将程序可见语义、公开 SM 框图、特定芯片微基准和教学等效结构分开。5.1 处理模型形状，5.2 处理格式，5.3 处理并行范式，5.5 处理跨 SM 互联。分块与波次只用于限定实验边界。视频 Patch 和 Online Softmax 的展开推导不在本节重复。

|章节与三级标题|追踪对象与定量检查|图与实验|
|---|---|---|
|5.4.1 SM 与指令执行微架构。SM Partition 与执行单元、Warp 调度与指令流水线|从 vector_fma 到加载、FFMA、写回。看 Active / Eligible / Issued 怎样分离，区分取指、寄存器就绪和执行端口可用|[线程](images/threads.png)、[GH100](images/gh100.png)、[Hopper SM](images/sm.png)、[前端与分区](images/partition.png)、[发射时序](images/issue.png)|
|5.4.2 CUDA Core 与操作数供给。CUDA Core 与浮点乘加、Register File 与 Operand Collector|一次舍入与两次舍入，依赖与独立累加。每 Warp 384 B 读、128 B 写、64 FLOPs，分清容量、Bank、端口和转发|[浮点路径](images/fma.png)、[寄存器仲裁](images/collector.png)、[ILP](labs/lab.html?ilp)、[驻留](labs/lab.html?occ)|
|5.4.3 Tensor Core 计算原理。从标量 FMA 到矩阵 MMA、矩阵乘法阵列与部分和累加|4×4×4、64 MAC、行列复用、部分积对齐、归约与跨轮累加。等效图不指定物理乘法器数量或布线|[矩阵](images/matrix.png)、[阵列](images/array.png)、[点积](images/dot.png)、[并行流水](images/reduce.png)|
|5.4.4 Tensor Core 指令与线程映射。WMMA、MMA 与机器指令、LDMATRIX、Fragment 与寄存器布局|API 与指令区分。固定 BF16 m16n8k16，追踪 D[9,5]、k=12 和完整 16 项。地址提供者与寄存器接收者分开|[层次](images/tiles.png)、[A](images/mma-A.png)、[B](images/mma-B.png)、[C/D](images/mma-C.png)、[装载](images/ldmatrix.png)、[布局](images/layout.png)、[Lane](labs/lab.html?lane)、[Bank](labs/lab.html?stride)|
|5.4.5 Tensor Core 微架构演进。Volta、Turing 与 Ampere、Hopper 与 Blackwell|五代计算组织，4096 FLOPs / 1792 B。Warpgroup 复用与描述符，64 KiB 累加器，TMEM 列分配及 CTA 对|[早期分区](images/early.png)、[异步搬运](images/copy.png)、[三代路径](images/generations.png)、[TMEM](images/tmem.png)|
|5.4.6 异步执行与微架构性能。TMA、WGMMA 与异步流水线、指令延迟、吞吐与执行瓶颈|缓冲槽最后一个读者，CUTLASS 两类屏障，FlashAttention-3。固定指令总量，比较 MMA 依赖链与 ILP、Warp 饱和|[TMA](images/tma.png)、[双向同步](images/barrier.png)、[时序](images/async.png)、[Pingpong](images/pingpong.png)、[流水](labs/lab.html?pipe)、[饱和](labs/lab.html?mma)、[CUDA](labs/bench.cu)|

## 资料与原图映射

- ZOMI 团队 AISystem [SIMD & SIMT 与芯片架构](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/02SIMTSIMD.md)，02SIMT_SIMD09、06 重新绘制，保留线程下标、指令缓冲、记分牌与操作数收集。[许可](images/AISystem-LICENSE.txt)。
- [Tensor Core 基本原理](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/01BasicTC.html)，01BasicTC06、08 追踪输入格式、乘积和累加器。[Tensor Core 架构演进](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/02HistoryTC.html)，02HistoryTC03–09 依次核对 SM、Sub-Core、分发与寄存器供给、访存层次、异步路径和复用。[Tensor Core 深度剖析](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/03DeepTC.html)，03DeepTC01–02、05–08 参考矩阵展开和错峰时序。使用 Draw.io 重绘教学模型，保留出处。FFMA 按浮点融合乘加解释，图示周期、内部连线和寄存器 Bank 数不跨代推定。
- NVIDIA [Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) Figure 3、4，整芯片与执行分区。[Volta](https://docs.nvidia.com/cuda/volta-tuning-guide/)、[Turing](https://docs.nvidia.com/cuda/turing-tuning-guide/)、[Ampere](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)、[Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/) 核对硬件代际、执行组织、共享容量。
- NVIDIA [Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/)、[CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) §3.1.1、[CUDA C++ Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html) Warp Matrix Functions。核对 FMA、官方反汇编样例与 WMMA 对齐。Jia 等 [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](https://arxiv.org/pdf/1804.06826) §3.5、Fig. 3.8 只支持 V100 寄存器冲突观察。
- [PTX ISA 8.7](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html) Fig. 78、80、82 原图，逐元素核对 .f16/.bf16 的 m16n8k16 及 ldmatrix 行地址。另查 [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) wgmma、tcgen05 和 [CUTLASS 4.8.1](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/tcgen05_programming.html) 的 TMEM 布局。
- [Colfax TMA](https://research.colfax-intl.com/tutorial-hopper-tma/)、[CUTLASS 3.5.1](https://raw.githubusercontent.com/NVIDIA/cutlass/v3.5.1/include/cutlass/pipeline/sm90_pipeline.hpp) PipelineTmaAsync、[FlashAttention-3](https://tridao.me/blog/2024/flash3/) Pingpong 时序。按生产者、消费者、最后使用者检查每轮的槽位所有权。
- Sun 等 [Dissecting Tensor Cores via Microbenchmarks: Latency, Throughput and Numeric Behaviors](https://arxiv.org/pdf/2206.02874) Fig. 4、6 和 §5 的 BF16 A100 数据。实验分开记录单 CTA 的时钟差与整卡事件吞吐。[Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 联合核查 SchedulerStats、Occupancy、WarpStateStats。没有 CUDA 实测环境时，代码、教学模型和论文记录分别标注。
