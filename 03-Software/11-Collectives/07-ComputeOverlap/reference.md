<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.7 通算融合与通信优化

**大纲范围**　Async Collective、Stream/Event、Gradient Overlap；Dispatch/Compute/Combine Pipeline、GEMM-Collective Fusion、Tile-level Overlap；通信编译、Triton-distributed、TileLink；计算与通信资源竞争、联合调度与融合优化

## 通信与计算重叠

**贯穿模型写作切入点**　对齐两个模型的计算、通信 stream，用时间线判断重叠后是否仍在关键路径上。

### CUDA Stream、Async Collective 与 Gradient Bucket

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异 Step 据移动章节查 CUDA 语义。
- **官方资料** [PyTorch Distributed communication package](<https://docs.pytorch.org/docs/stable/distributed.html>) — 官方文档。查 process group、async work、P2P 及 NCCL/XCCL backend。
- **官方资料** [PyTorch DistributedDataParallel design note](<https://docs.pytorch.org/docs/stable/notes/ddp.html>) — 官方设计笔记。查 gradient bucket、reducer hook 与 allreduce 顺序。

### GEMM-Collective Fusion 与 Overlap

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **源码教程** [DeepSeek DualPipe](<https://github.com/deepseek-ai/DualPipe>) — 官方实现。查双向 pipeline 与通算重叠次序。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。

## 网络内归约与通信卸载

**贯穿模型写作切入点**　对比设备侧与交换侧归约占用的 SM、链路和中间 buffer。

### NVLink SHARP 与 NVLS

- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **官方资料** [NCCL Environment Variables](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>) — 官方文档。按软件版本查 Ring、Tree、PAT、NVLS、IB 和调试变量。
- **官方资料** [NVIDIA NVLink and NVLink Switch](<https://www.nvidia.com/en-us/data-center/nvlink/>) — 官方规格。比较代际带宽、交换域，并核对单向与双向的口径。

### InfiniBand SHARP、Network Offload 与 SM 竞争

- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **官方资料** [NVIDIA SHARP documentation](<https://networking-docs.nvidia.com/sharpum/3130/nvidia-sharp-installation>) — 官方文档。查交换机归约、组管理和版本条件。
- **论文** [SHARP: A Hardware Architecture for Efficient Data Reduction](<https://xplorestaging.ieee.org/document/7830486>) — 原始论文。理解网络内归约树、流水和规模约束。
