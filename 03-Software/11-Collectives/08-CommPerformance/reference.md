<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.8 通信性能分析

**大纲范围**　50B Dense、500B-A40 MoE；训练与推理通信量、Scale-Up/Scale-Out 带宽需求、超节点拓扑映射；NCCL Tests、有效带宽、暴露通信时间、通算重叠效率；通信瓶颈与硬件配置优化

**贯穿模型写作切入点**　按域内和跨机分别测 algbw/busbw，记录失败时间线和 rank 身份。

## P2P、SHM、NET、IB/RoCE 与 GPUDirect

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](<https://build.nvidia.com/playbooks/nccl>) — 用实际多节点拓扑、基准和失败处理步骤解释通信配置。
- **官方资料** [NCCL Environment Variables](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>) — 官方文档。按软件版本查 Ring、Tree、PAT、NVLS、IB 和调试变量。
- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。

## NCCL Tests 与 Timeout/Hang

- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](<https://build.nvidia.com/playbooks/nccl>) — 用实际多节点拓扑、基准和失败处理步骤解释通信配置。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **源码教程** [NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 官方实现。核对 algbw、busbw、消息扫点和多节点复现方式。
- **官方资料** [PyTorch Distributed communication package](<https://docs.pytorch.org/docs/stable/distributed.html>) — 官方文档。查 process group、async work、P2P 及 NCCL/XCCL backend。
