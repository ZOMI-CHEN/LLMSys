<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.2 集合通信原语与算法

**大纲范围**　通信原语：AllReduce、AllGather、ReduceScatter、All-to-All/Alltoallv、Broadcast、Send/Recv；通信算法：Ring、Tree、Recursive Doubling、Hierarchical Collective；消息分块、算法复杂度与通信效率

## 集合通信基础原语

**贯穿模型写作切入点**　以 Dense TP 激活和 MoE token 为例，画每种 collective 执行前后的 rank 布局。

### AllReduce、AllGather、ReduceScatter 与 Broadcast

- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **官方资料** [NVIDIA NCCL User Guide: Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>) — 官方文档。查 rank 顺序、输入输出布局与各 collective 的 buffer 语义。

### All-to-All 与 Send/Recv

- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **标准规范** [MPI 4.1: Collective Communication](<https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node113.htm>) — 标准。查 world/group/rank、collective 和可变长集合接口。
- **官方资料** [PyTorch Distributed communication package](<https://docs.pytorch.org/docs/stable/distributed.html>) — 官方文档。查 process group、async work、P2P 及 NCCL/XCCL backend。

## 集合通信算法

**贯穿模型写作切入点**　为小 Batch延迟和大梯度带宽分别比较树、链和分层算法的传输轮数及字节。

### Ring、Tree 与 Double Binary Tree

- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **技术博客** [Massively Scale Your Deep Learning Training with NCCL 2.4](<https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>) — 工程文章。查 double binary tree 的带宽和延迟推导。
- **源码教程** [NCCL topology and tuning](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/topology-and-tuning.md>) — 官方源码文档。查 PCIe、NVLink、网络发现与算法、协议选择。

### Recursive Doubling、RHD 与 Hierarchical Collective

- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **论文** [Optimization of Collective Reduction Operations](<https://fs.hlrs.de/projects/rabenseifner/publ/myreduce_iccs2004_2long.pdf>) — 原始论文。读 recursive halving/doubling 与短长消息的算法权衡。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。
