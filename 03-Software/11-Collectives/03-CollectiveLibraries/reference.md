<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.3 集合通信库架构

**大纲范围**　以 NCCL 为例；Communicator、Topology Discovery、Channel、Collective Kernel、Transport；设备侧通信、CPU Proxy、通信 Buffer 与异步进度管理；算法与协议选择、通信执行流程；Scale-Up/Scale-Out 拓扑映射、分层通信与异构硬件适配

## NCCL 整体架构

**贯穿模型写作切入点**　沿 communicator 初始化到 collective enqueue 追踪两模型的 channel、transport 和 proxy 路径。

### Communicator、Channel、Collective Kernel 与 Bootstrap

- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **源码教程** [NCCL source code](<https://github.com/NVIDIA/nccl>) — 官方实现。对照 src/init、bootstrap、graph、transport、proxy 和 device。

### Transport 与 Proxy

- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **源码教程** [NCCL source code](<https://github.com/NVIDIA/nccl>) — 官方实现。对照 src/init、bootstrap、graph、transport、proxy 和 device。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。

## NCCL 算法与拓扑关系

**贯穿模型写作切入点**　扫多种消息、rank 和拓扑，记录选择的 channel、算法和有效带宽。

### PCIe/NVLink/网络拓扑发现

- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](<https://build.nvidia.com/playbooks/nccl>) — 用实际多节点拓扑、基准和失败处理步骤解释通信配置。
- **源码教程** [NCCL topology and tuning](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/topology-and-tuning.md>) — 官方源码文档。查 PCIe、NVLink、网络发现与算法、协议选择。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。

### Ring、Tree、PAT、NVLS 与消息规模

- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **官方资料** [NCCL Environment Variables](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>) — 官方文档。按软件版本查 Ring、Tree、PAT、NVLS、IB 和调试变量。
- **源码教程** [NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 官方实现。核对 algbw、busbw、消息扫点和多节点复现方式。

## XCCL 与异构通信

**贯穿模型写作切入点**　将相同 AllReduce 和点对点图分别映射到 GPU、NPU backend，记录 DMA 与 Host Staging。

### XCCL、NCCL 与异构 Backend

- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **官方资料** [PyTorch Distributed communication package](<https://docs.pytorch.org/docs/stable/distributed.html>) — 官方文档。查 process group、async work、P2P 及 NCCL/XCCL backend。
- **官方资料** [NVIDIA NCCL User Guide: Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>) — 官方文档。查 rank 顺序、输入输出布局与各 collective 的 buffer 语义。

### HCCL、RCCL 与 oneCCL

- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **官方资料** [Huawei HCCL API reference](<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/API/hcclapiref/hcclcpp_07_0001.html>) — 官方接口文档。定位通信组、集合原语和接口约束。
- **官方资料** [AMD RCCL documentation](<https://rocm.docs.amd.com/projects/rccl/en/latest/>) — 官方文档。核对 HIP 平台的集合原语和运行环境。
- **源码教程** [Intel oneCCL](<https://github.com/oneapi-src/oneCCL>) — 官方实现。查设备传输、collectives 与 host runtime。
