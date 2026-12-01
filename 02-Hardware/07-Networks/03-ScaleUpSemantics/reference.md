<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.3 Scale-Up 架构与语义

**大纲范围**　Load/Store、Atomic、Memory Mapping、Ordering、Cache Coherence；P2P、DMA、Remote Memory Access；Direct Connect、Full Mesh、Switch Fabric、Multi-plane、Credit-based Flow Control

**贯穿模型写作切入点**　把 Dense TP 和 MoE EP 放在紧耦合域内外，对比通信带宽、地址语义和故障影响范围。

## NVLink Domain 与 GPU 互联域

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。
- **官方资料** [NVIDIA GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>) — 官方规格。查 GPU、NVLink-C2C、机柜互联和计算托盘布局。
- **官方资料** [NVIDIA NVLink and NVLink Switch](<https://www.nvidia.com/en-us/data-center/nvlink/>) — 官方规格。比较代际带宽、交换域，并核对单向与双向的口径。

## 地址、内存语义与 Fault Domain

- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **官方资料** [UALink Consortium specifications](<https://ualinkconsortium.org/specification/>) — 联盟白皮书。读 memory semantics、交换端口和协议层。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。
