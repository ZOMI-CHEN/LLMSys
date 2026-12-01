<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.5 NVLink 与 NVSwitch

**大纲范围**　NVLink 协议与代际演进、NVLink-C2C、NVLink Fusion；NVSwitch 架构、GPU P2P、内存访问语义、全互联拓扑、NVLink SHARP 与带宽分析

**贯穿模型写作切入点**　估算两模型的 rank 映射与域内流量，核对带宽是链路、单 GPU 还是域级合计。

## NVLink 代际、GPU Domain 与链路带宽

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **官方资料** [NVIDIA NVLink and NVLink Switch](<https://www.nvidia.com/en-us/data-center/nvlink/>) — 官方规格。比较代际带宽、交换域，并核对单向与双向的口径。
- **官方资料** [NVIDIA GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>) — 官方规格。查 GPU、NVLink-C2C、机柜互联和计算托盘布局。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。

## NVSwitch 与拓扑瓶颈

- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **源码教程** [NCCL topology and tuning](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/topology-and-tuning.md>) — 官方源码文档。查 PCIe、NVLink、网络发现与算法、协议选择。
