<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.4 Scale-Up 互联原理

**规划与性能分析**　从节点到机柜，按访问语义和故障域划分 Scale-Up 与 Scale-Out。追踪计算单元、互联控制器、PHY、交换芯片至远端内存的 Load/Store、原子操作和消息传递。区分内存序、内存一致性与缓存一致性，核对事务、传输和链路层的包开销、保序、重传与信用流控。以 TPU ICI、AMD Infinity Fabric、昇腾 HCCS 对比直连、Ring、Mesh、Torus 和无阻塞交换，估算二分带宽、链路竞争、通算重叠与网络内计算的扩展收益。

**大纲范围**　Load/Store、Atomic、Memory Mapping、Ordering、Cache Coherence；P2P、DMA、Remote Memory Access；Direct Connect、Full Mesh、Switch Fabric、Multi-plane、Credit-based Flow Control

**贯穿模型写作切入点**　把 Dense TP 和 MoE EP 放在紧耦合域内外，对比通信带宽、地址语义和故障影响范围。

## 地址、内存语义与 Fault Domain

- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。

[6.3 PCIe 与 CXL 互联架构](../03-PCIeCXL/section.qmd) 说明 PCIe/CXL 设备访问。专用协议见 [6.5 NVLink 与 NVSwitch](../05-NVLink/section.qmd) 和 [6.6 新型 Scale-Up 互联架构](../06-OpenScaleUp/section.qmd)。

[万卡集群案例](../11-OpticalInterconnect/section.qmd#facility) · []{#section-slide-downloads}[课件](../11-OpticalInterconnect/section.qmd#section-slide-downloads) · []{#本节视频}[视频](../11-OpticalInterconnect/section.qmd#本节视频)
