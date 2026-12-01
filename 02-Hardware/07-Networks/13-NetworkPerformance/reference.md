<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.13 网络性能分析

**大纲范围**　P2P Bandwidth/Latency、RDMA Benchmark、链路利用率、Port Counter、ECN/PFC、重传与拥塞热点；50B Dense、500B-A40 MoE 的 TP/EP/DP/PP 通信需求、Scale-Up 域配置、Scale-Out 带宽、拓扑映射与网络瓶颈

**贯穿模型写作切入点**　把 collective 的慢 rank 与其 NIC、端口计数器和拥塞拓扑对应，交叉验证瓶颈。

## 链路利用率、Port Counter、ECN/PFC 与重传

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](<https://build.nvidia.com/playbooks/nccl>) — 用实际多节点拓扑、基准和失败处理步骤解释通信配置。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [Linux kernel ethtool netlink interface](<https://docs.kernel.org/networking/ethtool-netlink.html>) — 内核文档。查链路、暂停帧和统计接口，联动硬件计数器诊断。
- **论文** [Congestion Control for Large-Scale RDMA Deployments](<https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/>) — 原始论文。读 PFC、ECN、CNP、速率收敛和部署数据。

## 拥塞热点与拓扑映射

- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](<https://build.nvidia.com/playbooks/nccl>) — 用实际多节点拓扑、基准和失败处理步骤解释通信配置。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。
- **源码教程** [NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 官方实现。核对 algbw、busbw、消息扫点和多节点复现方式。

## 关联章节

- [1.5 评价指标与性能建模](../../../01-Foundations/01-SystemOverview/05-PerformanceModel/reference.md)
- [9.8 集群硬件压测](../../09-Clusters/08-HardwareBenchmarks/reference.md)
- [11.8 通信性能分析](../../../03-Software/11-Collectives/08-CommPerformance/reference.md)
