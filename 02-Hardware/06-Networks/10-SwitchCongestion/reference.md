<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.10 网络交换与拥塞控制

**规划与性能分析**　沿 Parser、Lookup、Crossbar、Shared Buffer、VOQ 和出口调度追踪报文，比较 Quantum、Spectrum 与 Tomahawk 的转发路径。用 MoE All-to-All 的 Incast、Microburst、Hotspot 解释出口竞争、队头阻塞与尾时延。结合信用流控、PFC、ECN、重传、速率反馈与多路径，按端口核对实际吞吐。

**大纲范围**　Switch ASIC、Ingress/Egress Pipeline、Switch Fabric；Packet Buffer、VOQ、Head-of-Line Blocking；Store-and-Forward、Cut-through Switching；Port Radix、Switching Capacity；SHARP、In-Network Computing

**大纲范围**　流量控制：PFC；拥塞反馈与控制：ECN、DCQCN、TIMELY、HPCC、Swift；负载均衡：ECMP、Adaptive Routing、Packet Spraying

**贯穿模型写作切入点**　模拟专家倾斜造成的 incast，用链路计数器结合 QP 尾延迟对照控制策略。

## PFC、ECN、DCQCN、ECMP 与 Incast

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **论文** [Congestion Control for Large-Scale RDMA Deployments](<https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/>) — 原始论文。读 PFC、ECN、CNP、速率收敛和部署数据。

## TIMELY、HPCC 与 Swift

- **论文** [TIMELY: RTT-based Congestion Control for the Datacenter](<https://research.google/pubs/timely-rtt-based-congestion-control-for-the-datacenter/>) — 原始论文。定位 RTT 梯度和速率反馈。
- **论文** [HPCC: High Precision Congestion Control](<https://networks.cs.northwestern.edu/CS497-s22/papers/sigcomm19-hpcc.pdf>) — 原始论文。看 INT 遥测如何辅助链路速率调整。
- **论文** [Swift: Delay is Simple and Effective for Congestion Control in the Datacenter](<https://research.google/pubs/swift-delay-is-simple-and-effective-for-congestion-control-in-the-datacenter/>) — 原始论文。看端到端延迟分解及目标延迟参数。

## 关联章节

- [6.4 Scale-Up 互联原理](../04-ScaleUpArchitecture/section.qmd)
- [6.7 Scale-Out 网络架构](../07-ScaleOut/reference.md)
- [10.7 通算融合与通信优化](../../../03-Software/10-Collectives/07-ComputeOverlap/reference.md)

**贯穿模型写作切入点**　把 collective 的慢 rank 与其 NIC、端口计数器和拥塞拓扑对应，交叉验证瓶颈。

## 性能分析资料

- **官方资料** [Linux kernel ethtool netlink interface](<https://docs.kernel.org/networking/ethtool-netlink.html>) — 内核文档。查链路、暂停帧和统计接口，联动硬件计数器诊断。
- [8.8 集群硬件压测](../../08-Clusters/08-HardwareBenchmarks/reference.md)
