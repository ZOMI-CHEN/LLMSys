<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.11 网络传输与拥塞控制

**大纲范围**　流量控制：PFC；拥塞反馈与控制：ECN、DCQCN、TIMELY、HPCC、Swift；负载均衡：ECMP、Adaptive Routing、Packet Spraying；Ultra Ethernet、UET、多路径传输与拥塞遥测

**贯穿模型写作切入点**　模拟专家倾斜造成的 incast，用链路计数器结合 QP 尾延迟对照控制策略。

## PFC、ECN、DCQCN、ECMP 与 Incast

- **工程教程** [NVIDIA Cumulus: RDMA over Converged Ethernet](<https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/>) — 通过端口与队列示例理解 PFC、ECN、流量类别和计数器如何配合。
- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **论文** [Congestion Control for Large-Scale RDMA Deployments](<https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/>) — 原始论文。读 PFC、ECN、CNP、速率收敛和部署数据。
- **标准规范** [Ultra Ethernet Consortium specifications](<https://ultraethernet.org/specification-history/>) — 联盟规范。定位传输、拥塞控制、乱序与多路径。

## TIMELY、HPCC 与 Swift

- **工程教程** [NVIDIA Cumulus: RDMA over Converged Ethernet](<https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/>) — 通过端口与队列示例理解 PFC、ECN、流量类别和计数器如何配合。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **论文** [TIMELY: RTT-based Congestion Control for the Datacenter](<https://research.google/pubs/timely-rtt-based-congestion-control-for-the-datacenter/>) — 原始论文。定位 RTT 梯度和速率反馈。
- **论文** [HPCC: High Precision Congestion Control](<https://networks.cs.northwestern.edu/CS497-s22/papers/sigcomm19-hpcc.pdf>) — 原始论文。看 INT 遥测如何辅助链路速率调整。
- **论文** [Swift: Delay is Simple and Effective for Congestion Control in the Datacenter](<https://research.google/pubs/swift-delay-is-simple-and-effective-for-congestion-control-in-the-datacenter/>) — 原始论文。看端到端延迟分解及目标延迟参数。
