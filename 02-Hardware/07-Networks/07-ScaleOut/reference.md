<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.7 Scale-Out 网络架构

**大纲范围**　InfiniBand、Ethernet、网络协议栈；Leaf-Spine、Clos、Fat-Tree、Dragonfly、Torus；Oversubscription、Rail-optimized Architecture、网络拓扑与流量组织

## InfiniBand 与以太网

**贯穿模型写作切入点**　对照训练集合通信与推理 KV 传输，分别比较协议、拥塞控制、管理与网络成本。

### InfiniBand、NIC 与 Switch

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [IBTA: What’s New in Volumes 1 and 2, Release 2.1](<https://infinibandta.org/wp-content/uploads/2026/08/Whats-New-in-Vol.-1-and-2-Release-2.1-2026-07-31.pdf>) — 联盟发布材料。核对 InfiniBand 与 RoCE 的协议变更及所属卷。
- **官方资料** [NVIDIA SHARP documentation](<https://networking-docs.nvidia.com/sharpum/3130/nvidia-sharp-installation>) — 官方文档。查交换机归约、组管理和版本条件。

### Ethernet、UEC 与 Scale-Out

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **标准规范** [Ultra Ethernet Consortium specifications](<https://ultraethernet.org/specification-history/>) — 联盟规范。定位传输、拥塞控制、乱序与多路径。
- **论文** [Congestion Control for Large-Scale RDMA Deployments](<https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/>) — 原始论文。读 PFC、ECN、CNP、速率收敛和部署数据。

## 网络拓扑与流量组织

**贯穿模型写作切入点**　把相同流量矩阵映射到不同拓扑，测算热点、跳数和 oversubscription。

### Fat-Tree、Clos 与 Spine-Leaf

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **论文** [A Scalable, Commodity Data Center Network Architecture](<https://cseweb.ucsd.edu/~vahdat/papers/sigcomm08.pdf>) — 原始论文。读 Fat-Tree、路径多样性与二分带宽。
- **论文** [Jupiter Evolving: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking](<https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/>) — 原始论文。看从 Clos 演进到光电混合拓扑的容量与重构条件。

### Dragonfly、Torus 与 Mesh

- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **论文** [Technology-Driven, Highly-Scalable Dragonfly Topology](<https://doi.org/10.1109/ISCA.2008.19>) — 原始论文。看组内与全局链路及自适应路由。
- **源码教程** [BookSim 2.0: A Cycle-Accurate Interconnection Network Simulator](<https://github.com/booksim/booksim2>) — 原始实现。通过配置比较 mesh、torus、流控与路由。
