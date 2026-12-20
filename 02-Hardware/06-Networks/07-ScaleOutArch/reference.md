<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.7 Scale-Out 网络架构

**规划与性能分析**　从节点与超节点的 Leaf、Spine、Super-Spine 端口推导千卡、万卡以上的跳数、直径、二分带宽、超额订阅和全互联条件。比较 Rail-Optimized、Rail-Only、Multi-Rail 与多平面的故障隔离，映射 Dense 训练、MoE 动态流量和分离推理，核算实际带宽与扩展效率。

**大纲范围**　Leaf-Spine、Clos、Fat-Tree、Dragonfly、Torus；Oversubscription、Rail-optimized Architecture、网络拓扑与流量组织

## 网络拓扑与流量组织

**贯穿模型写作切入点**　把相同流量矩阵映射到不同拓扑，测算热点、跳数和 oversubscription。

### Fat-Tree、Clos 与 Spine-Leaf

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **论文** [A Scalable, Commodity Data Center Network Architecture](<https://cseweb.ucsd.edu/~vahdat/papers/sigcomm08.pdf>) — 原始论文。读 Fat-Tree、路径多样性与二分带宽。
- **论文** [Jupiter Evolving: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking](<https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/>) — 原始论文。看从 Clos 演进到光电混合拓扑的容量与重构条件。

### Dragonfly、Torus 与 Mesh

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **论文** [Technology-Driven, Highly-Scalable Dragonfly Topology](<https://doi.org/10.1109/ISCA.2008.19>) — 原始论文。看组内与全局链路及自适应路由。
- **源码教程** [BookSim 2.0: A Cycle-Accurate Interconnection Network Simulator](<https://github.com/booksim/booksim2>) — 原始实现。通过配置比较 mesh、torus、流控与路由。

## 性能分析资料

- **工程教程** [NVIDIA: Set Up NCCL for Multi-Node GPU Communication](<https://build.nvidia.com/playbooks/nccl>) — 用实际多节点拓扑、基准和失败处理步骤解释通信配置。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。
