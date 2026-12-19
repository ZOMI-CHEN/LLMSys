<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.8 InfiniBand 与 AI Ethernet

**规划与性能分析**　沿 HCA、Switch、Subnet Manager 比较 InfiniBand 分层、Virtual Lane、Service Level、信用流控、路由、QoS、HDR/NDR/XDR、Quantum 与 SHARP。对照 Ethernet 二三层转发、TCP/IP、RoCEv2、无损以太网、Spectrum-X、Broadcom、中国移动 GSE 和 UEC/UET 的 Scale-Out 方案。按训练与 MoE 流量比较传输语义、可靠性、端网协同、多路径、拥塞反馈、有效带宽、时延、规模与成本。执行通路见 6.9，交换与拥塞机制见 6.10。

**大纲范围**　InfiniBand、Ethernet、网络协议栈、Ultra Ethernet、UET、多路径传输与拥塞遥测。

## InfiniBand 与以太网

**贯穿模型写作切入点**　对照训练集合通信与推理 KV 传输，分别比较协议、拥塞控制、管理与网络成本。

### InfiniBand、NIC 与 Switch

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [IBTA: What’s New in Volumes 1 and 2, Release 2.1](<https://infinibandta.org/wp-content/uploads/2026/08/Whats-New-in-Vol.-1-and-2-Release-2.1-2026-07-31.pdf>) — 联盟发布材料。核对 InfiniBand 与 RoCE 的协议变更及所属卷。
- **官方资料** [NVIDIA SHARP documentation](<https://networking-docs.nvidia.com/sharpum/3130/nvidia-sharp-installation>) — 官方文档。查交换机归约、组管理和版本条件。

### Ethernet、UEC 与 Scale-Out

- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **标准规范** [Ultra Ethernet Consortium specifications](<https://ultraethernet.org/specification-history/>) — 联盟规范。定位传输、拥塞控制、乱序与多路径。
- **论文** [Congestion Control for Large-Scale RDMA Deployments](<https://www.microsoft.com/en-us/research/publication/congestion-control-for-large-scale-rdma-deployments/>) — 原始论文。读 PFC、ECN、CNP、速率收敛和部署数据。
- **工程教程** [NVIDIA Cumulus: RDMA over Converged Ethernet](<https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/>) — 通过端口与队列示例理解 PFC、ECN、流量类别和计数器如何配合。
