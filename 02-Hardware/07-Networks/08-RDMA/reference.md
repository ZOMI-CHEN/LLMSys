<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.8 RDMA 与 GPUDirect

**大纲范围**　Verbs、Queue Pair、Completion Queue、Memory Registration；Send/Recv、RDMA Read/Write、RoCEv2、GPUDirect RDMA；Zero-copy、地址映射与同步机制

**贯穿模型写作切入点**　记录 GPU buffer 的生产、注册、远端可见与消费顺序，再核算消息粒度。

## Queue Pair、Memory Registration、Read/Write

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [rdma-core: ibv_post_send](<https://man7.org/linux/man-pages/man3/ibv_post_send.3.html>) — 项目手册。核对 QP work request、SGE、RDMA read/write 与 completion。
- **官方资料** [rdma-core: ibv_reg_mr](<https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html>) — 项目手册。查注册内存的访问标志、lkey/rkey 与设备访问范围。

## RoCEv2、GPUDirect RDMA 与同步一致性

- **工程教程** [NVIDIA Cumulus: RDMA over Converged Ethernet](<https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/>) — 通过端口与队列示例理解 PFC、ECN、流量类别和计数器如何配合。
- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [IBTA: What’s New in Volumes 1 and 2, Release 2.1](<https://infinibandta.org/wp-content/uploads/2026/08/Whats-New-in-Vol.-1-and-2-Release-2.1-2026-07-31.pdf>) — 联盟发布材料。核对 InfiniBand 与 RoCE 的协议变更及所属卷。
- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。
