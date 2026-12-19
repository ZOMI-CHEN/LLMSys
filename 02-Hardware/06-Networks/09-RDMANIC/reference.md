<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.9 RDMA 与网卡架构

**规划与性能分析**　沿 CPU、GPU/NPU、PCIe、NIC 追踪请求从 Work Queue 到 Completion Queue 的执行，核对注册、地址转换和保护。对照 DMA、Transport、Packet Engine 的缓存与队列，比较 NIC、SmartNIC、SuperNIC、DPU 的计算、协议与搬运卸载。用 RDMA Benchmark 对照 GPUDirect 与Host中转的时延、带宽和 CPU 开销，Verbs 仅作路径索引。

**大纲范围**　Verbs、Queue Pair、Completion Queue、Memory Registration；Send/Recv、RDMA Read/Write、RoCEv2、GPUDirect RDMA；Zero-copy、地址映射与同步机制

**贯穿模型写作切入点**　记录 GPU buffer 的生产、注册、远端可见与消费顺序，再核算消息粒度。

## Queue Pair、Memory Registration、Read/Write

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [rdma-core: ibv_post_send](<https://man7.org/linux/man-pages/man3/ibv_post_send.3.html>) — 项目手册。核对 QP work request、SGE、RDMA read/write 与 completion。
- **官方资料** [rdma-core: ibv_reg_mr](<https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html>) — 项目手册。查注册内存的访问标志、lkey/rkey 与设备访问范围。

## RoCEv2、GPUDirect RDMA 与同步一致性

- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。

## 网卡架构与卸载

**大纲范围**　NIC、SmartNIC、DPU、IPU；硬件架构：DMA Engine、RDMA Engine、Programmable Core、Queue Manager；数据处理：Packet Processing、Transport Offload、Storage Offload；基础设施卸载、异构数据移动与超节点协同；ConnectX、BlueField、Pensando

**贯穿模型写作切入点**　测定小消息与大型梯度归约的卸载收益，同时核算 DPU 与 host 侧额外开销。

## BlueField、SmartNIC 与 Network Offload

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [NVIDIA BlueField DPU documentation](<https://www.nvidia.com/en-us/networking/products/data-processing-unit/>) — 官方手册。查 host/DPU 模式、网卡卸载和管理数据通路。

## In-Network Reduction 与 SHARP

- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **原理教程** [NVIDIA NCCL Architecture Walkthrough](<https://github.com/NVIDIA/nccl/blob/master/docs/contrib/architecture/learning/en/architecture.md>) — 跟源码作者梳理 communicator、channel、host 控制路径和 GPU 执行层。
- **官方资料** [NVIDIA SHARP documentation](<https://networking-docs.nvidia.com/sharpum/3130/nvidia-sharp-installation>) — 官方文档。查交换机归约、组管理和版本条件。
- **论文** [SHARP: A Hardware Architecture for Efficient Data Reduction](<https://xplorestaging.ieee.org/document/7830486>) — 原始论文。理解网络内归约树、流水和规模约束。

## 性能分析资料

- [8.8 集群硬件压测](../../08-Clusters/08-HardwareBenchmarks/reference.md)
