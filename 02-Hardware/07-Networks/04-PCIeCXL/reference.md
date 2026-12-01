<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.4 PCIe 与 CXL

**大纲范围**　PCIe 5.0/6.0/7.0、Root Complex、Switch、TLP、FLIT Mode、P2P、地址映射；CXL.io、CXL.cache、CXL.mem、Memory Expansion、Memory Pooling；设备互联与内存一致性

## PCIe 与 GPU 设备互联

**贯穿模型写作切入点**　按 GPU→交换芯片→Root Complex→NIC 画路径，对照 DMA 与 P2P 时的访存边界。

### PCIe 5/6、Root Complex 与 Switch

- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **标准规范** [PCI-SIG PCI Express 6.0 specification](<https://pcisig.com/pci-express-6.0-specification>) — 标准发布。查 FLIT、PAM4、速率以及代际差异。

### P2P、DMA 与 GPU-NIC Affinity

- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。

## CXL 与内存互联

**贯穿模型写作切入点**　构造 host 侧权重和 KV 层，标明池化容量、可见域、访问时延与一致性。

### CXL.io、CXL.cache 与 CXL.mem

- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及主机可见性。
- **技术博客** [CXL Consortium: Making Memories at Hyperscale](<https://computeexpresslink.org/blog/making-memories-at-hyperscale-with-cxl-webinar-qa-recap-3236/>) — 看联盟技术答疑如何区分容量扩展、池化及实际部署边界。
- **标准规范** [UCIe specifications](<https://www.uciexpress.org/specifications>) — 官方规范。看 die-to-die PHY、协议与封装选项。
- **标准规范** [Compute Express Link specifications](<https://computeexpresslink.org/cxl-specification/>) — 联盟规范。读 CXL.io/cache/mem、Type 3、池化及一致性模型。

### Type 3、Memory Pooling 与 Cache Coherence

- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及主机可见性。
- **技术博客** [CXL Consortium: Making Memories at Hyperscale](<https://computeexpresslink.org/blog/making-memories-at-hyperscale-with-cxl-webinar-qa-recap-3236/>) — 看联盟技术答疑如何区分容量扩展、池化及实际部署边界。
- **标准规范** [Compute Express Link specifications](<https://computeexpresslink.org/cxl-specification/>) — 联盟规范。读 CXL.io/cache/mem、Type 3、池化及一致性模型。
- **官方资料** [Linux NUMA Memory Policy](<https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>) — 内核文档。理解进程、VMA 与 NUMA 节点的内存策略。
