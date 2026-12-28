<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.4 AI 服务器 & 机柜结构

**大纲范围**　CPU、GPU/NPU、NIC、DPU；Host 与NPU协同、PCIe Root Complex、PCIe Switch、NUMA、GPU-NIC Affinity；Host DRAM、SOCAMM、CXL Memory Expansion；硬件拓扑、Host 内存路径与数据通路

## GPU 服务器硬件与 IO

**贯穿模型写作切入点**　画 GPU→NIC 的 PCIe 路径，并用拓扑和 NUMA 配置解释 RDMA 对两类负载的影响。

### CPU、GPU、NIC、DPU 与 PCIe Switch

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [NVIDIA HGX](<https://www.nvidia.com/en-us/data-center/hgx/>) — 厂商规格。把板级平台和机柜级系统纳入同一拓扑比较。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。
- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。

### NUMA 与 GPU-NIC Affinity

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [Linux NUMA Memory Policy](<https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>) — 内核文档。理解进程、VMA 与 NUMA 节点的内存策略。
- **官方资料** [Kubernetes Topology Manager](<https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>) — 官方文档。查看 CPU 和设备的 NUMA 拓扑对齐。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。

## 服务器内存与扩展

**贯穿模型写作切入点**　按权重和 KV 卸载量估算 host 内存容量、局部性和总线读取下限。

### Host DRAM、SOCAMM 与 NUMA

- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及Host可见性。
- **技术博客** [CXL Consortium: Making Memories at Hyperscale](<https://computeexpresslink.org/blog/making-memories-at-hyperscale-with-cxl-webinar-qa-recap-3236/>) — 看联盟技术答疑如何区分容量扩展、池化及实际部署边界。
- **官方资料** [Micron SOCAMM2](<https://www.micron.com/products/memory/lpddr-modules/socamm>) — 厂商资料。查小型低功耗服务器内存模块的用途和规格。
- **官方资料** [Linux NUMA Memory Policy](<https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>) — 内核文档。理解进程、VMA 与 NUMA 节点的内存策略。

### CXL Memory Expansion 与容量

- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及Host可见性。
- **技术博客** [CXL Consortium: Making Memories at Hyperscale](<https://computeexpresslink.org/blog/making-memories-at-hyperscale-with-cxl-webinar-qa-recap-3236/>) — 看联盟技术答疑如何区分容量扩展、池化及实际部署边界。
- **官方资料** [Linux NUMA Memory Policy](<https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>) — 内核文档。理解进程、VMA 与 NUMA 节点的内存策略。
- **标准规范** [Compute Express Link specifications](<https://computeexpresslink.org/cxl-specification/>) — 联盟规范。读 CXL.io/cache/mem、Type 3、池化及一致性模型。
