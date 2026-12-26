<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.3 分布式存储与 AI I/O

**大纲范围**　从芯片、节点、超节点到数据中心的存储扩展；本地 NVMe SSD、CXL 内存扩展与池化；分布式文件系统、对象存储和 AI 存储集群；GPU、NIC 与存储设备之间的 I/O 路径。计划占全章 10%。

**贯穿模型写作切入点**　用同一份模型分片比较本地命中、跨节点读取和主机中转。标出每跳搬运的字节、各 GPU 共用的链路和最慢完成的 Rank。用池化内存扩充工作集时，另查处理器看到的地址范围与访问延迟。

## 节点与超节点的存储扩展

- **标准规范** [NVM Express specifications](<https://nvmexpress.org/specifications/>) — 对照本地 NVMe SSD 和 NVMe-oF 远端命名空间。把本地盘作为数据集缓存或检查点暂存层，标明节点故障会丢失哪些副本。
- **内核文档** [Linux Kernel: Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 从 Type 3 设备看主机如何访问扩展内存。沿 NUMA 拓扑检查谁能访问、路径多长、带宽由哪些核共享。
- **标准规范** [Compute Express Link Specifications](<https://computeexpresslink.org/cxl-specification/>) — 比较单机扩容与交换机下的内存池化，分开说明容量分配、跨主机共享和持久性。协议细节见 6.3。

## AI 存储集群与并行读取

- **技术报告** [Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](<https://arxiv.org/abs/2408.14158>) — 对照集群拓扑和 3FS 数据，画出计算节点、存储网络、存储节点、NIC 和 SSD。区分全网聚合吞吐与单个训练作业可用的带宽。
- **设计文档** [DeepSeek 3FS: Design Notes](<https://github.com/deepseek-ai/3FS/blob/main/docs/design_notes.md>) — 沿客户端定位文件、取得布局、并行读取分片的顺序，分开画元数据请求和 RDMA 数据流。保留这条读路径作为案例，略去选举、复制算法和文件系统内部实现。
- **官方资料** [Ceph Architecture](<https://docs.ceph.com/en/latest/architecture/>) — 对照 CephFS、对象网关和底层对象存储。用一批小样本与合并后的大对象比较请求数、读取放大和可并行度，不展开 RAID。
- **官方手册** [Lustre Operations Manual](<https://doc.lustre.org/lustre_manual.pdf>) — 对照条带布局与存储目标，检查多个 Rank 并发读取时是否集中在少数设备。

## GPUDirect Storage 与端到端带宽

**算例与配图**　并排画出 SSD → 主机缓冲 → GPU、本地 SSD → GPU、远端存储 → NIC → GPU 三条路径。假设 8 张卡各需 4 GB/s，若共用上行只能持续提供 24 GB/s，则平均每卡至多 3 GB/s。再加入本地缓存命中和读流量偏斜，找出最先等待的设备。

- **官方资料** [NVIDIA GPUDirect Storage Overview Guide](<https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>) — 对照 DMA 直达与兼容路径，核对 PCIe 拓扑、文件系统支持、对齐和回退条件。将 CPU 提交控制请求与主机内存中转数据区分开。
- **基准官网** [MLPerf Storage](<https://mlcommons.org/benchmarks/storage/>) — 将单节点结果扩展到多客户端，分别记录聚合吞吐、每卡有效读取量、尾延迟和加速器利用率。

## 关联章节

- [6.3 PCIe 与 CXL 互联架构](../../06-Networks/03-PCIeCXL/section.qmd)
- [7.4 训练数据与训练状态存储](../04-TrainingStorage/section.qmd)
- [8.8 集群硬件压测](../../08-Clusters/08-HardwareBenchmarks/section.qmd)
