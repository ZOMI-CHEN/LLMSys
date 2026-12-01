<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.4 分布式存储与 IO

**大纲范围**　Block/File/Object Storage、Metadata、Striping、Replication、Erasure Coding；Lustre、Ceph、DeepSeek 3FS；Direct IO、Async IO、DMA、GPUDirect Storage、NVMe-oF；存储网络与端到端数据通路

## 分布式文件系统原理

**贯穿模型写作切入点**　用模型 checkpoint 分片对比对象和文件接口，记录元数据压力、复制或 EC 放大。

### Block、File、Object 与 POSIX

- **课程** [MIT 6.5840: Distributed Systems](<https://pdos.csail.mit.edu/6.824/schedule.html>) — 从文件系统、复制、一致性讲次查原理与课程笔记。
- **课程讲义** [MIT 6.824: Google File System Notes](<https://pdos.csail.mit.edu/6.824/notes/l-gfs.txt>) — 用具体故障场景讨论大文件、元数据与 chunk 副本，以及写入一致性。
- **论文** [The Google File System](<https://research.google/pubs/the-google-file-system/>) — 原始论文。看元数据服务、chunk、复制和一致性模型。
- **官方资料** [Ceph Architecture](<https://docs.ceph.com/en/latest/architecture/>) — 官方文档。看 RADOS、CRUSH、复制、纠删码与 CephFS 元数据。
- **官方资料** [Amazon S3 data consistency model](<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html#ConsistencyModel>) — 官方文档。查对象级一致性、更新语义和限制。

### Metadata、Striping、Replication 与 Erasure Coding

- **课程讲义** [MIT 6.824: Google File System Notes](<https://pdos.csail.mit.edu/6.824/notes/l-gfs.txt>) — 用具体故障场景讨论大文件、元数据与 chunk 副本，以及写入一致性。
- **课程** [MIT 6.5840: Distributed Systems](<https://pdos.csail.mit.edu/6.824/schedule.html>) — 从文件系统、复制、一致性讲次查原理与课程笔记。
- **官方资料** [Lustre Operations Manual](<https://doc.lustre.org/lustre_manual.pdf>) — 官方手册。查 MDS/OSS、file striping、LNet 和性能参数。
- **官方资料** [Ceph Architecture](<https://docs.ceph.com/en/latest/architecture/>) — 官方文档。看 RADOS、CRUSH、复制、纠删码与 CephFS 元数据。

## HPC 与云原生存储

**贯穿模型写作切入点**　以并发 rank 保存相同大小 checkpoint，对照文件系统和对象层的并行流量。

### Lustre、GPFS 与 Parallel IO

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **课程** [MIT 6.5840: Distributed Systems](<https://pdos.csail.mit.edu/6.824/schedule.html>) — 从文件系统、复制、一致性讲次查原理与课程笔记。
- **官方资料** [Lustre Operations Manual](<https://doc.lustre.org/lustre_manual.pdf>) — 官方手册。查 MDS/OSS、file striping、LNet 和性能参数。
- **论文** [GPFS: A Shared-Disk File System for Large Computing Clusters](<https://www.usenix.org/legacy/events/fast02/schmuck.html>) — 原始论文。读共享磁盘、分布式锁和元数据一致性。
- **标准规范** [MPI 4.1: I/O](<https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node348.htm>) — 标准。查 file views、collective I/O 和一致性。

### Ceph、S3 与 Storage Tiering

- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **课程** [MIT 6.5840: Distributed Systems](<https://pdos.csail.mit.edu/6.824/schedule.html>) — 从文件系统、复制、一致性讲次查原理与课程笔记。
- **官方资料** [Ceph Architecture](<https://docs.ceph.com/en/latest/architecture/>) — 官方文档。看 RADOS、CRUSH、复制、纠删码与 CephFS 元数据。
- **官方资料** [Amazon S3 data consistency model](<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html#ConsistencyModel>) — 官方文档。查对象级一致性、更新语义和限制。
- **论文** [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](<https://arxiv.org/abs/2303.06865>) — 原始论文。读权重、激活和缓存的分层及预取调度。

## DeepSeek 3FS 存储架构

**贯穿模型写作切入点**　按 3FS 的元数据和存储链画训练数据读取，计算每 GPU 读字节和聚合 RDMA 带宽。

### Fire-Flyer File System、RDMA 与 Metadata

- **工程教程** [DeepSeek 3FS: Design Documentation](<https://github.com/deepseek-ai/3FS/blob/main/docs/design_notes.md>) — 用设计分层理解 client、metadata service、链式复制与存储节点。
- **课程讲义** [MIT 6.824: Google File System Notes](<https://pdos.csail.mit.edu/6.824/notes/l-gfs.txt>) — 用具体故障场景讨论大文件、元数据与 chunk 副本，以及写入一致性。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。
- **源码教程** [DeepSeek Fire-Flyer File System](<https://github.com/deepseek-ai/3FS>) — 官方源码。看 client、meta、storage 和 RDMA 数据路径。

### CRAQ 与 Smallpond

- **工程教程** [DeepSeek 3FS: Design Documentation](<https://github.com/deepseek-ai/3FS/blob/main/docs/design_notes.md>) — 用设计分层理解 client、metadata service、链式复制与存储节点。
- **课程讲义** [MIT 6.824: Google File System Notes](<https://pdos.csail.mit.edu/6.824/notes/l-gfs.txt>) — 用具体故障场景讨论大文件、元数据与 chunk 副本，以及写入一致性。
- **论文** [Object Storage on CRAQ: High-Throughput Chain Replication for Read-Mostly Workloads](<https://www.usenix.org/legacy/event/usenix09/tech/full_papers/terrace/terrace.pdf>) — 原始论文。读 clean/dirty 版本、chain tail 与一致性。
- **源码教程** [DeepSeek smallpond](<https://github.com/deepseek-ai/smallpond>) — 官方实现。查看基于 DuckDB 和 3FS 的并行数据处理。
