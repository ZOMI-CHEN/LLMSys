<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.1 存储墙与分层架构

**大纲范围**　50B Dense、500B-A40 MoE；训练状态、模型权重、激活值、KV Cache 与任务状态；数据生命周期、访问频率与局部性；Capacity/Bandwidth/Latency/IO Wall；Hot/Warm/Cold Data、Data Placement、Caching、Prefetch、Offload；数据分层与搬移成本

## 大模型数据流与存储需求

**贯穿模型写作切入点**　列出训练样本、checkpoint、部署权重、KV 和 Agent 状态的生命周期及峰值 I/O。

### Dataset、Checkpoint 与 Model Weight

- **代码教程** [PyTorch: Getting Started with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>) — 用实际代码展示分片 save/load、跨并行规模重新分片以及状态管理。
- **代码教程** [PyTorch Data Loading Optimization](<https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>) — 逐项增加 worker、prefetch 和 pinned memory，通过测量辨识前台等待。
- **基准官网** [MLPerf Storage](<https://mlcommons.org/benchmarks/storage/>) — 基准官网。查训练数据读取、checkpoint 和模拟NPU吞吐。
- **官方资料** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 官方文档。查并行读写、resharding、异步保存和恢复接口。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。

### KV Cache、Agent State 与容量模型

- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **论文** [Mooncake: Trading More Storage for Less Computation](<https://www.usenix.org/conference/fast25/presentation/qin>) — 原始论文。看池化存储、远程 KV、负载偏斜与缓存命中。
- **官方资料** [LangGraph persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 官方文档。核对 thread、checkpoint、store 和 replay。

## HBM/HBF/DRAM/SSD 分层存储

**贯穿模型写作切入点**　按权重热度计算分层占用和预取隐藏条件，使用实测随机和顺序带宽。

### HBM、HBF、DRAM、SSD 与 Hot/Warm/Cold

- **技术博客** [SK hynix: First HBF Standard Specifications](<https://news.skhynix.com/en/hbf-at-fms-2026/>) — 由厂商图示了解传统 NAND 与高带宽 Flash 设计目标和规范状态。
- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及Host可见性。
- **标准规范** [JESD270-4: High Bandwidth Memory DRAM (HBM4)](<https://www.jedec.org/standards-documents/docs/jesd270-4>) — 标准。查 HBM4 接口、通道、时序和速率定义。
- **官方资料** [Sandisk and SK hynix: HBF OCP Technical Specification release](<https://www.sandisk.com/company/newsroom/press-releases/2026/2026-08-03-Sandisk-and-sk-hynix-advance-global-standardization-of-hbf>) — 官方公告。循标准链接查控制器、3D NAND 堆叠、容量和访问规格。
- **标准规范** [NVM Express specifications](<https://nvmexpress.org/specifications/>) — 标准入口。查队列、命令、namespace 和控制器接口。

### 权重驻留、预取与成本

- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **论文** [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](<https://arxiv.org/abs/2303.06865>) — 原始论文。读权重、激活和缓存的分层及预取调度。
- **官方资料** [NVIDIA GPUDirect Storage Overview](<https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>) — 官方文档。看 DMA 直达 GPU 的路径、兼容性与 fallback。

## 数据移动与存储一致性

**贯穿模型写作切入点**　给两模型列出 GPU、host 与存储之间的复制次数、每跳容量和可见性条件。

### DMA、Zero-copy 与 Data Locality

- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [NVIDIA GPUDirect Storage Overview](<https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>) — 官方文档。看 DMA 直达 GPU 的路径、兼容性与 fallback。
- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。
- **官方资料** [Linux NUMA Memory Policy](<https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>) — 内核文档。理解进程、VMA 与 NUMA 节点的内存策略。

### Cache Consistency、Metadata 与成本

- **课程讲义** [MIT 6.824: Google File System Notes](<https://pdos.csail.mit.edu/6.824/notes/l-gfs.txt>) — 用具体故障场景讨论大文件、元数据与 chunk 副本，以及写入一致性。
- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及Host可见性。
- **论文** [Object Storage on CRAQ: High-Throughput Chain Replication for Read-Mostly Workloads](<https://www.usenix.org/legacy/event/usenix09/tech/full_papers/terrace/terrace.pdf>) — 原始论文。读 clean/dirty 版本、chain tail 与一致性。
- **官方资料** [Ceph Architecture](<https://docs.ceph.com/en/latest/architecture/>) — 官方文档。看 RADOS、CRUSH、复制、纠删码与 CephFS 元数据。
- **标准规范** [Compute Express Link specifications](<https://computeexpresslink.org/cxl-specification/>) — 联盟规范。读 CXL.io/cache/mem、Type 3、池化及一致性模型。
