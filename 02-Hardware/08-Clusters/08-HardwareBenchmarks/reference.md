<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.8 万卡集群硬件压测

**大纲范围**　单卡算力与访存测试、单机 IO 测试、超节点通信测试、跨节点网络测试、存储吞吐测试；GEMM、GEMV、P2P、NCCL/HCCL Tests、HPL；计算效率、通信效率、稳定性与硬件瓶颈定位

本节待撰写。

## 研究入口

- **官方资料** [NVIDIA NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 核对集合通信测试的消息大小、算法带宽和总线带宽口径。

## 关联章节

- [5.1 大模型计算负载](../../05-Chips/01-ChipWorkloads/section.qmd)
- [6.9 RDMA 与智能网卡架构](../../06-Networks/09-RDMANIC/section.qmd#rdma-congestion)
- [7.3 分布式存储与 AI I/O](../../07-Storage/03-DistributedIO/section.qmd)
- [8.9 集群性能 & 大模型压测](../09-ModelBenchmarks/reference.md)
