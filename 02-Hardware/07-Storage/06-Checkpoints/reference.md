<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.6 Checkpoint 存储与加载

**大纲范围**　模型权重、Optimizer State、训练状态；Sharded Checkpoint、Async/Incremental Checkpoint；多级存储与一致性；Parallel Loading、Hierarchical Loading、Resharding；故障恢复与带宽建模

**贯穿模型写作切入点**　按两模型全状态大小估算落盘和恢复时间，记录异步 staging、增量版本和提交条件。

## Sharded Checkpoint、Async Save 与 Recovery

- **代码教程** [PyTorch: Getting Started with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>) — 用实际代码展示分片 save/load、跨并行规模重新分片以及状态管理。
- **代码教程** [PyTorch: Asynchronous Saving with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>) — 跟读 staging、异步写盘与 future 等待，核对保存吞吐和Host内存开销。
- **工程教程** [MLPerf Storage: Checkpointing Benchmark](<https://github.com/mlcommons/storage/blob/main/checkpointing/README.md>) — 通过基准的保存、加载与测量配置，明确分布式 checkpoint 的模型容量及 I/O 口径。
- **官方资料** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 官方文档。查并行读写、resharding、异步保存和恢复接口。

## Incremental、Consistency 与频率

- **课程讲义** [MIT 6.824: Google File System Notes](<https://pdos.csail.mit.edu/6.824/notes/l-gfs.txt>) — 用具体故障场景讨论大文件、元数据与 chunk 副本，以及写入一致性。
- **代码教程** [PyTorch: Asynchronous Saving with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>) — 跟读 staging、异步写盘与 future 等待，核对保存吞吐和Host内存开销。
- **论文** [Lossless Compression for LLM Tensor Incremental Snapshots](<https://arxiv.org/abs/2505.09810>) — 原始论文。对照增量张量快照的存储放大、压缩开销及恢复链。
- **论文** [CheckFreq: Frequent, Fine-Grained DNN Checkpointing](<https://www.usenix.org/conference/fast21/presentation/mohan>) — 原始论文。读流水写入、快照频率和恢复时间。
- **论文** [Object Storage on CRAQ: High-Throughput Chain Replication for Read-Mostly Workloads](<https://www.usenix.org/legacy/event/usenix09/tech/full_papers/terrace/terrace.pdf>) — 原始论文。读 clean/dirty 版本、chain tail 与一致性。
