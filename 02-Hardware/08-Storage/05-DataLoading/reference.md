<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.5 训练数据加载

**大纲范围**　Dataset Sharding、Streaming Dataset、DataLoader、Prefetch、Pinned Memory；本地缓存、数据本地性、IO Pipeline；数据吞吐与训练 IO 瓶颈

**贯穿模型写作切入点**　为两模型按训练 tokens/s 倒推数据吞吐，复核各 rank 的 shard、随机性和 pinning。

## DataLoader、Prefetch 与 Pinned Memory

- **代码教程** [PyTorch Data Loading Optimization](<https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>) — 逐项增加 worker、prefetch 和 pinned memory，通过测量辨识前台等待。
- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 通过 profiler 对照 pageable/pinned 缓冲、异步 H2D 和 CUDA stream。
- **工程教程** [PyTorch Performance Tuning Guide](<https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide>) — 查看输入管道、内存和编译优化示例，配合实测排查训练瓶颈。
- **官方资料** [PyTorch Data Loading](<https://docs.pytorch.org/docs/stable/data.html>) — 官方文档。查 DataLoader、DistributedSampler、worker prefetch 与 pinned memory。

## Streaming Dataset 与 Sharding

- **代码教程** [PyTorch Data Loading Optimization](<https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>) — 逐项增加 worker、prefetch 和 pinned memory，通过测量辨识前台等待。
- **工程教程** [PyTorch Performance Tuning Guide](<https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide>) — 查看输入管道、内存和编译优化示例，配合实测排查训练瓶颈。
- **官方资料** [Hugging Face Datasets: Stream](<https://huggingface.co/docs/datasets/en/stream>) — 官方文档。查 IterableDataset、缓冲洗牌和 shard 分配。
- **基准官网** [MLPerf Storage](<https://mlcommons.org/benchmarks/storage/>) — 基准官网。查训练数据读取、checkpoint 和模拟NPU吞吐。
