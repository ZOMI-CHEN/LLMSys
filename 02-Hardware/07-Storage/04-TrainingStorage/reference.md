<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.4 训练数据与训练状态存储

**大纲范围**　训练数据集、分片加载与预取；训练中的权重、激活值、梯度、优化器状态和 Offloading；RL Rollout 轨迹；周期性 Checkpoint、异步保存与分布式恢复。计划占全章 20%。

**贯穿模型写作切入点**　跟踪同一批样本从数据集到参数更新、再到故障后继续训练的整个过程。为两种参考模型各做一张时间线，分别标出每步输入量、同一时刻的驻留峰值和一次可恢复快照的字节数。用这三个量决定预取深度、卸载位置和检查点周期。

## 训练前的数据组织与加载

### 文本、图像、视频与预处理表示

- **官方资料** [Hugging Face Datasets: Stream](<https://huggingface.co/docs/datasets/en/stream>) — 对照流式和本地分片，记录各 Rank、Worker 的分片归属、洗牌缓冲和恢复游标。比较按文件、样本或 Token 分片对长短样本负载的影响。
- **论文** [High-Resolution Image Synthesis with Latent Diffusion Models](<https://arxiv.org/abs/2112.10752>) — 由图像编码到 Latent 的路径，比较保存原图、预解码张量和离线 Latent 的读取量、重复编码成本及数据增强自由度。
- **技术报告** [Wan: Open and Advanced Large-Scale Video Generative Models](<https://arxiv.org/abs/2503.20314>) — 沿视频 VAE 的时空压缩追踪帧数、分辨率、通道数与数据类型。把压缩文件大小、解码后的峰值和送入模型的张量字节分开。

### DataLoader、预取与设备等待

**算例**　若每秒消费 100 万个预分词 Token，每个 ID 为 4 字节，顺序读取的有效载荷仅 4 MB/s（1 MB = $10^6$ 字节）。保持样本消费速率不变，换成大量小文件后测量打开文件、解码、组批和传输的时间，找出增加预取仍无法隐藏的阶段。

- **官方资料** [PyTorch Data Loading](<https://docs.pytorch.org/docs/stable/data.html>) — 对照 DistributedSampler、IterableDataset、prefetch_factor 与持久 Worker，核对预取队列的总批数和多进程内存占用。
- **代码教程** [PyTorch: Using non_blocking and pin_memory](<https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>) — 用时间线对比锁页内存、异步 H2D 和独立 Stream，检查下一批的拷贝能否与当前批计算重叠。

## 训练中的运行状态

### 持久参数、临时激活与卸载

**容量口径**　按全书 AdamW 教学配置，BF16 权重和梯度各 2 字节，FP32 主权重及一、二阶矩各 4 字节，合计每参数 16 字节。按各自分片组分别折算到单卡，再叠加同时存活的激活、临时聚合和预取缓冲。80B 查找表单列，按实际更新和分片策略核算。检查点只计恢复边界需要保存的内容。

- **论文** [ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning](<https://arxiv.org/abs/2104.07857>) — 跟踪参数、梯度和优化器状态在 GPU、CPU、NVMe 间的移动。比较每层计算窗口与下一层权重调入时间，检查卸载和输入预取是否争用同一路径。
- **官方资料** [PyTorch torch.utils.checkpoint](<https://docs.pytorch.org/docs/stable/checkpoint.html>) — 对照保留激活和反向重计算的峰值、重算量与随机数状态。区分单次反向传播所需的激活检查点和故障后恢复训练的持久化快照。

### RL Rollout 与策略版本

- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 沿生成、打分、训练的数据依赖，列出 Prompt、响应 Token、掩码、旧策略对数概率和奖励的生产者与最后一个消费者。将生成端临时 KV 与训练端要保留的轨迹分开。
- **源码** [verl: DataProto](<https://github.com/verl-project/verl/blob/main/verl/protocol.py>) — 从 batch、non_tensor_batch、meta_info 核对张量与元数据的拆分。按并发在途轨迹数和长度分布估算缓冲峰值，设计用策略版本和样本 ID 识别过期、重复轨迹的检查。

## 周期性持久化与分布式恢复

### 分片、异步保存与提交

- **代码教程** [PyTorch: Getting Started with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>) — 记录模型、优化器、步号、数据游标和随机数状态的保存责任。沿保存与加载计划检查 Rank 数变化时的重新分片。
- **代码教程** [PyTorch: Asynchronous Saving with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>) — 分开标记训练暂停、主机暂存、后台写入与 Future 完成。模拟某个 Rank 未写完就中断，验证恢复端如何选择最近一次完整提交的版本。
- **论文** [Lossless Compression for LLM Tensor Incremental Snapshots](<https://arxiv.org/abs/2505.09810>) — 用一次全量快照和若干增量比较写入节省、编码时间和恢复依赖，检查删除旧版本会影响哪些恢复点。

### 保存周期与恢复时间

- **论文** [CheckFreq: Frequent, Fine-Grained DNN Checkpointing](<https://www.usenix.org/conference/fast21/presentation/mohan>) — 结合流水保存和故障重放，比较缩短周期带来的额外 I/O 与减少的重复训练量。
- **基准材料** [MLPerf Storage: Checkpointing Benchmark](<https://github.com/mlcommons/storage/blob/main/checkpointing/README.md>) — 以快照字节数 $D$、周期 $T$ 检查后台持续写带宽能否达到 $D/T$。恢复时分列读取、重新分片、设备回填和数据管线重启时间，按最慢 Rank 的就绪时刻判断何时能继续训练。

## 关联章节

- [7.3 分布式存储与 AI I/O](../03-DistributedIO/section.qmd)
- [7.5 模型权重与专家存储](../05-ExpertStorage/section.qmd)
- [12.4 Rollout 推理加速](../../../03-Software/12-RLSystems/04-RolloutServing/section.qmd)
