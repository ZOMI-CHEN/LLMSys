<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.1 存储介质与分层架构

**大纲范围**　AI 存储墙与分层架构；SRAM、DRAM、NAND Flash；DDR、LPDDR、GDDR、HBM 与 SSD；容量、带宽、延迟、功耗与成本；训练、云端推理和边缘 AI 的存储组合。计划占全章 10%。

**贯穿模型写作切入点**　LLMSys-50B Dense 和 LLMSys-500B-A40 都带有 80B 参数的 N-gram 表。BF16 全表占 160 GB（1 GB = $10^9$ 字节），每个 Token 却只查四行，共 4096 字节。加载整表要多久？逐 Token 查表又要等多久？把这两个问题分别交给容量与大块带宽、随机访问延迟与并发度来回答。

## 存储墙与介质选择

### 从片上 SRAM 到主机 DRAM

- **工程指南** [NVIDIA GPU Performance Background User's Guide](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 沿计算单元、片上缓存和设备内存追踪一次权重读取。比较矩阵分块在 SRAM 中复用前后，每次计算实际需要从片外取多少字节。
- **产品资料** [Micron DRAM components](<https://www.micron.com/products/memory/dram-components>) — 按主机内存、移动设备与独立显卡对照 DDR、LPDDR、GDDR 的连接方式、容量和功耗约束。它们与 HBM 都使用 DRAM，比较时写明单颗、单堆栈或整机口径。
- **会议教程** [Hot Chips 38 · Evolving memory architectures for AI](<https://hc2026.hotchips.org/>) — Micron，2026。第 3、7–11 页对照存储墙、HBM 封装和系统带宽。用第 10 页的八通道 DDR5 与八堆栈 HBM3 检查总线宽度和堆栈数如何进入峰值带宽，堆叠工艺和逻辑底座留给 7.2。

### 从 NAND 到 SSD

- **标准规范** [ONFI NAND Flash specifications](<https://onfi.org/specs.html>) — 用页读写、块擦除解释更新小对象产生的额外搬移和寿命成本。只保留影响选型的粒度与读写差异。
- **标准规范** [NVM Express specifications](<https://nvmexpress.org/specifications/>) — 区分 NAND 介质、SSD 设备和 NVMe 接口。比较顺序加载与随机查表时，同时记录请求大小、队列深度、有效带宽和尾延迟，不展开命令与电路时序。

## 训练、云端推理与边缘部署

**算例与配图**　用一张分层图标出训练样本从 SSD 到主机内存、再到 HBM 和 SRAM 的路径。另列云端推理的常驻权重与增长中的 KV、边缘 SoC 上 CPU 和加速器共享的 LPDDR。对每层列可用容量、持续带宽、首字节延迟、功耗和单位容量成本，并注明设备与测量条件。

- **论文** [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](<https://arxiv.org/abs/2303.06865>) — 看 GPU、CPU、磁盘之间的权重和缓存调度。给搬移 $D$ 字节留出窗口 $W$，按启动延迟 $L$ 与持续带宽 $B$ 检查 $L+D/B \le W$，再讨论多路预取争用。
- **基准官网** [MLPerf Storage](<https://mlcommons.org/benchmarks/storage/>) — 用训练读取与检查点写入区分连续供数和突发写回。以计算设备等待时间检验分层方案，区分模拟负载和真实训练。

## 关联章节

- [0.5 参考大模型](../../../00-Overview/05-Models/section.qmd)
- [7.2 新型 AI 存储架构](../02-EmergingMemory/section.qmd)
- [7.5 模型权重与专家存储](../05-ExpertStorage/section.qmd)
