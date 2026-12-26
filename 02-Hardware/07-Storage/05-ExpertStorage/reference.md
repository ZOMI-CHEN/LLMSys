<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.5 模型权重与专家存储

**大纲范围**　Dense 与 MoE 权重组织、分片、量化存储、模型加载与冷启动；热点专家、冷专家、Expert Cache 与预取；N-gram Embedding；HBM、HBF、主机 DDR 和 SSD 分层。计划占全章 15%。

**贯穿模型写作切入点**　按 LLMSys-50B Dense 和 LLMSys-500B-A40 的完整 Backbone 参数计算模型加载量，将两者各自的 80B 查找表单列。对 MoE 再列单 Token 的激活专家数、一个 Batch 实际访问的专家并集和设备常驻专家数。三个数分别决定计算量、潜在读取量和驻留容量。

## 从权重文件到设备常驻副本

### 分片、量化与冷启动

- **官方资料** [Hugging Face Transformers: Instantiate a big model](<https://huggingface.co/docs/transformers/main/en/big_models>) — 从分片索引的 weight_map 找到张量所在文件。跟踪读取、反序列化、设备放置和临时副本，区分文件分片与运行时张量并行、专家并行切分。
- **格式说明** [Safetensors](<https://github.com/safetensors/safetensors>) — 根据文件头中的 dtype、shape 和 data_offsets 计算读取范围。用相同权重比较整文件加载与按需读取，记录对齐、缺页和小读请求对启动时间的影响。
- **论文** [Fast Inference of Mixture-of-Experts Language Models with Offloading](<https://arxiv.org/abs/2312.17238>) — 对照专家与共享层的混合量化。先用 BF16、FP8、INT4 每参数 2、1、0.5 字节估算理想载荷，再补入缩放因子、分组填充和解量化缓冲。

### HBM、主机 DDR、SSD 与 HBF

- **论文** [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](<https://arxiv.org/abs/2303.06865>) — 画出 SSD → 主机内存 → GPU 的分块流水。区分首次装载整份权重、逐层流入和跨批次复用，按最慢阶段估算稳态吞吐。
- **会议教程** [Hot Chips 38 · HBF in AI Compute – A System Architect’s View](<https://hc2026.hotchips.org/>) — 第 7–10 页对照全 HBM、全 HBF 和混合部署。将 HBF 作为只读为主的候选层，检查并发请求访问的专家集合扩大后，HBM 热点缓存还能覆盖多少字节。

## 专家热度与 Expert Cache

**算例**　参考 MoE 每层有 256 个路由专家和 1 个共享专家，每个 Token 选择 16 个路由专家。假设各 Token 独立均匀地无放回选择 16 个专家，$T$ 个 Token 期望覆盖 $256[1-(1-16/256)^T]$ 个路由专家。再以偏斜访问轨迹替换均匀假设，用未命中的不同专家数乘以每个专家的实际字节数，估计一次批处理的调入量。

- **论文** [MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache](<https://arxiv.org/abs/2401.14361>) — 读专家访问轨迹、热度预测和预取。固定缓存容量，比较常驻热点、按需调入和预测预取的有效命中、误取量与未隐藏等待。
- **工程案例** [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 对照跨卡放置与热点副本。分开记录专家权重搬移、Token 派发和排队，检查哪一项推高单步生成时间。

## N-gram Embedding 与稀疏查表

- **论文** [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](<https://arxiv.org/abs/2601.07372>) — 沿 N-gram 到表行的确定性映射分析提前取数的条件。与依赖上游隐藏状态的专家路由比较，说明两类大参数表能利用的预取窗口为何不同。
- **内核文档** [Linux NUMA Memory Policy](<https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html>) — 按全书默认配置将四张表放在主机 DRAM。每个 Token 查四行，每行 512 个 BF16 元素。用实际去重行数、NUMA 位置和 HBM 命中率修正 4096 字节的逻辑载荷，再与页式读取的放大对照。

## 关联章节

- [0.5 参考大模型](../../../00-Overview/05-Models/section.qmd)
- [7.2 新型 AI 存储架构](../02-EmergingMemory/section.qmd)
- [7.6 KV Cache 与推理状态存储](../06-KVStorage/section.qmd)
