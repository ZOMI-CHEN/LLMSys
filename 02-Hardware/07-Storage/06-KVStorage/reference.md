<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.6 KV Cache 与推理状态存储

**大纲范围**　KV Cache 的布局和容量；Active KV、Prefix Cache、会话状态与跨请求复用；分层和分布式缓存；迁移、卸载与重计算；Diffusion、视频生成、SSM 和世界模型的 Latent 与 Recurrent State。计划占全章 20%。

**贯穿模型写作切入点**　固定单序列 32K（32768 个 Token）比较两种参考模型。先计算必须保留的逻辑状态，再加分页空洞、元数据与副本。把请求迁移到另一台机器时，逐项判断哪些状态要复制、哪些能共享、哪些值得重算。

## KV 布局与物理容量

### 随序列增长的历史与固定大小的状态

**算例**　按全书默认精度，令 $S$ 为单序列已缓存的 Token 数，下式结果为字节。本例按 1 KB = 1024 字节、1 MB = 1024 KB、1 GB = 1024 MB 换算。

- **50B Dense**　16 层 GQA 的 K、V 共占 $16 \times 2 \times 4 \times 256 \times S \times 2$。其余 48 层另存 $48 \times 64 \times 128^2 \times 4$ 的 FP32 递归状态和 $48 \times 12288 \times 4 \times 2$ 的 BF16 卷积缓冲。32K 时总计约 2.192 GB。
- **500B-A40 MoE**　48 层 DSA 主缓存与 12 份独立索引缓存共占 $2S[48(512+64)+12\times128]$，每 Token 增长 57 KB，32K 时为 1.78125 GB。Top-2048 限制主注意力本次读取的条目数，完整历史仍需留存。

### 分页、共享与实际分配量

- **原理教程** [Hugging Face Transformers: Caching](<https://huggingface.co/docs/transformers/main/en/cache_explanation>) — 沿一次自回归生成核对新增 K、V 的维度、位置及历史可见范围。将通用 KV 公式限定在显式保存 K、V 的层。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 对照逻辑块表和物理块图。对多条不同长度的请求，先按块向上取整，再扣除共享的物理块，另计块表与预留空间。

## Prefix Cache 与跨请求复用

- **设计文档** [vLLM Automatic Prefix Caching](<https://docs.vllm.ai/en/stable/design/prefix_caching/>) — 跟踪父块哈希、块内 Token、附加标识和隔离盐。构造共享系统提示词但后缀不同的请求，检查完整块命中、分叉、引用释放与淘汰。
- **官方资料** [SGLang HiCache System Design and Optimization](<https://docs.sglang.io/docs/advanced_features/hicache_design>) — 沿 GPU、主机和后端存储的层级图对照写回与预取策略。记录命中的前缀长度、实际取回字节和节省的 Prefill 时间，区分索引命中和及时到达。

## 分层、分布式缓存与状态迁移

### 卸载、查找与远端传输

- **官方资料** [LMCache documentation](<https://docs.lmcache.ai/>) — 跟踪 KV 分块、序列化、CPU 暂存与本地 SSD 回填。比较块过小的请求开销和块过大的无效读取，核对模型版本、精度和布局是否兼容。
- **论文** [Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](<https://www.usenix.org/conference/fast25/presentation/qin>) — FAST 2025。由系统架构图追踪跨节点前缀复用与 Prefill、Decode 交接，分析热点缓存、排队和传输负载。
- **源码** [Mooncake Store and Transfer Engine](<https://github.com/kvcache-ai/Mooncake>) — 对照对象定位与数据传输，标出源端副本、目标端分配和传输完成的时刻。分别讨论丢失可重算前缀和中断活跃请求的代价。

### 回填与重算的临界点

**判据**　固定同一段前缀，在无重叠的简化路径上比较 $T_{\mathrm{lookup}}+T_{\mathrm{queue}}+D/B_{\mathrm{eff}}+T_{\mathrm{convert}}$ 和重新 Prefill 的耗时。扫动前缀长度、并发数和后端带宽，记录首 Token 延迟与 P99。允许逐层流水后只计未被隐藏的时间，并单列卸载时的写入成本。

- **标准规范** [OCP High Bandwidth Flash Specification v0.7.0](<https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/>) — 对照 7.2 的访问粒度与寿命限制。只将低更新、能够成块回填的冷前缀纳入 HBF 候选，评估复用前已被淘汰或频繁改写的代价。

## 非 KV 推理状态

**配图**　把横轴依次换成历史 Token 数、采样步和环境步。区分需要保留整段历史、仅保留最新状态、为分支回滚额外留存快照三种情况。逐项列出状态形状、精度、覆盖时机和恢复依赖。

- **论文** [High-Resolution Image Synthesis with Latent Diffusion Models](<https://arxiv.org/abs/2112.10752>) — 追踪扩散步骤间传递的 Latent，区分当前样本、条件特征和采样器额外历史。按同时存活的张量估算峰值。
- **技术报告** [Wan: Open and Advanced Large-Scale Video Generative Models](<https://arxiv.org/abs/2503.20314>) — 将图像案例扩展到视频，按压缩后的时间、空间与通道维估算 Latent，再分列解码窗口和暂存帧。
- **论文** [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](<https://arxiv.org/abs/2312.00752>) — 对照 SSM 递推状态和短卷积缓冲，说明跨请求复用中间位置时为何需要对应边界的状态快照。
- **论文** [Mastering Diverse Domains through World Models](<https://arxiv.org/abs/2301.04104>) — 从 DreamerV3 世界模型的确定性与随机状态出发，区分当前环境状态、想象分支和供后续训练使用的回放轨迹。

## 关联章节

- [7.2 新型 AI 存储架构](../02-EmergingMemory/section.qmd)
- [13.5 KV Cache 管理](../../../03-Software/13-Inference/05-KVCache/section.qmd)
- [14.2 推理计算解耦](../../../03-Software/14-AgenticInfra/02-InferenceDisaggregation/section.qmd)
