<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.10 长上下文与混合架构推理

**大纲范围**　KV 状态压缩：MLA；上下文压缩与稀疏访问：NSA、DSA、CSA/HCA、Sliding Window、DeepSelect；递归状态计算：Linear Attention、Gated DeltaNet、KDA、SSM；State Cache、Hybrid KV Cache；状态复用、混合模型执行与长序列加速

**贯穿模型写作切入点**　把长上下文分为全局 KV、滑窗、稀疏选取和递推状态，分别估计访问与容量曲线。

## Sliding Window、MLA 与 NSA

- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **原理教程** [Attention Variants: MHA, MQA, GQA, MLA and the KV Cache](<https://mseyfi.github.io/llm-vlm/transformers/attention-variants-1-mha-mqa-gqa-mla.html>) — 用张量形状对比头分组与 MLA 潜空间，适合复算每 token 缓存字节。
- **论文** [Mistral 7B](<https://arxiv.org/abs/2310.06825>) — 技术报告。读 GQA、Sliding Window 与滚动缓存。
- **源码教程** [DeepSeek FlashMLA](<https://github.com/deepseek-ai/FlashMLA>) — 官方源码。对照 dense/sparse MLA 和各 GPU 的 kernel。
- **论文** [Native Sparse Attention](<https://arxiv.org/abs/2502.11089>) — 原始论文。看压缩、选择和滑动三个分支与硬件感知实现。

## GDN/KDA、State Cache 与 Hybrid Attention

- **图文教程** [Linear Attention, Visualized: From Mamba-2 to Kimi Delta Attention](<https://snowchord.com/blog/linear-attention-visualized/>) — 用状态矩阵可视化讲衰减、低秩更新、擦除和 chunk 并行。
- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **技术报告** [Qwen3-Next](<https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking>) — 官方报告。定位 Gated DeltaNet、稀疏 MoE 和混合 block 配置。
- **论文** [Kimi Linear](<https://arxiv.org/abs/2510.26692>) — 原始论文。看 KDA 的通道级门控、混合结构及 decode 吞吐。
- **论文** [Jamba: A Hybrid Transformer-Mamba Language Model](<https://arxiv.org/abs/2403.19887>) — 技术报告。提取 SSM/attention/MoE 层配比及内存数据。
