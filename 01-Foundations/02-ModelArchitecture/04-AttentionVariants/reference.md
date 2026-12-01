<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 Attention 架构演进

**大纲范围**　标准 Attention 与计算复杂度；KV 共享与压缩：MHA、MQA、GQA、MLA；稀疏访问与序列压缩：Sliding Window、Block Sparse、MoBA、NSA、DSA、CSA、HCA；KV Cache 与访存成本

## Attention 架构演进

**贯穿模型写作切入点**　保持序列和精度一致，改变 KV heads、head dimension 或 MLA latent dimension，算每 token KV 字节及 decode 读取量。

### MHA、MQA 与 GQA

- **原理教程** [Attention Variants: MHA, MQA, GQA, MLA and the KV Cache](<https://mseyfi.github.io/llm-vlm/transformers/attention-variants-1-mha-mqa-gqa-mla.html>) — 用张量形状对比头分组与 MLA 潜空间，适合复算每 token 缓存字节。
- **课程讲义** [Stanford CME295, Lecture 3: LLM Techniques](<https://cme295.stanford.edu/slides/fall25-cme295-lecture3.pdf?v=1760677126>) — 在位置编码与共享 attention heads 的讲段比较相对位置表示和 KV 结构。
- **论文** [Attention Is All You Need](<https://arxiv.org/abs/1706.03762>) — 原始论文。读模型架构和复杂度表，追踪 attention、FFN 与残差路径。
- **论文** [Fast Transformer Decoding: One Write-Head is All You Need](<https://arxiv.org/abs/1911.02150>) — 原始论文。推导 KV head 共享怎样减少 decode 访存。
- **论文** [GQA: Training Generalized Multi-Query Transformer Models](<https://arxiv.org/abs/2305.13245>) — 原始论文。对照 MHA、MQA 与不同分组的质量和时延。

### MLA、Head Dimension 与 KV Cache

- **原理教程** [Attention Variants: MHA, MQA, GQA, MLA and the KV Cache](<https://mseyfi.github.io/llm-vlm/transformers/attention-variants-1-mha-mqa-gqa-mla.html>) — 用张量形状对比头分组与 MLA 潜空间，适合复算每 token 缓存字节。
- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **源码教程** [DeepSeek FlashMLA](<https://github.com/deepseek-ai/FlashMLA>) — 官方源码。对照 dense/sparse MLA 和各 GPU 的 kernel。

### Attention Residuals 与 QK-Clip

- **工程文档** [NVIDIA Transformer Engine PyTorch API](<https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html>) — 在 MultiheadAttention 和 TransformerLayer 查 QK norm、RMSNorm、SwiGLU 及各自配置入口。
- **作者教程** [Moonshot AI: Attention Residuals](<https://github.com/MoonshotAI/Attention-Residuals>) — 用作者架构图和块级说明理解跨层残差聚合及计算依赖。
- **技术博客** [Fireworks: How QK-Clip Stops Attention Score Explosions](<https://fireworks.ai/research/muonclip-attention-score-explosions>) — 从 Q/K 向量尺度到 logits 峰值推导裁剪作用，并与归一化区分。
- **论文** [Attention Residuals](<https://arxiv.org/abs/2603.15031>) — 原始论文。考察跨层聚合、分块策略和残差激活代价。
- **论文** [Kimi K2: Open Agentic Intelligence](<https://arxiv.org/abs/2507.20534>) — 技术报告。查 MuonClip、QK-Clip、梯度和训练稳定性讨论。

## 稀疏与长上下文 Attention

**贯穿模型写作切入点**　用固定上下文比较每 query 可见的位置数、索引开销、全局信息保留和真实 kernel 吞吐。

### Sliding Window 与 Block Sparse

- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **技术博客** [PyTorch: FlexAttention + FlashAttention-4](<https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/>) — 对照自定义 mask、layout 和生成代码，解释融合算子接口与执行后端。
- **论文** [Longformer: The Long-Document Transformer](<https://arxiv.org/abs/2004.05150>) — 原始论文。对照局部滑窗、全局 token 与计算复杂度。
- **论文** [Mistral 7B](<https://arxiv.org/abs/2310.06825>) — 技术报告。读 GQA、Sliding Window 与滚动缓存。

### MoBA

- **源码教程** [Moonshot AI: MoBA Implementation](<https://github.com/MoonshotAI/MoBA>) — 读块划分、top-k 选择和 kernel 入口，将路由过程画成块级示意图。
- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **技术博客** [PyTorch: FlexAttention + FlashAttention-4](<https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/>) — 对照自定义 mask、layout 和生成代码，解释融合算子接口与执行后端。
- **论文** [MoBA: Mixture of Block Attention](<https://arxiv.org/abs/2502.13189>) — 原始论文。读块级路由、因果约束与块稀疏预算。

### NSA

- **工程教程** [NVIDIA cuDNN: Native Sparse Attention](<https://docs.nvidia.com/cudnn/operations/sparse_attention/nsa>) — 用操作和张量说明定位 compressed、selected 与 sliding-window 路径。
- **技术博客** [NVIDIA Nemotron: Sparse Attention Still Has a Dense Problem](<https://research.nvidia.com/labs/nemotron/spin/>) — 用作者的稀疏索引示例理解选取 token 的独立成本及其随序列长度的变化。
- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **论文** [Native Sparse Attention](<https://arxiv.org/abs/2502.11089>) — 原始论文。看压缩、选择和滑动三个分支与硬件感知实现。

### DeepSeek Sparse Attention

- **工程教程** [NVIDIA cuDNN: DeepSeek Sparse Attention](<https://docs.nvidia.com/cudnn/latest/operations/sparse_attention/dsa>) — 按实现文档对照 sparse indices、Q/K 张量结构与底层 kernel 接口。
- **技术博客** [NVIDIA Nemotron: Sparse Attention Still Has a Dense Problem](<https://research.nvidia.com/labs/nemotron/spin/>) — 用作者的稀疏索引示例理解选取 token 的独立成本及其随序列长度的变化。
- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **论文** [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](<https://arxiv.org/abs/2512.02556>) — 技术报告。读 DeepSeek Sparse Attention 的 indexer 与稀疏 KV 选择。
- **源码教程** [DeepSeek FlashMLA](<https://github.com/deepseek-ai/FlashMLA>) — 官方源码。对照 dense/sparse MLA 和各 GPU 的 kernel。

### 后续架构对照

- **源码解读** [Hugging Face Transformers: DeepSeek-V4](<https://huggingface.co/docs/transformers/v5.21.1/en/model_doc/deepseek_v4>) — 查公开实现的 mHC、分层稀疏注意力与模型结构入口，便于对应论文和配置。
- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **源码教程** [DeepSeek FlashMLA](<https://github.com/deepseek-ai/FlashMLA>) — 官方源码。对照 dense/sparse MLA 和各 GPU 的 kernel。
- **官方资料** [DeepSeek-V4.1-Flash model card](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash>) — 官方模型卡。以新版 MoE 模型核对后续长上下文架构与模型规格，并区分各版本。

## 关联章节

- [12.9 训练加速算法](../../../03-Software/12-PreTraining/09-TrainingAcceleration/reference.md)
- [14.6 Attention 加速](../../../03-Software/14-Inference/06-AttentionAcceleration/reference.md)
- [14.10 长上下文与混合架构推理](../../../03-Software/14-Inference/10-LongContext/reference.md)
