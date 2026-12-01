<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.1 Transformer 基本原理

**大纲范围**　Encoder/Decoder、Embedding、Self-Attention、FFN、Residual、RMSNorm、SwiGLU；数值稳定性：QK-Norm、QK-Clip；张量形状、参数量与计算复杂度

**贯穿模型写作切入点**　用同一宽度推导 dense decoder block，再在 MoE block 中替换 FFN 并记录额外 router 和残差流的结构。

## Encoder、Decoder、Self-Attention、FFN 与 Residual

**原理与写作线索**　Encoder 通过双向 self-attention 读取整个输入，decoder 的 causal mask 限制每个位置只能读到自己及之前的 token。Encoder–decoder 架构再用 cross-attention 读取 encoder 的输出。每个 block 内，attention 混合 token，FFN 对各 token 独立变换，残差把子层的更新加回主路径。配图时标出标准 decoder-only block 的两次残差相加，再说明 MoE 可替换 FFN。

- **图文教程** [Harvard NLP: The Annotated Transformer](<https://nlp.seas.harvard.edu/annotated-transformer/>) — 原论文的逐模块 PyTorch 实现，适合跟读 mask、残差、FFN 和 encoder-decoder 数据流。
- **技术博客** [The Illustrated Transformer](<https://jalammar.github.io/illustrated-transformer/>) — 用逐张图展示 Q/K/V、并行 attention heads 和 encoder-decoder attention。
- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **在线教材** [Dive into Deep Learning, §11.7: The Transformer Architecture](<https://d2l.ai/chapter_attention-mechanisms-and-transformers/transformer.html>) — 逐模块读 position-wise FFN、Add & Norm、编码器栈与自回归解码器，并跟进对应实现。
- **论文** [Attention Is All You Need](<https://arxiv.org/abs/1706.03762>) — 原始论文。读模型架构和复杂度表，追踪 attention、FFN 与残差路径。

## RMSNorm

**原理与写作线索**　RMSNorm 按最后一维计算 $\sqrt{\mathrm{mean}(x^2)+\epsilon}$，用它缩放输入并乘可学习权重。写作可用同一个小向量比较 RMSNorm 与 LayerNorm，突出后者还有减均值。Pre-norm block 的归一化作用于子层输入，残差主路径保留原输入。

- **课程讲义** [UC Berkeley CS189, Lecture 14: Initialization and Normalization](<https://eecs189.org/fa26/resources/assets/lectures/lec14/lec14.html>) — 用 RMSNorm 与 LayerNorm 的对照讲清统计量、归一化轴和训练稳定性。
- **代码教程** [PyTorch RMSNorm](<https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html>) — 从算式看 RMS 归一化为何省略均值项，用输入张量和 normalized_shape 验证归一化轴。
- **源码解读** [Hugging Face Transformers: Llama implementation](<https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py>) — 定位 LlamaMLP 和 LlamaRMSNorm，跟踪 gate/up/down 的形状与 fp32 归一化路径。
- **工程文档** [NVIDIA Transformer Engine PyTorch API](<https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html>) — 在 MultiheadAttention 和 TransformerLayer 查 QK norm、RMSNorm、SwiGLU 及各自配置入口。
- **论文** [Root Mean Square Layer Normalization](<https://arxiv.org/abs/1910.07467>) — 原始论文。对照 RMS 归一化公式与 LayerNorm 的计算差异。

## SwiGLU

**原理与写作线索**　SwiGLU 对同一个输入做 gate 和 up 两次投影，先对 gate 应用 SiLU 再与 up 逐元素相乘，最后做 down 投影。若输入宽度为 $d$、中间宽度为 $m$，忽略 bias 时有 $3dm$ 个权重。比较普通两层 FFN 时先让参数预算可比，再讨论专家宽度和 Top-k 的影响。

- **技术博客** [Sebastian Raschka: SwiGLU in Modern LLMs](<https://sebastianraschka.com/faq/docs/swiglu-modern-llms.html>) — 用代码和形状说明为什么有两个输入投影、逐元素门控和一个输出投影。
- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **源码解读** [Hugging Face Transformers: Llama implementation](<https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py>) — 定位 LlamaMLP 和 LlamaRMSNorm，跟踪 gate/up/down 的形状与 fp32 归一化路径。
- **工程文档** [NVIDIA Transformer Engine PyTorch API](<https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html>) — 在 MultiheadAttention 和 TransformerLayer 查 QK norm、RMSNorm、SwiGLU 及各自配置入口。
- **论文** [GLU Variants Improve Transformer](<https://arxiv.org/abs/2002.05202>) — 原始论文。看 SwiGLU 的门控非线性与等参数比较。

## QK-Norm

**原理与写作线索**　QK-Norm 在 Q、K 投影之后归一化每个 head 的向量，再算 attention 分数。叙述时分别写出归一化轴、尺度参数和 softmax 前 logits。不同架构采用 L2Norm、LayerNorm 或 RMSNorm 等不同实现，引用时同时注明模型和公式。

- **会议讲义** [Scaling Vision Transformers to 22 Billion Parameters](<https://icml.cc/media/icml-2023/Slides/23644.pdf>) — 用原作者讲义看 Q/K 归一化如何防止高规模注意力 logits 失稳。
- **工程文档** [NVIDIA Transformer Engine PyTorch API](<https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html>) — 在 MultiheadAttention 和 TransformerLayer 查 QK norm、RMSNorm、SwiGLU 及各自配置入口。
- **技术博客** [Fireworks: How QK-Clip Stops Attention Score Explosions](<https://fireworks.ai/research/muonclip-attention-score-explosions>) — 用 attention logits 爆炸的数值例子对照训练中的裁剪与归一化。
- **论文** [Query-Key Normalization for Transformers](<https://arxiv.org/abs/2010.04245>) — 原始论文。对比 Q/K 归一化与 logits 稳定性。

## mHC

**原理与写作线索**　标准残差连接在一条主流上加回子层输出。mHC 将残差扩展为多条流，并让跨流的 residual mixing 矩阵满足双随机约束，便于讨论重复混合时的信号稳定性。画图时分别标子层输入聚合、跨流残差混合和输出写回，并将额外激活与数据移动记入系统成本。

- **图文教程** [Sebastian Raschka: Manifold-Constrained Hyper-Connections](<https://sebastianraschka.com/llm-architecture-gallery/mhc/>) — 跟图辨认多条 residual stream、混合矩阵和流间信息路径。
- **技术教程** [DataCamp: DeepSeek mHC Explained](<https://www.datacamp.com/blog/deepseek-mhc>) — 从标准 residual 到 HC 再到 mHC，解释为什么矩阵约束能减小反复混合引起的放大。
- **源码解读** [Hugging Face Transformers: DeepSeek-V4](<https://huggingface.co/docs/transformers/v5.21.1/en/model_doc/deepseek_v4>) — 查公开实现的 mHC、分层稀疏注意力与模型结构入口，便于对应论文和配置。
- **论文** [mHC: Manifold-Constrained Hyper-Connections](<https://arxiv.org/abs/2512.24880>) — 原始论文。读残差流扩展、双随机约束和融合实现的开销。
