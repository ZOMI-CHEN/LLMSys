<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.5 Linear Attention 与混合架构

**大纲范围**　Linear Attention、Delta Rule、Gated DeltaNet、KDA、Gated Attention；Full/Linear Attention 混合、State Cache；Qwen3-Next、Kimi Linear

**贯穿模型写作切入点**　分开比较 prefill 的 chunk 并行以及 decode 的固定状态读写，注明混合全注意力层仍保留的 KV。

## Linear Attention

- **图文教程** [Linear Attention, Visualized: From Mamba-2 to Kimi Delta Attention](<https://snowchord.com/blog/linear-attention-visualized/>) — 用状态矩阵可视化讲衰减、低秩更新、擦除和 chunk 并行。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **论文** [Gated Delta Networks](<https://arxiv.org/abs/2412.06464>) — 原始论文。比较门控衰减、Delta 更新和混合注意力配置。
- **论文** [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](<https://arxiv.org/abs/2006.16236>) — 原始论文。用核特征重排推导递推状态和线性复杂度。

## Delta Rule 与 GDN

- **图文教程** [Linear Attention, Visualized: From Mamba-2 to Kimi Delta Attention](<https://snowchord.com/blog/linear-attention-visualized/>) — 用状态矩阵可视化讲衰减、低秩更新、擦除和 chunk 并行。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **源码教程** [NVIDIA: Gated DeltaNet-2 Implementation](<https://github.com/NVlabs/GatedDeltaNet-2/>) — 结合作者示意和运行代码辨认门控、状态更新与 Q/K/V 关系。
- **论文** [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](<https://arxiv.org/abs/2406.06484>) — 原始论文。读 Delta Rule、chunkwise 并行和状态更新。
- **论文** [Gated Delta Networks](<https://arxiv.org/abs/2412.06464>) — 原始论文。比较门控衰减、Delta 更新和混合注意力配置。

## Qwen3-Next 与 Kimi Linear

- **图文教程** [Linear Attention, Visualized: From Mamba-2 to Kimi Delta Attention](<https://snowchord.com/blog/linear-attention-visualized/>) — 用状态矩阵可视化讲衰减、低秩更新、擦除和 chunk 并行。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **源码教程** [NVIDIA: Gated DeltaNet-2 Implementation](<https://github.com/NVlabs/GatedDeltaNet-2/>) — 结合作者示意和运行代码辨认门控、状态更新与 Q/K/V 关系。
- **技术报告** [Qwen3-Next](<https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking>) — 官方报告。定位 Gated DeltaNet、稀疏 MoE 和混合 block 配置。
- **论文** [Kimi Linear](<https://arxiv.org/abs/2510.26692>) — 原始论文。看 KDA 的通道级门控、混合结构及 decode 吞吐。
