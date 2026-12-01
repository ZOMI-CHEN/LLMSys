<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.10 新架构与预测式学习

**大纲范围**　状态空间：SSM、SSD、Mamba；递归状态：RWKV、RetNet；预测式表征学习：JEPA、V-JEPA、Latent Prediction；状态压缩、并行递归与潜空间建模

**贯穿模型写作切入点**　把两类 Transformer 的 KV 容量曲线和 SSM 的递推状态曲线放到同一横轴，混合模型按层累加。

## SSM、Mamba-2 与 SSD

- **技术博客** [Hugging Face: Introduction to State Space Models](<https://huggingface.co/blog/lbourdois/get-on-the-ssm-train>) — 从连续动力学与离散化讲到卷积、递推和 SSM 序列计算。
- **图文教程** [Linear Attention, Visualized: From Mamba-2 to Kimi Delta Attention](<https://snowchord.com/blog/linear-attention-visualized/>) — 用状态矩阵可视化讲衰减、低秩更新、擦除和 chunk 并行。
- **源码教程** [Mamba and Mamba-2 Reference Implementations](<https://github.com/state-spaces/mamba>) — 结合最小模块和配置对照 recurrent state、selective scan 和 SSD 实现入口。
- **论文** [Mamba](<https://arxiv.org/abs/2312.00752>) — 原始论文。读选择性 SSM 与硬件感知扫描。
- **论文** [Transformers are SSMs: Structured State Space Duality](<https://arxiv.org/abs/2405.21060>) — 原始论文。读 SSD、分块计算和 recurrent state。

## RWKV 与 RetNet

- **技术博客** [Hugging Face: Introduction to State Space Models](<https://huggingface.co/blog/lbourdois/get-on-the-ssm-train>) — 从连续动力学与离散化讲到卷积、递推和 SSM 序列计算。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **原理教程** [RWKV Wiki: RWKV Architecture](<https://wiki.rwkv.com/>) — 从项目教程定位时序和通道混合、循环状态及典型推理配置。
- **论文** [RWKV: Reinventing RNNs for the Transformer Era](<https://arxiv.org/abs/2305.13048>) — 原始论文。读时间混合、训练并行与递推推理。
- **论文** [Retentive Network](<https://arxiv.org/abs/2307.08621>) — 原始论文。对比 parallel、recurrent 和 chunkwise 三种表示。

## Jamba 与 State Cache

- **技术博客** [AI21: Introducing Jamba](<https://www.ai21.com/blog/announcing-jamba/>) — 从作者图示解读 Mamba、Attention 与 MoE 的组合，以及 recurrent state 和 KV 的内存贡献。
- **技术博客** [Hugging Face: Introduction to State Space Models](<https://huggingface.co/blog/lbourdois/get-on-the-ssm-train>) — 从连续动力学与离散化讲到卷积、递推和 SSM 序列计算。
- **源码教程** [Mamba and Mamba-2 Reference Implementations](<https://github.com/state-spaces/mamba>) — 结合最小模块和配置对照 recurrent state、selective scan 和 SSD 实现入口。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **论文** [Jamba: A Hybrid Transformer-Mamba Language Model](<https://arxiv.org/abs/2403.19887>) — 技术报告。提取 SSM/attention/MoE 层配比及内存数据。
