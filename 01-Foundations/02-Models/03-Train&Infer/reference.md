<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 大模型生成范式 (DONE)

## 目录大纲

**大纲范围**　比较概率分解、训练目标及生成依赖，覆盖自回归预测、去噪和条件预测。

**贯穿模型写作切入点**　用两种 LLMSys 参考模型比较不同目标和生成范式的监督位置、词表开销及推理负载。

**核心命题**

 LLM 的本质是对序列概率分布进行建模。通过设计不同的概率分解方式、学习目标、条件信息与生成依赖关系，在模型表达能力、学习效率和生成效率之间取得平衡。

**开篇导入**

从同一个 Token 序列出发，区分模型学习的概率分布、训练阶段的监督目标以及推理阶段的生成过程。

建立概率建模、学习目标、生成机制三个技术维度，解释为什么预测多个 Token、并行计算多个 Token 和一次提交多个 Token 是不同的概念。

### 1. 概率建模与学习目标

- 序列联合概率的归一化、条件概率的链式分解与共享参数。区分目标偏移与可建模的历史跨度。
- 最大似然估计、负对数似然与交叉熵。
- 隐状态、LM Head 与词表概率分布。
- 自监督学习与预测目标的构造。
- Attention Mask、Loss Mask 与有效监督位置。
- Teacher Forcing 与训练阶段的并行计算。
- 训练与推理的条件差异及 Exposure Bias。
- Perplexity 与语言建模质量的评价边界。

### 2. 自回归预测

- Next-Token Prediction：单步条件概率预测。
- Multi-Token Prediction：多偏移未来信息监督。
- Parallel MTP：共享Backbone与独立偏移预测。
- Sequential MTP：条件链式预测与辅助模块。
- MTP 模块的参数共享与辅助损失。
- 预测跨度、条件依赖与未来表示学习。
- MTP Training Curriculum 与训练目标设计。
- Future Summary Prediction、Token Order Prediction 与 Latent Lookahead。区分未来监督的形式与提交前的隐空间计算。
- 从离散 Token 预测到未来语义及隐状态预测。

### 3. 去噪与条件预测

- 从完整前缀预测到部分可见信息恢复。
- Masked Language Modeling 与双向条件建模。
- Span Corruption：连续缺失片段恢复。
- Prefix Language Modeling 与条件生成。
- Fill-in-the-Middle：前后文条件下的自回归预测。
- UL2 与混合去噪学习目标。
- Mask-Predict 与迭代信息恢复。
- 输入破坏方式、预测粒度与条件信息的统一表达。
- 与掩码扩散和离散扩散模型与生成架构 (DONE)的衔接。

### 4. 序列生成范式

- Autoregressive Generation：逐 Token 条件生成。
- Non-Autoregressive Generation：多位置并行生成。
- Semi-Autoregressive Generation：块间顺序依赖与块内生成。
- Iterative Refinement：多轮预测与序列修正。
- Block Diffusion：自回归与迭代去噪的结合。
- Next Sequence Prediction：可变长度生成单位。
- 从概率分布到输出序列：Greedy、Sampling 与基本截断策略。
- Speculative Decoding：预测、验证与连续前缀提交。
- 生成粒度、顺序依赖、并行度与计算轮次的权衡。

### 5. LLMSys 模型仿真

- 基于 LLMSys-50B Dense 与 LLMSys-500B-A40 的统一分析口径。
- NTP、MTP 与掩码预测的有效监督位置分析。
- 词表规模、预测模块及参数共享方式的参数量分析。
- 不同预测目标的额外训练 FLOPs 与逻辑激活容量。
- 单 Token、多 Token、块级和迭代生成的计算轮次分析。
- 草稿长度、接受率与验证成本的敏感性分析。
- 三组仿真分别比较监督密度、词表与预测头开销、生成依赖与理论盈亏平衡。Batch 只用于说明验证形状。
- 学习效率、模型质量与生成效率之间的综合权衡。

**章节边界**

本节聚焦语言建模、预训练学习目标与生成依赖关系。

扩散过程、去噪目标、噪声调度与采样器归入 2.8 节。

强化学习、偏好优化与后训练目标归入第 3 章。

Attention 架构和递推状态分别归入 2.4、2.5 节。

推测 Decode的接受算法、草稿模型、树验证、状态回滚和调度实现归入 14.8 节。

非自回归模型的运行时执行与系统优化归入 14.12 节。

参考模型的实际配置以 model-spec.md 为准，额外预测模块、接受概率与执行成本均作为教学仿真变量，不将理论估算表述为实际测量结果。

## REFERENCE 资料与阅读定位

- **大学教材** [第 3 章 N-gram Language Models](<https://web.stanford.edu/~jurafsky/slp3/3.pdf>) — 、第 7 章 Transformers and Pretraining。

- **大学教材** [第 7 章 Transformers and Pretraining](<https://web.stanford.edu/~jurafsky/slp3/7.pdf>) — 对应原文「对应 1 训练、推理与学习目标」中的相关机制或论述。

- **开源源码** [modeling_llama.py](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/llama/modeling_llama.py>) — 、loss_utils.py。

- **开源源码** [loss_utils.py](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/loss/loss_utils.py>) — 对应原文「对应 1 训练、推理与学习目标」中的相关机制或论述。

- **官方文档** [CrossEntropyLoss](<https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>) — 对应原文「对应 1 训练、推理与学习目标」中的相关机制或论述。

- **原始论文** [Exposure Bias versus Self-Recovery](<https://aclanthology.org/2021.emnlp-main.415.pdf>) — 对应原文「对应 1 训练、推理与学习目标」中的相关机制或论述。

- **原始论文** [Gloeckle 等，Better & Faster Large Language Models via Multi-token Prediction（ICML 2024）](<https://arxiv.org/html/2404.19737>) — §2 与图 1，并对照附录的头部计算和训练速度。定位图 1 和多步预测头的训练目标，单列共享Backbone、预测头词表计算及推理加速适用条件。

- **原始论文** [ICML 正式记录](<https://proceedings.mlr.press/v235/gloeckle24a.html>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [DeepSeek-V3 Technical Report v2](<https://arxiv.org/html/2412.19437v2#S2.SS2>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [Pre-Training Curriculum for Multi-Token Prediction in Language Models](<https://aclanthology.org/2025.acl-long.1243.pdf>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries](<https://arxiv.org/html/2510.14751>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [Thinking into the Future: Latent Lookahead Training for Transformers](<https://arxiv.org/html/2603.20219v1>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [Predicting the Order of Upcoming Tokens Improves Language Modeling](<https://proceedings.mlr.press/v306/zuhri26a.html>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [Multi-Token Prediction Done Right](<https://arxiv.org/html/2610.38331>) — 对应原文「对应 2 自回归预测与未来信息监督」中的相关机制或论述。

- **原始论文** [Devlin 等，BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding（NAACL 2019）](<https://aclanthology.org/N19-1423.pdf#page=4>) — §3.1 Task #1 读取掩码位置与 80/10/10 构造，比较双向条件监督与因果目标偏移。

- **原始论文** [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](<https://arxiv.org/html/1910.10683>) — 对应原文「对应 3 去噪与条件预测」中的相关机制或论述。

- **原始论文** [Efficient Training of Language Models to Fill in the Middle](<https://arxiv.org/html/2207.14255>) — 对应原文「对应 3 去噪与条件预测」中的相关机制或论述。

- **原始论文** [UL2: Unifying Language Learning Paradigms](<https://arxiv.org/html/2205.05131>) — 对应原文「对应 3 去噪与条件预测」中的相关机制或论述。

- **原始论文** [Mask-Predict: Parallel Decoding of Conditional Masked Language Models](<https://aclanthology.org/D19-1633.pdf>) — 对应原文「对应 3 去噪与条件预测」中的相关机制或论述。

- **原始论文** [Simple and Effective Masked Diffusion Language Models](<https://arxiv.org/html/2406.07524>) — 对应原文「对应 3 去噪与条件预测」中的相关机制或论述。

- **原始论文** [Non-Autoregressive Neural Machine Translation](<https://arxiv.org/html/1711.02281>) — 对应原文「对应 4 序列生成范式」中的相关机制或论述。

- **原始论文** [Semi-Autoregressive Neural Machine Translation](<https://aclanthology.org/D18-1044.pdf>) — 对应原文「对应 4 序列生成范式」中的相关机制或论述。

- **原始论文** [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](<https://arxiv.org/html/2503.09573>) — 对应原文「对应 4 序列生成范式」中的相关机制或论述。

- **原始论文** [Sequential Diffusion Language Models](<https://arxiv.org/html/2509.24007v1>) — 对应原文「对应 4 序列生成范式」中的相关机制或论述。

- **官方文档** [Generation](<https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation>) — 对应原文「对应 4 序列生成范式」中的相关机制或论述。

- **原始论文** [Fast Inference from Transformers via Speculative Decoding](<https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf>) — 对应原文「对应 4 序列生成范式」中的相关机制或论述。

- **原始论文** [Cut Your Losses in Large-Vocabulary Language Models](<https://arxiv.org/html/2411.09009v2#S4>) — 对应原文「对应 5 LLMSys 模型仿真」中的相关机制或论述。

- **同一资料的原文链接** [Better & Faster Large Language Models via Multi-token Prediction](<https://arxiv.org/html/2404.19737v1>) — 、ICML 正式记录。

- **同一资料的原文链接** [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](<https://aclanthology.org/N19-1423.pdf>) — 对应原文「对应 3 去噪与条件预测」中的相关机制或论述。

- **内部资料** [LLMSys 参考模型与计算规范 V1.2](../../../model-spec.md) — 对应原文「对应 5 LLMSys 模型仿真」中的相关机制或论述。

- **编写说明** [算例与证据核对](../../../model-spec.md) — 按作者修订后的五节归档。论文中的训练结果保留原实验条件。LLMSys 仿真参数按书内规格及明确标注的教学假设取值。 训练侧核对 给无 padding、无跨文档标签且已包含 BOS/EOS 的长度 $S$ 单文档，偏移 $k$ 有 $\max(S-k,0)$ 个标签对，掩码预测计入实际被选作标签的位置。用共同长度 8192 验算 NTP 和第二偏移分别为 8191、8190 对。对比有明确选位后才投影的实现，与全长投影后按 Loss Mask 忽略标签的实现。两者有效标签数可相同，词表投影 FLOPs 和逻辑激活可能不同。对应 BERT §3.1、Gloeckle 图 2 与上面的 Transformers 源码。 仿真口径 Leviathan 等 Algorithm 1 与 §3.1：由连续前缀概率推导期望提交数，以固定条件接受率和归一化整轮成本比较理论盈亏平衡。DSpark 的调度和真实部署读数归入 14.8 节。 掩码与生成依赖 T5 图 2–3 对应 span corruption 和可见性，UL2 图 3 对应混合目标，Mask-Predict 图 1 对应迭代更新。生成范式对照优先选 Wang 等图 1 及 SDLM 图 1(a)–(c)。公开稿采用原图前核对面板、图号和使用依据，必要时依据原文独立绘制。

- **编写说明** [图表与引用说明](#目录大纲) — 预测头数据流 候选原图为 Gloeckle 图 1 上半部和 DeepSeek-V3 图 3，对照条件输入与词表头共享，补一张同一序列的逐偏移标签表。图 1 下半部的基准结果仅在讨论原训练条件时使用。 作者草图重绘 分别展示同一自回归模型的训练与推理形态、三种预测结构、五种学习目标的条件可见性、四种生成计算形态。链式图标清楚真实中间 Token 与生成草稿条件，迭代图注明也可用于块内。
