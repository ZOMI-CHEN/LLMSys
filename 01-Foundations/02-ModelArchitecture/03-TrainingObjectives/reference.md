<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 序列建模与生成范式

**核心命题**

语言模型的本质是对序列概率分布进行建模。通过设计不同的概率分解方式、学习目标、条件信息与生成依赖关系，在模型表达能力、学习效率和生成效率之间取得平衡。

## 0. 大模型的训练与推理

从同一个 Token 序列出发，区分模型学习的概率分布、训练阶段的监督目标以及推理阶段的生成过程。

建立概率建模、学习目标、生成机制三个技术维度，解释为什么预测多个 Token、并行计算多个 Token 和一次提交多个 Token 是不同的概念。

## 1. 概率建模与学习目标

- 序列联合概率与条件概率的链式分解。
- 最大似然估计、负对数似然与交叉熵。
- 隐状态、LM Head 与词表概率分布。
- 自监督学习与预测目标的构造。
- Attention Mask、Loss Mask 与有效监督位置。
- Teacher Forcing 与训练阶段的并行计算。
- 训练与推理的条件差异及 Exposure Bias。
- Perplexity 与语言建模质量的评价边界。

## 2. 自回归预测

- Next-Token Prediction：单步条件概率预测。
- Multi-Token Prediction：多偏移未来信息监督。
- Parallel MTP：共享主干与独立偏移预测。
- Sequential MTP：条件链式预测与辅助模块。
- MTP 模块的参数共享与辅助损失。
- 预测跨度、条件依赖与未来表示学习。
- MTP Training Curriculum 与训练目标设计。
- Future Summary Prediction 与 Latent Lookahead。
- 从离散 Token 预测到未来语义及隐状态预测。

## 3. 去噪与条件预测

- 从完整前缀预测到部分可见信息恢复。
- Masked Language Modeling 与双向条件建模。
- Span Corruption：连续缺失片段恢复。
- Prefix Language Modeling 与条件生成。
- Fill-in-the-Middle：前后文条件下的自回归预测。
- UL2 与混合去噪学习目标。
- Mask-Predict 与迭代信息恢复。
- 输入破坏方式、预测粒度与条件信息的统一表达。
- 与掩码扩散和离散扩散语言模型的衔接。

## 4. 序列生成范式

- Autoregressive Generation：逐 Token 条件生成。
- Non-Autoregressive Generation：多位置并行生成。
- Semi-Autoregressive Generation：块间顺序依赖与块内生成。
- Iterative Refinement：多轮预测与序列修正。
- Block Diffusion：自回归与迭代去噪的结合。
- Next Sequence Prediction：可变长度生成单位。
- 从概率分布到输出序列：Greedy、Sampling 与基本截断策略。
- Speculative Decoding：预测、验证与连续前缀提交。
- 生成粒度、顺序依赖、并行度与计算轮次的权衡。

## 5. LLMSys 模型仿真

- 基于 LLMSys-50B Dense 与 LLMSys-500B-A40 的统一分析口径。
- NTP、MTP 与掩码预测的有效监督位置分析。
- 词表规模、预测模块及参数共享方式的参数量分析。
- 不同预测目标的额外训练 FLOPs 与逻辑激活容量。
- 单 Token、多 Token、块级和迭代生成的计算轮次分析。
- 草稿长度、接受率与验证成本的敏感性分析。
- 不同 Batch 下生成并行度与计算资源的关系。
- 学习效率、模型质量与生成效率之间的综合权衡。

**章节边界**

本节聚焦语言建模、预训练学习目标与生成依赖关系。

扩散过程、去噪目标、噪声调度与采样器归入 2.8 节。

强化学习、偏好优化与后训练目标归入第 3 章。

Attention 架构和递推状态分别归入 2.4、2.5 节。

推测解码的接受算法、草稿模型、树验证、状态回滚和调度实现归入 14.8 节。

非自回归模型的运行时执行与系统优化归入 14.12 节。

参考模型的实际配置以 model-spec.md 为准，额外预测模块、接受概率与执行成本均作为教学仿真变量，不将理论估算表述为实际测量结果。