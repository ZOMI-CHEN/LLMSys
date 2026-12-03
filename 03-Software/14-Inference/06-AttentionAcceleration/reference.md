<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.6 Attention 加速

**大纲范围**　Prefill/Decode Attention 计算特征；FlashAttention、FlashDecoding、FlashMLA、FlashInfer；Split-KV、Online Softmax、分块计算、稀疏访问；算子融合、Attention 数据流与访存优化

本节待撰写。

## 研究入口

- **官方资料** [FlashAttention 实现](<https://github.com/Dao-AILab/flash-attention>) — 对照实现支持的张量形状、精度和硬件，区分计算开销与访存开销。

## 关联章节

- [2.4 Attention 架构演进 (DONE)](../../../01-Foundations/02-ModelArchitecture/04-AttentionVariants/reference.md)
- [12.9 训练加速算法](../../12-PreTraining/09-TrainingAcceleration/reference.md)
- [14.5 KV Cache 管理](../05-KVCache/reference.md)
- [14.10 长上下文与混合架构推理](../10-LongContext/reference.md)
