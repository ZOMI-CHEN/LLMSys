<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.8 推测 Decode与并行生成

**大纲范围**　Draft Model、Self-Speculation、Speculative Sampling、EAGLE、MTP；Tree Verification、Token Acceptance、状态回滚；动态推测长度、接受率、验证开销与单 Token 成本优化

**贯穿模型写作切入点**　扫 draft 质量和一次校验长度，以接受 token 数、额外显存和 TPOT 衡量两模型。

## Draft Model、Acceptance Rate 与动态计算

- **课程讲义** [Stanford MS&E 319, Lecture 10: Speculative Decoding and Efficient Inference](<https://web.stanford.edu/class/msande319/lectures/lecture-10-slides-animated.pdf>) — 沿草稿、验证和接受概率的示意图理解收益，结合每步实际时间估算加速。
- **工程教程** [vLLM: Speculative Decoding](<https://docs.vllm.ai/en/stable/features/spec_decode/>) — 对照草稿模型、EAGLE、MTP 等配置和吞吐限制，映射到生成与验证路径。
- **论文** [Fast Inference from Transformers via Speculative Decoding](<https://arxiv.org/abs/2211.17192>) — 原始论文。推导 draft、target 校验、精确采样与接受率。
- **课程讲义** [Stanford MS&E 319: Efficient Generative Language Models](<https://web.stanford.edu/class/msande319/>) — 大学课程。查 prefill/decode、speculative decoding、系统部署和端到端服务的课件。

## EAGLE-3、MTP、Medusa 与 Tree Verification

- **课程讲义** [Stanford MS&E 319, Lecture 10: Speculative Decoding and Efficient Inference](<https://web.stanford.edu/class/msande319/lectures/lecture-10-slides-animated.pdf>) — 沿草稿、验证和接受概率的示意图理解收益，结合每步实际时间估算加速。
- **工程教程** [vLLM: Speculative Decoding](<https://docs.vllm.ai/en/stable/features/spec_decode/>) — 对照草稿模型、EAGLE、MTP 等配置和吞吐限制，映射到生成与验证路径。
- **论文** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](<https://arxiv.org/abs/2503.01840>) — 原始论文。读特征选择、树验证和 acceptance length。
- **论文** [Better & Faster Large Language Models via Multi-token Prediction](<https://arxiv.org/abs/2404.19737>) — 原始论文。对照多个预测头、样本效率与推测 Decode。
- **论文** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](<https://arxiv.org/abs/2401.10774>) — 原始论文。看多个预测头、树 attention 和接受策略。
