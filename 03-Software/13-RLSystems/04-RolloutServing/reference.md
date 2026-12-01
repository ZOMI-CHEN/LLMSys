<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.4 Rollout 推理加速

**大纲范围**　Parallel Rollout、Group Sampling、Shared Prefix；Continuous Batching、Speculative Decoding 在 RL 中的应用；Long-CoT Rollout、长尾生成、Tail Batching、Partial Rollout、RollPacker；采样并行、有效轨迹生成与推理吞吐优化

**贯穿模型写作切入点**　固定每组采样数、长度上限和有效样本比，比较吞吐与 KV 峰值。

## vLLM、SGLang、Dynamic Batching 与 KV Cache

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **技术博客** [LMSYS: Fast and Expressive LLM Inference with RadixAttention and SGLang](<https://www.lmsys.org/blog/2024-01-17-sglang/>) — 由作者的 radix tree 和共享前缀图解释 cache lookup、分支生成及服务收益。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **官方资料** [vLLM documentation](<https://docs.vllm.ai/en/stable/>) — 官方文档。按架构、scheduler、量化与并行策略查看版本和实现。
- **论文** [SGLang: Efficient Execution of Structured Language Model Programs](<https://arxiv.org/abs/2312.07104>) — 原始论文。读 RadixAttention、结构化生成与 KV 共享。

## Long CoT、GRPO/DAPO/GSPO 与 Group Sampling

- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **论文** [DeepSeekMath](<https://arxiv.org/abs/2402.03300>) — 技术报告。读 GRPO 的群组相对优势、策略比值和 KL。
- **论文** [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](<https://arxiv.org/abs/2503.14476>) — 原始论文。读 Clip-Higher、Dynamic Sampling、token-level loss 和过长样本处理。
- **论文** [Group Sequence Policy Optimization](<https://arxiv.org/abs/2507.18071>) — 原始论文。对比 sequence-level 比值、clipping 和 MoE 训练稳定性。
