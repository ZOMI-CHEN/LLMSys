<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.4 推理请求调度

**大纲范围**　Static/Dynamic/Continuous Batching、Iteration-level Scheduling；Chunked Prefill、Token Budget、Admission Control、Preemption；大 Batch 吞吐调度、小 Batch 低时延调度、Batch Size 自适应；异步调度、静态图规格匹配、Padding 开销；SLO-aware Scheduling、吞吐与时延优化

**贯穿模型写作切入点**　对比两模型在混合长短请求中的排队、KV 分配、抢占和批处理决策。

## Scheduler、Model Runner、Sampler 与 Continuous Batching

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [Orca: A Distributed Serving System for Transformer-Based Generative Models](<https://www.usenix.org/conference/osdi22/presentation/yu>) — 原始论文。读 iteration-level scheduling 和 selective batching。
- **官方资料** [vLLM documentation](<https://docs.vllm.ai/en/stable/>) — 官方文档。按架构、scheduler、量化与并行策略查看版本和实现。

## KV Manager 与 Preemption

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。
- **论文** [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>) — 原始论文。分析 chunked prefill、decode stall 和吞吐–延迟曲线。
