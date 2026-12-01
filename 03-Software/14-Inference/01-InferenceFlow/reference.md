<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.1 大模型推理执行流程

**大纲范围**　从输入请求到输出 Token；Prefill 与 Decode 的逐层执行、张量形状、KV 状态生成与更新；Logits Processing、Temperature、Top-k、Top-p、Structured Output 与流式输出；50B Dense、500B-A40 MoE 的大小 Batch 计算与访存分析；推理时延组成、资源消耗与成本瓶颈

## 推理完整执行流程

**贯穿模型写作切入点**　以单请求为例给两模型画 tokenizer、scheduler、prefill、逐 token 生成和 streaming 输出的数据流。

### Tokenization、Prefill、Decode 与 Sampling

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **课程讲义** [Stanford MS&E 319: Efficient Generative Language Models](<https://web.stanford.edu/class/msande319/>) — 大学课程。查 prefill/decode、speculative decoding、系统部署和端到端服务的课件。
- **官方资料** [vLLM documentation](<https://docs.vllm.ai/en/stable/>) — 官方文档。按架构、scheduler、量化与并行策略查看版本和实现。

### Request Lifecycle、调度与输出

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [Orca: A Distributed Serving System for Transformer-Based Generative Models](<https://www.usenix.org/conference/osdi22/presentation/yu>) — 原始论文。读 iteration-level scheduling 和 selective batching。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。

## Prefill/Decode 计算与性能模型

**贯穿模型写作切入点**　固定上下文和并发，分别估算 prefill FLOPs、decode 读取量，再用负载扫点绘制 TTFT、TPOT 和 P99。

### GEMM/GEMV 与 Compute/Memory-bound

- **工程教程** [NVIDIA Matrix Multiplication Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html>) — 用 M/N/K 推导 GEMM 强度，阅读 tile quantization 和 GEMV 退化示例。
- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **课程讲义** [Stanford MS&E 319: Efficient Generative Language Models](<https://web.stanford.edu/class/msande319/>) — 大学课程。查 prefill/decode、speculative decoding、系统部署和端到端服务的课件。
- **官方资料** [Roofline: An Insightful Visual Performance Model](<https://escholarship.org/uc/item/78h8v7mr>) — 原始资料。用 operational intensity 与计算、带宽上限估计性能，并区分各存储层的字节。
- **论文** [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>) — 原始论文。分析 chunked prefill、decode stall 和吞吐–延迟曲线。

### TTFT、TPOT、Goodput 与 P99

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。
