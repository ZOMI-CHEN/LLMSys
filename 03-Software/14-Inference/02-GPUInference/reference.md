# 14.2 GPU 推理架构

**大纲范围**　动态推理架构：Scheduler、Cache Manager、Model Runner、Sampler；动态 Kernel、算子库、局部图编译、CUDA Graph、Device Runtime；推理并行：TP、PP、DP、EP、CP；大 Batch 并行计算、权重复用、小 Batch 低时延执行；并行策略选择、CPU 调度开销、Host-Device 执行重叠与硬件执行；vLLM、SGLang、DeepInfer

**贯穿模型写作切入点**　固定模型、硬件、并发与输出长度，记录三引擎的 graph 命中和 cache 利用。

## vLLM 与 PagedAttention

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **官方资料** [vLLM documentation](<https://docs.vllm.ai/en/stable/>) — 官方文档。按架构、scheduler、量化与并行策略查看版本和实现。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。

## SGLang 与 RadixAttention

- **技术博客** [LMSYS: Fast and Expressive LLM Inference with RadixAttention and SGLang](<https://www.lmsys.org/blog/2024-01-17-sglang/>) — 由作者的 radix tree 和共享前缀图解释 cache lookup、分支生成及服务收益。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [SGLang: Efficient Execution of Structured Language Model Programs](<https://arxiv.org/abs/2312.07104>) — 原始论文。读 RadixAttention、结构化生成与 KV 共享。

## TensorRT-LLM、Compiled Engine 与 CUDA Graph

- **技术博客** [PyTorch: Accelerating PyTorch with CUDA Graphs](<https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/>) — 用 capture 和 replay 示例说明 CPU launch 开销、静态地址与迭代速度。
- **工程教程** [TensorRT-LLM: Disaggregated Serving](<https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html>) — 跟读 context/generation worker、KV transfer 和请求到达策略。
- **官方资料** [NVIDIA TensorRT-LLM documentation](<https://nvidia.github.io/TensorRT-LLM/>) — 官方文档。按 engine/runtime、动态 batching、CUDA Graph 和量化路径阅读。
- **官方资料** [PyTorch CUDA semantics: CUDA Graphs](<https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs>) — 官方文档。查 capture、静态地址、replay 和 allocator pool。
