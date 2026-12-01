<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.5 KV Cache 管理

**大纲范围**　PagedAttention、KV Block、Page Table、Copy-on-Write；Prefix Cache、RadixAttention、缓存共享、Eviction；KV Offload、Cache Layout、缓存命中率、数据搬移与重计算成本

## KV Cache 管理与缓存复用

**贯穿模型写作切入点**　为两模型按 KV layout 推导每 block 字节与共享率，比较复制、回收和卸载。

### KV Block、Page Table 与 Copy-on-Write

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。

### Prefix Cache、Eviction 与 Offload

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **官方资料** [vLLM Automatic Prefix Caching design](<https://docs.vllm.ai/en/stable/design/prefix_caching/>) — 官方设计。看 block hash、回收、prefix 共享与缓存边界。
- **官方资料** [LMCache documentation](<https://docs.lmcache.ai/>) — 官方文档。查 CPU、本地和远端 KV 层、chunk、索引与回收。

## 两类模型的推理分析

**贯穿模型写作切入点**　按多个 batch/上下文长度计算两模型 KV、专家流量、每秒 token 与满足 SLO 的单位成本。

### 50B Dense：KV Cache 与 Tokens/s

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。

### 500B-A40：Expert Traffic 与成本

- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **官方资料** [vLLM expert parallel deployment](<https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/>) — 官方文档。对照 EP、all-to-all backend、EPLB 和部署拓扑。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
