<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.7 MoE 推理加速

**大纲范围**　EP/TP/DP、Grouped GEMM、Fused MoE、DeepGEMM、DeepEP；Expert Residency、Expert Cache、Weight Prefetch；专家负载均衡、Dispatch/Compute/Combine Pipeline；大 Batch 专家计算聚合、小 Batch 稀疏专家执行、专家激活覆盖率与权重复用；专家执行优化

**贯穿模型写作切入点**　对 MoE 一次 decode step 计算专家利用率、all-to-all 和 offload，沿相同 GPU 数比较 Dense。

## Router、Expert GEMM、All-to-All 与 EPLB

- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **官方资料** [vLLM expert parallel deployment](<https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/>) — 官方文档。对照 EP、all-to-all backend、EPLB 和部署拓扑。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **源码教程** [DeepSeek Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) — 官方实现。读分组、专家复制和 GPU 映射。

## Expert Cache 与 Weight Prefetch

- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **论文** [MoE-Infinity: Activation-Aware Expert Offloading](<https://arxiv.org/abs/2401.14361>) — 原始论文。看专家访问分布、prefetch 与 expert-cache 命中。
- **论文** [Fast Inference of Mixture-of-Experts Language Models with Offloading](<https://arxiv.org/abs/2312.17238>) — 原始论文。看 Mixtral 专家访问时间局部性、混合量化和缓存。
