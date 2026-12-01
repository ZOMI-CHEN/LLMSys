<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.7 Agent 分布式计算

**大纲范围**　多任务并发与单任务计算扩展；任务分解、依赖关系、关键路径、并行执行、动态委派与结果融合；多 Agent 通信、共享状态与一致性；模型、工具及环境资源池、任务调度与计算预算；Agentic Scaling、Multi-Agent Scaling；任务质量、执行时延与 Cost per Task

**贯穿模型写作切入点**　用同一模型池比较 gateway、路由、调度与 KV affinity 对 P99 和 goodput 的影响。

## NVIDIA Dynamo 与 KV-aware Routing

- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **官方资料** [NVIDIA Dynamo: Disaggregated Serving](<https://docs.dynamo.nvidia.com/dynamo/dev/cli/disaggregated-serving/overview>) — 官方文档。查 P/D worker、路由、注册及 KV 传输。
- **论文** [Mooncake: Trading More Storage for Less Computation](<https://www.usenix.org/conference/fast25/presentation/qin>) — 原始论文。看池化存储、远程 KV、负载偏斜与缓存命中。

## llm-d、Gateway、Router 与 Kubernetes

- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **工程教程** [llm-d P/D disaggregation guide](<https://github.com/llm-d/llm-d/blob/main/guides/pd-disaggregation/README.md>) — 官方指南。查看 Kubernetes 里的独立 worker、调度器和基准方法。
- **官方资料** [Gateway API Inference Extension](<https://gateway-api-inference-extension.sigs.k8s.io/>) — 项目文档。看 InferencePool、endpoint picker 和路由插件架构。
