<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.3 异构推理与调度

**大纲范围**　GPU、NPU 与数字存算异构资源池；模型状态兼容、KV/Activation 数据传输、跨设备内存访问；计算任务分配、拓扑感知调度、缓存感知路由、动态负载均衡；异构计算协同与服务成本优化

**贯穿模型写作切入点**　按副本、并行组、缓存命中、冷启动和队列长度建立扩缩与放置预算。

## TP/PP/EP/DP 与 Cache Affinity

- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。
- **官方资料** [vLLM expert parallel deployment](<https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/>) — 官方文档。对照 EP、all-to-all backend、EPLB 和部署拓扑。
- **论文** [Mooncake: Trading More Storage for Less Computation](<https://www.usenix.org/conference/fast25/presentation/qin>) — 原始论文。看池化存储、远程 KV、负载偏斜与缓存命中。

## Autoscaling、Scale-to-Zero 与 SLO

- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **官方资料** [KServe autoscaling](<https://kserve.github.io/website/docs/model-serving/generative-inference/autoscaling>) — 官方文档。对照指标、冷启动、扩缩和并发设置。
- **官方资料** [Gateway API Inference Extension](<https://gateway-api-inference-extension.sigs.k8s.io/>) — 项目文档。看 InferencePool、endpoint picker 和路由插件架构。
