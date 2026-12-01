<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.1 分布式推理架构

**大纲范围**　从单引擎到集群推理服务；模型并行、资源池化、请求分发；业务面、控制面、计算面与存储面；分布式推理执行流程、服务吞吐、时延与单 Token 成本

## 分布式推理架构与性能模型

**贯穿模型写作切入点**　比较两类模型在共置与分离 TP/PP/EP 下的资源池利用率和满足 SLO 的请求吞吐。

### Aggregated、Disaggregated 与资源池

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **论文** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](<https://arxiv.org/abs/2311.18677>) — 原始论文。比较阶段拆分、资源异构和不同负载下的调度。

### TP/PP/EP、TTFT/TPOT 与 SLO

- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **官方资料** [vLLM expert parallel deployment](<https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/>) — 官方文档。对照 EP、all-to-all backend、EPLB 和部署拓扑。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。

## 端到端系统实践

**贯穿模型写作切入点**　构造两模型的端到端对照表，扫负载、上下文和工具等待，记录 KV 传输、每任务成本和成功率。

### 50B Dense 与 PD 分离

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **论文** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](<https://arxiv.org/abs/2311.18677>) — 原始论文。比较阶段拆分、资源异构和不同负载下的调度。

### 500B-A40 与 MoE 拓扑

- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **论文** [Mooncake: Trading More Storage for Less Computation](<https://www.usenix.org/conference/fast25/presentation/qin>) — 原始论文。看池化存储、远程 KV、负载偏斜与缓存命中。

### Agent Workload、瓶颈与成本优化

- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **工程教程** [OpenAI Agents SDK: Tracing](<https://openai.github.io/openai-agents-python/tracing/>) — 沿 trace 和 span 的层级追踪模型、工具、交接与任务级用量。
- **标准规范** [OpenTelemetry GenAI semantic conventions](<https://opentelemetry.io/docs/specs/semconv/gen-ai/>) — 规范。查看模型调用、Agent 操作和 token 用量的字段及稳定性状态。
- **论文** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/abs/2512.08296>) — 原始论文。比较等预算下不同拓扑，检查任务结构、协调开销与错误放大的关系。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。
