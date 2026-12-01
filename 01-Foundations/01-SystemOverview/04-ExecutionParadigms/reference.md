<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.4 大模型执行范式

**大纲范围**　Training Infra、Inference Infra、Agentic Infra；从 Tensor、Model、Token 到 Task 的计算抽象；训练、推理与 Agent 的工作负载、资源组织与优化目标；系统执行范式对比

## 大模型系统的计算与数据流

**贯穿模型写作切入点**　逐层记录权重与激活形状，标出 backward 才出现的梯度，以及自回归 decode 持续读取的 KV。

### Token、Weight 与 Activation

- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **图文教程** [Harvard NLP: The Annotated Transformer](<https://nlp.seas.harvard.edu/annotated-transformer/>) — 原论文的逐模块 PyTorch 实现，适合跟读 mask、残差、FFN 和 encoder-decoder 数据流。
- **论文** [Attention Is All You Need](<https://arxiv.org/abs/1706.03762>) — 原始论文。读模型架构和复杂度表，追踪 attention、FFN 与残差路径。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。

### Forward、Backward 与 Gradient

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **论文** [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](<https://arxiv.org/abs/1910.02054>) — 原始论文。分别推导三阶段显存减法和通信流量。

### Prefill、Decode 与 KV Cache

- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **原理教程** [Hugging Face: Caching](<https://huggingface.co/docs/transformers/main/en/cache_explanation>) — 用自回归循环解释复用 K/V、cache position、attention mask，包含简化生成示例。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。

## 从 AI Infra 到 Agentic Infra

**贯穿模型写作切入点**　给两类模型同一 Agent 任务，分别记录训练成本、推理调用、工具等待与轨迹 trace 的归属。

### Training Infra 与 Inference Infra

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。

### Agent Harness 与 Sandbox

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。
- **论文** [Firecracker: Lightweight Virtualization for Serverless Applications](<https://www.usenix.org/conference/nsdi20/presentation/agache>) — 原始论文。读 microVM 架构、启动、资源开销和隔离边界。

### Gateway 与 Observability

- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **官方资料** [Langfuse tracing](<https://langfuse.com/docs/observability/overview>) — 官方文档。查看 session、trace、generation、用量和费用字段。
- **官方资料** [NVIDIA Dynamo: Disaggregated Serving](<https://docs.dynamo.nvidia.com/dynamo/dev/cli/disaggregated-serving/overview>) — 官方文档。查 P/D worker、路由、注册及 KV 传输。
- **标准规范** [OpenTelemetry GenAI semantic conventions](<https://opentelemetry.io/docs/specs/semconv/gen-ai/>) — 规范。查看模型调用、Agent 操作和 token 用量的字段及稳定性状态。

## 大模型计算流程与架构性能特征

**贯穿模型写作切入点**　按层标注张量形状，分别估算 attention、FFN 或激活专家、logits 的 FLOPs；激活参数与 KV 容量单独记录。

### Token、Embedding、Attention、Logits

- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **图文教程** [Harvard NLP: The Annotated Transformer](<https://nlp.seas.harvard.edu/annotated-transformer/>) — 原论文的逐模块 PyTorch 实现，适合跟读 mask、残差、FFN 和 encoder-decoder 数据流。
- **技术博客** [The Illustrated Transformer](<https://jalammar.github.io/illustrated-transformer/>) — 用逐张图展示 Q/K/V、并行 attention heads 和 encoder-decoder attention。
- **论文** [Attention Is All You Need](<https://arxiv.org/abs/1706.03762>) — 原始论文。读模型架构和复杂度表，追踪 attention、FFN 与残差路径。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。

### FFN、MoE 与激活参数

- **技术博客** [Sebastian Raschka: SwiGLU in Modern LLMs](<https://sebastianraschka.com/faq/docs/swiglu-modern-llms.html>) — 用代码和形状说明为什么有两个输入投影、逐元素门控和一个输出投影。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **论文** [DeepSeekMoE](<https://arxiv.org/abs/2401.06066>) — 原始论文。对照细粒度专家、共享专家、总参数与激活参数。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

### FLOPs 与 KV Cache

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **原理教程** [Hugging Face: Caching](<https://huggingface.co/docs/transformers/main/en/cache_explanation>) — 用自回归循环解释复用 K/V、cache position、attention mask，包含简化生成示例。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>) — 原始论文。读页表、copy-on-write、调度和碎片对吞吐的影响。

## 关联章节

- [4.1 Agent 计算范式](../../04-Agents/01-AgentWorkload/reference.md)
- [12.1 预训练执行流程](../../../03-Software/12-PreTraining/01-TrainingFlow/reference.md)
- [14.1 大模型推理执行流程](../../../03-Software/14-Inference/01-InferenceFlow/reference.md)
- [15.5 Agent 执行架构](../../../03-Software/15-DistributedServing/05-AgentExecution/reference.md)
