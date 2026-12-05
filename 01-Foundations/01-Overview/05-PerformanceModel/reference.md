<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.5 评价指标与性能建模

**大纲范围**　负载建模：FLOPs、Memory Footprint、Memory Access、Communication Volume；性能建模：Arithmetic Intensity、Roofline、Memory Wall、α-β Model、Amdahl's Law、Little's Law；训练指标：MFU、HFU、Scaling Efficiency；推理指标：Tokens/s、TTFT、TPOT、Goodput、P99；Agent 指标：Task Success、Cost per Task；能效与 TCO；端到端性能分析：理论上限、执行时间分解、瓶颈定位、Profiler/Execution Trace/Hardware Counter、优化收益验证；理论、估算、仿真与实测口径

## 大模型系统性能模型

**贯穿模型写作切入点**　用同一精度核算 Dense 与 MoE 驻留字节、活跃权重读取、激活和 peer traffic，再给 GEMM、decode 和 all-to-all 各画一张 roofline。

### FLOPs、Memory Footprint 与 Arithmetic Intensity

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **工程教程** [NVIDIA Matrix Multiplication Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html>) — 用 M/N/K 推导 GEMM 强度，阅读 tile quantization 和 GEMV 退化示例。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **官方资料** [Roofline: An Insightful Visual Performance Model](<https://escholarship.org/uc/item/78h8v7mr>) — 原始资料。用 operational intensity 与计算、带宽上限估计性能，并区分各存储层的字节。

### Memory Wall

- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **工程教程** [NVIDIA Matrix Multiplication Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html>) — 用 M/N/K 推导 GEMM 强度，阅读 tile quantization 和 GEMV 退化示例。
- **官方资料** [Roofline: An Insightful Visual Performance Model](<https://escholarship.org/uc/item/78h8v7mr>) — 原始资料。用 operational intensity 与计算、带宽上限估计性能，并区分各存储层的字节。
- **论文** [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>) — 原始论文。分析 chunked prefill、decode stall 和吞吐–延迟曲线。

### Communication Cost

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **官方资料** [NVIDIA NCCL User Guide: Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>) — 官方文档。查 rank 顺序、输入输出布局与各 collective 的 buffer 语义。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

## 训练与推理的性能指标

**贯穿模型写作切入点**　用一次训练 step 和在线并发扫点分别计算 MFU、HFU、TTFT、TPOT、P99、goodput 与每百万输出 token 成本，明确分母。

### MFU、HFU 与 Tokens/s

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **论文** [PaLM: Scaling Language Modeling with Pathways](<https://arxiv.org/abs/2204.02311>) — 技术报告。用训练效率讨论与附录区分 MFU、重计算及硬件利用口径。
- **基准官网** [MLPerf Training](<https://mlcommons.org/benchmarks/training/>) — 基准官网。比较 time-to-quality、系统规模和版本。

### TTFT、TPOT、Goodput 与 P99

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **基准官网** [MLPerf Inference: Datacenter](<https://mlcommons.org/benchmarks/inference-datacenter/>) — 基准官网。按规则核对负载、质量门槛、延迟约束、运行场景和提交结果。

### Cost per Token 与服务实测

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **课程讲义** [Stanford MS&E 319: Efficient Generative Language Models](<https://web.stanford.edu/class/msande319/>) — 大学课程。查 prefill/decode、speculative decoding、系统部署和端到端服务的课件。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。

## 端到端性能分析与诊断

**贯穿模型写作切入点**　分别在 decode 时间线上找权重读取空隙、在 MoE 训练时间线上找最慢 rank，再用端到端计时验证瓶颈归因。

### Critical Path、Compute、Memory 与 Communication

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **工程教程** [PyTorch Performance Tuning Guide](<https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide>) — 查看输入管道、内存和编译优化示例，配合实测排查训练瓶颈。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。
- **官方资料** [Nsight Compute Profiling Guide](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html>) — 官方手册。查 metric、memory workload、roofline 和 warp stall 的分析方法。

### Queue 与尾延迟

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **论文** [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](<https://arxiv.org/abs/2403.02310>) — 原始论文。分析 chunked prefill、decode stall 和吞吐–延迟曲线。
- **论文** [An Approximate Queueing Model of LLM Inference Serving for SLO-Driven Autoscaling](<https://arxiv.org/abs/2609.20957>) — 预印本。核对队列近似的负载假设、SLO 和扩缩容模型。

### 基线和瓶颈归因

- **工程教程** [NVIDIA: Getting Started with Deep Learning Performance](<https://docs.nvidia.com/deeplearning/performance/dl-performance-getting-started/index.html>) — 用逐步流程区分硬件特征、运算精度、矩阵形状和端到端性能。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。
- **官方资料** [Roofline: An Insightful Visual Performance Model](<https://escholarship.org/uc/item/78h8v7mr>) — 原始资料。用 operational intensity 与计算、带宽上限估计性能，并区分各存储层的字节。

## 关联章节

- [7.13 网络性能分析](../../../02-Hardware/07-Networks/13-NetworkPerformance/reference.md)
- [9.9 大模型压测与集群评估](../../../02-Hardware/09-Clusters/09-ModelBenchmarks/reference.md)
- [11.8 通信性能分析](../../../03-Software/11-Collectives/08-CommPerformance/reference.md)
- [12.12 大规模预训练实践](../../../03-Software/12-PreTraining/12-TrainingCases/reference.md)
