<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.3 大模型系统架构

**大纲范围**　硬件体系：芯片、存储、互联、服务器、超节点与集群；软件体系：编译器、算子库、集合通信、运行时、训练框架、推理引擎；软硬件分层与协同

**贯穿模型写作切入点**　分别画训练与在线服务架构图，在 MoE 线路上加出 router、dispatch 和 combine 的依赖。

## 算法、算力、编译器与运行时

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **课程讲义** [UC Berkeley: Scalable AI](<https://scalable-ai.eecs.berkeley.edu/S2026/>) — 大学课程。结合计算架构、训练、推理和后训练讲义，由系统问题倒推设计。

## 训练、存储、互联与集合通信

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。

## 推理和应用

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。
