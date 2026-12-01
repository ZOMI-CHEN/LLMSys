<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.6 贯穿全文的参考模型

**大纲范围**　面向2028年计算需求的代表性假想模型：50B Dense Transformer、500B-A40 MoE Transformer；模型规格、张量形状、总参数与激活参数校验；统一工作负载：预训练、RL 后训练、长上下文 Prefill、云端大 Batch Decode、边缘小 Batch Decode、Agent 任务轨迹；计算量、存储量、通信量、硬件配置与系统映射

统一工作负载与模型配置见 [参考模型规格](../../../model-spec.md)。

**贯穿模型写作切入点**　并列填写层数、宽度、专家数、Top-k、KV 维度与精度，计算理论容量、训练 FLOPs、decode 权重读取及跨卡字节。

## 50B Dense 的公开对照

- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [PaLM: Scaling Language Modeling with Pathways](<https://arxiv.org/abs/2204.02311>) — 技术报告。用训练效率讨论与附录区分 MFU、重计算及硬件利用口径。

## 500B-A40 MoE 的公开对照

- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **论文** [DeepSeekMoE](<https://arxiv.org/abs/2401.06066>) — 原始论文。对照细粒度专家、共享专家、总参数与激活参数。

## 统一存储量、计算量与通信量口径

- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **官方资料** [Roofline: An Insightful Visual Performance Model](<https://escholarship.org/uc/item/78h8v7mr>) — 原始资料。用 operational intensity 与计算、带宽上限估计性能，并区分各存储层的字节。
- **官方资料** [NVIDIA NCCL User Guide: Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>) — 官方文档。查 rank 顺序、输入输出布局与各 collective 的 buffer 语义。

## 关联章节

- [6.1 大模型计算负载](../../../02-Hardware/06-Chips/01-ChipWorkloads/reference.md)
- [7.13 网络性能分析](../../../02-Hardware/07-Networks/13-NetworkPerformance/reference.md)
- [8.10 存储容量与性能分析](../../../02-Hardware/08-Storage/10-StoragePerformance/reference.md)
- [12.12 大规模预训练实践](../../../03-Software/12-PreTraining/12-TrainingCases/reference.md)
- [14.1 大模型推理执行流程](../../../03-Software/14-Inference/01-InferenceFlow/reference.md)
