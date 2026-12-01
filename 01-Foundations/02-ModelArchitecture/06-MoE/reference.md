<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.6 MoE 与稀疏激活

**大纲范围**　专家架构：Shared Expert、Routed Expert、Fine-grained Expert、LatentMoE；路由机制：Top-k、Hash Routing、Auxiliary-Loss-Free；总参数、激活参数与负载均衡

**贯穿模型写作切入点**　为 MoE 定义 routed/shared experts、专家尺寸与 Top-k，分别核算总量、激活量及负载尾部；Dense 作为等条件基线。

## Router、Top-k 与 expert capacity

- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **论文** [Switch Transformers](<https://arxiv.org/abs/2101.03961>) — 原始论文。查 Top-1 routing、expert capacity 和辅助均衡损失。

## Shared Expert、Fine-grained Expert 与 DeepSeekMoE

- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **论文** [DeepSeekMoE](<https://arxiv.org/abs/2401.06066>) — 原始论文。对照细粒度专家、共享专家、总参数与激活参数。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

## LatentMoE

- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **官方资料** [NVIDIA Nemotron: LatentMoE](<https://research.nvidia.com/labs/nemotron/LatentMoE/>) — 作者研究说明。定位 LatentMoE 的投影路径及其激活参数、吞吐实验。

## Auxiliary-Loss-Free

- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **源码教程** [DeepSeek Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) — 官方实现。读分组、专家复制和 GPU 映射。
- **论文** [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](<https://arxiv.org/abs/2408.15664>) — 原始论文。读基于负载调整 expert bias 的规则。

## EPLB

- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **源码教程** [DeepSeek Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) — 官方实现。读分组、专家复制和 GPU 映射。

## 关联章节

- [6.9 大模型存算芯片架构](../../../02-Hardware/06-Chips/09-LLMCIM/reference.md)
- [8.7 模型权重与专家分层存储](../../../02-Hardware/08-Storage/07-ExpertStorage/reference.md)
- [11.6 MoE 通信与负载均衡](../../../03-Software/11-Collectives/06-MoECollectives/reference.md)
- [12.6 专家并行](../../../03-Software/12-PreTraining/06-ExpertParallel/reference.md)
- [14.7 MoE 推理加速](../../../03-Software/14-Inference/07-MoEInference/reference.md)
