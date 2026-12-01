<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.12 大规模预训练实践

**大纲范围**　50B Dense、500B-A40 MoE；训练 Token Budget、GPU/NPU 数量、多维并行配置、超节点映射；计算量、显存占用、通信带宽、训练吞吐、MFU、Scaling Efficiency、训练周期、能耗与 TCO

**贯穿模型写作切入点**　从可用显存、每 step token、跨域流量和目标 MFU 推导 GPU 数量与 TCO 的范围。

## 50B Dense：并行布局与吞吐

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](<https://arxiv.org/abs/2104.04473>) — 原始论文。看 TP/PP/DP 组合、1F1B、interleaving 和规模实验。
- **论文** [TorchTitan: One-stop PyTorch native solution for production ready LLM pretraining](<https://arxiv.org/abs/2410.06511>) — 原始论文。定位多维并行、异步 checkpoint 和性能对照。

## 500B-A40：EP、通信与训练成本

- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。
- **官方资料** [Megatron Core mixture of experts](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html>) — 官方文档。定位 MoE Parallel Folding、token dispatcher、grouped GEMM 和 top-k。
