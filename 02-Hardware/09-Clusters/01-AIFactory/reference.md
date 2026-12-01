<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 9.1 HPC 到 AI 数据中心

**大纲范围**　HPC、Supercomputer、AI Cluster、AI Factory；计算集群演进、系统分层与建设模式；计算、通信、存储、供电与散热协同

## 从 HPC 到 AI Factory

**贯穿模型写作切入点**　比较传统 HPL、模型训练与在线推理的任务目标和计量边界。

### HPC 与传统超算

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。
- **基准官网** [TOP500 Linpack benchmark](<https://top500.org/project/linpack/>) — 官方基准说明。核对 Rmax、Rpeak 和问题规模。

### 训练、推理集群与 AI Factory

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **基准官网** [MLPerf Training](<https://mlcommons.org/benchmarks/training/>) — 基准官网。比较 time-to-quality、系统规模和版本。
- **基准官网** [MLPerf Inference: Datacenter](<https://mlcommons.org/benchmarks/inference-datacenter/>) — 基准官网。按规则核对负载、质量门槛、延迟约束、运行场景和提交结果。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。

## AI 集群组成与性能模型

**贯穿模型写作切入点**　以节点、机柜和网络域为单位计算设备数、MFU、效率折损及单位训练 token 成本。

### Compute Node、Fabric 与 Storage

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。

### Scaling Efficiency、MFU 与 TCO

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **论文** [PaLM: Scaling Language Modeling with Pathways](<https://arxiv.org/abs/2204.02311>) — 技术报告。用训练效率讨论与附录区分 MFU、重计算及硬件利用口径。
- **基准官网** [MLPerf Training](<https://mlcommons.org/benchmarks/training/>) — 基准官网。比较 time-to-quality、系统规模和版本。
