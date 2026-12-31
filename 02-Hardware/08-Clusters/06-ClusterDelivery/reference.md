<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.6 万卡集群建设与交付

**大纲范围**　Supernode、Pod、Scalable Unit、Cluster；50B Dense、500B-A40 MoE 的芯片、超节点、网络与存储配置；多网络面组网、带宽规划与冗余设计；机房布局、模块化建设、容量规划；硬件可靠性、故障域、Burn-in 与分层交付验收；万卡与十万卡集群案例

## 万卡集群的组网与验收

[Meta](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/) 在 2024 年公开了两套各含 24,576 个 H100 GPU 的训练集群，一套使用 RoCE，另一套使用 InfiniBand，端点速率都为 400 Gbps。@fig-meta-system 中一个八卡单元只是起点。模型切分决定哪些设备频繁交换数据，调度器选择机柜，网络提供具体路径，存储系统还要持续把输入送到同一批设备。

![训练集群中的计算机柜、网络、软件与存储，[Meta](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)](images/meta-genai.png){#fig-meta-system .lightbox}

仅仅接通所有机器还无法保证大作业稳定运行。@fig-meta-communication 中，AllGather 让各参与者收齐分散在其他参与者上的数据。小集群读数集中在高位，扩到大集群后的初始结果分散，调整作业放置、选路和通信库后才重新收拢。图中带宽按 0 到 100 归一化，不能据此换算训练每秒处理了多少样本，也不能用它给两种网络排出普遍的快慢次序。

![小集群、大集群初始配置与联合优化后的 AllGather 归一化带宽，[Meta](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)](images/meta-communication.png){#fig-meta-communication width=68% .lightbox}

## 集群可靠性与运维

**贯穿模型写作切入点**　以训练重启时间、慢 rank 和推理故障恢复为观测对象，区分显式故障与静默错误。

### MTBF、Straggler、Silent Error 与 Health Check

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [NVIDIA DCGM diagnostics](<https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html>) — 官方文档。查看显存、PCIe 和 GPU 健康检查。
- **论文** [Fire-Flyer AI-HPC](<https://arxiv.org/abs/2408.14158>) — 技术报告。查 3FS、训练集群成本、拓扑和故障工程。
- **论文** [SuperBench: Improving Cloud AI Infrastructure Reliability with Proactive Validation](<https://www.usenix.org/conference/atc24/presentation/xiong>) — 原始论文。读主动健康检测与典型正常范围。
- **技术博客** [How Meta Keeps Its AI Hardware Reliable](<https://engineering.fb.com/2025/07/22/data-infrastructure/how-meta-keeps-its-ai-hardware-reliable/>) — 工程文章。查训练集群的静默错误、主动诊断和故障恢复实践。

### DCGM、Prometheus 与 Fault Recovery

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **代码教程** [PyTorch: Getting Started with Distributed Checkpoint](<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>) — 用实际代码展示分片 save/load、跨并行规模重新分片以及状态管理。
- **官方资料** [NVIDIA DCGM diagnostics](<https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html>) — 官方文档。查看显存、PCIe 和 GPU 健康检查。
- **源码教程** [NVIDIA DCGM Exporter](<https://github.com/NVIDIA/dcgm-exporter>) — 官方实现。看 Prometheus 指标、GPU 标识和 Kubernetes 集成。
- **官方资料** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 官方文档。查并行读写、resharding、异步保存和恢复接口。

## 集群性能与容量评估

**贯穿模型写作切入点**　以可复现工作负载比较计算效率、能耗、每百万 token 成本和 CAPEX/OPEX 假设。

### HPL 与 TOP500

- **基准官网** [MLPerf Training](<https://mlcommons.org/benchmarks/training/>) — 基准官网。比较 time-to-quality、系统规模和版本。
- **课程讲义** [UC Berkeley Scalable AI, Lecture 2: All About Performance](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>) — 从峰值算力、带宽和实际吞吐建立 roofline，再把 Transformer 算子落到图上。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **基准官网** [TOP500 Linpack benchmark](<https://top500.org/project/linpack/>) — 官方基准说明。核对 Rmax、Rpeak 和问题规模。

### MLPerf、MFU、Scaling Efficiency 与 TCO

- **课程讲义** [Stanford CS231n, Lecture 11: Training at Scale](<https://cs231n.stanford.edu/slides/2026/lecture_11.pdf>) — 用分布式图示从同步训练讲到参数与模型并行的内存或通信取舍。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **基准官网** [MLPerf Training](<https://mlcommons.org/benchmarks/training/>) — 基准官网。比较 time-to-quality、系统规模和版本。
- **基准官网** [MLPerf Inference: Datacenter](<https://mlcommons.org/benchmarks/inference-datacenter/>) — 基准官网。按规则核对负载、质量门槛、延迟约束、运行场景和提交结果。
- **论文** [PaLM: Scaling Language Modeling with Pathways](<https://arxiv.org/abs/2204.02311>) — 技术报告。用训练效率讨论与附录区分 MFU、重计算及硬件利用口径。
- **官方资料** [The Green Grid: PUE comprehensive examination](<https://archive.thegreengrid.org/en/resources/library-and-tools/20-PUE%3A-A-Comprehensive-Examination-of-the-Metric>) — 定义方资料。查设施能耗、IT 能耗和测量边界。
