<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.1 大模型通信负载

**规划与性能分析**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为基线，比较多模态、Diffusion、视频与语音生成、世界模型、VLA 和 Agent 在预训练、后训练、强化学习与推理中的通信。按 TP、DP、PP、EP、CP 统计参数、梯度、激活、Expert Token 与 KV Cache 的字节数和频率。将 AllReduce、AllGather、ReduceScatter、All-to-All、P2P 及 Prefill/Decode、Attention/FFN 分离映射到链路，按启动时延、有效带宽和计算重叠估算耗时。集合通信算法与库实现见第十章。

**大纲范围**　50B Dense、500B-A40 MoE；参数、梯度、Activation、Token 与 KV 状态传输；通信模式、消息大小、通信频率与流量局部性；计算面、参数面、存储面、业务面、控制面与管理面；Scale-Up/Scale-Out/Scale-Across；带宽、时延、Bisection Bandwidth 与拓扑需求

**贯穿模型写作切入点**　为 Dense AllReduce 与 MoE All-to-All 分别画流量矩阵，计算跨域链路与二分带宽约束。

## Scale-Up/Out、Latency 与 Bisection Bandwidth

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **论文** [A Scalable, Commodity Data Center Network Architecture](<https://cseweb.ucsd.edu/~vahdat/papers/sigcomm08.pdf>) — 原始论文。读 Fat-Tree、路径多样性与二分带宽。
- **官方资料** [NVIDIA NVLink and NVLink Switch](<https://www.nvidia.com/en-us/data-center/nvlink/>) — 官方规格。比较代际带宽、交换域，并核对单向与双向的口径。

## AllReduce 与 All-to-All 流量

- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **官方资料** [NVIDIA NCCL User Guide: Collective Operations](<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>) — 官方文档。查 rank 顺序、输入输出布局与各 collective 的 buffer 语义。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。

## 性能分析资料

- **源码教程** [NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 官方实现。核对 algbw、busbw、消息扫点和多节点复现方式。
- [0.4 大模型性能建模](../../../00-Overview/04-Performance/section.qmd)
- [10.8 通信性能分析](../../../03-Software/10-Collectives/08-CommPerformance/reference.md)
