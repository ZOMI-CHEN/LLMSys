<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.1 分布式计算与通信

**大纲范围**　参考模型的多设备张量分布；局部计算与全局结果、通信依赖与同步关系；Rank、Process Group；集合通信的输入输出语义、通信量、Algorithm Bandwidth、Bus Bandwidth、执行时间与性能下界

**贯穿模型写作切入点**　对两模型典型消息大小拟合 α 和 β，把同步等候和链路带宽分开。

## Rank、Process Group 与 Message Size

- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **原理教程** [NVIDIA: Overview of NCCL](<https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2303/user-guide/docs/overview.html>) — 用 communicator、CUDA stream、拓扑感知与 collectives 的关系搭建架构图。
- **官方资料** [PyTorch Distributed communication package](<https://docs.pytorch.org/docs/stable/distributed.html>) — 官方文档。查 process group、async work、P2P 及 NCCL/XCCL backend。
- **源码教程** [NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 官方实现。核对 algbw、busbw、消息扫点和多节点复现方式。

## α-β、Latency、Bandwidth 与通信下界

- **技术博客** [NVIDIA: 3x Faster AllReduce with NVSwitch and TensorRT-LLM MultiShot](<https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/>) — 用 ring allreduce 与 NVSwitch MultiShot 的示意图解释传输阶段、延迟和可用拓扑。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **论文** [Optimization of Collective Reduction Operations](<https://fs.hlrs.de/projects/rabenseifner/publ/myreduce_iccs2004_2long.pdf>) — 原始论文。读 recursive halving/doubling 与短长消息的算法权衡。
- **技术博客** [Massively Scale Your Deep Learning Training with NCCL 2.4](<https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/>) — 工程文章。查 double binary tree 的带宽和延迟推导。
