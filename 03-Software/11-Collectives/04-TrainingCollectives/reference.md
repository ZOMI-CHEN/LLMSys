<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.4 训练集合通信

**大纲范围**　DP、TP、PP、SP、CP、EP 的通信模式；参数与梯度同步、Activation 通信；AllReduce、ReduceScatter、AllGather、Gradient Bucket；训练通信量、带宽需求、扩展效率；后训练权重同步与 Resharding

**贯穿模型写作切入点**　列出 Dense TP/DP 及 MoE EP/TP/DP 的每步 collective；区分每 rank 注入量、总传输量和瓶颈链路。

## 50B Dense TP/DP 与通信量

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **论文** [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](<https://arxiv.org/abs/2104.04473>) — 原始论文。看 TP/PP/DP 组合、1F1B、interleaving 和规模实验。
- **论文** [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](<https://arxiv.org/abs/1910.02054>) — 原始论文。分别推导三阶段显存减法和通信流量。
- **源码教程** [NCCL Tests](<https://github.com/NVIDIA/nccl-tests>) — 官方实现。核对 algbw、busbw、消息扫点和多节点复现方式。

## 500B-A40 EP 与拓扑映射

- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **源码教程** [DeepSeek Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) — 官方实现。读分组、专家复制和 GPU 映射。
