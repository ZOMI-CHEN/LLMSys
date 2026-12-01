<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 11.6 MoE 通信与负载均衡

**大纲范围**　Token Dispatch/Combine、All-to-All/Alltoallv；DeepEP、NCCL EP、高吞吐与低时延通信、低精度通信；Expert Placement、Expert Replication、EPLB；Token Skew、Hot Expert、跨超节点通信与专家负载均衡

## MoE 专用集合通信

**贯穿模型写作切入点**　按 Top-k、token bytes、跨域比例和方向推导 dispatch/combine 流量。

### Expert Parallel、All-to-All 与 Alltoallv

- **代码教程** [PyTorch: Writing Distributed Applications](<https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html>) — 实现 P2P、collective 与 ring allreduce，理解 rank、通信分组与同步。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **官方资料** [Megatron Core mixture of experts](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html>) — 官方文档。定位 MoE Parallel Folding、token dispatcher、grouped GEMM 和 top-k。
- **标准规范** [MPI 4.1: Collective Communication](<https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node113.htm>) — 标准。查 world/group/rank、collective 和可变长集合接口。

### Token Dispatch/Combine 与 DeepEP

- **技术博客** [NVIDIA: Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>) — 结合 routing、专家数据流和部署图示解释规模、通信及负载取舍。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

## MoE 通信负载均衡

**贯穿模型写作切入点**　以每层 expert token 直方图计算最大 rank 等待及复制前后的内存开销。

### Token Skew、EPLB 与 Expert Replication

- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **源码教程** [DeepSeek Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) — 官方实现。读分组、专家复制和 GPU 映射。
- **官方资料** [Megatron Core mixture of experts](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html>) — 官方文档。定位 MoE Parallel Folding、token dispatcher、grouped GEMM 和 top-k。

### Hot Expert 与 Straggler

- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。
