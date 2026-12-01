<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.6 专家并行

**大纲范围**　EP、Expert Tensor Parallel、Expert Placement；Router、Token Dispatch/Combine、Grouped GEMM、Expert Capacity、EPLB；稀疏计算、动态专家负载、专家并行加速与跨超节点映射

**贯穿模型写作切入点**　分别对 attention 与 experts 画 process group，量化重叠并行维度带来的资源节省及流量。

## EP、EPLB 与 All-to-All

- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **技术博客** [LMSYS: Deploying DeepSeek with P/D Disaggregation and Large-Scale EP](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>) — 从 96 GPU 案例解释路由、专家放置、跨节点通信及负载均衡。
- **官方资料** [Megatron Core mixture of experts](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html>) — 官方文档。定位 MoE Parallel Folding、token dispatcher、grouped GEMM 和 top-k。
- **源码教程** [DeepSeek Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) — 官方实现。读分组、专家复制和 GPU 映射。
- **源码教程** [DeepSeek DeepEP](<https://github.com/deepseek-ai/DeepEP>) — 官方实现。读 expert dispatch/combine、跨域通信、缓冲以及低延迟 kernel。

## 多维组合与 Parallel Folding

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **课程讲义** [Stanford MS&E 319, Lecture 4: Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>) — 从路由和激活参数推导 MoE 的计算、带宽和负载均衡代价。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。
- **官方资料** [Megatron Core mixture of experts](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html>) — 官方文档。定位 MoE Parallel Folding、token dispatcher、grouped GEMM 和 top-k。
