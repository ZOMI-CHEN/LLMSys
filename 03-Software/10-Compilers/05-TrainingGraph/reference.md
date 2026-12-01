<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.5 训练图编译与优化

**大纲范围**　torch.compile、TorchDynamo、AOTAutograd、TorchInductor；Graph Capture、Graph Break、Guard、Dynamic Shape；前后向图优化、算子融合、内存规划；SPMD Partitioning、分布式编译与编译缓存

**贯穿模型写作切入点**　在两模型的 TP、EP 转换处记录 resharding 的 collective、布局和额外张量。

## XLA、TVM 与 TorchInductor

- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [PyTorch 2.0: Our Next Generation Release](<https://pytorch.org/get-started/pytorch-2-x/>) — 看 TorchDynamo、AOTAutograd、PrimTorch 和 Inductor 的分工。
- **官方资料** [OpenXLA XLA architecture](<https://openxla.org/xla/architecture>) — 官方文档。跟踪 StableHLO、优化、buffer assignment 和设备执行。
- **论文** [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](<https://www.usenix.org/conference/osdi18/presentation/chen>) — 原始论文。读 graph optimization、schedule 和 autotuning。
- **论文** [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](<https://pytorch.org/assets/pytorch2-2.pdf>) — 原始论文。追踪字节码捕获、IR 转换和后端融合。

## SPMD、DTensor、DeviceMesh 与 Resharding

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **论文** [GSPMD: General and Scalable Parallelization for ML Computation Graphs](<https://arxiv.org/abs/2105.04663>) — 原始论文。查看 sharding propagation 与 SPMD partition。
- **官方资料** [PyTorch Distributed Tensor](<https://docs.pytorch.org/docs/stable/distributed.tensor.html>) — 官方文档。查 DeviceMesh、placement、redistribute 和 collective。
