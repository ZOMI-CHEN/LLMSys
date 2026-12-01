<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.7 静态推理图编译

**大纲范围**　模型转换：torch.export、ONNX、Graph IR；图规范化：算子分解、Functionalization、Shape Inference；全图优化：常量折叠、算子融合、Layout Transformation、量化适配、图分区；AOT 编译与可执行图生成

**贯穿模型写作切入点**　扫 request shape 和专家路由组合，记录 graph replay 命中率与额外缓存开销。

## Operator Fusion、Memory Planning 与 Shape Specialization

- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [PyTorch 2.0: Our Next Generation Release](<https://pytorch.org/get-started/pytorch-2-x/>) — 看 TorchDynamo、AOTAutograd、PrimTorch 和 Inductor 的分工。
- **论文** [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](<https://pytorch.org/assets/pytorch2-2.pdf>) — 原始论文。追踪字节码捕获、IR 转换和后端融合。
- **工程教程** [PyTorch torch.compile troubleshooting](<https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html>) — 官方指南。根据 graph break、guard 和 recompilation 日志诊断。

## Graph Capture 与 Launch Overhead

- **技术博客** [PyTorch: Accelerating PyTorch with CUDA Graphs](<https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/>) — 用 capture 和 replay 示例说明 CPU launch 开销、静态地址与迭代速度。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [PyTorch CUDA semantics: CUDA Graphs](<https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs>) — 官方文档。查 capture、静态地址、replay 和 allocator pool。
- **官方资料** [NVIDIA Nsight Systems User Guide](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>) — 官方手册。找 CUDA、NVTX 和 OS Runtime 时间线，用跨线程和 stream 的依赖追查空隙。

## 关联章节

- [10.8 动态图静态化](../08-GraphSpecialization/reference.md)
- [10.9 静态图映射](../09-StaticMapping/reference.md)
- [14.9 模型转换与推理量化](../../14-Inference/09-QuantInference/reference.md)
