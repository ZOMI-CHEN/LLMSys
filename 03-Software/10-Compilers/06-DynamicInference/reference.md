<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.6 动态推理编译

**大纲范围**　运行时驱动：vLLM、SGLang、llama.cpp/GGML；Kernel Dispatch、算子库调用、动态 Shape 与 Kernel Specialization；Piecewise Compilation、CUDA Graph、Compilation Cache；编译器与推理引擎协同

本节待撰写。

## 研究入口

- **官方资料** [vLLM torch.compile integration](<https://docs.vllm.ai/en/stable/design/torch_compile/>) — 追踪图捕获、动态形状、分段编译与编译缓存的实现路径。

## 关联章节

- [10.5 训练图编译与优化](../05-TrainingGraph/reference.md)
- [10.8 动态图静态化](../08-GraphSpecialization/reference.md)
- [14.2 NVIDIA GPU 推理架构](../../14-Inference/02-GPUInference/reference.md)
