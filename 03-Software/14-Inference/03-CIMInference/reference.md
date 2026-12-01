<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.3 存算 NPU 推理架构

**大纲范围**　静态图推理、Compiled Model、Device Runtime；模型加载、输入输出绑定、图规格选择、Dynamic Batch、Padding；权重驻留、存算阵列执行、KV Cache 管理、异构算子协同；小 Batch GEMV、大 Batch GEMM、阵列利用率、访存与能效优化；Host Runtime 与预编译图执行协同、推理调度

**贯穿模型写作切入点**　给相同两模型列出 CUDA、ROCm 与 Ascend 的 kernel、图捕获和回退矩阵。

## CUDA、ROCm 与算子兼容

- **工程教程** [Google Developers: vLLM and SGLang Inference Engines on TPU](<https://developers.googleblog.com/en/announcing-new-vllm-and-sglang-inference-engines-on-tpu/>) — 对比推理层与硬件 backend 的边界，理解 TPU 上的编译和运行时适配。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **官方资料** [vLLM attention backend feature support](<https://docs.vllm.ai/en/stable/design/attention_backends/>) — 官方矩阵。查询 GPU、dtype、head size、MLA、稀疏与 graph 支持。
- **官方资料** [AMD HIP programming model](<https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html>) — 官方文档。比较 CUDA 与 HIP 的 kernel、stream 和执行层。

## vLLM-Ascend 与国产 GPU/NPU Backend

- **官方资料** [AscendNPU IR compiler: Introduction](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/AscendNPUIR/docs/source/en/introduction/introduction.md>) — 官方文档。核对 Ascend 编译层次、IR 目标和后端集成。
- **技术博客** [Huawei: Ascend Open Software Stack](<https://www.huawei.com/cn/huaweitech/publication/202503/new-ecology-of-ascend-computing-power>) — 用中文工程图理解图编译、算子和运行时层次及生态。
- **官方资料** [vLLM Ascend documentation](<https://docs.vllm.ai/projects/ascend/en/latest/>) — 官方文档。核对支持模型、CANN 及设备版本、图模式与并行策略。
- **官方资料** [Huawei CANN](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/index/index.html>) — 厂商栈入口。查看图引擎、算子库、编译器和运行时的层次。

## 关联章节

- [6.9 大模型存算芯片架构](../../../02-Hardware/06-Chips/09-LLMCIM/reference.md)
- [10.7 静态推理图编译](../../10-Compilers/07-StaticInference/reference.md)
- [10.9 静态图映射](../../10-Compilers/09-StaticMapping/reference.md)
