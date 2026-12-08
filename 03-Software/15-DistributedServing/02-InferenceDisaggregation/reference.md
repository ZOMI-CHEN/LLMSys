<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.2 推理计算解耦

**大纲范围**　推理阶段、模型模块与模态计算解耦；PD、AF、AE、EPD 分离；计算负载匹配、状态与中间结果传输、计算流水线；独立扩展、通信开销与资源配比

## PD 分离原理与执行流程

**贯穿模型写作切入点**　画 Router、P worker、D worker 的时序，显式标注 KV generation、transfer、消费和首 token。

### Prefill Worker、Decode Worker 与 Router

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **工程教程** [TensorRT-LLM: Disaggregated Serving](<https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html>) — 跟读 context/generation worker、KV transfer 和请求到达策略。
- **官方资料** [NVIDIA Dynamo: Disaggregated Serving](<https://docs.dynamo.nvidia.com/dynamo/dev/cli/disaggregated-serving/overview>) — 官方文档。查 P/D worker、路由、注册及 KV 传输。
- **工程教程** [llm-d P/D disaggregation guide](<https://github.com/llm-d/llm-d/blob/main/guides/pd-disaggregation/README.md>) — 官方指南。查看 Kubernetes 里的独立 worker、调度器和基准方法。

### KV Generation 与 KV Transfer

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **工程教程** [TensorRT-LLM: Disaggregated Serving](<https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html>) — 跟读 context/generation worker、KV transfer 和请求到达策略。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **论文** [Mooncake: Trading More Storage for Less Computation](<https://www.usenix.org/conference/fast25/presentation/qin>) — 原始论文。看池化存储、远程 KV、负载偏斜与缓存命中。

## KV 跨节点传输与异构 PD

**贯穿模型写作切入点**　按两类模型的 KV layout 算次传输量，记录不同设备的注册、同步、copy 与 fallback。

### NIXL、Mooncake 与 KV Layout

- **工程教程** [TensorRT-LLM: Disaggregated Serving](<https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html>) — 跟读 context/generation worker、KV transfer 和请求到达策略。
- **工程教程** [SGLang Mooncake Store Integration](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/mooncake_store/README.md>) — 看模型引擎、传输和存储的边界，复现实验所需的部署参数与版本。
- **源码教程** [NVIDIA Inference Xfer Library](<https://github.com/ai-dynamo/nixl>) — 官方实现。定位 GPU/CPU 内存注册、异步传输和后端插件。
- **技术报告** [Enhancing Distributed Inference Performance with the NVIDIA Inference Transfer Library](<https://developer.nvidia.com/blog/enhancing-distributed-inference-performance-with-the-nvidia-inference-transfer-library/>) — 官方技术报告。看 KV 布局与异构传输接口的工程取舍。
- **源码教程** [Mooncake Store and Transfer Engine](<https://github.com/kvcache-ai/Mooncake>) — 官方源码。对照远端 KV 的对象管理、传输后端和引擎集成。

### RDMA、GPUDirect 与异构 GPU/NPU

- **原理教程** [NVIDIA RDMA Aware Networks Programming User Manual](<https://docs.nvidia.com/networking/display/rdmaawareprogrammingv17>) — 查 queue pair 状态、memory registration、completion queue 及点对点示例。
- **技术博客** [NVIDIA: Network I/O in the Modern Data Center](<https://developer.nvidia.com/blog/accelerating-io-in-the-modern-data-center-network-io/>) — 按 host、NIC、DPU 和设备数据路径解释吞吐受限的位置及卸载。
- **官方资料** [NVIDIA GPUDirect RDMA User Manual](<https://networking-docs.nvidia.com/gpudirectrdma>) — 官方文档。核对 peer memory、拓扑、注册与 CUDA 同步。
- **官方资料** [vLLM Ascend documentation](<https://docs.vllm.ai/projects/ascend/en/latest/>) — 官方文档。核对支持模型、CANN 及设备版本、图模式与并行策略。

## PD 调度与 EPD 解耦

**贯穿模型写作切入点**　用负载峰值和缓存复用率扫 P/D 比，再单独加入视觉 encoder 的排队、传输和可重叠时间。

### P/D Ratio、Layerwise Transfer 与 Overlap

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **工程教程** [TensorRT-LLM: Disaggregated Serving](<https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html>) — 跟读 context/generation worker、KV transfer 和请求到达策略。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **论文** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](<https://arxiv.org/abs/2311.18677>) — 原始论文。比较阶段拆分、资源异构和不同负载下的调度。
- **官方资料** [NVIDIA TensorRT-LLM documentation](<https://nvidia.github.io/TensorRT-LLM/>) — 官方文档。按 engine/runtime、动态 batching、CUDA Graph 和量化路径阅读。

### Encode-Prefill-Decode 与 Vision Encoder Pool

- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和 LLM 的交互说明图文任务和推理开销。
- **工程教程** [TensorRT-LLM: Disaggregated Serving](<https://nvidia.github.io/TensorRT-LLM/features/disagg-serving.html>) — 跟读 context/generation worker、KV transfer 和请求到达策略。
- **官方资料** [NVIDIA Dynamo: When to Use EPD Disaggregation for Multimodal Serving](<https://docs.dynamo.nvidia.com/dynamo/dev/digest/epd-disaggregation-multimodal>) — 官方文档。核对 encoder 独立池的适用负载、带宽与路由成本。
