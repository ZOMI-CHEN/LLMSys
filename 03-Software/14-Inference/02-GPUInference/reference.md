<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.2 NVIDIA GPU 推理架构

**本节范围**　NVIDIA GPU 上的大模型推理引擎架构、动态请求调度、变长算子执行、图优化和 CPU/GPU 重叠，以及动态执行的代价与对应优化。

**示例切入点**　以三个聊天请求贯穿正文，从 A、B 的 Prefill 跟到 A 退出、B 继续、C 加入。沿用第三轮的 6 行输入解释变长 Attention、图重放规格。token 数为教学设定。

## 正文大纲

### 1. 大模型推理引擎架构

- 将作者图 1 作为 CV 小模型部署的背景，说明格式转换、图优化、IR / Schema、Runtime 与算子库的层次。以作者图 2 为大模型架构图的改绘蓝本，保留服务接口、调度、KV Cache、采样、Prefill / Decode、算子实现和 NVIDIA GPU 的关系。说明权重格式如何影响 backend 选择，区分 KV 管理元数据和显存数据。

### 2. 动态请求调度与执行

- 按轮解释请求接入、预算分配、输入打包、前向采样、结果返回与资源回收。
- 把三轮时间线与第 2 到第 3 轮的输入对照放在一张图里，标出 A 结束、B 的新 token 被下一轮消费、C 从排队进入 Prefill。混合执行以预算和 backend 支持为前提。

### 3. 变长输入与算子执行

- **沿 eager 路径先说明决策的层次。** 请求调度决定本轮处理哪些 token。模型前向按数据依赖调用算子。kernel dispatch 指框架或算子库为一次算子调用选择具体 GPU kernel 或执行路径，选择依据可能包括 shape、dtype、layout、硬件以及 backend 的能力。kernel launch 将选定的工作提交给 GPU。一个算子可以调用多个 kernel，融合也可以把多个逻辑操作合成一个 kernel。
- **把变长输入讲具体。** 线性层可把不同请求本轮的 token 合到一个 token 维上。Attention 还需要序列边界、各请求已缓存长度和 KV block 映射。用同一张输入表对照线性层的矩阵形状和 Attention 接口消费的元数据。某些 backend 提供统一的变长入口，另一些会针对 Prefill 或纯 Decode 选择不同路径。backend 的初始化选择、一次算子调用内的 kernel dispatch、以及 graph 模式选择分别说明。
- **给出可追溯的实现对照。** vLLM 的 FlashAttention 路径展示变长元数据如何传给算子库。cuBLASLt 的算法启发式展示一种依据矩阵描述符和资源约束选择实现的库接口。两者各自说明一类决策，不据此推断所有线性层或所有 Attention backend 使用同一机制。

### 4. 图优化与 CPU/GPU 重叠

- **讲清两种图优化解决的问题。** 局部图编译组织并优化可编译的算子区域，CUDA Graph 捕获和重放 GPU 工作。用同一轮动态 batch 说明 token 数据可以更新，常见 capture/replay 路径则要匹配捕获规格及输入输出缓冲区地址。结合固定规格的填充成本、预热与显存开销，解释为何同时保留全图重放、分段重放和无 CUDA Graph 的路径。没有可用 CUDA Graph 时，还需区分普通提交已编译区域与完整 eager 模式。
- **用时间线解释 CPU/GPU 重叠。** 对照串行路径与 CPU 处理上一轮输出、GPU 执行当前轮的路径。标出下一轮真正依赖的采样结果、停止条件和状态更新，并用 Stream、Event 表达同步边界。异步提交只为重叠提供条件，重叠程度取决于依赖和实现。

### 5. 动态执行开销与优化

- 从减小排队时间、提高权重复用出发，分析 CPU launch 空档、SM 并行度和变长 KV 读取、padding，以及同轮 Prefill 对 Decode 的影响。
- 重点展开 vLLM 的分段重放与 TensorRT-LLM 的分块 Prefill，分别对应提交开销和单轮 GPU 工作量。同时展开 SGLang 用 GPU 结果槽位解除 CPU 回读依赖、DeepInfer worker 跨轮交接、序列长度修正及 CUDA Graph 的输入准备与重放。开销分析以 NVIDIA GPU 的执行与访存路径为主线。

## 章节边界与配图

- 14.1 提供 Prefill、Decode、采样前置知识。14.4 主讲请求调度算法，14.5 主讲 KV Cache 管理，14.6 主讲 Attention kernel 内部实现。这里聚焦这些职责的接口与执行关系。
- 10.6 和 10.10 讲编译及 Runtime 的内部机制，14.3 讲存算 NPU 的执行组织，第 15 章讲集群路由与跨资源池部署。
- 图示包括大模型推理引擎软件栈、三轮请求及交接、kernel dispatch、GPU 线程组织、局部图切分、CUDA Graph 重放、CPU/GPU 重叠和分块 Prefill 对照。

## 已核对资料

### 对应正文第 1、2 节

- **原始论文** [Orca: A Distributed Serving System for Transformer-Based Generative Models](<https://www.usenix.org/system/files/osdi22-yu.pdf>) — OSDI 2022，第 3–4 节及图 4–6。读 iteration-level scheduling 如何让早结束和晚到请求在迭代边界退出或进入，再看执行引擎如何消费本轮请求元数据。第 3 节的 selective batching 是理解变长输入的历史起点。
- **大学课程** [Harvard CS2680: LLM Serving Basics, Part 1](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 阅读 Lifecycle of an LLM request 和 Scheduling and batching example。参考课程用相邻迭代画出请求更替的方法，再按本书模型重画。
- **原始论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/html/2309.06180>) — SOSP 2023，第 4 节图 4 和 §4.1。核对早期 vLLM 中调度、KV block 管理和模型执行的配合，正文的 V1 调用路径以所选源码为准。
- **官方文档** [TensorRT-LLM PyTorch Backend: Scheduler](<https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/scheduler.md>) — 阅读 Scheduler Introduction。看容量判断如何筛出可容纳的请求，调度结果如何交付 context 和 generation 请求。用于交叉核对通用职责的划分。
- **开源源码** [vLLM V1 v0.11.2: EngineCore](<https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/v1/engine/core.py>) — 阅读 `EngineCore.step()` 从 schedule 到执行、采样和 `update_from_output()` 的调用关系。源码命名用于对照职责图。
- **项目技术文章** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 阅读 Scheduler、Run forward pass 和图 4。看请求打包、前向及采样如何串成一次迭代。文章对应提交 `42172ad`，用于建立直觉，具体接口用 v0.11.2 核对。
- **官方文档** [vLLM v0.11.2 Quickstart](<https://docs.vllm.ai/en/v0.11.2/getting_started/quickstart/>) — 查看 Online Serving 中 Qwen2.5-1.5B-Instruct 的启动示例，核对模型适用范围。
- **官方文档** [SGLang Quickstart](<https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/quickstart.mdx>) — 查看 Install and start 中 Qwen3-0.6B 的部署示例，核对模型适用范围。

### 对应正文第 3 节

- **开源源码** [vLLM v0.11.2: GPUModelRunner](<https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/v1/worker/gpu_model_runner.py>) — 阅读 `_prepare_inputs()` 和前向调用附近的 `BatchDescriptor`。跟踪每请求 token 数、扁平 token 缓冲区、序列边界及本轮执行形状的关系。
- **开源源码** [vLLM v0.11.2: FlashAttention backend](<https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/v1/attention/backends/flash_attn.py>) — 阅读 `FlashAttentionImpl.forward()` 的 `flash_attn_varlen_func()` 调用，对照 `num_actual_tokens`、`cu_seqlens_q`、`seqused_k`、`block_table` 与 Attention 所需状态。
- **官方文档** [NVIDIA cuBLAS: cublasLtMatmulAlgoGetHeuristic](<https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulalgogetheuristic>) — 阅读 API 的矩阵布局描述符、偏好与候选算法。用它说明库如何选择实现，以及工作区等约束如何影响候选路径。

### 对应正文第 4 节

- **官方文档** [vLLM v0.11.2: torch.compile integration](<https://docs.vllm.ai/en/v0.11.2/design/torch_compile/>) — 跟踪示例中的 `splitting_ops`、Attention 边界及编译缓存，理解可编译区域和保留原调用的算子如何组合。
- **官方文档** [vLLM v0.11.2: CUDA Graphs](<https://docs.vllm.ai/en/v0.11.2/design/cuda_graphs/>) — 读 CUDA Graph modes、`BatchDescriptor`、`CudagraphDispatcher` 和 backend 能力表。核对 padded token 数、uniform decode 条件及 `FULL`、`PIECEWISE`、`NONE` 的选择。随模型、backend 或设置变化的行为按条件表述。
- **官方文档** [PyTorch 2.9: CUDA semantics, CUDA Graphs](<https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs>) — 看 warm-up、capture、更新捕获输入缓冲区、replay 的示例与约束，说明减少的是逐 kernel 的 CPU 提交开销。
- **官方规范** [NVIDIA CUDA Programming Guide: Asynchronous Execution](<https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html>) — 阅读 streams、events、explicit synchronization 及 stream capture。用 `cudaStreamWaitEvent()` 说明跨 stream 依赖，用 Host 等待点解释为何异步提交不保证全过程重叠。

### 对应正文第 5 节

- **原始论文** [SGLang: Efficient Execution of Structured Language Model Programs](<https://arxiv.org/html/2312.07104v2>) — 阅读 §3.1 中 RadixAttention 与 continuous batching 协作的说明。用它核对调度与共享前缀状态之间的关系，缓存结构留给 14.5。overlap scheduler 使用下列版本源码为据。
- **开源源码** [SGLang v0.5.5: Scheduler](<https://raw.githubusercontent.com/sgl-project/sglang/v0.5.5/python/sglang/srt/managers/scheduler.py>) — 对照 `event_loop_normal()` 和 `event_loop_overlap()`。后者先提交当前 batch，将结果放入队列，再处理上一 batch 的结果，并处理需要延迟的采样。
- **官方资料** [DeepSeek-AI DeepInfer](<https://github.com/deepseek-ai/DeepInfer>) — 阅读 Supported models、Required for a complete inference service 和 Offline inference，明确公开版本的部署边界。
- **开源源码** [DeepInfer: CUDA Graph Runner](<https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/cuda_graph_runner.py>) — 阅读 `select()` 和 `replay()`。按 `total_q` 查找覆盖规格，超出捕获范围时该函数报错。该代码只支持对 graph runner 的局部行为作判断。

### GPU 开销与分块 Prefill 补充资料

- **官方文档** [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。读 Occupancy 与访存章节，区分 SM 线程驻留、延迟隐藏和显存流量。
- **官方文档** [TensorRT-LLM Attention](https://nvidia.github.io/TensorRT-LLM/features/attention.html)。读 In-flight Batching 和 Chunked Context，关注打包输入、分块调度与 KV block 对齐。

- **官方资料** [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。核对 SM、Tensor Core、L2 和 HBM，作为架构图 GPU 局部的绘制依据。
- **开源源码** [SGLang Scheduler](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/managers/scheduler.py#L1829-L1857)。核对 forward stream、GPU 结果槽位、回读与延后采样。
- **开源源码** [SGLang FutureMap](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/managers/overlap_utils.py)。核对负数占位、循环缓冲区索引及采样写回。
- **开源源码** [DeepInfer Worker](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/worker.py) 与 [Model Runner](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/model_runner.py)。追踪前向、上步后处理、采样、序列位置映射和图输入准备。
