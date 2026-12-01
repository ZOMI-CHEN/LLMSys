<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.2 GPU 推理架构

**本节范围**　GPU 动态推理的通用架构、动态 batch 与变长序列、单算子调度与 kernel dispatch、局部图编译与 CUDA Graph、CPU/GPU 重叠。用 vLLM、SGLang、TensorRT-LLM 和 DeepInfer 核对通用职责与实现差异。

**规划状态**　REFERENCE，待作者确认（Gate 2）。实现举例采用 vLLM V1 v0.11.2、SGLang v0.5.5 和已核对的 DeepInfer 公开仓库版本。文档中的部署示例用于说明适用范围，性能比较需要另行测量。

**贯穿模型写作切入点**　按 [全书参考模型与计算规范](../../../model-spec.md) V1.2，用 LLMSys-50B Dense 演示两轮迭代。一条请求完成并退出，一条继续 Decode，一条进入 Prefill。标出每轮活跃请求数、实际 token 数、请求边界、逻辑位置和 KV block 映射。用 Gated GQA 层解释 Attention 如何读取每条请求的历史状态，带出同模型 GDN 层的递归状态。以单序列 Decode 和多个活跃序列说明提交开销的摊薄，以及 token 数变化时如何匹配捕获规格。示例用于解释执行机制，涉及容量时按规范单列额外 80B N-gram 表，具体部署可行性由硬件和模型配置决定。（本节不一定需要）

## 正文大纲

### 1. 动态推理的请求与执行

- **开篇先画通用架构。** 从请求进入和生成结束切入，抽象出请求调度、状态管理、模型执行、采样与请求进度更新四项职责。图上标明本轮计划传递的 token 数、序列位置与状态引用，以及执行结果返回的 token 和请求状态。职责可以合并实现，也可以分布在多个组件中。框架专有名称放在实现举例里。
- **逐轮解释动态 batch。** 调度根据当前队列和资源决定本轮推进哪些请求及 token。状态管理为请求保留 KV 或模型特有状态。模型执行准备变长输入并驱动前向，采样结果推进后续生成。用两轮迭代图显示请求进入、退出、继续以及下一轮的数据依赖。Prefill 与 Decode 同轮是示例场景，具体能否混合取决于调度与 backend。
- **明确生产价值。** 每轮可以随流量补入新请求、释放已完成请求的资源，并在显存和时延预算内调整工作量。直接收益落在排队、GPU 利用率和吞吐上，容量管理与部署调优也由此获得可控的接口。线上流量路由和跨资源池部署放在第 15 章。
- **界定引擎的适用范围。** vLLM、SGLang 是通用的高性能 LLM 推理与服务引擎，官方 quickstart 分别给出 1.5B 和 0.6B 模型实例。DeepInfer 来自 DeepSeek 的生产服务，已核对的开源版本面向 DeepSeek-V4.1-Flash 离线推理，完整服务需要额外的 KV 缓存系统、阶段解耦和副本负载均衡。模型大小、请求规模和生产部署形态分别描述。

### 2. 单算子调度与Dispatch

- **沿 eager 路径先说明决策的层次。** 请求调度决定本轮处理哪些 token。模型前向按数据依赖调用算子。kernel dispatch 指框架或算子库为一次算子调用选择具体 GPU kernel 或执行路径，选择依据可能包括 shape、dtype、layout、硬件以及 backend 的能力。kernel launch 将选定的工作提交给 GPU。一个算子可以调用多个 kernel，融合也可以把多个逻辑操作合成一个 kernel。
- **把变长输入讲具体。** 线性层可把不同请求本轮的 token 合到一个 token 维上。Attention 还需要序列边界、各请求已缓存长度和 KV block 映射。用同一张输入表对照线性层的矩阵形状和 Attention 接口消费的元数据。某些 backend 提供统一的变长入口，另一些会针对 Prefill 或纯 Decode 选择不同路径。backend 的初始化选择、一次算子调用内的 kernel dispatch、以及 graph 模式选择分别说明。
- **给出可追溯的实现对照。** vLLM 的 FlashAttention 路径展示变长元数据如何传给算子库。cuBLASLt 的算法启发式展示一种依据矩阵描述符和资源约束选择实现的库接口。两者各自说明一类决策，不据此推断所有线性层或所有 Attention backend 使用同一机制。

### 3. 局部图优化加速

- **讲清两种图优化解决的问题。** 局部图编译组织并优化可编译的算子区域，CUDA Graph 捕获和重放 GPU 工作。用同一轮动态 batch 说明 token 数据可以更新，常见 capture/replay 路径则要匹配捕获规格及输入输出缓冲区地址。结合固定规格的填充成本、预热与显存开销，解释为何同时保留全图重放、分段重放和无 CUDA Graph 的路径。没有可用 CUDA Graph 时，还需区分普通提交已编译区域与完整 eager 模式。
- **用时间线解释 CPU/GPU 重叠。** 对照串行路径与 CPU 处理上一轮输出、GPU 执行当前轮的路径。标出下一轮真正依赖的采样结果、停止条件和状态更新，并用 Stream、Event 表达同步边界。异步提交只为重叠提供条件，重叠程度取决于依赖和实现。

### 4. 主流引擎降低动态执行开销

- **以优化机制对照。** vLLM 讲不同 batch 选择不同 CUDA Graph 模式。SGLang 用 overlap scheduling 对照普通事件循环。DeepInfer 用官方披露的异步调度和公开 graph runner 说明专用优化。TensorRT-LLM 用 in-flight batching 和请求选择作为补充，说明通用职责可以采用不同组织形式。

## 章节边界与配图

- 14.1 提供 Prefill、Decode、采样前置知识。14.4 主讲请求调度算法，14.5 主讲 KV Cache 管理，14.6 主讲 Attention kernel 内部实现。这里聚焦这些职责的接口与执行关系。
- 10.6 和 10.10 讲编译及 Runtime 的内部机制，14.3 讲存算 NPU 的执行组织，第 15 章讲集群路由与跨资源池部署。
- 正文拟原创两图。一张用两轮迭代标出请求替换和状态交接，依据 Orca、Harvard 课程和各引擎架构资料绘制。另一张对照串行及重叠执行，用 SGLang 源码与 DeepInfer 官方说明校对依赖。两张图均为教学示意，时间线不使用未经测量的数值。

## 已核对资料

### 对应正文第 1 节

- **原始论文** [Orca: A Distributed Serving System for Transformer-Based Generative Models](<https://www.usenix.org/system/files/osdi22-yu.pdf>) — OSDI 2022，第 3–4 节及图 4–6。读 iteration-level scheduling 如何让早结束和晚到请求在迭代边界退出或进入，再看执行引擎如何消费本轮请求元数据。第 3 节的 selective batching 是理解变长输入的历史起点。
- **大学课程** [Harvard CS2680: LLM Serving Basics, Part 1](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 阅读 Lifecycle of an LLM request 和 Scheduling and batching example。参考课程用相邻迭代画出请求更替的方法，再按本书模型重画。
- **原始论文** [Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/html/2309.06180>) — SOSP 2023，第 4 节图 4 和 §4.1。核对早期 vLLM 中调度、KV block 管理和模型执行的配合，正文的 V1 调用路径以所选源码为准。
- **官方文档** [TensorRT-LLM PyTorch Backend: Scheduler](<https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/scheduler.md>) — 阅读 Scheduler Introduction。看容量判断如何筛出可容纳的请求，调度结果如何交付 context 和 generation 请求。用于交叉核对通用职责的划分。
- **开源源码** [vLLM V1 v0.11.2: EngineCore](<https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/v1/engine/core.py>) — 阅读 `EngineCore.step()` 从 schedule 到执行、采样和 `update_from_output()` 的调用关系。源码命名用于对照职责图。
- **项目技术文章** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 阅读 Scheduler、Run forward pass 和图 4。看请求打包、前向及采样如何串成一次迭代。文章对应提交 `42172ad`，用于建立直觉，具体接口用 v0.11.2 核对。
- **官方文档** [vLLM v0.11.2 Quickstart](<https://docs.vllm.ai/en/v0.11.2/getting_started/quickstart/>) — 查看 Online Serving 中 Qwen2.5-1.5B-Instruct 的启动示例，核对模型适用范围。
- **官方文档** [SGLang Quickstart](<https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/quickstart.mdx>) — 查看 Install and start 中 Qwen3-0.6B 的部署示例，核对模型适用范围。

### 对应正文第 2 节

- **开源源码** [vLLM v0.11.2: GPUModelRunner](<https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/v1/worker/gpu_model_runner.py>) — 阅读 `_prepare_inputs()` 和前向调用附近的 `BatchDescriptor`。跟踪每请求 token 数、扁平 token 缓冲区、序列边界及本轮执行形状的关系。
- **开源源码** [vLLM v0.11.2: FlashAttention backend](<https://raw.githubusercontent.com/vllm-project/vllm/v0.11.2/vllm/v1/attention/backends/flash_attn.py>) — 阅读 `FlashAttentionImpl.forward()` 的 `flash_attn_varlen_func()` 调用，对照 `num_actual_tokens`、`cu_seqlens_q`、`seqused_k`、`block_table` 与 Attention 所需状态。
- **官方文档** [NVIDIA cuBLAS: cublasLtMatmulAlgoGetHeuristic](<https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulalgogetheuristic>) — 阅读 API 的矩阵布局描述符、偏好与候选算法。用它说明库如何选择实现，以及工作区等约束如何影响候选路径。

### 对应正文第 3 节

- **官方文档** [vLLM v0.11.2: torch.compile integration](<https://docs.vllm.ai/en/v0.11.2/design/torch_compile/>) — 跟踪示例中的 `splitting_ops`、Attention 边界及编译缓存，理解可编译区域和保留原调用的算子如何组合。
- **官方文档** [vLLM v0.11.2: CUDA Graphs](<https://docs.vllm.ai/en/v0.11.2/design/cuda_graphs/>) — 读 CUDA Graph modes、`BatchDescriptor`、`CudagraphDispatcher` 和 backend 能力表。核对 padded token 数、uniform decode 条件及 `FULL`、`PIECEWISE`、`NONE` 的选择。随模型、backend 或设置变化的行为按条件表述。
- **官方文档** [PyTorch 2.9: CUDA semantics, CUDA Graphs](<https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs>) — 看 warm-up、capture、更新捕获输入缓冲区、replay 的示例与约束，说明减少的是逐 kernel 的 CPU 提交开销。
- **官方规范** [NVIDIA CUDA Programming Guide: Asynchronous Execution](<https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html>) — 阅读 streams、events、explicit synchronization 及 stream capture。用 `cudaStreamWaitEvent()` 说明跨 stream 依赖，用 Host 等待点解释为何异步提交不保证全过程重叠。

### 对应正文第 4 节

- **原始论文** [SGLang: Efficient Execution of Structured Language Model Programs](<https://arxiv.org/html/2312.07104v2>) — 阅读 §3.1 中 RadixAttention 与 continuous batching 协作的说明。用它核对调度与共享前缀状态之间的关系，缓存结构留给 14.5。overlap scheduler 使用下列版本源码为据。
- **开源源码** [SGLang v0.5.5: Scheduler](<https://raw.githubusercontent.com/sgl-project/sglang/v0.5.5/python/sglang/srt/managers/scheduler.py>) — 对照 `event_loop_normal()` 和 `event_loop_overlap()`。后者先提交当前 batch，将结果放入队列，再处理上一 batch 的结果，并处理需要延迟的采样。
- **官方资料** [DeepSeek-AI DeepInfer](<https://github.com/deepseek-ai/DeepInfer>) — 阅读 Supported models、Required for a complete inference service 和 Offline inference，明确公开版本的部署边界。
- **官方技术说明** [DeepInfer: Inference Deployment Q&A](<https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md>) — 阅读 Asynchronous scheduling。对照 CPU 的 schedule/post-process 和 GPU 的 forward/sample 在相邻步的安排，说明作者试图缩小的空闲时间。
- **开源源码** [DeepInfer: CUDA Graph Runner](<https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/cuda_graph_runner.py>) — 阅读 `select()` 和 `replay()`。按 `total_q` 查找覆盖规格，超出捕获范围时该函数报错。该代码只支持对 graph runner 的局部行为作判断。
