<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.2 GPU 推理架构

::: {.source-credit}
By ZOMI
:::

GPU 推理的灵活性来自 GPU 的可编程执行模型。模型可以由一组算子组成，Runtime 在运行时根据输入尺寸选择 kernel、设置启动网格，并把序列长度、缓存位置等作为参数传入。即使模型权重和网络结构固定，每一轮也可以换一组请求，处理不同数量的 token，或为短查询与长序列选择不同的 Attention 路径。支持动态 shape 的 kernel 还可以用同一份代码处理一系列尺寸。

这种灵活性让同一个服务实例能同时应对短问答和长生成。短请求完成后，新请求可以尽快补进来。引擎也可以按显存和时延预算缩小本轮的 Prefill，给正在 Decode 的请求留出执行时间。代价也随之出现。CPU 要重新组织请求和元数据，细粒度 kernel 调用会产生提交开销，变长计算会留下不满的 tile，混合 Prefill 和 Decode 也可能让正在生成的请求等得更久。下面用同一个聊天服务的例子看这些代价在哪儿产生，以及引擎怎样减少它们。

## 动态推理的请求与执行

### 大模型推理引擎的一轮工作

**请求调度**决定这一轮处理哪些请求，以及每条请求推进几个 token。**状态管理**检查本轮所需的 KV 空间，为新 token 提供写入位置，并保留继续生成所需的历史状态。**模型执行**用这份计划打包 token、位置和缓存索引，运行前向。**采样与请求更新**从需要输出的位置取 logits，采样新 token，更新请求进度，并判断请求是否结束。

大模型推理引擎可以把其中的部分职责合在一起。例如模型执行端可以直接在 GPU 上完成采样，只把 token ID 和必要结果交回请求管理端，由后者判断停止条件、更新状态和归还资源。模块名可以因框架而异，跨模块传递的对象依然是本轮计划、状态索引和生成结果。迭代级调度让引擎在每轮刷新这份计划 [1, 2]。

### 三个用户，两轮动态 batch

想象一个只有少量请求的聊天服务。用户 A 问 “What's your name?”，用户 B 问 “Can you give me a simple pancake recipe?”。到第 $t$ 轮开始时，A 已经收到简短的自我介绍，B 正收到配方的原料列表。两条请求各有一个刚生成的 token 等待送回模型。此轮前向后，A 采样到结束标记，B 采样到下一个普通 token，它还要继续写步骤。

在第 $t$ 轮运行期间，用户 C 问 “Why is ice slippery?”。调度器在第 $t+1$ 轮看到 A 已完成，便把 C 的 Prefill 与 B 的 Decode 合在一轮。为便于跟踪，假设 C 在示例中有 5 个待处理的输入 token。这里的数量是教学设定，实际分词和聊天模板会改变 token 数。这个混合 batch 也以当前的 token 预算、KV 空间和 backend 支持为前提。

![聊天服务中 A 完成、B 继续、C 加入的两轮动态 batch](images/dynamic-batch-iterations.svg){#fig-gpu-dynamic-batch}

| 轮次 | 按请求顺序执行 | 实际输入 token 数 | 轮末发生的事 |
|---|---|---:|---|
| $t$ | A Decode，B Decode | $1+1=2$ | A 结束。B 的新 token 留给下一轮。 |
| $t+1$ | B Decode，C Prefill | $1+5=6$ | B 继续生成。C 完成 prompt 的处理后采样首 token。 |

两轮都处理两条请求，输入 token 数却从 2 变成 6。B 复用原有 KV block，追加当前 token 的 KV。C 获得新的状态空间，写入 prompt 的 KV。A 结束后，属于该请求的引用可以释放，物理 block 是否立即可复用取决于是否还有其他引用或缓存保留策略。普通生成时，C 这轮的 5 个输入 token 只在最后一个 prompt 位置取 logits 来采样一个输出 token。第 14.4 节会继续讨论如何选择每轮的请求和 token 预算，第 14.5 节展开 KV block 的管理。

## 单算子调度与 kernel dispatch

### 六个 token 如何进入同一个算子

第 $t+1$ 轮可以把输入打包成六行。第一行属于 B，后五行属于 C。对线性层而言，每一行都乘同一份权重，输入的 token 维是 6，即 $X\in\mathbb{R}^{6\times d}$，其中 $d$ 是隐藏维度。batch 变化时，矩阵乘法的行数跟着变，权重尺寸保持固定。

Attention 还需要弄清楚每一行属于谁。执行器对每请求的输入 token 数做前缀和，本轮得到 $[0,1,6]$。它表示 B 的输入行是 $[0,1)$，C 的输入行是 $[1,6)$。运行 Attention 时，每条请求还带自己的历史长度和 KV block 映射。B 的 query 会访问 B 的历史及本轮写入的 KV，C 的第 $j$ 个 query 只访问 C 的前 $j$ 个位置。矩阵中的相邻行可以共享权重，Attention 的访问边界则由元数据明确给出 [1, 3]。

### 算子如何选 kernel，kernel 如何处理变长

以 eager 路径为例。前向执行到一个算子时，框架或算子库根据设备、dtype、layout、shape 等条件选用已经支持这些条件的实现。这一步叫 **kernel dispatch**。一个 backend 可以在模型加载时选定，随后在每次调用时根据本轮输入选择专用或通用 kernel，也可以让同一个 kernel 消费不同的运行时参数。选好实现后，Runtime 把 kernel、输入指针和启动参数提交给 CUDA Stream，这一步是 **kernel launch**。一次算子调用可能启动多个 kernel。

先用一个简化的逐元素算子看 GPU 在哪里处理边界。假设 kernel 每个线程块处理 4 个元素，实际输入为 $N=6$。Runtime 启动 $\lceil N/4\rceil=2$ 个线程块。线程块编号为 $b$，块内位置为 $u$，则元素编号 $i=4b+u$。第一个块处理 0–3，第二个块覆盖 4–7，其中只有 4 和 5 满足 $i<N$。对带边界判断的实现，后两个位置的读写会被屏蔽。下轮收到新的 $N$ 时，可以刷新网格大小和参数，继续使用相同的 kernel。若另有适用于对齐输入的向量化实现，dispatch 也可以在满足对齐等条件时选择它。线程块大小取 4 只为示意，实际实现还需考虑访存粒度、寄存器、并行度等约束 [4]。

![从算子调用、kernel dispatch 到运行时网格及边界判断](images/dynamic-kernel-dispatch.svg){#fig-gpu-kernel-dispatch}

变长 Attention 多了一层工作分解。仍用 B 的 1 行和 C 的 5 行作例子，假设每个 query tile 最多处理 4 行。执行前可由偏移算出各请求的 query 长度，再构造任务列表。B 生成一个 tile，C 生成两个 tile。任务带有请求编号、query 起点和有效行数。线程块拿到任务后，通过请求编号找到对应的 KV block，并对末尾不足 4 行的位置做边界判断。读历史 KV 时还要按该请求的长度和因果边界处理。这样可以把不同形状的任务送进同一次 kernel launch，也能保留各请求自己的访问范围。图中的逐元素例子用全局长度判断边界，Attention 例子则在每个请求或 tile 内判断边界。

| 任务 | 请求 | 读入 query 行 | 有效行数 |
|---|---|---|---:|
| 0 | B | 0 | 1 |
| 1 | C | 1–4 | 4 |
| 2 | C | 5 | 1 |

第 2 个 C tile 的 query 起点是全局第 5 行，在 C 内处于第 4 个位置（从 0 开始）。去掉 B 占用的 1 行后，才能用 C 自己的位置计算因果边界。类似地，B 在打包后虽然处在第 0 行，其时间位置仍是 B 已有上下文长度。

任务表是一种实现方式。真实的 Attention backend 还可以按 head、查询或 KV 维度拆分工作，或为单 token Decode 选更合适的 kernel。长序列可能需要扫描更多 KV，即使 query 数相同也可能占用更久。短查询专用 kernel 可以针对常见形状做得更紧凑，通用变长路径则覆盖多种请求组合。两者的取舍来自可用并行度、访存和元数据开销 [3]。

## 局部图优化加速

### 局部图编译如何划分算子

把模型前向简化成「归一化 → QKV 投影 → 变长 Attention → 输出投影 → 残差」。逐算子执行时，Runtime 按这条依赖链调用各实现。**整图编译**要把选定范围内的前向表示成一个可追踪的图，编译器在整个范围里看到数据依赖，可以做跨算子分析。图可以包含支持的外部算子，也可以通过符号 shape 支持一部分动态尺寸。

**局部图编译**显式选择图的边界。例如前后两段投影与逐元素算子由编译器优化，中间的 Attention 保留为一个由 Runtime 调用的算子。编译器可以在投影后的 bias 和 activation、或输出投影后的逐元素运算之间消除部分中间读写，具体融合取决于 backend。到了 Attention 的边界，Runtime 把 Q、序列边界和 KV 状态交给它，再把输出交给后一段。Attention 内部仍能按本轮元数据选择实现。这样可以独立复用前后段的编译产物。代价是跨边界的融合机会减少，中间张量可能要落到显存，Runtime 也多一次交接 [5]。

![逐算子执行、整图编译和局部图编译的算子边界](images/piecewise-graph-compilation.svg){#fig-gpu-piecewise-compile}

运行时先检查两侧编译产物的适用条件，例如 dtype、layout 和 token 维的范围，再顺序执行前段、Attention 和后段。假设前段把 token 维记成符号 $T$，而且编译后的条件同时覆盖 $T=2$ 和 $T=6$，两轮就能使用同一份编译产物。Attention 仍分别读取两轮各自的请求边界。若某段只为 $T=2$ 做了专门优化，第 $t+1$ 轮便要选另一份产物、重新编译，或使用通用路径，具体取决于引擎。整图也能支持符号 shape。区别在于局部图把需要重新选路径的范围限制在对应区域，同时缩小了编译器的优化视野 [5]。

划分时优先看边界是否让有用的优化落空。如果一段内只有少数大 kernel，切得更细可能既省不了多少显存流量，也省不下多少 launch。反过来，把一段容易随输入变化的逻辑隔开，可能让两侧更经常命中已编译的执行路径。图中的 Attention 边界只是一个可解释的选择，实际编译器也可以把兼容的 Attention 纳入更大的图。

### CUDA Graph 如何复用 GPU 提交

局部图编译改变的是**一段算子如何生成和执行**。CUDA Graph 缓存的是**一段 GPU 工作怎样提交**。一段已编译的子图可以由 Runtime 普通提交，也可以提前预热和 capture，之后用一次 graph launch 重放其中的多项 GPU 工作。常见 capture/replay 路径需要复用捕获时的缓冲区地址和兼容的执行规格，输入 token 和元数据可以写进这些固定缓冲区 [6]。

例如引擎准备了一个容纳 8 个输入 token 的规格。它要重放第 $t+1$ 轮的 6 行，前提是捕获段支持这种混合输入，并能正确处理另外 2 行的 padding。实际 token 利用率是 $6/8$，padding 是否造成额外工作取决于那两行经过哪些算子。规格过少，更多 batch 要用普通提交或承担较多 padding。规格过多则会增加捕获时间和缓冲区管理成本。实际引擎因此可以对固定形状的 Decode 路径做大段重放，对混合 batch 做分段重放，也可以直接提交。普通提交仍可以使用已经编译好的局部图。

### CPU/GPU 重叠如何缩短步间空档

即使一次 GPU 前向用 CUDA Graph 提交，CPU 若必须等本轮输出才能整理下一轮，GPU 在两轮之间仍可能空闲。引擎可以先做独立于本轮结果的工作，例如接收新请求、计算候选 token 预算、处理上一轮已经就绪的输出。下一轮如果依赖本轮采样的 token，则仍要保证生产和消费的顺序。同一 CUDA Stream 可以通过执行顺序表达依赖，跨 Stream 可以用 Event 表达。需要根据停止条件决定是否继续的工作，也要等结果就绪。

![串行执行与 CPU/GPU 重叠的示意时间线](images/cpu-gpu-overlap-timeline.svg){#fig-gpu-overlap}

设稳定 Decode 时每轮 GPU 工作耗时 $G$，可以与 GPU 重叠的 CPU 工作耗时 $H$，必须留在关键路径上的串行依赖耗时 $D$。串行时，理想化的步周期是 $G+H+D$。没有额外争用时，$G$ 与 $H$ 最多重叠 $\min(G,H)$，因此重叠后的周期下界为

$$
P_{\mathrm{overlap}}\ge\max(G,H)+D.
$$

这条式子解释了何时值得优先减少 CPU 工作。如果 $H$ 已经完全藏在 $G$ 里，继续削减 $H$ 对稳定步周期的收益有限。若每轮还要等待一次取回采样结果的同步，压低 $D$ 才能继续缩短 GPU 的空档。GPU 空档缩短能改善持续 Decode 的输出间隔，单请求 TPOT 还取决于它何时被选进 batch，以及同轮有没有较重的 Prefill。

## 主流引擎怎样降低动态执行的开销

**vLLM：减少逐 kernel 提交和不必要的 padding。** 纯 Decode 的 query 形状通常更规整，混合 batch 中每条请求推进的 token 数可能不同。引擎先用本轮 token 数和 batch 形态匹配已有捕获规格，再结合 Attention backend 的能力选择全图、分段图或普通提交。以 B 和 C 的混合 batch 为例，前后两段可以按可用规格重放，变长 Attention 则保留自己的执行路径。适合重放的区域省去逐 kernel 提交，经常变化的部分仍能读取当轮元数据 [5, 7]。

**SGLang：把上一轮的 CPU 工作挪到当前轮 GPU 前向期间。** 在串行循环中，处理生成结果占用的 CPU 时间可能落在两轮 GPU 工作之间。重叠循环先选择并提交当前 batch，把对应记录放入结果队列，再取出上一 batch 的结果更新请求。若采样需要额外准备，循环会在依赖满足后触发。这个改动减少的是步间 CPU 等待产生的 GPU 空档，关键在于结果何时可消费以及哪些准备工作可以提前做 [8]。

**TensorRT-LLM：先做容量判断，再组本轮 batch。** 动态加入请求时，KV block 可能不足，有些请求的先前工作也可能尚未完成。其 PyTorch backend 的调度流程先从活动请求中判断哪些请求可以得到资源，再从满足容量条件的集合里挑出本轮 context 和 generation 请求。第二步还可以根据在途请求和当前依赖跳过未就绪的工作。这项设计让容量约束和本轮执行计划在提交 GPU 前相互对齐，针对的是动态 batch 的资源管理成本 [9]。

**DeepInfer：提前准备下一轮，并按 query 数查找捕获规格。** 官方说明把当前轮的 GPU 前向与采样，与 CPU 准备下一轮及处理更早的输出交错起来。其公开 graph runner 维护有序的捕获规格，对本轮 query 总数做下界查找，取最小可覆盖的规格，然后重放。查找函数在超出已捕获范围时报错，调用方必须保证适用条件或另行处理。这是 DeepSeek 公开离线实现中可核对的路径 [10, 11]。

## 参考与引用

1. Yu G I, Jeong J S, Kim G W, et al. Orca: A Distributed Serving System for Transformer-Based Generative Models. *OSDI*, 2022. [论文](https://www.usenix.org/system/files/osdi22-yu.pdf)
2. Kwon W, Li Z, Zhuang S, et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. *SOSP*, 2023. [论文](https://arxiv.org/html/2309.06180)
3. FlashInfer Project. FlashInfer Attention Kernels. [技术文档](https://docs.flashinfer.ai/api/attention.html)
4. Triton Project. Fused Softmax. [技术教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
5. vLLM Project. torch.compile Integration. [设计文档](https://docs.vllm.ai/en/v0.11.2/design/torch_compile/)
6. PyTorch Contributors. CUDA Semantics, CUDA Graphs. [技术文档](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs)
7. vLLM Project. CUDA Graphs. [设计文档](https://docs.vllm.ai/en/v0.11.2/design/cuda_graphs/)
8. SGLang Project. Scheduler, v0.5.5. [源码](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/managers/scheduler.py#L892-L941)
9. NVIDIA. TensorRT-LLM PyTorch Backend Scheduler. [技术文档](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/scheduler.md)
10. DeepSeek-AI. DeepInfer Inference Deployment Q&A. [技术说明](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)
11. DeepSeek-AI. DeepInfer CUDA Graph Runner. [源码](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/cuda_graph_runner.py)
