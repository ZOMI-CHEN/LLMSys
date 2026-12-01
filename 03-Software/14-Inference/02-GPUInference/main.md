<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.2 GPU 推理架构

::: {.source-credit}
By ZOMI
:::

同一个聊天服务里，有人只问一个名字，有人想要一份完整的食谱。GPU 可以在同一轮处理这两个请求，也可以在短回答结束后立即换入新请求。原因在于，大模型的权重和算子依赖关系虽然固定，每次调用算子时，Runtime 仍然可以传入本轮的 token 数、序列位置和 KV 索引，选择适用的 kernel 并设置 grid。同一份权重因此可以服务于一轮轮成员和长度都在变化的动态 batch。

这种灵活性让短请求能提前返回，也让调度器能控制长 prompt 每轮占用的计算量。但每换一组请求，CPU 都要更新执行计划，GPU 要处理长短不齐的输入。要理解动态推理的收益和代价，可以先看一个请求从进入服务到生成首 token，究竟经过哪些模块。

## 大模型推理引擎架构

在作者的第一张图里，以图像分类、检测为代表的 CV 小模型通常沿「格式转换与图优化 → IR / Schema → Runtime → 算子实现」部署。以一张图像为例，服务执行一次前向就能得到分类或检测结果，也可以把多张图像合在一个 batch 中执行。第二张图在这个计算栈之上增加了生成服务所需的职责。一次 prompt 会触发多轮前向，推理引擎必须跨轮次保留 KV、更新请求顺序、执行采样，并把生成结果流式返回客户端 [1, 2, 13]。

![NVIDIA GPU 上的大模型推理引擎。以作者《LLM 推理引擎与服务化》为改绘蓝本，沿用《传统推理引擎》的 Runtime、算子与硬件分层。](images/gpu-engine-stack.svg){#fig-gpu-engine-stack}

**服务入口与生成管理。** API Server 与 Tokenizer 负责收发请求和文本转换。请求调度、KV Cache 管理和采样共同维护每条序列的生命周期：调度器分配本轮的 token 预算，KV Cache 管理器维护 block table，采样模块按 temperature、top-p 等配置生成 token。部署时可以用容器封装服务，也可以由 Triton Inference Server 承载入口。推理引擎消费的是入口传来的请求与生成参数。

**加载时确定计算方式。** 以一层 QKV Projection 为例，部署时选用的权重格式决定了哪些实现可用。BF16 权重可以交给支持该布局的 GEMM 实现，例如 cuBLASLt；若权重以低比特格式打包，则需要能解释该布局及其缩放参数的实现。大模型结构和权重在许多请求之间复用，运行时仍可以根据本轮输入行数选择合适的 kernel [14]。

**Runtime、算子与硬件。** Runtime 组织 Prefill 和 Decode 的前向执行，按需调用 GEMM、Attention 和逐元素算子，也可以重放已经捕获的 CUDA Graph。kernel 在 NVIDIA GPU 的 SM 上执行，权重、激活和实际的 K、V 数据位于 GPU 显存。调度策略可以进一步把 Prefill 和 Decode 部署到不同实例，本节以两者共享同一 GPU 执行路径为例。

## 动态请求调度与执行

### 每轮如何推进请求

服务入口将 prompt 转成 token ID，调度器从等待队列和生成中的请求里挑选本轮的工作。它给每条请求指定本轮推进的 token 数，KV Cache 管理器为新增位置预留写入空间。执行器把 token、位置和 block table 一起打包，于是长度不同的请求可以共用大模型权重，同时读取各自的历史。

前向得到 logits 后，采样器选出新的 token。采样可以并入 GPU 执行器，由执行器把 token ID 和必要状态交给请求管理端。服务入口流式返回可见文本，调度器根据停止条件决定请求是继续 Decode，还是结束并释放持有的 KV 引用 [1, 2]。

### 从 Prefill 到混合 batch

第 1 轮，用户 A 问 “What's your name?”，用户 B 问 “Can you give me a pancake recipe?”。假设分词后 A 有 4 个输入 token，B 有 7 个，两条 prompt 都能放进本轮预算。Prefill 一次处理 11 个输入位置，分别写入 A 和 B 的 KV。采样器读取每条 prompt 最后一个位置的 logits，为 A 选出名字（例如 “Ada”），为 B 选出食谱开头的 “Mix”。这里假设示例中的输出片段各占一个 token，输入输出的分词仅用于演算。

第 2 轮，A 和 B 各自把刚采样的 token 送回大模型，两个 Decode 位置共用一次前向。A 在名字后采样到 EOS，回答结束；B 在 “Mix” 后采样到 “ flour”，还要继续列出原料。就在这一轮运行期间，用户 C 提问 “Why is ice slippery?”，其 5 个输入 token 进入等待队列。

第 3 轮，调度器让 B 继续 Decode，并把 C 的 Prefill 加进同一个 batch。B 只需输入上轮采样的 “ flour” 这 1 个 token，C 却要一次输入整条 prompt。两条请求合计占用 6 个位置，因此调度器需要同时检查 token 预算、KV 空间以及 Attention backend 对混合输入的支持。

![上半图展示三条请求的完整时间线，下半图对照第 2、3 轮实际提交的输入。](images/dynamic-batch-iterations.svg){#fig-gpu-dynamic-batch}

| 轮次 | A | B | C | 输入 token |
|:---:|:---:|:---:|:---:|---:|
| 1 | Prefill · 4 | Prefill · 7 | — | 11 |
| 2 | Decode · 1 | Decode · 1 | — | 2 |
| 3 | — | Decode · 1 | Prefill · 5 | 6 |

后两轮都服务两条请求，GPU 实际处理的行数却从 2 增至 6。B 沿用原有 KV，在末尾追加一个位置；C 建立自己的 KV，处理完 5 个位置才采样首 token。请求级调度交给执行器的正是这份变长输入。第 14.4 节讨论每轮预算的选择，第 14.5 节展开 KV block 的管理。

## 变长输入与算子执行

### 变长 token 如何打包

第 3 轮可以把输入打包成六行。第一行属于 B，后五行属于 C。对线性层而言，每一行都乘同一份权重，输入的 token 维是 6，即 $X\in\mathbb{R}^{6\times d}$，其中 $d$ 是隐藏维度。batch 变化时，矩阵乘法的行数跟着变，权重尺寸保持固定。

Attention 还需要弄清楚每一行属于谁。执行器对每请求的输入 token 数做前缀和，本轮得到 $[0,1,6]$。它表示 B 的输入行是 $[0,1)$，C 的输入行是 $[1,6)$。运行 Attention 时，每条请求还带自己的历史长度和 KV block 映射。B 的 query 会访问 B 的历史及本轮写入的 KV，C 的第 $j$ 个 query 只访问 C 的前 $j$ 个位置。矩阵中的相邻行可以共享权重，Attention 的访问边界则由元数据明确给出 [1, 3]。

### kernel 的选择与启动

在 eager 路径上，每当大模型前向执行到一个算子，推理引擎或算子库就按设备架构、dtype、layout 和 shape 等条件选择适用的实现，这个选择过程称为 **kernel dispatch**。例如，加载大模型时可以先确定 Attention backend，每轮再根据 query 长度决定是否采用单 token Decode 的专用 kernel。选定实现后，Runtime 设置 grid 和 block，把输入指针、长度等参数随 kernel 提交到 CUDA stream，完成 **kernel launch**。一个算子如果需要分阶段计算，一次调用也可以产生多次 launch。

先用一个简化的逐元素算子看 GPU 在哪里处理边界。假设 kernel 每个 block 处理 4 个元素，实际输入为 $N=6$。Runtime 启动 $\lceil N/4\rceil=2$ 个 block。block 编号为 $b$，block 内位置为 $u$，则元素编号 $i=4b+u$。第一个 block 处理 0–3，第二个 block 覆盖 4–7，其中只有 4 和 5 满足 $i<N$。对带边界判断的实现，后两个位置的读写会被屏蔽。下轮收到新的 $N$ 时，可以刷新 grid 大小和参数，继续使用相同的 kernel。若另有适用于对齐输入的向量化实现，dispatch 也可以在满足对齐等条件时选择它。block 大小取 4 只为示意，实际实现还需考虑访存粒度、寄存器、并行度等约束 [4]。

![从算子调用、kernel dispatch 到 grid 配置及边界判断](images/dynamic-kernel-dispatch.svg){#fig-gpu-kernel-dispatch}

### GPU 如何并行处理变长输入

![一次 launch 的 grid 如何映射到 NVIDIA GPU 的 SM。箭头给出一种可能的分配。](images/gpu-block-warp.svg){#fig-gpu-block-warp}

把上例放大到实际的线程组织。假设逐元素 kernel 每个线程处理一个元素，每个 block 配置 64 个线程，处理 250 个元素就需要 4 个 block。GPU 将就绪的 block 分配给有足够寄存器和 shared memory 的 SM，每个 block 在一个 SM 上执行。一个 block 的 64 个线程组成两个 32 线程的 warp，SM 从就绪的 warp 中选择并发射指令。最后一个 block 的线程仍按相同方式组成 warp，只是编号 250–255 的线程在边界判断处屏蔽读写。输入增长时可以增加 grid 中的 block 数；SM 的个数和每个 warp 的宽度都无需随请求改变 [12]。

变长 Attention 多了一层工作分解。仍用 B 的 1 行和 C 的 5 行作例子，假设每个 query tile 最多处理 4 行。执行前可由偏移算出各请求的 query 长度，再构造任务列表。B 生成一个 tile，C 生成两个 tile。任务带有请求编号、query 起点和有效行数。block 拿到任务后，通过请求编号找到对应的 KV block，并对末尾不足 4 行的位置做边界判断。读历史 KV 时还要按该请求的长度和因果边界处理。这样可以把不同形状的任务送进同一次 kernel launch，也能保留各请求自己的访问范围。图中的逐元素例子用全局长度判断边界，Attention 例子则在每个请求或 tile 内判断边界。

| 任务 | 请求 | 读入 query 行 | 有效行数 |
|---|---|---|---:|
| 0 | B | 0 | 1 |
| 1 | C | 1–4 | 4 |
| 2 | C | 5 | 1 |

第 2 个 C tile 的 query 起点是全局第 5 行，在 C 内处于第 4 个位置（从 0 开始）。去掉 B 占用的 1 行后，才能用 C 自己的位置计算因果边界。类似地，B 在打包后虽然处在第 0 行，其时间位置仍是 B 已有上下文长度。

任务表是一种实现方式。真实的 Attention backend 还可以按 head、查询或 KV 维度拆分工作，或为单 token Decode 选更合适的 kernel。长序列可能需要扫描更多 KV，即使 query 数相同也可能占用更久。短查询专用 kernel 可以针对常见形状做得更紧凑，通用变长路径则覆盖多种请求组合。两者的取舍来自可用并行度、访存和元数据开销 [3]。

## 图优化与 CPU/GPU 重叠

### 局部图如何划分算子

把大模型的一段前向简化成「Normalization → QKV Projection → Attention → Output Projection → Residual Add」。逐算子执行时，Runtime 按这条依赖链调用各实现。**整图编译**要把选定范围内的前向表示成一个可追踪的图，编译器在整个范围里看到数据依赖，可以做跨算子分析。图可以包含支持的外部算子，也可以通过符号 shape 支持一部分动态尺寸。

**局部图编译**显式选择图的边界。例如前后两段投影与逐元素算子由编译器优化，中间的 Attention 保留为一个由 Runtime 调用的算子。编译器可以在投影后的 bias 和 activation、或输出投影后的逐元素运算之间消除部分中间读写，具体融合取决于 backend。到了 Attention 的边界，Runtime 把 Q、序列边界和 KV 状态交给它，再把输出交给后一段。Attention 内部仍能按本轮元数据选择实现。这样可以独立复用前后段的编译产物。代价是跨边界的融合机会减少，中间张量可能要落到显存，Runtime 也多一次交接 [5]。

![沿依赖链划分局部图。示例把需要独立调度的 Attention 留在两个编译段之间。](images/piecewise-graph-compilation.svg){#fig-gpu-piecewise-compile}

运行时先检查两侧编译产物的适用条件，例如 dtype、layout 和 token 维的范围，再顺序执行前段、Attention 和后段。假设前段把 token 维记成符号 $T$，而且编译后的条件同时覆盖 $T=2$ 和 $T=6$，两轮就能使用同一份编译产物。Attention 仍分别读取两轮各自的请求边界。若某段只为 $T=2$ 做了专门优化，第 3 轮便要选另一份产物、重新编译，或使用通用路径，具体取决于推理引擎。整图也能支持符号 shape。区别在于局部图把需要重新选路径的范围限制在对应区域，同时缩小了编译器的优化视野 [5]。

划分时优先看边界是否让有用的优化落空。如果一段内只有少数大 kernel，切得更细可能既省不了多少显存流量，也省不下多少 launch。反过来，把一段容易随输入变化的逻辑隔开，可能让两侧更经常命中已编译的执行路径。图中的 Attention 边界只是一个可解释的选择，实际编译器也可以把兼容的 Attention 纳入更大的图。

### CUDA Graph 如何复用提交

局部图编译改变的是**一段算子如何生成和执行**。CUDA Graph 缓存的是**一段 GPU 工作怎样提交**。一段已编译的子图可以由 Runtime 普通提交，也可以提前预热和 capture，之后用一次 graph launch 重放其中的多项 GPU 工作。常见 capture/replay 路径需要复用捕获时的缓冲区地址和兼容的执行规格，输入 token 和元数据可以写进这些固定缓冲区 [6]。

![CUDA Graph 的捕获与重放。K₁、K₂、K₃ 是有先后依赖的三个 kernel。](images/cuda-graph-replay.svg){#fig-gpu-graph-replay}

捕获时，Runtime 在 stream 上记录各项 GPU 工作及其依赖，再实例化可执行图。重放时，先把当轮数据写入捕获时约定的地址，保证写入对后续读取可见，再提交这张图。GPU 仍然要执行图中的每个 kernel，省下来的是 CPU 为同一串操作逐次发起 launch 的工作。

例如推理引擎准备了一个容纳 8 个输入 token 的规格。它要重放第 3 轮的 6 行，前提是捕获段支持这种混合输入，并能正确处理另外 2 行的 padding。实际 token 利用率是 $6/8$，padding 是否造成额外工作取决于那两行经过哪些算子。规格过少，更多 batch 要用普通提交或承担较多 padding。规格过多则会增加捕获时间和缓冲区管理成本。推理引擎因此可以对固定形状的 Decode 路径做大段重放，对混合 batch 做分段重放，也可以直接提交。普通提交仍可以使用已经编译好的局部图。

### CPU 调度如何与前向重叠

即使一次 GPU 前向用 CUDA Graph 提交，CPU 若必须等本轮输出才能整理下一轮，GPU 在两轮之间仍可能空闲。推理引擎可以先做独立于本轮结果的工作，例如接收新请求、计算候选 token 预算、处理上一轮已经就绪的输出。下一轮如果依赖本轮采样的 token，则仍要保证生产和消费的顺序。同一 CUDA Stream 可以通过执行顺序表达依赖，跨 Stream 可以用 Event 表达。需要根据停止条件决定是否继续的工作，也要等结果就绪。

![串行执行与 CPU/GPU 重叠的示意时间线](images/cpu-gpu-overlap-timeline.svg){#fig-gpu-overlap}

设稳定 Decode 时每轮 GPU 工作耗时 $G$，可以与 GPU 重叠的 CPU 工作耗时 $H$，必须留在关键路径上的串行依赖耗时 $D$。串行时，理想化的步周期是 $G+H+D$。没有额外争用时，$G$ 与 $H$ 最多重叠 $\min(G,H)$，因此重叠后的周期下界为

$$
P_{\mathrm{overlap}}\ge\max(G,H)+D.
$$

这条式子解释了何时值得优先减少 CPU 工作。如果 $H$ 已经完全藏在 $G$ 里，继续削减 $H$ 对稳定步周期的收益有限。若每轮还要等待一次取回采样结果的同步，压低 $D$ 才能继续缩短 GPU 的空档。GPU 空档缩短能改善持续 Decode 的输出间隔，单请求 TPOT 还取决于它何时被选进 batch，以及同轮有没有较重的 Prefill。

## 动态执行开销与优化

### 动态 batch 的收益与代价

让 C 在 A 退出后补入，既缩短 C 的排队时间，也让大模型的线性层一次处理更多行，共用同一批权重读取。但服务需要持续给正在生成的 B 返回 token。对 B 而言，第三轮的等待由整轮关键路径决定，其中既有 NVIDIA GPU 开始工作之前的空档，也有同轮新增的 GPU 工作。

**CPU 提交空档。** 每轮的请求集合与 KV 索引都可能变化，CPU 得生成新的执行计划和元数据。逐算子提交时，一轮前向还会发出许多 kernel launch。短 kernel 如果消耗了队列中已有工作，而下一项尚未提交，GPU 就会空闲。纯 Decode 每条请求通常只推进一个位置，更容易让固定的提交成本占据较大比例。CUDA Graph 可以合并提交，重叠调度则可以把整理下一轮输入的部分工作移出空档，两者可以同时使用 [6–8]。

**SM 并行度与显存流量。** token 少时，某些算子生成的 block 数量不足以铺开所有 SM；token 合并后，GEMM 通常有更多可并行的 tile，也有机会让更多输入行复用权重。Attention 的工作量还取决于历史长度。在前面的例子里，B 和 C 都有仅一行有效的 query tile，但 B 可能要读取很长的历史 KV，C 的最后一个 tile 只需访问自己较短的前缀。若 block 的任务大小差异明显，较短的任务完成后，剩余的长任务仍会占用部分 SM。用固定长度补齐能简化调度，却可能让部分算子多读、多写或多算。变长 kernel 用请求自己的边界限制访问，也要承担元数据读取和任务划分的成本 [3, 12, 15]。

**Prefill 与 Decode 争用。** C 加入后可以更早生成首 token，但 B 仍要等同一轮前向结束。长 prompt 集中进入一轮时，Prefill 会增加投影行数和 Attention 工作量，可能推高 B 的 TPOT。GPU 已经在执行这些工作时，减少 CPU launch 并不能消除这段等待。此时要控制每轮放入多少 Prefill 工作，让 Decode 有机会按更稳定的节奏推进 [16]。

### 推理引擎如何取舍

**vLLM 用分段重放保留变长路径。** 在支持相应模式的配置中，规则的 Decode batch 可以整段重放。混合 batch 则可以重放 Attention 两侧兼容的分段，Attention 读取本轮元数据并单独执行。若形态合适但实际有 6 行，最小捕获规格有 8 行，图内的 GEMM 仍可能按 8 行执行。选择捕获规格时需要同时考虑 launch 节省、padding 和常驻缓冲区，命中图只是其中一个条件 [5, 7]。

**TensorRT-LLM 用分块 Prefill 控制单轮工作。** 假设本轮预算是 4 个输入 token，先给 B 留 1 个 Decode 位置，C 的 5 个 prompt token 便只能分成两轮处理。在这个简化例子里，第一轮是 B 的 1 个 Decode 加 C 的 3 个 Prefill，下一轮再处理 B 的 1 个 Decode 和 C 剩余的 2 个 Prefill。C 的第一段写入 KV 并保留到下一轮，第二段完成后才采样首 token。这样限制了 B 单轮等待的 Prefill 工作，C 则要跨轮完成 prompt。这是按 token 预算解释分块的教学示例，实际 chunk 大小还受 KV block 对齐等条件约束 [16]。

![一次处理与分块 Prefill 的对照。分块后 C 的 KV 跨轮保留，B 仍可逐轮 Decode。](images/chunked-prefill.svg){#fig-gpu-chunked-prefill}

SGLang 的重叠调度针对 CPU 空档，提交当前 batch 后再消费上一轮已经就绪的结果。DeepInfer 的公开实现同样交错调度与前向，并按 query 总数查找可覆盖的捕获规格。两者与前文的重叠时间线和图重放机制相对应 [8, 10, 11]。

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
12. NVIDIA. CUDA Programming Guide. [Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
13. vLLM Project. Architecture Overview. [设计文档](https://docs.vllm.ai/en/stable/design/arch_overview/)
14. NVIDIA. cuBLAS Library User Guide, Introduction and cuBLASLt. [技术文档](https://docs.nvidia.com/cuda/cublas/)
15. NVIDIA. CUDA C++ Best Practices Guide, Occupancy and Memory Optimizations. [技术文档](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
16. NVIDIA. TensorRT-LLM Attention, In-flight Batching and Chunked Context. [技术文档](https://nvidia.github.io/TensorRT-LLM/features/attention.html)
