<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.2 NVIDIA GPU 推理架构

::: {.source-credit}
By ZOMI
:::

在线生成的负载每轮都在变化。请求会陆续到达或结束，活跃序列的上下文长度也各不相同。推理引擎可以每轮重新组 batch，因为 NVIDIA GPU 的执行接口允许 Runtime 在算子调用时选择 kernel 和 grid，并为本轮传入 token 数、序列位置和 KV 索引。网络结构和权重保持固定，同一套前向就可以计算不同的请求组合。

动态 batch 能让新请求及时进入执行，并增加 GPU 每轮可处理的工作。代价来自重新调度和打包、GPU 上长短不一的 kernel 任务，以及为复用固定规格的 CUDA Graph 所做的 padding。沿着请求从服务入口到 GPU 的路径，可以看到这些开销分别由哪一层承担。

## 大模型推理引擎架构

图像分类这类 CV 推理通常在一次前向后返回结果。大模型在线生成需要把多轮前向组织成一个服务：每轮都要选请求、安排 token 和 KV 空间，再把采样结果交回请求管理。@fig-gpu-engine-stack 将这套架构画成客户端、CPU 侧推理引擎和 NVIDIA GPU 三部分，展示执行计划怎样下发、采样结果怎样返回 [1, 2, 13]。

![NVIDIA GPU 上的大模型在线推理架构。改绘自作者《LLM 推理引擎与服务化》，硬件部分依据 NVIDIA Hopper 架构简化绘制 [17]。NVIDIA 标志见 [22]。](images/gpu-engine-stack.png){#fig-gpu-engine-stack}

先沿 @fig-gpu-engine-stack 上半部分的向下路径看。服务入口将 prompt 转成 token ID。请求调度器在队列和活跃请求之间分配 token 预算，并向右侧的 KV Cache 管理模块确认新增位置能写入哪些 block。两条线一起接到大模型执行器，分别传入本轮工作和读取历史需要的 KV 索引。图右侧的灰色虚线来自加载过程。大模型的网络结构、权重格式与 GPU 共同约束可用的 backend，例如低比特打包权重需要能解释其布局和缩放参数的 GEMM 实现 [14]。

再看图的下半部分。执行器按本轮计划打包输入，Runtime 沿 CUDA stream 提交 kernel，或重放已有的 CUDA Graph。右下角以 Hopper 为例画出 SM、共享 L2 和 HBM。满足 dtype、布局和实现条件的 GEMM 可使用 SM 中的 Tensor Core，Attention 通过本轮索引访问各请求的历史 KV，权重和 KV 数据可以经 L2 从 HBM 读入。CPU 侧的 block table 描述这些数据的位置，实际 K、V 数据留在 GPU 显存中 [12, 17]。

紫色箭头是回程。以 GPU 上完成采样的路径为例，推理引擎把 token ID 和就绪通知交给 CPU 侧的结果处理模块，由它判断停止条件、更新调度器，并将可见文本经服务入口流式返回。调度器据此保留继续生成的请求，回收已经完成的请求所占资源。

## 动态请求调度与执行

### 每轮如何推进请求

每轮先从就绪请求中选取 token。对于刚进入服务的请求，这些 token 来自 prompt。对于正在 Decode 的请求，通常来自上一轮采样。调度器除了控制本轮 token 数，还要为即将写入的 KV 留出空间。执行器据此打包输入，采样结果再推进每条请求的状态。达到停止条件后，调度器释放请求持有的 KV 引用，空出的预算可供其他请求使用 [1, 2]。

### 从 Prefill 到混合 batch

第 1 轮，用户 A 问 “What's your name?”，用户 B 问 “Can you give me a pancake recipe?”。假设分词后 A 有 4 个输入 token，B 有 7 个，两条 prompt 都能放进本轮预算。Prefill 一次处理 11 个输入位置，分别写入 A 和 B 的 KV。采样器读取每条 prompt 最后一个位置的 logits，为 A 选出名字（例如 “Ada”），为 B 选出食谱开头的 “Mix”。这里假设示例中的输出片段各占一个 token，输入输出的分词仅用于演算。

第 2 轮，A 和 B 各自把刚采样的 token 送回大模型，两个 Decode 位置共用一次前向。A 在名字后采样到 EOS，回答结束；B 在 “Mix” 后采样到 “ flour”，还要继续列出原料。就在这一轮运行期间，用户 C 提问 “Why is ice slippery?”，其 5 个输入 token 进入等待队列。

第 3 轮，调度器让 B 继续 Decode，并把 C 的 Prefill 加进同一个 batch。B 只需输入上轮采样的 “ flour” 这 1 个 token，C 却要一次输入整条 prompt。两条请求合计占用 6 个位置，因此调度器需要同时检查 token 预算、KV 空间以及 Attention backend 对混合输入的支持。

如 @fig-gpu-dynamic-batch 所示，上下两部分分别展示三轮时间线和两轮输入的变化。

![上半图展示三条请求的完整时间线，下半图对照第 2、3 轮实际提交的输入。](images/dynamic-batch-iterations.png){#fig-gpu-dynamic-batch}

| 轮次 | A | B | C | 输入 token |
|:---:|:---:|:---:|:---:|---:|
| 1 | Prefill · 4 | Prefill · 7 | — | 11 |
| 2 | Decode · 1 | Decode · 1 | — | 2 |
| 3 | — | Decode · 1 | Prefill · 5 | 6 |

后两轮都服务两条请求，GPU 实际处理的行数却从 2 增至 6。B 沿用原有 KV，在末尾追加一个位置；C 建立自己的 KV，处理完 5 个位置才采样首 token。请求级调度交给执行器的正是这份变长输入。第 13.4 节讨论每轮预算的选择，第 13.5 节展开 KV block 的管理。

## 变长输入与算子执行

### 变长 token 如何打包

第 3 轮可以把输入打包成六行。第一行属于 B，后五行属于 C。对线性层而言，每一行都乘同一份权重，输入的 token 维是 6，即 $X\in\mathbb{R}^{6\times d}$，其中 $d$ 是隐藏维度。batch 变化时，矩阵乘法的行数跟着变，权重尺寸保持固定。

Attention 还需要弄清楚每一行属于谁。执行器对每请求的输入 token 数做前缀和，本轮得到 $[0,1,6]$。它表示 B 的输入行是 $[0,1)$，C 的输入行是 $[1,6)$。运行 Attention 时，每条请求还带自己的历史长度和 KV block 映射。B 的 query 会访问 B 的历史及本轮写入的 KV，C 的第 $j$ 个 query 只访问 C 的前 $j$ 个位置。矩阵中的相邻行可以共享权重，Attention 的访问边界则由元数据明确给出 [1, 3]。

### kernel 的选择与启动

在 eager 路径上，每当大模型前向执行到一个算子，推理引擎或算子库就按设备架构、dtype、layout 和 shape 等条件选择适用的实现，这个选择过程称为 **kernel dispatch**。例如，加载大模型时可以先确定 Attention backend，每轮再根据 query 长度决定是否采用单 token Decode 的专用 kernel。选定实现后，Runtime 设置 grid 和 block，把输入指针、长度等参数随 kernel 提交到 CUDA stream，完成 **kernel launch**。一个算子如果需要分阶段计算，一次调用也可以产生多次 launch。

先用一个简化的逐元素算子看 GPU 在哪里处理边界。假设 kernel 每个 block 处理 4 个元素，实际输入为 $N=6$。Runtime 启动 $\lceil N/4\rceil=2$ 个 block。block 编号为 $b$，block 内位置为 $u$，则元素编号 $i=4b+u$。第一个 block 处理 0–3，第二个 block 覆盖 4–7，其中只有 4 和 5 满足 $i<N$。对带边界判断的实现，后两个位置的读写会被屏蔽。下轮收到新的 $N$ 时，可以刷新 grid 大小和参数，继续使用相同的 kernel。若另有适用于对齐输入的向量化实现，dispatch 也可以在满足对齐等条件时选择它。block 大小取 4 只为示意，实际实现还需考虑访存粒度、寄存器、并行度等约束 [4]。

@fig-gpu-kernel-dispatch 将 dispatch、launch 和 GPU 上的边界判断分开标出。

![从算子调用、kernel dispatch 到 grid 配置及边界判断](images/dynamic-kernel-dispatch.png){#fig-gpu-kernel-dispatch}

### GPU 如何并行处理变长输入

@fig-gpu-block-warp 展示了四个 block 分到两个 SM 的一种可能方式。

![一次 launch 的 grid 如何映射到 NVIDIA GPU 的 SM。箭头给出一种可能的分配。](images/gpu-block-warp.png){#fig-gpu-block-warp}

把上例放大到实际的线程组织。假设逐元素 kernel 每个线程处理一个元素，每个 block 配置 64 个线程，处理 250 个元素就需要 4 个 block。GPU 将就绪的 block 分配给有足够寄存器和 shared memory 的 SM，每个 block 在一个 SM 上执行。一个 block 的 64 个线程组成两个 32 线程的 warp，SM 从就绪的 warp 中选择并发射指令。最后一个 block 的线程仍按相同方式组成 warp，只是编号 250–255 的线程在边界判断处屏蔽读写。输入增长时可以增加 grid 中的 block 数；SM 的个数和每个 warp 的宽度都无需随请求改变 [12]。

变长 Attention 多了一层工作分解。仍用 B 的 1 行和 C 的 5 行作例子，假设每个 query tile 最多处理 4 行。执行前可由偏移算出各请求的 query 长度，再构造任务列表。B 生成一个 tile，C 生成两个 tile。任务带有请求编号、query 起点和有效行数。block 拿到任务后，通过请求编号找到对应的 KV block，并对末尾不足 4 行的位置做边界判断。读历史 KV 时还要按该请求的长度和因果边界处理。这样可以把不同形状的任务送进同一次 kernel launch，也能保留各请求自己的访问范围。图中的逐元素例子用全局长度判断边界，Attention 例子则在每个请求或 tile 内判断边界。

下表的两种行号都从 0 开始。打包后的全局行号用于读取 query 张量，请求内行号只对本轮该请求的 query 编号。全局行号减去请求在打包张量中的起始偏移，就得到请求内行号。

| 任务 | 请求 | 打包后的全局 query 行号 | 本轮请求内 query 行号 | 有效行数 |
|---|---|---|---|---:|
| 0 | B | 0 | 0 | 1 |
| 1 | C | 1–4 | 0–3 | 4 |
| 2 | C | 5 | 4 | 1 |

C 的起始偏移是 1，所以第二个 tile 从全局行号 5 读取，对应 C 本轮的行号 4。计算因果边界时，还要把本轮请求内行号加到该请求已有的上下文长度上。例如，B 的本轮行号为 0，它在序列中的位置等于 B 已有的上下文长度。

任务表是一种实现方式。真实的 Attention backend 还可以按 head、查询或 KV 维度拆分工作，或为单 token Decode 选更合适的 kernel。长序列可能需要扫描更多 KV，即使 query 数相同也可能占用更久。短查询专用 kernel 可以针对常见形状做得更紧凑，通用变长路径则覆盖多种请求组合。两者的取舍来自可用并行度、访存和元数据开销 [3]。

## 图优化与 CPU/GPU 重叠

### 局部图如何划分算子

把大模型的一段前向简化成「Normalization → QKV Projection → Attention → Output Projection → Residual Add」。逐算子执行时，Runtime 按这条依赖链调用各实现。**整图编译**要把选定范围内的前向表示成一个可追踪的图，编译器在整个范围里看到数据依赖，可以做跨算子分析。图可以包含支持的外部算子，也可以通过符号 shape 支持一部分动态尺寸。

**局部图编译**显式选择图的边界。例如前后两段投影与逐元素算子由编译器优化，中间的 Attention 保留为一个由 Runtime 调用的算子。编译器可以在投影后的 bias 和 activation、或输出投影后的逐元素运算之间消除部分中间读写，具体融合取决于 backend。到了 Attention 的边界，Runtime 把 Q、序列边界和 KV 状态交给它，再把输出交给后一段。Attention 内部仍能按本轮元数据选择实现。这样可以独立复用前后段的编译产物。代价是跨边界的融合机会减少，中间张量可能要落到显存，Runtime 也多一次交接 [5]。

如 @fig-gpu-piecewise-compile 所示，Attention 前后的切分把可编译算子分成两段。

![沿依赖链划分局部图。示例把需要独立调度的 Attention 留在两个编译段之间。](images/piecewise-graph-compilation.png){#fig-gpu-piecewise-compile}

运行时先检查两侧编译产物的适用条件，例如 dtype、layout 和 token 维的范围，再顺序执行前段、Attention 和后段。假设前段把 token 维记成符号 $T$，而且编译后的条件同时覆盖 $T=2$ 和 $T=6$，两轮就能使用同一份编译产物。Attention 仍分别读取两轮各自的请求边界。若某段只为 $T=2$ 做了专门优化，第 3 轮便要选另一份产物、重新编译，或使用通用路径，具体取决于推理引擎。整图也能支持符号 shape。区别在于局部图把需要重新选路径的范围限制在对应区域，同时缩小了编译器的优化视野 [5]。

划分时优先看边界是否让有用的优化落空。如果一段内只有少数大 kernel，切得更细可能既省不了多少显存流量，也省不下多少 launch。反过来，把一段容易随输入变化的逻辑隔开，可能让两侧更经常命中已编译的执行路径。图中的 Attention 边界只是一个可解释的选择，实际编译器也可以把兼容的 Attention 纳入更大的图。

### CUDA Graph 如何复用提交

局部图编译改变的是**一段算子如何生成和执行**。CUDA Graph 缓存的是**一段 GPU 工作怎样提交**。一段已编译的子图可以由 Runtime 普通提交，也可以提前预热和 capture，之后用一次 graph launch 重放其中的多项 GPU 工作。常见 capture/replay 路径需要复用捕获时的缓冲区地址和兼容的执行规格，输入 token 和元数据可以写进这些固定缓冲区 [6]。

如 @fig-gpu-graph-replay 所示，捕获一次后，每轮只刷新固定缓冲区里的数据并提交一次图。

![CUDA Graph 的捕获与重放。K₁、K₂、K₃ 是有先后依赖的三个 kernel。](images/cuda-graph-replay.png){#fig-gpu-graph-replay}

捕获时，Runtime 在 stream 上记录各项 GPU 工作及其依赖，再实例化可执行图。重放时，先把当轮数据写入捕获时约定的地址，保证写入对后续读取可见，再提交这张图。GPU 仍然要执行图中的每个 kernel，省下来的是 CPU 为同一串操作逐次发起 launch 的工作。

例如推理引擎准备了一个容纳 8 个输入 token 的规格。它要重放第 3 轮的 6 行，前提是捕获段支持这种混合输入，并能正确处理另外 2 行的 padding。有效输入位置占捕获规格的比例是 $6/8$，padding 是否造成额外工作取决于那两行经过哪些算子。规格过少，更多 batch 要用普通提交或承担较多 padding。规格过多则会增加捕获时间和缓冲区管理成本。推理引擎因此可以对固定形状的 Decode 路径做大段重放，对混合 batch 做分段重放，也可以直接提交。普通提交仍可以使用已经编译好的局部图。

### CPU 调度如何与前向重叠

即使一次 GPU 前向用 CUDA Graph 提交，CPU 若必须等本轮输出才能整理下一轮，GPU 在两轮之间仍可能空闲。推理引擎可以先做独立于本轮结果的工作，例如接收新请求、计算候选 token 预算、处理上一轮已经就绪的输出。下一轮如果依赖本轮采样的 token，则仍要保证生产和消费的顺序。同一 CUDA Stream 可以通过执行顺序表达依赖，跨 Stream 可以用 Event 表达。需要根据停止条件决定是否继续的工作，也要等结果就绪。

对照 @fig-gpu-overlap 的两行 GPU 时间线，可以看到 CPU 工作在串行路径上留下空档，在重叠路径上则与前向并行。

![串行执行与 CPU/GPU 重叠的示意时间线](images/cpu-gpu-overlap-timeline.png){#fig-gpu-overlap}

设稳定 Decode 时每轮 GPU 工作耗时 $G$，可以与 GPU 重叠的 CPU 工作耗时 $H$，必须留在关键路径上的串行依赖耗时 $D$。串行时，理想化的步周期是 $G+H+D$。没有额外争用时，$G$ 与 $H$ 最多重叠 $\min(G,H)$，因此重叠后的周期下界为

$$
P_{\mathrm{overlap}}\ge\max(G,H)+D.
$$

这条式子解释了何时值得优先减少 CPU 工作。如果 $H$ 已经完全藏在 $G$ 里，继续削减 $H$ 对稳定步周期的收益有限。若每轮还要等待一次取回采样结果的同步，压低 $D$ 才能继续缩短 GPU 的空档。GPU 空档缩短能改善持续 Decode 的输出间隔，单请求 TPOT 还取决于它何时被选进 batch，以及同轮有没有较重的 Prefill。

## 动态执行开销与优化

### NVIDIA GPU 上的收益与代价

动态执行让请求在迭代边界进出 batch，减少新请求排队，也让推理引擎更容易用当前积累的 token 填满一次 GPU 前向。硬件上的收益主要落在投影层：同一权重 tile 供更多输入行复用，GEMM 也有更多 tile 可分给各个 SM。小 batch Decode 中，反复从显存读取权重的代价可能占主导；合并请求增加了每次读取对应的计算量，才更有机会用到 Tensor Core 的吞吐 [14, 15, 17]。

**提交成本。** 每轮 batch 的成员、序列长度和 KV 索引都可能变化。CPU 要生成元数据、安排输入缓冲区，再提交工作。如果 CUDA stream 中的短 kernel 执行完，而 CPU 还在准备后续工作，SM 会在两项任务之间空闲。CUDA Graph 可以缩短重复提交的路径，重叠调度则把输入准备和结果处理移出 GPU 的等待区间 [6–8]。

**访存与负载分布。** Decode Attention 的 query 数很少，每条序列要读的历史 KV 却可能相差很大。合批可以增加并行工作，但历史 KV 大多仍要按请求读取，无法像线性层权重一样在不同请求间自然复用。如果部分 block 先完成，剩余长任务仍要读 KV，GPU 就会出现只有部分 SM 在工作的尾段。按变长元数据分配 tile、按 KV 长度拆分工作，可以减少这类空闲，同时会引入索引读取、任务规划或结果归约。把变长输入补齐到固定规格更容易复用执行图，但可能增加本来无需执行的访存与计算 [3, 12, 15]。

**Prefill 与 Decode 的时间竞争。** Prefill 提供较多可并行的 token，Decode 则需要频繁返回结果。混合 batch 能让空余的 GPU 容量服务新 prompt，但一次塞入太多 Prefill 会拉长当前步的 GEMM 和 Attention。此时即使提交没有空档，Decode 还是要等 GPU 算完；优化要落在单轮工作量上 [16]。

### 图重放与分块 Prefill

vLLM 用多种图重放路径适配不同 batch。规则的 Decode 可在 backend 支持时整段重放。对混合输入，可以重放图兼容的区域，把需要动态处理的 Attention 留在图外。这样同一个执行器既可以缩短常见 Decode 批的提交路径，又能支持成员和形状变化。捕获规格越密，padding 越少，同时也需要更多捕获时间与缓冲区管理 [5, 7]。

TensorRT-LLM 的分块 Prefill 针对 GPU 已经忙碌的场景。如 @fig-gpu-chunked-prefill 所示，整段 Prefill 会把全部 prompt 工作集中到当前步。拆分后，每步只做 prompt 的一部分并写入 KV，后续块读取先前的 KV，直到末段完成才采样首 token。这样可以限制单步挤入的 Prefill，给 Decode 留出更稳定的推进机会，代价是长 prompt 可能要等更多轮才能返回首 token [16]。

![整段与分块 Prefill。绿色表示本步 Decode，黄色表示本步处理的 prompt。](images/chunked-prefill.png){#fig-gpu-chunked-prefill}

### 跨轮重叠减少 GPU 空档

以 SGLang 的普通 Decode 重叠路径为例。第 $t+1$ 轮要用第 $t$ 轮采样得到的 token，但 CPU 在准备下一轮时，只需要知道到哪里取这个 token。SGLang 用一个 GPU 上的循环缓冲区保存采样结果。调度器为当前 batch 分配槽位，把槽位索引编码成负数，作为尚未取回的 token 占位符。非负值仍是可直接使用的 token ID [8, 18, 19]。

GPU 在 forward stream 上先把采样结果写入槽位。下一轮前向在同一条 stream 上先检查输入 ID，遇到负值就从槽位读出实际 token，再执行大模型前向。CPU 同时维护结果队列：它可以先提交当前 batch，再处理上一批已经回传的结果，包括输出与停止判定。@fig-gpu-overlap 给出了这两条时间线。这里省去的是两轮前向之间等 CPU 回读 token 的往返，GPU 上仍按「采样 → 写槽位 → 取 token → 下一轮前向」执行。输出消费仍需等待拷贝完成，需要延后采样时也要遵守额外的数据依赖 [8, 18, 19]。

### 准备变长输入与重放图

DeepInfer 公开离线实现 [10] 的 worker 把当前轮前向、上一轮后处理、当前轮采样排成这个顺序。启用重叠模式后，worker 把当前轮的序列元数据、采样输出和结束 Event 一起留下，交给下一次调用处理。下一次调用可以先把新一轮前向提交给 GPU，再等待上一轮的采样 Event 并做 CPU 后处理。没有重叠时，worker 会在本轮等待采样完成并处理结果 [20]。

连续两轮 batch 的请求集合和顺序可能不同。DeepInfer 先根据两轮重叠的请求构造位置映射，把本轮的请求对应到上一轮的 GPU 采样结果。有推测 Decode时，已接受的 token 数还会改变下一轮可见的 KV 长度，worker 据上轮的 GPU 结果修正序列元数据；部分路径在本轮采样前还须等修正结果可读。这个映射同时处理了两件事：哪些请求继承上轮 GPU 上的结果，这些请求下一轮应该用什么长度运行 Attention [20]。

CUDA Graph 重放在执行器里完成。Decode 路径以本轮实际 query 总数 $Q$ 查找最小的覆盖规格 $Q_{\mathrm{cap}}$，再用占位序列补足差额。Graph runner 在捕获时分配最大规格的元数据和输出缓冲区，每种规格从中取对应视图。执行器把本轮元数据写到所选规格的输入缓冲区，重放已捕获的前向，并把输出交给独立的采样阶段。共享缓冲区减少了为每种规格重复分配的成本，但小 batch 仍可能为 padding 多执行工作。源码中，超过最大捕获规格会在查找时报错，因此进入重放前需要满足容量约束 [11, 20, 21]。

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
10. DeepSeek-AI. DeepInfer, Offline Inference. [项目说明](https://github.com/deepseek-ai/DeepInfer#offline-inference)
11. DeepSeek-AI. DeepInfer CUDA Graph Runner. [源码](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/cuda_graph_runner.py)
12. NVIDIA. CUDA Programming Guide. [Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
13. vLLM Project. Architecture Overview. [设计文档](https://docs.vllm.ai/en/stable/design/arch_overview/)
14. NVIDIA. cuBLAS Library User Guide, Introduction and cuBLASLt. [技术文档](https://docs.nvidia.com/cuda/cublas/)
15. NVIDIA. CUDA C++ Best Practices Guide, Occupancy and Memory Optimizations. [技术文档](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
16. NVIDIA. TensorRT-LLM Attention, In-flight Batching and Chunked Context. [技术文档](https://nvidia.github.io/TensorRT-LLM/features/attention.html)
17. NVIDIA. NVIDIA Hopper Architecture In-Depth. [技术说明](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
18. SGLang Project. Scheduler generation path and GPU future slots, v0.5.5. [源码](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/managers/scheduler.py#L1829-L1857)
19. SGLang Project. GPU future-token buffer, v0.5.5. [源码](https://github.com/sgl-project/sglang/blob/v0.5.5/python/sglang/srt/managers/overlap_utils.py)
20. DeepSeek-AI. DeepInfer Worker, model step and sequence-length correction. [源码](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/worker.py)
21. DeepSeek-AI. DeepInfer Model Runner, graph inputs and forward. [源码](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/model_runner.py)
22. NVIDIA Corporation. NVIDIA Logo. [矢量标志](https://commons.wikimedia.org/wiki/File:Nvidia_Logo.svg)
