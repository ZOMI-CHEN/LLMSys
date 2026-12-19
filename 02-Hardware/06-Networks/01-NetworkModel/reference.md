<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.1 大模型通信负载

- **模型结构没有成为技术主线。** 应当从 Attention、FFN、MoE、DiT 等模型结构出发，解释为什么模型分布到多颗芯片之后必然产生通信。
- **训练与推理的通信差异不够突出。** 训练更强调梯度、参数及激活值的通信，而推理更强调高频激活值、Expert Token 和 KV Cache 的传输。
- **不同模型架构的通信特征没有充分展开。** Dense、MoE、视频生成、世界模型并不是简单地使用不同的数据量，而是可能具有不同的通信模式、频率和依赖关系。
- **通信负载与网络硬件之间缺少推导过程。** 不能直接从 AllReduce、All-to-All 跳到 NVLink、InfiniBand，而应该解释模型对通信带宽、时延、拓扑及网络规模提出了什么要求。

因此，6.1 最核心的问题应该是：

> 大模型的计算结构和分布式部署方式，如何决定 AI 集群的通信负载，并进一步决定互联网络的硬件需求？

这里不应该过早进入通信协议、交换机实现、集合通信算法或者通信库，而是建立从**模型结构到通信负载，再到网络架构**的完整认知。

## **二、重新组织的章节技术主线**

建议整篇文章按照以下逻辑展开，避免按照网络术语逐个介绍。

图 6.1-1：从大模型计算结构到互联网络需求的技术主线

这张图可以作为 6.1 的开篇总图，也能够与第五章 5.1 大模型芯片负载形成对应关系：

- 5.1：模型计算负载 → 计算单元、存储容量和访存带宽。
- 6.1：模型通信负载 → 互联带宽、通信时延和网络拓扑。

# **三、建议最终目录**

建议采用 **6 个二级标题**，不再进一步拆分过多三级标题。训练、推理和不同模型的通信特征是主体内容。

## **1. 从模型计算图到通信负载**

- 单芯片执行与多芯片执行
- 张量切分与跨芯片数据依赖
- 参数、梯度、激活值、Expert Token 与 KV Cache
- 通信量、消息大小、通信频率、流量局部性和同步依赖

## **2. 大模型训练通信负载**

- Dense 模型的 TP、DP、PP 通信
- MoE 模型的 EP 与负载不均衡
- 长上下文的 CP 通信
- 后训练、强化学习与 Rollout 权重同步

## **3. 大模型推理通信负载**

- Prefill 与 Decode 的通信差异
- Dense 与 MoE 推理的通信特征
- Prefill/Decode 分离与 KV Cache 传输
- Attention/FFN 分离与高频 Token 传输

## **4. 多模态与生成模型通信负载**

- 多模态模型的编码器、连接器和主干网络
- DiT、图像生成与视频生成的迭代通信
- 语音、世界模型及 VLA 的时序通信
- Agent 工作流与跨模型状态传输

## **5. 通信模式与性能建模**

- AllReduce、AllGather、ReduceScatter、All-to-All 与 P2P
- 消息大小、有效带宽与启动时延
- 计算通信重叠与通信关键路径
- 流量矩阵、热点链路与二分带宽

## **6. 通信负载与 AI 互联网络**

- Scale-Up、Scale-Out 和 Scale-Across
- 计算、参数、存储、业务、控制及管理流量
- 不同通信负载对网络带宽、时延和拓扑的要求

**仿真实验不单独设置为第七节**，而是融入第 2、3、4、5 节的原理讲解中，归纳为两个可以复用的可视化实验。

# **四、各小节详细写作建议**

## **1. 从模型计算图到通信负载**

这一部分需要回答一个最基础的问题：为什么单颗芯片上执行模型时不涉及跨芯片通信，而将同一个模型部署到多颗芯片后，就会出现大量互联流量？

建议以 Transformer 中的一个矩阵乘法为切入点，不要直接从五种并行策略的定义讲起。

### **模型切分前后的数据依赖**

同一个矩阵乘法，计算图切分改变了数据的依赖关系，使局部计算之后必须完成跨芯片归约。

数学公式与图对应：

单芯片计算：

\\[ Y=XW \\]

采用行并行切分后：

\\[ X=[X_0,X_1],\quad W=\begin{bmatrix}W_0\\\W_1\end{bmatrix} \\]

\\[ Y=X_0W_0+X_1W_1 \\]

两个 GPU 分别完成局部计算，再执行归约通信。这就是通信负载产生的原因。

随后将模型计算图推广为分布式计算图：

\\[ G=(V,E) \\]

其中，节点 \\(V\\) 表示计算算子，边 \\(E\\) 表示张量依赖。当一条边连接的两个算子部署在不同设备上时，就需要考虑跨设备数据传输。

通信负载至少需要从五个维度描述：

- **通信对象**：传输的是什么张量或状态？
- **消息大小**：一次传输多少字节？
- **通信频率**：每层、每个 Token、每个微批次还是每个训练 Step？
- **流量局部性**：数据是否跨越芯片、节点、超节点或集群？
- **同步依赖**：接收数据之前，后续计算能否继续？

这一节建议控制篇幅，建立后文统一的通信分析方法即可。

## **2. 大模型训练通信负载**

这是 6.1 的第一处技术重点，必须深入到模型计算图及前向、反向数据流。

### **2.1 Dense 模型的训练通信**

建议沿用全书 LLMSys-50B Dense 参考模型，分别展示 TP、DP、PP 改变模型结构之后的通信。

图示采用简化的独立并行策略。实际训练会组合 TP、DP、PP、EP 和 CP。

真正需要讲清楚的是各类切分为什么产生不同的通信频率。

| 并行方式 | 主要通信对象       | 通信发生位置          |
| ---- | ------------ | --------------- |
| DP   | 参数梯度         | 梯度就绪后或梯度累积边界    |
| TP   | 激活值及其梯度      | Transformer 层内部 |
| PP   | 激活值及其梯度      | 相邻流水线 Stage     |
| EP   | Expert Token | 每个 MoE 层        |
| CP   | KV 张量及梯度     | Attention 计算内部  |

对于 DP，应当区分传统数据并行与 ZeRO/FSDP 等分片方式。后者不仅产生梯度归约，还可能在计算过程中产生参数 AllGather，因此不能简单地概括为每个 Step 只有一次 AllReduce。

### **推荐引用的第三方原图**

[MegatronLM: Training Billion+ Parameter Language Models Using GPU Model Parallelism - NVIDIA ADLR](https://images.openai.com/static-rsc-4/3qpxn-0ZvS3GXpj6tjjzx2cq2kaRknwO2AC7CjlA0ogNLUWYEOj-0HTnD1D877fAk7Lxj0WZ5nE32MizS3N9qn6oa6To3A-kaa2-Bof_M-t4WK9RYgv9Cw1vPTXGET0-q6GZMZRrx_N6X-QHg51fY_9lGaGtD2W8B-aPMSLIEeA?purpose=inline)

**Megatron-LM 并行计算原理图**

用原始的 Attention、MLP 张量切分图说明 Forward 和 Backward 中的通信位置。

[原始论文 PDF](https://people.eecs.berkeley.edu/~matei/papers/2021/sc_megatron_lm.pdf?utm_source=chatgpt.com)

[Context Parallelism Overview — AWS Neuron Documentation](https://images.openai.com/static-rsc-4/PAr4lYSnO2XU66HzDdDU0ztZjdvxml6ENEeL_leD7QprtgrUYZFDxCvA3qeQI93ZlGFiom38_2oxWRAYw3rFc9HmB-eDh4JWknTY2114FHsxAag7m6f8c7SBph_vk34GNb-dePo0-Cdldd9O7j1NbQv4pyYiAluB7WH1MG-Jgwo?purpose=inline)

**Megatron Core Context Parallel 原图**

该官方文档的 Figure 1 直接展示 TP2CP2 条件下 Attention 内部 KV 通信，以及其他算子附近的 AG/RS 通信，非常适合本节。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



[官方架构文档](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel?utm_source=chatgpt.com)

### **2.2 MoE 模型与 Expert Parallel 通信**

建议作为训练部分的重点，沿用 LLMSys-500B-A40 MoE，而不是再引入一套互不相干的参考模型。

从 Dense 的 FFN 替换为 MoE 开始，展示模型结构变化。

Dense 中的规则计算结构，演化为 MoE 中由 Router 动态决定的跨芯片 Token 交换。

这里应该解释三个核心原理。

**第一，计算稀疏不等于通信稀疏。**

500B-A40 的含义是每个 Token 仅激活部分模型参数，但通信需要根据 Router 选择的专家位置动态发生。

**第二，Expert Token 通信不同于传统 AllReduce。**

AllReduce 通常具有规则的逻辑数据布局，而 MoE 的 Dispatch 和 Combine 可能出现不同设备之间传输量不相等的情况。

**第三，慢速链路和热点专家会影响整个 MoE 层。**

即使整体平均带宽足够，少数热点专家依然可能造成等待，导致其他 GPU 计算单元利用率下降。

建议引入流量矩阵：

\\[ M\_{ij}=n\_{ij}\cdot H\cdot b \\]

其中：

- \\(n\_{ij}\\)：由设备 \\(i\\) 发送到设备 \\(j\\) 的专家 Token 副本数量。
- \\(H\\)：实际传输的 Token 向量维度。
- \\(b\\)：每个元素的传输字节数。

对于采用低维专家输入、量化通信或目的设备去重的实现，应当使用实际传输布局，而不是直接套用原始 Hidden Size。

### **推荐引用**

[DeepEP 官方项目](https://github.com/deepseek-ai/DeepEP?utm_source=chatgpt.com) 可以作为 MoE Dispatch/Combine 的主要工程案例，重点引用其专家通信接口、不同工作负载及通信计算重叠机制。无需深入 CUDA Kernel 实现，因为那部分应该放到软件篇。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



### **2.3 长上下文与 Context Parallel**

这一部分建议保留，因为长上下文、多模态以及视频模型都可能产生非常长的序列。

[Обучение GigaChat с контекстом в сотни тысяч токенов / Хабр](https://images.openai.com/static-rsc-4/Ic6zpV16RJfKgDYO5PXqqgwInQRRqlXBgBcgtXpS0OW2sM4qQLNTPxNUD4bK2p650h8Kudu6lcm1rPnFpFBs5DfecBrSfRqJNS1mk_iF0UQMU-LQP4Ex1xfqmBQmhi6HyyPtZqR0v_EE2pqLUqBWA7oGP5WE9XqAytz5IOXULlo?purpose=inline)

**Ring Attention 原论文**

每颗 GPU 保留局部 Query，KV Block 在设备之间传输，将计算过程与通信过程重叠。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



[论文原图及原理](https://arxiv.org/abs/2310.01889?utm_source=chatgpt.com)

建议结合 Megatron CP 的图，说明：

- 普通 TP 为什么不能解决所有长序列显存问题。
- 按序列维度切分之后，局部 Query 为什么依然依赖其他设备的 KV。
- Ring KV 交换与完整 KV Gathering 的区别。
- GQA、MLA 或其他 KV 压缩架构如何影响传输量。

特别需要区分：**Attention 的计算复杂度随序列长度发生变化，不等于网络传输量必然具有相同的增长规律。**

### **2.4 后训练与强化学习通信**

这一部分不需要复述第二章的强化学习算法，而应当解释训练集群与 Rollout 集群之间新的通信需求。

强化学习产生了超出传统模型并行的新通信路径：模型版本同步，以及生成数据与训练数据的交换。

建议重点解释：

- Actor 权重更新后的重新分发。
- 训练侧与推理侧并行布局不同导致的权重重新切分（Resharding）。
- Rollout Token、Log Probability、Reward 和 Advantage 等数据交换。
- 同步 RL 与异步 RL 的通信频率差异。

第三方案例可以使用 [HybridFlow 原始论文](https://arxiv.org/abs/2409.19256?utm_source=chatgpt.com)，其 3D-HybridEngine 正是针对训练与生成阶段之间的模型重新分布及通信问题设计的。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



## **3. 大模型推理通信负载**

这部分非常重要，我建议与训练部分保持相近的技术深度。

### **3.1 Prefill 与 Decode 通信差异**

建议不要只比较 FLOPS 和通信字节数，更需要对比**时间轴上的通信行为**。

### **Prefill 与 Decode 的通信形态**

定性示意图，并非实测时间。相同并行策略下，不同阶段的计算粒度和消息大小变化会导致不同的计算通信比例。

举例来说，在固定 Hidden Size 和通信数据格式的情况下，TP 的单次逻辑 Activation 消息大小可以近似表示为：

\\[ S\_{\mathrm{act}}=N\_{\mathrm{token}}\cdot H\cdot b \\]

Prefill 中可能是数千个 Token 共同参与计算，Decode 则通常是每条活跃序列新增一个 Token。

因此：

- Prefill 的大消息通信更容易受到有效带宽限制。
- 小 Batch Decode 中，小消息、高频同步更容易受到启动时延限制。
- 大 Batch Decode、MoE EP 及长上下文推理也可能遭遇带宽瓶颈，不能一概而论。

### **3.2 Prefill/Decode 分离**

P/D 分离应该重点分析 KV Cache 转移，而不是再次介绍推理框架的工作流程。

[DistServe - Want to be a MlSys wizard](https://images.openai.com/static-rsc-4/8_yuyKrrmlSZI6ovXHpPYnTG79Ta5m43ksLf6jlibwRHo0TcAxAtZwYj1L8m4BXmyMZys5XbCEoRHsveC5JxXTrSEnBSgGw1S8TZOBAOCqIj3S0l9rGpXZrckjXF8gavakNQvNZDBKOWBMYG8KuQZUizqI8uM6ZFAIxDdnKQEOk?purpose=inline)

**DistServe 原始架构图**

结合原论文讨论 Prefill 和 Decode 分别部署后，KV Cache 传输如何受到集群互联带宽的约束。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



[DistServe 论文](https://arxiv.org/abs/2401.09670?utm_source=chatgpt.com)

对于标准 MHA/GQA，单个请求的 KV Cache 逻辑数据量近似为：

\\[ S\_{\mathrm{KV}} = 2LNH\_{\mathrm{KV}}d_hb\_{\mathrm{KV}} \\]

其中 \\(L\\) 是层数，\\(N\\) 是上下文长度，\\(H\_{\mathrm{KV}}\\) 是 KV Head 数量，\\(d_h\\) 是 Head 维度。

对于 MLA，应根据实际保存的压缩潜变量及位置编码状态单独推导，而不是直接套用上面的公式。

还需要说明不同并行布局下 KV Cache 的跨 GPU 重新分布，以及已有 KV Cache 命中时，实际需要传输的增量状态。

### **3.3 Attention/FFN 分离**

这一部分建议与 P/D 分离放在一起进行结构对比，不能只用文字说明两者的差异。

P/D 改变阶段边界，A/F 改变层内执行边界，因此两者的消息大小、传输频率和网络时延约束明显不同。

P/D 分离比较关注请求级状态迁移；A/F 分离则要求每一层 Attention 和 FFN 之间反复交换激活值。

这对于超节点架构非常重要，因为过高的跨域通信时延可能抵消异构部署带来的计算与资源利用收益。

推荐引用 [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263?utm_source=chatgpt.com) 中的 A/F 分离架构与 Ping-Pong Pipeline 原图。该论文直接讨论了不同并行策略、异构部署与专家通信之间的关系。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



## **4. 多模态与生成模型通信负载**

这部分是 LLMSys 区别于传统 LLM 系统书籍的一个重要内容。不过不建议对每种模型重复介绍完整的 TP、DP、PP。

应该重点解释：**不同模型的结构变化，带来了哪些新的通信行为。**

### **4.1 多模态模型**

建议结合第一章多模态模型的技术内容，展示两种典型架构。

需要讨论：

- 独立 Encoder 部署时的特征传输。
- Projector 前后的视觉 Token 数量变化。
- 多模态统一主干内部的长序列通信。
- 不同模态 Token 比例对 CP 和 EP 负载均衡的影响。

也就是说，通信量由编码后的实际表示决定，而不是由原始图片、音频或视频文件的大小直接决定。

### **4.2 Diffusion 与 DiT 视频生成**

这是我建议重点展开的另一类负载。

传统自回归模型按照 Token 迭代执行，而 Diffusion/Flow Matching 类模型一般按照去噪或积分 Step 迭代执行。

视频 DiT 则进一步引入时空 Latent、Patch 和长序列 Attention。

不同视频分块分配到多颗 GPU 后，注意力计算可能产生跨分块的特征交换。具体通信取决于 Attention 结构和并行方案。

例如，一个简化的全局 Attention 视频 DiT，在 Latent 序列并行下，其通信量可写为：

\\[ V\_{\mathrm{total}} = \sum\_{t=1}^{K} \sum\_{\ell=1}^{L} V\_{\ell,t} \\]

其中 \\(K\\) 为去噪 Step 数，\\(L\\) 为 DiT 层数。

需要解释下列结构变化：

- 视频分辨率提升，时空 Token 数量如何变化。
- 视频帧数增加，跨时间维度 Attention 通信如何变化。
- Patch Size、Latent 压缩率对通信有什么影响。
- 全局 Attention、局部 Attention 和时空分解 Attention 的通信依赖有何不同。
- 去噪步数增加，为何导致通信重复发生。

### **推荐第三方原图**

[Enhancing Parallelism and Speedup for xDiT in Serving the Mochi-1 Video Generation Model | by xdit-project | Medium](https://images.openai.com/static-rsc-4/GPLuk5x8drCPWLP5iHhRk4uHRepA6-s9t763nT5Uz4rs2YVnl2mIYMsVJy4ETLawSC-zN3EMQLILqhdETMJFI0YPe4GHoCmGhT8ajbi-Xc0IRmajlvy0iFAd3CkecXLspjo8xJkxiF-uojms9fG73D3V8s5lHt8dOqg4e4J1aT0?purpose=inline)

**xDiT**

建议引用其 Sequence Parallel、PipeFusion、CFG Parallel 的原始结构图，用来说明 DiT 如何通过不同的模型切分方式产生不同通信模式。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



[xDiT 原论文](https://arxiv.org/abs/2411.01738?utm_source=chatgpt.com)

[xDiT 官方项目](https://github.com/xdit-project/xDiT?utm_source=chatgpt.com)

这个案例比简单地把 Transformer 的 TP、DP、PP 再讲一遍更有价值。

### **4.3 语音、世界模型、VLA 与 Agent**

建议将这些场景合并讲解，不需要分别展开四个大篇幅的三级目录。

重点突出三类通信：

- **流式通信**：语音与实时视频模型需要持续交换增量特征和缓存状态。
- **跨模块通信**：世界模型、VLA 的感知、状态预测、规划和动作模块在分离部署时，需要交换 Latent、Embedding 和动作序列。
- **任务级通信**：Agent 的模型调用、检索、工具调用及跨实例状态传输。

这里要特别区分两种网络负载：

1. GPU/NPU 之间的模型内部 Tensor 通信。
2. 不同模型服务、工具及应用之间的业务通信。

Agent 的 MCP、A2A 或 RPC 调用不等同于 GPU 集合通信，其通信协议细节也不应在 6.1 展开。这里建立通信负载分类即可。

## **5. 通信模式与性能建模**

这一节承接前面的所有模型结构，将它们抽象为统一的通信模型。

### **5.1 集合通信的逻辑数据流**

这里只需要解释各种通信原语的输入输出关系，不需要深入 Ring、Tree、Hierarchical AllReduce 等算法。

通信原语的定性示意：AllReduce 归约并复制结果，AllGather 收集分片，ReduceScatter 归约并切分结果，All-to-All 交换数据分片，P2P 在指定设备间传输数据。正式配图应完整展示各 Rank 的输入和输出缓冲区布局。

建议以 [NVIDIA NCCL Collective Operations 官方文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html?utm_source=chatgpt.com) 的原始缓冲区示意图替换上述简图。

此外，应当统一三个容易混淆的概念：

- 逻辑张量大小。
- 端点实际发送与接收的字节数。
- 物理网络链路上的传输字节数。

例如 AllReduce 的逻辑消息大小为 \\(S\\)，在理想 Ring AllReduce 中，单 Rank 的发送量为：

\\[ V\_{\mathrm{send}} = 2\frac{p-1}{p}S \\]

这里是特定实现的通信量，不是所有 AllReduce 算法在真实网络上的链路流量。

[NCCL Tests 性能指标文档](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md?utm_source=chatgpt.com) 提供了不同集合通信操作对应的 algbw 和 busbw 换算方式，可以作为统一口径的依据。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



### **5.2 通信时延与计算重叠**

承接 0.4 大模型性能建模，使用统一的 α-β 模型：

\\[ T\_{\mathrm{comm}} \approx r\alpha+\frac{V\_{\mathrm{crit}}}{B\_{\mathrm{eff}}} \\]

其中：

- \\(r\\)：关键路径上的串行通信阶段数。
- \\(\alpha\\)：相应通信阶段的启动时延。
- \\(V\_{\mathrm{crit}}\\)：瓶颈通信资源上需要传输的数据量。
- \\(B\_{\mathrm{eff}}\\)：实测或假设的有效通信带宽。

再加入计算通信重叠。

\\[ T\_{\mathrm{step}} = T\_{\mathrm{compute}}+ T\_{\mathrm{comm}}- T\_{\mathrm{overlap}} \\]

该公式用来帮助理解简单的串行与并行执行场景。对于实际模型的多个并行通信组，应通过计算图依赖关系确定真正的关键路径。

### **通信时延与带宽瓶颈**

消息大小

**64 KiB**

有效带宽

25 GB/s

100 GB/s

400 GB/s

启动时延

**5 μs**

单阶段简化通信耗时

# **5.66 μs**

启动时延

**88.4%**

数据传输

**11.6%**

示例使用假设的带宽和时延参数，不代表任何真实互联硬件的实测性能，不包含拥塞及串行通信阶段的额外开销。

这一小节读者应当理解：

- 对小消息，仅提高带宽未必能够明显改善通信耗时。
- 对大消息，带宽提升能够直接降低传输耗时。
- 相同的通信耗时，如果能被计算覆盖，可能不会成为模型的关键路径瓶颈。

### **5.3 流量矩阵与二分带宽**

保留你 reference 中的 Bisection Bandwidth 内容，但不应该从 Fat-Tree 网络基本原理开始写，而是从 MoE 的动态 Router 流量开始推导。

定义跨越某个网络划分的单向数据量：

\\[ V\_{A\rightarrow B} = \sum\_{i\in A} \sum\_{j\in B} M\_{ij} \\]

相应的通信时间受到该划分可用链路带宽的约束：

\\[ T\_{\mathrm{comm}} \geq \frac{V\_{A\rightarrow B}} {B\_{A\rightarrow B}} \\]

反向流量也需要按相同口径考虑。这样就能够自然引出为什么网络需要较高的二分带宽、良好的路径多样性和流量均衡能力。

网络拓扑设计与路由算法，应留到第六章后面的相关章节深入讲解。

## **6. 通信负载与 AI 互联网络**

这是 6.1 的收尾部分，也是连接后续章节的关键。

### **6.1 从模型并行到网络互联层级**

逻辑互联层级示意。Scale-Up 域可以延伸至机架级或多机框超节点，并不固定局限于单服务器。

需要结合前面的模型负载解释：

- **Scale-Up**：重点服务高频、紧耦合的模型内部通信，如 TP、EP、CP 等。
- **Scale-Out**：支持更大规模的分布式训练、推理、梯度同步及跨域专家通信。
- **Scale-Across**：连接不同集群或数据中心，重点讨论较粗粒度的模型状态、任务和业务数据传输，以及跨域部署的约束。

但不能机械地建立 TP 对应 Scale-Up、DP 对应 Scale-Out 的固定关系。不同系统会根据并行规模和实际网络能力重新选择映射方式。

### **6.2 AI 集群网络平面**

建议保留初稿中的六类流量，但需要纠正一个概念：

**逻辑流量分类不等于物理网络平面分类。**

参数流量往往与计算通信共享高性能互联网络，而控制流量、管理流量与存储流量也可能在部分系统中共用物理网络。

[Network Fabrics — NVIDIA DGX SuperPOD: Next Generation Scalable Infrastructure for AI Leadership Reference Architecture Featuring NVDIA DGX B200](https://images.openai.com/static-rsc-4/HGzuOWPDvRCw8aD63Mfpe2sreFutIjZ2pMZIPNlM13Y-FhEQqrqjwT2FUsz4O12uYeuPqQfeDVYZZZcGyEc00l40EAhMvLiB9GuRA9kCGPWwGW5WKMJz3fgIB8J3RmNjQDGMoKMdHemknisPnxTF024yAY09DdcH7ETC4ayAG5Y?purpose=inline)

**AI 集群真实网络架构**

建议结合 NVIDIA 官方 SuperPOD 参考架构，说明计算网络、存储网络、带内管理网络、带外管理网络之间的关系。

[官方网络架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html?utm_source=chatgpt.com)

[Key Components of the DGX SuperPOD — NVIDIA DGX SuperPOD: Next Generation Scalable Infrastructure for AI Leadership Reference Architecture Featuring NVDIA DGX GB200](https://images.openai.com/static-rsc-4/iQXeUtMg3d5mYR6uuK3MrDRX24tsA81rhF_nZ6ukXldItcxv33BHfvxPM7kM7CBg3xoHGhYjVY35HteKHJs7ssIHdnXoMb1-Bso81iTg9kQq8COWshYqS0a1r2YmpS85Xx7jiouGxX0ttdoGBA2newKfhslaoXc8eecCLVAMvTs?purpose=inline)

**从逻辑拓扑到物理部署**

引用 GB200 SuperPOD 的实际机柜布局，将通信域与机架、计算集群联系起来。

[GB200 SuperPOD Reference Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-architecture.html?utm_source=chatgpt.com)

NVIDIA H100 SuperPOD 参考架构明确描述了计算、存储、带内管理和带外管理四类网络。它适合作为具体架构案例，而不是所有 AI 集群必须遵循的统一网络划分。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

docs.nvidia.com



至于 NVLink、SUE、UB、OISA、UALink、InfiniBand、RoCE 等技术，只需在这里建立后续阅读入口，不需要逐个介绍技术规格。

# **五、仿真与可视化实验设计（重点）**

我比较认同你对仿真部分的要求。前面几章的部分实验容易变成固定数学公式下的参数扫点，最后只输出几张折线图。这样的实验能够验证公式，却不一定能帮助读者理解系统结构。

6.1 建议改变实验设计方法：

**模型结构可视化 → 张量切分可视化 → 通信路径可视化 → 性能结果可视化。**

整篇只做两个完整的仿真实验，但每个实验能够切换不同的场景。

## **实验一：Dense 与 MoE 分布式通信结构仿真**

融入第 2 节和第 5 节。

### **实验目标**

基于 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，解释模型结构、并行策略、专家路由及设备部署如何共同决定通信负载。

### **可视化设计示例**

## **模型并行通信结构模拟器**

Dense / TPMoE / EP

并行设备数

2

4

8

专家负载

均匀

热点专家

Token 路由

无域偏好

域内优先

分布式模型结构与逻辑通信路径

#### **Expert Token 路由流量矩阵**

跨域逻辑流量占比

# **50.0%**

接收峰均比

# **1.00×**

简化原理演示：MoE 模式采用每个源设备 64 个等效 Token 副本，允许连续期望值；Dense 模式仅展示规则逻辑需求，不代表具体 AllReduce 算法链路流量。正式实验应替换为全书模型参数及离散 Token 路由。

上面这种可视化形式，就是我建议在 LLMSys 中采用的实验风格。

当读者修改并行度、专家负载和路由策略时，不仅仅是通信统计数据发生变化，还应该看到：

- 模型被分配到哪些 GPU。
- Token 发送到哪些专家。
- 哪些设备产生热点。
- 哪些通信穿过超节点边界。
- 流量矩阵的局部性如何变化。

### **正式仿真实验的输入变量**

- LLMSys-50B Dense、LLMSys-500B-A40 MoE 统一模型配置。
- TP、DP、PP、EP、CP 并行度及 Rank Placement。
- Batch Size、Sequence Length、Top-K。
- BF16、FP8 等通信数据精度。
- 均匀路由、热点路由、拓扑感知路由。
- Scale-Up 域规模与跨域链路带宽。

### **最终输出**

建议复用同一份仿真代码，生成四类图：

**模型切分图**

模型层、张量、专家及 Rank 分配

**通信流量热力图**

Rank-to-Rank 数据量、专家热点

**通信路径流向图**

域内、跨域链路与传输比例

**计算通信时间轴**

通信等待、重叠与关键路径

不需要针对 DP、TP、EP 等分别建立五六套独立实验。

## **实验二：生成模型结构与推理通信负载仿真**

融入第 3 节和第 4 节。

实验对比三个执行场景：

**自回归模型**

Prefill 与 Decode

**分离式 MoE**

A/F 与跨域专家

**视频 DiT**

时空 Patch 与迭代通信

### **场景 A：LLMSys-50B Dense 自回归推理**

动态调整：

- Batch Size。
- Input Sequence Length。
- TP 并行度。
- P/D 是否分离。
- KV Cache 数据精度。

可视化内容：

- Prefill 中批量 Token 的计算。
- Decode 中 Token 的逐步生成。
- KV Cache 的不断增长。
- P/D 分离时跨节点 KV Cache 的迁移过程。

### **场景 B：LLMSys-500B-A40 MoE 推理**

动态调整：

- EP Group Size。
- Expert 拓扑放置。
- A/F 是否分离。
- 激活数据格式。

可视化内容：

- 某一批 Token 经过 Attention、Router、Expert 和 Combine 的完整路径。
- 多个 Transformer Layer 重复产生通信的时序。
- A/F 分离前后的设备部署图。
- 不同链路上的通信占比。

### **场景 C：视频 DiT 推理**

动态调整：

- 视频帧数。
- 视频分辨率。
- Latent/Patch 压缩比例。
- Denoising Step 数。
- 全局或局部 Attention。
- 时空并行切分方式。

例如，读者可以直接观察视频帧数增加后，Latent 序列和设备分块如何变化。

## **视频 DiT 时空结构仿真示例**

视频帧数

**16 帧**

视频空间分辨率

256²

512²

1024²

去噪步数

**20**

全局 Attention假设局部交换

时空 Latent Token

# **1,024**

假设的单层累计交换量

# **45.0 MiB**

教学仿真假设：时间压缩率 4，空间综合压缩率 32，Hidden Size 1536，BF16，四设备。全局与局部交换比例分别假设为 75% 和 25%，用于展示趋势，不是特定 DiT 架构的通信公式或实测数据。

正式实验中不应该直接使用上述假设的交换比例，而应该从实际 Attention Block 依赖关系计算跨设备通信量。例如先生成 Attention Mask，再根据 Token 到 Rank 的映射推导设备之间必要的数据交换。

这样读者才能真正看到：

> 模型的 Attention 结构发生变化，不仅改变计算量，还改变了不同芯片之间的数据依赖和网络流量。

# **六、第三方原图与自绘图安排**

全篇不建议密集放置大量自己绘制的抽象流程图。可以规划 12 张核心图，保证每张图都承担一个不同的技术解释任务。

| 图号     | 图片主题                   | 建议来源            |
| ------ | ---------------------- | --------------- |
| 6.1-1  | 模型结构到互联网络技术主线          | 自绘              |
| 6.1-2  | 单芯片计算与分布式矩阵计算          | 自绘              |
| 6.1-3  | Transformer TP 前向、反向通信 | Megatron-LM     |
| 6.1-4  | TP 与 CP 结合的通信通路        | Megatron Core   |
| 6.1-5  | MoE Dispatch 与 Combine | DeepEP + 自绘参考模型 |
| 6.1-6  | RL 训练、Rollout 与权重同步    | HybridFlow      |
| 6.1-7  | P/D 分离架构               | DistServe       |
| 6.1-8  | A/F 分离架构               | MegaScale-Infer |
| 6.1-9  | DiT 的多维并行结构            | xDiT            |
| 6.1-10 | 集合通信缓冲区布局              | NCCL 官方文档       |
| 6.1-11 | 模型通信到网络层级的映射           | 自绘              |
| 6.1-12 | AI 集群网络平面及物理部署         | SuperPOD 官方架构   |

实验生成的流量矩阵、计算通信时间轴和性能曲线不计入这 12 张核心原理图。

第三方图优先使用原始论文及官方网站，并且采用“如图所示 → 分析数据通路 → 推导通信量 → 解释系统约束”的组织方式，而不是单独展示图片。

# **七、与全书其他章节的技术边界**

需要明确 6.1 哪些内容应该深入，哪些内容不应该继续扩展。

| 相关章节        | 6.1 的内容边界                |
| ----------- | ------------------------ |
| 0.4 性能建模    | 复用 α-β 模型，不重复推导基础模型      |
| 第一章 模型架构    | 分析结构变化引起的通信，不重新介绍算法      |
| 第二章 后训练     | 分析训练与 Rollout 之间的数据及参数通信 |
| 第四章 Agent   | 分析任务级通信，不深入 MCP/A2A 协议   |
| 5.1 大模型芯片负载 | 从芯片内部计算和访存延伸到跨芯片通信       |
| 5.5 GPU 宏架构 | 复用超节点概念，不重复介绍 GPU 产品     |
| 6.2～6.11    | 深入实现通信需求的网络硬件与互联技术       |
| 第十章 集合通信    | 深入算法、通信库、Kernel 与通信优化    |

这里特别强调，**6.1 是网络端的 Workload Characterization（负载特征分析），不是分布式并行训练教程，也不是集合通信教程。**

文章中出现各种并行策略，是为了推导通信负载，而不是介绍并行算法本身。

# **八、可直接交给 Codex 的写作要求**

下面这部分可以直接作为 Codex 的修改与写作 Prompt。

**LLMSys 6.1 章节写作 Prompt**

&#x20;复制 Prompt

请重新规划并撰写 LLMSys 6.1《大模型通信负载》，以模型计算图、分布式切分、通信数据流和互联网络约束为技术主线。

**核心要求：**

1. 采用上述六个二级标题重构目录。
2. 使用 50B Dense 和 500B-A40 MoE 全书统一参考模型，贯穿训练与推理。
3. 将多模态、Diffusion、视频、语音、世界模型与 Agent 融入通信原理，而不是简单列举技术名称。
4. 优先引用原论文、原项目和官方硬件架构图。
5. 模型结构图、通信路径图以及数学推导必须一一对应。
6. 仅保留两个综合仿真实验，并将其融入正文对应小节。
7. 仿真必须包含模型结构、张量排布、数据流动、设备拓扑、动态路由及通信计算时序的可视化。
8. 统一逻辑数据量、实际通信量、通信频率、有效带宽和物理链路流量的统计口径。
9. 不深入后续章节的互联协议或第十章的集合通信算法。
10. 先修改 reference，确认 PLAN/READY 后再进行正文撰写。

# **九、最终建议**

如果按照内容的重要程度分配篇幅，我建议如下：

模型计算图与通信基础

10%

训练通信负载

25%

推理通信负载

25%

多模态与生成模型

20%

通信性能建模

12%

互联层级与网络平面

8%

最终，我希望 6.1 写完后，读者能够回答六个问题：

1. 为什么同一个模型分布到多颗芯片之后会产生通信？
2. 为什么 Dense 与 MoE 的通信模式明显不同？
3. 为什么训练、Prefill、Decode 对网络带宽和时延的要求不同？
4. 为什么视频生成、多模态与长上下文会改变通信负载？
5. 为什么 P/D 分离和 A/F 分离会对 AI 互联提出新的要求？
6. 为什么需要 Scale-Up、Scale-Out、Scale-Across 等不同层级的互联网络？

如果这六个问题能够通过模型结构图、真实工程案例、数学公式和可视化实验讲清楚，那么 6.1 就完成了它在全书中的任务。

本次规划以你上传的 `reference.md` 为依据。GitHub 仓库当前版本未能成功在线读取；具体参考模型维度需要在 Codex 写作时从全书统一配置中获取。上述交互式实验是我设计的教学原型，并非硬件实测结果；第三方图片预览也应在正式写作时按照所附原论文和官方文档核对、替换为对应原图。