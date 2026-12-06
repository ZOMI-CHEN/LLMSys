<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.4 大模型计算范式

## 章节规划 V3.0

### 章节定位与核心技术主线

这一节需要解决一个贯穿《LLMSys》全书的问题：

**同样是一套大模型参数，为什么在预训练、推理生成、强化学习和 Agent 任务执行过程中，会产生截然不同的计算过程、数据流、资源需求和系统架构？**

建议建立三条相互关联的技术主线。

| 技术主线   | 核心内容                                                  |
| ------ | ----------------------------------------------------- |
| 计算抽象层级 | Tensor → Model Execution → Model Orchestration → Task |
| 计算动态性  | 规则计算、条件计算、迭代计算、自适应计算、环境驱动计算                           |
| 计算执行过程 | 训练计算、生成与推理计算、训练推理融合、任务计算                              |

#### 从张量计算到任务计算

图 1：大模型系统的计算抽象层级。上层不断组合、调用和编排下层计算能力。

![大模型系统的计算抽象层级。上层不断组合、调用和编排下层计算能力](images/ScreenShot_2026-12-06_152953_390@2x.png)

这里不再使用严格的 Tensor → Model → Token → Task 单线关系，因为 Token 是信息表示与计算粒度，而 Model 是计算主体，两者并不属于同一个抽象维度。

#### 从规则计算到环境驱动计算

图 2：大模型计算动态性的扩展。这些计算形式并非严格的历史替代关系，而是可以相互组合和嵌套。

![大模型计算动态性的扩展。这些计算形式并非严格的历史替代关系，而是可以相互组合和嵌套](images/ScreenShot_2026-12-06_153025_521@2x.png)

这张图应该作为开篇的重要技术主线。

例如，一个 MoE Reasoning Agent 同时包含规则张量计算、条件专家计算、自回归迭代计算、自适应推理计算和环境驱动任务计算。

**大模型系统的复杂性，正是来自不同层级、不同类型计算的组合与嵌套。**

### 完整正文结构

建议保持五个核心小节，不再增加一级标题，但将第一版的细节融入各小节内部。

| 正文结构           | 核心问题 |
| -------------- | ------------------- |
| 01 大模型计算抽象与数据流 | 大模型究竟在计算什么 |
| 02 大模型训练计算     | 模型能力如何通过计算获得 |
| 03 大模型生成与推理计算  | 不同模型如何生成、预测和分配推理计算 |
| 04 训练与推理融合计算   | 模型生成如何参与模型自身的学习 |
| 05 任务计算与基础设施   | 模型能力如何通过系统编排转化为任务结果 |

整个章节以技术原理为主线，以数学表达建立认知，以具体计算过程展开细节，以案例和仿真辅助理解，最后再引出系统基础设施。

### 大模型计算抽象与数据流

#### 大模型的统一计算抽象

这一部分首先不要从 Transformer 开始，而是建立一个能够同时适用于 LLM、多模态模型、Diffusion、世界模型的计算表达。

\\[ (y_t,s\_{t+1})=F\_{\theta}(x_t,s_t) \\]

其中：

| 符号             | 含义     | 具体实例                               |
| -------------- | ------ | ---------------------------------- |
| \\(x_t\\)      | 当前输入   | Text、Image、Video、Audio、Observation |
| \\(\theta\\)   | 模型参数   | Dense Weight、MoE Expert            |
| \\(s_t\\)      | 当前计算状态 | KV Cache、Latent、Recurrent State    |
| \\(y_t\\)      | 当前计算输出 | Token、Feature、Action、Prediction    |
| \\(s\_{t+1}\\) | 更新后的状态 | 新 KV、新 Latent、新环境状态                |

需要强调，模型计算不仅是从输入到输出的映射，在很多情况下还涉及状态的读取、维护和更新。

图 3：统一模型计算抽象。模型内部的中间激活与跨计算步骤维护的状态需要明确区分。

![统一模型计算抽象。模型内部的中间激活与跨计算步骤维护的状态需要明确区分](images/ScreenShot_2026-12-06_153043_272@2x.png)

进一步，将一个完整的计算过程抽象为四个核心要素：

\\[ \mathcal E=(\mathcal G,\mathcal S,\mathcal L,\mathcal C) \\]

| 核心要素         | 定义              | 典型技术                          |
| ------------ | --------------- | ----------------------------- |
| Graph：计算图    | 执行什么计算，计算之间如何依赖 | Dense、MoE、Pipeline            |
| State：计算状态   | 计算需要保存和更新哪些数据   | KV Cache、Latent、Gradient      |
| Loop：计算循环    | 计算如何迭代和推进       | Training Step、Decode Step     |
| Control：计算控制 | 如何决定计算路径、次数和终止  | Router、EOS、Reward、Environment |

这里的四元组是建议为 LLMSys 建立的教学抽象，并非现有行业标准。

#### 不同模型的计算粒度

这一部分应该将 Token 的概念进一步扩展，避免全书的计算认知只停留在文本 Token 上。

| 模型类型                  | 输入表示                     | 典型计算粒度                 | 输出表示                 |
| --------------------- | ------------------------ | ---------------------- | -------------------- |
| LLM                   | Text Token               | Token、Tensor           | Text Token           |
| VLM                   | Text、Visual Token        | Token、Patch            | Text、Feature         |
| Diffusion Transformer | Latent Patch             | Latent Tensor、Step     | Image / Video Latent |
| 音频生成模型                | Audio Token、Latent       | Frame、Chunk、Token      | Audio                |
| 世界模型                  | Observation、Action       | State、Trajectory       | Future State         |
| Agent                 | Goal、Context、Observation | Model Call、Action、Task | Task Result          |

Token、Latent、State 与 Task 不是同义概念。它们反映了不同层次的信息表示和计算组织方式。

#### Dense 与 MoE：规则计算与条件计算

使用全书的两个参考模型：

- LLMSys-50B Dense。
- LLMSys-500B-A40 MoE。

这里只介绍两者计算路径的差异，不展开 Router 和专家网络的数学原理。

Dense FFN 可以抽象为：

\\[ y=F\_\theta(x) \\]

MoE 则可以抽象为：

\\[ y=\sum\_{i\in\operatorname{TopK}(R(x))} p_i(x)E_i(x) \\]

其中，Router 决定哪些专家参与当前 Token 的计算。

#### 规则计算与条件计算对比

切换输入 Token

Token AToken BToken C

图 4：简化的专家路由仿真。专家数量和路由结果为教学示例，不是 LLMSys-500B-A40 的实际配置。

![简化的专家路由仿真。专家数量和路由结果为教学示例，不是 LLMSys-500B-A40 的实际配置](images/ScreenShot_2026-12-06_153103_518@2x.png)

由此引出一个系统层面的重要结论：

即使模型的网络结构没有发生变化，实际参与计算的参数、数据访问路径、设备之间的通信量，也可能随着输入发生变化。

#### 模型数据与计算状态的生命周期

这一部分保留第一版的完整数据生命周期表，并进一步增加数据访问方式。

| 数据类型             | 生命周期            | 访问方式       | 系统需求       |
| ---------------- | --------------- | ---------- | ---------- |
| Weight           | 跨计算步骤           | 重复读取、训练时更新 | 参数存储、分布式加载 |
| Activation       | 单次计算或前反向过程      | 写入、读取、释放   | 临时存储、重计算   |
| Gradient         | Backward 至参数更新  | 生成、累积、同步   | 梯度通信       |
| Optimizer State  | 跨训练迭代           | 读取、更新      | 大容量训练存储    |
| KV Cache         | 跨自回归步骤          | 追加、读取、可能淘汰 | 缓存管理       |
| Recurrent State  | 跨序列步骤           | 递归更新       | 状态复用       |
| Diffusion Latent | 跨去噪步骤           | 迭代读取与更新    | 张量计算、显存管理  |
| Trajectory       | 跨 Rollout 与学习步骤 | 生成、筛选、消费   | 轨迹缓冲区      |
| Task State       | 跨模型调用与任务步骤      | 更新、持久化、恢复  | 任务状态管理     |

#### 数据生命周期交互仿真

训练自回归DiffusionAgent

图 5：计算数据的逻辑生命周期。未考虑显存卸载、缓存淘汰、梯度累积等特殊策略；色块不代表实际容量。

![计算数据的逻辑生命周期。未考虑显存卸载、缓存淘汰、梯度累积等特殊策略；色块不代表实际容量](images/ScreenShot_2026-12-06_153132_502@2x.png)

**本小节需要建立的系统认知：** 不同计算状态的生命周期和访问模式，决定了后续存储系统、编译器、Runtime 和调度器需要管理什么。

### 大模型训练计算

#### Forward、Backward 与 Parameter Update

训练的核心目标是通过数据和反馈信号更新模型参数。

建议使用一次完整的 Training Step 介绍训练过程，而不是直接介绍分布式训练框架。

\\[ \hat y=F\_{\theta_t}(x) \\]

\\[ \mathcal L=\ell(\hat y,y) \\]

\\[ g_t=\nabla\_{\theta_t}\mathcal L \\]

\\[ \theta\_{t+1}=\operatorname{Optimizer}(\theta_t,g_t) \\]

图 6：训练计算流程。模型参数持续更新，Forward 激活被保存或重计算以支持 Backward。

![训练计算流程。模型参数持续更新，Forward 激活被保存或重计算以支持 Backward](images/ScreenShot_2026-12-06_153155_250@2x.png)

围绕这个过程，分析每个阶段执行的计算与产生的数据。

| 计算阶段            | 主要计算                 | 产生的数据      | 系统特征      |
| --------------- | -------------------- | ---------- | --------- |
| Forward         | MatMul、Attention、FFN | Activation | 大规模并行计算   |
| Loss            | 损失计算、归约              | Loss       | 学习目标计算    |
| Backward        | 梯度传播                 | Gradient   | 激活读取与梯度计算 |
| Synchronization | AllReduce 等集合通信      | 聚合梯度       | 计算通信耦合    |
| Optimizer       | 参数与状态更新              | 新 Weight   | 状态访存      |

#### Dense 与 MoE 的训练计算差异

![50B Dense 与 500B-A40 MoE 的规则与条件参数访问](images/ScreenShot_2026-12-06_153208_920@2x.png)

建议保留第一版的参考模型对比，而且适当加入基础定量分析。

**LLMSys-50B Dense**

**50B**

总参数 / 名义激活参数

主要计算路径一致，负载相对规则。

**LLMSys-500B-A40 MoE**

**500B / 40B**

总参数 / 名义激活参数

专家路由决定激活计算与通信路径。

| 比较维度    | 50B Dense | 500B-A40 MoE |
| ------- | --------- | ------------ |
| 总参数     | 50B       | 500B         |
| 名义激活参数  | 50B       | 40B          |
| 参数规模比   | 1×        | 10×          |
| 名义激活参数比 | 1×        | 0.8×         |
| 计算路径    | 规则        | 输入相关         |
| 负载分布    | 相对均匀      | 专家负载动态变化     |
| 通信      | 依赖并行策略    | 还可能包含专家分发与聚合 |
| 训练挑战    | 算力、显存、通信  | 专家容量、负载均衡、通信 |

使用简化的参数相关矩阵计算估算：

\\[ C\_{\mathrm{forward}}\approx 2P\_{\mathrm{active}} \\]

则两类参考模型的单 Token 参数相关 Forward 计算量约为：

\\[ C\_{\mathrm{Dense}}\approx100\ \mathrm{GFLOPs} \\]

\\[ C\_{\mathrm{MoE}}\approx80\ \mathrm{GFLOPs} \\]

这不是完整模型 FLOPs，暂不考虑 Attention 序列相关计算、Embedding 访问差异等因素。

这组数据放在本节是有价值的，因为它能够解释为什么一个总参数量大十倍的 MoE 模型，其单 Token 名义计算量却可能小于 Dense 模型。

完整计算与存储模型放在 1.5 和 1.6 中展开。

#### FP8 混合精度训练

面向 2028 年的参考模型，建议以 FP8 混合精度训练作为先进训练系统的典型技术路径，而不是继续以纯 FP32 或传统 FP16 训练作为主要案例。

但是必须区分计算精度与存储精度。

| 数据或计算             | 典型精度选择             |
| ----------------- | ------------------ |
| GEMM 输入           | FP8，或 BF16         |
| GEMM 累加           | 更高精度累加             |
| Master Weight     | FP32 或其他高精度表示      |
| Activation        | FP8、BF16，依算子而定     |
| Gradient          | BF16、FP32 或低精度通信表示 |
| Optimizer State   | FP32、BF16 或压缩表示    |
| Softmax、Reduction | 按数值稳定性要求采用适当精度     |

图 7：FP8 混合精度训练的概念数据流。具体数据格式、缩放方式与累加精度依硬件和训练框架而定。

![FP8 混合精度训练的概念数据流。具体数据格式、缩放方式与累加精度依硬件和训练框架而定](images/ScreenShot_2026-12-06_153226_055@2x.png)

这里重点不是低精度数值格式本身，而是说明**同一训练计算图中的不同数据，可以采用不同的精度和存储策略。**

FP4、MXFP8、MXFP4 等更低精度或微缩放技术可以作为技术演进方向融入，但不宜将尚未普遍采用的训练方案直接设定为行业默认。

#### 分布式计算与 Training Infra

当单个计算设备无法同时满足参数存储、计算和激活存储需求时，需要将训练任务分解到多个设备。

| 并行方式        | 划分对象        | 主要系统需求                   |
| ----------- | ----------- | ------------------------ |
| DP          | 数据 Batch    | 梯度同步                     |
| TP          | 层内张量        | 高频集合通信                   |
| PP          | 网络层与阶段      | 流水线调度                    |
| EP          | 专家参数与计算     | Token Dispatch / Combine |
| CP          | 上下文序列       | 跨序列数据交换                  |
| FSDP / ZeRO | 参数、梯度、优化器状态 | 分片与动态聚合                  |

这些技术只需要介绍其计算划分对象和产生的系统需求，不在第一章推导通信公式。

最终从训练计算推导出 Training Infra 的主要能力：计算图执行、自动微分、混合精度、分布式通信、内存管理、Checkpoint 与故障恢复。

### 大模型生成与推理计算

这是本节内容最丰富的部分。

建议建立两个相互独立的技术维度：

**生成机制决定模型如何产生结果，推理计算组织决定模型为了产生结果执行多少计算。**

#### 自回归生成：Prefill 与 Decode

保留第一版的 Prefill、Decode、KV Cache 技术细节。

自回归模型的生成概率可以表示为：

\\[ p\_\theta(y\_{1:T}\mid x) =\prod\_{t=1}^{T}p\_\theta(y_t\mid x,y\_{\<t}) \\]

这一计算依赖关系决定了标准自回归生成无法一次性并行获得全部未来 Token。

图 8：标准自回归 Transformer 的 Prefill 与 Decode。使用完整历史 KV Cache 时，缓存随生成过程增长。

![标准自回归 Transformer 的 Prefill 与 Decode。使用完整历史 KV Cache 时，缓存随生成过程增长](images/ScreenShot_2026-12-06_153244_258@2x.png)

这里建议给出实际张量形状。例如：

\\[ X\_{\mathrm{prefill}}\in\mathbb R^{B\times L\times d} \\]

\\[ X\_{\mathrm{decode}}\in\mathbb R^{B\times1\times d} \\]

标准 GQA 中，单层 KV Cache 的逻辑形状可以表示为：

\\[ K,V\in\mathbb R^{B\times L\times H\_{kv}\times d_h} \\]

通过这些形状说明 Prefill 与 Decode 为什么会产生不同的计算与数据访问模式。

| 特征       | Prefill     | Decode           |
| -------- | ----------- | ---------------- |
| 输入粒度     | 多个上下文 Token | 通常每序列一个新 Token   |
| 序列并行性    | 较高          | 存在生成依赖           |
| 权重复用     | 通常较高        | 与 Batch 规模相关     |
| KV Cache | 初始构建或扩展     | 持续读取和更新          |
| 典型瓶颈     | 较大计算负载      | 小 Batch 时容易受访存限制 |

这里不能绝对化地认为 Prefill 一定是 Compute-bound、Decode 一定是 Memory-bound，实际结果还受 Batch、上下文长度、硬件和模型架构影响。

#### 递归状态计算与混合架构

不能将所有自回归生成模型都等同于 KV Cache 模型。

对于 Linear Attention、SSM、Gated DeltaNet 等架构，可以通过递归状态表示：

\\[ s_t=U\_\theta(s\_{t-1},x_t) \\]

\\[ y_t=V\_\theta(s_t,x_t) \\]

其计算状态不一定需要随着历史序列长度线性增长。

#### 序列状态规模变化

上下文长度

**4,096 Tokens**

图 9：两种状态增长规律示意。色块仅表达增长趋势，不表示 KV Cache 和递归状态的实际字节比例。

自然引出 Hybrid Attention Architecture：不同层采用不同状态机制，同一个模型可能同时维护 KV Cache 和 Recurrent State。

详细原理放到第二章 Attention 与 Linear Attention 相关小节。

#### Diffusion 与 Flow Matching：迭代生成计算

对于图像、视频、音频等生成模型，不能简单复用 LLM 的 Prefill/Decode 计算描述。

以一个简化的确定性迭代采样过程表示：

\\[ z\_{k+1}=\Phi\_\theta(z_k,c,t_k,\Delta t_k) \\]

其中 \\(z_k\\) 是当前 Latent，\\(c\\) 是条件输入，\\(\Phi\_\theta\\) 包含模型预测与采样器的状态更新。实际扩散采样还可能包含随机项。

其核心区别是，每次模型计算可以对整块 Latent Tensor 进行预测与更新，而不是每次只生成一个离散 Token。

图 10：典型 Latent Diffusion 生成计算。Latent 图案为状态更新示意，并非实际模型生成结果。

![典型 Latent Diffusion 生成计算。Latent 图案为状态更新示意，并非实际模型生成结果](images/ScreenShot_2026-12-06_153309_170@2x.png)

建议结合视频生成进一步说明 Latent 维度。

\\[ z_k\in\mathbb R^{B\times T'\times H'\times W'\times C} \\]

这里 \\(T'\\)、\\(H'\\)、\\(W'\\) 是压缩后的时空维度。

因此视频生成负载通常与视频长度、空间分辨率、Latent 压缩率、采样步数、模型架构密切相关。

本节应覆盖 Diffusion、Flow Matching、多步生成、少步生成，以及分块或自回归结合扩散的混合视频生成机制，但不深入求解器和训练目标。

#### 世界模型：状态预测与环境演进

世界模型与普通内容生成模型的重要区别，在于它通常强调环境状态及其随时间或动作发生的变化。

一个典型的动作条件世界模型可以表示为：

\\[ s_t=\operatorname{Encoder}(o_t) \\]

\\[ \hat s\_{t+1}=F\_\theta(s_t,a_t) \\]

图 11：动作条件世界模型的状态转移计算。世界模型也可以基于自回归、Diffusion 或其他预测机制实现。

重点分析：

- 环境观测与动作如何参与计算。
- 未来状态如何连续预测。
- 多步预测如何产生时序依赖。
- 实时闭环控制如何对计算延迟形成约束。

不要在这一节争论世界模型的定义，也不要展开 JEPA、VLA 和具身智能的具体算法，这些留给 2.10 和 2.11。

#### 多模态模型：多阶段组合计算

结合 1.6 中计划建立的多模态参考模型，将 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 作为语言与语义理解 Backbone，组合视觉、音频和生成模块。

图 12：多模态、多阶段计算的假想参考架构。具体连接方式与模型参数配置由 1.6 统一定义。

![多模态、多阶段计算的假想参考架构。具体连接方式与模型参数配置由 1.6 统一定义](images/ScreenShot_2026-12-06_153332_229@2x.png)

这一部分非常适合引入实际的工程案例：vLLM-Omni。

当前 vLLM-Omni 架构已经在传统自回归 Runtime 的基础上扩展多阶段执行能力，将自回归组件、Diffusion 组件、跨阶段传输与多模态输出组织到统一服务架构中。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

vLLM-Omni+2

对应的系统问题是：

| 计算阶段            | 负载特点             | 优化需求     |
| --------------- | ---------------- | -------- |
| Vision Encoder  | 多 Patch 并行计算     | 编码批处理    |
| LLM Backbone    | Prefill、Decode   | 缓存、动态调度  |
| DiT             | 多步 Latent 计算     | 采样步骤优化   |
| VAE Decoder     | 高维视觉张量计算         | 显存、算子优化  |
| Audio Generator | 音频 Token 或连续状态生成 | 流式输出、实时性 |

多模态推理基础设施不仅要管理 Token，还要管理不同计算阶段之间的数据依赖、执行速率和资源分配。

#### Test-Time Scaling 与自适应推理计算

这是第二版新增的内容，必须完整保留。

推理阶段的计算量不仅由模型结构决定，还受到推理长度、候选分支数、搜索深度、验证次数和终止策略影响。

\\[ \mathcal C\_{\mathrm{inference}} \approx \sum\_{i=1}^{N\_{\mathrm{calls}}}C_i \\]

在自适应推理中，模型调用次数及单次调用成本可能随任务变化。

图 13：直接生成、串行推理扩展与并行推理扩展。实际模型可能结合多种计算组织方式。

![直接生成、串行推理扩展与并行推理扩展。实际模型可能结合多种计算组织方式](images/ScreenShot_2026-12-06_153714_781@2x.png)

| 技术                   | 计算过程变化     | 系统影响    |
| -------------------- | ---------- | ------- |
| Reasoning Token      | 增加内部推理序列   | 生成长度不确定 |
| Sequential Scaling   | 增加串行推理步骤   | 延迟、状态增长 |
| Parallel Scaling     | 增加候选分支     | 并发、资源分配 |
| Verification         | 增加模型或工具验证  | 多阶段执行   |
| Adaptive Computation | 动态分配计算预算   | 动态调度    |
| Early Exit           | 动态结束计算     | 执行深度变化  |
| Recurrent Depth      | 重复执行部分模型结构 | 隐状态迭代   |

这里还可以顺带关联第二章的循环 Transformer、参数共享与自适应计算深度。

**模型的参数规模决定了部分基础计算成本，但无法独立决定一个任务最终消耗多少计算资源。**

#### 不同推理计算范式的统一对比

| 计算模式             | 计算粒度           | 核心状态              | 计算循环              | 终止条件    |
| ---------------- | -------------- | ----------------- | ----------------- | ------- |
| Autoregressive   | Token          | KV Cache          | Decode            | EOS、预算  |
| Recurrent        | State / Token  | Recurrent State   | State Update      | 序列或生成终止 |
| Diffusion / Flow | Latent Tensor  | Latent            | Sampling          | 采样完成    |
| World Model      | State / Action | World State       | Prediction        | 预测跨度    |
| Multi-stage      | Model Stage    | Intermediate Data | Pipeline          | 阶段完成    |
| Reasoning        | Token / Branch | Context、Candidate | Search / Revision | 预算或验证   |

这张表需要说明各类计算模式的组合关系，而不是把它们定义为互斥的模型分类。例如，一个世界模型完全可以采用自回归结合 Diffusion 的计算机制。

### 训练与推理融合计算

#### 从离线数据学习到在线反馈学习

传统监督训练使用预先准备好的训练样本：

\\[ \mathcal D\rightarrow\operatorname{Training} \\]

而强化学习和部分在线蒸馏过程，模型生成本身就参与训练数据的生产。

\\[ \mathcal D_t= \operatorname{Rollout}(\pi\_{\theta_t},\mathcal P) \\]

\\[ \mathcal R_t= \operatorname{Reward}(\mathcal D_t) \\]

\\[ \theta\_{t+1}= \operatorname{Update}(\theta_t,\mathcal D_t,\mathcal R_t) \\]

这里不需要展开 GRPO 或 PPO 的具体数学推导，而是让读者理解训练系统为何开始包含推理引擎、奖励系统与环境执行系统。

#### Rollout、Reward 与 Policy Update

图 14：训练推理融合计算的数据闭环与权重闭环。两个逻辑资源池可以独立部署，也可以共享硬件。

![训练推理融合计算的数据闭环与权重闭环。两个逻辑资源池可以独立部署，也可以共享硬件](images/ScreenShot_2026-12-06_153737_937@2x.png)

建议区分两个闭环。

| 闭环   | 传输内容                                    | 核心系统问题      |
| ---- | --------------------------------------- | ----------- |
| 数据闭环 | Token、Log Probability、Reward、Trajectory | 轨迹生产消费、数据版本 |
| 权重闭环 | Policy Weight、Weight Version            | 权重同步、策略一致性  |

在一个完整的 RL 计算系统中，还可能存在 Reward Model、Reference Model、Critic、Verifier 等计算组件，具体组成取决于学习算法。

| 计算组件            | 主要工作负载                  |
| --------------- | ----------------------- |
| Actor / Policy  | 自回归或其他生成计算              |
| Rollout Engine  | 大规模并发采样                 |
| Reward Model    | 前向评分计算                  |
| Verifier        | 规则、程序、模型或环境验证           |
| Reference Model | 参考策略概率计算，按算法需要          |
| Critic          | 价值估计，按算法需要              |
| Trainer         | Forward、Backward、Update |

这部分保留第一版的技术扎实度，同时明确并不是所有 RL 算法都需要上述全部模型。

#### 同步 RL 与异步 RL

同步执行的主要问题是 Rollout 过程的生成长度、工具调用和环境响应时间往往不一致，容易造成资源等待。

异步执行则允许轨迹生成与参数学习重叠，但引入策略版本滞后。

#### 同步与异步训练推理执行仿真

图 15：理想双阶段流水线模型。假设两组独立资源、固定阶段耗时、充足缓冲空间，不计权重同步、策略修正和通信开销，不是实际 RL Benchmark。

![理想双阶段流水线模型。假设两组独立资源、固定阶段耗时、充足缓冲空间，不计权重同步、策略修正和通信开销，不是实际 RL Benchmark](images/ScreenShot_2026-12-06_153759_027@2x.png)

进一步引入策略版本的概念：

\\[ \Delta v=v\_{\mathrm{trainer}}-v\_{\mathrm{rollout}} \\]

当 Rollout 所使用的模型权重与当前训练权重存在版本差异时，需要考虑轨迹有效性、Off-policy 偏差、版本控制以及训练稳定性。

NeMo RL 的 Async GRPO 已经支持轨迹生成与策略训练并发执行；其 Single-Controller 架构也提供了独立生成与训练循环、共享数据传输和权重版本协调机制。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NeMo-RL+2

这是非常适合本节的真实工程案例，因为它直接证明训练推理融合不仅是学习算法变化，更是系统计算组织方式的变化。

#### 训练推理融合的资源组织

建议介绍三种典型部署模式。

**资源共享**

同一资源池分时或混合使用。

**独立资源池**

资源隔离，支持阶段并发。

**异构资源池**

按计算特征匹配不同硬件。

![训练与生成共享、独占及异构资源池的对比](images/ScreenShot_2026-12-06_153818_414@2x.png)

最后引出在线蒸馏、Reasoning RL、Agentic RL、Environment Scaling 等技术带来的资源协同问题。

不需要在本节介绍具体的 RL Framework 实现和并行策略，而是讲清为什么会形成新的 RL Infra。

### 任务计算与基础设施

#### 从模型计算到任务计算

传统推理请求往往围绕一次模型生成展开，而 Agent 任务可能包含多次模型调用、工具执行、环境反馈以及任务状态维护。

可以统一表示为：

\\[ a_t=\pi\_\theta(o_t,m_t,g) \\]

\\[ o\_{t+1}=\operatorname{Environment}(a_t) \\]

\\[ m\_{t+1}=\operatorname{Update}(m_t,o\_{t+1},a_t) \\]

其中 \\(g\\) 表示任务目标，\\(m_t\\) 表示当前任务上下文与记忆。

Agent 计算具有动态分支、循环、反馈和不确定执行长度。它的完整运行轨迹可以展开为计算任务 DAG，但其控制流程本身可能包含循环。

#### 使用真实任务理解 Agent 计算

建议继续采用第一版的代码修复 Agent 作为主要案例。

例如，用户提出：

> 找出代码库中导致模型推理显存持续增长的问题，修复并运行测试，确认修改有效。

这个任务不是单次模型推理，而是一组相互依赖的计算过程。

#### 代码修复 Agent 动态任务图

图 16：简化的动态任务图。调整反馈和重试次数，观察计算路径的变化。假设最终一次测试通过，不是实际 Agent 运行记录。

![简化的动态任务图。调整反馈和重试次数，观察计算路径的变化。假设最终一次测试通过，不是实际 Agent 运行记录](images/ScreenShot_2026-12-06_153837_884@2x.png)

结合这个例子说明任务计算与模型计算的差异。

| 执行步骤    | 计算负载             | 主要资源        |
| ------- | ---------------- | ----------- |
| 理解任务    | Prefill          | GPU / NPU   |
| 分析和制定计划 | Reasoning Decode | GPU / NPU   |
| 搜索代码    | 文件检索             | CPU、存储      |
| 修改代码    | 模型生成、文件写入        | GPU、CPU     |
| 编译与测试   | 外部程序             | CPU、Sandbox |
| 根据反馈修正  | 上下文更新、再次推理       | GPU / NPU   |
| 保存状态与结果 | 状态持久化            | 数据库、存储      |

这里的核心不是介绍代码 Agent，而是利用这个容易理解的例子，说明为什么一个 Agent 系统的计算资源不再局限于 GPU，为什么执行路径也不能完全在启动时确定。

#### Agent Harness 与任务状态管理

在上述案例的基础上，再引出原始大纲中的 Agent Harness、Sandbox、Gateway 和 Observability。

图 17：Agent 任务级计算架构。模型调用、工具调用、任务状态和环境反馈由 Harness 组织管理。

![Agent 任务级计算架构。模型调用、工具调用、任务状态和环境反馈由 Harness 组织管理](images/ScreenShot_2026-12-06_153857_356@2x.png)

| 基础设施组件                | 解决的问题           |
| --------------------- | --------------- |
| Agent Harness         | 组织任务计算循环与模型工具调用 |
| Sandbox               | 隔离外部程序执行与环境操作   |
| Session               | 维护跨模型调用的任务会话    |
| Memory                | 保存与检索任务相关信息     |
| Model Gateway         | 模型选择、路由与调用管理    |
| Tool Gateway          | 工具访问、权限和执行接口    |
| Task Scheduler        | 并发任务、依赖与资源调度    |
| Observability         | 跨模型和工具调用的 Trace |
| Checkpoint / Recovery | 任务中断恢复与进度保存     |

真实技术案例建议选用 Anthropic 的长任务 Agent Harness。

其公开工程实践通过初始化 Agent、持续执行的 Coding Agent、进度记录和跨上下文恢复来支持长周期任务；后续 Harness 研究还讨论了更复杂编排带来的额外 Token 开销和延迟。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

Anthropic+1

这些实践能够直接支撑本节的核心观点：Agent 的能力不仅取决于模型，也取决于任务计算如何被组织。

**5.4 从 AI Infra 到 Agentic Infra**

最终将 Training Infra、Inference Infra、RL Infra 和 Agentic Infra 放到统一架构中。

这里需要修正第二版的一点：Agentic Infra 不应该被画成严格建立在 RL Infra 之上。普通 Agent 并不需要 RL Training，而 Agentic RL 可以调用 Agent 执行系统生产轨迹。

图 18：统一大模型计算基础设施。Agentic Infra 和 RL Infra 分别组织任务执行与反馈学习，并复用底层训练、推理和通用计算资源。

![统一大模型计算基础设施。Agentic Infra 和 RL Infra 分别组织任务执行与反馈学习，并复用底层训练、推理和通用计算资源](images/ScreenShot_2026-12-06_153937_646@2x.png)

最后用一张全节核心对比表完成总结。

| 比较维度   | Training Infra     | Inference Infra     | RL Infra                  | Agentic Infra       |
| ------ | ------------------ | ------------------- | ------------------------- | ------------------- |
| 计算目标   | 学习模型参数             | 生成与预测               | 反馈驱动学习                    | 完成任务                |
| 基本计算单元 | Training Step      | Request / Stage     | Rollout / Update          | Task                |
| 计算拓扑   | 前反向计算图             | 序列、迭代、流水线           | 生产消费闭环                    | 动态任务图               |
| 核心状态   | Gradient、Optimizer | KV、Latent、State     | Trajectory、Policy Version | Context、Memory      |
| 计算控制   | Batch、训练计划         | 采样、预算、终止            | 奖励、策略更新                   | 目标、环境反馈             |
| 权重变化   | 持续更新               | 通常固定                | 多版本更新                     | 通常固定                |
| 资源组织   | 加速器集群              | 模型服务资源池             | 训练推理资源池                   | 异构任务资源池             |
| 调度对象   | Step、Microbatch    | Request、Token、Stage | Rollout、Update            | Task、Action、Session |
| 主要瓶颈   | 算力、显存、通信           | 访存、计算、排队            | 长尾、等待、策略滞后                | 工具等待、任务依赖           |
| 优化目标   | Time to Quality    | SLO 下的吞吐与成本         | 有效学习效率                    | 任务成功率与成本            |

这一张表应该成为 LLMSys 后续系统篇的重要索引。

### 全节统一数学认知

正文虽然会介绍多种计算范式，但是数学表达不宜过多。建议通过下面一张表，将所有计算过程放回统一的 Graph、State、Loop、Control 抽象。

| 计算范式           | Graph   | State             | Loop              | Control |
| -------------- | ------- | ----------------- | ----------------- | ------- |
| Dense Training | 前反向计算图  | Weight、Gradient   | Training Step     | 训练计划    |
| MoE Training   | 条件专家计算  | Expert、Gradient   | Training Step     | Router  |
| Autoregressive | 自回归计算图  | KV Cache          | Decode            | EOS     |
| Recurrent      | 递归计算图   | Recurrent State   | State Update      | 序列推进    |
| Diffusion      | 迭代生成计算图 | Latent            | Sampling          | 采样计划    |
| World Model    | 状态预测计算图 | World State       | Prediction        | 预测跨度    |
| Reasoning      | 动态分支计算图 | Context、Candidate | Search / Revision | 计算预算    |
| RL             | 训练推理耦合图 | Trajectory、Policy | Rollout-Update    | 奖励反馈    |
| Agent          | 动态任务图   | Task State、Memory | Agent Loop        | 环境反馈    |

其价值在于后续介绍新的模型、新的推理框架、新的 Agent 架构时，不需要重新发明一套系统分析方法。

### 贯穿模型的定量仿真

第一版中的两个性能相关仿真也不应该完全删除。

我的建议是保留轻量版本作为直观案例，但将完整的性能分析放到 1.5。

#### 仿真 A：参数容量与激活计算的差异

![Dense 与 MoE 的参数存储与单 Token 参数相关计算](images/ScreenShot_2026-12-06_190350_506@2x.png)

只计算理想权重容量和近似参数相关 FLOPs，不包含完整 Attention、量化元数据、训练状态等开销。

#### 仿真 B：模型推理与任务计算的差异

![模型推理与工具执行的任务时延分解](images/ScreenShot_2026-12-06_190402_464@2x.png)

假设串行执行，每次模型调用具有固定 0.5 秒非 Decode 开销，不计并发、排队和动态上下文变化。

这两个定量案例在 1.4 中只用于解释计算范式的差异，在 1.5 再展开完整性能公式。

### 图示与仿真整体规划

上面提供的图比较多，但是正式写作时没有必要全部放进去。建议选择约 10～12 张核心图，以及 3～4 个主要交互仿真，避免第一章内容过重。

| 图示主题                       | 优先级 | 主要作用     |
| -------------------------- | --- | -------- |
| 计算抽象层级                     | P0  | 建立全局系统认知 |
| 计算动态性演进                    | P0  | 建立技术主线   |
| 统一模型计算数据流                  | P0  | 建立数学认知   |
| Dense 与 MoE 动态路由           | P1  | 解释条件计算   |
| 数据生命周期                     | P0  | 理解存储与状态  |
| Training Step              | P0  | 理解训练数据流  |
| FP8 混合精度数据流                | P1  | 理解精度分工   |
| Prefill / Decode           | P0  | 理解自回归计算  |
| KV Cache / Recurrent State | P1  | 理解状态机制差异 |
| Diffusion 生成过程             | P0  | 覆盖非自回归模型 |
| 世界模型状态转移                   | P1  | 理解预测式计算  |
| 多模态多阶段执行                   | P0  | 理解模型组合   |
| Test-Time Scaling          | P0  | 理解计算预算   |
| RL 数据与权重闭环                 | P0  | 理解训练推理融合 |
| 同步与异步执行                    | P0  | 理解计算组织   |
| Agent 动态任务图                | P0  | 理解任务计算   |
| Agent Harness              | P1  | 理解任务基础设施 |
| 统一大模型 Infra 架构             | P0  | 建立全书系统索引 |

P0 是正文优先考虑的图，可以进一步合并，例如将世界模型、Diffusion、自回归计算放在同一张对比图中。

正式图形风格建议统一为白色或透明背景、矢量图、少装饰性 Icon、统一字体与计算数据流配色。

### Reference 参考资料规划

建议按照正文的技术逻辑整理 Reference，而不是按模型名称或论文年代罗列。

| 技术方向          | 推荐资料                                                                                                                    | 主要用途                  |
| ------------- | ----------------------------------------------------------------------------------------------------------------------- | --------------------- |
| 计算抽象          | [Stanford CS336](https://stanford-cs336.github.io/spring2025/?utm_source=chatgpt.com)                                   | 张量计算与模型效率             |
| 训练计算          | [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook?utm_source=chatgpt.com)               | 分布式计算与状态管理            |
| 混合精度          | [NVIDIA Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/?utm_source=chatgpt.com) | FP8 计算与缩放             |
| 自回归计算         | [Hugging Face Caching](https://huggingface.co/docs/transformers/main/en/cache_explanation?utm_source=chatgpt.com)       | KV Cache 数据流          |
| 状态管理          | [PagedAttention](https://arxiv.org/abs/2309.06180?utm_source=chatgpt.com)                                               | 动态缓存管理                |
| 推理计算组织        | [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin?utm_source=chatgpt.com)                  | Prefill / Decode 资源差异 |
| 非自回归生成        | [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748?utm_source=chatgpt.com)                  | DiT 计算模式              |
| 连续生成          | [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747?utm_source=chatgpt.com)                        | 连续状态生成                |
| 多模态推理         | vLLM-Omni Architecture                                                                                                  | 多阶段 Runtime           |
| 推理预算          | [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314?utm_source=chatgpt.com)                      | 推理计算预算                |
| 训练推理融合        | NeMo RL Async GRPO                                                                                                      | 异步 Rollout            |
| RL 编排         | NeMo RL Single-Controller                                                                                               | 数据流、权重同步              |
| Agent Harness | Effective Harnesses for Long-Running Agents                                                                             | 长任务执行与恢复              |
| Agent 编排      | Harness Design for Long-Running Apps                                                                                    | 任务编排与成本               |
| Sandbox       | [Firecracker](https://www.usenix.org/conference/nsdi20/presentation/agache?utm_source=chatgpt.com)                      | 隔离执行                  |
| Observability | [OpenTelemetry GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/?utm_source=chatgpt.com)                       | 任务与模型执行 Trace         |

本轮重新检索核实了 vLLM-Omni、NeMo RL 和 Anthropic Harness 的最新可获取工程资料。其他经典资料及原始大纲中的参考文献仍需在正式撰写 reference.md 时逐篇审阅。

### 与后续章节的内容边界

| 章节            | 1.4 负责        | 后续章节负责                         |
| ------------- | ------------- | ------------------------------ |
| 1.5 大模型性能建模 | 计算负载的形成       | FLOPs、Roofline、MFU、Goodput、TCO |
| 1.6 参考大模型     | 使用模型作为案例      | 完整模型规格、Config、参数校验             |
| 第 2 章 模型架构    | 计算路径与状态差异     | 模型结构和数学原理                      |
| 第 3 章 后训练     | 训练推理计算闭环      | RL、蒸馏、学习算法                     |
| 第 4 章 Agent   | 任务计算与系统需求     | 规划、记忆、协同、Agent 算法              |
| 第 11 章 编译器    | 计算图和控制抽象      | 图优化、编译、算子生成                    |
| 第 12 章 预训练    | Training Step | 分布式训练实现                        |
| 第 14 章 推理引擎   | 生成计算模式        | Runtime、缓存、调度、优化               |
| 第 15 章 分布式服务  | 资源池和任务组织      | 解耦、异构、分布式服务架构                  |

**1.4 的边界应该始终是计算如何发生、如何组织，以及为什么产生不同的系统需求。**

### 最终锁定的 PLAN V3.0

下面是可以直接作为本节 PLAN 使用的完整版本。

**大纲范围**　计算抽象：Tensor、Token、Latent、State、Model、Task，Computation Graph、State、Loop、Control；计算范式：规则计算、条件计算、迭代计算、自适应计算与环境驱动计算；数据生命周期：Weight、Activation、Gradient、Optimizer State、KV Cache、Recurrent State、Latent、Trajectory、Task State；训练计算：Forward、Backward、Parameter Update、FP8 Mixed Precision、Distributed Computing；生成与推理计算：Prefill、Decode、Autoregressive、Recurrent、Diffusion、Flow Matching、World Model、Multi-stage Execution、Test-Time Scaling；训练推理融合：Rollout、Reward、Policy Update、Weight Synchronization、Async RL；任务计算：Agent Loop、Dynamic Task Graph、Harness、Sandbox、Session、Gateway、Observability；Training Infra、Inference Infra、RL Infra 与 Agentic Infra。

**核心技术主线**　从规则张量计算、条件模型计算、迭代状态计算、自适应推理计算到环境驱动任务计算，分析不同计算范式中的计算图、数据流、状态生命周期、执行循环、控制条件以及资源组织方式，建立全书统一的计算系统认知。

**贯穿模型写作切入点**　以 LLMSys-50B Dense、LLMSys-500B-A40 MoE 及其多模态扩展为参考模型，对比规则计算与条件计算、训练与推理、状态缓存与迭代生成、Rollout 与 Policy Update，并通过一个代码修复 Agent 案例解释模型计算向任务计算的扩展。

#### 大模型计算抽象与数据流

- 从 Tensor、Model Execution 到 Model Orchestration 与 Task。
- 从规则计算到条件计算、迭代计算、自适应计算和环境驱动计算。
- 统一计算表达与 Graph、State、Loop、Control 抽象。
- Token、Latent、State 等不同模型表示与计算粒度。
- Dense 与 MoE 的计算路径差异。
- Weight、Activation、Gradient、Optimizer State、KV Cache、Latent、Trajectory 和 Task State 的生命周期。

**图示与仿真**　计算抽象层级、计算动态性演进、统一模型数据流、MoE 动态路由、数据生命周期。

#### 大模型训练计算

- Forward、Loss、Backward、Gradient Synchronization 与 Parameter Update。
- 训练过程中 Weight、Activation、Gradient 与 Optim

## 章节规划与写作建议 V4.0

作为《LLMSys》第一章，需要让读者从一开始就建立一个认知：现在的大模型计算，已经不只是将一个模型放到一张 GPU 或者一台服务器上执行，而是将整个模型的计算、状态、数据和任务映射到超节点、千卡集群乃至万卡集群上。

因此，V4.0 不应该只是增加一个分布式计算小节，而是将**计算范式、计算规模、资源组织、系统解耦**四个维度贯穿整篇文章。

同时，需要补齐以下关键技术：

- Scale-up、Scale-out 与超节点计算。
- 万卡训练中的多维并行、拓扑映射、通信与故障恢复。
- 超节点与千卡推理中的 Wide-EP、模型副本、分布式调度。
- PD 分离、AF 分离、EPD 分离及其组合。
- 大规模 RL 中训练、推理、奖励与环境资源池的协同。
- Agentic Infra 中异构资源组织与任务级调度。

V3.0 的数学表达、数据生命周期、Diffusion、世界模型、Test-Time Scaling、Agent 等内容全部保留。

### 重新建立全节的技术主线

我建议在 V3.0 原有三条技术主线之外，增加第四条：**计算资源组织与规模扩展**。

| 技术主线          | 核心内容                                                  |
| ------------- | ----------------------------------------------------- |
| 计算抽象          | Tensor → Model Execution → Model Orchestration → Task |
| 计算动态性         | 规则、条件、迭代、自适应、环境驱动计算                                   |
| 计算执行过程        | 训练、生成与推理、训练推理融合、任务计算                                  |
| **计算规模与资源组织** | **单卡 → 服务器 → 超节点 → 千卡集群 → 万卡集群**                      |

#### 从单卡计算到数据中心级计算

图 1：从计算设备、服务器、超节点到大规模集群的资源层次。图中设备数量为结构示意，不对应具体硬件产品。

![从计算设备、服务器、超节点到大规模集群的资源层次。图中设备数量为结构示意，不对应具体硬件产品](images/ScreenShot_2026-12-06_190423_720@2x.png)

这一张图很重要，因为随着计算资源规模扩大，系统需要处理的问题也发生变化。

| 计算规模  | 主要系统问题     | 核心技术                  |
| ----- | ---------- | --------------------- |
| 单卡    | 算力、访存、显存容量 | Kernel、量化、算子融合        |
| 多卡服务器 | 模型与状态分片    | TP、EP、P2P             |
| 超节点   | 大规模紧耦合计算   | Scale-up、Wide-EP、拓扑感知 |
| 千卡集群  | 模型服务与资源池组织 | PD、AF、DP、负载均衡         |
| 万卡集群  | 全局训练吞吐与可靠性 | 多维并行、Scale-out、容错     |
| 数据中心  | 多任务与异构资源协同 | 集群调度、弹性、能效、TCO        |

这里的规模不是固定的使用边界。超节点可以用于训练，万卡集群也可以用于推理。表格表达的是不同规模下典型的系统关注点。

**1.2 Scale-up 与 Scale-out**

这两个概念需要在第一章提前建立，否则读者后续很难理解为什么大模型系统越来越强调超节点。

![高带宽域内 Scale-up 与节点间 Scale-out](images/ScreenShot_2026-12-06_190443_473@2x.png)

**Scale-up：纵向紧耦合扩展**

扩大高带宽、低延迟互联域，支持紧耦合模型并行和高频通信。

例如 NVLink、NVSwitch、超节点互联。

**Scale-out：横向集群扩展**

通过跨节点网络扩大计算规模，组织大量模型副本、分片和资源池。

例如 InfiniBand、RoCE 等网络体系。

现实中的 NVIDIA GB200 NVL72 将 72 张 GPU 连接在一个 NVLink 域内；华为 CloudMatrix384 则是另一种大规模超节点设计。这些体系结构都说明，紧耦合计算的边界已经从传统单服务器逐步扩展到更大的互联域。

[image](https://www.google.com/s2/favicons?domain=https://www.nvidia.com\&sz=32)

NVIDIA+1

**超节点的意义不是单纯增加卡数，而是扩大能够高效执行紧耦合分布式计算的资源域。**

### V4.0 正文整体结构

我建议仍然保持五个主要小节，不单独增加一个宏观的集群介绍章节，而是将实际部署规模融入每一种计算范式。

| 正文小节        | 模型计算视角                   | 大规模系统视角 |
| ----------- | ------------------------ | ----------------------- |
| 大模型计算抽象与数据流 | Graph、State、Loop、Control | Scale-up、Scale-out、计算映射 |
| 大模型训练计算     | Forward、Backward、FP8     | 万卡训练、多维并行、可靠性 |
| 大模型生成与推理计算  | AR、Diffusion、Reasoning   | 超节点、千卡推理、PD、AF |
| 训练与推理融合计算   | Rollout、Reward、Update    | 大规模 RL 异构资源池 |
| 任务计算与基础设施   | Agent Loop、Task State    | 数据中心级异构任务调度 |

其中第三小节需要重点扩充，因为当前大模型推理架构的变化，已经不仅是模型内部计算优化，而是整个分布式推理系统的重新组织。

### 大模型计算抽象与数据流

这一部分完整保留 V3.0 中的内容，并增加从模型计算图到物理集群执行图的映射。

#### 保留 V3.0 的技术内容

| 技术内容                           | 写作重点                                     |
| ------------------------------ | ---------------------------------------- |
| 统一模型计算表达                       | 输入、参数、状态与输出                              |
| Graph、State、Loop、Control       | 统一描述不同计算范式                               |
| Tensor、Token、Latent、State、Task | 不同层次的计算粒度                                |
| Dense 与 MoE                    | 规则计算与条件计算                                |
| 数据生命周期                         | Weight、Activation、Gradient、KV、Trajectory |
| 计算动态性                          | 从规则计算到环境驱动计算                             |

统一的模型计算表达保持不变：

\\[ (y_t,s\_{t+1})=F\_\theta(x_t,s_t) \\]

但是，这个表达只描述了模型的逻辑计算过程，并没有描述计算如何在万卡集群中执行。

因此，在原有四元组的基础上，建议增加资源映射。

\\[ \mathcal E=(\mathcal G,\mathcal S,\mathcal L,\mathcal C) \\]

\\[ \mathcal X=\operatorname{Mapping}(\mathcal E,\mathcal R) \\]

其中：

- \\(\mathcal E\\)：逻辑计算过程。
- \\(\mathcal R\\)：物理计算资源与互联拓扑。
- \\(\mathcal X\\)：实际分布式执行过程。

这里是 LLMSys 的教学抽象，不是行业标准数学定义。

#### 从逻辑计算图到分布式执行图

图 2：相同的逻辑模型计算图，可以通过不同的切分和设备映射方式形成完全不同的分布式执行图。

![相同的逻辑模型计算图，可以通过不同的切分和设备映射方式形成完全不同的分布式执行图](images/ScreenShot_2026-12-06_190455_043@2x.png)

这张图需要让读者理解一个非常重要的区别：

**模型架构决定需要执行什么计算，分布式系统决定这些计算在哪里执行、如何交换数据以及如何协调执行顺序。**

例如，同一个 LLMSys-500B-A40 模型，可以使用不同的 TP、EP、DP 组合，在传统八卡服务器、超节点和多机集群中部署。

模型数学结构没有发生变化，但实际的通信路径、显存分布和执行效率完全不同。

#### 从模型数据流到集群数据流

V3.0 中的数据生命周期表，也应该进一步增加分布式系统的视角。

| 数据类型             | 单模型计算行为 | 集群级计算行为                     |
| ---------------- | ------- | --------------------------- |
| Weight           | 读取、更新   | 参数分片、复制、同步                  |
| Activation       | 生成、保存   | 跨设备传输、流水线传递                 |
| Gradient         | 反向传播生成  | AllReduce、ReduceScatter     |
| Optimizer State  | 更新模型参数  | 分片、聚合、Checkpoint            |
| KV Cache         | 持续读取与追加 | 跨设备分布、迁移、共享                 |
| Recurrent State  | 递归更新    | 状态分片、迁移                     |
| Diffusion Latent | 迭代更新    | 时空切分、跨阶段传输                  |
| Expert Token     | 路由与聚合   | All-to-All、Dispatch、Combine |
| Trajectory       | 生成与消费   | 跨训练推理资源池传递                  |
| Task State       | 更新与持久化  | 分布式任务恢复与迁移                  |

建议将这张表作为全书理解集合通信、编译器、训练引擎和推理引擎的基础索引。

### 大模型训练计算：从 Training Step 到万卡集群

这一小节不能只停留在 Forward、Backward 和 Optimizer Update。

应该让读者看到，**一次逻辑 Training Step 在万卡集群中究竟如何执行。**

#### 保留单模型训练计算过程

继续使用 V3.0 中的数学表达：

\\[ \hat y=F\_{\theta_t}(x) \\]

\\[ \mathcal L=\ell(\hat y,y) \\]

\\[ g_t=\nabla\_{\theta_t}\mathcal L \\]

\\[ \theta\_{t+1}=\operatorname{Optimizer}(\theta_t,g_t) \\]

保留以下技术细节：

| 计算环节                     | 核心数据                   | 系统需求      |
| ------------------------ | ---------------------- | --------- |
| Forward                  | Weight、Activation      | 大规模矩阵计算   |
| Loss                     | Logits、Label           | 归约与学习目标计算 |
| Backward                 | Activation、Gradient    | 激活读取与梯度计算 |
| Gradient Synchronization | Gradient               | 分布式集合通信   |
| Optimizer Update         | Weight、Optimizer State | 参数与状态更新   |

继续保留 Dense 与 MoE 的名义激活参数和计算量对比，以及 FP8 Mixed Precision Training 的完整数据流。

但接下来需要从单模型执行自然扩展到分布式集群。

#### 万卡集群中的多维并行

建议使用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 构造两个实际规模的教学部署方案。

以 10,240 张加速器为例，假设集群由 80 个包含 128 张加速器的高速互联域组成。这里的 128 卡超节点是面向 2028 年的假想配置，不对应具体产品。

图 3：万卡集群的假想教学配置。每个小方框代表一个 128 卡高速互联域。

![万卡集群的假想教学配置。每个小方框代表一个 128 卡高速互联域](images/ScreenShot_2026-12-06_190507_736@2x.png)

建议给出以下两套并行维度示例。

| 并行维度                 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
| -------------------- | ---------------- | ------------------- |
| 集群设备总数               | 10,240           | 10,240              |
| Tensor Parallelism   | 8                | 8                   |
| Pipeline Parallelism | 2                | 4                   |
| Context Parallelism  | 2                | 2                   |
| Data Parallelism     | 320              | 160                 |
| Expert Parallelism   | 不适用              | 16                  |
| 总设备数校验               | 8×2×2×320        | 8×4×2×160           |

这里假设 MoE 的 EP=16 划分于 DP 域内部，而不是一个独立乘入总卡数的维度。因此：

\\[ N\_{\mathrm{device}} =N\_{\mathrm{TP}}N\_{\mathrm{PP}}N\_{\mathrm{CP}}N\_{\mathrm{DP}} \\]

MoE 的专家数据并行度在该假设下为：

\\[ N\_{\mathrm{EDP}}=\frac{160}{16}=10 \\]

这是一个用于解释并行组织的示例，并不是已经验证过的最优训练配置。最终还需要结合 1.6 的层数、专家数、隐藏维度、硬件显存与框架并行约束校验。

#### 并行策略与硬件拓扑映射

万卡集群并不是一个完全均匀的计算资源池。

不同设备之间具有不同的互联带宽、延迟和网络竞争关系。因此，逻辑并行策略需要匹配实际硬件拓扑。

图 4：拓扑感知的并行映射。高频通信通常优先放置在高速互联域内，但具体映射取决于模型与硬件。

![拓扑感知的并行映射。高频通信通常优先放置在高速互联域内，但具体映射取决于模型与硬件](images/ScreenShot_2026-12-06_190517_591@2x.png)

| 并行方式        | 典型通信                    | 拓扑映射关注点      |
| ----------- | ----------------------- | ------------ |
| TP          | AllReduce、AllGather     | 高频通信，优先高速互联域 |
| EP          | All-to-All              | 专家分布、带宽与负载均衡 |
| PP          | P2P                     | 相邻阶段通信与流水线   |
| DP          | AllReduce、ReduceScatter | 跨副本带宽与通信重叠   |
| CP          | P2P、AllGather 等         | 长序列数据交换      |
| FSDP / ZeRO | AllGather、ReduceScatter | 参数聚合与状态分片    |

这正是超节点的重要应用价值之一。

高速互联域扩大之后，原本需要跨服务器通信的部分 TP、EP 或 CP，可以尽量在域内完成，从而改变模型的最优并行策略。

现实案例可以使用 Meta 2026 年公开的 Prometheus 超级集群工程实践。其技术文章明确讨论了模型副本内部与副本之间不同的网络通信需求，并介绍了建筑级 20,736 GPU 网络以及更大规模集群的网络组织。

[image](https://www.google.com/s2/favicons?domain=https://engineering.fb.com\&sz=32)

Engineering at Meta

#### 万卡训练中的实际执行过程

Forward

Backward

Communication

图 5：流水线训练与通信重叠概念图。表达多阶段训练组织，不代表特定框架的精确调度时间表。

![流水线训练与通信重叠概念图。表达多阶段训练组织，不代表特定框架的精确调度时间表](images/ScreenShot_2026-12-06_190526_411@2x.png)

在这个计算过程中，需要逐步解释万卡训练产生的额外系统问题：

| 系统问题                   | 具体原因               | 典型解决方向                |
| ---------------------- | ------------------ | --------------------- |
| Pipeline Bubble        | 不同阶段计算存在依赖         | Microbatch、流水线调度      |
| Communication Overhead | 跨设备传输大量数据          | Collective 优化、Overlap |
| Expert Imbalance       | Token 动态路由导致专家负载差异 | Load Balance、专家放置     |
| Straggler              | 个别设备或节点执行缓慢        | 性能诊断、负载协调             |
| Input Starvation       | 数据生产速度不足           | 分布式数据加载、预取            |
| Memory Fragmentation   | 动态分配及中间状态复杂        | 内存规划与复用               |
| Network Congestion     | 多种通信同时竞争网络         | 拓扑映射、拥塞控制             |
| Hardware Failure       | 大规模设备故障累积          | Checkpoint、自动恢复       |
| Checkpoint Storm       | 大量设备同时读写存储         | 异步、分布式 Checkpoint     |

这样才真正体现万卡训练系统的复杂性。

#### 万卡训练的可靠性与有效计算

这是之前几个版本都没有充分涉及的内容。

大规模训练不再只是追求单卡 MFU，也要考虑整个训练任务能否长期持续运行。

假设单个设备平均故障间隔为 \\(M\\)，有 \\(N\\) 个独立设备，并假设任一设备故障都会中断整个任务，则集群的平均中断间隔可以粗略表示为：

\\[ M\_{\mathrm{cluster}}\approx\frac{M}{N} \\]

这个模型虽然非常简化，但可以帮助读者建立规模与可靠性的关系。

#### 集群规模与故障中断仿真

![计算设备规模、故障间隔和 Checkpoint 回滚损失仿真](images/ScreenShot_2026-12-06_190535_899@2x.png)

教学仿真：假设设备故障独立、故障率恒定、任一设备故障均导致任务中断、故障发生时刻相对 Checkpoint 均匀分布。忽略修复时间及 Checkpoint 写入开销，不代表实际设备故障统计。

这个仿真非常适合放在第一章，因为它能直观说明为什么规模越大，可靠性越重要。

真实工程案例推荐 MegaScale。该系统在 12,288 张 GPU 上进行 175B 模型训练，报告了 55.2% 的 MFU，并重点讨论全栈性能优化、稳定性与万卡集群运行经验。

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

USENIX

也可以增加 2026 年微软 Azure 的 MLPerf Training 案例：使用 8,192 张 GB200 GPU 进行 Llama 3.1 405B 的 NVFP4 基准训练，重点参考其拓扑感知映射，而不是将基准训练时间等同于完整预训练周期。

[image](https://www.google.com/s2/favicons?domain=https://techcommunity.microsoft.com\&sz=32)

Microsoft Community Hub

#### FP8 混合精度与万卡训练

V3.0 的 FP8 内容保留，但应进一步扩展到分布式场景。

除了单设备的 FP8 GEMM，还需要考虑：

- 分布式训练中的 Quantization Scale 管理。
- FP8 Activation 与高精度梯度的存储和传输。
- 低精度专家 Dispatch / Combine。
- 计算精度、通信精度和参数更新精度之间的区别。
- 不同设备之间的数值一致性与训练稳定性。
- MXFP8、MXFP4、NVFP4 等低精度训练技术的发展。

不能因为使用 FP8 计算，就假定所有集群通信的数据量都自动减半。不同 Collective 使用什么数据格式，仍然需要由训练框架、模型和硬件决定。

### 大模型生成与推理计算：超节点与千卡推理

这是 V4.0 最需要强化的内容。

在 V3.0 中已经讲解了不同模型如何执行生成计算，但还需要解释：当数千、数万甚至更多并发请求同时进入推理集群时，系统如何组织这些计算。

#### 保留原有模型计算技术

原有技术内容不删除。

| 计算模式                      | 保留的技术细节                          | 新增集群级视角       |
| ------------------------- | -------------------------------- | ------------- |
| 自回归生成                     | Prefill、Decode、KV Cache          | PD 资源池、分布式 KV |
| 递归状态计算                    | Linear Attention、Recurrent State | 状态迁移与混合缓存     |
| Diffusion / Flow Matching | Latent、Denoising Step            | DiT 资源池、时空并行  |
| 世界模型                      | Observation、Action、State         | 交互式推理、实时控制    |
| 多模态生成                     | Encoder、Backbone、Decoder         | EPD、跨阶段流水线    |
| Test-Time Scaling         | Reasoning、Search、Verification    | 动态预算、多模型服务调度  |

数学表达、张量形状与 V3.0 的数据流图也应该完整保留。

例如自回归 Prefill 与 Decode：

\\[ X\_{\mathrm{prefill}}\in\mathbb R^{B\times L\times d} \\]

\\[ X\_{\mathrm{decode}}\in\mathbb R^{B\times1\times d} \\]

视频 Diffusion 的 Latent：

\\[ z_k\in\mathbb R^{B\times T'\times H'\times W'\times C} \\]

但是讲完这些计算形状之后，需要将它们映射到不同的集群资源上。

#### 超节点推理与 Wide Expert Parallelism

对于大规模 MoE 模型，超节点最典型的推理应用之一就是 Wide-EP。

以 LLMSys-500B-A40 为例，其理想 FP8 权重存储约为：

\\[ M\_{\mathrm{weights}}=500\times10^9\times1 =500\ \mathrm{GB} \\]

FP4 理想权重存储约为 250 GB。

虽然在拥有大容量 HBM 的设备上，模型可以使用相对少量的卡实现存储，但**能够放下模型，与能够高效服务大规模并发请求，是完全不同的两个问题。**

图 6：Wide-EP 计算示意。将专家计算分布到更大的高速互联域内，多路 Token 通过路由共享专家资源。

![Wide-EP 计算示意。将专家计算分布到更大的高速互联域内，多路 Token 通过路由共享专家资源](images/ScreenShot_2026-12-06_190548_243@2x.png)

Wide-EP 的实际价值需要从几个角度说明。

| 技术机制      | 系统价值                        |
| --------- | --------------------------- |
| 专家权重分布    | 减少单设备的专家存储压力                |
| 多路请求共享专家  | 增加单专家聚合计算的机会                |
| 专家并行域扩大   | 支持更多专家及更大的并发规模              |
| 专家冗余与动态放置 | 缓解热点专家负载                    |
| 高带宽互联     | 降低 Dispatch / Combine 的通信压力 |

不过，EP 并不是越大越好。专家并行域扩大之后，也可能带来更细碎的单专家 Batch、更高通信成本以及更严重的负载不均。

NVIDIA 已经在 NVL72 上公开 Wide-EP 推理方案，利用机架级高速互联域部署大型 MoE 模型。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog

这里可以自然引出下一部分：即使在超节点内，将 Attention 与 FFN 放在同一批设备上，也未必总是最合适的资源组织方式。

#### PD 分离：计算阶段级解耦

PD Disaggregation 将 Prefill 和 Decode 分配到不同的计算资源池。

图 7：PD 分离。以生成阶段为边界进行资源解耦，主要跨池传输 KV Cache 或其他生成状态。

![PD 分离。以生成阶段为边界进行资源解耦，主要跨池传输 KV Cache 或其他生成状态](images/ScreenShot_2026-12-06_190558_199@2x.png)

其技术原理应该讲到以下程度：

对于标准全历史 GQA 模型，逻辑 KV 数据量近似为：

\\[ V\_{\mathrm{KV}}= 2N\_{\mathrm{layers}}LH\_{\mathrm{kv}}d_hb \\]

其中 \\(b\\) 是每个缓存元素的字节数。

PD 分离所需要的状态传输开销，与上下文长度、KV 结构和缓存精度密切相关。MLA、混合 Attention 等架构则需要使用对应的缓存表达式。

PD 分离需要解决：

| 系统问题                  | 典型技术                      |
| --------------------- | ------------------------- |
| Prefill 与 Decode 负载不同 | 独立资源池                     |
| 两阶段相互干扰               | 独立调度与批处理                  |
| KV Cache 跨设备传输        | RDMA、NIXL、Cache Connector |
| 请求路由                  | KV-aware Routing          |
| 资源配比变化                | P:D 动态资源分配                |
| 突发请求                  | 弹性调度、负载均衡                 |

本节不展开具体 NIXL、Mooncake 或其他 Cache Connector 的实现，但需要说明它们为什么会出现。

#### AF 分离：模型层内部的算子级解耦

**AF Disaggregation（Attention–FFN Disaggregation，简称 AFD）应该是 V4.0 的重要新增内容。**

AF 与 PD 有本质区别。

PD 分离的是一次生成请求中的不同阶段；AF 分离的是 Transformer 层内部的不同计算组件。

尤其是 MoE 模型，Attention 和 Expert FFN 的负载特征存在明显差异。

| 计算组件       | 主要计算                     | 主要状态     | 典型系统特征        |
| ---------- | ------------------------ | -------- | ------------- |
| Attention  | QKV、Attention、Projection | KV Cache | 上下文相关访存       |
| Expert FFN | Expert GEMM              | 专家权重     | 稀疏计算、Token 聚合 |
| Router     | Top-K Routing            | 路由结果     | 动态负载分布        |

图 8：AF 分离的基本计算架构。Attention 资源池与专家资源池可以独立配置，但需要进行频繁的层间激活传输。

![AF 分离的基本计算架构。Attention 资源池与专家资源池可以独立配置，但需要进行频繁的层间激活传输](images/ScreenShot_2026-12-06_190608_341@2x.png)

对于一个简化的 AF 分离方案，假设传输的是隐藏维度为 \\(d\\) 的完整 Token Activation，则每一层的最简双向传输量为：

\\[ V\_{\mathrm{AF,layer}}\approx 2Bdb \\]

其中 \\(B\\) 表示本次处理的 Token 数量。

如果 Router 在 Attention 侧完成专家选择，并向多个远程专家分别发送 Token，那么通信量还会受到 Top-K、专家分布、Token 复制与聚合方式的影响，不能简单套用上述公式。

AF 分离可能带来的收益包括：

- Attention 设备可以将更多 HBM 用于 KV Cache。
- FFN 设备可以集中存储专家权重。
- 多个 Attention Worker 可以共享专家计算资源。
- Attention 和 FFN 可以独立调整资源比例。
- 可以通过 Microbatch 与双批次流水线隐藏部分通信开销。
- 可以探索 Attention 与 FFN 的异构硬件匹配。

但其问题同样非常明显：AF 分离可能在每一层都引入跨资源池通信，对互联延迟与带宽的要求通常比一次请求中的 PD 状态交接更加严格。

**PD 与 AF 的区别必须讲透。**

| 比较维度 | PD 分离                    | AF 分离                    |
| ---- | ------------------------ | ------------------------ |
| 解耦粒度 | 请求生成阶段                   | 模型层内部组件                  |
| 分离对象 | Prefill / Decode         | Attention / FFN          |
| 传输数据 | KV Cache、生成状态            | Activation、Expert Output |
| 通信频率 | 主要在阶段交接时                 | 通常每层反复交换                 |
| 资源匹配 | Prefill 与 Decode 各自配置    | Attention 与专家各自配置        |
| 典型网络 | 高带宽 Scale-out 或 Scale-up | 优先考虑低延迟高速互联              |
| 主要挑战 | KV 传输、请求路由               | 高频通信、负载平衡、流水线            |

目前 AF 分离已经不是纯概念。2026 年 7 月，vLLM 发布了实验性的 AFD Plugin，支持 NVIDIA GPU 和昇腾 NPU 后端，并提供同步、异步连接器及 Microbatch 执行机制。

[image](https://www.google.com/s2/favicons?domain=https://vllm-project.github.io\&sz=32)

vLLM Blog+1

不过，2026 年相关研究也指出，AFD 并不一定优于传统 Wide-EP，其收益高度依赖超节点互联能力、专家粒度、模型稀疏度和资源分配比例。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

因此建议书中不要将 AF 分离描述为必然替代 EP 的下一代方案，而是作为一种新的资源解耦设计空间。

#### PD、AF、EPD 与多阶段资源解耦

将前面的多模态生成和集群资源组织结合起来。

图 9：多模态推理中的 EPD、PD、AF 与媒体生成阶段组合部署示意。不同任务可以只经过其中部分资源池，并非必须经过全部组件。

![多模态推理中的 EPD、PD、AF 与媒体生成阶段组合部署示意。不同任务可以只经过其中部分资源池，并非必须经过全部组件](images/ScreenShot_2026-12-06_190620_008@2x.png)

建议建立统一的资源解耦认知。

| 解耦方式         | 计算边界                   | 传递的数据                      |
| ------------ | ---------------------- | -------------------------- |
| EPD 分离       | Encoder、Prefill、Decode | 多模态 Feature、KV Cache       |
| PD 分离        | Prefill、Decode         | KV Cache、State             |
| AF 分离        | Attention、FFN          | Hidden Activation          |
| AE 分离        | Attention、Expert       | Routed Token、Expert Output |
| Wide-EP      | 专家之间                   | Token Dispatch / Combine   |
| DiT / VAE 分离 | Latent 生成、媒体解码         | Latent Tensor              |
| 模型与工具分离      | 模型推理、外部执行              | Action、Observation         |

其中 AE（Attention–Expert）在不少工程语境下属于 AF 分离在 MoE 专家计算上的具体形式，不需要人为将其定义为完全独立的技术范式。EPD、AF、AE 等术语在不同系统中的具体定义也需要以其原始架构为准。

这里应该归纳出一个重要的技术趋势：

**大模型推理正从模型实例级部署，扩展到阶段级、算子级和任务级资源组织。**

#### 千卡推理集群的实际部署案例

建议使用 LLMSys-500B-A40，设计一套 1,024 卡推理集群的假想参考架构。

假设整个集群由 8 个 128 卡高速互联域组成。

图 10：假想千卡推理集群。Prefill 使用独立超节点，Decode 超节点内部可以进一步采用 AF 与 Wide-EP 组合。

![假想千卡推理集群。Prefill 使用独立超节点，Decode 超节点内部可以进一步采用 AF 与 Wide-EP 组合](images/ScreenShot_2026-12-06_190630_163@2x.png)

初始部署方案可以是：

| 资源池                   | 卡数        | 功能                 |
| --------------------- | --------- | ------------------ |
| Prefill Pool          | 128       | 上下文并行处理            |
| Decode Attention Pool | 224       | Attention、KV Cache |
| Decode FFN Pool       | 672       | MoE Expert 计算      |
| **合计**                | **1,024** | PD + AF 组合部署       |

在这个教学配置中，每个 Decode 超节点内部包含 32 张 Attention 卡与 96 张 FFN 卡。

这里特别需要说明，这是一种用来讲解资源组织的假想配置，而不是根据实际吞吐、延迟和模型专家数求解出来的最优比例。实际部署可能选择完全不进行 AF 分离，或者采用不同比例和专家复制策略。

#### 千卡推理资源配比仿真

这一部分很适合做成可交互的集群架构图。读者调整 P:D 和 A:F 的比例，直接观察资源池结构和简化吞吐瓶颈的变化。

#### 1,024 卡 PD + AF 推理集群仿真

8 个 128 卡超节点，调整资源配置和请求负载。

![1024 卡 PD 与 AF 推理集群的资源配比和容量仿真](images/ScreenShot_2026-12-06_190654_441@2x.png)

设置各角色在固定工作负载下的假设单卡等效服务速率（tokens/s）。

简化线性容量模型。单卡服务速率是假设输入，未考虑 KV 传输、AF 通信、排队、并行效率、SLO 以及专家负载不均。不能作为实际硬件 Benchmark 或集群采购依据。

这个仿真能够解释一个非常现实的问题：当用户输入从 4K Token 变成 32K Token，或者 Reasoning 输出长度从 512 变成 4K Token 时，最合适的计算资源配比就可能发生变化。

其目的不是精确预测性能，而是帮助读者理解千卡集群中的**负载驱动资源组织**。

#### Test-Time Scaling 与集群级推理计算

保留 V3.0 中串行推理扩展、并行推理扩展、Verification、Early Exit 和 Recurrent Depth 等技术。

但需要进一步说明：大规模在线推理中，Test-Time Scaling 会使传统的请求调度变成动态计算预算管理。

| 推理技术                 | 单模型视角        | 集群视角            |
| -------------------- | ------------ | --------------- |
| Reasoning Token      | 延长推理序列       | Decode 资源占用时间增长 |
| Best-of-N            | 生成多个候选       | 请求扩展为多路并发       |
| Search               | 分支搜索         | 动态任务依赖与队列       |
| Verification         | 验证候选         | Verifier 资源池    |
| Early Exit           | 提前结束计算       | 动态释放资源          |
| Speculative Decoding | Draft、Verify | 多模型或多计算阶段协作     |
| Adaptive Budget      | 调整推理计算量      | 请求级资源配额         |

例如，在千卡推理集群中，一个普通聊天请求可能只有一次模型生成，而一个复杂推理请求可能进一步分解成多个 Candidate、Verifier 和 Revision 请求。

因此，调度器不仅需要判断模型实例是否有空闲，还需要管理请求优先级、计算预算、KV 状态共享以及分支计算。

这也为后续 Agentic Infra 的任务级调度做了铺垫。

### 训练与推理融合计算：大规模 RL 集群

V3.0 已经讲清了 RL 的数据闭环和权重闭环。

V4.0 需要将这些逻辑计算组件进一步映射为一个实际的大规模训练推理集群。

#### 保留 Rollout、Reward 与 Policy Update

\\[ \mathcal D_t= \operatorname{Rollout}(\pi\_{\theta_t},\mathcal P) \\]

\\[ \mathcal R_t= \operatorname{Reward}(\mathcal D_t) \\]

\\[ \theta\_{t+1}= \operatorname{Update}(\theta_t,\mathcal D_t,\mathcal R_t) \\]

继续保留：

| 计算组件              | 工作负载                    |
| ----------------- | ----------------------- |
| Actor / Policy    | 模型生成                    |
| Rollout Engine    | 大规模并发采样                 |
| Reward Model      | 模型评分                    |
| Verifier          | 程序、规则或模型验证              |
| Reference Model   | 参考策略概率计算                |
| Critic            | 价值估计                    |
| Trainer           | Forward、Backward、Update |
| Trajectory Buffer | 轨迹生产与消费                 |

Reference Model 与 Critic 按具体算法选择，不是所有 RL 系统的必需组件。

#### 万卡 RL 集群的资源组织

这里同样可以构建一个 10,240 卡的假想案例。

与预训练不同，大规模 RL 集群可能不再是一个统一执行 Forward 和 Backward 的资源池，而是由不同工作负载构成。

图 11：万卡 RL 集群的假想资源组织。GPU 数量用于说明资源池划分，不代表推荐的实际配比；CPU 和环境资源单独配置。

![万卡 RL 集群的假想资源组织。GPU 数量用于说明资源池划分，不代表推荐的实际配比；CPU 和环境资源单独配置](images/ScreenShot_2026-12-06_190706_465@2x.png)

| 资源池                    | 示例规模           | 执行任务                  |
| ---------------------- | -------------- | --------------------- |
| Rollout Pool           | 5,120 卡        | 多路生成、Agent 轨迹         |
| Training Pool          | 4,096 卡        | 策略更新                  |
| Reward / Verifier Pool | 1,024 卡        | 评分与验证                 |
| Environment Pool       | 独立 CPU / 加速器资源 | Sandbox、仿真环境          |
| Storage Pool           | 独立存储资源         | Trajectory、Checkpoint |

Rollout Pool 自身又可以采用 PD、AF 和 Wide-EP，Training Pool 则采用 TP、PP、EP、DP 等训练并行策略。

**这里需要突出一个事实：训练与推理资源不一定采用相同的并行拓扑。**

因此，当训练权重同步到 Rollout 资源池时，可能还需要执行 Weight Resharding，即将训练布局中的模型权重重新映射为推理布局。

#### 大规模 RL 的权重同步

对于 LLMSys-500B-A40，假设需要同步整个模型的 BF16 权重，则逻辑数据规模约为：

\\[ V\_{\mathrm{weight}} =500\times10^9\times2 =1\ \mathrm{TB} \\]

若同步的是完整 FP8 权重，则理想载荷为 500 GB。

这里的逻辑数据规模不是实际网络总流量，也不代表全部权重都必须经过一个网络瓶颈。实际流量取决于模型分片、复制数量、同步算法、量化转换和增量更新方式。

| 系统问题                 | 产生原因                 |
| -------------------- | -------------------- |
| Weight Resharding    | 训练与推理采用不同并行布局        |
| Weight Transfer      | 大模型权重跨资源池交换          |
| Policy Version       | 异步执行造成策略版本差异         |
| Trajectory Staleness | 旧策略生成的数据延迟消费         |
| Queue Accumulation   | Rollout 与训练生产消费速度不匹配 |
| Partial Rollout      | 长轨迹采样耗时不一致           |
| Environment Scaling  | 环境执行资源不足             |
| Resource Rebalancing | 不同训练阶段的负载比例变化        |

#### 同步与异步 RL 的集群级资源仿真

原有 V3.0 的时间轴仿真保留，并增加可调节的资源池规模。

#### 万卡 RL 资源分配与流水线仿真

固定 1,024 卡 Reward 资源池，其余 9,216 卡在 Rollout 和 Training 之间分配。

![万卡 RL 的资源配比、同步与理想异步执行时间](images/ScreenShot_2026-12-06_190719_040@2x.png)

假设训练与生成耗时随卡数理想反比缩放，Reward 不构成瓶颈，权重同步计入训练阶段服务时间且不阻塞并发生成。不考虑策略滞后导致的学习质量损失。仅用于解释资源配比与流水线原理。

这样，就不再是简单地介绍 Async RL，而是能够解释为什么大规模 RL 系统需要动态平衡训练与生成资源。

### 任务计算与基础设施：数据中心级 Agentic Infra

#### 保留 Agent 计算原理

继续保留 V3.0 的 Agent 计算闭环：

\\[ a_t=\pi\_\theta(o_t,m_t,g) \\]

\\[ o\_{t+1}=\operatorname{Environment}(a_t) \\]

\\[ m\_{t+1}=\operatorname{Update}(m_t,o\_{t+1},a_t) \\]

以及代码修复案例、动态任务图、Harness、Sandbox、Session 和 Memory 等技术内容。

但是，不能只讨论一个 Agent 如何完成任务，还需要讨论一个数据中心如何同时运行大量 Agent 任务。

#### 大规模 Agent 的异构计算资源

图 12：数据中心级 Agentic Infra。多个任务共同使用模型、媒体生成、Sandbox、存储和外部环境资源池。

![数据中心级 Agentic Infra。多个任务共同使用模型、媒体生成、Sandbox、存储和外部环境资源池](images/ScreenShot_2026-12-06_190730_207@2x.png)

原有 Agent 计算特征，需要进一步扩展成集群级系统问题。

| 单 Agent 执行   | 大规模 Agent 集群              |
| ------------ | ------------------------- |
| 模型调用         | 多模型服务资源池                  |
| Context 更新   | 分布式上下文与缓存管理               |
| 工具执行         | Sandbox 生命周期与并发调度         |
| Agent Memory | 跨任务持久状态与检索                |
| 任务重试         | 分布式故障恢复                   |
| Agent Trace  | 跨服务链路追踪                   |
| Token Budget | Task-level Compute Budget |
| 任务完成         | 任务成功率、吞吐与服务质量             |

这里应该说明两种调度方式的区别：

**模型级调度**关注哪些 Token、Request、Batch 和模型 Stage 可以同时执行。

**任务级调度**则需要关注哪些任务可以推进、哪些正在等待外部工具、哪些需要恢复，以及当前任务还允许消耗多少计算预算。

Agent 在等待外部工具时，不一定需要独占加速器资源，但可能需要保留上下文状态、任务记录或可恢复的缓存。

#### 一个跨资源池的完整任务案例

建议除了代码修复案例，再增加一个多模态 Agent 的例子。

例如，用户要求生成一段 30 秒的视频，并根据视频内容进行分析、修改和重新生成。

图 13：多模态 Agent 在不同计算资源池之间形成动态任务流水线。

![多模态 Agent 在不同计算资源池之间形成动态任务流水线](images/ScreenShot_2026-12-06_190741_855@2x.png)

这个案例能够同时串联本节前面介绍的 LLM 推理、Test-Time Scaling、Diffusion 视频生成、多模态理解与环境反馈计算。

最终，读者会看到未来大模型系统面对的并不是一种统一的 GPU 工作负载，而是一组计算特征差异很大的工作负载的组合。

### 最终统一的大模型计算基础设施

这一张图应该作为全节最后的核心总结图，也是 LLMSys 后续各篇章的系统架构索引。

图 14：统一大模型计算基础设施。上层计算范式复用共同的软件和硬件底座，通过不同的并行策略、资源池及解耦方式完成不同计算目标。

![统一大模型计算基础设施。上层计算范式复用共同的软件和硬件底座，通过不同的并行策略、资源池及解耦方式完成不同计算目标](images/ScreenShot_2026-12-06_190752_198@2x.png)

#### 四种 Infra 的统一系统对比

| 比较维度      | Training           | Inference     | RL                | Agentic             |
| --------- | ------------------ | ------------- | ----------------- | ------------------- |
| 核心目标      | 学习参数               | 生成预测          | 反馈学习              | 完成任务                |
| 计算粒度      | Training Step      | Token / Stage | Rollout / Update  | Task                |
| 典型规模案例    | 万卡                 | 超节点、千卡        | 千卡、万卡             | 数据中心资源池             |
| 核心状态      | Gradient、Optimizer | KV、Latent     | Trajectory、Policy | Context、Memory      |
| 计算拓扑      | 分布式前反向             | 迭代、流水线        | 生产消费闭环            | 动态任务图               |
| 资源组织      | 多维并行               | DP、EP、PD、AF   | 训练推理协同            | 异构资源编排              |
| Scale-up  | TP、EP、CP           | Wide-EP、AF    | 模型执行              | 底层模型服务              |
| Scale-out | DP、PP 等            | 副本、资源池        | 权重与轨迹交换           | 跨服务任务执行             |
| 关键瓶颈      | 通信、算力、可靠性          | 访存、排队、通信      | 负载不均、版本滞后         | 外部等待、任务依赖           |
| 优化目标      | Time to Quality    | SLO 下吞吐与成本    | 有效学习效率            | Task Success / Cost |

### 真实工程案例与参考资料规划

结合你原来的 Reference 和前几个版本，我建议新增一批专门面向大规模计算系统的材料。

不要将正文写成技术报告综述，而是让每篇资料支撑某个具体技术原理。

| 推荐资料                                                                                                                                                                   | 主要技术依据                 | 对应正文     |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | -------- |
| [MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng?utm_source=chatgpt.com) | 万卡训练、通信优化、稳定性          | 训练计算     |
| Meta Prometheus Supercluster，2026                                                                                                                                      | 超大规模集群网络与拓扑            | 计算抽象     |
| Azure MLPerf Training 8K+ GPU，2026                                                                                                                                     | 低精度训练、拓扑感知映射           | 训练计算     |
| NVIDIA GB200 NVL72                                                                                                                                                     | 机架级 Scale-up           | 计算抽象     |
| Scaling Large MoE Models with Wide Expert Parallelism                                                                                                                  | 超节点 MoE 推理             | 推理计算     |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin?utm_source=chatgpt.com)                                                                 | PD 分离、资源配比             | 推理计算     |
| [Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/abs/2506.12708?utm_source=chatgpt.com)                                                      | 超节点、Attention 与 MoE 解耦 | 推理计算     |
| vLLM AFD Plugin，2026                                                                                                                                                   | AF 分离实际工程实现            | 推理计算     |
| [Revealing the Challenges of Attention-FFN Disaggregation](https://arxiv.org/abs/2602.09721?utm_source=chatgpt.com)                                                    | AF 的收益边界               | 推理计算     |
| [AFD-Ledger，2026](https://arxiv.org/abs/2608.04502?utm_source=chatgpt.com)                                                                                             | AF 资源配置与性能预测           | 推理计算     |
| NVIDIA Dynamo                                                                                                                                                          | 分布式推理资源组织              | 推理计算     |
| [NeMo RL](https://docs.nvidia.com/nemo/rl/latest/?utm_source=chatgpt.com)                                                                                              | 训练推理融合、异步 RL           | RL 计算    |
| [vLLM-Omni](https://github.com/vllm-project/vllm-omni?utm_source=chatgpt.com)                                                                                          | 多模态多阶段执行               | 推理计算     |
| [Anthropic Agent Harness](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents?utm_source=chatgpt.com)                                    | 任务状态、长任务执行             | Agent 计算 |
| [OpenTelemetry GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/?utm_source=chatgpt.com)                                                                      | 跨服务可观测性                | Agent 计算 |

本轮重点检索了万卡训练、超节点、Wide-EP 和 2026 年 AF 分离的工程与研究资料。正式撰写 reference.md 时，仍需逐篇核对论文实验条件、硬件拓扑以及具体性能数据。

### 图示与仿真整体规划

V4.0 应该避免仅仅增加更多的图，而是增加更有系统价值的图。

| 图示与仿真                    | 优先级 | 建议表现形式     |
| ------------------------ | --- | ---------- |
| 从 Tensor 到 Task 的计算抽象    | P0  | 层级架构图      |
| 规则到环境驱动计算                | P0  | 计算动态性演进图   |
| 单卡到万卡集群                  | P0  | 物理资源层次图    |
| Scale-up 与 Scale-out     | P0  | 互联拓扑对比图    |
| Dense / MoE 动态计算         | P1  | 交互式路由图     |
| 数据生命周期                   | P0  | 动态时间轴      |
| Training Step 与 FP8      | P0  | 计算数据流图     |
| 万卡多维并行                   | P0  | 集群映射图      |
| 集群规模与可靠性                 | P1  | 可调参数曲线     |
| AR、Diffusion、World Model | P0  | 多种计算过程对比图  |
| KV / Recurrent State     | P1  | 状态变化仿真     |
| 超节点 Wide-EP              | P0  | 专家部署拓扑图    |
| PD、AF 分离                 | P0  | 资源池与数据流对比  |
| 千卡推理资源配比                 | P0  | 动态集群图与吞吐曲线 |
| Test-Time Scaling        | P0  | 串行、并行计算图   |
| RL 数据与权重闭环               | P0  | 双向数据流图     |
| 万卡 RL 资源池                | P0  | 异构集群架构图    |
| 同步与异步 RL                 | P0  | 交互式流水线仿真   |
| Agent 动态任务               | P1  | 动态 DAG     |
| 统一大模型 Infra              | P0  | 全书系统架构图    |

正式正文建议合并部分相关图示，最终控制在 12～16 张核心图、4～5 个主要交互仿真。所有仿真应当具有明确的数学模型与可复现代码，不使用没有数据依据的虚拟性能曲线。

### 最终完整 PLAN V4.0

下面这版是整合 V1.0、V2.0、V3.0 以及本轮新增大规模集群视角之后的正文规划。

**大纲范围**　统一计算抽象：Tensor、Token、Latent、State、Model、Task，Graph、State、Loop、Control；计算范式：规则计算、条件计算、迭代计算、自适应计算与环境驱动计算；计算资源组织：Scale-up、Scale-out、Supernode、Cluster；数据生命周期：Weight、Activation、Gradient、Optimizer State、KV Cache、Recurrent State、Latent、Trajectory 与 Task State；训练计算：Forward、Backward、Parameter Update、FP8 Mixed Precision、多维并行与万卡集群；生成与推理计算：Prefill、Decode、Autoregressive、Recurrent、Diffusion、Flow Matching、World Model、Multi-stage Execution、Test-Time Scaling；超节点与千卡推理：Wide-EP、PD、AF、EPD 分离、分布式缓存与资源池；训练推理融合：Rollout、Reward、Policy Update、Weight Resharding、Async RL；任务计算：Agent Loop、Dynamic Task Graph、Harness、Sandbox、Session、Gateway 与 Observability；统一 Training Infra、Inference Infra、RL Infra 与 Agentic Infra。

**核心技术主线**　从模型逻辑计算到物理集群执行，从规则张量计算、条件模型计算、迭代状态计算、自适应推理计算到环境驱动任务计算，分析不同计算范式中的计算图、数据流、状态生命周期、执行循环、控制机制、分布式通信与资源组织，建立从单卡、超节点、千卡到万卡集群的统一计算认知。

**贯穿模型写作切入点**　以 LLMSys-50B Dense、LLMSys-500B-A40 MoE 及其多模态扩展为参考，构建单模型计算、10,240 卡训练、128 卡超节点、1,024 卡推理、10,240 卡 RL 资源池及数据中心级 Agent 执行的教学案例。统一分析模型计算、分布式执行、通信依赖、状态管理与资源组织。

#### 大模型计算抽象与数据流

- 从 Tensor、Model Execution、Model Orchestration 到 Task 的计算抽象。
- 从规则计算到条件计算、迭代计算、自适应计算与环境驱动计算。
- Graph、State、Loop、Control 的统一计算表达。
- Token、Latent、State 等信息表示与计算粒度。
- Dense 与 MoE 的计算路径差异。
- Weight、Activation、Gradient、Optimizer State、KV Cache、Recurrent State、Latent、Trajectory 和 Task State 的生命周期。
- 从逻辑计算图到物理分布式执行图。
- 从单卡、服务器、超节点到千卡与万卡集群。
- Scale-up、Scale-out 与拓扑感知资源映射。
- 模型数据流、分布式数据流与集合通信。

#### 大模型训练计算

- Forward、Loss、Backward、Gradient Synchronization 与 Parameter Update。
- Dense 与 MoE 的训练计算、参数容量与激活参数差异。
- FP8 Mixed Precision、计算精度、存储精度与通信精度。
- DP、TP、PP、EP、CP 与 FSDP / ZeRO 的计算组织。
- LLMSys 参考模型的万卡训练配置与并行映射。
- 超节点内紧耦合计算与跨超节点通信。
- Microbatch、Pipeline、Collective 与 Compute–Communication Overlap。
- Expert Imbalance、Straggler、Network Congestion 与数据供给。
- 大规模训练的 Checkpoint、故障恢复与可靠性。
- Training Infra 的计算资源组织。

#### 大模型生成与推理计算

- 自回归生成、Prefill、Decode 与 KV Cache。
- Linear Attention、Recurrent State 与混合架构状态计算。
- Diffusion / Flow Matching、Latent 与迭代生成。
- 世界模型的状态预测与环境交互。
- 多模态模型的 Encoder、Backbone、DiT 与 Media Decoder 多阶段组合计算。
- 超节点推理与 Wide Expert Parallelism。
- PD 分离：Prefill 与 Decode 的资源池、KV Transfer 和独立调度。
- AF 分离：Attention 与 FFN / Expert 的算子级资源解耦、Activation Transfer。
- EPD 分离、AE 分离与多阶段资源组织。
- 千卡推理集群的模型副本、资源池、Cache 与全局路由。
- PD、AF、Wide-EP 与异构资源池的组合部署。
- Test-Time Scaling、Sequential / Parallel Scaling、Verification 与动态计算预算。
- 不同生成和推理计算范式的统一对比。

#### 训练与推理融合计算

- 从离线数据学习到在线反馈学习。
- Rollout、Reward、Trajectory 与 Policy Update。
- Actor、Reward Model、Verifier、Reference Model 与 Critic 的计算负载。
- 数据闭环与权重闭环。
- Training Pool、Rollout Pool、Reward Pool 与 Environment Pool。
- 万卡 RL 集群中的资源组织与训练推理并行布局差异。
- Weight Synchronization、Weight Resharding 与 Policy Version。
- 同步、异步与流水线 RL 执行。
- Trajectory Staleness、队列积压与资源动态平衡。
- Agentic RL、Environment Scaling 与异构计算。
- RL Infra 的计算与资源组织。

#### 任务计算与基础设施

- 从单次模型调用到动态任务计算。
- Agent Loop、Task Graph、Environment 与反馈控制。
- Agent Harness、Sandbox、Context、Memory 与 Session。
- Model Gateway、Tool Gateway 与任务调度。
- 代码修复 Agent 的计算路径与动态任务图。
- 多模态 Agent 的跨资源池生成、理解与验证。
- 数据中心级 Agent 任务资源组织与异构调度。
- 模型级调度与任务级调度的区别。
- 持久状态、任务恢复与端到端 Observability。
- 统一 Training Infra、Inference Infra、RL Infra 与 Agentic Infra。
- 计算范式、计算规模、资源组织与系统目标的统一对比。

#### 本节小结

从逻辑模型计算、分布式执行到数据中心级任务计算，统一理解不同大模型计算范式中的计算图、数据流、状态生命周期、执行循环、通信依赖与资源组织。建立从单设备、超节点、千卡集群到万卡集群的大模型计算认知，为后续性能建模、硬件设计、编译优化、分布式训练、推理引擎与 Agentic Infra 奠定基础。
