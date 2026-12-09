<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.4 大模型性能建模

## 目录大纲

**大纲范围**　负载建模：FLOPs、Memory Footprint、Memory Access、Memory Traffic、Communication Volume、混合精度计算；性能建模：Arithmetic Intensity、Hierarchical Roofline、Memory Wall、Communication Wall、α-β Model、Critical Path、Amdahl's Law、Little's Law；训练指标：训练吞吐、MFU、HFU、Scaling Efficiency、Time-to-Quality、Rollout Throughput；推理指标：TTFT、TPOT、ITL、P99、Throughput–Interactivity、Goodput、Reasoning Performance；多模态与非自回归生成性能；Agent 任务成功率、任务成本、能效与 TCO；端到端性能诊断、仿真校准与优化收益验证。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为统一研究对象，采用 FP8 混合精度训练基准，同时考虑 BF16、MXFP8 与 FP4。建立计算量、显存容量、实际访存量、通信量的统一核算方法，通过多精度 Roofline、通信延迟、集群扩展、Time-to-Quality、推理 Goodput 与 Agent 任务成本仿真，形成从硬件资源到模型有效产出的完整性能建模体系。

**一个大模型系统需要完成多少有效计算、搬运多少数据、消耗多少时间和资源，最终以什么成本产生满足质量要求的有效结果？**

![从模型工作量、资源约束到有效产出的五个性能问题](images/ScreenShot_2026-12-06_151751_641@2x.png)

这个问题可以统一 Dense、MoE、多模态、Diffusion、世界模型以及 Agent 系统。

### 大模型计算负载建模

分别核算张量驻留容量、逻辑访问量和设备间传输量，并分开计算模型Backbone与混合精度开销。

模型需要多少计算、存储和数据搬运。

#### FLOPs 与混合精度计算

#### Memory Footprint 与 Memory Traffic

#### Communication Volume

### 大模型系统性能建模

把关键路径、通信重叠与排队放入同一个端到端时延模型。

硬件与系统能够以多快的速度执行负载。

#### Arithmetic Intensity 与 Roofline

#### 多级存储与 Memory Wall

#### Communication Wall 与 α-β Model

#### Critical Path、并行重叠与排队模型

### 训练与后训练性能指标

用 Time-to-Quality 与有效训练时间联系模型质量、训练吞吐和集群资源利用。

训练效率及达到目标能力的成本。

#### MFU、HFU 与训练吞吐

#### Scaling Efficiency 与集群有效训练时间

#### 混合精度训练与 Time-to-Quality

#### RL Rollout 与后训练系统性能

### 推理与生成性能指标

对照 Prefill 和 Decode，从首 Token、相邻 Token 和尾延迟推到服务 Goodput。

生成效率、响应延迟与服务质量。

#### TTFT、TPOT、ITL 与尾延迟

#### Throughput–Interactivity 与 Goodput

#### Reasoning 与 Test-Time Scaling

#### 多模态、Diffusion 与世界模型生成性能

### Agent 性能、能效与成本

以任务成功率、时延和单位成功任务成本连接模型执行、工具等待、能耗和 TCO。

完成有效任务所消耗的资源。

#### Task Success、Task Latency 与 Task Goodput

#### Energy-to-Quality 与有效产出能效

#### Cost per Token、Cost per Task 与 TCO

### 大模型性能测量与诊断

从使用场景确定主指标与测量边界，用同口径的对照实验和执行证据定位问题，并以有效产出验证优化收益。

#### 性能指标与测量方法

#### 性能测试与对比条件

#### 性能指标的联合解读

### 总结与思考

用一段正文和一张指标总图收束到质量与服务要求下的有效产出。

### 定稿配图调整记录

图号按修订前的网页编号记录。沿用本节已有的原创 draw.io 源稿。

| 原图 | 文件 | 定稿位置与用途 |
| --- | --- | --- |
| 16 | `performance-diagnostic-workflow` | 更新后放在第 6 节，给出从选指标到同口径复测的工程流程 |
| 17、18 | `performance-modeling-levels`、`performance-measurement-levels` | 退出正文，继续以五类性能数据表说明证据口径 |
| 19 | `performance-dense-decode-trace` | 移至 2.1，用单步时间线解释访存限制 |
| 20 | `performance-moe-rank-trace` | 移至 2.2，用各 Rank 时间线解释负载不均与同步等待 |
| 21、22 | `performance-framework-equations`、`performance-section-roadmap` | 退出正文，公式仍在对应小节中 |
| 23 | `performance-framework` | 更新后放在第 7 节，按工作负载汇总核心指标并归结到有效产出、能效与成本 |

## 面向 2028 年，哪些指标需要更新？

### 首先更新计算精度的基准

我赞成将 **FP8 作为全书大模型训练的主要性能建模基准**，但不能直接定义为所有大模型训练都使用 FP8。

截至 2026 年 12 月，低精度训练已经进一步发展到 MXFP8、NVFP4 和 MXFP4。2026 年的 NVIDIA Transformer Engine 已经支持多种低精度训练方案，FP4 也开始进入大规模模型训练的工程验证阶段。不过，低精度 GEMM 并不意味着整个训练过程都采用相同精度。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

Transformer Engine 2.21.0+2

因此，建议全书采用以下精度基准。

| 数值精度          | 在 LLMSys 中的定位      |
| ------------- | ------------------ |
| FP32          | 高精度累加、部分优化器状态和数值参考 |
| BF16          | 混合精度训练、高精度对照、敏感算子  |
| FP16          | 兼容性介绍，不再作为主要训练性能基准 |
| FP8           | **主要训练性能建模基准**     |
| MXFP8         | 新一代细粒度缩放训练方案       |
| NVFP4 / MXFP4 | 超低精度训练与推理的重要演进方向   |
| W8A8          | 推理量化性能基准之一         |
| W4A8 / W4A16  | 权重量化、访存优化与端侧推理     |
| W4A4          | 支持原生低精度计算的推理硬件方案   |

这里最需要建立的认知是：**计算精度、权重存储精度、激活精度、累加精度、通信精度和 KV Cache 精度是不同的变量。**

例如：

#### FP8 混合精度训练中的数据精度分布

![FP8 混合精度训练中的主权重、激活、通信和优化器状态](images/ScreenShot_2026-12-06_191332_054@2x.png)

示意图：具体精度组合取决于训练框架、硬件和数值稳定性要求，并非固定配方。

FP8 到 FP4 的发展还会引出一个非常重要的系统问题：计算峰值增长快于显存与互联带宽增长，使得 Memory Wall 和 Communication Wall 更加突出。

这应该融入性能建模，而不是单独增加一节量化算法。

### 指标的保留、弱化与新增

不应该因为一个指标出现得早，就认为它已经过时。Roofline、Little's Law 等基础模型，在低精度计算和大规模 Agent 系统中反而更重要。

| 指标或模型                      | 建议      | 原因                   |
| -------------------------- | ------- | -------------------- |
| FLOPs / FLOP/s             | 核心保留    | 计算工作量与计算速率           |
| Arithmetic Intensity       | 核心保留    | 判断计算与访存瓶颈            |
| Roofline                   | 重点扩展    | 增加低精度、多级存储与通信约束      |
| α-β Model                  | 保留      | 网络通信延迟和带宽建模          |
| Amdahl's Law               | 弱化      | 用于解释局部优化的收益上限        |
| Little's Law               | 保留      | 在线推理、排队与资源池建模        |
| MFU                        | 重点保留    | 大模型训练效率的核心指标         |
| HFU                        | 辅助介绍    | 重计算及额外计算的诊断指标        |
| GPU Utilization            | 降级为诊断指标 | GPU Busy 不等于有效计算效率   |
| TOPS                       | 降级      | 不能单独代表大模型实际性能        |
| Samples/s                  | 按场景保留   | 对图像、视频、扩散模型仍然有意义     |
| Perplexity、Accuracy        | 不独立展开   | 作为质量约束，由模型评测章节负责     |
| TTFT、TPOT、ITL              | 核心保留    | 用户体验和生成延迟            |
| Goodput                    | 重点扩展    | 有服务质量约束的有效吞吐         |
| Tokens/s/GPU               | 新增强调    | 单位计算资源的推理产出          |
| Tokens/s/User              | 新增强调    | 用户交互体验               |
| Time-to-Quality            | 新增强调    | 衡量达到目标能力的完整训练成本      |
| Rollout Throughput         | 新增      | RL 与 Agentic RL 系统性能 |
| Time to First Answer Token | 新增      | 区分思考过程与正式回答          |
| Task Goodput               | 新增      | 质量与时间约束下的 Agent 任务吞吐 |
| Cost per Successful Task   | 新增      | 评价 Agent 的真实经济性      |
| RTF / RTFx                 | 新增      | 音频、语音与视频生成性能         |
| Tokens/J、Tasks/kWh         | 新增强调    | 有效产出与能源消耗            |

这里的「新增」指相对于你当前的章节大纲新增，并不意味着这些指标全部是在 2026 年首次提出。

尤其值得关注的是，2026 年 11 月的 MLPerf Training v6.1 已经将大模型后训练纳入基准体系，涉及 Agentic RL、轨迹生成、模型权重同步以及训练与推理资源的协同，其评价目标是达到规定任务质量所需的端到端时间。

[image](https://www.google.com/s2/favicons?domain=https://mlcommons.org\&sz=32)

MLCommons+2

这说明仅依靠传统预训练的 MFU 和 Tokens/s，已经不足以评价完整的大模型训练系统。

## 技术主线

图 1：1.4 章节技术主线，从资源需求建模到端到端系统分析。

![1.4 章节技术主线，从资源需求建模到端到端系统分析](images/ScreenShot_2026-12-06_152352_794@2x.png)

## 各小节详细写作安排

### 大模型计算负载建模

![50B Dense 的 FFN 与 500B-A40 MoE 的专家路由](images/ScreenShot_2026-12-06_151831_524@2x.png)

这一部分需要从基本的 Tensor 计算入手，建立全书统一的计算口径。

建议包含四个核心知识点：计算工作量、存储容量、数据搬运量、通信工作量。

#### FLOPs 与计算工作量

首先明确三个经常被混淆的概念。

| 概念     | 单位     | 含义            |
| ------ | ------ | ------------- |
| FLOPs  | FLOP   | 完成任务需要的浮点运算次数 |
| FLOP/s | FLOP/s | 单位时间完成的浮点运算次数 |
| MACs   | MAC    | 乘加操作次数        |

对于矩阵乘法：

\\[ C\_{M\times N}=A\_{M\times K}B\_{K\times N} \\]

其计算量为：

\\[ F\_{\mathrm{GEMM}}\approx 2MNK \\]

然后逐渐扩展到大模型的计算量。

\\[ F\_{\mathrm{forward}}\approx 2P\_{\mathrm{active}}T \\]

\\[ F\_{\mathrm{training}}\approx 6P\_{\mathrm{active}}T \\]

其中 \\(P\_{\mathrm{active}}\\) 为参与计算的有效参数量，\\(T\\) 为处理的 token 数量。

但是必须说明，传统 \\(6PT\\) 只是一阶近似，不能直接作为所有大模型的精确 FLOPs 公式。

尤其是面向 2028 年的模型，需要单独考虑：

- N-gram Embedding、普通 Embedding 等非 GEMM 参数。
- MoE 激活专家与共享专家计算。
- 长上下文 Attention 的序列长度相关计算。
- Linear Attention、State Space 与混合架构。
- 多模态 Encoder、Projector、DiT Backbone。
- MTP、Activation Recompute 等额外执行量。

建议将模型固有计算量和实际执行计算量区分开：

\\[ F\_{\mathrm{executed}} = F\_{\mathrm{model}} + F\_{\mathrm{recompute}} + F\_{\mathrm{extra}} \\]

后续 MFU、HFU 的区别就自然建立起来了。

**2. Memory Footprint 与 Memory Traffic**

我认为这是原大纲中特别需要强化的内容。

**显存占用量与显存访问量不是同一个概念。**

例如一个 500B-A40 MoE 模型，虽然每个 token 只激活部分参数，但是所有专家权重仍然需要驻留在某一级存储系统中，或付出动态加载的成本。

在 1.6 的参考大模型尚未确定详细张量配置之前，可以先使用纯参数规模进行理想化估算：

#### 不同精度下的模型纯权重容量

单位：GB，采用十进制容量，不含量化元数据与运行时开销。

![Dense 和 MoE 不同权重精度下的理想权重容量](images/ScreenShot_2026-12-06_191359_600@2x.png)

| 模型                  | FP8 理想总权重 | FP8 实际激活参数对应容量 |
| ------------------- | --------- | -------------- |
| LLMSys-50B Dense    | 50 GB     | 50 GB          |
| LLMSys-500B-A40 MoE | 500 GB    | 40 GB          |

需要特别强调，MoE 的 40 GB 是实际激活参数对应的字节量，不等于实际每 token HBM 读取量。实际访存还受到 Embedding 查表、Batch 专家复用、缓存、专家分布及量化元数据的影响。

训练显存则统一表示为：

\\[ M\_{\mathrm{train}} = M_W+M_G+M_O+M_A+M\_{\mathrm{temp}} \\]

分别对应参数、梯度、优化器状态、激活和临时 Buffer。

推理显存表示为：

\\[ M\_{\mathrm{infer}} = M_W+M\_{\mathrm{KV}}+M\_{\mathrm{state}} +M\_{\mathrm{workspace}} \\]

不再沿用「每参数固定占用 16 Bytes」之类的单一训练显存估算方式，因为混合精度、优化器实现和参数分片策略已经发生很大变化。

**3. Communication Volume**

需要把通信量也视为模型执行过程中必须完成的工作量，而不只是一个时间开销。

建立四类基础通信语义。

| 通信类型          | 大模型中的典型用途                |
| ------------- | ------------------------ |
| AllReduce     | DP 梯度同步、TP 中间结果归约        |
| AllGather     | 参数分片恢复、TP 张量收集           |
| ReduceScatter | 分片梯度归约                   |
| All-to-All    | MoE 专家路由和 Token Dispatch |

此外补充新一代系统中的数据传输：

- Prefill–Decode 分离中的 KV Cache Transfer。
- Attention–FFN 分离中的激活传输。
- RL Training–Rollout 之间的权重同步。
- 多模态 Encoder 与生成模型之间的特征传输。
- CPU、GPU、NPU 和远程存储之间的异构数据搬运。

本节只建立通信字节量的计算口径，具体集合通信算法留给第 11 章。

### 大模型系统性能建模

这是整节的理论核心。建议将 Roofline 从传统的单芯片模型扩展为面向大模型系统的多资源性能模型。

**1. Arithmetic Intensity 与 Roofline**

算术强度：

\\[ I=\frac{F}{D} \\]

其中 \\(F\\) 为计算量，\\(D\\) 为指定存储层的数据访问字节量。

Roofline 性能上限：

\\[ P\_{\mathrm{attainable}} = \min(P\_{\mathrm{peak}},B\_{\mathrm{mem}}I) \\]

计算与访存的分界点：

\\[ I\_{\mathrm{ridge}} = \frac{P\_{\mathrm{peak}}}{B\_{\mathrm{mem}}} \\]

在混合精度训练中，必须把峰值算力和执行精度匹配起来，不能使用 BF16 实际计算性能除以 FP8 理论峰值，再与其他系统的 MFU 直接比较。

#### 建议仿真一：低精度 Roofline 与 Memory Wall

下面是一个可以直接调节的参数化仿真，不使用虚构的实测性能。默认值是教学用假设硬件，不对应具体芯片规格。

#### 低精度计算 Roofline 仿真

固定 GEMM 的 K=N=8192，M 随 Batch 调节，输入输出激活按 BF16 估算。

![低精度 GEMM 的算术强度和 Roofline 上限](images/ScreenShot_2026-12-06_191423_948@2x.png)

这个仿真可以帮助读者理解三个非常重要的现象。

第一，降低权重精度能够减少访存、提高 Arithmetic Intensity；第二，提升峰值算力会提高 Ridge Point，不一定提升 Memory Bound 算子的性能；第三，增大 Batch 能够实现权重复用，但也会带来更多激活、KV Cache 和调度压力。

这比单纯介绍 Roofline 的定义更有价值。

**2. Hierarchical Roofline**

传统 Roofline 往往只考虑 HBM，但是现代大模型芯片具有多级存储和互联结构。

图 2：从片上存储到远程存储的多级数据访问路径。

![从片上存储到远程存储的多级数据访问路径](images/ScreenShot_2026-12-06_191434_971@2x.png)

对不同的存储层分别定义算术强度：

\\[ I_i=\frac{F}{D_i} \\]

性能上限可进一步表示为：

\\[ P\leq \min \left( P\_{\mathrm{peak}}, B\_{\mathrm{L2}}I\_{\mathrm{L2}}, B\_{\mathrm{HBM}}I\_{\mathrm{HBM}}, B\_{\mathrm{link}}I\_{\mathrm{link}} \right) \\]

这里是带宽约束下的简化上限，还没有充分考虑通信启动延迟、拓扑竞争与执行依赖。

这套方法也能够适配存算 NPU、片上大 SRAM 架构以及异构集群，而不是只适配传统 GPU。

**3. Communication Wall 与 α-β Model**

建议将 Memory Wall 扩展成三类主要资源瓶颈：

| 瓶颈                 | 典型场景                       |
| ------------------ | -------------------------- |
| Compute Wall       | 大 Batch GEMM、Prefill、DiT   |
| Memory Wall        | 小 Batch Decode、长上下文 KV 读取  |
| Communication Wall | MoE All-to-All、跨节点 TP、权重同步 |

基础通信模型：

\\[ T\_{\mathrm{comm}}=\alpha+\frac{D}{B\_{\mathrm{eff}}} \\]

对于集合通信，可以进一步表示为：

\\[ T\_{\mathrm{collective}} \approx n\_{\mathrm{step}}\alpha+ \frac{D\_{\mathrm{rank}}}{B\_{\mathrm{eff}}} \\]

这里需要明确每个 Rank 的发送字节数、通信阶段数、拓扑及有效带宽。

建议修改原大纲中的「给 all-to-all 画一张 Roofline」，因为单独的 All-to-All 没有天然的有意义浮点计算量作为 Roofline 的纵轴。

更合适的是画 **消息大小—通信延迟曲线**，以及 **MoE 专家计算—通信联合性能模型**。

#### 通信延迟 α-β Model 仿真

![启动延迟与带宽决定消息通信时延](images/ScreenShot_2026-12-06_191446_280@2x.png)

单阶段通信模型，不包含多 Rank 竞争、拥塞和拓扑开销。

#### 并行执行、Critical Path 与排队模型

传统性能估算经常简单地写成：

\\[ T=T\_{\mathrm{compute}}+T\_{\mathrm{memory}}+ T\_{\mathrm{comm}} \\]

实际上，计算、访存与通信可以部分重叠，因此真正的执行时间取决于资源约束下的关键路径。

![计算与传输 DAG 的关键路径教学例子](images/ScreenShot_2026-12-06_151937_999@2x.png)

图 3：异步执行与计算通信重叠示意，非实测时间线。

![异步执行与计算通信重叠示意，非实测时间线](images/ScreenShot_2026-12-06_191456_904@2x.png)

然后补充两个经典模型即可。

Amdahl's Law，用于分析局部算子优化的整体收益：

\\[ S=\frac{1}{(1-p)+p/s} \\]

![局部可并行比例与集群规模对扩展加速的影响](images/ScreenShot_2026-12-06_151953_797@2x.png)

Little's Law，用于分析在线推理、Agent 请求和资源池：

\\[ L=\lambda W \\]

其中 \\(L\\) 为系统内平均任务数，\\(\lambda\\) 为稳定状态下的有效任务到达率，\\(W\\) 为平均停留时间。

不建议在这里展开完整的排队论，而是用它解释并发度、吞吐和延迟之间的关系，为后续推理调度章节建立基础。

### 训练与后训练性能指标

我建议改变传统写法，不再仅仅介绍 MFU、HFU、Scaling Efficiency，而是按照大模型训练的不同阶段建立评价体系。

#### 预训练性能指标

| 核心指标                          | 单位            | 主要用途               |
| ----------------------------- | ------------- | ------------------ |
| Training Throughput           | Tokens/s      | 集群整体训练速度           |
| Throughput per Accelerator    | Tokens/s/Chip | 单位硬件训练产出           |
| Step Time                     | ms/step       | 单次训练迭代耗时           |
| MFU                           | %             | 模型有效计算效率           |
| HFU                           | %             | 实际计算执行效率           |
| Scaling Efficiency            | %             | 集群扩展效率             |
| Time-to-Quality               | Hours         | 达到目标能力的训练时间        |
| Compute Budget                | FLOPs         | 总计算预算              |
| Effective Training Throughput | Tokens/s      | 扣除无效工作后的训练产出，需定义口径 |

MFU 的基本定义为：

\\[ \mathrm{MFU}= \frac{F\_{\mathrm{model}}} {N\_{\mathrm{device}}P\_{\mathrm{peak}}T\_{\mathrm{step}}} \\]

HFU 的基本定义为：

\\[ \mathrm{HFU}= \frac{F\_{\mathrm{executed}}} {N\_{\mathrm{device}}P\_{\mathrm{peak}}T\_{\mathrm{step}}} \\]

在统一峰值算力口径下，HFU 可能因为 Activation Recompute 等额外计算而高于 MFU。

对于混合 FP8、BF16、FP4 的训练系统，建议额外引入一个辅助分析模型：

\\[ T\_{\mathrm{ideal,compute}} = \sum_d\frac{F_d}{NP_d} \\]

\\[ \eta\_{\mathrm{compute,mixed}} = \frac{T\_{\mathrm{ideal,compute}}}{T\_{\mathrm{step}}} \\]

其中 \\(d\\) 代表不同计算精度。该公式是本书可以定义的混合精度计算效率估算方式，不是已经统一的行业 MFU 标准；它需要按照实际算子类别与硬件峰值匹配，并假设相应计算共享计算资源。

这样就不会出现 FP8、FP4 训练时代，使用单一精度峰值算力导致的效率比较失真。

#### Scaling Efficiency 与集群有效训练时间

建议保留 Strong Scaling 和 Weak Scaling，但不需要深入 HPC 历史背景。

对于固定训练负载的 Strong Scaling：

\\[ E\_{\mathrm{scale}} = \frac{X(N)}{X(N_0)} \frac{N_0}{N} \\]

其中 \\(X(N)\\) 为使用 \\(N\\) 个NPU时的训练吞吐。

还需要区分：

| 时间口径                 | 包含内容                     |
| -------------------- | ------------------------ |
| Kernel Time          | 算子实际执行时间                 |
| Step Time            | 单步训练完整时间                 |
| Active Training Time | 正常训练期间的时间                |
| Wall-clock Time      | 包含故障、恢复、Checkpoint 等完整时间 |

规模越大，Checkpoint、Straggler、硬件故障和任务恢复越不能忽略。因此，真正有价值的指标是端到端 Time-to-Quality，而不仅是某个稳定训练窗口内的 MFU。

#### Time-to-Quality 与低精度训练

这一部分建议重点新增。

FP4 的训练吞吐即使比 FP8 更高，也不一定意味着能够更快地训练出相同能力的模型。

\\[ T\_{\mathrm{quality}}= \frac{D\_{\mathrm{required}}(Q^\*)} {X\_{\mathrm{effective}}} \\]

其中 \\(D\_{\mathrm{required}}(Q^\*)\\) 表示达到质量目标 \\(Q^\*\\) 所需的训练数据量。

2026 年关于 MXFP4 训练的研究已经指出，不同 GEMM 的低精度量化对收敛的影响存在明显差异，特别是 Wgrad 的精度可能影响达到相同训练目标所需的数据量。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

这就非常适合用仿真说明低精度训练的真实收益。

#### FP8 与 FP4 的 Time-to-Quality 仿真

假设 FP8 为基线，达到固定质量目标需要 100 个归一化时间单位。

FP4 端到端训练吞吐加速比

1.60×

达到相同质量所需额外 Token

15%

FP8

100.0

FP4

71.9

相同质量下实际加速比

**1.39×**

训练时间变化

**-28.1%**

当额外 Token 比例超过 60% 时，低精度训练在此简化模型中不再具有时间优势。该仿真不代表任何具体模型的收敛实验。

这能够把数值精度、模型收敛与系统性能三个问题联系在一起。

#### RL 与 Agentic RL 后训练指标

这是原大纲中最明显的缺失之一。

现代大模型后训练不仅仅包含 Forward、Backward 和 Optimizer Step，还包含大量的推理生成、奖励评估和环境交互。

图 4：后训练系统需要同时评价训练、推理、奖励与环境执行效率。

![后训练系统需要同时评价训练、推理、奖励与环境执行效率](images/ScreenShot_2026-12-06_191656_496@2x.png)

建议增加以下指标。

| 指标                             | 衡量内容                   |
| ------------------------------ | ---------------------- |
| Rollout Tokens/s               | 策略模型生成速度               |
| Trajectories/s                 | 单位时间生成的完整轨迹数           |
| Valid Trajectory Rate          | 可用于训练的轨迹占比             |
| Effective Sample Throughput    | 筛选后可用于学习的样本吞吐          |
| Reward Evaluation Throughput   | 奖励模型或验证器处理速度           |
| Weight Synchronization Latency | 训练模型向生成模型同步权重的耗时       |
| Policy Staleness               | Rollout 策略与当前训练策略的版本差异 |
| Environment Wait Time          | Agent 外部环境等待时间         |
| Rollout/Training Balance       | 生成与训练资源之间的供需平衡         |
| Time-to-Quality                | 达到目标奖励或任务能力的完整时间       |

其中部分指标尚没有统一行业命名，需要在书中明确数学定义，不能直接宣称为标准。

实际开源 RL 框架 verl 已经提供 Rollout、Actor Training、Reference Model 等阶段的计时，以及策略分布差异和有效样本量等诊断指标。

[image](https://www.google.com/s2/favicons?domain=https://verl.readthedocs.io\&sz=32)

verl documentation+1

这里只讲性能指标，不展开 GRPO、GSPO、Reward Hacking 和策略优化的算法原理，避免与第 3 章重复。

### 推理与生成性能指标

因为现在的大模型推理已经从单轮自回归生成，演进到 Reasoning、多模态理解、视频生成和 Agent 调用，单纯 Tokens/s 的覆盖范围已经不够。

#### 自回归模型推理指标

先建立完整的请求时间线。

图 5：简化的单请求时间线，首 Token 在 Prefill 结束时产出；实际实现可能包含额外采样与传输。

![简化的单请求时间线，首 Token 在 Prefill 结束时产出；实际实现可能包含额外采样与传输](images/ScreenShot_2026-12-06_191709_820@2x.png)

| 指标                  | 定义与作用                   |
| ------------------- | ----------------------- |
| TTFT                | 请求开始到第一个输出 Token        |
| TPOT                | 首 Token 之后的平均每 Token 耗时 |
| ITL                 | 相邻输出 Token 之间的实际间隔      |
| E2E Latency         | 请求提交至输出完成的总时间           |
| Request Throughput  | Requests/s              |
| Input Throughput    | Input Tokens/s          |
| Output Throughput   | Output Tokens/s         |
| Interactivity       | Output Tokens/s/User    |
| Resource Efficiency | Output Tokens/s/GPU     |
| P50、P95、P99         | 延迟分布及尾延迟                |
| SLO Attainment      | 满足服务质量约束的请求比例           |
| Goodput             | 单位时间满足服务质量约束的有效请求数      |

其中：

\\[ \mathrm{TPOT}= \frac{T\_{\mathrm{E2E}}-T\_{\mathrm{TTFT}}} {N\_{\mathrm{output}}-1} \\]

需要明确 TPOT 是平均值，ITL 是逐 Token 的时间间隔，两者不能完全替代。

#### Throughput–Interactivity–Goodput

我认为这是现代大模型推理性能评价中最值得强调的关系。

过去评价一个推理引擎，往往只看整体吞吐。但实际系统需要同时考虑：

- 服务商希望单位 GPU 产生更多 Token。
- 用户希望自己的生成速度足够快。
- 调度系统需要满足 TTFT、TPOT 和尾延迟约束。

vLLM 的 Speculators 性能分析文档已经将 Throughput–Interactivity 曲线用于评价推测 Decode在不同负载下的生产收益，而不是仅报告峰值吞吐。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

Speculators Docs

Goodput 可以定义为：

\\[ G\_{\mathrm{req}}= \frac{\sum_i \mathbf{1}[\mathrm{SLO}\_i]} {T\_{\mathrm{window}}} \\]

进一步可以定义满足 SLO 的输出 Token 吞吐：

\\[ G\_{\mathrm{token}}= \frac{\sum_i N_i \mathbf{1}[\mathrm{SLO}\_i]} {T\_{\mathrm{window}}} \\]

两种 Goodput 的单位不同，后者应明确称为 Token Goodput，避免与业界常用的 Requests/s 定义混淆。AIPerf 等工具通常采用满足指定 SLO 的请求数来定义请求 Goodput。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA AIPerf Documentation

#### 建议仿真：并发度、交互速度和有效吞吐

![低、中、高并发下的资源利用与排队](images/ScreenShot_2026-12-06_152007_208@2x.png)

下面用一个简化的 M/G/1 排队模型演示请求负载与等待时间的关系。它不是 Continuous Batching 推理引擎的精确模型，但适合建立排队和尾延迟的基础认知。

#### 负载率与排队延迟仿真

![单服务台模型中负载率与排队延迟的关系](images/ScreenShot_2026-12-06_191724_284@2x.png)

假设 Poisson 到达、独立服务时间、单服务台及 FCFS 调度。不直接估计 P99 和请求 Goodput，后两者需要完整延迟分布。

正文配套的 Python 仿真可以进一步实现 Continuous Batching 的离散事件模拟，从而真正生成：

| 仿真曲线    | X 轴           | Y 轴            |
| ------- | ------------- | -------------- |
| 吞吐–交互曲线 | Tokens/s/User | Tokens/s/GPU   |
| 负载–延迟曲线 | Request Rate  | TTFT P99       |
| 有效吞吐曲线  | Request Rate  | Goodput        |
| 容量压力曲线  | Concurrency   | KV Cache Usage |

这些曲线应该来自可执行仿真或真实压测数据，不建议直接绘制假想的趋势曲线作为实验结论。

**3. Reasoning Model 与 Test-Time Scaling**

传统 TTFT 对于 Reasoning Model 已经不完全够用了。

例如模型可能很快输出第一个思考 Token，却需要很长时间才能生成用户真正关心的答案。

![首个生成 Token 与首个答案 Token 的延迟区别](images/ScreenShot_2026-12-06_152235_609@2x.png)

建议引入以下指标：

| 指标                           | 作用                       |
| ---------------------------- | ------------------------ |
| Reasoning Tokens per Request | 思考过程的 Token 消耗           |
| Time to First Answer Token   | 用户看到正式答案前的等待时间           |
| Total Inference Tokens       | 输入、推理、输出 Token 的分类统计     |
| Reasoning Token Ratio        | 推理 Token 占全部生成 Token 的比例 |
| Cost per Correct Answer      | 获得正确答案的平均成本              |
| Quality–Compute Curve        | 不同推理预算下的能力变化             |

AIPerf 的指标体系已经开始明确区分 Reasoning Token 和第一个非 Reasoning Token 的时间。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA AIPerf Documentation

需要注意，如果服务端没有暴露内部推理 Token，客户端不能凭空得到精确的 Reasoning Token 数量，应明确指标的可观测性。

另外建议简要加入推测 Decode的 Acceptance Rate、Accepted Tokens per Verification Step，以及 Prefix Cache 的 Token-level Hit Rate、实际节省的 Prefill 计算量。

这些属于推理优化的辅助性能指标，算法原理留到第 14 章展开。

#### 多模态、Diffusion 与世界模型的生成指标

这里不能简单把所有模型都换算成 Tokens/s。

例如视频扩散模型一次 Denoising Step 可能并行处理大量时空 Latent，而不是每次生成一个 Token。

![自回归、多模态、扩散和世界模型的不同性能指标](images/ScreenShot_2026-12-06_152223_148@2x.png)

**自回归生成**

Token-by-Token

Tokens/s、TTFT、TPOT

**Diffusion / Flow**

Iterative Generation

Step Latency、NFE、Images/s

**多模态理解**

Encode + Fusion + Decode

Encoder Latency、视觉 Token、E2E

**视频与世界模型**

Spatiotemporal Prediction

RTF、Frames/s、Prediction Latency

具体指标建议如下。

| 模型类型             | 核心系统性能指标                           | 必须固定的比较条件        |
| ---------------- | ---------------------------------- | ---------------- |
| VLM              | Encoder Latency、TTFT、Tokens/s      | 图像分辨率、视觉 Token 数 |
| Diffusion / Flow | Images/s、Latency/Image、NFE         | 分辨率、采样器、质量       |
| 视频生成             | Generation Latency、RTF、Videos/s    | 分辨率、帧率、视频长度      |
| 语音识别             | RTF、Streaming Latency              | 音频长度、识别质量        |
| 语音生成             | Time to First Audio、RTFx           | 音频长度、采样率、质量      |
| 世界模型             | Prediction Latency、Rollout Steps/s | 预测长度、环境与预测质量     |
| VLA              | Action Latency、Control Frequency   | 控制周期、硬件与任务成功率    |

其中扩散模型尤其需要区分 Denoising Steps 和 NFE（Number of Function Evaluations），因为不同采样器每一步调用模型的次数可能不同。

对于音视频：

\\[ \mathrm{RTF}= \frac{T\_{\mathrm{processing}}} {T\_{\mathrm{media}}} \\]

\\[ \mathrm{RTFx}= \frac{T\_{\mathrm{media}}} {T\_{\mathrm{processing}}} \\]

RTF 小于 1 代表处理速度快于媒体的实际播放速度。

这部分不需要深入多模态模型结构和 Diffusion 原理，而是建立对应工作负载的计量单位。具体结构留在第 2 章，系统执行方式留到第 14 章。

### Agent 性能、能效与成本

建议将这一部分作为整节评价体系的进一步抽象：从算子执行效率上升到最终任务产出效率。

#### 从 Token 到 Task 的性能度量

Agent 系统不能简单地用 Tokens/s 来评价。

因为一个 Agent 可能调用多个模型、执行多个工具，发生多轮推理、验证和重试，还可能包含并行的子 Agent。

图 6：Agent 的实际性能取决于整个任务执行图，而不仅仅是 Backbone 的推理效率。

![Agent 的实际性能取决于整个任务执行图，而不仅仅是 Backbone 的推理效率](images/ScreenShot_2026-12-06_191803_276@2x.png)

建议将 Agent 系统指标分成三个层次。

| 层次 | 评价指标                                              |
| -- | ------------------------------------------------- |
| 质量 | Task Success Rate、Task Completion Rate            |
| 性能 | Task Latency、Task Throughput、Task Goodput         |
| 资源 | Tokens/Task、Tool Calls/Task、Cost/Task、Energy/Task |

此外，Retry Rate、Tool Failure Rate、Agent Step Count、重复计算比例等可以作为辅助诊断指标。

其中，最有意义的是单位成功任务的平均成本。

\\[ C\_{\mathrm{success}} = \frac{\sum\_{i=1}^{N}C_i} {\sum\_{i=1}^{N}\mathbf{1}[\mathrm{Success}\_i]} \\]

这个指标需要将失败任务、重试、无效推理的成本都纳入分子，而不能只统计成功任务的平均成本。

Agent Task Goodput 可以在本书中定义为：

\\[ G\_{\mathrm{task}}= \frac{N\_{\mathrm{success\\;\cap\\;SLO}}} {T\_{\mathrm{window}}} \\]

即单位时间内完成且满足服务质量约束的任务数。

#### 建议仿真：小模型一定比大模型更便宜吗？

#### Cost per Successful Task

教学假设：两类模型执行相同任务集，成本包含完整单次尝试的模型及工具费用。

**50B Dense**

平均每次任务尝试成本

$0.10

任务成功率

40%

**500B-A40 MoE**

平均每次任务尝试成本

$0.20

任务成功率

90%

每个成功任务的归一化成本

50B Dense

**$0.250**

500B-A40 MoE

**$0.222**

当前假设下，**500B-A40 MoE** 的每成功任务成本低 11.1%。

这个例子能够解释为什么更低的 Token 单价不一定带来更低的任务成本，以及为什么 Agent 场景下模型能力与系统效率必须联合评价。

以上成功率不是参考大模型的实测能力，也不是对两类模型的能力预测。

#### 能效指标

传统芯片评价主要使用 TOPS/W 或 FLOP/s/W，但是对完整的大模型系统来说，这只是一类硬件能力指标。

建议建立三级能效评价体系。

图 7：从硬件计算能效到有效任务能效。

![从硬件计算能效到有效任务能效](images/ScreenShot_2026-12-06_191817_136@2x.png)

能耗定义为：

\\[ E=\int_0^T P(t)\\,dt \\]

对 LLM ：

\\[ \eta\_{\mathrm{token}} = \frac{N\_{\mathrm{output}}}{E} \\]

对 Agent：

\\[ \eta\_{\mathrm{task}} = \frac{N\_{\mathrm{success}}}{E} \\]

还可以引入 Energy-to-Quality，即训练达到目标能力所消耗的总能量。

这里需要明确测量边界：芯片功耗、整机功耗、集群 IT 功耗，以及包含制冷等基础设施的总能耗，不能混合比较。

**3. Cost per Token 与 TCO**

建议不要将这一节写成数据中心财务分析，而是聚焦资源消耗如何转换为有效产出成本。

\\[ C\_{\mathrm{total}} = C\_{\mathrm{hardware}} +C\_{\mathrm{energy}} +C\_{\mathrm{network}} +C\_{\mathrm{storage}} +C\_{\mathrm{operation}} \\]

各成本项应按照相同时间范围核算，并避免租赁价格与硬件折旧、电费的重复计入。

对于推理服务：

\\[ C\_{\mathrm{1MToken}}= \frac{C\_{\mathrm{total}}} {N\_{\mathrm{output}}}\times10^6 \\]

进一步考虑 SLO：

\\[ C\_{\mathrm{1MGoodToken}}= \frac{C\_{\mathrm{total}}} {N\_{\mathrm{SLO\text{-}qualified}}}\times10^6 \\]

建议全书后续将以下指标作为系统优化的最终目标。

| 工作负载      | 最终经济性指标                         |
| --------- | ------------------------------- |
| 预训练       | Cost-to-Quality                 |
| 后训练       | Cost-to-Target-Reward / Quality |
| LLM 推理    | Cost per Million Output Tokens  |
| Reasoning | Cost per Correct Answer         |
| 视频生成      | Cost per Qualified Video        |
| Agent     | Cost per Successful Task        |

这样，整个 LLMSys 的性能评价就不局限于 GPU 利用率，而是最终落实到大模型系统的实际有效产出。

### 端到端性能分析与诊断

最后一部分建议保留你原来的整体思路，但是不要写成 Nsight、Profiler 的工具使用教程。

应该建立一套能够贯穿全书的性能分析方法论。

图 8：全书统一的性能分析与优化闭环。

![全书统一的性能分析与优化闭环](images/ScreenShot_2026-12-06_191901_375@2x.png)

#### 从理论性能到实际性能

![从硬件峰值计算预算到有效任务产出](images/ScreenShot_2026-12-06_152031_248@2x.png)

必须区分五种不同的性能数据。

| 性能数据                  | 获取方式    | 主要用途        |
| --------------------- | ------- | ----------- |
| Peak Performance      | 硬件规格    | 物理能力上限      |
| Analytical Bound      | 数学公式    | 性能理论边界      |
| Estimated Performance | 简化模型    | 方案设计与初步估算   |
| Simulated Performance | 执行与资源仿真 | 分析系统参数和架构变化 |
| Measured Performance  | 真实硬件测试  | 验证实际性能与优化效果 |

这一点建议作为整本书的统一规范。

**理论上限不能冒充实测，仿真结果不能冒充 Benchmark，芯片峰值不能冒充端到端性能。**

#### Profiler、Execution Trace 与 Hardware Counter

这三个概念应该分开讲，而不是直接列工具名称。

| 分析方式                  | 主要解决的问题             |
| --------------------- | ------------------- |
| Profiler              | 时间主要消耗在哪里           |
| Execution Trace       | 算子、通信、调度之间的依赖关系     |
| Hardware Counter      | 硬件资源为什么没有充分利用       |
| Distributed Trace     | 哪个节点、Rank 或服务拖慢整个系统 |
| Request / Agent Trace | 用户请求和任务在哪个阶段发生等待    |

建议给出一张从底层到上层的诊断体系表。

| 分析层次      | 代表性工具或机制                         |
| --------- | -------------------------------- |
| 算子级       | Nsight Compute、硬件 Counter        |
| 设备级       | Nsight Systems、设备 Timeline       |
| 框架级       | PyTorch Profiler、Execution Trace |
| 集群级       | NCCL Trace、集群监控、分布式 Trace        |
| 推理服务级     | vLLM Benchmark、AIPerf、GuideLLM   |
| Agent 任务级 | OpenTelemetry、任务轨迹与工具调用日志        |

对于国产 GPU、NPU 和存算芯片，也应该强调这些工具背后的度量方法，而不是绑定到 CUDA 或某一家芯片厂商。

#### 两个贯穿全书的性能诊断案例

我建议用两个简单但能够不断延伸的案例结束本节。

**案例 A：50B Dense 的 Decode 访存瓶颈**

示意时间线。结合实际 HBM Traffic、带宽利用率和 GEMM 形状确认瓶颈，而不能仅凭时间线推断。

![Dense Decode 权重搬运成为关键路径的示意](images/ScreenShot_2026-12-06_152134_830@2x.png)

**案例 B：500B-A40 MoE 的专家负载不均衡**

示意时间线。最慢 Rank 延迟后续同步，需要结合专家 Token 分布、通信量及执行 Trace 进行归因。

![MoE 专家负载不均导致 Rank 同步等待](images/ScreenShot_2026-12-06_152126_978@2x.png)

案例 A 在后续可以延伸到权重量化、KV Cache 管理、Batching、存算 NPU 和 PD 分离。

案例 B 在后续可以延伸到专家并行、All-to-All、专家负载均衡、DeepEP、计算通信重叠和异构资源调度。

## 贯穿模型的仿真规划

![从静态模型到价值模型的五层性能建模](images/ScreenShot_2026-12-06_152057_303@2x.png)

考虑到 LLMSys 后续章节大量涉及性能计算，我建议在 1.4 就建立一套统一的 Python 性能建模接口，1.5 提供模型配置，后续章节不再重复编写相同的基础公式。

建议正文至少包含以下六组仿真实验。

| 实验                     | 可调参数            | 输出图表                             | 核心结论        |
| ---------------------- | --------------- | -------------------------------- | ----------- |
| Exp 1：混合精度 Roofline    | 精度、Batch、算力、带宽  | 多精度 Roofline                     | 计算与访存瓶颈迁移   |
| Exp 2：Dense 与 MoE 资源需求 | 参数量、激活率、序列长度    | 容量、FLOPs、访存曲线                    | 激活参数不等于驻留参数 |
| Exp 3：通信与并行扩展          | Rank、带宽、延迟、重叠率  | 通信延迟、Scaling 曲线                  | 集群扩展收益与瓶颈   |
| Exp 4：低精度训练            | 加速比、收敛 Token 预算 | Time-to-Quality 曲线               | 训练快不等于收敛快   |
| Exp 5：推理服务             | 并发度、输入输出长度、SLO  | Throughput–Interactivity、Goodput | 有效吞吐而非峰值吞吐  |
| Exp 6：Agent 任务成本       | 成功率、Token、工具、重试 | Cost–Quality、Task Goodput        | 有效任务成本      |

建议在全书根目录建立公共建模代码，而本节仅负责调用这些接口。例如：

```
LLMSys/
├── configs/
│   ├── models/
│   │   ├── llmsys_50b_dense.yaml
│   │   └── llmsys_500b_a40.yaml
│   ├── hardware/
│   └── workloads/
├── scripts/
│   ├── common/
│   │   └── performance/
│   │       ├── compute.py
│   │       ├── memory.py
│   │       ├── communication.py
│   │       ├── roofline.py
│   │       ├── training.py
│   │       ├── serving.py
│   │       └── economics.py
│   └── benchmarks/
└── chapter_01/
    └── performance_modeling/
        ├── reference.md
        ├── main.md
        └── images/
```

这里是建议的代码组织方式，并没有生成对应代码。最终应该与你在 1.6 中建立的 `configs/` 和 `scripts/` 结构统一，不能另起一套模型规格。

## 与其他章节的内容边界

这一节是全书的性能建模基础，不应该提前把后续章节中的技术细节讲完。

| 关联章节           | 1.4 负责的内容                 | 后续章节负责的内容                   |
| -------------- | ------------------------- | --------------------------- |
| 1.5 参考大模型 (DONE)      | 通用计算公式                    | 具体模型结构、张量、参数规格              |
| 第 2 章 模型架构     | 架构对应的资源需求口径               | Attention、MoE、Diffusion 等原理 |
| 第 3 章 后训练      | Rollout 与 Time-to-Quality | 学习算法、奖励和训练稳定性               |
| 第 4 章 Agent    | Task Latency、Task Goodput | Agent 的规划、记忆和协同             |
| 模型评测章节         | 质量作为性能约束                  | 模型能力、评测任务和评测体系              |
| 7.13 网络性能分析    | α-β 基础模型                  | 拓扑、链路、拥塞和网络优化               |
| 9.9 大模型压测与集群评估 | 指标定义                      | Benchmark 实施与集群评估           |
| 11.8 通信性能分析    | 通信量和时间模型                  | Collective 算法与实现            |
| 第 12 章 大规模预训练  | MFU、Scaling Efficiency    | 分布式训练技术和工程实践                |
| 第 14 章 大模型推理引擎 | 推理指标和性能上限                 | 调度、缓存、量化和执行优化               |
| 第 15 章 大模型推理系统 | Goodput、TCO               | 解耦架构、异构资源池与 Agentic Infra   |

特别要注意，**模型评测与系统性能评测不是一回事**。

1.5 中的模型质量应作为约束条件，而不是在这里重新介绍 MMLU、GPQA、SWE-bench、视频生成质量评测等完整的能力评价体系。

## REFERENCE 资料与阅读定位

- **论文与技术资料** [Roofline 原始论文](<https://escholarship.org/uc/item/78h8v7mr?utm_source=chatgpt.com>) — 原文对应：基础性能建模；P0。

- **课程与研究资料** [Stanford CS336](<https://stanford-cs336.github.io/spring2025/?utm_source=chatgpt.com>) — 原文对应：模型 FLOPs 与训练效率；P0。

- **技术资料** [The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook?utm_source=chatgpt.com>) — 原文对应：显存、通信与扩展效率；P0。

- **官方文档** [Transformer Engine 低精度训练性能](<https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/speedups.html?utm_source=chatgpt.com>) — 原文对应：FP8、MXFP8、NVFP4 性能；P0。

- **原始论文** [2026 MXFP4 Pretraining](<https://arxiv.org/abs/2605.09825?utm_source=chatgpt.com>) — 原文对应：低精度与收敛成本；P1。

- **技术资料** [MLPerf Training v6.1](<https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/?utm_source=chatgpt.com>) — 原文对应：Time-to-Quality；P0。

- **技术资料** [MLPerf LLM Post-Training Benchmark](<https://mlcommons.org/2026/09/mlperf-training-llm-post-training/?utm_source=chatgpt.com>) — 原文对应：RL 与 Agentic RL 性能；P0。

- **技术资料** [verl Training Metrics](<https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.html?utm_source=chatgpt.com>) — 原文对应：RL 系统阶段性能；P1。

- **原始论文** [DistServe](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin?utm_source=chatgpt.com>) — 原文对应：SLO 与 Goodput；P0。

- **官方文档** [AIPerf Metrics Reference](<https://docs.nvidia.com/aiperf/dev/reference/ai-perf-metrics-reference?utm_source=chatgpt.com>) — 原文对应：现代推理指标定义；P0。

- **官方文档** [Throughput vs. Interactivity](<https://docs.vllm.ai/projects/speculators/en/stable/user_guide/tutorials/throughput_interactivity/?utm_source=chatgpt.com>) — 原文对应：吞吐与交互性能曲线；P0。

- **技术资料** [MLPerf Inference](<https://mlcommons.org/benchmarks/inference-datacenter/?utm_source=chatgpt.com>) — 原文对应：质量约束下的系统基准；P0。

- **官方文档** [Nsight Systems](<https://docs.nvidia.com/nsight-systems/UserGuide/index.html?utm_source=chatgpt.com>) — 原文对应：执行时间线与关键路径；P1。

- **官方文档** [NVIDIA，Nsight Compute Profiling Guide — Roofline Charts](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline>) — 读 Roofline Charts 和 Memory Workload Analysis，逐项区分理论上限、统计区间、DRAM 流量与算术强度。

- **原始论文** [Williams、Waterman、Patterson，Roofline: An Insightful Visual Performance Model for Multicore Architectures（2009）](<https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf#page=2>) — PDF 第 2 页的强度定义与随后 Roofline 图。沿 Operational Intensity 和 Roofline 概念图核对 FLOP/DRAM byte 与带宽、峰值计算上界的乘积关系。

- **原始论文** [Zhong 等，DistServe（OSDI 2024）](<https://arxiv.org/html/2401.09670>) — §2–4，重点是 §4.1 High Node-Affinity Placement 和算法 1。定位 TTFT、TPOT、SLO 和 goodput 定义及评测条件；对照可达请求率和平均 token 吞吐。

- **官方规范** [MLCommons，MLPerf Inference Rules](<https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc>) — Scenarios 的 Server/Offline 设置与模型对应质量约束表。查 Server 与 Offline 的请求发生方式、时延条件、吞吐和质量约束，核对基准设置是否可横向比较。

- **原文图标链接** [站点图标：https://docs.nvidia.com](<https://www.google.com/s2/favicons?domain=https://docs.nvidia.com&sz=32>) — 原文「首先更新计算精度的基准」中的图源或展示入口。

- **原文图标链接** [站点图标：https://mlcommons.org](<https://www.google.com/s2/favicons?domain=https://mlcommons.org&sz=32>) — 原文「指标的保留、弱化与新增」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「Time-to-Quality 与低精度训练」中的图源或展示入口。

- **原文图标链接** [站点图标：https://verl.readthedocs.io](<https://www.google.com/s2/favicons?domain=https://verl.readthedocs.io&sz=32>) — 原文「RL 与 Agentic RL 后训练指标」中的图源或展示入口。

- **原文图标链接** [站点图标：https://docs.vllm.ai](<https://www.google.com/s2/favicons?domain=https://docs.vllm.ai&sz=32>) — 原文「Throughput–Interactivity–Goodput」中的图源或展示入口。

- **同一资料的原文链接** [Nsight Compute](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html?utm_source=chatgpt.com>) — 原文对应：硬件 Counter 与瓶颈诊断；P1。

- **编写说明** [选材与写作说明](#目录大纲) — 你原来的 Reference 已经覆盖了大量经典基础资料，但是相同的资料在不同小节中反复出现，例如 Roofline 原始论文、NVIDIA GEMM 教程、DistServe 等。 建议每份资料在其最相关的小节中出现一次，并补充以下近年的重要技术资料。 这里 P0 是正文核心技术依据，P1 是辅助参考资料，并非文章质量的评价等级。 原始 Roofline、PaLM 中的 MFU/HFU 定义、DistServe 等经典研究依然值得保留，不需要为了追求最新技术而替换掉基础理论。
