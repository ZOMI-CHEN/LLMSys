<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.5 Linear Attention 与混合架构 (DONE)

## 目录大纲

**大纲范围**　Linear Attention、Delta Rule、Gated DeltaNet、KDA、Gated Attention；Full/Linear Attention 混合、State Cache；Qwen3-Next、Kimi Linear。

**贯穿模型写作切入点**　以 [全书参考模型与计算规范](../../../model-spec.md) V1.2 的 LLMSys-50B Dense（64 层，48 GDN + 16 Gated GQA）承载混合架构算例。以同头配置和 KV 精度的 64 层 Full GQA 为教学对照，只核算单序列逻辑缓存；LLMSys-500B-A40B 的 DSA 用于承接 2.4 的稀疏检索。

**规划状态**　REFERENCE，五节结构已确认，资料待作者确认（Gate 2）。以仓库根目录的 [最新版大纲](../../../outline.md) 为准。

**核心问题**　当上下文从 4K 增长到 128K，甚至 1M token 时，模型是否需要为每个历史 token 保留可单独访问的记录？从一次远距离精确检索的请求切入，看 Full Attention 如何保存并访问历史，以及固定形状状态压缩历史后，哪些关联还能被更新和读出。

**技术主线**　沿历史信息的存储、更新和读取建立算法主线。用并行、递推与分块三种形式解释同一序列算子怎样适配训练、Prefill 和 Decode。再以长程检索为压力测试，引出混合层的设计空间和缓存成本。

### 2.5.1 从历史检索到状态记忆

- **长上下文改变了什么**　承接 2.4，追踪查询一次性检索远端关联时访问哪些 KV。分开解释参数规模、序列长度、训练及 Prefill 的因果配对数，以及 Decode 单步的历史访问需求。
- **从核分解到因果递推**　由可分解的相似度、矩阵乘法结合律和因果前缀累积推出矩阵状态与归一化向量。保留核化形式的分母，交代特征映射和维度。明确并行式与递推式的等价性针对同一个核化算子。
- **有限状态为何会干扰检索**　比较历史 KV 的逐条访问与状态的聚合读取。用重复或相似 key 展示关联叠加，并引出两种问题：怎样衰减历史，怎样定向修改已有的 key–value 关联。

### 2.5.2 累加、遗忘与误差修正

- **Fast Weight Programming 与累加写入**　把每个请求中随 token 更新的矩阵看作 fast weights，讲清 key 和 value 如何写入，query 如何读回。由累加冲突解释为什么状态更新需要别的操作。
- **RetNet 与 Gated Linear Attention（GLA）**　以 RetNet 的按头衰减作简短参照，引出 GLA 由输入控制的逐通道衰减。说明衰减怎样改变旧信息的保留时间，以及共同落入一个状态方向的关联为什么仍可能干扰。
- **Delta Rule 与 DeltaNet**　从 key 读取已有预测，写入目标与预测之差。展示秩一修正如何作用于 key 方向，以及相近 key 为什么也会受影响。将遗忘和误差修正作为两个可以组合的设计选择来讲。
- **统一矩阵状态**　取 $S_t\in\mathbb{R}^{d_k\times d_v}$，用 $S_t=A_t S_{t-1}+B_t$ 和核心读取 $r_t=S_t^\top q_t$ 比较历史转移、当前写入及查询读取。核化 Linear Attention 的 $q_t,k_t$ 视为特征映射后的向量，其归一化分母单独处理。沿用此约定进入下一节。

### 2.5.3 GDN 与 KDA 结构

用同一套记号推导 GDN 和 KDA：先对旧状态施加衰减，再由 key 读取衰减后的预测，最后以误差执行秩一修正。设 $P_t=I-\beta_t k_tk_t^\top$，$D_t$ 表示对应模型的 key 侧逐通道衰减对角阵。用下表定位各算子的差异，输入投影、短卷积、归一化与输出门控在模块图中单独标注。

| 算子 | 历史转移 $A_t$ | 写入项 $B_t$ |
|---|---|---|
| 基础 Linear Attention | $I$ | $k_tv_t^\top$ |
| GLA（key 侧门控形式） | $D_t$ | $k_tv_t^\top$ |
| DeltaNet | $P_t$ | $\beta_t k_tv_t^\top$ |
| Gated DeltaNet | $\alpha_t P_t$ | $\beta_t k_tv_t^\top$ |
| Kimi Delta Attention | $P_t D_t$ | $\beta_t k_tv_t^\top$ |

- **逐头与逐通道衰减**　GDN 的 $\alpha_t$ 是逐头标量，KDA 的 $D_t$ 在头内区分 key 通道。用二维例子说明 $P_tD_t$ 的运算顺序，并比较门控粒度、状态形状和计算代价。公式定位见 [Kimi Linear 第 2–3 节与第 6.2 节](https://arxiv.org/html/2510.26692v2#S6.SS2)。
- **用同一对 key–value 观察状态变化**　单头从零状态开始，取 $k_1=k_2=1$、$v_1=(1,0)$、$v_2=(0,1)$，首次写满，第二步取 $\beta_2=0.35$、历史保留率 $0.65$。基础累加、GLA、DeltaNet 与 GDN 的第二步矩阵状态分别为 $(1,1)$、$(0.65,1)$、$(0.65,0.35)$ 与 $(0.4225,0.35)$。随后换成两个 key 通道都非零的单位 key，给两个通道不同的衰减率，展开一次 KDA 更新。示例展示核心状态，完整输出另行计算。

### 2.5.4 并行、递推与分块计算

- **同一算子的三种计算形式**　在相同的因果掩码、特征映射、归一化与初始状态约定下，以基础 Linear Attention 验证并行式和递推式的数学等价性。再展开一个 chunk 的入块状态、块内因果输出和出块状态；区分数学等价与浮点执行误差。
- **WY 表示如何暴露块内并行**　从两步 Delta 转移的乘积说明不同 key 方向的秩一修正通常不能交换。推导小块内怎样把有序转移乘积压成紧凑的 WY 形式，由块内 key 相关性求系数并组织矩阵运算。对比 GDN 的逐头标量衰减与 KDA 的逐通道衰减怎样进入分块计算。
- **映射到训练与推理**　对照训练前向及反向所需中间量、Prefill 的块并行与 Decode 的单步状态更新。解释 chunk 大小、矩阵运算利用率、临时量和状态搬运如何制约实际速度。

### 2.5.5 混合 Attention 与状态成本

- **为什么保留 Full Attention 层**　回到精确复制和远距离检索，解释全局层如何补足固定状态的逐条检索能力。简述按层与按头混合的差异，对照 Qwen3-Next 的 GDN + Gated GQA 与 Kimi Linear 的 KDA + 全局 MLA。以两者的 3:1 布局和 Kimi Linear 的比例消融说明全局层比例、插入位置及质量与成本之间的取舍。用模块图标清 Gated Attention 的输出门与递推分支的遗忘门、写入率。混合比例对质量、计算量、缓存容量的影响。
- **混合模型保留哪些状态**　跟踪一次 Prefill 到 Decode，说明逐 token KV 的追加与矩阵状态、卷积历史的覆盖更新。用候选 token 被拒绝的例子点明 KV 可按接受长度截断，递推层须恢复到相应前缀状态。快照、回滚和前缀复用的实现由第 14 章展开。
- **贯穿模型的简短算例**　以 V1.2 的 LLMSys-50B Dense（48 GDN + 16 Gated GQA）和同头配置的 64 层 Full GQA 教学对照比较单序列逻辑缓存。将 FP32 矩阵状态和 BF16 卷积历史合计为约 0.192 GiB 固定项，再加随长度增长的 BF16 KV。交叉点为 1,048 token，32K 时 Hybrid 约 2.192 GiB、Full GQA 为 8.000 GiB。

通过图表，来表示这里能够引出几个有技术含量的结论：
- Linear Attention 的状态并不是没有成本，在短上下文下，其缓存容量甚至可能超过 GQA。
- 混合架构依然具有随序列长度线性增长的缓存，不能说整个模型实现了常量空间复杂度。
- 固定状态容量不等于固定的实际 HBM 访存量。
- 训练、Prefill 和 Decode 的性能收益并不相同。
- 混合比例不仅决定模型质量，还决定长上下文下的并发服务能力。
这些才是容量核算需要回答的问题，而不只是把公式代进去获得 2.192 GiB。

## 章节边界

| 对应章节或已有材料 | 第 2.5 节的展开边界 |
|---|---|
| 2.1 Transformer 基本原理 (DONE)、2.2 位置编码、2.4 Attention 架构演进 (DONE) | 复用标准因果注意力、位置编码、GQA、MLA、稀疏索引与 KV 压缩的定义；本节着重历史状态与算子的变化。 |
| 2.6 MoE、2.7 残差与循环计算、2.10 超越传统 Transformer | 案例点出 MoE 所在位置；递推指跨 token 更新。RetNet 用于引入衰减，SSM、SSD、Mamba、RWKV 只衔接状态视角，独立推导留给对应章节。 |
| 8.8、12.5、12.9 与 14.5/14.6/14.8/14.10 | 本节解释块内并行的代数结构、缓存状态依赖与回滚语义。分布式切分、kernel 实现、分页、复用策略、回滚机制、状态调度及系统实测由对应章节展开。 |
| 现有正文中的 Lightning Attention、MiniMax-Text-01、AFT、Longformer | Lightning Attention 与 MiniMax-Text-01 可在分块或混合布局中简短承接；AFT 与 Longformer 移出本节主体，稀疏访问衔接 2.4。 |

## 拟用图表

- 重复 key 的状态写入图及二维 KDA 延伸，直观对照遗忘、修正和写入。
- 三种计算形态图，沿同一段序列标注块内运算与块间状态。
- 混合层布局图标出逐 token KV、矩阵状态与卷积历史，配一张简表说明固定项、容量交叉点及 32K 时的缓存差异。

## REFERENCE 资料与阅读定位

- **原始论文 · arXiv v2，2025-11-01** [Kimi Linear: An Expressive, Efficient Attention Architecture](<https://arxiv.org/html/2510.26692v2>) — 读 §3 式 (1)、§4 的 Neural Parameterization 及 §6.2。式 (1) 与 §6.2 的展开相符，均对应先逐 key 通道衰减，再沿当前 key 修正，即 $P_tD_t$。§6.1 式 (12) 的乘积内写成反向次序，本节递推依据式 (1) 和 §6.2。模块图可参考图 3 的数据流，区分短卷积、Q/K 归一化、逐通道衰减、标量 $\beta_t$ 与输出门。

- **原始论文 · ICML 2020** [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](<https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf>) — 读 §3.2–3.4，重点看因果形式式 (8)–(13)。从逐 query 的前缀加权和推出矩阵状态和归一化向量，再比较固定特征维下的整段与逐步成本。§3.2 的 ELU+1 特征映射定义了具体相似度，等价关系成立于同一个核化算子的不同计算形式。

- **开放教材** [Dive into Deep Learning §10.1: Queries, Keys, and Values](<https://d2l.ai/chapter_attention/queries-keys-values.html>) — 读 §10.1.1–10.1.2，把注意力解释成可微的 key–value 查询，并说明相似度与归一化各自的作用。用于开篇类比，因果递推以原论文为准。

- **原始论文 · ICML 2021** [Linear Transformers Are Secretly Fast Weight Programmers](<https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf>) — 读正文的 fast weight 等价、记忆容量和 Delta Rule 推导及附录 A.1。追踪当前 key 如何读出旧 value、更新率如何控制误差写回，以及重复或相似 key 如何改变已有读出。原文中 fast weight 矩阵是 value × key，比较矩阵式时转为本节的 key × value。

- **原始论文** [Retentive Network: A Successor to Transformer for Large Language Models](<https://arxiv.org/pdf/2307.08621>) — 读 §2.1–2.2 的 recurrent representation 和 multi-scale retention。只取不同 head 的固定衰减尺度作过渡，再引出输入依赖门控。

- **原始论文 · ICML 2024** [Gated Linear Attention Transformers with Hardware-Efficient Training](<https://arxiv.org/html/2312.06635>) — 读 §4.1 式 (3) 与 §4.4 的多头模块。对照按 key 通道广播的输入依赖衰减与外积写入，分清状态衰减和模块输出门。§2.1–2.2、§3.2 亦用于 2.5.4 的三种计算形式。

- **技术文章** [Haoran Zhang, Linear Attention, Visualized](<https://snowchord.com/blog/linear-attention-visualized/>) — 读 DeltaNet、Gated DeltaNet、GLA 和 KDA 段落，参考其关联干扰和门控示意的讲解方式。书中用自己的重复 key 算例与原始论文公式独立绘图。

- **原始论文 · ICLR 2025 camera-ready，arXiv v3** [Gated Delta Networks: Improving Mamba2 with Delta Rule](<https://arxiv.org/html/2412.06464v3>) — 读 §2.2、§3.1 式 (10)、§3.2 的检索例子与 §3.4 的 token mixer。转置原文的 value × key 状态后，历史项为 $\alpha_tP_tS_{t-1}$，写入项为 $\beta_t k_tv_t^\top$。留意衰减作用于旧状态，以及标量遗忘门、误差更新率与输出门的位置。

- **开源源码 · Flash Linear Attention v0.4.0** [fla/layers/kda.py](<https://github.com/fla-org/flash-linear-attention/blob/v0.4.0/fla/layers/kda.py>) — 顺着 forward 查看短卷积、fused_kda_gate、标量 beta、chunk_kda / fused_recurrent_kda 分派及缓存写回。该版本的训练分支要求 chunk，短序列分派规则属于这份实现。

- **原始论文 · NeurIPS 2024** [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](<https://arxiv.org/html/2406.06484>) — 读 §3.1–3.2 和附录 B.1–B.2。从有序秩一转移乘积追到 WY 表示，区分入块状态的变换和由块内 value 产生的更新。沿附录 B.2 的下三角系统核对由 key 内积得到的系数、$\mathbf W$ 与 $\mathbf U$，再映射到块内输出和块间状态。

- **大学课程 · CMU 10-423，Fall 2025** [Lecture 21: State Space Models](<https://www.cs.cmu.edu/~mgormley/courses/10423-f25/slides/lecture21-ssm-ink.pdf#page=32>) — 读 PDF 第 32–35 页的 Linear Attention 与 Hybrid Models，辅助说明递推表达及混合布局。课程表中的状态方向与 GDN 原文一致，写作时沿用本节的转置约定。原先的 Berkeley CS 288 幻灯片链接无法直接访问，采用此公开课件。

- **官方模型卡与配置** [Qwen3-Next-80B-A3B-Thinking\]()、\[发布配置 config.json](<https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking/raw/main/config.json>) — 核对公开模型 48 层、每 3 层 GDN 插入 1 层 Gated Attention，以及全局层的 16 个 query heads、2 个 KV heads。该模型的头配置与全书 50B 教学模型分别记账。

- **原始论文与官方模型卡** [Kimi Linear §4、§5.1–5.2、§5.6、§6.3 和 §7.2\]()、\[Kimi-Linear-48B-A3B-Instruct](<https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct>) — 读图 3 的 3 KDA + 1 全局 MLA、§5.1 的 MQAR 等合成任务、表 1 的比例消融及 §7.2 的按层与按头设计。表 1 提供受测比例的 PPL，层插入位置保留为设计变量。图 7 是 48B 配置、Batch 1 的 Prefill 时间与 Decode TPOT。§6.3 对图 7(b) 的 1M 点报告约 2.3×，图 1(b) 的最高 6.3× 属于利用容量支持更大 batch 的口径，§6.3 将后者称为理论值。正文优先用图 7 说明趋势。硬件与精度未从对应图注和段落直接确认，精确性能倍数须在条件齐备时引用。

- **原始论文与开源源码** [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free\]()、\[Transformers v4.57.1 的 Qwen3-Next 实现](<https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py>) — 论文 §3.2.1、表 1 对比门控位置。源码追踪 Qwen3NextAttention.forward 中 SDPA 后、输出投影前的 sigmoid 乘法，再看 Qwen3NextGatedDeltaNet.forward 的短卷积与递推缓存，确认已缓存的单 token 路径与 chunk 路径的输入状态差别。

- **官方设计文档与开源源码** [vLLM v0.19.0 Hybrid KV Cache Manager\]()、\[vLLM v0.12.0 Qwen3-Next 源码文档](<https://docs.vllm.ai/en/v0.12.0/api/vllm/model_executor/models/qwen3_next/>) — 设计文档用于核对不同层的状态尺寸与分组。源码中定位 num_accepted_tokens 同时传给短卷积更新与融合递推分支的路径，解释已接受前缀为何需要两类状态对齐；引擎的具体缓存管理留给第 14 章。

- **技术资料** [Qwen3-Next-80B-A3B-Thinking](<https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking#model-overview>) — 原文已有资料入口，结合所在段落阅读。

- **原始论文** [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](<https://arxiv.org/html/2505.06708>) — 原文已有资料入口，结合所在段落阅读。

- **官方文档** [vLLM v0.19.0 Hybrid KV Cache Manager](<https://docs.vllm.ai/en/v0.19.0/design/hybrid_kv_cache_manager/#case-4-different-kv_hidden_size-mainly-hybrid-mamba-models>) — 原文已有资料入口，结合所在段落阅读。

- **内部资料** [LLMSys 参考模型与计算规范 V1.2](../../../model-spec.md) — — 按 §2、§4，以单序列和四位置 BF16 卷积缓存为准。48 层 FP32 矩阵状态加卷积历史共 206,045,184 B，Hybrid 和 Full GQA 的 KV 斜率分别为 65,536 B/token 和 262,144 B/token。两条曲线在 1,048 token 相交，32,768 token 时分别约 2.192 和 8.000 GiB。该算例统计逻辑常驻状态，权重、临时量、复制及分页开销另计。DSA 的 Top-k 仅约束主 Attention 可见条目，潜空间 KV 与 indexer 按规范计入各自长度项。

- **内部资料** [最新版大纲](../../../outline.md) — 对应原文「目录大纲」中的相关机制或论述。

- **同一资料的原文链接** [Kimi Linear 第 2–3 节与第 6.2 节](<https://arxiv.org/html/2510.26692v2#S6.SS2>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Gated Delta Networks §3.3 与附录 A\]() 与 \[Kimi Linear §3.1、附录 B–C](<https://arxiv.org/html/2510.26692v2#S3.SS1>) — 对照 GDN 如何在 chunk 推导中使用标量累积衰减，以及 KDA 如何把按通道的累积衰减吸收到块内因子，再用 WY 和 UT 组织矩阵运算。参照 GLA §3.2 解释块大小、并行性和中间状态搬运的取舍。

- **同一资料的原文链接** [Kimi Team，Kimi Linear: An Expressive, Efficient Attention Architecture（2025）](<https://arxiv.org/html/2510.26692>) — 模型架构中 Kimi Delta Attention 和混合布局的说明。定位 KDA 的细粒度门控、分块算法及 MLA 混合层布局，核对比较对象的上下文和计算口径。

- **同一资料的原文链接** [Kimi Linear §4、§5.1–5.2、§5.6、§6.3 和 §7.2](<https://arxiv.org/html/2510.26692v2#S4>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Yang 等，Gated Delta Networks: Improving Mamba2 with Delta Rule（ICLR 2025）](<https://arxiv.org/html/2412.06464>) — §3.1「Gated Delta Rule」和后续分块形式。查看更新式、分块推导和模型架构，区分遗忘门、Delta 残差修正、块间状态与块内并行。

- **同一资料的原文链接** [Gated Delta Networks §3.3 与附录 A](<https://arxiv.org/html/2412.06464v3#S3.SS3>) — 原文所列的同一资料入口。

- **编写说明** [算例与证据核对](#目录大纲) — 按已确认的五节结构组织。论文用于核对公式和实验，官方模型卡与版本化源码用于核对配置和执行路径。教材、课程及图文文章用于辅助讲解。源码核对基于静态阅读。 算例复核 用规划中的重复 key 验证第二步状态。二维延伸可取 $k_1=k_2=(1,1)^\top/\sqrt{2}$、$D_2=\operatorname{diag}(0.65,0.25)$，沿用两组 value 和 $\beta_2=0.35$。比较 $P_2D_2$ 与 $D_2P_2$ 作用于首步状态所得结果，再选择 query 展示读出差异。

- **编写说明** [图表与引用说明](#目录大纲) — 自绘重复 key 更新图、三种计算形式图与混合层布局图。状态更新取自 GDN 式 (10) 与 KDA 式 (1)，分块图取自 DeltaNet §3 及附录 B，层序取自 Qwen3-Next 官方模型卡和 Kimi Linear 图 3。容量表用 V1.2 口径直接重算。
