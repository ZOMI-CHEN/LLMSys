<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.7 残差连接与循环 Transformer (DONE)

## 目录大纲

**大纲范围**　从标准残差、多流残差与超连接、跨层聚合，推进到循环 Transformer、潜空间推理与自适应深度。

**贯穿模型写作切入点**　沿用同一个 Pre-Norm Decoder Block 比较残差和循环执行图，再按冻结模型规格核算深度方向的系统开销。

**研究状态**　Gate 1 已由作者确认。REFERENCE（Gate 2）资料待作者确认。

**知识范围与技术主线**

依据工作区[最新版大纲](../../../outline.md)与[冻结模型规格 V1.2](../../../model-spec.md)，本节覆盖标准残差、Hyper-Connections（HC）、mHC、Attention Residuals（AttnRes）、循环 Transformer、Recurrent Depth、参数共享和 Adaptive Computation。

核心问题是同一批 token 沿网络深度前进时，**每个计算位置从哪里读取表示、由哪组参数更新表示、何时停止更新**。标准残差提供逐层累加的起点。HC 和 mHC 改变当前残差流的混合方式，AttnRes 让当前子层能按内容读取先前深度的表示。循环计算进一步让多个执行位置复用同一组权重，自适应计算再决定哪些请求或 token 执行下一轮。按这三个决策组织正文，同一个执行图就能解释表示传播、参数容量和实际执行深度如何分别变化。

「循环 Transformer 与潜空间推理」介绍架构与模型实例，自适应深度部分沿同一执行图讨论预算路由和循环加速。贯穿示例从一个含 Attention 和 FFN 的 Pre-Norm Decoder Block 出发，依次展示单流残差、双流混合与跨层聚合，再把一个由 2 个 Block 组成的核心执行 2 轮。图中分别标出 token 位置、循环轮次、核心内 Block、共享权重编号与状态编号。

### 1. 残差连接与深度信息传播

回答增加层数何时能带来可用的表示更新。从 Pre-Norm Decoder Block 的两个残差更新位置出发，逐项展开 $x_{j+1}=x_j+F_j(\operatorname{Norm}_j(x_j))$，用局部 Jacobian $I+J_{F_j\circ\operatorname{Norm}_j}$ 解释恒等支路的梯度路径。用分支更新量与残差流大小的相对关系解释信息稀释，把它与结构上的层数区分。对照 Post-Norm 的梯度路径，再用 DeepNorm 的残差缩放和初始化解释训练更深网络时怎样控制更新幅度。基础结构承接 2.1。

### 2. 多流残差与超连接

回答扩宽残差流后怎样控制跨深度的信号放大。以 $X_j\in\mathbb{R}^{n\times d}$ 追踪 HC 的读入、跨流混合、写回，再用两流矩阵连乘对比未约束混合与 mHC 的 Sinkhorn 近似双随机投影。mHC-lite 用置换矩阵的凸组合构造双随机混合，适合并列解释有限次投影与直接参数化的取舍。范数界的讨论限定在理想双随机混合支路。结合 DeepSeek-V4 的公开架构说明 mHC 怎样分别包裹 Attention 和 FFN，并追踪张量宽度、系数生成、投影迭代与逻辑访存。

### 3. 跨层聚合与深度注意力

回答当前层怎样选择性读取先前深度的结果。沿用同一 token 的历史子层输出，由固定累加过渡到 DenseFormer 的可学习深度权重，再以 DCA（DeepCrossAttention）解释输入依赖的混合与跨深度交互。重点推导 AttnRes 的深度 softmax，标清查询与被检索的表示。对照 Full AttnRes 的逐子层历史与 Block AttnRes 的已完成块摘要和当前块累加，追踪候选数、状态驻留和读写量。配图并列显示 mHC 的多个当前流和 AttnRes 的多个历史深度。

### 4. Loop Transformer 与潜空间推理

回答同一组 Transformer 参数在一轮生成中如何多次更新隐藏状态。以 Universal Transformer 交代权重共享的深度递归，再用「输入段 → 共享循环核心 → 输出段」展开 Loop Transformer。设三个部分的层数分别为 $L_{\mathrm{in}},L_{\mathrm{core}},L_{\mathrm{out}}$，展开 $R$ 轮后执行 $L_{\mathrm{in}}+RL_{\mathrm{core}}+L_{\mathrm{out}}$ 层。核心权重计一次，轮次专属参数单独计。沿 $h^{(r+1)}=G_\theta(h^{(r)},c_r)$ 追踪两轮计算，标清隐藏状态如何回传、输入条件何时重新注入、最终状态何时进入 LM Head。用 Prefill 与单步 Decode 两张执行图对照循环轮次、token 位置、KV 归属及关键路径。固定输出长度比较每 token 的潜空间计算，再讨论实际任务中输出长度变化对端到端成本的影响。

模型案例围绕三个设计决策来讲。Huginn 用于拆解 Recurrent Depth 的输入段、循环核心与输出段，以及训练轮数和推理轮数的关系。Ouro 用于说明 LoopLM 如何把迭代更新和深度预算学习纳入预训练及后续校准。Parcae 用于讨论怎样设计稳定的循环更新并验证其 scaling 规律。三例共用一张对照表，列出循环边界、每轮输入条件、训练方式和推理预算。

**GLM-5.4 作为重点模型案例。** 根据 Z.ai 官方技术文章，画出在已预训练底座上继续训练、共享 28 层核心执行两轮的结构。说明逐轮门控怎样控制更新写回，追踪第二轮复用首轮稀疏 KV 和索引、同时保留本轮滑窗 KV 的过程。门控更新幅度归入本节的状态更新；ACT、MoR 等如何改变实际执行轮数放在第五节。计划优先核对官方架构图和已披露的对照条件，再选择可引用的图示。

### 5. 自适应深度与循环加速

分别回答怎样减少执行轮数、怎样重叠循环计算、怎样减少循环状态。ACT 与 CALM 对照学习式停止和置信度早退。MoD 按层选择进入计算的 token，MoR 按递归深度路由 token。用 token × 深度图标出跳过或早退后留下的状态缺口，比较显式补齐、仅查询该深度的活跃 token 与经过模型设计的跨轮 KV 共享。再用 PLT（Parallel Loop Transformer）的跨 token、跨轮错位执行图解释如何改变依赖并重叠计算，并将它的首轮共享 KV 与门控滑窗连到第四节的状态布局。比较请求级与 token 级决策对批形状、打包和长尾的影响，分别计平均轮数、关键路径和实际工作量。

### 6. 深度架构的系统开销与仿真

以 LLMSys-50B Dense 和 LLMSys-500B-A40B 的标准残差、固定深度为基线，单独构造 Dense 和 MoE 的循环变体。Dense 以四层 GDN/Gated GQA 组为单位，MoE 对齐四层 DSA 索引分组。固定输入输出负载与统计精度，在同执行深度、同唯一权重两套对照下分开量化参数容量、算量、残差访存与推理状态。Embedding、N-gram、LM Head 沿用冻结规格。

## 仿真问题与设计

**A. 长文档 Prefill 中的残差流读写。** 固定同一模型的算子和逻辑深度，只替换残差连接。使用 Batch 1、8K / 32K 输入起步，以实际子层数计残差更新位置。对照标准残差、HC 和 mHC（$n=2,4,8$）、Full 与 Block AttnRes（改变每块子层数）；对 HC/mHC 另用同一组两流小矩阵画出跨深度的混合幅度。统计每个位置的状态形状、附加参数及 FLOPs、历史向量候选读取量和残差张量的峰值逻辑驻留量。例中分别给出朴素执行的逻辑字节和能用片上复用或算子融合省下的中间张量，实际 HBM 流量留给有实现或实测的阶段。计划用层深 × 历史位置的热图展示 Full/Block 读取区域，用并列曲线展示多流扩宽和历史加深分别增加哪类开销。

**B. 在线 Decode 中的循环深度、算量与状态。** 云端场景从 32 / 128 条活跃序列、8K / 32K 缓存长度起步，每个 Decode步生成一个 token。以完整的四层组作为共享单元，保留 Dense 的混合层排列和 MoE 的 Indexer 分组，N-gram 只在规格指定位置注入。第一组固定执行深度，将同构层组的独立权重替换为共享权重。第二组固定唯一权重，在同一循环变体内扫 $R=1,2,4$，观察执行次数、顺序依赖与缓存如何变化。按唯一权重、每 token 的算子调用次数、单步 FLOPs、逻辑缓存分别记账，GQA KV、GDN 递归与卷积状态、DSA 主 KV 和 Indexer Cache 各按实际执行位置核算。仅共享权重时，各执行位置仍保留其历史状态。再用独立的 DSA 教学算例，对照逐轮保留状态和首轮全历史加后续轮局部窗口的容量曲线，并独立统计索引复用的影响。该算例按披露机制建立逻辑账本，窗口大小是仿真参数。MoE 以相同激活专家数核算理论工作量，实际路由和通信另行观测。

随后用请求级固定深度分桶做动态批对照：每条请求在 Prefill 前选择深度，并在其 Decode 生命周期沿用，确保各轮所需历史已建立。对比同平均轮数的集中和长尾分布，报告每轮活跃请求数、理想有效工作量、锁步执行的空槽及紧凑执行所需的重组次数。图上同时展示请求 × 轮次的活动热图和权重/状态容量，读者可看到相同平均深度为何仍会形成不同的最长执行路径。token 级路由另用小型因果 Attention 执行图演示缺失 KV 和可选处理策略，避免把特定模型的缓存策略直接套到 GDN 或 DSA。

两组仿真均以可复算的张量与执行事件为输出。训练激活与 Prefill 临时量、Decode 常驻状态分表呈现。若后续引入延迟模型，公开 kernel、打包与访存假设，并区分模型估算、仿真和硬件实测。质量和动态预算的校准需要权重与任务评测，本轮规划以合成深度分布研究执行成本。

## Gate 2 确认项

- 原图优先核对 Universal Transformers 图 1、Huginn 图 2、GLM-5.4 官方架构图、AttnRes 图 1 与 PLT 图 4，分别用于循环轴、共享核心、公开模型、深度聚合和并行执行。可在写作阶段用统一的两轮教学图补足 Prefill 与 Decode 的细节。
- 已确认结构与 LLMSys 冻结规格沿用。GLM-5.4 以官方技术文章限定描述，开源执行细节用 Huginn 与 DeepSeek-V4-Flash 的各自公开实现。资料通过 Gate 2 后再确定公开版配图使用方式并进入 WRITE。

## 关联章节

- [2.1 Transformer 基本原理 (DONE)](../01-Transformer/reference.md)
- [2.5 Linear Attention 与混合架构 (DONE)](../05-LinearAttention/reference.md)
- [2.10 超越传统 Transformer](../10-Predictive/reference.md)

2.4、2.5 与 2.10 分别承担序列上的 Attention 机制、跨 token 状态更新及相关递归架构；本节聚焦网络深度轴。2.3 的输出 token 生成、2.8 的去噪迭代和第 15 章的 Agent 调用循环各有自己的迭代对象，本节只用来划清术语边界。

## REFERENCE 资料与阅读定位

- **原始论文** [ResNet 原论文](<https://arxiv.org/pdf/1512.03385>) — 对应原文「1. 残差连接与深度信息传播」中的相关机制或论述。

- **原始论文** [Pre-LN / Post-LN 原论文](<https://arxiv.org/pdf/2002.04745>) — 对应原文「1. 残差连接与深度信息传播」中的相关机制或论述。

- **原始论文** [DeepNet 原论文](<https://arxiv.org/html/2203.00555>) — 对应原文「1. 残差连接与深度信息传播」中的相关机制或论述。

- **课程与研究资料** [Stanford CS224N 讲义](<https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf>) — · Dive into Deep Learning · Residual Networks。

- **技术资料** [Dive into Deep Learning · Residual Networks](<https://d2l.ai/chapter_convolutional-modern/resnet.html>) — 对应原文「1. 残差连接与深度信息传播」中的相关机制或论述。

- **原始论文** [Hyper-Connections 原论文](<https://arxiv.org/html/2409.19606v3>) — 对应原文「2. 多流残差与超连接」中的相关机制或论述。

- **原始论文** [Xie 等，mHC: Manifold-Constrained Hyper-Connections（2025）](<https://arxiv.org/html/2512.24880>) — §4.2、图 1(c)。定位双随机约束与投影算法，对比 HC 和 mHC 的残差混合及深层信息传播条件。

- **原始论文** [mHC-lite 原论文](<https://arxiv.org/html/2601.05732>) — 对应原文「2. 多流残差与超连接」中的相关机制或论述。

- **原始论文** [DeepSeek-V4 技术报告](<https://arxiv.org/html/2606.19348>) — · 官方 V4-Flash 推理源码。

- **技术资料** [官方 V4-Flash 推理源码](<https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/inference/model.py>) — 对应原文「2. 多流残差与超连接」中的相关机制或论述。

- **原始论文** [DenseFormer 原论文](<https://arxiv.org/html/2402.02622>) — 对应原文「3. 跨层聚合与深度注意力」中的相关机制或论述。

- **原始论文** [DeepCrossAttention 原论文](<https://arxiv.org/html/2502.06785v2>) — 对应原文「3. 跨层聚合与深度注意力」中的相关机制或论述。

- **原始论文** [Attention Residuals 技术报告](<https://arxiv.org/pdf/2603.15031>) — · MoonshotAI 官方仓库。

- **官方实现** [MoonshotAI，Attention Residuals — Block AttnRes](<https://github.com/MoonshotAI/Attention-Residuals>) — README「Block AttnRes」及其累加和注意力的伪代码。对照全深度聚合与分块聚合，分别记录深度查询、聚合对象和块边界带来的访存差异。

- **原始论文** [Universal Transformers 原论文](<https://arxiv.org/html/1807.03819>) — 对应原文「4. Loop Transformer 与潜空间推理」中的相关机制或论述。

- **原始论文** [Huginn 论文 v2](<https://arxiv.org/abs/2502.05171v2>) — · Huginn 模型说明 · 作者公开推理源码。

- **论文与技术资料** [Huginn 模型说明](<https://huggingface.co/tomg-group-umd/huginn-0125>) — · 作者公开推理源码。

- **开源源码** [作者公开推理源码](<https://raw.githubusercontent.com/seal-rg/recurrent-pretraining/main/recpre/raven_modeling_minimal.py>) — 对应原文「4. Loop Transformer 与潜空间推理」中的相关机制或论述。

- **原始论文** [Ouro 原论文](<https://arxiv.org/html/2510.25741v4>) — · Ouro 作者项目与技术导读。

- **论文与技术资料** [Ouro 作者项目与技术导读](<https://ouro-llm.github.io/>) — 对应原文「4. Loop Transformer 与潜空间推理」中的相关机制或论述。

- **原始论文** [Parcae 原论文](<https://arxiv.org/html/2604.12946>) — 对应原文「4. Loop Transformer 与潜空间推理」中的相关机制或论述。

- **技术资料** [Z.ai 官方技术文章](<https://z.ai/blog/glm-5.4>) — 对应原文「4. Loop Transformer 与潜空间推理」中的相关机制或论述。

- **原始论文** [Graves，Adaptive Computation Time for Recurrent Neural Networks（2016）](<https://arxiv.org/pdf/1603.08983#page=3>) — PDF 第 3–5 页，停止单元、停止分布与 ponder cost。读 ACT 的停止概率、剩余质量和 ponder cost，区分条件停止、参数复用和最大迭代上限。

- **原始论文** [CALM 原论文](<https://arxiv.org/pdf/2207.07061>) — 对应原文「5. 自适应深度与循环加速」中的相关机制或论述。

- **原始论文** [MoD 原论文](<https://arxiv.org/html/2404.02258>) — 对应原文「5. 自适应深度与循环加速」中的相关机制或论述。

- **原始论文** [MoR 原论文](<https://arxiv.org/html/2507.10524v3>) — 对应原文「5. 自适应深度与循环加速」中的相关机制或论述。

- **原始论文** [PLT 原论文](<https://arxiv.org/html/2510.24824>) — 对应原文「5. 自适应深度与循环加速」中的相关机制或论述。

- **官方文档** [Transformers v4.57.1 · Caching](<https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation>) — 对应原文「6. 深度架构的系统开销与仿真」中的相关机制或论述。

- **内部资料** [最新版大纲](../../../outline.md) — 与冻结模型规格 V1.2，本节覆盖标准残差、Hyper-Connections（HC）、mHC、Attention Residuals（AttnRes）、循环 Transformer、Recurrent Depth、参数共享和 Adaptive Computation。

- **内部资料** [LLMSys model-spec.md](../../../model-spec.md) — 对应原文「6. 深度架构的系统开销与仿真」中的相关机制或论述。

- **同一资料的原文链接** [mHC 技术论文](<https://arxiv.org/html/2512.24880v2>) — 对应原文「2. 多流残差与超连接」中的相关机制或论述。

- **同一资料的原文链接** [ACT 原论文](<https://arxiv.org/pdf/1603.08983>) — 对应原文「5. 自适应深度与循环加速」中的相关机制或论述。

- **内部资料** [2.1 Transformer 基本原理 (DONE)](../01-Transformer/reference.md) — 对应原文「关联章节」中的相关机制或论述。

- **内部资料** [2.5 Linear Attention 与混合架构 (DONE)](../05-LinearAttention/reference.md) — 对应原文「关联章节」中的相关机制或论述。

- **内部资料** [2.10 超越传统 Transformer](../10-Predictive/reference.md) — 对应原文「关联章节」中的相关机制或论述。

- **编写说明** [算例与证据核对](#目录大纲) — 资料按已确认的六节组织。论文链接指向核对过的版本或原文，课程与教程用于建立读图和执行基础，模型代码用于定位公开实现。图号供写作定位，发布时按相应版本确认转载依据。 账本与图表映射。 仿真 A 用 mHC 报告的单 kernel 读写和 AttnRes 图 1–2 约束事件定义，在 8K/32K 输入下绘候选读取热图。仿真 B 用 GLM-5.4 的公开布局和 MoR 表 2 校验容量与读取量的区别。教学窗口取独立变量 $W$。在固定 KV 字节宽度的简化算例中，每个共享核心执行位置的逐轮 KV 条目是 $RS$，首轮全历史加各后续轮窗口的条目是 $S+(R-1)\min(S,W)$。Indexer 项独立计，重叠位置的不同来源也独立计。动态批图以同平均轮数的两组深度分布核对活跃请求、锁步空槽与重组事件。此处是后续仿真的计量依据，暂无运行结果。
