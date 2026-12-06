<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.3 参数高效微调

整个章节不以具体算法的发表时间为主线，而是围绕**参数更新空间、学习能力、模型架构、系统资源和能力交付**五个维度建立认知。

## 章节定位

**大纲范围**

全参数微调与内在学习维度；参数高效微调的分类与统一数学表示；LoRA 与低秩学习空间优化；QLoRA 与低精度微调；梯度、激活和优化器状态优化；MoE 与稀疏架构微调；多模态大模型微调；Diffusion、DiT 与 Flow Matching 微调；参数高效强化学习；Adapter 组合、持续学习与动态部署。

**核心技术问题**

在基础模型规模持续扩大、模型架构日益多样化的背景下，如何在学习质量与硬件资源约束下，选择合适的参数更新空间，以更低的计算、存储、通信和部署成本实现模型能力适配？

**全文需要建立的核心认知**

- 学习目标决定模型学习什么，参数更新机制决定模型如何学习，模型架构决定哪些参数参与学习。
- 参数高效不等于显存高效、计算高效或通信高效。
- 低秩更新只是一种学习空间约束，并不是所有高效微调方法的共同本质。
- 不同模型架构的微调具有统一的数学基础，但其参数更新对象、梯度传播路径和系统成本存在差异。
- 微调不仅是一次模型训练过程，也可以成为模型能力模块化、个性化和持续交付的基础。

## 全文技术主线

3.3 全文技术框架：学习目标、参数更新、模型架构与系统资源共同决定微调方案。

![学习目标、参数更新、模型架构和系统资源四个维度](images/ScreenShot_2026-12-05_210943_492@2x.png)

## 正文目录规划

建议正式正文采用七个核心小节，另外设置引言和总结与思考。

01

**全参数微调与高效学习**

统一数学认知与技术分类

02

**低秩适配与学习空间优化**

LoRA 核心原理与算法演进

03

**量化微调与训练资源优化**

QLoRA、激活、梯度与优化器

04

**MoE 与稀疏模型微调**

专家、路由与稀疏参数更新

05

**多模态大模型微调**

感知、对齐、融合与推理

06

**Diffusion 与 Flow 模型微调**

生成分布、时空建模与条件控制

07

**能力适配与动态部署**

强化学习、持续学习与 Adapter 服务

前三节建立通用技术基础，中间三节分析不同模型架构的微调机制，最后一节将参数高效微调与后训练及模型交付系统连接起来。

## 正文详细 PLAN

以下为正式正文的写作要求，包括每个小节的核心问题、技术知识点、数学推导、系统分析和参考文献。

### 引言

从大模型的能力适配问题出发，介绍预训练模型如何通过后训练获得领域知识、任务能力、推理能力、跨模态理解能力和个性化生成能力。

随着模型规模从数十亿参数增长到数千亿参数，全参数微调面临着权重存储、梯度计算、优化器状态、激活存储和分布式通信等资源瓶颈。参数高效微调通过限制参数更新范围、重新参数化权重增量或引入轻量级适配模块，降低模型能力适配的成本。

引言需要明确三个概念的区别。

| 概念                | 解决的问题            |
| ----------------- | ---------------- |
| SFT、DPO、RL        | 模型通过什么学习信号获得能力   |
| Full FT、PEFT      | 模型通过什么参数更新机制获得能力 |
| Dense、MoE、VLM、DiT | 模型在哪些结构和模块中获得能力  |

通过引言建立全文的技术主线，不展开具体算法。

### 全参数微调与高效学习

**正文标题：全参数微调与高效学习**

**核心技术问题：为什么大模型不一定需要更新全部参数？参数高效微调的数学本质是什么？**

#### 核心知识点

- Full Fine-Tuning：全参数微调的权重更新、前向传播、反向传播及优化器更新。
- Intrinsic Dimensionality：内在学习维度与模型参数空间。
- Intrinsic Rank：权重更新矩阵的低秩假设。
- Parameter Subspace：参数更新子空间与学习容量。
- Selective Fine-Tuning：BitFit、Layer Freeze、Partial Fine-Tuning、Sparse Fine-Tuning。
- Additive Fine-Tuning：Bottleneck Adapter、Prompt Tuning、Prefix Tuning、IA³。
- Reparameterization：LoRA、DoRA、结构化参数更新。
- Hybrid Fine-Tuning：选择性更新、低秩更新和新增模块的组合。
- Parameter-Efficient 与 Memory-Efficient Fine-Tuning 的区别。

#### 统一数学认知

设预训练模型为：

\\[ y=f(x;\theta_0) \\]

全参数微调允许整个参数空间发生更新：

\\[ \theta^\*=\theta_0+\Delta\theta \\]

选择性微调通过参数掩码限制更新范围：

\\[ \theta^\*=\theta_0+M\odot\Delta\theta \\]

重参数化微调通过较少的参数表示权重更新：

\\[ \theta^\*=\theta_0+g(\phi) \\]

增量式微调则可以通过修改模型函数实现：

\\[ y=f\_{\rm adapt}(x;\theta_0,\phi) \\]

这里需要区分：部分 PEFT 方法直接改变模型权重，部分方法通过新增计算路径或连续提示实现适配，不一定都能表示为原始权重的增量。

#### 技术机制对比

可训练

冻结

建议配图：四种典型参数更新机制。

![全参、选择性更新、低秩重参数化与新增模块](images/ScreenShot_2026-12-05_211042_645@2x.png)

#### 系统分析要求

建立全文统一的六类评价指标。

| 维度   | 评价指标                                        |
| ---- | ------------------------------------------- |
| 参数效率 | Trainable Parameters、参数更新比例                 |
| 显存效率 | Weight、Gradient、Activation、Optimizer Memory |
| 计算效率 | FLOPs/token、Tokens/s                        |
| 通信效率 | 梯度同步、TP/EP 通信量                              |
| 学习效率 | 收敛速度、目标能力、原始能力保留                            |
| 交付效率 | Checkpoint 大小、加载成本、推理开销                     |

本节不需要对 BitFit、Prompt Tuning 等早期算法进行大量数学推导。重点是建立参数更新方式的统一分类，为后续章节服务。

#### 核心参考资料

| 文献                                                                                                                                           | 阅读重点               |
| -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ |
| [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255?utm_source=chatgpt.com) | 内在学习维度             |
| [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751?utm_source=chatgpt.com)                                     | Bottleneck Adapter |
| [Prefix-Tuning](https://arxiv.org/abs/2101.00190?utm_source=chatgpt.com)                                                                     | 连续提示参数             |
| [BitFit](https://arxiv.org/abs/2106.10199?utm_source=chatgpt.com)                                                                            | 选择性参数更新            |
| [Hugging Face PEFT](https://huggingface.co/docs/transformers/en/peft?utm_source=chatgpt.com)                                                 | 现代 PEFT 工程体系       |

### 低秩适配与学习空间优化

**正文标题：低秩适配与学习空间优化**

**核心技术问题：如何利用低秩参数化限制权重更新空间，同时获得足够的模型学习能力？**

这是全文最重要的通用算法原理部分。

#### 核心知识点

**LoRA 基本原理**

- 低秩矩阵分解与权重增量。
- LoRA 的前向传播和反向传播。
- A、B 矩阵的初始化与零增量初始化。
- Rank、Alpha、Scaling、Dropout。
- Target Modules：Attention、MLP、Embedding、LM Head。
- 权重合并与独立 Adapter。
- LoRA 与全参数微调的梯度、计算和存储差异。

**低秩学习空间的演进**

不再按照原文逐篇介绍 LoRA 变体，而是围绕以下问题展开。

| 技术问题                  | 代表算法                            | 写作深度 |
| --------------------- | ------------------------------- | ---- |
| 如何分配学习容量              | AdaLoRA                         | 重点   |
| 如何提高 Rank Scaling 稳定性 | rsLoRA                          | 重点   |
| 如何改善权重更新表达能力          | DoRA                            | 重点   |
| 如何改善优化动态              | LoRA+、LoRA Riemannian Optimizer | 中等   |
| 如何选择初始学习子空间           | PiSSA、EVA、LoRA-GA               | 中等   |
| 如何提高低秩参数利用率           | VeRA、共享低秩基底                     | 简述   |
| 如何利用结构化更新空间           | OFT、BOFT、Kronecker 类方法          | 简述   |
| 如何避免长期低秩约束            | ReLoRA                          | 简述   |

VeRA、OFT、BOFT 和 ReLoRA 是本版进一步补充的技术路线。它们的价值不是增加算法数量，而是说明参数高效学习不只有标准的两个可训练低秩矩阵。

#### 统一数学推导

对于任意线性层：

\\[ W_0\in\mathbb R^{d\_{\rm out}\times d\_{\rm in}} \\]

\\[ y=W_0x+sBAx \\]

其中：

\\[ A\in\mathbb R^{r\times d\_{\rm in}}, \quad B\in\mathbb R^{d\_{\rm out}\times r} \\]

\\[ s=\frac{\alpha}{r} \\]

LoRA 的可训练参数量：

\\[ P\_{\rm LoRA}=r(d\_{\rm in}+d\_{\rm out}) \\]

参数比例：

\\[ \rho= \frac{r(d\_{\rm in}+d\_{\rm out})} {d\_{\rm in}d\_{\rm out}} \\]

当输入输出维度相同时：

\\[ \rho=\frac{2r}{d} \\]

必须进一步推导反向传播。

设：

\\[ g=\frac{\partial\mathcal L}{\partial y} \\]

则：

\\[ \frac{\partial\mathcal L}{\partial B} =s\\,g(Ax)^T \\]

\\[ \frac{\partial\mathcal L}{\partial A} =sB^Tgx^T \\]

\\[ \frac{\partial\mathcal L}{\partial x} =W_0^Tg+sA^TB^Tg \\]

由此解释 LoRA 为什么能够省去基座权重梯度，却通常无法省去基座模型的输入梯度计算。

建议配图：Full FT 与 LoRA 的前向、反向计算路径对比。

![全参数微调与 LoRA 的前向和梯度路径](images/ScreenShot_2026-12-05_211119_799@2x.png)

#### 贯穿计算案例

使用 LLMSys-50B Dense 中的 Attention 和 SwiGLU FFN 投影矩阵，分析：

- Q、K、V、O 投影分别配置 LoRA 的参数量。
- Gate、Up、Down 投影分别配置 LoRA 的参数量。
- Q/V-only、Attention-only、MLP-only、All-linear 的差异。
- Rank 取 8、16、32、64、128、256 时的适配参数数量。
- 相同参数预算下，不同目标模块的学习空间差异。

设线性层参数量为 \\(P\\)，LoRA 参数量为 \\(P_L\\)，在需要输入梯度的理想线性层计算模型下：

\\[ C\_{\rm FullFT}\approx6P \\]

\\[ C\_{\rm LoRA}\approx4P+6P_L \\]

单位为 FLOPs/token，假设一次乘加计 2 FLOPs。

这组公式的目的，是说明即使可训练参数减少 99%，整个线性层的训练计算量也不会减少 99%。

#### 最新研究与写作方向

重点增加 Thinking Machines Lab 的 LoRA Without Regret 研究。该研究表明，在其评估的任务范围内，目标模块覆盖、Rank、数据规模和学习率都会显著影响 LoRA 与全参数微调的差距，尤其不能忽略 MLP 和 MoE 专家。

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

Thinking Machines Lab

另外，2026 年 ICML 已出现针对极低 Rank 初始化稳定性的进一步研究，PEFT 工程生态也开始支持黎曼预条件优化器。这些技术可以作为低秩优化动态的延伸，但不必增加独立小节。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research+1

#### 核心参考资料

| 文献                                                                                                     | 阅读重点         |
| ------------------------------------------------------------------------------------------------------ | ------------ |
| [LoRA](https://arxiv.org/abs/2106.09685?utm_source=chatgpt.com)                                        | 基础低秩更新       |
| [AdaLoRA](https://arxiv.org/abs/2303.10512?utm_source=chatgpt.com)                                     | 动态秩预算        |
| [rsLoRA](https://arxiv.org/abs/2312.03732?utm_source=chatgpt.com)                                      | Rank Scaling |
| [DoRA](https://arxiv.org/abs/2402.09353?utm_source=chatgpt.com)                                        | 权重幅值与方向      |
| [LoRA+](https://arxiv.org/abs/2402.12354?utm_source=chatgpt.com)                                       | 非对称学习率       |
| [PiSSA](https://arxiv.org/abs/2404.02948?utm_source=chatgpt.com)                                       | 主奇异子空间初始化    |
| [EVA](https://arxiv.org/abs/2410.07170?utm_source=chatgpt.com)                                         | 数据驱动的初始化     |
| [LoRA-GA](https://arxiv.org/abs/2407.05000?utm_source=chatgpt.com)                                     | 梯度对齐初始化      |
| [VeRA](https://arxiv.org/abs/2310.11454?utm_source=chatgpt.com)                                        | 共享低秩矩阵       |
| [ReLoRA](https://arxiv.org/abs/2307.05695?utm_source=chatgpt.com)                                      | 累积高秩更新       |
| [LoRA Without Regret](https://doi.org/10.64434/tml.20250929?utm_source=chatgpt.com)                    | 现代大模型后训练     |
| [Hugging Face LoRA](https://huggingface.co/docs/peft/en/package_reference/lora?utm_source=chatgpt.com) | 工程实现与最新扩展    |

### 量化微调与训练资源优化

**正文标题：量化微调与训练资源优化**

**核心技术问题：当可训练参数已经很少时，如何进一步降低冻结权重、反向激活、梯度和优化器状态带来的资源开销？**

#### 核心知识点

**量化基座与低秩微调**

- QLoRA：量化冻结基座，高精度训练 Adapter。
- NF4、Block-wise Quantization。
- Double Quantization。
- Paged Optimizer。
- 权重存储精度与计算精度分离。
- LoftQ：量化误差补偿与低秩初始化。
- 量化后 Adapter 合并、重新量化及误差累积。
- QLoRA 与 GPTQ、AWQ 等量化基座适配的工程区别。

**激活和优化器资源优化**

- LoRA-FA：冻结低秩矩阵 A，减少对应的激活存储需求。
- Activation Checkpointing 与 Recompute。
- 8-bit Optimizer。
- GaLore：低秩梯度投影。
- LISA：分层重要性采样与周期性更新。
- Offloading、Sharding 与 PEFT 协同。

**现代低精度微调**

- BF16、FP8 与 FP4 的存储、计算和更新精度。
- MXFP4、NVFP4 等低精度格式与微调系统的关系。
- 低精度训练、量化冻结权重和 QAT 的区别。
- 低精度优化器、梯度精度及累加精度。
- 不同硬件平台上的低精度算子支持。

FP8 等技术已经开始进入现代生成模型 LoRA 微调的工程实现。例如 Diffusers 的 FLUX.2 训练脚本已提供相关 FP8 训练选项。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face

但这些低精度技术不一定属于 PEFT 本身，应该作为与参数高效微调协同的资源优化方法。

#### 统一数学认知

量化基座上的低秩微调：

\\[ y=D(Q(W_0))x+sBAx \\]

量化误差定义：

\\[ E_q=W_0-D(Q(W_0)) \\]

引出 LoftQ 的初始化目标：

\\[ \min\_{Q,A,B} \\|W_0-D(Q)-BA\\|\_F^2 \\]

由此说明低秩参数不仅可以用于任务能力适配，还可以用于补偿量化产生的权重误差。

建议配图：QLoRA 的量化权重存储、计算与参数更新路径。

![量化基座的反量化 GEMM 与可训练 Adapter 的并行路径](images/ScreenShot_2026-12-05_211142_205@2x.png)

#### 系统计算要求

建立统一的训练显存模型：

\\[ M\_{\rm train}= M_W+M_G+M_O+M_A+M\_{\rm workspace} \\]

分别表示权重、梯度、优化器、激活和临时计算空间。

对于 BF16 权重、BF16 梯度、FP32 Master Weight、FP32 Adam 状态的示例配置：

\\[ M\_{\rm FullFT,static}=16P \\]

\\[ M\_{\rm LoRA,static}=2P+16P_L \\]

\\[ M\_{\rm QLoRA,static}\approx0.516P+16P_L \\]

这里的 16 Bytes/Parameter 是明确指定的优化器配置，而不是所有训练框架都必须采用的固定数值。

使用 LLMSys-50B 和 LLMSys-500B-A40，进行统一计算。

假设两种模型的 LoRA 参数比例均为 0.5%：

#### 静态训练状态成本对比

LLMSys-50B Dense

Full FT

800 GB

LoRA

104 GB

QLoRA

29.8 GB

LLMSys-500B-A40 MoE

Full FT

8,000 GB

LoRA

1,040 GB

QLoRA

298 GB

理论估算，十进制 GB，全模型聚合静态状态。不包含 Activation、临时反量化、通信缓冲、未量化模块及分布式副本。

正文中需要进一步分析不同上下文长度、Micro Batch Size、Gradient Accumulation 对实际峰值显存的影响。

#### 核心参考资料

| 文献                                                                                                      | 阅读重点     |
| ------------------------------------------------------------------------------------------------------- | -------- |
| [QLoRA](https://arxiv.org/abs/2305.14314?utm_source=chatgpt.com)                                        | NF4、双重量化 |
| [LoftQ](https://arxiv.org/abs/2310.08659?utm_source=chatgpt.com)                                        | 量化误差补偿   |
| [LoRA-FA](https://arxiv.org/abs/2308.03303?utm_source=chatgpt.com)                                      | 激活存储优化   |
| [GaLore](https://arxiv.org/abs/2403.03507?utm_source=chatgpt.com)                                       | 低秩梯度投影   |
| [LISA](https://arxiv.org/abs/2403.17919?utm_source=chatgpt.com)                                         | 分层选择性学习  |
| [8-bit Optimizers](https://arxiv.org/abs/2110.02861?utm_source=chatgpt.com)                             | 优化器状态压缩  |
| [bitsandbytes QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes?utm_source=chatgpt.com) | 工程实践     |

### MoE 与稀疏模型微调

**正文标题：MoE 与稀疏模型微调**

**核心技术问题：如何利用 MoE 模型本身的参数稀疏性和专家分工机制，实现更高效的参数更新与能力适配？**

这是面向 2028 年必须重点增加的内容。

#### 核心知识点

**原生 MoE 大模型微调**

- MoE 总参数量、激活参数量与可训练参数量的区别。
- Attention、Shared Expert、Routed Expert、Router 的参数更新策略。
- Attention-only LoRA。
- All-expert LoRA。
- Selective Expert Fine-Tuning。
- Router-only Fine-Tuning。
- Router + Expert Joint Fine-Tuning。

**专家级参数高效学习**

- Expert Importance 与路由频率统计。
- Expert-level、Sub-expert-level、Weight-level 参数选择。
- 专家之间共享 A 或 B 矩阵。
- Shared LoRA Basis。
- Expert-wise Rank Allocation。
- Block-diagonal Low-Rank Adaptation。
- MoE 原生专家与新增 LoRA 专家的区别。

**稀疏架构的训练资源**

- 不同专家的 Token 数量和梯度分布。
- 冷门专家训练不足问题。
- Router 更新导致的专家负载变化。
- Expert Parallelism 与 All-to-All 通信。
- Grouped GEMM 与专家 Adapter Kernel。
- 专家梯度同步、优化器状态分配与负载均衡。

建议配图：原生 MoE 的共享模块、路由专家与选择性低秩适配。

![MoE 的共享模块、专家路由与选择性 LoRA](images/ScreenShot_2026-12-05_211204_433@2x.png)

#### 统一数学认知

对于原生 MoE：

\\[ y=\sum\_{i\in\mathcal T(x)}g_i(x)E_i(x) \\]

其中：

\\[ |\mathcal T(x)|=k \\]

针对第 \\(i\\) 个专家引入低秩更新：

\\[ W_i'=W_i+m_i s_iB_iA_i \\]

其中 \\(m_i\\) 表示是否对该专家执行低秩适配。

需要特别区分：

- \\(\mathcal T(x)\\)：模型对当前 Token 的专家路由选择。
- \\(m_i\\)：微调算法对专家参数的更新选择。

两者可以相关，但不必相等。

假设每个专家有相同的投影矩阵结构，总专家适配参数为：

\\[ P_L^{\rm total} =\sum\_{i=1}^{E} m_i\sum_jr\_{ij} (d\_{{\rm in},ij}+d\_{{\rm out},ij}) \\]

单 Token 激活的专家适配参数为：

\\[ P_L^{\rm active}(x) =\sum\_{i\in\mathcal T(x)} m_i\sum_jr\_{ij} (d\_{{\rm in},ij}+d\_{{\rm out},ij}) \\]

进一步引出专家之间共享低秩基底：

\\[ \Delta W_i=B_iA\_{\rm shared} \\]

分析独立 Adapter、共享 A、共享 B 和共享低秩基底等方案的参数数量与表达能力差异。

#### 贯穿模型写作要求

以 LLMSys-500B-A40 为主案例，比较以下配置。

| 方案               | Attention | Shared Expert | Routed Expert | Router |
| ---------------- | --------- | ------------- | ------------- | ------ |
| Full FT          | 更新        | 更新            | 全部更新          | 更新     |
| Attention-only   | LoRA      | 冻结            | 冻结            | 冻结     |
| Shared-only      | LoRA      | LoRA          | 冻结            | 冻结     |
| All-expert LoRA  | LoRA      | LoRA          | 全部 LoRA       | 冻结     |
| Selective Expert | LoRA      | 可选            | 部分更新          | 冻结     |
| Joint Adaptation | LoRA      | LoRA          | LoRA          | 更新     |

针对每个方案统一计算：

1. 总可训练参数量。
2. 单 Token 激活适配参数量。
3. 梯度与优化器状态。
4. DP 梯度同步流量。
5. EP Token Dispatch/Combine 通信。
6. 专家训练覆盖率与负载分布。

不能用 40B 激活参数代替 500B 总权重计算存储开销，也不能假设所有专家在整个 Batch 中都保持稀疏激活。

#### 最新研究与工程重点

2026 年已经出现专门研究 MoE 参数高效微调的系统性工作，包括 MoE PEFT 实证研究，以及从整个专家进一步细化到子专家级别的参数选择。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

工程层面，Hugging Face PEFT 已支持通过 `target_parameters` 对采用融合三维参数张量存储的 MoE 专家权重进行适配。这部分值得结合实际模型权重布局讲解。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face

#### 核心参考资料

| 文献                                                                                                          | 阅读重点          |
| ----------------------------------------------------------------------------------------------------------- | ------------- |
| [LoRA Without Regret](https://doi.org/10.64434/tml.20250929?utm_source=chatgpt.com)                         | MLP 与 MoE 目标层 |
| [MoE-Sieve](https://arxiv.org/abs/2603.24044?utm_source=chatgpt.com)                                        | 专家选择          |
| [From Experts to Sub-experts](https://arxiv.org/abs/2609.25655?utm_source=chatgpt.com)                      | 细粒度专家更新       |
| [An Empirical Study of PEFT for MoE LLMs](https://arxiv.org/abs/2610.26370?utm_source=chatgpt.com)          | MoE 微调实证分析    |
| [Hugging Face PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora?utm_source=chatgpt.com) | 专家权重工程实现      |

2026 年的前沿预印本作为候选参考资料，不将其中某一种专家微调算法直接认定为 2028 年的产业标准。

### 多模态大模型微调

**正文标题：多模态大模型微调**

**核心技术问题：如何针对不同模态的信息表示、跨模态对齐和联合推理能力，选择正确的参数更新对象？**

这里需要与第二章 2.9 多模态大模型形成直接关联。

不能简单地将多模态微调写成在 Vision Transformer 中加入 LoRA，而是应该从不同模型模块的功能出发，分析应该更新哪里、为什么更新以及更新所带来的系统成本。

#### 核心知识点

**模块化多模态模型微调**

- Vision Encoder、Audio Encoder。
- Projector、Connector、Resampler、Merger。
- LLM Backbone。
- Cross-Attention 与模态融合层。
- 输出 Decoder 与 Modality Head。

**不同能力对应的微调策略**

- Projector-only：跨模态表示适配。
- Encoder-only：感知与特征表示适配。
- LLM-only：指令理解、推理与输出行为适配。
- Connector + LLM LoRA。
- Encoder + LLM Joint LoRA。
- Multimodal Full Fine-Tuning。
- Hybrid FT：不同模块采用不同的更新策略。

**原生多模态架构适配**

- Native Multimodal Transformer。
- 统一模态 Token 表示。
- 多模态 MoE 与模态相关专家。
- Modality-specific Adapter。
- Shared Multimodal Adapter。
- Omni 模型的多输入、多输出模块适配。

**多模态新兴模型微调**

- Video-Language Model 的时序感知微调。
- Audio-Language Model 的语音理解与生成适配。
- VLA 的视觉、语言、动作模块联合微调。
- 世界模型中的 Encoder、Predictor、Latent Dynamics 适配。
- JEPA 等预测式模型中的任务特定适配。

最后两类作为延伸内容，不需要重新展开第二章中的模型原理。

建议配图：多模态基础模型不同功能模块的微调位置。此图为模块化架构示例，不代表所有原生多模态模型。

![多模态编码器、连接器、主干和任务头的微调位置](images/ScreenShot_2026-12-05_211227_328@2x.png)

#### 统一数学认知

对于典型的视觉语言模型：

\\[ z_v=E_v(I;\theta_v) \\]

\\[ h_v=P(z_v;\theta_p) \\]

\\[ y=F([h_v,h_t];\theta_l) \\]

分别定义视觉编码器、跨模态投影和语言模型参数：

\\[ \theta=\\{\theta_v,\theta_p,\theta_l\\} \\]

可以采用混合参数更新策略：

\\[ \Delta\theta= \\{\Delta\theta_v,\Delta\theta_p, \Delta\theta_l\\} \\]

例如：

\\[ \Delta\theta_v=0,\quad \Delta\theta_p=\Delta W_p,\quad \Delta\theta_l=BA \\]

表示冻结视觉编码器，对 Projector 进行全参数更新，对 LLM 使用低秩微调。

该策略比对整个模型统一采用同一种 PEFT 方法更具代表性。

#### 系统分析要求

这里需要建立一个多模态训练序列长度模型：

\\[ T\_{\rm total} =T\_{\rm text}+T\_{\rm image} +T\_{\rm video}+T\_{\rm audio} \\]

分析多模态训练中的以下问题：

| 系统问题        | 需要分析的内容            |
| ----------- | ------------------ |
| 视觉 Token 数量 | 图像分辨率、Patch、Merger |
| 视频 Token 数量 | 帧数、时序压缩、时空 Patch   |
| 音频 Token 数量 | 采样率、下采样、音频编码       |
| Encoder 冻结  | 是否可以预先计算并缓存特征      |
| Encoder 微调  | 反向传播路径与激活显存        |
| 多模态 Packing | 不同样本模态与序列长度差异      |
| 多模态 MoE     | 模态相关路由及专家负载分布      |

冻结编码器时，如果输入预处理固定、编码器输出不受动态训练条件影响，可以采用离线特征缓存。

但如果视觉编码器参与训练，则不能直接使用长期固定的特征缓存替代反向传播。

#### 贯穿案例

建议使用一个 LLMSys-VLM 辅助结构，以全书的 LLMSys-50B 或 LLMSys-500B-A40 为语言模型 Backbone，增加 Vision Encoder 与 Projector。

不额外冻结新的全书模型参数规范，仅在本节分析：

- 纯文本输入与图文输入的训练成本。
- 图像与视频输入的 Activation Memory 差异。
- Projector-only 与 LLM-only LoRA 的参数量。
- Encoder + LLM 联合微调的反向计算开销。
- Dense VLM 与 MoE VLM 的适配差异。

#### 核心参考资料

| 文献                                                                                             | 阅读重点                  |
| ---------------------------------------------------------------------------------------------- | --------------------- |
| [LLaVA](https://arxiv.org/abs/2304.08485?utm_source=chatgpt.com)                               | 视觉编码器与语言模型适配          |
| [BLIP-2](https://arxiv.org/abs/2301.12597?utm_source=chatgpt.com)                              | 冻结基座与跨模态学习            |
| [Qwen2.5-VL](https://arxiv.org/abs/2502.13923?utm_source=chatgpt.com)                          | 现代视觉语言架构              |
| [OpenVLA](https://arxiv.org/abs/2406.09246?utm_source=chatgpt.com)                             | 视觉语言动作模型微调            |
| [π0](https://arxiv.org/abs/2410.24164?utm_source=chatgpt.com)                                  | VLA 与 Flow Matching   |
| [Geometry-Guided PEFT](https://proceedings.mlr.press/v306/zhao26o.html?utm_source=chatgpt.com) | 多模态极低秩初始化             |
| [CoRe-MoE](https://aclanthology.org/2026.findings-emnlp.790/?utm_source=chatgpt.com)           | 多模态持续微调与 Adapter 专家复用 |

CoRe-MoE 等 2026 年工作进一步体现出多模态微调、持续学习和专家化 Adapter 的交叉发展趋势。

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology

### Diffusion 与 Flow 模型微调

**正文标题：Diffusion 与 Flow 模型微调**

**核心技术问题：当基础模型的学习目标从离散 Token 预测转向连续生成分布建模时，如何实现高效的模型能力适配？**

这一小节应该与传统 LLM 微调具有同等的技术地位，而不是仅作为 LoRA 的应用案例。

#### 核心知识点

**生成模型的架构演进与微调**

- U-Net：卷积层、Attention、Cross-Attention。
- Diffusion Transformer（DiT）：Attention、MLP、条件投影。
- MMDiT：文本与视觉的联合建模。
- Flow Matching 模型的参数适配。
- 图像生成与视频生成模型的时空模块。
- Diffusion Language Model 的参数高效微调。

其中 Diffusion Language Model 是本次进一步补充的内容。Diffusion 并不只用于图像和视频，也可以用于离散语言生成，需要与第二章的新架构部分建立联系。

**生成能力的高效适配**

- U-Net LoRA、DiT LoRA、MMDiT LoRA。
- LoCon、LoHa、LoKr 等卷积或结构化低秩适配方法。
- Text Encoder、VAE、Denoiser 的冻结与更新策略。
- DreamBooth：主体、身份、概念和风格个性化。
- Textual Inversion：可训练概念 Embedding。
- ControlNet：结构化条件控制。
- IP-Adapter：图像条件与参考特征注入。
- Video LoRA：运动、时序一致性和时空特征适配。
- 多 Adapter 组合与生成能力融合。

**生成模型的后训练**

- Diffusion DPO。
- DDPO 等奖励驱动的生成优化。
- Flow-GRPO。
- DiffusionNFT。
- 生成质量、偏好对齐和可验证奖励。
- PEFT 与生成模型强化学习的协同。

这一部分只介绍学习目标与参数更新的结合关系，不重复后续强化学习章节的完整算法推导。

#### 统一数学认知

三类生成学习目标需要进行对比。

自回归模型的预测目标：

\\[ \mathcal L\_{\rm AR} =-\sum\_{t=1}^{T} \log p\_\theta(x_t\mid x\_{\<t}) \\]

采用噪声预测的 Diffusion 模型：

\\[ \mathcal L\_{\rm Diff} =\mathbb E\_{z_0,t,\epsilon} \left[ \\|\epsilon-\epsilon\_\theta(z_t,t,c)\\|^2 \right] \\]

Flow Matching 模型：

\\[ \mathcal L\_{\rm Flow} =\mathbb E\_{z_t,t,c} \left[ \\|u_t-v\_\theta(z_t,t,c)\\|^2 \right] \\]

虽然三类模型的学习目标不同，但都可以采用：

\\[ \theta^\*=\theta_0+g(\phi) \\]

对于其中的线性层，可以进一步采用：

\\[ W'=W_0+sBA \\]

对于卷积层，则需要按照卷积核的张量结构进行适当的重参数化，而不能直接套用所有线性层的参数量公式。

建议配图：DiT 与 Flow 模型的监督微调计算路径。

![DiT 监督微调的潜变量、时间步、文本条件与训练损失](images/ScreenShot_2026-12-05_211248_185@2x.png)

#### 系统分析要求

对于简化的视频 Latent Patch 模型：

\\[ T\_{\rm latent} = \frac{F_l}{p_t} \frac{H_l}{p_h} \frac{W_l}{p_w} \\]

其中 \\(F_l,H_l,W_l\\) 为经过 Latent 编码之后的时间和空间尺寸，\\(p_t,p_h,p_w\\) 为对应 Patch 尺寸，假设可以整除。

分析：

- 图像和视频 Latent Token 数量。
- 空间分辨率与时间长度对 Activation Memory 的影响。
- Full Attention 与时空分解 Attention 的训练成本。
- 冻结 VAE 和 Text Encoder 后的 Latent Cache。
- 高 Rank Video LoRA 的激活开销。
- Diffusion 与 Flow Matching 训练中的时间步采样。
- 强化学习 Rollout 中的多步生成成本。

必须建立以下区别。

**监督式生成微调**

通常采样一个或少量时间步进行训练，不需要完整生成轨迹。

**在线生成 RL**

需要生成样本并计算奖励，采样轨迹可能成为主要计算成本。

![监督微调的少量时间步采样与生成 RL 的多步采样对照](images/ScreenShot_2026-12-05_211259_625@2x.png)

#### 代表模型

| 架构或任务                 | 代表模型                    |
| --------------------- | ----------------------- |
| U-Net Diffusion       | Stable Diffusion、SDXL   |
| Transformer Diffusion | DiT、Stable Diffusion 3  |
| Flow Matching         | FLUX、FLUX.2             |
| 视频生成                  | Wan、HunyuanVideo        |
| 离散 Diffusion 语言模型     | LLaDA                   |
| 动作生成                  | π0 等 VLA 模型             |
| 世界模型                  | Latent Dynamics 与视频预测模型 |

其中 U-Net 主要承担历史和基础原理的解释，现代正文重点放在 DiT、MMDiT、Flow Matching 与视频生成。

Diffusers 已提供 FLUX.2 等模型的 DreamBooth LoRA 工程实现，并允许选择具体的低秩适配模块。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

#### 核心参考资料

| 文献                                                                                                      | 阅读重点             |
| ------------------------------------------------------------------------------------------------------- | ---------------- |
| [Latent Diffusion Models](https://arxiv.org/abs/2112.10752?utm_source=chatgpt.com)                      | Latent 生成模型      |
| [DiT](https://arxiv.org/abs/2212.09748?utm_source=chatgpt.com)                                          | Transformer 生成架构 |
| [Stable Diffusion 3](https://arxiv.org/abs/2403.03206?utm_source=chatgpt.com)                           | MMDiT 与生成目标      |
| [Flow Matching](https://arxiv.org/abs/2210.02747?utm_source=chatgpt.com)                                | 连续速度场学习          |
| [DreamBooth](https://arxiv.org/abs/2208.12242?utm_source=chatgpt.com)                                   | 个性化生成            |
| [Textual Inversion](https://arxiv.org/abs/2208.01618?utm_source=chatgpt.com)                            | 概念 Embedding     |
| [ControlNet](https://arxiv.org/abs/2302.05543?utm_source=chatgpt.com)                                   | 新增条件控制网络         |
| [IP-Adapter](https://arxiv.org/abs/2308.06721?utm_source=chatgpt.com)                                   | 图像条件适配           |
| [LLaDA](https://arxiv.org/abs/2502.09992?utm_source=chatgpt.com)                                        | Diffusion 语言模型   |
| [DDPO](https://arxiv.org/abs/2305.13301?utm_source=chatgpt.com)                                         | Diffusion 强化学习   |
| [Diffusion-DPO](https://arxiv.org/abs/2311.12908?utm_source=chatgpt.com)                                | 生成偏好学习           |
| [Flow-GRPO](https://arxiv.org/abs/2505.05470?utm_source=chatgpt.com)                                    | Flow 强化学习        |
| [Diffusers Training](https://huggingface.co/docs/diffusers/en/training/overview?utm_source=chatgpt.com) | 工程训练体系           |

### 能力适配与动态部署

**正文标题：能力适配与动态部署**

**核心技术问题：如何将参数高效微调从一次性模型训练，扩展为可复用、可组合、可持续更新的模型能力交付机制？**

#### 核心知识点

**参数高效后训练**

- LoRA SFT。
- LoRA DPO。
- LoRA RLHF、RLVR。
- Reasoning RL 与 Agentic RL。
- 不同学习目标下的 Rank 需求。
- Reference Model、Policy Model、Rollout Model 的基座共享。
- 多 Adapter 并行训练。
- RL 训练与 Rollout Adapter 权重同步。

在强化学习过程中，需要区分参数更新成本、Reference/Policy 模型副本成本，以及 Rollout 推理成本。

LoRA 可以减少权重更新和同步的数据量，但不一定能够显著降低全部强化学习训练成本。

**模型学习能力边界**

- Full FT 与 LoRA 的学习容量差异。
- 任务复杂度、训练数据规模与 Rank。
- 能力引导与新增知识学习。
- 灾难性遗忘。
- 原始能力保留。
- Continual Fine-Tuning。
- Adapter-based Continual Learning。

特别需要纠正原文中 LoRA 普遍等价于全参数微调的描述。

**Adapter 模块化与组合**

- Adapter Switching。
- Adapter Merging。
- Adapter Composition。
- Model Soup、Task Arithmetic。
- TIES、DARE 等权重增量合并方法。
- LoRAHub、MoLE、Mixture of LoRA Experts。
- Dynamic Routing。
- Activated LoRA。

这里需要明确，Model Soup、TIES、DARE 等本身属于模型合并相关技术，可以用于 Adapter 增量组合，但并不都是 PEFT 训练算法。

**多租户与个性化部署**

- Shared Base Model。
- Multi-Adapter Serving。
- Adapter Cache 与动态加载。
- Adapter 权重版本管理。
- 训练、Rollout、Serving 的权重一致性。
- Agent 个性化与持续能力学习。
- 端侧设备的轻量级模型适配。

建议配图：共享基座与模块化能力增量的训练和部署体系。各阶段是否能共享物理权重取决于运行时和部署拓扑。

![共享基座与领域、Agent、用户 Adapter 的交付架构](images/ScreenShot_2026-12-05_211315_768@2x.png)

#### 统一数学认知

独立 Adapter 选择：

\\[ W'=W_0+\Delta W_i \\]

静态能力组合：

\\[ W'=W_0+\sum_i\lambda_i\Delta W_i \\]

动态能力路由：

\\[ y=W_0x+\sum_i g_i(x)B_iA_ix \\]

通过统一公式说明 Adapter 切换、静态合并和输入相关路由的区别。

特别需要说明：

- 多个 LoRA 的简单相加不一定能够实现无干扰的能力组合。
- 多个 Rank 为 \\(r\\) 的增量相加后，增量矩阵的秩可能增长。
- 不同 Adapter 的 KV Cache 通常不能任意共享。
- Activated LoRA 可以通过条件激活机制复用激活之前的基座上下文 KV Cache，但存在模型行为和运行时兼容条件。

aLoRA 已经进入 Hugging Face PEFT 的工程实现，适合作为模型微调机制与推理系统协同设计的代表案例。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

#### 贯穿系统案例

以 LLMSys-50B 为共享基座，假设 BF16 权重及 0.5% 的 Adapter 参数比例。

#### 共享基座与独立模型的存储成本

![每项能力独立保存模型与共享基座及 Adapter 的权重存储仿真](images/ScreenShot_2026-12-05_211328_063@2x.png)

理论权重存储模型，不代表实际推理显存；不考虑模型副本、Adapter 元数据及 KV Cache。

这个案例进一步体现参数高效微调的价值不仅是降低训练成本，也可以显著减少多任务模型的权重交付成本。

#### 核心参考资料

| 文献                                                                                                       | 阅读重点           |
| -------------------------------------------------------------------------------------------------------- | -------------- |
| [LoRA Without Regret](https://doi.org/10.64434/tml.20250929?utm_source=chatgpt.com)                      | SFT 与 RL 学习容量  |
| [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673?utm_source=chatgpt.com)             | 能力学习与遗忘        |
| [LoRAHub](https://arxiv.org/abs/2307.13269?utm_source=chatgpt.com)                                       | Adapter 能力组合   |
| [Mixture of LoRA Experts](https://arxiv.org/abs/2402.04964?utm_source=chatgpt.com)                       | 动态专家组合         |
| [TIES-Merging](https://arxiv.org/abs/2306.01708?utm_source=chatgpt.com)                                  | 参数增量冲突处理       |
| [DARE](https://arxiv.org/abs/2311.03099?utm_source=chatgpt.com)                                          | 模型增量合并         |
| [Activated LoRA](https://arxiv.org/abs/2504.12397?utm_source=chatgpt.com)                                | 条件激活与 KV 复用    |
| [Punica](https://arxiv.org/abs/2310.18547?utm_source=chatgpt.com)                                        | 多 LoRA 服务      |
| [S-LoRA](https://arxiv.org/abs/2311.03285?utm_source=chatgpt.com)                                        | 大规模 Adapter 服务 |
| [Tinker LoRA Primer](https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/?utm_source=chatgpt.com) | 现代后训练实践        |
| [vLLM LoRA](https://docs.vllm.ai/en/latest/features/lora/?utm_source=chatgpt.com)                        | Adapter 推理部署   |

### 总结与思考

总结不再复述所有 LoRA 算法，而是建立一个可以长期使用的微调方法选择框架。

从五个问题出发：

1. 模型需要学习什么能力？
2. 哪些模型模块承担这些能力？
3. 需要多大的参数更新空间？
4. 主要训练瓶颈是权重、梯度、激活、计算还是通信？
5. 最终模型是独立交付、合并权重还是动态 Adapter？

建议设置以下思考题：

- LoRA 可训练参数减少 99%，为什么训练速度不能提高 100 倍？
- 为什么 MoE 的总 Adapter 参数与单 Token 激活 Adapter 参数不相等？
- 对于多模态模型的新视觉能力学习，为什么只更新 LLM 可能不够？
- 为什么视频生成模型即使采用 LoRA，仍可能需要大量训练显存？
- 在什么情况下应该放弃 LoRA，而选择 Full Fine-Tuning？

## 贯穿模型与系统仿真规划

本节采用两个全书主模型和两个辅助架构。

全书主模型

**LLMSys-50B**

**Dense Transformer**

全参数微调、LoRA、QLoRA、梯度、激活、显存与计算分析。

全书主模型

**LLMSys-500B-A40**

**Sparse MoE**

专家选择、共享低秩基底、稀疏梯度及 EP 通信分析。

辅助架构

**LLMSys-VLM**

**多模态模型**

编码器、Projector、模态融合、视觉 Token 与激活分析。

辅助架构

**LLMSys-DiT**

**Diffusion / Flow**

时空 Token、生成网络微调及监督训练与 RL 采样成本分析。

### 必须完成的系统仿真实验

| 编号     | 仿真内容                    | 主要变量                  | 输出指标                      |
| ------ | ----------------------- | --------------------- | ------------------------- |
| SIM-01 | Dense LoRA 参数分析         | Rank、Target Modules   | 可训练参数量、参数比例               |
| SIM-02 | Full FT 与 LoRA 计算分析     | 层宽、Rank               | FLOPs/token               |
| SIM-03 | Full FT、LoRA、QLoRA 显存分析 | 模型规模、精度               | Weight、Gradient、Optimizer |
| SIM-04 | 长上下文微调                  | Sequence Length、Batch | Activation Memory         |
| SIM-05 | MoE 专家微调                | 专家数、Top-K、Rank        | 总参数、激活参数                  |
| SIM-06 | MoE 分布式通信               | DP、TP、EP              | 梯度与 Token 通信字节            |
| SIM-07 | 多模态微调                   | 分辨率、帧数、冻结策略           | Token、激活、计算量              |
| SIM-08 | Diffusion / Flow 微调     | Latent Token、采样步数     | 训练与 Rollout 成本            |
| SIM-09 | 多 Adapter 部署            | Adapter 数量、Rank       | 权重存储与加载量                  |

所有仿真均明确标注为理论计算或合成仿真，不作为实际模型 Benchmark。

其中 SIM-01 至 SIM-06 是本节核心仿真；SIM-07 至 SIM-09 可适度简化，避免整个章节变成性能分析报告。

## 全文技术知识点优先级

以下是最终写作取舍，不要求所有技术都进行等量展开。

P0 核心

**必须详细解释和推导**

Full FT、PEFT、LoRA、QLoRA、MoE LoRA、多模态模块化微调、DiT LoRA、Flow Matching 微调、训练显存与计算成本。

P1 重点

**必须解释技术问题和核心机制**

AdaLoRA、rsLoRA、DoRA、LoRA+、LoRA-FA、LoftQ、GaLore、Selective Expert FT、DreamBooth、ControlNet、IP-Adapter、aLoRA、PEFT-RL。

P2 扩展

**建立认知，不独立完整推导**

BitFit、Prompt Tuning、Prefix Tuning、IA³、VeRA、OFT、BOFT、PiSSA、EVA、LoRA-GA、ReLoRA、LISA、LoHa、LoKr、MoLE、TIES、DARE。

趋势融入

**作为现代技术发展方向**

Sub-expert Adaptation、Native Multimodal PEFT、Diffusion LLM、VLA、World Model、FP4 微调、Reasoning RL、Agentic RL、持续学习与个性化模型。

## 配图规划

原文包含 28 张图片，其中大量为论文原始结果截图。新版建议控制在 12～15 张原创技术图，优先表现数学机制、张量形状、训练路径及系统资源关系。

| 图号     | 图片名称                        | 对应内容 |
| ------ | --------------------------- | ---- |
| 3.3-01 | 参数高效微调全局技术框架                | 引言   |
| 3.3-02 | 不同参数更新机制对比                  | 4.1  |
| 3.3-03 | Full FT 与 LoRA 前向反向路径       | 4.2  |
| 3.3-04 | Rank 与低秩更新空间                | 4.2  |
| 3.3-05 | 低秩适配技术演进                    | 4.2  |
| 3.3-06 | QLoRA 量化存储与计算路径             | 4.3  |
| 3.3-07 | 训练显存组成与资源优化                 | 4.3  |
| 3.3-08 | 原生 MoE 的参数适配结构              | 4.4  |
| 3.3-09 | 专家选择与共享低秩基底                 | 4.4  |
| 3.3-10 | 多模态模型的微调位置                  | 4.5  |
| 3.3-11 | 多模态 Token 与训练资源             | 4.5  |
| 3.3-12 | U-Net、DiT、MMDiT 微调          | 4.6  |
| 3.3-13 | 生成模型监督微调与 RL                | 4.6  |
| 3.3-14 | Shared Base 与 Multi-Adapter | 4.7  |
| 3.3-15 | Activated LoRA 与 KV Cache   | 4.7  |

配图统一采用纯白或透明背景，以矩阵、张量、模块和数据流为核心，减少装饰性图标，不直接复制论文中的大量 Benchmark 截图。

## 与全书其他章节的边界

| 关联章节                 | 本节负责                     | 不在本节展开                |
| -------------------- | ------------------------ | --------------------- |
| 2.4 Attention        | Attention 投影微调           | Attention 基础原理        |
| 2.5 Linear Attention | 状态与门控模块适配                | Linear Attention 算法推导 |
| 2.6 MoE              | 专家与 Router 微调            | MoE 基础结构              |
| 2.7 残差与循环            | 参数共享下的微调                 | 循环网络机制                |
| 2.9 多模态大模型           | Encoder、融合层和 Backbone 微调 | 多模态模型架构演进             |
| 2.10 新架构与预测式学习       | Diffusion、SSM、JEPA 等适配   | 生成与预测模型基础原理           |
| 3.1 后训练与学习范式         | 学习目标与参数更新关系              | 完整后训练流程               |
| 3.2 监督微调与指令学习        | SFT 的参数更新方式              | 数据构造与指令学习             |
| 后续强化学习章节             | PEFT-RL 的资源与更新机制         | PPO、GRPO 等完整推导        |
| 后续低精度训练章节            | 低精度与 PEFT 协同             | FP8、FP4 硬件实现          |
| 后续分布式训练章节            | PEFT 对通信量的影响             | 集合通信算法实现              |
| 14.5 KV Cache 管理     | aLoRA 与缓存兼容关系            | KV Cache 管理机制         |
| 14.11 多模态大模型推理       | 多模态 Adapter 交付           | 多模态推理引擎               |
| 14.12 非自回归与世界模型推理    | Diffusion Adapter 的部署关系  | 非自回归采样加速              |

## 最终 PLAN 目录

以下是去掉评审说明之后，可以直接放入 LLMSys 写作工程中的精简 PLAN。详细的数学推导、仿真要求和参考资料以本回答前面的完整规划为准。

**大纲范围**　全参数微调与内在学习维度；选择性、增量式、重参数化和混合参数高效微调；LoRA 与低秩学习空间优化；QLoRA 与低精度微调；激活、梯度及优化器状态优化；MoE 与稀疏模型微调；多模态大模型微调；Diffusion、DiT 与 Flow Matching 微调；参数高效强化学习、持续学习和动态 Adapter 部署。

**核心技术问题**　在不同基础模型架构、学习目标和硬件资源约束下，如何选择合适的参数更新空间，以较低的训练、存储、计算、通信和部署成本实现模型能力适配。

**贯穿模型写作切入点**　以 LLMSys-50B Dense、LLMSys-500B-A40 MoE 为全书主案例，以 VLM 和 DiT 为辅助架构。统一计算模型总参数量、可训练参数量、激活适配参数量、梯度、优化器状态、激活存储、FLOPs、分布式通信和 Adapter 部署成本。所有计算明确模型配置、训练精度、并行方式和估算假设。

## 全参数微调与高效学习

- Full Fine-Tuning 与全参数更新空间。
- Intrinsic Dimensionality、Intrinsic Rank 与低维学习空间。
- Selective、Additive、Reparameterization、Hybrid PEFT。
- BitFit、Layer Freeze、Sparse Fine-Tuning。
- Adapter、Prompt Tuning、Prefix Tuning、IA³。
- 参数效率、显存效率、计算效率、通信效率、学习效率与交付效率。
- 统一参数更新数学表达与高效微调分类。

## 低秩适配与学习空间优化

- LoRA 的低秩更新、前向传播、反向传播、初始化和权重合并。
- Rank、Alpha、Scaling、Target Modules 与学习容量。
- Attention、MLP、Embedding、LM Head 的微调目标选择。
- AdaLoRA 与动态秩预算分配。
- rsLoRA 与 Rank Scaling 稳定性。
- DoRA 与权重幅值、方向重参数化。
- LoRA+ 与非对称学习率及优化动态。
- PiSSA、EVA、LoRA-GA 与学习空间初始化。
- VeRA、OFT、BOFT、ReLoRA 与其他结构化更新方式。
- Dense 模型的低秩参数量、梯度、FLOPs 与学习能力分析。

## 量化微调与训练资源优化

- QLoRA 与冻结权重的低比特存储。
- NF4、Block-wise Quantization、Double Quantization、Paged Optimizer。
- 权重存储精度、计算精度与参数更新精度。
- LoftQ 与量化误差补偿。
- LoRA-FA 与激活存储优化。
- Activation Checkpointing、低精度优化器与 Offloading。
- GaLore、LISA 与资源高效的全参数学习。
- FP8、FP4、MXFP4、NVFP4 与 PEFT 协同。
- 区分 QLoRA、QAT 与低精度原生训练。
- Full FT、LoRA、QLoRA 的训练显存与计算成本分析。

## MoE 与稀疏模型微调

- 原生 MoE 微调与 Mixture of LoRA Experts 的区别。
- Attention、Shared Expert、Routed Expert、Router 的更新策略。
- Attention-only、Shared-only、All-expert LoRA。
- Selective Expert Fine-Tuning 与专家重要性。
- Expert-level、Sub-expert-level、Weight-level 参数选择。
- 专家间低秩参数共享与差异化 Rank 分配。
- Router 更新、专家激活分布与梯度不均衡。
- Grouped GEMM、Expert Parallelism 与 Adapter 计算。
- MoE 总适配参数、激活适配参数及分布式通信分析。
- Linear Attention、SSM、Recurrent Transformer 等混合架构的参数适配。

## 多模态大模型微调

- Vision Encoder、Audio Encoder、Projector、Connector、LLM Backbone 与 Modality Head。
- 感知、跨模态对齐、联合推理与生成能力的分模块适配。
- Projector-only、Encoder-only、LLM-only 与联合微调。
- 多模态 Hybrid Fine-Tuning。
- Native Multimodal、Omni 与多模态 MoE 的参数适配。
- Modality-specific Adapter 与共享 Adapter。
- 图像、视频、音频 Token 数量与训练资源。
- 冻结编码器、特征缓存及反向传播路径。
- VLA、JEPA 与世界模型中的任务特定适配。
- 多模态模型的参数量、激活显存及计算成本分析。

## Diffusion 与 Flow 模型微调

- 自回归、Diffusion、Flow Matching 的生成学习目标。
- U-Net、DiT、MMDiT 的参数更新机制。
- Text Encoder、VAE、Attention、MLP、条件投影与时空模块。
- DiT LoRA、Video LoRA、LoCon、LoHa、LoKr。
- DreamBooth 与主体、身份、概念和风格个性化。
- Textual Inversion 与概念 Embedding。
- ControlNet、IP-Adapter 与条件生成适配。
- Diffusion Language Model、视频生成模型、World Model 与 VLA Action Head 的微调。
- Diffusion-DPO、DDPO、Flow-GRPO、DiffusionNFT 与参数高效生成后训练。
- 时空 Token、Latent Cache、激活显存与多步生成成本。
- 区分随机时间步监督训练与多步 Rollout 强化学习。

## 能力适配与动态部署

- PEFT 在 SFT、DPO、RLVR、Reasoning RL、Agentic RL 中的应用。
- 参数高效微调与全参数微调的学习能力边界。
- Rank、目标模块、数据规模与收敛效率。
- 灾难性遗忘、原始能力保留与持续学习。
- Adapter Switching、Merging、Composition 与 Dynamic Routing。
- LoRAHub、MoLE、Mixture of LoRA Experts。
- Task Arithmetic、TIES、DARE 与模型增量组合。
- Activated LoRA 与基座 KV Cache 复用。
- Shared Base Model、Multi-LoRA Training 与 Multi-Adapter Serving。
- RL Policy、Reference、Rollout 的基座共享与 Adapter 同步。
- Agent 个性化、端侧适配及持续能力交付。
- 学习质量、训练资源和部署成本约束下的微调方法选择。

## 总结与思考

- 参数更新空间与模型学习容量。
- 参数效率、训练资源效率与模型交付效率之间的权衡。
- 不同模型架构的微调目标选择。
- Full FT、LoRA、QLoRA 与混合微调的适用条件。
- 基础模型能力适配与模块化持续交付。

## 写作约束

以技术问题驱动正文组织，不按照论文发表时间罗列算法。通过统一数学认知解释不同参数更新机制，并结合 Dense、MoE、多模态和 Diffusion 模型分析具体系统成本。

LoRA、QLoRA 为通用算法核心；原生 MoE、多模态与 Diffusion/Flow 为跨架构微调核心。

区分 PEFT、资源高效全参数训练、模型合并、学习目标与推理部署技术。避免将可训练参数量下降直接等价为显存、计算和通信同比下降。避免将 LoRA 与 Full FT 的能力等价推广至所有任务。

技术趋势融入对应小节，不单独堆砌未来算法。系统分析采用已冻结的主模型参数规范，辅助架构明确设计假设，理论计算与真实测量严格区分。

图形采用纯白或透明背景，强调数学矩阵、张量形状、模型结构、计算路径和资源组成。避免大量论文截图与重复性插图。

## 参考资料组织

按照正文七个小节分别建立 reference，优先采用原始论文、官方技术报告、官方框架文档和可复现工程实现。

重点阅读 LoRA、QLoRA、DoRA、GaLore、LoRA Without Regret、现代 MoE PEFT 研究、多模态 PEFT、DiT/Flow Matching 微调及 Activated LoRA 等资料。

在 reference 阶段核实论文版本、发表状态、技术机制、实验适用范围和工程支持情况，经确认后再进入 main 正文写作。
