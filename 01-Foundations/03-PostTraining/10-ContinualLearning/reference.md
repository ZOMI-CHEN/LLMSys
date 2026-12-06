<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.10 持续学习与能力演进

前面 3.1～3.9 解决的是一个基础大模型如何通过监督微调、偏好优化、强化学习、Agentic RL 和知识蒸馏获得新的能力。3.10 应该进一步回答一个更长期、更具有系统价值的问题：

**当大模型已经完成一轮训练并投入使用之后，如何持续获得新的知识、技能和推理能力，同时保持已有能力，并控制模型持续演进的计算成本？**

面向 2028 年的《大模型系统》，我认为这一节不仅需要介绍持续预训练和灾难性遗忘，还应该覆盖自生成训练数据、自我改进、经验学习、测试时训练、持续强化学习，以及模型全生命周期的能力演进机制。

## 2025—2026 年值得纳入的技术演进

结合截至 2026 年 12 月 5 日检索到的研究，我认为持续学习正在从传统的 **Data-driven Learning（数据驱动学习）**，进一步发展到 **Experience-driven Learning（经验驱动学习）**。

传统持续学习的重点是解决遗忘问题，而现在越来越多的研究开始关注学习信号从哪里来、模型能否主动学习，以及学习是否必须发生在离线训练阶段。

图 1：持续学习的能力边界扩展。各技术路线相互补充，并非严格的历史替代关系。

![持续学习的能力边界扩展。各技术路线相互补充，并非严格的历史替代关系](images/ScreenShot_2026-12-06_001521_548@2x.png)

### 最新研究带来的三个重要变化

**第一，持续学习不再只是新旧数据的混合训练。**

2026 年的《Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language Models》进一步研究了大规模跨语言持续预训练，说明 Replay 和梯度对齐仍然具有实际价值。这意味着传统持续学习并没有过时，而是在向大规模模型场景演进。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research

**第二，模型开始主动构建自己的学习任务。**

NeurIPS 2025 的 Absolute Zero 通过模型自主提出任务、解决任务和可验证奖励，实现不依赖额外人工任务数据或蒸馏数据的推理训练。2026 年 ACL 的 CoEvolve 则进一步探索 Agent 与训练数据的协同演进。

[image](https://www.google.com/s2/favicons?domain=https://papers.nips.cc\&sz=32)

papers.nips.cc+1

这类研究的意义不在于再提出一个 RL 算法，而是改变了后训练的数据供给机制。

**第三，训练与推理之间的边界开始变得模糊。**

2026 年 8 月的 Chain-of-Experience 探索如何通过测试阶段的交互经验持续改进模型表现；2026 年 10 月的 ASCENT 则研究如何将验证过的 Agent 经验通过自蒸馏转化为跨任务持续存在的权重更新。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

这些研究非常适合放在 3.10，但必须明确区分上下文适应、外部经验记忆与真正的模型参数更新。

截至目前，自我演进和在线测试时训练仍然属于活跃研究方向，不能将其描述为已经成熟的通用大模型生产范式。

## 重新确定 3.10 的核心技术主线

我建议整个章节围绕四个相互关联的问题展开：

**知识从哪里来？**

新数据、环境、模型生成、用户反馈

**能力如何更新？**

CPT、SFT、RL、蒸馏、TTT

**如何继续演进？**

评估、反馈、经验沉淀、新一轮学习

**如何保持旧能力？**

Replay、约束、隔离、能力回归测试

图 2：持续学习与能力演进的四个核心问题

![持续学习与能力演进的四个核心问题](images/ScreenShot_2026-12-06_001553_734@2x.png)

用一个统一的数学形式贯穿整个章节：

\\[ \theta\_{t+1} =\mathcal U(\theta_t,\mathcal D_t,\mathcal M_t,\mathcal F_t) \\]

其中：

| 符号                  | 含义               |
| ------------------- | ---------------- |
| \\(\theta_t\\)      | 当前版本的模型参数        |
| \\(\mathcal D_t\\)  | 新获得的训练数据         |
| \\(\mathcal M_t\\)  | 历史知识、样本及经验       |
| \\(\mathcal F_t\\)  | 人类、模型或环境提供的反馈    |
| \\(\mathcal U\\)    | SFT、RL、蒸馏等模型更新算子 |
| \\(\theta\_{t+1}\\) | 下一版本的模型参数        |

整个第三章介绍的各种后训练算法，在这里成为持续学习闭环中的更新方法，而不必重新介绍其算法原理。

这也是我认为 3.10 最有价值的章节定位。

## 最终 PLAN V1.0

建议正文采用六个核心小节，加一个章节小结。技术趋势直接融入对应小节，不再单独设置未来技术展望。

**3.10.1 持续学习与能力演进基础**

Continual Learning、Stability-Plasticity、Catastrophic Forgetting

**3.10.2 持续预训练与领域适应**

Continual Pretraining、Domain Adaptation、Data Replay

**3.10.3 持续后训练与能力保持**

Continual SFT、Continual RL、Model Editing、Model Merging

**3.10.4 自我改进与模型演进**

Self-Training、Self-Play、Self-Rewarding、Self-Curriculum

**3.10.5 经验学习与测试时训练**

Experiential Learning、Test-Time Training、Test-Time RL

**3.10.6 持续学习的系统闭环**

Experience Pipeline、Capability Evaluation、Model Lifecycle、Learning Flywheel

**本节小结**

### 持续学习与能力演进基础

**核心问题：为什么大模型不能通过不断训练新数据，自然地实现能力持续增长？**

首先从大模型生命周期切入，建立持续学习的基础认知，而不是直接介绍 EWC、Replay 等算法。

核心知识点：

- Continual Learning、Lifelong Learning、Online Learning 的联系与区别。
- Task-Incremental、Domain-Incremental、Temporal-Incremental Learning。
- Catastrophic Forgetting（灾难性遗忘）。
- Stability-Plasticity Dilemma（稳定性与可塑性困境）。
- Positive Transfer、Negative Transfer、Forward Transfer、Backward Transfer。
- 知识更新、技能提升、能力保持之间的区别。

建议图 3：持续学习中的稳定性与可塑性困境。曲线为概念示意，并非实验数据。

![持续学习中的稳定性与可塑性困境。曲线为概念示意，并非实验数据](images/ScreenShot_2026-12-06_001608_221@2x.png)

统一持续学习优化目标：

\\[ \mathcal L_t = \mathcal L\_{\mathrm{new}} +\lambda\mathcal L\_{\mathrm{retain}} +\beta\mathcal R(\theta_t,\theta\_{t-1}) \\]

其中，新任务损失负责学习新能力，保持损失负责保留已有能力，正则约束负责限制不必要的参数或行为变化。

在本小节建立这个统一公式，后续的 Replay、知识蒸馏、梯度约束和持续 RL 都可以在这一框架下解释。

**写作重点：** 不要写成传统机器学习持续学习综述，EWC 等经典方法只需要建立基本认知。

### 持续预训练与领域适应

**核心问题：已有一个训练完成的大模型，如何以较低的计算成本吸收新的知识，而不是重新预训练整个模型？**

这一小节保留原大纲中最有价值的内容。

| 技术                          | 写作重点                |
| --------------------------- | ------------------- |
| Continual Pretraining       | 从已有 Checkpoint 继续训练 |
| Domain-Adaptive Pretraining | 医疗、代码、金融、工业等领域适应    |
| Temporal Adaptation         | 随时间更新的事实与知识         |
| Learning Rate Re-warming    | 学习率重启及再次衰减          |
| Experience Replay           | 新旧训练数据混合            |
| Generative Replay           | 用模型生成历史知识样本         |
| Gradient Alignment          | 减少新旧任务之间的梯度冲突       |

统一数据分布：

\\[ \mathcal D_t = (1-\rho)\mathcal D\_{\mathrm{new}} +\rho\mathcal D\_{\mathrm{old}} \\]

这里将 \\(\mathcal D\\) 视为采样分布，\\(\rho\\) 表示历史数据的采样比例。

#### 持续预训练 Replay 配比仿真

下图采用 40% 的历史数据占比，后面的文本算例采用 20%。

![历史数据占总训练数据 40% 时的 Replay 配比与 FLOPs 示例](images/ScreenShot_2026-12-06_001626_772@2x.png)

新域 Token 预算（B）

历史数据占总训练数据比例

**20%**

0%

25%

50%

新数据

Replay

新域数据

**100.0B**

回放数据

**25.0B**

总训练数据

**125.0B**

全参数训练 FLOPs 粗略估算，仅考虑主要模型计算项

LLMSys-50B Dense

**37.50 ZFLOPs**

LLMSys-500B-A40 MoE

**30.00 ZFLOPs**

采用 C ≈ 6 × 激活参数量 × Token 数。未计入长序列 Attention、路由、通信、重计算等额外开销。

这里特别适合体现《大模型系统》的特点：增加 Replay 的比例不只是改变模型效果，也会改变训练预算、数据存储和集群资源消耗。

对于 Dense 和 MoE，需要进一步比较专家激活分布、领域数据引起的路由偏移，以及不同专家获得训练样本的差异。

**系统落脚点：** Checkpoint 恢复、优化器状态复用、学习率调度、数据版本管理、训练计算成本。

### 持续后训练与能力保持

**核心问题：大模型学习一个新技能时，如何避免原有推理、指令遵循、多模态理解及安全对齐能力下降？**

这里与 3.10.2 的主要区别是：前者重点关注知识和数据分布，本小节重点关注行为、技能和策略的持续更新。

建议按照能力保持的机制，而不是论文名称组织正文。

**数据级保持**

Replay、Generative Replay、历史轨迹混合

**行为级保持**

Knowledge Distillation、Reference Policy、KL 约束

**参数级保持**

PEFT、参数隔离、重要性约束、梯度投影

**结构级保持**

Adapter 隔离、专家扩展、MoE 路由保持

建议图 4：持续后训练的四类能力保持机制。

![持续后训练的四类能力保持机制](images/ScreenShot_2026-12-06_001638_734@2x.png)

主要内容包括 Continual SFT、Continual Preference Optimization、Continual RL、Self-Distillation for Retention，并适当补充 Model Editing 和 Model Merging。

这里必须区分不同基础模型。

| 模型类型                   | 持续学习重点               |
| ---------------------- | -------------------- |
| Dense LLM              | 共享参数冲突、全参更新、LoRA 隔离  |
| MoE LLM                | 专家遗忘、专家扩展、路由漂移、共享层遗忘 |
| Multimodal LLM         | 跨模态能力退化、视觉语言对齐保持     |
| Diffusion / Flow Model | 概念遗忘、风格干扰、条件生成能力保持   |

例如，多模态模型学习新的视觉任务之后，原有 OCR、视觉定位、图像描述能力不一定能够保持。2024 年的 CoIN Benchmark 和 CVPR 2026 的 Multimodal Continual Instruction Tuning with Dynamic Gradient Guidance，都直接研究了这一问题。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+1

对于 MoE，不应该简单地认为有独立专家就不存在灾难性遗忘。Router、共享 Attention、共享专家，以及同一专家承担多个任务，都可能导致已有能力退化。

Model Editing 和 Model Merging 不需要展开 ROME、MEMIT、TIES 等方法的完整数学推导。

**系统落脚点：** 更新参数范围、历史模型副本、专家通信、权重版本管理、能力回归测试。

### 自我改进与模型演进

**核心问题：当高质量人类数据越来越难获取时，大模型能否主动创造自己的学习信号？**

这是我认为原有大纲中最重要的缺失内容，也是面向 2028 年值得重点撰写的部分。

建议以学习信号的来源变化组织内容。

| 学习范式                    | 监督信号来源          |
| ----------------------- | --------------- |
| Supervised Learning     | 人工标注与专家示范       |
| Teacher-guided Learning | 更强教师模型          |
| Self-Training           | 自身生成的训练样本       |
| Self-Rewarding          | 模型产生评价信号        |
| Self-Play               | 自身或多个模型之间的交互    |
| Self-Curriculum         | 自主构建适合当前能力的任务   |
| Self-Evolution          | 数据、任务、反馈与模型持续迭代 |

建议图 5：自我改进的学习闭环。可靠的验证信号是避免错误自我强化的重要条件。

![自我改进的学习闭环。可靠的验证信号是避免错误自我强化的重要条件](images/ScreenShot_2026-12-06_001650_130@2x.png)

建议重点讲清楚三条技术路线。

**第一条：从自身生成的数据中学习。** 从 STaR、Self-Training、Rejection Sampling Fine-Tuning 到迭代式自蒸馏。重点不再是介绍如何计算 SFT Loss，而是训练数据如何通过模型能力不断迭代。

**第二条：从自主构建的任务中学习。** 介绍 Self-Play、Absolute Zero、Self-Curriculum 和 CoEvolve。模型不只是回答问题，还可以产生新的任务、调节任务难度、验证任务结果。

**第三条：从自身反馈中学习。** 介绍 Self-Rewarding、Self-Critique、Self-Verification，并讨论为什么模型生成反馈不一定等于获得正确的监督信号。

本小节还必须引入三个风险：Model Collapse（模型坍塌）、Reward Bias（奖励偏差）、Error Accumulation（错误累积）。

尤其是 Recursive Self-Improvement（递归自我改进），应明确指出：

> 能够迭代自我训练，不代表能够无限提升能力。模型可能受限于初始能力、探索空间、验证器质量和外部信息来源。

**系统落脚点：** Synthetic Data Pipeline、Rollout Engine、Verifier、数据去重与筛选、有效训练 Token 成本。

### 经验学习与测试时训练

**核心问题：模型能否在部署后，通过完成真实任务的经验持续学习，而不是每次推理都从相同能力状态开始？**

这是目前非常活跃的研究方向。但写这一节时，最容易犯的错误是把 Memory、Test-Time Scaling、Test-Time Training 和 Continual Learning 混为一谈。

建议首先建立清晰的分类。

**第一层：上下文适应**

历史上下文

固定权重模型

输出

In-Context Learning、Reflection。权重不变，适应可能随上下文消失。

**第二层：外部经验学习**

经验记忆库

固定权重模型

Experience Memory、Skill Library、经验检索。经验能够跨任务持久化，但权重不一定改变。

**第三层：参数级学习**

模型 θₜ

经验驱动训练

模型 θₜ₊₁

Test-Time Training、Test-Time RL、Online Self-Distillation。参数更新可能是临时的，也可能跨任务保持。

建议图 6：部署阶段的三种学习机制，区别在于知识的存储位置及更新的持久性。

![部署阶段的三种学习机制，区别在于知识的存储位置及更新的持久性](images/ScreenShot_2026-12-06_001707_030@2x.png)

重点知识点：

- Experiential Learning：从历史任务的成功与失败中抽象可复用经验。
- Experience Consolidation：经验筛选、去重、归纳及知识内化。
- Test-Time Training（TTT）：利用测试阶段输入或反馈进行参数更新。
- Test-Time Reinforcement Learning（TTRL）：利用测试阶段可构造的奖励进行策略优化。
- Online Self-Distillation：将验证后的新经验逐步内化到模型参数。
- Online Adaptation：在线适应、个性化适应及跨任务持续学习。

其中，NeurIPS 2025 的 TTRL 是值得深入介绍的代表性研究，它展示了在缺乏显式人工答案标签的测试数据上开展强化学习的可能性。2026 年的 ASCENT 则进一步将长轨迹经验、验证和自蒸馏结合。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+1

还应该明确几个容易混淆的概念：

| 方法                           | 更新参数 | 跨任务积累      |
| ---------------------------- | ---- | ---------- |
| Test-Time Scaling            | 通常否  | 不一定        |
| In-Context Learning          | 否    | 通常受上下文限制   |
| RAG                          | 否    | 取决于知识库是否更新 |
| Agent Memory                 | 不一定  | 可以         |
| Test-Time Training           | 是    | 不一定        |
| Continual Test-Time Training | 是    | 是          |
| Continual Post-Training      | 是    | 是          |

这里不要深入介绍 RAG 和 Agent Memory 的工程实现，否则会与后续应用系统章节重复。

**系统落脚点：** 训练与推理资源共享、在线梯度计算、Adapter 热更新、用户隔离、经验存储、模型漂移及更新回滚。

### 持续学习的系统闭环

**核心问题：如何把前面所有后训练方法组织成一个可持续演进的大模型系统？**

这一节应该成为整个第三章的最终收束点。

建议图 7：大模型持续学习与后训练的系统闭环，也是第三章的总结性架构图。

![大模型持续学习与后训练的系统闭环，也是第三章的总结性架构图](images/ScreenShot_2026-12-06_001719_150@2x.png)

系统闭环中应该包含六个关键环节：

| 环节                    | 系统核心问题                  |
| --------------------- | ----------------------- |
| Experience Collection | 如何记录有效交互轨迹及失败经验         |
| Data Curation         | 如何验证、筛选、去重和回放           |
| Continual Training    | 如何选择 CPT、SFT、RL、KD 更新路径 |
| Capability Evaluation | 如何识别新能力收益与旧能力退化         |
| Model Release         | 如何进行版本管理、灰度发布与回滚        |
| Feedback Loop         | 如何将真实反馈转化为下一轮学习信号       |

最后建立一个持续学习的系统优化目标：

\\[ \begin{aligned} \max\_{\theta\_{t+1}}\quad &\Delta Q\_{\mathrm{new}}\\\ \text{s.t.}\quad &F\_{\mathrm{old}}\leq \epsilon\\\ &Q\_{\mathrm{safety}}\geq \tau\\\ &C\_{\mathrm{update}}\leq B \end{aligned} \\]

其中，新模型应该尽可能增加新能力，同时满足旧能力遗忘、安全质量和更新计算预算等约束。

整个模型演进不再只是追求 Loss 下降或者 Benchmark 分数增长，而是追求**在既有能力和资源约束下，实现可验证的能力持续增长。**

## 贯穿模型与统一仿真案例

延续《大模型系统》的统一模型规格：

Dense 基础模型

**LLMSys-50B**

50B 总参数

重点分析共享参数冲突与训练成本

MoE 基础模型

**LLMSys-500B-A40**

500B 总参数 / 40B 激活

重点分析专家更新与路由漂移

我建议不再为每个小节构造一个全新的案例，而是统一构造一个跨版本的能力演进过程。

| 模型版本 | 新增学习目标      | 学习方法                        |
| ---- | ----------- | --------------------------- |
| V0   | 已有通用基础能力    | 初始模型                        |
| V1   | 新时间知识与领域知识  | Continual Pretraining       |
| V2   | 工业代码与专业工具调用 | Continual SFT               |
| V3   | 长程推理与复杂任务   | Continual RL                |
| V4   | 自生成任务及验证反馈  | Self-Improvement            |
| V5   | 新环境中的交互经验   | Experiential Learning / TTT |

每个版本都评估此前所有任务，而不是只评估新增任务。

### 统一评估矩阵

### 跨版本能力评估矩阵

![V0 至 V5 在六类能力上的教学评估矩阵](images/ScreenShot_2026-12-06_001731_604@2x.png)

示例仿真分数，用于解释评估方法，不代表实测结果。

低能力

中等

高能力

设 \\(A\_{t,j}\\) 表示第 \\(t\\) 轮学习后，在任务 \\(j\\) 上的评估结果。

平均历史能力：

\\[ \mathrm{ACC}\_t=\frac{1}{t+1} \sum\_{j=0}^{t}A\_{t,j} \\]

平均遗忘量（非负定义）：

\\[ F_t=\frac{1}{t} \sum\_{j=0}^{t-1} \max\left(0,\max\_{j\leq k\<t} A\_{k,j}-A\_{t,j}\right) \\]

除此之外，还需要记录：

| 系统指标                     | 分析内容                  |
| ------------------------ | --------------------- |
| New Capability Gain      | 新任务的能力提升              |
| Forgetting Rate          | 历史能力退化程度              |
| Training FLOPs           | 每轮能力更新的计算量            |
| Replay Ratio             | 历史数据回放比例              |
| Rollout Tokens           | 自生成数据及环境交互开销          |
| Updated Parameters       | 实际更新的参数规模             |
| Storage Cost             | 历史 Checkpoint、轨迹与数据存储 |
| Update Latency           | 从发现能力缺陷到发布新模型的时间      |
| Cost per Capability Gain | 单位能力增益的系统成本           |

最后一个指标可以作为全书系统分析的延伸，但只适合在固定评估任务、固定能力评分体系下使用，不能将不同领域的 Benchmark 分数直接等价相加。

建议对 Replay 做两组实验：一组固定新域 Token 预算，研究额外 Replay 的成本与收益；另一组固定总训练 Token 预算，研究新旧数据之间的取舍。这样能够避免实验比较不公平。

## 与第三章其他小节的边界

由于 3.10 是第三章的最后一节，必须特别避免前面已经讲过的内容再次出现。

| 前序章节                  | 前序章节解决的问题      | 3.10 的新增视角    |
| --------------------- | -------------- | ------------- |
| 3.1 后训练与学习范式          | 后训练是什么         | 后训练如何持续发生     |
| 3.2 监督微调与指令学习         | 如何学习指令和行为      | 如何连续学习多个任务    |
| 3.3 参数高效微调            | 如何低成本更新参数      | 如何利用参数隔离保持旧能力 |
| 3.4 奖励建模与偏好优化         | 如何构建奖励和偏好      | 如何持续获得可靠反馈    |
| 3.5 强化学习基础            | RL 基础数学原理      | 不再展开          |
| 3.6 大模型 RL 算法         | 如何进行策略优化       | 如何持续更新策略      |
| 3.7 RL 稳定性与探索         | 单轮训练的稳定性       | 跨训练轮次的长期能力稳定性 |
| 3.8 Agentic RL 与长轨迹学习 | 如何从长轨迹学习       | 如何跨任务积累并内化经验  |
| 3.9 知识蒸馏与能力迁移         | 如何进行能力迁移       | 如何迭代迁移并保持历史能力 |
| **3.10 持续学习与能力演进**    | **如何构建长期学习闭环** | **第三章最终收束**   |

特别是 3.8、3.9 和 3.10，三者之间可以形成非常清晰的逻辑：

**3.8 Agentic RL 与长轨迹学习**

从复杂任务和环境交互中获得能力。

**3.9 知识蒸馏与能力迁移**

将获得的知识和能力迁移、压缩及内化。

**3.10 持续学习与能力演进**

让学习与迁移持续发生，并保持已有能力。

## reference.md 核心参考资料规划

以下是本轮建议优先纳入的研究入口。正式撰写 reference.md 时，再按照六个正文小节补充论文实验图、官方代码与技术教程。

| 年份   | 参考资料                                                                                                                                                                                                                                                | 对应章节     |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| 2020 | [Don't Stop Pretraining](https://arxiv.org/abs/2004.10964?utm_source=chatgpt.com)                                                                                                                                                                   | 3.10.2   |
| 2022 | [STaR: Self-Taught Reasoner](https://arxiv.org/abs/2203.14465?utm_source=chatgpt.com)                                                                                                                                                               | 3.10.4   |
| 2024 | [Simple and Scalable Strategies to Continually Pre-train LLMs](https://arxiv.org/abs/2403.08763?utm_source=chatgpt.com)                                                                                                                             | 3.10.2   |
| 2024 | [LEMoE: Lifelong Model Editing](https://aclanthology.org/2024.emnlp-main.149/?utm_source=chatgpt.com)                                                                                                                                               | 3.10.3   |
| 2024 | [CoIN: Continual Instruction Tuning Benchmark](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6a45500d9eda640deed90d8a62742be5-Abstract-Datasets_and_Benchmarks_Track.html?utm_source=chatgpt.com)                                      | 3.10.3   |
| 2025 | [Towards Lifelong Learning of Large Language Models: A Survey](https://doi.org/10.1145/3716629?utm_source=chatgpt.com)                                                                                                                              | 3.10.1   |
| 2025 | [Continual Learning of LLMs: A Comprehensive Survey](https://doi.org/10.1145/3735633?utm_source=chatgpt.com)                                                                                                                                        | 3.10.1–3 |
| 2025 | [Absolute Zero: Reinforced Self-play Reasoning](https://papers.nips.cc/paper_files/paper/2025/hash/9837dc00ff67d176373268ed48042d49-Abstract-Conference.html?utm_source=chatgpt.com)                                                                | 3.10.4   |
| 2025 | [TTRL: Test-Time Reinforcement Learning](https://arxiv.org/abs/2504.16084?utm_source=chatgpt.com)                                                                                                                                                   | 3.10.5   |
| 2026 | [Continual Learning in LLMs: Methods, Challenges, and Opportunities](https://arxiv.org/abs/2603.12658?utm_source=chatgpt.com)                                                                                                                       | 3.10.1   |
| 2026 | [Revisiting Replay and Gradient Alignment](https://proceedings.mlr.press/v330/abbes26a.html?utm_source=chatgpt.com)                                                                                                                                 | 3.10.2   |
| 2026 | [Multimodal Continual Instruction Tuning with Dynamic Gradient Guidance](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Multimodal_Continual_Instruction_Tuning_with_Dynamic_Gradient_Guidance_CVPR_2026_paper.html?utm_source=chatgpt.com) | 3.10.3   |
| 2026 | [CoEvolve: Training LLM Agents via Agent-Data Mutual Evolution](https://aclanthology.org/2026.acl-long.1055/?utm_source=chatgpt.com)                                                                                                                | 3.10.4   |
| 2026 | [Chain-of-Experience for Continual LLM Improvement](https://arxiv.org/abs/2608.18027?utm_source=chatgpt.com)                                                                                                                                        | 3.10.5   |
| 2026 | [ASCENT: Online Test-Time Training](https://arxiv.org/abs/2610.05303?utm_source=chatgpt.com)                                                                                                                                                        | 3.10.5   |
| 2026 | [Continual Learning Exam](https://arxiv.org/abs/2610.33956?utm_source=chatgpt.com)                                                                                                                                                                  | 3.10.6   |

其中 2026 年下半年的部分论文仍属于预印本研究，适合用于解释前沿技术方向，不适合作为已经得到充分产业验证的结论。

本轮已检索近期论文及代表性会议资料，但尚未逐篇完成全文公式、实验设置与图表的核查；尤其是 Diffusion / Flow Model 的持续学习，需要在 reference 阶段专项补充文献。

**从人类提供监督信号，到模型利用奖励学习，再到模型从环境获取经验、迁移能力，最终形成持续学习的系统闭环。**
