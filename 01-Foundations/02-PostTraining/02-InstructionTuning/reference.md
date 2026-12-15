<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.2 监督微调与指令学习

## 目录大纲

**大纲范围**　监督微调目标与基本训练流程；Instruction Tuning、Conversation Modeling、Chat Template、Teacher Forcing；Loss Masking、Completion-only Loss、Assistant-only Loss、Weighted SFT 与 Dynamic Fine-Tuning；Reasoning SFT、Cold-start SFT、Rejection Sampling Fine-Tuning、Tool Calling 与 Agent Trajectory SFT；监督微调的训练计算、存储分析、数据规模、泛化能力及学习边界。

**贯穿模型写作切入点**　采用 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 两类模型，以大模型系统知识问答与显存计算工具调用为统一案例。 从普通指令学习扩展至多轮对话、推理过程及 Agent 交互轨迹，持续追踪输入序列、监督目标、Loss Mask、有效监督 Token 与训练计算量。 所有仿真参数均明确标记为教学假设，不作为真实模型训练数据或实测性能指标。

**状态**　PLAN 与 Reference 已确认，已进入正式正文。

**章节定位**　监督微调是现代大模型后训练的重要训练环节，通过目标示范与监督信号塑造模型行为、激发基础能力、迁移知识技能，并为推理学习和智能体学习提供初始策略。随着基础模型能力增强，监督微调逐渐从传统指令遵循扩展到推理过程、结构化动作和复杂交互轨迹学习，并与强化学习、知识蒸馏构成多阶段后训练流程。

**核心技术问题**　如何通过有效监督信号将预训练模型的基础能力转化为符合目标需求的模型行为，并进一步实现推理技能和复杂交互能力的学习与迁移。

**技术演进主线**　从指令遵循到能力激发，从单轮回答到多轮交互，从结果监督到推理与决策轨迹监督，从固定监督到动态监督优化，从独立监督微调到多阶段后训练。

### 监督微调基本原理

用同一目标序列对照预训练、SFT 的监督方式，并追踪 Teacher Forcing 下的预测位置。

从 Base Model 与 Post-trained Model 的行为差异出发，介绍监督微调的定义、训练目标与训练流程。区分预训练、继续预训练、中训练和监督微调，建立 Teacher Forcing、Next Token Prediction 与条件化监督学习的统一数学表达。

以 FLAN、InstructGPT 和 LIMA 为代表，介绍 Instruction Tuning 的发展、表层对齐假设、能力激发和能力获取的关系。讨论基础模型能力增强后 SFT 的角色变化，避免将参数规模作为是否需要监督微调的唯一依据。

重点图片：预训练与监督微调的目标差异；SFT 在现代大模型后训练中的位置。

### 指令学习与对话建模

用统一的问答和显存计算工具调用示例说明 Chat Template 怎样组织角色、对话轮次和动作输出。

介绍 Instruction-Response、Prompt-Completion、Conversation Modeling 等训练数据组织方式，以及 Chat Template、Role Token、特殊 Token、System/User/Assistant/Tool 的语义与序列表示。

从单轮指令学习扩展到多轮对话、结构化输出、工具调用与工具执行结果。使用统一的大模型显存计算案例展示结构化训练数据经过 Chat Template 和 Tokenizer 转化为训练序列的过程。

分析训练和推理阶段对话模板一致性的重要性，建立对话格式与模型行为之间的关系。

重点图片：结构化对话数据到 Token 训练序列的转换流程。

### 监督信号与损失优化

沿同一批序列比较 Completion-only、Assistant-only 和动态加权时的有效监督位置。

建立统一的带 Mask 与权重的监督学习目标，解释交叉熵、负对数似然、Teacher Forcing、Full Sequence Loss、Completion-only Loss、Assistant-only Loss。

区分 Attention Mask 与 Loss Mask，分析直接监督 Token 与上下文 Token 在前向计算、损失计算和反向传播中的作用。

介绍 Weighted SFT、Dynamic Fine-Tuning，并适当延伸至 Compatibility-Aware DFT，统一分析监督权重对目标 Token 梯度的影响，以及示范数据与模型当前能力之间的兼容性。

重点图片：多轮对话与工具调用的 Loss Masking；标准 SFT 与 DFT 的梯度特性对比。

### 推理与智能体监督学习

区分推理冷启动、拒绝采样微调及 Agent 多轮轨迹中的可学习内容。

介绍从指令监督到推理过程与决策轨迹监督的技术演进，包括 Reasoning SFT、Long-CoT SFT 和 Cold-start SFT，解释推理过程监督如何为后续强化学习提供初始策略。

介绍 Rejection Sampling Fine-Tuning，通过教师模型或当前模型生成候选轨迹，经规则、Verifier 或环境反馈筛选后进行监督学习，明确 RFT 与 RL 在训练信号、采样与参数更新方式上的区别。

介绍 Tool Calling SFT 与 Agent Trajectory SFT，建立任务状态、历史观察、工具调用、模型动作、执行反馈与最终回答的统一序列表示，分析模型如何学习多步行为、错误恢复和任务终止。

将 2026—2028 年长程推理、真实环境交互、多 Agent 协作以及 SFT 与 RL 交替训练的技术趋势融入上述内容，不单独设立未来趋势小节。

重点图片：监督学习对象的演进；生成、验证、筛选与监督微调闭环；Agent 交互轨迹与行为监督。

### 监督微调的训练分析

按有效监督 Token 比例、序列长度和模型配置分列计算量与激活存储。

采用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为贯穿模型，分别设置 Instruction SFT、Reasoning SFT 和 Agent SFT 的训练场景。

统一计算样本数量、平均序列长度、Epoch、总训练 Token、有效监督 Token 与近似训练 FLOPs，分析监督信号密度、长序列训练以及 Dense/MoE 模型结构对训练计算和存储需求的影响。

明确模型激活参数量与训练计算量之间的近似关系，以及模型总参数量与权重、梯度、优化器状态之间的关系。解释 Loss Masking 不会等比例降低 Transformer 计算量。

讨论 SFT 数据规模、数据质量、学习率、训练轮数、灾难性遗忘、分布偏移和泛化能力之间的关系，明确监督学习的能力边界，并自然衔接后续偏好学习、强化学习和知识蒸馏章节。

重点图片：两类贯穿模型的 SFT 计算量对比；序列长度、监督比例与训练负载的仿真分析。

## 章节定位与写作思路

**我的建议是将 SFT 明确定义为现代大模型后训练中的一个重要训练环节。** 它具有独立的训练目标、数据组织方式、训练流程和能力交付要求，也可以在不同后训练阶段反复执行。

你的理解并没有落后。真正发生变化的是 SFT 承担的职责：随着基座模型能力增强，传统通用指令微调的边际收益可能下降，但推理冷启动、专家能力迁移、结构化输出和 Agent 交互学习，又为 SFT 带来了新的训练目标。

因此，3.2 应该围绕三个核心问题展开：

- **学习目标：** 为什么具备强大基础能力的模型仍然需要监督微调？
- **学习机制：** 如何通过数据组织、监督信号和损失函数塑造模型行为？
- **学习演进：** SFT 如何从传统指令学习发展到推理学习和 Agent 轨迹学习？

不需要为了体现技术先进性而堆积大量 SFT 算法，也不需要将 2026—2028 年的技术趋势单独作为一个小节，而应该融入整体技术演进过程中。

## 章节定位

3.1 后训练与学习范式负责建立整个后训练的全局认知，3.2 则是正式进入具体训练方法的第一节。

本节需要建立如下技术认知：

**预训练赋予模型基础能力，监督微调通过目标示范塑造模型行为，强化学习通过采样与反馈进一步优化模型策略，知识蒸馏实现模型间的能力迁移。**

这些训练环节并不是严格的单向关系，而是可以根据训练目标交替组织。

### 图 1：SFT 在现代大模型后训练中的位置

![SFT 在现代大模型后训练中的位置](images/post-training-sft.png)

典型多阶段后训练流程示意，并非所有模型必须遵循的固定顺序。

## 核心技术演进主线

本节不按照论文发表的时间顺序组织，而是按照**监督学习对象与监督机制的演进**组织。

| 演进维度 | 传统 SFT | 现代 SFT          |
| ---- | ------ | --------------- |
| 学习目标 | 指令遵循   | 行为塑造、能力迁移       |
| 监督对象 | 单轮回答   | 推理与决策轨迹         |
| 监督来源 | 人工标注   | 人类、教师模型、自生成数据   |
| 监督机制 | 固定交叉熵  | Masking、加权、动态监督 |
| 交互方式 | 静态问答   | 多轮对话与环境交互       |
| 训练组织 | 独立微调   | 多阶段、迭代式后训练      |
| 系统负载 | 短序列训练  | 长推理、多轮交互序列训练    |

其中第四节是体现现代大模型技术发展趋势的重点，第一节和第三节是数学认知的基础。

## 各小节详细写作规划

### 监督微调基本原理

**核心问题：为什么已经完成预训练的大模型还需要监督微调？**

从预训练模型与后训练模型的行为差异开始，解释监督微调并不是重新进行一次大规模预训练，而是利用特定数据分布与监督目标调整模型。

主要内容：

- Supervised Fine-Tuning 的基本定义与训练目标。
- 预训练、继续预训练（CPT）、中训练（Mid-training）与 SFT 的区别。
- Base Model、Instruct Model、Reasoning Model 的关系。
- Teacher Forcing 与自回归监督学习。
- Instruction Tuning 与表层对齐假设。
- 能力激发（Capability Elicitation）与能力获取（Capability Acquisition）。

#### 图 2：预训练与监督微调的目标差异

![预训练与监督微调的目标差异](images/pretrain-sft-objectives.png)

SFT 的条件输入与目标输出可以采用不同监督权重；此处以回答监督为例。

**统一数学表达**

设监督数据集为：

\\[ \mathcal D=\\{(x_i,y_i)\\}\_{i=1}^{N} \\]

其中 \\(x_i\\) 表示指令或者上下文，\\(y_i\\) 表示期望的模型输出。

监督学习目标为：

\\[ \mathcal L\_{\mathrm{SFT}}(\theta)= -\mathbb E\_{(x,y)\sim\mathcal D} \left[ \sum\_{t=1}^{|y|} \log p\_\theta(y_t\mid x,y\_{\<t}) \right] \\]

解释 Teacher Forcing 如何使用真实目标序列构建预测条件，以及它与自回归推理的区别。

**经典技术案例**

FLAN、InstructGPT 和 LIMA 三篇代表性工作即可。重点讨论 LIMA 的表层对齐假设，以及为什么该假设不能解释所有知识学习和复杂技能迁移现象。

不需要详细罗列 Alpaca、Vicuna、Dolly 等历史模型。

### 指令学习与对话建模

**核心问题：自然语言指令、多轮对话与工具调用，如何被转换为模型能够学习的监督数据？**

这一节从简单的指令问答出发，逐渐扩展到现代大模型的交互形式。

| 数据组织形式              | 输入        | 监督目标               |
| ------------------- | --------- | ------------------ |
| Instruction         | 自然语言指令    | 回答                 |
| Conversation        | 历史对话      | Assistant Response |
| Structured Output   | 指令与约束     | JSON、代码等           |
| Tool Calling        | 上下文与工具描述  | 工具名称和参数            |
| Multi-turn Tool Use | 对话与工具执行结果 | 后续动作和回答            |

重点讲解 Chat Template、Role Token、System/User/Assistant/Tool、特殊 Token、EOS/EOT，以及不同对话轮次的序列组织。

**建议贯穿案例：使用大模型分析 GPU 显存需求。**

```
System:
你是一名大模型系统工程师，可以调用计算工具。

User:
50B 模型采用 BF16 存储，需要多少显存？

Assistant:
调用 calculate({"parameters": 50e9, "bytes": 2})

Tool:
100000000000 bytes

Assistant:
仅模型权重需要约 100 GB 显存，
尚未包含 KV Cache 和运行时开销。
```

同一个案例可以持续用于后面的 Loss Masking、Tool Calling 和 Agent SFT，不必为不同知识点重新设计案例。

#### 图 3：从指令数据到训练序列

![从指令数据到训练序列](images/chat-template-pipeline.png)

这一节需要以实际训练框架为参考，说明 Chat Template 如何影响训练结果，以及训练和推理阶段格式不一致为什么可能导致模型行为异常。

### 监督信号与损失优化

**核心问题：在一个完整训练序列中，哪些 Token 应该被监督，以及如何优化这些监督信号？**

这是整个 3.2 最重要的数学部分。

首先建立统一的带权重和 Mask 的监督学习目标：

\\[ \mathcal L= -\frac{ \sum\_{i,t}m\_{i,t}w\_{i,t} \log p\_\theta(y\_{i,t}\mid y\_{i,\<t}) }{ \sum\_{i,t}m\_{i,t} } \\]

其中：

- \\(m\_{i,t}\\)：监督 Mask，决定当前 Token 是否参与直接监督。
- \\(w\_{i,t}\\)：监督权重，决定当前 Token 对优化目标的相对贡献。

这里使用按有效 Token 数归一化的形式，实际 Weighted SFT 也可以选择按权重和归一化，需要在正文中明确采用的定义。

在此基础上统一解释 Full Sequence Loss、Completion-only Loss、Assistant-only Loss、Weighted SFT 和 Dynamic Fine-Tuning。

#### 图 4：不同监督方式下的 Loss Masking

![不同监督方式下的 Loss Masking](images/sft-loss-masking.png)

直接监督 Token

仅作为上下文

这里必须重点解释两个容易被误解的知识点：

第一，Loss Masking 与 Attention Masking 是完全不同的概念。

第二，被 Loss Mask 屏蔽的 Token 仍然可能参与前向计算和梯度传播，因此减少有效监督 Token 并不等同于等比例减少训练计算量。

#### 新型监督优化算法

建议重点介绍 DFT，不需要为了追求新颖性而罗列大量相似工作。

标准 SFT：

\\[ \mathcal L\_{\mathrm{SFT}}=-\log p_t \\]

Dynamic Fine-Tuning：

\\[ \mathcal L\_{\mathrm{DFT}}= -\operatorname{sg}(p_t)\log p_t \\]

其中 \\(\operatorname{sg}\\) 表示停止梯度传播。

#### 图 5：SFT 与 DFT 梯度特性对比

DFT 是值得纳入教材的近期算法，因为它真正修改了监督学习的优化机制，而不只是改变数据组织形式。Hugging Face TRL 目前也已经提供 DFT 作为可选损失函数。

[SFT 与 DFT 梯度交互实验](images/sft-lab.html?mode=gradient)。

2026 年进一步出现了 Compatibility-Aware Dynamic Fine-Tuning，讨论训练示范与模型当前策略之间的兼容性问题，可以作为 DFT 的延伸阅读。

[Compatibility-Aware DFT 原文 §3](https://arxiv.org/html/2606.11206#S3)。

### 推理与智能体监督学习

**核心问题：现代大模型的 SFT 如何从学习正确答案，发展到学习推理过程与复杂决策行为？**

这是体现 2025—2028 年技术演进的重点小节。

#### 图 6：SFT 学习对象的演进

![SFT 学习对象的演进](images/sft-supervision-evolution.png)

输入上下文

监督目标

环境反馈

建议围绕以下三种学习方式展开。

#### Reasoning SFT 与 Cold-start SFT

解释从答案学习到推理轨迹学习的过程，包括 Long-CoT、推理数据监督、反思和自我修正数据，以及如何为后续 Reasoning RL 提供合理的初始策略。

可以统一表示为：

\\[ p\_\theta(r,y\mid x) = p\_\theta(r\mid x) p\_\theta(y\mid x,r) \\]

其中 \\(r\\) 表示推理过程，\\(y\\) 表示最终回答。

重点解释推理轨迹的质量并不能仅由长度决定，正确答案也不保证中间推理过程一定正确。

#### Rejection Sampling Fine-Tuning

介绍拒绝采样微调（RFT），模型或者教师模型针对同一个问题生成多个候选回答，通过规则、Verifier 或环境反馈筛选优质数据，再进行监督训练。

#### 图 7：生成、验证与监督学习闭环

![生成、验证与监督学习闭环](images/rejection-sampling-loop.png)

重点区分 RFT 与 RL：

| 比较维度   | RFT      | RL                 |
| ------ | -------- | ------------------ |
| 优质轨迹获取 | 采样与筛选    | 策略采样与奖励评价          |
| 训练信号   | 筛选后的目标序列 | Reward、Advantage 等 |
| 参数更新   | 监督学习目标   | 强化学习目标             |
| 失败样本   | 通常过滤或修正  | 可以用于策略更新           |
| 模型探索   | 依赖候选采样   | 与策略优化相结合           |

RFT 可以与 RL 交替执行，两者不是相互排斥的训练方法。

#### Agent Trajectory SFT

在传统 Tool Calling SFT 的基础上，进一步介绍智能体如何学习连续动作、工具选择、环境反馈、错误恢复以及任务终止。

将 Agent 交互轨迹表示为：

\\[ \tau=(s_0,a_0,o_1,a_1,\ldots,o_T,a_T) \\]

其中 \\(s_0\\) 是初始任务状态，\\(a_t\\) 是智能体动作，\\(o_t\\) 是环境观察。

对应的行为监督目标可以表示为：

\\[ \mathcal L\_{\mathrm{Agent}}= -\sum\_{t=0}^{T} \log \pi\_\theta(a_t\mid h_t) \\]

其中 \\(h_t\\) 表示当前交互历史。

如果动作采用自回归 Token 序列表示，则进一步分解为动作内部各个 Token 的监督损失。

#### 图 8：Agent 交互轨迹的监督机制

![Agent 交互轨迹的监督机制](images/agent-trajectory-sft.png)

未来 Agent SFT 的重点可能进一步转向长程任务、真实环境轨迹、失败恢复和多 Agent 协作。这些趋势自然融入正文即可。

需要注意的是，本节讲的是**如何监督学习 Agent 的行为**，不展开 Agentic RL 的在线探索、奖励设计与策略优化。

### 监督微调的训练分析

**核心问题：SFT 的学习目标发生变化之后，对训练系统产生了什么影响？**

继续使用全书统一的两个贯穿模型：

- LLMSys-50B Dense。
- LLMSys-500B-A40 MoE。

重点不只是比较模型参数量，而是建立训练序列长度、监督 Token 密度、训练计算量和模型存储开销之间的关系。

#### 统一训练配置

| 配置         | Instruction SFT | Reasoning SFT | Agent SFT |
| ---------- | --------------- | ------------- | --------- |
| 训练样本数      | 100K            | 100K          | 100K      |
| 平均序列长度     | 2,048           | 8,192         | 16,384    |
| 有效监督比例     | 50%             | 80%           | 35%       |
| Epoch      | 2               | 2             | 2         |
| 总训练 Token  | 409.6M          | 1,638.4M      | 3,276.8M  |
| 有效监督 Token | 204.8M          | 1,310.72M     | 1,146.88M |

以上均为教学仿真配置，不代表真实厂商的后训练数据规模。

训练 Token 数：

\\[ D=N\_{\mathrm{samples}}\times L\times E \\]

有效监督 Token 数：

\\[ D\_{\mathrm{sup}}=\rho\_{\mathrm{sup}}D \\]

全参数 SFT 的近似计算量：

\\[ C\_{\mathrm{SFT}}\approx 6N\_{\mathrm{active}}D \\]

#### 贯穿模型计算结果

| 训练方式            | 50B Dense     | 500B-A40 MoE  |
| --------------- | ------------- | ------------- |
| Instruction SFT | 122.88 EFLOPs | 98.30 EFLOPs  |
| Reasoning SFT   | 491.52 EFLOPs | 393.22 EFLOPs |
| Agent SFT       | 983.04 EFLOPs | 786.43 EFLOPs |

#### 图 9：不同 SFT 任务的训练计算量

单位：EFLOPs；基于简化参数计算模型

**Instruction SFT**

122.88

98.30

**Reasoning SFT**

491.52

393.22

**Agent SFT**

983.04

786.43

50B Dense

500B-A40 MoE

这个计算案例主要为了说明：即使 SFT 的样本数量没有增加，当学习对象从普通问答扩展到推理和 Agent 轨迹时，训练负载也可能大幅增加。

同时需要说明，上述 FLOPs 公式没有精确计入长序列 Attention、MoE 路由、重计算及通信等额外开销，不能据此直接判断实际训练速度。

#### 可交互的 SFT 模型仿真

#### 图 10：SFT 训练负载仿真

贯穿模型

LLMSys-50B Dense

LLMSys-500B-A40 MoE

训练样本数量

**100K**

平均序列长度

2K

4K

8K

16K

32K

训练 Epoch

**2**

有效监督 Token 占比

**50%**

总训练 Token

**1.638 B**

有效监督 Token

**0.819 B**

近似训练计算量

**491.52**

EFLOPs

BF16 模型权重存储

**100 GB**

不含梯度和优化器状态

调整监督比例不会直接改变本近似模型的 Transformer FLOPs，调整序列长度则会改变训练计算量。恢复默认配置

#### SFT Scaling 与能力边界

这一节最后还应该简单讨论 SFT 中常见的训练现象，包括：

- 数据规模、数据质量与模型能力之间的关系。
- 学习率、训练轮数与过拟合。
- Catastrophic Forgetting（灾难性遗忘）。
- 示范分布与模型实际生成分布之间的偏移。
- Teacher Forcing 带来的 Exposure Bias。
- 通用能力与专项能力之间的平衡。

不需要为 SFT 强行建立一个类似预训练的统一 Scaling Law。现有研究尚不足以证明所有监督数据、模型架构与任务都遵循同一个通用规律。

## 章节边界与关联章节

需要特别注意避免 3.2 与第三章其他内容重复。

| 关联章节              | 3.2 负责的内容          | 留给关联章节的内容          |
| ----------------- | ------------------ | ------------------ |
| 3.1 后训练与学习范式      | SFT 的具体原理          | 后训练全局流程            |
| 3.3 参数高效微调        | 以全参数 SFT 为主要分析对象   | LoRA、QLoRA、Adapter |
| 偏好学习相关章节          | 监督学习与偏好学习的区别       | DPO、IPO 等优化算法      |
| Reasoning RL 相关章节 | Cold-start 与推理轨迹监督 | 奖励、采样、策略优化         |
| Agentic RL 相关章节   | Agent 行为监督         | 在线环境探索与强化学习        |
| 知识蒸馏相关章节          | 教师生成的监督数据          | KL、Logit 蒸馏、OPD    |
| [5.3 数据合成与蒸馏](../../04-Data/03-DataDistillation/reference.md)    | 数据格式和监督目标          | 数据生成、清洗、配比、质量评价    |
| 13.1 后训练系统架构      | 基础训练资源分析           | 分布式训练与后训练系统实现      |

使用教师模型生成的文本进行 SFT 与使用教师概率分布进行蒸馏，存在联系，但并不是完全相同的学习目标。

## 图片规划汇总

上面的图片是本次 PLAN 的概念示意图。正式进入 Main 阶段时，建议统一重新绘制，使用白色或透明背景、统一配色、尽量少用装饰性 Icon。

| 图片编号       | 图片主题                              | 重要程度  |
| ---------- | --------------------------------- | ----- |
| Fig 3.2-1  | SFT 在现代大模型后训练中的位置                 | 必须    |
| Fig 3.2-2  | 预训练与监督微调的目标差异                     | 必须    |
| Fig 3.2-3  | Chat Template 与训练序列构建             | 必须    |
| Fig 3.2-4  | 不同监督方式下的 Loss Masking             | 必须    |
| Fig 3.2-5  | SFT 与 DFT 梯度特性对比                  | 必须    |
| Fig 3.2-6  | 监督学习对象的演进                         | 必须    |
| Fig 3.2-7  | Rejection Sampling Fine-Tuning 闭环 | 必须    |
| Fig 3.2-8  | Agent 轨迹与行为监督机制                   | 必须    |
| Fig 3.2-9  | 两种贯穿模型的训练计算量对比                    | 必须    |
| Fig 3.2-10 | SFT 训练负载仿真                        | 可选交互图 |

部分概念图可以进一步合并。

## 最终评价

数学基础相对稳定，监督机制持续优化，学习目标则发生了明显变化。这也解释了为什么我们感觉近年来 SFT 没有出现特别多颠覆性算法，但实际上它仍然是现代大模型后训练的重要环节。

## 写作与资料说明

### 关联章节

- 3.1 后训练与学习范式
- 3.3 参数高效微调
- [5.3 数据合成与蒸馏](../../04-Data/03-DataDistillation/reference.md)
- 13.1 后训练系统架构

### 写作约束

- 保持五个正文小节，不新增独立的技术趋势小节。
- 将传统方法与现代方法纳入统一数学认知，不按论文时间顺序堆积知识点。
- 重点解释监督对象、监督信号与训练负载的演进。
- 不将 SFT 描述为仅能激发能力或仅能模仿的学习方法。
- 不将 SFT 描述为所有后训练流程中不可跳过的固定环节。
- 不深入展开 PEFT、偏好学习、知识蒸馏及强化学习算法。
- 所有图片采用统一技术教材风格，白色或透明背景，减少装饰性元素。
- 使用全书统一贯穿模型，明确计算假设与实际系统开销的区别。

## REFERENCE 资料与阅读定位

- **原始论文** [Wei 等，Finetuned Language Models Are Zero-Shot Learners（ICLR 2022）](<https://arxiv.org/pdf/2109.01652#page=2>) — §2 和表 1 的任务簇划分、自然语言模板及留出任务评测，核对任务多样性如何影响零样本迁移。Instruction Tuning 与多任务监督学习。

- **原始论文** [InstructGPT](<https://arxiv.org/abs/2203.02155?utm_source=chatgpt.com>) — 原文对应：2022；SFT 的后训练定位；P0。

- **原始论文** [Self-Instruct](<https://arxiv.org/abs/2212.10560?utm_source=chatgpt.com>) — 原文对应：2022；合成指令数据；P1。自生成指令数据。

- **原始论文** [LIMA](<https://arxiv.org/abs/2305.11206?utm_source=chatgpt.com>) — 原文对应：2023；表层对齐假设；P0。表层对齐假设与高质量监督数据。

- **原始论文** [Toolformer](<https://arxiv.org/abs/2302.04761?utm_source=chatgpt.com>) — 原文对应：2023；工具调用学习；P1。

- **原始论文** [s1: Simple Test-Time Scaling](<https://arxiv.org/abs/2501.19393?utm_source=chatgpt.com>) — 原文对应：2025；Reasoning SFT；P0。推理轨迹监督与 Test-time Scaling。

- **原始论文** [Qwen3 Technical Report](<https://arxiv.org/abs/2505.09388?utm_source=chatgpt.com>) — 原文对应：2025；多阶段后训练；P0。多阶段后训练与推理模型训练。

- **原始论文** [DeepSeek-R1](<https://www.nature.com/articles/s41586-025-09422-z?utm_source=chatgpt.com>) — 原文对应：2025；Cold-start、RFT、SFT 与 RL；P0。推理冷启动、拒绝采样与多阶段后训练。

- **原始论文** [Dynamic Fine-Tuning](<https://arxiv.org/abs/2508.05629?utm_source=chatgpt.com>) — 原文对应：2025；动态监督损失；P0。动态 Token 权重与梯度优化。

- **原始论文** [DynamixSFT](<https://arxiv.org/abs/2508.12116?utm_source=chatgpt.com>) — 原文对应：2025；指令数据动态混合；P2。

- **原始论文** [Compatibility-Aware DFT](<https://arxiv.org/abs/2606.11206?utm_source=chatgpt.com>) — 原文对应：2026；模型与监督数据兼容性；P1。

- **官方文档** [Hugging Face TRL SFTTrainer](<https://huggingface.co/docs/trl/sft_trainer?utm_source=chatgpt.com>) — 原文对应：持续更新；Chat Template、Loss Mask、训练实现；P0。对话格式、监督 Mask、损失函数与训练实现。

- **官方文档** [Hugging Face TRL，SFT Trainer](<https://huggingface.co/docs/trl/en/sft_trainer#train-on-assistant-messages-only>) — 读「Train on assistant messages only」与「Train on completion only」，核对两类数据结构、聊天模板和遮罩配置。

- **开源源码** [Hugging Face TRL v0.24.0，sft_trainer.py](<https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/sft_trainer.py#L133-L190>) — 静态追踪 `DataCollatorForLanguageModeling` 中的 `completion_mask`、`assistant_masks` 与 `labels`，核对 `-100` 的忽略语义和填充位置。

- **同一资料的原文链接** [FLAN](<https://arxiv.org/abs/2109.01652?utm_source=chatgpt.com>) — 原文对应：2021；Instruction Tuning；P1。

- **同一资料的原文链接** [arxiv.org/abs/2109.01652](<https://arxiv.org/abs/2109.01652>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2203.02155](<https://arxiv.org/abs/2203.02155>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2212.10560](<https://arxiv.org/abs/2212.10560>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2305.11206](<https://arxiv.org/abs/2305.11206>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2302.04761](<https://arxiv.org/abs/2302.04761>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2501.19393](<https://arxiv.org/abs/2501.19393>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2505.09388](<https://arxiv.org/abs/2505.09388>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [www.nature.com/articles/s41586-025-09422-z](<https://www.nature.com/articles/s41586-025-09422-z>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2508.05629](<https://arxiv.org/abs/2508.05629>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [arxiv.org/abs/2606.11206](<https://arxiv.org/abs/2606.11206>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **同一资料的原文链接** [huggingface.co/docs/trl/sft_trainer](<https://huggingface.co/docs/trl/sft_trainer>) — 对应原文「写作与资料说明」中的相关机制或论述。

- **内部资料** [5.3 数据合成与蒸馏](../../04-Data/03-DataDistillation/reference.md) — 原文对应：数据格式和监督目标；数据生成、清洗、配比、质量评价。

- **核对说明** [资料核对与适用边界](#目录大纲) — Reference 阶段建议优先选择经典论文、官方模型技术报告和训练框架实现，而不是大量第三方解读文章。 后续 Reference 阶段还需要进一步检索 2026 年的 Agent Trajectory SFT 和最新开源模型技术报告，确认具体的训练流程、数据规模及训练目标。当前 PLAN 不对尚未充分核实的最新模型训练配方作具体假设。 Reference 阶段补充检索最新 Agent Trajectory SFT、推理监督学习及开源模型后训练技术报告，优先选择具有公开训练配方和可验证实验结果的资料。

- **编写说明** [选材与写作说明](#目录大纲) — 这里的 DeepSeek-R1 作为后训练学习范式的经典研究案例，而不是替代全书统一的贯穿模型。 InstructGPT：监督微调在后训练流程中的定位。 Compatibility-Aware Dynamic Fine-Tuning：监督数据与模型兼容性。


## 正文图源与工程校验

- 七张机制图保持确认稿对应截图的原始结构，依次为 [SFT 阶段](images/post-training-sft.drawio)、[预训练与 SFT 目标](images/pretrain-sft-objectives.drawio)、[对话序列化](images/chat-template-pipeline.drawio)、[Loss Masking](images/sft-loss-masking.drawio)、[监督对象](images/sft-supervision-evolution.drawio)、[RFT 回路](images/rejection-sampling-loop.drawio)与 [Agent 轨迹](images/agent-trajectory-sft.drawio)。同名 PNG 从 draw.io 源图导出。
- [DeepSeek-R1 训练阶段原图](images/deepseek-r1-training-figure-2.png)为 Guo 等，Nature 645（2025），Figure 2，保持出版方原图。读图时从 Dev1、Dev2 追到 Dev3。授权为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，来源为 [出版方图版](https://www.nature.com/articles/s41586-025-09422-z/figures/2)。
- [Kimi K2 §3.1.1 与 Figure 8](https://arxiv.org/html/2507.20534)提供任务生成、工具定义、真实执行与轨迹筛选的工程实例。[ProCUA-SFT](https://arxiv.org/abs/2606.17321)可对照多应用桌面环境、前置条件验证与步级监督构造。
- [交互梯度曲线](images/sft-lab.html?mode=gradient)取同一目标 logit 的 $1-p$ 与 $p(1-p)$，辅以固定权重曲线。[训练负载实验](images/sft-lab.html)先保留已确认的 50B/40B 教学基线，再调用 V1.2 配置和共享估算器分解算子开销。Top-8 与 Top-32 是控制变量实验。
- 在本节目录运行 `python3 images/build-sft-lab.py` 重新生成交互数据并复算三种场景。在相同目录运行 `python3 images/verify-sft-loss.py` 检查 causal shift、有效位置及 DFT 的 stop-gradient 有限差分。两个脚本使用 Python 标准库。
