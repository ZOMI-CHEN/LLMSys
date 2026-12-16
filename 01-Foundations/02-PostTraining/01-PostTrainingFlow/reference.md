<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.1 后训练与学习范式

## 修订后的阅读顺序

从分布建模到目标行为 → 后训练的学习信号与范式 → 现代大模型后训练配方 → 后训练配方设计 → 推理强化学习与生成模型后训练 → 后训练 Scaling 与系统需求 → 评测反馈与检查点选择 → 总结与思考。

代码助手配方串联结构化输出、候选偏好、单元测试和仓库修复。YAML 参数与检查点选择表为配套教学假设。R1 的第二轮 SFT 与小模型蒸馏均使用约 80 万条混合样本，见[技术报告](https://arxiv.org/html/2501.12948v1)拒绝采样与蒸馏两节。

正文采用[四种训练记录对照](images/feedback-signals.png)统一分类，原有两幅分解图和经典 RLHF 简图保留下来供分步讲解。算法推导与队列调度按新目录分到 2.9 和 12.1。

## 目录大纲

**大纲范围**　作为第二章大模型后训练的导论，主要建立后训练的整体认知，并串联后续监督微调、参数高效微调、奖励建模、强化学习、推理能力学习、Agentic RL、知识蒸馏及持续学习等技术内容。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 作为全章主要教学模型，LLMSys-500B-A40 MoE 作为大规模模型和蒸馏教师的扩展案例。 本节选择简单的数学推理、代码生成和工具调用任务，分别展示监督示范、偏好判断、规则奖励、环境反馈和教师监督。 仅保留轻量级 Rollout 计算规模分析，采用 Prompt 数量、每个 Prompt 的 Rollout 数量及平均生成长度计算生成 Token 总量。 不单独设计复杂仿真，不在本节计算详细 GPU 时间、权重副本、通信成本和显存配置。相关分析放入后续各算法章节及第 12 章后训练系统。

**规划状态**　PLAN 与 REFERENCE 已确认。

本节围绕五个基本问题展开：为什么大模型需要后训练，模型通过什么学习信号进行学习，不同学习范式如何组合形成模型能力，如何通过后训练 Scaling 进一步改善能力，以及规模化后训练面临哪些算法和系统挑战。

正文以概念解释、技术演进、教学图和代表性案例为主，不提前展开后续章节的详细算法推导，不将本节写成后训练算法综述或训练框架介绍。

### 从预训练到后训练

在同一个提示上对照基础模型、指令模型与推理模型的行为。

承接预训练的语言建模目标，通过同一个任务在 Base Model、Instruction Model 和 Reasoning Model 中的教学示例，解释基础模型能力与后训练目标之间的关系。

从学习目标、训练数据、监督信号、评价指标和计算方式等维度区分预训练与后训练。

说明现代后训练已经从传统指令遵循和人类偏好对齐，扩展到复杂推理、代码生成、工具使用、环境交互和持续能力提升。

不将预训练和后训练简单划分为知识学习与能力学习，也不将后训练等同于 Alignment。

### 后训练的学习范式

将监督示范、偏好判断、规则奖励、环境反馈和教师监督对应到各自的样本来源。

建立监督学习、偏好学习、强化学习和知识蒸馏四种基本学习范式的统一认知。

采用相同的教学任务，通过图解展示输入问题、标准示范、偏好回答对、模型生成轨迹、奖励反馈以及教师概率分布。

分别给出监督学习、偏好关系、期望奖励和分布匹配的基本数学表达，但不推导具体的 SFT、DPO、PPO、GRPO 和知识蒸馏算法。

从学习信号和采样分布两个维度对照不同学习范式，介绍 Offline、Online、On-Policy 和 Off-Policy 的基本概念及其区别。

区分学习目标与参数更新方式，说明 Full Fine-Tuning、LoRA 和其他 PEFT 方法可以与不同学习范式组合。

### 大模型后训练流程

按代表模型的后训练流程观察能力形成，以及各阶段的数据和采样变化。

通过具有公开资料的代表性模型，介绍后训练技术从指令遵循与人类偏好对齐，到复杂推理，再到环境交互和领域专家学习的发展。

以 InstructGPT 作为经典 SFT、Reward Modeling 和 RLHF 的案例，引出直接偏好优化。

以 DeepSeek-R1-Zero 和 DeepSeek-R1 对照规则奖励、Cold Start SFT、Reasoning RL、Rejection Sampling 和多阶段后训练。

介绍现代领域专家训练、多教师蒸馏、On-Policy Distillation 及能力整合的技术方向。

通过代表性流程说明不同学习范式的组合方式，但不将某一个模型的训练流程描述为所有大模型统一采用的固定配方。

### 后训练与 Scaling

用 Prompt 数量、每个 Prompt 的 Rollout 数量和平均生成长度核算生成预算。

建立 Pre-Training Scaling、Post-Training Scaling 和 Test-Time Scaling 的统一认知，明确训练阶段模型参数更新与推理阶段计算预算扩展的区别。

介绍后训练 Scaling 的主要维度，包括基础模型规模、后训练数据规模、Rollout 探索预算和策略学习预算。

采用简单的候选答案采样案例，解释增加 Rollout 数量为什么可能提高发现有效学习轨迹的机会，以及为什么采样成本增加并不必然带来同比例能力提升。

结合公开的后训练 Scaling Law 研究和真实实验图，讨论基础模型规模、数据量、采样量、训练计算预算与任务性能之间的关系。

强调后训练 Scaling 仍然受到奖励质量、任务难度、采样策略和训练稳定性的影响，目前不存在适用于所有模型与任务的统一 Scaling Law。

### 后训练的挑战与系统需求

用生成、反馈与学习的速率差解释训推不平衡和闭环背压。

从算法现象和系统负载两方面介绍现代后训练面临的核心挑战。

算法层面介绍奖励投机、奖励稀疏、探索退化、长度偏差、分布偏移和灾难性遗忘等基本问题，通过教学案例或原始论文曲线解释其现象和影响。

采样与学习效率方面，说明不同难度的问题、不同奖励分布和不同 Rollout 结果可能产生不同的有效学习信号。

系统层面通过 Rollout、Reward、Advantage 和 Policy Update 的闭环，解释在线强化学习中训练与推理的关系。

重点介绍生成与训练负载不平衡、变长序列和环境交互产生的长尾、异步执行导致的策略陈旧，以及 Actor、Critic、Reference、Reward 和 Teacher 等模型共同参与时产生的资源需求。

最后引出多领域能力保持、知识蒸馏、持续学习和自我改进等问题。

本节只解释这些问题为什么出现，不提前展开具体优化算法、分布式训练框架和系统实现。

## 整体判断：2.1 应该是一篇建立全章认知的导论，而不是后训练算法综述

后训练的学习范式、能力演进、Scaling 和系统挑战构成本节的技术主线。

2.1 应该承担四项任务：

- **建立基本认知**：什么是后训练，为什么预训练之后还需要后训练。
- **建立学习范式**：监督学习、偏好学习、强化学习、知识蒸馏之间有什么联系和区别。
- **建立发展趋势**：从指令遵循到复杂推理，再到 Agentic Learning，后训练如何成为新的 Scaling 方向。
- **引出核心问题**：后训练为什么不稳定、为什么训练和推理需要协同、为什么不同学习范式产生完全不同的系统负载。

这四个问题讲清楚，后面的 2.2～2.10 自然就能够串起来。

不需要在 2.1 提前讲解 PPO、GRPO、DPO、LoRA 等算法的详细数学公式，也不需要设计复杂的仿真实验。

2.1 的知识组织主线

![基座、训练数据、更新和评测回流](images/post-training-roadmap.png)

## 每一个小节具体怎么写

### 从预训练到后训练

**核心问题：为什么一个已经学习了数万亿 Token 的大模型，还需要进行后训练？**

这一节应该承接第一章，不需要重新介绍 Transformer 或者预训练过程。

建议从同一个基础模型的不同能力表现开始，例如输入：

> 请计算 17 × 24，并解释计算过程。

基础模型可能继续补全文本，指令模型能够按照要求回答，推理模型则可能进行多步分析和验证。

这里的例子应该明确标为教学示意，而不是真实模型输出的评测结果。

**Base Model — 基础模型**

主要学习目标：预测数据中的下一个 Token

请计算 17 × 24，并解释计算过程。

下面是另外几道类似的数学计算题……

**Instruct Model — 指令模型**

主要学习目标：遵循任务要求

17 × 24 = 408。

将 24 拆分为 20 和 4，分别计算后相加。

**Reasoning Model — 推理模型**

学习多步求解与验证的行为

17 × 20 = 340

17 × 4 = 68

340 + 68 = 408

反向验证：408 ÷ 24 = 17。

概念示例，仅用于说明不同后训练目标可能产生的行为差异。基础模型本身也可能具备指令遵循和推理能力。

随后说明预训练和后训练之间的差异。

| 维度     | 预训练               | 后训练              |
| ------ | ----------------- | ---------------- |
| 主要目标   | 学习数据分布与通用表示       | 改善任务能力与行为        |
| 学习信号   | 原始数据中的预测目标        | 示范、偏好、奖励、教师反馈    |
| 数据来源   | 大规模语料             | 人类、模型、验证器、环境     |
| 样本生成   | 通常提前准备            | 可以静态准备，也可以动态生成   |
| 评价方式   | Loss、Perplexity 等 | 指令遵循、任务正确率、推理能力等 |
| 主要计算特征 | 大规模前向与反向训练        | 训练、推理、评价相互组合     |

这一节还需要纠正一个传统认知：

**后训练不仅是对齐（Alignment），也不只是让模型按照人类的要求回答问题。现代后训练还承担着推理能力学习、工具使用学习和环境交互学习等任务。**

但是不要简单地将预训练描述为学习知识、后训练描述为学习能力。预训练和后训练都可能改变模型的知识与能力，只是数据来源、优化目标和训练方式不同。

### 后训练的学习范式

**核心问题：模型通过什么样的监督信号改善自身？**

这是 2.1 最重要的小节，也是后续各节的统一认知入口。

建议重点介绍四种基本学习范式。

**① 监督学习（Supervised Learning）**

\\[ \mathcal L\_{\mathrm{SFT}}=-\log\pi\_\theta(y^\*\mid x) \\]

对应技术：SFT、Instruction Tuning、Behavior Cloning。

**② 偏好学习（Preference Learning）**

\\[ y^+\succ y^- \\]

对应技术：Reward Modeling、DPO、KTO、SimPO 等。

![监督示范与成对偏好两种学习信号](images/demonstration-and-preference.png)

**③ 强化学习（Reinforcement Learning）**

\\[ J(\theta)=\mathbb E\_{y\sim\pi\_\theta(\cdot\mid x)}[R(x,y)] \\]

对应技术：RLHF、RLVR、Reasoning RL、Agentic RL。

**④ 知识蒸馏（Knowledge Distillation）**

\\[ \mathcal L\_{\mathrm{KD}}=D\_{\mathrm{KL}}(p_T\Vert p_S) \\]

对应技术：Offline Distillation、On-Policy Distillation、Self-Distillation。公式仅以 Forward KL 为例。

![强化学习反馈闭环与教师分布蒸馏的对照](images/reinforcement-and-distillation.png)

这一节只需要给出上述最基础的数学表达，不需要继续推导。

不过我认为还应该增加两个贯穿全章的基础概念。

#### 学习信号与采样分布

这是当前 PLAN 提到但没有充分展开的内容。

后训练不只是 Loss 不同，**训练数据从哪里产生，也是不同学习范式的重要区别。**

| 学习方式         | 训练样本主要来自哪里   | 学习信号      |
| ------------ | ------------ | --------- |
| SFT          | 人类或教师提供的示范   | 目标 Token  |
| Offline DPO  | 预先收集的回答对     | 相对偏好      |
| RL           | 当前或较早策略生成的轨迹 | 奖励与环境反馈   |
| Offline KD   | 预先准备的教师输出    | 示范或教师分布   |
| On-Policy KD | 学生自身生成的轨迹    | 教师提供的分布监督 |

通过这一点引出 Offline、Online、On-Policy、Off-Policy 等概念。

注意 Online 和 On-Policy 并不是完全相同的概念。前者主要描述数据是否随着训练过程动态获得，后者描述采样策略和被优化策略之间的关系。

#### 学习范式与参数更新方式

这里简单引出 Full Fine-Tuning 和 PEFT。

SFT、DPO、RL、蒸馏描述的是学习目标和学习方式；LoRA、QLoRA、Adapter 描述的是参数更新方式。

它们是两个可以相互组合的维度，不应该将 LoRA 与 SFT、RLHF 并列为同一类学习算法。

具体内容留到 2.3。

### 大模型后训练流程

**核心问题：不同的学习范式如何组合，最终形成具有不同能力的大模型？**

建议采用三个具有代表性的阶段，说明后训练技术的发展，而不是介绍几十个模型。

#### 以指令遵循和人类偏好为主

使用 InstructGPT 作为经典案例。

增加图例，经典 RLHF 训练阶段示意，奖励模型与策略模型是不同的训练分支。

![备选教学图，经典 RLHF 从 SFT 到奖励建模和策略优化](images/classic-rlhf.png)

这里介绍经典 SFT、Reward Model、RLHF，以及 DPO 如何提供另一种偏好优化路径。

#### 以复杂推理能力为主

使用 DeepSeek-R1-Zero 与 DeepSeek-R1 作为典型案例。

增加图例，依据公开训练流程简化的教学对照，具体训练阶段以技术报告为准。

![DeepSeek-R1-Zero 与 DeepSeek-R1 的后训练路线](images/reasoning-rl-routes.png)

通过这个案例引出：

- RLVR 如何利用数学答案、代码测试等可验证反馈。
- Cold Start SFT 为什么有时能够改善 RL 的起点。
- Reasoning Distillation 如何将推理轨迹迁移到其他模型。
- 为什么现代后训练往往由多个阶段共同组成。

#### 面向专业能力与 Agent 能力

我认为应该增加一个 2025—2026 年非常重要的发展方向：**多领域专家训练与 On-Policy Distillation。**

不再要求一个模型在同一次 RL 训练过程中同时学习所有领域能力，而是可以先进行领域专家训练，然后通过蒸馏等方式进行能力整合。

增加图例，现代多教师后训练的一种典型组织方式，并非所有旗舰模型的统一训练配方。

Nathan Lambert 在 2026 年 11 月的后训练技术分享中，也将 Specialist Post-Training 和 Multi-Teacher On-Policy Distillation 作为现代开放大模型后训练的重要趋势进行讨论。

### 后训练与 Scaling

**核心问题：除了增加预训练数据和模型参数，还能通过哪些方式持续提高大模型能力？**

这是我认为当前 PLAN 最需要加强的内容。

传统 Scaling Law 主要讨论模型参数量、训练数据量和计算预算之间的关系。而现代大模型逐渐形成三个重要的计算扩展方向。

增加图例，大模型计算规模扩展的三个阶段。前两个阶段通常涉及权重更新，普通 Test-Time Scaling 不更新模型参数。

![预训练、后训练和测试时 Scaling 的资源与目标](images/scaling-stages.png)

#### Post-Training Scaling

建议介绍后训练规模扩展的四个主要维度。

| 扩展维度                | 具体内容                 |
| ------------------- | -------------------- |
| Model Scaling       | 基础模型参数规模和能力          |
| Data Scaling        | 后训练问题数量、任务多样性、数据质量   |
| Exploration Scaling | Rollout 数量、轨迹长度、搜索预算 |
| Learning Scaling    | 策略更新次数、样本复用和训练预算     |

例如同一个数学问题，可以采样 4 个答案，也可以采样 32 个、128 个答案。

更多采样可能增加发现正确解法的机会，但同时也增加推理计算成本，并不保证最终模型能力按照同样比例提升。

#### Rollout Scaling 的直观示例

假设每次采样独立，单次正确概率固定

单次采样正确概率

**10%**

Rollout 数量

48163264

至少发现一个正确答案的概率

**81.5%**

相对单次采样计算预算

**16×**

\\[ P(\text{至少一次正确})=1-(1-p)^K \\]

理想化独立采样模型。实际 Rollout 可能存在相关性，发现正确答案也不等于模型经过强化学习后必然掌握该能力。

这种简单的数学案例已经足够说明为什么 Rollout 是后训练中的重要计算扩展维度。

#### Reasoning Scaling

进一步区分训练时和推理时的 Scaling。

训练阶段通过强化学习、蒸馏、增加探索和策略更新预算来改善模型策略；推理阶段则可以通过增加思考 Token、并行候选、搜索和验证来提升单次任务的求解质量。

两者存在联系，但不能混为一谈。

**训练时 Scaling 改变的是模型，推理时 Scaling 改变的主要是模型在求解任务时使用的计算预算。**

#### 后训练 Scaling Law 的最新研究

这一部分不需要详细推导 Scaling Law，但建议加入两三篇经典研究的真实实验图，说明后训练正在成为一个独立的规模化研究方向。

我检索了相关资料，建议重点选择下面几项。

| 研究                                                                                                                       | 时间        | 在正文中的作用             |
| ------------------------------------------------------------------------------------------------------------------------ | --------- | ------------------- |
| [A Survey of Post-Training Scaling](https://aclanthology.org/2025.acl-long.140/?utm_source=chatgpt.com)                  | ACL 2025  | 建立后训练规模扩展的整体认知      |
| [The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786?utm_source=chatgpt.com)    | ICLR 2026 | RL 计算预算与模型性能之间的关系   |
| [Scaling Behaviors of LLM Reinforcement Learning Post-Training](https://arxiv.org/abs/2509.25300?utm_source=chatgpt.com) | ACL 2026  | 模型规模、数据与 RL 计算预算的关系 |
| [IsoCompute Playbook](https://arxiv.org/abs/2603.12151?utm_source=chatgpt.com)                                           | 2026      | 固定计算预算下如何分配采样资源     |

其中 ACL 2026 的研究在 Qwen2.5 系列 0.5B～72B 模型上研究模型规模、数据规模与强化学习计算量之间的关系，非常适合作为本节的代表性案例。


需要强调，目前后训练 Scaling Law 还没有形成像经典预训练 Scaling Law 那样具有广泛适用性的统一规律。

奖励设计、基础模型能力、任务难度、采样策略和算法稳定性，都会影响规模扩展的收益。

### 后训练的挑战与系统需求

**核心问题：为什么后训练不是简单地增加 GPU、增加训练数据和训练 Step 就可以解决的问题？**

我建议将这一节分为四类挑战：算法稳定性、采样与学习效率、训练推理协同、持续能力演进。

#### 后训练的算法稳定性

重点介绍现象，而不是提前介绍解决算法。

| 问题                      | 基本含义                | 后续章节     |
| ----------------------- | ------------------- | -------- |
| Reward Hacking          | 模型优化了奖励指标，但没有真正完成目标 | 2.4、2.7  |
| Entropy Collapse        | 策略过早集中，探索能力下降       | 2.7      |
| Reward Sparsity         | 大量生成样本无法提供有效区分信号    | 2.6、2.7  |
| Length Bias             | 优化过程对输出长度产生非预期偏好    | 2.6、2.7  |
| Distribution Shift      | 训练数据与模型实际访问状态不一致    | 2.6、2.9 |
| Catastrophic Forgetting | 学习新能力时原有能力退化        | 2.10     |

这里最好引入真实论文中的 Reward、Accuracy、Entropy 等训练曲线，让读者直观看到为什么 RL 训练不同于普通监督学习。

#### 采样与学习效率

强化学习中的数据并不是简单地越多越好。

例如在 GRPO 中，如果同一个问题生成的多个回答全部正确，或者全部错误，那么基于组内奖励差异得到的相对优势可能全部为零。

**全部失败**

缺少奖励差异

**部分成功**

存在区分信号

**全部成功**

缺少奖励差异

![全错、部分成功和全对的采样组及其奖励差异](images/reward-groups.png)

这一简单案例可以自然引出后面的动态采样、难度控制、Curriculum Learning 和探索策略。

这里不需要展开 GRPO 公式。

#### 训练与推理的不平衡

这是《大模型系统》相对于一般算法教材应该重点体现的特色。

增加图例，SFT 的主要负载是对已有训练样本进行前向和反向计算，而在线 RL 往往包含不断循环的四个过程。

![在线强化学习的采样、奖励、优势估计与策略更新循环](images/online-rl-loop.png)

从这张图引出四个系统问题：

**Rollout 与 Training 的负载不平衡。** Rollout 是自回归生成，Policy Update 主要是对序列进行并行前向和反向计算，两者对算力、带宽和并行度的需求不同。

**长轨迹产生长尾。** 不同问题的推理长度、工具调用次数和环境执行时间不同，造成部分样本很快结束，部分样本长期占据资源。

**异步执行产生策略陈旧。** Rollout 所使用的策略可能已经落后于训练侧最新权重，提升系统吞吐的同时也可能引入学习分布偏移。

**多模型共同参与。** Actor、Critic、Reference Model、Reward Model 和 Teacher Model 可能具有不同的参数规模、驻留方式和执行频率。不同算法不一定需要全部模型。

这里可以加入一张简单的训推不平衡时间线图。

#### 训练与推理不平衡示意

增加图例，合成时间线，仅展示执行依赖，不代表真实系统性能简化的同步执行场景。实际系统可以通过任务重叠、资源调整和异步执行改善空闲时间，但同时需要考虑策略一致性。

这就能够为后面第 12 章的后训练系统建立非常自然的技术背景。

#### 持续学习与能力演进

最后引出一个更加长期的问题：随着后训练阶段越来越多，如何保持模型已经获得的能力？

例如数学 RL 可能提高数学推理准确率，但同时影响指令遵循、表达风格和其他任务表现。不同领域专家的能力也不一定能够简单合并。

由此引出知识蒸馏、多教师学习、持续学习和自我改进。

这部分点到为止，具体算法交给 2.9 和 2.10。

## LLMSys 仿真与后训练 Rollout 计算规模

**我的建议是不需要独立的仿真小节。**

当前 PLAN 中有这样一句：

> 为两类模型分别列出 SFT step、rollout、reward、policy update 与蒸馏的 GPU 时间和权重副本。

我认为这个要求应该修改。

原因是 2.1 还没有介绍具体的 SFT、PPO、GRPO 和蒸馏算法，读者此时并不知道为什么有些算法需要 Critic、有些不需要，为什么需要 Reference Model，以及不同模型的计算量如何产生。

此时直接给出 LLMSys-50B 和 LLMSys-500B-A40 的详细 GPU 时间、显存容量和权重副本分析，会重蹈 2.8 正文过早进入系统成本分析的问题。

建议只保留一个轻量级的计算负载案例。

教学案例：每轮训练处理 128 个不同 Prompt每个 Prompt 的 Rollout 数量

481632

平均生成长度

5121K4K16K

生成轨迹数量

**2,048**

Rollout 生成 Token 数

**2.10 M**

每个 Prompt 生成 Token

**16,384**

相对单轨迹 512 Token 基线

**32×**

\\[ N\_{\mathrm{rollout}}=B\times G\times \bar L \\]

仅计算生成 Token 数量，不包含 Prompt Prefill、奖励评价、重新计算 Log Probability 和反向训练。

通过这个简单的案例，读者就能够理解为什么后训练的计算负载可能迅速增长。

至于两类 LLMSys 模型的详细分析，可以自然分配到后续各节。

| 章节             | 适合开展的分析                       |
| -------------- | ----------------------------- |
| 2.2 SFT        | 训练 Token、监督位置、前向与反向           |
| 2.3 PEFT       | 可训练参数、梯度、优化器状态                |
| 2.4 偏好优化       | Policy、Reference、Reward Model |
| 2.5 强化学习基础 | Rollout、Actor、Critic、计算开销     |
| 2.6 RL 算法与 RLVR       | 探索预算、正确样本比例                   |
| 2.7 RL 稳定性     | 样本效率、有效学习信号                   |
| 2.8 Agentic RL | 长轨迹、环境调用、动态负载                 |
| 2.9 蒸馏        | Teacher、Student、Logits 传输与计算  |
| 2.10 持续学习      | 新旧数据比例与能力保持                   |

这样才能做到每一节的系统分析服务于其算法主题，而不是为了保持模板统一，强行在每一节增加仿真。

## 写作与资料说明

### 图文表达

本节以自然段落和教学图为主要表达方式，重点绘制预训练与后训练关系、四大学习范式、采样分布、代表模型后训练流程、三种 Scaling、在线学习闭环和训推不平衡。

后训练 Scaling 优先引用真实论文实验曲线，并解释实验变量、结果与适用范围。

表格仅用于具有实际比较意义的场景，不使用大量表格代替基本概念和技术过程的解释。

### 章节边界

本节负责后训练全局认知和技术主线。

后续章节分别承担 SFT、PEFT、奖励与偏好优化、RL 基础、RL 算法、RLVR、训练稳定性、Agentic RL、知识蒸馏及持续学习的详细算法推导。

数据构造与数据工程归第 4 章，训练推理协同、异步执行、资源分配和分布式后训练框架归第 12 章，Agent 环境和基础设施归后续 Agent 系统章节。

### Gate 1 确认项

确认采用五个二级小节，以学习范式、后训练流程、Post-Training Scaling 和算法系统挑战作为核心。

确认本节以建立全章技术认知为目标，不提前展开后续算法，不设置独立的大规模仿真实验。

后续 reference 阶段重点核实代表模型训练流程、后训练 Scaling 论文与原始实验图，以及在线学习和训推不平衡相关资料。

2.1 最重要的不是讲多少算法，而是让读者读完后，对整个第二章形成一张完整的技术地图。

**后训练的本质是利用不同的学习信号改善模型的能力与行为；后训练 Scaling 的本质是扩大有效探索与学习的规模；后训练系统的核心挑战则是如何让生成、反馈和学习三个过程稳定、高效地协同。**

围绕这三句话展开，我认为就足够了。

## REFERENCE 资料、正文图源与复算入口

- **原始论文** [Tulu 3: Pushing Frontiers in Open Language Model Post-Training](<https://arxiv.org/abs/2411.15124>) — 读完整 SFT、DPO、RLVR 配方及各阶段输入数据。

- **原始论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — §4 比较拒绝采样、SFT、DPO 迭代流程和数据反馈。

- **原始论文** [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](<https://arxiv.org/html/2305.18290#S4>) — §4 比较成对偏好信号、参考策略对数比与奖励建模的不同角色。

- **原始论文** [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Large Language Models](<https://arxiv.org/html/2402.03300#S4.SS1>) — §4.1 以 GRPO 对照在线 Rollout、奖励与相对优势，衔接第 2.5–2.6 节。

- **原始论文** [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](<https://arxiv.org/abs/2204.05862>) — 对照 helpfulness、harmlessness 的偏好数据和迭代在线反馈。

- **原始论文** [Constitutional AI: Harmlessness from AI Feedback](<https://arxiv.org/abs/2212.08073>) — 区分自我批评修订的监督阶段与 AI 偏好驱动的强化学习阶段。

- **原始论文** [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](<https://arxiv.org/html/2306.13649#S3.SS1>) — §3.1 对照学生在线生成与教师分布提供的监督信号。

- **原始论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/html/2508.03680>) — 查看轨迹分解、环境反馈与信用分配，衔接 Agentic RL。

- **原始论文** [A Survey of Post-Training Scaling](<https://aclanthology.org/2025.acl-long.140/?utm_source=chatgpt.com>) — 原文对应：ACL 2025；建立后训练规模扩展的整体认知。

- **原始论文** [The Art of Scaling Reinforcement Learning Compute for LLMs](<https://arxiv.org/abs/2510.13786?utm_source=chatgpt.com>) — 原文对应：ICLR 2026；RL 计算预算与模型性能之间的关系。

- **原始论文** [Scaling Behaviors of LLM Reinforcement Learning Post-Training](<https://arxiv.org/abs/2509.25300?utm_source=chatgpt.com>) — 原文对应：ACL 2026；模型规模、数据与 RL 计算预算的关系。

- **原始论文** [IsoCompute Playbook](<https://arxiv.org/abs/2603.12151?utm_source=chatgpt.com>) — 原文对应：2026；固定计算预算下如何分配采样资源。

- **原始论文** [Ouyang 等，Training Language Models to Follow Instructions with Human Feedback（NeurIPS 2022）](<https://arxiv.org/pdf/2203.02155#page=4>) — 图 2 与方法段按示范、偏好排序和 PPO 划分数据来源、监督信号和模型角色。

- **原始论文** [DeepSeek-AI，DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（2025）](<https://arxiv.org/html/2501.12948>) — §3「DeepSeek-R1」的四阶段流程。比较 Zero 直接 RL 与完整流程中的冷启动、推理 RL、拒绝采样后监督训练和再强化学习。

- **原始论文** [Hinton、Vinyals、Dean，Distilling the Knowledge in a Neural Network（2015）](<https://arxiv.org/pdf/1503.02531#page=2>) — §2 读温度 softmax 和软目标，作为区别示范监督、奖励反馈和教师分布迁移的入门资料。

- [Tülu 3 原图 1](https://arxiv.org/html/2411.15124#S0.F1) 与表 6，比较 8B 模型的 GSM8K 和安全评测。原图按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。
- [MiMo-V2-Flash 图 3](https://arxiv.org/html/2601.02780v2#S4.F3) 与表 7，核对学生轨迹、Reverse KL、结果奖励和分项变化。
- [ScaleRL 原图 1](https://arxiv.org/html/2510.13786v1#S0.F1) 的[验证集](https://arxiv.org/html/2510.13786v1/paper_figs/100k.png)和 [AIME 2024](https://arxiv.org/html/2510.13786v1/paper_figs/100k_aime24.png) 分图内嵌于[同一画布](images/scalerl-compute.drawio)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- [Tan 等，ACL 2026 图 1](https://aclanthology.org/2026.acl-long.1444.pdf#page=2)，核对 72B 外推与单模型时间外推。
- [DAPO 图 2](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf#page=3) 对照 Actor 熵和准确率。[Gao 等](https://proceedings.mlr.press/v202/gao23h.html) 对照代理奖励和基准奖励。
- [Tülu 3 分项变化](images/tulu-stages.drawio) 取自报告表 6，四项分别为 GSM8K、HumanEval pass@10、IFEval prompt loose、Safety 六项均值。
- [InstructGPT 原图 2](https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf#page=3) 取自作者 PDF 第 3 页，裁去页面正文，保留三个分栏。
- [Agent Lightning v1 图 2](https://arxiv.org/html/2508.03680v1#S3.F2) 采用原图 data_interface.png。核对完整轨迹中搜索服务的返回值和抽取后的两个决策。
- [Diffusion-DPO 图 3](https://arxiv.org/html/2311.12908v1#S4.F3) 采用 dpo_comparison.png，比较人评与成对生成结果。
- [VideoDPO v1 图 4](https://arxiv.org/html/2412.14167v1#S5.F4) 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。选取消防栓提示的 VideoCrafter2 和 VideoDPO 第 0、8、15 帧，原帧内嵌在[可编辑组图](images/videodpo.drawio)中，重排并标记帧号。
- InstructGPT、Agent Lightning、Diffusion-DPO 与 MiMo 对应 arXiv 版本标注的是 arXiv 分发许可，未确认另有开放转载授权。正文保留图号、署名与出处，相关第三方图不随仓库许可再授权，公开再版前需复核使用权限。
- [生成预算与混合奖励组](images/post-training-lab.html#rollout) 在本节 images 目录用 `node post-training-lab.mjs` 复算。[硬目标和软目标](../09-Distillation/images/prefix-target.html) 与[流水线背压](../../../03-Software/12-RLSystems/01-RLFlow/images/policy-queues.html) 已分别移到 2.9 和 12.1。两节的 images 目录分别运行 `node prefix-target.mjs` 和 `node policy-queues.mjs`。
