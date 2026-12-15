<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.2 大模型训练数据

## 目录大纲

**大纲范围**　端到端训练数据生命周期；预训练文本、多模态、生成模型与世界模型数据；中间训练与能力强化数据；监督微调、推理与 Agent 冷启动数据；强化学习任务、Rollout、Reward、Experience、Preference 与交互环境；拒绝采样、数据回流、专家蒸馏与 On-policy Distillation；数据配比、动态调度、采样、序列组织与批构造；训练数据规模、监督效率及系统成本仿真。

**贯穿模型写作切入点**　使用 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 建立统一训练数据账本，跟踪 Pre-training、Mid-training、Cold-start SFT、Reasoning RL、Mixed SFT、Agentic RL 和 Distillation 各阶段的数据规模、Token 预算、监督信号、Rollout 数量及计算成本。使用代码仓库任务和机器人视频任务作为贯穿数据实例，结合多模态、Diffusion、语音生成和世界模型的不同学习目标展开。

下面是完整的章节规划，可以作为下一步编写 `reference.md` 的基础。

**核心技术问题**　从数据管道生产的数据资产出发，如何针对不同学习目标和训练阶段构造、组织、调度及消费训练数据，并通过模型与环境交互持续产生新的有效学习信号。

### 训练数据生命周期

用同一份数据账本关联数据资产、训练样本、监督信号与模型能力阶段。

- 4.1 数据 Pipeline 输出与训练数据输入。
- 数据资产、训练样本、学习目标与监督信号。
- Document、Sample、Pair、Task、Trajectory 与 Episode。
- 静态 Dataset 与动态训练数据。
- 端到端训练阶段与数据流转关系。
- 不同模型架构的训练数据生命周期。

### 预训练数据

比较文本与多模态原始数据如何分别形成基础知识、表示与生成目标。

- 通用文本、代码、数学、科学与多语言数据。
- Document-level、Repository-level、FIM 数据。
- 图文对、Interleaved Multimodal Data。
- 视频时序数据、语音与音文对齐。
- Diffusion 条件数据、Caption、Re-captioning。
- JEPA 预测目标、世界模型观测与状态数据。
- 唯一数据规模、实际训练 Token 与计算预算。
- FineWeb、Dolma、DataComp-LM 等技术案例。

### 中间训练数据

说明如何在 Mid-training 中为长上下文、推理与 Agent 能力建立先验。

- Pre-training、Continued Pre-training、Mid-training 与 Annealing 的关系。
- 长上下文、完整代码仓库与跨文档依赖。
- 数学、代码、科学及高质量推理数据。
- Agent 工具使用与交互行为先验。
- 多模态对齐、动作数据与时空能力强化。
- 训练分布迁移、能力保持与后训练准备。
- Olmo 3、GLM-5、Agentic Mid-training 等技术案例。

### 监督微调与冷启动数据

对照示范与冷启动轨迹对初始行为和后续采样分布的影响。

- Instruction-Response、单轮与多轮 Conversation Data。
- Chat Template、Input IDs、Labels、Loss Mask。
- 通用 SFT 与 Reasoning Cold-start Data。
- CoT、Long-CoT、Short-CoT、Non-thinking 数据。
- 人工示范、教师轨迹、验证及冷启动数据筛选。
- Tool Calling 与 Agent Cold-start Trajectory。
- 多模态指令、图像视频编辑与语音对话数据。
- 冷启动数据与 RL 初始策略、任务成功率的关系。

### 强化学习与交互数据

从环境交互回溯任务、Rollout、Reward、Experience 与 Preference 的产生路径。

- RL Task Data、Rollout Data、Reward Data 与 Experience Data。
- RLHF、Preference Pair、Reward Model Dataset。
- RLVR、可验证任务、Verifier 与规则奖励。
- Outcome Reward、Process Reward 与多目标奖励。
- Reasoning Rollout、Group Sampling 与 Experience Batch。
- Difficulty-aware Sampling、Pass Rate Filtering、DAPO Dynamic Sampling。
- Agentic RL、Environment Snapshot、Tool Schema 与 Execution Logs。
- Observation、Action、Reward、Termination 与 Action Mask。
- 多模态 RL、生成模型偏好与环境反馈数据。
- 异步 RL、Policy Version、Behavior Logprob 与数据时效性。

### 数据回流与蒸馏

追踪离线和在线蒸馏、拒绝采样及数据回流如何进入下一轮训练。

- DeepSeek-R1 的完整四阶段后训练数据流。
- RL Rollout 转化为静态 SFT 数据。
- Rejection Sampling、正确性验证与数据选择。
- Reasoning Data 与 General Instruction Data 混合。
- Thinking Mode Fusion 与通用能力保持。
- Specialist Distillation 与多专家能力整合。
- Offline Distillation 与 On-policy Distillation 的数据差异。
- 数据回流、版本管理与训练阶段间的数据复用。

### 数据配比与动态调度

在领域配比账本上区分重复采样、数据量和学习目标。

- Domain Mixing、Modality Mixing、Task Mixing 与 Difficulty Mixing。
- Sampling Weight、Temperature Sampling 与 Data Repetition。
- DoReMi、Proxy Model、Excess Loss 与 Group DRO。
- RegMix、Data Mixing Laws、RegMix-D。
- Curriculum、Annealing 与 Adaptive Mixing。
- 预训练、中间训练及后训练的分阶段数据配比。
- RL 任务难度与奖励差异驱动的数据选择。
- 多模态 Sample、Token、Compute 与 Task Ratio。

### 数据采样与批构造

追踪采样、Shuffle、序列打包及 Batch 构造如何改变可用监督。

- Sampling、Shuffle、Sharding 与分布式数据访问。
- Document Index、Sample Index、Shuffle Index。
- Truncation、Padding、Sequence Packing 与 Bin Packing。
- Loss Mask、Action Mask、Position IDs 与序列边界。
- Padding-free、Variable-length Attention。
- Token-based Batching、Dynamic Batching 与 Length Bucketing。
- Resolution Bucketing、Duration Bucketing 与多模态批构造。
- RL Experience Batch、变长 Rollout 与计算负载均衡。
- Megatron-LM、Hugging Face TRL 的工程实现。

### 训练数据建模与仿真

把 Token 预算、监督效率和训练计算成本放在同一生命周期中比较。

- LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 的统一训练数据账本。
- 预训练、中间训练数据配比与重复曝光仿真。
- SFT 与 Agent 数据的有效监督 Token 分析。
- RL Task 难度、Rollout Group Size、奖励差异与数据生成成本。
- Sequence Packing、Token Budget 与多模态批构造效率。
- Dense 与 MoE 模型的数据消费成本和系统资源分析。

**章节边界**

4.1 负责原始数据采集、解析、清洗、去重、质量过滤和数据资产生产。

4.2 负责从数据资产到模型训练的完整数据生命周期，包括各阶段训练数据构造、数据消费、RL 动态数据及数据回流。

4.3《数据合成与蒸馏》展开候选生成、验证与蒸馏算法；4.4《多模态数据》展开各模态的表示、对齐与构造。4.2 追踪它们在哪个训练阶段产生监督、进入哪版模型和怎样记账。4.5《大模型测评》的能力反馈用于修订配比与任务选择。

第二章负责 SFT、DPO、GRPO、Reasoning RL、Agentic RL、蒸馏等具体学习算法及数学推导。后续训练系统章节负责分布式训练、Rollout Infrastructure、环境调度与计算优化。

## 章节定位与写作思路

我认为 4.2 应该围绕一个核心技术问题展开：

> **从原始数据资产出发，大模型如何在不同训练阶段构造、组织、调度和消费训练数据，并通过模型自身的能力演进持续产生新的学习信号？**

由此建立三条贯穿全文的技术主线。

| 技术主线   | 核心内容                                                  |
| ------ | ----------------------------------------------------- |
| 模型能力演进 | 基础知识 → 领域能力 → 指令遵循 → 推理 → 环境交互                        |
| 训练生命周期 | Pre-training → Mid-training → SFT → RL → Distillation |
| 数据生命周期 | 数据资产 → 训练样本 → 数据配比 → 训练批次 → Rollout → 新训练数据           |

三条主线必须结合起来，而不是分别介绍。

这也是我认为新版 4.2 与传统训练数据介绍最本质的区别。

## 建立端到端的数据与训练流程

![跨阶段数据配比、动态调度与训练喂入](images/cross-stage-controls.png)

建议全文开篇就提供一张全局架构图，将 4.1 的数据管道、第二章的学习范式以及本节的训练数据组织完整串起来。

图 4.2-1：数据管道、训练数据与模型训练生命周期的统一技术框架。这里以推理与 Agent 大模型为Backbone，不代表所有模型必须依次执行全部训练阶段；Diffusion 和世界模型可采用不同的学习目标及训练分支。

![数据管道、训练数据与训练生命周期](images/training-lifecycle.png)

这张图应该成为整篇文章的总纲。

特别需要讲清楚的是，预训练数据通常是提前准备的，但到了强化学习阶段，模型正在参与数据生产。训练数据与模型参数更新之间出现了反馈依赖。

因此，训练数据不仅是一个 Dataset，也可能是一个不断运行的 Data Generation System。

我刻意增加了 Mid-training、Cold-start Data、RL Data、Data Recycling 四个技术重点。

这四个环节正是原稿和前两版规划没有完整串起来的地方，也是近几年大模型训练数据技术演进的重要方向。

## 训练数据生命周期

![训练数据在大模型系统中的位置](images/data-position.png)

![不同训练数据的监督信息](images/supervision-types.png)

**写作目标：建立全文统一的技术认知，解释数据管道的输出如何成为模型训练的输入。**

这一小节不需要介绍太多概念，建议直接从一份真实数据出发。

假设 4.1 的数据 Pipeline 已经处理了一个开源 Python 项目，其中包含：

- 100 个源代码文件。
- 20 个历史 Bug 与 Issue。
- 30 个 Pull Request。
- 50 个单元测试。
- README、技术文档与历史修改记录。

这些数据经过采集、解析、清洗、去重、质量过滤，已经形成一个可用的数据资产。

但是，这份数据还不能直接等同于训练数据。不同训练阶段需要对它进行不同的组织。

图 4.2-2：以代码仓库为例，展示一份数据资产在整个训练生命周期中的转换。

![同一代码仓库数据在各训练阶段的转换](images/repository-lifecycle.png)

这就是建议全文采用的贯穿案例之一。

再增加一个机器人操作或视频数据案例，分别对应语言及 Agent 模型、生成及世界模型，就能避免整篇文章局限于 LLM。

在数学上，可以将训练样本统一抽象为：

\\[ d=(x,c,y,s,m) \\]

其中 \\(x\\) 是原始输入或观测，\\(c\\) 是任务条件，\\(y\\) 是预测目标，\\(s\\) 是监督信息，\\(m\\) 是元数据。

但这个定义还不足以表达 RL 数据。

对于 RL，需要进一步引入任务：

\\[ q=(x,\mathcal E,V,\mathcal C) \\]

其中 \\(\mathcal E\\) 表示环境，\\(V\\) 表示验证器，\\(\mathcal C\\) 表示执行约束。训练样本由策略模型与环境交互产生：

\\[ \tau\sim P(\tau\mid q,\pi\_\theta,\mathcal E) \\]

由此区分两种训练数据范式：

| 维度     | 静态训练数据                  | 动态训练数据               |
| ------ | ----------------------- | -------------------- |
| 典型阶段   | Pre-training、SFT、离线偏好优化 | Online RL、Agentic RL |
| 基本单位   | Document、Sample、Pair    | Task、Rollout、Episode |
| 数据产生时间 | 主要在训练之前                 | 可以在训练过程中             |
| 数据分布   | 由数据集与采样器决定              | 同时依赖当前模型和环境          |
| 系统瓶颈   | 存储、读取、预处理               | 推理、环境执行、奖励计算、调度      |

这是全文最重要的基础认知之一。

## 预训练数据

**写作目标：解释如何从 4.1 的海量数据资产中，组织出能够建立模型基础能力的数据。**

原稿中 Common Crawl、C4、FineWeb、The Pile、Dolma 等内容应当保留，但是不能再按照七八张数据集表格逐一介绍。

建议按照学习目标与数据结构展开。

### 文本、代码与科学数据

重点介绍三种不同粒度的数据组织形式。

图 4.2-3：不同预训练数据组织粒度及其上下文结构。

![文档级、仓库级和交错多模态组织](images/corpus-context.png)

这里要讲清楚，数据的组织粒度会影响模型能够学习到什么。

例如，把代码仓库拆成独立函数，模型能够学习函数级语义；保留仓库内多个文件之间的关系，则有机会学习跨文件依赖、模块调用和项目结构。

可以进一步介绍：

- Document Boundary 与 EOS。
- Repository-level Data。
- Fill-in-the-Middle（FIM）数据。

![从代码三段到 FIM 训练序列](images/fim-sequence.png)

- 数学公式、LaTeX、科学文献的数据表示。
- 长文档内部结构与跨文档上下文。

FIM 数据尤其适合展示从原始数据到学习目标的转换：

原始代码

Prefix

Middle

Suffix

一种 FIM 训练序列

FIM Prefix

Prefix

FIM Suffix

Suffix

FIM Middle

Middle

无需引入新的原始代码，通过改变序列构造方式，就可以建立代码中间补全的学习目标。

### 多模态与生成模型数据

![三种多模态数据组织方式](images/aligned-media.png)

这一部分不要单独罗列视觉数据集，而应该重点讲解数据如何与不同学习目标对应。

| 模型类型            | 训练样本          | 学习信号              |
| --------------- | ------------- | ----------------- |
| 自回归 LLM         | 文本、代码序列       | Next Token        |
| 对比学习模型          | 图文对、音文对       | 跨模态匹配             |
| 原生多模态模型         | 图文音视频交错序列     | 跨模态预测             |
| Image Diffusion | 图像、Caption、条件 | 去噪或流匹配目标          |
| Video Diffusion | 视频片段、运动描述     | 时空生成目标            |
| 语音生成模型          | 文本、语音、说话人条件   | 语音 Token 或声学目标    |
| JEPA 类模型        | 上下文观测、目标区域    | Latent Prediction |
| 世界模型            | 历史观测、动作、未来状态  | 状态或观测预测           |

这里应该给出真实的数据结构示例，并说明什么是离线存储数据，什么是训练时动态构造的数据。

以 Diffusion 为例，原始数据资产可能只有一张图片和对应描述。

```
{
  "image": "robot_001.png",
  "caption": "机械臂正在抓取桌面上的杯子",
  "width": 1024,
  "height": 768,
  "quality_score": 0.93
}
```

进入训练过程后，还需要动态构造噪声、时间步和条件输入。以一种常见的扩散参数化方式为例：

\\[ z_t=\alpha_tz_0+\sigma_t\epsilon \\]

因此：

图 4.2-4：生成模型的数据资产与真正参与训练的样本并不完全相同。

![Diffusion 原始数据到训练样本的转换](images/diffusion-sample.png)

类似地，世界模型的数据也需要区分观察序列、动作序列、未来状态以及训练过程中动态选择的预测区间。

### 预训练数据规模与预算

原稿给出的模型 Token 数量可以作为历史背景，但是这一小节不能只说模型训练使用了多少万亿 Token。

应该重点解释以下指标：

\\[ D\_{\rm unique},\quad T\_{\rm train},\quad E\_{\rm repeat} \\]

分别表示唯一数据规模、实际训练 Token 数和平均曝光次数。

例如，一套只有 5T 唯一 Token 的数据资产，通过分领域重复采样，可以产生 20T 训练 Token，但这并不意味着它包含了 20T 不重复的信息。

由此自然引出第七小节的数据配比、Data Scaling 和数据重复问题。

## 中间训练数据 Mid-training

**这是我建议新增的重点小节，也是原稿中最明显的技术缺失之一。**

传统的大模型训练流程经常被简化为：

Pre-training → SFT → RL。

但这种划分已经不足以完整描述当前的模型训练实践。

在 Pre-training 和 Post-training 之间，可以引入中间训练阶段，集中强化某些基础能力，使模型更适合后续的复杂任务学习。

这里需要区分三个相关但不完全相同的概念。

| 概念                     | 技术含义                    |
| ---------------------- | ----------------------- |
| Continued Pre-training | 在已有模型基础上继续使用预训练目标学习     |
| Mid-training           | 在基础预训练与后训练之间进行有针对性的能力强化 |
| Annealing              | 训练后期的学习率及数据分布调整策略       |

三者可以重叠，但不能直接等同。

### 为什么需要 Mid-training？

例如，预训练模型虽然已经学习了大量 Python、C++ 代码，但这些代码可能主要以单文件或短文档形式出现。

如果直接进行 Agent RL，模型可能遇到以下问题：

- 不理解跨文件的代码调用关系。
- 无法处理数万 Token 的代码上下文。
- 不熟悉工具调用与工具结果的结构。
- 在环境中连续执行多个动作时，难以获得正向反馈。

因此，可以在 RL 之前，引入长代码仓库、跨文件依赖、工具使用记录和复杂任务数据。

图 4.2-5：Mid-training 可以作为预训练数据分布与 Agent RL 任务分布之间的桥梁。

![从预训练经 Mid-training 到 Agent RL](images/midtraining-bridge.png)

### 中间训练数据的主要类型

| 数据类型                        | 构造方式           | 后续能力       |
| --------------------------- | -------------- | ---------- |
| Long-context Data           | 完整书籍、论文、代码仓库   | 长上下文理解     |
| Multi-document Data         | 相关文档组合与跨文档问题   | 信息整合       |
| Reasoning-rich Data         | 数学证明、科学推导、代码分析 | 推理基础       |
| Agentic Data                | 工具记录、操作序列、任务轨迹 | Agent 行为先验 |
| Domain-specific Data        | 医学、法律、科学等专业语料  | 领域强化       |
| Multimodal Data             | 交错模态、视频时序、视觉定位 | 多模态理解      |
| High-quality Annealing Data | 经筛选的高信息密度数据    | 训练后期能力优化   |

### 最新技术案例

建议重点参考以下工作，而不是仅使用早期的 Llama 3 和 Chinchilla。

- **GLM-5（2026）**：用于说明长上下文、Agent 能力和后续异步 Agent RL 之间的关系。

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

- **Kimi K2.5（2026）**：用于说明文本与视觉联合预训练、SFT 和联合 RL，体现多模态能力并非简单在最后增加一个视觉数据集。

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

- **Priming Base Models for Agentic Post-Training（2026 年 10 月）**：直接研究面向 Agent 后训练的 Mid-training 数据配方，讨论基础预训练和后训练之间的数据分布差异。

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

这一小节需要回答的不是“什么是中间训练”，而是：

**如何在进入后训练之前，通过改变数据分布，为模型建立更适合后续学习的能力起点。**

## 监督微调与冷启动数据

这一节要重点区分普通 SFT Data 与 RL Cold-start Data。

两者都可以使用监督微调进行训练，但目的不同。

| 维度   | 通用 SFT               | RL Cold-start SFT       |
| ---- | -------------------- | ----------------------- |
| 主要目的 | 学习指令遵循与响应格式          | 为后续 RL 建立初始策略           |
| 数据范围 | 广泛的用户任务              | 针对后续 RL 的关键任务           |
| 数据形式 | Instruction-Response | 推理过程、工具轨迹、结构化动作         |
| 质量关注 | 正确性、帮助性、覆盖度          | 正确性、可执行性、初始成功率          |
| 后续阶段 | 对齐、部署或继续训练           | Reasoning RL、Agentic RL |

### 通用 SFT 数据

![Assistant-only Loss Mask](images/assistant-mask.png)

保留单轮、多轮对话数据，并补充多模态指令数据、工具调用数据。

但是需要从 JSON 进一步讲到模型实际输入。

```
{
  "messages": [
    {
      "role": "user",
      "content": "修复 calculate_total 函数中的错误"
    },
    {
      "role": "assistant",
      "content": "问题在于使用了减法，应修改为加法。"
    }
  ]
}
```

这条数据经过 Chat Template、Tokenizer 和 Label Construction 之后，形成：

```
input_ids      = [101, 201, 202, 203, 301, 302, 102]labels         = [-100,-100,-100,-100,301,302,102]attention_mask = [1,   1,   1,   1,   1,  1,  1]
```

这里重点讲 Loss Mask，而不是仅展示对话 JSON。

### Reasoning Cold-start Data

![推理轨迹的多候选生成与验证](images/reasoning-candidates.png)

为什么不直接使用普通问答数据进行 RL？

例如，对于一个数学问题，普通 SFT 可能只提供最终答案，但 Cold-start Data 可以进一步提供结构化的推导过程、验证过程以及最终答案。

```
{
  "task_type": "math_reasoning",
  "problem": "求方程 x² - 5x + 6 = 0 的根",
  "reasoning": "因式分解为 (x-2)(x-3)=0。",
  "answer": [2, 3],
  "verification": "passed"
}
```

正式写作时重点讲冷启动数据的构造方式：

图 4.2-6：冷启动数据的来源、筛选与训练过程。

![冷启动数据的来源、筛选与训练](images/cold-start.png)

这里特别需要说明：Cold-start Data 的价值不仅在于增加模型知识，更在于改变初始策略的输出分布，使部分任务能够获得有效奖励。

不过，冷启动并非 RL 的必要条件。DeepSeek-R1-Zero 已经证明，在特定任务和奖励设置下，可以直接从 Base Model 进行 RL；冷启动的作用和最佳数据量需要通过实验判断。

arXiv+1

### Agent Cold-start Data

![Agent 轨迹的动作、反馈与修复](images/tool-demo.png)

相比数学推理数据，Agent 冷启动还需要让模型理解：

- 工具定义与参数格式。
- 何时发起工具调用。
- 如何阅读工具返回结果。
- 如何处理执行失败与重新规划。
- 何时终止任务。

例如，修复一个软件 Bug 的训练样本不能只有最终补丁，还可以包含读取代码、定位错误、修改文件、运行测试、失败后重新修复的完整轨迹。

对于多模态 Agent，还需要进一步加入屏幕截图、图像坐标、GUI 操作、语音信息等观测数据。

这部分可以结合 Kimi K2、Kimi K2.5 的 Agentic Training 技术展开。Kimi K2 已经公开介绍了大规模 Agent 数据合成和联合强化学习流程。

arXiv+1

## 强化学习与交互数据

原稿只介绍了 SFT Data 和 Preference Data，这是不够的。

在 Reasoning RL 和 Agentic RL 中，需要从传统的静态数据集转向四类不同的数据。

| 数据类型            | 产生阶段       | 主要用途               |
| --------------- | ---------- | ------------------ |
| RL Task Data    | Rollout 之前 | 定义任务、环境与评价规则       |
| Rollout Data    | 策略模型生成时    | 记录模型实际采取的行为        |
| Reward Data     | 验证器或环境执行后  | 提供学习反馈             |
| Experience Data | 数据整合之后     | 供 Policy Update 使用 |

### RL Task Data：从问答样本变成任务

普通 SFT 需要标准的输入和输出，而 RLVR 可以只提供问题、标准结果与验证方法。

例如代码训练任务：

```
{
  "task_id": "code_001",
  "prompt": "实现一个高效的斐波那契数列函数",
  "environment": "python_sandbox",
  "verifier": {
    "type": "unit_test",
    "test_file": "test_fibonacci.py"
  },
  "constraints": {
    "max_output_tokens": 8192,
    "timeout_seconds": 10
  },
  "difficulty": 0.6
}
```

这条数据没有规定模型必须生成什么代码，而是规定模型需要解决什么问题、如何执行以及怎样判断成功。

这里需要重点介绍：

| 任务领域      | Verifier             |
| --------- | -------------------- |
| 数学推理      | 数值匹配、符号计算、等价性验证      |
| 代码生成      | 编译器、单元测试、执行结果        |
| 软件 Agent  | 代码环境、补丁验证、测试覆盖       |
| 搜索 Agent  | 事实、引用、任务完成条件         |
| GUI Agent | 环境状态、目标页面、操作结果       |
| 具身智能      | 仿真环境、成功状态、动作约束       |
| 图像视频生成    | 多模态 Judge、偏好模型、条件一致性 |

这一部分要强调 Verifier 本身也是训练数据设计的一部分。

一个错误的测试用例、存在漏洞的规则或者不可靠的 Reward Model，都可能导致训练信号失真。

### Rollout Data：模型生成的训练数据

以 GRPO 为例，假设从任务池中采样一个问题，当前策略模型生成四条候选回答。

图 4.2-7：RL 数据并非固定数据集，而是当前策略、任务采样和奖励机制共同产生的训练经验。

![RL Task 到 Rollout 与 Experience Batch](images/rollout-batch.png)

真正进入 Policy Update 的数据可能包含：

```
{
  "task_id": "math_001",
  "rollout_group_id": "group_001",
  "policy_version": 1024,
  "prompt_token_ids": [101, 201, 202],
  "response_token_ids": [301, 302, 303],
  "old_logprobs": [-0.32, -0.51, -0.18],
  "response_mask": [1, 1, 1],
  "reward": 1.0,
  "finish_reason": "stop"
}
```

根据具体算法和实现，还可能包含 Reference Logprob、Value、Advantage、Returns、环境状态等字段。

这里可以让读者看到，RL 训练数据相比 SFT 数据增加了哪些信息，以及这些信息为什么不能全部在训练前准备好。

### Reward Data 与 Preference Data

原稿中偏好数据的内容应保留，但需要放到完整的 RL 数据体系中。

| 监督方式                   | 数据结构            | 典型用途             |
| ---------------------- | --------------- | ---------------- |
| Pairwise Preference    | Chosen、Rejected | Reward Model、DPO |
| Pointwise Reward       | 单个回答及评分         | Reward Learning  |
| Outcome Reward         | 最终任务成功与否        | RLVR             |
| Process Reward         | 中间步骤的评价结果       | 过程监督             |
| Environment Reward     | 环境执行反馈          | Agentic RL       |
| Multi-objective Reward | 正确性、风格、安全、成本等   | 综合能力优化           |

这里不需要重新推导 PPO、GRPO 和 DPO，而是介绍数据与奖励如何生成、存储和进入训练。

尤其需要讲清楚：

**偏好数据、奖励模型训练数据和 RL Rollout 数据并不是同一种数据。**

DPO 可以直接使用偏好对进行离线优化，而在线 RL 可以使用规则验证器，不必依赖独立的 Reward Model。

### RL 数据难度与动态采样

这是原始稿完全没有涉及、但非常值得增加的技术。

假设一个问题生成 \\(G=8\\) 条回答，每条回答的正确概率为 \\(p\\)。

对于二值奖励，如果整个 Group 全部正确或者全部错误，那么组内奖励没有差异。

在独立采样的简化假设下，具有奖励差异的 Group 概率为：

\\[ P\_{\rm informative}=1-p^G-(1-p)^G \\]

#### RL 任务难度与有效 Rollout Group 仿真

每个任务的 Rollout 数量 G

**8**

当前模型的单次任务成功率 p

**50%**

全正确

**0.39%**

全错误

**0.39%**

有奖励差异

**99.22%**

G = 2

当前 G = 8

G = 32

假设独立采样和二值奖励。该模型计算的是奖励差异出现的概率，并不意味着所有有奖励差异的轨迹都具有相同训练价值。

这可以非常直观地解释为什么 RL 任务既不能全部太简单，也不能全部超出模型能力。

如果数据全部太简单，训练过程中大量 Rollout 会产生相同的正奖励；如果数据全部太难，又可能长时间无法获得有效的成功反馈。

对于使用组内相对奖励的算法，两种情况都可能降低有效学习信号。

因此，建议重点引入：

- Difficulty-aware Sampling。
- DAPO Dynamic Sampling。
- Pass Rate Filtering。
- Online Curriculum。
- Reward Variance-aware Sampling。
- 随着模型能力提升动态更新任务池。

这部分的技术价值非常高。它把 Data Mixing 从预训练的领域权重问题，扩展到了后训练的模型能力与任务难度匹配问题。

### Agentic RL 与环境数据

对于 Agent RL，数据不再只是 Prompt 和 Response，而是一个具有状态变化的任务环境。

图 4.2-8：Agent 的训练数据由多轮模型生成和环境执行共同构成。

![代码修复 Agent 的完整 Episode](images/agent-episode.png)

这里尤其需要增加一个技术点：**Agent Environment 本身也是一种训练数据基础设施。**

传统数据集只需要保存文本或张量文件，而 Agent RL 可能需要保存：

| 环境资产                   | 作用        |
| ---------------------- | --------- |
| Task Specification     | 描述任务目标    |
| Environment Snapshot   | 恢复初始环境    |
| Tool Schema            | 定义允许调用的工具 |
| Dependencies           | 确保任务可执行   |
| Test Cases             | 验证任务是否成功  |
| Execution Logs         | 保存过程和失败信息 |
| Termination Conditions | 判断任务何时结束  |

因此，一个包含 10 万个软件任务的 Agent 数据集，实际可能不是 10 万条 JSON，而是大量能够独立启动、执行和验证的环境。

这就是大模型训练数据从 Dataset 向 Task Environment 演进的过程。

### 异步 RL 与数据时效性

这一部分建议作为面向 2026—2028 年的技术重点。

传统预训练中，即使一条训练数据提前几个月构造，它通常仍然可以参与训练。

但是在线 RL 中，一条 Rollout 是由某个特定版本的模型产生的。如果生成模型与当前训练模型之间相隔多个参数更新步骤，就可能产生数据分布偏移。

设生成轨迹时的策略版本为 \\(v_b\\)，当前训练策略版本为 \\(v_t\\)，可以定义：

\\[ \Delta v=v_t-v_b \\]

这个量可以作为策略版本陈旧程度的简单统计指标，但不能替代实际的策略分布差异。

图 4.2-9：异步生成环境中，不同版本策略产生的训练数据可能同时存在。

![异步 RL 中的多策略版本与数据时效性](images/policy-versions.png)

在数据层需要记录和管理：

- Policy Version。
- Behavior Policy Logprob。
- Rollout Timestamp。
- Trajectory Staleness。
- 截断、超时、失败和终止原因。
- 数据重用次数及适用范围。

GLM-5 等工作已经将异步 Agent RL 作为重要的训练技术。

arXiv

本节只需要从数据的生命周期、数据版本和数据有效性解释这些问题，异步 RL 算法和分布式系统的实现可以留给第二章及后续训练系统章节。

## 数据回流与蒸馏

![合成数据生成、验证与能力反馈](images/recycling.png)

这一小节是把整个后训练过程串起来的关键。

传统认知中，SFT 在 RL 之前，RL 是最后一个训练阶段。但从 DeepSeek-R1、Qwen3、Kimi K2 等模型的训练实践来看，SFT、RL 和 Distillation 可以交替进行。

因此，这里应该讲解模型训练过程中数据如何发生转换和回流。

### DeepSeek-R1：完整的后训练数据生命周期

我建议将 DeepSeek-R1 作为本篇最核心的真实案例，贯穿第 4、5、6 小节，而不是在文章中零散引用。

DeepSeek-R1 的 2025 年原始技术报告明确给出了四阶段后训练流程。

arXiv

#### DeepSeek-R1 后训练数据流

图 4.2-10：根据 DeepSeek-R1 原始技术报告第 2.3、2.4 节重绘的数据与模型训练关系。特别注意 Stage 3 重新从 Base Model 进行 SFT，以及蒸馏使用前面构造的数据。

![DeepSeek-R1 后训练数据流](images/r1-model-flow.png)

从训练数据的角度，这个案例有六个非常值得讲解的问题。

| 阶段                 | 数据层面的关键问题             |
| ------------------ | --------------------- |
| Cold-start         | 如何获得少量高质量的初始推理示范？     |
| Reasoning RL       | 如何构造有明确验证条件的推理任务？     |
| Rollout            | 模型如何生成大量候选推理过程？       |
| Rejection Sampling | 如何将有效 RL 轨迹转化为新的监督数据？ |
| Mixed SFT          | 如何整合推理能力与通用任务能力？      |
| General RL         | 如何统一可验证奖励与人类偏好奖励？     |

这个案例能够非常自然地引出 4.2 的全部数据技术。

特别是 RL 不仅仅是在消费数据，也在创造数据。经过 RL 优化的模型能够成为下一阶段的数据生产者。

### Qwen3：Thinking 与 Non-thinking 数据融合

DeepSeek-R1 只是其中一种训练配方。

Qwen3 的技术报告则展示了另一种数据组织方式：

01

**Long-CoT Cold Start**

建立长链推理行为

02

**Reasoning RL**

通过可验证任务提升推理能力

03

**Thinking Mode Fusion**

融合思考模式与非思考模式的 SFT 数据

04

**General RL**

优化通用任务及整体模型行为

Qwen3 还针对较小模型研究了从强模型进行能力蒸馏，并讨论 On-policy Distillation。

arXiv

这里应该重点解释一个数据设计问题：如果模型所有训练样本都包含长链推理，那么它可能在简单任务上也生成大量不必要的推理 Token。

因此，需要构造不同模式的数据。

| 数据类型                   | 数据设计目标       |
| ---------------------- | ------------ |
| Long-CoT               | 复杂数学、代码、科学推理 |
| Short-CoT              | 简短但必要的推导     |
| Non-thinking           | 简单问答、翻译、信息提取 |
| Tool-assisted Thinking | 需要执行工具的推理任务  |

重点是根据任务复杂程度选择适合的监督数据，而不是认为所有回答都必须有更长的 CoT。

### Specialist Distillation 与能力整合

这是近几年比较重要的训练技术路线。

DeepSeek-V3.2 的公开技术报告展示了专家模型蒸馏、大规模 Agent 任务合成和混合强化学习的训练思路。

arXiv

可以用这个历史技术案例说明，不同能力的数据不一定全部由同一个 Teacher 产生。

图 4.2-11：专家模型能力通过数据进行整合的通用技术框架，并非对某一个具体模型全部训练步骤的复刻。

![专家模型数据融合与通用模型训练](images/expert-distillation.png)

这部分可以与全书的两个贯穿模型建立联系：

- LLMSys-500B-A40 可以作为多个能力数据的教师或生成模型。
- LLMSys-50B 可以作为学生模型，学习经过验证的专家轨迹。
- 也可以在两个模型中分别执行 RL，研究不同模型规模下任务难度和训练数据有效性的变化。

这里仅作为假设性教学实验，不代表已经验证 500B-A40 一定适合作为所有任务的教师。

### Offline Distillation 与 On-policy Distillation

两者的数据生产方式存在重要区别。

| 维度     | Offline Distillation | On-policy Distillation           |
| ------ | -------------------- | -------------------------------- |
| 候选数据来源 | Teacher 预先生成         | Student 当前策略生成                   |
| 数据集    | 相对固定                 | 随学生策略动态变化                        |
| 教师作用   | 提供示范序列或目标            | 对学生产生的状态或序列提供监督                  |
| 主要问题   | 师生输出分布不匹配            | 在线教师推理成本与调度                      |
| 数据字段   | Prompt、Response      | Student Rollout、Teacher Signal 等 |

建议从数据角度介绍二者的差异，具体的蒸馏目标函数与训练算法仍然放在第二章。

这个小节结束之后，读者应该真正理解 SFT、RL、Distillation 不是完全割裂的训练方式，而是能够通过数据生产与回流连接在一起。

## 数据配比与动态调度

![静态配比、损失驱动、预测驱动与动态配比](images/mix-methods.png)

前面六个小节按照训练生命周期讲解了不同阶段的数据来源、构造及学习信号。从这里开始，需要将这些阶段背后的共性技术进行统一。

原 reference 中的 Domain Mixing、DoReMi、RegMix、Curriculum、Annealing 都应该保留，但不能只围绕预训练展开。

我建议将数据配比问题分为四个层次。

| 配比层次              | 主要变量 | 典型应用                 |
| ----------------- | ---- | -------------------- |
| Domain Mixing     | 数据领域 | 文本、代码、数学、科学          |
| Modality Mixing   | 数据模态 | 文本、图像、视频、音频          |
| Task Mixing       | 任务类型 | 推理、对话、工具、Agent       |
| Difficulty Mixing | 任务难度 | Curriculum、RL 动态任务采样 |

这四个层次共同决定模型在训练过程中实际看到的数据分布。

### 静态数据配比

设训练数据池包含 \\(K\\) 个数据域，每个域的唯一数据量为 \\(D_i\\)，采样权重为 \\(w_i\\)，总训练预算为 \\(T\\)。

\\[ P\_{\rm train}(x)=\sum\_{i=1}^{K}w_iP_i(x) \\]

\\[ T_i=w_iT,\qquad E_i=\frac{T_i}{D_i} \\]

这里假定权重按照 Token 预算定义。如果权重是样本采样概率，则需要进一步考虑各领域平均样本长度。

以下是 LLMSys 贯穿模型可以使用的一组教学数据预算。

| 数据域     | 唯一数据量 | 训练配比 | 训练 Token | 平均曝光 |
| ------- | ----- | ---- | -------- | ---- |
| 通用文本    | 6T    | 50%  | 10T      | 1.67 |
| 代码      | 1.5T  | 20%  | 4T       | 2.67 |
| 数学      | 0.5T  | 10%  | 2T       | 4.00 |
| 科学与专业数据 | 1T    | 10%  | 2T       | 2.00 |
| 其他语言及任务 | 1T    | 10%  | 2T       | 2.00 |
| 合计      | 10T   | 100% | 20T      | 2.00 |

这张表只是人为设置的仿真参数，不是真实模型公开配方。

正文重点讲清楚数据配比、唯一数据规模、重复曝光和计算预算之间的关系。

### 数据配比优化算法

建议完整介绍以下技术演进。

基础方法

**Domain Mixing / Temperature Sampling**

![Temperature Sampling 仿真截图](images/temperature-lab.png)

人工设定数据权重，对低资源领域进行上采样。

2023

**DoReMi**

利用参考模型与代理模型的超额损失，优化数据域权重。

2024—2025

**RegMix / Data Mixing Laws**

使用小模型实验建立数据配比与模型性能之间的预测关系。

![DoReMi 用超额损失更新权重，RegMix 用代理实验拟合配比与损失的关系](images/proxy-mixtures.png)

2026

**RegMix-D**

利用代理训练过程中的损失轨迹，预测和优化动态数据配比。

进一步发展方向

**Model-aware Adaptive Sampling**

结合模型当前能力、任务难度和数据生成成本调整训练数据分布。

DoReMi、RegMix 和 RegMix-D 都有公开研究可供参考。特别是 2026 年的 RegMix-D，将静态的数据配比预测进一步扩展到了动态训练轨迹，但其公开实验规模仍然有限，不能直接将结果外推到数百 B 参数模型。

arXiv+2

这里建议给出两套完整伪代码：

一套实现基于 Loss 的配比更新；另一套实现基于代理训练实验的数据配比预测。

不要只介绍论文结论。

### 跨训练阶段的数据配比变化

使用同一份阶段账本。预训练的五域读取量合计 20T，其中代码 4T；中间训练读取 500B，其中代码 125B。后续 SFT 与 RL 改按示范条数或任务数采样，退火作为阶段内的调度处理。

![跨阶段配比与实际消费](images/lifecycle-weights.png)

[交互实验](images/data-lab.html#lifecycle-weights) 可调整权重和预算，并按各阶段本身的单位换算消费量。

不过需要强调，Annealing 主要描述训练后期的调度策略，Curriculum 强调学习顺序，Adaptive Sampling 强调根据训练反馈调整采样概率。三者可以联合使用，但不能混为一谈。

### 多模态数据配比

多模态训练还存在一个额外的问题：不同模态的数据数量无法直接比较。

例如：

- 一条文本样本可能只有 512 Token。
- 一张图像可能被编码为 1,024 个视觉 Token。
- 一段视频可能产生数万个时空 Token。
- 一段语音的计算成本与音频时长和编码方式有关。

因此，多模态数据混合至少需要同时考虑：

| 配比依据              | 局限                 |
| ----------------- | ------------------ |
| Sample Ratio      | 无法反映不同样本的计算成本      |
| Token Ratio       | 不同模态的 Token 成本可能不同 |
| Compute Ratio     | 需要建立模型相关的计算成本估计    |
| Supervision Ratio | 反映监督量，但不等同于信息价值    |
| Task Ratio        | 便于能力控制，但需要考虑任务难度   |

2026 年的 Qwen3.5-Omni 技术报告适合作为原生全模态模型的研究案例，特别是音频、视频和文本之间的训练组织与时间对齐。

arXiv

## 数据采样与批构造

这一小节保留原 4.2 reference 中的重要内容，但必须与前面的训练流程建立联系。

不同训练阶段进入模型之前，都存在数据加载、采样、序列组织和批构造过程，但实际实现并不相同。

### 不同训练阶段的 DataLoader

图 4.2-12：不同学习阶段的数据消费路径。

![预训练、SFT、Online RL 与 Diffusion 的数据消费路径](images/stage-loaders.png)

这里建议重点讲解 Megatron-LM 的实际实现。

Megatron Core 的 GPTDataset 通过 Document Index、Sample Index、Shuffle Index 三种索引管理大规模训练数据，值得用真实代码解释从文档到训练样本的映射过程。

![Megatron 三类索引与 Token Stream](images/dataset-indices.png)

Megatron Core+1

### Sequence Packing 与 Loss Mask

![固定 Padding 与 Sequence Packing 的对照示意](images/packing-example.png)

![Sequence Packing 仿真截图](images/packing-lab.png)

这部分保留上一版的六条变长序列案例。

假设六条序列的长度分别为：

\\[ [2048,1536,1024,512,2560,512] \\]

总计 8,192 Token，最大序列长度为 4,096。

理想化 Packing 示例，未计额外分隔符和硬件对齐要求。实际训练加速比例还取决于算子与并行策略。

不能只讲 Packing 算法，还要讲：

- 不同独立样本之间的 Attention Mask。
- Position IDs 与序列边界。
- SFT 中真正参与 Loss 的 Assistant Token。
- RL 中真正属于模型 Action 的 Token。
- Agent 工具返回、环境观测和历史上下文如何进行 Mask。
- FlashAttention VarLen 如何减少无效填充计算。

![普通因果掩码允许后段访问前段，块对角因果掩码隔离不同样本](images/packed-causal-mask.png)

特别是 Agent 训练数据。

图 4.2-13：一种 Agent 轨迹的 Token Mask 组织方式，具体监督范围取决于训练目标。

![Agent 轨迹的 Token Mask](images/agent-mask.png)

这个例子能够连接第二章的 Agentic RL、第一章的模型计算机制和后续训练系统。

### Token Budget 与 Cost-aware Batch

![样本数相同的两个 Batch 的 Token 预算](images/batch-length.png)

建议进一步解释为什么大模型训练越来越重视 Token-based Batch，而不只是传统的 Sample-based Batch。

对于变长序列：

\\[ \sum\_{i\in\mathcal B}L_i\leq B\_{\rm token} \\]

对于使用全注意力的模型，可以近似建立计算预算：

\\[ \sum\_{i\in\mathcal B}(aL_i+bL_i^2) \leq B\_{\rm compute} \\]

其中线性项与逐 Token 计算有关，平方项近似描述 Attention 的计算成本。

对于视频和 Diffusion 模型，则需要将空间分辨率、视频帧数、Latent 维度等纳入计算成本模型。

最终这一节需要从数据视角解释：

**为什么相同的 Batch Size 不代表相同的训练负载，相同的 Token 数也不一定代表相同的计算成本。**

## 训练数据建模与仿真

建议这一节不要过于分散，最终聚焦四组仿真实验。

继续采用全书统一的 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 模型，并使用同一组数据假设贯穿预训练、中间训练、SFT 和 RL。

### 实验一：预训练与中间训练的数据预算

仿真不同领域配比、数据规模及重复曝光次数。

输出指标包括 Data Exposure、实际训练 Token 数、训练阶段预算和近似计算量。

### 实验二：SFT 与 Agent 数据的有效监督比例

对于一条包含系统指令、用户问题、推理过程、工具调用和环境返回的 Agent 轨迹：

\\[ \eta\_{\rm sup}=\frac{T\_{\rm supervised}}{T\_{\rm processed}} \\]

需要注意，该比例只是监督 Token 的数量占比，不等同于真实的学习效率。

例如：

| 数据组成             | Token 数 | 是否参与 Action Loss |
| ---------------- | ------- | ---------------- |
| System Prompt    | 512     | 否                |
| User Task        | 256     | 否                |
| Reasoning        | 2,048   | 是                |
| Tool Call        | 256     | 是                |
| Tool Observation | 8,192   | 否                |
| Final Response   | 512     | 是                |
| 合计               | 11,776  | 2,816            |

监督 Token 只占约 23.9%，但训练模型仍然需要处理大量环境上下文。

这也是 Agent 后训练系统需要优化数据组织、长上下文和算子效率的原因之一。

### 实验三：RL 数据规模、任务难度与生成成本

这个实验应该作为整篇文章最核心的仿真。

#### RL 训练数据与 Rollout 成本仿真

LLMSys 教学实验 · 单轮任务采样

RL Task 数量

**10,000**

每个任务的 Rollout 数量

**16**

平均 Prompt 长度

**1024 Tokens**

平均生成长度

**4,096 Tokens**

单次任务成功率

**20%**

假设集群聚合生成吞吐

**10,000 TPS**

生成轨迹数

**160,000**

生成 Token 数

**0.655B**

逻辑输入 Token 数

**0.164B**

具有奖励差异的任务组

**97.2%**

预计验证通过的轨迹

**32,000**

理想生成时间

**18.20 小时**

假设每条轨迹平均长度相同、奖励为二值且独立采样。逻辑输入 Token 未扣除 Prefix Sharing；生成时间不包括 Prefill、环境执行、奖励计算和参数更新。失败轨迹不等于无效训练数据。

这一仿真能够把 RL 数据、RL 推理系统和训练系统连接起来。

例如，增加 Rollout Group Size 可以提高发现不同奖励结果的概率，但也会增加模型生成成本、环境执行压力和训练数据规模。

这就是系统优化需要面对的实际问题。

### 实验四：端到端训练数据账本

建议为两个贯穿模型建立统一的 Training Data Ledger，记录各训练阶段的数据消费量及计算预算。

下面是一套示例参数。

| 训练阶段               | 示例数据预算            | 主要统计单位                |
| ------------------ | ----------------- | --------------------- |
| Pre-training       | 20T               | Training Token        |
| Mid-training       | 500B              | Training Token        |
| Cold-start SFT     | 50K × 4K          | Sample、监督 Token       |
| Reasoning RL       | 100K × 16 × 8K    | Task、Rollout、生成 Token |
| Rejection Sampling | 从 Rollout 中筛选     | 有效轨迹、覆盖率              |
| Mixed SFT          | 1M × 4K           | Sample、监督 Token       |
| Agentic RL         | 100K × 8 Episodes | Episode、Action、环境执行时间 |
| Distillation       | 根据教师及学生策略生成       | 教师 Token、学生 Token     |

上述参数全部是为了建立教学仿真而假设的，不是对未来真实模型训练配方的预测。

对于 Dense 和 MoE，可以进一步估算相同训练 Token 下的参数相关计算量，但需要考虑 Attention、Router、Embedding、专家通信及实际硬件利用率等差异，不能仅使用总参数量进行比较。

## 补充多模态、Diffusion、语音与世界模型的完整训练路线

虽然前面九个小节已经包含了不同模态的数据，但我认为正式写作时还需要增加一张横向对比图。

不能将所有模型都强行套入 LLM 的 Pre-training → Cold-start → RL → Distillation 流程。

### 不同大模型的训练数据生命周期

![不同类型模型的训练数据生命周期](images/model-families.png)

**语言与推理模型**

**原生多模态模型**

**Diffusion 生成模型**

**语音生成模型**

**世界模型**

代表性训练路线抽象。不同模型可能省略、合并、重复或重新排序其中若干阶段，尤其是生成模型与世界模型不必使用 RL。

这里有几个适合贯穿的真实案例：

| 模型           | 建议关注的训练数据问题                  |
| ------------ | ---------------------------- |
| DeepSeek-R1  | 冷启动、Reasoning RL、拒绝采样、混合 SFT |
| Qwen3        | Thinking / Non-thinking 数据融合 |
| Olmo 3       | 完整开放的预训练、中间训练、后训练数据流         |
| Kimi K2      | Agent 任务数据与联合 RL             |
| GLM-5        | 长周期环境交互与异步 Agent RL          |
| Kimi K2.5    | 文本和视觉联合训练及联合 RL              |
| Qwen3.5-Omni | 图像、视频、语音与文本联合数据              |
| Cosmos 3     | 语言、视觉、音频、动作与世界模型数据           |

其中 **Olmo 3 特别值得增加**。Ai2 不仅发布模型，还公开了各训练阶段的数据、训练配置和 Model Flow。其 Dolmino 中间训练数据包含数学、科学、代码、指令遵循、阅读理解及推理轨迹，非常适合用来解释实际模型如何从预训练过渡到后训练。

allenai.org+1

Cosmos 3 则可以作为世界模型的独立技术案例，其公开资料明确涉及语言、图像、视频、音频和动作的联合处理与生成。

NVIDIA Newsroom

## 本节学习目标

第一代：以数据集为中心

**Dataset → Model**\
数据提前构造，模型被动学习已有数据。

第二代：以训练阶段为中心

**Pre-training → Mid-training → SFT → RL**\
不同阶段通过不同的数据分布和监督方式建立模型能力。

第三类正在发展的训练范式

**Model → Rollout → Environment → Verification → Data → Model**\
模型不仅消费训练数据，也参与生成、验证和选择下一阶段的训练数据。

这些不是严格的历史代际关系，而是三种逐步扩展、可以并存的数据训练范式。

我认为 V3.0 真正值得保留的核心，是将**数据流、模型流、训练流和计算流**统一在一个框架下。

4.2 不应该只是告诉读者大模型训练使用了哪些数据，而应该告诉读者，一个具备推理、生成、理解与交互能力的大模型，究竟是怎样通过不同阶段的数据学习和反馈闭环逐步训练出来的。

## REFERENCE 资料与阅读定位

- **课程与研究资料** [Stanford CS336](<https://cs336.stanford.edu/?utm_source=chatgpt.com>) — 原文对应：2025；数据、Scaling Laws、训练流程。

- **原始论文** [Chinchilla](<https://arxiv.org/abs/2203.15556?utm_source=chatgpt.com>) — 原文对应：2022；参数量、数据量与计算预算。

- **技术资料** [FineWeb](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1?utm_source=chatgpt.com>) — 原文对应：2024；预训练数据构建与质量实验。

- **原始论文** [DataComp-LM](<https://arxiv.org/abs/2406.11794?utm_source=chatgpt.com>) — 原文对应：2024；固定训练预算的数据实验。

- **原始论文** [Xie 等，DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining（NeurIPS 2023）](<https://arxiv.org/html/2305.10429>) — 方法段的 excess loss、代理训练和主语料重采样。读代理模型、参考模型与域的 excess loss，追踪域权重更新与主训练重采样之间的接口。

- **原始论文** [Liu 等，RegMix: Data Mixture as Regression for Language Model Pre-training（2024）](<https://arxiv.org/html/2407.01492>) — §3 和图 3，重点是 §3.3「Simulate and predict」。查小模型的数据混合实验、回归预测和大模型验证；记录预算及可比较指标。

- **原始论文** [RegMix-D](<https://arxiv.org/abs/2606.18663?utm_source=chatgpt.com>) — 原文对应：2026；动态数据配比。

- **官方技术资料** [Olmo 3 Model Flow](<https://allenai.org/blog/olmo3?utm_source=chatgpt.com>) — 原文对应：2025；完整训练生命周期。

- **原始论文** [Priming Base Models for Agentic Post-Training](<https://arxiv.org/abs/2610.22019?utm_source=chatgpt.com>) — 原文对应：2026；Agent Mid-training 数据设计。

- **原始论文** [DeepSeek-AI，DeepSeek-R1（2025）](<https://arxiv.org/html/2501.12948>) — §3「DeepSeek-R1」的四阶段流程。按冷启动、推理 RL、拒绝采样后的 SFT 与再 RL 定位数据进入各阶段的时点，区分原始语料和模型生成轨迹。

- **原始论文** [Qwen3 Technical Report](<https://arxiv.org/html/2505.09388?utm_source=chatgpt.com>) — 原文对应：2025；重点阅读第 3、4 节。

- **原始论文** [DAPO](<https://arxiv.org/abs/2503.14476?utm_source=chatgpt.com>) — 原文对应：2025；Dynamic Sampling、可验证任务。

- **原始论文** [DeepSeek-V3.2](<https://arxiv.org/abs/2512.02556?utm_source=chatgpt.com>) — 原文对应：2025；专家蒸馏与 Agent 任务合成。

- **原始论文** [Kimi K2](<https://arxiv.org/abs/2507.20534?utm_source=chatgpt.com>) — 原文对应：2025；Agent 数据与联合 RL。

- **原始论文** [GLM-5](<https://arxiv.org/abs/2602.15763?utm_source=chatgpt.com>) — 原文对应：2026；Agentic RL 与异步训练。

- **原始论文** [Kimi K2.5](<https://arxiv.org/abs/2602.02276?utm_source=chatgpt.com>) — 原文对应：2026；联合视觉语言训练。

- **原始论文** [Qwen3.5-Omni](<https://arxiv.org/abs/2604.15804?utm_source=chatgpt.com>) — 原文对应：2026；全模态数据与时序对齐。

- **官方技术资料** [NVIDIA Cosmos 3](<https://research.nvidia.com/labs/cosmos-lab/cosmos3/?utm_source=chatgpt.com>) — 原文对应：2026；世界模型与动作数据。

- **官方文档** [Megatron Core Dataset](<https://docs.nvidia.com/megatron/api-guide/core/datasets?utm_source=chatgpt.com>) — 原文对应：持续更新；数据索引、Shuffle、Batch。

- **官方文档** [Hugging Face TRL](<https://huggingface.co/docs/trl/?utm_source=chatgpt.com>) — 原文对应：持续更新；SFT、RL 数据格式及训练实现。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「最新技术案例」中的图源或展示入口。

- **同一资料的原文链接** [DoReMi](<https://arxiv.org/abs/2305.10429?utm_source=chatgpt.com>) — 原文对应：2023；数据域权重优化。

- **同一资料的原文链接** [RegMix](<https://arxiv.org/abs/2407.01492?utm_source=chatgpt.com>) — 原文对应：2024–2025；配比预测与代理实验。

- **同一资料的原文链接** [DeepSeek-R1](<https://arxiv.org/html/2501.12948v1?utm_source=chatgpt.com>) — 原文对应：2025；重点阅读 2.3、2.4 节。

- **编写说明** [选材与写作说明](#目录大纲) — 我建议参考资料不再按照数据集分类搜集，而是按照训练阶段和对应技术问题搜集。 其中我建议选取 DeepSeek-R1、Olmo 3、Qwen3、Kimi K2.5、Cosmos 3 作为五个主要模型案例，其他模型和论文用于补充具体技术。 这样不会导致正文变成模型技术报告的简单罗列。

## 正文采用的第三方图版

下列 PNG 取自作者原图。论文图按图版边界裁取，保留坐标、图例、箭头和全部分图。Cosmos 样例使用官方发布的原始观测。

|出处与图号|正文素材|阅读位置|
|---|---|---|
|[FineWeb，Figure 2](https://arxiv.org/pdf/2406.17557#page=4)|[fineweb-base-filter.png](images/fineweb-base-filter.png)|相同训练 token 下的基础过滤消融|
|[Olmo 3，Figure 1](https://arxiv.org/pdf/2512.13961#page=3)|[olmo-model-flow.png](images/olmo-model-flow.png)|基座与后训练评测分别使用左右轴|
|[DeepSeek-R1 v1，Figure 3](https://arxiv.org/pdf/2501.12948v1#page=8)|[r1-zero-response-length.png](images/r1-zero-response-length.png)|R1-Zero 训练中输出长度的变化|
|[DAPO，Figure 6](https://arxiv.org/pdf/2503.14476#page=8)|[dapo-dynamic-sampling.png](images/dapo-dynamic-sampling.png)|按训练步数比较动态采样|
|[Qwen3，Figure 1](https://arxiv.org/pdf/2505.09388#page=9)|[qwen3-post-training.png](images/qwen3-post-training.png)|旗舰和轻量模型的训练路径|
|[DoReMi，Figure 1](https://arxiv.org/pdf/2305.10429#page=2)|[doremi-reweighting.png](images/doremi-reweighting.png)|代理模型输出的域权重|
|[RegMix，Figure 3](https://arxiv.org/pdf/2407.01492#page=4)|[regmix-mixture-search.png](images/regmix-mixture-search.png)|从代理实验预测域配比|
|[Kimi K2.5，Figure 9](https://arxiv.org/pdf/2602.02276#page=22)|[kimi-vision-mix.png](images/kimi-vision-mix.png)|固定视觉文本预算的注入时机消融|
|[Cosmos 3，Vision-Language Reasoning](https://research.nvidia.com/labs/cosmos-lab/cosmos3/assets/vision-language/action-cot-input.png)|[cosmos-gripper-input.png](images/cosmos-gripper-input.png)|二维轨迹任务的输入图像|

## 数据记录、版本与工程复算

[公开记录摘录及指纹](images/public-records.json) 保留原字段。每行的 `row_sha256` 对完整行的 UTF-8 规范 JSON 计算（键排序，保留 Unicode，分隔符为逗号和冒号）；`fields` 只含正文使用的选择或截断。行号从 0 起算。Tülu 保留完整对话以复算分词。DAPO 从原文件读取，Task 与生成后的 Experience 分开。

|源与版本|可复核的记录|用途|
|---|---|---|
|[HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc) · `9bb295dd`|sample-10BT / train / 3|文档与上游 token 计数|
|[allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be) · `b14afda6`|default / train / 15|两轮助手回复与监督范围|
|[open-thoughts/OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/tree/61bcf9d4eb38b30295efc2021227a63cc5bb34c8) · `61bcf9d4`|default / train / 605014|数学示范及独立枚举验证|
|[BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674) · `65877096`|default / train / 0|规则型任务与 ground truth|
|[SWE-Gym/SWE-Gym](https://huggingface.co/datasets/SWE-Gym/SWE-Gym/tree/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb) · `bb94ed9e`|default / train / 0|指定基础提交、回归测试与新测试|
|[SWE-Gym/OpenHands-SFT-Trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories/tree/4aaa5a4a4b5861f4799d2336908760c190ac3b17) · `4aaa5a4a`|default / train.success.oss / 0|目录查看调用与环境返回|
|[openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e) · `40b43656`|default / train / 0|同题四种回答的 helpfulness 评分|

- Dolmino 使用 [1124 固定版本的分片](https://huggingface.co/datasets/allenai/dolmino-mix-1124/blob/0712510b8ad35d5ee5995ed0109f32da75dbcf72/data/dclm/0000/dclm-0000.json.zst) 中第一条 JSON。Open X 使用 [Berkeley Cable Routing 的固定 GCS 对象](https://storage.googleapis.com/gresearch/robotics/berkeley_cable_routing/0.1.0/berkeley_cable_routing-test.tfrecord-00000-of-00004?generation=1696266241714094) 的首条 TFRecord；样本位于 test。结合 [TFDS 字段](https://www.tensorflow.org/datasets/catalog/berkeley_cable_routing) 解码。
- [原始行校验脚本](images/verify-records.py) 使用 pyarrow。在 images 目录运行 `python verify-records.py`，逐项比对原行 SHA-256，并独立枚举数学题的答案。已有 DAPO 原文件时可传入 `--dapo-parquet` 避免重复下载。
- Tülu 的模板及分词器取自 [Ai2 的固定模型版本](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B/tree/666943798adbde0b1aff34626007e26986a3c107)。在 images 目录运行 `python tokenize-dialog.py tokenizer.json tokenizer_config.json`，需 tokenizers 与 Jinja2。先校验两文件摘要，再按模板字符偏移构造输出掩码。
- `python batch-example.py` 使用 Python 标准库。种子 52 产生加权抽样和全局 shuffle，种子 87 产生短轨迹和长轨迹；每个 loss 位置、段内注意力及重排后的行为概率均有断言。增加 `--torch` 可用 PyTorch 的 SDPA、交叉熵和 autograd 对比装箱与逐段执行；本次使用 PyTorch 2.15.0、CPU、float64。
- `python mixture-study.py` 需要 NumPy，重建网页读取的 [数值文件](images/mixture-study.json)。模型、数据生成、随机种子、候选单纯形和预算折算见 [实现](images/mixture-study.py)。综合验证损失用于选配方，未用独立测试集作泛化断言。
- 四幅可编辑图按作者提供的截图组织：[生命周期](images/training-lifecycle.drawio)、[训练账本](images/manifest-ledger.drawio)、[三域对照](images/mixture-design.drawio)、[训练张量](images/packed-tensors.drawio)。PNG 用于页面与打印，定量曲线读取计算结果。

### 第三方图版的使用条件

以对应版本摘要页的 Rights to this article 为准。FineWeb、Olmo 3、RegMix 标示 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)；Kimi K2.5 标示 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。图版均摘自原作并裁去页边，保留作者图内的坐标和图例。R1 v1、DAPO、Qwen3、DoReMi 标示 [arXiv 非独占分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)，该授权对象是 arXiv。Cosmos 观测图来自 [NVIDIA 官方项目页](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)，页面未给该图单独的开放许可。后五图记录的是原作出处，未取得单独的转载授权。
