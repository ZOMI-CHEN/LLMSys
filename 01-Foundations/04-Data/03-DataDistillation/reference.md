<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.3 数据合成与蒸馏

## 目录大纲

**大纲范围**　模型驱动的数据生成：Teacher Generation、Self-Instruct、Evol-Instruct、Magpie；推理数据蒸馏：Cold Start、Rejection Sampling、Verifier、Multi-Teacher Fusion、Difficulty Matching；Agent 数据生产：Generative Teaching、Task Synthesis、Environment Generation、Trajectory Distillation；跨模态数据合成：图像编辑、视频、语音、音乐、世界模型与具身智能；数据飞轮：Failure Mining、Targeted Data Generation、Closed-loop Learning、Data Provenance、Model Collapse。

**贯穿模型写作切入点**　以 LLMSys-500B-A40 和 LLMSys-50B Dense 为例，分析教师生成、多教师协作、Agent 轨迹生产、有效样本率、单位数据成本及能力反馈驱动的数据飞轮。教师和学生角色根据任务调整，不预设大参数模型在所有任务中都是最佳教师。

**章节核心问题**　利用已有模型、Agent、工具及环境，主动生产具有目标能力的训练数据，并建立可验证、可扩展、可持续迭代的数据生产系统。

### 模型驱动的合成数据

用 Phi 与 Self-Instruct、Magpie 对照从种子和已有模型能力产生数据的机制。

从真实知识、原始文档和种子任务出发，建立教师生成、数据增强、合成数据和数据蒸馏的统一认知。

结合 Phi 合成教材、Self-Instruct、Evol-Instruct 和 Magpie，讲解知识重构、指令生成、难度演进与无种子数据生成机制。

明确生成策略、教师模型、数据验证器之间的关系。

### 推理数据生成与能力蒸馏

用 DeepSeek-R1 与 OpenThoughts3 对照轨迹采样、筛选和难度匹配。

以 DeepSeek-R1 为核心案例，拆解冷启动数据、推理 RL 检查点、 Batch 采样、拒绝采样、监督数据构建及跨模型能力迁移。

结合 OpenThoughts3 的数据生成实验，讲解教师选择、多教师融合、任务难度匹配、多候选生成、结果验证与过程验证。

重点讨论数据生产过程，不重复 3.9 的蒸馏损失和学习算法。

### Agent 驱动的数据生产

结合 AgentInstruct 和 Nemotron 线索，观察教师、工具及环境如何协作生产轨迹。

以 Microsoft AgentInstruct、SWE-smith、NVIDIA Nemotron 与 NeMo 为核心案例，讲解 Agent 数据生产工作流、任务生成、环境构建、工具执行、轨迹采集和自动验证。

通过代码修复、工具调用等具体任务，分析如何构建 Agent SFT 数据、RL 冷启动数据和可验证 RL 任务。

融合环境模拟、Skill 驱动数据生成、多 Agent 协作和能力缺口驱动的任务合成。

### 多模态与物理世界数据合成

保留图像编辑、视频和 Cosmos 相关世界模型案例，明确所需的监督字段。

以 InstructPix2Pix 为例，分析 LLM 和 Diffusion 模型如何协同生成图像编辑监督数据。

以 Cosmos-Drive-Dreams 为例，分析世界模型、场景条件、视频生成和传感器数据如何协同构建物理世界训练数据。

扩展至视频、语音、音乐、具身智能，重点讨论语义、时序、几何和物理一致性。

### 数据飞轮与持续数据生产

用 NVIDIA Data Flywheel 的失败挖掘和数据回流说明闭环，并在详细仿真中核对成本。

以 NVIDIA Data Flywheel Blueprint 为实际工程案例，分析数据采集、失败挖掘、能力缺口分析、任务合成、教师执行、数据验证、学生训练和独立评估之间的闭环关系。

讲解节点级能力蒸馏、异构模型选择、 Batch 推理、数据版本管理、有效数据成本和真实与合成数据的协同机制。

分析递归数据生成的误差传播、Model Collapse、外部知识注入与质量控制。

**仿真与可视化**

- 多教师采样策略、有效样本率与单位数据生成成本。
- 数据飞轮迭代过程中的长尾数据分布变化。
- DeepSeek-R1 数据生产流、Agent 数据生产工作流、跨模态数据合成与节点级模型蒸馏结构图。

**章节边界**

5.1 负责数据加工流水线，5.2 负责训练阶段的数据组织与配比，5.3 负责主动数据生产及数据飞轮，5.4《多模态数据》负责采集、标注、对齐和组织，5.5《大模型测评》负责评测体系。

3.9 负责蒸馏学习算法，3.8 负责 Agentic RL 的学习过程，3.10 负责持续学习，4.5 负责递归自我改进（RSI）机制。本节聚焦数据侧实现，不重复上述章节的核心算法。

- **DeepSeek-R1 + OpenThoughts3：** 讲明白一个模型怎样为另一个模型生产训练数据。
- **AgentInstruct + SWE-smith + Nemotron：** 讲明白模型、Agent、工具和环境怎样协作生产复杂训练数据。
- **NVIDIA Data Flywheel：** 讲明白数据生产、能力蒸馏与模型演进怎样形成持续闭环。

Magpie、InstructPix2Pix 和 Cosmos 则用于补充关键技术机制与非 LLM 场景。

这样整篇文章就不再是数据蒸馏的技术名词介绍，而是一篇真正讲解**如何构建大模型训练数据生产系统**的技术文章。

## 章节定位与写作思路

这一节应该真正回答三个问题：

- **Data Generation：** 一个已经训练好的模型，怎样为另一个模型生产高质量训练数据？
- **Agentic Data Generation：** 怎样通过多个模型、Agent、工具和环境交互，生产单一教师模型难以生成的数据？
- **Data Flywheel：** 怎样根据模型训练和实际应用中的反馈，持续发现能力缺口、生产数据并提升模型能力？

这三个问题形成递进关系，也自然区分了 5.3 与 3.9 的内容。

## 重新理解数据飞轮：概念没有消失，而是实现机制发生了变化

我不完全认同数据飞轮已经过时的判断。至少从 NVIDIA 公开的 Data Flywheel Blueprint、NeMo 数据工具链，以及 2026 年关于 Agentic Data Synthesis、Closed-loop Learning 的研究来看，数据飞轮仍然具有实际工程价值。

变化主要在于：以前的数据飞轮更多强调用户使用产品后积累数据，现在则进一步强调模型主动发现能力缺口，并利用其他模型、Agent 和环境生产训练数据。

NVIDIA 已经公开了针对 Agent 工具调用场景的数据飞轮工程实现，通过生产环境中的交互数据构建评估集与微调数据集，再进行模型定制、评估与部署。2026 年 10 月的研究 *Know What You Don't Know* 则进一步研究如何将学生 Agent 的能力缺口转化为下一轮数据生成决策。

NVIDIA Technical Blog+

### 传统数据飞轮：用户驱动

### 新一代数据飞轮：能力驱动

图 1：从被动积累用户数据，到主动构建目标能力所需的数据。两种飞轮可以同时存在。

![用户驱动与能力驱动的数据飞轮](images/feedback-cycles.png)

数据飞轮不应该在文章中作为一个孤立的商业概念来介绍，而应该是整篇文章最终建立起来的**数据、模型、评估、环境四者之间的系统闭环**。

上一稿中的多教师融合、难度匹配、数据筛选、生成成本、真实与合成数据配比全部保留，但是不再单独堆成概念性小节，而是放入对应案例，解释这些技术为什么出现、怎样实现、解决了什么问题。

## 模型驱动的合成数据

### 从一个教师模型生产另一个模型的训练数据开始

文章开头不需要重新介绍教师学生架构，而是直接提出一个实际问题：

假设我们已经拥有一个能力很强的 LLMSys-500B-A40 MoE，但是希望训练一个成本更低的 LLMSys-50B Dense，让它具备较强的专业知识、指令遵循以及代码能力。除了人工收集数据，我们应该怎样利用已有的大模型？

图 2：教师模型通过生成训练数据传递能力，学生不需要访问教师的内部参数。

![教师与学生的数据传递](images/knowledge-transfer.png)

这一部分需要建立统一的数据生成数学认知。

设原始知识和任务数据为 \\(x\\)，数据生成策略为 \\(g\\)，教师模型为 \\(T\\)，则生成过程可以表示为：

\\[ y_i\sim P_T(y\mid g(x)) \\]

经过验证和筛选以后，得到训练数据：

\\[ \mathcal D\_{\mathrm{syn}} =\\{(x_i,y_i)\mid V(x_i,y_i)=1\\} \\]

其中，\\(g\\) 决定生成什么任务，\\(T\\) 决定怎样生成答案，\\(V\\) 决定哪些结果可以进入训练数据集。

**5.3 的技术重点就是如何设计这三个组成部分，而不是再次推导学生模型的蒸馏损失。**

### 案例 A：从原始知识生产合成教材

可以参考 Phi 系列早期的 *Textbooks Are All You Need* 技术路线。

例如已有一份 GPU Memory Coalescing 技术文档，直接进行预训练只能让模型学习文档中的文本分布。利用教师模型则可以将这份文档转化为不同形式的训练数据。

原始知识

GPU 中相邻线程访问连续地址，有助于合并全局内存访问事务。

教师模型进行知识重构

**教材数据**

解释 Warp、Memory Transaction 与访存合并的关系。

**指令数据**

为什么连续访存通常比跨步访存效率更高？

**代码数据**

生成合并访存和非合并访存的 CUDA 示例。

**推理数据**

给定线程地址分布与事务粒度，计算访存事务数量。

教学示例，并非 Phi 原始训练数据。

通过一个实际知识点，读者能够理解为什么同一份原始文档可以被重构成预训练、SFT 和推理训练等不同阶段的数据。

### 案例 B：从 Self-Instruct 到 Magpie

接下来解释数据生成技术的演进，而不是单纯介绍论文。

| 技术                 | 输入         | 数据生成逻辑        |
| ------------------ | ---------- | ------------- |
| Self-Instruct      | 少量人工指令     | 扩展相似任务并生成答案   |
| Evol-Instruct      | 已有指令       | 增加约束、推理深度和复杂度 |
| Persona Hub        | 角色与领域信息    | 扩展不同知识领域和任务分布 |
| Magpie             | 对话模板       | 模型自主生成用户问题与回答 |
| Agentic Generation | 原始知识、工具、环境 | 根据目标自主设计和执行任务 |

Magpie 是一个特别适合展开的案例。它利用已经对齐的模型，在仅提供特定对话模板的情况下，让模型自回归生成用户问题，然后继续生成回答。

GitHub+1

Step 1：只提供用户角色的起始模板

<|start_header_id|>user<|end_header_id|>

等待模型自行生成用户问题……

Step 2：教师模型生成 Instruction

如何计算一个 Transformer 模型推理时的 KV Cache 显存占用？

Step 3：教师模型生成 Response

KV Cache 的容量取决于模型层数、序列长度、KV Head 数量、Head Dimension 以及数据精度……

Step 4：形成学生模型可以使用的 SFT 样本

```
{
  "instruction": "如何计算 KV Cache 显存占用？",
  "response": "KV Cache 的容量取决于……"
}
```

图 3：Magpie 生成机制的简化教学示例，实际实现需要匹配模型的 Chat Template 和生成终止条件。

这里应该强调一个关键问题：教师模型能够生成大量数据，并不意味着它能够自动创造无限的新知识。生成的数据可能复制教师的偏差、错误和知识边界。

因此，后面的验证器、多教师和 Agent 环境交互就有了明确的技术演进动力。

## 推理数据生成与能力蒸馏

### 案例 C：DeepSeek-R1 的数据生产过程

这一部分应该作为整篇文章第一个重点案例。

不要仅仅描述 DeepSeek-R1 使用了多少训练数据，而是要解释这些数据究竟是怎样生产出来的、生产数据的模型是什么、最后这些数据给谁使用。

图 4：根据 DeepSeek-R1 公开技术报告简化的数据流，省略部分训练与奖励细节。

![DeepSeek-R1 数据生产流](images/r1-data.png)

DeepSeek-R1 公开的训练流程结合了冷启动、推理强化学习、拒绝采样与监督微调，也利用约 80 万条整理后的数据训练较小的 Dense 模型。

Nature+2

这里实际上可以拆解出四种不同的数据生产机制。

| 数据生产阶段                   | 数据来源           | 数据用途            |
| ------------------------ | -------------- | --------------- |
| Cold Start               | 高质量推理示范        | 初始化推理模型         |
| Reasoning RL             | 模型采样与可验证任务     | 通过 RL 获得更强推理能力  |
| Rejection Sampling       | 推理 RL 检查点生成的答案 | 构建新一轮高质量 SFT 数据 |
| Cross-model Distillation | 已整理的推理与通用数据    | 将能力迁移到其他模型      |

这也是理解数据飞轮的一个非常好的早期案例：**模型不仅是数据的消费者，同时也是下一阶段训练数据的生产者。**

### 深入技术：为什么不能直接把教师回答拿去训练？

假设教师模型针对同一道编程题生成四条推理轨迹：

**任务：** 在 O(n) 时间内找到数组中的最长连续递增子序列长度。

**轨迹 A**

正确算法，所有测试通过

保留

**轨迹 B**

正确结果，但时间复杂度不符合要求

剔除或修复

**轨迹 C**

推理合理，但边界条件失败

剔除或修复

**轨迹 D**

不同实现方式，所有测试通过

保留

图 5：利用程序执行和任务约束筛选教师生成的训练数据。

如果生成了正确的最终答案，也不意味着中间推理过程一定正确。因此需要讲解 Outcome Verification 和 Process Verification 的区别，以及验证器本身可能引入的误判。

拒绝采样、多候选生成、去重、多样性筛选，都在这里结合案例展开。

### 案例 D：OpenThoughts3——教师模型是不是越大越好？

这是上一稿缺乏的一个非常有价值的技术案例。

OpenThoughts3 进行了大规模数据生成配方的消融研究，最终选择 QwQ-32B 作为教师模型，构建 120 万条推理数据，并训练 OpenThinker3-7B。其研究过程说明，教师模型选择、任务来源、回答采样次数以及数据筛选机制都会影响学生模型的最终能力。

arXiv+1

### OpenThoughts3-1.2M 真实数据配比

**1,200,000 条样本**

数学

850,000

70.8%

代码

250,000

20.8%

科学

100,000

8.3%

### OpenThinker3-7B 公开评测结果

0%25%50%75%100%AIME 2025LiveCodeBenchGPQA Diamond

来源：OpenThoughts: Data Recipes for Reasoning Models。评测结果来自论文，并非仿真数据。

arXiv+1

这个案例应该重点引出：

**最强的教师模型不一定是最合适的数据生产模型，最多的数据也不一定是最有效的训练数据。**

模型之间存在能力结构、表达风格、推理长度、任务难度和可学习性的差异。

结合这一点，介绍 Multi-Teacher Fusion：

\\[ \mathcal D\_{\mathrm{syn}}= \operatorname{Select} \left( \bigcup\_{j=1}^{M}\mathcal D\_{T_j} \right) \\]

不同教师可以擅长代码、数学、视觉理解、工具使用等不同任务，由数据生成调度器选择教师，再进行统一验证和质量控制。

这里应当用 OpenThoughts 的真实实验作为教师选择的技术依据，而不是凭模型参数量推测蒸馏效果。

## Agent 驱动的数据生产

**这是我认为整个 5.3 最应该重点写的部分，也是相比上一稿需要增加最多技术细节的地方。**

传统的数据蒸馏通常采用一个教师模型生成答案、学生模型学习答案的方式。但是，当训练目标变成复杂任务规划、代码修复、工具调用、视觉编辑和具身智能时，仅依靠一个教师模型生成文本已经不够了。

因为训练数据不仅需要包含知识，还需要包含**执行过程、环境反馈、错误修复和决策经验**。

### 案例 E：Microsoft AgentInstruct——用 Agent 生产训练数据

Microsoft 的 AgentInstruct 是一个非常适合本节展开的案例。它并非简单地用大模型生成更多问答，而是设计多个 Agent 工作流，将原始文档转化为具有不同能力目标的训练数据。

该项目生成了约 2500 万条训练数据，并用于 Mistral-7B 基础模型的后训练，同时公开了其中 100 万条数据。

Microsoft Research

其技术架构可以分解为三个主要阶段。

图 6：AgentInstruct 的三个数据生成工作流。内部角色是用于解释工作流功能的简化抽象，不是原论文 Agent 配置的逐项复刻。

![AgentInstruct 的内容转换、种子指令生成与指令优化](images/generative-teaching.png)

假设现在希望训练一个熟悉 AI 芯片编译器的专业模型，使用 AgentInstruct 类似的方法可以将原始技术文档转换为数据生产任务。

| Agent 角色        | 输入        | 执行操作                   | 输出       |
| --------------- | --------- | ---------------------- | -------- |
| Knowledge Agent | MLIR 技术文档 | 提取算子、Dialect 和 Pass 知识 | 结构化知识    |
| Task Designer   | 结构化知识     | 设计不同类型的技术任务            | 指令集合     |
| Evolution Agent | 初始任务      | 增加硬件和编译约束              | 高难度任务    |
| Teacher Agent   | 技术任务      | 生成解释、代码或解决方案           | 候选答案     |
| Execution Agent | 生成的代码     | 编译、运行、单元测试             | 执行结果     |
| Critic Agent    | 答案和执行结果   | 检查质量与逻辑                | 接受、修改或拒绝 |

这个例子是建议正文采用的工程化扩展，不是 Microsoft 原始系统的精确复现。

需要让读者理解：多个 Agent 不一定需要多个独立训练的模型。同一个 500B-A40 教师模型可以通过不同的 System Prompt、上下文、工具权限和任务状态，承担不同的数据生产角色。也可以按任务调用不同规模的模型，降低生成成本。

### 案例 F：SWE-smith——如何生产真实可执行的 Agent 轨迹？

AgentInstruct 主要解释 Agent 怎样生产指令数据，而 SWE-smith 则非常适合解释怎样进一步生产**任务、环境和执行轨迹**。

SWE-smith 从 Python 代码仓库构建可执行环境，自动制造能够使现有测试失败的代码修改，从而生成软件修复任务。

公开研究基于 128 个 GitHub 仓库生成约 5 万个任务实例，并用于训练 SWE-agent-LM-32B。该模型在 SWE-bench Verified 上取得了 40.2% 的 Pass\@1 任务解决率。

papers.nips.cc

图 7：基于 SWE-smith 思路的软件工程任务与轨迹生产流程。

![SWE-smith 任务与轨迹生产](images/swe-trajectory.png)

这个案例可以彻底讲明白一个问题：**Agent 的训练任务不一定来自人类真实提出的问题，也可以由系统主动构造。**

例如一个正常的函数：

```
def average(values):    return sum(values) / len(values)
```

数据生成系统将除法操作修改为乘法，构造一个有确定缺陷的任务，再运行原有的单元测试，确保该修改确实引入了错误。

教师 Agent 随后进入这个代码环境，执行如下操作：

1. **读取代码**

   Tool: read_file("math_utils.py")
2. **运行测试**

   Tool: pytest

   Expected 3.0, received 27
3. **定位缺陷并修改代码**

   Tool: apply_patch()

   将乘法恢复为除法。
4. **重新验证**

   Tool: pytest

   All tests passed
5. **保存完整轨迹**

   Task + Observations + Actions + Tool Results + Outcome

图 8：人为简化的 Coding Agent 轨迹生成示例，不是 SWE-smith 数据集中的原始样本。

这里可以进一步解释 Agent 轨迹的数据结构。

\\[ \tau=(o_0,a_0,o_1,a_1,\ldots,o_H) \\]

其中：

- \\(o_t\\)：Agent 在第 \\(t\\) 步观察到的环境状态。
- \\(a_t\\)：模型生成的操作，包括工具调用。
- \\(H\\)：任务执行 Step 。
- \\(R(\tau)\\)：环境对整条轨迹的反馈。

这样，一条 Agent 数据就不再是普通的 Question–Answer，而是一段可用于学习的交互经验。

### 案例 G：Nemotron——从合成任务到 SFT、RL 的完整工程链路

SWE-smith 更适合讲清楚技术原理，而 NVIDIA NeMo Data Designer、NeMo Gym、NeMo RL 更适合讲解工业化实现。

NVIDIA 已经提供了公开教程，将合成任务生成、Agent 轨迹生成、环境验证与 GRPO 训练连接起来。其中包括 Workplace Assistant 和 LangGraph CLI 等任务环境。

NeMo Gym+1

图 9：参考 NVIDIA NeMo 公开工具链抽象出的合成数据与训练系统，并非唯一的部署拓扑。

![NeMo 合成任务和训练工具链](images/nemo-training.png)

尤其需要强调 SFT 数据与 RL 数据的本质区别。

|        | Agent SFT 数据 | Agent RL 数据   |
| ------ | ------------ | ------------- |
| 生成任务   | 需要           | 需要            |
| 教师参考轨迹 | 通常需要         | 可选            |
| 可执行环境  | 生成时非常有价值     | 在线交互式 RL 通常需要 |
| 验证器    | 用于数据筛选       | 用于产生奖励        |
| 学生模型   | 模仿教师行为       | 自主执行任务        |
| 数据生成目标 | 正确、可学习的示范    | 可探索、可验证的任务空间  |

这能够与 5.2 的数据组织、3.8 的 Agentic RL 形成非常好的衔接。

### 进一步的技术演进：从轨迹生成到环境生成

2026 年值得融入的技术方向，是让数据生成系统不再局限于已经存在的工具环境。

例如：

| 研究方向                                                | 技术机制                            |
| --------------------------------------------------- | ------------------------------- |
| Environment-free Synthetic Data Generation（2026.07） | 从 API 描述出发，模拟具有状态变化的 Agent 交互轨迹 |
| SKT（2026.08）                                        | 从 Agent Skills 构建技能相关任务及可执行轨迹   |
| Know What You Don't Know（2026.10）                   | 根据学生 Agent 的能力缺口调整后续数据生成空间      |

这些研究分别扩展了工具环境、任务来源和反馈机制，是 Agent 数据生产正在发展的方向，但不能将初步研究直接视为已经成熟的工业标准。

arXiv+2

这里不需要增加一个论文综述小节，只需要将这些技术融入 Agent 数据生产的实现逻辑中。

## 多模态与物理世界数据合成

这一部分的价值，是让读者理解合成数据并不是大 LLM 独有的技术。不同模型之间甚至可以跨模态协作，共同生产训练另一个模型所需要的数据。

### 案例 H：InstructPix2Pix——LLM 与 Diffusion 协作生产数据

虽然 InstructPix2Pix 是 2023 年的研究，但是我认为它特别适合放在这里。因为它非常清晰地解释了怎样利用两个不同类型的大模型，生产第三个模型的训练数据。

InstructPix2Pix 使用 GPT-3 生成图像编辑指令和编辑前后的描述，再通过 Stable Diffusion 与 Prompt-to-Prompt 生成对应的图像对，构建超过 45 万条图像编辑训练样本。

arXiv+2

图 10： LLM 与图像生成模型协同生产图像编辑监督数据。

![InstructPix2Pix 数据生成](images/paired-edit.png)

例如，数据生成过程可以得到如下形式的三元组：

[Green grass field tree sky | Premium Photo  - rawpixel](https://images.openai.com/static-rsc-4/YXlMo7tRLu5QHtxCMdIBcRs1R3BY9CUiXbMnCMhlb6bxX9DDaeohm-o92X_6AIRZhLPyzY2fuho9XwdGiM_dVHAkWJRGMWu8_IQhwztoH_xuIhBD35V2UTUPOAD2ZYtwfWfIouOkN4pD_a03giCjnG4yimCqrnot5jespEVNA5w?purpose=inline)

输入图像：夏季草地

[Snow-covered meadow with the sun rising, surrounded by trees, capturing a peaceful winter morning](https://images.openai.com/static-rsc-4/I469LvDrMGOSt-5DqfILkaOb12DT8UjdPVIxHtaExDsmnTNqi9e1VbKe36YZYHPbp8xuM9Kfvi2R6VgAPvvoMKXe3qydspTIbvvln4cp-eoA6DOwMs3yFQLfWjV5ftB7cxPt_5Kq69Tcje0IjV4YLcmurtXoO_mR1-TFBSyfojHxmKBjtolmPuDYLJa5ylhS?purpose=inline)

目标图像：冬季雪地

**编辑指令：** 将场景从夏季转换为冬季，保持主体和构图不变。

以上图片仅用于解释训练数据形式，并不是经过模型生成和一致性验证的真实配对训练样本。

最终训练数据是：

\\[ \mathcal D\_{\mathrm{edit}} =\\{(I\_{\mathrm{src}},c,I\_{\mathrm{target}})\\} \\]

这个案例需要重点讲两个技术问题：

第一，为什么不能分别使用两个 Prompt 独立生成两张图片？因为生成的两张图片可能在构图、主体、位置和细节上完全不同，无法形成有效的编辑监督。

第二，为什么需要 Prompt-to-Prompt、共享生成条件和 CLIP 筛选？因为合成数据必须保证变化来自编辑指令，而不是来自无关的随机生成差异。

这就是多模态合成数据与普通文本蒸馏的核心区别：**除了语义正确，还需要跨模态和跨样本的一致性。**

### 案例 I：Cosmos-Drive-Dreams——用世界模型生成训练世界

在 InstructPix2Pix 的基础上，进一步引入视频、具身智能和世界模型。

NVIDIA Cosmos-Drive-Dreams 使用世界基础模型生成具有场景可控性、多视角和时空一致性的驾驶视频，同时提供配对的 HDMap、LiDAR 等数据。其公开数据集包含 81,802 个视频片段。

NVIDIA+1

图 11：参考 Cosmos-Drive-Dreams 的世界模型合成数据流程，生成内容与条件输入作了统一抽象。

![Cosmos 物理世界合成数据流程](images/cosmos-conditions.png)

这一部分不应该重新介绍世界模型架构，而应该聚焦数据工程中的实际问题：

| 数据类型 | 合成机制            | 主要质量约束        |
| ---- | --------------- | ------------- |
| 图像编辑 | LLM + Diffusion | 主体、构图、语义一致性   |
| 视频生成 | 条件视频模型          | 时序、运动、主体一致性   |
| 语音生成 | 文本与语音模型         | 发音、音色、时间对齐    |
| 音乐生成 | 音乐模型与条件编辑       | 节拍、和声、结构及控制条件 |
| 具身智能 | 仿真器、世界模型、策略模型   | 物理约束、动作与状态对应  |
| 自动驾驶 | 场景生成、传感器仿真      | 多视角几何、传感器一致性  |

图像编辑与世界模型作为深度案例，语音、音乐等方向作为技术扩展即可，不需要全部独立介绍论文。

## 数据飞轮与持续数据生产

到这里，读者已经理解了教师模型、合成数据、Agent、环境和验证器。最后再引出数据飞轮，就不会显得空洞。

### 案例 J：NVIDIA Data Flywheel——用大模型训练小模型替换 Agent 节点

这是一个与大模型系统非常契合的案例。

NVIDIA 的 Data Flywheel Blueprint 针对工具调用场景，从模型交互日志中构建训练与评估数据，利用 SFT-LoRA 训练较小模型，并评估其能否替换原有的较大模型。

公开演示中，Llama-3.2-1B 微调模型达到了原有 Llama-3.3-70B 模型约 98% 的工具调用准确率。这个演示使用合成用户请求模拟生产流量，不能直接等同于所有真实生产环境中的结果。

NVIDIA Technical Blog+1

这个案例特别适合解释：**数据蒸馏不一定是让小模型完整继承大模型的通用能力，也可以只让小模型学习 Agent 系统中的某个特定能力。**

### 蒸馏前：所有节点使用大型模型

采集节点数据 → 蒸馏 → 独立评估 → 替换

### 蒸馏后：按任务能力匹配模型

图 12：以公开案例为依据构建的 Agent 节点级蒸馏示意。三节点拓扑用于教学，不是 NVIDIA 原始演示的完整系统结构。

![Agent 节点蒸馏前后的模型配置](images/node-distillation.png)

这个技术逻辑甚至可以进一步推广到端云协同。

云端大型模型生产某种特定能力的数据，端侧小型模型学习该能力，然后在实际设备运行过程中持续收集失败案例。经过验证的失败案例重新反馈给云端教师模型，再生成针对性的训练数据。

### 数据飞轮真正的实现算法

建议将数据飞轮分解为六个可以独立实现的模块，而不是只画一个循环箭头。

| 系统模块                  | 核心实现           | 输入与输出          |
| --------------------- | -------------- | -------------- |
| Trace Collection      | 日志与轨迹采集        | 用户请求 → 结构化执行记录 |
| Failure Mining        | 失败分类与能力缺口识别    | 执行记录 → 失败任务簇   |
| Task Synthesis        | 目标任务生成与难度演进    | 失败任务簇 → 新训练任务  |
| Teacher Rollout       | 多教师或 Agent 执行  | 新任务 → 候选轨迹     |
| Verification          | 环境验证、模型评价、数据选择 | 候选轨迹 → 有效训练数据  |
| Training & Evaluation | 学生训练、独立评测与发布   | 数据集 → 新模型版本    |

一个简化的数据飞轮算法可以这样写。

```
student = load_student_model()dataset = load_initial_dataset()for round_id in range(max_rounds):    # 1. 从应用日志和独立诊断任务中发现能力缺口    traces = collect_trajectories(student)    failures = analyze_failures(traces)    # 2. 根据失败类型主动设计新任务    tasks = task_generator.generate(        failures=failures,        difficulty=student_capability(student)    )    # 3. 教师模型或 Agent 执行任务    candidates = teacher_agent.rollout(tasks)    # 4. 通过环境与质量验证    verified = verifier.filter(candidates)    # 5. 保存来源、质量和难度信息    new_data = curate_and_version(verified)    dataset = merge(dataset, new_data)    # 6. 训练候选学生模型    candidate = train(student, dataset)
```

这是用于解释系统模块的参考伪代码，并非可直接运行的 NVIDIA 实现。

### 数据飞轮不一定越转越好

这是文章必须补充的技术问题。

如果一个学生模型不断使用自身生成的数据训练，而没有可靠的外部知识、环境反馈和真实数据补充，那么它可能不断放大已有错误，并逐渐丢失低频数据分布中的知识。

不过，也不能直接得出合成数据比例越高，Model Collapse 就越严重的结论。2024—2025 年关于递归生成数据的研究表明，在部分实验条件下，保留原始数据并累积合成数据，比每轮完全替换历史数据更能抑制模型退化。

arXiv+1

### 两种数据飞轮的数据更新机制

图 13：两种数据更新机制的结构性区别，不代表特定实验的性能曲线或数据配比。

![替换与累积两种数据更新机制](images/history-update.png)

因此，数据飞轮必须具备外部校准机制、历史数据保留、独立评估集和模型发布门槛。尤其不能将教师模型自身的评价作为唯一的模型质量判断依据。

**真正的数据飞轮不是生成更多数据的循环，而是产生更多有效学习信号的循环。**

## 系统分析与交互式仿真

前面已经通过真实案例讲明白技术实现，最后应该回归《大模型系统》的核心：**数据生产本身也是一种大规模计算负载。**

合成数据并不是免费数据。它将原本大量的人力标注成本，部分转化为模型推理、工具执行、环境构建、数据验证和存储成本。

建议保留两个核心仿真，不需要增加太多缺乏实际依据的性能曲线。

### 仿真一：多教师协同与数据生产成本

假设使用不同的教师模型生产训练数据，教师 \\(j\\) 的单次生成成本为 \\(c_j\\)，验证通过概率为 \\(p_j\\)，采样次数为 \\(K_j\\)。

在候选独立的简化假设下，一个任务至少获得一条有效答案的概率为：

\\[ P\_{\mathrm{valid}}= 1-\prod\_{j=1}^{M}(1-p_j)^{K_j} \\]

每条有效数据的期望生产成本为：

\\[ C\_{\mathrm{valid}}= \frac{\sum\_{j=1}^{M}K_jc_j} {P\_{\mathrm{valid}}} \\]

这可以用来研究多教师生成机制，而不仅仅是计算单个教师需要生成多少 Token。

#### 多教师数据生产仿真

**教师 A：500B-A40**

验证通过率

40%

采样次数

2

单次生成成本

5 单位

**教师 B：50B Dense**

验证通过率

20%

采样次数

4

单次生成成本

1 单位

任务通过率

**85.3%**

每任务生成成本

**14**

单位有效数据成本

**16.42**

#### 不同采样策略的任务通过率

仅教师 A

仅教师 B

固定 A，增加 B

重置仿真所有模型通过率、成本均为可调假设值，不代表 LLMSys 模型实测结果。该模型暂不考虑候选相关性、验证器误差和样本难度差异。

正式写作时还可以进一步引入真实教师模型在不同领域的成功概率矩阵，分析任务与教师之间的动态路由。

### 仿真二：数据飞轮中的长尾能力退化

上一稿没有数据飞轮对应的仿真，这里可以补上。

假设真实数据存在某种低频能力，其初始数据占比为 \\(p_0\\)。模型每轮生成数据时，对该低频能力的保留系数为 \\(\rho\\)。

如果每轮训练完全依赖上一代模型的合成数据，那么：

\\[ p\_{t+1}=\rho p_t \\]

如果每轮引入比例为 \\(\alpha\\) 的真实数据，那么：

\\[ p\_{t+1}=\alpha p_0+(1-\alpha)\rho p_t \\]

#### 数据飞轮长尾分布仿真

初始长尾数据比例

5%

教师对长尾数据的保留系数

80%

每轮真实数据注入比例

20%

迭代轮数

20

纯合成递归 · 最终长尾占比

**0.058%**

混合真实数据 · 最终长尾占比

**2.778%**

纯合成递归

真实与合成混合

重置仿真这是基于固定长尾保留系数的数学教学模型，用于说明误差传播机制，不是 Model Collapse 论文的复现实验，也不能预测真实大模型的准确率。

这两个仿真分别回答两个系统问题：怎样降低数据生产成本，以及怎样控制持续数据生产过程中可能出现的分布退化。

## REFERENCE 资料与阅读定位

- **原始论文** [Textbooks Are All You Need](<https://arxiv.org/abs/2306.11644>) — 定位合成教材的数据构造、训练语料及对照。2023。合成教材与模型训练。P1。

- **原始论文** [Self-Instruct: Aligning Language Models with Self-Generated Instructions](<https://aclanthology.org/2023.acl-long.754/>) — 用图 2 定位种子指令扩展与过滤。2022–2023。种子指令扩展。P1。

- **技术资料** [Magpie](<https://magpie-align.github.io/?utm_source=chatgpt.com>) — 原文对应：2024–2025；无种子指令生成机制；P0。

- **开源项目** [DeepSeek-R1](<https://github.com/deepseek-ai/DeepSeek-R1?utm_source=chatgpt.com>) — 原文对应：2025；Cold Start、推理采样、蒸馏数据；P0。

- **原始论文** [OpenThoughts](<https://arxiv.org/abs/2506.04178?utm_source=chatgpt.com>) — 原文对应：2025；教师选择、数据配方与规模化消融；P0。

- **官方技术资料** [AgentInstruct](<https://www.microsoft.com/en-us/research/project/orca/?utm_source=chatgpt.com>) — 原文对应：2024；Agent 工作流驱动的数据生产；P0。

- **原始论文** [SWE-smith](<https://arxiv.org/abs/2504.21798?utm_source=chatgpt.com>) — 原文对应：2025；自动构建可执行任务及 Agent 轨迹；P0。

- **官方文档** [NeMo Data Designer / Nemotron SDG](<https://docs.nvidia.com/nemotron/nightly/sdg/index.html?utm_source=chatgpt.com>) — 原文对应：持续更新；合成数据工程实现；P0。

- **官方文档** [NeMo Gym](<https://docs.nvidia.com/nemo/gym/v0.7.0/environment-tutorials/real-world-environment/generating-training-data/?utm_source=chatgpt.com>) — 原文对应：2026 工具链；任务生成、环境验证与训练；P0。

- **原始论文** [Environment-free Synthetic Data Generation](<https://arxiv.org/abs/2607.16900?utm_source=chatgpt.com>) — 原文对应：2026；基于 API 的交互轨迹生成；P1。

- **原始论文** [SKT](<https://arxiv.org/abs/2608.02287?utm_source=chatgpt.com>) — 原文对应：2026；Skill 驱动的数据与轨迹生成；P1。

- **原始论文** [InstructPix2Pix](<https://arxiv.org/abs/2211.09800?utm_source=chatgpt.com>) — 原文对应：2022–2023；跨模态模型协作生产数据；P0。

- **原始论文** [Cosmos-Drive-Dreams](<https://arxiv.org/abs/2506.09042?utm_source=chatgpt.com>) — 原文对应：2025；世界模型与物理场景数据生成；P0。

- **开源项目** [NVIDIA Data Flywheel](<https://github.com/NVIDIA-AI-Blueprints/data-flywheel?utm_source=chatgpt.com>) — 原文对应：2025–2026；节点级蒸馏与数据飞轮工程；P0。

- **原始论文** [Know What You Don't Know](<https://arxiv.org/abs/2610.12593?utm_source=chatgpt.com>) — 原文对应：2026；能力缺口驱动的数据生成闭环；P1。

- **原始论文** [Collapse or Thrive](<https://proceedings.mlr.press/v267/kazdan25a.html?utm_source=chatgpt.com>) — 原文对应：2025；递归合成数据的分布退化研究；P0。

- **原始论文** [Wang 等，Self-Instruct: Aligning Language Models with Self-Generated Instructions（ACL 2023）](<https://aclanthology.org/2023.acl-long.754.pdf#page=2>) — §3 与图 2。查指令生成流程、相似性筛选与任务例子构造，记录种子、教师生成、去重和最后监督样本的来源。

- **原始论文** [Xu 等，Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing（2024）](<https://arxiv.org/html/2406.08464>) — 图 1 和随后生成指令、生成回复两个步骤。查 chat template 前缀及生成 instruction/response 的两步过程，区分生成配置与后续质量筛选。

- **原始论文** [Shumailov 等，AI Models Collapse When Trained on Recursively Generated Data（作者公开稿，正式版 Nature 2024）](<https://arxiv.org/pdf/2305.17493>) — 模型退化的定义及递归生成数据的实验，所链为作者公开稿。比较递归重采样时尾部覆盖、误差累积及实验设定；作为数据回流监控的失效案例。

- **原文图源** [Green grass field tree sky | Premium Photo - rawpixel](<https://images.openai.com/static-rsc-4/YXlMo7tRLu5QHtxCMdIBcRs1R3BY9CUiXbMnCMhlb6bxX9DDaeohm-o92X_6AIRZhLPyzY2fuho9XwdGiM_dVHAkWJRGMWu8_IQhwztoH_xuIhBD35V2UTUPOAD2ZYtwfWfIouOkN4pD_a03giCjnG4yimCqrnot5jespEVNA5w?purpose=inline>) — 原文「案例 H：InstructPix2Pix——LLM 与 Diffusion 协作生产数据」中的图源或展示入口。

- **原文图源** [Snow-covered meadow with the sun rising, surrounded by trees, capturing a peaceful winter morning](<https://images.openai.com/static-rsc-4/I469LvDrMGOSt-5DqfILkaOb12DT8UjdPVIxHtaExDsmnTNqi9e1VbKe36YZYHPbp8xuM9Kfvi2R6VgAPvvoMKXe3qydspTIbvvln4cp-eoA6DOwMs3yFQLfWjV5ftB7cxPt_5Kq69Tcje0IjV4YLcmurtXoO_mR1-TFBSyfojHxmKBjtolmPuDYLJa5ylhS?purpose=inline>) — 原文「案例 H：InstructPix2Pix——LLM 与 Diffusion 协作生产数据」中的图源或展示入口。

- **编写说明** [选材与写作说明](#目录大纲) — 这次不建议按照几十篇论文罗列资料，而是按照五个正文小节建立参考依据。

- **核对说明** [资料核对与适用边界](#目录大纲) — P0 用于建立正文的核心技术原理与案例，P1 用于补充技术演进和研究趋势。2026 年较新的预印本仍需要在正式撰写 reference.md 时进行全文核验。

## 正文采用的第三方原图

下表对应正文的本地图片。论文图截取自所列版本的 PDF，只裁去页边和正文，保留原图内的标签、图例与分图编号。NVIDIA 架构图采用仓库发布的 PNG。图像编辑案例使用论文中同一对描述的受控对照；上文的夏季草地与冬季雪地照片来自两个不同场景，仅作任务构思参考。

| 正文图稿 | 原作者、版本与位置 | 来源许可 |
|---|---|---|
| [self-instruct-fig2.png](images/self-instruct-fig2.png) | [Wang 等，ACL 2023，图 2](https://aclanthology.org/2023.acl-long.754.pdf#page=2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [magpie-fig1.png](images/magpie-fig1.png) | [Xu 等，Magpie，图 1](https://arxiv.org/pdf/2406.08464v2#page=2) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [openthoughts-fig4.png](images/openthoughts-fig4.png) | [Guha 等，OpenThoughts，v2 图 4](https://arxiv.org/pdf/2506.04178v2#page=11) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [agentinstruct-fig3.png](images/agentinstruct-fig3.png) | [Mitra 等，AgentInstruct，图 3](https://arxiv.org/pdf/2407.03502v1#page=4) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [swe-smith-fig2.png](images/swe-smith-fig2.png) | [Yang 等，SWE-smith，图 2](https://arxiv.org/pdf/2504.21798v2#page=2) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [instructpix2pix-fig3.png](images/instructpix2pix-fig3.png) | [Brooks 等，InstructPix2Pix，图 3](https://arxiv.org/pdf/2211.09800v2#page=4) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [cosmos-drive-fig5.png](images/cosmos-drive-fig5.png) | [Ren 等，Cosmos-Drive-Dreams，图 5](https://arxiv.org/pdf/2506.09042v3#page=5) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [cosmos-drive-fig13.png](images/cosmos-drive-fig13.png) | [Ren 等，Cosmos-Drive-Dreams，图 13](https://arxiv.org/pdf/2506.09042v3#page=12) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [nvidia-flywheel-architecture.png](images/nvidia-flywheel-architecture.png) | [NVIDIA，Data Flywheel Blueprint 官方架构图](https://github.com/NVIDIA-AI-Blueprints/data-flywheel/blob/main/docs/01-architecture.md) | 官方仓库原始 PNG；[项目许可与第三方声明](https://github.com/NVIDIA-AI-Blueprints/data-flywheel#license) |
| [collapse-or-thrive-fig3.png](images/collapse-or-thrive-fig3.png) | [Kazdan 等，ICML 2025，图 3](https://proceedings.mlr.press/v267/kazdan25a.html) | [PMLR 出版许可](https://proceedings.mlr.press/faq.html) |


### 第二轮增补的数据与复算位置

| 材料 | 核查位置与用途 |
|---|---|
| Phi-1 | [技术报告 §2.2，第 6 页](https://arxiv.org/pdf/2306.11644#page=6) 的奇异矩阵教材样本，正文用中文转述 |
| DeepSeek-R1 | [官方报告 v2，表 5 与清单 5–7](https://arxiv.org/html/2501.12948v2)，正文取数学 SFT 清单中的 Question 与 Response，以向量和及整数因子独立验算 $n=12$。 |
| OpenR1 | [OpenR1-Math-220k，default/train/0](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/viewer/default/train?row=0)，Apache 2.0。用 UUID 核对两条回答、验证标记与公开 messages，导出脚本可重放 |
| OpenThoughts | [v2 §4.4–4.6，表 6–8](https://arxiv.org/pdf/2506.04178v2#page=8)；训练集行 [42](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/viewer/default/train?row=42) 与 [335](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/viewer/default/train?row=335) 共享题面，本章回放两份代码与九个公开输入。代码测试筛选的表 18 沿用 v1 编号 |
| AgentInstruct / SWE-smith | [微软 code_ 行 0](https://huggingface.co/datasets/microsoft/orca-agentinstruct-1M-v1/viewer/default/code_?row=0) 与 [SWE-smith tool 行 0](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/viewer/default/tool?row=0)。后者为表单数据类型修复，正文摘述真实工具回执 |
| NeMo Gym | [Workplace Assistant 的固定源码快照](https://github.com/NVIDIA-NeMo/Gym/tree/af13b4390c717b296b66723fcd8bd22097eaf48f/resources_servers/workplace_assistant)，核对 data/example.jsonl、data/example_rollouts.jsonl、configs/workplace_assistant.yaml 和 app.py 的 verify 方法；代码与示例数据 Apache 2.0 |
| InstructPix2Pix | [Brooks 等，图 2(c)](https://arxiv.org/pdf/2211.09800v2#page=3)，CC BY 4.0。原训练对及英文指令截自作者论文，嵌入 paired-edit.drawio 并随图一次导出 |
| 本节实验 | configs/synthesis.json、scripts/run_synthesis.py 与 experiments/ 保存规则教师、有限假设类学生与独立枚举验证结果；脚本化轨迹、解析算量和论文结果分别计量 |
