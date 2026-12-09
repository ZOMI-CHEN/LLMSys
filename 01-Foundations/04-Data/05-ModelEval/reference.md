<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.5 模型评测

## 目录大纲

**大纲范围**　从图灵测试到模型能力评测；模型任务分类、应用场景与评测标准；全生命周期持续评测：Proxy Evaluation、Checkpoint Evaluation、Capability Tracking、Regression Evaluation、Release Gate；评测基础设施、模型与评测数据版本管理、分层评测与资源调度；评测机制：规则验证、Human Evaluation、LLM-as-Judge、环境验证；特殊能力评测：Reasoning、Pass@k、Pass^k、Needle-in-a-Haystack、长上下文、Agent、长任务、多模态与物理世界；前沿能力边界：抽象泛化、原创研究、长任务可靠性、持续记忆与能力下限；评测信噪比、动态评测、数据污染及评测驱动的模型迭代。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 为案例，建立覆盖预训练、Mid-training、后训练、Reasoning RL、Agentic RL 与发布阶段的持续评测体系，记录不同 Checkpoint 的能力变化、评测成本和训练边际收益，进行模型版本选择、能力回归分析及数据迭代。

### 从图灵测试到能力评测

用评测饱和的案例说明为什么评测体系需要迭代。

评测饱和与智能评价的演进。

### 大模型任务与评测标准

通过任务、能力与应用三层映射选择评测，而不是仅按 Benchmark 名称整理。

能力分类、Benchmark 与应用验收。

### 全生命周期评测体系

用 Checkpoint、代理评测和版本回归说明评测怎样介入训练及发布决策。

训练决策、Checkpoint、多版本与评测基础设施。

### 特殊能力评测方法

分别说明推理、长上下文和 Agent 多轮任务的评测信号。

推理、长上下文、Agent、多模态与物理世界。

### 前沿能力与评测边界

对照抽象泛化、原创研究及长任务可靠性的现有评测边界。

当前难以充分解决的智能问题。

### 评测可信度与数据闭环

区分评测信噪比、数据污染和真实能力收益，并将失败样本反馈给数据迭代。

评测有效性及模型持续迭代。

## 章节定位与写作思路

传统 CV 时代，分类、检测、分割等任务通常具有相对明确的优化目标，Accuracy、mAP、IoU 等指标可以较直接地衡量特定任务的模型能力。但是大模型的训练目标与最终能力之间存在更加复杂的关系。

例如：
- 预训练 Loss 持续下降，数学推理能力是否还在提升？
- 增加代码数据配比之后，编程能力提升了，通用知识能力是否下降？
- Reasoning RL 之后，模型究竟是变得更聪明，还是仅仅生成了更多 Token？
- Agent 训练之后，工具调用成功率提高了，长任务的实际完成率是否也提高了？
- 新版本模型在十几个公开 Benchmark 上全面领先，但真实用户体验为什么变差了？
这些问题无法仅通过 Training Loss 回答。

不过需要修正一个细节：训练 Loss 并不是必须一直下降，也不应该仅凭评测分数决定停止训练。 尤其在动态数据配比、不同训练阶段切换和强化学习过程中，Loss 不一定具有跨阶段可比性。实际训练决策需要联合考虑验证集 Loss、能力评测、训练稳定性、边际收益和剩余计算预算。

因此，本节应该建立一个更重要的认知：

Loss 衡量模型对当前学习目标的拟合程度，Evaluation 衡量模型在目标任务上的实际表现，而持续评测体系为模型研发提供决策依据。

## 开篇：从图灵测试到大模型能力边界

我赞成用图灵测试作为文章的开篇，而且它能够自然地引出整个评测体系的演进。

1950 年，Alan Turing 提出了模仿游戏（Imitation Game），试图通过人类能否区分机器与真人的对话，来判断机器是否表现出类似人类的智能。

到了 2026 年，发表于 PNAS 的研究《Large language models pass a standard three-party Turing test》表明，在特定实验条件和角色提示下，GPT-4.5、Llama-3.1-405B 等模型已经能够通过标准的三方图灵测试。

doi.org+1

但通过图灵测试并不等于实现通用人工智能，更不意味着模型在所有能力上超越了人类。恰恰相反，图灵测试的通过说明，单纯通过对话判断机器智能，已经不足以区分先进模型的能力。
图 1：人工智能评测目标的演进，重点从行为模仿逐渐转向能力测量、环境适应和持续研发决策。

![人工智能评测目标的演进](images/ScreenShot_2026-12-06_135505_536@2x.png)

这里不需要详细讲 NLP 评测历史，而是通过图灵测试引出三个矛盾：

评测饱和问题。 当模型在某个 Benchmark 上接近满分时，这个 Benchmark 就很难继续区分更强模型的能力。

评测复杂性问题。 当模型从回答问题发展到生成视频、操作计算机、执行长任务时，单一的准确率已经无法衡量模型能力。

研发决策问题。 当模型训练进入持续迭代阶段，需要回答的不仅是模型有多强，更重要的是下一轮训练应该提升什么能力、使用什么数据、是否值得继续消耗算力。

这三个问题就是全文的展开主线。

与上一稿相比，最大的变化是将全生命周期评测体系提升为全篇最重要的内容，而不是将评测框架、评分机制与数据集作为几个平行的知识点介绍。

## 大模型任务与评测标准

这一部分先解决你的第一个问题：大模型到底有哪些任务，不同应用场景需要什么样的评测标准？

我建议建立三级映射关系，而不是直接按照 Benchmark 名称组织。
图 2：模型形态、能力任务与评测标准的映射关系。

![模型形态、任务与评测标准的映射](images/ScreenShot_2026-12-06_135531_691@2x.png)

### 建立大模型能力评测矩阵

这一张表应该成为正文的基础表格。读者在阅读完后，至少能够知道当前大模型的主要能力有哪些，以及每一种能力应该如何测量。

| 能力维度 | 具体评测任务 | 代表性 Benchmark | 核心指标 |
| --- | --- | --- | --- |
| 基础语言 | 文本补全、语言理解 | Validation Corpus、LAMBADA | Loss、PPL |
| 通用知识 | 多学科知识问答 | MMLU、MMLU-Pro | Accuracy |
| 专家知识 | 高难度跨学科问题 | GPQA、HLE | Accuracy、Calibration |
| 数学推理 | 数学竞赛、复杂证明 | AIME、FrontierMath | Pass@k |
| 代码生成 | 算法编程、函数生成 | HumanEval、LiveCodeBench | Test Pass Rate |
| 软件工程 | 代码库理解与缺陷修复 | SWE-bench Pro | Resolved Rate |
| 指令遵循 | 格式约束、复杂指令 | IFEval、IFBench | Constraint Pass Rate |
| 事实可靠性 | 事实问答、拒绝未知问题 | SimpleQA | Correctness、Abstention |
| 长上下文 | 检索、聚合、长文推理 | NIAH、RULER、LongBench v2 | Accuracy vs. Length |
| 视觉理解 | 图文问答、空间关系 | MMMU、MMMU-Pro | Accuracy |
| 视频理解 | 时序、事件与因果关系 | Video-MME、Video-MMMU | Temporal QA |
| 音频理解 | 语音、声音事件、音乐理解 | AudioBench、MMAU | WER、Accuracy |
| 图像生成 | 文生图、属性与空间关系 | GenEval、DPG-Bench | FID、Alignment |
| 视频生成 | 运动、时序和主体一致性 | VBench、VBench++ | 多维生成质量 |
| 工具调用 | 工具选择、参数构造 | BFCL | Function Call Accuracy |
| 业务 Agent | 用户交互、业务操作 | τ²-bench | Task Success、Pass^k |
| Computer Use | 浏览器与桌面操作 | WebArena、OSWorld | Task Success |
| 长任务执行 | 多步骤自主工作 | METR、Terminal-Bench | Success vs. Horizon |
| 专业交付 | 文档、表格、研究报告 | GDPval | Expert Preference |
| 抽象泛化 | 未知规则与新环境探索 | ARC-AGI 系列 | Generalization、Efficiency |
| 具身智能 | 操作、导航、连续控制 | LIBERO、CALVIN | Success、Safety |
| 世界模型 | 动态预测、动作与环境演化 | WorldScore、专项环境测试 | Consistency、Prediction Error |
| 安全可靠性 | 对抗攻击、权限与安全约束 | HarmBench、AgentDojo | Attack Success Rate |

这张表不需要每个 Benchmark 都展开成一节。正文选择最有代表性的案例介绍数据构造、任务样例和评分逻辑即可。

### 同一种能力为什么会出现越来越难的 Benchmark？

![知识、代码与抽象泛化 Benchmark 的演进](images/ScreenShot_2026-12-06_135554_547@2x.png)

建议选择三条典型的技术演进路线来分析。
知识与推理能力
MMLU

MMLU-Pro

GPQA

HLE

从广泛知识覆盖走向更高难度、专家级问题。
代码与软件工程能力
HumanEval

LiveCodeBench

SWE-bench

SWE-bench Pro

从生成独立函数走向动态题目、真实代码库和复杂软件工程任务。
抽象泛化能力
ARC-AGI-1

ARC-AGI-2

ARC-AGI-3

从静态抽象规则推理走向更复杂的组合泛化和交互式环境探索。
这些是评测需求的演进关系，而不是严格的版本继承关系。

其背后有几个共同的技术驱动力：评测饱和、训练数据污染、任务复杂度提升、真实应用需求变化。

2026 年正式发表于 Nature 的 Humanity's Last Exam，就是为了应对传统知识类评测逐渐失去区分度而设计的专家级多模态学术评测。

Nature

### 不同应用需要不同的验收标准

公开 Benchmark 解决的是行业通用能力比较，但企业真正训练或部署大模型，还必须建立自己的领域评测集。

例如：

| 应用场景 | 通用评测 | 专项评测 | 不能接受的失败 |
| --- | --- | --- | --- |
| 编程助手 | LiveCodeBench | 企业真实代码库 | 引入安全漏洞 |
| 金融研究 Agent | GPQA、推理评测 | 财报分析、数据溯源 | 虚构财务数据 |
| 智能视频剪辑 | Video-MME | 镜头选择、叙事连贯、审美偏好 | 画面与指令不匹配 |
| 企业客服 | 指令遵循、τ²-bench | 真实业务流程及政策 | 错误退款、越权 |
| 机器人 | LIBERO | 实际工作环境任务 | 碰撞、失控 |

因此，评测体系至少需要同时覆盖通用能力、目标业务能力和不可接受的失败类型，不能仅用一个加权平均分描述模型。

## 全生命周期评测体系建设

这是我建议重点重写的部分，也是整个 5.5 最有技术价值的部分。

我找到一个与这个思路非常契合的真实工程案例：Allen AI 在 2026 年推出的 olmo-eval。

它不再将评测框架仅仅定位为最终模型的评分工具，而是专门面向模型研发过程中的反复实验、Checkpoint 对比、数据调整与能力回归分析。其设计目标包括在不同 Checkpoint 上重复执行可复现的评测，并深入到单个问题，分析模型究竟在哪些地方进步或者退化。

Ai2

这应该成为本节最重要的工程参考之一。

### 大模型训练全过程中的评测节点

一款大模型从立项到发布，往往会经历大量实验模型、中间 Checkpoint、不同训练阶段和候选发布版本。每一种模型版本对应的评测目的并不相同。
图 4：评测伴随模型研发的整个生命周期，并在每个阶段提供不同的研发决策信号。

![模型训练全生命周期的评测节点](images/ScreenShot_2026-12-06_135611_226@2x.png)

| 训练阶段 | 主要评测内容 | 评测驱动的决策 |
| --- | --- | --- |
| 小规模实验 | 数据质量、架构、训练效率 | 是否扩大训练规模 |
| 预训练 | 分领域 Loss、基础知识与能力 | 是否调整数据配比 |
| Mid-training | 数学、代码、长上下文 | 是否结束专项能力增强 |
| SFT | 指令遵循、多轮对话 | 选择训练数据和 Checkpoint |
| 蒸馏 | 学生与教师的能力差距 | 调整蒸馏数据及难度 |
| Reasoning RL | 正确率、探索、输出长度 | 是否继续 RL、调整奖励 |
| Agentic RL | 任务成功率、轨迹成本 | 调整环境、工具和训练任务 |
| 模型发布 | 完整能力回归、安全与性能 | 选择正式发布版本 |
| 线上部署 | 真实任务失败与用户反馈 | 确定下一轮模型迭代目标 |

这里建议结合 Olmo 3 Model Flow 展开。Olmo 3 公开了预训练、Mid-training、长上下文扩展及不同后训练路线的阶段性 Checkpoint，并构建了专门用于 Base Model 开发的 OlmoBaseEval。这使得读者可以通过真实的开源模型研发过程理解持续评测，而不是仅仅阅读概念性的流程图。

Ai2

### Loss 一直下降，什么时候应该停止训练？

这是本节非常值得深入讨论的技术问题。

首先，预训练优化的目标通常是：
\[
\mathcal L_{\mathrm{train}}(\theta)
=-\mathbb E_{x\sim D_{\mathrm{train}}}
\log p_\theta(x_t\mid x_{<t})
\]

但是模型研发关心的是：
\[
\mathbf S(\theta)=
[S_{\mathrm{math}},S_{\mathrm{code}},
S_{\mathrm{knowledge}},S_{\mathrm{agent}},\ldots]
\]

训练 Loss 是一个标量，而模型能力是一组高维指标。两者存在关联，但不能简单地建立一一对应关系。

特别是到了训练后期，一些能力可能持续增长，一些能力进入平台期，还有一些能力可能由于数据分布变化而出现退化。

建议利用一个可调仿真来解释这种现象。
训练 Loss 与多维能力演进仿真

![训练 Loss 与多项能力指标随 Checkpoint 变化的教学仿真](images/ScreenShot_2026-12-06_135628_182@2x.png)
教学用假设函数，模拟数据配比变化对不同能力的影响。数学专项数据配比
30%

当前 Checkpoint
CKPT-8

训练 Loss1.927

数学能力80.5

代码能力73.3

通用能力81.8

数学

代码

通用能力

将专项数据配比调高至 60%—80%，可以观察假设条件下 Loss 继续下降、专项能力提升但通用能力退化的现象。这并非真实训练规律的拟合。
真实研究也已经开始关注 Loss 与下游能力之间的映射关系，例如：
- Language Models Scale Reliably with Over-training and on Downstream Tasks：研究 Perplexity 与下游任务性能之间的关系。
- LLMs on the Line: Data Determines Loss-to-Loss Scaling Laws：研究训练数据分布对不同任务 Loss 关系的影响。
- Predicting Task Performance with Context-aware Scaling Laws：尝试将 Scaling Law 扩展到长上下文模型的下游任务性能预测。
这些研究可以支撑本节讨论：能否在训练早期预测后续能力增长，以及什么时候应该继续训练、改变训练数据或者切换训练阶段。

arXiv+2

建立训练边际收益指标
假设第 \(t\) 个 Checkpoint 与前一个 Checkpoint 之间新增计算量为 \(\Delta C_t\)，第 \(j\) 项能力的训练边际收益可以定义为：
\[
G_j(t)=
\frac{S_j(t)-S_j(t-1)}
{\Delta C_t}
\]

当某一能力的边际收益持续降低时，需要判断是模型学习饱和、评测饱和、数据不足，还是评测噪声过大。

| 观察现象 | 可能原因 | 下一步决策 |
| --- | --- | --- |
| Loss 下降，能力提升 | 训练仍然有效 | 继续训练 |
| Loss 下降，能力不变 | 数据收益降低或评测饱和 | 更换评测、检查数据 |
| Loss 下降，专项能力提升 | 专项学习有效 | 检查其他能力回归 |
| Loss 下降，通用能力退化 | 数据失衡、能力遗忘 | 调整数据配比 |
| RL Reward 上升，独立评测下降 | Reward Hacking | 修复奖励机制 |
| 能力不变，推理成本下降 | 计算效率改善 | 仍可能值得保留版本 |
| 能力增益低于测量误差 | 评测信号不足 | 增加样本或重复评测 |

这才是评测作为训练决策系统的实际意义。

### 分层评测：解决评测体系越来越庞大的问题

如果一个大模型包含数百个 Benchmark、几十万个评测任务，每一个 Checkpoint 都执行完整评测，评测本身可能成为巨大的计算负担。

特别是 Agent 评测，不仅需要模型推理，还需要启动环境、运行工具、执行代码、调用 Judge，甚至需要重复多次执行同一个任务。

因此建议引入分层评测体系。
图 6：建议采用的四级分层评测架构，并非行业统一标准。

![四级模型评测体系](images/ScreenShot_2026-12-06_135640_019@2x.png)

| 层级 | 评测内容 | 建议触发条件 |
| --- | --- | --- |
| L1 高频评测 | 分领域验证 Loss、小型能力探针 | 每隔一定训练 Step |
| L2 Checkpoint 评测 | 核心能力 Benchmark | 每个关键 Checkpoint |
| L3 阶段评测 | 完整通用能力、专项能力、Agent | 训练阶段切换或重要实验 |
| L4 发布评测 | 私有测试集、人工、安全、真实业务 | 发布候选版本 |

建议对这一体系进一步进行工程化实现，而不是止步于提出四个层级。

### 评测系统如何建设？

这里建议真正画出模型研发团队的 Evaluation Infrastructure。
图 7：持续模型评测基础设施参考架构。

![持续评测基础设施参考架构](images/ScreenShot_2026-12-06_135650_270@2x.png)

重点展开七个工程组件：

| 组件 | 具体技术实现 |
| --- | --- |
| Model Registry | 模型权重版本、Checkpoint、训练数据和配置追踪 |
| Benchmark Registry | 评测数据集、Prompt、Scorer、环境版本管理 |
| Eval Scheduler | Checkpoint 触发、任务优先级、GPU 资源分配 |
| Inference Pool | 动态 Batch、模型复用、分布式评测推理 |
| Environment Pool | 容器隔离、状态重置、并行 Agent Rollout |
| Result Store | 样本级结果、工具轨迹、成本、失败原因 |
| Regression Engine | 版本差异分析、能力回归检测、发布门槛 |

一个可复现的评测任务配置，建议采用类似下面的数据结构：
evaluation_run:
  model: LLMSys-50B-Dense
  checkpoint: step-180000
  suite: core-eval-v3

  task:
    benchmark: gpqa-diamond
    dataset_revision: frozen-v1
    prompt_template: base-eval-v2
    scorer_revision: exact-match-v2

  inference:
    temperature: 0.6
    max_new_tokens: 8192
    num_samples: 8

  resource:
    priority: checkpoint-eval
    timeout_seconds: 1800

  baseline:
    checkpoint: step-170000

  output:
    save_per_sample: true
    save_token_usage: true
    save_failure_reason: true

这是教学示例，并非某个开源框架的原生配置格式。

这里可以选取 olmo-eval、Inspect AI、LM Evaluation Harness 和 OpenCompass，分析它们在整个系统中承担的不同职责。

不建议展开过多 Kubernetes、Slurm 或分布式推理调度实现，因为这些内容应该由后续基础设施章节承担。

### 多版本模型的能力回归管理

这是原有 main 和 reference 都严重缺失的部分。

实际模型开发不一定是一个版本线性地替代前一个版本，而是存在多个训练分支。
图 8：模型训练分支与版本选择。

![统一评测协议下的模型分支与选择](images/ScreenShot_2026-12-06_135702_779@2x.png)

建议展示一个真正类似模型研发内部 Dashboard 的表格。
Checkpoint 能力回归矩阵

![相对于 Baseline 的 Checkpoint 能力分数变化矩阵](images/ScreenShot_2026-12-06_135713_785@2x.png)

| 教学构造数据，非真实模型评测成绩。评测任务 | Baseline | SFT-A | SFT-B | RL-C |
| --- | --- | --- | --- | --- |
| 通用知识 | 78 | '+2 | '-3 | '+1 |
| 数学推理 | 62 | '+1 | '+3 | '+15 |
| 代码生成 | 65 | '+3 | '+12 | '+9 |
| 指令遵循 | 80 | '+8 | '+1 | '-2 |
| 长上下文 | 72 | '+1 | '-4 | '+2 |
| Agent 任务 | 45 | '+4 | '+8 | '+10 |
| 安全合规 | 96 | '+1 | '-1 | '-3 |

候选模型列展示相对于 Baseline 的绝对分数变化。
例如 RL-C 的数学能力提升了 15 分，Agent 能力提升了 10 分，但指令遵循和安全合规能力出现退化。

那么 RL-C 能不能发布？

答案不应该由所有评测分数的简单平均值决定，而应该依据业务目标、能力权重及关键能力门槛。
\[
\theta^*=\arg\max_{\theta\in\Theta}
\sum_j w_jS_j(\theta)
\]

约束条件：
\[
S_{\mathrm{safety}}(\theta)\geq \tau_s
\]

\[
S_{\mathrm{reliability}}(\theta)\geq \tau_r
\]

\[
C_{\mathrm{inference}}(\theta)\leq C_{\max}
\]

这实际上是一个多目标、带约束的模型版本选择问题。

### 评测体系本身也需要被评测

这是我这次检索发现的一个非常重要的技术方向，建议一定加入正文。

Allen AI 的研究 Signal and Noise: Reducing Uncertainty in Language Model Evaluation，利用 465 个开放权重模型、约 90 万条评测结果，分析 Benchmark 区分模型能力的有效信号以及训练 Checkpoint 之间的随机波动。

Ai2

假如评测结果在相邻 Checkpoint 之间自然波动 2%，那么模型提升 0.5% 很可能不足以支撑训练决策。

进一步可以定义一个教学用的评测信噪比：
\[
\mathrm{SNR}_j=
\frac{|\Delta S_j|}
{\sigma_{\mathrm{eval},j}+\epsilon}
\]

这里的 \(\sigma_{\mathrm{eval},j}\) 应根据具体实验，通过重复采样、Checkpoint 波动或配对统计等方法估计。

另外一项值得介绍的研究是 Fluid Language Model Benchmarking。它利用项目反应理论（Item Response Theory，IRT），根据题目难度与模型能力选择更有信息量的评测任务，而不是让所有能力水平的模型反复执行完全相同的题目。

Ai2

典型的二参数 IRT 模型为：
\[
P(Y_i=1\mid\theta)
=\sigma(a_i(\theta-b_i))
\]

其中：
- \(\theta\)：待估计的模型潜在能力。
- \(b_i\)：第 \(i\) 道题的难度。
- \(a_i\)：题目区分不同能力水平的能力。
自适应评测与题目难度
模型潜在能力 θ
0.0

简单题

正确概率95.3%

中等题

正确概率50.0%

困难题

正确概率4.7%

当前模型能力下，三类题目中，中等题通常能够提供更多能力区分信息。
基于固定区分度的二参数 IRT 教学仿真。实际评测需从模型响应数据中估计题目参数，并验证潜在能力模型的适用性。

![IRT 自适应评测仿真截图](images/ScreenShot_2026-12-06_135728_202@2x.png)

这个技术非常适合解释为什么未来评测体系不能只依靠不断增加题目数量，还应该提升评测的测量效率。

## 特殊能力评测方法

这一部分不再按照模型种类罗列 Benchmark，而是选择几个传统评测方式无法解决的特殊能力，深入讲解其数据构造、评测原理与实际实现。

### Reasoning Model：推理能力与计算预算

保留上一稿的 Pass@k、Pass^k、Best-of-N、Majority Voting 和推理预算评测。

不过这一稿应该进一步强调四种不同的能力。

| 评测方式 | 实际测量的能力 |
| --- | --- |
| Pass@1 | 单次回答的平均正确率 |
| Pass@k | 多次采样中产生正确答案的潜力 |
| Best-of-N | 结合评分器选择答案后的实际能力 |
| Pass^k | 多次运行均成功的可靠性 |

例如一个模型生成了 16 个答案，其中有 5 个正确，并不代表它能够在实际使用中找到正确答案。

Pass@k 测到的是模型的候选解生成能力，而 Best-of-N 还需要考虑 Verifier 的辨别能力。

因此对 Reasoning Model 应建立三个相互关联的指标：
\[
\text{能力}=
f(\text{生成能力},\text{验证能力},\text{计算预算})
\]

建议保留上一稿的 Pass@k 数学仿真，再新增 Token Budget 与正确率联合评测实验。

### 长上下文：从大海捞针到真正的长程理解

![从单针检索到长程推理的四类任务](images/ScreenShot_2026-12-06_135742_107@2x.png)

这一部分非常适合展开技术原理，因为它本身就是一个特殊能力评测方法的典型代表。

建议分成四个递进层次。
Single Needle

在大量无关文本中插入一个特定事实，检验模型能否准确检索。

Multi-needle Retrieval

插入多个事实，检验模型能否完整找回所有相关信息。

Multi-hop Aggregation

信息分布在不同位置，需要建立关联并完成跨段落推理。

Long-context Reasoning

阅读真实文档、代码库、会议记录，完成综合分析与决策任务。

具体写作时，应该展示 Needle-in-a-Haystack 的数据生成方式：
\[
X=
H_{0:d}\oplus N\oplus H_{d:L}
\]

其中 \(H\) 为背景文本，\(N\) 为插入的关键信息，\(L\) 为背景长度，\(d\) 为插入位置。

通过扫描上下文长度和插入位置，得到长上下文评测矩阵。
Needle-in-a-Haystack 测试样本构造

![长上下文测试样本构造仿真截图](images/ScreenShot_2026-12-06_135752_962@2x.png)

上下文长度
32K128K256K1M

信息插入深度
50%

关键信息数量
单针三针五针

中心信息插入位置（近似）
65,536 Token

这是评测数据构造示意，不会虚构模型的正确率。实际实验需要对每个长度和位置组合执行模型推理。
然后继续分析为什么简单 NIAH 测试越来越不够用。

| 方法 | 解决的评测问题 |
| --- | --- |
| NIAH | 单个事实检索 |
| RULER | 多信息检索、变量追踪与聚合 |
| MRCR | 长上下文中相似内容的精确定位 |
| LongBench v2 | 真实长文理解与复杂推理 |

LongBench v2 特别强调真实长上下文场景中的深度理解和推理，而不是仅仅检验某个信息是否能够被检索出来。

arXiv

这一部分还可以与 5.4 多模态数据衔接，将大海捞针扩展到视频中的事件、音频中的关键片段，以及多模态交错文档中的跨模态证据。

### Agent：从单步工具调用到完整工作交付

建议不要把 Agent 评测统一称为 Task Success，而是按照 Agent 能力的发展分层。
图 11：建议使用的 Agent 评测能力分层，属于教学分类，不是正式行业等级。

![Agent 评测能力分层](images/ScreenShot_2026-12-06_135805_779@2x.png)

2026 年 9 月 NVIDIA 发布的技术文章 How to Evaluate AI Agents: From Tool Calls to Task Completion 也在讨论这一评测演进：从单个函数调用正确性，逐步扩展到整个任务的执行结果。

NVIDIA Technical Blog

这里建议选择三个实际案例。
案例 A：SWE-bench
完整讲清楚 GitHub Issue、Repository Snapshot、Agent Sandbox、Patch、FAIL_TO_PASS、PASS_TO_PASS 和最终成功判定。

它代表的是可执行验证的 Agent 任务。
案例 B：τ²-bench
讲清楚用户模拟器、Agent、工具、共享环境、初始数据库状态、最终数据库状态与业务规则。

它代表的是动态交互和共享环境状态评测。
案例 C：METR 与 GDPval
讲清楚任务难度、专家完成时间、任务成功概率、真实工作交付物、专家评分标准。

它代表的是复杂长任务与开放式工作质量评测。

尤其应该保留 METR 的 Time Horizon 曲线和数学原理，但需要明确其统计含义。

METR 在 2026 年 9 月更新的说明中强调，即使一个模型具有 8 小时的任务时间跨度，也不代表它能够完成所有人类专业人员需要 8 小时完成的工作。

METR

对于 Agent 的研发，还要把模型和 Agent Scaffold 分离。

| 实验 | 固定变量 | 改变变量 |
| --- | --- | --- |
| 模型能力对比 | Agent 框架、工具、预算 | 基础模型 |
| 规划能力对比 | 模型、工具、环境 | Planner |
| Memory 评测 | 模型、任务、工具 | 记忆策略 |
| 多 Agent 评测 | 任务、总计算预算 | Agent 数量与协同策略 |
| 端到端系统评测 | 目标任务、验收标准 | 完整 Agent 系统 |

否则很容易将 Agent 框架带来的提升错误归因于基础模型能力。

### 多模态、Diffusion 与物理世界评测

这里保留上一稿中关于多模态理解和生成的内容，但建议重点放在三个传统准确率无法解决的问题。

组合生成能力
图像是否正确呈现数量、空间关系与属性组合，而不仅仅是画质好看。

时序一致性
视频中的主体、动作、场景是否在时间维度上保持合理。

世界状态一致性
视角改变后，物体和空间关系是否保持一致，状态预测是否合理。

物理任务泛化
机器人面对新的物体、位置、光照与环境扰动时能否完成任务。

这部分建议以真实生成样本对照为主，保留 FID、CLIPScore、VBench、WorldScore、LIBERO 等指标及 Benchmark，指标推导以解释评测结果所需为限。

因为本节的重点是建立评测体系，而不是重新写一篇生成模型评测综述。

## 当前大模型难以跨越的能力边界

我认为这是你这次提出的四个问题中，非常有价值的一个。

很多评测文章会告诉读者有哪些 Benchmark，却没有解释为什么这些 Benchmark 值得设计，以及它们试图测量哪些尚未充分解决的智能问题。

建议以截至 2026 年 12 月仍然值得研究的六个能力方向组织。

### 抽象推理与陌生环境适应

11

代表性评测：ARC-AGI-2、ARC-AGI-3。

传统知识问答可能受益于模型记忆的大量知识，但是在一个没有见过规则的新环境中，模型需要通过少量观察和交互发现规律。

ARC-AGI-3 在 2026 年进一步将抽象推理评测扩展到交互式环境，要求 Agent 自主探索、发现目标、理解环境动力学并建立行动策略。

ARC Prize

核心评测对象不再是知识记忆，而是新环境中的学习和适应效率。

### 专家级推理与原创科学研究

代表性评测：HLE、FrontierMath、RE-Bench，以及 AI R&D 专项评测。

这一部分需要区分三个不同层次：

| 层次 | 任务 |
| --- | --- |
| 已有知识推理 | 回答专家级学术问题 |
| 已知目标求解 | 求解复杂数学、算法或科研问题 |
| 原创研究 | 提出新假设、设计实验、验证结果并形成新结论 |

能解决专家提出的难题，并不代表能够自主完成科学研究。

METR 于 2026 年 11 月 20 日发布的最新能力研究之一指出，AI 研发相关能力正在快速提升，但当前前沿模型仍存在限制其完全自主开展研究的能力缺陷，且已有评测越来越难以准确测量前沿能力。

metr.org

这是非常适合写入教材的一个重要观察：当模型不断增强时，构造能够有效区分其能力的评测，本身就成为研究难题。

### 长任务可靠性与自主纠错

代表性评测：METR、Terminal-Bench、SWE-bench Pro、长任务 Agent 评测。

一个 Agent 即使在每一步都具有较高的正确率，也可能在长任务中由于错误累积而导致失败。
长任务中的错误累积仿真

![长任务错误累积仿真截图](images/ScreenShot_2026-12-06_135828_769@2x.png)

单步成功率
98.0%

必须成功的执行步骤
50 步

在各步骤独立且任何一步失败均导致任务失败的假设下36.42%

当前设定

99%

95%

该仿真不代表真实 Agent 成功率。实际 Agent 存在步骤依赖、反馈、重试和错误恢复机制。
这可以自然引出未来评测需要关注的能力：错误发现、自主纠错、失败恢复、任务中断后继续执行，以及长程任务中的目标一致性。

### 持续记忆与长程知识整合

代表性评测：LongMemEval、LoCoMo、LongBench v2。

当前模型即使拥有很长的上下文，也不代表能够形成可靠的长期记忆。

重点评测以下能力：跨会话记忆、时间关系理解、旧信息更新、矛盾知识消解，以及在适当时机主动检索记忆。

这里与 4.4 记忆与经验学习区分开：4.4 讲 Memory 如何实现，5.5 讲 Memory 如何被测量和验证。

### 基础能力的可靠性下限

这是一个容易被忽略的方向。

模型可能解决高难度数学题，却在一些简单问题上出现明显错误。因此除了不断测试模型能力上限，也应该测试能力下限。

2026 年 11 月 29 日发布的预印本 Humanity's First Exam 就尝试研究这一问题，通过基础文本和多模态任务测量模型的可靠性下限，与 HLE 所关注的专家级能力上限形成对照。该研究目前较新，建议作为前沿案例而非成熟结论。

arXiv

图 13：能力上限与可靠性下限应该同时测量。

![能力上限与可靠性下限](images/ScreenShot_2026-12-06_135839_052@2x.png)

### 物理世界理解与泛化

代表性评测：WorldScore、VBench、机器人操作评测。

模型不仅需要理解图像和视频，还需要理解物体状态变化、因果关系、动作产生的后果，以及真实物理世界中的不确定性。

这里建议区分三个层次：观察世界、预测世界、操作世界。

不要将视觉生成质量高等同于物理世界理解能力强，也不要将模拟环境中的任务成功率直接等同于真实机器人的成功率。

## 评测可信度与数据闭环

这一部分不需要继续单独扩大，主要负责把前面的内容收束到第五章数据工程。

建议重点强调四项原则。

| 技术原则 | 具体要求 |
| --- | --- |
| 数据隔离 | 训练集、开发评测集、最终测试集分离 |
| 评测可复现 | 固定版本、Prompt、预算、Scorer、环境 |
| 动态更新 | 时间切分、私有留出、新任务、评测饱和监控 |
| 失败反馈 | 失败归因、难度分层、数据生成与独立回归验证 |

2026 年 11 月的新研究 Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks 提出了将 Benchmark 视为需要持续维护的软件系统，通过任务执行记录、自动化验证及人工审核持续修复评测问题。

arXiv

这个思路值得作为全文最后的技术认知。

评测体系不仅需要随着模型版本持续运行，也需要随着模型能力持续演进。
图 14：评测驱动的模型研发与数据迭代闭环。

![评测驱动的研发和数据闭环](images/ScreenShot_2026-12-06_135849_383@2x.png)

这一部分与 5.1 数据流水线、5.2 数据配比、5.3 数据蒸馏、5.4 多模态数据形成完整闭环。

## 图形与实验规划

| 图形或实验 | 实现方式 | 优先级 |
| --- | --- | --- |
| 图灵测试与评测演进 | 历史演进图 | P1 |
| 模型能力与任务矩阵 | 分类图、能力表格 | P0 |
| 全生命周期评测节点 | 系统架构图 | P0 |
| Loss 与下游能力变化 | 优先采用公开 Checkpoint 实测数据 | P0 |
| 训练边际收益 | 可调数学仿真 | P0 |
| 分层评测体系 | 架构图 | P0 |
| Evaluation Infrastructure | 系统架构图 | P0 |
| 多模型版本回归 | 能力差异热力图 | P0 |
| IRT 自适应评测 | 可调数学仿真 | P0 |
| Pass@k 与 Pass^k | 可调数学仿真 | P0 |
| Needle-in-a-Haystack | 数据构造、实际评测热力图 | P0 |
| Agent 能力分层 | 流程图与真实案例 | P0 |
| Time Horizon | 公开数据拟合曲线 | P0 |
| 长任务错误累积 | 可调概率仿真 | P1 |
| 能力上限与下限 | 能力分布示意图 | P1 |
| 评测驱动的数据闭环 | 系统架构图 | P0 |

我认为 5.5 最应该传递给读者的三个认知是：
- 评测不是模型研发的终点，而是模型研发的决策系统。
- Benchmark 不是固定的考试题，而是需要持续演进的能力测量工具。
- 大模型研发不只是优化 Training Loss，还需要持续优化一个受到能力、可靠性、计算成本约束的多目标空间。
这才是面向 2028 年的大模型系统教材中，模型评测章节应该具备的技术定位。

## REFERENCE 资料与阅读定位

- **原始论文** [Measuring Massive Multitask Language Understanding（MMLU）](<https://arxiv.org/abs/2009.03300>) — 核对学科划分、选项评分与宏平均，作为知识任务评测基线。

- **原始论文** [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](<https://arxiv.org/abs/2311.12022>) — 查专家构题和核验，区分 Diamond 子集与完整集合。

- **原始论文** [Humanity's Last Exam](<https://arxiv.org/abs/2501.14249>) — 查专家题、答案判定及能力上限的适用口径。2026。专家级能力上限。P0。

- **原始论文** [MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI](<https://arxiv.org/abs/2311.16502>) — 查题目模态、学科分层和专家评分。

- **原始论文** [RULER: What's the Real Context Size of Your Long-Context Language Models?](<https://arxiv.org/abs/2404.06654>) — 区分合成检索、聚合与多跳任务，按长度核对性能变化。2024。有效上下文评测。P0。

- **原始论文** [LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks](<https://arxiv.org/abs/2412.15204>) — 查实际长文理解、多任务类别和不同长度的评测设置。2024。真实长文推理。P1。

- **原始论文** [Holistic Evaluation of Language Models（HELM）](<https://arxiv.org/abs/2211.09110>) — 读场景、指标、多维度评测和标准化对照。

- **原始论文** [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](<https://arxiv.org/abs/2403.04132>) — 核对随机化配对、盲评、众包偏好与统计排名口径。

- **原始论文** [Measuring AI Ability to Complete Long Software Tasks（METR）](<https://arxiv.org/html/2503.14499#S3>) — §3 的 time horizon、任务时长校准和成功概率阈值。

- **原始论文** [Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis](<https://arxiv.org/abs/2405.21075>) — 查视频时长分组、字幕设置和多模态回答评价。

- **原始论文** [MMAU: A Massive Multi-Task Audio Understanding and Reasoning Benchmark](<https://arxiv.org/abs/2410.19168>) — 查语音、声音、音乐类型及多任务比较条件。

- **原始论文** [Large Language Models Pass a Standard Three-Party Turing Test](<https://doi.org/10.1073/pnas.2524472123>) — 核对实验角色、时间限制、提示设置和人类判别条件。2026。图灵测试的现代实验。P0。

- **官方项目** [Ai2，Olmo 3 Model Flow](<https://allenai.org/olmo>) — 关注中间Checkpoint、数据与评价可追溯的模型研发流程。2025。全生命周期模型研发。P0。

- **官方工程文章** [olmo-eval: An Evaluation Workbench for the Model Development Loop](<https://allenai.org/blog/olmo-eval>) — 核对跨模型版本的结果追踪与评测调度，衔接持续评测。2026。持续评测工程体系。P0。

- **原始论文** [Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation](<https://arxiv.org/abs/2508.13144>) — 比较评测信号和噪声，定位近似预期效应与检测次序。2025。Checkpoint 评测信噪比。P0。

- **原始论文** [Fluid Language Model Benchmarking](<https://arxiv.org/abs/2509.11106>) — 读 IRT 参数与自适应选题，关注题目在不同能力水平下的信息量。2025。IRT、自适应评测。P0。

- **原始论文** [LLMs on the Line: Data Determines Loss-to-Loss Scaling Laws](<https://arxiv.org/abs/2502.12120>) — 查看数据配方与跨任务 loss 关系，讨论代理 loss 的适用边界。2025。Loss 与下游能力关系。P0。

- **官方工程文章** [How to Evaluate AI Agents From Tool Calls to Task Completion](<https://developer.nvidia.com/blog/how-to-evaluate-ai-agents-from-tool-calls-to-task-completion/>) — 区分工具调用、单轮响应、轨迹和任务完成的评估对象。2026。Agent 评测演进与工程实现。P0。

- **原始论文** [ARC-AGI-3: A New Challenge for Frontier Agentic Intelligence](<https://arxiv.org/abs/2603.24621>) — 读交互式陌生环境、目标获取和跨关卡的泛化评价。2026。陌生环境探索与泛化。P0。

- **原始论文** [Humanity's First Exam: Measuring the Reliability Floor of LLMs](<https://arxiv.org/abs/2611.39374>) — 查看基础技能与可靠性下限的测量条件。2026。基础能力可靠性下限。P1。

- **开源项目** [AgentSuite: Toward More Reliable Agent Evaluation via a Component-Based Benchmark Auditing Pipeline](<https://github.com/Agent-Suite/AgentSuite>) — 查审计组件、修正变体及评估结果的结构。2026。Agent Benchmark 有效性审计。P1。

- **原始论文** [Benchmarks as Software: Terminal-Bench and the Case for Continuous Benchmarks](<https://arxiv.org/abs/2611.08417>) — 查看版本迭代、维护成本和评测集持续治理。2026。持续评测集维护。P0。

- **原始论文** [Computing Machinery and Intelligence（普林斯顿大学课程镜像）](<https://www.cs.princeton.edu/~chazelle/courses/BIB/turing-intelligence.pdf#page=1>) — 定位开篇 The Imitation Game；原版 DOI 10.1093/mind/LIX.236.433。1950。图灵测试。P1。

- **官方评测** [METR，Task-Completion Time Horizons of Frontier AI Models](<https://metr.org/time-horizons/>) — 关注图表日期、任务族与成功率阈值。引用分数时应注明观察时间。持续更新。长任务能力测量。P0。

- **官方评估报告** [METR Q4 Capability Update：AI R&D-relevant Model Capabilities Are Improving Rapidly and Are Getting Harder to Measure](<https://metr.org/blog/2026-11-20-q4-2026-capability-update/>) — 图 1 和 Time Horizon 1.1 方法说明，区分模型任务表现、得分转换与 AI 研发实效。2026。前沿模型能力与研发瓶颈。P0。

- **原始论文** [Chen 等，Evaluating Large Language Models Trained on Code（2021）](<https://arxiv.org/pdf/2107.03374#page=3>) — §2.1 与图 2 核对 HumanEval 的样本数、执行验证、pass@k 估计成立条件及与 pass^k 的口径差别。

- **原始论文** [Zheng 等，Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena（NeurIPS 2023）](<https://arxiv.org/pdf/2306.05685#page=4>) — §3 的 LLM 裁判局限与 Position Bias 实验。查成对比较、人工一致性、位置与冗长偏差；定位自动裁判与真实偏好之间的验证方法。

- **开源项目** [EleutherAI，Language Model Evaluation Harness](<https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md>) — 查任务配置中的 `doc_to_text`、`doc_to_target`、`output_type`、`process_results` 和 `metric_list`，核对同一模型跨 Checkpoint 对照时应冻结的提示词、样本与聚合规则。

- **原始论文** [Jimenez 等，SWE-bench: Can Language Models Resolve Real-World GitHub Issues?（ICLR 2024）](<https://arxiv.org/html/2310.06770>) — 附录 A 的环境复现与执行评测步骤，以及 A.5 的测试集描述。沿任务构造和执行评测核对仓库状态、补丁、测试基准及结果判定，区分模型单次答题和环境中的验证闭环。

- **原始论文** [Yao 等，τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains（2024）](<https://arxiv.org/html/2406.12045>) — pass^k 定义与 §4 的基准构造。定位数据库终态评测、用户模拟以及连续 k 次成功的可靠性指标，与采样求解率 pass@k 对照。
