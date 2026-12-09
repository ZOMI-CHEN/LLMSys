<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.1 Scaling Law (DONE)

## 第三轮结构重构 PLAN（已确认）

本轮提交结构、内容取舍、配图位置和校验方案。以下 1–7 为 **1.1《Scaling Law》内部结构**。全书编号仍为 1.1《Scaling Law》，下一节为 1.2《大模型系统架构》。两段作者手写开篇逐字保留。下方既有目录、研究记录、论文和素材供确认后查阅。

### 1. 当前章节结构的问题

- 前三种 Scaling 描述计算发生在哪个阶段，后两种描述在线任务怎样执行和组织。现有并排框架没有解释为什么一个 Agent 可以在工具调用前用 Best-of-N，也没有交代后训练如何反过来改进工具策略。
- 预训练把模型数据配比、超参、架构、能力指标和生命周期放在同一层。后训练开头提前解释了推理时预算。推理把生成、搜索、验证和奖励模型训练逐步展开，读者难以区分哪些工作改变权重、哪些工作只为当前请求服务。
- Chinchilla 先列三种实验方法，再提出固定预算如何选模型。Agent 把任务时域和缓存实现放得过近。Multi-Agent 依次堆案例、拓扑、数量图和成本图，没有持续追问任务依赖、通信量与成功率怎样变化。
- 论文图、概率仿真与仓库工程估算各自采用不同条件。现有的图前解释、图注和小结有重复，仍容易把教学结果当成论文证据或实测性能。

### 2. 全文核心问题与三层框架

**在有限资源下，新增计算投到哪里，才能提高模型能力和有效任务产出？** 可以用同一个需要验证的数学任务贯穿。训练决定模型从什么数据和反馈中学习，推理决定这道题需要多少求解和检查，Agent 决定是否继续向环境取证。任务可以拆解时，再比较多 Agent 并行和协作。贯穿例用来解释变量，各论文数据仍按原实验条件独立解读。

| 观察层次 | 扩展范式 | 可以增加的投入 | 主要看什么 |
| --- | --- | --- | --- |
| 模型能力构建（Training-Time） | Pre-Training、Post-Training | 参数、数据、训练 FLOPs、监督信号、rollout 和更新 | 验证 loss、通过率与训练成本 |
| 模型能力调用（Inference-Time） | Inference-Time | 推理长度、候选、搜索、验证和动态预算 | 同一质量目标下的单次算力、时延和显存 |
| 系统能力扩展（System-Level） | Agentic、Multi-Agent | 工具、环境反馈、任务时域、分工与拓扑 | 任务成功率、每成功任务成本和端到端时延 |

工程目标是在成本上限、P99 时延、显存和并发容量内，尽可能多完成达到质量门槛的任务。训练成本按部署期请求量分摊，在线推理、工具操作、环境等待分别计量。Agent 可在一次模型调用内用 Best-of-N，Multi-Agent 可以并行多个带工具的 Agent，策略也可由后训练改进。五种扩展因此会交叉。只在研究确实拟合了经验关系时使用 Scaling Law，其余采用扩展机制或具体实验中的 Scaling 行为。

### 3. 新旧目录映射与技术主线

| 拟定目录 | 现有材料及位置调整 | 本节要回答的问题 |
| --- | --- | --- |
| **1. Scaling Law 的发展与整体演进** | 作者开篇、时间线、五种范式表、文末生命周期关系 | 作者段落后，用三层表说明五种机制如何复用。交代质量、成本、时延与容量，再进入模型训练的预算问题。 |
| **2.1 Kaplan Scaling Law** | 三条幂律、参数/数据瓶颈、样本效率与跨语料验证 | 其他资源充足时，多投入一项资源能换来多少 loss 改善？保留双对数与斜率推导。样本效率和域外评测作为适用边界。 |
| **2.2 Chinchilla** | 训练包络、IsoFLOP、联合 loss 拟合、固定预算仿真 | 从 1000 PF-days 下选 100B 还是 30B 入手。先由 $C\approx6ND$ 解释 U 形，再读 IsoFLOP 的最低点、为什么用训练包络交叉验证、联合拟合为何产生不同指数。保留计算最优推导和 Gopher 对照。 |
| **2.3 训练效率与超参数扩展** | Critical batch size、Step Law | 模型与总 token 已定后，怎样分配 batch 与 optimizer steps？图只回答 learning rate 和 batch size 的配合。 |
| **2.4 Beyond Chinchilla** | 生命周期 FLOPs 与最优成本曲线 | 固定目标 loss，把部署期累计处理的推理 token 算进预算后，模型大小和训练 token 数怎样改变？ |
| **2.5 Dense、MoE 与多模态 Scaling** | 路由模型、50B / 500B-A40 对照、混合模态和数据配比、DiT 训练 | 依次考察架构、数据组成与生成模型。区分总参数、激活参数及通信。DiT 有独立技术段，解释训练阶段模型规格、patch 序列长度、前向 GFLOPs 与 FID。推理 NFE 留到 4.5。 |
| **2.6 Emergence** | Wei、Schaeffer、整题正确率仿真 | 为什么验证 loss 平滑下降，下游能力曲线却可能出现跳变？用相同输出、不同指标做对照，再用整题正确率仿真解释指标放大效应。 |
| **3.1 后训练计算扩展** | SFT、RL、反馈数据与权重更新 | 哪些反馈能改变模型权重？为什么一次训练投资会影响后续多次请求？o1 的训练/测试对照集中到 4.1。 |
| **3.2 RL Scaling** | R1-Zero、ScaleRL | 额外 RL 怎么改变推理行为与任务通过率？R1-Zero 表示训练轨迹，ScaleRL 表示预算与通过率关系。明确训练 step、Pass@1、Cons@16 及 GPU Hours 的含义。 |
| **3.3 采样数量、问题数量与策略更新** | IsoCompute、rollout 预算算例、W04 | 先定义每题 rollout、每个 batch 的题数和更新次数。固定预算时，什么情况下多做题比同一题多采样更有价值？W04 只保留生成、验证与策略更新的计费差异。 |
| **3.4 数据质量、重复利用与扩展边界** | Tan 等模型规模、独立样本和重复利用对照 | 区分独立题覆盖、每题访问次数和实际生成轨迹数。说明何时扩题、何时复用。接下节的问题是权重固定后怎样提升单次请求的结果。 |
| **4.1 推理时计算的基本机制** | 训练/推理对照、o1、生成/搜索/验证的成本拆分 | 固定权重，在单次预算下将计算分给生成、搜索还是验证？分别追踪质量、算力、KV 容量与时延。 |
| **4.2 深度扩展**、**4.3 宽度扩展** | CoT / Long Reasoning、Best-of-N、Beam、PRM、Verifier | 先问同一条路径能走多远，再问多看几条路径为何有用。Best-of-N 区分产生正确候选和选对候选，Beam 与 PRM 说明扩展和剪枝。Lookahead 简述为一种分支评价。 |
| **4.4 自适应扩展** | Snell、Adaptive Budget | 以固定预算下的题目难度对照解释何时串行修改、何时并行探索、何时停止。FLOPs 对齐的训练与测试对照用于说明适用范围。 |
| **4.5 生成式 Verifier 与 Diffusion 推理扩展** | DeepSeek-GRM、SPCT、Meta RM，Novikov、Noise Trajectory Search | 两个短案例说明增加验证或搜索的计算如何起效。GRM 保留采样收益，训练细节归全书 3.4。Diffusion 按总 NFE 比较多去噪与搜噪声/轨迹，并交代分辨率和引导开销。 |
| **5.1 Task Horizon**、**5.2 Interaction Scaling** | METR、Agent loop、工具与环境反馈 | 先定义以人类基准时长衡量的成功率时域，再看工具产生的新观察怎样改变后续决策。人类基准时长、Agent 实际执行时间和预算分别统计。 |
| **5.3 Reliability Scaling**、**5.4 Deep Research** | 失败累积、验证和重试、TTD-DR、W08 | 先用失败累积和重试模型解释长链路何时失效，再用 TTD-DR 串起整篇报告的修订与单组件的候选修订。W08 只留缓存命中对成本的影响，具体实现归 14.1/14.5。 |
| **6.1 任务并行与分工**、**6.2 协作拓扑与通信机制** | Anthropic、五种拓扑、TUMIX | Anthropic 回答任务为何值得拆分。以 Single Agent 为基线，说明 Independent、Centralized、Decentralized 与 Hybrid 怎样分工或交换信息。TUMIX 回答多轮共享能改进什么、会丢掉什么。 |
| **6.3 Agent 数量、协调成本与错误传播**、**6.4 最优规模与扩展边界** | Kim 等四基准、数量对照、表 5、协调模型与最优数量算例 | 先比较可并行任务和强顺序任务的实验结果，再推导串行、并行和协调时延。用整数仿真判断加到多少个合适，论文成功率与教学加速比分开核算。 |
| **7. 总结与思考** | 生命周期关系、复现命令、对 1.2 的承接 | 回答新增计算该放在哪一层，五种机制怎样配合，以及评估时该固定什么、测什么。复现命令集中出现一次。 |

### 4. 逐项保留、合并与迁移来源

编号沿用当前正文引用。段落合并保留各自的论文来源。退出正文的材料及原图留在 Reference 或现有资产目录。迁移表示确认后的内容归属建议，本轮不修改相邻章节。

| 来源 | 处置和用途 |
| --- | --- |
| [1] Epoch AI | 保留演进时间线。历史蓝线仍只表示有记录的LLM训练 FLOPs。 |
| [2] Kaplan | 主证据。三条幂律、参数/数据瓶颈和样本效率保留；跨语料评测收进适用边界。 |
| [3] Step Law | 归 2.3，固定 token 下的超参对照独立展示。 |
| [4] Chinchilla | 主证据。三种方法与数学推导全部保留。优先展示 IsoFLOP，包络和联合拟合各自紧随对应解释，指数表按适合阅读的方式呈现。 |
| [5] Routed Language Models | 保留 Dense/MoE 的对照。详细模型层序、容量和算子清单归全书 1.5《参考大模型》。 |
| [6] Aghajanyan 等 | 并入多模态竞争的动机，论文的完整多组原图留资料。 |
| [7] DiT | 保留以训练规模、前向 GFLOPs 与 FID 建立关系的原图。在 2.5 设独立技术段，详细架构引 2.8。 |
| [8] Shukor 等 | 保留数据配比随预算变化的结论。三元图作为独立原图备选。 |
| [9] Khandelwal、Tarun 等 | 保留代表性迁移系数与不确定性，作为数据扩展的主要定量对照。 |
| [10] Wei 涌现、[11] Schaeffer 指标效应 | 都保留。分别交代观察到的现象和指标效应。两项研究的图各自呈现。 |
| [12] Beyond Chinchilla | 保留原图与生命周期公式，归 2.4。 |
| [13] o1 | 在 4.1 集中解读原始对照，3.1 引用训练侧结论。 |
| [14] Tan 等 ACL 2026 | 归 3.4，保留模型规模、独立数据量、复用和过拟合的条件与代表数值。 |
| [15] DeepSeek-R1-Zero | 在 3.2 保留同一训练过程的 AIME 与长度。若二者本就在同一论文原图，保留作者原版版式。Prompt 和 GRPO 教程退出 1.1 正文。 |
| [16] ScaleRL | 保留 ICLR 2026 的验证外推、饱和拟合与 GPU Hours 和 FLOPs 的区别。 |
| [17] IsoCompute Playbook | 保留 ICML 2026 的三维资源分配实验，紧跟 3.3 变量定义。 |
| [18] Wei CoT | 在 4.2 保留代表例，其他 Prompt 示例进资料。 |
| [19] Snell | 4.3 引用其搜索设定，4.4 解读难度分组实验。FLOPs 对齐对照留原图与结论。 |
| [20] DeepSeek-GRM | 4.5 正文优先放采样收益原图，保留 Verifier 的运行机制。现有 SPCT 流程图作为备选。RFT、规则 GRPO、Meta RM 的训练细节归全书 3.4。 |
| [21] Novikov、[22] Noise Trajectory Search | 合并为一个测试时预算问题，来源和图分开。正文优先保留同 NFE 下的质量对照，算法过程图留资料。 |
| [23] METR、[24] METR 更新 | [23] 主证据，用于读懂 50% 时域与成功率曲线。[24] 交代任务集变化和外推边界。 |
| [25] TTD-DR | 保留 5.4 的代表案例。用一个检索缺口贯穿报告与组件两个修改层次。 |
| [26] Anthropic Research | 保留 6.1 的工程例子，以及两条结果的不同基线。架构图留作备选。 |
| [27] TUMIX | 保留 6.2 中多轮共享、覆盖率和早停的对照。流程图作为资料，详细协议归全书 4.5。 |
| [28] Kim 等 | 6.3 主读跨任务拓扑对照和表 5。数量、成本图继续留档，正文保留它们说明的观察。6.4 仿真只验证教学模型。 |

### 5. 图文和仿真位置

- 本轮冻结图片。确认后以论文独立展示为主，一篇论文优先选一张最能回答当前问题的原图。论文原生多面板按原版引用。从官方 PDF 提取高清图，浏览器支持时保留矢量，检查坐标、单位、图例和裁边。现有横排组合图保留为历史素材，正文可恢复为未经合并的来源图。等作者给出合图示例再组合。现有总览和演进时间线继续沿用，三层关系先用正文表表达。
- 六个现有 HTML 算例依次放到 2.2 固定预算、2.6 指标效应、3.3 rollout、4.3 Best-of-N、5.3 重试和 6.4 协调成本。已有模型结构交互及生成数据保留在工程资料，参考模型细节归 1.5。
- Multi-Agent 的核心视觉顺序为五种拓扑、跨任务实验、最优规模交互。按“怎么组织、效果如何、做到多大”阅读。论文图说明原实验的坐标、控制条件和观察，仿真用来改变一个变量，模型算量与实际运用的成本口径另行说明。

### 6. 确认后预计修改的正文范围

从开篇之后到总结进行重排。保留两段作者原文、核心推导、论文引用、实验数据和复现代码。重点重写各节提出问题的首段、图前后的观察、相邻段落的因果承接及总结。删除重复小结、重复图解和通往资料文件的冗余正文链接。超出导论范围的实现细节转为短说明或指向已有专章。约八成现有技术资料继续服务正文，验收按推导、证据、数据和代码逐项对照。引用锚点、图号、侧栏与标题视觉层次交由 Quarto 统一检查。本轮仅更新此 PLAN。

### 7. 数学与数据校验清单

| 核查项 | 已核查结果或确认后验收标准 |
| --- | --- |
| Multi-Agent 时延与驻点 | 当前 Markdown、生成的 QMD、本地 HTML 和已发布 HTML 源码都写成 $T(M)=(1-f)+f/M+\lambda E(M)$。本地及发布的 JS 使用 parallel/count，浏览器交互与 Node 命令行调用同一个 team 函数。星型 $E=M-1$，$\lambda>0$ 时连续驻点为 $\sqrt{f/\lambda}$，之后在允许的整数范围取最优。Python 已独立复算。$f=0.90,\lambda=0.02,M=1\ldots32$ 时，星型最优 7 个、约 2.87 倍，全互联最优 4 个、约 2.25 倍。 |
| Multi-Agent 显示和边界 | Chrome 已确认发布页的 MathJax 分式分子为 f、分母为 M。改稿后再核对显示，并检查 $M=1$、$f=0$、$\lambda=0$、驻点越界和整数并列。图中 M 明确是否含中心节点，E 只计潜在关系。现有界面的“拟合最高速度”改为“模型预测的最大加速比”。 |
| 训练和生命周期 | 1000 PF-days 等于 $8.64\times10^{22}$ FLOPs。按 Dense 的 $6ND$，100B 对应 144B token，30B 对应 480B token。复核 U 形最低点及历史拟合系数，保留现有仿真默认值，把 1000 PF-days 标为额外对照。逐项核对 Beyond Chinchilla 原图三个比值的分子和分母。 |
| RL 与推理 | RL 复算每题 rollout、总访问数、独立题数与组内二元奖励。核对 GPU Hours 与 FLOPs 的口径。Best-of-N 验证 $1-(1-p)^n$、条件选对率与 $p=0,1$ 边界。Diffusion 复核总 NFE 和验证成本。 |
| 任务时域与可靠性 | METR 的人类基准时长与 Agent 实际耗时分别解释。重试例复算 $0.8^{10}$ 和 $(1-0.2^2)^{10}$，核对提前终止、尝试次数和独立性。 |
| 公共函数、工程数据与出版 | 六个教学算例使用 scaling-math.js，Node 默认和边界测试已通过。Python 的 build-scaling-data.py 导出参考模型及 W01/W04/W08 工程数据，无独立的 Multi-Agent 公式实现。确认后检验浏览器默认值和边界值，复算冻结模型与工作负载估算，核对页眉、侧栏与前后导航的 1.1/1.2、图像引用、图注与公式显示。 |

已对照工作区与 [1.1 已发布网页](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/01-ScalingLaws/section.html)。本次核查中，发布源码、Chrome 渲染的分式结构和计算脚本均使用 $f/M$。

## 目录大纲

**大纲范围**　从模型规模扩展到智能系统扩展：Pre-Training Scaling、Post-Training Scaling、Inference-Time Scaling、Agentic Scaling、Multi-Agent Scaling；计算最优配置、边际收益、能力涌现与生命周期成本；Dense、MoE、多模态、Diffusion 与世界模型的计算扩展。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为参考模型，分别分析固定计算预算下的模型与数据配置、强化学习采样与更新计算、推理时生成与验证预算、智能体交互时域及多智能体协作开销。结合原始论文实验曲线与参数化仿真，建立模型能力、任务质量与系统成本之间的关系。

### Scaling Law 的发展与演进

用 Kaplan 和 Chinchilla 的实验建立参数、数据与算力的共同坐标，并区分已验证的经验缩放关系和仍在探索的系统扩展规律。

- Scaling Law 的基本定义、经验幂律与双对数坐标。
- 可预测性、边际收益递减与计算最优配置。
- 从模型参数扩展到后训练、推理、环境交互与多智能体协作。
- 五种 Scaling 范式的统一资源优化视角。

### Pre-Training Scaling：预训练扩展

将 Emergent Abilities 放在预训练扩展的末尾，结合评价口径讨论可见的能力变化。

- Kaplan Scaling Law：参数量、数据量与训练计算量。
- 模型与数据相互制约、样本效率与训练曲线外推。
- Critical Batch Size、Step Law 与超参扩展。
- Chinchilla 定律：训练曲线包络、IsoFLOP、参数化损失函数。
- Dense 与 MoE Scaling：总参数量、激活参数量、专家数量。
- 多模态数据配比、Diffusion 与生成模型 Scaling。
- Emergent Abilities：能力涌现、评价指标与外推限制。
- Beyond Chinchilla：训练最优与模型生命周期最优。

### Post-Training Scaling：后训练扩展

并列观察新增训练信号、Rollout 与更新计算，以及能力收益随预算变化的关系。

- 从预训练 Loss 到后训练任务能力。
- OpenAI o1 与 Reasoning RL 的计算扩展。
- DeepSeek-R1-Zero：强化学习与推理能力的形成。
- ScaleRL：强化学习计算扩展与性能预测。
- Rollout、Prompt、Reward 与 Policy Update 的资源配置。
- 后训练 Scaling 对训练与推理协同系统的要求。

### Inference-Time Scaling：推理时扩展

结合现有正文的 PRM Search 与 DeepSeek-GRM 材料，区分生成、搜索、验证各自的计算投入。

- Chain-of-Thought 与串行推理计算。
- Best-of-N、Self-Consistency 与并行采样。
- PRM、Beam Search、Lookahead Search 与计算搜索。
- Compute-Optimal Test-Time Scaling 与任务难度。
- Generative Reward Model、DeepSeek-GRM、SPCT 与验证计算扩展。
- Adaptive Thinking、Reasoning Budget 与动态计算分配。
- Diffusion 推理时扩展：NFE、噪声搜索与轨迹优化。

### Agentic Scaling：智能体扩展

用任务时域、环境交互次数和失败反馈说明长任务对系统预算的改变。

- 从模型内部推理到外部环境交互。
- Task Horizon、Interaction Steps、Tool Budget 与 Memory。
- METR 长程任务能力评测及其适用边界。
- TTD-DR：检索、反馈与迭代修订。
- 世界模型与具身智能的交互计算。
- 长程任务中的错误累积、计算开销与收益边界。

### Multi-Agent Scaling：多智能体扩展

用协作拓扑、角色分工和协调成本解释智能体数量增加后的收益边界。

- 从候选采样扩展到任务分解、专业化分工与并行协作。
- Anthropic Research：真实多智能体系统的收益与成本。
- TUMIX：工具多样性、信息共享与迭代精炼。
- Independent、Centralized、Decentralized 与 Hybrid 协作拓扑。
- 任务可并行性、协调开销、错误传播与扩展瓶颈。
- 固定计算预算下 Agent 数量与协作结构的最优配置。

### 总结与思考

五种 Scaling 范式分别扩展模型容量、学习能力、求解计算、任务时域与协作空间。大模型系统的核心问题不再只是增加计算资源，而是在不同阶段合理分配计算资源，以更低的生命周期成本获得更高质量的智能产出。

我最希望保留的是你原有 main 中的写作风格：**通过论文的原始实验图提出问题，解析实验现象，建立数学认知，最后解释对大模型系统的影响。**

不要因为增加了五种 Scaling，就将原本扎实的技术文章变成五种概念的综述。尤其是 Kaplan、Chinchilla、ScaleRL、Compute-Optimal Test-Time Scaling、METR 和 Google Multi-Agent Scaling 这几项研究，应该成为整篇文章的技术骨架。

如果说传统 Scaling Law 解释了为什么大模型能够做得越来越大，那么这一节面向 2028 年真正需要解释的是：

**为什么智能能力能够在训练、推理、行动与协作的不同阶段持续扩展，以及大模型系统应该如何承载这些不断增长的计算需求。**

## 章节定位与写作思路

**我的建议是保留现有 main 中扎实的论文解析、数学公式和实验图片，但重新组织整个章节的叙事结构，从传统的预训练 Scaling Law，扩展到大模型系统的五种 Scaling 范式。**

现有正文的技术内容并不差，特别是 Kaplan、Chinchilla、IsoFLOP、PRM Search、DeepSeek-GRM、SPCT、TTD-DR 和 TUMIX 的解析，都有值得保留的地方。问题在于，目前正文还是以 2020—2025 年的两条技术主线展开，而不是站在面向 2028 年的大模型系统视角，解释智能能力如何随着不同维度的资源投入而扩展。

另外有一个科学性问题需要注意：**五种 Scaling 并不都是已经得到广泛验证、具有统一幂律公式的 Scaling Law。**

预训练 Scaling Law 有较为成熟的数学拟合和实验依据；后训练、推理时计算具有越来越多的定量研究；Agentic Scaling 和 Multi-Agent Scaling 则仍然具有很强的任务、模型和环境依赖性。

因此，你现在的标题《Scaling Law 与扩展范式》其实非常合适，既涵盖成熟的缩放定律，又涵盖正在形成的智能扩展范式，不需要改成“五大 Scaling Law”。

## 重新建立本节的技术主线

我建议全文围绕一个问题展开：

**在不同阶段投入更多计算资源，究竟能够换来什么样的智能能力提升？**

过去，大模型主要通过扩大参数量、数据量和训练算力获得更强的能力。现在，计算资源已经不再只投入预训练阶段，而是分布在模型学习、推理生成、环境交互和多智能体协作等多个环节。

图 1：从模型规模扩展到智能系统扩展（建议原创总览图）

![从模型规模扩展到智能系统扩展（建议原创总览图）](images/overview.png)

这五种扩展范式并不是相互替代的关系，而是相互叠加的关系。

| 扩展范式           | 扩展对象         | 核心评价指标                        | 主要系统开销          |
| -------------- | ------------ | ----------------------------- | --------------- |
| Pre-Training   | 模型参数、训练数据    | Validation Loss               | 训练 FLOPs、存储、通信  |
| Post-Training  | 反馈数据、采样、强化学习 | Reward、Pass Rate              | Rollout、验证、参数更新 |
| Inference-Time | 单次任务计算预算     | Accuracy、Pass\@1              | Token、NFE、搜索计算  |
| Agentic        | 任务时域、环境交互    | Success Rate、Time Horizon     | 上下文、工具、环境执行     |
| Multi-Agent    | 智能体数量、分工、拓扑  | Task Success、Cost per Success | 多模型调用、通信与协调     |

这里应该建立一个贯穿全文的重要认知：Scaling 不只是增加资源，而是在给定资源预算下，寻找最有效的资源分配方式。

从 Chinchilla 的参数与数据配比，到 Test-Time Scaling 的采样与搜索配比，再到 Multi-Agent 中的计算与协作配比，其实都是在解决类似的资源优化问题。

可以抽象为：

\\[ \max\_{\mathbf{x}}\ Q(\mathbf{x}) \quad \text{s.t.}\quad C(\mathbf{x})\leq B \\]

其中 \\(Q\\) 表示任务质量，\\(C\\) 表示资源成本，\\(B\\) 表示资源预算，\\(\mathbf{x}\\) 表示不同阶段的资源配置。

这个公式不是新的经验 Scaling Law，而是统一理解五类扩展范式的优化框架。

Emergence Abilities 不需要单独成为一个一级小节，而应该放在 Pre-Training Scaling 的最后，并延伸讨论后训练阶段的能力变化。

全文仍然以论文原理和实验图为主，不要写成五种 Scaling 的概念介绍。

## 各小节详细写作安排

### Scaling Law 的发展与演进

这一小节作为开篇，不需要过多公式，主要建立 Scaling Law 的基本认知，并展示其技术演进过程。

#### 从模型扩展到系统扩展

图 2： LLM 训练计算量的历史趋势与 Scaling 研究里程碑

![ LLM 训练计算量的历史趋势与 Scaling 研究里程碑](images/scaling-trend.png)

建议开篇依然使用现有 main 中的 Next Token Prediction 例子，但是只用来解释预训练 Loss 为什么可被量化，而不要过多展开 Tokenization 和生成过程，这些内容在第二章会详细介绍。

随后建立三个核心认知：

- **可预测性**：在一定实验范围内，资源与模型性能之间存在可拟合的关系。
- **边际收益递减**：资源不断增加，但单位计算资源带来的收益通常逐渐下降。
- **计算最优分配**：性能不仅取决于投入多少资源，还取决于资源被分配到哪个环节。

这三个认知贯穿后面的五种 Scaling，而不是只有预训练才具有这些问题。

### Pre-Training Scaling：预训练扩展

这是当前 main 中质量最高的部分，建议保留约 75%～85% 的技术内容，并增加针对现代大模型架构的 Scaling 研究。

**4.2.1 Kaplan Scaling Law**

完整保留现有的三组公式，以及论文中最经典的三张实验子图。

\\[ \begin{aligned} L(N)&\approx (N_c/N)^{\alpha_N}\\\ L(D)&\approx (D_c/D)^{\alpha_D}\\\ L(C\_{\min})&\approx (C_c/C\_{\min})^{\alpha_C} \end{aligned} \\]

[🚀Scaling Law Of Language Models. More data, bigger model, more compute… | by Mayur Jain | MLWorks | Feb, 2026 | Medium](https://images.openai.com/static-rsc-4/RQ447H6deUJozV6XA3164cP00rrygc34x6JQT2qcAMaCyrmdWL_3xnKX_NJ9PNjagXaYdxTfnCjqL_1rLiHoPC1xODEQs9EiZqY5cPwo6FjCJPvgCZe89AXdptD860io7F485xaviigJVbyxRnr3ZEBFPLSeQ2m4P7fs40cbOU8?purpose=inline)

[medium.com](https://medium.com/mlworks/scaling-law-of-language-models-e68390326ea4?utm_source=chatgpt.com)

建议引用图 3：Kaplan et al., Scaling Laws for Neural Language Models，Figure 1。使用论文原始实验曲线。

![Kaplan 等论文的计算量、数据量、参数量与 Loss 幂律曲线](images/paper-kaplan-scaling-laws.png)

这里需要重点解释为什么使用 Log-Log 坐标，以及幂律指数代表什么，而不只是告诉读者模型越大越好。

对于一般幂律关系：

\\[ L(x)=Ax^{-\alpha} \\]

取对数可得到：

\\[ \log L=\log A-\alpha\log x \\]

因此，双对数坐标上的斜率反映了资源增长带来的 Loss 改善速度。

现有 main 中关于模型参数与数据量相互制约、样本效率、训练曲线外推的实验图都值得保留。

![Kaplan 等图 9 左与图 4 左。固定数据量与固定模型规模](images/figure-qa/kaplan-boundaries.png)

但 Batch Size、Learning Rate 和上下文位置 Loss 的细节可以适当压缩，特别是 Batch Size 与训练稳定性的具体讨论，可以留给后续训练系统章节。

**4.2.2 Chinchilla 与 Compute-Optimal Scaling**

现有正文对 Chinchilla 三种研究方法的解析非常扎实，这部分不建议删除。

应当增加统一的数学推导，使读者理解 Kaplan 与 Chinchilla 的差异究竟来自哪里。

\\[ L(N,D)=E+\frac{A}{N^\alpha} +\frac{B}{D^\beta} \\]

其中 \\(E\\) 表示拟合中的不可约损失项。对于 Dense Transformer，近似计算量为：

\\[ C\approx 6ND \\]

代入固定计算预算的约束，可以得到：

\\[ N\_{\mathrm{opt}}\propto C^{\frac{\beta}{\alpha+\beta}} \\]

\\[ D\_{\mathrm{opt}}\propto C^{\frac{\alpha}{\alpha+\beta}} \\]

当两个指数相近时，就会得到近似均衡的模型与数据扩展策略。

[Chinchilla Scaling Laws (Paper Notes) | Rylan Schaeffer](https://images.openai.com/static-rsc-4/5KSkSsm2qoBMMFK4QdK6KRFIzFXuz8EjJNgr6uPlKiegW3lDFvSeVktWxZrVzMiANo2c4W9izb9bQvlyg9C69EHK3JGDusmEWRs3LfUo_achgGlcRf5DN7d4sqLrJ9ngNVsBUYlVdTHE6Un2IJAb8LOE1YMqEL4uThcEfOwjc5U?purpose=inline)

[大模型(二): DeepMind 的 Scaling Laws 有什么不同?](https://images.openai.com/static-rsc-4/VILTMIAjSy_GhIEuA0j2f8WxMmCETdDw09iNMGC53QDfzLDvLuUXZ7iig-IOdMR1NSYLqnym0uySC6toi0PNG07vkjFq7aj7YAZz4McGmPNpC3q6rCebzGzBhPPNzM9QuFZiTlH-S8qpPQ089f_LbNjOaYETUSoVA0Wg5pefH4o?purpose=inline)

[Training Compute-Optimal Large Language Models: DeepMind’s 70B Parameter Chinchilla Outperforms 530B Parameter Megatron-Turing | Synced](https://images.openai.com/static-rsc-4/5nXNG6su7bRV61WjfLcWDdsM6yKEyNCA4fEqGrYZombFOh6O4RkKwpPzuTMCndSiRaHawXw6S-7kytKtieJ1flM8c_khrg_XiXTF1l-gbSxp9WOD7JItfsJdSLkyF5FKX2sdRuBkYqgYHf2gswMO4icS7GoR1_NxtwduektNif0?purpose=inline)

建议引用图 4～5：Chinchilla 的训练曲线包络与 IsoFLOP 实验。保留现有正文中的参数化拟合方法。

![Chinchilla 图 2 与图 3。训练曲线包络与 IsoFLOP profiles](images/figure-qa/chinchilla-compute-optimal.png)

![Chinchilla 图 4 与表 2。联合 loss 拟合与三种方法的指数](images/figure-qa/chinchilla-fit-exponents.png)

这里建议增加一个可以交互调节的 IsoFLOP 仿真，而不是只展示论文曲线。

#### 交互仿真：固定算力下的最优模型规模

基于 Chinchilla 参数化 Loss 拟合形式的教学计算

[交互算例：固定算力下的 Chinchilla 教学拟合，比较 50B 与拟合最优规模](images/scaling-lab.html?mode=pre)

该仿真使用历史拟合系数，不代表现代模型的实际训练结果，不能直接用于 2028 年模型选型。

**4.2.3 从 Dense Scaling 到 MoE Scaling**

**这是当前正文最值得新增的一部分。**

传统的 Chinchilla Scaling 建立在 Dense 模型的基础上，而现在的大模型已经大量采用稀疏 MoE 架构。

此时必须区分：

\\[ N\_{\mathrm{total}}\neq N\_{\mathrm{active}} \\]

总参数量决定模型的整体容量，而激活参数量主要影响每个 Token 的参数相关计算开销。

建议引入 Google DeepMind 的研究 [Unified Scaling Laws for Routed Language Models](https://proceedings.mlr.press/v162/clark22a.html?utm_source=chatgpt.com)。该研究针对不同路由网络、专家数量和基础模型规模建立了稀疏模型的 Scaling 关系。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research

[MoE也有Scaling Law，「百万专家」利用率近100%，DeepMind华人挑战MoE极限-36氪](https://images.openai.com/static-rsc-4/DwX95RV8Xo32ZTdzePIf-CWOB-ErO_Ba2K7bp_XKPyCvcw-mCa_wDfGKsikonS7j-M17pzLErUpYwiMz2DFB2MVy9ov9YTVH_bY4S-x_Ga-QY4tHWMiVoPbPpId5HqdN-RR3RY4DF6p6pA19Efa0KsB9XOpDNKibaxW1xZLa-ao?purpose=inline)

[36kr.com](https://www.36kr.com/p/2863164402174593?utm_source=chatgpt.com)

建议引用图 6：Routed Language Models 中专家数量、基础模型规模与 Loss 的实验关系。

这里不需要详细介绍 MoE 路由算法，而应该解释 Scaling 维度的变化。

| 扩展维度  | Dense    | MoE              |
| ----- | -------- | ---------------- |
| 总参数量  | 与计算量强耦合  | 与计算量部分解耦         |
| 激活参数量 | 接近总参数量   | 由路由与激活专家决定       |
| 专家数量  | 不适用      | 独立扩展维度           |
| 显存需求  | 主要取决于总参数 | 仍需要容纳大量非激活参数     |
| 通信开销  | 随并行策略变化  | 额外涉及专家间 Token 分发 |

从这里自然引出贯穿全书的 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE。

假设两个模型都训练 10T Token，仅考虑参数相关的主要训练计算量：

LLMSys-50B Dense

**3.0 × 10²⁴**

近似训练 FLOPs

总参数：50B

激活参数：50B

LLMSys-500B-A40 MoE

**2.4 × 10²⁴**

近似训练 FLOPs

总参数：500B

激活参数：40B

模型总参数规模

Dense

50B

MoE

500B

每 Token 激活参数规模

Dense

50B

MoE

40B

两组条形图采用相同参数量坐标尺度。

注意，这不意味着 MoE 的实际训练成本一定低 20%。这里没有计入完整 Attention 计算、路由、负载不均衡、专家通信和重计算等开销。

这正是大模型系统区别于单纯模型算法研究的地方。

#### 从 LLM 到多模态与生成模型

因为 LLMSys 不局限于 LLM，建议增加一个小节介绍不同模型的 Scaling 对象。

| 模型类型                  | 主要 Scaling 维度    | 评价指标                 |
| --------------------- | ---------------- | -------------------- |
| Language Model        | 参数、文本 Token      | Cross-Entropy        |
| Vision-Language Model | 参数、图文数据、视觉 Token | 多模态 Loss、任务准确率       |
| Image Diffusion       | 参数、图像数据、训练计算     | Diffusion Loss、FID 等 |
| Video Generation      | 参数、视频数据、时空分辨率    | 视频质量、时序一致性           |
| World Model           | 参数、交互轨迹、预测时域     | 状态预测、下游控制表现          |

这里建议以 DiT 为代表案例，引用 [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748?utm_source=chatgpt.com)。

[Scalable Diffusion Models with Transformers (DiT) - Generative AI: From Start to Surrender](https://images.openai.com/static-rsc-4/2DF_9jLlSL913y5i62AnETXQWYpCIeh0VUeWwkJpMK25-KXhoET05TxjSNlt42LPl-sYmjhjMzQbG4OXD-byfXUDIK1TRYftS08hoXinSOKU-46cNQNKSWdAM4TaAyYDSldnvlTEf79LE4X4_vkcZ3eejyT7BM5TQPyvKoNHebo?purpose=inline)

[mad-sg.github.io](https://mad-sg.github.io/generative-ai-start-to-surrender/book/chapter7_diffusion/DiT/?utm_source=chatgpt.com)

建议引用图 7：DiT 中模型计算规模与生成质量之间的实验关系。

不需要展开 Diffusion 算法，而是让读者理解：Scaling Law 并不是自回归 LLM 独有的研究方法。

#### Scaling Law 与涌现能力

现有正文中 Emergence Abilities 的内容可以继续保留，但必须增加对其科学争议的讨论。

除了原始论文 [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682?utm_source=chatgpt.com)，还应引入 Stanford 的研究 [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004?utm_source=chatgpt.com)。

后者指出，部分看似突然发生的能力跃迁，可能来自非连续的评测指标，而不是模型内部能力真的发生突变。

[image](https://www.google.com/s2/favicons?domain=https://papers.neurips.cc\&sz=32)

NeurIPS Papers

[马维英｜AI for Science-清华大学智能产业研究院](https://images.openai.com/static-rsc-4/LZGHpifLjRSyPsfX1qeEKnlvlIX2XNjD7XZwn-BcC8BuqZRwWxkhj7oFymDzTsSvuuQF0WqeGyvus-6hOgOoUNHGFLrBMth3QqK16Tl2Qk-dXcZj_D5uH1LFInxVVlzfLqbgKgI7C_xybqW1W2HUsKMLVKnn-eqgtr1hL_BukoM?purpose=inline)

[Are Emergent Abilities of Large Language Models a Mirage? | Rylan Schaeffer](https://images.openai.com/static-rsc-4/Vh8UXa8AnnkPRyjIZPgqj1G9f3jWAAM7tojUy1Ta4PxTWMOcbENgmIfsZDm-8IyvPUh-bDZdc_ktLTb1fUxOTqmxq0-mPfNrg4w7iCUvs_s5Gh4uaxA0sZpYT2pe7MrPl-GXoLkQd09KjXci4N5dEzXFQXb-1PQmI7bty2k-xFg?purpose=inline)

[AI's most puzzling aspect has just been challenged](https://images.openai.com/static-rsc-4/ZEgWfZbiwcpBWmhTV3gxLben1mTwUl__WCKt1pbzP6z_akVMP_QAuR0ONWrpIdhfcwAf82TkhAw7ZIU-k_85QSCF3j18_i_xXN8Q0HHqvcycMPQ_VXZl417dPJHgBWqVrzewmtBPE1ri8DC6N2z7AMeukNDznBtGGq9FoQum230?purpose=inline)

7

建议引用图 8～9：将两篇论文的实验图并列展示，而不是只呈现支持涌现现象的一方。

![多项任务在不同训练规模下的涌现能力曲线](images/paper-emergent-abilities.png)

下面可以增加一个简单的数学解释。

假设一个任务需要连续正确完成 \\(k\\) 个步骤，每个步骤的成功概率为 \\(p\\)，在独立性假设下：

\\[ P\_{\mathrm{success}}=p^k \\]

#### 仿真：评测指标如何放大能力变化

[交互算例：20 步任务中单步正确率与全步正确率的关系](images/scaling-lab.html?mode=metric)

该仿真仅用于说明非线性评价指标的作用，并非对实际模型涌现现象的证明。

这样处理比单纯介绍模型能力突然涌现更加严谨，而且能够与后面的 Agent 长程任务自然衔接。

#### Beyond Chinchilla：从训练最优到生命周期最优

这一点也建议补充，因为这是从 Scaling Law 过渡到大模型系统非常重要的一步。

Chinchilla 主要考虑训练计算量最优，但工业界训练出一个模型之后，可能需要部署并运行数年，服务数亿甚至数十亿次请求。

2024 年的论文 [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://proceedings.mlr.press/v235/sardana24a.html?utm_source=chatgpt.com) 将推理成本纳入了 Scaling Law 的优化目标。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research

\\[ C\_{\mathrm{lifetime}}= C\_{\mathrm{train}}+ C\_{\mathrm{serve}} \\]

采用简化的 Dense 模型参数相关 FLOPs 估算：

\\[ C\_{\mathrm{lifetime}}\approx 6ND\_{\mathrm{train}}+2ND\_{\mathrm{infer}} \\]

[Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws | AI Research Paper Details](https://images.openai.com/static-rsc-4/K2kRWodN5QsuVAW6CfE5FD2j6us1ud1PSeIGenqnIHksiDmO24Y7rkZ73SrMnlV_JLx9M7agFxhXCKeqadvk3Rn4nc5CIg_n0Frg8Odm__thUoHDJKXL6TcSERkQ3I7_pgWVA2K06_D8fIIUUDb08PkjVuSfnM089ZsUdMkCCZs?purpose=inline)

[aimodels.fyi](https://www.aimodels.fyi/papers/arxiv/beyond-chinchilla-optimal-accounting-inference-language-model?utm_source=chatgpt.com)

建议引用图 10：不同推理需求下，模型参数量与训练数据量的最优配置。

这也能够解释为什么实际工业界会使用远超过经典 Chinchilla Token/Parameter 比例的数据来训练模型：训练时多投入资源，可能换来部署时更小的模型和更低的长期推理成本。

这部分放在预训练 Scaling 的最后，可以自然引出后面的计算预算分配问题。

### Post-Training Scaling：后训练扩展

**这是原有 main 中最大的内容缺口。**

原文直接从预训练 Scaling 跳到了 Inference-Time Scaling，中间实际上缺失了一个非常重要的阶段：模型如何通过增加后训练计算获得更强的推理能力。

后训练 Scaling 不等于增加 SFT 数据量，也不等于延长强化学习训练时间。它包含基础模型能力、训练任务、Rollout 数量、反馈质量、策略更新计算等多个维度。

#### 从预训练 Loss 到后训练能力

首先引用 OpenAI 在 2024 年发布的 [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/?utm_source=chatgpt.com)。

这篇技术文章虽然没有公开完整训练算法和具体拟合系数，但是明确展示了两个不同维度的计算扩展：

- 增加强化学习训练计算量，可以提升模型的推理能力。
- 增加推理阶段的思考计算量，也可以提升任务求解表现。

[image](https://www.google.com/s2/favicons?domain=https://openai.com\&sz=32)

OpenAI

建议引用图 11：OpenAI o1 的 Train-Time Compute 与 Test-Time Compute 原始实验曲线。这是连接第二种和第三种 Scaling 的关键图片。

这里需要强调二者的本质区别。

![更新模型权重的后训练与固定权重的推理时计算对比](images/train-vs-test.png)

**Post-Training Scaling**

改变模型参数，使模型以后解决任务时具备更强的能力。

**Inference-Time Scaling**

不改变模型参数，为当前任务投入更多求解计算。

#### 强化学习的计算扩展

这里可以保留原文 DeepSeek-R1-Zero 的案例，但是应该从 Inference-Time Scaling 移动到本小节。

建议围绕三个现象展开：

1. 强化学习过程中，模型在可验证任务上的正确率逐步提升。
2. 模型生成的推理轨迹逐渐变长，并出现反思、验证和修正行为。
3. 这些行为不是全部通过人工推理轨迹直接监督获得的。

[The Illustrated DeepSeek-R1 - by Jay Alammar](https://images.openai.com/static-rsc-4/gP8Ktxy9oDp3vGCFh617NiFlRqn_xZDdJsZFmAXFzHPok6tZXPvfXFF5tf5JEj5AuO944kej8fcIXHnAjT7ZbvBGTlGODxuUU_q8RW2DV-k0e3lRVZLvfbnmJGKJUWmKhOxMBPbbmiwO06oJWPOZuf2NKHZYkM14lHasYB1A8K4?purpose=inline)

[Yet Another DeepSeek Overview - Tamanna Hossain-Kay](https://images.openai.com/static-rsc-4/3ZbS-oz5eONDvfNguPGyYhgUQJIMQwn2GkukJ2fZaMEXcd_Owd4jMIlufmqCpAlHMtT7B1bidBUwFOrZ1KPjiE_YsGgUBqaCTpo2fbvLkgtaV-jV14qSTmwn2NZE5IpJRNePxeHMdgYmGI-BWTLIUEwIj6pBH9EyDREzwbMtu3E?purpose=inline)

建议引用图 12～13：DeepSeek-R1-Zero 强化学习期间的任务表现和生成长度变化。

![DeepSeek-R1-Zero 强化学习时的平均回答长度](images/paper-r1-zero-response-length.png)

但注意，推理轨迹变长不意味着推理质量一定变高。应该同时观察 Reward、正确率、Token 成本以及不同难度任务上的表现。

GRPO 的具体公式不需要在这里展开，第三章 3.6《大模型 RL 算法》会详细介绍。

#### RL Scaling Law 与最优 Rollout 配置

这一部分建议结合 2025—2026 年的最新研究，作为后训练 Scaling 的技术核心。

尤其推荐：

[The Art of Scaling Reinforcement Learning Compute for LLMs — ScaleRL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ea88aca02640cca54c1231db8cacdd-Abstract-Conference.html)，发表于 ICLR 2026。该研究累计使用超过 40 万 GPU 小时研究强化学习的计算扩展，并验证了大规模 RL 训练的性能预测方法。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

ICLR 会议资料

[Papers You Should Know About - LLM Watch](https://images.openai.com/static-rsc-4/Os3wQQqdkIifedRhKO0imiwjBlCs13hDJ2F_i3IkZSq9aWZ352ojnjLEtXylX53Y9owwPRyPGKuuYs3U8qkLhnjwFR3QbLr6MhOZPYS4jgVzd-yK9E8yXvRX7BZvcSo-r1tbPGEfVoDUMAYSjSYbclXB-IqdyEJg0lZB1Fqh8bc?purpose=inline)

[llmwatch.com](https://www.llmwatch.com/p/papers-you-should-know-about?utm_source=chatgpt.com)

建议引用图 14：ScaleRL 中强化学习计算预算与模型表现的实验曲线。

另外两篇值得加入：

| 论文                                                                                                                                                      | 主要写作价值                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| [Scaling Behaviors of LLM Reinforcement Learning Post-Training](https://aclanthology.org/2026.acl-long.1444/)，ACL 2026                       | 模型规模、RL 数据与计算量之间的关系     |
| [IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL](https://proceedings.mlr.press/v306/cheng26n.html?utm_source=chatgpt.com)，ICML 2026 | 固定采样计算预算下的 Rollout 资源配置 |

这两篇研究可以让后训练 Scaling 形成类似 Chinchilla 的资源配置讨论，而不再停留于 DeepSeek-R1 现象介绍。

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

aclanthology.org+1

建议建立简化计算模型：

\\[ C\_{\mathrm{RL}}= C\_{\mathrm{rollout}}+ C\_{\mathrm{reward}}+ C\_{\mathrm{update}}+ C\_{\mathrm{other}} \\]

其中：

\\[ C\_{\mathrm{rollout}} \approx 2N_a QG\bar{T} \\]

- \\(N_a\\)：模型激活参数量。
- \\(Q\\)：训练 Prompt 数量。
- \\(G\\)：每个 Prompt 的 Rollout 数量。
- \\(\bar T\\)：平均生成 Token 数量。

这里仅估算 Rollout 参数相关的生成计算量，不包含 Prefill、Attention 等额外开销。

固定计算预算下，究竟应该增加 Prompt 数量、增加每个 Prompt 的 Rollout 数量，还是增加策略更新次数？这就是后训练 Scaling 需要解决的问题。

#### 后训练扩展对系统的影响

图 15：后训练计算从单一训练任务扩展为生成、环境、验证和训练的循环系统。

![后训练计算从单一训练任务扩展为生成、环境、验证和训练的循环系统](images/rl-loop.png)

传统预训练中，主要计算资源集中在模型的前向和反向传播。但强化学习后训练需要同时运行推理、环境执行、奖励计算和训练任务。

随着 RL Compute 扩展，会出现新的系统挑战，包括 Rollout 吞吐瓶颈、长短序列负载不均衡、训练与推理资源配比以及异步执行中的策略版本差异。

这里点到为止，为第三章和后续训练系统章节埋下伏笔。

### Inference-Time Scaling：推理时扩展

现有 main 的第二部分有很多内容值得保留，尤其是 CoT、PRM、Search、DeepSeek-GRM 和 SPCT。

但建议改变组织方式，不再单纯按照论文出现的顺序，而是按照**计算资源的使用方式**组织。

#### 从一次生成到计算扩展

对于固定模型，推理计算可以沿三个方向扩展。

图 16：推理时计算扩展的三个基本方向：深度、宽度与搜索。

![推理时计算扩展的三个基本方向：深度、宽度与搜索](images/inference-paths.png)

| 扩展方向       | 典型技术                               | 主要代价      |
| ---------- | ---------------------------------- | --------- |
| Sequential | CoT、Reasoning、Iterative Refinement | 串行生成时延    |
| Parallel   | Best-of-N、Self-Consistency         | 并行计算、显存   |
| Search     | Beam Search、Lookahead、Tree Search  | 搜索状态、验证计算 |
| Adaptive   | Difficulty-Aware Budget Allocation | 难度估计与预算调度 |

原文中的 CoT 可以作为 Sequential Scaling 的起点，原文中的 Best-of-N、Beam Search 和 Lookahead Search 则放在 Parallel 和 Search Scaling 下。

![Best-of-N、Beam Search 与 Lookahead Search 的候选探索过程](images/paper-snell-prm-search-paths.png)

#### Test-Time Compute 的最优分配

核心论文依然是原有 main 中的：

[Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314?utm_source=chatgpt.com)。

这篇论文的重要性不仅在于提出搜索方法，而是研究：

**在不同难度的问题上，额外计算究竟应该分配给候选采样，还是分配给已有答案的迭代修订？**

[Lilian Weng 最新万字长文：从 CoT 到 Aha Moment，揭秘大模型「思考」的奥秘！\_lilian weng blog-CSDN博客](https://images.openai.com/static-rsc-4/0wJ9n_ofX3zIX62a8goD4ezTPS9LxonPJJxhdswNqPyu-fFC2HDeOjpnjEotbl6nyqSn2HOsRnfdbIGHonAaX6nHrPXNIRaIPexXg-LvWPZw83BCpw2lf2-f5y6Nt6XpSuacn-OE0uGF1Et0zh1l_epOvdPQpkg9EoqZIARYp0k?purpose=inline)

[August Papers: Hallucinations, Quantisations and Test-Time Computations - Graphcore Research](https://images.openai.com/static-rsc-4/k-T5oTUxBK6VxhLeS5dZIAQsHaxbUhdJb7UGEhrG4n5xdmtJ5CrR4yNcCFjxqPHyfM4nDnhm8S-EgraPkGT7HwomTJRoFePuVSuGWClzDn6s4k54u0QcZUMSUqsLkbf72E2J4h9O0zU5SP8G5gheY5RaxGPdsvs7AOQAbANCUhE?purpose=inline)

[Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | Clio AI Insights](https://images.openai.com/static-rsc-4/GHKefdxEhHWsew8aK0nO7bKkF3WkSdvM8VW5tBdUVteug2juqiEpcvx_wN-vXkrI9cO8FepFZ-gl1ZbUZC9ONk1y6xaaEvkmsprDIzmTBfzU6nQOIAyxO-FuQKKMYCW9eadUgQN79_gDjj7Mt8s_4qzCy-Yo0RBDYfg2e26jMgE?purpose=inline)

4

建议引用图 17～18：不同任务难度下的最优推理预算，以及预训练计算与推理计算之间的权衡。

这里应当重点解析实验图。

同时可以用 Best-of-N 建立一个简单的数学模型。

如果单次采样正确概率为 \\(p\\)，并且每次采样相互独立、验证器能够完美选择正确答案：

\\[ P\_{\mathrm{oracle}}(n)=1-(1-p)^n \\]

#### 仿真：Best-of-N 的计算投入与理论收益

[交互算例：独立采样且验证完美时的 Best-of-N 理论成功率](images/scaling-lab.html?mode=infer)

假设候选生成独立且验证器完美。真实模型的错误通常具有相关性，实际收益会受到验证能力与采样多样性的限制。

#### 生成模型与验证模型的双重 Scaling

你原文中的 DeepSeek-GRM 和 SPCT 内容其实很好，不建议简单删除。因为这部分体现了一个经常被忽略的研究方向：

**不仅生成模型能够通过增加推理计算提高能力，验证模型本身也可以进行 Inference-Time Scaling。**

图 19：生成模型与验证模型的双重计算扩展。

![生成模型与验证模型的双重计算扩展](images/verifier-scaling.png)

核心论文继续使用原文中的 [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495?utm_source=chatgpt.com)。

[Inference-Time Scaling for Generalist Reward Modeling - Graphcore Research Blog](https://images.openai.com/static-rsc-4/uPSwwDEHIrIuWxW9k87qnmMti97_9aK9gU3DCkHMJqypSn1ZR_ndiI-TZIv_cNq7Q5fR4G9efiz-Ei86fW-MwLOXsIVVPD7g-lznSU9X9bYIA2GDglmkp8iLKGk_hlWqTzke1VFFSLIfA11NKw98PYPdS4KV4hWZI27MrzBmS-w?purpose=inline)

[DeepSeek-GRM：Inferene-time Scaling 的 Generalist Reward Model(通用奖励模型) | chaofa用代码打点酱油](https://images.openai.com/static-rsc-4/cPMc_o-TtCHKD72hmI_1nrWh5N1SC7X6YhTBBuwb_xCCuxh8VL-J53BIM6Fw8A6eF437Zhuy8njqSvn-ejwLiXB3XuWBZUf6bCeqgFqb8j6Jvh-L1psTHkUe0MxnDQFG4cDLX4hUoV0DRTe6kuZE8YzkLaA2MXFMu69aj5nnP3U?purpose=inline)

[DeepSeekが推論時スケーリングの新手法「SPCT」と新モデル「DeepSeek-GRM」を発表―LLM自身で「評価原則」と「批評」を生成し出力の成否を判断 | Ledge.ai](https://images.openai.com/static-rsc-4/WV9YYfSHmL5ngbuv1H3qLff3cvUW3yaNeUpgbFsEJOmf6NwaHCRs3lL6QTDwGOV81jV8OE7vO1nY04fn3Ssg5IrPliv9jmHCCW61ClV9FFhXFsGdZG0zp8MWRY4_cL9QSv3zfB2z9yCntC5NdxPmFyCXLHxcBrp9ZOtvvp0FX28?purpose=inline)

5

建议引用图 20～21：SPCT 框架和不同 Reward Model 的推理计算扩展实验。

![SPCT 的生成式奖励训练和推理流程](images/paper-deepseek-spct-workflow.png)

![不同奖励模型的采样预算与评审性能](images/paper-deepseek-grm-sampling.png)

正文保留以下内容：

- Scalar RM 与 Generative RM 的基本区别。
- 生成式奖励模型如何利用多次采样。
- SPCT 为什么能够使奖励模型具备更好的计算扩展能力。
- Meta RM 如何进一步筛选生成式评价。

但是 Pointwise、Pairwise、Bradley–Terry 等具体奖励模型的数学定义，建议迁移至 3.4《奖励建模与偏好优化》。

本节重点讨论生成和验证之间的计算分配：

\\[ C\_{\mathrm{test}}= C\_{\mathrm{generate}}+ C\_{\mathrm{verify}}+ C\_{\mathrm{search}} \\]

而不是完整介绍如何训练 Reward Model。

#### Adaptive Thinking 与计算预算控制

从系统角度看，推理时计算扩展不应该是所有请求统一增加 Thinking Token。

简单任务使用短推理路径，复杂任务可以采用更长的推理链或更多候选搜索。

图 22：不同任务难度下的自适应推理预算，机制示意，非实测数据。

![不同任务难度下的自适应推理预算，机制示意，非实测数据](images/adaptive-budget.png)

需要引出四个核心概念：Task Difficulty Estimation、Reasoning Budget、Adaptive Thinking 和 Early Exit。

其中算法细节不需要过度展开，主要说明计算扩展会带来动态工作负载，并进一步影响推理引擎的调度、Batch Construction 和端到端时延。

#### Diffusion 模型的 Inference-Time Scaling

这部分是原有正文缺失的内容，但对于 LLMSys 来说很有必要。

推荐论文：

- [Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](https://arxiv.org/abs/2501.09732?utm_source=chatgpt.com)，CVPR 2025。
- [Test-Time Scaling of Diffusion Models via Noise Trajectory Search](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7e62167d35d1e830fd6afe5c899ed124-Abstract-Conference.html?utm_source=chatgpt.com)，NeurIPS 2025。

这些研究说明，Diffusion 模型的推理时计算扩展不仅可以通过增加去噪步骤实现，也可以通过对初始噪声、生成轨迹和候选样本进行搜索与验证实现。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

[fig:teaser](https://images.openai.com/static-rsc-4/D2InNHoZ1evJNYtOwHNKXrTJwckUZsF-Vf8ru0ekzHTpeoQPksTD6FMxZd8W50TELgpgA_W6NIkpjPK5zr5kqqWXzOGCwSUipVm2UBCGQUWXClCSVlHIzpLFlUtHe9oN-IHrNUjCd7UjKSS3uQGep-Tt5lCAiTidwGuqHtOe-EU?purpose=inline)

[CVPR Poster Scaling Inference Time Compute for Diffusion Models](https://images.openai.com/static-rsc-4/LgPvnVqC5W5O6vYI3PDntVKppe0_StypR1XQ441OEJoLxYEJ_dXyvz-gT5ZM0fuKdSvK1jMqzERVpqTPRqs3g8cpYzOaFbf6GIu8ZjwfeprNZ83mxRatigos_injjI1ol4KRkdpCwl0RV57QNo0Ib-6z4dQ2ppZ3SytJlAVyzZ0?purpose=inline)

[Aakash Kumar Nain - Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](https://images.openai.com/static-rsc-4/AKGXdGteqgMXjp4K_WWZn4skRcohGTpRfaaS9D_z8nboYWwlJFtqxWPUGfAcsyyJZ1mQYqMJzy0AnJB7i8-TDKV9KC3jwi_j_BT76mYwCWBavBDBeZByULcum6Qy65W6SSho3plu_8aGXiKZiHkNMujuT0PluCYsGIKtOh9DYPw?purpose=inline)

4

建议引用图 23～24：Diffusion 的推理计算扩展框架，以及计算预算与生成质量的实验关系。

| 计算扩展方式 | 自回归模型              | Diffusion 模型        |
| ------ | ------------------ | ------------------- |
| 增加串行计算 | 更多 Reasoning Token | 更多去噪计算              |
| 增加并行计算 | 多候选答案              | 多噪声种子与候选样本          |
| 搜索     | 推理路径搜索             | 噪声与去噪轨迹搜索           |
| 验证     | PRM、Verifier       | Reward Model、视觉质量评价 |
| 计算度量   | FLOPs、Token        | FLOPs、NFE           |

这样可以将 LLM 和 Diffusion 的 Inference-Time Scaling 统一到计算预算、候选搜索与质量验证的技术框架中。

### Agentic Scaling：智能体扩展

我建议将原文 TTD-DR 的内容完整移动到本小节。

Agentic Scaling 与 Inference-Time Scaling 有一定重叠，但为了建立明确的章节边界，可以这样定义：

**Inference-Time Scaling 主要扩展单次模型求解过程的计算；Agentic Scaling 主要扩展模型与外部环境持续交互、执行和修正任务的能力。**

#### 从模型内部推理到环境交互

图 25：从模型内部计算扩展到外部环境交互扩展。

![从模型内部计算扩展到外部环境交互扩展](images/agent-loop.png)

这里主要建立四个扩展维度：

| 扩展维度              | 含义                   |
| ----------------- | -------------------- |
| Task Horizon      | 能够持续解决多长、多复杂的任务      |
| Interaction Steps | 可以进行多少轮有效环境交互        |
| Tool Budget       | 搜索、代码执行、数据库、外部服务调用预算 |
| State and Memory  | 长期任务中状态、上下文及经验的管理能力  |

这些内容在第四章会详细展开，因此本节不需要重新介绍 ReAct、Memory、RAG 或 Agent 框架的所有技术。

#### Task Horizon 与长程任务能力

建议重点新增 METR 的研究。

[Measuring AI Ability to Complete Long Tasks / Task-Completion Time Horizons](https://evals.alignment.org/time-horizons/?utm_source=chatgpt.com)。

它不是通过单次回答准确率来评价模型，而是利用人类专家完成任务所需的时间，衡量 AI 系统能够以一定成功率完成什么难度的任务。

[image](https://www.google.com/s2/favicons?domain=https://evals.alignment.org\&sz=32)

METR

[Time Horizon 1.1 - METR](https://images.openai.com/static-rsc-4/0JUgNkWD4eX_006-R32cS9cMIFd0I_98boa7wVGpaXQQBot2jUtAiyi3TPEmjLnuMkbnKtQWS6MwFlwd5Seys0zWELi0nWAjKmjNo4EhogmRFoRpTyAPM5PHRLX3yFe53gwv6xtKD67qxVJKhX6vkCbOcXgDgSxJENxfuEZV9Ng?purpose=inline)

[METR: Measuring AI Ability to Complete Long Tasks — LessWrong](https://images.openai.com/static-rsc-4/T9E0Tx62wX0Ax3tUCYaSBySwWkrqFuWYi6rQ_dmQLHqP9P5N3hdj3kNq5Kkor6SpCxSroJduDGx7ONodMWWuH35b3vwd7VCS6Q8Ner5pXSRarPJ3eDb1J7OvEXE11CaEMJu4-n-GqNL0u2_8j2FSb1EyIJBV9xRv0fEJV0UUPtQ?purpose=inline)

[Measuring Time Horizon using Claude Code and Codex - METR](https://images.openai.com/static-rsc-4/MiSISfyDuNdT_BTyi5fkJrsL3GL1EEz0y64sqz8MWTuxA8cVyrmR05H24VufMRjmX2DRCH3AEVqQkqaNYqnOb-DZExc_0zuyYGH6tjRtP4FlS5TT3ri7R7eO3Tik1B2owMKg6ttyNz1eAk-Nw8vcE58-u3ZUEsQYc0NXz6iW0gM?purpose=inline)

9

建议引用图 26～27：模型任务完成时域的历史变化，以及任务难度与成功率的拟合关系。

这里要特别强调：

- Time Horizon 是以人类完成任务的时间作为任务难度尺度，并不是 Agent 自身实际运行时间。
- 跨模型、跨年份的能力趋势不等于固定模型增加计算预算后的 Scaling 曲线。
- 任务分布、测试环境、Scaffold 都会影响 Time Horizon。

METR 在 2026 年 11 月的能力更新中也进一步讨论了相关能力越来越难测量的问题。因此，建议引用这项研究时同时说明当前测量方法的局限，而不是直接将指数趋势外推到 2028 年。

[image](https://www.google.com/s2/favicons?domain=https://metr.substack.com\&sz=32)

metr.substack.com

#### 环境反馈驱动的计算扩展

这里保留原有 main 中很好的 Google TTD-DR 案例。

[Deep Researcher with Test-Time Diffusion](https://research.google/blog/deep-researcher-with-test-time-diffusion/?utm_source=chatgpt.com)。

[Test-Time Diffusion Deep Researcher: Ushering in a Human-Like AI Research Paradigm | Joshua Berkowitz](https://images.openai.com/static-rsc-4/VM-Fk4YBODzd_7zzqaPC_pCeQTzMBXR9C6hsk1dy4KHXq1t7KI2ZWPPMQRX081E-Ky8Ljxn7b4ZaH00jff3QwYULPCMpugC5hyovy9fh05tbRazxYLyYXYQDQ-iwoWlvnCoaXIuvtXOacMPbKIcDp-LDK-9j7wu7nelz7IXMf04?purpose=inline)

[joshuaberkowitz.us](https://joshuaberkowitz.us/blog/papers-7/test-time-diffusion-deep-researcher-ushering-in-a-human-like-ai-research-paradigm-652?utm_source=chatgpt.com)

建议引用图 28：TTD-DR 的检索增强、报告迭代和流程优化框架。

![TTD-DR 迭代研究计划、检索和报告改写的流程](images/paper-ttd-dr-research-loop.png)

以这篇论文为例，说明 Agent 的计算并不仅仅是生成更长的 Token，而是：

\\[ \text{Plan} \rightarrow\text{Retrieve} \rightarrow\text{Draft} \rightarrow\text{Evaluate} \rightarrow\text{Revise} \\]

在不断与环境交互的过程中，获得新的信息，并据此修改任务执行路径。

这里也可以将具身智能和世界模型融入进来。对于机器人任务，外部交互不是简单的搜索或代码执行，而是 Observation、Action、环境状态变化及新的 Observation。计算预算除了模型推理，还会包括世界模型预测、动作规划和实际环境执行。

#### Agentic Scaling 的收益与限制

可以建立如下任务成本模型：

\\[ C\_{\mathrm{agent}}= \sum\_{i=1}^{H} \left( C\_{\mathrm{model},i} +C\_{\mathrm{tool},i} +C\_{\mathrm{env},i} \right) +C\_{\mathrm{memory}} \\]

其中 \\(H\\) 表示交互 Step 。不同成本项需要先转换到统一口径，例如货币成本、能耗或者等效资源成本。

这里建议不要再单纯强调增加 Agent 的执行轮数，而应该讨论：

随着任务时域扩展，错误如何累积，如何通过验证和回退降低错误传播，以及为什么更长的任务不一定能够通过更多计算解决。

前面涌现能力中的 \\(p^k\\) 仿真可以在这里重新引用，形成前后呼应。

### Multi-Agent Scaling：多智能体扩展

这是第五种扩展范式，也是当前正文需要独立强化的部分。

我认为这里最重要的是避免将 Multi-Agent Scaling 简化为“多个 Agent 比单个 Agent 更聪明”。

真正的研究问题应该是：

**在给定计算预算下，将任务分配给多个具有不同上下文、工具和职责的 Agent，是否能够比单 Agent 更高效地完成任务？**

#### 从计算并行到任务并行

**Sequential Agent**

沿单一任务轨迹持续执行

**Parallel Agents**

分解、并行执行、聚合结果

![串行单 Agent 与中心管理的并行 Agent 分工](images/parallel-agents.png)

Multi-Agent 与传统 Best-of-N 的差异也需要解释。

Best-of-N 通常针对同一个问题采样多个候选答案，而 Multi-Agent 可以让每个 Agent 执行不同的子任务，使用独立上下文、不同工具，甚至不同的模型。

这使得 Scaling 对象从候选答案数量扩展到任务空间和协作结构。

#### 工业界真实案例：Anthropic Research

推荐新增 Anthropic 的技术文章：

[How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system?utm_source=chatgpt.com)。

Anthropic 报告其由 Claude Opus 4 负责统筹、Claude Sonnet 4 担任子 Agent 的系统，在内部研究任务评测中相对于单 Agent Opus 4 提升了 90.2%。与此同时，多 Agent 系统的 Token 使用量约为普通聊天的 15 倍。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

anthropic.com

[A Guide to Context Engineering for LLMs](https://images.openai.com/static-rsc-4/Lb6c7G5_m5y2TpvlBANIuQCMhPhWnXbn6pWN8sv8VAVE4tWnEdmh1Ws2TNVv48x3JmHIuFscwYHpxTgBQCjdwDNAITuNYp3WBaAr0rPxRVlL-AnlShN5hfqXw3AtN5fnQbrO1xBu2nW7gSMWsaYYcWPWdLDTiboLfA1ITwbweOw?purpose=inline)

[blog.bytebytego.com](https://blog.bytebytego.com/p/a-guide-to-context-engineering-for?utm_source=chatgpt.com)

建议引用图 29：Anthropic Research 的 Orchestrator–Worker 架构。

内部研究评测相对提升

**90.2%**

多 Agent 系统对比单 Agent Opus 4

Token 使用量

**约 15×**

多 Agent 系统对比普通聊天

注意，这两个数字的比较基线不同，不能直接将其相除得到所谓的计算效率提升。

这项案例特别适合大模型系统教材，因为它说明了 Multi-Agent 的收益确实存在，但必须结合成本、任务类型和执行结构综合评价。

#### Tool-Use Mixture 与迭代协作

现有 main 中的 TUMIX 案例可以保留。

[TUMIX: Multi-Agent Test-time Scaling with Tool-Use Mixture](https://arxiv.org/abs/2510.01279?utm_source=chatgpt.com)。

[Community Paper Reading - TUMIX: Multi-Agent Test-Time Scaling with Tool-Use Mixture · Zoom · Luma](https://images.openai.com/static-rsc-4/XDBLIF07U_YyaNH3d_69PPgs_JROnOgwiEvZeIgYkhWRHJ_HWYrCS-iQUB1LE0lztXa3BQ2NkIM6z7demKKrnMoWYreb58SXmnuA283-5zC6P2FdRwNWf-0G_fCB34fBsSQGaMPNlsKYu4hmGp_lw8Lhgd2VBoKdXE13hgJ1SQQ?purpose=inline)

[luma.com](https://luma.com/nvgtyc5g?utm_source=chatgpt.com)

建议引用图 30：TUMIX 多 Agent 工具使用、信息共享与迭代优化框架。

![TUMIX 在多轮中组合工具 Agent 并改进答案的流程](images/paper-tumix-tool-agent-loop.png)

这里重点说明三种扩展机制：

- 多样化：不同工具、不同策略、不同上下文扩大任务搜索空间。
- 交互式精炼：Agent 可以参考其他 Agent 的执行结果进行修正。
- 动态终止：通过 Judge 判断是否继续投入计算。

与 Anthropic 的任务分工模式相比，TUMIX 更偏向多个 Agent 的求解策略融合。

这两个案例放在一起，能够让读者理解 Multi-Agent 不只有一种实现模式。

#### 协作拓扑与 Multi-Agent Scaling Law

这是最值得新增的 Multi-Agent 研究。

Google Research、Google DeepMind 等团队的论文：

[Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296?utm_source=chatgpt.com)。

该研究通过 180 种 Agent 配置进行受控实验，对比单 Agent、独立多 Agent、集中式、去中心化以及混合式多 Agent 架构，发现多 Agent 的收益与任务可并行性、协调方式和错误传播密切相关。

[image](https://www.google.com/s2/favicons?domain=https://www.research.google\&sz=32)

Google Research

图 31：五种 Agent 系统的协作拓扑，依据论文研究对象进行简化示意。

![五种 Agent 系统的协作拓扑，依据论文研究对象进行简化示意](images/agent-topologies.png)

[Towards a Science of Scaling Agent Systems — Read with an AI tutor](https://images.openai.com/static-rsc-4/OlgCZ76nnB0QiIob-hggvcYMUH-ZmSMpmfAoQPyuP0wfY62V8ZcUK2Ke4BhUkYaexYf07HcUiwkWX-Es4-aa6-TMMH_m4HGp3yBOlNebY8PXEZGzbVQ93BYwdD3XKwldzVIxYWpXMd8qYVRMdDH3CTUQgLa04YRblxr7JHnLhTU?purpose=inline)

[Towards a science of scaling agent systems: When and why agent systems work](https://images.openai.com/static-rsc-4/56efPSn7WxoMn_bvat8c_kJ5mdJdtXXkTSlmLVFj6XiDzMIlpYdTY4o_ctPVZLp_Gnl4om1tXavtNHdfHyZj9828H6ncvDjPKIbGnUkSsbYS4K1_60DCmxpIHAUKFvmJPzgTP8DNbXJWpmO0tXDTiOzTcNzcMrE4tRo_NLALiPo?purpose=inline)

[谷歌发布智能体Scaling Law：180组实验打破传统炼金术](https://images.openai.com/static-rsc-4/CJNwl9-9deeDBx3N6sBed_fqDzRVDu3ePbcPN7yywj0r4FAZeV9OMRK1WcxYtSzXnLQdZ_GAAw_F9uzBRxbdH0p3QXJi5udDub5NzH29dMtvNGaECmE9HenvraA3sYXJi3WCBcFCCJgP35BEDfnqXmtLhYq88QSO862GycFbjjg?purpose=inline)

7

建议引用图 32～33：不同任务与协作拓扑的性能对比，以及多 Agent 协调开销与错误传播实验。

这是非常适合作为第五种 Scaling 的核心论文，因为它不仅展示了多 Agent 成功的情况，也讨论了多 Agent 扩展失败的条件。

#### Multi-Agent 的计算、通信与协调模型

设有 \\(M\\) 个 Agent，第 \\(i\\) 个 Agent 的执行成本为 \\(C_i\\)，则系统成本可以表示为：

\\[ C\_{\mathrm{multi}}= \sum\_{i=1}^{M} C_i+ C\_{\mathrm{coord}}+ C\_{\mathrm{aggregate}} \\]

在全互联协作拓扑中，潜在的两两通信关系数量为：

\\[ E=\frac{M(M-1)}{2} \\]

而在单个中心节点负责协调的星型拓扑中：

\\[ E=M-1 \\]

这不代表实际通信 Token 数一定按照上述数量增长，但能够解释为什么协作拓扑对于大规模 Agent 系统非常重要。

还可以借用经典的 Amdahl's Law 建立教学仿真，把任务的可并行部分和协调成本放在一起分析。

\\[ T(M)= (1-f)+\frac{f}{M}+ \lambda E(M) \\]

其中 \\(f\\) 是可并行任务比例，\\(\lambda\\) 是每条协调关系带来的归一化时延开销。

#### 仿真：Multi-Agent 的最优扩展数量

[交互算例：简化协调开销下 Agent 数量与任务加速比](images/scaling-lab.html?mode=multi)

原创教学仿真，采用理想并行与简化协调成本假设，只分析时延，不预测真实 Agent 成功率，也不是 Google 论文拟合公式。

这一部分作为第五种 Scaling 的结尾非常合适。读者会发现，增加 Agent 数量与增加 GPU 数量有某些类似之处：都需要考虑任务可并行性、通信成本、负载均衡和同步开销。

但 Agent 之间还有语义协调、错误传播等传统计算系统没有的复杂问题。

## 贯穿参考模型的统一实验设计

这一节不需要像后面的模型架构、训练系统和推理系统章节一样进行特别复杂的仿真。但是五种 Scaling 应该尽可能使用统一的参考模型与实验口径。

建议固定：

参考模型 A

**LLMSys-50B**

Dense Transformer

总参数：50B

激活参数：50B

参考模型 B

**LLMSys-500B-A40**

MoE Transformer

总参数：500B

激活参数：40B

围绕两个模型建立五组实验，而不是只计算预训练 FLOPs。

| Scaling 范式     | 实验变量                 | 固定条件       | 输出结果         |
| -------------- | -------------------- | ---------- | ------------ |
| Pre-Training   | 参数规模、数据量             | 总训练 FLOPs  | IsoFLOP、Loss |
| Post-Training  | Prompt 数量、Rollout 数量 | RL Compute | 有效轨迹、计算分布    |
| Inference-Time | Thinking Token、候选数量  | 推理预算或 SLO  | 成功率、计算成本     |
| Agentic        | 执行 Step 、工具预算            | 任务与环境      | 任务成功率、时延     |
| Multi-Agent    | Agent 数量、拓扑          | 任务与总预算     | 并行收益、协调成本    |

其中没有实际训练或任务评测结果的部分，应该使用参数化仿真，不能给两个假想参考模型虚构 Accuracy、Reward 或任务成功率。

### 五种 Scaling 的资源关系

图 34：五种 Scaling 在模型生命周期中的关系，推理、Agentic 与 Multi-Agent 可以组合使用。

![五种 Scaling 在模型生命周期中的关系，推理、Agentic 与 Multi-Agent 可以组合使用](images/scaling-lifecycle.png)

最终应该让读者意识到，大模型系统的优化目标正在从单纯训练出一个更大的模型，转向在整个模型生命周期内优化计算资源与智能产出之间的关系。

## 原有 Main 的内容迁移与修改建议

你原有的 main 不是要推倒重写，而是需要进行结构重组。

| 原有内容                     | 修改方式                | 新位置            |
| ------------------------ | ------------------- | -------------- |
| Next Token Prediction    | 压缩基础介绍              | Scaling 的发展与演进 |
| Kaplan 三种幂律              | 完整保留                | Pre-Training   |
| 模型与数据相互制约                | 完整保留                | Pre-Training   |
| Critical Batch Size      | 适当压缩                | Pre-Training   |
| Learning Rate 与 Step Law | 保留核心实验图             | Pre-Training   |
| 上下文长度与位置 Loss            | 压缩或迁移               | 第二章            |
| 数据分布偏移                   | 保留核心结论              | Pre-Training   |
| Chinchilla 三种拟合方法        | 完整保留，增加推导           | Pre-Training   |
| Emergent Abilities       | 保留，补充反方研究           | Pre-Training   |
| CoT                      | 保留                  | Inference-Time |
| PRM Search               | 保留主要机制和图            | Inference-Time |
| DeepSeek-R1-Zero         | 迁移并补充 RL Scaling 研究 | Post-Training  |
| GRPO 算法过程                | 压缩，引用第三章            | Post-Training  |
| Reward Model 分类          | 压缩，引用第三章            | Inference-Time |
| DeepSeek-GRM、SPCT        | 保留关键原理与实验图          | Inference-Time |
| TTD-DR                   | 保留并独立展开             | Agentic        |
| TUMIX                    | 保留并对比真实系统           | Multi-Agent    |

此外，原文有几个表述需要直接修正。

| 原有表述                     | 修正建议                                     |
| ------------------------ | ---------------------------------------- |
| Scaling Law 给出的答案是堆资源    | 在一定条件下，通过扩大并合理配置资源，可以获得可预测的性能改善          |
| 模型最终选择概率最高的 Token        | 模型输出概率分布，生成策略决定采用贪心选择还是采样等方法             |
| Loss 越低，预测准确性越高          | Loss 衡量概率预测质量，不与准确率严格一一对应                |
| 模型结构对性能影响非常轻微            | 限定为 Kaplan 特定 Dense Transformer 实验范围内的结论 |
| 模型突破临界点必然产生涌现            | 部分任务呈现能力跃迁，但评价指标也可能造成表观涌现                |
| Chinchilla 参数与数据同比扩展才是最优 | 在其特定训练条件和计算目标下，近似同比扩展具有计算最优性             |
| PRM 搜索必须使用逐步累积得分         | PRM 的聚合与搜索策略有多种实现，累积评分只是其中一种             |
| 增加 Agent 数量能够提升能力        | 收益取决于任务可并行性、模型能力、协作结构与计算预算               |

## 建议新增的核心论文与图片

这一节作为全书开篇的重要理论章节，我建议尽可能使用原始论文的实验曲线，而不是大量生成概念性插图。

下面是优先级最高的新增资料。

| 研究方向                  | 论文或技术报告                                                                                                                                                                                    | 建议引用内容            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------- |
| MoE Scaling           | [Unified Scaling Laws for Routed Language Models](https://proceedings.mlr.press/v162/clark22a.html?utm_source=chatgpt.com)，2022                                                            | 专家数量与模型规模 Scaling |
| Diffusion Scaling     | [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748?utm_source=chatgpt.com)，2022                                                                                | 计算量与 FID          |
| 涌现争议                  | [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004?utm_source=chatgpt.com)，2023                                                                  | 连续与非连续评测指标        |
| 多模态 Scaling           | [Scaling Laws for Generative Mixed-Modal Language Models](https://proceedings.mlr.press/v202/aghajanyan23a.html?utm_source=chatgpt.com)，2023                                               | 模态间协同与竞争          |
| 生命周期 Scaling          | [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448?utm_source=chatgpt.com)，2024                                                                                                  | 训练与推理成本权衡         |
| Reasoning Scaling     | [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/?utm_source=chatgpt.com)，2024                                                                         | 训练与推理计算扩展         |
| Data Scaling          | [Scaling Laws for Optimal Data Mixtures](https://proceedings.neurips.cc/paper_files/paper/2025/hash/bc1d640f841f752c689aae20b31198c1-Abstract-Conference.html?utm_source=chatgpt.com)，2025 | 不同数据配比的 Scaling   |
| Diffusion 推理扩展        | [Inference-Time Scaling for Diffusion Models](https://arxiv.org/abs/2501.09732?utm_source=chatgpt.com)，2025                                                                                | NFE 与搜索质量         |
| Agentic Scaling       | [METR Time Horizons](https://evals.alignment.org/time-horizons/?utm_source=chatgpt.com)，2025—2026                                                                                          | 长程任务时域            |
| Multi-Agent 系统        | [Anthropic Research](https://www.anthropic.com/research/multi-agent-research-system?utm_source=chatgpt.com)，2025                                                                           | 工业界真实架构与成本        |
| RL Scaling            | [The Art of Scaling Reinforcement Learning Compute for LLMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ea88aca02640cca54c1231db8cacdd-Abstract-Conference.html)，ICLR 2026                                                            | RL 计算扩展           |
| RL Compute Allocation | [IsoCompute Playbook](https://proceedings.mlr.press/v306/cheng26n.html?utm_source=chatgpt.com)，ICML 2026                                                                                   | 固定预算的采样配置         |
| RL Scaling            | [Scaling Behaviors of LLM Reinforcement Learning Post-Training](https://aclanthology.org/2026.acl-long.1444/)，ACL 2026                                                          | 模型、数据、计算关系        |
| Agent 协作 Scaling      | [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296?utm_source=chatgpt.com)，2025                                                                                 | 协作拓扑与任务适应性        |
| 多模态 Scaling           | [Scaling Laws for Multimodal Data Mixtures](https://arxiv.org/abs/2610.14423?utm_source=chatgpt.com)，2026                                                                                  | 文本、视觉、音频的数据与模型配比  |

特别是最后一篇 2026 年 10 月的预印本，讨论了文本、视觉和音频在 MoE 架构下可能具有不同的计算最优配置。这是对传统单模态 Scaling Law 很有价值的扩展，但目前仍应作为较新的研究证据，而非已经确立的通用定律。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

### 图片组织原则

虽然上面规划了 34 个图示位置，但是最终正文不一定需要全部使用。建议筛选和合并至约 25～30 张。

论文原始实验曲线

60%

论文机制与架构图

20%

原创技术关系示意图

10%

可复现数学仿真图

10%

建议图片组成比例，并非严格要求。

正式撰写时，论文图应从原始论文或作者官方页面获取，核对 Figure 编号、坐标轴、图注、实验条件与版权许可。本次展示的论文图片是用于选图的检索参考，并未逐张核验原始 PDF 的图号和图片一致性，不能直接视为最终出版图源。

## 与其他章节的边界

为了避免 1.1 变成整本书的知识点集合，这一节需要严格限制技术展开的深度。

| 关联章节          | 1.1 主要介绍                      | 后续章节详细介绍                 |
| ------------- | ----------------------------- | ------------------------ |
| 1.2 大模型系统架构 (DONE)   | Scaling 对计算资源的需求              | 芯片、互联、超节点、集群、系统软件        |
| 1.3 大模型计算范式 | 五种 Scaling 的计算形态              | 实际执行流程、资源池与执行组织          |
| 1.4 大模型性能建模 | Scaling 实验中的评价目标              | 指标体系、系统性能建模              |
| 1.5 参考大模型 (DONE)     | 两类模型的规模对比                     | 模型配置与完整参数校验              |
| 第二章 模型架构      | Dense、MoE、Diffusion Scaling   | 模型结构与计算原理                |
| 第三章 后训练       | RL Compute Scaling            | SFT、GRPO、RLVR、Agentic RL |
| 第四章 Agent     | Agentic 与 Multi-Agent Scaling | 规划、记忆、工具、协作、RSI          |
| 第五章 数据        | 数据量与数据配比 Scaling              | 数据管道、组织、蒸馏               |
| 第六章 模型评测      | Loss、Reward、Success Rate      | 完整模型能力评测体系               |

**本节负责回答为什么扩展、扩展什么、扩展多少以及扩展的收益与边界；后续章节负责回答具体如何实现这些扩展。**

## REFERENCE 资料与阅读定位

- **技术资料** [medium.com](<https://medium.com/mlworks/scaling-law-of-language-models-e68390326ea4?utm_source=chatgpt.com>) — 对应原文「Pre-Training Scaling：预训练扩展」中的相关机制或论述。

- **原始论文** [Unified Scaling Laws for Routed Language Models](<https://proceedings.mlr.press/v162/clark22a.html?utm_source=chatgpt.com>) — 该研究针对不同路由网络、专家数量和基础模型规模建立了稀疏模型的 Scaling 关系。

- **技术资料** [36kr.com](<https://www.36kr.com/p/2863164402174593?utm_source=chatgpt.com>) — 对应原文「交互仿真：固定算力下的最优模型规模」中的相关机制或论述。

- **原始论文** [Scalable Diffusion Models with Transformers](<https://arxiv.org/abs/2212.09748?utm_source=chatgpt.com>) — 对应原文「从 LLM 到多模态与生成模型」中的相关机制或论述。

- **技术资料** [mad-sg.github.io](<https://mad-sg.github.io/generative-ai-start-to-surrender/book/chapter7_diffusion/DiT/?utm_source=chatgpt.com>) — 对应原文「从 LLM 到多模态与生成模型」中的相关机制或论述。

- **原始论文** [Emergent Abilities of Large Language Models](<https://arxiv.org/abs/2206.07682?utm_source=chatgpt.com>) — ，还应引入 Stanford 的研究 Are Emergent Abilities of Large Language Models a Mirage?。

- **原始论文** [Are Emergent Abilities of Large Language Models a Mirage?](<https://arxiv.org/abs/2304.15004?utm_source=chatgpt.com>) — 对应原文「Scaling Law 与涌现能力」中的相关机制或论述。

- **原始论文** [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](<https://proceedings.mlr.press/v235/sardana24a.html?utm_source=chatgpt.com>) — 将推理成本纳入了 Scaling Law 的优化目标。

- **技术资料** [aimodels.fyi](<https://www.aimodels.fyi/papers/arxiv/beyond-chinchilla-optimal-accounting-inference-language-model?utm_source=chatgpt.com>) — 对应原文「Beyond Chinchilla：从训练最优到生命周期最优」中的相关机制或论述。

- **官方研究文章** [OpenAI，Learning to Reason with LLMs（2024）](<https://openai.com/index/learning-to-reason-with-llms/>) — 开头的训练时/测试时计算图及 Evals 部分。读训练时与测试时两条计算曲线的图注及任务范围，区分基础模型预训练、后训练优化和单次解题预算。

- **原始论文** [The Art of Scaling Reinforcement Learning Compute for LLMs — ScaleRL](<https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ea88aca02640cca54c1231db8cacdd-Abstract-Conference.html>) — ICLR 2026。核对图 1 的 GPU 小时外推口径与式 (1) 的验证性能拟合。

- **技术资料** [llmwatch.com](<https://www.llmwatch.com/p/papers-you-should-know-about?utm_source=chatgpt.com>) — 对应原文「RL Scaling Law 与最优 Rollout 配置」中的相关机制或论述。

- **原始论文** [Scaling Behaviors of LLM Reinforcement Learning Post-Training](<https://aclanthology.org/2026.acl-long.1444/>) — ACL 2026。§3.1–3.4，模型规模、独立样本数、总题目访问量与重复因子。

- **原始论文** [IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL](<https://proceedings.mlr.press/v306/cheng26n.html?utm_source=chatgpt.com>) — 原文对应：固定采样计算预算下的 Rollout 资源配置。

- **原始论文** [Snell 等，Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters（ICLR 2025）](<https://arxiv.org/html/2408.03314#S5>) — §5–7 与图 1，分别核对过程奖励搜索、迭代修订和题目难度分组，区分测试时计算与预训练计算的比较口径。

- **原始论文** [Inference-Time Scaling for Generalist Reward Modeling](<https://arxiv.org/abs/2504.02495?utm_source=chatgpt.com>) — 对应原文「生成模型与验证模型的双重 Scaling」中的相关机制或论述。

- **原始论文** [Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](<https://arxiv.org/abs/2501.09732?utm_source=chatgpt.com>) — ，CVPR 2025。

- **技术资料** [Test-Time Scaling of Diffusion Models via Noise Trajectory Search](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/7e62167d35d1e830fd6afe5c899ed124-Abstract-Conference.html?utm_source=chatgpt.com>) — ，NeurIPS 2025。

- **技术资料** [Measuring AI Ability to Complete Long Tasks / Task-Completion Time Horizons](<https://evals.alignment.org/time-horizons/?utm_source=chatgpt.com>) — 对应原文「Task Horizon 与长程任务能力」中的相关机制或论述。

- **技术资料** [Deep Researcher with Test-Time Diffusion](<https://research.google/blog/deep-researcher-with-test-time-diffusion/?utm_source=chatgpt.com>) — 对应原文「环境反馈驱动的计算扩展」中的相关机制或论述。

- **技术资料** [joshuaberkowitz.us](<https://joshuaberkowitz.us/blog/papers-7/test-time-diffusion-deep-researcher-ushering-in-a-human-like-ai-research-paradigm-652?utm_source=chatgpt.com>) — 对应原文「环境反馈驱动的计算扩展」中的相关机制或论述。

- **官方技术资料** [How we built our multi-agent research system](<https://www.anthropic.com/research/multi-agent-research-system?utm_source=chatgpt.com>) — 对应原文「工业界真实案例：Anthropic Research」中的相关机制或论述。

- **技术资料** [blog.bytebytego.com](<https://blog.bytebytego.com/p/a-guide-to-context-engineering-for?utm_source=chatgpt.com>) — 对应原文「工业界真实案例：Anthropic Research」中的相关机制或论述。

- **原始论文** [TUMIX: Multi-Agent Test-time Scaling with Tool-Use Mixture](<https://arxiv.org/abs/2510.01279?utm_source=chatgpt.com>) — 对应原文「Tool-Use Mixture 与迭代协作」中的相关机制或论述。

- **技术资料** [luma.com](<https://luma.com/nvgtyc5g?utm_source=chatgpt.com>) — 对应原文「Tool-Use Mixture 与迭代协作」中的相关机制或论述。

- **原始论文** [Towards a Science of Scaling Agent Systems（2025）](<https://arxiv.org/html/2512.08296>) — 「Scaling Laws and Coordination Mechanisms」和「Communication vs. Coordination」。查拓扑、基准任务和协调开销的对照实验，区分增加 Agent 数、额外计算与组织方式改变带来的影响。

- **原始论文** [Scaling Laws for Generative Mixed-Modal Language Models](<https://proceedings.mlr.press/v202/aghajanyan23a.html?utm_source=chatgpt.com>) — 原文对应：多模态 Scaling；模态间协同与竞争。

- **原始论文** [Beyond Chinchilla-Optimal](<https://arxiv.org/abs/2401.00448?utm_source=chatgpt.com>) — 原文对应：生命周期 Scaling；训练与推理成本权衡。

- **技术资料** [Scaling Laws for Optimal Data Mixtures](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/bc1d640f841f752c689aae20b31198c1-Abstract-Conference.html?utm_source=chatgpt.com>) — 原文对应：Data Scaling；不同数据配比的 Scaling。

- **原始论文** [Scaling Laws for Multimodal Data Mixtures](<https://arxiv.org/abs/2610.14423?utm_source=chatgpt.com>) — 原文对应：多模态 Scaling；文本、视觉、音频的数据与模型配比。

- **原始论文** [Hoffmann 等，Training Compute-Optimal Large Language Models（NeurIPS 2022）](<https://arxiv.org/pdf/2203.15556#page=5>) — §3.1–3.3 和图 2–4，对照训练曲线包络、固定 FLOPs 扫描和联合损失拟合，核对实验区间和 FLOPs 定义。

- **原始论文** [METR，Measuring AI Ability to Complete Long Software Tasks（2025）](<https://arxiv.org/html/2503.14499>) — §3.1、图 2。定位 time horizon 的定义，核对人类完成时长、自主成功率阈值和任务集组成；用于 Agentic Scaling 的测量口径。

- **原文图源** [🚀Scaling Law Of Language Models. More data, bigger model, more compute… | by Mayur Jain | MLWorks | Feb, 2026 | Medium](<https://images.openai.com/static-rsc-4/RQ447H6deUJozV6XA3164cP00rrygc34x6JQT2qcAMaCyrmdWL_3xnKX_NJ9PNjagXaYdxTfnCjqL_1rLiHoPC1xODEQs9EiZqY5cPwo6FjCJPvgCZe89AXdptD860io7F485xaviigJVbyxRnr3ZEBFPLSeQ2m4P7fs40cbOU8?purpose=inline>) — 原文「Pre-Training Scaling：预训练扩展」中的图源或展示入口。

- **原文图源** [Chinchilla Scaling Laws (Paper Notes) | Rylan Schaeffer](<https://images.openai.com/static-rsc-4/5KSkSsm2qoBMMFK4QdK6KRFIzFXuz8EjJNgr6uPlKiegW3lDFvSeVktWxZrVzMiANo2c4W9izb9bQvlyg9C69EHK3JGDusmEWRs3LfUo_achgGlcRf5DN7d4sqLrJ9ngNVsBUYlVdTHE6Un2IJAb8LOE1YMqEL4uThcEfOwjc5U?purpose=inline>) — 原文「Pre-Training Scaling：预训练扩展」中的图源或展示入口。

- **原文图源** [大模型(二): DeepMind 的 Scaling Laws 有什么不同?](<https://images.openai.com/static-rsc-4/VILTMIAjSy_GhIEuA0j2f8WxMmCETdDw09iNMGC53QDfzLDvLuUXZ7iig-IOdMR1NSYLqnym0uySC6toi0PNG07vkjFq7aj7YAZz4McGmPNpC3q6rCebzGzBhPPNzM9QuFZiTlH-S8qpPQ089f_LbNjOaYETUSoVA0Wg5pefH4o?purpose=inline>) — 原文「Pre-Training Scaling：预训练扩展」中的图源或展示入口。

- **原文图源** [Training Compute-Optimal Large Language Models: DeepMind’s 70B Parameter Chinchilla Outperforms 530B Parameter Megatron-Turing | Synced](<https://images.openai.com/static-rsc-4/5nXNG6su7bRV61WjfLcWDdsM6yKEyNCA4fEqGrYZombFOh6O4RkKwpPzuTMCndSiRaHawXw6S-7kytKtieJ1flM8c_khrg_XiXTF1l-gbSxp9WOD7JItfsJdSLkyF5FKX2sdRuBkYqgYHf2gswMO4icS7GoR1_NxtwduektNif0?purpose=inline>) — 原文「Pre-Training Scaling：预训练扩展」中的图源或展示入口。

- **原文图标链接** [站点图标：https://proceedings.mlr.press](<https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32>) — 原文「交互仿真：固定算力下的最优模型规模」中的图源或展示入口。

- **原文图源** [MoE也有Scaling Law，「百万专家」利用率近100%，DeepMind华人挑战MoE极限-36氪](<https://images.openai.com/static-rsc-4/DwX95RV8Xo32ZTdzePIf-CWOB-ErO_Ba2K7bp_XKPyCvcw-mCa_wDfGKsikonS7j-M17pzLErUpYwiMz2DFB2MVy9ov9YTVH_bY4S-x_Ga-QY4tHWMiVoPbPpId5HqdN-RR3RY4DF6p6pA19Efa0KsB9XOpDNKibaxW1xZLa-ao?purpose=inline>) — 原文「交互仿真：固定算力下的最优模型规模」中的图源或展示入口。

- **原文图源** [Scalable Diffusion Models with Transformers (DiT) - Generative AI: From Start to Surrender](<https://images.openai.com/static-rsc-4/2DF_9jLlSL913y5i62AnETXQWYpCIeh0VUeWwkJpMK25-KXhoET05TxjSNlt42LPl-sYmjhjMzQbG4OXD-byfXUDIK1TRYftS08hoXinSOKU-46cNQNKSWdAM4TaAyYDSldnvlTEf79LE4X4_vkcZ3eejyT7BM5TQPyvKoNHebo?purpose=inline>) — 原文「从 LLM 到多模态与生成模型」中的图源或展示入口。

- **原文图标链接** [站点图标：https://papers.neurips.cc](<https://www.google.com/s2/favicons?domain=https://papers.neurips.cc&sz=32>) — 原文「Scaling Law 与涌现能力」中的图源或展示入口。

- **原文图源** [马维英｜AI for Science-清华大学智能产业研究院](<https://images.openai.com/static-rsc-4/LZGHpifLjRSyPsfX1qeEKnlvlIX2XNjD7XZwn-BcC8BuqZRwWxkhj7oFymDzTsSvuuQF0WqeGyvus-6hOgOoUNHGFLrBMth3QqK16Tl2Qk-dXcZj_D5uH1LFInxVVlzfLqbgKgI7C_xybqW1W2HUsKMLVKnn-eqgtr1hL_BukoM?purpose=inline>) — 原文「Scaling Law 与涌现能力」中的图源或展示入口。

- **原文图源** [Are Emergent Abilities of Large Language Models a Mirage? | Rylan Schaeffer](<https://images.openai.com/static-rsc-4/Vh8UXa8AnnkPRyjIZPgqj1G9f3jWAAM7tojUy1Ta4PxTWMOcbENgmIfsZDm-8IyvPUh-bDZdc_ktLTb1fUxOTqmxq0-mPfNrg4w7iCUvs_s5Gh4uaxA0sZpYT2pe7MrPl-GXoLkQd09KjXci4N5dEzXFQXb-1PQmI7bty2k-xFg?purpose=inline>) — 原文「Scaling Law 与涌现能力」中的图源或展示入口。

- **原文图源** [AI's most puzzling aspect has just been challenged](<https://images.openai.com/static-rsc-4/ZEgWfZbiwcpBWmhTV3gxLben1mTwUl__WCKt1pbzP6z_akVMP_QAuR0ONWrpIdhfcwAf82TkhAw7ZIU-k_85QSCF3j18_i_xXN8Q0HHqvcycMPQ_VXZl417dPJHgBWqVrzewmtBPE1ri8DC6N2z7AMeukNDznBtGGq9FoQum230?purpose=inline>) — 原文「Scaling Law 与涌现能力」中的图源或展示入口。

- **原文图源** [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws | AI Research Paper Details](<https://images.openai.com/static-rsc-4/K2kRWodN5QsuVAW6CfE5FD2j6us1ud1PSeIGenqnIHksiDmO24Y7rkZ73SrMnlV_JLx9M7agFxhXCKeqadvk3Rn4nc5CIg_n0Frg8Odm__thUoHDJKXL6TcSERkQ3I7_pgWVA2K06_D8fIIUUDb08PkjVuSfnM089ZsUdMkCCZs?purpose=inline>) — 原文「Beyond Chinchilla：从训练最优到生命周期最优」中的图源或展示入口。

- **同一资料的原文链接** [Learning to reason with LLMs](<https://openai.com/index/learning-to-reason-with-llms/?utm_source=chatgpt.com>) — 原文所列的同一资料入口。

- **原文图标链接** [站点图标：https://openai.com](<https://www.google.com/s2/favicons?domain=https://openai.com&sz=32>) — 原文「从预训练 Loss 到后训练能力」中的图源或展示入口。

- **原文图源** [The Illustrated DeepSeek-R1 - by Jay Alammar](<https://images.openai.com/static-rsc-4/gP8Ktxy9oDp3vGCFh617NiFlRqn_xZDdJsZFmAXFzHPok6tZXPvfXFF5tf5JEj5AuO944kej8fcIXHnAjT7ZbvBGTlGODxuUU_q8RW2DV-k0e3lRVZLvfbnmJGKJUWmKhOxMBPbbmiwO06oJWPOZuf2NKHZYkM14lHasYB1A8K4?purpose=inline>) — 原文「强化学习的计算扩展」中的图源或展示入口。

- **原文图源** [Yet Another DeepSeek Overview - Tamanna Hossain-Kay](<https://images.openai.com/static-rsc-4/3ZbS-oz5eONDvfNguPGyYhgUQJIMQwn2GkukJ2fZaMEXcd_Owd4jMIlufmqCpAlHMtT7B1bidBUwFOrZ1KPjiE_YsGgUBqaCTpo2fbvLkgtaV-jV14qSTmwn2NZE5IpJRNePxeHMdgYmGI-BWTLIUEwIj6pBH9EyDREzwbMtu3E?purpose=inline>) — 原文「强化学习的计算扩展」中的图源或展示入口。

- **原文图标链接** [站点图标：https://proceedings.iclr.cc](<https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc&sz=32>) — 原文「RL Scaling Law 与最优 Rollout 配置」中的图源或展示入口。

- **原文图源** [Papers You Should Know About - LLM Watch](<https://images.openai.com/static-rsc-4/Os3wQQqdkIifedRhKO0imiwjBlCs13hDJ2F_i3IkZSq9aWZ352ojnjLEtXylX53Y9owwPRyPGKuuYs3U8qkLhnjwFR3QbLr6MhOZPYS4jgVzd-yK9E8yXvRX7BZvcSo-r1tbPGEfVoDUMAYSjSYbclXB-IqdyEJg0lZB1Fqh8bc?purpose=inline>) — 原文「RL Scaling Law 与最优 Rollout 配置」中的图源或展示入口。

- **原文图标链接** [站点图标：https://aclanthology.org](<https://www.google.com/s2/favicons?domain=https://aclanthology.org&sz=32>) — 原文「RL Scaling Law 与最优 Rollout 配置」中的图源或展示入口。

- **同一资料的原文链接** [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](<https://arxiv.org/abs/2408.03314?utm_source=chatgpt.com>) — 原文所列的同一资料入口。

- **原文图源** [Lilian Weng 最新万字长文：从 CoT 到 Aha Moment，揭秘大模型「思考」的奥秘！\_lilian weng blog-CSDN博客](<https://images.openai.com/static-rsc-4/0wJ9n_ofX3zIX62a8goD4ezTPS9LxonPJJxhdswNqPyu-fFC2HDeOjpnjEotbl6nyqSn2HOsRnfdbIGHonAaX6nHrPXNIRaIPexXg-LvWPZw83BCpw2lf2-f5y6Nt6XpSuacn-OE0uGF1Et0zh1l_epOvdPQpkg9EoqZIARYp0k?purpose=inline>) — 原文「Test-Time Compute 的最优分配」中的图源或展示入口。

- **原文图源** [August Papers: Hallucinations, Quantisations and Test-Time Computations - Graphcore Research](<https://images.openai.com/static-rsc-4/k-T5oTUxBK6VxhLeS5dZIAQsHaxbUhdJb7UGEhrG4n5xdmtJ5CrR4yNcCFjxqPHyfM4nDnhm8S-EgraPkGT7HwomTJRoFePuVSuGWClzDn6s4k54u0QcZUMSUqsLkbf72E2J4h9O0zU5SP8G5gheY5RaxGPdsvs7AOQAbANCUhE?purpose=inline>) — 原文「Test-Time Compute 的最优分配」中的图源或展示入口。

- **原文图源** [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | Clio AI Insights](<https://images.openai.com/static-rsc-4/GHKefdxEhHWsew8aK0nO7bKkF3WkSdvM8VW5tBdUVteug2juqiEpcvx_wN-vXkrI9cO8FepFZ-gl1ZbUZC9ONk1y6xaaEvkmsprDIzmTBfzU6nQOIAyxO-FuQKKMYCW9eadUgQN79_gDjj7Mt8s_4qzCy-Yo0RBDYfg2e26jMgE?purpose=inline>) — 原文「Test-Time Compute 的最优分配」中的图源或展示入口。

- **原文图源** [Inference-Time Scaling for Generalist Reward Modeling - Graphcore Research Blog](<https://images.openai.com/static-rsc-4/uPSwwDEHIrIuWxW9k87qnmMti97_9aK9gU3DCkHMJqypSn1ZR_ndiI-TZIv_cNq7Q5fR4G9efiz-Ei86fW-MwLOXsIVVPD7g-lznSU9X9bYIA2GDglmkp8iLKGk_hlWqTzke1VFFSLIfA11NKw98PYPdS4KV4hWZI27MrzBmS-w?purpose=inline>) — 原文「生成模型与验证模型的双重 Scaling」中的图源或展示入口。

- **原文图源** [DeepSeek-GRM：Inferene-time Scaling 的 Generalist Reward Model(通用奖励模型) | chaofa用代码打点酱油](<https://images.openai.com/static-rsc-4/cPMc_o-TtCHKD72hmI_1nrWh5N1SC7X6YhTBBuwb_xCCuxh8VL-J53BIM6Fw8A6eF437Zhuy8njqSvn-ejwLiXB3XuWBZUf6bCeqgFqb8j6Jvh-L1psTHkUe0MxnDQFG4cDLX4hUoV0DRTe6kuZE8YzkLaA2MXFMu69aj5nnP3U?purpose=inline>) — 原文「生成模型与验证模型的双重 Scaling」中的图源或展示入口。

- **原文图源** [DeepSeekが推論時スケーリングの新手法「SPCT」と新モデル「DeepSeek-GRM」を発表―LLM自身で「評価原則」と「批評」を生成し出力の成否を判断 | Ledge.ai](<https://images.openai.com/static-rsc-4/WV9YYfSHmL5ngbuv1H3qLff3cvUW3yaNeUpgbFsEJOmf6NwaHCRs3lL6QTDwGOV81jV8OE7vO1nY04fn3Ssg5IrPliv9jmHCCW61ClV9FFhXFsGdZG0zp8MWRY4_cL9QSv3zfB2z9yCntC5NdxPmFyCXLHxcBrp9ZOtvvp0FX28?purpose=inline>) — 原文「生成模型与验证模型的双重 Scaling」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「Diffusion 模型的 Inference-Time Scaling」中的图源或展示入口。

- **原文图源** [fig:teaser](<https://images.openai.com/static-rsc-4/D2InNHoZ1evJNYtOwHNKXrTJwckUZsF-Vf8ru0ekzHTpeoQPksTD6FMxZd8W50TELgpgA_W6NIkpjPK5zr5kqqWXzOGCwSUipVm2UBCGQUWXClCSVlHIzpLFlUtHe9oN-IHrNUjCd7UjKSS3uQGep-Tt5lCAiTidwGuqHtOe-EU?purpose=inline>) — 原文「Diffusion 模型的 Inference-Time Scaling」中的图源或展示入口。

- **原文图源** [CVPR Poster Scaling Inference Time Compute for Diffusion Models](<https://images.openai.com/static-rsc-4/LgPvnVqC5W5O6vYI3PDntVKppe0_StypR1XQ441OEJoLxYEJ_dXyvz-gT5ZM0fuKdSvK1jMqzERVpqTPRqs3g8cpYzOaFbf6GIu8ZjwfeprNZ83mxRatigos_injjI1ol4KRkdpCwl0RV57QNo0Ib-6z4dQ2ppZ3SytJlAVyzZ0?purpose=inline>) — 原文「Diffusion 模型的 Inference-Time Scaling」中的图源或展示入口。

- **原文图源** [Aakash Kumar Nain - Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](<https://images.openai.com/static-rsc-4/AKGXdGteqgMXjp4K_WWZn4skRcohGTpRfaaS9D_z8nboYWwlJFtqxWPUGfAcsyyJZ1mQYqMJzy0AnJB7i8-TDKV9KC3jwi_j_BT76mYwCWBavBDBeZByULcum6Qy65W6SSho3plu_8aGXiKZiHkNMujuT0PluCYsGIKtOh9DYPw?purpose=inline>) — 原文「Diffusion 模型的 Inference-Time Scaling」中的图源或展示入口。

- **原文图标链接** [站点图标：https://evals.alignment.org](<https://www.google.com/s2/favicons?domain=https://evals.alignment.org&sz=32>) — 原文「Task Horizon 与长程任务能力」中的图源或展示入口。

- **原文图源** [Time Horizon 1.1 - METR](<https://images.openai.com/static-rsc-4/0JUgNkWD4eX_006-R32cS9cMIFd0I_98boa7wVGpaXQQBot2jUtAiyi3TPEmjLnuMkbnKtQWS6MwFlwd5Seys0zWELi0nWAjKmjNo4EhogmRFoRpTyAPM5PHRLX3yFe53gwv6xtKD67qxVJKhX6vkCbOcXgDgSxJENxfuEZV9Ng?purpose=inline>) — 原文「Task Horizon 与长程任务能力」中的图源或展示入口。

- **原文图源** [METR: Measuring AI Ability to Complete Long Tasks — LessWrong](<https://images.openai.com/static-rsc-4/T9E0Tx62wX0Ax3tUCYaSBySwWkrqFuWYi6rQ_dmQLHqP9P5N3hdj3kNq5Kkor6SpCxSroJduDGx7ONodMWWuH35b3vwd7VCS6Q8Ner5pXSRarPJ3eDb1J7OvEXE11CaEMJu4-n-GqNL0u2_8j2FSb1EyIJBV9xRv0fEJV0UUPtQ?purpose=inline>) — 原文「Task Horizon 与长程任务能力」中的图源或展示入口。

- **原文图源** [Measuring Time Horizon using Claude Code and Codex - METR](<https://images.openai.com/static-rsc-4/MiSISfyDuNdT_BTyi5fkJrsL3GL1EEz0y64sqz8MWTuxA8cVyrmR05H24VufMRjmX2DRCH3AEVqQkqaNYqnOb-DZExc_0zuyYGH6tjRtP4FlS5TT3ri7R7eO3Tik1B2owMKg6ttyNz1eAk-Nw8vcE58-u3ZUEsQYc0NXz6iW0gM?purpose=inline>) — 原文「Task Horizon 与长程任务能力」中的图源或展示入口。

- **原文图标链接** [站点图标：https://metr.substack.com](<https://www.google.com/s2/favicons?domain=https://metr.substack.com&sz=32>) — 原文「Task Horizon 与长程任务能力」中的图源或展示入口。

- **原文图源** [Test-Time Diffusion Deep Researcher: Ushering in a Human-Like AI Research Paradigm | Joshua Berkowitz](<https://images.openai.com/static-rsc-4/VM-Fk4YBODzd_7zzqaPC_pCeQTzMBXR9C6hsk1dy4KHXq1t7KI2ZWPPMQRX081E-Ky8Ljxn7b4ZaH00jff3QwYULPCMpugC5hyovy9fh05tbRazxYLyYXYQDQ-iwoWlvnCoaXIuvtXOacMPbKIcDp-LDK-9j7wu7nelz7IXMf04?purpose=inline>) — 原文「环境反馈驱动的计算扩展」中的图源或展示入口。

- **原文图标链接** [站点图标：https://www.anthropic.com](<https://www.google.com/s2/favicons?domain=https://www.anthropic.com&sz=32>) — 原文「工业界真实案例：Anthropic Research」中的图源或展示入口。

- **原文图源** [A Guide to Context Engineering for LLMs](<https://images.openai.com/static-rsc-4/Lb6c7G5_m5y2TpvlBANIuQCMhPhWnXbn6pWN8sv8VAVE4tWnEdmh1Ws2TNVv48x3JmHIuFscwYHpxTgBQCjdwDNAITuNYp3WBaAr0rPxRVlL-AnlShN5hfqXw3AtN5fnQbrO1xBu2nW7gSMWsaYYcWPWdLDTiboLfA1ITwbweOw?purpose=inline>) — 原文「工业界真实案例：Anthropic Research」中的图源或展示入口。

- **原文图源** [Community Paper Reading - TUMIX: Multi-Agent Test-Time Scaling with Tool-Use Mixture · Zoom · Luma](<https://images.openai.com/static-rsc-4/XDBLIF07U_YyaNH3d_69PPgs_JROnOgwiEvZeIgYkhWRHJ_HWYrCS-iQUB1LE0lztXa3BQ2NkIM6z7demKKrnMoWYreb58SXmnuA283-5zC6P2FdRwNWf-0G_fCB34fBsSQGaMPNlsKYu4hmGp_lw8Lhgd2VBoKdXE13hgJ1SQQ?purpose=inline>) — 原文「Tool-Use Mixture 与迭代协作」中的图源或展示入口。

- **同一资料的原文链接** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/abs/2512.08296?utm_source=chatgpt.com>) — 原文所列的同一资料入口。

- **原文图标链接** [站点图标：https://www.research.google](<https://www.google.com/s2/favicons?domain=https://www.research.google&sz=32>) — 原文「协作拓扑与 Multi-Agent Scaling Law」中的图源或展示入口。

- **原文图源** [Towards a Science of Scaling Agent Systems — Read with an AI tutor](<https://images.openai.com/static-rsc-4/OlgCZ76nnB0QiIob-hggvcYMUH-ZmSMpmfAoQPyuP0wfY62V8ZcUK2Ke4BhUkYaexYf07HcUiwkWX-Es4-aa6-TMMH_m4HGp3yBOlNebY8PXEZGzbVQ93BYwdD3XKwldzVIxYWpXMd8qYVRMdDH3CTUQgLa04YRblxr7JHnLhTU?purpose=inline>) — 原文「协作拓扑与 Multi-Agent Scaling Law」中的图源或展示入口。

- **原文图源** [Towards a science of scaling agent systems: When and why agent systems work](<https://images.openai.com/static-rsc-4/56efPSn7WxoMn_bvat8c_kJ5mdJdtXXkTSlmLVFj6XiDzMIlpYdTY4o_ctPVZLp_Gnl4om1tXavtNHdfHyZj9828H6ncvDjPKIbGnUkSsbYS4K1_60DCmxpIHAUKFvmJPzgTP8DNbXJWpmO0tXDTiOzTcNzcMrE4tRo_NLALiPo?purpose=inline>) — 原文「协作拓扑与 Multi-Agent Scaling Law」中的图源或展示入口。

- **原文图源** [谷歌发布智能体Scaling Law：180组实验打破传统炼金术](<https://images.openai.com/static-rsc-4/CJNwl9-9deeDBx3N6sBed_fqDzRVDu3ePbcPN7yywj0r4FAZeV9OMRK1WcxYtSzXnLQdZ_GAAw_F9uzBRxbdH0p3QXJi5udDub5NzH29dMtvNGaECmE9HenvraA3sYXJi3WCBcFCCJgP35BEDfnqXmtLhYq88QSO862GycFbjjg?purpose=inline>) — 原文「协作拓扑与 Multi-Agent Scaling Law」中的图源或展示入口。
