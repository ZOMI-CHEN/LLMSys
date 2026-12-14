<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.5 大模型测评 (DONE)

设想同一个基础模型分出两条训练路线。一条增加代码数据，另一条做推理强化学习。后一条路线在数学题上多拿了 15 分，却在指令遵循上少了 2 分，线上推理还需要生成更长的答案。如果今天只能发布一个版本，训练 Loss、数学排名、平均分，哪一个能支持这个决定？要回答它，先得知道这些分数依赖哪些题、谁来判分，以及什么样的退步会让产品无法上线。

## 从行为模仿到能力测量

1950 年，Turing [[1]](#ref-1) 用模仿游戏把一个抽象问题转化成了可观察的事件。现代三方实验中，一名判别者同时与一名真人和一个系统进行五分钟的文字交谈，然后选出真人。Jones 和 Bergen 的实验 [[2]](#ref-2) 在赋予模型人设时，GPT-4.5 被选中的比例为 73%，Llama-3.1-405B 为 56%，后者与随机选择的差异未达到统计显著。轮次时长、人设、参与人群和选择规则共同界定了这次测量。换成财务数据核验或代码库修复，就需要重新定义成功事件。

沿 @fig-evolution 的纵轴往下读，前两个节点分别问「像不像人」和「能否完成指定任务」。到了专家题和交互环境，评分者还需要检查解答、观察执行结果。最下面的节点增加了时间维度，同一协议要能在两个 Checkpoint 之间检出变化。这条线描述评测目标的扩展，各个时期的方法仍会一起使用。

![人工智能评测目标与可观察证据的演进](images/evolution.png){#fig-evolution}

评测饱和首先是一个测量问题。假设两版模型在 100 道题上都答对 99 道，它们至多各有一道独有的错题，总分已经很难分开两者。提高题目难度可以继续测上限，但退款权限检查即使接近满分也值得保留，一次回归就有业务意义。评测套件需要同时容纳能拉开差距的题，以及任何候选版本都必须通过的题。

HLE 的对照实验把这种差别放在同一组模型上观察。@fig-hle-saturation [[6]](#ref-6) 中每组柱子对应一个模型，斜线柱是 HLE，三根粉色柱依次是 GPQA、MATH、MMLU。在论文当时评测的 o1 上，MATH 已接近满分，HLE 仍低于 10%。如果下一轮训练目标是提升专家题能力，HLE 留出了更大的增长空间；如果目标是发现基础数学能力退步，原来的 MATH 题仍有用。读数对应论文列出的模型版本和测试设置。

![HLE、GPQA、MATH 与 MMLU 在四个模型上的准确率（Phan 等，<a href="https://arxiv.org/html/2501.14249v5#S1.F1">原论文图 1</a>）](images/hle-saturation.svg){#fig-hle-saturation}

## 任务、能力与应用验收

构造一个评测样本至少要确定输入、允许的行动、成功判据和预算。「理解视频」还不足以写出评分器，「在给定录像中找到物体首次落地的时刻，误差不超过两帧」已经可以。@fig-task-map 从模型形态向下展开可执行的任务，再把每一列映射到可观察的指标。最右列既有工具调用也有物理控制，它们共享任务成功率这个名称，终态的验证方式却相差很远。

![模型形态、任务与评测标准](images/task-map.png){#fig-task-map}

### 能力矩阵与测量单位

能力矩阵的每一行都应能写出分母。选择题准确率以题为单位，多约束指令可按约束计分，也可要求同一条指令的所有约束都通过。预训练语料上的 PPL 等于逐 token 平均负对数似然的指数，比较时要固定语料、分词和计分位置。换一个分词器，即使原文完全相同，分母也会变。HELM [[3]](#ref-3) 将同一场景放在多种度量下考察，这个组织方式适合做模型选型。

| 能力维度 | 具体评测任务 | 代表性 Benchmark | 核心指标 |
| --- | --- | --- | --- |
| 基础语言 | 文本补全、语言理解 | Validation Corpus、LAMBADA | Loss、PPL、目标词准确率 |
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
| 图像生成 | 文生图、属性与空间关系 | GenEval、DPG-Bench | 组合约束通过率、文本对齐 |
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

以知识、代码和抽象泛化为例，@fig-benchmark-families 横向箭头表示测量对象的变化。MMLU [[4]](#ref-4) 按学科抽样，GPQA [[5]](#ref-5) 通过专家构题与复核提高知识要求，HLE [[6]](#ref-6) 再把高难学术题扩展到多模态。代码生成从独立函数的单元测试扩展到随时间更新的编程题和真实仓库中的补丁。ARC [[7]](#ref-7) 的变化涉及观察条件，从少数网格示例推断抽象规则，继而在陌生环境中行动以发现目标。三行都要增加区分度，却没有共同的「难度单位」，也没有一条统一的版本继承关系。

![知识、代码与抽象泛化的三条评测路线](images/benchmark-families.png){#fig-benchmark-families}

### 评分器与业务底线

给客服模型一项退款任务，可以同时收集四种证据。**规则验证**解析金额、币种、工单号，适合确定性约束。**环境验证**从同一初始数据库出发，检查退款是否恰好入账一次、库存与权限状态是否一致。**人工评测**请熟悉政策的人盲审说明是否准确、能否帮助用户继续办理。**LLM-as-Judge** [[8]](#ref-8) 把回复、政策和评分规程送给裁判模型，按条款打分并保留裁判理由。前两项容易重放，后两项能覆盖措辞、完整性和使用体验，但要估计评分者的一致性。

对于开放回答，可以随机交换 A、B 的呈现位置，由人工或裁判给出胜、负、平。Arena 的成对偏好模型 [[9]](#ref-9) 可用 $P(i\succ j)=\sigma(r_i-r_j)$ 表示，其中 $\sigma(z)=1/(1+e^{-z})$。Elo 的常见写法 $1/(1+10^{(R_j-R_i)/400})$ 只是采用了不同的分差尺度。排名取决于对手、用户与题目分布，稀少的对局会扩大排名不确定性。随机换序后若裁判反复选择第一个回答，或偏爱更长的解释，应抽取分歧样本盲审，按任务检查位置偏差、长度偏差和与人工的一致率，再决定哪些题可以自动评分。

| 应用场景 | 通用评测 | 专项评测 | 不能接受的失败 |
| --- | --- | --- | --- |
| 编程助手 | LiveCodeBench | 企业真实代码库 | 引入安全漏洞 |
| 金融研究 Agent | GPQA、推理评测 | 财报分析、数据溯源 | 虚构财务数据 |
| 智能视频剪辑 | Video-MME | 镜头选择、叙事连贯、审美偏好 | 画面与指令不匹配 |
| 企业客服 | 指令遵循、τ²-bench | 真实业务流程及政策 | 错误退款、越权 |
| 机器人 | LIBERO | 实际工作环境任务 | 碰撞、失控 |

部署验收要把不可接受的失败单列。假设每次正确退款都能增加满意度，把一次越权退款按普通错题扣一分，会允许足够多的措辞改进抵消权限事故。更合适的协议先判定业务不变量，再在满足约束的候选中比较可用性、延迟与成本。编程助手同理，公共编程题衡量候选解质量，企业代码库上的回归测试和权限检查决定补丁能否交付。

## 全生命周期的持续评测

训练集每次改变，研发团队都要决定是否保留这一改动。代理实验为扩大规模提供证据，Checkpoint 评测建立能力轨迹，阶段评测检查专项增益和遗忘，发布前的回归与门槛则决定可交付版本。衡量这一体系的一个实际标准，是能否从一次异常读数追溯到具体样本、模型分支和训练数据变更。

### 从代理实验到训练边际收益

@fig-lifecycle 左侧按时间排列，右侧写出阶段决策所需的证据。向右的箭头提交模型，向左的箭头把结果送回训练过程。小模型上筛出的配方要在较大规模重验，因为尺度、训练时长和数据重复率都可能改变排序。SFT 后要检查指令模板，蒸馏后要在学生的推理预算内量师生差距，Reasoning RL 后要同时追踪正确率与生成长度，Agentic RL 后要重放环境轨迹。

![模型训练阶段与评测反馈](images/lifecycle.png){#fig-lifecycle}

Olmo 3 [[10]](#ref-10) 提供了一个可追踪的真实例子。团队在 32B 预训练中用相隔 1,000 step 的四个 Checkpoint 做权重平均，以便观察训练进展。Mid-training 又比较了两个随机种子的训练分支及其权重合并结果。合并后 Math 任务簇相对两条分支分别提高 2.9 和 1.6 分，7B 实验没有观察到同样的收益。记录对照分支、规模和评测簇，才使这组分数足以解释为什么选用这个 32B Checkpoint。

公开权重到什么粒度，决定了外界能复核哪一步改动。@fig-olmo-flow [[10]](#ref-10) 左半图依次展开预训练、Mid-training 和长上下文扩展，深青色栏标出发布的 Base Checkpoint；右半图另列 SFT、DPO、RL 和最终的后训练版本。浅色区里的点使读者能追查收益出现在哪个阶段。左右两侧分别使用 Base Eval 和 Post-train Eval 的纵轴，跨过中间边界时要换评分口径。

![Olmo 3 与对照模型的中间 Checkpoint 和最终权重（Olmo Team，<a href="https://arxiv.org/html/2512.13961v1#S1.F1">原论文图 1</a>）](images/olmo-flow.png){#fig-olmo-flow}

同一报告的表 13 给出了 Olmo 3 7B 的三个已发布阶段。下表的 token 数为累计训练量，Math、Code 和 GenQA 都沿用论文的聚合口径。第二阶段同时提升三项能力；长上下文扩展以后，GenQA 再增 1.2 分，数学却回落 5.4 分。只看最后一步的单项分数，很容易错过这个取舍。

| Olmo 3 7B 阶段 | 累计训练 token | Math | Code | GenQA |
| --- | ---: | ---: | ---: | ---: |
| 预训练结束 | 5.90 T | 23.5 | 19.8 | 68.5 |
| Mid-training 结束 | 6.00 T | 59.8 | 31.9 | 71.3 |
| 长上下文扩展结束 | 6.05 T | 54.4 | 30.6 | 72.5 |

预训练最小化当前数据分布上的 token 交叉熵。设 $w_d$ 是域 $d$ 的 token 份额，$\ell_d$ 是该域的平均损失，目标可写为

$$
\mathcal L_{\rm train}(\theta)
=-\mathbb E_{(x,t)}\log p_\theta(x_t\mid x_{<t})
=\sum_d w_d\ell_d(\theta).
$$

即使参数固定，把份额从高损失域转到低损失域也会让这个标量下降。因此要额外保留一套固定配比的分域验证语料，并在相同评分协议下记录能力向量 $\mathbf S_t=(S_{\rm math},S_{\rm code},S_{\rm general},\ldots)$。Loss-to-Loss Scaling 研究 [[11]](#ref-11) 表明，数据配方会改变不同域之间的 Loss 映射，跨配方或跨训练目标外推时要重新验证关系。

设相邻 Checkpoint 间的实际训练计算增量为 $\Delta C_t$，能力 $j$ 的边际收益为 $G_j(t)=(S_{j,t}-S_{j,t-1})/\Delta C_t$。若 $S$ 用百分制、$C$ 用 PFLOP，单位就是分/PFLOP。即使分数相同，两个间隔消耗不同算力也会有不同的决策含义。下面的算例令每个间隔的教学计算预算相同，指数饱和项 $u_s(t)=(1-e^{-t/s})/(1-e^{-8/s})$ 在第 8 个间隔等于 1。通用分数采用 $40+41.8u_{3.5}(t)-2(m-0.3)_+(t-4)_+$，其中 $m$ 是数学数据份额，$(x)_+=\max(x,0)$。这样可以单独观察配比造成的退步。

<iframe src="images/eval-lab.html#training" title="训练 Loss 与能力演进" style="width:100%;height:485px;border:0;display:block"></iframe>

[打开实验「训练 Loss 与能力演进」](images/eval-lab.html#training)

在第 8 个 Checkpoint、数学份额 30% 时，Loss 为 1.927，数学、代码与通用得分分别是 80.5、73.3、81.8。把份额调至 80%，同一步的数学增益为 6 分，通用能力损失为 4 分。沿横轴继续训练，后期的通用边际收益可以变负。曲线是为了分离变量构造的响应函数，真实停训决策还需核对验证 Loss、训练稳定性、量测误差和剩余算力。如果 RL 奖励上升而独立评测下降，应先检查奖励是否给冗长或投机回答加分。

### 分层触发与结果追溯

一次 Agent 评测会同时占用推理服务、环境和裁判。设任务 $i$ 有 $n_i$ 个实例，每个实例运行 $k_i$ 次，单条轨迹平均输出 $o_i$ 个 token，则生成总量为 $\sum_i n_i k_i o_i$。这个量还没计入预填充、环境等待与 Judge。100 个 Checkpoint 每次完整跑 1,000 道题，每题采样 8 次，单次输出 512 token，生成量就是 4.096 亿 token。保留 10 次完整评测，其余 90 次各跑 100 题、采一次，同一长度假设下为 4,556.8 万 token。代价是低频专项回归有更长的发现延迟。

@fig-eval-tiers 从底部向上读。L1 用分域验证 Loss 和小探针快速报警，L2 在关键 Checkpoint 上对齐核心能力，L3 在阶段切换时做专项与完整回归，L4 在发布候选上打开私有验收集、人工与安全评测。这里的层级是调度设计，一次 L1 异常也可以提前触发 L3，避免等到训练结束才发现数据配比破坏了已有能力。

![覆盖范围、执行成本与评测触发频率](images/eval-tiers.png){#fig-eval-tiers}

@fig-infrastructure 的上游有两个独立的版本入口。训练端向 Model Registry 登记权重摘要、父版本、tokenizer、训练配置与数据快照，Benchmark Registry 登记题集、模板、评分器和环境。调度器将两者组合成一次 run，下游推理池可复用已加载权重，环境池必须逐次重置，Judge 池可异步消费输出。结果库按样本保存原始输出、轨迹、token 用量、终止原因和分数，回归引擎从同题差值产生告警。只有汇总表时，很难分清「模型退步」和「解析器升级」。

![从评测注册、调度到样本存储和训练决策](images/infrastructure.png){#fig-infrastructure}

下面的配置片段描述一次教学运行。实际登记时将可读别名解析成不可变摘要，按 run、题目 ID 和采样序号生成唯一键。任务重试复用同一键并另记 attempt；失败或超时保留在预先定义的分母内。不同机器同时完成一条任务也只能写入一次有效结果。环境镜像、工具实现、随机种子与最大轮数均应随运行记录归档。

~~~{.yaml .chapter-code}
evaluation_run:
  model: LLMSys-50B-Dense
  checkpoint: step-180000
  baseline: step-170000
  suite: core-eval-v3
  task: {dataset: gpqa-diamond, revision: frozen-v1, prompt: base-v2, scorer: choice-v2}
  inference: {temperature: 0.6, max_new_tokens: 8192, num_samples: 8, seed: 42}
  resource: {priority: checkpoint, timeout_seconds: 1800}
  output: [sample_id, sample_index, raw_answer, score, tokens, failure_reason]
~~~

Ai2 的 olmo-eval [[12]](#ref-12) 面向反复调整配方、比较 Checkpoint 和检查逐题表现的研发循环。例如一个选择题任务直接运行模型请求，一个需要执行补丁的任务则启动带镜像版本的沙箱；Task 定义题目与评分，Suite 定义任务集合，Harness 决定工具、运行框架和辅助模型。olmo-eval 会在聚合分数旁给出标准误与最小可检测效应，并允许按题对齐两个 Checkpoint。

LM Evaluation Harness 的任务配置 [[13]](#ref-13) 将样本到 prompt、目标答案、请求类型和指标聚合分开，改动其中一项就可能改变整条历史曲线。OpenCompass [[14]](#ref-14) 面向跨模型、多数据集的运行与汇总；Inspect AI [[15]](#ref-15) 则将 dataset、solver、scorer 与工具环境组合为可执行任务，保留交互日志。团队可以组合这些能力，统一注册表中真正需要冻结的是评测协议。

### 分支回归与发布门槛

@fig-branches 中 Base V3 之后的三个末端共享祖先。若用 RL-C 与旧的 Base V1 比较，得到的是预训练和强化学习的累积效应。若要识别 RL 干预的贡献，要找它的直接父版本做对照，并固定推理 token 上限、工具、答案抽取器及采样设置。产品上线还要再与当前生产版本比较，因为研发父版本和线上基线可能不同。

![共享基线的训练分支与统一评测协议](images/branches.png){#fig-branches}

@fig-regression 的 Baseline 列是绝对分数，彩色列是相对它的百分点变化。例如 RL-C 的数学得分为 $62+15=77$，安全为 $96-3=93$。如果发布门槛为安全至少 95、指令遵循至少 80，SFT-A 与 SFT-B 均过门槛，RL-C 未通过。此时要在前两个版本之间看目标业务的权重、可靠性和资源预算。把绝对分与增量混在一列求平均，会直接选错候选。

![七项能力相对同一基线的教学回归矩阵](images/regression.png){#fig-regression}

正式选择可写成一个约束优化问题。把收益型指标换成可比较的量尺，预先确定 $w_j$，并为关键指标规定门槛。对风险敏感的业务，用可靠性的置信下界进入约束；成本 $C_{\rm inf}$ 可以取单位成功任务的成本，失败尝试和验证费用也应计入分子。

$$
\theta^*=\arg\max_{\theta\in\Theta}\sum_j w_jS_j(\theta),
\quad S_{\rm safety}\ge\tau_s,\quad
\mathrm{LCB}(S_{\rm reliable})\ge\tau_r,\quad C_{\rm inf}\le C_{\max}.
$$

### 测量误差与自适应选题

两个版本各得 80% 和 81%，对发布有多大意义，取决于答题样本如何重合。在同一组 $n$ 题上记录 $d_i=y_{i,B}-y_{i,A}$。只有由错变对和由对变错的题会影响均值，配对差值的标准误是 $s_d/\sqrt n$。例如 1,000 题中有 30 题变对、20 题变错，其余不变，提升 1 个百分点，标准误约 0.71 个百分点，正态近似的 95% 区间约为 $[-0.39,2.39]$ 个百分点。模型若共享题源或任务环境，应以题族为单位重采样，再检查这个区间。

《Signal and Noise》 [[16]](#ref-16) 比较了区分模型的信号与训练步之间的波动。在一次版本决策里，可另用教学比值 $|\Delta S_j|/(\hat\sigma_{\Delta,j}+\epsilon)$ 表示变化相对不确定性的大小，其中分母按实际误差来源估计。重复解码主要量采样波动，重抽题目量题目构成的不确定性，相邻 Checkpoint 还可能包含真实训练变化。反复在许多指标和版本中选择最大涨幅，会选中过于乐观的结果，应预先指定主指标，再用独立样本确认。

挑训练配方时，波动小的基准也可能分不清配方。@fig-signal-error [[16]](#ref-16) 的三幅主图都沿横轴增加计算量，每条彩线对应 DataDecide 的一种预训练语料，右侧括号标记配方之间的分差；嵌图放大一次 1B 训练内部的波动。HellaSwag 的曲线平稳却挤得近，ARC Challenge 能拉开差距却有较大的步间波动。在作者考察的这些运行上，MMLU 同时表现出较大的配方差距和较小的步间波动，更适合用来比较候选。

![同一组预训练语料在三个基准上的信号与噪声（Heineman 等，<a href="https://arxiv.org/html/2508.13144v1#S1.fig1">原论文图 1</a>）](images/signal-error.svg){#fig-signal-error}

当题目过易或过难，增加同类题的收益很小。二参数项目反应模型把能力写成潜变量 $\theta$，题目难度为 $b_i$，区分度为 $a_i>0$。令 $p_i=\sigma(a_i(\theta-b_i))$，则 $p_i'=a_ip_i(1-p_i)$。对一次 Bernoulli 作答求 Fisher 信息可得

$$
I_i(\theta)=\frac{(p_i')^2}{p_i(1-p_i)}=a_i^2p_i(1-p_i).
$$

分母来自作答的条件方差。固定 $a_i$ 时，$p_i=1/2$ 的题有最大信息量，因而题目难度应随能力估计移动。Fluid Benchmarking [[17]](#ref-17) 用历史响应估计题目参数；实施时还要保留跨版本锚题、各领域的覆盖约束，并用新模型检验校准是否仍成立。

<iframe src="images/eval-lab.html#irt" title="题目正确概率与 Fisher 信息" style="width:100%;height:485px;border:0;display:block"></iframe>

[打开实验「题目正确概率与 Fisher 信息」](images/eval-lab.html#irt)

默认 $\theta=0$、$a_i=1.5$、难度为 $-2,0,2$，三题正确概率分别为 95.3%、50.0%、4.7%，中等题的信息为 0.5625。把能力调到 2，困难题的信息升至峰值。按自适应策略选出的题不再具有原始题库的难度分布，跨模型应比较校准后的能力估计，或在共同留出集上重测。

把选题器放回真实训练过程，题目会怎样更换？@fig-fluid-selection [[17]](#ref-17) 的每一列对应 OLMo1-7B 的一个 Checkpoint，纵轴按 HellaSwag 题目难度排列。每次评测选 50 道，亮色表示较早出题。难度接近零处贯穿各列的亮线是共同的首题；之后选题随该模型的回答分叉。随着训练推进，主要选题带整体上移。同一套题库因此可以跟踪训练过程，同时将预算集中在更能区分当前能力的题上。

![OLMo1-7B 各 Checkpoint 实际选中的 HellaSwag 题目（Hofmann 等，<a href="https://arxiv.org/html/2509.11106v1#S6.F3">原论文图 3</a>）](images/fluid-selection.png){#fig-fluid-selection}

## 特殊能力的评测协议

推理、长上下文和 Agent 都可以通过追加计算改善表现。要判断增益来自哪里，必须把生成候选、寻找证据、使用工具以及最后判分的预算写进协议。相同基础权重在不同协议下可以呈现出相当不同的能力。

### 推理预算、候选生成与验证器

给定一道题和固定解码协议，设一次采样答对的概率为 $p$。独立采样 $k$ 次 [[18]](#ref-18)，「至少一次成功」的补事件是全部失败，故 $\mathrm{Pass@}k=1-(1-p)^k$；τ-bench [[19]](#ref-19) 考察重复交付，部署方若要求同一任务运行 $k$ 次全部成功，则 $\mathrm{Pass}^{k}=p^k$。前者描述候选集合覆盖正确解的机会，后者描述可重复交付的可靠性。应逐题计算再跨题平均；把全套题的平均正确率代入幂函数，会抹掉题目难度差异。

实际评测中常对每题保存 $n$ 个候选，其中 $c$ 个通过执行验证。从已观察的候选里不放回地选 $k$ 个子集，共有 $\binom nk$ 种，其中 $\binom{n-c}k$ 个没有正确解，$\binom ck$ 个全对。这给出下面两个估计量。当 $m<k$ 时定义 $\binom mk=0$。候选本身来自同一协议下的独立采样时，子集平均对相应成功概率无偏。

$$
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{n-c}k}{\binom nk},
\qquad
\widehat{\mathrm{Pass}^{k}}=\frac{\binom ck}{\binom nk},\qquad 1\le k\le n.
$$

下面这段评分代码以单题为单位消费执行结果。若某次超时在协议里计为失败，必须先把它写成 0 再传给评分器。不同题目分别计算完，再按题目或题族的预定权重汇总。

~~~{.python .chapter-code}
from math import comb

def pass_metrics(outcomes, k):
    n, c = len(outcomes), sum(outcomes)
    if not 1 <= k <= n or any(x not in (0, 1) for x in outcomes):
        raise ValueError("需要二元执行结果，且 1 ≤ k ≤ n")
    subsets = comb(n, k)
    return 1 - comb(n - c, k) / subsets, comb(c, k) / subsets
~~~

例如 16 个候选中恰有 5 个正确，取 4 个候选，至少一个正确的比例是 81.87%，四个全对的比例只有 0.275%；随机选一个交付的正确率为 31.25%。Best-of-N 将得分最高的候选交付给用户，要用独立标准核验被选中的那个答案。多数投票先规范化最终答案再计票，多个表述等价的正确解可能被拆散，相同的错误思路也可能反复占据多数。因此生产报告应分别记录候选覆盖率、选择后正确率及验证开销。

<iframe src="images/eval-lab.html#sampling" title="候选数、可靠性与输出预算" style="width:100%;height:485px;border:0;display:block"></iframe>

[打开实验「候选数、可靠性与输出预算」](images/eval-lab.html#sampling)

假设每条上限为 $B$，生成 $k$ 条的输出上限为 $kB$。固定总预算 4,096 token，可以用 8 条各 512，也可以用 4 条各 1,024。若短轨迹单次成功率为 35%，长轨迹至少需要达到 $1-(1-0.35)^{8/4}=57.75\%$，才能在独立采样、完美选择器下持平。用算例分别输入这两组条件，就能复算同一预算下的覆盖率。要用真实轨迹测预算效应，可在两个长度上各运行相同的一组题和随机种子，把达到长度上限且没有可解析答案的轨迹记为失败。对每题分别估计短、长两种采样分布的成功率，再按预算比较。真实实验应在各预算档位记录截断率、实际用量和选择后的成功率；这里推得的是长轨迹值得使用的门槛。

### 长上下文的构造、检索与推理

一段 128K 的输入成功进入服务，仅证明系统接受了请求。检验模型能用到其中的信息，需要把目标证据放在已知位置，并保证答案无法由背景猜出。Kamradt 的单针实验 [[20]](#ref-20) 以长度和插入深度为两个独立扫描维度。设 $H$ 是长度 $L$ 的干扰序列，$N$ 是一段含随机键值的目标，$d$ 是切点，则 $X=H_{0:d}\oplus N\oplus H_{d:L}$。拼接后的长度是 $L+|N|$。若试验规定固定总长度，须先为针、指令、问题及所需输出留出位置，再截取背景，在实际 tokenizer 下复核边界。

@fig-context-tasks 第一行的彩色线对应单个事实，第二行有多个目标，应分别量逐针召回率和全部找回率。第三行把变量链 $A\to B\to C\to D$ 分散在不同段落，漏掉中间一跳就得不到终值。最后一行要求从多份材料综合决策，还要核验结论能否回指证据。RULER [[21]](#ref-21) 把检索扩展到多跳和聚合，MRCR 利用相似请求考查精确定位，LongBench v2 [[22]](#ref-22) 则把任务放回真实长文与代码等材料中。

![单针检索、多针、多跳和真实长文任务](images/context-tasks.png){#fig-context-tasks}

下面按总 token 槽位构造样本，20 列 × 5 行的显示格按行等宽概括序列，绿色仅表示证据位置。默认 128 Ki token、深度 50% 时，单针槽位为 65,536；多针会围绕中心展开，靠近边界时整体平移以保留数量。换模型时应先检查题目是否落在两者共同的支持范围。50B Dense 的设计窗口是 256 Ki token，64 层中有 48 层 GDN 和 16 层 GQA。500B-A40 的 48 层使用 DSA，每层从 256 个路由专家选 16 个，另有一个共享专家，窗口目标是 1 Mi token。两种设计均含额外的 80B N-gram 表。窗口是结构规格，能力仍须独立测量。

<iframe src="images/eval-lab.html#needle" title="模型结构、输入长度与目标位置" style="width:100%;height:485px;border:0;display:block"></iframe>

[打开实验「模型结构、输入长度与目标位置」](images/eval-lab.html#needle)

同一 128 Ki 输入、batch 为 1、仅末位求 logits，仓库估算器给出的 Prefill 算子小计分别为 16.92 和 11.26 PFLOP。Dense 按 GQA 的因果位置对计注意力，MoE 按 DSA 的候选检索和选中位置计分；MoE 的全部常驻权重也大于每 token 用到的部分。小计不含通信、Top-k 等操作，Dense 默认 chunkwise GDN 的核心计算也没有纳入。因此它适合为评测请求做分档，实际排队与运行时长需要用服务记录校准。在 1 Mi 档位只能测 MoE，在共同档位对照要固定原文，另外记录各自分词后的长度。

@fig-needle-sweep 重绘了 2023 年 GPT-4 128K 单针实验第一轮的全部 225 格评分。沿最右列读，深度 14% 的样本得 1 分，50% 和 100% 均得 10 分；沿 14% 这一行读，长度变化造成的退步也并不单调。每格保存一次回答的评分，格内的 10 代表这次回答拿满分。若要估计该位置的成功概率，还需更换键值与背景并重复运行。

![原始单针实验的输入长度、插入深度与逐格评分（Kamradt，2023）](images/niah-scores.svg){#fig-needle-sweep}

位置扫描解释了单个事实在哪里可能被漏读。把任务换成聚合与多跳以后，公开实测给出了区分「接收」和「有效使用」的证据。@fig-ruler 横向固定模型、改变长度，格内为 RULER 原论文 13 项任务的平均分。Llama 3.1 70B 从 32K 的 94.8 降到 128K 的 66.6。这个按长度聚合的下降不能定位某个插入深度。要验证位置效应，应在每个长度和深度格子上使用多组随机键、干扰文本与问题，保存分母和置信区间。把目标替换成视频中的短事件或音频中的提示词，还要对齐时间戳，并确认采样过程确实保留了目标。

![不同输入长度下的 RULER 实测均分（据 Hsieh 等公开数据重绘）](images/ruler.svg){#fig-ruler}

这 13 项任务是怎样选出来的？@fig-ruler-redundancy [[21]](#ref-21) 的横纵轴列出同一批 18 种候选配置，每个格子比较两个配置下的表现相关性。主对角线是任务与自身的比较；对角线以外成块的亮色才提示不同配置可能提供相似的区分信号。作者用红字标出删去的配置，保留其余 13 项。若把多个高度相关的单针变体全部计入总分，即使名义上每项等权，检索能力也会被重复加权。

![RULER 用任务间相关性筛选代表性配置（Hsieh 等，<a href="https://arxiv.org/html/2404.06654v3#A3.F5">原论文图 5</a>）](images/ruler-redundancy.png){#fig-ruler-redundancy}

### 从工具调用到完整工作交付

@fig-agent-levels 的上端只检查一次函数调用，函数名和参数都合法，仍可能扣错账户。进入多步业务操作后，评分对象包含数据库终态与政策约束；开放环境执行还涉及文件、浏览器和进程状态；长任务需要审查最终交付物；陌生环境则考查发现规则所付出的行动成本。五层是按验收对象区分的教学分类，同一系统可以在不同层分别测量。

![Agent 任务的验证对象与工作范围](images/agent-levels.png){#fig-agent-levels}

在 SWE-bench [[23]](#ref-23) 中，任务从 GitHub issue 和与之匹配的仓库快照开始。Agent 在沙箱里读代码、提出补丁，评测器把补丁作用于规定版本并运行测试。FAIL_TO_PASS 集合验证原先失败的目标行为现在能通过，PASS_TO_PASS 集合验证原本通过的相关行为仍然通过。两组要求同时满足才把实例标为 resolved。运行时还要区分补丁无法应用、依赖安装失败、执行超时和测试断言失败，前几类异常应进入可审计的运行记录。

@fig-swe-verification [[23]](#ref-23) 用 Astropy 的结构化数组问题展示了两条数据路径。左侧 Codebase 与 Problem 送入 SWE-Llama，模型只交出中间的 Patch；仓库快照和下方的 Tests 分别进入右侧 Harness。后者应用补丁、运行测试并留下逐项日志。对一个失败实例，先看补丁能否应用，再看是哪条测试失败，两种故障在模型总分中同为零，却指向不同的修复工作。

![SWE-bench 单个任务的补丁生成与独立测试（Jimenez 等，<a href="https://arxiv.org/html/2310.06770v3#A1.F8">原论文图 8</a>）](images/swe-verification.svg){#fig-swe-verification}

τ²-bench 的双控制场景 [[24]](#ref-24) 增加了另一名能行动的参与者。在电信业务中，用户模拟器与客服 Agent 各有工具，对同一动态环境有不同的观察。例如后台已恢复服务，用户端仍需更改设置；客服给出正确操作指示，用户的实际动作才使连接恢复。评测从固定初态启动，检查规定的终态、必要动作或交互条件，还要重置账户并重复整场对话。由此才能区分「工具调用正确」「用户与 Agent 协同完成」及「多次运行稳定成功」。

@fig-dual-control [[24]](#ref-24) 将双方掌握的信息画在左列：Agent 读业务政策，用户读故障情境和操作说明。中列两套工具分别连向右侧的业务数据库与用户设备状态。用户打开设置、Agent 查询账户，改变的是同一个场景的不同部分。复跑任务时若只恢复业务库，上一次留下的设备设置仍可能让下一次对话轻易成功。

![τ²-bench 电信域中 Agent 与用户的双控制环境（Barres 等，<a href="https://arxiv.org/html/2506.07982v1#S1.F1">原论文图 1</a>）](images/dual-control.png){#fig-dual-control}

把模型换掉而保留相同 scaffold、工具权限、环境和预算，可以测模型差异。冻结模型后只换 Planner 或只换 Memory，才能估计各组件的增益。多 Agent 对照还应固定总 token 和工具调用预算，记录协调轮次。对于报告、表格和研究备忘录，GDPval [[25]](#ref-25) 交给领域专家按工作要求比较实际产物。附件缺失、数字不一致、引用不可回溯，即使最终回复写着「已完成」，也应作为交付错误保留。

### 长任务的时间跨度

METR [[26]](#ref-26) 先用人类专家完成任务所需的时间标定任务，再估计 Agent 在类似任务上的成功概率。取 $t$ 为以分钟计的人类用时，拟合 $\operatorname{logit}P(\mathrm{success}\mid t)=\alpha+\beta\log_2 t$。若 $\beta<0$，成功率阈值 $q$ 对应的时间跨度为 $H_q=2^{(\operatorname{logit}q-\alpha)/\beta}$。这个横轴衡量任务难度，Agent 自身的墙钟时间应另记。拟合依赖任务族、脚手架和采样方案，不能把 50% 时间跨度解读成相应工时内的通用工作保证。

@fig-metr-method [[26]](#ref-26) 左列展示原论文的 170 项任务如何构成：97 项 HCAST、66 项软件原子操作和 7 项 RE-Bench。右上方从人类成功运行得到用时，从 Agent 的重复运行得到成败；右下方才将两者汇入拟合，得到每个模型的时间跨度。模型发布日期进入的是随后对历史趋势的分析。下方算例使用后续发布的 Horizon v1.1 阈值，任务集版本也随读数一并标出。

![METR 从人类用时和 Agent 成败估计时间跨度的流程（Kwa 等，<a href="https://arxiv.org/html/2503.14499v4#S1.F2">原论文图 2</a>）](images/metr-method.png){#fig-metr-method}

下面的实验从 METR Horizon v1.1 [[27]](#ref-27) 公布的 $H_{0.5}$ 与 $H_{0.8}$ 恢复三条曲线。因为 $\operatorname{logit}(0.8)=\ln4$，斜率就是 $\ln4/\log_2(H_{0.8}/H_{0.5})$，截距由 $P(H_{0.5})=0.5$ 确定。Sonnet 3.7 的两个估计分别为 60.39 和 12.09 分钟，官方给出的 50% 跨度区间为 33.01 至 104.23 分钟。两条 3.5 曲线的日期分别是六月版与十月版的发布日期。这些读数来自 2026 年 9 月公布的 1.1 版汇总。曲线展示公开拟合的中心值，不会从两个点恢复原始任务的离散程度。

<iframe src="images/eval-lab.html#horizon" title="同一任务分布上的 50% 与 80% 时间跨度" style="width:100%;height:485px;border:0;display:block"></iframe>

[打开实验「同一任务分布上的 50% 与 80% 时间跨度」](images/eval-lab.html#horizon)

### 多模态与物理世界的验证对象

同一个「正确」在不同模态中可能有不同的证据。MMMU [[28]](#ref-28) 在学科问题里嵌入图表，Video-MME [[29]](#ref-29) 对视频按时长等条件分组，MMAU [[30]](#ref-30) 则覆盖语音、环境声和音乐推理。视频评测应记录抽帧率、音轨、字幕是否可见；测事件先后时还可以只打乱帧序，观察答案是否跟着改变。音频转写可以用词错误率，音乐节奏判断和声音来源识别则应按任务核验。

生成任务还要区分整体画质与提示约束。FID 在特征空间比较两批样本的分布，CLIPScore 估计图文整体相似性，都难以指出哪一个物体的颜色错了。@fig-geneval 中，真实生成样本有背包和伞，目标检测阶段的两个物体条件已经满足；沿后半段看，颜色分类给背包紫色打勾，画面中的伞却没有一把被判成白色。GenEval 的这一例子 [[31]](#ref-31) 说明，按物体分解提示可以把错误定位到属性绑定，也能留下供人工检查检测器误判的中间证据。

![GenEval 官方示例中物体检测与颜色约束的两级判断（Ghosh 等，图 1）](images/geneval.png){#fig-geneval}

原图沿用作者项目发布的版本及其[许可说明](images/geneval-LICENSE.txt)。视频生成还需检查同一主体跨帧是否保持、运动是否连贯，VBench [[32]](#ref-32) 将这些因素拆成多维指标。WorldScore [[33]](#ref-33) 在给定相机轨迹等条件下测可控性、质量与动态变化。进一步到机器人操作，观察世界、预测动作后果与真正完成动作是三种实验。可以固定策略，在不同位置、背景光照和新物体上重复同一 LIBERO 操作任务 [[34]](#ref-34) ，分开报告成功、碰撞和超时。迁移到实机时，传感噪声、执行器误差与环境扰动会改变状态分布，应重新验收。

## 前沿能力与可靠性边界

测量能力上限，需要构造模型没有见过、又能让评价者复核的任务。测量可靠性下限，需要在看似简单的任务上系统搜索偶发退步。越接近这两个极端，总分越容易遮住决定性证据。

### 陌生环境、原创研究与长期记忆

ARC 的网格任务用少量输入输出示例限定潜在规则，再要求模型对新输入给出完整输出。ARC-AGI-3 将观察和行动结合，Agent 还需要在交互中找到目标、试探环境动力学，并在下一关复用规则。应记录通关以外的行动数、探索预算、跨关卡迁移和重复运行差异。科研任务同样有不同层次，HLE 检查专家已知答案，FrontierMath 检查困难数学目标的求解，RE-Bench [[35]](#ref-35) 给出可在环境中验证的研发目标。原创研究还包含选择有价值的问题、提出可证伪的假设、设计对照与独立复现实验，单一闭卷答案很难同时计量这些环节。

长期记忆的验证可用一条带时间戳的事实链。用户第一周住上海，第二周搬到成都，第三周问「寄到我现在的地址」；随后又问「上个月住在哪里」。评分器应同时检查新事实的覆盖、旧事实的时间范围及信息不足时的拒答。LongMemEval [[36]](#ref-36) 将跨会话推理、时间推理、知识更新和弃答等拆开测量；用相同会话流比较不同检索策略时，要冻结查询预算，并保存取回的证据。这样能区分存储失败、检索失败与已经读到证据却答错。

### 错误累积、恢复与能力下限

若任务有 $T$ 个必须成功的动作，链式法则给出的全程成功率为 $\prod_{t=1}^T P(A_t\mid A_1,\ldots,A_{t-1})$。在每步独立且成功率同为 $p$ 的教学设定中，它化为 $p^T$。取 $p=0.98$、$T=50$，全程成功率只有 36.42%。如果失败总能被检测、无损重置并允许独立重试一次，每步有效成功率变成 $1-(1-p)^2$，同一任务的成功率可升至 98.02%，每个到达的步骤期望消耗 $1+(1-p)$ 次尝试。

<iframe src="images/eval-lab.html#chain" title="必要步骤、单步正确率与一次重试的效果" style="width:100%;height:485px;border:0;display:block"></iframe>

[打开实验「必要步骤、单步正确率与一次重试的效果」](images/eval-lab.html#chain)

真实系统中的错误可能相关，错误退款也未必可以撤回。应在固定中断点注入可恢复事件，观察 Agent 是否识别异常、从正确状态继续、避免重复写入；同时记录恢复的额外轮数和不可逆副作用。在相同预算下区分首次成功率、恢复后成功率与多次运行全成功的比例，才能判断脚手架改善的是哪一种可靠性。

@fig-capability-bounds 底层的任务难度低，却可能有很高的可靠性要求。以单位换算为例，可以系统改变数值、措辞、表格布局和模态，按变体组报告最差组正确率，同时保留分母。一个版本在专家题上突破上限，仍可能因简单指令的格式回归而无法交付。Humanity’s First Exam [[37]](#ref-37) 用基础任务探索这一可靠性下限，该预印本把 544 条文本和多模态提示按每组四个变体组织。论文中排名靠前的五个模型单次正确率为 96% 至 98%，在题族层面要求四次均通过的指标上，五者平均为 85.8%。分组重新定义了成功事件，展示了换一种问法时的稳定性。

![能力上限、常规任务与可靠性下限](images/capability-bounds.png){#fig-capability-bounds}

## 评测可信度与数据闭环

如果测试集中的错题被原样放回训练，下一版在这些题上的分数就失去了独立验证的意义。@fig-feedback 从持续评测向下走到失败归因，再向左进入数据生产。这里传递的是失败机制，例如「遇到政策更新仍引用旧规则」，以及可在新任务上核验的假设。训练集可以生成新的政策版本与用户场景，发布门槛仍由隔离的任务检验。

![由失败归因驱动数据生产与独立回归](images/feedback.png){#fig-feedback}

数据隔离要早于切片。代码按仓库、提交关系与时间划分，文档按来源、版本及近重复簇划分，合成样本还需追踪教师看过的材料。精确哈希发现逐字重复，片段指纹或语义近邻召回疑似改写，再人工核验题干、解答及派生任务的重合。清除重叠后应同时报告受影响样本数、分领域得分与剩余样本难度；删掉一批简单题本身也会改变均值。反复看过的私有开发集同样可能被调参过程间接拟合。

评测还会因模型之外的原因失效。工具接口更新、环境依赖变化、参考答案错误或多个合法终态都会产生假回归。《Benchmarks as Software》 [[38]](#ref-38) 将任务维护视为有执行日志、变更历史与复核流程的软件工程。该研究审计 Terminal-Bench 2.0 时，在约三成任务中发现问题。修复后的 2.1 版与原版总体排名仍高度相关（Spearman 相关系数 0.958），个别模型却移动了三个名次。对选择发布版本的团队，这样的局部换位足以改变决策。修订评分器后，用同一批已保存输出分别跑新旧版本；环境行为改变则重放固定动作轨迹。版本交接时保留共同锚题，同时运行未曝光的新题，以分离能力变化和试卷变化。

最后一次验收应回到数据工程的决策。若数学专项分上升而通用能力退化，回到 5.2 调整数据配比；若学生模型只能复述教师答案，回到 5.3 改变蒸馏样本与验证过程；若视频问题在抽帧时已经丢失关键动作，回到 5.4 修复时间对齐。每次改动经过 5.1 的版本化流水线，留下数据修订、训练分支、发布基线与独立重测的对应关系。

## 总结与思考

开篇的 RL-C 候选在数学上提升了 15 分，却没有达到示例业务对安全与指令遵循的门槛，因此这次发布应回到合格分支中选。这个决定依赖四份可以复核的证据：共同协议下的同题差异、足以分辨变化的测量精度、业务要求的可靠性，以及得到一次成功交付所花的资源。保留这些证据，评测才能回答下一轮该改哪些数据、该给谁分配算力，以及什么时候值得把新版本交给用户。

## 参考与引用

HLE、Olmo 3、Signal and Noise、Fluid Benchmarking、RULER、SWE-bench、τ²-bench 与 METR 的论文图均使用作者原图，保留原图标签与配色。图注链接到具体版本和图号，八张原图均按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。


1. []{#ref-1}**研究论文** Turing，[**Computing Machinery and Intelligence**](https://doi.org/10.1093/mind/LIX.236.433)

2. []{#ref-2}**研究论文** Jones、Bergen，[**Large language models pass a standard three-party Turing test**](https://doi.org/10.1073/pnas.2524472123)

3. []{#ref-3}**研究论文** Liang 等，[**Holistic Evaluation of Language Models**](https://arxiv.org/abs/2211.09110)

4. []{#ref-4}**研究论文** Hendrycks 等，[**Measuring Massive Multitask Language Understanding**](https://arxiv.org/abs/2009.03300)

5. []{#ref-5}**研究论文** Rein 等，[**GPQA**](https://arxiv.org/abs/2311.12022)

6. []{#ref-6}**研究论文** Phan 等，[**Humanity’s Last Exam**](https://arxiv.org/abs/2501.14249)

7. []{#ref-7}**研究论文** ARC Prize，[**ARC-AGI-3**](https://arxiv.org/abs/2603.24621)

8. []{#ref-8}**研究论文** Zheng 等，[**Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena**](https://arxiv.org/abs/2306.05685)

9. []{#ref-9}**研究论文** Chiang 等，[**Chatbot Arena**](https://arxiv.org/abs/2403.04132)

10. []{#ref-10}**研究论文** Olmo Team，[**Olmo 3，§3.4–3.5**](https://arxiv.org/html/2512.13961v1)

11. []{#ref-11}**研究论文** Mayilvahanan 等，[**LLMs on the Line**](https://arxiv.org/abs/2502.12120)

12. []{#ref-12}**项目资料** Ai2，[**olmo-eval**](https://allenai.org/blog/olmo-eval)

13. []{#ref-13}**项目资料** EleutherAI，[**LM Evaluation Harness Task Guide**](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md)

14. []{#ref-14}**项目资料** OpenCompass，[**OpenCompass**](https://github.com/open-compass/opencompass)

15. []{#ref-15}**项目资料** UK AI Security Institute，[**Inspect AI**](https://inspect.aisi.org.uk/)

16. []{#ref-16}**研究论文** Heineman 等，[**Signal and Noise**](https://arxiv.org/abs/2508.13144)

17. []{#ref-17}**研究论文** Hofmann 等，[**Fluid Language Model Benchmarking**](https://arxiv.org/abs/2509.11106)

18. []{#ref-18}**研究论文** Chen 等，[**Evaluating Large Language Models Trained on Code，§2.1**](https://arxiv.org/abs/2107.03374)

19. []{#ref-19}**研究论文** Yao 等，[**τ-bench**](https://arxiv.org/abs/2406.12045)

20. []{#ref-20}**实验档案** Greg Kamradt，[**Needle In A Haystack，2023 年 GPT-4 128K 首轮 225 格评分**](https://github.com/gkamradt/needle-in-a-haystack/blob/021385d68d3202e37893e9d3cd29011c569abe30/original_results/OpenAI_Original_Results/OpenAI_OriginalResults.json)

21. []{#ref-21}**研究论文** Hsieh 等，[**RULER，v3**](https://arxiv.org/html/2404.06654v3)

22. []{#ref-22}**研究论文** Bai 等，[**LongBench v2**](https://arxiv.org/abs/2412.15204)

23. []{#ref-23}**研究论文** Jimenez 等，[**SWE-bench**](https://arxiv.org/abs/2310.06770)

24. []{#ref-24}**研究论文** Barres 等，[**τ²-bench**](https://arxiv.org/abs/2506.07982)

25. []{#ref-25}**项目资料** OpenAI，[**GDPval**](https://openai.com/index/gdpval/)

26. []{#ref-26}**研究论文** Kwa 等，[**Measuring AI Ability to Complete Long Software Tasks**](https://arxiv.org/html/2503.14499)

27. []{#ref-27}**项目资料** METR，[**Horizon v1.1 公开阈值及区间**](https://metr.org/assets/benchmark_results_1_1.yaml)

28. []{#ref-28}**研究论文** Yue 等，[**MMMU**](https://arxiv.org/abs/2311.16502)

29. []{#ref-29}**研究论文** Fu 等，[**Video-MME**](https://arxiv.org/abs/2405.21075)

30. []{#ref-30}**研究论文** Sakshi 等，[**MMAU**](https://arxiv.org/abs/2410.19168)

31. []{#ref-31}**研究论文** Ghosh、Hajishirzi、Schmidt，[**GenEval，图 1**](https://arxiv.org/html/2310.11513)

32. []{#ref-32}**研究论文** Huang 等，[**VBench**](https://arxiv.org/abs/2311.17982)

33. []{#ref-33}**研究论文** Duan 等，[**WorldScore**](https://arxiv.org/abs/2504.00983)

34. []{#ref-34}**研究论文** Liu 等，[**LIBERO**](https://arxiv.org/abs/2306.03310)

35. []{#ref-35}**研究论文** Wijk 等，[**RE-Bench**](https://arxiv.org/abs/2411.15114)

36. []{#ref-36}**研究论文** Wu 等，[**LongMemEval**](https://arxiv.org/abs/2410.10813)

37. []{#ref-37}**研究论文** Kelly 等，[**Humanity’s First Exam**](https://arxiv.org/abs/2611.39374)

38. []{#ref-38}**研究论文** Buchanan 等，[**Benchmarks as Software**](https://arxiv.org/abs/2611.08417)
