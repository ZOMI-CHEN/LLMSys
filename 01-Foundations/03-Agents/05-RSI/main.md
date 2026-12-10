<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# RSI 递归自改进

一次代码任务失败后，Agent 可以改写答案，也可以把测试插入以后每次生成代码的流程。前者只消耗当前任务的推理预算，后者改变了下一次任务的执行结构。如果 Agent 还能修改“如何诊断失败、如何生成新流程”的程序，并把修改后的程序交给下一轮继续使用，改进就进入了递归层。

本节沿着三个问题展开：如何在离散空间中搜索，哪些系统组件可以随搜索改变，以及如何用独立评价和计算预算检验改进。图中的路线表示研究对象的扩展，同一个系统可以同时采用图中的多种机制。

如 @fig-rsi-roadmap 所示，从上到下变化的是可编辑的对象。到了系统结构进化，工具、工作流和控制逻辑进入搜索空间。到了递归层，负责发起下一次改动的机制也成为候选的一部分。

![从任务内反思到模型与 Harness 联合进化。](images/rsi-roadmap.png){#fig-rsi-roadmap}

## 自我进化的基本原理

先从一次失败后的几种处理方式入手，区分输出修订、系统更新和改进机制的变化。

设一个编程 Agent 的第一次执行因为输入为空而失败。Self-Refine 可以根据异常修订当前答案。Reflexion 可以把“先判断输入是否为空”写入自然语言经验，供以后的尝试使用。Self-Rewarding Language Models 则让模型参与生成偏好信号，再通过训练更新权重。系统结构搜索还可以直接插入一个边界测试节点，使未来任务都走新的执行路径。三种反馈分别作用于输出、经验和权重，结构搜索作用于编排这些操作的程序。 [\[1\]](#ref-1) [\[2\]](#ref-2) [\[3\]](#ref-3)

用 $\mathcal A_t=(\theta_t,H_t,\Phi_t,\mathcal R_t)$ 表示第 $t$ 代系统。$\theta_t$ 是基础模型权重，$H_t$ 是运行任务时使用的 Prompt、工具、记忆和工作流，$\Phi_t$ 是组织搜索的机制。$\mathcal R_t$ 是研究状态，保存历史候选、父子关系、执行轨迹、评价分数与改进经验。时间下标计的是系统迭代轮次。令 $\mathcal D_t$ 包括执行轨迹、得分、资源用量和历史改动。冻结权重、固定改进机制时，结构更新写作

$$
H_{t+1}=\Phi(H_t,\mathcal D_t).
$$

更强的递归形式把改进机制也纳入可继承状态：

$$
(H_{t+1},\Phi_{t+1})=\Phi_t(H_t,\Phi_t,\mathcal D_t).
$$

这里把提案、测试和版本选择合写成 $\Phi_t$。实际系统可以只开放其中的提案策略，把评价协议和版本发布权留给独立控制器。一次迭代可能找不到合格候选，此时状态保持原版本。

如 @fig-rsi-two-levels 所示，上层将任务输入变成输出和执行轨迹。下层用轨迹发起候选修改，独立评价器决定该版本是否进入归档。沿回连箭头返回上层时，下一次执行使用的系统才发生变化。

![任务执行层与改进搜索层。统一计算闭环。轨迹进入外层搜索，评价决定是否归档，入选版本再用于任务执行。](images/rsi-two-levels.png){#fig-rsi-two-levels}

工程上一次评价至少需要确定任务及数据版本、候选版本、基础模型、工具权限和预算。即使两次运行的源码相同，只要服务端模型、随机种子或评价数据变化，两次分数就不能直接归因于候选代码。保留轨迹能帮助诊断失败，保留版本和评价协议才能重放比较。

## 反思优化与进化搜索

文本和程序无法直接用普通梯度下降更新。这一节从自然语言反馈讲到候选搜索和历史执行重放。

### 自然语言反馈与 TextGrad

模型训练利用 $\theta_{t+1}=\theta_t-\eta\nabla_\theta L$ 在连续参数空间移动。Prompt 和程序属于离散空间，目标仍可写成 $z^\star=\arg\max_{z\in\mathcal Z}F(z)$，但“给单元测试增加一个分支”或“替换工具调用条件”没有可直接使用的梯度。TextGrad 沿计算依赖传播自然语言批评，再用模型根据反馈改写变量。反馈提供修改方向，实际运行给出改动是否有效的证据。 [\[4\]](#ref-4)

例如，把一次工具调用拆成参数生成、实际执行、结果解释三个节点。正向执行保留每个节点的输入、操作与输出。若最终回答被判失败，TextGrad 的文本评价器可以先指出“答案用到了错误字段”。反向过程把评价连同当前操作的上下文交给反馈模型，分别问参数生成节点为何查错字段、解释节点为何没有检查返回类型。一个变量被多个操作使用时，来自下游的反馈可以汇总，再由文本优化器提出新的参数约束或 Prompt。冻结的变量仍参与正向计算，优化器只改被标为可更新的文本。

这条反馈链与反向传播相似之处是沿依赖定位责任。文本批评缺少数值梯度的链式法则，也可能给出错误归因。一次“更明确”的修改仍要与旧变量在相同用例上执行，确认错误减少且正常调用没有退化。

如 @fig-textgrad 所示，图左沿正向计算得到输出，图右沿反向依赖返回文本反馈。反馈可以越过最终回答，具体落到负责生成或传递错误信息的变量。

![TextGrad 原论文 v1 Figure 1。数值梯度与沿计算依赖生成的文本反馈对照。 [\[4\]](#ref-4)](images/sources/textgrad.png){#fig-textgrad}

### GEPA 的反思变异与候选选择

GEPA 从候选系统中选择一个父本，采样一批任务运行，收集与目标组件相关的推理、工具结果和评价反馈。反思模型可以从“检索返回空集合，后续节点仍按有结果分支处理”推导出具体修订。优化器先在采样任务上比较前后版本，再按更大评价集上的逐实例表现维护候选。论文还考察了候选合并，使两个版本中互补的修改有机会共存。轨迹用于诊断失败，评价器仍需实际跑候选。 [\[5\]](#ref-5)

GEPA 原论文 Figure 3 把单组件反思变异和候选合并画在同一个外层循环里。读图时，可以先找出谁产生候选，再区分用于快速筛选的样本与用于维护历史前沿的样本。 [\[5\]](#ref-5)

实作中，GEPA 为 Pareto 集中的任务实例记录历史最高分和对应候选，按候选在这些实例最优集合中出现的频次采样父本。一次反思变异针对父本中的一个 Prompt 组件，先在小批任务中运行父本，再把该组件的输入、输出和评价反馈交给反思模型。新 Prompt 在相同批次复测，过筛后再跑 Pareto 集，更新每个实例的最高分与候选索引。Merge 从互补候选的谱系中组合组件修改，当两条支路修改了不同组件时，可以沿共同祖先识别哪些变化能够合并。合并候选也要消耗实际评价预算。 [\[5\]](#ref-5)

Figure 2 的 HotpotQA 案例优化的是第二跳检索组件。初始指令把第一跳摘要作为生成后续查询的上下文；改进版本要求先定位第一跳漏掉的实体或关系，再为缺失证据单独生成查询，避免重述原题或取回同一证据。变化落实到哪一跳发什么查询，而非给整条链增加一个泛化的“仔细推理”要求。附录 K 进一步展示了 PUPA 中 Prompt 如何沿真实谱系逐步变化。 [\[5\]](#ref-5)

Figure 1 用 Qwen3-8B 比较 HotpotQA、IFBench 的搜索曲线，横轴为 Rollout 数，星标为留出题分数。图中 GEPA 在两项的曲线前段上升较快，最终留出结果也优于所比较的 MIPROv2、GRPO。GRPO 运行预算为 24,000 Rollout。给定一个 Rollout 上限应读同一横坐标处的结果，训练结束的星标则对应各方法实际结束位置；Rollout 数相同也不保证 Token、反思模型和 GPU 成本相同。 [\[5\]](#ref-5) [\[6\]](#ref-6)

可以用两个任务的分数演算平均值如何压掉候选之间的差别。

| 候选 | 任务 A | 任务 B | 平均分 |
|---|---:|---:|---:|
| P1 | 90 | 60 | 75 |
| P2 | 60 | 90 | 75 |
| P3 | 75 | 75 | 75 |
| P4 | 60 | 60 | 60 |

在二维 Pareto 定义下，若 $a$ 的两个分量均不低于 $b$ 且至少一个严格更高，就说 $a$ 支配 $b$。P1、P2、P3 构成这个例子的前沿。GEPA 的逐实例选择强调每个实例上的最高分，若这两列就是整个选择集，P1 和 P2 分别有单项最高分，P3 虽在二维前沿，却没有单项最高分。这个区别决定了搜索会从哪些父本继续产生子代。

### FunSearch 与 AlphaEvolve 的程序进化

FunSearch 固定问题求解的骨架，让模型提出其中的策略函数，再用自动评价器执行测试。候选写入程序库后，库中的高分和多样化样本又进入生成上下文。AlphaEvolve 扩大了可编辑程序的范围，可以让模型输出代码改动，由评价流水线逐级过滤和量化，记录正确性、质量或性能等指标。程序库使不同谱系的改动可以在各自局部区域内积累，也能为组合提供种子。 [\[7\]](#ref-7) [\[8\]](#ref-8)

在官方架构图中，Prompt Sampler 从程序库提取待改父本及历史参考，LLM Ensemble 生成补丁，Evaluator 执行逐级测试。通过快速检查的候选才消耗较高成本的全面评价，结果反过来更新程序库。多样化父本使搜索能沿不同的程序表示与优化思路继续。 [\[9\]](#ref-9)

以矩阵乘 Kernel 为例，候选可以改变 Tile $z=(T_m,T_n,T_k)$。评价先验证输出误差低于容差，再检查共享内存和寄存器限制，最后在固定 GPU、输入形状和预热协议下测延迟。较大 Tile 可重用更多数据，也可能挤压活跃线程块，令实际速度下降。候选应依代表性形状的实测排序；某一形状下的最优 Tile 不一定能迁移。这里演进的是外部程序，后续章节才把同一搜索方式用到 Agent 自己的代码。

DeepMind 报告了两种不同的成功标准。对 $4\times4$ 复数矩阵乘，系统找到只用 48 次标量乘法的算法，改进了 Strassen 方法递归两层所需的 49 次，评价要检查代数等价。对 Gemini 中一个矩阵乘 Kernel，目标是实测运行时间，官方报告该 Kernel 加速 23%，折算到端到端训练时间约减少 1%。前者改的是计算分解，后者还受内存访问、硬件并行与算子占总训练时间比例的约束。 [\[8\]](#ref-8)

双峰实验把目标函数限制在 101 个整数上，三种算法共享起点、随机种子与评价预算。贪心只从迄今最优点变异，Archive 从分桶保存的父本中采样，随机搜索在全域取点。默认 24 次重复中，随机搜索 24 次达到 0.99，贪心和 Archive 分别为 0 和 3 次。尝试缩短预算或调大变异范围，可以看到结果如何依赖搜索空间和变异能跨过的距离。

::: {.content-visible when-format="html"}
<iframe src="images/rsi-lab.html?panel=search" title="双峰目标与搜索轨迹" width="100%" height="735" loading="lazy" style="border:1px solid #d8e2eb"></iframe>
:::

### Dream-RSI 与历史搜索复用

GPU Kernel 的真实评价要编译、执行并测量。如果研究问题只是“优先探索哪条分支”或“什么时候提前停止”，让每个策略都从头触发这些执行，代价会迅速增长。Dream-RSI 将生成候选的基础 Agent 留在内环，把分支、并行和停止条件暴露为外部可编辑搜索策略。

在线阶段真实运行搜索，记录发现树上的候选、父子关系、耗时与评价结果。离线阶段把树整理为 Replay Simulator。新策略从相同入口开始，在历史中存在的边上重新安排读取顺序和分支预算，离线评分只读取已经保存的执行结果。它可以检验“先扩展第二条支路是否在同预算找到较好解”，无法为历史中从未生成的改动补造评价。

离线阶段选出的策略重新上线，在当前任务执行并产生新的发现树。新记录扩充下一轮可重放的空间，在线对照用来检查策略是否只学会走熟悉的历史支路。论文用 Kernel、数学优化、算法工程和 Harness 等任务研究这套闭环。真正节省的是反复执行候选的费用，历史覆盖不足时仍须投入在线探索。 [\[10\]](#ref-10)

## Agent 结构与 Harness 进化

把工作流写成计算图后，结构改动既会改变任务路径，也会改变关键路径、模型调用量和 Token 开销。

### 工作流作为计算图

令 $G=(V,E,O)$ 描述一个展开后的工作流。$V$ 是调用或本地操作，$E$ 表示执行先后与数据依赖，$O$ 是生成、审查、修订和聚合等算子。质量与代价可写成同一目标 $Q(G)-\lambda C(G)$，但需先约定 $C$ 的量纲。若有硬延迟 SLA，更合适的写法是最大化 $Q(G)$，同时约束 $T_{p95}(G)\le T_{\max}$。

如 @fig-rsi-topologies 所示，串行结构把评价与修订放在生成之后，增加关键路径长度。并行结构把多次生成放到同一阶段，等最慢的分支完成后才开始聚合。

![从单次生成到串行反馈和并行聚合的结构变化。](images/rsi-topologies.png){#fig-rsi-topologies}

若节点 $v$ 耗时为 $d_v$，且所有前驱完成后立即运行，完成时刻满足 $e_v=d_v+\max_{u\to v}e_u$，源节点的前驱项取零。关键路径是无限资源下的时延下界。对于 $P$ 个同质执行槽，另有工作量下界 $\sum_v d_v/P$，所以实际调度满足

$$
T_P\geq\max\left(T_\infty,\frac{\sum_v d_v}{P}\right).
$$

并行分支会增加总模型调用量，聚合也要读取分支输出。槽位不足时，相同结构还会表现为多个执行批次。此处将外部工具、队列与共享推理解码的干扰留在模型之外。

### ADAS 与 AFlow 的结构搜索

ADAS 的 Meta Agent Search 用代码表达 Agent，由元 Agent 参考历史设计和分数编写新 Agent，并让评价器运行新实现。AFlow 把搜索组织成树，树节点就是完整工作流。一次搜索从高分历史工作流及初始模板中挑父本，用 LLM 改 Prompt、节点连接或算子，再运行候选并沿树保存结果与修改经验。AFlow 的选择分布将均匀探索与得分偏好混合。对于 $n$ 个可选父本和分数 $s_i$，

$$
p(i)=\frac{\lambda}{n}+(1-\lambda)
\frac{\exp(\alpha(s_i-s_{\max}))}{\sum_j\exp(\alpha(s_j-s_{\max}))}.
$$

$\lambda$ 给弱候选保留探索机会，$\alpha$ 决定得分对选择的影响，减去 $s_{\max}$ 可以稳定指数计算。实验以验证子集指导结构搜索，再在测试集评价选中的工作流。相比单任务的树搜索，这里的树保留可以复用于后来任务的程序。 [\[11\]](#ref-11) [\[12\]](#ref-12)

论文 Figure 2 中，Node 持有模型调用参数，Operator 封装一组调用，例如编程求解或自洽聚合，Edge 来自程序中的数据、分支与顺序依赖。候选扩展提交的是一段可运行 Workflow。比如把一次生成替换为先审查再修订，调用图随定义改变，搜索树中只新增一个完整程序节点：

~~~python
def direct(task):
    return generate(task)

def reviewed(task):
    draft = generate(task)
    findings = review(task, draft)
    return revise(draft, findings)
~~~

这是教学代码。论文附录 C 则记录了 GSM8K 的真实版本演进：从第 1 轮到第 8 轮删除 Programmer，只依赖 Custom 和 ScEnsemble，该分支分数由 0.4873 降至 0.4336。删除可执行的计算路径虽然简化了程序，却损失了部分计算精度；树上的负结果为之后的扩展保留了依据。 [\[12\]](#ref-12)

### Meta-Harness 与执行框架进化

Meta-Harness 将可执行 Harness 代码作为外层搜索对象。提案 Agent 通过文件系统按需读取旧候选源码、分数和执行轨迹，避免每轮把整个历史压成一个摘要。比如，在检索增强调用中，它可以同时编辑何时检索、保留多少证据和怎样截断历史。论文在在线文本分类报告相对对照提高 7.7 个百分点并减少上下文 Token，在检索增强数学任务上也测了未见模型的迁移。搜索成本需要和上线后每任务节省的 Token 一起比较。 [\[13\]](#ref-13)

@fig-rsi-harness 的文件系统保存每一轮的代码、得分和轨迹。沿着提案、执行、落盘的箭头读图，下一轮既能通过得分找到候选，也能打开它的轨迹定位失败。

![Meta-Harness v1 Figure 2。提案端按需读取历史源码、执行轨迹和分数。 [\[13\]](#ref-13)](images/sources/meta-harness.png){#fig-rsi-harness}

作者在 TerminalBench-2 的 19 个困难任务子集公开了一次早期运行。起点 Terminus-KIRA 为 28.5%。下面从官方 Demo 的变更记录提取实际改动及该候选分数。正式论文的最终 Harness 来自另一次运行。

| 候选与轮次 | 软件变更 | 执行证据与得分 |
|---|---|---|
| Lean completion，第 2 轮 | 把任务完成前的验证简化为三个检查项 | 上一轮扩展边界测试的候选只有 26.3%，简化版达到 32.5% |
| Safe file inspection，第 3 轮 | 修改文件检查指令，优先用只读方式查看二进制内容 | 历史轨迹显示应用程序打开文件时可能产生写入，候选达到 40.4% |
| End-to-end as user，第 7 轮 | 在已有数据库副本检查的分支增加以目标用户身份验证及权限检查 | 候选达到 46.5%，同轮先画图再分析的分支为 34.2% |

这些分数评价的是各自的完整候选。要把收益归因于单条指令，需比较同一个父本上只应用该改动的候选。 [\[14\]](#ref-14) [\[15\]](#ref-15)

三种方法的最小编辑单位决定了评价运行时需要重新执行哪些组件。

| 方法 | 候选表示 | 可直接修改的计算结构 | 反馈 |
|---|---|---|---|
| GEPA | Prompt 配置 | 既有调用中的指令 | 轨迹与逐实例得分 |
| AFlow | 工作流代码 | 算子和连边 | 执行表现与树上修改经验 |
| Meta-Harness | Harness 软件 | 上下文、记忆及调用逻辑 | 文件化源码、分数和详细轨迹 |

### 结构变化如何影响资源

考虑同一批任务的三个实现。设 Generate 需要 2 秒，Review 需要 1 秒，Revise 需要 2 秒，Aggregate 需要 1 秒。单次生成耗时 2 秒，串行审查修订耗时 5 秒。三个生成分支采用一个槽时，并行结构实际耗时 7 秒；采用两个槽时是 5 秒；采用三个槽时是 3 秒。分支结构始终执行四次模型调用，增加槽位只改变调度时间。

把 Review 变成条件节点时，还需区分平均值和尾部。若只有 $r$ 比例的任务进入 Review、Revise，则平均模型调用数从 3 变成 $1+2r$。当慢路径出现频率超过 5%，它仍可决定 p95，即使平均成本已经接近单次生成。交互实验进一步比较分支数、槽位和输入输出 Token 对这组曲线的影响。

实验假定每个节点处理相同的基础输入，串行节点还读取直接前驱的输出，聚合节点读取全部结果。调整分支数和槽位后，可以从时序图检查等待发生在哪一批，再对照调用数、Token 和条件路径的 p95。

::: {.content-visible when-format="html"}
<iframe src="images/rsi-lab.html?panel=graph" title="可调工作流调度与 Token 开销" width="100%" height="855" loading="lazy" style="border:1px solid #d8e2eb"></iframe>
:::

## 递归自我改进 RSI

这一节沿 DGM 的版本归档展开，再用 Hyperagents 的迁移消融检验改进机制本身是否变强。

### Darwin Gödel Machine 的分支式继承

Gödel Machine 的设想是证明某次自修改的预期效用高于继续原有搜索，再执行修改。形式化证明依赖效用定义、环境假设和证明搜寻。基于 LLM 的系统通常采用经验评价：给修改后的程序一组可重复任务，比较其功能、成本和失败类型，并以独立验证决定是否继承。经验增益会受测量噪声和任务分布影响。 [\[16\]](#ref-16)

DGM 选择一个历史编程 Agent 作为父本，让父本修改自身实现，再评价子代的编程表现。可编辑对象包括运行工具、编辑接口和上下文处理。Archive 保留多个可作父本的版本，使搜索可以从较早的实现发散，避免每一轮都依赖当前分数最高的分支。论文比较了持续自修改、保留多条搜索路径等因素。其报告的 SWE-bench 表现从 20.0% 到 50.0%，Polyglot 从 14.2% 到 30.7%，对应论文的编程基准和运行设置。 [\[17\]](#ref-17)

如 @fig-rsi-lineage 所示，归档中的父本经自修改生成子代，子代独立评价后进入归档。后续轮次可以回到较早的节点，不必从最近一次修改继续。

![DGM v3 Figure 1。历史 Agent 经采样、自修改及评价后产生新的可继承分支。 [\[17\]](#ref-17)](images/sources/dgm.png){#fig-rsi-lineage}

**父本如何选择。** 对可继续编辑且未到满分的版本，以得分 $\alpha_i$ 和可编辑子代数 $n_i$ 计算权重 $w_i=\sigma(10(\alpha_i-0.5))/(1+n_i)$，随后归一化并有放回采样。已有较多后代的版本会被降权。即使一个分支暂时得分低，只要它能继续有效改写代码，归档仍使它可以充当下一代的跳板。

**候选如何进入历史。** 父本得到一次改写自身实现的任务，产生新的 Agent 仓库，随后以独立任务测子代。论文保留能完成代码编辑的子代，允许其中一部分暂时弱于父本。固定基础模型和外层评价的前提下，反复更新的是工具和执行程序。Sakana AI 记录过补丁验证、文件查看方式及编辑工具的变化，也记录了生成并排序多个解和保留失败尝试历史。补丁验证能在提交前发现无效补丁，多候选选择则把一次任务执行变成多次生成与额外筛选，收益和开销都需要计算。 [\[17\]](#ref-17) [\[18\]](#ref-18) [\[19\]](#ref-19)

如 @fig-dgm-results 所示，(a) 中每个节点是一版 Agent，节点颜色对应 SWE-bench 表现，边记录由哪个父本自修改而来。沿分支读图可以看到低分版本如何成为后续改进的起点。(b) 把同一次搜索按评价进程展开，回答何时找到了更高分的版本。

![DGM v3 Figure 3 的两个原始面板，纵向组合。 [\[17\]](#ref-17)](images/dgm-results.png){#fig-dgm-results}

论文在 80 轮里观察到 SWE-bench 由 20.0% 到 50.0%；Polyglot 搜索子集由 14.0% 到 38.0%，另在全量 Polyglot 上复测为 14.2% 到 30.7%。消融固定改写者时，早期仍能提高，随后趋于停滞；只保留最近版本时，局部失败会传到下一轮。额外贪心对照只取最佳父本，SWE-bench 达到 39.7%，低于完整方法的 50.0%。论文给出的单次 SWE-bench 完整运行估计约 22,000 美元，两种主要消融各约 10,000 美元，因此这是机制比较，不能据此等同算力预算。 [\[17\]](#ref-17)

### Hyperagents 如何检验元层改进

编程任务与修改 Agent 代码都需要编程能力，DGM 的强项可以同时服务于任务层和改进层。数学评分、论文评审和机器人奖励设计中的任务反馈与修改机制所需能力则各不相同。Hyperagents 将 Task Agent 和 Meta-Agent 放入可编辑的统一程序。Meta-Agent 能修改 Task Agent，也能改变产生未来修改的流程。DGM-H 将这套表示放进开放式搜索及继承循环，论文比较了编程、学术评审、奖励设计和数学评分等任务，迁移研究还评估了可编辑元层对生成后续改进的作用。 [\[20\]](#ref-20)

@fig-rsi-hyperagents 上半部分的 DGM 用固定过程构造自修改指令。下半部分将元 Agent 与任务 Agent 放进同一个可编辑程序。子代的任务程序负责跑评价，元程序则可以在后续被选作父本时生成下一次修改。

![Hyperagents v2 Figure 1，裁自 PDF 第 4 页。上方是 DGM，下方将任务与改进程序共同纳入可编辑 Agent。 [\[20\]](#ref-20)](images/sources/hyperagents.png){#fig-rsi-hyperagents}

对初始系统 $H_0$、任务分布 $\mathcal D$ 和资源预算 $B$，可用两个教学指标分开评价：

$$
Q(H)=\mathbb E_{x\sim\mathcal D}\operatorname{Score}(H,x),\qquad
I_B(\Phi,H_0)=Q(H_B)-Q(H_0).
$$

$H_B$ 是改进机制 $\Phi$ 在预算 $B$ 内选出并通过验证的版本。比较两个 Meta-Agent 时，两组从相同 $H_0$ 开始，使用相同任务划分、基础模型和计算预算，重复多个种子，再对末轮收益作配对比较。若要定位元层变化的贡献，还可交换两组的 Task-Agent 与 Meta-Agent，控制任务层已取得的增益。由此可以区分“这一版任务分数更高”和“它更容易产生下一版改进”。论文用的 Improvement@k 和这里按预算定义的 $I_B$ 各有其用途。

**如何隔离元层效应。** 在 DGM-H 正文实验里，外围的父本选择和评价仍由研究者控制；可编辑的是生成改动的 Meta-Agent。论文记录到元层会引入持久经验和性能跟踪。任务层也会变化，例如论文评审从一次模型调用变成带检查项和规则的多阶段评价。只看最终任务分数无法区分这两类收益。

Improvement@k 在迁移试验中冻结待测 Meta-Agent，让它从给定的任务 Agent 及后代生成至多 $k$ 个变体，以验证分数选中候选，再计算相对起点的测试增益。跨到奥数解答评分时，作者从五次源运行中取迁移候选，按差异所涉及的文件拆成仅迁移任务层、仅迁移元层、两者都迁移与都不迁移。50 次生成后，四组的测试增益中位数分别为 0.100、0.620、0.630 和 0.000。仅迁移元层几乎恢复了联合组的中位增益，支持这组实验中跨域收益主要来自改进程序。各次生成的 Token 和工具调用可能不同，因此 $k$ 是候选数预算；工程比较还需记录资源预算 $B$。 [\[20\]](#ref-20)

### 改进工作流与改进经验的继承

RSIFlow 从任务轨迹诊断瓶颈，据此选取面向组件的改进工作流。一次改进结束后，元 Agent 把经历压缩为组件技能和跨组件原则，再更新自己的 Harness。后续收益可以来自更准确的诊断，也可以来自更合适的工作流选择，需要通过保持任务 Agent 初始状态一致的对照来区分。 [\[21\]](#ref-21)

Self-Improvement Memory 的接收方也是优化器。其条目围绕反复出现的 Harness 问题保存理由、预期、结果和评价条件。更换数据集或策略模型时，旧 Harness 告诉优化器当前做了什么，记忆还告诉它为何这样做以及此前哪些变体失败过。论文的十次代码源运行配对延续中，加入记忆相对只继承 Harness 的末轮分数平均高 2.36 点。 [\[22\]](#ref-22)

### 自主研究与具身智能

一个较小的实验闭环可以把研究指令、可编辑训练实现和评价代码分开。Autoresearch 将约束写入 program.md，让 Agent 修改 train.py，由 prepare.py 提供固定数据与评价方法。实验记录验证指标、时间和显存。这个结构适合对比两次训练变更的成本。若需要测递归收益，另需开放改进机制的可继承状态，并为它设计独立对照。 [\[23\]](#ref-23)

在仿真机械臂中，Grounded RSI 对冻结模型的文本 Harness 提出修改，每条写入的环境事实需要有测量依据，并经静态检查和配对验证。论文报告留出任务中多通过 18 至 42 个（共 99 个），并指出多次运行未确证改进程序自身的优势。这些结果来自仿真执行，真机的速度、力矩和碰撞限制需要独立验证，接受 Harness 的门槛也应在任务分数之外单独规定。 [\[24\]](#ref-24)

## 模型与系统联合进化

从 SEAL 的权重适配走到模型与 Harness 联合更新，考察同代配合和跨代不兼容怎样出现在评测数据里。

### SEAL 的双层优化

SEAL 让模型为当前上下文生成 Self-Edit。Self-Edit 可以给出合成训练数据或适配设置，再在内层更新模型并测下游效果。外层学习如何产生更有用的 Self-Edit。用 $\psi$ 表示生成策略，$z$ 表示 Self-Edit，$\operatorname{Adapt}$ 表示内层适配，有

$$
z\sim\pi_\psi(\cdot\mid x),\quad
\theta'=\operatorname{Adapt}(\theta,z),\quad
J(\psi)=\mathbb E_{x,z}\big[R(\theta',x)\big].
$$

论文实现以 ReST$^{\mathrm{EM}}$ 采样并筛选成功的编辑，再通过监督微调提高其概率。知识注入实验在多个内层种子上评估候选 Self-Edit。外层的一次候选评价已经包含一次或多次模型适配与推理，因此其预算单位与仅修改 Prompt 的搜索有明显区别。 [\[25\]](#ref-25)

如 @fig-rsi-seal 所示，同一个输入可以产生多个 Self-Edit。内层分别应用这些编辑并测更新后的模型，外层再根据下游表现提高有效编辑的生成概率。

![SEAL v2 Figure 1。内层应用 Self-Edit，外层按更新后的下游表现学习。 [\[25\]](#ref-25)](images/sources/seal.svg){#fig-rsi-seal}

### RSI-Env 的持久研究环境

模型学习会改变旧 Harness 的调用成功率，Harness 又影响生成的数据、轨迹和采样分布。RSI-Env 允许两者共同演进并保留研究状态，由独立 Host Controller 管理服务、评价和版本。Self 设置将接受的模型—Harness 组合交给下一轮继续研究。Open-General 不提供目标基准反馈，Capability-Directed 给出能力方向，Benchmark-Guided 则提供基准目标与反馈。Open-General Self 从 Qwen3.8-27B 出发，在论文设置中把 GPQA Diamond 从 65.2% 提升到 73.2%，AIME 2026 从 53.3% 到 56.7%。 [\[26\]](#ref-26)

**研究状态与发布边界。** Improver 在沙箱里阅读历史、试训、编辑 Harness，失败的试验也可以留下日志。Host Controller 单独持有私有评价数据，提供训练与模型服务，检查提交组合的有效性和可运行性，然后注册版本。草稿与已接受系统分离，所以下一轮既可继承有效版本，也能回看失败记录。 [\[26\]](#ref-26)

RSIGym 把训练、推理、Rollout、评价和受控执行封装成可调用服务，用共享预算和权限比较数据、Harness 或联合编辑。其 RSI-Index 衡量不同基准的剩余差距有多少被关闭，和直接平均百分点回答的问题不同。 [\[27\]](#ref-27)

### 模型与 Harness 失配

新 Harness 如果把单工具调用改成结构化的多阶段接口，旧模型可能仍按老格式输出。新模型也可能只在训练期间使用的新接口上学会某类行为，接回旧 Harness 后就失去收益。2026 年 10 月的 CoEvo-RSI 研究用 TIMR 统计可观察的失配：把调用不可用工具、破坏接口契约或输出无法解析的轮次计入分子，以所有模型轮次为分母。每轮最多记一次，后续恢复也不抹去这次失配。候选模型与 Harness 配对验证后才推进版本。TIMR 能诊断协议错误，对于格式正确却做出错误判断的情况仍需任务分数。 [\[28\]](#ref-28)

2026 年 12 月的同名框架关注更新越多之后该把新轨迹分给哪一侧。它先在相同任务面板测量一侧更改前后的表现，扣除仅由有限 Rollout 产生的预期绝对差异；再由失败归因判断模型和 Harness 各自的修改机会，并用既往干预结果校准归因。按这两类证据给轨迹排序，可以把样本投入仍有修复空间的一侧。论文在 Terminal-Bench 2 的校准附录中报告，归因与配对干预结果的符合率从 58% 到 74%，仍存在错分。 [\[29\]](#ref-29)

每轮先固定 $H_t$ 更新 $\theta_t$，再固定新模型 $\theta_{t+1}$ 更新 Harness。以接收组件 $a$ 为例，论文用 $w_a(x)=\Delta^{\bar a}(x)+\beta_t\mathbf{1}[b(x)=a]$ 给任务 $x$ 分配权重。$\Delta^{\bar a}$ 是对侧刚发生的变化强度，既包含校正后的成功率变化，也包含按成功样本数折减的 Token 差异，因此明显回退也会进入研究视野。$b(x)$ 由失败轨迹投票得到，$\beta_t$ 随此前干预的证据强度调整。模型训练按权重采样，Harness 生成器收到按证据筛出的任务记录。控制归因可靠性可以防止连续几轮把失败都送给同一侧。

可用四格实验区分贡献。对同一评价器测 $Q_{00}=Q(\theta_0,H_0)$、$Q_{10}=Q(\theta_1,H_0)$、$Q_{01}=Q(\theta_0,H_1)$、$Q_{11}=Q(\theta_1,H_1)$。模型与 Harness 的交互项为

$$
\Delta_{\mathrm{int}}=Q_{11}-Q_{10}-Q_{01}+Q_{00}.
$$

正值表示联合增益超过两项独立增量的和。若新旧组件接口不兼容，必须先定义共同接口，否则交叉组合没有可解释的分数。RSIGym 把训练、推理、Rollout、评价和受控执行封装成可调用服务，用共享预算和权限比较数据、Harness 或联合编辑。其 RSI-Index 衡量不同基准的剩余差距有多少被关闭，和直接平均百分点回答的问题不同。 [\[27\]](#ref-27)

@fig-coevo-compat 的对角线给出实际访问过的同代组合，非对角线给出模型和 Harness 的交叉配对。沿同一行移动可以固定模型，直接观察换用不同世代的 Harness 时成功率怎样变化。

![长周期 CoEvo-RSI v1 Figure 2。Terminal-Bench 2，同一运行阶段的模型与 Harness 交叉配对，三种子。 [\[29\]](#ref-29)](images/sources/coevo-compat.png){#fig-coevo-compat}

按附录 O 的实际矩阵取第 0 和 13 轮，$Q_{00}=23.8$、$Q_{10}=29.5$、$Q_{01}=26.1$、$Q_{11}=35.4$，单位均为百分比。故 $\Delta_{\mathrm{int}}=35.4-29.5-26.1+23.8=3.6$ 个百分点。但把第 40 轮 Harness 接到第 13 轮模型，表现是 33.0%，比其匹配版 35.4% 低 2.4 个百分点。四格正交互和跨代回退可以同时出现。若生产版本需要回滚，应优先按已验证的成对检查点回退。 [\[29\]](#ref-29)

@fig-coevo-progress 改为沿轮次读留出成功率。这样可以比较各方法何时开始领先、何时趋平，以及早期增益有没有在后段回落。

![长周期 CoEvo-RSI v1 Figure 1。Terminal-Bench 2 与 SearchQA 的 40 轮留出集成功率，比较方法共享运行和 Rollout 上限。 [\[29\]](#ref-29)](images/sources/coevo-progress.svg){#fig-coevo-progress}

在两项任务上，该方法早期落后于若干对照，约第 18 轮后反超。部分对照先快速改善、后饱和甚至回落；同样的累计轮数因此可能对应不同的轨迹分布和失败责任。终点之外应读后段斜率、峰值到终点的回撤和重复种子波动，才能区分持续改善与一次高分。这里比较的是论文统一框架下的基线改编。 [\[29\]](#ref-29)

Self-Play 可以用当前策略生成对手、题目或反馈，再用交互结果训练策略。它主要改变数据分布和权重。要检验 Harness 与权重是否相互促进，仍需分别测模型更新、Harness 更新及两者联合的对照，并固定评价数据。

同样的接口分解可用于多模态系统。图像或视频模型的候选可能改动 Diffusion 采样调度、时序编码与后处理；语音系统可能改动端点检测、识别和 LLM 的交界；世界模型与机器人任务还要比较闭环的长期行为。代价量纲随之改变，例如评估视频要计帧数和去噪步数，语音应记录实时率，机器人实验还要计交互步数、重置时间与约束违例。这些是可检验的扩展方向。

## 进化稳定性与系统分析

候选搜索会放大测量噪声，也会增加部署负担。这一节从正则化和独立评价推到算力、带宽和摊销。

### 正则化候选生成与接受

用 $\widehat Q_t$ 排序时，改动越多越难知道是哪一处产生收益。RRSI 让提案预算随轮次退火，按历史鼓励未探索方向；评价侧由 Critic 筛基准特化修改，Pruner 标记长期未产生收益的组件，供后续提出删减。可以用教学目标 $\widehat Q(H')-\lambda C(H')-\mu D(H',H_t)$ 理解对运行成本和改动量的偏好，其中 $D$ 衡量修改范围。论文的具体实现通过提案及选择约束实现正则化。 [\[30\]](#ref-30)

提案侧的三个约束解决不同的问题：

- **Annealed Update Sparsity** 限制每个候选可同时更改的机制数，后期减少修改额度，便于从评价结果判断是哪一处起作用。
- **Evidence-Aware Credit Assignment** 记录修改组件、假设、源码 diff、得分和成本变化。相同机制曾经无效时，需要新证据解释为什么值得再试。
- **Structured Exploration** 在最近数轮收益落入噪声带时，留出提案额度给本次搜索还没试过的组件，防止不断重复改同一段 Prompt。

选择侧首先做 **Leakage Screening**，检查差异是否直接编码题目或答案。**Stability-Aware Acceptance** 允许候选在重复运行基线估出的噪声带 $\delta$ 内波动，但要求 $\widehat S(H')\ge S^\star-\delta$，以历史最高分 $S^\star$ 为锚，避免小幅退步累积。明显超过噪声的得分收益 $\Delta S>\delta$ 还必须通过 **Complexity-Aware Acceptance**，相对成本增幅 $\Delta C$ 不超过 $\beta_0+\beta_1\Delta S$。最后用 **Structural Pruning** 标记长期未产生正收益的组件，作为后续删除提案，再用评价确认删减是否可接受。

论文 Table 2 的工作区消融中，移除选择侧约束，进化集分数由 90.5 提高到 91.5，OOD 平均分从 43.6 降到 41.0，Token 成本约增加一半。这个对照说明应同时记录训练反馈、独立泛化与成本。 [\[30\]](#ref-30)

进化集供优化器反复查看；验证集用于晋级，若反复使用也会形成选择偏差；留出集只在冻结选择之后测量；OOD 集还要改变任务族、模型或工具环境。比较基线与候选时，让两者共享任务和可控随机性，在任务层计算配对差值，并用跨任务和跨种子的变化估计不确定性。版本记录包括候选差异、依赖、评价数据哈希、预算与结果；启用新版本之前同时保留可回滚的模型和 Harness。

### 评价噪声为何会被放大

假设所有候选的真实成功率都等于 $p$。每个候选在 $n$ 个独立题上评价，$K_i\sim\mathrm{Binomial}(n,p)$。从 $m$ 个独立候选里按最高分选一个，令 $M=\max_i K_i$，单候选分布函数为 $F(k)$，则

$$
\Pr(M\le k)=F(k)^m,\qquad
\mathbb E[M/n]=\frac{1}{n}\sum_{k=0}^{n-1}\big[1-F(k)^m\big].
$$

独立留出集的条件期望仍为 $p$。候选数越多，最大值越高；题目越多，单候选抽样方差 $p(1-p)/n$ 越小。真实工作流经常共享题目和父本，候选误差相关，公式里的独立性只对应这里的教学模型。

默认设置中，100 个候选各做 50 道题，真实成功率都为 60%，选择集上最佳者的期望为 76.82%。曲线比较不同样本量，独立集期望恒为 60%。结果来自上式的二项尾和。

::: {.content-visible when-format="html"}
<iframe src="images/rsi-lab.html?panel=noise" title="样本数和候选数如何影响选择偏差" width="100%" height="450" loading="lazy" style="border:1px solid #d8e2eb"></iframe>
:::

### 进化计算预算与部署成本

令 $N_g$ 为搜索轮次，$N_c$ 为每轮候选数，$N_t$ 为每个候选的评价任务数，$L$ 为每任务经过模型处理的 Token 数，重复试验时还要乘每任务 Rollout 数 $R$。设每轮每候选的提案消耗 $L_p$ Token，单模型生成和评价的总量可近似写成

$$
T_{\rm eval}=N_gN_cN_tRL,\qquad
T_{\rm proposal}=N_gN_cL_p,\qquad
F_{\rm proxy}=2P_{\rm active}(T_{\rm eval}+T_{\rm proposal}).
$$

$2P_{\rm active}$ 是每 Token 的参数乘加代理。全书贯穿模型的激活 Backbone 为 50,416,609,280（Dense）和 39,340,422,144（A40 MoE），其中包含查表参数，因此这个代理不能当成实际算子 FLOPs。额外 80B N-gram 表按访问条目处理，不能整表乘进 $P_{\rm active}$。静态权重完全驻留时，BF16 权重字节数可按完整参数量乘 2 估算，约为 261 GB 和 1,163 GB，尚未计 KV、通信缓冲及运行时。 [LLMSys 模型规格](../../../model-spec.md)

若 $N_g=20$、$N_c=8$、$N_t=50$、$R=1$、$L=4096$，只计评价就是 8,000 次执行和 32,768,000 Token。Dense 与 MoE 的前向代理分别约 3.30 EFLOP 和 2.58 EFLOP。MoE 的激活参数较小，但它的全部权重驻留需求更大，专家分派通信、负载不均和长上下文索引也可能改变实际速度。联合进化还要为每个训练候选计入反向传播、优化器、检查点及服务切换。单用前向代理无法推断 GPU 小时。

设离线搜索额外投入 $S$ 元，旧版和新版每任务成本分别为 $c_0,c_1$。当 $c_1<c_0$ 时，部署 $N$ 个任务后的净节省为 $N(c_0-c_1)-S$，盈亏平衡量为 $S/(c_0-c_1)$。例如，离线投入 2,000 元、每任务降本 0.04 元，需要 50,000 个任务回收。若新版更贵，应把成功率提升折成每任务业务收益，与单位成本增量一起算，并另查延迟、吞吐与留出集是否满足部署要求。两种参考模型的前向代理应先按实际推理价格或测得吞吐换成同一货币单位，再用于摊销。

计算代理只描述乘加规模。Decode 的单步延迟还取决于权重从 HBM 读出、以及 MoE 为专家派发和汇总激活的时间。实验把 Dense 的计算路径和 MoE 的 Router → Dispatch → Experts → Combine 并排解释。修改批大小 $b$ 后，在每 Token 均匀选择 $k=16$ 个不同专家、Token 间独立的假设下，单层期望触达的专家数为 $256[1-(1-16/256)^b]$。同一步中，同一个专家的权重按读一次计。因此 MoE 的权重流量随批内专家并集增长，Dense 的权重读取代理则保持不变。

跨卡派发的字节数按 $2b\cdot 6144\cdot16\cdot48\cdot r$ 计算，$2$ 为 BF16 的字节数，$r$ 为跨卡比例。合并按相同的字节量估算。各条形的时间分别用流量除以对应的有效聚合带宽，表示各传输环节的理想下界。实验假设权重每步由 HBM 读取，忽略 KV、缓存命中、拓扑拥塞和算通重叠。比对时先降链路带宽，再增加批大小，可以看到跨卡传输变化和权重流量上升是两种不同的瓶颈。参数采用本书参考配置。 [LLMSys 模型规格](../../../model-spec.md)

::: {.content-visible when-format="html"}
<iframe src="images/rsi-lab.html?panel=cost" title="搜索轮次与前向计算预算" width="100%" height="875" loading="lazy" style="border:1px solid #d8e2eb"></iframe>
:::

[单独打开实验页](images/rsi-lab.html) · [仿真源码](images/rsi-lab.mjs) · [Node 校验](images/rsi-check.mjs) · [Python 数值复核](images/rsi-check.py)

在本节目录运行命令即可复现默认结果。浏览器与 Node 共用同一份仿真源码。Python 用组合数独立计算二项尾和，并按模型规格复核计算量。

~~~bash
node images/rsi-check.mjs
python3 images/rsi-check.py
~~~

## 总结与思考

反思优化用执行轨迹指导文本和程序搜索，工作流与 Harness 搜索让这些修改跨任务保留，递归自改进又把产生修改的机制纳入可继承的系统状态。模型与 Harness 一起更新时，历史检查点的交叉配对能识别兼容性回退。要归因一次提升，应同时测量独立数据上的任务收益、同起点同预算下产生后续改进的能力，以及从候选生成到线上执行的成本。

## 参考与引用

以下资料对应正文的索引。图源、论文版本和许可均记录在本节的 reference.md。

- <span id="ref-1">[1]</span> [Self-Refine](https://arxiv.org/abs/2303.17651)
- <span id="ref-2">[2]</span> [Reflexion](https://arxiv.org/abs/2303.11366)
- <span id="ref-3">[3]</span> [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020)
- <span id="ref-4">[4]</span> [TextGrad](https://www.nature.com/articles/s41586-025-08661-4) · [v1 Figure 1 原图](https://arxiv.org/html/2406.07496v1/figure_1.png)
- <span id="ref-5">[5]</span> [GEPA 算法与附录](https://arxiv.org/html/2507.19457v2) · [v2 Figure 3 原图](https://arxiv.org/html/2507.19457v2/FullGepa.png) · [HotpotQA 原曲线](https://arxiv.org/html/2507.19457v2/HotpotQABench_qwen3-8b_True_rollout_vs_score.svg) · [IFBench 原曲线](https://arxiv.org/html/2507.19457v2/IFBench_qwen3-8b_True_rollout_vs_score.svg)
- <span id="ref-6">[6]</span> [复现 Artifact](https://github.com/gepa-ai/gepa-artifact)
- <span id="ref-7">[7]</span> [FunSearch](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/)
- <span id="ref-8">[8]</span> [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)
- <span id="ref-9">[9]</span> [DeepMind 官方系统图](https://lh3.googleusercontent.com/mUd0dQneyWkX6ohzKGk0dE4-vJaSgvgYGPFjWC2krhVWILtIiMFkSxz8OWA3ug17ZzUd61rKPuHFWafiuVJ2j9IVFzHSlklrd5ykNk3t_AZno9gXBfU=w1440)
- <span id="ref-10">[10]</span> [Dream-RSI v2 方法](https://arxiv.org/html/2609.14858v2) · [Figure 1 搜索闭环](https://arxiv.org/html/2609.14858v2/Dream-RSI-latest.png) · [Figure 2 Replay](https://arxiv.org/html/2609.14858v2/HRS-latest.png)
- <span id="ref-11">[11]</span> [ADAS](https://arxiv.org/abs/2408.08435)
- <span id="ref-12">[12]</span> [AFlow §3 与附录 A](https://arxiv.org/html/2410.10762v4) · [AFlow v4 Figure 2 原图](https://arxiv.org/html/2410.10762v4/FORMULATION.png) · [Figure 6 搜索树](https://arxiv.org/html/2410.10762v4/case_study.png)
- <span id="ref-13">[13]</span> [Meta-Harness](https://arxiv.org/abs/2603.28052)
- <span id="ref-14">[14]</span> [官方 Demo](https://yoonholee.com/meta-harness/)
- <span id="ref-15">[15]</span> [逐轮数据](https://yoonholee.com/meta-harness/static/data/evo.js)
- <span id="ref-16">[16]</span> [Gödel Machines](https://arxiv.org/abs/cs/0309048)
- <span id="ref-17">[17]</span> [DGM 方法、结果与补充实验](https://arxiv.org/html/2505.22954v3)
- <span id="ref-18">[18]</span> [Sakana AI 组件演示](https://sakana.ai/dgm/)
- <span id="ref-19">[19]</span> [官方动画](https://sakana.ai/assets/dgm/dgm-animation.gif)
- <span id="ref-20">[20]</span> [Hyperagents v2，方法与迁移消融](https://arxiv.org/pdf/2603.19461v2) · [Hyperagents v2 §5.2、附录 D.3 与 Table 4](https://arxiv.org/pdf/2603.19461v2#page=39)
- <span id="ref-21">[21]</span> [RSIFlow](https://arxiv.org/abs/2610.21791)
- <span id="ref-22">[22]</span> [Self-Improvement Memory v2](https://arxiv.org/abs/2611.18856v2)
- <span id="ref-23">[23]</span> [Autoresearch 项目](https://github.com/karpathy/autoresearch)
- <span id="ref-24">[24]</span> [Grounded RSI of Robot Agents v2](https://arxiv.org/abs/2611.39595v2)
- <span id="ref-25">[25]</span> [SEAL 方法和附录](https://arxiv.org/html/2506.10943)
- <span id="ref-26">[26]</span> [RSI-Env 实验设置](https://arxiv.org/html/2611.01736v1) · [RSI-Env v1 Figure 1 原图](https://arxiv.org/html/2611.01736v1/framework.svg)
- <span id="ref-27">[27]</span> [RSIGym](https://arxiv.org/abs/2610.10310)
- <span id="ref-28">[28]</span> [When Harnesses Evolve, Which Models Should Follow? v1](https://arxiv.org/html/2610.25078v1)
- <span id="ref-29">[29]</span> [长周期 CoEvo-RSI v1 §2 与附录 N](https://arxiv.org/html/2612.06756v1) · [CoEvo-RSI v1 附录 O](https://arxiv.org/html/2612.06756v1#A15)
- <span id="ref-30">[30]</span> [RRSI v3](https://arxiv.org/html/2609.24972v3) · [正则化架构原图](https://arxiv.org/html/2609.24972v3/pipeline.png) · [三个领域的泛化实验原图](https://arxiv.org/html/2609.24972v3/main_results.svg)
