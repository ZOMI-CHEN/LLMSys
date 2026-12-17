<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.4 多 Agent 协作 (DONE)

::: {.source-credit}
By ZOMI
:::

企业资料检索、代码与测试协同、视频制作有一个共同的变化：模型可以根据中间结果继续调用工具，一个请求可能展开为多条需要追踪的工作流。研究任务要同时拓宽线索和核验证据，代码任务要协调独立改动和共享测试环境，视频任务需要对齐脚本、镜头和音频。一个 Agent 的工作上下文、并发决策能力与权限范围都有限。任务可拆时，多个执行者可以独立探索并局部收敛，再把可核验的产物交给协调者。

Anthropic Research [[1]](#ref-1) 让主 Agent 按研究方向分派查询，子 Agent 单独检索、保存证据，再把结果交回汇总。软件工程也会分叉，但共享代码和测试让交接更强调隔离和验收。Codex 的子 Agent [[2]](#ref-2) 可承接独立调查与验证，Claude Code Agent Teams [[3]](#ref-3) 的队友可通过共享任务列表和消息协作。DeerFlow [[4]](#ref-4) 将主流程、子 Agent 和工具组织在线程级工作区里，同一套执行架构也能处理多模态任务。

以 Google Cloud 的研究助手参考架构 [[5]](#ref-5) 为例，@fig-research-architecture 把用户交互和专业执行分开。协调端可把任务交给远端 Agent，并接收各分支的结果。这个结构与 Anthropic Research 的并行调查解决同一类问题，执行者需要独立处理证据，又要在任务结束前合并。

![Google Cloud [[5]](#ref-5) 官方多 Agent 研究助手用例。](images/google-multiagent-research.png){#fig-research-architecture width="75%"}

本节用三份技术报告的规格对照来观察这套结构。三份报告可以独立追到脚注，汇总前需要核对版本和定义。分叉位置由依赖与并行机会决定，汇合位置由证据的交付和验收契约决定。

## 多 Agent 架构与组织

先从三份报告的依赖关系出发，区分执行者之间可以怎样联系，以及某一次任务实际上怎样并行推进。

### 从单 Agent 到协同智能

单 Agent 可以同时发起三次文档读取。工具并发缩短了 I/O 等待，接下来仍由同一个决策循环判断去哪一页追查。把每份报告交给一个 Worker 后，每个 Worker 都能根据刚读到的脚注决定下一步行动。多个 Worker 可以共享一份模型权重，保有各自的角色指令、可用工具、任务状态与上下文。比较系统时应保留单 Agent 工具并发这组基线，否则容易把工具并发的收益全部归给多 Agent。

即使调查可以并行，汇总仍要等所需证据全部就绪。@fig-agent-coordination 的两种路径把这一同步点放在不同位置。

![同一决策流与三个局部决策流的分派、汇总和验证](images/agent-coordination.png){#fig-agent-coordination width="75%"}

### Agent 组织拓扑与执行模式

按 Google Cloud 的组织模式 [[6]](#ref-6)，独立探索适合先收集未经相互影响的候选。中心化组织把分派与验收集中到 Coordinator，便于统一口径，却会在汇总处排队。去中心化允许持有互补证据的两个 Worker 直接交换信息；层次化把局部汇总交给组长，可减少根节点直接读取的材料。混合拓扑可让组内直接沟通、组间经组长交接。同一张星形图既可以依次点名，也可以一次派出全部 Worker。组织图规定可走的边，实际执行轨迹还取决于数据何时就绪。

@fig-org 中，层次化组织可以减少主协调者的直接扇入，代价是部分证据需要多一次交接。

![独立、中心化、去中心化、层次化、混合与动态组织结构](images/organization-topologies.png){#fig-org}

| 执行方式 | 派发时机 | 汇合点 |
| --- | --- | --- |
| Sequential | 前一阶段产物确认后 | 每阶段交付时 |
| Parallel | 多个输入分别就绪后 | 依赖全部结果的节点 |
| Coordinator | 协调者按当前状态派发 | 中心统一验收 |
| Hierarchical Decomposition | 各局部协调者递归拆解 | 各层先局部汇合 |

Google 的模式图 [[6]](#ref-6) 沿调用方向组织。读图时，可以把每条箭头映射为任务依赖、委派或返回。同一个 Coordinator 可以按就绪事件派发，也可以每层等齐才派发，后者的额外等待将在算例中出现。

顺序与并行的主要变化是依赖是否允许同时执行。协调者模式把选择执行者的决定推迟到请求到达时，层次分解则把一部分派发权交给下一级协调者，见 @fig-execution-patterns。

![顺序、并行、中心协调和层次分解四种执行方式。Google Cloud [[6]](#ref-6) 官方架构分图。](images/google-execution-patterns.png){#fig-execution-patterns}

### 任务依赖图与协作计算图

设 $G_T=(V_T,E_T)$ 表示产物之间的先后依赖，$G_A=(V_A,E_A)$ 表示执行实体间允许的通信关系。分配函数 $\phi:V_T\to 2^{V_A}$ 将每项任务映射到执行者集合。例如，提取一行参数可以只分给一个人，核对这一行却可以由两人独立完成。同一 Worker 也可以先后处理两份报告。

如 @fig-mapping 所示，左侧实线连接有产物依赖的任务，右侧实线表示 Agent 之间的协作关系，虚线把具体任务映射给执行者。调度器沿左侧释放后继，运行时沿右侧交接。

![从任务前驱关系映射到执行者及其交接关系](images/task-agent-mapping.png){#fig-mapping width="75%"}

执行器维护未完成前驱计数。计数归零时将任务放入就绪队列，领取任务时原子地登记运行中的尝试编号。完成事件只有在编号匹配时才能提交结果并释放后继；超时重派后迟到的旧结果因此无法覆盖新版。若分支失败，应按依赖关系阻止下游读取半成品。固定 DAG 没有环，多轮反馈可逐轮展开，每次展开消耗轮次和预算。

执行器可以先在一次事务中写入领取状态和待投递记录，由发送器按尝试编号投递。这样调度器在领取后崩溃，恢复时仍可找到没送出去的任务。如果工具已经写入外部系统，重派时应按原任务和操作的稳定标识去重。AutoGen [[7]](#ref-7) 的可编程对话提供基于消息的组合方式，MetaGPT 的 SOP [[8]](#ref-8) 强调按角色传递结构化产物。两者都需要确定下游何时能消费上游结果。

```python
while graph.has_pending_work():
    for task in graph.claim_ready(limit=free_slots()):
        worker = choose_feasible_worker(task)
        dispatch(worker, task, attempt=task.attempt)
    event = await completion_queue.get()
    if graph.accepts(event.task_id, event.attempt):
        graph.commit(event)
```

设节点耗时之和为 $W$，最长依赖路径为 $L$。相同速度的 $N$ 个执行槽在时间 $T$ 内至多完成 $NT$ 的工作，任何一个槽都无法绕过串行依赖，故 $T\ge\max(W/N,L)$。三份材料分别用 8、12、10 秒，再用 2 秒验收，$W=32$ 秒，$L=14$ 秒。三槽同时起跑恰好达到下界，但三个槽累计有 $3\times14-32=10$ 槽秒空闲。给慢分支再分一个槽，只有在其内部也能拆分工作时才会改变关键路径。

再给三条提取支路各加一次局部复核，分别耗时 5、2、3 秒。图中的大写 A、B、C 表示提取，小写表示对应的复核，V 表示最后两秒验收。若规定三份都提取完才开始复核，最早完成提取的 A 会多等四秒。移除层间屏障后，A 在第八秒开始复核，第十三秒交付；此时关键路径落到 B，其提取和复核合计十四秒。

串行、三槽分层屏障、三槽异步就绪分别需要 42、19、16 秒，对应空闲时间为 0、15、6 槽秒。若增加每次耗时一秒的串行派发，工期回升到 20 秒。[调度器源码](labs/schedule.py) · [逐任务轨迹](labs/schedule.csv)

**实验 3.4-1　任务依赖与协作调度**　`离散事件仿真`。三条分支分别提取 Zenith、Orion 和 Vesta。调整执行槽和 Orion 分支耗时，比较分层屏障、异步就绪与单一串行协调者。默认三个槽、异步与 1 秒协调开销，给出 20 秒。去掉协调开销为 16 秒，改用分层屏障为 19 秒。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#schedule" title="任务依赖与协作调度" width="100%" height="590" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

把实验上方的七节点 DAG 与下方甘特图对照。分层屏障下，Zenith 先提取完却要等 Orion，才开始复核。移除屏障后，Zenith 随即复核，工期从 19 秒降到 16 秒。将串行派发改为 1 秒，跟踪橙色关键链上等待派发的区段，工期回到 20 秒。第四个槽只有在待派发工作超过当前并发能力时才可能减少工期。额外协调开销可能抵消异步收益。

## 任务分工与动态委派

任务图给出了可并行的工作，接下来要根据能力、队列和预算把工作交给合适的执行者，并明确控制权何时转移。

### 角色专业化与异构 Agent

把同一个 Dense 模型分别配置为 Planner、Executor 和 Critic，可以隔离规划、执行和复核上下文。模型异构进一步改变单步能力：扫描表格适合由带视觉输入的 Worker 处理，代码验证需要能运行程序的沙箱，跨报告冲突可以交给上下文充足的协调模型。Diffusion 模型作为工具时只消费条件、生成图像；外层实体维护任务、检查产物并决定要不要重试。

如 @fig-hetero 所示，上半部分共享同类 LLM，角色差异来自任务配置；下半部分的协调者可将感知、生成和推理交给有不同接口的节点，最终仍在产物层汇合。

![同构模型角色分工与异构模型、工具的协作](images/heterogeneous-model-pool.png){#fig-hetero}

在[出图案例](../03-AgentApplications/section.html#绘图案例从失败观测到交付)中，若需要独立验收，可以让绘图 Agent 交付同一版本的源图和预览，验收 Agent 根据正文核对节点、箭头和缺失分支，并返回边 ID、期望目标和实际目标。像只改一条回边的小任务，同一个 Agent 用规则检查并重新预览即可。涉及多张依赖图时，应把分工收益与版本交接、重复读取和等待的开销一起比较。

### 能力感知与任务路由

先按数据访问权限、模态、容量和剩余预算筛选可行集合，再在其中按 $s_{ij}=q_{ij}-\lambda_c c_{ij}-\lambda_t t_{ij}-\lambda_r r_{ij}$ 排序。这里 $q,c,t,r$ 分别是任务 $i$ 在执行者 $j$ 上的预期质量、成本、含排队的延迟及风险，需归一到可比较的尺度。规则匹配适合硬约束，向量检索可从庞大能力目录召回候选，评分或模型判断再做选择。若慢速视觉模型是下一项任务唯一可用的执行者，把眼前的纯文本任务也派给它，即使局部得分最高也会延长整条路径。

例如同一个候选可以处理多种任务，但它的队列可能已经积压。在 @fig-router 的路由中，质量预估更高的候选也可能输给响应更快的候选。

![从任务需求、运行状态到候选 Agent 的能力路由](images/capability-router.png){#fig-router width="75%"}

能力路由算例使用固定的六项任务、三个执行者和 12 单位预算。固定角色组由 Dense 处理文本与数字，由 Vision 处理扫描件，耗费 8 单位。规则组把两项数值任务交给 MoE，用满 12 单位。评分组把队列纳入评分，同时给剩余任务保留最低预算。固定角色和规则组均耗时 8 秒，评分组耗时 6 秒且花费 10 单位。评分组保留较容易的数值任务 C 在 Dense，把任务 F 送给 MoE，避免 MoE 的两项任务串行成为瓶颈。空队列评分是假设参数，分配与时间来自调度计算。

空队列评分和各次分派记录可用[路由数据](labs/routing.json)复核。

分配结果同时受质量权重和服务时间影响。规则组让 MoE 承担两项任务，占用 8 秒，即使另外两个执行者更早结束也无法缩短整体时长。若任务全部事先可见，可以将分配与调度联合求解，将模型可用性、预算和验收时间同时纳入约束。

### 动态委派与控制权转移

主 Agent 把专家作为工具调用时，等待其返回后继续判断。Handoff [[9]](#ref-9) 则把当前分支的后续对话与决策交给接手者。前者适合“请核对表 2 中的单位”，后者适合“由熟悉该硬件的人继续向用户追问配置”。任务描述应携带输入快照、字段定义、可用工具和验收条件。创建执行者、委托任务、等待产物、恢复运行、取消和回收分别改变资源与任务的生命周期。取消请求与完成事件可能交错，最终记录需保留实际提交的版本。

如 @fig-handoff 所示，左侧交接结束后由 Manager 继续执行，右侧沿竖向箭头把后续决策交给接手的 Agent。

![作为工具返回与转交后续控制权的两种执行路径](images/agent-handoff.png){#fig-handoff width="75%"}

在 OpenAI Agents SDK [[9]](#ref-9) 中，派遣类型落实到 Agent 配置。若协调者需要合并多个结果，就把专家挂在 tools 上；若处理权应交给专家，则将专家列入 handoffs，运行循环会由接收方继续。交接默认包含历史，跨团队时可用 input_filter 收窄接收方所见范围。Codex [[2]](#ref-2) 可创建子 Agent 并等待其返回，也可在任务尚未交付时发送补充指令；Claude Code 的队友 [[3]](#ref-3) 各有会话，可按共享任务清单的阻塞状态领取后续工作。系统恢复时应以已持久化的任务状态或运行状态为基础，避免把整个分支重放成一次新任务。

```python
from agents import Agent, Runner

expert = Agent(name="规格核验员", instructions="返回规格值和原文证据。")
manager = Agent(name="规格汇总员", tools=[
    expert.as_tool(tool_name="verify_spec", tool_description="独立核对规格")
])
triage = Agent(name="任务分流", handoffs=[expert])

# manager 在专家返回后继续汇总，triage 可交出后续处理权。
result = await Runner.run(manager, "核对 50B 模型报告中的激活参数")
```

## 协同推理与决策

多个 Agent 对同一问题给出候选后，系统要决定哪些结果可以独立聚合、哪些需要交叉修订，以及何时可以提交。

### 并行推理与结果聚合

对输入 $x$，第 $i$ 个 Agent 在局部状态 $s_i$ 上生成候选 $y_i=f_i(x,s_i)$。聚合器输出 $y^*=\operatorname{Aggregate}(y_1,\ldots,y_N)$。对推理候选可用自一致性投票 [[10]](#ref-10) 聚合。字段明确时，可以统一单位后计数或加权；带证据的答案可以先按主张分组，再比较原文的可追溯性。Self-Consistency 提供了同一题生成多条推理路径、聚合最终答案的基线。

对同一个二元问题独立采样三次，每次答对概率为 $p$。多数票答对包括恰好两票与三票全对，概率为 $3p^2(1-p)+p^3$。当 $p=0.7$，结果为 0.784。若三人引用同一条错误脚注，独立假设失效。设以概率 $u$ 三票复制同一个答案，其余时间独立，则成功率变为 $up+(1-u)(3p^2-2p^3)$。增加不同来源的证据在这里有明确作用，它可能降低共享错误的比例。对开放式报告还需先对齐字段与单位，才能谈投票。

@fig-reason 的左上面板在完成多个候选后才聚合，右上面板把上一轮候选送入下一轮。左下的两级汇合缩小每一级处理范围，右下由仲裁者负责提交。

![独立候选、跨轮反馈、层次聚合以及仲裁](images/reasoning-mechanisms.png){#fig-reason}

把共享答案概率从 0 调到 0.5 和 1，三样本多数票的正确率依次从 0.784 降到 0.742 和 0.700。[数值数据](labs/experiments.csv)保留每组 10,000 次随机试验及解析值。

### 交叉反馈与层次化融合

独立聚合只能选择或合并已经生成的候选。若某个 Agent 找到了别人漏掉的约束，就需要在最终聚合前把证据送回推理过程。共享上一轮的理由和反例，是从一次性聚合走向迭代反馈的起点。

令 $\mathcal N_i^{(r)}$ 为第 $r$ 轮向 $i$ 发消息的节点集合，则局部状态更新为

$$
s_i^{(r+1)}=F_i\!\left(s_i^{(r)},\operatorname{Agg}\{m_{ji}^{(r)}:j\in\mathcal N_i^{(r)}\}\right).
$$

若消息就是上轮回答，下一轮可写成 $y_i^{(r+1)}=f_i(x,y_i^{(r)},\{y_j^{(r)}:j\in\mathcal N_i^{(r)}\})$。Proposer–Critic 将反馈限制在提议与批评之间，仲裁器可以只在冲突未解决时启动。Smit 等在 ICML 2024 的对照研究 [[11]](#ref-11) 发现，辩论结果对配置与超参数敏感。固定预算比较时要计入裁判输入、提前终止及额外重读。

Debate [[12]](#ref-12) 先保留独立采样的多样性，让每个 Agent 单独求解。下一轮把其他人的答案和推理附到原题之后，由每个 Agent 阅读并修正自己的答案。例如两段代码都通过普通样例，其中一方的反例能够触发另一方修复边界判断。同步实现保留上一轮的快照，使同一轮的先后调度不改变可见信息。经典设置用预先限定的轮数，并在末轮比较答案。带验收器的系统还能在预算用尽前取走已经通过验收的产物。

让所有执行者反复读同一批理由会产生重复开销。若重点是汇集互补信息，可以像 MoA [[13]](#ref-13) 一样另设融合层。Proposer 产出候选，Aggregator 根据原任务和上一层候选生成新答案。中间一层可能既聚合上层内容，又作为下一层的提议者，末层通常由一个聚合模型生成交付物。设第 $r$ 层宽 $k_r$，其输出平均 $s_r$ token，下一层读取量约为 $k_{r+1}k_rs_r$，还要加各模型读原问题及生成新输出的成本。MoA 的路由单位是完整模型调用，跨节点交付的是文本；MoE 的路由单位通常是层内 token 的隐状态，专家输出在层内合并。

即使分层，固定层宽和轮数仍可能给简单任务派出多余调用。DyLAN [[14]](#ref-14) 把同一角色在不同时刻的调用展开成时间前馈网络，并让参与名单和停止时机随每轮结果调整。团队优化时，Agent 报告对其判断有帮助的前驱，重要性沿网络反向归因，用于挑选成员。在线解题时，排序器联合比较当前候选，保留较好的 Agent 参与后继轮次；超过三分之二的本轮答案一致或达到最大轮次时结束。开放式代码实验用 BLEU 阈值近似判断一致性，这一步只控制预算，无法代替执行验证。排位器和判断是否终止本身也花调用预算。

下面的教学循环展示上一轮快照、选择和终止如何组合。固定参与者与轮数可模拟基本辩论调度，选择前 $k$ 名和共识停止体现动态调度；论文各自的提示与评分过程见原文。

```python
answers = {agent: agent.solve(question) for agent in team}
for _ in range(max_rounds):
    if validator.accepts(answers) or budget.exhausted():
        break
    previous = answers.copy()
    active = ranker.select(previous, limit=k)
    answers = {
        agent: agent.revise(question, previous[agent],
                            [value for peer, value in previous.items() if peer != agent])
        for agent in active
    }
return aggregate(answers)
```

统一机制在实际论文中有不同实现。@fig-reasoning-papers 的 (a) [[12]](#ref-12) 按时间展示各 Agent 如何吸收其他提议，(b) [[13]](#ref-13) 则用层间连线表示上一层输出如何组织为下一层输入。图内保留论文原始标记和模块关系。

![Debate 与 MoA 的原始算法结构。两幅论文原图在同一张 Draw.io 画布中组合。[Debate 单图](images/multiagent-debate.png) · [MoA 单图](images/moa-layered.png)。](images/reasoning-papers.png){#fig-reasoning-papers}

### 协商、仲裁与一致性决策

两份报告中的“总参数”可能分别包含和排除外部嵌入表。先要求每方返回定义和页码，再由仲裁者按字段字典裁决；若证据不足，提交“未披露”比再投一次票更有信息。Magentic-One [[15]](#ref-15) 将总体计划与当前进展分开跟踪，局部动作连续无进展时回到外层重新规划。任务完成应由可检查的产物触发：三行数据是否都有版本、单位和来源，数值是否通过独立复算。

在 Magentic-One 中，外层由 Orchestrator 保存 Task Ledger，将已知事实、猜测、待调查内容及总体计划合在一起。内层每次读最近轨迹并维护 Progress Ledger，判断是否满足目标、是否在重复、是否仍有进展，以及接下来由谁执行什么。WebSurfer、FileSurfer、Coder 和 ComputerTerminal 只在被选中时执行当前步骤。无进展达到限制后，外层更新事实和计划再进入内层。报告第 5 页的 Figure 2 用实线和虚线区分两层循环，§4.1 逐步描述其状态和停滞条件。

如 @fig-commit 所示，先让不同执行者提交证据。菱形节点检查冲突，必要时走右侧仲裁路径，通过后才进入底部绿色的提交状态。

![从多方提案、冲突检查和仲裁到提交决议](images/proposal-arbitration.png){#fig-commit width="75%"}

@fig-magentic-one 中两本 Ledger 管理不同时间尺度。外层根据整体任务修订事实与计划，内层逐步评估产物和派发下一指令。停滞路径回到外层，而已达标路径直接提交。

![Magentic-One Figure 2 [[15]](#ref-15)，浅色区域对应维护 Task Ledger 的外层规划循环，深色区域对应维护 Progress Ledger 的内层决策循环。从 Microsoft 技术报告第 5 页提取。](images/magentic-one-ledgers.png){#fig-magentic-one}


## Agent 通信与协议

一次委派同时涉及消息表示、能力访问、任务生命周期与状态传递。沿着报告提取链路，可以看到这些成本分别在哪里发生。

### 信息表示与共享状态

对话消息适合传递意图，结构化对象适合表达任务状态，较大的表格和媒体则可写入共享工作区，让消息携带版本和定位。一次交接可以只发送报告版本、页码、单位、字段值及内容摘要。接收者据此定位原文；重新提取产生新版本，依赖旧值的汇总行可单独失效。共享工作区节省广播载荷，也带来了并发写入冲突，需要明确每个产物的提交者。

@fig-workspace 上方的箭头让消息随执行者逐站传递，下方的任务状态、产物与决策可以由多个执行者按标识直接读取。

![对话历史与共享任务、产物和决策记录的读写路径](images/shared-workspace.png){#fig-workspace width="75%"}

五种通信维度可以分别落实到同一次委派。语义表达“核对这一行”，协议规定如何提交或查询，表示定义内容是 JSON、产物引用还是状态张量，交互模式决定轮询或流式更新，传输层提供实际字节通道。

共享工作区解决状态访问，委派仍需传递动作语义。@fig-communication-dimensions 从上到下把语义、接口、表示、流式交付和传输分开，帮助定位同一次交接中的不同选择。

![任务语义、协议、表示、交互模式和传输基础的五种通信维度。](images/communication-dimensions.png){#fig-communication-dimensions width="75%"}

消息长度决定扇出时的发送量。

把同一行证据序列化为 UTF-8 文本、紧凑 JSON 和产物引用，发送体分别为 50、70、27 字节。向八方各发一次分别需要 400、560、216 字节。若八个接收方都要再读取 70 字节产物，引用路径的逻辑总载荷变成 776 字节。在 2 ms 固定时延、1 MB/s 有效带宽下，JSON 单次接收约 2.07 ms，引用加回源约 4.10 ms。真实 RPC 还要计入头部、认证、连接复用和并发。引用可以按需只取一部分，也可以命中共享缓存，这两项都会改变比较。

上述扇出算例只计发送方逻辑载荷。接收端若另取产物，需要再计回源字节和额外往返；因此发送方少发的字节只有在部分读取、缓存命中或产物较大时才会变成端到端节省。

### MCP 与外部能力访问

同一个 Host 可以同时连接本地报告、数据库及远端 API。@fig-mcp-host [[16]](#ref-16) 中每个 Client 对应一条独立连接，资源由对应 Server 管理。LLM 给出的调用意图由 Host 选定 Client，再经该连接访问有权限的能力。

![MCP 2025-06-18 [[16]](#ref-16) 的 Host–Client–Server 架构。](images/mcp-host.png){#fig-mcp-host width="75%"}

本章可复现示例以 **MCP 2025-06-18** [[16]](#ref-16) 为固定协议基线。Host 是管理模型、用户会话和权限的应用，对每个连接建立 Client；Client 管理协议会话并与 Server 交换消息；Server 将本地或远端能力开放为协议对象。Tools 是可调用动作，Resources 是可按 URI 读取的上下文，Prompts 是可选择的交互模板。工具发现与模型 Function Calling 可串成一条链：初始化协商后 Client 用 tools/list [[17]](#ref-17) 拿到工具及输入 Schema，Host 将允许的工具映射到模型能看到的函数定义。模型提出调用后，Host 校验参数、身份和权限，再由 Client 发 tools/call。

会话先发送 initialize [[18]](#ref-18)，商定协议版本和 capabilities，收到响应再发 `notifications/initialized`。stdio 由本地 Host 启动子进程，授权依赖进程与文件权限；Streamable HTTP [[19]](#ref-19) 可以跨主机，使用规范定义的授权机制 [[20]](#ref-20) 时应按资源和访问范围校验令牌。工具成功响应可带 content 和 structuredContent，业务调用失败可返回 isError，未知方法等协议错误使用 JSON-RPC error。HTTP 成功和工具执行成功分别检查。

工具定义、请求与完整响应可用本地契约示例生成。以下是初始化后的调用和结构化结果，数据来自固定报告夹具。

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call",
 "params":{"name":"extract_model_spec",
           "arguments":{"document":"report_a.pdf","field":"active_parameters"}}}
{"jsonrpc":"2.0","id":3,"result":{
 "content":[{"type":"text","text":"{\"value\":40,\"unit\":\"B\",\"version\":\"r1\",\"page\":12}"}],
 "structuredContent":{"value":40,"unit":"B","version":"r1","page":12}}}
```

### A2A 与跨 Agent 任务交互

一个核对 Agent 可以通过 MCP [[16]](#ref-16) 读取 PDF，再通过 A2A [[21]](#ref-21) 把任务接口暴露给另一个 Agent。调用方从 Agent Card 了解对方支持的能力和接口，发送 Message；即刻可回答的问题可直接返回 Message，长任务可返回 Task，后续按任务标识查询状态或接收更新。Artifact 承载交付物，contextId 将相关交互归为一组。需要补材料时应续接等待输入的任务，已结束任务的修订则创建新的关联任务。

本章在 **A2A 0.3.0 JSON-RPC** [[22]](#ref-22) 示例中，Agent Card 公开端点、认证要求、协议版本与可委派技能。Message 包含角色、messageId 和一个或多个 Part；Part 可以携带文本、文件或结构化数据。Task 有独立 id，contextId 把多个 Task 或 Message 关联为同一工作上下文。Artifact 是随任务交付的产物，也由 Part 组成。简单查询可直接返回 Message，异步工作在 message/stream 上先发送 Task，再发送状态或产物更新，终态更新含 final 标志。

典型任务由 submitted 进入 working。需要补资料时返回 input-required，调用方带原 taskId 和 contextId 发送后续 Message；需要授权时按对端的方式补办。完成、失败、拒绝与取消是终态。长任务连接断开时，先用 tasks/get 读取已知 Task，再根据服务能力用 tasks/resubscribe 恢复更新。客户端超时表示等待已到期；请求取消使用 tasks/cancel。提交重复时可由应用维护请求键到 Task 的映射，产物按任务及 Artifact 标识记录版本，防止重复交付触发下游两次。

沿 @fig-a2a-lifecycle 查看 `task-001` 何时可以继续，以及何时需要重新委派。等待输入时，补发消息携带原 `taskId` 和 `contextId`。等待授权时，调用方遵照对端流程为原任务补办权限。

![A2A 0.3.0 [[22]](#ref-22) 有状态任务的典型生命周期。绿色回箭头续接原任务，终态后的修订关联旧任务。](images/a2a-task-lifecycle.png){#fig-a2a-lifecycle}

终态后的修订 [[21]](#ref-21) 沿用 `contextId`，在新 Message 的 `referenceTaskIds` 记录旧任务。若服务端为修订启动 Task，会分配新 `taskId`。下面的 JSON 走的是不等待输入、直接更新 Artifact [[22]](#ref-22) 并完成的路径。

```json
{"jsonrpc":"2.0","id":11,"method":"message/stream","params":{"message":{
 "kind":"message","role":"user","messageId":"msg-001","parts":[
 {"kind":"data","data":{"document":"report_a.pdf","field":"active_parameters"}}]}}}
{"jsonrpc":"2.0","id":11,"result":{
 "kind":"task","id":"task-001","contextId":"ctx-001","status":{"state":"working"}}}
{"jsonrpc":"2.0","id":11,"result":{
 "kind":"artifact-update","taskId":"task-001","contextId":"ctx-001",
 "artifact":{"artifactId":"spec-001","parts":[{"kind":"data",
 "data":{"value":40,"unit":"B","version":"r1","page":12}}]}}}
{"jsonrpc":"2.0","id":11,"result":{
 "kind":"status-update","taskId":"task-001","contextId":"ctx-001",
 "status":{"state":"completed"},"final":true}}
```

A2A 0.3.0 生命周期 [[21]](#ref-21) 区分可继续的等待状态和终态。按任务状态定义 [[22]](#ref-22)，submitted 和 working 对应接单及执行。input-required 需要客户补充消息后再继续，auth-required 需要走对端的授权流程。completed、failed、canceled 与 rejected 结束当前任务。客户端仍可按任务标识查询结果，但补跑应另开任务并记录原任务关联。

### MCP 与 A2A 的联合实现

两段 JSON 属于同一次报告核验。Coordinator 通过 A2A 委派，Research Agent 先返回 task-001 和 ctx-001，再由自己的 MCP Client 发送 id 为 3 的 tools/call。MCP Server 查出 report_a.pdf 中指定字段的值、版本及证据页。Research Agent 将该响应的 structuredContent 放进 Artifact spec-001，随后对同一任务发送 completed。Coordinator 核对字段、版本和证据位置后提交产物，DAG 才释放后继。MCP 调用 id 只配对工具请求和响应，A2A taskId 则贯穿整次委派。@fig-a2a 中工具调用嵌在两次 A2A 更新之间，收到 Artifact 后还需要等待终态并验收。

![从 A2A 委派到 MCP 取证，再到 A2A 交付。蓝色消息关联 task-001，绿色调用关联 MCP 请求 id 3。](images/a2a-mcp-report-trace.png){#fig-a2a}

本地夹具验证消息字段和产物在两层之间的传递，同一过程在真实部署还要经过独立服务和网络。MCP 2026-07-28 [[23]](#ref-23) 取消了示例中的初始化握手，改为无状态协议及 server/discover 能力发现。A2A 1.0 [[24]](#ref-24) 把 message/stream 更名为 SendStreamingMessage，并移除了流式状态事件的 final 字段。因此应按两端商定的版本运行示例。

Agent Skills 给运行中的 Agent 提供做事步骤与配套资源，Function Calling 是模型提出结构化工具调用的接口。MCP 支持跨运行时发现和访问工具，A2A 负责把任务交给拥有独立决策状态的对端。共享工作区存放产物及决策所需的状态，可以由 MCP 暴露成资源，也可以随 A2A 返回引用。Google Cloud 的 Multi-agent AI system 参考架构 [[5]](#ref-5) 提供了跨 Agent 服务、工具和云运行环境的实际分层。

在 Google Cloud 的部署环境 [[5]](#ref-5) @fig-protocol 中，协调服务经 A2A 调用远端 Agent。工具访问与 Agent-to-Agent 任务交换可分别部署、扩容及授权。

![Google Cloud Multi-agent AI system [[5]](#ref-5) 官方部署架构。](images/google-multiagent-deployment.png){#fig-protocol}

报告核验只交付一个产物，视频制作则需要在共享时间轴上汇合多个独立结果。Google 的创作系统 @fig-multimodal-coop [[25]](#ref-25) 中，导演节点沿 A2A 边派发分镜、声音和视频任务，下方执行节点分别用 MCP 调用工具，再把各自产物提交到共享工作区。

![创作任务通过 A2A 分派给异构执行者，各节点通过 MCP 访问各自所需的模型能力与工具。](images/multimodal-cooperation.png){#fig-multimodal-coop}

### 潜空间通信与模型状态传递

文本交接需要发送方解码、接收方重新分词并预填充。潜表示可把中间状态直接交给后继；接收方需要能解释其维度、位置、模型层和条件上下文。相同张量形状无法保证含义一致。KV 复用还依赖前缀、位置编码及权重版本；换了前缀，相同文字的上下文表示也会改变。

@fig-latent 上方路径要先把隐向量解码成 token，再由另一端重新编码；下方保留模型状态，经兼容检查后接续计算。

![离散文本交接与中间状态交接的两条计算路径](images/latent-state-handoff.png){#fig-latent width="75%"}

把离散路径简写成 $h_A\rightarrow y_A\rightarrow\operatorname{Embed}(y_A)\rightarrow h_B$，其中将生成、分词和接收端预填充都计入交接。连续路径可写成 $h_A\rightarrow\mathcal P(h_A)\rightarrow h_B$。LatentMAS [[26]](#ref-26) 用连续向量生成潜在推理，再通过工作记忆交换状态。KVCOMM [[27]](#ref-27) 针对跨上下文 KV 复用，需要处理共享片段之前的前缀改变引起的缓存偏移。一个改变 Agent 的生成和通信表示，一个旨在减少重复预填充。比较时分别观察有效字节、接收方省去的工作和交付质量。

在 LatentMAS [[26]](#ref-26) 中，前一计算步最后一层隐向量 $h_t$ 经对齐矩阵投到输入嵌入域，按论文的尺度处理后作为下一步输入，逐步扩展连续推理状态。对齐矩阵利用输出投影和输入嵌入之间的关系求出，解决模型内部输出表示直接反馈时的分布偏移。产生的推理记录保留为共享工作记忆中的缓存状态，后继 Agent 用自身角色输入接续计算，末端才需要生成文本。能否跨运行时交付取决于模型权重、层布局、位置和缓存表示，向量维度相同仍不足以建立兼容性。

KVCOMM [[27]](#ref-27) 针对同一文本片段前缀不同的情形。对一段共享内容，系统匹配附近的锚点，使用已缓存的锚点偏差构造加权偏移，并将偏移加到基准 K、V 上。新执行的缓存还可以被预测为共享片段或候选锚点，逐步扩大可复用范围。近似误差取决于锚点覆盖及上下文相似性，命中收益应扣除查找、状态处理和传输。在跨机情况下，只有省下的预填充或文本生成时间超过新增链路成本，关键路径才会缩短。

@fig-latentmas-paper 中，同一个 Agent 会反复读入对齐后的潜向量，换 Agent 时则交接累积的缓存状态。两种操作分别以一个推理步和一个 Agent 为边界。

![LatentMAS Figure 3 [[26]](#ref-26)，左侧为连续潜在推理和输入对齐，右侧为多个 Agent 经共享工作记忆接力。](images/latentmas-method.png){#fig-latentmas-paper}

在 KVCOMM 中，共享文本命中后，系统根据邻近锚点估计新前缀引起的偏差，再校正准备复用的 K、V 缓存。KVCOMM 原始实现 [[28]](#ref-28) 提供了这些步骤的复现入口。

实际复用路径取决于接收方已经持有什么状态，以及两个执行者的部署位置。

| 路径 | 传递内容 | 接收端处理 |
| --- | --- | --- |
| 文本通信 | 文本或兼容的 token ID | 必要时分词并重新 Prefill |
| 同设备共享 | 内存句柄、页表引用或缓存键 | 校验身份、版本和位置后读取已有页 |
| 完整迁移 | 接续推理需要的完整快照 | 解包、装载并恢复执行元数据 |
| 增量迁移 | 接收端缺失的块或更新的状态 | 校验基线版本并合并 |
| 近似复用 | 压缩、选层或经偏移估计的状态 | 解码、调整或部分重算，并验证质量 |

下文的逻辑快照提供统一的容量计数口径。线上流量还受数据驻留、去重、分页、布局转换和恢复元数据影响。V4-style 的计数未包含压缩器中间量，能否接续执行须检查实际实现。

对标准 GQA，$L$ 层各存 K 和 V，每个位置各含 $H_{kv}$ 个宽 $d$ 的头。每元素 $b$ 字节、长度 $S$ 时，载荷为 $2LSH_{kv}db$。取 $L=64,S=512,H_{kv}=8,d=128,b=2$ 得 128 MiB，同样长度的 INT32 token ID 仅 2 KiB。缩减到四分之一层可降到 32 MiB，接收端能否从部分状态恢复所需计算是另一项实验。传输耗时至少含序列化、固定往返与载荷除以有效带宽；应将它与省去的实际 prefill 时间对照。

容量分项见 [3.2 参考模型计算](../02-ContextEngineering/section.qmd#参考模型计算分析)。对传输决策，只需固定快照载荷 $S$、有效带宽 $B$、打包装载开销 $T_{
m fixed}$ 与本地重算时间 $T_{
m prefill}$。

$$
T_{
m transfer}=T_{
m fixed}+S/B,qquad
B^star=
rac{S}{T_{
m prefill}-T_{
m fixed}},quad T_{
m prefill}>T_{
m fixed}.
$$

若本地重算已快于固定开销，带宽再高也无法使完整传输占优。32 Ki token、25 GB/s、0.35 ms 固定开销与 50 ms 本地 Prefill 的教学工作点上，Dense 和 DSA 的完整迁移约需 94.49 与 76.85 ms。[扩展算例 · 调节状态和带宽](labs/transfer-lab.html)

## 动态协作与组织演进

面对不同输入或新出现的证据冲突，系统可以重新选择节点和连接。以下用图优化、查询条件生成和算子搜索解释三个层次的变化。

### Agent 节点选择与连接优化

固定图便于复跑，但每次请求都要支付同一套消息连接的成本。先限制活跃节点与接收者范围，就能在保留任务依赖的同时减少冗余读入。拓扑生成还可以随输入变化：纯文本报告跳过视觉节点，扫描表格打开 OCR 和校验支路，只有两个提取器单位不一致时才增加仲裁边。定义 $A_{ij}^{(r)}=1$ 表示第 $r$ 轮从 $i$ 向 $j$ 发送信息。比较相邻两轮矩阵，即可区分是节点退出、连接裁剪还是同一批节点改变发言顺序。

@fig-rewire 中虚线表示本轮不激活的节点或连边。四个面板分别改变参与者、删除已有边、按任务生成组织，或在运行中新增节点。

![节点和连接在选择、裁剪与重新组织时的变化](images/dynamic-graph-operations.png){#fig-rewire}

每轮图可写作 $G_A^{(r)}=(V^{(r)},E^{(r)})$。给定任务 $x$ 和状态 $s^{(r)}$，下一轮由 $G_A^{(r+1)}=\mathcal U(G_A^{(r)},x,s^{(r)})$ 决定。一种离线搜索方法把候选边写为 $A_{ij}\sim\operatorname{Bernoulli}(p_{ij})$，再最大化 $\mathbb E_{G\sim p_\theta}[Q(G)-\lambda C(G)]$。采样得到的图需要检查依赖、预算和可达性后才能执行。

GPTSwarm [[29]](#ref-29) 将提示、推理、工具等操作组织成节点集团。优化可改变节点的提示，也可以为候选通信边维护可学的连接概率。执行时从候选连接采样成一张可运行图，沿依赖运行节点并回传完成质量；在线执行开销受节点和输入边数共同影响。AgentPrune [[30]](#ref-30) 在时空图上同时考虑同轮连接和跨轮历史连接，先学习它们对任务输出的贡献，再按训练得到的连续重要性做一次剪枝，用稀疏结构执行后续任务。跨轮边影响下一次可见证据，错误删掉唯一证据路径会让终端节点根本读不到输入。

### 任务感知的协作拓扑生成

离线剪出的图适合一批相似任务。若相邻请求需要的证据和工具差别很大，可以在收到任务时再生成组织。设 $G_A=g_\theta(x,\mathcal A)$ 根据任务和可用执行者集合生成初始组织。文件类型在入队前即可识别，扫描输入可以直接打开视觉支路。两人对同一列含义发生冲突，要等到运行中收到结果，再根据状态新增仲裁节点。任务条件和运行状态因此对应不同的决策时间。

G-Designer [[31]](#ref-31) 首先把 Agent 的角色、能力描述编码成节点特征，把任务编码为额外虚拟节点，附到预设连接图。图编码器在这个图上聚合邻居信息，对节点隐向量估计均值和方差；解码器根据节点和任务表示计算候选通信关系，形成当前查询的图。运行时按照有向边把各节点结果送入后继提示，再通过任务指标和连接开销训练设计器。

在 @fig-g-designer-paper 中，任务虚拟节点让同一批角色能随查询产生不同的边，而无需为每个请求重新训练编码器。

![G-Designer Figure 3 [[31]](#ref-31)，左侧输入任务和角色表示，中间对候选组织编码、解码，右侧执行当前输入对应的通信图。](images/g-designer-framework.png){#fig-g-designer-paper}

从解码结果到运行时，需要把连边转换成每个 Agent 的入邻居列表。每轮运行时据此收集消息和构造提示，再把实际观察到的质量、通信开销反馈给优化过程。

### 协作架构搜索与动态执行

边已经能随请求变化，下一步可以选择每个节点执行什么。架构搜索把规划、工具、推理和验证节点放进候选超图，从中采样可执行子图，在训练任务上评估质量与成本，再对新输入选择子图。优化边的代价取决于发送长度、接收次数以及是否重读历史。删除经常传递冗余内容的边可能节省输入；若删去唯一证据路径，最终答案即使流畅也无法复核。工程上应检查入口到验收节点的可达性、依赖完备性和预算上限，并在未参与搜索的任务上报告结果。

@fig-supernet 上半部分的每条候选边代表可能的算子顺序，下半部分只执行当前请求采样得到的路径，其他候选无需为该请求消耗推理预算。

![从候选超图选择规划、工具调用和回答节点](images/agentic-supernet.png){#fig-supernet width="75%"}

离线搜索确定候选算子和路径，请求进入时选择初始子图，运行中才根据新证据调整剩余依赖。例如，扫描件缺页或证据冲突可以触发复核支路。更新时应保存已提交产物与版本，重新检查后续任务的可达性和就绪计数。离线搜索、请求前选择和运行时调整的成本应分别记录。

例如六个节点的有向全连接图有 30 条边，双向星形有 10 条，单向环只有 6 条。每条边每轮发送 1 KiB 时，三者分别产生 30、10、6 KiB 的逻辑载荷；环上最远两点需要五跳，星形只需两跳。一轮的低通信量与完成同一信息交换所需的总时间可能给出不同排序。

MaAS [[32]](#ref-32) 的一个候选算子可以包含多次调用，例如“生成两个提案并评审”。控制器逐层按当前查询和已选算子采样，遇到退出算子时停止扩展。样本子架构实际运行，返回任务质量和调用成本作为搜索反馈；论文还使用文本反馈调整算子。与仅开关边的方法相比，这一步同时决定该层做什么、需要调用多少次，以及何时直接结束。

如 @fig-topology-matrix 所示，左侧每对节点都能直接交换消息，右侧经由中心转发。邻接矩阵的行表示发送方，列表示接收方。

![八个节点从全连接改为双向星形后的拓扑与邻接矩阵。连线表示双向连接，邻接矩阵每个着色单元计一条有向边。](images/topology.svg){#fig-topology-matrix}

@fig-topology-matrix 从同一组边直接生成拓扑与邻接矩阵。八节点全连接有 56 条有向边，双向星形保留 14 条。仿真从星形骨架逐档增加外圈边。保留中心时，任意两点间路径至多为两跳；新增外围边可让特定两点直接交换，到全连接时全图最远距离才缩成一跳。同一档位下，活跃节点越多，消息条数通常越大。每条双向连接计两条有向边，对应两次发送。

**实验 3.4-2　协作拓扑与通信**　`图算法与数学算例`。每条活跃有向边每轮发送长度为 $L$ 的消息，三轮成本是 $3|E|L$。调节拓扑和节点移除，比较消息量、信息到达轮数和中心处理负载。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#topology" title="协作拓扑与通信扩展" width="100%" height="550" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

8 个节点、每边 500 token、三轮时，全连接为 84K token，双向星形为 21K。移除中心后，星形其余节点失去互相到达的路径。这解释了带宽节省与中继压力和容错之间的取舍。

## Multi-Agent Scaling

参与方越多，独立工作可以更快推进，等待、协调与错误传播也会改变。本节把这些因素放在同一计算预算内衡量。

### 协作规模与计算预算

扩展系统时，模型、节点数、交互轮数和组织结构是四个独立的控制量。

| 维度 | 增加的资源 | 主要收益 | 主要限制 |
| --- | --- | --- |
| Model Scaling | 基础模型能力 | 单节点判断质量 | 权重驻留和计算成本 |
| Agent Scaling | Agent 数量 | 分工、并行和候选多样性 | 协调、重复工作和错误传播 |
| Interaction Scaling | 协作轮数 | 反馈、验证和修正 | 重复推理和上下文增长 |
| Organization Scaling | 可用组织结构 | 能力匹配和计算图适配 | 搜索、路由和状态管理成本 |

成本拆分显示新增调用最终花在执行、协调还是验证。

在固定总预算下，新增调用会与原任务争用生成和工具额度。把同单位成本加总，可以得到

$$
C_{\mathrm{total}}=C_{\mathrm{task}}+C_{\mathrm{coord}}+C_{\mathrm{verify}}+C_{\mathrm{retry}},
\qquad \rho_{\mathrm{coord}}=C_{\mathrm{coord}}/C_{\mathrm{total}}.
$$

分别计入协调者生成委托、Worker 处理任务、裁判核验和超时后的重做。三个 Worker 同时各用 1000 token，会消耗 3000 token，而并发阶段的墙钟时间由最慢的一个决定。

设单执行者时间归一化为 1，可并行部分占 $p$，平均分到 $N$ 个相同执行槽，新增协调开销占单执行者时间的 $h(N)$。串行段、并行段和额外开销依次相加，得到

$$
S(N)=\frac{1}{1-p+p/N+h(N)}.
$$

若 $h(N)=a(N-1)$，从 $N$ 增至 $N+1$ 节省的并行时间为 $p/[N(N+1)]$。只有这一项超过 $a$ 时扩容才缩短总时间。取 $p=0.9,a=0.03$，从四个增到五个仍有收益，从五个增到六个恰好持平，再增加就变慢。这个推导假设并行任务足够细且均匀；前面三个报告的 DAG 在三个槽之后已经没有可分配的提取任务。

@fig-agent-coordination-timeline 横向表示时间，蓝色块是 Prefill，绿色块是 Decode；父节点重新开始之前的空白揭示了等待子任务的关键路径。

![协调者与 Worker 的 Prefill、Decode、消息交接和等待时间线](images/prefill-decode-timeline.png){#fig-agent-coordination-timeline}

### 协作收益与错误传播

在尚未饱和的分支过程中，设每个错误接触 $b$ 个下游，独立传播概率为 $\tau$，验证成功阻断的条件概率为 $v$。下一轮错误实例数的期望为 $e_{r+1}=b\tau(1-v)e_r$。当 $b=3,\tau=0.7$，无验证时每轮放大 2.1 倍；若 60% 的传播被阻断，则系数降到 0.84。这里数的是错误实例，可以大于一；在有回边、重复接收或容量限制的图上，不能把这个数直接解释为最终答案错误概率。

@fig-agent-independent-validation 左侧沿依赖复制了上游错误，右侧在下游读取产物之前设置验收节点。只有验收有效时，对应子树的错误传播才会中断。

![独立验证在下游使用证据前阻断错误传播](images/independent-validation.png){#fig-agent-independent-validation width="75%"}

**任务可分解性决定协作收益。** Google Research v3 [[33]](#ref-33) 对照了 260 种配置。规划任务依赖逐步满足约束，多 Agent 变体比基线下降 39% 至 70%。动态网页导航允许并行探索，去中心化变体提升 9.2%。Table 5 对轨迹级错误放大另有度量，独立、中心化、去中心化、混合配置分别为单 Agent 的 17.2、4.4、7.8 和 5.1 倍。这些倍数衡量轨迹额外开销，上面的分支系数则描述下一轮的错误实例数。

**模型能力与岗位要一起比较。** Google v3 Figure 4 [[33]](#ref-33) 的 BrowseComp-Plus 中，集中式 Claude 配置用较轻的协调者配高能力 Worker，成功率为 0.42，同构高能力组为 0.32。不同模型族的结果并不一致，能力瓶颈在协调还是在执行，需要结合任务和模型判断。

**增加推理计算与改变组织需要独立对照。** Anthropic Research [[1]](#ref-1) 用 Opus 4 协调多个 Sonnet 4，相比单 Opus 4 的内部研究评估相对提升 90.2%。同篇文章披露，多 Agent Research 约用普通聊天的 15 倍 token，比较对象是普通聊天。内评缺少等 token 的单模型反事实，因而不足以把相对提升拆成组织设计和新增计算的独立贡献。

MAST [[34]](#ref-34) 从系统规格、Agent 间不一致、验证与终止三个方面记录失败。MetaGPT 的国际象棋任务中，初始测试遗漏多种棋子的移动限制。另一条数学评审轨迹中，Agent 识别到对方答案正确，却没有处理与自身解法的矛盾。这两组例子提出了不同的验收要求，分别要检查测试覆盖和证据冲突。

**论文实测 · 不同任务的质量与成本。** Kim 等 v3 [[33]](#ref-33) 的 [Figure 3](https://arxiv.org/html/2512.08296v3#S4.F3) 横轴为归一化单次实验成本（USD），纵轴为平均任务表现（%），两轴误差线均为均值标准误。该图汇总四项基准的 180 个完整成本配置。六项基准共有 260 个配置，其中两项使用 Docker 环境，成本结构不同。

| v3 §4.2 的 Anthropic 模型族对照 | 单 Agent 平均分 | 多 Agent 平均分 | 多 Agent 组织 |
| --- | ---: | ---: | --- |
| Finance Agent | 28.0% | 63.6% | 中心化 |
| PlanCraft | 68% | 31% | 混合 |

先横读 Finance Agent，中心化分工改善了可拆分任务的结果。再看 PlanCraft，混合组织在顺序约束更强的任务上使结果下降。两行取自论文正文的任务分项，Figure 3 汇总四项基准并按模型族与组织呈现成本，不能给这两行分别配上精确美元读数。比较成本时，在原图的同一模型族内从单 Agent 点向右跟踪到相应协作点，再读纵轴变化。

论文 §4.4 [[33]](#ref-33) 另给出模型族层面的边际成本。以混合组织为例，成功率每提高 1 个百分点，OpenAI 组的估计边际成本约为 0.008 USD，Anthropic 组约为 0.024 USD。这两项读数对应模型族和组织方式，上表对应具体任务。

### 质量、延迟与计算成本

固定报告快照、验收器和模型预算，逐项记录提取正确率、证据定位、输入输出 token、工具调用与墙钟时间。把单个 50B Dense、单个 500B-A40、同构 50B Worker 和强协调者加轻量 Worker 分开比较。两种 LLMSys 模型是系统参考配置，不能从参数量推断报告正确率。实际评估可先筛出在质量、延迟、成本三个维度都被另一配置超越的点，再观察剩余配置中，为提高一项质量指标需要付出多少额外等待。

在协调算例中，新增执行槽的开销随槽数增加，足以抵消并行收益。在错误传播算例中，单轮预期错误数的乘数为 $2.1(1-v)$。验证比例 $v$ 超过约 52.4% 时，乘数低于 1，错误随轮次衰减。[仿真源码](labs/simulate.py) · [逐点数据](labs/curves.csv)

系统目标可写作在 $Q\ge Q_{\min}$ 且 $T_{\mathrm{e2e}}\le T_{\max}$ 时选择 $(\mathcal A,G_A)$，使 $C_{\mathrm{total}}$ 最小。运行记录应包含任务与尝试标识、模型版本、父任务，以及输入、缓存命中、输出 token、消息字节、等待时间、验证结果与产物版本。时间区间存在包含关系时用执行轨迹表达，避免重复累加。对真实模型与数值仿真分别标记测量类型，缺测字段保留为空。

**实验 3.4-3　故障压力下的协作策略对照**　`可执行规则对照`。六组运行同一批 42 个三报告任务，每份报告都注入一种故障。单 Agent 串行是基线，工具并行只改调度。三策略投票的候选规则共用部分输入信号。专业分工与验收组同时启用镜像读取、版本核验、替代工具和原文核对。切换预算或时限上限，比较同一验收器下的任务通过率。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#scaling" title="故障压力下的协作策略对照" width="100%" height="570" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

默认预算上限为 24 单位。单 Agent 与工具并行组均为 0/42，专业分工与验收组为 23/42（54.8%）。差值来自整套故障处理配置，无法由这次对照单独估计角色专业化的收益。三策略投票由三套规则产生候选，对一致的字段、版本和页码投票。

图表先计算每次完整执行的成本和时延，再按所选上限判定验收，并将对应统计量截在上限。截断后的代价和时延是教学读数，不代表运行时抢占、取消或回收资源。

:::::: {.callout-note collapse="true"}
## 实验资源与复现

[调度脚本](labs/schedule.py) · [任务轨迹](labs/schedule.csv) · [通信解析曲线](labs/simulate.py) · [对照脚本](labs/experiments.py) · [对照数据](labs/experiments.csv) · [协议例程](labs/protocol-example.py) · [路由记录](labs/routing.json) · [draw.io 图源](images/screenshot-reconstructions.drawio) · [官方执行模式组图](images/google-execution-patterns.drawio) · [论文组图](images/reasoning-papers.drawio)

::::::

## 总结与思考

三份报告的对照任务展示了如何从产物依赖划分并行分支，再根据能力路由、证据交接和独立验收把它们合回一张表。更一般的多 Agent 计算图还会引入反馈、状态传递和动态拓扑。组织规定哪些节点可以协作，分工决定把工作交给谁，协同推理决定怎样合并局部判断，通信方案决定交接的状态和开销，动态组织让这些选择随任务变化。增加执行实体的收益取决于可分解的工作量、可用的模型能力、错误传播和剩余预算。系统应在可验收的质量、延迟和成本下选择与任务相称的组织。

## 参考与引用

1. []{#ref-1}**工程文章** Anthropic，[How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)，2025
2. []{#ref-2}**官方文档** OpenAI，[Codex Subagents](https://developers.openai.com/codex/subagents)
3. []{#ref-3}**官方文档** Anthropic，[Claude Code Agent Teams](https://code.claude.com/docs/en/agent-teams)
4. []{#ref-4}**开源文档** ByteDance，[DeerFlow Architecture](https://github.com/bytedance/deer-flow/blob/main/docs/ARCHITECTURE.md)
5. []{#ref-5}**架构文档** Google Cloud，[Multi-agent AI System](https://docs.cloud.google.com/architecture/multiagent-ai-system)
6. []{#ref-6}**架构文档** Google Cloud，[Choose a Design Pattern for Your Agentic AI System](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)
7. []{#ref-7}**原始论文** Qingyun Wu 等，[AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](https://arxiv.org/abs/2308.08155)，arXiv:2308.08155
8. []{#ref-8}**原始论文** Sirui Hong 等，[MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework](https://arxiv.org/abs/2308.00352)，arXiv:2308.00352
9. []{#ref-9}**官方文档** OpenAI，[Handoffs](https://openai.github.io/openai-agents-python/handoffs/)
10. []{#ref-10}**原始论文** Xuezhi Wang 等，[Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)，ICLR 2023，arXiv:2203.11171
11. []{#ref-11}**原始论文** Andries Petrus Smit 等，[Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs](https://proceedings.mlr.press/v235/smit24a.html)，ICML 2024
12. []{#ref-12}**原始论文** Yilun Du 等，[Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/html/2305.14325v1#S2.F2)，arXiv:2305.14325v1
13. []{#ref-13}**原始论文** Junlin Wang 等，[Mixture-of-Agents Enhances Large Language Model Capabilities](https://arxiv.org/html/2406.04692v1#S1.F2)，arXiv:2406.04692v1
14. []{#ref-14}**原始论文** Zijun Liu 等，[A Dynamic LLM-Powered Agent Network for Task-Oriented Agent Collaboration](https://arxiv.org/html/2310.02170v2#S3)，arXiv:2310.02170v2
15. []{#ref-15}**技术报告** Adam Fourney 等，[Magentic-One: A Generalist Multi-Agent System for Solving Complex Tasks](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf#page=5)，2024
16. []{#ref-16}**协议规范** Model Context Protocol，[Architecture](https://modelcontextprotocol.io/specification/2025-06-18/architecture)，2025-06-18 版
17. []{#ref-17}**协议规范** Model Context Protocol，[Tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)，2025-06-18 版
18. []{#ref-18}**协议规范** Model Context Protocol，[Lifecycle](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle)，2025-06-18 版
19. []{#ref-19}**协议规范** Model Context Protocol，[Transports](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)，2025-06-18 版
20. []{#ref-20}**协议规范** Model Context Protocol，[Authorization](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization)，2025-06-18 版
21. []{#ref-21}**协议文档** A2A Project，[Life of a Task](https://a2a-protocol.org/v0.3.0/topics/life-of-a-task/)，v0.3.0
22. []{#ref-22}**协议规范** A2A Project，[Agent2Agent Protocol Specification](https://a2a-protocol.org/v0.3.0/specification/)，v0.3.0
23. []{#ref-23}**协议规范** Model Context Protocol，[Changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog)，2026-07-28 版
24. []{#ref-24}**协议文档** A2A Project，[What's New in A2A v1.0](https://a2a-protocol.org/v1.0.1/whats-new-v1/)，文档 v1.0.1
25. []{#ref-25}**工程示例** Google，[Build a Multi-Agent Creative Studio with Google's Agent Stack](https://codelabs.developers.google.com/ai-creative-studio-adk-a2a)
26. []{#ref-26}**原始论文** Jiaru Zou 等，[Latent Collaboration in Multi-Agent Systems](https://arxiv.org/html/2511.20639v4#S2.F3)，arXiv:2511.20639v4
27. []{#ref-27}**原始论文** Hancheng Ye 等，[KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems](https://arxiv.org/abs/2510.12872v2)，arXiv:2510.12872v2
28. []{#ref-28}**开源项目** FastMAS，[KVCOMM](https://github.com/FastMAS/KVCOMM)
29. []{#ref-29}**原始论文** Mingchen Zhuge 等，[Language Agents as Optimizable Graphs](https://arxiv.org/abs/2402.16823)，arXiv:2402.16823
30. []{#ref-30}**原始论文** Guibin Zhang 等，[Cut the Crap: An Economical Communication Pipeline for LLM-based Multi-Agent Systems](https://arxiv.org/html/2410.02506)，arXiv:2410.02506
31. []{#ref-31}**原始论文** Guibin Zhang 等，[G-Designer: Architecting Multi-agent Communication Topologies via Graph Neural Networks](https://arxiv.org/html/2410.11782v3#S3.F3)，arXiv:2410.11782v3
32. []{#ref-32}**原始论文** Guibin Zhang 等，[Multi-agent Architecture Search via Agentic Supernet](https://arxiv.org/html/2502.04180)，arXiv:2502.04180
33. []{#ref-33}**原始论文** Yubin Kim 等，[Towards a Science of Scaling Agent Systems](https://arxiv.org/html/2512.08296v3)，arXiv:2512.08296v3
34. []{#ref-34}**原始论文** Mert Cemri 等，[Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/html/2503.13657v3#A14)，arXiv:2503.13657v3
