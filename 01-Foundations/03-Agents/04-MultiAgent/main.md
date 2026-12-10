<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.4 多 Agent 协作

企业资料检索、代码与测试协同、视频制作有一个共同的变化：模型可以根据中间结果继续调用工具，一个请求可能展开为多条需要追踪的工作流。研究任务要同时拓宽线索和核验证据，代码任务要协调独立改动和共享测试环境，视频任务需要对齐脚本、镜头和音频。一个 Agent 的工作上下文、并发决策能力与权限范围都有限。任务可拆时，多个执行者可以独立探索并局部收敛，再把可核验的产物交给协调者。

| 产业系统 | 协作界面或工程设计 |
| --- | --- |
| Anthropic Research | 主 Agent 拆出调查方向，子 Agent 独立搜索并交回证据。[官方工程文章](https://www.anthropic.com/research/multi-agent-research-system) |
| OpenAI Codex | 父任务可委派独立调查或验证，待子 Agent 返回后统一读取结果。[产品页](https://openai.com/codex/) · [子 Agent 文档](https://developers.openai.com/codex/subagents) |
| Claude Code Agent Teams | 独立队友会话通过共享任务列表领取工作，并能直接交换消息。[团队文档](https://code.claude.com/docs/en/agent-teams) |
| DeerFlow | 主流程按任务调用子 Agent，在执行和产物管理上保持独立边界。[工程架构](https://github.com/bytedance/deer-flow/blob/main/docs/ARCHITECTURE.md) |

本节用三份技术报告的规格对照来观察这套结构。三份报告可以独立追到脚注，汇总前需要核对版本和定义。分叉位置由依赖与并行机会决定，汇合位置由证据的交付和验收契约决定。

## 多 Agent 架构与组织

### 从单 Agent 到协同智能

单 Agent 可以同时发起三次文档读取。工具并发缩短了 I/O 等待，接下来仍由同一个决策循环判断去哪一页追查。把每份报告交给一个 Worker 后，每个 Worker 都能根据刚读到的脚注决定下一步行动。多个 Worker 可以共享一份模型权重，保有各自的角色指令、可用工具、任务状态与上下文。比较系统时应保留单 Agent 工具并发这组基线，否则容易把工具并发的收益全部归给多 Agent。

![同一决策流与三个局部决策流的分派、汇总和验证](images/redrawn/2026-12-10_120405_170@2x.png){#fig-agent-coordination}

### Agent 组织拓扑与执行模式

独立探索适合先收集未经相互影响的候选。中心化组织把分派与验收集中到 Coordinator，便于统一口径，却会在汇总处排队。去中心化允许持有互补证据的两个 Worker 直接交换信息；层次化把局部汇总交给组长，可减少根节点直接读取的材料。混合拓扑可让组内直接沟通、组间经组长交接。同一张星形图既可以依次点名，也可以一次派出全部 Worker。组织图规定可走的边，实际执行轨迹还取决于数据何时就绪。[Google Cloud 设计模式](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)

![独立、中心化、去中心化、层次化、混合与动态组织结构](images/redrawn/2026-12-10_120414_043@2x.png){#fig-org}

| 执行方式 | 派发时机 | 汇合点 |
| --- | --- | --- |
| Sequential | 前一阶段产物确认后 | 每阶段交付时 |
| Parallel | 多个输入分别就绪后 | 依赖全部结果的节点 |
| Coordinator | 协调者按当前状态派发 | 中心统一验收 |
| Hierarchical Decomposition | 各局部协调者递归拆解 | 各层先局部汇合 |

Google 的模式图沿调用方向组织。读图时，可以把每条箭头映射为任务依赖、委派或返回。同一个 Coordinator 可以按就绪事件派发，也可以每层等齐才派发，后者的额外等待将在算例中出现。[Google Cloud 各执行模式原图](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)

![顺序、并行、中心协调和层次分解四种执行方式。根据 Google Cloud 架构指南绘制。](images/execution-patterns.png){#fig-execution-patterns}

### 任务依赖图与协作计算图

设 $G_T=(V_T,E_T)$ 表示产物之间的先后依赖，$G_A=(V_A,E_A)$ 表示执行实体间允许的通信关系。分配函数 $\phi:V_T\to 2^{V_A}$ 将每项任务映射到执行者集合。例如，提取一行参数可以只分给一个人，核对这一行却可以由两人独立完成。同一 Worker 也可以先后处理两份报告。

![从任务前驱关系映射到执行者及其交接关系](images/redrawn/2026-12-10_120422_528@2x.png){#fig-mapping}

执行器维护未完成前驱计数。计数归零时将任务放入就绪队列，领取任务时原子地登记运行中的尝试编号。完成事件只有在编号匹配时才能提交结果并释放后继；超时重派后迟到的旧结果因此无法覆盖新版。若分支失败，应按依赖关系阻止下游读取半成品。固定 DAG 没有环，多轮反馈可逐轮展开，每次展开消耗轮次和预算。

执行器可以先在一次事务中写入领取状态和待投递记录，由发送器按尝试编号投递。这样调度器在领取后崩溃，恢复时仍可找到没送出去的任务。如果工具已经写入外部系统，重派时应按原任务和操作的稳定标识去重。AutoGen 的可编程对话提供基于消息的组合方式，MetaGPT 的 SOP 强调按角色传递结构化产物。两者都需要确定下游何时能消费上游结果。[AutoGen](https://arxiv.org/abs/2308.08155) · [MetaGPT](https://arxiv.org/abs/2308.00352)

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

![同一七节点任务图在四种调度策略下的执行轨迹，横轴为教学设定的秒数，每条横带为一个执行槽。](images/schedule.svg){#fig-agent-schedule}

串行、三槽分层屏障、三槽异步就绪分别需要 42、19、16 秒，对应空闲时间为 0、15、6 槽秒。若增加一个串行协调者，每次派发占一秒，Worker 收到派发后才执行，则同样的三槽异步系统需要 20 秒。减少屏障的收益被派发开销抵消。可运行以下命令重新安排每个任务，CSV 中保留了开始、结束时刻与槽编号。[调度器源码](images/schedule.py) · [逐任务轨迹](images/schedule.csv)

```bash
python3 images/schedule.py
```

## 任务分工与动态委派

### 角色专业化与异构 Agent

把同一个 Dense 模型分别配置为 Planner、Executor 和 Critic，可以隔离规划、执行和复核上下文。模型异构进一步改变单步能力：扫描表格适合由带视觉输入的 Worker 处理，代码验证需要能运行程序的沙箱，跨报告冲突可以交给上下文充足的协调模型。Diffusion 模型作为工具时只消费条件、生成图像；外层实体维护任务、检查产物并决定要不要重试。

![同构模型角色分工与异构模型、工具的协作](images/redrawn/2026-12-10_120431_908@2x.png){#fig-hetero}

### 能力感知与任务路由

先按数据访问权限、模态、容量和剩余预算筛选可行集合，再在其中按 $s_{ij}=q_{ij}-\lambda_c c_{ij}-\lambda_t t_{ij}-\lambda_r r_{ij}$ 排序。这里 $q,c,t,r$ 分别是任务 $i$ 在执行者 $j$ 上的预期质量、成本、含排队的延迟及风险，需归一到可比较的尺度。规则匹配适合硬约束，向量检索可从庞大能力目录召回候选，评分或模型判断再做选择。若慢速视觉模型是下一项任务唯一可用的执行者，把眼前的纯文本任务也派给它，即使局部得分最高也会延长整条路径。

![从任务需求、运行状态到候选 Agent 的能力路由](images/redrawn/2026-12-10_120443_827@2x.png){#fig-router}

@fig-route-sim 使用固定的六项任务、三个执行者和 12 单位预算。固定角色组由 Dense 处理文本与数字，由 Vision 处理扫描件，耗费 8 单位。规则组把两项数值任务交给 MoE，用满 12 单位。评分组把队列纳入评分，同时给剩余任务保留最低预算。固定角色和规则组均耗时 8 秒，评分组耗时 6 秒且花费 10 单位。评分组保留较容易的数值任务 C 在 Dense，把任务 F 送给 MoE，避免 MoE 的两项任务串行成为瓶颈。空队列评分是假设参数，分配与时间来自调度计算。

![空队列匹配矩阵与三种策略的执行者占用时间。灰格表示能力约束下不可选。](images/routing.svg){#fig-route-sim}

分配结果同时受质量权重和服务时间影响。规则组让 MoE 承担两项任务，占用 8 秒，即使另外两个执行者更早结束也无法缩短整体时长。若任务全部事先可见，可以将分配与调度联合求解，将模型可用性、预算和验收时间同时纳入约束。

### 动态委派与控制权转移

主 Agent 把专家作为工具调用时，等待其返回后继续判断。Handoff 则把当前分支的后续对话与决策交给接手者。前者适合“请核对表 2 中的单位”，后者适合“由熟悉该硬件的人继续向用户追问配置”。任务描述应携带输入快照、字段定义、可用工具和验收条件。创建执行者、委托任务、等待产物、恢复运行、取消和回收分别改变资源与任务的生命周期。取消请求与完成事件可能交错，最终记录需保留实际提交的版本。[OpenAI Agents SDK](https://openai.github.io/openai-agents-python/handoffs/)

![作为工具返回与转交后续控制权的两种执行路径](images/redrawn/2026-12-10_120451_665@2x.png){#fig-handoff}

在 OpenAI Agents SDK 中，派遣类型落实到 Agent 配置。若主任需要合并多个结果，就把专家挂在 tools 上；若处理权应交给专家，则将专家列入 handoffs，运行循环会由接收方继续。交接默认包含历史，跨团队时可用 input_filter 收窄接收方所见范围。Codex 可创建子 Agent 并等待其返回，也可在任务尚未交付时发送补充指令；Claude Code 的队友各有会话，可按共享任务清单的阻塞状态领取后续工作。系统恢复时应以已持久化的任务状态或运行状态为基础，避免把整个分支重放成一次新任务。[Agents SDK](https://openai.github.io/openai-agents-python/handoffs/) · [Codex 子 Agent](https://developers.openai.com/codex/subagents) · [Claude Code Teams](https://code.claude.com/docs/en/agent-teams)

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

### 并行推理与结果聚合

对输入 $x$，第 $i$ 个 Agent 在局部状态 $s_i$ 上生成候选 $y_i=f_i(x,s_i)$。聚合器输出 $y^*=\operatorname{Aggregate}(y_1,\ldots,y_N)$。字段明确时，可以统一单位后计数或加权；带证据的答案可以先按主张分组，再比较原文的可追溯性。Self-Consistency 提供了同一题生成多条推理路径、聚合最终答案的基线。[Self-Consistency](https://arxiv.org/abs/2203.11171)

对同一个二元问题独立采样三次，每次答对概率为 $p$。多数票答对包括恰好两票与三票全对，概率为 $3p^2(1-p)+p^3$。当 $p=0.7$，结果为 0.784。若三人引用同一条错误脚注，独立假设失效。设以概率 $u$ 三票复制同一个答案，其余时间独立，则成功率变为 $up+(1-u)(3p^2-2p^3)$。增加不同来源的证据在这里有明确作用，它可能降低共享错误的比例。对开放式报告还需先对齐字段与单位，才能谈投票。

![独立候选、跨轮反馈、层次聚合以及仲裁](images/redrawn/2026-12-10_120502_317@2x.png){#fig-reason}

@fig-agreement把共享答案概率 $u$ 从 0 扫到 1。三个样本在完全独立时正确率为 0.784，半数题共享答案时降至 0.742，完全共享时回到 0.7。每个配置运行 10,000 次随机试验并与解析式复核。真实模型的辩论与分层融合仍需固定任务和预算测量。

![共享答案概率与独立候选数对多数票正确概率的影响。](images/agreement.svg){#fig-agreement}

### 交叉反馈与层次化融合

Debate 在下一轮让执行者看到其他候选及理由，适合指出推导中可具体定位的一步。Mixture-of-Agents 让下一层的每个节点读取上一层的全部输出，既能合并互补信息，也会重复读取相同材料。若相邻两层各宽 $k$，每份候选长 $s$ token，仅层间候选输入就有 $k^2s$ token。DyLAN 则把参与者选择与何时提前停止纳入执行过程。评估时要把交叉阅读、裁判生成及各轮等待都算入预算，并与同预算独立采样比较。[Multiagent Debate](https://arxiv.org/abs/2305.14325) · [Mixture-of-Agents](https://arxiv.org/abs/2406.04692) · [DyLAN](https://arxiv.org/abs/2310.02170)

令 $\mathcal N_i^{(r)}$ 为第 $r$ 轮向 $i$ 发消息的节点集合，则局部状态更新为

$$
s_i^{(r+1)}=F_i\!\left(s_i^{(r)},\operatorname{Agg}\{m_{ji}^{(r)}:j\in\mathcal N_i^{(r)}\}\right).
$$

若消息就是上轮回答，下一轮可写成 $y_i^{(r+1)}=f_i(x,y_i^{(r)},\{y_j^{(r)}:j\in\mathcal N_i^{(r)}\})$。Proposer–Critic 将反馈限制在提议与批评之间，仲裁器可以只在冲突未解决时启动。Smit 等在 ICML 2024 的对照研究发现，辩论结果对配置与超参数敏感。固定预算比较时要计入裁判输入、提前终止及额外重读。[辩论策略实测对照](https://proceedings.mlr.press/v235/smit24a.html) · [MoA 原论文 Figure 1](https://arxiv.org/html/2406.04692#S2.F1)

**Debate。** 首轮每个 Agent 独立求解。下一轮把其他人的答案和推理附到原题之后，由每个 Agent 阅读并修正自己的答案。例如两段代码都通过普通样例，其中一方的反例能够触发另一方修复边界判断。同步实现保留上一轮的快照，使同一轮的先后调度不改变可见信息。经典设置用预先限定的轮数，并在末轮比较答案。带验收器的系统还能在预算用尽前取走已经通过验收的产物。[Multiagent Debate 论文与 Figure 1](https://arxiv.org/html/2305.14325)

**MoA。** Proposer 产出候选；Aggregator 以原任务和上一层全部候选为条件生成新答案。中间一层可能既聚合上层内容，又作为下一层的提议者，末层通常由一个聚合模型生成交付物。设第 $r$ 层宽 $k_r$，其输出平均 $s_r$ token，下一层读取量约为 $k_{r+1}k_rs_r$，还要加各模型读原问题及生成新输出的成本。MoA 的路由单位是完整模型调用，跨节点交付的是文本；MoE 的路由单位通常是层内 token 的隐状态，专家输出在层内合并。[Mixture-of-Agents §2 与 Figure 1](https://arxiv.org/html/2406.04692#S2)

**DyLAN。** 把同一角色在不同时刻的调用展开成时间前馈网络。团队优化时，Agent 报告对其判断有帮助的前驱，重要性沿网络反向归因，用于挑选成员。在线解题时，排序器联合比较当前候选，保留较好的 Agent 参与后继轮次；对可比较答案，可用共识判断决定提前结束，具体评估量随任务调整。排位器和判断是否终止本身也花调用预算。[DyLAN §3.2–3.4、附录 B.2](https://arxiv.org/html/2310.02170#S3)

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

### 协商、仲裁与一致性决策

两份报告中的“总参数”可能分别包含和排除外部嵌入表。先要求每方返回定义和页码，再由仲裁者按字段字典裁决；若证据不足，提交“未披露”比再投一次票更有信息。Magentic-One 将总体计划与当前进展分开跟踪，局部动作连续无进展时回到外层重新规划。任务完成应由可检查的产物触发：三行数据是否都有版本、单位和来源，数值是否通过独立复算。[Magentic-One 技术报告](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf)

在 Magentic-One 中，外层由 Orchestrator 保存 Task Ledger，将已知事实、猜测、待调查内容及总体计划合在一起。内层每次读最近轨迹并维护 Progress Ledger，判断是否满足目标、是否在重复、是否仍有进展，以及接下来由谁执行什么。WebSurfer、FileSurfer、Coder 和 ComputerTerminal 只在被选中时执行当前步骤。无进展达到限制后，外层更新事实和计划再进入内层。报告第 5 页的 Figure 2 用实线和虚线区分两层循环，§4.1 逐步描述其状态和停滞条件。[Magentic-One Figure 2 与 §4.1](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf#page=5)

![从多方提案、冲突检查和仲裁到提交决议](images/redrawn/2026-12-10_120511_767@2x.png){#fig-commit}

## Agent 通信与协议

### 信息表示与共享状态

对话消息适合传递意图，结构化对象适合表达任务状态，较大的表格和媒体则可写入共享工作区，让消息携带版本和定位。一次交接可以只发送报告版本、页码、单位、字段值及内容摘要。接收者据此定位原文；重新提取产生新版本，依赖旧值的汇总行可单独失效。共享工作区节省广播载荷，也带来了并发写入冲突，需要明确每个产物的提交者。

![对话历史与共享任务、产物和决策记录的读写路径](images/redrawn/2026-12-10_120529_750@2x.png){#fig-workspace}

五种通信维度可以分别落实到同一次委派。语义表达“核对这一行”，协议规定如何提交或查询，表示定义内容是 JSON、产物引用还是状态张量，交互模式决定轮询或流式更新，传输层提供实际字节通道。

![任务语义、协议、表示、交互模式和传输基础的五种通信维度。](images/redrawn/2026-12-10_120521_760@2x.png){#fig-communication-dimensions}

![相同字段分别序列化成文字、JSON 和产物引用时，每轮发送体随接收方数量的变化。](images/fanout.svg){#fig-message-fanout}

这里的扇出曲线计发送方逻辑载荷。接收端若另取产物，需要再计回源字节和额外往返；因此发送方少发的字节只有在部分读取、缓存命中或产物较大时才会变成端到端节省。

### MCP 与外部能力访问



在本节固定使用 **MCP 2025-06-18**。Host 是管理模型、用户会话和权限的应用，对每个连接建立 Client；Client 管理协议会话并与 Server 交换消息；Server 将本地或远端能力开放为协议对象。Tools 是可调用动作，Resources 是可按 URI 读取的上下文，Prompts 是可选择的交互模板。工具发现与模型 Function Calling 可串成一条链：初始化协商后 Client 用 tools/list 拿到工具及输入 Schema，Host 将允许的工具映射到模型能看到的函数定义。模型提出调用后，Host 校验参数、身份和权限，再由 Client 发 tools/call 。[MCP 架构](https://modelcontextprotocol.io/docs/learn/architecture) · [MCP Tools 2025-06-18](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)

会话先发送 initialize，商定协议版本和 capabilities，收到响应再发 notifications/initialized。stdio 由本地 Host 启动子进程，授权依赖进程与文件权限；Streamable HTTP 可以跨主机，使用规范定义的授权机制时应按资源和访问范围校验令牌。工具成功响应可带 content 和 structuredContent ，业务调用失败可返回 isError，未知方法等协议错误使用 JSON-RPC error。HTTP 成功和工具执行成功分别检查。[MCP 生命周期](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle) · [传输](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports) · [授权](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization)

工具定义、请求与完整响应可用本地契约示例生成。以下是初始化后的调用和结构化结果，数据来自固定报告夹具。

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call",
 "params":{"name":"extract_model_spec",
           "arguments":{"document":"report_a.pdf","field":"active_parameters"}}}
{"jsonrpc":"2.0","id":3,"result":{
 "content":[{"type":"text","text":"report_a.pdf r1 p.12: 40 B"}],
 "structuredContent":{"value":40,"unit":"B","version":"r1","page":12}}}
```

### A2A 与跨 Agent 任务交互

一个核对 Agent 可以通过 MCP 读取 PDF，同时对另一个 Agent 暴露 A2A 任务接口。调用方从 Agent Card 了解对方支持的能力和接口，发送 Message；即刻可回答的问题可直接返回 Message，长任务可返回 Task，后续按任务标识查询状态或接收更新。Artifact 承载交付物，contextId 将相关交互归为一组。需要补材料时应续接等待输入的任务，已结束任务的修订则创建新的关联任务。[MCP 架构](https://modelcontextprotocol.io/docs/learn/architecture) · [A2A 任务生命周期](https://a2a-protocol.org/v0.3.0/topics/life-of-a-task/)

本节消息采用 **A2A 0.3.0 JSON-RPC**。Agent Card 公开端点、认证要求、协议版本与可委派技能。Message 包含角色、messageId 和一个或多个 Part；Part 可以携带文本、文件或结构化数据。Task 有独立 id，contextId 把多个 Task 或 Message 关联为同一工作上下文。Artifact 是随任务交付的产物，也由 Part 组成。简单查询可直接返回 Message，异步工作在 message/stream 上先发送 Task，再发送状态或产物更新，终态更新含 final 标志。[A2A 0.3.0 对象、任务状态与 JSON-RPC](https://a2a-protocol.org/v0.3.0/specification/)

典型任务由 submitted 进入 working。需要补资料时返回 input-required，调用方带原 taskId 和 contextId 发送后续 Message；需要授权时按对端的方式补办。完成、失败、拒绝与取消是终态。长任务连接断开时，先用 tasks/get 读取已知 Task，再根据服务能力用 tasks/resubscribe 恢复更新。客户端超时只说明未收到结果；请求取消使用 tasks/cancel。提交重复时可由应用维护请求键到 Task 的映射，产物按任务及 Artifact 标识记录版本，防止重复交付触发下游两次。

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

![跨 Agent 长任务的发现、提交、状态更新与产物交付](images/redrawn/2026-12-10_120540_446@2x.png){#fig-a2a}

### MCP 与 A2A 的联合实现

调用方通过 A2A 提交报告版本、字段字典及证据要求。远端通过 MCP 检索资料，完成后返回带页码的 Artifact。调用方收到产物更新时，按任务标识核对版本，再向 DAG 提交完成事件。多模态任务沿用同一接口：主 Agent 让不同节点分别交付脚本、画面、视频和音频，再把统一时间轴交给合成节点。[Google 创作系统参考实现](https://codelabs.developers.google.com/ai-creative-studio-adk-a2a)

Agent Skills 给运行中的 Agent 提供做事步骤与配套资源，Function Calling 是模型提出结构化工具调用的接口。MCP 支持跨运行时发现和访问工具，A2A 负责把任务交给拥有独立决策状态的对端。共享工作区存放产物及决策所需的状态，可以由 MCP 暴露成资源，也可以随 A2A 返回引用。Google Cloud 的 Multi-agent AI system 参考架构提供了跨 Agent 服务、工具和云运行环境的实际分层。[Google Cloud 实际架构](https://docs.cloud.google.com/architecture/multiagent-ai-system)

![两个 Agent 通过 A2A 交接，各自通过 MCP 使用外部能力](images/redrawn/2026-12-10_120551_658@2x.png){#fig-protocol}

![创作任务通过 A2A 分派给异构执行者，各节点通过 MCP 访问各自所需的模型能力与工具。](images/redrawn/2026-12-10_120559_226@2x.png){#fig-multimodal-coop}

把同一行证据序列化为 UTF-8 文本、紧凑 JSON 和产物引用，发送体分别为 50、70、27 字节。向八方各发一次分别需要 400、560、216 字节。若八个接收方都要再读取 70 字节产物，引用路径的逻辑总载荷变成 776 字节。在 2 ms 固定时延、1 MB/s 有效带宽下，JSON 单次接收约 2.07 ms，引用加回源约 4.10 ms。真实 RPC 还要计入头部、认证、连接复用和并发。引用可以按需只取一部分，也可以命中共享缓存，这两项都会改变比较。

### 潜空间通信与模型状态传递

文本交接需要发送方解码、接收方重新分词并预填充。潜表示可把中间状态直接交给后继；接收方需要能解释其维度、位置、模型层和条件上下文。相同张量形状无法保证含义一致。KV 复用还依赖前缀、位置编码及权重版本；换了前缀，相同文字的上下文表示也会改变。[LatentMAS](https://arxiv.org/abs/2511.20639) · [KVCOMM](https://github.com/FastMAS/KVCOMM)

![离散文本交接与中间状态交接的两条计算路径](images/redrawn/2026-12-10_120608_447@2x.png){#fig-latent}

把离散路径简写成 $h_A\rightarrow y_A\rightarrow\operatorname{Embed}(y_A)\rightarrow h_B$，其中将生成、分词和接收端预填充都计入交接。连续路径可写成 $h_A\rightarrow\mathcal P(h_A)\rightarrow h_B$。LatentMAS 用连续向量生成潜在推理，再通过工作记忆交换状态。KVCOMM 针对跨上下文 KV 复用，需要处理共享片段之前的前缀改变引起的缓存偏移。一个改变 Agent 的生成和通信表示，一个旨在减少重复预填充。比较时分别观察有效字节、接收方省去的工作和交付质量。[LatentMAS 论文原图](https://arxiv.org/html/2511.20639) · [KVCOMM 论文与源码](https://github.com/FastMAS/KVCOMM)

在 LatentMAS 中，前一计算步最后一层隐向量 $h_t$ 经对齐矩阵投到输入嵌入域，按论文的尺度处理后作为下一步输入，逐步扩展连续推理状态。对齐矩阵利用输出投影和输入嵌入之间的关系求出，解决模型内部输出表示直接反馈时的分布偏移。产生的推理记录保留为共享工作记忆中的缓存状态，后继 Agent 用自身角色输入接续计算，末端才需要生成文本。能否跨运行时交付取决于模型权重、层布局、位置和缓存表示，向量维度相同仍不足以建立兼容性。[LatentMAS §3 与附录 A](https://arxiv.org/html/2511.20639#S3)

KVCOMM 针对同一文本片段前缀不同的情形。对一段共享内容，系统匹配附近的锚点，使用已缓存的锚点偏差构造加权偏移，并将偏移加到基准 K、V 上。新执行的缓存还可以被预测为共享片段或候选锚点，逐步扩大可复用范围。近似误差取决于锚点覆盖及上下文相似性，命中收益应扣除查找、状态处理和传输。在跨机情况下，只有省下的预填充或文本生成时间超过新增链路成本，关键路径才会缩短。[KVCOMM 原始实现与机制图](https://github.com/FastMAS/KVCOMM)

对标准 GQA，$L$ 层各存 K 和 V，每个位置各含 $H_{kv}$ 个宽 $d$ 的头。每元素 $b$ 字节、长度 $S$ 时，载荷为 $2LSH_{kv}db$。取 $L=64,S=512,H_{kv}=8,d=128,b=2$ 得 128 MiB，同样长度的 INT32 token ID 仅 2 KiB。缩减到四分之一层可降到 32 MiB，接收端能否从部分状态恢复所需计算是另一项实验。传输耗时至少含序列化、固定往返与载荷除以有效带宽；应将它与省去的实际 prefill 时间对照。

全书的 LLMSys-50B Dense 只有 16 层常规 GQA，其他 48 层带固定大小的递归和卷积状态。按冻结配置，完整逻辑状态为 $65536S+206045184$ 字节。500B-A40 的 DSA 使用 48 份潜缓存和 12 份独立索引缓存，每 token 为 $2[48(512+64)+12\times128]=58368$ 字节。两种结构在 32K 位置分别约 2.192 与 1.781 GiB。状态大小衡量完整快照的载荷；共享内存句柄、增量传输与量化元数据会改变线上流量。

V4-style 替代注意力提供另一个结构对照。48 层各保留至多 128 个近邻状态，23 个 CSA 层按 4 倍聚合并带宽为 128 的索引状态，23 个 HCA 层按 128 倍聚合。BF16 下按参考配置计算逻辑字节数：

$$
2\left[48\min(S,128)\cdot512
+23\left\lfloor\tfrac S4\right\rfloor(512+128)
+23\left\lfloor\tfrac S{128}\right\rfloor512\right].
$$

在 32K token 时约为 241.75 MiB，压缩器状态另计。@fig-state-transfer还对比了 GQA 全量、四分之一层、INT8 和 INT32 序列的载荷。更换缓存架构改变了哪些位置和哪些状态需要保留，接收端的兼容性和质量仍要单独测量。

| 参考结构 | 32K token 的完整逻辑状态 | 主要构成 |
| --- | ---: | --- |
| LLMSys-50B Dense | 2.192 GiB | GQA 位置缓存与固定递归、卷积状态 |
| LLMSys-500B-A40 DSA | 1.781 GiB | 潜缓存、位置分量与独立索引 |
| V4-style BF16 | 241.75 MiB | 近邻窗口、CSA 与 HCA 聚合缓存 |

::: {#fig-cache-comparison layout-ncol=2}
![GQA、压缩分支及文本索引的逻辑载荷](images/state-transfer.svg){#fig-state-transfer}

![参考 Dense 与 DSA 的完整状态快照](images/model-cache.svg){#fig-model-cache}

不同表示和注意力结构下的通信量。相同字节数可以对应不同语义与计算成本。
:::

## 动态协作与组织演进

### Agent 节点选择与连接优化

节点选择决定谁参与，边选择决定谁读谁的消息。拓扑生成还可以随输入变化：纯文本报告跳过视觉节点，扫描表格打开 OCR 和校验支路，只有两个提取器单位不一致时才增加仲裁边。定义 $A_{ij}^{(r)}=1$ 表示第 $r$ 轮从 $i$ 向 $j$ 发送信息。比较相邻两轮矩阵，即可区分是节点退出、连接裁剪还是同一批节点改变发言顺序。

![节点和连接在选择、裁剪与重新组织时的变化](images/redrawn/2026-12-10_120620_064@2x.png){#fig-rewire}

每轮图可写作 $G_A^{(r)}=(V^{(r)},E^{(r)})$。给定任务 $x$ 和状态 $s^{(r)}$，下一轮由 $G_A^{(r+1)}=\mathcal U(G_A^{(r)},x,s^{(r)})$ 决定。一种离线搜索方法把候选边写为 $A_{ij}\sim\operatorname{Bernoulli}(p_{ij})$，再最大化 $\mathbb E_{G\sim p_\theta}[Q(G)-\lambda C(G)]$。采样得到的图需要检查依赖、预算和可达性后才能执行。[GPTSwarm](https://arxiv.org/abs/2402.16823)

GPTSwarm 将提示、推理、工具等操作组织成节点集团。优化可改变节点的提示，也可以为候选通信边维护可学的连接概率。执行时从候选连接采样成一张可运行图，沿依赖运行节点并回传完成质量；在线执行开销受节点和输入边数共同影响。AgentPrune 在时空图上同时考虑同轮连接和跨轮历史连接，先学习它们对任务输出的贡献，再按训练得到的连续重要性做一次剪枝，用稀疏结构执行后续任务。跨轮边影响下一次可见证据，错误删掉唯一证据路径会让终端节点根本读不到输入。[GPTSwarm 方法与论文图](https://arxiv.org/abs/2402.16823) · [AgentPrune §3](https://arxiv.org/html/2410.02506)

### 任务感知的协作拓扑生成

设 $G_A=g_\theta(x,\mathcal A)$ 根据任务和可用执行者集合生成初始组织。文件类型在入队前即可识别，扫描输入可以直接打开视觉支路。两人对同一列含义发生冲突，要等到运行中收到结果，再根据状态新增仲裁节点。任务条件和运行状态因此对应不同的决策时间。[G-Designer](https://arxiv.org/abs/2410.11782)

G-Designer 首先把 Agent 的角色、能力描述编码成节点特征，把任务编码为额外虚拟节点，附到预设连接图。图编码器在这个图上聚合邻居信息，对节点隐向量估计均值和方差；解码器根据节点和任务表示计算候选通信关系，形成当前查询的图。运行时按照有向边把各节点结果送入后继提示，再通过任务指标和连接开销训练设计器。[G-Designer Figure 3、§4 与 Algorithm 1](https://arxiv.org/html/2410.11782#S4)

### 协作架构搜索与动态执行

架构搜索把规划、工具、推理和验证节点放进候选超图，从中采样可执行子图，在训练任务上评估质量与成本，再对新输入选择子图。优化边的代价取决于发送长度、接收次数以及是否重读历史。删除经常传递冗余内容的边可能节省输入；若删去唯一证据路径，最终答案即使流畅也无法复核。工程上应检查入口到验收节点的可达性、依赖完备性和预算上限，并在未参与搜索的任务上报告结果。

![从候选超图选择规划、工具调用和回答节点](images/redrawn/2026-12-10_120627_587@2x.png){#fig-supernet}

AgentPrune 在已有系统的时空消息图上识别冗余连接，执行一次剪枝；MaAS 从候选超图中按查询选择子架构。前者可以问“删去这条消息边后指标下降多少”，后者还可以问“该任务是否值得激活整个规划支路”。对后一类方法，搜索时消耗的模型调用和上线后的每查询成本应分列。[AgentPrune](https://arxiv.org/abs/2410.02506) · [MaAS](https://arxiv.org/abs/2502.04180)

例如六个节点的有向全连接图有 30 条边，双向星形有 10 条，单向环只有 6 条。每条边每轮发送 1 KiB 时，三者分别产生 30、10、6 KiB 的逻辑载荷；环上最远两点需要五跳，星形只需两跳。一轮的低通信量与完成同一信息交换所需的总时间可能给出不同排序。

MaAS 的一个候选算子可以包含多次调用，例如“生成两个提案并评审”。控制器逐层按当前查询和已选算子采样，遇到退出算子时停止扩展。样本子架构实际运行，返回任务质量和调用成本作为搜索反馈；论文还使用文本反馈调整算子。与仅开关边的方法相比，这一步同时决定该层做什么、需要调用多少次，以及何时直接结束。[MaAS 搜索与推理](https://arxiv.org/html/2502.04180)

![八个节点从全连接改为双向星形后的拓扑与邻接矩阵。连线表示双向连接，邻接矩阵每个着色单元计一条有向边。](images/topology.svg){#fig-topology-matrix}

@fig-topology-matrix 从同一组边直接生成拓扑与邻接矩阵。八节点全连接有 56 条有向边，双向星形保留 14 条。仿真从星形骨架逐档增加外圈边。保留中心时，任意两点间路径至多为两跳；新增外围边可让特定两点直接交换，到全连接时全图最远距离才缩成一跳。同一档位下，活跃节点越多，消息条数通常越大。每条双向连接计两条有向边，对应两次发送。

::: {#fig-topology-scaling layout-ncol=2}
![因外圈边增多而产生的连接数](images/topology-edges.svg){#fig-topology-edges}

![全连接、星形和环形的每轮通信量](images/topology-volume.svg){#fig-topology-volume}

动态组织图规模与通信量的两种控制变量。
:::

## Multi-Agent Scaling

### 协作规模与计算预算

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

![协调者与 Worker 的 Prefill、Decode、消息交接和等待时间线](images/redrawn/2026-12-10_120725_925@2x.png){#fig-agent-coordination-timeline}

### 协作收益与错误传播

在尚未饱和的分支过程中，设每个错误接触 $b$ 个下游，独立传播概率为 $\tau$，验证成功阻断的条件概率为 $v$。下一轮错误实例数的期望为 $e_{r+1}=b\tau(1-v)e_r$。当 $b=3,\tau=0.7$，无验证时每轮放大 2.1 倍；若 60% 的传播被阻断，则系数降到 0.84。这里数的是错误实例，可以大于一；在有回边、重复接收或容量限制的图上，不能把这个数直接解释为最终答案错误概率。[MAST 失败分类](https://arxiv.org/abs/2503.13657)

![独立验证在下游使用证据前阻断错误传播](images/redrawn/2026-12-10_120711_858@2x.png){#fig-agent-independent-validation}

Google Research 论文 v3 对 260 种配置的受控比较给出了任务结构上的分界：可平行探索的任务能从协调中受益，依赖逐步推进的任务可能因协作而退化。Table 5 基于轨迹额外开销估计放大倍数，独立组为 17.2，中心化组为 4.4。逐轮分支系数描述的是下一轮的错误实例数。对规格对照任务，相应的实验是固定三份报告与初始错误，检查同一个错误最终进入多少份提交，以及有多少能在验收前被拦截。[Google Research 的实验与指标说明](https://arxiv.org/html/2512.08296v3#S4)

Anthropic 在内部研究评估中报告，使用 Claude Opus 4 作为主 Agent、Claude Sonnet 4 作为子 Agent，相对于单 Opus 4 的基线有 90.2% 的相对提升。文章同时披露多 Agent 研究约用普通聊天的 15 倍 token，且观测到 token 使用量是评估方差的重要解释变量。这组工程结果没有提供同 token 的单模型反事实，不能把相对提升全部归给组织方式。[Anthropic 工程数据](https://www.anthropic.com/research/multi-agent-research-system)

MAST 将观察到的失败分为规格或系统设计问题、Agent 间不一致，以及任务验证与终止问题。举例说，上游按错误版本读取参数属于任务规格失配，两个执行者分别采用各自的单位并直接汇总属于协作不一致，协调者仅凭“已完成”的回复提交错误产物则暴露验收与终止缺陷。这几个问题分别落在输入契约、交接和收尾机制上。[MAST 原始失败分类与轨迹](https://arxiv.org/abs/2503.13657)

### 质量、延迟与计算成本

固定报告快照、验收器和模型预算，逐项记录提取正确率、证据定位、输入输出 token、工具调用与墙钟时间。把单个 50B Dense、单个 500B-A40、同构 50B Worker 和强协调者加轻量 Worker 分开比较。两种 LLMSys 模型是系统参考配置，不能从参数量推断报告正确率。实际评估可先筛出在质量、延迟、成本三个维度都被另一配置超越的点，再观察剩余配置中，为提高一项质量指标需要付出多少额外等待。

![协调开销与并行加速，以及验证比例与预期错误实例数。](images/scaling-errors.svg){#fig-coop-curves}

@fig-coop-curves 中协调开销使加速曲线出现峰值，验证改变错误实例的增长方向。在章节目录运行 `python3 images/simulate.py` 可重新生成图和逐点数据。[仿真源码](images/simulate.py) · [数值表](images/curves.csv)

系统目标可写作在 $Q\ge Q_{\min}$ 且 $T_{\mathrm{e2e}}\le T_{\max}$ 时选择 $(\mathcal A,G_A)$，使 $C_{\mathrm{total}}$ 最小。运行记录应包含任务与尝试标识、模型版本、父任务，以及输入、缓存命中、输出 token、消息字节、等待时间、验证结果与产物版本。时间区间存在包含关系时用执行轨迹表达，避免重复累加。对真实模型与数值仿真分别标记测量类型，缺测字段保留为空。

比较时至少保留单 Agent、单 Agent 并行调用工具、单 Agent 增加推理预算、独立采样投票、同构多 Agent、异构多 Agent 和动态组织七组。第一、二组分离工具 I/O 并发，第三、四组隔离增加推理或采样的影响，最后三组检验组织设计。分别报告固定 token、固定实际成本和固定时限下的结果。模型宽度、稀疏激活、缓存命中和输入输出比例都会改变每 token 的计算成本。当前章节的协同推理质量对照及 Pareto 前沿均缺现场模型实测，待在固定任务和验收器下测量。

### 复现实验

在本节目录运行以下命令。脚本只依赖 Python 3 标准库。

```bash
python3 images/schedule.py
python3 images/simulate.py
python3 images/experiments.py
```

[调度源码](images/schedule.py) · [任务轨迹](images/schedule.csv) · [解析曲线源码](images/simulate.py) · [数值数据](images/curves.csv) · [对照实验源码](images/experiments.py) · [对照实验数据](images/experiments.csv) · [路由分配记录](images/routing.json)

正文采用 draw.io 导出的技术示意图。每个图源页保留可编辑结构和原始整图，可在图层面板切换核对。调度甘特图、路由热图、通信量与扩展曲线、拓扑和邻接矩阵由实验脚本生成。[draw.io 图源](images/screenshot-reconstructions.drawio)

## 总结与思考

三份报告的对照任务展示了如何从产物依赖划分并行分支，再根据能力路由、证据交接和独立验收把它们合回一张表。更一般的多 Agent 计算图还会引入反馈、状态传递和动态拓扑。组织规定哪些节点可以协作，分工决定把工作交给谁，协同推理决定怎样合并局部判断，通信方案决定交接的状态和开销，动态组织让这些选择随任务变化。增加执行实体的收益取决于可分解的工作量、可用的模型能力、错误传播和剩余预算。系统应在可验收的质量、延迟和成本下选择与任务相称的组织。
