<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.4 Multi-Agent 协同

给三份技术报告做规格对照，最耗时的往往是追到附录，确认一个数字究竟属于哪个模型版本。三份报告可以同时读，但最后落到同一张表上的字段必须采用相同定义。怎样让三个执行者独立查证，又让汇总者看得见每个结论的依据？这两个要求分别决定了系统在哪里分叉、在哪里汇合。

Anthropic 的 Research 系统把这条路径用于开放式检索。主 Agent 根据问题划分调查方向，子 Agent 在各自的上下文中搜索、筛选，再把证据交回。这样既能同时走几条线索，也能让大量无关的工具返回留在局部上下文中。如果几个子任务都需要先读懂同一份很长的材料，重复预填充和交接就可能吃掉节省的时间。[Anthropic 工程复盘](https://www.anthropic.com/research/multi-agent-research-system)

Claude Code Agent Teams 将队友组织为独立会话，通过共享任务列表管理依赖与领取，并允许队友直接发消息。DeerFlow 的主执行流程把可独立完成的工作分给子 Agent，再由运行时管理子任务。Codex 的子 Agent 也可以在父任务继续推进时并行处理独立任务。阅读这些案例时，可追踪谁创建任务、谁读取中间状态，以及谁拥有最终提交权。[Claude Code](https://code.claude.com/docs/en/agent-teams) · [DeerFlow 架构](https://github.com/bytedance/deer-flow/blob/main/docs/ARCHITECTURE.md) · [Codex 子 Agent](https://developers.openai.com/codex/subagents)

## 多 Agent 架构与组织

### 从单 Agent 到协同智能

单 Agent 可以同时发起三次文档读取。工具并发缩短了 I/O 等待，接下来仍由同一个决策循环判断去哪一页追查。把每份报告交给一个 Worker 后，每个 Worker 都能根据刚读到的脚注决定下一步行动。多个 Worker 可以共享一份模型权重，保有各自的角色指令、可用工具、任务状态与上下文。比较系统时应保留单 Agent 工具并发这组基线，否则容易把工具并发的收益全部归给多 Agent。

![同一决策流与三个局部决策流的分派、汇总和验证](images/ScreenShot_2026-12-10_120405_170@2x.png){#fig-agent-coordination}

### Agent 组织拓扑与执行模式

独立探索适合先收集未经相互影响的候选。中心化组织把分派与验收集中到 Coordinator，便于统一口径，却会在汇总处排队。去中心化允许持有互补证据的两个 Worker 直接交换信息；层次化把局部汇总交给组长，可减少根节点直接读取的材料。混合拓扑可让组内直接沟通、组间经组长交接。同一张星形图既可以依次点名，也可以一次派出全部 Worker。组织图规定可走的边，实际执行轨迹还取决于数据何时就绪。[Google Cloud 设计模式](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)

![独立、中心化、去中心化、层次化、混合与动态组织结构](images/ScreenShot_2026-12-10_120414_043@2x.png){#fig-org}

| 执行方式 | 派发时机 | 汇合点 |
| --- | --- | --- |
| Sequential | 前一阶段产物确认后 | 每阶段交付时 |
| Parallel | 多个输入分别就绪后 | 依赖全部结果的节点 |
| Coordinator | 协调者按当前状态派发 | 中心统一验收 |
| Hierarchical Decomposition | 各局部协调者递归拆解 | 各层先局部汇合 |

Google 的模式图沿调用方向组织。读图时，可以把每条箭头映射为任务依赖、委派或返回。同一个 Coordinator 可以按就绪事件派发，也可以每层等齐才派发，后者的额外等待将在算例中出现。[Google Cloud 各执行模式原图](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)

![顺序、并行、中心协调和层次分解四种执行方式。根据 Google Cloud 架构指南绘制。](images/execution-patterns.png){#fig-execution-patterns}

[执行模式 draw.io 图源](images/execution-patterns.drawio)

### 任务依赖图与协作计算图

设 $G_T=(V_T,E_T)$ 表示产物之间的先后依赖，$G_A=(V_A,E_A)$ 表示执行实体间允许的通信关系。分配函数 $\phi:V_T\to 2^{V_A}$ 将每项任务映射到执行者集合。例如，提取一行参数可以只分给一个人，核对这一行却可以由两人独立完成。同一 Worker 也可以先后处理两份报告。

![从任务前驱关系映射到执行者及其交接关系](images/ScreenShot_2026-12-10_120422_528@2x.png){#fig-mapping}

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

![同构模型角色分工与异构模型、工具的协作](images/ScreenShot_2026-12-10_120431_908@2x.png){#fig-hetero}

### 能力感知与任务路由

先按数据访问权限、模态、容量和剩余预算筛选可行集合，再在其中按 $s_{ij}=q_{ij}-\lambda_c c_{ij}-\lambda_t t_{ij}-\lambda_r r_{ij}$ 排序。这里 $q,c,t,r$ 分别是任务 $i$ 在执行者 $j$ 上的预期质量、成本、含排队的延迟及风险，需归一到可比较的尺度。规则匹配适合硬约束，向量检索可从庞大能力目录召回候选，评分或模型判断再做选择。若慢速视觉模型是下一项任务唯一可用的执行者，把眼前的纯文本任务也派给它，即使局部得分最高也会延长整条路径。

![从任务需求、运行状态到候选 Agent 的能力路由](images/ScreenShot_2026-12-10_120443_827@2x.png){#fig-router}

@fig-route-sim 使用固定的六项任务、三个执行者和 12 单位预算。固定角色组由 Dense 处理文本与数字，由 Vision 处理扫描件，耗费 8 单位。规则组把两项数值任务交给 MoE，用满 12 单位。评分组把队列纳入评分，同时给剩余任务保留最低预算。固定角色和规则组均耗时 8 秒，评分组耗时 6 秒且花费 10 单位。评分组保留较容易的数值任务 C 在 Dense，把任务 F 送给 MoE，避免 MoE 的两项任务串行成为瓶颈。空队列评分是假设参数，分配与时间来自调度计算。

![空队列匹配矩阵与三种策略的执行者占用时间。灰格表示能力约束下不可选。](images/routing.svg){#fig-route-sim}

分配结果同时受质量权重和服务时间影响。规则组让 MoE 承担两项任务，占用 8 秒，即使另外两个执行者更早结束也无法缩短整体时长。若任务全部事先可见，可以将分配与调度联合求解，将模型可用性、预算和验收时间同时纳入约束。

### 动态委派与控制权转移

主 Agent 把专家作为工具调用时，等待其返回后继续判断。Handoff 则把当前分支的后续对话与决策交给接手者。前者适合“请核对表 2 中的单位”，后者适合“由熟悉该硬件的人继续向用户追问配置”。任务描述应携带输入快照、字段定义、可用工具和验收条件。创建执行者、委托任务、等待产物、恢复运行、取消和回收分别改变资源与任务的生命周期。取消请求与完成事件可能交错，最终记录需保留实际提交的版本。[OpenAI Agents SDK](https://openai.github.io/openai-agents-python/handoffs/)

![作为工具返回与转交后续控制权的两种执行路径](images/ScreenShot_2026-12-10_120451_665@2x.png){#fig-handoff}

## 协同推理与决策

### 并行推理与结果聚合

对输入 $x$，第 $i$ 个 Agent 在局部状态 $s_i$ 上生成候选 $y_i=f_i(x,s_i)$。聚合器输出 $y^*=\operatorname{Aggregate}(y_1,\ldots,y_N)$。字段明确时，可以统一单位后计数或加权；带证据的答案可以先按主张分组，再比较原文的可追溯性。Self-Consistency 提供了同一题生成多条推理路径、聚合最终答案的基线。[Self-Consistency](https://arxiv.org/abs/2203.11171)

对同一个二元问题独立采样三次，每次答对概率为 $p$。多数票答对包括恰好两票与三票全对，概率为 $3p^2(1-p)+p^3$。当 $p=0.7$，结果为 0.784。若三人引用同一条错误脚注，独立假设失效。设以概率 $u$ 三票复制同一个答案，其余时间独立，则成功率变为 $up+(1-u)(3p^2-2p^3)$。增加不同来源的证据在这里有明确作用，它可能降低共享错误的比例。对开放式报告还需先对齐字段与单位，才能谈投票。

![独立候选、跨轮反馈、层次聚合以及仲裁](images/ScreenShot_2026-12-10_120502_317@2x.png){#fig-reason}

### 交叉反馈与层次化融合

Debate 在下一轮让执行者看到其他候选及理由，适合指出推导中可具体定位的一步。Mixture-of-Agents 让下一层的每个节点读取上一层的全部输出，既能合并互补信息，也会重复读取相同材料。若相邻两层各宽 $k$，每份候选长 $s$ token，仅层间候选输入就有 $k^2s$ token。DyLAN 则把参与者选择与何时提前停止纳入执行过程。评估时要把交叉阅读、裁判生成及各轮等待都算入预算，并与同预算独立采样比较。[Multiagent Debate](https://arxiv.org/abs/2305.14325) · [Mixture-of-Agents](https://arxiv.org/abs/2406.04692) · [DyLAN](https://arxiv.org/abs/2310.02170)

令 $\mathcal N_i^{(r)}$ 为第 $r$ 轮向 $i$ 发消息的节点集合，则局部状态更新为

$$
s_i^{(r+1)}=F_i\!\left(s_i^{(r)},\operatorname{Agg}\{m_{ji}^{(r)}:j\in\mathcal N_i^{(r)}\}\right).
$$

若消息就是上轮回答，下一轮可写成 $y_i^{(r+1)}=f_i(x,y_i^{(r)},\{y_j^{(r)}:j\in\mathcal N_i^{(r)}\})$。Proposer–Critic 将反馈限制在提议与批评之间，仲裁器可以只在冲突未解决时启动。Smit 等在 ICML 2024 的对照研究发现，辩论结果对配置与超参数敏感。固定预算比较时要计入裁判输入、提前终止及额外重读。[辩论策略实测对照](https://proceedings.mlr.press/v235/smit24a.html) · [MoA 原论文 Figure 1](https://arxiv.org/html/2406.04692#S2.F1)

### 协商、仲裁与一致性决策

两份报告中的“总参数”可能分别包含和排除外部嵌入表。先要求每方返回定义和页码，再由仲裁者按字段字典裁决；若证据不足，提交“未披露”比再投一次票更有信息。Magentic-One 将总体计划与当前进展分开跟踪，局部动作连续无进展时回到外层重新规划。任务完成应由可检查的产物触发：三行数据是否都有版本、单位和来源，数值是否通过独立复算。[Magentic-One 技术报告](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/11/Magentic-One.pdf)

![从多方提案、冲突检查和仲裁到提交决议](images/ScreenShot_2026-12-10_120511_767@2x.png){#fig-commit}

@fig-supplementary 的左上图把共享答案概率 $u$ 从 0 扫到 1。三个样本在完全独立时正确率为 0.784，半数题共享答案时降至 0.742，完全共享时回到 0.7。每个配置运行 10,000 次随机试验并与解析式复核。真实模型的辩论与分层融合仍需固定任务和预算测量。

## Agent 通信与协议

### 信息表示与共享状态

对话消息适合传递意图，结构化对象适合表达任务状态，较大的表格和媒体则可写入共享工作区，让消息携带版本和定位。一次交接可以只发送报告版本、页码、单位、字段值及内容摘要。接收者据此定位原文；重新提取产生新版本，依赖旧值的汇总行可单独失效。共享工作区节省广播载荷，也带来了并发写入冲突，需要明确每个产物的提交者。

![对话历史与共享任务、产物和决策记录的读写路径](images/ScreenShot_2026-12-10_120529_750@2x.png){#fig-workspace}

五种通信维度可以分别落实到同一次委派。语义表达“核对这一行”，协议规定如何提交或查询，表示定义内容是 JSON、产物引用还是状态张量，交互模式决定轮询或流式更新，传输层提供实际字节通道。

![任务语义、协议、表示、交互模式和传输基础的五种通信维度。](images/ScreenShot_2026-12-10_120521_760@2x.png){#fig-communication-dimensions}

### MCP 与外部能力访问

主应用以 MCP Host 组织 Client，Client 与 Server 协商能力后可调用工具或读取资源。

### A2A 与跨 Agent 任务交互

一个核对 Agent 可以通过 MCP 读取 PDF，同时对另一个 Agent 暴露 A2A 任务接口。调用方从 Agent Card 了解对方支持的能力和接口，发送 Message；即刻可回答的问题可直接返回 Message，长任务可返回 Task，后续按任务标识查询状态或接收更新。Artifact 承载交付物，contextId 将相关交互归为一组。需要补材料时应续接等待输入的任务，已结束任务的修订则创建新的关联任务。[MCP 架构](https://modelcontextprotocol.io/docs/learn/architecture) · [A2A 任务生命周期](https://a2a-protocol.org/latest/topics/life-of-a-task/)

![跨 Agent 长任务的发现、提交、状态更新与产物交付](images/ScreenShot_2026-12-10_120540_446@2x.png){#fig-a2a}

### MCP 与 A2A 的联合实现

调用方通过 A2A 提交报告版本、字段字典及证据要求。远端通过 MCP 检索资料，完成后返回带页码的 Artifact。调用方收到产物更新时，按任务标识核对版本，再向 DAG 提交完成事件。多模态任务沿用同一接口：主 Agent 让不同节点分别交付脚本、画面、视频和音频，再把统一时间轴交给合成节点。[Google 创作系统参考实现](https://codelabs.developers.google.com/ai-creative-studio-adk-a2a)

![两个 Agent 通过 A2A 交接，各自通过 MCP 使用外部能力](images/ScreenShot_2026-12-10_120551_658@2x.png){#fig-protocol}

[打开此图的 draw.io 可编辑结构](images/protocol.drawio)

![创作任务通过 A2A 分派给异构执行者，各节点通过 MCP 访问各自所需的模型能力与工具。](images/ScreenShot_2026-12-10_120559_226@2x.png){#fig-multimodal-coop}

把同一行证据序列化为 UTF-8 文本、紧凑 JSON 和产物引用，发送体分别为 50、70、27 字节。向八方各发一次分别需要 400、560、216 字节。若八个接收方都要再读取 70 字节产物，引用路径的逻辑总载荷变成 776 字节。在 2 ms 固定时延、1 MB/s 有效带宽下，JSON 单次接收约 2.07 ms，引用加回源约 4.10 ms。真实 RPC 还要计入头部、认证、连接复用和并发。引用可以按需只取一部分，也可以命中共享缓存，这两项都会改变比较。

### 潜空间通信与模型状态传递

文本交接需要发送方解码、接收方重新分词并预填充。潜表示可把中间状态直接交给后继；接收方需要能解释其维度、位置、模型层和条件上下文。相同张量形状无法保证含义一致。KV 复用还依赖前缀、位置编码及权重版本；换了前缀，相同文字的上下文表示也会改变。[LatentMAS](https://arxiv.org/abs/2511.20639) · [KVCOMM](https://github.com/FastMAS/KVCOMM)

![离散文本交接与中间状态交接的两条计算路径](images/ScreenShot_2026-12-10_120608_447@2x.png){#fig-latent}

把离散路径简写成 $h_A\rightarrow y_A\rightarrow\operatorname{Embed}(y_A)\rightarrow h_B$，其中将生成、分词和接收端预填充都计入交接。连续路径可写成 $h_A\rightarrow\mathcal P(h_A)\rightarrow h_B$。LatentMAS 用连续向量生成潜在推理，再通过工作记忆交换状态。KVCOMM 针对跨上下文 KV 复用，需要处理共享片段之前的前缀改变引起的缓存偏移。一个改变 Agent 的生成和通信表示，一个旨在减少重复预填充。比较时分别观察有效字节、接收方省去的工作和交付质量。[LatentMAS 论文原图](https://arxiv.org/html/2511.20639) · [KVCOMM 论文与源码](https://github.com/FastMAS/KVCOMM)

对标准 GQA，$L$ 层各存 K 和 V，每个位置各含 $H_{kv}$ 个宽 $d$ 的头。每元素 $b$ 字节、长度 $S$ 时，载荷为 $2LSH_{kv}db$。取 $L=64,S=512,H_{kv}=8,d=128,b=2$ 得 128 MiB，同样长度的 INT32 token ID 仅 2 KiB。缩减到四分之一层可降到 32 MiB，接收端能否从部分状态恢复所需计算是另一项实验。传输耗时至少含序列化、固定往返与载荷除以有效带宽；应将它与省去的实际 prefill 时间对照。

全书的 LLMSys-50B Dense 只有 16 层常规 GQA，其他 48 层带固定大小的递归和卷积状态。按冻结配置，完整逻辑状态为 $65536S+206045184$ 字节。500B-A40 的 DSA 使用 48 份潜缓存和 12 份独立索引缓存，每 token 为 $2[48(512+64)+12\times128]=58368$ 字节。两种结构在 32K 位置分别约 2.192 与 1.781 GiB。状态大小衡量完整快照的载荷；共享内存句柄、增量传输与量化元数据会改变线上流量。

V4-style 替代注意力提供另一个结构对照。48 层各保留至多 128 个近邻状态，23 个 CSA 层按 4 倍聚合并带宽为 128 的索引状态，23 个 HCA 层按 128 倍聚合。BF16 下按参考配置计算逻辑字节数：

$$
2\left[48\min(S,128)\cdot512
+23\left\lfloor\tfrac S4\right\rfloor(512+128)
+23\left\lfloor\tfrac S{128}\right\rfloor512\right].
$$

在 32K token 时约为 241.75 MiB，压缩器状态另计。@fig-supplementary 的右下面板还对比了 GQA 全量、四分之一层、INT8 和 INT32 序列的载荷。更换缓存架构改变了哪些位置和哪些状态需要保留，接收端的兼容性和质量仍要单独测量。

## 动态协作与组织演进

### Agent 节点选择与连接优化

节点选择决定谁参与，边选择决定谁读谁的消息。拓扑生成还可以随输入变化：纯文本报告跳过视觉节点，扫描表格打开 OCR 和校验支路，只有两个提取器单位不一致时才增加仲裁边。定义 $A_{ij}^{(r)}=1$ 表示第 $r$ 轮从 $i$ 向 $j$ 发送信息。比较相邻两轮矩阵，即可区分是节点退出、连接裁剪还是同一批节点改变发言顺序。

![节点和连接在选择、裁剪与重新组织时的变化](images/ScreenShot_2026-12-10_120620_064@2x.png){#fig-rewire}

每轮图可写作 $G_A^{(r)}=(V^{(r)},E^{(r)})$。给定任务 $x$ 和状态 $s^{(r)}$，下一轮由 $G_A^{(r+1)}=\mathcal U(G_A^{(r)},x,s^{(r)})$ 决定。一种离线搜索方法把候选边写为 $A_{ij}\sim\operatorname{Bernoulli}(p_{ij})$，再最大化 $\mathbb E_{G\sim p_\theta}[Q(G)-\lambda C(G)]$。采样得到的图需要检查依赖、预算和可达性后才能执行。[GPTSwarm](https://arxiv.org/abs/2402.16823)

### 任务感知的协作拓扑生成

设 $G_A=g_\theta(x,\mathcal A)$ 根据任务和可用执行者集合生成初始组织。文件类型在入队前即可识别，扫描输入可以直接打开视觉支路。两人对同一列含义发生冲突，要等到运行中收到结果，再根据状态新增仲裁节点。任务条件和运行状态因此对应不同的决策时间。[G-Designer](https://arxiv.org/abs/2410.11782)

### 协作架构搜索与动态执行

架构搜索把规划、工具、推理和验证节点放进候选超图，从中采样可执行子图，在训练任务上评估质量与成本，再对新输入选择子图。优化边的代价取决于发送长度、接收次数以及是否重读历史。删除经常传递冗余内容的边可能节省输入；若删去唯一证据路径，最终答案即使流畅也无法复核。工程上应检查入口到验收节点的可达性、依赖完备性和预算上限，并在未参与搜索的任务上报告结果。

![从候选超图选择规划、工具调用和回答节点](images/ScreenShot_2026-12-10_120627_587@2x.png){#fig-supernet}

AgentPrune 在已有系统的时空消息图上识别冗余连接，执行一次剪枝；MaAS 从候选超图中按查询选择子架构。前者可以问“删去这条消息边后指标下降多少”，后者还可以问“该任务是否值得激活整个规划支路”。对后一类方法，搜索时消耗的模型调用和上线后的每查询成本应分列。[AgentPrune](https://arxiv.org/abs/2410.02506) · [MaAS](https://arxiv.org/abs/2502.04180)

例如六个节点的有向全连接图有 30 条边，双向星形有 10 条，单向环只有 6 条。每条边每轮发送 1 KiB 时，三者分别产生 30、10、6 KiB 的逻辑载荷；环上最远两点需要五跳，星形只需两跳。一轮的低通信量与完成同一信息交换所需的总时间可能给出不同排序。

![连接变化及对应邻接矩阵。矩阵可辨认中心骨架与外围边。](images/ScreenShot_2026-12-10_120649_125@2x.png){#fig-topology-matrix}

仿真从双向星形骨架逐档增加外圈边。保留中心时，任意两点间路径至多为两跳；新增外围边可让特定两点直接交换，到全连接时全图最远距离才缩成一跳。同一档位下，活跃节点越多，消息条数通常越大。每条双向连接计两条有向边，对应两次发送。

![四组可复现对照。左上改变共享错误，右上改变消息扇出，左下改变外圈边，右下改变缓存表示。](images/experiments.svg){#fig-supplementary}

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

![协调者与 Worker 的 Prefill、Decode、消息交接和等待时间线](images/ScreenShot_2026-12-10_120725_925@2x.png){#fig-agent-coordination-timeline}

### 协作收益与错误传播

在尚未饱和的分支过程中，设每个错误接触 $b$ 个下游，独立传播概率为 $\tau$，验证成功阻断的条件概率为 $v$。下一轮错误实例数的期望为 $e_{r+1}=b\tau(1-v)e_r$。当 $b=3,\tau=0.7$，无验证时每轮放大 2.1 倍；若 60% 的传播被阻断，则系数降到 0.84。这里数的是错误实例，可以大于一；在有回边、重复接收或容量限制的图上，不能把这个数直接解释为最终答案错误概率。[MAST 失败分类](https://arxiv.org/abs/2503.13657)

![独立验证在下游使用证据前阻断错误传播](images/ScreenShot_2026-12-10_120711_858@2x.png){#fig-agent-independent-validation}

Google Research 论文 v3 对 260 种配置的受控比较给出了任务结构上的分界：可平行探索的任务能从协调中受益，依赖逐步推进的任务可能因协作而退化。Table 5 基于轨迹额外开销估计放大倍数，独立组为 17.2，中心化组为 4.4。逐轮分支系数描述的是下一轮的错误实例数。对规格对照任务，相应的实验是固定三份报告与初始错误，检查同一个错误最终进入多少份提交，以及有多少能在验收前被拦截。[Google Research 的实验与指标说明](https://arxiv.org/html/2512.08296v3#S4)

### 质量、延迟与计算成本

固定报告快照、验收器和模型预算，逐项记录提取正确率、证据定位、输入输出 token、工具调用与墙钟时间。把单个 50B Dense、单个 500B-A40、同构 50B Worker 和强协调者加轻量 Worker 分开比较。两种 LLMSys 模型是系统参考配置，不能从参数量推断报告正确率。实际评估可先筛出在质量、延迟、成本三个维度都被另一配置超越的点，再观察剩余配置中，为提高一项质量指标需要付出多少额外等待。

![四组解析曲线。横轴分别为执行槽数、传播轮次、上下文长度与参与节点数；缓存面板计完整单序列逻辑状态。](images/curves.svg){#fig-coop-curves}

@fig-coop-curves 中协调开销使加速曲线出现峰值，验证改变错误实例的增长方向；缓存和通信两个面板则分别改变模型结构与组织结构。在章节目录运行 `python3 images/simulate.py` 可重新生成图和逐点数据。[仿真源码](images/simulate.py) · [数值表](images/curves.csv)

系统目标可写作在 $Q\ge Q_{\min}$ 且 $T_{\mathrm{e2e}}\le T_{\max}$ 时选择 $(\mathcal A,G_A)$，使 $C_{\mathrm{total}}$ 最小。运行记录应包含任务与尝试标识、模型版本、父任务，以及输入、缓存命中、输出 token、消息字节、等待时间、验证结果与产物版本。时间区间存在包含关系时用执行轨迹表达，避免重复累加。对真实模型与数值仿真分别标记测量类型，缺测字段保留为空。

### 复现实验

在本节目录运行以下命令。脚本只依赖 Python 3 标准库。

```bash
python3 images/schedule.py
python3 images/simulate.py
python3 images/experiments.py
```

[调度源码](images/schedule.py) · [任务轨迹](images/schedule.csv) · [解析曲线源码](images/simulate.py) · [数值数据](images/curves.csv) · [对照实验源码](images/experiments.py) · [对照实验数据](images/experiments.csv) · [路由分配记录](images/routing.json)

正文使用原始截图保留构图及标注。draw.io 文件按截图文件名排序，每页包含可编辑结构和完整原图，可通过图层切换核对。曲线与热图由实验脚本生成。[draw.io 图源](images/screenshot-reconstructions.drawio)

## 总结与思考

回到三份报告。只有让各分支自主追查才需要独立决策流；决定它们何时并行的是任务依赖，决定交接后能否继续使用的是证据契约。加第四个 Worker 前，可以先问：就绪队列里还有独立工作吗？裁判看到的证据来自几个真正独立的来源？新增一次消息传递是否比接收方重新读取原文更便宜？这三个问题分别落到关键路径、错误相关性与通信代价，也给出了下一次系统实验应该改变的变量。
