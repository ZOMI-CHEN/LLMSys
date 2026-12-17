<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.3 Agent Harness (DONE)

::: {.source-credit}
By ZOMI
:::


核对三份模型报告时，Agent 已经从第一份报告确认了版本、总参数和来源页码。读第二份报告时，下载的文件恰好缺了参数表所在的页。下一步当然可以重新找资料，但系统还要回答几个具体的问题。已经核验的字段存在哪里？换一份报告后，怎样避免把不同版本的参数填到同一行？任务关闭后再恢复，谁知道已经查到了哪里？交付前，谁来检查对照表能否逐项回到原文？

3.1 讨论模型如何选择动作，3.2 讨论选择动作时应看见哪些知识。**Agent Harness** 是围绕模型组织任务的运行系统。它把目标、权限和验收标准落实到工具分派、状态保存与交付。三份报告核对和四周会议协调是贯穿本节的教学任务。产品机制依据公开资料，任务记录、故障和算例采用明确的教学设定。

## Agent Harness 架构

报告缺页时，LLM 可以提出搜索镜像的动作。系统能否完成任务，还取决于这个动作所用的权限、工具参数、保留下来的工作进度和最终验收条件。先沿一次完整交互看这些职责由谁承担，再看客户端怎样连接到 Harness。

### Harness 基本原理

用户要求在工作区交付一份规格对照表，逐项核对三份报告的版本、总参数、激活参数和 Attention 架构。每个字段附文档标识和页码，报告未披露的字段明确标记，仍缺证据的字段留在待办中。用 Manus 的任务环境承载这个例子时，浏览器和文件工具分别负责找报告和保留取证结果。LLM 负责决定本轮查哪份报告、回读哪段文字、怎样解释字段。沿 @fig-harness-report-sequence 的下半段看，缺页会触发补证与修复，最终验收读取工作区里的真实产物。

![三份报告核对的执行时序。模型提出动作，Harness 按授权执行，工具和工作区提供原文及验收证据。](images/harness-report-sequence.png){#fig-harness-report-sequence}

沿报告缺页这一步区分五个对象。LLM 决定去哪里补证，循环把新观测带入下一轮，Harness 保存已确认的字段并依据验收规则决定是否交付。若承载它的进程退出，Runtime 负责让后续执行接上已提交的状态。报告下载和 PDF 读取发生在 Sandbox 中。

| 对象 | 系统职责 |
| --- | --- |
| Foundation Model（本例为 LLM） | 理解证据、推理并产生动作或完成提议 |
| Agent Loop | 循环组织模型决策、工具调用和环境反馈 |
| Agent Harness | 组织模型、工具、上下文、状态、授权和验收 |
| Agent Runtime | 提供运行生命周期、事件处理、持久化和故障恢复 |
| Sandbox | 提供受约束的执行环境及文件、进程与网络边界 |

不同框架可以把 Harness 和 Runtime 实现在同一进程，也可以让多个 Harness 接入同一 Runtime。表中划分的是逻辑职责，组件接口由具体实现定义。

把任务写成 $(G,P,V)$，其中 $G$ 是目标，$P$ 是动作与资源约束，$V$ 是验收标准。第 $t$ 步的任务状态 $S_t$ 包括已核验字段、尚未核验的页码和等待中的动作，$W_t$ 是报告、证据索引及对照表所在的工作区。一次运行转移可写为

$$
\begin{aligned}
C_t &= B(G,S_t,W_t), &
a_t &\sim \pi_\theta(\,\cdot\mid C_t),\\
d_t &= \mathcal{G}(a_t,S_t,P), &
(o_t,W_{t+1}) &= \mathcal{E}(a_t,W_t)\quad\text{当 }d_t=\text{allow},\\
S_{t+1} &= U(S_t,a_t,o_t).
\end{aligned}
$$

构造器 $B$ 装配模型上下文，$a_t$ 是结构化动作提议。策略门 $\mathcal G$ 返回放行、拒绝或等待批准。执行环境 $\mathcal E$ 在放行后产生观测 $o_t$，例如文件路径、页数、哈希或错误。拒绝和等待也会产生状态变化，分别记录原因和待确认动作。验收器读取产物、证据与 $V$，控制器据其结论选择继续、交付、部分交付或终止。@fig-harness-architecture 从①到⑨标出动作、观测和验收相互衔接的路径。

![Harness 的控制平面、执行平面、持久状态与工作区。绿色路径将观测和验收结论返回控制器。](images/harness-architecture.png){#fig-harness-architecture}

沿 @fig-harness-architecture 阅读一次完整执行：

| 阶段 | 谁在做什么 |
| --- | --- |
| ① 任务进入 | Controller 接收目标、策略和验收标准，建立任务或定位已提交的检查点。 |
| ② 上下文装配 | Context Builder 根据最新状态装入任务与证据，恢复时由 Controller 先从 Durable State 读出进度。 |
| ③ 模型决策 | Foundation Model 产生下一步动作，或提交候选产物与完成提议。 |
| ④ 策略裁决 | Policy Gate 校验动作、目标资源和授权。拒绝或等待审批会返回 Controller，批准后按当前状态重新检查。 |
| ⑤ 工具分派 | Dispatcher 仅接收已放行的动作，选择执行端及调用参数。 |
| ⑥ 环境执行 | 沙箱、浏览器或连接器执行，必要时读取或写入工作区。 |
| ⑦ 状态更新 | 观测形成状态增量和动作回执，实例可先提交持久状态再推进下一轮。 |
| ⑧ 任务验收 | 完成提议触发 Verifier 读取真实产物，返回通过或带证据的失败结果。 |
| ⑨ 交付和终止 | Controller 依据验收结论与预算交付、调度修复，或记录失败、取消及部分交付。 |

Prompt Engineering 调整一次模型调用的指令。Context Engineering 调整当前调用可见的状态、工具和证据。Harness Engineering 把这些调用放进可运行的环境，并建立策略、恢复与验收闭环。@fig-harness-engineering-levels 从左到右扩大优化对象。同一句提示和同一段证据可以被多个 Harness 复用，能否在中断后恢复交付取决于外部状态和执行规则。

![Prompt、Context 与 Harness Engineering 的优化对象。右栏的反馈路径连接环境、恢复与验收。](images/harness-engineering-levels.png){#fig-harness-engineering-levels width="75%"}

### Harness 系统架构

Codex App Server [[1]](#ref-1) 把运行能力封装为可接入的服务。编辑器、桌面应用和其他客户端通过双向 JSON-RPC 连接服务端。服务端复用核心 Harness，统一组织模型调用、工具事件和审批请求。界面可以逐项展示进度，断连客户端可以基于会话重新建立视图。任务能持续多久仍取决于承载 App Server 的进程和部署方式。

Stdio Reader [[1]](#ref-1) 接收 JSON-RPC 请求，Message Processor 将其译为核心操作，并把核心事件转换为客户端可消费的通知。Thread Manager 为每个 Thread 建立或恢复核心会话。同一个进程接口也能服务第一方客户端和第三方集成。两处边界分别见 @fig-harness-codex-a 与 @fig-harness-codex-b。

::: {#fig-harness-codex layout-ncol=1}
![App Server Process Flow [[1]](#ref-1)](images/codex-process.png){#fig-harness-codex-a}

![第一方和第三方客户端接入 [[1]](#ref-1)](images/codex-clients.png){#fig-harness-codex-b}

Codex App Server 的内部进程与客户端接入。OpenAI 官方原图。
:::

以代码修改为例，一次请求可以产生多个文件变更、命令输出和审批事件。工作提交后，Message Processor 直接订阅对应的 Core Thread，客户端通过稳定的通知协议更新界面。

客户端接入方式由部署决定。本机 IDE 可以由客户端启动 App Server 进程并通过 stdio 通信，托管界面则可由服务端持有运行环境和连接。由同一个 Harness 承载代码修改和测试的好处是，接入方可以复用工具、状态与审批准则。传输服务需要处理独立的连接生命周期，任务持久性也要由运行环境和会话存储保证。OpenAI 将这种能力进一步开放给第三方客户端和工作流，平台化实例见后文的 Codex 工程案例。

其会话模型 [[2]](#ref-2) 有三个粒度。**Thread** 是多轮会话及其历史。**Turn** 是对一次用户输入的工作过程，可以包含多个模型与工具步骤。**Item** 是客户端可观察的工作单元，诸如代理消息、命令执行或文件修改。客户端订阅事件来更新界面，能直接知道命令何时开始和结束。App Server 同时处理客户端请求、服务端通知和需要客户端响应的服务端请求，审批属于最后一种。

### Harness 执行接口

Model API 的一次调用接受输入并产生文本或工具提议。Harness API 需要表达跨调用状态，以及动作何时开始、由谁确认、最终是否完成。以 Codex App Server 协议为例，客户端先用 thread/start 或 thread/resume 建立会话，再用 turn/start 提交输入。服务端发出的 item/started 和 item/completed 描述工作单元的起止，输出增量通知用于实时显示。若命令需要许可，item/commandExecution/requestApproval 由服务端向客户端发出，客户端用对应的 JSON-RPC 请求 ID 回应。用户端的“允许本次运行”和工具端的“命令退出为 0”是两条不同事件。

更完整的状态转移和调用边界可在下面展开。

:::::: {.callout-note collapse="true"}
## 扩展阅读 · 执行接口与状态样例

$$
y=F_\theta(x),\qquad (S_{t+1},E_t)=H(S_t,I_t).
$$

前式中 $x$ 和 $y$ 是一次模型请求与响应。后式中 $I_t$ 可以是用户输入、审批答复或环境事件，$S_t$ 是 Harness 会话状态，$E_t$ 是该次推进产生的有序事件序列。一个输入可以触发多次模型调用，同一 Turn 也可以跨越多个这样的状态转移。

| 对象 | 生命周期 | 可观察信息 |
| --- | --- | --- |
| Thread | 多轮工作，客户端可以恢复或重新接入 | 会话 ID、历史与当前状态 |
| Turn | 一次用户输入引发的工作，可等待审批或取消 | 状态、错误和所含 Item |
| Item | Turn 中可单独观察的对象 | 模型消息、文件修改、命令或工具结果 |

协议连接建立时先执行初始化握手。通知没有待回复的请求 ID，审批请求则必须用同一 JSON-RPC ID 应答。客户端重连应读取持久状态，再接续增量事件，避免把同一条命令输出误认成新的工具执行。

在 Codex App Server 协议 [[2]](#ref-2) 中，工具调用属于已建立 Turn 中的 Item。需要审批时，服务端发出单独的请求，客户端应答后，工具仍须单独上报执行结果。@fig-harness-codex-approval-a [[1]](#ref-1) 给出会话建立顺序，@fig-harness-codex-approval-b 展开获准执行的分支。

::: {#fig-harness-codex-approval layout-ncol=1}
![Thread 与 Turn 的生命周期 [[2]](#ref-2)](images/codex-turn.png){#fig-harness-codex-approval-a}

![工具执行及可选审批 [[2]](#ref-2)](images/codex-protocol.png){#fig-harness-codex-approval-b}

Codex 会话与工具审批协议。OpenAI 官方原图。
:::

报告核对的教学接口可以进一步缩小。调用方给出 $G,P,V$，服务端返回任务 ID，随后用事件查询进度。要支持可恢复的外部写入，每条事件还应带任务 ID、动作 ID、状态版本及可选的外部回执。报告核对时，客户端关心“规格表通过验收”。运行层需要保留导致该结论的读页记录和检查结果。客户端协议可以稳定，内部仍可替换模型或浏览器工具。

::::::

## 执行环境与工具系统

执行环境决定 Agent 能看见哪些对象、能在哪些地方留下状态，以及环境故障会损失什么。报告全文、证据索引与输出表的所在位置，应当在设计工具接口前确定。

### 执行环境与工作区

Manus Sandbox [[3]](#ref-3) 将文件操作、命令与浏览器等能力放进任务环境。报告核对可以在沙箱下载 PDF、计算哈希、查页和提取表格，再将对照表交付给用户。工具实际返回的路径、报告版本、哈希和页码共同定位证据。若抓到了同名新版文件，Harness 应创建新的文档标识，并重验受影响的行。浏览器的 DOM 抽取适合定位结构化内容，截图和渲染页则可以核对跨列标题、脚注和扫描页面。

Manus 的任务隔离示意 @fig-harness-manus-sandbox（来源 [[3]](#ref-3)） 将任务画在独立的计算环境里，每个环境对应自己的操作记录和输出。沿报告核对的路径看，隔离边界包围的是围绕任务组织的浏览器、命令和文件。

![Manus Sandbox [[3]](#ref-3) 的任务执行环境。Manus 官方原图。](images/manus-sandbox.webp){#fig-harness-manus-sandbox}

Manus Cloud Computer [[4]](#ref-4) 提供另一种生命周期，文件、应用和环境可跨任务保留。一次报告交付可以只保存产物和证据副本。每周执行的固定流程则可能需要保留模板、依赖和配置。两种环境都需要明确工具的执行位置、状态的保存位置及用户拿到产物的位置。报告若只写在旧执行进程的临时目录，恢复后的路径便可能已经无效。

| 执行对象 | 边界与生命周期 |
| --- | --- |
| Sandbox | 隔离策略所包围的实际执行域，可以由进程、容器或 VM 承载 |
| VM | 提供虚拟硬件和独立客体内核，启动和内存成本取决于实现 |
| Container | 使用宿主内核，通过命名空间、资源限制等隔离，镜像可用于重建 |
| Workspace | 任务文件的逻辑目录，可以独立于执行环境挂载、保留与交换 |
| Snapshot | 特定时点的文件系统、卷或运行环境状态，恢复范围取决于快照类型 |
| Browser Runtime | 提供网页渲染、DOM、截图和交互，可拥有独立的会话生命周期 |
| Connector Runtime | 承载服务接口及其身份与权限，交付事件用回执定位真实结果 |

三份报告的工作区可以采用以下文件契约。原文按版本保留，证据索引引用原页，提取结果可重算，两个交付物从验收后的字段生成。

~~~text
workspace/
├── reports/          # 原始文档、版本和内容哈希
├── evidence/         # 页码、原文片段及对应的文档标识
├── extracted_data/   # 解析和归一化后的记录
├── comparison.csv
└── final_report.md
~~~

### 控制面与执行面解耦

Claude Managed Agents [[5]](#ref-5) 将 Harness、Sandbox 和 Session 拆为稳定的接口。Harness 调用模型并路由工具，Sandbox 提供文件和执行环境，Session 使用追加式日志记录事件。在共置架构中，控制进程、工具运行时与本地状态可能共享一个故障域。把会话状态和工作区放到独立服务后，运行环境可以重新创建，控制器可以用已知的会话位置和产物引用恢复。@fig-harness-deployment 的两栏展示这两种逻辑部署，推理服务可以从外部接入。

![Harness 与工具运行时共置，以及通过独立会话和工作区解耦。](images/harness-deployment.png){#fig-harness-deployment}

Anthropic 的 @fig-harness-managed-agents（来源 [[5]](#ref-5)） 将 Harness 放在中间，分别连接 Session、Sandbox、工具与编排。Session 的追加事件流可独立推进，Sandbox 通过执行接口按需接入。

组件关系确定后，@fig-harness-managed-agents-b（依据 [[5]](#ref-5)） 给出接口签名。重点对照 Session 的事件追加、编排器按会话唤醒和 Sandbox 先 provision 再 execute 的边界。

::: {#fig-harness-managed-agents layout-ncol=1}
![Harness、Session、Sandbox、Tools 和 Orchestration [[5]](#ref-5)](images/managed-agents.png){#fig-harness-managed-agents-a width="75%"}

![公开设计 [[5]](#ref-5) 中的组件接口伪代码与可替换后端](images/managed-interfaces.png){#fig-harness-managed-agents-b}

Anthropic Managed Agents 的组件关系和稳定接口。
:::

稳定接口把资源分配、环境执行和事件提交分开。下列签名是 Anthropic 公开接口思想的简化表达：

~~~text
execute(name, input)
provision(resources)
emitEvent(id, event)
getSession(id)
wake(sessionId)
~~~

当 Harness 进程故障时，编排器唤起新实例，实例读取已持久化 Session，按事件顺序重建当时的工作进度，检查悬而未决的动作后继续。若丢失的是 Sandbox，就重新 provision 环境、挂载已保存产物及依赖清单，再按需要运行验证。日志能告诉新执行者“工作到了哪里”，但一条“写入文件成功”的事件无法还原未保存的文件内容，也不会恢复进程堆、打开的连接或 GPU 状态。文件版本和环境快照应单独保存。

组件解耦还改变了任务启动的依赖关系。控制器可以先开始模型调用，到首次执行文件或命令工具时再启动 Sandbox。Anthropic 的报告 [[5]](#ref-5) 给出该系统的冷启动数据，P50 TTFT 约下降 60%，P95 下降超过 90%。若任务的首步必然访问 Sandbox，启动成本可能移到首 token 之后。比较解耦前后还需测量首个工具结果和最终交付的时间。OpenAI Agents API [[6]](#ref-6) 同样把托管执行作为服务能力暴露，应用通过运行接口使用隔离环境。各自的会话、环境和权限接口取决于产品协议。

| OpenAI Agents API 环境 | 运行边界与接入方式 |
| --- | --- |
| none | 不附接 Sandbox，应用提供函数工具或虚拟 Shell，托管 Harness 可接入远程 MCP |
| openai_hosted | 由 OpenAI 为 Session 创建和管理 Sandbox，应用配置预置文件、包或网络要求 |
| self_hosted | 应用管理计算和生命周期，Sandbox 通过相应连接接口接入托管 Harness |

这三种方式的主要区别在于执行资源的归属和接入边界。Session、任务和事件接口仍可由托管 Harness 提供。自托管 Sandbox 的退出、凭证和产物保留需要应用方负责。

环境类型在创建会话时声明。下面是官方文档中自托管接入所用字段的最小片段，连接、重连和关闭 Executor 属于应用生命周期。

~~~json
{
  "environment": {"type": "self_hosted"}
}
~~~

OpenAI 的托管执行环境图 [[6]](#ref-6) 展示应用经 Agents API 提交工作、接收事件，Harness 与 Sandbox 交换工具请求和结果。

### 工具调度与动作空间

结构化 Action 说明工具及参数，Observation 记录调用结果及其出处。以下教学事件中的 page 指物理页序号。若印刷页码不同，可在证据索引里另外保存。

~~~json
{
  "task_id": "compare-three-reports",
  "action": {"id": "read-r2-p14", "tool": "pdf.read_page", "args": {"document": "r2@v2", "page": 14}},
  "observation": {"status": "failed", "code": "PAGE_MISSING", "available_pages": 12},
  "state_delta": {"pending_fields": ["r2.active_parameters"], "next": "locate_verified_copy"}
}
~~~

:::::: {.callout-note collapse="true"}
## 扩展阅读 · 工具调度映射

调度器先检查 schema 和工具可用性，再检查资源权限、超时及预算。查找三份报告可以并发。读表注依赖对应版本已写入工作区，交付又依赖字段核验结果齐全。长工具输出先写文件，Observation 带路径、大小和少量下一步确实用得上的证据。

Manus 的 Mask, Don't Remove [[7]](#ref-7) 用状态依赖的解码约束选择当前可用工具，稳定提示前部的工具定义。若每次轮询都从请求前部移除一批工具，序列化前缀会变化，已有工具记录也可能失去解释所需的定义。工具掩码约束模型可以生成的动作。真正能够执行什么由 Harness 的策略门和工具权限决定。

@fig-harness-manus-mask（来源 [[7]](#ref-7)） 左侧在相邻请求中移除 Tool A 并加入 Tool C，前缀从工具定义开始变化。右侧保留 A、B、C 的定义，淡色表示该步通过掩码限制调用，历史记录仍能引用这些工具。

![Manus 的 Mask, Don't Remove [[7]](#ref-7) 原图。](images/manus-tool-mask.png){#fig-harness-manus-mask}

令 $u$ 为工具名称在当前步骤已经生成的 token 前缀，$\mathcal V(S_t,u)$ 为当前状态允许的下一 token，$z_v$ 为原始 logit。约束解码可以写成

$$
\tilde z_v =
\begin{cases}
z_v,&v\in \mathcal V(S_t,u),\\
-\infty,&v\notin \mathcal V(S_t,u),
\end{cases}
\qquad
p(v\mid S_t,u) = \operatorname{Softmax}(\tilde z)_v.
$$

多个合法工具名可以共享若干 token。将各个允许名称的 token 序列组成前缀树，模型每生成一个 token 就更新前缀，并只开放当前节点可走的边。到达一个完整工具名才开放相应的结构分隔符。图中可见的工具定义仍能作为上下文的稳定前缀，并保留对过去事件的解释。工具实际执行前，策略门独立校验已生成的结构化调用，掩码本身没有授权效力。

::::::

## 长任务状态与持续执行

持续任务还要管理触发器、待审批动作、跨环境引用和执行回执。这些状态需要在下一次模型调用之前就能被找到。

### 任务生命周期与持久状态

给 Meta Muse 一个教学委托：“接下来四周协调项目例会，遇到冲突找替代时段，邀请发送前由我确认。”首次委托约定参与人、时区、可用时间窗口及访问权限。每周触发后读取日历，生成候选时段，再将待批准动作和参与人版本记录下来。Muse 的产品说明 [[8]](#ref-8) 介绍了关闭应用后的后台任务和按需审批。实际 VM 调度和缓存驻留由产品决定。

Meta 的产品发布演示 [[9]](#ref-9) 中，@fig-harness-muse-product 展示了购物清单的进度状态和代用户打开报名网站的执行状态。前者向用户回报工作进度，后者把实际操作环境对用户开放。会议协调的具体审批流程在后面的信任边界一节展开。

@fig-harness-muse-product-b 展示一种可休眠环境的教学调度。模型推理和工具执行是间歇性的。Checkpoint 至 Resume 期间，任务状态和已写入的工作区持续保存，环境和 KV Cache 可以释放。恢复时重新检查日历。若原时段被占用，批准应与原动作一起作废，替代邀请重新确认。OpenClaw 的公开 Agent Loop [[10]](#ref-10) 也可用于观察 Gateway 会话路由、逐次模型调用及流式事件之间的分工。常驻入口接收事件，推理按运行发生。

::: {#fig-harness-muse-product layout-ncol=1}
![Meta 官方产品演示 [[9]](#ref-9) 的任务进度与浏览器操作。分别取自约 00:24 和 00:42。](images/harness-muse-product.png){#fig-harness-muse-product-a}

![长周期任务中执行、等待、工作区、任务状态与 KV Cache 的资源生命周期。](images/harness-lifecycle.png){#fig-harness-muse-product-b}

Muse 任务交互和持续任务的教学时序。资源生命周期为系统设计示意。
:::

持续任务的入口可以是调度器到点、外部系统投递事件，或客户端回送审批。周期任务先持久化规则、时区、下一次触发、授权范围及本次运行标识。外部事件携带资源版本和关联 ID，能定位具体任务和待回复动作。人工批准到达后，Harness 重新装配必要上下文和权限状态；以会议为例，审批针对既定参与者与时段，日历变化可使旧批准失效。产品展示可以验证后台任务和审批界面的交互，四周规则及恢复记录仍是本节为解释机制而设定的流程。

| 时间对象 | 哪些阶段活跃 | 等待时保留什么 |
| --- | --- | --- |
| Model Inference | 模型调用发生时 | 可释放推理计算和 KV Cache |
| Execution Environment | 执行工具和操作产物时 | 可休眠或释放，恢复依赖重建条件 |
| Agent Task | 从触发到终止，也包括等待 | 任务 ID、状态、权限和待处理事件 |
| Persistent Data | 跨模型轮次、进程和会话 | 规则、事件、回执、工作区和产物 |

OpenClaw Gateway 是常驻入口，协调渠道、会话和客户端事件。具体运行由会话路由与队列推进，模型请求只在任务继续时发起。同一会话内串行的队列可避免两个运行同时写入一条事件轨迹；来自不同会话的消息仍可由各自运行处理。网关存活、会话活动与推理占用是独立的运维指标。

OpenClaw 官方 Gateway 时序 @fig-harness-openclaw（来源 [[11]](#ref-11)） 先展示连接与持续事件，再展示单次 Agent 运行。调用方收到 accepted 和 runId 后，可以按该标识关联流式事件及最终结果。连接保持期间的 tick 或 presence 并不意味着正在调用模型。

![OpenClaw 官方 Gateway 架构文档 [[11]](#ref-11) 的连接与 Agent 运行时序。](images/harness-openclaw-gateway.png){#fig-harness-openclaw}

### 跨上下文执行与恢复

Anthropic 的长任务 Harness [[12]](#ref-12) 让初始化阶段建立功能清单、启动脚本和进度文件。后续窗口读取交接状态、运行最小验证，再推进一项任务。报告核对的交接记录应包含已经查证的单元格、未披露和待核验项、文档版本、页码、工具调用位置及最近一次验收。“还剩第二份报告”会丢掉已证实的字段和导致缺页的文档版本。

@fig-harness-handoff（来源 [[12]](#ref-12)） 对照上下文压缩与重置。压缩把历史合入摘要，并在保留目标和最近消息的条件下继续。重置先保存 Task State、Artifact Store、Event Log 和 Verification，收到提交确认后才结束旧窗口。新窗口用 $B(G,S_{\rm checkpoint},W,E)$ 重建输入，$E$ 表示需要回放的事件。保存还没得到确认时就重启，可能回到比已执行动作更早的任务位置。

![上下文压缩与结构化交接。重置路径依次经过保存、确认、重置及恢复。](images/harness-handoff.png){#fig-harness-handoff}

| Anthropic 工程对象 | 跨窗口的作用 |
| --- | --- |
| init.sh | 建立依赖并启动应用，供后续窗口重建开发环境 |
| claude-progress.txt | 写明已完成步骤、最近失败与下一次切入点 |
| Feature List | 用可单独验收的功能与步骤保存剩余工作 |
| Git History | 持久化代码变更，允许检查或回退具体版本 |
| Test Results | 用最近一次真实测试验证已验收产物，恢复时可重新运行 |

Anthropic 的 Feature List 示例使用 JSON 将用户操作及通过状态放在同一条记录中。以下保留官方新建会话示例的部分步骤。只有真实跑过检查才更新 passes。

~~~json
{
  "category": "functional",
  "description": "New chat button creates a fresh conversation",
  "steps": ["Click the 'New Chat' button", "Verify a new conversation is created"],
  "passes": false
}
~~~

报告核对任务的检查点应能直接定位任务、未完成项和验收状态：

~~~json
{
  "task_id": "report_comparison",
  "checkpoint": 7,
  "completed": ["extract_report_a", "extract_report_b"],
  "pending": ["verify_report_b_footnotes", "extract_report_c"],
  "artifacts": ["workspace/report_a.pdf", "evidence/report_b.json"],
  "verification": {"passed": 18, "failed": 2}
}
~~~

| 恢复机制 | 恢复所用输入 | 适用边界 |
| --- | --- | --- |
| History Replay | 原始会话消息和工具事件 | 容易复查，长历史的装配和计算开销随规模增长 |
| Context Compaction | 摘要和最近消息 | 保持同一任务推进，摘要需要保留精确证据引用 |
| Structured Handoff | 功能清单、检查点、产物索引和测试结果 | 新上下文从已提交的结构化状态开始 |
| Environment Snapshot | 特定时点的文件、卷或运行状态 | 恢复实际环境，该范围取决于快照层次 |
| Event-based Recovery | 已提交快照后的事件序列 | 按序重建并处理未决动作，外部副作用仍须核对回执 |

先将报告及工作产物以不可变版本写入工作区，再提交引用这些版本的检查点。恢复时若引用丢失，回到补证流程。会议协调中，状态至少需要保存周期规则、下次触发时间、时区、日历版本、待批准动作和已知回执。旧窗口的缓存可以丢弃，已批准动作和回执需要独立可查。

### 事件驱动与可靠执行

Google ADK 的 Event Loop [[13]](#ref-13) 允许 Agent 或工具逐个 yield 事件。Runner 处理事件及状态增量，把适合的事件传给调用方，再继续推进。@fig-harness-event-loop 中的 SessionService 处理当前事件后，Agent 才产出下一段。实际持久性与事务保证取决于后端。业务代码应明确“事件已生成”“状态已提交”和“外部动作已产生效果”三个时刻。

官方架构中的 Ask 与 Yield 在 @fig-harness-event-loop-b（依据 [[13]](#ref-13)） 展开为具体调用顺序。SessionService 处理当次事件的状态增量后，Runner 才流出事件并推进下一阶段。

::: {#fig-harness-event-loop layout-ncol=1}
![Google ADK [[13]](#ref-13) 官方图。Runner 在 Services 与 Execution Logic 之间处理事件，并将相关事件以流式方式返回调用方。](images/adk-event-loop.png){#fig-harness-event-loop-a width="75%"}

![教学时序。SessionService 处理当前状态增量后，Agent 才继续执行。](images/harness-event-loop.png){#fig-harness-event-loop-b}

ADK Runner 的官方架构与事件提交时序。
:::

在 ADK 中，Runner 管理单次调用以及事件推进；InvocationContext 将会话、调用 ID 和所需的服务传给 Agent。SessionService 保存历史并应用状态增量，ArtifactService 管理可版本化的文件产物，Callback 可在模型或工具运行的边界读取、校验或修改对应输入与观测。Runner 的职责是先处理事件及其增量，再决定向客户端流出什么，避免 Agent 在前一事件尚未被处理时假设下一状态已生效。

@fig-harness-task-state 展示任务级的状态转移，下方的绿色路径汇合工具、审批和事件的恢复入口，右侧另标出可修复的验收失败。工具返回或超时之后，运行层要区分可重试错误和结果未知。人工批准返回后重新校验动作，挂起则等待事件实际到达。验收失败且可修复时继续运行；任一非终态都可接收取消或不可恢复异常。以 $q_t$ 表示流程状态、$e_t$ 表示引起转移的事件，$q_{t+1}=\delta(q_t,e_t)$，同时记录事件及已知动作回执。

![任务状态机。工具结果、审批复核、事件触发和可修复的验收失败分别回到 Running。](images/harness-task-state.png){#fig-harness-task-state}

任务由 Ready 进入 Running，完成候选产物后由 Verifying 转入 Completed。工具未返回时进入 WaitingTool，审批待处理时为 WaitingHuman，主动暂停进入 Suspended。失败和取消也要留下终态与未完成项。恢复按最后提交的事件推进，重复通知按任务与事件 ID 去重。会议邀请请求超时后，将执行状态标为 unknown。外部服务支持幂等键时，重试使用原动作 ID。否则先查远端状态，仍无法确认时等待人工处理。Checkpoint 可以恢复 Harness 自己的状态，外部服务的幂等性与可查询性决定能否安全重放。

**检查点间隔。** 设任务有 $N$ 个等成本步骤，单步独立中断概率为 $p$，单次保存成本为 $c$，每 $k$ 步提交一次。失败步骤也消耗一个成本单位，失败后从区段开头执行。令 $q=1-p$，$E_i$ 表示已连续成功 $i$ 步后走完区段的期望成本。每步无论成功与否都要支付 1，故有

$$
E_k=0,\qquad E_i=1+qE_{i+1}+pE_0.
$$

连续代入得到 $E_0=(1+pE_0)\sum_{j=0}^{k-1}q^j$。解出完成区段的期望成本，再加上所有保存点的开销：

$$
e(k)=\frac{1-q^k}{p q^k},\qquad
\mathbb E[T(k)]=m[e(k)+c]+\mathbf 1_{r>0}[e(r)+c],\qquad N=mk+r.
$$

上式将最终交付状态也持久化，因此最后一个区段完成后仍计一次保存。只计用于中间故障恢复的 Checkpoint 时，

$$
\mathbb E[T_{\mathrm{intermediate}}(k)]=\mathbb E[T(k)]-c.
$$

固定 $c$ 时，扣除同一个常数只改变总成本，最优间隔不变。无中断时 $e(k)$ 的极限为 $k$。在 60 步、$p=5\%$、$c=0.5$ 的候选网格上，每四步保存最优，期望成本约为 75.8。每步保存约 93.2，十步保存约 83.4。用固定种子各注入 30,000 次故障，三组均值分别约为 93.15、75.81、83.41。保存失败、环境重建、重复外部写入及故障相关性需单独建模。

**实验 3.3-1　检查点间隔与恢复成本**　`解析仿真与故障注入`。默认扫描 60 步任务、5% 中断和 0.5 步保存成本。在曲线视图比较解析值与故障注入均值，在热图视图查看最优间隔如何移动。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#checkpoint" title="检查点间隔与恢复成本" width="100%" height="510" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

从每步保存改为每四步保存，减少保存成本的收益超过了中断重算损失。十步才保存时，区段尾部中断造成的重做开始占主导。这里只模拟等成本步骤与独立中断，下一实验另外注入提交与回执之间的故障。

**实验 3.3-2　持久执行与重复提交**　`故障注入与规则执行`。三份报告依次核验证据并写入一个模拟外部账本。中断发生在操作执行后、检查点提交前。切换恢复机制，查看重复步骤、外部重复提交和恢复后的验证结果。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#recovery" title="持久执行与重复提交" width="100%" height="515" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

在第 4 步注入故障，先找中断前最后一笔外部写入：Orion 已进入账本，本地检查点却只记到 Zenith。再对照重启后第一个涉及 Orion 的动作：只从检查点恢复会再次提交，带稳定操作 ID 的恢复则先查账本回执，已有回执便续接下一步。实验假定外部账本可按 ID 查询。无法确认真实外部动作是否生效时，应该保留待确认状态。

:::::: {.callout-note collapse="true"}
## 检查点和故障注入资源

[独立打开检查点仿真](../01-AgentWorkload/labs/chapter-labs.html#checkpoint) · [Node 复算](labs/harness-check.cjs) · [解析和注入实现](labs/harness-lab.js)

::::::

## 任务验收与受控执行

在报告核对任务里，成功写出文件只证明写操作完成。交付需要进一步确认表格里的版本、数值、单位和来源能否相互对应。在会议协调里，找到可用时间也只形成候选方案，发送邀请要走独立的权限判断和审批路径。

### 可执行约束与环境反馈

OpenAI 的 Codex Harness Engineering 实践 [[14]](#ref-14) 把供 Agent 使用的知识放进版本化仓库，使用较短的入口文档指向结构化设计资料；架构边界由 lint、测试和持续集成检查约束。代码分层可以规定依赖只能沿允许方向发生，检查器发现跨层引用后输出具体文件、规则和修复线索。如此一来，模型能根据可执行反馈纠正产物，约束也能应用到后续任务。

这一案例从空仓库开始，OpenAI 披露约五个月形成百万行量级代码，并合入约 1,500 个 PR。数字反映该团队和该项目的开发过程。可评审的依赖关系、可重跑的测试和能让 Agent 查证的环境，是这种工作方式能够持续的条件。

@fig-harness-codex-layers（来源 [[14]](#ref-14)） 展示 OpenAI 实际采用的架构约束。沿 Types、Config、Repo 和 Service 等业务层看允许的依赖方向。认证、连接、遥测等横切能力通过 Providers 进入，避免每个模块自行跨层接入，同一模式也便于用静态规则检查。

![OpenAI Codex Harness Engineering [[14]](#ref-14) 的领域分层与横切边界。OpenAI 官方原图。](images/codex-layered.png){#fig-harness-codex-layers width="75%"}

OpenAI 将 AGENTS.md 作为入口，把具体规范和项目状态放在版本化目录中。官方仓库树的主要路径如下。

~~~text
AGENTS.md
ARCHITECTURE.md
docs/
├── design-docs/
│   ├── index.md
│   └── core-beliefs.md
├── exec-plans/
│   ├── active/
│   ├── completed/
│   └── tech-debt-tracker.md
├── generated/
│   └── db-schema.md
├── product-specs/
└── references/
~~~

@fig-harness-codex-knowledge（来源 [[14]](#ref-14)） 说明为何仓库需要保存决策和运行知识。只留在群聊、会议或个人经验中的约束很难在新会话中查得；进入版本化资料后，Agent 可以按任务需要回到对应文件。

![Codex [[14]](#ref-14) 可见知识的边界。OpenAI 官方原图。](images/codex-repository.png){#fig-harness-codex-knowledge}

入口文档告诉模型按需去哪读，执行计划保存进行中和已完成的工作，生成的 schema 记录可查询的数据形状。依赖检查比较代码导入与允许边集：

$$
D_{\rm actual}\subseteq D_{\rm allowed}.
$$

Prompt 解释约束意图，Schema 检查数据或调用形状，Linter 扫描代码导入和依赖方向，结构测试覆盖执行时才能观察到的组合约束，环境测试运行真实应用检验行为。OpenAI 的案例还让 Agent 启动每个工作副本的应用，用浏览器读取 DOM 和截图，再用日志、指标和 Trace 缩小排查范围。只有当 Workspace 能加载这些信号时，修复才能对应到具体执行结果。

要验证一次界面修改，Agent 需要操作真实应用并检查用户可见的结果。Codex [[14]](#ref-14) 用 Chrome DevTools MCP 操作浏览器、读取 DOM 和对比页面变化，也用 Vector 收集应用的日志、指标和 Trace。界面异常时，可以将操作发生的时间与服务端记录对应，定位失败既发生在哪一步，也涉及哪个组件。@fig-harness-codex-legibility 将这两条观测路径放在一起。

::: {#fig-harness-codex-legibility layout-ncol=1}
![从 Chrome DevTools [[14]](#ref-14) 观察真实应用](images/codex-devtools.png){#fig-harness-codex-legibility-a}

![本地开发环境的日志、指标和 Trace [[14]](#ref-14)](images/codex-observability.png){#fig-harness-codex-legibility-b}

Codex 的浏览器观测与服务端可观测性。OpenAI 官方原图。
:::

### 绘图案例：从失败观测到交付 {#绘图案例从失败观测到交付}

接着 [3.1 的三条执行路径](../01-AgentWorkload/section.html#同一个画图任务的三种执行路径)，这里用 `@drawio` 走一遍结构化接口。任务是交付一张可编辑图，表现模型提出动作、Harness 分派、应用执行以及失败后的下一轮决策。提交节点和边的结构描述后，工具返回可编辑图。为检验验收能否发现语义错误，首稿故意将失败回边接回应用本身。这个首稿仍可打开并导出，因此工具返回成功只说明图可生成。

沿 @fig-harness-drawio-review 的虚线核对返回点。读取源图后，检查发现 `feedback` 边从 `obs` 接到了 `editor`，预期目标是 `next`。修订只修改这条边的终点及入线方向。重新打开修订版源图导出预览，再核对节点、边以及画面上箭头的指向。其余节点和连线保持一致。最终交付包括[可编辑源图](images/drawio-feedback-after.drawio)和 [PNG 预览](images/drawio-feedback-after.png)。读者也可以打开[注入错误的首稿](images/drawio-feedback-before.drawio)查看区别。

::: {#fig-harness-drawio-review layout-ncol=2}

![首稿。失败观测回到了应用。](images/drawio-feedback-before.png){#fig-harness-drawio-before}

![修订。失败观测进入模型的下一轮决策。](images/drawio-feedback-after.png){#fig-harness-drawio-after}

同一张图的故障注入与修订。沿虚线检查失败分支的目的地。

:::

### 从产物验收回到任务状态

同一思路适用于报告核对。文件读取接口返回版本、页码及原文，检查器返回具体冲突字段，Harness 只把需要修复的证据放回上下文。@fig-harness-observability 显示从应用、浏览器、文件系统或生成模型获得观测，经适配器编码后交给模型，再通过策略与分派执行修复的闭环。观察信息应允许回到同一文件、页面或产物版本；如果日志只有“失败”，模型通常只能重跑整段任务。

![环境观测、信息转换、上下文装配、模型决策与授权执行。](images/harness-observability.png){#fig-harness-observability}

下面是一条可以直接交给修复阶段的验收记录。行列给出修复对象，原页及文档版本让模型重新读取表注，检查项要求修复后重新验收。

~~~json
{
  "check": "parameter_scope_matches_footnote",
  "location": {"file": "comparison.csv", "row": 4, "field": "active_parameters"},
  "actual": {"value": 42, "unit": "B", "scope": "routed_and_shared"},
  "expected": {"value": 40, "unit": "B", "scope": "routed_only"},
  "source": {"document": "report-b@v2", "page": 14, "footnote": "2"},
  "repair": "Reread the footnote, update only the affected field, then rerun the scope check"
}
~~~

### 任务验收与质量保证

@fig-harness-verification 的 Generator 产生候选产物 $x_k$，独立验收器根据任务标准检查实际环境：

$$
x_k=F(G,C_k),\qquad v_k=\operatorname{Verify}(x_k,G,V,\mathcal X),\qquad C_{k+1}=B(C_k,v_k),
$$

其中，$\mathcal X$ 包含证据和可用于复验的执行环境。字段齐全、单位转换和路径可达性适合确定性检查。对照表能否正确解释脚注，需要用原始证据复核。控制器根据缺陷能否修复及剩余预算决定交付、重试或返回部分结果，避免每项新增确认都触发整份报告重写。

![生成、独立验收及失败修复。验收标准源自任务定义，验收器检查真实产物。](images/harness-verification.png){#fig-harness-verification}

Anthropic 的长任务应用开发实验 [[15]](#ref-15) 在生成器之外加入独立评价器，让评价器实际运行并操作应用，反馈实现与规范的差距。报告核对也可用类似的隔离评审：屏蔽生成者的自评，只给评价器报告原页、评分规则和候选表。评价器本身仍需要校准。可用有意改变单位、删掉脚注或替换页码的对照产物检验误判，并记录新增的模型调用、工具等待与修复成本。产品展示或少量案例只能说明其条件下的表现。

@fig-harness-app-eval（来源 [[15]](#ref-15)） 对照同一案例中两种 Harness 生成的应用。(a) 为单独运行，(b) 为完整 Harness。报告用可交互的编辑器与游戏运行结果解释质量差异，同时指出仍有碰撞和关卡设计等缺陷。

![Anthropic 应用开发案例 [[15]](#ref-15) 的 Solo Agent 与 Full Harness。上方是单独运行，下方是完整 Harness。](images/harness-app-eval.png){#fig-harness-app-eval}

| Claude Opus 4.5，游戏编辑器任务 | 用时 | token 成本 | 实际产物 |
| --- | ---: | ---: | --- |
| Solo Agent | 20 分钟 | 9 美元 | 有编辑器外观，核心游玩功能仍有运行问题 |
| Full Harness | 6 小时 | 200 美元 | 可以运行并实现更多功能，仍有碰撞和关卡问题 |

完整 Harness 的墙钟时间是这次单独运行的 18 倍，token 成本约为 22.2 倍。该对照说明评审和修复会显著增加资源开销，结论限于这次公开应用实例。Planner 把短需求展开成可验收的产品范围。Generator 按阶段实现功能、提交代码、先自行验证，再移交给 Evaluator。两者事先协商 Sprint Contract，把功能目标翻译成输入、操作和通过条件。

Evaluator 通过 Playwright 操作真实 UI，并结合 API 和数据库状态验证。比如检查矩形填充时实际按下、拖动并释放鼠标，验证覆盖区域，而非只看控件是否存在。生成者容易按自己对需求的解释来检查，独立评审能降低同一盲点的影响。评价标准仍需用已知缺陷和通过样例校准，避免误拦可用产物或让缺陷进入交付。每一次测试、重跑和额外模型调用都应记在成本里。

Anthropic 的 Agent Evals [[16]](#ref-16) 区分至少命中一次和重复运行都通过。单次成功概率为 $p$，各次独立且同分布时，

$$
\operatorname{pass@}k=1-(1-p)^k,\qquad
\operatorname{pass}^{k}=p^k.
$$

| 重复次数 | 至少一次成功，$p=0.8$ | 每次都成功，$p=0.8$ |
| ---: | ---: | ---: |
| 1 | 80.00% | 80.00% |
| 2 | 96.00% | 64.00% |
| 3 | 99.20% | 51.20% |
| 5 | 99.97% | 32.77% |
| 10 | 99.99999% | 10.74% |

@fig-harness-pass-k（来源 [[16]](#ref-16)） 的两条曲线展示同一单次通过率下，重复次数增加时两个指标的相反走势。图中的独立教学参数由 Anthropic 设定，上表用 80% 复算同一关系。

![至少一次通过与每次都通过。Anthropic Agent Evals [[16]](#ref-16) 官方原图。](images/pass-k.png){#fig-harness-pass-k}

多采样后人工挑一个可用结果，可用前者估计；每周自动交付能否持续成功，更关心后者。共享故障会破坏独立性。例如所有运行都读取相同的缺页副本，重复尝试很难消除这类失败，必须改变证据获取策略。

### 权限控制与安全边界

Meta 的 Muse 安全架构 [[17]](#ref-17) 将 Hatch Harness、工具和工作区放在专用 Secure VM 内的 Runtime Cell。该 Cell 使用 systemd-nspawn 将执行进程与 VM 上的其他服务隔离。Inference Proxy 连接推理侧。Sentinel 及凭证服务与 Agent 运行域分开，外部连接由可信路径处理。连接器按服务支持的能力分别授权读与写，并在必要时依据用户策略发起独立确认。

@fig-harness-muse-components（[[17]](#ref-17)）把产品的两层执行边界展开。Runtime Cell 内处理任务数据，VM 内单独运行推理代理、风险检查、Sentinel、凭证服务和连接器。官方资料还说明，持久应用状态由独立于 Runtime Cell 与凭证存储的数据库保存。用户批准沿独立客户端通道返回 Sentinel，只有经过授权的请求才在连接器边界使用真实凭证。

![Muse 的推理代理与外部操作路径 [[17]](#ref-17)。沿 Sentinel 和受限连接器追踪授权及回执。](images/harness-muse-components.png){#fig-harness-muse-components}

在 @fig-harness-trust 中，外部数据和工具结果进入非可信执行域。模型提交动作 $a_t$，策略门用用户策略 $P_u$ 和状态 $S_t$ 计算 $d_t=\mathcal G(a_t,S_t,P_u)$。允许、拒绝和等待人工批准三种结果决定动作能否流向可信连接器。用户审批应绑定参与人、时段、目标日历和动作版本。批准后执行前还需重查当前状态。真实凭证由可信连接器使用，发送结果以外部回执写入审计日志。

![外部动作的信任边界。人工审批是条件分支，执行前需复核，回执沿可信路径写入日志。](images/harness-trust.png){#fig-harness-trust}

Claude Code Auto Mode [[18]](#ref-18) 的动作检查采用两阶段分类。快速阶段筛查风险，后续阶段复核第一阶段标记的动作。Anthropic 报告完整流程减少了正常动作误拦截，同时增加了部分风险样本的漏检。该文的正常流量集有 10,000 条，误拦截率从 8.5% 降到 0.4%。52 条真实越权倾向动作的漏检率从 6.6% 升到 17%，1,000 条合成数据泄露样本从 1.8% 升到 5.7%。操作系统级隔离 [[19]](#ref-19) 则限制真实可写目录和网络访问，提供独立于分类器的约束。

@fig-harness-auto-mode（来源 [[18]](#ref-18)） 中，Stage 2 只处理 Stage 1 标记出的候选，图下方还区分了拒绝和执行两条路径。

隔离环境先划定动作能够触及的资源。@fig-harness-auto-mode-b（依据 [[18]](#ref-18)） 再展开 Transcript Classifier，Stage 1 先筛选候选，只有被标记的动作进入 Stage 2。

::: {#fig-harness-auto-mode layout-ncol=1}
![系统安全架构与隔离边界 [[19]](#ref-19)](images/claude-containment.png){#fig-harness-auto-mode-a}

![两阶段动作分类流程 [[18]](#ref-18)](images/claude-auto-mode.png){#fig-harness-auto-mode-b}

Claude Code 的系统安全边界与两阶段动作检查。
:::

@tbl-harness-auto-mode 比较 Anthropic 在同一测试集上测得的两组结果。第二阶段只复核第一阶段标记的动作。加入复核后，正常动作的误拦截率下降，越权动作的漏拦截率上升。真实越权样本只有 52 条。

| 测试集 | 指标 | 仅第一阶段 | 完整两阶段 |
| --- | --- | ---: | ---: |
| 真实内部流量（10,000 条） | 误拦截率 | 8.5% | 0.4% |
| 真实越权动作（52 条） | 漏拦截率 | 6.6% | 17% |
| 合成数据外泄动作（1,000 条） | 漏拦截率 | 1.8% | 5.7% |

: Claude Code Auto Mode 在三套测试集上的分类结果 [[18]](#ref-18)。 {#tbl-harness-auto-mode}

Gemini CLI 的 Policy Engine [[20]](#ref-20) 演示确定性规则怎样返回允许、拒绝或请求确认。例如以下规则为匹配前缀的命令提出用户确认，高优先级规则仍按实际配置裁决。

~~~toml
[[rule]]
toolName = "run_shell_command"
commandPrefix = "git"
decision = "ask_user"
priority = 100
~~~

Google Agent Identity [[21]](#ref-21) 用独立身份承载运行中 Agent 的授权。Agent Gateway [[22]](#ref-22) 在访问治理范围内应用身份和策略。@fig-harness-gateway 的主数据路径从 Harness 经 Gateway 到达 MCP、服务 API 或云资源。Registry、IAM 和安全策略提供发现及授权信息。该图表达逻辑关系，具体资源由文档规定的接入方式决定。

![Agent Gateway [[22]](#ref-22) 的主数据流和控制流。实线为请求和响应，虚线为资源发现、身份与策略。](images/harness-gateway.png){#fig-harness-gateway width="75%"}

| 执行设计 | 生成约束与风险判断 | 环境与授权 |
| --- | --- | --- |
| Manus | 解码掩码约束工具选择 | Sandbox 隔离任务执行，工作区承载文档和产物 |
| Gemini CLI | 规则按工具、参数及优先级确定性匹配 | 可以对指定动作要求确认 |
| Claude Code | Auto Mode 对动作分阶段分类 | 本地 OS Sandbox 约束文件和网络，高风险动作按策略处理 |
| Muse | Sentinel 评估连接器与外发操作 | Runtime Cell 和可信服务隔离，必要时独立审批，凭证在可信边界处理 |
| Codex | App Server 将需许可的动作发给客户端 | 沙箱限制可执行边界，按会话策略处理审批 |

Anthropic 的隔离工程说明还区分 Claude.ai 的云端临时计算环境、Claude Code 的本地 OS Sandbox，以及 Cowork 的隔离执行环境。三者的文件、网络和凭证边界随部署变化，不能从一张分类器图推出环境权限。

## Harness 工程优化

任务跑通之后，优化要回到同一份交付要求。报告全文可以外置，但额外搜索和回读会增加调用。多一个评价器可以发现遗漏，但也会占用模型预算。下面沿上下文工作集、模型适配和异构执行三个方向分析成本。

### 上下文与执行效率

Manus [[7]](#ref-7) 把文件系统用作外部上下文。完整报告留在工作区，活跃上下文携带目标、任务状态、引用、当前证据和工具定义。@fig-harness-working-set 的 Context Builder 从计算所需的工作集出发，按需读取工作区或授权后的外部来源。对照表复核时，文件索引只有在指向正确版本并且原页可读时才能替代全文。对动态网页，可保存取用记录及可校验的证据副本。

::: {#fig-harness-working-set layout-ncol=1}
![文件外置与当前知识工作集。Context Builder 按当前进度组装引用和证据。](images/harness-working-set.png){#fig-harness-working-set-a width="75%"}

![Use the File System as Context [[7]](#ref-7)](images/manus-context-file.png){#fig-harness-working-set-b}

当前知识工作集与 Manus 的文件系统外置。
:::

Manus 的工程实践可以沿一次调用的输入、执行和失败反馈来理解。

| Context Engineering 实践 | 对系统的影响 |
| --- | --- |
| Design Around the KV-Cache | 稳定追加历史，避免修改早期序列化输入造成大段缓存失配 |
| Mask, Don't Remove | 保存工具定义，依据执行状态约束当前可生成的动作 |
| Use the File System as Context | 保存原始文档和大输出，只在需要时读取相关证据 |
| Manipulate Attention Through Recitation | 将关键目标和未完成的待办重新放到当前可见位置 |
| Keep the Wrong Stuff In | 保留必要失败观测，让后续决策避开已验证的错误路径 |

@fig-harness-working-set-b（来源 [[7]](#ref-7)）展示 Manus 在哪里保存大段 Observation。具体到三份报告，@fig-harness-input-structure 左边逐轮累积完整报告，右边逐轮累积文件引用，并根据待核字段回读工作区的证据。例如第三轮取报告 3 时，前两份报告只保留引用。

![三次提取调用的输入布局。色块表示内容及顺序，长度不对应 token 数或缓存命中量。规划与最终复核由相邻算例计入。](images/harness-input-structure.png){#fig-harness-input-structure}

对照下方算例，输入节省取决于读回的证据量，实际 Prefill 还受可复用前缀影响。最终复核需要三条已核证据，工作区仍保留原件供查证。

Prefix Cache 影响的是输入中的重复计算量。@fig-harness-manus-context-detail（来源 [[7]](#ref-7)） 对照删改早期历史和末尾追加。蓝色区为仍可复用的连续前缀，红色区从不匹配位置开始需要重新计算。

![Design Around the KV-Cache [[7]](#ref-7)](images/manus-prefix-cache.png){#fig-harness-manus-context-detail}

全文回填逐次累积三份报告。文件外置组在工作区保留原文，每轮只装入该字段需要的证据。

固定五次模型调用。每次有 1,000 token 的指令与目标，每份完整报告 4,000 token，一个文件索引 50 token，一份用于当前决策的证据 250 token。提取阶段只保留当前一份证据，最终复核放入三份证据。

| 调用 | 全文回填（token） | 文件外置（token） |
| --- | ---: | ---: |
| 规划 | 1,000 | 1,000 |
| 报告 1 | 5,000 | 1,300 |
| 报告 2 | 9,000 | 1,350 |
| 报告 3 | 13,000 | 1,400 |
| 复核 | 13,000 | 1,900 |
| **累计** | **41,000** | **6,950** |

第三份报告调用中，全文回填为 $1,000+3\times4,000$。外置为 $1,000+3\times50+250$。轨迹减少 83.05% 的累计逻辑输入。真实运行若需要再调用模型决定哪些页要回读，应把新增调用及回读计入。

两组在首次带入原文后，累计输入开始分离。最终复核行已经在两种策略中各计一次，取证或选页引入的附加模型请求须额外记账。

令 $L_t$ 为调用逻辑输入长度，$L_{c,t}$ 为缓存命中量，$L_{n,t}=L_t-L_{c,t}$ 为须新计算的长度。首轮冷启动且只考虑相邻输入、忽略此前输出 token 复用时，共享前缀容量上界为 $\min(L_{t-1},L_t)$。实际需要逐 token 一致且满足缓存粒度、路由和驻留约束，外置组的证据位置变化也可能缩短可复用前缀。于是

$$
L_{\rm new}=\sum_t(L_t-L_{c,t}),\qquad
L_{c,\max}^{\rm full}=28{,}000,\qquad
L_{c,\max}^{\rm file}=5{,}050.
$$

全文回填达到该上界时至少计算 13,000 token。外置组即便完全未命中也只需 6,950 token。若额外回读均冷算，且全文回填达到上界、外置起始无命中，差距在新增 6,050 token 时消失；外置利用一半上界时，交点移到新增 8,575 token。仿真让前缀利用比例作用于上界。默认全文 100%、外置 50%，实际累计命中率分别为 68.3% 与 36.3%，新计算量为 13,000 与 4,425 token。

模型侧的 Prefill 和状态容量统一在 [3.2 参考模型计算](../02-ContextEngineering/section.qmd#参考模型计算分析) 推导。这里比较发送给模型的数据量，以及回读后是否仍能获得原始证据。

**扩展实验 · 解析仿真**　[文件外置与按需回读](../01-AgentWorkload/labs/chapter-labs.html#external)可以分别调节全文回填和文件外置的前缀利用比例。默认复现上文的 13,000 和 4,425 token，再增加回读量即可观察盈亏平衡。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#external" title="文件外置与按需回读" width="100%" height="470" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

状态恢复是另一笔开销。若单向有效带宽为 $\beta$，$B$ 字节状态的载荷耗时为 $B/\beta$。32 Ki token 单序列、24 GB/s 时，Dense 约 98.1 ms、DSA 约 79.7 ms，排队、装载与后续执行另计。是否值得迁移取决于省下的本地 Prefill，见 [3.4 状态传递](../04-MultiAgent/section.qmd#潜空间通信与模型状态传递)。

:::::: {.callout-note collapse="true"}
## 冷状态恢复资源

[冷状态恢复扩展工作台](labs/harness-lab.html?view=cache)

::::::

### Model–Harness 适配

同一模型接入不同 Harness，交付质量 $Q(M,H)$ 会因工具、环境和验收方式变化。固定任务族与最终评分器后，可在质量约束下选择成本较低的实现：

$$
H^\star(M)=\arg\min_H C(M,H)
\quad\text{s.t.}\quad Q(M,H)\ge Q_{\min}.
$$

OpenAI 的基准报告 [[23]](#ref-23) 以 GPT-5.6 Sol 对照了 ARC-AGI-3 官方 Harness 和同时启用 retained reasoning 与 context compaction 的 Responses API Harness。@tbl-harness-arc 中的得分和输出 token 用量反映两项设置的联合效果。Anthropic 的长任务实验 [[15]](#ref-15) 则发现，针对 Sonnet 4.5 长任务行为引入的 Context Reset 补偿，在同一类任务换用 Opus 4.5 后可重新评估。@fig-harness-adaptation 所示的工具循环、任务状态及交接设计仍可独立保留。换模型时，应重测现有补偿是否仍带来收益。

![模型升级后的 Harness 适配。对照工具循环、任务状态与特定 Context Reset 补偿。](images/harness-adaptation.png){#fig-harness-adaptation width="75%"}

| ARC-AGI-3 公开集 | 官方 Harness | Responses API Harness |
| --- | ---: | ---: |
| 得分 | 13.3% | 38.3% |
| 输出 token 用量（相对基线） | 基线 | 约为基线的六分之一 |

: OpenAI 报告的 GPT-5.6 Sol 对照结果 [[23]](#ref-23)。 {#tbl-harness-arc}

:::::: {.callout-note collapse="true"}
## 扩展阅读 · 适配接口与厂商案例

Opus 4.6 的后续实验继续测试哪些补偿可以移除。浏览器数字音频工作站案例让 Builder 以更长的连续阶段实现功能，将 Evaluator 调用从每个 Sprint 移到完整构建后的集中 QA，发现缺陷后再配对进行修复和复核。Anthropic 报告这次总用时 3 小时 50 分钟，token 成本 124.70 美元。该任务与前面的游戏编辑器不同，应从阶段分布看机制，不能用两次总价直接计算优化收益。

| 官方披露阶段 | 用时 | token 成本 |
| --- | ---: | ---: |
| Planner | 4.7 分钟 | 0.46 美元 |
| Build / QA，第一轮 | 2 小时 7 分钟 / 8.8 分钟 | 71.08 / 3.24 美元 |
| Build / QA，第二轮 | 1 小时 2 分钟 / 6.8 分钟 | 36.89 / 3.09 美元 |
| Build / QA，第三轮 | 10.9 / 9.6 分钟 | 5.88 / 4.06 美元 |

各阶段时间按原文显示精度引用。模型计算成本主要集中在应用构建阶段，评价次数减少可以改变某些调用和交接的成本，但每轮 QA 仍有独立的真实运行。

Harness-Bench v2 [[24]](#ref-24) 用 300 项工作流任务比较十种模型和七种 Harness，其中 274 项为通用任务，26 项为多模态任务。论文用任务产物通过独立验收来打分。若 $x_{ij}$ 是任务 $i$ 的第 $j$ 个验收项得分，$w_{ij}$ 为对应权重，$g_i$ 为安全门，则综合分可表达为 $Q_i=g_i\sum_j w_{ij}x_{ij}$。完整交付率要求通过一组必要条件，不能从平均分直接换算出来。

@fig-harness-bench-pipeline（来源 [[24]](#ref-24)） 从左到右展示同一任务规格如何进入隔离工作区，产物经模块验收后再过安全门。图中的销售数据示例有一项报告验收未通过，分数为 0.79。

![Harness-Bench 的产物验收流水线。论文 v2 的 Figure 2 [[24]](#ref-24) 原图。](images/harness-bench.png){#fig-harness-bench-pipeline}

同一个模型搭配不同 Harness 时，得分差异有多大？沿 @tbl-harness-bench-pairing 的同一行，Qwen3.8-27B 的最高和最低配对相差 39.2 分，GPT-5.6 Sol 相差 6.6 分。粗体标出每行最高分。

| 模型 | Claude Code | Codex | OpenCode | OpenClaw | Hermes | Goose | Nanobot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-5.6 Sol | 71.6 | 69.8 | 71.0 | **73.1** | 71.2 | 71.5 | 66.5 |
| GPT-5.6 Terra | 68.5 | 66.8 | 67.1 | 67.9 | 68.4 | **69.6** | 64.2 |
| GPT-5.6 Luna | **69.5** | 67.3 | 66.9 | 67.8 | 68.0 | 68.3 | 64.5 |
| GLM-5.3 | 68.7 | 68.6 | **70.3** | 67.4 | 66.3 | 68.0 | 61.8 |
| GLM-5.3-Flash | 66.3 | 64.8 | 69.5 | 69.0 | 67.4 | **69.9** | 67.2 |
| DeepSeek-V4-Pro | 68.7 | **69.5** | 69.0 | 64.3 | 67.3 | 66.0 | 64.9 |
| DeepSeek-V4-Flash | 64.8 | **68.3** | 66.2 | 66.8 | 67.4 | 65.9 | 60.9 |
| Kimi-K3 | 60.0 | 65.1 | **69.5** | 67.3 | 68.2 | 67.0 | 65.2 |
| Gemma-4-31B | 59.0 | 58.9 | 59.3 | 58.8 | **59.6** | 52.7 | 52.2 |
| Qwen3.8-27B | 61.7 | 62.4 | **65.1** | 58.3 | 61.8 | 25.9 | 34.3 |

: Harness-Bench v2 Table 2 的通用任务平均分 [[24]](#ref-24)。 {#tbl-harness-bench-pairing}

@tbl-harness-bench-cost 汇总通用和多模态任务。OpenClaw 的平均分比 OpenCode 低 0.8 分，完整交付率高 0.1 个百分点，平均每个任务消耗 17.8 万个 API token，OpenCode 则为 33.1 万个。API token 按输入和输出合计，包含辅助和委托调用。

| Harness | 平均分 | 完整交付率 | 每任务平均 API token（千） |
| --- | ---: | ---: | ---: |
| OpenCode | 66.3 | 27.0% | 331 |
| Hermes | 65.8 | 26.6% | 310 |
| OpenClaw | 65.5 | 27.1% | 178 |
| Claude Code | 65.5 | 24.6% | 288 |
| Codex | 65.3 | 23.8% | 372 |
| Goose | 62.0 | 26.1% | 249 |
| Nanobot | 59.7 | 24.1% | 637 |
| 全部评测 | 64.3 | 25.6% | 338 |

: Harness-Bench v2 Table 4 的交付质量与 API token 用量 [[24]](#ref-24)。 {#tbl-harness-bench-cost}

要定位是哪一层贡献了改进，可以沿 @fig-harness-ablation 构造 H0 到 H3，依次用基础模型与工具，加入文件外置和状态，再加入自动恢复和独立验收。固定 PDF、模型、资源预算与外部评分器，对每个配置同时记录质量、成本、故障类型和时延分布。H1 同时改变文件外置和持久状态，因此还需要两组单模块对照，才能解释各自贡献。配对差值可写为 $\Delta Q_i=Q(M,H_{i+1})-Q(M,H_i)$，成本同样求差。如果延迟 CDF 仅看成功样本，须同时报告超时和失败比例。

![同一任务下的 Harness 消融配置。虚线表示该配置未启用的模块。](images/harness-ablation.png){#fig-harness-ablation}

规格表反复漏读脚注时，将成功与失败轨迹集中比对。可按 @fig-harness-skill 中的三条路径修复：把遇到表注时要回读原页的操作封装为 Skill，把页码、脚注及单位结构化进工具结果，或者写确定性 Checker 核对引文和字段。Skill 应记录何时触发、怎样执行、如何判断通过，运行时先匹配元数据再加载必要步骤。在另一份含类似表注的报告上独立回放，记录漏填、误填、额外读页数和时延，回归通过后再启用新版本。

![从失败轨迹到 Skill、工具或 Checker，再通过回归验证推进版本。](images/harness-skill.png){#fig-harness-skill width="75%"}

教学 Skill 按 Agent Skills 的前置元数据和 Markdown 指令组织。Harness 可先通过 description 判断是否匹配，匹配后加载步骤。

  ```markdown
  ---
  name: verify-report-footnotes
  description: 核对含脚注和单位限定的模型参数表。在整理模型规格对照表时使用。
  ---

  # 核对报告表注

  1. 读取字段所在原页，记录报告版本与页码。
  2. 找到字段对应的表注，确认统计单位、包含项和排除项。
  3. 在证据索引保存原页位置与参数口径，再更新对照表。
  4. 缺少表注时将字段留在待核验状态，并记录还需取得的页面。

  验收要求为数值、单位、统计范围及页码均可以回到原文。使用独立的报告样本回放，并统计漏读、误填和增加的读页量。
  ```

Deep Agents 的公开架构 [[25]](#ref-25) 把文件系统、Skill、模型配置及人工确认等能力作为可组合的中间件，LangChain 编排模型与工具，LangGraph 提供图执行和持久化能力。@fig-harness-middleware 的虚线表示中间件能够挂接的位置。同一基础模型与任务可以使用不同组合，便于分项验证。

![Deep Agents Harness 中间件、LangChain Agent 循环与 LangGraph Runtime 的软件分层。](images/harness-middleware.png){#fig-harness-middleware width="75%"}

| 扩展机制 | 对运行的影响 |
| --- | --- |
| Middleware | 在模型调用和工具执行的边界增补处理，例如装配上下文或处理超长结果 |
| Backend | 决定文件或状态落到内存、文件系统或外部存储，保持工具侧读写接口 |
| Model Profile | 描述模型相关能力和限制，为上下文或工具处理选择适配路径 |
| Context Management | 随上下文增长进行压缩或外置长工具输出，并保留必要引用 |
| Human Gate | 在匹配的动作执行前发出中断，接收确认后从相应执行状态恢复 |

::::::

### 异构执行与系统演进

生成一个四镜头产品演示视频时，LLM 规划器产出分镜、文本与参考条件。Video DiT 对各镜头 latent 执行多步去噪，再由 VAE 解码。VLM 依据主体、风格和镜头内容验收，最后交给视频工具组装。@fig-harness-video 中镜头 3 未通过，可以保留其他镜头已经验收的版本，只修复镜头 3 的条件。拼接后还需核对时序、跨镜头一致性和整体质量。共享主体图或风格条件变化时，其依赖的已通过镜头也需要重新验证。

![多镜头视频 Harness。镜头 3 验收失败。默认重用其余镜头，改变共享条件时由调度器纳入受影响镜头。](images/harness-video.png){#fig-harness-video}

去噪 Scheduler 更新单个镜头的 latent，任务级 Task Scheduler 则根据 VLM 验收和依赖闭包重新安排镜头。修改人物外观时，共用参考图的后续镜头可能需要重做，局部重试只省下依赖闭包之外的作业。

设 $N$ 个镜头有 $b>0$ 个失败，且重试一次即通过。镜头成本相同，记为 $C_s$，单镜头时间为 $t_g$。全量重试的资源成本为 $2NC_s$，局部重试为 $(N+b)C_s$。对于 $w$ 个同构资源，先完成整个初次批次，再同步进入重试阶段，生成用时为

$$
T_{\rm full}=2\left\lceil N/w\right\rceil t_g,\qquad
T_{\rm local}=\left(\left\lceil N/w\right\rceil+\left\lceil b/w\right\rceil\right)t_g.
$$

当 $b=0$，两种策略都只执行第一批。下面仿真的串行对照取 $N=4,b=1,t_g=30$ 秒，全量为 240 秒、局部为 150 秒。两台生成资源并行时分别为 120 秒与 90 秒，时延差为 25%，生成作业量仍从八次降到五次，减少 37.5%。四台资源足以把任一重试批次放入一轮，两者均为 60 秒，节省转为资源用量。镜头同构、一次重试通过、批间同步是这些读数的前提。

仿真除了比较两条墙钟时间曲线，也把镜头排到每条执行资源的时间轴。虚线是两批作业之间的同步点，重试资源中的空槽解释了为什么资源利用率会变化。默认局部策略重试镜头 3，与上面的例子一致。在等成本条件下，改变失效镜头的编号不会改变批次数。

**实验 3.3-3　多模态生成与局部重试**　`离散事件仿真`。上图显示作业如何落到资源槽，下图显示资源增加后用时在哪些位置下降。把后续依赖从零调高，观察局部重试闭包扩大时两条曲线如何靠近。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#retry" title="多模态生成与局部重试" width="100%" height="600" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

四个资源槽足够同时容纳任一重试批时，减少的作业不会进一步降低本例的墙钟时间。同一类机制也适用于语音片段、图片变体和其他有可验证中间产物的任务。

### Blender：相机构图与产物验收

在 Blender 里，将同一场景的活动相机从 35 mm 调到 55 mm，并交付项目与预览。GUI 路径可以先观察相机视图，再在相机数据属性中编辑焦距并重新查看取景。代码路径则用 `bpy` 写入活动相机的镜头参数，在后台保存新项目并渲染 [[27]](#ref-27)。若环境提供结构化 Blender 工具，同一个动作也可以表示为相机 ID 与焦距字段。

@fig-harness-blender-camera 对照实际运行 Blender 4.3.2 得到的两张 Workbench 预览。脚本保留相机位置和场景，改动焦距后保存并重新打开 [.blend 项目](labs/blender-camera-final.blend)，确认活动相机为 `CaseCamera`、焦距为 55 mm，再渲染 640 × 400 像素的预览。[场景状态摘要](labs/blender-camera-state.json)用于检查参数确实落盘，图像用于检查构图是否符合预期。缩窄视野会让主体更突出，也可能裁掉边缘，验收时应回到用户指定的画面要求。

::: {#fig-harness-blender-camera layout-ncol=2}

![初始相机视图的预览。焦距 35 mm。](images/blender-camera-initial.png){#fig-harness-blender-initial}

![重新打开项目后的预览。焦距 55 mm。](images/blender-camera-final.png){#fig-harness-blender-final}

同一场景的两次 Blender Workbench 预览。

:::

### 持久执行与运行时

Google Agent Executor [[26]](#ref-26) 将事件日志、快照和持久执行抽成可供 Agent 组件复用的 Runtime。重启或收到人工响应时，运行时从已提交的位置恢复。检查点还支持将同一已保存状态分支出去，分别试跑不同后续策略。@fig-harness-runtime 从上至下画出应用、Harness、稳定的运行接口、Runtime 与基础设施。推理模型承担理解和生成，Harness 管理任务策略，Runtime 管理事件与恢复，Compute 提供实际资源，Governance 处理身份、策略和审计。这样的划分让两套 Harness 可以复用运行基础设施，所需的适配语义仍需各自落实。

在 Agent Executor 官方图 @fig-harness-runtime-b（来源 [[26]](#ref-26)） 中，Controller 和 Event Log 与运行 Actor 分列。Actor 可是 Harness，也可对应工具、Skill 或 Sandbox。独立日志为这些参与者的恢复与分支提供共同的事件顺序。

::: {#fig-harness-runtime layout-ncol=1}
![Harness、Runtime 和执行基础设施的逻辑分层。独立的事件日志与检查点支持恢复。](images/harness-runtime.png){#fig-harness-runtime-a}

![Agent Executor 的控制器、事件日志与运行 Actor。Google Cloud [[26]](#ref-26) 官方原图。](images/agent-executor.jpg){#fig-harness-runtime-b width="75%"}

Harness 与 Runtime 的通用分层及 Google Agent Executor 的实际架构。
:::

| 系统 | Harness 接口与控制 | 执行与持久状态 | 验证或治理边界 |
| --- | --- | --- | --- |
| Codex App Server | Thread、Turn、Item 和 JSON-RPC 事件 | 核心 Thread 管会话，工具通过沙箱执行 | 客户端审批，仓库与环境测试 |
| Claude Managed Agents | Brain、Hands、Session 独立接口 | Sandbox 按需接入，Session 记录追加事件 | 应用设置验收和工具边界 |
| Manus | Sandbox、文件系统与结构化工具 | 任务环境及可选跨任务的 Cloud Computer | 工具调用约束、证据可回读、产物可检查 |
| Meta Muse | 持续委托与客户端审批 | 专用 VM、独立持久状态和凭证服务 | Sentinel 与可信连接器 |
| Google ADK / Agent Executor | 事件驱动编排 / 可复用持久执行 | Session、事件日志、快照及恢复接口 | 由部署接入策略、授权及审计 |
| OpenClaw / Deep Agents | 常驻 Gateway / 可组合 Middleware | 会话路由与事件 / Backend 与 Runtime | 依据配置启用门控及其他扩展 |

## 总结与思考

Agent Harness 将基础模型的推理与生成能力组织为完整的任务执行系统。工具和执行环境让模型能够执行实际操作，持久状态与事件支撑长任务的持续运行和故障恢复，策略约束与独立验收保障执行安全及交付质量。从 Codex App Server、Claude Managed Agents 到 Manus、Muse 和 Google Agent Executor，业界实践正在推动 Harness、Runtime 与计算环境进一步解耦。随着 Agent 承担的任务越来越复杂，系统优化也从单次推理扩展到任务级执行，需要同时权衡质量、安全、可靠性和资源预算。

## 参考与引用

1. []{#ref-1}**工程文章** OpenAI，[Unlocking the Codex harness: how we built the App Server](https://openai.com/index/unlocking-the-codex-harness/)
2. []{#ref-2}**协议文档** OpenAI，[Codex App Server](https://developers.openai.com/codex/app-server/)
3. []{#ref-3}**工程文章** Manus，[Understanding Manus sandbox - your cloud computer](https://www.manus.im/blog/manus-sandbox)
4. []{#ref-4}**官方文档** Manus，[What is the Cloud Computer?](https://help.manus.im/en/articles/15392111-what-is-the-cloud-computer)
5. []{#ref-5}**工程文章** Anthropic，[Scaling Managed Agents with stable interfaces](https://www.anthropic.com/research/managed-agents)，2026
6. []{#ref-6}**官方文档** OpenAI，[Agents API Architecture](https://developers.openai.com/api/docs/guides/agents-api/architecture)
7. []{#ref-7}**工程文章** Yichao Ji，[Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)，Manus，2025
8. []{#ref-8}**产品公告** Meta，[Meet Muse: Your Personal AI Agent, Now in the EU](https://about.fb.com/news/2026/12/meet-muse-your-personal-ai-agent-now-in-the-eu/)
9. []{#ref-9}**产品视频** Meta，[Introducing Muse — Launch Demo](https://about.fb.com/wp-content/uploads/2026/09/Introducing-Muse_Sizzle-Video.mp4)
10. []{#ref-10}**开源文档** OpenClaw，[Agent Loop](https://github.com/openclaw/openclaw/blob/main/docs/concepts/agent-loop.md)
11. []{#ref-11}**官方文档** OpenClaw，[Gateway Architecture](https://docs.openclaw.ai/concepts/architecture)
12. []{#ref-12}**工程文章** Anthropic，[Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)
13. []{#ref-13}**官方文档** Google ADK，[Event Loop](https://adk.dev/runtime/event-loop/)
14. []{#ref-14}**工程文章** Ryan Lopopolo，[Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)，OpenAI，2026
15. []{#ref-15}**工程文章** Anthropic，[Harness design for long-running apps](https://www.anthropic.com/research/harness-design-long-running-apps)
16. []{#ref-16}**工程文章** Anthropic，[Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
17. []{#ref-17}**工程文章** Muse，[How We Built Safety Into Muse](https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse)
18. []{#ref-18}**工程文章** Anthropic，[How we built Claude Code auto mode](https://www.anthropic.com/research/claude-code-auto-mode)
19. []{#ref-19}**工程文章** Anthropic，[How we contain Claude across products](https://www.anthropic.com/research/how-we-contain-claude)
20. []{#ref-20}**官方文档** Google，[Gemini CLI Policy Engine](https://geminicli.com/docs/reference/policy-engine/)
21. []{#ref-21}**官方文档** Google Cloud，[Use Agent Identity with Agent Runtime](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/runtime/agent-identity)
22. []{#ref-22}**官方文档** Google Cloud，[Agent Gateway for Runtime and Gemini Enterprise](https://docs.cloud.google.com/gemini-enterprise-agent-platform/govern/gateways/agent-gateway-managed-overview)
23. []{#ref-23}**工程文章** OpenAI，[How enabling two settings tripled our scores on the ARC-AGI-3 benchmark](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/)
24. []{#ref-24}**原始论文** Yilun Yao 等，[Harness-Bench: Evaluating Agent Harnesses across Models and Realistic Workflows](https://arxiv.org/html/2605.27922v2)，arXiv:2605.27922v2
25. []{#ref-25}**开源文档** LangChain，[Deep Agents Architecture](https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md)
26. []{#ref-26}**工程文章** Jaana Dogan、Ethan Bao，[Introducing Agent Executor, Google’s distributed Agent Runtime](https://cloud.google.com/blog/products/ai-machine-learning/agent-executor-googles-distributed-agent-runtime)

27. []{#ref-27}**官方手册** Blender，[Rendering From The Command Line](https://docs.blender.org/manual/en/4.3/advanced/command_line/render.html)，Blender 4.3
