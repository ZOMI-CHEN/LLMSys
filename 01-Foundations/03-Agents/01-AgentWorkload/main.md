<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.1 Agent 循环与决策 (DONE)

::: {.source-credit}
By ZOMI
:::

一个模型可以写出浏览器的下一步操作，也可以逐步推导一道数学题。两件事的区别在执行时才显现出来。推导可以继续使用题目给定的信息，浏览器点击之后却可能弹出新窗口、返回空列表，或者要求登录。下一步该做什么，取决于点击后才能看见的事实。

全章用同一个核验任务作为对照。给定 Zenith、Orion、Vesta 三份合成技术报告，需核验总参数与激活参数、路由专家与共享专家、Top-$k$、上下文长度、Attention 和 KV Cache，并交付原始证据、页码和报告版本。缺页、有版本号但没有过期提示的旧页、未披露字段、摘要与原文冲突、工具失败分别触发不同分支。通过条件是必填字段匹配目标版本和原文，确认未披露时保留空值，证据缺失时显式标记。各节用这份任务契约串联案例。3.2 的检索对照另用一套有独立报告名称的 16 片段合成语料。[报告快照与字段契约](labs/report-fixture.json)

@fig-chapter-agent-system 将这条任务的运行时循环与跨任务改进循环画在一起。左半边的双向连线表示动作、信息与运行状态互相影响，右半边的虚线表示验收后的轨迹经评测和选版，才可能改变下一批任务的执行系统。

![第三章总览。运行时循环围绕动作、状态、执行与分工，跨任务循环围绕轨迹、评测与系统版本。](images/chapter-agent-system.svg){#fig-chapter-agent-system}

## Agent 架构与计算闭环

一次 Agent 决策从模型可见的输入开始，以环境返回的新观测结束。下面沿这条路径追踪组件、请求和状态。

### 从 LLM 到 Agent

LLM根据当前输入生成后续 token。Reasoning Model 可以在给出答案或工具请求前，把更多计算用于推理、比较和检查。无论这次推理持续多久，外部网页都不会因模型生成了“点击”两个字而发生变化。要让这一步生效，应用需要把动作交给执行程序，再把新的观测送回模型。这个可以反复经过环境的回路，构成了 Agent 的基本计算单元。

@fig-agent-overview 左侧把三个能力入口放在同一个请求中。检索能把当前任务需要的知识送进模型，记忆能找回早先形成的决定，工具能进行计算或操作环境。右侧把行动和反馈接成了循环。模型选择行动，环境返回反馈，控制程序据此构造下一次请求。任务若已完成，循环就可以结束。给模型一次性附上文档便足以回答许多问题；需要连续行动的任务，则必须留出接收新信息的机会。

![能力入口与环境反馈。左为 The Augmented LLM，右为 Autonomous Agent。Anthropic [[1]](#ref-1) 原图合版。](images/anthropic-agent-overview.png){#fig-agent-overview}

Workflow 可以预先规定执行顺序，例如每次都先清洗数据、再运行统计、最后生成图表。Agent 则允许模型根据观测选择部分后续步骤。工程上常把两者组合起来，程序规定允许哪些工具、何时停止，模型在这些约束内决定下一步。

### Agent 架构与核心组件

设想一位读者要求整理最新的模型规格。任务目标说明要交付什么，Knowledge 提供可检索的技术报告和附件，Memory 保存上次核对时已经澄清的字段含义。系统根据任务从知识库检索片段、从记忆中召回相关记录，把它们与用户目标、必要的历史和可用工具组成当轮 Context。模型读到的正是这份有限的输入。Session 记录曾经发生的事件，即使某一段对话已经离开窗口，系统仍可以从日志或产物中找回它。

Planning 把目标拆成可以执行和检查的步骤，Tools 提供读取、搜索和计算等操作，Skills 保存某类任务反复使用的方法与脚本。Harness 决定这次请求携带哪些材料，检验模型提出的行动，并让它在 Environment 中执行。工具定义描述“可以怎样调用”，工具返回值描述“实际发生了什么”。二者分别位于行动之前和之后。

上下文构建是 @fig-agent-architecture 中三类信息的汇合点。右侧的绿色回线把观测送回任务状态；通过验证的结果沿底部出口交付。

![LLMSys 参考架构。知识、记忆和工具定义经上下文构建进入模型，环境观测更新任务状态，验收通过后退出。作者示意。](images/agent-reference-architecture.png){#fig-agent-architecture}

| 层次 | 组成 | 在核验任务中的职责 |
| --- | --- | --- |
| 信息层 | Instructions、Context、Memory、Knowledge、Session | 载入验收规则，保存证据和事件，组装当前请求 |
| 模型层 | Dense 或 MoE 模型，可包含视觉输入和内部推理能力 | 理解缺页观测，提出查询、核对或结束建议 |
| 控制层 | Harness、Planner、Verifier、Budget | 决定哪些动作可执行，安排依赖和验证，提交任务状态 |
| 执行层 | Function、MCP、Code Runtime、GUI、Sandbox | 读取报告、查询附件、执行代码或观察外部界面 |

Dense 与 MoE 描述模型结构，VLM 描述模型可接受的模态，Reasoning Model 描述推理能力或接口。这几类属性可以同时出现在同一个模型中。Harness 也横跨多个层次，既可以负责组装 Context，也可以管理工具、持久状态和结果交付。Claude Managed Agents [[2]](#ref-2) 给出了一个公开实例，会话保存可追加的事件流，Harness 读写事件并调度模型和工具，Sandbox 承担代码执行。三者通过接口协作，因而可在不同时间被重建或替换。

设任务目标和约束为 $g$，由 Harness 持有的任务状态为 $s_t$，环境状态为 $e_t$，最新观测为 $o_t$，剩余预算为 $b_t$。一次串行决策包括组装、提案和动作校验。

$$
x_t=\mathcal C(g,s_t,o_t),\quad
a_t\sim\pi_\theta(\cdot\mid x_t),\quad
\hat a_t=\mathcal A(a_t,s_t,b_t).
$$

$\mathcal C$ 产生模型可见的请求，$\pi_\theta$ 产生动作建议，$\mathcal A$ 校验工具参数、授权与预算，返回可执行动作或拒绝结果。获准的动作交给环境，并由验证器决定证据能否提交。

$$
(e_{t+1},o_{t+1})=\mathcal E(e_t,\hat a_t),\quad
v_t=\mathcal V(g,s_t,o_{t+1}),\quad
s_{t+1}=\mathcal U(s_t,\hat a_t,o_{t+1},v_t).
$$

如果动作未获准，Harness 可以写入拒绝观测，保持 $e_t$ 原状。若模型一轮提出多个独立动作，执行层可以并发调用，待满足依赖后再组装下一轮请求。本文用 **Request** 表示一次模型调用，用 **Step** 表示一次决策与反馈的处理，用 **Task** 表示从目标输入到验收或退出的完整执行。计数时分别记录三者。

在 @fig-agent-managed 中，从 Harness 分别沿箭头去看 Session 和 Sandbox：左侧保存可回读事件，执行环境则承担实际动作。

![Claude Managed Agents 架构。来源为 Anthropic [[2]](#ref-2)《Scaling Managed Agents》原图。](images/anthropic-managed-agents.png){#fig-agent-managed width=64%}

### 逐轮模型调用与环境反馈

把这套循环展开来看。三份报告需要合并成一张规格对照表，报告 B 的第 12 页却打不开。此时模型既缺少数值，也缺少选择下一步所需的事实。第一次请求先读原页，第二次请求看到缺页错误才去查同版附件。直到第三次请求，模型才有证据可以提交。

沿 @fig-agent-sequence 读三次蓝色模型请求。第一轮模型提出读取原页，Harness 调用工具并收到 `PAGE_MISSING`。第二轮输入加入这条观测，模型改查同版附件。第三轮输入带上附件证据，模型才提交候选值，由 Harness 核验。第一轮缺的既是证据，也是决定改走哪条路径的依据。

![原报告缺页触发的三轮模型输入。每一轮的工具观测经 Harness 回到下一次请求。](images/agent-missing-page-sequence.png){#fig-agent-sequence}

Codex CLI 的公开请求样例 [[3]](#ref-3) 展示了 CLI 如何把角色、说明、工具定义和历史输入组装到 Responses API。模型返回的 `function_call` 与运行时回填的 `function_call_output` 通过同一个 `call_id` 关联。历史按顺序追加时，旧请求可成为新请求的精确前缀。压缩可能缩短后续输入，还可能改写发生变化位置之后的前缀。评估这项选择，需要同时看新输入长度、实际缓存命中量，以及原始证据能否按需回查。

设第 $i$ 轮输入为 $n_i$ 个 token，服务端实际命中的输入为 $h_i$，输出为 $y_i$。服务端仍需处理的未命中输入位置合计为 $\sum_i(n_i-h_i)$，输出总量为 $\sum_i y_i$。Attention 的实际 FLOP 还取决于每个新位置可见的历史长度、执行方式和架构。理论最长公共前缀只能为 $h_i$ 提供上界，还要考虑缓存查找、淘汰、请求路由和服务端使用的分块粒度。

下面的三次请求来自可复现的本地示例。为便于逐项核对，表中按脚本切分的词法单位计数。日志同时保存了请求、动作、返回值和计时；供应商 token 与服务端缓存命中量只有接入相应服务才能取得。[三轮 JSON 记录](labs/agent-report-trace.json)

| 请求 | 新进入当前请求的信息 | 输入词法单位 | 输出词法单位 | 可复用前缀 | 下一动作 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 目标、说明和工具定义 | 273 | 59 | 0 | 读取报告 B 第 12 页 |
| 2 | 调用记录与 `PAGE_MISSING` 返回记录 | 382 | 64 | 273 | 查询 v2 附件 |
| 3 | 查询调用记录与带出处的候选值 | 565 | 67 | 382 | 提交候选证据，由独立规则核验 |

第三轮提交的记录是报告 B v2 的激活参数量 40 B（400 亿），出处为同版补充材料第 3 页。这组数字来自示例报告。程序逐项核对版本、字段、单位、数值和出处，全部通过后结束任务。

如果每轮保留全部历史，初始输入为 $n_1$，之后每轮新增 $r$ 个位置，第 $k$ 轮输入为 $n_1+(k-1)r$。前 $k$ 次请求累计呈交 $kn_1+r k(k-1)/2$ 个位置。单次输入线性增长，累计输入却包含一个二次项。下面可以改变工具返回量，观察一次长返回在以后的请求中被重复携带多少次。

**算例 · 数学推导**　连续三轮分别带入 4K、6K 和 8K token，逻辑输入累计 18K。若后两轮分别命中 4K、6K，相同轨迹的未命中输入只有 8K。3.2 接着分析改写前缀的情形。

把三轮的请求、动作和验收放在一起，就得到下面这个单工具、串行执行的教学版本。验证失败会更新上下文；预算用完则只返回已经核验的部分。权限处理、并行执行和持久化留到 3.3。

```json
state = initialize_task(goal)
while budget.allow("model"):
    budget.charge("model")
    context = build_context(state, memory, tools)
    response = model.generate(context)
    if response.is_final:
        if verifier.accept(response, state):
            return response
        state.record_feedback("验收未通过")
        continue
    action = validate_arguments(response.tool_call, tools)
    if not budget.allow("tool", action):
        break
    budget.charge("tool", action)
    observation = executor.run(action)
    state.record(action, observation)
return state.partial_result()
```

### Agent 状态与生命周期

同一任务可跨两个 Session 继续执行。@fig-agent-state 将日志写入与历史保留分开展示。随着观测进入，Context 按轮增长，必要时可重组或压缩。日志的两个区间表示各自的事件产生期，已持久化的历史可以在后续按需读取。任务文件和跨会话记忆跨越暂停区间。图里的 KV Cache 在暂停时被驱逐，这是示例采用的策略。恢复时引擎需要重新处理未命中的前缀。

![Agent 状态生命周期。会话日志、模型输入、推理缓存、产物和记忆的保留时间各不相同。](images/agent-state-lifecycle.png){#fig-agent-state}

AgentSysBench [[4]](#ref-4) 将这类资源分为三组。**Performance State** 可重建，例如 KV Cache，驱逐的代价主要表现为恢复时的重算。**Correctness State** 承载执行语义，例如已提交证据、去重记录、沙箱中文件与外部提交返回记录，丢失后可能重复动作或改变结果。**Active Working Set** 是执行期间的临时空间，例如编译和测试的内存峰值，应按活动阶段配置容量。对报告核验，暂停时可保留原文定位和任务检查点，工具进程的临时内存按需重新分配。Anthropic 的 Memory 文章 [[5]](#ref-5) 进一步区分 transcript、memory notes、可注入的上下文和跨会话记忆组织，写入、召回及 Dreaming 留到 3.2 展开。

## 工具增强与自主执行

工具调用把模型的输出变成可执行动作。先看运行时如何接住一条函数调用，再看工具库变大时怎样找到并执行合适的工具。

### Function Calling 与工具调用

一次工具行动要经过两个接口。模型面对的是带描述和参数类型的函数；执行程序面对的是一条等待验证和分发的调用请求。运行时先向模型提供 Schema，模型返回函数名、序列化参数和调用 ID，运行时解析参数、检查权限、调用实现，最后把结果挂回同一 ID。下一轮模型可以继续行动，也可以给出最终答案。

`read_page` 的 Schema 要求报告 ID 和正整数页码，额外字段被拒绝。运行时还需要查报告白名单、用户权限和剩余预算。对结构化动作，参数合法、获准执行以及执行成功分别对应不同的状态。

~~~json
{
  "type": "function",
  "name": "read_page",
  "strict": true,
  "parameters": {
    "type": "object",
    "properties": {
      "report": {"type": "string"},
      "page": {"type": "integer", "minimum": 1}
    },
    "required": ["report", "page"],
    "additionalProperties": false
  }
}
~~~

在这次请求中，模型返回的动作如下。

~~~json
{"type":"function_call","name":"read_page","arguments":"{\"report\":\"report-b\",\"page\":12}","call_id":"call_1"}
~~~

第一次调用的回填项将缺页和动作 ID 一起交回模型。字符串形式的 `output` 中封装了结构化错误，运行时可以直接依据错误类型选择预设分支。

~~~json
{
  "type": "function_call_output",
  "call_id": "call_1",
  "output": "{\"page\":12,\"status\":\"PAGE_MISSING\"}"
}
~~~

### MCP 与按需工具发现

接入 MCP [[6]](#ref-6) 时，客户端通过 `tools/list` 获取服务端工具名与 `inputSchema`，通过 `tools/call` 提交工具名和参数。Anthropic 的 MCP 实现分析 [[7]](#ref-7) 区分了协议端的发现和模型上下文中的工具组装。客户端可以知道工具全集，当前模型请求只携带任务相关的定义。构造上下文时若频繁重排已载入的定义，还会影响前缀复用。集中登记能力，并保持已进入前缀的定义顺序，有助于把两项优化同时做对。

Anthropic 用一个 200K Context 的案例 [[8]](#ref-8) 说明开销。全量工具加载保留 122.8K token 空间，按需发现保留 191.3K。以 $200\mathrm K$ 为分母，保留比例分别是 $61.40\%$ 和 $95.65\%$，已用空间相差约 $68.5\mathrm K$ token。工具库规模、匹配命中率和需要组装的定义长度会改变结果。若工具库很小或发现本身需要额外模型往返，节约的上下文可能不足以抵消新增时延。

如 @fig-agent-mcp 所示，客户端先拉取工具定义，再将调用交给对应服务端。逐次回填把外部结果带回模型的上下文。

![MCP 客户端列出工具、提交调用并把结果送回上下文。Anthropic [[7]](#ref-7) 原图。](images/mcp.png){#fig-agent-mcp}

传统接入可以获得许多定义，按需发现则改变模型当前可见的定义数量。@fig-agent-tool-search 的两条横条共享 200K token 标尺，剩余空间越长，留给任务材料的位置越多。

![全量加载与 Tool Search 的上下文占用。来源为 Anthropic [[8]](#ref-8)《Introducing Advanced Tool Use》原图。](images/anthropic-tool-search-context.png){#fig-agent-tool-search}

若工具总数为 $M$，每份定义长 $s$ 个 token，全量加载约占 $Ms$；只加载发现接口（长度 $a$）和 $k$ 份匹配定义则约占 $a+ks$。这两式计算的是定义长度，实际工具输出、搜索轮次和服务端的缓存复用另计。调节下面的定义长度，可看出小工具库中发现接口本身也占空间。

**算例 · 数学推导**　100 个工具定义各 200 token，全部装入是 20K。先装入每个工具 20 token 的索引，再加载 5 个定义，则该轮用 3K。首轮少 17K，后续发现调用和完整定义单列计费。

### 程序化执行与 Agent Skills

依次核对三份报告时，可以让模型分别选择读取、筛选、计算比例和合并。另一种执行方式是让模型交给代码运行时一个限定范围的函数，函数内部并发读取互不依赖的报告，按统一口径筛选字段，最后返回少量候选证据及来源。若 $m$ 次工具调用的中间结果分别有 $r_i$ 个 token，逐次让模型读取会送入至多 $\sum_i r_i$ 个新增结果 token。运行时过滤后若只回传长度为 $r_\star$ 的摘要和证据索引，送入模型的数据减少 $\sum_i r_i-r_\star$，工具调用量仍可保持 $m$。公式只计新增工具结果，历史重传和缓存另算。

如 @fig-agent-programmatic 所示，代码环境内部可以出现多次工具往返；模型所在的路径只接收需要继续决策的结果。

![多次调用可在代码环境中完成，筛选后的结果才返回模型。Anthropic [[8]](#ref-8) 原图。](images/programmatic.png){#fig-agent-programmatic}

以 LLMSys Writing Skill 为例，入口的简短描述使 Agent 判断它适用于教材修订。选定后再读取写作规范，需要处理配图时才读取配图细则，随后调用本地程序渲染、检查页面。Anthropic 的 Agent Skills [[9]](#ref-9) 也采用这种渐进加载。渐进加载让任务方法可以复用，也让每一轮只携带当前步骤需要的说明。MCP 则约定客户端如何发现并调用服务端工具。同一个写作步骤可以同时用到技能说明、本地脚本和 MCP 提供的绘图工具。

@fig-agent-tools 顶端两条路径分别加载作业方法和工具定义。沿橙色分支向下，左侧逐次验证和分发工具调用，右侧在代码中聚合或过滤结果。

![技能与工具定义从两个入口进入上下文；模型可直接提出调用，也可交由代码执行与过滤。根据作者提供的运行关系图整理。](images/agent-tool-capabilities.png){#fig-agent-tools width="75%"}

## 任务规划与动态重规划

规划决定哪些动作可以并行、哪些动作必须等待，以及新证据出现后要重算哪些结果。

### Workflow、ReAct 与 Plan-and-Execute

同样是生成研究报告，如果输入总是同一套表格，预先固定清洗、分组和汇总节点最容易复核。若数据源及缺项事先未知，系统还需要决定下一次去哪里查。借用 Google Cloud 的设计模式 [[10]](#ref-10) 对照控制路径，下面比较三种执行方式把决定放在哪里。

| 执行方式 | 缺页后的控制权 | 报告 B 的处理 |
| --- | --- | --- |
| 固定 Workflow | 预设规则选择下一节点 | 查预设镜像，仍缺页就生成缺失标记 |
| ReAct | 模型依据最新观测逐步选动作 | 先搜索同版附件，再决定读取或交叉验证 |
| Plan-and-Execute | Planner 修改尚未完成的节点与依赖 | 将读原页改为查勘误和核对来源，并重算受影响的比较项 |

如 @fig-agent-parallel 所示，多条模型分支可同时读取输入，末端聚合器汇合各分支输出。汇合点必须等待它需要的结果。

![固定 Workflow 的并行分支与汇总节点。Anthropic [[1]](#ref-1) 原图。](images/parallel.png){#fig-agent-parallel width="75%"}

ReAct [[11]](#ref-11) 把推理、行动与观测交替写入轨迹。沿 HotpotQA 右栏读，检索 Apple Remote 后，模型得知它原先用于控制 Front Row。直接搜索 Front Row 没找到精确条目，但返回了 Front Row (software)。第三次搜索沿这个线索找到另一种控制方式，即键盘功能键。观察值改变了检索词。ALFWorld 将同样的循环用于物体操作，系统还要跟踪手上持有什么、已经到达哪里。

同一个循环也能处理物体操作。@fig-agent-react 的上半部分展示 HotpotQA 检索，观测的是文本；下半部分展示 ALFWorld，观测还记录物体的位置和容器状态。右下角的轨迹先找到胡椒瓶，再打开抽屉并放入物品，最后从环境得到成功反馈。

::: {#fig-agent-react layout-ncol=1}
![HotpotQA [[11]](#ref-11) 的四条推理与行动轨迹。](images/react-hotpot.png){#fig-agent-react-hotpot}

![ALFWorld [[11]](#ref-11) 的物体操作。](images/react-alfworld.png){#fig-agent-react-alf}

ReAct 论文图 1。上半部分为检索问答，下半部分为物体操作。来源为 Yao 等。
:::

### 任务分解与依赖图

显式计划则把子任务、依赖和当前结果写成可调度对象。LLMCompiler 的 Planner [[12]](#ref-12) 生成函数调用及其依赖，任务获取单元在依赖满足后交给 Executor，Joiner 可决定是否触发新一轮规划。在报告例子里，如果仅换取证地址，替换 B 节点即可。如果复核发现「激活参数」口径改变，还要撤销依赖旧定义的比较项并重新验收。

@fig-agent-compiler 中前两个搜索结果会替换第三个节点的占位符。就绪队列因此可以先调度独立搜索，在依赖齐备后再发起计算。

![LLMCompiler [[12]](#ref-12) 图 2。前两个调用可并行，结果替换占位符后第三个调用才就绪。Kim 等。](images/llmcompiler.png){#fig-agent-compiler}

对固定有向无环图，设节点 $v$ 的执行时长为 $d_v$，前驱节点集合为 $\operatorname{pred}(v)$。在执行资源充足、任务就绪即可启动的情况下，按以下递推计算最早完成时间。

$$
F(v)=d_v+\max_{u\in\operatorname{pred}(v)} F(u),\qquad
T_{\mathrm{critical}}=\max_{v\in V}F(v).
$$

空前驱的最大值取零。若三份报告各需 3、8、5 秒，最终汇总用 2 秒，串行需要 18 秒，分支完全并发时需 10 秒。若替代路径使 B 分支从 8 秒增长至 12 秒，新的关键路径为 14 秒。现实中的模型并发限额、运行时排队和人工批准可能增加等待，可把它们加入事件图或直接从 Trace 读取。

若每层有 $m$ 个等长节点，每个用时 $t$，层间有一道必须等待所有节点的屏障，$P$ 个并发槽、$d$ 层的时间为 $dt\lceil m/P\rceil$。这是一个可以精确计算的特例，适合观察并行槽从 2 增至 3 时为何有时能减少整轮等待，有时却毫无变化。

**静态对照**　并行分支耗时由最长分支控制，最终核验仍要等待全部依赖。七节点图、屏障和串行协调者的对照见[3.4 调度实验](../04-MultiAgent/section.qmd#任务依赖图与协作计算图)。

### 行动选择与动态重规划

多来源研究往往边查边改计划。假设正在比较两地的电力结构，两条分支已分别取得发电量和分类定义。复核时发现一份统计包含自备电厂，另一份只统计上网电量。此时反复抓取原表没有帮助，应增加“取得同口径数据”节点，把依赖旧口径的占比比较标为待算。已经核对的发布日期和单位可以保留。

判断是否值得重规划，可以先问缺失的信息会改变哪项结论。如果只缺一个可替换来源，保留计划、换一个动作即可；如果比较目标或字段定义改变，就从受影响的节点向下游传播失效标记，再决定是否继续检索。

研究型 Agent 的计划还会随证据覆盖动态展开。Google 对 Gemini Deep Research 和 Deep Research Max [[13]](#ref-13) 的公开介绍展示了研究、分析与报告生成的任务，以及不同预算下的产品测试。该案例能支持对搜索覆盖和测试时计算的讨论。内部是否采用某个特定树搜索算法，需要独立的实现证据。

## 推理搜索与计算扩展

增加推理预算可以延长一次请求，也可以让系统尝试多条路径。两种做法能看到的状态和付出的代价各不相同。

### 模型内部推理与多候选生成

给定四个数，要求用四则运算得到 24。模型可以沿一条路径连续推演，也可以独立生成几份完整算式，交给精确计算器筛选。两种方式都使用同一组已知数字。若任务改成在陌生房间里找一件物品，继续推理可以提出更好的搜索地点，但只有执行观察动作才能获知抽屉里究竟有什么。这个区别决定了预算该用在多想一步、多生成一条候选，还是查询一次环境。

OpenAI 的 Reasoning tokens [[14]](#ref-14) 与 Gemini 的 Thinking Budget [[15]](#ref-15) 给单次请求内部的推理留出空间，接口暴露的统计粒度取决于服务。链式推理（CoT）描述沿一条推理序列推进；图中用它说明单路径拓扑，线上推理模型的内部过程通常无法逐节点观测。外部搜索则显式维护候选、评分或环境观测，控制程序能够决定下一个要扩展的状态。

如 @fig-agent-search-topology 所示，蓝色圆点代表候选状态，绿色为选中的状态。ToT [[16]](#ref-16) 在中间层就可以剪枝，LATS [[17]](#ref-17) 右侧的橙色虚线表示把轨迹回报传回祖先。

![四种计算拓扑。蓝点为候选，红叉为剪枝，虚线为价值回传。作者提供的教学示意。](images/search-topologies.png){#fig-agent-search-topology}

Best-of-N 对同一决策生成 $N$ 个候选，再选得分最高者。理想算例中，若每个候选独立且正确率为 $p$，并且验证器总能识别正确候选，则至少一个有效候选出现的概率是：

$$
1-\Pr(\text{全部失败})=1-(1-p)^N.
$$

这里有两个不同的问题。候选集合里有没有正确解，取决于生成器的覆盖率；集合中已有正确解时能否选中它，取决于选择器。若后者的条件成功率为 $q$，最终成功概率为 $q[1-(1-p)^N]$。当 $p=0.3,q=0.9$，四个候选的覆盖率为 76.0%，选对的概率为 68.4%。若多个候选沿用同一个错误前提，独立假设会高估增加样本的收益。

### ToT 与 LATS 搜索机制

Tree of Thoughts（ToT） [[16]](#ref-16) 把一次决策放在解题过程的中间。仍以 24 点为例，输入 $1,3,4,6$，第一步若选 $3/4$，剩下的状态为 $[1,6,3/4]$。接着选择 $1-3/4$，就能用 $6/(1/4)$ 收尾。如果第一步选择 $6+4$，只剩 $[1,3,10]$，枚举剩下两次运算就能判定这个分支无法得到 24。候选状态只需保存剩余数与对应表达式，后者用于回查是否恰好用过每个输入。

论文用模型提出或评价中间步骤。广度优先版本可写成 $S_{t+1}=\operatorname{TopW}_{s'\in \mathrm{Expand}(S_t)} V(s')$。评价函数 $V$ 估计继续求解的希望，宽度 $W$ 决定多少个状态能进入下一层。一个低分的正确中间式也可能被提前淘汰；最后仍应计算完整算式检查答案。

改变每层保留宽度，可以直接看到 ToT 广度优先搜索要评价多少个候选。宽度为 2 时，每层至多继续扩展两个状态，已经淘汰的分支不会再花下一层的预算。

搜索宽度与最终选对的关系在下一个实验中使用同一笔调用预算比较。

::: {.callout-note collapse="true"}
## 对照 ToT 论文的搜索结构

下图右侧是 ToT。矩形代表可继续扩展的中间思路，对照上文 24 点的两条分支，可以看到先评价中间状态再决定是否扩展的位置。

![Yao 等 [[16]](#ref-16)，ToT arXiv v2 Figure 1 原图。](images/tot.png)

[论文原址](https://arxiv.org/html/2305.10601v2#S1.F1)
:::

Language Agent Tree Search（LATS） [[17]](#ref-17) 把行动及其环境观测一并放进搜索树。以可回放的购物环境为例，正在找一件指定尺码的商品时，搜索关键词、打开候选商品页分别是行动；返回的列表和可选尺码是观测。某条路径价格合适但没有所需尺码，终局奖励就会降低该路径祖先的价值估计。后续迭代仍可探索另一条访问次数很少的路径。失败轨迹的反思还可为后续候选提供文字线索。

经典 UCT 选择规则可写成 $Q(s,a)+c\sqrt{\ln N(s)/N(s,a)}$，其中 $Q$ 为已有回报均值，$N$ 为访问次数，$c$ 调节探索强度；未访问的子节点优先尝试。一次迭代依次选点、扩展、评价并把回报传给祖先。ToT 的算术分支可以在纸上复制，LATS 的行动分支则需要可恢复的环境或可重放的操作。真实支付等有副作用的动作须留到选定行动并获准之后。

@fig-agent-lats 右侧把状态扩展接到环境，并把反思与反馈带入搜索。沿回箭头读，可以看到一次行动的结果怎样影响后来扩展的路径。

![LATS 论文图 2。右侧用环境反馈和反思扩展行动搜索。Zhou 等 [[17]](#ref-17)，arXiv v2。](images/lats.png){#fig-agent-lats}

### 搜索规模与自适应计算预算

设每个状态提出 $b$ 个候选，搜索深度为 $d$。满树除根外有 $\sum_{j=1}^d b^j$ 个节点；若每层仅保留 $w$ 个状态，生成节点数上界为 $b+(d-1)wb$。例如 $b=3,d=4,w=2$ 时，前者生成 120 个，后者至多 21 个。节点数不等于模型请求数：一次请求可以提出三个候选，三个环境操作却可能分别产生等待和费用。

一个有 12 次调用额度的求解器，可以先留 1 次做最终选择，用 3 次请求各生成一个方向，再按部分解的检查结果分配剩余 8 次。若前两步已得到可以精确验证的解，就提早停止；若所有候选都违反相同约束，继续对它们采样的价值很低，应改写分解方式。下方实验把生成和验证放进同一笔预算。默认总预算为 8 次，单候选正确率为 30%。教学模型中的强验证器在生成 4 个候选、保留 4 次验证调用时达到最高选对概率，约为 68.4%。生成第 5 个候选会把正确答案覆盖率从 76.0% 提高到 83.2%，但只剩 3 次验证，最终选对概率降到 65.1%。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="labs/chapter-labs.html#search" title="搜索预算与候选验证" width="100%" height="470" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

预算固定时，多生成一个候选就少一次可用于核验的调用。曲线把候选中存在正确答案和最终选中正确答案分开。选择能力的变化是显式教学函数，不能据此反推模型的真实验证能力。

## 反馈验证与长周期任务

Agent 收到工具结果后，还要判断结果是否满足任务目标、失败是否可以恢复，以及何时应当交付或停止。

### Verification 与 Reflection

以 OpenAI 的 Codex Harness Engineering [[18]](#ref-18) 所强调的可执行验证为背景，假设一个 Coding Agent 修正按日期排序的函数后，可以拿三种性质不同的反馈决定是否继续。类型检查验证返回类型，测试用例直接比较相邻日期是否有序，代码评价模型还可以指出“跨时区的日期可能无法比较”。前两项能在指定输入上复查；第三项给出的是值得检验的假设。把两个时区表示的同一时刻写成测试、运行并读到失败差异，才为下一次修改提供了环境证据。

Reflection 把失败和可能原因整理为下一轮的提示。Verification 则根据明确的验收条件判断产物是否通过。生成器和评价器即便使用不同提示，也可能共享相同误解。独立运行的测试、固定参照数据和用户验收分别能提供不同证据。

评价决定下一步是返工还是交付，分别对应 @fig-agent-evaluator 的反馈回路和出口。

![生成器根据评价继续修改；满足条件的输出直接交付。Anthropic [[1]](#ref-1) 的 Evaluator–Optimizer 原图。](images/evaluator.png){#fig-agent-evaluator width="75%"}

### Recovery 与 Termination

恢复动作取决于哪一项前提失效。测试环境暂时未启动，可以原样重试（Retry）；某数据源已下线，应换源（Alternative Action）；接口契约发生变化，则要重排实现与测试的依赖（Replan）。已经通过的中间结果可以推进下游（Continue），只有整个目标通过验收才能结束（Success）。

@fig-agent-recovery 的中间分支先按失败原因选择动作，再检查授权和剩余额度。右侧等待分支与下方终止分支分别保留不同的恢复条件。

![观测决定恢复方式，权限与预算决定所选动作能否执行。作者示意。](images/agent-recovery-decision.png){#fig-agent-recovery}

报告缺页沿换源分支处理，例如改读同版本附件。若附件也缺少对应字段，而且没有其他可核的来源，就在交付表保留该字段，标为「未核验」，并记录尝试过的版本和出处。需要用户授权时，记录待执行动作并进入等待状态；收到授权后应重新核对预算与环境。若额度耗尽且仍有可独立使用的产物，可以列明缺项后部分交付。若连最低验收标准也达不到，应明确失败并保留最后一条可复查的证据。如此一来，调用结束、任务暂停与完成交付各有清楚的含义。

### 长周期任务与可靠性

设一项任务必须依次完成 $L$ 步，每步独立通过的概率均为 $p$，一次走完整条路径的概率是 $p^L$。每步至多重试一次、两次错误也独立时，单步通过率变为 $1-(1-p)^2$，整条路径的通过率变为 $[1-(1-p)^2]^L$。例如 $p=0.95,L=20$，两种策略的完成概率约为 35.8% 和 95.1%。若错误源于相同的错误版本，原样重试通常仍会失败。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="labs/chapter-labs.html#reliability" title="长程可靠性与错误恢复" width="100%" height="470" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

原路径可能连续命中同一个坏链接。首次失败后再次失败的条件概率设为 80%，换等价来源和重规划分别设为 25% 与 8%。只有跨步骤独立时才按步数乘方，策略成本在下一节任务预算对照中单独计量。

重试也占预算。若每一步都到达，单步期望尝试次数为 $1+(1-p)$；若一旦失败便退出，第 $j$ 步能够开始的概率还要乘以前 $j-1$ 步的通过率。上线分析应同时看成功任务和提前退出的任务，后者可能恰恰因为总成本较低而拉低均值。

Anthropic 在长周期开发中观察到 [[19]](#ref-19)，Sonnet 4.5 有时会在接近上下文限制时提前收尾，因此实验 Harness 主动重置上下文。换用 Opus 4.5 后，作者移除了这项主动 Reset，连续运行时仍依赖 SDK 的自动 Compaction。具体结果说明了控制组件的收益取决于模型行为、任务和验证成本。任务长度也会改变判断条件，METR 的时间跨度评测 [[20]](#ref-20) 以人类完成任务的时间和模型成功概率建立关联，其读数对应所用的软件及推理任务分布。

## 多模态与环境交互

视觉观测、音视频生成和物理预测都可以进入 Agent 的决策循环。下面分别追踪三种任务中的输入、行动和反馈。

### Computer-use Agent

在浏览器里按发布日期筛选文档时，模型看到的是当前窗口的截图。它需要先判断哪个区域是日期输入框，再把“选择起始日期”定位为可执行的点击或输入，这个从语义目标到屏幕元素或坐标的过程称为 GUI grounding。Gemini Computer Use [[21]](#ref-21) 展示了这类交互。客户端把动作映射到当前视口执行，再返回新截图和页面信息。下一轮应先确认日期选择器确实出现，再填写区间；弹窗遮挡、布局变化和加载延迟都会改变下一步选择。

如 @fig-agent-computer-use 所示，客户端执行模型返回的操作，再把更新后的画面送回。连续两次模型请求之间，浏览器状态已经发生了变化。

![Gemini 2.5 Computer Use 的模型与客户端交互流程。Google DeepMind [[21]](#ref-21) 原图。](images/gemini.webp){#fig-agent-computer-use}

同一坐标在页面滚动后可能对应另一元素。将动作与产生它的观测关联，可以在页面已切换时先重新观察。视觉编码、模型生成动作、浏览器等待和截图传输分别占用不同资源，延迟也应分开记录。

### 同一个画图任务的三种执行路径

把一次 Agent 循环画成时序图，标明失败观测怎样回到下一轮决策，再交付可编辑源图和预览。这个任务可以用桌面 GUI 完成。OpenAI 介绍的 Codex 桌面操作通过观察、点击和输入与应用交互 [[24]](#ref-24)。模型看到当前画布后可以选中失败箭头，Harness 执行拖动，再以新截图确认箭头是否接到了目标节点。

同一个目标也可以通过直接修改文件或调用结构化工具完成。沿 @fig-agent-app-execution-paths 的实线看模型提议怎样到达应用，再沿同一行的虚线观看模型获得的反馈。修改 `.drawio` XML 时，日志和目标 ID 让编辑可追踪。调用 `@drawio` 时，本例提交带有节点和边的 XML，工具返回可编辑图。三条路径都要检查保存后的产物。截图能验证箭头在画面中是否清楚，源图则能验证它究竟连接了哪两个节点。[3.3 的出图验收](../03-AgentApplications/section.html#绘图案例从失败观测到交付)

![画图任务的三种执行路径。实线传递动作，虚线回传新观测。](images/app-execution-paths.png){#fig-agent-app-execution-paths}

### 多模态生成 Agent

制作一段带旁白的教学视频时，LLM可以先拆出镜头脚本和解说词。Video DiT 根据分镜经过多次去噪生成视频片段，Audio Model 合成旁白；台词确定后，两支可以并发。VLM 再抽取关键帧，检查物体是否出现、镜头顺序是否符合脚本，程序则直接对齐音轨和时间戳。

视频与音频可以并行生成，但关键帧评价必须等待对应镜头生成。@fig-agent-generation 的左支由 Video DiT 向 VLM 传递关键帧，右支将音轨交给检查程序。同步校验汇合两侧结果，未通过时把问题定位交回决策模型，只重新生成受影响的镜头或音轨。

![多模态生成中的选择、执行与评价。各生成分支由任务依赖决定。](images/multimodal-generation.png){#fig-agent-generation width="75%"}

如果旁白比镜头长两秒，先调整语速或重新生成这一句，视频可以复用。如果关键帧中的对象与脚本冲突，就仅重做对应的镜头，再重新评价成片。一次看似简单的“修改”由此可能触发一轮语言推理、若干次视觉编码，或一整段扩散去噪。

### World Model 与预测式决策

机器人要把托盘上的杯子移入盒中。仅从当前画面定位杯柄，还不能判断从哪个方向抓取更稳。给定当前观测和候选动作序列，世界模型可以预测杯子的位置、姿态或后续画面；规划器据此比较不同抓取方向的成功概率和碰撞风险。Cosmos [[22]](#ref-22) 等世界基础模型提供物理场景预测的技术背景。

写成一步预测即 $\hat s_{t+1}\sim p_\phi(\cdot\mid s_t,a_t)$。规划器可滚动预测几步，但只执行选中序列的第一个动作。随后用相机和传感器检查杯子是否滑动，以新观测为起点重新预测。预测跨度越长，候选比较得到的信息越多，模型误差也会沿预测路径累积。真实观测决定是否继续抓取、换一个姿态或停止。

## Agent 任务级计算

决策一旦落实为动作，就会改变请求数量、计算路径和资源占用。下面从实测时间轴走到成本映射，再用预算仿真解释任务何时提前结束。

### 执行轨迹与异构计算负载

一个任务可能交替占用推理设备、外部服务、CPU 沙箱和其他模型。等待 API 时，模型服务可以处理别的请求，但任务仍需保留恢复所需的状态。@fig-agent-workload 的示意图分开画了活动负载与持久任务状态，区段长度保留草图比例。任务级时延和资源量由实际事件与测量口径决定。

@fig-agent-workload 的横轴表示任务墙钟时间。彩色条带表示各执行阶段，底部连续条带表示任务状态在阶段间仍需保留。

![异构 Agent 计算时间轴。Prefill、Decode、工具、沙箱与视觉任务分泳道展示，持久任务状态贯穿其间。](images/agent-workload-timeline.png){#fig-agent-workload}

一条可用的事件至少记录操作类型、开始和结束时间、父依赖及调用 ID。若可获得模型服务器遥测，再补 Prefill、Decode、缓存命中和输入输出 token。外部 API 只提供整次请求时长时，以完整 span 表示。对串行任务，

$$
T_{\mathrm{task}}=T_{\mathrm{model}}+T_{\mathrm{tool}}+
 T_{\mathrm{harness}}+T_{\mathrm{wait}}.
$$

有并行、限流或人工等待的任务按实际依赖与排队估计关键路径。本节的 [缺页执行日志](labs/agent-report-trace.json) 来自实际运行的本地报告测试环境，用单调时钟记录 Context 组装、策略、工具和验证的起止时间。它提供可回查的 span 和事件顺序。这条本地轨迹记录策略函数的运行时间，Prefill 与 Decode 只出现在前面的系统示意图中。对照 AgentSysBench [[4]](#ref-4)，论文图 3 给十种应用的任务时延分布，图 4 给组件耗时，图 5 给 token 分解，图 6 给缓存、沙箱工作集和持久状态规模。其图 4 的测量中，十种应用约半数的关键路径主要耗在非 LLM 组件。

设串行任务中模型占原任务时延的比例为 $f$，仅对模型部分加速 $s$ 倍。在工作量、路径和其他时延保持不变时，任务加速为：

$$
S_{\mathrm{task}}=\frac{T_{\mathrm{old}}}{T_{\mathrm{new}}}
=\frac{1}{(1-f)+f/s}.
$$

当 $f=0.6,s=3$ 时，任务加速约为 1.67 倍。即使模型时长趋近于零，加速上限也只有 $1/(1-0.6)=2.5$ 倍。若工具和模型本来就重叠，一项加速还可能移动关键路径，应用上式前先核对拓扑。

如 @fig-agent-benchmark 所示，每根堆叠柱表示一种应用，颜色区分关键路径上的组件耗时占比。不同应用的瓶颈会在模型、搜索、浏览器和沙箱之间移动。

![十类应用端到端时间的组件分解。公开实测，Chang 等 [[4]](#ref-4)，AgentSysBench 图 4。](images/agentsysbench.png){#fig-agent-benchmark}

下面的时间轴直接读取本地三轮日志的起止时间。间隙包括未单独计时的历史处理和记录操作。移动指针或用方向键选择一个事件，可以对照执行阶段、持续时间和所在轮次。该轨迹在 CPU 上运行，策略节点执行确定性的本地函数。

**实测轨迹 · 本地确定性程序**　[打开三轮执行时间轴](labs/decision-curves.html#trace)。记录包括两次工具动作和最终提交。它展示本地程序阶段时延，可以独立打开逐项查看。

### 模型与任务级计算成本

同一任务开销先按模型调用、工具等待与验证拆账，再按全书参考模型规格 [[23]](#ref-23) 核算每项开销。缓存状态、Attention 和 Prefill 算量统一见[3.2 参考模型计算](../02-ContextEngineering/section.qmd#参考模型计算分析)。

要知道一次额外决策值多少钱，需要把模型调用与外部行动放在同一单位下相加。若采用货币，$n_i,h_i,y_i$ 分别是第 $i$ 次请求的输入、实际命中缓存的输入和输出 token 数。$p_u,p_h,p_y$ 是每 token 未命中输入、命中输入及输出的单价。

$$
C_{\mathrm{task}}=\sum_{i=1}^{N_{\mathrm{request}}} C_{\mathrm{model}}(n_i,h_i,y_i)+C_{\mathrm{external}},\qquad
C_{\mathrm{model}}=p_u(n_i-h_i)+p_h h_i+p_y y_i .
$$

例如按假设的每百万 token 单价 2、0.5、8 元计，一次增加的决策读取 4,000 个 token，其中 3,000 命中，生成 200 个，模型成本为 0.0051 元。若该动作还调用一次定价 0.01 元的检索，增量为 0.0151 元；若检索结果进入下一轮，还要把下一轮增长的输入计入。并发分支可能缩短等待，但每个实际发出的请求仍分别计费。工具等待本身只有在占用计费资源时才折成费用。

一次工具读取造成的新增输入需要在下一轮单独记账。对并行任务，要用事件依赖计算端到端时延，并把实际发送的请求逐笔计入计算与费用。

### Agent 决策预算与仿真实验

**实验 3.1-3　任务预算与执行路径**　`离散事件仿真`。两种视图使用同一报告快照和模型调用上限。通过率视图每组运行 24 个合成规则任务，成本将每次模型调用计 100 单位、每次工具调用计 250 单位。切换到「单次轨迹」观察预算用完的位置。选择「silent」会读到带旧版本号的原文，但环境没有给过期标签。最终验收对所有组相同，独立核对是执行过程中的额外动作。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="labs/chapter-labs.html#budget" title="任务预算与执行路径" width="100%" height="520" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

默认核验两个字段，调用预算为 8 次，核验与恢复组通过 24/24 个任务，每次成功成本约 1,508.3 单位。降到 5 次时，该组没有任务能走完验收。没有恢复动作的最短路径也要 6 次调用，分别用于规划、逐字段选择和核对，以及提交。切换到「单次轨迹」后，首个旧版结果没有过期标签。独立核验从版本和来源发现不匹配，再触发同版取证。

:::::: {.callout-note collapse="true"}
## 补充实验 · 带显式过期标志的朴素贝叶斯仿真

这套仿真按简单、中等、长三档各生成 240 个任务，工具直接暴露过期标志。它沿用逐请求的词法成本，表中结果与主实验的 24 个规则任务各自计量。

在同一批任务上分别运行四种 Harness。两种有限动作策略采用多项式朴素贝叶斯对合成工具观测做路线排序，`NB-small` 使用较小的训练集，`NB-expanded` 加入更多观测词。朴素贝叶斯按路线标签 $c$ 的条件词频评分，固定等先验，采用加一平滑。它们只负责有限动作空间的选择。报告环境、验收规则和每个任务的干扰在组间配对。

| 组 | 架构 | 仿真实现 |
| --- | --- | --- |
| A | Model + Tool Loop | 首选路线，原始历史随步骤累积 |
| B | A + Context 与 Memory 管理 | 限制注入的历史，记住尝试过的路线并回退到其他候选 |
| C | B + 显式 Planner | 启动时登记计划，为无区分信息的观测设定确定性的候选顺序 |
| D | C + 独立 Verifier 与 Recovery | 识别过期证据，重新取证并逐字段增加独立检查 |

固定随机种子 410，简单、中等、长任务各 240 个，分别包含 1、2、4 个待核验字段。每字段抽取正确路线、观测短语和过期状态。三种预算独立扫描模型调用数、工具调用数、词法单位，其余上限保持固定。模型请求和工具调用都在动作前扣配额，终止后的已花费资源仍计入均值。仿真成本单位为 $n_{\mathrm{in}}+3n_{\mathrm{out}}+250n_{\mathrm{tool}}$。延迟为 $\sum_i(30+0.07n_{\mathrm{in},i}+1.2n_{\mathrm{out},i})+\sum_j d_{\mathrm{tool},j}$ 毫秒，系数来自脚本设定，不是报价或性能测量。

D 组处理两个字段时，最短路径需要 6 次模型调用：规划 1 次，每个字段选择路线、独立检查各 1 次，最后提交 1 次。5 次预算下，即便每一步都选对，也无法走到终点。在这组中等合成任务中，NB-expanded 的 B 组通过率为 58.3%，D 组为 0%；放宽至 12 次，分别为 63.3% 和 100%。这里的 100% 取决于合成环境总有正确路线，以及过期证据总可重新获取。

任务提前失败也会拉低平均成本。用每个成功任务的成本（Cost per Success）衡量整批执行换来一次成功所花的资源。

$$
C_{\mathrm{success}} =
\frac{\sum_{i=1}^{N} C_i}{\sum_{i=1}^{N} \mathbf{1}[\mathrm{success}_i]}
$$

分子计入所有尝试的成本，包括失败任务；分母只计成功数。全批没有成功时该指标不可用。在同一批任务中，关闭备选路线记忆虽然把平均成本降到了约 2,911，但将通过率也降到了 34.6%，折合每个成功任务约 8,418 个成本单位，高于完整配置的约 6,303。

要区分是哪项机制改变了结果，在相同的 240 个中等任务、同一策略和 12 次调用预算下，从完整配置出发，每次只关闭一个开关。最终验收规则对所有组相同。

| 条件 | 任务通过率 | 平均成本单位 |
| --- | ---: | ---: |
| 完整配置 | 100.0% | 6,303 |
| 关闭历史截短 | 100.0% | 6,476 |
| 关闭备选路线记忆 | 34.6% | 2,911 |
| 关闭显式规划 | 100.0% | 5,480 |
| 关闭逐字段核验调用 | 100.0% | 4,819 |
| 关闭过期恢复 | 63.3% | 4,707 |

关闭独立核验调用仍可通过全部任务，因为这个环境显式返回过期标志，恢复逻辑可以直接利用它。关闭恢复后，核验本身无法取得新证据，通过率降至 63.3%。同样，关闭历史截短主要增加输入成本。消融估计的是其余模块都开启时该模块的边际作用；两种朴素贝叶斯策略只负责有限路线选择，这些结果用于解释控制策略与预算。

[早期执行台](labs/agent-lab.html?view=execution) · [仿真源码](labs/agent-lab.py) · [单模块消融 CSV](labs/agent-ablation.csv) · [早期成本前沿](labs/decision-curves.html#pareto) · [工具定义开销](labs/decision-curves.html#tools)

::::::

## 总结与思考

一次推理可以提出下一步行动，行动的结果却要到环境中才能取得。Agent 把两者接成循环，读者可以沿每一轮追问三个问题：模型看到了什么，谁决定下一步，什么证据足以停止。固定工作流、树搜索和反馈恢复分别改变了这三个问题的答案，也改变了任务的执行路径。

比较两条路径，需要把成功率和代价放在一起看。多查一个来源可能纠正错误，也可能耗尽交付预算；多开一个并行分支可能缩短关键路径，却增加总调用量。3.2 将深入当前决策所需的知识、上下文与记忆，3.3 再讨论如何用 Harness 可靠地组织这些行动。多任务部署、调度与资源管理留到第 14 章。

## 参考与引用

1. []{#ref-1}**工程文章** Anthropic，[Building Effective Agents](https://www.anthropic.com/research/building-effective-agents)，Anthropic Engineering，2024
2. []{#ref-2}**工程文章** Anthropic，[Scaling Managed Agents with stable interfaces](https://www.anthropic.com/research/managed-agents)，Anthropic Engineering，2026
3. []{#ref-3}**工程文章** Michael Bolin，[Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/#model-inference)，OpenAI Engineering，2026
4. []{#ref-4}**技术报告** Chaokun Chang 等，[From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems](https://arxiv.org/html/2608.15127#S4.SS3)，arXiv:2608.15127v1，2026
5. []{#ref-5}**工程文章** Anthropic，[The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)，Anthropic Engineering，2026
6. []{#ref-6}**协议规范** Model Context Protocol，[Server Features: Tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)，2025-11-25 版
7. []{#ref-7}**工程文章** Anthropic，[Code Execution with MCP: Building More Efficient Agents](https://www.anthropic.com/research/code-execution-with-mcp)，Anthropic Engineering，2025
8. []{#ref-8}**工程文章** Anthropic，[Introducing Advanced Tool Use on the Claude Developer Platform](https://www.anthropic.com/research/advanced-tool-use)，Anthropic Engineering，2025
9. []{#ref-9}**工程文章** Anthropic，[Equipping Agents for the Real World with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)，Anthropic Engineering，2025
10. []{#ref-10}**架构文档** Google Cloud，[Choose a Design Pattern for Your Agentic AI System](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)
11. []{#ref-11}**原始论文** Shunyu Yao 等，[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)，ICLR 2023，arXiv:2210.03629
12. []{#ref-12}**原始论文** Sehoon Kim 等，[An LLM Compiler for Parallel Function Calling](https://arxiv.org/html/2312.04511#S3)，ICML 2024，arXiv:2312.04511
13. []{#ref-13}**技术文章** Google，[Introducing Deep Research and Deep Research Max](https://blog.google/innovation-and-ai/models-and-research/gemini-models/next-Generation-gemini-deep-research/)，Google，2026
14. []{#ref-14}**接口文档** OpenAI，[Reasoning Models](https://platform.openai.com/docs/guides/reasoning)
15. []{#ref-15}**接口文档** Google，[Gemini Thinking](https://ai.google.dev/gemini-api/docs/thinking)
16. []{#ref-16}**原始论文** Shunyu Yao 等，[Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601v2)，NeurIPS 2023，arXiv:2305.10601v2
17. []{#ref-17}**原始论文** Andy Zhou 等，[Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models](https://arxiv.org/abs/2310.04406v2)，ICML 2024，arXiv:2310.04406v2
18. []{#ref-18}**工程文章** Ryan Lopopolo，[Harness Engineering: Leveraging Codex in an Agent-First World](https://openai.com/index/harness-engineering/)，OpenAI Engineering，2026
19. []{#ref-19}**工程文章** Prithvi Rajasekaran，[Harness design for long-running apps](https://www.anthropic.com/research/harness-design-long-running-apps)，Anthropic Engineering，2026
20. []{#ref-20}**技术报告** METR，[Measuring AI Ability to Complete Long Software Tasks](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)，2025
21. []{#ref-21}**工程文章** Google DeepMind，[Introducing the Gemini 2.5 Computer Use Model](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-computer-use-model/)，Google，2025
22. []{#ref-22}**官方文档** NVIDIA，[NVIDIA Cosmos World Foundation Models](https://www.nvidia.com/en-us/ai/cosmos/)
23. []{#ref-23}**项目规范** LLMSys，[LLMSys 贯穿参考模型技术规格](../../../model-spec.md)，配置版本 1.2

24. []{#ref-24}**产品文章** OpenAI，[Codex for (almost) everything](https://openai.com/index/codex-for-almost-everything/)，2026
