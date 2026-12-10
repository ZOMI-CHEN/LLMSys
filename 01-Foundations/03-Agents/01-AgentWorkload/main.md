<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.1 Agent 循环与决策

三份模型技术报告需要合成一张规格对照表。第一份已经核验，第二份报告的第 12 页却打不开，工具返回了 `PAGE_MISSING`。如果下一步只是重试，Agent 可能反复读取同一份残缺文件。如果拿搜索摘要里的数字填表，又可能把旧版本的总参数量误填为新版本的激活参数量。合格的交付需要为每个数值保留出处、版本、字段定义和单位。确认官方未披露的字段可以写「未披露」，找不到足够证据的字段应标记为「证据缺失」。

缺页把一次看似普通的模型问答变成了有状态的系统任务。下一步需要根据新观测调整，工具结果需要经过核验，已经核验过的工作应当保留。本节沿着这个任务，依次看模型如何提出动作，Harness 如何安排动作与状态更新，以及这些决策怎样改变任务级计算、时延和成本。

## Agent 架构与计算闭环

Workflow 预先确定主要控制路径，可以在节点内调用模型，也可以让程序按观测值选分支。Agent 把部分路径选择交给模型，下一步可以随环境反馈改变。实际应用常把两者组合起来，例如让模型选择补查途径，同时由程序强制执行证据验收、权限检查和停止条件。Anthropic 的 Augmented LLM 和 Autonomous Agent [[1]](#ref-1) 两张图分别给出了能力入口与最小循环。

### 架构分层与控制权

@fig-agent-architecture 在同一架构中放置目标与技能、记忆、会话、推理和执行。沿图从 Context 穿过 Model Inference 和 Action Control，能看到动作如何离开模型。沿下方反馈线回到信息层，则能看到执行结果怎样进入后续决策。结果出口同时容纳交付产物与下一轮所需的信息，在实现中由控制层分别提交和调度。

![LLMSys Agent 参考架构。三条执行路径汇入观测和验证，反馈返回信息层，由 Harness 组织后续请求。](images/agent-reference-architecture.png){#fig-agent-architecture}

架构从请求装配开始，到动作提交和观测回写结束。四层各自管理的信息与权限如下。

| 层次 | 组成 | 在核验任务中的职责 |
| --- | --- | --- |
| 信息层 | Instructions、Context、Memory、Knowledge、Session | 载入验收规则，保存证据和事件，装配当前请求 |
| 模型层 | Dense 或 MoE 模型，可包含视觉输入和内部推理能力 | 理解缺页观测，提出查询、核对或结束建议 |
| 控制层 | Harness、Planner、Verifier、Budget | 决定哪些动作可执行，安排依赖和验证，提交任务状态 |
| 执行层 | Function、MCP、Code Runtime、GUI、Sandbox | 读取报告、查询附件、执行代码或观察外部界面 |

Dense 与 MoE 描述模型结构，VLM 描述模型可接受的模态，Reasoning Model 描述推理能力或接口。这几类属性可以同时出现在同一个模型中。Harness 也横跨多个层次，既可以负责装配 Context，也可以管理工具、持久状态和结果交付。Claude Managed Agents [[2]](#ref-2) 给出了一个公开实例，会话保存可追加的事件流，Harness 读写事件并调度模型和工具，Sandbox 承担代码执行。三者通过接口协作，因而可在不同时间被重建或替换。

设任务目标和约束为 $g$，由 Harness 持有的任务状态为 $s_t$，环境状态为 $e_t$，最新观测为 $o_t$，剩余预算为 $b_t$。一次串行决策包括装配、提案和动作校验。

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

@fig-agent-managed 显示了这一工程实现中的五个接口角色。图中央的 Harness 连接会话事件、工具、沙箱和编排服务，便于对照上面的参考架构，识别哪些状态和执行职责能够独立管理。

![Claude Managed Agents 架构。来源为 Anthropic《Scaling Managed Agents》原图。](images/anthropic-managed-agents.png){#fig-agent-managed width=64%}

### 逐轮模型调用与环境反馈

@fig-agent-sequence 给出缺页案例。模型输出 `read_page` 调用，Harness 执行它并将 `PAGE_MISSING` 回填。模型看到第二轮上下文才改选 `search_report`。第三轮拿到同版本附件的候选证据，接着进入独立核验。图中的箭头分属两条接口，模型负责提出结构化动作，Harness 负责实际执行和结果关联。

![原报告缺页触发的三轮模型输入。每一轮的工具观测经 Harness 回到下一次请求。](images/agent-missing-page-sequence.png){#fig-agent-sequence}

Codex CLI 的公开请求样例 [[3]](#ref-3) 展示了 CLI 如何把角色、说明、工具定义和历史输入装配到 Responses API。模型返回的 `function_call` 与运行时回填的 `function_call_output` 通过同一个 `call_id` 关联。历史按顺序追加时，旧请求可成为新请求的精确前缀。压缩可能缩短后续输入，还可能改写发生变化位置之后的前缀。评估这项选择，需要同时看新输入长度、实际缓存命中量，以及原始证据能否按需回查。

设第 $i$ 轮输入为 $n_i$ 个 Token，服务端实际命中的输入为 $h_i$，输出为 $y_i$。服务端仍需处理的未命中输入位置合计为 $\sum_i(n_i-h_i)$，输出总量为 $\sum_i y_i$。这是计量口径。Attention 的实际 FLOP 还取决于每个新位置可见的历史长度、执行方式和架构。理论可复用前缀只能为 $h_i$ 提供上界，还要考虑缓存查找、淘汰、请求路由和服务端使用的分块粒度。

本节的 [三轮 JSON 日志](images/agent-report-trace.json) 由本地程序实际运行生成。策略和报告来自固定测试夹具。计数采用脚本的词法单位，便于离线复算。供应商 Token 和缓存命中遥测在日志中保留为缺失，生产接口示例见上引 Codex 文章。

| 请求 | 新进入当前请求的信息 | 输入词法单位 | 输出词法单位 | 可复用前缀 | 下一动作 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | 目标、说明和工具定义 | 273 | 59 | 0 | 读取报告 B 第 12 页 |
| 2 | 调用记录与 `PAGE_MISSING` 回执 | 382 | 64 | 273 | 查询 v2 附件 |
| 3 | 查询调用记录与带出处的候选值 | 565 | 67 | 382 | 提交候选证据，由独立规则核验 |

### 状态生命周期

@fig-agent-state 把同一个任务画成跨两个 Session 的执行。随着观测进入，Context 按轮增长，必要时可重组或压缩。日志的两个区间表示各自的事件产生期，已持久化的历史可以在后续按需读取。任务文件和跨会话记忆跨越暂停区间。图里的 KV Cache 在暂停时被驱逐，这是示例采用的策略。恢复时引擎需要重新处理未命中的前缀。

![Agent 状态生命周期。会话日志、模型输入、推理缓存、产物和记忆的保留时间各不相同。](images/agent-state-lifecycle.png){#fig-agent-state}

AgentSysBench [[4]](#ref-4) 将这类资源分为三组。**Performance State** 可重建，例如 KV Cache，驱逐的代价主要表现为恢复时的重算。**Correctness State** 承载执行语义，例如已提交证据、去重记录、沙箱中文件与外部提交回执，丢失后可能重复动作或改变结果。**Active Working Set** 是执行期间的临时空间，例如编译和测试的内存峰值，应按活动阶段配置容量。对报告核验，暂停时可保留原文定位和任务检查点，工具进程的临时内存按需重新分配。Anthropic 的 Memory 文章 [[5]](#ref-5) 进一步区分 transcript、memory notes、可注入的上下文和跨会话记忆组织，写入、召回及 Dreaming 留到 4.2 展开。

## 工具增强与自主执行

工具把模型的动作建议变成可以校验、记录和路由的请求。@fig-agent-tools 原图从动作表达、连接、发现、执行到能力复用排列了五种机制。箭头展示能力如何逐层扩展，一次运行可以同时使用其中多种机制。

![Agent 工具机制的能力扩展。五项机制对应结构化动作、标准接入、按需发现、程序化执行和能力复用。](images/agent-tool-capabilities.png){#fig-agent-tools}

### 从结构化调用到按需发现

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

第一次调用的回填项将缺页和动作 ID 一起交回模型。字符串形式的 `output` 中封装了结构化错误，运行时可以直接依据错误类型选择预设分支。

~~~json
{
  "type": "function_call_output",
  "call_id": "call_1",
  "output": "{\"page\":12,\"status\":\"PAGE_MISSING\"}"
}
~~~

接入 MCP [[6]](#ref-6) 时，客户端通过 `tools/list` 获取服务端工具名与 `inputSchema`，通过 `tools/call` 提交工具名和参数。Anthropic 的 MCP 实现分析 [[7]](#ref-7) 区分了协议端的发现和模型上下文中的工具装配。客户端可以知道工具全集，当前模型请求只携带任务相关的定义。构造上下文时若频繁重排已载入的定义，还会影响前缀复用。集中登记能力，并保持已进入前缀的定义顺序，有助于把两项优化同时做对。

Anthropic 用一个 200K Context 的案例 [[8]](#ref-8) 说明开销。全量工具加载保留 122.8K Token 空间，按需发现保留 191.3K。以 $200\mathrm K$ 为分母，保留比例分别是 $61.40\%$ 和 $95.65\%$，已用空间相差约 $68.5\mathrm K$ Token。工具库规模、匹配命中率和需要装配的定义长度会改变结果。若相关工具很少或发现本身需要额外模型往返，节约的上下文可能不足以抵消新增时延。

@fig-agent-tool-search 把同一配置的工具定义和剩余空间画在同一个 200K 标尺上。对照两条横条里的 MCP 工具定义部分，就能看出主要差异来自哪里。

![全量加载与 Tool Search 的上下文占用。来源为 Anthropic《Introducing Advanced Tool Use》原图。](images/anthropic-tool-search-context.png){#fig-agent-tool-search}

### 程序化执行与能力复用

依次核对三份报告时，可以让模型分别选择读取、筛选、计算比例和合并。另一种执行方式是让模型交给代码运行时一个限定范围的函数，函数内部并发读取互不依赖的报告，按统一口径筛选字段，最后返回少量候选证据及来源。若 $m$ 次工具调用的中间结果分别有 $r_i$ 个 Token，逐次让模型读取会送入至多 $\sum_i r_i$ 个新增结果 Token。运行时过滤后若只回传长度为 $r_\star$ 的摘要和证据索引，送入模型的数据减少 $\sum_i r_i-r_\star$，工具调用量仍可保持 $m$。公式只计新增工具结果，历史重传和缓存另算。

程序化调用 [[8]](#ref-8) 还把确定性的控制逻辑留在代码内。例如按版本号过滤和统一十亿参数单位直接写入程序，是否接受来源不明的附件仍交给验收规则。Skills 可以封装 [[9]](#ref-9) 核验约定、字段映射表和可执行脚本，由 Harness 在需要时加载相应内容。

## 任务规划与动态重规划

规划的价值首先体现在依赖关系上。报告 A、B、C 可以并行查证，表格和涉及 B 的比较项必须等已验收的 B 字段。假如报告 B 缺页，受影响的是 B 的证据分支及其下游结果，A 和 C 已通过的证据可以复用。

### 三种执行方式

Google Cloud 的架构模式 [[10]](#ref-10) 提供了工作流与单 Agent 的拓扑对照。从缺页观测开始计数，可以把三种方式放在同一验收口径下比较。差别发生在谁选择后续动作，以及系统是否维护可单独更新的计划。

| 执行方式 | 缺页后的控制权 | 报告 B 的处理 |
| --- | --- | --- |
| 固定 Workflow | 预设规则选择下一节点 | 查预设镜像，仍缺页就生成缺失标记 |
| ReAct | 模型依据最新观测逐步选动作 | 先搜索同版附件，再决定读取或交叉验证 |
| Plan-and-Execute | Planner 修改尚未完成的节点与依赖 | 将读原页改为查勘误和核对来源，并重算受影响的比较项 |

@fig-agent-react 是 ReAct 论文 [[11]](#ref-11) 图 1。上半部分比较 HotpotQA 的四条轨迹，右栏依次列出 Thought、Action 和 Observation，检索结果改变了下一次查询。下半部分的 ALFWorld 轨迹则展示如何根据环境反馈修正动作。报告缺页案例沿用同一思路，让新观测决定下一步查什么。

![ReAct 论文图 1。上为 HotpotQA 提示策略对照，下为 ALFWorld 环境交互对照。来源为 Yao 等，ICLR 2023。](images/react-paper-figure-1.png){#fig-agent-react}

显式计划则把子任务、依赖和当前结果写成可调度对象。LLMCompiler 的 Planner [[12]](#ref-12) 生成函数调用及其依赖，任务获取单元在依赖满足后交给 Executor，Joiner 可决定是否触发新一轮规划。在报告例子里，如果仅换取证地址，替换 B 节点即可。如果复核发现「激活参数」口径改变，还要撤销依赖旧定义的比较项并重新验收。

### 计划更新、并行与测试时预算

对固定有向无环图，设节点 $v$ 的执行时长为 $d_v$，前驱节点集合为 $\operatorname{pred}(v)$。在执行资源充足、任务就绪即可启动的情况下，按以下递推计算最早完成时间。

$$
F(v)=d_v+\max_{u\in\operatorname{pred}(v)} F(u),\qquad
T_{\mathrm{critical}}=\max_{v\in V}F(v).
$$

空前驱的最大值取零。若三份报告各需 3、8、5 秒，最终汇总用 2 秒，串行需要 18 秒，分支完全并发时需 10 秒。若替代路径使 B 分支从 8 秒增长至 12 秒，新的关键路径为 14 秒。现实中的模型并发限额、运行时排队和人工批准可能增加等待，可把它们加入事件图或直接从 Trace 读取。

研究型 Agent 的计划还会随证据覆盖动态展开。Google 对 Gemini Deep Research 和 Deep Research Max [[13]](#ref-13) 的公开介绍展示了研究、分析与报告生成的任务，以及不同预算下的产品测试。该案例能支持对搜索覆盖和测试时计算的讨论。内部是否采用某个特定树搜索算法，需要独立的实现证据。

## 推理搜索与计算扩展

Agent 的推理预算可以花在一次模型调用内部，也可以花在多个可观察的动作之间。报告缺页后，增加内部推理预算可能改善候选查询，增加外部调用则能实际取得新证据。两者消耗不同的资源，成功条件也不同。

| 决策方式 | 预算所在位置 | 报告任务中的例子 |
| --- | --- | --- |
| 模型内部推理 | 一次调用的 Reasoning Tokens [[14]](#ref-14) 或 Thinking Budget [[15]](#ref-15) | 判断同名字段是否适用 |
| 外部逐步决策 | 推理、动作和观测组成的循环 | 查到附件目录后再决定读哪一页 |
| 多候选搜索 | 候选生成、评价、扩展与可能的环境交互 | 给不同查询路线分配候选数，再按证据评分 |
| 程序化决策 | 运行时代码中的循环、分支与依赖 | 过滤不匹配的版本并合并多路结果 |

### 候选规模与验证开销

Best-of-N 对同一决策生成 $N$ 个候选，再选得分最高者。理想算例中，若每个候选独立且正确率为 $p$，并且验证器总能识别正确候选，则至少一个有效候选出现的概率是：

$$
1-\Pr(\text{全部失败})=1-(1-p)^N.
$$

若 $p=0.3$，把候选数从 1 提至 4，概率由 30% 增至约 76.0%。这是理想上界例子中的覆盖率。多个查询往往共享错误来源，验证器也可能误选，因此工程实验需记录候选相关性及证据的误接受率。对于平均分支数 $b>1$、深度 $d$ 的满树，除根外需评估 $\sum_{j=1}^{d} b^j=(b^{d+1}-b)/(b-1)$ 个节点。若每层只保留 $w$ 个状态、各扩展 $b$ 个候选，深度 $d$ 的扩展上界降到 $b+(d-1)wb$。例如 $b=3,d=4,w=2$ 时，两者上界分别为 120 和 21 个候选。

ToT 在中间推理状态上生成和评价候选 [[16]](#ref-16)，并可配合广度优先或深度优先搜索。LATS 把环境反馈纳入行动状态 [[17]](#ref-17)，用树搜索在选点、扩展、评价和回传之间迭代。在线工具费用和不可逆写操作使任意分支回放不总是可行。对只读报告核验，可以预先评价多条查询路径，再为候选分配实际工具预算。对带副作用的动作，应先校验授权与环境状态，再执行获准的动作。

## 反馈验证与长周期任务

工具返回成功码只表示调用完成。报告 B 的数值仍可能属于另一版，或来自字段定义不同的表。验证器应消费可回读证据，分别检查来源、版本、字段、单位和数值，并返回错误原因。框架可以自动验证格式或执行测试，把仍有歧义的部分交给独立的模型或人工判断。

### 恢复边界与停止条件

@fig-agent-recovery 保留四条恢复路线。暂态错误适合在预算内重试。缺页适合切换证据来源。判断依据改变时要重规划。结果有效时继续下游任务或进入完成检查。对可写工具，Harness 应在执行前检查权限与预算，执行后将动作回执和检查点一起关联。

![环境观测驱动的恢复与终止。重试、替代路径、重规划和继续都经预算与完成检查。](images/agent-recovery-decision.png){#fig-agent-recovery}

图中统一汇入的完成检查，在实现中应返回能够区分继续、成功交付和部分交付的状态。

| 检查结果 | 停止或继续 | 应保存的信息 |
| --- | --- | --- |
| 全部字段通过独立验收 | 完成 | 表格、引用、字段核验记录 |
| 当前动作可恢复且预算充足 | 继续 | 错误类型、已尝试路线、受影响的依赖 |
| 工具权限缺失 | 暂停或部分交付 | 受阻动作和当前已验收结果 |
| 预算耗尽或证据仍不足 | 终止并标明缺项 | 剩余工作、最后一条证据和退出原因 |

长任务恢复时首先核对已知回执。若工具执行结束但回执未落盘，盲目重放可能重复提交。对支持幂等键的动作，可用稳定的任务和动作标识恢复后查询结果或去重。验证可以在每个明确的产物边界执行，避免把错误积累到最后一轮。软件工程中的 Coding Agent [[1]](#ref-1) 生成修改、运行测试，并按失败差异继续修订。OpenAI 的 Harness Engineering 案例 [[18]](#ref-18) 展示了如何用程序化规则维护验收约束。

### 模型能力改变 Harness 的收益

Anthropic 在长周期开发中观察到 [[19]](#ref-19)，Sonnet 4.5 有时会在接近上下文限制时提前收尾，因此实验 Harness 主动重置上下文。换用 Opus 4.5 后，作者移除了这项主动 Reset，连续运行时仍依赖 SDK 的自动 Compaction。具体结果说明了控制组件的收益取决于模型行为、任务和验证成本。任务长度也会改变判断条件，METR 的时间跨度评测 [[20]](#ref-20) 以人类完成任务的时间和模型成功概率建立关联，其读数对应所用的软件及推理任务分布。

## 多模态与环境交互

如果附件只有扫描页，文本读取失败后可切换到报告查看器。视觉模型接收截图和任务约束，提出翻页、缩放或裁剪。Harness 将动作应用到指定页面，采集新截图和页码，再发起模型请求。验收时要把识别结果绑定到可回读的证据，例如版本、页码、表格区域和单位。Google 的 Gemini Computer Use 公开流程 [[21]](#ref-21) 展示了截图输入、客户端执行和后续截图返回的接口。

世界模型 [[22]](#ref-22) 可以先估计候选动作的结果，再由真实环境提供执行反馈。可用预测结果做候选排序，例如先估计哪个页面区域应放大。最终验收仍读取真实页面，防止用预测出的视觉内容充当来源。多模态输入的编码时间、界面等待、图像结果大小及视觉模型调用需要分别采集。如果任务使用外部图像生成器或 DiT，还需为其建立独立资源泳道。

## Agent 任务级计算

一个任务可能交替占用推理设备、外部服务、CPU 沙箱和其他模型。当 API 等待期间模型服务可以处理别的请求时，整个任务仍占有部分可恢复状态。@fig-agent-workload 的示意图分开画了活动负载与持久任务状态，区段长度保留草图比例。任务级时延和资源量由实际事件与测量口径决定。

![异构 Agent 计算时间轴。Prefill、Decode、工具、沙箱与视觉任务分泳道展示，持久任务状态贯穿其间。](images/agent-workload-timeline.png){#fig-agent-workload}

### Trace、关键路径与延迟上限

一条可用的事件至少记录操作类型、开始和结束时间、父依赖及调用 ID。若可获得模型服务器遥测，再补 Prefill、Decode、缓存命中和输入输出 Token。外部 API 只提供整次请求时长时，以完整 span 表示。对串行任务，

$$
T_{\mathrm{task}}=T_{\mathrm{model}}+T_{\mathrm{tool}}+
 T_{\mathrm{harness}}+T_{\mathrm{wait}}.
$$

有并行、限流或人工等待的任务按实际依赖与排队估计关键路径。本节的 [缺页执行日志](images/agent-report-trace.json) 来自实际运行的本地报告夹具，用单调时钟记录 Context 装配、策略、工具和验证的起止时间。它提供可回查的 span 和事件顺序。固定策略未调用线上推理，因而图中不拆分 Prefill 与 Decode。对照 AgentSysBench [[4]](#ref-4)，论文图 3 给十种应用的任务时延分布，图 4 给组件耗时，图 5 给 Token 分解，图 6 给缓存、沙箱工作集和持久状态规模。其图 4 的测量中，十种应用约半数的关键路径主要耗在非 LLM 组件。

设串行任务中模型占原任务时延的比例为 $f$，仅对模型部分加速 $s$ 倍。在工作量、路径和其他时延保持不变时，任务加速为：

$$
S_{\mathrm{task}}=\frac{T_{\mathrm{old}}}{T_{\mathrm{new}}}
=\frac{1}{(1-f)+f/s}.
$$

当 $f=0.6,s=3$ 时，任务加速约为 1.67 倍。即使模型时长趋近于零，加速上限也只有 $1/(1-0.6)=2.5$ 倍。若工具和模型本来就重叠，一项加速还可能移动关键路径，应用上式前先核对拓扑。

### Model 与 Harness 的联合实验

在同一批任务上分别运行四种 Harness。两种可运行代理模型采用多项式朴素贝叶斯对合成工具观测做路线排序，`NB-small` 使用较小的训练集，`NB-expanded` 加入更多观测词。朴素贝叶斯按路线标签 $c$ 的条件词频评分，固定等先验，采用加一平滑。它们只负责有限动作空间的选择。报告环境、验收规则和每个任务的干扰在组间配对。

| 组 | 架构 | 仿真实现 |
| --- | --- | --- |
| A | Model + Tool Loop | 首选路线，原始历史随步骤累积 |
| B | A + Context 与 Memory 管理 | 限制注入的历史，记住尝试过的路线并回退到其他候选 |
| C | B + 显式 Planner | 启动时登记计划，为无区分信息的观测设定确定性的候选顺序 |
| D | C + 独立 Verifier 与 Recovery | 识别过期证据，重新取证并逐字段增加独立检查 |

固定随机种子 410，简单、中等、长任务各 240 个，分别包含 1、2、4 个待核验字段。每字段抽取正确路线、观测短语和过期状态。三种预算独立扫描模型调用数、工具调用数、词法单位，其余上限保持固定。模型请求和工具调用都在动作前扣配额，终止后的已花费资源仍计入均值。仿真成本单位为 $n_{\mathrm{in}}+3n_{\mathrm{out}}+250n_{\mathrm{tool}}$。延迟为 $\sum_i(30+0.07n_{\mathrm{in},i}+1.2n_{\mathrm{out},i})+\sum_j d_{\mathrm{tool},j}$ 毫秒，系数来自脚本设定，不是报价或性能测量。

预算会改变各模块能否走到验收。在中等任务、`NB-expanded` 条件下，5 次模型调用预算让 B 验收通过 58.3%，D 为 0%，因为 D 还需规划、逐字段验证和最终交付调用。放宽至 12 次后，B 为 63.3%，D 为 100%。100% 来自夹具给定的恢复模型和覆盖范围。C 的规划对本夹具的中等任务未提高 12 次预算下的通过率，平均成本却由 B 的约 2,896 增至约 3,713 单位。

工具调用上限限制查证与恢复路径能走多远。词法预算同时约束模型请求、验收和产物生成。交互算例可逐项调整预算，查看同一份缺页任务在哪一步被截断，并对照各组的平均调用、成本与验收率。较大的训练观测词表也未使所有档位的验收率都提高，这里的成绩仅对应合成报告环境。

### Dense 与 MoE 的结构映射

参考模型规格 [[23]](#ref-23) 给出 50B Dense 与 500B-A40 两种假想系统目标。模拟验收率来自上面的代理策略，参考模型用于复算同一条轨迹造成的成本。先看单序列缓存。设 $S$ 为已驻留的 Token 数，Dense 有 16 层 Gated GQA 和 48 层 GDN。GQA 对每个位置保存 K、V 两份，每份有 4 个 KV head，宽 256，采用 BF16。GDN 在每层保存 FP32 递归状态和 BF16 卷积状态：

$$
B_{\mathrm D}(S)=
 16\cdot 2\cdot4\cdot256\cdot2S+
 48\left(64\cdot128^2\cdot4+12288\cdot4\cdot2\right).
$$

MoE 的 DSA 为 48 层主缓存各保存每 Token 576 元素，并有 12 份宽 128 的独立索引缓存，均为 BF16：

$$
B_{\mathrm M}(S)=2S\left(48\cdot576+12\cdot128\right)=58368 S.
$$

在本例全缓存驻留、单序列、无分页或复制放大的口径下，32768 Token 分别约为 2.192 和 1.781 GiB。Dense 有常驻状态，且每个新 Token 增加 64 KiB 的缓存。默认 MoE DSA 增加 57 KiB，两条基准曲线在共同规格区间内不会交叉。如果改为每层使用独立索引，主缓存保持原有宽度，MoE 斜率升为 66 KiB，约在 98.25 Ki Token 处超过 Dense。缓存字节可按新位置或序列并发量映射到 Trace，物理 HBM 分片、运行时空间与总权重驻留需另计。

计算侧用 SwiGLU 的三个矩阵 $d\times f$、$d\times f$、$f\times d$ 推导。每次乘加计两次 FLOP，单 Token 每层矩阵主项为 $6df$。MoE 每层动态选 $k$ 个路由专家，另有一个共享专家，若专家中间宽度为 $e$，其 FFN 矩阵主项为 $6d(k+1)e$。分别乘以层数得到两种模型的 FFN 开销。

$$
F_{\mathrm{D,FFN}}=6\cdot64\cdot6144\cdot30720
=72.48~\mathrm{GFLOP/token},
$$

$$
F_{\mathrm{M,FFN}}(k)=6\cdot48\cdot6144\cdot(k+1)\cdot2176,\qquad
F_{\mathrm{M,FFN}}(16)=65.46~\mathrm{GFLOP/token}.
$$

参考规格默认 $k=16$。扫描 $k$ 时固定专家宽度、层数与共享专家结构。两条 FFN 曲线的连续交点在 $k\approx17.82$，所以整数档位从 18 开始超过 Dense FFN 的矩阵主项。Attention、路由与通信、归一化、量化和读权重需另行核算。模型服务真正的时延还会受稀疏路由后各设备的负载与链路影响。

若固定同一条任务轨迹，指定第 $i$ 次模型请求中实际重算的输入位置 $u_i=n_i-h_i$，采用获得首个输出 Token 时 Prefill 负责计算 logits 的约定，当 $y_i\ge 1$ 时还有 $y_i-1$ 个输出位置进入 Decode 前向。于是 FFN 的一阶估算为 $\sum_i [u_i+\max(0,y_i-1)]F_{\mathrm{FFN}}$。这个估算采用常规自回归、无投机重算的口径。把日志里的词法计数直接代入会得到教学工作量，映射生产 Trace 时需使用对应供应商的 Token 与实际命中值。对于任务成本，先保持轨迹不变来估算架构差异，再改变策略观测实际任务是否需要更多调用、工具和等待。

### 交互算例与复现

两项算例按阅读顺序展开。执行算例对照 Harness A–D 在各预算档位的验收率与成本，并查看一条过期附件任务的仿真步骤。结构算例可切换两种参考模型，并调节序列长度、索引复用与 Top-k。容量曲线与层结构共用上下文和索引配置，FFN 曲线与专家格共用 Top-k。结构读数沿用上文公式。

~~~{=html}
<iframe id="agent-lab-frame" src="images/agent-lab.html" title="Agent 执行预算与参考模型结构算例" width="100%" height="720" style="border:0" loading="lazy"></iframe>
<script>
(() => {
  const frame = document.getElementById('agent-lab-frame');
  window.addEventListener('message', event => {
    if (event.source === frame.contentWindow && event.data?.type === 'agent-lab-height' &&
        Number.isSafeInteger(event.data.height) && event.data.height > 0) {
      frame.height = String(event.data.height);
    }
  });
  frame.addEventListener('load', () => frame.contentWindow.postMessage('agent-lab-measure', '*'));
})();
</script>
~~~

[独立打开算例](images/agent-lab.html) · [实验源码](images/agent-lab.py) · [三轮请求与计时日志](images/agent-report-trace.json) · [预算扫描 CSV](images/agent-budget-sweep.csv)

在本节目录用 Python 3.10+ 运行下列命令，可更新 HTML 使用的算例数据、预算扫描 CSV 和执行日志。抽样与结构读数可复算，本地计时会随运行变化。

~~~bash
python3 images/agent-lab.py
~~~

## 总结与思考

Agent 在每次观察后决定下一个动作，Harness 将这些决策组织成可验证、可恢复的任务。缺页案例中，能否完成取决于替代证据、上下文中的线索和验收规则，也取决于是否给补查和验证预留了足够预算。要解释端到端成本，一条事件轨迹需要同时提供模型、工具、等待与持久状态的读数。4.2 接着讨论应当把哪些知识和记忆装进下一轮，4.3 再展开让这些状态和执行跨越会话的 Harness。

## 参考与引用

1. []{#ref-1}**技术文章** Anthropic，[**Building Effective Agents**](https://www.anthropic.com/research/building-effective-agents)，Anthropic Engineering，2024
2. []{#ref-2}**工程文章** Anthropic，[**Scaling Managed Agents: Decoupling the Brain from the Hands**](https://www.anthropic.com/research/managed-agents)，Anthropic Engineering，2026
3. []{#ref-3}**工程文章** Michael Bolin，[**Unrolling the Codex Agent Loop**](https://openai.com/index/unrolling-the-codex-agent-loop/#model-inference)，OpenAI Engineering，2026
4. []{#ref-4}**系统研究** Chaokun Chang 等，[**From LLM Inference to Agentic Workloads: Characterization and Implications for Serving Systems**](https://arxiv.org/html/2608.15127#S4.SS3)，arXiv:2608.15127v1，2026
5. []{#ref-5}**工程文章** Anthropic，[**The Components of Agent Memory**](https://www.anthropic.com/research/components-of-agent-memory)，Anthropic Engineering，2026
6. []{#ref-6}**协议规范** Model Context Protocol，[**Server Features: Tools**](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)，2025-11-25 版
7. []{#ref-7}**工程文章** Anthropic，[**Code Execution with MCP: Building More Efficient Agents**](https://www.anthropic.com/research/code-execution-with-mcp)，Anthropic Engineering，2025
8. []{#ref-8}**工程文章** Anthropic，[**Introducing Advanced Tool Use on the Claude Developer Platform**](https://www.anthropic.com/research/advanced-tool-use)，Anthropic Engineering，2025
9. []{#ref-9}**工程文章** Anthropic，[**Equipping Agents for the Real World with Agent Skills**](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)，Anthropic Engineering，2025
10. []{#ref-10}**架构文档** Google Cloud，[**Choose a Design Pattern for Your Agentic AI System**](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)
11. []{#ref-11}**原始论文** Shunyu Yao 等，[**ReAct: Synergizing Reasoning and Acting in Language Models**](https://arxiv.org/abs/2210.03629)，ICLR 2023，arXiv:2210.03629
12. []{#ref-12}**原始论文** Sehoon Kim 等，[**An LLM Compiler for Parallel Function Calling**](https://arxiv.org/html/2312.04511#S3)，ICML 2024，arXiv:2312.04511
13. []{#ref-13}**技术文章** Google，[**Introducing Deep Research and Deep Research Max**](https://blog.google/innovation-and-ai/models-and-research/gemini-models/next-Generation-gemini-deep-research/)，Google，2026
14. []{#ref-14}**接口文档** OpenAI，[**Reasoning Models**](https://platform.openai.com/docs/guides/reasoning)
15. []{#ref-15}**接口文档** Google，[**Gemini Thinking**](https://ai.google.dev/gemini-api/docs/thinking)
16. []{#ref-16}**原始论文** Shunyu Yao 等，[**Tree of Thoughts: Deliberate Problem Solving with Large Language Models**](https://arxiv.org/abs/2305.10601)，NeurIPS 2023，arXiv:2305.10601
17. []{#ref-17}**原始论文** Andy Zhou 等，[**Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models**](https://arxiv.org/abs/2310.04406)，ICML 2024，arXiv:2310.04406
18. []{#ref-18}**工程文章** Ryan Lopopolo，[**Harness Engineering: Leveraging Codex in an Agent-First World**](https://openai.com/index/harness-engineering/)，OpenAI Engineering，2026
19. []{#ref-19}**工程文章** Prithvi Rajasekaran，[**Harness Design for Long-Running Application Development**](https://www.anthropic.com/research/harness-design-long-running-apps)，Anthropic Engineering，2026
20. []{#ref-20}**系统研究** METR，[**Measuring AI Ability to Complete Long Tasks**](https://metr.org/blog/2025-03-19-measuring-ai-ability-to-complete-long-tasks/)，2025
21. []{#ref-21}**技术文章** Google DeepMind，[**Introducing the Gemini 2.5 Computer Use Model**](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-computer-use-model/)，Google，2025
22. []{#ref-22}**技术资料** NVIDIA，[**NVIDIA Cosmos World Foundation Models**](https://www.nvidia.com/en-us/ai/cosmos/)
23. []{#ref-23}**参考规格** LLMSys，[**LLMSys 贯穿参考模型技术规格**](../../../model-spec.md)

::: {.callout-note collapse="true" title="配图来源"}
六张架构与流程图按本节作者提供的截图用 draw.io 重绘，保留原节点、标签与配色。交互算例的数据由本节实验脚本生成。

- ReAct 图 1 来自 ICLR 2023 论文第 2 页，保留 HotpotQA 与 ALFWorld 两组面板、颜色和标记，裁去页眉、页边及正文。 [arXiv:2210.03629v3，图 1](https://arxiv.org/pdf/2210.03629v3#page=2)
- Managed Agents 架构图采用 Anthropic 原始 PNG。 [技术文章](https://www.anthropic.com/research/managed-agents) · [原图](https://assets.claude.com/903b624ada206b10753a24c6a1367e74a869165d.png)
- Tool Search 上下文占用图采用 Anthropic 原始 PNG。 [技术文章](https://www.anthropic.com/research/advanced-tool-use) · [原图](https://assets.claude.com/f359296f770706608901eadaffbff4ca0b67874c.png)
:::
