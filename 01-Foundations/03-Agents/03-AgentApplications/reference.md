<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.3 Agent Harness

## **一、章节定位与写作主线**

**核心技术问题**　将基础模型产生的智能行为转化为可执行、可持续、可恢复、可控制、可验证及可交付的长程任务能力。

**技术主线**　基础模型与 Harness 架构 → 工具与执行环境 → 长任务状态与持续执行 → 任务验收与受控执行 → Harness 工程优化。

**写作原则**　技术原理为主线，业界工程实践作为技术依据，实际案例帮助理解，定量实验用于分析系统权衡。

### **最终章节结构**

| 二级目录                       | 三级目录             |
| -------------------------- | ---------------- |
| **4.3.1 Agent Harness 架构** | Harness 基本原理     |
|                            | Harness 系统架构     |
|                            | Harness 执行接口     |
| **4.3.2 执行环境与工具系统**        | 执行环境与工作区         |
|                            | 控制面与执行面解耦        |
|                            | 工具调度与动作空间        |
| **4.3.3 长任务状态与持续执行**       | 任务生命周期与持久状态      |
|                            | 跨上下文执行与恢复        |
|                            | 事件驱动与可靠执行        |
| **4.3.4 任务验收与受控执行**        | 可执行约束与环境反馈       |
|                            | 任务验收与质量保证        |
|                            | 权限控制与安全边界        |
| **4.3.5 Harness 工程优化**     | 上下文与执行效率         |
|                            | Model–Harness 适配 |
|                            | 异构执行与系统演进        |
| **总结与思考**                  | —                |

### **全节贯穿案例**

[Après ChatGPT et Atlas, OpenAI lance Codex sur macOS](https://images.openai.com/static-rsc-4/RwcwI4WHsPlPJ8NEwiSYXIQyLXBZPf6Pr9nzmkU08lFA0eZVOwwI7kpXTMb-N7N0hEY_GtgcLDI51S6KE06P00BEaG8i7A8BaV6DrbbD6yMr29OaPcsli1sICGxrWe1sW8AlFy2x5vXAcTzP6FLVWKRmsfw-iRQr5NnxgK0YL2c?purpose=inline)

**OpenAI Codex：软件工程 Harness**

从代码生成到完整软件工程交付，解释 App Server、Thread、Turn、Item、环境可观测性、机械化约束及任务验收。

[Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)

**Anthropic Claude：长程任务 Harness**

从零构建复杂应用，解释 Brain–Hands–Session 解耦、跨窗口交接、Generator–Evaluator 及基础模型适配。

[Manus 官方首度揭秘 Sandbox 核心机制！ - 53AI-AI知识库|企业AI知识库|大模型知识库|AIHub](https://images.openai.com/static-rsc-4/4vribHKLK0LY7-IkY4R0CKWRyReOTuBgVwpgZAB15AWIx1hUfnLlk3J3ck3NJ17OjHVhzmpGwRgHhDNbHuQzYobLkI-7KAQ8vXm_F-7bzxk4gU-L6td-Vwe-HD_8MjSnItUgdrVZLLOHQcKQF8jae2Kzmc1AGGAuRzbNr7zqaNY?purpose=inline)

**Manus：通用任务交付 Harness**

沿用原稿三份技术报告核对任务，解释 Sandbox、Cloud Computer、文件外置、知识回读、Tool Masking 与 Prefix Cache。

[Meta lance l'app Muse, son agent IA personnel - iPhoneSoft](https://images.openai.com/static-rsc-4/T2r8cjtl9k2cD0P3ywy-UfXStyFsli-JaWG2VgGIHdTUqmwjGIbwSFPetU1czBKOskw92rbXnILBeoOTuyopuFFwYUixsUQl7xglfFz_aynr3-eVVJ1r14r_v-hkn97kyLP3HkDM1WsgdnYoTznG98woXx4NtpzmkNwCO3qfN8U?purpose=inline)

**Meta Muse：持续委托 Harness**

沿用原稿四周会议协调任务，解释持续任务触发、Hatch Harness、Secure VM、Sentinel、凭证隔离及外部动作审批。

[Pour industrialiser les agents IA, Google lance Agent Excutor - Le Monde Informatique](https://images.openai.com/static-rsc-4/jT0dvuJo6vD89_KiMz8XN9a0ZO0BbqVx3m3EwFyFivqMgZ1OkQKefMnN3WVzhNN1r66PUlm1lTjICF17nsAogTQhtYezsy4Vd5AvZmamlbXv2M_Sav6MYDkM_CKpDOKu9vyWBczsdX1wllvIqDXst-igT7K0l6kcB11T6tmhrWk?purpose=inline)

**Google：Agent Runtime 与执行基础设施**

通过 ADK、Gemini CLI、Agent Gateway 和 Agent Executor，解释事件驱动执行、确定性策略、状态恢复与运行时分层。

OpenClaw 与 Deep Agents 作为开源 Harness 实现补充，异构视频生成作为 LLM、VLM、Diffusion 协同计算案例。

Manus 报告核对与 Muse 四周会议协调属于依据公开产品能力设计的教学案例，不是厂商公布的完整执行日志。上面的产品图片也仅用于案例认知，正式正文采用对应小节中的技术原图。

### **与其他章节的边界**

| 关联章节                  | 核心职责                            |
| --------------------- | ------------------------------- |
| 第2章 基础模型              | LLM、MoE、VLM、Diffusion、世界模型的计算结构 |
| 第3章 后训练               | 模型怎样学习推理、工具调用及 Agent 行为         |
| 4.1 Agent 循环与决策       | Agent 产生下一步动作的机制                |
| 4.2 Agent 知识与记忆       | 知识获取、上下文构建与记忆管理                 |
| **4.3 Agent Harness** | **任务的组织、执行、恢复、控制、验收与交付**        |
| 4.4 多 Agent 协同        | 多 Agent 的分工、通信与协作               |
| 4.5 系统自我演进            | 自动发现失败模式并持续改进系统                 |
| 第14章 推理引擎             | 底层模型计算、缓存优化及推理调度                |
| 第15章 Agentic Infra    | 大规模 Agent 资源池与分布式执行基础设施         |

本节保留文件外置、上下文重构和 Skill，但从 Harness 工程实现及系统计算角度介绍，不重复4.2的知识与记忆算法。

# **4.3.1 Agent Harness 架构**

**核心问题：一个能够推理、规划和调用工具的大模型，为什么还需要独立的任务运行系统？**

本小节承接4.1 Agent 循环与决策，将算法层面的 Agent Loop 延伸为完整的系统运行架构。

## **Harness 基本原理**

从缺页的报告任务引出模型、工具、策略门与验收器的职责。

### **正文内容：从 Manus 的实际工作任务引入**

沿用原稿中的三份技术报告核对任务。

用户要求 Agent 阅读三份模型技术报告，核对模型版本、总参数、激活参数、Attention 架构和来源页码，最终交付一份具有原始证据的技术对比表。

实际执行中可能遇到以下问题：

| 任务问题      | Harness 需要提供的能力  |
| --------- | ---------------- |
| 第二份报告缺页   | 保存已完成工作，重新获取缺失证据 |
| 参数统计口径不一致 | 调用计算工具、单位转换与来源核查 |
| 扫描版 PDF   | 调用视觉模型或文档解析工具    |
| 工具结果过长    | 文件外置、证据索引与按需回读   |
| 环境运行失败    | 保存任务状态并恢复执行      |
| 模型错误宣称完成  | 检查实际产物及独立任务验收    |

从这一案例引出 Harness 的定义：

**Harness 是组织模型调用、工具执行、环境交互、任务状态、执行约束和验收反馈的运行系统。**

### **Fig 4.3-01：三份报告核对任务的执行时序**

[重绘图](images/harness-report-sequence.png) · [Draw.io 源图](images/harness-report-sequence.drawio)

保留 V7 原创时序图。

Fig 4.3-01：三份报告核对任务的教学时序，突出模型、Harness、工具与工作区的职责。

图中需要明确：

模型负责根据当前信息产生动作提议，Harness 负责管理工具调用、执行结果、任务状态及最终交付。工具执行成功并不等于任务完成。

### **Agent Harness 的统一技术抽象**

继续使用此前已经锁定的统一数学表达。

设任务目标为 \\(G\\)，任务状态为 \\(S_t\\)，工作区为 \\(W_t\\)，用户与系统策略为 \\(P\\)。

当前模型输入：

\\[ C_t=\mathcal B(G,S_t,W_t) \\]

模型生成结果：

\\[ r_t\sim\pi\_\theta(\cdot\mid C_t) \\]

当模型输出动作提议 \\(a_t\\) 时，Harness 进行权限与策略判断：

\\[ d_t=\mathcal G(a_t,S_t,P) \\]

\\[ d_t\in \\{\mathrm{Allow},\mathrm{Deny},\mathrm{Approval}\\} \\]

只有获得授权之后，才执行外部动作：

\\[ (o_t,W\_{t+1})=\mathcal E(a_t,W_t) \\]

更新任务状态：

\\[ S\_{t+1}=\mathcal U(S_t,a_t,o_t) \\]

根据持久状态重新构建下一轮上下文：

\\[ C\_{t+1}=\mathcal B(G,S\_{t+1},W\_{t+1}) \\]

任务控制器根据当前生命周期状态和执行事件决定下一阶段：

\\[ q\_{t+1}=\delta(q_t,e_t) \\]

其中 \\(q_t\\) 表示任务生命周期状态，\\(S_t\\) 表示更广泛的任务数据状态。

这套统一认知将在后续四个小节中持续使用。

### **Fig 4.3-02：Agent Harness 统一架构**

[重绘图](images/harness-architecture.png) · [Draw.io 源图](images/harness-architecture.drawio)

**完整继承最近确认的 Fig 4.3-02 编号优化版，不使用早期复杂连线版本替代。**

核心模块继续保留：

- Task Controller、Context Builder、Foundation Model、Policy Gate。
- Tool Dispatcher、Execution Plane。
- State Update、Durable State、Workspace。
- Verifier / Evaluator、Accepted Deliverable 与异常终止出口。

主执行顺序使用①～⑨：

| 编号 | 执行阶段                 |
| -- | -------------------- |
| ①  | 接收任务目标、策略和验收标准       |
| ②  | 任务控制器组织上下文           |
| ③  | 模型推理并产生动作或完成提议       |
| ④  | 检查动作权限               |
| ⑤  | 分派已授权工具              |
| ⑥  | 执行实际环境操作             |
| ⑦  | 获取 Observation 并更新状态 |
| ⑧  | 按需验收，返回反馈            |
| ⑨  | 验收通过后交付              |

②～⑦可以循环多次，⑧按需触发，审批、恢复与取消可以中断主流程。

图中控制流、反馈流和持久数据访问流采用不同颜色及线型。模型提出完成建议后应进入任务验收，而不是直接完成交付。正式制图还需要补齐此前编号预览中未连接的异常终止出口。

### **Prompt、Context 与 Harness Engineering**

[重绘图](images/harness-engineering-levels.png) · [Draw.io 源图](images/harness-engineering-levels.drawio)

保留 V7 Fig 4.3-05 的工程范式组合图。

Fig 4.3-05：三种工程范式的优化对象。三者是相互补充的关系，而不是简单替代。

| 工程范式                | 优化对象     | 评价目标         |
| ------------------- | -------- | ------------ |
| Prompt Engineering  | 单次模型输入   | 指令遵循及生成质量    |
| Context Engineering | 当前信息工作集  | 信息利用效率       |
| Harness Engineering | 完整任务执行系统 | 完成率、可靠性及资源效率 |

技术依据：[OpenAI Harness Engineering](https://openai.com/index/harness-engineering/) 与 [Manus Context Engineering](https://manus.im/blog/46yag9qXZHUYkinJgeJozh)。

正文在此建立从模型输入优化到任务级系统优化的技术认知。

## **Harness 系统架构**

以 Codex App Server 说明核心 Harness 如何复用给不同客户端。

### **正文内容：OpenAI Codex App Server**

在统一架构之后，采用 OpenAI Codex 作为工业级 Harness 的真实实现案例。

OpenAI 的《Unlocking the Codex harness: how we built the App Server》公开了通过双向 JSON-RPC 将 Codex Core 提供给多个客户端的架构。

### **Fig 4.3-03：Codex App Server 官方架构**

[How OpenAI Codex Works - ByteByteGo Newsletter](https://images.openai.com/static-rsc-4/j6tL7zPgZKFQKajwJBwagazIyOMF6_hNc7bf0ZUkpbGnHLl5xZuGFcVR6CAFCxuo3HLo3op8oLix6gy6Ub3H6-dVCrLE1ur2G98_hTXzApUa_9bDzk3Og2qlNzSQcRfVGG4ziwVrPUPSPO4t1jZjtyhV68SLWtxKehf7ebJXPD4?purpose=inline)

[blog.bytebytego.com](https://blog.bytebytego.com/p/how-openai-codex-works)

Fig 4.3-03(a)：Codex App Server Process Flow，官方架构图定位。

[官方文章及架构图位置](https://openai.com/index/unlocking-the-codex-harness/#inside-the-codex-harness)

[How OpenAI Codex Works - ByteByteGo Newsletter](https://images.openai.com/static-rsc-4/hT7AMJDxWloh9XJc6M-N0-y-L7_B5YGwmTnTv6bWpG-v5A0O_E779QFb0Pr2bKsOXn-61OGGDErk4xnlOKM8gNr1rFvn6Y0m7OTky6X5NExukmqmb0HNdls0WrpXRVqhRmvnjANMvgUEinlKRcZOb-8uJDm6Te2N5e6gMpJiCoA?purpose=inline)

[blog.bytebytego.com](https://blog.bytebytego.com/p/how-openai-codex-works)

Fig 4.3-03(b)：多个客户端接入同一个 Codex Harness，官方架构图定位。

[官方文章 Integrating with clients](https://openai.com/index/unlocking-the-codex-harness/#integrating-with-clients)

两张官方图组合使用，分别解释内部运行结构和外部客户端复用。

| 实际模块              | 工程职责              |
| ----------------- | ----------------- |
| Stdio Reader      | 接收客户端协议消息         |
| Message Processor | 将客户端请求转换为 Core 操作 |
| Thread Manager    | 创建、管理及定位任务线程      |
| Core Thread       | 组织模型推理与工具执行       |
| Client            | 用户输入、任务进度、审批及结果展示 |

正文重点说明：CLI、IDE 插件、桌面应用与第三方应用可以共享底层 Harness，而不必分别实现完整的 Agent Loop。

进一步融入 OpenAI 的 [Codex as a platform: build on the open agent harness](https://developers.openai.com/blog/codex-as-a-platform)，解释 Harness 从应用内部组件走向独立服务的技术趋势。

## **Harness 执行接口**

结合 Thread、Turn 和 Item，说明会话与工具审批如何组织成流式协议。

### **正文内容：从 Model API 到 Harness API**

传统模型推理可以抽象为：

\\[ y=F\_\theta(x) \\]

而 Harness API 需要维护持续任务状态，并返回任务执行事件：

\\[ (S\_{t+1},E_t)=H(S_t,I_t) \\]

其中 \\(E_t\\) 表示一次执行过程中产生的事件序列。

继续使用 Codex 的实际接口对象解释：

| 接口对象               | 系统职责                    |
| ------------------ | ----------------------- |
| Thread             | 可保存、恢复及继续执行的会话          |
| Turn               | 一次用户输入驱动的执行过程           |
| Item               | 模型消息、工具执行、审批、Diff 等执行单元 |
| Event Notification | 流式返回执行进度及结果             |
| Interrupt          | 请求中断当前执行                |

典型事件过程：

```
thread/start
turn/start
    item/started
    item/completed
    item/started
        requestApproval
        approval response
    item/completed
turn/completed
```

### **Fig 4.3-04：Codex 工具执行与审批时序**

[OpenAI's Codex App Server: A New Protocol for AI Agent Integration | LavX News](https://images.openai.com/static-rsc-4/KC8_OfKr8pjCBHXEvt306-uNJ91kJVqtkoDFj-kMWS7zMXrIUWO-dHzhTc78jHqeF0_htjbR-zF7kYWvHPtLv3Z51-oon3N9AtKkLDwE7FowyWWETT714ff3_CfJ1SYK2tNr79sQ_DZCfWNdWTJAwddoAL6E9IaG6WTYHIap0gQ?purpose=inline)

[news.lavx.hu](https://news.lavx.hu/article/openai-s-codex-app-server-a-new-protocol-for-ai-agent-integration)

Fig 4.3-04：Codex Tool Execution with Optional Approval，官方协议时序图定位。

[原始文章：The conversation primitives](https://openai.com/index/unlocking-the-codex-harness/#the-conversation-primitives)

与 Fig 4.3-01 形成对应：前者展示本书报告核对任务的教学执行过程，后者展示真实工业 Harness 的协议实现。

本小节最后形成一个明确的认识：**Harness API 是具备任务状态、事件、工具执行、用户交互及生命周期管理能力的运行接口，而不只是一次模型生成请求。**

# **4.3.2 执行环境与工具系统**

**核心问题：模型产生的动作怎样转化为真实、受控的环境操作？为什么现代 Agent 正在将 Harness、执行环境、工具接口和持久状态解耦？**

本小节以 Anthropic Managed Agents、Manus Sandbox 和 OpenAI Managed Harness 为主要工业案例。

## **执行环境与工作区**

以 Manus 说明任务环境、原始证据和交付文件的存储边界。

### **正文内容：Agent 为什么需要一台计算机**

一个只能生成 Python 代码的大模型，与能够实际执行 Python、读取报错、修改代码并交付文件的 Agent，具有不同的任务执行能力。

这种区别不仅来自基础模型，还来自 Harness 提供的环境、工具及反馈接口。

沿用 Manus 三份报告核对案例，讲解 PDF 下载、文件解析、数据提取、程序计算和最终报告生成实际发生在哪里。

| 系统对象              | 主要职责           | 典型应用                  |
| ----------------- | -------------- | --------------------- |
| Sandbox           | 安全隔离、权限限制和受控执行 | Agent 代码执行            |
| VM / Container    | 实际计算资源及软件环境    | Python、Shell、依赖安装     |
| Workspace         | 保存任务文件及中间产物    | PDF、CSV、代码、报告         |
| Browser Runtime   | 访问网页及图形界面      | Research、Computer Use |
| Connector Runtime | 访问获得授权的外部服务    | 邮件、日历、企业系统            |
| Persistent Volume | 保存跨会话使用的文件     | 持续项目                  |
| Snapshot          | 保存可恢复的环境或数据状态  | 故障恢复                  |

不能将 Sandbox、VM 和 Workspace 简单视为同一个对象，也不能认为 Container 一定临时、VM 一定持久。

### **Fig 4.3-06：Manus Sandbox Architecture**

[Understanding Manus sandbox](https://www.manus.im/blog/manus-sandbox)

[note.com](https://note.com/manusai_jp/n/nd906b1a838c2?hl=en\)

Fig 4.3-06：Manus Sandbox Architecture，官方架构图定位。

[官方 WebP 原图](https://files.manuscdn.com/assets/dashboard/materials/2026/01/14/2285baae9e95496cd1ab1310275752049701c74a4033870c815a575bdc8df159.webp)

[Manus 官方技术文章](https://www.manus.im/blog/manus-sandbox)

结合 Manus 的 [Cloud Computer 官方文档](https://help.manus.im/en/articles/15392111-what-is-the-cloud-computer)，解释两种任务环境：

临时 Sandbox 适合独立任务；持久 Cloud Computer 适合持续项目、长期工作文件及需要恢复的运行环境。

在报告核对案例中，工作区可以组织为：

```
workspace/
├── reports/
│   ├── report_a.pdf
│   ├── report_b.pdf
│   └── report_c.pdf
├── evidence/
├── extracted_data/
├── comparison.csv
└── final_report.md
```

这只是教学案例的工作区结构，不代表 Manus 的内部目录。

核心观点是：**执行环境使 Agent 能够真实操作文件、程序与外部系统，Workspace 使这些操作产生的中间结果可以被后续步骤继续使用。**

## **控制面与执行面解耦**

用 Brain–Hands–Session 对照共置与分离的部署、故障域和恢复方式。

### **正文内容：Anthropic Brain–Hands–Session 架构**

采用 Anthropic 的《Scaling Managed Agents: Decoupling the brain from the hands》作为本小节主要技术依据。

这项工程实践直接讨论了 Harness、Session 和 Sandbox 部署在同一个 Container 中时，可能出现的故障耦合、恢复困难及环境安全边界问题。

通过拆分这些组件，可以分别管理模型推理、任务状态和实际执行环境。

### **Fig 4.3-07：Claude Managed Agents 官方架构及接口**

[Claude Managed Agents. The Fourth Way to Build AI Agents With… | by Cobus Greyling | Apr, 2026 | Medium](https://images.openai.com/static-rsc-4/8lOXw7VasuLAxk2UZUC7YiHaozQeG2FBNxmg5SOvvD0BiX7Qc5lbeuHAjkf0BpMfjO6f9z0VTUlaV35KVil1gRt-5_NoZ6KvMr409cOTI7N9e8vqIYvbibBJWxKhwcc5S3MbK2O39BJmONGLM7Pn0--dThyPfrpXuXi9DH76R70?purpose=inline)

[cobusgreyling.medium.com](https://cobusgreyling.medium.com/claude-managed-agents-0f47df3caa6f)

Fig 4.3-07(a)：Claude Managed Agents 系统架构。

[官方架构原图 PNG](https://assets.claude.com/903b624ada206b10753a24c6a1367e74a869165d.png) · [官方工程文章](https://www.anthropic.com/research/managed-agents)

| 组件              | 系统职责             |
| --------------- | ---------------- |
| Brain / Harness | 组织模型推理、动作生成及任务编排 |
| Hands / Sandbox | 实际执行工具、程序和文件操作   |
| Session         | 保存已经发生的执行事件      |
| Orchestration   | 创建、连接、恢复和管理组件    |

[Claude Agents: Anthropic's Master Plan Revealed](https://images.openai.com/static-rsc-4/gGllx-ChcwlQTNY1eTJeA5ILa0Ztpd3KmM6c6hnwzK9eyyTKGy-REnpwg1gvqzDIzDSdOXKtND7SKGhm1VAmZLk_-e8o1S3Q7jlP7sn1X4K_lcouzmAuhbE70P4HUJTvMA1TIhUHq4_1jk-MZAqCnxGAiVeVEW6cyMwYKYuI1YY?purpose=inline)

[linkedin.com](https://www.linkedin.com/pulse/claude-agents-anthropics-master-plan-revealed-aj-green-x0xmc)

Fig 4.3-07(b)：Claude Managed Agents 核心接口。

[官方接口原图 PNG](https://assets.claude.com/7e932a72d45541a6a8a7585181f10efbf018d5c8.png)

正文继续保留此前的接口解释：

```
execute(name, input)    # 请求执行工具provision(resources)    # 创建或初始化执行环境emitEvent(id, event)    # 保存会话事件getSession(id)          # 获取持久会话记录wake(sessionId)         # 恢复 Harness
```

以上是对官方接口思想的教学简化，并非可直接导入的 Python SDK。

如果 Sandbox 故障，Harness 可以根据资源描述重新创建环境；如果 Harness 故障，可以从独立 Session 中读取已持久化事件进行恢复。

但 Session Log 不等同于完整的文件系统或进程快照。没有持久化的文件、进程内部状态以及无法查询的外部动作结果，不一定能够恢复。

### **Fig 4.3-08：Harness 部署方式与故障域**

[重绘图](images/harness-deployment.png) · [Draw.io 源图](images/harness-deployment.drawio)

保留 V7 原创组合图，用于解释实际厂商架构背后的共同部署机制。

Fig 4.3-08：两种 Harness 部署模式与故障域。模型推理服务不一定与 Harness 共置。

这里需要明确不同架构的系统权衡：

| 维度    | 共置部署         | 解耦部署         |
| ----- | ------------ | ------------ |
| 部署复杂度 | 相对较低         | 需要稳定组件接口     |
| 启动路径  | 可能等待完整环境初始化  | 可以按需创建环境     |
| 故障域   | 部分组件共同失效     | 可以分别恢复       |
| 状态管理  | 可以采用本地或外部状态  | 更强调独立持久化     |
| 安全边界  | 需要在共置环境内设计隔离 | 可以进一步分离可信控制面 |
| 资源利用  | 生命周期可能耦合     | 更容易独立管理资源    |

### **Fig 4.3-09：OpenAI Managed Harness**

[OpenAI 推出 Agents API：一次调用，在云端跑起 Codex 同款 Agent · 小互 · AI 解读站](https://images.openai.com/static-rsc-4/-4-ty487CuJgT0wPkjZzfgMuAoBtHewVc-bXQK0mG2DdO5ZV2UNN4sObr3rvdrmvsK33ttyIX1ABOZXCXSesbzBYjE73yngMZFNA39MXFcMgvu3O1WH9LeXYPDFbxKkytHE7f5L7jg0zo35s9ojjy-tXgHhLacB7nLvIxORpmTc?purpose=inline)

[best.xiaohu.ai](https://best.xiaohu.ai/article/openai-agents-api/)

Fig 4.3-09：OpenAI Managed Harness 与执行环境，官方架构图定位。

[OpenAI Agents API 官方 Architecture 文档](https://developers.openai.com/api/docs/guides/agents-api/architecture)

保留 V7 对三种环境接入方式的解释：

| 环境类型            | 实现方式                   |
| --------------- | ---------------------- |
| `none`          | 不需要独立计算环境的工具型任务        |
| `openai_hosted` | 使用托管 Sandbox           |
| `self_hosted`   | 接入应用方提供的执行环境及 Executor |

三家厂商的实际机制形成统一认识：

Anthropic 强调 Brain、Hands、Session 解耦；OpenAI 提供独立执行环境接入接口；Manus 展示云端计算环境怎样支撑通用任务交付。

Brain–Hands 解耦带来的 TTFT 改善数据在4.3.5继续进行定量分析，此处只建立架构与启动路径的关系。

## **工具调度与动作空间**

用结构化调用和解码掩码说明模型提议如何进入真实工具执行。

### **正文内容：结构化 Action 与 Observation**

回到报告缺页问题。

模型产生工具调用：

```
{
  "action_id": "act_008",
  "tool": "read_pdf",
  "arguments": {
    "path": "workspace/report_b.pdf",
    "pages": [12, 13]
  }
}
```

Harness 进行 Schema 校验、参数检查、权限检查、执行分派和超时控制。

工具返回：

```
{
  "action_id": "act_008",
  "status": "partial_success",
  "artifact_ref": "evidence/report_b_p12.json",
  "missing_pages": [13],
  "retryable": true
}
```

这里的结构化结果可以让 Agent 区分成功、部分成功、可恢复错误和不可恢复错误。

同时保留 V7 中不同知识访问和工具类型的实际接口对照。

| 工具        | Action                   | Observation             |
| --------- | ------------------------ | ----------------------- |
| 文件系统      | Glob、Grep、Read、Write     | 文件路径、原文、版本              |
| 搜索工具      | Web Search、Vector Search | 候选来源与证据                 |
| Browser   | Navigate、Click           | DOM、截图                  |
| Shell     | Execute                  | stdout、stderr、Exit Code |
| Connector | API Call、MCP Tool        | 结构化数据与外部状态              |
| 模型服务      | Generate、Evaluate        | 文本、图像、语音及视频             |

不重新展开4.2的 RAG、Embedding 和知识检索算法，只讲工具在 Harness 中的实际调度和执行方式。

### **Manus Tool Masking 与约束解码**

保留 V7 中 Manus 的实际工程机制。

Manus 指出，频繁改变工具定义可能影响模型输入前缀的稳定性。通过状态感知的动作空间控制，可以在保持工具定义相对稳定的同时，限制当前阶段允许生成的工具动作。

### **Fig 4.3-10：Mask, Don't Remove**

[Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

[manus.im](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

Fig 4.3-10：Manus Tool Masking，官方原图定位。

[官方 PNG 原图](https://d1oupeiobkpcny.cloudfront.net/user_upload_by_module/markdown/310708716691272617/cWxINCvUfrmlbvfV.png) · [Manus 官方技术文章](https://manus.im/blog/46yag9qXZHUYkinJgeJozh)

保留约束解码的数学表达：

\\[ \tilde z_v= \begin{cases} z_v,&v\in\mathcal V(S_t,u)\\\ -\infty,&v\notin\mathcal V(S_t,u) \end{cases} \\]

\\[ p(v\mid S_t,u) =\operatorname{Softmax}(\tilde z)\_v \\]

其中 \\(u\\) 为当前已经生成的前缀，\\(\mathcal V(S_t,u)\\) 为当前状态及语法约束下合法的下一 Token 集合。

工具名称和结构化参数通常由多个 Token 组成，因此需要根据生成前缀构造合法集合，而不是简单将一个工具对应为一个 Logits 位置。

本小节最终明确：

**Tool Masking 控制模型能够产生哪些动作；Policy Gate 控制这些动作是否真正获得执行权限。**

# **4.3.3 长任务状态与持续执行**

**核心问题：一个任务怎样跨越模型调用、上下文窗口、用户会话和执行环境的生命周期，持续运行并从故障中恢复？**

本小节保留 V7 中 Anthropic 长任务、Muse 持续委托、Google ADK、OpenClaw、任务状态机和 Checkpoint 仿真的全部内容，合并到三个三级标题中。

## **任务生命周期与持久状态**

沿持续委托看触发、等待、资源释放与任务状态留存。

### **正文内容：Meta Muse 持续委托案例**

保留原稿的四周会议协调任务。

用户要求 Agent 在未来四周持续检查项目会议安排，发现冲突时提供候选时间，并在发送会议邀请前获得用户确认。

该任务不同于 Manus 的一次性报告交付任务，需要在未来事件触发之后反复恢复执行。

### **Fig 4.3-12(a)：Muse 持续任务与审批交互**

[组图预览](images/harness-muse-product.png) · [Draw.io 源图](images/harness-muse-product.drawio)

[Meta Muse 미국 출시…권한·승인 장치와 한국 이용 여부](https://images.openai.com/static-rsc-4/Ti3_T2HDT8CXG7ja5kLJEAUIOgF6XJRQkbpbXKbw9Ram5V6Is4JXg4ZKqP1yQ7A5woINAv-8YHObm5_j9OBTs6jJNybetfk1g-s0PvMqfLai3noof0k0VzoNke9N7z3zjPcfSRraTk9mQW4Wrz34PLtUFMAWV9VoPPFYgCd_DxI?purpose=inline)

[quasa.io](https://quasa.io/ko/media/meta-museneun-migugeseoman-sijaghandameilgyeolje-matgigi-jeon-bol-anjeonjangci)

[Meta 官方产品文章与截图](https://about.fb.com/news/2026/12/meet-muse-your-personal-ai-agent-now-in-the-eu/)

采用官方材料中与持续委托、后台任务、用户审批有关的实际截图。

### **Fig 4.3-12(b)：长任务资源生命周期**

[重绘图](images/harness-lifecycle.png) · [Draw.io 源图](images/harness-lifecycle.drawio)

完整保留 V7 原创时序图。

Fig 4.3-12(b)：任务、执行环境及模型计算的生命周期分离。教学架构，不代表 Muse 的实际 VM 调度策略。

| 生命周期                  | 系统对象                 |
| --------------------- | -------------------- |
| Model Inference       | 单次模型调用及计算状态          |
| Execution Environment | VM、Container、进程及运行资源 |
| Agent Task            | 用户目标、授权、触发规则及任务进度    |
| Persistent Data       | 工作区、任务文件及可恢复状态       |

长任务不等于基础模型持续执行 Decode，也不意味着整个任务期间必须保持 KV Cache 驻留。

等待期间，任务状态和工作区可以保留，而模型计算和执行环境可以根据系统策略休眠或释放。

### **OpenClaw：常驻 Gateway 与间歇模型计算**

保留 OpenClaw 作为持续存在的个人 Agent Harness 的开源案例。

### **Fig 4.3-14：OpenClaw Gateway 与 Agent Runtime**

[OpenClaw Control Plane, Sessions, and Event Loop](https://images.openai.com/static-rsc-4/HYiGoywS2JHcacbQ-t87PDdWkopfqMEO968EfirYA7yES-nPTRSM0ObE7tyMJNSTE0btwkOV23bZLUnA38ZJRhUZSAV6hX1JT3Ts1SpTLDwdPmSBRr8A3E-6ifuKmKX1i_uRGCgztVE7o6zlD97uycFjeVKQcrtzZu-MgRoGxhc?purpose=inline)

[theagentstack.substack.com](https://theagentstack.substack.com/p/openclaw-architecture-part-1-control)

[OpenClaw 官方文档](https://docs.openclaw.ai/) · [Agent Loop 源码文档](https://github.com/openclaw/openclaw/blob/main/docs/concepts/agent-loop.md)

正文解释 Gateway、Session、Agent Runtime、模型适配器、工具与 Workspace 之间的关系。

重点区分 Gateway 的常驻运行和基础模型的间歇计算：

Gateway 负责接收来自不同渠道的任务、管理会话和触发执行，模型只在需要推理或决策时被调用。

如果官方文档没有合适的完整 Gateway 原图，使用官方架构文本或 Mermaid 图，不以未经核验的第三方图片替代。

**一个 Agent 可以持续在线，但基础模型不需要持续占用推理资源。**

## **跨上下文执行与恢复**

通过 Claude 工程文件和任务检查点对比摘要、重置及外部状态交接。

### **正文内容：Anthropic 长任务 Harness**

采用 Anthropic 的 [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)。

复杂软件开发任务可能无法在一个上下文窗口内完成。模型在接近上下文限制时，可能留下未完成工作；新的模型会话也可能错误理解此前任务进度。

Anthropic 的工程实践采用初始化 Agent 和后续 Coding Agent，通过外部文件、任务清单、版本记录及可执行验收实现跨窗口接续。

| 持久化对象                 | 实际职责         |
| --------------------- | ------------ |
| `init.sh`             | 初始化项目和执行环境   |
| `claude-progress.txt` | 保存当前进度及待解决问题 |
| Feature List          | 记录全部功能及验收状态  |
| Git History           | 保存可恢复的代码版本   |
| Test Results          | 记录真实功能测试结果   |

保留功能清单的教学示例：

```
{
  "category": "functional",
  "description": "创建新会话",
  "steps": [
    "打开应用主界面",
    "点击 New Chat",
    "检查新会话是否建立"
  ],
  "passes": false
}
```

正式正文同时采用 Anthropic 官方文章中的实际 Feature List 代码截图，保留真实工程记录与教学示例的对应关系。

### **Context Compaction、Context Reset 与 Structured Handoff**

继续采用 Anthropic 的 [Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)。

Compaction 主要解决当前信息工作集持续增长的问题；Context Reset 则通过新的模型上下文重新接续任务。

### **Fig 4.3-11：Compaction、Reset 与 Checkpoint Barrier**

[重绘图](images/harness-handoff.png) · [Draw.io 源图](images/harness-handoff.drawio)

Fig 4.3-11：保留 V7 的跨窗口恢复结构，并沿用①保存、②确认、③重置、④恢复的阅读顺序。

保留五种恢复机制的对照。

| 恢复方式                 | 恢复依据       | 主要代价      |
| -------------------- | ---------- | --------- |
| History Replay       | 完整历史消息     | 模型输入持续增长  |
| Context Compaction   | 历史摘要与近期信息  | 可能遗漏关键细节  |
| Structured Handoff   | 任务清单、进度及证据 | 需要维护状态结构  |
| Environment Snapshot | 工作区与环境快照   | 存储及恢复开销   |
| Event-based Recovery | 执行日志及外部回执  | 需要处理状态一致性 |

这些机制不是互斥关系，可以根据任务类型组合使用。

特别强调：只有确认 Checkpoint 已经成功持久化，才能安全进行计划中的上下文重置；突然故障则只能从此前已经提交的状态恢复。

### **报告核对任务的实际状态结构**

保留前几版的结构化任务状态示例：

```
{
  "task_id": "report_comparison_001",
  "checkpoint": 7,
  "status": "running",
  "completed": [
    "extract_report_a",
    "extract_report_b"
  ],
  "pending": [
    "verify_report_b_footnotes",
    "extract_report_c",
    "validate_final_table"
  ],
  "artifacts": [
    "workspace/report_a.pdf",
    "evidence/report_b.json"
  ],
  "verification": {
    "passed": 18,
    "failed": 2
  }
}
```

这里要说明任务状态不能只记录模型声称完成了什么，还应关联实际文件、原始证据与验收记录。

## **事件驱动与可靠执行**

从 ADK 的事件提交顺序进入状态机、中断恢复与保存成本分析。

### **正文内容：Google ADK 事件驱动 Runtime**

Google ADK 提供了 Runner、InvocationContext、Event、SessionService、ArtifactService 和 Callback 等实际工程接口。

### **Fig 4.3-13(a)：Google ADK Event Loop**

[Remember this: Agent state and memory with ADK | Google Cloud Blog](https://images.openai.com/static-rsc-4/HjJDYSGmS_9IqF_kyXVCDzhBv2bbPTEtPywnHHn3hZkA2gTvHvHE-8xn497RevQKFJlXGG-ni4884eBXz4Dbnpc_2F_ph8zcuS-nG7q5ABiKIs13uubrzHgryqciaFPL9VqA2tvgEoq140fkeek4_B3yYNz852MRtvMxDFTXZ8I?purpose=inline)

[cloud.google.com](https://cloud.google.com/blog/topics/developers-practitioners/remember-this-agent-state-and-memory-with-adk)

[Google ADK 官方 Runtime 文档](https://adk.dev/runtime/event-loop/)

| 对象                | 实际职责                  |
| ----------------- | --------------------- |
| Runner            | 驱动一次 Agent Invocation |
| InvocationContext | 本次调用的运行上下文            |
| Event             | 携带模型输出、工具结果及状态增量      |
| SessionService    | 管理事件与会话状态             |
| ArtifactService   | 保存文件及二进制产物            |
| Callback          | 在执行阶段插入控制逻辑           |

### **Fig 4.3-13(b)：Event 提交与 Agent 恢复时序**

[重绘图](images/harness-event-loop.png) · [Draw.io 源图](images/harness-event-loop.drawio)

Fig 4.3-13(b)：ADK 的 yield–commit–resume 教学时序。实际耐久性及事务保证取决于 SessionService 后端。

统一事件表达：

\\[ e_t= (\mathrm{content}\_t,\Delta S_t, \mathrm{artifact\\\_ref}\_t) \\]

\\[ S\_{t+1}=\operatorname{Apply}(S_t,\Delta S_t) \\]

这里需要区分模型上下文、Session 状态及长期 Task 状态，不能将它们直接等同。

### **长任务状态机**

[重绘图](images/harness-task-state.png) · [Draw.io 源图](images/harness-task-state.drawio)

完整保留 Fig 4.3-15，不因为采用 Google ADK 官方架构而删除。

Fig 4.3-15：任务生命周期状态机。返回路径分别标出工具返回或超时、审批后复核、事件恢复，以及验收失败后的修复。取消和不可恢复异常各有终止出口。

正文继续讲解 Waiting Tool、Waiting Human、Suspended、Verifying、Completed、Failed 和 Cancelled 等状态。

尤其需要介绍超时、重试、取消及外部操作的不确定结果。

以 Muse 会议邀请为例，如果网络响应超时，Harness 不能直接认为邀请没有发出，也不能无条件再次发送。

```
{
  "action_id": "meeting_invite_03",
  "task_id": "weekly_coordination",
  "approval_status": "approved",
  "execution_status": "unknown",
  "external_receipt": null
}
```

需要结合幂等键、外部服务状态查询和动作回执决定恢复方式。

Checkpoint 本身不提供外部操作的 Exactly-once 保证。只有外部服务支持相应的幂等机制或可靠状态查询，才能进一步控制重复执行风险。

### **Checkpoint 间隔与故障恢复成本**

完整继承 V7 的解析公式、可交互曲线和二维热力图。

设任务共有 \\(N\\) 步，每步独立发生中断的概率为 \\(p\\)，单步执行成本为1，单次 Checkpoint 保存成本为 \\(c\\)，保存间隔为 \\(k\\)。

完成连续 \\(k\\) 步所需的期望执行成本：

\\[ \mathbb E[T_k] = \frac{1-(1-p)^k}{p(1-p)^k} \\]

当 \\(N\\) 可被 \\(k\\) 整除时：

\\[ \mathbb E[T(k)] = \frac Nk \left[ \frac{1-(1-p)^k}{p(1-p)^k}+c \right] \\]

### **Fig 4.3-16(a)：Checkpoint 间隔与恢复成本**

[检查点间隔与成本曲线](../01-AgentWorkload/images/chapter-labs.html#checkpoint)

60步任务 · 解析概率模型

单步中断概率

**5%**

单次状态保存成本

**0.5**

最优候选间隔

# **4 步**

期望执行成本

# **75.8**

假设故障独立、失败步骤消耗完整执行时间、状态保存不失败，不计额外恢复延迟。

### **Fig 4.3-16(b)：最优 Checkpoint 间隔热力图**

[检查点参数热图，可切换视图](../01-AgentWorkload/images/chapter-labs.html#checkpoint)

由解析公式计算，不是实际 Agent 产品 Benchmark。

通过这一组仿真解释：Checkpoint 过于频繁会增加保存开销，间隔过长则会增加失败后的重复计算。

正式正文保留 Monte Carlo 故障注入的实验设定，用于进一步验证不同任务长度、状态保存成本及故障概率下的恢复行为。

# **4.3.4 任务验收与受控执行**

**核心问题：Agent 怎样保证任务真正完成？模型产生的动作又怎样被限制在用户授权与系统安全边界内？**

本小节将 V7 中的八个技术主题统一归置为可执行约束与环境反馈、任务验收与质量保证、权限控制与安全边界三个三级标题。

首先明确验收与安全之间的区别：验收关注任务结果是否正确，安全控制关注执行行为是否被允许。动作获得授权不代表执行结果正确，结果正确也不代表产生结果的过程符合授权。

## **可执行约束与环境反馈**

用 Codex 的工程实践说明约束、可观察证据和修复反馈如何接起来。

### **正文内容：OpenAI Codex Harness Engineering**

采用 OpenAI 于2026年2月11日公开的工程文章：

[Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)

在该工程案例中，团队的重点从直接编写代码转向建设 Agent 的工作环境、可访问知识、工具接口、架构约束、自动化测试及反馈机制。

保留 V7 中三个重要技术思想：

| 工程机制                   | 主要职责                   |
| ---------------------- | ---------------------- |
| Repository Knowledge   | 将项目知识组织为 Agent 可以访问的资源 |
| Environment Legibility | 让 Agent 能够理解真实运行环境     |
| Mechanical Enforcement | 将自然语言约束转换为可执行的检查规则     |

### **Fig 4.3-17：Codex 软件架构分层与依赖规则**

[AIエージェント時代のハーネスエンジニアリングとは - Speaker Deck](https://images.openai.com/static-rsc-4/rD6af5Y96XvXnTowYhQe6OKJaJxWJGP--WGGvNbvK6616KG3RuWxvM9Kz2Ee3I8nCiewT9SspuEqatgCQXQwzHRCeacBB_GrGkbwRpkzOCyjv6geOc_xcviZhOmVOarddr0yqDHmlypkbf3-N7kpMjUsgIsMM32Ed3Fcwkx3nBk?purpose=inline)

[speakerdeck.com](https://speakerdeck.com/tame/aiezientoshi-dai-nohanesuenziniaringutoha)

Fig 4.3-17：OpenAI Codex 软件架构约束，官方原图定位。

[官方文章：Enforcing architecture and taste](https://openai.com/index/harness-engineering/#enforcing-architecture-and-taste)

直接围绕官方原图解释真实软件依赖约束。

例如，将实际软件依赖边集合定义为 \\(D\_{\mathrm{actual}}\\)，将允许的依赖集合定义为 \\(D\_{\mathrm{allowed}}\\)，则验收条件为：

\\[ D\_{\mathrm{actual}}\subseteq D\_{\mathrm{allowed}} \\]

当代码违反架构规则时，Linter 或结构测试可以返回具体违规位置，Agent 再针对错误进行修复。

需要解释不同约束层次。

| 约束                      | 实现方式              |
| ----------------------- | ----------------- |
| Prompt Constraint       | 项目指令与自然语言规则       |
| Schema Constraint       | JSON Schema 与类型系统 |
| Architecture Constraint | Linter、模块依赖检查     |
| Execution Constraint    | 单元测试、集成测试、性能测试    |
| Acceptance Constraint   | 完整任务交付物验收         |

这部分体现 Harness 的重要价值：将部分依赖模型理解和遵循的软约束，转换为确定性的程序检查。

### **Fig 4.3-18：Codex 的知识环境与运行环境**

[Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)

(a) Repository Knowledge

[工程技术：在智能体优先的世界中利用 Codex | OpenAI](https://images.openai.com/static-rsc-4/JEGKOZvH5FFwrQOghcFAH7XGUur7Krb5tOhirAsjJdTCFps5aSfrO0JZ56LDac7tzli3tqh1yiqxp1xvOVQH-pJtrfv9NwNjNkWQCpa5QYsRRGn82joVpRRwSELa01QqMEcAI8pA95Q9Owt_P0Kp8LCOehXMJks5gnzN3o0dtzc?purpose=inline)

(b) Application Legibility

原始出处：

[We made repository knowledge the system of record](https://openai.com/index/harness-engineering/#we-made-repository-knowledge-the-system-of-record)

[Increasing application legibility](https://openai.com/index/harness-engineering/#increasing-application-legibility)

保留官方文章中的实际仓库目录组织、应用运行环境及可观测性材料。如果原文以代码块或目录树呈现，则截取真实区域，不另造所谓的官方架构图。

### **Environment Legibility：面向 Agent 的环境可观测性**

将原 V7 4.3.5 中的 Environment Legibility 完整前移至此处，不再另外作为 Harness 工程优化下的独立主题。

Harness 不仅需要提供执行工具，还需要使模型能够读取工具产生的真实结果。

| 环境      | Action         | Observation             |
| ------- | -------------- | ----------------------- |
| 文件系统    | Read、Write     | 文件内容、路径及版本              |
| Shell   | Execute        | stdout、stderr、Exit Code |
| Browser | Navigate、Click | DOM、Screenshot          |
| 应用系统    | API Call       | JSON、业务状态               |
| 计算系统    | Execute Test   | Metrics、Trace、测试结果      |
| 多模态模型   | Generate       | 图像、视频及质量反馈              |

### **Fig 4.3-34：环境可观测性与修复闭环**

[重绘图](images/harness-observability.png) · [Draw.io 源图](images/harness-observability.drawio)

保留 V7 原创综合图，原图号不变，内容归置到当前小节。

Fig 4.3-34：环境观测、信息转换、上下文构建、模型决策与授权执行的闭环。

保留报告脚注漏读的结构化反馈：

```
{
  "status": "verification_failed",
  "check": "parameter_count_consistency",
  "expected": "total_parameters",
  "observed": "active_parameters",
  "source": {
    "file": "report_b.pdf",
    "page": 12,
    "table": 3,
    "footnote": 2
  },
  "repair_action": "inspect_footnote"
}
```

这种反馈不仅说明验收失败，还指出了错误类型、实际位置、原始证据与可能的修复动作。

这正是 Codex Harness Engineering 中环境建设与机械化反馈的系统价值。

## **任务验收与质量保证**

沿实际应用的产物验证说明验收成本、通过率与重复执行可靠性。

### **正文内容：从生成成功到任务成功**

| 成功层次              | 判断依据        |
| ----------------- | ----------- |
| Model Success     | 模型正常返回      |
| Execution Success | 工具成功执行      |
| Task Success      | 实际交付物满足验收条件 |

模型生成了技术对比表，不代表表格已经通过数值一致性、来源、单位和版本检查。

程序正常退出，也不代表计算结果一定正确。

因此，Harness 需要相对独立的任务验收机制。

### **Fig 4.3-19：Generator–Evaluator–Feedback**

[重绘图](images/harness-verification.png) · [Draw.io 源图](images/harness-verification.drawio)

Fig 4.3-19：独立验收与失败修复反馈。验收标准来自任务定义，验收器检查实际产物，由 Controller 决定交付、修复或终止。

统一数学表达：

\\[ x_k=\mathcal F\_\theta(G,C_k) \\]

\\[ v_k=\mathcal V(x_k,G,E) \\]

当所有必须通过的验收项满足要求时：

\\[ \operatorname{Accept}(x_k) =\bigwedge\_{i=1}^{m}V_i(x_k) \\]

验收失败且仍具备修复条件及预算时：

\\[ C\_{k+1}=\mathcal B(C_k,v_k) \\]

Evaluator 可以采用确定性程序、环境测试、独立模型或人工判断。

Generator 与 Evaluator 不一定必须使用不同基础模型，关键是验收依据、执行过程和判定机制具有相对独立性。

### **Anthropic 长任务应用开发实践**

完整保留 V7 中的二维复古游戏编辑器案例。

[Anthropic — Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)

其任务包含关卡编辑、Sprite Editor、实体行为及游戏测试模式。Harness 通过 Planner、Generator、Evaluator 组织应用开发及浏览器验收。

| 模块        | 实际职责                 |
| --------- | -------------------- |
| Planner   | 生成任务规格、功能目标及验收标准     |
| Generator | 分阶段生成应用              |
| Evaluator | 通过浏览器及实际操作检查功能、视觉与质量 |

### **Fig 4.3-20：Solo Agent 与 Full Harness 实际产物**

[组图预览](images/harness-app-eval.png) · [Draw.io 源图](images/harness-app-eval.drawio)

[AI 코딩 에이전트의 천장을 깨는 법: Anthropic의 멀티 에이전트 하네스 설계         - 박재홍의 실리콘밸리](https://images.openai.com/static-rsc-4/-7oKlNwdFR4Lju5glvSnDSTQ7a9KVfDQfaL3OYfjHr1YDCFYuKq0DSaM00r1RK48cxZONdwq6Z-UpxSlIsILI_wIva9F5RxB17sUzUvGVqaD-cHXnC1GnlofYEa4g4uPcUJu6gm-w62q1VHJtXkBCT13OiiMxUGzrLvHCjaAP1A?purpose=inline)

(a) Solo Harness

[官方原图](https://assets.claude.com/24472c85629a6c82a092f25def4a659042be1f7c.png?fit=max\&fm=webp\&q=70\&w=2560\)

[Harness design for long-running application development](https://www.anthropic.com/research/harness-design-long-running-apps)

(b) Full Harness

[官方原图](https://assets.claude.com/c05aa3ef8daaf0ef3d0dba66d6480ab753e9cbaa.png?fit=max\&fm=webp\&q=70\&w=2560\)

保留 V7 所整理的官方案例数据及其成本分析。

Claude Opus 4.5 · Anthropic 游戏编辑器案例

Solo Agent

# **20 分钟**

**$9**

核心游戏交互存在错误，主要操作无法正常完成。

Full Harness

# **6 小时**

**$200**

实现更多可用功能与实际游戏运行能力，但仍有部分缺陷。

**执行时间**

Solo

20 分钟

Full

360 分钟

**执行成本**

Solo

9 美元

Full

200 美元

V7 引用的官方工程案例：完整 Harness 的时间约为18倍，成本约为22.2倍。属于特定任务的结果，不是通用性能比例。

正文需要分析质量改善与新增模型调用、浏览器测试、验收、修复及环境等待成本之间的权衡。

还要保留 Evaluator 本身可能出现误判的问题：模型评价器同样需要测试和校准，不能假定独立 Evaluator 一定正确。

### **Agent Evals 与重复执行可靠性**

采用 Anthropic 的 Agent Evals 工程文章，不另行绘制重复的解析曲线。

### **Fig 4.3-21：Pass\@k 与 Pass^k**

[Deep dive — Anthropic: Demystifying evals for AI agents — AI & Agent Evaluation](https://images.openai.com/static-rsc-4/LZ1XCZzRkw3r4vtIDt6k6Xc6foxDr0u9-Aa3oHCML5jv4jXmSPn4C3xHHh6z2p2ZaciXrVEoL-yd9wBh0TLmR5rsOCnM3r3ZHPsaCN6_EuCfgbii0vZw-lNweB1iiwf3PsAF_5P3mhizuDtNQcavKyakPFg7VP3MUP3BcxuJL0A?purpose=inline)

[ai-eval.org](https://ai-eval.org/deep-dive/anthropic-demystifying-evals-for-ai-agents)

[官方 PNG 原图](https://assets.claude.com/3ddac5be07a0773922ec9df06afec55922f8194a.png) · [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)

在单次成功概率为 \\(p\\)、各次试验独立且成功概率相同的条件下：

\\[ \operatorname{Pass@}k=1-(1-p)^k \\]

\\[ \operatorname{Pass}^{k}=p^k \\]

当 \\(p=80\\%\\) 时：

| 运行次数 | 至少一次成功 | 所有运行成功 |
| ---- | ------ | ------ |
| 1    | 80.00% | 80.00% |
| 2    | 96.00% | 64.00% |
| 3    | 99.20% | 51.20% |
| 5    | 99.97% | 32.77% |
| 10   | 接近100% | 10.74% |

这部分只解释 Harness 任务验收与生产可靠性，不重新展开第五章的完整评测体系。

实际 Agent 失败可能具有相关性，公式中的独立试验假设必须明确。

## **权限控制与安全边界**

从产品隔离、审批和凭证路径说明策略如何落到外部动作。

### **正文内容：Meta Muse Hatch Harness**

保留 V7 中信息量最大的 Meta Muse 官方系统架构原图。

### **Fig 4.3-22：Meta Muse 完整安全架构**

[MetaのAI「Muse」は一人1台のクラウドPCで動く：2 vCPU・約8GBメモリーの専用VMをどう使うのか | XenoSpectrum](https://images.openai.com/static-rsc-4/YBPUDGd6mjeBLITI1z_RwWq9FMoERM6Ghj9MV5bWxDwjdQ5ksiDpXL57UV3sHFhOjnlPaEPp-ZzZJqr7kMmFL_QEkGaKonz12tpjd1d53jHpwL4-fqcOiI7gxPoSaVUzQpxPQRLLT6Ec_ULUCPP5t_0W-68XjsbEOpQJYfGsGjI?purpose=inline)

[xenospectrum.com](https://xenospectrum.com/meta-muse-cloud-runtime-observed-resources/)

[官方高清原图](https://muse.ai/_next/image?q=75\&url=%2F_next%2Fstatic%2Fimmutable%2Fmedia%2Fsystem-architecture.1xqg466-0xllb.png\&w=3840\)

[官方工程文章：How We Built Safety Into Muse](https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse)

围绕官方图直接讲解：

| 实际模块                      | 主要职责             |
| ------------------------- | ---------------- |
| Hatch Daemon              | 核心 Agent Harness |
| Runtime Cell              | 隔离运行进程与工具        |
| Workspace & Memory        | 任务文件与相关持久状态      |
| Inference Proxy           | 连接基础模型推理服务       |
| Hatch Safety              | 提供安全风险检查信号       |
| Secure Credential Storage | 隔离外部服务真实凭证       |
| Sentinel                  | 评估及控制外部操作        |
| User Controls             | 用户授权、审批及交互       |
| Persistent Storage        | 保存持续使用的数据        |
| External Services         | 日历、邮件及其他外部服务     |

保留 V7 中 `systemd-nspawn`、Linux 权限、网络隔离、专用 VM 与凭证代理的技术内容。

正文结合原图解释三个系统边界：

第一，模型推理服务与实际执行环境分离；第二，Agent 运行域与可信安全域分离；第三，真实外部服务访问受到独立策略和凭证控制。

回到 Muse 四周会议协调案例，说明 Agent 提出会议安排、用户批准以及实际发送邀请并不是同一个动作阶段。

### **Fig 4.3-23：外部动作授权与系统信任边界**

[重绘图](images/harness-trust.png) · [Draw.io 源图](images/harness-trust.drawio)

完整保留 V7 原创通用安全架构图。它不是 Muse 原图的替代，而是解释不同厂商共同的授权语义。

Fig 4.3-23：动作提议、权限检查、人工审批、复核执行及回执。人工审批属于条件分支，并非所有工具必须经过。

统一数学表达：

\\[ d_t=\mathcal G(a_t,S_t,P_u) \\]

\\[ d_t\in \\{\mathrm{Allow},\mathrm{Deny},\mathrm{Approval}\\} \\]

保留以下具体工程问题：

- 网页、邮件、文件中的不可信内容不能自行改变用户授权。
- 用户批准的是具体动作及其约束。
- 外部状态变化后，需要重新检查已有审批的适用性。
- 真实服务凭证不直接暴露给模型。
- 实际执行结果通过回执和审计记录保存，供后续任务恢复。

### **Anthropic Claude Code Auto Mode**

[Anthropic 原始结果](https://www.anthropic.com/research/claude-code-auto-mode#results)给出仅第一阶段和完整两阶段的端到端分类数据。正文表格保留三套测试集的样本量和各自的误拦截率或漏拦截率。

继续采用 Anthropic 的官方双层安全架构及两阶段检查机制。

### **Fig 4.3-24：Claude Code Auto Mode**

[Claude Code auto mode: a safer way to skip permissions \ Anthropic](https://images.openai.com/static-rsc-4/GEX18ZCB-fY4-jw597DArKvDzy5bXPZDpWAB62aj_PjocGg-szr66Hb-bMbHj36ya_pwY3wcqCToX3de0CP8QLdeu7WD07dHI19bGJzzrCa0uOIOQfWzIRt639u_qRY9Bw55eTP_oY04qAhIqL-uKb4aeP7FTbJxspnW5t9IjLs?purpose=inline)

(a) System Architecture

[官方原图](https://assets.claude.com/05f268391243c60c3f725c26151eed7b0b531e86.png)

[Claude Code Auto Mode: How Cloud Auto-Fix Changes PR Workflows - Verdent Guides](https://images.openai.com/static-rsc-4/WhYTvkp046PBGbI2yk-DV9EFo870_nLuSqPPyYDrD6BcuXAPMQBRFj2G3vA64hSS2zHAF4IHdSuK6VtROiRdIlxo_4zUEeZoOjJBEqJPHVlolMV_8Ovvd5EEE9vmzlIlQ3IF7ZpLmDqohxAMAXK-ufADDq0rn_qDOQ0gFlTKAYA?purpose=inline)

(b) Two-stage Pipeline

[官方原图](https://assets.claude.com/58a83df591dc5a2344a65216d4f8eaee3c074fa1.png)

[Anthropic 官方工程文章：How we built Claude Code auto mode](https://www.anthropic.com/research/claude-code-auto-mode)

正文解释输入侧 Prompt Injection 检测、输出侧动作风险检查以及操作系统级 Sandbox。

保留 V7 所引用的两阶段分类器实验结果。

### **安全性与可用性的实际权衡**

第一阶段

完整两阶段流程

0%5%10%15%20%正常流量误拦截真实越权倾向动作漏检合成数据泄露漏检

沿用 V7 引用的官方数据。三个测试集分别包含10,000、52及1,000个样本，误拦截和漏检越低越好。

完整两阶段流程降低正常动作的误拦截，但同时增加了部分风险动作的漏检。

因此，概率性模型分类器不能替代确定性的权限边界及必要的人工审批。

同时完整保留 Anthropic 的另一篇工程文章：

[How we contain Claude across products](https://www.anthropic.com/research/how-we-contain-claude)

| 产品            | 执行环境        | 主要安全机制             |
| ------------- | ----------- | ------------------ |
| Claude.ai     | 云端临时计算环境    | 容器及租户隔离            |
| Claude Code   | 本地开发环境      | OS Sandbox、文件及网络策略 |
| Claude Cowork | 面向知识工作的隔离环境 | VM、凭证代理与会话权限       |

### **Google Gemini CLI Policy Engine**

保留真实配置形式，用于解释确定性策略匹配及优先级。

```
[[rule]]
toolName = "run_shell_command"
commandPrefix = "git"
decision = "ask_user"
priority = 100
```

[Gemini CLI 官方 Policy Engine 文档](https://geminicli.com/docs/reference/policy-engine/)

策略系统可以根据工具名称、参数、审批模式及优先级返回 Allow、Deny 或 Ask User。

这与 Manus 的生成约束、Claude 的概率性风险分类器以及 Muse 的 Sentinel 并不矛盾，它们可以共同组成多层防御。

### **Google Agent Identity 与 Agent Gateway**

[重绘图](images/harness-gateway.png) · [Draw.io 源图](images/harness-gateway.drawio)

保留 Google Agent Identity、Registry、Gateway 的工程架构，并使用 V7 已修正主数据流的 Fig 4.3-25。

Fig 4.3-25：Agent Gateway 主数据流与控制流。原创逻辑图，不代表 Google 实际网络拓扑。

技术依据：

[Google Agent Gateway](https://docs.cloud.google.com/gemini-enterprise-agent-platform/govern/gateways/agent-gateway-managed-overview)

[Google Agent Identity](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/runtime/agent-identity)

本部分只介绍单 Agent 的身份与外部资源访问边界，不提前展开企业级 Agent Fleet 管理。

最终保留完整的业界技术对照。

| Harness               | 技术机制                      | 工程侧重点        |
| --------------------- | ------------------------- | ------------ |
| Manus                 | Tool Masking              | 生成阶段的动作空间控制  |
| Gemini CLI            | Policy Engine             | 确定性权限规则      |
| Claude Code           | Sandbox、分类器与审批            | 自主执行和风险控制    |
| Muse                  | Sentinel、凭证隔离             | 真实外部动作及可信边界  |
| Codex                 | Sandbox Policy、结构测试       | 执行限制与工程验收    |
| Google Agent Platform | Identity、Registry、Gateway | 运行时身份与资源访问控制 |

# **4.3.5 Harness 工程优化**

**核心问题：在基础模型参数不变的情况下，怎样通过优化 Harness 提升任务质量、计算效率与执行可靠性，并适配持续演进的基础模型？**

这一小节保留 V7 中全部计算分析、实际实验数据、Model–Harness Fit、开源 Harness、Skill 与确定性检查器，以及异构模型执行和 Runtime 分层。

不再拆分成13个独立三级标题，而是归入上下文与执行效率、Model–Harness 适配、异构执行与系统演进三个三级标题。

## **上下文与执行效率**

对比全文回填与文件外置，分别计量逻辑输入、缓存命中、重算和传输。

### **正文内容：Manus 文件外置与知识工作集**

[重绘图](images/harness-working-set.png) · [Draw.io 源图](images/harness-working-set.drawio)

完整保留 Manus 工程文章中五项具有系统价值的实践。

| Manus 工程实践                              | Harness 技术意义          |
| --------------------------------------- | --------------------- |
| Design Around the KV-Cache              | 减少多轮模型调用的重复计算         |
| Mask, Don't Remove                      | 保持工具定义稳定，控制动作空间       |
| Use the File System as Context          | 将长工具输出外置到可回读资源        |
| Manipulate Attention Through Recitation | 将任务目标及待完成事项重新置于模型可见范围 |
| Keep the Wrong Stuff In                 | 保留有价值的失败轨迹与修复依据       |

[Manus — Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/46yag9qXZHUYkinJgeJozh)

其中 Tool Masking 已在4.3.2解释，失败轨迹将在 Model–Harness 适配中展开。本部分集中讲解文件外置、Active Context、知识引用及 Prefix Cache。

### **Fig 4.3-26：文件系统作为外部上下文**

[Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

[manus.im](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

Fig 4.3-26(a)：Use the File System as Context，Manus 官方原图定位。

[官方 PNG 原图](https://d1oupeiobkpcny.cloudfront.net/user_upload_by_module/markdown/310708716691272617/sBITCOxGnHNUPHTD.png)

正文解释，PDF、网页、长日志和工具结果不需要全部驻留于每次模型调用的上下文中。Harness 可以保存原始资源，在需要时通过文件引用重新获取。

继续保留 V7 从早期《上下文与知识增强》中融合进来的知识工作集原创图。

Fig 4.3-26(b)：Harness 的知识工作集。外部资源实际访问仍需要通过经过授权的工具，图中省略该辅助执行路径。

这里保留原来的知识管理抽象。

| 对象                  | 含义                 |
| ------------------- | ------------------ |
| Active Context      | 当前真正输入模型的信息        |
| Working State       | 当前任务进度、摘要与证据引用     |
| Workspace           | 原始文件、工具结果及中间产物     |
| External Knowledge  | 互联网、数据库及外部服务       |
| Knowledge Reference | 用于重新访问原始证据的位置与版本信息 |

需要说明，文件外置不等于无损知识压缩。如果外部网页发生变化、文件被删除、资源权限改变，知识引用可能无法恢复原始证据。因此需要保存适当的版本、文件快照或哈希。

**知识可以持续积累，但模型当前可见的信息工作集可以保持相对有限。**

### **Manus Prefix Cache 与模型计算优化**

继续采用 Manus 官方 KV Cache 技术图。

[mbgsec.com](https://www.mbgsec.com/_archive/2025-07-20-context-engineering-for-ai-agents-lessons-from-building-manus/)

**Fig 4.3-27：Design Around the KV-Cache。**

[官方 PNG 原图](https://d1oupeiobkpcny.cloudfront.net/user_upload_by_module/markdown/310708716691272617/OhdKxGRSXCcuqOvz.png)

正文保留以下工程机制：

- 稳定 System Prompt 与工具定义。
- 保持序列化结果一致。
- 避免无必要地修改早期历史。
- 分析文件外置、Compaction 与前缀复用之间的关系。
- 逐轮记录逻辑输入量、实际缓存命中量与新计算量。

文件外置减少模型需要接收的逻辑信息，而 Prefix Caching 减少已有输入的重复计算。两者不能混为一谈。

### **Fig 4.3-28(a)：全文回填与文件外置**

「上下文与执行效率」正文主图，[导出图](images/harness-input-structure.png) · [Draw.io 源图](images/harness-input-structure.drawio)。

上半部分按步骤累积三份报告。下半部分保留文件引用 R1、R2、R3，由工作区返回当前证据。颜色对应同一份报告及其证据，色块宽度用于表示输入结构。

色块宽度不表示 token 长度。循环的规划与最终复核读数，以及前缀命中和回读成本，读正文相邻算例。

### **LLMSys 贯穿模型计算分析**

完整保留原稿固定轨迹，不重新生成一组新的实验数字。

每次固定指令及任务输入为1,000 Token，每份报告为4,000 Token，每个文件索引为50 Token，每份当前证据为250 Token。

| 模型调用           | 全文回填       | 文件外置      |
| -------------- | ---------- | --------- |
| 规划             | 1,000      | 1,000     |
| 提取报告1          | 5,000      | 1,300     |
| 提取报告2          | 9,000      | 1,350     |
| 提取报告3          | 13,000     | 1,400     |
| 最终复核           | 13,000     | 1,900     |
| **累计输入 Token** | **41,000** | **6,950** |

### **Fig 4.3-28(b)：累计逻辑输入量**

[文件外置的输入与回读算例](../01-AgentWorkload/images/chapter-labs.html#external)

全文回填

# **41,000**

文件外置

# **6,950**

全文回填文件外置

01.5万3万4.5万规划报告1报告2报告3复核

**累计逻辑输入减少83.05%。**

原稿固定轨迹解析结果，不代表 Manus 产品实测，不含额外证据选择轮次。

继续保留两个 LLMSys 贯穿模型。

LLMSys-50B Dense

# **50B**

每 Token 激活参数

**约50B**

LLMSys-500B-A40 MoE

# **500B**

每 Token 激活参数

**约40B**

定义第 \\(t\\) 次模型调用的逻辑输入量为 \\(L_t\\)，实际缓存命中量为 \\(L\_{c,t}\\)。

\\[ L\_{n,t}=L_t-L\_{c,t} \\]

\\[ L\_{\mathrm{logical}}=\sum_t L_t \\]

\\[ L\_{\mathrm{new}}=\sum_t(L_t-L\_{c,t}) \\]

主要参数化线性层计算量近似为：

\\[ F\_{\mathrm{linear}} \approx2P\_{\mathrm{active}}L\_{\mathrm{new}} \\]

保持 V7 已经修正的缓存上界分析。

在首轮冷启动、只复用相邻模型调用的输入前缀、不计此前输出 Token 复用的条件下：

全文回填的理想缓存命中上界：

\\[ L\_{c,\max}^{\mathrm{full}} =1000+5000+9000+13000 =28000 \\]

文件外置的理想缓存命中上界：

\\[ L\_{c,\max}^{\mathrm{file}} =1000+1300+1350+1400 =5050 \\]

上述上界假设相邻调用的较短输入部分完全一致。

### **Fig 4.3-28(c)：文件外置与前缀复用联合仿真**

[文件外置与前缀复用仿真](../01-AgentWorkload/images/chapter-labs.html#external)

冷启动、相邻调用输入前缀复用模型。

全文回填可复用前缀利用比例

**100%**

文件外置可复用前缀利用比例

**50%**

**全文回填**

13,000 Token

累计逻辑输入缓存命中率：68.3%

**文件外置**

4,425 Token

累计逻辑输入缓存命中率：36.3%

新计算 Token

缓存命中 Token

50B Dense · 全文回填

# **1.300 PFLOP**

文件外置：0.443 PFLOP

500B-A40 MoE · 全文回填

# **1.040 PFLOP**

文件外置：0.354 PFLOP

仅估算主要参数化线性层，不包含 Attention、Decode、通信、工具回读及其他系统开销。

特别保留 V7 的重要修正结论：

在该固定轨迹和缓存假设下，即使全文回填达到理想缓存复用上界，其实际新计算量也不少于13,000 Token，仍然高于文件外置完全不命中缓存时的6,950 Token。

但是其他任务可能因为文件外置引入额外模型调用、重复搜索和证据回读，产生不同的系统权衡。

对于采用标准因果 Full Attention 的模型，继续保留 Attention 主体计算公式：

\\[ F\_{\mathrm{attn},t} \approx4N_lH_qd_h \left[ L\_{n,t}L\_{c,t} +\frac{L\_{n,t}(L\_{n,t}+1)}2 \right] \\]

其中 \\(N_l\\)、\\(H_q\\)、\\(d_h\\) 分别表示层数、Query Head 数和 Head Dimension。

对于 MLA、稀疏 Attention 和混合模型架构，应使用全书对应参考模型定义的实际计算公式，不将上述 Full Attention 公式直接套用到所有模型。

最终 Fig 4.3-28 保留三个子图：输入结构变化、累计输入曲线及前缀复用计算成本。

### **Anthropic Brain–Hands 解耦后的实际时延**

完整保留 V7 的 Anthropic Managed Agents 性能改善数据。

在 Harness 与执行环境共置的架构中，模型推理可能需要等待 Container 初始化。解耦之后，模型可以先执行推理，实际工具需要运行时再创建 Sandbox。

### Brain–Hands 解耦前后的首次响应时间

[Anthropic Managed Agents](https://www.anthropic.com/research/managed-agents) 报告 P50 TTFT 约下降 60%，P95 下降超过 90%。正文将该读数用于解释按需启动 Sandbox 怎样改变首 token 的关键路径。初次执行工具与最终交付分别计时。

保留此前建立的完整任务成本抽象：

\\[ C\_{\mathrm{task}}= C\_{\mathrm{model}} +C\_{\mathrm{tool}} +C\_{\mathrm{sandbox}} +C\_{\mathrm{state}} +C\_{\mathrm{verify}} \\]

对于串行执行：

\\[ T\_{\mathrm{task}}= T\_{\mathrm{model}} +T\_{\mathrm{tool}} +T\_{\mathrm{wait}} +T\_{\mathrm{recovery}} +T\_{\mathrm{verify}} \\]

对于存在并行工具调用、并发模型生成与异构执行的系统，按照实际任务依赖及关键路径计算，而不是直接将全部资源时间相加。

## **Model–Harness 适配**

结合厂商案例与 Harness-Bench，分析模型更换后哪些机制值得保留和验证。

### ARC-AGI-3 公开集上的 Harness 对照

[OpenAI 基准报告](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/) 用 GPT-5.6 Sol 对照官方 Harness 和联合启用 retained reasoning 与 context compaction 的 Responses API Harness。得分从 13.3% 提升至 38.3%，输出 token 降至约六分之一。正文表格直接列出这两项读数。

这一案例需要传递的重要观点是：Harness 优化不仅能够降低系统资源消耗，还可能通过合理的上下文组织和执行策略，提高相同模型在特定任务中的实际表现。

### **Anthropic：基础模型升级与 Harness 重新适配**

完整保留 Sonnet 4.5 与 Opus 4.5 的 Context Reset 对照案例。

Anthropic 在特定长任务实践中，针对 Sonnet 4.5 接近上下文限制时提前结束工作的行为，引入 Context Reset 补偿机制。

换用 Opus 4.5 后，该案例中的问题不再明显，原有补偿机制可能成为额外负担。

### **Fig 4.3-31：Model–Harness Fit**

[重绘图](images/harness-adaptation.png) · [Draw.io 源图](images/harness-adaptation.drawio)

Fig 4.3-31：基础模型升级与 Harness 简化。仅表达特定补偿机制的变化，不意味着新模型不需要上下文管理。

技术依据：[Anthropic 长任务 Harness 工程文章](https://www.anthropic.com/research/harness-design-long-running-apps)

继续保留完整 Agent 的系统表达：

\\[ \mathcal A=(M\_\theta,H,E,T,V) \\]

\\[ Q\_{\mathrm{task}} =f(M\_\theta,H,E,T,V) \\]

在任务质量约束下选择适合当前基础模型的 Harness：

\\[ H^\*(M) =\arg\min_H C(M,H) \\]

\\[ \text{s.t.}\quad Q(M,H)\geq Q\_{\min} \\]

| 基础模型能力变化   | Harness 需要重新评估的机制             |
| ---------- | ----------------------------- |
| 长上下文利用能力提升 | Context Reset 与 Compaction 策略 |
| 工具调用能力提升   | 工具格式及选择补偿机制                   |
| 规划能力提升     | 强制任务分解的必要性                    |
| 自我检查能力提升   | Evaluator 调用频率                |
| 多模态能力提升    | 模态转换与中间处理步骤                   |

Harness 设计不是不断增加模块，而是在系统质量、安全及可靠性约束下选择适合当前模型的运行机制。

### **Harness-Bench：真实 Model–Harness 配对研究**

继续采用 V7 已选定的主要学术论文。

[Harness-Bench V2](https://arxiv.org/html/2605.27922v2)

V7 引用的论文版本包含300个任务，其中274个通用任务和26个多模态任务，研究不同基础模型与七种 Harness 的实际配对表现。

### **Fig 4.3-32(a)：Harness-Bench Evaluation Pipeline**

[Agentic AI Benchmarks Guide: What They Are, How They Work, and Why They Aren't Enough](https://images.openai.com/static-rsc-4/MBcEIwe_plc9ViJ-zfEPURo70UW_e1F6ep7fqEKyBvZ-222M9g1c8tdSl1cjMc_oQVlxyO8YEHpxSFbQnRaoaK-5EE5LoO-997wozcqh3g7iZsYjHSFgkjzmwlH7PlutDTIMic7KcJ43dWLl4gRCS-Br1l43TWDLUlDXgU5P1fM?purpose=inline)

[kili-technology.com](https://kili-technology.com/blog/agentic-ai-benchmarks-guide-what-they-are-how-they-work)

[论文 Figure 2 原始图片](https://arxiv.org/html/2605.27922v2/evaluation_pipeline.png) · [论文原文](https://arxiv.org/html/2605.27922v2#S3.F2)

直接采用论文原图，解释不同模型、Harness、隔离环境、实际任务产物、验收模块及安全 Gate 之间的关系。

保留评分机制：

\\[ Q_i=g_i\sum_jw\_{ij}x\_{ij} \\]

其中 \\(g_i\\) 为安全 Gate，\\(x\_{ij}\\) 为验收模块结果，\\(w\_{ij}\\) 为对应模块权重。

### Model–Harness 配对得分

[Harness-Bench v2 Table 2](https://arxiv.org/html/2605.27922v2#S4.SS2) 列出 274 个通用任务上十种模型与七种 Harness 的配对平均分。正文表格以粗体标出每行最高分。

### **Harness 交付质量与 Token 成本**

[Harness-Bench v2 Table 4](https://arxiv.org/html/2605.27922v2#S4.SS2) 汇总通用与多模态任务。正文表格选取平均分、完整交付率和 API token，用于比较质量与开销的排序。

| Harness     | 平均得分 | 完整交付率 | 平均 API Token |
| ----------- | ---- | ----- | ------------ |
| OpenCode    | 66.3 | 27.0% | 331K         |
| Hermes      | 65.8 | 26.6% | 310K         |
| OpenClaw    | 65.5 | 27.1% | 178K         |
| Claude Code | 65.5 | 24.6% | 288K         |
| Codex       | 65.3 | 23.8% | 372K         |
| Goose       | 62.0 | 26.1% | 249K         |
| Nanobot     | 59.7 | 24.1% | 637K         |
| 全部评测       | 64.3 | 25.6% | 338K         |

这些结果需要在论文实际任务、模型配对、Harness 版本和运行环境的约束下解读，不能直接作为商业 Agent 产品的能力排名。

### **Model–Harness 消融分析**

保留此前 V7 中用于 LLMSys 自身验证的实验设计。

Harness-Bench 说明不同 Harness 存在差异，而 LLMSys 消融实验需要进一步分析具体模块的贡献。

### **Fig 4.3-33：Harness 功能逐级增强**

[重绘图](images/harness-ablation.png) · [Draw.io 源图](images/harness-ablation.drawio)

Fig 4.3-33：Harness 逐级增强实验。虚线模块表示未启用相应机制。

| 配置 | 上下文管理 | 持久状态 | 自动恢复 | 执行时验收 |
| -- | ----- | ---- | ---- | ----- |
| H0 | 全文追加  | 无    | 无    | 无     |
| H1 | 文件外置  | 有    | 无    | 无     |
| H2 | 文件外置  | 有    | 有    | 无     |
| H3 | 文件外置  | 有    | 有    | 有     |

固定基础模型、PDF 快照、工具能力、任务目标、资源预算和外部最终评分器。

由于 H1 同时增加文件外置和持久状态，正式消融还需要分别关闭两个模块，分析独立贡献。

\\[ \Delta Q_i=Q(M,H\_{i+1})-Q(M,H_i) \\]

\\[ \Delta C_i=C(M,H\_{i+1})-C(M,H_i) \\]

继续保留原 V7 提出的四种真实实验可视化结果。

**(a) Model–Harness 完成率矩阵**

**(b) 质量—成本 Pareto**

**(c) 失败类型分解**

**(d) 任务时延 CDF**

以上是 V7 的实验布局要求，不是已取得的测试结果。

真实模型行为实验仍未执行，不能填入假想的任务完成率。

### **从失败轨迹到 Skill 与确定性检查器**

完整保留原稿中的脚注漏读案例。

Agent 多次核对技术报告时出现脚注遗漏、参数单位混淆或模型版本错误。工程改进可以落实到不同层次，而不一定需要重新训练模型。

| 失败问题         | Harness 改进  |
| ------------ | ----------- |
| 模型忘记读取脚注     | 增加 Skill 指令 |
| PDF 工具无法定位脚注 | 改进文档解析工具    |
| 参数单位转换错误     | 增加确定性计算程序   |
| 报告缺少来源       | 增加引用检查器     |
| 同类错误反复出现     | 增加回归测试      |

### **Fig 4.3-35：失败轨迹与 Harness 工程改进**

[重绘图](images/harness-skill.png) · [Draw.io 源图](images/harness-skill.drawio)

Fig 4.3-35：执行轨迹、失败诊断、候选机制、回归验证与 Harness 版本更新。

保留 V7 的具体 Skill 示例：

```
skill: verify_model_specification

trigger:
  - technical specification table
  - parameter count
  - attention configuration

procedure:
  - inspect table headers
  - read footnotes
  - normalize units
  - verify source version

acceptance:
  - every value has a source
  - every unit is explicit
  - missing values are marked
```

通过 Skill Metadata 发现相关技能，在任务匹配后按需加载完整指令及相关资源，这里继续保留 Progressive Disclosure 的思想。

但不重新展开 Reflexion、ReasoningBank、MemSkill 等论文的经验学习算法。自动发现失败模式、生成候选改进和系统自我进化仍属于4.5。

### **Deep Agents 可插拔 Harness**

完整保留 V7 的开源 Harness 软件架构。

OpenClaw 已在4.3.3介绍常驻 Gateway 与任务生命周期，本部分集中解释 Deep Agents 的可扩展性。

### **Fig 4.3-36(a)：Deep Agents 实际框架**

[Doubling down on Deep Agents](https://images.openai.com/static-rsc-4/XkiErLPNhr5XEjS9upH7NyEJpFnlbbZYidnhcP4PryvIpZqE-5gORREgNSbqRsn3P0bzwwMgI4GzQiYMyKP0Q13VhFbqoG28GCdDQCZW0ve5oNFGl2PGTfGdhd9d4_cLus7rz3xhkKxQBtNxf2OhM91rcB1DLogSpc_85v7Ajm4?purpose=inline)

[langchain.com](https://www.langchain.com/blog/doubling-down-on-deepagents)

[Deep Agents 官方技术页面](https://www.langchain.com/deep-agents) · [源码架构文档](https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md)

| 软件层次                | 实现职责                                                 |
| ------------------- | ---------------------------------------------------- |
| LangGraph Runtime   | Graph Execution、State、Checkpoint、Streaming、Interrupt |
| LangChain Agent     | Model、Tools 与 Agent Loop                             |
| Deep Agents Harness | Filesystem、Context、Skills、Model Profile 及扩展机制        |

### **Fig 4.3-36(b)：可插拔软件分层**

[重绘图](images/harness-middleware.png) · [Draw.io 源图](images/harness-middleware.drawio)

Fig 4.3-36(b)：Deep Agents、LangChain、LangGraph 软件分层。省略属于4.4的多 Agent 协同组件。

正文重点解释 Middleware、Hook、Backend 与 Model Profile 如何成为可替换的 Harness 能力。

Middleware 可以在模型调用前调整输入、在工具执行前检查权限、在工具返回后处理上下文与状态。

这使 Model–Harness Fit 不只是一种理论认知，也具有实际的软件实现基础。

## **异构执行与系统演进**

以多镜头生成说明计算、局部重试与全局验收，并连接持久运行基础设施。

### **正文内容：异构基础模型 Harness**

考虑到 LLMSys 的全书范围不仅包括 LLM，还包括多模态、Diffusion、视频、语音及世界模型，因此完整保留 V7 的异构模型执行案例。

用户要求生成一个包含四个镜头的产品演示视频，并满足主体、风格、镜头内容和最终质量要求。

Harness 需要管理不同基础模型的实际输入、输出、计算成本及任务依赖。

| 模型            | 主要计算对象                    |
| ------------- | ------------------------- |
| LLM Planner   | 输入 Token、Storyboards、镜头条件 |
| Video DiT     | 视频 Latent、多步去噪计算          |
| VLM Evaluator | 视频帧、视觉理解、质量评价             |
| 视频处理工具        | 编码、拼接、帧序列及最终产物            |

### **Fig 4.3-37(a)：异构模型 Harness**

[重绘图](images/harness-video.png) · [Draw.io 源图](images/harness-video.drawio)

Fig 4.3-37(a)：LLM、Video DiT、VLM 的异构模型 Harness，继承 V7 的模型计算、局部重试及全局验收结构。①～⑦为阅读顺序，③④可以并行执行。

DiT 预测和 Denoising Scheduler 更新分别成框，最后一步的 latent 进入 VAE Decode。镜头 3 局部验收失败时，反馈携带镜头 ID 回到 Task Scheduler。已通过的镜头保留在 Artifact Store，全部通过后由 Assembly 拼接。

全局验收失败时，则根据镜头依赖关系进行更大范围的修复。

这是一种教学架构，并非某个商业视频 Agent 未公开的内部模型结构。

### **Fig 4.3-37(b)：局部重试与全量重试**

[视频局部重试离散事件仿真](../01-AgentWorkload/images/chapter-labs.html#retry)

完整保留 V7 的解析仿真。

假设 \\(N\\) 个镜头中有 \\(b\\) 个未通过验收，每个镜头生成成本为 \\(C\_{\mathrm{shot}}\\)。

全量重试：

\\[ C\_{\mathrm{full}}=2NC\_{\mathrm{shot}} \\]

局部重试：

\\[ C\_{\mathrm{local}}=(N+b)C\_{\mathrm{shot}} \\]

若共有 \\(w\\) 个并行生成资源，每个镜头耗时为 \\(t_g\\)，则：

\\[ T\_{\mathrm{full}} =2\left\lceil\frac{N}{w}\right\rceil t_g \\]

\\[ T\_{\mathrm{local}} = \left( \left\lceil\frac{N}{w}\right\rceil+ \left\lceil\frac{b}{w}\right\rceil \right)t_g \\]

### **异构模型 Harness 局部重试仿真**

解析计算 · 假设失败镜头重试一次后通过

镜头总数

**4**

未通过验收的镜头

**1**

单镜头生成时间

**30 秒**

并行生成资源数

1248

**全量重试**

120 秒

**局部重试**

90 秒

初始生成

重试生成

生成阶段时延降低

# **25.0%**

生成资源消耗降低

# **37.5%**

假设各生成资源具有相同吞吐，镜头成本相同、可以相对独立生成。不计规划、排队、验收及编码开销。

如果镜头存在强时序依赖，或者全局一致性验收失败，Harness 可能需要重新生成多个相关镜头。

这一机制同样可以扩展至语音生成、世界模型及其他具有中间产物的基础模型任务。

### **Google Agent Executor：Harness 与独立 Runtime**

完整保留 V7 最后关于系统演进的内容。

Google Agent Executor 将持久执行、事件日志、状态恢复及生命周期管理抽象为可复用的 Agent Runtime，使不同 Harness 不必分别建设全部执行基础设施。

### **Fig 4.3-38(a)：Google Agent Executor 官方架构**

[Introducing Agent Executor, Google’s distributed Agent Runtime](https://cloud.google.com/blog/products/ai-machine-learning/agent-executor-googles-distributed-agent-runtime)

[cloud.google.com](https://cloud.google.com/blog/products/ai-machine-learning/agent-executor-googles-distributed-agent-runtime)

[官方原始 JPG](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_agent_executor_EdQVRpG.max-1900x1900.jpg) · [Google 官方技术文章](https://cloud.google.com/blog/products/ai-machine-learning/agent-executor-googles-distributed-agent-runtime)

保留 Event Log、Checkpoint、Session State、Recovery、执行轨迹分支及持久执行的技术内容。

从前文 Codex App Server 的 Harness 服务化、Anthropic Brain–Hands–Session 解耦，再到 Google 独立 Agent Runtime，形成完整的系统架构演进主线。

### **Fig 4.3-38(b)：Harness–Runtime–Compute 系统分层**

[重绘图](images/harness-runtime.png) · [Draw.io 源图](images/harness-runtime.drawio)

Fig 4.3-38(b)：Agent Harness、Runtime 与执行基础设施的系统分层。模型推理服务可以独立接入 Harness，图中不展开模型部署。

最终建立五个系统层次的统一认知。

| 系统层次             | 主要职责                       |
| ---------------- | -------------------------- |
| Foundation Model | 推理、理解与生成                   |
| Agent Harness    | 模型调用、工具、上下文及任务策略           |
| Agent Runtime    | 状态持久化、事件处理、任务恢复            |
| Agent Compute    | CPU、GPU、VM、Container 等计算资源 |
| Agent Governance | 身份、权限、网络与审计                |

本节至此结束，不提前展开 Kubernetes、microVM 调度、分布式 Agent Fleet、大规模资源池与 Agentic Infra。

# **总结与思考**

继续保留 V7 最后具有全局认知价值的业界 Harness 对照表。

| Agent Harness                     | 核心架构                               | 代表性技术机制                            |
| --------------------------------- | ---------------------------------- | ---------------------------------- |
| **OpenAI Codex**                  | Core + App Server                  | Harness 服务化、Thread/Turn/Item、可执行约束 |
| **OpenAI Managed Harness**        | Harness + Environment              | 托管及自托管执行环境                         |
| **Claude Managed Agents**         | Brain + Hands + Session            | 组件解耦、稳定接口、独立恢复                     |
| **Claude Code / Cowork**          | Harness + Sandbox + Policy         | 环境隔离、风险检查、受控执行                     |
| **Anthropic Application Harness** | Planner + Generator + Evaluator    | 跨窗口交接、独立验收                         |
| **Manus**                         | Harness + Sandbox / Cloud Computer | 文件外置、Tool Masking、Prefix Cache     |
| **Meta Muse**                     | Hatch + Secure VM + Sentinel       | 持续委托、可信访问与凭证隔离                     |
| Google Gemini CLI                 | CLI + Core + Policy Engine         | 工具执行与确定性权限规则                       |
| Google ADK                        | Runner + Event + Services          | 事件驱动状态更新及产物管理                      |
| Google Antigravity                | Agent Harness                      | Agent 应用与执行基础设施集成                  |
| OpenClaw                          | Gateway + Agent Runtime            | 常驻接入、会话与任务生命周期                     |
| Deep Agents                       | Middleware + LangGraph             | 可插拔 Harness、模型适配                   |
| Google Agent Executor             | 独立 Agent Runtime                   | 持久执行及基础设施解耦                        |

这些系统属于不同软件抽象层次，包含 Agent 产品、Harness 实现、开发框架和执行基础设施，因此不作为产品能力排行榜。

正文最后保留 V7 已经确定的一段总结：

> Agent Harness 将基础模型的推理与生成能力组织为完整的任务执行系统。通过工具和执行环境实现外部操作，通过持久状态实现跨窗口与跨会话的持续执行，通过策略约束和权限控制保障执行边界，通过独立验收及反馈机制改善任务交付质量。Codex、Claude、Manus、Muse 和 Google 等业界实践表明，Harness 正逐渐从应用内部的编排逻辑发展为具有稳定接口、独立执行环境及生命周期管理能力的系统组件。大模型系统的优化对象也从单次模型推理进一步扩展到质量、安全、可靠性及资源预算约束下的完整任务完成能力。

# **V7 内容完整性核对**

这部分仅用于确认 PLAN 没有遗漏，不需要写入正式正文。

| 新三级标题            | 原 V7 图号               | 完整继承的技术内容                                           |
| ---------------- | --------------------- | --------------------------------------------------- |
| Harness 基本原理     | Fig 01、02、05          | 报告案例、统一架构、数学表达、工程范式演进                               |
| Harness 系统架构     | Fig 03                | Codex Core、App Server、客户端复用                         |
| Harness 执行接口     | Fig 04                | Thread、Turn、Item、Event、审批时序                         |
| 执行环境与工作区         | Fig 06                | Manus Sandbox、Cloud Computer、Workspace              |
| 控制面与执行面解耦        | Fig 07、08、09          | Anthropic 架构及接口、部署对照、OpenAI Managed Harness         |
| 工具调度与动作空间        | Fig 10                | Action、Observation、Tool Masking、约束解码                |
| 任务生命周期与持久状态      | Fig 12、14             | Muse、OpenClaw、间歇计算、资源生命周期                           |
| 跨上下文执行与恢复        | Fig 11                | Anthropic 初始化 Agent、功能清单、Compaction、Reset、Handoff   |
| 事件驱动与可靠执行        | Fig 13、15、16          | Google ADK、状态机、幂等恢复、Checkpoint 曲线及热力图               |
| 可执行约束与环境反馈       | Fig 17、18、34          | Codex 工程约束、仓库知识、Environment Legibility              |
| 任务验收与质量保证        | Fig 19、20、21          | Generator–Evaluator、游戏编辑器实验、Pass\@k 与 Pass^k        |
| 权限控制与安全边界        | Fig 22、23、24、25       | Muse Hatch、Sentinel、Claude Auto Mode、Google Gateway |
| 上下文与执行效率         | Fig 26、27、28 及 TTFT 读数 | Manus 知识工作集、缓存、Dense/MoE 计算、Anthropic TTFT          |
| Model–Harness 适配 | Fig 31、32(a)、33、35、36 及配对和成本表 | Codex 能力优化、模型适配、Harness-Bench、消融、Skill、Deep Agents  |
| 异构执行与系统演进        | Fig 37、38             | Video DiT、VLM、局部重试、Google Agent Executor、Runtime 分层 |

### **最终 PLAN 锁定状态**

核心二级标题

# **5**

三级标题

# **15**

继承原 V7 技术主题

# **39**

继承原 V7 图组

# **38**

OpenAI、Anthropic、Manus、Muse、Google 案例保留

OpenClaw、Deep Agents 开源实现保留

官方原图与论文数据保留

LLMSys Dense、MoE 计算分析保留

Checkpoint 与异构模型解析仿真保留

复杂原创图主路径编号规范保留

**Gate 1：V7 内容锁定，采用新版15个三级标题组织正文。**

本次只进行了内容归置，没有重新研究或验证 V7 中引用的全部外部资料，也没有重新执行真实 Agent Benchmark。Fig 4.3-02 直接继承此前确认的编号优化版，其他部分图片按原图号和技术说明继承；上面的网络图片仍属于定位预览，正式制图需要使用对应原始资源并核实许可。原图号用于保持 V7 内容可追溯，因此随新目录移动后并非严格按数字顺序出现。

后续交给 Codex 时，应当以这份目录重组版和 V7 原始完整内容共同作为写作依据，尤其不要将三级标题下面的段首技术主题继续拆分为新的四级目录，也不要因为目录合并而删除相应技术内容。

## 图源与计算记录

Muse 官方完整架构图及 OpenAI Managed Harness 官方执行环境图目前未确认本书再发布的许可。Muse 保留按官方技术说明绘制的图及通用信任边界原图。OpenAI 官方执行环境图保留在正文外链中。 [Muse 技术文章](https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse) · [OpenAI 执行环境图](https://developers.openai.com/api/docs/guides/agents-api/architecture#add-an-openai-hosted-environment)

Codex 进程、客户端和协议采用 [Unlocking the Codex harness: how we built the App Server](https://openai.com/index/unlocking-the-codex-harness/) 的官方图；分层、仓库知识和可观测性图来自 [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)。[Muse 组件](images/harness-muse-components.png)与[可编辑源稿](images/harness-muse-components.drawio)对应 [How We Built Safety Into Muse](https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse) 的 Secure VM 小节。Muse 产品画面截自 Meta 上线演示 [Introducing Muse — Launch Demo](https://about.fb.com/wp-content/uploads/2026/09/Introducing-Muse_Sizzle-Video.mp4)。两组左右素材保留原始画面及各自在 draw.io 源图中的编号。ADK 运行架构采用官方图，配套教学时序、Gateway 逻辑图和软件分层图的依据分别为 [Event Loop](https://adk.dev/runtime/event-loop/)、[Use Agent Identity with Agent Runtime](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/runtime/agent-identity) 至 [Agent Gateway for Runtime and Gemini Enterprise](https://docs.cloud.google.com/gemini-enterprise-agent-platform/govern/gateways/agent-gateway-managed-overview) 和 [Deep Agents Architecture](https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md)。

在本地预览中，Manus Sandbox、工具掩码、文件外置及前缀复用图来自 Manus 官方素材，Managed Agents、两组应用截图、Pass 指标图及 Auto Mode 流程图来自 Anthropic 对应官方文章。Harness-Bench 图来自论文 v2 Figure 2，Agent Executor 图来自 Google Cloud 官方文章。以上原图保留完整图面。

**冷前缀状态容量的复算口径**

仿真把 Prefix Cache 命中的逻辑量与冷前缀的传输开销分别计量。冷前缀场景假设一批完整前缀状态从主机内存恢复到 GPU。设 $S$ 为单序列前缀长度，$n$ 为同批序列数。按参考模型规范的状态形状及精度，逻辑传输字节数为

$$
\begin{aligned}
B_{\mathrm{Dense}}(S,n)
 &= n\,[16(2\cdot4\cdot256)S\cdot2
 +48(64\cdot128^2)\cdot4+48(12288\cdot4)\cdot2],\\
B_{\mathrm{DSA}}(S,n)
 &= nS\,[48(512+64)+12\cdot128]\cdot2.
\end{aligned}
$$

Dense 图中的 GQA KV 随 $S$ 增长，GDN 的递归状态和短卷积状态按序列固定。DSA 保留每层的主 latent KV 和 12 份独立索引键状态，组内其他层共享的是索引位置。在同一链路上，传输时间下界是 $B/\beta$，限时 $\tau$ 恢复需要至少 $B/\tau$ 的带宽。用 32K 单序列、24 GB/s 的假设链路试算，Dense 约为 2.192 GiB、98.1 ms，DSA 约为 1.781 GiB、79.7 ms。增大序列数时，状态分布和链路告警使用同一笔字节量重算。这个带宽预算针对主机到 GPU 的传输，无法用来替代模型在 GPU 上访问 HBM 的带宽估算。

## 本版实验与复现

以检查点、外部操作收据和局部重试讲恢复。解析式与故障注入共用旧计算模块。持久执行实验使用模拟账本，文件外置和冷状态搬运分别作为扩展算例。

[统一报告快照](../01-AgentWorkload/images/report-fixture.json) · [首要实验入口](../01-AgentWorkload/images/chapter-labs.html#checkpoint) · [对照实验入口](../01-AgentWorkload/images/chapter-labs.html#recovery) · [数值校验](../01-AgentWorkload/images/chapter-labs-check.mjs)

## 定稿图与实验

Manus [文件系统原图](images/manus-context-file.png)留在「上下文与执行效率」正文，来源为 [Manus 工程文章](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)。检查点间隔与重复提交由[解析仿真](../01-AgentWorkload/images/chapter-labs.html#checkpoint)和[故障轨迹](../01-AgentWorkload/images/chapter-labs.html#recovery)分别讲解。

[镜头依赖图](images/harness-video.png) · [源稿](images/harness-video.drawio)在「异构执行与系统演进」，紧接局部重试实验，默认保留镜头 1、2、4，改变共享条件时检查镜头 4 是否随镜头 3 一同重做。

## 资料与阅读定位

以下资料按正文首次引用顺序排列。每条注明可核对的机制、数据或原图位置。

- **工程文章** [Unlocking the Codex harness: how we built the App Server](<https://openai.com/index/unlocking-the-codex-harness/>) — 看 App Server 的输入分发、执行和通知路径。
- **协议文档** [Codex App Server](<https://developers.openai.com/codex/app-server/>) — 查 Thread、Turn、Item 和审批回执的协议契约。
- **工程文章** [Understanding Manus sandbox](<https://www.manus.im/blog/manus-sandbox>) — 确认任务沙箱的文件、浏览器和命令边界。
- **官方文档** [What is the Cloud Computer?](<https://help.manus.im/en/articles/15392111-what-is-the-cloud-computer>) — 区分任务沙箱和长期保留的 Cloud Computer。
- **工程文章** [Scaling Managed Agents: Decoupling the Brain from the Hands](<https://www.anthropic.com/research/managed-agents>) — 核对独立 Session、Sandbox、Harness 接口与 TTFT 测量。
- **官方文档** [Agents API Architecture](<https://developers.openai.com/api/docs/guides/agents-api/architecture>) — 定位托管执行环境的应用、Harness 及 Sandbox 调用关系。
- **工程文章** [Context Engineering for AI Agents: Lessons from Building Manus](<https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus>) — 查看工具掩码、文件外置及稳定前缀的原图与说明。
- **产品公告** [Meet Muse: Your Personal AI Agent, Now in the EU](<https://about.fb.com/news/2026/12/meet-muse-your-personal-ai-agent-now-in-the-eu/>) — 核查 Muse 的产品能力及适用范围。
- **产品视频** [Introducing Muse — Launch Demo](<https://about.fb.com/wp-content/uploads/2026/09/Introducing-Muse_Sizzle-Video.mp4>) — 定位公开演示中购物进度与浏览器执行两处画面。
- **开源文档** [Agent Loop](<https://github.com/openclaw/openclaw/blob/main/docs/concepts/agent-loop.md>) — 跟踪会话排队、模型调用和流式事件。
- **官方文档** [Gateway Architecture](<https://docs.openclaw.ai/concepts/architecture>) — 查看连接、会话和执行的 Gateway 时序。
- **工程文章** [Effective harnesses for long-running agents](<https://www.anthropic.com/research/effective-harnesses-for-long-running-agents>) — 对照开场初始化、进度记录与跨上下文交接。
- **官方文档** [Event Loop](<https://adk.dev/runtime/event-loop/>) — 对照 Runner、SessionService 与状态事件的处理顺序。
- **工程文章** [Harness engineering: leveraging Codex in an agent-first world](<https://openai.com/index/harness-engineering/>) — 核查仓库知识组织、依赖边界、可观察性与浏览器验证。
- **工程文章** [Harness design for long-running application development](<https://www.anthropic.com/research/harness-design-long-running-apps>) — 查看独立验收器与 Model–Harness 配合。
- **工程文章** [Demystifying evals for AI agents](<https://www.anthropic.com/research/demystifying-evals-for-ai-agents>) — 区分 pass@k 和 pass^k 的评测语义。
- **工程文章** [How We Built Safety Into Muse](<https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse>) — 核对专用 VM、Runtime Cell、连接器及授权边界。
- **工程文章** [How we built Claude Code auto mode](<https://www.anthropic.com/research/claude-code-auto-mode>) — 查看两阶段动作筛查及测试样本的误拦截、漏检读数。
- **工程文章** [How we contain Claude across products](<https://www.anthropic.com/research/how-we-contain-claude>) — 定位多产品的执行隔离和权限边界。
- **官方文档** [Gemini CLI Policy Engine](<https://geminicli.com/docs/reference/policy-engine/>) — 核查 Policy Engine 的决策和优先级。
- **官方文档** [Use Agent Identity with Agent Runtime](<https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/runtime/agent-identity>) — 核查运行中 Agent 的身份与权限。
- **官方文档** [Agent Gateway for Runtime and Gemini Enterprise](<https://docs.cloud.google.com/gemini-enterprise-agent-platform/govern/gateways/agent-gateway-managed-overview>) — 查看 Gateway 治理的数据流、身份和策略。
- **工程文章** [Codex as a platform: build on the open agent harness](<https://developers.openai.com/blog/codex-as-a-platform>) — Codex 平台接口和 Harness 配置。
- **基准报告** [How enabling two settings tripled our scores on the ARC-AGI-3 benchmark](https://openai.com/index/how-two-settings-tripled-our-arc-agi-3-scores/) — 公开集得分和输出 token 用量。
- **原始论文** [Harness-Bench: Evaluating Agent Harnesses across Models and Realistic Workflows](<https://arxiv.org/html/2605.27922v2>) — 查 Figure 2 产物验收及 Tables 2、4 的配对和成本结果。
- **开源文档** [Deep Agents Architecture](<https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md>) — 定位中间件、Agent 循环和运行时分层。
- **工程文章** [Introducing Agent Executor, Google’s distributed Agent Runtime](<https://cloud.google.com/blog/products/ai-machine-learning/agent-executor-googles-distributed-agent-runtime>) — 对照 Controller、事件日志与运行 Actor 的职责。

## 第三方矢量图与 PNG 导出

| 配图 | 正文或图注使用 | 原始矢量文件 |
| --- | --- | --- |
| Codex App Server 客户端接入 | [PNG](images/codex-clients.png) | [SVG](images/codex-clients.svg) |
| Codex 日志、指标和 Trace | [PNG](images/codex-observability.png) | [SVG](images/codex-observability.svg) |
| Codex App Server 进程流 | [PNG](images/codex-process.png) | [SVG](images/codex-process.svg) |
| Codex 工具执行与审批 | [PNG](images/codex-protocol.png) | [SVG](images/codex-protocol.svg) |
| Codex Thread 与 Turn | [PNG](images/codex-turn.png) | [SVG](images/codex-turn.svg) |
| OpenClaw Gateway 连接与执行时序 | [PNG](images/harness-openclaw-gateway.png) | [SVG](images/harness-openclaw-gateway.svg) |

## 应用操作案例

出图案例保留[错误版源图](images/drawio-feedback-before.drawio)、[修订版源图](images/drawio-feedback-after.drawio)和对应的[首稿](images/drawio-feedback-before.png)与[最终预览](images/drawio-feedback-after.png)。结构检查比较 `feedback` 边的目标 ID，视觉检查基于重新导出的预览。

Blender 4.3.2 案例使用[脚本](images/blender-camera-case.py)，可从终端以 `blender -b --python-exit-code 1 --python blender-camera-case.py -- 输出目录` 复跑，生成[项目](images/blender-camera-final.blend)、[状态摘要](images/blender-camera-state.json)和[调整前](images/blender-camera-initial.png)与[调整后](images/blender-camera-final.png)的预览。后台渲染见 [Rendering From The Command Line](https://docs.blender.org/manual/en/4.3/advanced/command_line/render.html)。
