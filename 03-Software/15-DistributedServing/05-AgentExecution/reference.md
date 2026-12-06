<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.5 Agent 执行架构

**大纲范围**　从模型请求到智能任务；Agent 执行循环、模型调用、工具交互与反馈；Harness、Runtime、上下文与任务状态管理；任务状态机、事件驱动执行、持续执行、任务暂停与恢复；执行重试与幂等性

## Agent Harness 与执行运行时

**贯穿模型写作切入点**　为相同任务绘制上下文、工具调用、状态保存和恢复，比较模型调用时间在整体路径中的占比。

### Agent Loop、Context Manager 与 Tool Executor

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。
- **工程教程** [Writing Effective Tools for AI Agents](<https://www.anthropic.com/research/writing-tools-for-agents>) — 工程指南。看工具 schema、响应体、命名与任务级评估。

### Session、Checkpoint 与 Resume

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **官方资料** [LangGraph persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 官方文档。核对 thread、checkpoint、store 和 replay。
- **官方资料** [Temporal Workflow Execution](<https://docs.temporal.io/workflow-execution>) — 官方文档。理解事件历史、恢复与 replay。

## Agentic Infra 与可观测

**贯穿模型写作切入点**　把同一任务串起 gateway、记忆读写、模型与工具 spans，按成功任务归集成本。

### Gateway 与 Memory

- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 用生产部署图示串起分离服务、流量路由、KV 管理与资源度量。
- **官方资料** [Gateway API Inference Extension](<https://gateway-api-inference-extension.sigs.k8s.io/>) — 项目文档。看 InferencePool、endpoint picker 和路由插件架构。
- **论文** [MemGPT: Towards LLMs as Operating Systems](<https://arxiv.org/abs/2310.08560>) — 原始论文。看上下文分层和外部状态访问。

### OpenTelemetry、Langfuse、Task Evaluation 与 Task Cost

- **工程教程** [OpenAI Agents SDK: Tracing](<https://openai.github.io/openai-agents-python/tracing/>) — 沿 trace 和 span 的层级追踪模型、工具、交接与任务级用量。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **标准规范** [OpenTelemetry GenAI semantic conventions](<https://opentelemetry.io/docs/specs/semconv/gen-ai/>) — 规范。查看模型调用、Agent 操作和 token 用量的字段及稳定性状态。
- **官方资料** [Langfuse tracing](<https://langfuse.com/docs/observability/overview>) — 官方文档。查看 session、trace、generation、用量和费用字段。
- **论文** [τ²-Bench: A Benchmark for Conversational Agents in Dual-Control Environments](<https://arxiv.org/abs/2506.07982>) — 原始论文。看用户与 agent 都能改变环境时的成功判定。

## Agent 框架与协作系统

**贯穿模型写作切入点**　用相同任务图对比跨 agent 消息、持久化事件和模型 worker 的调度。

### AutoGen

- **工程教程** [Microsoft AutoGen AgentChat Tutorial](<https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/tutorial/index.html>) — 跟读会话、消息和团队示例，理解有状态多 agent 运行机制。
- **技术博客** [Anthropic: How We Built Our Multi-Agent Research System](<https://www.anthropic.com/research/multi-agent-research-system>) — 结合 orchestrator-worker 的实践说明并行、交接、冗余调用、token 和评估开销。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **论文** [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](<https://arxiv.org/abs/2308.08155>) — 原始论文。看 conversable agent 与对话编排。

### LangGraph 与 Task Graph

- **工程教程** [LangGraph: Graph API Overview](<https://docs.langchain.com/oss/python/langgraph/graph-api>) — 用节点、条件边、状态 reducer 和 checkpoint 示例讲任务图语义。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **官方资料** [LangGraph overview](<https://docs.langchain.com/oss/python/langgraph/overview>) — 官方说明。查看状态图、持久化、中断和 durable execution。
- **官方资料** [LangGraph persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 官方文档。核对 thread、checkpoint、store 和 replay。

### CrewAI 与 Event-driven Workflow

- **工程教程** [CrewAI Flows](<https://docs.crewai.com/en/concepts/flows>) — 从触发器、路由器与结构化状态示例理解流程编排。
- **官方资料** [Temporal Workflow Execution](<https://docs.temporal.io/workflow-execution>) — 官方文档。理解事件历史、恢复与 replay。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **官方资料** [CrewAI documentation](<https://docs.crewai.com/>) — 官方文档。查看 crews、flows、事件监听和结构化状态。

## 关联章节

- [4.1 Agent 计算范式](../../../01-Foundations/04-Agents/01-AgentWorkload/reference.md)
- [4.3 上下文与知识增强](../../../01-Foundations/04-Agents/03-ContextEngineering/reference.md)
- [4.4 Memory 与 Experience](../../../01-Foundations/04-Agents/04-AgentMemory/reference.md)
- [15.6 Agent 计算环境](../06-AgentEnvironment/reference.md)
