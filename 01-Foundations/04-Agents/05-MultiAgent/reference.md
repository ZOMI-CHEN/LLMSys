<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.5 多 Agent 协同

**大纲范围**　任务分解与角色分工、Dynamic Delegation；协同推理、知识共享、Negotiation、Arbitration；Collective Intelligence、Multi-Agent Scaling、协调成本与能力边界

## 多 Agent 架构与协作

**贯穿模型写作切入点**　固定总 token 与模型池，比较 centralized、decentralized 和 hierarchical 协作的消息及重试成本。

### Centralized、Decentralized 与 Hierarchical

- **技术博客** [Anthropic: How We Built Our Multi-Agent Research System](<https://www.anthropic.com/research/multi-agent-research-system>) — 结合 orchestrator-worker 的实践说明并行、交接、冗余调用、token 和评估开销。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **论文** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/abs/2512.08296>) — 原始论文。比较等预算下不同拓扑，检查任务结构、协调开销与错误放大的关系。
- **论文** [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](<https://arxiv.org/abs/2308.08155>) — 原始论文。看 conversable agent 与对话编排。

### Planner、Executor、Critic 与 Dynamic Delegation

- **技术博客** [Anthropic: How We Built Our Multi-Agent Research System](<https://www.anthropic.com/research/multi-agent-research-system>) — 结合 orchestrator-worker 的实践说明并行、交接、冗余调用、token 和评估开销。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。
- **官方资料** [LangGraph overview](<https://docs.langchain.com/oss/python/langgraph/overview>) — 官方说明。查看状态图、持久化、中断和 durable execution。

## 多 Agent 通信与协商

**贯穿模型写作切入点**　给任务消息设计状态机，统计交接延迟、重复消息与未及时终止的开销。

### A2A 与 Structured Message

- **原理教程** [A2A Protocol: Key Concepts](<https://a2a-protocol.org/latest/topics/key-concepts/>) — 从角色、发现、任务状态与 artifact 的图解理解跨 agent 交接。
- **工程教程** [MCP: Build an MCP Server](<https://modelcontextprotocol.io/docs/develop/build-server>) — 沿最小 server 示例看工具发现、schema 和调用如何接入客户端。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **标准规范** [Agent2Agent Protocol Specification](<https://a2a-protocol.org/latest/specification/>) — 官方规范。核对 Agent Card、Message、Task、Artifact 及终止状态。

### Shared State、Negotiation、Arbitration 与 Termination

- **原理教程** [A2A Protocol: Key Concepts](<https://a2a-protocol.org/latest/topics/key-concepts/>) — 从角色、发现、任务状态与 artifact 的图解理解跨 agent 交接。
- **技术博客** [Anthropic: How We Built Our Multi-Agent Research System](<https://www.anthropic.com/research/multi-agent-research-system>) — 结合 orchestrator-worker 的实践说明并行、交接、冗余调用、token 和评估开销。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **论文** [AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation](<https://arxiv.org/abs/2308.08155>) — 原始论文。看 conversable agent 与对话编排。
- **官方资料** [LangGraph overview](<https://docs.langchain.com/oss/python/langgraph/overview>) — 官方说明。查看状态图、持久化、中断和 durable execution。

## 关联章节

- [15.7 Agent 分布式计算](../../../03-Software/15-DistributedServing/07-DistributedAgents/reference.md)
