<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.4 记忆与经验学习

**大纲范围**　记忆层次：Working、Episodic、Semantic、Procedural Memory；记忆机制：Write、Retrieve、Consolidate、Forget；经验反思、经验迁移、Skill Abstraction 与个性化适应

**贯穿模型写作切入点**　测量短期上下文、长期检索和 checkpoint 在跨轮任务中的读写量与恢复时间。

## Working、Episodic 与 Semantic Memory

- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **论文** [Generative Agents: Interactive Simulacra of Human Behavior](<https://arxiv.org/abs/2304.03442>) — 原始论文。分辨 memory stream、reflection、retrieval 和 planning。
- **论文** [MemGPT: Towards LLMs as Operating Systems](<https://arxiv.org/abs/2310.08560>) — 原始论文。看上下文分层和外部状态访问。
- **论文** [Reflexion](<https://arxiv.org/abs/2303.11366>) — 原始论文。读自然语言反馈、episodic memory 与迭代试验。

## Task State 与 Checkpoint

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **官方资料** [Temporal Workflow Execution](<https://docs.temporal.io/workflow-execution>) — 官方文档。理解事件历史、恢复与 replay。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **官方资料** [LangGraph persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 官方文档。核对 thread、checkpoint、store 和 replay。

## 关联章节

- [8.9 Agent 存储](../../../02-Hardware/08-Storage/09-AgentState/reference.md)
- [15.5 Agent 执行架构](../../../03-Software/15-DistributedServing/05-AgentExecution/reference.md)
