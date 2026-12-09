<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.9 Agent 存储

**大纲范围**　Session State、Task Snapshot、Episodic/Semantic/Procedural Memory、Artifact；长期记忆与任务状态持久化；向量、文件与对象存储；Multi-Agent Shared State、版本管理、一致性与存储规模扩展

**贯穿模型写作切入点**　将会话、运行快照、长记忆和 artifact 分配到不同持久层，检查任务恢复粒度。

## Session State、Task Snapshot、Memory 与 Checkpoint

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **官方资料** [LangGraph persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 官方文档。核对 thread、checkpoint、store 和 replay。
- **论文** [MemGPT: Towards LLMs as Operating Systems](<https://arxiv.org/abs/2310.08560>) — 原始论文。看上下文分层和外部状态访问。

## Artifact、事件日志与恢复

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **标准规范** [Agent2Agent Protocol Specification](<https://a2a-protocol.org/latest/specification/>) — 官方规范。核对 Agent Card、Message、Task、Artifact 及终止状态。
- **官方资料** [Temporal Workflow Execution](<https://docs.temporal.io/workflow-execution>) — 官方文档。理解事件历史、恢复与 replay。

## 关联章节

- [4.4 Memory 与 Experience](../../../01-Foundations/03-Agents/04-AgentMemory/reference.md)
- [15.6 Agent 计算环境](../../../03-Software/15-DistributedServing/06-AgentEnvironment/reference.md)
