<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.2 任务规划与推理决策

**大纲范围**　任务规划：Task Decomposition、Plan-and-Execute；推理与行动：ReAct、Action Selection；推理搜索：Tree of Thoughts、LATS、Best-of-N；反馈决策：Verification、Replanning；长程规划与动态计算预算

**贯穿模型写作切入点**　用同一工具集合比较单轮规划、多步分解和带 verifier 的重试，记录成功率与工具调用。

## ReAct、Plan-and-Execute 与 Task Decomposition

- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **论文** [ReAct: Synergizing Reasoning and Acting in Language Models](<https://arxiv.org/abs/2210.03629>) — 原始论文。看工具轨迹的状态、动作、观察序列。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。

## Reflection 与 Verifier

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **论文** [Reflexion](<https://arxiv.org/abs/2303.11366>) — 原始论文。读自然语言反馈、episodic memory 与迭代试验。
- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。
