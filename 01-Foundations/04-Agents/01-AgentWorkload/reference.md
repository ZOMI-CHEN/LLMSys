<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.1 Agent 计算范式

**大纲范围**　Workflow 与 Agent、Agentic Reasoning；感知、推理、决策、行动与反馈；自主性、环境交互、长周期任务与计算负载

**贯穿模型写作切入点**　将同一任务拆成模型调用、缓存读写、工具等待和总任务时间，比较 Dense 与 MoE 在相同工具环境中的延迟。

## Observe、Reason、Act 与 Feedback

- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **论文** [ReAct: Synergizing Reasoning and Acting in Language Models](<https://arxiv.org/abs/2210.03629>) — 原始论文。看工具轨迹的状态、动作、观察序列。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。

## Tool Wait、Task Latency 与 Context Growth

- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **标准规范** [OpenTelemetry GenAI semantic conventions](<https://opentelemetry.io/docs/specs/semconv/gen-ai/>) — 规范。查看模型调用、Agent 操作和 token 用量的字段及稳定性状态。
- **课程讲义** [Stanford MS&E 319: Efficient Generative Language Models](<https://web.stanford.edu/class/msande319/>) — 大学课程。查 prefill/decode、speculative decoding、系统部署和端到端服务的课件。

## 关联章节

- [15.5 Agent 执行架构](../../../03-Software/15-DistributedServing/05-AgentExecution/reference.md)
