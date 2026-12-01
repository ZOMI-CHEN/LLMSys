# Prompt、Tool 与 Skill 工程

**大纲范围**　System Prompt、Function Calling、MCP、Skill、Progressive Disclosure

**贯穿模型写作切入点**　固定工具能力，比较不同 schema 及按需加载技能占用的 prompt token 和调用成功率。

## System Prompt 与 Function Calling

- [技术博客][<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>][标题：Anthropic: Effective Context Engineering for AI Agents]- 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- [课程讲义][<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>][标题：Stanford CS224N, Lecture 10: RAG and Agents]- 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- [工程教程][<https://platform.openai.com/docs/guides/function-calling>][标题：OpenAI API: Function Calling]- 根据工具定义、调用参数和返回值示例画出模型与应用的交互协议。
- [工程教程][<https://www.anthropic.com/research/writing-tools-for-agents>][标题：Writing Effective Tools for AI Agents]- 工程指南。看工具 schema、响应体、命名与任务级评估。
- [官方资料][<https://huggingface.co/docs/transformers/en/chat_templating>][标题：Hugging Face Transformers: Chat templates]- 官方文档。对照 role 标记、特殊 token 和 generation prompt。

## MCP

- [工程教程][<https://modelcontextprotocol.io/docs/develop/build-server>][标题：MCP: Build an MCP Server]- 沿最小 server 示例看工具发现、schema 和调用如何接入客户端。
- [工程教程][<https://www.anthropic.com/research/writing-tools-for-agents>][标题：Writing Effective Tools for AI Agents]- 工程指南。看工具 schema、响应体、命名与任务级评估。
- [技术博客][<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>][标题：Anthropic: Effective Context Engineering for AI Agents]- 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- [标准规范][<https://modelcontextprotocol.io/specification>][标题：Model Context Protocol Specification]- 官方规范。核对角色、传输、tools/resources/prompts 与能力协商。

## Skill 与 Progressive Disclosure

- [源码教程][<https://agentskills.io/specification>][标题：Agent Skills Specification]- 查看技能目录、元数据和按需加载，核对 progressive disclosure 的输入和边界。
- [技术博客][<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>][标题：Anthropic: Effective Harnesses for Long-Running Agents]- 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- [技术博客][<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>][标题：Anthropic: Effective Context Engineering for AI Agents]- 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- [工程教程][<https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills>][标题：Equipping Agents for the Real World with Agent Skills]- 工程指南。核对技能发现、按需载入和上下文成本。
