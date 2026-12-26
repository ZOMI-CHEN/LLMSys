<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.7 Agent 与知识存储

**大纲范围**　RAG 知识数据和向量索引；Agent 长短期记忆、Experience、执行轨迹与任务快照；多 Agent 共享数据及任务状态。计划占全章 5%，只讨论持久化、共享与恢复。

**贯穿模型写作切入点**　两个 Agent 共用一批文档，一个完成检索后中断，另一个已更新报告。恢复时要读哪个版本、哪些索引可以重建、哪些工具调用不能重复执行？按任务 ID、版本、保留期和写入者列出最小恢复清单。

## RAG 知识与向量索引

- **论文** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](<https://arxiv.org/abs/2005.11401>) — 沿文档、切片 ID、向量和原文引用追踪一次检索。为原文与派生索引分别记录版本和重建成本。
- **官方资料** [Faiss indexes](<https://github.com/facebookresearch/faiss/wiki/Faiss-indexes>) — 从 $N$ 条 $d$ 维向量的原始字节数出发，另计 ID、索引结构与副本。比较更新一篇文档与更换 Embedding 模型时的重建范围。

## 记忆、经验与多 Agent 任务恢复

- **官方资料** [LangGraph Persistence](<https://docs.langchain.com/oss/python/langgraph/persistence>) — 用线程内快照恢复短期状态，用跨线程存储保存长期记忆。区分可重新生成的推理缓存与必须保留的任务事实。
- **工程案例** [Effective harnesses for long-running agents](<https://www.anthropic.com/research/effective-harnesses-for-long-running-agents>) — 对照进度记录、执行轨迹和产物版本，说明如何从一次工具调用的输入、结果与反馈提取可复用经验并保留出处。
- **协议规范** [Agent2Agent Protocol Specification](<https://a2a-protocol.org/latest/specification/>) — 对照 Task、Message 和 Artifact，设计多 Agent 共享产物的版本引用、写入权限及重复提交检查。算法与数据库索引实现留给相应专题。

## 关联章节

- [3.2 Agent 知识与记忆](../../../01-Foundations/03-Agents/02-Context/section.qmd)
- [14.6 Agent 计算环境](../../../03-Software/14-AgenticInfra/06-AgentEnvironment/section.qmd)
