<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.3 上下文与知识增强

**大纲范围**　信息选择、Context Budget、Context Compaction、Context Isolation；知识增强：RAG、Agentic Retrieval；长上下文与动态知识获取

## 高级检索与上下文工程

**贯穿模型写作切入点**　在相同任务上扫描检索深度、压缩率和 prefix 复用率，同时记录两模型的上下文成本。

### GraphRAG 与 Multi-hop Retrieval

- **工程教程** [Microsoft GraphRAG: Query Engine](<https://microsoft.github.io/graphrag/query/overview/>) — 对照 local、global 和其他查询模式的输入、图索引与回答流水线。
- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **工程教程** [Azure Architecture Center: RAG Retrieval Phase](<https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval>) — 按查询重写、检索、融合和重排分阶段阅读，可据此画端到端架构。
- **论文** [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](<https://arxiv.org/abs/2404.16130>) — 原始论文。看实体图、community summary 与全局问题。
- **论文** [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](<https://arxiv.org/abs/2212.10509>) — 原始论文。看多跳检索与生成步骤交替。

### Context Packing 与 Compression

- **课程讲义** [Stanford CS224G, Lecture 6: More Context Engineering](<https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%206%20-%20More%20Context%20Engineering.pdf>) — 阅读上下文预算与信息组织的示例，提取长时任务中状态如何进入模型。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **论文** [Lost in the Middle](<https://arxiv.org/abs/2307.03172>) — 原始论文。核对证据位置对正确率的影响。
- **论文** [LLMLingua](<https://arxiv.org/abs/2310.05736>) — 原始论文。读 prompt 压缩策略及其损失。

### Context Caching

- **技术博客** [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](<https://vllm.ai/blog/2025-09-05-anatomy-of-vllm>) — 沿单次 engine step 看 scheduler、请求状态、KV block 与分布式服务层。
- **原理教程** [Hugging Face: Caching](<https://huggingface.co/docs/transformers/main/en/cache_explanation>) — 用自回归循环解释复用 K/V、cache position、attention mask，包含简化生成示例。
- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **论文** [SGLang: Efficient Execution of Structured Language Model Programs](<https://arxiv.org/abs/2312.07104>) — 原始论文。读 RadixAttention、结构化生成与 KV 共享。
- **官方资料** [vLLM Automatic Prefix Caching design](<https://docs.vllm.ai/en/stable/design/prefix_caching/>) — 官方设计。看 block hash、回收、prefix 共享与缓存边界。

## RAG 与检索增强生成

**贯穿模型写作切入点**　固定知识库和生成预算，比较检索召回、rerank 延迟与最终任务准确率。

### Naive RAG 与 Agentic RAG

- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **工程教程** [Azure Architecture Center: RAG Retrieval Phase](<https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval>) — 按查询重写、检索、融合和重排分阶段阅读，可据此画端到端架构。
- **论文** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](<https://arxiv.org/abs/2005.11401>) — 原始论文。比较 parametric memory 与检索语料组合。
- **论文** [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](<https://arxiv.org/abs/2212.10509>) — 原始论文。看多跳检索与生成步骤交替。

### BM25、Vector Search 与 Hybrid Search

- **原理教程** [Azure AI Search: Hybrid Search Scoring and RRF](<https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking>) — 用排序实例解释稀疏和稠密检索的 rank fusion，以及分数与 reranker 的区分。
- **工程教程** [Azure Architecture Center: RAG Retrieval Phase](<https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval>) — 按查询重写、检索、融合和重排分阶段阅读，可据此画端到端架构。
- **官方资料** [The Probabilistic Relevance Framework: BM25 and Beyond](<https://doi.org/10.1561/1500000019>) — 作者专著。读词频饱和、文档长度归一化与 BM25 参数。
- **论文** [Dense Passage Retrieval for Open-Domain Question Answering](<https://arxiv.org/abs/2004.04906>) — 原始论文。对比向量检索、BM25 与 hard negatives。
- **论文** [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](<https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf>) — 原始论文。复核以名次融合稠密和稀疏检索的公式。

### Reranker

- **原理教程** [Azure AI Search: Semantic Ranking](<https://learn.microsoft.com/en-us/azure/search/semantic-search-overview>) — 解释初排候选怎样进入语义 reranker，含字段优先级和 token 预算图。
- **工程教程** [Azure Architecture Center: RAG Retrieval Phase](<https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval>) — 按查询重写、检索、融合和重排分阶段阅读，可据此画端到端架构。
- **原理教程** [Azure AI Search: Hybrid Search Scoring and RRF](<https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking>) — 用排序实例解释稀疏和稠密检索的 rank fusion，以及分数与 reranker 的区分。
- **论文** [ColBERT](<https://arxiv.org/abs/2004.12832>) — 原始论文。看 late interaction 的查询–文档匹配与重排序。

## Prompt、Tool 与 Skill 工程

**贯穿模型写作切入点**　固定工具能力，比较不同 schema 及按需加载技能占用的 prompt token 和调用成功率。

### System Prompt 与 Function Calling

- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **工程教程** [OpenAI API: Function Calling](<https://platform.openai.com/docs/guides/function-calling>) — 根据工具定义、调用参数和返回值示例画出模型与应用的交互协议。
- **工程教程** [Writing Effective Tools for AI Agents](<https://www.anthropic.com/research/writing-tools-for-agents>) — 工程指南。看工具 schema、响应体、命名与任务级评估。
- **官方资料** [Hugging Face Transformers: Chat templates](<https://huggingface.co/docs/transformers/en/chat_templating>) — 官方文档。对照 role 标记、特殊 token 和 generation prompt。

### MCP

- **工程教程** [MCP: Build an MCP Server](<https://modelcontextprotocol.io/docs/develop/build-server>) — 沿最小 server 示例看工具发现、schema 和调用如何接入客户端。
- **工程教程** [Writing Effective Tools for AI Agents](<https://www.anthropic.com/research/writing-tools-for-agents>) — 工程指南。看工具 schema、响应体、命名与任务级评估。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **标准规范** [Model Context Protocol Specification](<https://modelcontextprotocol.io/specification>) — 官方规范。核对角色、传输、tools/resources/prompts 与能力协商。

### Skill 与 Progressive Disclosure

- **源码教程** [Agent Skills Specification](<https://agentskills.io/specification>) — 查看技能目录、元数据和按需加载，核对 progressive disclosure 的输入和边界。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [Anthropic: Effective Context Engineering for AI Agents](<https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents>) — 拆解 system prompt、工具结果、检索与压缩，解释上下文随工具循环增长的原因。
- **工程教程** [Equipping Agents for the Real World with Agent Skills](<https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills>) — 工程指南。核对技能发现、按需载入和上下文成本。
