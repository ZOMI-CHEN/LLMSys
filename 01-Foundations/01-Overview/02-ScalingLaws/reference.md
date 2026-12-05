<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.2 Scaling Law 与扩展范式

**大纲范围**　Pre-Training Scaling：参数、数据、训练计算量、Compute-Optimal Scaling；Post-Training Scaling：后训练数据、Rollout、RL计算量；Inference-Time Scaling：推理计算预算；Agentic Scaling：任务时域与环境交互；Multi-Agent Scaling：Agent 数量、专业化分工、协作拓扑与集体智能

## Scaling Law 的发展与整体演进

**贯穿模型写作切入点**　设训练算力固定，扫描模型规模和数据量，再给两类模型分别画任务成功率随推理 token 与 Agent 调用数变化的曲线。

### 参数、数据与训练计算 Scaling

- **课程讲义** [Stanford CS336, Lecture 9: Scaling Laws Basics](<https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf>) — 看训练规模实验怎样拟合模型大小、数据量和 loss，适合复述外推时的假设。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **论文** [Scaling Laws for Neural Language Models](<https://arxiv.org/abs/2001.08361>) — 原始论文。阅读损失对参数、数据和算力的幂律及拟合限制。
- **论文** [Training Compute-Optimal Large Language Models](<https://arxiv.org/abs/2203.15556>) — 原始论文。读三种计算最优估计及固定预算下的参数和 token 配比。

### Inference-Time Scaling

- **课程讲义** [Stanford MS&E 319, Lecture 10: Speculative Decoding and Efficient Inference](<https://web.stanford.edu/class/msande319/lectures/lecture-10-slides-animated.pdf>) — 沿草稿、验证和接受概率的示意图理解收益，结合每步实际时间估算加速。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **论文** [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](<https://arxiv.org/abs/2408.03314>) — 原始论文。对照 verifier 搜索和响应修订，观察随题目难度变化的 compute allocation。
- **官方资料** [Reasoning models developer guide](<https://platform.openai.com/docs/guides/reasoning>) — 官方文档。核对 reasoning effort 和 token 用量的 API 含义。

### Agentic Scaling

- **技术博客** [Google Research: Towards a Science of Scaling Agent Systems](<https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/>) — 用作者的拓扑实验图说明任务可并行性、协作代价和错误传播如何影响 agent 数量扩展。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **论文** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/abs/2512.08296>) — 原始论文。比较等预算下不同拓扑，检查任务结构、协调开销与错误放大的关系。

## 预训练与推理时计算扩展

**贯穿模型写作切入点**　用同一任务和 token 成本上限比较单采样、重复采样加 verifier、难度自适应分配三种路径。

### OpenAI Scaling Laws 与 Chinchilla

- **课程讲义** [Stanford CS336, Lecture 9: Scaling Laws Basics](<https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf>) — 看训练规模实验怎样拟合模型大小、数据量和 loss，适合复述外推时的假设。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **论文** [Scaling Laws for Neural Language Models](<https://arxiv.org/abs/2001.08361>) — 原始论文。阅读损失对参数、数据和算力的幂律及拟合限制。
- **论文** [Training Compute-Optimal Large Language Models](<https://arxiv.org/abs/2203.15556>) — 原始论文。读三种计算最优估计及固定预算下的参数和 token 配比。

### Test-Time Scaling、Best-of-N 与 Verifier

- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程讲义** [Stanford MS&E 319, Lecture 10: Speculative Decoding and Efficient Inference](<https://web.stanford.edu/class/msande319/lectures/lecture-10-slides-animated.pdf>) — 沿草稿、验证和接受概率的示意图理解收益，结合每步实际时间估算加速。
- **论文** [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](<https://arxiv.org/abs/2408.03314>) — 原始论文。对照 verifier 搜索和响应修订，观察随题目难度变化的 compute allocation。

### Adaptive Thinking 与 Reasoning Budget

- **论文** [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](<https://arxiv.org/abs/2408.03314>) — 原始论文。对照 verifier 搜索和响应修订，观察随题目难度变化的 compute allocation。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **官方资料** [Reasoning models developer guide](<https://platform.openai.com/docs/guides/reasoning>) — 官方文档。核对 reasoning effort 和 token 用量的 API 含义。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。
