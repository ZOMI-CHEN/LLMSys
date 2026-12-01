<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.6 RSI 与自我进化

**大纲范围**　反馈改进：Self-Rewarding、Self-Refine、Reflexion；能力进化：Memory/Skill Evolution；进化搜索：AlphaEvolve；自我修改：Darwin Gödel Machine、Harness Evolution；Recursive Self-Improvement、能力增长与验证边界

## Agent 自我改进与自进化

**贯穿模型写作切入点**　固定离线评估与预算，区分反馈改写、训练权重更新和可评分组件改进带来的增益。

### Self-Refine、Reflexion 与 Self-Rewarding

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **论文** [Self-Refine: Iterative Refinement with Self-Feedback](<https://arxiv.org/abs/2303.17651>) — 原始论文。核对反馈–修订循环与停止条件。
- **论文** [Reflexion](<https://arxiv.org/abs/2303.11366>) — 原始论文。读自然语言反馈、episodic memory 与迭代试验。
- **论文** [Self-Rewarding Language Models](<https://arxiv.org/abs/2401.10020>) — 原始论文。看模型判分转成偏好样本的迭代过程。

### AlphaEvolve 与 Darwin Gödel Machine

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **工程教程** [Anthropic: Demystifying Evals for AI Agents](<https://www.anthropic.com/research/demystifying-evals-for-ai-agents>) — 对照 agent 框架、grader、轨迹和失败用例设计可复核的改进流程。
- **技术博客** [AlphaEvolve: A Gemini-powered coding agent for designing advanced algorithms](<https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/>) — 作者发布。看候选生成、确定性评分与算法优化实验。
- **论文** [Darwin Gödel Machine](<https://arxiv.org/abs/2505.22954>) — 原始论文。读受控基准中的候选保留、评测反馈与改进边界。

### Harness、Skill 与 Evaluator 演进

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **源码教程** [Agent Skills Specification](<https://agentskills.io/specification>) — 查看技能目录、元数据和按需加载，核对 progressive disclosure 的输入和边界。
- **工程教程** [Equipping Agents for the Real World with Agent Skills](<https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills>) — 工程指南。核对技能发现、按需载入和上下文成本。
- **论文** [Darwin Gödel Machine](<https://arxiv.org/abs/2505.22954>) — 原始论文。读受控基准中的候选保留、评测反馈与改进边界。

## 递归自我改进 RSI

**贯穿模型写作切入点**　以固定评测、holdout 任务和预算建立闭环图，按 prompt、skill、代码组件、权重四类度量改进与回退。

### Recursive Self-Improvement 与反馈验证

- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **工程教程** [Anthropic: Demystifying Evals for AI Agents](<https://www.anthropic.com/research/demystifying-evals-for-ai-agents>) — 对照 agent 框架、grader、轨迹和失败用例设计可复核的改进流程。
- **论文** [Darwin Gödel Machine](<https://arxiv.org/abs/2505.22954>) — 原始论文。读受控基准中的候选保留、评测反馈与改进边界。
- **技术博客** [AlphaEvolve: A Gemini-powered coding agent for designing advanced algorithms](<https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/>) — 作者发布。看候选生成、确定性评分与算法优化实验。

### Prompt、Skill、Weight 修改与能力增长边界

- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **论文** [Self-Refine: Iterative Refinement with Self-Feedback](<https://arxiv.org/abs/2303.17651>) — 原始论文。核对反馈–修订循环与停止条件。
- **工程教程** [Equipping Agents for the Real World with Agent Skills](<https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills>) — 工程指南。核对技能发现、按需载入和上下文成本。
- **论文** [Self-Rewarding Language Models](<https://arxiv.org/abs/2401.10020>) — 原始论文。看模型判分转成偏好样本的迭代过程。
- **论文** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/abs/2512.08296>) — 原始论文。比较等预算下不同拓扑，检查任务结构、协调开销与错误放大的关系。

## 关联章节

- [4.4 记忆与经验学习](../04-AgentMemory/reference.md)
- [5.4 后训练数据与自我对话](../../05-DataEvaluation/04-PostTrainData/reference.md)
