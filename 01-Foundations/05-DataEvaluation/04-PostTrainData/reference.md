<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.4 后训练数据与自我对话

**大纲范围**　后训练数据：Instruction、Preference Pair、CoT、Rejection Sampling、Verifiable Task；自我生成与自举学习：Self-Instruct、Self-Dialogue、STaR；自我博弈：Self-Play、Absolute Zero；自我评价、数据反馈闭环与 Model Collapse

## 后训练数据工程

**贯穿模型写作切入点**　定义共同的消息与轨迹 schema，按监督 token、偏好对和可验证结果统计训练数据规模。

### SFT、Conversation Format 与 Preference

- **官方资料** [Hugging Face TRL SFT Trainer](<https://huggingface.co/docs/trl/sft_trainer>) — 官方文档。查 chat format、packing、loss mask 与 PEFT 集成。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **官方资料** [Hugging Face Transformers: Chat templates](<https://huggingface.co/docs/transformers/en/chat_templating>) — 官方文档。对照 role 标记、特殊 token 和 generation prompt。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。
- **论文** [UltraFeedback](<https://arxiv.org/abs/2310.01377>) — 原始论文。读多维 AI 偏好标注、提示与对照结果。

### CoT、Reward 与 Agent Trajectory

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **论文** [Let's Verify Step by Step](<https://arxiv.org/abs/2305.20050>) — 原始论文。对照过程监督、结果监督和步骤标注。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。
- **论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/abs/2508.03680>) — 原始论文。定位解耦执行、轨迹分解和 credit assignment。

## 合成数据与数据飞轮

**贯穿模型写作切入点**　比较两个模型担任教师时的生成成本、规则过滤通过率和学生增益。

### Self-Instruct 与 Teacher Generation

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **工程教程** [Hugging Face Synthetic Data Generator](<https://huggingface.co/blog/synthetic-data-generator>) — 跟读从提示模板、标签生成到结果检查的数据流水线，可比较不同教师的质量和成本。
- **工程案例** [Hugging Face Open R1](<https://github.com/huggingface/open-r1>) — 用 recipe 区分监督、GRPO、生成数据与评测四条流水线。
- **论文** [Self-Instruct](<https://arxiv.org/abs/2212.10560>) — 原始论文。读模板生成、拒绝规则及人工评估。
- **论文** [Sequence-Level Knowledge Distillation](<https://arxiv.org/abs/1606.07947>) — 原始论文。对照 word-level KD 与教师生成序列。

### Self-Play、Rule Verification 与 Quality Filtering

- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **工程教程** [Hugging Face Synthetic Data Generator](<https://huggingface.co/blog/synthetic-data-generator>) — 跟读从提示模板、标签生成到结果检查的数据流水线，可比较不同教师的质量和成本。
- **论文** [Self-playing Adversarial Language Game Enhances LLM Reasoning](<https://arxiv.org/abs/2404.10642>) — 原始论文。对照自博弈任务构建与迭代训练。
- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。
- **论文** [DataComp-LM](<https://arxiv.org/abs/2406.11794>) — 原始论文。看统一训练配方下过滤方案、训练 token 预算和数据集比较。
