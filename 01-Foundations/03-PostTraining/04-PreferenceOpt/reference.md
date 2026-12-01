<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.4 奖励建模与偏好优化

**大纲范围**　偏好建模：Bradley–Terry、Reward Model；反馈机制：RLHF、RLAIF、Outcome/Process Reward；直接偏好优化：DPO、IPO、SimPO

## 奖励模型与偏好建模

**贯穿模型写作切入点**　用固定 prompt 构造偏好对、步骤标注和结果标签，记录生成及评分成本。

### Bradley–Terry 与 Preference Pair

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程视频** [Nathan Lambert: Post-Training Course](<https://rlhfbook.com/course>) — 按奖励模型、偏好训练和 RL 分讲授课，定位对应主题的视频和讲义。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **论文** [Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](<https://doi.org/10.1093/biomet/39.3-4.324>) — 原始论文。推导从潜在分数到成对胜率的假设。
- **论文** [Direct Preference Optimization](<https://arxiv.org/abs/2305.18290>) — 原始论文。推导 KL 正则下的隐式奖励和离线偏好损失。

### Reward Model 与 Outcome Reward

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程视频** [Nathan Lambert: Post-Training Course](<https://rlhfbook.com/course>) — 按奖励模型、偏好训练和 RL 分讲授课，定位对应主题的视频和讲义。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。
- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。

### Process Reward

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。
- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **论文** [Let's Verify Step by Step](<https://arxiv.org/abs/2305.20050>) — 原始论文。对照过程监督、结果监督和步骤标注。

## 直接偏好优化

**贯穿模型写作切入点**　固定偏好数据与模型初始化，记录是否需 reference forward、实际 token 权重以及长度偏差。

### DPO 与 Implicit Reward

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **原理教程** [Hugging Face TRL: DPO Trainer](<https://huggingface.co/docs/trl/dpo_trainer>) — 把隐式奖励、参考策略与偏好样本的符号对应到损失选项和数据结构。
- **论文** [Direct Preference Optimization](<https://arxiv.org/abs/2305.18290>) — 原始论文。推导 KL 正则下的隐式奖励和离线偏好损失。

### IPO、KTO 与 SimPO

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **论文** [A General Theoretical Paradigm to Understand Learning from Human Preferences](<https://arxiv.org/abs/2310.12036>) — 原始论文。定位 ΨPO、IPO 和确定性偏好下的过拟合。
- **论文** [KTO: Model Alignment as Prospect Theoretic Optimization](<https://arxiv.org/abs/2402.01306>) — 原始论文。看二元 desirable/undesirable 标签和效用函数。
- **论文** [SimPO: Simple Preference Optimization with a Reference-Free Reward](<https://arxiv.org/abs/2405.14734>) — 原始论文。核对长度归一化、目标 margin 与数据设置。

### Offline Preference Learning

- **原理教程** [Hugging Face TRL: DPO Trainer](<https://huggingface.co/docs/trl/dpo_trainer>) — 把隐式奖励、参考策略与偏好样本的符号对应到损失选项和数据结构。
- **工程教程** [Hugging Face TRL: KTO Trainer](<https://huggingface.co/docs/trl/kto_trainer>) — 用可接受和不可接受样本的格式解释非成对偏好目标与配置。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **官方资料** [Hugging Face TRL](<https://huggingface.co/docs/trl/index>) — 官方文档。对照 SFT、DPO、PPO、GRPO 和蒸馏训练器接收的数据与输出。

## 后训练与对齐技术演进

**贯穿模型写作切入点**　按监督样本、偏好对、可验证结果和环境回传分别列明训练信号与资源开销。

### SFT、RLHF 与 DPO

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程视频** [Nathan Lambert: Post-Training Course](<https://rlhfbook.com/course>) — 按奖励模型、偏好训练和 RL 分讲授课，定位对应主题的视频和讲义。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。
- **论文** [Direct Preference Optimization](<https://arxiv.org/abs/2305.18290>) — 原始论文。推导 KL 正则下的隐式奖励和离线偏好损失。

### RLVR、Reasoning RL 与 Agentic RL

- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **工程案例** [Hugging Face Open R1](<https://github.com/huggingface/open-r1>) — 用 recipe 区分监督、GRPO、生成数据与评测四条流水线。
- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。
- **论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/abs/2508.03680>) — 原始论文。定位解耦执行、轨迹分解和 credit assignment。

### Constitutional AI

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程视频** [Nathan Lambert: Post-Training Course](<https://rlhfbook.com/course>) — 按奖励模型、偏好训练和 RL 分讲授课，定位对应主题的视频和讲义。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。
- **论文** [Constitutional AI: Harmlessness from AI Feedback](<https://www.anthropic.com/news/constitutional-ai-harmlessness-from-ai-feedback>) — 原始论文。看自我批改、修订和 AI 反馈的实验。

## 关联章节

- [3.7 RL 稳定性与探索](../07-RLStability/reference.md)
- [13.6 奖励计算与轨迹管理](../../../03-Software/13-RLSystems/06-RewardTrajectories/reference.md)
