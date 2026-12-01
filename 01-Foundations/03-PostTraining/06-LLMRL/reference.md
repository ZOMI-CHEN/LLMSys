<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.6 大模型 RL 算法

**大纲范围**　可验证奖励：RLVR、Verifier；优势估计：RLOO、GRPO；策略更新与采样优化：DAPO、GSPO、CISPO；Importance Sampling、Token/Sequence-level Optimization

## GRPO 与新一代策略优化

**贯穿模型写作切入点**　固定 rollout 数量，核对两类模型的有效样本率、更新粒度、比值分布和裁剪触发率。

### GRPO 与 Dr.GRPO

- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **课程讲义** [UC Berkeley Scalable AI: RL Algorithms for Post-Training](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf>) — 大学讲义。并排核对 PPO、GRPO、GSPO 和 CISPO 的梯度与采样口径。
- **论文** [DeepSeekMath](<https://arxiv.org/abs/2402.03300>) — 技术报告。读 GRPO 的群组相对优势、策略比值和 KL。
- **论文** [Understanding R1-Zero-Like Training](<https://arxiv.org/abs/2503.20783>) — 原始论文。读 GRPO 长度归一化和标准差带来的优化偏差。

### DAPO、Dynamic Sampling 与 Clipping

- **课程讲义** [UC Berkeley Scalable AI: RL Algorithms for Post-Training](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf>) — 大学讲义。并排核对 PPO、GRPO、GSPO 和 CISPO 的梯度与采样口径。
- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **工程教程** [DAPO Project](<https://dapo-sia.github.io/>) — 读文中策略训练图、训练曲线和开源训练入口，复核动态采样和 clip 条件。
- **论文** [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](<https://arxiv.org/abs/2503.14476>) — 原始论文。读 Clip-Higher、Dynamic Sampling、token-level loss 和过长样本处理。

### GSPO、CISPO 与 Token/Sequence Ratio

- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **论文** [Group Sequence Policy Optimization](<https://arxiv.org/abs/2507.18071>) — 原始论文。对比 sequence-level 比值、clipping 和 MoE 训练稳定性。
- **论文** [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](<https://arxiv.org/abs/2506.13585>) — 技术报告。读 CISPO 对 importance weight 的裁剪和训练设置。
- **课程讲义** [UC Berkeley Scalable AI: RL Algorithms for Post-Training](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf>) — 大学讲义。并排核对 PPO、GRPO、GSPO 和 CISPO 的梯度与采样口径。

## 可验证强化学习与推理能力训练

**贯穿模型写作切入点**　控制每题采样次数和长度，跟踪可验证正确率、输出熵、长尾 token 和奖励过优化。

### RLVR、DeepSeek-R1 与 Long CoT

- **工程案例** [Hugging Face Open R1](<https://github.com/huggingface/open-r1>) — 用 recipe 区分监督、GRPO、生成数据与评测四条流水线。
- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。
- **论文** [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](<https://arxiv.org/abs/2503.14476>) — 原始论文。读 Clip-Higher、Dynamic Sampling、token-level loss 和过长样本处理。

### Process/Outcome Reward 与 Verifier

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **论文** [Let's Verify Step by Step](<https://arxiv.org/abs/2305.20050>) — 原始论文。对照过程监督、结果监督和步骤标注。
- **论文** [Training Verifiers to Solve Math Word Problems](<https://arxiv.org/abs/2110.14168>) — 原始论文。看候选生成、结果验证、最佳候选选择和数据规模。

### Entropy Control 与 Reward Hacking

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **原理教程** [Hugging Face TRL: GRPO Trainer](<https://huggingface.co/docs/trl/grpo_trainer>) — 有在线采样、组内优势、长度归一化和各类 loss 的公式与示例。
- **课程讲义** [UC Berkeley Scalable AI: RL Algorithms for Post-Training](<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_15.pdf>) — 大学讲义。并排核对 PPO、GRPO、GSPO 和 CISPO 的梯度与采样口径。
- **论文** [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](<https://arxiv.org/abs/2506.13585>) — 技术报告。读 CISPO 对 importance weight 的裁剪和训练设置。
- **论文** [Scaling Laws for Reward Model Overoptimization](<https://arxiv.org/abs/2210.10760>) — 原始论文。看代理奖励升高与真实目标下降的对照实验。
