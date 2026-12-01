<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.9 知识蒸馏与能力迁移

**大纲范围**　知识表示：Logit KD、Sequence KD；轨迹学习：Offline Distillation、GKD、On-Policy Distillation；教师机制：Multi-Teacher Distillation、On-Policy Self-Distillation；Distribution Shift、蒸馏与强化学习

**贯穿模型写作切入点**　比较教师 logits、教师生成答案与学生在线轨迹三种数据路径，分别计算 teacher serving 成本。

## Logit KD、Sequence KD 与多教师蒸馏

- **工程解读** [NeMo RL: Multi-Teacher On-Policy Distillation](<https://github.com/NVIDIA-NeMo/RL/blob/main/docs/about/algorithms/mopd.md>) — 看 student rollouts、teacher routing 与 logits 比较中的吞吐、显存和打包开销。
- **技术博客** [Thinking Machines Lab: On-Policy Distillation](<https://thinkingmachines.ai/blog/on-policy-distillation/>) — 用逐 token 举例对比离线教师采样、学生在线采样及学习信号，提供作者的实验曲线。
- **论文** [Distilling the Knowledge in a Neural Network](<https://arxiv.org/abs/1503.02531>) — 原始论文。读 soft targets、温度和多模型知识压缩。
- **论文** [Sequence-Level Knowledge Distillation](<https://arxiv.org/abs/1606.07947>) — 原始论文。对照 word-level KD 与教师生成序列。

## GKD 与 On-policy Distillation

- **技术博客** [Thinking Machines Lab: On-Policy Distillation](<https://thinkingmachines.ai/blog/on-policy-distillation/>) — 用逐 token 举例对比离线教师采样、学生在线采样及学习信号，提供作者的实验曲线。
- **工程教程** [Hugging Face TRL: GKD Trainer](<https://huggingface.co/docs/trl/gkd_trainer>) — 对照教师与学生采样、混合 on-policy 比例、loss 和训练配置。
- **工程解读** [NeMo RL: Multi-Teacher On-Policy Distillation](<https://github.com/NVIDIA-NeMo/RL/blob/main/docs/about/algorithms/mopd.md>) — 看 student rollouts、teacher routing 与 logits 比较中的吞吐、显存和打包开销。
- **论文** [On-Policy Distillation of Language Models](<https://arxiv.org/abs/2306.13649>) — 原始论文。读学生采样轨迹与不同 divergence 的影响。

## 自蒸馏

- **技术博客** [Thinking Machines Lab: On-Policy Distillation](<https://thinkingmachines.ai/blog/on-policy-distillation/>) — 用逐 token 举例对比离线教师采样、学生在线采样及学习信号，提供作者的实验曲线。
- **工程教程** [Hugging Face TRL: GKD Trainer](<https://huggingface.co/docs/trl/gkd_trainer>) — 对照教师与学生采样、混合 on-policy 比例、loss 和训练配置。
- **工程解读** [NeMo RL: Multi-Teacher On-Policy Distillation](<https://github.com/NVIDIA-NeMo/RL/blob/main/docs/about/algorithms/mopd.md>) — 看 student rollouts、teacher routing 与 logits 比较中的吞吐、显存和打包开销。
- **论文** [Distilling the Knowledge in a Neural Network](<https://arxiv.org/abs/1503.02531>) — 原始论文。读 soft targets、温度和多模型知识压缩。
- **论文** [Born Again Neural Networks](<https://arxiv.org/abs/1805.04770>) — 原始论文。核对同架构教师–学生迭代及 ensemble 对照。

## 关联章节

- [5.3 数据蒸馏](../../05-DataEvaluation/03-DataDistillation/reference.md)
- [13.8 知识蒸馏系统](../../../03-Software/13-RLSystems/08-DistillationSystems/reference.md)
