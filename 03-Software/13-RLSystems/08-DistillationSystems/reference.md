<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.8 知识蒸馏系统

**大纲范围**　Teacher-Student Architecture、Offline Distillation、On-Policy Distillation、Multi-Teacher Distillation、Self-Distillation；教师推理、学生采样与训练、Logit/Trajectory Transfer；教师计算复用、Top-k Logits 压缩；动态数据生成、异构计算与教师学生资源配比

**贯穿模型写作切入点**　对照 packing 后有效 token、LoRA 增量权重与教师推理独占资源。

## Conversation Packing 与 LoRA/QLoRA

- **工程教程** [Hugging Face: Parameter-Efficient Fine-Tuning](<https://huggingface.co/docs/transformers/en/peft>) — 比较 adapter 与全参更新，跟读加载、训练、切换与保存的示例。
- **技术博客** [Making LLMs Even More Accessible with bitsandbytes, 4-bit Quantization and QLoRA](<https://huggingface.co/blog/4bit-transformers-bitsandbytes>) — 通过权重精度、NF4、double quantization 和低秩适配的示例解释 QLoRA。
- **官方资料** [Hugging Face TRL SFT Trainer](<https://huggingface.co/docs/trl/sft_trainer>) — 官方文档。查 chat format、packing、loss mask 与 PEFT 集成。
- **论文** [LoRA: Low-Rank Adaptation of Large Language Models](<https://arxiv.org/abs/2106.09685>) — 原始论文。推导低秩更新参数量及推理合并。
- **论文** [QLoRA: Efficient Finetuning of Quantized LLMs](<https://arxiv.org/abs/2305.14314>) — 原始论文。读 NF4、double quantization 与 paged optimizers。

## Teacher Serving 与 On-policy KD

- **工程教程** [Hugging Face TRL: GKD Trainer](<https://huggingface.co/docs/trl/gkd_trainer>) — 对照教师与学生采样、混合 on-policy 比例、loss 和训练配置。
- **工程解读** [NeMo RL: Multi-Teacher On-Policy Distillation](<https://github.com/NVIDIA-NeMo/RL/blob/main/docs/about/algorithms/mopd.md>) — 看 student rollouts、teacher routing 与 logits 比较中的吞吐、显存和打包开销。
- **论文** [On-Policy Distillation of Language Models](<https://arxiv.org/abs/2306.13649>) — 原始论文。读学生采样轨迹与不同 divergence 的影响。
- **官方资料** [Hugging Face TRL](<https://huggingface.co/docs/trl/index>) — 官方文档。对照 SFT、DPO、PPO、GRPO 和蒸馏训练器接收的数据与输出。

## 关联章节

- [3.9 知识蒸馏与能力迁移](../../../01-Foundations/03-PostTraining/09-Distillation/reference.md)
- [5.3 数据蒸馏](../../../01-Foundations/05-DataEvaluation/03-DataDistillation/reference.md)
