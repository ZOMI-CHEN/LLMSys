<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.10 持续学习与能力演进

**大纲范围**　持续更新：Continual Pre-Training、Continual Fine-Tuning；知识保持：Replay、Catastrophic Forgetting、Knowledge Retention；能力迁移与持续提升

**贯穿模型写作切入点**　固定新域 token 预算，给两类模型做 replay 配比和 held-out 老任务对照。

## Instruction Tuning

- **官方资料** [Hugging Face TRL SFT Trainer](<https://huggingface.co/docs/trl/sft_trainer>) — 官方文档。查 chat format、packing、loss mask 与 PEFT 集成。
- **官方资料** [Hugging Face Transformers: Chat templates](<https://huggingface.co/docs/transformers/en/chat_templating>) — 官方文档。对照 role 标记、特殊 token 和 generation prompt。
- **课程视频** [Nathan Lambert: Post-Training Course](<https://rlhfbook.com/course>) — 按奖励模型、偏好训练和 RL 分讲授课，定位对应主题的视频和讲义。
- **论文** [Finetuned Language Models Are Zero-Shot Learners](<https://arxiv.org/abs/2109.01652>) — 原始论文。看指令模板、任务混合和 held-out 任务。
- **论文** [Training Language Models to Follow Instructions with Human Feedback](<https://arxiv.org/abs/2203.02155>) — 原始论文。读示范、偏好打分与 PPO 的数据和算力流。

## Continued Pretraining、Domain Adaptation 与 Replay

- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **论文** [DataComp-LM](<https://arxiv.org/abs/2406.11794>) — 原始论文。看统一训练配方下过滤方案、训练 token 预算和数据集比较。
- **论文** [Don't Stop Pretraining](<https://arxiv.org/abs/2004.10964>) — 原始论文。对照 domain-adaptive 与 task-adaptive pretraining。
- **论文** [Simple and Scalable Strategies to Continually Pre-train Large Language Models](<https://arxiv.org/abs/2403.08763>) — 原始论文。查学习率重启、衰减与 replay 配比。
