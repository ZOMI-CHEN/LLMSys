<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 奖励建模与偏好优化

## 内容与阅读顺序

同一条 MoE 回答，写得更短会不会更好？评审者必须先知道用户要一句定义，还是要据此设计系统。把任务和评审理由保存在同一条记录里，就可以用它训练一个评分器，也可以直接更新生成回答的策略。

- 从候选回答到偏好数据
- 用偏好对训练奖励模型
- 用偏好对直接优化策略
- 奖励可靠性与评分成本
- 总结与思考

## REFERENCE 资料与阅读定位

- **原始论文** [Ouyang 等，Training language models to follow instructions with human feedback（NeurIPS 2022，arXiv:2203.02155）](<https://arxiv.org/abs/2203.02155>) — 核对排序数据与奖励模型训练目标。

- **原始论文** [Bradley、Terry，RANK ANALYSIS OF INCOMPLETE BLOCK DESIGNS: THE METHOD OF PAIRED COMPARISONS（Biometrika 39(3–4)，324–345，1952）](<https://doi.org/10.1093/biomet/39.3-4.324>) — 从成对比较概率推导分差的可辨识性。

- **原始论文** [Lightman 等，Let's Verify Step by Step（ICLR 2024，arXiv:2305.20050）](<https://arxiv.org/abs/2305.20050>) — §2–3，重点对照过程监督、结果监督和评测候选数量。对照结果监督与过程监督、PRM800K 标注及候选采样；区分步骤评分和最后答案正确性。

- **原始论文** [Mahan 等，Generative Reward Models（2024，arXiv:2410.12832）](<https://arxiv.org/abs/2410.12832>) — §4 生成式奖励方法、§5.2 推理任务实验。方法段核对用 LLM 生成判断的反馈形式，以及候选输入、生成长度与打分开销。

- **原始论文** [Zijun Liu 等，Inference-Time Scaling for Generalist Reward Modeling（2025，arXiv:2504.02495）](<https://arxiv.org/abs/2504.02495>) — 比较增加评判预算后的可靠性。

- **原始论文** [Gunjal 等，Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains（2025，arXiv:2507.17746）](<https://arxiv.org/abs/2507.17746>) — 检查评分细则怎样聚合成奖励。

- **原始论文** [Rafailov 等，Direct Preference Optimization: Your Language Model is Secretly a Reward Model（NeurIPS 2023，arXiv:2305.18290）](<https://arxiv.org/abs/2305.18290>) — §4，重点式 (5)–(7) 的奖励重参数化和偏好损失。对照 Bradley–Terry 偏好、带 KL 约束的最优策略和 DPO 的相对参考策略对数比。

- **原始论文** [Malik 等，RewardBench 2: Advancing Reward Model Evaluation（2025，arXiv:2506.01937）](<https://arxiv.org/abs/2506.01937>) — 检查候选回答构造和分项评测。

- **原始论文** [Gao 等，Scaling Laws for Reward Model Overoptimization（ICML 2023，arXiv:2210.10760）](<https://arxiv.org/abs/2210.10760>) — 比较代理奖励增长与独立评价回落。

- **官方文档** [Hugging Face TRL，DPO Trainer](<https://huggingface.co/docs/trl/dpo_trainer>) — 核对参考模型、损失类型和训练参数。

### 延伸阅读

- **原始论文** [Bai 等，Constitutional AI: Harmlessness from AI Feedback（2022，arXiv:2212.08073）](<https://arxiv.org/abs/2212.08073>) — 区分基于规则的自我修订和 AI 偏好标注。

- **原始论文** [Chen 等，RM-R1: Reward Modeling as Reasoning（2025，arXiv:2505.02387）](<https://arxiv.org/abs/2505.02387>) — 追踪评分前的推理过程与训练反馈。

- **原始论文** [Xie 等，Step-wise Rubric Rewards for LLM Reasoning（2026，arXiv:2605.17291）](<https://arxiv.org/abs/2605.17291>) — 定位逐步评分与整段评分的差异。

- **原始论文** [Ding 等，EvoRubrics: Dynamic Rubrics as Rewards via Adversarial Co-Evolution for LLM Reinforcement Learning（2026，arXiv:2606.23038）](<https://arxiv.org/abs/2606.23038>) — 检查评分细则如何随训练演化。

- **原始论文** [Azar 等，A General Theoretical Paradigm to Understand Learning from Human Preferences（AISTATS 2024，arXiv:2310.12036）](<https://arxiv.org/abs/2310.12036>) — 比较 IPO 与 DPO 对偏好差距的约束。

- **原始论文** [Ethayarajh 等，KTO: Model Alignment as Prospect Theoretic Optimization（ICML 2024，arXiv:2402.01306）](<https://arxiv.org/abs/2402.01306>) — 检查非配对反馈如何进入训练。

- **原始论文** [Meng 等，SimPO: Simple Preference Optimization with a Reference-Free Reward（NeurIPS 2024，arXiv:2405.14734）](<https://arxiv.org/abs/2405.14734>) — 分析长度归一化和目标间隔。

- **官方技术资料** [Ai2，Olmo 3: Charting a path through the model flow to lead open-source AI（2025）](<https://allenai.org/blog/olmo3>) — 核对公开后训练阶段及其数据配方。

- **原始论文** [Cobbe 等，Training Verifiers to Solve Math Word Problems（arXiv:2110.14168）](<https://arxiv.org/abs/2110.14168>) — 检查数学候选答案的生成与验证器排序。

- **综述** [Zhong 等，A Comprehensive Survey of Reward Models: Taxonomy, Applications, Challenges, and Future（arXiv:2504.12328）](<https://arxiv.org/abs/2504.12328>) — 按输入、输出和监督粒度比较奖励模型。

- **技术资料** [Nathan Lambert，RLHF Book: Reinforcement Learning from Human Feedback and LLM Post-Training](<https://rlhfbook.com/>) — 对照偏好数据收集与策略优化章节。

- **官方文档** [Hugging Face TRL，Reward Modeling](<https://huggingface.co/docs/trl/reward_trainer>) — 核对成对样本格式和奖励差损失。

- **官方文档** [NVIDIA，Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 查看环境如何返回可验证奖励。

## 配图与复算

[DPO 图 2](https://arxiv.org/html/2305.18290v3#S6.F2) 的[左图](https://arxiv.org/html/2305.18290v3/frontier.svg)与[右图](https://arxiv.org/html/2305.18290v3/tldr_winrate_vs_temp.svg)为 Rafailov 等的原始 SVG，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 并排展示。左图看等 KL 下的奖励，右图比较不同采样温度下的摘要胜率。另见 [DeepSeek-GRM 评审采样实验](https://arxiv.org/abs/2504.02495)和[本地原图](images/paper-deepseek-grm-sampling.png)。运行 `python3 images/verify-preference.py` 复算排序与 DPO 损失。
