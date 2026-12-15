<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.8 持续学习与知识保持

## 内容与阅读顺序

旧设备接口用 `timeout=5` 表示 5 秒，新接口要求 `timeout_ms=5000`。模型学会了新字段，却把 5000 原样传给旧接口。两个调用都能通过类型检查，旧设备的超时上限却变成原来的 1,000 倍。新版在新任务上得分更高，能否上线？

- 从旧设备接口到新任务版本
- 继续预训练、持续微调与回放
- 新能力收益与旧能力遗忘
- 从跨版本回归到发布决策
- 总结与思考

## REFERENCE 资料与阅读定位

- **原始论文** [Gururangan 等，Don't Stop Pretraining: Adapt Language Models to Domains and Tasks（ACL 2020，arXiv:2004.10964）](<https://aclanthology.org/2020.acl-main.740.pdf#page=3>) — §3 Domain-Adaptive Pretraining 与 §4 Task-Adaptive Pretraining。读 DAPT 与 TAPT 的语料差别和对应结果，分开记录领域适应收益与跨任务遗忘的评测需求。

- **原始论文** [Ibrahim 等，Simple and Scalable Strategies to Continually Pre-train Large Language Models（TMLR 2024，arXiv:2403.08763v4）](<https://arxiv.org/abs/2403.08763v4>) — 对照学习率重启与旧语料回放。

- **原始论文** [Chen 等，CoIN: A Benchmark of Continual Instruction Tuning for Multimodel Large Language Models（NeurIPS 2024）](<https://proceedings.neurips.cc/paper_files/paper/2024/hash/6a45500d9eda640deed90d8a62742be5-Abstract-Datasets_and_Benchmarks_Track.html>) — 核对多模态任务顺序与遗忘指标。

- **原始论文** [Smith 等，Continual Diffusion: Continual Customization of Text-to-Image Diffusion with C-LoRA（arXiv:2304.06027）](<https://arxiv.org/abs/2304.06027>) — 检查连续生成任务的旧分布保持。

- **原始论文** [Sun 等，Learning to (Learn at Test Time): RNNs with Expressive Hidden States（arXiv:2407.04620）](<https://arxiv.org/abs/2407.04620>) — §2 的 TTT 层及线性、MLP 隐状态实现，核对内循环自监督损失、状态更新与外循环训练的分工。

- **原始论文** [Zuo 等，TTRL: Test-Time Reinforcement Learning（arXiv:2504.16084）](<https://arxiv.org/abs/2504.16084>) — 检查测试时伪奖励的构造和偏差。

### 延伸阅读

- **原始论文** [Kirkpatrick 等，Overcoming catastrophic forgetting in neural networks（PNAS 2017，arXiv:1612.00796）](<https://arxiv.org/pdf/1612.00796#page=2>) — 查看 EWC 对旧任务参数重要性的加权和实验协议，用作稳定性–可塑性的经典对照。

- **原始论文** [Abbes 等，Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language Models（PMLR 330，2026）](<https://proceedings.mlr.press/v330/abbes26a.html>) — 比较回放比例与新旧梯度方向。

- **原始论文** [Wang 与 Li，LEMoE: Advanced Mixture of Experts Adaptor for Lifelong Model Editing of Large Language Models（EMNLP 2024）](<https://aclanthology.org/2024.emnlp-main.149/>) — 检查模型编辑后的专家路由和旧知识保留。

- **原始论文** [Li 等，Multimodal Continual Instruction Tuning with Dynamic Gradient Guidance（CVPR 2026，arXiv:2511.15164）](<https://arxiv.org/abs/2511.15164>) — 追踪动态梯度引导的更新方向。

- **原始论文** [Zelikman 等，STaR: Bootstrapping Reasoning With Reasoning（NeurIPS 2022，arXiv:2203.14465）](<https://arxiv.org/abs/2203.14465>) — 区分自生成推理、答案验证与再训练。

- **原始论文** [Zhao 等，Absolute Zero: Reinforced Self-play Reasoning with Zero Data（NeurIPS 2025）](<https://papers.nips.cc/paper_files/paper/2025/hash/9837dc00ff67d176373268ed48042d49-Abstract-Conference.html>) — 检查自拟任务的验证条件。

- **原始论文** [Yang 等，CoEvolve: Training LLM Agents via Agent-Data Mutual Evolution（ACL 2026）](<https://aclanthology.org/2026.acl-long.1055/>) — 追踪任务数据与智能体能力的共同变化。

- **预印本** [Tu 等，Chain-of-Experience for Continual LLM Improvement（arXiv:2608.18027）](<https://arxiv.org/abs/2608.18027>) — 核对经验筛选及后续任务复用方式。

- **预印本** [Lu 与 Gong，ASCENT: Online Test-Time Training of Long-Horizon Agents via Self-Distillation of Verified Experience（arXiv:2610.05303）](<https://arxiv.org/abs/2610.05303>) — 追踪验证经验到在线自蒸馏的过程。

- **预印本** [Zhao 等，Continual Learning Exam: Benchmarking Long-Horizon RSI and Experiential Learning in LLM Agents（arXiv:2610.33956）](<https://arxiv.org/abs/2610.33956>) — 对照长时任务中的经验积累与跨任务迁移。

- **综述** [Zheng 等，Towards Lifelong Learning of Large Language Models: A Survey](<https://doi.org/10.1145/3716629>) — 对照终身学习任务定义与能力保持的评估条件。

- **综述** [Shi 等，Continual Learning of Large Language Models: A Comprehensive Survey](<https://doi.org/10.1145/3735633>) — 比较回放、参数保护与结构扩展所需的训练资源。

- **综述** [Chen 等，Beyond Static Models: An Evolving Framework for Continual Learning in Large Language Models across Training Stages（arXiv:2603.12658）](<https://arxiv.org/abs/2603.12658>) — 区分预训练、微调与部署后持续学习的更新对象。

## 配图与复算

Ibrahim 等[图 5](https://arxiv.org/html/2403.08763v4#S6.F5)对照 405M 模型的 Pile 旧域与 SlimPajama、德语新域损失。[版本矩阵](images/lab.html#matrix)使用[教学分数](images/model.mjs)，选择 V5 并将领域知识下降设为 10。
