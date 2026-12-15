<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.7 知识蒸馏与能力迁移

## 内容与阅读顺序

让学生写一段程序，依次输出 0 到 $n-1$。教师写出了 `for i in range(n): print(i)`。你能拿到最终代码、通过测试的修复过程，还是每一步的候选概率？如果学生已经写到 `range(1,`，教师还能在这个前缀上给出指导吗？这两个问题分别决定监督的内容和位置。

- 从教师回答到可监督样本
- 从教师前缀到学生前缀
- 多教师与跨模型迁移
- 生成、缓存与重算成本
- 总结与思考

## REFERENCE 资料与阅读定位

- **原始论文** [Kim、Rush，Sequence-Level Knowledge Distillation（EMNLP 2016，arXiv:1606.07947）](<https://aclanthology.org/D16-1139.pdf#page=2>) — §2.1–2.3 的词级、序列级及序列插值三个训练目标。定位词级蒸馏、序列级近似及教师 Beam Search，讨论固定教师输出与在线学生序列的分布差异。

- **原始论文** [Hinton、Vinyals、Dean，Distilling the Knowledge in a Neural Network（2015，arXiv:1503.02531）](<https://arxiv.org/pdf/1503.02531#page=2>) — 读 §2 的温度、软目标及混合损失，核对教师概率分布与硬标签提供的不同信息。

- **技术报告** [DeepSeek-AI，DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（2025，arXiv:2501.12948）](<https://arxiv.org/abs/2501.12948>) — 核对推理轨迹筛选与学生微调路径。

- **原始论文** [Agarwal 等，On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes（ICLR 2024，arXiv:2306.13649）](<https://arxiv.org/abs/2306.13649>) — §3.1 与训练流程伪代码。查 GKD 定义及算法，核对学生生成序列、教师条件分布和散度选择，定位在线采样增加的成本。

- **原始论文** [Hübotter 等，Reinforcement Learning via Self-Distillation（2026，arXiv:2601.20802）](<https://arxiv.org/abs/2601.20802>) — 检查自蒸馏信号如何参与策略更新。

- **原始论文** [Zhao 等，Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models（2026，arXiv:2601.18734）](<https://arxiv.org/abs/2601.18734>) — 区分同一模型在不同上下文中的师生角色。

- **技术报告** [Xiaomi LLM-Core Team，MiMo-V2-Flash Technical Report（2026，arXiv:2601.02780）](<https://arxiv.org/abs/2601.02780>) — 核对多教师分工与分任务指标。

- **原始论文** [Minixhofer、Ponti、Vulić，Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching（NeurIPS 2025）](<https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html>) — 核对跨词表近似似然匹配的目标。

- **原始论文** [Salimans、Ho，Progressive Distillation for Fast Sampling of Diffusion Models（ICLR 2022，arXiv:2202.00512）](<https://arxiv.org/abs/2202.00512>) — 追踪教师多步更新到学生单步的映射。

### 延伸阅读

- **企业报告** [Anthropic，Detecting and preventing distillation attacks（2026-02-23）](<https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks>) — 区分企业披露的观测与归因判断。

- **企业报告** [Anthropic，Countering misuse of AI: September 2026（2026-09）](<https://www.anthropic.com/threat-intelligence-report-september-2026>) — 核对报告日期和案例适用范围。

- **原始论文** [Hsieh 等，Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes（Findings of ACL 2023，arXiv:2305.02301）](<https://arxiv.org/abs/2305.02301>) — 区分解释步骤与最终标签的监督。

- **原始论文** [Gu 等，MiniLLM: On-Policy Distillation of Large Language Models（ICLR 2024，arXiv:2306.08543）](<https://arxiv.org/abs/2306.08543>) — 检查反向 KL 的采样分布与梯度估计。

- **官方文档** [NVIDIA，On-policy Distillation](<https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html>) — 追踪学生生成和教师打分的执行顺序。

- **官方文档** [NVIDIA，Nemotron 3.5 Super Training Recipe](<https://docs.nvidia.com/nemotron/latest/nemotron/super35/README.html>) — 检查教师配置和学生训练阶段。

- **原始论文** [Shenfeld 等，Self-Distillation Enables Continual Learning（2026，arXiv:2601.19897）](<https://arxiv.org/abs/2601.19897>) — 比较新任务学习和旧任务保持。

- **原始论文** [Penaloza 等，Privileged Information Distillation for Language Models（2026，arXiv:2602.04942）](<https://arxiv.org/abs/2602.04942>) — 定位训练时额外信息的可见边界。

- **原始论文** [Boizard 等，Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs（2024，arXiv:2402.12030）](<https://arxiv.org/abs/2402.12030>) — 对照不同分词器下的对齐单位。

- **原始论文** [Song 等，Consistency Models（ICML 2023，arXiv:2303.01469）](<https://arxiv.org/abs/2303.01469>) — 检查同一生成轨迹上不同时间点的一致性。

- **原始论文** [Yin 等，One-step Diffusion with Distribution Matching Distillation（CVPR 2024，arXiv:2311.18828）](<https://arxiv.org/abs/2311.18828>) — 区分生成分布与目标分布的打分网络。

- **原始论文** [Yin 等，Improved Distribution Matching Distillation for Fast Image Synthesis（NeurIPS 2024，arXiv:2405.14867）](<https://arxiv.org/abs/2405.14867>) — 核对分布匹配训练的稳定化措施。

- **原始论文** [Liu 等，Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow（ICLR 2023，arXiv:2209.03003）](<https://arxiv.org/abs/2209.03003>) — 分析路径拉直与采样步数的关系。

- **技术资料** [Thinking Machines Lab，On-Policy Distillation](<https://thinkingmachines.ai/blog/on-policy-distillation/>) — 追踪学生采样、教师评分与逐词元更新的先后顺序。

## 配图与复算

[两种前缀](images/prefix-fork.svg)按 `range(n)` 案例绘制。[缓存容量](images/cache-size.svg)按每个分数 2 B、每个索引 4 B 核算。SDPO 图 1 在主文，图 2、5、9 在进阶区。

## 配图来源与复算

- Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/html/2306.13649v3#S1.F1)，图 1，gkd.svg。保留三任务面板与图例。
- Hübotter 等，[Reinforcement Learning via Self-Distillation](https://arxiv.org/html/2601.20802v2)，原图 1、2、5、9 依次为 accuracy.svg、feedback.png、timing.svg、credit.png。分别比较生成预算、反馈内容、单步计时与候选词信用分配。
- 上述两篇均按 arXiv 标示的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用原图，未裁切或改动。其余机制图由本节例图重绘，仿真为教学算例。
- 本节目录下使用 Python 3 和 PyTorch 2.8 执行 python3 images/check_kd.py，直接读取正文函数，检查监督移位、梯度、空掩码和默认算例。
