<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 后训练流程

## 内容与阅读顺序

- 从基座模型到目标行为。用末尾数字相同的三份回答检查评分规则。
- 四种反馈怎样进入训练。分别追踪候选来源、训练记录和监督位置。
- 三种公开配方的检查点与数据流。比较权重传递、拒绝采样和在线教师。
- 在线后训练的预算与瓶颈。先按批次核算队列和模型开销，再读累计训练曲线。

## REFERENCE 资料与阅读定位

- **技术报告** [Lambert 等，Tulu 3: Pushing Frontiers in Open Language Model Post-Training（2024，arXiv:2411.15124）](<https://arxiv.org/abs/2411.15124>) — 读完整 SFT、DPO、RLVR 配方及各阶段输入数据。

- **原始论文** [Ouyang 等，Training language models to follow instructions with human feedback（NeurIPS 2022，arXiv:2203.02155）](<https://arxiv.org/pdf/2203.02155#page=4>) — 图 2 与方法段按示范、偏好排序和 PPO 划分数据来源、监督信号和模型角色。

- **技术报告** [DeepSeek-AI，DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（2025，arXiv:2501.12948）](<https://arxiv.org/abs/2501.12948>) — §3「DeepSeek-R1」的四阶段流程。比较 Zero 直接 RL 与完整流程中的冷启动、推理 RL、拒绝采样后监督训练和再强化学习。

- **技术报告** [Xiaomi LLM-Core Team，MiMo-V2-Flash Technical Report（2026，arXiv:2601.02780）](<https://arxiv.org/abs/2601.02780>) — 对照图 3 的多教师反馈与表 7 的分任务得分。

- **原始论文** [Wallace 等，Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908) — 对照图像偏好对与去噪训练目标。

- **原始论文** [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://www.nature.com/articles/s41586-025-09422-z) — 图 2 对照两条路线。技术报告的拒绝采样段给出 60 万与 20 万的配比和第二次 SFT 的初始化。

- **原始论文** [Devvrit Khatri 等，The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/html/2510.13786v1#S0.F1) — 图 1 的[验证集](https://arxiv.org/html/2510.13786v1/paper_figs/100k.png)与 [AIME 2024](https://arxiv.org/html/2510.13786v1/paper_figs/100k_aime24.png) 原图内嵌于 [Draw.io 组图](images/scalerl-compute.drawio)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

### 延伸阅读

- **技术报告** [Grattafiori 等，The Llama 3 Herd of Models（arXiv:2407.21783）](<https://arxiv.org/abs/2407.21783>) — 比较拒绝采样、SFT 与 DPO 迭代中数据的来源。

- **原始论文** [Bai 等，Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback（arXiv:2204.05862）](<https://arxiv.org/abs/2204.05862>) — 比较有用性和无害性的偏好数据与在线反馈。

- **原始论文** [Bai 等，Constitutional AI: Harmlessness from AI Feedback（arXiv:2212.08073）](<https://arxiv.org/abs/2212.08073>) — 区分自我批评修订和 AI 偏好驱动的强化学习。

## 配图与复算

Lambert 等，[Tülu 3 图 1](https://arxiv.org/html/2411.15124#S0.F1)，[v5 论文原图](https://arxiv.org/html/2411.15124v5/tulu3_figure1_v2.png)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 原样收录。多教师段对照 MiMo-V2-Flash 图 3 和表 7。Tülu 3 表 6 比较 8B 的三个检查点。模型预算依据[全书模型规范](../../../model-spec.md)第 2、4 节。其他规模曲线与组内信号的分析见 [2.5](../05-RLFoundations/main.md)。

### 本节与 2.5 共用的图源和复算入口

| 正文资源 | 版本与定位 | 资产处理 |
| --- | --- | --- |
| [mimo-mopd.png](images/mimo-mopd.png) | [MiMo-V2-Flash 报告 v2 图 3](https://arxiv.org/html/2601.02780v2#S4.F3) | 保留原图各阶段、箭头与训练信号 |
| [rl-scaling-qwen.png](images/rl-scaling-qwen.png) | [Tan 等，ACL 2026 图 1，第 2 页](https://aclanthology.org/2026.acl-long.1444.pdf#page=2) | 从会议版 PDF 裁出四个原始分图 |
| [dapo-entropy.png](images/dapo-entropy.png) | [Yu 等，NeurIPS 2025 图 2，第 3 页](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf#page=3) | 从会议版 PDF 裁出成对的准确率与熵曲线 |
| [后训练算例](images/post-training-lab.html#rollout) | 发现概率、混合奖励组及训推背压 | 在本节 images 目录运行 `node post-training-lab.mjs` 复算默认值与边界 |
