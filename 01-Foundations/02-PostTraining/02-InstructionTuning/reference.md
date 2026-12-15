<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 监督微调

## 内容与阅读顺序

从条件似然出发，依次核对示范前缀、标签移位、轨迹筛选和单位监督成本。

- SFT 的训练目标与指令泛化
- 对话序列化与监督标签
- 从答案示范到推理与工具轨迹
- 监督密度、训练成本与评估
- 总结与思考

## REFERENCE 资料与阅读定位

- **官方文档** [Hugging Face Transformers，Chat templates](<https://huggingface.co/docs/transformers/chat_templating>) — 检查训练与生成模板的角色边界和特殊符号。

- **官方文档** [Hugging Face TRL，SFT Trainer](<https://huggingface.co/docs/trl/en/sft_trainer#train-on-assistant-messages-only>) — 读「Train on assistant messages only」与「Train on completion only」，核对两类数据结构、聊天模板和遮罩配置。

- **开源源码** [Hugging Face TRL，sft_trainer.py（v0.24.0）](<https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/sft_trainer.py#L133-L190>) — 静态追踪 `DataCollatorForLanguageModeling` 中的 `completion_mask`、`assistant_masks` 与 `labels`，核对 `-100` 的忽略语义和填充位置。

- **原始论文** [Guo 等，DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning（Nature 645，633–638，2025）](<https://www.nature.com/articles/s41586-025-09422-z>) — 按图 2 追踪冷启动与拒绝采样的检查点。

- **技术报告** [Kimi Team，Kimi K2: Open Agentic Intelligence（2025，arXiv:2507.20534）](<https://arxiv.org/abs/2507.20534>) — 结合第 3.1.1 节和图 8 核对工具执行及评分流程。

- **原始论文** [Wei 等，Finetuned Language Models Are Zero-Shot Learners（ICLR 2022，arXiv:2109.01652v5）](<https://arxiv.org/pdf/2109.01652v5#page=2>) — §2 和表 1 的任务簇划分、自然语言模板及留出任务评测，核对任务多样性如何影响零样本迁移。Instruction Tuning 与多任务监督学习。

- **原始论文** [Ouyang 等，Training language models to follow instructions with human feedback（NeurIPS 2022，arXiv:2203.02155）](<https://arxiv.org/abs/2203.02155>) — 追踪人工示范如何初始化后续策略。

- **原始论文** [Zhou 等，LIMA: Less Is More for Alignment（NeurIPS 2023，arXiv:2305.11206）](<https://arxiv.org/abs/2305.11206>) — 核对千条示范的筛选标准与开放式评测条件。

- **原始论文** [Wang 等，Self-Instruct: Aligning Language Models with Self-Generated Instructions（ACL 2023，arXiv:2212.10560v2）](<https://arxiv.org/abs/2212.10560v2>) — 从种子任务追踪指令生成、去重和过滤。

- **原始论文** [Wu 等，On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification（2026，arXiv:2508.05629v3）](<https://arxiv.org/abs/2508.05629v3>) — 推导停止梯度后的目标词元权重。

- **预印本** [Zhou 等，Compatibility-Aware Dynamic Fine-Tuning for Large Language Models（2026，arXiv:2606.11206）](<https://arxiv.org/abs/2606.11206>) — 区分样本兼容性估计、重加权和延迟改写。

### 延伸阅读

- **原始论文** [Muennighoff 等，s1: Simple test-time scaling（2025，arXiv:2501.19393v3）](<https://arxiv.org/abs/2501.19393v3>) — 分开比较轨迹筛选和推理预算控制的贡献。

- **技术报告** [Yang 等，Qwen3 Technical Report（2025，arXiv:2505.09388）](<https://arxiv.org/abs/2505.09388>) — 按图 1 对照冷启动、思考模式融合和蒸馏分支。

- **原始论文** [Schick 等，Toolformer: Language Models Can Teach Themselves to Use Tools（NeurIPS 2023，arXiv:2302.04761）](<https://arxiv.org/abs/2302.04761>) — 检查候选工具调用怎样按后续文本损失筛选。

- **技术报告** [Jung 等，ProCUA-SFT Technical Report（2026，arXiv:2606.17321）](<https://arxiv.org/abs/2606.17321>) — 核对桌面初始状态、动作协议和跨数据集迁移结果。

- **原始论文** [Shin 等，DynamixSFT: Dynamic Mixture Optimization of Instruction Tuning Collections（arXiv:2508.12116）](<https://arxiv.org/abs/2508.12116>) — 检查不同指令集合的混合比例如何随训练改变。

- **内部资料** [4.3 数据合成与蒸馏](../../04-Data/03-DataDistillation/reference.md) — 对照数据生成、清洗和配比流程，区分数据质量评价与学生模型的监督目标。

- **原始论文** Liu 等，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)，§4.2 对照图像条件与助手回答的自回归目标。
- **原始论文** Brooks 等，[InstructPix2Pix: Learning to Follow Image Editing Instructions](https://arxiv.org/abs/2211.09800)，§3.2 核对图像与文本条件下的噪声预测。

## 配图与复算

[FLAN Figure 1](images/flan-figure-1.png)取自[论文首页](https://arxiv.org/pdf/2109.01652v5#page=1)。上半图留出 NLI，下半图仅展示三类改善较明显的任务。

[目标对照](images/pretrain-sft-objectives.png)、[模板与标签](images/chat-template-pipeline.png)、[四种监督范围](images/sft-loss-masking.png)依次说明条件似然和损失位置。[三种示范](images/sft-supervision-evolution.png)、[候选筛选](images/rejection-sampling-loop.png)和[错误恢复](images/agent-trajectory-sft.png)分别对照监督内容、整条验收与逐步选取动作。

[两个生成边界](images/mask-boundaries.svg)按本节教学记录绘制。[工具数据流程](images/kimi-tools.svg)依据 [Kimi K2 图 8](https://arxiv.org/html/2507.20534#S3.F8) 的机制独立绘制。检查真实工具和合成工具如何产生任务及筛选后的轨迹。

## 正文图源与工程校验

- [DeepSeek-R1 训练阶段原图](images/deepseek-r1-training-figure-2.png)为 Guo 等，Nature 645（2025），Figure 2，保持出版方原图。读图时从 Dev1、Dev2 追到 Dev3。授权为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，来源为 [出版方图版](https://www.nature.com/articles/s41586-025-09422-z/figures/2)。
- [Kimi K2 §3.1.1 与 Figure 8](https://arxiv.org/html/2507.20534)提供任务生成、工具定义、真实执行与轨迹筛选的工程实例。[ProCUA-SFT](https://arxiv.org/abs/2606.17321)可对照多应用桌面环境、前置条件验证与步级监督构造。
- [交互梯度曲线](images/sft-lab.html?mode=gradient)取同一目标 logit 的 $1-p$ 与 $p(1-p)$，辅以固定权重曲线。[训练负载实验](images/sft-lab.html)先保留已确认的 50B/40B 教学基线，再调用 V1.2 配置和共享估算器分解算子开销。Top-8 与 Top-32 是控制变量实验。
- 在本节目录运行 `python3 images/build-sft-lab.py` 重新生成交互数据并复算三种场景。在相同目录运行 `python3 images/verify-sft-loss.py` 检查 causal shift、有效位置及 DFT 的 stop-gradient 有限差分。两个脚本使用 Python 标准库。
