<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 参数高效微调

## 内容与阅读顺序

给同一个 50B 模型加一项设备诊断能力，显存只够保存一部分训练状态。把低秩分支从查询和值投影扩到主干线性层，可训练参数会变为原来的约 7.5 倍。每个 Token 的训练计算也会增加这么多吗？先找出梯度必须经过哪些矩阵，再决定把有限的参数放在哪里。

- 参数更新与适配位置
- LoRA 的计算图与目标矩阵
- QLoRA 与训练显存
- MoE 的专家适配
- 多模态与生成模型的模块适配
- 微调验证与 Adapter 交付

## REFERENCE 资料与阅读定位

- **原始论文** [Edward J. Hu 等，LoRA: Low-Rank Adaptation of Large Language Models（ICLR 2022，arXiv:2106.09685）](<https://arxiv.org/abs/2106.09685>) — 读低秩重参数化的前向表达、初始化和合并权重的部署条件，核算矩阵增量与可训练参数。

- **原始论文** [Tim Dettmers 等，QLoRA: Efficient Finetuning of Quantized LLMs（NeurIPS 2023，arXiv:2305.14314）](<https://arxiv.org/pdf/2305.14314#page=5>) — 读 NF4、双重量化与分页优化器，区分基座驻留精度、去量化计算精度和可训练 LoRA 参数的梯度。

- **原始论文** [Qingru Zhang 等，AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning（ICLR 2023，arXiv:2303.10512）](<https://arxiv.org/abs/2303.10512>) — 比较不同层的秩预算如何随训练调整。

- **原始论文** [Damjan Kalajdzievski，A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA（arXiv:2312.03732）](<https://arxiv.org/abs/2312.03732>) — 对照两种秩缩放规则下的更新幅度。

- **原始论文** [Fanxu Meng 等，PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models（arXiv:2404.02948）](<https://arxiv.org/abs/2404.02948>) — 核对主奇异分量初始化与残差权重的关系。

- **原始论文** [Shaowen Wang 等，LoRA-GA: Low-Rank Adaptation with Gradient Approximation（arXiv:2407.05000）](<https://arxiv.org/abs/2407.05000>) — 比较初始低秩更新与全量梯度的方向。

- **原始论文** [Shih-Yang Liu 等，DoRA: Weight-Decomposed Low-Rank Adaptation（ICML 2024，arXiv:2402.09353）](<https://arxiv.org/abs/2402.09353>) — 拆分权重幅值和方向的更新。

- **官方文档** [Hugging Face，LoRA](<https://huggingface.co/docs/peft/main/en/package_reference/lora>) — 检查目标模块匹配和可训练词元配置。

- **原始论文** [Andrea Manzoni，MoE-Sieve: Routing-Guided LoRA for Efficient MoE Fine-Tuning（arXiv:2603.24044）](<https://arxiv.org/abs/2603.24044>) — 对照路由频率与专家适配范围。

- **原始论文** [Haotian Liu 等，Visual Instruction Tuning（NeurIPS 2023，arXiv:2304.08485）](<https://arxiv.org/abs/2304.08485>) — 区分视觉连接器预训练与指令微调。

- **原始论文** [William Peebles、Saining Xie，Scalable Diffusion Models with Transformers（ICCV 2023，arXiv:2212.09748）](<https://arxiv.org/abs/2212.09748>) — 检查去噪主干的条件注入位置。

- **原始论文** [Patrick Esser 等，Scaling Rectified Flow Transformers for High-Resolution Image Synthesis（ICML 2024，arXiv:2403.03206）](<https://arxiv.org/abs/2403.03206>) — 对照多模态注意力与整流流训练目标。

- **开源源码** [Hugging Face，peft/src/peft/tuners/lora/model.py at v0.15.2（v0.15.2）](<https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/lora/model.py#L801-L827>) — `LoraModel.merge_and_unload`。静态核对 adapter 权重合并、safe_merge 检查及恢复基础层接口，衔接训练的增量参数与推理部署。

- **原始论文** [Lequn Chen 等，Punica: Multi-Tenant LoRA Serving（MLSys 2024，arXiv:2310.18547）](<https://arxiv.org/abs/2310.18547>) — 查看混合请求批次如何执行不同低秩分支。

- **原始论文** [Ying Sheng 等，S-LoRA: Serving Thousands of Concurrent LoRA Adapters（MLSys 2024，arXiv:2311.03285）](<https://arxiv.org/abs/2311.03285>) — 核对适配器分页与并发调度。

- **原始论文** [Kristjan Greenewald 等，Activated LoRA: Fine-tuned LLMs for Intrinsics（arXiv:2504.12397）](<https://arxiv.org/abs/2504.12397>) — 定位激活词元前后可复用的 KV 缓存。

### 延伸阅读

- **原始论文** [Armen Aghajanyan 等，Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning（ACL-IJCNLP 2021，arXiv:2012.13255）](<https://arxiv.org/abs/2012.13255>) — 比较随机子空间维数与单层矩阵秩。

- **原始论文** [Elad Ben-Zaken 等，BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models（ACL 2022，arXiv:2106.10199）](<https://arxiv.org/abs/2106.10199>) — 列出只更新偏置时实际可训练的参数。

- **原始论文** [Neil Houlsby 等，Parameter-Efficient Transfer Learning for NLP（ICML 2019，arXiv:1902.00751）](<https://arxiv.org/abs/1902.00751>) — 检查瓶颈层位置、残差路径和参数量。

- **原始论文** [Brian Lester 等，The Power of Scale for Parameter-Efficient Prompt Tuning（EMNLP 2021，arXiv:2104.08691）](<https://arxiv.org/abs/2104.08691>) — 比较连续提示长度与基座规模的影响。

- **原始论文** [Xiang Lisa Li、Percy Liang，Prefix-Tuning: Optimizing Continuous Prompts for Generation（ACL-IJCNLP 2021，arXiv:2101.00190）](<https://arxiv.org/abs/2101.00190>) — 追踪各层前缀如何进入注意力的键和值。

- **原始论文** [Haokun Liu 等，Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning（NeurIPS 2022，arXiv:2205.05638）](<https://arxiv.org/abs/2205.05638>) — 核对 IA³ 向量缩放的激活维度。

- **原始论文** [Soufiane Hayou 等，LoRA+: Efficient Low Rank Adaptation of Large Models（ICML 2024，arXiv:2402.12354）](<https://arxiv.org/abs/2402.12354>) — 比较两个低秩因子采用不同学习率的效果。

- **原始论文** [Fabian Paischer 等，Parameter Efficient Fine-tuning via Explained Variance Adaptation（arXiv:2410.07170）](<https://arxiv.org/abs/2410.07170>) — 检查输入激活如何决定初始化方向。

- **原始论文** [Dawid J. Kopiczko 等，VeRA: Vector-based Random Matrix Adaptation（ICLR 2024，arXiv:2310.11454）](<https://arxiv.org/abs/2310.11454>) — 区分共享随机矩阵和可训练缩放向量。

- **原始论文** [Zeju Qiu 等，Controlling Text-to-Image Diffusion by Orthogonal Finetuning（NeurIPS 2023，arXiv:2306.07280）](<https://arxiv.org/abs/2306.07280>) — 检查正交变换保留的几何关系。

- **原始论文** [Weiyang Liu 等，Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization（ICLR 2024，arXiv:2311.06243）](<https://arxiv.org/abs/2311.06243>) — 追踪蝶形分解如何降低正交变换的参数量。

- **原始论文** [Vladislav Lialin 等，ReLoRA: High-Rank Training Through Low-Rank Updates（ICLR 2024，arXiv:2307.05695）](<https://arxiv.org/abs/2307.05695>) — 检查周期性合并与低秩因子重置。

- **技术报告** [John Schulman 等，LoRA Without Regret（2025，DOI 10.64434/tml.20250929）](<https://thinkingmachines.ai/blog/lora/>) — 比较相同任务下秩、批量大小与学习率的影响。

- **原始论文** [Yixiao Li 等，LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models（ICLR 2024，arXiv:2310.08659）](<https://arxiv.org/abs/2310.08659>) — 核对量化误差与低秩初始化的联合优化。

- **原始论文** [Longteng Zhang 等，LoRA-FA: Efficient and Effective Low Rank Representation Fine-tuning（arXiv:2308.03303）](<https://arxiv.org/abs/2308.03303>) — 分析冻结下投影后反向传播需要保存的激活。

- **原始论文** [Tim Dettmers 等，8-bit Optimizers via Block-wise Quantization（ICLR 2022，arXiv:2110.02861）](<https://arxiv.org/abs/2110.02861>) — 区分优化器状态量化与模型权重量化。

- **原始论文** [Jiawei Zhao 等，GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection（ICML 2024，arXiv:2403.03507）](<https://arxiv.org/abs/2403.03507>) — 追踪梯度投影及低维优化器状态。

- **原始论文** [Rui Pan 等，LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning（arXiv:2403.17919）](<https://arxiv.org/abs/2403.17919>) — 检查随机选择训练层时的显存开销。

- **官方文档** [NVIDIA，Batch-invariant MXFP8, MXFP4 and NVFP4 quantization](<https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize>) — 核对低精度分块缩放与批次无关性的条件。

- **开源源码** [Hugging Face Diffusers，train_dreambooth_lora_flux2.py（main）](<https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux2.py>) — 检查 FLUX.2 训练脚本中的 FP8 选项与 LoRA 目标模块。

- **原始论文** [Zhentao Tan 等，From Experts to Sub-experts: Fine-grained Parameter-Efficient Fine-Tuning for MoE LLMs（arXiv:2609.25655）](<https://arxiv.org/abs/2609.25655>) — 检查专家内部子结构的选择依据。

- **原始论文** [Minglei Li 等，An Empirical Study of Parameter-Efficient Fine-Tuning for Mixture-of-Experts LLMs（arXiv:2610.26370）](<https://arxiv.org/abs/2610.26370>) — 比较专家层与共享模块的微调实验。

- **原始论文** [Junnan Li 等，BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models（ICML 2023，arXiv:2301.12597）](<https://arxiv.org/abs/2301.12597>) — 检查冻结两端模型时查询模块的训练目标。

- **原始论文** [Moo Jin Kim 等，OpenVLA: An Open-Source Vision-Language-Action Model（arXiv:2406.09246）](<https://arxiv.org/abs/2406.09246>) — 追踪视觉语言输入到动作输出的编码。

- **原始论文** [Kevin Black 等，$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control（arXiv:2410.24164）](<https://arxiv.org/abs/2410.24164>) — 检查动作专家和流匹配损失的连接。

- **原始论文** [Shuai Bai 等，Qwen2.5-VL Technical Report（arXiv:2502.13923）](<https://arxiv.org/abs/2502.13923>) — 核对视觉序列长度与分辨率的关系。

- **原始论文** [Robin Rombach 等，High-Resolution Image Synthesis with Latent Diffusion Models（CVPR 2022，arXiv:2112.10752）](<https://arxiv.org/abs/2112.10752>) — 区分潜空间编码器与去噪网络。

- **原始论文** [Yaron Lipman 等，Flow Matching for Generative Modeling（ICLR 2023，arXiv:2210.02747）](<https://arxiv.org/abs/2210.02747>) — 从条件概率路径推导速度场回归目标。

- **原始论文** [Shen Nie 等，Large Language Diffusion Models（arXiv:2502.09992）](<https://arxiv.org/abs/2502.09992>) — 比较掩码恢复与自回归预测的监督位置。

- **原始论文** [Nataniel Ruiz 等，DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation（CVPR 2023，arXiv:2208.12242）](<https://arxiv.org/abs/2208.12242>) — 检查主体标识与先验保持损失。

- **原始论文** [Rinon Gal 等，An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion（arXiv:2208.01618）](<https://arxiv.org/abs/2208.01618>) — 确定新增词向量的更新范围。

- **原始论文** [Lvmin Zhang 等，Adding Conditional Control to Text-to-Image Diffusion Models（ICCV 2023，arXiv:2302.05543）](<https://arxiv.org/abs/2302.05543>) — 区分冻结主干与可训练条件分支。

- **原始论文** [Hu Ye 等，IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models（arXiv:2308.06721）](<https://arxiv.org/abs/2308.06721>) — 检查图像提示与文本提示的注意力路径。

- **原始论文** [Kevin Black 等，Training Diffusion Models with Reinforcement Learning（ICLR 2024，arXiv:2305.13301）](<https://arxiv.org/abs/2305.13301>) — 将逐步去噪过程映射到策略轨迹。

- **原始论文** [Jie Liu 等，Flow-GRPO: Training Flow Matching Models via Online RL（arXiv:2505.05470）](<https://arxiv.org/abs/2505.05470>) — 核对流采样随机化与组内奖励比较。

- **原始论文** [Kaiwen Zheng 等，DiffusionNFT: Online Diffusion Reinforcement with Forward Process（arXiv:2509.16117）](<https://arxiv.org/abs/2509.16117>) — 检查非似然目标如何使用在线反馈。

- **原始论文** [Bram Wallace 等，Diffusion Model Alignment Using Direct Preference Optimization（CVPR 2024，arXiv:2311.12908）](<https://arxiv.org/abs/2311.12908>) — 对照偏好图像对的去噪误差。

- **原始论文** [Dan Biderman 等，LoRA Learns Less and Forgets Less（arXiv:2405.09673）](<https://arxiv.org/abs/2405.09673>) — 比较新任务拟合与旧能力保持的评测条件。

- **原始论文** [Chengsong Huang 等，LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition（arXiv:2307.13269）](<https://arxiv.org/abs/2307.13269>) — 检查多个适配器的组合权重如何确定。

- **原始论文** [Xun Wu 等，Mixture of LoRA Experts（ICLR 2024，arXiv:2404.13628）](<https://arxiv.org/abs/2404.13628>) — 追踪输入到适配器的路由。

- **原始论文** [Prateek Yadav 等，TIES-Merging: Resolving Interference When Merging Models（NeurIPS 2023，arXiv:2306.01708）](<https://arxiv.org/abs/2306.01708>) — 检查参数裁剪、符号选举与冲突处理。

- **原始论文** [Le Yu 等，Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch（arXiv:2311.03099）](<https://arxiv.org/abs/2311.03099>) — 核对稀疏丢弃后的增量重缩放。

- **官方文档** [Hugging Face Transformers，Parameter-efficient fine-tuning](<https://huggingface.co/docs/transformers/en/peft>) — 检查 Transformers 加载、切换和保存适配器的接口。

- **技术资料** [Hugging Face，Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA](<https://huggingface.co/blog/4bit-transformers-bitsandbytes>) — 核对四位加载、计算精度和可训练参数的设置。

- **原始论文** [Zhao 等，When Is Rank-1 Enough? Geometry-Guided Initialization for Parameter-Efficient Fine-Tuning](<https://proceedings.mlr.press/v306/zhao26o.html>) — 分析秩为 1 时初始化方向对适配效果的影响。

- **原始论文** [Liu 等，CoRe-MoE: Compact Reusable MoE for Continual Multimodal Instruction Tuning（Findings of EMNLP 2026）](<https://aclanthology.org/2026.findings-emnlp.790/>) — 检查多模态任务间的专家复用和路由。

- **官方文档** [Hugging Face Diffusers，Training Overview](<https://huggingface.co/docs/diffusers/en/training/overview>) — 比较不同生成任务所需的训练脚本与数据格式。

- **技术资料** [Thinking Machines Lab，LoRA Primer](<https://tinker-docs.thinkingmachines.ai/tinker/lora-primer/>) — 核对低秩训练中的学习率与秩配置。

- **官方文档** [vLLM，LoRA Adapters](<https://docs.vllm.ai/en/latest/features/lora/>) — 查看推理请求如何指定适配器。

## 配图来源

- [QLoRA 论文图 1](images/qlora-paper-fig1.png)，Tim Dettmers、Artidoro Pagnoni、Ari Holtzman、Luke Zettlemoyer，arXiv:2305.14314v1。[原论文位置](https://arxiv.org/html/2305.14314v1#S1.F1)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。完整原图，未裁剪或改色。

- [LoRA Without Regret 图 4](images/lora-without-regret-fig4.svg)，John Schulman 等，[原文与参数表](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied)。完整 SVG，Tulu3 上的测试 NLL，等预算对照限左图。
- 依据 [历史参考稿](https://github.com/ZOMI-CHEN/LLMSys/blob/af087da8118cb1d40cb230b14d765bc01ead16c0/01-Foundations/02-PostTraining/03-PEFT/reference.md) 重绘更新方式、反向路径、量化分支、专家选择、视觉与生成路径。目标矩阵按本书 50B 规格绘制。
- [合成任务实测](images/peft-tiny.svg) 由 [PyTorch 脚本](images/peft-tiny.py) 生成。用 Python 3.9、torch 2.6.0 执行 `python3 images/peft-tiny.py`，CUDA 环境加 `--cuda` 可另测峰值分配字节。脚本会覆盖同名曲线，换设备复测时保留原始输出。
