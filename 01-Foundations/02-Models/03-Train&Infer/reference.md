<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 大模型生成范式 (DONE)

**核心命题**

语言模型的本质是对序列概率分布进行建模。通过设计不同的概率分解方式、学习目标、条件信息与生成依赖关系，在模型表达能力、学习效率和生成效率之间取得平衡。

**开篇导入**

从同一个 Token 序列出发，区分模型学习的概率分布、训练阶段的监督目标以及推理阶段的生成过程。

建立概率建模、学习目标、生成机制三个技术维度，解释为什么预测多个 Token、并行计算多个 Token 和一次提交多个 Token 是不同的概念。

## 1. 概率建模与学习目标

- 序列联合概率的归一化、条件概率的链式分解与共享参数。区分目标偏移与可建模的历史跨度。
- 最大似然估计、负对数似然与交叉熵。
- 隐状态、LM Head 与词表概率分布。
- 自监督学习与预测目标的构造。
- Attention Mask、Loss Mask 与有效监督位置。
- Teacher Forcing 与训练阶段的并行计算。
- 训练与推理的条件差异及 Exposure Bias。
- Perplexity 与语言建模质量的评价边界。

## 2. 自回归预测

- Next-Token Prediction：单步条件概率预测。
- Multi-Token Prediction：多偏移未来信息监督。
- Parallel MTP：共享主干与独立偏移预测。
- Sequential MTP：条件链式预测与辅助模块。
- MTP 模块的参数共享与辅助损失。
- 预测跨度、条件依赖与未来表示学习。
- MTP Training Curriculum 与训练目标设计。
- Future Summary Prediction、Token Order Prediction 与 Latent Lookahead。区分未来监督的形式与提交前的隐空间计算。
- 从离散 Token 预测到未来语义及隐状态预测。

## 3. 去噪与条件预测

- 从完整前缀预测到部分可见信息恢复。
- Masked Language Modeling 与双向条件建模。
- Span Corruption：连续缺失片段恢复。
- Prefix Language Modeling 与条件生成。
- Fill-in-the-Middle：前后文条件下的自回归预测。
- UL2 与混合去噪学习目标。
- Mask-Predict 与迭代信息恢复。
- 输入破坏方式、预测粒度与条件信息的统一表达。
- 与掩码扩散和离散扩散模型与生成架构 (DONE)的衔接。

## 4. 序列生成范式

- Autoregressive Generation：逐 Token 条件生成。
- Non-Autoregressive Generation：多位置并行生成。
- Semi-Autoregressive Generation：块间顺序依赖与块内生成。
- Iterative Refinement：多轮预测与序列修正。
- Block Diffusion：自回归与迭代去噪的结合。
- Next Sequence Prediction：可变长度生成单位。
- 从概率分布到输出序列：Greedy、Sampling 与基本截断策略。
- Speculative Decoding：预测、验证与连续前缀提交。
- 生成粒度、顺序依赖、并行度与计算轮次的权衡。

## 5. LLMSys 模型仿真

- 基于 LLMSys-50B Dense 与 LLMSys-500B-A40 的统一分析口径。
- NTP、MTP 与掩码预测的有效监督位置分析。
- 词表规模、预测模块及参数共享方式的参数量分析。
- 不同预测目标的额外训练 FLOPs 与逻辑激活容量。
- 单 Token、多 Token、块级和迭代生成的计算轮次分析。
- 草稿长度、接受率与验证成本的敏感性分析。
- 三组仿真分别比较监督密度、词表与预测头开销、生成依赖与理论盈亏平衡。Batch 只用于说明验证形状。
- 学习效率、模型质量与生成效率之间的综合权衡。

**章节边界**

本节聚焦语言建模、预训练学习目标与生成依赖关系。

扩散过程、去噪目标、噪声调度与采样器归入 2.8 节。

强化学习、偏好优化与后训练目标归入第 3 章。

Attention 架构和递推状态分别归入 2.4、2.5 节。

推测解码的接受算法、草稿模型、树验证、状态回滚和调度实现归入 14.8 节。

非自回归模型的运行时执行与系统优化归入 14.12 节。

参考模型的实际配置以 model-spec.md 为准，额外预测模块、接受概率与执行成本均作为教学仿真变量，不将理论估算表述为实际测量结果。

## 参考资料与阅读重点

按作者修订后的五节归档。论文中的训练结果保留原实验条件。LLMSys 仿真参数按书内规格及明确标注的教学假设取值。

### 对应 1　训练、推理与学习目标

- **大学教材**　Jurafsky、Martin 的《Speech and Language Processing》第三版草稿（2026-08-19）。第 3 章 §3.1、§3.3 与式 (3.14)–(3.15) 支撑链式分解及按 Token 归一化的 perplexity。第 7 章 §7.6–7.7、图 7.22 支撑从隐状态到词表、训练标签偏移、teacher forcing 以及从分布选取下一 Token。对比 PPL 时统一语料、分词和计分位置，辅助损失与 MLM 的掩码位置损失须另列口径。[第 3 章 N-gram Language Models](<https://web.stanford.edu/~jurafsky/slp3/3.pdf>)、[第 7 章 Transformers and Pretraining](<https://web.stanford.edu/~jurafsky/slp3/7.pdf>)。
- **开源源码**　Hugging Face Transformers v4.57.1。沿 `LlamaModel.forward` 的因果掩码、`LlamaForCausalLM.forward` 的隐状态切片和 `lm_head`，读到 `ForCausalLMLoss` 对标签右补 `ignore_index`、取 `labels[..., 1:]` 对齐 logits，再由 `fixed_cross_entropy` 聚合。对应示例要同时画出 Attention 可见性与损失有效位。屏蔽损失的位置仍可能经过主干和词表投影。源码仅作静态核对。[modeling_llama.py](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/llama/modeling_llama.py>)、[loss_utils.py](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/loss/loss_utils.py>)。
- **官方文档**　PyTorch 2.15 的 `CrossEntropyLoss`。读类别索引形式的公式及 `ignore_index`、`reduction` 定义。对硬标签、无类别权重及无 label smoothing 的情况，将交叉熵写成正确标签的负对数概率，并按有效标签数归一化。源码采用累加和外部计数时，以实际传入的计数为准。[CrossEntropyLoss](<https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html>)。
- **原始论文**　He 等（EMNLP 2021），§1、§3、§5–6。用真实前缀与模型前缀的比较解释 Exposure Bias，再看前缀扰动实验和 self-recovery。其发现限于论文的任务、模型及度量，用于说明误差累积程度是实证问题。[Exposure Bias versus Self-Recovery](<https://aclanthology.org/2021.emnlp-main.415.pdf>)。

### 对应 2　自回归预测与未来信息监督

- **原始论文**　Gloeckle 等（ICML 2024），§2 与图 1–2。并行头从同一前缀隐状态预测各自偏移，论文实现由各偏移独立的 Transformer 层和共享词表反投影组成。用图 2 追踪逐头计算前向、反向和释放 logits 的顺序。实验部分重点读预测跨度、模型规模与代码任务结果的关系，记录训练预算和 pass@k 口径。推理时可只用主头，也可让额外头起草。[Better & Faster Large Language Models via Multi-token Prediction](<https://arxiv.org/html/2404.19737v1>)、[ICML 正式记录](<https://proceedings.mlr.press/v235/gloeckle24a.html>)。
- **官方技术报告**　DeepSeek-V3，§2.2 图 3、式 (21)–(25)，以及 §3.2.3、§4.5.1。跟踪第 $k$ 层 MTP 如何拼接前一级状态与真实 $t_{i+k}$ 的 Embedding，经投影和独立 Transformer block 预测 $t_{i+k+1}$。主干与辅助模块共享 Embedding、LM Head，各模块另有参数。式 (24) 按报告的输入长度 $T$ 归一化，式 (25) 再按预测深度平均并乘 $\lambda$。书内若按实际有效标签数归一化，单独写清分母。§3.2.3 用于区分逻辑参数共享和部署时同一流水线 rank 上的物理共享，§4.5.1 用于理解报告中的 MTP 消融条件。[DeepSeek-V3 Technical Report v2](<https://arxiv.org/html/2412.19437v2#S2.SS2>)。
- **原始论文**　Aynetdinov、Akbik（ACL 2025），§2.2、§3。正向 curriculum 从 NTP 逐步增加活跃预测头，反向从最大头数递减。比较主头 PPL、生成质量和自推测收益时分别说明指标，其结论适用于报告的小模型与训练设置。[Pre-Training Curriculum for Multi-Token Prediction in Language Models](<https://aclanthology.org/2025.acl-long.1243.pdf>)。
- **原始论文**　Mahajan 等，§2.2 式 (9)–(13)、§4 与图 1。区分词袋式未来目标的加权二元交叉熵，与右到左 RevLM 生成隐状态目标后的平方误差。真实未来用于构造训练目标，辅助头从已知前缀预测。读表 3 时核对 8B 对照、窗口和任务，作为未来信息压缩的实验例证。[Beyond Multi-Token Prediction: Pretraining LLMs with Future Summaries](<https://arxiv.org/html/2510.14751>)。
- **研究论文**　Noci 等，§3、Algorithm 1。核对隐状态递归回填、不同锚点并行，以及离散未来 Token 如何监督前瞻分支。实验中的规划任务与 SFT 条件单独注明。[Thinking into the Future: Latent Lookahead Training for Transformers](<https://arxiv.org/html/2603.20219v1>)。
- **原始论文**　Zuhri 等（ICML 2026）。阅读近远排序目标及 NTP、并行 MTP、链式 MTP 的实验对照，用于说明辅助信号的性质及任务差异。[Predicting the Order of Upcoming Tokens Improves Language Modeling](<https://proceedings.mlr.press/v306/zuhri26a.html>)。
- **近期预印本，补充阅读**　《Multi-Token Prediction Done Right》§4–5。核对共享线性输出头条件下，词表硬标签梯度分解和对齐 NTP 分布的自蒸馏分量。用于区分辅助监督、目标分布对齐这两个目标设计变量。[Multi-Token Prediction Done Right](<https://arxiv.org/html/2610.38331>)。

### 对应 3　去噪与条件预测

- **原始论文**　Devlin 等（NAACL 2019），§3.1 Task #1、附录 A.1。核对原版 BERT 在 WordPiece 上选择约 15% 的监督位置，再对这些位置执行 80/10/10 的掩码替换、随机替换或保留原样。监督位置由采样决定，实际出现 `[MASK]` 的位置只是其中一部分。图 3 可对照 BERT 与因果 GPT 的上下文方向。[BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](<https://aclanthology.org/N19-1423.pdf>)。
- **原始论文**　Raffel 等（JMLR 2020），§2.3、§3.2.1–3.2.2、图 2–4。图 2 用于追踪连续缺失片段如何压缩成 sentinel，以及 Decoder 如何按顺序生成被移除的片段；图 3–4 对照全可见、因果和 Prefix LM 的可见性。用同一序列重算标签时，T5 Decoder 目标包含 sentinel，Prefix LM 则以可见前缀为条件预测后缀。[Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](<https://arxiv.org/html/1910.10683>)。
- **原始论文**　Bavarian 等，§3、§3.1 和附录 D。用 PSM、SPM 对照前后文与中段的序列重排及控制标记。模型仍可用因果 Attention 自回归生成中段，关键在于把右侧上下文安排到生成段之前。[Efficient Training of Language Models to Fill in the Middle](<https://arxiv.org/html/2207.14255>)。
- **原始论文**　Tay 等，§3.1.1–3.1.3、图 3。按 R/S/X denoiser 的平均 span、破坏率与连续后缀条件化对照混合目标，区分抽样哪种目标和怎样构造输入。可用图 3 展示同一框架下上下文与预测目标的变化。[UL2: Unifying Language Learning Paradigms](<https://arxiv.org/html/2205.05131>)。
- **原始论文**　Ghazvininejad 等（EMNLP-IJCNLP 2019），§2、§3.1–3.3、图 1。训练时按源句和部分可见目标序列预测缺失位置。生成时先估计候选目标长度、全掩码初始化，再按分数重掩码并重预测，原文采用线性递减的重掩码数量。图 1 的翻译例子可直接说明哪些位置被后续轮次修改。[Mask-Predict: Parallel Decoding of Conditional Masked Language Models](<https://aclanthology.org/D19-1633.pdf>)。
- **原始论文，衔接 2.8**　Sahoo 等，图 1 和方法部分的掩码交叉熵形式。用于说明噪声时刻上的加权掩码目标以及生成所需的反向过程，扩散目标和采样细节由 2.8 节展开。[Simple and Effective Masked Diffusion Language Models](<https://arxiv.org/html/2406.07524>)。

### 对应 4　序列生成范式

- **原始论文**　Gu 等（ICLR 2018），§3、图 2。给定源句与 fertility 后，各目标位置可并行取候选，目标长度由 fertility 求和。对照 §3.4 的不同搜索方式时，区分一次并行评分和多候选重打分。[Non-Autoregressive Neural Machine Translation](<https://arxiv.org/html/1711.02281>)。
- **原始论文**　Wang 等（EMNLP 2018），§4.1、图 1。沿 group-level chain rule 解释组间顺序依赖、组内并行。图 1 可用来对照 AR、半 AR、一次性非 AR 的依赖路径，再用上面的 Mask-Predict 图 1 展示多轮修正。[Semi-Autoregressive Neural Machine Translation](<https://aclanthology.org/D18-1044.pdf>)。
- **原始论文**　Arriola 等，§3.1–3.2、式 (4)、图 1。核对整序列概率按块分解，块内分布由多步离散去噪建模，已完成的块成为后续块的条件。与固定块内一次并行评分分开计轮次。[Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](<https://arxiv.org/html/2503.09573>)。
- **预印本**　Liu 等（arXiv v1，2025-09-28），图 1(a)–(c)、§3.2、§3.4 式 (7)。Next Sequence Prediction 用固定宽度的候选块与动态连续提交长度组合，长度由置信度规则决定。候选块容量、每轮实际提交的长度及推测解码中的接受长度分别定义。[Sequential Diffusion Language Models](<https://arxiv.org/html/2509.24007v1>)。
- **官方文档**　Hugging Face Transformers v4.57.1，`GenerationConfig` 和 `GenerationMixin.generate`。核对 `num_beams=1` 时的 greedy 与 multinomial sampling，以及 temperature、top-k、top-p 作用于候选分布的接口。可结合大学教材第 7 章 §7.6 给同一组 logits 演示截断和采样。[Generation](<https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation>)。
- **原始论文**　Leviathan 等（ICML 2023），§2.3 Algorithm 1、§3.1–3.5、图 2–3。标出草稿、目标并行评分、首个拒绝位置与额外提交，分布保持以正确的验收和校正采样规则为条件。§3 的 i.i.d. 接受率和目标验证并行无额外耗时是原吞吐模型的简化条件，可作为仿真的特例。详细验收算法归 14.8 节。[Fast Inference from Transformers via Speculative Decoding](<https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf>)。

### 对应 5　LLMSys 模型仿真

- **书内规范**　用 §2–5 的冻结规格、矩阵乘法口径和预训练、Decode 默认负载。两模型隐宽均为 6144，词表分别为 248,320 和 131,072，主标准配置独立设置输入 Embedding 与 LM Head，并将 MTP 作为扩展。用实际评分行数 $N_{\mathrm{score}}$ 计词表投影前向 $2N_{\mathrm{score}}dV$ FLOPs；若完整物化 logits，按 $N_{\mathrm{score}}V$ 乘元素字节数计逻辑容量。另算偏移模块与权重共享节省的参数；训练矩阵乘约前向三倍的口径限于前向加输入和权重梯度两次矩阵乘，不含优化器和重计算。[LLMSys 参考模型与计算规范 V1.2](<../../../model-spec.md>)。
- **训练侧核对**　给无 padding、无跨文档标签且已包含 BOS/EOS 的长度 $S$ 单文档，偏移 $k$ 有 $\max(S-k,0)$ 个标签对，掩码预测计入实际被选作标签的位置。用共同长度 8192 验算 NTP 和第二偏移分别为 8191、8190 对。对比有明确选位后才投影的实现，与全长投影后按 Loss Mask 忽略标签的实现。两者有效标签数可相同，词表投影 FLOPs 和逻辑激活可能不同。对应 BERT §3.1、Gloeckle 图 2 与上面的 Transformers 源码。
- **原始论文，容量边界**　《Cut Your Losses in Large-Vocabulary Language Models》§4 与图 1。核对分块词表投影与 log-sum-exp 的计算路径，说明完整 logits 的逻辑形状、实际分配峰值和显存流量应分别报告。论文的 kernel 读数依赖其模型及实现条件。[Cut Your Losses in Large-Vocabulary Language Models](<https://arxiv.org/html/2411.09009v2#S4>)。
- **仿真口径**　Leviathan 等 Algorithm 1 与 §3.1：由连续前缀概率推导期望提交数，以固定条件接受率和归一化整轮成本比较理论盈亏平衡。DSpark 的调度和真实部署读数归入 14.8 节。

### 写作配图来源

- **预测头数据流**　候选原图为 Gloeckle 图 1 上半部和 DeepSeek-V3 图 3，对照条件输入与词表头共享，补一张同一序列的逐偏移标签表。图 1 下半部的基准结果仅在讨论原训练条件时使用。
- **掩码与生成依赖**　T5 图 2–3 对应 span corruption 和可见性，UL2 图 3 对应混合目标，Mask-Predict 图 1 对应迭代更新。生成范式对照优先选 Wang 等图 1 及 SDLM 图 1(a)–(c)。公开稿采用原图前核对面板、图号和使用依据，必要时依据原文独立绘制。

- **作者草图重绘**　分别展示同一自回归模型的训练与推理形态、三种预测结构、五种学习目标的条件可见性、四种生成计算形态。链式图标清楚真实中间 Token 与生成草稿条件，迭代图注明也可用于块内。
