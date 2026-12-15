<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.9 知识蒸馏与能力迁移

## 目录大纲

**大纲范围**　知识表示：Logit KD、Feature KD、Sequence KD、White-box / Black-box Distillation、Forward / Reverse KL； 能力迁移：Response Distillation、Reasoning Distillation、Preference Distillation、Agent Trajectory Distillation； 轨迹学习：Exposure Bias、Distribution Shift、MiniLLM、GKD、On-Policy Distillation； 教师机制：Multi-Teacher Distillation、MOPD、Self-Distillation、OPSD、SDFT、SDPO、Privileged Information； 跨架构迁移：Dense、MoE、Hybrid、Cross-Tokenizer Distillation、Multimodal Distillation、Diffusion / Flow Distillation； 系统认知：Teacher Serving、Student Rollout、Logit Storage、Teacher Routing、蒸馏与强化学习的计算及数据成本。

**贯穿模型写作切入点**　沿用 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，比较教师完整 Logits、Top-K Logits、教师生成序列以及学生在线轨迹的计算、存储与传输代价。统一计算教师前向 FLOPs、权重容量、监督 Token 数、Logit Cache 容量与学生训练成本。 在多教师蒸馏中分析不同专业教师的资源需求，在多模态与 Diffusion 蒸馏中补充特征数据和采样 Step 成本。

**章节定位**

从传统模型压缩出发，建立现代基础大模型知识蒸馏与能力迁移的统一认知，重点解释黑盒知识蒸馏、推理能力迁移、学生在线轨迹学习、多教师能力融合及模型自我改进，并覆盖不同基础模型架构与对应的系统成本。

### 知识蒸馏的基本原理与学习信号

对照 Logit、特征与序列监督，并用同一分布例解释两类 KL。

- 模型压缩、能力迁移与自我改进
- 白盒、灰盒与黑盒知识蒸馏
- Logit KD、Feature KD、Sequence KD
- Soft Target、Temperature、Forward KL、Reverse KL
- Token-level 与 Sequence-level Distillation

### 黑盒蒸馏与推理能力迁移

从黑盒输出进入推理过程与能力迁移，区分可获得的教师信息。

- 基于模型输出的知识迁移原理
- Response、Instruction 与 Reasoning Distillation
- Preference 与 Agent Trajectory Distillation
- 教师数据生成、验证与拒绝采样
- DeepSeek-R1-Distill 等公开案例
- 模型能力提取、知识迁移边界与授权问题

### On-Policy Distillation 与分布偏移

沿学生自采样轨迹比较离线分布和策略分布偏移。

- 自回归生成中的 Exposure Bias
- 教师轨迹与学生轨迹的分布差异
- MiniLLM、Reverse KL 与生成式蒸馏
- GKD 与统一蒸馏目标
- Off-Policy、On-Policy 与 Hybrid Distillation
- 在线轨迹学习与强化学习的关系

### 多教师蒸馏与模型自我改进

比较多教师路由、合并和自教师所需的监督与资源。

- Multi-Teacher Distillation
- Multi-Teacher On-Policy Distillation（MOPD）
- Teacher Routing 与专业能力融合
- Offline Self-Distillation
- On-Policy Self-Distillation（OPSD）
- Privileged Information、SDFT 与 SDPO
- 自蒸馏、持续学习与能力退化

### 跨架构与多模态能力迁移

保留跨 Tokenizer、跨模态以及 Diffusion/Flow 的独立表示及采样条件。

- Dense 与 MoE 模型之间的蒸馏
- Transformer 与混合架构的能力迁移
- Cross-Tokenizer Distillation
- 多模态特征、语义与行为蒸馏
- Diffusion 与 Flow Matching 蒸馏
- 生成轨迹压缩与少步生成

### 知识蒸馏的计算、存储与系统代价

分别核算教师服务、学生 Rollout、缓存、传输和训练成本。

- Teacher Serving 与 Student Rollout
- 完整 Logits、稀疏 Logits 与序列数据
- 教师前向计算与学生训练计算
- 多教师资源需求与数据传输
- Offline KD、On-Policy KD 与 RLVR 成本比较
- 训练投入与部署收益

**关联章节**

- 3.2 监督微调与指令学习
- 3.4 奖励建模与偏好优化
- 3.6 大模型 RL 算法
- 3.7 RL 稳定性与探索
- 3.8 Agentic RL 与长轨迹学习
- 5.3 数据合成与蒸馏
- 13.8 知识蒸馏系统

## 章节定位与写作思路

**从输出分布模仿，到生成行为学习，再到推理轨迹、复杂能力迁移与模型自我改进。**

## 这一节真正需要回答的核心问题

我建议不要再按照传统的知识蒸馏算法分类来组织，而是围绕五个问题逐步展开：

- 教师模型的知识究竟以什么形式存在，又能够以什么形式传递？
- 为什么只获得闭源模型的对话结果，也能够实现能力迁移？
- 为什么学生模型自己生成轨迹，再由教师指导，可能比直接学习教师答案更有效？
- 如何将多个专业教师的能力迁移到一个通用模型中，甚至让模型通过自蒸馏实现能力提升？
- 不同架构、不同模态的基础大模型，如何进行知识迁移，以及需要付出怎样的系统成本？

这五个问题比单纯介绍 MiniLLM、GKD 等算法更有价值，也更适合作为能够持续使用到 2028 年的教材内容。

### 大模型知识蒸馏的技术演进

![分布、行为、轨迹、多教师融合与自蒸馏](images/evolution.png)

这是建议采用的教学逻辑，不代表后出现的蒸馏方式一定能够替代前面的方式。

## 重点增加：为什么通过对话就可以实现知识蒸馏？

这是我认为本节最有吸引力的新增内容，甚至可以作为整篇文章的开场。

### 行业热点背后的技术原理

2026 年 2 月 23 日，Anthropic 发布报告，指称 DeepSeek、Moonshot 和 MiniMax 通过大规模 API 交互获取 Claude 的输出，用于模型能力蒸馏。该公司称相关交互超过 1600 万次。2026 年 9 月，Anthropic 又发布了相关后续报告。

[image](https://www.google.com/s2/favicons?domain=https://www.anthropic.com\&sz=32)

Anthropic+2

这里必须区分三个层面：

- **技术事实**：利用教师模型的文本输出训练学生模型，是成熟且公开的技术路线。
- **企业指控**：特定企业是否进行了未经授权的蒸馏，是相关企业报告中的主张。
- **尚未证实的推论**：不能仅凭 API 调用记录，就确定某个公开模型的具体训练配方、蒸馏数据比例，或者全部能力的来源。

教材可以引用行业事件引出技术问题，但不应将企业指控直接当作已经独立证实的模型训练事实。

### 对话为什么能够承载模型知识？

假设我们完全无法获得教师模型的参数、Attention、Hidden State 和 Logits，只能够获得它输出的文本。

传统认知可能认为，这样就无法进行知识蒸馏。

实际上并非如此。

因为对于一个自回归大模型，教师的每一次输出，都是从其条件概率分布中采样或 Decode得到的行为结果。给定输入 \\(x\\)，教师模型输出：

\\[ y\sim p_T(y\mid x) \\]

学生模型虽然看不到这个完整的概率分布，但可以学习教师已经生成的序列：

\\[ \mathcal L\_{\mathrm{SeqKD}} =-\sum\_{t=1}^{L} \log p\_\theta(y_t\mid x,y\_{\<t}) \\]

在教师输出确实来自目标分布的采样、数据充分等条件下：

\\[ \begin{aligned} &\mathbb E\_{y\sim p_T} [-\log p\_\theta(y\mid x)]\\\ &=H(p_T)+D\_{\mathrm{KL}}(p_T\Vert p\_\theta) \end{aligned} \\]

由于教师分布的熵与学生参数无关，因此学习教师生成的文本，本质上也可以近似实现对教师序列分布的拟合。

如果教师使用贪心 Decode、Top-p 或经过额外筛选的输出，学生实际拟合的则是相应的输出数据分布，而不一定是教师原始概率分布。

**这就是黑盒知识蒸馏（Black-box Distillation）的数学基础。**

### 白盒蒸馏与黑盒蒸馏

![白盒概率分布监督和黑盒输出序列监督](images/signals.png)

黑盒蒸馏不要求获得教师模型的内部参数；白盒蒸馏通常能够提供更丰富的学习信号。

### 通过对话能够蒸馏什么能力？

| 能力类型     | 可观察的教师输出       | 能力迁移特点     |
| -------- | -------------- | ---------- |
| 指令遵循     | 指令与回答          | 相对直接       |
| 语言表达     | 写作、翻译、结构化输出    | 相对直接       |
| 数学推理     | 解题过程、答案        | 依赖学生基础与正确性 |
| 代码生成     | 代码、解释、测试结果     | 可结合执行验证    |
| 复杂推理     | 分解、反思、纠错轨迹     | 依赖轨迹质量     |
| Agent 能力 | 工具调用与环境交互轨迹    | 需要环境和多轮学习  |
| 多模态理解    | 图像问答、视频描述、视觉定位 | 依赖学生模态能力   |
| 内部参数与隐状态 | 普通文本 API 不提供   | 无法直接恢复     |

尤其要注意，**教师生成的 CoT 是可观察的推理文本，不等于教师模型真实内部计算过程的完整记录。**

同样，蒸馏得到的是在一定任务分布上的行为与能力近似，并不是完整复制教师模型。

这里还可以保留原稿中的 DeepSeek-R1-Distill 作为公开、可研究的案例，与未经授权的商业模型蒸馏争议区分开来。

## 各小节详细写作安排

建议正文采用六个核心小节，前四节解决大模型蒸馏的通用原理与现代学习范式，第五节扩展到不同基础模型架构，第六节建立大模型系统认知。

### 知识蒸馏的基本原理与学习信号

本节建立统一的数学认知，解释蒸馏究竟在学习什么，而不是展开传统神经网络蒸馏的发展历史。

核心内容：

- 从模型压缩到能力迁移：Compression、Capability Transfer、Self-Improvement。
- Teacher–Student 学习范式。
- White-box、Grey-box、Black-box Distillation。
- Logit KD、Feature KD、Sequence KD。
- Hard Label、Soft Label 与 Temperature。
- Forward KL、Reverse KL、Generalized Jensen-Shannon Divergence。
- Token-level 与 Sequence-level Distillation。

统一教师模型与学生模型的概率表示：

\\[ p_T(y|x),\quad p\_\theta(y|x) \\]

经典 Logit KD：

\\[ \mathcal L\_{\mathrm{KD}} =\tau^2 D\_{\mathrm{KL}} (p_T^\tau\Vert p\_\theta^\tau) \\]

联合学习目标：

\\[ \mathcal L= \alpha\mathcal L\_{\mathrm{SFT}} +(1-\alpha)\mathcal L\_{\mathrm{KD}} \\]

这里需要重点解释 Forward KL 和 Reverse KL 的区别。

[Forward KL 的模式覆盖与 Reverse KL 的模式选择示意](images/modes.html)

**Forward KL**

Mode Covering

学生倾向于覆盖教师分布中的多个模式。

**Reverse KL**

Mode Seeking

学生倾向于集中拟合教师的高概率模式。

教师分布

学生分布

示意图：当学生表达能力受限时，两种 KL 可能呈现不同的拟合倾向，并不代表 Reverse KL 在所有任务中都更好。

**代表性参考资料：**

| 论文                                                                                                      | 写作价值              |
| ------------------------------------------------------------------------------------------------------- | ----------------- |
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531?utm_source=chatgpt.com) | Soft Target 与温度机制 |
| [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947?utm_source=chatgpt.com)        | 从分类蒸馏走向生成序列       |
| [MiniLLM](https://arxiv.org/abs/2306.08543?utm_source=chatgpt.com)                                      | Reverse KL 与生成式蒸馏 |

这里不要再大量展示 MiniLLM 的实验表格，主要保留其数学贡献，为后续 On-Policy Distillation 做铺垫。

### 黑盒蒸馏与推理能力迁移

这是本节新增的重点，也是与当前产业热点结合最紧密的部分。

建议从一个问题开始：

> 如果一个模型只有 API 接口，没有开放任何权重，为什么另一个模型仍然能够学习它的能力？

核心内容：

- Black-box Knowledge Distillation。
- Response Distillation 与 Sequence KD。
- Instruction Distillation。
- Reasoning Distillation / CoT Distillation。
- Preference Distillation。
- Tool-use 与 Agent Trajectory Distillation。
- Synthetic Data、Rejection Sampling 与 Verifier。
- 模型能力提取（Model Extraction）与授权边界。
- 教师错误传播、数据污染和能力迁移上限。

#### 基于教师输出的能力迁移流程

![教师输出回答、推理或工具轨迹，验证后供学生训练](images/pipeline.png)

这里需要明确，黑盒蒸馏并没有创造一种完全不同于 SFT 的优化算子。

**区别主要来自训练数据的知识来源、生成方式以及学习目标，而不是学生模型一定采用了新的训练算法。**

例如：

| 学习方式                    | 监督信号来源    |
| ----------------------- | --------- |
| 普通 SFT                  | 人工标注、已有数据 |
| Response Distillation   | 教师生成的回答   |
| Reasoning Distillation  | 教师生成的推理轨迹 |
| Preference Distillation | 教师提供的偏好判断 |
| Agent Distillation      | 教师的环境交互行为 |

建议采用两个公开案例。

**案例一：Distilling Step-by-Step。** 2023 年的研究展示了如何利用教师生成的自然语言解释，为小模型提供额外监督信号，而不仅仅学习答案。

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

Google Research+1

**案例二：DeepSeek-R1-Distill。** 保留原稿中的公开蒸馏案例，包括约 80 万条经过整理的样本，以及通过 SFT 将推理能力迁移到不同规模的 Dense 模型。原稿已经具备这部分素材。

粘贴的文本 (1)(20261205-153117).txt

这里需要避免把生成的推理文本等同于真实的内部思维过程，也不能把部分基准测试上的超越解释为学生全面超越教师。

### On-Policy Distillation 与分布偏移

为什么现代大模型蒸馏逐渐从传统的离线数据学习，走向 On-Policy Distillation？

原因是自回归生成存在训练与推理分布不一致的问题。

传统离线蒸馏中，学生始终学习教师生成的正确或高质量轨迹。但是在实际推理中，学生模型面对的却是自己已经生成的上下文。

一旦学生生成了与教师不同的 Token，就可能进入训练期间从未学习过的状态。

#### Off-Policy 与 On-Policy Distillation

![教师生成的固定轨迹与学生生成前缀上的教师监督](images/policy.png)

建议围绕以下三个概念展开：Exposure Bias、Distribution Shift、On-Policy Learning。

然后建立统一的蒸馏目标：

\\[ \mathcal L\_{\mathrm{KD}} = \mathbb E\_{x,y\sim\mu} \left[ \sum\_{t=1}^{L} D\left( p_T(\cdot|s_t), p\_\theta(\cdot|s_t) \right) \right] \\]

其中：

- \\(s_t=(x,y\_{\<t})\\)，表示当前生成状态。
- \\(\mu\\) 决定训练轨迹来自教师、学生还是混合分布。
- \\(D\\) 决定使用哪一种分布对齐目标。

传统 Offline Distillation 使用固定数据分布。

On-Policy Distillation 使用当前学生策略生成的数据分布：

\\[ y\sim p\_\theta(\cdot|x) \\]

GKD 则可以通过不同的采样比例与散度目标，统一描述多种蒸馏方式。

这比把每一种蒸馏算法孤立介绍更加合理。

#### 建议重点解释的技术

| 技术                        | 核心贡献              | 写作优先级 |
| ------------------------- | ----------------- | ----- |
| MiniLLM                   | Reverse KL、生成分布优化 | P0    |
| GKD                       | 学生采样与广义蒸馏目标       | P0    |
| On-Policy Distillation    | 在学生访问的状态上获得监督     | P0    |
| Hybrid Distillation       | 离线与在线轨迹混合         | P1    |
| Agentic Distillation      | 多轮环境交互中的蒸馏        | P1    |
| Sparse Logit Distillation | 降低教师输出的数据成本       | P1    |

Google DeepMind 的 GKD 工作已经明确研究了学生自生成轨迹下的知识蒸馏，并将其作为缓解训练与生成分布偏移的方法。

[image](https://www.google.com/s2/favicons?domain=https://deepmind.google\&sz=32)

Google DeepMind+1

主要参考资料：

[On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com)、[Thinking Machines Lab: On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/?utm_source=chatgpt.com)、[NeMo RL: On-Policy Distillation](https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html?utm_source=chatgpt.com)。

### 多教师蒸馏与模型自我改进

这是我认为 2026—2028 年最值得增加的技术部分。

传统蒸馏通常假设存在一个能力更强的教师模型。但现代后训练已经开始突破这一假设。

教师不一定比学生参数更多，也不一定是同一个模型，更不一定需要独立的外部教师。

#### Multi-Teacher On-Policy Distillation（MOPD）

![数学、代码、Agent 和视觉教师经任务路由监督同一学生](images/routing.png)

一个通用基础模型可以从不同的专业教师中获取能力。

多教师能力融合的概念示意。实际教师选择与模态支持取决于具体蒸馏框架。

统一的多教师损失可以表示为：

\\[ \mathcal L\_{\mathrm{multi}} = \mathbb E\_{s\sim d\_\theta} \left[ \sum\_{k=1}^{K} w_k(s)D(p\_{T_k},p\_\theta) \right] \\]

重点介绍 Teacher Routing、Expertise Selection、Teacher Conflict、Capability Fusion 与 Catastrophic Forgetting。

这里特别值得加入两个产业案例：

- **MiMo-V2-Flash**：技术报告将 MOPD 作为扩展后训练计算、融合专业能力的重要方法。

  [image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

  数字对象识别+1

- **Nemotron 3.5 Super**：公开训练文档介绍了将 Agentic、Reasoning、Alignment、Vision 等专业教师能力整合到学生模型中的训练阶段。

  [image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

  Nemotron

这说明现代知识蒸馏不只是将大模型变小，也在成为通用基础模型整合专业能力的方法。

#### On-Policy Self-Distillation（OPSD）

进一步的问题是：能否不依赖另一个更强的模型？

可以让同一个模型分别扮演 Teacher 和 Student，但给予 Teacher 更多的信息。

![共享基础模型的教师通过额外信息监督学生](images/self.png)

例如教师能够访问正确答案、参考解法、示范轨迹或环境反馈，而学生只能访问原始问题。

\\[ p_T=p\_{\bar\theta}(\cdot|s_t,z) \\]

\\[ p_S=p\_\theta(\cdot|s_t) \\]

通过蒸馏让学生在没有额外信息 \\(z\\) 的情况下，逐步学习教师的行为。这里的教师可以是同模型的停止梯度分支或特定检查点，具体取决于算法。

2026 年有几项尤其值得加入的工作：

| 技术                                  | 研究价值                 |
| ----------------------------------- | -------------------- |
| OPSD                                | 使用具有额外信息的自身模型作为教师    |
| SDFT                                | 将示范和上下文知识内化，探索持续学习   |
| SDPO                                | 将丰富的环境反馈转换为更稠密的自蒸馏信号 |
| Privileged Information Distillation | 研究如何迁移额外上下文所带来的能力    |

代表性论文：

- [Self-Distilled Reasoner: On-Policy Self-Distillation](https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com)，ICML 2026。

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

  Proceedings of Machine Learning Research

- [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897?utm_source=chatgpt.com)，ICML 2026。

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

  Proceedings of Machine Learning Research

- [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802?utm_source=chatgpt.com)，ICML 2026。

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

  Proceedings of Machine Learning Research

- [Privileged Information Distillation for Language Models](https://arxiv.org/abs/2602.04942?utm_source=chatgpt.com)。

  [image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

  arXiv

这里还有一个非常重要的认知：**自蒸馏不意味着模型可以凭空创造正确知识。**

额外信息、任务反馈、已有上下文学习能力和轨迹筛选，都可能是自我改进的关键来源。否则，自蒸馏也可能放大错误、降低多样性或者造成能力退化。

### 跨架构与多模态能力迁移

考虑到《大模型系统》覆盖的不只是传统 Dense LLM，因此这一部分必须保留。

但不需要针对每种架构再独立建立一套复杂的算法体系，主要解释不同模型之间能够对齐什么知识。

#### 不同基础模型的知识迁移路径

![MoE、 LLM 、VLM 与 Diffusion 的跨架构迁移路径](images/transfer.png)

| 模型类型                 | 蒸馏重点       | 系统收益        |
| -------------------- | ---------- | ----------- |
| Dense → Dense        | 输出分布与推理轨迹  | 减少模型参数与计算   |
| MoE → Dense          | 专家能力与整体行为  | 减少权重容量及专家通信 |
| Dense → MoE          | 能力初始化与迁移   | 支持新架构训练     |
| MoE → MoE            | 整体行为、专家知识  | 优化专家规模与部署成本 |
| Transformer → Hybrid | 输出分布、特征关系  | 支持混合架构迁移    |
| VLM → VLM            | 视觉特征、跨模态语义 | 降低视觉编码和生成开销 |
| Diffusion / Flow     | 去噪轨迹、生成分布  | 减少采样 Step 与推理延迟 |

其中有两个需要特别补充的知识点。

#### Cross-Tokenizer Distillation

我认为这是你当前大纲里一个比较重要的遗漏。

不同模型不仅参数和网络架构不同，Tokenizer、Vocabulary Size 也可能不同。如果教师词表为 128K，学生词表为 150K，就不能直接对两个 Logit 向量计算普通 KL 散度。

需要考虑：

- Token Alignment。
- Vocabulary Mapping。
- 字符或文本序列空间对齐。
- Universal Logit Distillation。
- Approximate Likelihood Matching。

NeurIPS 2025 的 Universal Cross-Tokenizer Distillation 和 NVIDIA NeMo RL 的跨 Tokenizer 蒸馏支持，都说明这一问题具有实际工程价值。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+1

参考：[Universal Logit Distillation Loss](https://arxiv.org/abs/2402.12030?utm_source=chatgpt.com)。

#### Diffusion 与 Flow Matching 蒸馏

![将多步教师的生成轨迹或分布迁移到少步学生](images/steps.png)

Diffusion 蒸馏与 LLM 蒸馏的共同点是教师指导学生学习，但其优化对象不同。

建议覆盖 Progressive Distillation、Consistency Distillation、Distribution Matching Distillation（DMD）以及 Flow Matching 的少步轨迹蒸馏。

重点是解释：**除了压缩模型参数，还可以通过蒸馏压缩生成过程本身。**

参考资料：

| 论文                                                                                            | 主要内容         |
| --------------------------------------------------------------------------------------------- | ------------ |
| [Progressive Distillation](https://arxiv.org/abs/2202.00512?utm_source=chatgpt.com)           | 逐步减少采样 Step      |
| [Consistency Models](https://arxiv.org/abs/2303.01469?utm_source=chatgpt.com)                 | 学习跨时间状态的一致映射 |
| [Distribution Matching Distillation](https://arxiv.org/abs/2311.18828?utm_source=chatgpt.com) | 对齐教师与学生生成分布  |
| [DMD2](https://arxiv.org/abs/2405.14867?utm_source=chatgpt.com)                               | 改进分布匹配蒸馏方法   |

这部分只需要介绍蒸馏原理，不要展开完整的 Diffusion 推理加速系统，后者放到对应的推理引擎章节。

### 知识蒸馏的计算、存储与系统代价

这是体现《大模型系统》与其他大模型算法教材区别的部分。

建议不要泛泛而谈蒸馏降低了模型成本，而是明确区分：

**训练时为能力迁移付出的成本，以及部署时通过能力迁移节省的成本。**

沿用全书统一的两个贯穿模型，LLMSys-50B Dense 和 LLMSys-500B-A40 MoE。

#### 三种蒸馏的数据路径

![离线序列、离线 Logit 和在线学生采样的蒸馏路径](images/paths.png)

A. 离线序列蒸馏

Teacher 生成

Token 数据集

Student SFT

教师生成一次，学生可以进行多轮训练，教师不必持续在线。

B. 离线 Logit 蒸馏

Teacher 前向

Logit Cache

Student KD

保存教师概率分布，但可能产生很大的存储和数据读取压力。

C. On-Policy 蒸馏

Student Rollout

Teacher Scoring

Policy Update

更新后的学生重新生成轨迹

每轮迭代需要新的学生轨迹和对应教师信号。

#### 贯穿案例一：Logits 的存储成本

假设教师模型词表大小为 128K，每个 Logit 采用 BF16。

单个 Token 的完整 Logits 存储成本为：

\\[ 128000\times 2=256000\ \mathrm{Bytes} \\]

如果蒸馏数据包含 10 亿个需要监督的 Token：

\\[ S\_{\mathrm{logits}}=N\_{\mathrm{token}}\times V\times b \\]

则需要约 256 TB 的存储空间。

如果使用 Top-K Logits，只保存 Token ID 和对应分数，存储量可以显著下降，但也会损失完整的分布信息。

#### 蒸馏数据存储成本计算器

[完整 Logits、Top-K Logits 和序列 Token ID 的存储成本](images/cache.html)

假设 Logit 为 2 Bytes、Token ID 为 4 Bytes，采用十进制存储单位，不包含索引、元数据、额外归一化信息和文件格式开销。

这才是有系统特色的知识蒸馏分析：同样的教师能力，不同的学习信号，会带来数量级完全不同的数据存储需求。

#### 贯穿案例二：Dense 与 MoE 的教师前向成本

以 BF16 权重为例，仅考虑模型权重容量和线性层主导的粗略前向计算：

| 指标             | LLMSys-50B | LLMSys-500B-A40 |
| -------------- | ---------- | --------------- |
| 总参数量           | 50B        | 500B            |
| 激活参数量          | 50B        | 40B             |
| 理论 BF16 权重容量   | 100 GB     | 1000 GB         |
| 近似单 Token 前向计算 | 100 GFLOPs | 80 GFLOPs       |
| 主要额外约束         | 显存、带宽      | 权重驻留、专家通信、负载均衡  |

近似公式为：

\\[ C\_{\mathrm{forward}}\approx 2P\_{\mathrm{active}}N \\]

但需要明确，该公式不包括长上下文 Attention、路由、通信、KV Cache、视觉编码器等额外开销。

尤其对于 MoE，不能因为激活参数量较少，就直接断言其 Teacher Serving 的实际成本一定低于 Dense 模型。

#### 贯穿案例三：蒸馏与 RL 的成本比较

| 维度     | Offline KD | On-Policy KD  | RLVR          |
| ------ | ---------- | ------------- | ------------- |
| 学生在线生成 | 非必需        | 需要            | 需要            |
| 外部教师   | 数据生成阶段     | 通常持续提供监督      | 非必需           |
| 环境或验证器 | 可选         | 可选            | 通常需要          |
| 学习信号   | 序列或分布      | Token 分布或蒸馏奖励 | 任务奖励及优势       |
| 主要系统压力 | 数据生成与存储    | 双模型推理与训练      | Rollout 与环境验证 |
| 优化目标   | 模仿教师       | 学生分布下的能力迁移    | 最大化任务回报       |

最后引出 13.8 知识蒸馏系统中的 Teacher Serving、Student Rollout、Logit Transfer、异步流水线、教师资源池和多教师调度。

本节只建立算法与系统成本模型，不提前展开具体的分布式实现。

## 蒸馏与第三章其他章节的边界

这一点需要提前锁定，否则第三章很容易出现大量内容重复。

| 章节                    | 核心问题        | 与 3.9 的边界        |
| --------------------- | ----------- | ---------------- |
| 3.1 后训练与学习范式          | 后训练总体学习框架   | 介绍蒸馏的位置          |
| 3.2 监督微调与指令学习         | 如何学习给定序列    | 3.9 关注序列如何承载教师能力 |
| 3.3 参数高效微调            | 更新哪些模型参数    | 蒸馏可以使用全参或 PEFT   |
| 3.4 奖励建模与偏好优化         | 如何表达偏好与奖励   | 3.9 关注教师偏好知识迁移   |
| 3.5 强化学习基础            | 如何优化策略      | 不重复策略梯度推导        |
| 3.6 大模型 RL 算法         | 如何优化任务回报    | 蒸馏强调教师监督         |
| 3.7 RL 稳定性与探索         | 如何避免训练失效    | 3.9 强调分布偏移与知识退化  |
| 3.8 Agentic RL 与长轨迹学习 | 如何从环境交互中学习  | 3.9 强调教师轨迹迁移     |
| 5.3 数据合成与蒸馏              | 如何构造和压缩训练数据 | 不重复数据处理流水线       |
| 13.8 知识蒸馏系统           | 如何高效执行大规模蒸馏 | 本节仅分析成本和系统需求     |

知识蒸馏与 RL 也不是完全对立的技术路线。

可以建立联合优化目标：

\\[ \mathcal L\_{\mathrm{total}} = \mathcal L\_{\mathrm{RL}} +\lambda\mathcal L\_{\mathrm{KD}} \\]

RL 的信号主要来自任务回报，KD 的信号主要来自教师行为或分布，两者可以互补。SDPO 等现代方法则进一步探索如何将环境反馈转化成自蒸馏信号。

## REFERENCE 资料与阅读定位

- **原始论文** [Hinton、Vinyals、Dean，Distilling the Knowledge in a Neural Network（2015）](<https://arxiv.org/pdf/1503.02531#page=2>) — 读 §2 的温度、软目标及混合损失，核对教师概率分布与硬标签提供的不同信息。

- **原始论文** [Sequence-Level Knowledge Distillation](<https://arxiv.org/abs/1606.07947?utm_source=chatgpt.com>) — 原文对应：从分类蒸馏走向生成序列。

- **原始论文** [MiniLLM](<https://arxiv.org/abs/2306.08543?utm_source=chatgpt.com>) — 原文对应：Reverse KL 与生成式蒸馏。

- **原始论文** [Agarwal 等，On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes（ICLR 2024）](<https://arxiv.org/html/2306.13649>) — §3.1 与训练流程伪代码。查 GKD 定义及算法，核对学生生成序列、教师条件分布和散度选择，定位在线采样增加的成本。

- **技术资料** [Thinking Machines Lab: On-Policy Distillation](<https://thinkingmachines.ai/blog/on-policy-distillation/?utm_source=chatgpt.com>) — 、NeMo RL: On-Policy Distillation。

- **官方文档** [NeMo RL: On-Policy Distillation](<https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html?utm_source=chatgpt.com>) — 对应原文「建议重点解释的技术」中的相关机制或论述。

- **原始论文** [Self-Distilled Reasoner: On-Policy Self-Distillation](<https://arxiv.org/abs/2601.18734?utm_source=chatgpt.com>) — ，ICML 2026。

- **原始论文** [Self-Distillation Enables Continual Learning](<https://arxiv.org/abs/2601.19897?utm_source=chatgpt.com>) — ，ICML 2026。

- **原始论文** [Reinforcement Learning via Self-Distillation](<https://arxiv.org/abs/2601.20802?utm_source=chatgpt.com>) — ，ICML 2026。

- **原始论文** [Privileged Information Distillation for Language Models](<https://arxiv.org/abs/2602.04942?utm_source=chatgpt.com>) — 对应原文「On-Policy Self-Distillation（OPSD）」中的相关机制或论述。

- **原始论文** [Universal Logit Distillation Loss](<https://arxiv.org/abs/2402.12030?utm_source=chatgpt.com>) — 对应原文「Cross-Tokenizer Distillation」中的相关机制或论述。

- **原始论文** [Progressive Distillation](<https://arxiv.org/abs/2202.00512?utm_source=chatgpt.com>) — 原文对应：逐步减少采样 Step 。

- **原始论文** [Consistency Models](<https://arxiv.org/abs/2303.01469?utm_source=chatgpt.com>) — 原文对应：学习跨时间状态的一致映射。

- **原始论文** [Distribution Matching Distillation](<https://arxiv.org/abs/2311.18828?utm_source=chatgpt.com>) — 原文对应：对齐教师与学生生成分布。

- **原始论文** [DMD2](<https://arxiv.org/abs/2405.14867?utm_source=chatgpt.com>) — 原文对应：改进分布匹配蒸馏方法。

- **原始论文** [Kim、Rush，Sequence-Level Knowledge Distillation（EMNLP 2016）](<https://aclanthology.org/D16-1139.pdf#page=2>) — §2.1–2.3 的词级、序列级及序列插值三个训练目标。定位词级蒸馏、序列级近似及教师 Beam Search，讨论固定教师输出与在线学生序列的分布差异。

- **原文图标链接** [站点图标：https://www.anthropic.com](<https://www.google.com/s2/favicons?domain=https://www.anthropic.com&sz=32>) — 原文「行业热点背后的技术原理」中的图源或展示入口。

- **同一资料的原文链接** [Distilling the Knowledge in a Neural Network](<https://arxiv.org/abs/1503.02531?utm_source=chatgpt.com>) — 原文所列的同一资料入口。

- **原文图标链接** [站点图标：https://research.google](<https://www.google.com/s2/favicons?domain=https://research.google&sz=32>) — 原文「基于教师输出的能力迁移流程」中的图源或展示入口。

- **原文图标链接** [站点图标：https://deepmind.google](<https://www.google.com/s2/favicons?domain=https://deepmind.google&sz=32>) — 原文「建议重点解释的技术」中的图源或展示入口。

- **同一资料的原文链接** [On-Policy Distillation of Language Models](<https://arxiv.org/abs/2306.13649?utm_source=chatgpt.com>) — 原文所列的同一资料入口。

- **原文图标链接** [站点图标：https://doi.org](<https://www.google.com/s2/favicons?domain=https://doi.org&sz=32>) — 原文「Multi-Teacher On-Policy Distillation（MOPD）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://docs.nvidia.com](<https://www.google.com/s2/favicons?domain=https://docs.nvidia.com&sz=32>) — 原文「Multi-Teacher On-Policy Distillation（MOPD）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://proceedings.mlr.press](<https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press&sz=32>) — 原文「On-Policy Self-Distillation（OPSD）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「On-Policy Self-Distillation（OPSD）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://proceedings.neurips.cc](<https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc&sz=32>) — 原文「Cross-Tokenizer Distillation」中的图源或展示入口。

## 配图来源与复算

- Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/html/2306.13649v3#S1.F1)，图 1，gkd.svg。保留三任务面板与图例。
- Hübotter 等，[Reinforcement Learning via Self-Distillation](https://arxiv.org/html/2601.20802v2)，原图 1、2、5、9 依次为 accuracy.svg、feedback.png、timing.svg、credit.png。分别比较生成预算、反馈内容、单步计时与候选词信用分配。
- 上述两篇均按 arXiv 标示的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用原图，未裁切或改动。其余机制图由本节例图重绘，仿真为教学算例。
- 本节目录下使用 Python 3 和 PyTorch 2.8 执行 python3 images/check_kd.py，直接读取正文函数，检查监督移位、梯度、空掩码和默认算例。
