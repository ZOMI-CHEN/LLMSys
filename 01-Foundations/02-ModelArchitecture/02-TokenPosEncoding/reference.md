<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 Tokenization 与位置编码

**阶段**　PLAN · Gate 1 待作者确认

**依据**　工作区根目录 [最新版大纲](../../../outline.md) 第 2.2 节与 [参考模型规范 V1.2（已锁定）](../../../model-spec.md)。现有正文中的 UTF-8、BPE 手算和特殊 token 示例可作为后续素材。

## 范围与技术主线

Tokenizer 为文本选择离散单元，同时决定词表规模和同一段内容的 token 数。位置机制为这条序列提供顺序和距离信息。同一段原文里的两处内容，切分后的位置间隔可能变化，进而改变 RoPE 相位或 ALiBi 偏置。序列长度还决定注意力工作量、缓存容量和一个窗口能装下多少业务内容。扩窗需要分别检查位置机制的泛化、任务对远距离信息的利用，以及系统可承载的负载。

按「文本如何切分 → 如何缩短主干序列 → token 如何得到表示和局部记忆 → 位置如何进入注意力 → 如何扩窗 → 如何映射到业务负载」展开。分词算法复用同一玩具语料，位置方法复用同一对 query/key。两条路径在 $S$（序列长度）、$V$（词表行数）和证据的 token 位置差上汇合。

## 正文结构与知识点

正文主体设六个二级小节。篇末另设「总结与思考」「参考与引用」「本节视频」。总结回扣同一业务内容的序列长度、查表负载和有效上下文。

### 1. Token 与分词算法

将「Token 是什么」作为流程之前的概念入口。用中英文、空格、数字和代码标点混排的例子贯穿各算法。

| 正文三级标题 | 讲解重点 |
| --- | --- |
| Token 形态、Unicode 与 UTF-8 | 区分字符、Unicode 码点、UTF-8 字节、子词及 token ID。通过单字节、多字节字符和一个可被拆开编码的字节序列，解释 Token 长什么样、为何需要先拼接字节片段再解码。 |
| Token 在模型中的作用与 Tokenization 流程 | 从原文或模板入手，追踪规范化、预切分、编码、ID 映射与反向解码，说明 token 如何成为训练目标、推理计量单位和 Embedding 索引；位置 ID 另由序列布局确定。 |
| BPE 分词算法与 Byte-level BPE | 手算训练期的相邻对计数与合并，再用 merge rank 复算编码。解释 UTF-8 字节作为底层符号、正则预切分约束及 byte fallback 的条件式回退。 |
| WordPiece 与 Unigram | WordPiece 区分词表学习口径与 BERT 的最长前缀匹配、续接标记和未知词行为；Unigram 展开候选词表、语料似然剪枝和 Viterbi 切分。 |
| SentencePiece 与工程实现 | 说明原始文本训练、空格元符号、可配置规范化及 BPE/Unigram 后端。用公开 tiktoken 编码作为第二个工程实例，定位预切分、merge ranks 和 ID 映射。 |
| 特殊 Token | 用 BOS/EOS、PAD、角色与 FIM 标记说明协议、模板和 token 预算，并明确文档隔离的 mask 条件。 |

### 2. Tokenization 技术演进

| 正文三级标题 | 讲解重点 |
| --- | --- |
| 词表规模与序列压缩 | 在相同原文、语料分布和词表预算条件下比较切分粒度、原始字节/token 与跨语言差异，解释增加词表行数和缩短主干序列的成本如何交换。 |
| SuperBPE 与跨词合并 | 对照普通 BPE 的预切分边界，解释先学子词、再放宽空白边界以允许跨词合并的两阶段过程。用同词表预算检验压缩增益。 |
| BLT 与 H-Net 的动态分块 | 分别解释 BLT 按下一字节预测熵确定 patch 边界，H-Net 在端到端目标下学习内容与上下文相关的边界。追踪字节级局部处理、分块后的主干序列和恢复字节分辨率的路径。比较边界如何产生、序列长度如何计量、额外局部计算落在哪里。 |

### 3. Embedding 与 N-gram

| 正文三级标题 | 讲解重点 |
| --- | --- |
| Token Embedding | 由 token ID 查 $[V,d]$ 的行，得到模型输入张量；对照 LM Head 的输出投影及权重共享选项，说明查表容量和投影 FLOPs 的不同来源。 |
| N-gram Embedding | 从同一 token 序列取因果 2-gram/3-gram 后缀，追踪边界 sentinel、哈希、碰撞、并行查表、拼接与融合。把两套参考模型的四表配置映射到 Host DRAM 驻留、数据预取及投影开销。 |
| 条件记忆与 Engram | 以 Engram 权重容量和逐 token 查询分离为例，展开 ID 规范映射、多头哈希检索、由隐藏状态调节的门控融合及轻量卷积。区分论文模块和参考模型的简化 N-gram 加法融合路径。 |

### 4. 位置编码基本原理与 RoPE

| 正文三级标题 | 讲解重点 |
| --- | --- |
| 序列顺序与位置表示 | 从无位置注入的 Attention 出发，说明因果 mask 的可见性约束与显式位置信号各自提供的信息。 |
| 绝对位置编码与相对位置编码 | 对照可学习位置表和固定正弦编码的输入端加法，以及相对位置表或分桶偏置的 logits 端注入。 |
| ALiBi | 在同一 query/key 例子中给因果可见位置加逐头偏置 $-a_h(i-j)$，追踪 softmax 前的变化及远距离衰减。 |
| 二维旋转与相对位置、多维频率 | 手推 $(R_iq)^\top R_jk=q^\top R_{j-i}k$，再展开二维分量分组与频谱。说明相对性在该内积旋转项中的成立条件。 |
| Partial RoPE、NoPE 与 Hybrid RoPE | Partial RoPE 控制同层 Q/K 的旋转维度；NoPE/Hybrid RoPE 比较整层省略显式位置注入与在不同层混用位置机制。选 Llama 4 的交错位置方案举例，交代可见性和层布局等伴随变量。 |
| RoPE 的执行过程 | 跟踪 Prefill 与 Decode 从 position IDs、频率到 Q/K 旋转、K 的缓存表示和读取，说明跨阶段的位置和频率一致性。 |

### 5. 长上下文与位置扩展

| 正文三级标题 | 讲解重点 |
| --- | --- |
| RoPE 的长度泛化问题 | 从训练见过的距离、相位和频率分布解释直接外推的风险。 |
| Position Interpolation 与 NTK-aware Scaling | 比较按倍率统一压缩位置与调整 base 重标定频率，追踪两者怎样改变局部距离分辨率。 |
| YaRN 分频缩放 | 重点推导频段过渡及注意力尺度调整，分别画出频率和 logits 的变化。 |
| 非均匀与自适应位置扩展 | 以 Llama 3.1 分频、LongRoPE/LongRoPE2 搜索非均匀缩放因子、动态 NTK 随序列长度调整为对照，区分频率、位置、长度和训练条件。 |
| 有效上下文 | 分别定义配置窗口、任务可用窗口、系统可承载窗口。用 RULER 式多任务长度扫点、证据位置和短窗口回归约束比较。 |

### 6. LLMSys 模型负载分析

拟设五个三级标题，依次为「固定原文的 Tokenization 对照」「词表容量与序列压缩」「N-gram 计算与访存」「固定序列的位置映射对照」「长上下文计算与状态容量」。沿用长文档问答、代码与日志排障的共同输入，以下两组主对照与 N-gram 专项共同给出各三级标题的实验变量。

## LLMSys 业务负载与仿真设计

### 对照 A · 固定业务原文，改变切分

- **负载与采样**　主场景选长文档问答、代码与日志排障。样本分为中文、英文和代码/JSON 日志，标记同一证据的原文偏移。固定 UTF-8 原文和模板策略，分别报告裸文本与模板/控制标记开销。锁定公开 tokenizer 版本和词表文件校验值，记录其规范化差异。公开 tokenizer 提供 token 数与位置跨度样本，作为参考模型的反事实负载输入。若要进一步隔离词表预算，使用同语料、同算法和预切分的小型训练对照。
- **模型与扫点**　Dense 固定 $V=248320$、$d=6144$、16 层 Gated GQA 与 48 层 GDN，GQA 的 partial RoPE 为 64 维、$\theta=10^7$。MoE 固定 $V=131072$、$d=6144$、48 层 DSA，12 个独立 indexer，主 Attention 的 RoPE 分量为 64 维、$\theta=8\times10^6$。以模型规范中的 Prefill 8K、32K、128K（$1\mathrm{K}=1024$）、Batch 1/8 为对照，并检查 Dense 256K、MoE 1M 目标附近的超限和证据截断。
- **输出指标**　按样本报告 token 数、原始字节/token、证据位置差、窗口可容纳的业务内容。输入 Embedding 与 LM Head 各为 $Vd$ 个参数，LM Head 前向按实际计算 logits 的位置数 $m$ 计 $2mVd$ FLOPs。单独报告固定 N-gram 表及随 token 数变化的查表有效负载与融合投影。在各模型内部另做 $\Delta V$ 灵敏度，隔离词表尺寸对参数和 LM Head 的影响。
- **计算和驻留**　报告随 $S$ 变化的投影等工作量。Dense GQA 按每层 $S(S+1)/2$ 个因果 query–key 对计算；其 GQA KV 随序列增长，GDN 的递归和卷积状态按固定容量单列。MoE 主 Attention 按每层 $\sum_{t=1}^{S}\min(t,2048)$ 个可见条目计，另对 12 个实际执行索引的层计全历史评分；MoE 主 latent KV 与 indexer key 按全部原始 token 计驻留量。按模型规范区分计算路径、逻辑字节与实际 HBM 流量。
- **待验证判断**　减少同一原文的 token 数后，Dense 的 GQA 因果对数与总缓存降幅不同。MoE 的主 Attention 在 Top-k 饱和后近似线性增长，索引评分仍受全历史长度影响。用固定 $S$ 的控制组检验架构差异，再看模板开销和词表投影在哪些场景改变成本排序。

### 对照 B · 固定 token 序列，改变位置映射

- **机制仿真**　固定 token Q/K、mask 和训练窗口 $L_0$，扫相对距离 $\Delta$、扩展倍率和位置参数。将 $L_0$ 明示为教学变量，以两种参考模型的上下文目标作各自扫点上界。使用冻结的 RoPE 维数和 base，比较原始 RoPE、统一插值与 YaRN，输出各频带相位 $\Delta\omega_k$、局部相位分辨率及固定 Q/K 的 logits。分开切换 YaRN 的频率重标定和尺度因子。用对照 A 得到的证据 token 距离重新输入，观察同一段原文的切分差异怎样传到位置机制。
- **检验标准**　仿真检查统一插值压缩哪些位置差、分频策略保留哪些频段，以及固定序列长度时位置映射对逻辑缓存项数的影响。有效上下文另用已训练公开模型，在固定 tokenizer、模板与任务下按长度、证据位置、检索/追踪任务分层检验。若扩窗方法需要继续训练，记录训练条件和权重差异。固定参考模型的仿真产出为相位、工作量和逻辑容量；质量、延迟和吞吐需要对应测量。

### N-gram 专项 · 表容量、有效访问与数据供给

- 两模型均按 V1.2 的 80B 表和每 token 四次查表计算。对照 BF16、FP8、INT4 的逻辑驻留量与有效读取量，单列 $2048\times6144$ 融合投影及每 token 的 FLOPs。用同一原文的各组 $S$ 换算每请求查表字节和计算量。
- 固定表与业务样本，扫预取命中或 HBM 热点缓存命中率作为部署变量，分别显示 Host DRAM 读、Host 到设备搬运、HBM 读的口径。若缺少哈希复用、cache line 和量化元数据假设，只报告有效负载。动态分块和 Engram 用于机制比较，模拟主体沿用锁定架构。

## 章节边界

- 第 2.1 节承担通用 Embedding、Attention 与张量基础，第 2.3 节承担训练目标、FIM 等序列重排与生成机制。本节关注分词与位置如何改变模型输入及其执行。
- 第 2.4、2.5 节承担稀疏、压缩、线性和混合注意力结构，第 14.5、14.10 节承担缓存管理及长上下文运行机制。本节引用必要的计算与容量口径。
- 多模态 Tokenizer 与时空位置编码归第 2.9 节。语料数据工程归第 5 章。动态分块讲到局部路径、主干与边界形成机制。Engram 讲到检索和融合，N-gram 资源估算按冻结规范计量。

## 轻量查漏

- **Tokenizer 工程实践**　公开 tiktoken 编码定义可核对预切分、merge ranks 和特殊 ID。MUTANT（ACL 2026）的实验对照补足语言分布、预切分与跨词合并的取舍，适合用作子词设计的延伸例。 [tiktoken 源码](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) · [MUTANT](https://aclanthology.org/2026.acl-long.2146/)
- **位置扩展实践**　官方框架同列 linear、dynamic、YaRN、LongRoPE 和 Llama 3.1。将 PI 与 YaRN 作为核心推导，补入 base 重标定和代表性的分频变体。LongRoPE2 用作非均匀重标定与混合窗口训练的研究对照。 [Transformers RoPE utilities](https://huggingface.co/docs/transformers/main/en/internal/rope_utils) · [YaRN v3](https://arxiv.org/html/2309.00071v3) · [LongRoPE2](https://arxiv.org/abs/2502.20082)
- **序列压缩与动态分块**　SuperBPE 保留离线固定词表，BLT 与 H-Net 改变主干输入单元的形成阶段。三者放在同一节，从边界规则推到主干负载。 [SuperBPE](https://arxiv.org/abs/2503.13423) · [BLT](https://aclanthology.org/2025.acl-long.453/) · [H-Net](https://arxiv.org/abs/2507.07955)
- **条件记忆与混合位置配置**　以 Engram 原文核对检索与门控融合，以 Meta 官方介绍中的 Llama 4 交错配置支持 NoPE/Hybrid RoPE 的案例。 [Engram](https://arxiv.org/abs/2601.07372) · [Llama 4 官方介绍](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)

**请作者确认**　是否采用六个主体小节，按「Token 与分词算法」和「位置编码基本原理与 RoPE」两处合并原提纲，并将 N-gram 访存列为模型负载中的专项分析。

## 既有资料线索

以下为原参考资料与阅读线索，供 Gate 1 通过后按技术问题复核。

### BPE

**原理与写作线索**　BPE 由高频相邻符号对逐步合并，训练输出是词表和 merge 顺序。用一小段重复语料可以分别演示训练时合并与推理时按已学规则编码。

- **原理教程** [Hugging Face LLM Course: Byte-Pair Encoding](<https://huggingface.co/learn/llm-course/chapter6/5>) — 用手算例子和 Python 复现 pair frequency、合并顺序及编码。
- **课程视频** [Stanford CS336 Spring 2026, Lecture 1: Overview, Tokenization](<https://www.youtube.com/watch?v=JuoVZkPBiKk>) — 大学课程视频。先看 UTF-8 与 byte-level BPE，再按论文复核合并和词表构建。
- **论文** [Neural Machine Translation of Rare Words with Subword Units](<https://aclanthology.org/P16-1162/>) — 原始论文。读 Algorithm 1 的合并过程与解码，再观察词表大小和序列长度的权衡。
- **课程讲义** [Hugging Face LLM Course: Tokenizers](<https://huggingface.co/learn/llm-course/chapter6/1>) — 官方课程。逐步对照 BPE、WordPiece、Unigram 的词表构建及切分示例。

### SentencePiece

**原理与写作线索**　SentencePiece 是 tokenizer 工具链，可选择 BPE 或 Unigram 等模型。用中英文、空格与标点混排演示规范化、空格标记和训练输入，再比较同一语料在不同算法下的切分。

- **源码教程** [Google SentencePiece](<https://github.com/google/sentencepiece>) — 用 train、encode 和 decode 样例理解直接从原始文本训练、空格符和规范化。
- **原理教程** [Hugging Face LLM Course: Unigram Tokenization](<https://huggingface.co/learn/llm-course/chapter6/7>) — 从候选词表和序列概率解释 Unigram，适合与 SentencePiece 的 BPE 路径对照。
- **原理教程** [Hugging Face LLM Course: Byte-Pair Encoding](<https://huggingface.co/learn/llm-course/chapter6/5>) — 用手算例子和 Python 复现 pair frequency、合并顺序及编码。
- **论文** [SentencePiece](<https://aclanthology.org/D18-2012/>) — 原始论文。读从原始文本直接训练、空格处理及 BPE 与 unigram 支持。

### WordPiece

**原理与写作线索**　可用 BERT 词表演示 WordPiece 的前缀与后续词片、贪心最长匹配及未知词行为，再与 BPE 按 merge rank 切分的过程对照。

- **原理教程** [Hugging Face LLM Course: WordPiece Tokenization](<https://huggingface.co/learn/llm-course/chapter6/6>) — 以词片拆分展示得分规则与贪心 longest match，并核对 BERT 的实现口径。
- **官方资料** [Japanese and Korean Voice Search](<https://research.google/pubs/japanese-and-korean-voice-search/>) — 原始工作。查 WordPiece 的语言建模背景，与 BERT 的应用相连。
- **论文** [BERT](<https://arxiv.org/abs/1810.04805>) — 原始论文。核对 WordPiece 和 masked language modeling。
- **课程讲义** [Hugging Face LLM Course: Tokenizers](<https://huggingface.co/learn/llm-course/chapter6/1>) — 官方课程。逐步对照 BPE、WordPiece、Unigram 的词表构建及切分示例。

### RoPE

**原理与写作线索**　RoPE 按 token 位置与各维频率旋转 Q、K 的二维分量。将两次旋转代入内积后，旋转项由两位置之差决定。可用一对二维向量推导，再把相对位置联系到长上下文外推。

- **技术博客** [You Could Have Designed State-of-the-Art Positional Encoding](<https://huggingface.co/blog/designing-positional-encoding>) — 从位置编码的设计需求推导旋转及距离偏置，并比较不同位置编码策略。
- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **课程讲义** [Stanford CME295, Lecture 3: LLM Techniques](<https://cme295.stanford.edu/slides/fall25-cme295-lecture3.pdf?v=1760677126>) — 在位置编码与共享 attention heads 的讲段比较相对位置表示和 KV 结构。
- **论文** [RoFormer: Enhanced Transformer with Rotary Position Embedding](<https://arxiv.org/abs/2104.09864>) — 原始论文。读第 3 节的成对旋转、相对位置性质及多维扩展。
- **源码教程** [Transformers RoPE utilities](<https://huggingface.co/docs/transformers/main/en/internal/rope_utils>) — 官方实现说明。核对各 variant 的配置参数和可复用实现。

### ALiBi

**原理与写作线索**　ALiBi 在 softmax 前给每个 head 的 attention logits 加与距离成线性关系的偏置。画出短窗口里不同 slope 对远距离 token 的衰减，再对比 RoPE 的向量旋转。

- **代码教程** [LabML: Attention with Linear Biases](<https://nn.labml.ai/transformers/alibi/index.html>) — 逐行读 slope 计算、相对位置矩阵和 causal mask，用小张量复算加到 logits 的偏置。
- **原理教程** [MosaicML Composer: ALiBi](<https://docs.mosaicml.com/projects/composer/en/stable/method_cards/alibi.html>) — 说明如何在训练中替换位置嵌入和修改注意力，并介绍适用性与配置。
- **源码教程** [ALiBi Author Implementation](<https://github.com/ofirpress/attention_with_linear_biases>) — 看作者解释与 mask 改动，核对 slope 如何随 head 变化。
- **论文** [Train Short, Test Long: Attention with Linear Biases](<https://arxiv.org/abs/2108.12409>) — 原始论文。复核逐 head 线性偏置的定义、长度外推基线与实验条件。

### YaRN

**原理与写作线索**　YaRN 对不同旋转频段采用不同的缩放策略，并调整 attention 尺度。对比直接外推、统一插值和分频缩放时，应保持模型、训练长度和评测任务一致。

- **工程教程** [vLLM: Context Extension](<https://docs.vllm.ai/en/latest/features/context_extension/>) — 用 YaRN 的实际部署配置查 original_max_position_embeddings、factor 和模型长度设置。
- **源码教程** [YaRN Reference Implementations](<https://github.com/jquesnelle/yarn>) — 用作者的配置和实现定位按频段处理的 RoPE，更容易复核论文中的参数。
- **工程案例** [Microsoft LongRoPE](<https://github.com/microsoft/LongRoPE>) — 用长窗口搜索和短上下文校正流程比较 YaRN 与非均匀插值。
- **论文** [YaRN: Efficient Context Window Extension of Large Language Models](<https://arxiv.org/abs/2309.00071>) — 原始论文。看分频缩放、温度调整及扩展训练成本。
- **源码教程** [Transformers RoPE utilities](<https://huggingface.co/docs/transformers/main/en/internal/rope_utils>) — 官方实现说明。核对各 variant 的配置参数和可复用实现。

### 上下文扩展

**原理与写作线索**　配置窗口、评测能有效使用的长度、系统能承载的长度是三个可分别测量的量。模型对比时记录 RULER 的检索、聚合和追踪分项，并核算 KV 容量与 prefill 延迟。

- **工程教程** [vLLM: Context Extension](<https://docs.vllm.ai/en/latest/features/context_extension/>) — 用 YaRN 的实际部署配置查 original_max_position_embeddings、factor 和模型长度设置。
- **工程案例** [Microsoft LongRoPE](<https://github.com/microsoft/LongRoPE>) — 用长窗口搜索和短上下文校正流程比较 YaRN 与非均匀插值。
- **论文** [Extending Context Window of Large Language Models via Positional Interpolation](<https://arxiv.org/abs/2306.15595>) — 原始论文。比较插值与直接外推，提取扩窗微调和评测条件。
- **论文** [YaRN: Efficient Context Window Extension of Large Language Models](<https://arxiv.org/abs/2309.00071>) — 原始论文。看分频缩放、温度调整及扩展训练成本。
- **论文** [RULER: What's the Real Context Size of Your Long-Context Language Models?](<https://arxiv.org/abs/2404.06654>) — 原始论文。用长度扫点观察检索、聚合、追踪任务的有效上下文。
