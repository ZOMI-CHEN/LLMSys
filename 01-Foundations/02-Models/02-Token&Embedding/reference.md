<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 Tokenization 与位置编码 (DONE)

## 目录大纲

**大纲范围**　覆盖分词、Tokenization 技术演进、Embedding 与 N-gram、RoPE 和长上下文位置扩展。

**贯穿模型写作切入点**　沿用同一业务内容，比较两种 LLMSys 参考模型中的序列长度、查表负载、位置处理和有效上下文。

**阶段**　六节结构已确认。REFERENCE 资料与阅读定位待作者确认。

**依据**　工作区根目录 [最新版大纲](../../../outline.md) 第 2.2 节与 [参考模型规范 V1.2（已锁定）](../../../model-spec.md)。现有正文中的 UTF-8、BPE 手算和特殊 token 示例可作为后续素材。

**核心命题**

Tokenizer 为文本选择离散单元，同时决定词表规模和同一段内容的 token 数。位置机制为这条序列提供顺序和距离信息。同一段原文里的两处内容，切分后的位置间隔可能变化，进而改变 RoPE 相位或 ALiBi 偏置。序列长度还决定注意力工作量、缓存容量和一个窗口能装下多少业务内容。扩窗需要分别检查位置机制的泛化、任务对远距离信息的利用，以及系统可承载的负载。

按「文本如何切分 → 如何缩短Backbone序列 → token 如何得到表示和局部记忆 → 位置如何进入注意力 → 如何扩窗 → 如何映射到业务负载」展开。分词算法复用同一玩具语料，位置方法复用同一对 query/key。两条路径在 $S$（序列长度）、$V$（词表行数）和证据的 token 位置差上汇合。

正文主体设六个二级小节。篇末另设「总结与思考」「参考与引用」「本节视频」。总结回扣同一业务内容的序列长度、查表负载和有效上下文。

### 1. Token 与分词算法

保留原文，精简重复内容。以中英文、空格和代码标点混排的例子介绍 token 的含义和表现形式。

| 正文三级标题 | 讲解重点 |
| --- | --- |
| Token 形态、Unicode 与 UTF-8 | 区分字符、Unicode 码点、UTF-8 字节、子词、词表及 token ID。通过单字节、多字节字符和一个可被拆开编码的字节序列，解释 Token 长什么样、为何需要先拼接字节片段再 Decode。 |
| Token 在模型中的作用 | 说明 token 如何成为训练目标、推理计量单位和 Embedding 索引。 |
| Tokenization 流程 | 从原文或模板入手，追踪规范化、预切分、编码、ID 映射与反向 Decode。说明位置 ID 怎样由序列布局确定。 |
| BPE 分词算法与 Byte-level BPE | 手算训练期的相邻对计数与合并，再用 merge rank 复算编码。解释 UTF-8 字节作为底层符号、正则预切分约束及 byte fallback 的条件式回退。 |
| WordPiece 与 Unigram | WordPiece 区分词表学习口径与 BERT 的最长前缀匹配、续接标记和未知词行为；Unigram 展开候选词表、语料似然剪枝和 Viterbi 切分。 |
| SentencePiece 与工程实现 | 说明原始文本训练、空格元符号、可配置规范化及 BPE/Unigram 后端。用公开 tiktoken 编码作为第二个工程实例，定位预切分、merge ranks 和 ID 映射。 |
| 特殊 Token | 用 BOS/EOS、PAD、角色与 FIM 标记说明协议、模板和 token 预算，并明确文档隔离的 mask 条件。 |

### 2. Tokenization 技术演进

以Backbone序列长度为主线，对照固定词表和动态分块。

| 正文三级标题 | 讲解重点 |
| --- | --- |
| 词表规模与序列压缩 | 在相同原文、语料分布和词表预算条件下比较切分粒度、原始字节/token 与跨语言差异，解释增加词表行数和缩短Backbone序列的成本如何交换。 |
| SuperBPE 与跨词合并 | 对照普通 BPE 的预切分边界，解释先学子词、再放宽空白边界以允许跨词合并的两阶段过程。用同词表预算检验压缩增益。 |
| BLT 与 H-Net 的动态分块 | 分别解释 BLT 按下一字节预测熵确定 patch 边界，H-Net 在端到端目标下学习内容与上下文相关的边界。追踪字节级局部处理、分块后的Backbone序列和恢复字节分辨率的路径。比较边界如何产生、序列长度如何计量、额外局部计算落在哪里。 |

### 3. Embedding 与 N-gram

从单 token 查表展开到按局部 token 序列条件查表。

| 正文三级标题 | 讲解重点 |
| --- | --- |
| Token Embedding | 由 token ID 查 $[V,d]$ 的行，得到模型输入张量；对照 LM Head 的输出投影及权重共享选项，说明查表容量和投影 FLOPs 的不同来源。 |
| N-gram Embedding | 从同一 token 序列取因果 2-gram/3-gram 后缀，追踪边界 sentinel、哈希、碰撞、并行查表、拼接与融合。把两套参考模型的四表配置映射到 Host DRAM 驻留、数据预取及投影开销。 |
| 条件记忆与 Engram | 以 Engram 权重容量和逐 token 查询分离为例，展开 ID 规范映射、多头哈希检索、由隐藏状态调节的门控融合及轻量卷积。区分论文模块和参考模型的简化 N-gram 加法融合路径。 |

### 4. 位置编码与 RoPE

按信号进入模型的位置比较基础机制，再展开 RoPE 的旋转性质和执行。

| 正文三级标题 | 讲解重点 |
| --- | --- |
| 序列顺序与位置表示 | 从无位置注入的 Attention 出发，说明因果 mask 的可见性约束与显式位置信号各自提供的信息。 |
| 绝对位置编码与相对位置编码 | 对照可学习位置表和固定正弦编码的输入端加法，以及相对位置表或分桶偏置的 logits 端注入。 |
| ALiBi | 在同一 query/key 例子中给因果可见位置加逐头偏置 $-a_h(i-j)$，追踪 softmax 前的变化及远距离衰减。 |
| 二维旋转与相对位置、多维频率 | 手推 $(R_iq)^\top R_jk=q^\top R_{j-i}k$，再展开二维分量分组与频谱。说明相对性在该内积旋转项中的成立条件。 |
| Partial RoPE、NoPE 与 Hybrid RoPE | Partial RoPE 控制同层 Q/K 的旋转维度；NoPE/Hybrid RoPE 比较整层省略显式位置注入与在不同层混用位置机制。选 Llama 4 的交错位置方案举例，交代可见性和层布局等伴随变量。 |
| RoPE 的执行过程 | 跟踪 Prefill 与 Decode 从 position IDs、频率到 Q/K 旋转、K 的缓存表示和读取，说明跨阶段的位置和频率一致性。 |

### 5. 长上下文与位置扩展

重点展开。用同一组相对距离和训练窗口对照各类缩放。

| 正文三级标题 | 讲解重点 |
| --- | --- |
| RoPE 的长度泛化问题 | 从训练见过的距离、相位和频率分布解释直接外推的风险。 |
| Position Interpolation 与 NTK-aware Scaling | 比较按倍率统一压缩位置与调整 base 重标定频率，追踪两者怎样改变局部距离分辨率。 |
| YaRN 分频缩放 | 重点推导频段过渡及注意力尺度调整，分别画出频率和 logits 的变化。 |
| 非均匀与自适应位置扩展 | 以 Llama 3.1 分频、LongRoPE/LongRoPE2 搜索非均匀缩放因子、动态 NTK 随序列长度调整为对照，区分频率、位置、长度和训练条件。另以 Ms-PoE 讲解 Head-wise Scaling 如何按注意力头分配不同位置缩放比，并与单个头内部按频段调整作对照。 |
| 有效上下文 | 分别定义配置窗口、任务可用窗口、系统可承载窗口。用 RULER 式多任务长度扫点、证据位置和短窗口回归约束比较。 |

### 6. LLMSys 模型负载分析

设五个三级标题，依次为「固定原文的 Tokenization 对照」「词表容量与序列压缩」「N-gram 计算与访存」「固定序列的位置映射对照」「长上下文计算与状态容量」。沿用长文档问答、代码与日志排障的共同输入，以下两组主对照与 N-gram 专项共同给出各三级标题的实验变量。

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
- 多模态 Tokenizer 与时空位置编码归第 2.9 节。语料数据工程归第 5 章。动态分块讲到局部路径、Backbone与边界形成机制。Engram 讲到检索和融合，N-gram 资源估算按冻结规范计量。

## REFERENCE 资料与阅读定位

- **原始论文** [锁定模型规范](../../../model-spec.md) — ，Engram 的门控、卷积和论文性能用于机制对照。

- **技术资料** [The Unicode Standard 17.0.0，Chapter 3](<https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-3/>) — · RFC 3629: UTF-8 — 读 Unicode §3.4、§3.9 和 RFC §3 的字节格式表，区分码点、编码单元、UTF-8 字节与模型词表 ID。用 ASCII、汉字和 emoji 构造可复算例子；单个 token 的字节片段可能无法单独 Decode。

- **技术资料** [RFC 3629: UTF-8](<https://datatracker.ietf.org/doc/html/rfc3629#section-3>) — — 读 Unicode §3.4、§3.9 和 RFC §3 的字节格式表，区分码点、编码单元、UTF-8 字节与模型词表 ID。用 ASCII、汉字和 emoji 构造可复算例子；单个 token 的字节片段可能无法单独 Decode。

- **大学教材** [Jurafsky & Martin, Speech and Language Processing，Chapter 2: Words and Tokens](<https://web.stanford.edu/~jurafsky/slp3/2.pdf>) — — 读 2026-08-19 稿的 §§2.1–2.4，区分词与子词，隔开 Unicode 表示和子词编码两个层次。§2.4 的手算可用于本节分词流程，比较训练词表和编码新输入两个过程。

- **原始论文** [Sennrich et al., Neural Machine Translation of Rare Words with Subword Units](<https://aclanthology.org/P16-1162.pdf>) — — §3.2 与 Algorithm 1，核对以字符和词尾记号初始化、按词频加权计数和逐轮合并。推理按已学的合并次序处理新输入。区分论文的字符级子词改造与下述现代字节级实现。

- **开源源码** [OpenAI tiktoken 0.8.0：编码定义](<https://github.com/openai/tiktoken/blob/0.8.0/tiktoken_ext/openai_public.py>) — · Python API · Rust 编码内核 — 从 cl100k_base、o200k_base 的 pat_str、mergeable_ranks、special_tokens 和预期 SHA-256 走到 _encode_ordinary_native、_byte_pair_merge。先以正则提取片段，再取 UTF-8 字节。整段已有 rank 时走直接查找，其余走合并；以 decode_single_token_bytes 提取可拼接的片段。分别核对允许的控制标记、普通文本和两种编码实际声明的 FIM ID。

- **开源源码** [Python API](<https://github.com/openai/tiktoken/blob/0.8.0/tiktoken/core.py>) — · Rust 编码内核 — 从 cl100k_base、o200k_base 的 pat_str、mergeable_ranks、special_tokens 和预期 SHA-256 走到 _encode_ordinary_native、_byte_pair_merge。先以正则提取片段，再取 UTF-8 字节。整段已有 rank 时走直接查找，其余走合并；以 decode_single_token_bytes 提取可拼接的片段。分别核对允许的控制标记、普通文本和两种编码实际声明的 FIM ID。

- **开源源码** [Rust 编码内核](<https://github.com/openai/tiktoken/blob/0.8.0/src/lib.rs>) — — 从 cl100k_base、o200k_base 的 pat_str、mergeable_ranks、special_tokens 和预期 SHA-256 走到 _encode_ordinary_native、_byte_pair_merge。先以正则提取片段，再取 UTF-8 字节。整段已有 rank 时走直接查找，其余走合并；以 decode_single_token_bytes 提取可拼接的片段。分别核对允许的控制标记、普通文本和两种编码实际声明的 FIM ID。

- **原始论文** [Song et al., Fast WordPiece Tokenization](<https://aclanthology.org/2021.emnlp-main.160.pdf>) — · Google BERT: tokenization.py — 读论文 §§2–3，并追踪 WordpieceTokenizer.tokenize 的续接前缀、最长匹配及失败时整词转为 [UNK] 的分支。证据覆盖已给词表时的编码。早期 WordPiece 词表学习可用下列 Kudo 论文 §2 的脚注作为似然准则线索，BERT 原训练器的候选打分与 tie-break 仍缺少可复核实现。

- **开源源码** [Google BERT: tokenization.py](<https://github.com/google-research/bert/blob/master/tokenization.py#L278>) — — 读论文 §§2–3，并追踪 WordpieceTokenizer.tokenize 的续接前缀、最长匹配及失败时整词转为 [UNK] 的分支。证据覆盖已给词表时的编码。早期 WordPiece 词表学习可用下列 Kudo 论文 §2 的脚注作为似然准则线索，BERT 原训练器的候选打分与 tie-break 仍缺少可复核实现。

- **原始论文** [Kudo, Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](<https://aclanthology.org/P18-1007.pdf>) — — §3 式（6）–（8）先定义片段概率乘积，再比较最优切分的 Viterbi 与词表训练的边际似然、EM 和候选剪枝；§4 的采样作为确定性编码之外的扩展。

- **原始论文** [Kudo、Richardson，SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing（EMNLP 2018）](<https://aclanthology.org/D18-2012.pdf#page=2>) — §2.2 Lossless Tokenization 及相邻示例。定位原始字符串、空白符处理和可逆分词的说明，核对框架功能与 BPE/Unigram 的算法分工。

- **开源源码** [SentencePiece v0.2.0 模型定义](<https://github.com/google/sentencepiece/blob/v0.2.0/src/sentencepiece_model.proto>) — · 处理器 — 核对 normalization、U+2581 空格元符号、BPE/Unigram 两种后端及 byte_fallback。还原保证依赖规范化和处理配置。字节回退把未覆盖片段拆为 UTF-8 字节，tiktoken 的字节级 BPE 则以字节作为合并底层。

- **开源源码** [处理器](<https://github.com/google/sentencepiece/blob/v0.2.0/src/sentencepiece_processor.cc>) — — 核对 normalization、U+2581 空格元符号、BPE/Unigram 两种后端及 byte_fallback。还原保证依赖规范化和处理配置。字节回退把未覆盖片段拆为 UTF-8 字节，tiktoken 的字节级 BPE 则以字节作为合并底层。

- **官方文档** [Transformers v4.57.1: Chat templates](<https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating>) — — 看 apply_chat_template 的 tokenize 分支与 add_special_tokens 说明，避免重复添加 BOS/EOS。统计模板和角色标记占用，并在正文示例标出编码版本。

- **原始论文** [Liu et al., SuperBPE: Space Travel for Language Models](<https://arxiv.org/html/2503.13423>) — — §2.2 复核从保留空白边界切到允许跨界合并的训练转折点。图 1–2 与表 2 分别用于对照 bytes/token、转折点和实验控制。记录论文的训练语料、固定词表与以字节匹配上下文的设置，再讨论本文中英文及代码负载。

- **原始论文** [Rana et al., MUTANT: A Recipe for Multilingual Tokenizer Design](<https://aclanthology.org/2026.acl-long.2146.pdf>) — — §§3–4 考察语言分布、预切分、跨词学习和逐语言报告方式。以其中 tokenizer 内在指标和等训练算力的外部比较为参考；论文的 Indic 结果限定于其语料、模型与实验设置。

- **原始论文** [Pagnoni et al., Byte Latent Transformer: Patches Scale Better Than Tokens](<https://arxiv.org/html/2412.09871>) — — §§2–3 与图 2，追踪下一字节熵确定边界、局部字节编码器、patch 级全局Backbone、局部字节 Decode器。看 §7 的分块消融，区分字节级 Step 、patch 数与局部熵模型开销。

- **原始论文** [H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](<https://arxiv.org/html/2507.07955>) — — §2.2、式（4）、图 1 与推理小节。追踪相邻表示的余弦路由、边界触发的降采样和去分块平滑。从 BLT 的熵规则过渡到 H-Net 的端到端边界学习，区分何时调用Backbone与何时仍执行局部网络。

- **开源源码** [PyTorch v2.9.0: Embedding](<https://github.com/pytorch/pytorch/blob/v2.9.0/torch/nn/modules/sparse.py#L14>) — · Press & Wolf, Using the Output Embedding to Improve Language Models — 核对输入 ID 张量追加 embedding_dim 的查表形状，再对照输出词表投影与输入输出权重共享。两套 LLMSys 参考模型的输入表和 LM Head 各有 $Vd$ 个参数。

- **原始论文** [Press & Wolf, Using the Output Embedding to Improve Language Models](<https://arxiv.org/abs/1608.05859>) — — 核对输入 ID 张量追加 embedding_dim 的查表形状，再对照输出词表投影与输入输出权重共享。两套 LLMSys 参考模型的输入表和 LM Head 各有 $Vd$ 个参数。

- **原始论文** [Cheng et al., Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](<https://arxiv.org/html/2601.07372>) — — §§2.1–2.5、图 1 和式（1）–（2）。追踪规范化 ID、因果后缀、多头哈希、查表拼接、隐藏状态门控及轻量卷积；§6.4 的卸载比较需同时读取表放置、搬运路径和测量条件。第 2 小节的 BLT §3.2.1 也使用哈希后缀，可作不同融合位置的对照。LLMSys 的表形状、sentinel、融合位置与成本采用 锁定模型规范，Engram 的门控、卷积和论文性能用于机制对照。

- **原始论文** [Vaswani et al., Attention Is All You Need](<https://arxiv.org/html/1706.03762>) — — §3.2.3 用于区分因果可见性与显式位置注入。§3.5 核对加到输入嵌入的正弦/余弦及频谱。表 3 行（E）限定在论文任务与配置中对照可学习绝对位置。

- **原始论文** [Shaw et al., Self-Attention with Relative Position Representations](<https://aclanthology.org/N18-2074.pdf>) — · Transformers v4.57.1: T5Attention — 前者 §3 和图 1 用于裁剪相对距离与向量化的相对表示；后者 _relative_position_bucket 与 compute_bias 用于双向/因果分桶、近距精细分桶和远距对数分桶，以及逐头标量偏置。绘制统一对照时保留两种注入对象的区别。

- **开源源码** [Transformers v4.57.1: T5Attention](<https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/t5/modeling_t5.py#L365>) — — 前者 §3 和图 1 用于裁剪相对距离与向量化的相对表示；后者 _relative_position_bucket 与 compute_bias 用于双向/因果分桶、近距精细分桶和远距对数分桶，以及逐头标量偏置。绘制统一对照时保留两种注入对象的区别。

- **原始论文** [Press et al., Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](<https://arxiv.org/html/2108.12409>) — — §3 核对因果可见区的逐头斜率和 logits 相加顺序。读 §4 的训练与评测长度及困惑度对照，按原实验边界叙述泛化。机制示意可从同一小 logits 矩阵开始，复算不同距离和斜率对 softmax 的影响。

- **原始论文** [Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding](<https://arxiv.org/html/2104.09864>) — — §§3.2、3.4.1–3.4.2、图 1 和式（16）核对二维旋转、块对角矩阵与逐元素实现。固定频率时 $R_i^\top R_j=R_{j-i}$；因此旋转项按相对位置变化。§3.4.3 的频段聚合分析有独立条件，固定 Q/K 的单一内积可以振荡。

- **开源源码** [Transformers v4.57.1: LlamaAttention](<https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama/modeling_llama.py>) — · RoPE utilities 实现 — 从 position_ids 和 inverse frequency 到 cos/sin、apply_rotary_pos_emb、past_key_values.update。该 Llama 路径中已旋转的 K 和 V 进入缓存，cache_position 用于缓存布局。按 partial_rotary_factor 与 head_dim 核定旋转宽度，区分源码的半维配对约定和论文的相邻配对表达。

- **开源源码** [RoPE utilities 实现](<https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/modeling_rope_utils.py>) — — 从 position_ids 和 inverse frequency 到 cos/sin、apply_rotary_pos_emb、past_key_values.update。该 Llama 路径中已旋转的 K 和 V 进入缓存，cache_position 用于缓存布局。按 partial_rotary_factor 与 head_dim 核定旋转宽度，区分源码的半维配对约定和论文的相邻配对表达。

- **技术资料** [Meta: The Llama 4 herd](<https://ai.meta.com/blog/llama-4-multimodal-intelligence/>) — · Transformers v4.57.1: Llama 4 配置 · Attention 实现 — 核对 no_rope_layers 的布尔含义、use_rope 分支、chunked/full 层布局和 NoPE 分支可选的温度调节。Partial RoPE 切换同层的旋转维度，Hybrid RoPE 涉及跨层布局。对照时标清 mask 与温度等伴随变量。

- **开源源码** [Transformers v4.57.1: Llama 4 配置](<https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama4/configuration_llama4.py>) — · Attention 实现 — 核对 no_rope_layers 的布尔含义、use_rope 分支、chunked/full 层布局和 NoPE 分支可选的温度调节。Partial RoPE 切换同层的旋转维度，Hybrid RoPE 涉及跨层布局。对照时标清 mask 与温度等伴随变量。

- **开源源码** [Attention 实现](<https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama4/modeling_llama4.py>) — — 核对 no_rope_layers 的布尔含义、use_rope 分支、chunked/full 层布局和 NoPE 分支可选的温度调节。Partial RoPE 切换同层的旋转维度，Hybrid RoPE 涉及跨层布局。对照时标清 mask 与温度等伴随变量。

- **技术资料** [You could have designed state of the art positional encoding](<https://huggingface.co/blog/designing-positional-encoding>) — — 阅读 Positional encoding in context、Rotary Positional Encoding 两段，用于组织从点积需求到二维旋转的讲解。公式与可泛化条件依据 RoFormer 和对应实现。

- **原始论文** [Chen et al., Extending Context Window of Large Language Models via Positional Interpolation](<https://arxiv.org/html/2306.15595>) — — 图 1、方法与实验设置。以扩展倍率 $s$ 将 $p$ 映射为 $p/s$，同一频带的局部相位差相应变为原来的 $1/s$。论文长窗结果对应特定模型与扩窗微调条件。

- **原始论文** [Peng 等，YaRN: Efficient Context Window Extension of Large Language Models（ICLR 2024）](<https://arxiv.org/html/2309.00071>) — §3.1–3.3 对照位置插值与频率分段缩放，区分旋转频率的改变、微调后的评测和实际有效上下文。

- **原始论文** [Ding et al., LongRoPE](<https://arxiv.org/html/2402.13753>) — · LongRoPE2 — 前者 §§2–3、图 2 和表 4，核对逐频率因子、保留起始位置及逐步扩窗。后者算法 1–2 和图 4，核对 needle 驱动的困惑度搜索、关键频段与长短窗口混合训练。正文保留算法和训练条件，服务上限、论文标称窗口与任务得分分别交代。

- **原始论文** [LongRoPE2](<https://arxiv.org/html/2502.20082>) — — 前者 §§2–3、图 2 和表 4，核对逐频率因子、保留起始位置及逐步扩窗。后者算法 1–2 和图 4，核对 needle 驱动的困惑度搜索、关键频段与长短窗口混合训练。正文保留算法和训练条件，服务上限、论文标称窗口与任务得分分别交代。

- **原始论文** [Zhang et al., Found in the Middle: How Language Models Use Long Contexts Better via Plug-and-Play Positional Encoding](<https://proceedings.neurips.cc/paper_files/paper/2024/file/6ffdbbe354893979367f93e2121e37dd-Paper-Conference.pdf>) — — Ms-PoE §§3.2–3.3、图 2、式（2）。逐头比率在 Prefill 分配，Decode 保持固定。用它说明 head-wise scale 与按频带缩放的区别，结合 §4 的证据位置对照解读上下文利用能力。

- **原始论文** [Hsieh et al., RULER](<https://arxiv.org/html/2404.06654>) — · vLLM: Context Extension — RULER §3、表 3 对照检索、追踪和聚合条件，记录任务集、长度网格与选定阈值。vLLM Usage/Key Parameters 区分 rope_parameters、原始训练窗口和 max-model-len 服务限制。部署命令提供接收窗口配置证据，任务质量与资源上限分别验证。

- **官方文档** [vLLM: Context Extension](<https://docs.vllm.ai/en/latest/features/context_extension/>) — — RULER §3、表 3 对照检索、追踪和聚合条件，记录任务集、长度网格与选定阈值。vLLM Usage/Key Parameters 区分 rope_parameters、原始训练窗口和 max-model-len 服务限制。部署命令提供接收窗口配置证据，任务质量与资源上限分别验证。

- **开源源码** [Hugging Face Transformers v4.51.3，modeling_rope_utils.py](<https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/modeling_rope_utils.py#L211>) — 静态核对 _compute_default_rope_parameters、_compute_yarn_parameters 的频率、尺度和配置读取，明确位置扩展与 KV Cache 容量的区别。

- **内部资料** [最新版大纲](../../../outline.md) — 第 2.2 节与 参考模型规范 V1.2（已锁定）。现有正文中的 UTF-8、BPE 手算和特殊 token 示例可作为后续素材。

- **同一资料的原文链接** [Kudo & Richardson, SentencePiece](<https://aclanthology.org/D18-2012.pdf>) — · SentencePiece v0.2.0 模型定义 · 处理器 — 核对 normalization、U+2581 空格元符号、BPE/Unigram 两种后端及 byte_fallback。还原保证依赖规范化和处理配置。字节回退把未覆盖片段拆为 UTF-8 字节，tiktoken 的字节级 BPE 则以字节作为合并底层。

- **同一资料的原文链接** [Peng et al., YaRN: Efficient Context Window Extension of Large Language Models，v3](<https://arxiv.org/html/2309.00071v3>) — — §§3.1–3.4，顺序读 base 重标定、by-parts 频率过渡、YaRN 的注意力温度和 Dynamic NTK。与上节版本化 RoPE 源码中的 _compute_dynamic_ntk_parameters、_compute_yarn_parameters 和 _compute_llama3_parameters 对读，核对插值/外推的 ramp 方向、attention_factor 作用位置与原始窗口字段。对照固定 Q/K 的结果时，把频率变化和幅度变化分开；若 Decode中频率改变，已旋转的历史 K 需要一致的处理策略。

- **编写说明** [算例与证据核对](../../../model-spec.md) — 按当前六个小节排列。论文支持机制、公式和指定实验口径。源码依据所列版本作静态核对。技术文章用于组织讲解。图号用于定位机制和比较条件。正文使用的论文图在图注中标有图号及许可。 位置对照证据 复用第 4–5 小节的 RoFormer、PI、YaRN 和版本化源码。固定 $L_0$、Q/K、mask 和 token 序列，对照 $\Delta\omega_k$ 与 logits，单独切换 YaRN 尺度因子。长度与证据偏移用 RULER 的设计作参照。参考模型的 256K/1M 是设计目标，$L_0$ 用独立的教学假设。 计数口径核对 独立输入表和输出投影共 $2Vd$ 个参数，LM Head 前向对 $m$ 个位置计 $2mVd$ FLOPs。Dense 的 16 层 GQA KV 合计每序列每 token 64 KiB（BF16），GDN 固定状态单列；MoE 的 $2[48(512+64)+12(128)]$ B 为每 token 57 KiB。DSA 使用 $k=\min(S,2048)$ 时，单层主注意力可见对数为 $k(k+1)/2+(S-k)k$，12 个执行索引的层另计全历史评分。 N-gram 核对 每模型 $4\times39{,}062{,}500\times512=80$B 个表元素。BF16/FP8/INT4 的理想表占用分别为 160/80/40 GB，每 token 有效查表为 4096/2048/1024 B，融合投影为 $2\times2048\times6144=25{,}165{,}824$ FLOPs/token。驻留、有效访问与物理传输需分项统计。Engram 的预取和卸载实验复用第 3 小节来源，并单列论文测试条件。 验证边界 以上为公式及源码静态核对。正文阶段的仿真仍采用已确认的两组控制变量与 N-gram 专项；正文以三组 768 行合成工单复算两套词表，分别报告压缩率，并将中文工单映射到 Dense GQA 对数与 KV 容量。真实业务样本上的压缩分布、实际内存流量、服务性能与任务准确率需要对应实验。
