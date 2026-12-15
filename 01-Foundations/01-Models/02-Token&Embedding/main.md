<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 Tokenization 与位置编码 (DONE)

::: {.source-credit}
By: 张麒宁, ZOMI
:::

同样是「苹果」两个字，不同的词表可以把它表示成一个 token，也可以拆成多个 token。切分结果既决定这段文字需要多少个序列位置，也决定模型看到的两处内容相隔多少步。Tokenizer 决定模型以什么粒度观察信息，Embedding 决定如何表示这些信息，位置编码决定顺序和距离如何参与计算。

@fig-representation 从原始文本追到词表 ID 和输入张量。沿图中央从 Tokenizer 进入固定的 Transformer Backbone。绝对位置在投影前加到输入，RoPE 在投影后变换 Q/K，ALiBi 则从旁路加到 Attention Scores。因果掩码单独决定可见范围。

![Tokenizer、Transformer Backbone和位置注入点。为突出数据路径，省略层内归一化与残差连接。](images/representation.png){#fig-representation}

## Token 与分词算法 {#tokenizer-与分词算法}

从「苹果」的字节与 token ID 出发，沿着同一条编码路径理解词表、预切分、合并规则与特殊标记。

### 从 Unicode 字节到 Token ID {#token-是什么}

Token 是 LLM 使用的基本离散表示单元。一个 token 可以是「你好」这样的高频片段、英文后缀 `ing`、空格、标点，或一个字符中的部分字节。词表把这些单元与非负整数 ID 对应起来。连续编号时通常是 $0$ 到 $V-1$，实际编码还可能留空或预留特殊 ID。ID 的大小没有语义顺序，使用同一个 ID 的前提是训练、推理及 Decode采用同一套词表。词、子词和字节的区别可参考 Jurafsky 和 Martin 的教材 [[1]](#ref-1)。

词表如果只收录整词，未登录词、人名和拼写变体可能被统一映射为 `[UNK]`。若将每个字符或字节都单独编码，覆盖范围可以扩大，高频词也仍然要占据多个序列位置。子词方法则让常见组合共享一个 ID，让低频片段用较细的粒度回退。字符词表的覆盖取决于训练与配置，完整的 256 种字节覆盖可避免普通字节片段的 OOV。

Unicode 为字符分配码点。UTF-8 [[2]](#ref-2) 将 Unicode 标量值编码为 1–4 个字节。码点、用户看到的字形、字节、token ID 分别属于不同层。一个字形也可以由多个码点组成，例如基础字母与组合重音。

| 文本 | Unicode 码点 | UTF-8 字节（十六进制） |
| --- | --- | --- |
| `A` | U+0041 | `41` |
| 苹 | U+82F9 | `E8 8B B9` |
| 果 | U+679C | `E6 9E 9C` |
| 😀 | U+1F600 | `F0 9F 98 80` |

用 tiktoken 的公开编码 [[3]](#ref-3) 复算「苹果」，输入始终是同样的六个字节。三套词表给出不同长度和 ID：

| 公开编码 | Token IDs | 长度 |
| --- | --- | ---: |
| `r50k_base` | `164, 233, 117, 162, 252, 250` | 6 |
| `cl100k_base` | `51043, 117, 28873` | 3 |
| `o200k_base` | `32176` | 1 |

单独读取 token 的字节片段时，边界可能落在一个 Unicode 字符中间。应先拼接完整片段，再 Decode UTF-8。

数据阶段用 token 统计语料、打包样本。典型自回归训练用已经出现的 token 预测下一个 token。推理阶段在词表上生成下一个 ID，经过 Decode逐步得到文本。上下文窗口以 token 为单位，所以同样的窗口可以装下长度很不一样的业务内容。模型困惑度也依赖粒度，跨 tokenizer 比较时应同时报告 bits per byte 或任务指标。

### Tokenization 流程

以中英文混排的 `苹果 price=12` 为例，输入可先经过聊天模板拼接角色与控制标记，再按 tokenizer 设置做规范化、预切分和子词编码，最终得到 $x_{1:S}$。规范化可能折叠 Unicode 的兼容等价形式或空格，是否能逐字节还原原文取决于具体配置。预切分提供合并边界，子词模型在边界内选择片段，词表再把片段映射为 ID。输出端将生成的普通 token ID 映射回片段并拼接。位置 ID 来自序列布局，padding、文档打包和增量 Decode都可能影响布局。

沿 @fig-representation 的中心路径读图。蓝色 Tokenizer 输出 $x_{1:S}$，绿色 Token Embedding 才把每个整数映射成连续向量，而底部的 LM Head 将当前隐藏状态投影到词表。沿侧边看三个位置接口：输入处加绝对位置向量、投影后旋转 Q/K、打分时加入位置偏置。另一路 Causal Mask 决定边是否可见。

### BPE 与 Byte-level BPE {#bpe-分词算法}

BPE [[4]](#ref-4) 最初来自文本压缩。子词训练从小单元出发，统计相邻单元，反复合并最高频的一对。久而久之，语料中常见的组合被收进词表，罕见单词也能由较短的片段表示。Sennrich 等人的子词方案使用字符和词尾标记，并按训练语料中各词的频率加权。

以下保留原文的 `aaabdaaabac` 手算。重叠的相邻候选可参与计数，同一轮合并按不重叠位置执行。并列时为本例指定选择。

| 轮次 | 最高频候选 | 结果 |
| --- | --- | --- |
| 1 | `aa`，计数 4，执行两次 | `ZabdZabac`，其中 `Z=aa` |
| 2 | `ab`，计数 2 | `ZYdZYac`，其中 `Y=ab` |
| 3 | `ZY`，计数 2 | `XdXac`，其中 `X=ZY` |

训练产物是词表及有序合并表。编码时复用这张表。例如新输入 `aaabac` 依次变成 `Zabac`、`ZYac`、`Xac`。编码过程使用已学的 merge rank，避免在每条请求上重新学习频率。

Byte-level BPE（BBPE）将基础符号设为字节。以 tiktoken 0.8.0 的实现 [[3]](#ref-3) 为例，正则先对 Unicode 字符串预切分，再将每个片段视为字节数组。片段若已对应单个可合并 token，则直接查 rank。否则在片段内逐步应用字节对合并。因此空白、标点、数字分组与 Unicode 类别的预切分规则会影响序列长度，即使两个实现都称为 BBPE。

### WordPiece 与 Unigram

BERT 的 WordPiece 编码 [[5]](#ref-5) 给定词表，从当前位置选择最长的可匹配前缀，词内续接使用 `##`。例如有 `un`、`##aff`、`##able` 时，`unaffable` 可被拆成这三个片段。任一剩余部分无法匹配时，该实现将整个词返回为 `[UNK]`。早期 WordPiece 的词表增长以 LLM 似然为线索，公开 BERT 编码器验证的是给定词表后的匹配过程。

Unigram [[6]](#ref-6) 从较大的候选词表出发。设输入串 $X$ 的合法切分集合为 $\mathcal S(X)$，切分 $z=(z_1,\ldots,z_m)$ 的概率为 $\prod_j p(z_j)$。训练在当前词表上用 EM 优化 $\sum_X\log\sum_{z\in\mathcal S(X)}\prod_jp(z_j)$，然后按移除片段导致的似然损失剪枝。编码用 Viterbi。设 $\mathcal V$ 为词表，$D(t)$ 为覆盖到位置 $t$ 的最大对数概率，则

$$
\begin{aligned}
D(t)&=\max_{u\in P_t}\{D(u)+\log p(X[u:t])\},\\
P_t&=\{u<t:X[u:t]\in\mathcal V\},\quad D(0)=0.
\end{aligned}
$$

从末尾回溯最优前驱能得到完整切分。BPE 复用合并优先级，WordPiece 选择当前最长匹配，Unigram 优化的是一条完整切分路径。

用三个字符 `abc` 检查这个区别。给定词表包含 `ab`、`a`、`bc`、`c`，并允许相应的起始和续接形式。最长匹配会先取 `ab`，再取 `c`。对同样的候选切分，假设 Unigram 给出 $p(ab)=0.5$、$p(c)=0.01$、$p(a)=0.1$、$p(bc)=0.2$，余下的概率分给其他片段。则 `ab+c` 的路径概率为 0.005，`a+bc` 为 0.02。即使 `ab` 是当前最可能的片段，整条最优路径仍会先选 `a`。在 Viterbi 表里，这个差别体现为终点 $D(3)$ 选择从位置 1 而非位置 2 回溯。

### SentencePiece 与模型输入协议 {#sentencepiece-与工程实现}

SentencePiece [[7]](#ref-7) 可以从原始文本训练 BPE 或 Unigram，也提供规范化、可见空格符 `▁`（U+2581）和 Decode工具。把空格纳入表示后，词边界可以和片段一起编码。启用 byte fallback 时，未覆盖片段才拆成 UTF-8 字节。它与以字节为底层合并单元的 BBPE 有不同的触发条件。

例如空格经规范化后，可以与后续单词合成一个带空格标记的片段。编码器先按词表处理这个片段，只有存在未覆盖字符且启用了回退时，才转为 UTF-8 字节。训练和服务需要共用同一份规范化规则与词表，否则 Decode看似相同的内容也可能映射到不同 ID。

**控制标记与文档边界。** BOS、EOS、PAD 和角色标记属于模型输入输出协议，ID、插入规则和停止行为随词表和运行时而变化。EOS 可以标记文档结束，文档隔离还要由 mask 或打包规则实施。聊天模板 [[8]](#ref-8) 如果已经插入所需的特殊标记，再编码时应避免重复添加。以 `cl100k_base` 的 FIM 标记为例，`<|fim_prefix|>`、`<|fim_suffix|>` 与 `<|fim_middle|>` 可标记前缀、后缀与待生成的中间部分。只有配套训练和输入排列支持这种协议时，模型才会按预期填补中间内容。

可用一个控制符文本复核这条边界：同样的结束标记，模板可能将其作为专用 ID 插入，普通输入则可能被拆成多个词表片段。是否允许用户文本触发控制符由编码器的接口或模板来定义；采样停止还要看推理端配置的停止条件。

## Tokenization 技术演进

缩短Backbone序列可以从固定词表的合并边界入手，也可以让模型根据输入动态分块。

### 固定词表与跨词合并 {#superbpe-与跨词合并}

给定原文的字节数 $U$，可用 $U/S$ 衡量每个 token 平均承载的字节数。增大词表可以收录更多常见组合，同时增加输入 Embedding 和 LM Head 的行数。英语、中文、数字和代码对新增词条的受益程度取决于语料及预切分边界。因此「固定词表预算」和「固定可读上下文」是两种不同的对照条件。

两条路线的区别在于Backbone从哪里得到序列边界。固定词表方案在模型外产生离散 ID，动态分块方案在模型执行中将若干字节映射到连续表示。比较时可固定原文字节数，再分开统计Backbone长度和局部处理开销。

SuperBPE [[9]](#ref-9) 先在空白边界内学习子词，达到转折词表规模后放开空白限制，容许高频跨词片段进入固定词表。例如 `New York` 可以成为一个候选单元。论文按相同词表预算和模型条件报告压缩与任务表现。多语言设计 MUTANT [[10]](#ref-10) 同时考察语料分配、预切分和跨词学习，其结果说明对照应分语言与业务类型报告。

两阶段顺序让词内高频组合优先占用名额，跨词组合再竞争剩余容量。固定词表大小比较同一原文中的 token 数，才能量出放宽边界本身的作用。如果同时扩大词表，节省的Backbone Step 还需与输入表和 LM Head 多出来的行数一起衡量。

### 动态字节分块：BLT 与 H-Net {#动态字节分块-blt}

BLT [[11]](#ref-11) 用小型字节模型估计下一字节分布，以 $H_t=-\sum_b p(b\mid x_{<t})\log p(b\mid x_{<t})$ 表示当前位置的不确定性，并按熵信号分块。@fig-blt-paper 中的 Local Encoder 将字节组织成 patch 表示，Latent Transformer 按 patch 更新全局历史，Local Decoder 仍按字节预测。拉长平均 patch 能减少Backbone Step ，局部编 Decode和熵模型的工作量仍需单独计入。

从图底部的熵曲线向上看，Local Encoder 上方的黄色字节格被括入若干组；连线收拢到少量 patch 之后，才进入中央蓝色的 Latent Transformer。上半部的连线重新展开到字节格，所以减少的是全局Backbone处理的单元，输出仍然逐字节预测。两条路径的 Step 要分别计算。

![BLT 的字节局部模块与 patch 级Backbone。Pagnoni 等，论文图 2，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/blt-paper.png){#fig-blt-paper}

H-Net [[12]](#ref-12) 将边界学习纳入端到端训练。路由器比较相邻编码表示，使用 $p_t=(1-\cos(q_t,k_{t-1}))/2$ 估计边界概率。@fig-hnet-paper 右下的 Routing Module 与 Downsampler 决定送入Backbone的向量，右上的 Smoothing Module 与 Upsampler 将Backbone输出恢复到输入分辨率。用这张图比较 BLT 时，应先看边界信号来自哪里，再看局部和全局分别更新什么状态。

看右下的 Downsampler，$b_t=1$ 的位置将编码向量留下，其他位置不新增一个Backbone输入。Backbone算完以后，右上的 Smoothing Module 按边界置信度平滑表示，Upsampler 将其分配回更细的序列。BLT 用预测熵触发分组，H-Net 用学到的隐藏表示决定是否更新Backbone；即使平均压缩率相同，也可能在输入的不同位置分配计算。

![H-Net 的分块、降采样、平滑与上采样。Hwang 等，论文图 1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/hnet-paper.png){#fig-hnet-paper}

## Embedding 与 N-gram

从单个 token ID 的查表扩展到局部后缀的条件查表，可以在原有序列位置上引入组合信息。

### Token Embedding

得到 token ID 后，从 $E\in\mathbb R^{V\times d}$ 提取第 $x_t$ 行，得到 $h_t^{(0)}=E[x_t]$。一条长度为 $S$ 的序列得到 $[S,d]$ 张量。输出端以 $W_{\rm out}h_t$ 得到 $V$ 个 logits，它是矩阵投影。输入输出权重可以绑定 [[13]](#ref-13)，两套 LLMSys 参考模型使用独立表和投影。在固定词表与输入位置的条件下，仍可用局部 token 组合丰富表示。

同一个 token ID 总是查到同一行。若两个位置出现相同的 token，普通 Embedding 在首个 block 前给出同一个内容初值，周边 token 要靠后续计算才能影响它们。下一小节的 N-gram 分支把部分上下文区别提前到查表，同时沿用原来的 token 数和位置。

### N-gram Embedding

@fig-ngram 以第四个 token 为例。从 $x_4$ 取普通 Embedding，经第一个 block 计算。并行从 $(x_3,x_4)$、$(x_2,x_3,x_4)$ 取两个因果后缀，各按两张表做确定性哈希查找。序列起始处用 sentinel 补齐。设 $g_{n,t}=x_{t-n+1:t}$，$H_{n,r}$ 是对应表的行索引函数，则参考模型在第 2 个 block 入口计算

$$
\begin{aligned}
m_t&=\mathop{\Vert}_{n\in\{2,3\},\,r\in\{1,2\}}E_{n,r}[H_{n,r}(g_{n,t})],\\
\widetilde h_t^{(1)}&=h_t^{(1)}+m_tW.
\end{aligned}
$$

其中 $m_t\in\mathbb R^{2048}$，$W\in\mathbb R^{2048\times6144}$。箭头在加号处汇合，之后仍是原来的 token 位置。查表维度、token 数和Backbone层数分别决定不同的资源项。哈希碰撞会共享同一行，访问局部性取决于输入分布和哈希。

读图时分别跟踪左侧的蓝色Backbone和右侧的两条哈希支路。每组各取 $2\times512$ 维，两组在 Concat 合并为 2048 维。右侧投影后才与 Block 1 输出同宽并相加。扩大每张表的行数会增加驻留容量；保持取行数和行宽时，一次查表的有效字节数保持不变。

![LLMSys 的普通 Embedding、四表 N-gram 查找及 Block 2 输入。](images/ngram.png){#fig-ngram}

### 条件记忆与 Engram

Engram [[14]](#ref-14) 将确定性寻址与上下文融合拆成两条路径。@fig-engram-paper 左侧Backbone从 Vocab Embedding 进入 Transformer Block，并在指定层依次执行 Engram、Attention 和 MoE；右侧从规范化 ID 构造因果后缀，经多头哈希取向量，再由当前 hidden state 控制门控，最后通过轻量卷积融合。查表地址可由输入 ID 提前计算，门控权重到达当前层后才能求出。这个依赖关系决定了何时能预取、何时必须等Backbone。论文的 Engram-27B 把模块放在第 2 层和第 15 层，使用 2-gram 和 3-gram；上方 LLMSys 算例则用投影后相加刻画简化的融合路径。

盯住图右侧的两条依赖：N-gram 查到的向量进入 Linear 分支，Input Hidden 则进入 Scaled Dot Product。两个位置如果具有相同的后缀，可以查到同一组行，但隐藏状态不同会改变注入权重。也因此，可以预取表行，融合却要等Backbone产生当前隐藏状态。

![DeepSeek Engram Backbone与条件记忆模块。Cheng 等，论文图 1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/engram-paper.png){#fig-engram-paper}

@fig-engram-system 展开了上一图省略的搬运。看左侧训练分面，Embedding Table 分片放在不同 GPU，本 rank 先算出查表行，再用 All-to-All 取得其他 rank 持有的行。反向传播还要把相应的梯度送回表的持有方。右侧推理分面改用 Host 侧查表和提前搬运：前一层运行期间，确定性地址已可用于预取；到达 Engram 模块时，设备仍需要等待输入行和当前隐藏状态两者到齐。

![Engram 的训练分片通信与推理预取。Cheng 等，论文图 2，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/engram-system-paper.png){#fig-engram-system}

工程上可把从发出查表到向量可在设备消费的时间记为 $T_{\mathrm{fetch}}$，把发起查表后、进入融合前可重叠的计算窗口记为 $T_{\mathrm{overlap}}$。在单请求、单依赖点的简化模型里，暴露的等待约为 $\max(0,T_{\mathrm{fetch}}-T_{\mathrm{overlap}})$。例如查表和传输总共占 120 µs、重叠窗口为 80 µs，融合点仍暴露约 40 µs；这些是教学输入。并发服务还要考虑队列、重复行与带宽竞争，论文路径有能力隐藏延迟的前提是预取窗口足够且链路供给稳定。

### 从 Qwen3.8-Flash-Next 到 Qwen4-Max

Qwen3 系列中，Qwen3.8-Flash-Next [[15]](#ref-15) 的公开型号使用 48 层，每四层由三层 Gated DeltaNet 和一层 Qwen Sparse Attention 组成。模型卡披露额外约 51B N-gram 参数，使用 bigram、trigram，在 Layer 2 注入。技术报告说明，多头哈希确定查表地址，上下文门控将向量注入 residual stream。将模块置于第 2 层，可以用第 1 层计算覆盖一部分 Host Prefetch。其固定总参数消融还显示，增大 N-gram 表而减少 MoE 专家时，预训练损失和下游任务表现的最优点可以不同。

Qwen4-Max [[16]](#ref-16) 的官方架构说明继续把 N-gram 放在 Layer 2，并列披露 2.4T Backbone、71B 每 token 激活参数和额外 328B N-gram 参数。@fig-qwen-ngram 将两款型号共同披露的模块位置画在同一条Backbone上，表容量分别标注。Qwen4-Max 的哈希槽数、门控细节和内存放置在所引发布说明中没有细化，从 Flash-Next 已公开的实现推到旗舰型号需要更多证据。

图中右侧先执行 Token Embedding 和 Layer 1，左侧查表在 Layer 2 接入。这个依赖顺序为 Flash-Next 的 Host Prefetch 提供了与首层计算重叠的时间。图上的 51B 和 328B 是表的参数容量，估算每 token 的成本还需要查行数、行宽、表的放置与实际传输条件。

![Qwen3.8-Flash-Next 与 Qwen4-Max 的 N-gram 注入位置。示意首个四层单元，容量来自各型号公开资料。](images/qwen-ngram.png){#fig-qwen-ngram}

## 位置编码与 RoPE {#位置编码基本原理}

先区分进入注意力的内容、位置和可见性，再用同一个打分公式推导 RoPE 的相对位置性质。

### 序列顺序与位置表示

Embedding 给每个 token 生成内容向量。无位置注入、无 mask 的自注意力对输入置换等变；因果 mask 通过可见前缀引入顺序结构。绝对位置可以在形成 Q/K 前加进输入表示，其他机制随后作用于 Q/K 或分数。令 $a$ 为 head 的 Q/K 维度，$l,h$ 为层与头，统一写成

$$
\begin{aligned}
\ell_{ij}^{(l,h)}
&=\frac{(T_iq_i)^\top(T_jk_j)}{\sqrt a}+b_{ij}+M_{ij},\\
M_{ij}&=\begin{cases}0,& j\text{ 可见},\\-\infty,&\text{其余}.\end{cases}
\end{aligned}
$$

$T$ 表示 Q/K 的位置变换，$b$ 表示位置偏置，式中省略二者的层、头上标。$M$ 表示可见性。若采用绝对位置向量，公式中的 $q_i,k_j$ 已经从融合了位置的输入投影而来。

例如最后一个 query 同时看到两个相同的 key。如果掩码都允许访问，该层也没有额外的位置变换和偏置，则两条边的分数相同。因果掩码决定边能否存在；位置信号让已存在的边具有不同的距离响应。前层累积的上下文也可能让同一词的两个 key 不同。

### 绝对位置编码

绝对编码在位置 $i$ 将 $p_i$ 加到 Embedding 上。$p_i$ 可从可学习位置表读取，也可用 Transformer 的正弦编码 [[17]](#ref-17) 生成：

$$
\begin{aligned}
p_{i,2k}&=\sin(i\,10000^{-2k/d}),\\
p_{i,2k+1}&=\cos(i\,10000^{-2k/d}).
\end{aligned}
$$

同一频率下，位置增加固定偏移对应一个线性变换。可学习表可以为不同位置拟合自由参数，超出表边界时需要明确的扩展策略；正弦函数能直接在新位置求值，任务质量仍需评估。

### 相对位置偏置与 ALiBi {#相对位置编码}

相对位置方法对距离 $j-i$ 编码。Shaw 等人 [[18]](#ref-18) 将裁剪后的相对距离映射到向量，修改注意力分数和聚合。T5 [[19]](#ref-19) 按相对距离分桶，近距细分、远距用较宽的桶，再把逐头标量偏置加到 logits。分桶共享了参数，也合并了部分远距差别。

ALiBi [[20]](#ref-20) 对每个头使用固定正斜率 $m_h$，在因果可见区域加入 $b_{ij}=-m_h(i-j)$。例如两个 key 的内容分数相同，距离相差 4 个 token；当 $m_h=1/4$ 时，远处 key 与近处 key 的 softmax 权重之比为 $e^{-1}\approx0.368$。斜率较小的头衰减更缓。偏置随距离线性变化，长度泛化表现还取决于模型、训练和任务。

### RoPE 的二维旋转与相对位置 {#旋转位置编码-rope}

RoPE [[21]](#ref-21) 在 Q/K 投影之后给每一对特征施加旋转。只看一个二维子空间，记 $R(\phi)$ 为逆时针转过 $\phi$ 的矩阵。位置 $p$ 对这个子空间使用角度 $p\omega$，其中 $\omega$ 是每前进一步增加的角度。

$$
R(\phi)\begin{bmatrix}u\\v\end{bmatrix}
=\begin{bmatrix}
u\cos\phi-v\sin\phi\\
u\sin\phi+v\cos\phi
\end{bmatrix}.
$$

旋转保持向量长度。令两个未旋转向量都是 $(1,0)^\top$，每个位置转 $30^\circ$，query 在 $i=5$，key 在 $j=1$。旋转后的方向是 $150^\circ$ 和 $30^\circ$，点积为 $\cos(-120^\circ)=-0.5$。将二者平移到 $i=6,j=2$ 后，方向变为 $180^\circ$ 和 $60^\circ$，点积仍为 $-0.5$。这两组位置都满足 $j\le i$，可直接进入因果注意力的打分。

现在允许 $q,k$ 原本指向不同方向。把两支已旋转的向量一起转回 $-i\omega$，夹角、长度和点积保持不变。此时 query 恢复为 $q$，key 的额外转角剩下 $(j-i)\omega$。利用 $R(\phi)^\top=R(-\phi)$ 与同一平面的旋转可相加，得到

$$
\begin{aligned}
[R(i\omega)q]^\top[R(j\omega)k]
&=q^\top R(-i\omega)R(j\omega)k\\
&=q^\top R((j-i)\omega)k.
\end{aligned}
$$

这个恒等式约束固定 $q,k$ 时的位置因子。换一段上下文，投影出的 Q/K 也可能变。为了看初始向量如何与位置一起决定分数，从左到右读 Barbero 等 [[22]](#ref-22) 的 @fig-rope-head。左图的 key 原本同向，query 与 key 初始方向相差一步。中图在相对坐标中将历史 key 转过相应 Step ，$i-1$ 的 key 恰好与 $q_i$ 同向。右图的亮带因此偏离主对角线，表示不同的 query 都偏好各自的前一个 token。这是单频子空间的构造，实际模型还会叠加其他频率和内容。

![从单频旋转到上一位置注意力头。Barbero 等，论文图 1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/rope-head-paper.png){#fig-rope-head}

用本文的符号复算这个机制。令未旋转的 query 是单位向量 $\psi$，所有 key 都是 $R(\omega)\psi$，相对打分就是 $\cos((j-i+1)\omega)$。取 $\omega=30^\circ$，可见候选 $j=i,i-1,i-2$ 的点积依次为 $\sqrt3/2,1,\sqrt3/2$。因而 $j=i-1$ 排首位。如果把内容初始角调成零，最大项会移回 $j=i$。位置旋转给了模型学习这两类偏好的自由度。

### 多维旋转与频率分布

一个频率只给出周期性的角度。为了让同一个位置差产生多种响应，RoPE 将 $d_r$ 个特征分成 $d_r/2$ 个二维子空间。看 Gopalakrishnan 等 [[23]](#ref-23) 的 @fig-rope-pairs 左半部分。橙色箭头把 Query 的两个特征合成一对坐标，黑箭头是原向量，绿色弧表示内容的初始角，蓝色弧表示位置 $t$ 增加的旋转角 $t\theta_c$。三对坐标分别用不同的频率。右半部分是该论文提出的 PoPE，图文以下沿用左侧的标准 RoPE。

![Query 的二维特征配对、内容相位与位置旋转。Gopalakrishnan 等，论文图 1，左为 RoPE，右为 PoPE，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/rope-pairs-paper.png){#fig-rope-pairs}

令 $\nu$ 为频率对索引，$\theta$ 为 base。第 $\nu$ 对在位置差 $\Delta=j-i$ 上的角频率、波长与相位为

$$
\omega_\nu=\theta^{-2\nu/d_r},\quad
\lambda_\nu=2\pi/\omega_\nu,\quad
\phi_\nu=\Delta\omega_\nu.
$$

设 $\rho_{q,\nu},\rho_{k,\nu}$ 为某一对 Q/K 的模长，$\alpha_{q,\nu},\alpha_{k,\nu}$ 为初始角。全维旋转时，一个可见 query–key 对在额外偏置之前的分数为

$$
\begin{aligned}
\ell_{ij}&=\frac{1}{\sqrt{d_r}}
\sum_{\nu=0}^{d_r/2-1}\rho_{q,\nu}\rho_{k,\nu}\cos\beta_\nu,\\
\beta_\nu&=\Delta\omega_\nu+\alpha_{k,\nu}-\alpha_{q,\nu}.
\end{aligned}
$$

式中的每一项都是两个旋转后向量的模长积乘夹角余弦。模长积决定该频率对能对总分数贡献多少，初始角与位置相位一起决定贡献的符号和大小。取两个教学频率 $\pi/2$ 与 $\pi/8$，两个子空间的 Q/K 都为 $(1,0)$。在 $\Delta=-4$ 时，高频分量已完成一整圈，点积回到 1；低频分量只转四分之一圈，点积为 0。两对合起来仍能与 $\Delta=0$ 的总点积 2 区分。若低频对的模长很小，这种可区分性也会减弱。

这正是 RoPE 与 ALiBi 的差别。ALiBi 对等内容分数给出固定的距离惩罚，RoPE 的各项可以增强、抵消和振荡。FoPE [[24]](#ref-24) 进一步分析了频率混合与训练窗口内不足一圈的分量。后文的交互曲线只取一个二维对，完整注意力还要经过跨频率求和、其他可见 key 的归一化及内容变化。

### Partial RoPE 与跨层位置策略 {#partial-rope}

设每头宽度 $a$，只旋转其中的 $d_r$ 个维度，则 $T_i=\operatorname{diag}(R_i,I_{a-d_r})$。分数点积由旋转部分与直连部分相加。LLMSys Dense 的 Gated GQA 使用 $a=256,d_r=64$。MoE 的 DSA 主注意力将 64 维 RoPE 分量与非位置分量区分处理，驻留状态按潜空间布局计量。

@fig-rope-layout 每行是一层，横向色块表示该层旋转的特征范围。Partial RoPE 在同一层切分维度，Hybrid RoPE 在不同网络层间切换位置策略。NoPE 层可用 $T=I$ 并省去额外位置偏置，仍保留可见性和前层输入。Llama 4 iRoPE [[25]](#ref-25) 交错使用 RoPE 和无显式旋转的 Attention 层，具体实现还伴随注意力范围或温度调节。理解效果时需同时比较这些配置。以左图和中图为例，在相同的 Q/K 宽度下，Partial RoPE 多出一条恒等直连路径。若两个位置的旋转维特征点积恰好抵消，直连的内容分数仍然可以传到 softmax。右图调整的是层间分工，同一向量在 NoPE 层直连，进入下一旋转层时再按该层的规则编码。

![完整旋转、部分旋转与跨层混用。图中层数与维度比例供示意。](images/rope-layout.png){#fig-rope-layout}

### RoPE 的执行过程

**Prefill.** 在 Transformers 的 Llama 实现 [[26]](#ref-26) 中，位置 ID 乘 inverse frequency 得到角度，再生成 cos/sin，广播到 Q/K 的 head 轴。把一对 $(u,v)$ 换成 $(-v,u)$，就可以用 $x\odot\cos\phi+\operatorname{rotate\_half}(x)\odot\sin\phi$ 实现上面的二维乘法。实际内核做逐元素乘加。半维配对和相邻配对可以表示同一数学变换，但必须与投影权重和 cos/sin 的排列约定一致。

以两个频率对为例，相邻布局 $[u_0,v_0,u_1,v_1]$ 的旋转辅助量为 $[-v_0,u_0,-v_1,u_1]$，而半维布局 $[u_0,u_1,v_0,v_1]$ 的辅助量为 $[-v_0,-v_1,u_0,u_1]$。两种布局需要不同的 cos/sin 广播排列：前者按频率重复相邻元素，后者把频率表拷到两半。这样看实现时，可以直接检查一对特征究竟与哪个频率相乘，避免把配对差异误判为数学方法不同。

**Decode.** 对追加位置 $t$，只需按同一规则旋转新 $q_t,k_t$。该实现常用的路径把旋转后的 $k_t$ 与原来的 $v_t$ 写入 KV Cache。读取历史 key 时，其原位置相位已写进向量。缓存物理槽位负责定位条目，位置 ID 负责算相位；存在 padding 或前缀复用时，两者可以具有不同的编号。

**频率动态改变。** 历史位置 $j$ 若以 $\omega_{\rm old}$ 写入，新 query 却以 $\omega_{\rm new}$ 旋转，则相对角是 $j\omega_{\rm old}-t\omega_{\rm new}$。只有频率一致时才能合并成 $(j-t)\omega_{\rm new}$。请求内固定频率可以直接复用历史 key。若方案必须换频率，需要保留旋转前的 K 并按需旋转，或把已缓存的 K 转换后重写，代价分别落在读取计算或缓存读写上。

## 长上下文与位置扩展

扩窗改变的是模型接触的坐标和相位分布，实际可用长度还要用任务验证。

### 从直接外推到位置插值 {#position-interpolation}

设训练窗口为 $L_0$。直接增大位置索引，会让一些频带进入训练时少见的相位组合。比较扩窗方法时，可以先问它改变的是位置索引、各频带的频率，还是不同 Attention Head 的配比。Partial RoPE 和 iRoPE 另行决定旋转覆盖哪些维度或哪些层。

以 $L_0=8192$、$\omega_\nu\approx3.536\times10^{-4}$ 为例，训练窗口内该频带的相位差幅度最多约 2.90 rad。直接扩到八倍，幅度约 23.17 rad。一个子空间中的某些角度可以因周期性重复，而多个频带联合呈现的相位组合仍可能超出训练经验。

位置插值 PI [[27]](#ref-27) 用 $p/s$ 替代 $p$，将更长的坐标范围压回训练窗口。等价地，$\omega'_k=\omega_k/s$、$\lambda'_k=s\lambda_k$。相邻位置的相位间隔也缩至原来的 $1/s$，可从较慢的曲线直接看出。原论文的扩窗能力有相应训练与评测条件。

@fig-pi-paper 用原训练窗口、直接外推和位置插值三个面板对照坐标变化。看下方面板：输入 token 仍排在各自的原有序列位置，传给 RoPE 的坐标按比例压缩。

图上方右半的红点落在训练坐标区间之外，下图绿色点进入原区间后，点间距变密。交互面板用同一个思路比较不同扩窗倍率：在选定频率对上，点间距缩小就对应余弦曲线的波长变长；所有频率对在 PI 下使用同一缩放比。

![原训练窗口、直接外推与 Position Interpolation。Chen 等，论文图 1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/pi-paper.png){#fig-pi-paper}

互动算例默认选择 $\theta=8\times10^6,d_r=64,k=16,s=8$，两条主曲线是固定单位 Q/K 下的 $\cos(\Delta\omega_k)$ 和 $\cos(\Delta\omega_k/s)$。频率从约 $3.536\times10^{-4}$ 降到 $4.419\times10^{-5}$ rad/token，波长从约 $17{,}771.5$ 增至 $142{,}172.3$ token。曲线上移动距离游标，同时观察相位向量及全频段缩放线。切换局部或扩展观察范围时，横轴范围会改变；频带的缩放关系保持可读。

::: {.content-visible when-format="html"}
<iframe title="RoPE 频率和位置插值交互算例" src="images/rope-lab.html" style="width:100%;height:940px;border:0;display:block" loading="lazy" onload="this.style.height=this.contentDocument.documentElement.scrollHeight+'px';new this.contentWindow.ResizeObserver(()=>this.style.height=this.contentDocument.body.offsetHeight+'px').observe(this.contentDocument.body)"></iframe>

[独立打开 RoPE 频率实验](images/rope-lab.html)
:::

### 从 NTK-aware 到 YaRN 分频缩放 {#ntk-aware-scaling}

NTK-aware scaling [[28]](#ref-28) 通过提高 base 改变频率分布。一种静态写法取 $\theta'=\theta s^{d_r/(d_r-2)}$，则第 $k$ 对的缩放比为 $s^{-2k/(d_r-2)}$。在 $d_r>2$ 时，最高频 $k=0$ 保持原频率，最低频 $k=d_r/2-1$ 缩至 $1/s$。Dynamic NTK 还根据当前长度调整比例，边界处的 KV Cache 一致性是实现需检验的条件。

在 $s=8$、$d_r=64$、$\nu=16$ 时，静态 NTK-aware 将该频率缩到约 $8^{-32/62}\approx0.342$，PI 的比值是 $0.125$。两者在最低频都缩到 $1/8$，最高频的行为则完全不同。这个中间频带的算例可以和下节 YaRN 的逐段保留策略直接比较。

**YaRN 的两个调节量。** YaRN [[28]](#ref-28) 以训练窗口内的转数 $r_k=L_0\omega_k/(2\pi)$ 判断频带。转数很低的频带更接近统一插值，转数很高的频带保留原频率。设 $\alpha<\beta$ 为过渡阈值，论文的表达可写成

$$
\begin{aligned}
\gamma_k&=\operatorname{clip}\left(\frac{r_k-\alpha}{\beta-\alpha},0,1\right),\\
\omega'_k&=(1-\gamma_k)\frac{\omega_k}{s}+\gamma_k\omega_k.
\end{aligned}
$$

常用教学阈值为 $\alpha=1,\beta=32$。另用温度 $t$ 将注意力点积除以 $t$；在全部 Q/K 维度都旋转时，两侧旋转向量各乘 $1/\sqrt t$ 有同样的效果。部分旋转或带额外偏置时应分开注明缩放位置。上面的算例采用论文的转数 ramp，框架版本可能在索引空间构造 ramp，使用具体模型时以对应源代码为准。

拆开看频率与幅度两个变化。上一节的 PI 把所有频率乘 $1/s$。YaRN 在低转数端保留这条规则，高转数端令比值回到 1，中间带在两者之间过渡。以 $s=8$、训练窗口内转数 $r=16.5$ 的频率对为例，$\gamma=0.5$，所以 $\omega'/\omega=0.5625$。打开仿真中的温度开关，改变的是已经计算出的打分幅度，曲线的零点和周期仍由 $\omega'$ 决定。

@fig-yarn-temperature 给出了独立于上面机制仿真的论文测量。固定 $s=8$ 后，横轴扫描 Q/K 的幅度乘数 $1/\sqrt{t}$，纵轴记录 LLaMA 7B 在 16K-token RedPajama 文档上的困惑度，阴影是一倍标准差。论文附录与图内标题的样本数分别标为 896 和 56，本文据此只比较曲线形状。均值曲线在有限区间内下降，过度放大则重新上升，因此温度需要校准。论文给出的约 1.208 是这套标定公式的值；在全维旋转条件下，两侧各乘 1.208，对未加偏置的 QK 点积约是 1.46 倍。这张图支持对温度的分析，任务质量还需单独测量。

![固定扩窗倍率时的 YaRN 温度消融。Peng 等，论文图 4，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。](images/yarn-temperature-paper.png){#fig-yarn-temperature}

### 非均匀与自适应位置扩展

Llama 3.1 的频带缩放 [[29]](#ref-29) 对长波长、短波长和中间带采用不同规则。LongRoPE [[30]](#ref-30) 搜索逐频带的比例与起始位置处理，再分阶段扩窗；LongRoPE2 [[31]](#ref-31) 用合成远距依赖上的困惑度引导搜索，并混合长短窗口训练。

前一类主要在同一头内部改变各频段。Head-wise Scaling 增加了注意力头这一轴，Ms-PoE [[32]](#ref-32) 在 Prefill 为不同头分配位置缩放比，Decode 沿用原比率。AdaRoPE [[33]](#ref-33) 同时研究逐头旋转频率和长度相关的逐头温度。上述研究分别改变位置、频率或分数尺度，比较质量时还要记录训练状态和任务。

### 有效上下文

训练窗口说明参数曾适应的长度，服务配置窗口说明请求可被接纳的上限，系统可承载窗口受算力、内存与工作负载约束，有效上下文则由任务和质量阈值决定。RULER [[34]](#ref-34) 扫描输入长度，并区分检索、变量追踪、聚合与问答。一次 needle 检索通过只能证明相应设置下的能力。评测扩窗还应改变证据位置、干扰项和跳数，记录短窗口回归，再报告所选阈值下的最长通过点。

例如在 8K、32K、128K 的多文档问答中使用同一道题，把两条关键证据分别放在相邻段落或开头与中部。固定模板、样本和评分规则，再按上下文长度与证据位置分别汇报正确率。服务能够承载的最长请求可单列，一个长度点上的成功检索也不能替代跨位置、跨任务的得分。

判定有效窗口时应事先定义聚合规则。假设业务要求任一证据位置组的正确率均至少为 90%。若 32K 的组均通过，128K 的首尾组通过、中央组只有 78%，可以报告「在给定采样点与阈值下，已验证到 32K」，并在两点之间继续扫长度。把三个位置组做平均，可能掩盖中部证据失效；把失败样本按取证、关联和生成拆开，才能判断改动应落到扩窗策略还是其他环节。

## LLMSys 模型负载分析

固定原文和冻结模型配置，分别计算 token 数、词表、查表和上下文对计算与驻留的影响。

```{=html}
<style>
.tokenpos-metrics table { width: 100%; table-layout: fixed; }
.tokenpos-metrics th:first-child, .tokenpos-metrics td:first-child { width: 46%; }
.tokenpos-metrics td, .tokenpos-metrics th { white-space: normal; overflow-wrap: anywhere; }
@media (max-width: 520px) {
  .tokenpos-metrics td, .tokenpos-metrics th { padding: .35rem .30rem; font-size: .83rem; }
}
</style>
```

### 固定原文的 Tokenization 对照

选择长文问答与日志排障时，应先固定原始 UTF-8 文本、需要回查的证据片段和模板开销，再记录 $U,S,\Delta$。$U$ 是原文字节数，$S$ 是 token 数，$\Delta$ 是两个证据的 token 位置差。比较质量可以固定同一题和原文，比较计算可增加固定 $S$ 的控制组。跨 tokenizer 的困惑度受 token 粒度影响，常用可比口径为总负对数似然除以原文字节数再换算成 bit。

交互算例的第一张图用三条自造短样本复算切分和两个证据起始位置。用 tiktoken 0.8.0 的预切分规则与公开 rank 文件复算普通文本，词表文件按源码中的 SHA-256 校验；从累计字节长度确定证据起始字节落在哪个 token。表格与图使用同一份边界数据。比对显示，缩短的 token 序列和缩短的证据间距也可以有不同幅度。

两列编码的读数格式为「token 数 / 证据间距」。

::: {.tokenpos-metrics}

| 样本（字节） | cl100k | o200k |
| --- | ---: | ---: |
| 中文问答（81） | 27 / 18 | 23 / 16 |
| 英文问答（74） | 14 / 10 | 13 / 9 |
| JSON 日志（71） | 19 / 12 | 19 / 12 |

:::

为了检验多行输入是否仍有同样的压缩比例，再用同一套词表对三个 768 行的合成工单分别编码。每个工单保留原文，改变编号和重试次数，行之间使用 LF。样例中的中文、英文和 JSON 分别缩短 8.33%、4.55% 和 0%，因此容量估算需要按业务类型分桶。

::: {.tokenpos-metrics}

| 工单（原文字节） | cl100k | o200k |
| --- | ---: | ---: |
| 中文（59,027） | 18,432 | 16,896 |
| 英文（77,459） | 16,896 | 16,128 |
| JSON（41,363） | 13,056 | 13,056 |

:::

::: {.callout-note collapse="true" title="复算输入"}

使用 tiktoken 0.8.0。编码文件的预期 SHA-256 由该版本的编码定义提供。以下样本用于检验算法和负载映射，重复模板的比例受构造方式影响。

```python
import tiktoken

templates = (
    "记录{i}：网关超时，已重试{r}次。检查上游服务与连接池。",
    "Incident {i}: the gateway timed out after {r} retries. Check the upstream service and connection pool.",
    '{{"id":{i},"service":"gateway","retry":{r},"status":504}}',
)
encodings = [tiktoken.get_encoding(name)
             for name in ("cl100k_base", "o200k_base")]

for template in templates:
    text = "\n".join(template.format(i=i, r=i % 4 + 1)
                     for i in range(1, 769))
    print(len(text.encode("utf-8")),
          *[len(enc.encode_ordinary(text)) for enc in encodings])
```
:::

以中文工单为例，将实算的 $18{,}432\rightarrow16{,}896$ 个 token 代入后文公式。Dense 的 BF16 GQA KV 从 1.125 GiB 降至约 1.031 GiB，每层因果对数约降 16%；固定的 GDN 状态单列。下文另用 $32{,}768\rightarrow24{,}576$ 的教学假设放大趋势，展示不同架构的敏感性。

### 词表容量与序列压缩

[LLMSys V1.2 模型规范](../../../model-spec.md) 中两模型 $d=6144$，Dense 与 MoE 的 $V$ 分别为 248320 和 131072。独立的输入表和 LM Head 共 $2Vd$ 个参数，BF16 下约为 5.68 GiB 和 3.00 GiB。两张矩阵的权重若绑定，驻留容量会变，但每个实际输出位置仍要做 logits 投影。

设基线与对照分别使用 $m_0,m_1$ 个 logits 位置和词表大小 $V_0,V_1$，LM Head 工作量分别为 $2dm_0V_0$ 与 $2dm_1V_1$。当 $S$ 降 25% 且训练阶段在每个位置求 logits 时，$m_1/m_0=0.75$，单看 LM Head 的持平条件为 $V_1/V_0=4/3$。如果 Prefill 只计算最后位置，$m_0=m_1=1$，增大词表会直接增加该项工作量。整体取舍还应加上Backbone计算节省。交互算例可切换这两种 logits 范围，观察词表预算相同变化下的不同结果。

### N-gram 计算与访存

每模型标配四张 $39{,}062{,}500\times512$ 的表，共 800 亿元素。每 token 读取四行，拼接 2048 个元素。BF16、FP8 和 INT4 的理想表容量分别为 160、80 和 40 GB，每 token 有效负载为 4096、2048 和 1024 B，均省略量化元数据。投影工作量为 $2\cdot2048\cdot6144=25{,}165{,}824$ FLOPs/token。

在 BF16 示例里，单请求从 32K 缩至 24K 时，有效查表从 128 MiB 降至 96 MiB，表容量仍为 160 GB。若 $h$ 表示可由设备热点缓存供应的有效字节比例，理想 Host 供给的有效负载为 $(1-h)S\cdot4096$ B，设备热点分支为 $hS\cdot4096$ B。实际内存与链路流量还受 cache line、重复行、批处理和传输放大影响。算例的图同时显示两条供给路径，比例变化只表示有效负载条件。

### 固定序列的位置映射对照

先把短样本的切分差异传到位置映射。中文问答的证据间距从 18 变为 16。对前面同一个 $k=16$、$\theta=8\times10^6$ 的频率对，原始 RoPE 的相位差由约 0.00636 降至 0.00566 rad。选定任一序列后，再固定其 Q/K、mask、证据位置和训练窗口来比较原始 RoPE、PI 与 YaRN。例如对 $\Delta=16$ 应用 $8\times$ PI，所得相位差约为 0.000707 rad。这两个步骤分别改变位置差和位置映射，算例中的相位只反映某个二维子空间。启用 YaRN 温度开关可将幅度变化与波形相位变化分开。

相同序列长度与 cache 布局下，改变相位映射不会改变 KV 项数。若变更请求中途的位置规则，执行上还要考虑前述历史 K 的重用条件。实际业务的 $L_0$ 由模型训练记录确定，参考模型的 256K/1M 仅表示设计目标。

### 长上下文计算与状态容量

Dense 有 16 层 Gated GQA 和 48 层 GDN。GQA 每层的可见因果对数为 $S(S+1)/2$，全模型 GQA 的 BF16 KV 随 $S$ 按 64 KiB/token 增长。GDN 递归和卷积状态按每序列固定容量约 0.192 GiB 计。MoE 的 48 层 DSA 在每个 query 上最多选 2048 个主注意力条目。设 $k=\min(S,2048)$，每层主注意力对数为 $k(k+1)/2+(S-k)k$。执行索引的 12 层仍需对各 query 的可见历史评分，合计 $12S(S+1)/2$ 个评分条目。每个 GQA 对的 QK 与权重聚合约为 $4\cdot32\cdot256$ FLOPs。DSA 主注意力若按展开后的 Q/K/V 计算，每对约 $2\cdot64\cdot(128+64+128)$ FLOPs；索引每个可见历史条目约 $2\cdot32\cdot128$ FLOPs。以上分别省略 softmax、Top-k 和投影，使用吸收投影的潜空间内核时需按实际张量重算。每 token 驻留 57 KiB BF16 状态，包含所有原始 token 的潜空间主 KV 和 12 份索引 key。

::: {.tokenpos-metrics}

| 指标（单序列） | 32K | 24K |
| --- | ---: | ---: |
| Dense：每层 GQA 对数 | 537 M | 302 M |
| Dense：总逻辑缓存 | 2.192 GiB | 1.692 GiB |
| MoE：每层主注意力对数 | 65.01 M | 48.24 M |
| MoE：总逻辑缓存 | 1.781 GiB | 1.336 GiB |

:::

表中 M 表示百万，交互算例提供逐对计数的完整读数。Dense 的 GQA 对数约降 44%，含固定 GDN 状态的总逻辑缓存约降 23%。MoE 主注意力的对数约降 26%，总逻辑缓存降 25%；索引器的全历史评分条目仍按相应的因果三角增长。将这些变化用于容量规划时，须分别查看Backbone、查表和缓存这几项。

模型负载算例提供 Dense/MoE 切换、Batch、序列压缩率、词表增量和查表精度等输入。观察序列图中的可见范围、曲线上的 2048 饱和点、固定状态和随序列增长的分量。它计算选定算子与状态的工作量和逻辑容量，整模型延迟、HBM 流量及吞吐需结合部署条件测量。

::: {.content-visible when-format="html"}
<iframe title="LLMSys 模型负载交互算例" src="images/workload-lab.html" style="width:100%;height:1240px;border:0;display:block" loading="lazy" onload="this.style.height=this.contentDocument.documentElement.scrollHeight+'px';new this.contentWindow.ResizeObserver(()=>this.style.height=this.contentDocument.body.offsetHeight+'px').observe(this.contentDocument.body)"></iframe>

[独立打开 LLMSys 负载实验](images/workload-lab.html)
:::

## 总结与思考

从业务负载回看本节，首先要确定被改变的是序列长度、向量表示，还是位置映射。

Tokenizer 将相同业务内容映射到具体的 token 数和位置跨度，Embedding 与 N-gram 查表决定每个位置能够读到的表示，位置编码控制距离如何进入注意力。评估一项优化，先问它改变的是内容粒度、特征，还是位置响应。固定原文减少 25% token 时，连续增长的缓存与全量因果对数会按不同速度下降，GDN 固定状态又改变了 Dense 的总容量比例。扩窗可以在固定 token 序列上调节频率和局部距离，却仍需要用真实任务验证增加的窗口能否被有效使用。

## 参考与引用

引文按正文首次出现顺序排列，原论文图版的图号和许可见对应图注。

1. []{#ref-1}**教材** Jurafsky 和 Martin，[Speech and Language Processing: Words and Tokens](https://web.stanford.edu/~jurafsky/slp3/2.pdf)
2. []{#ref-2}**官方规范** Unicode Consortium，[The Unicode Standard, Chapter 3](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-3/)、[RFC 3629 - UTF-8, a transformation format of ISO 10646](https://datatracker.ietf.org/doc/html/rfc3629)，Version 17.0
3. []{#ref-3}**源码** OpenAI，[tiktoken](https://github.com/openai/tiktoken/tree/0.8.0)，0.8.0
4. []{#ref-4}**原始论文** Sennrich 等，[Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)
5. []{#ref-5}**原始论文** Song 等，[Fast WordPiece Tokenization](https://aclanthology.org/2021.emnlp-main.160/)、[BERT Tokenizer 源码](https://github.com/google-research/bert/blob/master/tokenization.py)，Google Research
6. []{#ref-6}**原始论文** Kudo，[Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://aclanthology.org/P18-1007/)
7. []{#ref-7}**原始论文** Kudo 和 Richardson，[SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing](https://aclanthology.org/D18-2012/)、[模型定义 v0.2.0](https://github.com/google/sentencepiece/blob/v0.2.0/src/sentencepiece_model.proto)
8. []{#ref-8}**官方文档** Hugging Face，[Chat templates](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)，Transformers v4.57.1
9. []{#ref-9}**原始论文** Liu 等，[SuperBPE: Space Travel for Language Models](https://arxiv.org/html/2503.13423)，arXiv:2503.13423
10. []{#ref-10}**原始论文** Rana 等，[MUTANT: A Recipe for Multilingual Tokenizer Design](https://aclanthology.org/2026.acl-long.2146/)
11. []{#ref-11}**原始论文** Pagnoni 等，[Byte Latent Transformer: Patches Scale Better Than Tokens](https://aclanthology.org/2025.acl-long.453/)
12. []{#ref-12}**原始论文** [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](https://arxiv.org/html/2507.07955)，arXiv:2507.07955
13. []{#ref-13}**原始论文** Press 和 Wolf，[Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)，arXiv:1608.05859
14. []{#ref-14}**原始论文** Cheng 等，[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/html/2601.07372)，arXiv:2601.07372
15. []{#ref-15}**模型卡** Qwen Team，[Qwen3.8-Flash-Next 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)、[On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/html/2608.30320)
16. []{#ref-16}**技术文章** Qwen Team，[Qwen4-Max：新同事，已就位](https://qwen.ai/blog?id=qwen4-max)、[Qwen4-Max Explained: What Alibaba Cloud's New Flagship Model Can Do - Alibaba Cloud Community](https://www.alibabacloud.com/blog/qwen4-max-explained-what-alibaba-clouds-new-flagship-model-can-do_603825)
17. []{#ref-17}**原始论文** Vaswani 等，[Attention Is All You Need](https://arxiv.org/html/1706.03762)，arXiv:1706.03762
18. []{#ref-18}**原始论文** Shaw 等，[Self-Attention with Relative Position Representations](https://aclanthology.org/N18-2074/)
19. []{#ref-19}**源码** Hugging Face，[T5Attention](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/t5/modeling_t5.py)，Transformers v4.57.1
20. []{#ref-20}**原始论文** Press 等，[Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/html/2108.12409)，arXiv:2108.12409
21. []{#ref-21}**原始论文** Su 等，[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/html/2104.09864)，arXiv:2104.09864
22. []{#ref-22}**原始论文** Barbero 等，[Round and Round We Go! What makes Rotary Positional Encodings useful?](https://arxiv.org/html/2410.06205v3)，arXiv:2410.06205v3
23. []{#ref-23}**原始论文** Gopalakrishnan 等，[Decoupling the "What" and "Where" With Polar Coordinate Positional Embeddings](https://arxiv.org/html/2509.10534v3)，arXiv:2509.10534v3
24. []{#ref-24}**原始论文** Hua 等，[Fourier Position Embedding: Enhancing Attention’s Periodic Extension for Length Generalization](https://proceedings.mlr.press/v267/hua25b.html)
25. []{#ref-25}**技术文章** Meta，[The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
26. []{#ref-26}**源码** Hugging Face，[LlamaAttention](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/llama/modeling_llama.py)，v4.57.1
27. []{#ref-27}**原始论文** Chen 等，[Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/html/2306.15595)，arXiv:2306.15595
28. []{#ref-28}**原始论文** Peng 等，[YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/html/2309.00071v3)，arXiv:2309.00071v3
29. []{#ref-29}**源码** Hugging Face，[RoPE utilities](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/modeling_rope_utils.py)，v4.57.1
30. []{#ref-30}**原始论文** Ding 等，[LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens](https://proceedings.mlr.press/v235/ding24i.html)
31. []{#ref-31}**原始论文** [LongRoPE2: Near-Lossless LLM Context Window Scaling](https://arxiv.org/html/2502.20082)，arXiv:2502.20082
32. []{#ref-32}**原始论文** Zhang 等，[Found in the Middle](https://proceedings.neurips.cc/paper_files/paper/2024/file/6ffdbbe354893979367f93e2121e37dd-Paper-Conference.pdf)
33. []{#ref-33}**原始论文** [AdaRoPE: Not All Attention Heads Should Rotate and Scale Equally](https://arxiv.org/html/2607.19363)，arXiv:2607.19363
34. []{#ref-34}**原始论文** Hsieh 等，[RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/html/2404.06654)，arXiv:2404.06654

## 本节视频

视频保留原有的分词与嵌入讲解，可与正文前半部分对照观看。

<iframe src="https://player.bilibili.com/player.html?isOutside=true&aid=114625194497651&bvid=BV16pTJz9EV4&cid=30319903448&p=1&as_wide=1&high_quality=1&danmaku=0&t=30&autoplay=0" title="本节视频" width="100%" height="500" allowfullscreen="true"> </iframe>
