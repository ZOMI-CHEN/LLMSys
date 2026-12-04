<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.1 Transformer 基本原理

## **一、整体评价：8.2/10，建议修改后通过 Gate 1**

这一稿《2.1 Transformer 基本原理》的技术准确性、系统分析意识和章节边界控制都比较好。但是，如果将它作为《LLMSystem》第二章的第一篇技术文章，我认为还存在一个比较明显的问题：

**它更像一篇 Transformer 算子解析与负载分析文章，而不是一篇建立 Transformer 统一认知框架的基础文章。**

按照之前我们对 2.4 Attention、2.5 Linear Attention、2.6 MoE 的评审标准，技术文章应该围绕核心技术问题展开，而不是按照知识点或者算子依次介绍。2.1 尤其重要，因为它承担着建立后续整个算法篇乃至训练、推理系统篇共同技术语言的任务。

| 评估维度    | 评分  | 核心评价                                 |
| ------- | --- | ------------------------------------ |
| 核心技术命题  | 7.5 | 解释了 Transformer 的计算组成，但没有充分解释为什么这样设计 |
| 技术演进逻辑  | 7.0 | 缺少从序列建模问题到架构设计的因果关系                  |
| 数学与张量表达 | 9.0 | 符号统一，张量路径完整，计算口径清晰                   |
| 技术知识完整性 | 8.5 | 主流基础技术覆盖充分                           |
| 贯穿案例设计  | 8.5 | 小规模教学算例与真实规模负载结合合理                   |
| 算法与系统协同 | 9.0 | 有效计算、逻辑状态与物理执行区分得很好                  |
| 章节边界控制  | 8.0 | 整体清晰，但部分内容提前进入后续章节                   |
| 教学认知递进  | 7.5 | 从张量开始容易理解局部操作，但不容易建立全局架构认知           |

**不需要推翻重写，主要需要调整核心命题、正文组织顺序，以及业务仿真的层次。**

## **二、P0：重新建立本节的核心技术命题**

### **P0-1：Transformer 为什么是 Transformer？**

现在的核心命题是：

> Transformer 将序列计算组织为跨位置的信息混合、逐位置的特征变换和沿深度的残差更新。

这个定义是正确的，而且值得保留。但是它描述的是 Transformer **如何组成**，而不是**为什么这样组成**。

我建议从三个基本问题建立技术主线：

- 如何让序列中的不同 Token 交换信息，同时摆脱 RNN 的逐位置计算依赖？
- 如何将交换得到的信息转化为更丰富的非线性特征表示？
- 如何让上述计算能够在几十层乃至上百层的网络中稳定地重复执行？

这三个问题分别引出 Attention、FFN 和 Residual + Normalization。

原始 Transformer 论文实际上也是从计算复杂度、顺序依赖和信息传播路径三个维度论证 Self-Attention 的价值。

[image](https://www.google.com/s2/favicons?domain=https://attentionisallyouneed.uk\&sz=32)

Vaswani et al., 2017+1



建议建立的 Transformer 三维计算认知框架

这样做还有一个好处，就是可以直接建立第二章后续章节的逻辑关系：

| Transformer 基础组件 | 后续演进方向                   | 对应章节 |
| ---------------- | ------------------------ | ---- |
| Token 表示与位置      | Tokenizer、Embedding、RoPE | 2.2  |
| 输出与学习目标          | 概率分解、生成机制                | 2.3  |
| Token Mixing     | GQA、MLA、稀疏 Attention     | 2.4  |
| Token Mixing     | Linear Attention、GDN     | 2.5  |
| Channel Mixing   | MoE、专家路由                 | 2.6  |
| Residual Stream  | mHC、Gated Residual、循环计算  | 2.7  |

这样，2.1 就不只是在讲 Transformer，而是在为整个第二章建立统一的架构坐标系。

### **P0-2：先建立完整 Block，再拆解局部算子**

当前文章的技术顺序是：

Token ID → Attention → QK-Norm/Clip → FFN → Residual → LM Head → 成本分析。

我认为有两个问题：

第一，读者还没有理解一个完整 Transformer Block，就已经进入 QK-Clip 这类训练稳定性细节。

第二，Residual Stream 虽然在核心命题中被强调，但直到第四个二级标题才真正展开，导致核心命题和正文结构不一致。

建议在文章前部直接建立现代 Pre-Norm Transformer 的统一数学表达：

\\[ X_0=\operatorname{Embedding}(I) \\]

\\[ U_l=X_l+\operatorname{Attn}\_l \left(\operatorname{Norm}\_{l,1}(X_l)\right) \\]

\\[ X\_{l+1}=U_l+\operatorname{FFN}\_l \left(\operatorname{Norm}\_{l,2}(U_l)\right) \\]

\\[ Z=\operatorname{Norm}\_{f}(X_L)W\_{\mathrm{LM}} \\]

然后所有后续内容都围绕这个表达展开。

以完整残差流为主线的现代 Decoder-only Transformer

后面介绍 Attention、FFN、Normalization 时，读者都知道自己正在拆解哪个部分，以及该部分在整个模型中的作用。

原始 Encoder–Decoder 架构依然保留，但不建议作为贯穿全文的主架构。2017 年的 Transformer 用于解释技术起源，现代 Decoder-only 用于解释大模型系统。

## **三、P1：技术知识点的调整与补充**

### **P1-1：Attention 需要讲清楚为什么是 Q、K、V**

当前大纲从张量投影和拆头直接进入点积运算，数学流程没有问题，但是缺少设计动机。

建议重点回答以下问题：

为什么不直接使用输入 \\(X\\) 计算 \\(XX^\top\\)？为什么需要三个独立的可学习投影？为什么需要多个 Head？为什么最后还要进行 Output Projection？

可以通过从简单信息混合到 Multi-Head Attention 的演进建立理解：

\\[ Y=AX \\]

\\[ A=\operatorname{Softmax}(XX^\top) \\]

\\[ A=\operatorname{Softmax} \left(\frac{(XW_Q)(XW_K)^\top}{\sqrt a}\right) \\]

\\[ Y=A(XW_V) \\]

最后再扩展到多头计算与输出投影。

这组公式是教学上的逐步构造，而不是历史上 Attention 的实际发明顺序。

核心是让读者理解：

| 投影        | 学习目标              |
| --------- | ----------------- |
| \\(W_Q\\) | 当前 Token 需要匹配什么信息 |
| \\(W_K\\) | 各 Token 提供什么匹配特征  |
| \\(W_V\\) | 被选中后实际传递什么信息      |
| \\(W_O\\) | 如何整合不同 Head 的输出   |

另外，建议把 Attention Matrix 理解为**输入相关的动态信息混合矩阵**。

这个认知对于后续 2.4 Attention 的结构变种和 2.5 Linear Attention 的数学推导尤其重要。

### **P1-2：FFN 不应该只讲维度变化和参数量**

当前 FFN 主要讲解：

- 普通 FFN 的维度扩张与压缩；
- SwiGLU 的三个投影；
- 相同参数预算下的宽度取舍。

这些都需要保留，但缺少 FFN 在 Transformer 中承担的计算职责。

Attention 解决 Token 之间的信息交互，FFN 则对交互后的特征进行非线性变换。

可以从矩阵维度建立统一认知：

**Attention：Token Mixing**

沿序列维度进行信息聚合，受可见性约束。

**FFN：Channel Mixing**

沿特征维度进行非线性变换，各位置共享参数。

需要说明，这里描述的是两个模块的主要功能，Attention 内部的 QKV 投影本身也包含特征维度变换。

然后再自然引出 FFN 的演进：

普通 FFN（ReLU）→ GELU FFN → SwiGLU → MoE FFN。

不需要详细罗列所有激活函数，而是解释为什么现代模型引入门控机制，以及为什么 FFN 成为扩大模型参数容量的重要位置。

这样到 2.6 MoE 时，读者就已经知道为什么专家化主要发生在 FFN，而不需要重新建立认知。

### **P1-3：将数值稳定性统一组织，而不是仅讨论 Attention 分数**

我认可本节包含 QK-Norm 和 QK-Clip。这两个知识点对于现代大模型训练很重要，不应该简单删除。

但是当前 QK-Norm 和 QK-Clip 独立成节，而 LayerNorm、RMSNorm 和 Pre-Norm/Post-Norm 被放在 FFN 中，这种分类方式不够合理。

建议将它们统一到「残差流与数值稳定性」中，按照控制对象区分：

| 机制                   | 控制对象                   | 作用阶段   |
| -------------------- | ---------------------- | ------ |
| Residual Connection  | 深层信息与梯度传播              | 前向及反向  |
| Pre-Norm / Post-Norm | 归一化与残差的拓扑关系            | 前向及反向  |
| LayerNorm / RMSNorm  | 隐藏状态的统计尺度              | 前向     |
| Scaled Dot-Product   | Attention Logits 的统计尺度 | 前向     |
| Stable Softmax       | 指数运算的数值溢出              | 前向     |
| QK-Norm              | Query、Key 的特征尺度        | 前向     |
| QK-Clip              | Q/K 投影参数及后续 Logits     | 优化器更新后 |

这里还需要特别强调两组容易混淆的概念。

**第一，数值溢出不等于 Softmax 饱和。**

减最大值可以避免指数运算溢出，但不改变 Softmax 的数学结果，因此不能解决 Logits 差异过大导致的概率饱和。

### **Attention Logits 与 Softmax 饱和**

固定四个 Logits 的相对排序，只改变数值尺度。

Logits 缩放系数

**0.8×**

0.1

5

10

Key 1: 0.8

5.21%

Key 2: 1.6

11.59%

Key 3: 2.4

25.79%

Key 4: 3.2

57.41%

最大注意力权重

# **57.41%**

分布熵（nats）

# **1.072**

即使采用减最大值的稳定 Softmax，Logits 尺度增大仍然会使注意力分布趋于集中。集中本身不一定有害，问题在于非预期的过度饱和。

**第二，QK-Norm 不等于 QK-Clip。**

原始 QK-Norm 是对每个 Head 的 Q/K 进行 L2 归一化，再使用可学习尺度；现代 RMSNorm 变体则需要考虑可学习增益和额外缩放因子，不能直接沿用原始 L2 归一化的点积范围结论。

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology+1



QK-Clip 则是在优化器更新后，根据观测到的最大 Attention Logit 对投影权重实施重缩放，而不是在当前 Attention 前向中直接裁剪 Logits。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



我的建议是：保留普通 MHA 的 QK-Clip 数学推导，但 Kimi K2 的 MLA 共享分支只做简要说明，将详细推导留给 2.4 或后训练、预训练系统相关章节。否则第一篇基础文章就要解释尚未建立的 MLA 数学结构。

### **P1-4：补充一个真正完整的端到端算例**

当前四 Token 的教学算例设计很好，但我建议再加强一点。

不要分别构造 Attention 算例、FFN 算例和 LM Head 算例，而是始终使用同一个输入、同一套权重，完成一次真正的 Transformer Forward。

建议参数如下：

| 参数                            | 数值 |
| ----------------------------- | -- |
| Batch Size \\(B\\)            | 1  |
| Sequence Length \\(S\\)       | 4  |
| Hidden Size \\(d\\)           | 4  |
| Attention Heads \\(h\\)       | 2  |
| Head Dimension \\(a\\)        | 2  |
| FFN Intermediate Size \\(f\\) | 8  |
| Vocabulary Size \\(V\\)       | 8  |
| Transformer Layers \\(L\\)    | 1  |

完整计算链包括 Embedding、Pre-Norm、QKV、Causal Mask、Attention、Residual、Pre-Norm、SwiGLU、Residual、Final Norm、LM Head。

重点展开第 3 个 Token 的计算，其余位置保留完整张量及必要的结果，而不是只计算第 3 个位置、丢掉其他位置。

正文中展示有代表性的中间矩阵，完整计算过程通过可执行 Python 或 PyTorch 代码验证。

这样读者读完本节，不仅知道 Transformer 的原理，还能够自己实现一个最小 Transformer。

## **四、P0：重新审视业务负载仿真的设计**

这一部分是当前规划中最有《LLMSystem》特色的内容，但是我认为有必要重新划分分析层次。

当前一上来就使用完整的 LLMSys-50B Dense 和 LLMSys-500B-A40，其中已经包含 GDN、Gated GQA、DSA、Indexer、MoE、N-gram Embedding。

问题在于：**读者还没有学习这些算法，就需要理解它们各自的计算复杂度。**

这会削弱本节的教学逻辑。

### **4.1 建议采用三层负载分析**

## **01**

**标准 Transformer Block**

采用标准 MHA + SwiGLU，推导参数量、FLOPs、逻辑状态容量，以及序列长度和 Batch Size 对计算的影响。

目的：建立通用计算模型。

## **02**

**参考模型单层控制变量实验**

使用 LLMSys-50B Dense 中的 Gated GQA Block，分析 Attention 与 FFN 的计算占比及交叉点。

目的：理解真实规模下的算子成本变化。

## **03**

**完整参考模型业务负载**

使用冻结的两套参考模型，对长文档 Prefill 和并发 Decode 进行分项核算，不提前展开复杂算子的内部推导。

目的：建立整模型的系统资源认知，为后续章节埋下问题。

三层不是三个独立案例，而是从基础原理逐渐过渡到真实规模的统一分析过程。

### **4.2 Attention 与 FFN 的计算交叉点值得重点展开**

这一部分是原稿中我最认可的设计之一。

根据你提供的 Gated GQA Block 参数：

\\[ h=32,\quad a=256 \\]

\\[ d=6144,\quad f=30720 \\]

对于因果 Prefill，Attention 核心计算量为：

\\[ C\_{\mathrm{attn}}=2haS(S+1) \\]

SwiGLU FFN 的计算量为：

\\[ C\_{\mathrm{ffn}}=6Sdf \\]

因此二者的比值为：

\\[ R(S)=\frac{ha(S+1)}{3df} =\frac{S+1}{69120} \\]

令二者相等：

\\[ S^\*=\frac{3df}{ha}-1=69119 \\]

你原稿中的交叉点和两个计算比例都是正确的。

### **Attention 与 FFN 的计算占比**

Attention 核心

SwiGLU FFN

上下文长度

**8,192 Tokens**

1K

32K

1M

Attention 核心占比

# **10.6%**

1.10 TFLOPs

FFN 占比

# **89.4%**

9.28 TFLOPs

单层理论矩阵运算量，仅比较有效因果 Attention 核心计算与 SwiGLU。未包含投影、Output Gate、Softmax 等其他运算；长序列扫描为数学外推，不代表模型支持对应上下文长度。

这个算例实际上可以纠正一个非常普遍的错误认知：Attention 是 \\(O(S^2)\\)，因此 Transformer 的主要计算量一定来自 Attention。

实际上：

| 序列长度    | Attention 核心占比 | FFN 占比 |
| ------- | -------------- | ------ |
| 4,096   | 5.6%           | 94.4%  |
| 8,192   | 10.6%          | 89.4%  |
| 32,768  | 32.2%          | 67.8%  |
| 65,536  | 48.7%          | 51.3%  |
| 131,072 | 65.5%          | 34.5%  |
| 262,144 | 79.1%          | 20.9%  |

这比单纯介绍 Attention 的 \\(O(S^2)\\) 复杂度有价值得多。

不过必须明确，这是单个 Gated GQA Block 中两项核心运算的交叉点，不是完整混合架构模型的计算交叉点，更不是实际 GPU 时延的交叉点。

### **4.3 Decode 分析需要进一步连接计算与访存**

原稿已经分析了 Batch Size 对 FLOPs、缓存容量、GEMM 形状的影响，但缺少一个关键的系统认知：

**计算量增加，不意味着单位 Token 的执行效率一定降低。**

建议增加一个简化的算术强度（Arithmetic Intensity）分析。

以 BF16 权重矩阵 \\(W\in\mathbb R^{d\times f}\\) 为例：

\\[ Y=XW,\qquad X\in\mathbb R^{B\times d} \\]

矩阵计算量：

\\[ F=2Bdf \\]

仅考虑权重读取量：

\\[ M_W=2df \\]

假设每步权重只读取一次，且能够被 Batch 内所有 Token 复用，则权重读取口径下的算术强度为：

\\[ AI_W=\frac{2Bdf}{2df}=B \\]

### **Decode Batch 与权重复用**

BF16 权重、仅考虑一次权重读取的理想化分析

0 FLOPs/Byte65 FLOPs/Byte130 FLOPs/Byte195 FLOPs/Byte260 FLOPs/ByteB=1B=8B=32B=128B=256

虽然实际执行还涉及 Activation、KV Cache、量化、算子调度等访存成本，但这个简化模型已经足以解释：

Dense 模型中 Batch Size 增大为什么有利于权重复用；Attention 为什么仍需要访问每条序列的历史状态；MoE 中为什么不能简单把全局 Batch Size 当作每个 Expert 的 Batch Size。

不需要在这里引入具体 GPU 的 Roofline，也不需要预测吞吐，但应当建立这一基本认知，为后续硬件篇和推理引擎篇服务。

### **4.4 词表投影负载不必独立作为业务场景**

这个知识点正确，也值得保留，但我认为它的重要程度不足以和长文档 Prefill、云端并发 Decode 并列。

建议将它合并进 Prefill 与 Training Forward 的差异分析，用一个小表说明即可。

| 执行方式               | 典型 logits 位置数 | LM Head FLOPs |
| ------------------ | ------------- | ------------- |
| Training Forward   | \\(BS\\)      | \\(2BSdV\\)   |
| 普通 Prefill，仅需末位置预测 | \\(B\\)       | \\(2BdV\\)    |
| 单步 Decode          | \\(B\\)       | \\(2BdV\\)    |

需要注明，要求 Prompt Logprobs 等额外输出的 Prefill 可能需要计算更多位置的 logits。

## **五、需要注意的技术准确性问题**

目前没有发现需要推翻整个大纲的数学错误。但是有几个地方在正式写作时必须严格控制。

| 优先级 | 问题                                              | 修改建议                            |
| --- | ----------------------------------------------- | ------------------------------- |
| P0  | 标准 MHA 假定 \\(ha=d\\)，参考模型中 \\(ha=8192\ne6144\\) | 先推导一般形式，再将 \\(4d^2\\) 作为特例      |
| P0  | 有效配对数和实际执行 FLOPs 可能不同                           | 保持原稿已有的区分，仿真表注明口径               |
| P0  | DSA 主 Attention 稀疏度封顶不代表整个 DSA 计算量封顶            | Indexer 计算必须独立统计                |
| P1  | GDN 固定状态与实现相关的临时状态可能混淆                          | 将持久递推状态、卷积状态、Chunk Workspace 分列 |
| P1  | QK-Norm 的有界性质                                   | 区分 L2、RMSNorm 和可学习增益            |
| P1  | Pre-Norm 的恒等路径                                  | 不应直接推导为训练一定更稳定或梯度一定不会消失         |
| P1  | 逻辑 KV 容量与实际显存占用                                 | 不包含分配器、对齐、分页碎片及并行副本等额外开销        |

其中第一个问题尤其值得处理。

建议正文直接建立一般形式的 MHA 参数量：

\\[ P_Q=P_K=P_V=dha \\]

\\[ P_O=had \\]

因此：

\\[ P\_{\mathrm{MHA}}=4dha \\]

只有当 \\(ha=d\\) 时，才有：

\\[ P\_{\mathrm{MHA}}=4d^2 \\]

这样在下一节讨论 GQA、MLA 时就不需要修改基础符号体系。

另外，Dense 64 层 FFN 的 72.48 GFLOPs/token 已根据你给出的参数复核，计算正确。MoE 的 65.46 GFLOPs/token 和两个模型的状态容量则需要结合完整的 `model-spec.md V1.2` 核对；本次没有读取该文件，因此不将这几项视为已经独立验证的数据。

## **六、我建议的最终正文大纲**

我不建议增加过多二级标题，仍然维持六个核心二级标题，加上总结与思考和参考引用。

| 推荐二级标题           | 核心技术问题                     | 主要内容                                                                                  |
| ---------------- | -------------------------- | ------------------------------------------------------------------------------------- |
| Transformer 架构   | 为什么需要这样的序列计算架构？            | RNN 的顺序依赖、Token Mixing、Channel Mixing、Residual Stream、Encoder–Decoder、现代 Decoder-only |
| 多头注意力机制          | Token 之间如何交换信息？            | QKV 设计动机、Scaled Dot-Product、Causal Mask、多头计算、输出投影                                     |
| 前馈网络与特征变换        | 如何对 Token 表示进行非线性变换？       | FFN、GELU、SwiGLU、门控机制、宽度与参数预算                                                          |
| 残差流与数值稳定性        | 如何将 Block 稳定扩展到深层网络？       | Residual、Post-Norm、Pre-Norm、LayerNorm、RMSNorm、QK-Norm、QK-Clip                         |
| Transformer 计算模型 | 如何将数学表达转换为系统资源需求？          | 完整 Forward、LM Head、参数量、FLOPs、状态容量、计算复杂度                                               |
| LLMSys 模型负载分析    | 真实规模的大模型如何消耗计算与存储资源？       | 单层交叉点、长文档 Prefill、并发 Decode、权重复用与整模型分析                                                |
| 总结与思考            | Transformer 的核心设计与演进方向是什么？ | 回归三个基本计算维度，衔接 2.2–2.7                                                                 |
| 参考与引用            | 技术证据                       | 原始论文、技术报告、代码实现                                                                        |

这个结构与原稿的改动不算大，真正的变化是技术组织逻辑。

## **七、哪些内容不建议再增加？**

对于基础文章，知识点并不是越多越好。

我不建议在本节详细展开 GQA、MLA、FlashAttention、DSA、GDN、MoE、mHC、DeepNorm、Sandwich Norm 等大量变种，也不建议增加 BERT、GPT、T5、LLaMA、Qwen 等模型的历史发展列表。

原始 Transformer、现代 Pre-Norm Decoder-only、两套 LLMSys 参考模型，这三个架构层次已经足够支撑整篇文章。

原稿中采用的两套参考模型、统一符号、公式级仿真、明确章节边界，以及不使用虚构硬件性能数据的原则，都应当保留。

## **八、最终 Gate 1 评审结论**

# **8.2 / 10**

有条件通过

当前 PLAN 质量评估，非最终正文质量评估

**Gate 1 前建议完成的修改**

P0-1：建立 Token Mixing、Channel Mixing、Residual Stream 三维统一认知。

P0-2：先建立完整 Transformer Block，再拆解各子模块。

P0-3：将业务仿真分为标准 Block、真实单层、完整模型三个层次。

P1-1：补充 QKV、多头机制及 FFN 的设计动机。

P1-2：统一组织残差与归一化、QK-Norm 和 QK-Clip。

P1-3：补充完整 Forward 算例与 Decode 权重复用分析。

P1-4：将词表投影对照合并到计算模型分析。

如果按照上述方向调整，我认为这一节的大纲可以达到 **9.2/10**，具备进入 Reference 阶段的条件。

本次主要审查了你提供的 PLAN、核心公式和部分原始技术来源，没有全面核查所有引用，也没有读取工作区的完整模型规范。

我希望这一节最终能够做到：读者不仅仅是学会 Transformer，而是建立一个统一的认知框架——**以后看到任何一种新的大模型架构，都能够判断它改变了哪部分计算、为什么改变、解决了什么问题，以及给计算、存储、访存和训练稳定性带来了什么影响。**

这才是《LLMSystem》的 Transformer 基础文章应该区别于普通深度学习教材的地方。