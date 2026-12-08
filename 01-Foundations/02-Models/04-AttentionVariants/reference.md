<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 Attention 架构演进 (DONE)

## 目录大纲

**大纲范围**　按特征、访问、序列和网络深度四个维度讨论注意力的架构变化。

**贯穿模型写作切入点**　用 LLMSys-50B Dense 和 LLMSys-500B-A40 对照不同上下文长度与 Batch 下的 FLOPs、缓存容量和逻辑访存。

**核心命题**

Attention 架构的演进，本质上是在特征维度、访问维度、序列维度和网络深度四个方向上减少信息冗余，以更低的计算、存储和访存成本保留模型所需要的历史信息。

### 1. Attention 回顾

从标准因果 Attention 出发，建立 QK、Softmax、AV、KV Cache 的统一计算与存储模型。区分 Training、Prefill 和 Decode 的计算形态，解释长上下文下计算复杂度、缓存容量与访存成本的增长。

开篇应该从系统角度重新审视 Attention，而不只是复述计算公式。

至少需要回答：
- 为什么 Prefill 和 Decode 的 Attention 瓶颈不同？
- 为什么减少 KV Head 能降低缓存和访存，却不一定等比例减少 FLOPs？
- 为什么长上下文下 Attention 的成本会显著增加？
- 为什么 FlashAttention 已经优化了 Attention，业界仍然需要 MLA 和 DSA？
其中最后一个问题尤其重要。

FlashAttention 优化的是 Attention 的执行方式；GQA、MLA、DSA 优化的是模型的 Attention 架构和信息访问方式。

两者可以叠加，但不是同一层次的技术。

引出 Attention 的四个架构优化维度，并区分模型架构优化与 FlashAttention 等算子执行优化。

我建议本节不能只推导每个算法各自的计算量，而应该构建一套所有 Attention 架构都能使用的成本模型。
1. 存储容量
将 Attention 的缓存容量抽象为：
\[
M_{\text{cache}}=
B\sum_{\ell=1}^{L}
N_\ell D_\ell p_\ell
+M_{\text{index}}+M_{\text{aux}}
\]

其中：
- \(N_\ell\)：第 \(\ell\) 层实际保存的历史表示数量。
- \(D_\ell\)：每个历史表示的总特征维度。
- \(p_\ell\)：对应缓存的数据精度字节数。
- \(M_{\text{index}}\)：稀疏索引相关缓存。
- \(M_{\text{aux}}\)：压缩、局部窗口等辅助状态。
对于跨层共享的情况，应该只统计实际分配的缓存，避免将共享状态重复计算。

不同 Attention 架构的优化，本质上就是改变这些变量。

2. 计算复杂度
定义当前 Query 实际访问的主 Attention 历史条目数量为 \(K_t\)，主注意力的计算量近似为：
\[
F_{\text{main}}(t)
\approx 2H_qK_t(d_k+d_v)
\]

这是 QK 和 AV 两部分的 FLOPs，不包含投影、Softmax、Indexer 和其他辅助运算。MLA 的吸收形式需要使用实际执行的潜空间维度。

完整 Attention 的计算成本应拆分为：
\[
F_{\text{total}}=
F_{\text{projection}}+
F_{\text{index}}+
F_{\text{selection}}+
F_{\text{compression}}+
F_{\text{main}}
\]

这样可以避免仅仅通过 Top-k 数值来推断整个 Attention 的计算性能。
3. 存储复杂度与访问复杂度的区别
这是整篇文章必须反复强调的一个关键知识点。
架构	历史缓存长度依赖	Decode 主注意力访问条目	额外检索成本
MHA / GQA	\(O(S)\)	\(S\)	无
MLA	\(O(S)\)	\(S\)	无
Sliding Window	\(O(W)\)*	\(W\)	无
MoBA	\(O(S)\)	选中块包含的 token	块级路由
NSA	\(O(S)\)	多分支访问	压缩与选择
DSA	\(O(S)\)	\(k\)	Indexer 扫描
CSA	\(O(S/m+W)\)	约 \(k+W\)	压缩、Indexer
HCA	\(O(S/m'+W)\)	约 \(S/m'+W\)	压缩
Linear Attention	\(O(1)\)**	固定矩阵状态	状态更新

\* Sliding Window 假设该层只进行局部访问，且已经淘汰不再需要的历史缓存。

\** Linear Attention 指固定状态形状的纯递推层，不代表包含 Full Attention 层的整个混合模型。

这里还需要特别解释，HCA 在固定压缩率下仍然具有线性长度依赖的缓存，其全局分支 Prefill 计算量仍然具有二次方长度依赖，只是常数显著减小。

将整个 Attention 架构抽象为四个核心变量。

### 2. 特征维度优化

- MHA：独立多头表示与 KV 存储。
- MQA：跨 Query Head 的全局 KV 共享。
- GQA：分组 KV 共享与表示能力权衡。
- MLA：低秩联合 KV 潜空间压缩。MLA 最值得讲清楚的技术思想，是矩阵吸收（Matrix Absorption）与解耦 RoPE。如果只是将历史 KV 压缩，然后每次 Decode 都重新解压全部历史 Key 和 Value，实际推理收益可能会大幅下降。MLA 的解耦 RoPE 与 Matrix Absorption。
- KV Heads、Head Dimension、Latent Dimension 对计算和缓存的影响。
- 特征压缩、计算强度与信息表达能力之间的权衡。

### 3. 访问维度优化

- Sliding Window 与 Block Sparse：静态局部和块级稀疏。
- MoBA：基于 Query 的动态块路由。
- NSA：压缩、选择与局部窗口的多粒度访问。
- DSA：Lightning Indexer 与 Token-level Top-k。DSA在固定维度和 Top-k 预算下：
a 主 Attention 的 Prefill 计算量随序列长度近似线性增长。
b 若 Indexer 仍然对所有因果历史位置进行打分，其 Prefill 计算量仍具有二次方长度依赖。
c Decode 阶段，主 Attention 的访问条目数量可以固定，但 Indexer 的扫描成本仍随历史长度增长。
d KV Cache 的存储容量并不会因为 Top-k 稀疏访问而自动变为常量。
DSA 的设计重点是用成本较低的 Indexer 替代大部分高成本的主 Attention 计算，而不是彻底消除所有全局计算。

- MSA：基于 GQA 的硬件友好块稀疏 Attention。
- HISA、SPIN：分层索引与 Indexer 自身的稀疏化。
- Token-level 与 Block-level 稀疏的选择粒度、访存和硬件利用率。
- 主 Attention、Indexer 与 Top-k 的独立成本模型。

### 4. 序列维度优化

- 从特征压缩到历史序列压缩。
- 多 Token 表示的学习式聚合与信息保真度。
- CSA：轻度序列压缩与动态稀疏检索。
- HCA：高度序列压缩与全局稠密访问。
CSA 和 HCA 并不是 DSA 的两个简单变种，而是引入了一个新的优化维度：从压缩每个 token 的表示，发展到压缩整个历史序列的表示。

- 局部窗口、压缩历史与全局信息覆盖。
- 压缩率、访问预算与长程检索能力之间的权衡。
- DeepSeek-V4 的 CSA/HCA 混合架构。
- 序列压缩对计算复杂度、缓存容量与索引开销的影响。

### 5. 网络深度优化

- 不同 Attention 层之间的表示与检索冗余。
- Cross-Layer Attention：跨层 KV 共享。
- YOCO：全局 KV 的构建与跨层复用。
- IndexShare：GLM 系列的跨层稀疏索引复用。
- CSA2：Main KV、Indexer Key、Top-k Indices 的联合复用。
- Full、Reindex、Reuse 三种层模式。
- 跨层共享与局部/全局 Attention 的异构层布局。
- 层间表示独立性、共享粒度与系统效率之间的权衡。

### 6. LLMSys 模型负载

- 基于 LLMSys-50B Dense 和 LLMSys-500B-A40 的统一 Attention 成本模型。
- 特征维度：MHA、MQA、GQA、MLA 的控制变量对照。
- 访问维度：Dense、Block Sparse、Token Sparse 的访问预算与索引成本。
- 序列维度：不同压缩率下的历史条目数量和信息访问成本。
- 网络深度：不同 KV 共享与 Indexer 复用比例的系统收益。
- 不同上下文长度和 Batch 下的 Prefill FLOPs、Decode FLOPs、缓存容量与逻辑访存量。
- 四个维度联合优化后的计算强度与性能瓶颈分析。
- Attention 架构选择对芯片、存储系统及推理引擎的设计启示。

**章节边界**

本节聚焦 Attention 数学原理、信息表示、访问机制及模型架构。

Linear Attention、DeltaNet、GDN、KDA 与 State Cache 归入 2.5。

Attention Residuals、mHC 归入残差与循环架构章节。

QK-Clip 归入训练稳定性与优化器相关章节。

FlashAttention、FlashMLA、KV Cache 量化、PagedAttention 以及具体 Kernel 优化归入第三篇。

所有替代 Attention 配置均为理论仿真的控制变量，不改变已冻结的参考模型规范。理论 FLOPs、逻辑访存与实际硬件测量结果必须明确区分。

## REFERENCE 资料与阅读定位

- **原始论文** [Attention Is All You Need](<https://arxiv.org/pdf/1706.03762>) — 读 §3.1、§3.2 和图 2，核对因果遮罩、缩放点积、Softmax、加权求和以及多头投影。按可见 query–key 对计前向工作量，分别记录训练反向、Prefill 的多行计算和 Decode 的单行计算。

- **课程与研究资料** [KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 读 §1、图 1 和缓存算法，沿因果矩阵追踪 Prefill 与缓存后的 Decode。后半讲对窗口、学习式选择和历史摘要的比较可用来检查四个维度的推导。

- **原始论文** [Dao 等，FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（NeurIPS 2022）](<https://arxiv.org/html/2205.14135>) — §3、算法 1、I/O Complexity 定理。查算法和 GPU 内存访问复杂度，区分精确注意力的执行优化与架构层面的稀疏化。

- **原始论文** [Fast Transformer Decoding: One Write-Head is All You Need](<https://arxiv.org/pdf/1911.02150v1>) — 读 §3–4，比较 MHA 与 MQA 的增量推理张量及内存访问分析。保持 Query Head 数和维度时，KV 共享直接缩小缓存，QK 和 AV 仍逐 Query Head 计算。质量差异须结合 §5 的任务和模型。

- **原始论文** [Ainslie 等，GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（EMNLP 2023）](<https://aclanthology.org/2023.emnlp-main.298.pdf#page=2>) — 图 1 与 GQA 方法段，对照 Query 头分组、KV 头共享和从 MHA 权重转换的初始化，区分容量与带宽。

- **技术报告** [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](<https://arxiv.org/html/2405.04434>) — 读 §2.1，追踪 KV 联合降维、解耦 RoPE 和上下投影，核对可移到 Query 侧的 Key 上投影，以及可合入输出映射的 Value 上投影。

- **技术报告** [DeepSeek-V3 Technical Report](<https://arxiv.org/html/2412.19437>) — 读 §2.1.1，核对每个历史 Token 要保留的 KV latent 和共享 RoPE Key。结合下列源码对照展开和吸收投影两条路径，分别用各自张量维度推算 FLOPs。

- **开源源码** [DeepSeek-V3 inference/model.py](<https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py>) — 定位 `MLA.forward` 的 `naive` 与 `absorb` 分支，比较显式 K/V 与 `kv_cache`、`pe_cache` 的写入、评分及输出重投影。用这组张量解释缓存宽度、主 Attention 运算和算术强度分别怎样变化。

- **原始论文** [Mistral 7B](<https://arxiv.org/html/2310.06825v1>) — 读 §2 的 Sliding Window Attention 与 Rolling Buffer Cache。窗口限制单层可直接访问的历史长度，堆叠扩大间接感受野，环形缓存给出固定窗口的容量口径。

- **原始论文** [Generating Long Sequences with Sparse Transformers](<https://arxiv.org/pdf/1904.10509>) — 读 §4.2–4.3、图 3 与 §5 的实现说明，比较固定与跨步稀疏模式。检查稀疏掩码是否能整块跳过，并区分逻辑访问数和实现的块内计算量。

- **原始论文** [MoBA: Mixture of Block Attention for Long-Context LLMs](<https://arxiv.org/html/2502.13189v1>) — 读 MoBA 架构部分，从完整历史块的 Key 均值、Query–块评分和 Top-k 追到原始 Token 的块内 Attention。当前块强制纳入并应用因果遮罩。按候选块数估计评分，按所选块内可见 Token 数估计主 Attention。

- **原始论文** [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](<https://arxiv.org/html/2502.11089v2>) — 读 §3.1–3.3、图 2 和式 (5)–(7)，核对压缩、选块、局部窗口三路的输入与门控。区分压缩摘要的访问、选中块的原始 KV 访问和滑窗访问，并检查 GQA 组内共享选择对访存的影响。

- **原始论文** [DeepSeek-AI，DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models（2025）](<https://arxiv.org/html/2512.02556>) — DeepSeek Sparse Attention 小节中的「Prototype of DSA」。读 DSA 段的索引打分、Top-k 选择及稀疏注意力，分别估算索引扫描与主 Attention 的计算。

- **原始论文** [MiniMax Sparse Attention](<https://arxiv.org/html/2606.13392v2>) — 读 §2.3、§3.1–3.3 和 §5.4。Index Branch 对每个 GQA 组独立评分和选块，主分支读取入选块内的原始 KV。核对块分数如何聚合 Token 级分数，并分别估算评分、Top-k 和主 Attention，避免按最终访问比例折算整条链路。

- **原始论文** [HISA: Efficient Hierarchical Indexing for Fine-Grained Sparse Attention](<https://arxiv.org/html/2603.28458v5>) — 读 §4 和附录 C.5。先用块级均值 Key 筛历史块，再在入选块内做 Token 级评分与选择。计入全局块扫描和块内候选数，结合失败案例判断重要 Token 被块均值稀释的风险。

- **原始论文** [SPIN: Shadow Predictive Indexer for Sparse Attention](<https://arxiv.org/html/2610.09025v3>) — 读 §2–3、§4.7 和 §6。关注 Decode 历史评分如何预测候选块、随机探索如何刷新得分，以及按层分配预算所用的漏选率。成本模型计入预测、探索和周期性全量探测，质量侧按原 Indexer 的 Top-k 召回率与任务表现核对。

- **技术报告** [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](<https://arxiv.org/html/2606.19348v1>) — 读 §2.3.1–2.3.4、图 3–4、式 (9)–(17) 和 §4.2.1。CSA 以带可学习位置偏置的重叠窗口聚合历史，再在压缩条目全量候选中选 Top-k。HCA 用更大、非重叠的窗口压缩，稠密读取可见摘要。两者都结合近期未压缩的窗口。按条目数、每条宽度和每次读取量核算，计入压缩器及 Indexer。对照 Flash 和 Pro 的起始层、交错布局及各自的 Top-k，长程质量参照报告的长上下文评测条件。

- **官方文档** [DeepSeek-V4](<https://huggingface.co/docs/transformers/v5.12.0/model_doc/deepseek_v4>) — 对照 CSA/HCA 的注意力掩码示意和配置说明，确认完整摘要的因果可见性以及局部窗口覆盖。文档参数按对应 checkpoint 或配置解释。

- **技术资料** [DeepSeek-V4-Flash inference/model.py](<https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py>) — 追踪 `Compressor`、`Indexer` 和 `Attention.forward`。比较 Prefill 写入与 Decode 增量更新，核对滑窗槽、压缩槽、CSA 的索引路径及 HCA 的 `get_compress_topk_idxs` 可见位置枚举。

- **技术资料** [DeepSeek-V4: a million-token context that agents can actually use](<https://huggingface.co/blog/deepseekv4>) — 读架构部分，用图解辅助追踪局部窗口、CSA 的压缩后检索和 HCA 的全摘要访问。具体层数、预算及比较数据以原报告为准。

- **原始论文** [Reducing Transformer Key-Value Cache Size with Cross-Layer Attention](<https://arxiv.org/html/2405.12981v1>) — 读 §2、图 2 和共享因子消融。对照相邻层共享同一组 K/V 与各层独立 Q 的数据流，按实际产生 K/V 的层数算容量，按读取层数估算逻辑访问。用消融约束共享粒度与模型质量的论述。

- **原始论文** [You Only Cache Once: Decoder-Decoder Architectures for Language Models](<https://arxiv.org/html/2405.05254v2>) — 读 §2、图 2、表 1–2，追踪 Self-Decoder 生成全局 K/V 和 Cross-Decoder 逐层复用。结合位置与推理阶段核对早停条件，并分别计量局部状态和共享全局 KV。

- **原始论文** [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](<https://arxiv.org/html/2603.12201>) — 读 §3.1–3.2、图 2，核对计算索引的 Full 层与继承最近 Full 层 Top-k 的 Shared 层。关注均匀间隔与校准选层的差别，以及训练感知方案的多层蒸馏。Z.ai 在 GLM-5.2 发布文章中把其采用的做法称为 IndexShare，并链接到这篇论文。

- **技术资料** [GLM-5.2: Built for Long-Horizon Tasks](<https://huggingface.co/blog/zai-org/glm-52-blog>) — 与 GLM-5.3 config.json（e0b07fd）。核对 GLM-5.2 每四层复用 Top-k 位置、跳过三层评分与选择的说明，以及 GLM-5.3 的 `index_topk_freq`、`index_skip_topk_offset` 和 `index_topk`。LLMSys 采用规范中明确给出的自定义层号；举 GLM 案例时按该版本披露核对。

- **技术资料** [GLM-5.3 config.json（e0b07fd）](<https://huggingface.co/zai-org/GLM-5.3/blob/e0b07fd2751b42d5efa199cc02c2b271deadc516/config.json>) — 核对 GLM-5.2 每四层复用 Top-k 位置、跳过三层评分与选择的说明，以及 GLM-5.3 的 `index_topk_freq`、`index_skip_topk_offset` 和 `index_topk`。LLMSys 采用规范中明确给出的自定义层号；举 GLM 案例时按该版本披露核对。

- **技术报告** [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](<https://arxiv.org/html/2609.19969v1>) — 读 §2.2、§2.3、图 3–5 和 §4.2.1。Full 生成主 KV 与 Indexer Key 并选出 Top-k，Reindex 复用两类缓存但重新选址，Reuse 还继承针对同一主 KV 产生的位置。三种模式各自计算主 Q 与局部 SWA KV。核对前两层纯 SWA、其余 CSA2 的 Encoder/Decoder 层布局，以及 Decoder 首个 Full 全扫描、后续 Reindex 在候选池内评分的条件。报告的容量收益同时涉及缓存精度，仿真时单独计算架构共享贡献。

- **大学教材** [Scaling Machine Learning Systems — Performance Engineering](<https://harvard-edge.github.io/cs249r_book_dev/vol2/09_performance_engineering/09_performance_engineering.html>) — 读 Roofline 部分对实际数据移动、算力峰值、带宽和拐点的定义。以 FLOPs / 逻辑访问字节给出架构级比较，估计硬件上界时明确所用存储层和带宽，实测定位需使用对应层级的流量。

- **同一资料的原文链接** [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/html/2205.14135v2>) — 读 §3.1–3.2，区分稠密 Attention 的数学访问范围和分块执行带来的 HBM 流量变化。其稠密版本保留精确 Attention 的语义，本文据此交代章节边界。

- **同一资料的原文链接** [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](<https://aclanthology.org/2023.emnlp-main.298.pdf>) — 读 §2、图 1 和实验部分。用 KV 组数统一描述 MHA、GQA、MQA，并核对 checkpoint 的组内均值转换和后续训练条件。以图 1 为依据可重绘 Query Head 到 KV Head 的映射。

- **同一资料的原文链接** [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](<https://arxiv.org/html/2512.02556v1>) — 读 §2.1、图 1–2 和附录 A。分开记录 Lightning Indexer 对可见前缀的评分、Top-k 选择与主 Attention 对入选 Token 的读取。固定 $k$ 时，主 Attention 的访问上限和 Indexer 的扫描范围分别建模。

- **内部资料** [LLMSys Model Spec](../../../model-spec.md) — 按 §2、§4–6 固定张量维度、缓存精度、Batch 和上下文口径。Dense 基线选取 16 个 Gated GQA 层做 Attention 对照，混合模型总缓存另计 GDN 状态；LLMSys-500B-A40B 基线用 48 层逐 Token 潜空间主 KV 与 12 个独立 Indexer Key Cache。高压缩对照使用规范中的独立 V4-style 配置，重新核算层布局、有效条目数及压缩器状态。

- **编写说明** [算例与证据核对](#目录大纲) — 核验日期为 2026-12-03。论文和报告优先引用所读版本。源码已静态阅读，所列公开实现用于核对张量和执行分支，未运行基准。论文中的质量和性能数字沿用各自实验条件。 对照口径 · 用本节前四组原始资料确定控制变量。特征维度固定 Query Heads 和可见历史，分别改变 KV Heads、Head Dimension 或 Latent Dimension；改变维度时重算 QK、AV 和投影。访问维度对齐有效 Token 预算，仍单列块尾填充、评分与 Top-k；序列维度从每种历史条目的生成步长和因果可见性推导容量与扫描范围；深度维度分别计共享缓存副本、执行 Indexer 的层数和读取历史的层数。Prefill 按 Query 的可见前缀累加，Decode 按当前前缀及活跃 Batch 计量。分别报告主 Attention、额外评分和选择的开销，再讨论逻辑负载对芯片计算、存储带宽和推理引擎的影响。
