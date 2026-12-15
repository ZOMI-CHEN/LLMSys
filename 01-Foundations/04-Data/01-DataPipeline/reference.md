<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.1 数据流水线 Pipeline

## 目录大纲

**大纲范围**　沿数据流覆盖解析、清洗、去重、评价、学习样本构造、Agentic 流水线、数据交付和训练反馈。

**贯穿模型写作切入点**　以互联网知识数据贯穿 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 的数据准备，同时用图像与视频、语音与音乐、物理世界数据说明各模态的处理和交付差异。

### 大模型数据流水线

数据在整个系统中如何流动？。

### 数据解析、清洗与去重

如何从原始数据中提取有效信息？。

### AI 数据评价与精炼

如何判断、修复和增强数据质量？。

### 面向学习目标的数据构造

如何构建不同模型真正需要的训练样本？。

### Agentic 数据流水线

如何利用 Agent 自动组织和优化数据处理？。

### 数据交付与训练反馈

如何规模化执行，并验证数据工程的价值？。

## 章节定位与写作思路

**5.1 应该以数据 Pipeline 本身为主角，而不是以数据处理技术的分类为主角。**

读者应该能够跟随一批真实数据，从原始数据进入系统开始，看到它如何被解析、清洗、去重、评分、标注、构造，最终交付给不同类型的大模型训练系统；同时理解每一个环节为什么存在、采用什么算法、消耗多少计算资源，以及 AI 和 Agent 如何改变这个过程。

我建议这一次不再沿用八个小节的平铺结构，而是收敛为六个核心小节，通过贯穿案例、算法图解、数据实例和系统计算组织内容。

## 整篇文章的核心技术脉络

图 5.1-1：从文本、图像等原始数据出发，先经过通用处理算子和面向学习目标的样本构造，再交付训练和评估。图底部列出 Data Agent 的数据分析、流程编排、质量反馈和配方优化职责。

![数据流水线、Agent 控制与训练反馈](images/pipeline.png)

## 建立整篇文章的贯穿数据案例

我不希望后续每个小节都在介绍新的、不相关的技术。因此建议采用四组贯穿数据案例，每组数据在不同小节不断被处理和演进。

[Writing a journal article or thesis using LaTeX - Lawrence Yule](https://images.openai.com/static-rsc-4/-pN9dK-Vbo1G_7e-bDxIIW9NJa0hlGGOV6ZFUYkexNxD-ZzD3HJQRxPvQQzdk8xCXMtA07gd_q-Wv1ppm3FjM6YzGfYsdWq6_wenU7wIxW-t-R4dO2zFN9oQy-BXYIV3DtfE6bowGPKej3wTCkJSTI4UYDcq4ECD8RZE9HjcqwA?purpose=inline)

**案例 A：互联网知识数据**

网页、论文、代码仓库、数学教材。

用于 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE。

[The Ultimate 2 Week Italy And Croatia Coastal Itinerary 2026](https://images.openai.com/static-rsc-4/NV8vFMI5MSsjIHh8SDuFSG5Ws6HU6E-Jep-ZXhRuuZoXyirpol72Yz0yG8TkmcKC7luYEnKYcDnXS97OpMRvaXnYCIGEXmiELlcYaHlr1hqt9dsmX9QbW3XB0YtaSw3PpCO26YF9wvoN5C-6lm2gw4oIHBkJoH9UnhuIulJGr_c?purpose=inline)

**案例 B：图像与视频数据**

原始图像、长视频、编辑前后图像、运动信息。

用于图像生成、图像编辑、视频生成。

[Layering Sounds For Added Depth In Music Production – SuperHeroSamples](https://images.openai.com/static-rsc-4/MyMybJSWc_J02dXDudgL7t34OALnqgQEEWwY-Kw1W46RpaGC6WlAZA8RlfC7_R4QR5DzNhWuGw3VABNo-f7n7hSkD03h6tkKE-8oBKs1BMqTdU3PM9K9LOXylo4-ZQHcO2_GT6FWHA86wwnk2JquuLH9DtvOJqZPDpbuBp5nsO0?purpose=inline)

**案例 C：语音与音乐数据**

歌曲波形、歌词、人声、伴奏、节奏与曲式。

用于语音、音效和音乐生成。

**案例 D：物理世界数据**

机器人视频、动作、位置、速度、传感器数据。

用于世界模型与具身智能。

这四组数据贯穿全文，而不是每个技术点重新寻找一个无关的例子。下面具体展开每个小节应该如何写。

## 大模型数据流水线

这一小节主要解决两个问题：数据为什么能够影响模型能力，以及现代数据流水线究竟如何执行。

### 数据质量如何影响训练效率？

保留最初稿中 Data Scaling 和 Data Efficiency 的内容，与第一章的 Scaling Law 做交叉引用。

直接用真实开源数据工程案例切入。

例如 NVIDIA Nemotron-CC，通过传统数据清洗、质量分类器集成和生成式数据精炼，最终构建了 6.3T Tokens 的数据集，其中包含 4.4T 全局去重后的原始 Tokens 和 1.9T 合成 Tokens。

NVIDIA ADLR+1

#### Nemotron-CC 训练数据构成

**6.3T Tokens**

4.4T

1.9T

原始去重数据

**69.8%**

生成式精炼数据

**30.2%**

数据来源：Nemotron-CC 官方技术报告。不是所有模型推荐采用的固定数据配比。

这个案例能够自然引出一个问题：传统数据过滤只是在做减法，而生成式数据精炼可以利用计算资源重新构建更具学习价值的数据。

但数据质量最终是否有效，仍然需要训练实验验证。

建议展示如下实验关系，而不是编造具体的 Loss 数值。

原始数据

过滤后数据

高效用数据

图 5.1-2：在受控训练条件下，数据配方可能改变模型收敛速度和目标能力所需的训练计算量。实际曲线应来自 DCLM、FineWeb 等公开实验。

### 数据 Pipeline 到底在处理什么？

![数据流水线的五类算子](images/operators.png)

![从原始媒体到模型训练样本的处理链](images/media-path.png)

这里引入贯穿案例 A。

假设 Common Crawl 中存在下面一条原始网页记录：

```
<html>
  <nav>首页 | 新闻 | 广告</nav>
  <article>
    <h1>Transformer 注意力机制</h1>
    <p>Attention 通过计算 Query 与 Key 的相关性，
       对 Value 进行加权聚合。</p>
    <pre>softmax(Q @ K.T / sqrt(d)) @ V</pre>
  </article>
  <footer>相关推荐 | 联系我们</footer>
</html>
```

经过完整的 Pipeline 后，这条数据会发生以下变化。

**Raw Data**

HTML、导航栏、广告、正文、代码、URL

**Parsed Data**

Transformer 注意力机制 + 技术正文 + 公式代码

**Cleaned Data**

去除广告、无效字符；识别中文；检查重复文档

**Curated Data**

领域：AI；难度：中等；教育价值：高（待验证）

**Training Sample**

结构化技术文档、来源、质量标签、数据版本

**Training-ready Data**

Token IDs、文档边界、数据分片与索引

这样的例子应该成为文章开头的核心内容，而不是先给出二三十个数据处理术语。

接下来，同样的 Pipeline 抽象可以应用于视频、音乐和物理世界数据。

### 数据流水线的规模与吞吐

这里保留最初稿的工程计算，并使用 LLMSys 两类贯穿模型。

#### 交互仿真 A：从原始语料到训练 Tokens

各阶段保留率均为教学假设，可以调整参数观察数据量变化。

原始语料容量

**100 TB**

正文提取保留率

**60%**

清洗保留率

**85%**

去重保留率

**75%**

质量筛选保留率

**50%**

平均 Bytes / Token

**4.0**

原始数据

100.00 TB

正文提取

60.00 TB

清洗

51.00 TB

去重

38.25 TB

质量筛选

19.13 TB

最终语料容量

**19.13 TB**

估算语料 Token 总量

**4.781T**

50B Dense 对应 Tokens / 参数

**95.6**

500B MoE 对应 Tokens / 总参数

**9.6**

假设采用十进制 TB、未压缩文本容量。这里只计算语料库规模，不等于训练实际消耗的 Token 数量，也不直接推导 MoE 的计算最优数据量。

这就把原稿中的数据规模、数据保留率、Token Budget、模型参数规模串了起来。

参考资料建议采用 [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb?utm_source=chatgpt.com)、[DCLM](https://arxiv.org/abs/2406.11794?utm_source=chatgpt.com) 和 [Nemotron-CC](https://research.nvidia.com/labs/adlr/Nemotron-CC/?utm_source=chatgpt.com)。

## 数据解析、清洗与去重

这一小节应该是整篇文章技术深度最强的部分之一。

不需要按照 HTML、PDF、图片、视频、音频分别罗列十几种工具，而是通过三个具体的技术问题，将它们串起来。

### 如何从原始数据恢复有价值的信息？

不同类型数据在进入训练系统之前，都需要恢复它自身的结构。

原始网页：正文混合导航和广告

结构化正文：保留标题、段落与公式

PDF：双栏正文、公式与图表

阅读顺序与文档结构恢复

图 5.1-3：网页、PDF 和视频的数据解析，本质上是在恢复原始信息的结构。

这里建议真正展开两个算法案例：

一个是 HTML 正文提取与 VLM 文档解析的对比，另一个是视频镜头切分。

从这两个案例自然引出传统解析器、专业小模型和大模型的协作关系。

### 为什么大规模数据去重不能只用 Hash？

假设有四篇文本：

| 文档 | 内容                                 | 判断       |
| -- | ---------------------------------- | -------- |
| A  | Transformer 使用 Attention 建模序列关系    | 原始文档     |
| B  | Transformer 使用 Attention 建模序列关系    | 完全重复     |
| C  | Transformer 通过 Attention 建模序列关系    | 近似重复     |
| D  | Transformer 的 Attention 复杂度与序列长度相关 | 相关但提供新知识 |

精确 Hash 能找到 A 和 B，但不一定能找到 A 和 C。Embedding 能发现 D 与 A 语义相关，但不能因此直接删除 D。

因此需要建立三个层次的去重。

图 5.1-4：精确去重、近似去重和语义去重的区别。

这一部分一定要保留最初稿的 MinHash LSH 数学原理，而且需要真正解释 Signature 和 Banding 的计算过程。

例如，将文档转换为 N-gram 集合：

\\[ A=\\{a,b,c,d,e\\},\quad B=\\{a,b,c,d,f\\} \\]

那么 Jaccard 相似度为：

\\[ J(A,B)=\frac{4}{6}=0.667 \\]

MinHash 通过多个哈希函数估计这种集合相似度，而 LSH 利用分桶减少需要进行相似度比较的候选文档数量。

当签名长度为 \\(k=br\\) 时，至少有一个 Band 匹配的概率为：

\\[ P(s)=1-(1-s^r)^b \\]

#### 交互仿真 B：MinHash LSH 候选概率

[MinHash LSH 候选概率交互仿真](images/pipeline-lab.html#lsh)

固定签名长度 K = 128

8×1616×832×464×2

文档 Jaccard 相似度

**0.80**

8 Bands × 16 Rows

16 Bands × 8 Rows

32 Bands × 4 Rows

64 Bands × 2 Rows

进入候选集合的概率

**94.70%**

候选概率达到 50% 的相似度

**0.674**

基于理想独立 MinHash 的概率模型。进入候选集合不代表最终判定为重复文档。

这种内容才是原稿真正值得保留的算法深度。

### MinHash LSH 如何扩展到数十亿篇文档？

算法介绍完后，不能立即跳到下一个名词，应该继续介绍它的分布式实现。

图 5.1-5：分布式 MinHash LSH 的执行过程。局部签名计算容易并行，但跨节点分桶需要 Shuffle。

![分布式 MinHash 签名、Shuffle 和分桶](images/shuffle.png)

假设处理 10 亿个文档，每个文档使用 128 个 64-bit Hash 值。

仅 MinHash 签名数组就需要：

\\[ 10^9\times128\times8 =1.024\ \mathrm{TB} \\]

若使用 16 Bands，每个 Band 记录一个 64-bit Band Key 和一个 64-bit Document ID，理论上的原始分桶记录量约为：

\\[ 10^9\times16\times16 =256\ \mathrm{GB} \\]

实际还需要考虑序列化开销、分区、临时文件、索引和候选对数量。

这才是《大模型系统》应该关注的数据工程问题：**不仅知道算法，还知道算法如何映射到计算、存储和网络资源。**

最后再将去重原理扩展到图像 pHash、视频关键帧和时序特征、音频指纹及语义 Embedding，并解释不同模态的误删风险。

这一节的主要参考实现应为 DataTrove、FineWeb 和 NeMo Curator。

## AI 数据评价与精炼

这一小节要解决的问题是：**去重之后的数据，并不一定是高质量数据；而低质量数据，也不一定没有利用价值。**

因此，建议按照从质量识别到数据修复的技术演进展开。

### 数据质量究竟应该如何评价？

首先通过四条具体数据建立读者的认知。

| 样本             | 特征          | 是否有价值    |
| -------------- | ----------- | -------- |
| A：结构完整的数学教材    | 正确、连贯、知识密集  | 高        |
| B：专业芯片故障日志     | 语法不完整、符号较多  | 对特定领域有价值 |
| C：语言流畅但事实错误的文章 | 可读性高、事实错误   | 低        |
| D：包含广告的技术论文转载  | 核心信息可靠、格式杂乱 | 可以修复     |

如果仅使用长度、符号比例、困惑度等传统规则，B 可能被误删，C 可能被保留，D 可能被直接丢弃。

这就是 AI 数据清洗存在的必要性。

建议从原稿的四个主要质量维度展开：正确性、多样性、难度和信息密度，再结合生成模型引入条件对齐、时间一致性和物理一致性。

### 从 KenLM 到 LLM-as-Judge

清洗工具的演进见下图。下文按验证手段划分质量评价方法，其中外部执行验证与图中的 Agentic 工作流是两个不同维度。

![数据清洗工具从规则、专用模型、基础模型到 Agentic Data Cleaning 的演进](images/quality-tools.png)

技术演进可以归纳为以下四层。

Level 1 · 规则与统计特征

**长度、符号比例、重复率**

识别明显错误和格式异常

Level 2 · 轻量模型

**KenLM、FastText、质量分类器**

语言识别、连贯性与领域分类

Level 3 · 基础模型

**LLM、VLM、Audio Model**

事实、语义、指令和时序判断

Level 4 · 外部验证

**Compiler、Unit Test、SymPy、Simulator**

通过实际执行或形式化规则验证

以上四类质量评价方法可以组合使用。

KenLM 和 Perplexity 仍然应该介绍，因为这是理解早期语言数据评价的基础。

\\[ \mathrm{PPL}(x)= \exp\left(-\frac{1}{T} \sum\_{t=1}^{T}\log p(x_t\mid x\_{\<t})\right) \\]

但是要明确，PPL 测量的是文本在某个 LLM 下的预测难度，不直接测量真实性、教育价值或知识密度。

尤其是数学公式、代码、低资源语言等数据，如果使用普通自然 LLM 评价，容易产生系统性偏差。

接下来引出 FineWeb-Edu 的技术路线：让更强的大模型生成质量标签，再训练轻量级分类器进行大规模数据评分。

![LLM Judge 标注与轻量分类器评分](images/judge.png)

FineWeb-Edu 的公开数据说明披露，对 15T Tokens 的 FineWeb 数据执行分类，消耗了约 6,000 H100 GPU 小时。

HuggingFaceFW/fineweb-edu at v1.0.0

这组真实数据非常适合引入系统分析：

被评分的语料规模

**15T**

Tokens

质量分类计算开销

**6,000**

H100 GPU-hours

按公开数据量和 GPU 小时简单折算，平均约为 69.4 万语料 Tokens/GPU·s。这个数字是语料规模与 GPU 时间的归一化比率，不等于分类模型原生的 Token 推理吞吐。

比起介绍大量分类器名称，我更建议深入分析这种真实数据工程方案。

### 为什么需要小模型与大模型协同？

假设需要处理 1 亿条数据：

- 简单规则负责过滤明显异常。
- 小模型对剩余样本进行全量评分。
- 大模型负责判断小模型不确定的样本。
- 外部验证器负责需要严格正确性的任务。

图中的轻量评分器按置信度决定直接通过、交给 LLM/VLM 复核，或将样本隔离。下文用假设成本说明这种级联策略。

![大小模型协作的数据路由示例](images/cascade.png)

如果小模型处理全部数据的成本为 \\(Nc_s\\)，大模型处理比例为 \\(p\\)，则总成本为：

\\[ C\_{\mathrm{cascade}}=Nc_s+pNc_l \\]

其中 \\(c_s\\)、\\(c_l\\) 分别表示小模型和大模型的单位处理成本。

#### 交互仿真 C：AI 数据清洗成本

大模型相对小模型的单位成本

**100 倍**

进入大模型复核的数据比例

**25%**

直接使用大模型

**100%**

大小模型级联

**26.0%**

小模型成本

大模型成本

相对全量大模型方案

**节省 74.0%**

这是成本模型，不代表相同质量下的真实收益。正式实验还需要测量误删率、误留率、置信度校准和人工复核成本。

这就是 AI 数据工程中很实际的技术问题：在满足质量约束的前提下，选择合适的算子和模型，而不是一味使用能力最强的大模型。

### 从数据过滤到生成式数据精炼

![从规则清洗到训练反馈驱动的精炼](images/curation.png)

以前的数据流水线主要做减法，而现在开始利用生成模型做加法。

原始网页内容（教学示例）

Transformer教程！！注意力就是QK乘起来然后softmax再乘V。点击链接领取课程，更多精彩内容请关注……

**传统过滤**

广告比例过高

删除整个样本

**生成式精炼**

提取知识并修复表达

保留有效信息

精炼后的文本

Transformer 的注意力机制首先计算 Query 与 Key 的相关性，再通过 Softmax 得到注意力权重，最后对 Value 进行加权求和。

**Verifier**

是否引入原始文档不包含的事实？是否改变原始技术含义？是否保留关键公式？

这里以 Nemotron-CC 的分类器集成和生成式重写为主要案例，并进一步将重写技术扩展到图像 Recaption、视频时序描述、音乐歌词补全等任务。

本小节的技术重点应该是 **Filter → Annotate → Repair → Generate → Verify**，而不是罗列不同的 AI 模型名称。

## 面向学习目标的数据构造

这里把上一版关于不同生成模型的数据工程内容融合进来，但不再按照模型介绍模型，而是按照训练监督信号的构造方式展开。

我建议选择四类具有代表性的技术问题。

### 条件生成：怎样建立条件与目标之间的对应关系？

![图像数据 Decode、标注与训练条件构造](images/image-condition.png)

以图像生成为例。

[Red Coffee Cup with Saucer on Wood Table in Sun](https://images.openai.com/static-rsc-4/CRMpGvqecOJXMT6rG9rtKaVlSmuB8_DIm5V_IF_zV-oP_IE3brgUvqSsIJUmzmoe8xSTRjEvCNstxutO0AcS9tmwiIHIU7huzyyFM3ixHbUITqPfxd1C1un_ibvhtnMNEOPx7XU4kcCufIrwnpXw0iaaU7_vth3MonCOuhD1X33NE1yDjS5Jf0UQeBCxM1V1?purpose=inline)

目标图像

普通 Caption

一个红色杯子。

细粒度 Caption

红色陶瓷杯放在木质桌面上，左侧窗户投射柔和的自然光，采用近景构图。

教学示意：条件描述需要与真实图像内容一致。

对于生成模型，描述不仅需要识别物体，还需要包含构图、光线、材质、相对位置、风格等生成条件。

但是如果生成的 Caption 描述了图像中不存在的物体，即使语言质量很高，也不是合格的训练标签。

可以用 CLIP 相似度引入最基本的跨模态对齐：

\\[ q\_{\mathrm{align}}= \frac{f_I(I)^\top f_T(c)} {\\|f_I(I)\\|\\,\\|f_T(c)\\|} \\]

然后指出 CLIP 全局相似度的局限：不能充分判断数量、空间关系、复杂文字和细粒度属性。

因此现代数据工程需要结合 VLM、OCR 和任务专用验证器。

这一部分推荐 Qwen-Image 的数据构建报告，以及 DataComp 的数据选择实验。

### 编辑生成：怎样构造变化前后的训练关系？

图像编辑不是普通的 Image-Text Pair。

它需要明确哪些内容应该改变、哪些内容应该保持。

需要改变

车身颜色

需要保持

背景、车身结构、位置、构图

图 5.1-8：图像编辑训练三元组示意。

![图像编辑训练三元组](images/car-edit.png)

为了构建这种数据，需要一条特殊的 Pipeline。

![从区域检测、指令生成到 VLM 验证的图像编辑训练数据流水线](images/editing.png)

这不是虚构的技术方向。ImgEdit 的公开项目采用 VLM、检测模型、分割模型以及任务相关的图像填充和后处理，构造图像编辑训练数据。

GitHub+1

这里应该进一步讲解 Generator–Verifier 机制及非编辑区域的保持约束，而不是深入介绍 Diffusion 模型本身。

### 时序生成：怎样恢复视频和音乐的时间结构？

我建议把视频和音乐放在一起比较，因为它们都需要处理时间维度，但又具有不同的时序约束。

**视频：动作和镜头时间轴**

**音乐：歌词、节奏与曲式时间轴**

视频关注动作与镜头切分，音乐关注节拍、歌词与曲式。

对于视频生成，重点分析：

- 为什么需要镜头切分和连续 Clip。
- 如何区分相机运动和物体运动。
- 如何构造时间相关的 Caption。
- 如何识别闪烁、跳帧和对象身份变化。

![人物走向箱子的四帧示例及普通 Caption 与时序描述的对照](images/motion-caption.png)

例如视频光流的平均运动幅度：

\\[ m_t=\frac{1}{HW}\sum\_{u,v} \\|\mathbf F_t(u,v)\\|\_2 \\]

可以用于运动分析，但不能直接等同于视频质量。

建议以 NeMo Curator 的真实视频处理 Pipeline 为例。它公开了视频切分、编码、运动和美学过滤、Embedding、Caption 和语义去重等处理阶段，足以形成一个完整的工程案例。

![从原始视频到训练片段](images/video-clips.png)

NeMo Curator+1

在构造好视频训练片段后，还可以比较原始 RGB 帧与 VAE 潜变量的表示体积。图中的参数和结果用于教学估算。

[RGB 与 VAE Latent 表示体积交互仿真](images/pipeline-lab.html#video)

对于音乐生成，则重点分析如何把完整歌曲转换为包含歌词、曲式、节拍和音乐描述的结构化样本，并引入 SongPrep、SongGen、ACE-Step 等项目作为专项参考。

![歌曲波形、曲式、歌词和节拍](images/song-timeline.png)

![分阶段音乐解析与端到端 AI 解析](images/song-parsing.png)

### 世界模型：如何构造动作与未来观测之间的关系？

世界模型的数据不仅要求视觉和时间一致性，还需要保证状态、动作与环境变化之间的对应关系。

图 5.1-10：机器人多传感器数据与动作条件预测样本的构造。

![物理世界数据源与动作条件样本](images/world-data.png)

![机器人相机、状态和动作的时间对应](images/robot-clock.png)

假设相机为 30 FPS，机器人状态采样为 100 Hz，动作控制频率为 50 Hz，如何将三个不同采样率的数据组织成同一个训练 Episode？

这应该是具体讲解的技术问题。

例如，对于时间偏差 \\(\Delta t\\) 和匀速运动 \\(v\\)，对应的空间误差为：

\\[ \Delta x=v\Delta t \\]

#### 交互仿真 D：世界模型的时序对齐误差

机械臂运动速度

**0.5 m/s**

观测与动作的时间偏差

**60 ms**

观测位置

**0 mm**

偏移后位置

**30.0 mm**

匀速运动假设下的教学仿真。真实机械臂还涉及加速度、旋转和传感器时钟漂移。

这样，读者就能理解为什么一个视觉质量很高的视频，如果与动作标签错位，仍然可能是低质量世界模型数据。

这一部分可以采用 LeRobotDataset、Cosmos-Predict 和 Cosmos-Transfer 的工程设计作为参考。

这一节最终应该形成以下统一认知：

| 学习关系     | 典型模型  | 数据工程的核心任务  |
| -------- | ----- | ---------- |
| 上下文与预测目标 | LLM   | 信息完整性与知识质量 |
| 条件与目标内容  | 图像生成  | 条件标注与语义对齐  |
| 变化前后关系   | 图像编辑  | 主动构造与保持约束  |
| 时间与事件关系  | 视频、音乐 | 时序结构和跨模态对齐 |
| 动作与状态变化  | 世界模型  | 时间同步和物理验证  |
| 行为与任务结果  | Agent | 轨迹记录与执行验证  |

**这张表比简单罗列不同模态有哪些数据处理工具更加重要。** 它建立了模型学习目标与数据工程技术之间的关系。

## Agentic 数据流水线

这一节我认为应该重点写，而且要通过一个完整案例，让读者看到 Agent 到底改变了什么。

不能只是介绍 Planner Agent、Cleaning Agent、Verifier Agent 等角色名称。

### 从固定流水线到动态流水线

**传统数据 Pipeline**

**Agentic Data Pipeline**

图 5.1-11：Agent 改变的是 Pipeline 的规划与优化方式，底层执行依然依赖专业模型和分布式算子。

![固定流水线与 Agentic 数据流水线对比](images/agent-planes.png)

现代数据 Agent 应当主要工作在三个粒度：

| 工作粒度           | Agent 的任务            |
| -------------- | -------------------- |
| Dataset Level  | 分析整个数据集的质量、分布与能力覆盖   |
| Pipeline Level | 自动组合算子、设置参数、修改处理流程   |
| Sample Level   | 对困难样本执行复杂标注、修复、生成与验证 |

对于海量数据，应该优先在 Dataset Level 和 Pipeline Level 使用 Agent，而不是无差别地对每个样本执行复杂 Agent Loop。

### 一个完整的 Agent 数据工程案例

![Data Agent 的配方迭代与独立评估](images/agent-loop.png)

假设我们希望构建一个视频生成训练数据集，拥有 100 万个原始视频，需要保留运动自然、主体稳定且描述准确的数据。

下面展示一个完整的教学案例。

#### 交互案例：Data Agent 如何优化 Pipeline

模拟工作流，保留率为教学假设，不是实际测试结果。

123456

#### 数据分析

分析原始视频分布与质量问题。

Agent 调用的处理任务

`profile(video_dataset, sample_size=10000)`

执行结果发现多镜头视频、重复视频和低运动幅度的视频。

Agent 的下一步决策Agent 决定先切分镜头，再进行运动评价与语义去重。

上一步下一步

这里就可以很自然地引出 Agent 的技术实现，包括 Operator Registry、Tool Calling、DAG Generation、Pilot Execution、Feedback 和 Recipe Optimization。

我建议正文重点分析三个不同层次的开源项目：

| 项目                                                                                               | 重点研究内容                       |
| ------------------------------------------------------------------------------------------------ | ---------------------------- |
| [DataFlow](https://github.com/OpenDCAI/DataFlow?utm_source=chatgpt.com)                          | Agent 如何选择算子、生成和编排 Pipeline  |
| [Cosmos Data Factory](https://github.com/NVIDIA/cosmos-data-factory?utm_source=chatgpt.com)      | Agent 如何组织物理世界数据的检索、标注、扩增与生成 |
| [Data-Juicer ADE](https://github.com/datajuicer/agentic-data-engineering?utm_source=chatgpt.com) | Agent 如何根据受控训练实验反馈优化数据策略     |

其中 Data-Juicer ADE 的核心研究方向已经不仅是自动执行数据清洗，而是让 Agent 在固定训练和评价协议下，根据实验反馈持续构建和修改数据策略。

GitHub

这三个案例分别对应自动化数据工程、生成式数据工程和自主数据工程研究，能够很好地体现技术演进。

## 数据交付与训练反馈

最后一小节重新回到最初稿中的分布式系统、数据存储和训练反馈问题。

这是《大模型系统》区别于普通大模型算法教材的地方。

### 数据流水线如何成为一个异构计算系统？

一条视频数据 Pipeline，可能同时包含：

图 5.1-12：异构数据流水线及其吞吐瓶颈示意。

这时系统应该如何分配 CPU、GPU 和存储资源？是否需要增加 GPU Worker？是否能够通过 Batch Inference 和异步调度提高吞吐量？

设第 \\(i\\) 个处理阶段的 Worker 数量为 \\(m_i\\)，每个 Worker 的处理能力为 \\(\mu_i\\)，则在没有样本过滤的简化流水线中：

\\[ T\_{\mathrm{pipeline}} =\min_i(m_i\mu_i) \\]

如果存在过滤，则需要进一步将各阶段吞吐统一换算为原始输入样本速率，不能直接取不同口径的最小值。

#### 交互仿真 E：数据流水线的资源分配

VLM 标注 Worker 数量

**1**

数据读取

120 Clips/s

视频 Decode

80 Clips/s

质量分析

65 Clips/s

VLM 标注

瓶颈

20 Clips/s

数据写入

100 Clips/s

端到端吞吐量

**20**

Clips/s

处理 100 万个 Clips

**13.89 h**

教学假设：各 Worker 线性扩展、无过滤、无额外调度开销、稳态执行。实际系统需要考虑数据传输、GPU 竞争与队列积压。

这部分可以结合 NeMo Curator 的实际系统设计。

NeMo Curator 的公开实现采用 Ray 等分布式执行机制组织不同数据处理阶段，并根据阶段吞吐需求进行资源配置。其视频处理文档也介绍了中间数据传输、分布式对象存储及最终数据写入。

NeMo Curator+2

这一案例比简单介绍 Spark、Ray、HDFS、S3、Checkpoint 等名词更有意义，因为它告诉读者这些技术到底解决什么问题。

### 数据如何交付给训练系统？

应该展示从原始数据到最终训练数据的存储变化。

Raw Storage

crawl.warc

image.jpg

video.mp4

song.wav

原始数据和来源信息

Intermediate Storage

parsed.parquet

embedding.bin

quality.json

解析、评分、标注与中间结果

Curated Dataset

shard-001.tar

shard-002.parquet

manifest.json

经过验证的训练样本

Training Dataset

tokens.bin

index.idx

dataset_config.yaml

模型专用训练格式与数据集索引

图 5.1-13：数据处理不同阶段的存储对象。最终格式随训练框架和模态变化，并非所有模型都输出 tokens.bin。

这里同时引入 Manifest、数据版本、模型版本、Prompt Version、数据来源、Hash 和 Lineage。

![Raw v1、Clean v2、Curated v3 通过 Dataset Manifest 关联来源、算子版本、参数、Hash 和父样本](images/lineage.png)

尤其当 Agent 能够自动修改处理策略时，数据配方的冻结和版本管理就变得更加重要，否则不同训练实验之间无法进行可靠比较。

PII、版权、Benchmark Contamination 和数据溯源也融入这里及前面的清洗阶段，而不再单独写成一大段宏观治理概论。

### 如何证明数据 Pipeline 真正有效？

这是文章的最后一个技术问题。

假设分别通过规则过滤、AI 精炼和 Agent 优化构建三个训练数据集。

图 5.1-14：使用受控训练实验评价不同数据流水线的实际价值。

![受控代理训练的数据方案对照](images/utility.png)

这就自然引出 Data Quality 和 Data Utility 的区别。

\\[ \theta\_\pi= \operatorname{Train}(\theta_0,\mathcal D\_\pi,B) \\]

\\[ U(\pi)= \operatorname{Eval}(\theta\_\pi,\mathcal D\_{\mathrm{test}}) \\]

其中 \\(\pi\\) 代表数据处理配方，\\(B\\) 代表固定训练预算。

数据流水线本身评价的是正确性、保留率、覆盖率和处理成本，而 Data Utility 评价的是数据对模型能力的实际贡献。

最终比较的不应该只有模型准确率，还应该考虑：

\\[ C\_{\mathrm{total}}= C\_{\mathrm{curation}}+ C\_{\mathrm{training}} \\]

如果 AI 精炼消耗了大量 GPU 资源，但训练效率没有提升，甚至模型泛化能力下降，那么这个数据处理方案并不成功。

这也是整篇文章最后应该形成的闭环。

## 章节边界与验证

仍然需要控制两个风险：一是不能让 5.1 的多模态案例与 5.4 多模态数据大量重复；二是正式撰写 reference.md 时，需要逐篇核验公开技术报告的实验条件与实现细节。本轮的交互仿真是数学模型或教学案例，并未实际运行这些开源数据流水线。

我认为这一稿真正需要保留的核心，是如下叙事顺序：

**原始数据如何变成有效信息 → 如何评价信息 → 如何利用 AI 修复和创造信息 → 如何构造模型需要的学习信号 → 如何利用 Agent 优化整个过程 → 如何证明数据真正提升了模型能力。**

这样写出来才是一篇有技术深度、有具体算法、有工程计算、有现代技术进展的《大模型系统》文章，而不是一份数据工程知识点百科。

## REFERENCE 资料与阅读定位

- **数据集** [数据集与技术说明](<https://huggingface.co/datasets/HuggingFaceFW/fineweb?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **原始论文** [DCLM](<https://arxiv.org/abs/2406.11794?utm_source=chatgpt.com>) — 和 Nemotron-CC。

- **官方技术资料** [官方研究页面](<https://research.nvidia.com/labs/adlr/Nemotron-CC/?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **开源项目** [DataFlow](<https://github.com/OpenDCAI/DataFlow?utm_source=chatgpt.com>) — 原文对应：Agent 如何选择算子、生成和编排 Pipeline。

- **开源项目** [Cosmos Data Factory](<https://github.com/NVIDIA/cosmos-data-factory?utm_source=chatgpt.com>) — 原文对应：Agent 如何组织物理世界数据的检索、标注、扩增与生成。

- **开源项目** [开源项目](<https://github.com/datajuicer/agentic-data-engineering?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **原始论文** [论文](<https://arxiv.org/abs/2412.02595?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **开源项目** [开源代码](<https://github.com/NVIDIA-NeMo/Curator?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **官方文档** [视频处理文档](<https://docs.nvidia.com/nemo/curator/curate-video/process-data?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **开源项目** [开源项目](<https://github.com/PKU-YuanGroup/ImgEdit?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **开源项目** [开源项目](<https://github.com/tencent-ailab/songprep?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。

- **开源项目** [Cosmos Cookbook](<https://github.com/NVIDIA/cosmos-cookbook?utm_source=chatgpt.com>) — · LeRobot。

- **开源项目** [LeRobot](<https://github.com/huggingface/lerobot?utm_source=chatgpt.com>) — 对应原文「5.1 数据流水线 Pipeline」中的相关机制或论述。研究物理世界视频、仿真数据扩增、多传感器数据、动作条件与机器人 Episode 构建。

- **原始论文** [Penedo 等，The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale（NeurIPS 2024）](<https://arxiv.org/html/2406.17557>) — FineWeb 数据构造中 MinHash 去重流程及 FineWeb-Edu 专节。查处理流程中的网页正文抽取、过滤、去重及质量消融；FineWeb-Edu 单独检查分类器标签、阈值和保留规模。研究网页采集、传统清洗、MinHash 去重、模型质量分类与受控训练实验。作为贯穿文本数据案例的主要依据。

- **开源项目** [Hugging Face，Datatrove — Data Processing Pipeline](<https://github.com/huggingface/datatrove>) — README「Full pipeline」与其 reader、writer、executor 示例。定位 README 的 pipeline、executor 和示例配置，追踪 reader → filter → writer，并区分单机和分布式执行。

- **开源源码** [Hugging Face，Datatrove — MinHash Deduplication](<https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py>) — README「Full pipeline」与其 reader、writer、executor 示例。静态读签名、分桶、聚类与去除的类和各阶段输入输出，区分近似检测和精确文档哈希；链接指向项目主分支上的文件。

- **原文图源** [Writing a journal article or thesis using LaTeX - Lawrence Yule](<https://images.openai.com/static-rsc-4/-pN9dK-Vbo1G_7e-bDxIIW9NJa0hlGGOV6ZFUYkexNxD-ZzD3HJQRxPvQQzdk8xCXMtA07gd_q-Wv1ppm3FjM6YzGfYsdWq6_wenU7wIxW-t-R4dO2zFN9oQy-BXYIV3DtfE6bowGPKej3wTCkJSTI4UYDcq4ECD8RZE9HjcqwA?purpose=inline>) — 原文「建立整篇文章的贯穿数据案例」中的图源或展示入口。

- **原文图源** [The Ultimate 2 Week Italy And Croatia Coastal Itinerary 2026](<https://images.openai.com/static-rsc-4/NV8vFMI5MSsjIHh8SDuFSG5Ws6HU6E-Jep-ZXhRuuZoXyirpol72Yz0yG8TkmcKC7luYEnKYcDnXS97OpMRvaXnYCIGEXmiELlcYaHlr1hqt9dsmX9QbW3XB0YtaSw3PpCO26YF9wvoN5C-6lm2gw4oIHBkJoH9UnhuIulJGr_c?purpose=inline>) — 原文「建立整篇文章的贯穿数据案例」中的图源或展示入口。

- **原文图源** [Layering Sounds For Added Depth In Music Production – SuperHeroSamples](<https://images.openai.com/static-rsc-4/MyMybJSWc_J02dXDudgL7t34OALnqgQEEWwY-Kw1W46RpaGC6WlAZA8RlfC7_R4QR5DzNhWuGw3VABNo-f7n7hSkD03h6tkKE-8oBKs1BMqTdU3PM9K9LOXylo4-ZQHcO2_GT6FWHA86wwnk2JquuLH9DtvOJqZPDpbuBp5nsO0?purpose=inline>) — 原文「建立整篇文章的贯穿数据案例」中的图源或展示入口。

- **原文图源** [Red Coffee Cup with Saucer on Wood Table in Sun](<https://images.openai.com/static-rsc-4/CRMpGvqecOJXMT6rG9rtKaVlSmuB8_DIm5V_IF_zV-oP_IE3brgUvqSsIJUmzmoe8xSTRjEvCNstxutO0AcS9tmwiIHIU7huzyyFM3ixHbUITqPfxd1C1un_ibvhtnMNEOPx7XU4kcCufIrwnpXw0iaaU7_vth3MonCOuhD1X33NE1yDjS5Jf0UQeBCxM1V1?purpose=inline>) — 原文「条件生成：怎样建立条件与目标之间的对应关系？」中的图源或展示入口。

- **原文图源** [Noteworthy LLM Research Papers of 2024 | Sebastian Raschka, PhD](<https://images.openai.com/static-rsc-4/AvpokKmVYfVmuaNRrV8soOIZYogFFx7S9nr1PjLTvu5-odK5lsrU983n1TiDQGFkB4CDJpooucUfSiMA6b4YLpOUkLeJj3HplkOqzlHlk8LbvN8DdEgA54TyY05qDoDMUh--cGsyyH49EdN-0yevmnkzMStfmFP8B5gMCCnywY4?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。

- **原文图源** [Nemotron-CC: Enhanced Common Crawl Dataset | PDF | Applied Mathematics](<https://images.openai.com/static-rsc-4/xVdrDkG11TNvYyNY8_NJUaoX4OoiuOn-UXkQuhqSR3wzPhI_WoWGKxb-0lqbkFtgiDxdxn1P13Uy_uKDil0y07ddbOKBaniXmJjxLIw9tCQrXLfVyYezBx5rZZ58yVD50bAnDgwXEosgPfw34Dju6_YgPuJTxt6SPtvCxLD-8kk?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。重点研究如何从传统数据过滤发展到分类器集成、生成式重写和数据效用评价。

- **原文图源** [ray (@raydistributed) on X](<https://images.openai.com/static-rsc-4/yPBCuZ3oX4gJkvljkFS-6ipo874_1dqRcJd8fkTsXX-WWorBQd-Et3uY07Py3pEmN-N4F5Plq642GgsI5tXCrKx2uQNuvkZ5V_k55YSW8rowXhdqp4jpcBm8hYJBhWIjjZViweE9SLFs46GWntMFwtxyFv3IgJn8TvZPsUeejow?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。

- **原文图源** [NeurIPS Poster ImgEdit: A Unified Image Editing Dataset and Benchmark](<https://images.openai.com/static-rsc-4/4evi4XpdDAYuPXuvt24kvyguk_jbs5lcfXewJ70o0VXI16WVkhjfyrSd0UmStWpu2yq-VjtnTk_-IBnPDpzVTJugPuRy8d-eLQceogvrad05sfFjUs2RQw2TAp7dI92z20-QRvig1NAB01qop1i_2Rvdgxgd04J73ZXKZ24EU5g?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。研究如何利用多个 AI 模型主动构造编辑训练样本，并使用后处理与验证机制保证质量。

- **原文图源** [AI Music Video Generator — VidMuse AI | Free to Start](<https://images.openai.com/static-rsc-4/Is05bWRuwk1Ke111TE9XW0RHpo2vK3Cr-IhIzup35Urb3DFB4izHXVOfUrnNwgaqNGWdkLqpYyzICt5BcQuc4muplF2fTo0V4vuyqBOv0yf2X587rXubCBfqAvbgCu1NVhjVxEWqhw5W3fLHpTikjNny2AbSnsRxINxtKf7nPhE?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。

- **原文图源** [NVIDIA Cosmos — платформа физического ИИ для моделирования реального мира](<https://images.openai.com/static-rsc-4/cRkN6L9Rgt3zCQ0AnrUa-_qnnJ99a-Zhk2kYXszyrfGlIuF8HSdr_tJtw0CVsC5FRQ5oZ_U2blGZbs6B7kfb31kalVgPwXhLO_8T0NlunYTdJqRnFB3NK2XFStWJT40Ghb7fghVUYHgWSFWYaPmgfS_LeAmGOdhaZB1D_Aez0xA?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。

- **原文图源** [🔧 InteRecipe：交互式数据处理配方生成流程 — data-juicer-agents](<https://images.openai.com/static-rsc-4/TaCmMAmnDs94XFZYgzox-dLVxJuOsqPF6k39XO3OGxplyYuRFFxbOHJfncwONk0mxA1tFr9vO8-247ELvR9cqxEX-o61LvtBvuSdOgLJ9F7pQt6Zcv1ItmSxWfwv2FiLHVthFP2x2YJ4nZvCzFK_rOYgCD5OSe1ZjD57IHsZBPk?purpose=inline>) — 原文「5.1 数据流水线 Pipeline」中的图源或展示入口。研究如何将 Agent、数据处理算子和受控训练实验组合为自主数据工程系统。

- **编写说明** [选材与写作说明](#目录大纲) — 我建议不再像上一版那样给出二三十个项目，每个项目只介绍两句话。应该选择少量核心案例深入阅读其算法、处理流程、代码和实验，再用其他项目补充。 NeMo Curator / Cosmos Curator：重点研究完整的多模态数据处理 Pipeline、GPU 加速算子、分布式执行和数据吞吐。这应该成为系统工程部分的主要参考。 SongPrep：研究完整歌曲解析、歌词、曲式与时间戳标注，作为音乐数据工程的核心技术案例。 此外，原来的 KenLM、FastText、DataTrove、Dolma、DCLM、RefinedWeb、SemDeDup、Wan、Qwen-Image、ACE-Step 等项目作为对应技术点的补充参考。 正文不应成为项目列表，而应该用这些项目的真实技术细节支撑每一个核心问题。


### 正文采用的第三方原图

| 来源 | 对应的技术问题 | 本地图版 |
|---|---|---|
| [FineWeb，图 11](https://arxiv.org/html/2406.17557v2#S4.F11) | 达到相同 MMLU 准确率所需的训练 Token | [学习曲线](images/fineweb-mmlu.png) |
| [Nemotron-CC，图 1](https://aclanthology.org/2025.acl-long.123/) | 相同 8B 模型与 1T Token 预算下的配方消融 | [MMLU 比较](images/nemotron-mmlu.png) |
| [ImgEdit，图 2、8](https://arxiv.org/html/2505.20275v1) | 真实单轮编辑、样本制作和模型训练接口 | [样本](images/imgedit-paper-examples.png)、[流水线](images/imgedit-paper-pipeline.png) |
| [Data-Juicer ADE](https://github.com/datajuicer/agentic-data-engineering) | 循环内实验、冻结方案与独立评测 | [研究工作流](images/ade-project-workflow.png) |
| [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) | Task、Stage、Pipeline、Executor 的分工 | [模块架构](images/nemo-curator-architecture.png) |

## 正文配图与算例定位

采集与原始记录示意已并入 [Pipeline 总图](images/pipeline.png)，[DOM 解析对照](images/html-extraction.png)对应注意力页面丢失公式的实例。实际 PDF 版面对照来自 [Nemotron-CC 正式版第 2 页](https://aclanthology.org/2025.acl-long.123.pdf)。FineWeb 的规则增量对应[图 9](https://arxiv.org/html/2406.17557v2#S3.F10.fig1)，教育阈值对应[图 17](https://arxiv.org/html/2406.17557v2#A6.F17)。ADE 的架构图与[提案执行轨迹图 6](https://arxiv.org/html/2610.14238v1#S4.F6)分别说明系统接口、真实配方的父节点和证据复用关系。

多模态正文采用 ImgEdit 真实样本与模型流程，镜头切分、SongPrep、Episode 接入各保留独立案例。VAE 正文实验比较[缓存回本条件](images/pipeline-lab.html#cache)；[视频形状](images/pipeline-lab.html#video)和[传感器时差](images/pipeline-lab.html#clock)保留为可单独操作的补充实验。逐帧与逐通道的表示细节见第 5.4 节。

### 复算入口

以下命令从本节目录运行。教程输入须为 Python 3.12.0 的英文 HTML，原始字节的 SHA-256 为 `a745c7262ec32520f9cdcbc07d750fa3b3b3103163956ba92a98e458e9fe51be`。解析配方的摘要输入为依执行顺序列出的算子名与版本的紧凑 JSON 数组；内容摘要输入为抽取结果的 UTF-8 字节。

```sh
python3.12 -m venv /tmp/pipeline-repro
/tmp/pipeline-repro/bin/pip install trafilatura==2.0.0 lxml==6.2.1
curl -fLsS https://docs.python.org/release/3.12.0/tutorial/floatingpoint.html -o /tmp/floatingpoint.html
/tmp/pipeline-repro/bin/python images/extract_pilot.py /tmp/floatingpoint.html
python3 images/pilot.py
node images/quality-routing.js
node images/pipeline-model.js

# 复算正式出版 PDF 第 2 页的栏间串读
/tmp/pipeline-repro/bin/pip install pdfplumber==0.11.9
curl -fLsS https://aclanthology.org/2025.acl-long.123.pdf -o /tmp/nemotron-acl.pdf
/tmp/pipeline-repro/bin/python images/extract_pilot.py --pdf /tmp/nemotron-acl.pdf
```

[教师标注实验](images/pipeline-lab.html#cost)的数值快照仅保存主机划分、域名后缀指示、九个特征位和原始教师分数。离线重放与页面使用同一份 [分类器](images/quality-routing.js) 和[数据](images/annotation-features.js)。如需从公开数据重建特征，保存[标注集默认训练分割](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations/viewer/default/train)的 Data Studio 分页 `?p=1` 至 `?p=7`（行号 100–799），将七个 HTML 依次传给 [annotation_features.py](images/annotation_features.py)。脚本校验行号完整才输出快照。

评分表中特意纳入了上述路由切片之外的一条高分样本。[训练行 43637，语言反讽练习](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations/viewer/default/train?row=43637)在公开 Parquet 分片和数据查看器中的分数均为 5。
