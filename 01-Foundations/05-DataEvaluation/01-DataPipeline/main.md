# 5.1 数据流水线与质量控制

先从数据获取到训练语料梳理流水线，再展开过滤和去重。清洗结果决定后续的数据配比与训练喂入。

## 大模型数据流水线与质量评价

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/06AlgoData/07DataEngineer/01DataOverview.md)
:::

<!--Copyright © ZOMI 适用于[License](https://github.com/Infrasys-AI/AIInfra)版权许可-->


在 Transformer 架构趋于同质化的今天，Scaling Law（缩放定律）的重心已从单纯的算力堆叠转移至数据质量的博弈。本节旨在揭示数据工程在构建 SOTA 级 LLM 时的核心壁垒。

我们不探讨通用的数据清洗概念，而是以工程实战为视角，解构从 PB 级原始语料到 High-Quality Tokens 的全生命周期闭环。我们将深入探讨分布式去重算法（MinHash LSH）的工程实现、基于 KenLM 的质量过滤策略、动态课程学习（Curriculum Learning）的数据配比原则，以及合成数据（Synthetic Data）在打破数据稀缺性中的关键作用。

### 范式转移到数据

在 GPT-3 时代之前，业界普遍存在一种误区：模型参数量（$N$）是智能涌现的唯一决定因素。然而，随着 DeepMind 的 Chinchilla 研究（2022）以及后续 LIMA（Less Is More for Alignment）的发表，技术风向发生了根本性的逆转。业界开始意识到，模型本质上是一个有损压缩算法，而数据则是被压缩的信息熵。

#### 到数据效能提升模型性能

Chinchilla 的研究核心是找到了训练大模型的最优参数-数据配比（Chinchilla Optimal）。

传统的 Scaling Law 关注 Loss L 如何随参数 N 和训练 Token 数量 D 变化：

$$
L(N, D) \approx \left(\frac{A}{N^\alpha} + \frac{B}{D^\beta} + L_{\text{min}}\right)
$$

**Chinchilla Optimal 的发现：**

在给定计算预算 $C$ 的情况下（$C \approx N \times D$），最优模型应满足 $D \approx 20 \times N$。这意味着，对于一个 7B 参数量的模型，需要大约 1.4T Tokens 的数据才能达到其性能的理论上限。

**数据效能的量化证据（Datablations）：**
训练 LLM 的本质是最小化交叉熵损失。优秀的数据工程可以等效于数百万美元的算力节省。

- **Case A**: 使用未经严格过滤的 CommonCrawl 数据（Raw Web）
- **Case B**: 使用经过 RefinedWeb 流程处理的数据（Deduped + Filtering）

在达到相同 Test Loss $L_{target}$ 的前提下，Case B 所需的训练 FLOPs（浮点运算次数）仅为 Case A 的 40%。这意味着**数据信噪比的提高（熵减）**直接提升了模型的学习效率。这不仅仅是成本问题，更是时间壁垒——谁能更快地清洗数据，谁就能更快地迭代模型。数据质量直接决定了模型在给定算力预算下能达到的性能上限 $L_{\text{min}}$。

#### 核心关注数据重点与工程化指标

在工程实践中，将数据特征拆解为四个正交的维度，这构成了数据管道（Data Pipeline）设计的核心 KPI，也是我们在 LLM 数据工程中的核心关注重点：

| 关注重点 | 工程化定义与指标 | 挑战与技术路径 |
|---------|-----------------|--------------|
| **规模 (Scale)** | Unique Tokens 数量；存储系统的 I/O 吞吐量 (GB/s) | 挑战：存储系统必须支持百亿级小文件的高吞吐随机读写。技术：采用对象存储（S3/Swift）搭配分布式文件系统（HDFS/Ceph）作为缓存层，并使用 Zstandard 压缩格式提高 I/O 效率 |
| **质量 (Quality)** | Perplexity Score (PPL)；S/N Ratio (信噪比)；bad_word_ratio（毒性词汇占比） | 挑战：难以量化和自动化。技术：MinHash LSH 精准去重；KenLM 语言模型进行 PPL 过滤，构建二分类器进行质量打分 |
| **多样性 (Diversity)** | 跨域数据分布熵 (Entropy)；语言覆盖率；代码库与自然语言的比例 | 挑战：避免模型在少数领域过拟合（如 Reddit 风格）或在长尾领域欠拟合。技术：精细的 Data Mixing 策略和动态采样器，确保不同领域数据均匀出现在训练窗口 |
| **时效性 (Recency)** | 数据的平均年龄 (Avg. Age)；从采集到训练的延迟 (Latency) | 挑战：解决 LLM 的"知识截断"和"幻觉"问题。技术：搭建低延迟的 Ingestion Pipeline，并通过 Continual Pre-training 机制，定期注入最新的高质量数据（如最新的 ArXiv 论文、新闻） |

### 数据处理流水线架构设计

构建一个能处理 10T+ Tokens 的流水线，本质上是在构建一个分布式大数据处理系统。这形成了从数据采集到模型价值输出的闭环。

#### 宏观架构视图与全生命周期流程

例如可以采用基于 Apache Spark/Ray Data 等大规模分布式计算框架，将数据流划分为五个串联的 Stage，最终形成一个反馈闭环：

**Ingestion Layer (提取与采集)**

数据处理的起点是提取与采集环节，这一阶段主要从互联网WARC格式快照、Github/GitLab代码仓库以及PDF/LaTeX文档库中获取原始数据。为了高效处理海量信息，Resiliparse与Trafilatura工具专门提取HTML页面的核心正文，而分布式解析器则负责将WARC文件批量解包，通过并行计算能力同步处理数十亿规模的网页数据，确保原始内容的全面获取。

**Preprocessing Layer (预处理与精炼)**

完成原始数据采集后，预处理环节随即展开，核心目标是为后续处理扫清障碍。可以借助FastText等模型完成精细的语言识别与分类，过滤掉非目标语言的内容；同时针对格式杂乱的问题，将PDF与LaTeX文件统一转换为Markdown或纯文本格式，并同步修复过程中出现的编码错误，让数据格式趋于规范。

**Refinement Layer (精炼与去噪)**

经过预处理的文本仍需进一步精炼去噪，这一环节从三个维度提升数据质量：去重方面可以采用MinHash结合LSH算法，实现文档级与行级的双重去重，避免信息冗余；质量过滤则通过启发式规则与KenLM PPL评分相结合的方式，剔除低质量内容；安全与隐私保护上，依靠NER模型精准识别姓名、电话、邮箱等敏感信息并进行擦除，保障数据合规。

**Tokenization & Mixing (序列化与配比)**

精炼后的干净文本将进入序列化与配比阶段，为模型训练做准备。首先根据具体模型的需求，应用BPE或SentencePiece等专属Tokenizer完成文本序列化；随后依据动态课程学习原则对不同类型数据进行加权采样，通过科学配比生成最终的训练数据Block，确保数据的训练价值。

**Value Output & Feedback (价值输出与闭环)**

整个流程的最终输出是供GPU集群直接读取的高质量Token数据集，而数据价值的评估则通过模型训练后的下游任务完成——MMLU、HumanEval、GSM8K等任务的准确率成为衡量数据质量的核心指标。若模型性能提升未达预期，系统会将训练过程中的Loss Curve与评估分数作为反馈信号，反向传递至精炼层，指导调整PPL阈值、Jaccard相似度阈值或数据配比，形成持续优化的数据处理闭环。

*(在此处建议插入架构图：展示从 S3 存储桶读取 WARC 文件，经过 Spark/Ray 集群处理，经过 Quality Feedback Loop，最终写入训练数据集 HDFS/Object Storage 的流程。)*

#### 核心技术细节

1. **文本提取陷阱与加速**

从 HTML 中提取正文远比想象中复杂，它是一个 CPU 密集型任务。简单的 Python 库在处理 PB 级数据时，会因为 Python 的 GIL 而成为巨大的性能瓶颈。

在大规模工程中，必须将核心逻辑重写至高性能语言，并通过 Python Bindings 在 Spark 或 Ray Worker 中调用。使单个 Worker 能够在多核上真正并行解析 HTML，实现提取效率的量级提升。

2. **语言识别（LID）的精度与效率权衡**

例如在CommonCrawl 中标记为"English"的数据，往往混杂着大量的罗马化印地语、德语或代码片段。

**工程实践**：不依赖元数据。使用 FastText 模型（facebook/fasttext-language-identification）对每一段文本进行重新预测。

**效率优化**：对长文档，我们通常只采样文档的前 2kb 和中间 2kb 进行预测，而不是对整个文档进行推理。

**精度控制**：只有当预测的置信度（Confidence Score）高于 0.6 或 0.7 时，将文档归类为目标语言；否则，丢弃或归入"Unknown"桶。这一策略确保了只有高纯度的语言数据进入后续管道。

### 去重的深度

重复数据是 LLM 的噩梦。如 Deduplicating Training Data Makes Language Models Better 表明，训练集中即使只有 10% 的重复数据，也会导致模型倾向于**"背诵（Memorization）"而非"推理（Reasoning）"**，并显著增加输出重复内容的概率，严重破坏模型泛化能力。

#### 为什么 MD5 不够用？

MD5 或 SHA-256 只能通过 Exact Match 去除完全一样的文档。但在互联网上，大部分重复是近义重复（Near-Duplicates）：例如一篇博客被转载时，只是改了标题、加了页脚或插入了少量广告。

#### 海量数据去重的唯一解

为了在 PB 级数据中找到相似文档，我们需要一个在分布式环境下具备高效查找能力的算法，其复杂度接近 $O(N)$。

**技术原理：**

1. **Shingling**: 将文档切分为 N-gram 集合（如 5-grams）
2. **MinHash**: 利用 Jaccard 相似度原理。通过 $K$ 个随机哈希函数对 N-gram 集合进行哈希，取每个函数的最小值，组成一个长度为 $K$ 的签名向量（Signature）
3. **核心推论**：两个集合的 MinHash 值相等的概率 $P(h_{\min}(A)=h_{\min}(B))$ 近似等于它们的 Jaccard 相似度 $J(A, B)$
4. **LSH (Locality Sensitive Hashing)**: 将签名向量 $\mathbf{S}$ 切分为 $b$ 个 Band，每个 Band 有 $r$ 行
5. **决策机制**：只有当两个文档的签名向量在至少一个 Band 中完全匹配时，才将它们视为"候选对（Candidates）"
6. **数学优化**：通过调整 $b$ 和 $r$，我们可以控制 LSH 的 S-Curve 函数，从而控制召回率和精确率的权衡。例如，设置 $b=10, r=10$ (总签名长度 $K=100$)，相似度阈值 $S$ 约为 $0.7$

**工程代码逻辑（Spark/Ray 伪代码）：**

```python
from datasketch import MinHash, MinHashLSH
import mmh3

# K = num_perm is the length of the signature vector
K_SIGNATURE = 128
JACCARD_THRESHOLD = 0.8
N_GRAM = 5

def compute_signature(text, num_perm=K_SIGNATURE):
    # 使用 MurmurHash3 进行高速哈希
    minhash = MinHash(num_perm=num_perm)
    # 针对中文分词或英文 N-Gram 切分
    for d in ngrams(text, N_GRAM):
        minhash.update(d.encode('utf8'))
    return minhash

# LSH 分桶的核心逻辑在分布式框架内实现
# 在 Spark/Ray 中，我们将 MinHash 的 Band 值作为 Key 进行 GroupBy
# 只有 Key 相同的文档才会在同一个 Reducer/Actor 中进行具体的 Jaccard 计算
rdd.map(lambda doc: generate_bands(doc, b=10, r=K_SIGNATURE/10))\
   .groupByKey()\
   .flatMap(lambda candidates: check_jaccard_similarity(candidates, threshold=JACCARD_THRESHOLD))
```

**关键参数调优与 Decontamination：**

在实际生产中，Jaccard 阈值通常设置在 $0.7$ 到 $0.9$ 之间。更重要的是跨数据集去重（Cluster-level Deduplication），即去污染（Decontamination）。训练前必须确保所有已知的测试集（如 HumanEval、MMLU、SuperGLUE）及其近义变体被完全从训练集中剔除，否则会导致测试集泄露（Test Set Leakage），使模型的评估结果失真。

### 启发式与模型评分

去重只是减量，过滤才是提质。数据质量过滤的核心任务是：识别并移除低信息密度、低连贯性、高毒性的文本。

#### 启发式规则（Heuristic Filters）

启发式规则是速度最快的过滤方法，旨在快速剔除显而易见的噪音：

- **长度过滤**：丢弃 Token 数 < 50 的短文本，以及 Token 数 > 500,000 的超长文本（后者可能是数据集拼接错误）
- **符号密度与乱码**：如果标点符号（如 . , ?）或特殊符号（如 $$$ >>>）的比例超过 10% 或低于 2%（可能为纯数字或乱码）
- **非 ASCII 字符率**：在英文数据集中，如果非 ASCII 字符比例异常高，往往是编码错误或非目标语言
- **重复行占比**：如果超过 5% 的行是完全重复的（如爬虫或日志文件），则丢弃
- **HTML 标签残留率**：HTML 标签（如 <div class>）残留比例超过阈值，说明文本提取失败

#### 基于模型的质量打分（Quality Scoring）

质量打分是区分 GPT-4 级数据与普通数据的关键，它利用了模型对"好文本"的内隐理解。

**Perplexity (困惑度) 过滤**

使用一个在极致高质量语料（如 Wikipedia + 精选图书）上训练好的轻量级语言模型（如 KenLM 或 3-gram/5-gram Model），计算目标文本的 PPL。

**逻辑：**
- PPL 过高：说明文本的语序、词汇选择极度反常，通常是噪音、乱码或低质量机器翻译
- PPL 过低：说明文本可能过于模板化或重复

**工程策略**：可以截取 PPL 分布的中位数区间（例如 10% - 90%）。这个区间的数据既保证了语言的连贯性，又具备足够的复杂度和信息熵。

**二分类器（Classifier-based Quality Filtering）**

参考 OpenAI 和 Meta 的 CCNet 做法，这是最常用的工业级方案：

1. **构建训练集**：
   - 正样本（Positive）：精选的 Wikipedia、ArXiv、高质量 Github 库、古登堡计划书籍
   - 负样本（Negative）：未经过去噪的 CommonCrawl 原始数据、论坛垃圾评论、机器生成文本
2. **模型选择**：训练一个 BERT-base 或 DeBERTa 分类器（通常小于 1B 参数）
3. **推理与筛选**：对全量 Web 数据打分（Score $\in [0, 1]$），只保留 Score > Threshold（如 $0.85$）的部分

**DeepSeek 的实践**：DeepSeek 在其技术报告中提到，他们不仅关注文档的表面质量，还引入了指令价值评分（Instruction Value Scoring），评估该文本是否包含可诱导模型产生多步推理、复杂逻辑链的能力，从而直接将过滤目标与模型能力对齐。

### 数据来源配比与课程学习

数据混合（Data Mixing）是模型训练中最为玄学的领域，它是数据工程价值的最终体现。不恰当的配比会导致模型偏科、泛化能力差。

#### 黄金配比原则与目标分布

基于对 Llama 3、Qwen 2.5 和 DeepSeek-V3 的逆向分析，一个具有极强泛化能力的 Base Model 训练配比需要满足模型能力与数据属性的对齐。

| 数据类别 | 推荐比例 (Base Model) | 核心作用与能力对齐 | 关键处理技术 |
|---------|---------------------|------------------|------------|
| Web (CommonCrawl) | 50% - 60% | 提供世界知识、常识和语言的丰富性（记忆能力） | 强力去重、KenLM 过滤 |
| Code (Github/Stack) | 20% - 25% | 提升逻辑推理（Reasoning）能力与结构化理解，即便是非代码任务也受益 | 去除自动生成代码、保留 Copilot 不可见的高质库；严格去重 |
| STEM (ArXiv/Papers) | 5% - 10% | 深度推理、科学计算、硬知识（专业能力） | LaTeX 标准化、公式解析（MathPix/LaTEXML）、去除冗余引用 |
| Books/Wiki | 5% - 8% | 长文本连贯性、叙事能力、基础知识（基础语言模型） | 章节保留、OCR 纠错；按文档而非行去重 |
| Synthetic (合成数据) | ~5% | 填补长尾知识、强化指令遵循（Alignment）；知识蒸馏 | 模型自我生成与验证；复杂指令进化（Evol-Instruct） |

#### 动态课程学习 (Dynamic Curriculum Learning) 的实现

我们不应在整个训练周期使用静态的配比，而是应该模拟人类的学习过程，采用动态课程（Curriculum）。

1. 三阶段动态采样器

在工程实现上，这通过一个可变权重的**加权随机采样器（Weighted Random Sampler）**实现：

- **阶段一（Early Stage - 0% to 30% 总 Tokens）**：高权重赋予 Web 和 Wiki。目标是快速收敛基础语言模型（建立词汇、语法和世界知识）
- **阶段二（Ramping Up - 30% to 80% 总 Tokens）**：线性增加 Code 和 STEM 的比例。研究发现，代码数据的逻辑结构能显著激活模型的 Chain-of-Thought 能力和数学推理能力
- **阶段三（Annealing/Cool-down - 最后 20% 总 Tokens）**：使用极高质量的教科书级数据（Textbook Quality）和合成指令数据进行"退火"。这一步能大幅"平滑"模型在评估基准上的分数，类似于人类在考试前只复习核心知识点

2. 采样器的数学基础

假设我们有 $K$ 个数据域 $D_1, D_2, \dots, D_K$。我们定义一个时间步 $t$ 的采样概率向量 $\mathbf{P}(t) = [p_1(t), p_2(t), \dots, p_K(t)]$，其中 $\sum p_i(t) = 1$。

在动态课程学习中，$p_i(t)$ 是一个关于训练进度 $t$ 的函数，例如：

$$
p_{\text{code}}(t) = p_{\text{code}}(0) + \alpha \cdot \text{sigmoid}(\beta t - \gamma)
$$

通过精心设计 $\alpha, \beta, \gamma$ 等参数，我们可以控制特定数据源在训练过程中出现的速率和峰值，确保模型在正确的时间学习正确的技能。

### 合成数据与自我进化新范式

随着高质量自然语言数据的枯竭（Data Scarcity），**合成数据（Synthetic Data）已成为打破 Scaling Law 中数据上限的唯一路径。合成数据的核心在于用算力置换（Compute-to-Data）**来弥补数据稀缺。

#### 重写与知识蒸馏

NVIDIA 的 Nemotron-CC 和微软的 Phi 系列展示了极其激进的策略：与其清洗海量脏数据，不如用 Teacher Model 重写它。

1. **Teacher Model**：使用一个强大的、闭源或参数量极大的模型（如 Llama 3.1 405B）作为教师
2. **输入**：低质量 CommonCrawl 段落
3. **Prompt 引导**：Prompt 引导 Teacher Model 将杂乱的内容重写为逻辑清晰、格式规范、信息密度高的"教科书风格"文本
4. **Prompt 示例**："作为一位资深计算机科学教授，请将以下网页内容重写为一篇适合专业学生的教程。请优化结构，使用清晰的论证链，并移除所有不相关信息"
5. **价值**：这一过程本质上是知识蒸馏（Knowledge Distillation），将 Teacher Model 学到的结构化能力，通过新的 Token 序列传递给正在训练的 Student Model，极大地提高了数据的有效性

#### Evol-Instruct 与复杂性进化

在微调（SFT）阶段，我们不再依赖昂贵且有限的人工标注，而是使用 Evol-Instruct 技术，由模型自我迭代生成高质量指令。

**实现机制：**

1. **初始种子集**：少量高质量的人工指令（e.g., 20k）
2. **Prompt 进化**：Prompt Teacher Model 对现有指令进行**"深度化（Deepening）"或"广度化（Concretizing）"**操作
   - **深度化**：要求模型为指令增加约束条件、多步推理需求（如"不仅要解决问题，还要用 Python 实现，并解释复杂度"）
   - **广度化**：要求模型基于同一主题生成完全不同情境的指令
3. **价值**：通过这种迭代，可以自动生成数十万条极具挑战性的训练集，这使得模型能在没有见过的复杂场景中展现出惊人的鲁棒性和泛化能力

### 总结与思考

数据工程不再是算法工程师眼中的"脏活累活"，它是通往 AGI 的唯一阶梯。从某种意义上说，大模型不是在学习数据，而是在学习数据处理管道中蕴含的"人类对于高质量信息的定义"和熵减的艺术。随着 Scaling Law 继续生效，未来的竞争将聚焦于**"Data Efficiency"**——谁能用更少的 Token，训练出更聪明的模型。

### 参考与引用

1. DeepSeek-AI.​ (2024). DeepSeek-V3 technical report. Retrieved from https://arxiv.org/abs/2412.19437
2. Gunasekar, S., et al. (2023). Textbooks are all you need. arXiv preprint. arXiv:2306.11644.
3. Lee, K., et al. (2021). Deduplicating training data makes language models better. arXiv preprint. arXiv:2107.06499.
4. Meta AI.​ (2024). Llama 3: Open foundation and instruct models. Retrieved from https://ai.meta.com/blog/meta-llama-3/
5. NVIDIA Research.​ (2024). Nemotron-CC: Transforming Common Crawl into a refined long-horizon pretraining dataset[Technical report]. Retrieved from NVIDIA Developer website: https://developer.nvidia.com/
6. Peng 等，[Instruction Tuning with GPT-4](https://arxiv.org/abs/2304.03277)，2023。
7. Penedo, G., et al. (2023). The RefinedWeb dataset for Falcon LLM: Outperforming curated corpora with web data, and web data only. arXiv preprint. arXiv:2306.01116.
8. Multiple Authors.​ (2024). Datablations: An empirical study of data scaling laws. Manuscript submitted for publication.

## 数据解析、清洗与去重

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/06AlgoData/07DataEngineer/03DataCuration.md)
:::

数据工程是大模型训练的生命线，决定了模型能力的上限与下限。本节将深入探讨大模型数据工程的核心环节——**Data Curation（数据筛选与整理）**，聚焦代码、多语言、数学与推理、长文本、工具使用、数据真实性与可控性七大关键领域。通过理论解析与工程实践相结合的方式，帮助同学们掌握构建高质量训练数据集的核心技术和方法论。

---

### 代码数据的筛选与整理

#### 代码数据的战略价值
- 提升模型编程能力：语法理解、API 调用、代码生成
- 支持复杂任务：代码补全、调试、重构、跨语言转换
- 典型案例：GitHub Copilot（基于 Codex）、AlphaCode

#### 数据来源与采集技术
```mermaid
graph LR
A[原始来源] --> B[开源仓库]
A --> C[问答社区]
A --> D[教程文档]
B --> E[GitHub/GitLab API 爬取]
C --> F[Stack Overflow 解析]
D --> G[PDF/HTML 内容提取]
```

#### 深度处理技术
1. **AST（抽象语法树）分析**：
   - 使用 Tree-sitter 等工具解析代码结构
   - 识别无效代码片段（如未使用变量）
   - 示例：Python AST 模块解析函数调用关系
2. **语义相似度去重**：
   - MinHash+LSH 局部敏感哈希算法
   - 代码嵌入向量聚类（CodeBERT 等模型）
3. **质量验证流水线**：
   ```python
   def validate_code(code):
       # 静态分析
       if has_syntax_error(code): return False
       # 动态测试
       if not passes_unit_tests(code): return False
       # 安全扫描
       if contains_vulnerability(code): return False
       return True
   ```

#### 工程挑战与解决方案
| 挑战 | 解决方案 |
|------|----------|
| 许可证冲突 | SPDX 许可证识别+白名单过滤 |
| 敏感信息泄露 | 正则表达式+ML 模型检测密钥/密码 |
| 环境依赖 | 容器化执行环境（Docker） |
| 风格差异 | 统一格式化工具（Black, Prettier） |

---

### 多语言数据的整理

#### 多语言建模的瓶颈
- 资源诅咒：90%的互联网内容仅覆盖 10 种语言
- 长尾效应：4000+语言中仅约 100 种有数字资源
- 迁移困境：低资源语言难以从高资源语言迁移知识

#### 数据增强技术
1. **反向翻译增强**：
   - EN→FR→EN 生成同义句对
   - 使用 mBART-50 等多语言翻译模型
2. **代码切换生成**：
   - 基于规则：随机替换名词短语
   - 基于模型：训练代码切换生成器
3. **跨语言对齐**：
   - 利用 Wikidata 实体链接多语言百科
   - 构建多语言 BERT 嵌入空间

#### 质量评估体系
```math
\text{语言质量分数} = \alpha \cdot \text{语法正确性} + \beta \cdot \text{语义连贯性} + \gamma \cdot \text{文化适应性}
```
- 自动化指标：BLEU, TER, ChrF
- 人工评估：雇佣母语者进行 Likert 量表评分

#### 实践案例：NLLB 项目
- 覆盖 200+语言
- 使用 LASER3.0 进行句子嵌入对齐
- 基于温度采样的数据平衡：
  ```
  p(lang_i) = \frac{e^{T \cdot (1/\text{size}_i)}}{\sum_j e^{T \cdot (1/\text{size}_j)}}
  ```

---

### 数学与推理数据的整理

#### 推理数据类型谱系
```mermaid
graph TD
A[数学推理] --> B[代数]
A --> C[几何]
A --> D[数论]
E[逻辑推理] --> F[演绎推理]
E --> G[归纳推理]
H[科学推理] --> I[物理推导]
H --> J[化学方程式]
```

#### 结构化标注框架
1. **MathML 标注标准**：
   ```xml
   <math>
     <mrow>
       <msup><mi>a</mi><mn>2</mn></msup>
       <mo>+</mo>
       <msup><mi>b</mi><mn>2</mn></msup>
       <mo>=</mo>
       <msup><mi>c</mi><mn>2</mn></msup>
     </mrow>
   </math>
   ```
2. **推理链标注规范**：
   ```
   [STEP1] 识别问题类型：二次方程求根
   [STEP2] 提取系数：a=1, b=-5, c=6
   [STEP3] 应用公式：x=[-b±√(b²-4ac)]/2a
   [STEP4] 计算结果：x=2 或 x=3
   ```

#### 验证系统设计
- 符号计算引擎：SymPy 验证推导过程
- 定理证明器：Lean/Coq 形式化验证
- 数值验证：NumPy 数值计算比对

#### 数据集构建实践
- Lila：整合 20+数学数据集
- 数据合成技术：
  ```python
  def generate_math_problem(template):
      vars = random_variables()
      problem = template.format(**vars)
      solution = solve(problem)
      return problem, solution
  ```

---

### 长文本数据的整理

#### 长上下文建模挑战
- 注意力复杂度：O(n²)计算瓶颈
- 信息稀释：关键信息被淹没
- 结构断裂：章节过渡不自然

#### 分层处理架构
```mermaid
flowchart TB
A[原始文档] --> B[预处理]
B --> C[分段器]
C --> D[章节检测]
D --> E[核心内容提取]
E --> F[关系图构建]
F --> G[向量数据库索引]
```

#### 关键技术突破
1. **滑动窗口注意力**：
   - 局部注意力+全局记忆单元
   - 示例：Longformer 的 dilated attention
2. **内容重要性评估**：
   - 基于 BERT 的句子嵌入聚类
   - 图算法计算文本节点中心性
3. **跨文档关系构建**：
   - 实体链接（如 Wikifier）
   - 主题建模（LDA/BERTopic）

#### 质量评估指标
- 连贯性得分：基于语言模型困惑度
- 信息密度：实体/概念出现频率
- 结构完整性：标题-内容匹配度

---

### 工具使用数据的整理

#### 工具交互范式
```
用户： 请绘制北京过去一年的气温变化图
Agent：
  [THOUGHT] 需要获取天气数据并可视化
  [ACTION] WeatherAPI.get_history(city='北京', period='1y')
  [OBSERVATION] {data: [...]}
  [ACTION] Matplotlib.plot(data)
  [RESULT] <image.png>
```

#### 数据标注规范
| 字段 | 类型 | 说明 |
|------|------|------|
| tool_name | string | API 名称 |
| parameters | dict | 调用参数 |
| observation | any | 返回结果 |
| success | bool | 执行状态 |
| dependency | list | 依赖工具 |

#### 工具链构建实践
1. **API 元数据采集**：
   - OpenAPI 规范解析
   - 函数文档自动提取（如 pydoc）
2. **执行环境沙盒化**：
   - Docker 容器隔离
   - 资源限制（CPU/Memory）
3. **错误操作分类**：
   - 参数错误（35%）
   - 依赖缺失（28%）
   - 权限问题（20%）
   - 超时失败（17%）

---

### 数据真实性与可控性

#### 真实性保障体系
```mermaid
graph LR
A[原始数据] --> B[来源认证]
B --> C[内容验证]
C --> D[传播追踪]
D --> E[版本控制]
```

#### 关键技术实现
1. **区块链溯源**：
   - 数据哈希上链（如 IPFS+Ethereum）
   - 不可篡改的修改记录
2. **水印技术**：
   - 不可见文本水印（如 Unicode 零宽度字符）
   - 模型指纹植入
3. **对抗检测**：
   - GAN 生成数据识别器
   - 风格一致性分析

#### 可控性框架设计
```python
class DataGovernance:
    def __init__(self):
        self.provenance = {}  # 数据溯源记录
        self.access_control = RBAC()  # 基于角色的访问控制
        self.version_tree = VersionTree()  # 版本管理

    def audit(self, data_id):
        return self.provenance[data_id].get_history()
```

#### 合规性管理
- GDPR 合规：自动识别 PII（个人身份信息）
- 版权过滤：相似度检测+权利信息数据库
- 伦理审查：敏感内容分类模型

---

### 总结与思考

数据工程是大模型研发的**隐蔽基石**，其复杂度常被低估。通过本节内容，我们有以下认知：
1. 不同类型数据需要**定制化处理流水线**
2. 质量评估必须结合**自动化+人工**双轨制
3. 真实性与可控性需要**技术+制度**双重保障
4. 数据工程正从辅助角色转变为**核心竞争力**

未来趋势预测：
- 合成数据占比将超过 50%（2026）
- 联邦学习推动隐私保护数据工程
- 多模态数据融合成为新常态

---

### 最后留一些思考问题，大家有兴趣可以考虑一下

1. **代码数据工程**：当处理包含多个文件的开源项目时，如何有效保持文件间的依赖关系？

2. **多语言数据困境**：针对仅有不足 1MB 文本资源的濒危语言（如 Karaim 语），如何设计数据增强策略？
