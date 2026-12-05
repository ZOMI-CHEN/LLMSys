<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.1 数据流水线与质量控制

**大纲范围**　数据获取、解析与清洗；质量判定：正确性、多样性、难度与信息密度；数据过滤、去重、污染检测与 Data Utility

## 大模型数据流水线与质量评价

**贯穿模型写作切入点**　用每阶段保留率、去重率和 tokenizer 产出估算相同原始字节进入两模型后的有效训练 token。

### 采集、解析、清洗、去重与混合

- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **论文** [The FineWeb Datasets](<https://arxiv.org/abs/2406.17557>) — 原始论文。看逐快照去重、过滤消融与 FineWeb-Edu。
- **源码教程** [Hugging Face DataTrove](<https://github.com/huggingface/datatrove>) — 官方实现。阅读 MinHash 分段流水线、执行器和过滤代码。

### 数据质量与 Token Budget

- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **课程讲义** [Stanford CS336, Lecture 9: Scaling Laws Basics](<https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf>) — 看训练规模实验怎样拟合模型大小、数据量和 loss，适合复述外推时的假设。
- **论文** [DataComp-LM](<https://arxiv.org/abs/2406.11794>) — 原始论文。看统一训练配方下过滤方案、训练 token 预算和数据集比较。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。

## 数据解析、清洗与去重

**贯穿模型写作切入点**　以统一输入样本记录抽取误差、去重指纹、近重复阈值和最终保留率。

### HTML、PDF 与 OCR

- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **源码教程** [Hugging Face DataTrove](<https://github.com/huggingface/datatrove>) — 官方实现。阅读 MinHash 分段流水线、执行器和过滤代码。
- **技术博客** [Ai2: olmOCR for Efficient PDF Text Extraction](<https://allenai.org/blog/olmocr>) — 从 PDF 版面抽取示例说明图文、公式、长文档和去噪，再联系训练数据质量。
- **官方资料** [Common Crawl: Get Started](<https://commoncrawl.org/get-started>) — 官方文档。定位 WARC、WAT、WET 的记录范围。
- **论文** [olmOCR: Unlocking Trillions of Tokens in PDFs](<https://arxiv.org/abs/2502.18443>) — 原始论文。查 PDF 线性化、版面信息和解析评测。

### MinHash、LSH、Near Dedup 与 Quality Filtering

- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **源码教程** [Hugging Face DataTrove](<https://github.com/huggingface/datatrove>) — 官方实现。阅读 MinHash 分段流水线、执行器和过滤代码。
- **论文** [The RefinedWeb Dataset for Falcon LLM](<https://arxiv.org/abs/2306.01116>) — 原始论文。读大规模网络数据过滤与精确、近似去重消融。
- **论文** [Deduplicating Training Data Makes Language Models Better](<https://arxiv.org/abs/2107.06499>) — 原始论文。看重复样本、记忆及测试重叠的定量影响。

## 持续预训练与数据治理

**贯穿模型写作切入点**　给增量语料保留来源、许可、PII 处理与基准匹配记录，并跟踪旧任务回退。

### Replay 与 Catastrophic Forgetting

- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **源码教程** [Hugging Face DataTrove](<https://github.com/huggingface/datatrove>) — 官方实现。阅读 MinHash 分段流水线、执行器和过滤代码。
- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **论文** [Simple and Scalable Strategies to Continually Pre-train Large Language Models](<https://arxiv.org/abs/2403.08763>) — 原始论文。查学习率重启、衰减与 replay 配比。

### PII 与版权溯源

- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **论文** [Documenting Large Webtext Corpora](<https://arxiv.org/abs/2104.08758>) — 原始论文。用 C4 追踪来源、过滤偏差与基准污染。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **官方资料** [Microsoft Presidio](<https://microsoft.github.io/presidio/>) — 官方文档。查看 PII 检测、匿名化机制与识别器边界。
- **论文** [The Stack: 3 TB of Permissively Licensed Source Code](<https://arxiv.org/abs/2211.15533>) — 技术报告。看开源许可过滤、去重和 opt-out 的数据治理案例。

### 数据污染与 Benchmark Contamination

- **课程视频** [Stanford CS336, Lecture 12: Evaluation](<https://www.youtube.com/watch?v=JpAxdTWQJxM>) — 从题型、评分到污染解释评测设计，适合组织方法章节。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **论文** [Documenting Large Webtext Corpora](<https://arxiv.org/abs/2104.08758>) — 原始论文。用 C4 追踪来源、过滤偏差与基准污染。
- **论文** [Deduplicating Training Data Makes Language Models Better](<https://arxiv.org/abs/2107.06499>) — 原始论文。看重复样本、记忆及测试重叠的定量影响。
