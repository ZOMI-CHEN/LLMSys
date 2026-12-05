<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.2 数据配比与训练喂入

**大纲范围**　数据配比：Domain Mixing、DoReMi、RegMix；动态配比：Curriculum、Annealing、Adaptive Mixing；训练喂入：Sampling、Shuffle、Sequence Packing、Batch Construction、Token Budget

## 预训练数据来源与组成

**贯穿模型写作切入点**　给两模型记录每域文档数、token 数、语言和许可，比较相同计算预算下的数据选择。

### Common Crawl、C4 与 RefinedWeb

- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **官方资料** [Common Crawl: Get Started](<https://commoncrawl.org/get-started>) — 官方文档。定位 WARC、WAT、WET 的记录范围。
- **论文** [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](<https://arxiv.org/abs/1910.10683>) — 原始论文。读 C4 构建和过滤规则。
- **论文** [The RefinedWeb Dataset for Falcon LLM](<https://arxiv.org/abs/2306.01116>) — 原始论文。读大规模网络数据过滤与精确、近似去重消融。

### The Pile、代码、论文与多语种

- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **论文** [The Pile](<https://arxiv.org/abs/2101.00027>) — 技术报告。看各领域权重与代码、论文数据来源。
- **论文** [Dolma: An Open Corpus of Three Trillion Tokens](<https://arxiv.org/abs/2402.00159>) — 技术报告。对照数据来源、去重、代码和复现配方。
- **论文** [The Stack: 3 TB of Permissively Licensed Source Code](<https://arxiv.org/abs/2211.15533>) — 技术报告。看开源许可过滤、去重和 opt-out 的数据治理案例。

## 数据混合与训练策略

**贯穿模型写作切入点**　固定 token 预算，分别对随机混合、代理模型选权、分阶段 annealing 记录各域损失。

### DoReMi 与 Domain Mixing

- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **技术博客** [Hugging Face: The FineWeb Datasets](<https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1>) — 作者对照不同去重、过滤与教育质量模型的消融图，直接读数据管道和评估图表。
- **论文** [DataComp-LM](<https://arxiv.org/abs/2406.11794>) — 原始论文。看统一训练配方下过滤方案、训练 token 预算和数据集比较。
- **论文** [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](<https://arxiv.org/abs/2305.10429>) — 原始论文。读 proxy model、group DRO 与域权重转移。

### Curriculum、Annealing Data 与 Data Scaling

- **课程讲义** [Stanford CS336, Lecture 9: Scaling Laws Basics](<https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%209%20-%20Scaling%20laws%20basics.pdf>) — 看训练规模实验怎样拟合模型大小、数据量和 loss，适合复述外推时的假设。
- **课程视频** [Stanford CS336, Lecture 14: Data](<https://www.youtube.com/watch?v=5sxHosTLPF8>) — 整理训练数据构建流程与质量过滤配方，结合模型训练预算看数据取舍。
- **课程讲义** [Curriculum Learning](<https://www.iro.umontreal.ca/~bengioy/talks/snowbird2009.pdf>) — 作者讲义。理解训练样本顺序与目标平滑的联系。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [Training Compute-Optimal Large Language Models](<https://arxiv.org/abs/2203.15556>) — 原始论文。读三种计算最优估计及固定预算下的参数和 token 配比。
