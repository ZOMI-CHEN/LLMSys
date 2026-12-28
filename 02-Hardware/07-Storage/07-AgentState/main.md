<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.7 Agent 与 Memory (DONE)

两名 Agent 合写一份编号为 T42 的设备故障报告。A 查维修手册、截取停机前的录像，B 根据证据写报告。A 生成一条工具调用后，录像服务要过半秒才返回。此时 GPU 已经可以处理别人的请求，可 A 刚算出的 KV Cache 还占着显存。等录像回来，是让 A 回到原来的 GPU，还是把上下文交给一台空闲机器？

T42 需要同时追踪几份寿命不同的数据。向量索引帮 A 找到手册，原件用来核实证据。KV 可以在等待时释放，工具回执必须留下。即使任务记录写着“已截取”，B 仍得知道到哪里取回片段和草稿。

## Agentic AI 存储架构与工作负载

[训练和推理](images/storage-evolution.png)都需要保存状态。Agent 调用工具时有一个特别容易忽略的现象，计算已经暂停，显存却未必释放。下文的产品图用于辨认硬件，服务拆分、缓存位置和请求规模均为部署示例。

### 从单轮生成到暂停与恢复

在 @fig-agent-evolution (a) 中，单轮请求经过 Prefill 建立 KV Cache，Decode 每生成一个 token 都要读已有的 KV 并追加新状态。以权重常驻 HBM 的部署为例，生成过程中无需反复加载模型文件。回答结束后，若没有后续复用需求，这个请求占用的 KV 块就可以回收。

![推理执行中的读写路径，(a) 单轮生成，(b) 经工具调用暂停、取回数据后继续推理。横向为执行顺序，纵向为各阶段的主要读写](images/inference-path.png){#fig-agent-evolution .lightbox width=97%}

@fig-agent-evolution (b) 中第一次 Decode 产生的是工具参数。Agent 将设备编号和时间段发给工具节点，推理请求可以暂时离开活跃批次。工具节点查索引、读录像，把片段引用和识别结果写入任务记录。恢复时，推理引擎还要为新增的工具结果做 Prefill。若旧 KV 已丢弃，先前的前缀也要重算。

[7.6](../06-KVStorage/section.qmd) 讨论的 KV 容量，在这里多了一个时间维度。InferCept [[1]](#ref-1) 研究了等待外部调用时显存被占用的代价。同样一段 256 MB 的 KV，等 10 ms 和等 10 s，占用的显存容量相同，阻碍其他请求使用这块空间的时间却相差千倍。

::: {.table-responsive}

| 维度 | 普通单轮推理 | Agentic 推理 |
|---|---|---|
| 执行 | 一次 Prefill，连续 Decode | 生成、调用、恢复，还可能等待分支汇合 |
| KV Cache | 通常覆盖一次请求 | 可能跨轮驻留、卸载、重算或由分支共享 |
| 外部读取 | 主要是输入与模型数据 | 反复查知识、读文件和工具结果 |
| 生命周期 | 到本次生成结束 | 任务可持续数小时，跨越多次会话 |
| 性能指标 | 首 token 延迟（TTFT）、每输出 token 时间（TPOT）、吞吐 | 还要看任务完成时间、尾延迟和任务 Goodput |

:::

普通多轮对话也能复用前缀。这里选单轮生成作基线，是为了看清外部等待和分支带来的资源占用。下文把**单位时间内正确完成且未超过时限的任务数**称为任务 Goodput。两名 Agent 共同完成一份报告时，报告只计一次。若两条分支并行，汇合点要等较慢的一条，单看每次生成的 TTFT 会漏掉这段等待。

### 个人设备上的统一内存与本地 SSD

在 @fig-agent-local (a) 的 DGX Spark [[2]](#ref-2) 上，Grace CPU 执行 Agent 和工具，Blackwell GPU 运行模型。按硬件指南 [[3]](#ref-3)，两者共享 128 GB LPDDR5x。模型文件、手册、向量索引和增量日志可以保存在本地 NVMe SSD。沿 @fig-agent-local (c) 的路径读录像时，工具先按时间定位片段，只把需要解码的部分读入内存。

![(a) DGX Spark 桌面设备 [[2]](#ref-2)，(b) 设备后面板 [[3]](#ref-3)。(c) 为本地推理的逻辑读写路径，产品图来自 NVIDIA](images/local-agent.png){#fig-agent-local .lightbox width=93%}

假设运行时和系统预留 16 GB，量化权重占 64 GB，KV 与临时缓冲区共占 12 GB，索引至多还剩 36 GB。后面会算出，1000 万条 1024 维 FP32 向量仅数据就有 40.96 GB。此时可以降低向量精度，把热点页留在内存，冷页从 SSD 按需读。统一内存设备上，把同一份数据从 GPU 可用区域改归 CPU 管理，并不会凭空多出一个 128 GB 的内存池。

少量并发下，若没有其他任务急需这块空间，短暂等待时保留 KV 可以省去重算和搬运。个人记忆用本地数据库增量写入，原件留在设备上，还能减少敏感资料外发。若通过 @fig-agent-local (b) 的网络接口调用云端模型，权重和 KV 主要由服务端管理。此时需要权衡的是上传哪些片段、网络往返、隐私以及本地持续运行模型的功耗。

### 企业节点间的知识共享

把 T42 放到企业私有云，检索和工具服务可以独立扩容。@fig-agent-enterprise (a) 中 DGX B200 [[4]](#ref-4) 的计算接口和存储接口位于不同位置，@fig-agent-enterprise (b) 的 GPU 托盘有 8 颗 B200。@fig-agent-enterprise (c) 将各类业务流量画在同一交换网络上，实际部署可以分网。GPU 之间的高速互联无法代替检索节点接入共享存储的网卡。

![(a) DGX B200 后面板，(b) GPU 托盘-NVIDIA [[4]](#ref-4)。(c) 为两台推理服务器共享检索、状态和对象存储服务的示例](images/enterprise-agent.png){#fig-agent-enterprise .lightbox width=100%}

以 A 查询“停机前是否出现手册所述的报警信号”为例，数据会经过三次交接。

1. **发出工具请求。** 推理节点 A 把生成的参数经 host 内存和 NIC 发给 Agent 服务。工具节点把查询向量送往 Milvus，检索节点先查 DRAM 中的热点索引，未命中时再读本地 NVMe 或从对象存储加载分段。
2. **回读证据。** 检索节点返回切片 ID 和位置。工具节点从对象存储读取相应录像，截取报警片段，把识别结果和证据引用写入共享状态。几百 MB 的录像可以留在靠近数据的节点上，推理节点只接收需要编码的文字或帧。
3. **恢复生成。** 调度器优先尝试仍有兼容前缀的节点 A。若改派节点 B，B 先读任务进度和输入版本，再决定要不要搬运旧 KV。只要原输入还在，B 就能在没有旧 KV 的情况下继续执行。

同一部门的许多任务可能命中相同手册。共用原件能减少持久副本，查询节点上的局部缓存能减少远程读。对来自不同权限域的请求，还需要按租户、访问权限和数据版本隔离缓存，防止旧结果越权复用。

### 大规模集群中的交错执行

在 @fig-agent-fleet (c) 中，一批任务正在 Prefill，另一批正在 Decode，还有任务在等待录像、检索或子 Agent。虚线表示调度决策，实线表示数据搬运。图中把 Prefill 与 Decode 拆开部署，因而首轮已经要交接一次 KV。之后若请求迁移到另一节点，还可能再搬一次。两笔流量要分别计入网络预算。

![(a) BlueField-4 STX 机架 [[5]](#ref-5)，(b) 存储托盘 [[6]](#ref-6)-NVIDIA。(c) 为分离部署示意，KV 层可按需淘汰，任务状态独立持久化](images/fleet-agent.png){#fig-agent-fleet .lightbox width=100%}

把 @fig-agent-fleet (a)、(b) 放回 [7.3 的集群通路图](../03-DistributedIO/section.qmd#fig-io-fabrics)。即使像 DGX SuperPOD B200 [[7]](#ref-7) 那样单设存储网，索引冷加载、KV 回迁和报告写入仍可能共用出口。大量工具同时返回时，小块证据读取就可能排在视频大文件之后。

**物理卡数、在线任务数和推理 Batch Size 是三个不同的量。** 卡数决定可用资源，在线任务包括所有等待者，Batch Size 只计一次执行中实际被选中的序列。一条序列可能由多张卡并行计算，一个任务也可能同时展开多个分支。即使等待中的任务没有占用当前批次的计算位置，它留下的 KV 仍可能挤掉下一批请求。

### 同一份报告的规模估算

设有 $A$ 个在线任务，每个任务平均每秒完成 $s=0.2$ 步，每步检索 $m=2$ 次，**每次**返回 $D=64$ KB，每步追加 $L=4$ KB 日志。每秒执行 $As$ 步，检索速率为 $Asm$，结果与日志的逻辑流量分别为 $AsmD$ 和 $AsL$。本节按十进制换算，1 GB = 1000 MB，1 MB = 1000 KB，1 KB = 1000 字节。

再假设有 25% 的任务在等工具，每个等待任务保留 256 MB 独占 KV。若每步有 10% 的概率跨节点恢复并传输完整 KV，则平均驻留量为 $0.25A\times256$ MB，单向迁移需求为 $0.1As\times256$ MB/s。个人单机不发生跨节点迁移。

::: {.table-responsive}

| 在线任务 | 检索 QPS | 结果 MB/s | 日志 MB/s | 等待 KV 均值 GB | 迁移 MB/s |
|---|---:|---:|---:|---:|---:|
| 个人 1 | 0.4 | 0.0256 | 0.0008 | 0.064 | 0 |
| 企业 100 | 40 | 2.56 | 0.08 | 6.4 | 512 |
| 集群 10000 | 4000 | 256 | 8 | 640 | 51200 |

:::

个人一行的 0.064 GB 是时间平均值，真的暂停时仍要容纳 256 MB。集群一行中，只有十分之一的步骤发生迁移，单向流量就达到 51.2 GB/s，是检索结果的 200 倍。若改为每步另读 8 MB 录像，原件读取又会增加 16 GB/s。它们可能走不同链路，不能直接相加作为某张网卡的负载。

表中尚未计入索引内部随机读、初次 Prefill 交接、复制与写放大。平均值也掩盖了突发性。若 100 个任务在 100 ms 内同时要取回各自的 256 MB 缓存，仅这一批就需要 256 GB/s 的聚合有效带宽才能按期取完。下面先看一次知识检索到底要读多少数据，再看等待结束时如何减少这批搬运。

## 知识数据与向量索引存储

A 要查的是“停机前是否出现了手册所述的报警信号”。检索增强生成（Retrieval-Augmented Generation，RAG）把一部分知识放在模型参数之外。要让 B 日后还能核对原话，检索系统得保留一条从向量回到原件的路径。

### 从文档向量回到原始证据

Lewis 等人 [[8]](#ref-8) 在 RAG 中把查询编码为向量，利用最大内积搜索（MIPS）从文档索引中选出候选文档。如 @fig-agent-rag 所示，虚线从查询向量 $q(x)$ 指向索引，送到生成器的实线却来自选中的文档。索引决定先读哪些材料，生成器还需要材料的内容。

![RAG 的查询编码器、文档索引与生成器，Figure 1-Lewis 等 [[8]](#ref-8)](images/rag.png){#fig-agent-rag .lightbox width=100%}

在[论文第 2 页](https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf#page=2)和 LearnByBuilding 的[带图注版本](images/rag-tutorial.webp) [[9]](#ref-9) 中，索引画成了一摞文档。实际入库时，系统先保存原始 PDF，再按章节切片，为每个片段分配 Chunk ID。编码器为切片产生 Embedding，索引保存可搜索的表示及其 ID。查询返回 Top-K 个 ID 和分数后，服务再根据元数据取回有权访问的片段，必要时读取原件。

例如，A 选中手册第 17 页的第 42 个切片。切片编号会随重新分页而改变，写入证据清单时还应带上原件版本、页码和编码器版本。

不同模态主要改变两件事，一件是一个原件会产生多少条索引记录，另一件是命中后需要读取多大范围的原始数据。

::: {.table-responsive}

| 原件 | 可检索的记录 | 命中后回读的范围 |
|---|---|---|
| PDF、网页 | 段落向量、标题、页码或字符偏移 | 对应版本的片段及相邻上下文 |
| 图片 | 整图向量、区域特征、边界框 | 原图或指定区域，取决于是否另存裁片 |
| 视频 | 关键帧、时间切片、片段向量 | 对应时间段，解码可能要从更早的关键帧开始 |
| 音频 | 带时间戳的转写片段和音频向量 | 指定声道、起止时间内的录音 |
| 知识图谱 | 实体、关系、属性及证据引用 | 先按关系访问邻接记录，再取支持该关系的原文 |

:::

替换一页手册可以只更新受影响的切片和索引分段。若换用不兼容的编码器，即使维度相同，新旧向量的距离也未必可比。整库重编码时，要为新旧索引共存预留空间，查询编码器也应配套切换。

### 向量与索引的容量

决定容量的是切片产生的向量总数 $N$。每条向量有 $d$ 个元素，每个元素占 $b$ 字节，原始向量占 $S_{\mathrm{vec}}=Ndb$。Faiss [[10]](#ref-10) 的 FP32 IndexFlat 每条占 $4d$ 字节。HNSW 还需要图连接，IVF 则要存放聚类中心、倒排列表和 ID。设额外结构与元数据分别占 $S_{\mathrm{index}}$ 和 $S_{\mathrm{meta}}$，包含首份在内共存 $r$ 份，则有

$$
S_{\mathrm{total}} = r( S_{\mathrm{vec}} + S_{\mathrm{index}} + S_{\mathrm{meta}} ).
$$

已在索引文件内的向量只算一次，原件单独核算。以 1000 万条 1024 维向量为例，假设定长图记录另外预留 64 个 4 字节邻居 ID、4 字节邻居数，每条再加 64 字节元数据，额外开销共 3.24 GB。

::: {.table-responsive}

| 元素格式 | 每条向量（字节） | 单份向量（GB） | 单份含图及元数据（GB） | 三份合计（GB） |
|---|---:|---:|---:|---:|
| FP32 | 4096 | 40.96 | 44.20 | 132.60 |
| FP16 | 2048 | 20.48 | 23.72 | 71.16 |
| INT8 | 1024 | 10.24 | 13.48 | 40.44 |

:::

从 FP32 降到 INT8，向量缩小到四分之一，索引中的邻居编号却一个也没少。表中还没有计入量化尺度、零点和对齐开销。若要求相同的召回率，低精度检索可能需要扩大候选集或增加原向量回读，节省的容量未必能换来等比例的吞吐提升。

### DRAM 与 SSD 分层索引

把向量数增加到 1 亿，FP32 单份就要 442 GB。@fig-agent-tier (a) 中，搜索访问的图和向量主要驻留在 DRAM，SSD 保存持久副本。内存装不下时，可以把部分访问移到 @fig-agent-tier (b) 的 NVMe SSD 上。此时一次搜索要等多少次读盘，直接影响查询速度。

![向量检索工作集的两种布局，(a) 内存索引，(b) 压缩码与热点节点驻内存、完整记录按需读盘](images/tiered-index.png){#fig-agent-tier .lightbox width=96%}

DiskANN [[11]](#ref-11) 在 DRAM 中保留所有向量的乘积量化（PQ）编码，先用近似距离挑选值得访问的节点。访问一个节点时，搜索需要它的邻居 ID 才能继续，也需要它的原精度向量来算更准确的距离。把两者排在一起，只要一块能容纳整条记录，一次读就能同时满足这两个需要。

在火山引擎云搜索的示意图 [[12]](#ref-12) 中，沿 @fig-agent-layout 的虚线可以从图上的一个节点找到磁盘块，再找到块内的记录。黄色部分是当前节点的原向量，绿色部分存的是邻居的编号。下一轮可以先用编号去 DRAM 查邻居的压缩码，无须立即把所有邻居的原向量都读出来。

![图搜索中的节点、磁盘块与返回候选集-火山引擎开发者社区 [[12]](#ref-12)](images/disk-layout.jpg){#fig-agent-layout .lightbox width=84%}

**能否一次读完，取决于向量本身有多宽。** 把上述定长布局放到每页 $P=4096$ 字节的设备读取模型中。假设记录从页首开始，每页单独请求，不计合并，则读完一个未缓存节点需要的页数为

$$
p = \left\lceil \frac{db + 4 + 64 \times 4}{P} \right\rceil.
$$

1024 维 FP32 的向量已经占满一页，加上邻接信息共 4356 字节，需要两页。换成 FP16 后只有 2308 字节，一页就够。若实际系统紧密打包多条记录，页内偏移也会影响跨页概率。合并相邻页又可能让两页只发一次请求。因此，容量表中的逻辑字节、页数与设备 I/O 次数要分开看。

对于经常访问的入口节点，可以直接缓存完整记录。对于同一轮中已经知道地址的多个候选，DiskANN 可以并行发起读取，减少串行等待轮数。并发过大也会把随后就被淘汰的候选读进来，增加排队和尾延迟。要评价这笔开销，先固定召回目标，再比较每秒查询数（QPS）和 P99 延迟。

原论文 [[11]](#ref-11) 在 SIFT1B 上使用的是 128 维无符号字节向量。作者在配有 64 GB DRAM 和两块 Samsung 960 EVO SSD 的工作站上分片构建再合并，得到约 348 GB 的索引。一次性构建整图的实验则在另一台机器上用了约 1100 GB 峰值内存。两种索引都可以拿来做查询，建库时的资源需求却相差很大。

![DiskANN 的召回率、平均查询延迟与跳数，Figure 2-Subramanya 等 [[11]](#ref-11)](images/diskann.png){#fig-agent-diskann .lightbox width=100%}

@fig-agent-diskann 中 SIFT1B 和 DEEP1B 两组曲线的横轴都是平均查询延迟，纵轴 1-recall@1 表示首个结果恰好是精确最近邻的查询比例。SIFT1B 上的 R128 与 R128/Merged 曲线来自 16 个搜索线程、1 万条查询，合并建图在相同召回率下通常要多花一些时间。横轴为 Max degree 的一组换成了 SIFT1M，在固定召回目标下比较图的最大度数与平均跳数。多存一些边可能减少串行跳数，也会扩大每条记录，前面的跨页条件正好说明了代价。

**一边查手册，一边更新索引。** 假设厂商刚修订了报警阈值。A 要追溯旧事故，另一批任务却要立即查到新阈值。如果把新向量暂存在内存小索引中，查询就得同时访问新旧两份索引，合并时还要与前台争用 SSD。看一天的平均写入量，很容易漏掉合并期间的延迟尖峰。

SPFresh [[13]](#ref-13) 将更新限制在受影响的向量分区附近。新向量加入邻近分区，过大的分区拆开，过小的可以合并。分区中心改变后，原来靠近边界的向量可能离新中心更近。它的局部增量重平衡协议 LIRE 会重新检查受影响的向量并调整归属。这样可以随数据分布变化修正索引，避免为少量更新反复重建全库。

换成 DiskANN 一类的磁盘图，困难在于一条新向量会改变许多旧邻居的出边。若逐个原地改写，几条很短的邻接记录就可能触发多次整页写。OdinANN [[14]](#ref-14) 在页内预留空槽，把分散的修改集中写入同一页。看 @fig-agent-odin (a) 的第 0 页，它已经有两条有效记录，却仍能容纳三条新记录。

![OdinANN 的 (a) 页内预留空间与 (b) 插入时的记录重定位，Figure 4-Guo 与 Lu [[14]](#ref-14)](images/odin-insert.png){#fig-agent-odin .lightbox width=64%}

@fig-agent-odin (b) 插入 $V_9$，它的邻居 $V_5$、$V_6$ 原本分处第 1、2 页。现在把三条新记录一起写到第 0 页，更新 DRAM 中的 ID 到位置映射，原位置便可复用。少写了页，代价是预留磁盘空间和维护映射。并发搜索可读到各自完整、更新时间却不同的记录。删除则先记录 ID、查询时过滤，随后再合并清理。因此，应用仍要按文档版本和访问权限筛选结果，不能等后台回收旧页才让撤回生效。

论文 Figure 6 在双路 Xeon Gold 6330、512 GB DRAM、单块 Samsung PM9A3 上，从 SIFT100M 开始再插入 1 亿条向量，插入速率设在 800–1200 条/s。OdinANN 与支持缓冲插入的 DiskANN 对照均用 32 个搜索线程，后者合并期间暂停插入。作者报告，OdinANN 各采样期的查询 P99 平均比该对照低 19.5%。这是边插入边查询的结果。若业务频繁撤回经验，还应单独观察删除积压、合并期 P99 和相同召回目标下的写入量。

### 分布式向量数据库的读写通路

把 @fig-agent-enterprise 的 Milvus 节点展开，内部还可以再拆分。查询服务扩容时，新节点还要知道哪些分段已经建好索引、最近一次写入在哪里。Milvus 2.6 架构 [[15]](#ref-15) 把计算节点与持久存储分开。如 @fig-agent-milvus 所示，元数据存储、预写日志（WAL）和对象存储分别保存管理信息、可恢复的写入记录和成批的数据及索引文件。

![Milvus 2.6 的流式节点、查询节点、数据节点与持久存储-Milvus [[15]](#ref-15)](images/milvus.png){#fig-agent-milvus .lightbox width=100%}

**写入时**，应用先把手册切片编码，向 Proxy 提交向量和字段。Streaming Node 通过图中的 Append 路径写 WAL，管理仍在增长的分段（Growing Segment）。分段封存后，数据文件写入对象存储，Data Node 在封存分段上构建索引、执行合并，再将结果写回。这样，写入可以先获得持久化保障，后续批量建索引不必阻塞每一条插入。

**查询时**，Proxy 转发请求，Streaming Node 处理增长中的数据并协调 Query Node 搜索已封存的分段，各级汇总结果后返回。图中的 Segment Loading 指向查询节点，说明它可以从共享存储取得已建好的索引。命中本地缓存时，这条远程路径就不必再走一遍。可恢复的 WAL 也不能替应用保存“报告当时引用了哪一版手册”这一事实。

Milvus 的分层加载选项 [[16]](#ref-16) 进一步改变了冷启动时需要搬运的数据。如 @fig-agent-load 所示，两种模式都保留分段元数据。按需模式下，字段数据可以按块取，某个分段的索引首次用到时则要整份加载。这里的 Chunk 是列数据的物理块，与 PDF 的语义切片属于不同层次。

![全量加载与按需加载时分段内的常驻内容-Milvus [[16]](#ref-16)](images/milvus-load.png){#fig-agent-load .lightbox width=94%}

这解释了为什么一次只返回 10 条记录的查询，冷启动时仍可能触发大文件读取。预热常用分段可以把这笔开销移到请求到达之前。评估稳态性能时，还要单独测量本地索引页的命中率，不能把“分段已加载”直接等同于“节点在 DRAM 中”。

### 内存索引的召回代价

分段已经加载后，搜索本身还会耗费多少时间？在 Apple M2 上用 Faiss CPU 1.13.2 单线程构建一份 IndexHNSWFlat，固定 $M=16$、构建搜索宽度 80。2 万条 64 维 FP32 库向量及查询均为独立标准正态样本，随机种子为 77。IndexFlatL2 与图索引序列化后分别占 5120045 和 8003834 字节，前者只比 $20000\times64\times4$ 多 45 字节，后者比前者平均每条多出约 144 字节。

在同一份图上只改变查询候选队列参数 `efSearch`。对每条查询，取返回的 10 个 ID 与精确搜索前 10 个 ID 的交集大小，除以 10，再对所有查询求平均，得到 Recall@10。每档预热 100 条，随后串行测量 2000 次单条搜索，计时包含 Python 调用和结果返回，排除建图、精确基准及评分。QPS 用总次数除以累计调用时间，P50、P99 取经验分布分位数。三档均全部返回，未设超时。

::: {.table-responsive}

| efSearch | Recall@10 | QPS | P50（μs） | P99（μs） |
|---:|---:|---:|---:|---:|
| 16 | 49.81% | 81893 | 11.92 | 17.96 |
| 64 | 81.53% | 27277 | 36.29 | 45.88 |
| 128 | 92.09% | 13935 | 71.13 | 88.58 |

:::

如果这批查询要求 Recall@10 至少达到 90%，三档里只有最后一档满足要求。它使用的索引大小和第一档完全相同，搜索时间却明显增加。这个对照只测了内存中的图搜索，无法用来预测十亿级 SSD 检索性能。落到真实知识库，还应拿业务查询检查命中的材料能否支持报告结论。

## Agent 状态与共享存储

假设 A 刚核对完第 73 条记录就退出了。此时手册从 v1 更新到 v2，B 也把报告从 r7 更新到 r8。重启后，A 可以重新做 Prefill，却不能靠模型推断上次看的是哪一版录像。@fig-agent-storage 中共享访问层下面的四组数据可以使用同一套存储设施，它们对故障的容忍度却不同。

![多个 Agent 访问知识、记忆、状态和产物，虚线表示可选的介质映射](images/agent-storage.png){#fig-agent-storage .lightbox width=82%}

### 从工作状态到长期经验

沿 @fig-agent-life (a) 看 T42 的四类数据。**执行状态**中的 KV 可以释放，恢复时依据输入重算。**任务状态**要从已提交的事件和工具回执确认，防止重复操作。**工作区状态**包括草稿和截取的画面，文件落盘并确认可读后，任务记录才引用对应快照。**长期知识**按版本保存手册和证据，索引可以据此重建。

LangGraph [[17]](#ref-17) 的 Checkpointer 保存线程内状态，Store 支持跨线程读取。Anthropic 的长任务实践 [[18]](#ref-18) 则把进度文件与 Git 历史配合使用。换机时还要核对进度引用的文件版本。

![(a) T42 的四类数据与恢复要求。(b) 核验后的两条回流路径。绿色更新检索结果，紫色经后训练和评测更新模型，两条路径可独立发布。教学示例](images/state-lifetime.png){#fig-agent-life .lightbox width=100%}

**工具成功返回，为什么还要核验？** 沿 @fig-agent-life (b) 看第一次尝试。业务日志记录操作员选取的本地时间，工具回执确认片段已生成。工程师对照报警记录，才发现画面偏了八小时。A 读出文件头的 UTC 标记后重新截取。按任务号和尝试编号关联两次输入、回执、原件版本和核验结果，才能解释哪一次取对了画面。

核验后的记录可以分别用于两件事。

- **更新知识。** 工程师将修正后的时间戳与报警记录对齐，确认哪些型号的录像头采用 UTC。知识库写入带出处和适用范围的新条目，重建受影响的索引分片，再切换可检索版本。下一次查询即可读到修正，历史报告仍能按原版本复核。
- **准备后训练数据。** 先核对使用权限，去除无关身份信息和重复重试，按设备事件划分训练集与评测集。把错误尝试、修正步骤和校验规则写入可回放的版本化数据集。旧日志可提供题目和证据，[在线采样](../04-TrainingStorage/section.qmd#fig-train-rollout)仍需记录实际生成轨迹的策略版本。

知识库更新可以单独上线。训练数据集更新后，还要经过训练、留出样本验证和[模型仓库发布](../05-ExpertStorage/section.qmd#fig-w-deploy)，新权重才会影响在线请求。若 T42 的输入或模型版本已经改变，旧 KV 即使还在，也要重新检查前缀兼容性。

什么时候值得单独索引“先核对录像时区”这条经验？Omri 等的预印本《Agent Memory》[[19]](#ref-19) 分别计量记忆构建、检索和生成。若构建多花 $C$ 秒，每次复用节省 $d$ 秒，按串行服务时间估算，固件更新前至少要复用 $C/d$ 次才能抵消开销。固件升级后可单独撤回规则，历史报告仍保留原证据。

### 跨节点恢复与共享版本

@fig-agent-share 中，A、B 各有私有进度，共享手册版本、证据清单和报告引用。A2A [[20]](#ref-20) 中的 Task、Message 和 Artifact 分别表达任务、消息和产物。协议可以传递引用，应用仍要校验权限和版本。A 重新上线时应按 v1 复核已选证据，读取当前报告 r8。若它仍按 r7 提交，存储服务就应拒绝这一过期写入。

![T42 的跨节点交接。蓝线恢复工作区，橙线重新接入原件，绿色记录约束报告提交。节点实物取自 NVIDIA [[4]](#ref-4)，恢复流程为教学示例](images/shared-task.png){#fig-agent-share .lightbox width=100%}

**第 73 条记录已经写稳，草稿在哪里？** A 在沙箱工作目录里保存了截帧脚本、录像片段和报告草稿。它把这些文件写入持久卷，等工作区快照 S73 可读后，才把快照标识、录像版本与时间范围、手册 v1、工具回执和草稿所依据的 r7 一起记入任务事件。第 73 条事件和 S73 是两份独立的记录。若故障发生在快照完成前，B 只能退到上一个可用工作区，按事件核对哪些文件需要补取或重新生成。

沿 @fig-agent-share 的蓝线，B 在新节点启动匹配的沙箱镜像，从 S73 克隆出可写目录，先校验片段和草稿。Google Cloud Filestore 的 Agent 卷 [[21]](#ref-21) 在 2026 年 11 月正式提供工作区快照与克隆。多个分支可以从同一个快照开始，各写各的文件。文件快照覆盖卷内内容，运行中的进程、GPU 显存和外部工具的执行状态另行处理。

再沿橙线找原件。以 OpenAI Agents SDK 的沙箱为例，保存工作区时会跳过远端挂载 [[22]](#ref-22)。B 要重新取得访问权限，挂载原始录像和手册，按事件里的版本核对引用。挂载点即使同名，默认指向的手册也可能已经变成 v2。若 v1 已经无法取得，B 应标出待复核的证据，不能悄悄换用新版。

最后核对工具回执和当前报告。已成功的外部操作无需重复提交。B 将基于 r7 的草稿与 r8 对照，合并后按当前版本条件写入。若相同模型和输入的 KV 仍可用，再比较回填与重算时间。即使丢掉全部 KV，B 也能从原件、工作区和事件继续工作。

可运行[本地交接示例](labs/handoff.py)。脚本用临时目录模拟快照，用符号链接代表外部挂载。B 可以改写克隆中的草稿，S73 中的原稿仍然保留。

**任务快照和文件快照的节奏可以不同。** 以下只数任务状态的字节，不含 S73 的文件。每 10 步提交一份 1000 KB 快照，第 73 步后已写 7000 KB。若每步另记 4 KB 事件，累计多写 292 KB。恢复时先读第 70 步快照，再按序回放 71–73。只要日志覆盖所有不确定输入和工具结果，就无需再执行这三步。若最后两条尚未落盘，则还要重做两步。

Temporal 的事件历史 [[23]](#ref-23) 说明了回放的边界。在官方示例 [[24]](#ref-24) 中，@fig-agent-events (a) 的事件 5 和 6 只能确认工具已调度并开始执行。@fig-agent-events (b) 中，接替的 Worker 读回并回放历史，看到第 7 条完成事件后才有可复用的结果。按 Temporal 的幂等性建议 [[25]](#ref-25)，若外部操作已经生效但回执丢失，重试时仍需接收端按幂等键去重或先查询结果。

[]{#fig-agent-history}

![(a) Temporal Web UI 中的工具调度与开始事件。(b) Worker 取回含完成事件的历史，Temporal [[24]](#ref-24)](images/temporal-replay.png){#fig-agent-events .lightbox width=100%}

## Agentic AI 存储系统优化

一条证据从磁盘送到模型，需要经历检索、原文读取、网络传输和前缀计算。命中向量索引页只能省掉部分随机读，命中检索结果可以省掉整次搜索，命中兼容的 KV 才能进一步省掉前缀计算。选择缓存层时，先看任务实际在等哪一步。

在 @fig-agent-opt 中，A 等待录像时要决定把前缀放在哪里，返回时要找到能接着用它的推理节点。B 需要查到正确版本的证据，并决定是否把新经验写回索引。两条路径都可能向同一台存储节点发起 I/O。只有把两条路径放在一起，才能解释为什么后台更新也会让续推变慢。

![Agentic AI 存储优化全景。箭头连接调度决策与其依赖的数据服务，列出的系统分别代表不同方案，未作为一套技术栈联合验证](images/agent-optimization.png){#fig-agent-opt .lightbox width=100%}

### 分层上下文缓存与跨节点复用

假设 B 把同一份证据交给四个子 Agent，分别检查根因、影响、处置和引用。每个分支都以相同的 192 MB 前缀开始，再各自产生 64 MB 私有 KV。独立保留需要 $4\times256=1024$ MB。共享只读前缀、为新增内容分配私有块后，只需 $192+4\times64=448$ MB。若每个分支一开始就写入不同的角色描述，共同前缀会提前结束。

SGLang 的 RadixAttention [[26]](#ref-26) 用前缀树组织这些 KV 块。@fig-agent-radix 的第 (3) 步继续已有对话，第 (4) 步在相同系统提示后分叉。蓝色节点可以复用，绿色是新增部分，红色虚线标出淘汰的节点。树记录可复用的范围，底层物理块仍受设备容量约束。

![对话扩展、分支与前缀淘汰，Figure 3-SGLang [[26]](#ref-26)](images/radix.png){#fig-agent-radix .lightbox width=94%}

分支要先核对权限、模型和输入的连续前缀。两人都引用同一本手册，若插入文档的顺序不同，可共享的部分就可能只剩系统提示。块布局与命中条件见 [7.6](../06-KVStorage/section.qmd#从张量到物理块)。

**前缀还在，下一轮却换了机器。** 假设 A 调用工具时留在节点甲，工具完成后甲的队列已满，乙有空闲 GPU。如果 KV 只在甲的进程内可见，乙仍需重算。若甲已把兼容的前缀发布到共享层，调度器就多了一个选择，让乙取回旧前缀，只对工具返回的新内容做 Prefill。任务越长，交接的机会越多，已有前缀往往也越长。

HiCache [[27]](#ref-27) 可接入 Mooncake [[28]](#ref-28)，LMCache [[29]](#ref-29) 也能让多个实例共用后端。对 T42，要问的是乙能否发现甲的副本，有没有权读取，以及何时能把连续前缀送到显存。

路由器需要及时获得副本变动。以 Dynamo 为例，1.4 的 KVBM [[30]](#ref-30) 跟踪各层块位置，1.8.0 的集成文档 [[31]](#ref-31) 已改列引擎原生卸载、LMCache 和 KV Cache Runner 等路径。接入后端时要确认它的缓存事件是否对路由器可见。

**节点退出后，哪些副本仍能用？** @fig-agent-cmx 中的 G1–G3 都在单个计算节点内。甲退出服务后，乙可能无法再访问这三层 [[32]](#ref-32)。

![Vera Rubin 参考架构中的本地层、共享上下文层与数据中心共享层，Figure 13-NVIDIA [[32]](#ref-32)](images/cmx-tier.webp){#fig-agent-cmx .lightbox width=100%}

计算 Pod 内共享的 G3.5（CMX）[[33]](#ref-33) 可让乙继续读缓存。T42 的录像原件和提交日志则需要持久存储。即使 G3.5 的副本全部淘汰，仍应能用这些记录重建输入。

若乙经 Scale-In 网络 [[34]](#ref-34) 取回 KV，同时还要读录像、克隆工作区，两条业务路径可能共用网口。一次并发启动上百个沙箱，除了测克隆接口的返回时间，还要测首批文件读完的时间、元数据请求量和 SSD 读尾延迟。可以限制并发克隆数，给交互恢复和回执写入留出带宽。

前面 100 个任务集中返回的例子需要在 100 ms 内搬完 25.6 GB。即使共享层全部命中，若这批任务只能分到 64 GB/s 的聚合有效带宽，光传输就需要 400 ms。若其中 80 项可以回到各自仍持有前缀的 GPU，余下 20 项只需跨网取回 5.12 GB，同样的链路用 80 ms 即可传完。这里忽略了排队和本地等待。调度器还要检查，留在原节点的 80 项会不会因此错过时限。

**多命中 16 次，为什么最后一项更晚完成？** 在[工具等待实验](#agent-labs)的教学配置下，64 项任务各有 256 MB 的 KV，四条计算通道共用一条 16 GB/s 的远端读写链路。工具等待 500 ms，未命中时重算需要 90 ms。命中率为 75% 时，写 64 份、读 48 份，共传 28.672 GB。其余 16 项的重算可以和别人的传输并行，整波 **1999 ms** 完成。命中率提高到 100% 后，读写合计 32.768 GB，单是传输就要 2048 ms，整波延长到 **2137 ms**。

个人 Agent 单独等待时，回填省下的计算时间可以直接缩短交互。集群里许多工具同时返回，同样一次回填还会延迟队列里的其他任务。此时可以让部分任务在空闲 GPU 上重算，把共享出口留给重算昂贵的长前缀。

### Agent 感知的存储与缓存调度

调用录像工具后，下一轮要用到旧前缀的概率很高。现在要判断的是，值得为它留多久的 HBM。如 @fig-agent-infercept 所示，InferCept [[1]](#ref-1) 将暂停请求与等待计算的请求分开。监控模块跟踪运行批次，估计器结合外部调用的耗时信息作决策，Swapper 在 GPU 与 host 内存之间搬运 KV。工具返回后，调度器安排回迁或补算，再处理新增 token。

![外部调用执行器、暂停队列与 KV 搬运路径，Figure 6-InferCept [[1]](#ref-1)](images/infercept.png){#fig-agent-infercept .lightbox width=79%}

保留 $K$ GB 达 $W$ 秒，占用 $KW$ GB·s 的显存时间。若单向有效带宽为 $B$ GB/s，每次搬运至少要 $K/B$ 秒。假设工具和卸出同时开始，回迁在两者都结束后开始，暂不计排队，则卸载方案比常驻多出的关键路径时间为

$$
\Delta T=\max(0,K/B-W)+K/B.
$$

256 MB 以 32 GB/s 传输，单向要 8 ms。工具等待 500 ms 时，卸出可以隐藏，回迁仍需 8 ms。若丢弃后重算需要 90 ms，带宽充足时回迁更快。若目标节点要排队 100 ms 才能读共享缓存，重算就可能先完成。跨节点时，还要将源端读出、交换网络与目标端写入中最慢一段的有效带宽代入，并检查目标节点是否有空闲 KV 块。

单个任务保留 KV 通常最省时间，整批任务可能因空不出显存而排队。InferCept 在单张 A100、GPT-J 6B、六类增强请求混合的测试中，同等归一化延迟下可承受的到达率最高为 vLLM 对照组的 1.6 倍。这里的延迟按每个请求的端到端时间除以输出长度后取中位数。论文系统还会分块安排搬运，后面的实验将搬运简化为整块传输。

如果录像工具能报告进度，回迁就不必等最后一个字节到达才开始。Liu 等的 2026 年预印本《Ask the Tool, Don't Guess》[[35]](#ref-35) 区分两类信号，一类给出还有多少工作，另一类只提示即将结束。比如工具已扫描完目标帧，正在封装返回数据，就可以尝试预取。过早回迁会重新占住 HBM，信号不可靠时仍要为按需回迁或重算留出时间。

再把决策范围从一次调用扩大到整段会话。Ding 等在 2026 年预印本 ConServe [[36]](#ref-36) 中让专门的 Prefill 节点处理首轮，交接一次 KV 后，后续各轮固定在同一个 Decode 节点，连新增输入也在那里处理。这可省去每轮重新分离 Prefill 和 Decode 的交接。代价是少了一部分跨节点调度自由度。若 A 取回的是长篇新材料，仍要比较原节点处理新增输入的时间和迁移后节省的排队时间。

还在等待工具的分支值得保留，已经提交结论且不会再展开的分支则可以释放。@fig-agent-trt 中，Research Supervisor 将不同主题发给子 Agent，每个子 Agent 都可能多轮调用工具。最后一次调用返回后，应用知道这个分支已经结束，推理引擎仅凭最近一次访问时间很难知道这一点。

![Open Deep Research 的分支与工具调用，Figure 1-NVIDIA TensorRT-LLM [[37]](#ref-37)](images/trt-workflow.png){#fig-agent-trt .lightbox width=82%}

NVIDIA 的 Scaffolding 示例 [[37]](#ref-37) 在分支完成后向引擎发出释放提示，截去对应的私有 KV，保留仍可共享的系统前缀。其混合服务实验使用 4 张 GB200 GPU，运行 Qwen3-235B-A22B-Instruct-2507，TP 和 EP 都为 4。主动释放后，**同机聊天请求**的 GPU 前缀缓存平均命中率从 29.90% 升至 48.66%，平均 TTFT 从 15.90 s 降至 6.65 s。受益者是原先被 Agent 挤出缓存的另一类请求。

### 知识与长期记忆的协同优化

如果许多报告都引用同一版手册，本地缓存原文只能省下读取和传输。每个请求仍要把手册编码进上下文。RAGCache [[38]](#ref-38) 进一步缓存检索知识对应的 KV。如 @fig-agent-ragcache 所示，RAG Controller 同时连接外部数据库和推理引擎，因而能在发起计算前检查哪些知识已经有中间状态。

![检索与推理之间的缓存控制器，Figure 7-RAGCache [[38]](#ref-38)](images/ragcache.png){#fig-agent-ragcache .lightbox width=49%}

@fig-agent-tree 中，矩形表示 GPU 中的节点，三角形表示 host 中的节点。沿树从根走到文档，路径也编码了前面出现过的材料。即使末尾都是同一段手册，前面分别放了两段不同录像的说明，这一段的 KV 通常也不同。按文档 ID 单独查找容易误用旧状态。

![同一文档在不同前缀下的 KV 与分层放置，Figure 8-RAGCache [[38]](#ref-38)](images/knowledge-tree.png){#fig-agent-tree .lightbox width=76%}

当检索已有阶段性候选时，RAGCache 可以先对候选前缀做推测性计算，让向量搜索与 GPU 计算重叠。最终排序改变时，只能沿用仍匹配的部分，过早启动会浪费算力。论文在 A10G 上以 Mistral-7B 和 LLaMA2-7B 测试 MMLU 与 Natural Questions，最大批次为 4。相同请求率下，相对 vLLM 配合 Faiss 的基线，平均 TTFT 加速为 1.2–4 倍。这里计到首 token 为止，尚未包含后续工具调用。

如果 B 把两段录像说明的次序调换，手册内容虽然没动，它能注意到的上文已经改变。CacheBlend [[39]](#ref-39) 尝试保留各知识块预先算好的 KV，逐层选择部分 token，结合当前上文重算并更新这些位置，让跨块信息进入后续计算。这样可以复用不在连续前缀里的材料，但多了筛选和局部计算，结果也未必与完整 Prefill 一致。评测时可固定检索集合、打乱证据顺序，逐项核对报警时间、阈值与引文，再比较相同质量要求下的首 token 延迟。

**多名 Agent 反复读写一份经验库。** 当 A 写入“先核对时区”，B 下一步就要检索这条经验。此时即使两人的提示没有可复用的前缀，仍可能反复访问同一小片向量空间。Hu 等的 2026 年预印本 Pancake [[40]](#ref-40) 把这种局部性用于记忆索引。@fig-agent-pancake (a) 到 (c) 依次展示了怎样缩小检索范围、怎样跨记忆空间查找，以及怎样让 GPU 上的热点数据跟上写入。

![Pancake 的 (a) 三级索引缓存、(b) 多 Agent 混合图和 (c) CPU 与 GPU 协同更新，Figures 9–11-Hu 等 [[40]](#ref-40)](images/pancake.png){#fig-agent-pancake .lightbox width=100%}

在 @fig-agent-pancake (a) 中，L0 保存近期访问的细小向量簇，L1 保留比上次 Top-K 更宽的邻域，L2 维护较稳定的大簇。它们描述候选范围，与前面 HiCache 的设备层次不同。系统用有限状态机记录访问次序。例如 A 查过设备型号后常查时区，下一次就可以优先搜索对应的簇。若候选距离足够小，搜索可提前结束。遇到新型号时，这种经验可能失效，需要继续向下搜索，并用完整搜索抽查召回损失。

@fig-agent-pancake (b) 中，公共手册与各自的私有记忆保留独立粗索引，跨图边把相关入口连起来。一次遍历可以转入本次允许搜索的其他空间。共享簇还分别记录各 Agent 常用的向量 ID。A 常查时间戳，B 常查引用条款，二者就可以优先检查不同的候选，无需为每名 Agent 复制整份手册。

@fig-agent-pancake (c) 解决了更新到达时的一个空档。假设时区相关的簇已缓存在 GPU，上一次传输结束后 A 又补入一条经验。新向量先进入 CPU 侧该簇的插入缓冲区。B 查询时，GPU 搜已有簇，CPU 同时搜增量，合并两边的候选后再返回。后台异步扩展和更新 GPU 副本。这样既能检索到增量，又省去了每次插入后立即重传整个簇的开销。

论文中的测试服务器配有一颗 64 核 EPYC 9534 和 8 张 80 GB H100，初始库为 800 万条 MS MARCO 段落，使用 1024 维 E5 向量。Figure 12 的**单 Agent** 实验覆盖本地 vLLM 的 Llama 3.1 8B、70B 和远程 GPT-5 API，比较 A-Mem、MemGPT、LlamaIndex 与 LangMem 等实现，报告端到端吞吐平均加速超过 4.29 倍。更贴近 T42 的是 Figure 13。两个 Agent 用 Llama 3.1 8B 各写私有记忆，同时检索私有和共享空间，作者报告混合负载下 Pancake 的吞吐降幅不超过 9.8%。两组数字衡量的问题不同，后者关注共享访问带来的额外干扰。

对 T42，还可以沿硬件路径做三项调整。检索侧将同一分段的请求路由到已有热页的副本，同时比较节点队列，避免所有请求挤向一台机器。工具侧对已确定的片段异步发起范围读，在等待录像时并行读取手册。二者独立时，理想等待时间由两项之和降至较大的一项。若只有查完手册才能确定录像范围，就不能假设两者完全重叠。

最后在存储出口限制大文件预取的并发量，为 KV 回迁和短日志保留服务机会。需要同时记录结果缓存命中率、回源字节、NIC 排队、等待中的 KV 容量及任务超时数。若命中率提高而任务仍然变慢，先查命中的数据是否还要穿过拥塞的网络，再查是否有空闲显存接收。

### 两个综合实验 {#agent-labs}

**实验一　并发检索与知识存储**

实验把一次证据核对定义为一个可独立完成的子任务。它需要并行检索若干次，等最晚的结果回来，再用 20 ms 完成其余处理。按前面的万任务负载，每秒到达 2000 项核对，默认每 16 项同时到达。每组配置提交 4096 项，使用同一条固定种子的请求序列。单次检索 P99 统计全部 8192 个返回值，超时的任务也会排空。Goodput 只计 50 ms 内完成的核对，假设返回内容均正确。

比较三种已经预热的部署。关闭结果缓存时每次都回源。假设 80% 的结果可复用，本地节点覆盖其中 60%，实际命中概率为 48%。分布式共享缓存可覆盖全部 80%，但命中后还要经网络返回。可复用比例由滑条设定，本地覆盖系数固定为 60%，两者都是教学假设。三种方案都允许底层索引页缓存。

一次回源要先查索引，再取结果。默认每次搜索扩展 20 个节点，90% 命中内存，未命中读两页，平均读 4 页。仅按 10 万随机读 IOPS 估算，每秒能支撑 25000 次这样的搜索。可每次还要读 64 KB 结果，200 MB/s 的后端只能持续提供 3125 份结果。默认 4000 QPS 已经足以让这条路径排队。实验按较慢一段的服务间隔让回源请求依次出队，再把共享命中和回源结果按就绪时间排入同一条回传链路。每项任务等最后一份结果返回，因而一次慢读就会拖延整项核对。

<iframe src="labs/vectors.html" title="实验一　Agent 并发检索与缓存" width="100%" height="2900" style="border:0"></iframe>

[独立打开并发检索实验](labs/vectors.html)

无结果缓存、本地和共享三者的回源需求分别为 256、133.12、51.2 MB/s。仿真中的检索 P99 约为 573.30、7.54、4.34 ms。第一种已经过载，573.30 ms 是有限请求序列的结果，继续提交会使积压增长。共享方案的回源量最低，但仍要向工作节点回传 256 MB/s。本地命中则可以连这段网络传输一起省掉。

把每次返回调到 256 KB，观察共享缓存的回传需求如何超过模拟的 1000 MB/s 链路。再展开索引参数，将向量数设为 10 亿。即使只把每条 32 字节的 PQ 码留在内存，也需要 32 GB。容量不足时要先分片，图中的单机读数只用于比较假设。

再把返回量和索引参数复位，只将后端带宽设为 150 MB/s。假设每条知识更新在 SSD 接口写 8 页，每页 4096 字节，读写等价占用 IOPS。更新率从 0 调到 1000 条/s，写入占去 8000 IOPS 和 32.768 MB/s，留给结果的带宽降到 117.232 MB/s，低于本地缓存方案的 133.12 MB/s 回源需求。这条曲线在 1 万个在线任务处的 P99 从 10.53 ms 升至 287.97 ms。这里固定命中序列，后台均匀占用资源，未模拟版本失效和批量合并的突发写入。每条 8 页是教学假设，不代表 OdinANN 的实测写放大。

**实验二　工具等待与 KV 恢复**

先在同一推理实例上比较 KV 常驻 HBM、卸载到 host DRAM 和丢弃后重算。让 64 个任务同时到达。每项先占用 256 MB KV 做 30 ms 首轮计算，调用工具 500 ms，再用 20 ms 续推。四条模拟计算通道共用 4 GB 可用 KV 空间，最多容纳 15 项。卸出与回迁共用一个 32 GB/s 的传输引擎。重算旧前缀另需 90 ms。恢复请求优先申请空闲 KV 槽，所有策略都独立保存任务进度。

第四种策略把 KV 写到远端共享层，让另一台节点也能接手。假设整个推理池仍共用上述显存和计算预算，跨网写入和取回共用一条 16 GB/s 的有效链路。写完才释放原槽位，工具与写入都结束后查目录，耗时 1 ms。若副本仍可用就读回，否则重算。默认命中率为 75%，用固定的任务顺序分配命中。这里单独考察迁移开销，未模拟特定 CMX 产品或逐卡放置。

每波从同时到达到最后一项完成计时。Goodput 用 2000 ms 内完成的项数除以整波耗时。默认时间轴抽取第 1、5、33、64 项，共用同一时间原点。上轨记录工具等待，下轨记录计算、查找和传输。单个任务的工具等待可以和自己的卸出重叠，多个任务却不能同时独占一条传输链路。

<iframe src="labs/recovery.html" title="实验二　工具等待、KV 放置与任务恢复" width="100%" height="2800" style="border:0"></iframe>

[独立打开工具等待与恢复实验](labs/recovery.html)

默认条件下，常驻、卸载、重算分别需要 2750、1074、2300 ms 完成整波任务，对应 Goodput 约为 16.36、59.59、19.57 项/s。常驻方案最早启动的任务无需等待回迁，后续任务却要等前面的 KV 槽释放。卸载方案一波搬运 $64\times2\times256=32768$ MB，单是串行传输就要 1024 ms，已经接近整波耗时。

把 host 传输带宽降至 8 GB/s，搬运下界增至 4096 ms，超过重算的整波时间。再将并发调到 1，常驻时可以直接续推，卸出 KV 腾出的空间无人使用。两个变化说明，是否卸载要看显存能否交给其他请求，以及回迁会不会堵住下一轮。

回到默认值，将远端命中率从 75% 调至 100%，对照时间轴和 2000 ms 截止线。64 项原本全部达标，增加回填后只有 55 项按时完成。再提高远端带宽，检查多出的 16 次读取何时不再拖慢最后一项。

实验末尾保留了第 73 步故障的恢复对照。加载快照用 20 ms，回放每条用 2 ms，重做一步用 200 ms。三种持久化策略分别需要重做 73、3、0 步，耗时 14600、620、26 ms。这部分模拟故障后追平进度，正常工具等待不会触发故障回放，因而没有把这笔成本加到每个请求上。

## 总结与思考

回到开头的半秒等待。个人设备若有足够的内存，保留前缀通常能让下一轮最早开始。企业节点可以把工具放在原件附近，让检索结果和引用跨网传递。到了高并发集群，同一份 KV 是否保留，还要看等待期间会挡住多少任务、回迁时会争用哪条链路。如果工具结束时碰上知识库更新，还得查清两种读写是否在争用同一块 SSD 或同一个网络出口。

可以用 T42 做最后一次判断。若手册刚更新，旧版前缀仍在共享层里，A 是否应该复用？先看任务要追溯哪一版事实，再确认旧块是否与输入兼容，最后比较就地排队、远程回迁和重算的完成时间。知识版本决定结果能否采用，缓存位置决定复用要付多少代价，任务 Goodput 才能说明这个选择对整批工作是否合算。

回到章首的十秒录像。GPU 只需把正在处理的画面留在近端，T42 的读者却要在任务结束后仍能找到原片和截取依据。机架之间共享的是有明确版本、值得多次读取的原件和模型。芯片内缩短搬运距离，节点内分层缓存，集群中独立扩展计算与存储，可以同时服务同一个请求。到了[下一章](../../08-Clusters/main.md)，还要把这些读写放回超节点和集群的实际连接中，判断哪些设备会同时争用一条链路。

**实验代码**　[复现说明](labs/README.md) · [计算模型](labs/model.js) · [参数校验](labs/check.cjs) · [Faiss 测试](labs/bench.py) · [本机读数](labs/bench.json) · [任务交接与回执丢失测试](labs/handoff.py)

## 参考与引用

1. []{#ref-1}**论文** Abhyankar 等，[InferCept: Efficient Intercept Support for Augmented Large Language Model Inference](https://proceedings.mlr.press/v235/abhyankar24a.html)，ICML 2024，[论文原图](https://www.cs.princeton.edu/~ravian/COS597_F24/papers/infercept.pdf#page=15)
2. []{#ref-2}**产品资料** NVIDIA，[DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)，[桌面设备原图](https://www.nvidia.com/content/dam/en-zz/Solutions/dgx-spark/agentic-ai-fg-i1of6-d-d.jpg)
3. []{#ref-3}**用户指南** NVIDIA，[Hardware Overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)，DGX Spark User Guide
4. []{#ref-4}**用户指南** NVIDIA，[Introduction to NVIDIA DGX B200 Systems](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)
5. []{#ref-5}**产品资料** NVIDIA，[NVIDIA Launches BlueField-4 STX Storage Architecture With Broad Industry Adoption](https://nvidianews.nvidia.com/news/nvidia-launches-bluefield-4-stx-storage-architecture-with-broad-industry-adoption)，2026
6. []{#ref-6}**产品资料** NVIDIA，[NVIDIA CMX Context Memory Storage Platform](https://www.nvidia.com/en-us/data-center/ai-storage/cmx/)
7. []{#ref-7}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html)，DGX SuperPOD B200
8. []{#ref-8}![NeurIPS](images/neurips.png){.nolightbox width=16px} **论文** Lewis 等，[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf)，NeurIPS 2020，[arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
9. []{#ref-9}**技术文章** LearnByBuilding.AI，[A beginner's guide to building a Retrieval Augmented Generation (RAG) application from scratch](https://learnbybuilding.ai/tutorial/rag-from-scratch/)
10. []{#ref-10}![GitHub](images/github.png){.nolightbox width=16px} **官方文档** Faiss，[Faiss indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
11. []{#ref-11}![Microsoft](images/microsoft.png){.nolightbox width=16px} **论文** Subramanya 等，[DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node](https://proceedings.neurips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf)，NeurIPS 2019，[Microsoft Research](https://www.microsoft.com/en-us/research/publication/diskann-fast-accurate-billion-point-nearest-neighbor-search-on-a-single-node/)
12. []{#ref-12}**技术文章** 火山引擎开发者社区，[减少 95% 资源的向量搜索 | 使用云搜索的 DiskANN](https://developer.volcengine.com/articles/7396884852424835126)，2024
13. []{#ref-13}**会议论文** Xu 等，[SPFresh: Incremental In-Place Update for Billion-Scale Vector Search](https://www.microsoft.com/en-us/research/publication/spfresh-incremental-in-place-update-for-billion-scale-vector-search/)，SOSP 2023
14. []{#ref-14}**会议论文** Guo 与 Lu，[OdinANN: Direct Insert for Consistently Stable Performance in Billion-Scale Graph-Based Vector Search](https://www.usenix.org/conference/fast26/presentation/guo)，FAST 2026，[Figure 4](https://www.usenix.org/system/files/fast26-guo.pdf#page=6) 与 [Figure 6](https://www.usenix.org/system/files/fast26-guo.pdf#page=10)
15. []{#ref-15}![Milvus](images/milvus-icon.png){.nolightbox width=16px} **官方文档** Milvus，[Milvus Architecture Overview](https://milvus.io/docs/architecture_overview.md)，[文档许可](images/milvus-license.txt)
16. []{#ref-16}**官方文档** Milvus，[Tiered Storage Overview](https://milvus.io/docs/tiered-storage-overview.md)
17. []{#ref-17}![LangChain](images/langchain.png){.nolightbox width=16px} **官方文档** LangChain，[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
18. []{#ref-18}![Anthropic](images/anthropic.png){.nolightbox width=16px} **工程案例** Anthropic，[Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)，2025
19. []{#ref-19}**预印本** Omri 等，[Agent Memory: Characterization and System Implications of Stateful Long-Horizon Workloads](https://arxiv.org/abs/2606.06448)，arXiv:2606.06448，2026
20. []{#ref-20}![A2A](images/a2a.svg){.nolightbox width=20px} **协议规范** A2A，[Agent2Agent (A2A) Protocol Official Specification](https://a2a-protocol.org/v0.3.0/specification/)，v0.3.0
21. []{#ref-21}**产品公告** Google Cloud，[Filestore agent volumes](https://cloud.google.com/blog/products/storage-data-transfer/filestore-agent-volumes)，2026 年 11 月 9 日更新
22. []{#ref-22}**开发文档** OpenAI，[Sandboxes](https://developers.openai.com/api/docs/guides/agents/sandboxes)，远端挂载与工作区快照
23. []{#ref-23}![Temporal](images/temporal.png){.nolightbox width=16px} **官方文档** Temporal，[Events and Event History](https://docs.temporal.io/workflow-execution/event)
24. []{#ref-24}**工程案例** Loren Sands-Ramshaw，[Building reliable distributed systems in Node.js part 2](https://temporal.io/blog/building-reliable-distributed-systems-in-node-js-part-2)，Temporal，2023
25. []{#ref-25}**官方文档** Temporal，[Activity Definition](https://docs.temporal.io/activity-definition)
26. []{#ref-26}**论文** Zheng 等，[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/pdf/2312.07104v2)，arXiv:2312.07104v2，2024
27. []{#ref-27}**设计文档** SGLang，[HiCache System Design and Optimization](https://docs.sglang.io/docs/advanced_features/hicache_design)
28. []{#ref-28}**会议论文** Qin 等，[Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://www.usenix.org/conference/fast25/presentation/qin)，FAST 2025
29. []{#ref-29}**设计文档** LMCache，[Architecture Overview](https://docs.lmcache.ai/developer_guide/architecture.html)
30. []{#ref-30}**官方文档** NVIDIA，[KVBM](https://docs.nvidia.com/dynamo/v1.4.0/knowledge-base/modular-components/kvbm/overview)，Dynamo 1.4.0
31. []{#ref-31}**官方文档** NVIDIA，[KV Cache Integrations](https://docs.nvidia.com/dynamo/latest/kv-offload/integrations)，参见 Moving From KVBM 与 KVCR 的路由说明
32. []{#ref-32}**参考架构** NVIDIA，[Workload-specific Cluster Extensions](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/workload-specific-cluster-extensions)，Vera Rubin NVL72 AI Factory，Figure 13
33. []{#ref-33}**技术文章** NVIDIA，[Introducing NVIDIA BlueField-4-Powered CMX Context Memory Storage Platform for the Next Frontier of AI](https://developer.nvidia.com/blog/introducing-NVIDIA-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/)，2026
34. []{#ref-34}**技术文章** NVIDIA，[NVIDIA BlueField-4 Powers New Scale-In Network Infrastructure for Agentic AI Factories](https://developer.nvidia.com/blog/nvidia-bluefield-4-powers-new-scale-in-network-infrastructure-for-agentic-ai-factories/)，2026
35. []{#ref-35}**预印本** Liu 等，[Ask the Tool, Don't Guess: Agent Tool Calls Hold Their Progress, and the Serving System Should Read It](https://arxiv.org/abs/2609.18849)，arXiv:2609.18849，2026
36. []{#ref-36}**预印本** Ding 等，[Observation, Not Prediction: Conversation-Level Disaggregated Scheduling for Agentic Serving](https://arxiv.org/abs/2606.01839)，arXiv:2606.01839，2026
37. []{#ref-37}**工程案例** NVIDIA，[Joint Optimization of Agent Applications and TensorRT LLM](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog23_Joint_Optimization_of_Agent_Applications_and_TensorRT-LLM.html)，[TensorRT-LLM 源文档](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog23_Joint_Optimization_of_Agent_Applications_and_TensorRT-LLM.md)
38. []{#ref-38}**论文** Jin 等，[RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation](https://arxiv.org/pdf/2404.12457v2)，arXiv:2404.12457v2，2024
39. []{#ref-39}**论文** Yao 等，[CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion](https://arxiv.org/abs/2405.16444)，arXiv:2405.16444，2024
40. []{#ref-40}**预印本** Hu 等，[Pancake: Hierarchical Memory System for Multi-Agent LLM Serving](https://arxiv.org/abs/2602.21477)，arXiv:2602.21477，2026，[Figures 9–11](https://arxiv.org/pdf/2602.21477#page=6) 与 [Figures 12–14](https://arxiv.org/pdf/2602.21477#page=10)
