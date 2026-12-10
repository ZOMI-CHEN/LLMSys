<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.2 Agent 知识与记忆

核对两份模型技术报告时，Agent 已经找到专家总数，却还缺少一页说明共享专家如何计入激活参数的附录。用户在上次会话里确认过报告语言和计算口径，当前任务又指定某张表格用日文交付。模型需要取得原始证据、恢复任务进度，并判断哪条历史约束对当前任务有效。三类信息的存储位置、有效期和读取时机各不相同。

@fig-agent-knowledge-runtime 给出了从任务状态到下一次模型调用的路径。Context Builder 从当前任务状态、外部知识和长期记忆取材，选择、重排并装配为工作上下文。基础模型以这份工作上下文为输入，用权重中的参数知识生成行动。新观察沿虚线返回任务状态，例如把“缺附录”改为“已找到原文，待复算”。只有经过筛选和验证的经验才有机会写入长期记忆。后面沿同一条规格核验轨迹追踪证据获取、上下文预算、记忆读写与系统成本。

![Agent 的运行时知识供给架构。实线表示本轮装配与计算，虚线表示新观察对下一轮任务状态的反馈。](images/knowledge-runtime.png){#fig-agent-knowledge-runtime width="79%"}

## Agent 的知识表示与管理

报告核验同时依赖模型已经学会的能力和运行时才能取得的事实。要判断一条信息该放在哪里，先问它随什么事件变化、哪次调用需要它，以及会话结束后是否仍有用途。

### 参数知识与非参数知识

Lewis 等人的 RAG [[1]](#ref-1) 将生成模型的参数记忆和外部文档索引放进同一问答系统。这个分工在 Agent 中仍然成立。计算激活参数所需的矩阵维度、乘加规则和 MoE 概念可以由模型权重支持。具体报告的专家数、附录页码和最新勘误来自外部证据。改变其中某个数值时，可以更新证据及索引，然后重新推理。

| 对象 | 典型驻留位置 | 更新事件 | 规格核验中的例子 |
| --- | --- | --- | --- |
| 参数知识 | 模型权重 | 训练或权重版本更新 | 理解路由专家与共享专家 |
| 任务状态 | 检查点、状态表 | 任务执行及用户修正 | 附录缺失，激活参数待核 |
| 外部知识 | 文件、数据库、网页、索引 | 源数据发布、变更或重建索引 | 技术报告、附录、勘误 |
| 持久记忆 | 笔记、数据库、索引或图 | 有证据的提取、更新、巩固和遗忘 | 内部报告语言、可复用核验经验 |

@fig-agent-working-knowledge 将权重中的知识画在模型内部，外部资料和历史记忆则通过 Working Context 进入模型层。一次工具读取所带来的新信息只会影响当前及后续采用该信息的调用。若希望下次直接使用，还需要持久化记录、索引和召回路径。

![参数知识与运行时知识共同参与模型计算。Working Context 把本轮任务所需的非参数信息交给基础模型。](images/knowledge-inference.png){#fig-agent-working-knowledge width="88%"}

### 工作上下文与持久化状态

OpenAI Agents SDK 的证据审查示例 [[2]](#ref-2) 使用独立的证据文件和交付物，并在两批证据处理之间设置压缩检查点。示例有两条入口。Sandbox Agent 可挂接 `Compaction()` 或显式阈值策略。独立的演示用 `OpenAIResponsesCompactionSession` 包装 `SQLiteSession`，通过 `run_compaction({"force": True, "compaction_mode": "input"})` 在阶段边界触发压缩。提示要求跨检查点保存当前批次、已引用事实、未决问题和产物路径。后续会话中的经验则从工作区的记忆文件读取。这个例子展示了可复核的程序边界，平台实际触发时机取决于所选入口和策略。

映射到规格核验时，@fig-agent-workspace 四个分区各自拥有不同的生命周期。任务状态记录“做到了哪一步”，证据清单记录“事实从哪里来”，长期记忆记录“今后可能复用什么”，交付物保存“已经对用户给出的结果”。一个可落地的文件布局如下。

![LLMSys 证据核验工作空间。根据 OpenAI Cookbook 的实现抽象，保留 Evidence、Task State、Memory 与 Artifacts 的独立角色。](images/agent-workspace.png){#fig-agent-workspace width="88%"}

```text
workspace/
├── task_state.json          # 未核项、已完成步骤、可恢复检查点
├── evidence_manifest.json   # 报告版本、页码、证据 ID、文件摘要
├── documents/
│   ├── report_A.pdf
│   └── report_B.pdf
├── artifacts/
│   └── comparison_table.md
└── memory/
    └── user_preferences.json
```

运行时收到报告 B 的附录后，先保存文件及内容版本，再把证据 ID 写入清单，随后推进任务检查点。恢复时需要验证文件版本和引用仍然匹配。上下文只装配本次计算所需的状态与证据，KV Cache 则保存推理中某些可复用的张量状态。缓存回收后仍能根据检查点重建输入。任务状态或原始证据丢失时，即使保有部分 KV，也无法用它恢复可审计的工作记录。

## 外部知识检索与主动获取

报告 A 和报告 B 可能对“激活参数”采用不同口径。检索器要从文档库中找回支持每项计算的原文，Agent 还要知道已经找齐了哪些材料，以及缺失条件该由哪一次查询补充。

### 知识索引与混合检索

传统 RAG 的索引构建和在线查询是两条路径。离线将文档切分并记录文档 ID、版本、位置，对切片建立倒排索引和向量索引。在线把查询分别发给稀疏和稠密检索器，融合候选后再决定装入多少原文。倒排索引能迅速定位原样出现的型号、配置键和数字短语。稠密向量适合把“每次选中的分支”与“每 Token 激活的路由专家”匹配起来。在 Anthropic 的 Standard RAG 原图 [[3]](#ref-3) 中，@fig-agent-standard-rag 左侧是切片与索引构建，右侧是两路在线检索及候选汇合。

![Standard RAG 的文档索引与在线检索。Anthropic [[3]](#ref-3) 技术文章原图。](images/anthropic-standard-rag.webp){#fig-agent-standard-rag width="98%"}

BM25 [[4]](#ref-4) 对匹配词给出受文档长度归一化的饱和权重。设文档切片 $d$ 长度为 $|d|$，平均切片长度为 $\overline{|d|}$，词 $w$ 在切片中的频次为 $f(w,d)$，取查询中去重后的词项，得到

$$
s_{\mathrm{BM25}}(q,d)
= \sum_{w\in q}\mathrm{IDF}(w)
  \frac{f(w,d)(k_1+1)}
       {f(w,d)+k_1(1-b+b|d|/\overline{|d|})}.
$$

$k_1$ 控制词频饱和速度，$b$ 控制长度归一化，$\mathrm{IDF}(w)$ 提高稀有词的相对权重。重复十次“expert”不会产生十倍贡献。明确查询“`num_experts_per_tok`”时，保留标识符的分词策略可能比扩大候选数量更重要。索引端与查询端还需共享标识符规范，例如统一下划线和大小写处理。

稠密检索用查询编码器和文档编码器得到向量 $\mathbf q=f_q(Q)$、$\mathbf d_i=f_d(D_i)$。采用余弦相似度时，

$$
s(Q,D_i)=\frac{\mathbf q^\top\mathbf d_i}{\lVert\mathbf q\rVert_2\lVert\mathbf d_i\rVert_2}.
$$

文档向量可在索引阶段归一化并保存，查询时用内积评分。全量精确搜索随文档数 $N$ 和维度 $d_e$ 产生 $O(Nd_e)$ 量级的相似度计算。ANN 用额外索引与近似搜索缩小访问集合，需要在召回、内存和延迟之间标定。对专家数量范围、报告年份和版本等有明确形式的条件，可以在向量访问前做 SQL 或元数据过滤。两路排序的分值尺度不同时，可用 Reciprocal Rank Fusion [[5]](#ref-5) 按名次融合：

$$
s_{\mathrm{RRF}}(d)=\sum_{j:d\in R_j}\frac{1}{c+\operatorname{rank}_j(d)}.
$$

$c>0$ 控制排名前部的权重差，缺席的列表贡献为零。由此得到一组候选原文，再检查权限、重复切片与可用预算。

### Embedding 与 Reranker 的模型结构

@fig-agent-encoders 左侧的 Bi-Encoder 将查询 Token 和文档 Token 送进各自的编码路径，产出定长向量。两路可共享权重，也可以单独训练。只要文档及编码器版本固定，文档向量就可以预计算。右侧的 Cross-Encoder 把查询与候选文档拼为一条序列，通过层间注意力建立词对到词对的交互，再由评分头输出相关性。对 $N$ 个文档先召回 $K$ 个候选，可将联合编码次数从 $N$ 压到 $K$。若每对输入长为 $l_q+l_d$，普通全注意力评分的交互项随 $(l_q+l_d)^2$ 增长，段落过长时还要处理截断。

![Bi-Encoder 以独立编码的向量召回，Cross-Encoder 对候选查询—文档对联合计算相关性。](images/retrieval-encoders.png){#fig-agent-encoders width="95%"}

切分会丢掉父文档语义。写着“这个值在推理阶段为 16”的片段，单独看既没有模型名，也没有字段名。Contextual Retrieval [[3]](#ref-3) 在建索引前读取父文档，为切片生成通常约 50 到 100 Token 的定位说明，然后把说明前置到切片，为两路索引提供相同的背景。@fig-agent-contextual-index 显示了父文档到上下文化切片的数据依赖。证据清单仍应保留原始切片及页码，以便区分原文和生成的说明。

![Contextual Retrieval 的离线预处理。背景说明与原切片拼接后一起进入两种索引。Anthropic [[3]](#ref-3) 技术文章原图。](images/anthropic-contextual-rag.webp){#fig-agent-contextual-index width="98%"}

@fig-agent-reranking 的右侧把在线检索拆成两个截断点。融合排序保留 Top N 个候选交给重排器，重排器再取 Top K 个切片供生成模型使用。调大 N 会扩大重排范围，K 则直接影响送入生成模型的证据量。

![上下文化索引与在线重排的完整链路。沿右侧箭头可看到候选片段从融合排序经重排进入生成模型。Anthropic [[3]](#ref-3) 原图。](images/anthropic-reranking.webp){#fig-agent-reranking width="100%"}

Anthropic 的报告用 $1-\mathrm{Recall@20}$ 评估前 20 个切片的检索失败率。@fig-agent-retrieval-results 左侧的常规向量、混合和重排配置分别为 5.7%、5.0% 和 3.5%。右侧的上下文化配置对应为 3.7%、2.9% 和 1.9%。报告按同一基线给出的相对降幅约为 49% 和 67%。其中重排设置为先召回 150 项，再选 20 项。这里改善的是该评测中的证据覆盖，端到端答案还取决于是否加载、理解并正确引用这些证据。

![常规检索与上下文化检索的 Top-20 失败率。左右同色柱对应同一类检索配置。Anthropic [[3]](#ref-3) 原始评测图。](images/anthropic-retrieval-results.webp){#fig-agent-retrieval-results width="98%"}

### 从固定 RAG 到 Agentic Retrieval

固定 RAG 的查询入口和检索阶段在运行前就确定下来。多跳检索将中间证据变成下一次查询，例如先找到模型名，再根据仓库地址查找配置。Agentic Retrieval 让缺口和任务状态决定是否查询、该用哪种工具、是否继续访问原文。@fig-agent-agentic-retrieval 中，最下面一组多出从 Observe 回到 Task State 的反馈路径。反馈更新的是缺口和下一步动作，具体搜索仍可调用相同的 BM25、稠密索引或文件读取器。

![固定 RAG、多跳检索与状态驱动的检索。底部反馈把工具观察交给下一轮决策。](images/agentic-retrieval.png){#fig-agent-agentic-retrieval width="80%"}

在规格核验中，先读现有规格表得到“模型 B 激活 16 个专家”，再检查该数值是否包含共享专家。发现统计口径缺口后，查模型 B 的专用报告，定位附录页面并读取 `top_k` 与共享专家配置。Agent 用原文更新证据清单，重新计算激活参数，并在所有必需字段带有可核对引用后停止。Anthropic 的 Just-in-time Context Retrieval [[6]](#ref-6) 正是先保存文件路径和链接等轻量引用、在需要时再读取内容。对于可预先枚举的字段，把“已覆盖的必需证据”和“已消耗的查询预算”写到任务状态里，可以明确停止条件并防止重复搜索。

### 分层知识访问与 GraphRAG

Chunk 召回适合定位局部事实，跨报告核验还需要把模型、架构、参数表和原始证据连起来。Microsoft GraphRAG [[7]](#ref-7) 的索引流水线从文本单元抽取实体和关系，生成图与社区，再构建社区报告等产物。局部搜索可以从相关实体进入其邻域并回溯文本单元，全局搜索通过社区摘要聚合更高层的线索。社区摘要的覆盖范围更广，精确数值仍需回到证据页核实。官方索引架构给出了实体、关系、社区与报告的输入输出关系。 [Microsoft GraphRAG 索引数据流](https://microsoft.github.io/graphrag/index/architecture/#dataflow) · [论文 Figure 1](https://arxiv.org/html/2404.16130v2#S3.F1)

@fig-agent-evidence-graph 中，模型 B 在报告里被描述为采用 MoE 架构，MoE 架构又包含共享专家。附录参数表连到“共享专家”节点，明确哪份证据支持这个实体的配置。用类似结构回答“哪些报告使用相同统计口径”时，可以先缩小到相关报告和实体后回读原文。若任务已知文件名和页码，直接读取即可。建图抽取、社区摘要和索引更新只有在重复使用这些关系时才可能抵消成本。

![模型规格核验中的实体与证据关联。附录参数表提供可回读的共享专家配置证据。](images/evidence-graph.png){#fig-agent-evidence-graph width="88%"}

### 多模态知识获取

扫描版技术报告里的“16”可能处于合并单元格下，脱离列头就失去含义。ColPali [[8]](#ref-8) 将页面图像直接交给视觉语言模型编码为多向量表示，再把文本查询映射到同一检索空间。@fig-agent-colpali 的两条流水线展示了传统解析、OCR、切片与页面直接编码之间的工程差异。召回结果保留页级位置，后续模型可读页图、相关区域和表头。

![ColPali 的视觉页面检索与传统文档处理路径对照。Faysse 等 [[8]](#ref-8)，Figure 1，CC0。](images/colpali-paper.png){#fig-agent-colpali width="97%"}

设查询有 $n_q$ 个向量、页图有 $n_d$ 个向量，Late Interaction 对每个查询向量先取最大匹配，再把这些值相加：

$$
s(Q,D)=\sum_{i=1}^{n_q}\max_{1\le j\le n_d}\mathbf q_i^\top\mathbf d_j.
$$

这样不同查询词可以命中同一页的不同区域。代价是每页驻留多份向量，朴素评分需 $O(n_q n_d d_e)$ 的点积运算。层次化索引可以先召回候选页，再在有限页中执行多向量重排。视频、语音与物理观测同样需要带位置的外部引用。

| 知识 | 常用索引线索 | 运行时读取对象 |
| --- | --- | --- |
| 文本 | 词项、语义向量、段落坐标 | 原文段落及相邻上下文 |
| 图片与文档页 | 视觉向量、页码、区域 | 整页或带表头的局部图 |
| 视频 | 时间区间、事件和视觉特征 | 关键帧与必要的连续片段 |
| 音频 | 转录、时间戳、声学特征 | 对应的语音或音频片段 |
| 生成素材 | 角色、镜头和多模态特征 | 参考图、历史镜头和声音 |
| 物理环境 | 时间、坐标、状态和轨迹 | 历史观测、动作及执行结果 |

## 上下文装配与动态管理

从知识库找回原始证据之后，Agent 还要为单次模型调用建立可控的工作集。工作集同时受到上下文上限、输出空间、证据覆盖和读取成本约束。

@fig-agent-context-engineering 对照了单轮查询与循环执行的 Agent。右侧先从文档、工具、记忆和历史消息里筛选本轮输入，工具返回的结果进入消息历史，再成为下一轮可选的上下文。

![单轮提示与 Agent 上下文装配的对照。右侧显示候选信息的筛选和工具结果回流。Anthropic [[6]](#ref-6) 原图。](images/anthropic-context-engineering.webp){#fig-agent-context-engineering width="100%"}

### 上下文长度与有效信息容量

Chroma 的 Context Rot [[9]](#ref-9) 测试了 18 个模型，把目标事实与干扰片段的相似度、干扰项及上下文结构作为独立变量。报告还用复制重复词并定位唯一异词的任务观察输入与输出同时增长时的表现。@fig-agent-context-rot 横轴是对数刻度的输入长度，纵轴是平均归一化 Levenshtein 得分。四个模型的复制得分随长度整体下降，局部趋势各不相同。由于此复制实验同步增加输出长度，不能把曲线全部归因于输入长度。规格核验时也会出现类似干扰，例如候选报告中既有 16 个激活专家，又有 16 个设备或 16 路并行。

![重复词复制任务中，四个模型的平均归一化 Levenshtein 得分随输入长度的变化。Chroma [[9]](#ref-9) 原始实验曲线。](images/chroma-context-rot.png){#fig-agent-context-rot width="96%"}

| 概念 | 工程含义 |
| --- | --- |
| Context Window | 运行时或模型配置允许的总序列上限，包括需预留的输出 |
| Effective Context | 在特定任务、信息分布和成功标准下能够可靠利用的信息范围 |
| Context Budget | 运行时分配给指令、状态、证据、历史、记忆和输出的实际额度 |

Effective Context 由任务测得。检索召回率高可以提供证据，但一批互相冲突的材料也可能改变模型选择。可以固定同一份真实证据，逐步加入相似但不相关的片段，记录证据使用和答案正确率随输入长度的变化。这项检查将工作集质量和模型窗口上限联系起来。

### Context Builder 与计算预算

第 $t$ 次调用的输入表示为

$$
X_t=\operatorname{Pack}(I,G,S_t,K_t,M_t,H_t,O_t),
\qquad |X_t|+B_{\mathrm{output}}\le L_{\max}.
$$

$I$ 是指令与工具接口，$G$ 是目标，$S_t$ 是任务状态，$K_t$ 是本轮外部证据，$M_t$ 是召回的记忆，$H_t$ 是历史交互，$O_t$ 是工具观察。预算应按实际消息模板与 Tokenizer 计数，工具 schema、角色标记和引用包装也会占输入。扣除必需区块与输出预留后，候选集合 $\mathcal C_t$ 中的每个片段 $i$ 有装配长度 $l_i$。把选择过程写成

$$
\mathcal S^\star=\arg\max_{\mathcal S\subseteq\mathcal C_t}
    \left[ U(\mathcal S\mid G,S_t)-\lambda R(\mathcal S) \right],
\quad
\sum_{i\in\mathcal S}l_i\le B_{\mathrm{context}}.
$$

$U$ 描述对任务缺口的覆盖，$R$ 描述冗余、过期或冲突，$\lambda$ 控制二者的权衡。对必须同时获得“专家数”和“统计口径”的任务，可以把每个必需字段的首次有效覆盖记为正收益，第二份相同证据的边际收益较低。作用域、权限和必需引用适合设为装配前约束。一个可实现的顺序是先装系统指令、状态和不可省略的证据，再对候选去重和估计边际收益，最后随实时 Token 计数装配。较稳定的指令和静态工具说明放在前部有利于前缀复用，动态观察随后追加。

下方的交互仿真以 64K 窗口为例。系统指令与工具为 5K，状态为 2K，历史 12K，外部证据 14K，长期记忆 2K，工具观察 8K，实际输入 43K。预留输出 8K 后总占 51K，剩余 13K。将外部证据由 14K 调到 30K 时，总占 67K，需要至少腾出 3K。优先换出与当前子任务无关的观测或历史，保留可支撑计算的附录。

<iframe src="images/agent-lab.html#budget" title="64K 上下文预算交互实验" style="width:100%;height:390px;border:0" loading="lazy"></iframe>

### 上下文压缩、换出与恢复

MemGPT [[10]](#ref-10) 把固定的 Main Context 与外部 Recall Storage、Archival Storage 分开。@fig-agent-memgpt 中，Main Context 包括系统指令、可更新工作上下文和 FIFO，模型输出交给函数执行器。需要更久的历史时，函数访问外部存储并把结果送回上下文。

![MemGPT 的分层上下文管理结构。Packer 等 [[10]](#ref-10)，Figure 3，CC BY 4.0。](images/memgpt-system.svg){#fig-agent-memgpt width="97%"}

@fig-agent-memgpt-recall 展示了一次回读。模型调用 `recall_storage.search` 搜索旧消息，把命中的内容用于本轮回答。

![MemGPT 在对话中检索外部历史的实例。Packer 等 [[10]](#ref-10)，Figure 2，CC BY 4.0。](images/memgpt-paper.png){#fig-agent-memgpt-recall width="74%"}

@fig-agent-compaction 将四种策略放在同一份输入历史上。滑动窗口保留最近片段，主要风险是稍早出现的约束被清走。抽取式压缩复制原文中与任务有关的子集，能保留引用，仍有漏选风险。生成式 Compaction 重新撰写紧凑状态，带来额外模型调用和摘要错误。Offloading 把原文、截图或工具输出独立存储，在上下文留证据 ID 与位置，复核时承担检索和 I/O。模型层的 Latent Compression 将内容编码为连续表示，需要相应模型支持，适合和软件层的文本压缩分开分析。

![滑动保留、抽取、语义压缩与外置回读对输入序列的不同处理。File Store 的虚线连接表示引用及恢复路径。](images/context-management.png){#fig-agent-compaction width="82%"}

一个规格核验检查点可保存已完成字段、待计算字段、关键公式、证据 ID 和精确位置。当摘要只写“模型 B 使用 16 个专家”时，恢复逻辑仍应读 `experts/p27` 对照这 16 个是否包含共享专家。若工具回读发现内容哈希不匹配，重新核对此报告并更新任务状态。对于表格计算而言，摘要负责保持任务连续，独立的原文版本负责可验证性。

### Context Isolation 与 Progressive Disclosure

核验架构、核验性能和生成汇总表，各自使用不同的工作集。架构步骤需要参数配置与原文章节，性能步骤需要设备、精度和测量条件，最终生成只需汇总值和证据索引。需要关键词定位时，从轻量元数据取文档 ID 或章节名，遇到歧义才打开对应页。@fig-agent-disclosure 展示了三级装配的入口，用同一套引用把默认加载、任务片段和原始文件关联起来。

![渐进式加载的三级工作集。先给出轻量索引，再按子任务装入片段，需要核验时回读原文。](images/progressive-context.png){#fig-agent-disclosure width="83%"}

各子任务传递结构化结论和证据引用，能降低工具输出和无关历史对另一个阶段的干扰。访问授权仍由工具和存储边界执行。仅在上下文中省略文档内容时，持有可读引用的工具依旧需要鉴权。

## 记忆架构与生命周期

工作上下文处理当前调用，持久记忆为之后的任务提供可追溯、可修订的信息。“上次用户选中文”只有在知道谁确认、适用于哪些报告、何时生效时，才适合作为长期偏好召回。

### 从会话历史到独立记忆系统

@fig-agent-memory-evolution 保留五种形态。完整历史直接反映交互过程，摘要把较早的交互折叠为工作状态，外部检索将历史与输入解耦。主动管理增加了写入和更新接口，巩固则跨会话检查、整合并重组条目。真实系统可以同时保留原始历史、适用于恢复的摘要、少量固定注入的偏好，以及通过检索访问的长尾记录。

::: {#fig-agent-memory-evolution layout-ncol=2}
![从完整历史到外部检索](images/memory-evolution-1.png)

![从外部检索到主动管理和跨会话巩固](images/memory-evolution-2.png)

Agent 记忆的五种工程形态。两侧共同保留外部检索作为结构对照，重点观察输入、外部存储与控制器之间的变化。
:::

### Memory Runtime 与记忆读写

@fig-agent-memory-runtime 将模型与 Memory Manager 之间的 Write 和 Recall 画成不同方向。任务结果进入事件日志，候选记忆写入前做提取、去重与验证，查询从索引或知识图谱取回候选。来源、作用域、版本和有效期随条目保存，权限在查询侧和读原文侧执行。Memory Manager 可以由工具函数、规则、小模型和异步任务共同实现。

![LLMSys Memory Runtime。事件、索引和图承担不同的存储职责。Recall 返回通过过滤和排序的条目。](images/memory-runtime.png){#fig-agent-memory-runtime width="82%"}

| 操作 | 读取与写入行为 | 工程约束 |
| --- | --- | --- |
| Write | 从事件提取条目，绑定来源和作用域 | 只写可追溯、具有复用价值的观察 |
| Recall | 按访问权限、有效时间和作用域过滤，再评分 | 按任务预算返回少量条目与证据引用 |
| Update | 关闭旧有效区间或写入更正版本 | 写入和索引刷新可按版本或幂等键对账 |
| Consolidate | 去重、合并并提炼多次会话的共识 | 将派生产物连接到源记录 |
| Forget | 让条目失效，或按删除要求去除内容与索引 | 处理缓存、索引和必须同步清理的派生记忆 |

例如一条内部报告的语言偏好，可以保存为如下结构。其中 `valid_from` 表示现实中的生效时间，`recorded_at` 记录系统确认时间，`source` 指向支持该条记录的交互。

```json
{
  "memory_id": "mem_001",
  "type": "semantic",
  "subject": "user",
  "predicate": "preferred_table_language",
  "value": "Chinese",
  "scope": "internal_report",
  "source": "session_018#msg_07",
  "valid_from": "2026-12-10",
  "valid_to": null,
  "recorded_at": "2026-12-11T09:30:00+08:00",
  "version": 2,
  "status": "active"
}
```

对可见集合 $E(q,t,\text{scope})$ 中的记忆，可组合语义关联、近期性和重要性：

$$
s(m,q)=\alpha s_{\mathrm{semantic}}(m,q)
 +\beta s_{\mathrm{recency}}(m)
 +\gamma s_{\mathrm{importance}}(m),\qquad m\in E.
$$

三个分值宜归一化，并在过滤后再求排序。过期条目或无权访问的条目不会因高度相似进入结果。重复调用写入时，可用“来源事件 ID + 主体 + 谓词 + 作用域”识别同一候选，以免网络重试制造重复偏好。更新产生新版本，读侧可用版本号辨认索引仍指向旧记录的暂态，并从持久层重新校验。

### Dreaming 与跨会话记忆巩固

Anthropic 的 The Components of Agent Memory [[11]](#ref-11) 将可搜索的 Transcripts、模型写下的 Memory Notes、Wiki 等 Memory Representations，以及开场时注入的精简上下文分为四层。Dreaming 在会话之间重新遍历日志，对比既有笔记，修正错误、合并重复内容、创建链接和更新启动时的摘要。@fig-agent-dreaming 将四层记忆放在相邻会话之间。沿 Dreaming 框内从 Transcripts 发出的箭头，可以看到原始日志如何支持笔记、知识表示与注入上下文的更新。

![跨会话记忆的四个层次及 Dreaming 的读写关系。Anthropic [[11]](#ref-11)，Figure 1 原图。](images/anthropic-dreaming-hierarchy.webp){#fig-agent-dreaming width="98%"}

在规格核验里，第一次会话可记录“把 MoE 的共享专家和路由专家分别列出”；后续几次日志表明供应商的统计口径经常变化。后台整理可把经验改成带适用条件的笔记，并链接两份明确区分口径的报告。下一次会话先注入简洁规则，缺少信息时再查笔记和证据。Claude Code 的 Auto Memory [[12]](#ref-12) 采用类似的按需读取方式，入口文件只加载有上限的头部内容，主题文件需要时再打开。

@fig-agent-dreaming-wiki 将同一份企业文档集合的 Wiki 变化与任务得分画在一起。中央横轴为每次会话按 100 万 Token 折算的预算，采用对数刻度。该语料约 35 万文件、4.2 亿 Token，评测有 25 个问题。随着整理从 2 个会话增加到 128 个会话，图中 Wiki 示例从 103 页、766 条链接增加到 222 页、12,893 条链接。仅用 Wiki 的评分达标比例由 13% 到 48%，Wiki 加搜索由 54% 到 61%，仅搜索的对照为 53%。这里的百分比是评分准则满足率。研究报告还记录了 Wiki 加搜索每题约节约 20,000 Token，适用范围是该实验。Wiki 更适合提供高层结构和入口，查询明确原文时仍由搜索追到证据。额外的整理计算是否划算，可以用后文的摊销模型判断。

![左右分别是整理 2 次和 128 次后的 Wiki。中央对照仅用 Wiki、Wiki 加搜索与仅用搜索的评分结果。Anthropic [[11]](#ref-11)，Figure 10 原图。](images/anthropic-dreaming-wiki.webp){#fig-agent-dreaming-wiki width="100%"}

### 增量记忆更新与时序知识图谱

Zep 的 Graphiti [[13]](#ref-13) 将互动事件、实体和事实关系联系起来，允许事实关系携带有效时间与记录时间。Valid Time 回答“该事实何时成立”，Transaction Time 回答“系统在什么时候知道这个事实”。若通知在 12 月 10 日送达却追溯到 12 月 1 日生效，今天查 12 月 5 日应读到新规则；重放 12 月 5 日当时的判断只能使用那一天之前已经记录的版本。系统可以在事实边上保存有效、失效、创建及过期时间，查询时按两个时间维度过滤并追溯原事件。

Graphiti 项目示例 @fig-agent-graphiti 用 MENTIONS 边连接播客记录与相关实体，实体之间另有 WORKS_FOR、WORKED_FOR 等事实边。有效区间与记录时间由事实边的数据承载。

![Graphiti 项目中的来源事件、实体与事实边。](images/graphiti-project.svg){#fig-agent-graphiti width="58%"}

@fig-agent-temporal-memory 跟踪同一偏好如何演变。$t_0$ 起原全局偏好为英文，到 $t_1$ 关闭该区间，拆分成内部报告用中文、外部报告用英文。$t_2$ 的日文例外只作用于本任务，结束即失效。若直接覆盖全局字段，历史回放和外部报告都会取错值。

![偏好更正后的版本、有效区间和作用域变化。底行的临时例外随任务结束而失效。](images/temporal-memory.png){#fig-agent-temporal-memory width="89%"}

新增事实写新边，世界状态变化关闭旧区间，历史更正保留原版本与更正来源，单次例外写入任务状态。对删除请求，过期标记只改变召回，完整删除还涉及事件原文、索引、副本以及可追溯到该条目的派生摘要。时序图使依赖可追踪，也带来边更新、索引一致性和历史查询的维护成本。

### 多模态记忆与世界模型

机器人曾看到工具被移到桌子右侧，一轮只有文字摘要可能丢失参照坐标或动作结果。@fig-agent-multimemory 所示的事件检测从帧序列提取时空线索，保留三类记录。Episodic 记忆指向发现工具的原始片段。Semantic 记忆表达“工具在桌子右侧”及其置信来源。Trajectory 记忆保存移动动作、时间与结果。未来再找工具时，系统先匹配实体和空间线索，必要时回读原视频或定位轨迹。

![多模态事件、语义关系和轨迹记忆。来自同一事件的不同表示在读侧汇合。](images/multimodal-memory.png){#fig-agent-multimemory width="91%"}

视频制作 Agent 同样可持久化角色参考图、镜头时间区间与声音素材，用任务意图和元数据召回原件。时空观测的长期保存和召回可为 VLM、VLA 或世界模型提供历史条件。世界模型对下一状态和动作的建模留到对应章节。

## 知识与记忆的系统开销

接下来沿用同一核验工作负载，比较逻辑输入量、可复用前缀、实际新算的模型输入和额外调用。确定性仿真负责解释容量与计算，证据和记忆实验负责观察分数从哪一步产生。$K$ 与 $M$ 用十进制计算 Token 数，模型曲线另外用 Ki 表示 1024 Token 的档位。

### 上下文增长与累计计算负载

设首轮输入 $L_0$，每轮追加 $\Delta L$，共有 $T$ 次模型调用。第 $t$ 次调用带入前 $t-1$ 轮产生的历史，因此 Full History 的逻辑输入为

$$
N_{\mathrm{history}}(T)
=\sum_{t=1}^{T}\left[L_0+(t-1)\Delta L\right]
=T L_0+\frac{\Delta L\,T(T-1)}{2}.
$$

$\Delta L>0$ 时累计量随轮数二次增长。只保留 $W$ 轮、且每轮历史有界时，单轮至多 $L_0+W\Delta L$，累计量为 $O(T)$。定期压缩以周期 $C$ 将历史折叠至固定摘要，附加代价也随周期次数线性增长，前提是摘要和每次压缩的输入长度都有上限。按需加载以固定工作集替代历史，只计入返回的任务证据，检索器和 I/O 另计。

默认取 80 轮、初始 7K、每轮增长 2.5K、滑动和压缩周期均为 6 轮。压缩后的摘要为 2K，摘要调用复用 7K 公共输入并处理本周期原文及已有摘要，最后生成 2K 新摘要。按需加载假定每轮 8K。第 21 次调用的 Full History 已达到 57K，超过 64K 窗口扣除 8K 输出后的 56K 输入上限。仿真继续画出超窗的理论需求，以便比较增长趋势。足够长的可复用前缀可以减少真实 Prefill，逻辑输入的累计量仍然有助于定位容量拐点。

<iframe src="images/agent-lab.html#context" title="Agent 上下文增长与累计负载仿真" style="width:100%;height:580px;border:0" loading="lazy"></iframe>

### 上下文管理对参考模型计算的影响

采用 LLMSys 冻结规格 [[14]](#ref-14)。Dense 有 64 层，按三层 GDN 加一层 Gated GQA 重复，FFN 为稠密 SwiGLU。MoE 有 48 层 DSA，索引每 4 层共享，每个 Token 选择 256 个路由专家中的 16 个并经过 1 个共享专家。@fig-agent-model-paths 将相同的新后缀和前缀输入映射到两条路径。两个模型都有独立的 N-gram Embedding 扩展，配置的投影计入线性项，查表与访存另计。

![同一知识工作集在两个冻结参考模型中的计算路径。缓存状态随 Attention 路径不同而变化。](images/model-paths.png){#fig-agent-model-paths width="97%"}

设第 $t$ 次输入长度为 $L_t$，可复用前缀 $P_t$，新算后缀 $U_t=L_t-P_t$。每次矩阵乘加为 2 FLOPs，线性投影与激活 FFN 的一阶估算为

$$
F_{\mathrm{linear}}\approx
2P_{\mathrm{active,linear}}\sum_{t=1}^T U_t.
$$

这里 $P_{\mathrm{active,linear}}$ 指实际执行的线性参数，Embedding 查表、输出头处理的位置数、MLA 执行方式和 MoE 路由需单独处理。已缓存前缀仍被新后缀访问。一次标准因果 Attention 新算的 query–key 对数为

$$
A(P,U)=\sum_{i=1}^{U}(P+i)=UP+\frac{U(U+1)}{2},
$$

Dense 的 GQA 层使用这一访问量。MoE 的稀疏主 Attention 对每个位置至多选 $k=2048$ 个历史位置，配对量为

$$
A_{\mathrm{DSA}}(P,U)=\sum_{i=1}^{U}\min(P+i,k).
$$

索引选取要先对历史位置评分，仓库模型将索引评分与稀疏主计算分列。跨过 Top-$k$ 边界后，稀疏主计算的单 Query 配对数受限，索引评分仍随可见历史变化。GDN 的循环状态与短卷积状态为每序列固定容量，GQA 的 KV 与 MoE 的 MLA 潜状态和索引 Key 随保留的序列增长。DSA 计算只访问选中的位置，当前参考配置仍保存完整历史。命中前缀能降低新算量，保持同一个逻辑工作集时，其驻留状态没有按命中率缩小。以 8,192 Token、无前缀命中为例，Dense 和 MoE 分别需要约 794 和 650 TFLOPs 的算子小计，序列状态约为 709 和 456 MiB。将观察范围切至 2Ki 附近，可对照 DSA 的平均选中历史和可见历史如何逐渐分离。

<iframe src="images/agent-lab.html#models" title="Dense 与 MoE 的 Prefill 和缓存状态" style="width:100%;height:820px;border:0" loading="lazy"></iframe>

上述曲线复用仓库的 `estimate_model_flops.py` 与 BF16 缓存计算。模型在相同 $L_t,P_t$ 下比较单序列、末位置输出头的算子小计。Dense 默认的 GDN chunkwise 核、部分逐元素算子、MoE 专家通信和实际内核访存不在小计内，不能用算子小计排序实测速度。系统层的成本账还需加上检索、重排、压缩、模型调用及后台巩固：

$$
F_{\mathrm{system}}=F_{\mathrm{retrieve}}+F_{\mathrm{rerank}}
 +F_{\mathrm{compact}}+F_{\mathrm{prefill}}+F_{\mathrm{decode}}
 +F_{\mathrm{memory\ write}}+F_{\mathrm{dream}}.
$$

FLOPs、缓存字节、I/O 和时延保留各自的单位。命中统计应来自实际引擎的可复用前缀长度。语义相同的历史重写可能改变 Token 序列，从而失去 Prefix Cache 命中。工程评测需要同时记录逻辑输入、实际缓存命中、后缀长度与每种辅助模型的输入和输出。

### 记忆整理计算的收益与摊销

整理一次的成本为 $C_d$，直接检索一次成本为 $C_q$，整理后每次节省 $\Delta C_q$，每次任务分摊的增量维护成本为 $c_m$。直接检索到第 $N$ 次耗费 $NC_q$，整理后为 $C_d+N(C_q-\Delta C_q+c_m)$。净节省量为正时，平衡点是

$$
N_{\mathrm{break-even}}
=\left\lceil\frac{C_d}{\Delta C_q-c_m}\right\rceil,
\qquad \Delta C_q>c_m.
$$

教学设定中 $C_q=50\text{K}$、$C_d=2\text{M}$、$\Delta C_q=20\text{K}$，单位均设为等效 Token。维护为零时，100 次复用能平衡一次整理。加入每任务 5K 维护后，阈值上移到 134 次。若任务分布快速变化，导致每次节省少于维护投入，就需要减少整理范围或重新估计跨任务复用率。这是等质量假设下的成本比较，前文 Claude 实验的得分和 Token 变化保留原报告口径。

<iframe src="images/agent-lab.html#amortize" title="Dreaming 计算成本摊销实验" style="width:100%;height:480px;border:0" loading="lazy"></iframe>

### 检索质量、记忆正确性与任务完成质量

证据集合 $\mathcal G$ 来自对查询所需原文的标注，$\mathcal R_K$ 是排名前 $K$ 的候选。前者决定召回率分母，后者决定精确率分母：

$$
\mathrm{Recall@}K=\frac{|\mathcal R_K\cap\mathcal G|}{|\mathcal G|},
\qquad
\mathrm{EvidencePrecision@}K=\frac{|\mathcal R_K\cap\mathcal G|}{|\mathcal R_K|}.
$$

同时记录多证据完整覆盖和最终字段是否正确。即使全量原文都进入模型输入，旧事实排在新事实前面，也可能选错值。端到端实验需固定原文快照、问题、评价规则与模型，记录原文版本、检索调用及加载的 evidence ID。对跨会话记忆，增加回溯时间、as-of 时间、作用域和临时例外的切片，并统计确实召回了哪个版本。

本节的可执行小实验包含 16 份合成技术片段、6 道核验查询及 6 个偏好召回场景。它运行完整加载、BM25、稠密概念向量、RRF 混合、启发式联合重排与任务驱动补查。稠密向量由固定同义词和领域概念生成，重排用查询匹配、实体及来源特征直接打分，字段按确定性规则抽取。评测测量这些具体实现的工作轨迹。它适合检查计算逻辑、证据选择和时序约束，模型生成质量要用实际模型和代表性文档另测。

| 固定样例的检索路径 | 证据召回率 | 字段通过率 | 每题加载词数 | 每题搜索次数 |
| --- | ---: | ---: | ---: | ---: |
| 完整证据 | 100% | 83% | 114.0 | 0.00 |
| BM25 | 42% | 33% | 21.5 | 1.00 |
| 稠密概念向量 | 100% | 100% | 22.0 | 1.00 |
| 混合 | 67% | 50% | 21.3 | 1.00 |
| 混合加重排 | 100% | 100% | 22.8 | 1.00 |
| 主动补查 | 100% | 100% | 12.8 | 1.67 |

除完整证据基线外，表中统计每题最多加载三条。完整输入包含 Orion 的旧版本与勘误，按固定顺序抽取时先遇到了旧值。主动补查在此样例减少了加载词数，但增加搜索调用次数。需要比较出一个可用前沿时，应把搜索时延、重排模型调用、原文读取与 Prefill 一并纳入成本。记忆召回中，版本化存储用 scope、Valid Time 和 Transaction Time 通过全部六个案例；最近日志和简化摘要分别通过四个和三个。下方可逐题查看证据缺口、补查轨迹与版本选择。把每次搜索折算为可调的等效词数后，还可以观察质量—成本前沿如何变化。在这组数据上，主动补查与稠密概念向量的通过率相同。搜索权重从 0 增至每次约 14 个等效词时，成本较低的一方由主动补查变为一次稠密检索。

<iframe src="images/agent-lab.html#evaluation" title="证据召回、任务覆盖与记忆版本评测" style="width:100%;height:1030px;border:0" loading="lazy"></iframe>

在仓库根目录复现数据，脚本使用冻结配置和仓库内分析估算器，只依赖 Python 标准库。上下文和摊销界面中的曲线由浏览器按上文公式实时计算。也可在独立页面查看[装配](images/agent-lab.html#budget)、[增长](images/agent-lab.html#context)、[参考模型](images/agent-lab.html#models)、[摊销](images/agent-lab.html#amortize)和[评测](images/agent-lab.html#evaluation)。

```bash
python3 01-Foundations/03-Agents/02-ContextEngineering/images/agent_experiment.py
```

## 总结与思考

规格核验从发现一页缺失的附录开始。任务状态记住缺口，检索找到原文，Context Builder 在有限预算内装入关键页，模型把口径与参数重新对上，交付物记录结果及来源。会话之后，经过验证的核验经验可以形成有适用范围的持久记忆。再遇到同类问题时，Agent 可以先使用历史经验定位原文，仍按当前报告和版本完成判断。

知识获取、工作集管理和跨会话维护各有成本。在长任务中，先量化哪部分历史造成重复 Prefill，再看压缩、回读或后台整理能节省多少新算 Token，并用证据覆盖和版本正确性约束这些节省。后续 Agent Skills 关注的是如何把可复用经验进一步转为可执行的工作流程。

## 参考与引用

1. []{#ref-1}**论文** Lewis 等，[**Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**](https://arxiv.org/abs/2005.11401)，NeurIPS 2020
2. []{#ref-2}**工程示例** Pasfield 与 Okcular，[**Building Reliable Agents with Memory and Compaction**](https://developers.openai.com/cookbook/examples/agents_sdk/building_reliable_agents_memory_compaction)，OpenAI Cookbook，2026
3. []{#ref-3}**技术报告** Anthropic，[**Introducing Contextual Retrieval**](https://www.anthropic.com/research/contextual-retrieval)，2024
4. []{#ref-4}**综述** Robertson 与 Zaragoza，[**The Probabilistic Relevance Framework: BM25 and Beyond**](https://doi.org/10.1561/1500000019)，2009
5. []{#ref-5}**论文** Cormack、Clarke 与 Büttcher，[**Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods**](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)，SIGIR 2009
6. []{#ref-6}**工程文章** Anthropic，[**Effective context engineering for AI agents**](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)，2025
7. []{#ref-7}**工程文档** Microsoft，[**GraphRAG Indexing Architecture and Dataflow**](https://microsoft.github.io/graphrag/index/architecture/)
8. []{#ref-8}**论文** Faysse 等，[**ColPali: Efficient Document Retrieval with Vision Language Models**](https://arxiv.org/html/2407.01449v6)，2024，arXiv:2407.01449v6
9. []{#ref-9}**技术报告** Hong、Troynikov 与 Huber，[**Context Rot: How Increasing Input Tokens Impacts LLM Performance**](https://www.trychroma.com/research/context-rot)，Chroma，2025
10. []{#ref-10}**论文** Packer 等，[**MemGPT: Towards LLMs as Operating Systems**](https://arxiv.org/html/2310.08560v2)，arXiv:2310.08560v2
11. []{#ref-11}**技术报告** Anthropic，[**The Components of Agent Memory**](https://www.anthropic.com/research/components-of-agent-memory)，2026
12. []{#ref-12}**工程文档** Claude Code，[**How Claude remembers your project**](https://code.claude.com/docs/en/memory)
13. []{#ref-13}**论文** Rasmussen 等，[**Zep: A Temporal Knowledge Graph Architecture for Agent Memory**](https://arxiv.org/html/2501.13956)，2025，arXiv:2501.13956
14. []{#ref-14}**参考模型规格** LLMSys，[**贯穿全书的参考模型配置**](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md)，配置版本 1.2

<details><summary>配图来源与可编辑图稿</summary>

- LLMSys 教学结构图依据本节 `images/` 的 13 张作者截图重建。记忆形态两张截图均保留外部检索行，截屏工具浮层和内嵌旧图号由书页图注替代。图中工作空间参考 OpenAI Cookbook [[2]](#ref-2)。
- ColPali Figure 1 为论文 v6 原图，CC0。保留整图、图例和布局。 [论文原图](https://arxiv.org/html/2407.01449v6/images/final_architecture.png)
- MemGPT 分层管理架构和外部搜索示例为论文 v2 的 Figure 3 和 Figure 2，CC BY 4.0。 [分层架构原图](https://arxiv.org/html/2310.08560v2/memgpt_system_flow_2.svg) · [搜索示例原图](https://arxiv.org/html/2310.08560v2/memgpt_diagrams_wide_memory_search.png) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Standard RAG、Contextual Retrieval、在线重排链路和 Top-20 失败率均使用 Anthropic 技术文章的原图。 [架构、图表与实验设置](https://www.anthropic.com/research/contextual-retrieval)
- 单轮提示与 Agent 上下文装配的对照取自 Anthropic 的上下文工程文章。 [上下文工程原文](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
- Dreaming 分层图和 Wiki 曲线均使用 Anthropic 技术文章的原图。 [Figure 1](https://assets.claude.com/a0bcfa203214d817d2b4261b7188aba8be6db5b2.png) · [Figure 10](https://assets.claude.com/1d2dbef8673a89b6e02f9f64672a7a39f50d3884.png)
- Graphiti 示例保留原始 SVG 及 Neo4j 图形标记。 [项目原图](https://github.com/getzep/graphiti/blob/main/images/simple_graph.svg)
- Context Rot 保留 Chroma 原始坐标和图例。 [Chroma 实验设置与原图](https://www.trychroma.com/research/context-rot#repeated-words)
- 可编辑源文件与正文 PNG 同名。 [运行时架构](images/knowledge-runtime.drawio) · [上下文管理](images/context-management.drawio) · [Memory Runtime](images/memory-runtime.drawio) · [参考模型](images/model-paths.drawio)

</details>
