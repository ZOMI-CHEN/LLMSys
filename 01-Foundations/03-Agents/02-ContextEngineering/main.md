<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.2 Agent 知识与记忆 (DONE)

::: {.source-credit}
By ZOMI
:::

LLM 从训练中获得语言与领域知识，部署后的权重通常固定。最新发布的规范、正在变化的业务数据、昨天确认的交付要求，都需要在任务执行时取得。即使事实已经查到，模型每次推理可直接利用的也只是本轮上下文。工具结果和历史越积越多，模型既会遇到容量上限，也更难区分真正的证据和看似相关的材料。跨会话的连续性因此要由运行时来维护。

知识检索负责取得事实，上下文管理负责把所需证据和状态装入有限工作集，持久记忆则将值得复用的约束和经验留给以后。三者通过文件位置、证据版本和任务状态连接。一次搜索的结果可以改变下一轮的查找方向。用户明确确认的长期偏好可以当场保存，模型推断出的经验则要先用任务结果或独立证据验证。

例如，核对两份模型技术报告时，Agent 已有专家总数，但还缺一页能确定共享专家统计口径的附录。它需要取回原文、保留待核字段，并从此前会话恢复报告格式要求。@fig-agent-knowledge-runtime 将这几项依赖合在一起。权重提供已有的模型知识，运行时通过 Context Builder 决定本轮还需要哪些材料。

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



### 工作上下文与持久化状态

OpenAI Agents SDK 的证据审查示例 [[2]](#ref-2) 用 Sandbox Agent 的 `Compaction()` 管理会话长度，并演示如何通过 `OpenAIResponsesCompactionSession.run_compaction({"force": True})` 在应用选定的阶段边界触发压缩。示例要求保留后续审查需要的批次、引用、未决问题和交付物路径。强制压缩的示例函数只返回压缩前后的会话条目数，审查结论则另写成带引用的备忘录。

改图也需要同时装配几种状态。在[出图案例](../03-AgentApplications/section.html#绘图案例从失败观测到交付)中，最新预览定位失败箭头，确定版本的 `.drawio` 源稿给出边的 ID 和端点，正文规定失败观测应进入模型的下一轮决策。修订这一条边时，将三者连同产物版本号放进工作集即可。如果预览来自旧版，先按当前源稿重新导出，避免把旧截图里的节点位置当作当前状态。

映射到规格核验时，@fig-agent-workspace 四个分区各自拥有不同的生命周期。任务状态记录“做到了哪一步”，证据清单记录“事实从哪里来”，长期记忆记录“今后可能复用什么”，交付物保存“已经对用户给出的结果”。下面的 `workspace/` 是 LLMSys 的应用层教学设计。应用需要显式写入 `task_state.json`，并自行约定如何从检查点恢复。SDK 的会话压缩只负责缩短后续推理所需的上下文。

![LLMSys 证据核验工作空间。根据 OpenAI Cookbook 的实现抽象，保留 Evidence、Task State、Memory 与 Artifacts 的独立角色。](images/agent-workspace.png){#fig-agent-workspace width="75%"}

```json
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

### 知识索引、混合召回与重排

传统 RAG 的索引构建和在线查询是两条路径。离线将文档切分并记录文档 ID、版本、位置，对切片建立倒排索引和向量索引。在线把查询分别发给稀疏和稠密检索器，融合候选后再决定装入多少原文。倒排索引能迅速定位原样出现的型号、配置键和数字短语。稠密向量适合把“每次选中的分支”与“每 token 激活的路由专家”匹配起来。

BM25 [[3]](#ref-3) 对匹配词给出受文档长度归一化的饱和权重。设文档切片 $d$ 长度为 $|d|$，平均切片长度为 $\overline{|d|}$，词 $w$ 在切片中的频次为 $f(w,d)$，取查询中去重后的词项，得到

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

文档向量可在索引阶段归一化并保存，查询时用内积评分。全量精确搜索随文档数 $N$ 和维度 $d_e$ 产生 $O(Nd_e)$ 量级的相似度计算。ANN 用额外索引与近似搜索缩小访问集合，需要在召回、内存和延迟之间标定。对专家数量范围、报告年份和版本等有明确形式的条件，可以在向量访问前做 SQL 或元数据过滤。两路排序的分值尺度不同时，可用 Reciprocal Rank Fusion [[4]](#ref-4) 按名次融合：

$$
s_{\mathrm{RRF}}(d)=\sum_{j:d\in R_j}\frac{1}{c+\operatorname{rank}_j(d)}.
$$

$c>0$ 控制排名前部的权重差，缺席的列表贡献为零。由此得到一组候选原文，再检查权限、重复切片与可用预算。

@fig-agent-encoders 左侧的 Bi-Encoder 将查询 token 和文档 token 送进各自的编码路径，产出定长向量。两路可共享权重，也可以单独训练。只要文档及编码器版本固定，文档向量就可以预计算。右侧的 Cross-Encoder 把查询与候选文档拼为一条序列，通过层间注意力建立词对到词对的交互，再由评分头输出相关性。对 $N$ 个文档先召回 $K$ 个候选，可将联合编码次数从 $N$ 压到 $K$。若每对输入长为 $l_q+l_d$，普通全注意力评分的交互项随 $(l_q+l_d)^2$ 增长，段落过长时还要处理截断。

![Bi-Encoder 以独立编码的向量召回，Cross-Encoder 对候选查询—文档对联合计算相关性。](images/retrieval-encoders.png){#fig-agent-encoders width="95%"}

切分会丢掉父文档语义。写着“这个值在推理阶段为 16”的片段，单独看既没有模型名，也没有字段名。Contextual Retrieval [[5]](#ref-5) 在建索引前读取父文档，为切片生成通常约 50 到 100 token 的定位说明，然后把说明前置到切片，为两路索引提供相同的背景。证据清单仍应保留原始切片及页码，以便区分原文和生成的说明。

在线检索也有两个独立的预算。融合排序保留 Top N 个候选交给重排器，重排之后只取 Top K 进入生成模型。@fig-agent-contextual-index 对照了普通双路检索与上下文化索引加重排。提高 N 会增大重排计算，调大 K 则会增加生成模型的输入。

::: {#fig-agent-contextual-index layout-ncol=1}
![普通 RAG 的索引及两路召回](images/anthropic-standard-rag.webp)

![上下文化切片、两路召回与在线重排](images/anthropic-reranking.webp)

Anthropic [[5]](#ref-5) 原图对照。上图给出普通检索的索引与融合，下图标出父文档补充切片背景的离线环节，以及融合与生成之间的在线重排。
:::

Anthropic 的报告用 $1-\mathrm{Recall@20}$ 评估前 20 个切片的检索失败率。@fig-agent-retrieval-results 左侧的常规向量、混合和重排配置分别为 5.7%、5.0% 和 3.5%。右侧的上下文化配置对应为 3.7%、2.9% 和 1.9%。报告按同一基线给出的相对降幅约为 49% 和 67%。其中重排设置为先召回 150 项，再选 20 项。这里改善的是该评测中的证据覆盖，端到端答案还取决于是否加载、理解并正确引用这些证据。

![常规检索与上下文化检索的 Top-20 失败率。左右同色柱对应同一类检索配置。Anthropic [[5]](#ref-5) 原始评测图。](images/anthropic-retrieval-results.webp){#fig-agent-retrieval-results width="98%"}

**实验 3.2-1a　检索排序与候选召回**　`可执行算法实验`。选择查询和检索器，查看标注证据出现在已加载序列的哪一位。这组独立语料有 16 个合成片段，报告名为 Lyra、Cygnus、Draco 和 Pegasus。它有自己的字段金标，例如 Lyra 的路由专家数为 256。全章共用的 Zenith、Orion、Vesta 报告快照在其他实验中继续使用。这里用预设概念向量和确定性排序检查索引、重排和回读。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#recall" title="检索排序与候选召回" width="100%" height="400" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

加载深度相同，候选次序仍可能不同。对需要多个字段的查询，要跟踪每条证据是否被加载，下一步还需要验证版本与来源。

### Agentic Retrieval

知识获取的触发条件可以由任务状态决定。固定检索接受一条给定查询，主动检索则根据已取得的证据判断还缺什么，再决定是否发起下一次访问。稠密索引能在路径未知、词面不同的情况下提供候选。已知文件名或确切符号时，文件名和正则搜索通常能给出更直接的定位。已有路径、页码或行号时，可以按引用读取原文，避免再次遍历整个语料。

Claude Code 的文件工具 [[6]](#ref-6) 提供了现成例子。先用 `Glob` 找文件，用 `Grep` 搜索符号和配置键，再用 `Read` 读取命中范围及其邻近定义。即使仓库没有构建向量索引，这条路径也可以工作。在较大的文档集合中，预索引召回和文件回读也可以组合使用，以索引发现候选，用原始路径确认版本与上下文。

主动检索从尚未解决的问题出发。查询改写（Query Reformulation）从已有证据提取术语、版本或路径，形成更精确的下一次请求。检索路由（Retrieval Routing）根据缺口选择搜索、索引、文件读取或结构化查询。证据充分性（Evidence Sufficiency）检查待核字段是否有可定位、口径一致的来源。证据够用就结束检索，预算先用完则保留未决项。

假设摘要只给出专家总数，任务还要核验 Orion v2 的共享专家数。@fig-agent-agentic-retrieval 比较三条检索路径。固定 RAG 依预设流程检索一次，预设多跳按既定结构先识别模型，再查参数表。Agentic Retrieval 读到摘要没有覆盖字段，才决定沿版本和章节改查，并在回读后判断是否继续。

![同一证据缺口下的固定 RAG、预设多跳和 Agentic Retrieval。每一路标出了下一跳的决定方。](images/retrieval-path-comparison.png){#fig-agent-agentic-retrieval width="75%"}

如果已有页码，可以直接用 `Read` 读取该页并核对表头。缺少版本或页码时，任务状态继续保留证据缺口，直到找到可定位的原文或用完检索预算。

### 分层与图结构知识访问

跨文档问题往往要先识别同一对象，再决定回读哪些证据。Microsoft GraphRAG [[7]](#ref-7) 先切分文档并写出 Text Units，从这些片段抽取 Entities 与 Relationships，形成可回溯到原文的图结构。社区发现以实体关系图为输入，得到层次化的 Communities，再由这些社区生成 Community Reports。片段、实体和报告可以分别建立向量表示。局部查询常从实体进入邻域和原文，全局查询则利用社区报告组织跨文档的线索。建图和生成报告会消耗离线计算，索引更新也必须同步维护引用。

```{mermaid}
%%| label: fig-agent-graphrag-index
%%| fig-cap: "Microsoft GraphRAG 官方索引工作流。工作流源代码取自官方 Indexing Architecture。"
%%| fig-width: 7
%%| fig-height: 5
---
title: Basic GraphRAG
---
stateDiagram-v2
    [*] --> LoadDocuments
    LoadDocuments --> ChunkDocuments
    ChunkDocuments --> ExtractGraph
    ChunkDocuments --> ExtractClaims
    ChunkDocuments --> EmbedChunks
    ExtractGraph --> DetectCommunities
    ExtractGraph --> EmbedEntities
    DetectCommunities --> GenerateReports
    GenerateReports --> EmbedReports
```

@fig-agent-graphrag-index [[7]](#ref-7) 中，从 `ChunkDocuments` 分出的 `ExtractClaims` 与 `EmbedChunks` 也依赖文本片段。核验数值时，摘要仍只是线索。沿 @fig-agent-evidence-graph 的绿色路径，从模型实体进入 `shared` 字段，再沿附录参数表回到原文。橙色支路中的 v1 记录即使碰巧给出同一个数，也不满足任务锁定的 v2 版本。

![从查询到原文证据和当轮上下文。示意值取自全章共享报告快照，附录路径和证据 ID 是教学标记。](images/evidence-graph.png){#fig-agent-evidence-graph}

[全章共享报告快照](../01-AgentWorkload/labs/report-fixture.json)中的 Orion v2 在第 12 页记录共享专家数为 2。核验表同时保留数值和证据指针 `Orion/v2/p12/shared`。后续版本出现勘误时，可以据该指针回读原文，并找出哪些交付字段需要重核。这里沿用全章任务快照，前面的检索实验使用本节独立的 16 片段语料。

### 多模态知识检索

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

检索可以发现更多候选，LLM 每轮却只有有限的输入空间。接下来要决定哪些证据现在就读、哪些只保留引用，以及还要给生成留出多少空间。

## 上下文装配与动态管理

从知识库找回原始证据之后，Agent 还要为单次模型调用建立可控的工作集。Agent 需要在有限的窗口中优先装入能支持本轮判断的材料，同时为生成预留空间。

@fig-agent-context-engineering 对照了单轮查询与循环执行的 Agent。右侧先从文档、工具、记忆和历史消息里筛选本轮输入，工具返回的结果进入消息历史，再成为下一轮可选的上下文。

![单轮提示与 Agent 上下文装配的对照。右侧显示候选信息的筛选和工具结果回流。Anthropic [[9]](#ref-9) 原图。](images/anthropic-context-engineering.webp){#fig-agent-context-engineering width="100%"}

### 上下文容量与信息利用

Chroma 的 Context Rot [[10]](#ref-10) 固定问题和与它高度匹配的证据，分别放入零个、一个和四个容易混淆的干扰项，比较不同输入长度下的答题表现。当输入中有多条措辞相近、适用条件不同的记录时，证据进入上下文也仍可能被错误归因。这项结果说明装配器应保留区分事实的上下文，例如版本、来源和适用条件，并减少表面相似的无关候选。

![长上下文中干扰项数量与表现。Chroma [[10]](#ref-10) 的 Impact of Distractors 实验，采用 arXiv 背景语料及 Paul Graham 主题证据。](images/chroma-context-rot.png){#fig-agent-context-rot width="96%"}

| 概念 | 工程含义 |
| --- | --- |
| Context Window | 运行时或模型配置允许的总序列上限，包括需预留的输出 |
| Effective Context | 在特定任务、信息分布和成功标准下能够可靠利用的信息范围 |
| Context Budget | 运行时分配给指令、状态、证据、历史、记忆和输出的实际额度 |

Effective Context 由任务测得。检索召回率高可以提供证据，但一批互相冲突的材料也可能改变模型选择。可以固定同一份真实证据，逐步加入相似但不相关的片段，记录证据使用和答案正确率随输入长度的变化。这项检查将工作集质量和模型窗口上限联系起来。

### Context Builder 与预算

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

$U$ 描述对任务缺口的覆盖，$R$ 描述冗余、过期或冲突，$\lambda$ 控制二者的权衡。对必须同时获得“专家数”和“统计口径”的任务，可以把每个必需字段的首次有效覆盖记为正收益，第二份相同证据的边际收益较低。作用域、权限和必需引用适合设为装配前约束。一个可实现的顺序是先装系统指令、状态和不可省略的证据，再对候选去重和估计边际收益，最后随实时 token 计数装配。较稳定的指令和静态工具说明放在前部有利于前缀复用，动态观察随后追加。

下方的交互仿真以 64K 窗口为例。系统指令与工具为 5K，状态为 2K，历史 12K，外部证据 14K，长期记忆 2K，工具观察 8K，实际输入 43K。预留输出 8K 后总占 51K，剩余 13K。将外部证据由 14K 调到 30K 时，总占 67K，需要至少腾出 3K。优先换出与当前子任务无关的观测或历史，保留可支撑计算的附录。

**算例 · 数学推导**　64K 窗口与输出预留的取舍见上表。

### 上下文压缩、清理与恢复

MemGPT [[11]](#ref-11) 把固定的 Main Context 与外部 Recall Storage、Archival Storage 分开。@fig-agent-memgpt 中，Main Context 包括系统指令、可更新工作上下文和 FIFO，模型输出交给函数执行器。需要更久的历史时，函数访问外部存储并把结果送回上下文。

![MemGPT 的分层上下文管理结构。Packer 等 [[11]](#ref-11)，Figure 3，CC BY 4.0。](images/memgpt-system.png){#fig-agent-memgpt width="97%"}

工具循环里，最先膨胀的往往是结果正文。Anthropic Cookbook 的一次文档任务 [[12]](#ref-12) 中，文件读取结果约占基线峰值的 96.3%。基线第 5 轮完成，峰值为 335,279 token。启用 Tool Result Clearing 的运行第 7 轮完成，峰值为 173,137 token。这组记录说明清理可以降低峰值，也可能改变后续调用数量。

在 Claude API 的 Context Editing [[13]](#ref-13) 中，清理发生在服务端装配阶段。达到阈值后，API 让较早的工具结果在模型视野中变成占位文本，调用记录仍在，最近的若干结果可保留，客户端继续维护完整历史。图中的 `Ref.` 表示应用侧用于回读的引用。要再次核验原文，应用仍须保存路径、版本或结果 ID。Compaction 把较早的会话和工作状态转换成供后续推理使用的紧凑表示。平台可以采用文本摘要、结构化状态或不透明的压缩表示。由模型生成摘要时，还需计入额外的推理开销。Memory 写入窗口之外的存储，后续通过索引或工具读取。三者可组合使用，各自的恢复成本分别体现为工具回读、恢复摘要后补查原文、以及记忆召回和版本检查。

![工具结果清理、会话压缩和外置记忆作用于消息序列的不同位置。](images/context-management.png){#fig-agent-compaction width="92%"}

删改早期结果或重组会话，可能使原来的缓存前缀失效。50K 输入若已复用 45K，本次只需处理 5K 新输入。压缩为 20K 后，若前缀完全失效，本次需处理全部 20K。逻辑输入降了 60%，新增 Prefill 却多了 15K。后面的联合仿真把这一笔同压缩调用、后续缓存重建和累计新算量一起记录。

一个规格核验检查点可保存已完成字段、待计算字段、关键公式、证据 ID 和精确位置。当摘要只写“模型 B 使用 16 个专家”时，恢复逻辑仍应读 `experts/p27` 对照这 16 个是否包含共享专家。若工具回读发现内容哈希不匹配，重新核对此报告并更新任务状态。对于表格计算而言，摘要负责保持任务连续，独立的原文版本负责可验证性。

**实验 3.2-1b　证据完整性与任务正确性**　`可执行算法实验`。先选 Cygnus 的 Top-$k$ 勘误查询。修订的是每个 token 选中的路由专家数，由 4 改为 8。全部证据含有修订值，召回为 100%，但旧版排在前面，确定性抽取返回 4。切换概念向量或主动检索，再观察 8 何时排在前面或成为唯一可用的版本。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#evidence" title="证据完整性与任务正确性" width="100%" height="390" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

这个对照隔离了排序、版本和抽取次序。一份交付表还必须记录命中的证据 ID、报告版本和页码，才能解释错误来自漏召回还是选错证据。

### 隔离与渐进式加载

核验架构、核验性能和生成汇总表，各自使用不同的工作集。架构步骤需要参数配置与原文章节，性能步骤需要设备、精度和测量条件，最终生成只需汇总值和证据索引。需要关键词定位时，从轻量元数据取文档 ID 或章节名，遇到歧义才打开对应页。在前面的文件访问示例中，项目入口和文件路径可以常驻，命中片段只交给当前子任务，完整原件则按需回读。

::: {.callout-note collapse="true"}
## 渐进加载的三层工作集

从轻量索引得到文档指针后，子任务先加载当前工作集。只有在字段需要核验时，才沿指针打开原文。

![从常驻元数据到子任务工作集，再到按需访问原文。](images/progressive-context.png){width="75%"}

命中文档时可以只记录路径。原文只有在读取并选入请求后才进入模型上下文。
:::

各子任务传递结构化结论和证据引用，能降低工具输出和无关历史对另一个阶段的干扰。访问授权仍由工具和存储边界执行。仅在上下文中省略文档内容时，持有可读引用的工具依旧需要鉴权。

把这些操作合起来，上下文工程就是面向 LLM 推理的工作集管理。Select 筛选相关材料，Load 装入本轮上下文，Retain 保留必要约束、证据和稳定前缀，Evict 清理不再需要的历史或工具结果，Compress 缩减历史表示，Reload 根据引用回读原文。它与操作系统的工作集管理都要在有限容量内决定留什么、何时重新加载。这里还要按语义相关性和信息优先级取舍，压缩也可能丢失细节，恢复时需要回读原始证据。

当前工作集能让任务继续执行。会话结束后仍要复用的偏好、事实和经验，则需要独立存储并明确写入条件。

## 记忆架构与生命周期

工作上下文处理当前调用，持久记忆为之后的任务提供可追溯、可修订的信息。“上次用户选中文”只有在知道谁确认、适用于哪些报告、何时生效时，才适合作为长期偏好召回。

### 分层记忆与 Memory Runtime

把每轮消息直接附在下一次调用之后，历史长度会随任务增长。摘要可以把早期进展折叠为当前状态，外部索引则让事实在被查询时才进入窗口。写入能力增加以后，系统能维护独立记忆条目，由后台任务对重复或过期信息做巩固。@fig-agent-memory-evolution 把五种形态合为一条横向对照，展示模型输入和持久化数据的边界如何变化。

![五种记忆形态及各自访问的数据。](images/memory-evolution.png){#fig-agent-memory-evolution width="100%"}

@fig-agent-memory-runtime 将模型与 Memory Manager 之间的 Write 和 Recall 画成不同方向。事件日志（Event Log）记录已发生的事。模型从中提取候选记忆（Candidate Memory），去重并按信息类型验证。达到写入条件的条目才成为可供后续召回的持久化记忆（Validated Memory）。来源、作用域、版本和有效期随条目保存，权限在查询侧和读原文侧执行。Memory Manager 可以由工具函数、规则、小模型和异步任务共同实现。

用户明确确认的长期偏好可以立即保存。已核实的外部事实随证据和有效时间写入。单次临时要求留在 Task State。模型推断的偏好先作为候选，执行经验由任务结果或后续独立证据验证。观察本身可以直接入日志，从一次观察归纳通用规则需要额外证据。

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

三个分值宜归一化，并在过滤后再求排序。过期条目或无权访问的条目不会因高度相似进入结果。重复调用写入时，可用“来源事件 ID + 主体 + 谓词 + 作用域”识别同一候选，以免网络重试制造重复偏好。更新产生新版本，读取时可用版本号发现尚未更新的索引，并回到持久层核对。

### 跨会话读写与复用

Claude Code [[14]](#ref-14) 的 `CLAUDE.md` 由使用者维护，用来记录工作规则。启用 Auto Memory 后，Claude 将经验存到项目对应的 `~/.claude/projects/<project>/memory/`。会话启动载入 `MEMORY.md` 的前 200 行或 25 KB，以先到者为准。主题文件在需要时通过文件工具读取。项目规则和自动记忆都作为模型上下文使用。

```json
repository/
  CLAUDE.md                        # 用户维护的项目指令
~/.claude/projects/<project>/memory/
  MEMORY.md                        # 启动时加载的短索引
  models.md                        # 经核验的统计口径与来源
  preferences.md                   # 用户确认的报告格式及作用域
```

Session A 遇到口径差异并核对附录后，把原文位置与待办记入任务状态。用户明确更正内部报告语言，这条长期偏好可立即写入 `preferences.md`。当次要求用日文的例外只写当前 Task State，任务结束就失效。模型统计口径若只在一份报告中出现，先保存带版本的事实，由后续独立证据确认后才提炼为通用核验经验。

```diff
 # preferences.md
-- 所有模型规格表默认使用英文。
+- 内部模型规格表使用中文。来源 session_018#msg_07。
+- 对外交付的模型规格表使用英文。来源 session_018#msg_07。
```

若入口索引曾写着“报告默认英文”，这一句也要改为短引用 `[报告语言](preferences.md) · 按内部、对外区分`。Session B 启动时先得到主题名和适用范围，制作内部报告时再读取 `preferences.md`。如果发现某条偏好的来源被误解，可以按事件标识回查用户原话，增量修正主题，并重建依赖它的摘要。@fig-agent-memory-file-lifecycle 展开了入口、主题文件和第二次会话之间的关系。

![按 Claude Code 文件式记忆机制构造的跨会话案例。写入阶段更新主题文件和入口索引，新会话按需读取主题。](images/memory-file-lifecycle.png){#fig-agent-memory-file-lifecycle width="75%"}

### Dreaming 与跨会话记忆巩固

Anthropic 的 The Components of Agent Memory [[15]](#ref-15) 将可搜索的 Transcripts、模型写下的 Memory Notes、Wiki 等 Memory Representations，以及开场时注入的精简上下文分为四层。Dreaming 在会话之间重新遍历日志，对比既有笔记，修正错误、合并重复内容、创建链接和更新启动时的摘要。@fig-agent-dreaming 将四层记忆放在相邻会话之间。沿 Dreaming 框内从 Transcripts 发出的箭头，可以看到原始日志如何支持笔记、知识表示与注入上下文的更新。

![跨会话记忆的四个层次及 Dreaming 的读写关系。Anthropic [[15]](#ref-15)，Figure 1 原图。](images/anthropic-dreaming-hierarchy.webp){#fig-agent-dreaming width="98%"}

在规格核验里，第一次会话可记录“把 MoE 的共享专家和路由专家分别列出”；后续几次日志表明供应商的统计口径经常变化。后台整理可把经验改成带适用条件的笔记，并链接两份明确区分口径的报告。下一次会话先注入简洁规则，缺少信息时再查笔记和证据。Claude Code 的 Auto Memory [[14]](#ref-14) 采用类似的按需读取方式，入口文件只加载有上限的头部内容，主题文件需要时再打开。

@fig-agent-dreaming-wiki 将同一份企业文档集合的 Wiki 变化与任务得分画在一起。中央横轴为每次会话按 100 万 token 折算的预算，采用对数刻度。该语料约 35 万文件、4.2 亿 token，评测有 25 个问题。随着整理从 2 个会话增加到 128 个会话，图中 Wiki 示例从 103 页、766 条链接增加到 222 页、12,893 条链接。仅用 Wiki 的评分达标比例由 13% 到 48%，Wiki 加搜索由 54% 到 61%，仅搜索的对照为 53%。这里的百分比是评分准则满足率。研究报告还记录了 Wiki 加搜索每题约节约 20,000 token，适用范围是该实验。Wiki 更适合提供高层结构和入口，查询明确原文时仍由搜索追到证据。Dreaming 产出的笔记和 Wiki 仍可能带入错误或过度归纳。需要据此作出事实判断时，要回查原始记录并核对版本。

![左右分别是整理 2 次和 128 次后的 Wiki。中央对照仅用 Wiki、Wiki 加搜索与仅用搜索的评分结果。Anthropic [[15]](#ref-15)，Figure 10 原图。](images/anthropic-dreaming-wiki.webp){#fig-agent-dreaming-wiki width="100%"}

### 时序记忆与冲突管理

Zep 的时序知识图谱 [[16]](#ref-16) 将互动事件、实体和事实关系联系起来，允许事实关系携带有效时间与记录时间。Valid Time 回答“该事实何时成立”，Transaction Time 回答“系统在什么时候知道这个事实”。若通知在 12 月 10 日送达却追溯到 12 月 1 日生效，今天查 12 月 5 日应读到新规则；重放 12 月 5 日当时的判断只能使用那一天之前已经记录的版本。系统可以在事实边上保存有效、失效、创建及过期时间，查询时按两个时间维度过滤并追溯原事件。

Graphiti 项目示例 @fig-agent-graphiti 用 MENTIONS 边连接播客记录与相关实体，实体之间另有 WORKS_FOR、WORKED_FOR 等事实边。有效区间与记录时间由事实边的数据承载。

![Graphiti 项目中的来源事件、实体与事实边。](images/graphiti-project.png){#fig-agent-graphiti width="58%"}

@fig-agent-temporal-memory 跟踪同一偏好如何演变。$t_0$ 起原全局偏好为英文，到 $t_1$ 关闭该区间，拆分成内部报告用中文、外部报告用英文。$t_2$ 的日文例外只作用于本任务，结束即失效。若直接覆盖全局字段，历史回放和外部报告都会取错值。

![偏好更正后的版本、有效区间和作用域变化。底行的临时例外随任务结束而失效。](images/temporal-memory.png){#fig-agent-temporal-memory width="75%"}

新增事实写新边，世界状态变化关闭旧区间，历史更正保留原版本与更正来源，单次例外写入任务状态。对删除请求，过期标记只改变召回，完整删除还涉及事件原文、索引、副本以及可追溯到该条目的派生摘要。时序图使依赖可追踪，也带来边更新、索引一致性和历史查询的维护成本。

**实验 3.2-3　跨会话记忆与版本更新**　`可执行规则实验`。以第 10 天生效的内部报告偏好为例，系统第 12 天才收到更正。切换事实生效日、已知日和用途，比较日志、摘要与版本化读取。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#memory" title="跨会话记忆与版本更新" width="100%" height="480" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

第 11 天回溯内部报告时，如果系统截至第 11 天还未收到更正，就只能使用当时知道的英文偏好。以第 20 天的知识回看同一天则得到中文。低层存储可以相同，读路径仍要同时满足可见性、有效区间和作用域。

### 多模态记忆

对具身 Agent 来说，“工具在桌子右侧”缺少可复查的坐标和观测。BSC-Nav [[17]](#ref-17) 将 RGB-D 图像与位姿写入结构化空间记忆。Landmark Memory 关联可辨认的多模态线索与三维位置。Cognitive Map 沿移动轨迹累积自视角观测，并将体素化轨迹整理为可查询的全局空间表示。前者回答某个地标对应什么和在哪里，后者提供跨时刻的路线与空间关系。

收到任务后，Working Memory 按当前目标组织相关地标、路线或局部地图，再供多模态大模型推理。这样历史观测仍带有可访问的空间结构，下一轮可以根据任务改变召回范围。Figure 1 的中间分图给出了观测、两条记忆构建路径和按任务组成工作记忆的依赖。

![BSC-Nav 的结构化空间记忆架构。Ruan 等 [[17]](#ref-17)，Nature Communications 17, 8061（2026），Figure 1，CC BY-NC-ND 4.0。](images/bsc-nav-figure-1.png){#fig-agent-multimemory width="100%"}

::: {.callout-note collapse="true"}
## 同一组帧的三种记忆读法

从左侧的连续帧出发，沿三条路径查找原始观测、物体关系和动作轨迹。

![教学示意。视觉事件分流为原始观测、物体关系与动作轨迹，再按任务需要召回。](images/multimodal-memory.png)

核实看见了什么时回放原始帧，定位物体时读取关系，决定后续动作时查阅轨迹和结果。
:::

跨会话记忆让原本要反复寻找的内容可以复用，也增加了存储、索引更新和后台整理的开销。接下来在相同的证据质量要求下，比较保留历史、按需读取和提前整理各自的成本。

## 知识与记忆的系统开销

直接携带历史、按需读取证据和预先整理长期记忆，分别将成本放在模型输入、在线查找和后台计算。下面沿同一任务核算这些成本。先看工作集和缓存前缀如何变化，再用冻结模型估算算子负载，最后看重复使用多少次才能摊薄整理成本。$K$ 与 $M$ 采用十进制 token 数，模型曲线另用 Ki 表示 1024 token。

### 上下文增长与缓存复用

设首轮输入 $L_0$，每轮追加 $\Delta L$，共有 $T$ 次模型调用。第 $t$ 次调用带入前 $t-1$ 轮产生的历史，因此 Full History 的逻辑输入为

$$
N_{\mathrm{history}}(T)
=\sum_{t=1}^{T}\left[L_0+(t-1)\Delta L\right]
=T L_0+\frac{\Delta L\,T(T-1)}{2}.
$$

$\Delta L>0$ 时累计量随轮数二次增长。只保留 $W$ 轮、且每轮历史有界时，单轮至多 $L_0+W\Delta L$，累计量为 $O(T)$。定期压缩以周期 $C$ 将历史折叠至固定摘要，附加代价也随周期次数线性增长，前提是摘要和每次压缩的输入长度都有上限。按需加载以固定工作集替代历史，只计入返回的任务证据，检索器和 I/O 另计。

默认任务为 80 轮，首轮 7K，每轮增量 2.5K，压缩或清理周期为 6 轮。压缩保留 2K 摘要并单独记录摘要输入与输出。清理策略假设被清理结果以每轮 250 token 的调用记录及占位保留。对照从首次改写开始，新前缀随后续轮次重新建立。未压缩的完整历史在第 21 轮超过 56K 输入限额，后续曲线按理论需求显示。

每轮单列逻辑输入、缓存前缀、未缓存输入、主模型生成量，以及辅助模型输入和输出。仿真固定每轮生成 250 token，并将其包含在后续历史增量内。累计 token 处理量把主模型未缓存输入、当轮输出与辅助输入和输出各计一次。它只说明处理量：Prefill 和 Decode 的开销不同，主模型和压缩模型的每 token 算量也不同，而新 Query 仍可能访问命中的前缀。比较计算需要按调用分别估算 FLOPs，序列状态则以 MiB 单列。单轮编辑默认对照 50K、90% 命中与 20K、零命中。

**实验 3.2-2　上下文管理与缓存复用**　`数学算例`。两图共用第 3 轮压缩参考线。默认保留历史时该轮为 50K 输入、45K 命中、5K 未命中。改写后为 20K 输入、零命中、20K 未命中。

::: {.content-visible when-format="html"}

~~~{=html}
<iframe src="../01-AgentWorkload/labs/chapter-labs.html#prefix" title="上下文管理与缓存复用" width="100%" height="535" style="display:block;border:0;margin-block:24px" loading="lazy"></iframe>
~~~

:::

逻辑输入减少 60%，新增 Prefill token 却变为 4 倍。实际算量还取决于后缀访问前缀的 Attention、恢复开销，以及压缩模型另外处理的输入。图中三者单列。

### 参考模型计算分析

在 Agent 层，检索范围和压缩周期决定逻辑输入长度及缓存命中。模型层则要把同一个前缀与后缀映射到不同的算子与状态。采用 LLMSys 冻结规格 [[18]](#ref-18)，Dense 的 64 层混用 GDN 与 Gated GQA，FFN 为稠密 SwiGLU。MoE 的 48 层采用 DSA，索引每 4 层共享，每个 token 选 16 个路由专家并经过 1 个共享专家。两种模型的计算路径和驻留状态如下。N-gram 配置的投影计入线性项，查表与访存另计。

| 参考模型 | Prefill 的主要路径 | 每序列驻留状态 |
| --- | --- | --- |
| LLMSys-50B Dense | GDN 递推与 Gated GQA，稠密 FFN | 固定的递归与卷积状态，随历史增长的 GQA KV |
| LLMSys-500B-A40 MoE | DSA 索引先评分，再执行稀疏 Attention 和选中专家的 FFN | 随历史增长的 MLA 潜状态与独立 Index Key |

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

索引选取要先对历史位置评分，仓库模型将索引评分与稀疏主计算分列。跨过 Top-$k$ 边界后，稀疏主计算的单 Query 配对数受限，索引评分仍随可见历史变化。GDN 的循环状态与短卷积状态为每序列固定容量，GQA 的 KV 与 MoE 的 MLA 潜状态和索引 Key 随保留的序列增长。DSA 计算只访问选中的位置，当前参考配置仍保存完整历史。命中前缀能降低新算量，保持同一个逻辑工作集时，其驻留状态没有按命中率缩小。以 8,192 token、无前缀命中为例，Dense 和 MoE 分别需要约 794 和 650 TFLOPs 的算子小计，序列状态约为 709 和 456 MiB。将观察范围切至 2Ki 附近，可对照 DSA 的平均选中历史和可见历史如何逐渐分离。

[参考模型分层算例](../01-AgentWorkload/labs/chapter-labs.html#structures)默认列出 Prefill 与完整状态容量，展开后可核对 GDN 固定状态、主 KV 与 Index Key。2048 token 附近的 DSA 主 Attention 和索引分项沿用同一套规格数据。

上述曲线复用仓库的 `estimate_model_flops.py` 与参考模型的状态容量计算。KV、MLA 潜状态、索引 Key 与短卷积状态按 BF16 计，Dense 的 GDN 循环状态按 FP32 计。模型在相同 $L_t,P_t$ 下比较单序列、末位置输出头的算子小计。Dense 默认的 GDN chunkwise 核、部分逐元素算子、MoE 专家通信和实际内核访存不在小计内，不能用算子小计排序实测速度。系统层按模型调用的用途分别统计计算开销，再加入独立的编码器、索引和其他计算。Dense 的前缀复用假设命中的位置已有对应的 GDN 循环状态与短卷积检查点。只有 KV 命中而没有该检查点时，必须从更早的状态恢复或重算相应前缀。

$$
F_{\mathrm{total}}=
\sum_{r\in\mathcal R}\bigl(F_{\mathrm{prefill}}^{(r)}+F_{\mathrm{decode}}^{(r)}\bigr)
+F_{\mathrm{encoder}}+F_{\mathrm{index}}+F_{\mathrm{other}}.
$$

$\mathcal R$ 包括主任务、生成式重排、压缩、记忆提取和 Dreaming 等角色，每笔调用只归入一个角色。独立的 Embedding、交叉编码器重排等前向计算计入编码器项。主模型 DSA 的索引评分若已包含在模型 Prefill 或 Decode 中，外部索引项只计检索系统自己的计算。

FLOPs、缓存字节、I/O 和时延保留各自的单位。命中统计应来自实际引擎的可复用前缀长度。语义相同的历史重写可能改变 token 序列，从而失去 Prefix Cache 命中。工程评测需要同时记录逻辑输入、实际缓存命中、后缀长度与每种辅助模型的输入和输出。

### 记忆维护与成本摊销

整理一次的成本为 $C_d$，直接检索一次成本为 $C_q$，整理后每次节省 $\Delta C_q$，每次任务分摊的增量维护成本为 $c_m$。直接检索到第 $N$ 次耗费 $NC_q$，整理后为 $C_d+N(C_q-\Delta C_q+c_m)$。净节省量为正时，平衡点是

$$
N_{\mathrm{break-even}}
=\left\lceil\frac{C_d}{\Delta C_q-c_m}\right\rceil,
\qquad \Delta C_q>c_m.
$$

教学设定中 $C_q=50\text{K}$、$C_d=2\text{M}$、$\Delta C_q=20\text{K}$，单位均设为等效 token。维护为零时，100 次复用能平衡一次整理。加入每任务 5K 维护后，阈值上移到 134 次。热力图使用同一净收益式 $N(\Delta C_q-c_m)-C_d$。每个格子的颜色和正负号由当前维护成本及整理成本实时计算，默认维护成本为 5K。若任务分布快速变化，导致每次节省少于维护投入，就需要减少整理范围或重新估计跨任务复用率。这是等质量假设下的成本比较，前文 Claude 实验的得分和 token 变化保留原报告口径。

**算例 · 数学推导**　[查看记忆维护成本扫描](labs/agent-lab.html#amortize)。

### 知识和记忆评测

证据集合 $\mathcal G$ 来自对查询所需原文的标注，$\mathcal R_K$ 是排名前 $K$ 的候选。前者决定召回率分母，后者决定精确率分母：

$$
\mathrm{Recall@}K=\frac{|\mathcal R_K\cap\mathcal G|}{|\mathcal G|},
\qquad
\mathrm{EvidencePrecision@}K=\frac{|\mathcal R_K\cap\mathcal G|}{|\mathcal R_K|}.
$$

同时记录多证据完整覆盖和最终字段是否正确。即使全量原文都进入模型输入，旧事实排在新事实前面，也可能选错值。端到端实验需固定原文快照、问题、评价规则与模型，记录原文版本、检索调用及加载的 evidence ID。对跨会话记忆，增加回溯时间、as-of 时间、作用域和临时例外的切片，并统计确实召回了哪个版本。

本节的可执行小实验包含 16 份合成技术片段、6 道核验查询及 6 个偏好召回场景。它运行完整加载、BM25、稠密概念向量、RRF 混合、启发式联合重排与任务驱动补查。稠密向量由固定同义词和领域概念生成，重排用查询匹配、实体及来源特征直接打分，字段按确定性规则抽取。评测测量这些具体实现的工作轨迹。它适合检查计算逻辑、证据选择和时序约束，模型生成质量要用实际模型和代表性文档另测。

例如，完整加载时旧规格先于勘误出现，确定性抽取器可能取错版本。版本化记忆样例则检查过滤是否同时遵循作用域、事实有效时间及系统记录时间。交互表保留逐题轨迹。

真实模型评测要另行固定公开技术文档、实际 Embedding、Reranker 与生成模型，对精确数值、语义检索、多证据整合、更新和时间推理留出独立题目。LongMemEval 的公开题集 [[19]](#ref-19) 含 500 道查询，考查信息提取、跨会话推理、时间推理、知识更新和证据不足时的拒答。Chroma [[5]](#ref-5) 另用其中 306 道更新、时间及跨会话题，将平均约 113K token 的完整历史与平均约 300 token 的人工筛选证据对照。在其报告的模型中，筛选证据的成绩一致更高。这个对照隔离了从嘈杂历史中定位证据的负担，评估检索器本身仍需用它实际返回的候选。

| 检索策略 | 召回率 | 任务通过率 | 平均加载词数 |
| --- | ---: | ---: | ---: |
| 全部证据 | 100% | 83.3% | 114.0 |
| BM25 | 41.7% | 33.3% | 21.5 |
| 概念向量 | 100% | 100% | 22.0 |
| 混合 | 66.7% | 50.0% | 21.3 |
| 混合＋重排 | 100% | 100% | 22.8 |
| 主动检索 | 100% | 100% | 12.8 |

:::::: {.callout-note collapse="true"}
## 实验资源

[评测脚本](labs/agent_experiment.py) · [完整数据](labs/experiment-data.json) · [原始综合工作台](labs/agent-lab.html#evaluation) · [长历史和缓存工作台](labs/agent-lab.html#context)

::::::

## 总结与思考

外部知识决定 Agent 能取得哪些事实。上下文工程决定本次调用处理哪些信息，持久化记忆决定哪些知识和经验能在后续任务复用。保留历史会占用窗口，按需回读增加访问开销，提前整理则要靠后续复用摊销。比较这些策略，需要同时核对证据质量、实际计算量和长期复用次数。

这些机制进入生产之后，需要由运行时统一管理工具、检查点、恢复和可观测性。下一节 3.3 Agent Harness 从这一层继续。

## 参考与引用

1. []{#ref-1}**原始论文** Lewis 等，[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)，NeurIPS 2020，arXiv:2005.11401
2. []{#ref-2}**工程示例** Pasfield 与 Okcular，[Building Reliable Agents with Memory and Compaction](https://developers.openai.com/cookbook/examples/agents_sdk/building_reliable_agents_memory_compaction)，OpenAI Cookbook，2026
3. []{#ref-3}**综述** Robertson 与 Zaragoza，[The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)，2009
4. []{#ref-4}**原始论文** Cormack、Clarke 与 Büttcher，[Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)，SIGIR 2009
5. []{#ref-5}**工程文章** Anthropic，[Introducing Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval)，2024
6. []{#ref-6}**官方文档** Anthropic，[Claude Code Tools Reference](https://code.claude.com/docs/en/tools-reference)
7. []{#ref-7}**官方文档** Microsoft，[GraphRAG Indexing Architecture and Dataflow](https://microsoft.github.io/graphrag/index/architecture/)
8. []{#ref-8}**原始论文** Faysse 等，[ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/html/2407.01449v6)，2024，arXiv:2407.01449v6
9. []{#ref-9}**工程文章** Anthropic，[Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)，2025
10. []{#ref-10}**技术报告** Hong、Troynikov 与 Huber，[Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot)，Chroma，2025
11. []{#ref-11}**原始论文** Packer 等，[MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/html/2310.08560v2)，arXiv:2310.08560v2
12. []{#ref-12}**工程示例** Anthropic，[Context engineering: memory, compaction, and tool clearing](https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools)
13. []{#ref-13}**接口文档** Anthropic，[Context Editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)
14. []{#ref-14}**官方文档** Claude Code，[How Claude remembers your project](https://code.claude.com/docs/en/memory)
15. []{#ref-15}**工程文章** Anthropic，[The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)，2026
16. []{#ref-16}**原始论文** Rasmussen 等，[Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/html/2501.13956)，2025，arXiv:2501.13956
17. []{#ref-17}**原始论文** Ruan 等，[Brain-inspired spatial intelligence for embodied agents](https://www.nature.com/articles/s41467-026-74358-5)，Nature Communications 17, 8061，2026
18. []{#ref-18}**项目规范** LLMSys，[LLMSys 贯穿参考模型技术规格](../../../model-spec.md)，配置版本 1.2
19. []{#ref-19}**原始论文** Di Wu 等，[LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813)，arXiv:2410.10813
