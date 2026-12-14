<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.1 数据流水线 Pipeline (DONE)

一篇讲注意力机制的网页被转载了十次。训练系统究竟应该读几次？如果其中一个转载版本补上了公式里的缩放因子，另一个版本把公式拆成了两栏，单凭 URL、字数或语言流畅度都很难选出应保留的版本。对训练程序来说，这个选择最终体现为一个很具体的差别：在固定数量的梯度更新中，模型反复看到的是广告尾注、残缺公式，还是完整的推导。

从网页到训练张量，中间每一步都在改变学习信号。解析器决定哪些信息能被读到，去重器改变同一内容出现的频率，质量筛选和样本构造决定哪些条件与目标一起进入损失函数。本节沿着一条互联网知识数据流水线追踪这些变化，再用视频镜头、歌曲和机器人轨迹检验同一套方法的适用边界。

<style>
@media (max-width: 760px) {
  #quarto-document-content :is(.math.display, .table) {
    display: block;
    max-width: 100%;
    overflow-x: auto;
  }
}
</style>

## 数据怎样流进训练系统

在[第 1.1 节](../../../00-Overview/01-ScalingLaws/section.qmd)的训练预算分析中，数据规模按训练实际消耗的 Token 计量。现在把起点往前移：存储系统收到的是网页字节或媒体文件，从中能提取多少独特内容，以及再次抽样时各类内容出现多少次，是两个需要分别记账的问题。

### 从一条网页记录到一段训练序列

设输入记录含有 URL、抓取时间和以下 HTML。保留源记录使解析器可以重跑，也使清洗人员能追查消失的数学符号。

```{.html .chapter-code}
<nav>首页 | 新闻 | 广告</nav>
<article><h1>Transformer 注意力机制</h1>
<p>Query 与 Key 的相关性决定每个 Value 的聚合权重。</p>
<pre>softmax(Q @ K.T / sqrt(d)) @ V</pre></article>
<footer>相关推荐 | 联系我们</footer>
```

解析器把标题、段落和代码恢复为有序块，清洗器消除无效编码，去重器为同源转载建立代表文档。策展阶段再附加语言、领域、难度、质量分与置信度。此时还可以重新选择分词器，也可以把同一个技术段落用于代码解释任务。等到下游决定训练目标，才写入 Token ID、文档边界、目标掩码和分片索引。如 @fig-pipeline 所示，紫色回路允许根据训练结果调整算子，上方的原始数据仍可复用。

![原始数据、处理算子、样本构造与训练反馈](images/pipeline.png){#fig-pipeline}

算子的输入输出约定影响执行方式。读取器可按对象分配工作，正文提取通常一条输入对应一条输出，镜头切分可能一进多出，过滤器则允许零输出。@fig-operators 中，Annotate 添加歌词或标签时保留原内容，Generate 增加新内容，Verify 为入库决定提供证据。若把标签更新和样本生成都当成普通覆盖写入，重试时很难辨认新样本的父记录。

![五类算子及其输入输出变化](images/operators.png){#fig-operators}

对图像与视频，第一步要解码，对歌曲要保留音轨时基，对机器人日志要关联相机和控制器的时钟。@fig-media-path 的三条入口在结构恢复之后共享评分、验证、版本管理等能力，底部再按模型分流。Dense 与 MoE 可以使用同一份文本快照，却可能使用不同词表和上下文预算；VLM 需要把描述与视觉内容绑定，世界模型还要能定位动作发生前后的状态。

![从三类原始记录到模型专用数据集](images/media-path.png){#fig-media-path}

### 数据规模、训练效率与模型口径

Nemotron-CC [[1]](#ref-1) 将英文 Common Crawl 语料处理为 6.3T Token，其中 4.4T 来自全局去重后的原始内容，1.9T 来自生成内容，分别约占 69.8% 和 30.2%。这个数据账本解释了为什么最终规模不能只用一次过滤比例推算：生成式改写消耗额外推理计算，能把原本难以利用的内容送回训练池。一个源文档贡献多个版本时，其抽样权重也随之改变。

沿 @fig-fineweb-mmlu 的水平虚线读，可以比较不同语料让模型达到同一准确率需要多少训练 Token。FineWeb 论文 [[2]](#ref-2) 的图 11 给出 1.71B 模型的 MMLU 学习曲线，FineWeb-Edu 在约 38B 训练 Token 时达到 33.6%，Matrix 达到相近准确率约用 300B Token。这是同一评测上的一个工作点。换成另一能力指标，达到目标分数的步数和配方排序都可能变化。

![三种语料的 MMLU 学习曲线。Penedo 等 [[2]](#ref-2)，原论文图 11](images/fineweb-mmlu.png){#fig-fineweb-mmlu width=80%}

曲线横轴是模型已经读过的 Token 数。要安排数据准备任务，还需反推生产这些 Token 需要处理多少原始字节。先看只做减法的情形。设 $S_0$ 为未压缩文本容量（十进制 TB），$r_i$ 是第 $i$ 阶段相对于上一步的**字节保留率**，$a$ 是最终文本每 Token 的平均字节数。逐级守恒给出

$$
S_i=S_{i-1}r_i,\qquad D_{\rm corpus}=10^{12}S_0\prod_i r_i/a.
$$

从 100 TB 开始，正文提取、清洗、去重、质量筛选分别保留 60%、85%、75%、50%，各阶段剩余 60、51、38.25、19.125 TB。取 $a=4$ 得到 4.78125T Token。若筛选保留率减半，结果也减半；如果筛掉的主要是程序代码，保留样本的分词密度也会变，$a$ 需要在输出端重新测量。

在 @fig-corpus-budget 中调节四级字节保留率，可以沿各阶段读数找到容量减少最多的一步。三条曲线分别采用 3、4、5 字节/Token，显示相同的最终字节数如何对应不同训练序列长度。

::: {#fig-corpus-budget}

<iframe src="images/pipeline-lab.html#corpus" title="语料保留率与 Token 规模" width="100%" height="580" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

保留率、分词密度与语料 Token 规模（[独立运行](images/pipeline-lab.html#corpus)）

:::

用标称 50B 和 500B Backbone 作分母，得到 95.6 和 9.6 个语料 Token/参数。按[全书模型规格](../../../model-spec.md)的精确 Backbone 参数 50.417B、501.385B 计算，则约为 94.8、9.5。两套参考模型均另有 80B N-gram 表；MoE 每 Token 只经过部分专家，其激活 Backbone 口径约为 39.34B。换分母只能回答另一种计数问题，无法据此得出计算最优训练量。实际训练还有重复采样、序列拼接和尾部丢弃，两种词表也须分别分词实测。

## 数据解析、清洗与去重

恢复文档结构决定了随后比较的对象。如果每条网页都带有相同的导航菜单，去重器会在菜单上看到大量相同片段；如果 PDF 两栏串读，则两份内容一致的文档反而可能匹配不上。工程上先抽取有效载荷，再讨论相似性的尺度。

### 从页面和视频恢复结构

对示例网页，DOM 提取可以比较候选子树的正文长度、链接密度和段落连续性，再保留标题、列表及代码块边界。FineWeb 的正文抽取消融 [[2]](#ref-2) 比较了从 WARC 中重新抽取 HTML 与读取已有 WET 文本的效果。对于双栏 PDF，应先建立文本框、公式区、图题及阅读顺序；扫描页可以路由给 OCR 或 VLM。文本块最好带页号、坐标和置信度。一个可执行的检查是将公式区回投到页面，核对分母的根号是否覆盖完整变量，而非仅比较字符数。

视频里的结构是镜头边界。可将连续帧下采样后计算颜色直方图差异，把超过阈值的位置作为切点，再用邻近帧和最短持续时间排除闪光造成的误切。@fig-video-window 中八个采样时刻按两个切点分为三个片段；若在第三秒附近跨镜头截取固定窗口，模型会收到突然跳变的位置监督。分割时保存原视频 ID 及起止时间，使训练端可以从同一时间轴取回更高帧率的数据。

![八个采样时刻的镜头切分与训练窗口](images/video-window.png){#fig-video-window}

### 从精确哈希到 MinHash 签名

两份完全相同的“Transformer 使用 Attention 建模序列关系”可通过规范化字节的摘要找到。将“使用”换成“通过”会改变摘要，却保留了多数短语。“Attention 复杂度与序列长度相关”在嵌入空间里也可能靠近前两句，但它提供了新的知识点。因而精确匹配、表面近似、语义相关应保存不同证据。代表文档的选择还要看公式是否完整，以及来源和许可是否可用。

设规范化后取连续 $n$ 个词或字符作为 shingle，每篇文档形成一个集合。令 $A=\{a,b,c,d,e\}$、$B=\{a,b,c,d,f\}$，则 $J=|A\cap B|/|A\cup B|=4/6$。对并集做一次均匀随机排列，分别记录 $A$、$B$ 中排在最前面的元素。当并集中第一个元素属于交集时，两份记录相同。例如顺序 $f,c,a,e,d,b$ 对应 $c$ 与 $f$；换成 $b,e,a,f,c,d$ 则两者都取 $b$。因此一行 MinHash 碰撞的概率恰为 $J$。用 $k$ 个独立排列得到长度 $k$ 的签名，同行相等的比例是 $J$ 的无偏估计，方差为 $J(1-J)/k$。实现通常以带种子的哈希族近似随机排列，空文档和不足一个 shingle 的记录需要单独处理。

签名仍有两两比较的开销。把 $k=br$ 行切成 $b$ 带，每带 $r$ 行，将带编号和该带的行元组共同作为桶键。一个带内全相等的概率为 $s^r$，$b$ 个带全部落空的概率为 $(1-s^r)^b$。由补事件可求候选概率及其中位工作点：

$$
P_{\rm cand}(s)=1-(1-s^r)^b,\qquad
s_{50}=\left(1-2^{-1/b}\right)^{1/r}.
$$

@fig-lsh 中保持 $k=128$，从 8 带改为 64 带，每带从 16 行缩到 2 行，更多中等相似的文档进入复核。16 带 × 8 行时，$s=0.8$ 的候选概率为 94.70%，$s_{50}\approx0.674$。这两个数都描述候选生成，删除决策还取决于复核阈值与聚类策略。

::: {#fig-lsh}

<iframe src="images/pipeline-lab.html#lsh" title="MinHash 分带实验" width="100%" height="500" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

固定签名预算下的四条 LSH 候选概率曲线（[独立运行](images/pipeline-lab.html#lsh)）

:::

在上述六元素并集上独立生成 4,000 对随机签名，单行碰撞频率为 0.6662，16 × 8 分带的候选频率为 0.4635。代入 $s=2/3$ 得理论概率 0.4710，抽样标准误约 0.0079。可在 @fig-lsh 改变带数，观察同一确认阈值需要复核多少额外候选。

### 十亿文档的签名、Shuffle 与删除清单

把序列映射到机器上要跨过两次边界。第一次，将本地文档 ID 和签名转成按带排序的记录，使跨分片的匹配项能够会合；第二次，将重复簇的决定送回持有原文档的分片。@fig-shuffle 的上排 Worker 可以各读一个 Shard，中间的 Shuffle 表示逻辑上的按键重分组，可通过分桶文件排序和归并实现。DataTrove 的 MinHash 实现 [[3]](#ref-3) 将签名生成、桶内匹配、聚类和按清单过滤拆成独立阶段，默认配置为 5-gram、14 带 × 8 行。本文的 16 × 8 是用于比较的设定。

![局部签名、跨分片分桶和代表文档选择](images/shuffle.png){#fig-shuffle}

令文档数 $N=10^9$，每个签名含 128 个 64-bit 值，逻辑签名体积为 $N\times128\times8=1.024$ TB。若另用一个 64-bit 带键和一个 64-bit 文档 ID 表示每条分桶记录，带号隐含在分区中，则记录总量为 $N\times16\times16=256$ GB。这是教学编码的有效载荷，把整段签名写入文件的实现会有不同字节数。如果其中比例 $q$ 要跨机、给定窗口 $t$ 秒，所需集群有效带宽为 $256q/t$ GB/s。取 $q=0.75,t=120$，工作点为 1.6 GB/s；若共享有效带宽仅 1 GB/s，单次搬运至少要 192 秒，扩大签名计算并行度对此阶段无益。序列化、排序临时文件、多轮网络传输与重试需要另计。

热桶比签名数组更容易造成尾部延迟。若枚举桶中 $n$ 篇文档的所有无序对，候选数为 $n(n-1)/2$；一万个模板页会贡献近五千万对。可先剥离模板，对大桶单独处理，或直接记录连通关系。后者利用传递闭包，会把 A 近似 B、B 近似 C 的链连成一簇，即使 A 和 C 并不相近。需要高精度时应回看原始 shingle，并在保留代表前检查簇内差异。图像感知哈希、视频关键帧和音频指纹也适合先召回再确认；同一商品的不同视角、同一旋律的不同演奏，都可能是值得学习的变化。

## AI 数据评价与精炼

四条独特的记录仍可能有截然不同的用途。一节数学教材推导完整，一段芯片故障日志只有地址和状态码，一篇流畅的转载写错了公式，另一篇转载的公式正确却夹带广告。按语言流畅度选数据会同时犯两种错误：惩罚有价值的日志，奖励读起来顺畅的错误。

### 质量指标对应哪种错误

正确性看结论和推理能否得到验证，多样性看同一预算覆盖多少不同任务与来源，难度取决于学习者已经掌握什么，信息密度则关心多少 Token 真正承载任务内容。后三者都与参照系有关。少见术语会增加语言模型的预测难度，但同一条日志在故障诊断集里可能十分常见。对图像、歌曲和动作轨迹，还要检查条件对齐、时间一致性及物理可行性。

规则适合检测坏编码、异常长度和解码失败。KenLM 等统计语言模型可以按词序给出条件概率，设有效预测位置数为 $T$、对数取自然底，则

$$
\mathrm{PPL}(x)=\exp\!\left[-\frac1T\sum_{t=1}^T\log p(x_t\mid x_{<t})\right].
$$

一段在评分模型下难以预测的代码可以有很高的 PPL，同时通过所有单元测试。不同分词粒度、领域或语言的 PPL 也不宜共用一个硬阈值。@fig-quality-tools 中，规则之后的 LID、OCR、ASR 等模型为语言和媒体提供专门证据，基础模型再检查复杂语义；紫色的 Agent 层决定何时调用前面这些工具。编译器、数值测试或仿真器可以接在任何需要外部验证的位置。

![清洗工具从确定性检查到动态编排](images/quality-tools.png){#fig-quality-tools}

### 强模型标注与轻量模型筛选 {#用强模型标少量样本用轻量模型扫完整语料}

FineWeb-Edu [[4]](#ref-4) 把“是否具有教育价值”落实为教师标注和回归问题。作者用 Llama 3 70B Instruct 生成评分，在冻结的文本编码器上训练线性回归头，约 41 万个标注用于训练、5 万个用于验证。模型输出取整到 0–5，以 3 为保留阈值时，对教师标签的二分类 F1 为 82%。这里的验证集衡量学生复现教师判断的能力；教师本身偏爱哪些主题，还要另外抽检。

@fig-judge 中，上方样本和评价标准一起生成监督信号，左下的万亿 Token 原始语料只流经训练好的便宜分类器。FineWeb-Edu 报告对 15T Token 语料评分耗费约 6,000 H100 GPU·h。将语料规模除以 GPU 时间得 $15\times10^{12}/(6000\times3600)\approx6.94\times10^5$ 个语料 Token/(GPU·s)。这个数用于估算同类作业规模，分类器输入截断、分词器与批大小都会影响实际设备处理的序列长度。阈值从 3 放宽到 2 时，公开语料由约 1.3T 增至 5.4T Token，资源规划和覆盖面也随之变化。

![教师标注、学生分类器与全量打分的数据流](images/judge.png){#fig-judge}

有些任务很难用一个固定分数作最终决定。@fig-cascade 将一亿条待处理记录全量交给规则与轻量模型，高置信可用样本直接通过，确定异常的样本隔离，中间的不确定区进入 LLM 或 VLM 复核。每一条路径都应保留理由，并从“直接通过”和“隔离”两端再分层抽样，否则只能看到复核队列内的错误。

![按置信度分配复核资源](images/cascade.png){#fig-cascade}

设轻量模型和大模型的单条成本分别为 $c_s,c_l$，进入复核的比例为 $p$。忽略共同的读取成本，级联总成本为 $N(c_s+p c_l)$。除以全量大模型的 $Nc_l$ 得 $c_s/c_l+p$，故平衡点是 $p=1-c_s/c_l$。取 $c_l/c_s=100,p=0.25$，全量轻量打分占基线的 1%，复核占 25%，合计 26%。在误留率、误删率和域覆盖均达标的条件下，这才构成可实现的成本节约。@fig-cost-routing 中三条斜线的截距就是轻量打分的固定开销。

::: {#fig-cost-routing}

<iframe src="images/pipeline-lab.html#cost" title="大小模型级联成本" width="100%" height="505" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

复核比例与大小模型级联成本（[独立运行](images/pipeline-lab.html#cost)）

:::

### 从删除广告页到保全可验证的知识

回到注意力网页。若广告占半页，但代码块完整，可以先提取技术段落，再要求重写器只解释其中的计算。验证时分别检查 $QK^\top$ 的转置、缩放分母 $\sqrt{d_k}$、Softmax 的归一化轴与最后的 $V$。可为原公式和重写后的实现提供相同的小张量，比对输出。对于原文已经缺少缩放项的情况，补全属于带有新依据的纠错，应保存依据和父样本；单靠语言模型重复讲一遍不足以证明公式正确。

Nemotron-CC [[1]](#ref-1) 结合多个质量分类器和合成改写，在较长训练预算下同时利用原始与合成 Token。@fig-curation 的四层分别改变可接受的输入、评价依据、输出内容和配方选择方法。把 Filter、Annotate、Repair、Generate、Verify 串起来，修复后的样本仍可以失败并进入隔离区。同样的逻辑可用于图像重新描述、视频事件标注与歌词补全，只是验证要回到像素、帧或音轨；同一个模型对自己生成的文字表示赞同，无法替代源证据。

![从规则过滤到训练效用驱动的精炼](images/curation.png){#fig-curation}

精炼后的配方究竟改变了什么？Su 等 [[1]](#ref-1) 固定 8B 模型和 1T 训练 Token，将语料配方作为比较变量。@fig-nemotron-mmlu 中，完整 Nemotron-CC 的 MMLU 为 53.0，与 DCLM 的 53.4 接近，而高质量子集达到 59.0。图中“4x more data”标注的是可用语料规模的差别；各柱的训练预算相同。这项实验比较整套配方，无法把 5.6 个百分点单独归因于某个重写算子。

![相同训练预算下的语料配方比较。Su 等 [[1]](#ref-1)，原论文图 1](images/nemotron-mmlu.png){#fig-nemotron-mmlu width=54%}

## 面向学习目标的数据构造

保留一份高质量文件，还没有定义训练样本。自回归文本需要上下文和下一 Token，图像生成需要条件与目标，编辑需要源图、指令和目标图，世界模型则要求动作与未来状态配对。不同任务最容易出错的地方，正是文件之间的这些关系。

### 条件图像与局部编辑

“一个红色杯子”能辨认主题，却无法告诉模型杯子与桌面的相对位置。更细的描述可以写入可见的材质、构图和光照；画面外的光源位置若没有证据，只能保留为不确定属性。@fig-image-condition 的三个入口分别强调自然图像的物体关系、设计图像的版式、文字图像的字形。解码和分辨率检查之后，把 OCR 文本框、检测框与重写描述放回同一图像坐标系，再按生成条件和难度分层抽检。

![自然、设计及文字图像的条件构造](images/image-condition.png){#fig-image-condition}

给定图像编码 $f_I(I)$ 和文本编码 $f_T(c)$，跨模态对齐可以先用余弦相似度筛查：

$$
q_{\rm align}=\frac{f_I(I)^\top f_T(c)}{\lVert f_I(I)\rVert_2\,\lVert f_T(c)\rVert_2}.
$$

高分能支持图文主题相近，未必能区分“两只杯子”和“三只杯子”，也难保证海报中文字逐字正确。生成条件需要细粒度验证，而编辑样本还多一项保持约束。@fig-car-edit 中两辆车轮廓、车轮和路面相同，指令仅要求车身由红变蓝。若目标图连车轮位置也变了，即使目标中确实有一辆蓝车，监督仍会教给模型多余的变化。

![车身改色的源图、指令与目标图](images/car-edit.png){#fig-car-edit}

在 ImgEdit 的真实样本 [[5]](#ref-5) 中，同一条“改色”指令比示意图更难检查。@fig-imgedit-examples 第四行右侧要求把汽车改成红色，读者可以沿车身边缘比较两图，同时检查轮毂、地板格纹和背景。第三行右侧的蛋糕样本则要求移除覆盆子，除了检查物体消失，还要看被遮挡区域的填充能否接上周围纹理。这两种任务需要不同的局部验证证据。

![ImgEdit 的单轮编辑样本，含指令、源图与目标图。ImgEdit 作者 [[5]](#ref-5)，原论文图 8](images/imgedit-paper-examples.png){#fig-imgedit-examples}

ImgEdit [[5]](#ref-5) 的构造流程先生成框与分割掩码，再生成编辑指令，通过任务相关的编辑器得到目标图，最后检查编辑质量。@fig-editing 中的返回路径表示可修订任务或重做样本。设掩码 $M=1$ 表示允许修改的像素，已配准图对在其余区域的平均绝对误差可写为 $\sum (1-M)|I'-I|/\sum(1-M)$（单通道，要求非编辑区域非空）。这个量衡量背景漂移；区域内是否完成“改蓝”仍要另验。几何变换或重光照任务会改变允许修改的范围，需要随指令重定义掩码。

![区域定位、编辑指令、生成器和验证器](images/editing.png){#fig-editing}

@fig-imgedit-paper 把数据工程与训练接口画在同一张图中。左侧从编辑类型、标签和边界框构造提示，经分割、图像填充和 GPT 筛选得到样本；右侧在“给猫加围巾”的例子中，将源图视觉条件和指令送入 ImgEdit-E1。图中的 GPT-Based Filter 属于数据制作成本，DiT 属于后续训练模型，两者应在资源账本里分列。

![ImgEdit 的样本构造流水线与 ImgEdit-E1 架构。ImgEdit 作者 [[5]](#ref-5)，原论文图 2](images/imgedit-paper-pipeline.png){#fig-imgedit-paper}

### 视频与音乐的时序事件筛选 {#视频与音乐共用时间轴各自保留什么事件}

@fig-motion-caption 把“一个人走向桌子”拆为四个采样时刻。训练条件可以明确人物先靠近、后减速、最后伸手；机位和背景保持稳定也具有监督价值。若镜头一直向前推，在图像坐标系中静止物体同样会出现大面积运动，因此运动幅度与主体动作要分开标注。

![四帧动作与两种描述粒度](images/motion-caption.png){#fig-motion-caption}

对相邻帧间的光流 $\mathbf F_t(u,v)$，平均幅度 $m_t=(HW)^{-1}\sum_{u,v}\|\mathbf F_t(u,v)\|_2$ 以像素/帧间隔计。改变采样率或分辨率会改变这个数。可先估计全局相机变换，再看局部残差、轨迹连续性和身份一致性。NeMo Curator [[6]](#ref-6) 将切片、过滤、嵌入和描述组织为视频处理阶段。@fig-video-clips 中的边界先分开不同场景，两个片段随后分别做质量与时序检查，最后按时空尺寸分桶，以减少批内填充。

![从长视频切出可描述的连续片段](images/video-clips.png){#fig-video-clips}

选定模型后还可以缓存 VAE 潜变量。设片段有 $F$ 帧、尺寸 $H\times W$，原始 RGB 为 UINT8，潜变量有 $C$ 个 BF16 通道，时间和单轴空间压缩倍率为 $r_t,r_s$。对规则网格按轴向上取整，有

$$
B_{\rm RGB}=3FHW,\quad
G=\left\lceil F/r_t\right\rceil\left\lceil H/r_s\right\rceil\left\lceil W/r_s\right\rceil,\quad
B_{\rm latent}=2CG.
$$

@fig-video-simulation 取 5 秒、24 FPS、720 × 1280、$r_t=4,r_s=8,C=16$，120 帧变为 $30\times90\times160$ 的网格，432,000 个时空位置占 13.824 MB。解码 RGB 占 331.776 MB，两者之比为 24。若把潜通道增至 32，位置数相同，体积翻倍；换用八倍时间压缩则时间维降到 15。因果 VAE 的首帧处理可能给出不同形状，训练端须使用编码器实际输出。磁盘 MP4 的字节数、潜变量位置数以及 patchify 后的 Transformer 序列长度分别记账。

::: {#fig-video-simulation}

<iframe src="images/pipeline-lab.html#video" title="VAE 结构与时空网格" width="100%" height="570" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

视频形状、潜变量体积及三种时间压缩曲线（[独立运行](images/pipeline-lab.html#video)）

:::

若同一片段被读取 $E$ 次，每次在线编码成本为 $c_e$，每次读取缓存成本为 $c_r$，首次写缓存成本为 $c_w$，则在其余成本相同且 $c_e>c_r$ 时，预计算的条件为 $E>(c_e+c_w)/(c_e-c_r)$。VAE 权重或裁剪位置发生变化时，缓存键也必须变化。可以在 @fig-video-simulation 中把时间倍率从 4 改为 8，再把潜通道从 16 改为 32。此时潜变量总字节数回到起点，时间网格却只剩一半，缓存仍不能共用。

歌曲的事件不服从固定帧数。@fig-song-timeline 把前奏、主歌、副歌和尾段放在波形下方，歌词只覆盖有人声的区间，节拍则可穿过段落边界。一个音乐生成窗口若从副歌中间开始，应保存相对整曲的偏移、窗口内可听到的歌词和节奏标签。直接把整首歌词复制到每个窗口，会制造内容正确但时间错误的监督。

![歌曲波形、段落、歌词与节拍共用时间轴](images/song-timeline.png){#fig-song-timeline}

@fig-song-parsing 左侧可分别检查分离音轨、ASR 和曲式边界，缺点是前端分离误差会传到歌词识别。右侧的端到端解析可以联合利用伴奏和人声。SongPrep [[7]](#ref-7) 提供整曲结构与带时间戳歌词的推理模型，无需额外的音源分离。验证时既要抽查歌词内容，也要对照音轨检查字句起点和段落边界；只报文本错误率会漏掉整段字幕平移的问题。

![分阶段解析与端到端整曲解析](images/song-parsing.png){#fig-song-parsing}

### 动作条件如何进入世界模型

对机器人抓取，训练记录可以写作 $(o_t,s_t,a_{[t,t+\delta)},o_{t+\delta})$，依次为当前观测、状态、区间内的动作和未来观测。@fig-world-data 将真实世界、仿真与生成数据接入 Camera、State、Action、Depth 四类通道。每个 Episode 需要记录采集时钟、坐标系和动作单位，才能判断末端位置变化是否符合下发动作。LeRobotDataset v3 [[8]](#ref-8) 以表格、视频和元数据组织多 Episode，索引将一条轨迹定位回共享的存储文件。

![世界模型的数据来源、采样通道与 Episode 构造](images/world-data.png){#fig-world-data}

@fig-robot-clock 中，相机只在少数时刻拍到接近、闭合、提起，状态和动作通道更密。设相机 30 FPS、状态 100 Hz、控制 50 Hz，以状态时间为基准建立时间映射；对连续位姿可在允许的间隔内插值，对离散开合指令则取最近一次已经生效的值。构造在线策略输入时只能使用当前可见的观测；构造未来观测标签时才向前取帧。跨 Episode 的最近邻即使时间戳接近也不能配对。

![抓取过程中三种采样频率的对齐](images/robot-clock.png){#fig-robot-clock}

匀速近似下空间误差为 $|\Delta x|=|v\Delta t|$。机械臂以 0.5 m/s 运动，60 ms 的错位就是 30 mm。如果允许误差为 5 mm，时间预算仅 10 ms，已经小于 30 FPS 相机的一个帧周期。@fig-clock-offset 中曲线的斜率由速度决定；加速、滚动快门与夹爪开合的离散跳变还需独立验证。时钟的固定偏移可以通过同步事件校正，持续漂移则要估计随时间变化的映射。

::: {#fig-clock-offset}

<iframe src="images/pipeline-lab.html#clock" title="时间偏差与动作标签误差" width="100%" height="500" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

采集时间偏差与动作标签的空间误差（[独立运行](images/pipeline-lab.html#clock)）

:::

把这些例子放在一起，可以按监督关系决定交付契约。同一个视频容器既能承载普通生成样本，也能承载动作条件预测，两者在必填字段和验证方法上有显著差别。

| 学习关系 | 交付的最小关系 | 首要校验 |
|---|---|---|
| LLM 自回归 | 上下文、下一 Token、损失掩码 | 文档边界、分词器版本、目标移位 |
| 条件生成 | 描述与目标图像 | 对象、位置、数量、文字是否可见 |
| 局部编辑 | 源图、指令、目标图 | 区域内变化与区域外保持 |
| 视频或音乐生成 | 时间窗口与对应事件 | 镜头、歌词、节拍与时间戳 |
| 动作条件预测 | 当前观测、动作区间、未来观测 | 时钟、坐标系和 Episode 边界 |
| Agent 行为学习 | 观测、工具调用、返回值、任务结果 | 调用是否执行、结果能否独立验证 |

## Agentic 数据流水线

前面的大小模型路由已能按样本走不同分支，但路由规则仍由人预先制定。当目标变成“保留自然运动和准确描述，同时控制标注预算”时，系统还要决定先切镜头还是先抽帧、怎样保住低运动场景，以及用什么证据修改阈值。这些决定发生在配方层。

### 控制面如何产生可执行的配方

@fig-agent-planes 的上半部给出固定顺序，下半部将 Profile、Plan、Select、Evaluate 与批量执行算子分开。Dataset 粒度的分析先识别覆盖缺口，Pipeline 粒度的计划再选择算子与参数，Sample 粒度的复杂修复仅用于确有需要的记录。这样组织，一次 Agent 决策可以改变下一批数万条样本的处理方式，执行成本仍可按阶段估算。

![固定流水线与 Agent 的控制面和执行面](images/agent-planes.png){#fig-agent-planes}

控制面需要一个算子注册表。以镜头切分为例，注册项声明输入为视频与时间基，输出为含父 ID 和半开时间区间的片段表，另有资源需求、版本和失败类型。规划器通过工具调用生成有向无环图，执行器先校验字段依赖，再在固定样本上试跑。若下游需要帧级动作标签，其中途却只保留了整段描述，即使算子都返回成功，计划也不满足交付契约。

DataFlow [[9]](#ref-9) 提供面向目标的数据分析、自定义算子与流水线编排；Cosmos Data Factory [[10]](#ref-10) 的蓝图把检索、标注、扩增、生成和评估组织为物理 AI 数据工作流。前者适合观察如何把任务意图转成可执行步骤，后者能看到生成视频后还需检查对象保真和物理合理性。两类系统中，运行结果都应能追溯到具体工具、输入和配置。

### 百万视频的配方试跑

假设有 100 万条原始视频。先固定一万条作为配方开发样本，并按源视频划分开发集与独立验收集，避免同源镜头跨集。教学样本中，一半视频有两个镜头，另一半各有一个，切分得到 15,000 个片段。去掉 1,500 个重复片段后，其中 10,500 个运动明显，3,000 个低运动。一个看似便宜的选择是直接过滤所有低运动片段，但这会把“主体保持静止、相机缓慢推进”之类的训练条件一并删掉。

设低运动层保留比例为 $p$，昂贵描述器接收 $10500+3000p$ 个片段。规定留存集中低运动样本至少占 5%，每万条输入视频的描述预算上限为 1.6 GPU·h，每片段描述成本假设为 0.5 GPU·s。前一约束给出 $3000p/(10500+3000p)\ge0.05$，后一约束给出 $10500+3000p\le11520$，可行区间约为 $0.1842\le p\le0.34$。取 25% 时送审 11,250 个片段，低运动占 6.67%，描述耗时折合 1.5625 GPU·h。这里 GPU 时间可相加，作业墙钟时间还要看并行度和利用率。

在 @fig-agent-pilot 中依次执行六步试跑，到验收步骤后将低运动保留率从 25% 改为 100%，可直接观察覆盖要求和成本上限能否同时满足。

::: {#fig-agent-pilot}

<iframe src="images/agent-pilot.html" title="六步视频配方试跑" width="100%" height="315" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

低运动片段的配方试跑（[独立运行](images/agent-pilot.html)）

:::

默认配方满足两个教学约束，却还不能说明生成模型学会了稳定的动作。需要把选定的配方、预算和验收协议共同冻结，再用独立来源评估。@fig-agent-loop 中，Controlled Experiment 将同一协议交给每一轮，Analyzer 把失败类型写回 Plan / Run Memory，虚线只回传开发反馈。Data-Juicer ADE [[11]](#ref-11) 在固定训练和评价协议下研究数据策略的迭代，报告中也观察到循环内分数上升有时不能转化为独立评测收益。

![Agent 配方迭代、实验记忆与独立验收](images/agent-loop.png){#fig-agent-loop}

ADE 的官方系统图 [[11]](#ref-11) 给出了这条边界的实际实现。@fig-ade-original 上排 Experimental Engine 运行训练、检查点选择及循环内评估，把证据打包交给下排 Analyzer。右侧 Frozen Selected Trial 才连到 Held-out Benchmark：独立评测针对已经选定的方案。若把这一分数也写回 Builder 反复选择下一版配方，就改变了实验协议。

![实验引擎、研究记忆与独立评测的接口。Data-Juicer ADE [[11]](#ref-11)，项目原图](images/ade-project-workflow.png){#fig-ade-original}

## 数据交付与训练反馈

从试跑扩大到全量，先要回答执行器能否持续供应样本，再回答训练端拿到的是哪次运行的结果。只有把算子吞吐、数据版本和训练协议接在一起，才能解释一次模型能力变化该归因于什么。

### 用同一输入口径寻找吞吐瓶颈

视频读入、解码、质量分析、VLM 标注和结果写入分别使用存储、CPU 或 GPU。设第 $i$ 阶段有 $m_i$ 个 Worker，每个可处理 $\mu_i$ 个**该阶段输入**每秒。每个原始输入平均带来 $a_i$ 个该阶段输入，则原始输入速率 $R$ 必须在每一阶段满足 $R a_i\le m_i\mu_i$。若算子资源独立、输入分布稳定、批次充足，理想稳态容量为

$$
R_{\max}=\min_i\frac{m_i\mu_i}{a_i},\qquad a_1=1,\quad
a_{i+1}=a_i\,\mathbb{E}[\text{每条阶段输入产生的输出数}].
$$

设进入系统的单位已经是 Clip，五阶段容量依次为 120、80、65、$20m$、100 clips/s。无过滤且 $m=1$ 时吞吐为 20 clips/s，一百万个输入约需 13.89 h。标注 Worker 加到 4 个，瓶颈移到 65 clips/s 的质量分析，时间约为 4.27 h。若质量分析只放行一半，则 $m=2$ 已可让标注阶段支持 80 个**原始** clips/s，最终仍只能读入 65 个、写出 32.5 个每秒。@fig-worker-capacity 的读数按同一原始输入口径显示各阶段容量，成品速率单列。

::: {#fig-worker-capacity}

<iframe src="images/pipeline-lab.html#workers" title="资源分配与不同保留率下的瓶颈" width="100%" height="535" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

不同质量保留率下的阶段容量与瓶颈（[独立运行](images/pipeline-lab.html#workers)）

:::

在这个工作点，盲目多开标注 Worker 只会增加等待。应分别采集队列长度、花在取数与推理上的时间、批内有效帧数和对象存储字节数。短片段用异步预取组成批次，长片段按分辨率与长度分桶；跨阶段传递对象引用可避免重复序列化，但引用的帧缓存仍占内存。限制在途字节、对满队列施加背压，并以分片为单位记录成功状态，才能在慢节点或暂时写入失败后继续处理。NeMo Curator 的视频处理文档 [[6]](#ref-6) 可对照阶段选择与输出写入，本文吞吐数值均为容量模型的教学输入。

@fig-nemo-original 给出了 NeMo Curator [[6]](#ref-6) 对上述资源问题的分层。沿图从上往下读，VideoTask 定义流动的数据单位，Stages 接收和产生 Task，Pipelines 描述阶段的组合，Executors 负责执行。调整标注并发数属于调度和资源配置；把切镜头移到过滤之前则改变了流过每个阶段的任务数，也就改变了吞吐公式里的 $a_i$。

![NeMo Curator 的 Tasks、Stages、Pipelines 与 Executors。NVIDIA [[6]](#ref-6)，Ray Summit 2025 架构图](images/nemo-curator-architecture.png){#fig-nemo-original}

### 冻结训练端可读取的快照

同一批数据会经历四种不同的存储契约。原始层保存 WARC、JPEG、MP4 或 WAV 及其来源；中间层可以用 Parquet 保存解析块和时间戳，以单独文件保存嵌入；策展层用分片及清单描述通过验证的记录；训练层按框架写出 Token 数组与索引，或打包视觉样本与条件。图像编辑需要从同一条记录取齐源图、指令、目标图，不能仅靠两个目录中文件的排列顺序建立对应。

@fig-lineage 中的 Raw v1、Clean v2、Curated v3 都连接到 Manifest。假如技术段落被重写两次，内容摘要用来校验字节，父 ID 用来追踪派生关系，配方摘要区分不同版本的算子、Prompt、模型权重、阈值和随机种子。下面是单条清单记录的字段示意；发布时摘要字段应写入真实计算值，半开区间便于对齐长度和索引。

![三个数据版本与样本级来源清单](images/lineage.png){#fig-lineage}

```{.json .chapter-code}
{
  "sample_id": "attention-017-rewrite-1",
  "parent_ids": ["crawl-017"],
  "source_locator": "crawl.warc#record-017",
  "recipe_version": "web-clean-v3",
  "split": "train",
  "shard": "tokens-0002.bin",
  "token_interval": [2048, 2176],
  "tokenizer_version": "dense-v1",
  "quality": {"formula_checked": true, "domain": "systems"}
}
```

工程交付可先写临时分片，验证长度、摘要和索引范围，再原子发布引用这些分片的 Manifest。重试以输入摘要、算子版本和参数作为幂等键。训练端固定快照和分词器，检查 Token ID 小于词表大小，检查文档末尾的目标掩码，并按约定决定是否允许跨文档注意力。PII 检查与许可条件应从采集阶段随样本传递；与评测集的精确或近似匹配要覆盖原文及衍生版本，隔离清单也要按父样本传播。这样才能在撤回源记录或发现评测污染时定位受影响的训练版本。

### 用受控训练测量 Data Utility

@fig-ablation 从同一数据池分出规则过滤、模型过滤和生成式精炼三路。用相同初始化、分词器、优化器、训练 Token 数和评测集，才能将配方改变与训练预算改变分开。DCLM [[12]](#ref-12) 为数据集比较提供标准化语料池、训练配方和下游评测；FineWeb 的消融还展示了去重范围和教育阈值如何改变任务表现。运行多组种子并报告离散程度，能避免把一次抽样波动写成稳定增益。

![固定代理模型与预算的数据消融设计](images/ablation.png){#fig-ablation}

记配方为 $\pi$、模型初值为 $\theta_0$、训练预算为 $B$。用开发集选择配方后，在封存测试集上测量

$$
\theta_\pi=\operatorname{Train}(\theta_0,\mathcal D_\pi,B),\qquad
U(\pi)=\operatorname{Eval}(\theta_\pi,\mathcal D_{\rm test}).
$$

一个可复算的 CPU 实验能把这种区别缩小到两种上下文。构造 44 条 HTML 记录，正文首符号为 QK 或 AV，下一符号是技术解释或订阅提示。重复转载使两个订阅提示各出现 21 次。只抽取 article 内的符号，按摘要去重后剩 4 种记录，去掉订阅提示后剩 2 种。每种配方均有放回抽取 200 个训练转移，以加一平滑估计三种可能目标的概率。测试分布预先设定为 90% 技术解释、10% 订阅提示，测量对该分布的平均负对数似然。这是已知真值的合成分布实验，训练和测试共用定义好的符号支持集。

| 配方 | 池内记录数 | 每轮训练转移数 | 20 个种子的平均 NLL（nat/目标） |
|---|---:|---:|---:|
| 保留转载频率 | 44 | 200 | 2.7086 |
| 正文精确去重 | 4 | 200 | 0.7223 |
| 去重后过滤提示 | 2 | 200 | 0.4809 |

这里降低损失的机制可以逐条解释。原始高频广告挤占了技术转移的抽样预算，去重恢复频率平衡，过滤进一步贴近以技术内容为主的测试分布。但过滤后订阅目标只剩平滑项赋予的概率，它在该切片上的损失反而增加。真实 LLM 还要测知识、代码、少数语言等多个切片。


@fig-utility 在三条训练路径下方加入数据成本与训练成本。对于固定质量目标 $u$，可比较 $C_{\rm total}(u)=C_{\rm curation}+C_{\rm training}(u)$，两项先折为同一货币或设备时间口径。若精炼增加的成本低于达到同一目标所节省的训练成本，精炼才在本次训练上回本。多次复用可摊薄一次性成本，协议变化、缓存失效或新增验证则会缩小收益。代理模型用于低成本筛选，最后仍需在目标模型和目标训练时长上确认。

![传统清洗、AI 精炼与 Agent 优化的端到端成本对照](images/utility.png){#fig-utility}

## 总结与思考

注意力网页该读几次，取决于转载中有多少独特监督，以及这些监督值得占用多少训练预算。解析保住公式，去重修正出现频率，精炼和验证决定哪些变化能够作为新样本，Manifest 让训练结果能追溯到每一次选择。对视频、音乐和机器人轨迹，同样的问题落在镜头、歌词和动作的时间对应上。工程上的判断最终要同时经得起两次检查：生产线能否以给定成本稳定交付这批样本，训练端能否在冻结的比较协议下从中获得所需能力。

## 参考与引用

<details>
<summary>原图出处与使用说明</summary>

- **FineWeb** 由 Penedo 等绘制，取自[论文图 11](https://arxiv.org/html/2406.17557v2#S4.F11)，原版矢量图转为 PNG。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Nemotron-CC** 由 Su 等绘制，图中模型、预算及数据对应 [ACL 2025 论文图 1](https://aclanthology.org/2025.acl-long.123/)，使用同图的作者矢量版转为 PNG。[ACL Anthology 许可说明](https://aclanthology.org/faq/copyright/)
- **ImgEdit** 的两幅图取自作者论文的[图 2 和附录图 8](https://arxiv.org/html/2505.20275v1)，沿用原始 PNG，保留全部分图、标注和样本。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Data-Juicer ADE** 工作流采用作者仓库的[系统原图](https://github.com/datajuicer/agentic-data-engineering/blob/main/docs/assets/ade-pipeline.png)，完整保留英文标注。[MIT 许可与版权声明](images/ade-MIT.txt)
- **NeMo Curator** 架构图取自 NVIDIA 项目的[官方图稿](https://github.com/NVIDIA-NeMo/Curator/blob/main/fern/assets/images/architecture-diagram.png)，保留会议标识和原图署名。[项目许可](https://github.com/NVIDIA-NeMo/Curator/blob/main/LICENSE)

</details>

以下资料分别给出数据配方、执行阶段、训练消融或数据格式的原始依据。

1. []{#ref-1}**技术报告** Su 等，[**Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset**](https://research.nvidia.com/labs/adlr/Nemotron-CC/)，2024
2. []{#ref-2}**论文** Penedo 等，[**The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale**](https://arxiv.org/html/2406.17557)，NeurIPS 2024
3. []{#ref-3}**源码** Hugging Face，[**DataTrove — MinHash Deduplication**](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py)
4. []{#ref-4}**数据卡** Hugging Face，[**FineWeb-Edu**](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
5. []{#ref-5}**项目与论文** PKU-YuanGroup，[**ImgEdit: A Unified Image Editing Dataset and Benchmark**](https://github.com/PKU-YuanGroup/ImgEdit)，NeurIPS 2025
6. []{#ref-6}**系统文档** NVIDIA，[**NeMo Curator — Process Data**](https://docs.nvidia.com/nemo/curator/curate-video/process-data)
7. []{#ref-7}**模型与代码** Tencent AI Lab，[**SongPrep: A Preprocessing Framework and End-to-end Model for Full-song Structure Parsing and Lyrics Transcription**](https://github.com/tencent-ailab/SongPrep)
8. []{#ref-8}**格式文档** Hugging Face，[**LeRobotDataset v3.0**](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
9. []{#ref-9}**开源项目** OpenDCAI，[**DataFlow**](https://github.com/OpenDCAI/DataFlow)
10. []{#ref-10}**系统蓝图** NVIDIA，[**Cosmos Data Factory**](https://github.com/NVIDIA/cosmos-data-factory)
11. []{#ref-11}**研究代码** Data-Juicer，[**Agentic Data Engineering for LLMs: System Design and a Controlled Empirical Study**](https://github.com/datajuicer/agentic-data-engineering)
12. []{#ref-12}**论文** Li 等，[**DataComp-LM: In Search of the Next Generation of Training Sets for Language Models**](https://arxiv.org/abs/2406.11794)，arXiv:2406.11794
