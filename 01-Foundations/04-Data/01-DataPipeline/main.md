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

如果要训练一个能在 Blender 中摆放家具的助手，十万个布置好的客厅能提供十万条操作示范吗？工程文件保存了茶几最后的位置，却未必留下设计师如何定位、试错和修正的记录。要从成品得到第一批示范，可以先约定怎样验收，再挪动茶几，让教师尝试复位。等模型已经能处理常见布局，下一批任务就要从它仍会犯的错误中寻找。

读 @fig-data-cycle 时先看顶层。专家约定茶几应当放在哪里、哪些家具不能动，再按源资产划分开发和封存集合。中层有两条供数路径：离线管线把资产交付为版本快照，在线管线从快照重置环境，交付动作轨迹与奖励。底层按阶段消费这些记录，再拿交付物做独立检查。开发失败可能暴露两种缺口：缺少小客厅时补资产，坐标变换反复出错时补任务。

![从目标能力到训练数据，再从开发集失败回到任务构造](images/data-cycle.png){#fig-data-cycle}

## 大模型数据流水线 {#数据怎样流进训练系统}

在[第 1.1 节](../../../00-Overview/01-ScalingLaws/section.qmd)的训练预算分析中，数据规模按训练实际消耗的 Token 计量。现在把起点往前移：存储系统收到的是网页字节或媒体文件，从中能提取多少独特内容，以及再次抽样时各类内容出现多少次，是两个需要分别记账的问题。

### 数据获取与原始记录

互联网知识通常按 URL 抓取，数字媒体可以用数据集版本和对象键定位，机器人记录器则按设备、会话和采样时钟写入。接入器要为每次观察分配 Source ID，记录来源定位符、时间戳、授权依据和原始字节摘要。同一 URL 今天可能已经换了正文，两次抓取应保留各自的观察记录；同一串字节也可能从不同许可条件的来源抵达，内容存储可以去重，来源关系仍要分别保留。许可待核的对象先进入待审分区。

Common Crawl [[13]](#ref-13) 为同一次抓取提供了不同的读取入口。WARC 保存抓取记录，包括 HTTP 响应头和页面载荷；WAT 提供派生元数据，如响应信息和出链；WET 提供已经抽取的纯文本。统计出链可直接读 WAT，试算语料规模可读 WET，要找回公式所在的 DOM 节点则需回到 WARC。工程上可在索引中保存 WARC 文件、压缩记录的字节偏移和长度，按范围读取；校验记录摘要后再推进断点。同理，重跑镜头检测需要原视频，重新对齐机器人动作需要带原始时基的日志。

@fig-pipeline 顶部的三类来源经接入层汇入原始存储，再由可追溯的输入记录进入下半部。紫色反馈回路修改下一版配方；已经发布的训练样本仍指向生成它的源记录和配方版本。

![从三类数据源、可追溯的原始记录到训练反馈](images/pipeline.png){#fig-pipeline}

### 专业工程文件的入库检查

例如接收一批客厅工程，先复制到隔离目录，禁用自动执行的脚本，按声明的软件版本加载。把外部纹理、链接库和字体解析成依赖清单，记录相对路径、摘要和加载结果。一个工程在作者机器上显示正常，搬到干净目录后可能只剩紫色占位材质。只给主文件做校验和无法捕捉这种变化。

|关口|可批量执行的检查|保留的证据|
|---|---|---|
|解析与依赖|重开工程，逐项解析外部资源|软件版本、缺失路径、依赖摘要|
|几何与单位|统计空网格、退化面、异常包围盒|对象 ID、单位比例、异常类型|
|可观察性|固定相机低分辨率试渲染，检查目标可见面积|相机矩阵、缩略图、遮挡比例|
|去重与划分|用几何摘要召回候选，再按视图与来源复核|资产家族 ID、划分、父版本|

按训练用途分别决定去留。木纹缺失的场景仍可供位置恢复，材质编辑任务则应隔离。若同一客厅的两个版本只换了沙发颜色，先把它们归入同一家族，再按家族分配训练和评测。第 5.3 节从它们派生的扰动继承原划分。

### 从一条网页记录到一段训练序列

设输入记录含有 URL、抓取时间和以下 HTML。保留源记录使解析器可以重跑，也使清洗人员能追查消失的数学符号。

```{.html .chapter-code}
<nav>首页 | 新闻 | 广告</nav>
<article><h1>Transformer 注意力机制</h1>
<p>Query 与 Key 的相关性决定每个 Value 的聚合权重。</p>
<pre>softmax(Q @ K.T / sqrt(d)) @ V</pre></article>
<footer>相关推荐 | 联系我们</footer>
```

解析器把标题、段落和代码恢复为有序块，清洗器消除无效编码，去重器为同源转载建立代表文档。策展阶段再附加语言、领域、难度、质量分与置信度。此时还可以重新选择分词器，也可以把同一个技术段落用于代码解释任务。等到下游决定训练目标，才写入 Token ID、文档边界、目标掩码和分片索引。

算子的输入输出约定影响执行方式。读取器可按对象分配工作，正文提取通常一条输入对应一条输出，镜头切分可能一进多出，过滤器则允许零输出。@fig-operators 中，Annotate 添加歌词或标签时保留原内容，Generate 增加新内容，Verify 为入库决定提供证据。若把标签更新和样本生成都当成普通覆盖写入，重试时很难辨认新样本的父记录。

![五类算子及其输入输出变化](images/operators.png){#fig-operators}

对生成任务，解码后的坐标与时基也要随记录传递。Dense 与 MoE 可以读取同一文本快照，再选择各自的词表和上下文预算；VLM 需要绑定描述与图像，世界模型还要定位动作前后的状态。训练时的混合与打包见[第 5.2 节](../02-DataMix/section.qmd)。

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

### 从 HTML 和 PDF 恢复阅读顺序

从网页取出所有可见字符，很容易把导航栏与正文拼成一句话。DOM 树提供了另一组证据：正文常有连续段落和较长的文本节点，菜单则有密集的短链接。对候选块可以计算链接字符数与可见字符数之比 $\rho_{\rm link}=L_{\rm anchor}/\max(1,L_{\rm visible})$，再结合标签、相邻块和跨页面重复频率决策。参考手册中的索引也有很高的链接密度，因此要保留原始节点位置，允许按页面类型改变规则。

@fig-html-extraction 左侧的导航、广告和页脚属于页面外壳，蓝框内的标题、段落和公式才是一次连贯的技术说明。右侧按阅读顺序保存各块。来源 URL、语言和抓取时间走元数据通道，避免进入每个段落的训练文本。

![同一网页的 HTML 布局与解析后的标题、段落、代码或公式、元数据](images/html-extraction.png){#fig-html-extraction}

以 Python 3.12.0 官方教程的浮点数一章 [[15]](#ref-15) 为例，下载的 HTML 为 43,220 字节。Trafilatura 2.0.0 的纯文本输出为 11,648 个 Unicode 字符，首行恢复了第 15 章标题，正文保留了浮点数方法 `as_integer_ratio`。字节与字符的计量单位不同，不能把这两个数直接相除解释为正文保留率。下面的调用对教程原文件与本节的注意力页面均可执行。

```{.python .chapter-code}
from pathlib import Path
from trafilatura import extract

source = Path("floatingpoint.html").read_bytes()
body = extract(source, include_comments=False, output_format="txt")
assert body and "as_integer_ratio" in body
print(len(source), len(body), body.splitlines()[0])
```

同一解析器在注意力页面上留下了代码块，却丢掉 MathML 的替代文本。此时语言识别和长度检查都能通过，但读者已经无法从结果还原缩放分母。可以在抽取前读取正文中带 `alttext` 的 MathML 节点，把替代文本就地保存在同一位置，再核对源公式与输出块。遇到没有替代文本的公式，须另走数学解析或人工检查；直接忽略节点会选择性损害数学文档。后面的配方试跑会重现这次失败。

PDF 的顺序问题可以在一页真实论文上看到。@fig-nemotron-layout 是 Nemotron-CC [[1]](#ref-1) 正式出版版的第 2 页。取页面上半部的一条水平线，左右栏都包含文字。按整页纵坐标聚合字符时，本次提取把左栏谈“四次重复”的句子接到了右栏谈“高质量 Token”的句子上；在约 297.64 pt 的中线处分栏，再读左栏，下一行才接回关于训练轮数的原句。对带文本层的页面，保留页码、块边界与阅读顺序；对扫描页先做版面检测和 OCR，并把公式或表格交给相应识别器。验证时按页检查两栏是否串行、公式符号是否一致、图注是否跟对图。

![Nemotron-CC 正式出版版第 2 页的双栏版面，Su 等，ACL 2025 [[1]](#ref-1)](images/nemotron-layout.png){#fig-nemotron-layout width=78%}

结构恢复之后，每一步清洗都要留下能解释“为什么改了这条记录”的中间证据。下表按检查发生的位置列出常见处理决定。

| 检查 | 证据与处理 | 容易损伤的内容 |
|---|---|---|
| 编码与 Unicode | 按声明解码，统计替换字符，对普通正文使用 NFC；保留原始字节 | 兼容折叠会改变数学符号和代码标识符 |
| 语言识别 | 在净化过的正文块上记录语言、置信度和模型版本；混合语言可以分块保留 | 短代码、术语和低资源语言容易低置信 |
| 模板与异常重复 | 在同站采样识别重复页眉页脚，再统计正文内重复行、重复 n-gram 占比 | 表格列名、诗歌副歌和代码样板也会重复 |
| 长度与内容密度 | 按块检查正文长度、链接密度和符号比例，边界样本按来源抽检 | 公式、命令速查和短问答常有较少自然语言 |
| 个人信息 | 用规则召回邮箱、号码等候选，结合实体上下文脱敏或隔离，限制原文访问 | 版本号可能形似电话，测试地址可能形似真实地址 |
| 评测污染 | 把冻结评测题及答案建成精确与近似索引，对正文和派生样本都检查，记录命中跨度 | 公共题干与独立解法可能部分重合，应复核再隔离 |

这些选择最终要回到训练效用。@fig-fineweb-filters 的横轴是训练 Token，纵轴是聚合任务准确率。同一基线依次加入按抓取批次去重、C4 规则及 FineWeb [[2]](#ref-2) 的附加规则，论文在相同预算处比较各条学习曲线。读到 350B Token 附近，绿色基线约为 47%，橙色完整配方约为 49%。曲线间的差反映该阶段组合的增量，无法单独证明其中某一条正则对每个领域都有益。

![FineWeb 从基础过滤到整套清洗配方的累积消融，Penedo 等，原论文图 9 [[2]](#ref-2)](images/fineweb-filter-ablation.png){#fig-fineweb-filters width=82%}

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

候选概率还要落实为“最终找回多少转载”。从上述 Python 教程取前 12 个至少含 25 个词的段落，每段生成一个附转载尾注的版本和一个删除开头五分之一、附出处的摘录。36 个文本共有 630 个无序对，其中 36 对同源。固定词级 3-gram、128 个带独立键的哈希和 16 带 × 8 行，候选再按原集合的 Jaccard 复核。阈值 0.70 时检出 26 对、误报 0 对、漏掉 10 对，精确率为 1，召回率为 0.722；阈值 0.85 时只检出 12 对，召回降至 0.333。这里的真值是受控改写的段落来源；跨站转载与同题独立写作仍需要单独标注。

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

FineWeb-Edu [[4]](#ref-4) 把“是否具有教育价值”落实为教师标注和回归问题。作者用 Llama 3 70B Instruct 生成评分，在冻结的文本编码器上训练线性回归头，约 41 万个标注用于训练、5 万个用于验证。模型输出取整并限制到 0–5，以 3 为保留阈值时，对教师标签的二分类 F1 为 82%。这里的验证集衡量学生复现教师判断的能力；教师本身偏爱哪些主题，还要另外抽检。

FineWeb-Edu 报告对 15T Token 语料评分耗费约 6,000 H100 GPU·h。将语料规模除以 GPU 时间得 $15\times10^{12}/(6000\times3600)\approx6.94\times10^5$ 个语料 Token/(GPU·s)。这个数用于估算同类作业规模，分类器输入截断、分词器与批大小都会影响实际设备处理的序列长度。阈值从 3 放宽到 2 时，公开语料由约 1.3T 增至 5.4T Token，资源规划和覆盖面也随之变化。

教师使用累积评分标准。文章含有少量可学事实可以得到 1 分，能提供初步但零散的教学内容可到 2 分，适合学校教学、有连贯介绍而仍不完整可到 3 分；有组织地深入解释主题可到 4 分，系统、清楚、可直接用于相应年级教学的材料可到 5 分。这些等级来自 FineWeb 附录 F.1 的教师提示。下表按公开标注集 [[14]](#ref-14) 的行号列出实际分数，第三列解释读者能在文本中核对的依据。

| 公开训练行（从 0 起） | 教师分 | 读者能在文本中核查的依据 |
|---|---:|---|
| 100，磁性吊坠商品页 | 1 | 主要篇幅介绍商品和选购，缺少概念解释 |
| 117，修改旧稿的写作练习 | 3 | 给出可执行的修改任务和提示，教学范围集中在一次练习 |
| 155，儿童网络安全 | 4 | 围绕明确的学习目标组织安全知识和具体建议 |
| 43637，反讽写作练习 | 5 | 先解释字面含义与说话意图的差别，再给三个情境，让学生任选其一写出含反讽的对话 |

阈值每升一档，都会改变学生类别构成和可用语料量。FineWeb 在 1.71B 模型和 28B 训练 Token 的同一协议下扫描教育阈值，论文图 17 的聚合准确率在阈值 3 最好；阈值 2 带来更大的语料池。选择取决于目标任务、训练时长和需要覆盖的领域。

有些任务很难用一个固定分数作最终决定。@fig-cascade 将一亿条待处理记录全量交给规则与轻量模型，高置信可用样本直接通过，确定异常的样本隔离，中间的不确定区进入 LLM 或 VLM 复核。每一条路径都应保留理由，并从“直接通过”和“隔离”两端再分层抽样，否则只能看到复核队列内的错误。

![按置信度分配复核资源](images/cascade.png){#fig-cascade}

设轻量模型和大模型的单条成本分别为 $c_s,c_l$，进入复核的比例为 $p$。忽略共同的读取成本，级联总成本为 $N(c_s+p c_l)$。除以全量大模型的 $Nc_l$ 得 $c_s/c_l+p$，故平衡点是 $p=1-c_s/c_l$。取 $c_l/c_s=100,p=0.25$，全量轻量打分占基线的 1%，复核占 25%，合计 26%。在误留率、误删率和域覆盖均达标的条件下，这才构成可实现的成本节约。用教师标签作参照，令 $\mathrm{FRR}=FN/(TP+FN)$ 表示可用页中的误删比例，$\mathrm{FAR}=FP/(TN+FP)$ 表示不可用页中的误留比例。在两个误差预算 $\epsilon_r,\epsilon_a$ 下，选择使 $N c_s+n_l c_l$ 最小且满足两项约束的复核量 $n_l$，再分域核对正例召回。保留页数多并不保证保住了稀少领域的正例。

@fig-cost-routing 使用公开教师标注集 [[14]](#ref-14) 的连续 700 条网页（行 100–799），以教育分至少 3 为正例。每页前 1,000 个字符提取教学、推理、购物等九项二值特征，按主机名哈希分割，463 页训练加一平滑、等类先验的伯努利朴素贝叶斯，237 页留出，其中 20 页为正例。按预测分数到 0.5 的距离从小到大复核；距离仅用于排序。复核操作回放该页的教师标签，因此测量的是与教师的一致性，未估计教师自身的误判。

只按购物词过滤会保留 83.12% 的页面，误留率为 81.57%。改用轻量模型，零复核时误删 30%、误留 35.02%。默认复核 59 页时，误删降至 25%、误留降至 21.20%；13 个来自 .com 主机的正例中保住 9 个。另一切片用历史、科学等学科词定位主题，4 个正例全部保住；分母很小，宜同时报告计数。把两项错误率上限都设为 10%，在整数百分比网格上首次同时达标的是复核 70%（166 页），以百倍单位成本折算为全量复核成本的 71.04%。这是用留出集回看得到的工作点，上线前还应冻结预算，再用新的时间段验收。

::: {#fig-cost-routing}

<iframe src="images/pipeline-lab.html#cost" title="大小模型级联成本" width="100%" height="505" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

教师标注留出集上的误删、误留与复核成本（[独立运行](images/pipeline-lab.html#cost)）

:::

### 从删除广告页到保全可验证的知识

回到注意力网页。若广告占半页，但代码块完整，可以先提取技术段落，再要求重写器只解释其中的计算。验证时分别检查 $QK^\top$ 的转置、缩放分母 $\sqrt{d_k}$、Softmax 的归一化轴与最后的 $V$。可为原公式和重写后的实现提供相同的小张量，比对输出。对于原文已经缺少缩放项的情况，补全属于带有新依据的纠错，应保存依据和父样本；单靠语言模型重复讲一遍不足以证明公式正确。

Nemotron-CC [[1]](#ref-1) 结合多个质量分类器和合成改写，在较长训练预算下同时利用原始与合成 Token。@fig-curation 的四层分别改变可接受的输入、评价依据、输出内容和配方选择方法。把 Filter、Annotate、Repair、Generate、Verify 串起来，修复后的样本仍可以失败并进入隔离区。同样的逻辑可用于图像重新描述、视频事件标注与歌词补全，只是验证要回到像素、帧或音轨；同一个模型对自己生成的文字表示赞同，无法替代源证据。

![从规则过滤到训练效用驱动的精炼](images/curation.png){#fig-curation}

精炼后的配方究竟改变了什么？Su 等 [[1]](#ref-1) 固定 8B 模型和 1T 训练 Token，将语料配方作为比较变量。@fig-nemotron-mmlu 中，完整 Nemotron-CC 的 MMLU 为 53.0，与 DCLM 的 53.4 接近，而高质量子集达到 59.0。图中“4x more data”标注的是可用语料规模的差别；各柱的训练预算相同。这项实验比较整套配方，无法把 5.6 个百分点单独归因于某个重写算子。

![相同训练预算下的语料配方比较。Su 等 [[1]](#ref-1)，原论文图 1](images/nemotron-mmlu.png){#fig-nemotron-mmlu width=54%}

## 多模态数据处理实践 {#面向学习目标的数据构造}

保留一份高质量文件，还没有定义训练样本。自回归文本需要上下文和下一 Token，图像生成需要条件与目标，编辑需要源图、指令和目标图，世界模型则要求动作与未来状态配对。不同任务最容易出错的地方，正是文件之间的这些关系。

### 条件图像与局部编辑

图像入库时先解码并记录方向、尺寸和内容摘要，再按近重复簇划分集合。@fig-image-condition 中，同一张图的短标签、布局描述和文字转录可以共用图像 ID，分别记录来源和置信度。

![自然、设计及文字图像的条件构造](images/image-condition.png){#fig-image-condition}

编辑记录还要把源图、指令、目标图绑定为一组。@fig-imgedit-examples 第四行右侧的汽车改色任务中，丢失源图就无法检查背景是否被误改。

![ImgEdit 的单轮编辑样本，含指令、源图与目标图。ImgEdit 作者 [[5]](#ref-5)，原论文图 8](images/imgedit-paper-examples.png){#fig-imgedit-examples}

沿 @fig-imgedit-paper 左侧的处理链，每次分割、填充和筛选都要记录输入版本及产物摘要。任一步失败就隔离整组，避免重试时错配。掩码内外如何验收见[第 5.4 节](../04-MultimodalData/section.qmd)。

![ImgEdit 的样本构造流水线与 ImgEdit-E1 架构。ImgEdit 作者 [[5]](#ref-5)，原论文图 2](images/imgedit-paper-pipeline.png){#fig-imgedit-paper}

### 视频切分、描述与缓存 {#视频与音乐共用时间轴各自保留什么事件}

@fig-motion-caption 中的四帧来自同一动作。切片时记录原视频 ID、镜头边界与采样时间戳，使描述能回查到实际帧。

![四帧动作与两种描述粒度](images/motion-caption.png){#fig-motion-caption}

如 @fig-video-clips 所示，先切镜头，再按窗口抽帧。采样前后都要保留时间基，避免把跨镜头跳变计为主体运动。

![从长视频切出可描述的连续片段](images/video-clips.png){#fig-video-clips}

镜头确定之后，可以在线编码视觉潜变量，也可以先写缓存。以 5 秒、24 FPS、720 × 1280 的片段为例，解码 RGB 为 331.776 MB；若时间压缩 4 倍、空间各轴压缩 8 倍、潜变量为 16 通道 BF16，规则网格约占 13.824 MB。编码器权重、裁剪与采样策略都应进入缓存键。不同模型的[时空网格实验](images/pipeline-lab.html#video)可以单独调整，表示与序列长度的关系见[第 5.4 节](../04-MultimodalData/section.qmd)。

同一片段读取 $E$ 次，每次在线编码成本为 $c_e$，读缓存为 $c_r$，首次写缓存为 $c_w$。在线总成本是 $Ec_e$，缓存总成本是 $c_e+c_w+Ec_r$。仅当 $c_e>c_r$ 且 $E>(c_e+c_w)/(c_e-c_r)$ 时缓存更便宜。@fig-video-simulation 把编码、写入和每次读取都折成同一个成本单位。默认三者分别为 6、8、2，交点为 3.5 次；读第 4 次时，在线累计 24，缓存累计 22。把读缓存成本拖到 6，两条线斜率相同，首次写入成本无法摊回。

::: {#fig-video-simulation}

<iframe src="images/pipeline-lab.html#cache" title="视频潜变量缓存的回本条件" width="100%" height="570" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

视频在线编码与潜变量缓存的累计成本（[独立运行](images/pipeline-lab.html#cache)）

:::

### 歌曲的解析与验收

歌词和节拍按整曲时基解析，再截取与片段相交的事件。@fig-song-parsing 左侧可按音轨、识别和分段逐步重试，右侧的整曲解析需保存模型版本，便于重建时间标注。

![分阶段解析与端到端整曲解析](images/song-parsing.png){#fig-song-parsing}

SongPrep [[7]](#ref-7) 分别评估曲式边界、歌词和速度。入库时也应逐项标记可用性，歌词识别失败的片段仍可用于节拍训练。

### 动作条件如何进入世界模型

对机器人抓取，训练记录可以写作 $(o_t,s_t,a_{[t,t+\delta)},o_{t+\delta})$，依次为当前观测、状态、区间内的动作和未来观测。@fig-world-data 将真实世界、仿真与生成数据接入 Camera、State、Action、Depth 四类通道。每个 Episode 需要记录采集时钟、坐标系和动作单位，才能判断末端位置变化是否符合下发动作。LeRobotDataset v3 [[8]](#ref-8) 以表格、视频和元数据组织多 Episode，索引将一条轨迹定位回共享的存储文件。

![世界模型的数据来源、采样通道与 Episode 构造](images/world-data.png){#fig-world-data}

流水线验收先检查 Episode 边界，再检查时间、单位与坐标系。相机暂停或控制器重启后，可把缺帧区间标为不可配对；不能从下一条轨迹借帧填满当前窗口。仿真与生成数据还需在入库前检查动作可达性、接触结果及源轨迹的许可。多传感器同步与误差传播详见[第 5.4 节](../04-MultimodalData/section.qmd)。

## Agentic 数据流水线

前面的大小模型路由已能按样本走不同分支，但路由规则仍由人预先制定。当目标变成“保留自然运动和准确描述，同时控制标注预算”时，系统还要决定先切镜头还是先抽帧、怎样保住低运动场景，以及用什么证据修改阈值。这些决定发生在配方层。

这里的 **Agent for Data** 让 Agent 选择清洗算子、试跑配方，交付的是数据版本。5.2 和 5.3 的 **Data for Agent** 则把任务、可重置环境和轨迹交给训练器。一次试跑日志只有补齐初始快照、可见观察和独立验收结果，才可能兼作操作示范。

### 控制面如何产生可执行的配方

@fig-agent-planes 的上半部给出固定顺序，下半部将 Profile、Plan、Select、Evaluate 与批量执行算子分开。Dataset 粒度的分析先识别覆盖缺口，Pipeline 粒度的计划再选择算子与参数，Sample 粒度的复杂修复仅用于确有需要的记录。这样组织，一次 Agent 决策可以改变下一批数万条样本的处理方式，执行成本仍可按阶段估算。

![固定流水线与 Agent 的控制面和执行面](images/agent-planes.png){#fig-agent-planes}

控制面需要一个算子注册表。以镜头切分为例，注册项声明输入为视频与时间基，输出为含父 ID 和半开时间区间的片段表，另有资源需求、版本和失败类型。规划器通过工具调用生成有向无环图，执行器先校验字段依赖，再在固定样本上试跑。若下游需要帧级动作标签，其中途却只保留了整段描述，即使算子都返回成功，计划也不满足交付契约。

DataFlow [[9]](#ref-9) 提供面向目标的数据分析、自定义算子与流水线编排；Cosmos Data Factory [[10]](#ref-10) 的蓝图把检索、标注、扩增、生成和评估组织为物理 AI 数据工作流。前者适合观察如何把任务意图转成可执行步骤，后者能看到生成视频后还需检查对象保真和物理合理性。两类系统中，运行结果都应能追溯到具体工具、输入和配置。

以 DataFlow 的公开 CPU 配方 [[16]](#ref-16) 为例，`PTTextFilter_CPUPipeline.forward()` 依次调用文本规整、MinHash 去重和质量过滤等算子。每次调用通过 `storage.step()` 取得中间存储并读取 `raw_content` 字段。该配方使用 128 个置换、5-gram 和 0.9 的去重阈值，后续词数门限为 20–100,000。把词数过滤移到去重之前，能减少签名计算，也会改变重复簇中可选的代表文档。这里给出的是实际源码的执行顺序，性能影响需要试跑验证。

前述公式丢失提供了一个可以执行的配方决策。注册表中 `extract` 接受 HTML、返回文本，在 CPU 上运行 Trafilatura 2.0.0；`protect_math@1` 接受并返回 HTML，在 CPU 上保存公式替代文本。规划目标是保住输入中的公式且去掉侧栏。实际运行 v1，将 HTML 直接送入抽取器，验收器报告缺少 `softmax(QK^T/sqrt(d))V`。此时在抽取器之后做字符串清洗已经太晚。规划规则查找输出类型与抽取器输入相容的修复工具，在抽取之前插入它，得到 v2。相同页面再次运行时缺失列表为空，订阅侧栏消失；冻结后换一条公式的同模板页面也通过了检查。此处的计划调整由确定性策略触发，验证了工具选择、顺序调整和重跑机制。两页试跑的覆盖面只限这类模板。

### 百万视频的配方试跑

假设有 100 万条原始视频。先固定一万条作为配方开发样本，并按源视频划分开发集与独立验收集，避免同源镜头跨集。教学样本中，一半视频有两个镜头，另一半各有一个，切分得到 15,000 个片段。去掉 1,500 个重复片段后，其中 10,500 个运动明显，3,000 个低运动。一个看似便宜的选择是直接过滤所有低运动片段，但这会把“主体保持静止、相机缓慢推进”之类的训练条件一并删掉。

设低运动层保留比例为 $p$，昂贵描述器接收 $10500+3000p$ 个片段。规定留存集中低运动样本至少占 5%，每万条输入视频的描述预算上限为 1.6 GPU·h，每片段描述成本假设为 0.5 GPU·s。前一约束给出 $3000p/(10500+3000p)\ge0.05$，后一约束给出 $10500+3000p\le11520$，可行区间约为 $0.1842\le p\le0.34$。取 25% 时送审 11,250 个片段，低运动占 6.67%，描述耗时折合 1.5625 GPU·h。这里 GPU 时间可相加，作业墙钟时间还要看并行度和利用率。

在 @fig-agent-pilot 中依次执行六步试跑，到验收步骤后将低运动保留率从 25% 改为 100%，可直接观察覆盖要求和成本上限能否同时满足。

::: {#fig-agent-pilot}

<iframe src="images/agent-pilot.html" title="六步视频配方试跑" width="100%" height="315" style="border:0" onload="const frame=this, content=frame.contentDocument.querySelector('main'); if(content) new ResizeObserver(()=>frame.style.height=Math.ceil(content.getBoundingClientRect().height+4)+'px').observe(content)" loading="lazy"></iframe>

低运动片段的配方试跑（[独立运行](images/agent-pilot.html)）

:::

默认配方满足两个教学约束。实际全量执行前，需要冻结算子与权重版本、抽样种子、预算和验收协议，在未参与调整的来源上测试，再按相同版本分片提交作业。在 Cosmos Data Factory [[10]](#ref-10) 的官方示例里，给定夜间车流素材和“生成车辆抛锚场景”的目标，Agent 将检索、生成、评估与导出编为 Airflow DAG。检索工具先缩小待处理片段集合，增强工具生成目标情境，Cosmos Evaluator 检查物体属性与物理合理性。工具之间传递的是片段定位符和生成结果，因此评估耗时与失败重试也要计入预算。

@fig-ade-trace 中蓝、绿、紫三行分别记录三个协调器的提案。看蓝行带星的 C1/P3，其循环内 Pass@3 为 48.06%；再沿橙色 K4、K5 看证据怎样跨提案传递：C3/P2 暴露的可调用对象缺陷，被 C1/P4 用于检查函数定义与调用；C1/P4 的图像占位符问题又被 C1/P5 使用。C1/P5 的策略父节点仍是 C1/P3。由此可见，继承配方和读取失败证据是两种不同的依赖。Builder 根据记忆提出候选，Experimental Engine 在固定协议下执行，Analyzer 把可检索的诊断写回。源码中的实验包构建器 [[17]](#ref-17) 要求清单版本为 2、包含实验单元列表，并核对引用，以便下一轮读取对应实验的证据。

![代码数据选择实验中的配方父节点、证据复用与循环内得分。Data-Juicer ADE，原论文图 6 [[17]](#ref-17)](images/ade-code-trajectory.png){#fig-ade-trace}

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

离线流水线从固定文件读入，经过滤写出分片，可按每秒交付的 Token 计量。在线流水线每次先重置环境，再让策略采样、执行工具、保存观察与奖励。假设环境每秒可完成 12 次尝试，模型每秒能生成 6,000 个 Token，每次平均生成 750 个，验证器每秒可处理 10 次。在并行充分、队列稳定的条件下，吞吐上限为 $\min(12,6000/750,10)=8$ 次/秒。若仅四分之一通过，每秒最多交付两条合格轨迹。每条还要登记采样时间和策略版本，才能追踪第十三章讨论的异步更新滞后。

### 冻结训练端可读取的快照

同一批数据会经历四种不同的存储契约。原始层保存 WARC、JPEG、MP4 或 WAV 及其来源；中间层可以用 Parquet 保存解析块和时间戳，以单独文件保存嵌入；策展层用分片及清单描述通过验证的记录；训练层按框架写出 Token 数组与索引，或打包视觉样本与条件。图像编辑需要从同一条记录取齐源图、指令、目标图，不能仅靠两个目录中文件的排列顺序建立对应。

@fig-lineage 中的 Raw v1、Clean v2、Curated v3 都连接到 Manifest。假如技术段落被重写两次，内容摘要用来校验字节，父 ID 用来追踪派生关系，配方摘要区分不同版本的算子、Prompt、模型权重、阈值和随机种子。下面以注意力页面修复实验的 v2 输出为例。内容与配方的 SHA-256 均由实例计算；定位符指向仓库内可重建的输入。这个阶段交付 UTF-8 正文，没有调用评分模型、Prompt 或分词器，因此对应版本显式为空。

![三个数据版本与样本级来源清单](images/lineage.png){#fig-lineage}

```{.json .chapter-code}
{
  "sample_id": "attention-fixture/v2",
  "parent_ids": ["attention-fixture/raw"],
  "source_locator": "extract_pilot.py#PAGE",
  "license": {"id": "Apache-2.0", "evidence": "LICENSE-AIInfra"},
  "operators": ["protect_math@1", "extract@trafilatura-2.0.0"],
  "model_revision": null, "prompt_revision": null, "tokenizer_revision": null,
  "recipe_sha256": "054249e9e1c862c973077020e3814a7b45a9fb954eaa0a1605885410adddbbe6",
  "content_sha256": "dd9160538d0bf9a9668c15da53db86c8dc6644224d64d3dd5241a78dc548bb77",
  "index": {"unit": "record", "ordinal": 0, "encoding": "utf-8"}
}
```

对重写或评分阶段，清单还需写入实际权重修订号、提示模板摘要与解码参数。训练分片的索引要改为文件键和半开 Token 区间；记录序号只有在该快照的分片顺序固定时才能用于复读。

工程交付可先写临时分片，验证长度、摘要和索引范围，再原子发布引用这些分片的 Manifest。重试以输入摘要、算子版本和参数作为幂等键。训练端固定快照和分词器，检查 Token ID 小于词表大小，检查文档末尾的目标掩码，并按约定决定是否允许跨文档注意力。PII 检查与许可条件应从采集阶段随样本传递；与评测集的精确或近似匹配要覆盖原文及衍生版本，隔离清单也要按父样本传播。这样才能在撤回源记录或发现评测污染时定位受影响的训练版本。

### 用受控训练测量 Data Utility

要比较原始、去重、质量过滤和生成式精炼，可从同一语料池产生四个快照，固定模型初始化、分词器、优化器、训练 Token 数和测试集。DCLM [[12]](#ref-12) 为此提供标准化语料池、训练配方及下游评测。重复多个种子并按领域记录误差，可以区分平均改善、切片退化与抽样波动。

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


真实 Transformer 的结果可分两组读。FineWeb [[2]](#ref-2) 使用约 1.71B 参数的代理模型、GPT-2 分词器、2,048 上下文和约 2M Token 的全局批量。@fig-fineweb-filters 在 350B Token 训练规模上逐步加入去重和规则；在同预算的教育过滤比较中，FineWeb-Edu 相对 FineWeb 的 MMLU 约从 33% 升至 37%，ARC 约从 46% 升至 57%。这一步由教师监督的分类器选择原文，改变的是样本分布。

生成式改写改变了内容本身。Nemotron-CC [[1]](#ref-1) 表 10 固定 8B 模型、超参数、1T 训练 Token 与评测套件，分别在低质量来源和高质量重复来源中设置配对对照。两组都提高了平均分，但某项能力仍可能下降。下面的数字是各自实验的论文结果。

| 同协议内改变的配方 | 基准组合平均分 | MMLU | ARC-Challenge |
|---|---:|---:|---:|
| 含低质量文档的原始混合 | 52.5 | 48.2 | 41.8 |
| 改写其中的低质量文档 | 54.0 | 47.1 | 45.2 |
| 高质量文档重复八轮的混合 | 55.8 | 53.4 | 47.7 |
| 将其中四轮替换为合成内容 | 56.7 | 53.6 | 49.2 |

第一组平均增 1.5 分，MMLU 却降 1.1 分；第二组用新表达替换重复材料，平均增 0.9 分。FineWeb 的去重与过滤、Nemotron-CC 的改写分别在各自协议内作比较，两篇论文的分数不能相减得到某个算子的净收益。

@fig-utility 在三条训练路径下方加入数据成本与训练成本。对于固定质量目标 $u$，可比较 $C_{\rm total}(u)=C_{\rm curation}+C_{\rm training}(u)$，异构设备可按 $\sum_j n_j h_j p_j+C_{\rm storage}+C_{\rm IO}$ 统一折价，$n_j$、$h_j$、$p_j$ 分别为各类设备数量、计费时长和单位时价。若精炼增加的成本低于达到同一目标所节省的训练成本，精炼才在本次训练上回本。多次复用可摊薄一次性成本，协议变化、缓存失效或新增验证则会缩小收益。代理模型用于低成本筛选，最后仍需在目标模型和目标训练时长上确认。

![传统清洗、AI 精炼与 Agent 优化的端到端成本对照](images/utility.png){#fig-utility}

## 总结与思考

注意力网页该读几次，取决于转载中有多少独特监督，以及这些监督值得占用多少训练预算。解析保住公式，去重修正出现频率，精炼和验证决定哪些变化能够作为新样本，Manifest 让训练结果能追溯到每一次选择。对视频、音乐和机器人轨迹，同样的问题落在镜头、歌词和动作的时间对应上。工程上的判断最终要同时经得起两次检查：生产线能否以给定成本稳定交付这批样本，训练端能否在冻结的比较协议下从中获得所需能力。茶几复位任务的第一份交付物是带有依赖摘要、相机和家族划分的工程快照。下一步要决定哪些操作需要示范，哪些可以交给策略探索。

## 参考与引用

<details>
<summary>实验代码与数据</summary>

- [网页与 PDF 解析、去重及配方试跑](images/extract_pilot.py)使用 Python 3.12、Trafilatura 2.0.0 和 lxml 6.2.1。传入教程 HTML 可复算 36 个文本的检索结果，传入 `--pdf` 和正式出版 PDF 可用 pdfplumber 0.11.9 对照双栏顺序。
- [教师标注回放](images/quality-routing.js)从同目录的[数值快照](images/annotation-features.js)训练轻量模型并输出错误率。[特征提取脚本](images/annotation_features.py)可以从原始标注重建快照。
- [最小概率模型与 MinHash 抽样](images/pilot.py)使用 Python 标准库，可直接运行；[容量与资源公式](images/pipeline-model.js)含 Node.js 复算入口。

</details>

<details>
<summary>原图出处与使用说明</summary>

- **FineWeb** 由 Penedo 等绘制，取自[论文图 9](https://arxiv.org/html/2406.17557v2#S3.F10.fig1) 和[图 11](https://arxiv.org/html/2406.17557v2#S4.F11)，原版矢量图转为 PNG。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Nemotron-CC** 由 Su 等绘制，图中模型、预算及数据对应 [ACL 2025 论文图 1](https://aclanthology.org/2025.acl-long.123/)，使用同图的作者矢量版转为 PNG。双栏版面为正式出版 PDF 第 2 页整页导出。[ACL Anthology 许可说明](https://aclanthology.org/faq/copyright/)
- **ImgEdit** 的两幅图取自作者论文的[图 2 和附录图 8](https://arxiv.org/html/2505.20275v1)，沿用原始 PNG，保留全部分图、标注和样本。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **ADE 配方执行轨迹** 采用作者[论文图 6](https://arxiv.org/html/2610.14238v1#S4.F6)，保留全部提案、评分与证据索引，转为 PNG。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Data-Juicer ADE** 工作流采用作者仓库的[系统原图](https://github.com/datajuicer/agentic-data-engineering/blob/main/docs/assets/ade-pipeline.png)，完整保留英文标注。[MIT 许可与版权声明](images/ade-MIT.txt)
- **NeMo Curator** 架构图取自 NVIDIA 项目的[官方图稿](https://github.com/NVIDIA-NeMo/Curator/blob/main/fern/assets/images/architecture-diagram.png)，保留会议标识和原图署名。[项目许可](https://github.com/NVIDIA-NeMo/Curator/blob/main/LICENSE)

</details>

以下资料分别给出数据配方、执行阶段、训练消融或数据格式的原始依据。

1. []{#ref-1}**技术报告** Su 等，[Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset](https://research.nvidia.com/labs/adlr/Nemotron-CC/)，2024
2. []{#ref-2}**论文** Penedo 等，[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/html/2406.17557)，NeurIPS 2024
3. []{#ref-3}**源码** Hugging Face，[DataTrove — MinHash Deduplication](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py)
4. []{#ref-4}**数据卡** Hugging Face，[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
5. []{#ref-5}**项目与论文** PKU-YuanGroup，[ImgEdit: A Unified Image Editing Dataset and Benchmark](https://github.com/PKU-YuanGroup/ImgEdit)，NeurIPS 2025
6. []{#ref-6}**系统文档** NVIDIA，[NeMo Curator — Process Data](https://docs.nvidia.com/nemo/curator/curate-video/process-data)
7. []{#ref-7}**模型与代码** Tencent AI Lab，[SongPrep: A Preprocessing Framework and End-to-end Model for Full-song Structure Parsing and Lyrics Transcription](https://github.com/tencent-ailab/SongPrep)
8. []{#ref-8}**格式文档** Hugging Face，[LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
9. []{#ref-9}**开源项目** OpenDCAI，[DataFlow](https://github.com/OpenDCAI/DataFlow)
10. []{#ref-10}**系统蓝图** NVIDIA，[Cosmos Data Factory](https://github.com/NVIDIA/cosmos-data-factory)
11. []{#ref-11}**研究代码** Data-Juicer，[Agentic Data Engineering for LLMs: System Design and a Controlled Empirical Study](https://github.com/datajuicer/agentic-data-engineering)
12. []{#ref-12}**论文** Li 等，[DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)，arXiv:2406.11794
13. []{#ref-13}**数据格式** Common Crawl，[Get Started — WARC, WAT and WET](https://commoncrawl.org/get-started)
14. []{#ref-14}**公开标注集** Hugging Face，[FineWeb-Edu Llama 3 Annotations](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations)
15. []{#ref-15}**源文档与解析器** Python Software Foundation，[15. Floating Point Arithmetic: Issues and Limitations](https://docs.python.org/release/3.12.0/tutorial/floatingpoint.html)，3.12.0；Barbaresi，[Trafilatura](https://github.com/adbar/trafilatura/releases/tag/v2.0.0)，2.0.0
16. []{#ref-16}**源码** OpenDCAI，[DataFlow CPU Text Filter Pipeline](https://github.com/OpenDCAI/DataFlow/blob/3025ae6a7928ce08203ad93860d07de69e3ed061/dataflow/statics/pipelines/cpu_pipelines/text_pt_filter.py)，3025ae6
17. []{#ref-17}**论文与源码** Data-Juicer，[Agentic Data Engineering for LLMs: System Design and a Controlled Empirical Study](https://arxiv.org/html/2610.14238)，图 6；[Experiment Package](https://github.com/datajuicer/agentic-data-engineering/blob/3501e1585e9c0bd3ac62c50c0376a7e5bd8a44ef/ade/agent_runtime/experiment_package.py)，3501e15
