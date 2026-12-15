<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.7 知识蒸馏与能力迁移

::: {.source-credit}
By 曾薇敏, ZOMI
:::

让学生写一段程序，依次输出 0 到 $n-1$。教师写出了 `for i in range(n): print(i)`。你能拿到最终代码、通过测试的修复过程，还是每一步的候选概率？如果学生已经写到 `range(1,`，教师还能在这个前缀上给出指导吗？这两个问题分别决定监督的内容和位置。

## 从教师回答到可监督样本

|接口|可观察数据|本题保留什么|训练目标|
|---|---|---|---|
|黑盒|最终文本|通过测试的 `range(n)` 程序|按序列示范预测下一个 Token|
|黑盒，带执行记录|候选、报错与修订|漏掉 0 的测试与修复后的代码|模仿筛选过的修复动作|
|灰盒|有限候选及分数|前缀后的 Top-K 与可选的尾部质量|拟合保留事件的分布|
|白盒|完整 logits 或中间表示|每个位置的教师分布|在对齐的输出空间匹配分布|

序列蒸馏 [[1]](#ref-1) 可以只保存教师选出的程序。软目标蒸馏 [[2]](#ref-2) 还保留没被选中的选项。假设在 `range(` 后，三个候选 `n`、`0`、`1` 的概率为 0.70、0.25、0.05。硬标签只有 `n`。分布还告诉学生，从 0 起步比从 1 起步更符合教师的判断。这里用简化词表，完整程序是否正确仍需执行。

### 先看一种只传文本的公开配方

DeepSeek-R1 报告附录 B.3.3 和 F [[3]](#ref-3) 给出了一条可追踪的数据路径。约 60 万条推理相关样本经过多次生成、正确性判断和可读性过滤，另有约 20 万条写作、事实问答等非推理样本，其中复用了部分 DeepSeek-V3 数据。将这约 80 万条样本用于微调 Qwen 和 Llama 系列，得到 1.5B、7B、8B、14B、32B 和 70B 等 Dense 学生。报告中的这组蒸馏模型采用 SFT，未在蒸馏后继续做 RL。

下面摘录报告附录中 32B 对照的数据 [[3]](#ref-3)，三个模型依次为 QwQ-32B-Preview、Qwen2.5-32B-Zero 和 DeepSeek-R1-Distill-Qwen-32B，成绩均为百分数。pass@1 衡量单次生成的成功率，cons@64 使用 64 个候选的共识答案。后者增加推理预算，横向比较要固定同一行。

| 评测与指标 | QwQ 预览版 | Zero | R1 蒸馏版 |
|---|---:|---:|---:|
| AIME 2024 pass@1 | 50.0 | 47.0 | 72.6 |
| AIME 2024 cons@64 | 60.0 | 60.0 | 83.3 |
| MATH-500 pass@1 | 90.6 | 91.6 | 94.3 |
| GPQA Diamond pass@1 | 54.5 | 55.0 | 62.1 |
| LiveCodeBench pass@1 | 41.9 | 40.2 | 57.2 |

AIME 2024 上，蒸馏版的 pass@1 比 Zero 高 25.6 个百分点。再纵向读蒸馏版，单次生成的 72.6 和使用 64 个候选投票的 83.3 对应两种推理预算。示范可能让学生接触到自行探索时少见的解题路径。要检验这个解释，还需固定基座、题目、训练算力和候选预算，只改变示范覆盖。

只保留通过测试的程序会改变任务分布。若筛选器没有 `n=0` 和 `n=1`，漏掉首项的代码可能混进训练集。若教师从来没有解出过某类题，这类题甚至不会留下示范。记录每类题的尝试数、通过数和入库数，才能看见筛选带来的缺口。

::: {.callout-note collapse="true"}
### 进阶阅读：双峰教师与 KL 方向

令 $p$ 是教师分布，$q$ 是学生分布。两种 KL 的区别可以直接从求期望的一方读出来。

$$
D_{\rm F}=\sum_i p_i\log\frac{p_i}{q_i},\qquad
D_{\rm R}=\sum_i q_i\log\frac{q_i}{p_i}.
$$

假设两种正确解法之间夹着一个错误解法，$p=(0.49,0.02,0.49)$。宽峰学生 $q_A=(0.33,0.34,0.33)$ 覆盖两种答案，但也经常落在中间。窄峰学生 $q_B=(0.97,0.02,0.01)$ 几乎放弃第二种正确解法。下表以自然对数计算，单位为 nat。

| 学生 | Forward KL | Reverse KL | 代价最大的行为 |
|---|---:|---:|---|
| $q_A$ | 0.331 | 0.702 | 学生常选教师极少选的中间项 |
| $q_B$ | 1.572 | 0.623 | 教师常选的右峰几乎得不到概率 |

下面让两个学生各自在同一组单高斯中寻找自己的最优解。蓝线表示教师，橙色虚线表示学生。用 $[-10,10]$ 上间距 0.125 的格点归一化，教师两峰标准差均为 1。枚举学生均值 $-4$ 到 4、步长 0.125，标准差 0.6 到 5、步长 0.1。默认峰距为 6，观察哪条曲线愿意在两峰之间分配概率。

<iframe src="images/modes.html" title="双峰教师与两类 KL 的最优拟合" style="width:100%;height:970px;border:0"></iframe>

把半峰距调小，两种拟合会靠近。再切换为能表达教师的双峰学生，两种最小值都回到零。模式覆盖与模式选择是容量受限时可能出现的倾向。另一种办法是取 $0<\beta<1$，引入混合分布 $m=\beta p+(1-\beta)q$，计算广义 Jensen–Shannon 散度

$$
D_{\rm JS}^{\beta}=\beta D_{\rm KL}(p\Vert m)+(1-\beta)D_{\rm KL}(q\Vert m).
$$

即使两个支持集分离，这个量也不超过 $-\beta\log\beta-(1-\beta)\log(1-\beta)$，因为 $m_i\ge\beta p_i$ 且 $m_i\ge(1-\beta)q_i$。有界性有助于理解极端失配时的数值行为，具体选哪个方向仍取决于允许学生漏掉什么、又希望避免它生成什么。
:::

## 从教师前缀到学生前缀

离线示范给学生看的是 `range(n)`。学生自己生成到 `range(1,` 时，已经无法把写出的 1 撤回。教师仍然可以在这个前缀后建议 `n + 1): print(i - 1)`。两段代码都能通过相同测试，分岔后的监督内容却不同。

![同一输出要求下的示范路径和学生恢复路径](images/prefix-fork.svg){#fig-prefix-fork}

GKD [[4]](#ref-4) 让学生先采样，再请教师对学生实际访问的前缀评分。若教师固定且二者词表相同，记教师、学生在前缀 $h$ 后的概率为 $p_T,p_S$。前向 KL 为 $\sum_v p_T(v|h)\log[p_T(v|h)/p_S(v|h)]$。教师熵对学生是常数，优化时可直接用软目标交叉熵。比较两个训练方案时，还要说明 $h$ 来自哪一方。

@fig-gkd 把摘要、翻译和数学推理并排放在一起。横轴是三个学生规模，绿色星号表示在线 GKD。右图的数学推理允许使用计算器，纵轴与左边的 ROUGE-2、中间的 BLEU 各不相同。看同一面板内同一规模的垂直差距，才能判断更换监督方式带来的收益。

![三个模型规模下的四种训练方法，Agarwal 等，图 1 [[4]](#ref-4)](images/gkd.svg){#fig-gkd}

分别测两种能力。第一组从空白程序开始，检查学生能否独立完成；第二组强制给定 `range(1,`，检查学生能否恢复。若只测第一组，学生即使学会了绕开错误前缀，也未必学会进入以后怎样修复。

### 测试反馈能否变成教师信号

SDPO [[5]](#ref-5) 让同一模型在看到额外反馈后重评原回答。例如 `n=5` 时程序输出 1 到 4，测试指出首项缺失。教师分支可以读取报错，学生分支只看到当时的前缀。把反馈直接拼进学生的原始输入，会改变测试时要解决的问题。

这种局部信号能否减少采样，要看相同生成预算下的学习曲线。@fig-accuracy 横轴为累计生成次数，纵轴为准确率。在 Qwen3-8B 的 LiveCodeBench v6 实验中 [[5]](#ref-5)，绿色 SDPO 曲线约在 5,000 次生成时接近蓝色 GRPO 在 20,000 次附近的成绩。阴影表示三个随机种子的标准差，灰线是外部模型参照。

![相同代码任务上的生成预算与准确率，Hübotter 等，图 1 [[5]](#ref-5)](images/accuracy.svg){#fig-accuracy width=70%}

::: {.callout-note collapse="true"}
### 进阶阅读：反馈、上下文与逐词信用

离线自蒸馏可以先让旧检查点生成多种答案，验证后把成功样本交给下一轮训练。这里的改进信息来自搜索与选择。若从完全相同的模型无偏采样，在相同条件下立刻学习，期望得分梯度 $\sum_y p_\theta(y)\nabla_\theta\log p_\theta(y)=\nabla_\theta 1=0$。只靠重复采样没有指明应往哪里改进。

@fig-self 让两条分支看到不同的信息。学生先答题，教师带着参考解法 $z$ 阅读学生已经写下的前缀。两条分支对下一词的判断可以不同，即使底层权重相同。On-Policy Self-Distillation（OPSD） [[6]](#ref-6) 利用这种条件差异。

![同一基础模型在普通上下文与特权上下文中的两次前向](images/self.png){#fig-self width=83%}

@fig-feedback 左边的环境只告诉模型答案得了多少分，右边还可以返回测试失败的具体原因。SDPO（Self-Distillation Policy Optimization） [[5]](#ref-5) 让看到反馈的模型重新评估刚才的回答。例如“期望 5 次循环，实际执行 6 次”能把教师注意力引向边界条件。

![标量奖励与可读反馈的区别，Hübotter 等，图 2 [[5]](#ref-5)](images/feedback.png){#fig-feedback}

再看 @fig-credit 的加号。上方同一条失败序列的各个已采样词共享负向信号。下方教师读过反馈后，对 `+` 的评价与对前面 `range` 的评价不同，还能指出这个位置有哪些更好的候选。这解释了在代码问题上，反馈文本为什么可能比单个通过标志更有用。

![循环上界错误的信用分配，Hübotter 等，图 9 [[5]](#ref-5)](images/credit.png){#fig-credit width=78%}
:::

::: {.callout-note collapse="true"}
### 进阶实现：在线 KL 的移位、掩码和单步耗时

学生先自回归生成，再把整条序列交给教师做一次因果前向。教师能并行给每个前缀打分，无须按学生走过的路线重新逐词生成。下面的 PyTorch 函数实现同词表、同模板、右填充条件下的局部前向 KL。`response` 标识要学习的目标词，包含有效结束符，排除提示、工具返回与填充。传入的 `ids` 已经由采样器生成。

```python
import torch
import torch.nn.functional as F

def token_kd(student, teacher, ids, attention, response, tau=1.0):
    if tau <= 0:
        raise ValueError("temperature must be positive")
    keep = response[:, 1:].bool() & attention[:, 1:].bool()
    keep = keep & attention[:, :-1].bool()
    if not keep.any():
        raise ValueError("no supervised next token")

    def scores(model):
        logits = model(input_ids=ids, attention_mask=attention,
                       use_cache=False).logits
        return F.log_softmax(logits[:, :-1][keep].float() / tau, dim=-1)

    with torch.no_grad():
        log_teacher = scores(teacher)
    log_student = scores(student)
    return tau**2 * F.kl_div(log_student, log_teacher,
                             log_target=True, reduction="batchmean")
```

调用前将独立教师设为 `eval()`。第 $t-1$ 行预测第 $t$ 个词，两个切片相差一位。布尔索引把有效位置展成 $[N_{\rm sup},V]$，此时 `batchmean` 的分母才是监督词数。若直接传入三维张量，分母会变成序列条数。可以先用同一个确定性模型跑两遍，检查 KL 接近零，再故意换掉一行预测检查掩码。这个教学实现会物化完整 Logits 和 FP32 临时量，大词表需要沿位置分块或在分片上归约。

@fig-timing [[5]](#ref-5) 把前面 SDPO 的样本效率换到时间维度。深色部分排除代码环境，加入教师评分等工作后单步时间增加 17.1%。浅色延伸到包含环境的总时间，两组都要等待执行，增幅缩小到 5.8%。判断达到同一准确率需要多久，还要乘以对应的训练步数，并核对每步生成数和回答长度。

![是否计入代码执行环境对单步耗时的影响，Hübotter 等，图 5 [[5]](#ref-5)](images/timing.svg){#fig-timing width=58%}
:::

## 多教师与跨模型迁移

### 一道读图编程题由谁打分

在 @fig-routing 中，数学与代码教师可以分别负责证明和实现。若题目要求“读图后编程求交点”，路由器还要决定谁能看到原图、谁来验证坐标、谁来检查程序。图中的四个教师是任务角色，选择学生时要为需要的模态接上相应编码器。这里的 Teacher Routing 选择监督来源，与 MoE 层内为某个 Token 选择 FFN 专家分属两个层次。

![专业教师通过任务选择、分布对齐与冲突处理共同指导学生](images/routing.png){#fig-routing width=82%}

把任务拆成「从图上读两个点，再写代码求交点」。视觉教师核对坐标，代码教师运行测试。若学生程序能通过真实坐标的测试，却无法通过自己读出的坐标，先纠正感知步骤。MiMo-V2-Flash [[7]](#ref-7) 的多教师配方见[训练流程](../01-PostTrainingFlow/section.qmd#fig-mopd)。

学生和教师的分词器不同，同一个 ID 可能代表不同字符串。先把双方的候选映射回可比的文本片段，或者退回到序列监督。跨分词器蒸馏 [[8]](#ref-8) 还需处理同一段文本对应不同切分的概率，不能按词表下标直接相减。

### 少步学生要近似哪一段生成过程

@fig-steps 的蓝色路径从噪声到样本走了八次，绿色路径只走两次。竖虚线标记共同时间点。即使每次调用的网络同样大，减少串行调用也能缩短关键路径。Progressive Distillation [[9]](#ref-9) 先教学生一步近似教师两步，再把学生作为下一轮教师，如此逐轮减半。

![多步教师与少步学生的生成端点](images/steps.png){#fig-steps}

对比同一组提示和种子下的生成质量、偏好与时延。八步压到两步意味着顺序求值次数减少四分之三，端到端时间还包含条件编码和解码。

## 生成、缓存与重算成本

下面单独把监督量固定为 $N=10^9$，词表大小按十进制取 $V=128000$。每个 BF16 分数 2 B，每个 Token ID 4 B。一行完整 Logits 就有 $128000\times2=256000$ B。只留 Top-$K$ 时，每个候选必须同时保留分数和索引。

$$
S_{\rm full}=2NV,\qquad S_K=6NK,\qquad S_{\rm seq}=4N.
$$

默认 $K=64$，三种数据分别为 256 TB、384 GB 和 4 GB。Top-64 相对全量缩小约 666.7 倍，但仍是单个序列 ID 的 96 倍。这里比较的是监督载荷，未计提示、位置索引、文件封装或额外归一化信息。实际使用稀疏分数还要保留能重建前缀的序列。

![三种监督载荷。10 亿有效监督位置，128,000 词表，BF16 分数、32 位 ID，容量采用十进制单位](images/cache-size.svg){#fig-cache-size}

完整 logits 可以重新调温并匹配整个分布。只留 Top-64 可在候选子集上重新归一化，若要恢复它们在原分布中的质量，还需额外保留归一化量。只存生成 ID 就只能复现选中的序列。

### 什么时候读取缓存比重新评分快

设每个监督位置的记录为 $b$ 字节，端到端有效带宽为 $B$ B/s，教师实际每秒能处理 $R$ 个监督位置，提示开销已摊入 $R$。不考虑流水重叠，读取一轮耗时 $Nb/B$，重算耗时 $N/R$。两者相等时 $B_*=bR$。这条边界也适用于跨设备传输，只要用实测有效带宽代替链路标称值。

下方保留 10 亿监督 Token、128K 词表与 Top-64 的工作点。默认每秒评分 10 万个位置、有效带宽 25 GB/s。全量读取约需 10,240 秒，重新评分约需 10,000 秒，等时带宽为 25.6 GB/s。Top-64 只需 15.36 秒，但监督信息也变了。第一幅曲线看 $K$ 如何改变容量，第二幅用对数纵轴观察带宽如何改变耗时。

<iframe src="images/cache.html" title="蒸馏数据存储、带宽与重算边界" style="width:100%;height:1150px;border:0"></iframe>

把教师切到 LLMSys-50B，完整缓存变为 496.64 TB，切到 LLMSys-500B-A40 则为 262.144 TB。评分速度保持不变是为了单独观察词表影响。切回教学例，若原始缓存尚未生成，离线方案还要先支付一次评分和写入。设写带宽为 $B_w$、读带宽为 $B_r$，独立建库后读 $E$ 轮，比每轮重算更快的条件为

$$
E\left(\frac1R-\frac{b}{B_r}\right)>\frac1R+\frac{b}{B_w}.
$$

括号若非正，再多轮次也无法抵销建库时间。若首轮训练顺便写出缓存，左边应按后续 $E-1$ 轮节省计算，右边只计写入。在线轨迹每轮变化，必须先确认命中的是相同上下文、模板、教师版本和温度，才能使用这笔复用收益。

## 总结与思考

如果学生总能写出标准答案，却不会从错误前缀恢复，先补充学生实际访问的前缀。如果学生和教师已经使用相同数据反复训练，再测带宽是否超过重算交点。在线采样每轮都变时，先检查能复用多少记录，才能决定是否值得建设缓存。

## 参考与引用

1. []{#ref-1}**原始论文** Kim、Rush，[Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)，EMNLP 2016，arXiv:1606.07947
2. []{#ref-2}**原始论文** Hinton、Vinyals、Dean，[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)，2015，arXiv:1503.02531
3. []{#ref-3}**技术报告** DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)，2025，arXiv:2501.12948
4. []{#ref-4}**原始论文** Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)，ICLR 2024，arXiv:2306.13649
5. []{#ref-5}**原始论文** Hübotter 等，[Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802)，2026，arXiv:2601.20802
6. []{#ref-6}**原始论文** Zhao 等，[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)，2026，arXiv:2601.18734
7. []{#ref-7}**技术报告** Xiaomi LLM-Core Team，[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)，2026，arXiv:2601.02780
8. []{#ref-8}**原始论文** Minixhofer、Ponti、Vulić，[Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching](https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html)，NeurIPS 2025
9. []{#ref-9}**原始论文** Salimans、Ho，[Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)，ICLR 2022，arXiv:2202.00512
