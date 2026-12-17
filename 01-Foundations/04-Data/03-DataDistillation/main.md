<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.3 数据合成与蒸馏 (DONE)

::: {.source-credit}
By ZOMI
:::

给 LLMSys-50B Dense 一份 GPU 编程手册，它可以从中学习“连续访存有助于合并内存事务”。部署后，用户给出 32 个线程的地址，要求算出跨越了几个内存扇区，模型却可能连起始地址是否对齐都没检查。同一份知识，读过一遍、解释给别人听、在一个新配置上算对，分别需要怎样的训练数据？

已有的 LLMSys-500B-A40 MoE 可以读手册、出题、给出解法。再配一个能枚举地址的程序，我们就有机会用低成本验算大量变体。更值得保留的是学生在哪些变体上犯错：如果它总是假设首地址对齐，下一批题就应当改变偏移量。用户日志告诉我们大家实际问什么；对学生失败题的诊断则决定哪些任务值得主动生成（@fig-feedback-cycles）。两条回路可以共享日志，但需要独立的评测来判断改进。

![用户驱动的数据积累与能力驱动的定向生成](images/feedback-cycles.png){#fig-feedback-cycles}

## 模型驱动的合成数据

先明确学生模型需要学习的能力，再决定教师的输入、监督形式与验证方法。一个 GPU 助手可以读懂“相邻线程访问相邻元素”，却在首地址发生偏移时算错。教材要讲清适用条件，问答要给出具体地址，工具轨迹还要示范如何计算并核对答案。@fig-knowledge-transfer 跟踪这条知识怎样进入训练集，又怎样从学生的失败中产生下一道题。教师与学生交换的是数据，因此可以使用不同的分词器、层数和前馈网络。

![GPU 编程助手从技术知识、指令和工具轨迹到失败反馈](images/knowledge-transfer.png){#fig-knowledge-transfer}

### 把一条知识改写成可以验证的任务

设 $x$ 为原始文档或种子任务，生成策略 $g$ 从中产生题目 $q=g(x)$，教师 $T$ 在给定题目和必要证据时采样答案 $y$。令 $V$ 读取题目、答案和可用证据，返回接受或拒绝，则一批样本可以写成

$$
q_i=g(x_i),\qquad y_i\sim P_T(\cdot\mid q_i,x_i),\qquad
\mathcal D_{\rm syn}=\{(q_i,y_i)\mid V(x_i,q_i,y_i)=1\}.
$$

$x_i$ 有时仅在数据生成阶段使用。专门训练闭卷解题时，学生输入可以只有 $q_i$，但题目本身必须包含解题所需的条件。数据增强可以只改变表述、保持原标签；生成新任务则可能改变标签，验证器也必须重新计算答案。蒸馏发生在学生用这些示范训练时。同一份问答既是合成数据，也可以是一次离线能力蒸馏的载体。

Phi-1 [[1]](#ref-1)  把筛选出的教材质量代码文本与合成教材、练习结合起来。对合成器来说，教材的价值在于可以安排先修概念、构造反例、控制练习梯度。以访存为教学例，教材段落先定义 warp、字宽与扇区；指令样本要求解释为什么跨步访问通常触及更多扇区；代码样本给出索引表达式；推理样本把字宽、步长、首地址都变成显式输入。后两类样本可以共享一个很小的答案生成器。

Phi-1 报告第 2.2 节给了一页真实合成教材。把其中的知识压缩成一句话，就是“方阵的行列式为零时，矩阵奇异”。教材解释能否求逆，再给出矩阵 $A=\left(\begin{smallmatrix}1&2\\2&4\end{smallmatrix}\right)$。读者可以先从第二行是第一行的两倍推断结果，再运行 `np.linalg.det(A) == 0` 核对。矩阵、代码示例和教学顺序来自报告；开头的一句话是对知识点的归纳，作者未公布与这一页逐句对应的原始代码文档。GPU 助手也需要这样的对照：固定线程数和字宽，只改变首地址，让同一个计算程序给出两个不同的答案。[Phi-1 原报告，第 6 页](https://arxiv.org/pdf/2306.11644#page=6)

~~~{.python .chapter-code}
def sectors(base, stride, lanes=32, word=4, sector=32):
    touched = set()
    for lane in range(lanes):
        start = base + lane * stride * word
        touched.update(range(start // sector, (start + word - 1) // sector + 1))
    return len(touched)

assert [sectors(0, 1), sectors(4, 1), sectors(0, 2)] == [4, 5, 8]
~~~

在这个简化的单次 warp 读取中，32 个线程各取 4 字节。对齐且连续的请求覆盖 128 字节；首地址平移 4 字节，最后一个线程进入第五个扇区。若题目问实际 DRAM 事务数，还缺少缓存命中、合并与硬件执行信息。把验证器能回答的问题写进题面，可以避免教师用一个精确的数字回答一个条件不足的问题。

### 指令分布从哪里来

Self-Instruct [[2]](#ref-2)  从一小组人工任务启动，用已有指令作示范，采样新指令，再生成输入与输出。过滤器剔除不可执行或过于相似的指令，剩余任务进入下一轮示范池。Evol-Instruct [[3]](#ref-3)  则以已有指令为起点，逐次引入约束、增加推理步骤或拓展主题。把“计算扇区数”改成“在只知道步长、未知对齐的情况下给出上下界”，解题所需的推理确实发生了变化。若只增加字数，题目的能力标签不应随之升级。

分类题可以先选类别标签，再生成符合标签的输入。Self-Instruct 借此主动覆盖稀有类别；开放式任务则先生成输入，再让教师回答。过滤后的新任务还会回到种子池，因此今天的过滤规则也会改变下一轮的题目分布（@fig-self-instruct-fig2）。

![种子任务池、类别判别与两条实例生成路径（[Wang 等，ACL 2023，图 2][source-1]，[[2]](#ref-2)）](images/self-instruct-fig2.png){#fig-self-instruct-fig2}

Persona Hub [[4]](#ref-4)  改变的是任务的观察角度。让编译器工程师、性能分析人员分别提问，可能得到索引合法性和事务效率两类任务。Magpie [[5]](#ref-5)  进一步利用对齐模型已经学到的对话格式：在 Llama 风格模板中，只提供用户角色的起始前缀（例如 Llama 3 的 `<|start_header_id|>user<|end_header_id|>` 及模板要求的换行），让模型续写到回合终止符，截取用户问题；再拼入 assistant 前缀生成回答。若第一次解码跨过回合边界，教师答案就可能混入学生的输入。生产端要按具体模型的控制 token 截断，分别保存两次生成的配置。

Magpie 论文用筑巢材料举例。第一次解码从用户角色处开始，模型自己提出问题；第二次把生成的问题写回上下文，再从助手角色处续写。两次采样得到的指令对可以直接保存，也可进一步过滤或构造偏好对（@fig-magpie-fig1）。

![Magpie 的两次解码及其数据产品（[Xu 等，Magpie，图 1][source-2]，[[5]](#ref-5)）](images/magpie-fig1.png){#fig-magpie-fig1}

用 GPU 问题把这两次调用完整展开。下面是 Llama 3 对话模板的教学实例，角色头后有两个换行符（`\n\n`）。第一次送入的全部文本在用户角色头后结束：

~~~text
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

~~~

设本次续写为“32 个线程各连续读 4 字节，首地址 4，扇区 32 字节，共触及几个扇区？”并生成终止符 `<|eot_id|>`。第二次送入的全部文本为：

~~~text
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

32 个线程各连续读 4 字节，首地址 4，扇区 32 字节，共触及几个扇区？<|eot_id|><|start_header_id|>assistant<|end_header_id|>

~~~

若续写为“访问字节 4 到 131，扇区编号 0 到 4，共 5 个。`<|eot_id|>`”，程序即可对照 `sectors(4, 1)`。入库时保留用户、助手两条消息，由学生自己的模板在训练时重新编码。

例如第一次采样得到“单层 GQA 的 KV cache 占多少字节？”，第二次得到 $2BLH_{\rm KV}d_hs$，其中 $B$ 是序列数，$L$ 是每条序列的缓存长度，$s$ 是每个元素的字节数。验证时要检查题面是否指定了 KV 头数，不能让教师擅自代入 query 头数。无种子生成减少了人工设计指令的负担，也让对话模板与教师既有偏好直接影响题目分布。外部文档、可执行例子和学生失败记录提供了三种不同的校准依据。

## 推理数据生成与能力蒸馏

一条推理示范包含问题、求解过程和最终答案。教师生成了足够长的过程，只说明它花了计算预算。要决定是否把这段过程交给学生，还需要分别回答三个问题：哪个版本的模型生成了它，什么证据支持保留它，学生能否从同等预算下的这些示范中获益。

### 从推理检查点到两条训练支路

DeepSeek-R1 [[6]](#ref-6)  先用少量高质量长推理示范对 DeepSeek-V3-Base 做冷启动 SFT。示范提供可读的解题格式和初始行为，随后面向推理的 RL 利用可判定的任务结果改善采样策略。完成这一轮 RL 后，推理检查点开始按题目批量生成多条轨迹，生产下一阶段的离线数据（@fig-r1-data）。理解这个时间顺序，才能区分最初启动 RL 所需的示范和 RL 之后收集的推理样本。

![DeepSeek-R1 的检查点、拒绝采样与两条 SFT 去向](images/r1-data.png){#fig-r1-data}

对有确定答案的任务，可以用规则判定；对更多类型的问题，报告也描述了把真实答案与生成结果交给 DeepSeek-V3 判断。经过正确性、可读性等筛选，约 60 万条推理数据与约 20 万条写作、事实问答等非推理数据汇合。DeepSeek 用这批数据微调基础模型，再做覆盖更多场景的 RL；另一支用整理后的约 80 万条数据对 Qwen、Llama 系列学生做 SFT。小模型能够复用已经筛选的数据，无须在每个学生上重走教师的 RL 过程。

原团队在报告 v2 的清单 5 中公开了一条数学 SFT 轨迹。`Question` 给定正实数 $a_k$ 之和为 17，问哪个正整数 $n$ 能使 $\sum_{k=1}^{n}\sqrt{(2k-1)^2+a_k^2}$ 的最小值为整数。`Response` 包含推理段和最终解答。这里可以独立验算：把每项看作向量 $(2k-1,a_k)$ 的长度，向量和为 $(n^2,17)$。各向量平行时取到最小值 $\sqrt{n^4+289}$。若它是整数 $m$，则 $(m-n^2)(m+n^2)=289$，取正因子对 $(1,289)$ 得 $m=145,n=12$；另一对 $(17,17)$ 对应 $n=0$。学生的监督字段是助手回复，验算器则能用这条独立的几何与整数约束确认终值。作者展示的是收录后的轨迹，未给出这道题被拒的所有候选。[DeepSeek-R1 v2，SFT 数据统计和清单 5](https://arxiv.org/html/2501.12948v2)

若要复现多候选的选择过程，可以检查 Hugging Face 的 OpenR1-Math-220k。这是另行采样的公开数据集。它公开了从 DeepSeek-R1 采样的回答 [[19]](#ref-19)，能够独立复现从候选到消息对的转换。训练集第 0 行的题目比较三种航程。把同一组船速与水速代入三种航程，是一个独立于文本格式的检查。[公开行及完整回答](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/viewer/default/train?row=0)

| 真实记录中的字段 | 第 0 行的内容及用途 |
|---|---|
| `uuid`、`problem` | `586fd646-76d6-5070-8c81-9993ab9d8559`。三次（上水、下水）里程依次为 (24, 28)、(30, 21)、(15, 42) km；第一趟比第二趟少半小时，比第三趟多半小时，求船速和水速 |
| `generations[0:2]` | 两份完整回答都给出静水船速 10、水速 4 km/h。上水速度 6、下水速度 14，三次用时分别为 6、6.5 和 5.5 小时 |
| `correctness_math_verify`、`correctness_count` | 自动匹配结果为 `[true, false]`，计数为 1。两个答案的物理含义一致，仅凭布尔值无法断定第二条为何匹配失败 |
| `messages` | 该行公开的训练对话使用第一条回答。复现脚本按完成标记和校验标记选中候选，再核对导出的助手文本与公开对话相同 |

对这条记录，学生输入只需题目，监督目标是被选中的完整助手回复。参考答案、匹配标记和候选编号留在审计记录，避免在训练输入中泄露答案。配套脚本 `labs/export_r1_row.py` 可直接从公开行生成这一条 SFT JSONL。

### 结果验证、过程验证与难度匹配

考虑一道编程题，要求在线性时间内求最长**连续**严格递增片段长度。候选 A 单遍扫描，遇到相等或下降就重置计数；B 枚举所有起点，结果正确但最坏需要二次时间；C 忘了处理空数组；D 记录每个递增片段的起点，与 A 实现不同。输入空数组可排除 C，长递增数组能放大 B 的运行代价。保留 A 与 D 可以覆盖两种思路，但同一实现的十次改写不应获得十倍权重。

最终结果验证（outcome verification）检查答案、测试或终态。过程验证（process verification）进一步检查中间断言，例如“重置后计数应为 1”，或把轨迹中的工具返回值同实际记录对齐。有限测试无法证明所有路径正确，一次计时也无法证明渐进复杂度。设正确候选先验占比为 $\pi$，验证器真阳性率为 $s$、假阳性率为 $f$，则接受率为 $\pi s+(1-\pi)f$，通过集中真正正确的比例为 $\pi s/[\pi s+(1-\pi)f]$。当困难题的 $\pi$ 很小时，即使 $f$ 没变，筛选后数据的错误率也可能显著升高。

设一批难题共有 10,000 条候选，教师答对 10%，验证器接受 95% 的正确答案，也接受 5% 的错误答案。筛选后有 950 条真阳性和 450 条假阳性，**Generation Yield** 为 $1{,}400/10{,}000=14.0\%$，**Label Precision** 仅为 $950/1{,}400=67.9\%$。在相同难度桶把误接受率降到 1%，误收就减至 90 条。部署前应按难度抽样复核通过与拒收的候选，避免用简单题占多数的总体精度决定困难题的阈值。

<iframe src="labs/synthesis-lab.html#quality" title="教师能力与验证器质量" style="width:100%;height:565px;border:0"></iframe>

黑点对应当前参数，三条曲线固定误接受率并扫描教师正确率。即使入库标签更准，删掉过多困难题也可能让学生失去练习机会。**Training Utility** 需要在固定学生初始权重、训练预算和独立评测集下，通过更换训练数据来测量。[独立操作质量实验](labs/synthesis-lab.html#quality)

OpenThoughts [[7]](#ref-7)  的实验把问题来源、同题重复采样、教师和筛选分别做了消融。[项目组公布的配方](https://www.openthoughts.ai/blog/ot3)用 QwQ-32B 生产约 120 万条数据，其中数学 85 万、代码 25 万、科学 10 万，占比约 70.8%、20.8%、8.3%。OpenThinker3-7B 在 AIME 2025、LiveCodeBench（2024-06 至 2025-01）和 GPQA Diamond 的公开结果分别为 53.3%、51.7%、53.7%。一个值得细读的对照是[论文 v1 附录表 18](https://arxiv.org/html/2506.04178v1)：同样用 16,000 条代码样本，按 LLM 生成的单测筛选后，学生在该表的 LiveCodeBench 得分为 36.0，随机取未筛选样本为 38.5。筛选会同时改变标签噪声和任务分布，下游表现需要单独测量。

在 v2 的配方消融里，作者改变训练数据后观察同一套学生评测。对科学问题精确去重，每题采 1、4、16 答，学生跨域平均分依次是 35.0、35.8、36.2。数学数据同取 31,600 条时，随机抽取为 41.6，GPT 验证为 40.0；保留全部 63,200 条得到 41.9，这组多用了训练数据。换教师也会改变结果：代码题由 QwQ-32B 出解为 44.2，换 DeepSeek-R1 为 42.3。这里的分数属于读了这些示范的学生。最终配方采用 QwQ-32B，省去额外的回答过滤。@fig-openthoughts-results 将这一组决策与最终数据配比放在一起。[OpenThoughts v2，表 6–8](https://arxiv.org/html/2506.04178v2#S4.SS4)

![OpenThoughts3 的训练配比、学生评测与教师、筛选和同题多解消融。¹ LiveCodeBench 使用 2024 年 6 月至 2025 年 1 月题集](images/openthoughts-results.svg){#fig-openthoughts-results}

筛题、去重、抽样之后，生成端实际只需处理约 7.5 万道题。每题采 16 答可以得到约 120 万问答对，但新答案增加的是解法的变化，不会扩大题目覆盖面（@fig-openthoughts-fig4）。

![OpenThoughts3 从题源筛选到同题多解的真实数据流（[Guha 等，OpenThoughts，v2 图 4][source-3]，[[7]](#ref-7)）](images/openthoughts-fig4.png){#fig-openthoughts-fig4}

实际训练集中可以找到两条逐字相同的题面。OpenThoughts3 的第 42 行与第 335 行都要求对列表 $x$ 做“对数递增”：长度 $m=0$ 时返回 1，$m=1$ 时返回 $x_1+1$，其余情况计算 $\log_m\sum_i m^{x_i}$。两条回答都由 QwQ-32B 生成。第 42 行给出 Python 函数，以双参数对数指定底数；第 335 行用 JavaScript 的 `reduce` 累加，再用自然对数换底。分别按 Python 和非严格模式 JavaScript 运行作者题面里的九个测试，两条都通过（绝对误差容限 $10^{-9}$），其中 `[]`、`[157]`、`[2,2]` 分别输出 1、158、3。若目标是教两种语言，可以都保留；若衡量题目覆盖，只应计一道。这次回放是本章的筛选示范，项目公开数据集本身收录了两条回答。[Python 回答，第 42 行](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/viewer/default/train?row=42)；[JavaScript 回答，第 335 行](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/viewer/default/train?row=335)

多教师融合可写成 $\mathcal D=\operatorname{Select}(\bigcup_j\mathcal D_{T_j})$。实际调度可先按能力和难度分桶，在小样本上测各教师的通过率、生成长度以及学生训练后的独立得分。一个教师也许很会做困难题，却惯用学生无法在上下文预算内复现的长解法。用学生当前通过率估计难度，在已经掌握的桶减少重复采样，在偶尔能做对的桶补不同解法，在几乎全错的桶先补先修任务。最终同题只保留一条还是多个互补解法，要在计算成本前决定。

### 多教师采样的覆盖与单位成本

设教师 $j$ 每题并行采 $K_j$ 条，单条成本 $c_j$ 包含本例计入的生成和验证费用，单条通过率为 $p_j$。先固定题目难度，假设候选之间独立，每题至多收录一条。题目没有产出的概率等于所有候选都失败的概率，故

$$
P_{\rm valid}=1-\prod_j(1-p_j)^{K_j},\quad
C_{\rm task}=\sum_j K_jc_j,\quad
C_{\rm valid}=\frac{C_{\rm task}}{P_{\rm valid}}.
$$

最后一个比值是大批同分布任务的总成本除以有产出的题数。若每条通过的候选都收录，期望条数变成 $\sum_jK_jp_j$；若教师都在同一类困难题上失败，应先在题目或难度桶内求覆盖率，再按任务权重取平均。直接把跨题平均通过率代进乘积通常会高估重复采样的收益。

算例中 A 对应 48 层 LLMSys-500B-A40 MoE，每层 MoE 从 256 个路由专家选 16 个，并使用共享专家；B 对应 64 层 LLMSys-50B Dense，其中 48 层 GDN、16 层 GQA。模型结构来自全书配置，通过率与成本是独立的教学输入。取 $(p_A,K_A,c_A)=(0.4,2,5)$，$(p_B,K_B,c_B)=(0.2,4,1)$，得到 $1-0.6^2\,0.8^4=85.2544\%$，每题成本为 14，每个通过任务平均花费 16.42 单位。下方三条曲线分别扫描 A、B 和固定 A 时追加 B 的覆盖率。

<iframe src="labs/synthesis-lab.html#cost" title="多教师采样覆盖与成本仿真" style="width:100%;height:725px;border:0"></iframe>

在控件中把 A 换成 Dense，可以把模型结构与调度策略分开考察。只计门控前馈网络的三个矩阵乘，以一次乘加计两次浮点运算，单 token 的 FFN 算量为 $6Lhd_{\rm ff}m$，其中 $m$ 为每层参与计算的专家数，Dense 取 1。两者隐藏宽度均为 6,144，MoE 取 $L=48,d_{\rm ff}=2176,m=17$，Dense 取 $L=64,d_{\rm ff}=30720,m=1$。切换会更新拓扑、算量和副本用卡数。通过率与抽象单次成本仍取控件输入，以便单独观察结构差异。注意力、路由通信、专家负载不均与输出长度都会影响实际单次成本。

把执行结构改为 B 先采四条，仅当四条全失败才调用 A。两阶段覆盖相同，期望成本却变为 $4+0.8^4\times10=8.096$，每个通过任务约 9.50 单位。这个节省要用等待第二批的尾延迟交换；如果两批之间有额外调度开销，其每题均摊值必须低于 $14-8.096=5.904$ 才仍然合算。实现时可以按教师与长度桶做 batch，分别统计排队、生成 token、环境执行和验证成本，再用实际计量替换 $c_j$。[独立操作算例](labs/synthesis-lab.html#cost)


从抽象成本换算到机器资源，需要分别计量预填充、逐 token 解码、验证和环境执行。只有换成同一单位（例如各服务的占用时长乘资源单价），以下四项才能相加：
$$
 C_{\rm total}=C_{\rm prefill}+C_{\rm decode}+C_{\rm verifier}+C_{\rm environment}.
$$

用每次乘加两 FLOPs 估算参数矩阵运算，粗略量级为 $2P_{\rm active}(L_{\rm in}+L_{\rm out})$。单独看十亿个输出 token，按 50B 和 40B 名义激活参数，Dense 和 MoE 分别约为 $1.0\times10^{20}$ 和 $8.0\times10^{19}$ FLOPs。这个速算式忽略首 token 的边界，且只对参与矩阵运算的权重有直接意义。Embedding 查表、注意力随序列长度增长的运算、GDN 状态更新及专家间通信都需要单独核算。MoE 的驻留权重、专家分布不均、跨卡传输以及小 batch 下的访存效率，可能抵消理论算量优势。

控件中的精算取自全书两份模型配置。每候选 128 个输入、64 个输出，预填充产生第一个输出，余下 63 步解码。在算量脚本覆盖的矩阵和注意力等运算内，Dense 预填充和解码分别约 12.13、6.19 TFLOPs，MoE 约 9.68、4.92 TFLOPs。GDN 的分块预填充核心、通信和非矩阵操作等未完整计入。算量有模型结构依据；吞吐、卡数和验证时间则是可替换的容量规划假设。

以每副本预填充 512 token/s、解码 32 token/s，Dense 占 4 卡、MoE 占 8 卡为例，一次生成占用副本 $128/512+63/32=2.21875$ 秒。若验证需 10 ms、环境另需 50 ms，全并行方案平均每个有产出的题消耗 $6\times64/0.852544\approx450$ 个输出 token、约 83.3 GPU·s；先 B 后 A 对应约 362 个和 58.7 GPU·s。验证器与环境的 CPU 服务时间单独记账。每条候选都有空闲副本、两阶段之间无排队时，级联约 41% 的题需等待第二轮，任务 P95 从约 2.28 秒变为 4.56 秒。固定 GPU·s 预算 $G$、题池大小 $N$，期望覆盖比例近似为 $P_{\rm valid}\min(1,G/(N\,\mathbb E[C_{\rm GPU/task}]))$。批内长度分化、缺卡等待和共享前缀缓存均会改变结果，上机时应以分阶段实测值替换这些假设。

## Agent 与专业技能数据生产

把要求从“解释一个函数”改成“在仓库里找到它、修复它、证明没有破坏已有行为”，教师就需要看到文件、测试结果和修改后的状态。此时生产系统交付两件资产：一个可以重置的任务环境，以及教师在其中求解的一段轨迹。前者可供不同版本的学生模型训练或评测，后者能直接用作监督示范。

### 从原始文档生成一族任务

Microsoft AgentInstruct [[8]](#ref-8)  把生成式教学分成内容转换、种子指令生成、指令优化三个工作流。原始文档可以先转成结构化知识、情境或代码片段，再围绕能力目标出题，最后迭代难度、生成答案并检查质量。其 2,500 万条合成数据用于 Mistral-7B 后训练，项目公开了百万条规模的子集。分工首先体现在输入和权限上。一个检查点可以分别充当出题者、求解者和评论者，只需为每个角色准备相应上下文与工具。若改用不同的模型，还要分别维护检查点、采样配置和调用成本；验证器应独立于两种调度方式。

![GPU 教学实例中的内容转换、指令生成与变体筛选](images/generative-teaching.png){#fig-generative-teaching}

例如从一份 MLIR 文档出发，内容转换先抽取操作数类型、结果类型及 Pass 的前置条件。任务设计者用这些字段生成“判断变换是否合法”“补齐类型转换”“定位哪一步破坏了形状约束”三类任务。优化者给合法样例加入动态维度，要求答案同时给出适用条件。教师生成候选 IR，执行者调用固定版本的解析器、验证器与 Pass；评论者可检查解释是否与诊断相符。只有运行了语义对照测试，才能进一步声称变换前后在测试输入上等价。把编译通过当作语义等价会给学生留下系统性错误标签。

AgentInstruct 论文给出的中间材料包括论证段落、会议记录和 API 列表。先抽取可依赖的事实，再按能力分类出题，最后围绕种子指令生成变体（@fig-agentinstruct-fig3）。在公开子集 [[20]](#ref-20) 中可以看到数据交付时的样子。`code_` 分片第 0 行的 `messages` 是 JSON 编码的字符串：解码后，system 消息为空，user 给出一段 CMake 查找 MyLib ≥ 2.0 的条件和缺失文件，请助手解释找到 2.1 版为何仍无法完成配置；assistant 分别讨论头文件、库和所需组件的查找路径。这条记录保存了最终问答。论文未给出该行每一次内部调用的日志，不能用最终答案倒推其生成历史。[AgentInstruct 公开记录](https://huggingface.co/datasets/microsoft/orca-agentinstruct-1M-v1/viewer/default/code_?row=0)

![AgentInstruct 三阶段之间实际传递的中间产物（[Mitra 等，AgentInstruct，图 3][source-4]，[[8]](#ref-8)）](images/agentinstruct-fig3.png){#fig-agentinstruct-fig3}

GPU 助手可以把三个阶段显式落盘。以下是本章的教学实例，可与论文中的通用流程对照（@fig-generative-teaching）。

| 阶段 | 交给下一步的数据 | 下一步怎样使用 |
|---|---|---|
| 内容转换 | `lanes=32, word=4, sector=32`，地址规则 `base + lane × stride × word` | 将线程编号、元素步长与字节地址分开，避免同一数值混用两种单位 |
| 生成种子指令 | 设 `base=0, stride=1`，问一次读取触及几个扇区，程序答案为 4 | 固定字宽与线程数，让变体只改变首地址 |
| 指令优化与求解 | 将 `base` 改为 4。沿用“总字节数除以扇区大小”会答 4；枚举编号 0 至 4 得 5 | 保存参数、候选和核验结果，给教师重新出题时可以指定“偏移导致多跨一个边界” |

这一分工还决定哪些中间结果可以缓存。相同文档的知识提取可供整族任务复用；变换前的 IR 与编译器版本确定后，基线运行可复用；改变输入形状后，对应的执行验证必须重跑。每份任务带上源文档、模板、变体与验证环境标识，才能在某个 Pass 更新后找到受影响的训练样本。

### 从可复现的失败生成修复轨迹

SWE-smith [[9]](#ref-9)  为代码仓库构造运行环境，合成能让已有测试失败的代码变更，再据此生产任务并采集 Agent 的修复轨迹。论文报告从 128 个仓库构造约 5 万个任务实例。一个有效实例至少需要固定仓库快照、依赖、失败条件和可重复的测试入口；“构造了任务”与“教师成功修复并留下示范”是两个不同计数。一次失败的测试既是教师下一步的观测，也是学生日后可以学习的定位依据（@fig-swe-trajectory）。

![从正常仓库构造任务，记录修复过程并回放验证](images/swe-trajectory.png){#fig-swe-trajectory}

SWE-agent 尝试安装仓库并运行测试，开发者据此编写 Dockerfile。多个任务可以共享同一镜像。程序化修改、模型生成、组合缺陷或映射 PR 得到的每个实例，则分别保存问题描述、引入缺陷的补丁与验证测试（@fig-swe-smith-fig2）。

![SWE-smith 构造执行环境与任务实例的四个环节（[Yang 等，SWE-smith，图 2][source-5]，[[9]](#ref-9)）](images/swe-smith-fig2.png){#fig-swe-smith-fig2}

公开任务表 [[21]](#ref-21) 将 `instance_id` 与 `repo`、`image_name`、`problem_statement`、`patch`、`FAIL_TO_PASS`、`PASS_TO_PASS` 绑定。前一组测试要求修复前失败、修复后通过，后一组用来发现回归。按 `instance_id` 连接轨迹表后，同一任务可以有多个模型、多个尝试。以工具轨迹分片的第 0 行为例，仓库是 `django-money`，实例为 `django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u`。表单禁用了金额字段，但控件分解已有金额时提前返回了空值。[原任务，第 33254 行](https://huggingface.co/datasets/SWE-bench/SWE-smith/viewer/default/train?row=33254)；[公开修复轨迹及工具观测](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/viewer/default/tool?row=0)

同一任务行的镜像名固定了仓库与提交，失败测试精确到一个 pytest 节点。以下为该行的三个完整字段：

~~~{.json .chapter-code}
{
  "repo": "swesmith/django-money__django-money.835c1ab8",
  "image_name": "jyangballin/swesmith.x86_64.django-money_1776_django-money.835c1ab8",
  "FAIL_TO_PASS": [
    "tests/test_form.py::TestDisabledField::test_validation"
  ]
}
~~~

在这个环境上，采集器按时间记录助手选择的工具、工具返回值和下一次操作。原轨迹可以还原如下过程。

| 轨迹中的事件 | 实际内容 |
|---|---|
| 初态和执行者 | 工作区 `/testbed`，教师 `claude-3-7-sonnet-20250219`，轨迹 ID 为实例 ID 加 `.8qa84d2e` |
| 复现与定位 | 教师写入测试脚本，用 `bash` 运行 `python reproduce_issue.py`。表单验证返回 `False`，查到 `MoneyWidget.decompress` 提前返回 |
| 修复动作 | `str_replace_editor` 修改 `djmoney/forms/widgets.py`，把 `return [None, self.default_currency]` 从方法首行移到非空分支之后 |
| 复测与终态 | 同一脚本观察到表单验证为 `True`，金额 42 USD 能还原为金额和币种。轨迹行记录 `resolved=true` |

任务表中的补丁用于构造缺陷，解题轨迹中的编辑用于修复缺陷，二者方向相反。上述轨迹行的 `patch` 栏为空，实际修改可以从工具调用的 `old_str` 与 `new_str` 还原。模型自述的测试结果、工具实际输出以及数据集的 `resolved` 标记应分别保存。这里引用的是项目公开执行记录。

取一个最小例子，原函数对非空列表计算算术平均值。任务生成器将除以长度改为乘以长度。对输入 $[2,3,4]$，测试从期望的 3 变成观测到的 27；对 $[-1,1]$，有缺陷的函数仍返回 0。后一个样例说明为何要先运行基线，再确认变更确实触发至少一个指定测试。教师读代码、运行测试、改回除法、复测，采集器在每一步写入动作和可见结果。

令 $\tau=(o_0,a_0,o_1,a_1,\ldots,a_{H-1},o_H)$，其中 $a_t$ 是教师选择的动作，$o_{t+1}$ 是动作执行后的可见观测，$H$ 为实际步数。验证器可在教师不可修改的独立测试环境中重放补丁，给出终态奖励 $R(\tau)$。SFT 取成功轨迹中的助手动作作为目标，把工具结果当上下文；RL 冷启动也可以使用这些示范。在线 RL 则从保存的初态重置环境，由当前策略选择动作，直到成功、超时或达到步数上限。若把教师运行时的旧观测填给采取不同动作的学生，就破坏了动作与反馈之间的因果关系。

### 从工具描述到可验证的任务空间

NeMo Gym v0.7.0 [[10]](#ref-10)  的 Workplace Assistant 教程给出了具体的接口边界。Data Designer 读工具 schema，生成需要多步操作的用户请求，模拟一条可能的求解路径，再用两级评判筛选任务，导出 Gym 可读的 JSONL。模拟轨迹在该教程中服务于任务质量检查，实际 rollout 要由 Agent 与环境重新交互。图中的 SFT 与 RL 两支展示如何复用这套设施；Nemotron 数据生产、Gym 环境与 NeMo RL 训练可以按不同需求组合。

![NeMo 工具定义、任务生成、环境交互和两种训练入口](images/nemo-training.png){#fig-nemo-training}

成功示范要保留模型实际看到的历史；在线训练则需要能重置的初态和可以反复调用的验证器（@fig-nemo-training）。验证可以检查调用，也可以检查状态。例如自建“改期并通知”环境时，类型合法的参数仍可能引用错误会议，需要核对终态中的会议 ID、时区、参会者以及通知次数。一次超时重试可能产生两次通知，只检查会议最终时间就会漏掉该副作用。

NVIDIA 仓库里的 Workplace Assistant [[22]](#ref-22)  把两者的接口写得很具体。下面是固定提交 `af13b43` 的 `data/example.jsonl` 第 0 行字段投影。原行还包含系统日期、用户邮件主题和 27 个可用工具的定义。Agent 先从邮箱环境识别哪封为最近的匹配邮件；只有验证器能读到 `ground_truth`。[完整任务行、环境与奖励实现](https://github.com/NVIDIA-NeMo/Gym/tree/af13b4390c717b296b66723fcd8bd22097eaf48f/resources_servers/workplace_assistant)

~~~{.json .chapter-code}
{
  "id": 0,
  "environment_name": "workplace_assistant",
  "category": "workplace_assistant_email",
  "ground_truth": [
    {
      "name": "email_reply_email",
      "arguments": "{\"email_id\": \"00000057\", \"body\": \"Thanks for the update - I will get back to you tomorrow.\"}"
    }
  ]
}
~~~

配置把 `simple_agent` 连接到 `policy_model` 与 `workplace_assistant` 资源服务，最多执行 6 步。该版本验证端从 `response.output` 提取 `function_call` 并和 `ground_truth` 比较，再清理会话。公开 rollout 文件中的另一条任务要求删除 CRM 中的 Casey Wilson：模型先查客户再以 ID `00000014` 删除，记录的奖励是 1；生成访问量柱状图的一条记录奖励为 0。成功轨迹可以作为 SFT 示范。在线 RL 只提供任务消息、工具和环境入口，让当前策略得到自己的工具结果，在终止时重新算奖励。

在本章的 GPU 环境中，这个接口可以完整回放。`reset` 复制本题参数、清空调用计数；`count_intervals` 合并各线程触及的扇区区间并返回数量，拒绝无效参数和重复调用；`submit` 用独立的字节地址枚举器验算最终答案。下表来自实际运行的 `gpu-b36-s1`，同一 `task_id` 贯穿三个导出文件。

| 记录 | 实际内容 | 可用作什么信号 |
|---|---|---|
| 初始观测 | 32 个线程各取 4 字节，首地址 36，元素步长 1，扇区 32 字节 | 用户输入；期望答案只保存在验证端 |
| 助手动作 | 调用 `count_intervals`，参数 `{"base":36,"stride":1,"lanes":32,"word":4,"sector":32}`，调用 ID 为 `c1` | 工具选择与参数是助手的监督目标 |
| 工具回执 | `role=tool, tool_call_id=c1, content="5"`。覆盖字节 36 至 163，触及编号 1 至 5 | 下一步的上下文，训练时屏蔽此消息的损失 |
| 终态与导出 | 助手答“共访问 5 个扇区。”，环境奖励为 1 | `sft.jsonl` 保留工具定义、用户、助手、工具、助手；`rl_tasks.jsonl` 只交付任务、初态、工具契约和验证入口 |

同一套参数可以交给不同教师反复求解。实验把任务生成和参考求解分开，候选通过核验后才进入训练池；能力诊断向生成器反馈失败类型，另设冻结数据决定是否发布（@fig-warp-experiment）。

![GPU 实验的任务、参考求解器、候选、数据集与下一轮生成](images/warp-experiment.png){#fig-warp-experiment}

这个实验用四种可检查的计数规则代替大模型采样。弱教师按紧凑字节数、假定对齐的跨度、实际地址跨度依次出解；当线程之间跨过完整空扇区时，三种近似都可能出错。强教师合并逐线程区间，验证器用另一种算法独立验算。对 `gpu-b36-s1`，前三条候选依次回答 4、4、5，程序只接受第三条。实验把每次尝试的教师、检查点、父任务、轮次和核验结果写入 JSONL，因此能在不重新调用教师的情况下比较筛选策略。

| 同一批 25 道题 | 教师调用 | 至少出现一次正确候选的题 | 导出条数 | 导出中正确条数 |
|---|---:|---:|---:|---:|
| A　单次生成，直接取首答 | 25 | 3 | 25 | 3 |
| B　每题三答，仍取首答 | 75 | 20 | 25 | 3 |
| C　同一批三答，验算后每题最多留一答 | 75 | 20 | 20 | 20 |
| D　逐条验算，通过即停，必要时换强教师 | 60 | 25 | 25 | 25 |

A、B 中程序只在选择之后审计，正确答案即使曾经出现也可能没有交付。D 每导出一条正确数据平均用 2.4 次规则求值；这一数字衡量教学工作负载。线上教师的 token、GPU 和环境成本要按上一节的口径另算。解压实验包后运行下列命令，即可从零生成数据并核对表格。[下载配置、源码和实验数据](labs/gpu-synthesis.zip)

~~~bash
python3 labs/run_synthesis.py --out /tmp/warp-run
diff labs/metrics.csv /tmp/warp-run/metrics.csv
~~~

生成任务还可以从三个方向扩展。只有 API 描述时，可用状态模拟器生成下一次观测，但要对“写后读”“取消后状态”等约束做一致性检查；有可执行 Skill 时，可从它依赖的文件、工具及成功条件反推任务，运行 Skill 校验；有学生诊断数据时，可围绕失败集中的状态转移生成新变体。Lee 等 [[11]](#ref-11) 用 LLM 模拟有状态 API，SKT [[12]](#ref-12) 从 Skill 构造可验证任务，Yang 等 [[13]](#ref-13) 则根据已暴露的能力缺口调整生成空间。模拟器出错时，增加 rollout 次数只会复制错误，因此模拟通过与真实环境回放通过应分别记录。

### 从专业软件到可执行任务

给出一句“把茶几移回沙发前”，系统可以生成一段 Blender Python（`bpy`）脚本，也可以看着视口拖动物体。前者需要 API 和代码，后者需要截图与键鼠动作。Agent 可以在两种接口间切换，执行后观察误差再修正。直接预测网格顶点和面则以几何结构为训练目标。仅凭交付的场景，无法推断模型接受过多少 Blender 专项训练。ViSculpt [[23]](#ref-23) 展示了已有模型在推理时分工操作 GUI 的路径。

**有指令，缺脚本。** BlenderLLM [[24]](#ref-24) 先由人编写 135 条种子指令，再用 Self-Instruct 扩展到约 5 万条。GPT-4o 生成脚本，Blender 执行后为每个成功生成的对象拍摄四个视角，GPT-4o 再对照指令判断结果。沿 @fig-blendnet 左半部读，程序能运行只是第一道筛选，一张能渲染的三脚椅仍可能违反“四条腿”的要求。

![从种子指令、执行验证到学生自改进。Du 等，BlenderLLM 图 2 [[24]](#ref-24)](images/blender-framework_v6.png){#fig-blendnet}

作者对 1 万条记录做人工交叉核验，报告与模型判断的一致率为 89.7%。一致率衡量两者判断相同的比例，无法排除共同漏检。最终 BlendNet [[25]](#ref-25) 含 2,000 条人工确认的样本和 6,000 条仅经模型验证的样本。首轮微调 Qwen2.5-Coder-7B-Instruct 用前 2,000 条。图右侧再由学生生成候选，经过筛选后训练下一轮。审计时应分开记录指令数、成功执行数和合格指令脚本对数。

### 从正确状态反向构造任务

对于可以保存和重置的工程，设合格状态为 $s^*$，扰动参数为 $\phi$，初态为 $s_0=T_\phi(s^*)$。让策略只看已产生的观察与动作，环境逐步更新，最后交给独立验证器。

$$
a_t\sim\pi_\theta(\cdot\mid o_{\le t},a_{<t}),\qquad
s_{t+1}=\mathcal E(s_t,a_t),\qquad r=V(s_T,s^*,g).
$$

同一个目标可以派生许多初态。入库前做四项对照：用合法动作回放逆变换检验**可解性**；比较初态和目标在允许视角里的差异检验**可观测性**；分别提交未修改文件与正确结果检验**可验证性**；用采样进程的权限核查挂载目录、历史记录和对象元数据，检验**隔离性**。尤其要清除副本里的撤销记录和直接编码目标位置的自定义属性。

**有成品，缺过程。** BlenderFORGE [[26]](#ref-26) 从完成的场景中选择可编辑属性，对物体摆放、形状键、照明或材质施加扰动。@fig-forge-pairs 中相机对齐和可见性筛选决定了任务是否有足够证据。若变化完全被沙发遮住，即使能精确计算几何误差，也应补视角或剔除任务。

![从资产清理到初态与目标图配对。Guo 等，BlenderFORGE 图 3 [[26]](#ref-26)](images/blender-data_pipeline.png){#fig-forge-pairs}

以第 4.2 节的教学记录为例，目标茶几的世界坐标为 $(0,0,0.006)$ m，程序沿 $x$ 轴移动 0.8 m。验收器保管原始工程和扰动参数，工作区只挂载扰动副本与参考图。先用逆变换检查任务可解，再用原样提交检查初态确实不合格。按源场景划分训练集和测试集后再生成变体，避免同一个客厅换个偏移量就进入测试集。

相同构造可以用于工作簿：清空公式后要求恢复计算，验收时更换输入，排除直接填入旧数值的解法。代码仓库可以注入缺陷，再运行隐藏测试。三者都能从终态构造验收依据，原作者当时的操作顺序仍然未知。

### 从环境交互到训练轨迹

沙箱每轮加载同一快照，记录策略看到的视图、选择的对象、执行参数、异常和更新后的视图。若茶几挂在旋转过的父对象下，局部轴上的负向平移可能让它离目标更远。保留第一次误移、重新查询世界变换和第二次修正，学生才能学到什么观察值得撤销。@fig-forge-turns 中绿色与蓝色表示进展，橙色与红色标出退步，末轮仍有局部残差。

![多轮编辑中的进展与退步。Guo 等，BlenderFORGE 图 4 [[26]](#ref-26)](images/blender-qualitative_results.png){#fig-forge-turns}

成功轨迹可以提供 SFT 示范，在线 RL 则从当前策略重新采样。@fig-forge-ablation 对照 Qwen3-VL-8B-Thinking 在物体摆放任务上的六种训练配置，每行评测 200 个样本。SR@0.5 按论文的归一化 P-Chamfer 距离阈值统计，0.5 是归一化阈值，不能读成 0.5 米。

按论文公式（4），令 $s_s,s_m,s_g$ 分别表示初始、编辑后和目标场景。对初始距离大于零的摆放任务，记 $d$ 为论文使用的 P-Chamfer 距离，则

$$
\mathrm{SR}@\tau=\Pr\left[\frac{d(s_m,s_g)}{d(s_s,s_g)}\leq\tau\right].
$$

例如距离从 0.8 降到 0.3，残差比为 0.375，达到 0.5 的要求，未达到更严格的 0.3。两个任务即使残差比相同，剩余绝对偏差也可能相差十倍。第 4.5 节交付家具时还要按实际尺寸验收。

![物体摆放的阈值成功率与平均交互轮数，按 BlenderFORGE 表 2 重绘 [[26]](#ref-26)](images/placement-results.png){#fig-forge-ablation}

仅做 RL 时有 17 次通过，轨迹 SFT 有 48 次。轨迹 SFT 后再做 RL 降到 42 次，加入通用 SFT 后再做 RL 则达到 72 次。后者相比两种 SFT 合用多通过 21 次，平均轮数也从 5.76 增至 6.49。单看这六行，不能断定任意任务上增加 RL 都有益，也不能把 6 次的差距直接当作显著退化。

图中右侧的编号与左侧配置逐行对应。将阈值从 0.5 收紧到 0.1，完整训练流程的成功率从 36% 降到 8.5%，200 次里仅 17 次通过。轨迹加通用 SFT 在严格阈值下通过 13 次。两者只差 4 次，同时完整流程平均多用 0.73 轮。对精度要求高的交付任务，应先固定验收阈值，再比较每次成功消耗的轮数和算力。

### 一条合格轨迹的成本

把模型生成、环境初始化与执行、渲染、验证和存储折为同一货币单位，单次成本为五项之和。长期每条合格轨迹的成本为总支出除以合格数。在稳定分布、通过率 $p_{\rm valid}>0$ 时，这个比值趋于 $\mathbb E[C_{\rm attempt}]/p_{\rm valid}$。分子要计入失败尝试，分母按最终能入库的轨迹计数。

把尝试拆成四个独立资源池。每轮输入 $I$、输出 $O$ 个 Token，推理耗时按 $m=k(I/4096+O/1024)$ GPU·s 估算，三档教师的假设系数 $k$ 分别为 0.5、1、2。设每轮渲染 $v$ 个边长为 $L$ 的方形视图，耗时 $b=0.25v(L/512)^2$ GPU·s。交互 $r$ 轮后，单次 GPU 忙时为 $r(m+b)$。所有参数均为教学假设，实际部署需用目标硬件的测量值替换。

若有 $M$ 张推理卡、$R$ 张渲染卡、$E$ 个环境实例和 $W$ 个验证 Worker，环境每次初始化 1 秒、每轮执行 0.2 秒，末轮验证用 $0.4+0.1v$ 秒。在任务充分并发、等待推理时可释放执行资源、各池独立且存储充足的条件下，有效吞吐上限为

$$
Q_{\rm valid}=p_{\rm valid}\min\left(\frac M{rm},\frac E{1+0.2r},
\frac R{rb},\frac W{0.4+0.1v}\right).
$$

下面横轴为通过率，纵轴为每条合格轨迹的 GPU 忙时，均取对数。吞吐读数另外计入环境和验证等待。假设每张 512 像素边长的截图压缩后为 0.2 MB，大小随像素数增长，保留所有成功截图和指定比例的失败截图。

<iframe src="labs/trajectory-cost.html" title="合格轨迹的 GPU 成本" style="width:100%;height:560px;border:0"></iframe>

默认每次 10 GPU·s。要交付一万条，若通过率依次为 1%、5%、20%、50%，期望尝试数分别为 100 万、20 万、5 万、2 万，约需 2,778、556、139、56 GPU·h。若增加视角使单次成本提高 40%，通过率需从 20% 提高到超过 28% 才能节省 GPU 时间。这个门槛没有计入 CPU、存储和人工复核。

默认推理和渲染各能处理 0.8 次/秒，两边同时受限。只把推理卡从 4 张增加到 8 张，渲染仍卡在 0.8 次/秒。通过率为 20% 时每秒交付 0.16 条，百万条约需 72.34 天。若失败截图保留 10%，每条尝试保存 20 张图，累计约 5.6 TB。把失败保留率降为零能省下 1.6 TB，同时也会失去检查失败过程的画面。

## 多模态与物理世界数据合成

文本任务里，答案往往可以单独核对。给出两张各自合理的图像，却未必能构成一个编辑样本；每一帧驾驶画面都很清晰，也未必能与同一时刻的点云对齐。跨模态数据生产需要把“哪些量允许改变、哪些量必须保持”写进样本结构和验证器。

### 图像编辑中的成对监督

InstructPix2Pix [[14]](#ref-14)  先用 GPT-3 根据原始描述生成编辑指令和目标描述，再用 Stable Diffusion 与 Prompt-to-Prompt 产生有对应关系的图像对，筛选后构造超过 45 万个编辑样本。写成数据集就是 $\mathcal D_{\rm edit}=\{(I_{\rm src},c,I_{\rm target})\}$。其中 $c$ 是自然语言编辑指令；学生看到的是源图和指令，用于控制生成的两条描述可以另外保存。

![编辑三元组与论文中的四组训练样本（示例图取自 Brooks 等，图 2(c)，CC BY 4.0）](images/paired-edit.png){#fig-paired-edit}

@fig-paired-edit 收录了作者展示的四组训练图对。把汽车改为粉色，车的位置和轮廓应尽量保持；把坐骑换成龙，允许主体形状变化，骑手与背景仍应对应。原始和目标描述分别控制图像生成，编辑指令单独进入训练样本。共享初始噪声并通过 Prompt-to-Prompt 控制对应词的注意力，可以减少机位和布局的漂移。[论文图 2(c)，训练数据实例](https://arxiv.org/pdf/2211.09800v2#page=3)

Brooks 等把“女孩骑马”和“女孩骑龙”交给同一个生成器做对照（@fig-instructpix2pix-fig3）。独立生成时，坐骑换了，女孩的姿势、服装和背景也一起改变；加入注意力控制后，女孩仍在接近原来的位置，编辑主要落在坐骑上。两组都符合文字描述，只有把前后图放回同一训练样本，才能看出学生会被要求同时学习多少无关变化。

![同一对描述在启用和关闭 Prompt-to-Prompt 时得到的图像对（[Brooks 等，InstructPix2Pix，图 3][source-6]，[[14]](#ref-14)）](images/instructpix2pix-fig3.png){#fig-instructpix2pix-fig3}

一种筛选量是图像变化向量与描述变化向量的余弦相似度，即比较 $e_I(I_{\rm target})-e_I(I_{\rm src})$ 与 $e_T(d_{\rm target})-e_T(d_{\rm src})$ 的方向。只检查目标图符合“下雪”会放过完全换景的样本，只检查两图相似又会放过几乎没有编辑的样本。把方向分数与单图语义、图对相似度结合，才同时约束编辑幅度和无关区域的漂移。

### 三维资产与程序化场景

场景生成要先固定哪些属性可以变。对同一把椅子换灯光，几何和相机应保持一致；移动椅子时，遮挡和阴影则可能随之改变。保存资产摘要、随机种子、修改前后的属性和相机矩阵，才能区分需要保持的区域和允许变化的区域。

批量生成时先对少量场景试跑。材质引用丢失会让不同木纹渲染成同一种表面，物体落在画面外则使正确编辑没有可见反馈。分别统计加载成功、差异可见和满足约束的比例，才能定位损失发生在哪一步。

### 世界模型中的条件与观测对齐

Cosmos-Drive-Dreams [[15]](#ref-15)  以真实场景、地图、运动轨迹及环境条件约束驾驶视频生成。一个路口可以出现晴天、雨天或夜间等变体，同时保留道路几何与车辆运动条件。[公开数据卡](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)把 5,843 个源片段各分为两段，每段生成七种条件变体，共 $5{,}843\times2\times7=81{,}802$ 个合成视频。按源片段划分训练与测试，可以避免同一路口的近重复变体跨集合。

![Cosmos 驾驶场景的条件、配对资产与下游任务](images/cosmos-conditions.png){#fig-cosmos-conditions}

摄像头视频是这一生成任务的输出，LiDAR 与场景几何则是需要配对或核对的资产（@fig-cosmos-conditions）。项目支持多视角生成；上述 81,802 条公开合成视频的统计对应前视视频。LiDAR、HDMap 等可以作为控制信号或配对标注，不能从这张示意图推断每种传感器都由视频模型重新生成。设三维点为 $X$，已知时刻 $t$ 的相机内参 $K$ 与外参 $[R_t|b_t]$，可检查其投影 $\tilde u\sim K[R_t|b_t]\tilde X$ 是否落在对应目标区域。时间戳错一帧会把运动误差表现成几何误差，验证前必须先统一坐标系和时钟。

固定 HDMap 布局，再改变天气或街景提示，可以检查生成结果是否服从控制条件。视频还多一项跨帧约束：自车向前行驶时，斑马线与建筑应随视点连续移动。Cosmos 用同一路口的多条件序列呈现了这两种要求（@fig-cosmos-drive-fig5）。

![固定布局随时间生成雨天、街区起火和樱花场景（[Ren 等，Cosmos-Drive-Dreams，图 5][source-7]，[[15]](#ref-15)）](images/cosmos-drive-fig5.png){#fig-cosmos-drive-fig5}

生成端能制造一种罕见外观，验证端还要决定这段画面能否继续承担原有标签。@fig-cosmos-drive-fig13 是作者公布的拒收样例。车辆周围的重影与大面积模糊使画面很难用来检查原车道线或目标框是否仍与像素对齐。原图给出拒收集合，未对每个格子公布单独的拒收分数。

![Cosmos 在合成 Waymo 数据中拒收的样例（[Ren 等，Cosmos-Drive-Dreams，图 13][source-8]，[[15]](#ref-15)）](images/cosmos-drive-fig13.png){#fig-cosmos-drive-fig13}

这一原则在其他模态也有具体的监督字段。视频要保留帧序号、运动条件与跨帧主体 ID；语音合成要保留文本、说话人条件及音素或词级时间边界；音乐编辑要保留节拍、和声或段落条件并检查非编辑段；具身任务则记录观察、动作、控制周期、接触状态和成功条件。对于“机械臂抓起物体”，视觉上物体升高还不足以充当动作标签，仿真器中的夹爪状态、物体位姿变化和对应控制时刻共同决定这段数据能教给策略什么。

本节关注的是不同生成模型如何交接描述、控制条件和监督目标。多模态数据的采集、标注、对齐、质量评价与组织由 4.4《多模态数据》展开。

## 数据飞轮与持续数据生产

一条通过验证的轨迹解决了本轮的收录问题。上线后，数据生产者还要知道哪些能力值得继续生成、哪些历史能力可能在回归，以及新学生能否接管某个线上节点。闭环里的评估同时承担两项职责：诊断评估向生成器提供方向，发布评估对候选模型给出独立判断。

### 节点级蒸馏与模型替换

NVIDIA Data Flywheel Blueprint [[16]](#ref-16)  从交互记录构造训练与评估数据，用较小模型承接某类工具调用。公开演示用合成用户请求模拟流量，SFT-LoRA 微调的 Llama-3.2-1B 达到原 Llama-3.3-70B 工具调用准确率的约 98%。这是相对于基线的比值；若基线准确率为 $a$，该口径对应约 $0.98a$。它不足以预测替换所有节点后的端到端成功率。

![三节点 Agent 在工具选择处实施局部蒸馏的教学拓扑](images/node-distillation.png){#fig-node-distillation}

若只替换工具选择节点，上下游可以继续使用原模型（@fig-node-distillation）。采集这一节点时要保留上游任务理解结果、候选工具 schema、相关对话，以及输出的工具名、参数和执行回执。同一句请求在不同工具集合下可能对应不同动作。节点准确率过门槛后还要回放整条调用链，因为重试或转交大模型会改变整体成本。

NVIDIA 的应用先把交互写入 Elasticsearch，再由 Flywheel Server 调用 NeMo 服务，分别评估小模型的零样本、上下文示例和定制版本（@fig-nvidia-flywheel-architecture）。官方演示报告 1B 模型用 1 张 GPU，70B 基线用 2 张；98% 是相对准确率。要复算每次请求节省多少钱，还需知道吞吐、硬件和实际占用时长。原文没有给出足以还原该节点定制前后全部绝对准确率的数据。

![Data Flywheel Blueprint 的日志入口、两条评估路径与报告出口（[NVIDIA，Data Flywheel Blueprint 官方架构图][source-9]，[[16]](#ref-16)）](images/nvidia-flywheel-architecture.png){#fig-nvidia-flywheel-architecture}

在官方评估报告中，`base-eval`、`icl-eval`、`customized-eval` 标记三种实验；`function_name_and_args_accuracy` 检查函数名与参数，`tool_calling_correctness` 记录调用正确性。比较候选时应同时保存 workload、测试集版本、模型检查点和适配器版本，才能把一次分数变化归因于具体改动。

以工具选择这一跳为例，日志里的 `client_id`、`workload_id` 标识应用和节点，`request.messages` 与 `request.tools` 记录当时可见的上下文，`response.choices[0].message` 保存助手选择的工具。网关若能采集 `usage`、延迟与工具执行结果，应按同一调用关联。对前面的 GPU 轨迹，实验写出 `workload_id=gpu.tool_choice`、`trace_id=gpu-b36-s1`；通过终态校验后，把用户问题、工具定义与那条带 `c1` 的助手消息投影成 `node_sft.jsonl`。训练目标到工具调用为止。把工具稍后才返回的 5 放进节点输入，会让离线评估失真。

替换的经济门槛可以直接写成每次请求的期望费用。设小模型一次调用费用为 $c_s$，回退大模型的比率为 $r$，大模型一次为 $c_b$，重试与额外验证平均为 $c_v$，定制和评估费用在预计服务的 $M$ 次请求上摊销。只有 $c_s+r c_b+c_v+C_{\rm train+eval}/M<c_b$，替换才节省预算。发布时还应同时检查工具名和参数正确率、端到端成功率、P95 延迟与旧任务回归。按节点保留旧路由和检查点，才能在任一门槛失守时单独回退。

沿用 Blueprint 的日志和候选评估机制，本章另加一个从失败生成新题的教学扩展。先按会话和任务来源划分日志，留出独立发布集；再从能力诊断数据集按失败原因聚类，例如工具名正确但日期参数缺失；从失败簇生成具有新实体和约束的任务；由教师或 Agent 执行；由环境和验证器筛选、去重并登记来源；最后训练候选学生，对照旧版本比较新任务与历史任务。端云协同也可沿用这条路径：端侧记录可复现的失败条件，云端围绕条件扩展任务，再将经过独立评估的节点模型发布到端侧。

下面的调度伪代码把三种常被混用的数据分开：诊断任务决定生成方向，历史训练集决定学生看到什么，冻结评估集决定能否发布。若候选未达到门槛，线上版本继续产生诊断记录，本轮样本仍可按版本重新审查。

~~~{.python .chapter-code}
for round_id in range(rounds):
    gaps = cluster_failures(collect_traces(active_student, diagnostic_tasks))
    tasks = synthesize(gaps, difficulty=estimate_difficulty(gaps))
    candidates = teacher_pool.rollout(tasks, environment=env_snapshot)
    accepted = verify_and_deduplicate(candidates, verifier_version)
    history = append_version(history, accepted, round_id)
    candidate = train(active_student, sample_mixture(history, real_anchor))
    if passes_release_gate(candidate, active_student, frozen_eval):
        active_student = publish(candidate)
~~~

一条样本的来源记录至少应能回答“来自哪个请求簇，谁用哪版工具产生了它，谁按什么条件接受”。实践中可把父任务 ID、教师检查点、提示模板、环境快照、采样种子、验证器版本、结果摘要与数据划分写入 manifest。以父任务与变体标识做去重键，以实际内容和配置标识运行版本。这样重试失败作业不会增加同一成功样本的权重，验证规则改变时也能定位需要重新检查的分片。发布集只用于门槛判断；将其中的错题直接交给生成器，会把评估反馈变成训练泄漏。

在实验 E 里，学生是可以训练的有限规则选择器。它在四条计数规则中选择与监督标签不符次数最少的一条，同分时优先选较简单的规则。第一轮 12 条对齐训练样本使它选中 `aligned-span`。在独立诊断集的 10 题中错了 5 题：低估计数时标记为遗漏扇区边界，高估时标记为把空隙也计入。按错误涉及的步长 1、2、12，生成器换用首地址 36、40，各出一道新题，得到 6 条经过独立验证的标签。这些题的答案与首轮样本一起重新拟合学生，得到 `merge`。

训练、诊断、发布和历史回归使用不同的绝对首地址。冻结发布集使用 12、20、28，各配五种步长，改进前后分别答对 4/15 和 15/15；另有 4 道历史能力探针，无新增回归。脚本以“发布错误数减少且历史无新增错误”为门槛，将本轮选择、上一版回退规则、数据版本 `warp-r2` 写入 `rounds.json`。规则空间预先包含精确解，所以这个小实验能够检验失败回流、监督拟合和发布隔离；语言模型能否从同一批样本中学会地址推理，仍须实际微调并独立评测。

### 自主探索与课程演化

当普通标注者很难写出更好的完整解法，专家仍可提供约束和反例。把开发日志中的失败按对象穿插、坐标系混淆、材质断链分桶。对坐标错误，先固定视角只改变父级旋转，再逐步加入同名对象和遮挡。每轮只增一个因素，比较当前策略与旧版本在相同初态上的恢复率。

可以让出题策略提出扰动，让解题策略探索多条路径。先用已知可行解排除无解题，再优先采集有成有败的任务。若策略靠移动相机提高图像相似度，就冻结验收相机并检查对象变换。每轮保存出题器、策略、验证器版本与被拒原因，保留固定比例的真实任务和低频资产，由专家抽查高奖励样本。这样才有机会发现出题器和解题器共同偏向少数容易得分的场景。

下面用两轮独立开发任务说明如何调整采样。表中数值为教学假设，各桶使用相同的来源划分、任务预算和验收器。成功率的变化需要在同一批配对任务上测量。

|任务桶|初始|更新后|下一步|
|---|---:|---:|---|
|单对象平移|85%|98%|减少重复，保留回归样本|
|多对象布局|35%|68%|增加物体数和相邻约束|
|父级坐标变换|12%|39%|采集纠正方向的轨迹|
|遮挡编辑|8%|21%|加入额外可查询视角|
|材质修改|2%|5%|专家排查接口与依赖，补短示范|

设每个桶的近期提升为 $\Delta p_j$，当前成功率为 $p_j$，每次尝试成本为 $c_j$。一种试验性分配规则是先留 20% 预算均分给五个桶，其余按 $(1-p_j)\max(0,\Delta p_j)/c_j$ 归一化分配。若成本相同，父级变换得分为 $0.61\times0.27=0.1647$，材质仅为 $0.95\times0.03=0.0285$。后者失败多，继续盲采的收益却可能很低。若全部得分为零，退回均分并审查奖励。该规则用近期进展估计探索价值，容易受小样本波动影响，应同时保留均匀采样对照和按家族分层的回归检查。

### 历史保留与长尾覆盖

递归生成可能损失低频事件。即使某类题仍有概率被采出，有限批次中也可能一条都没有；下一代若只见到这个批次，恢复该类题的机会会更少。Shumailov 等 [[17]](#ref-17) 研究了递归训练中的分布退化。Kazdan 等 [[18]](#ref-18) 进一步比较全量替换、累积及有限训练预算等条件，在所研究设置下发现保留原始与历代合成数据可以抑制一部分退化。全量替换会移走此前的记录，累积策略允许学生继续抽到旧样本（@fig-history-update）。保存历史与训练时给历史多少采样权重，是两个独立决定。

![逐代替换与累积训练池中的历史数据](images/history-update.png){#fig-history-update}

@fig-collapse-or-thrive-fig3 给出了可以和后面教学递推对照的真实实验。横轴是模型拟合轮次，纵轴是测试集交叉熵，颜色区分 Gemma 2 的三个规模。在 HelpSteer 2 上，左侧每轮替换历史数据，测试交叉熵随轮次升高；右侧在训练池中累积真实与合成数据，曲线要平稳得多。这个实验测量模型预测的损失，接下来的仿真则直接跟踪尾部样本在训练池中的占比。

![Gemma 2 在 HelpSteer 2 上递归微调时的测试交叉熵（[Kazdan 等，ICML 2025，图 3][source-10]，[[18]](#ref-18)）](images/collapse-or-thrive-fig3.png){#fig-collapse-or-thrive-fig3}

设真实分布中某类尾部任务占比为 $p_0$。在教学模型里，若当前训练池占比为 $p_t$，教师下一批生成占比为 $\rho p_t$，$0\le\rho\le1$。每轮全部替换时有 $p_t=\rho^t p_0$。若每轮按比例 $\alpha$ 混入具有原始分布的真实数据，递推式与解为

$$
p_{t+1}=\alpha p_0+(1-\alpha)\rho p_t,\qquad
p_t=p_*+q^t(p_0-p_*),\quad
q=(1-\alpha)\rho,\quad p_*=\frac{\alpha p_0}{1-q}\quad(q<1).
$$

固定点来自令 $p_{t+1}=p_t$；每轮与固定点的差再乘一次 $q$，便得到上式。取 $p_0=5\%$、$\rho=0.8$、$\alpha=0.2$，20 轮后纯替换为 0.058%，固定比例混合为 2.778%。第三条曲线改为保留全部历史：初始有一批，每轮追加一批等量合成样本、训练按池中记录均匀抽样。第 $t$ 轮后有 $t+1$ 批，因此 $p_{t+1}=[(t+1)p_t+\rho p_t]/(t+2)$，第 20 轮为 2.909%。这条曲线会继续下降；固定比例注入则有持续的外部来源。累积消耗更多存储，也改变了训练时抽到旧版本的概率。

<iframe src="labs/synthesis-lab.html#tail" title="递归生成与历史保留仿真" style="width:100%;height:460px;border:0"></iframe>

把保留系数调到 100%，三条曲线都会保持初始占比；把注入比例调到零，固定混合曲线与替换曲线重合。这些量描述训练池的组成，学生在长尾任务上是否真的进步，需要另外抽取独立任务测量。算例使用期望占比，实际每批只有 $N$ 条时，尾部期望占比为 $p$ 并不保证它出现；独立采样下整批缺失的概率为 $(1-p)^N$。这也是按稀有能力单列诊断、保留真实样本并引入环境反馈的理由。[独立操作算例](labs/synthesis-lab.html#tail)

## 总结与思考

回到开头的访存题，真正适合交给学生的样本包括明确的地址条件、教师的求解过程和独立验算结果。扩展到 Agent 时，验算需要可重置环境；扩展到驾驶视频时，验算需要能与画面对齐的几何和时间条件。生成系统每增加一层自由度，都要找到相应的外部约束。工程上可以先用每个通过任务的成本决定如何采样，再用独立评测决定是否训练、保留或替换某个节点。两次判断之间保存下来的来源、失败与验证记录，才让下一轮有依据地改进。专业任务最初可以依靠专家定义验收和教师提供示范。等常见场景已经饱和，再从开发失败中挑出可重放的错误，扰动新资产，用独立验证器筛选策略自己发现的解法。

## 参考与引用

1. []{#ref-1}**技术报告** Gunasekar 等，[Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)，2023
2. []{#ref-2}**原始论文** Wang 等，[Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://aclanthology.org/2023.acl-long.754/)，ACL 2023
3. []{#ref-3}**原始论文** Xu 等，[WizardLM: Empowering large pre-trained language models to follow complex instructions](https://arxiv.org/abs/2304.12244)
4. []{#ref-4}**原始论文** Ge 等，[Scaling Synthetic Data Creation with 1,000,000,000 Personas](https://arxiv.org/abs/2406.20094)
5. []{#ref-5}**原始论文** Xu 等，[Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://arxiv.org/abs/2406.08464)
6. []{#ref-6}**技术报告** DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/html/2501.12948v1)，2025
7. []{#ref-7}**原始论文** OpenThoughts，[OpenThoughts: Data Recipes for Reasoning Models](https://arxiv.org/html/2506.04178v2)，v2，2025
8. []{#ref-8}**原始论文** Mitra 等，[AgentInstruct: Toward Generative Teaching with Agentic Flows](https://arxiv.org/abs/2407.03502)
9. []{#ref-9}**原始论文** Yang 等，[SWE-smith: Scaling Data for Software Engineering Agents](https://arxiv.org/abs/2504.21798)
10. []{#ref-10}**官方文档** NVIDIA，[NeMo Gym v0.7.0 · Generating Training Data](https://docs.nvidia.com/nemo/gym/v0.7.0/environment-tutorials/real-world-environment/generating-training-data/)
11. []{#ref-11}**原始论文** Lee 等，[Simulate to Generalize: Scaling Stateful Supervision for API-calling Agents using LLM World Models](https://arxiv.org/abs/2607.16900)
12. []{#ref-12}**原始论文** Tan 等，[SKT: Skill-Use Training at Scale via Verified Synthetic Data Generation](https://arxiv.org/abs/2608.02287)
13. []{#ref-13}**原始论文** Yang 等，[Know What You Don't Know: Agentic Data Synthesis by Evolving Generation Space for Closed-Loop Learning](https://arxiv.org/abs/2610.12593)
14. []{#ref-14}**原始论文** Brooks 等，[InstructPix2Pix: Learning to Follow Image Editing Instructions](https://arxiv.org/abs/2211.09800)
15. []{#ref-15}**原始论文** Ren 等，[Cosmos-Drive-Dreams: Scalable Synthetic Driving Data Generation with World Foundation Models](https://arxiv.org/abs/2506.09042)
16. []{#ref-16}**技术博客** NVIDIA，[Build Efficient AI Agents Through Model Distillation With the NVIDIA Data Flywheel Blueprint](https://developer.nvidia.com/blog/build-efficient-ai-agents-through-model-distillation-with-nvidias-data-flywheel-blueprint/)
17. []{#ref-17}**原始论文** Shumailov 等，[AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y)
18. []{#ref-18}**原始论文** Kazdan 等，[Collapse or Thrive: Perils and Promises of Synthetic Data in a Self-Generating World](https://proceedings.mlr.press/v267/kazdan25a.html)，ICML 2025
19. []{#ref-19}**公开数据集** Hugging Face Open R1，[OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k)
20. []{#ref-20}**公开数据集** Microsoft，[Orca AgentInstruct 1M](https://huggingface.co/datasets/microsoft/orca-agentinstruct-1M-v1)
21. []{#ref-21}**公开数据集** SWE-bench，[SWE-smith Tasks](https://huggingface.co/datasets/SWE-bench/SWE-smith) 与 [SWE-smith Trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories)
22. []{#ref-22}**工程实现** NVIDIA，[NeMo Gym Workplace Assistant](https://github.com/NVIDIA-NeMo/Gym/tree/af13b4390c717b296b66723fcd8bd22097eaf48f/resources_servers/workplace_assistant)，af13b43
23. []{#ref-23}**研究论文** Pang 等，[ViSculpt: Visual-Centric Agentic Geometry Editing](https://arxiv.org/abs/2608.24169)
24. []{#ref-24}**研究论文** Du 等，[BlenderLLM: Training Large Language Models for Computer-Aided Design with Self-improvement](https://arxiv.org/abs/2412.14203v1)
25. []{#ref-25}**数据集** FreedomIntelligence，[BlendNet](https://huggingface.co/datasets/FreedomIntelligence/BlendNet)
26. []{#ref-26}**研究论文** Guo 等，[BlenderFORGE: Framework for Optimizing Reactive 3D-Graphics Editing Ability of MLLMs](https://arxiv.org/abs/2611.10768v1)

<details>
<summary>第三方图片署名与许可</summary>

图注中的作者与图号链接到原论文或官方图源。Self-Instruct、Magpie、OpenThoughts、AgentInstruct、InstructPix2Pix 和 Cosmos-Drive-Dreams 采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，SWE-smith 原图采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。论文图仅截取图区并转为 PNG。Kazdan 等的实验原图取自 [ICML 2025 论文集](https://proceedings.mlr.press/v267/kazdan25a.html)。NVIDIA 架构图沿用[官方仓库的图稿与许可声明](https://github.com/NVIDIA-AI-Blueprints/data-flywheel#license)。

</details>

[source-1]: https://aclanthology.org/2023.acl-long.754.pdf#page=2
[source-2]: https://arxiv.org/pdf/2406.08464v2#page=2
[source-3]: https://arxiv.org/pdf/2506.04178v2#page=11
[source-4]: https://arxiv.org/pdf/2407.03502v1#page=4
[source-5]: https://arxiv.org/pdf/2504.21798v2#page=2
[source-6]: https://arxiv.org/pdf/2211.09800v2#page=4
[source-7]: https://arxiv.org/pdf/2506.09042v3#page=5
[source-8]: https://arxiv.org/pdf/2506.09042v3#page=12
[source-9]: https://github.com/NVIDIA-AI-Blueprints/data-flywheel/blob/main/docs/01-architecture.md
[source-10]: https://proceedings.mlr.press/v267/kazdan25a.html
