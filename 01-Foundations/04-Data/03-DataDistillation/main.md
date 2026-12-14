<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.3 数据合成与蒸馏 (DONE)

给 LLMSys-50B Dense 一份 GPU 编程手册，它可以从中学习“连续访存有助于合并内存事务”。部署后，用户给出 32 个线程的地址，要求算出跨越了几个内存扇区，模型却可能连起始地址是否对齐都没检查。同一份知识，读过一遍、解释给别人听、在一个新配置上算对，分别需要怎样的训练数据？

已有的 LLMSys-500B-A40 可以读手册、出题、给出解法。再配一个能枚举地址的程序，我们就有机会用低成本验算大量变体。更值得保留的是学生在哪些变体上犯错：如果它总是假设首地址对齐，下一批题就应当改变偏移量。@fig-feedback-cycles 上半部沿着用户使用、数据积累和模型训练回到产品，下半部在学生评估与教师生成之间加了一步能力缺口分析。前一条回路告诉我们用户会问什么，后一条回路决定哪些问题值得主动生产。两条回路可以共享日志，但需要独立的评测来判断改进。

![用户驱动的数据积累与能力驱动的定向生成](images/feedback-cycles.png){#fig-feedback-cycles}

## 模型驱动的合成数据

先固定学生要学的动作，再决定教师读什么、生成什么，以及谁能判断生成结果是否合格。@fig-knowledge-transfer 的三条绿色支路共享同一个教师，却向学生交付不同形式的监督。跨模型流动的是可以保存和检查的数据，教师与学生可以使用不同的分词器、层数和前馈网络。

![从知识来源到合成教材、指令与推理样本](images/knowledge-transfer.png){#fig-knowledge-transfer}

### 把一条知识改写成可以验证的任务

设 $x$ 为原始文档或种子任务，生成策略 $g$ 从中产生题目 $q=g(x)$，教师 $T$ 在给定题目和必要证据时采样答案 $y$。令 $V$ 读取题目、答案和可用证据，返回接受或拒绝，则一批样本可以写成

$$
q_i=g(x_i),\qquad y_i\sim P_T(\cdot\mid q_i,x_i),\qquad
\mathcal D_{\rm syn}=\{(q_i,y_i)\mid V(x_i,q_i,y_i)=1\}.
$$

$x_i$ 有时只在生产侧可见。专门训练闭卷解题时，学生输入可以只有 $q_i$，但题目本身必须包含解题所需的条件。数据增强可以只改变表述、保持原标签；生成新任务则可能改变标签，验证器也必须重新计算答案。蒸馏发生在学生消费这些产物时。同一份问答既是合成数据，也可以是一次离线能力蒸馏的载体。

Phi-1 [[1]](#ref-1)  把筛选出的教材质量代码文本与合成教材、练习结合起来。对合成器来说，教材的价值在于可以安排先修概念、构造反例、控制练习梯度。以访存为教学例，教材段落先定义 warp、字宽与扇区；指令样本要求解释为什么跨步访问通常触及更多扇区；代码样本给出索引表达式；推理样本把字宽、步长、首地址都变成显式输入。后两类产物可以共享一个很小的答案生成器。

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

沿 @fig-self-instruct-fig2 右侧的分叉读，分类题先定类别标签，再让教师写出符合该标签的输入（Output-first），生成器因此能主动覆盖不同类别。开放式任务先生成输入，再生成输出（Input-first）。左下方的过滤步骤还决定哪些新任务能回到种子池，影响下一轮会采到什么。

![种子任务池、类别判别与两条实例生成路径（[Wang 等，ACL 2023，图 2][source-1]，[[2]](#ref-2)）](images/self-instruct-fig2.png){#fig-self-instruct-fig2}

Persona Hub [[4]](#ref-4)  改变的是任务的观察角度。让编译器工程师、性能分析人员分别提问，可能得到索引合法性和事务效率两类任务。Magpie [[5]](#ref-5)  进一步利用对齐模型已经学到的对话格式：在 Llama 风格模板中，只提供用户角色的起始前缀（例如 Llama 3 的 `<|start_header_id|>user<|end_header_id|>` 及模板要求的换行），让模型续写到回合终止符，截取用户问题；再拼入 assistant 前缀生成回答。若第一次解码跨过回合边界，教师答案就可能混入学生的输入。生产端要按具体模型的控制 token 截断，分别保存两次生成的配置。

@fig-magpie-fig1 左侧蓝框记录了两次调用的实际前缀。第一步在用户角色头处停笔，模型续写出关于筑巢材料的问题；第二步把这个问题放回对话并追加助手角色头，模型才开始作答。右侧又分出原始指令对、过滤后的数据和带偏好的候选对。前缀负责从哪里开始采样，过滤器与奖励模型负责如何使用采到的答案。

![Magpie 的两次解码及其数据产品（[Xu 等，Magpie，图 1][source-2]，[[5]](#ref-5)）](images/magpie-fig1.png){#fig-magpie-fig1}

例如第一次采样得到“单层 GQA 的 KV cache 占多少字节？”，第二次得到 $2BLH_{\rm KV}d_hs$，其中 $B$ 是序列数，$L$ 是每条序列的缓存长度，$s$ 是每个元素的字节数。验证时要检查题面是否指定了 KV 头数，不能让教师擅自代入 query 头数。无种子生成减少了人工设计指令的负担，也让对话模板与教师既有偏好直接影响题目分布。外部文档、可执行例子和学生失败记录提供了三种不同的校准依据。

## 推理数据生成与能力蒸馏

一条推理示范包含问题、求解过程和最终答案。教师生成了足够长的过程，只说明它花了计算预算。要决定是否把这段过程交给学生，还需要分别回答三个问题：哪个版本的模型生成了它，什么证据支持保留它，学生能否从同等预算下的这些示范中获益。

### 从推理检查点到两条训练支路

DeepSeek-R1 [[6]](#ref-6)  先用少量高质量长推理示范对 DeepSeek-V3-Base 做冷启动 SFT。示范提供可读的解题格式和初始行为，随后面向推理的 RL 利用可判定的任务结果改善采样策略。到了 @fig-r1-data 中从左向右的箭头，推理检查点换了一个角色：它按题目批量生成多条轨迹，生产下一阶段的离线数据。理解这个时间顺序，才能区分最初启动 RL 所需的示范和 RL 之后收集的推理样本。

![DeepSeek-R1 的检查点、拒绝采样与两条 SFT 去向](images/r1-data.png){#fig-r1-data}

对有确定答案的任务，可以用规则判定；对更多类型的问题，报告也描述了把真实答案与生成结果交给 DeepSeek-V3 判断。经过正确性、可读性等筛选，约 60 万条推理数据与约 20 万条写作、事实问答等非推理数据汇合。图底部左支用这批数据微调基础模型，再做覆盖更多场景的 RL；右支用整理后的约 80 万条数据对 Qwen、Llama 系列学生做 SFT。右支能够复用左支生产的数据，无须在每个学生上重走教师的 RL 过程。

### 结果验证、过程验证与难度匹配

考虑一道编程题，要求在线性时间内求最长**连续**严格递增片段长度。候选 A 单遍扫描，遇到相等或下降就重置计数；B 枚举所有起点，结果正确但最坏需要二次时间；C 忘了处理空数组；D 记录每个递增片段的起点，与 A 实现不同。输入空数组可排除 C，长递增数组能放大 B 的运行代价。保留 A 与 D 可以覆盖两种思路，但同一实现的十次改写不应获得十倍权重。

最终结果验证（outcome verification）检查答案、测试或终态。过程验证（process verification）进一步检查中间断言，例如“重置后计数应为 1”，或把轨迹中的工具返回值同实际记录对齐。有限测试无法证明所有路径正确，一次计时也无法证明渐进复杂度。设正确候选先验占比为 $\pi$，验证器真阳性率为 $s$、假阳性率为 $f$，则接受率为 $\pi s+(1-\pi)f$，通过集中真正正确的比例为 $\pi s/[\pi s+(1-\pi)f]$。当困难题的 $\pi$ 很小时，即使 $f$ 没变，通过集也可能显著变脏。

OpenThoughts [[7]](#ref-7)  的实验把问题来源、同题重复采样、教师和筛选分别做了消融。[项目组公布的配方](https://www.openthoughts.ai/blog/ot3)用 QwQ-32B 生产约 120 万条数据，其中数学 85 万、代码 25 万、科学 10 万，占比约 70.8%、20.8%、8.3%。OpenThinker3-7B 在 AIME 2025、LiveCodeBench（2024-06 至 2025-01）和 GPQA Diamond 的公开结果分别约为 53%、51%、54%。一个值得细读的对照是论文附录表 18：同样用 16,000 条代码样本，按 LLM 生成的单测筛选后，学生在该表的 LiveCodeBench 得分为 36.0，随机取未筛选样本为 38.5。筛选会同时改变标签噪声和任务分布，下游表现需要单独测量。

@fig-openthoughts-results 左侧给出三个域实际收录的问答对数，右侧给出同一个学生模型在三个基准上的结果。两幅分图的分母不同，不能根据某个领域的训练占比推断其测试得分。

![OpenThoughts3 训练配比与公开评测。¹ LiveCodeBench 使用 2024 年 6 月至 2025 年 1 月题集](images/openthoughts-results.svg){#fig-openthoughts-results}

这些问答对来自多少个题目？@fig-openthoughts-fig4 的浅蓝、灰色和黄色阶段依次筛题、去重、抽题，合流时剩下约 7.5 万题。最右侧绿色的 ×16 才是按题生成多个回答。把 120 万解释成互不相同的问题数，就会把答案多样性误计为题目覆盖面。

![OpenThoughts3 从题源筛选到同题多解的真实数据流（[Guha 等，OpenThoughts，v2 图 4][source-3]，[[7]](#ref-7)）](images/openthoughts-fig4.png){#fig-openthoughts-fig4}

多教师融合可写成 $\mathcal D=\operatorname{Select}(\bigcup_j\mathcal D_{T_j})$。实际调度可先按能力和难度分桶，在小样本上测各教师的通过率、生成长度以及学生训练后的独立得分。一个教师也许很会做困难题，却惯用学生无法在上下文预算内复现的长解法。用学生当前通过率估计难度，在已经掌握的桶减少重复采样，在偶尔能做对的桶补不同解法，在几乎全错的桶先补先修任务。最终同题只保留一条还是多个互补解法，要在计算成本前决定。

### 多教师采样的覆盖与单位成本

设教师 $j$ 每题并行采 $K_j$ 条，单条成本 $c_j$ 包含本例计入的生成和验证费用，单条通过率为 $p_j$。先固定题目难度，假设候选之间独立，每题至多收录一条。题目没有产出的概率等于所有候选都失败的概率，故

$$
P_{\rm valid}=1-\prod_j(1-p_j)^{K_j},\quad
C_{\rm task}=\sum_j K_jc_j,\quad
C_{\rm valid}=\frac{C_{\rm task}}{P_{\rm valid}}.
$$

最后一个比值是大批同分布任务的总成本除以有产出的题数。若每条通过的候选都收录，期望条数变成 $\sum_jK_jp_j$；若教师都在同一类困难题上失败，应先在题目或难度桶内求覆盖率，再按任务权重取平均。直接把跨题平均通过率代进乘积通常会高估重复采样的收益。

算例中 A 对应 48 层 LLMSys-500B-A40，每层 MoE 从 256 个路由专家选 16 个，并使用共享专家；B 对应 64 层 LLMSys-50B Dense，其中 48 层 GDN、16 层 GQA。模型结构来自全书配置，通过率与成本是独立的教学输入。取 $(p_A,K_A,c_A)=(0.4,2,5)$，$(p_B,K_B,c_B)=(0.2,4,1)$，得到 $1-0.6^2\,0.8^4=85.2544\%$，每题成本为 14，每个通过任务平均花费 16.42 单位。下方三条曲线分别扫描 A、B 和固定 A 时追加 B 的覆盖率。

<iframe src="images/synthesis-lab.html#cost" title="多教师采样覆盖与成本仿真" style="width:100%;height:500px;border:0"></iframe>

在控件中把 A 换成 Dense，可以把模型结构与调度策略分开考察。只计门控前馈网络的三个矩阵乘，以一次乘加计两次浮点运算，单 token 的 FFN 算量为 $6Lhd_{\rm ff}m$，其中 $m$ 为每层参与计算的专家数，Dense 取 1。两者隐藏宽度均为 6,144，MoE 取 $L=48,d_{\rm ff}=2176,m=17$，Dense 取 $L=64,d_{\rm ff}=30720,m=1$。切换只更新这部分算量与生产拓扑；通过率与记账成本仍取控件输入，以便单独观察结构差异。注意力、路由通信、专家负载不均与输出长度都会影响实际单次成本。

把执行结构改为 B 先采四条，仅当四条全失败才调用 A。两阶段覆盖相同，期望成本却变为 $4+0.8^4\times10=8.096$，每个通过任务约 9.50 单位。这个节省要用等待第二批的尾延迟交换；如果两批之间有额外调度开销，其每题均摊值必须低于 $14-8.096=5.904$ 才仍然合算。实现时可以按教师与长度桶做 batch，分别统计排队、生成 token、环境执行和验证成本，再用实际计量替换 $c_j$。[独立操作算例](images/synthesis-lab.html#cost)


## Agent 驱动的数据生产

把要求从“解释一个函数”改成“在仓库里找到它、修复它、证明没有破坏已有行为”，教师就需要看到文件、测试结果和修改后的状态。此时生产系统交付两件资产：一个可以重置的任务环境，以及教师在其中求解的一段轨迹。前者可以反复发给不同版本的学生，后者能直接用作监督示范。

### 从原始文档生成一族任务

Microsoft AgentInstruct [[8]](#ref-8)  把生成式教学分成内容转换、种子指令生成、指令优化三个工作流。原始文档可以先转成结构化知识、情境或代码片段，再围绕能力目标出题，最后迭代难度、生成答案并检查质量。其 2,500 万条合成数据用于 Mistral-7B 后训练，项目公开了百万条规模的子集。@fig-generative-teaching 中每一层的大框是一类工作流，内部小框是功能分解，同一教师可通过不同提示、上下文和工具权限承担多个角色。

![AgentInstruct 的三个工作流及各阶段处理的对象](images/generative-teaching.png){#fig-generative-teaching}

例如从一份 MLIR 文档出发，内容转换先抽取操作数类型、结果类型及 Pass 的前置条件。任务设计者用这些字段生成“判断变换是否合法”“补齐类型转换”“定位哪一步破坏了形状约束”三类任务。优化者给合法样例加入动态维度，要求答案同时给出适用条件。教师生成候选 IR，执行者调用固定版本的解析器、验证器与 Pass；评论者可检查解释是否与诊断相符。只有运行了语义对照测试，才能进一步声称变换前后在测试输入上等价。把编译通过当作语义等价会给学生留下系统性错误标签。

Microsoft 在 @fig-agentinstruct-fig3 的第一格列举了三种转换产物：论证段落、会议记录和 API 列表。第二格按能力分类体系用这些材料出题，第三格才在既有指令周围探索变体。对前面的 MLIR 例子，若第一步漏掉操作数类型，后两步仍能写出流畅的指令，却已经失去判断变换是否合法的依据。

![AgentInstruct 三阶段之间实际传递的中间产物（[Mitra 等，AgentInstruct，图 3][source-4]，[[8]](#ref-8)）](images/agentinstruct-fig3.png){#fig-agentinstruct-fig3}

这一分工还决定哪些中间结果可以缓存。相同文档的知识提取可供整族任务复用；变换前的 IR 与编译器版本确定后，基线运行可复用；改变输入形状后，对应的执行验证必须重跑。每份任务带上源文档、模板、变体与验证环境标识，才能在某个 Pass 更新后找到受影响的训练样本。

### 从可复现的失败生成修复轨迹

SWE-smith [[9]](#ref-9)  为代码仓库构造运行环境，合成能让已有测试失败的代码变更，再据此生产任务并采集 Agent 的修复轨迹。论文报告从 128 个仓库构造约 5 万个任务实例。一个有效实例至少需要固定仓库快照、依赖、失败条件和可重复的测试入口；“构造了任务”与“教师成功修复并留下示范”是两个不同计数。@fig-swe-trajectory 右侧的反馈线把失败送回教师继续操作，左侧的虚线把操作与观测记录下来；只保留最终补丁会丢失定位问题的训练信号。

![从正常仓库构造任务，记录修复过程并回放验证](images/swe-trajectory.png){#fig-swe-trajectory}

@fig-swe-smith-fig2 的 Environment Creation 列保留了工程中的人工边界：SWE-agent 尝试安装仓库并运行测试，开发者据此编写 Dockerfile。下一列给出程序化修改、模型生成、组合缺陷和映射 PR 等任务来源。最右侧把镜像与任务记录分开，一个镜像可以供多个任务复用，各题仍要分别交付问题描述、引入缺陷的补丁与验证测试。

![SWE-smith 构造执行环境与任务实例的四个环节（[Yang 等，SWE-smith，图 2][source-5]，[[9]](#ref-9)）](images/swe-smith-fig2.png){#fig-swe-smith-fig2}

取一个最小例子，原函数对非空列表计算算术平均值。任务生成器将除以长度改为乘以长度。对输入 $[2,3,4]$，测试从期望的 3 变成观测到的 27；对 $[-1,1]$，有缺陷的函数仍返回 0。后一个样例说明为何要先运行基线，再确认变更确实触发至少一个指定测试。教师读代码、运行测试、改回除法、复测，采集器在每一步写入动作和可见结果。

令 $\tau=(o_0,a_0,o_1,a_1,\ldots,a_{H-1},o_H)$，其中 $a_t$ 是教师选择的动作，$o_{t+1}$ 是动作执行后的可见观测，$H$ 为实际步数。验证器可在教师不可修改的独立测试环境中重放补丁，给出终态奖励 $R(\tau)$。SFT 取成功轨迹中的助手动作作为目标，把工具结果当上下文；RL 冷启动也可以使用这些示范。在线 RL 则从保存的初态重置环境，由当前策略选择动作，直到成功、超时或达到步数上限。若把教师运行时的旧观测填给采取不同动作的学生，就破坏了动作与反馈之间的因果关系。

### 从工具描述到可验证的任务空间

NeMo Gym v0.7.0 [[10]](#ref-10)  的 Workplace Assistant 教程给出了具体的接口边界。Data Designer 读工具 schema，生成需要多步操作的用户请求，模拟一条可能的求解路径，再用两级评判筛选任务，导出 Gym 可读的 JSONL。模拟轨迹在该教程中服务于任务质量检查，实际 rollout 要由 Agent 与环境重新交互。图中的 SFT 与 RL 两支展示如何复用这套设施；Nemotron 数据生产、Gym 环境与 NeMo RL 训练可以按不同需求组合。

![NeMo 工具定义、任务生成、环境交互和两种训练入口](images/nemo-training.png){#fig-nemo-training}

@fig-nemo-training 左支需要一段正确且适于模仿的示范，右支需要可重置的任务、可观察的工具反馈和可计算的奖励。以“改期会议并通知参会者”为例，schema 只能保证时间字段和名单类型合法。验证器还要查询终态，核对会议 ID、时区、参会者及通知次数。如果第二次调用因网络超时而重试，同一通知发送两次，即使最终日历正确也应记录副作用。用起始状态与终态差异判定任务，就能接受不同但等价的工具调用顺序。

生成任务还可以从三个方向扩展。只有 API 描述时，可用状态模拟器生成下一次观测，但要对“写后读”“取消后状态”等约束做一致性检查；有可执行 Skill 时，可从它依赖的文件、工具及成功条件反推任务，运行 Skill 校验；有学生诊断数据时，可围绕失败集中的状态转移生成新变体。Lee 等 [[11]](#ref-11) 用 LLM 模拟有状态 API，SKT [[12]](#ref-12) 从 Skill 构造可验证任务，Yang 等 [[13]](#ref-13) 则根据已暴露的能力缺口调整生成空间。模拟器出错时，增加 rollout 次数只会复制错误，因此模拟通过与真实环境回放通过应分别记录。

## 多模态与物理世界数据合成

文本任务里，答案往往可以单独核对。给出两张各自合理的图像，却未必能构成一个编辑样本；每一帧驾驶画面都很清晰，也未必能与同一时刻的点云对齐。跨模态数据生产需要把“哪些量允许改变、哪些量必须保持”写进样本结构和验证器。

### 图像编辑中的成对监督

InstructPix2Pix [[14]](#ref-14)  先用 GPT-3 根据原始描述生成编辑指令和目标描述，再用 Stable Diffusion 与 Prompt-to-Prompt 产生有对应关系的图像对，筛选后构造超过 45 万个编辑样本。写成数据集就是 $\mathcal D_{\rm edit}=\{(I_{\rm src},c,I_{\rm target})\}$。其中 $c$ 是自然语言编辑指令；学生看到的是源图和指令，生产侧用来控制生成的两条描述可以另外保存。

![语言指令与源图、目标图在训练样本中汇合](images/paired-edit.png){#fig-paired-edit}

沿 @fig-paired-edit 的两个外侧分支，原始描述和目标描述进入扩散模型；沿中间绕行的连线，编辑指令直接进入三元组。假设源描述是“草地中央一棵树”，指令是“把夏天换成冬天，保持构图”，目标应让草地覆雪并保持树的位置。两次独立采样即便分别满足了描述，仍可能得到不同机位和不同的树。共享噪声并通过 Prompt-to-Prompt 控制对应词的注意力，有助于保存布局，再从候选中筛出编辑充分且主体一致的配对。

Brooks 等把“女孩骑马”和“女孩骑龙”交给同一个生成器。观察 @fig-instructpix2pix-fig3 左组：坐骑换了，女孩的姿势、服装和背景也一起改变；右组中女孩仍在接近原来的位置，编辑主要落在坐骑上。两组都符合文字描述，只有把前后图放回同一训练样本，才能看出学生会被要求同时学习多少无关变化。

![同一对描述在启用和关闭 Prompt-to-Prompt 时得到的图像对（[Brooks 等，InstructPix2Pix，图 3][source-6]，[[14]](#ref-14)）](images/instructpix2pix-fig3.png){#fig-instructpix2pix-fig3}

一种筛选量是图像变化向量与描述变化向量的余弦相似度，即比较 $e_I(I_{\rm target})-e_I(I_{\rm src})$ 与 $e_T(d_{\rm target})-e_T(d_{\rm src})$ 的方向。只检查目标图符合“下雪”会放过完全换景的样本，只检查两图相似又会放过几乎没有编辑的样本。把方向分数与单图语义、图对相似度结合，才同时约束编辑幅度和无关区域的漂移。

### 世界模型中的条件与观测对齐

Cosmos-Drive-Dreams [[15]](#ref-15)  以真实场景、地图、运动轨迹及环境条件约束驾驶视频生成。一个路口可以出现晴天、雨天或夜间等变体，同时保留道路几何与车辆运动条件。[公开数据卡](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams)把 5,843 个源片段各分为两段，每段生成七种条件变体，共 $5{,}843\times2\times7=81{,}802$ 个合成视频。按源片段划分训练与测试，可以避免同一路口的近重复变体跨集合。

![Cosmos 驾驶场景的条件、配对资产与下游任务](images/cosmos-conditions.png){#fig-cosmos-conditions}

@fig-cosmos-conditions 中部把视频、LiDAR 与场景几何并列，表示样本中需要配对或核对的资产。项目支持多视角生成；上述 81,802 条公开合成视频的统计对应前视视频。LiDAR、HDMap 等可以作为控制信号或配对标注，不能从这张示意图推断每种传感器都由视频模型重新生成。设三维点为 $X$，已知时刻 $t$ 的相机内参 $K$ 与外参 $[R_t|b_t]$，可检查其投影 $\tilde u\sim K[R_t|b_t]\tilde X$ 是否落在对应目标区域。时间戳错一帧会把运动误差表现成几何误差，验证前必须先统一坐标系和时钟。

@fig-cosmos-drive-fig5 每一行对应一个时刻。左列是 HDMap 布局条件，右侧三列是不同提示生成的画面。横着看，同一路口可以改变天气或引入罕见事件；竖着看，自车向前行驶时，斑马线与路旁建筑应随视点连续移动。这两个方向分别检查条件是否可控和场景是否连续。

![固定布局随时间生成雨天、街区起火和樱花场景（[Ren 等，Cosmos-Drive-Dreams，图 5][source-7]，[[15]](#ref-15)）](images/cosmos-drive-fig5.png){#fig-cosmos-drive-fig5}

生成端能制造一种罕见外观，验证端还要决定这段画面能否继续承担原有标签。@fig-cosmos-drive-fig13 是作者公布的拒收样例。观察上排车辆周围的重影与下排大面积模糊的区域：这样的画面即使具有雨夜的色调，也很难用来检查原车道线或目标框是否仍与像素对齐。原图给出拒收集合，未对每个格子公布单独的拒收分数。

![Cosmos 在合成 Waymo 数据中拒收的样例（[Ren 等，Cosmos-Drive-Dreams，图 13][source-8]，[[15]](#ref-15)）](images/cosmos-drive-fig13.png){#fig-cosmos-drive-fig13}

这一原则在其他模态也有具体的监督字段。视频要保留帧序号、运动条件与跨帧主体 ID；语音合成要保留文本、说话人条件及音素或词级时间边界；音乐编辑要保留节拍、和声或段落条件并检查非编辑段；具身任务则记录观察、动作、控制周期、接触状态和成功条件。对于“机械臂抓起物体”，视觉上物体升高还不足以充当动作标签，仿真器中的夹爪状态、物体位姿变化和对应控制时刻共同决定这段数据能教给策略什么。

## 数据飞轮与持续数据生产

一条通过验证的轨迹解决了本轮的收录问题。上线后，数据生产者还要知道哪些能力值得继续生成、哪些历史能力可能在回归，以及新学生能否接管某个线上节点。闭环里的评估同时承担两项职责：诊断评估向生成器提供方向，发布评估对候选模型给出独立判断。

### 节点级蒸馏与模型替换

NVIDIA Data Flywheel Blueprint [[16]](#ref-16)  从交互记录构造训练与评估数据，用较小模型承接某类工具调用。公开演示用合成用户请求模拟流量，SFT-LoRA 微调的 Llama-3.2-1B 达到原 Llama-3.3-70B 工具调用准确率的约 98%。这是相对于基线的比值；若基线准确率为 $a$，该口径对应约 $0.98a$。它不足以预测替换所有节点后的端到端成功率。

![三节点 Agent 在工具选择处实施局部蒸馏的教学拓扑](images/node-distillation.png){#fig-node-distillation}

@fig-node-distillation 上排三个节点都调用 70B，下排只有中间的工具选择换成 1B。采样时要在这条边上截取完整输入，包括上游任务理解结果、候选工具 schema、相关对话，以及输出的工具名、参数和执行回执。同一句用户请求在不同工具集合下可能有不同标签。节点准确率过门槛后，还应回放整条调用链：参数有误造成的重试、上游无法判别的请求转交大模型的比例，都会改变实际节省。

在 NVIDIA 的实现里，节点替换之前还有一次候选模型实验。顺着 @fig-nvidia-flywheel-architecture 左侧的 Log Completions，应用先把交互写入 Elasticsearch，Flywheel Server 再驱动 NeMo 服务。上支直接评估 zero-shot 和上下文示例，下支先定制再评估，结果汇入管理员可查的报告。这样可以把小模型原有的工具调用能力与 LoRA 带来的增益分开测量，再决定是否换掉线上节点。

![Data Flywheel Blueprint 的日志入口、两条评估路径与报告出口（[NVIDIA，Data Flywheel Blueprint 官方架构图][source-9]，[[16]](#ref-16)）](images/nvidia-flywheel-architecture.png){#fig-nvidia-flywheel-architecture}

生产端可以分六步执行。先按会话和任务来源划分日志，留出独立发布集；再从诊断部分按失败原因聚类，例如工具名正确但日期参数缺失；从失败簇生成具有新实体和约束的任务；由教师或 Agent 执行；由环境和验证器筛选、去重并登记来源；最后训练候选学生，对照旧版本比较新任务与历史任务。端云协同也可沿用这条路径：端侧记录可复现的失败条件，云端围绕条件扩展任务，再将经过独立评估的节点模型发布到端侧。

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

### 历史保留与长尾覆盖

递归生成可能损失低频事件。即使某类题仍有概率被采出，有限批次中也可能一条都没有；下一代若只见到这个批次，恢复该类题的机会会更少。Shumailov 等 [[17]](#ref-17) 研究了递归训练中的分布退化。Kazdan 等 [[18]](#ref-18) 进一步比较全量替换、累积及有限训练预算等条件，在所研究设置下发现保留原始与历代合成数据可以抑制一部分退化。@fig-history-update 上排每一轮用单个新块替换旧块，下排每一列仍保留此前所有颜色。保存历史与训练时给历史多少采样权重，是两个独立决定。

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

<iframe src="images/synthesis-lab.html#tail" title="递归生成与历史保留仿真" style="width:100%;height:460px;border:0"></iframe>

把保留系数调到 100%，三条曲线都会保持初始占比；把注入比例调到零，固定混合曲线与替换曲线重合。这些量描述训练池的组成，学生在长尾任务上是否真的进步，需要另外抽取独立任务测量。算例使用期望占比，实际每批只有 $N$ 条时，尾部期望占比为 $p$ 并不保证它出现；独立采样下整批缺失的概率为 $(1-p)^N$。这也是按稀有能力单列诊断、保留真实样本并引入环境反馈的理由。[独立操作算例](images/synthesis-lab.html#tail)

## 总结与思考

回到开头的访存题，真正适合交给学生的样本包括明确的地址条件、教师的求解过程和独立验算结果。扩展到 Agent 时，验算需要可重置环境；扩展到驾驶视频时，验算需要能与画面对齐的几何和时间条件。生成系统每增加一层自由度，都要找到相应的外部约束。工程上可以先用每个通过任务的成本决定如何采样，再用独立评测决定是否训练、保留或替换某个节点。两次判断之间保存下来的来源、失败与验证记录，才让下一轮有依据地改进。

## 参考与引用

1. []{#ref-1}**技术报告** Gunasekar 等，[**Textbooks Are All You Need**](https://arxiv.org/abs/2306.11644)，2023
2. []{#ref-2}**原始论文** Wang 等，[**Self-Instruct**](https://aclanthology.org/2023.acl-long.754/)，ACL 2023
3. []{#ref-3}**原始论文** Xu 等，[**WizardLM**](https://arxiv.org/abs/2304.12244)
4. []{#ref-4}**原始论文** Ge 等，[**Scaling Synthetic Data Creation with 1,000,000,000 Personas**](https://arxiv.org/abs/2406.20094)
5. []{#ref-5}**原始论文** Xu 等，[**Magpie**](https://arxiv.org/abs/2406.08464)
6. []{#ref-6}**技术报告** DeepSeek-AI，[**DeepSeek-R1**](https://arxiv.org/html/2501.12948v1)，2025
7. []{#ref-7}**原始论文** OpenThoughts，[**Data Recipes for Reasoning Models**](https://arxiv.org/html/2506.04178v1)
8. []{#ref-8}**原始论文** Mitra 等，[**AgentInstruct**](https://arxiv.org/abs/2407.03502)
9. []{#ref-9}**原始论文** Yang 等，[**SWE-smith**](https://arxiv.org/abs/2504.21798)
10. []{#ref-10}**官方文档** NVIDIA，[**NeMo Gym v0.7.0 · Generating Training Data**](https://docs.nvidia.com/nemo/gym/v0.7.0/environment-tutorials/real-world-environment/generating-training-data/)
11. []{#ref-11}**原始论文** Lee 等，[**Simulate to Generalize**](https://arxiv.org/abs/2607.16900)
12. []{#ref-12}**原始论文** Tan 等，[**SKT**](https://arxiv.org/abs/2608.02287)
13. []{#ref-13}**原始论文** Yang 等，[**Know What You Don't Know**](https://arxiv.org/abs/2610.12593)
14. []{#ref-14}**原始论文** Brooks 等，[**InstructPix2Pix**](https://arxiv.org/abs/2211.09800)
15. []{#ref-15}**原始论文** Ren 等，[**Cosmos-Drive-Dreams**](https://arxiv.org/abs/2506.09042)
16. []{#ref-16}**技术博客** NVIDIA，[**Build Efficient AI Agents Through Model Distillation**](https://developer.nvidia.com/blog/build-efficient-ai-agents-through-model-distillation-with-nvidias-data-flywheel-blueprint/)
17. []{#ref-17}**原始论文** Shumailov 等，[**AI models collapse when trained on recursively generated data**](https://www.nature.com/articles/s41586-024-07566-y)
18. []{#ref-18}**原始论文** Kazdan 等，[**Collapse or Thrive**](https://proceedings.mlr.press/v267/kazdan25a.html)，ICML 2025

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
