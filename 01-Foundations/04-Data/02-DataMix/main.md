<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.2 大模型训练数据 (DONE)

一个代码仓库里有 100 份源文件、20 个已修复的 Issue、30 个 Pull Request 和 50 个单元测试。用它做预训练，可以让模型根据上文续写一行代码。用它做 Agent 训练，可以把环境恢复到修复前的提交，让模型自己查找文件、修改代码并运行测试。两次训练读取的是同一项目，监督信号却有不同的来源。前者在文档里已经写好，后者要等模型行动、环境执行之后才能取得。

@fig-training-lifecycle 的三列分别追踪任务、训练过程和模型版本。沿中列向下，冷启动模型产生的候选解成为验证器的输入，筛选后的轨迹又成为下一轮监督微调的输入。水平读其中一行，可以找到该阶段需要备好的数据、更新参数的方式，以及有资格为下一阶段生产数据的模型。

![数据资产、模型版本与训练阶段的对应关系](images/training-lifecycle.png){#fig-training-lifecycle}

## 训练数据生命周期

全书的 5.1 介绍数据流水线，5.3 展开合成与蒸馏，5.4 展开多模态数据。本节从训练端观察这些数据怎样形成可执行的任务与批次。5.1 的流水线交付经过解析、去重和质量过滤的数据资产。训练侧还要决定哪些内容可以彼此可见、模型预测什么、哪些位置计入损失，以及每个域能分到多少计算预算。@fig-data-position 中，三类训练数据共享资产入口，底部的模型更新才消费各自构造好的监督信号。

![从资产生产到各阶段的学习目标](images/data-position.png){#fig-data-position}

@fig-data-supply 把真实数据和合成数据放回同一张图。无论来源是哪一支，进入训练池都应能追溯到原始样本、构造版本和数据划分。例如按仓库和时间划分训练与评估，再从训练部分抽取文件、对话和任务，可以避免同一个修复补丁以三种形式跨越评估边界。

![数据流水线与合成数据进入训练池的两条路径](images/data-supply.png){#fig-data-supply}

### 从文档到任务与轨迹

把静态样本写成 $d=(x,c,y,s,m)$。$x$ 是输入或观测，$c$ 是条件，$y$ 是要预测的对象，$s$ 说明如何形成监督，$m$ 保存出处、版本与采样属性。Document 保留原文边界，Sample 是一次交给模型的实例，Pair 还记录两个候选在同一条件下的关系。@fig-supervision-types 中，偏好数据的两个答案共享 prompt，因而可以约束相对顺序。把它们拆开，会丢失这层信息。

![五种数据结构及其提供的监督](images/supervision-types.png){#fig-supervision-types}

在线交互首先交付任务 $q=(x,\mathcal E,V,\mathcal C)$，分别给定输入、环境、验证器与执行约束。固定任务后，策略 $\pi_\theta$ 与环境共同诱导轨迹分布 $\tau\sim P(\tau\mid q,\pi_\theta,\mathcal E)$。Trajectory 是记录下来的状态与行动序列，Episode 则有明确的重置条件和结束原因。模型更新后，即使重新派发同一任务，也可能走向不同状态。静态训练可从分片与采样器恢复，在线训练还需恢复策略版本、任务队列和未完成的交互。

### 两种可复用的数据资产

沿 @fig-repository-lifecycle 的四列看同一个 Issue。预训练读取修复涉及的文件，中间训练把调用者与依赖放进同一上下文，SFT 给出经过复核的修复轨迹，RL 则只暴露旧代码、问题描述、工具和判分规则。目标补丁可供离线评审，若它出现在 Agent 初始工作区，成功率便不再衡量独立修复能力。

![同一代码仓库在四个阶段的用途](images/repository-lifecycle.png){#fig-repository-lifecycle}

再取一段机械臂抓杯子的视频。图文模型可以用关键帧与描述学习匹配，视频生成模型可在文字条件下重建运动，世界模型则把抓取前的观测和动作作为条件预测后续观测。若记录里只有摄像头帧，无法区分“夹爪主动闭合”与“杯子被外力推走”，动作条件预测还需要对齐控制日志。资产能支持哪些目标，首先取决于采集时保留了哪些变量。

## 预训练数据

预训练的采样单位决定了条件分布。把文件切成互不相见的函数片段可以保留语法和局部语义，但导入语句、类定义与调用点若总被切开，模型就很少有机会利用跨文件线索。提高 token 预算也无法恢复被预处理永久拆散的关系。

### 文档、仓库与中间补全

Common Crawl 提供网页抓取快照，C4 和 FineWeb 从网页构造训练语料，The Pile 与 Dolma 则把多种来源组织成集合。数学和科学文本还要保住公式与上下文、表格与单位、论文内部引用的关联。比较数据处理方案时，DataComp-LM [[2]](#ref-2) 固定训练和评估设置，FineWeb [[1]](#ref-1) 通过消融比较筛选与去重选择，使数据本身的贡献有可比的基线。

FineWeb 团队把两个版本的 WARC 提取文本分别用于训练。@fig-paper-fineweb 的横轴是已消费的训练 token（十亿），纵轴是多项任务的聚合准确率。蓝线使用提取后的网页文本，橙线在此基础上增加基础过滤。在相同的横坐标比较两条线，就能把语料选择造成的差别与增加训练预算造成的差别分开。这项对照使用约 28B 训练 token，图中的差值只对应这组消融条件。

![基础过滤在固定训练预算下的消融。Penedo 等，FineWeb，原论文 Figure 2 [[1]](#ref-1)](images/fineweb-base-filter.png){#fig-paper-fineweb width=73%}

@fig-corpus-context 中，文档级样本以 EOS 标明边界，仓库级样本按项目关系组织多个文件，交错文档则保存图像、文字和视频的原始顺序。EOS 是模型可学习的分隔符。若要求两个样本严格独立，还要让注意力算子读取边界。对于多语言文本，同一批字符用不同 tokenizer 编码后的长度也可能不同，因此唯一语料规模和领域配比应注明 tokenizer 版本。

![从独立文档到仓库上下文与交错文档](images/corpus-context.png){#fig-corpus-context}

对于代码补全，还可以切出前缀 $P$、中段 $M$、后缀 $S$。@fig-fim-sequence 的下行把 $S$ 提前，模型在生成 $M$ 时就能同时利用前后两个条件。训练仍可用因果语言建模，改变的是序列化方法。生成中段的损失为 $-\sum_j\log p_\theta(M_j\mid P,S,M_{<j},\text{控制符})$。实现时须记录切点，并在截断后检查目标中段是否仍有有效位置。

![Prefix–Suffix–Middle 顺序的 FIM 样本](images/fim-sequence.png){#fig-fim-sequence}

### 多模态条件与生成目标

在 @fig-aligned-media 的上行，一张图与整句描述形成正对，可与其他样本组成对比学习的负例。中行保留文档里各模态出现的位置。下行的时间戳把音轨、视频帧和字幕映射到同一时间轴。“汽车接近路口”对应一段帧区间，只按文件名关联会失去事件发生的时刻。语音生成还可能需要说话人、韵律条件与声学 token。Qwen3.5-Omni [[3]](#ref-3) 的全模态路线提供了联合处理这些输入的实例。

![配对、交错与音视频时间对齐](images/aligned-media.png){#fig-aligned-media}

例如，一条离线记录可以保存为 `{"image":"robot_001.png","caption":"机械臂正在抓取桌面上的杯子","width":1024,"height":768,"quality_score":0.93}`。其中的分辨率供分桶，caption 供条件编码，质量分供采样器使用。重新描述图像可补充物体位置和动作细节，描述中也可能混入画面无法支持的断言。以噪声预测参数化为例，编码器得到 $z_0$，训练时再抽时间步 $t$ 和 $\epsilon\sim\mathcal N(0,I)$，构造

$$
z_t=\alpha_t z_0+\sigma_t\epsilon,\qquad
\mathcal L=\mathbb E_{z_0,c,t,\epsilon}\left[\|\epsilon-f_\theta(z_t,t,c)\|_2^2\right].
$$

@fig-diffusion-sample 中，VAE 编码与随机噪声在训练样本处汇合。缓存 latent 可以节省重复编码，但要记录 VAE 版本以及所用裁剪、缩放方式。同一 latent 可在不同 $t$ 上重复使用。流匹配则按路径构造速度目标，JEPA 类方法用可见上下文预测被遮挡区域的目标表示。世界模型若以动作为条件，还要在 episode 边界内选择历史窗和未来窗，避免从下一条视频取到伪造的“未来”。

![从图文数据资产构造扩散训练样本](images/diffusion-sample.png){#fig-diffusion-sample}

### 唯一语料、训练曝光与计算量

令 $D_i$ 为域 $i$ 在固定去重和分词口径下的唯一 token 数，$T_i$ 为实际送入训练的 token 数。平均曝光 $E_i=T_i/D_i$ 的单位是次。5T 唯一 token 支撑 20T 训练 token 时，整体平均为四次。各域内若按质量加权，单文档的实际次数可能远离这个均值。有放回抽样时，平均一次曝光也不能保证覆盖了每个文档。

Chinchilla [[4]](#ref-4) 的计算预算研究把模型规模和训练 token 数作为联合决策变量。采用矩阵乘加计两次运算、反向约为前向两倍的粗估，权重主导的 Dense 模型有 $C\simeq 6NT$。这里 $T$ 是实际处理量。对采用稀疏路由的模型，还需识别每 token 激活的矩阵，对长上下文还需另计注意力对数。下文用仓库估算器分别核算两个冻结架构。

## 中间训练数据

基础模型会写局部代码，仍可能在真实仓库中找错文件。如果直接让它反复试错，一个稀疏的最终奖励很难指出它在哪一步失去了上下文。中间训练把跨文件依赖、长文档推理、工具调用和执行痕迹提前放进训练分布，改变进入在线探索时的起点。

@fig-midtraining-bridge 中，从左到右先获得语言与代码的统计规律，再接触仓库级上下文，最后才在环境中根据反馈决策。Continued Pre-training 描述从已有检查点继续使用预训练目标，Mid-training 描述能力强化在流程中的位置，Annealing 则描述训练后期的调度。一次提高长文本权重、同时衰减学习率的继续训练，可以同时具有这些属性。

![从代码语料到可执行任务之间的能力准备](images/midtraining-bridge.png){#fig-midtraining-bridge}

长上下文数据可来自完整书籍、跨文件项目和围绕同一事实组织的多文档证据。单纯拼长序列只能增加长度，无法保证目标需要远距离证据。可以构造一组消融，把调用点保持不变，只删除远端类型定义，观察验证损失和修复成功率是否随之变化。对机器人视频则可延长观测跨度、加入时间对齐的控制量，用跨时刻目标检验模型是否利用了动作先验。

Ai2 的 Olmo 3 Model Flow [[5]](#ref-5) 给出了可追踪的阶段检查点与数据来源，其中 Dolmino 从约 2.2T token 池抽出 100B 训练 token，混合数学、科学、代码、指令遵循和阅读理解。随后 Longmino 从约 639B 的候选池抽取约 50B token，用长文档与中间训练数据学习远距离依赖。这四个数字分别计量可选资产和实际消费。面向 Agent 的开放中间训练工作 [[6]](#ref-6) 把打包的仓库、PR、提交历史和构建日志与少量 Agent 轨迹混合。在 Nemotron 3.5 Lightning 上，增加 500B token 中间训练并保持后续完整 SFT 相同，SWE-bench Verified 从 60.7 提升到 64.5。这里比较的是相同后训练条件下的最终表现。

@fig-paper-olmo 把检查点直接标在训练阶段上。沿左侧 Pretrain、Midtrain、Long Context 读，可以在后训练开始之前观察基座如何变化。右侧 SFT、DPO、RL 则使用后训练评测。图的左右纵轴分别为 Base Eval Average 和 Post-train Eval Average；比较某一侧的变化时须沿同一套评测读数，不能用两侧端点相减估计 SFT 的增益。

![开放检查点与阶段评测的对应关系。Ai2，Olmo 3 技术报告，原论文 Figure 1 [[20]](#ref-20)](images/olmo-model-flow.png){#fig-paper-olmo}

工程评估应同时保留原分布的验证集，并固定后续 RL 的任务与生成预算，分别测量通用能力保持、初始成功率和达到目标成功率所需的轨迹数。

## 监督微调与冷启动数据

SFT 的示范回答决定模型应该输出什么。面向 RL 的冷启动还要考虑示范如何改变最初几轮探索。例如一个模型学会读取失败日志、修改一行代码再重试，可能第一次就到达此前从未访问过的环境状态。数据设计需要同时看示范质量和可执行行为的覆盖。

### 对话模板与逐位置监督

一条消息记录经过 chat template 插入角色标记、边界符，再由 tokenizer 编码。以下是示意 ID。前三个上下文位置和回答前的一个控制位置均可见，交叉熵只累计三个目标位置。因果 LM 内部把 logits 与下一位置的 label 对齐，若在数据侧已经移位，就要避免训练器再次移位。TRL [[7]](#ref-7) 的 assistant-only 监督依赖模板能返回生成区间。

```{.python .chapter-code}
input_ids      = [101, 201, 202, 203, 301, 302, 102]
labels         = [-100, -100, -100, -100, 301, 302, 102]
attention_mask = [1, 1, 1, 1, 1, 1, 1]
```

@fig-assistant-mask 用绿色表示参与损失的位置。某些模板对 Assistant 角色标记也加监督，是否包含 EOS 决定模型从哪里学习停机。设 $m_t\in\{0,1\}$ 标记目标 token，单批的 token 平均损失为

$$
\mathcal L_{\rm SFT}=-\frac{\sum_t m_t\log p_\theta(x_t\mid x_{<t})}{\sum_t m_t}.
$$

![Assistant-only 监督与可见上下文](images/assistant-mask.png){#fig-assistant-mask}

拼接多轮对话时，应按轮标记各条回答。截断可能令整条样本都变成 prompt，分母为零时应剔除或在批级安全跳过。分布式训练按全局有效 token 数归一化，可以避免每卡分别求均值导致短回答获得更大权重。图像编辑指令的源图与操作描述可作为条件，语音对话还要保留说话人和轮次边界。

### 推理示范与可执行的工具轨迹

@fig-reasoning-candidates 中，四个候选给出三个相同的最终答案，另一条在答案检查处被淘汰。通过终值验证的轨迹仍可能包含错误抵消、无关步骤或抄录答案。保留不同且可复核的解法，再按复杂度混合长推理、短推理和直接回答，可以兼顾困难任务的探索与简单任务的输出长度。

![多候选推理的答案验证与过程筛选](images/reasoning-candidates.png){#fig-reasoning-candidates}

@fig-cold-start 的三个入口对应人工示范、教师采样和已有策略轨迹。对数学题可核验答案与推导，对工具调用则要检查参数模式、权限和环境可执行性。过严的成功筛选会排除有价值的修复过程，可用完整 episode 的最终结果配合逐步事件标注保留这类示范。

![从轨迹来源到在线策略的冷启动](images/cold-start.png){#fig-cold-start}

@fig-tool-demo 中第一次测试失败，错误日志改变了下一次修改动作。若删掉中间观察，仅保留两次修改，会把第二次动作变成缺乏依据的示范。一个可重放样本应至少保存有序消息、工具版本、参数与结果、退出原因，并标记哪些段由策略生成。后面算例会用长工具返回量化这种上下文成本。

![包含失败、反馈与修复的工具示范](images/tool-demo.png){#fig-tool-demo}

## 强化学习与交互数据

监督学习可提前准备答案，在线 RL 则先准备能执行的任务。一个代码任务可只交付仓库快照、Issue、允许的工具、十秒超时、最大生成长度和独立测试集。例如下面的任务记录把验证器绑定到不可变快照，超时和长度预算随任务一起派发。

```{.json .chapter-code}
{"task_id": "repo-total-017", "snapshot": "repo-snapshot-17",
 "prompt": "修复 calculate_total 对空列表的处理",
 "tools": ["read_file", "edit_file", "run_tests"],
 "verifier": {"kind": "unit_test", "suite": "totals-v3"},
 "max_output_tokens": 8192, "timeout_seconds": 10}
```

正确补丁可以有多种，验证器检查可观察的行为。训练集中的公开测试与留出测试应分开，否则系统可能只学会满足这几个断言。

### 从任务组到 Experience Batch

@fig-rollout-batch 对同一输入采样四条长度不同的 rollout。生成 worker 记录 token、策略版本与逐动作 logprob，执行器记录观测和终止原因，验证器再返回标量奖励。组装器按 task、group 和 trajectory ID 关联它们，构造带掩码的 Experience Batch。负奖励轨迹与成功轨迹共同提供比较信号，只保留成功者会改变在线更新的分布。

![变长候选、二值奖励与策略更新](images/rollout-batch.png){#fig-rollout-batch}

预算表里的平均输出长度也会随策略更新。@fig-paper-r1 中，DeepSeek-R1-Zero 的横轴为 RL 训练步数，纵轴为每条响应的平均 token 数。到约 8,000 步时，深蓝线已经从训练早期的几百 token 升至数千。即使任务数和每题候选数相同，后段要生成和存储的 token 也会显著增加。这是 R1-Zero 训练集上的观测，下面的成本实验允许单独改变平均长度来检验这种影响。

![RL 训练期间平均响应长度的变化。DeepSeek-AI，DeepSeek-R1 初版报告，原论文 Figure 3 [[11]](#ref-11)](images/r1-zero-response-length.png){#fig-paper-r1 width=82%}

反馈的类型决定可重用的字段。对两个候选的相对偏好可构造 $(x,y^+,y^-)$ 训练奖励模型或用于 DPO，单个评分可做点式监督。Outcome reward 只评估终局，process reward 需要定位到步骤，环境奖励可来自任务状态。混合正确性、风格、延迟和工具成本时，应保存分项及权重版本。测试超时、环境崩溃和答案错误需要独立编码，后续才有可能重新评价。

### 成功率、组大小与生成成本

对同一任务，若每条轨迹以概率 $p$ 独立通过二值验证，$G$ 条候选中成功数 $K\sim\mathrm{Binomial}(G,p)$。全对与全错互斥，故 $P(0<K<G)=1-p^G-(1-p)^G$。当 $p=0.5,G=8$ 时两端各占 0.39%，中间占 99.22%。仅依赖组内相对奖励时，常数奖励组无法产生这一项的相对优势。DAPO [[8]](#ref-8) 的动态采样会筛掉组内准确率为 0 或 1 的组，并继续采样补足更新批次。

@fig-rl-lab 对照小组和大组的曲线。对 $Q$ 个任务，轨迹数为 $QG$，逻辑输入量为 $QGL_{\rm prompt}$，生成量为 $QGL_{\rm out}$。假设 10,000 个任务、每题 16 条、提示长 1,024、生成长 4,096，得到 160,000 条轨迹和 655,360,000 个生成 token。按假设的集群聚合速率 10,000 token/s，仅生成需 18.20 小时。共享前缀可减少物理 prefill，环境、验证和更新仍要另计。

::: {#fig-rl-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#rl" title="二值奖励下有差异的任务组与生成预算" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/rl-lab.png" alt="二值奖励下有差异的任务组与生成预算的默认参数结果" style="display:none">

二值奖励下有差异的任务组与生成预算 · [独立打开实验](images/data-lab.html#rl)

:::



在实验中把“共享结果组”从 0 调到 25%，可以检验独立假设。设每组以概率 $q$ 共用一次伯努利结果，其余组独立采样，每条轨迹的边际成功率仍为 $p$。因此有差异的组概率变为 $(1-q)[1-p^G-(1-p)^G]$。在默认工作点，25% 的共享组使该概率从 97.19% 降至 72.89%，轨迹总数和预期通过数均不变。实验同时以固定种子逐组抽样，可将有限样本读数与解析值对照。这是刻画相关性的一种教学模型。

若固定的是轨迹总数 $R$，则预期有差异的任务组数为 $(R/G)[1-p^G-(1-p)^G]$。例如 $R=160000,p=0.2$，把 $G$ 从 8 提到 16，单组有差异的概率从 83.22% 升到 97.19%，可覆盖的组数却从约 16,645 降到 9,719。前一个指标适合衡量同题探索，后一个指标计量任务覆盖。实际任务的成功率不同，应先逐题算概率再平均；重复采样高度相关时，独立公式会高估多样性。按近期成功率分桶并保留探索配额，可在模型变强后逐步移入难题。

实际训练可以检查动态采样是否改善达到目标分数所需的更新步数。@fig-paper-dapo 的纵轴是 AIME avg@32，紫色为启用动态采样，青色为关闭。沿横向虚线读，两条轨迹抵达同一分数的位置相差数千步。横轴记录训练 step，换算端到端时间还要知道每步为凑够有差异的组额外生成了多少候选，以及这些候选能否并行生成。

![动态采样消融中的训练进度。Yu 等，DAPO，原论文 Figure 6 [[8]](#ref-8)](images/dapo-dynamic-sampling.png){#fig-paper-dapo width=82%}

### 环境状态与策略时效性

@fig-agent-episode 将 read、edit、test、fix 串成一次 episode。代码任务要恢复初始提交、依赖和工具协议，GUI 任务要校验终态，具身任务还要固定重置分布并对齐动作和观测。搜索任务的检索快照和引用判断也属于环境版本。Kimi K2 [[9]](#ref-9) 的工具调用数据与联合强化学习提供了从任务构造到执行反馈的实例。

![修复任务中的动作、日志与终止状态](images/agent-episode.png){#fig-agent-episode}

异步生成缩短训练端等待，也会让长轨迹落后于当前策略。@fig-policy-versions 中训练 worker 已到 v104，队列里 v100、v101、v102 的版本差分别为 4、3、2。$\Delta v=v_t-v_b$ 可作队列统计。真正的动作分布偏移还要看相同状态下的概率比 $\rho_t=\exp(\log\pi_{\rm current}(a_t\mid s_t)-\log\pi_{\rm behavior}(a_t\mid s_t))$。生成时应留存行为 logprob、时间戳、采样配置、重用次数及终止类型。按版本差一刀切还可能优先丢掉执行时间最长的难题。GLM-5 [[10]](#ref-10) 对长程 Agent 任务的异步训练讨论了这类系统依赖。

![同一更新批次中的多版本轨迹](images/policy-versions.png){#fig-policy-versions}

## 数据回流与蒸馏

训练结束时，模型权重只是其中一项产物。经过验证的成功轨迹可以进入示范池，同题好坏候选可以形成偏好对，系统失败记录可用于修复环境。@fig-recycling 的回路从独立评估返回生成器，因而每轮都能追溯是哪种任务、哪个检查点、哪版验证规则改变了回流分布。

![候选数据经过验证、训练与能力反馈的回流路径](images/recycling.png){#fig-recycling}

### DeepSeek-R1 与 Qwen3 的阶段交接

@fig-r1-model-flow 的关键在 Stage 3 的两路输入。DeepSeek-R1 [[11]](#ref-11) 先用少量高质量推理示范冷启动 DeepSeek-V3-Base，再用可验证任务做推理 RL。从 RL 检查点采样候选，经拒绝采样等筛选得到约 60 万条推理数据，混入约 20 万条非推理数据。Stage 3 重新从 **DeepSeek-V3-Base** 做 SFT，再进行面向通用场景的 RL。蒸馏分支用这批约 80 万条数据微调其他基座。图中数据的来源与模型参数的起点是两条独立路径。

![DeepSeek-R1 的检查点、验证与混合示范](images/r1-model-flow.png){#fig-r1-model-flow}

Qwen3 [[12]](#ref-12) 在长推理冷启动和 Reasoning RL 后，用继续 SFT 融合 thinking 与 non-thinking 模式，再进入 General RL。模板中的控制标记使同一个模型可以按条件选择行为，非思考样本提供直接回答的目标，复杂问题可保留长推理或工具辅助轨迹。混合时按条数均衡仍可能由长回答主导 token 平均损失，所以还应分模式审计监督 token 数、输出长度和各自的验证指标。

@fig-paper-qwen3 用虚线分开旗舰模型和轻量模型。上半部的 Reasoning RL 检查点进入 Thinking Mode Fusion，沿箭头继续到 General RL。下半部有自己的 Base Models 入口，同时从上方旗舰模型接收蒸馏信号。因而相同的 thinking / non-thinking 接口可以由两种训练路径得到，统计数据成本时要区分旗舰模型的在线探索与轻量模型的教师监督。

![旗舰模型的四阶段后训练与轻量模型的蒸馏路径。Yang 等，Qwen3 Technical Report，原论文 Figure 1 [[12]](#ref-12)](images/qwen3-post-training.png){#fig-paper-qwen3}

### 专家示范与学生分布

@fig-expert-distillation 中多位专家先在各自任务上生成候选，验证后的轨迹再去重并按能力混合。若不同专家使用不同工具协议或推理格式，要先转换为学生可消费的条件和动作空间。DeepSeek-V3.2 [[13]](#ref-13) 的专家训练与能力整合提供了实际背景，图中四列是通用结构，列数与最终训练权重取决于实现。

![从专长策略的轨迹到通用模型](images/expert-distillation.png){#fig-expert-distillation}

离线蒸馏可以缓存教师回答，训练时由教师前缀决定学生看到的状态。部署时学生可能早一步选错工具，进入示范从未覆盖的状态。On-policy distillation 让学生先采样，再由教师在学生访问的前缀上提供分布或纠正信号。给定相同输入，前者可以多次复用生成成本，后者要协调学生 rollout 与教师评分的时效性。若词表不同，逐 token 的分布对齐还要处理 token 映射，序列级示范则可由学生重新分词。

## 数据配比与动态调度

同一个采样权重可能指文档、token、任务或 episode 的概率。若按样本概率 $s_i$ 选域，域内平均长度为 $\bar L_i$，长期处理 token 占比趋近 $s_i\bar L_i/\sum_j s_j\bar L_j$。两个域同样各占一半样本，若其中一个平均长度是另一个的四倍，它将消耗约 80% 的 token。@fig-cross-stage-controls 的四列说明，配比、调度和批构造跨越训练阶段，改变的是各阶段采样对象和预算单位。

![不同训练阶段共享的配比、调度和训练喂入机制](images/cross-stage-controls.png){#fig-cross-stage-controls}

### 静态域权重与重复曝光

设 $P_i(x)$ 是域 $i$ 内的样本分布，在同一采样单位下，先选域再取样诱导 $P_{\rm train}(x)=\sum_{i=1}^K w_iP_i(x)$。按 token 设定目标比例时，采样器还要补偿各域的平均样本长度。假设五个互斥域共享 20T token 预训练预算，$T_i=w_iT$，$\sum_iw_i=1$。下表保留唯一规模与实际消费两个分母。数学域只占 0.5T 的唯一资产，却要承担 2T 训练量，四次平均曝光会先于总体预算耗尽而出现。

|域|唯一 token（T）|目标权重|训练 token（T）|平均曝光|
|---|---:|---:|---:|---:|
|通用文本|6|50%|10|1.67|
|代码|1.5|20%|4|2.67|
|数学|0.5|10%|2|4.00|
|科学与专业数据|1|10%|2|2.00|
|其他语言及任务|1|10%|2|2.00|
|合计|10|100%|20|2.00|

另一种域划分按语言统计。给定自然频率 $f_i=D_i/\sum_jD_j$ 和温度 $u>0$，使用 $w_i=f_i^{1/u}/\sum_j f_j^{1/u}$。$u=1$ 保留自然分布，$u$ 增大时各域趋向等概率。@fig-temperature-lab 用 90%、9%、1% 的原始三域复算。$u=2$ 时采样率约为 70.3%、22.2%、7.4%，最后一域曝光从两次增加到约 14.8 次。增加采样权重可以提高可见度，同时也要验证低资源语料重复带来的边际收益。

::: {#fig-temperature-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#temperature" title="三个语言域随温度变化的采样率与曝光" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/temperature-lab.png" alt="三个语言域随温度变化的采样率与曝光的默认参数结果" style="display:none">

三个语言域随温度变化的采样率与曝光 · [独立打开实验](images/data-lab.html#temperature)

:::

### 代理训练、损失反馈与配比预测

@fig-mix-methods 将四种决策输入依次展开。静态规则需要语料规模和先验，损失驱动方法需要在线域级统计，预测方法需要多次代理训练，而动态调度还要知道当前处于哪一个阶段。代价结构取决于重新评估配比需要多少次训练，以及验证集是否代表实际目标。

![静态权重、损失驱动、预测驱动和动态配比](images/mix-methods.png){#fig-mix-methods}

DoReMi [[14]](#ref-14) 先按基线配比训练参考模型，再用小代理模型估计各域相对参考模型的超额损失。若一个域本身难以预测，只看绝对损失就可能持续增加它的权重。参考损失给出同样本基线。下列伪代码中的 $e_i$ 对 token 的正超额取均值，指数更新临时放大表现落后的域，小比例均匀混合防止权重退到零。设平滑系数为 $\lambda$，域数为 $k$。更新式 $u_i=w_i\exp(\eta e_i)$、$w_i^+=(1-\lambda)u_i/\sum_j u_j+\lambda/k$ 保证权重和为一。如果两域初始等权，且 $e_1-e_2=0.4$、$\eta=1$，平滑前的权重比会从 1 变成 $e^{0.4}\approx1.49$。主模型使用代理训练期间的平均权重重新采样。

```{.python .chapter-code}
ref = train_reference(baseline_mix)
weights = uniform(domains)
for batch in domain_balanced_batches:
    excess = positive_part(proxy.token_nll(batch) - ref.token_nll(batch))
    e = mean_by_domain(excess, valid_tokens)
    weights = smooth(normalize(weights * exp(eta * e)), uniform(domains))
    update(proxy, sum(weights[i] * mean_token_nll(proxy, batch[i]) for i in domains))
    record(weights)
train_main_model(resample(corpus, mean(recorded_weights)))
```

@fig-paper-doremi 有两组蓝色横条。左边的参考域权重用于训练小参考模型，中央的代理模型借助该基线估计各域的超额损失。右边的横条才是大模型训练时采用的优化配比。中间向下的箭头画出小代理模型，向右传给主训练的是权重，两条路径的产物不同。

![从参考分布、代理优化到主模型重采样。Xie 等，DoReMi，原论文 Figure 1 [[14]](#ref-14)](images/doremi-reweighting.png){#fig-paper-doremi}

@fig-proxy-mixtures 右侧的 RegMix 将配比选择转化成回归。一次代理实验交付一行特征 $\mathbf w$ 和验证损失 $y$，拟合 $\hat y=f(\mathbf w)$ 后再搜索候选单纯形。其关键假设是不同规模下候选配比的排序可迁移。RegMix [[15]](#ref-15) 用 512 个 1M 非嵌入参数的代理模型训练，每个消费 1B token，再在未见配比和更大模型上验证排序。验证损失必须在固定分布上计算，否则换训练配比也换了考题。

![DoReMi 的域级反馈与 RegMix 的跨实验回归](images/proxy-mixtures.png){#fig-proxy-mixtures}

```{.python .chapter-code}
for w in sample_simplex(num_proxy_runs):
    proxy = train_from_common_recipe(corpus, w, fixed_budget)
    rows.append((w, evaluate(proxy, fixed_validation_set)))
fit_rows, holdout = split_by_mixture(rows)
regressor = fit(fit_rows)
check_rank_correlation(regressor, holdout)
best = argmin_over_candidates(regressor, feasible_mixtures)
validate_on_larger_model(best, baseline)
```

在 @fig-paper-regmix 中，每一行代理实验都以 Hacker News、GitHub 和 PhilPapers 的比例作为输入，用 **StackExchange** 上的损失作目标。右下图只画两个比例轴，第三个比例由和为一确定。沿步骤 ③ 到 ④，示例回归器把 22.8%、67.0%、10.2% 选作候选，给出预测损失 5.34。这个数在图上标为 *Predicted*；要知道候选在主模型上的表现，还需真正训练和验证。

![RegMix 的代理实验、回归曲面与候选配方。Liu 等，RegMix，原论文 Figure 3 [[15]](#ref-15)](images/regmix-mixture-search.png){#fig-paper-regmix}

RegMix-D [[16]](#ref-16) 将代理训练的终点扩展为损失轨迹，从不同训练进度估计适合的阶段配比。离线方案在主训练前生成完整配比表，在线方案再使用主训练观测到的损失。该研究在 Pile 的 25B token、1B 参数目标模型上进行评估。代理模型未经历过的长上下文、稀疏路由或全新数据域都会影响外推，因此需要在目标架构上以留出配方验证。在线 RL 另有动态信号，可按最近成功率与单位生成成本调整任务池，监测覆盖率以免持续丢掉高成本的难题。

### 阶段配比与多模态预算

@fig-stage-weights 是显式调度的教学配方。预训练、中间训练和退火阶段的代码权重分别为 15%、25%、25%。若前两阶段预算分别为 20T 和 0.5T，按此配方代码消费反而从 3T 降到 0.125T。这里的四域示例独立于上面的五域账本。Curriculum 安排样本顺序，Annealing 在后段调整学习率或语料，Adaptive Mixing 用反馈在线更新权重，三者可以在一次训练中配合使用。

::: {#fig-stage-weights .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#stage-weights" title="三个阶段内归一化的示例 token 配比" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/stage-weights.png" alt="三个阶段内归一化的示例 token 配比的默认参数结果" style="display:none">

三个阶段内归一化的示例 token 配比 · [独立打开实验](images/data-lab.html#stage-weights)

:::

@fig-lifecycle-weights 再把视角扩展到冷启动、推理 RL、混合 SFT 和 Agent RL。读每一根柱子时要先选择统计单位。预训练横跨语料域，RL 则可按任务族计量。一个既属于数学推理又需要工具的任务，应设置互斥主类别，或分别报告多标签覆盖率。后者的百分比可能超过 100%。

::: {#fig-lifecycle-weights .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#lifecycle-weights" title="跨阶段任务分布的教学示例" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/lifecycle-weights.png" alt="跨阶段任务分布的教学示例的默认参数结果" style="display:none">

跨阶段任务分布的教学示例 · [独立打开实验](images/data-lab.html#lifecycle-weights)

:::

多模态训练可为每个桶保存四个量，即样本数、编码后序列长度、有效目标数和估算计算量。假设文本长 512、图像编码为 1,024 个视觉 token，各一条时图像已占三分之二的位置，视觉编码器的开销还要另加。视频按帧数和分辨率分桶，语音按时长和采样率分桶。Kimi K2.5 [[17]](#ref-17) 的联合视觉语言训练说明，理解模态贡献还需要观察预训练、SFT 与联合 RL 各阶段的混合和任务评估。

@fig-paper-kimi 给出了固定视觉与文本总预算的另一种比较。Kimi K2.5 团队改变视觉数据的引入时刻，以及引入后视觉与文本的比例。上排观察视觉知识、推理和 OCR，下排观察文本知识、推理与代码。在较晚才引入视觉的配置中，部分文本曲线经历下降和恢复。做同预算消融时，账本应同时保存全程累计 token 和各阶段配比，否则两套实验可能具有相同总量，却经历不同的能力演化过程。

![固定视觉与文本预算下，三种注入时间和配比的学习曲线。Kimi Team，Kimi K2.5，原论文 Figure 9 [[17]](#ref-17)](images/kimi-vision-mix.png){#fig-paper-kimi}

## 数据采样与批构造

采样器把目标概率变成一串实际记录，DataLoader 再将这些记录组成设备可执行的批。@fig-stage-loaders 中四行的末端分别是定长 token、带监督区间的序列、带行为概率的经验，以及带噪 latent。仅在入口统一成 dataset 接口，无法替代对这些字段的逐阶段检查。

![预训练、SFT、在线 RL 与扩散训练的消费路径](images/stage-loaders.png){#fig-stage-loaders}

### 索引、分片与可恢复性

在 Megatron Core [[18]](#ref-18) 的 GPTDataset 中，Document Index 指定文档遍历顺序，可包含多个 epoch。Sample Index 保存定长样本的起点及边界位置，Shuffle Index 把读取顺序映射到样本编号。沿 @fig-dataset-indices 从下往上查，读取顺序的第一个元素是 Sample 2，先查它在 token 流上的起止点，再从对应文档分片取数。构建一次索引后可以内存映射和复用，减少每个 worker 重扫大语料的开销。

![从文档顺序到训练样本的随机访问](images/dataset-indices.png){#fig-dataset-indices}

域间按权重采样，域内可先打乱分片、再在有限窗口内打乱样本。窗口太小会保留爬取时间或来源网站的局部相关性，完全随机的物理访问又会削弱顺序读取效率。数据并行的各个 rank 应按全局样本游标分工。保存语料版本、索引哈希、随机种子、当前 epoch 和已消费的全局样本数，才能在 checkpoint 恢复时续接原顺序。若 world size 改变，还需重新分片未消费的后缀。

### Sequence Packing 与样本隔离

令块容量为 $L$，样本长度 $l_i$ 已含所需分隔符。逐条 pad 到 $L$ 需 $nL$ 个位置，若装入 $k$ 个块，则利用率 $\eta_{\rm fill}=\sum_i l_i/(kL)$。@fig-packing-example 的六条样本合计 8,192 个 token。容量为 4,096 时，A、B、D 填满第一块，E、C、F 填满第二块，分配位置从 24,576 降到 8,192。减少的三分之二是空槽，实际加速还取决于 kernel、对齐和通信。

::: {#fig-packing-example .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#six" title="六段序列从逐条 Padding 到两个满块" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/packing-example.png" alt="六段序列从逐条 Padding 到两个满块的默认参数结果" style="display:none">

六段序列从逐条 Padding 到两个满块 · [独立打开实验](images/data-lab.html#six)

:::

顺序装箱只检查当前块能否继续容纳下一段，Best Fit Decreasing 先按长度降序，再选放入后剩余容量最小的可行块。后者会重排样本，实际实现常限定缓冲区大小以控制内存与扰动。@fig-packing-lab 的固定 20 样本在 4K 容量下占 7 块，剩余 1,792 个位置，利用率 93.75%。改成以长样本为主时，超过半块的段无法两两共存，即使换装箱策略也很难消除空槽。

::: {#fig-packing-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#packing" title="相同长度输入下三种装箱策略的容量利用率" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/packing-lab.png" alt="相同长度输入下三种装箱策略的容量利用率的默认参数结果" style="display:none">

相同长度输入下三种装箱策略的容量利用率 · [独立打开实验](images/data-lab.html#packing)

:::



将序列拼在一起后还要处理三个边界。@fig-packed-causal-mask 左图的红色区域表示样本 B 能读取 A，右图用块对角因果掩码隔离两者。变长 attention 可传入各段累积起点，让 kernel 只计算允许的块。需要样本内位置编码时重置 position IDs，并屏蔽从 A 末尾预测 B 首 token 的跨段目标。重置位置编号本身不会切断注意力，对带卷积或递归状态的层还需要在段首重置状态。

![普通因果可见性与按样本隔离的块对角掩码](images/packed-causal-mask.png){#fig-packed-causal-mask}

@fig-agent-mask 再把视角从段边界移到段内角色。此例中推理、工具调用和最终回答带有策略监督，系统消息、用户输入和工具结果只提供条件。此处的 action mask 表示哪些 token 是行为策略实际产生的动作；环境中常见的“哪些动作合法”的掩码具有另一种形状和用途。训练端需分别保存二者。

![Agent 轨迹内部的上下文与动作位置](images/agent-mask.png){#fig-agent-mask}

### 有效监督与计算预算

取系统提示 512、用户任务 256、推理 2,048、工具调用 256、工具返回 8,192、最终回复 512 个 token。定义监督密度 $\eta_{\rm sup}=T_{\rm supervised}/T_{\rm processed}$。在上述全动作监督设定下，$T_{\rm sup}=2816$，$T_{\rm processed}=11776$。@fig-mask-lab 固定相同动作、仅改变返回长度，比较 $2816/(3584+L_{\rm obs})$ 与只监督调用和最终回复的 $768/(3584+L_{\rm obs})$。默认读数分别为 23.91% 与 6.52%。在没有专门优化时，未计入损失的位置仍需参与序列计算，其表示还能通过后续有监督位置接收梯度。

::: {#fig-mask-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#mask" title="工具返回长度对两种监督目标的影响" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/mask-lab.png" alt="工具返回长度对两种监督目标的影响的默认参数结果" style="display:none">

工具返回长度对两种监督目标的影响 · [独立打开实验](images/data-lab.html#mask)

:::



@fig-batch-length 的两批都含四条序列，处理量却分别为 4,096 和 32,768 token。token-based batch 约束 $\sum_{i\in B}l_i\le B_{\rm token}$。对采用样本隔离的全注意力，因果位置对数为 $\sum_i l_i(l_i+1)/2$，可再约束 $\sum_i(a l_i+b l_i^2)\le B_{\rm compute}$，其中 $a,b$ 由架构和成本单位决定。同为 8,192 token，一条长序列的二次项约为八条 1,024 序列的八倍。多卡步时还受最慢 rank 限制，可在长度桶或模态桶内平衡预测成本，同时保留全局域权重。在线 RL 若按长度重排，别丢掉用于计算组内优势的 group ID。

::: {#fig-batch-length .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#batch" title="相同样本数下两种长度分布的 token 预算" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/batch-length.png" alt="相同样本数下两种长度分布的 token 预算的默认参数结果" style="display:none">

相同样本数下两种长度分布的 token 预算 · [独立打开实验](images/data-lab.html#batch)

:::

## 跨阶段数据账本与架构校验

前面的实验分别改变领域权重、监督位置和每题候选数。把它们放进一次训练计划时，需要区分唯一资产、训练读取、模型生成和环境执行。下表采用教学预算，T 和 B 分别为十进制万亿和十亿。本表的 4K、8K 用十进制 4,000、8,000 做计划估算，前面按 4,096 个位置装箱的实验采用二进制容量。

|阶段|计划输入|可核对的消费或产出|另记的指标|
|---|---|---|---|
|Pre-training|五域、10T 唯一 token|20T 训练 token|分域曝光、文档覆盖|
|Mid-training|500B 训练 token|若代码占 25%，消费 125B 代码 token|长程依赖评估、原分布验证损失|
|Cold-start SFT|50K 条 × 4K|200M 处理 token|监督比例、轨迹可执行率|
|Reasoning RL|100K 题 × 16 条 × 8K 输出|1.6M 条轨迹，12.8B 生成 token|逻辑输入、有效组、验证成本|
|Rejection Sampling|从上行按题筛选|按保留率与去重后计数|题目覆盖与难度偏移|
|Mixed SFT|1M 条 × 4K|4B 处理 token|推理与通用监督 token 分开统计|
|Agentic RL|100K 题 × 8 episodes|800K episodes|逐步动作、观察、重试及环境秒数|
|Distillation|离线教师示范或学生在线轨迹|记录教师生成或评分、学生生成及训练量|学生访问状态覆盖|

这里的 12.8B 生成 token 与混合 SFT 的 4B 处理 token 可以来自同一轨迹被两次消费。做容量规划应分别计入两次计算，审计唯一数据时则按血缘去重。若验证器偏爱短解，拒绝采样还会改变长度分布，混合 SFT 的平均 4K 应以筛选后的直方图复核。

### Dense 与稀疏 MoE 的同预算对照

LLMSys-50B Dense 有 64 层，按三层 GDN 加一层 Gated GQA 重复 16 次。LLMSys-500B-A40 采用 48 层 DSA，每层在 256 个路由专家中选 16 个，并启用一个共享专家。两者另有 80B N-gram 表。把完整表或全体专家都乘以 $6T$ 会错误地将查表或未选中的矩阵当作逐 token 乘法。即使用激活 Backbone 参数，也会把输入 Embedding 查表混进矩阵运算。

@fig-cost-lab 使用从仓库 FLOPs 估算器导出的冻结算子系数，固定总 token 预算、全位置 logits 和满长独立序列，可直接拖动长度、选择模型或切换阶段预算。对长度 $L$，全因果项累计 $L(L+1)/2$ 对；DSA 的主注意力累计 $\sum_{t=1}^{L}\min(t,k)$ 对，索引评分仍按全因果对数计算。实验分别乘以每对算术成本，加上与 token 数成正比的算子，再除以 $L$ 得到纵轴读数。4,096 长度时，Dense 和 MoE 已建模的训练算子小计分别为每 token 296.56 和 240.87 GFLOPs。乘以 20T 分别为 $5.931\times10^{24}$ 和 $4.817\times10^{24}$ FLOPs。改为 500B 的中间训练，同长度小计均降为原来的 1/40。增加上下文长度时，两条曲线因 GQA 的可见位置数与 DSA 的索引评分、稀疏选取而呈现不同斜率。

::: {#fig-cost-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#cost" title="两个冻结架构的训练算子小计随序列长度变化" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/cost-lab.png" alt="两个冻结架构的训练算子小计随序列长度变化的默认参数结果" style="display:none">

两个冻结架构的训练算子小计随序列长度变化 · [独立打开实验](images/data-lab.html#cost)

:::



这个算子小计排除了 GDN 分块核心及其反向、重计算、通信和优化器更新。MoE 还需专家分发与汇合，两种架构都要读取 N-gram 表；因此该曲线只回答固定输入下已建模的算术量。切换实验中的架构后，可在当前长度读取逐 token 算子、完整因果位置对和稀疏位置对三项成本。


### 生成、语音与世界模型的训练路线

@fig-model-families 将语言、原生多模态、扩散、语音和世界模型按行展开。沿扩散一行，分辨率与帧数调度会改变 latent 张量尺寸，图像编辑需要源图、编辑指令与目标，之后可以按人类偏好优化或者蒸馏更短的采样路径。语音则需要音频语义对齐、说话人条件和轮次边界，低延迟蒸馏关注可流式生成的输出。相同的“样本数”无法统一这些物理输入。

![五类模型的数据生命周期与可选训练阶段](images/model-families.png){#fig-model-families}

回到抓杯子的视频，动作条件世界模型可使用 $(o_{1:t},a_{t:t+h-1},o_{t+1:t+h})$ 构造预测窗。滑动窗口提高了训练样本数，相邻样本却共享大量帧，所以评估应按 episode 或场景划分。Cosmos 3 [[19]](#ref-19) 的资料展示了语言、视觉、音频与动作的联合处理。账本可按独立场景、轨迹时长、未来窗跨度及闭环任务成功率分别记录覆盖与效果。离线未来预测、模仿学习以及闭环策略改进各自可以使用同一资产的不同视图。

@fig-cosmos-gripper 是 Cosmos 3 官方演示提供的实际输入。任务要求把桌上的花放进红色瓶子，并用图像坐标表示夹爪应经过的位置。此时红瓶与另外两只瓶子的区别是语言条件的一部分，花和夹爪的相对位置则来自像素。这个样例可用来检查目标定位和二维路径；若要学习可执行的物理动作，还需相机标定、深度或机器人状态以及控制时间戳。读者可以在原演示的 *Vision-Language Reasoning* 区域逐点查看轨迹。

![机械臂、目标花朵与容器的输入观测。NVIDIA Cosmos Lab，Cosmos 3 官方轨迹推理样例 [[19]](#ref-19)](images/cosmos-gripper-input.png){#fig-cosmos-gripper width=80%}

## 总结与思考

一份数据资产能提供几种学习信号，取决于构造时保住了哪些条件。代码仓库可以教会模型续写、跨文件检索、模仿修复和依据测试反馈行动；视频可以用于时间对齐、去噪或动作条件预测。检查数据质量时，应能从一次参数更新反查到模型可见的输入、承担损失的位置、产生反馈的规则，以及它们所属的资产版本。

调整配比前，先在账本里写清固定什么。固定总 token 时，增加小域权重会提高重复曝光。固定轨迹预算时，增大每题候选数会提高单组奖励差异概率，却减少题目覆盖。固定有效监督量时，工具返回变长仍会推高计算量。只有把分母、约束和验证指标一起留下，才能判断下一份预算应花在新增语料、更好的示范、更广的任务覆盖，还是更高效的序列组织上。

<style>
@media print {
  .training-data-frame { display:none !important }
  .training-data-print { display:block !important; width:100% }
}
</style>
<script>
(() => {
  const frames = [...document.querySelectorAll("iframe.training-data-frame")];
  function fit(frame) {
    const panel = frame.contentDocument?.querySelector("main");
    if (panel) frame.style.height = Math.ceil(panel.getBoundingClientRect().height + 4) + "px";
  }
  frames.forEach(frame => {
    frame.addEventListener("load", () => fit(frame));
    fit(frame);
  });
  window.addEventListener("message", e => {
    if (e.origin !== location.origin || !e.data?.labHeight) return;
    const frame = frames.find(f => f.contentWindow === e.source);
    if (frame) fit(frame);
  });
})();
</script>

## 参考与引用

1. []{#ref-1}**技术报告** Penedo 等，[**The FineWeb Datasets**](https://arxiv.org/abs/2406.17557)，2024
2. []{#ref-2}**原始论文** Li 等，[**DataComp-LM: In Search of the Next Generation of Training Sets for Language Models**](https://arxiv.org/abs/2406.11794)，2024
3. []{#ref-3}**技术报告** Qwen Team，[**Qwen3.5-Omni Technical Report**](https://arxiv.org/abs/2604.15804)，2026
4. []{#ref-4}**原始论文** Hoffmann 等，[**Training Compute-Optimal Large Language Models**](https://arxiv.org/abs/2203.15556)，2022
5. []{#ref-5}**技术资料** Ai2，[**Olmo 3: Charting a Path Through the Model Flow**](https://allenai.org/blog/olmo3)，2025
6. []{#ref-6}**原始论文** Singhal 等，[**Priming Base Models for Agentic Post-Training**](https://arxiv.org/abs/2610.22019)，2026
7. []{#ref-7}**官方文档** Hugging Face，[**TRL SFT Trainer**](https://huggingface.co/docs/trl/sft_trainer)
8. []{#ref-8}**原始论文** Yu 等，[**DAPO: An Open-Source LLM Reinforcement Learning System at Scale**](https://arxiv.org/abs/2503.14476)，2025
9. []{#ref-9}**技术报告** Kimi Team，[**Kimi K2: Open Agentic Intelligence**](https://arxiv.org/abs/2507.20534)，2025
10. []{#ref-10}**技术报告** GLM Team，[**GLM-5: from Vibe Coding to Agentic Engineering**](https://arxiv.org/abs/2602.15763)，2026
11. []{#ref-11}**技术报告** DeepSeek-AI，[**DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning**](https://arxiv.org/html/2501.12948v1)，2025
12. []{#ref-12}**技术报告** Yang 等，[**Qwen3 Technical Report**](https://arxiv.org/abs/2505.09388)，2025
13. []{#ref-13}**技术报告** DeepSeek-AI，[**DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models**](https://arxiv.org/abs/2512.02556)，2025
14. []{#ref-14}**原始论文** Xie 等，[**DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining**](https://arxiv.org/abs/2305.10429)，NeurIPS 2023
15. []{#ref-15}**原始论文** Liu 等，[**RegMix: Data Mixture as Regression for Language Model Pre-training**](https://arxiv.org/abs/2407.01492)，2024
16. []{#ref-16}**原始论文** Zhao 等，[**RegMix-D: Dynamic Data Mixing via Proxy Training Trajectories**](https://arxiv.org/abs/2606.18663)，2026
17. []{#ref-17}**技术报告** Kimi Team，[**Kimi K2.5: Visual Agentic Intelligence**](https://arxiv.org/abs/2602.02276)，2026
18. []{#ref-18}**官方源码** NVIDIA，[**Megatron Core · GPTDataset**](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.0/megatron/core/datasets/gpt_dataset.py)，core_v0.12.0
19. []{#ref-19}**技术资料** NVIDIA，[**Cosmos 3: Omnimodal World Models for Physical AI**](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)，2026
20. []{#ref-20}**技术报告** Team Olmo 等，[**Olmo 3**](https://arxiv.org/abs/2512.13961)，2025
