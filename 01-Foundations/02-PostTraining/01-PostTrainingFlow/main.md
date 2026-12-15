<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.1 后训练与学习范式

给一个已经会做乘法的 LLM 输入「请计算 $17\times24$，并解释计算过程」。它可能给出算式，也可能顺着题干续写一张练习卷。即便它答出 408，产品仍可能要求它遵循输出格式、在不确定时调用工具、拿到工具结果后继续推理。后训练要让这些行为在合适的输入下可靠地出现。

@fig-roadmap 从这个问题开始。中间两框依次回答谁提供学习信号、怎样把这些信号组织成训练流程。沿绿色 Scaling 框向下看，当候选答案需要当场生成、验证器需要逐个打分，训练规模便同时受生成、反馈与更新三个环节约束。

![后训练导论的五个技术问题](images/post-training-roadmap.png){#fig-roadmap width=63%}

## 从预训练到后训练

以自回归 LLM 为例，预训练根据已有前缀预测下一个 Token。大规模语料里既有陈述和推理，也有题集、对话和代码。后训练进一步指定任务分布、角色和成功条件，让模型在遇到特定输入时更常选择合适的输出与行动。

### 同一道题，三种行为

以下是教学示意。基础模型（Base Model）可以把题干当作练习册的一部分，续写「下面还有几道类似的题……」。指令模型（Instruction Model）可以回答「把 24 拆成 20 和 4，乘积相加得到 408」。推理模型（Reasoning Model）还可能展开 $17\times20=340$、$17\times4=68$，最后用 $408\div24=17$ 反向检查。基础模型也可能直接答对，推理模型的长解释也可能出错。三个例子展示的是不同训练目标如何改变行为分布。

把任务改成「提交乘法函数，返回值必须是整数」，答案就成了待运行的程序。再加上「可以使用计算器核对」，成功还取决于工具选择、参数构造和对结果的使用。任务扩展到可验证行为后，训练数据便可以包含单元测试结果、工具返回和环境终态。

| 比较维度 | 预训练 | 后训练 |
|---|---|---|
| 主要目标 | 建模数据分布、学习通用表示 | 改善指定任务的能力和行为 |
| 数据来源 | 大规模文本、代码等语料 | 人类、教师、策略采样、验证器、环境 |
| 学习信号 | 语料中的下一个 Token | 目标 Token、相对偏好、奖励、教师概率 |
| 样本生成 | 语料通常提前准备 | 可以离线准备或动态获取 |
| 评价方式 | 验证 Loss、Perplexity、通用能力评测 | 指令遵循、解题正确率、任务成功率、能力回归 |
| 主要计算 | 前向、反向和更新 | 按配方组合生成、打分、前向、反向与更新 |

两阶段都可能改变知识和能力。领域示范可以补充模型掌握不足的知识，预训练语料也可能包含多步推理。Alignment 关心模型行为与人类意图、偏好和约束的一致性。后训练还涵盖针对任务正确率、工具执行和长期交互的学习，即使这些任务可以直接由程序验证。

下文以 **LLMSys-50B Dense** 作为教学策略或学生，以 **LLMSys-500B-A40 MoE** 作为较大模型和教师的扩展案例。两者是全书的参考配置，名称对应 Backbone 规格。以下行为和概率算例采用教学设定。

## 后训练的学习范式

同一道乘法题可以变成一条标准示范、一组回答偏好、一批带奖励的 Rollout，或一组教师概率。统一记输入为 $x$，模型参数为 $\theta$，生成策略为 $\pi_\theta$。顺着训练记录找出样本由谁生成、学习信号挂在哪里，就能区分四种范式。

### 监督学习与偏好学习

@fig-demo-pref 上半部从输入 $17\times24$ 连到标准示范 408，再连到目标 Token 预测。设示范为 $y^*=(y_1^*,\ldots,y_T^*)$，用链式法则分解自回归概率，对一条示范的负对数似然是

$$
\mathcal L_{\rm SFT}
=-\log\pi_\theta(y^*\mid x)
=-\sum_{t=1}^{T}\log\pi_\theta(y_t^*\mid x,y_{<t}^*).
$$

训练时条件前缀来自已给定的示范。对话 SFT 常让输入和历史消息参与上下文计算，在指定的助手位置计算 Loss。若要学习「解释计算过程」，示范也需写出拆分步骤，只提供 408 直接监督的是短答案。这类目标覆盖 SFT、指令微调以及对专家动作的行为克隆。

![监督示范与成对偏好的两种学习信号](images/demonstration-and-preference.png){#fig-demo-pref}

沿下半部，同一个 $x$ 对应两条候选。若 A 有正确算式和解释，B 只写结果，按「解释过程」的准则可标记为 $y^+=A\succ y^-=B$。若任务只要求结果，两条回答可能打平。训练奖励模型时，可以用 $\sigma(r_\phi(x,y^+)-r_\phi(x,y^-))$ 表示偏好概率，其中 $\sigma$ 是 Logistic 函数，$r_\phi$ 是标量打分函数。只要分差相同，给两者加上同一常量对偏好概率没有影响。DPO 则利用两条回答相对于参考策略的对数概率变化直接更新策略。KTO 等方法可以使用单条回答的可取性标签。[[1]](#ref-1) [[16]](#ref-16)

### 强化学习与知识蒸馏

@fig-rl-kd 上半部从策略生成开始，评价模块将行为转成回报。若验证器能解析最终数值，可以给 408 记 1 分，其他答案记 0 分。将二值奖励代入 $J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y)$，右侧正好是该题的通过概率。一般情况下，训练所求的是跨输入的平均回报：

$$
J(\theta)=\mathbb E_{x\sim\mathcal D}
 \big[\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]\big].
$$

奖励可来自人类偏好训练出的模型（RLHF），也可来自答案等价判定或单元测试（RLVR）。若验证器只检查末尾数值，错误推导恰好得到 408 也能得分。任务变成调用计算器后，轨迹还包含调用参数、工具观测、重试和最终提交。外部观测改变下一步可见的状态，终态回报还需要归因到此前的策略动作。工具返回要留在上下文中，并和策略生成的动作分别记录。Agent Lightning 的轨迹分解展示了这种执行与学习接口。[[2]](#ref-2) [[3]](#ref-3)

![上半部为强化学习闭环，下半部为逐 Token 的教师与学生分布](images/reinforcement-and-distillation.png){#fig-rl-kd}

下半部柱子对应同一前缀下四个候选 Token。若学生和教师共享输出词表，可以用 Forward KL 比较概率 $p_S$ 和 $p_T$。令 $v$ 枚举词表，教师固定时有

$$
D_{\rm KL}(p_T\Vert p_S)=
\sum_v p_T(v)\log\frac{p_T(v)}{p_S(v)}
=-\sum_v p_T(v)\log p_S(v)-H(p_T).
$$

教师熵 $H(p_T)$ 对学生是常数，因此最小化该 KL 等价于最小化软目标交叉熵。例如教师给四个 Token 的概率是 $(0.65,0.23,0.08,0.04)$，师生即使首选相同，学生仍可从其余概率看出第二种续写有多可取。只保存教师生成的文本时，可以把它当作硬目标做 SFT，这也是序列蒸馏的一种做法。逐 Token 匹配需要可比的前缀与输出事件，词表不同时可采用文本序列监督。[[4]](#ref-4)

### 学习信号与采样分布

Offline 和 Online 描述候选数据是否随训练继续获取。On-Policy 和 Off-Policy 描述采样所用的行为策略与目标策略是否相符。若从 $\pi_k$ 采样后用同一批轨迹更新多步，后几步已有策略差异。异步数据即便刚生成，也可能使用较旧权重。判断时要知道行为策略的版本和采样设置。

| 训练方式 | 样本或前缀来自哪里 | 更新所用信号 |
|---|---|---|
| SFT | 人类或教师的示范 | 给定的目标 Token |
| Offline DPO | 提前生成、排序的回答对 | 相对偏好 |
| 在线 RL | 当前或较早策略生成的轨迹 | 奖励、回报或优势 |
| Offline KD | 固定的教师轨迹或预先准备的前缀 | 示范或教师分布 |
| On-Policy KD | 学生策略自己访问的前缀 | 教师在该前缀上的分布 |

On-Policy KD 的区别在于教师在哪些前缀上评分。学生若把 24 错拆成 20 和 3，教师可以在学生实际走到的上下文里指导下一步，例如先核对拆分。始终沿教师示范前缀训练时，这种状态可能从未出现。GKD 研究将学生生成的序列交给教师评分，并比较不同的分布距离。[[5]](#ref-5)

### 学习目标与参数更新方式

Full Fine-Tuning、LoRA、Adapter 和 QLoRA 决定哪些参数能动、以什么形式动。用同一批乘法示范，可以更新全部可训练权重，也可以冻结基座 $W$，只学习低秩增量 $BA$。目标 Token 决定的监督位置相同。

同样的低秩参数化可以用于偏好学习或 RL。前向、反向和生成的要求仍由学习配方决定。例如在线 RL 仍要执行生成和反馈，LoRA 主要改变可训练参数、优化器状态和权重管理。第 3.3 节将展开这些实现。

## 大模型后训练流程

一个模型可以先用示范形成可用的任务接口，再通过偏好或可验证奖励改进表现。也可以让不同领域先形成各自的专家，最后把能力整合到学生策略。比较公开流程时，应追踪每一阶段从哪里取数据、初始化哪个模型、输出哪种训练产物。

### InstructGPT：从人类示范到偏好优化

@fig-rlhf 中先用人类示范得到 SFT 模型，再对同一提示的候选回答收集排序，训练单独的 Reward Model。奖励模型给新生成的回答打分，据此进行 PPO 更新。左侧箭头表示 SFT 权重直接初始化策略。策略训练还用 KL 约束与 SFT 参考策略的偏离。InstructGPT 原文图 2 显示了示范数据、排序数据和在线策略输出之间的关系。[[6]](#ref-6)

![经典 RLHF 的 SFT、奖励建模和策略更新](images/classic-rlhf.png){#fig-rlhf}

如果已有成对数据，可以选择 DPO 路径，在这些回答上直接更新策略。离线 DPO 步骤无需一边更新一边在线生成并调用奖励模型，准备候选和偏好标签仍有成本。Tulu 3 将 SFT、DPO、RLVR 放进一个配方，示范了用偏好改善通用表现、用可验证奖励加强指定能力的组合。[[1]](#ref-1) [[7]](#ref-7)

### DeepSeek-R1：把规则奖励接到推理采样上

@fig-r1 左列从 DeepSeek-V3-Base 直接进入 Reasoning RL，得到 R1-Zero。训练使用可验证的准确性及格式奖励，报告观察到推理变长和反复检查等行为，也记录了语言混用与可读性问题。冷启动 SFT 给右列的 R1 路径提供了一批格式良好的长推理示范，用来改善后续探索的起点。[[8]](#ref-8)

![DeepSeek-R1-Zero 与 DeepSeek-R1 的两条后训练路线](images/reasoning-rl-routes.png){#fig-r1}

沿右列向下，第一段 RL 之后，用推理 Checkpoint 生成多条轨迹并筛选，再和非推理示范一起构成监督数据。虚线传递的是数据。技术报告中这一轮 SFT 重新从 DeepSeek-V3-Base 微调，然后执行覆盖推理及通用偏好的第二段 RL。拒绝采样在这里提供筛选后的示范。报告还给出了用 R1 样本对较小 Qwen 和 Llama 模型进行监督微调的蒸馏路线。[[8]](#ref-8)

代码任务可把单元测试接到同样的反馈路径。模型提交乘法函数后，隔离的验证器检查零、负数等约定行为。测试覆盖决定奖励能区分哪些解法，筛选后的数据也会继承这一覆盖范围。

### 多领域专家与 Agent 能力整合

数学、代码和工具交互的训练样本、判定机制与执行时间差别很大。独立训练专家允许每个领域使用自己的数据、验证器和探索预算。MiMo-V2-Flash 先从 SFT 模型出发，通过领域专用训练得到 Search Agent、Code Agent、Math 等教师，再让统一学生在自身轨迹上获得教师的 Token 级反馈，并纳入任务级奖励。[[9]](#ref-9)

@fig-mopd 的中部堆叠框是各领域教师，右边 Student Rollout 中的 Token 来自学生。读图时分别追踪两条橙色回路。上方的 outcome reward 读取整条输出，下方的教师在学生访问的前缀上计算 Token 级反馈，图中的 Reverse KL 以学生概率作为加权分布。若把 LLMSys-500B-A40 MoE 用作教师、LLMSys-50B Dense 用作学生，可以分别用数学、代码和工具调用回归比较蒸馏前后的模型。学生有自己的容量和采样分布，各专家的收益未必都能在整合后保留。MiMo 报告表 7 中，学生的 AIME 2025 从 89.3 升至 94.1，LiveCodeBench 从 77.5 升至 83.2，Creative Writing 则从 90.1 降至 86.2。这里采用报告各自的评分口径，横向比较同一测试的蒸馏前后值。[[9]](#ref-9)

![从 SFT、领域专家训练到多教师 On-Policy 蒸馏（MiMo-V2-Flash 技术报告图 3）](images/mimo-mopd.png){#fig-mopd}

## 后训练与 Scaling

@fig-scaling 左栏改变预训练模型、语料和计算量，中栏将新增预算花在后训练数据、Rollout 和更新上，右栏把额外计算花在一个待求解的请求上。左、中两列产生新的 Checkpoint。常规 Test-Time Scaling 固定权重，改变思考长度、候选数、搜索或验证预算。[[10]](#ref-10)

![预训练、后训练与测试时 Scaling 的资源和目标](images/scaling-stages.png){#fig-scaling}

### 模型、数据、探索和更新预算

同样做数学 RL，换一个更强的起始策略会改变它能采到的解法。扩大题库可能增加任务覆盖，也会带来不同的难度分布。增加每题 Rollout 数有机会找到罕见解法，增加更新预算则影响样本被利用的次数和方式。

| 扩展维度 | 改变什么 | 解释收益时检查什么 |
|---|---|---|
| Model Scaling | 起始模型规模和能力 | 初始正确率、失败类别、单位生成代价 |
| Data Scaling | 问题数、领域、难度、质量 | 独立题数、重复率、各难度的覆盖 |
| Exploration Scaling | 候选数、生成长度、搜索预算 | 首次成功、混合奖励组比例、截断率 |
| Learning Scaling | 更新轮数、样本复用、训练计算 | 独立验证表现、样本年龄、优化稳定性 |

扩展训练预算时，可固定测试时的输出上限、解码配置和评分协议，比较不同 Checkpoint。固定 Checkpoint 做 Best-of-$K$ 则要看系统能否从候选中挑出正确解。数学题有可靠验证器时更接近理想选择，上线时没有答案键的任务还需要测选择器的误判。

### Rollout 的发现概率与生成规模

固定题目和策略，假设各次采样独立，单次正确概率为 $p$。$K$ 次全错的概率为 $(1-p)^K$，取补事件得到

$$
P_{\rm hit}(K)=1-(1-p)^K,\qquad
P_{\rm hit}(K+1)-P_{\rm hit}(K)=p(1-p)^K.
$$

每增加一次采样，只有先前全错且这次答对，才能带来首次成功。$p=10\%$ 时，$K=4,16,64$ 分别约为 34.4%、81.5%、99.9%。还可以改为共享分支结构。令每 $m$ 条候选复用一个潜在解法，该组内成败完全相同，组与组独立，则独立尝试数为 $E=\lceil K/m\rceil$。$K=16,m=4$ 时概率回到 34.4%。这是极端相关模型，用以观察重复分支的代价。固定题目和策略用独立随机数完整解码时，采出重复文本本身并不破坏独立性。

<iframe src="images/post-training-lab.html#rollout" title="Rollout 发现概率与生成预算" style="width:100%;height:900px;border:0;display:block"></iframe>

[打开 Rollout 预算实验](images/post-training-lab.html#rollout)

设一轮有 $B$ 个 Prompt，每题 $G$ 条 Rollout，长度 $L_{i,j}$ 只数生成 Token，$\bar L$ 为所有轨迹平均长度。对各题的各条轨迹求和：

$$
N_{\rm rollout}=\sum_{i=1}^B\sum_{j=1}^G L_{i,j}=B\,G\,\bar L.
$$

用 LLMSys-50B Dense 做教学策略，$B=128,G=16,\bar L=1024$ 时得到 2,048 条轨迹、2,097,152 个生成 Token，每题 16,384 Token。相对同样 128 题、每题单轨迹 512 Token 的基线是 $32\times$。选择 LLMSys-500B-A40 MoE 后，结构从 Dense FFN 变为包含路由和专家的 FFN，Token 数仍由同一组输入决定。单位 Token 的模型计算与这一工作量计数应分别核算。Prefill、奖励评价、重算 Log Probability 和反向训练各有自己的工作量。

### 实验论文里的规模收益

ScaleRL [[11]](#ref-11) 以累计训练算力为横轴观察验证回报，在稳定配方中用有上限的曲线拟合，并用延长训练的点检验外推。@fig-scalerl 应沿横轴比较拟合段和延长训练段。曲线趋平后，继续增加算力的边际收益变小。原图左侧是同分布验证集平均通过率（mean@16），右侧是下游 AIME 2024。8B Dense 的验证曲线拟合到约 50,000 GPU 小时，再延长到约 100,000 GPU 小时做检验。论文还对比了 Scout MoE 和不同 Batch Size，外推结果依赖模型、配方和验证集。

![不同规模策略在延长 RL 训练后的验证曲线（Khatri 等，原论文图 1）](images/scalerl-compute.png){#fig-scalerl}

Tan 等 [[12]](#ref-12) 用 Qwen2.5 的 0.5B 至 72B 模型研究数学 RL。@fig-rl-scaling 上排以小模型的实验拟合来预测留出的 72B，下排用单模型的早期轨迹预测收敛表现。论文以 $1-\text{PassRate}$ 衡量测试损失，还比较了计算受限、独立题量受限和数据复用的配置。两项研究的纵轴及训练成本记账方式各有定义。

![数学 RL 的跨模型与单模型收敛预测（Tan 等，ACL 2026 论文图 1）](images/rl-scaling-qwen.png){#fig-rl-scaling}

IsoCompute Playbook [[13]](#ref-13) 把采样预算近似为每批题数、每题候选数与顺序迭代数的乘积，再研究固定预算的分配。把一组采样用来覆盖新题，和用来给一道难题寻找第一条有效轨迹，会产生不同的训练信号。任务难度、起始策略以及优化平均正确率还是多样本指标，都会影响最合适的分配。判断某条 Scaling 曲线能否指导下一轮训练，应同时查预算口径、评估指标、采样策略和奖励条件。

## 后训练的挑战与系统需求

新增轨迹只有在能提供可利用的学习信号、及时完成验证并进入更新时，才会转化为有效训练。失败可能发生在奖励定义、采样分布，也可能发生在系统各环节的速率匹配上。

### 算法稳定性：奖励、熵与长度

奖励投机发生在代理分数与真正目标之间有缺口时。比如「包含正确数值」比「给出有效推导并遵守格式」容易检测，也会给碰巧写出 408 的错误推导加分。Gao 等以一个较强的奖励模型作为受控实验中的评价基准，观察到持续提高代理奖励会使基准奖励出现回落。训练奖励和独立评测有必要同时观察。[[14]](#ref-14)

@fig-dapo 左侧记录 AIME 准确率，右侧记录生成概率的熵。DAPO 对照中，早期熵快速收缩时，同题候选趋于相似，可探索的解法减少。熵是诊断量，还需看长度、截断和通过率。如果输出变长，可能增加有效验证，也可能只是重复。Loss 的序列聚合、长度上限与截断奖励都会改变这种行为。[[15]](#ref-15)

![两种剪切设置下的 AIME 准确率和 Actor 熵（Yu 等，原论文图 2）](images/dapo-entropy.png){#fig-dapo}

这组对照能提示探索退化。定位其他故障时，需要把候选长度、验证通过率和旧任务回归等读数放回各自的训练阶段来比较。

| 现象 | 训练中发生什么 | 可观测读数 |
|---|---|---|
| Reward Hacking | 代理分数升高，实际目标没有同步改善 | 训练奖励与独立评测分叉 |
| Reward Sparsity | 大量样本获得相同或延迟的回报 | 非零奖励比例、混合奖励组、终态成功率 |
| Entropy Collapse | 策略过早集中到少量动作和解法 | Token 熵、同题轨迹多样性 |
| Length Bias | 评分或 Loss 聚合给不同长度的输出施加不同激励 | 按长度分桶的正确率、截断率 |
| Distribution Shift | 训练数据与实际访问状态不同 | 学生自生成错误、版本差、分域指标 |
| Catastrophic Forgetting | 学习新领域时旧能力退化 | 固定旧任务集的逐阶段回归 |

### 采样效率：找到正确解与获得组内差异

@fig-rewards 每组八条轨迹。全错与全对组的奖励各自相等，减去组均值后都为零。中间组有三个 1 和五个 0，减去均值 $3/8$ 后分别为 $5/8$ 和 $-3/8$。这是 GRPO 类方法中组内比较的直观来源。若再做标准差归一化，要显式处理零方差。常量组缺少这一项相对奖励信号，其他目标项仍可能产生梯度。[[2]](#ref-2) [[15]](#ref-15)

![组内二值奖励的三种结果](images/reward-groups.png){#fig-rewards}

沿用独立尝试模型，奖励有差异的事件是「既有成功又有失败」：

$$
P_{\rm mix}(E)=1-(1-p)^E-p^E,\qquad E=\lceil G/m\rceil.
$$

$p=0.1,G=8,m=1$ 时，至少一个成功和获得混合组的概率几乎重合（约 57.0%）。把 $p$ 增大到 1，发现概率到 100%，混合组概率降到 0。固定总候选数 $C$，平均能得到 $\lfloor C/G\rfloor P_{\rm mix}$ 个混合组。每题采样更多会提高难题采到成功轨迹的机会，同时减少批内能覆盖的问题。下面的实验可看到两种收益何时分开。

<iframe src="images/post-training-lab.html#signal" title="难度、组宽与有效奖励组" style="width:100%;height:820px;border:0;display:block"></iframe>

[打开组内学习信号实验](images/post-training-lab.html#signal)

下面从同一组参数复算发现概率、平均混合组数与 Token 预算。

~~~python
from math import ceil

p, prompts, rollouts, mean_tokens = 0.10, 128, 16, 1024
shared = 1
attempts = ceil(rollouts / shared)
hit = 1 - (1 - p) ** attempts
mixed = hit - p ** attempts
print(f"hit={hit:.4%}, expected mixed groups={prompts * mixed:.2f}")
print(f"generated tokens={prompts * rollouts * mean_tokens:,}")
# hit=81.4698%, expected mixed groups=104.28
# generated tokens=2,097,152
~~~

从训练日志估计难度时，记录逐题成功次数、采样策略和总生成量。若一个区间几乎总是全错，可比较更强起点、提高每题采样或加入较易题的效果。若几乎总是全对，补采同类轨迹主要增加工作量。动态采样会改变训练见到的题目分布，回归测量仍需覆盖被过滤的任务。

### 训推协同：生成、验证与更新的背压

@fig-loop 要顺时针阅读。Rollout 执行自回归生成，Reward 读取答案或执行环境后给出回报，Advantage 将它变成相对基线的学习信号，Policy Update 对序列做前向、反向和更新，随后发布新版本。SFT 可预先准备输入与目标并进行批处理。在线 RL 要在每轮满足生成和反馈的依赖。

![在线 RL 的 Rollout、Reward、Advantage 和 Policy Update 闭环](images/online-rl-loop.png){#fig-loop}

生成端同一序列要逐 Token 解码，训练端已知整条轨迹，可以并行处理各位置再算梯度。对同步组批，最慢的长回答或工具调用可阻塞整轮。异步流水可以重叠不同批次，但采样权重可能已落后于训练权重。轨迹可带行为版本、有效 Token 掩码、采样 Log Probability 和奖励版本，以定位分布偏移。

对可重叠的三个专用阶段，用 $\mu_g,\mu_r,\mu_u$ 表示每秒可处理的完整轨迹数。稳定产出上限由三者的最小值限制。令前两阶段向学习侧的持续供给为 $\lambda=\min(\mu_g,\mu_r)$。在反馈供给恒定、空队列起步的流体近似下，无界缓冲的积压为 $Q(t)=(\lambda-\mu_u)_+t$。有界缓冲填满后，上游要降速、等待或按规则舍弃。$Q/\mu_u$ 估计排队时间，策略版本差还取决于这段时间内实际发布了几次权重。

<iframe src="images/post-training-lab.html#pipeline" title="合成训推时间线、吞吐与队列背压" style="width:100%;height:900px;border:0;display:block"></iframe>

[打开训推背压实验](images/post-training-lab.html#pipeline)

实验以三批等量轨迹对照同步执行和各阶段可重叠的时间线，同时给出流体积压。默认每批 32 条，生成、检查和更新速率分别为 16、32、8 条/秒。首批分别用 2、1、4 秒，同步序列 7 秒一批。流水稳态上限为 8 条/秒，计划供给的 16 条/秒中有一半超出学习能力。持续供给后 10 秒累积 80 条。切到工具调用，实验在每批反馈中加入等待，并从同一时间线重算反馈服务率和背压。

系统还需要为不同角色分配计算与驻留资源。Actor 生成轨迹并接受更新，PPO 中的 Critic 估计价值，Reference 提供概率基准，Reward Model 打分，Teacher 为学生访问的前缀提供监督。规则奖励可以由程序执行，组相对优势可以用同题采样构造，教师可能只参与蒸馏。分析实际系统时，先列出各阶段读取的模型和等待的输入，再结合尾延迟、队列深度、策略版本差和独立评测诊断。第 13 章会把闭环展开为后训练系统架构。

### 持续学习：在获得新能力时保留旧能力

数学 RL 可能提高推理正确率，同时改变回答长度、工具使用频率和通用指令遵循。仅比较数学得分会错过这些变化。可从同一父模型分出训练路线，冻结评测协议，逐阶段记录数学、代码、工具和通用任务的能力变化，再观察混合训练、蒸馏或回放能否维持已有能力。

把新技能交给专业教师能缓解单次 RL 面临的任务干扰，学生整合时仍需权衡容量与数据配比。循环利用模型自己的结果时，上一轮的成功轨迹应经过独立验证，失败轨迹也应能追溯到数据、验证器和环境版本。否则奖励器的偏差可能在每一轮自我改进中被放大。

## 总结与思考

后训练从已有策略出发，把示范、相对偏好、回报和教师分布转化为参数更新。配方决定样本怎么产生、学习信号覆盖哪些状态，也决定何时调用哪些组件。对于同一批 128 道题，每题生成 16 条、平均 1,024 Token 的轨迹，需要约 210 万 Token。能从这些结果中学到多少，还要看候选是否多样、验证是否可信、学习侧能否及时消费。决定下一笔算力用来覆盖更多题、增加每题探索还是多做更新之前，先用独立评测和闭环读数定位真正受限的环节。

## 参考与引用

下列论文和技术报告提供训练流程、实验曲线和统计口径。

1. []{#ref-1}**研究论文** Rafailov 等，[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)，NeurIPS 2023。
2. []{#ref-2}**研究论文** Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Large Language Models](https://arxiv.org/abs/2402.03300)，2024。
3. []{#ref-3}**研究论文** Luo 等，[Agent Lightning: Train ANY AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680)，2025。
4. []{#ref-4}**研究论文** Hinton、Vinyals、Dean，[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)，2015。
5. []{#ref-5}**研究论文** Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)，ICLR 2024。
6. []{#ref-6}**研究论文** Ouyang 等，[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，NeurIPS 2022。
7. []{#ref-7}**技术报告** Lambert 等，[Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124)，2024。
8. []{#ref-8}**技术报告** DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)，2025。
9. []{#ref-9}**技术报告** Xiaomi LLM-Core Team，[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)，2026。
10. []{#ref-10}**综述** Lai 等，[A Survey of Post-Training Scaling in Large Language Models](https://aclanthology.org/2025.acl-long.140/)，ACL 2025。
11. []{#ref-11}**研究论文** Khatri 等，[The Art of Scaling Reinforcement Learning Compute for LLMs](https://openreview.net/forum?id=FMjeC9Msws)，ICLR 2026。
12. []{#ref-12}**研究论文** Tan 等，[Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study in Mathematical Reasoning](https://aclanthology.org/2026.acl-long.1444/)，ACL 2026。
13. []{#ref-13}**研究论文** Cheng 等，[IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL](https://proceedings.mlr.press/v306/cheng26n.html)，ICML 2026。
14. []{#ref-14}**研究论文** Gao、Schulman、Hilton，[Scaling Laws for Reward Model Overoptimization](https://proceedings.mlr.press/v202/gao23h.html)，ICML 2023。
15. []{#ref-15}**研究论文** Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)，NeurIPS 2025。
16. []{#ref-16}**研究论文** Ethayarajh 等，[KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)，ICML 2024。
