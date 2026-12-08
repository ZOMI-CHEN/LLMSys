<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.1 Scaling Law

::: {.source-credit}
By: 侯宇博, ZOMI
:::

假设我们有一笔算力预算，想让大模型完成更多任务。可以训练一个更大的模型，也可以让较小的模型看更多数据。还可以把算力留到上线以后，为一道难题多生成几份候选、检索外部资料，或让多个 Agent 同时工作。几种做法消耗算力的时点、改善质量的机制和受到的系统约束各不相同。本节沿模型从学习到执行的过程，分析每个阶段的新增计算能换来什么，以及怎样找出值得投入的那一部分。

## Scaling Law 的发展与演进

过去，增加参数、训练数据和预训练算力是提升语言模型能力的主要手段。后来，后训练开始用额外的采样和反馈优化策略，推理时又可以把预算用在一道具体题目上。进入 Agent 系统，资源还可以投向检索、环境执行和协作。@fig-overview 展示了五个阶段各自扩展的对象。

![从预训练扩展到智能系统的五种资源投入](images/overview.png){#fig-overview width="70%"}

@fig-timeline 以 Epoch AI 的 Notable AI Models 数据 [[1]](#ref-1) 为底稿。蓝线连接 2020–2026 年每年已有训练算量记录的语言类模型中的最大值，纵轴为对数。每个点受披露覆盖和估算口径影响，2026 年只统计到下载日。绿色标注标出研究开始量化的代表性问题。读图时把蓝线当作训练预算的历史背景，后训练、推理与协作的收益分别要看后文对应的实验指标。

![训练计算量的历史趋势与 Scaling 研究演进。蓝线为 Epoch AI 数据中的年度观测最大值，绿字为研究里程碑](images/scaling-trend.png){#fig-timeline}

在预训练阶段，LLM 通常采用自监督学习。对于主流的自回归语言模型，训练任务是根据前缀预测下一个 token。@fig-next-token 展示了这个过程。模型输出词表上的概率分布，训练时用文本实际出现的下一个 token 取损失，推理时才根据解码策略选取输出。

![下一 token 预测。前缀经过模型得到词表概率分布](images/01ScalingLaw04.png){#fig-next-token}

设验证集中有 $m$ 个预测位置，位置 $t$ 的真实 token 是 $x_t$。平均交叉熵为 $L=-m^{-1}\sum_{t=1}^{m}\log p_\theta(x_t\mid x_{<t})$，单位为 nat/token。给真实 token 分配更高概率会降低损失，即使排名第一的 token 没有变化。采用同一验证集、分词器和计数口径时，交叉熵可用来比较连续的训练改进。

Kaplan 等 [[2]](#ref-2) 发现，在控制数据、模型或计算量的实验条件下，交叉熵可以随资源变化而近似服从幂律。这使资源投入的收益在实验区间内可以估计，也让固定预算下如何分配资源成为一个可计算的问题。

| Scaling 扩展范式 | 可增加的资源 | 质量观测 | 主要系统开销 | 经验关系的成熟度 |
| --- | --- | --- | --- | --- |
| 预训练 | 参数、数据、训练 FLOPs | 验证损失 | 训练状态、计算与通信 | 较成熟，已有多组实验支持的经验缩放定律 |
| 后训练 | 反馈数据、Rollout、优化步数 | 奖励、任务通过率 | 生成、验证、参数更新 | 已有 RL 缩放实证，拟合依赖基座、数据与训练方案 |
| 推理时 | 推理长度、候选、验证与搜索 | 正确率、交付答案的 Pass@1 | 生成与验证、KV 缓存、延迟 | 已有预算分配实证，收益依赖题目难度与验证质量 |
| 智能体 | 交互轮次、上下文、工具预算 | 任务成功率、任务时域 | 环境执行、等待、状态 | 发展中，时域和交互收益受任务集与执行环境影响 |
| 多智能体 | 数量、分工、协作拓扑 | 任务成功率、成功任务成本 | 并行调用、同步与归并 | 发展中，结果依赖任务依赖、基座和协作协议 |

设配置为 $\mathbf{x}$、质量为 $Q(\mathbf{x})$、成本为 $C(\mathbf{x})$，预算为 $B$。五种 Scaling 扩展范式都可以从资源分配问题出发。

$$
\max_{\mathbf{x}} Q(\mathbf{x}) \qquad \text{s.t.}\quad C(\mathbf{x})\le B.
$$

工程上还要同时限制容量和 P99 时延。上式统一的是预算约束下的优化问题。下文在论文确实拟合了资源与结果的经验关系时使用 Scaling Law，并交代拟合成立的模型、数据和实验区间。

## Pre-Training Scaling：预训练扩展

### Kaplan Scaling Law

Kaplan 等使用 WebText2 训练 Transformer。@fig-kaplan 的三个子图从左到右给出有效计算量、数据集大小与非嵌入参数量的单因素拟合。记数据集大小为 $D$、非嵌入参数量为 $N$、按临界批量修正的有效计算量为 $C_{\min}$。论文 §1.1、§5.1 给出

$$
\begin{aligned}
L(N)&\approx (N_c/N)^{\alpha_N}, &\alpha_N&\approx0.076,\quad N_c\approx8.8\times10^{13},\\
L(D)&\approx (D_c/D)^{\alpha_D}, &\alpha_D&\approx0.095,\quad D_c\approx5.4\times10^{13},\\
L(C_{\min})&\approx (C_c/C_{\min})^{\alpha_C}, &\alpha_C&\approx0.050,\quad C_c\approx2.3\times10^8.
\end{aligned}
$$

![Kaplan 等图 1。三条经验幂律各自对应其他资源相对充足的区间](images/01ScalingLaw01.png){#fig-kaplan}

对 $L=Ax^{-\alpha}$ 取对数，得到 $\log L=\log A-\alpha\log x$。双对数图上斜率就是 $-\alpha$。例如按参数曲线，翻倍后损失约为先前的 $2^{-0.076}\approx0.949$。每次翻倍产生近似固定的相对改进，但下一次需要加倍的新增参数。若拟合包含常数损失项 $E$，应对 $L-E$ 取对数。

矩阵乘主导的 Dense 训练计算量可以近似为 $6NB_{\rm tok}S$，$B_{\rm tok}$ 是每步处理的 token 数，$S$ 是优化步数。一次乘加计 2 FLOPs，前向、输入梯度与权重梯度各有一次同量级矩阵乘。图中的 PF-days 是运算量单位，1 PF-day 为 $8.64\times10^{19}$ FLOPs。增大批量通常降低梯度噪声，接近或超过临界批量后，额外 token 节省的步数递减。

@fig-kaplan-fixed-data 固定数据集：21M token 的曲线约在 $10^7$ 参数后趋平，22B token 的曲线到 $10^9$ 附近仍在下降。@fig-kaplan-fixed-size 反过来固定模型：393.2K 参数的曲线约在 $10^8$ token 后趋平，708M 参数的曲线到 $10^{10}$ 附近仍有改善。两个切面给出同一个判断，先补齐限制当前配置的资源，才能延续单因素幂律所描述的收益。

![Kaplan 等。固定训练数据集时的参数量与测试 Loss](images/01ScalingLaw03.png){#fig-kaplan-fixed-data}

![Kaplan 等。固定模型参数量时的数据量与测试 Loss](images/01ScalingLaw05.png){#fig-kaplan-fixed-size}

模型与数据互相制约之后，还需比较达到固定损失所需的训练样本和实际算量。@fig-kaplan-samples 中，大模型达到同一损失所需的训练 token 较少，但每个 token 更贵。Kaplan 等在其设置下估计 $N_{\rm opt}\propto C^{0.73}$、处理 token 数约随 $C^{0.27}$ 增长。学习率、架构形状和上下文位置上的观察各有适用区间。@fig-kaplan-shift 展示了 WebText2 模型在其他语料上的损失上移。同一训练分布上的平滑曲线无法直接给出域外质量。

![Kaplan 等的样本效率。比较达到同一损失所需的训练 token](images/01ScalingLaw02.png){#fig-kaplan-samples}

![Kaplan 等的数据分布偏移对照。同一模型在不同语料上的验证损失](images/01ScalingLaw12.png){#fig-kaplan-shift}

### 临界批量与超参数扩展

同样的训练 token 预算可以分成许多小批，或较少的大批。Kaplan 等用临界批量描述样本效率和步数效率之间的转折。批量远低于临界值时，继续增加每步 token 数通常能节省优化步数。接近或超过临界值后，步数下降趋缓，处理总 token 数可能反而上升。临界批量也不是固定硬件属性，它随达到的损失水平改变。

Step Law [[3]](#ref-3) 将步数、批量与学习率放到固定 token 预算下联合考察。@fig-step-law 横纵两轴分别改变优化超参数，等损失线显示学习率与批量需要配对选择。把这一点带到 Chinchilla 的问题中就能看出，比较模型和 token 配比还要使各组训练计划相称，否则学习率退火位置的差异会进入拟合。

![Step Law 图 1。1B 模型在 100B token 预算下的学习率与批量验证损失面](images/paper-step-law.png){#fig-step-law}

### Chinchilla 与计算最优训练

Hoffmann 等 [[4]](#ref-4) 研究了 400 多次训练，重点改变模型规模与计划训练的 token 数，并对齐学习率衰减周期。代表性验证用 70B 的 Chinchilla 训练约 1.4T token，和 280B、约 300B token 的 Gopher 使用近似相同的计算预算。论文的 5-shot MMLU 分别为 67.6% 和 60.0%。

**训练曲线包络**

第一种方法通过训练一系列不同规模（参数量从 7000 万到超 100 亿）和不同训练数据量（Token 数）的模型，绘制出训练损失与计算量（FLOPs）的关系曲线。在固定的计算预算下，各曲线的最低损失点（灰色点）构成了最优边界。通过分析这些最优点对应的模型大小（中下图）和训练数据量（右下图），作者得以拟合出最优模型规模和数据量与计算量之间的 Scaling Law。

![Hoffmann 等图 2。训练曲线的下包络](images/01ScalingLaw14.png){#fig-chin-envelope}

**IsoFLOP 配置**

第二种方法更为直接。该方法在固定的计算量下，系统地探索模型规模与训练数据量之间的权衡关系——即用更多数据训练小模型，或用更少数据训练大模型。通过为每个计算量水平扫描不同的模型与数据组合，可以确定达到最低 loss 的最优配置点。与前一方法类似，通过分析这些最优点对应的模型规模（中下图）和数据量（右下图），研究者便可以拟合出相应的 Scaling Law。

图左的每条彩色曲线代表一个固定的计算量，展示了在该计算量下，loss 随模型参数量变化的趋势。可以观察到，每条曲线都呈现出清晰的 U 形：随着模型参数量的增加，损失率先下降后又转为上升。这种现象揭示了一个关键的权衡：起初，模型规模的增益（更大的容量）主导了性能提升，使损失降低；但超过一个拐点后，由于计算预算固定，更大的模型必然意味着训练数据量的减少，训练不足的负面效应开始凸显，从而导致损失反弹。

![Hoffmann 等图 3。固定计算量的 IsoFLOP 曲线](images/01ScalingLaw15.png){#fig-chin-isoflop}

**拟合参数化损失函数**

最后一种方法则试图直接拟合一个 loss 与数据量和模型规模的函数。根据图中的虚线可以绘制出上一个方法的 IsoFLOP 曲线。联合拟合的误差会影响等算力最优点的位置。

![Hoffmann 等图 4。联合损失拟合、等损失线与 IsoFLOP 切片](images/01ScalingLaw16.png){#fig-chin-contours}

下表展示了不同方法的拟合结果，可以看出第三个方法的结果和前两个的不太一致。

![Hoffmann 等表 3。三种方法的拟合指数](images/01ScalingLaw17.png){#fig-chin-exponents}

令 $D$ 表示训练中处理的 token 数。第三种方法拟合 $L(N,D)=E+A N^{-\alpha}+B D^{-\beta}$，其中 $E$ 是不可约项，另两项分别是有限参数和有限训练数据带来的超额损失。固定预算 $C\approx6ND$，消去 $D$：

$$
\begin{aligned}
L_C(N)&=E+A N^{-\alpha}+B(6N/C)^\beta,\\
\frac{dL_C}{d\log N}&=-\alpha A N^{-\alpha}+\beta B(6N/C)^\beta.
\end{aligned}
$$

两项加权边际收益相等时达到驻点。对 $\log N$ 的二阶导是两个正项之和，因此这是唯一极小值。整理得到

$$
N_* = G(C/6)^{\beta/(\alpha+\beta)},\qquad
D_* = G^{-1}(C/6)^{\alpha/(\alpha+\beta)},\qquad
G=\left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}.
$$

论文表 3 的三种方法给出的参数指数约为 0.50、0.49、0.46。用第三种方法附录的舍入系数代入会得到约 0.45。两个指数接近时，预算扩大四倍，参数和训练 token 各扩大约两倍。两篇论文的差异涉及训练点如何产生、学习率衰减怎样对齐、有效计算怎样计数以及拟合方法；训练数据也决定了各自的外推范围。

### 固定预算仿真

下面的 IsoFLOP 算例采用历史系数 $(E,A,B,\alpha,\beta)=(1.69,406.4,410.7,0.34,0.28)$。设 $C=6\times10^{23}$ FLOPs，50B 对应 2.00T token、损失 1.9313，曲线谷底在约 32.79B、3.05T token、损失 1.9292。拖动预算会切换曲线，拖动参数量会沿同一曲线移动。谷底附近的差距较小，因此容量和部署约束也可能影响选型。这组历史系数未经 LLMSys 参考模型的训练校准。

[独立打开固定训练预算算例](images/scaling-lab.html?mode=pre)

```{=html}
<iframe src="images/scaling-lab.html?mode=pre" title="固定训练预算算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 从 Dense Scaling 到 MoE Scaling

固定计算量下得到的 Dense 参数配比不能直接套到 MoE。Clark 等 [[5]](#ref-5) 同时改变基础模型规模和专家数量。@fig-routed-scaling 左图按基础规模分组，比较增加专家后验证损失下降的幅度。中图沿同一条等损失线读，可以用更多专家交换一部分稠密主干规模。右图将配置映射到论文定义的有效参数量，比较映射后的稠密与路由模型。这个有效参数量是拟合量，负责解释损失，和下文的物理参数、单 token 激活量各有口径。

![Clark 等图 1。专家数与基础规模的联合缩放、等损失线及有效参数量](images/paper-routed-scaling.png){#fig-routed-scaling}

在单 token 激活专家数固定的设置中，增加专家仍会扩大权重容量。设每层有 $E_r$ 个同尺寸路由专家、$E_s$ 个共享专家，每专家有 $X$ 个参数，单 token 选择 $k$ 个路由专家。令 $P$ 包含共享主干、路由器等公共参数，$L$ 为层数，则

$$
N_{\rm total}=P+L(E_r+E_s)X,\qquad N_a=P+L(k+E_s)X.
$$

用两套 LLMSys 参考模型对比，只需看主干总参数与每 token 的名义激活参数。$N_a$ 描述激活规模，精算 FLOPs 时还要按实际执行的矩阵与算子计量。

| 指标 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
| --- | ---: | ---: |
| 主干总参数 | 约 50B | 约 500B |
| 单 token 名义激活主干参数 | 约 50B | 约 40B |
| 单 token 计算特征 | 稠密矩阵计算 | 部分专家稀疏激活 |
| 扩展时的主要权衡 | 主干容量与训练数据 | 专家容量与单 token 激活计算 |

给定相同训练 FLOPs，按主干总参数套用 Dense 的 $6ND$ 会高估 MoE 的专家计算。按实际参与矩阵乘的权重估算，500B-A40 的每 token 参数相关计算与 50B Dense 处于同一量级。能否多处理训练 token，还取决于路由负载、专家通信和设备放置。完整层序、N-gram 表、权重容量和工作负载复算见[参考大模型](../05-Models/section.qmd)与[参考模型与计算规范](../../../model-spec.md)。

### 从语言模型到多模态与生成模型

扩展资源也随模态改变。Aghajanyan 等 [[6]](#ref-6) 分别评估混合模态语言模型的各模态损失，观察到不同数据配比可带来协同或竞争。Peebles 与 Xie 的 DiT [[7]](#ref-7) 用 Transformer 处理带噪图像的潜空间 patch。增加深度和宽度会改变参数规模，缩小 patch 则增加同一图像的 token 数和注意力工作量。其图 4 给出潜空间边长 $I$ 和 patch 边长 $p$ 如何决定序列长度 $(I/p)^2$，论文 §4 再比较前向 GFLOPs 与固定采样设置下的 FID。@fig-dit-fid 固定 400K 训练步数，将每次前向 GFLOPs 与 FID-50K 对照，点的颜色区分 Transformer 规格。因缩小 patch 会增加同一张图的序列长度，同一参数规模也可以落到不同的计算点。

![Peebles 与 Xie 图 8。DiT 的前向 GFLOPs 与 ImageNet FID-50K](images/paper-dit-fid.png){#fig-dit-fid}

@fig-mixed-modal 中，Aghajanyan 等将双模态训练实验和单模态基线并置。横向比较不同训练规模时，留意每种模态的竞争边界及对应的验证损失。优化某个目标域时，配比本身也可以成为拟合变量。数据配比研究 [[8]](#ref-8) 将模型大小、总 token 和域权重一起拟合。@fig-data-optima 给出在不同预算点上、按其模型预测的最优域权重，这些格点是拟合结果，颜色对应分配比例。

![Aghajanyan 等图 4。双模态训练外推及与单模态基线比较得到的竞争边界](images/paper-mixed-modal.png){#fig-mixed-modal}

![Scaling Laws for Optimal Data Mixtures 图 5。由联合缩放模型预测的最优域权重](images/paper-data-optima.png){#fig-data-optima}

跨模态的训练配比还会改变质量曲线。2026 年的多模态数据配比预印本 [[9]](#ref-9) 用方向性对数迁移系数 $v_{k\to m}$ 描述来源模态 $k$ 对目标模态 $m$ 有效数据量的影响。沿 @fig-multimodal-transfer 左图的行读来源、沿列读目标。联合拟合中，视觉 $\to$ 音频为 $-0.795$，文本 $\to$ 音频为 $-0.102$。在该模型中，两种来源都使音频的有效数据量下降，等比例扰动下视觉项惩罚更大。系数作用在有效数据量的对数修正项上，单位也和损失百分点不同。

反方向上，音频 $\to$ 文本和音频 $\to$ 视觉的联合拟合值分别为 $+0.146$ 和 $+0.130$。论文表 4 对中间模型规模做留一拟合，得到 $0.009\pm0.366$ 和 $0.104\pm0.231$，而视觉 $\to$ 音频为 $-0.798\pm0.093$。因此，较稳定的结果是视觉对音频的负向迁移，音频对另两种模态的小幅正值则不足以支持稳定增益。图中间和右侧单独报告源数据重复的边际价值，第 3 轮音频与视觉分别只相当于一轮独立数据的约 43.2% 和 23.2%。这些估计来自作者的 MoE、分词和评测设置。视频还要考虑时空分辨率与时序一致性，世界模型还要观察轨迹、预测时域和下游控制表现。

![Scaling Laws for Multimodal Data Mixtures 图 3。模态间迁移系数与新增 token 的边际价值](images/paper-multimodal-transfer.png){#fig-multimodal-transfer}

### 涌现能力与指标

Wei 等 [[10]](#ref-10) 报告某些少样本任务的得分会在规模增加后从近似随机水平上升。原文也比较思维链、指令微调和校准等增强方法在不同规模下的收益。@fig-emergence-tasks 中的转折和模型家族、提示、评估集及评分规则有关。

![Wei 等的多任务曲线。注意横轴与模型系列及随机基线](images/01ScalingLaw19.png){#fig-emergence-tasks}

Schaeffer 等 [[11]](#ref-11) 对同一批模型输出使用不同指标，发现在部分任务中，严格匹配得分的突然上升可以随逐项或连续度量变得平滑。@fig-mirage-metrics 保持乘法任务与模型输出不变，左图按完全匹配计分，右图用 token 编辑距离。指标改变后，看似突然出现的能力会呈现更平滑的趋势，说明从少数规模点和单一记分规则外推存在风险。

![Schaeffer 等图 3 的乘法实验分图。（左）严格匹配准确率。（右）负 token 编辑距离](images/paper-mirage-metrics.png){#fig-mirage-metrics}

假设任务由 $k$ 个步骤组成，每步以概率 $p$ 独立成功，严格全对率为 $p^k$，平均单步正确率仍是 $p$。$k=20$ 时，$p$ 从 0.90 提到 0.95，全对率从 12.16% 提到 35.85%。下方交互算例的两种读数来自同一个过程。真实链路有相关错误与修复，评测宜同时报告部分得分、全对率及不确定性。

[独立打开指标效应算例](images/scaling-lab.html?mode=metric)

```{=html}
<iframe src="images/scaling-lab.html?mode=metric" title="指标效应算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 从训练最优到生命周期最优

Sardana 等 [[12]](#ref-12) 把预期服务需求加入优化。将预训练与推理算量相加。在稠密矩阵乘主导的近似下，

$$
C_{\rm life}=C_{\rm train}+C_{\rm serve}
\approx 6ND_{\rm train}+2ND_{\rm serve}.
$$

$D_{\rm serve}$ 是生命周期内执行相应矩阵乘的 token 数，实际部署还要分别算 Prefill、Decode 和前缀复用。

若目标损失 $L_0$ 固定，令 $\ell=L_0-E$。在 $AN^{-\alpha}<\ell$ 的可行域，训练 token 数为 $D_{\rm train}(N)=[B/(\ell-AN^{-\alpha})]^{1/\beta}$。模型缩得过小时参数项会逼近 $\ell$，数据需求急剧增大。服务量增加时，每多一个参数的边际生命周期成本则增加 $2D_{\rm serve}$，将有足够合适数据时的最优点推向更小的模型。部署时再把显存、带宽、延迟目标和数据上限加入约束。

@fig-lifetime-optimal 分别给出生命周期总算量、最优参数量和最优训练 token 相对 Chinchilla 配置的比值。固定目标损失横看，服务需求增加时，较小模型在每次服务中节省的计算逐渐覆盖额外预训练开销。生命周期最优关心以多大的模型上线。模型定下来以后，还要靠后训练调整它解决任务时采用的策略。

![Sardana 等图 2。各服务需求和目标损失下，总 FLOPs、参数和训练 token 的最优比值](images/paper-lifetime-optimal.png){#fig-lifetime-optimal}

## Post-Training Scaling：后训练扩展

### 反馈数据如何改变权重

预训练使模型学习语言分布，后训练使它更经常产生符合任务目标的行为。监督微调用指令响应或可示范的解题轨迹提供目标，偏好优化比较候选，强化学习由当前策略生成轨迹并用奖励更新权重。@fig-train-vs-test 左边的预算改变后续请求使用的策略，右边的预算用于当前请求。OpenAI 的 o1 报告 [[13]](#ref-13) 分别展示了增加训练时计算和测试时计算的结果。

![更新模型权重的后训练与固定权重的推理时计算](images/train-vs-test.png){#fig-train-vs-test width="100%"}

@fig-o1-compute 左图增加强化学习训练计算后测量推理表现，右图增加单次测试计算后再评测。纵轴为 AIME Pass@1，两个横轴处于不同执行阶段，原报告未给出可互换的绝对 FLOP 刻度。

![OpenAI o1 技术报告的原始双图。左为训练时计算，右为测试时计算](images/paper-o1-compute.png){#fig-o1-compute}

### 后训练数据规模、质量与重复利用

后训练的数据量至少有三个口径。独立 prompt 数决定题型和难度覆盖，重复访问次数决定同一问题在训练中出现几次，每次访问的 Rollout 数决定当前策略能探索多少解法。高质量数据的价值来自覆盖目标任务、难度合适且奖励可核验。同一批题再次进入 on-policy 训练时通常由更新后的策略重新生成轨迹，因此复用题目仍可能得到新的反馈。

Tan 等 [[14]](#ref-14) 在 Qwen2.5 0.5B–72B 的数学推理实验中分别改变模型大小、独立样本数和计算量。数据受限时，较大的模型在相同独立数据量下通常取得更低的测试损失，样本效率的增益在 32B 以上开始趋缓。固定 FLOPs 时，每步更贵的大模型还需要和小模型能做更多次更新的优势比较。@fig-rl-cross-scale 给出计算量作为横轴时各个规模的模型内外推，实线用各自的早期训练点拟合，虚线外推到更高预算。

研究的复用对照固定总题目访问量 $D_{\rm total}=D_{\rm unique}\tau$，并保持难度分布和课程顺序。在 7B Base 的数学实验中，重复因子 $\tau\le25$ 时图 7 未观察到明显的最终测试损失退化，$\tau=100$ 则出现过拟合。这里改变的是独立题集大小和复用次数，结果适用于这组可验证数学题。工程上可同时监控题目覆盖、可验证率和留出集表现。预算内若主要缺少题型覆盖，可以增加独立 prompt。若题集已经覆盖目标任务，而策略在同一题上仍有较大探索空间，则可增加该题的 Rollout。下文再用 IsoCompute 的三维预算把这两种选择分开核算。

![Tan 等 ACL 2026 版图 1(c–d)。Base 与 Instruct 的模型内计算外推](images/paper-rl-cross-scale.png){#fig-rl-cross-scale}

### 强化学习的计算扩展

DeepSeek-R1-Zero [[15]](#ref-15) 从 DeepSeek-V3-Base 出发，以规则奖励和 GRPO（Group Relative Policy Optimization）直接进行强化学习。该案例用答案正确性与格式提供训练反馈。组内相对优势和策略更新细节见[大模型 RL 算法](../../03-PostTraining/06-LLMRL/section.qmd)。@fig-r1-length 中的平均回答长度随训练增长，可和 @fig-r1-accuracy 的 AIME 正确率一起读。Pass@1 衡量单次输出，Cons@16 则另加了 16 样本的答案聚合，比较训练轨迹时需固定测试口径。长度也是一个资源读数，需要另看正确率和长度分布。@fig-r1-prompt 给出 Rollout 使用的格式模板，其中的思考标签和答案标签可供规则检查。

![DeepSeek-R1 论文图 1(a)。强化学习期间的 AIME 2024 Pass@1 和 Cons@16](images/paper-r1-accuracy.png){#fig-r1-accuracy}

![DeepSeek-R1 技术报告原图。R1-Zero 强化学习阶段的平均回答长度](images/02TTScaling03.png){#fig-r1-length}

![DeepSeek-R1 报告表 1。R1-Zero 使用的训练提示模板](images/02TTScaling04.png){#fig-r1-prompt}

### RL 计算扩展与最优 Rollout 配置

规模化后训练要同时比较预算、计算效率和可达到的任务分数。ScaleRL [[16]](#ref-16) 累计投入超过 40 万 GPU 小时，在给定基座、数据和训练方案的条件下拟合饱和曲线。@fig-scalerl 左侧将用于拟合的早期验证点与延长训练后的观察点放在一起，右侧单独报告 AIME 2024。验证集通过率用于检验外推，下游准确率则反映改进能否迁移。

![Khatri、Madaan 等图 1。左为计算预算外推与验证，右为 AIME 2024 的下游对照](images/paper-scalerl.png){#fig-scalerl}

ScaleRL 论文式 (1) 的写法是

$$
R(C)=R_0+\frac{A-R_0}{1+(C_{\rm mid}/C)^b}.
$$

$R_0$ 是起点的验证奖励，$A$ 是拟合上限，$C_{\rm mid}$ 是获得一半改善所需的计算量，$b>0$ 控制曲线在对数预算坐标上的陡峭程度。两套方法若上限接近但 $C_{\rm mid}$ 不同，差别主要在达到同一质量的成本。若上限也改变，在较低预算观察到的排名未必维持到高预算。论文图 1 的 8B Dense 实验用前 5 万 GPU 小时拟合，对照延长到 10 万 GPU 小时后的验证通过率。验证集、生成设置和算法稳定性都是读这条曲线的前提。GPU 小时是设备数量乘以运行时间，表示设备占用量。FLOPs 统计执行的浮点运算量。只有明确 GPU 型号、精度、有效吞吐以及是否把 Rollout、验证和更新计入，才能在同一口径下换算。

IsoCompute Playbook [[17]](#ref-17) 继续问固定采样预算怎样分配，分别扫描每题并行 Rollout 数、每批题数和策略更新次数。在其 on-policy 对照中，最优组大小随预算上升并逐渐饱和。容易题的额外样本主要用于收紧已有解法分布，难题还需要覆盖不同解法。

@fig-iso-frontier 将每批题数固定为 32，再比较不同每题 Rollout 数的曲线。低预算与高预算的最优曲线并不总相同，左、右两组任务的原因也不同。它将「采样更多是否有用」具体化为「在哪一段预算、多给哪类题多少样本」。

![Cheng 等图 6。固定每批题数时，不同 Rollout 组大小的两类任务验证奖励曲线](images/paper-iso-frontier.png){#fig-iso-frontier}

设每步 $q$ 个 prompt、每个生成 $G$ 条轨迹，共运行 $U$ 步，平均生成长度为 $\bar T$。每 token 激活的矩阵乘参数量为 $N_{\rm mat}$，则简化口径为

$$
C_{\rm RL}=C_{\rm rollout}+C_{\rm reward}+C_{\rm update}+C_{\rm other},\qquad
C_{\rm rollout,gen}\approx 2 N_{\rm mat} qUG\bar T.
$$

这个乘积固定时，每题生成一倍就要相应减少题目数、更新步数或平均长度。题的覆盖和题内比较会同时改变。以独立、正确概率为 $p$ 的二元奖励举例，组内同时有成功与失败的概率为 $1-p^G-(1-p)^G$。当 $p=0.2$、总轨迹数为 64 时，$G=4$ 的 16 组预期有 9.42 组混合，$G=8$ 的 8 组预期有 6.66 组混合，而单组混合概率由 58.88% 升至 83.22%。这个模型只量化二元比较信号的覆盖，真实组内奖励可以含有多个维度。

[独立打开固定 Rollout 预算算例](images/scaling-lab.html?mode=rl)

```{=html}
<iframe src="images/scaling-lab.html?mode=rl" title="固定 Rollout 预算算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 后训练扩展对系统的影响

@fig-rl-loop 中实线传递候选、环境结果和奖励，虚线返回更新权重。长输出会带来长尾，奖励进程可能在等工具，训练进程可能在等轨迹。分开部署生成与训练可重叠部分工作，也会引入权重版本滞后。系统需要给轨迹记录策略版本、生成配置与奖励，并沿同一次更新追踪等待。

![后训练的 Rollout、环境、验证和权重更新循环](images/rl-loop.png){#fig-rl-loop width="100%"}

W04 上限为 8 个候选，每条 prompt 2048 token、最多输出 8192 token。单组输入共 16,384 token，输出上限 65,536 token。采用独立前缀时，Prefill 产生首 token，随后有 8191 次 Decode。完整序列验证器若给每条候选打一次分，需要处理 81,920 输入 token。下表为仓库算子估算小计，奖励模型、参考策略、额外更新、优化器、通信和工具另计。

| W04 单组算子小计 | 50B Dense（FLOPs） | 500B-A40 MoE（FLOPs） |
| --- | ---: | ---: |
| Rollout Prefill | $1.561\times10^{15}$ | $1.271\times10^{15}$ |
| Rollout Decode | $6.642\times10^{15}$ | $5.987\times10^{15}$ |
| 一次策略训练 pass | $2.469\times10^{16}$ | $1.995\times10^{16}$ |

## Inference-Time Scaling：推理时扩展

### 串行深度、并行宽度与搜索

Wei 等的思维链提示 [[18]](#ref-18) 在少样本示例中展示中间推理步骤，使模型在答案之前也生成中间步骤。@fig-cot 中间过程占用额外 token，每一步依赖已经生成的前缀。@fig-inference-paths 第一排是延长这条串行路径，第二排并行展开候选，第三排按中间信号分配预算。三种方法分别改变关键路径、并发规模和搜索调度。

![思维链提示。对照直接回答和带中间步骤的示例](images/02TTScaling01.png){#fig-cot}

少样本提示把示范放在请求上下文。后训练中 @fig-r1-prompt 的 R1-Zero 模板则在 Rollout 时约束思考和答案的格式。两者都呈现中间步骤，但示例、模板和奖励进入执行流程的位置不同。

![Wei 等的少样本评测方式，任务示例只出现在提示中](images/01ScalingLaw18.png){#fig-emergence-protocol}

![推理时扩展的三种方向：深度、宽度与搜索](images/inference-paths.png){#fig-inference-paths width="100%"}

Snell 等 [[19]](#ref-19) 将测试时扩展分成改善候选分布和改善候选选择两部分。过程监督奖励模型（PRM）可以给推理步骤打分，用于完整候选排序，也可提前剪枝。@fig-prm 中的剪枝位置决定了候选的共享前缀和验证调用次数。高分路径若用于下一轮训练就会改变以后请求的策略，用于当前候选选择则消耗当前请求的预算。

![Snell 等的过程奖励搜索。对照搜索树中保留、丢弃和继续展开的路径](images/02TTScaling02.png){#fig-prm}

**最优解采样（Best-of-N）**
对同一问题独立生成 $N$ 条完整路径。PRM 给每一步打分，再将步骤分数聚合为路径分数。例如，可取最弱一步的分数，使明显错误的中间步骤影响整条路径的排名。最终，选择总分最高的那个解答作为最终输出。

**集束搜索（Beam Search）**
这个方法在推理的每一步都维持一个包含 M 个候选路径（即“集束”）的集合。具体来说，从问题开始，模型先生成 $N$ 个可能的第一步，PRM 打分后保留其中 $M$ 个。在下一步中，从这 M 个路径出发，再展开候选后续步骤，并再次进行评分和筛选，始终保持集束大小为 M。这个过程不断迭代，直到生成完整的解答。

**前瞻搜索（Lookahead Search）**
前瞻搜索的核心思想是通过“预演”未来的推理步骤来评估当前步骤的优劣。在选择“第一步”时，算法会先生成多个候选步骤。对于每个候选，它会继续向前探索生成 K 个后续步骤（形成一条短路径）。然后，PRM 仅评估这条短路径的最终状态（最后一个 step）。得分最高的 M 个最终状态所对应的“第一步”被认为是最佳选择并被保留下来。算法从这些被选中的步骤出发，重复此过程，直到构建出完整的解答。

Self-Consistency 与 Best-of-N 都生成多个完整候选。前者把可规范化的最终答案按一致性投票，后者用独立评分或验证选择候选。两者共享生成预算，却需要分别核算投票、评分和错误相关性。

### Test-Time Compute 的最优分配

@fig-snell-allocation 左图扫描同一总生成预算里串行修订与并行候选的比例，右图在固定 128 次生成预算下按题目难度分组。较容易题的第一批候选常已接近正确，串行修订可以集中作局部改进。较难题还需要并行探索不同解法，预算在两者之间应如何分配因此随题组改变。

![Snell 等图 7。固定候选预算下，串行修订和并行采样的比例扫描及难度分组](images/paper-snell-allocation.png){#fig-snell-allocation}

@fig-snell-tradeoff 再把问题换成 FLOP 对齐的预训练与测试计算比较。曲线是按难度分组的小模型加推理预算，星号是更大预训练模型的贪心 Pass@1。观察曲线是否越过同组星号，才知道单次多算能否替代更多训练计算。基础模型很少提出可行解的问题仍受其基础能力制约。部署时，还要以实际请求量摊销训练计算，并把验证、KV 缓存和时延计入。

![Snell 等图 9。FLOP 对齐时，按难度比较小模型增加测试计算与大模型贪心生成](images/paper-snell-tradeoff.png){#fig-snell-tradeoff}

### Best-of-N 的收益与计算

设单候选正确概率为 $p$，各候选独立，验证器只要看见正确候选就能选中它。用 $n$ 表示候选数，全部失败的概率为 $(1-p)^n$：

$$
P_{\rm oracle}(n)=1-(1-p)^n,\qquad
P_{\rm oracle}(n+1)-P_{\rm oracle}(n)=p(1-p)^n.
$$

以下算例以 $p=0.2$、$n=8$ 为例，候选覆盖率为 83.22%，生成样本量是基线的 8 倍。实际交付正确率还要乘上「有正确候选时选对」的条件概率。共享错误降低探索覆盖，排序偏差可能让高分错误候选挤掉正确解。并行解码增加同时活跃的缓存状态，共享前缀可节省部分 Prefill，串行解码则延长关键路径。同样的总 token 数可以对应不同内存峰值和时延。

[独立打开候选与验证算例](images/scaling-lab.html?mode=infer)

```{=html}
<iframe src="images/scaling-lab.html?mode=infer" title="候选与验证算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 生成模型与验证模型的双重扩展

生成候选解决覆盖问题，验证器增加采样有机会改善排序。请求的计算由生成、验证和搜索控制三部分组成。已经计入生成或评分的分支工作不重复计入搜索调度。

$$
C_{\rm test}=C_{\rm generate}+C_{\rm verify}+C_{\rm search}.
$$

设一次生成成本为 $c_g$、一次单候选点式评分成本为 $c_v$、每候选评分 $m$ 次，则预算为 $nc_g+nmc_v+C_{\rm agg}$。联合 prompt、成对比较或多轮评议各有自己的计数口径。@fig-verifier-scaling 展示候选和评议怎样汇入选择与聚合。

![生成模型与验证模型的双重计算扩展](images/verifier-scaling.png){#fig-verifier-scaling width="100%"}

DeepSeek-GRM [[20]](#ref-20) 按奖励生成范式和评分模式区分奖励模型。标量模型直接给分，半标量模型还给评语，生成式模型从输出中解析评价。点式评分和成对比较决定验证器每次调用要读入几个回答。Bradley–Terry、PairRM 等训练方法见[奖励建模与偏好优化](../../03-PostTraining/04-PreferenceOpt/section.qmd)。生成式方法可以针对同一输入采样多种原则和评语，再通过聚合减小评判波动。

![DeepSeek-GRM 的奖励生成范式与评分模式](images/02TTScaling05.png){#fig-reward-types}

![DeepSeek-GRM。不同奖励模型在采样预算下的表现](images/02TTScaling06.png){#fig-grm-performance}

实验结果表明，(c)生成式 + (i)点式 组合的 Pointwise GRM 在该实验的比较中表现最好。为了有效训练该模型，DeepSeek 团队提出了 **SPCT (Self-Principled Critique Tuning)** 框架。SPCT 的核心思想是让 GRM 学会自适应地生成高质量的“原则”（Principles），并基于这些原则来指导“评语”（Critiques）的生成。这种以原则驱动的奖励生成机制，提升了奖励信号的质量，为实现高效的推理时扩展奠定了坚实基础。

![DeepSeek-GRM。SPCT 的训练与推理流程](images/02TTScaling07.png){#fig-grm-spct}

SPCT 的训练过程主要包含两个阶段：

**1. 拒绝式微调 (Rejective Fine-Tuning, RFT):** 作为 SPCT 的冷启动阶段，RFT 的目标是训练 GRM 生成格式正确且内容合理的原则和评语。其数据构建流程如下：首先，使用基础生成模型为每个数据点（包含一个查询、多个回复及最优回复的真实标签）生成 N 组候选的原则与评语。随后，通过一套拒绝采样策略对生成的数据进行筛选：(1) 剔除预测结果不正确的样本；(2) 剔除所有 N 次采样预测均正确的“过于简单”的样本。通过这种方式过滤掉低质量和低信息量的数据后，用筛选出的高质量数据对 GRM 进行微调。

**2. 基于规则的强化学习 (Rule-based GRPO):** 在 RFT 之后，采用基于规则的 GRPO 对 GRM 进行进一步的强化学习微调。此阶段的核心目标是提升 GRM 区分最优回复的能力，从而直接增强其在推理时扩展场景下的性能。

经过 SPCT 训练的 GRM（即 DeepSeek-GRM）具备推理时扩展能力。通过并行进行多次采样，模型可以生成多样化的原则与评语组合。随着采样规模的扩大，模型能够基于更丰富的视角进行判断，输出更细粒度的奖励信号。

在最终的聚合阶段，为了进一步提升准确性，除了可以使用简单的投票机制，SPCT 还引入了一个元奖励模型 (Meta RM)。该元奖励模型是一个点式的标量模型，其任务是评估 DeepSeek-GRM 生成的每组原则与评语的质量。通过元奖励模型输出的分数，可以对多次采样的结果进行筛选，优先采纳高质量的评判，从而得到更精确的最终奖励。

元奖励模型也有推理成本。确定性标量头对同一输入反复调用会得到同一分数，生成式策略能用新样本提供不同评议，收益仍依赖样本多样性和聚合质量。

### Adaptive Thinking 与计算预算控制

@fig-adaptive-budget 用三种难度说明动态预算的方向，每个方块表示相对计算单元。系统可先做低成本尝试，在候选分歧高或验证置信度不足时追加预算，以时限或最低边际收益作为停止条件。难度估计本身也消耗资源，评估时应与固定预算策略在同一题集和 SLO 下比较。

![根据任务难度动态分配推理预算。方块表示相对预算，机制示意](images/adaptive-budget.png){#fig-adaptive-budget width="100%"}

### Diffusion 模型的推理时扩展

Diffusion 模型同样可以扩展串行深度、候选宽度和搜索。单样本的运行量受去噪函数评估次数 NFE（Number of Function Evaluations）影响。Novikov 等 [[21]](#ref-21) 固定生成模型，比较通过初始噪声搜索产生并选择候选的策略。噪声轨迹搜索 [[22]](#ref-22) 进一步在去噪过程中分支和重分配预算。比较时要合计所有候选的 NFE、引导分支和验证 FLOPs。同样的 NFE 随模型大小、分辨率、引导方式而有不同成本，也应独立检验验证器分数是否对应目标质量。

@fig-diffusion-search 左图先生成多份样本再选优，中图围绕当前噪声做局部搜索，右图在去噪中间状态保留或改写路径。相同调用预算再与纯增加去噪步数对比，得到 @fig-diffusion-nfe 中的 ImageNet 与 DrawBench 曲线。搜索预算统计候选的总 NFE。曲线的纵轴同时报告不同指标，避免只按被用来选择候选的单一评分下结论。

![Novikov 等图 2。随机搜索、零阶噪声搜索与轨迹搜索](images/paper-diffusion-search.png){#fig-diffusion-search}

![Novikov 等图 1。增加去噪步数和增加搜索计算在相同 NFE 尺度上的对照](images/paper-diffusion-nfe.png){#fig-diffusion-nfe}

| 资源 | 自回归生成 | Diffusion |
| --- | --- | --- |
| 串行深度 | 推理 token、答案修订 | 去噪函数评估 |
| 并行宽度 | 候选答案 | 初始噪声、候选样本 |
| 搜索 | 扩展、剪枝推理路径 | 搜索噪声和中间轨迹 |
| 验证 | PRM、答案检查 | 图文一致性、视觉质量评分 |
| 计量 | token、FLOPs、KV 和并发 | NFE、分辨率、FLOPs |

## Agentic Scaling：智能体扩展

### 从内部推理到环境交互

@fig-agent-loop 上半部是给定输入的内部计算，下半部多了可以改变后续推理的信息流。规划和推理产生动作，环境返回观测，观测改变下一步。以整理研究资料为例，第一次检索结果可能否定原有假设，下一轮应修改研究问题、重选证据或结束。多做几轮的价值取决于环境能否返回有用的新信息。

![从模型内部计算扩展到外部环境交互](images/agent-loop.png){#fig-agent-loop width="100%"}

令 $h_t$ 为历史状态，Agent 选择 $a_t\sim\pi_\theta(\cdot\mid h_t)$，环境返回 $o_{t+1}$，然后更新 $h_{t+1}$。串行循环近似为 $T_{\rm task}=\sum_t(T_{{\rm model},t}+T_{{\rm tool},t}+T_{{\rm wait},t})$，有重叠时按关键路径核算。若每轮重放历史、每轮新增长度为 $s$，$H$ 轮的累计输入含 $sH(H-1)/2$ 个历史 token。复用前缀可减少新增 Prefill，已有上下文仍可能产生注意力访问和数据移动。

### 任务时域与评测

METR [[23]](#ref-23) 用人类专家完成任务所需时间作为难度标尺。对任务所需的人类基准时长 $t$，可用 $\operatorname{logit} P_{\rm success}(t)=a+b\log t$ 拟合 Agent 成功率。当 $b<0$ 时，50% 时域为 $\exp(-a/b)$，80% 时域为 $\exp((\operatorname{logit}0.8-a)/b)$。Agent 实际运行多久要另外记录。跨版本趋势混合了模型、工具和 scaffold 变化，固定模型的预算响应则需要控制这些因素、重复运行并扫预算。人类基准时间的估计、任务域和长任务样本数量都会影响结论。

@fig-metr-horizon 用模型发布日期作横轴，拟合当时评测条件下的跨模型趋势。@fig-metr-fit 回到单个模型，把每道题的人类完成时长和 Agent 成功记录拟合成曲线，水平线与拟合曲线的交点才是时域。短任务与长任务来自不同子集，高难度区间的样本也更少，因此趋势线适合描述样本，不宜直接当成固定模型追加预算的收益曲线。

![METR 论文图 1。模型发布时点与 50% 任务完成时域，阴影为置信区间](images/paper-metr-horizon.png){#fig-metr-horizon}

![METR 论文图 4。由不同模型在各人类完成时长下的成功率拟合出任务时域](images/paper-metr-fit.png){#fig-metr-fit}

METR 的 2026 年 11 月更新 [[24]](#ref-24) 又扩充了长程任务，并加入难以低成本验证、需要判断力的评测。新旧任务组的可验证性和难度分布不同，外推到更长任务时，任务覆盖本身就是不确定性来源。

### 环境反馈驱动的深度研究

Google 的 TTD-DR（Test-Time Diffusion Deep Researcher）[[25]](#ref-25) 用两个不同粒度的反馈循环来增加测试时计算。@fig-ttd-dr 的主循环更新整篇报告，各阶段内部的候选演化则更新交给下一阶段的中间产物。

![TTD-DR 图 2。研究计划、检索与报告改写的反馈过程](images/02TTScaling08.png){#fig-ttd-dr}

**报告级去噪（Report-Level Refinement）。** 系统按用户问题生成初稿和研究计划。每轮以当前报告、计划和已有问答为输入，从未覆盖的事实中产生下一条搜索问题。检索答案进入问答历史，报告生成器立刻用它修订草稿，新草稿再影响下一轮查询。这个回路把外部证据及时写进任务状态，避免到了最终汇总才发现缺失。

**组件级自进化（Component-wise Self-Evolution）。** 论文 §2.2 用搜索答案生成展示执行过程。给定同一个上游输入，组件并行采样多个答案变体。评审模型按实用性和完整性打分并给出文字反馈，各候选根据反馈分别修订，直到达到停止条件。最后合并不同候选中有用的信息，产出一个供下游使用的答案。同一过程也可用于计划、搜索问题和最终报告生成。这些步骤消耗当前请求的生成、评审和归并预算，更新的状态是候选文本。

对具身任务，可以沿用观测、规划、行动和反馈这条成本分解。外部观测来自传感器与环境状态，额外预算还包括世界模型预测、动作规划和物理执行时间。

### Agentic Scaling 的收益与限制

设 $H$ 为交互步数，把模型、工具、环境和状态维护都换算为同一成本单位，得到

$$
C_{\rm agent}=\sum_{i=1}^{H}
\left(C_{{\rm model},i}+C_{{\rm tool},i}+C_{{\rm env},i}\right)
+C_{\rm memory}.
$$

每一步同时产生信息与失败风险。前文 $p^k$ 已说明一串依赖步骤会放大成功率差异。验证、回退和补查能截断部分错误，检查成本以及回退后重放多少历史也应计入。

长链路的端到端成功率是各阶段条件成功概率的乘积。若每个阶段独立、单次成功率为 0.8，每阶段允许一次额外尝试，阶段成功率为 0.96。十阶段的全程成功率由 10.74% 升至 66.48%，每个到达阶段预期要执行 1.2 次。仿真假定即时检查、独立重试与动作无副作用。共享的失败原因和延迟检查都会改变结果。

[独立打开交互步骤与重试算例](images/scaling-lab.html?mode=agent)

```{=html}
<iframe src="images/scaling-lab.html?mode=agent" title="交互步骤与重试算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

仓库 W08 的任务含 10 次模型调用，每次输入 8192、输出 512 token，累计输入 81,920、输出 5,120。后 9 次各命中 4096 个前缀 token 时，新增 Prefill token 是 45,056，减少 45%。冷缓存、独立调用时，两个模型的算子小计分别为 $8.460\times10^{15}$ 和 $6.971\times10^{15}$ FLOPs。温缓存仍需核算对已有历史的访问，工具执行和等待独立计时。

## Multi-Agent Scaling：多智能体扩展

### 任务并行与分工

@fig-parallel-agents 对照单条串行轨迹与中心管理的并行任务。研究任务可让不同 Worker 分别查证相关文献、实验口径和复现条件，由 Manager 聚合结果、处理证据矛盾。存在强前置依赖时，消费者必须等待生产者。整体时延受到最慢子任务、中间状态交换以及归并路径约束。

![串行单 Agent 与中心管理的并行 Agent](images/parallel-agents.png){#fig-parallel-agents width="100%"}

### 工业界案例：Anthropic Research

Anthropic Research [[26]](#ref-26) 用 Claude Opus 4 统筹、Claude Sonnet 4 子 Agent 并行检索。在其内部研究评测中，这套配置相对单 Agent Opus 4 的得分提高 90.2%。报告另称多 Agent 研究使用的 token 约为普通聊天的 15 倍。这两个数字的基线不同。评测还混合了模型配置、分工和工具的影响。做系统对照时应同时报告总 token 或 FLOPs、工具调用、完成质量和端到端时延。

@fig-anthropic-research 标出 Lead Agent 怎样把同一研究问题拆成多个并行 Worker 的检索方向，再把结果汇总。可从独立上下文并行获取证据，是这项研究负载能受益的原因之一。TUMIX 把分工的对象进一步换成解题路径与工具组合。

![Anthropic Research 官方图。Lead Agent 将查询分解为并行检索任务](images/paper-anthropic-research.png){#fig-anthropic-research}

### 工具组合与多轮协作

TUMIX（Tool-Use Mixture）[[27]](#ref-27) 用不同工具配置组成多智能体集成。TUMIX 的核心机制是并行运行多个智能体，每个智能体都采用独特的工具使用策略和解题路径。在整个过程中，所有智能体会基于原始问题和其他智能体的回答，进行多轮的迭代式分享与精炼。在每一轮迭代中，系统会将上一轮规定共享范围中的候选回复与原始问题拼接，由下一轮各 Agent 读取。其默认配置共享所有候选。论文图 3 发现，部分评测的平均正确率在早期提高，但至少保留一个正确候选的覆盖率随轮次下降。带最少轮数约束的 LLM 停止判定，可在作者实验中用约 49% 的模型调用保留接近完整精炼的峰值表现，其中已计入判定调用。

![TUMIX 的工具 Agent、跨轮共享与答案评估](images/02TTScaling09.png){#fig-tumix-loop}

并行候选可以只在最后归并，多轮共享则会将候选带入下一轮上下文。若 $M$ 个 Worker 各产生 $s$ 个 token，把其他所有人的结果直接转发给每个 Worker，每一轮增加 $M(M-1)s$ 个输入 token。选取证据、传递摘要或让中心节点筛选相关结果可以减少开销，同时要跟踪证据在压缩和转发中是否丢失。

### 协作拓扑与扩展边界

Kim 等 [[28]](#ref-28) 在初版实验中比较了 Single Agent、Independent、Centralized、Decentralized 和 Hybrid。@fig-agent-topologies 展示它们的连接关系。独立分支执行期间无状态交换，中心化由管理节点协调，去中心化允许同伴通信，混合方式组合两者。论文在多类任务中观察到不同的收益。易并行的证据搜集可以获益，强顺序依赖任务会受协调开销与错误传播制约。

![依据 Kim 等研究对象重绘的五种 Agent 协作拓扑](images/agent-topologies.png){#fig-agent-topologies width="100%"}

@fig-agent-topology-results 的四项基准采用同一单 Agent 对照，箱线图可以读出组织方式与任务的交互。例如可并行搜集信息的任务与依赖顺序行动的规划任务，适合的协作方式不同。@fig-agent-count 再固定基准、扫 Agent 个数，同一拓扑随模型能力改变而出现不同的饱和或回落点。论文的执行轨迹分析还发现，独立 Agent 的错误容易进入最终聚合，中心节点则多了检测和驳回错误的机会。相关倍数随任务及测量定义而变，不能代入下文的时延模型。

![Kim 等初版图 2。四项基准的单 Agent 与不同协作拓扑的分布对比](images/paper-agent-topology-results.png){#fig-agent-topology-results}

![Kim 等初版图 5。增加 Agent 数量在不同基座模型和拓扑下的结果](images/paper-agent-count.png){#fig-agent-count}

@fig-agent-cost 将质量与成本放在同一坐标上，给出同预算下比较拓扑的方法。下表摘录论文初版表 5 的 180 组配置汇总。研究匹配了各配置的总推理 token 预算与工具访问条件，并分别报告成功率、轮次、错误放大和 Token 效率。轮次开销和错误放大均以 Single Agent 为基线。“每千 Token 成功数”沿用论文的 Success/1K tokens 指标。

![Kim 等初版图 3。模型家族与协作拓扑的成本–性能对照](images/paper-agent-cost-v1.png){#fig-agent-cost}

| 拓扑 | 成功率 | 平均轮次 | 轮次开销 | 错误放大 | 每千 Token 成功数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single Agent | 46.6% | 7.2 | 0% | 1.0× | 67.7 |
| Independent | 37.0% | 11.4 | 58% | 17.2× | 42.4 |
| Decentralized | 47.7% | 26.1 | 263% | 7.8× | 23.9 |
| Centralized | 46.3% | 27.7 | 285% | 4.4× | 21.5 |
| Hybrid | 45.2% | 44.3 | 515% | 5.1× | 13.6 |

Decentralized 的汇总成功率最高，比 Single Agent 高 1.1 个百分点，但论文报告的单位 Token 成功效率约为 Single Agent 的 35%。这个对照说明，即使分工能提高完成质量，交换和重读中间信息也可能降低单位资源产出。表中排序来自论文初版的任务、模型和协议组合。实际选型应按目标任务分别比较成功率、计费 token 与端到端时延。

### 多智能体的计算、通信与协调模型

计 $M$ 个 Agent，含协调者，星型有 $E=M-1$ 条潜在关系，全互联有 $E=M(M-1)/2$ 条。若中心另占一进程或模型实例，则另计资源。总成本为 $C_{\rm multi}=\sum_{i=1}^M C_i+C_{\rm coord}+C_{\rm agg}$。潜在边数只表示可能的通信关系，消息数与等待需要结合协议。将单 Agent 时间归一为 1，令可并行比例为 $f$，每条关系的串行等效时延为 $\lambda$，得到教学模型：

$$
T(M)=(1-f)+\frac{f}{M}+\lambda E(M),\qquad S(M)=1/T(M).
$$

### 多智能体最优数量仿真

星型连续驻点 $M=\sqrt{f/\lambda}$ 来自 $-f/M^2+\lambda=0$，实际需在允许的整数范围比较。全互联的边际时间为 $-f/M^2+\lambda(M-1/2)$，更快受到协调项限制。$f=0.90$、$\lambda=0.02$、最多 32 个 Agent 时，星型在 $M=7$ 达 2.87 倍，$M=8$ 为 2.84 倍；全互联在 $M=4$ 达约 2.25 倍。下方交互图的单 Agent 参考线用于比较扩展后何时开始变慢。真实结果还取决于 Worker 排队、并发资源与任务质量。

[独立打开多 Agent 协调算例](images/scaling-lab.html?mode=multi)

```{=html}
<iframe src="images/scaling-lab.html?mode=multi" title="多 Agent 协调算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 生命周期内的资源关系

@fig-scaling-lifecycle 上半部是预训练和后训练沉淀的模型能力，下半部是一次任务的在线投入。一个 Manager 可以调用多位 Worker，每个 Worker 可用多候选生成，也可多轮检索。若 $m$ 个任务中有 $m_s$ 个成功，则单位成功成本为 $\sum_{j=1}^m C_j/m_s$，失败与重试也进入分子。将同一任务的模型调用、外部执行和等待关联起来，再同时观察这个指标、成功率与时延分位数。

![五种 Scaling 扩展范式在模型生命周期中的关系](images/scaling-lifecycle.png){#fig-scaling-lifecycle width="100%"}

所有算例均可离线运行。交互页与命令行使用同一组数学函数。参考模型的数据由仓库估算器生成，在仓库根目录执行：

```bash
d=01-Foundations/01-Overview/01-ScalingLaws/images
python3 "$d/build-scaling-data.py"
node "$d/scaling-math.js"
python3 scripts/verify_model_params.py
python3 scripts/run_reference_workload.py --model 50b --id W04
python3 scripts/run_reference_workload.py --model 500b --id W08
```

下一节的[大模型系统架构](../02-SystemArch/section.qmd)讨论怎样用硬件与系统软件承载这些负载。运行过程和性能口径分别见[执行流程](../03-Execution/section.qmd)与[大模型性能建模](../04-Performance/section.qmd)。

## 总结与思考

同一笔算力在不同阶段有不同用途。训练时，参数容量和数据量共同决定损失，预期服务量又会改变合理的参数选择。上线后，增加候选需要有效验证，增加交互需要能改变决策的观测，增加 Agent 需要可并行的任务和低于并行收益的协调开销。工程上可以先明确需要改善的指标与成本口径，沿一条可控维度测量边际收益，再用真实负载下的时延、资源消耗和成功任务成本检验配置。

\`\`\`{=html}
<script>
window.addEventListener("message", event => {
  for (const frame of document.querySelectorAll("iframe[data-scaling-lab]")) {
    if (frame.contentWindow !== event.source || new URL(frame.src).origin !== event.origin) continue;
    const height = event.data?.llmsysScalingHeight;
    if (Number.isFinite(height) && height >= 180 && height <= 1200) frame.style.height = height + "px";
  }
});
</script>
\`\`\`

## 参考与引用

1. []{#ref-1}**数据集** Epoch AI，[Data on AI Models](<https://epoch.ai/data/ai-models>)，Notable AI Models CSV，2026-12-08 快照
2. []{#ref-2}**原始论文** Kaplan 等，[Scaling Laws for Neural Language Models](<https://arxiv.org/abs/2001.08361>)，2020，§1.1、§3–6
3. []{#ref-3}**原始论文** [Predictable Scale: Part I — Step Law](<https://arxiv.org/html/2503.04715v7>)，图 1，固定训练 token 的学习率与批量搜索
4. []{#ref-4}**原始论文** Hoffmann 等，[Training Compute-Optimal Large Language Models](<https://arxiv.org/html/2203.15556>)，NeurIPS 2022，§3、附录 D–F
5. []{#ref-5}**原始论文** Clark 等，[Unified Scaling Laws for Routed Language Models](<https://proceedings.mlr.press/v162/clark22a.html>)，ICML 2022，§3–4
6. []{#ref-6}**原始论文** Aghajanyan 等，[Scaling Laws for Generative Mixed-Modal Language Models](<https://proceedings.mlr.press/v202/aghajanyan23a.html>)，ICML 2023
7. []{#ref-7}**原始论文** Peebles 与 Xie，[Scalable Diffusion Models with Transformers](<https://arxiv.org/abs/2212.09748>)，ICCV 2023，§4
8. []{#ref-8}**原始论文** [Scaling Laws for Optimal Data Mixtures](<https://arxiv.org/html/2507.09404v2>)，NeurIPS 2025，图 5，不同模型与数据规模下的预测最优配比
9. []{#ref-9}**预印本** [Scaling Laws for Multimodal Data Mixtures](<https://arxiv.org/html/2610.14423v3>)，2026，图 3，跨模态迁移系数与边际价值
10. []{#ref-10}**原始论文** Wei 等，[Emergent Abilities of Large Language Models](<https://arxiv.org/abs/2206.07682>)，TMLR 2022，§3–4
11. []{#ref-11}**原始论文** Schaeffer 等，[Are Emergent Abilities of Large Language Models a Mirage?](<https://arxiv.org/abs/2304.15004>)，NeurIPS 2023，§2–3
12. []{#ref-12}**原始论文** Sardana 等，[Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](<https://proceedings.mlr.press/v235/sardana24a.html>)，ICML 2024，§3–4
13. []{#ref-13}**官方技术资料** OpenAI，[Learning to reason with LLMs](<https://openai.com/index/learning-to-reason-with-llms/>)，2024，训练时与测试时计算曲线
14. []{#ref-14}**原始论文** Tan 等，[Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study in Mathematical Reasoning](<https://aclanthology.org/2026.acl-long.1444/>)，ACL 2026，§3.1–3.4
15. []{#ref-15}**原始论文** DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](<https://arxiv.org/html/2501.12948>)，2025，§2.2
16. []{#ref-16}**原始论文** Khatri、Madaan 等，[The Art of Scaling Reinforcement Learning Compute for LLMs](<https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ea88aca02640cca54c1231db8cacdd-Abstract-Conference.html>)，ICLR 2026，图 1 与式 (1)
17. []{#ref-17}**原始论文** Cheng 等，[IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL](<https://proceedings.mlr.press/v306/cheng26n.html>)，ICML 2026，固定采样计算的三维分配
18. []{#ref-18}**原始论文** Wei 等，[Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](<https://arxiv.org/abs/2201.11903>)，NeurIPS 2022，图 1
19. []{#ref-19}**原始论文** Snell 等，[Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](<https://arxiv.org/html/2408.03314>)，ICLR 2025，§5–7
20. []{#ref-20}**原始论文** DeepSeek-AI，[Inference-Time Scaling for Generalist Reward Modeling](<https://arxiv.org/abs/2504.02495>)，2025，奖励范式、SPCT 与 Meta RM
21. []{#ref-21}**原始论文** Novikov 等，[Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](<https://arxiv.org/abs/2501.09732>)，CVPR 2025，噪声搜索与验证器
22. []{#ref-22}**原始论文** Noise Trajectory Search 作者团队，[Test-Time Scaling of Diffusion Models via Noise Trajectory Search](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/7e62167d35d1e830fd6afe5c899ed124-Abstract-Conference.html>)，NeurIPS 2025，去噪轨迹搜索
23. []{#ref-23}**原始论文** METR，[Measuring AI Ability to Complete Long Software Tasks](<https://arxiv.org/html/2503.14499>)，2025，§3.1、图 1 与图 4
24. []{#ref-24}**官方研究报告** METR，[AI R&D-relevant model capabilities are improving rapidly and are getting harder to measure](<https://metr.org/blog/2026-11-20-q4-2026-capability-update/>)，2026，任务集扩展和评测边界
25. []{#ref-25}**原始论文** Google Cloud AI Research，[Deep Researcher with Test-Time Diffusion](<https://arxiv.org/html/2507.16075>)，2025，§3、图 2
26. []{#ref-26}**官方技术资料** Anthropic，[How we built our multi-agent research system](<https://www.anthropic.com/engineering/multi-agent-research-system>)，2025，内部研究评测与 token 总量
27. []{#ref-27}**原始论文** Google Research，[TUMIX: Multi-Agent Test-time Scaling with Tool-Use Mixture](<https://arxiv.org/html/2510.01279>)，2025，跨轮上下文和早停
28. []{#ref-28}**原始论文** Kim 等，[Towards a Science of Scaling Agent Systems](<https://arxiv.org/html/2512.08296v1>)，2025，协作拓扑和任务依赖
