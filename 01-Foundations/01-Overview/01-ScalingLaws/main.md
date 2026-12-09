<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.1 Scaling Law (DONE)

::: {.source-credit}
By: 侯宇博, ZOMI
:::

我们正在经历大模型从模型规模扩展到智能系统扩展 5 个技术快速变革的时代：Pre-Training Scaling、Post-Training Scaling、Inference-Time Scaling、Agentic Scaling、Multi-Agent Scaling。本节沿模型从学习到执行的过程，分析每个 Scaling law 阶段的对整个系统带来的变化与冲击。

![五种 Scaling 扩展范式。左侧列出各阶段的投入，右侧示意计算投入如何从模型训练扩展到智能系统](images/overview.png){#fig-overview width="100%"}

## Scaling Law 发展与演进

过去，增加大模型参数、训练数据和预训练算力是提升 LLM 能力的主要手段。后来，后训练开始通过强化学习的轨迹采样和反馈优化策略，推理时消耗更多的算力和带宽，对一道具体数学题更精确地进行演绎计算。进入 Agent 时代，系统资源还可以投向检索、根据真实环境执行和多 Agent 之间协作。

![训练计算量的历史趋势与 Scaling 研究演进](images/scaling-trend.png){#fig-timeline}

@fig-timeline 的蓝线是 Epoch AI [[1]](#ref-1) 数据中有记录的语言模型年度最高训练 FLOPs，绿色标注标出研究开始关注的新问题。

如果要让一个数学助手稳定解决更难的问题，新增算力有几种用法。训练时，可以让模型读到更多数学材料，也可以用可验证的解题轨迹调整策略。接到一道题时，可以让现有模型多推导几步，或生成几份解答再挑选。如果答案依赖题外的资料和计算，系统还要决定查什么、何时验证，以及哪些工作能分给多个 Agent。五种 Scaling 就是从这些不同位置观察计算投入。

| 观察层次 | 扩展范式 | 增加的投入 | 主要观测量 |
| --- | --- | --- | --- |
| 模型能力构建（Training-Time） | Pre-Training、Post-Training | 参数、数据、训练 FLOPs、反馈、rollout 和更新 | 验证 loss、任务通过率、训练成本 |
| 模型能力调用（Inference-Time） | Inference-Time | 推理长度、候选、搜索、验证 | 请求质量、推理成本与时延 |
| 系统能力扩展（System-Level） | Agentic、Multi-Agent | 工具、交互轮数、任务分解、Agent 数量与拓扑 | 任务成功率、每成功任务成本、端到端时延 |

三个层次可以在同一个系统里叠加。一个 Agent 在调用工具前可以用 Best-of-N 选行动方案，它的工具策略也可以通过 RL 后训练改进。预训练研究已在多种受控实验中拟合出经验幂律。后训练和推理时实验需要说明任务、奖励与验证器，Agent 系统的收益还受环境和任务依赖影响。下文按实验证据说明每种扩展的适用范围。

工程上可以把目标写成一个约束问题。设 $Q_{\rm valid}(\mathbf{x})$ 是配置 $\mathbf{x}$ 在评估期内完成并通过质量验收的任务数，$C$ 是总成本，$T_{99}$ 是端到端 P99 时延，$M_{\rm peak}$ 是峰值显存，则有

$$
\max_{\mathbf{x}} Q_{\rm valid}(\mathbf{x})
\quad\text{s.t.}\quad C(\mathbf{x})\le B,\;
T_{99}(\mathbf{x})\le\tau,\;
M_{\rm peak}(\mathbf{x})\le M_{\rm cap}.
$$

$B$、$\tau$、$M_{\rm cap}$ 分别是成本、时延和显存上限；并发容量也可单独设约束。训练是先付出的投入，需要结合模型上线后处理的请求量核算。一次请求的模型计算、工具执行和等待则可以直接记录。下面先从最容易控制变量的一笔预算开始，即预训练 FLOPs 怎么分给参数和数据。

## Pre-Training Scaling：预训练扩展

预训练的扩展问题是，在给定计算预算时，参数规模和训练数据量该怎样分配。下面从语言模型的经验规律讲到稀疏架构和混合模态。

### Kaplan Scaling Law 参数&数据&算力

只有当其他资源足够时，才能看清单独增加参数、数据或计算量的效果。Kaplan 等 [[2]](#ref-2) 用 WebText2 训练 Transformer，测量验证交叉熵。设 $N$ 为非嵌入参数量，$D$ 为训练数据集大小，$C_{\min}$ 为按临界 batch 口径修正的有效计算量，论文 §1.1、§5.1 给出三条近似关系：

$$
\begin{aligned}
L(N)&\approx (N_c/N)^{\alpha_N}, &\alpha_N&\approx0.076,\quad N_c\approx8.8\times10^{13},\\
L(D)&\approx (D_c/D)^{\alpha_D}, &\alpha_D&\approx0.095,\quad D_c\approx5.4\times10^{13},\\
L(C_{\min})&\approx (C_c/C_{\min})^{\alpha_C}, &\alpha_C&\approx0.050,\quad C_c\approx2.3\times10^8.
\end{aligned}
$$

![Kaplan 等图 1。有效计算量、训练数据集大小与非嵌入参数量的单因素拟合](images/paper-kaplan-scaling-laws.png){#fig-kaplan}

@fig-kaplan 从左到右改变有效计算量、数据集大小和参数量。纵轴是 WebText2 上的交叉熵。对 $L=Ax^{-\alpha}$ 取对数，得到 $\log L=\log A-\alpha\log x$，所以双对数坐标上的斜率是 $-\alpha$。以参数为例，翻倍后 loss 约为原来的 $2^{-0.076}\approx0.949$。每次翻倍带来的相对改善近似相同，所需新增参数却越来越多。若模型写成 $L=E+Ax^{-\alpha}$，取对数的对象是超出常数项的 $L-E$。

同时改变参数和数据时，就要找当前的瓶颈。@fig-kaplan-fixed-data 固定数据集大小，横轴是非嵌入参数，纵轴是测试 loss。21M token 那条曲线很快趋平，22B token 那条曲线在 $10^9$ 参数附近仍下降。论文图 4 反过来固定参数量，同样观察到小模型继续增加数据时收益变小。论文图 2 还表明，在该实验中，大模型达到同一 loss 所需的训练 token 较少；但每个 token 更贵。图 8 的跨语料验证也显示，换语料后 loss 会偏移。这些条件决定了单因素曲线能外推多远。

![Kaplan 等图 9 左。不同训练集大小下，测试 loss 随模型参数量变化](images/paper-kaplan-data-bottleneck.png){#fig-kaplan-fixed-data}

### Chinchilla 固定训练资源

假设训练预算只有 1000 PF-days，即 $8.64\times10^{22}$ FLOPs。用它训练 100B 模型，还是用 30B 模型处理更多 token？Dense 模型的训练主要做矩阵乘。一次乘加按 2 FLOPs 计，主权重的 forward、输入梯度和权重梯度各贡献一份数量级相当的矩阵乘，因此可用 $C\approx6ND$ 作一阶估算。这里的 $D$ 是训练中处理的 token 数。100B 模型约能处理 144B token，30B 模型约能处理 480B token。参数越多，留给数据的预算就越少；参数过少时，模型又无法充分利用数据。固定预算下因此可能出现两端较高、中间最低的 loss 曲线。

Hoffmann 等 [[4]](#ref-4) 用三种方法找这个最低点，实验覆盖 400 多次训练。**IsoFLOP** 直接固定预算，试不同的模型大小，并相应调整训练 token 数。@fig-chin-isoflop 左图横轴是参数，纵轴是训练 loss。每条 U 形曲线对应一个 FLOPs 预算。中图和右图分别用各预算的谷底拟合最优参数量和 token 数。

![Hoffmann 等图 3。IsoFLOP 曲线及各计算预算的最优参数量、训练 token 数](images/paper-chinchilla-isoflop.png){#fig-chin-isoflop}

**训练曲线包络**从另一批训练轨迹找同一个问题的答案。@fig-chin-envelope 左图在共享的 FLOPs 横轴上比较不同规模的训练曲线，同一预算下取最低 loss。中图和右图再用最低点对应的参数与 token 数拟合前沿。两种方法对训练点的取样方式不同。比较时需要让 learning rate 的衰减周期与各自训练长度配合，避免把训练进度的差异计成参数或数据的影响。

![Hoffmann 等图 2。训练曲线包络与由包络得到的最优参数、token 数](images/paper-chinchilla-training-envelope.png){#fig-chin-envelope}

**联合拟合**给出可以直接求导的模型。令 $L(N,D)=E+A N^{-\alpha}+B D^{-\beta}$，$E$ 是拟合中的不可约项，后两项分别表示参数、数据有限带来的额外 loss。用 $D=C/(6N)$ 消去数据量：

$$
\begin{aligned}
L_C(N)&=E+A N^{-\alpha}+B(6N/C)^\beta,\\
\frac{dL_C}{d\log N}&=-\alpha A N^{-\alpha}+\beta B(6N/C)^\beta.
\end{aligned}
$$

增加参数会让第一项下降，但减少可训练的 token 又会让第二项上升。二阶导数为正，两个边际贡献相等时得到唯一极小值：

$$
N_* = G(C/6)^{\beta/(\alpha+\beta)},\qquad
D_* = G^{-1}(C/6)^{\alpha/(\alpha+\beta)},\qquad
G=\left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)}.
$$

论文表 2 中，训练曲线包络、IsoFLOP、联合拟合得到的参数指数依次约为 0.50、0.49、0.46。用附录的舍入系数代入最后一项约得 0.45。由于拟合使用的目标和样本权重不同，三个估计无需相等。参数和数据指数都接近 0.5 时，预算扩大四倍，两者各扩大约两倍。论文还用近似相同的算力训练了 70B、约 1.4T token 的 Chinchilla，与 280B、约 300B token 的 Gopher 对照，两者的 5-shot MMLU 分别为 67.6% 和 60.0%。

把文章开头的两种配置代入历史系数 $(E,A,B,\alpha,\beta)=(1.69,406.4,410.7,0.34,0.28)$，100B 和 30B 的拟合 loss 分别约为 2.0724 和 2.0215。这个拟合在该预算下的极小值还要偏小，约 13.67B。下面保留原算例的默认预算 $6\times10^{23}$ FLOPs，50B 配置约可训练 2.00T token，loss 为 1.9313，谷底约为 32.79B、3.05T token、loss 为 1.9292。改变预算会切换整条曲线，改变参数量会沿曲线移动。这里使用历史拟合系数，LLMSys 参考模型的实际训练结果需要另行校准。

```{=html}
<iframe src="images/scaling-lab.html?mode=pre" title="固定训练预算算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 训练效率与超参数扩展

确定了模型和总 token 后，还要决定怎样分 batch。同样的 token 可以分成许多小 batch，也可以用较少的大 batch。若 batch size 远低于 critical batch size，增大 batch 通常会减少达到目标 loss 所需的 optimizer steps。增大到临界范围以上，step 数的下降开始趋缓，为达到同一 loss 处理的总 token 可能反而增加。临界值也会随目标 loss 改变。

Step Law [[3]](#ref-3) 固定 1B 模型和 100B 训练 token，在不同的 learning rate 与 batch size 下训练。@fig-step-law 的横轴是 learning rate，纵轴是 batch size，等值线显示测试 loss。红叉是实验找到的最低点，星号是 Step Law 的预测。比较配置时，batch size 影响 step 数和并行效率，learning rate 决定这些更新怎样累积，二者需要一起选择。

![Step Law 图 1。固定模型和训练 token 预算时的 learning rate 与 batch size 搜索](images/figure-qa/step-law.png){#fig-step-law width="74%"}

### Beyond Chinchilla

固定训练预算得到的最优模型只考虑了训练阶段。模型上线后要处理的 token 越多，每次推理节省的计算就越重要。Sardana 等 [[12]](#ref-12) 把两笔计算放进生命周期预算。对以稠密矩阵乘为主的模型，一阶近似为

$$
C_{\rm life}\approx 6ND_{\rm train}+2ND_{\rm serve}.
$$

$D_{\rm train}$ 是训练 token 数，$D_{\rm serve}$ 是模型上线后累计执行相应矩阵乘的推理 token 数。固定目标 loss $L_0$，令 $\ell=L_0-E$。当 $AN^{-\alpha}<\ell$ 时，达到该目标所需的训练 token 为 $D_{\rm train}(N)=[B/(\ell-AN^{-\alpha})]^{1/\beta}$。减小模型会降低每次推理的计算，却需要更多训练数据。模型缩到参数项接近 $\ell$ 时，所需训练数据会急剧增加。部署期推理 token 足够多、可用数据也足够时，小模型加长训练可能更省总算力。

![Sardana 等图 2。模型部署期的推理 token 与目标 loss 对生命周期最优配置的影响](images/paper-lifetime-optimal.png){#fig-lifetime-optimal}

@fig-lifetime-optimal 横轴是部署期累计推理 token，纵轴是目标 loss。左图用 Chinchilla 配置的总 FLOPs 除以生命周期最优配置的总 FLOPs，比值越大表示节省越多。中图和右图用最优配置的参数量、训练 token 数分别除以 Chinchilla 对应值。固定目标 loss 沿横轴向右，比较三幅图就能看到节省的推理算力如何换来更长的训练。实际部署还要分别核算 prefill、decode、前缀复用与显存、带宽、时延。

### Dense、MoE 与多模态 Scaling

**架构改变时，先区分存了多少参数和每个 token 实际用了多少参数。** 对 MoE，设 $P$ 为公共参数，$L$ 为 MoE 层数，每层有 $E_r$ 个路由专家、$E_s$ 个共享专家，每个专家有 $X$ 个参数，每 token 选 $k$ 个路由专家，则参数量为

$$
N_{\rm total}=P+L(E_r+E_s)X,\qquad N_a=P+L(k+E_s)X.
$$

固定 $k$ 增加专家时，总容量变大，单 token 激活的专家数保持相同。Clark 等 [[5]](#ref-5) 同时扫基础模型和专家规模。@fig-routed-scaling 左图按基础规模看专家数与验证 loss，中图沿等 loss 曲线比较基础规模和专家数量，右图用论文拟合的有效参数量对照稠密与路由模型。有效参数量是解释 loss 的量，核算显存、算力和通信仍要分别看物理权重、激活算子和路由负载。

![Clark 等图 1。基础模型规模、专家数量、验证 loss 与拟合的有效参数量](images/paper-routed-scaling.png){#fig-routed-scaling}

| 指标 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
| --- | ---: | ---: |
| Backbone总参数 | 约 50B | 约 500B |
| 单 token 激活Backbone参数 | 约 50B | 约 40B |
| 单 token 的主要计算 | 稠密矩阵乘 | 稀疏激活部分专家 |

500B-A40 的总权重显著更多，每 token 的参数相关计算却与 50B Dense 处在同一量级。是否能在固定训练预算下处理更多 token，还取决于专家负载、跨设备通信与放置。模型层序、权重容量与算子核算见 [1.5《参考大模型》](../05-Models/section.qmd)。

**数据组成变化时，总 token 相同也可能学到不同的东西。** Aghajanyan 等 [[6]](#ref-6) 将混合模态训练与单模态基线对照，观察到不同模态之间有时能共享学习信号，有时会竞争同一模型容量。数据配比研究 [[8]](#ref-8) 将域权重与模型大小、总 token 一起拟合。@fig-multimodal-transfer 给出另一组联合拟合 [[9]](#ref-9)，左侧矩阵的行是来源模态，列是目标模态。视觉对音频、文本对音频的对数迁移系数分别为 $-0.795$ 与 $-0.102$，两项都为负，视觉对音频的影响更强。反过来，音频对文本、视觉为 $+0.146$、$+0.130$，留一拟合为 $0.009\pm0.366$ 和 $0.104\pm0.231$。作为对照，视觉到音频的留一结果为 $-0.798\pm0.093$。右侧以复用轮数为横轴，对照音频和视觉数据的边际价值。第 3 轮分别约等价于一轮独立数据的 43.2% 与 23.2%。这些估计依赖该实验的 MoE、分词和评测设置。

![多模态数据配比研究图 3。模态迁移矩阵与音频、视觉数据的重复利用](images/paper-multimodal-transfer.png){#fig-multimodal-transfer}

**Diffusion 的训练规模还取决于每张图要处理多少 patch。** Peebles 与 Xie [[7]](#ref-7) 用 DiT 处理带噪的潜空间表示。设潜空间边长为 $I$、patch 边长为 $p$，每张图对应 $(I/p)^2$ 个位置。缩小 patch 时，同一个参数规模也要做更多计算。@fig-dit-fid 固定训练步数为 400K，横轴是单次前向 GFLOPs，纵轴是 ImageNet FID-50K，颜色区分 Transformer 规格。图中前向计算较高的配置通常有较低的 FID，表明模型规模和 patch 数都需要计入。同一模型训练完成后，推理还可以增加去噪或搜索计算，后文再比较两种投入。生成架构细节见 [2.8《扩散模型与生成架构》](../../02-Models/08-Diffusion/section.qmd)。

![Peebles 与 Xie 图 8。固定训练步数下，DiT 的前向 GFLOPs 与 FID-50K](images/paper-dit-fid.png){#fig-dit-fid}

### Emergence：从训练 loss 到下游能力

训练 loss 可以平滑下降，下游得分却可能在某处突然上升。Wei 等 [[10]](#ref-10) 报告了多项 few-shot 任务中出现的转折。@fig-emergence-tasks 按训练规模和模型系列对比分数。要先核对任务的随机基线，再看模型是在少数规模点上跨过基线，还是在多个点上逐渐改善。

![Wei 等的涌现能力实验。不同模型规模、模型系列与任务随机基线](images/paper-emergent-abilities.png){#fig-emergence-tasks}

Schaeffer 等 [[11]](#ref-11) 用同一批乘法答案重新评分。@fig-mirage-metrics 左图按严格匹配计分，右图使用负 token 编辑距离。横轴仍是模型规模，变的是纵轴怎样给接近正确的答案计分。严格评分下看似突然出现的能力，可以在连续指标上呈现渐进变化。这组实验说明评分规则能够制造或放大转折，判断其他任务仍要回到各自的实验。

![Schaeffer 等图 3 的乘法实验分图。严格匹配准确率与负 token 编辑距离](images/paper-mirage-metrics.png){#fig-mirage-metrics}

假设一道题包含 $k$ 个步骤，每步独立且成功概率相同，记为 $p$。平均单步正确率是 $p$，整题全对率是 $p^k$。当 $k=20$，把 $p$ 从 0.90 提到 0.95，整题全对率从 12.16% 升到 35.85%。算例用相同的过程同时画出两种指标。真实任务还存在相关错误和纠错。若目标是提高最终解答质量，就需要知道奖励什么样的解题过程与结果，这正是后训练要解决的问题。

```{=html}
<iframe src="images/scaling-lab.html?mode=metric" title="指标效应算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

## Post-Training Scaling：后训练扩展

在预训练模型上继续投入算力，可以采样更多轨迹、获取更多反馈或做更多次更新。三种投入怎样影响学习效果，取决于训练阶段和所用反馈。

### 后训练计算与反馈数据

预训练得到可继续使用的模型。要让数学助手更常给出可检查的解答，监督微调可以提供题目与示范解答，偏好优化可以对照候选质量，强化学习则从当前策略采样、根据反馈更新权重。这几种方式共享一个特点：今天付出的训练成本会改变之后多个请求使用的策略。单次请求在权重固定时生成更多答案，属于另一笔预算。

@fig-rl-loop 展开了 RL 的计算闭环。训练端给定 prompt，rollout 端生成候选，环境或验证器返回结果和奖励，训练端据此更新策略。实际运行中，长输出可能拖慢整批采样，奖励进程可能在等工具，训练进程可能在等轨迹。生成和训练分开后可以重叠一部分工作，也可能用上较旧的权重，因此轨迹要记录策略版本、生成配置与奖励。GRPO 等更新算法见 [大模型 RL 算法](../../03-PostTraining/06-LLMRL/section.qmd)。

![后训练中的 rollout、环境、验证与策略更新](images/rl-loop.png){#fig-rl-loop width="100%"}

### RL Scaling：训练投入与通过率

追加 RL 算力可以延长训练，也可以改变每次采样和更新的配置。DeepSeek-R1-Zero [[15]](#ref-15) 从 DeepSeek-V3-Base 出发，用规则奖励和 GRPO 训练。@fig-r1-accuracy 横轴是训练 step，纵轴是 AIME 正确率。Pass@1 看一次生成，Cons@16 从 16 次生成中聚合答案，两条曲线的差距包含测试时采样的贡献。论文同一组实验还记录到平均回答随训练变长。比较训练带来的改善时，要固定采样与评测设置，同时把生成长度计入成本。

![DeepSeek-R1 图 1(a)。R1-Zero 强化学习过程中 AIME Pass@1 与 Cons@16 的变化](images/paper-r1-accuracy.png){#fig-r1-accuracy}

如果已经训练到某个预算，下一笔算力能提高多少通过率？ScaleRL [[16]](#ref-16) 在给定基座、数据和训练方案时拟合饱和曲线，相关实验累计使用超过 40 万 GPU 小时。在该口径下，设 $C$ 为 RL 计算预算，$R_0$ 为低预算时的验证通过率，$A$ 为拟合上限，$C_{\rm mid}$ 为取得一半提升所需的预算，$b>0$ 决定对数预算轴上的陡峭程度：

$$
R(C)=R_0+\frac{A-R_0}{1+(C_{\rm mid}/C)^b}.
$$

![ScaleRL 图 1。验证集预算外推和 AIME 2024 下游对照](images/paper-scalerl.png){#fig-scalerl}

@fig-scalerl 左图用早期验证点拟合再与延长训练的验证点比较，右图单独报告 AIME 2024。两图横轴是 GPU 小时，纵轴是通过率。验证集用于检查这个外推是否站得住，下游评测用于观察收益是否迁移。两种配置如果拟合上限接近、$C_{\rm mid}$ 却差得多，达到同一目标的成本会不同。GPU 小时是设备数乘以设备占用时间。换算 FLOPs 需要 GPU 型号、精度、有效吞吐，以及 rollout、验证和更新是否都计入。

### 固定预算下的采样、题量与更新

把一批 rollout 都给少数难题，可以探索同一题的不同解法。把同一笔算力分给更多问题，则能扩大反馈覆盖。设每个更新 step 有 $q$ 个 prompt，每题生成 $G$ 条轨迹，共更新 $U$ 次，平均输出长度 $\bar T$，每 token 执行矩阵乘所用的参数为 $N_{\rm mat}$。光是候选生成，就约需要

$$
C_{\rm rollout,gen}\approx 2N_{\rm mat}qUG\bar T.
$$

完整 RL 预算还包括输入 prefill、奖励计算、参数更新等。固定上式这部分预算时，增加 $G$ 就需要减少题数、更新次数或平均输出长度。IsoCompute Playbook [[17]](#ref-17) 对这三个分配维度做了实验。@fig-iso-frontier 固定每个 batch 32 道题，横轴是累计 rollout 数，纵轴是验证奖励，分别比较易题与难题。较大组在部分预算区间有优势，最合适的组大小会随预算、难度变化。

![IsoCompute Playbook 图 6。每个 batch 固定 32 道题，不同 rollout 组大小与验证奖励](images/figure-qa/iso-frontier.png){#fig-iso-frontier}

用一个二元奖励算例隔开这两种作用。如果一条轨迹独立正确的概率是 $p$，一组 $G$ 条轨迹里同时有成功和失败的概率是 $1-p^G-(1-p)^G$。当 $p=0.2$、总轨迹数是 64，$G$ 从 4 增到 8，单组出现对照的概率从 58.88% 升到 83.22%，整批预期混合组却从 9.42 降到 6.66。每题更容易出现可以比较的反馈，同一批里得到这种反馈的题目可能更少。算例描述的是独立二元奖励，真实轨迹有相关性，奖励也可能有多个维度。

```{=html}
<iframe src="images/scaling-lab.html?mode=rl" title="固定 Rollout 预算算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

估算工程开销时还要保留三个独立计数。仓库 W04 每题最多 8 条候选，输入 2048 token、每条最多输出 8192 token。独立前缀下，候选生成合计处理 16,384 个输入 token，最多输出 65,536 个 token。若验证器逐条读完整序列，还要处理最多 81,920 个输入 token。按冻结模型的算子口径，50B Dense 的 rollout prefill、decode、一次策略训练 pass 分别约为 $1.561\times10^{15}$、$6.642\times10^{15}$、$2.469\times10^{16}$ FLOPs，500B-A40 MoE 对应 $1.271\times10^{15}$、$5.987\times10^{15}$、$1.995\times10^{16}$ FLOPs。奖励模型、参考策略、优化器与通信另计。

### 反馈质量与数据复用

扩大题库、重复使用高质量题、对同一题多生成几次，是三种不同的投入。独立 prompt 决定题型和难度覆盖。每题被访问的次数决定反馈重复出现的频率。在 on-policy 训练里，重复访问一道题时通常用更新后的策略重新生成轨迹，因此仍可获得新反馈。

Tan 等 [[14]](#ref-14) 在 Qwen2.5 0.5B–72B 的数学推理实验中独立改变模型规模、数据量和计算量。@fig-rl-cross-scale 的横轴是计算量，纵轴是测试 loss，实线按各模型的早期点拟合，虚线外推。数据受限时，大模型在相同独立题量下通常能达到更好的测试表现，样本效率的改善在 32B 以上趋缓。固定 FLOPs 时，还要考虑较小模型可能完成更多次更新。

![Tan 等 ACL 2026 版图 1(c–d)。Base 与 Instruct 模型的早期拟合和计算外推](images/paper-rl-cross-scale.png){#fig-rl-cross-scale}

论文的复用实验固定总访问量 $D_{\rm total}=D_{\rm unique}\tau$ 和题目难度排序，只改变独立题数与重复因子 $\tau$。在 7B Base 的数学实验中，$\tau\le25$ 时没有观察到明显的最终测试退化，$\tau=100$ 出现过拟合。扩题还是复用，应看留出集主要缺哪类题、奖励是否可核验，以及同一题能否继续产生有区别的解法。完成这些训练决策后，模型权重可以固定下来，计算再按每道题的需要分配。

## Inference-Time Scaling：推理时扩展

模型权重固定后，额外算力可以用来延长推理、搜索候选或验证结果。不同分配方式的收益取决于任务难度和反馈是否可用。

### 固定权重后的预算分配

同一个模型接到一道难题，可以多生成几步，也可以提出更多候选，再花计算验证。请求总预算可写为 $C_{\rm test}=C_{\rm generate}+C_{\rm verify}+C_{\rm search}$，其中搜索项只算调度、分支管理等尚未计入生成或评分的工作。候选数、输出长度和验证方式会同时影响 FLOPs、并行度、KV 容量及端到端时延。给一道难题多分预算时，首先要知道新增计算是用来延长路径、拓宽搜索，还是提高判断质量。

OpenAI 的 o1 报告 [[13]](#ref-13) 把 RL 训练与测试时计算的效果放在同一对照中。@fig-o1-compute 的纵轴是 AIME Pass@1，左侧横轴改变训练计算，右侧改变测试时计算。原报告未给出两侧可直接互换的绝对 FLOP 刻度。报告也给出了最终答案的不同选择方式：单次生成平均约为 74%，64 次多数表决约为 83%，从 1,000 个样本用学习到的打分器重排约为 93%。最后两项同时改变了采样量和选答案的方法，不能把差值单独归给一个变量。

![OpenAI o1 报告。训练时计算与测试时计算和 AIME Pass@1 的关系](images/paper-o1-compute.png){#fig-o1-compute}

### 深度扩展：延长一条推理路径

对需要多步演算的题，模型可能要列中间结果、检查约束，再修订答案。Chain-of-Thought [[18]](#ref-18) 用带过程的示例，让模型更可能显式生成这些中间步骤。@fig-cot 把直接作答和带推导的示例放在一起，展示提示怎样改变输出方式。生成更长的推导会增加串行 decode 工作量，也会延长必须等待的关键路径。新增 token 是否有用，取决于它们能否补上推导或检查，而非简单重复已得结论。

![Wei 等图 1。直接回答与带中间推导的 CoT 提示示例](images/paper-cot-prompting-example.png){#fig-cot}

### 宽度扩展：生成候选、搜索与验证

若同一题可能有多种解法，一条路径走错时，可以重新采样或在中途分支。Best-of-N 生成多份完整解答，再根据验证或评分选一份。Self-Consistency 用最终答案的一致性投票，依赖足够多独立且可归一化的答案。Beam Search 在每一步保留少量得分较高的部分路径。过程奖励模型（PRM）给中间步骤打分，可以及早剪掉低质量分支。Snell 等 [[19]](#ref-19) 也比较了向前生成一小段再评价当前分支的做法。@fig-prm 对照完整路径筛选与逐步保留路径，读图时要看评分发生在什么时候、每次评分后有哪些路径还可继续。

![Snell 等。Best-of-N、Beam 与 Lookahead 在不同位置展开和筛选推理路径](images/paper-snell-prm-search-paths.png){#fig-prm}

用 $p$ 表示一个候选正确的概率。如果 $n$ 个候选独立，至少出现一个正确答案的概率为

$$
P_{\rm hit}(n)=1-(1-p)^n,\qquad
P_{\rm hit}(n+1)-P_{\rm hit}(n)=p(1-p)^n.
$$

这只是候选覆盖。实际交付正确率还要乘上“至少有一个正确候选时，验证器选对”的条件概率。$p=0.2$、$n=8$ 时，理想覆盖为 83.22%。若模型反复犯同一种错，独立假设会高估收益；若验证不可靠，正确候选也可能被筛掉。并行生成一般要同时保留更多 KV cache，复用前缀可以节省部分 prefill。串行请求则会拉长端到端时延。算例可同时改变候选数量与条件选对率，观察哪一项是瓶颈。

```{=html}
<iframe src="images/scaling-lab.html?mode=infer" title="候选与验证算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### 自适应扩展：按难度分配计算

不同题目在同样的增量预算下获益不同。容易题第一份答案往往已接近正确，少量修订或验证就能结束。困难题可能需要先并行探索不同方法，再选一条继续推导。Snell 等 [[19]](#ref-19) 在一组 MATH 实验中改变同一生成预算里串行修订和并行候选的比例。@fig-snell-allocation 左图横轴是串行与并行之比，颜色对应生成次数，纵轴是准确率。右图固定 128 次生成，横轴按难度分组，比较各组适合的比例。分组结果说明，题目难度与可用预算会共同改变最合适的策略。

![Snell 等图 7。串行修订与并行采样的预算比例及难度分组对照](images/paper-snell-allocation.png){#fig-snell-allocation}

同一研究还按 FLOPs 比较小模型追加测试计算与大模型贪心生成。同一难度组里，小模型的曲线超过大模型基线时，多算一次请求才有机会换掉一部分训练投入。基础模型很少提出可行解、验证器又不能可靠判断时，继续加候选的收益会受限。工程上可以先低成本试答，在验证置信度不足时增加预算，同时给难度估计、请求时限和 KV 峰值设定明确的计量口径。

### 生成式 Verifier 与 Diffusion 推理扩展

验证器本身也可以从增加计算中获益。DeepSeek-GRM [[20]](#ref-20) 为同一个输入采样多组评价原则和评语，再投票或用 Meta RM 筛选。@fig-grm-performance 横轴是采样的评分结果数 $k$，纵轴是基准分数。Pointwise GRM 从 1 次增加到 32 次时，投票和 Meta RM 聚合分别改善约 3 分和 5 分。在这类配置中，系统要给评语生成与 Meta RM 的评分分别计费。SPCT 用于训练这种 Verifier，RFT、规则强化学习与奖励建模细节见 [3.4《奖励建模与偏好优化》](../../03-PostTraining/04-PreferenceOpt/section.qmd)。

![DeepSeek-GRM。评分样本数量与投票、Meta RM 聚合的收益](images/paper-deepseek-grm-sampling.png){#fig-grm-performance}

Diffusion 也有相同的预算选择。单纯增加去噪步骤，把计算用在一条路径上。随机搜索从多个初始噪声生成样本，Zero-Order Search 在已有噪声附近试探，轨迹搜索还可以在去噪中途分支。Novikov 等 [[21]](#ref-21) 与后续的 Noise Trajectory Search [[22]](#ref-22) 都考察了这些机制，但需要分开核算各自实验使用的评分器和预算。@fig-diffusion-nfe 横轴是合计的去噪函数评估次数（NFE），上排观察 ImageNet 的 FID 与 IS，下排观察 DrawBench 的 CLIPScore 和美学分数。对齐 NFE 才能比较计算花在去噪还是搜索上。同一 NFE 在模型、分辨率或引导方式改变后未必对应同样 FLOPs，外部评分还要单独计费。

![Novikov 等图 1。通过延长去噪与增加搜索来投入额外 NFE 的质量对照](images/paper-diffusion-nfe.png){#fig-diffusion-nfe}

推理时扩展解决一次模型调用如何用好更多计算。如果解题需要检索题外证据或运行工具，下一步该做什么还取决于执行后得到的新信息。这就进入 Agent 的交互问题。

## Agentic Scaling：智能体任务扩展

任务跨越多轮工具调用后，模型需要把前几步的结果留到后面使用。任务时长、环境反馈和重试机会会共同影响完成率。

### Task Horizon：时间拉长后还能完成吗？

一次作答正确与连续完成整项任务之间有很大差距。长任务需要模型记住之前已查到什么、执行有没有成功，并在判断出错时修正计划。METR [[23]](#ref-23) 用人类专家完成相同任务所需的时间作为难度标尺。令 $t$ 为人类基准时长，模型的成功率可用 $\operatorname{logit}P_{\rm success}(t)=a+b\log t$ 拟合。当 $b<0$ 时，成功率为 50% 对应的时域是 $\exp(-a/b)$；80% 时域为 $\exp((\operatorname{logit}0.8-a)/b)$。这个时域以人类完成任务的时间为单位。Agent 实际跑了多久、用了多少次调用，需要另行记录。

![METR 图 1。模型发布日期与 50% 任务时域，阴影为置信区间](images/paper-metr-horizon.png){#fig-metr-horizon}

@fig-metr-horizon 的横轴是模型发布日期，纵轴是 50% 任务时域。每个点来自一个成功率拟合。例如同一研究图 4 的 Claude 3.7 Sonnet 与 o3 时域分别约 54 分钟和 1 小时 50 分钟，长任务端的样本较少。历史趋势同时经过基座模型、工具与 scaffold 的变化。要检验同一个 Agent 多算几轮是否有效，应固定模型、工具和任务集，改变在线预算。METR 的后续评估 [[24]](#ref-24) 又扩大了任务范围，比较跨版本结果时还要对齐任务集。

### Interaction Scaling：用新观测改变下一步

对一个需要外部资料的题，额外的一次模型调用能重新解释已有材料，额外的一次工具调用则可能拿到原来没有的信息。Agent 把历史状态 $h_t$ 用于选择行动 $a_t$，环境返回观测 $o_{t+1}$，然后把观测写入下一轮状态。新证据如果否定了原来的判断，下一轮就要改搜索词、调整计划或停止。交互越多，能够查证的范围越大，也会增加等待、读写状态和重读上下文的成本。

![Agent 与环境的交互。行动产生新观测，观测进入下一轮决策](images/agent-loop.png){#fig-agent-loop width="100%"}

@fig-agent-loop 上半部是在给定输入内做推理，下半部多了来自环境的观测。若模型、工具和等待顺序执行，任务时延近似为 $\sum_t(T_{{\rm model},t}+T_{{\rm tool},t}+T_{{\rm wait},t})$，存在重叠时按关键路径核算。仓库 W08 的示例里，10 次调用累计有 81,920 个输入 token，命中历史前缀后需要新做 prefill 的是 45,056 个。本例说明复用状态可以降低一部分模型开销，工具运行时间仍要实测。prefill、decode 与 Prefix Cache 的实现见 [推理执行流程](../../../03-Software/14-Inference/01-InferenceFlow/section.qmd) 和 [KV Cache 管理](../../../03-Software/14-Inference/05-KVCache/section.qmd)。

### Reliability Scaling：验证与重试能挽回多少失败？

在由多步串行依赖组成的任务里，端到端成功率等于各阶段在前序已成功时的条件成功率之积。如果每个阶段必须完成，单次成功率为 $p$，允许独立尝试 $r$ 次，且失败可以立即识别，那么阶段成功率是 $s=1-(1-p)^r$。在阶段独立、同质的教学模型里，$H$ 阶段全部成功的概率是 $s^H$。

以十个阶段为例，$p=0.8$ 时完全不重试的成功率只有 10.74%。每阶段允许再尝试一次，阶段成功率变为 0.96，全程成功率提高到 66.48%，每个已到达阶段预期执行 1.2 次。总尝试还有提前终止的影响，前面失败的任务不会运行到后面的阶段。算例可以改变 $H$ 与重试次数来观察这个区别。若出错是因为权限不足、数据本身缺失或模型反复使用同一错误方法，简单重试的实际收益通常更低。对有副作用的工具，还要先确认状态能否恢复，再决定重放哪一步。

```{=html}
<iframe src="images/scaling-lab.html?mode=agent" title="交互步骤与重试算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

### Deep Research：把交互预算用在证据缺口上

例如在写技术报告时，一条性能结论缺少原始实验条件，系统可以把它拆成“找原论文、定位实验、核对坐标和单位”三个检查。TTD-DR [[25]](#ref-25) 把类似反馈分到两个粒度。**报告级修订**先生成初稿和研究计划，从未覆盖的事实里提出下一条搜索问题，用检索回答修改整份报告，再根据新稿决定下一轮查什么。**组件级修订**针对同一输入并行生成几个答案、计划或搜索问题，评审模型指出缺口，各候选据此修订并汇总，产物随后交给下一阶段。

![TTD-DR 图 2。研究计划、检索与报告修订形成的反馈过程](images/paper-ttd-dr-research-loop.png){#fig-ttd-dr}

@fig-ttd-dr 的外层状态是整份报告，内部状态是某个组件的候选。检索带来的新证据和模型对已有证据的重新整理都消耗预算，评估时应区分。有独立的证据缺口可以并行补查，同一结论依赖前面的验证时则必须等它完成。这种依赖结构决定了多 Agent 分工有没有意义。

## Multi-Agent Scaling：多智能体扩展

多个 Agent 可以并行尝试或按角色分工。多路探索带来的收益，要和重复工作、通信及结果汇总的成本一起看。

### 任务并行与专业化分工

设报告需要核查几个相互独立的证据来源。单 Agent 往往依次查证。多个 Worker 可以分别负责来源、不同工具或不同解题方向，由一个 Lead Agent 合并结果。如果子任务互相依赖，最慢的依赖链仍要等前序完成。加 Agent 的第一步因此是明确哪些结果可以独立获得、哪些结果必须同步、谁来检查冲突。

Anthropic Research [[26]](#ref-26) 用 Claude Opus 4 统筹、Claude Sonnet 4 Worker 并行检索。其内部研究评测里，这套配置相对单 Agent Opus 4 的得分提高 90.2%。同一工程文章也报告多 Agent 研究的 token 量约为普通聊天的 15 倍。两项比较的基线不同。这个案例的工程价值在于展示怎样拆分检索、给 Worker 独立上下文、把证据交回主节点，并让 Citation Agent 补上来源。

### 协作拓扑与通信机制

@fig-agent-topologies 以 Single Agent 为基线。Independent 让各分支执行期间独立工作，最后汇总。Centralized 由中心节点分发任务、协调与检查。Decentralized 允许同伴直接交流。Hybrid 同时保留中心和同伴通信。拓扑变了，能看到哪些信息、错误可以经过谁检查、多少上下文要被模型重复读取都会变。

![五种 Agent 拓扑。Single Agent、Independent、Centralized、Decentralized 和 Hybrid](images/figure-qa/agent-topologies.png){#fig-agent-topologies width="100%"}

TUMIX [[27]](#ref-27) 具体展示了跨轮共享的作用。多个 Agent 使用不同工具解同一道题，下一轮看到原始问题与共享候选，再决定如何修订。文章中部分评测的平均正确率在早期提高，但至少保留一个正确候选的覆盖率下降：不同分支可能逐渐采用同一个答案，也可能一起舍弃少数分支里的正确解。在作者实验中，带最少轮数限制的 LLM 早停判定，用约 49% 的模型调用接近完整流程的峰值表现，这个比例计入了判定调用。若 $M$ 个 Agent 每人生成 $s$ 个 token，下一轮都接收其余所有结果，就会增加 $M(M-1)s$ 个输入 token。实际系统可按任务依赖只共享有用证据或摘要。

### Agent 数量、协调成本与错误传播

Kim 等 [[28]](#ref-28) 在初版中把五种拓扑放在不同任务上比较。@fig-agent-topology-results 的横轴是拓扑，纵轴是对应基准的得分。每项任务以本任务的 Single Agent 为基线。Finance Agent 中多种协作配置超过基线，强顺序的 PlanCraft 则出现回落。论文的数量实验还发现，增加 Agent 后的饱和或回落点会随模型和拓扑改变。挑选拓扑之前，先量一下任务能否拆成独立工作和错误能否在汇总前拦住。

![Kim 等初版图 2。四项基准中不同协作拓扑相对 Single Agent 的结果](images/figure-qa/agent-topology-results.png){#fig-agent-topology-results}

下表摘录论文初版表 5 的 180 组配置汇总，成功率和开销均以各自实验条件解释。轮次开销和错误放大以 Single Agent 为基线，Token 效率列沿用论文 Success/1K tokens 的汇总口径。不同基座、任务与拓扑合在一起会掩盖单项任务的差异，表中排序适合用于提出工程问题。

| 拓扑 | 成功率 | 平均轮次 | 轮次开销 | 错误放大 | 每千 Token 成功数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single Agent | 46.6% | 7.2 | 0% | 1.0× | 67.7 |
| Independent | 37.0% | 11.4 | 58% | 17.2× | 42.4 |
| Decentralized | 47.7% | 26.1 | 263% | 7.8× | 23.9 |
| Centralized | 46.3% | 27.7 | 285% | 4.4× | 21.5 |
| Hybrid | 45.2% | 44.3 | 515% | 5.1× | 13.6 |

Decentralized 的汇总成功率比 Single Agent 高 1.1 个百分点，单位 token 效率约为后者的 35%。Independent 的错误放大高于 Centralized，说明在这组任务中，中心验证或协调可以改善部分错误的传播。部署时，质量、成本和时延要按任务类型分别统计。若一组任务成功了 $m_s>0$ 个，用于全部任务的总成本除以 $m_s$，得到每个成功任务的成本，失败与重试也计入分子。

### 最优规模与扩展边界

先隔离时延机制。把单 Agent 完成同一工作所需的时间归一化为 1。设其中比例 $f$ 可理想并行，分给 $M$ 个有效参与者，剩下 $1-f$ 必须串行。在教学模型中，把协调简化为每条潜在关系增加 $\lambda$ 单位的串行等效时延。$M$ 含中心节点，并行项假定这 $M$ 个节点都能承担工作；若中心只做协调，应单独核算承担任务的 Worker 数量。于是

$$
T(M)=\underbrace{(1-f)}_{\text{串行工作}}
     +\underbrace{\frac{f}{M}}_{\text{并行工作}}
     +\underbrace{\lambda E(M)}_{\text{协调时延}},
\qquad
S(M)=\frac{1}{T(M)}.
$$

其中 $S(M)$ 是相对单 Agent 的加速比。星型有 $E(M)=M-1$ 条潜在关系。把 $M$ 暂视为连续量，$\lambda>0$ 时令 $-f/M^2+\lambda=0$，得到驻点 $M_*=\sqrt{f/\lambda}$。需要在允许区间内比较整数，并处理驻点在区间外的情况。全互联有 $E(M)=M(M-1)/2$ 条关系，增加一名 Agent 会增加更多协调负担。边数在这里只表示潜在通信关系，实际消息量和等待时间取决于协议与调度。

在交互算例默认的 $f=0.90$、$\lambda=0.02$、最多 32 个 Agent 的条件下，星型在 7 个时约为 2.87 倍加速，8 个时约为 2.84 倍。全互联在 4 个时约为 2.25 倍。先在 $\lambda=0$ 下观察纯并行分摊，再增加 $\lambda$，找出峰值何时向左移。这里比较的是假定工作量和质量相同的时延；论文中的成功率和真实部署的费用、队列等待仍要独立验证。

```{=html}
<iframe src="images/scaling-lab.html?mode=multi" title="多 Agent 协调算例" data-scaling-lab style="width:100%;height:505px;border:0" loading="lazy"></iframe>
```

## 总结与思考

训练时能改变模型的长期能力。Pre-Training 建立参数、数据和计算量之间的经验关系，Post-Training 用反馈把能力推向目标任务。权重确定后，Inference-Time Scaling 把计算分给更长的推理、更多候选和更可靠的验证。Agentic Scaling 把环境观测纳入求解过程，Multi-Agent Scaling 再考察任务能否分工、并行结果怎样协调。


## 参考与引用

以下研究覆盖预训练、后训练、推理预算和 Agent 任务的扩展规律。

1. []{#ref-1}**数据集** Epoch AI，[**Data on AI Models**](https://epoch.ai/data/ai-models)，2026
2. []{#ref-2}**原始论文** Kaplan 等，[**Scaling Laws for Neural Language Models**](https://arxiv.org/abs/2001.08361)，2020
3. []{#ref-3}**原始论文** Li 等，[**Predictable Scale: Part I, Step Law — Optimal Hyperparameter Scaling Law in Large Language Model Pretraining**](https://arxiv.org/html/2503.04715v7)，2025
4. []{#ref-4}**原始论文** Hoffmann 等，[**Training Compute-Optimal Large Language Models**](https://arxiv.org/html/2203.15556)，2022
5. []{#ref-5}**原始论文** Clark 等，[**Unified Scaling Laws for Routed Language Models**](https://proceedings.mlr.press/v162/clark22a.html)，2022
6. []{#ref-6}**原始论文** Aghajanyan 等，[**Scaling Laws for Generative Mixed-Modal Language Models**](https://proceedings.mlr.press/v202/aghajanyan23a.html)，2023
7. []{#ref-7}**原始论文** Peebles 与 Xie，[**Scalable Diffusion Models with Transformers**](https://arxiv.org/abs/2212.09748)，2023
8. []{#ref-8}**原始论文** Shukor 等，[**Scaling Laws for Optimal Data Mixtures**](https://arxiv.org/html/2507.09404v2)，2025
9. []{#ref-9}**预印本** Khandelwal、Tarun 等，[**Scaling Laws for Multimodal Data Mixtures**](https://arxiv.org/html/2610.14423v3)，2026
10. []{#ref-10}**原始论文** Wei 等，[**Emergent Abilities of Large Language Models**](https://arxiv.org/abs/2206.07682)，2022
11. []{#ref-11}**原始论文** Schaeffer 等，[**Are Emergent Abilities of Large Language Models a Mirage?**](https://arxiv.org/abs/2304.15004)，2023
12. []{#ref-12}**原始论文** Sardana 等，[**Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws**](https://proceedings.mlr.press/v235/sardana24a.html)，2024
13. []{#ref-13}**官方技术资料** OpenAI，[**Learning to reason with LLMs**](https://openai.com/index/learning-to-reason-with-llms/)，2024
14. []{#ref-14}**原始论文** Tan 等，[**Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study in Mathematical Reasoning**](https://aclanthology.org/2026.acl-long.1444/)，2026
15. []{#ref-15}**原始论文** DeepSeek-AI，[**DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning**](https://arxiv.org/html/2501.12948)，2025
16. []{#ref-16}**原始论文** Khatri、Madaan 等，[**The Art of Scaling Reinforcement Learning Compute for LLMs**](https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ea88aca02640cca54c1231db8cacdd-Abstract-Conference.html)，2026
17. []{#ref-17}**原始论文** Cheng 等，[**IsoCompute Playbook: Optimally Scaling Sampling Compute for LLM RL**](https://proceedings.mlr.press/v306/cheng26n.html)，2026
18. []{#ref-18}**原始论文** Wei 等，[**Chain-of-Thought Prompting Elicits Reasoning in Large Language Models**](https://arxiv.org/abs/2201.11903)，2022
19. []{#ref-19}**原始论文** Snell 等，[**Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters**](https://arxiv.org/html/2408.03314)，2025
20. []{#ref-20}**原始论文** DeepSeek-AI，[**Inference-Time Scaling for Generalist Reward Modeling**](https://arxiv.org/abs/2504.02495)，2025
21. []{#ref-21}**原始论文** Novikov 等，[**Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps**](https://arxiv.org/abs/2501.09732)，2025
22. []{#ref-22}**原始论文** Ramesh 与 Mardani，[**Test-Time Scaling of Diffusion Models via Noise Trajectory Search**](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7e62167d35d1e830fd6afe5c899ed124-Abstract-Conference.html)，2025
23. []{#ref-23}**原始论文** METR，[**Measuring AI Ability to Complete Long Software Tasks**](https://arxiv.org/html/2503.14499)，2025
24. []{#ref-24}**官方研究报告** METR，[**AI R&D-relevant model capabilities are improving rapidly and are getting harder to measure**](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)，2026
25. []{#ref-25}**原始论文** Google Cloud AI Research，[**Deep Researcher with Test-Time Diffusion**](https://arxiv.org/html/2507.16075)，2025
26. []{#ref-26}**官方技术资料** Anthropic，[**How we built our multi-agent research system**](https://www.anthropic.com/engineering/multi-agent-research-system)，2025
27. []{#ref-27}**原始论文** Google Research，[**TUMIX: Multi-Agent Test-time Scaling with Tool-Use Mixture**](https://arxiv.org/html/2510.01279)，2025
28. []{#ref-28}**原始论文** Kim 等，[**Towards a Science of Scaling Agent Systems**](https://arxiv.org/html/2512.08296v1)，2025
