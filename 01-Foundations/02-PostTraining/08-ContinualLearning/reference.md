<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.8 持续学习与知识保持

## 章节覆盖与证据定位

**大纲范围**　覆盖持续预训练、持续后训练、自我改进、经验学习、测试时训练及系统闭环。

**贯穿模型写作切入点**　让 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 沿同一组版本任务持续演进，对照共享参数冲突、专家更新和路由漂移，逐版评估新增能力和旧能力保持。

![持续学习的能力边界扩展。各技术路线相互补充，并非严格的历史替代关系](images/scope.png)

![持续学习与能力演进的四个核心问题](images/questions.png)

按 [main.md](main.md) 的五节顺序查阅。前两张概念图用于检查信号来源、参数更新、保持机制和经验复用的覆盖范围。设备协议、LLMSys 模型和 V0 至 V5 分数均为教学设定。

## 2.8.1 连续更新与灾难性遗忘

正文落点为设备工单与「稳定性与可塑性为何冲突」。先隔离单位、格式和查询顺序，再对照新旧梯度。

![持续学习中的稳定性与可塑性困境。曲线为概念示意，并非实验数据](images/balance.png)

对从 $t-1$ 到 $t$ 的更新，可以把训练目标拆成三项。

::: {style="overflow-x: auto; max-width: 100%"}
$$
\mathcal L_t(\theta)=\mathcal L_{\rm new}(\theta)
+\lambda\mathcal L_{\rm retain}(\theta)
+\beta\mathcal R(\theta,\theta_{t-1}).
$$
:::

第一项奖励新环境中的正确调用，第二项在历史请求上检查旧行为，第三项限制某些参数或输出分布发生过大变化。Kirkpatrick 等人 [文献 1](main.md#ref-1) 的弹性权重固化（EWC）用旧任务的 Fisher 信息对参数偏移加权，近似写成 $\mathcal R=\tfrac12\sum_i I_i(\theta_i-\theta_{t-1,i})^2$。同样大小的移动，在旧任务敏感方向上受到更强惩罚。对角近似丢失了参数间的相关性，还要保存重要性估计及参考参数。

更直接的诊断来自一次梯度更新。令新旧损失的梯度分别为 $g_n,g_o$，沿 $-g_n$ 走一步，旧损失的一阶变化为

::: {style="overflow-x: auto; max-width: 100%"}
$$
\mathcal L_o(\theta-\eta g_n)-\mathcal L_o(\theta)
=-\eta g_o^\top g_n+O(\eta^2).
$$
:::

内积为负时，更新在局部会伤害旧任务。若恰在旧任务极小点，$g_o$ 接近零，二阶曲率仍可使旧损失上升。使用 Adam 时，应该把实际参数步长代入 $g_o^\top\Delta\theta$，只看原始梯度夹角会漏掉动量与预条件的影响。

复现实验固定新旧微批次，分别保存更新前梯度和更新后参数。比较 $g_o^\top\Delta\theta$ 与实测旧损失差。对普通梯度下降，另用半步长重复，检查二阶余项是否约为原来的四分之一。Adam 要克隆矩和计步器。最终按第四节在独立任务集上复测。

- **原始论文** [Kirkpatrick 等，Overcoming catastrophic forgetting in neural networks（PNAS 2017，arXiv:1612.00796）](<https://arxiv.org/pdf/1612.00796#page=2>) — 查看 EWC 对旧任务参数重要性的加权和实验协议，用作稳定性–可塑性的经典对照。

- **综述** [Zheng 等，Towards Lifelong Learning of Large Language Models: A Survey](<https://doi.org/10.1145/3716629>) — 对照终身学习任务定义与能力保持的评估条件。

- **综述** [Shi 等，Continual Learning of Large Language Models: A Comprehensive Survey](<https://doi.org/10.1145/3735633>) — 比较回放、参数保护与结构扩展所需的训练资源。

- **综述** [Chen 等，Beyond Static Models: An Evolving Framework for Continual Learning in Large Language Models across Training Stages（arXiv:2603.12658）](<https://arxiv.org/abs/2603.12658>) — 区分预训练、微调与部署后持续学习的更新对象。

## 2.8.2 持续预训练与领域适应

正文落点为「恢复检查点与重新升温」「回放比例改变了什么」「固定新域量和固定总量的两笔账」。

| 技术                          | 写作重点                |
| --------------------------- | ------------------- |
| Continual Pretraining       | 从已有 Checkpoint 继续训练 |
| Domain-Adaptive Pretraining | 医疗、代码、金融、工业等领域适应    |
| Temporal Adaptation         | 随时间更新的事实与知识         |
| Learning Rate Re-warming    | 学习率重启及再次衰减          |
| Experience Replay           | 新旧训练数据混合            |
| Generative Replay           | 用模型生成历史知识样本         |
| Gradient Alignment          | 减少新旧任务之间的梯度冲突       |

- **原始论文** [Gururangan 等，Don't Stop Pretraining: Adapt Language Models to Domains and Tasks（ACL 2020，arXiv:2004.10964）](<https://aclanthology.org/2020.acl-main.740.pdf#page=3>) — §3 Domain-Adaptive Pretraining 与 §4 Task-Adaptive Pretraining。读 DAPT 与 TAPT 的语料差别和对应结果，分开记录领域适应收益与跨任务遗忘的评测需求。

- **原始论文** [Ibrahim 等，Simple and Scalable Strategies to Continually Pre-train Large Language Models（TMLR 2024，arXiv:2403.08763v4）](<https://arxiv.org/abs/2403.08763v4>) — 对照学习率重启与旧语料回放。

对照 [Ibrahim 图 4](https://arxiv.org/html/2403.08763v4#S6.F4) 的两个常数基线和三种峰值，记录升温结束、中段和终点的两域损失。正文使用 HTML 矢量分图，以下保留整图便于核对顺序。

![学习率重启与衰减，原图 4](images/warmup.png)

设续训总步数为 $S$，用 $w$ 步把学习率从 $\eta_0$ 升到 $\eta_p$，随后衰减到 $\eta_f$。一个连续的调度为

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
\eta(s)&=\eta_0+(\eta_p-\eta_0)s/w, &&s\le w,\\
\eta(s)&=\eta_f+(\eta_p-\eta_f)c(s), &&s>w,\\
c(s)&=\tfrac12[1+\cos(\pi u)],\\
u&=(s-w)/(S-w).
\end{aligned}
$$
:::

对照 [图 5](https://arxiv.org/html/2403.08763v4#S6.F5) 左列的 Pile 和右列的新域。同一行固定续训总量。405M 六行查[表 2](https://arxiv.org/html/2403.08763v4#S6.T2)，包括下半部德语数据。10B 三行查[表 4](https://arxiv.org/html/2403.08763v4#S6.T4)。

![固定第二阶段总量的回放实验，原图 5](images/replay.png)

| 模型与新域 | 回放比例 | Pile 损失 ↓ | 新域损失 ↓ |
|---|---:|---:|---:|
| 405M，SlimPajama | 0% | 2.44 | 2.50 |
| 405M，SlimPajama | 0.5% | 2.27 | 2.50 |
| 405M，SlimPajama | 5% | 2.23 | 2.51 |
| 405M，SlimPajama | 50% | 2.16 | 2.54 |
| 405M，德语 | 0% | 3.56 | 1.11 |
| 405M，德语 | 5% | 2.57 | 1.12 |
| 10B，SlimPajama | 0% | 1.98 | 2.00 |
| 10B，SlimPajama | 5% | 1.79 | 2.00 |
| 10B，联合训练 | 全程混合 | 1.72 | 2.02 |

- **原始论文** [Abbes 等，Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language Models（PMLR 330，2026）](<https://proceedings.mlr.press/v330/abbes26a.html>) — 比较回放比例与新旧梯度方向。

设新域量为 $N$，回放量为 $R$，总量为 $T$。从 $R/T=\rho$ 得到两种预算约束。

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
N\ \text{固定}:\quad&T=N/(1-\rho),\quad R=N\rho/(1-\rho),\\
T\ \text{固定}:\quad&N=(1-\rho)T,\quad R=\rho T.
\end{aligned}
$$
:::

两款 LLMSys 模型是全书的假想参考架构。全参数训练的主矩阵乘法每个权重前向约计两次浮点运算，输入梯度和权重梯度再各计两次。按每 Token 激活参数量 $P_a$ 近似，$C\simeq6P_aT$。两项都用十亿为单位时，换到 ZFLOPs 要乘 $6\times10^{-3}$。名义 50B 和 40B 方便心算，冻结规格分别为 50.41660928B 和 39.340422144B。该估算包含按规格计入的 Embedding，未逐项计入长序列注意力、路由和重计算，通信等待还会影响实际用时。

[预算实验](images/lab.html#budget)默认按名义值、40% 回放计算。切换至[冻结规格](../../../model-spec.md)，20% 回放下固定新域 100B 时，125B 总量对应 37.81245696 和 29.505316608 ZFLOPs。固定总量 100B 时，新域只有 80B，骨干约 30.25 和 23.60 ZFLOPs。另测重计算、通信等待和 GPU 小时。

## 2.8.3 持续后训练与能力保持

正文落点为四类保持、持续 RL、MoE 路由和跨模态诊断。

![持续后训练的四类能力保持机制](images/retention.png)

| 模型类型                   | 持续学习重点               |
| ---------------------- | -------------------- |
| Dense LLM              | 共享参数冲突、全参更新、LoRA 隔离  |
| MoE LLM                | 专家遗忘、专家扩展、路由漂移、共享层遗忘 |
| Multimodal LLM         | 跨模态能力退化、视觉语言对齐保持     |
| Diffusion / Flow Model | 概念遗忘、风格干扰、条件生成能力保持   |

**数据级保持。** 持续 SFT 可以把同一故障在两代固件上的正确调用配成一组，让版本字段成为区分动作的关键特征。持续偏好优化还要保留比较条件。在版本已知时，直接调用往往优于反复询问。在版本缺失时，先查询比猜测参数更好。把这两类偏好混成无条件的“越短越好”，会训练出省略必要检查的策略。

**行为级保持。** 冻结上一版策略 $\pi_r$，在经过审核的旧前缀 $h$ 上做自蒸馏。用教师到学生方向的 KL 散度，可得

::: {style="overflow-x: auto; max-width: 100%"}
$$
\mathcal L_{\rm retain}
=\mathbb E_{h\sim\mathcal M_t}\sum_a
\pi_r(a\mid h)\log\frac{\pi_r(a\mid h)}{\pi_\theta(a\mid h)}.
$$
:::

教师熵对学生是常数，因此优化时只需计算软标签交叉熵。它能保护多个合理动作的概率质量。持续 RL 中也常在当前策略访问的状态上惩罚 $D_{\rm KL}(\pi_\theta\Vert\pi_r)$。两者的方向和状态分布都可能不同。若新环境根本不会访问旧设备，单靠当前轨迹上的 KL 很难约束旧设备行为。保留教师副本需要显存或离线缓存，缓存又与分词器、前缀和教师版本绑定。

**参数级保持。** 对 Dense 模型，可以冻结共享骨干，为新工具单独训练 LoRA。若允许更新共享层，可在冲突时把新梯度投影到旧梯度的正交平面。求解 $\min_v\frac12\|v-g_n\|^2$ 且 $g_o^\top v\ge0$，在约束激活时令 $v=g_n+\alpha g_o$，代入等号得到

::: {style="overflow-x: auto; max-width: 100%"}
$$
v=g_n-\frac{\min(0,g_o^\top g_n)}{\|g_o\|^2}g_o,\qquad \|g_o\|>0.
$$
:::

例如 $g_n=(-2,1)$、$g_o=(1,0)$ 时，更新方向取 $-v=(0,-1)$。旧损失的一阶变化为零，代价是舍弃了新任务的大部分下降方向。旧梯度为零时跳过投影。实际系统还要为历史微批次增加反向计算，在分片训练中汇总内积与平方范数。一个平均旧梯度也无法同时代表每个旧任务。

- **原始论文** [Wang 与 Li，LEMoE: Advanced Mixture of Experts Adaptor for Lifelong Model Editing of Large Language Models（EMNLP 2024）](<https://aclanthology.org/2024.emnlp-main.149/>) — 检查模型编辑后的专家路由和旧知识保留。

**结构级保持。** 固件版本决定 Adapter 或专家分支。冻结旧分支后仍要测试选择器，单独报告已知版本和缺失版本时的成功率。

### 旧轨迹的离策略估计

设旧行为策略为 $\mu$，当前策略为 $\pi_\theta$，两者共享初始状态分布和环境转移。将轨迹概率按时间展开，环境项相消。只要行为策略覆盖目标策略的支持集，就有

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
\mathbb E_{\pi_\theta}[R(\tau)]
&=\mathbb E_{\mu}[W(\tau)R(\tau)],\\
\log W(\tau)&=\sum_{i=1}^{H}
\log\frac{\pi_\theta(a_i\mid h_i)}{\mu(a_i\mid h_i)}.
\end{aligned}
$$
:::

这里 $H$ 只统计策略采样的动作，工具输出进入后续前缀，不按模型动作计权。若每个比值都为 1.02，200 步后权重约为 52.48。另一条每步为 0.98 的轨迹，权重只剩 0.0176。长轨迹会把很小的版本差异放大。逐步裁剪可以限制单步影响，同时会引入偏差，不能再把裁剪后的结果当作上式的无偏估计。

下面的诊断计算一批轨迹的有效样本量（ESS）。传入的对数概率必须对应实际采样设置，包含温度和截断分布。先减去批内最大值避免指数溢出，公共缩放在分子分母里抵消。

```python
from math import exp, fsum, isfinite

def trajectory_ess(log_ratios):
    # 每行只保留一条轨迹中由策略采样的动作
    logs = [fsum(row) for row in log_ratios]
    if not logs or not all(map(isfinite, logs)):
        raise ValueError("检查采样支持集和行为策略日志")
    shift = max(logs)
    weights = [exp(x - shift) for x in logs]
    return fsum(weights)**2 / fsum(w*w for w in weights)
```

等权时 ESS 等于轨迹数，上述两条轨迹合起来只有约 1.001 条有效样本。如果旧采样器从未允许某个新动作，日志没有任何办法补出这段经验。更重要的是，升级固件会改变环境转移，换验证器会改变 $R$。前者需要重跑环境，后者在日志足够完整时可以重打分。行为策略、KL 参考策略和当前训练策略要分别记录，即使它们在第一轮恰好来自同一份权重。

### 路由与跨模态实验

用旧请求固定输入，比较两个版本的 Top-k 集合。可把更换比例定义为 $d_l=1-\frac1{Mk}\sum_i|S_l^{\rm old}(h_i)\cap S_l^{\rm new}(h_i)|$。若每个 Token 都替换四个专家，$k=16$ 时 $d_l=25\%$。即使专家总负载完全均衡，两个 Token 互换访问的专家也会改变输出。反过来，新域流量造成的热点并不自动意味着旧输入发生了漂移。

[负载面板](images/lab.html#route)只展示聚合分派。另存逐 Token 的 Top-16 索引、门控系数及旧工单得分。用新模型作基线，分别替换旧索引或旧专家权重，再加二者同时替换的对照，检查交互效应。

- **原始论文** [Chen 等，CoIN: A Benchmark of Continual Instruction Tuning for Multimodel Large Language Models（NeurIPS 2024）](<https://proceedings.neurips.cc/paper_files/paper/2024/hash/6a45500d9eda640deed90d8a62742be5-Abstract-Datasets_and_Benchmarks_Track.html>) — 核对多模态任务顺序与遗忘指标。

[CoIN 图 3，第 8 页](https://proceedings.neurips.cc/paper_files/paper/2024/file/6a45500d9eda640deed90d8a62742be5-Paper-Datasets_and_Benchmarks_Track.pdf#page=8)并排核对 TextVQA 的内容错误和 ScienceQA 的选项格式错误。设备控制变量依次为裁片、全图和给定读数。

![CoIN 图 3](images/coin.png)

- **原始论文** [Li 等，Multimodal Continual Instruction Tuning with Dynamic Gradient Guidance（CVPR 2026，arXiv:2511.15164）](<https://arxiv.org/abs/2511.15164>) — 追踪动态梯度引导的更新方向。

- **原始论文** [Smith 等，Continual Diffusion: Continual Customization of Text-to-Image Diffusion with C-LoRA（arXiv:2304.06027）](<https://arxiv.org/abs/2304.06027>) — 检查连续生成任务的旧分布保持。

[C-LoRA 图 1](https://arxiv.org/html/2304.06027v2#S0.F1)与 §3.1–3.2 配读。固定旧提示和随机种子，分别去掉自正则项或低秩限制。另在 Flow 上固定时间采样和中间状态测速度场偏移，单列实验结果。

![C-LoRA 图 1](images/clora.png)

## 2.8.4 跨版本评估与发布

正文落点为 V5 双列对照、历史峰值和退回后的复现。

[V0 至 V5 在六类能力上的教学评估矩阵](images/lab.html#matrix)

令 $A_{t,j}$ 表示第 $t$ 轮完成后在任务 $j$ 上的得分。下方矩阵按列放版本、按行放任务，因此 $A_{3,1}$ 要读 V3 列的领域知识行。对角线是首次专门学习该任务后的成绩，对角线左边保留提前测试的结果，右边记录后来训练对这项能力的影响。线上尚未出现的任务可以事后用存档模型补测，不能让未来样本参与早期版本选择。

若各项都使用可比较的百分制，定义已学任务的平均分与非负平均遗忘量

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
\mathrm{ACC}_t&=\frac{1}{t+1}\sum_{j=0}^{t}A_{t,j},\\
f_{t,j}&=\max\left(0,\max_{j\le k<t}A_{k,j}-A_{t,j}\right),\\
F_t&=\frac1t\sum_{j=0}^{t-1}f_{t,j},\qquad t>0.
\end{aligned}
$$
:::

遗忘以各任务学过之后的历史最佳分为基准。正向改善被截到零，不能抵消另一项的退化。V0 没有旧任务，遗忘量未定义。另记本轮新增收益 $G_t=A_{t,t}-A_{t-1,t}$，它只比较同一任务更新前后的分数。

默认与故障 V5 的新增收益都为 28。旧设备 78 → 68 使平均遗忘从 0 变为 2，最大遗忘从 0 变为 10。故障组超过 3 分上限。

- **预印本** [Zhao 等，Continual Learning Exam: Benchmarking Long-Horizon RSI and Experiential Learning in LLM Agents（arXiv:2610.33956）](<https://arxiv.org/abs/2610.33956>) — 对照长时任务中的经验积累与跨任务迁移。

![持续学习与后训练的系统闭环。实线为执行与发布路径，虚线为验收失败后的修正路径](images/cycle.png)

### 发布约束与单位收益成本

以旧任务最大遗忘 $F_{\rm old}=\max_{j<t} f_{t,j}$ 作为保守的发布约束，同时保留平均遗忘用于观察整体趋势。令 $\epsilon$ 为可容忍退化，$\tau$ 为安全评估下限，$B$ 为更新预算。在当前版本 $t$ 上选下一版时，对候选使用 $t+1$ 的评估结果，决策可写成

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
\max_{\theta_{t+1}}\quad &\Delta Q_{\rm new}\\
\text{s.t.}\quad &F_{\rm old}\le\epsilon,\quad
Q_{\rm safety}\ge\tau,\quad C_{\rm update}\le B.
\end{aligned}
$$
:::

若所有候选都不满足约束，就保留当前版本。对不可接受的错误动作，还应单列阻断用例。例如旧设备把毫秒当秒，即使整套评估只下降 0.1 分，也可以因该用例失败而停止发布。安全阈值和成本上限都需要按应用预先确定。

成本需要统一单位。若用货币计价，令资源池 $i$ 的设备小时为 $H_i$、单价为 $c_i$，存储量按 GB·月累计为 $S$，单价为 $c_s$，则 $C_{\rm update}=\sum_i H_ic_i+Sc_s+C_{\rm env}$。训练、生成、教师和验证共享设备时应分摊同一段占用时间。独立记录下列计数，才有办法解释账单变化。

| 记录项 | 应保留的分解 | 能回答的问题 |
|---|---|---|
| 训练 FLOPs 与回放率 | 新旧有效 Token、激活参数、重计算 | 续训增长来自新数据还是回放 |
| Rollout Token | 出题、求解、失败重试、验证、最终入选 | 一条有效经验消耗多少生成计算 |
| 更新参数量 | 共享层、路由器、各专家、Adapter | 哪些参数需要梯度与优化器状态 |
| 存储 | 检查点、优化器、历史轨迹、教师缓存、索引 | 可回滚多少版，哪些状态能够复用 |
| 更新时延 | 发现、排队、清洗、训练、评估、灰度的时间戳 | 从缺陷出现到修复上线经过多久 |

以 BF16 骨干权重为例，Dense 和 MoE 单份约占 100.83 GB 与 1,002.77 GB，按十进制计。两者另有约 80B 的 N-gram 表，若整表按 BF16 独立保存，每份还要约 160 GB。MoE 每个 Token 只访问部分专家，完整回滚却需要所有专家及路由状态。冻结骨干并复用同一份基座可以只保存 Adapter 增量，但必须绑定基座哈希、加载顺序和路由配置。

在固定任务、评分尺度、解码预算且 $\Delta Q_{\rm new}>0$ 时，才能比较 $C_{\rm update}/\Delta Q_{\rm new}$。假设两个合格候选在同一工具集上分别多得 4 分和 6 分，花费 800 和 1,500 个计费单位，单位收益成本依次为 200 和 250。若目标是至少提升 5 分，前者再便宜也不合格。若两次训练分别优化 OCR 和长程推理，就应分别报告成本与收益，不能直接给两种分数标同一个价格。

## 2.8.5 部署后的经验积累

正文落点为三次干预和三组进阶阅读。按请求保存会话、检索结果及 Adapter 哈希，逐项撤回后对未见设备复测。

![部署阶段的三种学习机制，区别在于知识的存储位置及更新的持久性](images/experience.png)

| 方法 | 哪些状态发生变化 | 下一任务还能否利用 |
|---|---|---|
| Test-Time Scaling | 候选数、搜索树或推理长度 | 通常随请求结束 |
| 上下文学习与反思 | 当前前缀 | 取决于是否传递上下文 |
| RAG | 检索结果，可能还更新索引 | 取决于知识库是否保存更新 |
| Agent Memory | 经验库或技能库，权重可不变 | 在权限与检索范围内可复用 |
| Test-Time Training（TTT） | 测试时的可训练状态 | 重置后消失 |
| Continual TTT | 跨请求保留的参数或 Adapter | 可沿任务流积累 |
| 持续后训练 | 经评估发布的版本权重 | 新版本上线后复用 |

- **预印本** [Tu 等，Chain-of-Experience for Continual LLM Improvement（arXiv:2608.18027）](<https://arxiv.org/abs/2608.18027>) — 核对经验筛选及后续任务复用方式。

- **预印本** [Lu 与 Gong，ASCENT: Online Test-Time Training of Long-Horizon Agents via Self-Distillation of Verified Experience（arXiv:2610.05303）](<https://arxiv.org/abs/2610.05303>) — 追踪验证经验到在线自蒸馏的过程。

- **原始论文** [Sun 等，Learning to (Learn at Test Time): RNNs with Expressive Hidden States（arXiv:2407.04620）](<https://arxiv.org/abs/2407.04620>) — §2 的 TTT 层及线性、MLP 隐状态实现，核对内循环自监督损失、状态更新与外循环训练的分工。

- **原始论文** [Zuo 等，TTRL: Test-Time Reinforcement Learning（arXiv:2504.16084）](<https://arxiv.org/abs/2504.16084>) — 检查测试时伪奖励的构造和偏差。

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
\ell_i(W)&=\tfrac12\|Wk_i-v_i\|_2^2,\\
W_i&=W_{i-1}-\eta_i(W_{i-1}k_i-v_i)k_i^\top,\\
z_i&=W_iq_i.
\end{aligned}
$$
:::

把第二行代入第三行，输出修正量正比于 $k_i^\top q_i$。与写入键正交的查询，在这一步看不到修正。TTT-Linear 和 TTT-MLP 使用不同的内部学习器，外循环负责学习如何构造和使用这些状态。若每条序列开始时都重新初始化 $W$，即使每步都算了梯度，上一位用户的经验也不会自动变成下一位用户的权重。

::: {style="overflow-x: auto; max-width: 100%"}
$$
\hat a=\arg\max_a\sum_{i=1}^{K}\mathbf1[a_i=a],
\qquad r_i=\mathbf1[a_i=\hat a].
$$
:::

例如 8 条解答有 5 条给出 5000、3 条给出 5。若提取器把单位丢掉，票数最多的答案可能对应错误动作。全票一致时，组内相对优势又可能全部为零。并列、解析失败和单位归一化都要提前定义，并用独立标签抽样估计投票偏差。

TTRL 表 1 为各任务单独适应结果，检查多数标签与外部验证的一致性，不能拼成顺序训练矩阵。

- **原始论文** [Zelikman 等，STaR: Bootstrapping Reasoning With Reasoning（NeurIPS 2022，arXiv:2203.14465）](<https://arxiv.org/abs/2203.14465>) — 区分自生成推理、答案验证与再训练。

- **原始论文** [Zhao 等，Absolute Zero: Reinforced Self-play Reasoning with Zero Data（NeurIPS 2025）](<https://papers.nips.cc/paper_files/paper/2025/hash/9837dc00ff67d176373268ed48042d49-Abstract-Conference.html>) — 检查自拟任务的验证条件。

- **原始论文** [Yang 等，CoEvolve: Training LLM Agents via Agent-Data Mutual Evolution（ACL 2026）](<https://aclanthology.org/2026.acl-long.1055/>) — 追踪任务数据与智能体能力的共同变化。

![自我改进的学习闭环。可靠的验证信号是避免错误自我强化的重要条件](images/self.png)

设候选正确率为 $p$，正确样本被接收的概率为 $s$，错误样本被误收的概率为 $f$。依据全概率公式与贝叶斯公式，

::: {style="overflow-x: auto; max-width: 100%"}
$$
\begin{aligned}
a=P(\text{入选})&=ps+(1-p)f,\\
P(\text{正确}\mid\text{入选})&=\frac{ps}{ps+(1-p)f}.
\end{aligned}
$$
:::

若希望入选精度至少为 $u$，解出 $f\le ps(1-u)/[u(1-p)]$。在新难题上 $p=20\%$，$s=90\%$，取 $u=95\%$，误收率必须压到约 1.18% 以下。验证器在简单题上得到的总体精度无法替代这个条件。

[验证器面板](images/lab.html#filter)默认误收率为 5%，入选精度为 180/220。按难度分层抽检，分别估计误收率与漏收率。对比同预算下固定题库、自生成题库和基于失败反馈的课程，测独立真实请求成功率。

## 复算入口

在本节目录运行 `node images/check.mjs`。脚本调用 [model.mjs](images/model.mjs)，核验两种预算、专家负载、验证器精度和遗忘矩阵。
