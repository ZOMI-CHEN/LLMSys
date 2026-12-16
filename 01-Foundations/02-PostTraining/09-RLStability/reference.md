<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.9 RL 稳定性与探索

## 目录大纲

**大纲范围**　RL 反馈闭环与训练失稳；策略熵坍塌与探索退化；奖励失效、奖励稀疏与有效学习信号；生成长度偏差与长轨迹信用分配；训练推理一致性、策略滞后与 MoE 路由稳定性。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 为例，分析固定 Rollout 预算下的有效学习信号、长序列概率偏差及 MoE 路由元数据成本，并将共性稳定性问题延伸至多模态大模型与 Diffusion / Flow Matching 模型。

### RL 训练失稳机理

沿 Policy、Rollout、Reward、Advantage 和 Policy Update 的反馈链定位失稳来源。

- RL 动态数据分布与反馈闭环
- 优化稳定性、策略稳定性与学习信号有效性
- 梯度异常、奖励坍塌及模型能力退化

### 策略熵坍塌与探索

联立熵、有效多样性、奖励和 KL 监控探索是否退化。

- Policy Entropy、Entropy Collapse、Mode Collapse
- 探索与利用、生成多样性及 Pass\@K
- Entropy Regularization 与探索控制
- Diffusion / Flow Matching 的随机探索

### 奖励失效与有效学习信号

对照奖励稀疏、错误奖励和奖励投机对学习信号的影响。

- Reward Hacking、Reward Overoptimization
- Reward Sparsity 与 Advantage Degeneration
- Dynamic Sampling、Difficulty-aware Sampling 与 Curriculum Learning
- 多模态奖励冲突与独立能力验证
- 有效采样比例与 Rollout 计算成本

### 回答长度偏差与截断

从损失归一化追到错误回答长度、终止原因和组完成时间。

- Length Bias 与 Length Explosion
- Token-level 与 Sequence-level 优化偏差
- 区分 EOS、长度截断和环境失败
- Reasoning RL、Agentic RL 与多步生成轨迹

### 训练推理一致性与系统稳定性

比较采样滞后、概率不一致及 MoE 路由重放，保留监控和系统约束。

- Policy Staleness 与 Off-policy Mismatch
- Training–Inference Mismatch
- 数值精度、算子实现与概率一致性
- MoE Routing Mismatch 与 Routing Replay
- Importance Sampling Correction 与 Effective Sample Size
- RL 稳定性监控及系统设计约束

## 章节定位与写作思路

这一节不应该继续介绍新的 RL 算法，也不应该写成传统强化学习中的 Exploration vs. Exploitation 教材，而应该围绕一个核心问题展开：

**为什么大模型强化学习训练容易失稳，如何识别、解释和缓解这种失稳，以及这些问题对大模型训练系统提出了什么要求？**

探索（Exploration）是影响训练稳定性与能力增长的重要因素，但不是本节唯一的核心。策略分布退化、奖励失效、采样效率、训练与推理分布不一致、长轨迹信用分配等问题，同样值得关注。

从《大模型系统》面向 2028 年的定位来看，相比某一种具体的 RL 算法，这些问题可能具有更长的技术生命周期。算法会不断迭代，但大规模强化学习中的采样、反馈、分布变化与系统一致性问题不会轻易消失。

当前大纲的主要问题不是知识点错误，而是缺少组织这些知识点的技术主线。

Entropy Collapse 是训练现象，Reward Hacking 是优化目标失效，Dynamic Sampling 是解决手段，Curriculum Learning 是数据与训练策略。它们目前被放在同一个层次上，容易导致正文变成知识点罗列，并且与刚刚确定的 2.7、2.8 出现重复。

我建议采用统一的写作逻辑：

**训练现象 → 失稳机理 → 可观测指标 → 缓解方法 → 系统要求。**

例如，同一个 Importance Sampling 技术，在不同章节中的写法应该完全不同：

- 2.7：推导 Importance Sampling 的数学原理。
- 2.8：解释如何利用 Importance Sampling 改进策略优化算法。
- 2.9：解释为什么训练与推理的概率分布不一致会导致梯度偏差和训练失稳。

传统的监督学习和大模型强化学习有一个非常重要的区别：强化学习中的模型不仅是被优化的对象，同时还参与生成下一阶段的训练数据。

因此，一次策略更新不仅影响模型参数，也会影响下一轮采样的数据分布、奖励分布、序列长度及计算负载。

图 2.9-1：强化学习反馈闭环及其主要失稳来源

![强化学习反馈闭环及其主要失稳来源](images/feedback.png)

本节应该区分四种不同含义的稳定性：

| 稳定性     | 典型失效现象                         | 直接影响             |
| ------- | ------------------------------ | ---------------- |
| 优化稳定性   | 梯度爆炸、KL 突变、Reward Collapse     | 模型无法稳定收敛         |
| 策略稳定性   | Entropy Collapse、Mode Collapse | 探索与生成多样性下降       |
| 学习信号有效性 | Reward Hacking、Reward Sparsity | 模型优化了错误目标或缺乏有效梯度 |
| 执行一致性   | 训练推理不一致、权重过期、MoE 路由偏移          | 实际更新偏离理论算法       |

尤其是最后一种，我认为应该成为《大模型系统》区别于一般强化学习教材的重要内容。

2026 年的相关研究已经进一步关注 Training–Inference Mismatch。即使 Rollout 与 Training 使用相同版本的模型权重，不同计算内核、数值精度以及 MoE 路由决策也可能造成概率偏差，进而影响 RL 训练。Google 的 Zero-TIM 工作及 MoE 的 Rollout Routing Replay 研究，都体现了算法稳定性与系统实现之间的紧密联系。


## 各小节详细写作安排

### 章节定义

**推荐标题：强化学习训练稳定性（RL Training Stability）**

**训练监控与系统约束：** 正文跟踪关键指标与系统约束。

**写作原则：** 以问题为主线，以代表性论文作为证据，不再完整推导 PPO、GRPO、DAPO、GSPO 等算法。

建议正文控制为以下五个小节，不需要像 2.7 和 2.8 那样展开过多内容。

### RL 训练失稳机理

作为本节的开篇，首先解释为什么 RL 后训练比一般 SFT 更容易出现学习过程失稳。

重点内容：

- SFT 的相对固定数据分布与 RL 的动态采样分布。
- Policy、Rollout、Reward、Advantage、Policy Update 之间的反馈关系。
- 梯度异常、奖励突降、KL Divergence 突变和能力退化。
- 学习率、梯度裁剪、更新幅度、数据分布变化对训练稳定性的影响。
- 数值稳定、优化稳定与模型能力稳定之间的区别。

这里不再推导基础强化学习公式，而是从整个训练反馈闭环出发，解释误差如何被后续训练反复放大。

建议贯穿这样一个认知：

\\[ \theta_k \rightarrow \mathcal D_k \rightarrow R_k \rightarrow \hat A_k \rightarrow \theta\_{k+1} \\]

模型参数决定采样数据，采样数据决定奖励与优势估计，优势估计又决定模型下一次更新。

只要其中一个环节持续出现系统性偏差，就可能形成负面的反馈循环。

### 策略熵坍塌与探索

这一部分保留原有大纲中关于 Exploration 的内容，但重点放在大模型的生成分布与能力增长上，而非传统 RL 的 ε-Greedy 等探索方法。

核心知识点包括 Entropy Collapse、Mode Collapse、Entropy Regularization、探索与利用、Pass\@1 与 Pass\@K，以及采样温度对探索空间的影响。

自回归大模型的 Token-level Policy Entropy 可以写为：

\\[ H_t=-\sum\_{v\in\mathcal V} p\_\theta(v|s_t)\log p\_\theta(v|s_t) \\]

需要特别强调：**策略熵降低本身不是坏事。**

模型学会正确答案后，概率分布趋于集中，是正常的学习过程。但如果模型过早丧失探索能力，不能发现新的正确推理路径，训练便可能提前进入平台期。

[持续探索与过早坍塌](images/stability.html#explore) · [温度与解法覆盖](images/stability.html#branch)

图 2.9-2：策略熵与能力增长的可能关系。概念示意图，非论文实测数据。

代表性研究建议选择：

- The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models：解释策略熵下降与探索能力饱和的关系。
- DAPO：以 Clip-Higher 为例，解释如何缓解部分低概率探索 Token 的更新受限问题。

不再重复 DAPO 完整公式。熵下降和能力饱和之间的关系应作为具有实验支持的现象来讨论，而不是所有模型都遵循的普遍定律。


**系统切入点：** 如何在有限 Rollout 预算下，提高有效探索比例，而不是简单增加采样数量。

### 奖励失效与有效学习信号

这部分解决的是：为什么系统消耗了大量算力进行强化学习，却不一定产生有效的能力提升？

重点讨论四个问题。

| 问题                      | 本质           | 典型表现             |
| ----------------------- | ------------ | ---------------- |
| Reward Hacking          | 奖励目标与真实目标不一致 | Reward 上升，实际质量下降 |
| Reward Sparsity         | 有效反馈不足       | 大量轨迹无法获得有区分度的奖励  |
| Reward Overoptimization | 过度优化代理奖励     | 泛化能力或真实偏好表现退化    |
| Advantage Degeneration  | 组内学习信号退化     | 全对或全错的采样组缺乏相对优势  |

需要建立一个统一认知：**生成了训练数据，不代表产生了有效学习信号。**

以采用组内相对优势的 GRPO 为例，如果一个 Prompt 的所有 Rollout 得到相同奖励，其奖励驱动的相对优势将为零。即使仍然需要执行前向计算或其他正则项，这一组样本也没有提供有区分度的相对奖励信号。

#### 固定轨迹预算下的组内奖差

[采样实验](images/stability.html#groups) 以组内独立、固定单次成功率、二值奖励为前提。固定 16,384 条轨迹，每题一组，每条 4,096 个生成 Token。将单题出现奖差的概率乘以题数 16,384/G。成功率为 1% 时，G 从 8 增到 16，期望有奖差的组数从 158.22 降为 152.11。成功率为 50% 时，从 2,032 降为 1,023.97。反过来，若固定收满 1,024 个有奖差的组，成功率 50%、G 为 8 时平均要采样约 8,257 条。

这一现象可以用非常简单的数学表达式来解释：

\\[ P\_{\mathrm{valid}}=1-p^G-(1-p)^G \\]

其中 \\(p\\) 是单次采样的正确率，\\(G\\) 是采样组大小。

这就自然引出了 Dynamic Sampling、Difficulty-aware Sampling 和 Curriculum Learning。

这里不再讲解这些方法的完整算法，而是重点分析它们如何在奖励质量、数据分布与计算预算之间进行权衡。

**系统切入点：** Rollout Throughput 并不是越高越好，还需要考虑有效样本率、有效奖励密度以及获得有效学习信号所消耗的算力。

### 回答长度偏差与截断

这一小节不能遗漏。随着 Reasoning RL、Agentic RL 和多模态强化学习的发展，生成序列与交互轨迹越来越复杂，训练稳定性也不再只是单次回答的优化问题。

核心知识点：

- Length Bias 与 Length Explosion。
- Token-level 与 Sequence-level Loss 的归一化差异。
- 跨轮信用分配接到 2.10，本节不展开推导。
- EOS、最大生成长度与截断奖励。
- 长轨迹下 Importance Weight 的累积偏差。

这里必须区分三个概念：

| 现象               | 是否一定有问题            |
| ---------------- | ------------------ |
| 推理长度增加           | 不一定，可能产生有效的推理过程    |
| Length Bias      | 存在非预期的长度相关优化倾向     |
| Length Explosion | 长度失控，计算成本增加且质量收益不足 |

对于 Agentic RL，还需要考虑环境交互 Step 、工具调用失败、多步奖励的延迟反馈，以及轨迹截断对学习目标的影响。

**系统切入点：** 生成长度的变化会直接影响 Rollout 计算量、显存占用、批处理负载均衡与训练吞吐。算法上的长度失控，最终会演变成系统层面的长尾问题。

具体长轨迹并行训练、负载均衡与调度机制留给 12.7。

### 训练推理一致性与系统稳定性

这是我建议新增且重点撰写的内容，也是最能够凸显《大模型系统》特色的部分。

随着大模型参数规模不断增大，Rollout 与 Training 通常由不同的计算阶段甚至不同的计算集群完成。

即使数学上的 RL 算法没有问题，工程实现也可能改变实际参与学习的数据分布。

图 2.9-3：Rollout 与 Training 之间的三类策略不一致

![Rollout 与 Training 之间的三类策略不一致](images/mismatch.png)

建议明确讲清楚以下三个层次。

**第一层：策略版本不一致（Policy Staleness）**

异步训练过程中，Rollout 可能由较旧的权重生成，而 Policy Update 已经使用更新后的权重。

需要讨论 On-policy、Off-policy、Policy Lag、Importance Sampling Correction 的关系，但不重复算法推导。

**第二层：数值与计算不一致（Training–Inference Mismatch）**

即使两个引擎使用相同权重，也可能因为不同的计算路径产生不同的 Token Log Probability。

包括：

- BF16、FP8、低精度 Rollout。
- 不同的算子融合与归约顺序。
- Attention Kernel 与并行切分方式。
- Sampling Temperature、Top-P 等采样策略与行为概率记录的一致性。

这里可以用一个非常简洁的公式建立认知。对于同一模型版本、同一个 Token：

\\[ \delta_t= \log\pi\_{\mathrm{train}}(a_t|s_t) - \log\pi\_{\mathrm{rollout}}(a_t|s_t) \\]

当 \\(\delta_t\neq0\\) 时，训练侧重算的概率与 Rollout 侧记录的行为概率存在差异。对于长序列，若直接构造序列级概率比，则会涉及这些 Log Probability 差异的累积。

**第三层：MoE 路由不一致（Routing Mismatch）**

对于 LLMSys-500B-A40 MoE，还需要考虑 Dense 模型没有的额外问题：

- Router 对数值扰动的敏感性。
- Top-K Expert Selection 的离散变化。
- Rollout 与 Training 使用的 Expert 路径不一致。
- 专家负载变化及路由偏移。

2026 年 ICML 的 Rollout Routing Replay（R3）研究，就是非常适合本节引用的代表性工作。它通过记录 Rollout 的路由信息并在训练阶段重放，缓解两侧路由不一致带来的稳定性问题。


这里重点不是介绍如何实现 Routing Replay，而是解释为什么大规模 MoE 的 RL 训练需要额外的路由信息管理。

## Dense、MoE、多模态与 Diffusion 如何融入

我不建议单独增加四个小节，分别介绍四类模型的 RL 稳定性。这样会使 2.9 过于庞大，也会破坏前面建立的问题主线。

更合适的方式是：**以共性问题为主线，以不同模型架构的特殊性作为延伸。**

| 稳定性问题  | Dense LLM       | MoE LLM         | 多模态模型       | Diffusion / Flow |
| ------ | --------------- | --------------- | ----------- | ---------------- |
| 探索退化   | Token 分布退化      | Token 分布退化      | 跨模态生成退化     | 生成样本多样性下降        |
| 奖励失效   | 推理正确性           | 推理正确性           | 跨模态理解与一致性   | 美学、语义及视觉质量       |
| 长轨迹问题  | Reasoning Token | Reasoning Token | Token 与交互轨迹 | 多步去噪轨迹           |
| 训练推理偏差 | 数值与算子           | 数值、算子与路由        | 编码、预处理与生成路径 | Scheduler 与去噪路径  |
| 特殊系统要求 | 概率一致性           | Expert 路由一致性    | 多模态输入一致性    | 随机过程与轨迹一致性       |

### 多模态 RL 的特殊问题

重点融入 2.7.3 和 2.7.4。

例如，视觉 LLM 可能在数学推理、视觉定位、空间理解等多个维度同时获得奖励。不同奖励之间可能存在冲突，单一 Reward 上升并不代表整体多模态能力提升。

还需要注意视觉输入、视频帧采样、图像分辨率和预处理方式的一致性。这些问题最终都会对训练系统的数据管理提出要求。

### Diffusion / Flow RL 的特殊问题

重点融入 2.7.2 和 2.7.5。

自回归模型：Token 生成轨迹

Diffusion / Flow 模型：去噪生成轨迹

图 2.9-4：不同生成架构的 RL 采样轨迹示意

![不同生成架构的 RL 采样轨迹示意](images/trajectory.png)

Diffusion / Flow Matching 的探索并不完全等同于 Token-level Exploration。对于确定性 ODE 生成过程，如何引入适当的随机性，以及如何定义轨迹的概率和奖励，是其特有的问题。

例如 Flow-GRPO 通过 ODE-to-SDE 转换实现在线 RL 探索，同时研究如何降低去噪采样的计算开销。


这里不需要重新讲解 Flow-GRPO 算法，而应该强调：

不同模型架构具有不同的生成过程，但是 RL 训练都需要解决探索、反馈、概率一致性与计算成本之间的平衡。

## 贯穿模型与系统量化分析

按照《大模型系统》已经确定的贯穿模型规范，本节继续采用：

- LLMSys-50B Dense。
- LLMSys-500B-A40 MoE。

不过，2.9 不需要再大规模计算模型参数、训练 FLOPs 和显存开销。我建议只保留三个有针对性的量化案例。

### 案例一：有效学习信号与 Rollout 成本

假设两类模型均采用：

| 参数         | 设置           |
| ---------- | ------------ |
| Prompt 数量  | 1,024        |
| Group Size | 16           |
| 平均生成长度     | 4,096 Tokens |
| 总生成轨迹      | 16,384       |
| 总生成 Token  | 67,108,864   |

对不同任务正确率进行数学仿真：

| 单次正确率 | 有奖差的组占比 | 对应有奖差的组内生成 Token |
| ----- | -------- | -------------- |
| 1%    | 14.85%   | 997 万          |
| 10%   | 81.47%   | 5,467 万        |
| 50%   | 99.997%  | 6,711 万        |
| 90%   | 81.47%   | 5,467 万        |
| 99%   | 14.85%   | 997 万          |

以上为独立采样、固定正确率和固定序列长度假设下的数学期望，并非真实模型实测结果。有奖差的组内的 Token 也不意味着每个 Token 都产生有价值的梯度。

[固定预算与动态补采](images/stability.html#groups)

引出一个比单纯 Rollout TPS 更有意义的辅助系统指标：

\\[ \text{Valid Group Throughput} =\frac{N\_{\mathrm{valid\ groups}}}{T} \\]

这不是行业统一指标，而是本书建议采用的教学分析指标。

最终应关注的是单位 GPU 时间内获得多少有效学习信号，以及这些信号能够带来多少真实能力增长。

### 案例二：长序列概率偏差

假设同版本模型的 Rollout 与 Training 之间，每个 Token 都存在同方向的微小 Log Probability 偏差 \\(\delta\\)。

序列级概率比为：

\\[ \rho\_{\mathrm{seq}} =\exp\left(\sum\_{t=1}^{L}\delta_t\right) \\]

当假设每个 Token 的偏差均为 0.0001 时：

| 序列长度 | 累积 Log Ratio | 序列概率比  |
| ---- | ------------ | ------ |
| 1K   | 0.1024       | 1.108  |
| 4K   | 0.4096       | 1.506  |
| 16K  | 1.6384       | 5.147  |
| 32K  | 3.2768       | 26.491 |

[长序列概率比与 ESS](images/stability.html#ratio)

注意，这里假设误差同方向累积，属于用于解释风险的简化案例，并不意味着真实训练中一定会出现指数级的同方向误差累积。

该案例主要解释：为什么长序列强化学习对于训练推理一致性、Importance Sampling 和概率估计提出了更严格的要求。

### 案例三：MoE 路由一致性与存储成本

对于 LLMSys-500B-A40 MoE，如果训练系统需要记录每个 Token 在各 MoE 层选择的 Expert ID，则会产生额外的轨迹元数据。

\\[ M\_{\mathrm{route}}= N\_{\mathrm{token}}\times L\_{\mathrm{MoE}}\times K\_{\mathrm{expert}}\times B\_{\mathrm{id}} \\]

其中：

| 符号                         | 含义                        |
| -------------------------- | ------------------------- |
| \\(N\_{\mathrm{token}}\\)  | Rollout 中需要记录路由的 Token 数量 |
| \\(L\_{\mathrm{MoE}}\\)    | MoE 层数                    |
| \\(K\_{\mathrm{expert}}\\) | 每个 Token 选择的专家数量          |
| \\(B\_{\mathrm{id}}\\)     | Expert ID 的存储字节数          |

假设采用 64 个 MoE 层、Top-8 路由和 2 Byte Expert ID，仅作为教学仿真：

每 Token 路由元数据

**1 KiB**

每条 4K Token 轨迹

**4 MiB**

16,384 条轨迹

**64 GiB**

Dense 路由元数据

**0**

这里只计算未压缩的 Expert ID，不包含路由权重、Prompt Token、索引以及其他元数据。[路由重放实验](images/stability.html#route)采用 48 层、Top-16 和 2 字节编号，合计 96 GiB。上述 64 GiB 可在自定义 MoE 中复现。

这个案例就能够非常自然地将 MoE 算法稳定性引向第 12 章中的数据存储、通信和 Routing Replay 系统实现。

## 最终引出的 RL 系统设计要求

我认为这里是整个 2.9 最重要的收尾。

不要在最后简单总结 Entropy Collapse、Reward Hacking 等知识点，而应该形成一张算法问题与系统设计要求的映射表。

| 算法问题                        | 监控指标                                 | 对系统提出的要求              |
| --------------------------- | ------------------------------------ | --------------------- |
| Entropy Collapse            | Policy Entropy、Pass\@K               | 支持多样化采样与探索控制          |
| Reward Hacking              | Reward 与独立评测差异                       | 独立验证、奖励审计             |
| Reward Sparsity             | 有奖差的组占比、奖励方差                           | 动态采样与数据筛选             |
| Length Explosion            | P50/P95/P99 生成长度                     | 动态批处理、长尾调度            |
| Policy Staleness            | 权重版本差、策略 KL                          | 权重同步与版本管理             |
| Training–Inference Mismatch | Log Probability Gap、Importance Ratio | 数值一致性与概率校正            |
| MoE Routing Mismatch        | Expert 路由重合率                         | 路由记录与重放               |
| 梯度与更新失稳                     | Gradient Norm、Clip Fraction          | 训练监控、Checkpoint 与异常恢复 |

还可以进一步引入 Importance Sampling 的有效样本量（Effective Sample Size）作为诊断指标：

\\[ \mathrm{ESS}= \frac{(\sum_i w_i)^2}{\sum_i w_i^2} \\]

它反映重要性权重是否过度集中，但不能单独证明梯度估计正确或训练稳定。

这里不需要详细介绍系统解决方案。只需要建立认知：

**RL 训练系统的目标不仅是提高 GPU 利用率和 Rollout 吞吐，还要在提高吞吐的同时，保证学习信号的有效性与策略优化的正确性。**

这句话可以作为 2.9 的结尾，并自然引向第 12 章大模型强化学习系统。

## 关联章节

- 2.6 奖励建模与偏好优化
- 2.5 强化学习基础
- 2.6 大模型 RL 算法
- 12.5 同步与异步强化学习
- 12.7 RL 训练与长轨迹优化

2.9 应该突出强化学习的系统分析。这是它独立存在的真正价值。

## REFERENCE 资料与阅读定位

- 策略熵与探索对照文献 1 图 1、文献 2 §3.1 和文献 3 的 ODE 到 SDE 转换。两类题和四分叉实验均为教学构造。
- 奖励有效性对照文献 4 图 8、文献 5 的组优势实现以及文献 2 表 1 的逐项累加实验。
- 长度偏差对照文献 6 图 4、图 5 及[损失归一化实验](images/stability.html#length)。区分每位置系数与整条回答的总权重。
- 训练推理一致性对照文献 7 的策略偏差分析、文献 8 表 1 的逐位置记录与文献 9 的执行对齐。文献 10 图 3、文献 11 的校正方法、文献 12 的路由重放分别对应序列归一化、权重截断与专家选择。
- 在本节目录运行 `node images/verify.mjs`，用安装 NumPy 的 Python 运行 `python3 images/check_examples.py`。

1. []{#source-1}**论文** Cui 等，[The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617v1)，2025，arXiv:2505.22617
2. []{#source-2}**技术报告** Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476v2)，2025，arXiv:2503.14476
3. []{#source-3}**论文** Liu 等，[Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470v2)，2025，arXiv:2505.05470
4. []{#source-4}**论文** Gao、Schulman、Hilton，[Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760v1)，2022，arXiv:2210.10760
5. []{#source-5}**开源源码** verl，[core_algos.py](https://github.com/volcengine/verl/blob/v0.5.0/verl/trainer/ppo/core_algos.py#L245-L306)，v0.5.0
6. []{#source-6}**论文** Liu 等，[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783v2)，2025，arXiv:2503.20783v2
7. []{#source-7}**论文** Zheng 等，[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)，2025，arXiv:2512.01374
8. []{#source-8}**论文** Zhong 等，[Diagnosing Training Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2605.14220v1)，2026，arXiv:2605.14220
9. []{#source-9}**技术文章** Zhang 等，[Unlocking Stable On-Policy RL on TPU with Bitwise-Zero Train–Inference Mismatch](https://developers.googleblog.com/en/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch/)，Google Developers Blog，2026
10. []{#source-10}**论文** Zheng 等，[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071v2)，2025，arXiv:2507.18071
11. []{#source-11}**论文** Yu 等，[Rethinking Training-Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It](https://arxiv.org/abs/2609.32444)，2026，arXiv:2609.32444
12. []{#source-12}**论文** Ma 等，[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://proceedings.mlr.press/v306/ma26aw.html)，ICML 2026，PMLR 306，85320–85343
13. []{#source-13}**论文** Yue 等，[Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837v3)，NeurIPS 2025
14. []{#source-14}**项目文档** NVIDIA NeMo RL，[An in-depth Walkthrough of DAPO in NeMo RL](https://github.com/NVIDIA-NeMo/RL/blob/main/docs/guides/dapo.md)
15. []{#source-15}**项目文档** verl，[Rollout Correction](https://github.com/verl-project/verl/blob/main/docs/algo/rollout_corr.md)

## 论文与项目配图登记

下表按正文读序登记。论文署名与链接按上方序号查阅。公有访问链接不代表获得转载授权。标为待核的原图用于本地评稿，发布前应核实授权或改为原图链接。arXiv 非独占分发许可本身不授予第三方转载权。

| 本地文件 | 来源版本及图号 | 图中需要核对的量 | 许可与处理 |
|---|---|---|---|
| paper-entropy.png | [1] v1 图 1 | 训练早期熵降幅与验证增益 | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)，完整保留原图，仅限非商业使用 |
| yue.svg | [13] v3 图 2 | 固定模型对和基准后，pass@k 排序何时变化 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原 SVG |
| clip.png | [2] v2 图 3 | 上侧裁剪位置的概率及 32 次全对占比 | 待核，PDF 图面 |
| flow.png | [3] v2 图 2 | 随机采样、组内评分和更新如何衔接 | 待核，原 PNG |
| gold.png | [4] v1 图 8 | 固定优化方法和代理规模后，gold RM 是否随代理分数上升 | 待核，原 PNG |
| kl.png | [3] v2 图 4 | 三类任务去掉 KL 后分别损失什么 | 待核，原 PNG |
| vlm.svg | [13] v3 图 4 右 | 视觉推理的采样覆盖与定位 IoU 分开评测 | CC BY 4.0，仅展示右侧子图 |
| dynamic.png | [2] v2 图 6 | 到同一 AIME avg@32 的训练步数，不能换算 GPU 小时 | 待核，PDF 图面 |
| paper-bias.png | [6] v2 图 4 | 正误回答的长度偏好 | CC BY 4.0，PNG |
| paper-length.png | [6] v2 图 5 | 同步比较奖励、错误回答长度与评测 | CC BY 4.0，PNG |
| monitor.png | [2] v2 图 7 | 长度增长和熵变化是否同步 | 待核，PDF 图面 |
| vexact.png | [8] v1 图 2 | 分行核对两种模型的奖励、平均绝对偏差、梯度范数 | 待核，PDF 图面 |
| tunix.png | [9] Google Developers Blog 2026 图 2 | 先定位 Decode 与 Prefill 差异，再跨引擎比较 | 待核，[项目原图](https://storage.googleapis.com/gweb-developer-goog-blog-assets/images/figure-2-policy-contract.original.png) |
| r3.png | [12] ICML 2026 [图 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ma26aw/ma26aw.pdf#page=1) | 专家选择固定后，概率散点和平均验证分数怎样变化 | 待核，PDF 图面 |
| tails.png | [12] ICML 2026 [图 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/ma26aw/ma26aw.pdf#page=3) | 比较 MoE、重放与 Dense 的极端偏差分布 | 待核，PDF 图面 |
| replay.png | [10] v2 图 3 | 同一 MoE 上 GRPO 训练奖励随计算量的变化 | 待核，PDF 图面 |

### 复算口径

用 A 组的 16 条回答贯穿复测。按原记录先换验证器，核对 8 条初判通过、4 条正常结束未通过、4 条截断。按终止原因计算生成位置占比，再以版本 80 重算、版本 83 消费区分执行偏差和版本滞后。组内有奖差只说明相对优势有信号，验收还需看动作掩码、裁剪、ESS 和同 GPU 小时下的独立评测。

保留筛选前的全对、全错和补采量。按 [14] 核对两种实现统计的样本边界。算例的 GPU 数与秒数为假设，GPU 小时为各阶段卡数乘占用秒数之和除以 3,600。四个默认实验依次复核组内奖差、长度归一化、概率比与 ESS、专家编号容量。两种探索实验供展开复算。

按 [15] 区分原始概率和行为概率。16 条等长路径中一条每步偏差为正，其余为零，分位数按全部动作取最近秩。传输预算使用二进制 GiB，独占带宽，忽略副本与编解码。
