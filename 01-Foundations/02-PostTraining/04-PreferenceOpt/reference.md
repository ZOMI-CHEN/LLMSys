<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.4 奖励建模与偏好优化

## 章节定位与写作思路

在缺少唯一标准答案的情况下，如何定义、获取并学习一个有效的优化目标，使大模型能够利用人类偏好、AI 反馈和环境反馈改善自身行为，同时控制反馈计算的成本与误差？

**贯穿模型**

沿用全书的 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，构建统一的候选生成、偏好标注、奖励评估及直接偏好优化任务。

不同反馈路线长期并存。图中的 2026—2028 年部分是趋势展望。

![人类偏好、AI 反馈、可验证奖励和环境反馈的演进](images/reward-history.png)

| 技术维度 | 早期技术           | 现代技术及发展方向                   |
| ---- | -------------- | --------------------------- |
| 反馈来源 | Human Feedback | AI、程序、工具、环境反馈               |
| 反馈粒度 | Response-level | Step-level、Trajectory-level |
| 反馈表达 | Scalar Reward  | Generative Critique、Rubric  |
| 反馈构建 | 静态离线偏好数据       | 动态采样与迭代反馈                   |
| 反馈计算 | 单次 RM Forward  | Reasoning Judge、工具验证、多次采样   |

演进图只作备课背景。正文以 MoE 排序开篇，五节沿用同一个系统设计问题。机制图在 images 下有同名 draw.io 源稿，论文图与教学算例分开标注。

## 从示范到偏好数据

**核心问题：为什么模仿一个正确答案还不够，需要学习不同答案之间的相对质量？**

### 示范、比较与排序

先固定 Prompt，要求解释每 Token 的计算节省及存储和通信代价。并列写 (x,A) 和 (x,A,B)，后者明确了被拒绝的替代答案。再引入错误的 C，放候选图。

|候选|判断依据|
|---|---|
|A|区分总量与激活量，指出跨设备通信，优先选择。|
|B|只解释稀疏激活，遗漏系统代价。|
|C|从单次访问推断总存储，结论错误。|

由 $A\succ B\succ C$ 拆出三对偏好。

![同一 MoE 问题的三条回答及偏好排序](images/moe-ranking.png)

### 核心知识点

反馈数据形式需要覆盖以下几类：

| 数据形式                 | 数学表示                          | 典型用途         |
| -------------------- | ----------------------------- | ------------ |
| Demonstration        | $(x,y^*)$                | SFT          |
| Pairwise Preference  | $(x,y^+,y^-)$             | RM、DPO       |
| Listwise Ranking     | $(x,y_1,\ldots,y_k,\rho)$ | 排序学习         |
| Pointwise Feedback   | $(x,y,r)$                 | 标量奖励、KTO 类数据 |
| Process Feedback     | $(x,y_{1:t},r_t)$        | 过程奖励         |
| Critique             | $(x,y,c)$                 | 生成式反馈        |
| Environment Feedback | $(\tau,r)$                | Agentic RL   |

在此基础上引入 Human Feedback、AI Feedback、Constitutional AI、合成偏好数据等技术。

### 数据复核与划分

人评保存逐票理由，AI 评审保留准则、版本、换序判决和冲突。区分候选生成者与标签来源。对照 InstructGPT §3.2 的同题分组和成对损失，先按 Prompt 划分，再拆 $K(K-1)/2$ 对。8 条最多 28 对，不能视作独立题目。

## 奖励模型与过程监督

**核心问题：如何将人类或 AI 提供的离散评价，转化为可泛化、可计算的奖励函数？**

### 从十张票到分差

设输入为 $x$，两个候选回答为 $y_i$ 和 $y_j$，潜在效用为 $u$。

$$ P(y_i\succ y_j\mid x) = \frac{\exp u(x,y_i)} {\exp u(x,y_i)+\exp u(x,y_j)} $$

可以进一步写为：

$$ P(y_i\succ y_j\mid x) = \sigma\left(u(x,y_i)-u(x,y_j)\right) $$

用神经网络 $r_\phi(x,y)$ 对未知效用进行近似，就可以构造经典的偏好建模损失：

$$ \mathcal L_{\mathrm{RM}} = -\mathbb E_{\mathcal D} \log\sigma \left( r_\phi(x,y^+)-r_\phi(x,y^-) \right) $$

这一公式是整个 2.4 的数学起点，后面的显式 Reward Model 和隐式 DPO Reward 都从这里建立联系。

还需要说明 Bradley–Terry 的局限：偏好可能存在分歧、非传递性与上下文依赖，模型学习的是潜在相对效用，而不是唯一客观的绝对分数。

从 $p/(1-p)=e^{u_A-u_B}$ 推回 sigmoid。8 比 2 对应 $d=\log 4$。保留十票，平均导数为 $\sigma(d)-0.8$。仅保留 A 胜，导数为 $-\sigma(-d)$。共同平移项留到 DPO 再用。

### 标量读出与监督位置

在似然之后放结构图。沿左列核对有效末位、线性头、两次共享前向和成对损失。读者应能解释为什么右 Padding 不能直接取末列，为什么偏置抵消。

![标量奖励头与带 Rubric 的生成式评审对照](images/reward-heads.png)

### Scalar Reward Model

介绍传统 Reward Model 的 Transformer Backbone、Scalar Head、EOS 位置的序列表示、Pairwise Ranking Loss。

$$ r_\phi(x,y)=w^\top h_{\mathrm{last}}+b $$

这里使用最后有效位置表示只是常见实现之一，并非奖励模型必须采用的结构。

重点解释 Reward Model 训练与 Reward Model 推理是两个不同的计算过程。

### Outcome Reward 与 Process Reward

骨干宽度 6144，评分头共 6145 个参数。A、B 的 1.4 和 0.4 是一次前向，区别于十票的拟合最优值。图后用小表区分两个维度。

|监督粒度|标量评分|生成式评审|
|---|---|---|
|整条回答|给 A 一个总体分|列出 A 涵盖的代价后给出选择|
|过程步骤|分别给路由解释和存储推断打分|指出 C 从激活数推到存储量时遗漏的前提|

以一个四步推理任务作为统一案例。

示意分数，非实测结果。Outcome Reward 关注最终答案；Process Reward 可以发现中间步骤的质量差异。

![结果奖励只看最终答案与过程奖励标记中间步骤的对照](images/process.png)

数学上分别表示为：

$$ r_{\mathrm{out}}=R(x,y) $$

$$ \mathbf r_{\mathrm{proc}} = (r_1,r_2,\ldots,r_T) $$

重点讨论：

过程反馈具有更细粒度的监督信号，但并不天然比结果反馈更有效。它需要步骤划分、过程标注、奖励聚合，也可能不合理地惩罚有效探索或自我纠错。

这里仅讨论奖励信号的构建，不提前展开 Advantage 和 Credit Assignment 的详细推导。

先误判 Top-16 的存储范围，随后撤回，终答正确。图后接[过程实验](images/process.html)。默认四步 0.95、0.10、0.80、0.95，终答 1。追加 0.95 后最小值仍为 0.10，均值从 0.70 升到 0.75，乘积从 0.0722 降到 0.06859。

接 [Lightman 等图 3，PDF 第 7 页](https://arxiv.org/pdf/2305.20050#page=7)。读 §3 的训练集构造。PRM800K 步骤标注与 ORM 每题另采 100 条的终答标签有别。Best-of-1860 解题率依次为 PRM 78.2%、ORM 72.4%、多数票 69.6%。

![MATH 重排](images/lightman-fig3.png)

### Generative Reward Model 与 Reasoning Reward Model

传统 Scalar RM 可以看作学习：

$$ r_\phi(x,y)\in\mathbb R $$

而生成式奖励模型可以建模：

$$ p_\phi(c,v\mid x,y,\mathcal C) $$

其中 $c$ 是生成的评价过程，$v$ 是评价结果，$\mathcal C$ 是评价准则或上下文。

再通过映射函数得到可供优化使用的奖励：

$$ r=g(c,v) $$

需要讲清楚 LLM-as-a-Judge、Generative Reward Model 和 Reasoning Reward Model 之间的联系与差异：Judge 是一种评判角色，不一定经过专门的奖励模型训练；生成式奖励模型强调生成评价；Reasoning Reward Model 则进一步利用推理过程提高评判能力。

系统侧重点是单次 Forward 与自回归 Decode 的成本差异。

回到结构图右列，核对评语、裁决解析及缺失反馈。最后放 [DeepSeek-GRM 图 1](https://arxiv.org/pdf/2504.02495#page=1)，用表 6 复核 32 次评审的综合分 71.0 和 72.8。横轴是同一候选的评审次数，与上一图的解答数量分开。

![评审采样](images/paper-deepseek-grm-sampling.png)

## 可验证奖励与评分细则

**核心问题：什么时候需要学习一个奖励模型，什么时候可以直接计算奖励？**

### 同一个程序的四类证据

从 MoE 存储争论转入整批不同专家数。在题面后放图，分别追踪单元测试、快照、复杂度评语和执行日志。

![学习、验证、Rubric 和环境奖励及其聚合](images/reward-sources.png)

### 可验证奖励 Verifiable Reward

定义：

$$ r_{\mathrm{verify}}(x,y) = \mathbb I[\operatorname{Verify}(x,y)] $$

其中 Verify 可以是数学答案检查、编译执行、单元测试、数据库查询结果验证等。

完全重叠、部分重叠、完全分离时分别返回 16、24、32。折叠代码故意漏掉中间项。用深拷贝检查输入，集合去重的期望时间与总访问次数成正比，额外空间随不同编号数增长。

**Verifiable Reward 是奖励机制，RLVR 是利用可验证奖励开展强化学习的训练范式，GRPO 是一种策略优化算法。**

三者不能混为一谈。

### Rubric-based Reward 与多维奖励

| 评价维度  | 奖励来源             | 反馈类型 |
| ----- | ---------------- | ---- |
| 功能正确性 | 单元测试             | 可验证  |
| 指令遵循  | 规则检查或 Judge      | 混合   |
| 代码质量  | LLM Judge        | 学习型  |
| 执行效率  | Runtime Profiler | 可测量  |
| 安全性   | 检查工具与 Judge      | 混合   |
| 资源开销  | 时间、Token、内存统计    | 可测量  |

统一数学表达：

$$ \mathbf r(x,y) = [r_1,r_2,\ldots,r_m] $$

一种简单的奖励聚合方式是：

$$ R(x,y)=\sum_{k=1}^{m}w_k r_k(x,y) $$

但需要进一步说明，某些硬约束不应当通过其他指标的高分来补偿。例如代码存在严重安全问题时，不能仅因为运行速度快就获得高综合奖励。

反例用六项等权，功能为零仍可得 $5/6$。把功能、输入不变和资源权限放在门槛上，软项归一化后只在合格候选间排序。证据缺失时先重试。

### 环境反馈

本节只需要介绍环境如何返回奖励，以及为什么奖励从单个 Response 扩展到完整 Trajectory。

$$ \tau=(s_0,a_0,s_1,a_1,\ldots,s_T) $$

$$ R_{\mathrm{env}}=R(\tau) $$

具体的长轨迹学习、工具交互、延迟奖励及任务级 Credit Assignment，留到 2.6 Agentic RL 展开。

回放最终补丁，用独立测试验收。每次工具调用扣 0.02，三次调用后成功得 0.94。只说明终态与成本，长轨迹归因留到 2.6。

## 从显式奖励到直接偏好优化

**核心问题：能否不单独训练一个 Reward Model，也不执行在线强化学习，就直接利用偏好数据优化大模型？**

### 一对数据，两条训练路径

在第一个公式之前放路径图。左侧先训练评分器，再冻结评分器给新候选打分。右侧复用 A、B，策略有梯度，参考冻结。对照 [DPO 图 1 和 §4](https://arxiv.org/html/2305.18290v3)。

![相同偏好数据下的显式奖励加在线 RL 与直接偏好优化](images/preference-paths.png)

两种路径具有相关的优化目标，但数据流和计算流程不同。

### DPO 的统一数学推导

第一步，给出 KL 正则化的策略优化目标：

$$ \max_\pi \mathbb E_{y\sim\pi(\cdot|x)} [r(x,y)] - \beta D_{\mathrm{KL}} (\pi\Vert\pi_{\mathrm{ref}}) $$

第二步，在固定 $x$、参考策略具有相应支持集等条件下，推导最优策略形式：

$$ \pi^*(y|x)= \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y|x) \exp\left(\frac{r(x,y)}{\beta}\right) $$

第三步，反解奖励：

$$ r(x,y)= \beta\log \frac{\pi^*(y|x)} {\pi_{\mathrm{ref}}(y|x)} + \beta\log Z(x) $$

第四步，代入 Bradley–Terry 偏好模型。由于两个候选答案使用同一个 Prompt，归一化项在奖励差中抵消。

定义：

$$ \Delta_\theta(x,y)= \log\frac{\pi_\theta(y|x)} {\pi_{\mathrm{ref}}(y|x)} $$

最终得到：

$$ \mathcal L_{\mathrm{DPO}} =-\mathbb E_{\mathcal D}\log\sigma\left(\beta[\Delta_\theta(x,y^+)-\Delta_\theta(x,y^-)]\right) $$

通过这条推导，读者能够理解 DPO 为什么不需要独立的 Reward Model，以及它为什么能够利用固定的离线偏好数据进行训练。

还必须补充序列概率与 Token 概率之间的关系：

$$ \log\pi_\theta(y|x) = \sum_{t=1}^{|y|} \log\pi_\theta(y_t|x,y_{<t}) $$

这就自然引出长度偏差、Loss Masking 和 Length Normalization，而不需要突然引入新的数学体系。

### DPO 数值交互案例

[四值交互](images/dpo.html)放在损失推导后。参考为 −15、−14，策略为 −12、−16，取 β=0.2。差值 3 和 −2 给出边际 5，隐式奖励 0.6 和 −0.4。偏好概率 73.1%，损失 0.3133，梯度绝对值 0.0538。两条策略值同时减 2，损失不变。

实现折叠框中用六个位置演示移位。目标掩码为 0、1、1、1、0，首个回答 Token 由最后一个 Prompt 位置预测。检查 EOS、截断、求和及参考值 detach。

[DPO 图 2](https://arxiv.org/html/2305.18290v3#S6.F2) 的[左图](https://arxiv.org/html/2305.18290v3/frontier.svg)与[右图](https://arxiv.org/html/2305.18290v3/tldr_winrate_vs_temp.svg)为 Rafailov 等的原始 SVG，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 分别置于梯度讲解后和延伸阅读中。左图看等 KL 下的奖励，右图比较不同采样温度下的摘要胜率。

### DPO 的后续演进

| 方法         | 核心动机             | 数据形式                    | Reference |
| ---------- | ---------------- | ----------------------- | --------- |
| DPO        | 将偏好转化为直接优化目标     | 偏好对                     | 需要        |
| IPO        | 缓解特定条件下的偏好过拟合    | 偏好对                     | 需要        |
| KTO        | 不要求严格成对的数据       | desirable / undesirable | 通常需要      |
| SimPO      | 长度归一化与简化参考计算     | 偏好对                     | 不需要       |
| Online DPO | 缓解静态数据与当前策略的分布差异 | 动态生成偏好对                 | 视实现而定     |

最后建立离线与在线偏好学习的关系：经典 DPO 可以在静态数据集上训练，但也可以通过迭代生成候选、重新评判、更新偏好对，形成 Online DPO 或 Iterative Preference Learning。

IPO 用有限目标 2.5 对照当前间隔 5。KTO 处理单条好坏，SimPO 采用平均对数概率并省去参考。Online DPO 单列候选刷新、评审和参考重算成本。

## 奖励可靠性与系统开销

**核心问题：更复杂的奖励机制是否一定能够带来更好的训练效果？其额外计算成本是否值得？**

### 奖励模型的可靠性

重点讨论 Reward Model Accuracy、Reward Calibration、Length Bias、Position Bias、Reward Hacking、Reward Distribution Shift。

先列 27/28 成对正确却选错第一名。用换序、等义扩写和新策略留出集区分位置、长度和分布变化。

在教学分布之前放 [Gao 等图 2(a)，PDF 第 3 页](https://proceedings.mlr.press/v202/gao23h/gao23h.pdf#page=3)。取上方 BoN 面板。横轴为采用平方根刻度的 KL，虚线为代理，实线为更强 Gold RM。以 3M 曲线为例。

![代理和独立评分](images/gao-fig2a.png)

接[筛选实验](images/risk.html)。漏洞概率为 $q$，至少命中一次的概率为 $1-(1-q)^N$。当优质概率 30%、漏洞概率 3% 时，预算 1 至 64 内独立任务分在 7 达峰。

### 奖励计算工作负载

使用统一的 LLMSys 模型进行分析。

| 计算阶段                 | 主要工作负载                       |
| -------------------- | ---------------------------- |
| Candidate Generation | Policy Prefill + Decode      |
| Scalar RM            | 序列 Forward                   |
| Process RM           | 步骤级评分或重复前向                   |
| Generative RM        | Judge Prefill + Decode       |
| Verifier             | CPU / GPU / Sandbox 执行       |
| DPO                  | Policy Forward + Backward    |
| Reference            | Forward 或预计算 Log Probability |

这里要避免一个常见的误解：不需要独立 Reward Model 不等于 DPO 没有奖励相关计算成本。它仍然存在候选数据生产、偏好标注、Policy 和 Reference 概率计算等开销。

### 统一参考模型

用全书的两种教学模型处理相同的 64 个 Prompt，每题 $K=8$ 条候选，Prompt 长度 $P=512$，回答长度 $L=2048$，平均评语长度 $J=512$。为单独观察评分成本，假设每条候选独立处理，无前缀复用，不计评审模板、Padding 和重试。模型名表示 Backbone 预算，存储按十进制 GB 和 BF16 每参数 2 字节计算。

| 模型规格 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---:|---:|
| 层结构 | 16 组，每组 3 层 GDN 加 1 层 GQA | 48 层 DSA |
| FFN | 每层稠密 | 256 选 16，另有 1 个共享专家 |
| Backbone 总参数 | 50.417B | 501.385B |
| 每 Token 激活 Backbone 参数 | 50.417B | 39.340B |
| BF16 Backbone | 100.833 GB | 1,002.770 GB |
| 独立 N-gram 表 | 160 GB | 160 GB |
| 整模 BF16 权重与表 | 260.833 GB | 1,162.770 GB |

### 奖励计算工作负载仿真器

[标量奖励模型与生成式评委的 Token 工作量仿真](images/workload.html)

假设每条候选回答独立评分，忽略额外评价模板 Token、Prefix Cache、批处理及 Padding。Token 数不等同于 FLOPs 或执行时间。

默认配置下，Policy 需要生成约 105 万个 Token。如果使用平均生成 512 Token 的 Generative Reward Model，奖励系统还需要额外生成约 26 万个 Token。

虽然逻辑 Token 总量仅增加 20%，但由于 Decode 和普通 Forward 在计算并行度、访存及 KV Cache 等方面存在差异，奖励计算时间不一定只增加 20%。

每批 512 条，输入 1,310,720，额外输出 262,144。正文给 20% 长度比和缓存结论。吞吐比超过 5 的时延反转、并发验证与三轮 12C 对 10C 放展开区。

### 对比不同偏好学习方案

| 系统组件             | Scalar RM + RL | Verifier + RL | Generative RM + RL | Offline DPO |
| ---------------- | -------------- | ------------- | ------------------ | ----------- |
| Policy Rollout   | 需要             | 需要            | 需要                 | 训练循环中不需要    |
| 参数化 Reward Model | 需要             | 不需要           | 需要评判模型             | 不需要         |
| Reward Decode    | 不需要            | 不需要           | 需要                 | 不需要         |
| Reference Model  | 视 RL 方案而定      | 视 RL 方案而定     | 视 RL 方案而定          | 经典 DPO 需要   |
| Critic Model     | 取决于 RL 算法      | 取决于 RL 算法     | 取决于 RL 算法          | 不需要         |
| 外部验证环境           | 可选             | 通常需要          | 可选                 | 数据构建时可用     |
| Policy Backward  | 需要             | 需要            | 需要                 | 需要          |
| 主要额外开销           | 奖励前向计算         | 外部执行环境        | 奖励推理               | 成对序列计算      |

尤其对于 LLMSys-500B-A40 MoE，需要明确区分：

**激活参数量决定主要计算规模，总参数量影响模型权重驻留和分布式部署成本。**

如果 DPO 的 Reference Model 也使用同规格的 500B-A40 模型，BF16 Reference 权重就是约 1 TB，而不是按照 40B 激活参数计算的 80 GB。

但由于离线 DPO 的 Reference 通常是冻结的，可以预计算固定数据集的 Reference Log Probability，从而避免训练过程中持续驻留完整 Reference Model。

每条 FP32 和占 4 字节，共 2048 字节，另计元数据。缓存键包含参考版本、Token、掩码与规约。只存序列和无法恢复逐 Token 权重。

## REFERENCE 资料与阅读定位

- **原始论文** [Ouyang 等，Training language models to follow instructions with human feedback（NeurIPS 2022，arXiv:2203.02155）](<https://arxiv.org/abs/2203.02155>) — 核对排序数据与奖励模型训练目标。

- **原始论文** [Bradley、Terry，RANK ANALYSIS OF INCOMPLETE BLOCK DESIGNS: THE METHOD OF PAIRED COMPARISONS（Biometrika 39(3–4)，324–345，1952）](<https://doi.org/10.1093/biomet/39.3-4.324>) — 从成对比较概率推导分差的可辨识性。

- **原始论文** [Lightman 等，Let's Verify Step by Step（ICLR 2024，arXiv:2305.20050）](<https://arxiv.org/abs/2305.20050>) — §2–3，重点对照过程监督、结果监督和评测候选数量。对照结果监督与过程监督、PRM800K 标注及候选采样；区分步骤评分和最后答案正确性。

- **原始论文** [Mahan 等，Generative Reward Models（2024，arXiv:2410.12832）](<https://arxiv.org/abs/2410.12832>) — §4 生成式奖励方法、§5.2 推理任务实验。方法段核对用 LLM 生成判断的反馈形式，以及候选输入、生成长度与打分开销。

- **原始论文** [Zijun Liu 等，Inference-Time Scaling for Generalist Reward Modeling（2025，arXiv:2504.02495）](<https://arxiv.org/abs/2504.02495>) — 比较增加评判预算后的可靠性。

- **原始论文** [Gunjal 等，Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains（2025，arXiv:2507.17746）](<https://arxiv.org/abs/2507.17746>) — 检查评分细则怎样聚合成奖励。

- **原始论文** [Rafailov 等，Direct Preference Optimization: Your Language Model is Secretly a Reward Model（NeurIPS 2023，arXiv:2305.18290）](<https://arxiv.org/abs/2305.18290>) — §4，重点式 (5)–(7) 的奖励重参数化和偏好损失。对照 Bradley–Terry 偏好、带 KL 约束的最优策略和 DPO 的相对参考策略对数比。

- **原始论文** [Malik 等，RewardBench 2: Advancing Reward Model Evaluation（2025，arXiv:2506.01937）](<https://arxiv.org/abs/2506.01937>) — 检查候选回答构造和分项评测。

- **原始论文** [Gao 等，Scaling Laws for Reward Model Overoptimization（ICML 2023，arXiv:2210.10760）](<https://arxiv.org/abs/2210.10760>) — 比较代理奖励增长与独立评价回落。

- **官方文档** [Hugging Face TRL，DPO Trainer](<https://huggingface.co/docs/trl/dpo_trainer>) — 核对参考模型、损失类型和训练参数。

### 延伸阅读

- **原始论文** [Bai 等，Constitutional AI: Harmlessness from AI Feedback（2022，arXiv:2212.08073）](<https://arxiv.org/abs/2212.08073>) — 区分基于规则的自我修订和 AI 偏好标注。

- **原始论文** [Chen 等，RM-R1: Reward Modeling as Reasoning（2025，arXiv:2505.02387）](<https://arxiv.org/abs/2505.02387>) — 追踪评分前的推理过程与训练反馈。

- **原始论文** [Xie 等，Step-wise Rubric Rewards for LLM Reasoning（2026，arXiv:2605.17291）](<https://arxiv.org/abs/2605.17291>) — 定位逐步评分与整段评分的差异。

- **原始论文** [Ding 等，EvoRubrics: Dynamic Rubrics as Rewards via Adversarial Co-Evolution for LLM Reinforcement Learning（2026，arXiv:2606.23038）](<https://arxiv.org/abs/2606.23038>) — 检查评分细则如何随训练演化。

- **原始论文** [Azar 等，A General Theoretical Paradigm to Understand Learning from Human Preferences（AISTATS 2024，arXiv:2310.12036）](<https://arxiv.org/abs/2310.12036>) — 比较 IPO 与 DPO 对偏好差距的约束。

- **原始论文** [Ethayarajh 等，KTO: Model Alignment as Prospect Theoretic Optimization（ICML 2024，arXiv:2402.01306）](<https://arxiv.org/abs/2402.01306>) — 检查非配对反馈如何进入训练。

- **原始论文** [Meng 等，SimPO: Simple Preference Optimization with a Reference-Free Reward（NeurIPS 2024，arXiv:2405.14734）](<https://arxiv.org/abs/2405.14734>) — 分析长度归一化和目标间隔。

- **官方技术资料** [Ai2，Olmo 3: Charting a path through the model flow to lead open-source AI（2025）](<https://allenai.org/blog/olmo3>) — 核对公开后训练阶段及其数据配方。

- **原始论文** [Cobbe 等，Training Verifiers to Solve Math Word Problems（arXiv:2110.14168）](<https://arxiv.org/abs/2110.14168>) — 检查数学候选答案的生成与验证器排序。

- **综述** [Zhong 等，A Comprehensive Survey of Reward Models: Taxonomy, Applications, Challenges, and Future（arXiv:2504.12328）](<https://arxiv.org/abs/2504.12328>) — 按输入、输出和监督粒度比较奖励模型。

- **技术资料** [Nathan Lambert，RLHF Book: Reinforcement Learning from Human Feedback and LLM Post-Training](<https://rlhfbook.com/>) — 对照偏好数据收集与策略优化章节。

- **官方文档** [Hugging Face TRL，Reward Modeling](<https://huggingface.co/docs/trl/reward_trainer>) — 核对成对样本格式和奖励差损失。

- **官方文档** [NVIDIA，Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 查看环境如何返回可验证奖励。

## 复算入口

在本节运行 `python3 images/verify-preference.py` 与 `node images/reward.js`。前者读取正文两段 Python，后者检查交互公式与两种骨干的五条计算路径。
