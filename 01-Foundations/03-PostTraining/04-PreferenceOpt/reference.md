<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.4 奖励建模与偏好优化

本章围绕**大模型如何获得可靠的学习反馈，以及不同反馈如何驱动模型行为和能力的改善。**

过去几年，奖励建模真正发生的变化，并不只是 DPO 出现了多少变体，而是**反馈的来源、反馈的粒度、反馈的表达能力，以及获取反馈的计算成本都发生了变化。**

大模型反馈与奖励机制的技术演进不同路线长期并存，并非后一种奖励机制完全取代前一种；2026—2028 部分为技术趋势判断。

我认为下面五个变化应该融入文章正文，而不是单独增加一个技术趋势小节。

| 技术维度 | 早期技术           | 现代技术及发展方向                   |
| ---- | -------------- | --------------------------- |
| 反馈来源 | Human Feedback | AI、程序、工具、环境反馈               |
| 反馈粒度 | Response-level | Step-level、Trajectory-level |
| 反馈表达 | Scalar Reward  | Generative Critique、Rubric  |
| 反馈构建 | 静态离线偏好数据       | 动态采样与迭代反馈                   |
| 反馈计算 | 单次 RM Forward  | Reasoning Judge、工具验证、多次采样   |

尤其值得重点补充三个方向。

### **4.1 从 Scalar Reward Model 到 Reasoning Reward Model**

早期 Reward Model 通常是 Transformer Backbone 加一个 Scalar Head，对整个答案输出一个分数。

现在已经出现能够生成评价理由、检查条件、分析错误并最终输出判断结果的奖励模型。

例如 2025 年的 RM-R1 将奖励建模本身转化为推理任务，使模型能够生成评价过程或评价准则，然后判断候选回答。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



传统 Scalar RM

单次序列前向，输出标量

Generative / Reasoning RM

评判过程本身成为生成任务

对于《大模型系统》，这不仅是算法变化，还引入一个新的系统问题：**Reward 计算本身可能成为一个需要 Prefill、Decode、KV Cache 和推理调度的独立工作负载。**

### **4.2 从偏好预测到 Verifier 与 Rubric**

数学、代码等任务可以通过答案匹配、符号计算、单元测试获得可验证奖励，不一定需要训练独立的参数化 Reward Model。

但是开放式任务不能简单通过正确或错误进行判断。例如科学研究报告、长文写作、复杂任务规划、软件架构设计。

Rubric-based Reward 就是尝试将复杂评价拆分为一组可检查的条件。

2025 年的 Rubrics as Rewards 将这种结构化反馈应用于非严格可验证领域的强化学习；2026 年的 Step-wise Rubric Rewards 等工作进一步探索了步骤级准则与结果奖励的结合。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



这里要强调：Rubric 能提高反馈结构化程度，但如果仍由 LLM Judge 判断，它就不一定具备严格的客观可验证性。

### **4.3 DPO 并没有因为 RLVR 的发展而失去价值**

DPO 与 RLVR 解决的问题并不完全相同，也不是相互替代的两代算法。

例如 Ai2 的 Olmo 3 在公开的后训练流程中依然采用 SFT → DPO → RLVR 的三阶段训练方案。

[image](https://www.google.com/s2/favicons?domain=https://docs.allenai.org\&sz=32)

Ai2 platform documentation+1



因此，不应该为了突出 Reasoning RL 而弱化 DPO，而应该解释清楚离线偏好数据优化与在线采样优化之间的关系。

# **五、3.4 偏好学习与奖励建模 — 完整 PLAN**

## **5.1 章节总体定义**

**大纲范围**

人类偏好与 AI 反馈；Bradley–Terry 偏好建模；显式奖励与隐式奖励；Scalar Reward Model、Outcome Reward Model、Process Reward Model；LLM-as-a-Judge、Generative Reward Model、Reasoning Reward Model；Verifier、Rubric-based Reward 与多维反馈；DPO、IPO、KTO、SimPO；离线偏好学习与在线反馈；奖励可靠性与计算成本。

**核心技术问题**

在缺少唯一标准答案的情况下，如何定义、获取并学习一个有效的优化目标，使大模型能够利用人类偏好、AI 反馈和环境反馈改善自身行为，同时控制反馈计算的成本与误差？

**贯穿模型**

沿用全书的 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，构建统一的候选生成、偏好标注、奖励评估及直接偏好优化任务。

不再以多个独立的小模型案例解释不同算法，而是使用同一个工作负载，分析反馈数据、奖励表示、优化目标与系统开销之间的联系。

## **5.2 建议正文目录**

## **3.4 偏好学习与奖励建模**

## **01**

**从监督学习到偏好学习**

反馈来源、偏好数据、Bradley–Terry、统一数学定义

15%

## **02**

**奖励模型与生成式反馈**

Scalar RM、ORM、PRM、LLM Judge、GenRM、Reasoning RM

## **03**

**可验证奖励与奖励设计**

Verifier、Rubric、多维奖励、环境反馈

## **04**

**直接偏好优化**

KL 正则化、隐式奖励、DPO、IPO、KTO、SimPO、Online DPO

## **05**

**反馈可靠性与系统开销**

Reward Hacking、反馈质量、奖励计算、贯穿模型仿真

建议控制在五个正文小节，不需要将每一种 Reward Model 或 DPO 变体独立拆分成平行小节。

## **第一节：从监督学习到偏好学习**

**核心问题：为什么模仿一个正确答案还不够，需要学习不同答案之间的相对质量？**

### **写作逻辑**

首先承接 3.2 的监督微调。SFT 给定一个目标输出，而偏好学习提供两个或多个候选输出之间的比较关系。

例如同一个 Prompt，可以得到一个正确但冗长的答案、一个正确而简洁的答案，以及一个看似合理但存在错误的答案。

此时不仅可以学习什么答案是正确的，也可以学习哪些答案更加符合任务需求。

**Prompt：解释 MoE 为什么能够降低计算开销**

**回答 A**

准确区分总参数量与激活参数量。

优先选择

**回答 B**

基本正确，但忽略路由与通信成本。

部分满足

**回答 C**

错误认为稀疏激活等于减少全部模型参数。

拒绝选择

**Preference：A ≻ B ≻ C**

可转换为成对偏好、排序或多维评价标签

### **核心知识点**

反馈数据形式需要覆盖以下几类：

| 数据形式                 | 数学表示                          | 典型用途         |
| -------------------- | ----------------------------- | ------------ |
| Demonstration        | \\((x,y^\*)\\)                | SFT          |
| Pairwise Preference  | \\((x,y^+,y^-)\\)             | RM、DPO       |
| Listwise Ranking     | \\((x,y_1,\ldots,y_k,\rho)\\) | 排序学习         |
| Pointwise Feedback   | \\((x,y,r)\\)                 | 标量奖励、KTO 类数据 |
| Process Feedback     | \\((x,y\_{1:t},r_t)\\)        | 过程奖励         |
| Critique             | \\((x,y,c)\\)                 | 生成式反馈        |
| Environment Feedback | \\((\tau,r)\\)                | Agentic RL   |

在此基础上引入 Human Feedback、AI Feedback、Constitutional AI、合成偏好数据等技术。

这些内容的重点不是数据采集工程，而是不同反馈形式如何表达优化目标。数据清洗、数据配比和生成流水线留给第 5 章。

### **统一数学基础：Bradley–Terry**

设输入为 \\(x\\)，两个候选回答为 \\(y_i\\) 和 \\(y_j\\)，潜在效用为 \\(u\\)。

\\[ P(y_i\succ y_j\mid x) = \frac{\exp u(x,y_i)} {\exp u(x,y_i)+\exp u(x,y_j)} \\]

可以进一步写为：

\\[ P(y_i\succ y_j\mid x) = \sigma\left(u(x,y_i)-u(x,y_j)\right) \\]

用神经网络 \\(r\_\phi(x,y)\\) 对未知效用进行近似，就可以构造经典的偏好建模损失：

\\[ \mathcal L\_{\mathrm{RM}} = -\mathbb E\_{\mathcal D} \log\sigma \left( r\_\phi(x,y^+)-r\_\phi(x,y^-) \right) \\]

这一公式是整个 3.4 的数学起点，后面的显式 Reward Model 和隐式 DPO Reward 都从这里建立联系。

还需要说明 Bradley–Terry 的局限：偏好可能存在分歧、非传递性与上下文依赖，模型学习的是潜在相对效用，而不是唯一客观的绝对分数。

## **第二节：奖励模型与生成式反馈**

**核心问题：如何将人类或 AI 提供的离散评价，转化为可泛化、可计算的奖励函数？**

这一节应该是全文的第一个技术重点。

### **写作逻辑**

不要再将 ORM、PRM、Scalar RM、Generative RM 当作一组完全平行、互斥的算法。

应该首先建立两个独立分类维度：

- **奖励粒度**：评价完整输出，还是评价中间步骤或轨迹。
- **模型表达形式**：输出一个判别分数，还是生成评价过程及判断结果。

奖励模型的二维分类ORM 与 PRM 描述监督粒度；Scalar 与 Generative 描述奖励的模型表达方式。

### **Scalar Reward Model**

介绍传统 Reward Model 的 Transformer Backbone、Scalar Head、EOS 位置的序列表示、Pairwise Ranking Loss。

\\[ r\_\phi(x,y)=w^\top h\_{\mathrm{last}}+b \\]

这里使用最后有效位置表示只是常见实现之一，并非奖励模型必须采用的结构。

重点解释 Reward Model 训练与 Reward Model 推理是两个不同的计算过程。

### **Outcome Reward 与 Process Reward**

以一个四步推理任务作为统一案例。

示意分数，非实测结果。Outcome Reward 关注最终答案；Process Reward 可以发现中间步骤的质量差异。

数学上分别表示为：

\\[ r\_{\mathrm{out}}=R(x,y) \\]

\\[ \mathbf r\_{\mathrm{proc}} = (r_1,r_2,\ldots,r_T) \\]

重点讨论：

过程反馈具有更细粒度的监督信号，但并不天然比结果反馈更有效。它需要步骤划分、过程标注、奖励聚合，也可能不合理地惩罚有效探索或自我纠错。

这里仅讨论奖励信号的构建，不提前展开 Advantage 和 Credit Assignment 的详细推导。

### **Generative Reward Model 与 Reasoning Reward Model**

这一部分是原稿最需要新增的内容。

传统 Scalar RM 可以看作学习：

\\[ r\_\phi(x,y)\in\mathbb R \\]

而生成式奖励模型可以建模：

\\[ p\_\phi(c,v\mid x,y,\mathcal C) \\]

其中 \\(c\\) 是生成的评价过程，\\(v\\) 是评价结果，\\(\mathcal C\\) 是评价准则或上下文。

再通过映射函数得到可供优化使用的奖励：

\\[ r=g(c,v) \\]

需要讲清楚 LLM-as-a-Judge、Generative Reward Model 和 Reasoning Reward Model 之间的联系与差异：Judge 是一种评判角色，不一定经过专门的奖励模型训练；生成式奖励模型强调生成评价；Reasoning Reward Model 则进一步利用推理过程提高评判能力。

系统侧重点是单次 Forward 与自回归 Decode 的成本差异。

## **第三节：可验证奖励与奖励设计**

**核心问题：什么时候需要学习一个奖励模型，什么时候可以直接计算奖励？**

这是连接 3.4 与后续 RLVR、Reasoning RL、Agentic RL 最重要的一节。

### **写作逻辑**

按照奖励来源建立统一分类，而不是只按照论文或算法名称介绍。

**候选响应 / 执行轨迹**

**Learned Reward**

学习得到的奖励

Scalar RM

Generative RM

LLM Judge

**Verifiable Reward**

可验证的奖励

数学答案验证

代码执行与测试

格式及约束检查

**Rubric Reward**

结构化评价标准

多维评价

任务特定准则

部分条件验证

**Environment Reward**

环境反馈

任务完成状态

工具执行结果

交互与资源成本

**Reward Aggregation**

标量、多维奖励或约束条件

四类奖励来源可以交叉或组合，不是严格互斥的分类。

### **可验证奖励 Verifiable Reward**

定义：

\\[ r\_{\mathrm{verify}}(x,y) = \mathbb I[\operatorname{Verify}(x,y)] \\]

其中 Verify 可以是数学答案检查、编译执行、单元测试、数据库查询结果验证等。

需要明确：

**Verifiable Reward 是奖励机制，RLVR 是利用可验证奖励开展强化学习的训练范式，GRPO 是一种策略优化算法。**

三者不能混为一谈。

### **Rubric-based Reward 与多维奖励**

建议通过一个代码生成任务贯穿讲解。

| 评价维度  | 奖励来源             | 反馈类型 |
| ----- | ---------------- | ---- |
| 功能正确性 | 单元测试             | 可验证  |
| 指令遵循  | 规则检查或 Judge      | 混合   |
| 代码质量  | LLM Judge        | 学习型  |
| 执行效率  | Runtime Profiler | 可测量  |
| 安全性   | 检查工具与 Judge      | 混合   |
| 资源开销  | 时间、Token、内存统计    | 可测量  |

统一数学表达：

\\[ \mathbf r(x,y) = [r_1,r_2,\ldots,r_m] \\]

一种简单的奖励聚合方式是：

\\[ R(x,y)=\sum\_{k=1}^{m}w_k r_k(x,y) \\]

但需要进一步说明，某些硬约束不应当通过其他指标的高分来补偿。例如代码存在严重安全问题时，不能仅因为运行速度快就获得高综合奖励。

由此自然引入 Multi-objective Reward、约束式奖励设计、动态评价准则。

### **环境反馈**

本节只需要介绍环境如何返回奖励，以及为什么奖励从单个 Response 扩展到完整 Trajectory。

\\[ \tau=(s_0,a_0,s_1,a_1,\ldots,s_T) \\]

\\[ R\_{\mathrm{env}}=R(\tau) \\]

具体的长轨迹学习、工具交互、延迟奖励及任务级 Credit Assignment，留到 3.8 Agentic RL 展开。

## **第四节：直接偏好优化**

**核心问题：能否不单独训练一个 Reward Model，也不执行在线强化学习，就直接利用偏好数据优化大模型？**

这是全文第二个需要重点推导的技术部分。

### **写作逻辑**

应该将 DPO 与经典 Reward Model 放在同一个数学框架内，而不是介绍两个互不相关的算法。

**统一偏好数据**

\\(\mathcal D=\\{(x,y^+,y^-)\\}\\)

**显式奖励路径**

训练 Reward Model

\\(r\_\phi(x,y)\\)

在线候选生成

奖励计算与 RL 更新

**隐式奖励路径**

Policy / Reference

\\(\pi\_\theta,\pi\_{\rm ref}\\)

计算隐式奖励差

直接偏好优化 Loss

**优化后的 Policy Model**

两种路径具有相关的优化目标，但数据流和计算流程不同。

### **DPO 的统一数学推导**

第一步，给出 KL 正则化的策略优化目标：

\\[ \max\_\pi \mathbb E\_{y\sim\pi(\cdot|x)} [r(x,y)] - \beta D\_{\mathrm{KL}} (\pi\Vert\pi\_{\mathrm{ref}}) \\]

第二步，在固定 \\(x\\)、参考策略具有相应支持集等条件下，推导最优策略形式：

\\[ \pi^\*(y|x)= \frac{1}{Z(x)} \pi\_{\mathrm{ref}}(y|x) \exp\left(\frac{r(x,y)}{\beta}\right) \\]

第三步，反解奖励：

\\[ r(x,y)= \beta\log \frac{\pi^\*(y|x)} {\pi\_{\mathrm{ref}}(y|x)} + \beta\log Z(x) \\]

第四步，代入 Bradley–Terry 偏好模型。由于两个候选答案使用同一个 Prompt，归一化项在奖励差中抵消。

定义：

\\[ \Delta\_\theta(x,y)= \log\frac{\pi\_\theta(y|x)} {\pi\_{\mathrm{ref}}(y|x)} \\]

最终得到：

\\[ \boxed{ \begin{aligned} \mathcal L\_{\mathrm{DPO}} =-\mathbb E\_{\mathcal D} \log\sigma\Big( \beta[ &\Delta\_\theta(x,y^+)\\\ -&\Delta\_\theta(x,y^-)] \Big) \end{aligned}} \\]

通过这条推导，读者能够理解 DPO 为什么不需要独立的 Reward Model，以及它为什么能够利用固定的离线偏好数据进行训练。

还必须补充序列概率与 Token 概率之间的关系：

\\[ \log\pi\_\theta(y|x) = \sum\_{t=1}^{|y|} \log\pi\_\theta(y_t|x,y\_{\<t}) \\]

这就自然引出长度偏差、Loss Masking 和 Length Normalization，而不需要突然引入新的数学体系。

### **DPO 数值交互案例**

固定 Reference 的序列 Log Probability：Chosen = -15，Rejected = -14

Policy：Chosen Log Probability

## **-12.0**

Policy：Rejected Log Probability

## **-16.0**

β 系数

0.20

Chosen 隐式奖励

# **0.600**

Rejected 隐式奖励

# **-0.400**

模型预测的偏好概率

73.1%

DPO Loss

# **0.3133**

重置参数

这个案例可以直接转化为教材中的数值推导：让读者看到 DPO 优化的是相对于参考策略的概率差，而不只是单纯增加 Chosen 的绝对概率。

### **DPO 的后续演进**

IPO、KTO、SimPO 不需要各写一篇小论文，而应该围绕 DPO 存在的问题来组织。

| 方法         | 核心动机             | 数据形式                    | Reference |
| ---------- | ---------------- | ----------------------- | --------- |
| DPO        | 将偏好转化为直接优化目标     | 偏好对                     | 需要        |
| IPO        | 缓解特定条件下的偏好过拟合    | 偏好对                     | 需要        |
| KTO        | 不要求严格成对的数据       | desirable / undesirable | 通常需要      |
| SimPO      | 长度归一化与简化参考计算     | 偏好对                     | 不需要       |
| Online DPO | 缓解静态数据与当前策略的分布差异 | 动态生成偏好对                 | 视实现而定     |

最后建立离线与在线偏好学习的关系：经典 DPO 可以在静态数据集上训练，但也可以通过迭代生成候选、重新评判、更新偏好对，形成 Online DPO 或 Iterative Preference Learning。

这又为后面的 Rollout-based Reinforcement Learning 提供自然过渡。

## **第五节：反馈可靠性与系统开销**

**核心问题：更复杂的奖励机制是否一定能够带来更好的训练效果？其额外计算成本是否值得？**

这是本书与普通大模型算法教材产生差异的关键部分。

### **奖励模型的可靠性**

重点讨论 Reward Model Accuracy、Reward Calibration、Length Bias、Position Bias、Reward Hacking、Reward Distribution Shift。

代理奖励分数

真实任务质量

增加图例，Reward Overoptimization 的概念示意，非真实实验曲线。奖励分数增加并不保证真实任务质量持续提高。

奖励模型自身的准确率不能完全代表它作为训练目标的有效性。RewardBench 2 等评测也在尝试通过更有挑战性的多技能数据提高奖励模型评估的区分度。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



这一小节需要特别强调独立评估：训练使用的 Reward Model 与最终效果评估最好不要完全依赖同一个判断模型和同一批数据。

### **奖励计算工作负载**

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

# **六、贯穿模型与系统仿真设计**

这一节不建议使用真实模型未经验证的训练效果作为案例。建议使用统一、可复现的计算工作负载，分析不同奖励机制的资源消耗。

## **6.1 统一参考模型**

| 模型配置          | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
| ------------- | ---------------- | ------------------- |
| 总参数量          | 50B              | 500B                |
| 激活参数量         | 50B              | 40B                 |
| BF16 权重存储     | 100 GB           | 1,000 GB            |
| Prompt 长度     | 512              | 512                 |
| Response 长度   | 2,048            | 2,048               |
| Prompt 数量     | 64               | 64                  |
| 每个 Prompt 候选数 | 8                | 8                   |

以上权重存储仅计算 BF16 模型参数，不包含梯度、优化器、KV Cache 和其他运行时内存。工作负载长度为本节建议的仿真参数，并非真实模型测量结果。

## **6.2 候选生成与奖励计算仿真**

## **奖励计算工作负载仿真器**

Prompt 数量

Prompt 长度（Token）

每个 Prompt 的候选数

8

Response 长度

2,048 Token

Generative Judge 评价长度

512 Token

候选 Response 总数

# **512**

Policy 生成 Token

# **1,048,576**

不同奖励计算方式的 Token 工作量

Scalar Reward Model

1,310,720

仅 Forward

Generative Reward Model

1,572,864

Prefill + Decode

Generative RM 额外生成 Token

# **262,144**

相较 Scalar RM 的额外逻辑 Token 数：20.0%

假设每条候选回答独立评分，忽略额外评价模板 Token、Prefix Cache、批处理及 Padding。Token 数不等同于 FLOPs 或执行时间。恢复参考工作负载

默认配置下，Policy 需要生成约 105 万个 Token。如果使用平均生成 512 Token 的 Generative Reward Model，奖励系统还需要额外生成约 26 万个 Token。

虽然逻辑 Token 总量仅增加 20%，但由于 Decode 和普通 Forward 在计算并行度、访存及 KV Cache 等方面存在差异，奖励计算时间不一定只增加 20%。

这个问题正是 LLMSys 应该着重讨论的。

## **6.3 对比不同偏好学习方案**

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

这种算法与系统协同优化，比单独介绍某个 DPO 变体更符合本书定位。

建议本节仿真最终输出五类指标：候选生成 Token、奖励 Forward Token、奖励 Decode Token、额外模型权重驻留、单位有效反馈的计算成本。至于具体 GPU 时间和通信量，则必须结合奖励模型规格、集群配置与推理吞吐率确定，不在本节编造固定数值。


# **八、Reference 资料规划**

原来的 reference 存在同一本教材、同一篇博客在不同小节重复引用的问题。新版建议建立少量核心参考资料，再针对每一种技术补充原始论文。

## **8.1 经典理论与核心算法**

| 年份   | 参考资料                                                                                                      | 写作重点                  |
| ---- | --------------------------------------------------------------------------------------------------------- | --------------------- |
| 1952 | [Bradley–Terry Model](https://doi.org/10.1093/biomet/39.3-4.324?utm_source=chatgpt.com)                   | 成对偏好概率                |
| 2021 | [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168?utm_source=chatgpt.com) | 结果验证与候选排序             |
| 2022 | [InstructGPT](https://arxiv.org/abs/2203.02155?utm_source=chatgpt.com)                                    | 经典奖励模型                |
| 2022 | [Constitutional AI](https://arxiv.org/abs/2212.08073?utm_source=chatgpt.com)                              | AI Feedback           |
| 2023 | [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050?utm_source=chatgpt.com)                      | Process Reward        |
| 2023 | [Direct Preference Optimization](https://arxiv.org/abs/2305.18290?utm_source=chatgpt.com)                 | 隐式奖励的数学推导             |
| 2023 | [IPO](https://arxiv.org/abs/2310.12036?utm_source=chatgpt.com)                                            | 偏好优化与过拟合              |
| 2024 | [KTO](https://arxiv.org/abs/2402.01306?utm_source=chatgpt.com)                                            | 非成对偏好反馈               |
| 2024 | [SimPO](https://arxiv.org/abs/2405.14734?utm_source=chatgpt.com)                                          | 长度归一化与 Reference-free |

## **8.2 必须新增的现代技术资料**

| 年份   | 参考资料                                                                                                  | 写作重点                   |
| ---- | ----------------------------------------------------------------------------------------------------- | ---------------------- |
| 2025 | [RM-R1: Reward Modeling as Reasoning](https://arxiv.org/abs/2505.02387?utm_source=chatgpt.com)        | Reasoning Reward Model |
| 2025 | [Rubrics as Rewards](https://arxiv.org/abs/2507.17746?utm_source=chatgpt.com)                         | 开放任务的结构化奖励             |
| 2025 | [RewardBench 2](https://arxiv.org/abs/2506.01937?utm_source=chatgpt.com)                              | 奖励模型可靠性                |
| 2025 | [Olmo 3](https://allenai.org/blog/olmo3?utm_source=chatgpt.com)                                       | DPO 与 RLVR 的组合实践       |
| 2025 | [A Comprehensive Survey of Reward Models](https://arxiv.org/abs/2504.12328?utm_source=chatgpt.com)    | 奖励模型分类体系               |
| 2026 | [Step-wise Rubric Rewards for LLM Reasoning](https://arxiv.org/abs/2605.17291?utm_source=chatgpt.com) | 步骤级评价与奖励               |
| 2026 | [EvoRubrics](https://arxiv.org/abs/2606.23038?utm_source=chatgpt.com)                                 | 动态评价准则探索               |

其中 2026 年部分研究应作为发展方向的代表案例，不应当直接定义为已经成熟的产业标准方案。

## **8.3 教材与工程资料**

| 资料                                                                                                                    | 用途               |
| --------------------------------------------------------------------------------------------------------------------- | ---------------- |
| [RLHF and Post-Training Book](https://rlhfbook.com/?utm_source=chatgpt.com)                                           | 统一数学体系           |
| [Hugging Face TRL Reward Trainer](https://huggingface.co/docs/trl/reward_trainer?utm_source=chatgpt.com)              | 奖励模型训练           |
| [Hugging Face TRL DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer?utm_source=chatgpt.com)                    | 成对偏好数据与 Loss     |
| [NVIDIA NeMo RL Environments](https://docs.nvidia.com/nemo/rl/latest/guides/environments.html?utm_source=chatgpt.com) | Verifier、环境及奖励接口 |

这些资料已经足够支撑第一轮 reference 的结构设计。正式撰写前，仍需对入选论文进行逐篇精读、核对数学公式和实验设置，不应仅依据摘要写作。

# **九、与其他章节的边界**

| 关联章节           | 本节讲解              | 关联章节深入讲解                       |
| -------------- | ----------------- | ------------------------------ |
| 3.1 后训练与学习范式   | 反馈如何成为优化目标        | 后训练整体流程                        |
| 3.2 监督微调       | 偏好与监督信号的区别        | Token-level SFT Loss           |
| 3.3 参数高效微调     | DPO / RM 可结合 PEFT | 参数更新与显存优化                      |
| 3.5 强化学习基础     | Reward 的定义与来源     | MDP、Return、Value、Advantage、GAE |
| 3.6 大模型 RL 算法  | Reward 如何输入优化器    | PPO、GRPO 等策略优化算法               |
| 3.7 RL 稳定性与探索  | Reward 失真与偏差      | 策略坍缩、探索及训练稳定性                  |
| 3.8 Agentic RL | 环境与轨迹反馈           | 长轨迹、交互和 Credit Assignment      |
| 5.4 后训练数据      | 反馈数据的数学形式         | 数据生产与质量控制                      |
| 5.5 模型评测       | Reward Model 可靠性  | 系统化模型评测                        |
| 13.6 奖励计算与轨迹管理 | 奖励计算负载建模          | Reward Worker、调度、轨迹存储          |

# **十、最终确认的 PLAN**

建议最终将 3.4 的目录确定为以下结构：

# 3.4 偏好学习与奖励建模

**大纲范围**　人类偏好与 AI 反馈、Bradley–Terry 偏好建模；显式奖励与隐式奖励；Scalar Reward Model、Outcome Reward Model、Process Reward Model、Generative Reward Model、Reasoning Reward Model；可验证奖励、Rubric-based Reward、多维奖励与环境反馈；DPO、IPO、KTO、SimPO、在线与离线偏好学习；奖励可靠性及反馈计算成本。

**核心技术问题**　如何将人类偏好、AI 评价、任务正确性与环境反馈转化为可计算、可泛化的优化目标，并在反馈可靠性与系统计算成本之间建立平衡。

**贯穿模型写作切入点**　针对 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，固定 Prompt、候选数量及输出长度，构建成对偏好、过程标注和任务验证结果。比较 Scalar Reward Model、Generative Reward Model、Verifier 和 DPO 的候选生成、奖励计算、模型权重驻留与训练成本。

## 从监督学习到偏好学习

- Demonstration、Preference、Ranking、Critique 与 Environment Feedback。
- Human Feedback、AI Feedback、Constitutional AI 与合成偏好。
- Bradley–Terry 模型及偏好概率的数学推导。
- 潜在效用、相对奖励与偏好建模局限。

## 奖励模型与生成式反馈

- Scalar Reward Model 的结构、训练与推理。
- Outcome Reward 与 Process Reward 的监督粒度。
- Discriminative Reward Model 与 Generative Reward Model。
- LLM-as-a-Judge、Reasoning Reward Model 与结构化评价。
- 从单次 Forward 到自回归奖励推理的计算变化。

## 可验证奖励与奖励设计

- Learned Reward 与 Verifiable Reward。
- 数学验证、代码执行、规则检查与任务验证。
- Rubric-based Reward 与多维奖励。
- 奖励聚合、硬约束及动态奖励准则。
- Environment Reward 与 Trajectory-level Feedback。

## 直接偏好优化

- KL 正则化目标、显式奖励与隐式奖励。
- Bradley–Terry 到 DPO 的统一数学推导。
- 序列 Log Probability、Reference Model 与长度偏差。
- IPO、KTO、SimPO 的技术动机及差异。
- Offline DPO、Iterative Preference Learning 与 Online DPO。

## 反馈可靠性与系统开销

- Reward Calibration、Reward Bias 与 Distribution Shift。
- Reward Hacking 与 Reward Overoptimization。
- 奖励模型的独立评价与反馈可靠性。
- Candidate Generation、Reward Forward、Reward Decode 与外部验证开销。
- LLMSys-50B Dense / LLMSys-500B-A40 MoE 统一工作负载仿真。

**以反馈信号和优化目标为中心讲解大模型如何学习**。
