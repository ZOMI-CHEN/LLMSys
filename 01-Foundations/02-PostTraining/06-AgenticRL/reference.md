<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.6 Agentic RL 与长轨迹学习

## 分节原理与图文衔接

以[历史参考稿](https://github.com/ZOMI-CHEN/LLMSys/blob/af087da8118cb1d40cb230b14d765bc01ead16c0/01-Foundations/02-PostTraining/08-AgenticRL/reference.md)的九图为线索。以下按正文出现顺序列图，括号中保留原始出处的编号。分页分叉和概率均为教学构造，论文读数另列来源。

### 1. 从单次生成到环境交互

先说明半开区间的索引 10 被取了两次，再对照 32K 单次输出和累计 4K 多轮输出。图 1 [交互闭环](images/loop.png)（旧图 1–3）左栏解释何时获得外部反馈，右栏沿调度和日志回传区分三个角色。

图后引入 POMDP。$s_t$ 包含文件树与测试状态，观测只暴露一部分。用 $a_t\sim\pi_\theta(\cdot\mid h_t)$ 和 $h_{t+1}=(h_t,a_t,o_{t+1})$ 解释同一策略为何改变下一步动作，再转向历史如何落盘。

### 2. 多轮 Rollout 与训练样本

图 2 [按调用拆分](images/execution.png)（旧图 4）放在轨迹表和三次调用之后。读两根跨调用箭头，再用调用 ③ 填写样本字段。输入位置掩码全为零，输出中仅采样位置取 1。区分终止、截断和仍在运行。

图 3 [训练表示对照](images/lightning.jpg)（微软技术文章图 2）接在样本重放说明后。按 (a) 单步、(b) 拼接、(c) 独立转移阅读，再引出动作表示。文本和离散坐标用条件对数概率求和。GiGPO 附录 E.3 表 3 给出视觉输入实例，VLA 动作块与扩散路径需按各自分布处理。

### 3. 环境奖励与跨轮信用分配

图 4 [两处分叉](images/branch.png)（旧图 5）接在 $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k$ 和 $G_t-V(h_t)$ 之后。图后先比较初始快照下两种首轮动作，再比较重复日志处的四次续跑。前者不能从后者推断。

图 5 [WebShop 锚点](images/paper-anchor_state.png)（GiGPO 图 3）接在状态匹配条件之后。追踪两条轨迹的三次访问，读公式（3）、（5）至（8）的两级中心化和 $\hat A=A^E+\omega A^S$。表 5 在 WebShop 上的三个权重 0、0.8、1.4 对应成功率 56.6%、68.3%、56.3%。随后用独立的绕路实验改变折扣、成本和权重。

### 4. 长轨迹策略更新与长度归一化

图 6 [优势广播](images/broadcast.png)（旧图 6）接在分页第二轮局部项之后。沿绿色列从 $+1$ 读到 8 个动作位置，接逐 Token 比率 $\rho=\exp(\log\pi_\theta-\log\pi_b)$ 和裁剪损失。表中整轮权重还要除以有效长度 $n_{it}$ 才是单位置系数。

先算轨迹等权、轮次等权、Token 等权的分母，再用 A3 加倍检查差异。图 7 [StarPO](images/paper-starpo.png)（RAGEN 图 2）放在共享首轮梯度复算之后，左读动作与返回，右读入批与更新。图后讨论失败早停及调用代价。手算归约只用于比较目标函数。

### 5. 自博弈、课程与环境扩展

图 8 [分页课程](images/curriculum.png)（旧图 7）放在边界输入与环境变化的对比之后。由隐藏验收回到选题，用独立同分布假设推出 $1-p^B-(1-p)^B$，再以 Absolute Zero 解释如何验证生成的问题。

图 9 [Agent0](images/paper-method.png)（论文图 2）接在出题和解题角色之后。上半部读执行反馈对课程的影响，下半部读筛题与执行者训练。图后以表 1 七项均分说明比较范围，指出一致性验证的局限。

### 6. 长轨迹的计算、缓存与异步成本

旧图 9 由正文表和成本实验承接。累计输入为 $HP+H(H-1)(g+o)/2$，理想复用为 $P+(H-1)o$。按[模型规格](../../../model-spec.md)分别核算 $2P_{\rm active}N$、BF16 总权重、Dense 的 $65536S+206045184$ 与 MoE 的 $58368S$ 字节。区分 $S=31744$ 与处理完末次观测的 $32768$。

图 10 [慢测试时间线](images/async.png)（旧图 8）放在并发分批等待之后。由 v7 样本在 v8 返回引出版本差和行为概率。再读 [AReaL 图 3](https://arxiv.org/html/2505.24298v5#S4.F3) 的蓝叉，说明语言推理生成中的缓存重算和分段记录。

## REFERENCE 资料与阅读定位

- **原始论文** [Luo 等，Agent Lightning: Train ANY AI Agents with Reinforcement Learning（2025，arXiv:2508.03680v1）](<https://arxiv.org/html/2508.03680v1>) — LightningRL 的转移分解、两级回报与「More sophisticated credit assignment」。定位轨迹转移抽象、层次信用分配及训练–执行解耦，区分 Agent 运行接口和 RL 优化单位。

- **原始论文** [Feng 等，Group-in-Group Policy Optimization for LLM Agent Training（2025，arXiv:2505.10978v3）](<https://arxiv.org/html/2505.10978v3>) — 区分轨迹组与同状态动作组的信用分配。

- **原始论文** [Wang 等，RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning（2025，arXiv:2504.20073v2）](<https://arxiv.org/html/2504.20073v2>) — §4.2、§4.4 的多轮稳定性和奖励实验。查多轮环境、轨迹反馈和训练退化实验，区分单次生成与反复环境反馈下的策略行为。

- **原始论文** [Zhao 等，Absolute Zero: Reinforced Self-play Reasoning with Zero Data（2025，arXiv:2505.03335v3）](<https://arxiv.org/html/2505.03335v3>) — 区分任务提出、求解与验证。

- **原始论文** [Xia 等，Agent0: Unleashing Self-Evolving Agents from Zero Data via Tool-Integrated Reasoning（2025，arXiv:2511.16043v2）](<https://arxiv.org/html/2511.16043v2>) — 追踪任务生成与工具推理的共同演化。

- **原始论文** [Fu 等，AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning（arXiv:2505.24298v5）](<https://arxiv.org/html/2505.24298v5>) — 检查异步采样的版本差和更新约束。

### 延伸阅读

- **工程文章** [Anthropic，Effective harnesses for long-running agents（2025）](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 检查跨会话任务状态与进度记录。

- **官方文档** [NVIDIA，Environments for GRPO Training（NeMo RL）](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 追踪环境返回的观察、奖励和终止信号。

- **官方文档** [AReaL，Agentic Reinforcement Learning](<https://areal-ai.io/docs/en/tutorial/agentic_rl.html>) — 核对多轮交互如何接入训练接口。

- **原始论文** [Huo 等，Learning from Environmental Feedback: Credit Assignment across Multiple Timescales for Agentic Reinforcement Learning（2026，arXiv:2608.08255）](<https://arxiv.org/abs/2608.08255>) — 追踪环境反馈如何分配到动作。

- **原始论文** [Zheng 等，PGPO: Potential-Guided Policy Optimization for Multi-Turn Agentic Tasks（2026，arXiv:2609.02236）](<https://arxiv.org/abs/2609.02236>) — 分析势函数差值形成的过程信号。

- **原始论文** [Wang 等，T²PO: Uncertainty-Guided Exploration Control for Stable Multi-Turn Agentic Reinforcement Learning（ICML 2026，PMLR 306:125626–125650）](<https://proceedings.mlr.press/v306/wang26ah.html>) — 比较不同不确定性下的探索强度。

- **开源源码** [verl，fully_async.md](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 核对异步队列与采样策略版本的管理。

- **原始论文** [Liu 等，Understanding R1-Zero-Like Training（arXiv:2503.20783）](<https://arxiv.org/abs/2503.20783>) — 对照单轮训练中的长度偏差与多轮轨迹长度。

- **原始论文** [Feng 等，AGILE: A Novel Reinforcement Learning Framework of LLM Agents（2024）（arXiv:2405.14751）](<https://arxiv.org/html/2405.14751>) — 查看附录 B.4 的环境观测与代理奖励设计。

## 正文配图与复算入口

[局部信用实验](images/agent.html#credit) 与 [长轨迹成本实验](images/agent.html#cost) 由 [Python 算例](images/verify_agent.py) 独立复算。生成计算采用整数规模近似，权重按整数规模估算，缓存按 model-spec.md 计算。

以下原图仅作本节教学分析与评论引文，未裁剪或改编，版权归相应权利人。未取得单独的再授权。

- Feng 等，GiGPO v3 图 3，[原图](https://arxiv.org/html/2505.10978v3/anchor_state.png)，对应 paper-anchor_state.png。
- Wang 等，RAGEN v2 图 2，[原图](https://arxiv.org/html/2504.20073v2/starpo.png)，对应 paper-starpo.png。
- Xia 等，Agent0 v2 图 2，[原图](https://arxiv.org/html/2511.16043v2/method.png)，对应 paper-method.png。
- **技术文章** Luo 等，[Agent Lightning: Adding reinforcement learning to AI agents without code rewrites](https://www.microsoft.com/en-us/research/blog/agent-lightning-adding-reinforcement-learning-to-ai-agents-without-code-rewrites/)，Microsoft Research，2025-12-11，图 2 [原图](https://www.microsoft.com/en-us/research/wp-content/uploads/2025/12/figure-2-new-scaled.jpg)，对应 lightning.jpg。
