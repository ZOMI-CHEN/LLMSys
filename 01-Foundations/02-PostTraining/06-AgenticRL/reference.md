<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.6 Agentic RL 与长轨迹学习

## 内容与阅读顺序

Agent 把分页区间的右端点加一后，原用例通过，新用例却报告相邻两页出现重复记录。分支 A 回头查调用方的区间约定，分支 B 立即提交。这条日志已经改变了下一步的上下文，却还没有给出最终分数。如果 A 最终成功，前面那次看似失败的试探应得到多少信用？

- 从单次回答到多轮环境交互
- 一条 Agent 轨迹的训练表示
- 跨轮信用分配与轨迹更新
- 长轨迹的 Prefill、等待与异步成本
- 总结与思考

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

## 配图与复算

[分页执行记录](images/execution.svg)按 [Agent Lightning 图 2](https://arxiv.org/html/2508.03680v1#S3.F2) 的转移接口独立绘制。StarPO 图 2 用于区分环境交互和批量更新。

## 正文配图与复算入口

[局部信用实验](images/agent.html#credit) 与 [长轨迹成本实验](images/agent.html#cost) 由 [Python 算例](images/verify_agent.py) 独立复算。生成计算采用整数规模近似，完整权重和缓存按 model-spec.md V1.2 计算。

以下原图仅作本节教学分析与评论引文，未裁剪或改编，版权归相应权利人。未取得单独的再授权。

- Feng 等，GiGPO v3 图 3，[原图](https://arxiv.org/html/2505.10978v3/anchor_state.png)，对应 paper-anchor_state.png。
- Wang 等，RAGEN v2 图 2，[原图](https://arxiv.org/html/2504.20073v2/starpo.png)，对应 paper-starpo.png。表 1、表 2 数据按环境转录。
- Xia 等，Agent0 v2 图 2，[原图](https://arxiv.org/html/2511.16043v2/method.png)，对应 paper-method.png。
