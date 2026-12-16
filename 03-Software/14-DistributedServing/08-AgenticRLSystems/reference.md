<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.8 Agentic RL 系统

**大纲范围**　真实任务与环境交互；多轮 Rollout、任务轨迹采集、反馈与验证；并行环境、异步执行、环境扩展与计算资源配比；Harnessed Agentic RL、轨迹回流与策略学习闭环

**贯穿模型写作切入点**　用受控环境把交互、轨迹、训练和任务验收拆开，计算工具与模型时延。

## Tool Use、Browser、Terminal 与 Coding Environment

- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **论文** [WebArena: A Realistic Web Environment for Building Autonomous Agents](<https://arxiv.org/abs/2307.13854>) — 原始论文。核对网页任务环境、功能验证和成功率。
- **官方资料** [Terminal-Bench benchmark](<https://www.tbench.ai/>) — 官方站点。查看任务定义、复现环境、版本与评分方式。
- **源码教程** [SkyRL](<https://github.com/NovaSky-AI/SkyRL>) — 官方实现。查 trainer、generation、rollout 环境接口与配置。

## Credit Assignment

- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **工程教程** [NeMo RL: Environments for GRPO Training](<https://docs.nvidia.com/nemo/rl/latest/guides/environments.html>) — 通过环境接口、任务验证与 rollout 日志理解 reward 和终止条件怎样进入策略更新。
- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **论文** [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](<https://arxiv.org/abs/2508.03680>) — 原始论文。定位解耦执行、轨迹分解和 credit assignment。

## 关联章节

- [2.10 Agentic RL 与长轨迹学习](../../../01-Foundations/02-PostTraining/10-AgenticRL/reference.md)
- [12.5 同步与异步强化学习](../../12-RLSystems/05-AsyncRL/reference.md)
- [12.6 奖励计算与轨迹管理](../../12-RLSystems/06-RewardTrajectories/reference.md)
- [14.6 Agent 计算环境](../06-AgentEnvironment/reference.md)
- [14.7 Agent 分布式计算](../07-DistributedAgents/reference.md)
