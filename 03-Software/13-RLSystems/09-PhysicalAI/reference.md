<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 13.9 多模态与物理 AI 后训练

**大纲范围**　VLM、Omni、Video RL、DiT/Flow Matching RL、World Model、VLA；多模态编码、时空数据组织、多模态生成与奖励；动作轨迹、Physics Simulation、Simulation Rollout、Real2Sim2Real；异构计算、仿真并行与训练闭环

**贯穿模型写作切入点**　分别列出视频帧 token、VLA rollout、模拟并行和真实硬件 VLA 推理端到端时间。

## Video RL、World Model 与 VLA

- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言Backbone与连续动作输出。
- **代码教程** [Hugging Face LeRobot: π₀](<https://huggingface.co/docs/lerobot/pi0>) — 对照策略配置、动作 chunk 和部署入口，复核 VLA 推理的时序。
- **论文** [Video-R1: Reinforcing Video Reasoning in MLLMs](<https://arxiv.org/abs/2503.21776>) — 原始论文。查视频奖励设计、时序敏感性和采样设置。
- **论文** [Mastering Diverse Domains through World Models](<https://arxiv.org/abs/2301.04104>) — 原始论文。看潜空间动力学、想象轨迹与策略学习。
- **论文** [π0: A Vision-Language-Action Flow Model](<https://arxiv.org/abs/2410.24164>) — 原始论文。读连续动作 flow、动作块和控制频率。

## Isaac Sim、Domain Randomization 与 Real2Sim2Real

- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言Backbone与连续动作输出。
- **代码教程** [Hugging Face LeRobot: π₀](<https://huggingface.co/docs/lerobot/pi0>) — 对照策略配置、动作 chunk 和部署入口，复核 VLA 推理的时序。
- **官方资料** [Isaac Lab documentation](<https://isaac-sim.github.io/IsaacLab/main/>) — 官方文档。查向量化模拟、域随机化和 RL 环境。
- **论文** [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](<https://arxiv.org/abs/1703.06907>) — 原始论文。记录随机化变量与真实域验证设置。
- **官方资料** [TRANSIC: Sim-to-Real Policy Transfer by Learning from Online Correction](<https://transic-robot.github.io/>) — 作者项目。对照模拟策略、真实校正数据及部署评估。
