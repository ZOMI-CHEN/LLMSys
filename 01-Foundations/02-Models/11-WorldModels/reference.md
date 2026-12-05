<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.11 世界模型与具身智能

**大纲范围**　世界模型：状态表征、World Dynamics、Action-conditioned Prediction；VLA：动作表示、Action Expert、Action Chunking；World-Action Model：预测式规划、动作生成与闭环决策

**贯穿模型写作切入点**　把视觉编码时间、语言模型计算、动作块采样和实际控制周期分别计时。

## World Model

- **工程教程** [DreamerV3 Author Project](<https://github.com/danijar/dreamerv3>) — 跟读作者的项目说明和配置，定位世界模型、想象轨迹和训练评估环境。
- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言主干与连续动作输出。
- **论文** [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](<https://arxiv.org/abs/2307.15818>) — 原始论文。看动作序列化、联合训练和迁移实验。
- **论文** [Mastering Diverse Domains through World Models](<https://arxiv.org/abs/2301.04104>) — 原始论文。看潜空间动力学、想象轨迹与策略学习。

## VLA、RT-2 与 OpenVLA

- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言主干与连续动作输出。
- **代码教程** [Hugging Face LeRobot: π₀](<https://huggingface.co/docs/lerobot/pi0>) — 对照策略配置、动作 chunk 和部署入口，复核 VLA 推理的时序。
- **技术博客** [Google DeepMind: RT-2 Translates Vision and Language into Action](<https://deepmind.google/blog/rt-2-new-model-translates-vision-and-language-into-action/>) — 用作者实例说明动作 token、网络知识迁移和真实控制评估。
- **论文** [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](<https://arxiv.org/abs/2307.15818>) — 原始论文。看动作序列化、联合训练和迁移实验。
- **论文** [OpenVLA](<https://arxiv.org/abs/2406.09246>) — 技术报告。核对多机器人数据、动作 tokenizer 和微调。

## π0 与 Action Chunking

- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言主干与连续动作输出。
- **代码教程** [Hugging Face LeRobot: π₀](<https://huggingface.co/docs/lerobot/pi0>) — 对照策略配置、动作 chunk 和部署入口，复核 VLA 推理的时序。
- **论文** [π0: A Vision-Language-Action Flow Model](<https://arxiv.org/abs/2410.24164>) — 原始论文。读连续动作 flow、动作块和控制频率。
- **论文** [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](<https://arxiv.org/abs/2304.13705>) — 原始论文。看 Action Chunking with Transformers 及时间集成。

## Sim-to-Real

- **官方资料** [Isaac Lab documentation](<https://isaac-sim.github.io/IsaacLab/main/>) — 官方文档。查向量化模拟、域随机化和 RL 环境。
- **官方资料** [TRANSIC: Sim-to-Real Policy Transfer by Learning from Online Correction](<https://transic-robot.github.io/>) — 作者项目。对照模拟策略、真实校正数据及部署评估。
- **技术博客** [Google DeepMind: RT-2 Translates Vision and Language into Action](<https://deepmind.google/blog/rt-2-new-model-translates-vision-and-language-into-action/>) — 用作者实例说明动作 token、网络知识迁移和真实控制评估。
- **论文** [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](<https://arxiv.org/abs/1703.06907>) — 原始论文。记录随机化变量与真实域验证设置。
