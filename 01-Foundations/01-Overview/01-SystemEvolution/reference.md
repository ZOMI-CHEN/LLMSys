<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.1 大模型发展与计算范式

**大纲范围**　模型架构演进：Transformer、MoE、多模态、Loop Transformer；学习与推理范式：Pretraining、Post-training、Reasoning Model；应用演进：Agent、Physical AI、RSI

**贯穿模型写作切入点**　画出相同生成任务在两类模型中的每 token 计算、总参数驻留和系统调用；再标出推理搜索及工具回路增加的负载。

## Transformer 与 MoE

- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **技术博客** [Hugging Face: Mixture of Experts Explained](<https://huggingface.co/blog/moe>) — 图解稀疏专家、路由器、负载均衡和只激活部分参数仍需保存所有权重的原因。
- **论文** [Attention Is All You Need](<https://arxiv.org/abs/1706.03762>) — 原始论文。读模型架构和复杂度表，追踪 attention、FFN 与残差路径。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

## Reasoning Model 与推理时计算

- **在线教材** [Nathan Lambert: Reinforcement Learning from Human Feedback](<https://rlhfbook.com/>) — 用奖励模型、约束优化、数据和评估各章组织后训练脉络，可对照相关推导。
- **课程讲义** [Stanford MS&E 319, Lecture 10: Speculative Decoding and Efficient Inference](<https://web.stanford.edu/class/msande319/lectures/lecture-10-slides-animated.pdf>) — 沿草稿、验证和接受概率的示意图理解收益，结合每步实际时间估算加速。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。
- **论文** [Scaling LLM Test-Time Compute Optimally Can Be More Effective than Scaling Model Parameters](<https://arxiv.org/abs/2408.03314>) — 原始论文。对照 verifier 搜索和响应修订，观察随题目难度变化的 compute allocation。

## 多模态与 Physical AI

- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和语言模型的交互说明图文任务和推理开销。
- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言主干与连续动作输出。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。
- **论文** [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](<https://arxiv.org/abs/2307.15818>) — 原始论文。看动作序列化、联合训练和迁移实验。

## Agent

- **课程讲义** [Stanford CS224N, Lecture 10: RAG and Agents](<https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture10-rag-agents.pdf>) — 参考检索、grounding 和工具链的图示，区分 RAG 流程与 agent 回路。
- **课程** [UC Berkeley LLM Agents MOOC](<https://llmagents-learning.org/f24>) — 按 agent 基础、规划、工具、记忆、评测选择讲次，结合公开讲座与作业。
- **技术博客** [Building Effective Agents](<https://www.anthropic.com/research/building-effective-agents>) — 工程文章。对照 prompt chaining、routing、orchestrator–workers 与自主 agent 的代价。
- **论文** [Towards a Science of Scaling Agent Systems](<https://arxiv.org/abs/2512.08296>) — 原始论文。比较等预算下不同拓扑，检查任务结构、协调开销与错误放大的关系。
