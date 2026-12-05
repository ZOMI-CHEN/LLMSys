<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.9 多模态大模型

**大纲范围**　多模态理解：CLIP、ViT、Q-Former、VLM；统一建模：Multimodal Tokenizer、Native Multimodal Modeling；多模态生成：DiT、Flow Matching；Omni、Speech-to-Speech

**贯穿模型写作切入点**　分别核算视觉编码、图像 token、文本 decoder 与音频生成的时间和显存，标明可共享的推理资源。

## CLIP、ViT、Q-Former 与 VLM

- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和语言模型的交互说明图文任务和推理开销。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **论文** [Learning Transferable Visual Models From Natural Language Supervision](<https://arxiv.org/abs/2103.00020>) — 原始论文。看双编码器、对比目标和零样本分类。
- **论文** [An Image is Worth 16x16 Words](<https://arxiv.org/abs/2010.11929>) — 原始论文。用 patch 大小推导图像 token 数。
- **论文** [BLIP-2: Bootstrapping Language-Image Pre-training](<https://arxiv.org/abs/2301.12597>) — 原始论文。看 Q-Former 的查询 token 与冻结编码器。

## 统一 Tokenizer 与原生多模态

- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和语言模型的交互说明图文任务和推理开销。
- **论文** [Qwen2.5-Omni Technical Report](<https://arxiv.org/abs/2503.20215>) — 技术报告。定位 Thinker–Talker、交错编码与流式语音输出。
- **课程讲义** [UC Berkeley CS288, Lecture 14: Advanced Architectures](<https://cal-cs288.github.io/sp26/assets/slides/CS288_sp26_14_Advanced_Architectures.pdf>) — 从注意力变体与递推结构的计算和状态对比中组织架构演进。
- **论文** [Chameleon: Mixed-Modal Early-Fusion Foundation Models](<https://arxiv.org/abs/2405.09818>) — 技术报告。考察离散图像 tokenizer 及图文统一序列。

## DiT 与 Flow Matching

- **图文教程** [Meta: Flow Matching Guide and Code](<https://github.com/facebookresearch/flow_matching>) — 对照作者教程和采样代码看概率路径、向量场训练和 ODE 推理。
- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和语言模型的交互说明图文任务和推理开销。
- **论文** [Scalable Diffusion Models with Transformers](<https://arxiv.org/abs/2212.09748>) — 原始论文。看 latent patch、DiT block 与采样计算趋势。
- **论文** [Flow Matching for Generative Modeling](<https://arxiv.org/abs/2210.02747>) — 原始论文。读条件向量场目标和概率路径。

## Omni 与 Speech-to-Speech

- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和语言模型的交互说明图文任务和推理开销。
- **技术博客** [Qwen2.5-Omni: See, Hear, Talk, Write](<https://qwenlm.github.io/blog/qwen2.5-omni/>) — 读 Thinker–Talker 架构图、流式语音与混合输入输出，画出多模态请求时序。
- **代码教程** [Qwen2.5-Omni Official Examples](<https://github.com/QwenLM/Qwen2.5-Omni>) — 调阅音视频输入与分块流式输出的示例，区分各模态 encoder 和声码器。
- **论文** [Qwen2.5-Omni Technical Report](<https://arxiv.org/abs/2503.20215>) — 技术报告。定位 Thinker–Talker、交错编码与流式语音输出。
