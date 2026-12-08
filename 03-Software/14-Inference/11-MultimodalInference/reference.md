<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 14.11 多模态大模型推理

**大纲范围**　VLM、Omni、Vision/Audio/Video Encoder；多模态 Token、Encoder Cache、跨模态计算、变长输入；Streaming Audio、Speech-to-Speech；多模态流式调度、Encoder 与 Backbone 解耦及异构执行

**贯穿模型写作切入点**　分别度量视觉 encoder、扩散或 flow steps、文本输出和首段音频延迟。

## VLM、Vision Encoder 与 Streaming Audio

- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和 LLM 的交互说明图文任务和推理开销。
- **技术博客** [Qwen2.5-Omni: See, Hear, Talk, Write](<https://qwenlm.github.io/blog/qwen2.5-omni/>) — 读 Thinker–Talker 架构图、流式语音与混合输入输出，画出多模态请求时序。
- **论文** [BLIP-2: Bootstrapping Language-Image Pre-training](<https://arxiv.org/abs/2301.12597>) — 原始论文。看 Q-Former 的查询 token 与冻结编码器。
- **论文** [Qwen2.5-Omni Technical Report](<https://arxiv.org/abs/2503.20215>) — 技术报告。定位 Thinker–Talker、交错编码与流式语音输出。

## DiT、Flow Matching 与 Diffusion LM

- **图文教程** [Meta: Flow Matching Guide and Code](<https://github.com/facebookresearch/flow_matching>) — 对照作者教程和采样代码看概率路径、向量场训练和 ODE 推理。
- **作者教程** [LLaDA: Large Language Diffusion Models](<https://ml-gsai.github.io/LLaDA-demo/>) — 用作者演示辨认识别 mask、反复更新和生成顺序，和自回归逐 token 对照。
- **论文** [Scalable Diffusion Models with Transformers](<https://arxiv.org/abs/2212.09748>) — 原始论文。看 latent patch、DiT block 与采样计算趋势。
- **论文** [Flow Matching for Generative Modeling](<https://arxiv.org/abs/2210.02747>) — 原始论文。读条件向量场目标和概率路径。
- **论文** [Large Language Diffusion Models](<https://arxiv.org/abs/2502.09992>) — 原始论文。查看 mask schedule、重掩码与采样步骤。
