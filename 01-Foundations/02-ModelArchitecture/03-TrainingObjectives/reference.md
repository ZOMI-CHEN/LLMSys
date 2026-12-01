<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 训练目标与预测机制

**大纲范围**　Next-Token Prediction、Multi-Token Prediction、Masked Prediction、辅助预测与辅助损失；自回归与非自回归生成

**贯穿模型写作切入点**　对两类模型列出目标函数预测位置、预测头额外参数及训练时激活，比较输出吞吐时记录可接受 token 数。

## Next-Token Prediction

- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **图文教程** [Harvard NLP: The Annotated Transformer](<https://nlp.seas.harvard.edu/annotated-transformer/>) — 原论文的逐模块 PyTorch 实现，适合跟读 mask、残差、FFN 和 encoder-decoder 数据流。
- **课程讲义** [Stanford CS336: Language Modeling from Scratch](<https://stanford-cs336.github.io/spring2025/>) — 大学课程。串联模型、效率、并行、数据和对齐讲义，并可结合课程作业复核 FLOPs。
- **论文** [The Llama 3 Herd of Models](<https://arxiv.org/abs/2407.21783>) — 技术报告。用公开 dense 配置与训练、后训练和部署章节校准估算。

## Multi-Token Prediction 与 Auxiliary Heads

- **技术博客** [LMSYS: Accelerating SGLang with Multiple Token Prediction](<https://www.lmsys.org/blog/2025-07-17-mtp/>) — 用推理图说明训练辅助预测头如何成为 draft，并结合接受长度解读整体速度。
- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **论文** [Better & Faster Large Language Models via Multi-token Prediction](<https://arxiv.org/abs/2404.19737>) — 原始论文。对照多个预测头、样本效率与推测解码。
- **论文** [DeepSeek-V3 Technical Report](<https://arxiv.org/abs/2412.19437>) — 技术报告。定位 MLA、细粒度 MoE、MTP、FP8、DualPipe 及 671B/37B 工程数据。

## Masked Prediction、Autoregressive 与 Diffusion Objective

- **作者教程** [Masked Diffusion Language Models Project](<https://s-sahoo.com/mdlm/>) — 用项目说明和采样示意理解掩码扩散训练、迭代解掩码与效率。
- **作者教程** [LLaDA: Large Language Diffusion Models](<https://ml-gsai.github.io/LLaDA-demo/>) — 用作者演示辨认识别 mask、反复更新和生成顺序，和自回归逐 token 对照。
- **论文** [BERT](<https://arxiv.org/abs/1810.04805>) — 原始论文。核对 WordPiece 和 masked language modeling。
- **论文** [Simple and Effective Masked Diffusion Language Models](<https://arxiv.org/abs/2406.07524>) — 原始论文。读连续时间目标与逐步反掩码采样。
- **论文** [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](<https://arxiv.org/abs/2503.09573>) — 原始论文。读块间自回归、块内扩散和缓存复用设计。
