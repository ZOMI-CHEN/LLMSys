<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.8 扩散语言模型

**大纲范围**　Masked Diffusion、Block Diffusion、Iterative Refinement；并行去噪、非自回归生成；LLaDA、Mercury、Seed Diffusion

**贯穿模型写作切入点**　画出自回归 token 步与扩散 refinement 步的数据依赖，并按等输出长度统计模型调用和可用缓存。

## Masked Diffusion 与 Iterative Refinement

- **课程讲义** [Stanford CME295, Lecture 8: Diffusion LLMs](<https://cme295.stanford.edu/slides/fall26-cme295-lecture8.pdf>) — 从掩码过程、训练目标到反向采样逐步阅读，复用自回归与扩散的对照图。
- **作者教程** [Masked Diffusion Language Models Project](<https://s-sahoo.com/mdlm/>) — 用项目说明和采样示意理解掩码扩散训练、迭代解掩码与效率。
- **作者教程** [LLaDA: Large Language Diffusion Models](<https://ml-gsai.github.io/LLaDA-demo/>) — 用作者演示辨认识别 mask、反复更新和生成顺序，和自回归逐 token 对照。
- **论文** [Simple and Effective Masked Diffusion Language Models](<https://arxiv.org/abs/2406.07524>) — 原始论文。读连续时间目标与逐步反掩码采样。
- **论文** [Large Language Diffusion Models](<https://arxiv.org/abs/2502.09992>) — 原始论文。查看 mask schedule、重掩码与采样步骤。

## LLaDA 与 Block Diffusion

- **课程讲义** [Stanford CME295, Lecture 8: Diffusion LLMs](<https://cme295.stanford.edu/slides/fall26-cme295-lecture8.pdf>) — 从掩码过程、训练目标到反向采样逐步阅读，复用自回归与扩散的对照图。
- **作者教程** [Masked Diffusion Language Models Project](<https://s-sahoo.com/mdlm/>) — 用项目说明和采样示意理解掩码扩散训练、迭代解掩码与效率。
- **作者教程** [LLaDA: Large Language Diffusion Models](<https://ml-gsai.github.io/LLaDA-demo/>) — 用作者演示辨认识别 mask、反复更新和生成顺序，和自回归逐 token 对照。
- **论文** [Large Language Diffusion Models](<https://arxiv.org/abs/2502.09992>) — 原始论文。查看 mask schedule、重掩码与采样步骤。
- **论文** [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](<https://arxiv.org/abs/2503.09573>) — 原始论文。读块间自回归、块内扩散和缓存复用设计。
