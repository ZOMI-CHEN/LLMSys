<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.9 多模态大模型

## 目录大纲

**大纲范围**　围绕不同模态的信息表示、语义对齐、架构融合与统一生成展开，解释大模型如何从单一语言建模演进至原生多模态理解、推理和生成。

**贯穿模型写作切入点**　以文本、图像、视频和音频作为主要研究对象，以 LLMSys-500B-A40 及其独立多模态扩展作为统一计算案例。

### 多模态信息表示

比较统一 Token 序列和各模态的位置编码入口。

- 文本、图像、视频和音频的信息表示差异。
- Visual Token、Audio Token 与时空 Patch。
- 连续特征、离散 Token 与连续 Latent。
- VQ-VAE、VQGAN、Audio Codec 与 RVQ。
- 多模态 Token 序列的统一数学表示。

### 跨模态语义对齐

用全局对比学习、投影器与重采样对照不同粒度的语义对齐。

- 跨模态表示的语义空间差异。
- CLIP 与 SigLIP 对比学习。
- Linear Projector 与 MLP Projector。
- Q-Former 与 Perceiver Resampler。
- 从全局语义对齐到细粒度视觉信息对齐。

### 多模态融合架构

把 Cross-Attention、序列拼接和多层视觉注入作为三条可单独对照的执行路径。

- Cross-Attention 融合。
- Token Concatenation 与统一序列建模。
- 多层视觉特征注入与 DeepStack。
- Early Fusion 与原生多模态预训练。
- 模态专属参数与 Mixture-of-Transformers。
- 不同融合方式的计算与信息交互分析。

### 高分辨率与长视频建模

将动态分辨率、长视频压缩和流式感知放在同一时空预算下比较。

- 固定分辨率、动态切图与原生动态分辨率。
- 视频采样、Dynamic FPS 与时空 Token 化。
- MRoPE、Interleaved MRoPE 与时间戳编码。
- Token Merge、Resampling 与 Token Pruning。
- 跨时间、跨模态冗余压缩。
- 长视频与流式视觉感知。

### 多模态理解与推理

从视觉定位、时空推理推进到多步观察和视觉反馈。

- 从视觉感知到细粒度语义理解。
- Spatial Grounding 与 Temporal Grounding。
- 空间、时序与跨模态推理。
- Multimodal Chain-of-Thought。
- Thinking with Images 与视觉推理闭环。

### 理解与生成统一架构

用统一 Tokenizer、AR 与 Diffusion 混合路径及 Thinker-Talker 对照共享Backbone与模态独立模块。

- 理解与生成的信息表示差异。
- Chameleon、Emu3 与统一自回归预测。
- Janus 系列与理解生成编码解耦。
- Transfusion、Show-o2、BAGEL 与 AR-Diffusion 混合建模。
- Qwen Omni 系列与 Thinker-Talker。
- 原生全模态建模与流式生成。
- 共享Backbone、模态专属计算与多生成目标。

### 多模态模型计算分析

沿用 60 秒高分辨率视频问答，核算视频 Token、Backbone Prefill、KV Cache 和语音生成。

- LLMSys-500B-A40 多模态扩展及参数口径。
- 图像、视频、音频的 Token 数量分析。
- Encoder、Projector 与Backbone计算分析。
- 多模态 Prefill、KV Cache 与 Indexer Cache。
- 自回归生成、语音流式生成与扩散生成负载。
- 不同信息预算下的模型计算与存储权衡。

## 章节定位与写作思路

我建议将《大模型系统》的 **2.9 多模态大模型**定位为第二章从 LLM 走向通用多模态模型的架构演进章节，而不是单纯介绍 CLIP、LLaVA、Qwen-VL 等经典模型。

这一节最应该回答的核心技术问题是：

**如何将文本、图像、视频、音频等具有不同信息密度、时空结构和表示方式的数据，转换为大模型能够统一理解、推理和生成的信息表示？**

围绕这个问题，整篇文章应该形成四条技术演进主线：

- **模态表示**：不同模态如何转换为 Token。
- **模态对齐**：视觉、音频和语言如何建立语义关联。
- **模态融合**：从独立 Encoder 到统一 Transformer 架构。
- **模态生成**：从多模态理解走向原生全模态理解与生成。

同时，作为《大模型系统》而不是《多模态深度学习》，还需要贯穿分析视觉 Token 膨胀、视频时空复杂度、模态压缩、Attention 计算量和 KV Cache 等系统问题。

## **一、2.9 在全书中的定位**

我不建议重新详细介绍 ViT、DiT、Diffusion 和 Flow Matching 的基础原理，因为这些内容已经规划在 2.8 中。2.9 应该重点讲述它们如何与 LLM 进行结合，以及结合后产生了哪些新的架构问题。

图 2.9-1：多模态模型的技术主线，从异构信息输入到统一理解与生成。

![多模态模型的技术主线，从异构信息输入到统一理解与生成。](images/ScreenShot_2026-12-05_142918_106@2x.png)

## **三、每个小节具体应该怎么写**

### **1. 多模态信息表示（Multimodal Representation）**

这一部分承接 2.2 Tokenization，但必须明确：**视觉 Token、音频 Token 和文本 Token 并不是完全相同的概念。**

文本 Token 通常是离散的词表索引，而 ViT 输出的视觉 Token 通常是连续特征向量。用于图像生成的离散 Token，又是另一种表示方式。

[neural networks - What are the major layers in a Vision Transformer? - Artificial Intelligence Stack Exchange](https://images.openai.com/static-rsc-4/nJ124JV1xUNf4e6OjJd-FMmDssFU9weoDY28gfLNpPad7maN1DgeVylhkhGOC-3ZAxz6PDK9qmSGdNA4CZEqyAmeQ972x_mhMCMcqrshr1Fc0P5XqgJQj0JpF0TfxqiQ33eeDqGPqk1JSWf_obUGHwvtGhKJkhHL2phpLzFiEa8?purpose=inline)

**图像表示**

图 2.9-2 第一行展示从 Pixel 到 Patch，再到 Visual Embedding。讲清楚 ViT、空间分辨率与视觉序列长度的关系。

[Paper reading | ViViT: A Video Vision Transformer](https://images.openai.com/static-rsc-4/wg_PdquiDHMAVzbDJrEs6-CMbF9Cdd-St4_rPbp_8v1iB5YBQuwl9JMG1yq5lp1dY2Ddw8oYvyasmjoYbVcQzpclf1bj4Uzdzcqu0lGTRrFtW2muxQ-iftc0kIWNfhXHYmjeL8b2duZKTKBWaAsQhSVdjWB_42CQ2Ryo21niYac?purpose=inline)

**视频表示**

图 2.9-2 第二行展示从 Frame 到 Patch，再到时空 Tubelet。重点介绍视频相比图像增加的时间维度。

[Institute for Applied AI - KI im Audiobereich - Teil 1: Grundlagen der Signalverarbeitung und Audio-Features für Machine Learning](https://images.openai.com/static-rsc-4/O-O2qGQjfUfVL_8bJY9Y1KflaK8hM5h42Hav46kEJ5rP_e_IJ9AmG4M3MkahcBL9ifycOlNwuk11wqeA1KOQ_ijVd_CkVTvlnqVTOHdQzMpvzXKJX8ke5xk2-T9OckHKTzMzX1y3ZER67UWT0Qas-SJRp8TPwNe0OFP3BUwNB-c?purpose=inline)

**音频表示**

图 2.9-2 第三行展示从 Waveform 到频谱特征、Audio Embedding 或 Codec Token，用来区分语义理解与语音生成的表示需求。

[VAR:Visual Autoregressive Modeling: Scalable ImageGeneration via Next-Scale Prediction 论文解读_visual autoregressive modeling: scalable image gen-CSDN博客](https://images.openai.com/static-rsc-4/d3AXxF8CsVfpvtrImzMpbkHe5wnURrDoH_CBpcCUYt0jbsQQSA12Ngfc8bcnfSjgdZf0JOZY0IQ0E2KQOebiycz7nprn6oIa2WSvSYi0R91yMwO_0Gfs568U1rZ5mod0agHdxBrXSNvt0orAw5pPwM4bgDoK9Jyfxk_oKn4v7xU?purpose=inline)

**连续与离散表示**

图 2.9-2：图像 Patch、视频 Tubelet、音频特征，以及连续与离散表示。对照不同理解与生成目标对 Tokenizer 的要求。

![图像 Patch、视频 Tubelet、音频特征，以及连续与离散表示。对照不同理解与生成目标对 Tokenizer 的要求。](images/ScreenShot_2026-12-05_143814_877@2x.png)

这里一定要有统一的数学定义。例如，对于输入图像：

\\[ I\in\mathbb R^{H\times W\times 3} \\]

若 Patch Size 为 \\(P\\)，且图像尺寸可以整除：

\\[ N\_{\text{image}}=\frac{H}{P}\frac{W}{P} \\]

对于具有时空 Patch 的视频：

\\[ N\_{\text{video}}= \frac{T}{P_t}\frac{H}{P_h}\frac{W}{P_w} \\]

最终把不同模态映射到模型 Hidden Size 对应的空间：

\\[ Z_m=f_m(X_m)\in\mathbb R^{N_m\times d} \\]

其中 \\(m\\) 表示不同模态。

这一小节的核心不是把各种 Encoder 都讲一遍，而是让读者理解：

**不同模态的信息密度不同，Token 化方式决定了大模型能够观察到什么信息，以及为此需要付出多少计算代价。**

### **2. 跨模态语义对齐（Multimodal Alignment）**

这是多模态大模型最基础、也最容易被忽略的算法问题。

为什么 LLM 已经具备很强的文本理解能力，但是不能直接把 ViT 的输出送进去，就让它理解图像？

原因是特征维度相同，并不意味着语义空间已经对齐。

**配图待补**　CLIP 式图文对比学习的概念示意

建议按照三种技术方法展开，而不是按照论文发布时间展开。

| 对齐方法    | 核心机制                      | 代表模型            |
| ------- | ------------------------- | --------------- |
| 对比学习    | 建立共享语义空间                  | CLIP、SigLIP     |
| 特征映射    | 将视觉特征映射到 LLM 输入空间         | LLaVA、MiniGPT-4 |
| 查询式特征提取 | 利用 Learnable Query 提取视觉信息 | BLIP-2、Q-Former |

重点讲 CLIP 的对比学习原理：

\\[ s\_{ij}=\frac{\hat v_i^\top\hat t_j}{\tau} \\]

\\[ \mathcal L\_{I\rightarrow T} =-\frac1B\sum\_{i=1}^{B} \log\frac{\exp(s\_{ii})} {\sum\_{j=1}^{B}\exp(s\_{ij})} \\]

然后介绍对称的图文对比目标，以及 SigLIP 如何使用成对的 Sigmoid 损失。

接下来解释为什么 CLIP 的全局语义对齐还不够，真正的大模型还需要保留局部空间信息、细粒度特征，并通过多模态生成目标建立进一步的对齐。

这里还需要讲清楚一个区别：对比学习、Projector 和 Q-Former 并非三种完全互斥的技术，可以在同一个模型中共同使用。

### **3. 多模态融合架构（Multimodal Fusion）**

**这是整篇文章最重要的小节之一。**

我认为这一部分应该成为多模态架构演进的Backbone，类似 2.4 中从 MHA 到 MLA 的演进分析。

重点分析视觉信息在什么地方、以什么方式进入 LLM 。

### **架构 A：Cross-Attention 融合**

图 2.9-3：Cross-Attention 与 Token Concatenation 对照。上图以 Flamingo 为例说明跨序列交互，下图对照视觉 Token 投影后与文本拼接的方式。

![Cross-Attention 与 Token Concatenation 对照。上图以 Flamingo 为例说明跨序列交互，下图对照视觉 Token 投影后与文本拼接的方式。](images/ScreenShot_2026-12-05_143838_761@2x.png)

### **架构 B：Token Concatenation**

图 2.9-3 下半部分展示视觉 Token 投影后与文本 Token 组成统一序列，由 LLM 直接处理。典型代表：LLaVA、Qwen-VL 系列的相关架构。

### **架构 C：多层视觉特征注入**

图 2.9-4：输入层 Token 拼接与多层视觉特征注入对照。下图展示 Qwen3-VL DeepStack 所用的多层注入思路。

![输入层 Token 拼接与多层视觉特征注入对照。下图展示 Qwen3-VL DeepStack 所用的多层注入思路。](images/ScreenShot_2026-12-05_143851_970@2x.png)

Qwen3-VL 的 DeepStack、Interleaved MRoPE，以及视频时间戳编码，是这一节很值得详细分析的新技术。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

此外，还需要增加第四种架构：

**原生多模态 Early Fusion 与模态专属计算。**

以 Chameleon、Emu3、Mixture-of-Transformers（MoT）等为代表，分析模型如何从预训练阶段就处理不同模态，以及如何设计共享 Attention 和模态专属网络参数。

这一部分建议最终回答下面四个问题。

| 架构问题    | 分析重点                    |
| ------- | ----------------------- |
| 在哪里融合？  | 输入层、中间层、多个网络层           |
| 如何融合？   | Cross-Attention、拼接、特征注入 |
| 参数是否共享？ | 共享Backbone、模态专属 FFN、MoT       |
| 序列如何交互？ | 全局交互、跨模态交互、分块或稀疏交互      |

不要把架构演进简单地理解为 Cross-Attention 被 Token Concatenation 淘汰，再被 Early Fusion 淘汰。它们解决的问题不同，现代多模态模型仍然可能混合使用多种机制。

### **4. 高分辨率与长视频建模（High-Resolution & Long Video）**

这一部分我建议单独拿出来写，而不是放在视觉 Encoder 中简单介绍。因为高分辨率图像和长视频已经成为多模态大模型的重要算法瓶颈。

主要围绕三个维度展开。

**第一个维度：空间分辨率。**

[LLaVA-NeXT: What Else Influences Visual Instruction Tuning Beyond Data?](https://images.openai.com/static-rsc-4/BHsHAxr-TkkPki66ohXrkVJc7tKpNBDa0bGlXRyDGtSBCpDmEMdF-6ty4vLMXYPod8FLxIroo65TElmxtsUvlFy0IyxKYWe5DjlhCwhTnlts1aAktZxFm5oppCWI1WiR01rAPjrpkrW4tYkeT5xWxVLmOs9hoKE-QUcSRwavhSo?purpose=inline)

**AnyRes / Dynamic Tiling**

图 2.9-5 左侧展示高分辨率图像的局部切图和全局视图。

[Understanding Multimodal LLMs - by Sebastian Raschka, PhD](https://images.openai.com/static-rsc-4/tpHdsrdQbZNNlvezL02_4eYqueIfDlisEnKAZrz8_qC-wo1_jI2ZZGeIY1G9_6zp6JBg5O3-pw5C6XxO_cpN8V2Q-h3ys9crVQMOjnh5scSgT-gYXmWNneP9v0ZXbju6569SUQuob1BrR1ihAR8upWbzKZpGnURO-NHQN8TNY9s?purpose=inline)

**Native Dynamic Resolution**

图 2.9-5：动态切图与原生动态分辨率对照。左图保留全局视图并增加局部切图，右图随原图尺寸调整视觉 Token 数量。

![动态切图与原生动态分辨率对照。左图保留全局视图并增加局部切图，右图随原图尺寸调整视觉 Token 数量。](images/ScreenShot_2026-12-05_143911_157@2x.png)

重点讲述固定分辨率、动态切图、原生动态分辨率的技术演进。

代表模型可以选择 LLaVA-NeXT、InternVL、Qwen2-VL、Qwen3-VL。

**第二个维度：时间分辨率。**

**配图待补**　均匀采样按照固定时间间隔选取帧；动态采样可以根据内容变化分配视觉预算。

需要讲清楚：

- 固定 FPS 与 Dynamic FPS。
- Frame Sampling 与 Tubelet Embedding。
- 时空 Attention 与视频时序建模。
- MRoPE、Interleaved MRoPE、显式时间戳。
- Streaming Video Understanding 与在线视觉感知。

**第三个维度：视觉 Token 压缩。**

这部分不能只是讲降采样，而要形成完整的压缩技术分类。

| 压缩位置       | 代表技术                              | 主要代价       |
| ---------- | --------------------------------- | ---------- |
| 输入之前       | Frame Sampling、Dynamic Resolution | 原始信息丢失     |
| Encoder 内部 | Patch Merge、Pooling               | 空间细节损失     |
| 模态连接层      | Q-Former、Resampler                | 固定容量的信息瓶颈  |
| LLM 内部     | Token Pruning、ToMe、FastV 类方法      | 动态计算与调度复杂度 |
| 跨时间或模态     | 时序去重、音视频联合压缩                      | 可能丢失关键事件   |

2026 年已经出现针对 Omni 模型联合压缩视觉与音频 Token 的研究，例如 ReMo 和 OmniPack。这说明研究方向正在从单模态 Token 压缩延伸至跨模态冗余消除。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

这部分可以和 2.4 的稀疏 Attention 建立联系，但必须注意：**Token 压缩减少的是序列长度，稀疏 Attention 减少的是序列内部的交互范围，两者不是同一个概念。**

### **5. 多模态理解与推理（Multimodal Reasoning）**

传统多模态模型主要是解决感知问题，而现在的多模态模型正在逐步将视觉信息纳入推理过程。

我建议按照四个能力阶段介绍。

1. **视觉感知（Perception）**

   图像分类、Caption、OCR、VQA。回答图像中有什么。
2. **视觉定位（Grounding）**

   Bounding Box、Point、Region、Temporal Grounding。回答信息出现在哪里、什么时候出现。
3. **多模态推理（Reasoning）**

   空间关系、数学图形、视频事件关系、跨模态因果推断。
4. **视觉参与思考（Thinking with Images）**

   在推理过程中主动裁剪、放大、操作或生成视觉信息，将视觉结果重新送入推理过程。

Thinking with Images 特别值得加入，这是 2025—2026 年一个有代表性的研究方向。2026 年的 S1-VL 已经探索通过生成图像处理代码、获取中间视觉结果并继续推理，实现多轮视觉推理过程。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

**配图待补**　Thinking with Images：视觉信息不再只是初始输入，而是可以成为中间推理状态。

不过，我不建议在这里大量介绍多模态 Agent、RL、Reward Model、工具调度。否则会侵占第三章后训练和第四章 Agent 的内容。

本节主要分析多模态推理对模型架构、信息表示和执行流程带来的变化。

### **6. 理解与生成统一架构（Unified Multimodal Models）**

**这是整篇文章最重要的技术前沿。**

前面的内容解决的是如何让 LLM 看懂图像、视频、听懂音频，而这一部分需要进一步回答：

为什么一定要由一个模型理解图像，再由另外一个模型生成图像？能否通过统一的大模型架构同时实现理解和生成？

目前可以归纳为四条主要技术路线。

**配图待补**　[Multimodal learning with next-token prediction for large multimodal models | Nature](https://images.openai.com/static-rsc-4/_4K7PGy70HFEJNrcGLyZtGob4c_9KAESsqksclipWVgLlFfggq9_9HLrs-E8VlUvJ7sMZoVYJ6FPz0Fg2aI684v5z27BCFTBfZnR75l-h9I5aQmzJXzP9n-KR4QcoFI9Q9qlJ8aJkkVflznL2qy196r_Zbbzo1w7fIYaT_L6cm8?purpose=inline)

**路线一：统一离散 Token**

代表：Chameleon、Emu3。

**配图待补**　将文本、图像、视频等转换为离散 Token，通过 Next Token Prediction 实现统一建模。

[DeepSeek Janus Pro Image Generator: Multimodal Image Model Breakdown](https://images.openai.com/static-rsc-4/xWNrx64YckcD6TcGCjVbvOoHmTilBrOQBxfT0N62OV4zCQe_KagBirW900YUISiRzer4pDLachKJDWrYBTbCBGQBTgUnXFZDFHod3B_x99s5jdkB1dbp99-2BR4iSRKKsniX0ZsPj0rz0J6aejeGN-lHs8c2tX8KmGW2TF2pXM0?purpose=inline)

**路线二：理解与生成表示解耦**

代表：Janus、Janus-Pro。

**配图待补**　理解与生成采用不同视觉编码路径，但共享 Transformer Backbone，解决语义特征与像素重建需求不一致的问题。

[\[Paper Reading\] Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model - fariver - 博客园](https://images.openai.com/static-rsc-4/XXSFixA2BXOF5l3cZoW7-lEy93obMtYENUtm-Q-wPAvkojt12AtHW-2y3WNgZAoa7jugATGwDqjBxDCN8W3uDMYDH7-9kL6zqrLmWCqHgiWwKVzxsMNOrJ6DzSpc6HGKmW8aewldOpgLrdx77soLerrZfCIQp_E1CuXrWRK9uSs?purpose=inline)

**路线三：AR + Diffusion 混合**

代表：Transfusion、Show-o2、BAGEL。

**配图待补**　文本使用自回归预测，图像使用扩散或 Flow Matching，在统一或部分共享的模型架构中实现不同的生成目标。

[Model Notes - DL Notes](https://images.openai.com/static-rsc-4/-Q1fnqbyaVjfZn8HFy9FP8rV48MQiPYE25b53xpC-RJ8SK_Ytqhed5YLA8BTR-ZR9fxC2QMxYWFqRlP-lqGfU0P3REwQMb7Nz1n5gMc0pALFEQIl6ekonpIE3Zxl29OVwgBjlIvJweTMv3nm6L8fV_l-ke2trxyaIvIFENtP9fs?purpose=inline)

**路线四：原生全模态 Omni**

代表：Qwen3-Omni、Qwen3.5-Omni、Qwen3.8-Omni。

**配图待补**　联合处理视觉、音频与文本，通过共享感知、推理Backbone及专属生成模块实现全模态交互。

上述路线存在交叉，不是严格互斥的分类。Chameleon、Emu3、Transfusion 和 Janus 的公开资料已经展示了不同程度的理解与生成统一方式。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+3

建议用统一的概率建模来解释前三条路线的区别。

对于全部采用离散 Token 的模型：

\\[ p(z\_{1:N})=\prod\_{i=1}^{N}p(z_i\mid z\_{\<i}) \\]

无论 \\(z_i\\) 是文本还是视觉 Token，都可以使用自回归预测。

对于混合生成架构，可以使用统一的多目标训练形式：

\\[ \mathcal L= \lambda\_{\text{text}}\mathcal L\_{\text{AR}} +\lambda\_{\text{vision}}\mathcal L\_{\text{Flow}} +\lambda\_{\text{audio}}\mathcal L\_{\text{audio}} \\]

这是教学层面的通用表达，并非某个具体模型的原始损失函数。

真正值得深入讨论的是：

- 理解和生成为什么需要不同的特征表示？
- 离散 Token 和连续 Latent 是否可以共存？
- 文本的 Causal Attention 与视觉生成的双向 Attention 如何共存？
- AR Decode 与多步去噪如何在同一个模型中执行？
- 不同模态是否应该共享 FFN、Attention 和专家参数？

#### **Omni 架构尤其值得重点介绍**

Qwen Omni Thinker-Talker 架构的简化原理示意。

**配图待补**　Qwen3-Omni 的 Thinker-Talker，以及 Qwen3.5-Omni 中的 Hybrid Attention MoE 架构，可以很好地将前面 2.5 的混合 Attention、2.6 的 MoE 与本节的多模态计算连接起来。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

但有一个概念需要特别注意：Omni 并不意味着所有模态都使用同一 Tokenizer、同一种生成机制，也不意味着模型一定支持任意模态输出。

统一模型架构和统一计算机制是两个不同的概念。

### **7. 多模态模型计算分析（Multimodal Computation）**

计算分析分布在各技术小节中，并在本节汇总。

按照全书 V1.2 的规范，继续使用 LLMSys-500B-A40 作为基础模型，增加 Vision Encoder、Audio Encoder、Projector 等独立模块，不修改已经冻结的Backbone参数规格。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

这里我建议选择一个贯穿全文的案例：

**输入一段 60 秒的高清视频，并根据用户问题理解视频内容、定位事件，最终生成文本或语音回答。**

假设：

- 输入分辨率：448 × 448。
- Patch Size：14 × 14。
- 空间 Merge：2 × 2。
- 时间采样率：2 FPS。
- Temporal Patch Size：2。
- 文本输入：1024 Token。

则视频 Token 数量为：

\\[ N_v=\frac{60\times2}{2} \times\frac{448}{14\times2} \times\frac{448}{14\times2} =15,360 \\]

加上文本，最终输入Backbone模型的序列长度为 16,384，不含特殊 Token 与音频。

可以通过下面的计算器直观地理解分辨率、帧率、视频时长和压缩率如何影响大模型的计算负载。

### **多模态 Token 与 KV Cache 计算器**

LLMSys-500B-A40 · BF16 · DSA 默认架构 · Batch = 1

视频输入分辨率448 × 448

采样帧率2 FPS

空间 Merge2 × 2

时间 Patch2 帧

视频时长

**60 秒**

视频 Token

# **15,360**

总输入 Token

# **16,384**

新增主 KV Cache

# **0.791 GiB**

新增 Indexer Cache

# **0.044 GiB**

文本 Token

视觉 Token

视觉 Token 占比：93.8%

教学估算：固定方形分辨率，边界向上取整；不包含音频、特殊 Token、Encoder 中间状态、生成阶段新增缓存及运行时额外开销。不是实际模型测试数据。

进一步分析不同输入分辨率对 Token 数量的影响：

### **分辨率与视频 Token 膨胀**

60 秒视频，2 FPS，空间 2×2 Merge，时间 Patch 为 2

224 × 224

3,840

448 × 448

15,360

896 × 896

61,440

1344 × 1344

138,240

分辨率的边长扩大 2 倍，在其他条件不变的情况下，视觉 Token 数量扩大 4 倍。

这里需要继承前面 2.4、2.5 和 2.6 已经建立的计算口径，分别分析：

| 计算阶段                   | 核心分析对象                          |
| ---------------------- | ------------------------------- |
| Visual Encoding        | ViT FLOPs、中间特征、视觉序列长度           |
| Modality Projector     | 特征映射、压缩比例                       |
| Multimodal Prefill     | Backbone FLOPs、Attention 与 Indexer 计算 |
| Text Decode            | KV Cache 读取、专家激活                |
| Audio Decode           | Codec Token 生成、实时率              |
| Image/Video Generation | Latent 尺寸、去噪 Step 、迭代计算             |

特别注意，LLMSys-500B-A40 默认采用 DSA，不能简单地把整个 Prefill Attention 计算量按照标准 Full Attention 的 \\(O(S^2)\\) 公式来计算，也不能因为 Attention 是稀疏的，就假设 KV Cache 只需要保存 Top-K 个 Token。

另外，全书标配的 N-gram Embedding 面向文本 Token。对于连续视觉特征是否参与 N-gram 查表，需要另行定义。我建议本节暂时只对文本 Token 执行 N-gram 查表，避免未经验证地扩展冻结的模型规格。

## **四、2025—2026 年值得重点加入的技术进展**

截至 2026 年 12 月 5 日，结合目前能够查阅的公开技术资料，我认为下面这些技术最值得加入教材。

重点并不是追逐最新模型版本，而是筛选能够代表长期架构趋势的技术。

| 技术方向                 | 代表模型或研究                   | 优先级        |
| -------------------- | ------------------------- | ---------- |
| 动态视觉分辨率              | Qwen-VL、InternVL          | P0         |
| 多维时空位置编码             | MRoPE、Interleaved MRoPE   | P0         |
| 多层视觉特征融合             | Qwen3-VL DeepStack        | P0         |
| 原生多模态预训练             | Chameleon、Emu3            | P0         |
| 理解与生成表示解耦            | Janus-Pro                 | P0         |
| AR 与 Diffusion 统一    | Transfusion、Show-o2、BAGEL | P0         |
| 原生 Omni 架构           | Qwen3/3.5/3.8-Omni        | P0         |
| 模态专属计算架构             | Mixture-of-Transformers   | P0         |
| 跨模态 Token 压缩         | ReMo、OmniPack             | P1         |
| Thinking with Images | S1-VL 等视觉推理模型             | P1         |
| 实时音视频感知              | Streaming Omni            | P1         |
| 多模态动作生成              | Cosmos3、VLA               | P2，留给 2.11 |

### **我比较看好的五个技术趋势**

**趋势一：从外挂 Encoder 到原生多模态预训练**

视觉信息不再只是 LLM 的补充输入，而是逐步成为模型预训练、知识获取和推理的组成部分。独立 Encoder 并不会因此必然消失。

**趋势二：从单向理解到理解与生成统一**

Emu3 已经展示了纯 Next Token Prediction 在多模态统一建模中的可行性，其相关研究于 2026 年发表于 Nature。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature

&#x20;但 AR 与 Diffusion 的混合路线仍然具有重要价值。

**趋势三：从参数完全共享到模态专属计算**

MoE、MoT、独立生成 Head、Thinker-Talker 等架构表明，统一能力不一定意味着完全共享参数。不同模态可能需要不同的计算密度和网络结构。

**趋势四：从固定 Token 化到自适应信息预算**

未来模型可能根据任务、内容变化和计算预算，动态决定需要观察多少图像区域、视频帧与音频片段，而不是无差别处理所有信息。

**趋势五：从离线多模态问答到实时全模态交互**

Qwen3.8-Omni-Flash 于 2026 年 9 月发布相关技术报告，进一步向长上下文、音视频理解与原生全模态 Agent 发展。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

&#x20;这种演进将推动模型从一次性输入输出，转向持续感知和流式生成。

## **正文写作应该特别注意什么**

根据前面 2.4、2.5、2.6 和 2.8 的写作经验，我认为 2.9 最容易出现五个问题。

| 常见问题         | 修改原则                                |
| ------------ | ----------------------------------- |
| 变成多模态模型发展史   | 按核心技术问题组织，不按模型发布时间组织                |
| 大量使用对比表格     | 正文以原理解释、公式与架构图为主                    |
| 视觉内容过多，忽略音频  | 增加 Audio Tokenizer、Codec、Omni       |
| 只有算法，没有计算分析  | 每一种架构都说明其张量形状、计算和存储变化               |
| 与扩散模型、世界模型重复 | 2.9 聚焦跨模态统一，2.8 聚焦生成机制，2.11 聚焦环境与行动 |

图文对照尤其重要。我建议整篇文章至少规划 12～15 张有明确教学作用的核心原理图，统一白色或透明背景，避免装饰性 Icon。

不应该让 Codex 用十几张表格代替架构原理解释。

每个技术点的正文应采用这样的展开方式：

**技术问题 → 基础原理 → 原理图 → 数学表达 → 代表架构 → 计算与存储影响 → 技术局限与下一步演进。**

这样才能保证读者即使没有读过相关论文，也能够从最基础的概念逐步理解最新多模态大模型。

## 写作约束

正文以技术原理和架构演进为核心，不采用论文罗列式写法。

每个核心技术必须提供必要的原理图、数学定义和张量形状分析。计算分析贯穿各小节，最后通过统一参考模型总结。

不重复 2.2 的文本 Tokenizer 基础、2.8 的扩散与 Flow Matching 基础，不提前深入第三章后训练、第四章 Agent、2.11 世界模型及第十四章推理引擎实现。

最新模型仅作为技术路线的代表实例，不能以未经公开验证的模型架构或参数作为确定事实。

我希望读者读完这一节后，掌握的不是有哪些多模态大模型，而是当未来出现一个新的多模态大模型时，能够独立分析它的 Tokenizer、Encoder、Fusion、Backbone、Generation Head，以及背后的计算和存储成本。这才是《大模型系统》与普通多模态模型介绍文章最根本的区别。

## REFERENCE 资料与阅读定位

- **原始论文** [Flamingo: a Visual Language Model for Few-Shot Learning](<https://arxiv.org/abs/2204.14198>) — Perceiver Resampler 与 Gated Cross-Attention，关注视觉特征进入语言层的路径。

- **原始论文** [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](<https://arxiv.org/abs/2301.12597>) — Q-Former 与两阶段训练，核对查询 token、冻结视觉编码器和冻结 LLM 。

- **原始论文** [Visual Instruction Tuning（LLaVA）](<https://arxiv.org/abs/2304.08485>) — 图 1 与模型架构段，定位视觉投影接入与视觉指令数据。

- **原始论文** [An Image is Worth 16x16 Words（ViT）](<https://arxiv.org/abs/2010.11929>) — 图 1 与 §3.1，定位图像 Patch、线性投影和位置嵌入。

- **原始论文** [ViViT: A Video Vision Transformer](<https://arxiv.org/abs/2103.15691>) — §3 的 Tubelet Embedding 和时空分解，区分帧级与时空 token。

- **原始论文** [Sigmoid Loss for Language Image Pre-Training（SigLIP）](<https://arxiv.org/abs/2303.15343>) — §3 对照成对 Sigmoid 损失和 CLIP 的全局相似度归一化。

- **原始论文** [Chameleon: Mixed-Modal Early-Fusion Foundation Models](<https://arxiv.org/abs/2405.09818>) — 查统一离散词表、图文交错输入和原生 Early Fusion。

- **原始论文** [Emu3: Next-Token Prediction is All You Need](<https://arxiv.org/abs/2409.18869>) — 定位视觉分词和统一下一 token 预测，区分理解与生成的输入输出。

- **原始论文** [Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling](<https://arxiv.org/abs/2501.17811>) — 查共享 Transformer 与分别用于理解、生成的视觉编码路径。

- **原始论文** [Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model](<https://arxiv.org/abs/2408.11039>) — 对照文本自回归损失、图像扩散目标与跨模态可见性。

- **原始论文** [Show-o2: Improved Native Unified Multimodal Models](<https://arxiv.org/abs/2506.15564>) — 查统一多模态建模及生成分支，跟踪视觉表示用于理解与生成的路径。

- **原始论文** [Emerging Properties in Unified Multimodal Pretraining（BAGEL）](<https://arxiv.org/abs/2505.14683>) — 查看理解、生成、编辑与共享Backbone的模块分工。

- **原始论文** [Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models](<https://arxiv.org/abs/2411.04996>) — 查共享 Attention 与模态专属参数之间的分工。

- **原始论文** [Neural Discrete Representation Learning（VQ-VAE）](<https://arxiv.org/abs/1711.00937>) — 定位 codebook、量化、commitment 损失，区分离散 code 与连续 latent。

- **原始论文** [High Fidelity Neural Audio Compression（EnCodec）](<https://arxiv.org/abs/2210.13438>) — 查残差向量量化 RVQ 与音频离散码率。

- **官方模型文档** [QwenCloud，qwen3.5-omni-plus](<https://docs.qwencloud.com/models/qwen3-5-omni-plus>) — 核对已公开的多模态输入输出与流式能力，部署接口说明用于界定公开能力。

- **官方技术资料** [QwenCloud，Omni-modal Overview](<https://docs.qwencloud.com/developer-guides/speech/omni-models>) — 定位 Omni 模态接口、流式语音与模型适用条件。

- **官方技术资料** [Introducing OpenAI o3 and o4-mini](<https://openai.com/index/introducing-o3-and-o4-mini/>) — 查 Thinking with Images 的公开行为示例，区分视觉操作能力与未披露的模型内部实现。

- **原始论文** [Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling（InternVL 2.5）](<https://arxiv.org/abs/2412.05271>) — 查动态切图、缩略图及视觉 token 预算，区分模型规模、数据和测试时扩展。

- **原始论文** [Qwen3-Omni Technical Report](<https://arxiv.org/abs/2509.17765>) — 定位 Thinker-Talker 与流式语音输出，和 Qwen2.5-Omni 对照。

- **原始论文** [Improved Baselines with Visual Instruction Tuning（LLaVA-1.5）](<https://arxiv.org/abs/2310.03744>) — 查视觉投影器和视觉指令训练的对照，作为输入侧拼接方案的延伸。

- **官方模型发布** [Qwen3.8-Omni-Flash](<https://qwen.ai/blog?id=qwen3.8-omni-flash>) — 核对对外披露的模态输入输出、音频能力及部署信息。

- **原始论文** [Radford 等，Learning Transferable Visual Models From Natural Language Supervision（ICML 2021）](<https://proceedings.mlr.press/v139/radford21a/radford21a.pdf#page=2>) — 图 1 与 §2 方法段核对双编码器、归一化相似度矩阵及对称图文损失。

- **原始论文** [Qwen 团队，Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution（2024）](<https://arxiv.org/html/2409.12191>) — §2.1 的「Naive Dynamic Resolution」与「Multimodal Rotary Position Embedding」。定位动态分辨率和 M-RoPE，追踪空间 Token、视频时间维及位置索引。

- **原始论文** [Qwen 团队，Qwen2.5-Omni Technical Report（2025）](<https://arxiv.org/html/2503.20215>) — §2（Architecture），从 §2.1 总览追到语音流式生成。读 Thinker-Talker 及时间对齐段，区分共享感知表示、文本与语音输出路径、流式条件和缓存。

- **原始论文** [Qwen 团队，Qwen3-VL Technical Report（2025）](<https://arxiv.org/html/2511.21631>) — §2.1–2.2、§5.12.2 的 DeepStack 消融。定位 DeepStack、时间戳与视觉层注入，对照仅输入拼接、多层视觉信息注入及时序位置表示。

- **原文图源** [neural networks - What are the major layers in a Vision Transformer? - Artificial Intelligence Stack Exchange](<https://images.openai.com/static-rsc-4/nJ124JV1xUNf4e6OjJd-FMmDssFU9weoDY28gfLNpPad7maN1DgeVylhkhGOC-3ZAxz6PDK9qmSGdNA4CZEqyAmeQ972x_mhMCMcqrshr1Fc0P5XqgJQj0JpF0TfxqiQ33eeDqGPqk1JSWf_obUGHwvtGhKJkhHL2phpLzFiEa8?purpose=inline>) — 原文「1. 多模态信息表示（Multimodal Representation）」中的图源或展示入口。

- **原文图源** [Paper reading | ViViT: A Video Vision Transformer](<https://images.openai.com/static-rsc-4/wg_PdquiDHMAVzbDJrEs6-CMbF9Cdd-St4_rPbp_8v1iB5YBQuwl9JMG1yq5lp1dY2Ddw8oYvyasmjoYbVcQzpclf1bj4Uzdzcqu0lGTRrFtW2muxQ-iftc0kIWNfhXHYmjeL8b2duZKTKBWaAsQhSVdjWB_42CQ2Ryo21niYac?purpose=inline>) — 原文「1. 多模态信息表示（Multimodal Representation）」中的图源或展示入口。

- **原文图源** [Institute for Applied AI - KI im Audiobereich - Teil 1: Grundlagen der Signalverarbeitung und Audio-Features für Machine Learning](<https://images.openai.com/static-rsc-4/O-O2qGQjfUfVL_8bJY9Y1KflaK8hM5h42Hav46kEJ5rP_e_IJ9AmG4M3MkahcBL9ifycOlNwuk11wqeA1KOQ_ijVd_CkVTvlnqVTOHdQzMpvzXKJX8ke5xk2-T9OckHKTzMzX1y3ZER67UWT0Qas-SJRp8TPwNe0OFP3BUwNB-c?purpose=inline>) — 原文「1. 多模态信息表示（Multimodal Representation）」中的图源或展示入口。

- **原文图源** [VAR:Visual Autoregressive Modeling: Scalable ImageGeneration via Next-Scale Prediction 论文解读_visual autoregressive modeling: scalable image gen-CSDN博客](<https://images.openai.com/static-rsc-4/d3AXxF8CsVfpvtrImzMpbkHe5wnURrDoH_CBpcCUYt0jbsQQSA12Ngfc8bcnfSjgdZf0JOZY0IQ0E2KQOebiycz7nprn6oIa2WSvSYi0R91yMwO_0Gfs568U1rZ5mod0agHdxBrXSNvt0orAw5pPwM4bgDoK9Jyfxk_oKn4v7xU?purpose=inline>) — 原文「1. 多模态信息表示（Multimodal Representation）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「架构 C：多层视觉特征注入」中的图源或展示入口。

- **原文图源** [LLaVA-NeXT: What Else Influences Visual Instruction Tuning Beyond Data?](<https://images.openai.com/static-rsc-4/BHsHAxr-TkkPki66ohXrkVJc7tKpNBDa0bGlXRyDGtSBCpDmEMdF-6ty4vLMXYPod8FLxIroo65TElmxtsUvlFy0IyxKYWe5DjlhCwhTnlts1aAktZxFm5oppCWI1WiR01rAPjrpkrW4tYkeT5xWxVLmOs9hoKE-QUcSRwavhSo?purpose=inline>) — 原文「4. 高分辨率与长视频建模（High-Resolution & Long Video）」中的图源或展示入口。

- **原文图源** [Understanding Multimodal LLMs - by Sebastian Raschka, PhD](<https://images.openai.com/static-rsc-4/tpHdsrdQbZNNlvezL02_4eYqueIfDlisEnKAZrz8_qC-wo1_jI2ZZGeIY1G9_6zp6JBg5O3-pw5C6XxO_cpN8V2Q-h3ys9crVQMOjnh5scSgT-gYXmWNneP9v0ZXbju6569SUQuob1BrR1ihAR8upWbzKZpGnURO-NHQN8TNY9s?purpose=inline>) — 原文「4. 高分辨率与长视频建模（High-Resolution & Long Video）」中的图源或展示入口。

- **原文图源** [Multimodal learning with next-token prediction for large multimodal models | Nature](<https://images.openai.com/static-rsc-4/_4K7PGy70HFEJNrcGLyZtGob4c_9KAESsqksclipWVgLlFfggq9_9HLrs-E8VlUvJ7sMZoVYJ6FPz0Fg2aI684v5z27BCFTBfZnR75l-h9I5aQmzJXzP9n-KR4QcoFI9Q9qlJ8aJkkVflznL2qy196r_Zbbzo1w7fIYaT_L6cm8?purpose=inline>) — 原文「6. 理解与生成统一架构（Unified Multimodal Models）」中的图源或展示入口。

- **原文图源** [DeepSeek Janus Pro Image Generator: Multimodal Image Model Breakdown](<https://images.openai.com/static-rsc-4/xWNrx64YckcD6TcGCjVbvOoHmTilBrOQBxfT0N62OV4zCQe_KagBirW900YUISiRzer4pDLachKJDWrYBTbCBGQBTgUnXFZDFHod3B_x99s5jdkB1dbp99-2BR4iSRKKsniX0ZsPj0rz0J6aejeGN-lHs8c2tX8KmGW2TF2pXM0?purpose=inline>) — 原文「6. 理解与生成统一架构（Unified Multimodal Models）」中的图源或展示入口。

- **原文图源** [Model Notes - DL Notes](<https://images.openai.com/static-rsc-4/-Q1fnqbyaVjfZn8HFy9FP8rV48MQiPYE25b53xpC-RJ8SK_Ytqhed5YLA8BTR-ZR9fxC2QMxYWFqRlP-lqGfU0P3REwQMb7Nz1n5gMc0pALFEQIl6ekonpIE3Zxl29OVwgBjlIvJweTMv3nm6L8fV_l-ke2trxyaIvIFENtP9fs?purpose=inline>) — 原文「6. 理解与生成统一架构（Unified Multimodal Models）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://github.com](<https://www.google.com/s2/favicons?domain=https://github.com&sz=32>) — 原文「7. 多模态模型计算分析（Multimodal Computation）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://www.nature.com](<https://www.google.com/s2/favicons?domain=https://www.nature.com&sz=32>) — 原文「我比较看好的五个技术趋势」中的图源或展示入口。

- **原文图源** [\[Paper Reading\] Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model - fariver - 博客园](<https://images.openai.com/static-rsc-4/XXSFixA2BXOF5l3cZoW7-lEy93obMtYENUtm-Q-wPAvkojt12AtHW-2y3WNgZAoa7jugATGwDqjBxDCN8W3uDMYDH7-9kL6zqrLmWCqHgiWwKVzxsMNOrJ6DzSpc6HGKmW8aewldOpgLrdx77soLerrZfCIQp_E1CuXrWRK9uSs?purpose=inline>) — 原文已有资料入口，结合所在段落阅读。
