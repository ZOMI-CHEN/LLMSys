<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.6 参考大模型

我建议这一节的核心问题定义为：

> 面向未来的大模型系统，如何建立一组统一、可计算、可扩展的参考大模型，使不同模型架构、训练方法、推理引擎及硬件系统能够在相同的技术基准下进行分析与比较？

## 重新定义 LLMSys 参考模型体系

我建议采用 **2 个基础 Backbone + 3 类模态扩展 + 1 套统一工作负载** 的设计，而不是针对每一种大模型重新定义一套独立的参数体系。

两个基础模型在全书保持稳定，其他模型通过增加 Encoder、Projector、Generation Head、Diffusion Transformer 等模块进行扩展。

图 1.6-1：LLMSys 参考大模型家族。两个基础语言模型承担共享的语义理解与推理功能，其他模态通过专用计算模块进行扩展。

![LLMSys 参考大模型家族。两个基础语言模型承担共享的语义理解与推理功能，其他模态通过专用计算模块进行扩展](images/ScreenShot_2026-12-06_142750_462@2x.png)

建议全书统一使用以下命名：

| 参考模型                 | 模型架构                         | 主要研究对象        |
| -------------------- | ---------------------------- | ------------- |
| **LLMSys-50B**       | Dense Transformer            | 密集计算、训练与推理    |
| **LLMSys-500B-A40**  | MoE Transformer              | 稀疏计算、专家并行、通信  |
| LLMSys-50B-Omni      | Dense + 多模态模块                | 图文、视频、语音理解与交互 |
| LLMSys-500B-A40-Omni | MoE + 多模态模块                  | 大规模多模态理解与推理   |
| LLMSys-Video         | LLM + DiT + Video VAE        | 视频生成与时空计算     |
| LLMSys-World         | LLM + Dynamics + Action Head | 世界模型与具身智能     |

这里需要特别明确：**50B 和 500B-A40 表示基础语言 Backbone 的参数规模，并不代表扩展后的整个多模态模型仍然只有这些参数。**

例如，一个使用 50B Backbone、2B 视觉编码器和 20B DiT 的视频生成系统，仅这三部分就有 72B 参数。

这样可以避免后续章节在计算显存、模型规模与硬件需求时出现口径冲突。

## 推荐正文结构

我建议 1.6 正文设置六个二级标题。

| 正文结构        | 核心内容                    | 写作权重 |
| ----------- | ----------------------- | ---- |
| 参考模型的设计原则   | 2028 年模型规模、统一技术基准       | 10%  |
| Dense 参考大模型 | 50B 架构、张量与参数规格          | 20%  |
| MoE 参考大模型   | 500B-A40 架构、专家与压缩机制     | 25%  |
| 多模态参考大模型    | 模态编码、融合、理解与语音           | 15%  |
| 视频生成与世界模型   | DiT、Video VAE、时空计算与动作生成 | 20%  |
| 统一工作负载与计算口径 | 训练、推理、Agent 与系统映射       | 10%  |

不建议将硬件配置、Roofline、通信算法等内容在本节展开，因为这些都是后面硬件篇和软件篇需要重点解决的问题。

本节的重点是**把模型定义清楚，把账算清楚，把后续章节需要的输入条件准备好。**

## 参考模型的设计原则

开篇不建议直接进入 Dense 和 MoE 的模型参数，而是先解释为什么《大模型系统》需要建立自己的参考模型。

当前大模型架构变化很快，不同模型在参数规模、注意力机制、专家数量、激活比例、上下文长度和数据精度上均存在差异。如果每一章都使用不同的实际模型进行分析，很难建立统一的系统认知。

例如，训练章节使用 Llama，通信章节使用 DeepSeek，推理章节使用 Qwen，到了多模态章节再使用其他模型，读者很难将不同章节中的计算量、显存和通信量联系起来。

### 面向 2028 年的模型规模假设

#### LLMSys 模型规模设计目标

2026 年设计起点与 2028 年参考规格，并非行业实测统计或确定性预测

这里不是预测 2028 年最大的模型会有多大，而是选择具有代表性、适合系统教学及工程分析的模型。

50B Dense 代表相对规则的密集计算架构，500B-A40 MoE 代表以存储容量、稀疏激活和跨设备通信换取模型容量的计算架构。

### 参考模型需要满足的原则

- **可计算**：所有模型参数必须能通过张量形状推导，而不是直接指定一个参数量。
- **可复现**：模型能够通过配置文件和 PyTorch 结构代码进行实例化，至少支持缩小版验证。
- **可扩展**：支持多模态、视频生成、语音及世界模型等任务。
- **可比较**：具备统一的输入长度、输出长度、Batch Size、数据精度和计算口径。
- **可演进**：允许替换 Attention、Embedding、Residual、MoE 等模块，但需要通过版本化管理，不能在不同章节随意修改基础规格。

在技术趋势上，Qwen3-Next 已经采用混合注意力与高稀疏 MoE 架构，Qwen3.8-Flash-Next 又进一步引入了 N-gram Embedding。这些公开技术可以作为面向 2028 年架构设计的依据，但不意味着参考模型必须完全复制某一实际模型。

[image](https://www.google.com/s2/favicons?domain=https://qwen.ai\&sz=32)

qwen.ai+1

## LLMSys-50B Dense 参考大模型

### 模型结构

我建议 Dense 模型仍然以 Decoder-only Transformer 为基础，但在结构设计上预留混合注意力、外部条件记忆及多模态输入接口。

不建议将所有前沿技术同时堆叠到基础版本中，否则后面的章节很难分别分析每一项技术带来的变化。

图 1.6-2：50B Dense 基础架构。蓝色为主要计算模块，绿色为运行时状态，黄色为扩展的条件记忆，虚线紫色为可替换架构。

![50B Dense 基础架构。蓝色为主要计算模块，绿色为运行时状态，黄色为扩展的条件记忆，虚线紫色为可替换架构](images/ScreenShot_2026-12-06_142730_381@2x.png)

### 建议模型规格

下面提供一套接近 50B、且能够通过矩阵形状进行校验的候选配置。

| 模型配置                | 符号            | LLMSys-50B |
| ------------------- | ------------- | ---------- |
| Transformer 层数      | \\(L\\)       | 48         |
| 隐藏维度                | \\(d\\)       | 8,192      |
| FFN 中间维度            | \\(d\_{ff}\\) | 34,816     |
| Query Heads         | \\(H_q\\)     | 64         |
| KV Heads            | \\(H\_{kv}\\) | 8          |
| Head Dimension      | \\(d_h\\)     | 128        |
| Vocabulary Size     | \\(V\\)       | 131,072    |
| Attention           | —             | GQA        |
| Position Encoding   | —             | RoPE       |
| FFN                 | —             | SwiGLU     |
| Normalization       | —             | RMSNorm    |
| Embedding / LM Head | —             | 权重共享       |
| 参考上下文长度             | —             | 128K       |
| 扩展上下文目标             | —             | 1M         |
| Backbone 参数量        | —             | 约 49.39B   |

这里的 128K 和 1M 是供系统分析使用的设计目标，不是已经经过训练和能力验证的上下文长度。

### 模型参数量校验

本节应该第一次向读者展示，大模型的参数量是怎样从张量形状计算出来的。

对于 GQA：

\\[ P\_{\text{Attn}} =2d^2+2dH\_{kv}d_h \\]

对于 SwiGLU：

\\[ P\_{\text{FFN}}=3dd\_{ff} \\]

整个基础模型的参数量近似为：

\\[ P\_{\text{Dense}} =Vd+L(P\_{\text{Attn}}+P\_{\text{FFN}}) \\]

暂时忽略归一化等少量参数，得到：

**49.39B**

LLMSys-50B Backbone 参数组成

Dense FFN

**41.07B**

83.2%

Attention

**7.25B**

14.7%

Token Embedding

**1.07B**

2.2%

这张图在第一章就可以建立一个重要的系统认知：

**Attention 并不一定占据模型参数的大部分，但可能在长上下文场景中占据非常大的计算量和访存开销。**

后面分析 Attention 加速、FFN 算子、Tensor Parallel、量化与权重搬运时，都能够回到这张图。

### 基础架构与先进架构的关系

建议在规范中同时保留基础配置和架构变体：

| 配置           | Attention 组织           | 用途                  |
| ------------ | ---------------------- | ------------------- |
| Dense-Base   | 48 层 GQA               | 基础计算与标准 Transformer |
| Dense-Hybrid | 36 层 Linear + 12 层 GQA | 混合架构、State Cache    |
| Dense-Sparse | 部分稀疏 Attention         | 长上下文计算              |
| Dense-Memory | 增加 N-gram Memory       | 条件记忆与异构存储           |

注意，更换 Attention 结构后，参数量和 FLOPs 需要重新校验，不能默认所有变体仍然严格等于 49.39B。

这样既能保持第一章的模型简单，又能够很好地衔接 2.4 Attention 演进和 2.5 Linear Attention 的技术内容。

## LLMSys-500B-A40 MoE 参考大模型

MoE 模型不应该只是将 Dense 模型的 FFN 换成 MoE FFN。

它还应该承担全书对稀疏激活、专家并行、动态负载均衡、KV Cache 压缩以及异构存储等系统问题的分析。

### 模型结构

图 1.6-3：500B-A40 MoE 参考架构。紫色专家表示被选中的部分路由专家，黄色表示始终参与计算的共享专家，绿色表示压缩后的 KV Cache。

![500B-A40 MoE 参考架构。紫色专家表示被选中的部分路由专家，黄色表示始终参与计算的共享专家，绿色表示压缩后的 KV Cache](images/ScreenShot_2026-12-06_142713_296@2x.png)

### 建议模型规格

| 模型配置                   | LLMSys-500B-A40  |
| ---------------------- | ---------------- |
| Transformer 层数         | 64               |
| Hidden Size            | 6,144            |
| Query Heads            | 48               |
| Q LoRA Rank            | 1,536            |
| KV Latent Rank         | 512              |
| QK NoPE Head Dimension | 128              |
| QK RoPE Head Dimension | 64               |
| Value Head Dimension   | 128              |
| 每层路由专家数量               | 128              |
| 每层共享专家数量               | 1                |
| 每 Token 激活路由专家         | 8                |
| 单专家 FFN Dimension      | 3,264            |
| Vocabulary Size        | 131,072          |
| Attention              | MLA              |
| FFN                    | Fine-grained MoE |
| Backbone 总参数量          | 约 502B           |
| 激活参数量                  | 约 40B            |

这一套配置是新提出的候选方案，并非某个已有公开模型的配置。

与 Dense 模型相比，MoE 模型采用更多的层数、相对较小的 Hidden Size 和专家 FFN 维度，通过大量专家扩展模型容量。

### 总参数与激活参数校验

单个 SwiGLU Expert 的参数量为：

\\[ P_e=3dd_e \\]

代入模型参数：

\\[ P_e=3\times6144\times3264 \approx60.16\text{M} \\]

专家总参数量：

\\[ P\_{\text{Experts}} =64\times129\times P_e \approx496.70\text{B} \\]

每 Token 激活的专家参数量：

\\[ P\_{\text{Active Experts}} =64\times(8+1)\times P_e \approx34.65\text{B} \\]

再加上 MLA、Embedding、Router 和归一化等参数，便可以得到约 502B 总参数、40B 激活参数。

#### MoE 总参数与激活参数

![MoE 总参数量和单 Token 激活量对照](images/ScreenShot_2026-12-06_142657_542@2x.png)

这里要明确两个重要概念：

**MoE 节省的是单 Token 的激活计算量，而不是模型全部权重的存储容量。**

而且当 Batch Size 增大后，不同 Token 可能激活不同专家，实际一次 Batch 所访问的专家权重可能远大于 40B 对应的权重。

这个问题正好可以贯穿后面的专家并行、All-to-All 通信、推理调度及 MoE 推理加速章节。

### N-gram Embedding 与条件记忆

按照此前 LLMSys 的模型设计方向，我建议保留约 80B 参数容量的 N-gram Memory 作为两个基础模型的共同扩展模块。

图 1.6-4：N-gram 条件记忆通过稀疏查表和门控融合补充模型表示，而非将全部记忆参数参与矩阵乘法。

![N-gram 条件记忆通过稀疏查表和门控融合补充模型表示，而非将全部记忆参数参与矩阵乘法](images/ScreenShot_2026-12-06_142644_852@2x.png)

这里必须单独核算参数口径，否则将产生很大的误解。

| 参数统计                | Dense     | MoE       |
| ------------------- | --------- | --------- |
| Backbone 参数         | 49.39B    | 约 502B    |
| N-gram Memory Table | 80B       | 80B       |
| 基础模型扩展后的总参数         | 约 129.39B | 约 582B    |
| 每 Token 激活参数        | 另计稀疏查表与投影 | 另计稀疏查表与投影 |

建议 50B 和 500B-A40 的名称继续表示 Transformer Backbone 规模，而 Memory Table、视觉编码器、生成网络均通过扩展参数单独核算。

80B 记忆表的哈希桶数量、N-gram 阶数、Embedding 维度及插入层仍然需要进一步冻结。这里不应该凭空指定为已经完成设计的规格。

## LLMSys-Omni 多模态参考大模型

这一部分建议不要仅仅定义一个传统的 VLM，而应该直接面向 **Omni-modal Model（全模态模型）** 进行设计。

因为 2028 年的大模型很可能不仅可以理解文本、图片、音频和视频，还需要进行跨模态推理、实时语音交互以及多种模态的输出生成。

但从系统角度来看，不同模态依然具有不同的数据表示、计算过程和运行时状态，不应该为了追求架构统一而忽略这些差异。

### 多模态模型总体架构

图 1.6-5：LLMSys-Omni 全模态参考模型，使用 Dense 或 MoE Backbone，并通过专用 Encoder、Projector 和 Generator 支持多种模态。

![LLMSys-Omni 全模态参考模型，使用 Dense 或 MoE Backbone，并通过专用 Encoder、Projector 和 Generator 支持多种模态](images/ScreenShot_2026-12-06_142614_000@2x.png)

这类架构可以参考 JanusFlow、BAGEL 和 Cosmos 3 等公开研究。JanusFlow 探索自回归语言模型与 Rectified Flow 的结合；BAGEL 探索统一多模态理解与生成；Cosmos 3 则采用理解与扩散生成并行的 Mixture-of-Transformers 架构。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2

不过 LLMSys 不需要完整复制这些模型，而是抽象其中具有系统分析价值的组成部分。

### 多模态模型参考规格

建议首先固定下面一组候选参数。

| 模块                  | 参考配置                                | 参数规模预算 |
| ------------------- | ----------------------------------- | ------ |
| Language Backbone   | 50B 或 500B-A40                      | 已定义    |
| Vision Encoder      | ViT，Patch Size 14                   | 2B     |
| Vision Projector    | Spatial Merge + MLP                 | 单独计算   |
| Video Encoder       | 共享 Vision Encoder + Temporal Module | 额外 1B  |
| Audio Encoder       | Mel / Codec + Transformer           | 1B     |
| Audio Talker        | 自回归音频 Token 生成                      | 3B     |
| Audio Codec Decoder | 音频解码与波形重建                           | 单独计算   |
| Position Encoding   | Multimodal RoPE                     | —      |

这些扩展模块的参数量目前是预算值，尚未达到 Dense 和 MoE Backbone 那样的张量级校验程度。后续需要根据各自的层数和宽度冻结。

建议将图像与视频 Encoder 尽可能共享，避免引入过多完全独立的参考模型。

### 用一个实际例子建立多模态计算认知

例如用户输入：

> 观看这段视频，分析其中的人物动作，并用语音回答。

模型将经历：

![视频和文本经过编码与合并后形成多模态 Prefill 序列](images/ScreenShot_2026-12-06_142600_032@2x.png)

假设每帧图像分辨率为 224×448，Patch Size 为 14，则每帧产生 512 个视觉 Patch Token。32 帧经过 2×2 空间合并后，得到 4,096 个视觉 Token。

不考虑额外的特殊 Token，整个模型的 Prefill 序列长度就是 4,352。

这比仅仅列出一个「多模态模型 60B」更有意义，因为后面的章节可以继续使用这个例子分析：

- Vision Encoder 的计算量；
- 多模态 Token 带来的 Prefill 计算量增长；
- 多模态 KV Cache 容量；
- Encoder-Prefill-Decode 分离部署；
- 音频流式生成与实时延迟。

## 视频生成与世界模型

这是原始大纲中最需要补充的内容。

但我不建议强行让 50B Dense 或 500B-A40 MoE 的因果自回归 Transformer 直接承担所有视频生成计算。

视频生成的计算核心通常是时空 Latent 上的 Diffusion Transformer 或 Flow Matching Transformer，其计算模式与 LLM Decode 存在本质差异。

比较合理的做法是：

**LLM Backbone 负责语义理解、场景规划、条件构建；DiT Backbone 负责视觉时空生成。**

### LLMSys-Video 参考架构

图 1.6-6：LLM-conditioned Video DiT。基础语言模型提供语义条件，视频 DiT 通过多步迭代生成连续时空 Latent，最后由 Video VAE 重建视频。

![LLM-conditioned Video DiT。基础语言模型提供语义条件，视频 DiT 通过多步迭代生成连续时空 Latent，最后由 Video VAE 重建视频](images/ScreenShot_2026-12-06_142545_878@2x.png)

### 视频生成模型的拟定规格

建议在两个 LLM Backbone 之外，增加一个独立的 20B Video DiT 作为参考生成网络。

| 模型配置                      | 参考规格          |
| ------------------------- | ------------- |
| Video DiT 参数目标            | 20B           |
| Transformer 层数            | 40            |
| Hidden Size               | 6,144         |
| Attention Heads           | 48            |
| Head Dimension            | 128           |
| SwiGLU FFN Dimension      | 18,432        |
| Video VAE Latent Channels | 16            |
| 时间压缩倍率                    | 4             |
| 空间压缩倍率                    | 8×8           |
| Latent Patch Size         | 1×2×2         |
| 基础视频分辨率                   | 1280×720      |
| 帧率                        | 24 FPS        |
| 参考生成时长                    | 5 秒           |
| Denoising Steps           | 20 / 30 / 50  |
| 生成目标                      | Flow Matching |

其中，如果采用每层一个标准 Self-Attention 和一个 SwiGLU FFN，则核心 Transformer 参数为：

\\[ 40(4d^2+3dd\_{ff})\approx19.63\text{B} \\]

再加上时间步编码、条件投影、输出投影及条件调制参数，形成约 20B 级别的模型。额外的独立 Cross-Attention 层若被采用，必须重新计入参数量。

### 视频生成的工作负载仿真

视频生成最重要的不是简单比较模型参数量，而是建立视频长度、分辨率、Latent 压缩率与计算量之间的关系。

假设输出视频的形状为：

\\[ X\in\mathbb{R}^{T\times H\times W\times3} \\]

经过 Video VAE 压缩与 Patchify，视频 Token 数量近似为：

\\[ N_v= \left\lceil\frac{T}{c_t p_t}\right\rceil \left\lceil\frac{H}{c_h p_h}\right\rceil \left\lceil\frac{W}{c_w p_w}\right\rceil \\]

其中 \\(c\\) 表示 VAE 压缩倍率，\\(p\\) 表示 Latent Patch Size。

下面是可以直接用于本节的交互式计算仿真。

#### Video DiT 计算负载仿真

20B 级 DiT · VAE 4×8×8 压缩 · Latent Patch 1×2×2

![Video DiT 的潜变量网格、去噪步数与理论 FLOPs](images/ScreenShot_2026-12-06_142514_438@2x.png)

这是公式驱动的理论计算仿真，不是实际模型性能测试。忽略 VAE、LLM 条件生成、通信、CFG 额外分支及算子效率；采用全局 Attention 作为计算参考，实际时空稀疏或分解 Attention 会改变曲线。

这样的仿真比直接给一张视频生成 FLOPs 曲线更适合 LLMSys，因为读者能够改变参数，观察模型计算负载随视频时长和分辨率变化的规律。

### LLMSys-World 世界模型

世界模型可以在上述多模态模型和 Video DiT 的基础上进一步扩展，而不必再从零定义一套数百 B 参数的模型。

图 1.6-7：世界模型参考架构。共享语义 Backbone、未来状态预测模块和动作生成模块共同组成环境交互闭环。

![世界模型参考架构。共享语义 Backbone、未来状态预测模块和动作生成模块共同组成环境交互闭环](images/ScreenShot_2026-12-06_142452_755@2x.png)

世界模型这里仅定义结构接口，保留两种技术路径：

| 技术路径                    | 预测对象         | 参考模块                           |
| ----------------------- | ------------ | ------------------------------ |
| Generative World Model  | 未来图像、视频及物理状态 | Video DiT                      |
| Latent Predictive Model | 未来隐空间状态      | JEPA-style Predictor           |
| Vision-Language-Action  | 连续或离散动作      | Action Transformer / Flow Head |

NVIDIA Cosmos 公开的技术路线也体现了世界生成、物理推理和动作生成逐渐统一的方向。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+1

但世界模型的技术路线还没有完全收敛，因此在第一章不宜锁死某个具体实现。详细算法留到 2.10 新架构与预测式学习、2.11 世界模型与具身智能中展开。

## 统一工作负载与计算口径

这是 1.6 与后面十几个章节建立联系的关键。

我建议除了统一模型规格之外，再统一一组标准工作负载（Reference Workloads）。否则即使模型参数相同，不同章节使用的 Batch Size、输入长度和输出长度不同，也无法直接比较。

### 全书统一参考工作负载

| ID  | 工作负载         | 默认参考配置                        | 主要系统问题             |
| --- | ------------ | ----------------------------- | ------------------ |
| W01 | 大模型预训练       | 20T Tokens，Seq 8K             | 算力、并行、通信           |
| W02 | 长上下文训练       | Seq 128K                      | 激活显存、CP            |
| W03 | SFT 后训练      | Seq 8K                        | Loss Mask、Packing  |
| W04 | RL 后训练       | Group 16，Rollout 8K           | 训练推理协同             |
| W05 | 长上下文 Prefill | 32K / 128K / 1M               | Attention、KV Cache |
| W06 | 云端 Decode    | Batch 32–256                  | 吞吐、权重复用            |
| W07 | 边缘 Decode    | Batch 1–4                     | 带宽、延迟、量化           |
| W08 | Agent 长任务    | 32 轮模型调用                      | 上下文、工具、Memory      |
| W09 | 多模态理解        | 32 Frames + 256 Text Tokens   | Encoder、EPD 分离     |
| W10 | 实时语音交互       | 流式 Audio Token                | 首包延迟、实时率           |
| W11 | 视频生成         | 720p、5s、24 FPS、30 Steps       | 时空计算、DiT           |
| W12 | 世界模型与动作      | Observation-Action Trajectory | 闭环延迟、状态预测          |

以上都是候选参考工作负载，而非对真实业务分布的统计。实际分析可以修改参数，但应标注基于哪一个工作负载变体。

尤其需要注意，50B Dense 和 500B MoE 不代表能够直接部署到所有边缘设备。边缘场景应进一步区分量化部署、模型蒸馏、分层卸载和边缘服务器部署。

### 统一模型存储容量

#### 模型权重存储容量

![计入 N-gram Memory 的 Dense 与 MoE 理想 BF16 权重容量](images/ScreenShot_2026-12-06_142441_111@2x.png)

十进制 GB，仅计算理想化权重容量。未包含量化 Scale、KV Cache、运行时 Workspace、训练优化器状态或其他模态模块。实际 Memory Table 也可以采用独立精度。

**3. 统一 KV Cache 容量**

Dense GQA 模型的每 Token KV Cache 容量为：

\\[ M\_{\text{GQA}}=2LH\_{kv}d_hb \\]

MoE MLA 模型的压缩缓存容量为：

\\[ M\_{\text{MLA}}=L(d_c+d_r)b \\]

其中 \\(b\\) 是每个元素的存储字节数。

#### KV Cache 容量与上下文长度

![GQA 与 MLA 的 KV Cache 容量随上下文长度变化](images/ScreenShot_2026-12-06_142418_976@2x.png)

假设所有层采用对应注意力结构，所有序列长度相同，无 Prefix Sharing、分页碎片或缓存淘汰；MLA 使用压缩 Latent 与共享 RoPE Key 存储，而非展开后的 K/V。

这个例子可以让读者在第一章就认识到：**模型参数量与 KV Cache 容量没有必然的正比关系。** 500B MoE 模型的权重容量可以是 50B Dense 的十倍，但在这套参考架构中，其 KV Cache 容量反而更小。

### 统一训练计算量

对于基础自回归模型，可以先使用经典的近似计算公式：

\\[ C\_{\text{train}}\approx6P\_{\text{matmul}}D \\]

其中：

- \\(P\_{\text{matmul}}\\)：实际参与矩阵乘法的参数规模；
- \\(D\\)：训练 Token 数；
- 系数 6 对应近似的前向计算与反向计算。

以 20T Tokens 为例，使用标称参数规模进行粗略估算：

| 指标               | 50B Dense              | 500B-A40 MoE           |
| ---------------- | ---------------------- | ---------------------- |
| 标称总参数            | 50B                    | 500B                   |
| 标称激活参数           | 50B                    | 40B                    |
| 训练 Token         | 20T                    | 20T                    |
| 近似训练 FLOPs       | \\(6.0\times10^{24}\\) | \\(4.8\times10^{24}\\) |
| BF16 Backbone 权重 | 约 100GB                | 约 1TB                  |

这里的 6PD 只适合作为一阶估算，不包括长上下文 Attention 的额外计算量、重计算、路由、负载不均衡和通信等成本。N-gram 查表也不能直接套用 6PD。

实际全书计算应该使用逐层、逐算子的精确口径。

### 统一 Decode 与通信量

本节还应给出几个最基本的系统计算关系，但不需要展开详细优化。

| 系统指标            | 基础计算口径                                      |
| --------------- | ------------------------------------------- |
| 权重容量            | 总参数 × 每参数字节数                                |
| Decode 权重访问量    | 每步实际访问权重 × 存储精度                             |
| KV Cache 容量     | 每 Token 缓存字节 × 有效序列长度                       |
| KV Cache 读取量    | 由注意力访问范围和实际缓存布局决定                           |
| 训练计算量           | 各算子 Forward + Backward FLOPs                |
| 激活显存            | 保留的中间张量及其数据精度                               |
| MoE Dispatch 通信 | Token 数 × Top-k × Hidden Size × 字节数 × 跨设备比例 |
| 视频生成计算量         | 每个去噪步骤的计算量 × Steps                          |
| Agent 计算量       | 多轮模型调用、环境交互及状态处理成本之和                        |

尤其是 Decode 的权重访问量不能简单地认为是每个 Token 都读取全部激活参数。Batch 内的权重复用、专家重叠和片上缓存都会影响实际访问量。

## 参考资料的调整建议

你原来的 reference 资料在系统计算和基础 Transformer 方面已经比较完整，但需要新增多模态、条件记忆、视频生成和世界模型的技术依据。

另外，按照 LLMSys 此前的模型设计方向，我建议不再将 DeepSeek-V3 作为 500B-A40 的主要公开模型对照。

| 技术方向               | 建议参考资料                                                                                                                                                        | 主要用途                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ |
| Dense Transformer  | [Llama 3 Technical Report](https://arxiv.org/abs/2407.21783?utm_source=chatgpt.com)                                                                           | 模型参数与基础结构                |
| Hybrid Transformer | [Qwen3-Next](https://qwen.ai/blog?id=qwen3-next\&utm_source=chatgpt.com)                                                                                      | 混合注意力、State Cache        |
| 条件记忆               | [Qwen3.8-Flash-Next](https://www.alibabacloud.com/blog/qwen-3-8-flash-next-a-new-architecture-towards-ultimate-cost-efficiency_603501?utm_source=chatgpt.com) | N-gram Embedding         |
| Fine-grained MoE   | [DeepSeekMoE](https://arxiv.org/abs/2401.06066?utm_source=chatgpt.com)                                                                                        | 专家细粒度划分                  |
| 多模态理解与生成           | [Janus Series](https://github.com/deepseek-ai/janus?utm_source=chatgpt.com)                                                                                   | 共享语言 Backbone            |
| 统一多模态生成            | [BAGEL](https://bagel-ai.org/?utm_source=chatgpt.com)                                                                                                         | 多模态理解与生成融合               |
| 自回归多模态             | [Emu3](https://www.nature.com/articles/s41586-025-10041-x?utm_source=chatgpt.com)                                                                             | 统一 Next-token Prediction |
| 视频与世界模型            | [NVIDIA Cosmos](https://developer.nvidia.com/blog/advancing-physical-ai-with-nvidia-cosmos-world-foundation-model-platform?utm_source=chatgpt.com)            | Video DiT、视频压缩           |
| 全模态世界模型            | [Cosmos 3 Architecture](https://huggingface.co/docs/diffusers/main/api/pipelines/cosmos3?utm_source=chatgpt.com)                                              | MoT、理解与生成分支              |
| 训练系统分析             | [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook?utm_source=chatgpt.com)                                                     | 显存、计算、并行与通信              |
| 基础计算口径             | [Stanford CS336](https://stanford-cs336.github.io/spring2025/?utm_source=chatgpt.com)                                                                         | 参数、FLOPs 与训练效率           |
| 系统性能               | [Roofline Model](https://escholarship.org/uc/item/78h8v7mr?utm_source=chatgpt.com)                                                                            | 算力与带宽分析                  |

这里的论文和公开技术报告是模型设计的技术依据，不应将正文写成模型演进综述。

## 最终推荐 PLAN

以下是我建议正式采用的章节规划。

**大纲范围**　面向 2028 年计算需求的参考模型体系：LLMSys-50B Dense Transformer、LLMSys-500B-A40 MoE Transformer；模型结构、张量形状、总参数与激活参数；GQA、MLA、Hybrid Attention、N-gram Embedding 与条件记忆；基于共享语言 Backbone 的多模态理解与生成、Video DiT、世界模型与动作生成；统一训练、推理、Agent 和多模态工作负载，以及计算量、存储量和通信量的分析口径。

### 参考模型的设计原则

面向 2028 年的代表性模型规模；Dense 与 MoE 的计算特征；统一 Backbone、模态扩展与参考工作负载；模型配置的可计算性、可复现性、可扩展性与版本管理。

### Dense 参考大模型

LLMSys-50B 的总体结构；Token Embedding、RMSNorm、GQA、RoPE、SwiGLU、Residual 与 LM Head；模型张量形状和参数量校验；Hybrid Attention 与 State Cache 扩展；N-gram Embedding 接口。

### MoE 参考大模型

LLMSys-500B-A40 的总体结构；Multi-head Latent Attention、KV 压缩、细粒度专家、Router、Top-k 与共享专家；总参数和激活参数校验；不同 Batch 下的专家访问特征；N-gram 条件记忆与独立存储容量。

### 多模态参考大模型

LLMSys-Omni 的图像、视频、音频 Encoder 与 Projector；空间与时间 Token 压缩；多模态交错序列、位置编码与共享语义 Backbone；语言输出、Audio Talker 与生成模块；从原始多模态数据到 Backbone Token 的计算负载。

### 视频生成与世界模型

LLMSys-Video 的语言 Backbone、语义条件、Video DiT、Flow Matching、时空 Latent 与 Video VAE；视频分辨率、帧率、时长、压缩倍率和去噪步数的计算关系；LLMSys-World 的状态表示、未来状态预测、动作生成及环境反馈。

### 统一工作负载与计算口径

预训练、长上下文训练、SFT、RL 后训练、长上下文 Prefill、云端大 Batch Decode、边缘小 Batch Decode、Agent 长任务、多模态理解、实时语音、视频生成与世界模型工作负载；统一参数容量、计算量、激活显存、KV Cache、State Cache、权重访问及通信量的统计口径。

**贯穿模型写作切入点**　以 LLMSys-50B 和 LLMSys-500B-A40 为共同语义 Backbone，建立从语言、多模态到视频生成和世界模型的参考架构。通过矩阵形状校验模型规模，通过公式驱动的交互式仿真分析模型存储容量、KV Cache 和时空生成计算量，为后续硬件、训练、推理与 Agent 系统章节提供统一输入条件。

统一工作负载与模型配置见 参考模型规格。

以上架构图均为针对 LLMSys 拟定的原创示意图，不是已有论文的模型结构截图。正文落地时建议统一使用白色或透明背景、相同模块配色，并将仿真移植到 Quarto 网页中。

这样以后撰写第 6 章芯片、第 7 章网络、第 8 章存储、第 12 章预训练和第 14 章推理引擎时，所有计算脚本都直接读取统一模型配置，而不需要每篇文章重新定义一次模型。

目前还有几个需要确认的规格：我没有读取你仓库中现有的 `model-spec.md`，因此上述层数、隐藏维度和专家数量是重新拟定的候选配置，不能直接覆盖原规格。80B N-gram Memory 的具体张量形状，以及多模态 Encoder、Audio Talker、Video DiT 条件融合模块的精确参数量也尚未完全校验。

我的最终建议是，将 **1.6 作为整本书的模型技术基准，而不是模型技术综述**。第一章负责定义模型，第二章负责解释模型为什么这样设计，第三章负责解释如何学习和训练，后面的硬件与软件系统章节负责分析如何高效执行。

这样才能真正发挥参考大模型贯穿整本 LLMSys 的价值。
