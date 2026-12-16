<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.10 超越传统 Transformer

## 目录大纲

**大纲范围**　从序列状态与记忆组织出发，覆盖 SSM、现代 RNN、神经记忆、动态分块、JEPA 及潜空间推理。

**贯穿模型写作切入点**　沿用 LLMSys-50B Dense 和 LLMSys-500B-A40 参考配置，比较 KV Cache、递归状态和快权重的访存。替换模型架构后单独核算参数、状态及 FLOPs。

### 超越 Transformer 的架构探索

介绍架构演进驱动力，建立统一的状态更新、状态读取与预测数学认知。

### 状态空间模型（SSM）

从连续时间与离散时间状态空间方程开始，介绍 S4、Mamba Selective SSM、Selective Scan、Mamba-2 SSD、Mamba-3 的离散化、复数状态与 MIMO。

保留并重构现有文章的 Mamba-2 内容，增加 SSM 与 Attention、MoE 混合架构案例。

### 现代循环神经网络（RNN）

简要回顾 RNN、LSTM，重点讲解 RWKV 的 Time Mixing、Channel Mixing、WKV 与矩阵状态。

介绍 RWKV-4、RWKV-5、RWKV-6、RWKV-7 的技术演进，重点分析 Generalized Delta Rule。

补充 RetNet、xLSTM。

### 神经记忆与测试时学习

从 Fast Weight 和关联记忆出发，介绍 TTT-Linear、TTT-MLP、Titans、Nested Learning 与 Hope。

重点建立 Delta Rule 与线性记忆梯度下降的数学联系。

解释神经记忆的写入、读取、遗忘，以及不同模块的更新频率。

### 动态分块与分层架构

介绍 MegaByte、BLT、H-Net。

重点解释固定分块、熵驱动动态分块、端到端可学习分块、局部编码、全局建模及局部 Decode。

分析动态信息粒度如何影响序列长度与计算成本。

### 联合嵌入预测架构（JEPA）

从观测空间预测与潜空间预测的区别开始。

介绍 Encoder、Predictor、Target Encoder、表示坍塌、EMA、Stop Gradient、SIGReg。

按照 I-JEPA、V-JEPA、V-JEPA 2、V-JEPA 2.1 的技术演进展开，同时介绍 LeJEPA 和 LeWorldModel。

不详细展开机器人控制、动作规划和 VLA，这些内容留给1.11。

### 概念预测与潜空间推理

介绍 LCM、SONAR 语义空间、Next Concept Prediction、Coconut、NextLat。

区分预测粒度、学习目标、潜空间推理和循环 Transformer。

StepJEPA 等较新的预印本作为研究展望。

### 新架构的计算与系统分析

沿用 model-spec.md V1.2，使用 LLMSys-50B Dense 和 LLMSys-500B-A40B。

建立 KV Cache、Recurrent State、Fast Weight 的容量与访存分析。

引入算术强度与 Roofline，分析 Mamba-3 MIMO、递归状态更新、动态分块和内部梯度计算。

架构替换案例必须单独说明假设，重新核算参数、状态、FLOPs，不得假定不同架构具有相同参数量、模型质量和真实推理效率。

本节重点解释 Mamba、RWKV、Titans、Nested Learning 和 JEPA。

## **一、章节定位与核心主线**

我建议将这一节定位为 **Beyond Transformer：超越传统 Transformer 的模型架构与学习范式探索**。

这一节不应该单独围绕 JEPA 展开，也不应该仅仅介绍 Mamba、RWKV 等 Transformer 替代架构，而应该从整个大模型算法架构的发展出发，回答四个核心问题：

- **计算架构**：除了 Attention，还有哪些方式可以进行大规模序列建模？
- **记忆机制**：除了 KV Cache 和固定权重，模型能否拥有动态学习的内部记忆？
- **信息组织**：除了固定 Token 序列，能否实现动态分块、分层表示与多尺度计算？
- **预测目标**：除了 Next Token Prediction，模型能否直接预测抽象语义和潜空间状态？

这四个问题共同组成了下一代大模型架构的探索方向，也是本节区别于前面九节的核心价值。

### **1.1 全局技术架构**

图 1.10-1：新型大模型架构的四个创新维度。这些维度相互交叉，可以组合使用，并非互斥的模型分类。

![新型大模型架构的四个创新维度。这些维度相互交叉，可以组合使用，并非互斥的模型分类。](images/axes.png)

建议将这张图作为整节开篇的核心概念图，后面的正文围绕四个维度逐步展开。

### **1.2 与全书其他章节的关系**

| **1.10 超越传统 Transformer**         | **如何重新设计模型的计算、记忆和学习机制？** | **架构创新** |

尤其要注意，Mamba 和 RWKV 与1.5存在数学上的交叉，这是正常的。解决方式不是删除它们，而是在1.5重点讲 Linear Attention 算子及其状态更新，在1.10重点讲完整模型架构、状态空间理论和架构演进。

## **三、各小节的详细写作方案**

### **2.10.1 超越 Transformer 的架构探索**

**核心问题：为什么还需要研究新的大模型架构？**

这一小节作为引言，不宜直接从 Mamba 或 JEPA 的论文开始，而应该从读者已经熟悉的 Transformer 出发。

传统 Transformer 在大规模语言建模中取得了非常好的效果，但随着模型的上下文长度、推理 Step 、应用范围不断扩大，其计算与学习方式也面临新的挑战。

| 当前架构的特点              | 面临的技术挑战      | 新架构探索方向          |
| -------------------- | ------------ | ---------------- |
| Attention 访问历史 Token | 长序列计算与访存成本   | SSM、RNN          |
| KV Cache 保留历史表示      | 状态持续增长       | Recurrent State  |
| 推理时主要使用固定权重          | 内部记忆更新能力有限   | TTT、Titans       |
| 固定 Tokenization      | 信息与计算粒度不匹配   | BLT、H-Net        |
| Token 级预测            | 抽象语义预测的效率    | JEPA、LCM         |
| 显式语言思维链              | 中间推理可能包含冗余表达 | Latent Reasoning |

这些问题并不意味着 Transformer 无法解决，而是表明其原有机制未必是所有任务下的最优选择。

#### **建立统一的数学认知**

建议使用状态更新、状态读取和输出预测三个基本操作，统一描述不同模型。

\\[ s_t=\mathcal U\_\theta(s\_{t-1},x_t) \\]

\\[ h_t=\mathcal R\_\theta(s_t,x_t) \\]

\\[ \hat z\_{t+\Delta}=\mathcal P\_\phi(h_t) \\]

其中：

| 符号               | 含义                           |
| ---------------- | ---------------------------- |
| \\(x_t\\)        | 当前输入                         |
| \\(s_t\\)        | 模型保存的历史状态                    |
| \\(\mathcal U\\) | 状态更新机制                       |
| \\(\mathcal R\\) | 状态读取机制                       |
| \\(\mathcal P\\) | 预测机制                         |
| \\(\hat z\\)     | 预测结果，可以是 Token 分布、语义向量或潜空间状态 |

**配图待补**　图 1.10-2：统一的状态更新、状态读取与预测框架。作为抽象分析工具，不要求所有模型具有显式的独立模块。

这个框架贯穿全篇：

Transformer 的状态可以抽象为 KV 序列，Mamba 的状态是 SSM State，RWKV 的状态是递归矩阵，TTT 的状态则是一组动态更新的神经网络参数。

最后，JEPA 和 LCM 进一步改变预测机制与预测对象。

### **2.10.2 状态空间模型（SSM）**

**核心问题：如何将不断增长的历史序列压缩为固定形状的状态，并实现高效训练和推理？**

这一小节是本篇第一个重要技术体系。

目前 [2.10 在线文章](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Models/10-Predictive/section.html?utm_source=chatgpt.com) 已经包含 Mamba-2、SSD 对偶性、并行化设计及性能对比等内容。

[image](https://www.google.com/s2/favicons?domain=https://zomi-chen.github.io\&sz=32)

LLMSys

这些内容不需要删除，但应该从一篇 Mamba-2 专题文章，扩展为完整的 SSM 技术发展脉络。

#### **（1）从经典状态空间模型开始**

状态空间模型最初广泛应用于自动控制和动态系统建模。

连续时间系统：

\\[ \frac{\mathrm dh(t)}{\mathrm dt} =Ah(t)+Bx(t) \\]

\\[ y(t)=Ch(t)+Dx(t) \\]

离散化后：

\\[ h_t=\bar A h\_{t-1}+\bar Bx_t \\]

\\[ y_t=Ch_t+Dx_t \\]

**配图待补**　图 1.10-3：经典离散状态空间模型的序列计算过程，省略直接传递项 D。

这里必须讲明白矩阵 A、B、C、D 分别承担什么功能，以及为什么状态的维度不一定随输入序列长度增长。

随后介绍 Zero-Order Hold（ZOH）等离散化方法，再引出 S4 对长序列建模的改进。

#### **（2）Mamba：Selective State Space Model**

传统线性时不变 SSM 的主要限制之一是状态转移与输入处理缺乏足够的内容选择能力。

Mamba 将部分 SSM 参数设计为输入相关，使模型可以根据当前信息动态决定记住什么、遗忘什么。

\\[ \Delta_t=f\_\Delta(x_t) \\]

\\[ B_t=f_B(x_t),\quad C_t=f_C(x_t) \\]

\\[ h_t=\bar A_t h\_{t-1}+\bar B_tx_t \\]

**配图待补**　图 1.10-4：Mamba 的输入相关参数与选择性状态更新，非完整 Block 实现图。

需要重点解释为什么引入 Selectivity 以后，不能直接照搬传统固定卷积核的计算方式，以及 Selective Scan 如何实现高效训练。

#### **（3）Mamba-2：Structured State Space Duality**

这是目前文章中最值得保留的部分。

Mamba-2 的重要贡献不是简单地提升速度，而是通过特定结构约束揭示 SSM 与结构化注意力矩阵之间的对偶关系。

建议正文重点介绍：

- 半可分矩阵（Semiseparable Matrix）与递归状态的关系。
- 递归计算形式如何转换为矩阵计算形式。
- SSD 如何通过 Chunk-wise 计算充分利用矩阵乘法硬件。
- 为什么训练和推理可以采用不同执行形式，却共享相同的模型参数。

**配图待补**　图 1.10-5：SSD 将特定结构的序列矩阵计算与状态递归计算联系起来。

数学证明不需要完整照搬论文，但必须给出推导过程，说明两种计算形式为什么可以等价，而不是仅给出结论。

#### **（4）Mamba-3：从表达能力到硬件协同**

Mamba-3 是本节需要重点补充的2026年新架构。

[Mamba 系列学习笔记 |                  aboluo2003's blog](https://images.openai.com/static-rsc-4/TmhrjbCqmXvx0dXNW3JKCJbvEAXme4TpHMUkOEgNWbko7W7te_3kX5OU7DHMkMEjyxRIAXVk6fftuFYmmrxm1G5bqxkX4RRZkOXsIhyyCpAzPyb9vMhfACTord8li_b1o46lkwDuSIIxN0stfeN1NO9nQGwT-2UM7Yr-W1rYBuk?purpose=inline)

**Mamba-3（ICLR 2026）**

主要围绕状态空间离散化、复数状态更新以及 MIMO 状态计算三个方面改进 Mamba 架构。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1

| 技术创新                                   | 要解决的问题         |
| -------------------------------------- | -------------- |
| Exponential-Trapezoidal Discretization | 提升离散状态更新的表达能力  |
| Complex-valued State Space             | 增强状态追踪与动态建模能力  |
| MIMO State Update                      | 增强表达能力与硬件计算利用率 |

尤其需要重点介绍 MIMO。

传统的单输入单输出状态更新在 Decode 阶段可能受到访存限制，计算硬件未必能够充分利用。Mamba-3 探索在相同状态容量下增加计算强度，以提高模型能力并改善计算资源利用。

原论文在1.5B规模实验中报告，Mamba-3 MIMO 相比其 Gated DeltaNet 基线平均下游任务准确率提升1.8个百分点。这个结果有代表性，但不能直接外推至超大规模模型。

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

ICLR 会议录

#### **（5）从纯 SSM 到混合模型**

这里是原有文章需要新增的另一个重要内容。

Pure Transformer

Pure SSM

SSM + Attention

SSM + Attention + MoE

**配图待补**　图 1.10-6：不同序列模型的层级组合示意，非真实模型的层数配置。

建议选取 Jamba、Nemotron-H、Nemotron 3 和 Falcon-H1 等作为代表性案例。

其中 Nemotron-H 已经采用 SSM 与 Attention 混合架构，Falcon-H1 则探索在 Block 内部进行并行混合。这些模型说明 SSM 不一定需要完全替代 Attention，而可以作为一种高效的序列建模组件。

[image](https://www.google.com/s2/favicons?domain=https://research.nvidia.com\&sz=32)

### **2.10.3 现代循环神经网络（RNN）**

**核心问题：如何使循环神经网络同时具备较强的序列建模能力、并行训练能力与高效递归推理能力？**

Mamba 和 RWKV 的区别必须讲清楚，不能都简单归纳为固定大小的 State Cache。

SSM 主要从动态系统及状态空间理论出发，而现代 RNN 则更多从记忆更新、门控机制和关联记忆出发。两条路线在数学形式上存在交叉。

#### **（1）从传统 RNN、LSTM 到现代 RNN**

背景回顾包括以下模型。

\\[ h_t=f(W_hh\_{t-1}+W_xx_t) \\]

**配图待补**　重点说明传统 RNN 的两个问题：长程依赖学习困难，以及时间维度上的非线性递归限制了并行训练。

然后引出 LSTM 门控机制（增加图），以及现代架构为什么开始使用矩阵状态和更适合并行化的递归形式。

#### **（2）RWKV 架构**

本小节重点解释 RWKV。

**配图待补**　图 1.10-7：RWKV 的 Time Mixing 与 Channel Mixing 概念架构。不同版本的投影、门控和状态更新公式存在差异。

正文需要重点解释：

Time Mixing 主要负责 Token 之间的历史信息交互；Channel Mixing 负责特征通道之间的非线性变换。WKV 和循环状态是其序列建模的关键。

建议用下面的技术演进顺序组织正文。

| 版本           | 核心技术演进                        |
| ------------ | ----------------------------- |
| RWKV-4       | 加权 Key-Value 聚合、时间混合          |
| RWKV-5 Eagle | 多头矩阵值状态                       |
| RWKV-6 Finch | 动态状态衰减                        |
| RWKV-7 Goose | Generalized Delta Rule、动态状态演化 |

#### **（3）RWKV-7 与 Generalized Delta Rule**

RWKV-7 是当前最值得重点分析的 RWKV 架构之一。它将 Delta Rule 扩展到更灵活的状态更新形式，引入向量值门控、动态学习率与不同的状态写入机制。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

为了与2.5保持一致，可以先回顾读者已经了解的 Delta Rule：

\\[ S_t=S\_{t-1} +\beta_t(v_t-S\_{t-1}k_t)k_t^\top \\]

其中 \\(S_t\in\mathbb R^{d_v\times d_k}\\)。

然后使用抽象化的动态状态更新形式：

\\[ S_t=S\_{t-1}A_t+B_t \\]

其中 \\(A_t\\) 可以表示动态遗忘与低秩状态变换，\\(B_t\\) 表示新的信息写入。

这里需要进一步讨论 RWKV-7 为什么不只是增加一个遗忘门，而是提升了整个状态转移过程的灵活性。

在正式正文中，应回到原论文给出完整且维度一致的更新公式。

#### **（4）RetNet 与 xLSTM**

[【RetNet】论文解读：Retentive Network: A Successor to Transformer for Large Language Models-CSDN博客](https://images.openai.com/static-rsc-4/51GFGxPLDPVI-tLk66pMsDofR1gHmuAeV29sha5wk6d01wD_jo6dq2gHyDoOBn0QjLa4ER7NWt3EV2hO2L8--OVw7lUpmcNI5Pz47etAAgAJesCTPENP5sR_SHL58-Gl9WUa0PfGKmp5ed8qZh-1sz2yMqLJZk45Ga0HogZDLWM?purpose=inline)

**RetNet**

重点介绍 Retention 机制及 Parallel、Recurrent、Chunkwise Recurrent 三种计算形式。

[Aman's AI Journal • Natural Language Processing • xLSTM](https://images.openai.com/static-rsc-4/C82G4OCVwejr-8GMHBkLc_OVATtCqA9b6IbDYJTXn29lICdKNaudRFVeIA3M6w6FXux0R-e63ZXBa1Eeexn6sLQkud3J5hgsUOnVzYME9HTUtataNlwtFLBU5TDUzmN-DgwBdOPrbpYMjTCBWSnB8K0uetMqqwJbYrvBXAwJLU0?purpose=inline)

**xLSTM**

重点介绍指数门控、sLSTM、mLSTM，以及矩阵记忆与传统向量记忆的区别。

这两个架构主要用于补全现代 RNN 的技术体系，不需要逐层复现全部计算流程。

#### **（5）统一比较 Transformer、Mamba、RWKV**

| 维度    | Transformer     | Mamba         | RWKV            |
| ----- | --------------- | ------------- | --------------- |
| 核心模块  | Attention       | Selective SSM | Time Mixing     |
| 历史表示  | KV 序列           | SSM State     | Recurrent State |
| 状态长度  | 随上下文增长          | 固定形状          | 固定形状            |
| 状态更新  | 追加 KV           | 选择性递归         | 动态矩阵更新          |
| 信息读取  | 按 Query 访问历史 KV | 状态投影          | 状态读取            |
| 长序列优势 | 精细历史访问          | 线性递归计算        | 高效递归推理          |
| 主要挑战  | KV 容量与带宽        | 有限状态的信息瓶颈     | 状态表达与长程记忆       |

这里需要得出一个重要结论：

**降低历史信息的存储成本，通常也意味着改变历史信息的保留和访问方式。固定容量状态并不能保证无损记住任意长度的历史。**

### **2.10.4 神经记忆与测试时学习**

**核心问题：模型的内部记忆能否在推理过程中通过学习不断更新？**

我认为这一小节的重要程度应该与 Mamba 相当。

因为 Mamba 和 RWKV 主要改变状态更新机制，而 TTT、Titans 和 Nested Learning 则进一步探索将**学习过程本身作为模型计算的一部分**。

#### **（1）从 KV Cache 到 Fast Weight**

传统 Transformer 的记忆可以粗略分为两类：预训练获得的模型权重，以及推理时建立的 KV Cache。

但是，能否在两者之间引入一种可动态更新的参数化记忆？

图 1.10-8：历史 KV、循环状态与参数化神经记忆的区别。

![历史 KV、循环状态与参数化神经记忆的区别。](images/memory.png)

这一小节可以从 Fast Weight 的思想开始，再引出：

- Slow Weight：通过常规预训练获得的基础权重。
- Fast Weight：根据当前序列和上下文快速更新的内部记忆参数。

这种区分有助于读者理解为什么推理并不一定只是使用固定权重执行前向计算。

#### **（2）Test-Time Training（TTT）**

TTT 将内部学习过程嵌入序列建模层，用线性模型或小型 MLP 的参数作为隐藏状态。相关工作于2024年公开，发表于 ICML 2025。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

建议用关联记忆作为统一解释。

假设模型希望将输入 Key 与对应 Value 存入一个内部记忆模型：

\\[ \mathcal L_t(W)= \frac12\\|f_W(k_t)-v_t\\|^2 \\]

则内部记忆可以通过梯度下降更新：

\\[ W_t=W\_{t-1} -\eta_t\nabla_W\mathcal L_t(W\_{t-1}) \\]

读取过程：

\\[ y_t=f\_{W_t}(q_t) \\]

**配图待补**　图 1.10-9：典型测试时学习的关联记忆计算示意。

这里还有一个非常重要的数学联系。

如果内部记忆是线性模型：

\\[ f_W(k_t)=Wk_t \\]

那么：

\\[ \nabla_W\mathcal L_t =(Wk_t-v_t)k_t^\top \\]

代入梯度更新公式：

\\[ W_t=W\_{t-1} +\eta_t(v_t-W\_{t-1}k_t)k_t^\top \\]

可以发现，它与前面介绍的 Delta Rule 具有直接的数学联系。

**这应该成为整篇文章的重要知识连接点。**

它让读者理解，Linear Attention、RWKV、DeltaNet 和 TTT 并不是毫无关系的新模型，而是可以从关联记忆与内部学习的视角统一理解。

随后介绍 TTT-Linear 和 TTT-MLP 的区别：前者使用线性记忆，后者探索更具有表达能力的非线性记忆。

#### **（3）Titans：神经长程记忆**

Titans 于2025年公开，并发表于 NeurIPS 2025。它将短期 Attention、可学习的神经长程记忆和持久记忆结合起来。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

[Paper Review: Titans: Learning to Memorize at Test Time – Andrey Lukyanenko](https://images.openai.com/static-rsc-4/2AWiD85qvp-pICBOgkX2JrnvwGOb8FsE0Hvmchmpaya641SiAIocbMmqa45OmlKLarQqKB3MsSiK0S6bxFeHV_5pubs4INNt1x2LIJtkbJkEjF7sVyZEyqae23mSFd_P3AzQDTRga5oqDrVAQ5FjsLnfVp2k2Oiz4lXv7ZbHCzQ?purpose=inline)

**Titans**

Attention 负责精细的短期上下文处理，Neural Memory 通过内部学习存储长期信息，Persistent Memory 保存训练过程中获得的任务相关知识。

**配图待补**　图 1.10-10：Titans 的三类记忆机制概念图，实际融合方式包括 MAC、MAG、MAL 等不同变体。

建议正文重点讲以下三个创新。

第一，Surprise（惊讶度）与记忆写入。模型可以利用当前预测误差及梯度信息，决定内部记忆需要如何更新。

第二，Momentum（动量）与 Forgetting（遗忘）。避免只记住当前的新信息，同时使内部记忆具备保留和遗忘机制。

第三，Attention 与 Memory 的融合。重点解释 Memory as Context（MAC）、Memory as Gate（MAG）、Memory as Layer（MAL）三种架构设计的区别。

这里的核心不是证明 Titans 比 Transformer 更强，而是理解参数化神经记忆如何成为序列建模的新组件。

#### **（4）Nested Learning 与 Hope**

这是在 Titans 基础上进一步发展的研究方向。

Google Research 提出的 Nested Learning 将模型理解为多个相互关联、具有不同更新频率的学习过程，并通过 Hope 架构探索连续记忆系统（Continuum Memory System）。

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

图 1.10-11：连续记忆系统的多时间尺度更新思想，更新周期仅为示意。

![连续记忆系统的多时间尺度更新思想，更新周期仅为示意。](images/clocks.png)

这里可以进一步统一表达为：

\\[ \mathcal M=\\{M^{(1)},M^{(2)},\ldots,M^{(K)}\\} \\]

每个记忆模块具有独立的更新周期 \\(\tau_i\\)：

\\[ M^{(i)}\_{t+1}= \begin{cases} \mathcal U_i(M^{(i)}\_t,x_t),& t\bmod\tau_i=0\\\ M^{(i)}\_t,&\text{otherwise} \end{cases} \\]

这是用于教材理解的抽象公式，并不是对 Hope 实现的逐项复现。

这一方向具有非常重要的系统意义：未来模型的记忆状态可能不仅包括 KV Cache 和 Recurrent State，还包括具有不同更新周期的可学习权重、梯度与优化器状态。

不过，需要明确 Nested Learning 目前仍是一条研究路线，不能将其描述为已经实现了通用、永久、无遗忘的持续学习。

### **2.10.5 动态分块与分层架构**

**核心问题：模型是否需要对所有输入信息使用相同粒度的计算资源？**

当前大模型通常使用预先训练的 Tokenizer，将文本转换成离散 Token，然后对这些 Token 执行大规模神经网络计算。

但不同信息的复杂程度不同。例如，重复文本、常见短语、复杂代码以及罕见字符，并不一定需要相同的计算粒度。

这一小节需要介绍三代代表性技术。

[MEGABYTE, Meta AI’s new revolutionary model architecture | Encord](https://images.openai.com/static-rsc-4/-9Zi0lqFuq0Z-hf0KaEL2nh7SkHQTyS7BJvt1zEwTBJwv9P22xisv4CLUhs7TjTZVT3qEIbDztNeJ7zt9lxx8q-KwIgMQxG1nk8FD7RlJ1TfsJH_yXKwfFqPRtoyShY57s3mMgHrvPMUjAuBLAvre3iCMe3P8WiVxx6zOLmpmRo?purpose=inline)

**MegaByte（2023）**

固定大小字节分块，Global Model 负责跨块建模，Local Model 负责块内生成。

[(논문 요약) Byte Latent Transformer; Patches Scale Better Than Tokens | Jaemin’s Arxiv](https://images.openai.com/static-rsc-4/D1VthEly01rJU5V-A--hr48Yf5Rm7ZoWs3_-hK0huNcuphLwPkONqi_TdD3qeZS7SK-tABpmxRtCHptXqFh7aJdcnl--IhOXJdxTw-YpR69SoWv3odI7gioYEeYYVwS38XVDWOXkE42R1XozmQlS19buY-7IXC3WczOLkPyEbxo?purpose=inline)

**Byte Latent Transformer（2024）**

根据字节预测熵动态确定 Patch 边界，使计算资源能够更多地分配给复杂内容。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

[🥇Top AI Papers of the Week - AI Newsletter](https://images.openai.com/static-rsc-4/NAtlDJzi2s3Wjq3AX1aynEFLLAiY84v3fKUImkNVv4q0k5XNRwEZCHoGRx9KO7ME3L2OzSIExZ2cyiIKA6iuI9skaVhBWLl0lN3RbnkyOGPnj0hbKujJo0f90pHD4-pdW_77RIUyYVo18AvogIMJvBkpOq8p6-kr3iKc_3xt6oE?purpose=inline)

**H-Net（2025）**

通过端到端学习动态分块与分层网络，将传统 Tokenizer—LM—Detokenizer 流程整合到统一模型。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

#### **（1）从固定 Token 到动态 Patch**

图 1.10-12：固定大小分块与内容相关的动态分块。高复杂度区域可以使用更细的信息粒度。

![固定大小分块与内容相关的动态分块。高复杂度区域可以使用更细的信息粒度。](images/patch.png)

BLT 可以先从信息熵出发解释：

\\[ H_t=-\sum_b p(b\mid x\_{\<t}) \log p(b\mid x\_{\<t}) \\]

模型可以根据字节预测的不确定程度确定分块边界。

H-Net 则进一步将分块机制纳入端到端学习过程。正式正文应重点解释边界预测、动态下采样、上采样及信息恢复，而不只是介绍一个新的 Tokenizer。

#### **（2）分层网络如何降低全局计算量**

图 1.10-13：局部编码、全局建模和局部 Decode组成的分层架构。

![局部编码、全局建模和局部 Decode组成的分层架构。](images/hierarchy.png)

假设每个高层 Patch 平均包含 \\(r\\) 个低层输入元素：

\\[ T\_{\mathrm{patch}}\approx\frac{T}{r} \\]

如果高层采用 Full Attention，且隐藏维度和层数相同，那么高层 Attention 核心计算量近似从：

\\[ O(T^2d) \\]

下降到：

\\[ O\left(\frac{T^2d}{r^2}\right) \\]

但整个模型的实际计算成本还包括 Local Encoder、Local Decoder、动态分块和高层 FFN。

因此，正文应强调**降低昂贵的全局计算负载，而不是宣称整个模型可以获得平方级加速。**

### **2.10.6 联合嵌入预测架构（JEPA）**

**核心问题：为什么模型一定要重构原始观测信息？能否直接学习更加抽象、更加可预测的表示？**

前面五个小节主要介绍计算与记忆架构，从这一小节开始，文章应该进入学习目标的变化。

这是非常自然的逻辑递进。

#### **（1）从观测空间预测到潜空间预测**

**观测空间预测**

预测未来图像中的汽车纹理、道路、光影和背景等信息。

**潜空间预测**

学习用于预测的抽象表示，例如与车辆运动、方向和空间关系相关的特征。

**配图待补**　图 1.10-14：预测观测与预测抽象表示的区别。JEPA 学到的特征并不必然对应人工定义的物理量。

传统生成式模型可以直接预测：

\\[ p\_\theta(y\mid x) \\]

JEPA 则希望在学习获得的表示空间内进行预测：

\\[ s_x=E\_\theta(x) \\]

\\[ s_y=E\_{\bar\theta}(y) \\]

\\[ \hat s_y=P\_\phi(s_x,c) \\]

\\[ \mathcal L\_{\mathrm{JEPA}} =d(\hat s_y,s_y) \\]

其中 \\(c\\) 可以表示位置、遮挡区域或其他预测条件。

#### **（2）JEPA 的基本架构**

图 1.10-15：典型 Teacher–Student 型 JEPA 训练过程，遮挡区域与编码流程经过简化。

![典型 Teacher–Student 型 JEPA 训练过程，遮挡区域与编码流程经过简化。](images/jepa.png)

这一部分必须讲透 Encoder、Predictor、Target Encoder 及其训练关系。

尤其重要的是表示坍塌。

如果所有输入都被编码成相同向量，那么模型即使没有学到任何有意义的知识，也可以获得很低的预测误差：

\\[ E(x)=c,\qquad \forall x \\]

因此，JEPA 的重要挑战不只是提高预测精度，而是同时获得具备信息量、可预测性和一定泛化能力的表示。

#### **（3）JEPA 的技术演进**

[Meta Launches ‘Human-Like’ AI Image Generation Model | PetaPixel](https://images.openai.com/static-rsc-4/lXrZ-VeAhEazUhx2eevKaNIlQ01bHBms14iJbjT61azqX7oeipq8SSMeu09ufK7W7SFl8c2UrlAlJ3BAllMBmtTXRaEZCq8n-Wd-3eMLidQXZAV_0J4pZ0T8htVUirbSq4P2ILaFRd_SAl9YQv214uVWP8qMslEFZKZVhyiOJIw?purpose=inline)

**I-JEPA（2023）**

从图像上下文预测目标区域的高层表示，建立视觉非生成式自监督学习架构。

[vjepa · PyPI](https://images.openai.com/static-rsc-4/dZ-dIQpo2VctYoqLU4Vm1576Pd6IIAjX0g501Dt7BNn4KIr1D3P74mIhC-mMZ8IRMaAXatj-QKxhVG4AVzTUvi7WFsi1Bwf7gTVk7mNTAcnqJVNJjCnCC91gyQHCaEtj_jxP7yJhDoxGNkfrZAatZR4prv3KagQ-rQdvc6GuPiE?purpose=inline)

**V-JEPA（2024）**

从图像预测扩展到视频时空表示预测。

[V-JEPA 2: How Meta Is Teaching AI to Understand the World from Video | by Joelljustin | Jan, 2026 | Medium](https://images.openai.com/static-rsc-4/m87dJBSKsg_MJvx7pBkXJJg5UX8m5GROfJMFF96dnNxOkkxEeKUIqJpp-NTj7_wwWsLAh0A-w_WJVsu8b0k62WRY9zK3nfWNn1HkpLvkR3LloaPKlupEpKq9e9XHz-dHI1BYANnZLGI6lUiexY2bsvAdlMLz4gXatACxm8Q7AFI?purpose=inline)

**V-JEPA 2（2025）**

将视频表示学习进一步扩展到环境理解、条件预测和规划。

[Omnia (@omnia_io) on X](https://images.openai.com/static-rsc-4/5BP4kNPVQPEJ4LdU_aLbiJpQLOGOyzma9MPCgr6AAWDxrLyFXQBglPcqBKutg31fBx8LMnyweCkzmbY4y31upvzwRJQtgpQkF1O8EmfawJsjKSrQVWuulERPCiWKrj4EIoSXrl0EL15I_nI30QoQ_eisrnxP9iYhuIGDnt2-pZM?purpose=inline)

**V-JEPA 2.1（2026）**

进一步探索密集时空特征和更充分的预测监督。

[Yann LeCun's Final Paper at Meta: Insights and Implications](https://images.openai.com/static-rsc-4/I2hqRXX3ZWV8S2YknnXnLLQ3mjFgPiluLxmqgbquXsPhAF5volVnkFqIVxcU88_w5c5DYqrld8u4Sh3Vb_6Fk9bRws7xix4m-yW-MOWhCDgoG6-ivSrHibHVfle9wupvO0wK7r71uBnlwx5lO-yzwopWlQX3vZUOYC3ZGKhLfrc?purpose=inline)

**LeJEPA（2025）**

通过 SIGReg 约束表示分布，探索不依赖传统 EMA Teacher 和 Stop Gradient 的训练方式。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

建议将 LeJEPA 放到表示坍塌和稳定训练部分，与 V-JEPA 系列并行介绍，而不是将其视为 V-JEPA 的后续版本。

LeWorldModel 等后续工作可以用于连接下一节的世界模型，但不要在1.10展开机器人控制与规划算法。

### **2.10.7 概念预测与潜空间推理**

**核心问题： LLM 能否在更加抽象的空间中进行预测和推理，而不必每一步都转换为离散 Token？**

这一小节主要围绕 LCM 和 Latent Reasoning 展开。

#### **（1）Large Concept Model（LCM）**

传统 LLM 的直接预测目标是 Token，而 LCM 尝试在语义表示空间预测下一个概念。

图 1.10-16：Token 级预测与 Concept 级预测的粒度差异。

![Token 级预测与 Concept 级预测的粒度差异。](images/concept.png)

建议正文详细介绍句子级语义编码器、Concept Transformer、概念预测头与语义 Decode器。

\\[ z_i=E\_{\mathrm{semantic}}(s_i) \\]

\\[ \hat z\_{i+1}=F\_\theta(z\_{\leq i}) \\]

\\[ \hat s\_{i+1}=D\_{\mathrm{semantic}}(\hat z\_{i+1}) \\]

其中 \\(s_i\\) 表示一个句子或语义单元，\\(z_i\\) 表示对应的连续语义向量。

还可以介绍 LCM 中基于回归和扩散的概念预测方式，与2.8建立联系。

#### **（2）Latent Reasoning**

显式思维链依赖自然语言组织中间推理步骤，而潜空间推理探索直接使用连续隐藏状态进行中间计算。

图 1.10-17：显式语言推理与连续潜空间推理。

![显式语言推理与连续潜空间推理。](images/latent.png)

建议以 Coconut 为入门案例，介绍如何将最后一个隐藏状态作为下一步的模型输入。

然后引出 NextLat，其研究在传统 Next Token Prediction 基础上增加潜空间预测学习目标。

[image](https://www.google.com/s2/favicons?domain=https://www.microsoft.com\&sz=32)

微软

这意味着潜空间预测不一定需要替代 Token Prediction，两者完全可以共同存在。

\\[ \mathcal L= \mathcal L\_{\mathrm{token}} +\lambda\mathcal L\_{\mathrm{latent}} \\]

潜空间推理的迭代过程可以统一表示为：

\\[ h\_{k+1}=F\_\theta(h_k,c) \\]

\\[ y=D\_\psi(h_K) \\]

其中 \\(K\\) 为内部推理 Step 。

最后，需要明确区别四种容易混淆的技术。

| 技术               | 主要改变的对象     |
| ---------------- | ----------- |
| Loop Transformer | 网络计算深度与参数复用 |
| JEPA             | 预测学习的监督目标   |
| LCM              | 预测的信息粒度     |
| Latent Reasoning | 中间推理状态的表示形式 |

这四种技术可以组合使用，不能将其理解为互斥的新架构。

### **2.10.8 新架构的计算与系统分析**

**核心问题：这些新架构究竟改变了哪些计算负载？对于 AI 芯片、编译器和推理系统意味着什么？**

这一小节是 LLMSys 和普通算法综述文章最大的区别。

不能仅仅比较模型参数量或者 Benchmark 精度，而应该从计算量、状态容量、访存成本、并行性和硬件利用率几个维度建立统一的分析方法。

#### **（1）不同架构的计算与存储复杂度**

设序列长度为 \\(T\\)，隐藏维度为 \\(d\\)，循环状态包含 \\(S\\) 个元素，内部神经记忆参数量为 \\(P_m\\)。

| 架构               | 序列核心计算特点             | 单序列推理状态            | 主要计算算子                    |
| ---------------- | -------------------- | ------------------ | ------------------------- |
| Full Attention   | 随序列长度二次增长            | 随 \\(T\\) 增长       | GEMM、Softmax              |
| Linear Attention | 固定状态下随 \\(T\\) 线性增长  | \\(O(S)\\)         | GEMM、Outer Product        |
| Mamba            | 固定状态下随 \\(T\\) 线性增长  | \\(O(S)\\)         | Scan、Conv、GEMM            |
| RWKV             | 固定状态下随 \\(T\\) 线性增长  | \\(O(S)\\)         | State Update、GEMM         |
| TTT              | 包含内部学习计算             | \\(O(P_m)\\) 及相关状态 | GEMM、Gradient Update      |
| Titans           | Attention 与神经记忆计算    | 局部 KV 与神经记忆        | Attention、Gradient Update |
| H-Net            | 多尺度序列计算              | 依赖各层架构             | Routing、Gather、GEMM       |
| JEPA             | 依赖 Encoder/Predictor | 依赖具体模型             | Encoder、Predictor         |
| LCM              | 高层语义序列计算             | 依赖具体模型             | GEMM、Semantic Decode      |

这里不能将 JEPA 直接描述为线性复杂度模型，因为 JEPA 定义的是一种预测式学习架构，其 Encoder 和 Predictor 仍然可以采用 Transformer。

同样，H-Net 也不必然是线性计算复杂度，实际情况取决于各层使用什么序列建模算子。

#### **（2）KV Cache 与 Recurrent State 容量分析**

我重新核对了仓库中的 [model-spec.md V1.2](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md?utm_source=chatgpt.com)。

目前两个参考模型已经明确为：

| 参数               | LLMSys-50B Dense | LLMSys-500B-A40 |
| ---------------- | ---------------- | --------------- |
| Backbone参数量            | 50.42B           | 501.38B         |
| 实际激活参数         | 50.42B           | 39.34B          |
| N-gram Embedding | 80B              | 80B             |
| 层数               | 64               | 48              |
| Hidden Size      | 6144             | 6144            |
| 默认架构             | 48 GDN + 16 GQA  | GLM-style DSA   |

因此，不能再将这两个模型简单假设为纯 Full Attention 架构。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

对于 LLMSys-50B，其48层 GDN 的递归状态容量为：

\\[ M\_{\mathrm{state}} =48\times64\times128\times128\times4 \\]

即：

\\[ M\_{\mathrm{state}}=192\ \mathrm{MiB} \\]

16层 GQA 的 KV Cache 每 Token 容量为：

\\[ M\_{\mathrm{KV/token}} =16\times2\times4\times256\times2 \\]

即64 KiB。

此外，还需要计算约4.5 MiB 的卷积缓存。

对于 LLMSys-500B-A40，按照 V1.2 的 DSA 主 KV 与独立 Indexer Cache 计算，每 Token 共需要57 KiB。

对于典型 Mamba-2 式状态，可以写成：

\\[ M\_{\mathrm{SSM}} =L H d\_{\mathrm{head}}d\_{\mathrm{state}}b_s \\]

其中 \\(b_s\\) 是状态元素所占字节数。

需要注意，Mamba-3 的复数状态、MIMO 及具体实现需要额外按照实际张量布局进行核算，不能直接套用全部 Mamba-2 参数。

#### **（3）状态压缩与访存成本**

### **上下文长度与推理状态容量**

64层全 GQA48 GDN + 16 GQA纯递归教学对照

0 GiB20 GiB40 GiB60 GiB80 GiB2K8K32K64K128K256K

图 1.10-18：三类状态存储方式的理论容量变化。纯递归对照采用64层、每层64×128×128 FP32矩阵状态，未包含附加缓存，不代表某一真实模型。

[三类状态存储方式的理论容量变化。纯递归对照采用64层、每层64×128×128 FP32矩阵状态，未包含附加缓存，不代表某一真实模型。](images/lab.html#capacity)

这一张图应该成为后半部分的重要系统分析图。

在 Decode 阶段，传统 Full Attention 需要访问越来越多的历史 KV，而固定形状循环状态主要需要读取、更新并写回内部状态。

但固定状态并不意味着访存成本一定更低，短上下文情况下，大尺寸且高精度的循环状态可能比 KV Cache 更大。

同时，必须区分：

- 状态容量：需要多少存储空间。
- 逻辑访存量：每步算法需要读取和写入多少数据。
- 实际物理流量：考虑缓存命中、算子融合、数据复用后的真实访存量。

这三个量不能直接画等号。

#### **（4）新架构与硬件计算特性**

这一部分建议重点引入 Roofline Model，与后续硬件篇建立联系。

\\[ I=\frac{\mathrm{FLOPs}}{\mathrm{Bytes}} \\]

\\[ P\_{\mathrm{achievable}} \leq\min(P\_{\mathrm{peak}},BW\times I) \\]

**配图待补**　图 1.10-19：Roofline 概念示意。各算子位置用于解释计算强度变化，并非特定 GPU 或 NPU 的实测结果。

这里应该重点解释一个看起来反直觉的现象：

**更少的 FLOPs 不一定意味着更快的推理速度。**

例如，Mamba-3 的 MIMO 设计探索增加状态更新中的有效计算量，提高算术强度。这对于访存受限的执行阶段具有重要意义。

反过来，TTT-MLP 虽然维持固定形状的神经记忆，但推理过程中需要额外执行内部梯度计算，也可能增加运行延迟和运行时复杂度。

#### **（5）对 AI Infra 的影响**

| 系统组件    | 新架构带来的变化                              |
| ------- | ------------------------------------- |
| AI 芯片   | Scan、递归状态更新、局部梯度计算                    |
| 存储系统    | KV、Recurrent State、Fast Weight 多种状态并存 |
| 编译器     | Chunk Scan、动态分块、内部学习计算图               |
| Runtime | 状态初始化、复用、隔离、回滚与迁移                     |
| 推理引擎    | 不同类型状态的混合管理                           |
| 分布式推理   | 状态迁移与异构架构部署                           |
| 量化      | 递归误差累积、动态权重精度                         |
| 性能评价    | 从 Token/s 扩展到 Task/s、FLOPs/Task       |

例如，2026年11月已经出现联合研究 KV Cache 与 Recurrent State 量化的工作，其结果表明不同递归更新机制对于低精度状态量化可能具有不同的敏感性。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

这进一步说明，现有 Transformer 的推理优化方法不能不加修改地迁移到全部新架构。

## **四、2026 年最新架构与技术趋势**

除了前面已经系统介绍的技术，我建议增加一个简短的前沿技术展望，不单独开设新的大节。融入到上面的内容里面。

### **4.1 新型架构全景**

**配图待补**　图 1.10-20：2023—2026年主要研究方向与代表性成果。并非完整模型发布时间表，也不表示严格的技术继承关系。

### **4.2 必须增加的最新技术**

| 技术                     | 时间        | 写作优先级 | 纳入理由                      |
| ---------------------- | --------- | ----- | ------------------------- |
| Mamba-3                | 2026.03   | P0    | SSM 表达能力与硬件协同             |
| RWKV-7                 | 2025.03   | P0    | 广义 Delta Rule             |
| Titans                 | 2025      | P0    | 参数化长程记忆                   |
| Nested Learning / Hope | 2025      | P0    | 多频率学习与记忆                  |
| H-Net                  | 2025.07   | P0    | 端到端动态分层                   |
| LeJEPA                 | 2025.11   | P0    | 潜空间学习与表示坍塌                |
| V-JEPA 2.1             | 2026.03   | P0    | 密集时空预测表示                  |
| Nemotron 混合架构          | 2025—2026 | P1    | SSM 与 Attention、MoE 的工程结合 |
| Liquid LFM2.5          | 2026      | P1    | 门控短卷积与 GQA 混合             |
| LeWorldModel           | 2026.03   | P1    | 稳定的端到端预测式学习               |
| NextLat                | 2025—2026 | P1    | Token 与 Latent 联合预测       |
| StepJEPA               | 2026.11   | P2    | JEPA 与潜空间推理融合             |

这里特别建议增加 Liquid AI 的 LFM 系列。

[LFM2-8B-A1B: An Efficient On-device Mixture-of-Experts | Liquid AI](https://images.openai.com/static-rsc-4/8k3XqCbS24OQdpOVnG9oCZMxs_Uuev01vYepKr5dQzUbbyRyh9J9ophWhUICEp-TpfgrI9ifG-KIUou2ZK2xl1Z5GKXq8yH84GIe3PqWvEX8GcXqWlqQoggpDsKHhyPzugNLxpXBNzsIVVXwTckSVMBPcDZv4Qef6byocPghLHU?purpose=inline)

**Liquid Foundation Model**

LFM2.5-2.6B 采用30层架构，其中22层为双门控短卷积模块，8层为 GQA。这说明新型混合序列架构并不局限于 Linear Attention 或 SSM，也可以引入更加适合特定设备执行的卷积模块。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

LiquidAI/LFM2.5-2.6B-Base at main

另外，2026年11月30日公开的 StepJEPA 可以作为本文的最新研究展望，但目前属于较新的预印本，不建议给予与 Mamba、RWKV 相同的正文权重。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv

### **4.3 我对未来架构演进的判断**

我认为未来两到三年，比较值得关注的是以下五个趋势。

**趋势一：混合架构，而非全面替代 Transformer**

Attention、SSM、Linear Attention、卷积和 MoE 可能进一步形成组合架构。不同模块分别处理精确检索、长程记忆、局部计算和参数容量。

**趋势二：从单一记忆到多层级记忆**

KV Cache、矩阵状态、神经记忆和持久知识可能形成不同访问成本、容量及更新频率的记忆体系。

**趋势三：动态信息粒度与计算粒度**

模型可能根据内容复杂度，在字节、Token、Patch、Concept 等不同层次分配计算资源。

**趋势四：多种预测目标联合训练**

Token Prediction、Latent Prediction 和 Concept Prediction 不一定相互替代，更可能在部分模型中形成混合训练目标。

**趋势五：硬件驱动的模型架构设计**

新架构不仅追求更低的理论复杂度，也开始直接考虑算术强度、状态访存、算子融合和设备实际延迟。

其中，我认为**混合架构和软硬件协同设计是确定性相对较高的产业趋势**；神经记忆、潜空间推理与概念级预测具有较高研究价值，但其超大规模模型上的通用能力、训练稳定性和经济性仍有待验证。

## **五、建议的正文写作方式**

结合前面 LLMSys 章节的写作经验，我建议这一次不要按照“介绍模型A、介绍模型B、介绍模型C”的方式组织文章，也不要生成大量表格替代原理解释。

### **5.1 每个核心技术的统一写作结构**

01

**技术问题**

原有架构为什么存在局限？

02

**基础原理**

使用直观例子建立数学认知。

03

**架构图解**

解释输入、状态、计算和输出之间的关系。

04

**技术演进**

说明后续模型改进了什么，以及为什么改进。

05

**计算分析**

分析 FLOPs、状态容量、访存和并行性。

06

**局限与应用**

说明适用场景、代价和未解决的问题。

例如，Mamba-2 的写作重点应该是 SSD 数学原理及其并行计算形式，而不是列举 Mamba-1 与 Mamba-2 在各个 Benchmark 上的结果。

Titans 的重点应该是神经记忆如何写入、遗忘和读取，而不是介绍 Google 发布了一个新模型。

JEPA 的重点应该是为什么在潜空间预测、如何避免表示坍塌，而不是介绍 V-JEPA 在机器人任务上取得了什么结果。

### **5.2 正文的贯穿案例**

建议使用同一个长上下文 LLM 任务贯穿主要技术章节：

> 一个模型需要处理长达128K Token的输入，其中包含大量重复描述、少量关键事实、前后修改过的信息，以及最终需要执行的复杂推理任务。

不同架构如何处理这个任务？

| 架构               | 贯穿案例分析               |
| ---------------- | -------------------- |
| Transformer      | 如何保留历史 KV，并访问关键事实？   |
| Mamba            | 如何选择性保留和遗忘历史信息？      |
| RWKV             | 如何更新矩阵记忆中的事实关联？      |
| TTT              | 如何通过内部学习修正记忆？        |
| Titans           | 如何在短期和长期记忆之间分配信息？    |
| H-Net            | 如何将重复内容和复杂内容分配到不同粒度？ |
| LCM              | 如何在高层语义空间压缩和预测信息？    |
| Latent Reasoning | 如何减少中间推理的语言化步骤？      |

JEPA 部分仍建议增加一个独立的图像或视频预测案例，因为强行使用 LLM 案例来解释 I-JEPA 和 V-JEPA，反而容易造成理解困难。

## 三、正文写作要求

1. 以核心技术问题为驱动力，不按照论文列表组织正文。
2. 每项核心技术按照基础原理、架构图解、数学公式、技术演进、计算分析和局限展开。
3. 重点技术必须具有原理图、计算流程图或张量结构图，不得使用表格替代算法原理。
4. 图文对应，所有架构图使用白色或透明背景，避免无意义装饰。
5. 重点讲解 Mamba、RWKV、Titans、Nested Learning 和 JEPA。
6. 与1.5区分：1.5重点讲 Linear Attention 算子，1.10重点讲整体序列架构和记忆机制。
7. 与1.7区分：1.7重点讲网络深度方向的循环，1.10重点讲序列方向状态演化与内部学习。
8. 与1.11区分：1.10重点讲预测学习原理，1.11重点讲世界模型、动作、规划与具身智能。
9. 保留学术严谨性，明确理论复杂度、教学仿真、论文报告结果及真实实测数据的区别。

**这篇文章真正应该传达的思想，是大模型的创新已经不局限于 Attention、FFN 和参数规模，而是正在向状态表示、内部记忆、计算粒度、学习目标和软硬件联合设计等多个维度扩展。**

## REFERENCE 资料与阅读定位

- **技术资料** [2.10 在线文章](<https://zomi-chen.github.io/LLMSys/01-Foundations/01-Models/10-Predictive/section.html?utm_source=chatgpt.com>) — 已经包含 Mamba-2、SSD 对偶性、并行化设计及性能对比等内容。

- **开源源码** [model-spec.md V1.2](<https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md?utm_source=chatgpt.com>) — 对应原文「（2）KV Cache 与 Recurrent State 容量分析」中的相关机制或论述。

- **原始论文** [Efficiently Modeling Long Sequences with Structured State Spaces — S4](<https://arxiv.org/abs/2111.00396?utm_source=chatgpt.com>) — 原文对应：2021。

- **原始论文** [Gu、Dao，Mamba: Linear-Time Sequence Modeling with Selective State Spaces（2023）](<https://arxiv.org/html/2312.00752>) — §3.2–3.3、图 2 和选择性扫描伪代码。查选择性状态空间段及算法，辨认输入相关的时间尺度与读写参数、并行扫描和逐步状态更新。

- **原始论文** [Dao、Gu，Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality（ICML 2024）](<https://arxiv.org/html/2405.21060>) — §3.2、§6，从半可分矩阵读到 SSD 分块计算。查半可分矩阵与 SSD 的算法分块，将块内矩阵乘、块间状态传递、训练与推理路径对应起来。

- **原始论文** [Mamba-3: Improved Sequence Modeling using State Space Principles](<https://arxiv.org/abs/2603.15569?utm_source=chatgpt.com>) — 原文对应：2026。

- **官方技术资料** [Nemotron-H](<https://research.nvidia.com/labs/adlr/nemotronh/?utm_source=chatgpt.com>) — 原文对应：2025。

- **官方技术资料** [Falcon-H1 Hybrid Architecture](<https://developer.nvidia.com/blog/implementing-falcon-h1-hybrid-architecture-in-nvidia-megatron-core/?utm_source=chatgpt.com>) — 原文对应：2026。

- **原始论文** [RWKV: Reinventing RNNs for the Transformer Era](<https://arxiv.org/abs/2305.13048?utm_source=chatgpt.com>) — 原文对应：2023。

- **原始论文** [Retentive Network](<https://arxiv.org/abs/2307.08621?utm_source=chatgpt.com>) — 原文对应：2023。

- **原始论文** [xLSTM: Extended Long Short-Term Memory](<https://arxiv.org/abs/2405.04517?utm_source=chatgpt.com>) — 原文对应：2024。

- **原始论文** [Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence](<https://arxiv.org/abs/2404.05892?utm_source=chatgpt.com>) — 原文对应：2024。

- **原始论文** [RWKV-7 Goose](<https://arxiv.org/abs/2503.14456?utm_source=chatgpt.com>) — 原文对应：2025。

- **原始论文** [xLSTM 7B](<https://arxiv.org/abs/2503.13427?utm_source=chatgpt.com>) — 原文对应：2025。

- **原始论文** [Using Fast Weights to Attend to the Recent Past](<https://arxiv.org/abs/1610.06258?utm_source=chatgpt.com>) — 原文对应：2016。

- **原始论文** [Learning to Learn at Test Time](<https://arxiv.org/abs/2407.04620?utm_source=chatgpt.com>) — 原文对应：2024。

- **原始论文** [Behrouz 等，Titans: Learning to Memorize at Test Time（2025）](<https://arxiv.org/html/2501.00663>) — 长时记忆的式 (8) 及 MAC、MAG、MAL 架构对照。查长期记忆更新和 MAC/MAG/MAL，区分 surprise、记忆更新和注意力计算。

- **技术资料** [Nested Learning — Google Research](<https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/?utm_source=chatgpt.com>) — 原文对应：2025。

- **原始论文** [Delayed Supervision for Test-Time Language Models](<https://arxiv.org/abs/2609.32312?utm_source=chatgpt.com>) — 原文对应：2026。

- **原始论文** [MEGABYTE](<https://arxiv.org/abs/2305.07185?utm_source=chatgpt.com>) — 原文对应：2023。

- **原始论文** [Byte Latent Transformer](<https://arxiv.org/abs/2412.09871?utm_source=chatgpt.com>) — 原文对应：2024。

- **原始论文** [H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling](<https://arxiv.org/abs/2507.07955?utm_source=chatgpt.com>) — 原文对应：2025。

- **原始论文** [A Path Towards Autonomous Machine Intelligence](<https://openreview.net/forum?id=BZ5a1r-kVsf&utm_source=chatgpt.com>) — 原文对应：2022。

- **原始论文** [Assran 等，Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture（CVPR 2023）](<https://arxiv.org/pdf/2301.08243#page=4>) — 图 3 与方法段的 context/target encoder、predictor。读上下文、目标编码器和预测器及架构图，跟踪掩码区域在表示空间中的预测。

- **原始论文** [V-JEPA](<https://arxiv.org/abs/2404.08471?utm_source=chatgpt.com>) — 原文对应：2024。

- **开源项目** [V-JEPA 2 官方代码与资料](<https://github.com/facebookresearch/vjepa2?utm_source=chatgpt.com>) — 原文对应：2025。

- **原始论文** [LeJEPA](<https://arxiv.org/abs/2511.08544?utm_source=chatgpt.com>) — 原文对应：2025。

- **原始论文** [V-JEPA 2.1](<https://arxiv.org/abs/2603.14482?utm_source=chatgpt.com>) — 原文对应：2026。

- **原始论文** [LeWorldModel](<https://arxiv.org/abs/2603.19312?utm_source=chatgpt.com>) — 原文对应：2026。

- **原始论文** [Large Concept Models](<https://arxiv.org/abs/2412.08821?utm_source=chatgpt.com>) — 原文对应：2024。

- **原始论文** [Coconut](<https://arxiv.org/abs/2412.06769?utm_source=chatgpt.com>) — 原文对应：2024。

- **官方技术资料** [NextLat](<https://www.microsoft.com/en-us/research/publication/next-latent-prediction-transformers-learn-compact-world-models/?utm_source=chatgpt.com>) — 原文对应：2025—2026。

- **原始论文** [StepJEPA](<https://arxiv.org/abs/2611.40377?utm_source=chatgpt.com>) — 原文对应：2026。

- **开源源码** [state-spaces/mamba v2.2.4，mamba2_simple.py](<https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba2_simple.py>) — `Mamba2Simple.forward`。静态读 Mamba2Simple.forward 中融合和拆分路径，定位门控、卷积、chunk scan 与投影的连接。

- **原文图标链接** [站点图标：https://zomi-chen.github.io](<https://www.google.com/s2/favicons?domain=https://zomi-chen.github.io&sz=32>) — 原文「2.10.2 状态空间模型（SSM）」中的图源或展示入口。

- **原文图源** [Mamba 系列学习笔记 | aboluo2003's blog](<https://images.openai.com/static-rsc-4/TmhrjbCqmXvx0dXNW3JKCJbvEAXme4TpHMUkOEgNWbko7W7te_3kX5OU7DHMkMEjyxRIAXVk6fftuFYmmrxm1G5bqxkX4RRZkOXsIhyyCpAzPyb9vMhfACTord8li_b1o46lkwDuSIIxN0stfeN1NO9nQGwT-2UM7Yr-W1rYBuk?purpose=inline>) — 原文「（4）Mamba-3：从表达能力到硬件协同」中的图源或展示入口。

- **原文图标链接** [站点图标：https://arxiv.org](<https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32>) — 原文「（4）Mamba-3：从表达能力到硬件协同」中的图源或展示入口。

- **原文图标链接** [站点图标：https://proceedings.iclr.cc](<https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc&sz=32>) — 原文「（4）Mamba-3：从表达能力到硬件协同」中的图源或展示入口。

- **原文图标链接** [站点图标：https://research.nvidia.com](<https://www.google.com/s2/favicons?domain=https://research.nvidia.com&sz=32>) — 原文「（5）从纯 SSM 到混合模型」中的图源或展示入口。

- **原文图源** [【RetNet】论文解读：Retentive Network: A Successor to Transformer for Large Language Models-CSDN博客](<https://images.openai.com/static-rsc-4/51GFGxPLDPVI-tLk66pMsDofR1gHmuAeV29sha5wk6d01wD_jo6dq2gHyDoOBn0QjLa4ER7NWt3EV2hO2L8--OVw7lUpmcNI5Pz47etAAgAJesCTPENP5sR_SHL58-Gl9WUa0PfGKmp5ed8qZh-1sz2yMqLJZk45Ga0HogZDLWM?purpose=inline>) — 原文「（4）RetNet 与 xLSTM」中的图源或展示入口。

- **原文图源** [Aman's AI Journal • Natural Language Processing • xLSTM](<https://images.openai.com/static-rsc-4/C82G4OCVwejr-8GMHBkLc_OVATtCqA9b6IbDYJTXn29lICdKNaudRFVeIA3M6w6FXux0R-e63ZXBa1Eeexn6sLQkud3J5hgsUOnVzYME9HTUtataNlwtFLBU5TDUzmN-DgwBdOPrbpYMjTCBWSnB8K0uetMqqwJbYrvBXAwJLU0?purpose=inline>) — 原文「（4）RetNet 与 xLSTM」中的图源或展示入口。

- **原文图源** [Paper Review: Titans: Learning to Memorize at Test Time – Andrey Lukyanenko](<https://images.openai.com/static-rsc-4/2AWiD85qvp-pICBOgkX2JrnvwGOb8FsE0Hvmchmpaya641SiAIocbMmqa45OmlKLarQqKB3MsSiK0S6bxFeHV_5pubs4INNt1x2LIJtkbJkEjF7sVyZEyqae23mSFd_P3AzQDTRga5oqDrVAQ5FjsLnfVp2k2Oiz4lXv7ZbHCzQ?purpose=inline>) — 原文「（3）Titans：神经长程记忆」中的图源或展示入口。

- **原文图标链接** [站点图标：https://research.google](<https://www.google.com/s2/favicons?domain=https://research.google&sz=32>) — 原文「（4）Nested Learning 与 Hope」中的图源或展示入口。

- **原文图源** [MEGABYTE, Meta AI’s new revolutionary model architecture | Encord](<https://images.openai.com/static-rsc-4/-9Zi0lqFuq0Z-hf0KaEL2nh7SkHQTyS7BJvt1zEwTBJwv9P22xisv4CLUhs7TjTZVT3qEIbDztNeJ7zt9lxx8q-KwIgMQxG1nk8FD7RlJ1TfsJH_yXKwfFqPRtoyShY57s3mMgHrvPMUjAuBLAvre3iCMe3P8WiVxx6zOLmpmRo?purpose=inline>) — 原文「2.10.5 动态分块与分层架构」中的图源或展示入口。

- **原文图源** [(논문 요약) Byte Latent Transformer; Patches Scale Better Than Tokens | Jaemin’s Arxiv](<https://images.openai.com/static-rsc-4/D1VthEly01rJU5V-A--hr48Yf5Rm7ZoWs3_-hK0huNcuphLwPkONqi_TdD3qeZS7SK-tABpmxRtCHptXqFh7aJdcnl--IhOXJdxTw-YpR69SoWv3odI7gioYEeYYVwS38XVDWOXkE42R1XozmQlS19buY-7IXC3WczOLkPyEbxo?purpose=inline>) — 原文「2.10.5 动态分块与分层架构」中的图源或展示入口。

- **原文图源** [🥇Top AI Papers of the Week - AI Newsletter](<https://images.openai.com/static-rsc-4/NAtlDJzi2s3Wjq3AX1aynEFLLAiY84v3fKUImkNVv4q0k5XNRwEZCHoGRx9KO7ME3L2OzSIExZ2cyiIKA6iuI9skaVhBWLl0lN3RbnkyOGPnj0hbKujJo0f90pHD4-pdW_77RIUyYVo18AvogIMJvBkpOq8p6-kr3iKc_3xt6oE?purpose=inline>) — 原文「2.10.5 动态分块与分层架构」中的图源或展示入口。

- **原文图源** [Meta Launches ‘Human-Like’ AI Image Generation Model | PetaPixel](<https://images.openai.com/static-rsc-4/lXrZ-VeAhEazUhx2eevKaNIlQ01bHBms14iJbjT61azqX7oeipq8SSMeu09ufK7W7SFl8c2UrlAlJ3BAllMBmtTXRaEZCq8n-Wd-3eMLidQXZAV_0J4pZ0T8htVUirbSq4P2ILaFRd_SAl9YQv214uVWP8qMslEFZKZVhyiOJIw?purpose=inline>) — 原文「（3）JEPA 的技术演进」中的图源或展示入口。

- **原文图源** [vjepa · PyPI](<https://images.openai.com/static-rsc-4/dZ-dIQpo2VctYoqLU4Vm1576Pd6IIAjX0g501Dt7BNn4KIr1D3P74mIhC-mMZ8IRMaAXatj-QKxhVG4AVzTUvi7WFsi1Bwf7gTVk7mNTAcnqJVNJjCnCC91gyQHCaEtj_jxP7yJhDoxGNkfrZAatZR4prv3KagQ-rQdvc6GuPiE?purpose=inline>) — 原文「（3）JEPA 的技术演进」中的图源或展示入口。

- **原文图源** [V-JEPA 2: How Meta Is Teaching AI to Understand the World from Video | by Joelljustin | Jan, 2026 | Medium](<https://images.openai.com/static-rsc-4/m87dJBSKsg_MJvx7pBkXJJg5UX8m5GROfJMFF96dnNxOkkxEeKUIqJpp-NTj7_wwWsLAh0A-w_WJVsu8b0k62WRY9zK3nfWNn1HkpLvkR3LloaPKlupEpKq9e9XHz-dHI1BYANnZLGI6lUiexY2bsvAdlMLz4gXatACxm8Q7AFI?purpose=inline>) — 原文「（3）JEPA 的技术演进」中的图源或展示入口。

- **原文图源** [Omnia (@omnia_io) on X](<https://images.openai.com/static-rsc-4/5BP4kNPVQPEJ4LdU_aLbiJpQLOGOyzma9MPCgr6AAWDxrLyFXQBglPcqBKutg31fBx8LMnyweCkzmbY4y31upvzwRJQtgpQkF1O8EmfawJsjKSrQVWuulERPCiWKrj4EIoSXrl0EL15I_nI30QoQ_eisrnxP9iYhuIGDnt2-pZM?purpose=inline>) — 原文「（3）JEPA 的技术演进」中的图源或展示入口。

- **原文图源** [Yann LeCun's Final Paper at Meta: Insights and Implications](<https://images.openai.com/static-rsc-4/I2hqRXX3ZWV8S2YknnXnLLQ3mjFgPiluLxmqgbquXsPhAF5volVnkFqIVxcU88_w5c5DYqrld8u4Sh3Vb_6Fk9bRws7xix4m-yW-MOWhCDgoG6-ivSrHibHVfle9wupvO0wK7r71uBnlwx5lO-yzwopWlQX3vZUOYC3ZGKhLfrc?purpose=inline>) — 原文「（3）JEPA 的技术演进」中的图源或展示入口。

- **原文图标链接** [站点图标：https://www.microsoft.com](<https://www.google.com/s2/favicons?domain=https://www.microsoft.com&sz=32>) — 原文「（2）Latent Reasoning」中的图源或展示入口。

- **原文图标链接** [站点图标：https://github.com](<https://www.google.com/s2/favicons?domain=https://github.com&sz=32>) — 原文「（2）KV Cache 与 Recurrent State 容量分析」中的图源或展示入口。

- **原文图源** [LFM2-8B-A1B: An Efficient On-device Mixture-of-Experts | Liquid AI](<https://images.openai.com/static-rsc-4/8k3XqCbS24OQdpOVnG9oCZMxs_Uuev01vYepKr5dQzUbbyRyh9J9ophWhUICEp-TpfgrI9ifG-KIUou2ZK2xl1Z5GKXq8yH84GIe3PqWvEX8GcXqWlqQoggpDsKHhyPzugNLxpXBNzsIVVXwTckSVMBPcDZv4Qef6byocPghLHU?purpose=inline>) — 原文「4.2 必须增加的最新技术」中的图源或展示入口。

- **原文图标链接** [站点图标：https://huggingface.co](<https://www.google.com/s2/favicons?domain=https://huggingface.co&sz=32>) — 原文「4.2 必须增加的最新技术」中的图源或展示入口。

- **同一资料的原文链接** [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](<https://arxiv.org/abs/2312.00752?utm_source=chatgpt.com>) — 原文对应：2023。

- **同一资料的原文链接** [Transformers are SSMs — Mamba-2](<https://arxiv.org/abs/2405.21060?utm_source=chatgpt.com>) — 原文对应：2024。

- **同一资料的原文链接** [Titans: Learning to Memorize at Test Time](<https://arxiv.org/abs/2501.00663?utm_source=chatgpt.com>) — 原文对应：2025。

- **同一资料的原文链接** [I-JEPA](<https://arxiv.org/abs/2301.08243?utm_source=chatgpt.com>) — 原文对应：2023。

- **编写说明** [选材与写作说明](#目录大纲) — 建议 Codex 在 Gate 1 确认后，按照以下技术分组建立 `reference/`，而不是直接生成正文。

- **编写说明** [算例与证据核对](#目录大纲) — 以上文献作为 Reference 候选集合，不要求全部在正文详细展开。部分历史文献与最新预印本仍需要 Codex 在 Reference 阶段逐篇复核数学公式、实验条件和实现代码。

## 正文配图来源与复用记录

以下论文图按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 引用，仅裁去页边、正文与原图注，图内标注未改动。

- Gu、Dao，[arXiv:2312.00752v2](https://arxiv.org/pdf/2312.00752v2)，图 1（select）、2（copy）
- Dao、Gu，[arXiv:2405.21060v1](https://arxiv.org/pdf/2405.21060v1)，图 5（ssd）
- Peng 等，[arXiv:2503.14456v2](https://arxiv.org/pdf/2503.14456v2)，图 1（goose）、2（update）
- Behrouz 等，[arXiv:2501.00663v1](https://arxiv.org/pdf/2501.00663v1)，图 2（mac）
- Hwang 等，[arXiv:2507.07955v2](https://arxiv.org/pdf/2507.07955v2)，图 1（hnet）
