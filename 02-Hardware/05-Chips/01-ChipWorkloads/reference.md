<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.1 大模型计算负载

**大纲范围**：50B Dense、500B-A40 MoE；Attention、FFN、MoE 的张量形状与计算特征；GEMM、GEMV、Reduction；前向与反向计算、大小 Batch 推理；计算量、数据复用、算术强度、算力与访存瓶颈；芯片性能上限、算力密度与能效。

本节最核心的命题建议确定为：

> **从大模型的计算结构出发，分析训练与推理过程中计算、存储和数据搬运的变化规律，进而推导 AI 芯片需要什么样的计算架构、存储架构和互联能力。**

这也是全书从模型算法进入 AI 计算架构的第一座桥梁。

以下内容可以直接作为 `reference.md` 的主体。书内模型参数沿用你上传的附件，本次未能独立读取 GitHub 中最新的 `model-spec.md`，因此没有自行补造其他冻结参数。第三方架构和技术资料则重新进行了核实。

---

# 一、完整章节目录

建议将原来的六个小节调整为七个主体小节，加一个简短总结。

| 目录 | 核心内容 | 建议篇幅 |
|---|---|---:|
| **5.1.1 AI 计算的基本需求** | 从大模型训练、生成和实时交互理解计算需求 | 7% |
| **5.1.2 张量表示与基本计算** | 张量形状、存储布局、矩阵乘、归约与数据复用 | 10% |
| **5.1.3 大模型训练的前向与反向计算** | Dense、Attention、FFN、MoE、DiT 的前反向计算 | 23% |
| **5.1.4 大模型训练的存储与通信负载** | 激活、梯度、参数更新、重计算、并行通信 | 20% |
| **5.1.5 大模型推理的计算负载** | Prefill、Decode、大小 Batch、多模态与生成式推理 | 18% |
| **5.1.6 算术强度与计算性能仿真** | Roofline、矩阵形状、分块效率、训练与推理负载仿真 | 12% |
| **5.1.7 从计算负载到 AI 芯片架构** | 训练芯片、推理芯片、算力密度、能效与真实架构 | 8% |
| **5.1.8 总结与思考** | 从应用负载反推计算架构 | 2% |

其中 5.1.2、5.1.6 和 5.1.7 同样采用训练案例作为主要切入点。

## 建议三级目录

```markdown
## 5.1.1 AI 计算的基本需求
### 从模型能力到计算需求
### 计算、存储、搬运与时间

## 5.1.2 张量表示与基本计算
### 张量形状与存储布局
### 矩阵乘与归约计算
### 数据复用与分块执行

## 5.1.3 大模型训练的前向与反向计算
### 从一次线性变换到三次矩阵乘
### Attention 与 FFN 的训练计算
### MoE 的稀疏计算与专家负载
### 多模态与扩散模型的训练计算

## 5.1.4 大模型训练的存储与通信负载
### 参数、梯度与优化器状态
### 激活生命周期与重计算
### Microbatch 与梯度累积
### 分布式训练与通信负载

## 5.1.5 大模型推理的计算负载
### Prefill 与多模态编码
### Decode 与大小 Batch 推理
### 扩散生成、流式生成与闭环推理

## 5.1.6 算术强度与计算性能仿真
### 算术强度与 Roofline
### 矩阵形状与计算效率
### 训练与推理的负载对照实验

## 5.1.7 从计算负载到 AI 芯片架构
### 训练与推理的架构需求
### 计算能力、存储带宽与互联
### 算力密度与能效

## 5.1.8 总结与思考
```

这套目录保留了你原稿的主要内容，同时把训练计算和训练存储通信提升为两个独立的核心小节。

---

# 二、5.1.1 AI 计算的基本需求

## 2.1 写作切入点

开篇建议直接提出一个具有工程意义的问题。

**如果今天要为一个 500B-A40 的大模型设计一颗 AI 芯片，应该先确定多少 PFLOPS、多少 GB 显存，还是多少 TB/s 的存储带宽？**

接下来展示四种任务。

| 任务 | 模型执行特征 | 业务目标 |
|---|---|---|
| 50B Dense 预训练 | 大规模前向、反向、参数更新 | 在规定时间内完成训练 |
| 500B-A40 MoE 训练 | 稀疏专家计算、动态路由、跨卡交换 | 提高有效训练吞吐 |
| 大模型在线推理 | Prompt 处理与逐 Token 生成 | 控制首 Token 和连续输出时延 |
| 视频与机器人动作生成 | 多轮网络评估、状态更新、候选生成 | 满足生成质量和交付时限 |

让读者首先看到模型业务之间的差异，再进入数学抽象。

建议开篇采用下面这种正文风格。

> 一个拥有 5000 亿参数的 MoE 模型，在处理一个 Token 时可能只激活其中的 400 亿参数。然而，在训练过程中，系统仍需要管理不同专家的参数、梯度与优化器状态，并将 Token 发送到对应的计算设备。进入在线推理阶段，同一个模型又需要在有限的时间内读取权重、访问历史状态，并完成下一个 Token 的预测。
>
> 当模型从文本生成扩展到视频生成，计算负载再次发生变化。视频被编码为大量时空 Token，扩散模型需要对这些 Token 执行多轮网络计算。对于机器人控制任务，模型每次处理的动作序列可能很短，但动作必须在下一个控制周期之前生成。
>
> 这些差异决定了 AI 芯片对矩阵计算、片上存储、外部存储以及设备互联的不同需求。

## 2.2 建立统一计算抽象

建议全节统一使用以下五个变量。

| 符号 | 含义 | 单位 |
|---|---|---|
| \(F\) | 计算量 | FLOP |
| \(C\) | 同一时刻所需的存储容量 | Byte |
| \(Q\) | 指定存储层级的数据搬运量 | Byte |
| \(T\) | 完成任务所需或允许的时间 | s |
| \(E\) | 完成任务消耗的能量 | J |

由此得到最基础的架构需求。

\[
P_{\mathrm{required}}=\frac{F}{T}
\]

\[
BW_{\mathrm{required}}=\frac{Q}{T}
\]

\[
C_{\mathrm{required}}=\max_t C(t)
\]

\[
P_{\mathrm{power,avg}}=\frac{E}{T}
\]

这里特别强调两个概念：

- 容量决定一个任务能否容纳在指定的存储空间内。
- 带宽决定数据能否在要求的时间内到达计算单元。

同样是 100 GB 的模型权重，在一次训练迭代中被读取多少次，在一次推理中被读取多少次，其结果可能完全不同。

## 2.3 第三方配图建议

### 图 5.1-1 真实大模型训练中的计算与通信活动

建议开篇直接放一张真实的训练 Profiling 图，让读者知道后面的矩阵乘、通信和数据搬运最终在芯片上是什么样子。

![NVIDIA Nsight Systems 大模型训练时间线](https://developer-blogs.nvidia.com/wp-content/uploads/2025/05/nvidia-nsight-systems-timeline-llama-2-sft-job.png)

原图来自 NVIDIA 的训练 Profiling 技术文章，展示真实训练任务的 GPU Kernel、内存活动和执行时间线。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/profiling-llm-training-workflows-on-nvidia-grace-hopper/?utm_source=chatgpt.com)

- [原始图片](https://developer-blogs.nvidia.com/wp-content/uploads/2025/05/nvidia-nsight-systems-timeline-llama-2-sft-job.png)
- [Profiling LLM Training Workflows on NVIDIA Grace Hopper](https://developer.nvidia.com/blog/profiling-llm-training-workflows-on-nvidia-grace-hopper/)

配图后需要说明：

> 如图所示，大模型训练过程中包含持续的矩阵计算、内存访问、设备通信以及部分等待时间。芯片标称的峰值算力，只描述了计算单元在特定条件下的性能上限。实际训练速度还取决于数据何时到达、不同计算任务能否并行执行，以及通信是否阻塞后续计算。

另外可以补充最新的 [SemiAnalysis 对 Trainium3 训练软件栈与 Neuron Explorer 的实测分析](https://newsletter.semianalysis.com/p/amazons-trainium-takes-a-strike-at)，选取其中的训练 Profiling 截图，形成跨架构案例。该文章包含 SemiAnalysis 团队对 Trainium3、TorchTitan 和 TorchNeuron 的实际使用分析。[newsletter.semianalysis.com](https://newsletter.semianalysis.com/p/amazons-trainium-takes-a-strike-at?utm_source=chatgpt.com)

**这里不建议直接展开 Rubin、TPU、Trainium 的规格比较。** 将完整的芯片架构对照留到 5.1.7，读者届时已经具备理解架构取舍的基础。

---

# 三、5.1.2 张量表示与基本计算

这一小节是进入计算架构最重要的基础。需要让读者真正理解三个问题：

1. 模型中的数据是什么形状？
2. 这些数据在存储器中怎样排列？
3. 计算单元怎样读取并处理这些数据？

## 3.1 张量形状与存储布局

建议从不同模型的张量结构开始。

| 模型或模块 | 典型张量形状 | 各维度含义 |
|---|---|---|
| Transformer 输入 | \([B,S,D]\) | Batch、序列、隐藏维度 |
| Attention Q | \([B,S,H_q,D_h]\) | Batch、序列、查询头、头维度 |
| Attention KV | \([B,S,H_{kv},D_h]\) | Batch、序列、KV 头、头维度 |
| 递归状态 | \([B,H,D_k,D_v]\) | Batch、Head、状态矩阵 |
| 图像 | \([B,C,H,W]\) | Batch、通道、高、宽 |
| 视频 Latent | \([B,C,T,H,W]\) | Batch、通道、时间、高、宽 |
| 视频 DiT | \([B,S_v,D]\) | Batch、时空 Token、隐藏维度 |
| MoE 专家输入 | \([M_e,D]\) | 专家接收的 Token、隐藏维度 |

四维张量是 Attention 和视觉模型中最适合讲解布局的例子，但不能把所有大模型张量统一描述成四维。

### 贯穿案例：LLMSys-50B 的 K 张量

使用附件中的模型规格：

\[
B=2,\quad S=128,\quad H_{kv}=4,\quad D_h=256
\]

得到：

\[
K\in \mathbb{R}^{2\times128\times4\times256}
\]

采用 BF16 连续存储：

\[
C_K=2\times128\times4\times256\times2
=512\ \mathrm{KiB}
\]

对应的元素 Stride 为：

\[
[131072,1024,256,1]
\]

元素地址可以写为：

\[
\operatorname{Addr}(b,s,h,d)
=
A_0+2(131072b+1024s+256h+d)
\]

再进一步将 `[B,S,H,D]` 转换为 `[B,H,S,D]`，说明：

- 修改逻辑视图时可以仅改变 Stride。
- 下游计算需要连续数据时，可能发生重新排列。
- 布局转换会引入实际的数据搬运成本。
- 不同的计算顺序会改变访问连续性和数据复用程度。

### 建议自绘图 5.1-2：四维张量的物理存储

建议绘制三联图。

| 左图 | 中图 | 右图 |
|---|---|---|
| 四维 K 张量的立体切片 | 一维连续地址与 Stride | 计算单元实际读取的 Tile |
| 展示 Batch、Head、Sequence | 标出连续地址和跨步地址 | 展示片上缓存和复用 |

这张图值得投入精力绘制，后续 5.2 数据格式、5.3 数据流、存储体系结构章节均可复用。

## 3.2 矩阵乘与归约计算

统一引入三类计算。

| 计算类型 | 数学表达 | 典型应用 | 主要特征 |
|---|---|---|---|
| GEMM | \(Y=XW\) | 训练、Prefill、DiT | 多行输入共享权重 |
| GEMV | \(y=xW\) | 单 Token Decode | 权重复用较低 |
| Batched GEMM | \(Y_i=X_iW_i\) | 多头 Attention | 多组矩阵独立执行 |
| Grouped GEMM | \(Y_e=X_eW_e\) | MoE | 不同专家形状可能不同 |
| Reduction | \(y=\sum_i x_i\) | Softmax、RMSNorm、梯度 | 跨元素归约与同步 |
| Elementwise | \(y_i=f(x_i)\) | SiLU、门控、残差 | 计算较少、读写频繁 |

对于矩阵乘：

\[
X_{M\times K}W_{K\times N}=Y_{M\times N}
\]

计算量为：

\[
F_{\mathrm{GEMM}}=2MKN
\]

在不考虑缓存、额外工作空间和重复读取的理想条件下：

\[
Q_{\min}=b_XMK+b_WKN+b_YMN
\]

统一以 BF16 举例：

\[
I=\frac{2MKN}{2(MK+KN+MN)}
\]

当 \(M=1\)，且权重远大于输入输出时：

\[
I\approx1\ \mathrm{FLOP/Byte}
\]

这就为后面训练和 Decode 的差异埋下伏笔。

## 3.3 数据复用与分块执行

这里只讲到基本计算映射。

一块 \(M_t\times K_t\) 的输入与一块 \(K_t\times N_t\) 的权重进入片上缓冲，生成 \(M_t\times N_t\) 的部分和。

需要解释：

- 输入元素可以被多个输出列复用。
- 权重元素可以被多个输入行复用。
- 部分和需要跨归约维度累加。
- 片上容量决定一次可以容纳多少数据。
- 分块方式影响实际的外存访问次数。

推荐参考：

- [NVIDIA Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)
- [NVIDIA Fully Connected Layers User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-fully-connected/index.html)

这两份资料中的 Tile Quantization、Wave Quantization 和矩阵形状性能曲线非常适合用于本节。[docs.nvidia.com](https://docs.nvidia.com/deeplearning/performance/dl-performance-fully-connected/index.html?utm_source=chatgpt.com)

**章节边界**：FP8、FP4、MXFP、量化尺度和累加精度交给 5.2 展开。具体的脉动阵列、空间并行和数据流交给 5.3 及后续章节。

---

# 四、5.1.3 大模型训练的前向与反向计算

**这是全文最重要的一个小节。**

建议用一个线性层完整推导，再逐步扩展到 Attention、FFN、MoE 和 Diffusion。

## 4.1 从一次线性变换到三次矩阵乘

以前面介绍的线性层为例：

\[
Y=XW
\]

给定来自后续网络的梯度：

\[
G=\frac{\partial\mathcal L}{\partial Y}
\]

就可以得到：

\[
\frac{\partial\mathcal L}{\partial X}=GW^\top
\]

\[
\frac{\partial\mathcal L}{\partial W}=X^\top G
\]

于是，一次训练中的线性层包含以下三个矩阵乘。

| 阶段 | 计算表达 | 输出形状 | 归约维度 |
|---|---|---|---|
| Forward | \(XW\) | \(M\times N\) | \(K\) |
| Dgrad | \(GW^\top\) | \(M\times K\) | \(N\) |
| Wgrad | \(X^\top G\) | \(K\times N\) | \(M\) |

### 图 5.1-3 同一线性层的前向与反向矩阵结构

下面这张是依据附件中 50B 模型投影尺寸生成的示例图。三个矩阵乘使用相同的绝对尺寸标度。



[01-projection.png](https://chatgpt.com/library?file_id=libfile_cb74ade151d0819188ac8ed0f3c77037&account_id=personal)

取：

\[
M=4096,\quad K=6144,\quad N=30720
\]

则单次投影：

\[
F_{\mathrm{fwd}}
=2\times4096\times6144\times30720
\approx1.546\ \mathrm{TFLOP}
\]

一次完整前反向：

\[
F_{\mathrm{train}}\approx4.639\ \mathrm{TFLOP}
\]

正文需要进一步解释：

> 如图所示，三次矩阵乘具有相同的理论计算量，却沿不同的维度执行归约。前向计算生成新的激活，输入梯度需要继续向前一层传播，权重梯度则需要参与梯度累积与参数更新。矩阵形状、数据布局和输出用途的变化，都会影响计算单元的实际执行效率。

这是理解训练芯片为什么需要同时支持多种矩阵形状、快速转置、梯度累积以及高效数据搬运的基础。

---

## 4.2 Attention 与 FFN 的训练计算

### 第一部分：FFN

以 SwiGLU 为例：

\[
U=XW_u
\]

\[
G=XW_g
\]

\[
Z=\operatorname{SiLU}(G)\odot U
\]

\[
Y=ZW_d
\]

假设隐藏维度为 \(D\)，中间维度为 \(D_f\)。

则三个线性投影的前向计算量为：

\[
F_{\mathrm{FFN,fwd}}\approx6MD D_f
\]

前反向主要矩阵乘计算量：

\[
F_{\mathrm{FFN,train}}\approx18MD D_f
\]

需要同时说明：

- Gate 与 Up 投影可以共享输入读取。
- 中间激活可能远大于输入激活。
- SiLU 和逐元素乘法会带来额外向量计算。
- 算子融合可以改变中间结果的读写次数。
- 反向传播需要前向阶段产生的部分中间值。

建议这里增加一张 SwiGLU 模型结构图，将矩阵乘、激活函数、逐元素计算和反向依赖分别着色。

### 第二部分：Attention

对于标准 Attention：

\[
S=\frac{QK^\top}{\sqrt{D_h}}
\]

\[
P=\operatorname{Softmax}(S)
\]

\[
O=PV
\]

忽略 Mask 和 Softmax 等非矩阵计算，完整双向 Attention 的前向主要计算量为：

\[
F_{\mathrm{attn,fwd}}
\approx4BH_qS^2D_h
\]

因果 Attention 如果能够跳过上三角无效计算，长序列下主要计算量约为其一半。

进入反向传播：

\[
dV=P^\top dO
\]

\[
dP=dOV^\top
\]

\[
dS=\operatorname{SoftmaxBackward}(P,dP)
\]

\[
dQ=dSK,\qquad dK=dS^\top Q
\]

此处省略缩放因子，GQA 还需要将共享 KV 对应的梯度贡献正确归并。

这里必须让读者理解：

**Attention 的训练负载不仅来自序列长度的平方增长，还来自中间结果的保存、重计算和跨线程归约。**

### 图 5.1-4 FlashAttention 的分块计算与存储访问

推荐直接使用以下两篇论文的原图。

| 来源 | 推荐图片 | 正文用途 |
|---|---|---|
| [FlashAttention 原论文](https://arxiv.org/pdf/2205.14135) | Figure 1，GPU Memory Hierarchy 与分块计算 | 说明 Attention 中间矩阵带来的 HBM 访问 |
| [FlashAttention-4](https://arxiv.org/abs/2603.05451) | 矩阵计算、Softmax 与流水执行相关架构图 | 说明矩阵算力提升后，其他计算环节可能成为瓶颈 |

FlashAttention 的核心价值在于通过分块与重计算降低 HBM 数据搬运。更新的 FlashAttention-4 则进一步将算法与硬件不同计算单元的扩展差异联系起来。[arxiv.org](https://arxiv.org/abs/2205.14135?utm_source=chatgpt.com)

这里建议同时介绍全书参考模型中的不同 Attention 结构。

| 结构 | 计算负载分析重点 |
|---|---|
| GQA | 查询头和 KV 头数量不同带来的共享 |
| GDN | 递归状态、分块训练与状态更新 |
| DSA | Indexer、稀疏选择和主 Attention 的独立开销 |
| 视觉 Attention | 双向序列与时空 Token 数量 |
| Cross Attention | Query 与 Key/Value 的不同序列长度 |

不用重复前面模型章节的算法推导，重点落在算子形状、状态容量和数据访问。

---

## 4.3 MoE 的稀疏计算与专家负载

这一部分建议从 LLMSys-500B-A40 切入。

500B-A40 的设计价值就在于，它能够说明总参数规模、激活参数规模和实际硬件负载之间的不同关系。

对于一个 MoE 层，设：

- 路由专家数量为 \(E\)。
- 每个 Token 选择 \(k\) 个专家。
- 输入 Token 数量为 \(M\)。
- 专家 \(e\) 接收的 Token 数量为 \(M_e\)。

忽略丢弃和重复处理：

\[
\sum_{e=1}^{E}M_e=kM
\]

均匀分布下：

\[
\overline{M_e}=\frac{kM}{E}
\]

如果某个专家使用 SwiGLU，则其主要前向计算为：

\[
F_e\approx6M_eDD_e
\]

整个路由专家层：

\[
F_{\mathrm{routed}}\approx
\sum_{e=1}^{E}6M_eDD_e
\]

共享专家与 Router 另外计算。

### 图 5.1-5 固定容量与 Dropless MoE 的数据组织

![NVIDIA 固定容量与 Dropless MoE 数据组织结构](https://developer-blogs.nvidia.com/wp-content/uploads/2026/08/capacity-based-versus-dropless-moe-comparison.webp)

- [原始图片](https://developer-blogs.nvidia.com/wp-content/uploads/2026/08/capacity-based-versus-dropless-moe-comparison.webp)
- [NVIDIA：Accelerating Dropless MoE Training in JAX with NVIDIA Transformer Engine](https://developer.nvidia.com/blog/accelerating-dropless-moe-training-in-jax-with-nvidia-transformer-engine/)

这张图很适合放在 Grouped GEMM 之前。它展示了固定专家容量带来的 Padding、Token Overflow，以及 Dropless MoE 对不规则 Token 的组织方式。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/accelerating-dropless-moe-training-in-jax-with-nvidia-transformer-engine/?utm_source=chatgpt.com)

然后引入一个更接近芯片设计的问题。

**相同的有效计算量，为什么分布到不同设备上，训练时间可能完全不同？**

### 图 5.1-6 专家负载与设备映射仿真

下面使用 4,096 个 Token、Top-2、16 个专家和 4 张卡构造教学实验。该配置用于隔离专家放置因素，不代表书内 500B-A40 的冻结配置。



[04-experts.png](https://chatgpt.com/library?file_id=libfile_c20af7099fcc8191bc8d2f5e0818ecc1&account_id=personal)

两组实验保持每个专家收到的 Token 数完全一致，只改变专家到设备的映射。

定义设备负载不均衡程度：

\[
\rho=
\frac{\max_r M_r}
{\frac{1}{R}\sum_r M_r}
\]

其中 \(M_r\) 表示设备 \(r\) 承担的专家分配行数。

左图：

\[
\rho=1.8125
\]

右图：

\[
\rho=1
\]

这说明，即使理论 FLOPs 完全相同，最忙设备所承担的工作量依然可以相差显著。

需要进一步说明，真实运行时还存在 Token 跨卡发送、专家权重驻留、Grouped GEMM 效率和网络竞争，不能直接将 1.8125 当作实际加速比。

建议引用：

- [MegaBlocks](https://arxiv.org/abs/2211.15841)
- [NVIDIA Hybrid Expert Parallel](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/)
- [DeepEP 源项目](https://github.com/deepseek-ai/DeepEP)

这一部分最终得出三个架构需求：

1. 高效支持动态形状的小矩阵和 Grouped GEMM。
2. 支持不规则数据的 Gather、Scatter、Dispatch 和 Combine。
3. 具有能够承载专家通信的高带宽、低延迟互联。

---

## 4.4 多模态与扩散模型的训练计算

我建议这一小节重点写 **ViT、视频 DiT 和动作 DiT**，再补充世界模型。

### ViT 与多模态训练

![Qwen3-VL模型架构](https://arxiv.org/html/2511.21631v2/figures/qwen3vl_arc.jpg)

[Qwen3-VL Figure 1 原图](https://arxiv.org/html/2511.21631v2/figures/qwen3vl_arc.jpg) · [技术报告](https://arxiv.org/html/2511.21631v2)

这张模型原图可以直接用于说明视觉编码、视觉特征注入与语言骨干网络之间的关系。[arxiv.org](https://arxiv.org/html/2511.21631v2?utm_source=chatgpt.com)

建议用它说明多模态训练的三种情况。

| 训练方式 | 视觉编码器 | 语言骨干 | 计算特点 |
|---|---|---|---|
| 视觉特征预提取 | 离线执行 | 参与训练 | 在线计算减少，数据读取增加 |
| 冻结视觉编码器 | 前向计算 | 前反向计算 | 不产生视觉编码器参数梯度 |
| 端到端训练 | 前反向计算 | 前反向计算 | 激活、梯度和通信增加 |

一个简单的冻结策略就足以改变整个训练系统的负载组成。

### 视频 Diffusion 与 Flow Matching 训练

以典型 Flow Matching 训练为例：

\[
x_t=(1-t)x_0+t\epsilon
\]

\[
v^*=\epsilon-x_0
\]

\[
\mathcal L=
\mathbb E_{x_0,\epsilon,t}
\left[
\|v_\theta(x_t,t,c)-v^*\|^2
\right]
\]

这里采用从数据到噪声的时间方向约定。

对于常见的单时间步采样训练，每个样本采样一个 \(t\)，执行一次网络前向与反向。生成阶段则需要沿求解轨迹多次评估网络。

这是训练与推理差异非常值得讲的地方。

### 真实视频模型案例：Wan2.2 T2V-A14B

根据 [Wan2.2 官方模型配置](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_t2v_A14B.py)，其公开配置包括：

| 参数 | 取值 |
|---|---:|
| VAE Stride | \((4,8,8)\) |
| Patch Size | \((1,2,2)\) |
| Hidden Size | 5,120 |
| FFN Dimension | 13,824 |
| Attention Heads | 40 |
| Transformer Layers | 40 |
| 默认采样步数 | 40 |

上述数据来自官方配置。[GitHub](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/wan_t2v_A14B.py?utm_source=chatgpt.com)

以 81 帧、720×1280 视频为例：

\[
T'=\frac{81-1}{4}+1=21
\]

\[
H'=\frac{720}{8}=90,\qquad
W'=\frac{1280}{8}=160
\]

时空 Patch 数量为：

\[
S_v=21\times45\times80=75600
\]

于是其单个 FFN 上投影可以表现为：

\[
[75600,5120]\times[5120,13824]
\]

这已经是一个非常大的矩阵。

### 动作 DiT 案例：GR00T N1

[GR00T N1 技术报告 Figure 2](https://arxiv.org/html/2503.14734v2) 展示了视觉语言模型和动作生成模块的组合。论文还报告了在 L40、BF16 条件下生成 16 个动作块内动作的测量结果。[arxiv.org](https://arxiv.org/html/2503.14734v2?utm_source=chatgpt.com)

建议将其与 Wan2.2 并排比较。

| 对照维度 | 视频 DiT | 动作 DiT |
|---|---|---|
| 输入主体 | 大规模时空 Token | 动作 Token 与条件特征 |
| 矩阵形状 | 可能具有很大的 \(M\) | 部分投影的 \(M\) 较小 |
| 计算特点 | 长序列、密集矩阵乘 | 短序列、重复执行 |
| 重要指标 | 视频生成时间、吞吐 | 动作块时延、控制频率 |

**这里需要纠正一个容易出现的误区。Diffusion 不等于小矩阵计算。**

视频 DiT 可以具有比普通语言模型训练更大的 Token 维度。动作生成、局部模块、短序列扩散则可能面对小矩阵效率问题。动作数量也不能直接替代每个投影实际参与计算的行数，需要从实现或 Trace 中提取。

这一组差异应成为 5.1.6 的核心仿真实验之一。

---

# 五、5.1.4 大模型训练的存储与通信负载

前一小节回答训练需要计算什么，这一小节回答这些计算为什么需要大容量存储、高带宽存储和高性能互联。

## 5.1 参数、梯度与优化器状态

以典型混合精度 AdamW 训练作为基础示例。

| 数据 | 示例精度 | 每参数字节数 |
|---|---|---:|
| 计算权重 | BF16 | 2 |
| 梯度 | BF16 | 2 |
| Master Weight | FP32 | 4 |
| Adam 一阶矩 | FP32 | 4 |
| Adam 二阶矩 | FP32 | 4 |
| 合计 | | 16 |

得到未分片的模型状态容量：

\[
C_{\mathrm{state}}\approx16P
\]

| 模型 | 推理 BF16 权重 | 示例训练状态容量 |
|---|---:|---:|
| LLMSys-50B Dense | 100 GB | 800 GB |
| LLMSys-500B-A40 MoE | 1 TB | 8 TB |

以上采用十进制单位，未包含激活、临时缓冲和通信工作空间。

这里必须强调：

- A40 描述的是每 Token 的激活参数规模。
- 常规全参数训练需要管理全部可训练专家的模型状态。
- 优化器分片、参数分片和卸载会改变单卡容量。
- FP8 训练可以降低部分计算输入和通信开销，Master Weight、梯度与优化器状态仍要按实际实现计算。

全书正式训练案例可以使用 FP8 混合精度。当前 BF16 算例主要用于隔离矩阵形状与数据搬运因素，方便读者复算。

## 5.2 激活生命周期与重计算

建议引入激活峰值显存表达式：

\[
C_{\mathrm{peak}}
=
\max_t
\left[
C_W(t)+C_G(t)+C_{\mathrm{opt}}(t)
+C_{\mathrm{act}}(t)+C_{\mathrm{temp}}(t)
\right]
\]

结合前向和反向逐层解释：

- 前向阶段不断产生后续反向需要的激活。
- 反向开始附近可能产生较高的激活占用。
- 反向逐层使用并释放保存的激活。
- Activation Checkpointing 可以通过增加部分前向重计算降低保存量。

### 图 5.1-7 激活生命周期与重计算

这一部分强烈建议使用 PyTorch 官方技术文章里的动态图或原始静态图。

[PyTorch：Current and New Activation Checkpointing Techniques](https://pytorch.org/blog/activation-checkpointing-techniques/)

重点选择以下三组内容：

| 原图主题 | 用途 |
|---|---|
| Eager Mode 的激活生命周期 | 展示激活逐步累积和释放 |
| Activation Checkpointing | 展示哪些激活被保存、哪些重新计算 |
| Speed-Memory Trade-off | 展示计算时间与峰值显存之间的取舍 |

这篇文章对于激活保存、重计算及其性能影响有直观的技术解释，非常适合用作本节的主要教学材料。[PyTorch](https://pytorch.org/blog/activation-checkpointing-techniques/?utm_source=chatgpt.com)

同时增加一个自有实验。

固定模型层数和序列长度，扫描 Checkpoint 分段数量，输出：

- 横轴为训练执行时间。
- 纵轴为峰值显存。
- 每个点代表一种激活保存策略。
- 标注无重计算、选择性重计算、整层重计算。

这张图应当画成 Pareto 曲线，并区分解析估算与实际测量结果。

## 5.3 Microbatch 与梯度累积

这是原稿比较缺乏、但对训练芯片理解非常重要的内容。

固定一次参数更新处理的 Token 数量：

\[
M_{\mathrm{update}}
=M_{\mathrm{micro}}\times N_{\mathrm{acc}}
\]

在数据并行场景进一步扩展为：

\[
M_{\mathrm{global}}
=M_{\mathrm{micro}}\times N_{\mathrm{acc}}\times DP
\]

暂不考虑 Padding 和各卡不同长度产生的差异。

### 图 5.1-8 固定训练 Token 数时的激活与权重搬运变化

下面是依据前面 50B 单个线性投影生成的解析实验。



[02-update.png](https://chatgpt.com/library?file_id=libfile_77a1b35fc4f08191ba2b6555c690b05c&account_id=personal)

实验设置：

- \(K=6144\)，\(N=30720\)。
- 单卡每次参数更新累计 8,192 行。
- BF16 权重和激活。
- 每个 Microbatch 前向与 Dgrad 各读取一次权重。
- 忽略跨调用权重驻留。

权重容量：

\[
C_W=6144\times30720\times2
=360\ \mathrm{MiB}
\]

输入激活容量：

\[
C_X=2M_{\mathrm{micro}}K
\]

一次更新内该投影的权重读取量：

\[
Q_W=
2C_W\frac{8192}{M_{\mathrm{micro}}}
\]

| Microbatch 行数 | 累积次数 | 单份输入激活 | 权重读取量 |
|---:|---:|---:|---:|
| 128 | 64 | 1.5 MiB | 45 GiB |
| 512 | 16 | 6 MiB | 11.25 GiB |
| 2,048 | 4 | 24 MiB | 2.81 GiB |
| 8,192 | 1 | 96 MiB | 0.70 GiB |

这里读者可以非常直观地理解：

> 随着 Microbatch 增大，一次矩阵乘可以处理更多输入行，提高权重复用程度。同时，单次前向需要保留的激活也会增加。因此，训练系统在选择 Microbatch 时，需要综合考虑矩阵执行效率、显存容量和数据搬运量。

这个实验比单独讲解 Batch Size 的定义更有价值。

---

## 5.4 分布式训练与通信负载

建议从最简单的数据并行开始。

### 数据并行

每个设备计算局部梯度：

\[
G=\frac{1}{R}\sum_{r=1}^{R}G_r
\]

对于 Ring AllReduce，在理想均匀分块下，每个设备发送的数据量近似为：

\[
Q_{\mathrm{AR,send}}
=2\frac{R-1}{R}C_G
\]

接收量相同。需要注明统计的是单向发送字节还是双向总流量。

### 张量并行、参数分片与专家并行

| 并行方式 | 典型通信 | 负载特征 |
|---|---|---|
| DP | AllReduce | 梯度同步 |
| TP | AllReduce、ReduceScatter、AllGather | 层内频繁通信 |
| FSDP/ZeRO | AllGather、ReduceScatter | 参数和梯度分片 |
| PP | Send、Recv | 相邻阶段激活与梯度传递 |
| EP | All-to-All | Token 动态重分布与返回 |
| CP | KV 或其他序列分块交换 | 长上下文 Attention |

这里不需要提前完整讲解分布式训练策略。重点是让读者看到，模型结构会产生不同类型的通信需求。

### 推荐图 5.1-9 计算与通信重叠

建议采用两张真实或基于 Trace 的时间线：

- 上图为反向计算结束后进行梯度同步。
- 下图为梯度分桶后与反向计算重叠。
- 进一步加入一个最慢 Rank 拖延同步的情况。

定义：

\[
T_{\mathrm{step}}
=
T_{\mathrm{compute}}
+
T_{\mathrm{comm,exposed}}
+
T_{\mathrm{other,exposed}}
\]

重点解释暴露在关键路径上的通信时间。

建议使用三类资料共同支撑：

1. [NVIDIA Hybrid Expert Parallel](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/)
2. [SemiAnalysis Trainium3 Training Analysis](https://newsletter.semianalysis.com/p/amazons-trainium-takes-a-strike-at)
3. [MLPerf Training v6.1 官方分析](https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/)

MLPerf Training v6.1 已经覆盖更大规模的训练集群，并新增 Qwen3.5-397B GRPO 等训练任务，适合将预训练、后训练与计算系统联系起来。[mlcommons.org](https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/?utm_source=chatgpt.com)

### 补充案例：强化学习训练

结合前面章节的 GRPO、RLVR 和 Agentic RL，用一小段解释：

| 阶段 | 典型负载 |
|---|---|
| Rollout | 长短不一的自回归推理 |
| Reward 或 Verifier | 模型评估、规则验证、环境执行 |
| Log Probability | 批量前向计算 |
| Policy Update | 前向、反向和参数更新 |
| Weight Sync | 模型权重同步 |

这里能让读者理解，现代训练系统内部可能包含大量推理负载。后训练同样可以对低延迟生成、长上下文状态以及模型权重同步提出要求。

---

# 六、5.1.5 大模型推理的计算负载

这一节复用前面已经建立的张量、计算、存储和通信分析方法。

无需重新介绍 Transformer 算法。

## 6.1 Prefill 与多模态编码

Prefill 与训练前向拥有相似的矩阵计算结构。

\[
M=\sum_{i=1}^{B}S_i
\]

对于有效 Token 紧密排列的投影层，\(M\) 可以由多个请求实际参与计算的 Token 数构成。

| 计算内容 | 训练 | Prefill |
|---|---|---|
| 大规模矩阵乘 | 有 | 有 |
| Attention | 有 | 有 |
| 保存反向激活 | 视策略而定 | 通常无需 |
| 梯度计算 | 有 | 无 |
| 参数更新 | 有 | 无 |
| 生成状态写入 | 依模型而定 | KV 或递归状态 |

多模态场景继续复用 Qwen3-VL 的原始架构图，区分：

- ViT 处理的视觉 Patch 数量。
- 图像压缩或合并后的视觉 Token 数量。
- 进入 Backbone 的总 Token 数量。
- 不同阶段对 TTFT 的贡献。

## 6.2 Decode 与大小 Batch 推理

对于标准自回归 Decode：

\[
M\approx B_{\mathrm{active}}
\]

单个 Token 的投影计算量与当前有效请求数量近似成正比。

对于 Dense 权重：

\[
Q_W\approx Pb_W
\]

在一次 Decode 迭代内，如果多个请求共享同一份权重读取，则平均每个 Token 对应的权重读取为：

\[
Q_{W,\mathrm{token}}\approx\frac{Pb_W}{B}
\]

但 KV Cache 与每个请求各自的历史状态相关。

标准 GQA 的单层 KV 读取近似为：

\[
Q_{\mathrm{KV,layer}}
\approx2BSH_{kv}D_hb_{kv}
\]

对于附件中的 GQA 模块：

\[
H_{kv}=4,\quad D_h=256
\]

BF16 下：

\[
C_{\mathrm{KV/token/layer}}
=2\times4\times256\times2
=4096\ \mathrm{Byte}
\]

即每 Token、每层 4 KiB。

当上下文长度达到 32K 时，单请求单个此类 Attention 层的历史 KV 容量为：

\[
32768\times4096=128\ \mathrm{MiB}
\]

如果该层对所有历史 KV 完整读取一次，理想读取量也为 128 MiB。

全模型计算必须根据实际的 GQA、GDN、DSA 层数量分别累计。

### 大小 Batch 的核心变化

| 指标 | 小 Batch | 大 Batch |
|---|---|---|
| 权重复用 | 较低 | 提高 |
| 投影矩阵 | GEMV 或窄 GEMM | 更宽的 GEMM |
| KV 总访问量 | 较少 | 增加 |
| 并行计算机会 | 有限 | 增多 |
| 单请求延迟 | 与调度及资源有关 | 可能因排队和执行增加 |
| MoE 专家覆盖率 | 相对较低 | 可能提高 |

对于 MoE，可以进一步引入简单独立均匀路由假设下的专家覆盖估计：

\[
E_{\mathrm{active}}
=
E\left[
1-\left(1-\frac{k}{E}\right)^B
\right]
\]

用它说明 Batch 增大后，更多专家权重可能被访问。

### 第三方实测曲线

这里优先使用 [SemiAnalysis InferenceX V2](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)。

建议选取两类原始曲线。

- 单用户生成速度与系统总吞吐的关系。
- 不同硬件、并行方式和部署配置下的吞吐变化。

InferenceX 提供实际系统配置与推理性能分析，可以和后面的理想 Roofline 模型形成对照。[InferenceX](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper?utm_source=chatgpt.com)

图注必须注明模型、输入输出长度、并行策略、精度、推理框架和测试配置。

---

## 6.3 扩散生成、流式生成与闭环推理

建议单独使用三类不同模型的原始结构图。

### 视频生成

视频扩散推理总时间可以写成：

\[
T_{\mathrm{video}}
=
T_{\mathrm{encoder}}
+
\sum_{i=1}^{N_{\mathrm{NFE}}}T_{\mathrm{DiT},i}
+
T_{\mathrm{VAE}}
\]

其中 NFE 表示实际网络评估次数。

需要区分采样步数与真实网络调用次数，特别是 CFG、不同求解器和多阶段专家模型。

### 流式语音生成

推荐采用：

[PersonaPlex 原论文 Figure 1，第 2 页](https://research.nvidia.com/labs/adlr/files/personaplex/personaplex_preprint.pdf#page=2)

该图展示双工语音模型的整体结构和不同输入条件。[research.nvidia.com](https://research.nvidia.com/labs/adlr/files/personaplex/personaplex_preprint.pdf?utm_source=chatgpt.com)

重点解释音频帧、Codec Token、多个 Codebook 与实时生成周期的关系。

语音任务还需要关注：

\[
RTF=\frac{T_{\mathrm{compute}}}{T_{\mathrm{audio}}}
\]

持续流式处理通常要求长期平均实时率满足实时要求，同时满足单帧响应和抖动约束。

### 世界模型与动作规划

![V-JEPA 2-AC 世界模型规划结构](https://arxiv.org/html/2506.09985v1/vjepa2-mpc.png)

[V-JEPA 2-AC Figure 7 原图](https://arxiv.org/html/2506.09985v1/vjepa2-mpc.png) · [原论文](https://arxiv.org/html/2506.09985v1)

该图展示了世界模型利用候选动作和未来状态预测进行规划的过程。[arxiv.org](https://arxiv.org/html/2506.09985v1?utm_source=chatgpt.com)

这里建议用数学表达解释其负载：

\[
F_{\mathrm{planning}}
\approx
N_{\mathrm{iter}}
N_{\mathrm{candidate}}
H
F_{\mathrm{predict}}
\]

候选轨迹可以并行计算，但部分时序状态预测和迭代优化仍存在依赖。

最终建立下面这张对照表。

| 模型 | 计算规模主要来源 | 串行依赖 | 交付指标 |
|---|---|---|---|
| 自回归 LLM | 参数、上下文、并发 | 输出 Token | TPOT |
| 视频 DiT | 时空 Token、网络评估次数 | 去噪步骤 | 单视频生成时间 |
| 流式语音 | 帧、Codec、Codebook | 音频生成依赖 | RTF、帧时延 |
| 动作 DiT | 动作块与条件特征 | 求解步骤 | 动作块延迟 |
| 世界模型 | 候选轨迹、预测长度 | 状态预测与规划迭代 | 控制周期 |

---

# 七、5.1.6 算术强度与计算性能仿真

这一节建议采用完整实验式写法。

**Roofline 应当作为验证前面计算负载分析的实验工具。**

前面每一个重要结论，在这里都可以通过改变模型和硬件参数进行观察。

## 7.1 实验平台与数学模型

先建立一个抽象 AI 加速器。

| 参数 | 教学默认值 | 是否可调整 |
|---|---:|---|
| BF16 矩阵峰值 | 1 PFLOP/s | 是 |
| 外存带宽 | 4 TB/s | 是 |
| 片上存储容量 | 64 MiB | 是 |
| 片上数据带宽 | 独立配置 | 是 |
| 输出 Tile | \(64\times128\) | 是 |
| 并行 Tile 数量 | 独立配置 | 是 |
| Kernel 发射时间 | 独立配置 | 是 |
| 通信带宽与延迟 | 独立配置 | 是 |

以上用于构造教学实验，不对应某一款真实芯片。

基础 Roofline：

\[
I=\frac{F}{Q}
\]

\[
P_{\mathrm{attainable}}
\leq
\min(P_{\mathrm{peak}},I\times BW)
\]

分界点：

\[
I_{\mathrm{ridge}}
=
\frac{P_{\mathrm{peak}}}{BW}
\]

上述示例芯片：

\[
I_{\mathrm{ridge}}=250\ \mathrm{FLOP/Byte}
\]

进一步扩展到不同存储层级：

\[
T_{\mathrm{lb}}=
\max\left(
\frac{F}{P_{\mathrm{peak}}},
\frac{Q_{\mathrm{HBM}}}{BW_{\mathrm{HBM}}},
\frac{Q_{\mathrm{SRAM}}}{BW_{\mathrm{SRAM}}}
\right)
\]

后续再增加形状效率、调度、通信和无法重叠的时间。

## 7.2 实验一：同一权重从 GEMV 到 GEMM

固定：

\[
K=6144,\qquad N=30720
\]

扫描：

\[
M=1,2,4,\ldots,8192
\]

### 图 5.1-10 Roofline 与投影耗时下界



[03-roofline.png](https://chatgpt.com/library?file_id=libfile_404a180b121c8191b75a7ebd49bb5a95&account_id=personal)

基于前面的理想 BF16 流量假设：

\[
I(M)=\frac{MKN}{MK+KN+MN}
\]

代入具体尺寸：

\[
I(M)=\frac{M}{1+M/5120}
\]

将 \(I=250\) 代入：

\[
M\approx263
\]

因此，在这个抽象硬件和流量假设下，投影从带宽受限向算力受限转变的理论分界大约位于 263 行。

这张图可以直接串联：

- 单请求 Decode。
- 多请求 Decode。
- 小 Microbatch 训练。
- 大 Microbatch 训练。
- Prefill。

必须说明，263 只是该单个投影的解析分界，不能直接解释为真实系统的最佳 Batch Size。

---

## 7.3 实验二：相同 FLOPs 的异形矩阵

保留你原稿中这个实验，我认为它是最值得保留的一组。

| 参数 | 矩阵 A | 矩阵 B |
|---|---:|---:|
| \(M\) | 32 | 1,024 |
| \(N\) | 1,024 | 32 |
| \(K\) | 1,024 | 1,024 |
| FLOPs | 67.1 M | 67.1 M |
| 理想 BF16 流量 | 2.125 MiB | 2.125 MiB |
| Tile | 64×128 | 64×128 |
| 有效输出比例 | 50% | 25% |

定义：

\[
\eta_{\mathrm{tile}}
=
\frac{MN}
{\lceil M/M_t\rceil M_t
\lceil N/N_t\rceil N_t}
\]

建议生成三张图：

1. 两个矩阵覆盖计算 Tile 的几何结构图。
2. 不同 Tile 尺寸下的有效计算比例热力图。
3. 不同并行 Tile 数量下的执行波次数与预测时延。

真实硬件还存在动态 Tile、不同 Kernel 选择和尾块处理，几何有效比例只代表一种简化映射的效率上限。

该实验的核心观点是：

> 两个矩阵即使拥有相同的理论计算量、相同的数据搬运量和相同的 Roofline 坐标，也可能由于计算阵列映射与并行度不同，表现出不同的执行时间。

---

## 7.4 实验三：训练前向、Dgrad 与 Wgrad

这是建议新增的训练专属实验。

固定模型的 \(K,N\)，改变 Microbatch 行数。

分别仿真：

\[
XW,\qquad dYW^\top,\qquad X^\top dY
\]

输出三类曲线：

| 图形 | 横轴 | 纵轴 |
|---|---|---|
| 三种矩阵乘执行效率 | Microbatch | 有效 TFLOP/s |
| 三种矩阵乘的并行度 | Microbatch | 输出 Tile 数量 |
| 训练阶段时间分布 | Microbatch | Forward、Dgrad、Wgrad 时间 |

重点观察：

- 三者的理论 FLOPs 相同。
- 输出矩阵形状不同。
- Wgrad 沿 Token 维度归约。
- 小 Microbatch 可能导致不同的执行效率。
- 转置和梯度累积还可能增加数据搬运。

只有理想 Roofline 时，采用相同精度和相同读写假设的三者可能得到相同结果。要展示差别，必须加入映射、归约策略或真实 Kernel 测量。

---

## 7.5 实验四：Dense、MoE、视频 DiT 与动作 DiT

| 工作负载 | \(M\) | \(K\) | \(N\) |
|---|---:|---:|---:|
| 50B Dense 训练投影 | 4,096 | 6,144 | 30,720 |
| 50B 单请求 Decode | 1 | 6,144 | 30,720 |
| 50B 大 Batch Decode | 128 | 6,144 | 30,720 |
| MoE 专家投影 | \(M_e\) | 按模型配置 | 按模型配置 |
| Wan2.2 视频 DiT 投影 | 75,600 | 5,120 | 13,824 |
| GR00T 动作 DiT | 从 Trace 获取 | 从配置获取 | 从配置获取 |

建议采用一张四联图：

- 左上展示 Dense 和 MoE 的矩阵结构。
- 右上展示视频 Patch 与动作序列的模型结构差异。
- 左下展示全部算子在 Roofline 中的分布。
- 右下展示单次执行和完整任务的累计时间。

尤其要强调单次计算效率与完整业务时间之间的差异。

一个视频 DiT 的矩阵乘可能具有很高的执行效率，但整个视频生成仍然需要较长时间，因为它需要处理大量 Token 并重复评估网络。

---

## 7.6 实验五：Reduction 与算子融合

建议选择 RMSNorm 和 Softmax。

RMSNorm：

\[
y_i=
\frac{x_i}
{\sqrt{\frac{1}{D}\sum_jx_j^2+\epsilon}}
w_i
\]

需要执行：

- 平方。
- 求和归约。
- 均值与平方根倒数。
- 逐元素缩放。

对照实验：

| 实验 | 实现方式 |
|---|---|
| A | 多个独立 Kernel |
| B | 单个融合 Kernel |
| C | RMSNorm 与 Residual 融合 |
| D | 与后续量化或其他计算进一步融合 |

输出：

- 不同隐藏维度下的执行时间曲线。
- HBM 实际读写量柱状图。
- 有效带宽曲线。
- Kernel 发射次数与归约时间。

矩阵乘适合用 TFLOP/s 表达，归约和访存类算子更适合同时报告有效带宽、时延以及吞吐。

---

## 7.7 实验六：训练的计算、存储和通信平衡

这是最终的综合实验。

固定 LLMSys-50B 和 LLMSys-500B-A40，分别扫描：

- 矩阵算力。
- HBM 带宽。
- 可用显存。
- 片上存储容量。
- 设备互联带宽。
- Microbatch。
- 重计算比例。
- 专家负载不均衡程度。

最终输出三张综合图。

### 图 A：算力与带宽二维热力图

横轴为矩阵峰值，纵轴为 HBM 带宽，颜色为预测训练吞吐。

### 图 B：训练 Step 时间堆叠图

分别展示：

- Forward。
- Dgrad。
- Wgrad。
- Recompute。
- Optimizer。
- Exposed Communication。

### 图 C：吞吐与显存 Pareto 曲线

比较不同 Microbatch、梯度累积次数和重计算策略。

这三张图应当作为进入下一小节芯片架构分析的直接依据。

### 仿真工具与数据要求

建议由 Codex 在章节目录下实现可复现的实验脚本：

```text
scripts/
    workload_shapes.py
    training_memory.py
    training_gemm.py
    moe_balance.py
    roofline.py
    tile_efficiency.py
    reduction.py
    architecture_sweep.py

configs/
    accelerator.yaml
    training.yaml
    inference.yaml
```

不同模型的冻结参数直接引用全书统一配置。

必要时使用 [SCALE-Sim v3](https://github.com/scalesim-project/scale-sim-v3) 对选定矩阵执行周期级仿真。

所有结果必须区分：

- 理论上界。
- 解析模型估计。
- 带分块与调度的仿真。
- 公开设备实测。
- 本地设备实测。

---

# 八、5.1.7 从计算负载到 AI 芯片架构

这一小节是前面所有计算分析的最终落点。

我建议这里重点使用 **Hot Chips 2026、Google TPU 8t/8i、SemiAnalysis、Trainium3 和 MLPerf** 的资料。

特别是 TPU 8t 与 TPU 8i，属于非常适合本节的同代训练与推理架构对照案例。

## 8.1 从训练和推理负载推导架构需求

| 架构能力 | 大模型训练 | 大模型推理 |
|---|---|---|
| 矩阵计算 | 长时间持续的前反向 GEMM | 大 GEMM、小 GEMM、GEMV 混合 |
| 向量计算 | 激活、归约、优化器、梯度 | 激活、量化、采样、索引 |
| 片上存储 | Tile、激活、部分和 | 权重热点、KV、递归状态 |
| 外存容量 | 参数、梯度、优化器、激活 | 权重、历史状态、并发请求 |
| 外存带宽 | 激活与梯度读写、参数更新 | 权重读取、KV 访问 |
| 设备互联 | 大规模同步、专家通信 | 模型并行、专家通信、低延迟集合操作 |
| 精度支持 | 混合精度、稳定累加与更新 | 低比特权重、KV 与激活 |
| 主要目标 | 有效训练吞吐、达到目标质量的时间 | 满足时延要求的吞吐与成本 |

要避免把训练和推理简单归纳成两个固定的硬件标签。

训练中的部分优化器、MoE 和小 Batch 操作同样可能受到带宽限制，大 Batch 推理和视频 DiT 也可能主要受到矩阵算力限制。

---

## 8.2 Hot Chips 2026：Google TPU 8t 与 TPU 8i

Hot Chips 2026 的议程已经包含 Google 第八代 TPU 家族，以及 Meta、D-Matrix、NVIDIA LPU、Cerebras 等不同架构方向的报告。[hc2026.hotchips.org](https://hc2026.hotchips.org/?utm_source=chatgpt.com)

[Hot Chips 2026 官方议程](https://hc2026.hotchips.org/)

### 图 5.1-11 TPU 8t 训练计算架构

![Google TPU 8t ASIC 架构图](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png)

[TPU 8t ASIC 原图](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png)

这张图建议对应前面训练章节已经讲过的三个问题：

- 矩阵计算和向量计算怎样保持平衡。
- Embedding 和不规则数据访问怎样处理。
- 多芯片之间怎样进行高吞吐通信。

重点观察 MXU、VPU、SparseCore 和互联设计。

### 图 5.1-12 TPU 8i 推理计算架构

![Google TPU 8i ASIC 架构图](https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png)

[TPU 8i ASIC 原图](https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png)

相同厂商、相同代际、不同主要工作负载，使得这组图片具有很好的教学价值。

根据 Google 官方披露的架构数据：

| 规格 | TPU 8t | TPU 8i |
|---|---:|---:|
| 主要工作负载 | 大规模预训练 | 采样、服务与推理 |
| 网络拓扑 | 3D Torus | Boardfly |
| HBM 容量 | 216 GB | 288 GB |
| 片上 SRAM（Vmem） | 128 MB | 384 MB |
| 峰值 FP4 算力 | 12.6 PFLOPS | 10.1 PFLOPS |
| HBM 带宽 | 6,528 GB/s | 8,601 GB/s |
| 特色模块 | SparseCore 等 | CAE 集合通信加速引擎 |

来源为 Google 官方 [TPU 8t and TPU 8i Technical Deep Dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)。[Google Cloud Blog](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive?utm_source=chatgpt.com)

这组数据值得在正文中进行一次独立计算。

按照公开 FP4 峰值与 HBM 带宽计算：

\[
I_{\mathrm{ridge,8t}}
=
\frac{12.6\times10^{15}}
{6528\times10^9}
\approx1930\ \mathrm{FLOP/Byte}
\]

\[
I_{\mathrm{ridge,8i}}
=
\frac{10.1\times10^{15}}
{8601\times10^9}
\approx1174\ \mathrm{FLOP/Byte}
\]

两者在同一公开精度口径下，呈现不同的理论算力带宽配比。

这意味着 TPU 8i 相对于其峰值矩阵算力，提供了更多的外存带宽，同时拥有更大的片上 Vmem 容量。

注意，FP4 的理论分界只能用于相同精度口径下的架构分析，不能直接与前文 BF16 的 250 FLOP/Byte 进行性能排名，也不能据此推断整机实测速度。

建议正文这样收束：

> 从前面的分析可以看到，大规模训练需要持续执行前向、输入梯度和权重梯度计算，并在多个设备间同步参数和梯度。在线生成则需要频繁访问模型权重、历史状态，并在有限的响应时间内完成跨设备协作。TPU 8t 与 TPU 8i 在矩阵算力、片上容量、HBM 带宽及网络拓扑上的差异，提供了一个观察这些工作负载怎样影响架构设计的实际案例。

---

## 8.3 更多芯片架构与第三方技术解读

建议不要只使用 NVIDIA 和 Google 两家的材料。

| 来源 | 建议引用内容 | 对应正文 |
|---|---|---|
| [Hot Chips 2026](https://hc2026.hotchips.org/) | Google 第八代 TPU Family | 训练与推理的架构分化 |
| [Hot Chips 2026](https://hc2026.hotchips.org/) | Meta 与 D-Matrix 的 3D DRAM 推理加速器报告 | 存储带宽与数据搬运 |
| [Hot Chips 2026](https://hc2026.hotchips.org/) | NVIDIA LPU 异构计算报告 | 低延迟推理计算 |
| [Hot Chips 2026](https://hc2026.hotchips.org/) | Cerebras Rack-Scale Architecture | 晶圆级计算与系统扩展 |
| [SemiAnalysis Trainium3](https://newsletter.semianalysis.com/p/amazons-trainium-takes-a-strike-at) | 训练软件栈、Profiling、实际开发体验 | 有效训练吞吐 |
| [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper) | 推理吞吐与交互速度曲线 | Batch 与服务性能 |
| [SemiAnalysis uBenchX](https://inferencex.semianalysis.com/ubx/blackwell/async-copy-vs-tma) | 异步复制与 TMA 的微基准 | 数据搬运与有效带宽 |
| [MLPerf Training v6.1](https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/) | 训练扩展与实际任务表现 | 有效算力与系统效率 |

Hot Chips 部分目前核验到的是官方报告议程。引用具体芯片内部结构与性能数字时，应继续采用对应演讲原始 Slides 或厂商公开技术资料，避免根据报告标题推断实现细节。

---

## 8.4 算力密度与能效

这一部分建议稍微深入一些，为后面的芯片微架构章节建立评价标准。

### 理论算力

\[
P_{\mathrm{peak}}
=
N_{\mathrm{unit}}
N_{\mathrm{MAC/cycle}}
\times2f
\]

其中一次乘加按两个 FLOP 计。

### 芯片算力密度

\[
D_{\mathrm{peak}}
=
\frac{P_{\mathrm{peak}}}{A_{\mathrm{die}}}
\]

\[
D_{\mathrm{effective}}
=
\frac{P_{\mathrm{effective}}}{A_{\mathrm{die}}}
\]

对于 Chiplet 架构，需要明确分母采用计算裸片总面积、全部裸片面积还是封装面积。

### 计算能效

\[
\eta_{\mathrm{compute}}
=
\frac{P_{\mathrm{effective}}}{P_{\mathrm{power}}}
\]

进一步落实到业务：

\[
E_{\mathrm{token}}
=
\frac{E_{\mathrm{total}}}{N_{\mathrm{token}}}
\]

\[
E_{\mathrm{video}}
=
\frac{E_{\mathrm{total}}}{N_{\mathrm{video}}}
\]

\[
E_{\mathrm{train}}
=
\int_0^{T_{\mathrm{target}}}P(t)\,dt
\]

这里可以再加一个面向芯片设计的简化能量模型：

\[
E_{\mathrm{total}}
\approx
F e_{\mathrm{compute}}
+
\sum_l Q_l e_l
+
E_{\mathrm{static}}
\]

其中 \(e_l\) 为不同层级存储或互联每搬运一个字节的能量。

这就能够自然引出：

- 提高矩阵计算阵列密度的价值。
- 增加片上存储可能减少的外存访问。
- 数据搬运与低精度计算之间的关系。
- 高峰值算力在负载不匹配时产生的资源闲置。
- 功耗约束下训练和推理的不同架构优化方向。

### 建议仿真图 5.1-13

采用三联图。

| 左图 | 中图 | 右图 |
|---|---|---|
| 峰值算力与有效吞吐 | HBM 带宽与有效吞吐 | 功耗与任务能量 |
| 展示算力增加后的收益递减 | 展示带宽不足时的影响 | 展示不同工作点的能效 |

所用能量参数必须注明来源；缺乏真实芯片数据时，可以使用归一化能量模型进行敏感性分析。

---

# 九、5.1.8 总结与思考

这一节建议只保留一段总结和三个思考题。

**建议正文：**

> 大模型的计算负载由模型结构、执行阶段、输入规模与业务目标共同决定。训练过程中，前向传播、反向传播和参数更新形成了不同形状的矩阵计算，并伴随激活保存、梯度累积和设备通信。推理过程中，首次输入处理、逐 Token 生成以及多轮扩散计算又表现出不同的数据复用和时间约束。通过分析张量形状、计算量、存储容量、数据搬运量和算术强度，可以进一步判断工作负载对矩阵计算、片上存储、外部带宽以及互联能力的要求。这些需求构成了后续 AI 芯片计算架构设计的基础。

**思考题：**

1. 两颗芯片具有相同的 BF16 峰值算力，其中一颗拥有两倍 HBM 带宽。它在哪些训练和推理工作负载中更可能获得明显收益？
2. 500B-A40 MoE 模型的激活参数少于 50B Dense，为什么实际训练时间仍然可能更长？
3. 如果片上 SRAM 容量增加一倍，而矩阵计算阵列面积相应减少，应当通过哪些工作负载评估这种设计的收益？

---

# 十、全节配图规划

建议正文最终保留 **16～20 张主图**，以第三方原图、模型结构图、芯片架构图和可复现曲线为主。

| 编号 | 图名 | 图形类型 | 来源 |
|---|---|---|---|
| 01 | 真实训练计算与通信时间线 | Profiling | NVIDIA |
| 02 | 四维张量与物理存储 | 立体切片与地址布局 | 自绘 |
| 03 | GEMM 分块与数据复用 | Tile 结构 | NVIDIA / 自绘 |
| 04 | Forward、Dgrad、Wgrad | 矩阵几何图 | 本文已生成 |
| 05 | SwiGLU 前反向计算 | 模型结构 | 自绘 |
| 06 | Attention 分块与存储访问 | 算法与存储架构 | FlashAttention |
| 07 | MoE 容量与动态数据组织 | 张量结构 | NVIDIA |
| 08 | 专家设备映射与负载分布 | 热力图 | 本文已生成 |
| 09 | 多模态模型架构 | 模型结构 | Qwen3-VL |
| 10 | 视频 DiT 与动作 DiT | 模型结构对照 | Wan、GR00T |
| 11 | 激活生命周期与重计算 | 生命周期图 | PyTorch |
| 12 | Microbatch 与激活、权重读取 | 双曲线 | 本文已生成 |
| 13 | 训练计算与通信重叠 | 多设备时间线 | NVIDIA / SemiAnalysis |
| 14 | 推理吞吐与交互速度 | 真实测量曲线 | InferenceX |
| 15 | 语音或世界模型推理 | 模型结构 | PersonaPlex、V-JEPA |
| 16 | GEMV 到 GEMM 的 Roofline | 双曲线 | 本文已生成 |
| 17 | 异形矩阵与 Tile 利用率 | 网格与热力图 | 仿真 |
| 18 | 训练架构与参数敏感性 | 热力图、堆叠图 | 仿真 |
| 19 | TPU 8t 架构 | ASIC Block Diagram | Google |
| 20 | TPU 8i 架构 | ASIC Block Diagram | Google |

## 已生成的可复现实验素材

本次直接生成了四张可以用于书稿的静态例图，并附上绘图脚本。没有生成 HTML 或 ZIP。

| 文件 | 内容 |
|---|---|
| [01-projection.png](https://chatgpt.com/library?file_id=libfile_cb74ade151d0819188ac8ed0f3c77037&account_id=personal) | 前向与反向矩阵结构 |
| [02-update.png](https://chatgpt.com/library?file_id=libfile_77a1b35fc4f08191ba2b6555c690b05c&account_id=personal) | Microbatch 与激活、权重读取 |
| [03-roofline.png](https://chatgpt.com/library?file_id=libfile_404a180b121c8191b75a7ebd49bb5a95&account_id=personal) | Roofline 与时延下界 |
| [04-experts.png](https://chatgpt.com/library?file_id=libfile_c20af7099fcc8191bc8d2f5e0818ecc1&account_id=personal) | MoE 专家负载热力图 |
| [workload.py](https://chatgpt.com/library?file_id=libfile_bda5e4513a10819190abe4602628680b&account_id=personal) | 四张图的可复现 Python 脚本 |

这些图属于解析计算和教学仿真，尚未包含真实芯片 Kernel 实测。

---

# 十一、给 Codex 的正文写作要求

建议将下面这段一并放入 `reference.md`，作为正式生成 `main.md` 时的约束。

```markdown
# 5.1 大模型计算负载写作要求

## 核心定位

本节是 LLMSys 从模型算法进入 AI 计算架构的过渡章节。

以模型结构和业务执行需求为起点，逐步推导矩阵计算、
向量计算、存储容量、数据搬运、设备通信和芯片性能需求。

训练相关内容占主要篇幅，推理作为重要对照。

## 贯穿模型

1. 使用全书 model-spec.md 中冻结的 LLMSys-50B Dense
   和 LLMSys-500B-A40 MoE 配置。
2. 不得自行修改隐藏维度、专家数量、Top-K、Attention 类型
   和激活参数规模。
3. 多模态、视频 DiT、动作 DiT、语音与世界模型必须融入
   对应训练和推理小节。
4. 使用真实公开模型配置作为扩展案例，并注明来源。
5. 全书训练主案例采用 FP8 混合精度，允许使用统一 BF16
   口径的独立实验隔离矩阵形状和复用因素。

## 技术展开

1. 必须完整推导 Forward、Dgrad、Wgrad 三个矩阵乘。
2. 必须解释 Attention、FFN、MoE 的计算形状、
   数据复用、反向依赖和数据搬运。
3. 必须解释张量的逻辑形状、Stride、存储地址和分块执行。
4. 必须区分模型总参数、激活参数、模型状态和激活容量。
5. 必须解释 Microbatch、梯度累积、重计算与通信重叠。
6. 必须区分训练、Prefill、Decode、Diffusion 和闭环推理。
7. 最终从负载推导矩阵计算、向量计算、片上存储、
   HBM 和互联的架构需求。

## 图片要求

1. 优先采用 reference.md 中指定的原始论文图、
   厂商架构图、技术文章图和公开实测曲线。
2. 保留 Google TPU 8t、TPU 8i 两张 ASIC 架构原图。
3. 保留 NVIDIA 训练 Profiling 和 Dropless MoE 结构图。
4. 保留 Qwen3-VL、FlashAttention、GR00T、
   V-JEPA 等具有明确原理解释价值的模型原图。
5. 优先使用 SemiAnalysis、MLPerf、Hot Chips 的公开材料。
6. 每张图必须融入正文，在图前引入问题，
   图后解释结构、现象、原因和系统含义。
7. 图片保存到 images/，记录原始链接、作者、
   图号和必要的转载许可信息。
8. 自绘架构图采用 draw.io，线宽 1.6，
   白色或透明背景，采用明亮配色。
9. 减少普通流程图，多使用矩阵结构、张量切片、
   芯片架构、执行时间线、热力图与实验曲线。

## 仿真实验

必须包含以下六组实验：

1. 固定权重的 GEMV 到 GEMM 行数扫描。
2. 相同 FLOPs 和理想字节量的异形矩阵实验。
3. Forward、Dgrad、Wgrad 计算效率实验。
4. Dense、MoE、视频 DiT 和动作 DiT 负载对照。
5. Reduction 与算子融合实验。
6. 训练计算、显存、互联和重计算综合实验。

每组实验必须明确输入参数、控制变量、计算公式、
输出图形、实验结论和适用边界。

输出可复现 Python 脚本、原始数据和静态图。
禁止将解析模型和仿真数据描述为真实芯片实测。

## 行文要求

以技术原理组织正文，论文、产品和公开实测用作证据。

按照具体问题、模型结构、数学推导、实际案例、
实验验证、架构含义的顺序自然展开。

避免论文逐篇介绍、厂商产品罗列和连续表格堆叠。
避免只有一段正文的三级标题。
避免重复前面章节已经讲解的模型算法。

5.2 负责展开数据格式和精度。
5.3 负责展开并行计算、阵列与数据流。
后续章节展开 GPU、NPU、存储体系和互联实现。

5.1 必须为上述章节提供明确的计算负载依据。
```

---

**我认为这一版相较于原稿最重要的提升，是让读者真正经历一次从训练业务需求到芯片架构设计的推导。**

读完 5.1，读者应该能够拿到一个新的模型结构，独立计算其主要矩阵形状、训练状态容量、激活与数据搬运量，判断训练和推理的性能瓶颈，并解释为什么 TPU 8t 和 TPU 8i 会选择不同的算力、存储和互联配置。

这才是《大模型计算负载》作为 AI 计算架构开篇应当承担的任务。