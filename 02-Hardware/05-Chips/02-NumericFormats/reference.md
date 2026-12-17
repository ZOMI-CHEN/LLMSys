<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.2 计算精度与数据格式

**大纲范围**　数值表示：FP32、TF32、FP16、BF16、FP8、FP4、INT8/INT4；低精度格式：MXFP8、MXFP6、MXFP4、NVFP4；Block Scaling、累加精度与混合精度

**贯穿模型写作切入点**　给两模型分别列权重、activation、梯度和累加精度，并把块尺度字节计入通信和容量。

我建议保留你列出的全部数据格式，重新组织章节结构，重点增加**数值误差、张量分布、混合精度计算、硬件实现以及不同模型对精度的需求差异**。

这一节非常重要。5.1 解决了大模型需要什么样的计算负载，5.2 要进一步回答一个直接影响 AI 芯片设计的问题：

> 大模型中的每一次计算，究竟需要多少比特？降低计算精度能够节省多少计算、存储和通信资源？为此又需要付出什么代价？

## 1.2 当前最需要解决的六个问题

### 问题一：缺少从数值计算原理出发的介绍

目前直接从 FP32、TF32、BF16 开始介绍，读者可能知道 BF16 有 8 位指数、7 位尾数，却不知道为什么如此设计。

建议先解决几个基础问题。

- 为什么计算机无法精确表示所有实数？
- 为什么 FP16 和 BF16 同样占用两个字节，却具有不同的训练稳定性？
- 为什么大模型需要更大的动态范围？
- 为什么 FP8 可以用于训练，而直接使用 INT8 训练困难得多？
- 为什么 FP4 需要额外的 Scale？
- 为什么两个低精度数据相乘，往往需要更高精度进行累加？

这些问题需要通过数值例子、数轴、分布图和误差曲线解释。

### 问题二：数据格式与计算精度混在了一起

这一点建议作为全节的核心认知。

一个标记为 FP8 的模型，内部可能同时存在 FP32、BF16、FP8 甚至 INT8 数据。

| 精度类型 | 作用 | 典型例子 |
|---|---|---|
| 存储精度 | 张量在显存中的表示 | INT4 权重 |
| 输入精度 | 送入计算单元的数据类型 | FP8 × FP8 |
| 乘法精度 | 乘法器实际执行的数值运算 | FP8 乘法 |
| 累加精度 | 部分和的保存与归约 | FP32 Accumulator |
| 输出精度 | 算子输出张量类型 | BF16 |
| 通信精度 | 跨设备传输的数据类型 | FP8 激活通信 |
| 更新精度 | 参数与优化器状态更新 | FP32 Master Weight |

TF32 尤其值得单独解释。它是 NVIDIA 提供的一种计算模式，通常使用 FP32 存储输入，在 Tensor Core 运算中降低输入有效精度。直接将 TF32 与 BF16 并列为模型存储格式容易误导读者。[PyTorch main documentation](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html?utm_source=chatgpt.com)

### 问题三：缺少大模型自身的数值分布

低精度计算的困难来自真实模型中的数据分布。

建议增加以下内容。

- Weight 与 Activation 的分布差异。
- Forward 与 Backward 的数值范围差异。
- 不同 Transformer 层的激活离群值。
- MoE 不同专家之间的数值分布。
- Attention 中 Softmax 的数值敏感性。
- Diffusion 不同去噪时间步的激活变化。
- 多模态模型中视觉、文本、音频特征的分布差异。

有了这些内容，后面引出 FP8、Block Scaling、混合精度才有充分的动机。

### 问题四：缺少低精度推动芯片架构演进的解释

第五章已经进入硬件篇，必须体现硬件视角。

例如，从 FP16 降低到 FP8，究竟改变了什么？

- 乘法器与加法器的复杂度。
- 同面积下能够部署的计算单元数量。
- Tensor Core 的矩阵计算吞吐。
- Register File 与 SRAM 容量需求。
- HBM 数据传输量。
- 数据打包与解包方式。
- Scale 的存储、读取以及计算路径。
- 芯片能效与面积效率。

这一部分是 LLMSys 与普通模型量化教程拉开差距的地方。

### 问题五：INT4 部分容易写成量化算法综述

你当前列出的 SmoothQuant、AWQ、GPTQ、QLoRA 都值得保留，但需要控制篇幅。

| 技术 | 本节重点 | 建议深度 |
|---|---|---|
| SmoothQuant | 激活离群值与尺度迁移 | 重点展开 |
| AWQ | 不同权重通道的敏感性 | 原理与案例 |
| GPTQ | 量化误差补偿 | 简要介绍 |
| QLoRA | 存储精度与计算精度分离 | 工程案例 |
| NF4 | 非均匀编码与数据分布 | 格式对比 |
| SVDQuant | 高精度分支与低精度矩阵计算 | 重点案例 |

后续模型压缩、量化算法章节可以继续介绍优化目标、校准方法、PTQ 和 QAT。

### 问题六：缺少降低精度之后的定量分析

这一节至少需要建立三个层次的分析方法。

1. 数值层面，降低精度引入多少误差。
2. 模型层面，误差是否影响训练收敛和生成质量。
3. 系统层面，降低精度最终带来多少性能与容量收益。

三者需要通过同一组案例串起来。

---

# 二、建议调整后的完整章节目录

建议维持六个主体小节，最后增加总结与思考。

# 5.2 计算精度与数据格式

## 5.2.1 数值表示与计算误差

- 浮点数与定点数表示
- 动态范围与有效精度
- 舍入、溢出与误差累积

## 5.2.2 大模型的数值分布与混合精度计算

- 权重、激活与梯度的数值分布
- FP32、TF32、FP16 与 BF16
- 混合精度训练与高精度累加

## 5.2.3 FP8 与低精度浮点计算

- E4M3 与 E5M2
- 张量缩放与动态范围管理
- FP8 训练与推理计算路径

## 5.2.4 微缩浮点与块缩放计算

- Microscaling 与共享尺度
- MXFP8、MXFP6、MXFP4 与 NVFP4
- Block Scaling 的硬件实现

## 5.2.5 整数量化与低比特推理

- INT8、INT4 与非均匀量化
- 权重量化与激活量化
- 低精度计算与模型结构变化

## 5.2.6 大模型精度选择与系统效率

- 训练与推理的精度配置
- 多模态与生成模型的精度需求
- 计算吞吐、存储容量与通信开销

## 5.2.7 总结与思考

---

建议正文篇幅控制在 14,000～18,000 中文字，重点放在 5.2.2、5.2.4 和 5.2.6。

| 小节 | 建议篇幅 | 核心任务 |
|---|---:|---|
| 5.2.1 | 13% | 建立数学基础 |
| 5.2.2 | 19% | 理解模型精度需求 |
| 5.2.3 | 15% | 理解 FP8 |
| 5.2.4 | 21% | 理解新型格式与硬件 |
| 5.2.5 | 14% | 理解整数计算与低比特推理 |
| 5.2.6 | 16% | 建立系统分析能力 |
| 5.2.7 | 2% | 总结核心认知 |

---

# 三、端到端章节规划与写作建议

# 5.2 计算精度与数据格式

## 开篇：一次矩阵乘法需要多少比特？

建议承接 5.1 大模型计算负载，继续使用 LLMSys-50B 和 LLMSys-500B-A40 作为贯穿模型。

开篇不需要先介绍 IEEE 754 标准，可以直接从一个工程问题切入。

例如：

> 在上一节中，我们将大模型的计算负载分解为矩阵乘法、向量运算、归约以及数据搬运。对于一个具有 5000 亿参数的模型，仅使用 FP32 存储模型权重就需要约 2 TB 的存储空间。将权重表示为 BF16，可以将这一需求降低至 1 TB。进一步采用 FP8 和 FP4，理论存储需求还能继续下降。
>
> 然而，模型训练涉及大量连续的乘法与累加运算。即使单次运算只产生很小的数值误差，也可能在数千次累加、数十层网络以及数百万次参数更新之后影响模型的收敛。计算精度的选择由此成为连接模型算法与芯片架构的重要问题。

随后直接给出第一个贯穿模型案例。

| 权重格式 | LLMSys-50B | LLMSys-500B-A40 | 相对 FP32 |
|---|---:|---:|---:|
| FP32 | 200 GB | 2,000 GB | 100% |
| BF16/FP16 | 100 GB | 1,000 GB | 50% |
| FP8 | 50 GB | 500 GB | 25% |
| MXFP8 | 51.56 GB | 515.63 GB | 25.78% |
| MXFP6 | 39.06 GB | 390.63 GB | 19.53% |
| MXFP4 | 26.56 GB | 265.63 GB | 13.28% |
| NVFP4 | 28.13 GB | 281.25 GB | 14.06% |
| INT4 裸数据 | 25 GB | 250 GB | 12.5% |

说明采用十进制 GB，MX 格式计入每 32 个元素的 8 bit Scale，NVFP4 计入每 16 个元素的 8 bit Scale，忽略张量级 Scale、对齐、额外副本以及未量化层。FP8 和 INT4 裸数据未计入额外量化元数据。

这里提前埋下两个问题。

- 为什么 NVFP4 存储一个参数实际上需要约 4.5 bit？
- 为什么模型从 BF16 降到 FP4，实际推理速度很难直接提升四倍？

在后文逐步解答。

### 建议配图：低精度推动计算架构演进

优先使用 NVIDIA 的原始技术文章。

[Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

- Figure 1：不同代 GPU 支持的最低浮点精度以及理论计算性能。
- Figure 2：NVFP4 数据格式结构。
- Figure 3、4：共享尺度与数值表示误差。
- Figure 5：Micro-block Scaling。

其中 Figure 1 放在开篇，其余图片留到 5.2.4。该文章提供的数据格式演进、数轴动画和微块结构图非常适合电子书。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/?utm_source=chatgpt.com)

注意区分 Dense 与 Sparse 算力，避免直接通过不同代芯片的峰值算力推导数据格式本身的加速比。

---

# 5.2.1 数值表示与计算误差

**本节目标是让读者建立数据格式的数学直觉，理解有限比特数带来的计算限制。**

## 1. 浮点数与定点数表示

首先用一个具体数字，例如 \(13.625\)，介绍二进制表示。

\[
13.625_{10}=1101.101_2
\]

将其规范化。

\[
1101.101_2=1.101101_2\times 2^3
\]

随后引出一般浮点数表示。

\[
x=(-1)^s\times(1.f)_2\times2^{E-\mathrm{bias}}
\]

分别解释：

- Sign 决定正负。
- Exponent 决定数值范围。
- Fraction 决定同一数量级内的表示间隔。
- Bias 用于编码正负指数。

公式针对正规数，随后简单补充零、非正规数、Inf 和 NaN。

不建议在这里花费大量篇幅介绍 IEEE 754 的历史及所有特殊编码。

### 配图 5.2-1：不同浮点数的位域结构

建议使用统一比例的彩色位图。

| 数据格式 | Sign | Exponent | Fraction | 总位宽 |
|---|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | 32 |
| TF32 有效输入位域 | 1 | 8 | 10 | 19 |
| FP16 | 1 | 5 | 10 | 16 |
| BF16 | 1 | 8 | 7 | 16 |
| FP8 E4M3 | 1 | 4 | 3 | 8 |
| FP8 E5M2 | 1 | 5 | 2 | 8 |
| FP6 E3M2 | 1 | 3 | 2 | 6 |
| FP6 E2M3 | 1 | 2 | 3 | 6 |
| FP4 E2M1 | 1 | 2 | 1 | 4 |

这张图适合自主绘制，用不同颜色标记符号位、指数位、尾数位，各格式水平对齐。

TF32 使用虚线外框，并标记 FP32 Storage，防止读者将其理解为常规 19 bit 存储格式。

## 2. 动态范围与有效精度

这是基础部分最重要的内容。

引入浮点数的两个基本能力。

对于拥有 \(m\) 位 Fraction 的二进制浮点数，在 \(1\) 附近，相邻正规数的间隔为：

\[
\epsilon=2^{-m}
\]

在区间 \([2^e,2^{e+1})\) 内：

\[
\operatorname{ULP}(x)=2^{e-m}
\]

利用这个公式说明浮点数的分布为什么不均匀。

| 数据格式 | 最大有限值 | 最小正正规数 | 1 附近的间隔 |
|---|---:|---:|---:|
| FP32 | \(3.40\times10^{38}\) | \(1.18\times10^{-38}\) | \(1.19\times10^{-7}\) |
| FP16 | 65,504 | \(6.10\times10^{-5}\) | \(9.77\times10^{-4}\) |
| BF16 | \(3.39\times10^{38}\) | \(1.18\times10^{-38}\) | \(7.81\times10^{-3}\) |
| FP8 E4M3FN | 448 | \(1.56\times10^{-2}\) | 0.125 |
| FP8 E5M2 | 57,344 | \(6.10\times10^{-5}\) | 0.25 |
| FP4 E2M1 | 6 | 1 | 0.5 |

FP8 编码应明确采用具体格式约定，例如 E4M3FN，避免将不同厂商和不同标准变体混为一谈。FP8 论文与 OCP MX 规范可以作为编码依据。[arxiv.org](https://arxiv.org/pdf/2209.05433?utm_source=chatgpt.com)

### 仿真实验一：浮点数到底能够表示哪些数？

这个实验应该直接融入动态范围介绍。

**实验图 A：浮点数表示范围**

- 横轴采用对数坐标，从 \(10^{-45}\) 到 \(10^{40}\)。
- 纵轴为 FP32、BF16、FP16、FP8、FP4。
- 深色区域表示正规数。
- 浅色区域表示非正规数。

**实验图 B：局部数轴放大**

选择 \([0,2]\)、\([1,1.1]\)、\([16,32]\) 三个区间，显示可表示数值的位置。

读者可以直观看到 BF16 与 FP16 在不同区间的表示密度。

**实验图 C：浮点数的量化阶梯**

横轴为原始数值，纵轴为转换后的数值。

\[
\hat{x}=Q_{\mathrm{format}}(x)
\]

将 FP16、BF16、FP8、FP4 与理想直线 \(y=x\) 放在同一张图中。

电子书建议支持切换格式、放大数轴、查看原始编码。

## 3. 舍入、溢出与误差累积

介绍四种主要误差来源。

- Rounding Error，舍入误差。
- Overflow，上溢。
- Underflow，下溢。
- Cancellation，相消误差。

给出一个非常直观的梯度更新例子。

\[
w_{t+1}=w_t-\eta g_t
\]

假设：

\[
w_t=1,\qquad \eta g_t=10^{-4}
\]

在 BF16 中，直接将更新后的结果舍入到 BF16，可能仍然得到 1。

这就解释了为什么部分训练方案需要保留高精度参数副本。

随后引入最近舍入、截断与随机舍入（Stochastic Rounding），为 FP4 训练做铺垫。

### 仿真实验二：小梯度为什么消失？

对同一个参数连续执行 10,000 次更新。

\[
w_{t+1}=w_t-10^{-5}
\]

比较以下方案。

- FP64 参考结果。
- FP32 更新。
- FP16 更新。
- BF16 更新。
- BF16 存储配合 FP32 Master Weight。
- 低精度随机舍入。

输出三张曲线。

1. 参数值随更新次数的变化。
2. 累计绝对误差。
3. 不同更新幅度下的有效更新比例。

随机舍入方案增加多随机种子的均值和置信区间。

**这一实验比单纯解释 BF16 尾数位不足更有教学价值。**

---

# 5.2.2 大模型的数值分布与混合精度计算

这一节从数值表示正式进入大模型计算。

## 1. 权重、激活与梯度的数值分布

建议重新使用 5.1 中 Transformer Block 的结构图，在图上标记实际参与计算的不同张量。

以线性层为例。

\[
Y=XW
\]

反向传播为：

\[
dX=dYW^\top
\]

\[
dW=X^\top dY
\]

这三个矩阵乘法具有不同的输入张量和归约维度，也可能具有不同的数值范围。

### 配图 5.2-2：Transformer 前向与反向数值分布

建议绘制一张组合图。

左侧放置 Transformer Block，右侧对应位置放置真实张量的直方图。

| 模型位置 | 可视化内容 |
|---|---|
| Embedding | 输入特征分布 |
| Q/K/V Projection | 权重与激活分布 |
| Attention Score | Softmax 前后的变化 |
| FFN Up Projection | 激活离群值 |
| FFN Down Projection | 通道幅度差异 |
| Backward | 激活梯度与权重梯度 |
| Optimizer | 参数更新量分布 |

这张图贯穿本节，也可以在后续 FP8、INT8 中重复使用同一组数据，以不同颜色显示量化后的结果。

### 强烈推荐第三方原图

[SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/pdf/2211.10438)

重点使用：

- **Figure 3**：不同量化粒度。
- **Figure 4**：OPT-13B 激活与权重的真实三维分布。
- **Figure 6**：Transformer Block 的混合精度映射。

其中 Figure 4 建议提前放在这里，用于解释 Activation Outlier；Figure 6 放在 5.2.5。[arxiv.org](https://arxiv.org/pdf/2211.10438?utm_source=chatgpt.com)

### 仿真实验三：不同网络层的数值范围

建议选择一个能够实际运行的小型公开模型，采集各层数据。

输出：

- Layer × Channel 激活绝对值热力图。
- 各层 P50、P99、P99.9、Max 曲线。
- 权重与激活的对数直方图。
- 不同层量化后的相对误差热力图。

重点分析：

\[
R_{\mathrm{outlier}}=
\frac{\max |X|}
{\operatorname{P99}(|X|)}
\]

当少量离群值显著扩大张量范围时，统一 Scale 会让大量普通数值失去有效精度。

这部分必须使用真实张量或明确标识的合成分布，不能将假想的 LLMSys-500B-A40 数据描述为实测结果。

## 2. FP32、TF32、FP16 与 BF16

建议采用历史演进和数值需求结合的方式。

| 格式 | 设计动机 | 主要限制 |
|---|---|---|
| FP32 | 通用高精度计算 | 存储与计算开销 |
| FP16 | 提高吞吐、降低带宽需求 | 动态范围有限 |
| BF16 | 保留接近 FP32 的指数范围 | 尾数精度下降 |
| TF32 | 兼容 FP32 张量并提高矩阵计算吞吐 | 输入有效精度下降 |

重点解释 FP16 与 BF16 的差异。

例如，同一个值：

\[
x=10^5
\]

FP16 无法将其表示为有限值，BF16 可以表示其附近的数值。

但对于：

\[
x=1.001
\]

FP16 通常具有更细的表示间隔。

由此引出动态范围和局部精度的取舍。

建议参考：

[PyTorch Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)

重点阅读 TF32、Reduced Precision Reduction、FP16 GEMM 与 BF16 GEMM 的数值行为。

## 3. 混合精度训练与高精度累加

这是本节的核心技术内容。

对矩阵乘法：

\[
C_{ij}=\sum_{k=1}^{K}A_{ik}B_{kj}
\]

分别定义输入精度、累加精度和输出精度。

\[
C=
Q_{\mathrm{out}}
\left(
\operatorname{Acc}_{p}
\left[
Q_A(A)Q_B(B)
\right]
\right)
\]

通过同一个矩阵乘法，展示以下配置。

| 输入 | 累加目标精度 | 输出 |
|---|---|---|
| FP32 × FP32 | FP32 | FP32 |
| TF32 × TF32 | FP32 | FP32 |
| FP16 × FP16 | FP32 | FP16 |
| BF16 × BF16 | FP32 | BF16 |
| FP8 × FP8 | FP32 | BF16 |
| INT8 × INT8 | INT32 | INT8/BF16 |

注明实际硬件内部可能采用分段累加、部分和截断等策略，API 中指定的累加类型并不能完全描述芯片内部所有计算细节。

### 配图 5.2-3：混合精度训练计算图

建议对照绘制三个版本。

- FP32 全精度训练。
- FP16/BF16 混合精度训练。
- FP8 混合精度训练。

三个版本保持网络拓扑、图形位置和张量形状一致，只改变数据类型、转换节点与参数副本。

重点显示：

- Cast。
- Master Weight。
- Loss Scaling。
- Forward。
- Backward。
- Gradient Reduction。
- Optimizer Update。

推荐引用经典论文：

[Mixed Precision Training](https://arxiv.org/abs/1710.03740)

将 FP16 Loss Scaling 与 FP8 Tensor Scaling 区分开，前者主要处理梯度动态范围，后者针对张量编码范围。

### 仿真实验四：矩阵乘法的累加误差

固定：

\[
M=N=256
\]

扫描：

\[
K=16,32,\ldots,16384
\]

比较不同输入与累加精度。

\[
E_{\mathrm{rel}}=
\frac{\|\hat C-C_{\mathrm{ref}}\|_F}
{\|C_{\mathrm{ref}}\|_F}
\]

**需要输出四类图形。**

| 图形 | 横轴 | 纵轴 |
|---|---|---|
| 累加误差曲线 | K | 相对误差 |
| 累加轨迹 | 累加次数 | 部分和 |
| 误差热力图 | 矩阵列索引 | 矩阵行索引 |
| 分段累加曲线 | 高精度累加间隔 | 相对误差 |

增加正负随机数、同号数据、强相消数据三种输入分布。

这一实验可以帮助读者理解，为什么支持 FP8 乘法的芯片仍需要高精度累加资源。

---

# 5.2.3 FP8 与低精度浮点计算

## 1. E4M3 与 E5M2

从 FP16 和 BF16 的区别自然过渡到 FP8。

| 格式 | E4M3 | E5M2 |
|---|---:|---:|
| 指数位 | 4 | 5 |
| 尾数位 | 3 | 2 |
| 最大有限值 | 448 | 57,344 |
| 动态范围 | 较小 | 较大 |
| 局部表示精度 | 较高 | 较低 |
| 经典训练配置 | 权重、前向激活 | 反向梯度 |

需要注意，E4M3 用于前向、E5M2 用于反向是经典 Hybrid FP8 配置，实际训练框架还可能通过细粒度缩放让更多张量采用 E4M3。

### 推荐论文原图

[FP8 Formats for Deep Learning](https://arxiv.org/pdf/2209.05433)

重点引用：

- 浮点编码与范围对比表。
- Figure 1 的不同规模模型训练损失曲线。

将论文中的收敛曲线紧接在格式介绍之后，让读者看到低精度训练在真实模型上的实验依据。[arxiv.org](https://arxiv.org/pdf/2209.05433?utm_source=chatgpt.com)

## 2. 张量缩放与动态范围管理

首先展示一个不进行缩放的 FP8 转换案例。

假设一个张量包含：

\[
X=[0.001,0.02,0.5,1.2,10,1000]
\]

直接转换为 E4M3 时，最大值超出有限表示范围。

引入 Scale。

统一采用反量化尺度定义：

\[
s=\frac{\max|X|}{q_{\max}}
\]

\[
X_q=Q\left(\frac{X}{s}\right)
\]

\[
\hat X=sX_q
\]

后文所有格式保持相同的 Scale 定义，避免不同资料中乘法尺度与反量化尺度互为倒数造成混淆。

随后介绍缩放策略。

| 缩放方式 | 原理 | 系统代价 |
|---|---|---|
| Static Scaling | 提前校准确定 Scale | 分布变化可能造成失配 |
| Current Scaling | 当前张量计算 amax | 额外归约与数据访问 |
| Delayed Scaling | 使用历史 amax | 历史状态管理 |
| Per-Channel | 每个通道独立 Scale | 更多尺度数据 |
| Per-Token | 每个 Token 独立 Scale | 动态归约 |
| Block Scaling | 每个数据块独立 Scale | 布局与硬件支持 |

### 仿真实验五：动态缩放能否跟上张量变化？

构造一个随时间变化的张量分布，中间加入突发离群值。

输出四张上下对齐的时序曲线。

1. 原始张量的 amax。
2. 各种策略得到的 Scale。
3. 饱和比例与非零值归零比例。
4. 重建误差 NMSE。

\[
\operatorname{NMSE}
=
\frac{\|X-\hat X\|_F^2}
{\|X\|_F^2}
\]

让读者看到 Delayed Scaling 在分布突变时可能出现的滞后，以及过大的 Scale 对小数值的影响。

## 3. FP8 训练与推理计算路径

这里应该重新出现 5.1 的 Transformer 计算图。

以一个 Linear Layer 为例，分别绘制：

- BF16 GEMM。
- FP8 GEMM。
- FP8 GEMM 与融合量化。
- FP8 Forward 和 Backward。

重点显示中间新增的算子。

- Amax Reduction。
- Scale Generation。
- Quantize。
- Cast/Transpose。
- FP8 MMA。
- Accumulation。
- Dequantize。

进一步解释为什么实际框架需要 Kernel Fusion。

### 推荐业界技术文章

**NVIDIA Transformer Engine**

[Low Precision Training](https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html)

适合用于 FP8 数据转换、延迟缩放、混合精度训练实现。

**PyTorch Low Precision Flash Attention 4**

[Low Precision Flash Attention 4: End-to-End Block-Scaled Attention for Blackwell](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/)

这篇文章建议重点保留，尤其是：

- Attention Forward。
- Attention Backward。
- Online MXFP8 转换。
- RMSNorm + Quantize。
- GEMM + Quantize。
- End-to-End Module。

文章包含真实计算模块、同步机制及 Kernel 性能分析。需要注明其端到端案例来自推荐系统中的 Cross-Attention，相关性能数据不能直接套用到所有 LLM。[PyTorch](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/?utm_source=chatgpt.com)

---

# 5.2.4 微缩浮点与块缩放计算

**建议将这一节作为全文的技术重点。**

FP8 向 FP4 演进之后，单个元素已经很难独立覆盖大模型张量所需要的数值范围。越来越多的格式开始依赖共享尺度。

芯片设计也需要针对这种表示方式增加新的数据通路。

## 1. Microscaling 与共享尺度

先给出一个简单的矩阵。

\[
X=
\begin{bmatrix}
0.1&0.2&0.3&0.4\\
1&2&3&4\\
10&20&30&40\\
100&200&300&400
\end{bmatrix}
\]

分别采用：

- 整个矩阵共享一个 Scale。
- 每行共享一个 Scale。
- 每列共享一个 Scale。
- 每个小块共享一个 Scale。

将原始矩阵、重建矩阵和误差矩阵并排展示。

读者可以直观看到，当不同区域的数据幅度相差很大时，小块独立缩放能够改善局部表示能力。

对于第 \(b\) 个数据块：

\[
\hat x_i=s_bq_i,\qquad i\in b
\]

如果 Scale 使用指数编码：

\[
s_b=2^{e_b}
\]

则数值缩放能够通过指数调整实现，具体硬件代价取决于计算路径。

### 仿真实验六：Block Size 与量化误差

固定一个具有真实离群值的矩阵，扫描：

\[
B\in\{8,16,32,64,128,256,512,1024\}
\]

输出：

- Block Size 与 NMSE 曲线。
- Block Size 与 Scale 存储开销曲线。
- Block Size 与归零比例曲线。
- Block Size 与矩阵计算输出误差曲线。
- 不同 Block Size 的空间误差热力图。

进一步绘制 Pareto 曲线。

横轴为有效存储位宽，纵轴为重建误差。

\[
b_{\mathrm{effective}}
=
b_{\mathrm{element}}+
\frac{b_{\mathrm{scale}}}{B}
\]

这一公式应当成为本节最重要的系统分析公式之一。

对于非标准块大小，明确标记为参数扫描实验，避免将其描述为标准 MX 格式。

## 2. MXFP8、MXFP6、MXFP4 与 NVFP4

这里需要明确区分元素格式与完整的块编码格式。

### 格式统一对照表

| 数据格式 | 元素编码 | 块大小 | 块尺度 | 平均位宽 |
|---|---|---:|---|---:|
| FP8 | E4M3/E5M2 | 取决于方案 | 取决于方案 | 8+ |
| MXFP8 | E4M3/E5M2 | 32 | E8M0 | 8.25 |
| MXFP6 | E2M3/E3M2 | 32 | E8M0 | 6.25 |
| MXFP4 | E2M1 | 32 | E8M0 | 4.25 |
| NVFP4 | E2M1 | 16 | E4M3 | 4.5+ |
| MXINT8 | INT8 | 32 | E8M0 | 8.25 |

NVFP4 还包含张量级 FP32 Scale。表中平均位宽忽略对齐和张量级固定开销。OCP MX 的块规格以正式规范为准。[opencompute.org](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/?utm_source=chatgpt.com)

这里建议重点解释三个问题。

**为什么 MXFP4 使用 E8M0？**

E8M0 用完整的 8 位表示共享指数，Scale 为二的整数次幂，设计相对简单。

**为什么 NVFP4 使用 E4M3 Scale？**

它能够表示更细粒度的缩放值，相同数据块可以获得更多尺度选择，但尺度表示与计算更加复杂。

**为什么 NVFP4 还需要全局 Scale？**

因为局部 E4M3 Scale 自身的动态范围有限，需要通过额外尺度扩展整体张量的数值覆盖范围。

### 必须引用的第三方资料

#### OCP Microscaling Formats Specification

[OCP MX Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

用于核对：

- 数据块的定义。
- FP4、FP6、FP8 编码。
- E8M0 编码方式。
- 共享尺度的数据组织。

#### NVIDIA NVFP4 技术文章

[Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

建议优先使用其中的 Figure 2、3、4、5。

尤其是原文中的动态数轴与矩阵转换示例，建议电子书保留动态展示能力。

### 仿真实验七：MXFP4 与 NVFP4 的差异

采用同一组数据，分别控制以下变量：

1. Block Size 从 32 改为 16。
2. Scale 从 E8M0 改为 E4M3。
3. 增加张量级 Scale。
4. 保持其余计算条件不变。

这样能够分离不同机制的贡献。

输出：

- 数轴离散点与原始数值对照。
- 量化前后概率密度分布。
- 矩阵重建误差热力图。
- 动态范围与量化误差曲线。
- 不同离群值强度下的误差曲线。

避免一开始就比较两种完整格式，然后简单得出某个格式更好，读者需要理解差异来自哪里。

## 3. Block Scaling 的硬件实现

这一部分必须从数据编码深入到矩阵计算。

原始 GEMM：

\[
C=AB
\]

经过 Block Scaling 后，按照归约维度划分数据块：

\[
C_{ij}
=
\sum_b
s^A_{i,b}s^B_{b,j}
\left(
\sum_{k\in b}
A^q_{ik}B^q_{kj}
\right)
\]

这一个公式能够直接连接前面介绍的数值表示和后面的硬件实现。

需要解释：

- 为什么每个矩阵除数据之外还存在尺度矩阵。
- 为什么两个输入矩阵都需要 Scale。
- 为什么不能始终等整个矩阵乘法结束之后再统一缩放。
- 为什么矩阵转置可能需要重新分块与重新量化。
- 为什么 Scale 的物理布局会影响计算效率。

### 强烈推荐的硬件架构图

[Colfax — Hardware-Supported Block Scaling with NVIDIA Blackwell GPUs](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/)

这篇建议作为本节核心硬件参考。

| 原文图片 | 建议使用位置 | 主要解释内容 |
|---|---|---|
| Figure 1 | 块缩放矩阵乘法公式之后 | Block-scaled GEMM |
| Figure 2 | 低比特数据布局 | 4 bit 数据打包 |
| Figure 3 | MXFP8 | Scale Factor Layout |
| Figure 4 | MXFP4 | Block32 的 Scale 布局 |
| Figure 5 | NVFP4 | Block16 的 Scale 布局 |
| Figure 6、7 | 工程实现 | 全局存储中的尺度矩阵布局 |

这些图能够把 Block Scaling 从数学公式落实到 Tensor Memory、Shared Memory 与矩阵乘法指令。[Colfax Research](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/?utm_source=chatgpt.com)

正文建议重点保留 Figure 1、2、5，其他布局细节可以放在可展开的工程阅读区域。

### 自绘补充图：传统 Tensor Core 与块缩放 Tensor Core

采用左右对照的芯片微架构示意图。

左侧包含：

- A/B Operand。
- Multiplier Array。
- Accumulator。
- Result。

右侧额外包含：

- Scale Factor A/B。
- Scale Buffer。
- Scale Application。
- Partial Sum。
- Accumulator。

这张图应该是计算单元结构图，展示低精度数据和尺度数据分别从哪里进入计算单元。

避免画成普通的横向流程图，也不要将概念架构图标注为厂商真实电路实现。

---

# 5.2.5 整数量化与低比特推理

## 1. INT8、INT4 与非均匀量化

从定点计算出发，介绍对称和非对称量化。

\[
q=
\operatorname{clip}
\left(
\operatorname{round}\left(\frac{x}{s}\right)+z,
q_{\min},q_{\max}
\right)
\]

\[
\hat x=s(q-z)
\]

重点解释 Scale 与 Zero Point。

然后推导整数矩阵乘法：

\[
Y\approx
s_Xs_W
\sum_k
(q_{X,k}-z_X)(q_{W,k}-z_W)
\]

说明非零 Zero Point 会引入额外的修正项，进而影响计算实现。

### 配图：INT4、FP4 与 NF4 数轴对比

同样采用 4 bit 编码，比较：

- INT4 的均匀间隔。
- FP4 E2M1 的非均匀间隔。
- NF4 的码本分布。

在同一张图中加入正态分布的概率密度背景。

解释为什么数据分布不同，合适的编码方式也会发生变化。

NF4 需要明确介绍其码本属性，避免读者误认为它与原生 FP4 Tensor Core 格式等价。

参考：

[Hugging Face — 4-bit Quantization and QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes)

## 2. 权重量化与激活量化

以同一层 Linear 展开不同方案。

| 精度配置 | 权重 | 激活 | 典型计算路径 |
|---|---|---|---|
| W16A16 | BF16 | BF16 | BF16 GEMM |
| W8A8 | INT8 | INT8 | INT8 GEMM |
| W8A16 | INT8 | BF16 | 权重解量化后计算或专用混合内核 |
| W4A16 | INT4 | BF16 | 融合解包与低精度权重计算 |
| W4A8 | INT4 | INT8/FP8 | 混合精度内核 |
| W4A4 | INT4/FP4 | INT4/FP4 | 对应低精度矩阵计算 |

重点说明：

W4A16 权重占用下降四倍，并不意味着执行了原生 INT4 × INT4 矩阵乘法。

### 配图：同一个 Linear Layer 的四种计算结构

将下列四种模型计算图水平或纵向对齐。

- BF16 Linear。
- W8A8 Linear。
- W4A16 Linear。
- Block-scaled FP4 Linear。

每张图明确显示：

- 权重的物理存储类型。
- 输入激活格式。
- 解包和反量化位置。
- MMA 计算类型。
- 累加与输出类型。

## 3. 低精度计算与模型结构变化

这一部分建议采用三个有代表性的工程案例。

### 案例一：SmoothQuant 与激活离群值

从前面真实模型的激活分布切入。

\[
Y=XW=(XS^{-1})(SW)
\]

利用对角缩放矩阵，将部分激活的数值范围转移到权重。

推荐原图：

[SmoothQuant 原论文](https://arxiv.org/pdf/2211.10438)

- Figure 4：数值分布变化。
- Figure 5：尺度迁移原理。
- Figure 6：整个 Transformer 的精度映射。
- Figure 9：推理延迟与显存变化。

这一组图已经包含数值分布、算法原理、模型结构和系统性能，可以形成一个非常完整的案例。[arxiv.org](https://arxiv.org/pdf/2211.10438?utm_source=chatgpt.com)

### 案例二：AWQ 与权重量化

[AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)

重点解释：

- 为什么不同权重通道对输出质量的影响不同。
- 为什么可以通过激活统计识别敏感通道。
- 为什么权重侧的缩放可以改善低比特表示。
- 为什么 W4A16 对小 Batch Decode 有吸引力。

GPTQ 在此作为误差补偿方法进行补充，无需完整推导二阶优化过程。

### 案例三：SVDQuant 与 Diffusion 模型结构变化

**强烈建议增加这个案例，这是你当前大纲中比较欠缺的一部分。**

[SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models](https://arxiv.org/html/2411.05007v1)

推荐图片：

- Figure 1：低精度生成效果与性能。
- Figure 2：LLM 与 Diffusion 的计算和参数差异。
- Figure 3：量化前后模型计算结构变化。
- Figure 4：PixArt 模型的输入与权重分布。
- Figure 5：奇异值分布变化。

原论文提供了适合电子书的结构图、真实张量分布以及实验结果。[arxiv.org](https://arxiv.org/html/2411.05007v1?utm_source=chatgpt.com)

介绍低秩分解：

\[
W\approx W_q+UV^\top
\]

因此：

\[
Y\approx XW_q+(XU)V^\top
\]

一条路径负责低比特主矩阵计算，另一条路径使用更高精度处理低秩分量。

这里能够解释一个非常重要的系统现象。

**降低计算精度可能改变模型的执行结构，增加新的计算分支、访存操作与融合需求。**

### 仿真实验八：低秩补偿与精度恢复

扫描低秩分支的 Rank。

\[
r\in\{0,4,8,16,32,64,128\}
\]

绘制：

- 奇异值衰减曲线。
- Rank 与输出误差曲线。
- Rank 与额外 FLOPs 曲线。
- Rank 与总存储容量曲线。
- 原始矩阵、低比特矩阵、残差矩阵的热力图。

在电子书中通过滑块调整 Rank，同时更新高精度分支宽度和误差曲线。

该实验应标记为低秩残差补偿原理仿真。若没有完整复现论文的离群值处理与算子融合，不应将结果称为 SVDQuant 性能复现。

---

# 5.2.6 大模型精度选择与系统效率

这一部分负责将前面的所有数据格式重新带回 LLMSys 的系统主线。

## 1. 训练与推理的精度配置

### 训练场景

沿用全书 FP8 训练基线，给出一个可分析的参考配置。

| 计算对象 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---|---|
| 高精度主权重 | FP32 | FP32 |
| 模型工作权重 | BF16 | BF16 |
| GEMM 输入 | FP8 | FP8/MXFP8 |
| 前向激活 | BF16/FP8 | BF16/FP8 |
| 反向 GEMM 梯度输入 | FP8 | FP8/MXFP8 |
| GEMM 累加 | FP32 目标 | FP32 目标 |
| 梯度累积 | FP32 | FP32 |
| Optimizer State | FP32 | FP32 |
| Softmax/Norm 关键归约 | FP32 | FP32 |
| Router 关键计算 | — | FP32 |
| 通信 | BF16 基线 | BF16 基线，另评估 FP8 |

注明这是全书建议的实验配置，具体实现可能按训练框架调整。

### 重点解释：FP8 训练为什么没有让训练显存减半？

假设采用以下未分片的 Adam 训练配置。

- BF16 工作权重，2 Byte。
- FP32 Master Weight，4 Byte。
- FP32 梯度，4 Byte。
- FP32 一阶、二阶矩，8 Byte。

则：

\[
M_{\mathrm{state}}=18P
\]

| 模型 | 模型状态容量 |
|---|---:|
| LLMSys-50B | 900 GB |
| LLMSys-500B-A40 | 9 TB |

以上还没有计入 Activation、临时工作空间和 FP8 缓存。

即使部分 GEMM 使用 FP8，优化器状态和主参数仍可能维持原精度。

建议使用堆叠柱状图，将工作权重、主权重、梯度、优化器和额外副本分别显示。

### 推理场景

| 计算对象 | 云端高吞吐 | 云端低延迟 | 边缘推理 |
|---|---|---|---|
| 权重 | FP8/MXFP8 | FP8/FP4 | INT4/FP4 |
| Activation | FP8/BF16 | FP8/BF16 | INT8/BF16 |
| KV Cache | FP8/BF16 | FP8 | INT8/INT4 候选 |
| GEMM 累加 | FP32 目标 | FP32 目标 | INT32/FP32 等 |
| 敏感层 | BF16/FP32 | BF16/FP32 | FP16/FP32 |

作为候选配置进行分析，最终选择需要结合芯片支持、精度验证、上下文长度和服务目标。

对于 MoE 模型，特别强调两个不同的概念。

- 500B 总参数决定完整模型权重的存储需求。
- A40 激活参数影响每 Token 的理想计算量与部分权重访问需求。

多个请求共同激活的专家集合会随 Batch 改变，实际读取量还受到路由分布和权重复用影响。

## 2. 多模态与生成模型的精度需求

建议直接增加一个跨模型对比矩阵。

| 模型类型 | 重点计算 | 精度敏感位置 | 建议验证指标 |
|---|---|---|---|
| Dense LLM | GEMM、Attention | 激活离群值、Softmax | PPL、任务准确率 |
| MoE | Grouped GEMM、Routing | Router、专家梯度 | 路由一致率、负载分布 |
| VLM | ViT、Projector、LLM | 跨模态投影 | MMMU、图文任务准确率 |
| Diffusion/DiT | 多步去噪 | 时间步、残差分支 | FID、生成质量 |
| 视频生成 | 时空 Attention | 长时序误差 | VBench、时序一致性 |
| 语音生成 | 声学特征、Codec | 频谱与波形重建 | WER、感知质量 |
| 世界模型 | 状态预测、Rollout | 多步预测误差 | 状态误差、任务成功率 |

这一部分建议重点展开下面三个案例，不需要将所有模型均匀分配篇幅。

### 案例一：MoE 路由精度

设：

\[
p=\operatorname{Softmax}(XW_r)
\]

\[
\mathcal E=\operatorname{TopK}(p)
\]

如果两个候选专家的分数非常接近，较小的数值误差可能改变最终选择的专家。

定义 Top-K 边界间隔：

\[
\Delta=p_{(k)}-p_{(k+1)}
\]

当数值扰动与边界间隔相近时，路由发生改变的风险提高。

**仿真实验九：精度与专家选择**

绘制：

- 不同精度下的专家路由热力图。
- Router Margin 与专家切换率曲线。
- 各专家接收 Token 数量的柱状图。
- 路由变化与负载不均衡程度的关系。

这部分能够将 5.2 与后续 MoE 通信、All-to-All 以及负载均衡章节连接起来。

### 案例二：Diffusion 时间步的精度变化

扩散模型存在多次连续去噪计算。

\[
x_{t-1}=f_\theta(x_t,t)
\]

低精度计算产生的扰动可能继续进入下一次迭代。

推荐资料：

[Q-Diffusion: Quantizing Diffusion Models](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Q-Diffusion_Quantizing_Diffusion_Models_ICCV_2023_paper.pdf)

论文讨论了扩散模型不同时间步的激活分布及相应量化问题。[openaccess.thecvf.com](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Q-Diffusion_Quantizing_Diffusion_Models_ICCV_2023_paper.pdf?utm_source=chatgpt.com#page=1)

**仿真实验十：去噪过程中的误差演进**

使用相同 Prompt、随机种子、初始噪声和采样器，对照：

- BF16。
- FP8。
- FP4。
- FP4 主计算配合高精度敏感层。

输出：

1. 去噪时间步与 Activation amax 曲线。
2. 不同时间步的量化误差曲线。
3. 中间 Latent 的相对误差曲线。
4. 同一生成过程的多阶段图像对照。
5. 最终图像及局部差异放大图。

尤其建议保留第 4、5 项。读者能够直接看到数值误差对图像纹理、边缘和细节产生的影响。

### 案例三：世界模型与连续预测

假设模型状态为：

\[
z_{t+1}=f_\theta(z_t,a_t)
\]

低精度计算引入扰动：

\[
\hat z_{t+1}
=f_\theta(\hat z_t,a_t)+\delta_t
\]

如果局部满足 Lipschitz 条件，可以得到误差上界：

\[
\|e_{t+1}\|
\leq L\|e_t\|+\|\delta_t\|
\]

由此说明：

- 一次推理具有较低的数值误差，未必保证长时间 Rollout 仍然准确。
- 不同动力学特性会放大或衰减扰动。
- 多步预测需要单独验证精度。

建议使用二维运动轨迹、预测帧序列以及 Rollout Horizon 与误差曲线展示。

语音模型可以通过频谱图、原始波形和音频试听作为扩展实验。

## 3. 计算吞吐、存储容量与通信开销

这一部分回到 5.1 介绍的 Roofline 分析体系。

\[
P_{\mathrm{attainable}}
\leq
\min(P_{\mathrm{peak}},BW\times AI)
\]

其中：

\[
AI=\frac{\mathrm{FLOPs}}{\mathrm{Bytes}}
\]

降低数据位宽会同时影响：

- 峰值矩阵计算吞吐。
- 数据搬运量。
- 算术强度。
- Scale 元数据。
- 格式转换和归约开销。

### 仿真实验十一：不同精度下的动态 Roofline

强烈建议复用 5.1 的 Roofline 仿真程序，在此增加数据精度这个维度。

固定相同的矩阵形状和芯片模型。

切换：

- BF16。
- FP8。
- MXFP8。
- MXFP4。
- NVFP4。
- W4A16。

在 Roofline 图中同时展示：

- 不同格式的理论算力上限。
- HBM 带宽斜线。
- 算术强度变化。
- GEMM 工作点迁移。
- 计入 Scale 和转换开销后的有效工作点。

### 建议增加四个联动场景

| 计算场景 | 主要观察内容 |
|---|---|
| Dense 训练 GEMM | 计算上限变化 |
| 小 Batch Decode | 权重带宽收益 |
| MoE Grouped GEMM | 小矩阵利用率与 Scale 开销 |
| Diffusion DiT | 多次执行与计算吞吐收益 |

接着引入端到端时间模型：

\[
T_{\mathrm{op}}
\approx
\max
\left(
\frac{F}{P_{\mathrm{eff}}},
\frac{D}{BW_{\mathrm{eff}}}
\right)
+
T_{\mathrm{extra}}
\]

其中 \(T_{\mathrm{extra}}\) 仅包含未被重叠或融合的额外时间，可能来自：

\[
T_{\mathrm{extra}}
=
T_{\mathrm{scale}}
+T_{\mathrm{cast}}
+T_{\mathrm{layout}}
+T_{\mathrm{launch}}
\]

避免将已经计入有效带宽的数据搬运重复计算。

最终输出三张重要曲线。

- Batch Size 与不同精度下的 Tokens/s。
- Sequence Length 与不同 KV 数据格式下的显存占用。
- 数值精度与端到端加速比。

仿真结果明确标注解析估计、软件模拟或硬件实测。未在相应芯片运行的性能数据不能标记为真实硬件结果。

---

# 5.2.7 总结与思考

建议控制为一段文字，并配一张综合对比图。

> 大模型计算精度的选择同时受到数值范围、计算误差与硬件效率的约束。FP16 和 BF16 通过不同的指数与尾数分配满足训练需求，FP8 进一步利用张量缩放提高计算密度，而 MXFP4、NVFP4 等格式通过共享尺度扩展低比特数据的表示能力。在实际系统中，权重、激活、梯度、累加器和通信数据往往采用不同的精度配置。只有结合模型的数值分布、计算负载以及芯片的数据通路，才能判断降低精度能够带来的实际收益。

建议保留三个思考题。

1. 如果一颗芯片的 FP4 峰值算力是 FP8 的两倍，哪些负载能够接近两倍加速？
2. 对 LLMSys-500B-A40 而言，降低专家权重精度与降低 Router 精度，哪一种更值得优先考虑？
3. 如果减小 Block Size 能够降低量化误差，为什么不为每一个数据元素单独设置 Scale？

---

# 四、图片与第三方资料整体规划

这一节建议采用**原始技术资料图＋自主原理图＋仿真实验曲线**三类视觉内容。

优先使用真实架构、真实模型分布和真实实验结果。

## 4.1 建议优先采用的第三方图片

| 来源 | 推荐图片或内容 | 插入位置 | 优先级 |
|---|---|---|---|
| [NVIDIA NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | Fig.1 GPU 精度演进 | 开篇 | P0 |
| [Mixed Precision Training](https://arxiv.org/pdf/1710.03740) | 混合精度训练与梯度分布 | 5.2.2 | P0 |
| [FP8 Formats](https://arxiv.org/pdf/2209.05433) | Fig.1 训练收敛曲线 | 5.2.3 | P0 |
| [Transformer Engine](https://nvidia.github.io/TransformerEngine/features/low_precision_training/introduction/introduction.html) | 缩放与低精度训练实现 | 5.2.3 | P0 |
| [PyTorch Flash Attention 4](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/) | Attention 前反向与融合结构 | 5.2.3 | P0 |
| [OCP MX Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | 数据格式与块编码规范 | 5.2.4 | P0 |
| [NVIDIA NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) | Fig.2～5 数据结构与数轴 | 5.2.4 | P0 |
| [Colfax Blackwell](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/) | Fig.1、2、5 计算与布局 | 5.2.4 | P0 |
| [SmoothQuant](https://arxiv.org/pdf/2211.10438) | Fig.4、5、6、9 | 5.2.2、5.2.5 | P0 |
| [AWQ](https://arxiv.org/abs/2306.00978) | 权重敏感性与量化结构 | 5.2.5 | P1 |
| [QLoRA](https://huggingface.co/blog/4bit-transformers-bitsandbytes) | NF4 与低比特存储 | 5.2.5 | P1 |
| [SVDQuant](https://arxiv.org/html/2411.05007v1) | Fig.2～5 结构与数值分布 | 5.2.5 | P0 |
| [Q-Diffusion](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Q-Diffusion_Quantizing_Diffusion_Models_ICCV_2023_paper.pdf) | 时间步与量化分布 | 5.2.6 | P0 |

正式出版时保留图片出处、原始图号，并核对图像许可。原图不适合直接使用时，可以根据原理重新绘制并保留来源说明。

## 4.2 建议自主绘制的结构图

| 图片 | 表现方式 |
|---|---|
| 不同浮点数的位域 | 等比例彩色 Bit Layout |
| 浮点数表示范围 | 对数范围条形图 |
| Transformer 前反向数据类型 | 网络结构图叠加精度 |
| 混合精度训练 | 三种训练计算图对照 |
| FP8 矩阵计算 | 张量与计算单元结构图 |
| Block Scaling | 矩阵分块与尺度矩阵 |
| 低精度 Tensor Core | 硬件微架构对照图 |
| W4A16/W8A8/W4A4 | 算子执行结构对照 |
| MoE 精度配置 | 专家结构与路由分布 |
| 不同格式模型状态 | 堆叠容量图 |

绘图沿用全书风格。

- 白色或透明背景。
- draw.io 线宽 1.6。
- 颜色明亮，避免深色大面积背景。
- 数据类型在全章使用固定颜色。
- 数学公式采用 LaTeX。
- 箭头仅表示真实的数据依赖。
- 相同模型不同精度的对照图保持布局一致。

---

# 五、仿真实验与可视化设计

建议规划 11 组实验，其中 6 组作为正文核心实验，其余作为可展开的进阶实验。每组实验直接嵌入对应的小节。

| 实验 | 主要可视化 | 位置 | 优先级 |
|---|---|---|---|
| 浮点数表示范围 | 数轴、阶梯曲线、动态范围 | 5.2.1 | P0 |
| 小梯度更新 | 参数轨迹、累计误差 | 5.2.1 | P1 |
| 网络层数值分布 | 三维分布、热力图、分位数曲线 | 5.2.2 | P0 |
| GEMM 累加误差 | K 扫描、部分和轨迹 | 5.2.2 | P0 |
| 动态 Scale | 时序曲线、饱和比例 | 5.2.3 | P1 |
| Block Size | 重建热力图、Pareto 曲线 | 5.2.4 | P0 |
| MXFP4 与 NVFP4 | 数轴、分布、误差曲线 | 5.2.4 | P1 |
| 低秩补偿 | 奇异值、模型分支、误差 | 5.2.5 | P1 |
| MoE Router | 路由热力图、专家变化 | 5.2.6 | P1 |
| Diffusion 去噪 | 中间生成图、误差轨迹 | 5.2.6 | P0 |
| 多精度 Roofline | 动态工作点、吞吐曲线 | 5.2.6 | P0 |

## 最值得开发的三个交互式可视化

### 交互一：浮点数表示实验室

允许读者调整：

- Exponent Bits。
- Fraction Bits。
- 输入数值。
- 舍入方式。
- Scale。

实时显示：

- 二进制编码。
- 十进制重建值。
- 可表示数轴。
- 量化阶梯。
- 绝对误差与相对误差。

这个实验适合作为电子书中的基础交互组件。

### 交互二：矩阵分块与精度变化

左侧显示原始矩阵，中间显示分块和 Scale，右侧显示重建结果与误差热力图。

读者可选：

- Per-Tensor。
- Per-Channel。
- Block16。
- Block32。
- Block64。
- E8M0/E4M3。
- FP8/FP6/FP4。

实时更新有效位宽、NMSE 和 Scale 数量。

读者能够看到数据格式改变之后的空间结构变化。

### 交互三：精度与系统性能

复用 5.1 的芯片性能模型。

允许切换：

- LLMSys-50B Dense。
- LLMSys-500B-A40 MoE。
- Diffusion Transformer。
- Training、Prefill、Decode。
- Batch Size。
- Sequence Length。
- 数据格式。

联动显示：

- 模型容量堆叠图。
- HBM 读取量。
- Scale 元数据开销。
- Roofline 工作点。
- 理论吞吐曲线。
- 带宽受限与计算受限区域。

这三个交互分别对应数值、算子和系统三个层面。

---

# 六、贯穿模型写作切入点

你原先的贯穿模型要求是给两个模型分别列出权重、Activation、梯度和累加精度，并把块尺度字节计入通信和容量。

建议扩展成下面这套完整设计。

| 写作位置 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---|---|
| 开篇 | 不同格式权重容量 | 总参数与激活参数 |
| 5.2.1 | 梯度更新精度 | 小梯度与专家更新 |
| 5.2.2 | Linear 前反向计算 | 专家矩阵与累加精度 |
| 5.2.3 | FP8 GEMM | Expert FP8 GEMM |
| 5.2.4 | 权重分块与尺度 | 专家独立 Scale 与布局 |
| 5.2.5 | W4A16 Decode | 专家权重量化 |
| 5.2.6 | 训练状态与推理性能 | Router、专家通信与容量 |

同时增加两个衍生负载。

- **多模态模型**：以 Dense/MoE 主干叠加 Vision Encoder、Projector，展示跨模态精度配置。
- **Diffusion 模型**：复用全书约定的 DiT 参考配置，展示去噪过程、低秩分支和多步误差传播。

Scale 的容量与通信统一使用以下公式。

\[
D_{\mathrm{total}}
=
\frac{Nb_{\mathrm{data}}}{8}
+
\frac{N_{\mathrm{block}}b_{\mathrm{scale}}}{8}
+
D_{\mathrm{metadata}}
+
D_{\mathrm{padding}}
\]

通信时仅计入实际跨设备传输的数据和尺度。若 Scale 在接收侧重建，或通信前已经转换为 BF16，需要按真实传输格式计算。

---

# 七、给 Codex 的最终写作要求

以下内容可以直接补充到你当前的 `reference.md` 中。

> 本节以大模型数值计算需求和 AI 芯片硬件实现为主线，从数值表示、舍入误差、模型张量分布、混合精度计算逐步引出 FP8、MXFP8、MXFP6、MXFP4、NVFP4、INT8 与 INT4。
>
> 所有数据格式需要明确回答其设计动机、数学表示、数值范围、精度损失、计算路径以及硬件代价。避免按照格式名称逐一罗列定义和产品支持情况。
>
> 必须区分存储精度、输入精度、计算精度、累加精度、输出精度、通信精度以及参数更新精度。TF32 作为计算模式单独说明。明确 FP4、INT4、NF4、MXFP4、NVFP4 之间的编码和执行差异。
>
> 训练与推理分开介绍。训练以 FP8 混合精度为参考，重点解释梯度、主权重、优化器状态、累加器及训练稳定性。推理重点解释 W8A8、W4A16、W4A4、KV Cache、Decode 带宽以及低比特计算路径。
>
> 全文贯穿 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，结合多模态、Diffusion、视频、语音及世界模型。重点展开 MoE Router 精度变化、Diffusion 多时间步量化，以及低秩高精度补偿分支。
>
> 充分引用 NVIDIA Transformer Engine、OCP MX Specification、NVIDIA NVFP4、Colfax CUTLASS、PyTorch Low Precision Flash Attention、SmoothQuant、FP8 Formats、SVDQuant 等来源中的原始架构图、模型结构图、张量分布和实验曲线。图片必须结合正文讲解，说明图中各部分的含义、变化原因及系统影响。
>
> 所有仿真实验嵌入相应原理小节。提供可复现脚本、参数配置、随机种子、参考精度和误差定义。输出数轴、分布图、热力图、模型结构对照图、误差曲线、Pareto 曲线与动态 Roofline。避免仅提供数据表格。
>
> 标注原论文实验、硬件实测、软件数值仿真和解析性能估计的区别。禁止将软件模拟数据描述为实际芯片性能，禁止将假想参考模型的数据描述为真实训练结果。
>
> 与 5.1 保持统一的计算形状、算术强度、芯片参数和性能模型。降低数据位宽时，必须计算 Scale、Zero Point、Padding、格式转换及额外存储副本的代价。
>
> 最终使读者能够独立判断一个大模型中的不同张量应该使用什么精度，降低精度会产生哪些数值误差，需要芯片提供哪些计算能力，以及这些变化能够为训练和推理带来多少系统收益。

---

**我认为这一节最值得投入篇幅的三个内容，分别是混合精度矩阵计算、Block Scaling 的硬件实现，以及降低精度后的端到端系统收益。**

尤其是 Block Scaling，建议将其提升到与 FP16、FP8 混合精度训练同等重要的位置。它能够把数据格式、张量布局、矩阵计算单元、片上存储以及芯片架构自然串联起来，也最符合《LLMSys》进入硬件篇之后的定位。