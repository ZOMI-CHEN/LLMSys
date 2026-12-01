# 12.1 预训练执行流程

用训练预算稿建立单步 FLOPs、参数和激活的量级，再沿数据喂入、前后向计算与参数更新标注资源。各类并行策略在 12.2–12.7 分别展开。

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/01AICluster/04Performance/05TrainingMemory.md)
:::

<!--Copyright © ZOMI 适用于[License](https://github.com/Infrasys-AI/AIInfra)版权许可-->


> Author by: 刘凯旋

!!!!!!!!!
1）看 PR 修改，注意格式
2）没意义的信息，或者太通用的信息删掉了

## 大模型参数量的计算

准确计算模型的参数量是理解其复杂性和显存占用的基础。以下以一个 $L$ 层的标准 Transformer 模型为例，逐模块分解其参数。

!!!!!!!!!
把下面每一层的计算单独分开一个三级标题，单独用公式呈现，不要大模型的了列表方式


### Embedding 层参数

1.  **Token Embedding**：

 	$XW_t，W_t \in \mathbb{R}^{vocab\_size \times hidden\_size}$
 	 输入 $X\in \mathbb R^{batch\_size \times seq\_len}$, $x_{i,j} \in \mathbb X$ 表示为第 $i$ 个序列的第 $j$ 个 token 在词表中的 index，是 one-hot 向量的简化。$x_{ij}W_t$ 的结果是 $W_t$ 的第 $j$ 行，实现了离散的 tokenID 到稠密向量的映射。综上，该层的参数量为：
	$$P_{TE} = vocab\_size \times hidden\_size$$

2. **Position Embedding**：

	在标准的 Transformer 架构中，使用固定正弦编码：
  	$PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}}) , PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})$
	  参数量:
	  $$P_{TE} = 0$$
	- 若使用可学习矩阵 $W_p \in \mathbb{R}^{max\_seq\_len \times hidden\_size}$，参数量为：
  		$$P_{PE} = max\_seq\_len \times hidden\_size$$


### Transformer Block (每层)

每个 Transformer Block 由一个带残差连接的注意力模块和一个带残差连接的前馈网络（FFN）模块组成，每个模块前都配有 LayerNorm。

1.  **LayerNorm**：

	$$y = \frac{x - \mathbb{E}[x]}{\sqrt{\mathbb{V}ar[x] + \epsilon}} \cdot \gamma + \beta$$
	包含两个可训练向量：增益 $\gamma \mathbb R^{hidden\_size}$ 和偏置 $\beta\in \mathbb R^{hidden\_size}$，参数量为：
	$$P_{LN} = 2 \cdot hidden\_size$$
	每块有两次独立 LayerNorm，合计 $4d_{\mathrm{model}}$ 个参数。相较于矩阵权重的平方项，这些线性项通常较小。

2. **注意力模块 (Attention Module)**：

    - 一个标准的 Single-Head Attention 模块前向计算过程如下：
	    ![](images/05TrainingMemory02.png)
     	* 输入： $X \in \mathbb R^{batch\_ size \times seq\_len \times hidden\_size}$
     	* Linear Proj： $W_{Q,K,V} \in \mathbb R^{hidden\_size \times 3 hidden\_size}$ $[Q,K,V] = XW_{Q,K,V} \in \mathbb R^{batch\_size \times seq\_len \times 3hidden\_size}$
     	* 计算注意力分数并归一化（概率空间）： $\text{alignment} = \frac{QK^T}{\sqrt {hidden\_size}} \in \mathbb R^{batch\_size \times seq\_len \times seq\_len}$ $\text{attn\_score} =\text{ softmax}(\text{alignment})$
     	* 输出： $\text{Attn\_Output} = \text{drop\_out}(\text{attn\_score})V,\quad \in \mathbb R^{batch\_size \times seq\_len \times hidden\_size}$
     	* 输出投影: $W_o\in \mathbb R^{hidden\_size \times hidden\_size}$

  	- 参数量估计：
      - **Q, K, V 投影矩阵**：通常通过一个大的线性层实现，参数量
	$P_{W_{Q,K,V}} = 3 \cdot hidden\_size^2$
      - **输出投影矩阵**：将注意力输出投影回 $hidden\_size$ 维，参数量
	$P_{W_O} = hidden\_size^2$
      - **Dropout**：Dropout 在训练阶段以概率 $p$ 随机将神经元的输出置零，但在前向传播时并不引入任何可训练参数，不贡献参数量。 

	综上，注意力模块参数量为：
 	 $$P_{Attn} =  P_{W_{Q,K,V}} + P_{W_O} = 4 \cdot hidden\_size^2$$

    对于标准多头注意力，各头宽度 $d_h=d_{\mathrm{model}}/h$。以 Q 为例，$h$ 个各为 $d_{\mathrm{model}} \times d_h$ 的投影合计 $d_{\mathrm{model}}^2$ 个权重。忽略偏置，Q、K、V 和输出投影总计 $4d_{\mathrm{model}}^2$。GQA 用更少的 KV 头，参数量变为 $2d_{\mathrm{model}}^2 + 2d_{\mathrm{model}} h_{kv} d_h$。
3. **前馈网络模块 (FFN Module)**：
   - 一个标准的 FFN 模块计算流程如下：
      - 输入：$X \in \mathbb R^{batch\_ size \times seq\_len \times hidden\_size}$
      - 输出：$\text{FFN\_Output} = \text{drop\_out}( \text{GeLU}(XW_1)W_2)\quad W_1 \in \mathbb R^{hidden\_size \times h'}, W_2 \in \mathbb R^{h' \times hidden\_size}$。 其中 $h'$ 取 $4hidden\_size$ , $\text{GeLU}$ 不贡献参数

   - 参数量估计：
   	$$P_{W_1} = P_{W_2} = hidden\_size \times 4hidden\_size = 4hidden\_size^2$$
   	$$P_{FFN} = P_{W_1} + P_{W_2}  = 8hidden\_size^2$$


**每层总参数量**：
$$P_{layer} = P_{LN} + P_{Attn} + P_{LN} + P_{FFN} \approx 12 \cdot hidden\_size^2$$

### 输出层

- 通常与 Token Embedding 共享权重，即使用 $W_t^T$ 进行投影，**不引入额外参数**。
   参数量 $P_{out} = 0$
- 若不共享，则需要一个独立的线性层，参数量 $P_{out} = vocab\_size \times hidden\_size$

**模型总参数量 $\phi$ 估算公式：**

$$\begin{array}{ll}
\phi &\approx P_{TE} + P_{PE} + L \times P_{layer}  + P_{out}\nonumber \\
 &\approx (vocab\_size \times hidden\_size) + 0  + L \times (12 \cdot hidden\_size^2)  + 0
 \end{array}$$

### 实例分析

!!!!!!!!!
除了通用的 GPT 模型结构以外，把当前经典的几个模型 LLAMA4、DeepSeek3、Qwen3、Grok4 的模型结构和参数量计算拿出来看，去深入到模型结构的真正计算。


为了更直观地理解大模型参数量的计算方式，我们以 LLaMA-2 70B 为例进行分析，其核心配置如下：

```json
{
  "hidden_act": "silu",
  "hidden_size": 8192,
  "intermediate_size": 28672,
  "max_position_embeddings": 4096,
  "num_attention_heads": 64,
  "num_hidden_layers": 80,
  "num_key_value_heads": 8,
  "torch_dtype": "float16",
  "vocab_size": 32000
}
```

- Embedding 层参数

  - **Token Embedding**：
    $$P_{embed} = vocab\_size \times hidden\_size = 32000 \times 8192 \approx 262.14M$$

  - **Position Embedding**：0（使用 RoPE，不引入可学习参数）

- 每层参数量

  - **注意力模块参数量**：
    $$P_{attn} = 3 \times num\_heads \times hidden\_size \times head\_dim + hidden\_size \times hidden\_size$$

    其中 $head\_dim = \frac{hidden\_size}{num\_heads}$

  - **前馈神经网络参数量**：
    $$P_{ffn} = 2 \times hidden\_size \times 4 \times hidden\_size$$

  - **单层总参数量**：
    $$P_{layer} = 12 \times 8192^2 = 805.31M$$

- 输出层参数

  0（与输入层共用词向量编码参数）

- 总参数量

$$\phi = P_{embed} + L \times P_{layer} = 262.14M + 80 \times 805.31M \approx 64.69B$$


## 浮点数精度与字节占用

!!!!!!!!
现在都用 FP8/FP6 混合精度训练了，了解最新的技术，然后补充详细内容

计算机中的浮点数遵循 IEEE 754 标准，由符号位 $S$、指数位 $E$ 和尾数位 $M$ 组成，下图是 FP16 的 IEEE 754 表示。

![](images/05TrainingMemory03.png)

一个浮点数的数学表示为：

$$
(-1)^{\text{符号位}} \times (1.\text{尾数}) \times 2^{(\text{指数} - \text{偏置})}
$$

其中，记指数位的 bit 数为 $k$, 偏置值：$2^{k-1}-1$。

**指数位**决定了数值的**动态范围**（能表示的最大最小值），**尾数位**决定了数值的**精度**（有效数字位数）。更多的指数位意味着能表示更大或更小的数值，更多的尾数位意味着更高的精度。
现代深度学习中常用的数值精度格式如下：
<center> 表一</center>

| 精度格式     | 位宽      | 字节数       | 符号位   | 指数位    | 尾数位     |
| :------- | :------ | :-------- | :---- | :----- | :------ |
| **FP32** | 32 bits | 4 bytes   | 1 bit | 8 bits | 23 bits |
| **FP16** | 16 bits | 2 bytes   | 1 bit | 5 bits | 10 bits |
| **BF16** | 16 bits | 2 bytes   | 1 bit | 8 bits | 7 bits  |
| **INT8** | 8 bits  | 1 byte    | 1 bit | -      | 7 bits  |
| **INT4** | 4 bits  | 0.5 bytes | 1 bit | -      | 3 bits  |


### 混合精度训练
!!!!!!!! 待完善

**混合精度训练 (Mixed Precision Training)** 是当前的主流实践。它在前向传播和反向传播过程中使用 FP16/BF16 进行计算和存储，以提升速度并节省显存，同时维护一个 FP32 格式的**主参数副本 (Master Weight)** 用于优化器更新，以此保证训练的数值稳定性。

传统的混合精度训练主要基于 FP16 或 BF16 格式。在这种框架下，模型参数以 FP16/BF16 格式存储用于前向和反向传播，而优化器则维护 FP32 精度的主参数副本用于精确更新。对于 FP16 训练，由于动态范围有限，需要采用损失缩放技术来防止梯度下溢；而 BF16 由于保留了 FP32 的指数位范围，通常不需要损失缩放。从内存开销来看，传统混合精度训练需要存储 FP16/BF16 模型参数（$2\Phi$ 字节）和 FP32 主参数副本（$4\Phi$ 字节），总额外开销达到 6×φ字节，相比纯 FP32 训练仍有优化空间。

随着模型规模突破千亿参数，**FP8 (8-bit Floating Point)** 格式成为新的训练标准。FP8 主要有两种格式：


**FP8 格式对比**：
<center> 表二</center>

| 格式     | 符号位   | 指数位    | 尾数位    | 动态范围        | 精度特性   | 适用场景      |
| :----- | :---- | :----- | :----- | :---------- | :----- | :-------- |
| **E4M3** | 1 bit | 4 bits | 3 bits | $2^{-6}$ ~ $448$ | 更高精度   | 前向传播、权重存储 |
| **E5M2** | 1 bit | 5 bits | 2 bits | $2^{-14}$ ~ $57344$ | 更大动态范围 | 反向传播、梯度计算 |

随着模型规模突破千亿参数，FP8 格式成为新的训练标准。在前向传播阶段，输入数据和权重均转换为 FP8 格式，但实际计算在 FP32 精度下进行，输出再转换为 BP16 格式；在反向传播阶段，数据梯度计算将输入梯度转换为 BP16 并在 FP32 下计算，输出梯度转换为 FP8，而权重梯度计算在 FP32 下进行后也转换为 FP8 格式；在优化器更新阶段，系统维护 FP32 精度的主权重和优化器状态，权重梯度从 FP32 转换为 BP16/BF16 用于参数更新。

FP8 混合精度训练具有显著优势。在显存效率方面，FP8 模型参数仅需 $\Phi$ 字节，相比 BF16 混合精度显存占用减半。在计算效率方面，NVIDIA H100 GPU 的 FP8 Tensor Core 算力达到 FP16 的 2 倍，同时通信带宽需求降低 50%，显著加速分布式训练。在数值稳定性方面，E4M3 格式用于前向传播以保证激活值精度，E5M2 格式用于反向传播以覆盖梯度的大动态范围。

除了 FP8 之外，FP6 作为最新的极致量化方案正在探索中。FP6 每个参数仅占 0.75 字节，使得千亿参数模型的权重存储仅需 75GB，主要应用于权重存储和前向传播，需要配合 FP8/BF16 进行梯度计算。然而，FP6 的动态范围极其有限，需要精细的量化策略和专门的硬件支持，目前仍处于发展阶段。

### DeepSeek-V3 的混合精度训练实践

![](images/05TrainingMemory06.png)

[DeepSeek-V3 技术报告 §3.3](https://arxiv.org/html/2412.19437v2#S3.SS3) 报告模型共有 671B 参数，每 token 激活 37B。报告对采用 FP8 的 GEMM 输入统一使用 E4M3，激活使用按 token 分组的缩放，权重使用按块缩放。关键操作及部分状态使用更高精度。表中的 E4M3/E5M2 分工是常见混合策略示例，DeepSeek-V3 采用上述统一 E4M3 的策略。

显存预算应按权重、梯度、优化器状态、激活和并行切分分别核算。仅以完整模型权重为例，若全部按 BF16 或 FP8 存储，理论下限分别约为 1,342 GB 或 671 GB，尚未计入缩放因子和保留较高精度的张量。单卡实际占用取决于参数分片、专家布局和优化器实现。

## 训练显存分析

!!!!!!!
大模型要做性能优化，优化哪部分？深度学习了解

模型训练中，GPU 显存的消耗远不止模型参数本身。对于一个拥有 ϕ 个参数的模型，一次完整的训练迭代（Step）所产生的显存占用可以系统地分为以下几个核心部分。理解这些组成有助于进行有效的显存优化和模型部署。

### 静态显存占用分析
!!!!!!!!!
不要用大模型的列表方式，改成自己理解的形式

在深度学习训练过程中，静态显存是指那些需要在 GPU 中持久存储的数据部分，主要包括模型参数、梯度和优化器状态三大部分。这些组件构成了训练过程中的基础存储开销，其大小直接决定了能够训练模型规模的上限。

**模型参数显存**构成了静态显存的基础部分。模型的 $\phi$ 个参数需要完整存储在 GPU 显存中。在现代混合精度训练实践中，参数通常以 FP16 格式存储，每个参数占用 2 字节空间。因此，参数显存的总占用为 $2\phi$ 字节。以 Qwen3-14B 模型为例，其 140 亿个参数以 float16 或 bf16 精度存储时，所需的显存量约为 28GB，这构成了模型训练的基础内存门槛。

**梯度显存**在反向传播过程中扮演关键角色。为了进行参数更新，需要为每个参数计算并存储对应的梯度值 $g_t = \frac{\partial \mathcal{L}}{\partial \theta}$。梯度通常采用 FP32 精度存储以确保数值稳定性，每个梯度值占用 4 字节空间。对于拥有 $\phi$ 个参数的模型，梯度显存的总占用达到 $4\phi$ 字节，相当于参数显存的两倍。

**优化器状态显存**是静态显存中最为复杂的部分。以广泛使用的 Adam 优化器为例，它为每个参数维护两个独立的指数移动平均量：一阶动量 $m_t^{(i)} = \beta_1 m_{t-1}^{(i)} + (1-\beta_1) g_t^{(i)}$ 存储参数梯度的指数移动平均，帮助优化器在梯度方向上保持惯性；二阶动量 $v_t^{(i)} = \beta_2 v_{t-1}^{(i)} + (1-\beta_2) (g_t^{(i)})^2$ 存储梯度平方的指数移动平均，实现学习率的自适应调整。这两个动量均以 FP32 精度存储，每个参数在优化器状态中的显存占用达到 8 字节。

综合上述三个核心组成部分，静态显存的总体占用可以通过以下公式精确计算：

$$
\begin{array}{ll}
Mem_{static} & = Mem_{param} + Mem_{grad} + Mem_{optim}  \\
& = 2\phi + 4\phi + 8\phi  \\
& = 14\phi
\end{array}
$$


### 动态显存占用分析

在模型训练过程中，除了静态显存占用外，还存在随时间变化的动态显存开销。这部分显存主要由前向传播中产生的激活值，以及各种临时缓冲区和内存管理开销构成。

**激活值** 是指在神经网络前向传播过程中产生的中间张量，这些张量在后续的反向传播梯度计算中必须被保留。下面我们以标准的 Transformer 架构为例，对其关键组件中需要保存的激活值进行详细分析：

-  残差连接的结果不属于必须存储的激活值，因其梯度计算仅依赖于该分支内的中间结果。例如，对于 $y = x + f_\theta(x)$，在计算 $\partial y / \partial \theta$ 时，仅需 $f_\theta(x)$ 内部的前向缓存。

-  Dropout 所使用的掩码矩阵（Mask Matrix）属于激活值，需在前向时保存。通常掩码矩阵以 Byte 类型存储（1 字节），而中间激活值若为 FP16/BF16 则占用 2 字节。

下图中的紫色图标清晰标识出了 Transformer 层中需要存储的激活张量（分析中暂不考虑 Embedding 层，并忽略 LayerNorm 的均值与方差所产生的约 $2bs$ 字节开销）：

![](images/05TrainingMemory04.png)

基于此分析，我们可以对激活值的总显存占用进行量化估算：

注意力模块的激活显存占用为：
$$MemActive_{Attn} = 2(bsh + 3bsh + 2bss + bsh) + bs^2 + bsh = 11bsh + 5bs^2\ \text{Byte}$$

前馈神经网络模块的激活显存占用为：
$$MemActive_{FFN} = 2(bsh + 4bsh + 4bsh + bsh + bsh) + bsh = 23 bsh \ \text{Byte}$$

因此，总激活值显存占用为：
$$MemActive = MemActive_{Attn} + MemActive_{FFN} = 34bsh + 5bs^2 \ \text{Byte}$$

**其他显存开销** 构成了动态显存的另一重要组成部分。这包括各种临时缓冲区的分配、GPU 内存管理产生的内存碎片，以及框架运行时的内部开销。根据实践经验，这类额外显存占用通常可以估算为模型参数内存的 $1.X$ 倍，即大约 $2.X\phi$ 字节。这部分开销虽然不如激活值那样具有明确的计算公式，但在大规模模型训练中却是不容忽视的因素。


## 总结与思考

!!!!!!!
一段话总结

## 参考与引用
   <div id="ref1"></div>

   1. [Attention Is All You Need](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
   2. [Reducing Activation Recomputation  in Large Transformer Models](https://proceedings.mlsys.org/paper_files/paper/2023/hash/80083951326cf5b35e5100260d64ed81-Abstract-mlsys2023.html)
   3. [MIXED PRECISION TRAINING](https://arxiv.org/abs/1710.03740)
   4. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

!!!!!!!
希望你不是大模型生成的，而是自己去看论文，看知乎，看别人的解读，然后总结成自己的理解；补充参考
