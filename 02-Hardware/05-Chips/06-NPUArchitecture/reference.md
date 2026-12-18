<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.6 NPU 架构

## 一、章节定位与写作目标

### 1.1 章节定位

在 5.3 并行计算与数据流中，已经介绍了 SIMD、SIMT、空间计算、脉动阵列、数据驻留、时间复用与空间复用等基本原理。

在 5.4 GPU 微架构和 5.5 GPU 宏架构中，读者已经了解 GPU 怎样组织计算单元、寄存器、缓存、线程调度、片上互联与多芯片系统。

本节进一步讨论专用神经网络处理器 NPU（Neural Processing Unit）。

从硬件组成出发，深入分析昇腾 Da Vinci 和 Google TPU 的计算架构，理解矩阵计算单元、向量计算单元、标量控制单元、多级片上存储、数据搬运引擎与片上互联之间的关系。

重点关注矩阵计算之外的硬件设计，以及这些设计对大模型实际执行效率的影响。

### 1.2 本节需要回答的六个核心问题

| 核心问题 | 对应硬件原理 | 重点章节 |
|---|---|---|
| 矩阵乘法结束以后，结果存在哪里？ | Accumulator、L0C、寄存器、片上 SRAM | 1、2、3 |
| 谁负责完成 Softmax、SiLU、RMSNorm？ | Vector、特殊函数、归约单元 | 1、2、3 |
| Cube 与 Vector 之间怎样交换数据？ | Buffer、Fixpipe、片上通路、共享存储 | 2 |
| 矩阵计算和数据搬运能否重叠？ | DMA、MTE、流水线、双缓冲、硬件同步 | 2、4 |
| 为什么增加矩阵算力，模型性能没有同比提升？ | 计算资源配比、带宽、供数与流水瓶颈 | 4 |
| 为什么相同模型在不同 NPU 上需要不同的执行组织？ | 硬件拓扑、存储可达性、阵列粒度和数据通路 | 4 |

最后一个问题建议修改表述。

为什么需要不同的图优化，可以从硬件角度解释清楚，但本节不展开具体优化方法。

### 1.3 与其他章节的边界

| 章节 | 已经介绍或后续介绍的内容 | 5.6 重点 |
|---|---|---|
| 5.1 AI 芯片工作负载 | 模型计算量与访存特征 | 工作负载对应哪些硬件单元 |
| 5.2 数值表示 | FP8、BF16、INT8 等 | 输入精度、累加精度与硬件通路 |
| 5.3 并行计算与数据流 | 阵列与数据流原理 | 真实 NPU 的硬件实现 |
| 5.4 GPU 微架构 | SM、Tensor Core、Warp | 专用矩阵、向量与搬运架构 |
| 5.5 GPU 宏架构 | GPU 芯片、节点、超节点 | NPU 核内及芯片级组织 |
| **5.6 NPU 架构** | **专用计算架构** | **计算、存储、搬运与控制的协同** |
| 5.7 存算一体计算原理 | 存储墙、近存计算 | 从 NPU 数据搬运瓶颈自然引出 |
| 后续软件章节 | 编译器、算子优化、运行时 | 本节不展开 |

---

# 二、完整章节目录

我建议控制在四个主要二级目录。昇腾与 Google TPU 合计占全文约65%。

| 二级目录 | 三级目录 | 建议篇幅 |
|---|---|---:|
| **1 NPU 的基本硬件组成** | 1.1 从矩阵阵列到完整处理器 | 15% |
| | 1.2 矩阵、向量与标量计算单元 | |
| | 1.3 片上存储与数据搬运单元 | |
| **2 昇腾 Da Vinci 架构** | 2.1 AI Core 与计算单元组织 | 35% |
| | 2.2 Cube 与多级矩阵存储 | |
| | 2.3 Vector 与 Unified Buffer | |
| | 2.4 Cube 与 Vector 的数据通路 | |
| | 2.5 指令控制与异步计算流水 | |
| **3 Google TPU 架构** | 3.1 TPU v1 与矩阵计算架构 | 30% |
| | 3.2 TensorCore 与 MXU | |
| | 3.3 向量计算与片上存储 | |
| | 3.4 从 TPU v4 到 TPU 8t、8i | |
| **4 NPU 的架构设计与性能瓶颈** | 4.1 计算单元与存储架构对比 | 20% |
| | 4.2 矩阵算力与系统性能 | |
| | 4.3 不同工作负载下的硬件设计取舍 | |
| **5 总结与思考** | | |
| **6 参考与引用** | | |

建议全篇控制在 10,000～13,000 字左右，包含约15～18幅主要技术图，两组仿真。

---

# 三、端到端章节规划与写作建议

# 1 NPU 的基本硬件组成

## 1.1 从矩阵阵列到完整处理器

### 写作切入点

直接承接 5.3 中的空间计算与脉动阵列。

建议正文这样开篇：

> 在 5.3 节中，我们已经看到，多个乘累加单元可以按照一定的空间关系组成计算阵列，使数据在相邻处理单元之间流动，完成大规模矩阵乘法。
>
> 假设现在有一个由数万个乘累加单元组成的矩阵阵列，每个周期都可以完成大量乘加运算。只要不断增加阵列规模，能否得到一颗高性能的大模型加速芯片？
>
> 一个矩阵计算阵列需要持续获得输入数据和权重，需要保存尚未完成的部分和，还需要将最终结果交给其他计算单元。当矩阵乘法结束以后，激活函数、归一化、归约和数据重排等计算仍然需要继续执行。
>
> 围绕矩阵阵列组织计算、存储、数据搬运和控制资源，构成了 NPU 微架构设计的主要内容。

### 核心技术内容

从单个 MAC 扩展到完整的 NPU。

按照五个层次展开。

| 硬件层次 | 核心组成 | 解决什么问题 |
|---|---|---|
| 运算单元 | MAC、Adder、Multiplier | 完成基本算术运算 |
| 计算阵列 | PE Array、Cube、MXU | 大规模矩阵并行 |
| 计算核心 | Matrix、Vector、Scalar | 覆盖不同类型的计算 |
| 存储与搬运 | SRAM、Buffer、DMA | 持续提供计算数据 |
| 芯片系统 | 多核、NoC、L2、HBM | 扩展整体计算与存储能力 |

### 图 1：从矩阵阵列到完整 NPU 的硬件组成

这张图建议自绘，而且属于全文最重要的总览图之一。

不要画普通纵向流程图。应该画成类似 Hot Chips 的硬件框图。

采用逐层展开的方式：

- 左侧为一个 MAC 的内部结构。
- 中间为多个 MAC 拼成的二维阵列。
- 右侧为包含 Matrix、Vector、Scalar、Buffer、DMA 的完整计算核心。
- 外围补充片上互联和外部存储。

下面只是逻辑结构示意，正式图片应体现真实的硬件布局和数据方向。

```mermaid
flowchart TB
    HBM["HBM / DRAM"]
    L2["Shared SRAM / L2"]
    DMA["DMA / Data Movement"]

    subgraph CORE["NPU Core"]
        SC["Scalar & Control"]
        SRAM["Local SRAM"]
        MAT["Matrix Engine"]
        ACC["Accumulator"]
        VEC["Vector Engine"]
    end

    HBM <--> L2
    L2 <--> DMA
    DMA <--> SRAM
    SRAM --> MAT
    MAT --> ACC
    ACC --> SRAM
    SRAM <--> VEC
    SC -.-> MAT
    SC -.-> VEC
    SC -.-> DMA

    style MAT fill:#bfdbfe,stroke:#2563eb
    style ACC fill:#c7d2fe,stroke:#4f46e5
    style VEC fill:#bbf7d0,stroke:#16a34a
    style SRAM fill:#fed7aa,stroke:#ea580c
```

这张图属于通用教学抽象，各产品的实际连接关系将在后面展开。

### 推荐参考资料

- [MIT 6.5900 Accelerators II](https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf)
- [Eyeriss: An Energy-Efficient Reconfigurable Accelerator](https://doi.org/10.1109/JSSC.2016.2616357)
- [Understanding Reuse, Performance, and Hardware Cost of DNN Dataflows](https://arxiv.org/abs/1805.02566)

Eyeriss 只需要作为经典架构参考，不继续展开卷积数据流。

---

## 1.2 矩阵、向量与标量计算单元

这一小节要解释三个计算单元为什么需要同时存在。

### 矩阵计算单元

介绍矩阵计算单元的基本执行形式：

\[
C=AB+C_{\mathrm{old}}
\]

硬件需要支持：

- 矩阵输入。
- 并行乘法。
- 乘累加。
- 部分和保存。
- 数据精度转换。
- 矩阵结果输出。

特别需要解释，矩阵乘法中间的部分和与最终输出是两个不同的硬件状态。

### 向量计算单元

这部分需要详细一些，过去很多 NPU 文章只介绍 Cube 和 MXU，对 Vector 一笔带过。

实际上，Vector 是本节理解大模型执行效率的核心。

建议介绍以下硬件组成。

| 向量硬件功能 | 典型运算 | 大模型对应计算 |
|---|---|---|
| Vector ALU | Add、Sub、Mul | Residual、Scale |
| Compare | Max、Min、Compare | Mask、激活 |
| Reduction | Sum、Max | Softmax、RMSNorm |
| 特殊函数支持 | Exp、Reciprocal、Rsqrt | Softmax、SiLU、RMSNorm |
| Permute | Shuffle、Transpose | 数据重排 |
| Conversion | Cast、Round、Saturate | 混合精度计算 |

需要说明，Exp、Rsqrt 等运算可能通过专用硬件、查表、近似计算或多条向量指令完成。具体实现依赖产品，不能统一画成独立的硬件 SFU。

### 标量计算单元

介绍 Scalar 在 NPU 中的作用：

- 指令控制。
- 地址生成。
- 循环计数。
- 分支判断。
- 搬运参数控制。
- 同步与事件处理。

说明标量控制单元如何协调其他专用引擎工作。

### 图 2：一个 Transformer Block 对应的硬件计算单元

这里建议以模型结构为背景，但只解释硬件映射。

```mermaid
flowchart TD
    X["Input"]
    N["RMSNorm"]
    Q["QKV Projection"]
    A["Q × Kᵀ"]
    S["Softmax"]
    P["P × V"]
    O["Output Projection"]
    F["FFN Projection"]
    G["SiLU / Mul"]
    D["Down Projection"]

    X --> N --> Q --> A --> S --> P --> O --> F --> G --> D

    style N fill:#bbf7d0,stroke:#16a34a
    style Q fill:#bfdbfe,stroke:#2563eb
    style A fill:#bfdbfe,stroke:#2563eb
    style S fill:#bbf7d0,stroke:#16a34a
    style P fill:#bfdbfe,stroke:#2563eb
    style O fill:#bfdbfe,stroke:#2563eb
    style F fill:#bfdbfe,stroke:#2563eb
    style G fill:#bbf7d0,stroke:#16a34a
    style D fill:#bfdbfe,stroke:#2563eb
```

正式绘制时，建议在完整 Transformer Block 上直接标色。

- 蓝色代表矩阵计算。
- 绿色代表向量计算。
- 橙色代表存储访问。
- 灰色虚线代表控制与同步。

这张图需要使读者直观看到，矩阵计算单元和向量计算单元在一个模型内部不断交替工作。

无需再次介绍 Transformer 算法。

---

## 1.3 片上存储与数据搬运单元

这一节重点解释，为什么 NPU 内部需要如此多种 Buffer。

### 从带宽需求引出片上存储

假设一个教学矩阵阵列每周期需要：

- 128个 BF16 激活元素。
- 128个 BF16 权重元素。
- 工作频率为1 GHz。

仅输入数据接口的理论带宽需求为：

\[
BW=(128+128)\times2\times10^9
\]

\[
BW=512\ \mathrm{GB/s}
\]

如果多个阵列同时工作，局部供数带宽需求还会继续增长。

这一例子重点解释：

- 为什么不能依赖 HBM 直接为每个计算单元供数。
- 为什么需要多级 SRAM。
- 为什么需要数据复用。
- 为什么需要专门的数据搬运引擎。
- 为什么计算单元附近需要专用累加存储。

注意这里只是假设的阵列边界供数模型，不代表某款真实芯片参数。

### 重点区分四类存储

| 存储类型 | 主要作用 |
|---|---|
| Register | 保存当前正在使用的操作数 |
| Accumulator | 保存乘累加过程中产生的部分和 |
| Scratchpad / Local Buffer | 保存可复用的分块数据 |
| Cache | 通过硬件缓存机制降低外部访存开销 |

建议解释 SRAM 是一种物理存储实现，Scratchpad、Cache、Accumulator 描述的是组织方式或用途，几者不能简单视为同一层面的分类。

### 图 3：NPU 多级片上存储与带宽放大

画成硬件剖面结构图。

从 HBM 到 L2、Local SRAM、Operand Buffer、MAC Array 逐层放大。

每一级标出：

- 存放什么数据。
- 哪个硬件单元访问。
- 支持哪些数据方向。
- 数据复用发生在哪里。
- 哪些存储负责保存部分和。

这一节结束之后，自然进入具体昇腾架构。

---

# 2 昇腾 Da Vinci 架构

**本节作为整篇文章最深入的硬件案例，建议给予最大的篇幅。**

## 2.1 AI Core 与计算单元组织

### 先介绍原始 Da Vinci 架构

引用华为原始架构论文。

[DaVinci: A Scalable Architecture for Neural Network Computing](https://ieeexplore.ieee.org/document/8835279)

建议从原始硬件框图切入，标注以下组成。

- Cube Unit。
- Vector Unit。
- Scalar Unit。
- Unified Buffer。
- L1 Buffer。
- L0A、L0B、L0C。
- Memory Transfer Engine。
- Instruction Buffer。
- 数据与控制通路。

### 图 4：Da Vinci 原始架构图

优先使用论文或 Hot Chips 原始架构图。

正文需要沿着图中真实的箭头解释，不允许仅仅贴一张图后列出各个单元的定义。

建议采用以下叙述顺序：

1. 从外部存储取得输入和权重。
2. 搬运单元将数据送入片上存储。
3. 矩阵操作数进入 Cube。
4. 计算结果保留在累加存储。
5. 向量计算单元处理非矩阵计算。
6. 结果写回或交给后续计算单元。

### 从耦合架构到分离架构

这里是昇腾部分必须补充的重点。

华为官方资料明确区分了耦合架构与分离架构。分离架构将矩阵计算核 AIC 和向量计算核 AIV 分开，两者具有各自的标量控制资源。[hiascend.com](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html?utm_source=chatgpt.com)

**官方原图：**

[华为 Ascend C 基本架构——耦合架构与分离架构](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)

### 图 5：昇腾耦合架构与分离架构对照

建议直接将官方两张图并排放置。

| 架构维度 | 耦合架构 | 分离架构 |
|---|---|---|
| 计算核心 | Cube、Vector 在同一核心内 | AIC、AIV 独立组织 |
| 标量控制 | 同一核心内的控制资源 | 各自具有标量控制资源 |
| 局部存储 | 核内不同 Buffer | 不同计算核拥有各自的局部存储 |
| 数据交换 | 核内通路 | 跨核数据通路 |
| 资源组织 | 固定组合 | 支持矩阵与向量资源分开组织 |

这里需要提出一个硬件架构问题：

> 将 Cube 与 Vector 拆开，有利于独立组织两类计算资源，但原本的核内数据交换将怎样完成？

这个问题留到 2.4 深入回答。

---

## 2.2 Cube 与多级矩阵存储

这一节专门回答第一个问题。

**矩阵乘法完成以后，结果究竟存在哪里？**

### Cube 的输入与输出

华为硬件文档明确给出了 Cube 的三个基础操作数存储空间。L0A 保存左矩阵，L0B 保存右矩阵，L0C 保存矩阵计算中间结果与最终结果，并能在累加计算过程中继续作为输入。[hiascend.com](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md?utm_source=chatgpt.com)

### 图 6：Cube 内部矩阵计算与 L0 存储

建议先使用官方原图。

[华为硬件基本架构 Figure 3 — Cube Compute Unit Data Access](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md)

然后使用自绘局部放大图解释矩阵累加。

```mermaid
flowchart TD
    L1["L1 Buffer"]
    A["L0A<br/>Activation Tile"]
    B["L0B<br/>Weight Tile"]
    M["Cube<br/>Matrix MAC Array"]
    C["L0C<br/>Accumulator"]
    F["Fixpipe"]
    GM["Global Memory"]

    L1 --> A
    L1 --> B
    A --> M
    B --> M
    M --> C
    C -->|"部分和继续累加"| M
    C --> F
    F --> GM
    F --> L1

    style A fill:#dbeafe,stroke:#2563eb
    style B fill:#dbeafe,stroke:#2563eb
    style C fill:#fef3c7,stroke:#d97706
    style M fill:#bfdbfe,stroke:#2563eb
    style F fill:#ede9fe,stroke:#7c3aed
```

### 使用 LLMSys-50B 的矩阵作为贯穿例子

选取一个投影矩阵。

\[
X_{M\times6144}W_{6144\times N}
\]

为了便于讲解，假设选择一个输出分块：

\[
C_{64\times128}
\]

每次计算的归约长度为128。

则完整计算需要：

\[
\frac{6144}{128}=48
\]

次归约分块。

计算过程为：

\[
C^{(0)}=0
\]

\[
C^{(i+1)}
=
C^{(i)}+A_iB_i
\]

最终：

\[
C=C^{(48)}
\]

### 图 7：48 次归约过程中部分和的变化

这张图非常重要，建议自绘为连续的四个硬件状态快照。

| 时刻 | L0A | L0B | L0C |
|---|---|---|---|
| 初始 | \(A_0\) | \(B_0\) | 0 |
| 第一次计算 | \(A_0\) | \(B_0\) | \(A_0B_0\) |
| 第二次计算 | \(A_1\) | \(B_1\) | \(A_0B_0+A_1B_1\) |
| 第48次计算 | \(A_{47}\) | \(B_{47}\) | 完整输出矩阵块 |

图中需要直观体现：

- A、B 矩阵块不断替换。
- C 矩阵块保持驻留。
- 部分和在 L0C 中逐渐累加。
- 归约完成之后再执行结果输出。

同时给出硬件容量计算。

| 数据 | 形状 | 精度 | 容量 |
|---|---|---|---:|
| A | 64×128 | BF16 | 16 KiB |
| B | 128×128 | BF16 | 32 KiB |
| C | 64×128 | FP32 | 32 KiB |

进一步解释为什么低精度矩阵输入仍然可能需要更高精度的累加存储。

这部分与 5.2 的数值精度章节形成呼应。

---

## 2.3 Vector 与 Unified Buffer

本节回答第二个问题。

**矩阵单元无法高效完成的计算，究竟由谁来做？**

### 图 8：Vector Unit 与 Unified Buffer 原始架构

[华为官方 Figure 4 — Vector Compute Unit Data Access](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md)

围绕官方架构图解释：

- UB 为什么靠近 Vector。
- 向量操作数怎样装入。
- 多个向量 Lane 怎样并行工作。
- 中间向量结果怎样保留。
- 归约操作怎样改变数据维度。
- 为什么部分操作需要跨 Lane 交换数据。

### Softmax 对应的硬件执行过程

这里保留一个简单公式即可。

\[
p_i=
\frac{\exp(x_i-m)}
{\sum_j\exp(x_j-m)}
\]

其中：

\[
m=\max_jx_j
\]

重点从硬件资源角度拆解。

| 阶段 | 硬件需求 |
|---|---|
| 读取输入 | UB 读取带宽 |
| 求最大值 | 比较与归约 |
| 减去最大值 | 向量减法 |
| 指数计算 | 特殊函数或向量近似计算 |
| 求和 | 向量归约 |
| 归一化 | 倒数与乘法 |
| 保存输出 | UB 写入带宽 |

### 图 9：向量计算与归约树

建议画成真实的硬件归约结构，而非简单的算子流程图。

```mermaid
flowchart TD
    A["Lane 0"]
    B["Lane 1"]
    C["Lane 2"]
    D["Lane 3"]
    AB["MAX / ADD"]
    CD["MAX / ADD"]
    R["MAX / ADD"]
    O["Reduction Result"]

    A --> AB
    B --> AB
    C --> CD
    D --> CD
    AB --> R
    CD --> R
    R --> O

    style AB fill:#bbf7d0,stroke:#16a34a
    style CD fill:#bbf7d0,stroke:#16a34a
    style R fill:#86efac,stroke:#16a34a
```

正式图片建议展示8个或16个 Lane，以及分阶段的归约过程。

标注为教学硬件结构，不能据此推断某款产品真实的归约树级数。

### SiLU 与 RMSNorm 的硬件差异

简要比较即可。

| 运算 | 逐元素计算 | 归约 | 特殊函数 | 主要硬件压力 |
|---|---|---|---|---|
| SiLU | 有 | 无 | Sigmoid | 向量计算吞吐 |
| RMSNorm | 有 | 有 | Rsqrt | 归约与局部存储 |
| Softmax | 有 | 有 | Exp | 归约、特殊函数与同步 |
| Residual Add | 有 | 无 | 无 | 数据访问带宽 |

这一节最终让读者理解，矩阵计算峰值、向量计算峰值和特殊函数吞吐是不同的硬件能力。

---

## 2.4 Cube 与 Vector 的数据通路

**这是整篇 5.6 最值得重点展开的一节。**

如果只能选择一个地方增加篇幅，我会选择这里。

### 第一种情况：传统耦合架构

重点讲解 Cube 输出通过核内可用通路交给向量计算单元。

结合早期 Da Vinci 原始架构图，标出：

- L0C。
- Unified Buffer。
- Cube 到向量侧的数据交接。
- 向量计算结果的后续存放。

严格依据对应代际公开的硬件图画出可达方向。

### 第二种情况：Atlas A2 分离架构

昇腾 A2 的公开文档给出了典型矩阵通路及向量通路。

\[
GM\rightarrow L1\rightarrow L0A/L0B
\rightarrow Cube\rightarrow L0C
\rightarrow Fixpipe\rightarrow GM
\]

\[
GM\rightarrow UB\rightarrow Vector
\rightarrow UB\rightarrow GM
\]

AIC 与 AIV 通过全局存储空间交接数据。[hiascend.com](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html?utm_source=chatgpt.com)

### 第三种情况：更新架构下的片上直接交接

这是我建议本次重点新增的内容。

华为较新的公开资料已经给出了特定架构版本支持的两条重要数据通路：

- Cube 到 Vector 的 L0C → UB。
- Vector 到 Cube 的 UB → L1。

官方还给出了矩阵结果向两个向量侧 UB 分发的模式，以及相应的数据类型与对齐约束。[hiascend.com](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TPUSH.md?utm_source=chatgpt.com)

**推荐资料：**

- [华为 Fixpipe 数据通路与硬件限制](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0251.html)
- [Cube-Vector Communication 数据传递说明](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TPUSH.md)

引用这里面的硬件路径即可，不需要讲接口和代码。

### 图 10：三类 Cube-Vector 交接方式

这张图建议作为整篇文章的核心架构对比图。

布局上横向三栏，保持 Cube、Vector、Buffer 的相对位置一致，只改变实际的数据通路。

#### 分离架构下的全局存储交接

```mermaid
flowchart TD
    subgraph AIC["AI Cube Core"]
        C["Cube"]
        LC["L0C"]
        F["Fixpipe"]
        C --> LC --> F
    end

    GM["Global Memory<br/>经过片上缓存与存储系统"]

    subgraph AIV["AI Vector Core"]
        U["Unified Buffer"]
        V["Vector"]
        U <--> V
    end

    F --> GM
    GM --> U

    style C fill:#bfdbfe,stroke:#2563eb
    style V fill:#bbf7d0,stroke:#16a34a
    style GM fill:#fed7aa,stroke:#ea580c
```

#### 支持局部直传的硬件路径

```mermaid
flowchart TD
    subgraph AIC["AI Cube Core"]
        L1["L1 Buffer"]
        C["Cube"]
        LC["L0C"]
        F["Fixpipe"]
        L1 --> C --> LC --> F
    end

    subgraph AIV["AI Vector Core"]
        U["Unified Buffer"]
        V["Vector"]
        U <--> V
    end

    F -->|"L0C → UB"| U
    U -->|"UB → L1"| L1

    style C fill:#bfdbfe,stroke:#2563eb
    style V fill:#bbf7d0,stroke:#16a34a
    style U fill:#fef3c7,stroke:#d97706
    style F fill:#ede9fe,stroke:#7c3aed
```

正式绘制时应补全 L0A、L0B 等中间存储，此处省略它们以突出交接关系。

### 用 Attention 串起完整的数据通路

只使用大家已经熟悉的计算表达式：

\[
O=\operatorname{Softmax}(QK^\top)V
\]

在硬件中跟踪同一块数据：

| 阶段 | 计算单元 | 重点观察的数据 |
|---|---|---|
| \(QK^\top\) | Cube | L0C 中的分数块 |
| 输出交接 | Fixpipe / 搬运通路 | 分数块到达向量侧 |
| Softmax | Vector | UB 中的分数及归约状态 |
| 反向交接 | 搬运通路 | 概率块进入矩阵侧 |
| \(PV\) | Cube | 新的矩阵累加结果 |

这里非常适合画出两次矩阵计算之间的向量处理过程。

### 图 11：Attention 在不同硬件通路上的数据流动

使用同一组矩阵块。

假设：

\[
Q\in\mathbb{R}^{64\times128}
\]

\[
K\in\mathbb{R}^{128\times128}
\]

则：

\[
S=QK^\top\in\mathbb{R}^{64\times128}
\]

FP32 分数矩阵块大小为：

\[
64\times128\times4=32\ \mathrm{KiB}
\]

若概率块为 BF16，则其大小为：

\[
64\times128\times2=16\ \mathrm{KiB}
\]

假设两个方向都经过 GM 分别写出、读回：

\[
Q_{\mathrm{GM}}=2\times(32+16)
=96\ \mathrm{KiB}
\]

如果硬件支持对应的片上直传，就有机会避免这部分中间结果的 GM 读写。

需要明确区分：

- GM 地址空间上的逻辑读写。
- 实际发生的 L2 访问。
- 实际发生的 HBM 流量。
- 片上直接交接产生的流量。

不能直接声称节约了96 KiB的物理 HBM 访问。

这一案例只做简单计算和架构可视化，不增加独立仿真实验。

---

## 2.5 指令控制与异步计算流水

讲完计算和存储以后，需要进一步解释这些硬件单元怎样同时工作。

### 硬件引擎的独立执行

重点介绍：

- Scalar 指令控制。
- Cube 指令序列。
- Vector 指令序列。
- MTE 搬运指令序列。
- Fixpipe 输出通路。
- 硬件事件同步。
- Buffer 占用与释放。

华为公开资料给出了指令分类处理机制。不同指令序列可以并行执行，存在依赖关系时通过同步机制约束执行顺序。[hiascend.com](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md?utm_source=chatgpt.com)

### 图 12：昇腾指令控制与执行单元

强烈建议使用官方原图。

[华为 Figure 7 — Instruction Classification Processing Mechanism](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md)

这张图可以与 5.4 的 GPU Warp Scheduler 形成呼应。

需要回答：

- 谁发出计算指令？
- 谁判断输入数据是否就绪？
- 谁负责将下一块数据提前搬入？
- 一个单元等待时，其他单元是否仍然工作？
- 输出 Buffer 被占用时会发生什么？

### 实验一：矩阵计算与数据搬运的重叠

**全文第一个正式仿真，放在此处。**

假设矩阵计算过程包括三个阶段。

| 硬件阶段 | 教学时间 |
|---|---:|
| 输入搬运 | 3 |
| 矩阵计算 | 5 |
| 输出搬运 | 2 |

串行执行时间：

\[
T_{\mathrm{serial}}
=n(T_{\mathrm{in}}+T_{\mathrm{compute}}+T_{\mathrm{out}})
\]

资源独立、缓冲充足情况下的理想流水时间：

\[
T_{\mathrm{pipe}}
=
T_{\mathrm{in}}+T_{\mathrm{compute}}+T_{\mathrm{out}}
+(n-1)\max
(T_{\mathrm{in}},T_{\mathrm{compute}},T_{\mathrm{out}})
\]

下面是已经生成的教学图，可以作为 Codex 的绘图参考。



建议正式版本将这组图进一步扩展为四个子图。

| 子图 | 可视化内容 |
|---|---|
| A | 单缓冲与双缓冲的物理存储结构 |
| B | 串行执行的硬件时序 |
| C | 搬运与计算重叠的硬件时序 |
| D | 分块数量与加速比曲线 |

同一实验可以改变搬运与计算的时间比例，绘制三条曲线。

- 计算受限。
- 搬运受限。
- 计算与搬运接近平衡。

图后重点分析：

1. 为什么首块无法完全隐藏数据搬运。
2. 为什么最后一个输出块存在排空时间。
3. 为什么较大的 Buffer 有利于流水执行。
4. 为什么双缓冲会增加片上容量需求。
5. 为什么搬运引擎数量增加后，仍然可能受共享带宽限制。

不需要增加代码讲解。

---

# 3 Google TPU 架构

TPU 部分采用与昇腾一致的硬件分析维度，但要突出自身的设计特点，避免把 TPU 写成另一个名字不同的 Da Vinci。

## 3.1 TPU v1 与矩阵计算架构

### 为什么从 TPU v1 开始

TPU v1 是非常适合教学的专用矩阵计算架构。原始论文公开了完整的硬件框图、芯片布局、矩阵阵列、累加存储和数据流。

原论文：

[In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/pdf/1704.04760)

### 图 13：TPU v1 Block Diagram 与芯片 Floorplan

使用原论文中的：

- Figure 1：TPU Block Diagram。
- Figure 2：Floor Plan of TPU Die。
- Figure 4：Systolic Data Flow。

三张图位于原论文第3～4页。[arxiv.org](https://arxiv.org/pdf/1704.04760?utm_source=chatgpt.com)

建议 Figure 1 和 Figure 2 并排展示，让读者直接观察逻辑架构与实际芯片面积之间的关系。

重点解释以下硬件。

| 硬件单元 | TPU v1 的功能 |
|---|---|
| Matrix Multiply Unit | 256×256 INT8 矩阵计算阵列 |
| Unified Buffer | 激活数据存储 |
| Weight FIFO | 权重供给 |
| Accumulators | 保存部分和 |
| Activation Unit | 激活等后处理 |
| Host Interface | 主机交互 |
| Control | 指令与执行控制 |

TPU v1 的原始结构中，权重、激活、部分和具有明确分工，便于回答矩阵乘法完成后数据存在哪里。

特别建议结合 Floorplan 解释：

> 为什么一个以矩阵乘法为核心的处理器，仍然需要用如此大的芯片面积来组织存储资源？

这句话可以作为整个 TPU 部分的切入点。

---

## 3.2 TensorCore 与 MXU

从 TPU v1 过渡到现代 TPU。

### 现代 TPU TensorCore 的硬件组成

重点讲解：

- Matrix Multiply Unit。
- Vector Processing Unit。
- Scalar Unit。
- Vector Registers。
- VMEM。
- SMEM。
- DMA。
- HBM Interface。

Google 官方架构文档说明，不同代际的 TensorCore 包含一个或多个 MXU，MXU 采用脉动阵列实现矩阵乘累加。v6e 和 TPU7x 使用的阵列规格与更早的 TPU 存在差异。[docs.cloud.google.com](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm?utm_source=chatgpt.com)

### 推荐重点引用的第三方技术文章

这一份资料非常适合本节：

[How to Think About TPUs — Google JAX Scaling Book](https://jax-ml.github.io/scaling-book/tpus/)

**建议优先引用这篇文章中的硬件结构图和数据移动示意。**

文章对以下问题进行了较为直观的解释：

- TensorCore 内部组成。
- MXU 与 VPU。
- HBM 到 VMEM 的搬运。
- 向量寄存器。
- MXU 数据供给。
- 计算吞吐和存储带宽之间的关系。[How To Scale Your Model](https://jax-ml.github.io/scaling-book/tpus/?utm_source=chatgpt.com)

虽然这份资料来自 JAX 项目，但这里只引用其硬件架构解析，不介绍 JAX 编程。

### 图 14：现代 TPU TensorCore 微架构

建议使用第三方原图配合局部放大图。

图中至少标明：

- HBM。
- DMA。
- VMEM。
- Vector Register File。
- MXU。
- VPU。
- Scalar Unit。
- 控制和数据交换方向。

同时标出矩阵计算、向量计算和数据搬运分别通过哪些硬件资源完成。

### 阵列规模增加的代价

结合 TPU 不同代际的 MXU 规模进行简单推导。

假设二维阵列边长为 \(P\)。

计算单元数量：

\[
N_{\mathrm{MAC}}=P^2
\]

单周期理论计算量：

\[
F_{\mathrm{cycle}}=2P^2
\]

| 阵列规模 | MAC 数量 | 理论每周期运算量 |
|---|---:|---:|
| 64×64 | 4096 | 8192 |
| 128×128 | 16384 | 32768 |
| 256×256 | 65536 | 131072 |

当阵列边长翻倍时，MAC 数量增加至四倍。

但相应的硬件问题也会出现：

- 数据供给能力。
- 部分和存储。
- 阵列内部传输距离。
- 边界输入带宽。
- 未对齐矩阵的有效利用率。
- 功耗和布线开销。

阵列的波前填充与排空过程直接引用 5.3，不再详细推导。

---

## 3.3 向量计算与片上存储

这一节是 TPU 与昇腾进行实质性对比的关键。

### TPU 上的矩阵结果与向量计算

现代 TPU 的公开硬件资料描述了向量寄存器、向量计算资源、MXU 和 VMEM 之间的关系。VPU 包含二维 SIMD 向量计算资源，VREG 用于保存 VPU 和 MXU 所需的数据。[How To Scale Your Model](https://jax-ml.github.io/scaling-book/tpus/?utm_source=chatgpt.com)

重点说明：

- 矩阵操作数由哪些存储资源提供。
- MXU 产生的结果怎样进入后续计算。
- 哪些中间状态可以保存在片上。
- VPU 怎样处理激活与归约类运算。
- HBM 与 VMEM 之间通过什么硬件传递数据。

### 图 15：同一个 Attention 分块在 TPU 上的执行过程

仍然使用 2.4 中的矩阵块。

\[
Q_{64\times128}K^\top_{128\times128}
\]

产生：

\[
S_{64\times128}
\]

随后执行向量计算，再进入第二次矩阵计算。

通过与昇腾 2.4 的对照图，比较两种架构的硬件交接方式。

| 数据阶段 | 昇腾 | Google TPU |
|---|---|---|
| 矩阵输入 | L0A、L0B | MXU 操作数供给路径 |
| 矩阵计算 | Cube | MXU |
| 累加状态 | L0C | MXU 相关累加状态，依代际说明 |
| 向量执行 | Vector | VPU |
| 向量局部存储 | UB | VMEM、VREG |
| 数据搬运 | MTE、Fixpipe | DMA 等搬运资源 |
| 全局存储 | GM 对应的存储系统 | HBM |

这里要特别注意两点。

第一，不能将 TPU v1 的独立 Accumulator、Activation Unit 直接复制到现代 TPU。

第二，不能因为两种处理器都存在片上存储，就将 UB 和 VMEM 视为物理结构完全相同的硬件。

### 进一步阅读

- [Google TPU System Architecture](https://cloud.google.com/tpu/docs/system-architecture-tpu-vm)
- [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)
- [Google TPU Hardware Details](https://docs.jax.dev/en/latest/pallas/tpu/details.html)

仅选用其中与硬件相关的内容。

---

## 3.4 从 TPU v4 到 TPU 8t、8i

这一节不要写成产品参数年表。

建议选择三个有代表性的硬件演进方向。

| 演进方向 | 对应架构变化 |
|---|---|
| 提高矩阵计算吞吐 | MXU 数量、阵列规模、计算精度 |
| 提高数据供给能力 | HBM、片上 SRAM、局部数据通路 |
| 支持不同工作负载 | 专用通信资源、稀疏计算、训练与推理架构分化 |

### TPU v4

推荐原始论文：

[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/abs/2304.01433)

重点关注：

- TensorCore。
- SparseCore。
- HBM。
- 芯片内部计算组织。
- 专用稀疏计算硬件。

SparseCore 可以作为一个很好的案例，解释为什么矩阵阵列之外仍然需要专用硬件。

对光交换网络和整个 TPU Pod 不做大篇幅展开。

### TPU 8t 与 8i

Google 官方：

[TPU 8t and TPU 8i Technical Deep Dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)

### 图 16：TPU 8t 原始 ASIC 架构图

![Google TPU 8t ASIC Architecture](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png)

[Google TPU 8t 高清原图](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png)

### 图 17：TPU 8i 原始 ASIC 架构图

![Google TPU 8i ASIC Architecture](https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png)

[Google TPU 8i 高清原图](https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png)

Google 对 8i 的公开介绍中特别强调了更大的片上 SRAM、Collectives Acceleration Engine，以及服务推理场景下的通信组织。8i 同时面向后训练和高并发推理。[cloud.google.com](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive?utm_source=chatgpt.com)

### 原图解读要求

两张架构图应该放在同一个小节内进行对照，沿着硬件资源差异展开。

1. 矩阵计算资源如何组织。
2. 片上 SRAM 为什么需要扩大。
3. HBM 和片上存储分别承担什么功能。
4. 通信操作为什么需要专用加速硬件。
5. 训练和推理为什么逐渐形成不同的硬件资源配比。

这里可以用一个非常简单的容量关系解释片上 SRAM 的价值：

\[
C_{\mathrm{available}}
=
C_{\mathrm{SRAM}}
-
C_{\mathrm{operand}}
-
C_{\mathrm{temporary}}
-
C_{\mathrm{reserved}}
\]

能够驻留的状态量受实际可用空间限制。

不得将整颗芯片的 SRAM 容量直接等同于某一个计算核心可以使用的 KV Cache 容量。

---

# 4 NPU 的架构设计与性能瓶颈

这一节负责将前面的硬件架构差异提炼成通用原理。

## 4.1 计算单元与存储架构对比

建议制作一张综合对比表。

| 硬件维度 | NVIDIA GPU | Ascend Da Vinci | Google TPU |
|---|---|---|---|
| 基本计算组织 | SM | AI Core、AIC/AIV | TensorCore |
| 矩阵计算 | Tensor Core | Cube | MXU |
| 通用或向量计算 | CUDA Core 等执行资源 | Vector | VPU |
| 标量与控制 | Warp 调度与控制资源 | Scalar | Scalar Unit |
| 操作数存储 | Register File 等 | L0A/L0B | VREG 等 |
| 累加状态 | 寄存器或专用累加资源，依架构变化 | L0C | 依 TPU 代际变化 |
| 局部存储 | Shared Memory、L1 | UB、L1 等 | VMEM、SMEM |
| 数据搬运 | Load/Store、异步搬运硬件 | MTE、Fixpipe | DMA |
| 核间共享 | L2、片上互联等 | 共享存储与特定代际直传 | 片上数据通路与存储系统 |

这张表只做功能层次的对应，不暗示物理结构等价。

### 硬件设计最重要的四个差异

#### 差异一：计算单元之间能否直接传递数据

同样是矩阵结果交给向量计算单元：

- 某些架构可以通过片上局部通路交接。
- 某些架构需要经过共享存储层次。
- 某些架构允许在寄存器层次继续计算。

#### 差异二：哪些数据能够同时驻留在片上

需要满足：

\[
S_A+S_B+S_C+S_{\mathrm{temporary}}
\leq S_{\mathrm{available}}
\]

对于拥有多个独立 Buffer 的架构，还需要分别满足各个 Buffer 的容量限制。

#### 差异三：计算与搬运是否具有独立的硬件资源

即使两个架构拥有相同的理论带宽，如果一个架构的矩阵读取、向量读取和结果写回共享同一组端口，实际可并行程度仍然会不同。

#### 差异四：计算资源之间如何配比

某些负载需要更多矩阵乘累加资源。

某些负载需要更大的向量吞吐、归约能力或局部存储带宽。

硬件设计需要确定这些资源的比例。

至此即可回答第六个问题：

> 同一模型在不同 NPU 上具有不同的高效执行方式，根本原因来自计算阵列粒度、局部存储容量、数据通路可达性、同步方式和计算资源配比的差异。

到这里结束即可，不继续展开图优化和编译器。

---

## 4.2 矩阵算力与系统性能

这一节重点回答第五个问题。

**为什么矩阵算力翻倍，实际模型性能却提高得很少？**

### 从单一计算单元扩展到完整硬件流水

假设一段计算包含：

- 矩阵计算。
- 向量计算。
- 数据搬运。
- 同步等待。

矩阵计算理论时间：

\[
T_M=\frac{F_M}{P_M}
\]

向量计算理论时间：

\[
T_V=\frac{F_V}{P_V}
\]

数据搬运理论时间：

\[
T_D=\frac{Q}{BW}
\]

对于完全串行执行：

\[
T_{\mathrm{serial}}
=
T_M+T_V+T_D+T_{\mathrm{sync}}
\]

对于不同数据块间可以充分重叠、各阶段资源独立的稳态流水：

\[
T_{\mathrm{steady}}
\geq
\max(T_M,T_V,T_D)
\]

实际性能还需要考虑数据依赖、共享资源竞争和流水启动排空。

### 实验二：增加矩阵算力后的性能收益

这是全文第二个，也是最后一个正式仿真实验。

#### 实验设计

固定四种不同的硬件工作负载特征。

| 场景 | Matrix | Vector | Data Movement | Sync |
|---|---:|---:|---:|---:|
| 大矩阵计算 | 80% | 10% | 8% | 2% |
| 矩阵与向量混合 | 50% | 25% | 20% | 5% |
| 带宽受限 | 20% | 10% | 65% | 5% |
| 向量与归约受限 | 20% | 55% | 20% | 5% |

以上比例为教学假设，不代表某款芯片实测。

分别将矩阵计算吞吐提高：

\[
r\in[1,2,4,8,16]
\]

其他硬件资源保持不变。

在串行时间占比模型下：

\[
S(r)=\frac{1}{(1-f_M)+f_M/r}
\]

计算结果如下。

| 矩阵算力倍率 | 矩阵占比80% | 矩阵占比50% | 矩阵占比20% |
|---:|---:|---:|---:|
| 1× | 1.00× | 1.00× | 1.00× |
| 2× | 1.67× | 1.33× | 1.11× |
| 4× | 2.50× | 1.60× | 1.18× |
| 8× | 3.33× | 1.78× | 1.21× |
| 16× | 4.00× | 1.88× | 1.23× |
| 无限提升 | 5.00× | 2.00× | 1.25× |

### 图 18：矩阵算力扩展与实际加速比

建议 Codex 生成一张四联图。

| 子图 | 横坐标 | 纵坐标 | 表达内容 |
|---|---|---|---|
| A | Matrix 算力倍率 | 端到端加速比 | 不同计算占比的收益曲线 |
| B | Matrix 算力倍率 | 各阶段执行时间 | 时间组成堆叠图 |
| C | Matrix 算力倍率 | 硬件流水周期 | 瓶颈从矩阵转向向量或搬运 |
| D | Matrix 与 Vector 算力倍率 | 总加速比 | 双变量热力图 |

其中 C、D 是最有价值的两幅图。

C 图体现硬件瓶颈迁移。

D 图体现芯片设计中矩阵计算与向量计算资源的配比。

举一个很直观的例子。

假设初始流水时间为：

\[
T_M=8,\quad T_V=3,\quad T_D=4
\]

那么：

| 矩阵吞吐倍率 | Matrix 时间 | Vector 时间 | 搬运时间 | 理想稳态周期 |
|---:|---:|---:|---:|---:|
| 1× | 8 | 3 | 4 | 8 |
| 2× | 4 | 3 | 4 | 4 |
| 4× | 2 | 3 | 4 | 4 |
| 8× | 1 | 3 | 4 | 4 |

矩阵算力达到两倍后，数据搬运成为瓶颈。

继续增加矩阵计算单元，理论稳态吞吐不再提高。

这一段应该落到硬件设计结论：

> 当矩阵单元已经能够在4个时间单位以内完成计算，下一步更值得增加的资源可能是片上 SRAM 带宽、数据搬运能力，或者改进计算单元之间的数据通路。

这个结论可以直接连接后面的存算一体章节。

---

## 4.3 不同工作负载下的硬件设计取舍

不展开大模型算法，只用不同负载说明硬件资源需求的变化。

| 工作负载 | 硬件主要压力 | 重点硬件设计 |
|---|---|---|
| Dense 预训练 | 大矩阵持续计算 | 矩阵阵列、片上复用、供数能力 |
| Dense Decode | 权重读取与小矩阵 | HBM 带宽、局部存储 |
| MoE | 不规则矩阵与数据交换 | 阵列粒度、搬运引擎、片上互联 |
| 长上下文 Attention | 归约与中间状态 | Vector、SRAM、矩阵向量交接 |
| 多模态理解 | 不同矩阵形状交替 | 多种计算资源协同 |
| 视频 DiT | 大规模矩阵与重复访存 | 矩阵吞吐、片上存储、带宽 |
| 语音生成 | 小批量连续计算 | 低延迟数据通路 |
| 世界模型与 VLA | 连续状态更新 | 局部存储与低延迟交接 |

### 端侧 NPU 怎样安排

我建议将原来独立的端侧 AI 芯片架构压缩到本节最后约500～800字，保留其硬件价值。

只讨论以下三个差异：

| 硬件维度 | 数据中心 NPU | SoC NPU | 独立端侧 NPU |
|---|---|---|---|
| 外部存储 | HBM 等高带宽存储 | 通常共享 LPDDR | 本地存储或主机协同 |
| 数据交换 | 片上互联、高速互联 | SoC 片上互联 | PCIe 等 |
| 资源限制 | 芯片面积、功耗、带宽 | 持续功耗、共享带宽 | 接口、散热与功耗 |
| 设计目标 | 大规模吞吐 | 能效和实时性 | 独立加速与部署灵活性 |

可以保留高通、Intel、Hailo、后摩 M30 的产品架构图作为案例。

但不介绍 QNN、ExecuTorch、OpenVINO、TCIM 软件流程。

后摩相关内容建议使用公开的芯片架构框图、存储组织、计算资源、片上网络、板卡物理结构等资料。未公开的微架构细节不要推断，存算一体的内部计算原理留给5.7～5.9。

---

# 五、第三方原图与技术资料清单

下面这些资料建议 Codex 在撰写过程中优先查阅。

| 优先级 | 原始资料 | 重点获取的图片和内容 |
|---|---|---|
| P0 | [DaVinci Original Paper](https://ieeexplore.ieee.org/document/8835279) | 原始 Da Vinci 架构 |
| P0 | [华为 Ascend 基本架构](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html) | 耦合与分离架构 |
| P0 | [华为硬件实现说明](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md) | Figure 3～7，计算、存储、指令分类 |
| P0 | [Fixpipe 硬件通路](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0251.html) | L0C、UB、L1 的连接关系 |
| P0 | [TPU v1 原论文](https://arxiv.org/pdf/1704.04760#page=3) | Figure 1、2、4 |
| P0 | [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/) | TensorCore、MXU、VPU、VMEM 数据移动 |
| P0 | [TPU v4 原论文](https://arxiv.org/abs/2304.01433) | TensorCore、SparseCore |
| P0 | [TPU 8t 官方原图](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png) | 8t ASIC Block Diagram |
| P0 | [TPU 8i 官方原图](https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png) | 8i ASIC Block Diagram |
| P1 | [Google TPU Architecture](https://cloud.google.com/tpu/docs/system-architecture-tpu-vm) | 不同代际的计算资源 |
| P1 | [TPU 8t、8i Technical Deep Dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive) | 最新架构设计取舍 |
| P1 | [MIT Accelerators II](https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf) | 通用专用加速器架构 |
| P1 | [JAX TPU Hardware Details](https://docs.jax.dev/en/latest/pallas/tpu/details.html) | 寄存器、DMA 与片上存储 |

如果原论文和厂商资料中已有合适的硬件框图，优先引用并标注出处。正式出版前核对图片使用条件。

---

# 六、全篇图片规划

我建议这一篇采用**真实硬件架构图为主、局部原理图为辅、仿真曲线验证结论**的方式。

| 图号 | 图片内容 | 类型 |
|---|---|---|
| 图1 | 从 MAC 到完整 NPU | 自绘硬件结构图 |
| 图2 | Transformer 各计算阶段对应的硬件单元 | 自绘模型映射图 |
| 图3 | 多级片上存储与带宽放大 | 自绘硬件剖面图 |
| 图4 | 原始 Da Vinci 架构 | 论文原图 |
| 图5 | 昇腾耦合与分离架构 | 官方原图 |
| 图6 | Cube 与 L0A/B/C | 官方原图＋局部放大 |
| 图7 | 矩阵归约与部分和驻留 | 自绘连续状态图 |
| 图8 | Vector 与 Unified Buffer | 官方原图 |
| 图9 | 向量 Lane 与归约树 | 自绘硬件原理图 |
| 图10 | 不同代际 Cube-Vector 数据通路 | 核心自绘对比图 |
| 图11 | Attention 硬件数据交接 | 自绘数据流动图 |
| 图12 | 指令分类与硬件控制 | 官方原图 |
| 实验图1 | 搬运、计算流水与双缓冲 | 甘特图＋曲线 |
| 图13 | TPU v1 架构与 Floorplan | 论文原图 |
| 图14 | 现代 TPU TensorCore | 第三方技术原图 |
| 图15 | TPU 矩阵与向量交接 | 自绘局部数据通路 |
| 图16 | TPU 8t ASIC | 官方原图 |
| 图17 | TPU 8i ASIC | 官方原图 |
| 实验图2 | 算力扩展与硬件瓶颈迁移 | 曲线＋热力图 |

其中最应该投入精力的是以下五张：

- 图6，Cube 与 L0A/B/C 的实际关系。
- 图7，矩阵部分和的驻留与累加。
- 图10，不同代际 Cube 与 Vector 的数据交换。
- 图11，Attention 在不同硬件单元之间的流动。
- 图14，现代 TPU TensorCore 的内部结构。

---

# 七、给 Codex 的最终执行要求

以下内容可以附在上面的完整规划之后，作为写作约束。

```markdown
请按照上述章节规划，重新完善 LLMSys 第五章
5.6 NPU 架构的 reference.md，并据此撰写 main.md。

## 一、章节定位

本篇为硬件架构技术文章。

重点解释 NPU 的矩阵计算、向量计算、标量控制、片上存储、
数据搬运、同步机制、计算流水和硬件资源配比。

以华为昇腾 Da Vinci 和 Google TPU 为两条主要架构主线。

承接 5.3 并行计算与数据流、5.4 GPU 微架构、
5.5 GPU 宏架构，并为 5.7 存算一体计算原理做铺垫。

## 二、正文目录

1 NPU 的基本硬件组成
1.1 从矩阵阵列到完整处理器
1.2 矩阵、向量与标量计算单元
1.3 片上存储与数据搬运单元

2 昇腾 Da Vinci 架构
2.1 AI Core 与计算单元组织
2.2 Cube 与多级矩阵存储
2.3 Vector 与 Unified Buffer
2.4 Cube 与 Vector 的数据通路
2.5 指令控制与异步计算流水

3 Google TPU 架构
3.1 TPU v1 与矩阵计算架构
3.2 TensorCore 与 MXU
3.3 向量计算与片上存储
3.4 从 TPU v4 到 TPU 8t、8i

4 NPU 的架构设计与性能瓶颈
4.1 计算单元与存储架构对比
4.2 矩阵算力与系统性能
4.3 不同工作负载下的硬件设计取舍

5 总结与思考

6 参考与引用

## 三、必须深入回答的问题

1. 矩阵乘法完成以后，结果存放在哪里。
   解释部分和、Accumulator、L0C、结果输出与精度转换。

2. 谁负责完成 Softmax、SiLU、RMSNorm。
   解释向量 ALU、归约、特殊函数与局部存储。

3. Cube 与 Vector 之间怎样交换数据。
   重点比较耦合架构、Atlas A2 分离架构，
   以及更新架构版本支持的 L0C 到 UB、
   UB 到 L1 的数据通路。

4. 矩阵计算和数据搬运为什么能够重叠。
   深入解释独立硬件引擎、指令队列、
   异步搬运、双缓冲与硬件同步。

5. 为什么矩阵算力翻倍，模型性能没有同比提升。
   从 Matrix、Vector、存储带宽、搬运、
   数据依赖和流水瓶颈解释。

6. 为什么相同模型在不同 NPU 上需要不同执行方式。
   从硬件拓扑、存储可达性、资源配比、
   数据搬运粒度与硬件同步机制解释。

## 四、严格控制内容范围

不展开以下内容：

- 编译器架构。
- IR 与计算图优化。
- 子图划分。
- 算子开发教程。
- Ascend C、Pallas 编程代码。
- CANN、XLA、TCIM 软件栈。
- 推理框架与部署流程。
- 量化算法与训练算法。
- 大篇幅的大模型结构介绍。

允许引用开发文档中的硬件架构图、
计算单元说明和存储数据通路。

5.3 已讲过的 SIMD、SIMT、脉动阵列、
数据流与驻留原理只做必要回顾。

## 五、贯穿案例

沿用 0.5 已定义的参考模型。

LLMSys-50B：
Hidden Size = 6144
FFN Intermediate Size = 30720

LLMSys-500B-A40：
Hidden Size = 6144
Routed Experts = 256
Top-K = 16
Expert Intermediate Size = 2176

全文优先使用两个硬件教学案例：

案例一，64×128 的输出矩阵块，
通过48次 K 方向分块累加，
解释输入操作数、L0A、L0B、L0C 与部分和驻留。

案例二，QKᵀ、Softmax、PV，
解释矩阵单元、向量单元及两者之间的数据交接。

Dense、MoE、视频 DiT、语音生成、
世界模型、VLA 仅用于说明硬件资源需求差异，
不分别展开算法章节。

## 六、图文要求

优先引用原论文、Hot Chips、厂商官方文档、
Google JAX Scaling Book 的真实架构图。

优先复用 ZOMI 原有 AI System 中合适的硬件原理图，
并核实是否符合本节所讨论的具体产品代际。

第三方原图不足以解释局部数据通路时，
再使用 draw.io 补充绘制。

自绘要求：

1. 白色或透明背景。
2. 硬件架构图风格，参考 Hot Chips。
3. 线宽至少 1.6。
4. 矩阵计算使用明亮蓝色。
5. 向量计算使用绿色。
6. 存储单元使用橙色或浅黄色。
7. 控制单元使用紫色或灰色。
8. 数据通路使用实线箭头。
9. 控制与同步使用虚线箭头。
10. 尽量保持不同架构对比图的模块位置一致。
11. 标明数据方向、数据形状和必要的 LaTeX 公式。
12. 避免用通用流程图代替硬件微架构图。
13. 不凭空补充厂商没有公开的硬件直连和内部规格。

图片与正文必须深度融合。

每张核心图片前提出具体硬件问题，
正文使用“如图 XX 所示”沿数据路径解释，
图片后明确指出硬件设计的收益及限制。

## 七、仿真要求

全文只保留两组正式仿真。

实验一放在 2.5 指令控制与异步计算流水。

展示：
- 单缓冲与双缓冲结构。
- 串行与并行硬件时间线。
- 数据搬运与矩阵计算重叠。
- 分块数量与流水收益曲线。

实验二放在 4.2 矩阵算力与系统性能。

展示：
- 矩阵算力倍率与实际加速比曲线。
- Matrix、Vector、Memory 时间占比变化。
- 硬件流水瓶颈迁移。
- Matrix 与 Vector 资源配比热力图。

两个实验都需要提供可复现脚本与数据，
保持与全书一致的实验组织形式。

实验结果必须明确区分理论分析、教学仿真和真机实测。

其他小节采用硬件示例、矩阵块计算、
数据通路图和连续硬件状态图解释原理，
不再增加独立实验。

## 八、技术准确性检查

必须核查：

- 昇腾耦合架构与分离架构的代际差异。
- A2 与更新架构的 Cube-Vector 数据通路差异。
- L0C 与 UB 的真实可达性。
- GM 逻辑读写与 HBM 物理读写的区别。
- TPU v1 与现代 TPU 的硬件组成差异。
- MXU、VPU、VREG、VMEM 的对应关系。
- TPU 8t、8i 原始架构和产品定位。
- 真实硬件规格与教学分块假设的区别。
- 矩阵峰值、阵列利用率、端到端性能的区别。
- 单个分块延迟与多分块稳态吞吐的区别。

## 九、章节结尾

通过矩阵计算单元、向量计算单元和数据搬运引擎
之间的资源不平衡，引出存储墙问题。

进一步提出：

当数据搬运成为主要性能和能耗来源时，
能否将更多计算放到存储器附近，
甚至直接放入存储阵列内部？

自然衔接 5.7 存算一体计算原理。
```

---

**我认为这一版最重要的调整，是把 Cube 和 Vector 之间的数据交换提升为整篇文章的技术核心。**

5.3 已经告诉读者，矩阵乘法可以怎样并行计算。5.6 应该让读者进一步理解，一块矩阵数据从进入芯片、进入计算阵列、形成部分和、经过向量处理，到重新进入矩阵阵列，整个过程中究竟经过了哪些硬件单元。

当读者能够沿着真实的昇腾和 TPU 架构图，独立追踪这块数据的完整路径，并判断哪些地方可能发生等待，这一节就达到了《LLMSys》硬件篇应该具备的技术深度。