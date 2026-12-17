<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.3 并行计算与数据流

**大纲范围**　计算单元：Scalar、Vector、Tensor、MAC；并行机制：SIMD、SIMT、Spatial Parallelism；计算阵列：PE Array、Systolic Array；数据流：Weight/Output/Row Stationary；矩阵分块、数据复用与计算效率

上一稿偏重于矩阵分块、数据复用和阵列利用率，实际上更接近一篇《矩阵计算与加速器效率》的技术文章。对于并行计算架构本身的抽象、不同架构的设计思想以及它们之间的本质区别，讲得还不够深入。

我现在理解你希望通过 5.3 解决的是：

- 为什么 CPU 广泛采用 SIMD？
- 为什么 GPU 采用 SIMT？
- 为什么 GPU 已经采用 SIMT，还需要 Tensor Core？
- 为什么 Google TPU 选择 Systolic Array？
- 为什么一些 AI 芯片选择 Dataflow Architecture？
- 为什么 Groq、Cerebras 等架构与传统 GPU 存在较大区别？
- 为什么同样完成矩阵乘法，不同架构需要完全不同的数据组织方式？

**我建议将 5.3 定位为整个第五章的体系结构原理篇。** 后面的 GPU、NPU、存算一体等章节，都应该能够回到这一节找到对应的理论基础。

---

# 一、首先需要解决一个架构分类问题

目前大纲里面最大的问题，是将不同抽象层次的技术放在了一起。

例如：

- SIMD
- SIMT
- Tensor Core
- Systolic Array
- Dataflow
- Weight Stationary

这些概念并不处于同一个抽象层次。

这是很多介绍 AI 芯片的技术文章容易混淆的地方。

建议在 5.3 开篇就建立下面的统一分类。

| 抽象层次 | 核心问题 | 代表技术 |
|---|---|---|
| 计算粒度 Computational Granularity | 一次运算处理多少数据？ | Scalar、Vector、Matrix、Tensor |
| 并行执行模型 Execution Model | 谁控制多个计算任务的执行？ | SIMD、SIMT、MIMD |
| 计算组织方式 Compute Organization | 计算单元在物理上怎样组织？ | Vector Unit、PE Array、Systolic Array |
| 数据流 Dataflow | 数据在计算过程中怎样移动和复用？ | WS、OS、IS、RS |
| 调度机制 Scheduling | 由谁确定计算和搬运的时序？ | Dynamic、Static、Data-driven |
| 架构实现 Architecture | 上述机制怎样组合为实际芯片？ | GPU、TPU、Groq、Cerebras、CIM |

举一个非常典型的例子。

NVIDIA GPU 可以同时具备：

- SIMT 线程执行模型。
- SIMD 式的底层多通道执行。
- Tensor Core 矩阵计算单元。
- 层次化的矩阵分块。
- 局部 Output Stationary 数据复用。
- 硬件动态线程调度。

Google TPU 同样包含标量单元、向量单元和由脉动阵列组成的矩阵计算单元。[docs.cloud.google.com](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm?hl=en\&utm_source=chatgpt.com)

因此，不能简单地形成以下分类：

> CPU 是 SIMD，GPU 是 SIMT，TPU 是 Systolic，其他 NPU 是 Dataflow。

这样的分类会给读者形成错误的体系结构认知。

---

# 二、建议重新构建 5.3 的技术主线

我建议用三个最基本的问题贯穿本节。

**第一，计算怎样并行展开？**

从 Scalar、Vector、SIMD、SIMT 到矩阵计算。

**第二，计算任务怎样分配到硬件上？**

从时间复用、空间展开，到 PE Array、Systolic Array 和 Spatial Architecture。

**第三，数据怎样组织与流动？**

从寄存器和共享存储，到 Weight Stationary、Output Stationary、Streaming 和 Dataflow Architecture。

三者最后汇合到不同的芯片架构实现。

```mermaid
flowchart TD
    A["大模型计算图"] --> B["算子与张量循环"]
    B --> C["并行执行模型"]
    B --> D["计算单元组织"]
    B --> E["数据移动与复用"]

    C --> C1["SIMD / SIMT / MIMD"]
    D --> D1["Vector / Matrix / PE Array"]
    E --> E1["WS / OS / IS / RS"]

    C1 --> F["控制与调度机制"]
    D1 --> F
    E1 --> F

    F --> G["GPU"]
    F --> H["TPU / NPU"]
    F --> I["Streaming / Spatial"]
    F --> J["存算一体"]
```

这个抽象关系应该成为 5.3 的第一张总览图，后文所有技术都能够在这张图中定位。

---

# 三、重新建议的完整目录

我建议对上一稿进行较大调整，保留之前有价值的仿真和计算公式，将计算架构原理提前。

## 5.3 并行计算与数据流

### 5.3.1 并行计算的基本原理

- 标量、向量与矩阵计算
- 时间复用与空间并行

### 5.3.2 SIMD 与 SIMT 并行计算

- SIMD 与向量计算
- SIMT 与线程并行
- 从线程并行到矩阵计算

### 5.3.3 空间计算与脉动阵列

- PE Array 与空间映射
- Systolic Array 与数据传播
- 阵列形状与计算效率

### 5.3.4 数据流与数据复用

- 循环映射与数据驻留
- Weight、Output、Input 与 Row Stationary
- 多级存储与数据搬运

### 5.3.5 并行计算架构与调度机制

- 指令驱动与数据驱动
- 动态调度与静态调度
- 典型 AI 计算架构对比

### 5.3.6 大模型结构与架构适配

- Dense、MoE 与矩阵形状
- Attention、Diffusion 与多模态计算

### 5.3.7 总结与思考

这次建议增加到六个正文小节，原因是你现在希望讲清楚的内容已经覆盖了并行执行模型、空间计算架构和数据流架构三个重要领域。

---

# 四、5.3.1 并行计算的基本原理

这一节需要从最基本的计算抽象切入。

## 1. 标量、向量与矩阵计算

建议使用同一个数学表达式。

\[
Y=AX+B
\]

从单个元素开始，逐步扩展到向量、矩阵。

| 计算方式 | 数学表达 | 典型硬件 |
|---|---|---|
| Scalar | \(y=ax+b\) | Scalar ALU |
| Vector | \(\mathbf y=a\mathbf x+\mathbf b\) | Vector Unit |
| Matrix | \(Y=AX+B\) | Matrix Unit |
| Tensor | 多维张量运算与收缩 | Tensor Accelerator |

### 建议绘制第一组核心图

以 16 次独立乘加运算为例，展示不同计算组织。

| 方案 | MAC 数量 | 理想计算周期 | 硬件组织 |
|---|---:|---:|---|
| 标量 | 1 | 16 | 单个计算单元 |
| 向量 | 4 | 4 | 四个 Lane |
| 空间展开 | 16 | 1 | 16 个并行计算单元 |

这里暂时忽略数据搬运和控制开销。

图片需要展示两个变化：

- 物理计算单元数量增加。
- 时间维度上的计算逐渐向空间维度展开。

## 2. 时间复用与空间并行

这才是整个并行架构背后的重要原理。

假设完成 \(N\) 次独立计算，使用 \(P\) 个计算单元。

理想情况下：

\[
T_{\text{ideal}}=\left\lceil\frac{N}{P}\right\rceil
\]

但是随着计算单元增加，需要同时解决：

- 指令怎样分发？
- 数据怎样提供？
- 运算结果怎样收集？
- 计算依赖怎样处理？
- 哪些硬件资源允许复用？

由此引出两种基本思想。

| 维度 | Temporal Computing | Spatial Computing |
|---|---|---|
| 基本思想 | 在时间上重复使用计算资源 | 在空间上展开计算 |
| 计算组织 | 多个操作依次经过计算单元 | 操作映射到不同物理单元 |
| 中间结果 | 寄存器或存储层次 | 局部寄存器及互联网络 |
| 控制方式 | 指令序列较常见 | 静态映射或数据驱动较常见 |
| 主要代价 | 指令与重复访问开销 | 面积、互联及映射复杂度 |

实际芯片通常混合这两种方式。

这个理论基础建立以后，后面的 GPU、TPU、数据流加速器都会比较容易理解。

---

# 五、5.3.2 SIMD 与 SIMT 并行计算

这一节应该成为全文重点之一。我建议用全文约 20% 的篇幅来讲解。

## 1. SIMD 与向量计算

SIMD，Single Instruction Multiple Data。

核心思想是用一条指令对多个数据元素执行相同操作。

例如：

```c
for (int i = 0; i < 8; i++) {
    C[i] = A[i] + B[i];
}
```

在一个具有 8 个 Lane 的向量计算单元上，可以抽象为：

```text
VLOAD  V0, A
VLOAD  V1, B
VADD   V2, V0, V1
VSTORE C, V2
```

这里需要讲解：

- Vector Register。
- Vector Length。
- Lane。
- Vector Instruction。
- Masked Execution。
- Gather / Scatter。
- 固定长度与可伸缩向量。

业界案例建议覆盖：

- Intel AVX-512。
- Arm NEON。
- Arm SVE。
- RISC-V Vector。

这里不需要展开具体指令编码。

## 2. SIMT 与线程并行

SIMT，Single Instruction Multiple Threads。

同样的向量加法，在 GPU 上通常写成：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i < N) {
    C[i] = A[i] + B[i];
}
```

程序员描述单个线程需要执行的计算，硬件负责将多个线程组成执行组。

在 CUDA 的 SIMT 模型中，每个线程拥有自己的逻辑状态和控制流，多个线程通常组成 Warp 共同执行指令。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html?utm_source=chatgpt.com)

### SIMD 与 SIMT 的核心区别

建议将下面这张表作为全篇重点表格。

| 对比维度 | SIMD | SIMT |
|---|---|---|
| 编程抽象 | 向量 | 线程 |
| 计算表达 | 一次操作多个数据元素 | 描述单个线程的操作 |
| 指令操作对象 | 向量寄存器 | 一组线程的寄存器状态 |
| 控制流 | 向量指令控制流 | 每个逻辑线程可具有独立控制流 |
| 分支处理 | Mask、Predication | 活跃线程掩码、分支与重新汇合 |
| 数据索引 | 向量元素位置 | Thread ID |
| 并行宽度 | 指令集及向量配置决定 | 线程组和硬件实现决定 |
| 延迟隐藏 | 流水线、指令并行等 | 多线程组调度等 |
| 典型实现 | AVX、NEON、SVE、RVV | NVIDIA CUDA GPU |

最重要的一句话建议直接写进正文：

> SIMD 将并行性表达为一条指令操作多个数据元素，SIMT 将并行性表达为多个逻辑线程执行同一段程序。底层硬件可以采用相似的多通道计算结构，但两者向程序提供的执行抽象不同。

### 必须增加一张结构图

建议绘制左右对照图，包含以下硬件结构。

| SIMD | SIMT |
|---|---|
| Instruction Fetch | Warp Scheduler |
| Instruction Decode | Warp Instruction |
| Vector Register File | Per-thread Register State |
| Vector Mask | Active Mask |
| Lane 0～7 | Thread 0～7 |
| Vector Writeback | Thread Register Writeback |

不要只用八个并列方块表示两者，否则读者仍然看不出区别。

真正需要画清楚的是控制信息、寄存器状态以及执行掩码的来源。

---

## 3. 仿真实验一：SIMD 与 SIMT 的分支执行

建议将这个实验加入上一稿，优先级甚至高于原有的阵列形状实验。

考虑以下程序：

```cpp
if (x[i] > 0) {
    y[i] = x[i] * 2;
} else {
    y[i] = x[i] / 2;
}
```

假设有 8 个执行通道。

| 线程 | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
|---|---|---|---|---|---|---|---|---|
| 条件 | T | T | F | T | F | F | T | F |
| 执行乘法 | ● | ● |  | ● |  |  | ● |  |
| 执行除法 |  |  | ● |  | ● | ● |  | ● |

建议提供三个可视化结果。

- 无分支情况下的执行时间轴。
- 分支发生后的活跃 Lane 热力图。
- 分支概率与有效执行效率曲线。

假设每个线程独立选择第一条路径的概率为 \(p\)，线程组宽度为 \(W\)，两条分支路径执行代价相同。

发生分支分化的概率为：

\[
P_{\text{diverge}}
=1-p^W-(1-p)^W
\]

在简化的串行分支执行模型下，大量线程组的平均有效执行效率可以表示为：

\[
U=\frac{1}{1+P_{\text{diverge}}}
\]

建议扫描：

- \(W=4\)
- \(W=8\)
- \(W=16\)
- \(W=32\)
- \(W=64\)

横轴为分支概率，纵轴为有效执行效率。

这里还需要提醒读者，SIMD 的 Mask 执行同样可能出现通道空闲，不能由该实验得出 SIMT 一定比 SIMD 效率低的结论。

### 4. 从线程并行到矩阵计算

这一部分必须补充，否则读者容易将现代 GPU 的计算全部理解为线程级标量运算。

建议讲解：

\[
D=AB+C
\]

Tensor Core 提供矩阵乘累加操作，多个线程共同负责输入矩阵片段和结果。

例如 CUDA WMMA 接口中的矩阵运算需要整个 Warp 的线程协同完成。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html?utm_source=chatgpt.com)

这就形成了现代 GPU 的多级计算组织。

```mermaid
flowchart TD
    A["CUDA Kernel"] --> B["Thread Block"]
    B --> C["Warp"]
    C --> D["普通算术指令"]
    C --> E["矩阵协作指令"]
    D --> F["标量与向量执行通道"]
    E --> G["Tensor Core"]
    G --> H["矩阵乘加阵列"]
```

建议引用 [NVIDIA CUTLASS 的层次化 GEMM 原图](https://docs.nvidia.com/cutlass/4.2.1/media/docs/cpp/efficient_gemm.html)。

到这里，读者应该能够回答为什么 SIMT 与 Tensor Core 可以同时存在。

---

# 六、5.3.3 空间计算与脉动阵列

这个小节重点讲 TPU 背后的计算原理。

## 1. PE Array 与空间映射

首先讲清楚 GPU 式线程执行与脉动阵列的一个重要区别。

在通用线程并行计算中，程序主要描述每个线程应该执行哪些操作。

在脉动阵列中，还需要明确：

- 哪个 PE 负责哪个结果？
- 数据从哪个方向进入？
- 数据在哪个周期到达？
- 局部结果保存在什么地方？
- 相邻 PE 怎样交换数据？

例如：

\[
C_{ij}=\sum_k A_{ik}B_{kj}
\]

可以将 \(i,j\) 映射到物理 PE 坐标。

\[
PE(i,j)\longrightarrow C_{ij}
\]

将 \(k\) 映射到时间维度。

\[
t=i+j+k
\]

这就是空间映射与时间调度的结合。

## 2. Systolic Array 与数据传播

建议继续保留上一稿生成的逐周期仿真。



但是写作重点需要调整。

上一稿主要用这张图解释阵列利用率，现在应该进一步解释：

**脉动阵列为什么能够减少对集中式寄存器和存储端口的访问需求？**

因为一个数据经过一个 PE 完成计算后，可以继续转发给相邻 PE，实现局部数据复用。

在理想的 \(P\times Q\) Output Stationary 阵列中，达到稳态后，每周期完成：

\[
PQ\ \mathrm{MAC}
\]

阵列边界每周期需要输入：

\[
P+Q
\]

个操作数元素。

对于 \(128\times128\) 阵列：

- 每周期最多执行 16384 次 MAC。
- 两侧边界每周期注入 256 个输入元素。
- 输入元素平均参与 128 次乘法操作数使用。

这直接体现了脉动阵列的核心价值。

当然，阵列内部仍然存在大量数据传递和寄存器访问。

## 3. GPU 与 TPU 的矩阵计算对比

建议重点增加下表。

| 维度 | GPU 线程与矩阵计算 | TPU 式脉动矩阵计算 |
|---|---|---|
| 编程抽象 | 线程、线程组、矩阵指令 | 张量算子与编译映射 |
| 主要组织方式 | 多个可调度线程组 | 规则二维计算阵列 |
| 计算分配 | 线程组协作计算矩阵块 | 矩阵维度映射到 PE |
| 数据复用 | 寄存器、共享存储及矩阵硬件 | 局部传播与阵列内驻留 |
| 延迟隐藏 | 多线程组与异步流水 | 流水执行与计算搬运重叠 |
| 灵活性来源 | 可编程线程与多类计算指令 | 编译器、向量单元及矩阵单元 |
| 常见效率损失 | 分支、资源占用、访存等待 | 填充、排空、形状不匹配 |

这张表对比的是两种典型执行路径，不能泛化为所有 GPU 和 TPU 产品内部的完整结构。

### 仿真实验二：阵列形状与归约长度

继续使用上一稿已经生成的图。



重点解释以下两个公式：

\[
U_{\mathrm{space}}=
\frac{MN}
{\lceil M/P\rceil P\lceil N/Q\rceil Q}
\]

\[
U_{\mathrm{time}}=
\frac{K}{K+P+Q-2}
\]

最终回答为什么增加乘加单元数量，实际吞吐可能无法同步增长。

---

# 七、5.3.4 数据流与数据复用

这里建议保留上一稿的大部分内容，但增加一个非常重要的抽象。

**数据流本质上是计算循环在时间、空间和存储层级上的映射方式。**

对于：

\[
C_{mn}=\sum_k A_{mk}B_{kn}
\]

存在三类循环维度。

| 数据流 | 空间维度 | 时间维度 | 驻留对象 |
|---|---|---|---|
| Output Stationary | M、N | K | 输出部分和 |
| Weight Stationary | K、N | M | 权重 |
| Input Stationary | M、K | N | 输入激活 |

这意味着相同的矩阵乘可以通过不同循环映射，形成完全不同的数据流。

## 建议增加一个统一的三维计算空间图

使用三维坐标轴表示：

\[
(m,n,k)
\]

每一个点代表一次 MAC。

\[
C_{mn}\mathrel{+}=A_{mk}B_{kn}
\]

然后分别沿三个方向投影。

- 沿 K 方向累加，形成 OS。
- 固定 K、N，沿 M 方向复用，形成 WS。
- 固定 M、K，沿 N 方向复用，形成 IS。

**这张图比单独介绍三种数据流更重要。**

因为读者可以从统一的数学表达式推导不同的数据驻留方式。

接下来引入：

- Unicast。
- Broadcast。
- Multicast。
- Reduction。
- Neighbor-to-Neighbor。
- Local Buffer。
- Global Buffer。

不同数据流还需要不同的互联能力。

## 仿真实验三：驻留方式与数据搬运

继续保留已有的容量扫描。



但建议正式写作时，将实验扩展成三个维度：

| 仿真变量 | 可视化结果 |
|---|---|
| 不同驻留方式 | 输入、权重、部分和的搬运量堆叠图 |
| 不同 SRAM 容量 | 数据搬运量下降曲线 |
| 不同矩阵形状 | WS、IS、OS 的适用区域热力图 |

现有示例图只验证了分组复用与容量的关系，尚不能证明三种数据流的优劣。后续适合使用 [SCALE-Sim](https://github.com/scalesim-project/SCALE-Sim) 或同类架构模拟器补充。

---

# 八、5.3.5 并行计算架构与调度机制

**这是上一稿最缺失的一节，也是本次最重要的补充。**

前面介绍完 SIMD、SIMT、Systolic Array 和数据驻留以后，仍然需要回答一个问题。

为什么业界还有这么多不同于 GPU 和 TPU 的计算架构？

建议从控制机制展开。

## 1. 指令驱动与数据驱动

考虑一个简单的计算图。

\[
X=A+B
\]

\[
Y=C\times D
\]

\[
Z=X\times Y
\]

```mermaid
flowchart TD
    A["A"] --> X["加法 X"]
    B["B"] --> X
    C["C"] --> Y["乘法 Y"]
    D["D"] --> Y
    X --> Z["乘法 Z"]
    Y --> Z
```

对于同一个计算图，可以通过不同机制决定何时执行。

| 机制 | 基本思想 | 执行条件 |
|---|---|---|
| Instruction-driven | 按指令流组织计算 | 指令被取出并满足发射条件 |
| Data-driven | 按数据依赖组织计算 | 所需输入数据和资源就绪 |
| Static Scheduling | 编译阶段确定执行时间 | 到达预先安排的执行时刻 |
| Dynamic Scheduling | 运行时选择可执行任务 | 硬件判断任务和资源就绪 |

需要注意，前两者主要描述计算触发方式，后两者主要描述调度决策发生的时间，两组概念可以组合使用。

这里还需要明确区分 Dataflow 的两种含义。

| 术语 | 含义 |
|---|---|
| Dataflow Mapping | 张量数据在计算阵列和存储层级之间怎样映射 |
| Dataflow Architecture | 计算图中的操作怎样依据数据依赖组织和触发 |

例如，Weight Stationary 是一种数据映射策略，它本身并不能说明芯片采用了数据驱动执行架构。

## 2. 业界不同计算架构的设计思想

我建议在这一节选择以下六种代表性架构。

| 架构 | 代表性案例 | 重点讲解的机制 |
|---|---|---|
| Vector Architecture | AVX、SVE、RVV | 向量指令与 Lane |
| SIMT Architecture | NVIDIA GPU | 线程组和动态调度 |
| Systolic Architecture | Google TPU | 局部数据传播 |
| Reconfigurable Spatial Architecture | Eyeriss、MAERI | 可配置映射与数据复用 |
| Tensor Streaming Architecture | Groq TSP | 静态调度与功能单元之间的数据流 |
| Distributed Spatial Architecture | Cerebras WSE | 分布式局部存储和大规模空间计算 |

另外，可以在最后增加一个过渡案例，介绍后摩智能等存算一体架构重点试图解决的存储与计算距离问题，具体实现放到 5.7～5.9。

### 案例 A：NVIDIA GPU

关注：

- 多线程并行。
- Warp Scheduling。
- Tensor Core。
- 多层存储体系。
- 通过可调度任务隐藏延迟。

本节只讲机制，5.4、5.5 再深入实际硬件。

### 案例 B：Google TPU

关注：

- 数据规则传播。
- 二维矩阵计算。
- 计算阵列内部复用。
- 编译器与矩阵计算映射。
- 向量、标量与矩阵单元协作。

### 案例 C：Groq Tensor Streaming Processor

这一案例我非常建议加入。

因为它能够帮助读者理解，AI 芯片还可以将执行时序和数据移动尽可能提前到编译阶段确定。

Groq 的 ISCA 2020 论文介绍了将传统处理器中的功能部件重新组织为不同功能切片的架构，每个切片内部又可以采用 SIMD 执行方式。[groq.com](https://groq.com/wp-content/uploads/2024/02/2020-Isca.pdf?utm_source=chatgpt.com#page=3)

[Groq ISCA 2020 原论文](https://groq.com/wp-content/uploads/2024/02/2020-Isca.pdf)

建议重点引用 Figure 1。

这张图非常适合用来说明：

- 传统计算核心的组织方式。
- 功能单元重新排列后的结构。
- 数据在不同功能单元之间的流动。
- 静态调度对控制逻辑的影响。

### 案例 D：Eyeriss 与可重构空间架构

重点关注：

- 不同层的形状变化。
- 不同数据流的映射需求。
- Multicast 网络。
- 部分和归约网络。
- 局部存储复用。

建议引用 [Eyeriss 原论文](https://www.cs.cmu.edu/~15740-f20/papers/isca16-chen-eyeriss.pdf)。

### 案例 E：Cerebras

作为分布式空间计算的案例，建议关注：

- 大规模计算核心阵列。
- 分布式片上存储。
- 局部通信与计算映射。
- 模型计算图的空间划分。

这一部分建议控制在两三段加一张实际产品架构图，具体配置与产品数据在正文阶段按照对应型号的公开资料核实。

---

# 九、建议增加一张全文最重要的架构对比图

我认为这一张图应该成为 5.3 的标志性图片，甚至可以放在章节开头，在 5.3.5 再重新回顾。

## 同一个计算图在五种架构上的执行方式

统一使用：

\[
Y=\operatorname{GELU}(XW+B)
\]

然后画出五种硬件映射。

| 子图 | 架构 | 图片需要突出什么 |
|---|---|---|
| (a) | SIMD | 一条指令控制多个向量 Lane |
| (b) | SIMT GPU | 多个线程组分配给执行单元 |
| (c) | TPU Systolic | 输入沿二维阵列逐周期传播 |
| (d) | Spatial Dataflow | 不同计算节点映射到不同 PE |
| (e) | Streaming Processor | 矩阵、向量和存储单元形成数据流 |

所有子图必须保持相同的：

- 输入张量。
- 权重张量。
- 输出张量。
- 计算图。
- 颜色定义。
- 数据箭头含义。

只改变硬件组织、控制方式以及数据移动路径。

这张图能够解决目前大纲中最关键的问题，让读者看到相同的模型计算为什么能够映射到差异如此大的芯片架构上。

---

# 十、5.3.6 大模型结构与架构适配

上一稿的 Dense、MoE、FlashAttention 和 DiT 案例建议完整保留。

但是需要将落脚点进一步转向架构选择。





建议增加下面的分析框架。

| 模型负载 | 计算特征 | 对计算架构提出的要求 |
|---|---|---|
| Dense 训练 | 大规模规则 GEMM | 高密度矩阵计算与长归约 |
| Dense Decode | 小 M、大权重 | 权重带宽与小矩阵效率 |
| MoE | 大量不规则 GEMM | 灵活分块、调度、互联 |
| FlashAttention | 矩阵乘、归约和非线性交替 | 矩阵与向量单元协作 |
| 视频 DiT | 长序列、多步重复计算 | 大矩阵计算与局部复用 |
| Diffusion | 多次网络迭代 | 稳定的流水执行 |
| 语音生成 | 流式短块 | 低延迟和状态驻留 |
| 世界模型 | 状态依赖与多步展开 | 灵活调度与局部并行 |
| Agent 推理 | 动态序列和不规则请求 | 动态任务调度与资源利用 |

这样读者能够进一步理解，为什么同一种架构很难在所有大模型场景中取得最优效率。

---

# 十一、重新整理后的仿真实验规划

建议控制为 **5 组核心仿真**，其中四组可以复用上一稿。

| 实验 | 解决什么问题 | 可视化形式 | 状态 |
|---|---|---|---|
| 1. SIMD 与 SIMT 分支执行 | 控制流怎样影响并行效率？ | Lane 热力图、执行时间轴、分支概率曲线 | 新增 |
| 2. 脉动阵列执行 | 数据怎样在 PE 之间传播？ | 逐周期动画、活跃 PE 曲线 | 已有基础 |
| 3. 阵列形状与利用率 | 相同 MAC 数为什么效率不同？ | 多曲线、二维热力图 | 已有基础 |
| 4. 数据驻留与容量 | 数据复用能够节省多少搬运？ | 堆叠图、容量曲线、数据流对照图 | 建议扩展 |
| 5. 模型结构与计算映射 | Dense 变成 MoE 后发生什么变化？ | 模型结构图、专家分布、尾块曲线 | 已有基础 |

除此之外，建议增加两个交互式结构演示，不单独计为实验。

- SIMD、SIMT、Systolic、Streaming 的统一执行结构对照。
- WS、OS、IS 的时间与空间循环映射切换。

这样可以控制技术文章的实验数量，同时满足图文并茂、原理明确的要求。

---

# 十二、最终建议修改的大纲范围

我建议将原来的 `reference.md` 大纲范围更新为下面这一版。

> **大纲范围**　并行计算基础：Scalar、Vector、Matrix、Tensor、MAC、FMA、时间复用与空间并行；并行执行模型：SIMD、SIMT、MIMD、Vector Lane、Thread、Warp、Mask、Branch Divergence；矩阵计算与空间架构：Matrix Unit、Tensor Core、PE Array、Systolic Array、阵列映射与计算效率；数据流与数据复用：Weight Stationary、Output Stationary、Input Stationary、Row Stationary、Tiling、Partial Sum、Multicast、Reduction；架构与调度机制：Instruction-driven、Data-driven、Dynamic Scheduling、Static Scheduling、Spatial Architecture、Streaming Architecture；典型计算架构：GPU、TPU、Groq、Cerebras、可重构数据流加速器；大模型计算映射：Dense、MoE、Attention、Diffusion、多模态与世界模型。

---

**最后，我建议你把这一节的写作目标确定为三个层次。**

| 层次 | 读者学习完应该具备的能力 |
|---|---|
| 第一层：理解并行 | 能说清楚 SIMD、SIMT、空间并行之间的区别与联系 |
| 第二层：理解架构 | 能解释 GPU、TPU、Streaming Processor 为什么采用不同的计算组织 |
| 第三层：理解系统 | 能根据一个大模型的计算图、张量形状和数据依赖，初步分析其适合的计算架构 |

上一稿主要覆盖了第三层中的部分定量分析。

**这一稿则应该将第一层、第二层真正建立起来。** 这样，到了 5.4 GPU 微架构、5.6 NPU 架构以及 5.7～5.9 存算一体时，读者已经掌握了一套统一的架构分析方法，可以自行判断不同芯片设计的出发点和取舍。