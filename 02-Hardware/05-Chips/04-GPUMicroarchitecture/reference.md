<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.4 GPU 微架构

**大纲范围**　SM、Warp、Warp Scheduler、Register File、CUDA Core、Tensor Core；Shared Memory/L1、Tensor Memory、Load/Store、TMA；Instruction Pipeline、Occupancy 与异步执行

## 1. 技术覆盖度不错，但组织方式需要调整

| 评价维度 | 评分 | 主要问题 |
|---|---:|---|
| 技术范围 | 8.5 | GPU 主要计算、存储部件已经覆盖 |
| 技术原理 | 7 | 缺少指令执行、数据依赖和资源竞争的完整解释 |
| 架构先进性 | 6.5 | TMA、Tensor Memory、异步执行仅出现在范围中 |
| 大模型结合 | 7 | 有 Dense、MoE 和 Attention，缺少完整映射过程 |
| 图形与可视化 | 6 | 已有传统 SIMT 图，现代 GPU 微架构图不足 |
| 仿真实验 | 5.5 | 有观察目标，尚未形成实验变量与曲线设计 |
| 参考资料 | 7 | 官方手册较多，原始架构图、论文和工程实现偏少 |

原稿中有几个具体问题。

### （1）Tensor Core 与 Occupancy 放在一起不够合理

Tensor Core 解决矩阵计算的执行问题，Occupancy 描述 SM 上的 Warp 驻留情况。两者之间存在联系，但没有直接的单调关系。

读者需要理解以下现象。

- 为什么 Occupancy 达到 100%，Tensor Core 依然可能空闲？
- 为什么增加寄存器使用量，反而可能提高计算性能？
- 为什么增加 Shared Memory，可能降低 Occupancy，却提高 GEMM 吞吐？
- 为什么同一块 GPU 上，小专家矩阵很难达到大矩阵的计算效率？

建议把 Occupancy 放回 SM 调度和资源管理部分，把 Tensor Core 与矩阵指令、数据供给和异步流水线放在一起。

### （2）现代 GPU 最重要的架构变化没有展开

当前大纲已经列出了 TMA 和 Tensor Memory，但没有对应的三级目录。

我认为这部分应该成为 5.4 的技术重点。

| 架构 | 重点机制 | 需要解释的架构变化 |
|---|---|---|
| Volta | Tensor Core、Independent Thread Scheduling | 矩阵计算与线程调度 |
| Ampere | `mma.sync`、`cp.async` | 计算与数据搬运重叠 |
| Hopper | TMA、WGMMA、Warp Specialization | 生产者与消费者分工 |
| Blackwell SM100 | `tcgen05`、TMEM、2-CTA MMA | 矩阵计算与累加状态的组织变化 |

尤其需要讲清楚 TMA 与 TMEM 的区别，以及 Blackwell 为什么引入专门用于矩阵运算的 Tensor Memory。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/?utm_source=chatgpt.com)

### （3）Memory Controller 和 Bank Conflict 不应该作为同一层次展开

建议弱化 Memory Controller 在本节的篇幅，重点讲清楚三种不同机制。

- Global Memory 的访存合并。
- Shared Memory 的 Bank Conflict。
- Register、Shared Memory 和 L2 的数据复用。

HBM 通道、DRAM Bank、控制器调度与物理地址映射，可以留给后面的存储体系章节。

### （4）缺少从模型到微架构的完整过程

当前大纲涉及不少硬件名词，但读者仍然可能不知道一个 Transformer 层究竟怎样在 GPU 上运行。

建议全文始终围绕下面这条关系展开。

```mermaid
flowchart TD
    A["模型结构<br>Dense / MoE / DiT / Attention"] --> B["算子与张量形状<br>GEMM / Softmax / Reduction"]
    B --> C["计算分块<br>Grid / CTA / Warp"]
    C --> D["SM 调度与资源分配"]
    D --> E["矩阵计算<br>Tensor Core"]
    D --> F["普通算术与归约"]
    D --> G["数据搬运<br>LD/ST / TMA"]
    G --> H["寄存器 / SMEM / TMEM"]
    H --> E
    H --> F
    E --> I["流水线与实际吞吐"]
    F --> I
```

这条技术主线能够把 5.1 的工作负载、5.2 的数值格式、5.3 的并行范式自然串联起来。

---

# 二、建议采用的完整章节目录

# 5.4 GPU 微架构

**大纲范围**　GPU 执行模型与 SM 微架构；Thread Block、Warp、Warp Scheduler、Register File；CUDA Core、Tensor Core 与矩阵指令；Shared Memory、L1/L2、Tensor Memory；Load/Store、TMA、访存合并与 Bank Conflict；Occupancy、Instruction Pipeline、Warp Specialization 与异步执行。

| 二级目录 | 三级目录 | 解决什么问题 | 建议篇幅 |
|---|---|---|---:|
| **5.4.1 从模型算子到 SM** | Dense、MoE 与输出分块 | 大模型算子怎样分配到 GPU | 25% |
| | CTA 驻留、Warp 调度与指令发射 | SM 为什么能够隐藏执行延迟 | |
| **5.4.2 数据进入 SM 的路径** | 从全局加载到共享内存复用 | 数据怎样进入计算单元 | 20% |
| | 访存合并与 Bank Conflict | 相同数据量为什么产生不同访问开销 | |
| **5.4.3 Tensor Core 与异步流水线** | 从矩阵指令到累加器 | Tensor Core 怎样完成矩阵乘法 | 35% |
| | TMA、生产者与消费者 | 计算与搬运怎样并行执行 | |
| **5.4.4 从 Attention 执行图到性能诊断** | Attention 融合与非矩阵计算 | 模型计算图怎样适配 GPU | 20% |
| | 同样的低吞吐采用不同的验证方法 | 怎样定位微架构瓶颈 | |

我建议把 **5.4.3 作为全文重点**，这一部分也是传统 GPU 教材和面向大模型系统的 GPU 教材最值得拉开差异的地方。

---

# 三、各小节详细规划与写作建议

## 5.4.1 从模型算子到 SM

### 1. Dense、MoE 与输出分块

建议直接从一个大模型计算问题开篇，暂时不介绍 GPU 的发展历史。

例如，考虑一个线性层。

\[
Y=XW
\]

其中：

\[
X\in\mathbb{R}^{M\times K},\quad
W\in\mathbb{R}^{K\times N}
\]

分别讨论不同模型中的 \(M\) 到底代表什么。

| 工作负载 | M 的含义 | 微架构关注点 |
|---|---|---|
| Dense 预训练 | 批次内参与投影的 Token 数 | 大规模矩阵分块 |
| Dense Decode | 当前参与解码的 Token 数 | 并行度与权重读取 |
| MoE | 单个专家接收的 Token 数 | 小矩阵与负载不均 |
| 视频 DiT | 时空 Patch 数 | 大矩阵与多次迭代 |
| 语音生成 | 音频帧或潜变量序列长度 | 变长输入与 Padding |
| 世界模型 | 时空状态序列长度 | 状态复用与执行并行度 |

然后引入 GPU 的 Grid、Thread Block、Warp 和 Thread。

**建议保留你原来引用的 ZOMI 酱 AISystem 资料。**

- [SIMD & SIMT 与芯片架构](https://github.com/Infrasys-AI/AISystem/blob/0eb42d19cf69f6870588d561e33b1588a632517d/02Hardware/07Thought/02SIMTSIMD.md)
- `02SIMT_SIMD09.png` 用于解释线程编号。
- `02SIMT_SIMD06.png` 用于解释经典 SIMT 指令前端。

如果 5.3 已经完整介绍过线程编号，5.4 直接引用前文即可。

#### 融合仿真 A：Dense 与 MoE 的计算分块变化

固定 256 行有效输入，比较 Dense 矩阵和四个独立专家矩阵。

routing.png

假设每个计算分块包含 64 行。

Dense 需要：

\[
N_{\text{tile}}=\left\lceil\frac{256}{64}\right\rceil=4
\]

MoE 路由后分别得到 129、63、48、16 行。

\[
N_{\text{tile}}=
\sum_e\left\lceil\frac{M_e}{64}\right\rceil=6
\]

分块有效行占比下降至：

\[
\eta_{\text{tile}}=\frac{256}{384}=66.7\%
\]

这里就可以引出一个非常重要的结论。

**模型的有效计算量相同，硬件分块产生的实际执行工作仍然可能不同。**

进一步扫描矩阵形状，观察 Tile Quantization 和 Wave Quantization。

tiles.png

这张图建议重点解释锯齿产生的原因。

在教学模型中，假设 132 个 SM，每个 SM 同时处理一个等时 CTA。当 \(M\) 从 256 增加到 257，固定 \(B_M=64\) 时，CTA 数量从 128 增加到 160，需要额外一波执行。

推荐同时引用 NVIDIA 原始实测图。

- [NVIDIA Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
  - Figure 6：矩阵分块边界。
  - Figure 7：Tile Quantization 性能曲线。
  - Figure 8：Wave Quantization 性能曲线。

这三张原图非常适合与上述教学仿真结合。[NVIDIA Docs](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html?utm_source=chatgpt.com)

### 2. CTA 驻留、Warp 调度与指令发射

这一小节建议采用从全芯片不断放大的讲解方式。

**第一张图：GPU 全芯片架构。**

**第二张图：单个 SM 微架构。**

优先引用 [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)。

| 原始图片 | 建议讲解内容 |
|---|---|
| Figure 3：GH100 GPU | GPC、TPC、SM、L2、HBM |
| Figure 4：GH100 SM | Warp Scheduler、Register File、CUDA Core、Tensor Core、LD/ST |

注意区分完整 GH100 的 144 个 SM 与 H100 SXM5 实际启用的 132 个 SM。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/?utm_source=chatgpt.com)

接下来讲解三种 Warp 状态。

- Active Warp，已经驻留。
- Eligible Warp，满足发射条件。
- Issued Warp，当前被选择执行。

建议增加一张 Warp 调度时序图，用不同颜色展示计算、等待数据、等待屏障和就绪未发射。

在此基础上推导 Occupancy。

\[
B_{\text{resident}}=
\min\left(
B_{\max},
\left\lfloor\frac{W_{\max}}{W_{\text{CTA}}}\right\rfloor,
\left\lfloor\frac{R_{\text{SM}}}{R_{\text{CTA}}}\right\rfloor,
\left\lfloor\frac{S_{\text{SM}}}{S_{\text{CTA}}}\right\rfloor
\right)
\]

\[
Occupancy=
\frac{B_{\text{resident}}W_{\text{CTA}}}{W_{\max}}
\]

实际计算还需要考虑寄存器和共享内存的分配粒度。

建议补充一张二维热力图，横轴表示每线程寄存器数量，纵轴表示每 CTA 的 Shared Memory，颜色表示理论 Occupancy。

通过这张图解释资源分配导致的阶梯式下降。

---

## 5.4.2 数据进入 SM 的路径

### 1. 从全局加载到共享内存复用

这一节最大的风险是写成存储层次介绍，列出容量、延迟和带宽后就结束。

建议围绕一次 GEMM 的数据移动过程展开。

| 存储部件 | 在 GEMM 中保存什么 | 主要约束 |
|---|---|---|
| HBM | 完整权重与激活 | 外部带宽和容量 |
| L2 Cache | 跨线程块可能复用的数据 | 命中率与容量 |
| L1 Cache | 局部访问的数据 | 访问模式与缓存策略 |
| Shared Memory | 当前及后续计算分块 | 容量与 Bank Conflict |
| Register File | 线程操作数、中间状态 | 寄存器压力 |
| Tensor Memory | Blackwell 矩阵累加等状态 | 专用存储分配 |

建议画两张配套的数据流图。

**图 A：普通加载路径。** 展示数据通过普通加载指令进入寄存器，再写入 Shared Memory。

**图 B：异步搬运路径。** 展示 `cp.async` 或 TMA 搬运数据，减少中间寄存器参与。

两张图使用完全相同的 SM 底图，只改变数据流向，读者才能直观看出架构优化在哪里。

### 2. 访存合并与 Bank Conflict

这部分非常适合仿真，数学简单，视觉效果也好。

#### 融合仿真 B：线程访问步长与存储冲突

假设一个 Warp 的 32 个线程分别读取 FP32 数据。

\[
Address_i=Base+4is
\]

其中 \(s\) 表示线程间访问步长。

对应 Shared Memory 的 Bank 编号为：

\[
Bank_i=(is)\bmod 32
\]

stride.png

这张图可以直接用于解释矩阵转置中的 Padding 优化。

| 步长 | 全局加载覆盖的 32 B 扇区 | Shared Memory 冲突度 |
|---:|---:|---:|
| 1 | 4 | 1 |
| 2 | 8 | 2 |
| 8 | 32 | 8 |
| 16 | 32 | 16 |
| 32 | 32 | 32 |
| 33 | 32 | 1 |

为什么将共享内存的声明从：

```cpp
__shared__ float tile[32][32];
```

修改为：

```cpp
__shared__ float tile[32][33];
```

就可以消除该标量转置模式下的 Bank Conflict？

这时读者已经可以通过公式和曲线独立推导出来。

推荐引用 [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) 中的访存合并、矩阵转置和 Shared Memory Padding 示例。官方资料同时给出了对应的实测带宽变化。[docs.nvidia.com](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/?utm_source=chatgpt.com)

---

## 5.4.3 Tensor Core 与异步流水线

**这是我认为整个 5.4 最值得投入篇幅的部分。**

### 1. 从矩阵指令到累加器

从最基本的矩阵乘加开始。

\[
D=AB+C
\]

然后逐层拆解。

- 整个 GEMM 的矩阵形状。
- CTA 负责的输出 Tile。
- Warp 或 Warpgroup 负责的计算分块。
- 单条 MMA 指令的计算形状。
- 操作数与累加器的实际存放位置。

建议用一张多尺度矩阵分块图，将上述五个层次同时展示出来。

接着引入三代 GPU 的数据路径变化。

| 特征 | Ampere | Hopper | Blackwell SM100 |
|---|---|---|---|
| 代表指令 | `mma.sync` | `wgmma.mma_async` | `tcgen05.mma` |
| 计算组织 | Warp | Warpgroup | 支持 CTA Group 模式 |
| 数据搬运 | `cp.async` | TMA | TMA |
| 典型累加位置 | Register | Register | TMEM |
| 核心教学问题 | 分块复用 | 异步计算 | 累加状态与执行组织 |

这一部分建议重点参考：

- [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [NVIDIA CUTLASS tcgen05 Programming Guide](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/tcgen05_programming.html)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)

第三方原图之外，我强烈建议自绘一张 **Ampere、Hopper、Blackwell 三代 SM 数据通路对比图**。

三个架构使用相同的布局，突出新增部分和改变的数据路径。这样比连续放三张不同风格的官方架构图更有教学价值。

### 2. TMA、生产者与消费者

这一小节需要讲清楚 Warp Specialization。

建议按照以下顺序展开。

1. 同步加载与计算。
2. Double Buffering。
3. Multi-stage Pipeline。
4. Producer Warp 与 Consumer Warp。
5. TMA 和异步屏障。
6. WGMMA 与计算重叠。

推荐引用 [Colfax：Mastering the Tensor Memory Accelerator](https://research.colfax-intl.com/tutorial-hopper-tma/) 的技术讲解。

#### 融合仿真 C：流水线级数与资源竞争

假设单次搬运需要 3 个抽象时间单位，计算需要 4 个抽象时间单位，共处理 8 个分块。

同步执行时间为：

\[
T_{\text{serial}}=8(3+4)=56
\]

理想双缓冲执行时间为：

\[
T_{\text{pipeline}}
=3+4+7\max(3,4)=35
\]

pipeline.png

左图解释异步执行为什么能够隐藏搬运时间，右图解释为什么流水线不能无限加深。

以 BF16、\(128\times64\) 和 \(64\times128\) 两个输入分块为例：

\[
S_{\text{stage}}
=(128\times64+64\times128)\times2
=32\text{ KiB}
\]

当缓冲级数逐渐增加，共享内存需求也持续增长。

结合 Hopper 每 SM 228 KB 的共享内存资源，就可以解释多级流水线与 CTA 驻留之间的竞争关系。[Hopper Tuning Guide 13.5 documentation](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html?utm_source=chatgpt.com)

这里应该明确指出，图中的 56 和 35 是理想模型的抽象时间，不能直接解释为 H100 实测周期。

---

## 5.4.4 从 Attention 执行图到性能诊断

### 1. Attention 融合与非矩阵计算

这一节通过 FlashAttention 把前面所有原理串起来。

首先展示普通 Attention。

\[
S=\frac{QK^\top}{\sqrt{d}}
\]

\[
P=\operatorname{Softmax}(S)
\]

\[
O=PV
\]

然后对比算子融合前后的执行图。

attention.png

这里需要明确，FlashAttention 改变了执行图和中间状态的存储方式，保持相同的数学计算目标。

对于长度为 4096 的序列，单个 Attention Head 的 BF16 分数矩阵需要：

\[
4096^2\times2=32\text{ MiB}
\]

如果中间概率矩阵也独立物化，又需要一份 32 MiB 的逻辑存储。

接下来解释分块 Attention 为什么能够只保留局部状态，并引入 Online Softmax 的三个状态量：

\[
m,\quad \ell,\quad U
\]

最后进入 FlashAttention-3 的异步执行机制。

**这一节一定建议引用两份第三方资料。**

- [FlashAttention 原始论文](https://arxiv.org/abs/2205.14135)，重点使用 Figure 1 解释数据移动与分块。
- [FlashAttention-3 作者技术文章](https://tridao.me/blog/2024/flash3/)，重点使用 Warp Specialization 和 Pingpong Scheduling 时序图。

FlashAttention-3 的作者文章尤其适合本节，因为它直接展示了不同 Warpgroup 之间的矩阵计算与 Softmax 重叠过程。[Tri Dao](https://tridao.me/blog/2024/flash3/?utm_source=chatgpt.com)

### 2. 增加视频 DiT 的模型结构变化

考虑到你的书覆盖多模态、视频生成和世界模型，我建议增加一个视频 DiT 案例，避免整篇文章只有 LLM。

固定视频潜空间尺寸：

\[
T\times H\times W=16\times32\times32
\]

改变时空 Patch 的大小。

| Patch 形状 | Token 数量 | 全局 Attention 矩阵元素数量 |
|---|---:|---:|
| \(1\times2\times2\) | 4096 | 16,777,216 |
| \(2\times2\times2\) | 2048 | 4,194,304 |
| \(4\times2\times2\) | 1024 | 1,048,576 |

建议绘制一张横向对照结构图。

```mermaid
flowchart TD
    V["视频潜空间 16 × 32 × 32"]
    V --> A["Patch 1 × 2 × 2"]
    V --> B["Patch 2 × 2 × 2"]
    V --> C["Patch 4 × 2 × 2"]
    A --> D["4096 Tokens"]
    B --> E["2048 Tokens"]
    C --> F["1024 Tokens"]
    D --> G["Attention 4096²"]
    E --> H["Attention 2048²"]
    F --> I["Attention 1024²"]
```

然后继续将 Token 数量映射到 GEMM 的 \(M\)、CTA 数量与 GPU 的并行度。

这可以让读者理解一个更深层的问题：**模型结构设计能够直接改变 GPU 的工作负载形态。**

当然，改变 Patch 大小也可能影响模型能力和生成质量，需要与等价算子优化区分开。

### 3. 最后用性能诊断收尾

建议不要再单独增加一个大规模实验，直接使用 Nsight Compute 的分析方法完成闭环。

| 性能现象 | 潜在原因 | 重点观察 |
|---|---|---|
| 小专家 GEMM 吞吐低 | 分块不足、边界浪费 | CTA 数量、Waves |
| Occupancy 高但吞吐低 | Warp 等待数据 | Eligible Warps、Warp Stall |
| Tensor Core 利用率低 | 数据供给不足、非矩阵计算占比高 | Tensor Pipeline、Scheduler |
| Shared Memory 开销高 | Bank Conflict | Shared Memory 访问统计 |
| 增加流水线后性能下降 | 资源限制 | Registers、Shared Memory、Occupancy |
| Attention 性能不理想 | 中间状态写回、同步 | DRAM 流量、算子时间线 |

推荐使用 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 中的 SchedulerStats、Occupancy、MemoryWorkloadAnalysis 等分析区段。[NsightCompute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html?utm_source=chatgpt.com)

---

# 四、整篇文章建议配置的图片

我建议正文控制在 **14～16 张图**，其中第三方架构图和原始论文图占一半左右。

| 位置 | 图片 | 来源 | 优先级 |
|---|---|---|---|
| 5.4.1 | Dense 与 MoE 分块变化 | 已生成 | 必须 |
| 5.4.1 | Tile 与 Wave Quantization 曲线 | 已生成 + NVIDIA | 必须 |
| 5.4.1 | GH100 全芯片架构 | NVIDIA Figure 3 | 必须 |
| 5.4.1 | Hopper SM 微架构 | NVIDIA Figure 4 | 必须 |
| 5.4.1 | SIMT 指令前端 | ZOMI AISystem | 保留 |
| 5.4.1 | Warp 发射与等待时序 | 自绘 | 必须 |
| 5.4.1 | Occupancy 二维热力图 | 仿真 | 推荐 |
| 5.4.2 | 普通加载与异步搬运路径 | 自绘 | 必须 |
| 5.4.2 | 地址合并与 Bank Conflict | NVIDIA + 已生成 | 必须 |
| 5.4.3 | GEMM 多层次分块 | NVIDIA / CUTLASS | 必须 |
| 5.4.3 | 三代 Tensor Core 数据通路 | 自绘 | 必须 |
| 5.4.3 | TMA 与异步屏障 | Colfax | 必须 |
| 5.4.3 | 流水线时序与资源曲线 | 已生成 | 必须 |
| 5.4.4 | Attention 执行图变化 | 已生成 + 原论文 | 必须 |
| 5.4.4 | FlashAttention-3 Pingpong | 作者技术文章 | 必须 |
| 5.4.4 | 视频 DiT 时空分块变化 | 自绘 | 推荐 |

---

# 五、最终写作建议

5.4 最重要的是让读者在阅读完成后，能够独立解释以下五个问题。

1. **为什么同样的 FLOPs，Dense 和 MoE 在 GPU 上的执行效率不同？**
2. **为什么 Occupancy 越高，性能不一定越好？**
3. **为什么 Tensor Core 算力不断提升，数据搬运反而越来越重要？**
4. **为什么 Hopper 引入 TMA 和 WGMMA，Blackwell 又进一步引入 TMEM？**
5. **为什么 FlashAttention 这样的算法必须结合具体 GPU 微架构设计？**

如果这五个问题能够通过原理、架构图、数学推导和仿真曲线解释清楚，这一节就能够承担起《LLMSys》从模型算法过渡到 AI 硬件微架构的作用。

**建议优先采用上面的四节结构，保留三个核心仿真实验，不再增加独立实验章节。** 完整的写作要求和可直接交给 Codex 的执行指令，已经放在 [LLMSys-5.4-Plan.html](https://chatgpt.com/library?file_id=libfile_ac4258b53a7881918cc5192fdda291aa&account_id=personal) 末尾。

目前生成的图均属于可复现的教学仿真和结构示意，尚未进行真实 GPU 性能测量。第三方图片保留了原始来源与建议引用位置，未直接打包转载。