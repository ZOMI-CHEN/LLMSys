<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.5 GPU 宏架构

**大纲范围**　GPC、TPC、SM Cluster、全局任务调度；L2 Cache、HBM Interface、Memory Controller；NoC、Crossbar、GPU IO；以 NVIDIA Hopper、Blackwell、Rubin 为例分析架构演进

我认为 5.5 首先要和前面的 5.3、5.4，以及后续存储、互联章节划清边界。

| 章节 | 研究对象 | 解决什么问题 |
|---|---|---|
| 5.1 AI 芯片工作负载 | 模型与算子 | AI 芯片需要执行什么计算 |
| 5.2 数值格式 | 数据表示 | 使用什么精度完成计算 |
| 5.3 并行与数据流 | 计算组织方式 | 多个计算单元怎样组织计算 |
| 5.4 GPU 微架构 | SM 内部 | 一条指令怎样在计算单元中执行 |
| **5.5 GPU 宏架构** | **整颗 GPU 与封装** | **数百个 SM 怎样组织、共享数据并持续工作** |
| 后续存储章节 | SRAM、DRAM、HBM | 数据怎样存储和访问 |
| 后续互联章节 | 多芯片与集群网络 | 多颗芯片怎样协同工作 |

5.4 的研究范围主要在 SM 内部，5.5 则把 SM 看成一个完整的计算模块，开始研究它与其他计算模块、存储模块和通信模块的关系。

建议全文围绕四条硬件通路展开。

| 硬件通路 | 核心组成 | 关键问题 |
|---|---|---|
| **控制通路** | GigaThread Engine、全局任务调度、GPC | 任务怎样分配到不同 SM |
| **计算协作通路** | TPC、SM、Thread Block Cluster、DSM | 多个 SM 怎样协同工作 |
| **存储通路** | L2 Cache、Memory Partition、Memory Controller、HBM | 数百个 SM 怎样获得数据 |
| **互联通路** | Crossbar、NoC、NV-HBI、NVLink、PCIe | 数据怎样跨越计算区域和芯片边界 |

这四条通路最终应当能够在同一张 GPU 全芯片架构图中找到对应位置。

---

# 二、原大纲哪些内容需要调整

| 原大纲内容 | 处理建议 | 原因 |
|---|---|---|
| GPC、TPC | 重点扩展 | GPU 计算资源的物理组织 |
| SM Cluster | 修改术语并扩展 | 区分硬件层次与 Thread Block Cluster 编程模型 |
| 全局任务调度 | 新增独立小节 | 当前缺少控制通路 |
| L2 Cache | 重点扩展 | 跨 SM 数据复用的关键 |
| HBM Interface | 保留 | 着重讲 GPU 侧接口组织 |
| Memory Controller | 保留 | 讲清多个控制器怎样共同提供带宽 |
| NoC、Crossbar | 重点保留 | 结合实际 GPU 数据路径 |
| Mesh、Ring | 降为对比内容 | 不能直接假定 NVIDIA 内部采用某种具体拓扑 |
| Weight Stationary | 融入 L2 复用 | 避免重复 5.3 |
| Output Stationary | 融入片上状态分析 | 5.4 已经讲过累加器 |
| PCIe、NVLink | 保留 | 讲 GPU 外部数据接口 |
| Hopper | 作为基础架构 | 公开架构资料丰富 |
| Blackwell | 重点展开 | 双裸片与局部性域 |
| Rubin | 重点展开 | HBM4、NV-HBI、NVLink 6 与资源组织 |

特别强调，**Blackwell 的双裸片设计应该成为 5.5 的核心亮点之一。**

到了这一代，GPU 宏架构已经需要考虑同一逻辑 GPU 内部不同裸片之间的数据局部性问题。

---

# 三、建议采用的完整章节目录

# 5.5 GPU 宏架构

**大纲范围**　GPU 全芯片组织、GPC、TPC、SM 与全局任务调度；Thread Block Cluster、Distributed Shared Memory、TMA Multicast；L2 Cache、Memory Partition、Memory Controller、HBM Interface；NoC、Partitioned Crossbar、片上带宽与资源争用；多裸片 GPU、NV-HBI、Locality Domain、GPU I/O；Hopper、Blackwell、Rubin 宏架构演进。

## 5.5.1 GPU 全芯片组织与任务调度

### GPC、TPC 与 SM 的物理组织

### 从 Grid 到驻留 CTA

## 5.5.2 跨 SM 协作与数据共享

### Thread Block Cluster 与分布式共享内存

### TMA 多播与权重块复用

## 5.5.3 L2 分区与 HBM 访问

### 访存请求、缓存分区与显存控制器

### CTA 遍历顺序与 L2 局部性

## 5.5.4 片上互联与跨裸片访问

### Partitioned Crossbar 与端口争用

### 两个计算裸片与局部性域

## 5.5.5 GPU I/O 与架构演进

### GPU 本地、封装内与设备间路径

### Hopper、Blackwell 与 Rubin 的全芯片对照

建议篇幅如下。

| 小节 | 篇幅 | 核心技术 |
|---|---:|---|
| 5.5.1 GPU 全芯片组织与任务调度 | 18% | 全局控制与任务分配 |
| 5.5.2 跨 SM 协作与数据共享 | 20% | Cluster、DSM、Multicast |
| 5.5.3 L2 分区与 HBM 访问 | 24% | 数据复用、访问路径 |
| 5.5.4 片上互联与跨裸片访问 | 23% | Crossbar、D2D、局部性 |
| 5.5.5 GPU I/O 与架构演进 | 15% | 设备边界、三代架构 |

---

# 四、贯穿全文的统一计算案例

5.4 是从一条 FFMA 和 MMA 指令逐步深入 SM 内部。5.5 应该接着最后的矩阵计算案例往外展开。

## 建议开篇

> 上一节，四个 Warp 协作更新一个矩阵输出块。现在把视野扩大到四个 CTA，它们分别处理四块不同的输入激活，却都要乘同一个 16 KiB 的权重块。
>
> 四个 CTA 分别发起加载请求，HBM 就一定要读取四次吗？如果让它们组成一个 Thread Block Cluster，这份权重可以只搬运一次吗？当一颗 GPU 由两个计算裸片组成时，计算任务分配在哪一侧还会影响性能吗？

这三个问题分别引出 L2 Cache、TMA Multicast 和多裸片 GPU。

### 固定一个投影层

\[
Y=XW
\]

采用教学参数：

| 参数 | 数值 |
|---|---:|
| M | 2048 |
| N | 4096 |
| K | 4096 |
| 输入精度 | BF16 |
| 累加精度 | FP32 |
| CTA Tile | 128 × 128 |
| K Tile | 64 |

一个 CTA 每次需要读取：

\[
S_A=128\times64\times2=16\text{ KiB}
\]

\[
S_B=64\times128\times2=16\text{ KiB}
\]

一共需要：

\[
N_{\text{CTA}}=
\frac{2048}{128}
\times
\frac{4096}{128}
=512
\]

观察同一个 K 切片，512 个 CTA 合计产生：

\[
512\times32\text{ KiB}
=16\text{ MiB}
\]

但其中真正不同的输入数据只有：

\[
(16+32)\times16\text{ KiB}
=768\text{ KiB}
\]

两个数字相差约 21.3 倍。

**这就是 GPU 宏架构存在的一个核心价值。大量计算单元提出的重复数据需求，需要通过片上存储、互联和调度机制加以组织。**

后续所有硬件部件都可以围绕这份数据展开。

---

# 五、各小节详细规划与技术写作建议

# 5.5.1 GPU 全芯片组织与任务调度

## 1. GPC、TPC 与 SM 的物理组织

这一节必须从真实 GPU 全芯片架构图开始。

### 第一张图：NVIDIA GH100 全芯片架构

优先引用：

[NVIDIA Hopper Architecture In-Depth，Figure 3](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

这张图在 5.4 已经出现过，但在 5.5 中需要重新解释。

5.4 关注其中一个 SM，5.5 则需要完整阅读全图。

| 硬件模块 | 需要分析的内容 |
|---|---|
| GigaThread Engine | 全局工作协调与分配 |
| GPC | 多组计算资源的物理组织 |
| TPC | SM 的上一级组织 |
| SM | 基本计算与驻留资源 |
| L2 Cache | 多个 SM 的数据复用 |
| Memory Controller | 连接显存子系统 |
| HBM Interface | 显存数据传输 |
| NVLink | GPU 间高速访问 |
| PCIe | 主机和外部设备访问 |
| MIG Control | 计算与存储资源隔离 |

建议按照原图做一次资源核算。

| 配置 | 完整 GH100 | H100 SXM5 80GB |
|---|---:|---:|
| GPC | 8 | 8 |
| TPC | 72 | 66 |
| SM | 144 | 132 |
| L2 Cache | 60 MB | 50 MB |
| HBM Stack | 6 | 5 |
| 512-bit Memory Controller | 12 | 10 |

这是 NVIDIA 官方明确披露的完整设计与产品配置差异。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/?utm_source=chatgpt.com)

这里值得深入讨论芯片完整设计、实际启用资源与产品规格之间的区别。

不要简单把 132 个 SM 平均分配给 8 个 GPC，也不能仅凭公开规格推断哪些物理单元被关闭。

---

## 2. 从 Grid 到驻留 CTA

5.4 已经讲了 Warp Scheduler，5.5 应该继续向上研究 CTA 怎样进入 SM。

建议增加以下控制路径图。



上图为逻辑示意，用于说明普通 CTA 与同簇 CTA 的放置差别，具体任务分配算法及内部队列结构没有假定为 NVIDIA 的真实实现。

需要展开三个问题。

### ① GPU 前端收到 Kernel 后发生了什么

- Kernel Launch。
- Grid 与 CTA 的工作描述。
- 全局任务协调。
- GPC 内部的计算资源选择。
- SM 资源可用性判断。
- CTA 完成后的新任务分配。

### ② 为什么一个 GPU 有大量 SM，仍然可能出现空闲

将上一版 5.4 中被移出的 Wave Quantization 放到这里。

\[
N_{\text{wave}}=
\left\lceil
\frac{N_{\text{CTA}}}
{N_{\text{SM}}B_{\text{resident}}}
\right\rceil
\]

假设 H100 有 132 个 SM，每个 SM 同时处理一个等时 CTA。

512 个 CTA 需要：

\[
\left\lceil\frac{512}{132}\right\rceil=4
\]

末波还有 116 个 CTA。

但实际调度允许完成较早的 SM 继续接收工作，波次模型仅用于分析资源填充。

### ③ Persistent Kernel 与 Cluster Launch Control

这是建议新增加的现代 GPU 内容。

| 执行方式 | 工作分配特点 |
|---|---|
| 常规 Grid | 大量 CTA 交由硬件分配 |
| Persistent Kernel | 固定数量的工作者持续领取和处理任务 |
| Cluster Launch Control | 允许执行中的线程块尝试接管尚未启动的工作 |

Blackwell 引入的 Cluster Launch Control 支持取消尚未开始执行的线程块，并使用其索引执行对应任务。取消可能失败，也不意味着能够抢占已运行的 CTA。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html?utm_source=chatgpt.com)

推荐直接引用：

[CUDA Programming Guide — Work Stealing with Cluster Launch Control，Figure 54](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html)

### 融合案例：MoE 专家任务分布



这个案例直接沿用之前 5.4 的专家行分布。

读者通过调节路由结果，可以观察：

- 相同有效 Token 数量产生不同 CTA 数。
- 专家边界对矩阵分块的影响。
- 小 Tile 带来的填充改善。
- 更小 Tile 可能增加的任务分配和数据读取成本。

这里进一步引入 LLMSys-500B-A40 的专家计算场景。

---

# 5.5.2 跨 SM 协作与数据共享

**这一节是原始大纲中最需要补充的部分之一。**

传统 GPU 架构教程通常只讲 CTA 内的 Shared Memory 和 CTA 之间的全局内存通信，随着 Hopper 引入 Thread Block Cluster，跨 SM 协作已经成为重要的架构设计。

## 1. Thread Block Cluster 与分布式共享内存

建议首先让读者区分三种概念。

| 概念 | 所属层次 | 作用 |
|---|---|---|
| GPC | 物理硬件 | 组织多个计算资源 |
| SM | 物理硬件 | 驻留 CTA、执行指令 |
| Thread Block Cluster | 编程与调度抽象 | 保证多个 CTA 在同一 GPC 内协同调度 |

必须避免把 Thread Block Cluster 画成一组永久固定连接的 SM。

### 重点引用原图

[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

- **Figure 11**：Grid、Thread Block Cluster、Thread Block 的关系。
- **Figure 12**：A100 与 H100 的跨线程块数据交换路径。
- **Figure 13**：Cluster 在不同算法上的性能表现。

其中 Figure 12 对本节非常重要，直接展示了 Hopper 的 SM 间通信能力。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/?utm_source=chatgpt.com)

### Distributed Shared Memory

建议加入一个真实 CUDA 编程例子。

```cpp
namespace cg = cooperative_groups;

auto cluster = cg::this_cluster();

if (threadIdx.x == 0)
    smem[0] = cluster.block_rank();

cluster.sync();

int peer =
    (cluster.block_rank() + 1)
    % cluster.num_blocks();

int* remote =
    cluster.map_shared_rank(smem, peer);

if (threadIdx.x == 0)
    out[blockIdx.x] = remote[0];

cluster.sync();
```

这是一个概念代码片段，正文需要配套提供 Cluster 启动配置和共享内存声明。

沿着代码重点解释：

- 不同 CTA 原本拥有独立的 Shared Memory。
- 远端共享内存地址怎样映射。
- 为什么读取前需要同步。
- 为什么退出前仍然需要同步。
- 远端 DSM 与本地 SMEM 的访问差异。

从硬件角度，DSM 使用各 CTA 的本地共享内存组成分布式地址空间。不能将其描述成额外增加的一块集中 SRAM。

---

## 2. TMA 多播与权重块复用

5.4 已经讲清了 TMA 的异步搬运机制。这里进一步讨论多个 SM 怎样共享同一次搬运。

### 建议配图



假设四个 CTA 正在处理同一个输出列带。

\[
C_{0,j}=A_0B_j
\]

\[
C_{1,j}=A_1B_j
\]

\[
C_{2,j}=A_2B_j
\]

\[
C_{3,j}=A_3B_j
\]

这四个 CTA 的激活不同，但权重相同。

| 数据 | 独立加载 | B 权重多播 |
|---|---:|---:|
| A 源块字节 | 64 KiB | 64 KiB |
| B 源块字节 | 64 KiB | 16 KiB |
| 合计逻辑源块字节 | 128 KiB | 80 KiB |
| 目标 SMEM 数据容量 | 128 KiB | 128 KiB |

权重侧逻辑源块字节减少：

\[
1-\frac{16}{64}=75\%
\]

总输入源块字节减少：

\[
1-\frac{80}{128}=37.5\%
\]

这一案例需要特别强调：

**多播可以减少重复的源端数据请求，但四个目标 CTA 仍然需要自己的数据副本。**

而且独立加载可能已经命中 L2，不能将这里的 75% 直接换算成 HBM 流量收益。

建议引用 [PTX ISA 的 `cp.async.bulk.tensor` 指令](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html)，解释 `.multicast::cluster` 和 `ctaMask` 怎样确定目标 CTA。[PTX ISA 8.8 documentation](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html?utm_source=chatgpt.com)

### 再深入一步：Cluster Shape

这一部分可以体现《LLMSys》的架构分析深度。

固定四个 CTA，比较三种组织方式。

| Cluster 形状 | 不同 A 块 | 不同 B 块 | 理想唯一输入量 |
|---|---:|---:|---:|
| 1 × 4 | 1 | 4 | 80 KiB |
| 2 × 2 | 2 | 2 | 64 KiB |
| 4 × 1 | 4 | 1 | 80 KiB |

需要画出三种 CTA 排布、不同颜色的 A/B 数据，以及横向和纵向的多播路径。

用这一张图就可以同时解释计算分块、数据复用、Cluster Shape 和多播机制。

---

# 5.5.3 L2 分区与 HBM 访问

**这是建议全文投入最多篇幅的部分。**

GPU 宏架构的重要问题是大量 SM 同时产生访存需求时，片上缓存、互联及显存接口怎样共同满足这些需求。

## 1. 访存请求、缓存分区与显存控制器

建议把完整的数据访问过程展开。



正式架构图应进一步补充：

- SM 侧访存请求。
- Request Network。
- L2 Cache Slice。
- Tag Array 与 Data Array 的逻辑关系。
- Miss Request Queue。
- Memory Partition。
- Memory Controller。
- HBM PHY。
- Response Network。

其中未公开的内部实现要明确标为等效结构。

### L2 Cache 为什么要分区

需要讲解以下硬件问题。

1. 为什么数百个 SM 难以通过单个集中式缓存端口获得数据？
2. L2 分区怎样提供并行访问能力？
3. 不同地址怎样分配到不同服务位置？
4. L2 命中后数据经过什么路径返回？
5. 多个 SM 同时请求相同或不同数据时产生什么争用？

NVIDIA 明确说明 H100 的 L2 采用 Partitioned Crossbar 结构，使与相应分区直接连接的 GPC 能够利用数据局部性。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/?utm_source=chatgpt.com)

因此，5.5 应该深入研究 Partitioned Crossbar，而通用 Mesh 和 Ring 可以作为辅助对照。

### Memory Controller 与 HBM Interface

以 H100 SXM5 为例。

\[
W_{\text{HBM}}=10\times512=5120\text{ bit}
\]

假设每个引脚的数据速率为 5.2 Gb/s，理论带宽为：

\[
BW=\frac{5120\times5.2}{8}
=3328\text{ GB/s}
\]

接下来要引入一个比理论带宽更重要的问题。

**GPU 怎样维持足够多的在途请求，才能持续利用这些显存接口？**

根据 Little's Law，可以得到：

\[
Q=\frac{BW\times L}{S}
\]

其中：

- \(Q\) 为平均在途请求数量。
- \(L\) 为平均访问延迟。
- \(S\) 为每笔请求平均返回数据量。

假设：

\[
BW=3\text{ TB/s}
\]

\[
L=400\text{ ns}
\]

\[
S=128\text{ B}
\]

则需要：

\[
Q=9375
\]

即整个观察范围内平均维持约 9375 笔在途请求。

这些参数属于教学假设，但能够帮助读者理解 Memory Level Parallelism，以及 GPU 为什么需要大量同时活跃的线程和并发访存。

---

## 2. CTA 遍历顺序与 L2 局部性

这里非常适合承接原始大纲中的 Weight Stationary 与 Output Stationary。

但应该在 GPU 的实际执行环境中讨论它们。

### 推荐重点引用业界案例

[PyTorch：Accelerating MoE's with a Triton Persistent Cache-Aware Grouped GEMM Kernel](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)

这篇工程文章与本节高度匹配，建议重点引用：

- Figure 2：Row-Major Schedule。
- Figure 3：Grouped Launch Schedule。
- Figure 4：L2 Cache Gain。
- Figure 5、6：吞吐和延迟实测。

在文章测试的特定配置中，优化后的分组调度报告了 1.33 倍加速和 L2 命中率改善。[PyTorch](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/?utm_source=chatgpt.com)

### 融合实验一：矩阵遍历顺序与缓存复用

我已经运行了一组简化的缓存仿真。



左图展示每四行分组之后的工作编号。

右图扫描可用缓存容量，比较不同分组方式的缺失读入量。

实验假设：

- 16 × 32 个输出块。
- 每个输入块 16 KiB。
- 只研究一个 K 切片。
- 全相联 LRU 替换。
- 暂时忽略实际 GPU 的并发执行和缓存行划分。

当缓存能够保存 8 个输入块时，得到以下结果。

| 遍历方式 | A 缺失次数 | B 缺失次数 | 总读入量 |
|---|---:|---:|---:|
| 逐行 | 16 | 512 | 8.25 MiB |
| 2 行分组 | 16 | 256 | 4.25 MiB |
| 4 行分组 | 16 | 128 | **2.25 MiB** |
| 8 行分组 | 512 | 64 | 9 MiB |
| 16 行分组 | 512 | 32 | 8.5 MiB |

这里有一个非常值得写进正文的现象。

从四行分组增加到八行分组，权重 B 的读取次数减少了一半，但总读入量反而增加到原来的四倍。

为什么？

因为缓存无法同时保留八个 A 块和当前 B 块。A 在下一次复用之前就被逐出了。

这个案例能够真正解释：

- 什么是 Reuse Distance。
- 为什么分块遍历顺序影响 L2。
- 为什么局部优化可能产生整体负收益。
- 为什么 Weight Stationary 与 Output Stationary 需要结合具体存储层次分析。

---

# 5.5.4 片上互联与跨裸片访问

## 1. Partitioned Crossbar 与端口争用

这一节保留你原大纲中的 NoC、Mesh、Ring、Crossbar，但重新确定重点。

建议从计算端口和存储端口之间的关系开始。

例如，一颗抽象 GPU 有八组请求源和八个存储分区。

每个计算组都需要访问不同存储分区。如果多个请求同时发往同一个出口，就会产生争用。

| 互联结构 | 重点分析 | 主要代价 |
|---|---|---|
| Crossbar | 多输入、多输出交换与仲裁 | 连接规模及布线成本 |
| Partitioned Crossbar | 分区局部访问与跨区访问 | 分区间争用 |
| Ring | 相邻节点转发 | 跳数与链路竞争 |
| Mesh | 多路径与空间扩展 | 路由、缓冲、热点 |
| Hierarchical NoC | 局部互联与全局互联分层 | 跨层流量 |

需要注意，Mesh、Ring 用于解释设计空间，不能在缺乏资料时将其直接认定为 NVIDIA 某一代 GPU 的实际内部拓扑。

### 融合实验二：片上访问热点与吞吐



定义：

- \(n\) 为等带宽目标端口数量。
- \(h\) 为固定发往同一热点端口的流量比例。
- 剩余请求均匀分配到所有端口。

最热端口承担的流量比例为：

\[
p_{\max}=h+\frac{1-h}{n}
\]

归一化总吞吐上界为：

\[
\eta\leq
\frac{1}{np_{\max}}
=
\frac{1}{1+(n-1)h}
\]

当 \(n=8\)、\(h=0.5\) 时：

\[
\eta\leq22.22\%
\]

直观地说，即使所有端口的理论带宽很高，只要访问过度集中，其他端口就可能无法发挥作用。

### 如何进一步升级为 NoC 仿真

你原大纲中的 [BookSim 2.0](https://github.com/booksim/booksim2) 建议保留。

扩展实验可使用以下流量模式。

- Uniform Random。
- Hotspot。
- Transpose。
- All-to-One。
- 根据 GEMM 权重分布产生的访问矩阵。
- 根据 MoE 路由分布产生的访问矩阵。

输出以下图形。

1. 不同拓扑的注入率与平均延迟曲线。
2. 注入率与 P99 延迟曲线。
3. 每条链路的利用率热力图。
4. 不同请求分布下的拥塞位置。
5. 等总带宽预算下的饱和吞吐比较。

当前提供的脚本完成了端口争用解析仿真，完整 BookSim 拓扑仿真可以作为扩展实验。

---

## 2. 两个计算裸片与局部性域

**这是我认为整篇 5.5 最值得深入研究的新内容。**

Blackwell 将两个计算裸片组织为一颗逻辑 GPU，软件能够像使用单 GPU 一样调用它，但物理访问距离、L2 分布和显存位置仍然值得研究。

### 重要原始资料

[NVIDIA：Accelerating Data Processing with NVIDIA Multi-Instance GPU and Locality Domains](https://developer.nvidia.com/blog/accelerating-data-processing-with-nvidia-multi-instance-gpu-and-numa-node-localization/)

强烈建议引用其中：

- Figure 1：两个 Locality Domain 的存储层次。
- Figure 5：数据和计算本地化。
- Figure 6：未进行本地化的数据访问。
- Figure 7：不同配置下的实际性能。

NVIDIA 在这篇技术文章中明确讨论了 Blackwell 两个裸片对应的局部性域，以及跨域数据传输的性能和功耗开销。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/accelerating-data-processing-with-nvidia-multi-instance-gpu-and-numa-node-localization/?utm_source=chatgpt.com)

### 建议增加的封装级结构图



正式正文应在此基础上增加实际芯片原图，并将两侧的路径分别高亮。

| 访问场景 | 数据所在位置 | 需要跨越的主要边界 |
|---|---|---|
| 本地 L2 命中 | 当前局部性域 | 域内互联 |
| 本地 HBM | 当前裸片对应的显存 | 本地控制器 |
| 远端缓存数据 | 同一 GPU 的另一侧 | 封装内互联 |
| 远端 HBM | 另一侧显存 | 封装内互联与远端控制器 |
| 另一 GPU 的数据 | 外部 GPU | GPU 间互联 |
| 主机数据 | CPU 内存 | 主机互联 |

再进一步结合两个参考模型。

### LLMSys-50B Dense

比较：

- 权重跨两个裸片条带化放置。
- 计算和对应权重优先安排在同一侧。
- 两侧共同使用同一份数据时产生的跨域访问。

### LLMSys-500B-A40 MoE

比较：

- 专家均匀放置。
- 专家按访问热度放置。
- 热门专家复制。
- 专家权重与激活不在同一侧。

这里会出现一组非常有价值的架构矛盾。

**尽量减少跨裸片通信，可能导致某一侧计算资源或显存带宽过载。**

### 融合实验三：跨裸片流量与本地负载均衡



设两个裸片对应的 HBM 合计带宽归一化为 1。

- 每侧带宽为 0.5。
- \(p\) 为较忙一侧承担的读取比例。
- \(r\) 为跨裸片返回数据比例。
- \(d\) 为归一化的跨裸片有效传输能力。

在方向负载满足对应链路约束的简化条件下：

\[
\eta\leq
\min\left(
1,
\frac{0.5}{p},
\frac{d}{r}
\right)
\]

假设 \(d=0.4\)。

| 方案 | 跨域比例 | 热点侧读取比例 | 吞吐上界 |
|---|---:|---:|---:|
| 均衡分配 | 50% | 50% | 80% |
| 优先本地化 | 10% | 80% | 62.5% |

第二种方案大幅减少了跨域访问，但局部显存负载变得更加不均衡。

这类案例比单纯罗列 Blackwell 的带宽规格更有教学意义。

建议补充最新资料：

- [CUDA Programming Guide — Locality Domains](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/locality-domains.html)
- [Characterizing CUDA Locality Domains on Blackwell GPUs](https://arxiv.org/abs/2611.07535)

后者是针对 Blackwell 数据放置及跨裸片访问进行研究的预印本，可用于补充官方架构图无法回答的性能问题。[arxiv.org](https://arxiv.org/abs/2611.07535?utm_source=chatgpt.com)

---

# 5.5.5 GPU I/O 与架构演进

## 1. GPU 本地、封装内与设备间路径

建议将 GPU 的边界分为三层。

| 边界 | 代表性通信机制 | 主要对象 |
|---|---|---|
| Die 内 | On-chip Fabric、Crossbar | SM、L2、控制器 |
| Package 内 | NV-HBI 等 D2D 接口 | 同一 GPU 内的计算裸片 |
| Device 间 | NVLink、PCIe | 外部 GPU、CPU、网卡 |

同时需要补充 Copy Engine 的概念。

重点解释：

- SM 发起的访存请求。
- Copy Engine 发起的数据传输。
- GPU Direct Access。
- Peer-to-Peer Memory Access。
- 数据搬运和计算执行的重叠。

NVSwitch 的内部交换架构、集合通信协议、跨节点网络可以留给后续互联章节。

---

## 2. Hopper、Blackwell 与 Rubin 的全芯片对照

这一节建议使用三张尽可能来自 NVIDIA 的官方架构图，再补一张统一风格的对照图。

### 第一代案例：Hopper

重点观察：

- 单个计算裸片。
- GPC、TPC、SM 的层次。
- Partitioned L2。
- Thread Block Cluster。
- HBM3 接口。
- 第四代 NVLink。

[Hopper 官方架构图](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

### 第二代案例：Blackwell

重点观察：

- 两个计算裸片。
- 高速封装内互联。
- 两侧计算资源和显存资源。
- Locality Domain。
- Cluster Launch Control。
- 第五代 NVLink。

[Blackwell 官方架构介绍](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)

### 第三代案例：Rubin

这里建议重点使用最新公开的官方技术文章。

**[Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)**

其中 **Figure 2 必须放进正文**。

这张图能够直接看到 Rubin 的 GPC、HBM 控制器、L2 Cache、NVLink 和 PCIe 等组织关系。

官方资料将 Rubin 描述为通过 NV-HBI 统一两个计算裸片，并提供最高 288 GB HBM4、22 TB/s 显存带宽和 NVLink 6 的 3600 GB/s GPU 互联带宽。[NVIDIA Technical Blog](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/?utm_source=chatgpt.com)

建议用下面的角度总结演进。

| 架构维度 | Hopper | Blackwell | Rubin |
|---|---|---|---|
| 计算裸片 | 单裸片 | 双裸片 | 双裸片 |
| 主要显存技术 | HBM3 | HBM3e | HBM4 |
| 跨 SM 协作 | Thread Block Cluster | 扩展异步协作与 CLC | 延续并增强数据供给能力 |
| 封装内通信 | 单计算裸片 | 高速 D2D | NV-HBI |
| GPU 间互联 | NVLink 4 | NVLink 5 | NVLink 6 |
| 重点研究问题 | SM 间复用 | 双裸片局部性 | 计算、存储与互联的联合扩展 |

表格只描述对应数据中心代表性设计，正式正文中需要进一步区分具体产品型号和 SKU。

---

# 六、多模态与视频生成怎样融入本章

这一章仍然需要体现《LLMSys》覆盖多种模型，但不能重蹈上一版 5.4 的问题，用大量篇幅介绍模型算法本身。

建议只保留一个具有明显宏架构意义的模型结构变化案例。

## 视频 DiT：全局 Attention 与时间窗口 Attention

假设：

- 视频潜空间共 16 帧。
- 每帧 256 个视觉 Token。
- 总序列长度 4096。
- Head Dimension 为 128。
- K/V 使用 BF16。

将全局 Attention 改为四帧不重叠时间窗口 Attention。



| 指标 | 全局 Attention | 4 帧时间窗口 |
|---|---:|---:|
| 总 Token 数量 | 4096 | 4096 |
| 每个查询可见 Token | 4096 | 1024 |
| 帧间连接块数 | 256 | 64 |
| 单头完整 K/V 容量 | 2 MiB | 2 MiB |
| 每个 Q 块可见 K/V | 2 MiB | 0.5 MiB |
| 32 个 Q 块逻辑读取总量 | 64 MiB | 16 MiB |

这个例子的重点是：

**模型的连接关系变化会改变跨 SM 共享的数据范围、L2 工作集和片上互联流量。**

需要强调，真实 HBM 读取量取决于缓存行为和算子实现，改变注意力窗口也会影响模型的表达能力。

语音的分块注意力、世界模型的局部时空注意力，都可以沿用这个分析方法。

---

# 七、全章建议配置的架构图与实验

考虑到你最终版 5.4 已经有 26 张图，我建议 5.5 配置 **18～22 张图**，以真实架构原图、局部放大图、路径图和仿真曲线为主。

| 编号 | 建议图片 | 来源 |
|---:|---|---|
| 1 | GH100 全芯片架构 | NVIDIA Figure 3 |
| 2 | GPC、TPC、SM 层次放大 | 官方底图自绘 |
| 3 | 全局任务分配 | 本次已生成示例 |
| 4 | 普通 Grid、Persistent、CLC | NVIDIA + 自绘 |
| 5 | MoE 专家分块与填充率 | 本次已生成 |
| 6 | Grid 与 Thread Block Cluster | NVIDIA Figure 11 |
| 7 | A100、H100 跨 SM 数据交换 | NVIDIA Figure 12 |
| 8 | DSM 本地与远程访问 | 自绘 |
| 9 | TMA Multicast | 本次已生成示例 |
| 10 | 三种 Cluster Shape 的复用关系 | 自绘 |
| 11 | L2 命中与 HBM 回填 | 本次已生成示例 |
| 12 | Memory Partition 与 HBM 控制器 | 官方底图自绘 |
| 13 | CTA 遍历顺序对比 | PyTorch Figure 2、3 |
| 14 | L2 局部性与缺失曲线 | 本次已生成 |
| 15 | Grouped GEMM 实测性能 | PyTorch Figure 4 |
| 16 | Partitioned Crossbar 与端口争用 | 自绘 |
| 17 | NoC 流量热力图 | 本次已生成 |
| 18 | Blackwell 双裸片 Locality Domain | NVIDIA Figure 1 |
| 19 | 封装内与设备间通信路径 | 本次已生成示例 |
| 20 | 双裸片局部性与带宽竞争 | 本次已生成 |
| 21 | Rubin 全芯片架构 | NVIDIA Figure 2 |
| 22 | 视频 DiT 注意力连接变化 | 本次已生成 |

其中最值得投入绘图时间的四张图是：

1. **GPU 全芯片计算、控制、存储与互联综合架构图。**
2. **SM 到 L2、Memory Controller、HBM 的完整双向数据通路。**
3. **Thread Block Cluster、DSM 与 TMA Multicast 协作图。**
4. **Blackwell、Rubin 双裸片 GPU 的局部及跨域访问图。**

这些图正式写作时，建议采用 5.4 最终版的绘图风格，白色背景、1.6 线宽，通过不同颜色、虚实线和局部放大展示硬件连接。每条箭头需要有明确的数据对象、传输方向或者控制语义。

---

# 八、我对这一章的最终建议

**5.4 的技术核心是一条指令怎样完成计算，5.5 的技术核心是大量计算单元怎样获得任务和数据。**

因此，我建议用下面五个问题验收最终正文。

1. 为什么 GPU 需要 GPC、TPC 和 SM 多层组织？
2. 为什么不同 SM 可以共享同一份数据，却不一定产生相同的访问成本？
3. 为什么改变 CTA 遍历顺序，在计算量完全相同的情况下仍然能够提高性能？
4. 为什么 GPU 的 HBM 峰值带宽很高，实际算子依然可能受片上互联限制？
5. 为什么 Blackwell 和 Rubin 将两个计算裸片统一为一个逻辑 GPU 后，仍然需要考虑数据局部性？

原大纲中的 NoC、Weight Stationary、Output Stationary 都可以保留，但需要放回具体 GPU 硬件结构中讲解。

完整的执行要求已经放入 [LLMSys-5.5-Plan.html](https://chatgpt.com/library?file_id=libfile_dbfb23f14f2c81918faea96b88f16a69&account_id=personal)，可以直接交给 Codex 更新 reference.md。

本次九张自绘图均已生成，仿真代码也已运行。当前结果属于解析模型和离散访问仿真，尚未使用真实 GPU 或 BookSim 进行硬件校准。第三方架构图提供了具体来源和建议引用位置，未直接打包转载。

## 5.5 结构修订计划（2026-12-18）

保留已确认的资料与实验依据。按物理部件、软件可见设备和通信域三条线索，从一个输出块追到一次训练更新和一次推理请求。以下编号固定为修订前的正文顺序，发布时按正文自动编号。

### 原图保留清单

| 原序 | 文件 | 修订位置 | 保留与读图要求 |
|---|---|---|---|
| 1 | [gh100.png](images/gh100.png) | 1.1 三代芯片 | 完整 GH100 的计算区、L2、显存控制器与外部接口 |
| 2 | [gpc.png](images/gpc.png) | 1.1 三代芯片 | 从完整 GH100 到一个 SM 的资源展开 |
| 3 | [ultra.webp](images/ultra.webp) | 1.1 三代芯片 | Blackwell Ultra 的双裸片与外部接口 |
| 4 | [hbi.png](images/hbi.png) | 1.1 三代芯片 | 原代 Blackwell 裸片边缘的互联 |
| 5 | [rubin.webp](images/rubin.webp) | 1.1 三代芯片 | Rubin 双计算裸片、HBM 控制器和外部接口 |
| 6 | [generations.png](images/generations.png) | 1.1 三代芯片 | 从三代平台上的 GPU 模组看单颗 GPU 的裸片、显存与互联 |
| 7 | [dispatch.png](images/dispatch.png) | 1.2 任务分配 | 同一组 CTA 在独立调度和簇调度下的两种可能放置 |
| 8 | [workers.png](images/workers.png) | 1.2 任务分配 | 普通 Grid、持久化工作者与两次取消均成功的 CLC 示例 |
| 9 | [clc.png](images/clc.png) | 1.2 任务分配 | 异步取消与当前计算重叠的控制流 |
| 10 | [descriptor.webp](images/descriptor.webp) | 1.2 任务分配 | 相同张量布局下的专家描述符共享 |
| 11 | [grid.jpg](images/grid.jpg) | 2.1 DSM | 普通 Grid 与带有线程块簇的 Grid |
| 12 | [exchange.jpg](images/exchange.jpg) | 2.1 DSM | 经全局内存交换与簇内直接交换的路径 |
| 13 | [dsm.png](images/dsm.png) | 2.1 DSM | 四个 CTA 各写本地共享内存 |
| 14 | [cpc.png](images/cpc.png) | 2.1 DSM | 从 SM 间通信延迟推断的 GPC 内部分组 |
| 15 | [multicast.png](images/multicast.png) | 2.2 多播 | 同一列带的四个 CTA 各取自己的激活 |
| 16 | [shapes.png](images/shapes.png) | 2.2 多播 | 四个 CTA 的三种输出排布及单个 K 切片的唯一输入量 |
| 17 | [mask.png](images/mask.png) | 2.2 多播 | 沿输出行和列分发两种矩阵输入 |
| 18 | [latency.png](images/latency.png) | 3.1 存储分区 | V100、A100、H100 上的 GPC 与存储分区访问延迟 |
| 19 | [miss.png](images/miss.png) | 3.1 存储分区 | 同一笔全局读在 L2 命中和缺失时占用的资源 |
| 20 | [order.png](images/order.png) | 3.2 局部性 | 逐行与两行分组的 Tile 顺序 |
| 21 | [gain.png](images/gain.png) | 3.2 局部性 | H100 上分组与线性遍历的访存计数器对照 |
| 22 | [fabric.png](images/fabric.png) | 3.2 局部性 | 两个分区的本地请求与跨区请求 |
| 23 | [slice.png](images/slice.png) | 3.2 局部性 | 单个 L2 分片在不同请求源下的带宽分布 |
| 24 | [domains.webp](images/domains.webp) | 4.2 跨裸片 | Blackwell 两个局部性域的存储层次 |
| 25 | [remote.png](images/remote.png) | 4.2 跨裸片 | 从 Die 0 观察本地服务和跨裸片返回 |
| 26 | [locality.png](images/locality.png) | 4.2 跨裸片 | B300 的依赖加载、持续读写与跨裸片计数器 |
| 27 | [power.webp](images/power.webp) | 4.2 跨裸片 | 不同工作规模和功耗上限下的 MIG 局部化收益 |
| 28 | [host.webp](images/host.webp) | 5.1 基板 | 双路主机、PCIe Switch、网络接口与八卡 HGX 基板 |
| 29 | [boards.png](images/boards.png) | 5.1 基板 | 两代 HGX 基板上的 PCIe 管理与 NVLink 连接 |
| 30 | [boardpath.png](images/boardpath.png) | 5.1 基板 | HGX B200 上的一条跨卡写入路径 |
| 31 | [switch.png](images/switch.png) | 5.1 基板 | 第三代 NVSwitch 的端口、交叉开关与 SHARP 单元 |
| 32 | [io.png](images/io.png) | 5.1 基板 | 主机到 H100 SXM5 的 DMA 与 SM 访存路径 |
| 33 | [gbtray.png](images/gbtray.png) | 5.2 整柜 | GB200 计算托盘与九个交换托盘之间的实际连接 |
| 34 | [rack.png](images/rack.png) | 5.2 整柜 | GB200 NVL72 跨托盘写入。左侧为 NVIDIA 机柜正视图 [[20]](#ref-20) |
| 35 | [vrtray.webp](images/vrtray.webp) | 5.2 整柜 | Vera Rubin 计算托盘的 CPU、GPU、ConnectX-9 与 BlueField-4 |
| 36 | [vrpath.png](images/vrpath.png) | 5.2 整柜 | Vera Rubin 的两类通信出口 |
| 37 | [vrrack.png](images/vrrack.png) | 5.2 整柜 | Vera Rubin 的交换芯片位置与单个 NVLink 域 |
| 38 | [superpod.png](images/superpod.png) | 6.1 计算网 | DGX H100 SuperPOD 的 InfiniBand 计算网 |
| 39 | [pxn.png](images/pxn.png) | 6.1 计算网 | 同一对 GPU 直接跨 Rail 与借道 NVLink 的两条路径 |
| 40 | [planes.webp](images/planes.webp) | 6.2 SU | 三个 Vera Rubin NVL72 的双平面计算网络 |
| 41 | [dispatch-ep.webp](images/dispatch-ep.webp) | 6.2 SU | Hybrid-EP 的 Dispatch 数据通路 |
| 42 | [combine-ep.webp](images/combine-ep.webp) | 6.2 SU | Hybrid-EP 的 Combine 分层累加与回传 |

原图图号、出处与版权沿用上方资料和正文的配图说明。保留 GH100、三代平台、DSM、访存、双裸片、HGX、GB200 与 Rubin 的正视底图及透明标注。分区和跨片路径按服务位置讲解，交换机连线按逻辑端点计数，不从照片反推走线。

### 补图与实验位置

| 位置 | 文件 | 绘制依据与要求 |
|---|---|---|
| 导读 | atlas | 以 Rubin 官方 Figure 2、Ingrasys 托盘、ServeTheHome 交换托盘及 NVIDIA 机柜为底，标出 SM 到 9 SU 的包含关系 |
| 4.1 | package | 复用 B200 底图，分开请求和数据返回，标明控制器、PHY 与 HBM 的封装边界 |
| 5.1 | tp | HGX B200 对照列切分与行切分，分别追踪输出分片和待加和的部分结果 |
| 6.2 | cluster.webp | NVIDIA [Figure 17 原图](https://docs.nvidia.com/reference-architectures/_fern-files/_img/ec0201befd1f6f50fbdda37cc38a34835902e3137d29f9ef4f27d36eed176ef1.webp)，对照 Figure 16 核算两个平面的上行与下行 |
| 6.2 | fabrics | 区分 Scale-Up、计算、存储和管理流量，复用机柜正视图 |
| 7.1 | step | 以 TP 组、DP 组和分桶时间轴对照数据依赖，标明属于示例 |
| 7.2 实验 | pd | 对照本地 HBM 复用和跨柜 READ，虚线标控制，蓝线标有效载荷，复用 NVIDIA 和 Ingrasys 机柜及托盘素材 |
| 7.2 | nixl.svg | NVIDIA [How NIXL Works in Dynamo 原图](https://docs.nvidia.com/dynamo/_fern-files/dynamo.docs.buildwithfern.com/6fd35a6342b48e72848ff6db3871a4bcd4b67db2e8b668a367e153b18452e8f8/assets/img/nixl-pull-push.svg)，保留版权和许可，区分控制消息和 KV 方向 |
| 7.3 | moemap | 追踪共享专家、Top-16、Dispatch 与 Combine，按四个目标机柜标明 SU 归属 |

自绘图用 draw.io 分层保存，底图复用本节已有出处。七组交互依次放在 1.2 矩阵、2.2 簇、3.2 存储和视频、4.2 双裸片与端口、5.1 TP、6.2 专家分发、7 训练与推理。以离散访问或解析模型复算，不作设备实测。发布页验收图号、公式、引用、窄屏控件和依赖。
