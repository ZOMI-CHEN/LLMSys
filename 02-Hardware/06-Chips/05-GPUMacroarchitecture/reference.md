<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.5 GPU 宏架构

**大纲范围**　GPC、TPC、SM Cluster、全局任务调度；L2 Cache、HBM Interface、Memory Controller；NoC、Crossbar、GPU IO；以 NVIDIA Hopper、Blackwell、Rubin 为例分析架构演进

**贯穿模型写作切入点**　用模型中同一 GEMM 比较常驻权重或输出的读写量，再用 NoC 拓扑估算瓶颈。

## NoC、Mesh、Ring 与 Crossbar

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **课程** [Stanford CS144: Introduction to Computer Networking](<https://web.stanford.edu/class/cs144/>) — 按交换、路由与拥塞控制讲次定位网络原理，辅助讲解端到端网络基线。
- **源码教程** [BookSim 2.0: A Cycle-Accurate Interconnection Network Simulator](<https://github.com/booksim/booksim2>) — 原始实现。通过配置比较 mesh、torus、流控与路由。
- **论文** [In-Datacenter Performance Analysis of a Tensor Processing Unit](<https://arxiv.org/abs/1704.04760>) — 原始论文。读矩阵阵列、片上缓存、数据通路与工作负载分析。

## Weight Stationary 与 Output Stationary

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **论文** [In-Datacenter Performance Analysis of a Tensor Processing Unit](<https://arxiv.org/abs/1704.04760>) — 原始论文。读矩阵阵列、片上缓存、数据通路与工作负载分析。
- **论文** [Understanding Reuse, Performance, and Hardware Cost of DNN Dataflows](<https://arxiv.org/abs/1805.02566>) — 原始论文。对照数据复用、映射、带宽与利用率模型。
- **论文** [Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural Networks](<https://doi.org/10.1109/JSSC.2016.2616357>) — 原始论文。比较重用、数据搬运及 row-stationary dataflow。

## 关联章节

- [6.4 GPU 微架构](../04-GPUMicroarchitecture/reference.md)
- [8.2 易失性存储](../../08-Storage/02-VolatileMemory/reference.md)
