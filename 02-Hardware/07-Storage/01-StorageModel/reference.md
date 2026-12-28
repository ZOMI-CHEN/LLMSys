<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.1 存储介质与存储分层

## 本轮整合计划与依据

**图文分工**　章首页分层图保留八张设备与封装图，区分本地 NVMe 与 HBF 候选路径。用同一张负载表对照稠密权重带宽、稀疏访问延迟和任务恢复，DDR5 与 MRDIMM 的缓冲器图并排阅读。

**原课件对照**　ZOMI，[01Introduce.pdf，第 7–9 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/01Introduce.pdf#page=7)与[02Hardware.pdf，第 6–18 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/02Hardware.pdf#page=6)用于区分介质和设备。[05Challenge.pdf，第 19–34 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/05Challenge.pdf#page=19)的访问指标按 Little 定律重算，区分平均在途数和队列上限。章首页结合[05Challenge.pdf，第 15、23 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/05Challenge.pdf#page=15)组织业务回流和设备层次。

从权重、查表、历史状态的地址确定时刻出发。对照 DRAM 实物与布线、HBM 剖面与 CT、NAND 阵列与截面、SSD 控制器与通道。工序和拆解放入扩展阅读。用 Jetson Thor 模组手册 §2.8 的控制器路径，分别核算相机缓冲余量和动作推理帧预算。

---

**为什么大模型系统需要多种存储介质协同工作，而不是单纯增加 HBM 的容量和带宽？**

当前大纲有几个值得保留的地方：

- 将 SRAM、DRAM、NAND Flash 等传统介质压缩在同一节。
- 使用 N-gram Embedding 贯穿容量、带宽与随机访问延迟的分析。
- 区分训练、云端推理和边缘 AI 的存储架构。
- 已经考虑 Hot Chips 2026 的最新存储技术资料。

但是还有几个比较明显的问题：

1. **过于强调存储介质分类，缺少 AI 系统层面的存储硬件架构主线。**
2. **过于依赖 N-gram 案例。** N-gram 很适合说明新型存储需求，但无法完整代表权重、KV Cache、激活值、训练数据等访问特征。
3. **缺少真实产品的硬件架构图。** 应该让读者看到不同存储介质究竟位于 Die、Package、PCB、Server 还是 Rack 上。
4. **DDR、LPDDR、GDDR、HBM 的差异还不够深入。** 它们都属于 DRAM，但物理连接方式、带宽扩展方式和适用场景差异很大。
5. **缺少明确的实验规划。** 不应仅仅比较存储容量和带宽参数，而应该研究存储分层如何影响 AI 系统性能。

建议保留当前的章节名称：

# **7.1 存储介质与存储分层**

但将写作主线调整为：

**AI 存储需求 → 存储介质与硬件架构 → 存储分层与数据通路 → 不同 AI 系统的存储组合。**

# **二、建议的章节目录**

建议整篇文章控制在 **4 个二级标题**，不要再细分太多三级标题。

| 二级目录            | 核心内容                                  | 建议篇幅 |
| --------------- | ------------------------------------- | ---- |
| 1 AI 存储墙与分层架构   | 容量墙、带宽墙、延迟墙，AI 数据访问特征                 | 25%  |
| 2 存储介质与硬件架构     | SRAM、DRAM、DDR、LPDDR、GDDR、HBM、NAND、SSD | 35%  |
| 3 AI 存储分层与数据通路  | 芯片内、封装内、板卡内、服务器内的存储访问                 | 25%  |
| 4 不同 AI 系统的存储架构 | 训练集群、云端推理、边缘 AI                       | 15%  |

两个实验分别融入第 1 节和第 3 节，不单独设置实验章节。

# **三、具体章节规划与写作建议**

## **1 AI 存储墙与分层架构**

### **1.1 AI 模型带来的存储需求变化**

开篇不要介绍 SRAM、DRAM 的定义，也不要直接放一张传统存储金字塔。

应该首先解释 AI 系统中究竟需要存储什么，以及不同数据的访问特征为什么不一样。

建议开篇图：AI 工作负载中的存储对象及其核心约束。

重点讲清楚以下变化：

- Dense 模型：大规模权重读取与张量复用。
- MoE 模型：总容量与实际激活参数量解耦。
- N-gram Embedding：大容量存储、小粒度随机访问。
- 长上下文推理：KV Cache 持续增长。
- 多模态、视频生成和世界模型：大尺寸时空特征、Latent、激活值及训练数据。
- Diffusion 模型：多步迭代计算与权重、特征的反复复用。

这些内容不需要展开模型算法，而是从存储访问特征出发。

### **1.2 从带宽墙到容量墙、延迟墙**

传统的 Memory Wall 主要关注计算速度与内存访问速度的不匹配。

但当前 AI 系统至少面临四种不同的存储约束：

| 约束     | 典型 AI 工作负载             |
| ------ | ---------------------- |
| 容量墙    | MoE 全量专家、长上下文 KV Cache |
| 带宽墙    | 低 Batch Decode 权重读取    |
| 延迟墙    | N-gram 随机查表、细粒度数据访问    |
| 功耗与成本墙 | 超节点存储配置、边缘 AI          |

尤其应该说明：**容量大不代表带宽充足，带宽大也不代表随机访问延迟足够低。**

这一点是后续讲解 HBM、HBF、3D DRAM 及其他新型存储架构的基础。

原稿中的 N-gram 案例可以保留，但存在一个必须澄清的问题：

LLMSys-50B Dense 如果额外包含 80B 参数的 N-gram 表，需要明确 50B 指的是 Backbone 参数量，而非包含 Embedding 表的模型总参数量。LLMSys-500B-A40 也应统一参数统计口径，否则后续章节的容量计算会产生矛盾。

## **2 存储介质与硬件架构**

这是 7.1 最值得展开的内容，但不是去讲传统存储器的电路原理，而是讲清楚**不同存储介质如何构成 AI 芯片的存储子系统**。

### **2.1 片上 SRAM 与片外 DRAM**

[Nvidia Ampere vs. AMD RDNA 2: Battle of the Architectures | TechSpot](https://images.openai.com/static-rsc-4/8tx6Alc0plOD0aX5cw9bUXI-i_PFZ9-1tL56n2AUWju9PbglQIjXyUMitgZFVCsDd8ClZ8Fkb5YC2a8C60Tvqm9f6J1sh4JGUV6rrJEW6W9IKZyGxCjpS1fiAh8TULbq6MEw2SSzqgD9EkZuxZgJ6GQKGdt1rNoRGnQOeX2ktb8?purpose=inline)

GPU 片上存储层次

[Cortex-M3 | SoC Labs](https://images.openai.com/static-rsc-4/hx83h5YDTSJG8izQjgJ_I0SAATcesXTQKohoMPmxLD86S_Wt1O3vD466eEIsBqr4fKbNxZpVOeHmMguqvacdcGn7OG-HXNQ3pgs_cPUhjvEhBDT6s0GtSedZFq0AnuVPV_mca5O9xeLbepd8NBvBUKsyCT6lq5sJpcx0PhbR4RI?purpose=inline)

SRAM 芯片物理结构

建议只说明：

- Register File、SRAM Buffer、L1、L2 Cache 的位置与作用。
- Cache 与显式管理的 Scratchpad Buffer 的区别。
- 为什么 Tensor Core、NPU 计算阵列需要高带宽 SRAM。
- 为什么 SRAM 难以承载大规模模型权重。
- 从 DRAM 读取数据，如何通过片上 SRAM 提高数据复用率。

推荐直接引用 NVIDIA 的 [Controlling Data Movement to Boost Performance on Ampere Architecture](https://developer.nvidia.com/blog/controlling-data-movement-to-boost-performance-on-ampere-architecture/?utm_source=chatgpt.com) 中的 Figure 1、Figure 2，说明 Global Memory、L2、Shared Memory 和 Register 之间的数据搬移。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



不需要重新展开 6T SRAM、1T1C DRAM 的晶体管工作原理，也不需要详细介绍传统 CPU 的多级缓存一致性。

### **2.2 DDR、LPDDR、GDDR 与 HBM**

这是当前大纲需要重点强化的小节。

[データセンターのメモリ | Micron Technology Inc.](https://images.openai.com/static-rsc-4/AzulFbEZbfw6V2TV_ibbm_NPDOej3CqjAbVmzADCTxb4m3mBbTgIjQFdQ6S8neVF9ZtCmQkMuUlcKpeO2QjzrdrzOETAU54PKqPdmlclv4-tyeOk9vs6NCIRRinb-FjRt2zTR5GFZ8BmEelqLixSssIr8WgBvj3DGYq1t0GXQKA?purpose=inline)

**DDR**

主机内存与容量扩展

[LPDDR 元件 | Micron Technology Inc.](https://images.openai.com/static-rsc-4/2UV0m6gAmfaMVpaghGs6_djyJupwbiyRr-8o9DVa1fI-XXF1nxqoENs47VkeAQipmWDR7Fe-r5HKNOSLiRXjXGJFhXfkMKu-Y_A7yA5RZ9f4Hswpwwq1VSNenah-YFz5Sc9A1RlDLwd7J3eFPDifByna3Eg6c1UfCsd6pXas1XY?purpose=inline)

**LPDDR**

高能效与紧凑型存储系统

[Graphics memory | Micron Technology Inc.](https://images.openai.com/static-rsc-4/xgUUchfCHphoTJ_ydImZZgMu19gTr1XJW_bJJ9Sr8kOPNV-_1gBiHoFr2Sw7w7N3riD5usdMCuMJrTA0cj2xz_kuQozs4Fi5WbznpJ3l_cwXlXF80iKWyeyb5iFked1Ey0X1reaD2tnhJraDyRD5ls4gra53wrm_dBVgReB7xJ4?purpose=inline)

**GDDR**

板级高速设备内存

[GTC 2026: Micron und Samsung zeigen HBM4(E), SOCAMM2 und PCIe-6.0-SSDs - Hardwareluxx](https://images.openai.com/static-rsc-4/aAc_6-y7vZcs0qryEQE0CXl98sIJLjYLDVs9pYaF9LnhpkifnudHQmhnfY2S7TQHIFYXotHTN7NtgD7cMj6E8qEhVPsdrLT8hUIaC61f1iUyCBzz7pwo9wtEOYFqA_mLYxVmBK6BXvHP3RIynK8TytC1FPN3L5xOxpIrMr-Uq5A?purpose=inline)

**HBM**

封装内超宽接口存储

不能仅仅介绍 DDR5、LPDDR5X、GDDR7、HBM4 的速度参数。更重要的是对比它们如何实现带宽扩展：

写作示意：不同 DRAM 类型的物理连接与带宽扩展方式。正式正文优先使用厂商原始架构图。

这里建议保留一个统一的带宽计算公式：

\\[ B\_{\text{peak}}= \frac{N\_{\text{channel}}\times W\_{\text{channel}}\times R\_{\text{pin}}}{8} \\]

解释为什么 DDR、GDDR 与 HBM 即使都是 DRAM，也会因为接口位宽、引脚传输速率和通道数量不同而形成不同的容量与带宽组合。

特别需要纠正一种容易产生的印象：**LPDDR 并不只是边缘 AI 的低功耗内存。**

例如 NVIDIA Grace CPU 已经采用服务器级 LPDDR5X。其官方架构文章 Figure 3 专门比较了 HBM2e、DDR5 和 LPDDR5X 的容量、带宽、功耗与成本，非常适合本节引用。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



推荐原图：

- [Micron Memory 产品资料](https://www.micron.com/products/memory?utm_source=chatgpt.com)
- [NVIDIA Grace CPU 架构，Figure 3](https://developer.nvidia.com/blog/?p=52500\&utm_source=chatgpt.com)
- [Hot Chips 38：Evolving memory architectures for AI](https://hc2026.hotchips.org/?utm_source=chatgpt.com)

第三项值得重点保留。目前可以核实该教程确实出现在 Hot Chips 2026 官方议程中，但原稿所标注的第 3、7–11 页仍需根据下载后的原始 PPT 核实。

[image](https://www.google.com/s2/favicons?domain=https://hc2026.hotchips.org\&sz=32)

hc2026.hotchips.org



### **2.3 NAND Flash 与 SSD 架构**

[News - YMTC X3-9070: Neuer TLC-NAND aus China umgeht das Layer-Spiel | ComputerBase Forum](https://images.openai.com/static-rsc-4/deB-tgni-66l6qkc0fW8hhU_8awv3cZQ9q1BBTV2sD3D1mI-1jaXefD5Vf4aBHjzvk-9zN3QwjSSvN9PXuOL_DozYU2qDf9pg30syBC_W-XthbIeiuFNxp-AMcTzknjvLDx2q-VqkKA-woVLg8kRX_lbA49SHwbnS__HdPE0s1E?purpose=inline)

**3D NAND 微观结构**

[Micron Delivers World’s Most Advanced 176-Layer NAND Data Center SSD](https://images.openai.com/static-rsc-4/yG-bY2nSaxdXMMc3N9wX8LEkXEGek1AlZGK-YzO5jzb5NLXnXFm2LJTx_kluINu928sU_LFx8Y9QoR8YL43RjFEDqDje-AqAQjI-sNBOPb1kXN6jAxMfHong_MaQ4ByBCx1BhwqtcS1D3gLOk7KoffVSgr7J3Lb53n2zAIDTnBA?purpose=inline)

**企业级 SSD 内部硬件**

我建议把 NAND Flash 与 SSD 放在同一个小节，但必须区分三个概念：

- NAND 是存储介质。
- SSD 是由 NAND、控制器等构成的存储设备。
- NVMe 是访问存储设备的协议，而不是存储介质。

这一部分需要有一张真实 SSD PCB 图、一张 NAND 芯片结构图，以及一张 SSD Controller 硬件架构图。

重点解释：

- 为什么 NAND 可以获得远大于 DRAM 的容量。
- 为什么 SSD 顺序读取和随机读取性能差异明显。
- NAND Channel、Die 并行度如何提升吞吐量。
- FTL、页读写与块擦除为什么会影响访问延迟和写入寿命。
- SSD 能否承担模型权重、专家权重及 Embedding 的存储。

推荐使用：

- [Samsung FDP Whitepaper，第 3 页](https://download.semiconductor.samsung.com/resources/white-paper/FDP_Whitepaper_102423_Final_10130020004613.pdf?utm_source=chatgpt.com#page=3)：包含 Host、SSD Controller ASIC、NAND Channel、Die 和 Block 的内部架构图。

  [image](https://www.google.com/s2/favicons?domain=https://download.semiconductor.samsung.com\&sz=32)

  download.semiconductor.samsung.com

- [Samsung SSD 950 PRO Whitepaper，Figure 9](https://download.semiconductor.samsung.com/resources/white-paper/Samsung_SSD_950_PRO_White_paper.pdf?utm_source=chatgpt.com#page=12)：Planar NAND 与 V-NAND 的微观结构对比，适合说明垂直堆叠的原理，但不能当作最新一代 NAND 工艺图。

  [image](https://www.google.com/s2/favicons?domain=https://download.semiconductor.samsung.com\&sz=32)

  White Paper

- [Micron 9550 数据中心 SSD](https://www.micron.com/products/storage/ssd/data-center-ssd/9550-ssd?utm_source=chatgpt.com)：真实产品及性能资料。

  [image](https://www.google.com/s2/favicons?domain=https://www.micron.com\&sz=32)

  micron.com



不需要展开 NVMe 指令、ECC 算法、Flash 电压编程过程等传统技术细节。

## **3 AI 存储分层与数据通路**

我认为这是原稿中最缺失的部分，也是连接第五章芯片架构、第六章互联架构的关键。

建议构建一张贯穿全节的硬件架构主线图，不要只画传统的存储金字塔。

建议的技术主线图：以独立加速器服务器为例，串联存储介质、物理位置与硬件访问路径。不同产品可能采用直达传输、一致性访问或其他连接方式。

需要从四个层次说明：

- **Die 内部：** Register、SRAM、Cache、计算阵列。
- **Package 内部：** HBM、Memory Controller、封装互联。
- **Server 内部：** DDR、LPDDR、SSD、PCIe、C2C 互联。
- **Rack / 数据中心：** 分布式存储、网络存储。

基于架构图，进一步讲清楚三类典型访问路径：

1. 大块权重加载：SSD → DRAM → HBM。
2. 高频计算访问：HBM → SRAM → 计算阵列。
3. 大容量稀疏访问：Host Memory 或其他容量层 → 加速器。

注意这些是典型路径，并不是所有数据都必须经过 Host DRAM；可以提及 GPU Direct Storage，以及一致性 CPU-GPU 内存访问，但具体实现不在这里展开。

### **推荐真实硬件架构图**

[Nvidia Blackwell Ultra GB300. Najpotężniejszy układ AI trafia do produkcji](https://images.openai.com/static-rsc-4/KPgNqrA_b7M0b13roIAIgQA70qufrmHv60y3t0QR4mO7fEN7qwtrp8U65R58ZTeKsIRQsRS45HHIpFwCsRuoOjMWPcdrwXU0bEBjrEpdzqxfBcrvcm9PjfE4senuaWo1lIP35FaQN-vX6WofR6_0MLhxX6UA6UmVo0jRsdgcJ8U?purpose=inline)

**NVIDIA Grace Blackwell Ultra Superchip**

展示同一模块内 CPU、LPDDR5X、GPU 和 HBM3E 的真实物理布局。

[官方原图与文章](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



[NVIDIA DGX B200 (8× B200 SXM 180GB, 2× Xeon Platinum 8570, RAM 2TB) купить в Москве, Санкт-Петербурге с доставкой по России - цены](https://images.openai.com/static-rsc-4/3j1QUaBwYlLNiJGPuXw4f9gthUFbYbQZh_abIX9kp0JlpU9kE6lZzVkCwS3Y1TWSs5zxYk-bT97Jr1Lv41t9bww_ZlIYcWC9JEKFrqpRceO8dF_Q1XE8m5MMUYi42P6CYrcb0aaAedF639p3-vnmY8c5-hrWvOCmz_YG7PH7J5Y?purpose=inline)

**NVIDIA DGX B200**

同时呈现 GPU HBM、CPU DIMM、服务器 NVMe SSD 与存储网卡。

[官方硬件指南](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA DGX B200 User Guide



[FlexGen: 在单个GPU上高效运行大型语言模型 - 懂AI](https://images.openai.com/static-rsc-4/D_cOYJkiqDq36lHmupysNdKNIz4leGnAErMo64xEIF9hQ_CcH7ne5GDnMeNdvhWu_fzGPnIxT-v-rIfWbBxeXdIOed0o_zU6DcYbIq8Wr6fgBbyKLrC-c6LSRN_boCIOdvXZutlkOfi46Bi3F4aQrwWzsKHQ9XXvVZC8qfz3dYc?purpose=inline)

**FlexGen 论文**

说明 GPU、CPU、Disk 三层存储如何协同承载模型权重和运行时缓存。

[ICML 2023 论文原文](https://proceedings.mlr.press/v202/sheng23a.html?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press



FlexGen 适合作为分层存储的经典案例，但它主要针对延迟不敏感的大 Batch 离线推理，不应该用来证明 SSD Offloading 一定适用于低延迟在线推理。

## **4 不同 AI 系统的存储架构**

不建议再用一个很大的表格比较训练、推理和边缘部署，而应该画三张实际硬件架构图，让读者直观理解为什么会采用不同的存储组合。

训练集群

数据集、训练状态、激活值、Checkpoint

云端推理

模型权重、MoE 专家、KV Cache、Embedding

边缘 AI

共享系统内存、模型权重、多模态运行时数据三种典型存储组合，实际访问路径和数据驻留位置取决于具体硬件与工作负载。

### **4.1 AI 训练集群**

着重说明：

- 数据存储如何持续给加速器供数。
- 权重、梯度、优化器状态和激活值的容量需求。
- Checkpoint 为什么会产生突发性的存储写入压力。

可以引用 MLPerf Storage 的实际基准结果。值得注意的是，2026 年发布的 MLPerf Storage v3.0 已经在训练、Checkpoint 的基础上增加 KV Cache 和向量数据库测试，反映了 AI 存储正在从训练数据供给向推理运行时数据管理扩展。

[image](https://www.google.com/s2/favicons?domain=https://mlcommons.org\&sz=32)

MLCommons



### **4.2 云端推理系统**

着重说明：

- Prefill 和 Decode 对存储带宽的不同要求。
- HBM 容量如何影响模型规模、Batch 和 KV Cache。
- MoE、N-gram Embedding 为什么需要更大的容量层。
- HBM、Host DRAM 和 SSD 的分层组合。

这是引出 7.2 新型 AI 存储架构的关键。

### **4.3 边缘 AI 系统**

[NVIDIA Jetson AGX Thor Developer Kit - Edge AI and Robotics Platform  – ThinkRobotics.com](https://images.openai.com/static-rsc-4/KRiRa0qiuIy20kGEhiOEXEX4DbxLTkfnssRUmkVz_8u6bTiyIkHN64X3z-WGRp76PgSSESosfi7-WKPIgztvx-XutUhza59ZylfNNaijGnDfS-N3MgFELEDCc0potQGCN-Mz0w3oVeYq6L2YWdd8tg1mzKVO7lkmsJKcSEKZo5g?purpose=inline)

**Jetson AGX Thor**

128 GB LPDDR5X，273 GB/s 内存带宽，是高端物理 AI 和边缘生成式 AI 存储架构的一个真实案例。

[官方产品规格](https://www.nvidia.com/en-gb/autonomous-machines/embedded-systems/jetson-thor/?utm_source=chatgpt.com)&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nvidia.com\&sz=32)

NVIDIA



这里主要说明 SoC 的共享内存架构，以及 CPU、GPU/NPU、ISP、视频编解码模块之间如何共享内存带宽。

特别是多模态、VLA、机器人和世界模型场景，不能只讨论 LLM 权重，还需要考虑摄像头数据、时空特征和其他实时任务对共享内存系统的竞争。

# **四、两个仿真实验设计**

我建议本节只保留两个实验，分别研究**大块连续访问**和**小块随机访问**，形成完整的技术对比。

## **实验一：存储容量与连续加载带宽的关系**

融入「1 AI 存储墙与分层架构」。

采用 LLMSys-50B Dense、LLMSys-500B-A40，以及 80B 参数 N-gram Embedding 作为贯穿案例。

研究以下问题：

- 不同数据精度下，模型需要多大的存储容量？
- 哪些数据可以完全驻留于设备内存？
- 模型启动加载受哪一级存储及互联链路限制？
- 增加 SSD 带宽后，性能瓶颈是否会转移至 PCIe 或其他链路？

核心计算：

\\[ T\_{\text{load}}\geq \frac{D}{B\_{\text{bottleneck}}} \\]

其中有效瓶颈带宽需要同时考虑存储介质、访问链路和接收端，不能简单地采用 HBM 峰值带宽。

### **80B N-gram Embedding 连续加载实验**

BF16INT8INT4

# **160 GB**

理论表容量

不同端到端有效带宽下的理想加载时间（秒）

10 GB/s

16.00 s

25 GB/s

6.40 s

100 GB/s

1.60 s

500 GB/s

0.32 s

1,000 GB/s

0.16 s

理论下界示意，未计入量化元数据、解码、初始化、调度和传输启动开销；带宽为假设值，并非产品实测值。

正式实验中建议输出三张图：

- **堆叠柱状图：** 不同模型与不同精度下的存储容量构成。
- **加载时间曲线：** 有效传输带宽与模型加载时间的关系。
- **瓶颈热力图：** SSD 带宽与主机—加速器链路带宽变化时，端到端加载时间及瓶颈位置。

不需要实际加载 500B 模型，通过参数化仿真即可完成。

## **实验二：随机访问粒度与存储分层的关系**

融入「3 AI 存储分层与数据通路」。

原稿中 80B N-gram 表的案例非常适合这个实验：

- BF16 全表容量：160 GB。
- 每次查找 4 行，每行 1024 字节。
- 每 Token 有效读取量：4096 字节。

但是，**读取四行不等于发起一次连续的 4 KB 读取**。

如果四行分布在不同地址，而下层设备只能按照 4 KB 的逻辑粒度访问，则可能产生四次独立读取。

访问放大示意：假设四行独立且未命中缓存，实际 NAND 内部的物理读取粒度还可能不同。每个独立请求的读取粒度

1 KB4 KB16 KB

实际读取量 / Token

# **16 KB**

读取放大倍数

# **4×**

在实验中增加以下变量：

- 请求并发度与 Queue Depth。
- 存储随机访问延迟。
- 缓存命中率。
- 访问粒度与读取放大。
- 预取窗口及不同存储层间的搬移带宽。

实验最终输出：

1. **并发度—有效随机读取吞吐量曲线。**
2. **缓存命中率—平均访问延迟及 P99 延迟曲线。**
3. **不同存储分层方案的访问路径和等待时间对比图。**

这个实验的依据可以结合 Engram 论文，其确定性寻址特征使 Host Memory 预取成为可能。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org

&#x20;不过参考模型中的 80B 表及四行查找参数应明确为 LLMSys 自定义设定，而非直接来自论文。



通过这两个实验，读者就可以理解为什么**同一个模型的不同数据结构，可能需要完全不同的存储介质**。

# **五、与后续章节的边界**

按照新规划，7.1 应该负责建立整章的基础知识框架，而不是提前消耗后面章节的内容。

| 技术内容                  | 7.1 讲解深度     |
| --------------------- | ------------ |
| SRAM、DRAM、NAND        | 基础架构与访问特性    |
| DDR、LPDDR、GDDR、HBM    | 物理组织、带宽及系统选型 |
| HBM Base Die、HBM 堆叠技术 | 留给 7.2       |
| HBF、3D DRAM、混合键合存储    | 留给 7.2       |
| 近存计算、存算一体             | 引用第五章，不重复    |
| PCIe、CXL、C2C          | 作为访问链路，引用第六章 |
| 权重与专家分层管理             | 只说明需求，留给专门章节 |
| KV Cache 分层与调度        | 只说明容量与访问特征   |
| 分布式数据存储               | 只说明系统层次      |

另外，Hot Chips 38 的存储专题还包含以下三项值得放到 7.2，而不是 7.1 展开的内容：

- Samsung：HBM Base Die 与先进逻辑工艺。
- D-Matrix、Meta：3D DRAM based Accelerator for Generative Inference。
- Oxmiq Labs、PRAXMATI：HBF in AI Compute — A System Architect’s View。

  [image](https://www.google.com/s2/favicons?domain=https://hc2026.hotchips.org\&sz=32)

  hc2026.hotchips.org



# **六、图文规划**

整篇文章建议配置 **12～15 张图**，包括：

- 2 张 AI 存储需求与系统分层主线图。
- 4 张不同存储介质的真实产品图及微观架构图。
- 2 张 DRAM 与 SSD 的核心硬件结构图。
- 3 张训练、云端推理、边缘 AI 的真实系统架构图。
- 2～4 张实验曲线或组合可视化图。

其中至少一半应该来自原始论文、厂商 Whitepaper、官方产品文档和 Hot Chips，而不是自行绘制的抽象流程图。上文展示的图片用于选图方向参考，正式撰写时应从对应原始出处定位并核实图片及使用许可。

# **七、可以直接交给 Codex 的修改指令**

请重新规划 LLMSys 第七章 7.1《存储介质与存储分层》的 reference.md，并根据新的技术主线开展后续正文撰写。

**一、章节定位**

本节不是传统计算机存储原理教程，而是从大模型系统、多模态、视频生成、语音生成、Diffusion、世界模型和边缘 AI 的实际工作负载出发，介绍存储介质、硬件组织、分层架构和数据访问路径。

**二、调整目录**

## 1 AI 存储墙与分层架构

### 1.1 AI 模型的存储对象与访问特征

### 1.2 存储容量墙、带宽墙与延迟墙

## 2 存储介质与硬件架构

### 2.1 片上 SRAM 与片外 DRAM

### 2.2 DDR、LPDDR、GDDR 与 HBM

### 2.3 NAND Flash 与 SSD 架构

## 3 AI 存储分层与数据通路

### 3.1 芯片、封装、板卡与服务器存储架构

### 3.2 连续数据搬移与小粒度随机访问

## 4 不同 AI 系统的存储架构

### 4.1 AI 训练集群

### 4.2 云端推理系统

### 4.3 边缘 AI 系统

**三、技术要求**

1. 压缩传统 SRAM、DRAM、NAND 电路原理，重点说明不同存储介质的物理位置、连接方式、容量、带宽、延迟和访问粒度。
2. 使用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为贯穿模型，明确 Backbone 与 N-gram 表的参数统计口径。
3. 不局限于 LLM，补充视频、Diffusion、世界模型等工作负载的存储访问特征。
4. 从 Compute Die、Package、PCB、Server、Rack 五个层次串联芯片、互联与存储知识。
5. 重点解释 DDR、LPDDR、GDDR、HBM 的硬件组织及带宽扩展方式，而不是罗列历代协议参数。
6. HBF、3D DRAM、先进 HBM Base Die 等新型存储技术留给 7.2 深入展开。

**四、原图要求**

优先引用 Hot Chips 38 Micron 存储教程、NVIDIA Grace 内存架构对比图、Grace Blackwell Ultra Superchip 产品图、DGX B200 硬件图、Jetson Thor 产品资料、Samsung NAND 微观架构及 SSD Controller 原图、Micron SSD 产品资料、FlexGen 和 Engram 论文原图。

核实原始资料、图号、版本、图注及使用许可。减少自行绘制的通用流程图，避免大量参数对比表格。

**五、实验要求**

仅保留两个参数化实验，并融入正文：

- 实验一：模型存储容量、不同数据精度、加载时间及链路带宽瓶颈。输出容量堆叠图、加载时间曲线和瓶颈热力图。
- 实验二：N-gram 随机查询、访问粒度、并发度、缓存命中率和读取放大。输出随机访问数据路径图、有效带宽曲线及访问延迟曲线。

区分理论峰值、持续有效带宽、仿真结果和真实产品实测结果，不得混用不同测试条件的参数。

先完成 reference.md 和章节 PLAN，经过确认后再进入正文撰写。保留已有可信参考资料，避免无必要地扩大章节篇幅。
