<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.9 大模型存算芯片架构

**大纲范围**　异构计算：NPU+CIM+PIM、HBM-PIM、DRAM-PIM、3D NAND-CIM；权重驻留、KV Cache、MoE 专家映射、Prefill/Decode 数据流；软硬件协同与设计空间探索；H2-LLM、AccelCIM、DIAMoND；参考模型的算力、容量、带宽与能效分析

1）关于1.2 NPU、CIM 与 PIM 异构计算架构，你上面的理解不对，有了CIM应该就不需要NPU了，CIM是实现较高计算并行度和矩阵复用率的操作。2）1.3 存储层级与权重驻留，有了CIM之后，需要SRAM，但是可能不需要HBM了，可以是DDR，可以是HBF。

我通读了你上传的 `reference.md`，并与当前 [5.9 在线正文](https://zomi-chen.github.io/LLMSys/02-Hardware/05-Chips/09-LLMCIM/section.html?utm_source=chatgpt.com) 进行了核对。

**我的结论是：目前这篇文章的系统分析质量不错，但与“大模型存算芯片架构”这个标题不够匹配，需要进行一次结构性的调整。**

当前稿件中的权重驻留、广播归约、算术强度、Prefill/Decode、MoE 专家映射和算子迁移都值得保留。不过，文章尚未真正围绕存算芯片的硬件架构展开。

尤其是：

- 后摩智能只有 SRAM-CIM 与 3D-CIM 技术概念图，没有深入介绍 M30、M50 等实际芯片架构。
- 缺少 d-Matrix Corsair 的完整 Chiplet、存储层级和多芯互联架构。
- H²-LLM 仅引用了部分混合键合架构，没有完整介绍其软硬件协同。
- 大纲中已经提出 AccelCIM、DIAMoND，但现有正文尚未充分展开。
- NPU+CIM+PIM 异构计算没有形成完整的芯片级数据通路。
- 目前开篇的 360 MiB 权重读取案例很好，但其篇幅比真正的芯片架构介绍还重。

我对当前稿件的评价是：

| 评价维度          | 得分     |
| ------------- | ------ |
| 系统性能分析        | 9/10   |
| 大模型工作负载分析     | 8.5/10 |
| 实际芯片架构        | 5/10   |
| 原始硬件架构图       | 6/10   |
| 与 5.7、5.8 的衔接 | 7/10   |
| 章节整体定位        | 6.5/10 |

**建议保留现有稿件有价值的系统分析，但将它们重新组织到实际芯片架构、模型映射和软硬件协同的技术主线中。**

# **一、重新确定 5.9 的技术定位**

5.7、5.8 和 5.9 应该形成完整的存算技术知识体系。

### **5.7 存算一体计算原理**

**存储单元怎样参与计算？**

存储介质、模拟存算、数字存算、近存计算、存算基本原理

### **5.8 数字存算计算架构**

**计算阵列怎样实现高效、高精度矩阵运算？**

Bitcell、Macro、整数 MAC、浮点 MAC、MXINT、加法树与 Core

### **5.9 大模型存算芯片架构**

**怎样将存算单元组织成能够高效运行大模型的芯片与系统？**

SoC、Chiplet、存储层级、3D 封装、异构引擎、模型映射、多芯互联与软件栈

5.9 不再重复解释单个 SRAM Bitcell、整数部分积、浮点尾数乘法、MXINT 数值编码等内容。

它需要站在真正的芯片设计者角度，回答以下问题：

1. 数百个存算 Macro 怎样组成完整的 AI 芯片？
2. 几十 MB 或几 GB 的 SRAM 怎样支持几十到几百 GB 的模型权重？
3. 存算阵列之外，DMA、NoC、向量单元、特殊函数单元分别承担什么任务？
4. Prefill、Decode、KV Cache 和 MoE 专家怎样映射到不同计算单元？
5. 2D SRAM-CIM、3D-CIM、DRAM-PIM、NAND-CIM 分别解决哪些系统瓶颈？
6. 多芯片怎样扩展模型容量、计算能力、内存带宽及通信能力？
7. 编译器与运行时怎样发挥这些硬件资源的实际效率？

# **二、建议的完整三级目录**

建议使用 5 个二级目录、16 个三级目录。不限制必须在 8000 字以内，以讲透架构和数据通路为原则。

| 二级目录                | 三级目录                              |
| ------------------- | --------------------------------- |
| **1. 大模型存算芯片的体系结构** | 1.1 大模型计算与存储需求                    |
|                     | 1.2 NPU、CIM 与 PIM 异构计算架构          |
|                     | 1.3 存储层级与权重驻留                     |
| **2. SRAM 存算芯片架构**  | 2.1 后摩智能 M30/M50 存算芯片             |
|                     | 2.2 d-Matrix Corsair 数字存算 Chiplet |
|                     | 2.3 多芯互联与计算扩展                     |
| **3. 三维存算与异构存储架构**  | 3.1 DRAM-PIM 与 HBM-PIM            |
|                     | 3.2 Hybrid Bonding 与 3D-CIM       |
|                     | 3.3 NAND-CIM 与异构存储计算              |
| **4. 大模型映射与异构数据流**  | 4.1 Prefill 与 Decode 计算映射         |
|                     | 4.2 KV Cache 与 Attention 数据流      |
|                     | 4.3 MoE 专家驻留及动态调度                 |
|                     | 4.4 多模态、视频、语音与世界模型                |
| **5. 软硬件协同与系统性能**   | 5.1 编译器、运行时与算子融合                  |
|                     | 5.2 存算芯片设计空间探索                    |
|                     | 5.3 大模型端到端性能与能效分析                 |

我认为最合理的变化，是让第二、第三部分成为硬件架构的主体，让第四、第五部分承担你现有稿件中质量比较高的模型映射和性能建模。

# **三、逐节规划与写作建议**

## **1. 大模型存算芯片的体系结构**

### **1.1 大模型计算与存储需求**

这一小节保留现有 360 MiB 权重投影案例，但应该更快进入芯片架构问题。

建议直接使用全书的两个参考模型，对比大模型的容量需求。

### **模型权重容量与计算精度的关系**

仅计算权重容量，不包含 KV Cache、量化元数据、运行时缓冲及冗余。

50B Dense

500B-A40 MoE

0 GB300 GB600 GB900 GB1200 GBBF16INT8 / FP84 bit

按十进制 GB 计算。MX 格式等实际存储格式还需要计入块尺度和其他元数据。

通过这个案例引出一个关键问题：

**为什么芯片内部拥有高能效的 SRAM-CIM 计算阵列，却不能直接容纳完整的大模型？**

因为存算阵列面临两个不同层次的约束：

- **计算侧约束**：MAC 算力、计算阵列利用率、计算能耗。
- **存储侧约束**：权重容量、权重装载速度、KV Cache 容量及数据传输能耗。

这里应当强调，SRAM-CIM 解决了局部权重访问与计算之间的数据搬运问题，但不代表大模型的外部存储访问全部消失。

### **1.2 NPU、CIM 与 PIM 异构计算架构**

建议增加一张贯穿全篇的通用大模型存算芯片架构图。

**主机 CPU / AI Runtime**

模型调度 · 指令下发 · 设备管理

**AI 加速芯片 SoC / Logic Die**

**控制器、DMA、全局缓冲与 NoC**

**NPU**

GEMM高复用矩阵计算

**CIM**

Weight MAC局部权重驻留

**VPU / SFU**

非矩阵计算向量及特殊函数

**DRAM / HBM / LPDDR**

权重、激活、KV Cache

**PIM / NMP**

Bank 附近的数据处理

**NAND Flash / SSD**

模型库存储、冷数据及可选近存计算

通用异构架构示意，不代表任何一款具体芯片。实际产品可以只采用其中部分计算引擎。

重点说明不同计算引擎的职责：

- CIM：承担固定权重相关矩阵计算，降低局部数据搬运。
- NPU：承担需要较高计算并行度和矩阵复用率的操作。
- PIM/NMP：处理靠近大容量存储的数据访问密集型操作。
- VPU/SFU：执行 Softmax、Normalization、Activation、RoPE 等非矩阵计算。

不要把这种分工写成唯一方案。不同芯片和不同工作负载可以选择不同映射方式。

### **1.3 存储层级与权重驻留**

现有正文中的权重驻留、算术强度、权重复用次数 \\(R\\) 都很有价值，建议放到这里建立统一的系统模型。

存算芯片的逻辑存储层级。越靠近计算阵列，通常访问延迟越低、局部带宽越高，但容量与扩展能力受到限制。

这里需要区分三个经常被混淆的概念：

1. 模型权重已经驻留在设备内存。
2. 某一层的权重已经驻留在片上 SRAM。
3. 当前计算分块的权重已经驻留在 CIM Macro。

这三个层次的权重装载成本和复用周期完全不同。

建议将现有 1.1 的 5121 倍接口流量差异明确限定为特定接口、权重已经置于存储侧的教学实验，而不是实际芯片整体数据搬运降低 5121 倍。

# **四、SRAM 存算芯片架构**

这是当前稿件中最缺失、也是我建议重点撰写的部分。

建议选择**后摩智能与 d-Matrix 两家作为全文主要产业案例**，分别体现端边大模型存算芯片与面向高性能推理服务的 Chiplet 架构。

## **2.1 后摩智能 M30/M50 存算芯片**

### **（1）从存算 Macro 到完整 SoC**

[后摩漫界®M30 | 存算一体·后摩智能科技有限公司](https://images.openai.com/static-rsc-4/A9GsTScM_9OvkdikJfUs67LEzd1ckzQw9n3bV8LaTfbyh7LOQF98DKU-xvSVmPIxGwa12Oa4pvuwadQVV0ETlG1EmGqkvd3KnKeRVmCeJrkEvFMdRxg98LMbkvpmc8gzW5F8yqxp7bk9UumEwwasAGbWNwCdS0MD-KBfFl-2aVI?purpose=inline)

**后摩漫界 M30**

[Exclusive Interview with Wu Qiang of Houmo Intelligence: The Daring Transition from Scientist to Entrepreneur](https://images.openai.com/static-rsc-4/fU6ksOY9M6YSR3XCOdQCOhkjG0318K1LPCWHmkh2sCP4oIudl9TPgahxVAvRy4cbfM4Vzrd_dwE8ZnFOSTNRfn8gvGO5qppg3cpNpOSy16Yfj1VYMNnroterGJyBDh3ayNnstdn_HNw2j3kMirVseDI4MjpQ5kcQHlTUKERCDsQ?purpose=inline)

**后摩漫界 M50**

我在后摩官方开发者文档中找到了两张非常适合这一节的真实架构图。**这一点比当前 reference 仅引用后摩官网概念图更加有价值。**

第一张是 M50 的完整系统框图：

\- [M50 芯片产品简介：1.1 系统框图，图 1.1](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/intro/index.html?utm_source=chatgpt.com)

第二张是 IPU 内部处理器架构图：

\- [PostMo-Runtime 运行时用户指南：硬件特性，图 12 IPU 处理器架构](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/2_func/hardware.html?utm_source=chatgpt.com)

官方文档披露 M50 单个 SoC 最多包含两个 IPU，每个 IPU 由四个 Tile 组成，Tile 内包含 CPU、Tensor Engine、SFU、Vector Processor、DMA 和共享存储控制器等模块。

[image](https://www.google.com/s2/favicons?domain=https://developer.houmoai.com\&sz=32)

M50 芯片产品简介 1.0.0 文档+1



建议结合这两张原始架构图，按照以下层次展开：

### **M50 SoC**

LPDDR · PCIe · HM-Link · 系统控制

IPU 0

Tile 0

Tile 1

Tile 2

Tile 3

IPU 1

Tile 0

Tile 1

Tile 2

Tile 3

#### **单个 Tile 内部模块**

CPU

Tensor Engine

SFU

Vector Processor

DMA

Shared Memory

依据公开文档整理的层级示意，非官方完整物理架构图。正式正文应使用官方图 1.1 和图 12。

重点说明：

- 一条大模型计算任务如何被分派到 IPU 和 Tile。
- Tensor Engine 与存算计算的关系。
- SFU、Vector Processor 如何配合矩阵计算。
- DMA 怎样组织内存与片上存储之间的数据传输。
- 多 Tile 怎样独立处理任务或共同完成一次计算。

### **（2）第二代 SRAM-CIM 双端口存算架构**

这是后摩 M50 与 5.8 最重要的技术连接点。

官方资料提到第二代 SRAM-CIM 双端口设计支持权重加载与矩阵计算并行，并通过天璇 IPU 架构支持弹性计算。

[image](https://www.google.com/s2/favicons?domain=https://www.houmoai.com\&sz=32)

存算一体·后摩智能科技有限公司



建议重点讲解：

- 普通存算阵列为什么容易受到权重更新限制。
- 双端口或相应缓冲组织怎样减少计算单元等待。
- 权重加载、矩阵计算和部分和输出怎样形成流水。
- 弹性计算怎样针对不同矩阵形状调整资源使用。

这里应使用 5.8 已经讲解过的权重更新时序作为基础，但重点转换为完整芯片的利用率分析。

对于公开资料中没有披露的内部阵列规模、Bank 数量、具体流水线和调度算法，不应该让 Codex 自行推测。

### **（3）芯片的计算与存储能力**

### **后摩 M50 公开规格**

# **160 TOPS**

最高弹性算力

# **100 TFLOPS**

bFP16 最高算力

# **48 GB**

最大外部内存容量

# **153.6 GB/s**

峰值 LPDDR5 带宽

来源：M50 官方芯片产品简介。以上为公开峰值或最大支持规格，不代表所有板卡配置及模型实测性能。

官方文档还披露了六个独立的 32-bit LPDDR5 通道，以及 INT8、INT16、bFP16、bFP24 等数据类型支持。

[image](https://www.google.com/s2/favicons?domain=https://developer.houmoai.com\&sz=32)

M50 芯片产品简介 1.0.0 文档



这里可以进行一个非常有价值的硬件分析：外部内存带宽怎样由通道数量、位宽和传输速率决定。

\\[ BW=6\times\frac{32}{8}\times6.4 =153.6\ \mathrm{GB/s} \\]

然后结合 LLMSys-50B 的权重容量分析模型存放、量化、KV Cache 和实际运行空间。

注意，不能因为 50B 的理想 4-bit 权重仅占 25 GB，就直接认为某款 48 GB 芯片一定能够完整支持该模型；仍需要核对算子、量化格式、运行时空间及软件适配。

也不应将 M50 的 bFP16 直接等同于上一节的 OCP MXINT8，除非有公开的具体编码和硬件实现资料。

## **2.2 d-Matrix Corsair 数字存算 Chiplet**

5.8 已经讲了 Corsair 的 DIMC Macro 和 MXINT 数据通路。5.9 应当完整展开它的芯片架构。

[d-Matrix Corsair In-Memory Computing For AI Inference at Hot Chips 2025 - ServeTheHome](https://images.openai.com/static-rsc-4/S9b-9Wk-DjJa93ubivLv1Lcd3iLUw9ewM4hulXxxK-xCKN6pTDgvVztIEUaAlenjgn6Y6OFJGto6fijCqVRsLPdozJDgKynKntYG2snAz3gUsmuTsC16Nhjou23I0CKLHaSIlJmw0DMGHuNI2NdiygNHP9m23C1iGtNjn_gNaXw?purpose=inline)

[servethehome.com](https://www.servethehome.com/d-matrix-corsair-in-memory-computing-for-ai-inference-at-hot-chips-2025/?utm_source=chatgpt.com)

建议主要使用 d-Matrix 在 Hot Chips 2025 的原始技术报告：

[CORSAIR: An In-Memory Computing Chiplet Architecture for Inference-Time Compute Acceleration](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com)

### **（1）Chiplet、Quad、Slice、Core 的层级**

重点引用 [原始报告第 12 页](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com#page=12)。

**Corsair Chiplet**

全局 RISC-V、LPDDR、PCIe、D2D

**Quad 0**

Slice 0

C0

C1

GM

Slice 1

C0

C1

GM

Slice 2

C0

C1

GM

Slice 3

C0

C1

GM

**Quad 1**

Slice 0

C0

C1

GM

Slice 1

C0

C1

GM

Slice 2

C0

C1

GM

Slice 3

C0

C1

GM

**Quad 2**

Slice 0

C0

C1

GM

Slice 1

C0

C1

GM

Slice 2

C0

C1

GM

Slice 3

C0

C1

GM

**Quad 3**

Slice 0

C0

C1

GM

Slice 1

C0

C1

GM

Slice 2

C0

C1

GM

Slice 3

C0

C1

GM

依据 Hot Chips 2025 第 12 页公开层级关系整理。

其公开架构包含 4 个 Quad，每个 Quad 包含 4 个 Slice，每个 Slice 由两个共享全局存储资源的 Core 组成。

[image](https://www.google.com/s2/favicons?domain=https://hc2025.hotchips.org\&sz=32)

hc2025.hotchips.org



重点讲清楚层级之间怎样进行任务控制和数据分发：

- 全局 RISC-V 如何与局部控制器及指令分派单元协作。
- Slice 内部两个 Core 怎样共享存储。
- 各 Core 怎样接收激活、权重和量化尺度。
- DIMC 的局部结果怎样被归约、重新编码并写回。

### **（2）Stash、Global Memory 和 LPDDR**

[Memory System: Global Memory, Stash, and LPDDR - ServeTheHome](https://images.openai.com/static-rsc-4/tt4h64PHGKOUAicy3wRspshOHYwWw8zJ7IJTNQ6bXoczmQcYEqb9cNJmstUhy51lm-H2yCRnzGEBZjMxfoOMT4ZmS4uqNRQl00MkjgQy9di6_X_X6KHE9pKUC8olkyZ0Gs7jG9xQYlz2tLql9MJYJGE23ZABui6F8bsWpKrU_88?purpose=inline)

[servethehome.com](https://www.servethehome.com/d-matrix-corsair-in-memory-computing-for-ai-inference-at-hot-chips-2025/24_dmatrix_bhoja_final-17/?utm_source=chatgpt.com)

建议引用 [原始报告第 17 页](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com#page=17)。

这张原图尤其适合说明存算芯片并非只有 CIM 阵列，而是具有完整且复杂的存储体系。

- **Stash SRAM**：主要承担权重存储。
- **Global Memory**：承担激活等数据存储。
- **DIMC**：完成局部矩阵计算。
- **LPDDR**：用于更大容量及相关数据保留。
- **DMA / Data Reshape Engine**：负责数据传输、转置和张量布局变换。

这些硬件模块与数据路径在官方报告中均有披露。

[image](https://www.google.com/s2/favicons?domain=https://hc2025.hotchips.org\&sz=32)

hc2025.hotchips.org



我建议将这一节写到与之前 GPU Hopper、Blackwell 和昇腾 NPU 架构相同的硬件分析深度，而不是只介绍 DIMC 的峰值算力。

## **2.3 多芯互联与计算扩展**

将后摩与 d-Matrix 的多芯架构放在一起对照，是一个很好的系统级案例。

[最高能效比！他又死磕“存算一体”2年，拿出全新端边大模型AI芯片 - 智源社区](https://images.openai.com/static-rsc-4/GxavT0HRJbjUTMHGkrUahQMO4scS20VULdmwfIr9IKRE8ZfnIafejgoYoW1RnrrVW_PVuITnLEUlWgrTrUDdEYZx6xiIS7LKELS5hX7AUXvxI29mJGRk5vfrsrSXzvnY1XTOAnAH4HMRQiCLaUq5pzNDUL0VPpIWhw3JGY5bBHo?purpose=inline)

**后摩多芯加速产品**

关注 HM-Link、各芯片内存与模型分片。

[Card Level Scaleup: 16 Chiplet Hierarchical All-to-All - ServeTheHome](https://images.openai.com/static-rsc-4/4vTmqZ8dKfnfskLiqCaNBxxcaPn3iV2YhXL4yB9cInOgIrVKYPf0_dFPB-KbbiFRulTT2IzrP_hdt42zt1Mor2ifpnxkgANVylPOAzqCLVrHacIb0i86Z2yOTB11xMpAjUC9XAfUS2vuTkcFRPxAQOCiqcwr2qZjolwxhBT6xvY?purpose=inline)

**Corsair 多 Chiplet 架构**

关注 D2D、封装内互联、卡间及节点扩展。

推荐原始资料：

- [后摩 M50 官方芯片功能介绍](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/latest/chip-manuals/M50_chip_introduction/functions/index.html?utm_source=chatgpt.com)，重点查看 HM-Link、PCIe。
- [后摩 LQ50 Duo 双芯板卡官方文档](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-duo-m.2/LQ50_DUO_M.2_product_introduction/intro/index.html?utm_source=chatgpt.com)。
- [Corsair Hot Chips 2025 第 19～22 页](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com#page=19)。

Corsair 的公开设计从封装内多个 Chiplet 进一步扩展到卡间及机架，并结合张量并行、流水线并行及专家并行。

[image](https://www.google.com/s2/favicons?domain=https://hc2025.hotchips.org\&sz=32)

hc2025.hotchips.org+1



这里可以把现有 reference 中写得不错的 K 维与 N 维切分、广播和部分和归约内容迁移过来。

**沿 N 维切分**

广播激活，各设备输出不同通道，最终拼接。

**沿 K 维切分**

分发激活分片，计算部分和，再执行归约。

特别强调多芯扩展虽然可以增加总算力和总存储带宽，但可能同时引入部分和归约、跨芯数据传输和同步等待。

**不能将两芯、四芯的理论算力直接乘以 N，就认为模型吞吐也能够提升 N 倍。**

# **五、三维存算与异构存储架构**

这是当前 reference 中已有一定基础，但需要进一步加强真实芯片及研究架构的部分。

## **3.1 DRAM-PIM 与 HBM-PIM**

[Jan Gray (@jangray) on X](https://images.openai.com/static-rsc-4/4pH5SXrPTzW7iaD269pK11sVLxtZC1XU7rMrUkX4b5h4-OnMf-yeNPNtkC9Hqplx1FtncDBizRL-ba3QkXu2GUo02e_VQ_Gv9n1X7W78OKK2uhO6-s2vNmJbWhpSgf_8YR2phHMZMc7kS2_yzxGUpy_fVEoqCKRxeJO6hkPnCps?purpose=inline)

**Samsung HBM-PIM**

Bank 级可编程计算单元

[Energy Efficiency Impact of Processing in Memory: A Comprehensive Review of Workloads on the UPMEM Architecture | Springer Nature Link](https://images.openai.com/static-rsc-4/r0YOpURnLCnTeE4QwKBOtkGVQfKKCjKRi9-yawB0fI7iseIG-awDTgVCkTDqp2_Zii35BWfeQdiptibWJYSkLOLDc8zArvDqLnTFdl-EwPkpxHEWskVh3oYXL8oIz-Fv40lWi7Fzd4J3zeD3xESHTRVtbBPxtbimq0rXurZsjtE?purpose=inline)

**UPMEM DRAM-PIM**

DRAM 附近可编程 DPU

建议保留现有 Samsung 与 UPMEM 的原始架构图，但 UPMEM 的篇幅适当减少。

重点不是复述 DRAM 工作原理，而是说明：

- 数据如何从 DRAM Bank 进入本地处理单元。
- Bank-Level Parallelism 如何扩大可用内部带宽。
- 主机指令如何控制 PIM。
- 部分和如何回传、归约。
- 常规内存访问和 PIM 计算之间是否存在资源争用。

原始资料：

- [Samsung HBM-PIM 官方技术介绍](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/?utm_source=chatgpt.com)
- [Samsung HBM2-PIM，ISSCC 2021](https://doi.org/10.1109/ISSCC42613.2021.9365862?utm_source=chatgpt.com)
- [UPMEM 实际架构与性能研究](https://arxiv.org/abs/2105.03814v7?utm_source=chatgpt.com)

当前正文的 CRF、GRF、SIMD、Bank 权重及 MAC 数据流可以保留。

## **3.2 Hybrid Bonding 与 3D-CIM**

这是我认为 5.9 中非常重要的新技术内容。

后摩智能目前在公开技术路线中明确提出，将 SRAM-CIM 计算层与三维存储层结合，增强可用带宽。

[image](https://www.google.com/s2/favicons?domain=https://www.houmo.cn\&sz=32)

存算一体·后摩智能科技有限公司



建议使用后摩的公开架构概念图，与 H²-LLM 的实际研究设计进行对照。

[Co-Optimization of Power Delivery Network Design for 3-D Heterogeneous Integration of RRAM-Based Compute In-Memory Accelerators](https://images.openai.com/static-rsc-4/p8UFLqQRZAyrXVYRD1CQdvuvmN15i9PYr8egsEU3-8zJAH9MwAxCKj6BTC6_prw1MYXIlcRojKvulbE_CCZjOdK5bO7_mPYd7LuoDT-v2r9MH_jlXWfjqevE-AhXK8VNiVxpTFbvS3q7G0N8mIokuBvH0O6KE1XmpaBaFHDbSzQ?purpose=inline)

**后摩 3D-CIM 技术路线**

[官方核心技术资料](https://www.houmoai.com/Technology.html?utm_source=chatgpt.com)

[Rethinking Compute Substrates for 3D-Stacked LLM Decoding | Chiplet-Marketplace.com posted on the topic | LinkedIn](https://images.openai.com/static-rsc-4/RLLiitFOg-6lKUmUcUHLP5xQ7MaTOrsKc9Cafte3iFRoddlftD0KPlwClIsdfuumFrxD-W2Kr5P4t9eCuWwQ4hylwW0u9AYTvVgHeszSn5-0AolsyV6rXLhpO9Bv4OP1Im-dev7emuZWBjlrVKse7J3M7tz_RC_jvtbU2azpSKQ?purpose=inline)

**H²-LLM 研究架构**

[ISCA 2025 原论文](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf?utm_source=chatgpt.com)

### **（1）2D-CIM 与 3D-CIM 的结构变化**

三维集成的教学示意。实际存储层数、连接方式及计算介质取决于具体架构。

重点解释 3D 架构解决的不是单纯的 MAC 能效问题，而是计算层与大容量存储层之间的有效数据带宽问题。

同时需要讨论：

- Hybrid Bonding 的高密度垂直连接。
- DRAM Bank 到 Logic Die 的数据传输。
- 局部内存控制器的面积消耗。
- 逻辑层计算密度与存储带宽的权衡。
- 堆叠层数、功耗密度、散热、良率和封装成本。

不能把 3D-CIM 简单理解为在现有芯片上叠加更多内存。

### **（2）重点讲解司鑫、孙广宇参与研究的 H²-LLM**

这篇 ISCA 2025 论文比现有正文引用得更多才合理。

我核对了原论文，建议选择以下几张图。

| 原始图                                                                                                    | 写作重点                 |
| ------------------------------------------------------------------------------------------------------ | -------------------- |
| [Fig. 3](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf?utm_source=chatgpt.com#page=4)   | 不同算子的 Roofline 与计算瓶颈 |
| [Fig. 4](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf?utm_source=chatgpt.com#page=4)   | 混合键合结构及控制器面积开销       |
| [Fig. 5](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf?utm_source=chatgpt.com#page=5)   | 完整 H²-LLM 芯片架构       |
| [Fig. 6](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf?utm_source=chatgpt.com#page=6)   | 通道内执行数据流             |
| [Fig. 7、8](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf?utm_source=chatgpt.com#page=7) | 算子与通道绑定、Decode 执行时序  |

Fig. 5 同时包含完整系统、HB-NMP 通道的 Memory/Logic Die 和 PE 架构三个部分，非常适合作为这一节的中心图。Fig. 6～8 则进一步建立硬件结构与执行数据流之间的关系。

[image](https://www.google.com/s2/favicons?domain=https://chenzhangsjtu.github.io\&sz=32)

chenzhangsjtu.github.io+3



建议这里的写作重点是：

1. 为什么传统近存计算单元的算力可能不足。
2. 为什么混合键合适合提高近存计算的数据访问能力。
3. 集中式计算单元与分布式 NMP 单元怎样分工。
4. 不同算子怎样绑定到不同内存通道。
5. 如何减少 Prefill 和 Decode 之间的资源冲突。

H²-LLM 是研究架构，不是后摩现有量产芯片的内部实现。因此可以将两者作为技术路线上的相互印证，但不能混同。

## **3.3 NAND-CIM 与异构存储计算**

这部分建议引入大容量非易失存储对 MoE 模型的价值。

现有 reference 大纲提出了 DIAMoND，但正文实际上没有展开。

建议使用：

**DIAMoND: Dynamic Inference for Adaptive Edge MoE with Heterogeneous In-NAND and Near-DRAM Compute Architecture**

ISCA 2026。

[原论文 DOI](https://doi.org/10.1109/ISCA66397.2026.00078?utm_source=chatgpt.com)

该研究将 In-NAND 计算与 Near-DRAM 计算通过 2.5D 封装进行异构集成，并考虑固定 NAND 阵列尺寸与 MoE 矩阵映射、动态专家选择之间的关系。

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore



### **面向 MoE 的异构存储计算**

**In-NAND**

大容量专家权重及相应局部计算

**Near-DRAM**

动态数据与其他算子计算

**2.5D 互联与专家执行调度**

技术路线示意，DIAMoND 的具体算子映射应以论文原始架构为准。

建议 Codex 获取论文全文，选取完整异构架构、专家映射及执行调度原图。

这里必须区分：

- NAND 仅作为模型权重存储。
- Near-NAND Computing 在存储附近执行计算。
- In-NAND Computing 利用存储阵列本身参与计算。

不要把所有采用 SSD 或 NAND 的大模型加速方案都称为 NAND-CIM。

另外，作为技术路线完整性的补充，可以用一小段介绍 IBM 64-Core PCM 模拟存算芯片：

[IBM：A 64-core mixed-signal in-memory compute chip，Nature Electronics 2023](https://research.ibm.com/publications/a-64-core-mixed-signal-in-memory-compute-chip-based-on-phase-change-memory-for-deep-neural-network-inference?utm_source=chatgpt.com)。

它能够展示模拟存算 Core、数字辅助计算和片上互联怎样组成完整芯片，但其公开验证工作负载并非当前的大规模生成模型，不建议作为现代 LLM 芯片主案例。

[image](https://www.google.com/s2/favicons?domain=https://research.ibm.com\&sz=32)

research.ibm.com



# **六、大模型映射与异构数据流**

这部分主要复用当前 reference 中质量比较高的内容，并进一步体现大模型结构与实际芯片计算单元之间的映射。

## **4.1 Prefill 与 Decode 计算映射**

建议将当前权重驻留实验中的 \\(M\\) 与 \\(R\\) 概念保留。

- \\(M\\)：单次矩阵计算内共用同一权重矩阵的输入行数。
- \\(R\\)：两次权重装载之间，该权重被重复使用的次数。

这是理解存算芯片性能的两个非常重要的变量。

**Prefill**

多个 token 共享权重，提高 GEMM 计算复用率。

**Decode**

小 Batch 情况下，权重读取与装载开销占比较高。

现有参考稿中关于 360 MiB 权重流量和不同 \\(M,R\\) 的加速比曲线适合在这里展开。

但需要避免一种过于绝对的说法：

- Prefill 一定适合 NPU。
- Decode 一定适合 PIM/CIM。

真正决定映射的是算子形状、可用算力、有效带宽、存储层级和数据复用率。

## **4.2 KV Cache 与 Attention 数据流**

建议重点使用现有 reference 中已经引用，但尚未充分展开的 NeuPIMs。

[(PDF) Unleashing the Potential of PIM: Accelerating Large Batched Inference of Transformer-Based Generative Models](https://images.openai.com/static-rsc-4/qk19JfW-hi0F0ZpURd54PErQHn2TrxNspOYi-kIp4TgohZptTeBkFwD4Nn2t1RAC14DP2fj6XhtB6tA2ljjHFfdwGZR6YX9tAKhRm6nhaaVL7XJH5JWvt4K5nwPFvLmCj7FAFAAt574PolT3GgQrswosOUlRYXsqrevUlCOI0ko?purpose=inline)

[researchgate.net](https://www.researchgate.net/publication/373148106_Unleashing_the_Potential_of_PIM_Accelerating_Large_Batched_Inference_of_Transformer-Based_Generative_Models?utm_source=chatgpt.com)

[NeuPIMs 原论文](https://arxiv.org/abs/2403.00579?utm_source=chatgpt.com)

NeuPIMs 将常规 NPU 的矩阵乘法能力与 PIM 的 GEMV 计算能力结合，并通过 Dual Row Buffer 与 Sub-batch Interleaving 改善异构引擎同时工作的效率。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



建议在这一节明确区分两类数据：

**静态权重**

QKV Projection

Output Projection

FFN / Experts

部署后通常保持不变，可进行驻留和复用。

**动态 KV Cache**

历史 K、V

每步新增 KV

按请求读取和更新

随序列长度和请求状态变化，需要独立的存储管理。

KV Cache 并不是像静态模型权重一样写入存算阵列后长期固定不变，因此存在写入、动态访问、分页管理和请求间隔离等额外问题。

可结合全书已定义的 GQA、KV 压缩、GDN 等参考模型结构分别说明，不要用普通 MHA 的 KV Cache 公式覆盖全部混合注意力层。

## **4.3 MoE 专家驻留及动态调度**

这是 5.9 特别应该加强的内容。

LLMSys-500B-A40 的总参数量远大于每次激活参数量，非常适合说明存算芯片的容量瓶颈与计算映射之间的区别。

### **MoE 专家的分层驻留与动态执行**

**输入 Token → Router**

绿色为当前被选择的专家，灰色为当前未激活的专家。图中专家数量为示意。

**热专家**

优先驻留在 SRAM-CIM、近存计算层或高带宽内存。

**冷专家**

保存在更大容量存储层，按需迁移或使用相应存储侧计算。

**Dispatch → Expert GEMM → Combine**

保留当前参考模型的 256 个路由专家、Top-16、共享专家，以及每个专家实际收到的输入行数 \\(M_e\\) 的分析。

进一步讨论：

- 总专家容量由全部专家权重决定。
- 当次计算量由被激活专家和实际输入行数决定。
- 专家驻留缓存可以降低权重装载成本。
- Hot Expert 与 Cold Expert 的负载可能随请求、层和时间变化。
- Expert Parallelism 会增加 Token Dispatch 和 Combine 的通信成本。
- 存储侧动态专家选择也可能存在自身的计算与控制成本。

此处结合 DIAMoND 的研究架构，可以形成从 MoE 模型结构到存储层级和存算芯片映射的完整案例。

## **4.4 多模态、视频、语音与世界模型**

保留现有 ViT、DiT、语音和世界模型的内容，但不要简单增加更多模型介绍。

建议围绕不同工作负载的实际计算形态展开。

[An Image is Worth 16 X 16 Words - Transformers for Image Recognition At Scale](https://images.openai.com/static-rsc-4/ZNw5yWay1d7GsFItlgIgztHBeYE5yFlFpoexKChoGYC0Zmkms2t3qgSOxbd0J-FqO0EEWGvoKl0Ngs8H9G0Eqpd_CRs81zVsxHEq7j25C9Q3OSn0nv1qey7CBBQ2DGso-E3I5LinlN4qnndmKUJJqHhmPgI5rFosVLNPmckN8WE?purpose=inline)

**视觉与多模态模型**

图像 Patch 产生较多输入行，视觉编码器可能具有较高矩阵复用率。

[Scalable Diffusion Models with Transformers](https://images.openai.com/static-rsc-4/eKPvLGd65jJzuC_JufF6gVfcuEU3hkt_KphrxBQD51ql_hKHrAWA7TwHIpWv9mYKwItZn-ogeM5jKPg543hA6n3EGUzHJequED8ymJW1BzDcUVezk5z3u8-VgGv9ik_Te6Leo6GrHImdw4KXzFG2M6_iVu4OqyuUR1mXJdkZbYc?purpose=inline)

**Diffusion / 视频生成**

多步去噪重复调用权重，存在权重驻留与跨时间步复用机会。

[Whisper](https://images.openai.com/static-rsc-4/46WRKp-NM8NG1SAzCAub0EEvJiLe5bdIImVxfRrhzdZw0pJF-LU3FcIcV--6LDgQLGuR4K8RsWfnYk1euwnmkK5VmKeGVBiz4ST6sW0MM03DLlq4RxHHISqgnlxba_Z4_gxMKh_UDTxWs3ryhwk9T7xXzssq_pkLBR1nAyFtkRc?purpose=inline)

**流式语音**

小块输入、状态持续更新，需要兼顾缓存访问和响应延迟。

[Yann LeCun warns of a Robotics Bubble: Why humanoid AI isn’t ready yet](https://images.openai.com/static-rsc-4/E8NtqBXvYFCvtwsV6i0hutJfh7vCQzkyU9JSKbddovp_BaxcZJ94ma2b_LCO3EjRp6Ldk1tNTZUeRJQZa78vXnC0wexVra0c5rRIe-Rh64Ds_05ddHmDnvgn2m0f6_lSTg07Z9VCEWPr2CNHhiZhrENnrJz9rFZA54im-xhcHAE?purpose=inline)

**世界模型与具身智能**

需要结合视觉编码、状态预测及动作更新的计算依赖，分析实时执行开销。

最重要的是说明：

- Diffusion 的多步去噪增加跨调用权重复用 \\(R\\)，不等价于增加单次 GEMM 的输入行数 \\(M\\)。
- 视频模型的大量时空 Token 可能提高 GEMM 复用率，同时增加激活及中间状态的容量压力。
- 流式语音和具身智能可能更加关注单次响应时延、设备功耗及持续状态更新，而不只是最高吞吐。

这样能够体现《LLMSys》不局限于 LLM 的整体定位。

# **七、软硬件协同与系统性能**

## **5.1 编译器、运行时与算子融合**

建议优先引用后摩自己的公开软件栈。

[2. 概述 — M30 TCIM用户手册 2.6.0 文档](https://images.openai.com/static-rsc-4/j7vAy9qBBdH0UAHrfjUOP7oLbel1Xhlb8z_rAg2fa36DqHp4UtU2sUBzZvv37-5Dj0ZxpRRs0XlwDe67T9AEsBYODCV13ZkI57fF7ORzosdWgV1PYRm-ZV2jEoWKlTRDKTX8vNq8RW0X-T-Ia7ySQIjV-LvR_zuWknUo3Pcn3RU?purpose=inline)

[developer.houmoai.com](https://developer.houmoai.com/hmdoc/m30/software-manual/latest/model-build-and-inference/tcim_user_guide/1_intro/index.html?utm_source=chatgpt.com)

原始资料：[后摩软件平台概览与软件栈架构图](https://developer.houmoai.com/hmdoc/v3/software/software-manual/getting-started/rjptgl/latest/software_stack_architecture/index.html?utm_source=chatgpt.com)。

公开软件架构覆盖硬件使能、设备及内存管理、模型编译、推理执行、性能分析等功能。

[image](https://www.google.com/s2/favicons?domain=https://developer.houmoai.com\&sz=32)

后摩软件平台概览 1.6.0 文档



同时结合 d-Matrix Hot Chips 2025 中的 Aviator 软件栈，说明存算芯片的软件核心任务：

模型计算图

Linear、Attention、Expert、Norm

编译器与量化

算子识别、MX 格式、数据布局

计算映射

算子划分、Tile、Core、CIM Macro

运行时调度

权重加载、DMA、流水、跨芯通信

执行与性能反馈

带宽、利用率、延迟、功耗

当前 reference 中的 SwiGLU 算子迁移分析相当有价值，建议在这里完整保留。

它说明只迁移一个 Up Projection、迁移两个分支、迁移整个 FFN，对接口流量的影响并不相同。

重点把它与编译器的算子融合、内存分配和 CIM/NPU/VPU 之间的数据依赖联系起来。

## **5.2 存算芯片设计空间探索**

这一小节建议以 AccelCIM 为主要研究依据。

**AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator**

作者包括司鑫、孙广宇等。

- [原论文全文](https://arxiv.org/html/2604.17692v1?utm_source=chatgpt.com)
- [论文 PDF](https://arxiv.org/pdf/2604.17692?utm_source=chatgpt.com)

[AIG-CIM: A Scalable Chiplet Module with Tri-Gear Heterogeneous Compute-in-Memory for Diffusion Acceleration](https://images.openai.com/static-rsc-4/thrrib59LwBwMgfH795Cx2-fXnEv_VsSBX2Q0Q01-SQ7ItI-R7szcG2YCb7F_hVdELDct-oYn1uvRH0beOR-L0CoswM5Uj9Y-oGjyxuqzxQ-ucxMluqz50WkV3sgjP0mfDNuufHRqs-W9w7rWyQBR5lElG8F5T6y98mX9p2geOo?purpose=inline)

[chiplet-marketplace.com](https://chiplet-marketplace.com/library/article/aig-cim-chiplet-tri-gear-heterogeneous-compute-in-memory?utm_source=chatgpt.com)

5.8 已经介绍过这篇研究的 Macro 计算组织和 PPA 分析，因此 5.9 重点使用它在完整加速器及真实 LLM 工作负载上的设计空间探索。

尤其是 [论文 4.4 Case Study: LLM Inference](https://arxiv.org/html/2604.17692v1?utm_source=chatgpt.com#S4)。

该部分针对 Qwen3-0.6B、Llama-3-8B/70B 及 GPT-3 175B 等工作负载，研究不同存算阵列组织和数据流配置对设计选择的影响。需要注意，该 LLM 案例的延迟指标针对 Prefill 阶段的 TTFT，而非完整 Decode 吞吐。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



建议结合下面几维设计变量：

- CIM Macro 的计算并行度与存储容量比例。
- Core 数量、宏阵列组织及广播方式。
- 权重更新与计算是否能够重叠。
- 全局 SRAM 容量。
- 外部内存带宽。
- 跨 Core、跨芯片通信带宽。
- 不同大模型工作负载下的延迟、功耗与面积。

这篇论文与 H²-LLM 非常适合形成呼应：

- AccelCIM：解决存算阵列到加速器层面的架构设计空间。
- H²-LLM：解决混合键合存储和近存异构计算的数据流协同。
- DIAMoND：解决大容量异构存储环境中的 MoE 映射。

它们应该分别融入相应的技术问题，而不应再增加一个独立的论文综述目录。

## **5.3 大模型端到端性能与能效分析**

当前 reference 中的计算时延模型、权重加载摊销和系统能效模型，建议全部在这里得到统一。

整个存算系统的性能不只由 CIM MAC 决定。

对一个计算阶段，可建立以下基础模型：

\\[ T\_{\mathrm{compute}}=\frac{F}{P\_{\mathrm{eff}}} \\]

\\[ T\_{\mathrm{memory}}=\frac{D}{BW\_{\mathrm{eff}}} \\]

\\[ T\_{\mathrm{comm}}\approx\alpha+\frac{V}{BW\_{\mathrm{link}}} \\]

其中分别表示计算、存储和通信时间。

真正的执行时延应根据数据依赖与可重叠关系，对硬件执行时间线的关键路径进行估算，不能无条件将其全部相加，也不能无条件取最大值。

最终需要将芯片级指标转化为用户真正关注的大模型指标。

| 芯片或硬件指标    | 模型与系统指标                |
| ---------- | ---------------------- |
| 峰值有效算力     | Prefill 吞吐、TTFT        |
| 权重访问带宽     | TPOT、Decode 吞吐         |
| 存储容量       | 模型大小、上下文、并发数           |
| 互联带宽与延迟    | 多芯扩展效率                 |
| 实际工作功耗     | Tokens/J、Tokens/s/W    |
| 芯片、板卡及整机成本 | Tokens/s/$、单位 Token 成本 |

结合后摩官方公开提出的 Token/W、Token/$ 技术目标，可以强调存算芯片设计最终应面向系统效率，而不是只追求宏级 TOPS/W。

[image](https://www.google.com/s2/favicons?domain=https://houmo.cn\&sz=32)

存算一体·后摩智能科技有限公司



# **八、实验规划：保留两个综合实验**

当前 5.9 已经有驻留实验和 SwiGLU 迁移图，不需要再拆分出多个独立实验。

建议将它们扩展为下面两个综合实验。

## **实验一：大模型存储层级与存算架构性能**

对应第 1～3 部分，将现有权重驻留实验扩展到完整芯片的计算和存储体系。

### **模型容量与带宽约束分析（教学模型）**

模型

LLMSys-50B Dense

LLMSys-500B-A40 MoE

权重位宽

4 bit8 bit16 bit

设备可用总容量

48 GB

有效内存带宽

153.6 GB/s

理想权重容量

# **25.0 GB**

理想权重存放后还剩 23.0 GB，尚未计入 KV Cache、元数据和运行时空间。

完整权重顺序读取时间

# **162.8 ms**

Decode 全权重读取带宽上界

# **6.14**

tokens/s

假设每 Token 从所计接口读取全部相关权重一次，不考虑缓存命中、Batch、KV Cache、算力、通信和调度开销。属于条件化带宽模型，不是实际芯片预测。

正式实验建议增加以下可视化：

1. 不同模型精度与存储层级的容量堆叠图。
2. 外部带宽、片上带宽与 Token 吞吐关系曲线。
3. SRAM 权重驻留比例与 Decode 延迟关系曲线。
4. 2D-CIM、3D-CIM、传统 NPU、PIM 假设配置下的性能设计空间。

使用明确标注的真实公开规格作为参考，同时提供独立的教学配置，避免将不同厂商的峰值规格直接拼接成一款不存在的芯片。

## **实验二：大模型算子映射与异构执行**

对应第 4～5 部分，将现有 SwiGLU 迁移实验扩展为一个完整 Transformer Block 的映射实验。

### **模型算子与硬件引擎执行时序**

异构执行时序示意，具体算子分工和时间长度应由仿真依赖图与硬件配置决定。

可以让读者切换：

- 全部算子由同一个 AI 引擎完成。
- 权重相关算子由 CIM 承担。
- Attention 读密集型操作分配给 PIM。
- 启用 Prefill/Decode 子批流水。
- 启用 MoE 专家驻留缓存。
- 启用算子融合和跨芯归约。

输出应包括：

- 不同计算引擎的利用率时间线。
- 权重、激活和 KV Cache 实际搬运量。
- TTFT 与 TPOT 的估算变化。
- Tokens/J 随 Batch、序列长度和专家缓存命中率的变化。
- 多芯扩展的性能收益与互联开销。

两个实验足够。重点是模型结构、硬件结构、数据流及性能曲线之间的联动，而不是增加大量数值表格。

# **九、现有正文应该怎样迁移**

我不建议 Codex 将目前 reference 直接删除重新写一遍。

| 当前内容                | 建议处理                 |
| ------------------- | -------------------- |
| 一次投影需要搬多少数据         | 保留，放到 1.1，适当精简       |
| UPMEM 与 Samsung PIM | 迁移至 3.1              |
| 广播输入与归约部分和          | 迁移至 2.3              |
| 三维近存与 SRAM 存内计算     | 扩展为 3.2              |
| 2880 个逻辑阵列分块案例      | 保留，融合进 2.3 的跨芯及跨阵列映射 |
| 系统能效                | 迁移至 5.3              |
| 权重驻留与复用             | 基础原理放 1.3，性能分析放 4.1  |
| MoE、图像与视频局部行数       | 分别迁移至 4.3、4.4        |
| SwiGLU 算子切分         | 迁移至 5.1              |
| NeuPIMs 架构          | 扩展为 4.2 的主要技术案例      |
| 权重驻留实验与算子迁移交互图      | 整合为两个综合实验            |

**真正需要新写的主要内容，是后摩 M50、Corsair Chiplet、H²-LLM 完整架构、DIAMoND、AccelCIM 的 LLM 案例与真实软件栈。**

# **十、可直接交给 Codex 的章节编写要求**

# 5.9 大模型存算芯片架构

## 总体定位

在现有 reference.md 基础上进行结构性优化。保留现有权重驻留、算术强度、广播归约、系统能效、MoE 专家分析及算子迁移等有价值的系统内容。

将文章重点从近存计算性能建模转向真实的大模型存算芯片架构，包括 SoC、Core、Chiplet、存储层级、异构计算、3D 集成、模型数据通路、互联和软件栈。

与 5.7 存算原理和 5.8 数字存算 Macro 架构建立清晰边界，不再大量重复 Bitcell、位串行、浮点对齐和 MXINT 数值格式原理。

不限制正文必须在 8000 字以内，以讲清技术原理为目标。采用 5 个二级目录和 16 个三级目录。

## 1. 大模型存算芯片的体系结构

1.1 大模型计算与存储需求\
1.2 NPU、CIM 与 PIM 异构计算架构\
1.3 存储层级与权重驻留

采用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 参考模型，分析不同精度下的模型容量。

建立完整的存算芯片通用硬件结构，包含控制器、DMA、NoC、CIM、NPU、VPU/SFU、片上 SRAM、DRAM/HBM/LPDDR 及异构存储计算。

明确区分设备内存、片上 SRAM 和 CIM Macro 的权重驻留。保留现有 360 MiB 投影案例，但不能将条件化接口流量差异描述为芯片整体收益。

## 2. SRAM 存算芯片架构

2.1 后摩智能 M30/M50 存算芯片\
2.2 d-Matrix Corsair 数字存算 Chiplet\
2.3 多芯互联与计算扩展

以后摩智能和 d-Matrix 为两个主要产业架构案例。

重点引用后摩官方开发者文档中的 M50 芯片系统框图（图 1.1）、IPU 处理器架构（图 12），分别解释 SoC、IPU、Tile、Tensor Engine、Vector Processor、SFU、DMA 和 Shared Memory。

结合第二代 SRAM-CIM 双端口架构、天璇 IPU、LPDDR5 内存、HM-Link 多芯互联，说明芯片的完整计算和存储数据通路。

引用 d-Matrix Corsair Hot Chips 2025 第 12、14、17、19～22 页原始架构图，详细讲解 Chiplet、Quad、Slice、Core、Stash SRAM、Global Memory、LPDDR、DMA、Data Reshape Engine 和 D2D 互联。

第 13、15、16 页 Macro 及 MXINT 内容已在 5.8 讲解，本节只做必要衔接。

保留现有 K/N 维矩阵分片、激活广播及部分和归约图，融合进多芯扩展分析。

## 3. 三维存算与异构存储架构

3.1 DRAM-PIM 与 HBM-PIM\
3.2 Hybrid Bonding 与 3D-CIM\
3.3 NAND-CIM 与异构存储计算

保留 Samsung HBM-PIM、UPMEM 原始架构图，并说明 Bank、PCU/DPU、局部存储器与主机之间的数据通路。

重点使用后摩 2D-CIM、3D-CIM 公开技术路线，以及司鑫、孙广宇参与的 H²-LLM ISCA 2025 论文 Fig. 3～8，解释混合键合、DRAM Die、Logic Die、集中式计算、分布式 NMP、算子与通道绑定。

增加 DIAMoND ISCA 2026 原始架构及数据流，解释 In-NAND、Near-DRAM、2.5D 集成、MoE 动态专家计算与映射。

区分 NAND 模型存储、Near-NAND 和 In-NAND Computing。

区分商业量产芯片、公开技术路线和研究架构，不允许推测未公开的产品内部实现。

## 4. 大模型映射与异构数据流

4.1 Prefill 与 Decode 计算映射\
4.2 KV Cache 与 Attention 数据流\
4.3 MoE 专家驻留及动态调度\
4.4 多模态、视频、语音与世界模型

保留现有 M、R 权重复用模型与不同矩阵形状的算术强度分析。

使用 NeuPIMs 原始架构和执行时序，说明 NPU 与 PIM 的异构协作、Dual Row Buffer、Sub-batch Interleaving 和 KV Cache 数据流。

对于 LLMSys-500B-A40，增加专家权重分层驻留、专家路由、负载不均衡、专家分片、Dispatch/Combine 通信分析。

保留 ViT、DiT、流式语音和世界模型计算案例，区分单次矩阵复用、跨去噪步权重复用、动态状态访问和持续响应延迟。

## 5. 软硬件协同与系统性能

5.1 编译器、运行时与算子融合\
5.2 存算芯片设计空间探索\
5.3 大模型端到端性能与能效分析

引用后摩大道公开软件栈架构和 d-Matrix Aviator 软件栈，解释模型编译、量化、Tile/Core 映射、算子融合、DMA、存储管理和 Runtime 调度。

保留现有 SwiGLU 算子切分与接口流量对比。

引用 AccelCIM 2026 的 LLM Case Study 和设计空间探索，说明 Macro、Core、存储容量、并行度、数据流和 PPA 之间的关系。避免重复 5.8 的单宏原理。

建立计算、存储、互联与权重装载的端到端性能模型，提供 TTFT、TPOT、Token 吞吐、Tokens/J、Tokens/s/$ 及多芯扩展效率分析。

明确峰值规格、模型仿真、研究论文结果、厂商实测和独立实测之间的区别。

## 实验规划

仅保留两个综合实验。

实验一：存储层级、模型容量、权重驻留及带宽性能分析。提供模型容量图、权重驻留结构变化、带宽与 Token 吞吐曲线。

实验二：大模型算子映射与异构执行。提供模型计算图、计算引擎映射变化、Prefill/Decode 执行时序、MoE 专家分布、延迟及能效曲线。

保留已有实验中的有效数值推导，修正模型假设，不增加多项重复实验。

## 图片与参考资料要求

每个重点芯片案例尽量提供产品照片、原始芯片架构图和真实数据通路图。

原始架构图优先使用官方开发者文档、Hot Chips、ISSCC、ISCA、ASPLOS、DAC 等源资料。

自绘图用于解释数学原理和通用结构，不用于替代真实产品架构。自绘图使用清晰中文标签、数据位宽、模块名称及箭头。

重点参考：

- 后摩 M50 官方芯片及 Runtime 文档
- 后摩 2D-CIM / 3D-CIM 官方技术资料
- d-Matrix Corsair Hot Chips 2025
- Samsung HBM-PIM ISSCC 2021
- NeuPIMs ASPLOS 2024
- H²-LLM ISCA 2025
- AccelCIM DAC 2026
- DIAMoND ISCA 2026

先补充 reference.md，包括准确原图及技术依据，再输出 main.md。完成后检查引用、图号、图片权限、实验可复现性及与 5.7、5.8 的内容重复问题。

# **十一、最终建议**

我希望 5.9 最终成为整个 AI 芯片章节中具有明显特色的一篇文章。

之前 5.4～5.6 分别讲解 GPU、昇腾、TPU 等芯片架构，5.9 也应该采用相同的硬件分析深度，不能仅仅介绍存算能够减少多少数据搬运。

最理想的写作主线是：

后摩 M50

SRAM-CIM 与端边 SoC

d-Matrix Corsair

数字存算 Chiplet 与多芯扩展

H²-LLM

Hybrid Bonding 与三维异构计算

DIAMoND

大容量异构存储与 MoE

AccelCIM

存算设计空间与软硬件协同

**尤其值得重视的是，后摩官方开发者网站已经公开了 M50 的系统框图、IPU 内部架构、软件栈和部分板卡互联信息。这些内容应优先融入正文，而不是仅使用官网的存算概念宣传图。**

本次规划依据我已经取得的 5.9 在线正文、上传的 reference，以及公开技术资料。仓库目前尚未找到独立的 5.9 `main.md`，因此以实际发布的网页为正文版本进行评估。对于 DIAMoND 的内部架构图等尚未确认具体图号的资料，应由 Codex 获取原论文全文后核对。本次没有直接修改你的仓库或生成额外文件。