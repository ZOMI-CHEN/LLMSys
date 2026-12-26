<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.2 新型 AI 存储架构

**大纲范围**　HBM4/4E 与 Custom HBM；逻辑裸片与 DRAM 垂直集成、单元级 3D DRAM；大容量片上 SRAM、3D SRAM 和 SRAM Chiplet；高带宽闪存 HBF 与异构存储。计划占全章 20%，重点比较容量、有效带宽、延迟与能耗，存算电路和封装工艺分别见 5.7–5.10。

**贯穿模型写作切入点**　固定 MoE 权重精度和生成延迟目标，逐步增加 Batch 与上下文长度。先查权重和 KV 能否放下，再查每步真正需要读出的字节能否及时交付。比较缩短传输距离、增加并行通道和扩大近计算容量三种做法各自改变了哪项约束。

## 核心图与阅读顺序

![四种 AI 存储架构中的逻辑位置、介质与数据接口](images/memory-architectures.svg){#fig-storage-architectures fig-alt="标准 HBM 的控制器位于加速器，定制 HBM 示例把控制器移到底座，Raptor 将逻辑与 DRAM 面对面堆叠，异构方案给 HBM 和 HBF 各自的接口。"}

**读图重点**　先横向比较标准 HBM 与定制底座，找出控制逻辑移到哪里。再看下排的两条设计方向。纵向集成让计算单元更接近存储阵列，异构扩展则让不同介质分担容量与读写压力。四图可组合，图中层数、截面尺寸和位置只表示连接关系，不表示代际替代顺序。

- **会议议程** [Hot Chips 37](<https://hc2025.hotchips.org/>) — 从 Memory: (Almost) the Only Thing That Matters 与 Corsair 的议题回看数据移动成本。计算阵列原理沿用第五章，本节只比较存储组织。
- **会议资料** [Hot Chips 38 · Tutorial 1: Memory technology](<https://hc2026.hotchips.org/>) — 2026 年 8 月 23 日。下列页码按官网 [完整资料包 v2](<https://hc2026.hotchips.org/assets/program/hc2026-full-program-v2.zip>) 中各份讲义的 PDF 页序定位。正式配图优先核对讲义中的架构图、ISCA 硅片截面与 OCP 框图，注明原图出处和测试条件。

## HBM4/4E 与 Custom HBM

### 接口和堆叠如何影响带宽

- **标准规范** [JEDEC JESD270-4: High Bandwidth Memory DRAM (HBM4)](<https://www.jedec.org/standards-documents/docs/jesd270-4>) — 按单堆栈列出数据位宽、通道和每引脚速率。峰值带宽按数据位宽乘以每引脚速率再除以 8 计算，控制开销、访问冲突和热约束另计。
- **会议教程** [Micron · Evolving Memory Architectures for AI](<https://hc2026.hotchips.org/>) — HC38，Raghu Sreeramaneni，第 8–11、13–15 页。沿中介层、PHY、Base Die 与 TSV 读图，分别说明多通道并行、封装边缘资源和散热如何约束可持续带宽。
- **会议教程** [SK hynix · Advanced packaging for High Bandwidth Memory (HBM)](<https://hc2026.hotchips.org/>) — HC38，Jaesik Lee。第 5–6、10–14 页对照 HBM3E 与 HBM4 的截面、12 层向 16 层扩展的高度和翘曲限制，以及混合键合对裸片厚度和互联间距的影响。
- **产品资料** [Samsung Electronics Begins Shipment of Industry-First HBM4E Samples](<https://news.samsung.com/global/samsung-electronics-begins-shipment-of-industry-first-hbm4e-samples>) — 以 12 层 48 GB 样品为例，按 2048 位、14 Gb/s 复算约 3.58 TB/s 的单堆栈理论值（十进制）。分清样品参数、可扩展速率和已交付系统的持续带宽。

### 逻辑底座与加速器的分工

- **会议教程** [Samsung · HBM Base Die: How HBM Will Evolve Using Advanced Logic Processes](<https://hc2026.hotchips.org/>) — HC38，Sangwook Han。第 3、7–8 页读标准底座与定制底座的平面图，第 13 页对照控制器在 xPU 和底座两侧的布局，第 16、18–19 页检查 RAS、外部扩容和处理单元的候选位置。列出节省的 xPU 面积、新增的互联开销与热源。
- **厂商资料** [SK hynix · From HBM to eSSD: How SK hynix is charting the future of full-stack memory](<https://news.skhynix.com/en/hbm-to-essd/>) — 对照先进逻辑工艺与客户定制功能。HBM4/4E 的代际名称不能单独证明控制器已经迁入底座，具体功能须按实现核对。

## 垂直集成的 DRAM 与 SRAM

### Die-level 3D DRAM 与 Logic-on-DRAM

- **会议教程** [d-Matrix、Meta · 3D DRAM based Accelerator for Generative Inference](<https://hc2026.hotchips.org/>) — HC38，Sudeep Bhoja、Aayush Ankit。Raptor 讲义第 7–8、17 页比较 SRAM、HBM 和面对面堆叠，第 20–26 页追踪 Bank 映射、过量读取、接口翻转功耗与高温刷新。第 17 页的 36 μm 面对面互联与下述晶圆级混合键合案例分别标注。
- **论文** [Early Silicon of Raptor: The First 3D-DRAM Accelerator for Generative Inference](<https://prashantnair.bitbucket.io/assets/pdf/nair2026raptor.pdf>) — Nair 等，ISCA 2026。图 1(b) 看实物 X 射线截面，图 4 看从卡到 Chiplet 的层次，图 6 看通道映射。图 9、10 对应延迟、带宽与 I/O 能耗实测，图 12 是热模型。图 17、18 的服务性能比较要连同卡数、上下文和互联假设一起读。
- **论文** [A True Process-Heterogeneous Stacked Embedded DRAM Structure Based on Wafer-Level Hybrid Bonding](<https://www.mdpi.com/2079-9292/12/5/1077>) — Electronics，2023。SeDRAM 图 1、5、7 对照阵列和逻辑的分工，图 13–15 核对键合可靠性测试与晶圆照片，避免用接口测试代替 AI 系统吞吐。
- **厂商资料** [Winbond Introduces Innovative CUBE Architecture for Powerful Edge AI Devices](<https://www.winbond.com/hq/about-winbond/news-and-events/news/2023_0927_winbond_innovative_cube_architecture_edge_ai.html>) — 从边缘 AI 的容量和功耗预算比较 CoW、WoW 与中介层集成选项。区分 CUBE 支持的封装方式与某款芯片实际采用的工艺。

### Cell-level 3D DRAM 与 3D SRAM

- **会议摘要** [IEDM 2026 · Design Strategies for Vertically Stacked DRAM Toward the Next DRAM Generation](<https://ieee-iedm.org/wp-content/uploads/2026/11/2026_IEDM_Program_v3.pdf#page=44>) — Samsung，论文 11-2。这里垂直排列的是 DRAM 存储单元。对照电容、字线和位线布局，说明制造、耦合噪声和数据保持挑战。与堆叠完整 DRAM 裸片的 HBM 分图呈现。
- **会议材料** [ISSCC 2022 Press Kit · Paper 26.4](<https://www.isscc.org/s/ISSCC2022PressKit.pdf#page=69>) — AMD 3D V-Cache 用混合键合叠加 SRAM，作为缓存扩容案例。对比增大片上 SRAM、增加独立 SRAM Chiplet 和 SRAM + DRAM 分层，估算一次片外读取被命中替代后省下的传输能耗。CPU 缓存案例只用于说明结构。

## HBF 高带宽闪存与异构扩展

### 从主机接口到 NAND 堆栈

- **架构规范** [OCP High Bandwidth Flash Specification v0.7.0](<https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/>) — 2026 年 8 月 3 日。第 4.1–4.2 节核对堆叠配置与带宽口径，图 1、2 看 Base Die 和系统连接，图 6、12、16、20 看 UCIe 与性能等级，第 5.3–5.4 节核对主机读写要求。区分接口能力、介质访问和软件实际吞吐。
- **厂商公告** [Sandisk and SK hynix Advance Global Standardization of HBF](<https://www.sandisk.com/company/newsroom/press-releases/2026/2026-08-03-Sandisk-and-sk-hynix-advance-global-standardization-of-hbf>) — 区分规范发布、样品验证与系统部署，写入寿命和延迟按具体器件及访问条件取值。

**粒度算例**　按 1 KB = 1024 字节换算。普通 NAND 数据区的一次 64 字节有效读取，若底座未命中且需读入完整 4 KB 页，介质读取量是有效数据的 64 倍。连续利用整页时该项放大降至 1 倍。分别标记主机读请求、页内合并、4 KB 对齐写和底座缓存命中，再与 HBM 的频繁小粒度更新对照。

### HBM + HBF 的放置边界

- **会议教程** [Oxmiq Labs、PRAXMATI · HBF in AI Compute – A System Architect’s View](<https://hc2026.hotchips.org/>) — HC38，Anurag Agrawal、Radhakrishna Giduthuri。第 7–10 页比较三种部署和专家热度，第 11–14 页核对机架模拟假设，第 15、18–20 页看 DMA、独立内存管理与稀疏访问。高并发下的收益取决于专家覆盖率、上下文和批处理策略。

**对照实验**　保持模型与请求数不变，分别按相似请求和混合请求组批。将活跃 KV 和热专家留在 HBM，尝试将大块只读权重、冷专家及低更新的冷前缀放入 HBF。记录调入量、首字节延迟、写入量、预取窗口与每 Token 成本。若冷层排队延迟超过可隐藏窗口，回到全 HBM 或主机 DRAM 基线比较。

## 关联章节

- [5.10 先进封装与 Chiplet](../../05-Chips/10-Chiplets/section.qmd)
- [7.5 模型权重与专家存储](../05-ExpertStorage/section.qmd)
- [7.6 KV Cache 与推理状态存储](../06-KVStorage/section.qmd)
