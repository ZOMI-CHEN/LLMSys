<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.9 大模型存算芯片架构

## 硬件主线与修订计划

5.7 追到 Cell、Array 和 Macro，5.8 讲数字乘加与格式。本节从一个已能执行点积的 Macro 出发，跟踪同一个权重块从设备内存到阵列、同一列部分和从本地到芯片间的路径。保留硬件命令和同步依赖，将服务指标、编译器、专家路由程序及租金分析移出本节。

| 主体 | 三级目录及论证顺序 | 例图与核对点 |
|---|---|---|
| 存算一体芯片体系结构 | GPU 与 CIM 芯片架构 → CIM Macro、Core 与计算引擎 → 片上存储层级与异构计算单元 | 附件 3、4、2。统一设备内存边界，核对 GH100 全芯与 SM，说明 Macro 分工和 NoC |
| SRAM-CIM 芯片架构 | 后摩智能 M30 与 M50 → d-Matrix Corsair Chiplet → CIM 芯片计算与存储组织 | 附件 1。后摩按产品手册重绘，以双端口教学图解释分行更新与同址冲突，Corsair 原页 12、15、17 串起权重和激活路径 |
| 存算芯片数据通路 | DDR、SRAM 与 CIM 权重分块 → 激活广播与部分和归约 → 双缓冲与计算搬运流水 | 附件 5、6、7。保留 split 和 tiles，统一 INT32 部分和，时序由实验一生成 |
| 多芯互联与三维存算架构 | 多 Core、Chiplet 与 D2D 互联 → DRAM-PIM 与 HBM-PIM → Hybrid Bonding、3D-CIM 与 NAND-CIM | 附件 8。实验二对照集中和分层归约，H²-LLM 只保留 Fig. 4–6 |
| 存算芯片设计与性能分析 | 存储容量、带宽与计算瓶颈 → 芯片面积、功耗与能效权衡 → 不同大模型工作负载的硬件需求 | 三种供数模型各自计费，以 AccelCIM 原始曲线和可复算负载分布收束 |

## 资料定位与技术边界

1. **技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022。Fig. 3、4，完整 GH100 与 H100 SKU 分开，核查 SM 内寄存器、共享存储、TMA 和 Tensor Core。
2. **会议论文** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/pdf/2604.17692v1)，DAC 2026，arXiv:2604.17692v1。Fig. 1 的 Engine、Core、NoC，Fig. 2、3 的宏频率和重叠代价，Fig. 5 的驻留与传递组合回引 5.8，Fig. 12 的阵列能效。区别单宏和阵列评价。
3. **技术文章** Sandisk，[Scaling the Memory Wall: Behind Sandisk’s High Bandwidth Flash for AI Inferencing](https://www.sandisk.com/company/newsroom/blogs/2025/scaling-beyond-the-wall-inside-sandisks-high-bandwidth-flash-for-ai)，2025。HBF 属于供数介质。
4. **产品资料** 后摩智能，[后摩漫界®M30](https://www.houmoai.com/55/ProductType.html)。M30 产品代际背景。
5. **开发者文档** 后摩智能，[简介](https://developer.houmoai.com/hmdoc/m30/software-manual/latest/performance-evaluation-and-optimization/profiler_tool_guide/profiler/intro.html)，M30 Profiler 性能调试工具用户指南 2.6.0。图 1 逐层展开 IPU，按文字核对 RISC-V。
6. **芯片手册** 后摩智能，[1. 概述](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/intro/index.html)，M50 芯片产品简介 1.0.0。图 1.1，M50 只提取与计算相关的接口。
7. **开发者文档** 后摩智能，[硬件特性](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/2_func/hardware.html)，PostMo-Runtime 运行时用户指南 1.6.0。图 12 和同页正文，SFU、DMA 由文字补足，Tile 是一个硬件线程。
8. **厂商公告** 后摩智能，[后摩智能全系产品亮相中移合作伙伴大会，融入链长生态释放终端AI潜能](https://www.houmoai.com/1/41/NewsDetails.html)，2025。核实双端口 SRAM-CIM，禁止推断 Bank 数和 ISA。
9. **芯片手册** 后摩智能，[2. 功能介绍](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/latest/chip-manuals/M50_chip_introduction/functions/index.html)，M50 芯片产品简介 1.0.0。§2.1、2.2、2.4、2.6、2.7，区分芯片最大容量、引脚带宽与单向互联。
10. **会议报告** Sudeep Bhoja，[CORSAIR: An In-Memory Computing Chiplet Architecture for Inference-Time Compute Acceleration](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf)，Hot Chips 2025。第 6、10、12、14、15、17、19、20 页，分清 Core、Slice、Chiplet、封装与板卡。
11. **标准** Bita Darvish Rouhani 等，[OCP Microscaling Formats (MX) Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，Open Compute Project，v1.0，2023。表中 MXINT8 的 32 元素与 8 bit 共享尺度，仅作格式开销对照。
12. **产品手册** 后摩智能，[1. 产品介绍](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-duo-m.2/LQ50_DUO_M.2_product_introduction/intro/index.html)，LQ50 Duo M.2 卡产品简介 1.0.6。双芯整板 48 GB，图 1.1。
13. **论文** Juan Gómez-Luna 等，[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814v7)，2022，arXiv:2105.03814v7。Fig. 1，DPU 的私有工作区。
14. **技术文章** Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)。PCU 与 Bank 图。
15. **会议论文** Young-Cheon Kwon 等，[25.4 A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021。HBM2 原型的并行计算单元。
16. **模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)。CRF、GRF、Bank 操作数和 MAC。
17. **技术资料** 后摩智能，[核心技术](https://www.houmoai.com/Technology.html)。仅作路线说明，未据此推断 M50 堆叠。
18. **会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025。第 4–6 页 Fig. 4–6，控制面积、HB 控制器、PE 与共享输入，按 NMP 解释。
19. **会议论文** Ling Liang 等，[DIAMoND: Dynamic Inference for Adaptive Edge MOE with Heterogeneous In-NAND and Near-DRAM Compute Architecture](https://doi.org/10.1109/ISCA66397.2026.00078)，ISCA 2026。仅核实 IEEE 摘要，掩码映射、在线选择与 2.5D 集成，不使用未经核实的阵列参数。

## 例图与阅读顺序

| 节点 | 采用的本地图 | 核对时沿图追踪的硬件问题 |
|---|---|---|
| 1.1 | [同层比较](images/compare.png) · [GH100 与单个 SM 放大图](images/hopper-zoom.png) | 两边同以设备内存为起点。完整 GH100 与 H100 SXM5 的 SM 数分别为 144 和 132，不能拿启用单元数代替设计上限 |
| 1.2 | [通用 Core](images/hierarchy.png) · [多核 Engine](images/acc-hierarchy.png) · [5.8 宏间数据流](../08-DigitalCIM/section.qmd#fig-dc-flow) | 先分 K 或 N，再看局部累加器和广播线。AccelCIM 的 Engine 在 Core 之外，后摩 Tensor Engine 在 Tile 内 |
| 1.3 | [计算位置](images/positions.png) | SRAM-CIM 承担主矩阵运算，可另配 VPU 与 SFU。设备 DDR、普通 SRAM、Macro 命中分别扣减，HBF 只是权重源的一种选择 |
| 2.1 | [M30](images/m30-map.png) · [M50](images/m50-map.png) · [双端口](images/ports.png) | 公开结构止于功能单元。第 2 行更新、第 3 行计算为教学地址。整芯片 16 个 DMA 通道的描述来自独立 DMA 小节，不向 Tile 复制这一规格 |
| 2.2 | [层次](images/corsair-12.png) · [Core](images/corsair-15.png) · [存储](images/corsair-17.png) | 先跟踪 GM 输入和 Stash 权重，再跟踪局部反馈。理想均分含尺度每核 6,082,560 B，公开的 6 MB 尚不足以判定可用空间 |
| 2.3 | [频率分布](images/acc-frequency.png) · [宏效率](images/acc-penalty.png) | 横轴按位乘法器数区别于存储行数。计算与更新重叠带来的额外硬件成本先在单宏上评价 |
| 3.1 | [块坐标](images/weight-grid.png) · [五步通路](images/block-path.png) | 依次找出 DMA 完成、暂存区释放、阵列最后一次使用及累加器释放的时刻。引入 MXINT8 后双缓冲从 128 KiB 提至 132 KiB |
| 3.2–3.3 | [切分](images/split.png) · [归约](images/tiles.png) · [实验一](labs/lab.html?path) | 2.8125 MiB、480 KiB 和 60 KiB 是三个不同归约位置的上行量。默认单、双缓冲都读 180 MiB，装填与乘加共用阵列 |
| 4.1 | [双芯模组](images/duo.png) · [四芯封装](images/corsair-20.png) · [板卡范围](images/scopes.png) · [归约拓扑](images/reduce.png) | LQ50 Duo 整板 48 GB。Corsair 每对 D2D 的标称值和板卡 150 TB/s 内部带宽分开。独立归约器与根端参与计算时跨组消息数不同 |
| 4.2 | [UPMEM](images/upmem.png) · [HBM-PIM](images/samsung.jpg) | 区分 DPU 的 DMA 与 PCU 向 Bank 取操作数的路径 |
| 4.3 | [路线](images/houmo.png) · [剖面](images/vertical.png) · [键合](images/h-bond.png) · [Bank 与 PE](images/hb-chip.png) · [输入汇集](images/h-flow.png) · [NAND](images/nand.png) | H²-LLM 以共享输入换取各 PE 独立的输出列。图示为 HB-NMP，厂商技术路线不用于反推 M50 的层数 |
| 5.1–5.3 | [阵列效率](images/acc-overlap.png) · [工作集](images/workloads.png) | 三类芯片各计本地和外部实际占用。阵列级能效与面积效率分开读，工作集用同时物化的一次投影输入和输出计算 |

## 算例与验收

参考 configs/llmsys-50b.yaml 的 6144 × 30720 上投影。INT8 权重 180 MiB，单行输入 6 KiB。256 × 256 逻辑块有 24 × 120 块。每块 64 KiB 权重、256 B 输入、1 KiB INT32 部分和。整列归约后输出 512 B BF16。32 个权重带一字节尺度时每块多 2 KiB。所有教学结构均与实际产品规格分开。

- [实验一](labs/lab.html?path) 分别跟踪 DDR 取数、普通 SRAM 缓冲、阵列写入、乘加与输出。以四块 8、5、2 μs 校验串行 60 μs 和理想重叠 39 μs，再检查实际投影的等待和容量阶跃。
- [实验二](labs/lab.html?link) 对比沿 N 和 K 的切分，计算接收端字节、关键链路、并行效率和局部归约的代价。保留加速比、扩展效率、部分和总量和通信时间四张曲线图，延迟构成看当前工作点的堆叠条。检查 1、2、4、8、16 个参与者。
- [原图与图源](images/SOURCES.md) 保留出处、裁剪和署名。在本节目录运行 `node labs/check.js` 复算两组实验（Node.js 18 或更高，无第三方包），单节渲染后验收图号、锚点、公式、键盘、窄屏和自适应高度。
