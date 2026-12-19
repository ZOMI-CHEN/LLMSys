<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.10 先进封装与 Chiplet

我希望这一节不再是对各种封装工艺的罗列，而是形成一条完整的技术演进主线：

**单片 SoC → 2.5D 多裸片集成 → Chiplet 异构架构 → 3D 高密度互联 → 三维电路划分与逻辑折叠。**

技术演进概念示意，非具体厂商芯片结构。各路线可以共存和组合，并非必然的线性替代关系。

## **一、章节定位**

本节是第五章 AI 芯片架构的收尾，前面已经介绍了芯片计算负载、数值精度、计算阵列、GPU、NPU、专用芯片和存算一体等技术。

5.10 应当从更高层次回答三个问题：

1. 当单裸片的集成能力遇到物理与经济约束时，计算能力如何继续扩展？
2. 当计算、存储和 I/O 分布于多个裸片时，如何实现高带宽、低延迟、低功耗的连接？
3. 当二维布局本身成为性能瓶颈时，如何通过三维集成重新组织芯片内部电路？

本节聚焦物理结构和硬件架构，不展开编译器、软件调度、分布式并行策略和机柜级网络。

**不安排任何新增仿真实验。** 可视化以原厂封装剖面、裸片布局、芯片实物、键合界面显微照片、论文原始曲线和产品公开数据为主。

## **二、推荐的完整三级目录**

建议将原来的三个二级目录扩展为六个。每个二级目录集中解决一个核心技术问题，避免变成不同厂商封装技术的产品手册。

# **5.10 先进封装与 Chiplet**

**1. 单片芯片的集成极限**

- 1.1 晶体管缩微与光刻尺寸限制
- 1.2 芯片良率与异构工艺集成
- 1.3 从几何缩微到系统集成

**2. 2.5D 与 3D 先进封装**

- 2.1 Interposer、RDL 与硅桥
- 2.2 CoWoS 与 EMIB 封装
- 2.3 SoIC、Foveros 与混合键合
- 2.4 HBM 与三维存储集成

**3. Chiplet 架构与硬件互联**

- 3.1 同构与异构 Chiplet
- 3.2 Die-to-Die 数据通路
- 3.3 UCIe、BoW 与专用互联

**4. AI 芯片的多裸片架构**

- 4.1 NVIDIA Blackwell 与 Rubin
- 4.2 AMD MI300 与 MI350
- 4.3 Intel Ponte Vecchio

**5. 韬定律与三维逻辑折叠**

- 5.1 从几何缩微到时间缩微
- 5.2 LogicFolding 电路结构与关键路径
- 5.3 三维互联密度与 Gear Ratio
- 5.4 三维逻辑集成与存算集成

**6. 封装级计算系统的工程约束**

- 6.1 带宽密度与通信能效
- 6.2 三维集成的供电与散热
- 6.3 封装良率、测试与制造成本

# **三、逐节写作规划与原始图推荐**

## **1. 单片芯片的集成极限**

这一节作为全文的引入，篇幅不宜过长，重点说明先进封装为什么成为 AI 芯片继续演进的必要技术之一。

### **1.1 晶体管缩微与光刻尺寸限制**

讲清楚三个不同的面积概念：

- 单个晶体管的物理尺寸。
- 单个裸片的面积及光刻曝光场限制（Reticle Limit）。
- 多裸片封装后的系统集成面积。

AI 芯片随着计算核心、片上 SRAM、HBM 控制器、片上互联网络不断扩张，单裸片难以无限扩大。因此，将多个裸片集成为一个逻辑计算设备成为重要的架构选择。

[Generative AI 2024 - Impact on Processors, Memory, Advanced Packaging and Substrates - Edge AI and Vision Alliance](https://images.openai.com/static-rsc-4/I-hqIOOkjGuLKfXtsSKA6btbS7qNVDICjFrlOpn2lfjMSa9jCko2dJ_uTisg8Uzy0XTBSKODRZkPSpNyvsrqHKlvYd024ZFOxM6MDGzgTYkBXasOABIy_lL1QllVsU05pPPU2x0L3ICIB68kE_1xrWqa54OIj4DpeyiQd1GFNvQ?purpose=inline)

[針對兆級規模參數量的AI需求打造 NVIDIA揭曉「Blackwell」新一代顯示架構 | 科技新情報 | udn科技玩家](https://images.openai.com/static-rsc-4/P12SOJwZdwDmaBLExgyCnCsCXmwp7AL_JPB7ZOMqlg9H-RR0D79lm1Y9OcjaK4_rk16AZpX6prGjR2jiZP8sRqdwMypH-lM4RTrWt-NhRIp-KugCit3PQmdLCaAOf7Bn7G6G8uc7jhcz8yICHyAGPD1mRpcAhgy7LeZUo5KrRQk?purpose=inline)

推荐利用 Hopper 单裸片与 Blackwell 双裸片的实际芯片结构对比引入，而不是使用抽象的摩尔定律时间轴。

### **1.2 芯片良率与异构工艺集成**

解释 Chiplet 的两个核心制造优势：

- 将大裸片拆分成较小裸片，有机会改善裸片制造良率。
- 计算逻辑、SRAM、模拟电路、I/O 可以分别采用不同的工艺节点。

可以使用经典的 Poisson 良率模型解释面积与缺陷率的关系，无须开展实验。

\\[ Y\_{\mathrm{die}}\approx e^{-D_0 A\_{\mathrm{die}}} \\]

其中 \\(D_0\\) 为单位面积缺陷密度，\\(A\_{\mathrm{die}}\\) 为裸片面积。

但不要简单得出 Chiplet 一定成本更低的结论，因为还存在额外的裸片互联面积、封装良率、测试、基板和组装成本。

### **1.3 从几何缩微到系统集成**

这里建立贯穿本节的技术框架：

- 晶体管级：提高单个器件的集成密度。
- 裸片级：优化计算单元、存储和互联布局。
- 封装级：集成更多功能裸片和 HBM。
- 三维电路级：缩短物理连线，实现更细粒度的功能划分。

在这里首次引入韬定律的核心思想，但具体技术原理留在第五节展开。

## **2. 2.5D 与 3D 先进封装**

这是本篇文章的物理技术基础，占全文约 25% 的篇幅。

### **2.1 Interposer、RDL 与硅桥**

一定要从芯片封装的剖面结构讲起，而不是直接介绍厂商名词。

[Using Underfill to Enhance Solder Joint Reliability](https://images.openai.com/static-rsc-4/0rgHev9xDArAEB6zNPAx2eWHApukNnaaPUfUnE5J95oblYyZY5kQgzLRoyNIJa6SxEmOX9k4L4mrjqGkNzpPL-44ZMw0_Gn1v0gYxQaBxDGdbyS5ZCIm5DKtWJiqcV4J3e5KWW12Biw7_VNnwL_wllQ3vgufLYA5uUIqHQKMkb4?purpose=inline)

**2D 封装**

裸片通过封装基板进行连接。

[High Bandwidth Memory (HBM) Technology for AI Applications](https://images.openai.com/static-rsc-4/etR69AG-zTrL71LIm2Vbg1d1ipcX40ZVX9qQ1r-BPXyETpKIOfUzWpqR_PiI9gJqhTgIiWCSV2dwYEVAJXQSd5QZPke8OHT8VBv-2GNQnK9UNJQf8DX-hF_o8KcEHtggOY_fpaDMo2AkyjmEUfCNL7yJg1HklpABT50GKwifVhI?purpose=inline)

**2.5D 硅中介层**

计算裸片与存储裸片在中介层上横向连接。

[Intel�̍����\�E�����x�p�b�P�\[�W���O�Z�p�uEMIB�v�̊T�v�F���c���̃f�o�C�X�ʐM�i109�j TSMC���������Ő�\[�p�b�P�\[�W���O�Z�p�i8�j - EE Times Japan](https://images.openai.com/static-rsc-4/a86-4K2rOLHjwE8mda_7FbHZdRBSbGnS5QZSaswE4KPUURNaj-rmpR80mvu06z04zgiSTJBx3gM62y03wHkzEv5IG8rHlsbzg_yje3sQgeOE2AHHBipn24mlAbyhlU1wWTB25-6DxWg_b6N-yaA2fgNVBIYnRg25N8HeHqVqzQ8?purpose=inline)

**局部硅桥**

在需要高密度互联的裸片边缘部署硅桥。

[Alchip Opens 3DIC ASIC Design Services](https://images.openai.com/static-rsc-4/d3QVsRPM8VQU1zZJAAM91mVcc8SsB9fNd6XySK9vSw4SjkXARW-n1f2C7jcq-cXZcxj4U5B7MuOUsFupiIrpBpR3NoDR4Pvdk-ny58suxHKRW_umO2O5YStCt_qu4KzJ5hRJ-bS_Z0i1HzKwGwkCgDFDXKG82knjNCHZcedgs_Y?purpose=inline)

**3D 堆叠**

有源裸片之间通过垂直互联连接。

正文应结合剖面图讲解：

- Die、Package Substrate、Interposer 的位置。
- RDL 重布线层。
- TSV 硅通孔。
- Microbump 微凸点。
- 硅桥与完整硅中介层的区别。
- 横向互联和垂直互联的数据通路。

### **2.2 CoWoS 与 EMIB 封装**

重点讲清楚台积电三种 CoWoS 方案在物理结构上的不同。

[台积电CoWoS封装-电子工程专辑](https://images.openai.com/static-rsc-4/0xSDuP2i7B4jF0VniuI4pvehV5sBp091Ezd8gq2lhOMc0b3GJoCu-MqTECJQ6Iv6H7We4Lf3c5FQD0EZXxl05EJF4JwJtrzyJLwxTXzOOVOXmWAebJUyOWgfXJSvcmtCaArmSVK1kjSqxUaNZtRIYP-xQvt1f4RunVsS2cFgEYo?purpose=inline)

**CoWoS-S**

完整硅中介层。

[Screening For Known Good Interposers](https://images.openai.com/static-rsc-4/X-KdNLwiGj71E6PQNhlnk6-LCrugox5HkKxIcDogd08iMh2D_ddBw30hfkdU4jza0IVgLlx2iEkYc5MNt_p6I_IfIgmEC8xg1vu6BthzqEvmRaovOECxaoDU6pkKX2jAFi0JHg1DnxE11YawtKjBbIqxlNOpQuajY34wUxlXBxQ?purpose=inline)

**CoWoS-R**

RDL 中介层。

[NVIDIA Changes Chip Packaging Technology, Temporarily Slowing Production](https://images.openai.com/static-rsc-4/qwEAskYiHvC9rdL2MUA1OAmMPZAGxT3RHzYY7QfCpRQZZkugri2gPbUzqO6ChYMfPys05LvdQfy3-yejI0myXo6BNW9udy8hjmmmbYNAZnINdL_7za83CxAC0ny6gwqGDCEew4rQKJFrgu2UFvPv26OHfNh_PCKkalgKJ2ZEHxg?purpose=inline)

**CoWoS-L**

结合 RDL 与局部高密度硅互联。

重点说明 CoWoS-L 并不是简单缩小版的 CoWoS-S，而是通过不同区域的互联密度需求重新组织封装结构，使大规模封装面积和局部高密度互联能够兼顾。

随后引入 Intel EMIB 的局部硅桥方案，与 CoWoS 进行技术原理对比。

**推荐原始资料：**

- [TSMC CoWoS 官方技术页面](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm?utm_source=chatgpt.com)：包含 S、R、L 三种封装的原始结构图。
- [TSMC HPC 3DFabric 技术平台](https://www.tsmc.com/english/dedicatedFoundry/technology/platform_HPC_tech_WLSI?utm_source=chatgpt.com)：解释整体技术体系。
- [Intel Foundry Advanced Packaging](https://www.intel.com/content/www/us/en/foundry/packaging.htm?utm_source=chatgpt.com)：EMIB 与 Foveros 系列技术原图。

### **2.3 SoIC、Foveros 与混合键合**

此处从横向集成过渡到垂直集成，为后面的逻辑折叠打好技术基础。

[Zhihu Frontier (@ZhihuFrontier) on X](https://images.openai.com/static-rsc-4/inp-bwLvgGfZdDG8rwyoZuiBppZeVhRG3Jx0oW8dvPDfijatC1dSPeGehSkJ2lMcmH4xjmkbvXOXnkMZ5-N_MKB1T5kv7WAWff83A95mTVC7u_B0bJKJ8pshmdyTFAtO0dj61oiCm3M3MsEBfIQON9fNsQ8ePFnC9zeE_QACcV8?purpose=inline)

[先进封装技术再进化：超高密度铜-铜混合键合为何值得期待？ – 芯智讯](https://images.openai.com/static-rsc-4/pYIxFLkkzdJOWhd_hrJbGJU_dAap6W0nTlfS_BFy3ZunsHTLi87dgXXgO1c1UM4STRSyM0PxzHx1LwAdCHx4ioaHKf61xdyqGhuF39TYw00Tr7-JKL6QVk7dxBpLLhvuFrWB_r-fN5xjSrp1oBYSsJLIVK5NBWNrLMHFktn4Qg4?purpose=inline)

重点讲解：

- Die-to-Wafer、Wafer-to-Wafer 键合方式。
- Face-to-Face 与 Face-to-Back 堆叠结构。
- 微凸点键合与混合键合的区别。
- 铜互联与介质键合界面。
- 互联间距（Pitch）对连接密度的影响。
- 多层垂直互联中的 TSV、信号和供电路径。

特别要说明：**SoIC 与 CoWoS 不是简单的竞争关系，二者可以组合使用。** 前者实现高密度三维裸片集成，后者可以进一步将堆叠后的裸片与 HBM 等器件集成在同一封装中。

推荐直接引用：

- [TSMC SoIC 官方资料](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/SoIC.htm?utm_source=chatgpt.com)
- [Intel Foveros Direct 3D Technology Brief](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2025-11/foveros-direct-3d-tech-brief.pdf?utm_source=chatgpt.com)
- [imec 3D Integration](https://www.imec-int.com/en/expertise/cmos-advanced/connect/3d-integration?utm_source=chatgpt.com)

### **2.4 HBM 与三维存储集成**

采用两种尺度的结构图，分别解释 HBM 内部堆叠和 HBM 与 GPU 之间的连接。

[OGAWA, Tadashi (@ogawa_tter) on X](https://images.openai.com/static-rsc-4/176-CI2oC_8JSTv2pwxs_E5vxZ9SpfiAT4JZssZ6hC_mXxsiBKOcx3AL9O2H3rhSDLYgu2UaComZYdZDj5tQmwtJCPQHjtNUzBr0BSUxeV8Ll0C7_aDZ7XY5NNmUDtclr8w3MAC_M01LEcwMzz_bKQ9MMCdfMTapkaNZo1VqoWw?purpose=inline)

[Part 1 : Beyond Power: The AI Memory Bottlenecks Investors Are Missing](https://images.openai.com/static-rsc-4/Rk9LzHl2SDqSGK10bmt6RI_zdOxXpnxokLzS4o_1u_1HIx3PNuH_H6owZixgKKkCgHs96dy57utzjoOl-dZ3_NH2icLGu6QFA07d88aO-sPlZ_PV4IAcdbk3wf4QgEF4nPaOzvMWGKrqWPgLAaaDkDQezUirctFiNns1dXfVxqU?purpose=inline)

需要明确区分：

- HBM 内部：DRAM Die、Base Die、TSV、垂直通道。
- HBM 外部：HBM PHY、存储控制器、Interposer。
- GPU 内部：计算单元、Cache、片上互联和 HBM 控制器。

可以引入 HBM3E 到 HBM4 的变化。以美光公布的产品为例，HBM4 的接口宽度扩展至 2048 bit，产品规格给出的单堆栈带宽超过 2.8 TB/s。

[image](https://www.google.com/s2/favicons?domain=https://jp.micron.com\&sz=32)

jp.micron.com



但不要将本节写成 HBM 存储技术综述，只需要讲清楚先进封装对 HBM 实现超宽接口、高带宽和高集成度的支撑作用。

## **3. Chiplet 架构与硬件互联**

这是从封装物理技术进入芯片体系结构的关键部分。

### **3.1 同构与异构 Chiplet**

建议采用一张统一结构对比图说明三种不同组织方式。

芯片功能组织的三种概念结构，具体的缓存、I/O 与控制器位置因产品设计而异。

分别讲解：

- **同构 Chiplet**：多个计算裸片复制或扩展计算资源。
- **异构 Chiplet**：Compute Die、I/O Die、Memory Die、Cache Die 等不同功能单元独立设计。
- **混合工艺 Chiplet**：根据不同模块的 PPA（性能、功耗、面积）特性选择制造工艺。

尤其要讲清楚 Chiplet 的划分粒度，不是所有的多裸片设计都具有相同的架构组织方式。

### **3.2 Die-to-Die 数据通路**

这一节要有足够的硬件技术深度，不能停留在高速接口协议的介绍。

典型分层 D2D 接口示意。细粒度三维逻辑互联不一定采用完整的封包协议层。

数据通路按照以下顺序展开：

计算单元 → Cache 或 NoC → D2D 接口适配层 → PHY → 封装互联线路 → 对端 PHY → 对端片上互联。

在此基础上说明：

- 并行接口与串行接口的设计取舍。
- 接口数据宽度、传输速率和物理距离。
- 流控、时钟同步、误码检测与重传。
- 一致性访问与普通数据传输的区别。
- D2D 接口带宽与裸片内 NoC 带宽的关系。

### **3.3 UCIe、BoW 与专用互联**

建议围绕开放互联与专用互联两个方向展开。

UCIe 需要覆盖：

- PHY、Die-to-Die Adapter、Protocol 三个层次。
- UCIe-S、UCIe-A 与 UCIe-3D。
- UCIe 2.0、3.0 的高速互联与三维封装演进。
- UCIe 3.0 支持 48 GT/s 与 64 GT/s 的数据速率选项。

  [image](https://www.google.com/s2/favicons?domain=https://www.uciexpress.org\&sz=32)

  UCIe Consortium



[\[1\] UCIe (Universal Chiplet Interconnect Express) 개요](https://images.openai.com/static-rsc-4/CQTvH8E_kAzVV9Acc6sAq0dZbr5-7rOq7BuB1rDZdV5eJOssbXx_eFuKCbBKoAiUNfMOQ1u9cgvYHLZAts2kQ-neiNvZpGCX4M1bWzGCwLRlapm7J6VSMfM67Vtj-kp0b7tNdzq5gKF0cuXmC-SwaKlpYNv6HcKX9Y_dFJEZMhk?purpose=inline)

[High-performance, power-efficient three-dimensional system-in-package designs with universal chiplet interconnect express | Nature Electronics](https://images.openai.com/static-rsc-4/7u5egQab5y6phCnXCGtILxEMADOjsOXG5McWmYQWPRKDcwyHMHEneEyPbHs2U_tn8stdyGMIAs7pWSnOtMHBdNpRgtInElR0tNY0bMDLLAm7YT2ecVvQG8-3uV0XYrPwdnZzZ4mwVg7FDuTAAkl_U_rdGiB1Q5CYnTbBiQ5QnQg?purpose=inline)

原稿中的 BoW 可以保留，但主要作为短距离并行 PHY 的对照，不需要与 UCIe 展开相同篇幅。

| 互联方案                | 核心定位              |
| ------------------- | ----------------- |
| UCIe                | 开放 Chiplet 互联标准体系 |
| BoW                 | 封装内裸片间并行 PHY      |
| NVIDIA NV-HBI       | GPU 内部双裸片高速互联     |
| NVIDIA NVLink-C2C   | CPU、GPU 等芯片间一致性互联 |
| AMD Infinity Fabric | AMD 多裸片及系统互联架构    |

这里尤其需要纠正一个容易出现的错误：

**Blackwell 两个 GPU 裸片之间使用的是 NV-HBI，不能直接写成 NVLink-C2C。** NVLink-C2C 可以通过 Grace Hopper 说明 CPU–GPU 紧耦合互联，但 NVSwitch、NVL72 和其他机柜级互联应放在后续系统硬件章节。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1



原始资料：

- [UCIe 官方规范](https://www.uciexpress.org/specifications?utm_source=chatgpt.com)
- [UCIe 3.0](https://www.uciexpress.org/specifications/ucie-3-0?utm_source=chatgpt.com)
- [OCP BoW PHY Specification](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html?utm_source=chatgpt.com)
- [NVIDIA Grace Hopper Superchip Architecture](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth?utm_source=chatgpt.com)

## **4. AI 芯片的多裸片架构**

这一部分是全文的核心之一。建议将真实芯片案例集中在三个有代表性的技术路线，而不是罗列十几款不同芯片。

### **4.1 NVIDIA Blackwell 与 Rubin：双计算裸片集成**

[針對兆級規模參數量的AI需求打造 NVIDIA揭曉「Blackwell」新一代顯示架構 | 科技新情報 | udn科技玩家](https://images.openai.com/static-rsc-4/P12SOJwZdwDmaBLExgyCnCsCXmwp7AL_JPB7ZOMqlg9H-RR0D79lm1Y9OcjaK4_rk16AZpX6prGjR2jiZP8sRqdwMypH-lM4RTrWt-NhRIp-KugCit3PQmdLCaAOf7Bn7G6G8uc7jhcz8yICHyAGPD1mRpcAhgy7LeZUo5KrRQk?purpose=inline)

[英伟达下调Rubin GPU显存带宽目标，HBM4量产瓶颈迫使其战略回调 - 科技区角](https://images.openai.com/static-rsc-4/NvuGq5EcNGK4KdfpWpEHfvUzu4lwuNWuglTqnUjLY7akM34U69LmuSSbHkJbmoilxBXLSAcSSuFbDeL1tAQx8Ux39RhYsgTzXYoxIFdXa5Oq23d6kwscwrvpEiSbsV-fhTa0tJDWwDEVQ7egoG5_Bo6k6rIJ1xRMaoNOODfHS1A?purpose=inline)

Blackwell 和 Rubin 代表了通过高速互联将两个计算裸片组织为统一 GPU 的技术路线。

Blackwell Ultra 的封装内部包含两个计算裸片，并通过 NVIDIA 公布的 10 TB/s NV-HBI 互联连接。Rubin 延续双裸片及高速内部互联的设计，同时引入 HBM4。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1



建议结合架构原图标注：

- GPU 计算裸片的边界。
- NV-HBI 接口的位置。
- HBM 控制器与 HBM 堆栈。
- L2 Cache 与计算核心之间的连接关系。
- 本地访问和跨裸片访问的可能数据路径。

**必须引用原始架构图：**

- [Inside NVIDIA Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era?utm_source=chatgpt.com)
- [Inside NVIDIA Rubin GPU Architecture](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai?utm_source=chatgpt.com)，重点使用 Figure 2。

不再重复第五章 GPU 架构部分对 SM、Tensor Core、指令系统等内容的介绍。

### **4.2 AMD MI300 与 MI350：三维异构 Chiplet 架构**

**我认为 AMD 的架构图比 NVIDIA 更适合用于讲解异构 Chiplet 的原理。**

[AMD Instinct MI300: новый взгляд на ускорители](https://images.openai.com/static-rsc-4/wr98HwmwFrE59DuqvVjiEtwLHQYbsEvzstad0MpIpAy8729X7ndKoBlar8edTvmzdUh9LS-mW-l4auXzXnmpdUStPmAJ2hfFrMhhgXLHu-mgRJGKY9G1Pqe3YOP-FY-dvk-0L8F9R8lZFPV5tYX6n819vqb1_BiZgTvIZPj33wM?purpose=inline)

[At Its Advancing AI Event, AMD Reveals New GPUs, Software, and Systems - News](https://images.openai.com/static-rsc-4/alIJ0Dk5JefilBjl7E9cohawXkqXtSbHipjHRpCySsbs8Y8yHDIlw6vlTWQCdb-iwSJKE5djMGvPBY8oShT5Q1BZUr-tm3D07lN0xzoKZGivpwAQOg7QGbYsqlM5tHfL2YKF8BJ8jqvN_nh_ZAdsxpAhpLkdTh9mRqv0iW6A-vY?purpose=inline)

AMD MI300X 与 MI350 系列的结构变化，可以帮助读者理解 Chiplet 并非简单的计算裸片数量扩展。

CDNA 3 · MI300X

CDNA 4 · MI350X/MI355X

根据公开规格绘制的功能数量对比示意，并非实际裸片布局。MI300X 与 MI350X/MI355X 的主要结构变化之一是 I/O Die 的重新划分。

[image](https://www.google.com/s2/favicons?domain=https://rocm.blogs.amd.com\&sz=32)

ROCm Blogs+1

正文应重点说明：

- XCD 承载计算资源及局部缓存。
- IOD 承载共享缓存、存储控制器及互联资源。
- XCD 与 IOD 之间采用垂直堆叠。
- HBM 通过封装内互联访问。
- 本地缓存访问与其他裸片访问存在不同的物理路径。
- 从四个 IOD 到两个 IOD 的架构演进，反映了芯片对存储和通信资源的重新组织。

**强烈推荐使用以下两份白皮书的原图：**

1\. [AMD CDNA 3 Architecture White Paper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf?utm_source=chatgpt.com)

- Figure 1：MI300 系列三维封装爆炸图。
- Figure 2：不同 MI300 产品的功能架构对比。

2\. [AMD CDNA 4 Architecture White Paper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf?utm_source=chatgpt.com)

- Figure 1：MI350 多裸片封装结构。
- Figure 5：多裸片存储与 I/O 系统架构。

### **4.3 Intel Ponte Vecchio：复杂异构多 Tile 集成**

[Intel’s “Ponte Vecchio” GPU Better Not Be A Bridge Too Far](https://images.openai.com/static-rsc-4/KiI54Ao7-agqk1Uwbe-TM_f_JEnAWe2n5I1Av01yX6hG2x1mYENBIPs7yhh2AtQPRCdv0SE4vzB13g0qbMnM2_eV8EiJ7fV_VNP89CXLIC-OBn4AcW5w3cNV_hKxGipkLXW3YOmG5QTxJPwOIxdXtIhp4fFNaLsd0cKuKnLMK3c?purpose=inline)

[Intel Xe HPC Multi-Chip Module Pictured: "Xe-HPC alias Ponte Vecchio" | \[H\]ard|Forum](https://images.openai.com/static-rsc-4/-z1R2L2-1IU_2BuaK9VDjquAuzblneKUjGOG0Z95PTImhoIt1P9BHTL99jhaMI6albPzMcc_CHleUr6ur33fyxFMN1-7b8zyfZnt8rEldUVJqEYJDzbz3hINzM6kPGIvklwjdg5tzNLPcJGlUZYqUVKjmquM-Xn_GYlGxEz6kdM?purpose=inline)

尽管 Ponte Vecchio 并非最新一代产品，但它是讲解复杂多裸片异构封装非常有价值的案例。

该芯片集成了 47 个有源 Tile，并结合 EMIB 与 Foveros 技术。

[image](https://www.google.com/s2/favicons?domain=https://hc33.hotchips.org\&sz=32)

hc33.hotchips.org



利用原图讲解 Compute Tile、Rambo Cache Tile、Base Tile、Xe Link Tile，以及垂直和横向互联之间的关系。

推荐原图：

- [Hot Chips 33：Intel Advanced Packaging Tutorial](https://hc33.hotchips.org/assets/program/tutorials/Tutorial_Mahajan_Sane_HotChips_2021_Talk_final_Formatted_1.pdf?utm_source=chatgpt.com#page=37)，重点使用第 37 页的封装爆炸图。
- [Hot Chips 34：Intel Ponte Vecchio GPU Architecture](https://hc34.hotchips.org/assets/program/conference/day1/GPU%20HPC/Intel_s%20Ponte%20Vecchio%20GPU%20-%20Architecture%20Systems%20and%20Software%20FINAL.pdf?utm_source=chatgpt.com)

这三个案例形成非常好的对照：

- NVIDIA：同构计算裸片扩展。
- AMD：计算与 I/O 异构三维集成。
- Intel：复杂多功能 Tile 集成。

## **5. 韬定律与三维逻辑折叠**

**这是此次章节调整中最重要的新增内容，建议占全文约 20%—25%。**

它能够将 5.10 从传统的先进封装技术介绍，提升到后摩尔时代 AI 芯片物理架构演进的讨论。

### **5.1 从几何缩微到时间缩微**

根据何庭波 2026 年发表的论文，韬定律试图通过降低不同层级的特征时间常数，建立从半导体器件到电子系统的统一优化目标。

根据韬定律公开框架归纳的四个优化层级。本节主要讲器件层与电路层。

这里建议同时介绍传统电路的延迟来源。

\\[ t\_{\mathrm{critical}} \approx \sum_i t\_{\mathrm{gate},i} + \sum_j t\_{\mathrm{wire},j} \\]

对于简化的均匀分布 RC 互联线，其延迟量级可以表示为：

\\[ t\_{\mathrm{wire}}\propto rcL^2 \\]

其中 \\(r\\) 和 \\(c\\) 分别表示单位长度电阻和电容，\\(L\\) 为互联长度。

当先进工艺下互联延迟逐渐成为关键路径的重要组成部分时，缩短互联长度本身就可能带来性能与能效收益。

这里必须保留学术严谨性：韬定律是华为提出的产业演进原则与跨层优化框架，不能直接表述为已经普遍验证的、能够全面取代摩尔定律的物理定律。

### **5.2 LogicFolding 电路结构与关键路径**

这一小节建议成为本章最重要的原理图讲解之一。

逻辑折叠原理概念图：红线代表关键路径。用于解释三维划分的目的，不代表华为实际电路布局或实测路径长度。

普通 Chiplet 主要在功能模块层面进行拆分，例如将计算核心和 I/O 控制器分开。

LogicFolding 则试图进一步打破传统的平面电路布局，在更细粒度上划分逻辑和存储电路，通过超高密度垂直互联重新连接。

需要讲清楚：

- 组合逻辑与时序逻辑的物理实现。
- 寄存器之间的关键路径。
- 二维布局中的横向互联长度。
- 将部分电路划分到不同有源层后的路径变化。
- 关键路径优化对工作频率、电压和功耗的影响。

**必须使用华为原论文 Figure 2 和 Figure 3：**

[华为发布V2版韬定律论文，首次公开麒麟2026量产实测数据](https://images.openai.com/static-rsc-4/bEJRoL_dsgwoMYSRuC4nChi1XVq-4EOFKnuiXgNZvAFjSph0kvXMEG-TnI8gMsrnWF3-Ev8Q4wO8P7GzSgMhvJzxVcPQz-HakayhgK9hujpu0yT57eKzZhWfO3nm9PKHYdW0Uyk5jfwPm_azJz792GO08HqgFsg7oALKG6qR1vI?purpose=inline)

[韬定律更新！华为展示麒麟2026-2029 主频提升明显：功耗降近50%、已开始流片 - 青年观察网](https://images.openai.com/static-rsc-4/6D5R5gnF4u_DgSh9h3XLOEeY2VKRDER_yfx51hLjYnNb3qu_QocChJftpWE_yGBaFMnOU_rkQcgKHN9j2pIJ2gthJUwUwtcSAinSMWoPJuc-LZ_zshP-VTff3snWZgouBoq0jSAdAj_cTfiCTL1nmx-G7qm22aQkYDiaHiBy-mE?purpose=inline)

- Figure 2：LogicFolding 原始原理示意图。
- Figure 3：麒麟 SoC 架构示意及键合界面剖面图。

原始论文：[A Time Scaling Theory for Multi-Layer Electronic Systems，正式出版版 PDF](https://scis.scichina.com/en/2026/183401.pdf?utm_source=chatgpt.com)。

### **5.3 三维互联密度与 Gear Ratio**

这是普通先进封装介绍经常忽略的部分，但是要讲清楚逻辑折叠，必须说明为什么它需要远高于传统 Chiplet 的连接密度。

华为论文提出了 Gear Ratio，也就是混合键合互联间距与顶层金属布线间距之间的比例关系。

\\[ g=\frac{p\_{\mathrm{bond}}}{p\_{\mathrm{metal}}} \\]

其中：

- \\(p\_{\mathrm{bond}}\\)：混合键合连接间距。
- \\(p\_{\mathrm{metal}}\\)：对应金属布线层间距。

**较大的 Gear Ratio**

跨层连接较稀疏，适合较粗粒度的模块划分。

**较小的 Gear Ratio**

跨层连接更密集，有机会支持更细粒度的电路划分。

Gear Ratio 的物理意义在于：当垂直连接密度逐渐接近片内线路所需要的互联密度时，电路设计受到的裸片边界约束有机会降低。

在理想二维阵列中，单位面积连接数量大致满足：

\\[ \rho\_{\mathrm{bond}}\propto \frac{1}{p\_{\mathrm{bond}}^2} \\]

这能够从基本物理关系解释：

- 为什么传统封装不适合任意细粒度地拆分电路。
- 为什么 Hybrid Bonding 是逻辑折叠的重要基础。
- 为什么仅仅增加堆叠层数，还不足以实现逻辑折叠。

当然，实际可用连接密度还取决于信号、供电、接地、制造规则及布线资源，不能直接将几何连接密度等同于有效数据带宽。

### **5.4 三维逻辑集成与存算集成**

这里应该将华为 LogicFolding 放到更广泛的业界技术演进中，避免文章变成单一厂商技术介绍。

[ISSCC 2022: AMD nennt Details zum 3D V-Cache und Ringbus (Update) - Hardwareluxx](https://images.openai.com/static-rsc-4/A9ACmHkPB8kFUntC5FtSD3RIb2j4qdVxS4tV5AkbCHf6b1ddeTdjHPwzwmjg89-AT-2SVcEiGYZXKZKbhGNnQNaMCKzR7QaVeDyzPCAC_l5NRP8pS1FA9orp9bEdUSpz89kzEITmKjezY_f0sDAnL488K38383JZS-EUJeB2FpU?purpose=inline)

**Logic + SRAM**

通过三维集成扩展片上存储容量。

[AMD Instinct MI300: новый взгляд на ускорители](https://images.openai.com/static-rsc-4/wr98HwmwFrE59DuqvVjiEtwLHQYbsEvzstad0MpIpAy8729X7ndKoBlar8edTvmzdUh9LS-mW-l4auXzXnmpdUStPmAJ2hfFrMhhgXLHu-mgRJGKY9G1Pqe3YOP-FY-dvk-0L8F9R8lZFPV5tYX6n819vqb1_BiZgTvIZPj33wM?purpose=inline)

**Logic + Logic**

不同功能层之间进行三维集成。

[Imec 解决了 3D HBM on GPU 架构中的热极限-电子产品世界手机版](https://images.openai.com/static-rsc-4/GQSumbfGf-9inxxUHElpNLquoEOaEfH9Mzo3eK11hlXmBX77kT_qIXvwfS0XkROJygaR4L2s7-qjXiwaaElXqGDKlqAXqlGqlralZwRlVGYGfvMCk0Rk4s9krRtIijH87auNHKYvLIhyxk6VS2iWZQWL19OLAQERg_ea0RtVvAM?purpose=inline)

**Logic + HBM**

研究探索更短的计算与主存连接路径。

[Huawei công bố “định luật mới” thay thế Định luật Moore, chuẩn bị tạo ra chip tương đương 1,4nm dù bị chặn máy EUV](https://images.openai.com/static-rsc-4/CyRrJlAuMFKUrDWaSLFkU0oviRlRTIVkq1nVOXC1sViQOgwrUma-72rm0h2WsJ60zGVOh6Ct7Wn1aAMczcCsWHlCKut2jiE96MHeHU2OAcqX0hhHwbHho6_WVUWmZH8N-jMvKN70g27XqKy_x0wbuYo-7uSOKUBB_5lt7qKp8JE?purpose=inline)

**3D LogicFolding**

进一步关注电路级划分与关键路径优化。

推荐结合：

- [AMD 3D V-Cache](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html?utm_source=chatgpt.com)
- [imec 3D-SOC Design and Backside Interconnects](https://www.imec-int.com/en/articles/imec-highlights-benefits-3d-soc-design-and-backside-interconnects-future-high-performance?utm_source=chatgpt.com)
- [imec 3D HBM-on-GPU Thermal Study](https://www.imec-int.com/en/press/imec-mitigates-thermal-bottleneck-3d-hbm-gpu-architectures-using-system-technology-co?utm_source=chatgpt.com)

这里也可以与 5.9 存算一体形成联系，讨论缩短存储与计算之间的物理距离。

但必须注意：**将存储和计算裸片垂直堆叠属于三维存算集成，不一定属于存内计算（CIM）。** 如果计算仍由独立逻辑单元执行，就不能称为存内计算。

## **6. 封装级计算系统的工程约束**

这一节应该将前面的先进封装与 Chiplet 技术统一到实际芯片的 PPA、成本和可靠性约束中。

### **6.1 带宽密度与通信能效**

建议重点使用以下四个指标：

| 指标     | 单位       | 物理意义            |
| ------ | -------- | --------------- |
| 总互联带宽  | TB/s     | 裸片之间的数据传输能力     |
| 边缘带宽密度 | GB/s/mm  | 单位裸片边缘长度的传输能力   |
| 面积带宽密度 | GB/s/mm² | 单位键合面积的数据传输能力   |
| 互联能效   | pJ/bit   | 每比特数据跨裸片传输的能量成本 |

可以使用简单公式说明总带宽：

\\[ B\_{\mathrm{D2D}}=\frac{N\_{\mathrm{lane}}R\_{\mathrm{lane}}\eta}{8} \\]

并说明数据传输功率：

\\[ P\_{\mathrm{link}}=R\_{\mathrm{bit}}E\_{\mathrm{bit}} \\]

但是不需要为此编写实验脚本。

建议引用厂商真实的互联技术参数，例如 NVIDIA Grace Hopper 公布的 NVLink-C2C 双向带宽为 900 GB/s，传输能耗为 1.3 pJ/bit。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



在对比 UCIe、BoW、NV-HBI 等接口时，要严格区分单向带宽、双向带宽、原始传输速率以及有效载荷带宽，避免将不同口径的数字直接放在同一张柱状图中。

### **6.2 三维集成的供电与散热**

原来的 reference 对这一点关注不足。三维集成不能只讲密度和性能收益，而不讲热管理。

[| SMRL](https://images.openai.com/static-rsc-4/yOpTeJgn_tVr3TAdcrUiuMqWjHcyZg3fUI0um3oll36J3lo-Sjz5OQi3nmo3yiKouwoj5AbV8YRXgsBTxknZyRQJHFVUgIZy1ZM1rQGKFuQnQvq3DTd85Ct-hrNTlK56BVEkWmut-uaqNHq_O1jaJLkunkEgygDfKB1xu5pvlCM?purpose=inline)

[HBM on GPU: Thermal Challenges and Solutions - IEEE Spectrum](https://images.openai.com/static-rsc-4/08xsmkzVTKh2U58_6DoCQAg3lffkU3TvkAUgP_F-pmW7k7Vg-Dug0LUyS9e4qdtc_Pn2hN7e0r5BZGvsYNEheokjYA8sav7BoHsKgqZbV2AywKtT825XHpO1fNODfX41i-X11OfVqlvnulFdHtugQVFzRH679upk1lwsz_JgLvk?purpose=inline)

重点介绍：

- 多层有源逻辑的功耗密度。
- 不同堆叠层的热传导路径。
- 中间层热点以及温度分布不均匀。
- 垂直供电网络及 IR Drop。
- 缩短数据搬运路径带来的动态功耗收益。
- 散热结构、堆叠规划对持续工作频率的限制。

**这里强烈建议融入华为 2026 年 9 月的最新研究。**

何庭波发表的 [Huawei's τ Chip Was Supposed to Melt?](https://arxiv.org/abs/2609.04287?utm_source=chatgpt.com) 对麒麟 2026 的 NPU、GPU、CPU 模块进行了功耗和功耗密度分析。

例如，论文 Figure 1 报告的 NPU 数据如下：

### **麒麟 NPU 逻辑折叠前后对比**

论文报告数据，平面版为比较基准

NPU 性能（TOPS）

平面设计

29

折叠 · 等性能

29

折叠 · Turbo

70

归一化功耗

平面设计

1.00×

折叠 · 等性能

0.34×

折叠 · Turbo

1.37×

归一化功耗密度

平面设计

1.00×

折叠 · 等性能

0.27×

折叠 · Turbo

1.07×

数据来源：2026 年 9 月论文 Figure 1，为作者报告的特定 NPU 实测结果，并非本文仿真。

[image](https://www.google.com/s2/favicons?domain=https://borowiecki.dev\&sz=32)

borowiecki.dev

这比自己设计一个假设性的散热仿真更有说服力。

不过，应该同时说明：

- 等性能模式下的功耗下降与 Turbo 模式下的性能提升是两个不同的工作点。
- 功耗密度下降不等于所有堆叠层的结温必然下降。
- 移动 SoC 的功耗结果不能直接外推到千瓦级 AI 加速器。
- 该数据是作者报告的研究结果，不应描述为独立第三方验证。

### **6.3 封装良率、测试与制造成本**

最后讲清楚 Chiplet 不是免费的性能扩展。

重点包括：

- Known Good Die（KGD）筛选。
- 裸片测试与堆叠后测试。
- 键合界面的缺陷与可靠性。
- 多裸片组装的良率累积。
- Interposer、基板、HBM 和封装成本。
- 不同集成方案之间的性能、功耗、面积、成本及良率取舍。

用一段总结结束第五章硬件主线：AI 芯片的计算能力不仅取决于算术单元和制造节点，也取决于架构重新划分、存储组织、互联密度以及先进封装所允许的物理集成规模。

# **四、建议增加的核心第三方原图**

正文建议保留约 15 张具有独立技术信息的原始图，不需要每个三级目录都机械地配图，也不需要堆叠大量自绘流程图。

| 优先级 | 原图                                 | 正文位置 |
| --- | ---------------------------------- | ---- |
| P0  | TSMC CoWoS-S/R/L 剖面结构              | 2.2  |
| P0  | Intel EMIB 硅桥结构                    | 2.2  |
| P0  | TSMC SoIC 三维键合结构                   | 2.3  |
| P0  | Hybrid Bonding 界面显微图               | 2.3  |
| P0  | HBM 堆叠及 TSV 剖面图                    | 2.4  |
| P0  | UCIe 协议及 PHY 分层图                   | 3.3  |
| P0  | Blackwell 双裸片架构图                   | 4.1  |
| P0  | Rubin GPU 原始架构图                    | 4.1  |
| P0  | AMD CDNA 3 Figure 1                | 4.2  |
| P0  | AMD CDNA 4 Figure 5                | 4.2  |
| P0  | Intel Ponte Vecchio 封装爆炸图          | 4.3  |
| P0  | 华为 LogicFolding Figure 2           | 5.2  |
| P0  | 华为麒麟芯片及键合剖面 Figure 3               | 5.2  |
| P1  | imec 3D-SOC 存算集成架构图                | 5.4  |
| P0  | 华为 9 月论文 NPU/GPU/CPU 功耗对比 Figure 1 | 6.2  |

对于所有实际厂商芯片的原始架构图，建议优先使用官方原图，而不是让 Codex 根据文字描述重新绘制。

上文展示的检索图片用于提示视觉素材的选取方向；正式入书应从列出的原论文或官方资料取得准确原图，并核对版权授权、图号和图注。

# **五、贯穿 LLMSys 参考模型的写作切入点**

原稿提出对照单封装、同托盘和跨服务器的带宽，我建议修改为：

**对照不同大模型工作负载在封装内部产生的数据搬运，以及这些数据经过的裸片边界。**

**LLMSys-50B Dense**

权重、激活、KV Cache 与中间张量的物理访问路径。

**LLMSys-500B-A40 MoE**

专家权重驻留、路由后的激活及聚合数据可能产生跨裸片访问。

概念性硬件数据通路示例，不代表两个参考模型能够完整部署在单一芯片封装内，也不预设具体张量划分方案。

除此之外，可以增加一段不同模型的硬件需求分析：

- **Dense / MoE**：权重和 KV Cache 容量、访问带宽以及计算裸片间的通信压力。
- **多模态模型**：视觉、语言和语音模块所产生的不同计算与存储需求。
- **Diffusion / DiT**：反复执行的计算过程、大规模中间激活与存储访问。
- **视频生成 / 世界模型**：更长的时空序列对存储容量、通信密度和持续功耗提出的要求。

不必重新展开模型算法，不需要设计软件映射方案，也没有必要为每个模型单独增加实验。

# **六、建议重点引用的华为原始资料**

[华为提出“韬定律”，2031年芯片等效密度有望达到1.4纳米|半导体|何庭波|电路|财经|系统_新浪新闻](https://images.openai.com/static-rsc-4/KHtJBPpFmy6GfyVW-oyn5QkpdSxxmwidmtiDmGfNIeR7BZnclr_ABRMWIn5khbYjzmADDaKTphtdVv_7nWNPYJSmtrcpunKP8uelYAduHADCbNpPvPEcLUsP3SsLZqi_YqjKXwOrRBxC-X_4-wJE9KMkf1Yo5KEkh0NagkxtGIo?purpose=inline)

**华为发表韬（τ）定律**

2026 年 5 月，IEEE ISCAS 主旨演讲。

用于本节技术背景及四层优化框架。

[华为官方发布](https://www.huawei.com/cn/news/2026/5/ieee-iscas-tau-scaling?utm_source=chatgpt.com)

[La nouvelle architecture de puce de Huawei peut-elle vraiment rivaliser avec TSMC et Intel ?](https://images.openai.com/static-rsc-4/3ydi_wrC_LdKO1qau9IC6xqQNDH5i0MIJjcRDTxGj0_gui3OGBoCcwzwJgLP6NRI1aFV6QSEapXhEZwlQvajL3s9BUaOvhwRew_sJoeRjM1An1OioNhgjnIIm7gSZvJ1XQzQgPnfO7L93Nl7E86xMYKnZVfBDi-pD38xMHdJmoI?purpose=inline)

**A Time Scaling Theory for Multi-Layer Electronic Systems**

2026 年 7 月，正式发表的立场论文。

作为韬定律、Gear Ratio、LogicFolding、混合键合及技术路线图的主要依据。

[期刊正式版](https://doi.org/10.1007/s11432-026-5028-5?utm_source=chatgpt.com) · [论文 PDF](https://scis.scichina.com/en/2026/183401.pdf?utm_source=chatgpt.com)

[HUAWEI технологиялық серпіліс әкелетін Tau масштабтау заңын таныстырды](https://images.openai.com/static-rsc-4/sy9zRnVdf34c6yEn5JfxiBaojXWQrJMcWCnNtDPpj3Ue0yITdwHOYtHutbvCLKF5CnqZsn1IgeB5RnRJ93bd6k0WCdqWxmQIK7G2AYt-IF03hEnsy2bEPl8mnyn_KnxGXJCVj4CTqjG001uX7WLGaDdlFJS8GkCpNSs9KY3J0yU?purpose=inline)

**Huawei's τ Chip Was Supposed to Melt?**

2026 年 9 月，热管理专题预印本。

用于三维集成的功耗、功耗密度与热管理分析。

[arXiv 原论文](https://arxiv.org/abs/2609.04287?utm_source=chatgpt.com)

需要明确将论文中已报告的芯片数据、当前技术实现、未来产品路线图分开。例如华为关于 2031 年晶体管密度以及 2035 年硬件集成规模的预测，应标记为技术目标或路线图，不作为已经实现的产品性能。

# **七、给 Codex 的写作要求**

可以将上述完整规划与下面的执行要求一起交给 Codex。

请撰写《LLMSys 大模型系统》5.10 先进封装与 Chiplet。

本节是第五章 AI 芯片硬件架构的收尾。按照以下六个二级目录组织正文：

1. 单片芯片的集成极限
2. 2.5D 与 3D 先进封装
3. Chiplet 架构与硬件互联
4. AI 芯片的多裸片架构
5. 韬定律与三维逻辑折叠
6. 封装级计算系统的工程约束

**内容主线**

围绕单裸片 SoC、2.5D 多裸片集成、异构 Chiplet、3D 集成与 LogicFolding 的技术演进，讲清楚物理结构、硬件组织、数据通路与工程约束。

重点讲解 Interposer、RDL、TSV、Microbump、Hybrid Bonding、CoWoS-S/R/L、SoIC、EMIB、Foveros、HBM、UCIe、BoW。

使用 NVIDIA Blackwell/Rubin、AMD MI300/MI350、Intel Ponte Vecchio 的实际架构作为三种多裸片设计案例，明确计算裸片、存储、I/O、Cache 以及互联的位置与数据路径。

区分 NVIDIA NV-HBI、NVLink-C2C 和 GPU 间 NVLink 的技术层次，不展开机柜级网络及跨服务器互联。

**重点新增韬定律与 LogicFolding**

以何庭波 2026 年 7 月正式出版论文及 9 月热管理预印本为主要依据，介绍：

- 时间缩微与几何缩微的关系。
- 关键路径与互联 RC 延迟。
- LogicFolding 的三维电路划分。
- Gear Ratio 与混合键合互联密度。
- 三维电路划分与普通 Chiplet 的区别。
- 逻辑折叠的性能、面积、功耗及散热收益与约束。

明确区分已报告的工程数据、研究结果及未来预测，不将技术路线图当作量产事实。

**图文要求**

优先使用台积电、Intel、NVIDIA、AMD、华为、UCIe Consortium、imec、Hot Chips 的原始技术图。

实际产品架构必须尽可能使用厂商原图，不重新绘制未经证实的内部结构。原图应融入相关三级目录，与原理、物理结构及数据通路进行联合讲解。

需要时可补充统一风格的原理对比图，采用白色或透明背景，减少图标和装饰元素。

**实验与数据要求**

本节不设计仿真实验，不新增实验目录、仿真脚本或人为构造的性能曲线。

允许引用论文中的实测数据、原始曲线、封装显微照片、产品规格及带宽数据。标明测试条件、数据来源与比较口径。

**全书一致性要求**

结合 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE，说明权重、激活、KV Cache、专家数据的封装内物理访问路径；同时兼顾多模态、Diffusion、视频生成及世界模型负载。

不要展开算法推导、模型映射、编译器、软件调度和分布式系统实现。

正文以技术原理为主，以第三方原图和真实硬件案例为证据，减少表格，避免技术名词堆砌。

所有参考论文、图片链接、版本及图号先在 reference.md 中完成核对，再进入 main.md 写作。

## **八、最终建议**

我更倾向于保持现有标题 **5.10 先进封装与 Chiplet**，不用为了韬定律而改变整节标题。

建议正文篇幅分配为：

单片芯片的集成极限

10%

2.5D 与 3D 先进封装

25%

Chiplet 架构与硬件互联

15%

AI 芯片的多裸片架构

20%

韬定律与三维逻辑折叠

20%

封装级工程约束

10%

建议写作篇幅分配，并非实验数据。

经过这次调整，我对新大纲的评价是 **9/10**。剩余的不确定性主要在于华为 LogicFolding 的公开技术细节、实际 AI 加速芯片中的应用程度以及厂商未来路线图的验证情况，需要在正式写作时严格控制论述边界。

本轮判断基于你上传的 reference 和检索到的公开技术资料；GitHub 第五章目录未能通过网页检索完整读取，因此没有对相邻章节逐段进行重复性核查。

我认为这一节最有价值的地方，是让读者认识到：**AI 芯片的扩展已经不只是增加计算单元和缩小晶体管尺寸，也正在转向对裸片、存储、互联乃至电路本身的三维重新组织。**