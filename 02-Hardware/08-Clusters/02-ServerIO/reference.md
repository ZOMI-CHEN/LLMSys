<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.2 AI 服务器与机柜结构

读者学完第5章 AI 芯片、第6章 AI 互联与网络、第7章 AI 存储之后，到了第8章，应该看到的是这些硬件如何被真正组装成一个完整的 AI 计算系统。

| 当前大纲内容                        | 修改建议              |
| ----------------------------- | ----------------- |
| CPU、GPU/NPU、NIC、DPU           | 保留，强化实物与硬件拓扑的对应关系 |
| PCIe Root Complex、PCIe Switch | 压缩，相关原理已在6.3讲解    |
| NUMA、GPU-NIC Affinity         | 保留硬件拓扑层面的解释       |
| RDMA、Queue Pair               | 删除，第6.9节已覆盖       |
| Host DRAM、SOCAMM              | 融合到服务器硬件结构中       |
| CXL Memory Expansion          | 压缩，不再独立展开         |
| Compute Tray、Switch Tray      | 重点强化              |
| Backplane、Blind Mate、Busbar   | 重点强化，增加实物及拆解图     |
| 机柜空间、承重、可维护性                  | 保留，增加实际工程案例       |
| AI 服务器产品形态演进                  | **新增，作为本节重点**     |
| 通用机柜到整柜计算架构的演进                | **新增，作为本节重点**     |

本节应该从**器件原理转向系统集成，从逻辑拓扑转向物理实体**。

## **参考你之前的 B 站课程**

我查到了你2025年8月发布的《AI服务器爆炸图鉴》，以及同系列的[《AI机柜、服务器机柜爆炸图鉴》](https://www.bilibili.com/video/BV1DwtSzGE7Q/?utm_source=chatgpt.com)。

根据公开课程目录和第三方内容摘要，你原来的课程思路是：

- 通用服务器的物理结构与逻辑拓扑。
- GPU 服务器的硬件形态。
- 国产 NPU 服务器的内部结构。
- 通过实际产品的3D拆解图，理解各个硬件模块的位置和组织方式。

  [image](https://www.google.com/s2/favicons?domain=https://www.bilibili.com\&sz=32)

  bilibili.com+2



我认为这个思路比当前 `reference.md` 更适合8.2。不过，电子书还应该进一步加入 CPU-GPU Superchip、模块化计算托盘、整柜计算和开放机柜架构等新的系统形态。

需要说明的是，我此次核查到了视频的公开目录、简介及第三方摘要，但没有成功逐帧观看完整视频，因此不会把第三方摘要当作完整视频内容。

# **二、重新定位 8.2 的技术主线**

本节建议围绕五个问题展开：

1. AI 服务器与传统通用服务器的硬件结构有什么区别？
2. GPU/NPU、CPU、内存、网卡等器件如何组成完整的 AI 服务器？
3. 为什么 AI 服务器逐渐从 PCIe 插卡走向加速器底板、计算托盘？
4. 为什么机柜正在从设备容器演变为计算系统？
5. AI 整柜系统面临哪些新的物理集成与工程约束？

建议设计一张贯穿全文的技术主线图。

■ 加速计算■ 交换模块■ 供电母排■ 液冷管路

正式文章中，建议使用真实产品图组成这张主线图，而不是单纯使用上面的示意图。

# **三、建议修改后的章节大纲**

建议控制为 **5个二级标题，尽量减少三级标题**。

| 章节             | 核心内容                        | 建议篇幅 |
| -------------- | --------------------------- | ---- |
| 1. AI 服务器的硬件演进 | 通用服务器、PCIe 加速服务器、加速器底板服务器   | 15%  |
| 2. AI 服务器硬件架构  | 物理结构、逻辑拓扑、器件协同              | 30%  |
| 3. 模块化计算托盘     | CPU-GPU Superchip、计算托盘、系统解耦 | 20%  |
| 4. AI 机柜与整柜架构  | 机柜形态、交换托盘、背板、盲插与布线          | 25%  |
| 5. 服务器与机柜工程约束  | 算力密度、空间、承重、维护               | 10%  |

## **1. AI 服务器的硬件演进**

这一节不要一上来就讲 PCIe Root Complex、NUMA 等技术原理，而是从真实服务器形态的变化入手。

[Hua Wei Fusionserver 1288h V6 Server 2u 4316 CPU 19in Server Rack Server - CPU and Xfusion price](https://images.openai.com/static-rsc-4/BTzAYhhbQBdnWsEImVWQ641xS2ukIoEMASi-tPedQ35mYoAnmbOTh6AbGhw70FqL6sxggUJ8zBYafoel8G_v6Zv1FCN4zqB9hqOOTatxWZ6lFi0ZiMjr0jKhVXLMJwPVFJI185UMINmvYzSaJVlFNJYmCDNvPj5qI93xeOptCMg?purpose=inline)

**通用服务器**

CPU、DIMM 与 I/O 扩展

[Dell PowerEdge R760xa Servers | ETB Technologies](https://images.openai.com/static-rsc-4/Be6C6g9x4qu8ap4Luip4Iu8mf22Ce09GQSQLJh7vuK5e2tm164hNi8YL0Y6wG-fTfIXmn2M4BgePCDEayEmkF0cnjdv8Ilj5RNHbY7X6SEF_Zhn3QmXFb0bl1vau1VbAgiSVezp6Wt2R5kYr2PlLStLlNo_hQLLZAS0km6Wl0OM?purpose=inline)

**PCIe AI 服务器**

主板与独立加速卡

[NVIDIA HGX B200 8x GPU Baseboard - 8x B200 SXM2 180 GB HBM3e  – SMTTR - Standard Matter](https://images.openai.com/static-rsc-4/YpkObwd_Se46rizxuZgM4HDf-9f3MyeDw3atMT__g1DZA1hBhhpYNYa7ySZmhqkQV_-1ZYIZ3knDWWDlYVE5Z_oqhaAEBqTEyLsINOXuG-tPkoRN9y6mtT6Fm33CcTMzawZ79kn0L6y4Qtf-n3fGkfoj7YdEHwR2kFkgVtVutEE?purpose=inline)

**底板式 AI 服务器**

GPU 与高速互联底板

建议重点介绍三类服务器：

### **1.1 从 CPU 中心到加速器中心**

保留你之前视频中通用服务器的拆解案例，但不要大篇幅介绍传统服务器知识。

主要解释传统服务器与 AI 服务器之间的变化：

- CPU 不再是主要算力来源。
- GPU/NPU 数量、尺寸和功耗大幅提高。
- 内存容量与带宽围绕加速器重新组织。
- 网卡数量增加，并且更加关注与计算芯片的亲和性。
- 服务器内部空间从 CPU、DIMM、硬盘为主，逐渐向加速器底板、散热模块、高速 I/O 模组倾斜。

### **1.2 不同 AI 加速器的硬件形态**

[NVIDIA H100 | NVIDIA データセンターGPUシリーズ | 株式会社アスク](https://images.openai.com/static-rsc-4/kwkBYvdUY8Z2GobOxCEFXybxclpnPOitE5_zc2RyXuJ93HsN8CF7uwapGeOx-Bi7jkzp16Y2M5nQB1c054HMJJJ8WGbHM1bc3P1ofw36NkZeBJtJqxFZ1sAGEAcSt-UMZyoSr3zldMjP8PYiWb39rJdFNOQA65e5BvhsN9zU6ow?purpose=inline)

**PCIe AIC**

[Dell NVIDIA 80GB H100 SXM5 700W GPU - Express Computer Systems](https://images.openai.com/static-rsc-4/G6Yt1QfMrsJqLlcLMHBSEFEzMIw-d_oT1QxA7nT-hZM2Ox_F6kVgJZ2pChsGScTp2KCzHRQXZIaIWuXCNsF-2GVnVFChJIwIozQFI4FRLRn1pgUN7uUMPDkjfUzP4Bd3CuGXYyAkIFVQc9HNM-2pxR27lqGcrrWC1A5NZNMHr9I?purpose=inline)

**SXM**

[HPC-Lösungen](https://images.openai.com/static-rsc-4/HPnnG8G2kjeQYufDaO-xMpUCrBROe8IwAVb3jCTAAdjPWJTSQMkCypoLWxxjHsGo6ECCAHlgld0mxhChr0z1ZNudrgOUTFdamoRAk2sPSFzEjKSAmfVnQ_FfDFiM3wkM8Ot5l3U4BVXq0Evn1fhiaT-G8lM1ou3Q_hbcN3DhKoM?purpose=inline)

**OAM**

需要讲清楚 PCIe AIC、SXM、OAM 等加速器形态，对整个服务器设计产生了什么影响。

不是再次介绍 GPU 微架构，而是介绍：

- 如何安装到服务器内部。
- 如何连接 Host CPU。
- 如何提供高速互联。
- 如何接入电源和散热系统。
- 如何完成更换和维护。

例如，AMD MI300X 平台通过 UBB 2.0 底板集成8个 OAM 加速器，而不是简单插入8张独立 PCIe 卡。

[image](https://www.google.com/s2/favicons?domain=https://instinct.docs.amd.com\&sz=32)

AMD Instinct Customer Acceptance Guide



**这一节最终要回答：为什么 AI 服务器不能仅仅理解成传统服务器加上几张 GPU 卡？**

## **2. AI 服务器硬件架构**

这是整篇文章最重要的部分，建议沿用你 B 站课程中的爆炸图讲解方式。

### **2.1 AI 服务器物理结构**

建议选择三个代表性案例进行拆解。

[Dell PowerEdge XE9680 AI Server in Pakistan | Toprated](https://images.openai.com/static-rsc-4/vQnyqMmrHQlReGd5pkwWUHyxFiCL087AVHdlu4K6biutbQ5vGS3TdOmTC6h3zliygFDMnaaicf5kf5Zo-vXiywo7LK_giCFMT2gRwTva06y2sL0wIQU8-YYi5mZ97LqOHyzduU9v90SMLyFzZNoQ0LaEp983y0FblhVT7RsYJ-I?purpose=inline)

**Dell PowerEdge XE9680 / HGX 系列**

重点介绍 Host 主板、GPU Baseboard、GPU Tray、风扇、电源、网卡及机箱内部的分层结构。

[GZX MI300X | G593-ZX1-AAX1](https://images.openai.com/static-rsc-4/JmcP9CDKdw--rDuwDiakUP2F31NnqVNoGQuByu3RrA7hv8flJac7H91xc0pYujNYLA3MxHLIPBsZeSd77FKcS3TplDzQuT2skuTewlEDYVC8Uwod_IGqUuQtIEYMYNDLLh9MwjTFDemn469g59fA33EamE4vKHNtpgaLa4be-Zo?purpose=inline)

**AMD MI300X UBB 平台**

重点介绍 OAM、通用加速器底板，以及底板与服务器主板的关系。

[华为昇腾 Atlas 800T A2 服务器简介-天翼云开发者社区 - 天翼云](https://images.openai.com/static-rsc-4/2CR558RhPNtn5-3nI7kd-gyjMDCFGmV0aKyCwMCLmm5QQW5C3QT3asNba08UIPBIcrNBMCVhhVHtFvoP91OJGlnZ1mbET_g8NzDf6rwtVmcMQLPytFrqZqnJcMHJvwypW-wham0K2xda57Ce-lKIl2Kz4I-Thomz9rI8sRYVpuk?purpose=inline)

**华为 Atlas 800T A2/A3**

延续之前 B 站课程的国产 NPU 服务器案例，并补充面向超节点的新型服务器形态。

其中，Dell 官方提供了相当详细的 [XE9680 GPU Baseboard 3D 拆装指南](https://www.dell.com/support/resources/en-us/3dviewer/ic140xe9680012204a/how-to-replace-the-gpu-base-board-on-a-poweredge-xe9680?utm_source=chatgpt.com)，非常适合用于理解服务器内部各个模块的物理关系。

华为 Atlas 800T A2 是4U服务器，而 Atlas 800T A3 则采用10U形态，后者支持8颗 NPU，并提供面向跨服务器高速互联的接口，可以用来解释超节点需求如何改变服务器本身的硬件设计。

[image](https://www.google.com/s2/favicons?domain=https://e.huawei.com\&sz=32)

华为企业业务+1



### **2.2 AI 服务器逻辑拓扑与数据通路**

这里要做到**物理结构与逻辑结构相互对应**。

以上只是通用架构抽象，正式文章应当采用真实产品对应的逻辑拓扑图，不能把它当成某款服务器的实际接线图。

建议针对每个代表性产品，采用：

**实际产品图 + 硬件爆炸图 + 逻辑拓扑图 + 数据通路标注。**

四个视角融合在一起。

重点说明四条数据路径：

| 数据路径                      | 对应系统行为              |
| ------------------------- | ------------------- |
| CPU → GPU/NPU             | 算子启动、任务管理、Host 数据传输 |
| GPU/NPU → GPU/NPU         | 节点内部高速计算通信          |
| GPU/NPU → NIC             | 跨节点通信、分布式推理         |
| SSD/Host Memory → GPU/NPU | 模型加载、数据供给、状态访问      |

NUMA、PCIe Switch、GPU-NIC Affinity 都可以融入这四条路径中解释，不再单独进行大篇幅的技术原理讲解。

此外，建议增加 BMC、HMC（特定平台上的硬件管理控制器）等管理模块的简要介绍。它们不是模型计算的核心，但对于理解服务器作为独立运行和维护单元非常重要。

## **3. 模块化计算托盘**

这是原来大纲明显不足的地方，也是近几年 AI 硬件的重要变化。

**传统服务器以完整机箱为主要集成单元，而部分新型整柜 AI 系统开始以 Compute Tray 为基本计算单元。**

[NVIDIA GB200 NVL72 | Continuum Labs](https://images.openai.com/static-rsc-4/DX5MU6bDYDTIp0PrFzdhcUapSRKGhlEinf_kdSxPFAAfbOWU38KZE0rOG_vvYzYmQPnkv-W1apiQC1cpHxoExDY7ZPH8Pua1tW_wYDqCH9FESKEUltoJUv0Or7Z4VPM5L34tMbWgxri_oA9F9RDbWZgngW7bft9f5zboa9L7Oes?purpose=inline)

**Grace Blackwell Compute Tray**

[NVIDIA Holds Berlin GTC](https://images.openai.com/static-rsc-4/l8X0A5k-dqDl8FjXGjIBqBOV1S8_BDCN6pfxAp2P4ZD7U_9L8mvyTvU0GZQ2sHnGAfjuGU79h_iPY9P2yhVtKXH66PxzwpIaDF7yGlvunhYMcPneD9XVa9C9tppqEiXDlblpHdaQggrfjkQZ9pLxfnXOI3YKtwgzJkiiKHG4f5x_Ok60ztTBm9DDpRkvrS-K?purpose=inline)

**Vera Rubin Compute Tray**

建议从以下几个方面介绍：

- CPU-GPU Superchip 如何改变传统 Host 与加速器的组织方式。
- HPM（Host Processor Module/Motherboard，具体名称按厂商定义）与计算托盘之间的关系。
- Host DRAM 从传统 DIMM 到 SOCAMM 等模块形态的变化。
- NIC、DPU、NVMe SSD 如何集成到计算托盘内部。
- 哪些功能仍然在托盘内部，哪些功能开始迁移到机柜层面。

例如 Vera Rubin NVL72 的一个计算托盘集成两颗 Vera CPU 和四颗 Rubin GPU，具有独立 Host OS，并使用柜级 NVLink Fabric 进行加速器互联。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA DGX VR NVL72 User Guide+1



最值得解释的并不是峰值算力，而是**服务器硬件功能的重新划分**。

**独立 AI 服务器**

CPU / DRAM / I/O

8 GPU / NPU

节点内互联

服务器 PSU

独立散热模块

**整柜 AI 系统**

Compute Tray

CPU / XPU / Memory / I/O

Switch Tray / Backplane

Power Shelf / Busbar

液冷歧管 / 冷却接口

从服务器内部集成，转向计算、交换、供电、冷却的柜级协同设计。

这里是8.2和8.3之间非常重要的承接点。

## **4. AI 机柜与整柜架构**

传统机柜更多是物理安装和设备承载空间，而新型 Rack-Scale Architecture 则进一步将计算、互联、供电、散热集成为完整的系统。

### **4.1 AI 机柜物理形态的演进**

[7 шагов по организации пространства в серверной стойке / Хабр](https://images.openai.com/static-rsc-4/SpSUBaQN2YuDb0VtF8EUkPxykZN1NbKXOMHGaZRtQ-nKWVgrk8UMCddUpspBQKZZddmga-vha7arnZCCvfy-tPZd2SNIBDP9PWuF-3aSYPnEOB0PqMVOKAgHfElE6I6aXvCYGYGwmnN2uNeZLDxArKIinC3u_NItCzCJJ92OZAo?purpose=inline)

**传统19英寸机柜**

独立服务器和 PDU

[Deploying Open Compute Rack](https://images.openai.com/static-rsc-4/g54Nf-kB3BXhcn5kC00BELYleI7Ez5N9aDfOt3Gy3RFl5TGPdLF364XIFx0JupqTGzCjNyPxwkycBUFwva1ZjsqiHnN_Ve9dsvMQ9u5ddLDyOfk8rT7pOXBE_rm5A7UNYuCO3WrVSpYUl5CgLIZp0STJbl599PsJM9nn-1EGajk?purpose=inline)

**OCP Open Rack V3**

集中供电和模块化设备

[Helios](https://images.openai.com/static-rsc-4/sMsj9rrL_zEMiDLTNlWi1TVC1ArP5sEJAzIyJ2Q-uJ2uLOM9JRqh88yTGbjdFk2yH2M97R80BXKPBWKhg6yC3-sLINvcvovHnQDFGQ1RJedGeE_y4PC8aQQYkJLToQ6HEpOwCtP6UCgQ1kN3f6rZtS_f9Ids61UbgPAvm8tn7is?purpose=inline)

**Open Rack Wide**

双宽高密度 AI 机柜

建议加入 OCP ORV3 和 Meta ORW，不能仅仅围绕 NVIDIA NVL72 展开。

这些标准与产品的主要价值在于解释：

- 19英寸与21英寸设备安装空间。
- RU 和 OU 的不同机位标准。
- 单宽与双宽机柜。
- 集中式供电和垂直 Busbar。
- 高密度计算托盘、线缆及液冷管道的安装空间。

AMD Helios 即采用基于 Meta Open Rack Wide（ORW）的整柜参考设计。它是一个很好的非 NVIDIA 系统架构案例。

[image](https://www.google.com/s2/favicons?domain=https://www.amd.com\&sz=32)

amd.com+1



### **4.2 AI 整柜系统的内部结构**

[英伟达GB200/300 33KW Powershelf 供应链- 大数跨境](https://images.openai.com/static-rsc-4/6upGYFrWZE31A0QPDtPwobcL_Djch2xZxJ6C8ytwCk9xsoxMo5Z2qSx-EP0LJ-XjibWYAF_kaIFBVAZ-NzHJFhp3YnMwarWxTfrXjua2epoxhDk66TEHmy2fmqmaFNkf2Xt5-satNMf--ovnncFenv6ae_88_hd-pLjsqdTo7lo?purpose=inline)

**整柜前后视图**

[NVIDIA GB200 Superchip及各厂家液冷服务器和液冷机柜介绍-易微帮](https://images.openai.com/static-rsc-4/nzN-ksFxSqX9Ove2RUgh3svpSmjY3dYQ5VrlRrFE6diwG_ra0Pkjw5R27UwcJmgBsmEygI2Eepeyke0YDJYWpcGhVao4XUuC-O6jLHTx2Px3axoGL5HjYOK0AaPdFRo9ozXie33nY6usIeCcLr8-RLQ52SA70x5WVOtJB_c7gjc?purpose=inline)

**铜缆背板与盲插结构**

[NVIDIA Delivers First Vera Rubin Samples — AI Enters the “Supercomputing-Class” Single-Chip Era - LoveChip](https://images.openai.com/static-rsc-4/WtvKZSUp1jgtSqdIGdfeXLwDuVp_qHzyvBt3vRWw9MVl66JW9IRTumbd2omqU-xYttDDEpprR5nEG3WM07QzXEDW6cCiGddZLazc52IdZ0VdgEgJuCnAjv2BuggX4ZW-skWDAaysTwCTqSCDtl4lCydG7EU0zYfv0nE0O_AeURA?purpose=inline)

**Switch Tray**

[Lenovo NVIDIA GB300 NVL72 Rack Scale AI Product Guide > Lenovo Press](https://images.openai.com/static-rsc-4/5VERfwj18cXsZNKexijFpwL1xc-XITsSuFwsa28WJHYDYx_uSPniKEqwEIl2-s755CB_dWhh-kVHyiKmow9SbmJkonfHjhM85ubzMV-KXmy4Dt8TzCWlfMlgMNaYOiEGm1Hwce6Cq4KbJm5MrxSLQhDfD75LIORZ_Xty9nHbeO4?purpose=inline)

**供电与液冷接口**

这部分应重点讲解以下物理构件：

- Compute Tray：计算托盘。
- Switch Tray：交换托盘。
- Backplane：背板或线缆背板。
- Cable Cartridge：模块化线缆组件。
- Blind Mate：盲插连接器。
- Power Shelf：集中供电模块。
- Busbar：供电母排。
- Manifold：液冷歧管。
- Management Switch：管理交换机。

以 Vera Rubin NVL72 为例，官方文档明确给出了18个计算托盘、9个 NVLink 交换托盘、铜缆背板、集中供电模块、母排与液冷歧管之间的物理关系。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA DGX VR NVL72 User Guide



**这部分建议一定要有一张整柜爆炸图。**

通过爆炸图，讲清楚设备的前面板和后面板是什么、计算托盘插入机柜后建立了哪些物理连接、交换托盘如何接入计算托盘，以及数据线、供电母排、液冷管路分别如何组织。

这才是8.2的核心价值，而不是再次展开 NVLink 的传输协议。

### **4.3 不同厂商的整柜实现**

[NVIDIA Vera Rubin Plattform 2026 | DELTA | DELTA Computer Products GmbH](https://images.openai.com/static-rsc-4/-5k2dwS96zfJ8Vzr966iOvNp6riNYnSH9YhJkVgVrvXLvSjCsIYJxR_BZyTLljjWgtRG9zerq9OC0QwILljsDawCSUKoNHy2jhjVJPs5bKNxOZrmoiRZDD5C8uuJQNuG0Fu5M3_4DCC8lgyxyCH7YSGIeX1DkpZ2s-rEzZ9iFXU?purpose=inline)

**NVIDIA NVL72**

单柜集成计算与交换

[AMD Helios MI450 rack stole the spotlight at OCP Summit 2025 | CDS News | A unique platform to keep you informed](https://images.openai.com/static-rsc-4/ZqvfOr6DjfBBu4Az0IXj2kgpD5MIU9xLC97quenNFxyyhyU7gU5bC8vYZjq_9pmD7GMIftvmQbYIS3K9k_Nt_TL_XgmlI7-qnewGHnehvRgpm2WWZigjKEuCV3Hm3upwDypOaTOOmStrfiFDyndIn_rGkY0aHttZurIepRakXUU?purpose=inline)

**AMD Helios**

开放式双宽机柜

[Atlas 900 A3 SuperPoD超节点-大模型训练解决方案25.0-彩页(25H2)](https://images.openai.com/static-rsc-4/E_o9sK5BiUDlgQ_4dRMmw9Duoz8u4xXVxO7Kv7NRtJiEUmehjyscgtSbKMJKia5zNKHBNPA_pEqxROQNu9uSduAVr8VuR18QIfzlqZTVm__zHfkc8xUg0p2uvJPs0mBj3r3qrwGPOPHhH8kulEx_2-NC7Jxpod_IIFBjL6wWXT0?purpose=inline)

**华为 Atlas 900 A3**

计算柜与总线设备柜

特别需要加入华为 Atlas 900 A3 的案例。其官方方案采用12个计算柜和4个总线设备柜，提供最大384颗 NPU 的高速互联域。

[image](https://www.google.com/s2/favicons?domain=https://e.huawei.com\&sz=32)

e.huawei.com



这里不需要展开超节点互联性能，而是从物理结构上回答一个问题：

**一个高速计算域是否必须放在一个机柜里面？**

显然不是。机柜是物理集成边界，超节点则是高速互联和系统组织边界，两者不能直接画等号。这部分为8.3超节点架构做好铺垫。

## **5. AI 服务器与机柜的工程约束**

这一节不需要太多公式，主要介绍真正影响硬件系统设计的工程约束。

建议集中关注：

- 机柜空间与算力密度。
- 服务器、托盘及线缆的重量。
- 连接器数量与高速信号布线空间。
- 供电与液冷接口的物理集成。
- FRU（现场可更换单元）与可维护性。
- 服务器故障、计算托盘故障、交换托盘故障的物理维护边界。

可以采用一次 GPU 模组或计算托盘更换作为案例，结合厂商真实的拆解图，展示新旧服务器维护方式的差异。

必须注意，盲插和模块化设计并不必然意味着支持带电热插拔，也不意味着业务不中断。实际维护能力需要根据具体产品的硬件和软件支持进行说明。

供电原理、冷却系统原理、集群交付流程则分别留给8.5和8.6，不在这里展开。

# **四、建议的两个仿真实验**

我不建议在8.2继续做大量 RDMA 带宽测试、权重卸载或者 KV Cache 实验，因为这些与第6、7章的实验重复。

8.2 应该做的是**硬件结构与物理系统集成的可视化实验**。

## **实验一：AI 服务器硬件配置与 I/O 资源平衡**

比较三种代表性的服务器硬件结构：

- PCIe 插卡式 AI 服务器。
- 8卡加速器底板式 AI 服务器。
- CPU-GPU Superchip 计算托盘。

固定工作负载类型，改变加速器数量及并发 I/O 需求，观察 PCIe、CPU I/O、NIC 和加速器互联的资源分配关系。

建议输出：

1. 三种服务器的物理与逻辑拓扑变化图。
2. I/O 并发增加时共享链路利用率热力图。
3. 单加速器有效 I/O 带宽与并发数量的关系曲线。

### **共享 I/O 链路对扩展能力的影响**

示意模型：固定共享 I/O 容量，改变并发设备数，非实测数据。

共享 64 GB/s 资源独立 32 GB/s 资源

0 GB/s9 GB/s18 GB/s27 GB/s36 GB/s12345678

实验不是要证明某种服务器必然优于另一种，而是让读者理解：**器件数量增加以后，服务器内部的共享硬件资源是否同步增长。**

可以结合全书的 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 提供具体 I/O 需求，但不需要再重复模型通信量的详细推导。

## **实验二：AI 机柜的物理资源与算力密度**

这个实验相比传统通信仿真，更符合8.2的定位。

在给定的机柜空间、供电、冷却、承重和交换设备约束下，研究机柜最多可以集成多少计算设备。

## **AI 机柜结构交互仿真示例**

假设42U机柜及每服务器8颗加速器，仅演示空间和功率约束，不代表真实整柜产品，也未纳入承重及冷却限制。单服务器高度

4U6U8U10U

机柜可用 IT 功率

40 kW

单服务器功率

12 kW

交换与其他设备预留空间

10 U

可部署服务器

# **3 台**

加速器数量

# **24 颗**

机位占用28 / 42U

服务器功率36 / 40 kW

供电约束

正式实验建议进一步使用厂商公开的真实产品参数，并输出：

- 机柜正视布局变化图。
- 机柜 IT 功率与可部署加速器数量的阶梯曲线。
- 机柜空间与供电约束的二维热力图。
- 不同集成方案的资源利用率对比图。

对于真实 Rack-Scale 产品，需要同时计入计算托盘、交换托盘、电源模块等设备，并区分 RU 和 OU，不能直接套用上面的简化模型。

# **五、建议补充的参考资料和原图**

当前 reference.md 的主要问题不是文献数量不足，而是参考资料类型不够合适。建议减少 Linux、Kubernetes、RDMA 编程手册，优先查找硬件白皮书、机械设计规范、安装手册、维修手册及官方3D模型。

| 推荐参考资料                                                                                                                                                                        | 重点提取内容                      |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| [ZOMI酱：AI服务器爆炸图鉴](https://www.bilibili.com/video/BV1DktBzLEvb/?utm_source=chatgpt.com)                                                                                        | 通用服务器与 AI 服务器的对比思路          |
| [ZOMI酱：AI机柜爆炸图鉴](https://www.bilibili.com/video/BV1DwtSzGE7Q/?utm_source=chatgpt.com)                                                                                         | 机柜内部构件与物理结构                 |
| [Dell XE9680 3D拆装指南](https://www.dell.com/support/resources/en-us/3dviewer/ic140xe9680012204a/how-to-replace-the-gpu-base-board-on-a-poweredge-xe9680?utm_source=chatgpt.com) | GPU Tray、Baseboard、HMC、机箱结构 |
| [NVIDIA HGX Reference Architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components?utm_source=chatgpt.com)                          | 8卡服务器逻辑拓扑                   |
| [AMD MI300X Platform](https://instinct.docs.amd.com/projects/system-acceptance/en/latest/gpus/mi300x.html?utm_source=chatgpt.com)                                             | OAM、UBB 2.0                 |
| [华为 Atlas 800T A2](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a2?utm_source=chatgpt.com)                                                                    | 国产4U NPU服务器                 |
| [华为 Atlas 800T A3](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a3?utm_source=chatgpt.com)                                                                    | 面向超节点的服务器形态                 |
| [Vera Rubin NVL72 Hardware Guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html?utm_source=chatgpt.com)                                                          | 整柜、计算托盘、交换托盘、背板             |
| [Vera Rubin System Architecture](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware?utm_source=chatgpt.com)                          | 实物图与计算托盘逻辑架构图               |
| [OCP Open Rack V3](https://www.opencompute.org/marketplace/facilities-physical-infrastructure/eaton-open-rack-v3-orv3/?utm_source=chatgpt.com)                                | 机柜安装标准、母排、盲插                |
| [AMD Helios](https://www.amd.com/en/products/rackscale-solutions/helios.html?utm_source=chatgpt.com)                                                                          | 新型开放整柜系统                    |
| [华为 Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod?utm_source=chatgpt.com)                                                    | 计算柜与总线设备柜分离                 |

正式撰写建议安排 **8～10组复合图**。不是每个产品放一张独立宣传图，而是尽可能将产品实物、内部结构、逻辑拓扑、接口标注及数据通路融合起来。

# **六、与其他章节的技术边界**

| 章节                  | 负责回答的问题                |
| ------------------- | ---------------------- |
| 第5章 AI 芯片           | 单颗 AI 芯片内部如何计算？        |
| 第6章 AI 互联与网络        | 芯片、节点之间如何通信？           |
| 第7章 AI 存储           | 模型和数据如何存储与流动？          |
| **8.2 AI 服务器与机柜结构** | **这些硬件如何被集成为实际的计算系统？** |
| 8.3 超节点架构           | 如何组织跨服务器的大规模高速计算域？     |
| 8.5 集群供配电与散热        | 如何为整个系统提供电力和冷却？        |
| 8.6 万卡集群建设与交付       | 如何完成规模化建设、部署和验收？       |

特别是8.2与8.3的边界：

- **8.2 偏物理架构**：服务器、机箱、主板、计算托盘、交换托盘和机柜。
- **8.3 偏系统架构**：高速互联域、资源组织、规模扩展、多柜超节点和计算能力聚合。

# **七、可以直接给 Codex 的修改 Prompt**

请重新规划 LLMSys 第8章 8.2《AI 服务器与机柜结构》的 reference.md，先完成参考资料调研和独立 PLAN，通过 Gate 1 后再撰写 main.md。

## 一、章节定位

本节重点是 AI 服务器和机柜的物理硬件架构、系统集成与工程设计，而不是重复第5章芯片、第6章互联网络、第7章存储中的技术原理。

以“芯片与模组 → 加速器底板 → AI 服务器 → 计算托盘 → 整柜计算系统”为全文技术主线。

参考 ZOMI酱之前的两期课程：

- [https://www.bilibili.com/video/BV1DktBzLEvb/](https://www.bilibili.com/video/BV1DktBzLEvb/)
- [https://www.bilibili.com/video/BV1DwtSzGE7Q/](https://www.bilibili.com/video/BV1DwtSzGE7Q/)

继承课程中实物图、爆炸图和逻辑拓扑图相结合的讲解方式，并补充最新的 AI 服务器与整柜架构。

## 二、重新组织目录

### 1. AI 服务器的硬件演进

- 通用服务器与 AI 服务器的物理结构、逻辑结构对比。
- PCIe AIC、SXM、OAM 等加速器形态及其对服务器集成的影响。
- 从 CPU 中心架构到加速器中心架构的演进。
- 使用真实产品图，传统服务器内容适当压缩。

### 2. AI 服务器硬件架构

- 选择 NVIDIA HGX/Dell XE9680、AMD MI300X UBB、华为 Atlas 800T A2/A3 等代表性产品。
- 重点介绍 Host 主板、加速器底板、PCIe Switch、NIC、DPU、DRAM、SSD、BMC/HMC 等物理模块。
- 对照真实物理结构与逻辑拓扑，标注 CPU-XPU、XPU-XPU、XPU-NIC、Memory-XPU 的实际数据通路。
- NUMA 与 GPU-NIC Affinity 仅解释物理拓扑与资源亲和性，不展开操作系统和通信软件原理。
- Host DRAM、SOCAMM 和 CXL 仅作为硬件集成方案介绍。

### 3. 模块化计算托盘

- 重点介绍 CPU-GPU Superchip、HPM、Compute Tray 及其硬件组织。
- 对比传统8卡服务器和 GB200/GB300、Vera Rubin 计算托盘。
- 解释供电、交换、散热等部分功能从服务器内部向机柜级集成的变化。
- 区分物理托盘、Host OS 实例与高速计算域。

### 4. AI 机柜与整柜架构

- 对比传统19英寸机柜、OCP ORV3、Meta ORW 等机柜形态。
- 结合整柜爆炸图介绍 Compute Tray、Switch Tray、Backplane、Cable Cartridge、Blind Mate、Power Shelf、Busbar、Manifold。
- 优先采用 NVIDIA NVL72、AMD Helios、华为 Atlas 900 A3 等真实案例。
- 解释单柜集成与计算柜、交换柜分离的物理结构差异。
- 不深入展开超节点协议、逻辑通信拓扑和扩展性能，相关内容留给8.3。

### 5. AI 服务器与机柜的工程约束

- 集成密度、机柜空间、承重、布线、接口和可维护性。
- 结合真实维修手册，展示计算托盘、GPU Baseboard 等模块的更换方式。
- 区分模块化、盲插、现场可更换及热插拔。
- 供配电与散热原理留给8.5，集群建设交付留给8.6。

## 三、图文要求

- 使用厂商官方产品图、硬件白皮书、机械结构图、爆炸图、维修手册和逻辑拓扑原图。
- 优先复用原始技术图片，注明准确来源和产品版本。
- 重点采用实物图、爆炸图、逻辑拓扑和数据路径融合的复合图。
- 全文控制在8～10组有实质技术信息的图片。
- 避免单纯的宣传图片堆积、重复性流程图和大量表格。
- 图片背景尽可能白色或透明，统一尺寸和视觉比例。

## 四、仿真实验

仅保留两个实验：

1. AI 服务器硬件配置与 I/O 资源平衡。输出硬件拓扑对比图、共享资源利用率热力图、有效带宽曲线。
2. AI 机柜物理资源与算力密度。输出机柜布局变化图、可部署加速器数量曲线、空间与功率约束热力图。

采用可复现的 Python 仿真，清晰区分产品公开规格、理论推导和假设参数，不将仿真结果伪装成产品实测性能。

## 五、写作要求

- 开篇用真实产品和 AI 服务器演进引出问题，不直接使用复杂公式和大表格。
- 减少传统服务器技术、PCIe/RDMA 协议、CXL 原理、Linux NUMA 策略等重复内容。
- 可以结合 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 解释硬件需求，但不需要每个小节都引入参考模型。
- 兼顾训练、后训练、推理、多模态及 Agent 等不同系统场景。
- 核查最新产品资料及发布、交付、量产状态，区分参考设计和实际商用系统。
- 正文以工程架构讲解为主，遵循全书统一的技术深度与写作规范。

**最终建议：** 8.2应该成为第5、6、7章硬件知识的第一次系统级汇合。

前面三章让读者认识 AI 系统中的各种硬件，而8.2应该让读者真正看到这些硬件如何组装成一台服务器、一个计算托盘和一个完整的机柜。在此基础上，8.3才进一步讨论如何构成超节点。

这也是我建议大幅压缩原大纲中 I/O 和内存协议内容，而强化服务器爆炸图、物理拓扑和整柜机械结构的原因。