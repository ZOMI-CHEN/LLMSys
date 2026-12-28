<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.2 新型 AI 存储架构

## 本轮整合计划与依据

**图文分工**　图 38 对照接口、垂直布局、局部复用与静态权重分页。按文献 [43]、[1]、[19]、[46] 分别标明产品、样品、原型与接口规范。

**原课件对照**　ZOMI，[08Future.pdf，第 6–11 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/08Future.pdf#page=6)的存算方向按物理尺度展开。对照 Raptor、HBF、Grace 及共享缓存，区分物理堆叠、近存执行和资源池化。

保留 Raptor 从 Bank 到权重缓冲及实测曲线的连续证据。对照 model-spec.md V1.2、labs/memory.js 的 FP4 全量权重与 7.5 FP8 主干。OCP HBF v0.7.0 图 47 后比较 75% 和 50% 的有效页比例，区分接口上限与教学估算。

---

**大纲范围**　HBM4/4E 与 Custom HBM；逻辑裸片与 DRAM 垂直集成、单元级 3D DRAM；大容量片上 SRAM、3D SRAM 和 SRAM Chiplet；高带宽闪存 HBF 与异构存储。计划占全章 20%，重点比较容量、有效带宽、延迟与能耗，存算电路和封装工艺分别见 5.7–5.10。

当前大纲有四个值得优化的地方：

- **HBM4/4E 与 Custom HBM**：不仅要讲带宽提升，更要讲存储芯片和计算芯片的功能分工正在如何改变。
- **3D DRAM**：这是本节值得重点展开的技术。目前将 Die-level 3D DRAM、Cell-level 3D DRAM 和 3D SRAM 放在一起，容易造成技术概念混淆。
- **SRAM 架构**：目前主要使用 AMD 3D V-Cache 作为案例，但缺少真正面向大模型推理的 SRAM-centric AI 芯片。
- **HBF**：资料比较充分，但应该从新型存储架构的角度讲解 HBM + HBF 的硬件组织，而不是过早进入专家调度、KV Cache 管理等软件技术。

本节要回答的核心问题是：

> 当 AI 算力继续增长，而存储容量、带宽、数据搬运功耗和封装资源成为瓶颈时，AI 芯片的存储架构将如何演进？

这才是 7.2 区别于 7.1 存储介质与存储分层的地方。

# **二、建议重新组织 7.2 的目录**

我建议将本节压缩为 **4 个核心小节**，每个小节对应一种 AI 存储架构的演进方向。

建议的 7.2 技术主线图。这四条路线可以相互组合，并不是依次替代的关系。

建议最终目录如下：

```markdown
# 7.2 新型 AI 存储架构

## 1 HBM4/4E 与定制化 HBM
### 1.1 HBM 带宽与容量的演进
### 1.2 Custom HBM 与逻辑底座架构

## 2 3D DRAM 与逻辑存储垂直集成
### 2.1 Logic-on-DRAM 与 Die-level 3D DRAM
### 2.2 面向 AI 的 3D DRAM 产品架构
### 2.3 Cell-level 3D DRAM 技术演进

## 3 大容量 SRAM 与 3D SRAM
### 3.1 SRAM-centric AI 芯片架构
### 3.2 SRAM Chiplet 与垂直堆叠

## 4 HBF 与异构存储架构
### 4.1 HBF 硬件架构与数据通路
### 4.2 HBM + HBF 异构存储系统
```

篇幅建议：

3D DRAM 与垂直集成

**35%**

HBF 与异构存储

**30%**

HBM 与 Custom HBM

**20%**

大容量 SRAM 与 3D SRAM

**15%**

3D DRAM 和 HBF 应当是本节最主要的内容，因为它们不仅改变存储器的性能指标，也改变了 AI 加速器的硬件组织方式。

# **三、各小节的写作重点与原图建议**

## **1. HBM4/4E 与定制化 HBM**

普通 HBM 的工作原理在 7.1 讲过之后，这里不用再次展开。

本小节重点是 **HBM 从标准化存储器走向可定制的逻辑存储子系统**。

[삼성전자, 세계 최초 HBM4E 12단 샘플 출하 - Samsung Newsroom Korea Media Library](https://images.openai.com/static-rsc-4/T-AvJhjojEXQdcwdw2TDS6rFA4w-mLRgNk7O9Wyp0YYsc0p_ZxbMfkBIYGlCDekZ4ieDiNiRiqu2v_jyDzyZ-JnZGdSGhu6Kmg1WS0vWNjflL3CoPRjMjSJqavmizPkow2Sm5RZmp4hYpARV66CUMZRNQRYmZfex-AFBUrqKfjw?purpose=inline)

**Samsung HBM4E**

真实产品形态与堆栈容量

[HBM4로 돌아온 삼성전자, 차세대 cHBM·zHBM 등 언급하며 자신감(종합) | 연합뉴스](https://images.openai.com/static-rsc-4/wVsDXxOrs8mrZy8G3F-hQEIIyj2MDcvAKKZllWYkW4d1-eXz3t_4Lsk2ErLqCR1FjmK_uERVsaEGjaXzNRNYeaiEP7aqMCDOK7FIOyFoOdlE6JBsbiWo0pbnqGw50YJByVpe1Fr2xFjlmglTE03fpfJX15Z2cW4qxRx8UqiGT8U?purpose=inline)

**Custom HBM**

逻辑底座与计算芯片的功能重构

### **1.1 HBM 带宽与容量的演进**

建议以 HBM3E、HBM4、HBM4E 的真实产品为基础，讲清楚：

- 接口位宽从 1024 bit 向 2048 bit 演进。
- 单 Pin 传输速率与单堆栈带宽的关系。
- DRAM Die 数量、单 Die 容量与单堆栈容量的关系。
- 为什么 HBM 带宽不能无限增加：PHY 面积、封装资源、功耗和散热限制。

例如 Samsung 在 2026 年公布的 48 GB HBM4E 样品，在 14 Gb/s Pin 速率下，单堆栈理论带宽约为 3.58 TB/s。注意这属于样品公布参数，不等于实际 AI 系统的持续有效带宽。

[image](https://www.google.com/s2/favicons?domain=https://news.samsung.com\&sz=32)

Samsung Global Newsroom



### **1.2 Custom HBM 与逻辑底座架构**

这是本小节真正值得深入的地方。

功能重分配示意：MC 为内存控制器，RAS 为可靠性、可用性及可维护性功能。具体功能随厂商方案而异，并非所有 HBM4 都采用右侧结构。

建议重点引用 Hot Chips 38 的 Samsung 原始报告《HBM Base Die: How HBM Will Evolve Using Advanced Logic Processes》，沿着以下技术方向展开：

- **cHBM**：定制化逻辑底座，重新分配 xPU 与内存之间的功能。
- **aHBM**：在 Base Die 中加入更多存储管理、可靠性以及可选处理单元。
- **zHBM**：进一步将 DRAM 与处理器垂直集成。

这是 Samsung 提出的技术演进路线，不宜将其直接等同于行业通用标准或已量产产品。

[image](https://www.google.com/s2/favicons?domain=https://www.tomshardware.com\&sz=32)

Tom's Hardware



**优先参考资料及配图：**

- [Hot Chips 38 官方会议资料](https://hc2026.hotchips.org/?utm_source=chatgpt.com)：Samsung、Micron、SK hynix 的存储专题报告。
- [Samsung HBM4E 官方产品公告](https://news.samsung.com/global/samsung-electronics-begins-shipment-of-industry-first-hbm4e-samples?utm_source=chatgpt.com)：真实产品图。
- 你原稿已有的 Samsung 报告第 3、7–8、13、16、18–19 页：建议保留，重点选择 Base Die Floorplan、控制器迁移及演进架构图。

TSV、Hybrid Bonding 的制造流程则不用继续详细展开，避免与 5.10 重复。

## **2. 3D DRAM 与逻辑存储垂直集成**

**这是我认为当前大纲最值得强化的部分。**

首先需要区分三个容易混淆的概念。

概念区分图：三者的集成层级不同，图中结构仅用于解释差异。

### **2.1 Logic-on-DRAM 的核心原理**

从硬件数据通路来说明为什么这类架构能够突破传统 HBM 的部分限制：

- 传统 HBM 的数据通过中介层连接计算芯片与存储堆栈。
- 3D 垂直集成让逻辑裸片和 DRAM 裸片直接连接，提高单位面积的 I/O 密度。
- 更短的传输距离与更多并行通道，可以降低单位 Bit 的传输能耗。
- 存储 Bank 可与计算区域更紧密地对应，提高访问局部性，减少全局数据搬运。

同时必须说明热密度、良率、DRAM 刷新、Bank 冲突和逻辑工艺兼容等限制。

不要只讲先进封装，而要真正讲清楚**存储架构如何发生变化**。

### **2.2 重点引入四个真实 AI 存储架构案例**

[Startup d-Matrix Will Pair Its Raptor Memory-Based XPU To Nvidia Rackscale Iron](https://images.openai.com/static-rsc-4/NVwOl5YM_a0A-zYY4XnLf5hkvPPtrSl-3t5VYgy6EUS5brzuzcJMuC0iWi7sWkMPDoDTJGH_H3wBmk_kuc9jbGwWX5EuyYqqLyIABSA2gOY21SJMBD8DXTCdx9X92DLLu_B4zmdbjLJiRfxR0Q_ACGMf2f4Z6Z4K3a1mWjb10ew?purpose=inline)

**d-Matrix Raptor**

最值得作为主案例的架构。ISCA 2026 论文提供了实际硅片截面、Chiplet 结构、Bank 映射、带宽、能耗及热模型。

重点：从实验硅片到生成式 AI 推理的数据通路。

[西安紫光国芯新一代多层阵列SeDRAM技术-存储在线-存储专业媒体](https://images.openai.com/static-rsc-4/5B0lwsqVFtpps1GnCvRCrFiFuOYL7sPA1_RWCaFyLmORtJmlar_VfL2ZXDXoQjwMFxYEQiUO2CJHthPbDZc6IsBTUqQxAHuYn8_hM3K4v7TJRVCjdDW3rNr5YyqHLs49DX36wJ3hkQ6Wz5IRpESVEDzDj_ZNY-sk9tEWZeB2qRA?purpose=inline)

**西安紫光国芯 SeDRAM**

建议将原稿中已有的 2023 年论文升级为一个完整的国内案例，再加入 VLSI 2023 的多层阵列研究及官方技术路线图。

重点：DRAM 阵列与逻辑晶圆的异质集成。

[Technical Articles - White Paper: Revolutionizing Edge AI Computing with CUBE - Winbond](https://images.openai.com/static-rsc-4/Y7KySmKIi8Vr51-gItB0W-o8sYvnlzh7huPT6GfVeOy3YuoHN3p0TSXi40dbQt3g43j2DCguEWogmLSXQy5I8o9uHOdBO_YEYOD2GsVgZfMoV00DDwkzpYmv3T2BbkUEQf8GXSYSiotWknqZp1BhZ9st232v55onSjROAYPK23A?purpose=inline)

**Winbond CUBE**

代表面向端侧 AI 的高带宽、低功耗、小体积的定制存储方案。

重点：机器人、视觉、多模态和端侧大模型的存储约束。

[Hot Chips 2026: Cerebras targets faster inference with Nexus rack and stacked DRAM | LavX News](https://images.openai.com/static-rsc-4/U3pCeuxdlZXlJc0uH7AM-wLk4qQHnJElpMy-g9dpxKJfDNM8YtkdJ63HkiJW1LPqHzAzB42uLCbdxhY9Zqr7UqFQSUsoeXToTpWU8PHCndZzvX-RV1SyAirC-zAh6LruQbtb4OqE3dsbw8iSbvX1CWVC9f9vg79nXyJut-t8AnQ?purpose=inline)

**Cerebras CS-6**

Hot Chips 2026 公布的晶圆级 SRAM、计算与 3D DRAM 集成方向。

重点：从平面晶圆级存储向垂直扩容演进，注意属于公布的未来架构。

其中，建议 Raptor 占最多篇幅。

Raptor 的 ISCA 2026 论文报告了面向推理的 3D DRAM 设计，并且介绍了如何维持 Bank 级并行性、优化接口能耗及处理高温可靠性问题。这比单纯引用一个 3D 封装概念图有价值得多。

[image](https://www.google.com/s2/favicons?domain=https://xplorestaging.ieee.org\&sz=32)

IEEE Xplore



**建议加入的原始资料：**

| 优先级 | 来源                                                                                                                                                 | 建议配图                                    |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| 必须  | [Raptor · ISCA 2026 原论文](https://prashantnair.bitbucket.io/assets/pdf/nair2026raptor.pdf?utm_source=chatgpt.com)                                   | Fig. 1(b) 硅片截面、Fig. 4 硬件架构及 Fig. 6 通道映射 |
| 必须  | [SeDRAM · Electronics 2023](https://www.mdpi.com/2079-9292/12/5/1077?utm_source=chatgpt.com)                                                       | 异质集成架构、晶圆测试图                            |
| 必须  | [紫光国芯 · VLSI 2023](https://unisemicon.com/index.php?a=show\&c=index\&catid=24\&id=139\&m=content\&utm_source=chatgpt.com)                          | 多层阵列 SeDRAM 架构                          |
| 推荐  | [紫光国芯 SeDRAM 官方技术资料](https://www.unisemicon.com/wow_dram/qrsdram.html?utm_source=chatgpt.com)                                                      | 产品技术路线图                                 |
| 推荐  | [Winbond CUBE 官方技术白皮书](https://www.winbond.com/productResource-files/CUBE%20Flyer.pdf?utm_source=chatgpt.com)                                      | 带宽与容量分布、集成方式                            |
| 推荐  | [Cerebras · Hot Chips 2026](https://www.cerebras.ai/blog/ultrafast-frontier-inference-cerebras-deep-dive-at-hot-chips-2026?utm_source=chatgpt.com) | CS-6 晶圆级 3D DRAM 架构                     |

紫光国芯 VLSI 2023 的研究已经公布了 135 GB/s/Gbit 和 0.66 pJ/bit 的器件级指标，适合用来和其他 3D DRAM 技术的接口密度及传输能耗进行比较，但不能直接推导出整个 AI 芯片的推理性能。

[image](https://www.google.com/s2/favicons?domain=https://unisemicon.com\&sz=32)

西安紫光国芯半导体股份有限公司



### **2.3 Cell-level 3D DRAM 技术演进**

这一部分保留，但不宜写得过多。

[Kioxia Develops Core Technology that Will Allow the Practical Implementation of High-density, Low-power 3D DRAM | KIOXIA - Japan (English)](https://images.openai.com/static-rsc-4/ByUs57b4txhzRMsh9wC_fS2aaqxU8qseRo5Jfk4mQt5ydoHAhfZJr1B2IOmw7cSdU0Hzdi3APwm8wbA_jugVxxsnDWpmZXmUE_orTZdLoDytNOST_O4OCuLGhiYRDfOZ7dVdWlN8y3Ax4cFEkBeS-g19GQ_nCw6o8GyDup0XPMI?purpose=inline)

垂直堆叠 DRAM 存储单元

[ISSCC 2026 Samsung Electronics demonstrated a 16Gb DRAM | SemiWiki](https://images.openai.com/static-rsc-4/WwKdiRq2vA8_cxkFUDjMIk6bPZ0cHTGoEwhHz56cwCV7wFLeMjYmtEMa8nbCj3p8XlBycU_sPyPIfJYLDvAA7gvDdYb3mq6gpStP53BWhcxmptkRGL-VNBxDcC801nG0gwzJLC7lGIU7MzIcOsOmVJTNeN_T2nINSAvvvVlG2Zg?purpose=inline)

新型高密度 DRAM 单元及阵列技术

推荐补充 2026 年 10 月发表的综述论文：

[Three-dimensional dynamic random-access memory beyond two-dimensional scaling limits](https://www.nature.com/articles/s44287-026-00347-x?utm_source=chatgpt.com)。

该论文专门区分了 Cell-stacked 3D DRAM 与 HBM 的 Chip-stacked 技术，并介绍垂直位线、晶体管结构及存储单元密度的演进。

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

nature.com



本书讲到这里，只需要回答它为什么有可能提高 AI 存储容量密度，不需要深入晶体管制造工艺。

## **3. 大容量 SRAM 与 3D SRAM**

这一部分是当前大纲缺失较为明显的内容。

SRAM 在 AI 系统中的角色正在从传统的 **Cache / Scratchpad**，扩展到部分推理加速器直接承载模型权重和推理工作集的主存储层。

[Cerebras Systems and the Wafer-Scale Engine: Scaling AI by Making the Chip Bigger | Jiahan Xie](https://images.openai.com/static-rsc-4/FMOMBlsN9TKGCEHE5ew_oTg0-t3hcESyeTY1mi5bOGWr5xlKbXQFa65d2sOr1oSks0Xdm5Wnn6nCAjZH-L9cxvPoS3ZmI_orp6ItYGgtMsjrjj2ruySA2Vxjwa8uCMoO7NZOydjIconBwxC45lC0DyNDWhXbYRN_mIGyanMHodM?purpose=inline)

**Cerebras WSE-3**

分布式晶圆级 SRAM

[How d-Matrix's In-Memory Compute Tackles AI Inference Economics](https://images.openai.com/static-rsc-4/B7fa-SSK-p8ApkU0K2fbm2ydMpnPOKiomk6CajBbeThM_sL1_4JwWlR3jzXM3VjZ3BaZISaYOu4F3K490UUHhu4LxFv5T-EKzz23u7FDYIW1Fl79fEkROaMrRg1k0Bdu9O3ig6IZJzQOn7XkHrMQiVsMhIcwYxpup272QdWDOqw?purpose=inline)

**d-Matrix Corsair**

以高容量本地 SRAM 为基础的推理架构

[The Cambrian AI Landscape: GROQ](https://images.openai.com/static-rsc-4/JV6IJBj1-HNzFglUVXz8wKeTWIdvCEEEC9Vdg9UpPRqVffDlMCc4-CJ1zAFHFsL2qmZLP1lGuffLJcXNvn6U-YJtsOiSWAb6a9mLC_AOGCB1w7YMRwFWTLSDhyMSQyYB6IwTGhea78AdgiFPhxkYaT4-YX-GMxbPXNwdvDAkWN4?purpose=inline)

**Groq LPU**

计算与片上存储协同组织

[Epyc AMD Milan-X Delidding Reveals Intricate 3D-Stacked Design (Updated) | Tom's Hardware](https://images.openai.com/static-rsc-4/Zt54JN6FqlkyXCCo-uKNajU2YmR7u0clXyMjNzvf5-zp67uePWb_1ozEMk-rMwDpUn9cU1nx9FsjTgGOmjRGyFVYYwZmo1qh8lzH1rWFahBc8mgJTL2QrsXe6joNmE-U_0P9ixEj8F1mWQSNamuUjt8YwWf45kVYUOlHb5qsmNg?purpose=inline)

**AMD 3D V-Cache**

独立 SRAM 裸片垂直堆叠实例

### **3.1 SRAM-centric AI 芯片架构**

这里不要重复第五章的计算单元，而要从存储系统角度分析：

- SRAM 是集中式还是分布式的？
- 容量是否足以放置模型权重？
- 计算单元如何就近访问 SRAM？
- 当模型超过单芯片 SRAM 容量时，跨芯片数据搬运代价是多少？
- 为什么这些架构更适合部分低延迟、小 Batch Decode 场景？

例如 Cerebras WSE-3 集成了 44 GB 的片上 SRAM，官方公布的聚合存储带宽达到 21 PB/s。这里必须强调是分布式 SRAM 的聚合带宽，不能直接拿它和 HBM 单堆栈带宽计算实际端到端性能倍数。

[image](https://www.google.com/s2/favicons?domain=https://www.cerebras.ai\&sz=32)

Cerebras



另外，AWS 已公布专门利用大容量 SRAM 加速 Decode 的 Trainium3SR 推理系统，可以作为这种技术趋势的最新产业案例。

[image](https://www.google.com/s2/favicons?domain=https://aws.amazon.com\&sz=32)

AWS



### **3.2 SRAM Chiplet 与垂直堆叠**

本节重点比较三种 SRAM 的组织方式在 I/O 密度、单位容量成本、访问延迟和计算裸片面积上的不同。

AMD 3D V-Cache 原图可以保留，但只能作为三维 SRAM 集成的技术实例，不要将它作为 AI 推理主案例。

## **4. HBF 与异构存储架构**

我非常建议保留 HBF 作为独立小节。它不是普通 SSD 的带宽升级，而是试图在加速器附近构建一种新的高容量存储层。

[SanDisk's new High Bandwidth Flash memory enables 4TB of VRAM on GPUs, matches HBM bandwidth at higher capacity | Tom's Hardware](https://images.openai.com/static-rsc-4/KEulO1OsP8A4Q2C_Kj-oHcrOqp9YOFROHFbr9chtVNP-Xzb71he939nHg2h9-EDcLsejfZIxfkXEm1fURIhmWuXWensBr0FOkFT2t7vK-TcK1lakNbNA21BZRqS4rdNhgXqrVwBRpA18tHlXVisu29yejLWgbM6_oVzPghYEVz0?purpose=inline)

HBF 堆栈与逻辑底座

[Sandisk presents High Bandwidth Flash (HBF) memory that allows GPUS with up to 4TB of Vram – ZaReason](https://images.openai.com/static-rsc-4/M4oaVuMGQZl2qs3e_xVIp-B7Z19rJMfCVi6g4fkWp3RpfIocrd5fPUcN5dBh6Kd_QNlfxWzwPrCOqT9F-DWSCPvS1ZoknOClInfMioxHlv-YUVqUqby2LLw7qrBKTstB2iNjGbWRR4Z7L1hPO4lM0gfMkfOHru7I03q2_pdxOnQ?purpose=inline)

HBM + HBF 异构系统

### **4.1 HBF 硬件架构与数据通路**

应该重点讲清楚从 xPU 到 NAND 阵列的完整硬件通路：

HBF 硬件通路简化示意，正式正文建议引用 OCP 规范原图。

原稿中已经引用的 [OCP HBF Specification v0.7.0](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/?utm_source=chatgpt.com) 是这里最重要的资料。

2026 年 8 月发布的这版规范包含：

- UCIe 主机接口与多独立通道。
- 可支持 16 层 NAND Die 堆叠。
- 512 GiB 或更高容量的设计配置。
- 最高 3.072 TiB/s 用户带宽的设计目标。
- 64 B 到 4 KiB 的读请求和 4 KiB 对齐写入要求。

  [image](https://www.google.com/s2/favicons?domain=https://www.opencompute.org\&sz=32)

  HIGH BANDWIDTH FLASH (HBF™) SPECIFICATION



注意这里的接口能力、架构目标、介质实际带宽、产品实测性能必须区分。

### **4.2 HBM + HBF 异构存储系统**

一种面向 MoE 推理的候选布局，不代表所有 HBF 系统都必须这样组织。

这部分核心是解释两类存储器如何共同满足 AI 负载：

- HBM 提供低延迟、频繁读写的工作存储空间。
- HBF 提供更大的近端容量，优先考虑大块、读取密集且较少更新的数据。
- SRAM 承担最靠近计算单元的局部数据缓存。
- HBF 的介质延迟、访问粒度、读写不对称仍然会限制实际应用效果。

**不要简单地将 HBF 定位为 HBM 的替代品，更合适的定位是 HBM 的容量补充。**

至于专家热度预测、权重调度、KV Cache 分层与预取算法，留到 7.5、7.6，再详细讨论。

# **四、补足非 LLM 的 AI 存储需求**

目前原稿仍然过度围绕 MoE 权重和 KV Cache 展开。虽然以 LLMSys-500B-A40 为贯穿案例是合理的，但本书并不仅仅是 LLM 系统。

建议增加少量其他 AI 工作负载的存储分析，不必独立设置小节。

| AI 工作负载         | 核心存储需求       | 值得关注的架构            |
| --------------- | ------------ | ------------------ |
| 大模型训练           | 大容量、持续高带宽读写  | HBM4/4E、Custom HBM |
| LLM 低延迟推理       | 权重读取带宽、访问延迟  | SRAM、3D DRAM       |
| MoE 大模型推理       | 权重总容量与活跃专家访问 | HBM + HBF          |
| Diffusion / DiT | 中间激活值、多步迭代读写 | HBM、3D DRAM        |
| 视频与世界模型         | 大规模时空特征和中间状态 | HBM、3D DRAM        |
| 端侧多模态与机器人       | 小体积、低功耗、高带宽  | CUBE、定制化 3D DRAM   |

特别是视频生成和世界模型，不能直接套用 LLM Decode 的存储访问模式。它们可能具有更大的中间激活值、更频繁的读写以及不同的数据复用特征，因此 HBF 的适用性需要独立评估。

# **五、仿真实验设计：只保留两个**

我建议不要做四种技术各自的独立实验，而是统一为两个系统级实验，并直接融入正文。

## **实验一：不同存储架构的容量、带宽与能耗边界**

**放在第 3 小节末尾。**

统一使用 LLMSys-500B-A40 MoE 和 LLMSys-50B Dense，比较：

- HBM3E / HBM4 / HBM4E
- Die-level 3D DRAM
- SRAM-centric
- SRAM + 3D DRAM

首先建立三个基本的系统约束：

\\[ C\_{\mathrm{req}}=C_W+C\_{\mathrm{KV}}+C\_{\mathrm{runtime}} \\]

\\[ t\_{\mathrm{memory}}\geq \frac{D\_{\mathrm{step}}}{BW\_{\mathrm{effective}}} \\]

\\[ E\_{\mathrm{movement}}=\sum_i 8D_i e_i \\]

分别对应容量需求、数据传输延迟下界和数据搬运能耗，其中 \\(D_i\\) 以 Byte 为单位，\\(e_i\\) 为每 Bit 的传输能耗。

例如 LLMSys-500B-A40 在理想 FP4 格式下：

全部模型权重

# **250 GB**

500B × 0.5 Byte

单 Token 活跃参数量

# **20 GB**

40B × 0.5 Byte

以上不包含量化元数据、KV Cache、运行时空间等开销。20 GB 是理想化的活跃权重数据量，不代表每个 Token 必然产生等量的片外读取；Batch 内专家复用也需要单独考虑。

### **实验可视化内容**

**容量—带宽分布图**

对数坐标，标明器件或系统的统一统计边界。

**Batch 与 TPOT 曲线**

标出延迟目标与容量耗尽的临界点。

**数据搬运能耗分解**

分别展示介质访问、接口传输、片内搬运等能耗。

**存储架构变化图**

对照不同物理布局下的数据搬运路径。

上述图为实验输出形式示意，并非仿真结果。正文应根据可复现的数据重新生成所有曲线。

## **实验二：HBM + HBF 异构存储的性能拐点**

**放在第 4 小节末尾。**

使用 LLMSys-500B-A40，比较三类系统：

1. 全 HBM。
2. HBM + Host DRAM。
3. HBM + HBF。

设置以下变量：

- Batch Size：1～128。
- Context Length：4K～128K。
- HBF 有效读取带宽。
- HBF 首字节访问延迟。
- 热专家驻留比例。
- NAND 页内数据有效利用率。
- 可用于隐藏 HBF 访问时间的预取窗口。

核心目的是找到：**什么情况下 HBF 带来的容量收益，可以超过新增存储访问的延迟代价？**

**模型数据放置变化**

HBM

HBF

**Batch—上下文性能热力图**

展示采用 HBF 后的收益区域与退化区域。

另外建议增加一张请求时间轴，展示 HBF 读取、预取和计算的重叠程度，从而直观解释访问延迟能否被隐藏。

HBF 在 OCP v0.7 规范中的性能等级应作为扫描参数的参考，而不是当作量产器件的实测数据。

# **六、与其他章节的技术边界**

这一点非常重要，否则第七章会重复第五章的大量内容。

| 章节                 | 负责回答的问题                          |
| ------------------ | -------------------------------- |
| 5.7 NearMemory     | 如何让计算靠近存储？                       |
| 5.8–5.9 CIM        | 如何在存储阵列及其附近执行计算？                 |
| 5.10 先进封装          | 不同裸片如何实现物理集成？                    |
| 7.1 存储介质与存储分层      | 各类传统存储介质的基本特征是什么？                |
| **7.2 新型 AI 存储架构** | **如何重新组织存储介质、接口、裸片与计算单元，突破存储墙？** |
| 7.5 权重与专家存储        | 如何管理和调度模型权重？                     |
| 7.6 KV Cache 存储    | 如何管理推理状态及其分层存储？                  |

7.2 不应该写成先进封装的第二次介绍，也不应该提前进入软件存储管理。

# **七、可直接给 Codex 的修改指令**

```markdown
请重新规划 LLMSys 第 7.2 节《新型 AI 存储架构》。

一、写作定位

以 AI 大模型系统的存储墙为核心，重点介绍
容量、带宽、访问延迟、数据搬运能耗和存储
硬件组织方式的变化。

避免重复传统存储介质、先进封装制造工艺、
Near-Memory 和 CIM 计算电路的知识。

二、目录调整

1 HBM4/4E 与定制化 HBM
  1.1 HBM 带宽与容量的演进
  1.2 Custom HBM 与逻辑底座架构

2 3D DRAM 与逻辑存储垂直集成
  2.1 Logic-on-DRAM 与 Die-level 3D DRAM
  2.2 面向 AI 的 3D DRAM 产品架构
  2.3 Cell-level 3D DRAM 技术演进

3 大容量 SRAM 与 3D SRAM
  3.1 SRAM-centric AI 芯片架构
  3.2 SRAM Chiplet 与垂直堆叠

4 HBF 与异构存储架构
  4.1 HBF 硬件架构与数据通路
  4.2 HBM + HBF 异构存储系统

三、硬件案例与原始资料

保留原 reference.md 中已有文献和有价值的
产品图，补充以下案例：

- Samsung cHBM、aHBM、zHBM 技术路线。
- d-Matrix Raptor ISCA 2026 硅片与架构。
- 西安紫光国芯 SeDRAM 及 VLSI 2023 论文。
- Winbond CUBE 端侧 AI 存储架构。
- Cerebras WSE-3 与 CS-6 演进方向。
- Groq LPU、d-Matrix Corsair、Trainium3SR。
- 2026 年 Cell-level 3D DRAM 综述论文。
- OCP HBF v0.7 官方架构规范。

优先使用 Hot Chips 37/38、ISCA、ISSCC、
VLSI、IEDM 原论文和厂商原始产品资料。

真实案例优先使用第三方原始硬件图、裸片图、
硅片截面、Base Die Floorplan、Bank Mapping、
接口和数据通路图，不要用自绘流程图代替。

只有在需要跨技术横向比较时才绘制原创技术图。

四、技术分析要求

每种存储架构都必须回答：
1. 存储介质是什么？
2. 存储与计算的物理位置如何变化？
3. 数据经过哪些硬件路径？
4. 改变了容量、带宽、延迟、能耗中的哪些瓶颈？
5. 面向 AI 负载的适用边界是什么？

严格区分 Die-level 3D DRAM、
Cell-level 3D DRAM 和普通 HBM 裸片堆叠。

区分标准规范、产品参数、路线图、原型实测
以及系统仿真数据，不混用统计边界和单位。

五、实验要求

全节只保留两个可复现实验：

实验一：不同存储架构的容量、带宽与能耗边界。
实验二：HBM + HBF 异构存储的性能拐点。

使用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE。
提供容量—带宽散点图、TPOT 曲线、能耗分解图、
性能热力图和硬件数据放置变化图。

实验融入正文，不单独设置实验章节。
所有假设、数据来源及统计范围必须明确。

适当补充 Diffusion、视频生成、世界模型、
语音和端侧多模态等非 LLM 工作负载。