<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.10 光互联与光交换

## 2026 年 12 月修订范围与资料映射

本轮按以下四部分组织，早期构思留作查阅。正文、实验和图片来源分别见 [main.md](main.md)、[复算说明](labs/README.md) 与[图源清单](images/sources.md)。

1. **AI 系统光互联架构**。对照 [DGX GB200](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) 和 [Atlas 950](https://www.huawei.com/cn/news/2026/7/atlas-950-superpod)，从柜内电连接推到 [A5 跨柜上联](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html)，再比较长飞两种光纤的传播与密度约束。
2. **硅光与光电集成架构**。把 Lane 演进并入光模块。以 [腾讯整机设计](https://www.c-fol.net/news/20_202610/20261015092148.html)、ODCC202603004、[新华三](https://www.h3c.com/cn/d_202610/2967211_30008_0.htm)说明近封装方案，以[曦智和盛科的 CPO 原型](https://www.xztech.ai/about-us/news/dynamic/97)说明共封装，以[奇点光子和奇异摩尔验证板](https://cn.photonicxai.com/news/details_524_903.html)说明解耦 I/O。实验一增加边缘带宽密度。
3. **光交换硬件架构**。比较 Palomar 与 [InfiniteHBD](https://grace-liu.github.io/static/papers/25-SIGCOMM-infinitehbd.pdf) 图 3、8、10。分开核算光路损耗、器件响应、模块切换与作业停顿。
4. **可重构光互联超节点**。比较 NVSwitch、TPU v4 与 InfiniteHBD 图 2、4、5。以 [OP32](https://www.xztech.ai/solution/op32) 说明硬件位置，以 [LightSphere X 报道](https://finance.sina.com.cn/roll/2026-07-18/doc-iniifhuc8405847.shtml) 区分集群与单域。保留 Jupiter。实验二按等端点速率比较三种接线，用已布边检查故障隔离，八节点 MoE 保留作对照。

## 早期规划与资料

**规划与性能分析**　承接第五章 Chiplet，从电链路损耗和距离限制出发，追踪激光器、调制器、光纤、探测器与 DSP。比较可插拔光模块、LPO、NPO、CPO 和 Optical I/O Chiplet；以 Google TPU 为例对照 EPS 与 MEMS OCS，按芯片、机柜与数据中心尺度分析 Scale-Up 和 Scale-Out 的带宽密度、距离、时延、能耗与重构成本。

**大纲范围**　硅光、光模块、800G/1.6T/3.2T；光电集成：LPO、NPO、CPO；光交换：OCS、MEMS、光路重构；光电混合网络、带宽密度、传输距离与能耗

我建议保留《光互联与光交换》这个标题，作为第六章的收尾章节。但是需要重新调整内容的组织方式。

前面几节已经讲清楚了 Scale-Up、Scale-Out、交换芯片和网卡。因此，6.10 不应该再介绍一遍传统通信技术，而应该重点回答以下五个问题：

1. 为什么 AI 超节点和 AI 数据中心正在推动电互联向光互联演进？
2. 为什么光模块逐渐从交换机面板向交换芯片、计算芯片内部靠近？
3. NVIDIA、Broadcom、Intel 等厂商的光互联硬件架构发生了什么变化？
4. 为什么 Google TPU 使用光交换？光交换与传统电交换有什么本质区别？
5. 光互联与光交换将如何改变下一代 AI 超节点的规模、拓扑、功耗和系统性能？

**本节真正值得讲的是两个架构变化：光电转换位置的变化，以及网络交换方式的变化。**

电信号

光信号

光电转换

建议作为本节开篇技术主线图的构图草案。上半部分讲光互联，下半部分讲光交换，两者是不同维度的架构演进。

这里有一个需要特别强调的知识点：**采用 CPO 的交换机依然可以是电子分组交换机，并不意味着它已经变成光交换机。** 这两个概念不能混为一谈。

## **二、建议调整后的章节大纲**

建议控制在 **4 个二级小节、12 个三级小节、2 个实验**。不需要单独设置技术趋势、性能分析和仿真实验小节，将它们融入对应的正文即可。

## **6.10 光互联与光交换**

**1. AI 系统的光互联架构**

- 1.1 从铜互联到光互联
- 1.2 AI 超节点与数据中心中的光互联

**2. 光模块与硅光技术**

- 2.1 光电转换与光模块硬件架构
- 2.2 硅光集成与波分复用
- 2.3 800G、1.6T 与 3.2T 光互联演进

**3. 光电集成与 Optical I/O**

- 3.1 LPO、NPO 与 CPO 硬件架构
- 3.2 AI 光互联交换芯片
- 3.3 XPU 与 Optical I/O Chiplet

实验一：光电集成与系统带宽功耗分析

**4. 光交换与光电混合网络**

- 4.1 EPS 与 OCS 交换架构
- 4.2 MEMS 光交换芯片与数据通路
- 4.3 Google TPU 光互联超节点
- 4.4 光电混合数据中心网络

实验二：光路重构与 AI 通信性能分析

建议正文篇幅分配如下：

1\. AI 系统的光互联架构

15%

2\. 光模块与硅光技术

20%

3\. 光电集成与 Optical I/O

30%

4\. 光交换与光电混合网络

35%

第三、第四小节才是本节的核心，应该占全文约 65% 的篇幅。传统光通信原理则需要适当压缩。

## **三、各小节详细写作建议**

### **1. AI 系统的光互联架构**

**核心问题：为什么 AI 系统越来越需要光互联？**

不要从光纤的工作原理开始讲，也不要从光通信的发展历史开始讲。应该直接从当前真实的 AI 超节点和 AI 数据中心硬件架构切入。

[OGAWA, Tadashi (@ogawa_tter) on X](https://images.openai.com/static-rsc-4/tX8biOtxLZ5iPxOvfEKDzJzQCzjXH-jmqRr7mGXFnU7amiBLqw0vYjfzkxh954Xt-lD8SGh8Lr0-RYC8X3PIKB1ju4OktM13hH-fHeXJAhiUqSBG9B7_Aj7BGJqly6GMy5Uy6xM_JZ21u_RsagFy-W5WqpWzO2aSNPQhK21XT7U?purpose=inline)

**超节点内部的铜互联**

短距离、高带宽的 Scale-Up 互联。

[NVIDIA GTC 2025: AI Reasoning, Blackwell Ultra, Vera Rubin, CPO, Dynamo Inference - NADDOD Blog](https://images.openai.com/static-rsc-4/MG7tl7Pr2WY9I0D4nxlw_N4gsrYD4WDfFOdVeCfE4e5AP-HV-hEkRjZUiieQ9Jen9pdFAe4VQJuDvMIvSXF-jB20lqSP_npnE68pL_M_CqNybSaDDixaqUdXgoOZ6SMuromB6yzdcevltfyXM4oI5mvhCx3RcTcA5rSQmk59Az8?purpose=inline)

**AI 数据中心的光互联**

跨机柜、高密度的 Scale-Out 互联。

#### **1.1 从铜互联到光互联**

重点说明随着 AI 芯片算力和互联带宽不断增长，电互联面临三个系统级约束：

- **传输距离**：高速电信号的损耗限制了超节点的物理尺寸。
- **带宽密度**：芯片封装边缘、PCB 布线、连接器和面板的空间均有限。
- **互联功耗**：随着 SerDes 速率和端口数量提升，互联功耗逐渐成为系统功耗预算的重要组成部分。

NRZ、PAM4、信号完整性、插入损耗等底层知识，引用 6.2 即可，不要重新展开。

#### **1.2 AI 超节点与数据中心中的光互联**

建议绘制一张贯穿不同硬件层级的架构总图。

不同物理层级的互联架构。该图表达技术适用范围与演进方向，并非光互联全面替代电互联的时间表。

整个小节最终要让读者建立一个认识：光互联不仅是把铜线换成光纤，还可能改变 AI 系统的物理部署形态。

### **2. 光模块与硅光技术**

**核心问题：AI 芯片的数据是如何通过光纤传输的？**

这一小节需要讲清楚硬件架构，但不需要写成光电子器件教材。

#### **2.1 光电转换与光模块硬件架构**

[800G Optical Transceivers: The Guide for AI Data Centers - Utmel](https://images.openai.com/static-rsc-4/nbN956puvoi_KB37cDdEBZYhGfgotf97-CPDCR6cIY7gC8V8euUFHHTbKxad81QUWrqjyoYPbBz2o80gjpL1KfR8FYaex0B-MF3ufRAYKMzwhjo3K3RbTkKe_Q2pXyL9ycUTxkggZmBPN7ZzKOmouBQTKFs1tFZFjZ7XiSUqh7Q?purpose=inline)

[utmel.com](https://www.utmel.com/blog/categories/integrated%20circuit/800g-optical-transceivers-the-guide-for-ai-data-centers?utm_source=chatgpt.com)

从一张真实的 800G 或 1.6T 光模块拆解图开始，说明内部的核心器件，并串联完整的数据通路。

采用独立激光光源与外调制器的 DSP 光模块数据通路示意，其他类型的光模块实现有所不同。

需要重点说明哪些器件负责：

- 数据恢复与信号处理：SerDes、DSP、CDR。
- 电光转换：激光器、调制器、驱动器。
- 光电转换：光电探测器、TIA。

每个器件一两句话即可，没必要进一步展开半导体器件的物理原理。

#### **2.2 硅光集成与波分复用**

硅光技术（Silicon Photonics）应该保留，因为它是后面理解 CPO 和 Optical I/O Chiplet 的硬件基础。

[Systèmes Nanophotoniques - INL CNRS](https://images.openai.com/static-rsc-4/SWTXQgBLt-D4D-3YldP-9oruHRN_lG8DVkfBTREUSFZfjezHBFsnva9p4WYJUGN9NYqIV3clXoqdspechGsw_1DYizCe3ADH8gKTKoQcS9Fkt4n1MGjAP6EJ8QXZDbWOLKtwcaUlufJJQh57L_gqeEP_QuMfZNe6JkPiHr9ewrQ?purpose=inline)

**PIC 光子集成芯片**

[volume | PIER Journals](https://images.openai.com/static-rsc-4/ZRf696OyOpXEO8UehQnY-OzqM6zakwDJ7DQ7-56hl3EHD7CS5m0xgho5g3vFqOFr8woN7nBBUOyIPZplrYqKEU8VzgkHOkf4uDc0PLPooWWiPBrzJmNJbsFqYwZGfaCiJtjbKZ2B6Y4VcPTXjK1ORLlmJ8V9t_BphfzjkmCwvYQ?purpose=inline)

**WDM 光路架构**

重点讲清楚：

- EIC（电子集成电路）和 PIC（光子集成电路）如何协同。
- 波导、调制器、复用器、探测器如何形成光引擎。
- WDM 如何通过同一根光纤同时传输多个波长。
- 光引擎如何与交换 ASIC、计算 ASIC 集成。

建议用一个带宽计算示例代替大段器件知识。

\\[ B\_{\text{fiber}}=N\_{\lambda}\times R\_{\lambda} \\]

例如，假设单根光纤支持 8 个波长，每个波长提供 200 Gb/s 的标称数据速率，那么总带宽就是 1.6 Tb/s。

#### **2.3 800G、1.6T 与 3.2T 光互联演进**

不要只是列出各代光模块的产品规格表，而是通过结构图解释带宽是如何提高的。

800G

100

100

100

100

100

100

100

100

8 × 100 Gb/s

1.6T

200

200

200

200

200

200

200

200

8 × 200 Gb/s

3.2T

400

400

400

400

400

400

400

400

8 × 400 Gb/s

保持八条光学 Lane 的一种演进示例，仅用于说明带宽扩展原理，不代表所有同速率光模块的实际设计。

这里需要注意技术成熟度。截至 2026 年 12 月，IEEE 802.3dj-2026 已获批准，覆盖 1.6 Tb/s Ethernet 等相关规范；3.2T 也已有厂商展示的验证方案，但不能直接把技术演示写成规模商用产品。

[image](https://www.google.com/s2/favicons?domain=https://www.ieee802.org\&sz=32)

ieee802.org+1



### **3. 光电集成与 Optical I/O**

**这是本节第一大重点，也是连接第五章先进封装与第六章 AI 互联架构的关键部分。**

#### **3.1 LPO、NPO 与 CPO 硬件架构**

建议统一用同一张图，从芯片封装、PCB、光引擎、DSP 到光纤，比较不同方案的组件位置与数据通路。

电链路

光链路

封装边界

代表性硬件实现对比。NPO、CPO 并不必然取消所有 DSP 或信号恢复电路。

原大纲这里有一个分类上的问题：

**LPO、NPO、CPO 并不是严格的四代迭代关系。**

- LPO 重点改变信号处理架构，将部分信号处理责任转移到主机 ASIC。
- NPO、CPO 重点改变光引擎的物理集成位置。
- Silicon Photonics 是光器件集成技术。
- Optical I/O Chiplet 是面向计算芯片或其他 ASIC 的一种光 I/O 集成实现。

OIF 最新的能效接口框架也将光学集成位置与 Retimed、Linear 等接口形式分开讨论。

[image](https://www.google.com/s2/favicons?domain=https://www.oiforum.com\&sz=32)

OIF+1



因此不要简单得出 CPO 一定优于 NPO、NPO 一定优于 LPO 的结论。还需要考虑散热、良率、测试、维修、光源可靠性和系统集成成本。

#### **3.2 AI 光互联交换芯片**

这一小节应该尽可能使用真实的业界产品图和原始硬件架构图。

[Co-Packaged Optics — a deep dive | APNIC Blog](https://images.openai.com/static-rsc-4/jdaKfWEeeBErfUquwZNBYxNQVGkwF7ttd9eU4y_wESSUHFJbN1YtduVShX9kYv-zsSuahoR7Zu6u8n_jaCaQCfeDrPM9F9TvjVYBu6pQ-YQwHliNIzAiILE9cJuEiUKXCdvE1NmMrosGtk-jkcqRn-gl9_giw_xazczCjSp6QmY?purpose=inline)

**Broadcom Bailly 51.2T**

由 Tomahawk 5 交换芯片和 8 个 6.4 Tb/s 硅光引擎组成。

重点讲解交换 ASIC 与光引擎的位置、带宽分配和封装结构。

[image](https://www.google.com/s2/favicons?domain=https://www.broadcom.com\&sz=32)

broadcom.com



[Rack-Scale Agentic AI Supercomputer | NVIDIA Vera Rubin NVL72](https://images.openai.com/static-rsc-4/yqijgj10XRwjN70Ts0uijMRNs9jfk_yOGcN4LPza9szd4E9TRTeIdw022vWMm0iJOO3TNal_GwxskqxAJS6Qd8rHHuF6SGBJyrppIjSHSnfH8hFL5YSSO0XtP1PQhLCvs_VpspNb8qMHaoDx9MbdEcGLlxIh4ZIyeHR6Yf4pdAY?purpose=inline)

**NVIDIA Spectrum-X Photonics**

重点介绍以太网交换芯片、光引擎、多芯片封装和外部光纤的连接关系。

[Copackaged optics have officially found their killer app • The Register - mailinvest.blog](https://images.openai.com/static-rsc-4/yH7AMPdu_U0WzQ4apeXlr0OVzQUlkQAS3Y2AcICXLHxewr7Qt6vtnyS3MMhfUIiLiJXFrpj_f_ErmeDHp3EStKNiY_bZ2Qp11OvbQewuBs7sHihtmV_R5rMo3nsHrzLjQqbfi-lxDlrnjLSmrMfxVOTVyN4QNOTg1UUTveekcfw?purpose=inline)

**NVIDIA Quantum-X Photonics**

从 InfiniBand 交换芯片一直讲到 144 个 800G 端口的液冷光互联系统。

[image](https://www.google.com/s2/favicons?domain=https://nvidianews.nvidia.com\&sz=32)

NVIDIA Newsroom+1



这里不要再重复 6.8 所讲的 Switch Fabric、Ingress、Egress 和 Buffer，而是说明光电集成如何改变交换芯片的 **I/O 子系统和物理结构**。

#### **3.3 XPU 与 Optical I/O Chiplet**

这是当前初稿中需要明显强化的内容。

相比交换机侧 CPO，我认为面向 GPU、NPU、TPU 等计算芯片的 Optical I/O 更值得从未来 AI 系统架构的角度展开。

[Optische Server-Verbindung per Chiplet mit 4 Terabit/s  | heise online](https://images.openai.com/static-rsc-4/o0-qiC50wBM6DFPp8ImjvsdwxxeHLwfdTNGjuaaInM1Kx_xnQ5ss4C_Ervj1UwbYIySedOGcfnTmgnfsyYR3b5gLr1DbTKiXarCUpOQpXLPsewBT4RSf6Y7Qz3fsrBrA4gL5KluDmfd5hwV9AaxkZfKJGBWzrTD3ROpnc5PWsz8?purpose=inline)

**Intel Optical Compute Interconnect**

计算芯片侧的光 I/O 集成演示。

[Unleashing the full potential of AI with in-package optical I/O | Laser Focus World](https://images.openai.com/static-rsc-4/Y6qysAMbNZNyvcivGmoXxiBCcEjYXbVT99hQ4J9r3Cl-Wapm7jzhXUF7RAGJI3mt5uXtJa6g2LzQ6WhV8oYQx9G9kGGBOeetjEh-P3WcoMM0IIcd_8kNGkgCi0sJ_TIdrVC7c4xjRdXySTb0HftO0ud469sKPBr6Jqys8tNy21o?purpose=inline)

**Ayar Labs TeraPHY**

Optical I/O Chiplet 与外部多波长光源。

Intel 在 OFC 2024 展示的 OCI Chiplet 提供约 4 Tb/s 双向汇总数据带宽。Ayar Labs 则进一步展示了面向 AI Scale-Up 的 UCIe Optical I/O Chiplet。这里应准确区分技术验证、产品发布和实际部署。

[image](https://www.google.com/s2/favicons?domain=https://www.intel.com\&sz=32)

intel.com+1



建议沿着这条数据通路展开：

计算芯片内部的 NoC、Die-to-Die 接口与 Optical I/O Chiplet 相连，使光电转换位置进一步靠近计算单元。

这一部分可以很好地和 5.10 Chiplet 先进封装串联起来。

最终回答一个架构问题：未来一个 Scale-Up 域是否有可能突破单机柜的物理限制，扩展到多个机柜？这种扩展又需要付出怎样的延迟、功耗、可靠性和协议适配成本？

注意，光 I/O 提供的是实现这种架构的物理条件，并不会自动解决 Scale-Up 协议和集合通信的问题。

### **4. 光交换与光电混合网络**

**这是本节第二大重点，也是我认为最有技术价值的内容。**

#### **4.1 EPS 与 OCS 交换架构**

[Switch-SoC: Broadcom Tomahawk 4 für Switching mit 25,6 TBit/s - Hardwareluxx](https://images.openai.com/static-rsc-4/G-5qIoRFow1fTH5oRgZOvJ8i_ZslWqKqf5-JxqUpinfHk-Arf37RI9O59J0bSjLCK6Vf8TP29mmVVkQAc1a6sPmbceCKTzu2A1NCfZW6pSn24ridRKDdDvrf2lMBZiHGsVT-LnLxwXieK2laOg3gc4mW3Dxni-suUWyMha-d7WM?purpose=inline)

**EPS：Electronic Packet Switch**

以分组为单位执行转发、缓存和流量调度。

[Google OCS Apollo: The >$3 Billion Game-Changer in Datacenter Networking](https://images.openai.com/static-rsc-4/GElvz7HbS6aDBTYJYHi79Hg6prHkS1qeQMYzbMlbrPLVKCJaKXxljCkvjqZIPUUcp1Lb_kNZTkSJn6GNILI_1MdtapJrfJdSDj4rJmV65UhdeilVDALZpI-bDG6d_IA3P4weWAP4Zaah-ZFvCJQBMR0ptOFcfdC3FyXRMS1HwqM?purpose=inline)

**OCS：Optical Circuit Switch**

通过建立端口间的光路传输数据，不进行逐包交换。

两种技术真正的区别在于交换粒度：

| 对比维度   | EPS 电交换         | OCS 光路交换    |
| ------ | --------------- | ----------- |
| 交换对象   | Packet / Flit 等 | 光路          |
| 中间光电转换 | 光口场景下需要         | 光交换核心不需要    |
| 数据缓存   | 可以有             | 通常没有分组缓存    |
| 流量调度   | 细粒度             | 电路级         |
| 连接建立后  | 逐包处理            | 光路直接传输      |
| 典型优势   | 灵活共享带宽          | 高带宽光路、低转发功耗 |

特别需要区分两种时延：

- **光路建立后的数据传输时延**：可以很低。
- **改变光路的重构时间**：典型 MEMS OCS 可以处于毫秒级。

两者并不矛盾，也不能把毫秒级重构时间计算成每个数据包的交换延迟。

#### **4.2 MEMS 光交换芯片与数据通路**

这一节建议直接采用 Google *Mission Apollo* 的原始硬件图，不要自己重新绘制 Palomar 内部架构。

[TPU v4 enables performance, energy and CO2e efficiency gains | Google Cloud Blog](https://images.openai.com/static-rsc-4/YssvqZRZRqyQODr1PNuNHBqbLG6ctyWsuk8aheMkT-6lggC9w-mYwYqo6ZBNMAJ3ZVex5D_Cg4bPcNBbC2TYRebGjkgvRUx-B9LhpZBblPWNW0fsuEdg22Ttn5aqyhQzkAYGmiSjNb9XlJxMvrLDcL1ZszlffEhXW3ZgMlo0aN4?purpose=inline)

**MEMS 光交换工作原理**

[Google OCS Apollo: The >$3 Billion Game-Changer in Datacenter Networking](https://images.openai.com/static-rsc-4/GElvz7HbS6aDBTYJYHi79Hg6prHkS1qeQMYzbMlbrPLVKCJaKXxljCkvjqZIPUUcp1Lb_kNZTkSJn6GNILI_1MdtapJrfJdSDj4rJmV65UhdeilVDALZpI-bDG6d_IA3P4weWAP4Zaah-ZFvCJQBMR0ptOFcfdC3FyXRMS1HwqM?purpose=inline)

**Palomar OCS 真实硬件**

Google 原论文中有三张特别适合本节的图：

- Figure 4：3D MEMS 光交换基本原理。
- Figure 5：Palomar OCS 内部结构与光路设计。
- Figure 6：Palomar OCS 实际设备内部照片。

该设计支持 136×136 的非阻塞光路交换，能够建立输入输出端口间的一一对应连接。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

Apollo arXiv HW centric paper 08042022+1



建议重点串联光信号的数据通路：

光纤输入 → 准直器阵列 → MEMS 反射镜阵列 → MEMS 反射镜阵列 → 准直器阵列 → 光纤输出。

这里讲清楚两组 MEMS 阵列如何改变光路方向即可，不需要深入 MEMS 制造工艺。

#### **4.3 Google TPU 光互联超节点**

Google TPU v4 是整个 6.10 最值得深入分析的真实 AI 系统案例。

[一文详解基于以太网的GPU Scale-UP网络-电子发烧友网](https://images.openai.com/static-rsc-4/wfXUJsGN84Y1spPsc5rUwIT6RMn4oWFaAPohj3664mjwkD8xZ_6T6txgTCgKHzM8LZpT0LBcpAxJ_Q1rieNKxZV5sGyHhPeHXIg7aGfuIPIejqmN7knJBXWD07MCX_8HYbBk9IgiA3B9ljZkJUfwk4XkK3ClFmEI6eOtca2OKPQ?purpose=inline)

[elecfans.com](https://www.elecfans.com/d/2736256.html?utm_source=chatgpt.com)

建议按照以下顺序组织原始架构图：

1. TPU v4 芯片与计算板卡。
2. 单个 64 芯片的 4×4×4 Mesh。
3. 机柜之间通过 OCS 连接。
4. 4096 芯片超节点。
5. 不同规模 Slice 的 3D Torus 与 Twisted Torus 拓扑。

Google TPU v4 在机柜内部使用电连接形成三维 Mesh，跨机柜则经光电转换与 OCS 建立连接。64 个机柜最终形成 4096 芯片规模的系统。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+1



需要说明为什么 Google 使用 OCS：

- 不同规模的训练任务需要不同物理连接拓扑。
- 可以根据任务规模构建对应的 Slice。
- 发生硬件故障时可以重新建立连接，减少故障硬件对大规模任务的影响。
- 不需要为每一种超节点拓扑重新布设固定物理链路。

这里建议和 6.5 NVIDIA NVLink/NVSwitch 做一个点到为止的架构对比。

**NVIDIA 架构**

基于电子交换的 Scale-Up Fabric。

**Google 架构**

通过光路连接和重构计算拓扑。

两种架构的抽象对比，不代表实际产品的端口数量或完整物理拓扑。

这是两种不同的系统设计思路，而不是简单的光交换优于电交换。

#### **4.4 光电混合数据中心网络**

这一部分采用 Google Jupiter 数据中心网络作为案例。

[Optical Circuit Switch Google at Gabrielle Woolner blog](https://images.openai.com/static-rsc-4/Pd-yvv0DGD0OYc-3ZKICDwI1CEXquiktWF-YaqNw0mat5os7pLbPr1i3Dc1tqp1sdLbVY8ebnUL8Fz2MnLwscy-Fuk_n4kHgRRxKeR5z-QLaStlylfkym7a5ewFEA7nc63u0lJU1aHcB_dhANbeSuC5KEcrmZ5COE2z8nK6Etpw?purpose=inline)

[storage.googleapis.com](https://storage.googleapis.com/dmdpgrsdhrbtke/optical-circuit-switch-google.html?utm_source=chatgpt.com)

重点对比三种物理网络：

- 传统 EPS Clos 网络。
- 采用 OCS 连接聚合网络的光电混合网络。
- 可根据通信需求调整部分连接关系的动态网络。

Google 在 *Jupiter Evolving* 中报告了其网络十年演进获得的容量、功耗和成本改善，但这些收益来自光交换、拓扑工程、SDN 等多项架构变化，不能全部归因于 OCS。

[image](https://www.google.com/s2/favicons?domain=https://research.google\&sz=32)

research.google



注意，这里不需要展开 SDN 控制算法、光路调度算法等软件内容，只需要解释光交换硬件如何改变整个网络的物理连接关系。

## **四、两个仿真实验的设计**

我不建议安排激光器仿真、MEMS 运动仿真、PAM4 信号仿真等器件级实验。

这本书讲的是大模型系统，因此两个实验分别关注 **系统硬件资源变化** 和 **网络拓扑变化**。

### **实验一：光电集成对 AI 系统带宽与功耗的影响**

放在第 3 小节末尾。

**实验目标：** 在端口带宽不断增加的情况下，比较不同光电集成架构的 I/O 功耗、带宽规模与功耗预算之间的关系。

基本模型：

\\[ P\_{\mathrm{I/O}}=B\_{\mathrm{total}}\times E\_{\mathrm{bit}} \\]

其中 \\(E\_{\mathrm{bit}}\\) 为统一统计边界下的每 bit 能耗。

进一步考虑固定功耗、光源功耗和散热：

\\[ P\_{\mathrm{system}}=P\_{\mathrm{fixed}}+ P\_{\mathrm{I/O}}+P\_{\mathrm{cooling}} \\]

建议产生以下三组可视化结果。

**图 A：不同光电集成形式的硬件结构变化**

采用前面可插拔光模块、LPO、NPO、CPO 的硬件图，标注功耗发生在哪些器件。

**图 B：交换容量与 I/O 功耗曲线**

### **交换容量与互联功耗**

交互式仿真设计示例，可调整假设的每 bit 能耗。

传统 DSP 光模块

15 pJ/bit

LPO

10 pJ/bit

CPO

5 pJ/bit

&#x20;DSP 光模块

&#x20;LPO

&#x20;CPO

在合计数据速率为 102.4 Tb/s 时

DSP

# **1.54 kW**

LPO

# **1.02 kW**

CPO

# **0.51 kW**

以上参数仅为展示实验形式的假设值，不是厂商实测数据，也不包含完整的交换 ASIC 功耗。

**图 C：固定 I/O 功耗预算下可支持的互联带宽**

横坐标为功耗预算，纵坐标为可支持的互联带宽，对比不同光电集成方案。

这个实验真正要回答的是：采用更高能效的光互联方案后，在同样的机柜与芯片功耗预算下，系统能够支持多少互联端口、多少带宽？

不建议在这里直接把链路能效提升换算成大模型 tokens/s 提升，因为模型是否受互联限制，还取决于实际通信量和计算通信重叠程度。

### **实验二：OCS 光路重构与大模型通信性能**

放在第 4 小节末尾。

**实验目标：** 研究在什么通信负载和时间尺度下，OCS 光路重构有可能优于固定 EPS 网络。

建议使用全书统一的 LLMSys-500B-A40 MoE 作为负载案例。采用 8 个抽象计算节点，分别构建：

- 固定 EPS 网络。
- 固定 OCS 光路网络。
- 支持光路重构的光电混合网络。

首先画出模型并行组与物理网络拓扑之间的映射关系。

### **不同通信需求下的光路重构**

通信阶段 A通信阶段 B通信阶段 C

当前连接：N0 ↔ N6，N1 ↔ N7，N2 ↔ N4，N3 ↔ N5抽象的端口匹配模型，用于展示通信需求改变时的物理连接变化，并非 TPU v4 的真实拓扑。

实验应该模拟在不同通信阶段，模型并行组的通信矩阵如何变化，以及光路重构是否能够匹配主要的通信需求。

需要特别注意：**并不是每次 MoE All-to-All 或每个 Decode Token 都应该重构一次光路。**

假设重构需要 \\(t_r\\)，且重构无法与计算重叠，那么：

\\[ T\_{\mathrm{OCS}}=t_r+\frac{D}{B\_{\mathrm{OCS}}} \\]

\\[ T\_{\mathrm{EPS}}=\frac{D}{B\_{\mathrm{EPS}}} \\]

由此可以得到简化的通信量临界点：

\\[ D\_{\mathrm{critical}}= \frac{t_r} {\frac{1}{B\_{\mathrm{EPS}}}-\frac{1}{B\_{\mathrm{OCS}}}} \\]

该公式成立的前提是 OCS 光路的有效数据带宽高于 EPS 基线。

### **光路重构的通信量临界点**

重构时间

10 ms

EPS 有效带宽

200 Gb/s

OCS 有效带宽

400 Gb/s

固定 EPS

重构 OCS

理论通信量临界点

# **0.500 GB**

该示例采用假设带宽和重构时间，不考虑缓存、协议开销及计算通信重叠，仅用于揭示重构开销的摊销原理。

正式实验建议输出四张图：

1. **物理拓扑变化图**：重构前后的 OCS 连接方式。
2. **通信矩阵热力图**：MoE 通信需求与分配带宽的匹配程度。
3. **时延曲线**：不同通信数据量下 EPS 与 OCS 的完成时间。
4. **性能热力图**：重构时间、通信模式稳定时间对通信有效吞吐量的影响。

需要在相同节点数量、端口速率和物理资源预算下比较，不能直接给 OCS 配置更多带宽来证明其架构优势。

整个实验最终应该得出适用边界，而不是证明光交换一定更好。

## **五、建议优先引用的第三方原始资料**

我检查了附件中的参考资料，原来选择的 *Mission Apollo*、*Jupiter Evolving* 和 OIF 文档都值得保留。但需要补充真实的光互联产品，以及 TPU 超节点的原始论文。

| 优先级 | 原始资料                                                                                                                                                                                                  | 建议使用的图                                 |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| P0  | [Google TPU v4，ISCA 2023](https://arxiv.org/pdf/2304.01433?utm_source=chatgpt.com)                                                                                                                    | Figure 1–3，超节点架构；Figure 4，可用性与 Goodput |
| P0  | [Google Mission Apollo](https://arxiv.org/pdf/2208.10041?utm_source=chatgpt.com)                                                                                                                      | Figure 4–6，MEMS 原理、内部架构与设备照片           |
| P0  | [Google Jupiter Evolving](https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/?utm_source=chatgpt.com) | Clos 与光电混合网络拓扑                         |
| P0  | [Broadcom Bailly 51.2T CPO](https://docs.broadcom.com/doc/th5-51.2t-bailly-cpo?utm_source=chatgpt.com)                                                                                                | 交换 ASIC、光引擎及封装结构                       |
| P0  | [NVIDIA CPO 技术博客](https://developer.nvidia.com/blog/?p=104930\&utm_source=chatgpt.com)                                                                                                                | Spectrum-X、Quantum-X 光电集成架构            |
| P0  | [Intel OCI Chiplet](https://www.intel.com/content/www/us/en/newsroom/news/intel-unveils-first-integrated-optical-io-chiplet.html?utm_source=chatgpt.com)                                              | 光 I/O Chiplet 实物图                      |
| P0  | [Ayar Labs，Hot Chips 31](https://old.hotchips.org/hc31/HC31_2.9_AyarLabs_20190820_HC_FINAL.pdf?utm_source=chatgpt.com)                                                                                | Optical I/O、光源、封装及芯片数据通路               |
| P1  | [OIF Co-Packaging Demo](https://www.oiforum.com/wp-content/uploads/OIF_ECOC2022_Co-Packaging_Demo_Slideset.pdf?utm_source=chatgpt.com)                                                                | 第 5–7 页，NPO、CPO 封装方案                   |
| P1  | [Eoptolink LPO 技术资料](https://www.oiforum.com/wp-content/uploads/OIF_PLL_Demo_Eoptolink_ECOC2023.pdf?utm_source=chatgpt.com)                                                                           | LPO 与 DSP 光模块数据通路                      |
| P1  | [IEEE 802.3dj](https://www.ieee802.org/3/dj/?utm_source=chatgpt.com)                                                                                                                                  | 800G、1.6T Ethernet 相关规范                |

建议全文控制在 **12–16 张正文架构图和产品图，外加两个实验的可视化组合图**。尽可能引用第三方原图，只有在需要进行跨产品比较、贯穿数据通路或展示仿真结果时才自行绘图，并保留原始来源与许可信息。

上面展示的部分图片是用于说明选图方向的检索图片，正式写作应以链接中的厂商原图和论文原图为准。

## **六、可以直接提供给 Codex 的修改指令**

# LLMSys 6.10 光互联与光交换

## 一、章节定位

重新组织 6.10 的技术主线，从 AI 超节点和 AI 数据中心的硬件架构变化出发，重点讲解光互联如何改变光电转换的位置，以及光交换如何改变物理网络拓扑。

不要写成传统光通信技术教材，重点集中于 AI 系统、大模型系统的硬件架构演进。

## 二、章节目录

### 1. AI 系统的光互联架构

- 1.1 从铜互联到光互联
- 1.2 AI 超节点与数据中心中的光互联

### 2. 光模块与硅光技术

- 2.1 光电转换与光模块硬件架构
- 2.2 硅光集成与波分复用
- 2.3 800G、1.6T 与 3.2T 光互联演进

### 3. 光电集成与 Optical I/O

- 3.1 LPO、NPO 与 CPO 硬件架构
- 3.2 AI 光互联交换芯片
- 3.3 XPU 与 Optical I/O Chiplet

融入实验一：光电集成对 AI 系统带宽与功耗的影响。

### 4. 光交换与光电混合网络

- 4.1 EPS 与 OCS 交换架构
- 4.2 MEMS 光交换芯片与数据通路
- 4.3 Google TPU 光互联超节点
- 4.4 光电混合数据中心网络

融入实验二：光路重构与大模型通信性能。

## 三、重点写作要求

1. 开篇采用真实 AI 超节点和数据中心架构图，不从传统光通信历史开始。
2. 串联芯片、封装、板卡、计算节点、超节点和数据中心不同物理层级。
3. 压缩激光器、调制器、光探测器、PAM4 等基础原理，只保留理解系统硬件数据通路所必需的内容。
4. 强化 Broadcom Bailly、NVIDIA Spectrum-X Photonics、Quantum-X Photonics 的实际硬件结构。
5. 强化 Intel OCI 和 Ayar Labs TeraPHY Optical I/O Chiplet，并与第五章 UCIe、Chiplet 和先进封装知识衔接。
6. 明确区分光电集成与光路交换，不得将 CPO 交换机误写为 OCS。
7. 明确 LPO、NPO、CPO 属于不同技术维度，不能简单组织成代际替换关系。
8. 采用 Google Mission Apollo 原论文中的 MEMS 架构图、光路图和实际设备内部照片。
9. 采用 Google TPU v4 原论文的板卡、机柜、超节点拓扑和可重构网络架构图。
10. 采用 Google Jupiter Evolving 原论文的光电混合网络结构图。
11. 区分产品发布、技术演示、标准批准和实际规模部署，不得将未来技术路线写成既定事实。

## 四、实验要求

仅安排两个实验。

实验一重点研究不同光电集成方案的互联能效、交换容量与功耗预算。输出硬件数据通路、功耗曲线和固定功耗预算下的可用带宽曲线。

实验二使用 LLMSys-500B-A40 MoE 参考模型，比较固定 EPS、固定 OCS 和可重构光电混合网络。输出物理拓扑变化图、通信矩阵热力图、时延曲线及重构开销敏感性分析。

所有实验参数必须注明来源或假设。提供可复现代码，不允许只有数字和表格，也不允许以不公平的硬件资源配置证明某一方案的优势。

## 五、图文写作规范

- 优先使用厂商原始产品图、Hot Chips 架构图与原论文图。
- 尽量减少表格和自行绘制的抽象流程图。
- 每张图必须与正文分析对应，标明其硬件组件、物理位置、数据流向和设计目的。
- 不重复前面 6.2 的物理层知识、6.4–6.6 的 Scale-Up 协议、6.7 的 Scale-Out 拓扑基础、6.8 的交换 ASIC 和 6.9 的 RDMA 网卡知识。
- 保持第 3、4 小节合计约占全文 65% 的篇幅。
- 先更新 reference.md，形成独立章节 PLAN，并通过原有 PLAN/READY Gate 后再执行正文撰写。

## **七、最终建议**

第六章最后一节应该具有一定的前瞻性，但不要变成技术趋势罗列。

我建议整篇文章围绕两条演进主线收尾：

- **光互联**：可插拔光模块 → 更靠近 ASIC 的光引擎 → CPO 与计算芯片 Optical I/O。
- **光交换**：固定物理网络 → 光电混合网络 → 可重构的 AI 计算互联拓扑。

尤其是 **Optical I/O Chiplet 和 Google TPU OCS 超节点**，这两部分值得花最多篇幅。

它们改变的不仅是链路带宽和功耗，而是未来 AI 计算芯片、超节点和数据中心的硬件组织方式。这才是《大模型系统》这本书需要讲清楚的内容。