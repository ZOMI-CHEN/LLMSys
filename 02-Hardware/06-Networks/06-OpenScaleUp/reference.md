<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.6 新型 Scale-Up 互联架构

- **技术分类不够准确**：SUE、SUE-T、ESUN、UALink、UB 并不处于完全相同的技术层级。
- **硬件架构不够突出**：要深入 XPU 互联控制器、Switch ASIC、片上数据通路，而不只是介绍协议功能。
- **缺少宏观架构视角**：需要展示不同互联方案如何从单机多卡发展为机柜级、跨机柜级超节点。
- **缺少统一的技术比较主线**：不能分别介绍四种技术之后，简单用一张规格参数表结束。

建议本节集中回答一个核心问题：

> 在 NVLink 和 NVSwitch 建立了 AI 超节点的基本架构之后，其他硬件厂商如何通过不同的互联协议、控制器和交换芯片，实现具有相似或者更广泛能力的 Scale-Up 计算系统？

本节应该延续 6.4 的硬件架构分析方法，但不再重复 NVLink 的发展历史，而是以 NVLink 为参照，分析新兴互联技术在**芯片、协议、交换、拓扑、系统能力**五个层面的设计差异。

## **二、重新梳理 Scale-Up 技术体系**

我建议首先将这些技术划分为四条主要技术路线，以 NVLink 作为统一参考基线。

## **AI Scale-Up 互联技术体系**

共同目标：将多个 AI 加速器组织为低时延、高带宽的计算域

**专用加速器互联**

### **UALink**

Memory Semantic

UALink Controller

UALink Switch

**以太网演进路线**

### **Scale-Up Ethernet**

SUE / SUE-Lite / SUE-T

ESUN

Tomahawk Ultra 等

**统一系统总线**

### **UnifiedBus 灵衢**

统一事务与寻址

UB Controller

UB Fabric / 资源池化

**开放异构加速器互联**

### **OISA**

OISA 协议

OISA IP Core

异构芯片与交换网络

**统一参考基线：NVLink + NVSwitch**

相同事务、相同数据量、相同拓扑规模下比较

这里需要特别厘清几个容易混淆的概念：

1. **UALink 不是一种普通的 Ethernet 网络协议。** 它利用以太网物理层相关技术生态，但具有自己的事务层、数据链路层和内存访问语义。

2. **SUE-T 和 ESUN 是互补关系。** SUE-T 侧重 XPU 端点与传输架构，ESUN 侧重网络侧的封包、流控、可靠性与交换机制，不能作为两种完全独立的互联方案比较。

   [image](https://www.google.com/s2/favicons?domain=https://www.opencompute.org\&sz=32)

   Open Compute Project+2

3. **灵衢 UB 不仅仅是 NPU 卡间互联。** 它试图统一计算、内存和 I/O 资源互联，因此其系统架构范围比单纯的加速器间互联更广。

   [image](https://www.google.com/s2/favicons?domain=https://www.unifiedbus.com\&sz=32)

   灵衢社区

4. **开放协议不等于异构芯片已经能够互操作。** 需区分规范开放、IP Core 可用、芯片完成集成、系统互通验证以及实际规模部署。

建议保留 PCIe/CXL、AMD Infinity Fabric、TPU ICI 作为必要的旁证，但不要再为它们增加独立大节，否则本节会失去焦点。

## **三、建议的三级目录**

建议保持六个主体部分，两个实验分别融入正文，不再单独设置实验章节。

## **6.6 新型 Scale-Up 互联架构**

**1. 从专用互联到开放互联**

- 1.1 Scale-Up 互联的硬件组成与设计目标
- 1.2 内存语义、消息语义与一致性
- 1.3 新型 Scale-Up 互联技术路线

**2. UALink 开放加速器互联**

- 2.1 UALink 协议栈与技术演进
- 2.2 UALink 控制器与交换架构
- 2.3 UALink Pod 与超节点拓扑

**3. Scale-Up Ethernet 互联**

- 3.1 从传统 Ethernet 到 SUE-T 与 ESUN
- 3.2 SUE 控制器与轻量化协议栈
- 3.3 Tomahawk Ultra 交换芯片与数据通路
- 3.4 多平面互联与网络内计算

  实验一：远端内存访问与有效链路带宽

  **4. 灵衢 UnifiedBus 互联**
- 4.1 从 HCCS 到 UnifiedBus
- 4.2 UB Controller、UMMU 与统一事务
- 4.3 UB Switch、资源池化与超节点拓扑

**5. OISA 开放异构互联**

- 5.1 OISA 协议体系与技术演进
- 5.2 OISA IP Core 与端点数据通路
- 5.3 OISA 交换互联与异构超节点

**6. Scale-Up 架构对比与规模扩展**

- 6.1 控制器、协议与交换机制对比
- 6.2 互联拓扑、带宽与扩展性
- 6.3 大模型计算域与通信瓶颈

  实验二：MoE 专家并行与超节点拓扑扩展

# **四、各部分详细写作建议**

## **1. 从专用互联到开放互联**

这一部分不要写太长，主要建立后文统一的分析框架。

### **1.1 Scale-Up 互联的硬件组成**

需要有一张贯穿全文的通用硬件架构图，将芯片内部、芯片之间和超节点三个层级串联起来。

建议的全文主线图：通用逻辑架构，不代表任何具体厂商 ASIC 的实际内部实现。

后面所有技术都按照同一条数据通路解释：

1. 计算核如何产生远端内存访问请求？
2. NoC 如何将事务交给互联控制器？
3. 控制器如何完成地址映射、封包与流控？
4. Switch 如何识别目的端点并转发？
5. 目的芯片如何读取或者写入 HBM？
6. 结果和完成状态如何返回？

### **1.2 统一内存访问语义**

建议用同一个案例贯穿四种技术：**XPU A 读取 XPU B 显存中的 4 KiB 数据。**

重点区分：

- Load/Store/Atomic：内存型事务。
- DMA/RDMA：异步的数据移动。
- Memory Ordering：操作之间的可见顺序。
- Cache Coherence：多个处理器缓存副本的一致性。
- Unified Addressing：不同设备如何标识与访问内存地址。

尤其要明确：支持远端 Load/Store，并不意味着支持跨设备硬件 Cache Coherence；统一寻址也不意味着远端内存具有与本地 HBM 相同的性能。

## **2. UALink 开放加速器互联**

UALink 可以作为 NVLink 之后第一种重点介绍的开放互联架构，因为两者在加速器直接内存访问和交换式计算域方面具有较强的可比性。

[GPU 互连标准UALink 1.0 - 吴建明wujianming - 博客园](https://images.openai.com/static-rsc-4/OaDfEYkfqyCwBh88ljv2dInCJDOnZeFA4BIDax6I9iaK90P_p6tETC8jzBilnsIaf8FvR9EXjtyhHznFchD-Vt7OFiVuyDeUiq9ry2Vhc3utiGep3gN_iPNMKEW5cYZPssYZpLEwFXQ47sJ6PuDLJoNCa-UGJIyZEJ5ThY8CqOk?purpose=inline)

[AMD’s Instinct MI455X: Aiming for the Sun](https://images.openai.com/static-rsc-4/wVqnReYIxgto_bhRm9s1kxFHvKN1qVzzSVgHvTgnk_I5_iFDnDpU7UW-_a4fnx8KNocqztOJu8R5baldpTYhelrhbFRAbvuuLE4xtFUUGiMmBUs_XAGvkNrcA9U5IrPLiORFFpqgQN3qTiA8uRiKTQX1g1PSXzkKgL5A2i0-XCw?purpose=inline)

### **2.1 UALink 协议栈与技术演进**

不能只停留在 2025 年发布的 UALink 200G 1.0。

截至 2026 年 12 月，官方已经列出以下规范：

| 规范                | 写作重点                     |
| ----------------- | ------------------------ |
| 200G 1.0          | 基础内存访问语义与交换互联            |
| Common 2.0        | 通用协议演进、网络内计算             |
| 128G DL/PL 1.0    | 不同物理层速率选择                |
| 200G DL/PL 2.0    | 数据链路层和物理层独立演进            |
| Chiplet 1.01      | 基于 UCIe 3.0 的 Chiplet 集成 |
| Manageability 1.0 | 超节点管理与故障管理               |

这意味着 UALink 正在从一种互联协议发展为覆盖芯片集成、通信和系统管理的技术体系。

[image](https://www.google.com/s2/favicons?domain=https://ualinkconsortium.org\&sz=32)

UALink Consortium



### **2.2 UALink 控制器与交换架构**

这是本部分最应该深入的内容。

按照 UALink 官方协议分层讲清楚：

- UPLI：Read、Write、Atomic 等事务接口。
- Transaction Layer：事务组织与处理。
- Data Link Layer：链路级数据传输与可靠性。
- Physical Layer：SerDes、FEC 与物理传输。
- Switch Core：目的端口选择与交换转发。

尤其建议介绍：

- Originator 与 Completer 如何配合。
- Split Request/Response 为什么可以提升链路利用率。
- 多 Outstanding Requests 如何隐藏远端访问时延。
- Switch 如何解析、转发并重新封装数据。

**优先引用的原图：**

UALink 200G 1.0 规范中的 Figure 3-7 等图，已经展示了 Accelerator A、Switch Core、Accelerator B 以及两端 TL、DL、PHY 的连接关系，非常适合讲解端到端硬件通路。

### **2.3 UALink Pod 与超节点拓扑**

[UALink Fires First GPU Interconnect Salvo At Nvidia NVSwitch](https://images.openai.com/static-rsc-4/TQUZfSAcA9DxMnMMFocInAk2YbE8CkQyVm7I_EXz5_WhBQvBr5GmYy9lDnMzuvf7bsFRTMFezIwsftfHKxBwLjrskxInB__SFoaFug395vjsIPXtpBznogNsP496hOwg-i9kGFQazudIx7DhAWQgmQOm0Ls1vuPd4IYBNeDGOm4?purpose=inline)

[Rack-scale Networks Are The New Hotness For Massive AI Training And Inference Workloads - Global Financial Market Review](https://images.openai.com/static-rsc-4/rhoNfgRVgEMiLRdyqqkGxChBloOhTK55asIoLlKAS9QibM7D22LdMa8Vi4P9l8vmvPa7Px963UhH_JPIHefOskvsnN_rGyRdDM6wcaAwRFJ27SXerQADm3L7vZZm5ar1QAkNpP-5qbjGBmauMPW8V_TTUgkgqYyk0N3zRvfNlHg?purpose=inline)

建议将 UALink 的拓扑分成：

- Direct Connect：Full Mesh、Ring 等。
- Switched Fabric：通过独立 UALink Switch 实现加速器互联。
- Multi-Plane Fabric：多个并行交换平面。
- Rack-Scale Pod：以 AMD Helios 的 72 GPU 机柜级系统设计为代表。

注意：UALink 1.0 支持最多 1,024 个加速器的规范目标，不代表已经存在相同规模的商用系统。AMD Helios 已公开的 72 GPU 系统设计也应根据实际产品交付资料描述其成熟度。

[image](https://www.google.com/s2/favicons?domain=https://ualinkconsortium.org\&sz=32)

UALink Consortium+1



### **推荐原始资料**

- [UALink 官方规范](https://ualinkconsortium.org/specification/?utm_source=chatgpt.com)
- [UALink 200G 1.0 Specification Overview](https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/?utm_source=chatgpt.com)
- [UALink 1.0 官方 Webinar PPT](https://staging.ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-Specification-Webinar_FINAL.pdf?utm_source=chatgpt.com)
- [AMD Helios Rack-Scale Architecture](https://www.amd.com/en/products/rackscale-solutions/helios.html?utm_source=chatgpt.com)

## **3. Scale-Up Ethernet 互联**

**我建议这一部分写得最深入。** 因为它涉及传统 Ethernet 如何演变成为适合 AI 芯片间通信的低时延互联，其设计取舍非常有技术价值。

### **3.1 从传统 Ethernet 到 SUE-T 与 ESUN**

### **传统 RoCE 网络**

GPU / CPU

PCIe / NIC 接口

RDMA Transport

UDP / IP

Ethernet MAC

PHY / SerDes

### **Scale-Up Ethernet**

XPU Compute Core

On-Chip NoC / AXI

事务映射与合并

精简传输与可靠性

优化 MAC / Header

PHY / SerDes

典型逻辑架构对比：Scale-Up Ethernet 的价值不仅是链路速率提升，更在于端点集成、事务打包和简化处理通路。实际 RoCE 也可以采用片上集成的实现方式。

重点回答传统 Ethernet 面向 Scale-Up 场景，需要解决哪些问题：

- 小报文的协议头开销。
- Host、PCIe、NIC 路径带来的访问开销。
- 高并发远端内存事务。
- Incast 和 Head-of-Line Blocking。
- 链路错误与重传成本。
- 严格的时延要求。
- 端点 IP 的面积和功耗。

OCP ESUN 1.0 已经包含短报文头部优化、Credit-Based Flow Control、Priority Flow Control 和 Link Level Retry 等关键机制。这些变化应该结合实际协议图讲解，而不是简单说 Ethernet 更快了。

[image](https://www.google.com/s2/favicons?domain=https://www.opencompute.org\&sz=32)

Open Compute Project



### **3.2 SUE 控制器与轻量化协议栈**

[Scale-Up互联技术](https://images.openai.com/static-rsc-4/OvtKXwFwEpcp-f3j51k9G2xOma70dkwovo1wl82F6th_GCoPJYIXlICn6Zt0jqaisR0H2_rETvBsfiz3HzyJS0HO3LqRAAmbrUuSu2Lq85SSPmZL705pYRBeRC196skFYw6D4MT3pFLLYOvqQMX6_3h9IsuU_8DHPVozeiO18ac?purpose=inline)

[SerDes Matters! - by Austin Lyons - Chipstrat](https://images.openai.com/static-rsc-4/K22S8pGlm73g0UCJzSzox-iNaB06ZyhvMXdb0budew-CS_GNciauoOALcagMdRi7h03Bp7WXfiLAtWKIuTz7G6HQXq3PEfyJSBclJKPHsmpnVJEOYmIWmG8KJLUHrPurYDzeX8RfJl80wMc7Dz83h6ADno_5BUy21-oL1XZH2oU?purpose=inline)

OCP SUE 1.0 规范中有三张特别值得直接引用的图：

- Figure 3：SUE Stack。
- Figure 4：SUE Lite Stack。
- Figure 5：SUE Interfaces。

建议对照这三张原图解释：

1. XPU NoC 如何通过 AXI 或自定义接口连接 SUE IP。
2. Mapping and Packing 如何将多个小事务合并为 PDU。
3. SUE 如何完成可靠传输、保序与流量控制。
4. SUE-Lite 删除了哪些硬件功能，以及为什么能降低面积和功耗。

SUE-Lite 并不是没有代价的简化。它移除了 SUE 的端到端可靠传输层与相关拥塞控制，更多依赖逐跳链路重传，因此对网络拓扑和部署环境有更强的约束。

[image](https://www.google.com/s2/favicons?domain=https://ocpprodweb4.opencompute.org\&sz=32)

ocpprodweb4.opencompute.org



这一点非常适合体现芯片架构中的 PPA 与互联能力之间的权衡。

### **3.3 Tomahawk Ultra 交换芯片与数据通路**

[博通推出新款Tomahawk Ultra网络芯片 加入与英伟达的AI领域之争 - AI 人工智能 - cnBeta.COM](https://images.openai.com/static-rsc-4/KUoNLjN38-SGMIZmMmx9hEeP0R-DQ2b_HGn6VzXazKpjkHOPzea2gHIUKE1pvCduQH4kxsKjO5vNkgJ_89VJZltwkkCG0YdmpElyvmADZzZmmw_Iqo2V52aoJka1ulFJf3xcVUS9Hn-lJNiW5vSTLHTc7UFjXUVEEt29aZqacd0?purpose=inline)

[Broadcom Tries To Kill InfiniBand And NVSwitch With One Ethernet Stone](https://images.openai.com/static-rsc-4/mn6t7YeKHwnpRSB_H9LKWyoLQBg9vQzmqpM7oQH2W0zH4TKoa4RZKz1rK3gPEQVk5j_4GmMknZg7tcWFQMV1mxZduPckVuMrpjeKN8xs5pIleR-SbvtZZnURre5Kh1YdUryrbKl4Ziwwh0FR85rm-LfCe3HMjFIsvQohB3hXMLk?purpose=inline)

[Broadcom Tomahawk Ultra Launch for Scale-up Ethernet - ServeTheHome](https://images.openai.com/static-rsc-4/izKJNQx6A0UFSbJvGf8NQxPUHCjn5vf5w4FEchiLZnUUbrxPIZInflb64at5sMgibtCJX3Oiq3kYvEv8AKnYlmTQ79iSetXvZYqdX5I4Xp-2W4QX0JVLOQKMzOD1nIlU6xKPpoBF9OxzgrKxXJrhmPRp_KqW3qWYvlUfdDyR1Gg?purpose=inline)

6

建议以 Broadcom 的 Tomahawk Ultra 为本节最主要的实际交换芯片案例。

公开产品规格包括：

交换容量

# **51.2 Tb/s**

交换芯片时延

# **250 ns**

800GbE 端口

# **64**

以上为厂商公开指标，其中 250 ns 是芯片级转发时延口径，不是完整远端内存访问时延。

[image](https://www.google.com/s2/favicons?domain=https://www.broadcom.com\&sz=32)

AI & HPC Clusters+1



建议从以下六个方面展开内部功能架构：

- Ingress：输入端口、MAC、报文解析。
- Buffer：报文缓存和队列。
- Forwarding：路由决策与目的端口选择。
- Switch Fabric：交换数据通路。
- Egress：发送调度与信用管理。
- INC：In-Network Collectives 归约功能。

Broadcom 在 Hot Chips 2025 上公开的材料对 LLR、CBFC、优化报文头和 INC 都有相应的技术原图，优先使用这些材料。

如果找不到完整 ASIC Floorplan 或 Switch Fabric 内部结构，应明确哪些属于公开的模块结构，哪些只是依据协议推导出的逻辑通路，不要自己画一张图冒充真实芯片架构。

### **3.4 多平面拓扑与网络内计算**

**普通交换**

由端点执行归约运算

**网络内计算**

由交换芯片归约并分发结果

可以将 INC 与 NVIDIA NVSwitch 的 SHARP 思路进行对照，但不要在这里重复集合通信算法的推导。

注意 INC 主要优化符合条件的归约、集合通信等操作，不会直接加速所有 MoE All-to-All 流量。

### **推荐原始资料**

- [Broadcom Hot Chips 2025：Tomahawk Ultra（重点推荐）](https://hc2025.hotchips.org/assets/program/conference/day1/TU-HotChips-2025-Final-2025-08-25-v1.pdf?utm_source=chatgpt.com)
- [OCP SUE 1.0 完整规范](https://ocpprodweb4.opencompute.org/documents/ocp-sue-spec-final-pdf-1?utm_source=chatgpt.com)
- [OCP SUE-T 工作组](https://www.opencompute.org/projects/semi-private-workstreams/scale-up-ethernet-transport/?utm_source=chatgpt.com)
- [OCP ESUN 工作组](https://www.opencompute.org/projects/semi-private-workstreams/ethernet-for-scale-up-networking/?utm_source=chatgpt.com)
- [ESUN 1.0 规范发布](https://www.opencompute.org/news/the-ocp-esun-10-specification-has-been-released/?utm_source=chatgpt.com)

## **4. 灵衢 UnifiedBus 互联**

灵衢 UB 与前面两种技术最大的区别，在于它不仅追求高性能的加速器互联，还试图通过统一互联实现更广泛的计算资源组织。

### **4.1 从 HCCS 到 UnifiedBus**

[了解集合通信与模型并行策略-阿里云开发者社区](https://images.openai.com/static-rsc-4/-7ZCtcnkkz26_B3PaCPqRkf92RKWEx1wuo5VBaDKPUjpD37F2MaX4nAgNdQdkjeySq4ojEqDcwg70NYq2E_LbsELcJ5Xp-bzLgWVdqBOdfRxSmoyLeGsFx2XYRKJfTkgEIylOz_0YddDSgyvQvptKK5tC45hgsPmC96ztm6MIbY?purpose=inline)

[APNet'21: Huawei Unified Bus: Towards Compute Native Networking | Bojie Li - 01.me](https://images.openai.com/static-rsc-4/oCt9DnjNNslAQWIIguNQtXr2HKgkYWgtQVA374FF0S27UcigPallUQnHn-BRZTZw2igiEBRSkuKUo5IXn9v7pYwcJf0eP-k7Of13REPY4Rcg2pfSXB9hRekrQ5F7ZKa7YfhtCAGzzpD3SWvi8bsALWTx3k04qRCDUmww8JObgqQ?purpose=inline)

建议从系统需求的演进讲解：

- HCCS：昇腾处理器之间的高速互联。
- UB 2.0：开放统一互联技术规范。
- UB 2.1：在开放规范基础上进一步完善可靠性等能力。
- UB Fabric：面向资源池化和规模扩展的统一互联结构。

UB 2.1 已经在 2026 年 9 月得到官方技术介绍，建议直接采用更新的 2.1 基础规范，而不是只使用 2025 年的发布会资料。

[image](https://www.google.com/s2/favicons?domain=https://www.unifiedbus.com\&sz=32)

unifiedbus.com



不要把 HCCS 描述成与 UB 协议完全兼容的上一代版本；二者的继承关系和技术差异需要以公开规范为依据。

### **4.2 UB Controller、UMMU 与统一事务**

这是灵衢部分的核心。

依据 UB 公开规范整理的功能关系，实际控制器内部模块、调用次序及 UMMU 实现以官方硬件资料为准。

建议着重讲解：

- UB Processing Unit：支持 UB 协议的处理单元。
- UB Controller：执行协议栈与事务转换。
- UMMU：地址映射与访问权限验证。
- Load/Store：同步内存访问。
- URMA：统一远端内存异步访问。
- Jetty：异步操作提交、通信关系及响应查询。
- UBFM：互联域的管理机制。

这些内容在 UB 2.1 的公开规范中均有定义。

[image](https://www.google.com/s2/favicons?domain=https://www.unifiedbus.com\&sz=32)

灵衢社区+1



### **4.3 UB Switch、资源池化与超节点拓扑**

[华为海外首发新一代算力底座：为世界提供新选择](https://images.openai.com/static-rsc-4/0ILiChp5mnmQwHeOMOmvwTQblIBVdDC9hmT4PuL3P_v4MjHqWlAnZplKdBYZG5rbZMbSgUu4Qj3GDEQOVH-A97HznTg6U94UFmuBicXpCbWwQyW0IUCwDiu5uolgX4sguZarbNa_isNDpdDqmaH8BopYG8DSnhC1sH8wRvhdCzo?purpose=inline)

[灵衢UnifiedBus超节点架构、网络协议和功能深入解析-电子工程专辑](https://images.openai.com/static-rsc-4/GlXJ1pHC9wetwS6pJF0IvOMo6wY7ZruA-51nCz5kBC5xP1WPIUFpGozAt79orOhuheX5ME7y7YEcAJ1e3-1J3SAkzhX2dopqiDZKS6v7w0FH_6LlzhL8K2csmoJZuoIYcNzu909h5A-GwV17Aex2kwDbc1V0MTE722xWT4foTEw?purpose=inline)

[APNet'21: Huawei Unified Bus: Towards Compute Native Networking | Bojie Li - 01.me](https://images.openai.com/static-rsc-4/oCt9DnjNNslAQWIIguNQtXr2HKgkYWgtQVA374FF0S27UcigPallUQnHn-BRZTZw2igiEBRSkuKUo5IXn9v7pYwcJf0eP-k7Of13REPY4Rcg2pfSXB9hRekrQ5F7ZKa7YfhtCAGzzpD3SWvi8bsALWTx3k04qRCDUmww8JObgqQ?purpose=inline)

12

建议从三个层次展开：

- **芯片级**：NPU、CPU、内存及 I/O 如何连接至 UB。
- **系统级**：计算节点、交换节点如何组成 UB Domain。
- **超节点级**：多个机柜、交换层级和资源域如何实现协同。

这一部分需要回答一个本质问题：**灵衢 UB 的资源池化能力与 CXL 内存池化有什么区别？**

不要重复 6.3 的 CXL 协议原理，而是从设备类型、访问语义、一致性范围、地址空间和组网能力进行比较。

### **推荐原始资料**

- [灵衢 UB 2.1 基础规范：系统架构](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/architecture/overview.html?utm_source=chatgpt.com)
- [灵衢 UB 2.1 基础规范：协议栈](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/architecture/protocol-stack.html?utm_source=chatgpt.com)
- [华为 Atlas A5 官方组网拓扑](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html?utm_source=chatgpt.com)
- [华为：以开创的超节点互联技术，引领 AI 基础设施新范式](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech?utm_source=chatgpt.com)

## **5. OISA 开放异构互联**

OISA 应该保留独立一部分，但篇幅可以比前面三种技术略短。目前能够获得的公开芯片微架构资料仍相对有限，不宜为了追求篇幅而虚构细节。

[�й��ƶ����ϲ�ҵ��鷢��ȫ���Ǹл���OISA Gen1.1Э�� - �й��ƶ� �� C114ͨ����](https://images.openai.com/static-rsc-4/bxKpyQy-dkW4P9A6rsi2QEwSaWHSghP1W0n8zfREbYB23TEGyGALOe_nDbvYKrWPO70idrvTuUuAXpAQLNcMwQpL1RnhuhQ_4AT8ccGOp8iLioLBZhyErz6-JSJjDM-cpwGgT6qQwMkxWcIg2Lv6yKmuRFjkT42emLwyVWV4bbI?purpose=inline)

[云脉芯联](https://images.openai.com/static-rsc-4/ADG9Knp_ZOh6xPgUk-8c0GagbUH7i-AbJkebtuVdc2VV9r_xNUtzvgBAMxRlk-qg-f0AxoDgRXOQvvlmpGaQM5nMf5-1JZ74bcHJgYro9DMmK9wc2rcXeWDkPnp9MESaBfRr-MMYbszqQ8cJ3DAU4PRfNSBH1ZOBUm_cONndD_c?purpose=inline)

### **5.1 OISA 协议体系与演进**

建议介绍以下发展节点：

- 面向国内 GPU/NPU 的开放互联需求。
- 2025 年 OISA 2.0 协议发布。
- 2026 年商用级 OISA IP Core 发布。
- 芯片、交换设备及整机生态建设。

OISA 2.0 规范提出了 1,024 个 AI 芯片的 Scale-Up 互联支持能力，但是仍需与实际完成互通验证的产品规模区分。

[image](https://www.google.com/s2/favicons?domain=https://www.oisa.org.cn\&sz=32)

全向智感互联+1



### **5.2 OISA IP Core 与端点数据通路**

OISA 2.0 核心规范中 Figure 2-1 展示了三层协议结构：

- Transaction Layer：事务生成、解析、地址映射及事务上下文管理。
- Data Layer：数据链路传输。
- Physical Layer：底层物理连接。

建议以此为基础跟踪同一个 4 KiB 远端访问的事务流程。

[image](https://www.google.com/s2/favicons?domain=https://www.oisa.org.cn\&sz=32)

oisa.org.cn



重点说明，对于一家 AI 芯片公司，集成 OISA IP Core 时需要解决什么问题：

- 片上 NoC 与 IP Core 的接口。
- 地址映射与权限管理。
- 请求队列与事务上下文。
- SerDes 与链路层集成。
- 与交换芯片的协议一致性验证。

### **5.3 OISA 交换互联与异构超节点**

这里最重要的不是罗列生态合作伙伴，而是分析：

不同 GPU/NPU 厂商的芯片接入相同网络后，除了协议互通之外，还需要哪些条件才能真正完成跨设备计算。

包括内存语义、驱动、运行时、同步机制以及 Collective Library 的配合。软件部分点到为止，将这些内容作为硬件互操作的必要条件。

### **推荐原始资料**

- [OISA 2.0 官方规范下载](https://www.oisa.org.cn/index.php/pdfdown/?utm_source=chatgpt.com)
- [OISA 2.0 核心技术规范 PDF](https://www.oisa.org.cn/wp-content/uploads/2025/09/%E5%85%A8%E5%90%91%E6%99%BA%E6%84%9FOISA%E6%A0%B8%E5%BF%83%E8%A7%84%E8%8C%83Version-2.0.pdf?utm_source=chatgpt.com)

# **五、统一的 Scale-Up 架构对比**

介绍完四条技术路线后，不建议再用大量表格重复前文内容。应该优先采用一张协议栈纵向对比图和一张超节点拓扑横向对比图。

## **1. 统一协议栈对比**

功能层级对照示意，并非严格的协议层一一映射。最终出版时需按各版本官方规范补全层名。

这张图要回答：各方案哪些层级具有相同功能，哪些部分属于不同的技术实现。

## **2. 统一网络拓扑对比**

宏观拓扑建议讲清楚以下四种主要形态，它们也是超节点规模扩展的重要基础。

**Full Mesh**

小规模直接互联

**Single-Tier Switch**

单层交换计算域

**Multi-Plane Fabric**

并行提升注入带宽

**Multi-Tier Fabric**

更大规模的分层互联

这里不要把某一种拓扑与某一种协议强行绑定。同一协议可能支持多种拓扑，而同一种拓扑也可能由不同互联协议实现。

重点比较：

- 单芯片 SerDes 数量与注入带宽。
- 单交换芯片 Radix 与交换容量。
- 网络 Bisection Bandwidth。
- 最短路径、最大跳数与超额订阅比。
- 多平面带来的带宽、冗余及硬件成本。

# **六、贯穿全文的两个仿真实验**

建议严格控制在两个实验：

- 实验一研究**微观数据通路与协议效率**。
- 实验二研究**宏观拓扑与大模型工作负载**。

两者正好对应本节的两个硬件架构层次。

## **实验一：远端内存访问与有效链路带宽**

### **实验目的**

回答三个问题：

1. 小报文情况下，协议开销如何影响有效带宽？
2. 为什么相同物理链路带宽的互联方案，其实际性能不同？
3. 如何通过增加 Outstanding Requests 隐藏访问时延？

### **实验一的模型与变量**

统一假设：

- 单方向链路速率：200 Gb/s。
- 每条链路具备相同物理速率。
- 对比不同封包开销、交换级数和 Outstanding 请求数量。
- 单独区分事务大小、报文载荷大小与链路传输大小。

实验中的核心数学模型：

\\[ \eta\_{\mathrm{packet}} =\frac{S\_{\mathrm{payload}}} {S\_{\mathrm{payload}}+S\_{\mathrm{overhead}}} \\]

\\[ B\_{\mathrm{effective}}\leq \min\left( B\_{\mathrm{link}}\eta\_{\mathrm{packet}}, \frac{N\_{\mathrm{out}}S\_{\mathrm{txn}}}{T\_{\mathrm{RTT}}}, B\_{\mathrm{HBM}}, B\_{\mathrm{NoC}} \right) \\]

公式中的协议开销必须包含所选实验层级的相关开销，不允许直接将某个协议头字段长度当作全部线上开销。

### **可视化 A：报文结构变化**

### **不同报文开销对小数据传输的影响**

64 B256 B1 KiB4 KiB

总开销 64 B

50.0%

Payload

总开销 32 B

66.7%

Payload

总开销 16 B

80.0%

Payload

协议及传输开销

有效载荷

交互式原理演示：16、32、64 B 为假设的总开销，不代表 NVLink、UALink、SUE 或 UB 的真实协议格式。

### **可视化 B：消息大小与传输效率曲线**

16 B 开销

32 B 开销

64 B 开销

解析模型示例曲线：载荷增大后，固定报文开销的影响逐渐降低。

### **可视化 C：远端访问流水线与有效带宽**

### **Outstanding 请求数量如何隐藏时延**

远端访问往返时延 RTT

**500 ns**

64 B256 B1 KiB4 KiB

达到 25 GB/s 理想链路带宽所需的最少在途请求数

# **49**

理想化带宽上界模型，尚未计入报文开销、排队、内存通路瓶颈与链路重传。

最终实验建议输出三张主图：

1. 小事务与报文合并后的结构及时间线。
2. 消息大小和有效链路带宽曲线。
3. Outstanding Requests 与有效带宽曲线。

不需要分别为四种协议编写四个实验。

## **实验二：MoE 专家并行与超节点拓扑扩展**

### **实验目的**

继续沿用全书统一的 **LLMSys-500B-A40 MoE** 参考模型。

解决一个更宏观的问题：当专家并行从 8 个 XPU 扩展到 16、32、64 个甚至 128 个 XPU 时，互联拓扑如何影响 MoE 的数据搬移和计算效率？

### **可视化 A：模型结构与专家分布变化**

专家分片示意：小色块代表专家组而非实际专家参数量。保持模型本身不变，改变专家的物理部署位置和通信域。

实验应采用全书已经确定的 Expert 数量、Top-K、Hidden Size 及激活精度，不另行定义一套模型参数。

### **可视化 B：Token Dispatch 与 Combine 数据流**

用 Token 颜色区分目标专家，并将 Dispatch、Expert Compute 和 Combine 分别对应到网络与计算时间。

对于均衡路由、专家均匀放置的简化情况，每个 XPU 的 Dispatch 和 Combine 合计远端发送数据量近似为：

\\[ V\_{\mathrm{remote}} \approx 2T\_{\mathrm{local}}k d\_{\mathrm{model}}b \left(1-\frac{1}{P\_{\mathrm{EP}}}\right) \\]

其中：

- \\(T\_{\mathrm{local}}\\)：每个 XPU 在该层路由的 Token 数。
- \\(k\\)：Top-K Expert 数量。
- \\(d\_{\mathrm{model}}\\)：隐藏维度。
- \\(b\\)：激活数据每元素字节数。
- \\(P\_{\mathrm{EP}}\\)：Expert Parallelism 的规模。

真实实验还需要考虑专家负载不均衡、路由元数据、事务聚合、接收端热点，以及是否存在专家复制。

### **可视化 C：网络规模与交换结构变化**

实验横轴统一采用：

\\[ P\_{\mathrm{EP}}\in\\{8,16,32,64,128\\} \\]

建议分别构建：

- 单层无阻塞交换拓扑。
- 多平面交换拓扑。
- 双层无阻塞拓扑。
- 双层有超额订阅的拓扑。

对每一种方案明确交换端口数、XPU 注入带宽、交换容量和网络 Bisection Bandwidth 的计算方法。

### **可视化 D：模型性能曲线**

最终实验应生成以下四条核心性能曲线，组合成一张 2×2 图：

单层 MoE 通信时延

链路有效带宽利用率

Token 吞吐扩展效率

P99 通信完成时延

受限交换拓扑

高带宽拓扑

仅展示建议的图表布局及比较维度，曲线是占位示意，并非已经运行仿真所得到的结果。正式文章必须使用实际仿真输出替换。

实验需要同时设置固定全局 Token 数和固定单 XPU Token 数两种场景，区分 Strong Scaling 与 Weak Scaling。

如果没有完整的排队和服务时间模型，就不要直接给出 P99 或 Goodput 的精确数值；需要计算这些指标时，应增加请求到达模型、专家路由负载波动及 SLO 约束。

此外，可以在实验讨论中简要说明同样的拓扑瓶颈如何出现在多模态模型、视频 DiT 和世界模型的序列并行、张量并行通信中，不必额外增加第三个实验。

# **七、重点推荐引用的硬件原图**

按照你的写作风格，我建议下列原图作为本节的必选或者优先选择项。

| 归属       | 推荐原图                                | 原始来源                                                                                                                                                      |
| -------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 参考基线     | NVSwitch Block Diagram              | [ZOMI AISystem](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/06DeepNvswitch.html?utm_source=chatgpt.com)                                |
| UALink   | 协议分层架构图                             | [UALink 官方资料](https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/?utm_source=chatgpt.com)                                       |
| UALink   | Accelerator-Switch-Accelerator 数据通路 | [UALink 1.0 规范](https://ualinkconsortium.org/specification/?utm_source=chatgpt.com) Figure 3-7                                                            |
| UALink   | Supported Topologies                | [UALink 官方白皮书](https://ualinkconsortium.org/wp-content/uploads/2026/01/UALink_White_Paper_Publication_Candidate_FINAL_VERSION.pdf?utm_source=chatgpt.com) |
| UALink   | Helios 72 GPU 系统架构                  | [AMD Helios](https://www.amd.com/en/products/rackscale-solutions/helios.html?utm_source=chatgpt.com)                                                      |
| SUE      | SUE Stack                           | [SUE 1.0](https://ocpprodweb4.opencompute.org/documents/ocp-sue-spec-final-pdf-1?utm_source=chatgpt.com) Figure 3                                         |
| SUE      | SUE Lite Stack                      | 同上 Figure 4                                                                                                                                               |
| SUE      | XPU NoC 与 SUE 接口                    | 同上 Figure 5                                                                                                                                               |
| Ethernet | LLR、CBFC、INC 架构                     | [Hot Chips 2025](https://hc2025.hotchips.org/assets/program/conference/day1/TU-HotChips-2025-Final-2025-08-25-v1.pdf?utm_source=chatgpt.com)              |
| 灵衢 UB    | UB Domain 系统组成                      | [UB 2.1](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/architecture/overview.html?utm_source=chatgpt.com) 图 2-1、2-2                      |
| 灵衢 UB    | UB 协议栈                              | [UB 2.1](https://www.unifiedbus.com/zh/docs/UB-Base-Specification-2.1.0/architecture/protocol-stack.html?utm_source=chatgpt.com)                          |
| 灵衢 UB    | Atlas A5 组网结构                       | [华为官方文档](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html?utm_source=chatgpt.com)                                                   |
| OISA     | 协议分层架构                              | [OISA 2.0](https://www.oisa.org.cn/index.php/pdfdown/?utm_source=chatgpt.com) 图 2-1                                                                       |

ZOMI 酱原来的 AISystem 中针对 NVSwitch Block、GPU XBAR、物理地址访问和交换机制的分析方式值得延续。

[image](https://www.google.com/s2/favicons?domain=https://infrasys-ai.github.io\&sz=32)

AI System



建议整篇文章控制在 **15–20 幅核心图**，其中：

- 约 60% 来自官方规范、厂商原图和技术会议。
- 约 15% 为统一架构与数据通路分析图。
- 约 25% 为实验曲线和模型结构变化图。

原图应保留来源、版本、图号和必要的版权信息，并检查出版引用权限。上述图片预览用于帮助定位候选素材，最终应从对应的一手资料提取并逐张核实。

# **八、给 Codex 的执行指令**

可以直接将下面内容与本次章节规划一起交给 Codex。

请基于上述《6.6 新型 Scale-Up 互联架构》章节规划，重新组织该节内容。

## 1. 写作主线

以 NVLink/NVSwitch 为统一参考基线，重点介绍 UALink、Scale-Up Ethernet、灵衢 UnifiedBus 和 OISA 四条技术路线。

全文围绕“计算核—片上 NoC—互联控制器—PHY/SerDes—Switch—目的端点—HBM”展开，使用同一个 4 KiB 远端内存访问案例串联不同技术。

宏观架构和微观数据通路必须相互对应。

## 2. 技术要求

- UALink 更新至 Common 2.0，并介绍最新 DL/PL、Chiplet 和管理规范。
- 明确 SUE、SUE-Lite、SUE-T、ESUN、UEC 的技术边界。
- 深入分析 SUE IP 与 XPU NoC 的接口、事务合并、可靠性和流控。
- 以 Broadcom Tomahawk Ultra 为实际交换芯片案例，引用 Hot Chips 2025 原始技术图。
- 灵衢采用 UB 2.1 最新公开基础规范，重点解释 UB Controller、UMMU、Load/Store、URMA、UB Switch 和 UB Domain。
- OISA 采用 2.0 规范及公开 IP Core 资料，区分协议能力和实际产品实现。

## 3. 图形要求

每种技术从协议分层、端点控制器、交换结构、系统拓扑四个维度进行分析。

优先引用官方规范、Hot Chips、厂商产品资料和原始技术白皮书中的图形，不自行重绘已经存在的真实硬件架构图。

对于未公开的硬件内部实现，明确标记信息缺失。禁止将推导出的逻辑框图标注为真实芯片微架构。

统一采用白色或透明背景，减少装饰性图标和重复流程图。

## 4. 仿真实验

全文仅保留两个实验，并融入对应正文。

实验一：远端内存访问与有效链路带宽。输出报文结构变化图、请求流水线图、消息大小与带宽曲线、Outstanding Requests 与带宽曲线。

实验二：基于全书 LLMSys-500B-A40 MoE 参考模型，分析专家并行规模与超节点互联拓扑。输出专家部署变化、Token Dispatch/Combine 数据流、拓扑变化以及通信时延、实际带宽利用率和扩展效率曲线。

所有实验使用可复现代码生成图形。严格区分厂商公开指标、实验输入假设、解析性能上界及仿真结果。不得编造实测性能。

## 5. 写作与交付

遵循 LLMSys 已有章节规范，先更新 PLAN 和 reference.md，完成资料和原图核查，达到 READY 后再修改 main.md。

不重复 6.2 的物理层原理、6.3 的 PCIe/CXL 协议，以及前文 NVLink/NVSwitch 的详细发展历史。

控制篇幅，减少表格。重点通过真实硬件架构图、拓扑图、数据通路和实验曲线解释技术差异。

## **九、最终建议**

我建议这篇文章的篇幅分配如下：

技术体系与统一分析框架

10%

UALink

20%

Scale-Up Ethernet

30%

灵衢 UnifiedBus

20%

OISA

10%

统一比较与拓扑扩展

10%

其中两个实验包含在相应正文篇幅中。

我对这一节最核心的建议是：

**不要将 6.6 写成 NVLink 竞争对手的技术百科，而要写成一篇关于新型 AI 互联控制器、交换芯片及超节点架构设计取舍的技术文章。**

让读者读完后，能够站在一家 AI 芯片公司的角度，理解集成一种 Scale-Up 互联 IP 需要怎样的片上硬件、怎样的交换网络，以及为什么这些硬件设计最终会影响大模型的运行效率。

本次已核查附件及上述公开技术资料，但第六章线上目录未能成功读取，因此与 6.5 的具体内容边界还需要在 Codex 执行 Gate 1 时结合现有仓库确认；两个实验也属于设计规划，尚未执行完整仿真。