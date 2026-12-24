<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.5 NVLink 与 NVSwitch

**本节应以 2016—2026 年 NVIDIA 的 Scale-Up 技术演进为核心案例，系统讲解高速互联协议、互联控制器、交换芯片、网络拓扑与超节点架构的协同发展。**

它不应该只是一篇 NVLink 技术介绍，也不应该只是一篇 NVSwitch 芯片分析，而应该成为整本 LLMSys 中关于 **AI 加速器 Scale-Up 硬件架构**的核心章节。

与前后章节建立清晰的知识边界：

- **6.1 网络负载**：大模型需要传输什么数据。
- **6.2 物理层**：数据如何转换为高速物理信号。
- **6.3 PCIe 与 CXL**：通用互联控制器与交换芯片。
- **6.4 NVLink 与 NVSwitch**：面向大模型的高速互联、专用交换网络与超节点。
- **后续章节**：UALink、SUE、UB、OISA 等其他 Scale-Up 技术，以及 Scale-Out 网络。

建议本节保留原标题《NVLink 与 NVSwitch》，内部围绕四条技术主线展开：

| 技术主线        | 核心问题                        |
| ----------- | --------------------------- |
| NVLink 协议   | 数据如何在芯片之间传输？                |
| NVSwitch 芯片 | 数据如何交换、路由和归约？               |
| Scale-Up 拓扑 | 如何组织大量 GPU 并实现高带宽互联？        |
| 超节点架构       | 如何将计算芯片、交换芯片和物理链路组织成完整计算系统？ |

## **二、全文技术主线图**

建议将下面的架构演进图作为文章开篇的总览图，再通过后面的章节逐层展开。

从协议到交换芯片，再到系统拓扑的协同演进。图中省略部分交换平面与连接，正式产品拓扑见后文原图。

全文贯穿一个核心案例：**GPU A 读取 GPU B 中的一段 4 KiB 数据。**

从 GPU 内部的数据通路开始，经过 NVLink Controller、PHY、交换芯片、物理拓扑，再扩展到 NVL72 超节点。

这样能够将宏观架构和微观硬件原理真正串联起来。

## **三、完整章节目录**

以下目录可以直接作为 Codex 编写 `PLAN.md` 的基础。

### **1. NVLink 与 NVSwitch 技术演进**

- 1.1 从单 GPU 到多 GPU 计算系统
- 1.2 NVLink 与 NVSwitch 的协同演进

### **2. NVLink 协议与控制器架构**

- 2.1 NVLink 1—6 的协议与链路演进
- 2.2 NVLink Controller 硬件架构
- 2.3 跨 GPU 访存与数据通路
- 2.4 NVLink Network 与 NVLink-C2C

### **3. NVSwitch 交换芯片架构演进**

- 3.1 第一代与第二代 NVSwitch：交换网络与端口扩展
- 3.2 第三代 NVSwitch：SHARP 与网络内计算
- 3.3 NVLink 5 与 NVLink 6 Switch：机柜级交换芯片
- 3.4 交换芯片内部数据通路与容量分析

### **4. Scale-Up 网络拓扑演进**

- 4.1 GPU 点对点直连拓扑
- 4.2 单级与多级交换拓扑
- 4.3 并行交换平面与全互联拓扑
- 4.4 拓扑性能指标与仿真分析

### **5. 从计算节点到机柜级超节点**

- 5.1 DGX-1、DGX-2 与 DGX A100
- 5.2 DGX H100 与跨节点 NVLink Network
- 5.3 Blackwell GB200/GB300 NVL72
- 5.4 Vera Rubin NVL72 与异构超节点

### **6. Scale-Up 架构与大模型性能**

- 6.1 模型通信模式与物理拓扑映射
- 6.2 LLMSys-500B-A40 MoE 仿真分析
- 6.3 超节点扩展与硬件设计权衡

建议控制各部分篇幅：

技术演进概述

8%

NVLink 协议与控制器

22%

NVSwitch 芯片架构

25%

Scale-Up 拓扑

20%

实际超节点系统

15%

模型与性能分析

10%

# **四、各部分详细写作规划**

## **1. NVLink 与 NVSwitch 技术演进**

### **1.1 从单 GPU 到多 GPU 计算系统**

以大模型计算系统的规模变化作为切入点，说明为什么计算、存储与互联必须共同演进。

[Nvidia 699-2H403-0201-701 Tesla P100 SXM2 16GB HBM2 Refurbished](https://images.openai.com/static-rsc-4/wQ0xSJoNp-pPLbxZwb58gSsi0RBBdSyZepk11wDw6E6xyq6a07wGqBxPNPBsw61H8ybv0jDWojJ6TbjvQYG0sjpo0fvmOzn-Jzp9sTZPAn950wmabXrNJ3dNyjaxFHaImfpSRTYg0UYbGCI7S6WUR6WTxEYi3aU8MEhhXHPdOhE?purpose=inline)

[Building the World's Largest GPU | PPTX](https://images.openai.com/static-rsc-4/HHfATfZrjBLPGWc3YlvLioJr5UnIGnHnkDwT4M74FOVfZAlELRuH8AH9wEGO9tnNfBtijuX3X9STX_7fPop0m8h_d7_HONo8wKZyHKg9rfVdxK5u5F7jKeEwvo5TqTpwHjBPxAPr18lZLKCXPpNt-wS_yIzlupKu3YG_ImQBfhk?purpose=inline)

[NVIDIA’s 80-billion transistor H100 GPU and new Hopper Architecture will drive the world’s AI Infrastructure | HardwareZone Singapore](https://images.openai.com/static-rsc-4/1tXmrAQZN_tueElVjSySvYwK4Vp5b7M0J_xacd1Bm_BDOn3iNC8EuPnIUyjFJPstprJ1db8VKD2aalBZeis2cHYUuP7L3M0tOjxk480wSfuUQljw9iIG466enbPqlLIsLZHI5VPy6852QhLHTNg9vUGzoF3MBTc5RuRTRRh8tdY?purpose=inline)

[NVIDIA Vera Rubin 平台：可擴充 AI 推理的首選 AI 平台 | NVIDIA](https://images.openai.com/static-rsc-4/BVvTkBpETmyIpznBs3hFN0THS_eAdAIgqHmp_cz4hRw7EspyyRv-Fo4zfItlYgx7y12xm8S3fiRE7YzOyNd4M2XtYe5CKV6mapV2nj5MWrMUb4t1k3qjgHJPhl3FR1m8wa9wHulvdpQ8mYYywyVDlX2Wfx_VtrsRAqbWXCpwuck?purpose=inline)

8

围绕三个阶段展开：

- GPU 芯片：计算与存储集中在单颗芯片。
- GPU 节点：多颗 GPU 通过高速交换网络协同计算。
- GPU 超节点：整个机柜成为紧耦合的计算单元。

不需要重复第五章的 GPU 微架构。

### **1.2 NVLink 与 NVSwitch 的协同演进**

全文只需要一张完整的代际参数对照表。

| 时间      | GPU 架构    | NVLink | Link/GPU | 双向带宽/GPU           | 交换芯片            | 典型系统     |
| ------- | --------- | ------ | -------- | ------------------ | --------------- | -------- |
| 2016    | Pascal    | 1      | 4        | 160 GB/s           | 无               | DGX-1    |
| 2017–18 | Volta     | 2      | 6        | 300 GB/s           | 第一代             | DGX-2    |
| 2020    | Ampere    | 3      | 12       | 600 GB/s           | 第二代             | DGX A100 |
| 2022    | Hopper    | 4      | 18       | 900 GB/s           | 第三代             | DGX H100 |
| 2024–25 | Blackwell | 5      | 18       | 1,800 GB/s         | NVLink 5 Switch | NVL72    |
| 2026    | Rubin     | 6      | 36       | 3,000–3,600 GB/s\* | NVLink 6 Switch | NVL72    |

注：Rubin 不同版本的官方产品页面及技术材料存在 3.0 TB/s 与 3.6 TB/s 两种规格口径。实验应绑定具体资料版本，而不是将两套规格混用。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+2

### **NVLink 十年带宽发展**

0 GB/s850 GB/s1700 GB/s2550 GB/s3400 GB/s201620172020202220242026

Rubin 采用 3.0 TB/s 产品规格口径绘制。

**本部分必选原图：**

[How to Think About GPUs | How To Scale Your Model](https://images.openai.com/static-rsc-4/8mSSlm3t-JhRETbuha5QA2vrP553QR71QPyA_9BdPYfdFKenyQJt4n6FadaHsSmdeTh5LRUGPqylpUiAWvKMURb9-3fBZ8Si0M3i9lwhGJpM-0KjNIb8NBXW4MaOQas1c8ndbzEUw9fgs-18J24eRe9Ir87H9AppZx5A1GKopBk?purpose=inline)

[jax-ml.github.io](https://jax-ml.github.io/scaling-book/gpus/?utm_source=chatgpt.com)

[NVIDIA Hot Chips 2022：NVSwitch 与 NVLink Network，第 4—5 页](https://www.hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf?utm_source=chatgpt.com#page=4)

这是非常适合全文使用的一份 NVIDIA 原始技术材料，可以在此基础上补充 Blackwell 与 Rubin 两代架构。

## **2. NVLink 协议与控制器架构**

### **2.1 NVLink 1—6 的协议与链路演进**

这一小节需要讲清楚 NVLink 每一代带宽提升的硬件原因，而不是只介绍 160、300、600、900 GB/s 等数字。

NVLink 2—4：Lane 数量与链路带宽的变化

NVLink 2 / Volta

8 Lane / 单向25.78 Gb/s / Lane6 Links / GPU

NVLink 3 / Ampere

4 Lane / 单向50 Gb/s / Lane12 Links / GPU

NVLink 4 / Hopper

2 Lane / 单向100 Gb/s / Lane18 Links / GPU

三代 Link 的有效双向带宽均约为 50 GB/s，但通过提高 SerDes 速度，减少每条 Link 所需的 Lane 数量，从而提高 GPU 互联端口密度。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog

重点解释：

- PHY Lane、Sub-Link、Link 与 GPU Port 的关系。
- NVLink 1—4 如何通过提升 Lane 速率与 Link 数量增加带宽。
- NVLink 5 如何提升每个 Link 的容量。
- NVLink 6 如何进一步扩展 GPU 连接能力。
- 协议语义、地址转换、可靠性和可扩展性的变化。

这里应延续 6.2，但不再重复 NRZ、PAM4、FEC 的基础原理。

### **2.2 NVLink Controller 硬件架构**

**必须保留真实的 GPU 内部架构图与协议控制器原图。**

[Unveiling The Evolution of NVLink](https://images.openai.com/static-rsc-4/OzaXXbQyUzzF5WFViUTSQxPfaGmKTIO0luczO-QOrcNE_wPZIKYYpH7tNhszrLc4l1SvD1jzz_MIMTVhtVp21TKuMHxgmICPYsWkRVHbolCbOiS0bTwMYYRgGnk8tiuqbufpNcM41cLlLc91EhSOSOdvWW6fsS_fNd_OVnP_t28?purpose=inline)

**NVLink 1 协议控制器原图**

说明 Transaction Layer、Data Link Layer、Physical Layer 及 PHY 之间的关系。

[Pascal GP100 白皮书，第 36 页](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper-v1.2.pdf?utm_source=chatgpt.com#page=36)

[OGAWA, Tadashi (@ogawa_tter) on X](https://images.openai.com/static-rsc-4/NloSck6O6lj3BlvR4uaCp_NEVpY4c1M6OixgBjp20a1HQBF2F3SCFXHotNALXcyAHRfwV_X4vEo7L7DlNtXvoJ4dwGA_ziO4crbduhHv9NO-8zvNCYimve230kiFD6HxIm0ycjftZ2YHtWsPQS6LqaCUwjlqgvuYCvag3fd3hOs?purpose=inline)

**Volta GPU 内部互联原图**

解析 SM、GPC、Copy Engine、XBAR、Hub、L2、HBM 和 NVLink 的连接。

[Hot Chips 2018，第 4、6、11 页](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf?utm_source=chatgpt.com)

[GPUs and HPC | RT Computation/Communication](https://images.openai.com/static-rsc-4/7jjFXxXYdZI4TvR0WEEtVIM0diq7_v80miPICjCFxY7xRQqmPgBUYK31TNDJj19r_7y9okHxhvQM9gGSH-s5B_rwhv8_AjhrPXNxQk-GTpf47NX1xSi6CvZ19GTn-c-o14dK6gz9gzucOjRbgSfsjl7nqT9mXcsT7NQ00-e2COI?purpose=inline)

**Hopper NVLink Port Interface**

重点分析 L2 与 NVLink Port 接口之间的访存语义。

[Hot Chips 2022，第 3 页](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf?utm_source=chatgpt.com#page=3)

建议围绕控制器的四类硬件功能组织文字：

1. 事务处理：Read、Write、Atomic、Request/Response。
2. 流控与调度：Virtual Channel、Link Aggregation、Outstanding Transaction。
3. 可靠性：CRC、Replay、错误处理。
4. 物理收发：编码、Lane 对齐、SerDes。

早期 Pascal 白皮书已经公开了相关协议层次与部分报文组织机制，可用来解释基本设计原理。

[image](https://www.google.com/s2/favicons?domain=https://images.nvidia.com\&sz=32)

images.nvidia.com



但不要将早期的 Flit 大小、CRC 位数和组织方式直接推广至所有后续代际。

### **2.3 跨 GPU 访存与数据通路**

延续 6.3 的 4 KiB Remote Read 案例，画出一张完整的硬件事务数据通路图。

逻辑硬件数据通路示意，省略代际特定的缓存、地址处理、报文拆分及排序机制。

这一小节必须解释：

- 请求由谁发起？
- 地址在哪里被处理？
- NVLink Controller 如何组织事务？
- NVSwitch 如何识别目的 GPU？
- 数据在远端 GPU 的哪个硬件模块被读取？
- 数据如何返回请求端？
- 为什么需要足够多的并发请求才能达到峰值带宽？

注意：4 KiB 是此次示例的总传输量，不代表 NVLink 存在一个固定大小为 4 KiB 的物理报文。

### **2.4 NVLink Network 与 NVLink-C2C**

这部分应区分三类访问方式：

[GPU详解：NVSwitch基础和原理剖析-电子工程专辑](https://images.openai.com/static-rsc-4/4PzXfCVwTfO2xgaCVcm07Fun0fLB2qWXyrnkrHocMX8Ommi-2lC1eyZzRSWEZ6xymXUZhYKPPxpaw_TBPb1Z1LLNW28tj8PS5rcHNa6iVy7evgxmwU1o4wJ2ei6VJTR-z9Bja6lth8KqWTXukT3_EAf1LjHZCIQJU_fP4yhWb3A?purpose=inline)

**GPU-GPU NVLink**

GPU 之间高速数据传输与远端存储访问。

[NVIDIA Grace Hopper Superchip Architecture In-Depth - Technical Blog - NVIDIA Developer Forums](https://images.openai.com/static-rsc-4/fK905yth7nUgddbV_nAn8IxlrParQ2-9lKXDLOtwBJdP0EHhFkZLxRfkhgMooonh48cANm4GBeYzVz3OaY6Q5-X4MfTAoJk-SXO3lAAv05nQQM9YuAnpLMMl9rBMnr5rEmNNHiLycEab2Ur2GaVwGFYre1ypKmw7N-DZjQvDE_k?purpose=inline)

**NVLink-C2C**

CPU/GPU 或其他芯片之间的紧耦合互联与相关一致性机制。

另外，Hopper 引入 NVLink Network，通过新的网络地址空间与地址转换机制支持跨计算节点通信。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



不应该将 Peer Memory Access、统一地址空间、Cache Coherence 与物理共享内存混为一谈。

## **3. NVSwitch 交换芯片架构演进**

这一部分是全文最核心的硬件架构内容。

### **3.1 第一代与第二代 NVSwitch：交换网络与端口扩展**

#### **第一代 NVSwitch（2018）**

[Inside The World's Largest GPU: Nvidia Details NVSwitch | Tom's Hardware](https://images.openai.com/static-rsc-4/8DY0p3umnn70xdDWNY6siQ8OECsO40ns6GO2QiNu1G5nnUe_SLlH71wjxVLsE1bjZ299TUc9D1Sdxxs04U7RKaTAQf2vKrVqxPio4Vk9U-L7FXN1szXtqDc4WuxZ9Sp1rXQSNgDMVdfg3pfFIocdCs8ek3p-FJyNfgcU95Y4TzQ?purpose=inline)

[Inside The World's Largest GPU: Nvidia Details NVSwitch | Tom's Hardware](https://images.openai.com/static-rsc-4/szEtKL4PGQxNlFKPdpYh6BIQdzK8_IYv-FOV5cg5OuEFsCtlDDo4ApKB1gqFFth8jJavioFZuBmvCYyMoZ29cJzHG9wIi1N9BkC73x_084sbUtsmZBlF0KwMnw20rFZWPMV6nAamMpkVzeJwlWyx6oUjWcNLGPxqTC1ukSaL7g4?purpose=inline)

[GPU详解：NVSwitch基础和原理剖析-电子工程专辑](https://images.openai.com/static-rsc-4/KN8R9RnA8OiUCYdiLlXUulKrzOr5eu_HIB96QyAoL3gbU01w4O4hfqN7lkTX1w63js5rbAn9b2PSZVu-a1UbKSLsZvQu-1qK7NV31k0gEdFiaLpwlyvhQut_G0u15R7TmusN72bkY2nUdM1RlMRWRuQgzpF0hZxc5QRXzZ_WKM4?purpose=inline)

4

必须详细解析第一代 NVSwitch 的真实芯片结构：

- 18 个 NVLink 端口。
- 18×18 Crossbar。
- PHY 与 Port Logic。
- Management 与 PCIe 管理接口。
- 报文分类、路由、流控及缓冲分配。

第一代产品的关键价值，是将 GPU 之间的连接抽象为高带宽交换网络。

[image](https://www.google.com/s2/favicons?domain=https://www.old.hotchips.org\&sz=32)

old.hotchips.org



**原始材料：**

- [Hot Chips 2018，第 9 页：芯片 Floorplan](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf?utm_source=chatgpt.com#page=9)
- [第 10 页：18×18 Crossbar 架构](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf?utm_source=chatgpt.com#page=10)
- [第 12 页：可靠性及 Port Logic](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf?utm_source=chatgpt.com#page=12)

#### **第二代 NVSwitch（2020）**

[Figure 2 - from DGX-A100 Face to Face DGX-2—Performance,](https://images.openai.com/static-rsc-4/NFWi84PDfHXydknEiM3i0No2VseXlOKLx6iUw3eoWU2mCJ6z5aHoaR9LSnDuBr_IoYsQLl16zpl93CTBBy0XNjediNQo3jXKywyNPyz92Qh8rGZj02Z44j88WDbBnu04QLS3njYTFDEwnZ68kKDmnv86oWB8WsAVf3968aQKltY?purpose=inline)

[DGX Details · GPUInspector.jl](https://images.openai.com/static-rsc-4/oBDN-c_XjDmKDIQJlfvqHlyMhxDofqmACQOxTCLtWrNk5HIRoGBC3T6fTNA-ofh5TnS7Kkg3pxTwLAJxWjIobaoHeUqalnLEoH-gPRusx0xGWyskEGKlEqR9MiZKBG7P_wzx0ORpX6S8ra79QK1DAUL-X4X6Dr3seuiImy4YCNc?purpose=inline)

[NVIDIA Fabric Manager — NVIDIA Fabric Manager](https://images.openai.com/static-rsc-4/O5c1HBLyCZktTfPKLYF5UGRSdb_zDoo4k4ETZpM4udbKBrPQSx5LDCKHQdYd6NeAy9qndyen9pIp54Q1e5RLCHT0A4Vk5oJ7ob92L6p5hZtFFqHn63Vtsz5enlrmmkCSZq-o0cjF-MkpxQ3ryzMtMQtUmKPJCULkz0XfKpWmlho?purpose=inline)

7

第二代重点讲解：

- 18 端口扩展至 36 端口。
- 随 NVLink 3 演进提升 PHY 密度。
- 交换容量增加。
- DGX A100 多交换平面的连接方式。

**原始材料：**

- [GTC 2020 Ampere Architecture，第 34—35 页](https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf?utm_source=chatgpt.com#page=34)
- [DGX A100 System Architecture，Figure 9](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/dgx-a100/dgxa100-system-architecture-white-paper.pdf?utm_source=chatgpt.com#page=12)

对于没有找到的第二代 ASIC 详细内部 Block Diagram，不应该将第一代的 Crossbar 图直接改成 36×36 并称之为原始架构。

### **3.2 第三代 NVSwitch：SHARP 与网络内计算**

[NVLink-NVSwitch-DGX | The interconnection of AI Era|Happy Life](https://images.openai.com/static-rsc-4/j4tg7Dd9wctGxrnhhU-Pm-IKZ0q7Elzd_HA8aZU3z4hejgeko8McvUut_hFpKJI2-zsuZEC2HzLDXOfPY-6Ea-W4Q95g-0xlIB3VaaSD2__pQXOIVRBtWp3JOBUx-uV0g8bNZtXtLcGQqbA9VBe_EYLsEAbbv3UlruMdjtAxHgw?purpose=inline)

[zhifeiding.github.io](https://zhifeiding.github.io/programming/history/2024/02/25/NVLink-NVSwitch-DGX-the-interconnection-of-AI-Era/?utm_source=chatgpt.com)

第三代 NVSwitch 是架构上的重要转折点。

除了 64 个 NVLink 端口，交换芯片还引入 SHARP Controller、Reduction ALU 和嵌入式 SRAM，使部分归约操作能够在交换网络中执行。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



**必选原图：** [NVIDIA 第三代 NVSwitch 官方文章，Figure 4](https://developer.nvidia.com/blog/upgrading-multi-gpu-interconnectivity-with-the-third-generation-nvidia-nvswitch/?utm_source=chatgpt.com)

建议在原图的基础上补充两条不同数据通路。

普通转发

SHARP 归约

概念性数据流对比，不代表某种 NCCL 集合通信算法的完整实现。

重点说明：

- 普通 Packet 经过哪些交换模块？
- SHARP 事务如何被识别和处理？
- ALU 可以执行哪些归约运算？
- SRAM 存储什么中间状态？
- Multicast 为什么可以减少源 GPU 的重复传输？

SHARP 不需要独立成为一个二级目录，放在第三代 NVSwitch 的架构演进中更自然。

### **3.3 NVLink 5 与 NVLink 6 Switch：机柜级交换芯片**

#### **NVLink 5 Switch（Blackwell）**

[How Nvidia Blackwell Systems Attack 1 Trillion Parameter AI Models](https://images.openai.com/static-rsc-4/RYFcqCdzqTkLCSxZw9I6AJJ78ieP1F2j5jPAu1CeGY9EO1Cy3CtKRHxwXTzrjm6KmmbnxBbtbAZMQinsbBHZxorrMEW9XK8VluUcTwkTDOgycDhTAUa7waEhlWUXO4uh3fAskRJNVEmIbmJm1B6UbEdZhcGvYJGmGE0mZrP94lc?purpose=inline)

[nextplatform.com](https://www.nextplatform.com/ai/2024/03/20/how-nvidia-blackwell-systems-attack-1-trillion-parameter-ai-models/1659827?utm_source=chatgpt.com)

这张原图必须加入正文，因为它清楚展示了 Blackwell 交换芯片的芯片级布局。

NVIDIA 公开资料披露了 72 端口、500 亿晶体管、7.2 TB/s 双向聚合带宽，以及 3.6 TFLOPS FP8 SHARP 计算能力。

[image](https://www.google.com/s2/favicons?domain=https://s201.q4cdn.com\&sz=32)

s201.q4cdn.com



**原始材料：** [GTC 2024 Keynote，NVLink Switch Chip 页面](https://s201.q4cdn.com/141608511/files/doc_events/2024/Mar/18/nvidia-gtc-2024-keynote.pdf?utm_source=chatgpt.com#page=16)

应结合图中的 SerDes、Port、Core Logic、Management Logic 分析机柜级交换 ASIC 的设计。

#### **NVLink 6 Switch（Rubin）**

[Desmontando NVIDIA Vera Rubin: la anatomía de la nueva supercomputación de IA](https://images.openai.com/static-rsc-4/FBfQvCE6V3lzd5yhdsSqQgPub4hkjEeLZSwh2S_o7E_lU62SL_m19ieTSBkCnoKi9ByHgU2OeHDK5eFcht9GMwIA7GbAWnHUoTU_YCExQq-O1xiFdsy1gomUWLnYHWxNDSOHgmAKdTYcqLokUjUtApn9-3TjUqhvixH9qlQ7374?purpose=inline)

[NVIDIA Holds Berlin GTC](https://images.openai.com/static-rsc-4/l8X0A5k-dqDl8FjXGjIBqBOV1S8_BDCN6pfxAp2P4ZD7U_9L8mvyTvU0GZQ2sHnGAfjuGU79h_iPY9P2yhVtKXH66PxzwpIaDF7yGlvunhYMcPneD9XVa9C9tppqEiXDlblpHdaQggrfjkQZ9pLxfnXOI3YKtwgzJkiiKHG4f5x_Ok60ztTBm9DDpRkvrS-K?purpose=inline)

[NVIDIA Rubin Is The Most Advanced AI Platform On The Planet: Up To 50 PFLOPs With HBM4, Vera CPU With 88 Olympus Cores, And Delivers 5x Uplift Vs Blackwell](https://images.openai.com/static-rsc-4/qsC_Fc17JUoDuer4XUK97axClfpeajGvdwFY5cmJLWrjJs2upJ1Y9wd9IMjmVERV-vWiCViPOAhs67B2LAlTJiQc7k5N1gqtkUYmD6oRUK7wefSQk6bAvyKXJ_xnmh182C7NjdQwD_e-yaG3ujhtZT75uimeIichZqSDBdZmOFE?purpose=inline)

4

Rubin 系统采用 9 个交换托盘，每个托盘包含 4 颗 NVSwitch ASIC，每颗 ASIC 提供 72 个 NVLink 6 端口。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA DGX VR NVL72 User Guide



**原始材料：**

- [Inside the NVIDIA Vera Rubin Platform](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/?utm_source=chatgpt.com)
- [DGX Vera Rubin NVL72 Hardware Guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html?utm_source=chatgpt.com)

当前公开资料能够支持产品级、端口级、交换托盘级分析，但本次没有找到可与第一代或第三代 NVSwitch 同等详细的 NVLink 6 ASIC 内部 Block Diagram。因此不要自行编造其内部调度器、Buffer SRAM 容量或交换网络实现。

### **五代 NVSwitch 端口规模演进**

第一代 · 2018

18

第二代 · 2020

36

第三代 · 2022

64

NVLink 5 Switch · 2024

72

NVLink 6 Switch · 2026

72

各代 ASIC 最大公开端口数，不等同于特定系统实际使用的端口数量。

### **3.4 交换芯片内部数据通路与容量分析**

在本小节将不同代际的交换芯片抽象为通用硬件模型。

Ingress PHY → Port Logic → Buffer/Flow Control → Switch Fabric → Egress Port Logic → PHY。

同时展示三种流量场景：

独立端口

出口竞争

网络内归约

正常并行交换、多个输入竞争同一输出，以及支持的归约操作三种逻辑场景。

建立简单的端口带宽模型。若 ASIC 具有 \\(P\\) 个全双工端口，每端口单向带宽为 \\(b\\)：

\\[ B\_{\mathrm{ingress}}=Pb \\]

\\[ B\_{\mathrm{egress}}=Pb \\]

\\[ B\_{\mathrm{aggregate,bi}}=2Pb \\]

同时说明：Non-blocking 不意味着不存在拥塞。如果多个输入同时向一个输出传输数据，仍然受到输出端口带宽的限制。

## **4. Scale-Up 网络拓扑演进**

这是区别于一般 NVLink/NVSwitch 技术介绍的重要新增内容。

### **4.1 GPU 点对点直连拓扑**

[GPU与GPU 通过NVLink连接](https://images.openai.com/static-rsc-4/UE90_RcD8iAjulyEm5npGdDYDHF7FB4vcBBzE8EJINAXxMbDJcXLKuCe4qtESEKtBcpCQx4mC8v-drE3sRHCMwymwJbLhibI_F_BvZ2O6EBxYLrxajp3ox-5kje8aEQoJOFXWvd3I5pQ6-5YZSzOROSXTsPEP64jjhZrkCyBMJs?purpose=inline)

[jaeaiot.com](https://www.jaeaiot.com/news/detail/74.html?utm_source=chatgpt.com)

使用 DGX-1 的 Hybrid Cube-Mesh 原图分析：

- GPU 邻接关系。
- Link 数量与带宽分配。
- 直接连接与非直接连接。
- 多 GPU 协同通信时的物理路径。

[DGX-1 System Architecture 官方白皮书](https://images.nvidia.com/content/pdf/dgx1-system-architecture-whitepaper1.pdf?utm_source=chatgpt.com)

这里应注意：非直连 GPU 之间的通信不能默认由中间 GPU 自动执行透明硬件转发。如果需要中继搬运，必须明确说明软件或硬件所提供的具体机制。

### **4.2 单级与多级交换拓扑**

**单级交换**

GPU A → Switch → GPU B

**多交换跳**

GPU A → Switch A → Switch B → GPU B

重点使用 DGX-2 双 Baseboard 的原始拓扑图作为案例。

[Building Bigger, Faster GPU Clusters Using NVSwitches](https://images.openai.com/static-rsc-4/0kZwrpBtNpTJMoasylFIS6VQAgE0U2pGS0Mj5hR9ZrNSOgTaKZUwLvRRcfoXtzmCejsPtm827rY5fOkv17FrzLCyV8OaJuhQFEA-PWaxlqtfijetWE3nbbkR_a4gyxf75YsHAVQMlwXH9PcRQhF0v-0Z1iHENgs0egzV6t-U5j4?purpose=inline)

[nextplatform.com](https://www.nextplatform.com/2018/04/13/building-bigger-faster-gpu-clusters-using-nvswitches/amp/?utm_source=chatgpt.com)

[DGX-2 NVSwitch Technical Overview](https://images.nvidia.com/content/pdf/nvswitch-technical-overview.pdf?utm_source=chatgpt.com)

DGX-2 的 12 颗 NVSwitch 分布于两块 Baseboard，可以直观展示节点内部同板访问和跨板访问之间的差异。

### **4.3 并行交换平面与全互联拓扑**

使用 DGX A100、DGX H100 与 NVL72 对比，重点说明并行交换平面。

并行交换平面抽象模型：每个 GPU 连接多个独立交换平面。NVL72 在相同思路下扩展端点和交换 ASIC 数量。

在简单的单级并行交换拓扑中，假设：

- GPU 数量为 \\(N\\)。
- 每 GPU 具有 \\(L\\) 条 NVLink。
- NVSwitch 端口数为 \\(P\\)。
- 每条 Link 单向带宽为 \\(b\\)。

当每颗 GPU 以一条 Link 接入每个独立交换平面时：

\\[ P\geq N \\]

\\[ N\_{\mathrm{switch}}=L \\]

\\[ B\_{\mathrm{GPU,uni}}=Lb \\]

\\[ N\_{\mathrm{links}}=NL \\]

这一模型可以很好地解释 Blackwell、Rubin NVL72 的物理架构。

需要说明，这只是特定单级全互联结构的推导，并非所有 NVSwitch 系统都满足上述一一对应关系。

### **4.4 拓扑性能指标与仿真分析**

应集中讲清楚六个指标：

| 指标                  | 硬件含义               |
| ------------------- | ------------------ |
| Radix               | ASIC 的物理端口规模       |
| Hop Count           | 数据经过的交换级数          |
| Injection Bandwidth | GPU 的端点注入容量        |
| Bisection Bandwidth | 划分网络两侧的截面容量        |
| Oversubscription    | 下行与共享上行容量之间的比例     |
| Non-blocking        | 交换网络对合法流量组合的并行交换能力 |

这一小节安排**实验一：历代 Scale-Up 拓扑与通信性能**。

## **5. 从计算节点到机柜级超节点**

前面主要讲协议、ASIC 和抽象拓扑，这里重点讲这些技术如何落实到真实产品。

### **5.1 DGX-1、DGX-2 与 DGX A100**

[DGX系列服务器 - Arcing - 博客园](https://images.openai.com/static-rsc-4/uzZIlX5lzHEwe3jV5kCIYR84XbKRDVqkGGowr2CorEgxG6iOvctN-5q44hNwFkqajC6z2h6ZwhPhv70egtx3_SXOcIE9qaFrFMZXzZBzOQYr9opDxPPUwJmWyFMxOxnSO3zC571wPFJvm5RhtOO7eobyjgIEyyFcUULSHmKrIUo?purpose=inline)

**DGX-1**

8 GPU、Hybrid Cube-Mesh 直连。展示 GPU、CPU、PCIe Switch 与 NVLink 的物理连接。

[NVIDIA HGX-2. NVLink의 미래와 GPU의 CPU 통합 - 컴퓨터 / 하드웨어 - 기글하드웨어](https://images.openai.com/static-rsc-4/U-SjhDjWZlptYKTFx5JpmAcAM3mC-EgWZH3tiP8KFvsniUQeycdLiWD9yhc_23bq8YCJuwAaXq9lpEoYC3KNpPipT-xgS2vhWTXlZ6JubMSP7c_-pmWNSYWDPFsA0pIYIXRUIc1yKuYgb87d0swZWyXZ6cgVG7MnhScYnCt2aDI?purpose=inline)

**DGX-2**

16 GPU、12 颗第一代 NVSwitch。展示跨 Baseboard 的交换链路。

[Ampere DGX Servers Pack A Wallop, Including AMD Epyc CPUs](https://images.openai.com/static-rsc-4/CCnlexlQYSnq8t2C9P7fIm5Vr7ZtoZ53WX-kPb5gDUGD8pCe3IddWj3U0fRqgZ1mO9eucuW6vSkxwMe8GuGbWUpuuSbEdzDD3utcmO0J6unLq81oxi6M6iYUrQNBLZp8eFiQ8g3NE6Vw734tBZZM3_gCKR90qs-wGINh3Xpzxk4?purpose=inline)

**DGX A100**

8 GPU、6 颗第二代 NVSwitch、12 条 NVLink/GPU。展示并行交换平面的主板实现。

### **5.2 DGX H100 与跨节点 NVLink Network**

[NVIDIA’s 80-billion transistor H100 GPU and new Hopper Architecture will drive the world’s AI Infrastructure | HardwareZone Singapore](https://images.openai.com/static-rsc-4/1tXmrAQZN_tueElVjSySvYwK4Vp5b7M0J_xacd1Bm_BDOn3iNC8EuPnIUyjFJPstprJ1db8VKD2aalBZeis2cHYUuP7L3M0tOjxk480wSfuUQljw9iIG466enbPqlLIsLZHI5VPy6852QhLHTNg9vUGzoF3MBTc5RuRTRRh8tdY?purpose=inline)

[From H100, GH200 to GB200: How NVIDIA Builds AI Supercomputers with SuperPod](https://images.openai.com/static-rsc-4/sjTF45nvf8Dq473SlNYIXlVmU2WN52fuPyAR-VSoqfTy_kVs7cjZxdYloP1Y7LoQV7H0YMzj0MdehjkcFWB7uP3cifyouiLtCAXs7S-AMKKxY61a5t308Imjq_PLRwvus6sD1fZe7EOBfdQIPcZZonEyW75qNXgEh0hoaxFexuc?purpose=inline)

[H100算力服务器整机租赁 可租可买 专注AI大模型训练 租比买更划算 - 百度爱采购](https://images.openai.com/static-rsc-4/XrmPWnhxpSZcihXI9OoJW0GUGcTCKx2EOBI2FQjd_XheNN7_SRFWSkZrby18IftZSLhl3aPOk3UdYz__Cpi4YniIHPbCZZu5KH3hClRDkDBEWHnDFNYL2Xeo6JD-1iXVWW7u8MmjTn3CSHwZMLN-wjeTgykzUGujC6zroNUEKpQ?purpose=inline)

5

这部分是从单节点迈向超节点的重要技术过渡。

重点包括：

- 8 颗 H100 与 4 颗第三代 NVSwitch 的系统连接。
- 每 GPU 18 条 NVLink 4 的端口分配。
- SHARP 如何进入实际 AI 计算节点。
- Hopper NVLink Network 的跨节点设计。

Hopper 的跨节点网络公开设计支持最多 256 GPU，但是它具有独立网络地址空间，不能直接等同于后来 NVL72 的机柜内单级交换域。

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog



### **5.3 Blackwell GB200/GB300 NVL72**

[NVIDIA’s new 200-billion transistor Blackwell B200 GPU will tackle XXXL-sized generative AI models | HardwareZone Singapore](https://images.openai.com/static-rsc-4/cg_LAi8u4QkEl2p5KLKTSnZaKdAI16ZeyP2_g1Kup-36WKiG2WrFwF8IK5pbMGRIncSh1TtKn2juTamI2frFR8OGm85MBxZpagUXBFK5uT6UGkgwoq2tdinQ8_XBG7ybkDQj0YDHX7BORrC9Olm-xBBa-rTBqJkLJYlTMy2N6zw?purpose=inline)

[Серверы Nvidia GB200 NVL72 пока не справляются с обучением передовых ИИ — SemiAnalysis / Хабр](https://images.openai.com/static-rsc-4/VG8Vs3dj_lNHqAUz8-vlYmoKrxGkwIhw8LW_gZmvNeHLCR7EkWyNyLu1T1WFemEe66svDo4yLnZ9u_ymjQtndtVaIPebxnO_EFZEUZWDvDCcVvJR2pLWlh-NSLonwuHRKo08oWQyshquTFwmqm4uY2KYmgvcIg-lniqxfeGiYrM?purpose=inline)

[A closer look at Nvidia's 120kW DGX GB200 NVL72 rack system • The Register](https://images.openai.com/static-rsc-4/MzpGYDMO18NvGvr-i1kAbko53FYxspsrLWeglUHo9ZM3KiXPc1mmFWKWZbgGkOWkhNiOCAMapJgGiI9wv-XO36EVhE3E4ye0Os95GZ7v9z2oIvQNC4DiG5NlAFBar08rlb85CsOMlu3H11vGak0gy6e2YqhFUjCvSm5FBSlILsM?purpose=inline)

[NVIDIA GB200 NVL72 , GB200 Grace Blackwell Superchip](https://images.openai.com/static-rsc-4/EIqVbfSS9tE59k0wangLyLA2wCjZ3EThbTKdg_ddJR63_8__gBCUMQp5zTyxkiy0qPulDsBOzMEahzE9GgrN30qH7G8jiThTCDNBQDrCXnKG5fZCjedeDf1-uaVGa9bKTZVriKBnhLC6QhIPz5Qh4a4FbahtUDbiy5zB4px9Z-M?purpose=inline)

10

建议按照四个物理层次组织：

1. 芯片级：Grace CPU、Blackwell GPU、NVLink-C2C。
2. Compute Tray：计算芯片、内存和连接器。
3. Switch Tray：NVSwitch ASIC、管理模块、冷却与供电。
4. Rack：铜缆背板、18 个计算托盘与 9 个交换托盘。

重点推导物理端口预算：

\\[ 72\times18=18\times72=1296 \\]

即 GPU 端的 Link 与交换 ASIC 端的 Port 一一对应。

GPU 双向聚合带宽为：

\\[ B\_{\mathrm{aggregate,bi}} =72\times1.8 =129.6\ \mathrm{TB/s} \\]

这就是官方约 130 TB/s 指标的来源。

**必选系统原图：** [GB200/GB300 NVL72 官方参考架构](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components?utm_source=chatgpt.com)

### **5.4 Vera Rubin NVL72 与异构超节点**

[NVIDIA Holds Berlin GTC](https://images.openai.com/static-rsc-4/l8X0A5k-dqDl8FjXGjIBqBOV1S8_BDCN6pfxAp2P4ZD7U_9L8mvyTvU0GZQ2sHnGAfjuGU79h_iPY9P2yhVtKXH66PxzwpIaDF7yGlvunhYMcPneD9XVa9C9tppqEiXDlblpHdaQggrfjkQZ9pLxfnXOI3YKtwgzJkiiKHG4f5x_Ok60ztTBm9DDpRkvrS-K?purpose=inline)

[Hon Hai Technology Group (Foxconn) (@HonHai_Foxconn) on X](https://images.openai.com/static-rsc-4/TYQSFcXAIzoz_YfuR4h8eHOlcoaEG3ogz8_8LbvZ-920FwE0c8ji9Xip5BDX9wEZqoq0tqssUoOxYyJ3C-2FoQ54uEgFvz7MyqgR3cZ0cnUC1P7T7kuTZkP_20CRN0pMFcyhuIBadfcHF0SM7XOXz3uG1K3TxMqV2NjIrl99v6g?purpose=inline)

[Desmontando NVIDIA Vera Rubin: la anatomía de la nueva supercomputación de IA](https://images.openai.com/static-rsc-4/FBfQvCE6V3lzd5yhdsSqQgPub4hkjEeLZSwh2S_o7E_lU62SL_m19ieTSBkCnoKi9ByHgU2OeHDK5eFcht9GMwIA7GbAWnHUoTU_YCExQq-O1xiFdsy1gomUWLnYHWxNDSOHgmAKdTYcqLokUjUtApn9-3TjUqhvixH9qlQ7374?purpose=inline)

8

**必选拓扑原图：** [Vera Rubin Platform，Figure 11：NVL72 NVLink All-to-All Topology](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/?utm_source=chatgpt.com)

建议直接与 Blackwell 对齐比较。

Blackwell NVL72

# **18 ASIC**

9 Tray × 2 ASIC18 Links / GPU

Rubin NVL72

# **36 ASIC**

9 Tray × 4 ASIC36 Links / GPU

GPU 与交换 ASIC 之间的 NVLink 连接数

Blackwell

**1,296**

Rubin

**2,592**

拓扑数量抽象图，不代表托盘实际摆放顺序。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA Reference Architectures+1

这里应该讨论一个很有价值的工程问题：

**为什么在保持 NVL72 规模的情况下，Rubin 选择进一步提升每 GPU 互联容量和交换平面数量？**

从 GPU 算力与通信带宽匹配、MoE All-to-All、端口 Radix、物理布线、功耗和散热等方面展开架构权衡。

最后用较短篇幅介绍 NVLink Fusion，以及定制 CPU、XPU 接入异构机柜级计算架构的发展方向，为后面其他 Scale-Up 协议做铺垫。

## **6. Scale-Up 架构与大模型性能**

### **6.1 模型通信模式与物理拓扑映射**

必须清晰地区分三种概念：

**模型通信模式**

TP All-ReduceEP All-to-All激活与 KV 搬运

**逻辑通信拓扑**

Ring

Tree

All-to-All

**物理 Scale-Up 网络**

将逻辑通信流映射至 GPU、物理端口和交换链路。

这一划分十分重要。Ring 并不意味着 GPU 物理连接必须是环形；All-to-All 也不意味着每对 GPU 之间必须具有独立直连链路。

### **6.2 LLMSys-500B-A40 MoE 仿真分析**

延续全书统一的参考模型，重点分析 Token Dispatch 与 Token Combine 在不同 Scale-Up Domain 中的通信压力。

这里放置实验二。

### **6.3 超节点扩展与硬件设计权衡**

总结超节点面临的核心硬件瓶颈：

- 单 GPU 注入带宽。
- NVSwitch 端口 Radix。
- 交换芯片内部容量。
- GPU 与 NVSwitch 的物理连接数量。
- 热点端口及拥塞。
- 铜缆长度、布线、功耗和散热。

不要过度展开跨机柜 Scale-Out 网络，也不要提前深入讲解其他厂商的 Scale-Up 协议。

# **五、两个完整的仿真实验设计**

实验分散在正文，不单独在末尾设置大量实验章节。

## **实验一：NVLink/NVSwitch 拓扑演进与通信性能**

**放置位置：4.4 拓扑性能指标与仿真分析。**

### **1. 实验目标**

建立拓扑感知的 GPU 互联仿真，解释以下两个问题：

- NVLink 带宽的提升带来了多少收益？
- GPU 直连向 NVSwitch 交换拓扑的变化带来了多少收益？

这两个因素必须分开分析，否则无法解释性能提升的真实原因。

### **2. 仿真对象**

选择四种代表性拓扑即可：

**DGX-1 直连**

**DGX-2 跨板交换**

**HGX 单节点交换**

**NVL72 机柜交换**

抽象仿真对象，实际节点及链路数量按照对应 NVIDIA 原图配置。

### **3. 仿真方法**

采用有向图描述物理网络：

\\[ G=(V,E) \\]

节点包括 GPU 和 Switch，边表示具有方向、带宽和延迟属性的物理链路。

建议实现：

- 物理路径查询。
- GPU 端点注入容量限制。
- 物理链路容量限制。
- 多流并发及热点端口竞争。
- 基于 \\(\alpha-\beta\\) 模型的通信时间估算。

其中：

\\[ T=\alpha+\frac{S}{B\_{\mathrm{eff}}} \\]

针对前面 4 KiB Remote Read 的案例，可增加 Outstanding Request 数量与吞吐上限的分析：

\\[ B\_{\mathrm{eff}}\leq \min\left( B\_{\mathrm{path}}, \frac{QS}{L\_{\mathrm{RTT}}}, B\_{\mathrm{memory}} \right) \\]

无需单独设置第三个实验。

### **4. 必须输出的可视化**

**GPU 带宽矩阵**

不同 GPU 对之间的可达带宽。

**Switch Hop 分布**

对比直连、单交换跳与多交换跳。

**消息大小—带宽曲线**

小包延迟区与带宽饱和区。

**二分带宽扩展曲线**

分析拓扑扩展与截面容量。

以上只是预期结果形式，正式曲线必须由仿真代码生成。

### **5. 实验控制要求**

分两组仿真：

- **固定端点带宽，改变拓扑**：隔离拓扑结构本身的影响。
- **采用各代实际端口与链路规格**：观察真实硬件演进的综合收益。

真实硬件校验可参考 [NVIDIA nvbandwidth](https://github.com/NVIDIA/nvbandwidth?utm_source=chatgpt.com)，区分 SM 和 Copy Engine 测量方式。

## **实验二：LLMSys-500B-A40 MoE 在不同 Scale-Up 域的性能分析**

**放置位置：6.2 LLMSys-500B-A40 MoE 仿真分析。**

### **1. 实验目标**

回答：

**为什么 MoE 模型会推动 AI 系统从单节点 Scale-Up 走向 NVL72 超节点？**

### **2. 模型与物理拓扑映射**

从模型 Expert Routing 到物理 GPU 与交换网络的映射示意。

### **3. 实验变量**

采用 LLMSys-500B-A40 MoE 统一参考模型，所有模型参数从全书已经确定的配置中读取，不另外定义一套模型。

实验变量：

- EP Size：8、16、32、64。
- Batch Token 数量。
- Expert Routing 不均衡程度。
- GPU 端点带宽。
- 域内及跨域链路带宽。

EP Size 必须满足模型实际 Expert 数量与部署方式的约束。

### **4. 通信流量计算**

设输入 Token 数量为 \\(T\\)、Hidden Size 为 \\(H\\)、Top-k 为 \\(k\\)、Dispatch 数据精度为 \\(s_d\\) 字节。

忽略元数据时，理论 Dispatch 数据量上界为：

\\[ D\_{\mathrm{dispatch}}=T k Hs_d \\]

实际物理网络流量需要扣除本地 Expert 处理的数据，并考虑可用的数据聚合策略。

Combine 阶段应单独计算，因为其传输精度与聚合方式不一定与 Dispatch 一致。

建立 GPU 之间的流量矩阵 \\(M\_{ij}\\)，再根据物理拓扑路由至有向链路 \\(e\\)：

\\[ D_e=\sum\_{i,j}M\_{ij}r\_{ij,e} \\]

其中 \\(r\_{ij,e}\\) 表示相应流量经过链路 \\(e\\) 的比例。

由网络瓶颈得到通信时间下界：

\\[ T\_{\mathrm{comm}}\geq \max\_{e\in E}\frac{D_e}{B_e} \\]

这是本实验最重要的计算方法：**不要使用通信总数据量直接除以 GPU 标称总带宽。**

### **5. 对比两种物理网络**

多个 8 GPU 通信域

单一 NVLink Scale-Up Domain

以相同 GPU 数量对比物理通信域变化；32 GPU 仅为示意，可扩展至 NVL72 的 64 GPU 子集。

必须固定对应的模型、Token 总量、数据精度与 Expert 分布方式，先比较拓扑差异，再比较 NVLink 4、5、6 带宽变化。

### **6. 必须输出的可视化**

**GPU 流量热力图**

均匀与热点 Expert Routing 对照。

**EP Size–通信延迟**

观察通信域边界与扩展拐点。

**链路负载与拥塞图**

分析最繁忙端口和链路。

**MoE Layer 时间线**

Dispatch、Expert Compute、Combine。

预期的可视化形式，非仿真结果。若没有完整的端到端模型计算与调度模型，不应将通信带宽收益直接换算为 Goodput。

# **六、第三方原始架构图资源清单**

建议 Codex 按照以下清单优先完成 `reference.md`，然后再写正文。

## **A. NVLink 协议与控制器原图**

[Open Hardware Pushes GPU Computing Envelope](https://images.openai.com/static-rsc-4/JUkt55PkBnDXDId9HpF-DGwGAbd0KLSSqTp-Mv4TQVQpni9Mma_SO2Yej1cokyCuVuJZJEok9D9xfclsh-9Eq7-MXMx0E-SxNHikF5Rd6WN1new3JoXVOJyxXMJSzzkh0yy57dAjAOEcEpFToMLSrOgNwKfXxr4uYSqy0crv78k?purpose=inline)

**A1. Pascal — NVLink 1**

[GP100 Architecture Whitepaper，第 36 页](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper-v1.2.pdf?utm_source=chatgpt.com#page=36)

TL、DL、PL、PHY 协议层次。

[NVIDIA DGX-1 CLUSTER](https://images.openai.com/static-rsc-4/F1RrAKv0908jfKlWPkjTcCebpUMXsWWk44wEP3clTiNkSiXg3vEQxSaQNYVCEXkvqgS1Itd2bwWtqFpRCl8qq9FE_yMq_iNUC7uUHnqTzSkMCb62qe-PvAbOFbIjtvcaeEGYXWoe3ltkq3Vu0we-J3YPpJVk1uCGwfCEBY38-bE?purpose=inline)

**A2. Volta — NVLink 2**

[Volta Architecture Whitepaper](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf?utm_source=chatgpt.com)

6 Links、直接访存、GPU-GPU 与 CPU-GPU 拓扑。

[運算效能提升20倍，Nvidia新款資料中心等級GPU上陣 | iThome](https://images.openai.com/static-rsc-4/wyLVPt2RxWwy0ZJDAz2qdsvTMSNEzYSeC327nC_Bby3T2ldrKSrjif5pfEIPSA1ZbFC6uJ39WXw6nebplYL4s-J1ASZ3sPLHbvwo7ilKHzDaHlGo09UiCfluX5ERkqX9zmDJppzDv7D2Y-yJwPaDvXlxvsBladZWP_RswXRoBz0?purpose=inline)

**A3. Ampere — NVLink 3**

[Ampere Architecture Whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf?utm_source=chatgpt.com)

SerDes、Lane 数量、可靠性与 12 Link 组织。

[Brief Discussion on NVIDIA NVLink Network](https://images.openai.com/static-rsc-4/m8xc8CsoQ5m16cyS07zBOAcqgFfmBr9ukFnfmfhBEOspo9ewpFKiSRt4rOyq-yPIQAtpuVADRrXiv0-6i2W2orarhYZHL0YY0P1fRXoBKRd7bYvCwgSgKWUH443tvCVCRy2bDi-984NfG6fGuPI7tnRH9qZ_AUzSUJBjfRvIF_s?purpose=inline)

**A4. Hopper — NVLink 4**

[Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/?utm_source=chatgpt.com)

18 Links、NVLink Network、地址转换。

[One Kernel for All Your GPUs · Hazy Research](https://images.openai.com/static-rsc-4/Mv0c2ufq-XamLryuX9MEbQA8ZiOd__liNltsBUkkWl1nV0h5UiU-656-SRSSw6rYP0I9G5Br-RzfbhWLSvEesEk_spUmqodiAWfA7Ytd1xJDCSf470W9LBccBOLbm3kAGlpNevtqIz-y9BECbofqESazh_eZXnbymFa65WAJO3k?purpose=inline)

**A5. Blackwell — NVLink 5**

[Blackwell Architecture Technical Brief](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief?utm_source=chatgpt.com)

第五代高速链路与 GPU 端点带宽。

[NVIDIA объявила о запуске платформы Vera Rubin NVL72](https://images.openai.com/static-rsc-4/olDVi0P37-ZbBCg7CiazovfJYmHwWqX9J42nGZ1hdogPr-mp404gW9jfn7Qgn6VubQSM6_XXa2YGNskimE8ho6HANrUxXDJ3MC5xoY-o-RylnGeT8WXGuDyeH9w9B7_wV8vYLJ-i-MYDzZZWoVxq8gJre8F8RpNSqiEaXbnvVcY?purpose=inline)

**A6. Rubin — NVLink 6**

[Vera Rubin 详细技术架构](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/?utm_source=chatgpt.com)

GPU 接入交换平面与机柜级连接关系。

## **B. 五代 NVSwitch 硬件架构原图**

[Inside The World's Largest GPU: Nvidia Details NVSwitch | Tom's Hardware](https://images.openai.com/static-rsc-4/8DY0p3umnn70xdDWNY6siQ8OECsO40ns6GO2QiNu1G5nnUe_SLlH71wjxVLsE1bjZ299TUc9D1Sdxxs04U7RKaTAQf2vKrVqxPio4Vk9U-L7FXN1szXtqDc4WuxZ9Sp1rXQSNgDMVdfg3pfFIocdCs8ek3p-FJyNfgcU95Y4TzQ?purpose=inline)

**B1. 第一代 NVSwitch**

[Hot Chips 2018，第 9—13 页](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf?utm_source=chatgpt.com#page=9)

Floorplan、Crossbar、Port Logic、可靠性。

[【AI系统】分布式通信与 NVLink - ZOMI酱酱 - 博客园](https://images.openai.com/static-rsc-4/3CM-oz2GHaZ71QkRYh2HX2dCPbYUp81yRhP9CGiWKJKWjDQtoKoN3MD4KwT1SENaa01n7G-ajgPDotF8ragf4A8SCr-k5qWUQBwtvTKQgp86EsZr1DU-4UqmnfJaV0RLd-H5x5tqPtVyWIAHE4OhUjh3TULT0ATY8tWadxyV0yQ?purpose=inline)

**B2. 第二代 NVSwitch**

[GTC 2020 Ampere，第 34 页](https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf?utm_source=chatgpt.com#page=34)

端口扩展、交换容量和系统拓扑。

[Интерконнект NVIDIA NVLink 4 открывает новые горизонты для ИИ и HPC](https://images.openai.com/static-rsc-4/3rxSGTQyAxaOgLKtPD-GuBpQ6AXOLEj2d6bREeWpjPUgdWf7pApwKQfuQxfNqJHmJ3tkvqTZFithma2w-pU7y3cXSbvdY8mdyxl_-Bs7VgQU_JyUwjz6Cq7wh21-O5BubReWkpbVm7yIYM-cpNG-u_ASMfJUmqZPFSb8TFWrJes?purpose=inline)

**B3. 第三代 NVSwitch**

[NVIDIA Technical Blog，Figure 4](https://developer.nvidia.com/blog/upgrading-multi-gpu-interconnectivity-with-the-third-generation-nvidia-nvswitch/?utm_source=chatgpt.com)

SHARP Controller、ALU、SRAM。

[How Nvidia Blackwell Systems Attack 1 Trillion Parameter AI Models](https://images.openai.com/static-rsc-4/nb8061AB-6QyO2ChNNdlEtv3VIQ4XLJv6CUC5T6I0VTKtTCCOho7LQn9LGPmhqpQ4cVI1hz1wWtu6WszMd2GYTmY6cQuojXKlrtgAtZeovM6baMMe_FSTtqBZRSwHBjQDOOeB2jkdeiGzn-5JohzCTbqsl16-l70tn455ESRPB0?purpose=inline)

**B4. NVLink 5 Switch**

[GTC 2024 Keynote](https://s201.q4cdn.com/141608511/files/doc_events/2024/Mar/18/nvidia-gtc-2024-keynote.pdf?utm_source=chatgpt.com#page=16)

Blackwell 真实芯片 Floorplan。

[Desmontando NVIDIA Vera Rubin: la anatomía de la nueva supercomputación de IA](https://images.openai.com/static-rsc-4/FBfQvCE6V3lzd5yhdsSqQgPub4hkjEeLZSwh2S_o7E_lU62SL_m19ieTSBkCnoKi9ByHgU2OeHDK5eFcht9GMwIA7GbAWnHUoTU_YCExQq-O1xiFdsy1gomUWLnYHWxNDSOHgmAKdTYcqLokUjUtApn9-3TjUqhvixH9qlQ7374?purpose=inline)

**B5. NVLink 6 Switch**

[DGX Vera Rubin Hardware Guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html?utm_source=chatgpt.com)

ASIC 数量、72 Ports、Switch Tray 产品结构。

## **C. Scale-Up 真实产品拓扑及系统原图**

| 图源                                                                                                                                                                         | 对应内容                        |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| [DGX-1 System Architecture](https://images.nvidia.com/content/pdf/dgx1-system-architecture-whitepaper1.pdf?utm_source=chatgpt.com)                                         | Hybrid Cube-Mesh            |
| [DGX-2 NVSwitch Technical Overview](https://images.nvidia.com/content/pdf/nvswitch-technical-overview.pdf?utm_source=chatgpt.com)                                          | 双板、16 GPU、12 Switch         |
| [DGX A100 System Architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/dgx-a100/dgxa100-system-architecture-white-paper.pdf?utm_source=chatgpt.com) | 8 GPU、6 Switch              |
| [Hot Chips 2022](https://www.hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf?utm_source=chatgpt.com)         | DGX H100、跨节点 NVLink Network |
| [GB200/300 NVL72 Reference Architecture](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components?utm_source=chatgpt.com)                               | 72 GPU、18 Switch、铜缆背板       |
| [Vera Rubin Platform，Figure 11](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/?utm_source=chatgpt.com)             | 72 GPU、36 Switch、并行交换平面     |

此外，建议从 [ZOMI 酱 AISystem](https://github.com/Infrasys-AI/AISystem?utm_source=chatgpt.com) 已有内容中查找此前整理的高质量 GPU 互联、NVLink、NVSwitch 原图，合并复用，并追溯至 NVIDIA 原始出处。

以上展示的检索图片用于辅助定位图片资源，正式入书应采用链接所对应的准确原图。未公开的各代控制器和交换 ASIC 内部结构，应明确标注公开资料的范围，不强行补齐。

# **七、直接提供给 Codex 的 PLAN 编写指令**

```plaintext
任务：制定 LLMSys 6.4《NVLink 与 NVSwitch》
最终章节 PLAN.md。

以 2016—2026 年 NVIDIA Scale-Up 技术演进为主线，
深入讲解 NVLink 协议、NVLink Controller、
NVSwitch 交换芯片、Scale-Up 网络拓扑以及超节点。

一、三级目录

1. NVLink 与 NVSwitch 技术演进
   1.1 从单 GPU 到多 GPU 计算系统
   1.2 NVLink 与 NVSwitch 的协同演进

2. NVLink 协议与控制器架构
   2.1 NVLink 1—6 的协议与链路演进
   2.2 NVLink Controller 硬件架构
   2.3 跨 GPU 访存与数据通路
   2.4 NVLink Network 与 NVLink-C2C

3. NVSwitch 交换芯片架构演进
   3.1 第一代与第二代 NVSwitch：
       交换网络与端口扩展
   3.2 第三代 NVSwitch：
       SHARP 与网络内计算
   3.3 NVLink 5 与 NVLink 6 Switch：
       机柜级交换芯片
   3.4 交换芯片内部数据通路与容量分析

4. Scale-Up 网络拓扑演进
   4.1 GPU 点对点直连拓扑
   4.2 单级与多级交换拓扑
   4.3 并行交换平面与全互联拓扑
   4.4 拓扑性能指标与仿真分析

5. 从计算节点到机柜级超节点
   5.1 DGX-1、DGX-2 与 DGX A100
   5.2 DGX H100 与跨节点 NVLink Network
   5.3 Blackwell GB200/GB300 NVL72
   5.4 Vera Rubin NVL72 与异构超节点

6. Scale-Up 架构与大模型性能
   6.1 模型通信模式与物理拓扑映射
   6.2 LLMSys-500B-A40 MoE 仿真分析
   6.3 超节点扩展与硬件设计权衡

二、硬件架构要求

1. 完整覆盖 NVLink 1—6 与配套 NVSwitch
   芯片的演进。

2. 深入解释 NVLink 的 TL、DL、PHY，
   GPU XBAR、Hub、SM、Copy Engine、
   L2、HBM 与 NVLink Controller 的关系。

3. 延续 6.3 的 4 KiB Remote Read 贯穿案例。
   从 GPU A 发起事务，经 NVLink Controller、
   NVSwitch 到 GPU B，并展示响应返回路径。

4. 使用 NVIDIA 原始 NVSwitch 芯片架构图，
   分析 PHY、Port Logic、Crossbar、
   Management、Flow Control。

5. 深入讲解第三代 NVSwitch 的
   SHARP Controller、ALU、SRAM 和 Multicast。

6. 对 Blackwell NVLink 5 Switch，
   使用 GTC 2024 的真实 Floorplan。

7. 对未公开的内部 ASIC 或 Controller 结构，
   不允许推测后绘制成产品原图。

三、Scale-Up 拓扑要求

1. 完整呈现以下真实系统拓扑：
   DGX-1、DGX-2、DGX A100、DGX H100、
   Hopper 跨节点 NVLink Network、
   Blackwell NVL72、Rubin NVL72。

2. 讲解直接连接、单级交换、多级交换、
   并行交换平面和机柜级全互联。

3. 明确区分物理拓扑、逻辑通信拓扑、
   大模型通信模式。

4. 讲清楚 Radix、Hop Count、
   Injection Bandwidth、Bisection Bandwidth、
   Oversubscription、Non-blocking。

5. 对 Blackwell、Rubin NVL72
   进行实际 GPU、Link、Switch ASIC、
   Switch Tray、端口数量的核算。

四、实验要求

只做两个实验，并融入对应正文。

实验一：历代 Scale-Up 拓扑与通信性能

输出：
- 历代 GPU 物理拓扑图
- GPU-to-GPU 带宽矩阵热力图
- Switch Hop 数量分布
- Message Size 与有效带宽曲线
- GPU 数量与二分带宽曲线

固定端点带宽进行拓扑对照，
另用实际代际规格分析综合性能收益。
可利用 nvbandwidth 实测数据交叉验证。

实验二：LLMSys-500B-A40 MoE
在不同 Scale-Up 域的通信性能

输出：
- MoE 模型与物理 GPU 映射图
- Expert Dispatch/Combine 流量热力图
- EP Size 与通信延迟曲线
- 物理端口及链路负载图
- MoE Layer 执行时间线

采用有向物理链路容量模型，
而不是总通信量直接除以标称带宽。
固定模型、Token 总量、精度等实验条件。

五、图片与参考材料

优先引用 NVIDIA 官方原始图：
- Pascal、Volta、Ampere GPU 白皮书
- Hot Chips 2018 NVSwitch
- Hot Chips 2022 NVSwitch
- GTC 2020 Ampere Architecture
- GTC 2024 NVLink Switch Chip
- Third-Generation NVSwitch Figure 4
- DGX 系统架构白皮书
- Blackwell NVL72 官方参考架构
- Rubin NVL72 官方硬件指南和拓扑图

复用 ZOMI 酱 AISystem 中已有优质图，
回溯至 NVIDIA 原始资料。

图像背景尽量白色或透明。
优先使用真实产品图、芯片架构图、
数据通路图、网络拓扑图、实验曲线。
少使用无技术信息的装饰图标和表格。

每张图必须服务于具体问题，
正文指出图中对应模块或数据路径，
避免仅在段落后附加产品图片。

六、技术准确性

- 区分 NVLink 协议和 NVSwitch 芯片代际。
- 区分物理 Lane、Link、Port、Switch Plane。
- 区分单向带宽与双向聚合带宽。
- 区分端点聚合带宽与二分带宽。
- 区分 Peer Memory Access、地址空间、
  Cache Coherence 与物理共享内存。
- 不将 SHARP All-Reduce 收益套用到 All-to-All。
- Rubin 不同规格口径绑定对应产品版本。
- 理论分析、仿真与实测数据分别标注。

七、工作流程

在现有 04-ScaleUpArch 目录内工作。

先梳理 reference.md，建立图片来源及代际索引，
再形成完整 PLAN.md。
不得直接进入 main.md 编写。

PLAN 完成后等待 READY 确认。
```

# **八、最终评价与验收标准**

我对这一版完整章节规划的评价是 **9/10**。它较好地兼顾了技术历史、硬件深度、拓扑分析和宏观系统认知，后续主要需要控制正文篇幅，避免重复介绍各代产品。

建议最终验收时检查读者是否能够回答下面八个问题。

- NVLink 1—6 每一代的协议及链路能力发生了什么变化？
- GPU 内的 NVLink Controller 如何处理一次远端访存？
- 第一代 NVSwitch 到 NVLink 6 Switch 的硬件架构如何演进？
- SHARP 如何将部分计算转移到交换网络？
- Direct Connect、单级交换、多级交换及并行交换平面有什么区别？
- 为什么 Blackwell 和 Rubin NVL72 分别使用 18 和 36 颗交换 ASIC？
- 一次跨 GPU 访存如何贯穿芯片、交换机、物理拓扑和超节点？
- MoE 模型产生的通信流量如何映射到物理网络，并最终限制模型性能？

**本节最核心的价值，不是介绍 NVIDIA 有多少代 NVLink，而是让读者理解：高速互联协议、专用交换芯片与网络拓扑，如何共同决定一个 AI 计算系统能够扩展到多大的规模。**

这也将为后续 UALink、SUE、UB、OISA 等架构提供统一的分析框架。