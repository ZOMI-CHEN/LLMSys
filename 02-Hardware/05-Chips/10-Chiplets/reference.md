<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.10 先进封装与 Chiplet

**单片 SoC → 2.5D 多裸片集成 → Chiplet 异构架构 → 3D 高密度互联 → 三维电路划分与逻辑折叠。**

技术演进概念示意，非具体厂商芯片结构。各路线可以共存和组合，并非必然的线性替代关系。

## 一、章节定位

本节是第五章 AI 芯片架构的收尾，前面已经介绍了芯片计算负载、数值精度、计算阵列、GPU、NPU、专用芯片和存算一体等技术。

5.10 应当从更高层次回答三个问题：

1. 当单裸片的集成能力遇到物理与经济约束时，计算能力如何继续扩展？
2. 当计算、存储和 I/O 分布于多个裸片时，如何实现高带宽、低延迟、低功耗的连接？
3. 当二维布局本身成为性能瓶颈时，如何通过三维集成重新组织芯片内部电路？

本节聚焦物理结构和硬件架构，不展开编译器、软件调度、分布式并行策略和机柜级网络。

**不安排任何新增仿真实验。** 可视化以原厂封装剖面、裸片布局、芯片实物、键合界面显微照片、论文原始曲线和产品公开数据为主。

## 二、正文目录

**1. 大模型芯片与先进封装**

- 1.1 晶体管缩微与裸片尺寸限制
- 1.2 芯片良率与异构工艺集成

**2. 先进封装技术原理**

- 2.1 中介层、硅桥与 CoWoS
- 2.2 三维堆叠与混合键合
- 2.3 HBM 与三维存储集成

**3. Chiplet 架构与裸片互联**

- 3.1 裸片功能划分与 D2D 数据通路
- 3.2 UCIe、BoW 与专用互联

**4. AI 芯片先进封装实践**

- 4.1 NVIDIA Blackwell 与 Rubin
- 4.2 AMD MI300X 与 MI350X 的三条读路径
- 4.3 Intel Ponte Vecchio

**5. 韬定律与逻辑折叠**

- 5.1 时间缩微与 LogicFolding
- 5.2 混合键合密度与 Gear Ratio
- 5.3 三维逻辑集成与存算集成

**6. 先进封装的系统设计约束**

- 6.1 互联带宽与通信能效
- 6.2 供电、散热、测试与良率

**7. 总结与思考**

从计算单元、片上网络、D2D、封装级设备到芯片间互联和超节点，承接第 6 章。

**8. 参考与引用**

文献编号以 [main.md](main.md) 为准。配图的原始出处、裁切范围、转载层次与授权状态见 [images/SOURCES.md](images/SOURCES.md)。下文列出本地选图及补充阅读线索。

## 三、逐节资料与选图

## 1. 大模型芯片与先进封装

这一节作为全文的引入，篇幅不宜过长，重点说明先进封装为什么成为 AI 芯片继续演进的必要技术之一。

### 1.1 晶体管缩微与裸片尺寸限制

从 H100 与 B200 的封装辨认中央接缝。扩大算力后，HBM 供数能力和片间返回带宽分别限制哪些读取？

[fig-packages](images/packages.png)

讲清楚三个不同的面积概念：

- 单个晶体管的物理尺寸。
- 单个裸片的面积及光刻曝光场限制（Reticle Limit）。
- 多裸片封装后的系统集成面积。

AI 芯片随着计算核心、片上 SRAM、HBM 控制器、片上互联网络不断扩张，单裸片难以无限扩大。因此，将多个裸片集成为一个逻辑计算设备成为重要的架构选择。

推荐利用 Hopper 单裸片与 Blackwell 双裸片的实际芯片结构对比引入，而不是使用抽象的摩尔定律时间轴。

### 1.2 芯片良率与异构工艺集成

固定配对和 KGD 重新配对分开推导。面积以平方厘米代入缺陷密度。

解释 Chiplet 的两个核心制造优势：

- 将大裸片拆分成较小裸片，有机会改善裸片制造良率。
- 计算逻辑、SRAM、模拟电路、I/O 可以分别采用不同的工艺节点。

可以使用经典的 Poisson 良率模型解释面积与缺陷率的关系，无须开展实验。

$$
Y_{\mathrm{die}}\approx e^{-D_0 A_{\mathrm{die}}}
$$

其中 $D_0$ 为单位面积缺陷密度，$A_{\mathrm{die}}$ 为裸片面积。

但不要简单得出 Chiplet 一定成本更低的结论，因为还存在额外的裸片互联面积、封装良率、测试、基板和组装成本。

**跨尺度的过渡**

这里建立贯穿本节的技术框架：

- 晶体管级：提高单个器件的集成密度。
- 裸片级：优化计算单元、存储和互联布局。
- 封装级：集成更多功能裸片和 HBM。
- 三维电路级：缩短物理连线，实现更细粒度的功能划分。

第一节只引出封装路径，时间缩微的正式定义移到 5.1。

## 2. 先进封装技术原理

这是本篇文章的物理技术基础，占全文约 25% 的篇幅。

### 2.1 中介层、硅桥与 CoWoS

从 BEOL 经微凸点到中介层表面，分清用于横向连接的金属线与贯穿硅体的 TSV，再看 C4 和基板。CoWoS-L 结合模塑中介层、双面 RDL 与 LSI，EMIB 的桥嵌在有机基板内部。

[fig-cross-sections](images/cross-sections.png) · [fig-cowos](images/cowos.png) · [fig-emib](images/emib.png)

依次对照三幅通用路径与 CoWoS、EMIB 真实剖面。区分金属线和 RDL 的布线节距、凸点和铜焊盘的接点节距。净宽限制出线数，重叠面积限制接点数，供电、地与时钟占用其中一部分。

正文应结合剖面图讲解：

- Die、Package Substrate、Interposer 的位置。
- RDL 重布线层。
- TSV 硅通孔。
- Microbump 微凸点。
- 硅桥与完整硅中介层的区别。
- 横向互联和垂直互联的数据通路。

**CoWoS 和 EMIB 结构差异**

重点讲清楚台积电三种 CoWoS 方案在物理结构上的不同。

**CoWoS-S**

完整硅中介层。

**CoWoS-R**

RDL 中介层。

**CoWoS-L**

结合 RDL 与局部高密度硅互联。

重点说明 CoWoS-L 并不是简单缩小版的 CoWoS-S，而是通过不同区域的互联密度需求重新组织封装结构，使大规模封装面积和局部高密度互联能够兼顾。

随后引入 Intel EMIB 的局部硅桥方案，与 CoWoS 进行技术原理对比。

**封装资料**

- [TSMC CoWoS 官方技术页面](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm)：包含 S、R、L 三种封装的原始结构图。
- [TSMC HPC 3DFabric 技术平台](https://www.tsmc.com/english/dedicatedFoundry/technology/platform_HPC_tech_WLSI)：解释整体技术体系。
- [Intel Foundry Advanced Packaging](https://www.intel.com/content/www/us/en/foundry/packaging.htm)：EMIB 与 Foveros 系列技术原图。

### 2.2 三维堆叠与混合键合

装配对象、朝向和接点工艺分别判断。参见 [imec 的晶圆混合键合工艺](https://www.imec-int.com/en/articles/wafer-wafer-hybrid-bonding-pushing-boundaries-400nm-interconnect-pitch) 对 BEOL 形成、键合、减薄、穿硅引出和对准偏差的说明。

[fig-bonding](images/bonding.png) · [fig-soic](images/soic.png) · [fig-foveros](images/foveros.png) · [fig-interface](images/contacts.png)

此处从横向集成过渡到垂直集成，为后面的逻辑折叠打好技术基础。

重点讲解：

- Die-to-Wafer、Wafer-to-Wafer 键合方式。
- Face-to-Face 与 Face-to-Back 堆叠结构。
- 微凸点键合与混合键合的区别。
- 铜互联与介质键合界面。
- 互联间距（Pitch）对连接密度的影响。
- 多层垂直互联中的 TSV、信号和供电路径。

特别要说明：**SoIC 与 CoWoS 不是简单的竞争关系，二者可以组合使用。** 前者实现高密度三维裸片集成，后者可以进一步将堆叠后的裸片与 HBM 等器件集成在同一封装中。

推荐直接引用：

- [TSMC SoIC 官方资料](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/SoIC.htm)
- [Intel Foveros Direct 3D Technology Brief](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2025-11/foveros-direct-3d-tech-brief.pdf)
- [imec 3D Integration](https://www.imec-int.com/en/expertise/cmos-advanced/connect/3d-integration)

### 2.3 HBM 与三维存储集成

按读数据返回方向先看 DRAM 阵列和垂直引出，再看 HBM PHY、控制器与 L2 之间的通路。控制器放在独立 IOD 时需要经过额外的片间端口。

[fig-hbm4](images/hbm4.png)

采用两种尺度的结构图，分别解释 HBM 内部堆叠和 HBM 与 GPU 之间的连接。

需要明确区分：

- HBM 内部：DRAM Die、Base Die、TSV、垂直通道。
- HBM 外部：HBM PHY、存储控制器、Interposer。
- GPU 内部：计算单元、Cache、片上互联和 HBM 控制器。

可以引入 HBM3E 到 HBM4 的变化。以美光公布的产品为例，HBM4 的接口宽度扩展至 2048 bit，产品规格给出的单堆栈带宽超过 2.8 TB/s。

但不要将本节写成 HBM 存储技术综述，只需要讲清楚先进封装对 HBM 实现超宽接口、高带宽和高集成度的支撑作用。

## 3. Chiplet 架构与裸片互联

这是从封装物理技术进入芯片体系结构的关键部分。

### 3.1 裸片功能划分与 D2D 数据通路

核心案例为 [Lin 等，ISSCC 2025 论文 36.1](https://doi.org/10.1109/ISSCC49661.2025.10904767)。将原来并排的两页分开，按电路而非页码顺序阅读。保留 400 笔在途请求、信用流控和一致性说明。

[fig-partition](images/partition.png) · [fig-read-path](images/read-path.png) · [fig-channel](images/channel.jpg) · [fig-receiver](images/receiver.jpg) · [fig-shoreline](images/bump-map.jpg) · [fig-phy-power](images/phy-power.jpg)

建议采用一张统一结构对比图说明三种不同组织方式。

芯片功能组织的三种概念结构，具体的缓存、I/O 与控制器位置因产品设计而异。

分别讲解：

- **同构 Chiplet**：多个计算裸片复制或扩展计算资源。
- **异构 Chiplet**：Compute Die、I/O Die、Memory Die、Cache Die 等不同功能单元独立设计。
- **混合工艺 Chiplet**：根据不同模块的 PPA（性能、功耗、面积）特性选择制造工艺。

尤其要讲清楚 Chiplet 的划分粒度，不是所有的多裸片设计都具有相同的架构组织方式。

**从物理通道到有效载荷**

- [报告第 20、14、15、19 页](https://weekly.ascii.jp/elem/000/004/260/4260098/2/)。32 Gb/s 对应 31.25 ps，16 GHz 处读插损和串扰。供电从 0.75 V 降至 0.73 V 时，数据、时钟延迟增量差的绝对值为 0.2 ps。第 19 页的 102 和 32 mV 是两种 PDN 配置的峰峰值。
- [第 5 页](https://weekly.ascii.jp/elem/000/004/260/4260098/)。一个模块双向各 64 条主数据线，区分边带、主带、时钟和电源。
- [第 25、26 页](https://weekly.ascii.jp/elem/000/004/260/4260098/3/)。模块宽 388.8 µm，双向原始带宽 4.096 Tb/s，边缘密度约 10.5 Tb/s/mm。区分突发工作点、协议效率与有效单向带宽。TX 驱动器所占 17.6% 只是收发器的一部分。
- 训练、运行时校准、永久坏线映射及 CRC 重试各自解决的问题。每比特能耗的计数边界必须和比特率匹配。

### 3.2 UCIe、BoW 与专用互联

对照 [UCIe 4.0 联盟技术文章](https://www.uciexpress.org/_files/ugd/0c1418_55e50874214047c3b5474016aa5a4784.pdf) 第 2 页 Figure 1、第 3 页的协议效率和第 4 页 Table 1，以及 [2026 年 12 月 8 日研讨会议程](https://www.uciexpress.org/webinars)。区分 UCIe.mem 的请求响应编码、特定读流量最高 93.75% 效率、约 2.5 TB/s/mm 边缘密度与产品持续带宽。

[fig-ucie](images/ucie.png) · [fig-memory-link](images/memory-link.png)

建议围绕开放互联与专用互联两个方向展开。

UCIe 需要覆盖：

- PHY、Die-to-Die Adapter、Protocol 三个层次。
- UCIe-S、UCIe-A 与 UCIe-3D。
- UCIe 2.0、3.0 的高速互联与三维封装演进。
- UCIe 3.0 支持 48 GT/s 与 64 GT/s 的数据速率选项。

BoW 用于说明短距离并行 PHY 的职责。

| 互联方案                | 核心定位              |
| ------------------- | ----------------- |
| UCIe                | 开放 Chiplet 互联标准体系 |
| BoW                 | 封装内裸片间并行 PHY      |
| NVIDIA NV-HBI       | GPU 内部双裸片高速互联     |
| NVIDIA NVLink-C2C   | CPU、GPU 等芯片间一致性互联 |
| AMD Infinity Fabric | AMD 多裸片及系统互联架构    |

**Blackwell 两个 GPU 裸片之间使用的是 NV-HBI，不能直接写成 NVLink-C2C。** NVLink-C2C 可以通过 Grace Hopper 说明 CPU–GPU 紧耦合互联，但 NVSwitch、NVL72 和其他机柜级互联应放在后续系统硬件章节。

原始资料：

- [UCIe 官方规范](https://www.uciexpress.org/specifications)
- [UCIe 3.0](https://www.uciexpress.org/specifications/ucie-3-0)
- [OCP BoW PHY Specification](https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html)
- [NVIDIA Grace Hopper Superchip Architecture](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth)

## 4. AI 芯片先进封装实践

以 AMD 的地址归属、缓存层次与返回路径为主。NVIDIA 只比较接口，Intel 比较有源基底与被动桥的作用。

### 4.1 NVIDIA Blackwell 与 Rubin

沿用开头的封装对照。双裸片中部走 NV-HBI，外围连接 HBM。完整逻辑图复用第 5.5 节的 [Blackwell Ultra](../05-GPUMacroarchitecture/section.qmd#fig-ultra) 和 [Rubin](../05-GPUMacroarchitecture/section.qmd#fig-rubin)。

- [Inside NVIDIA Blackwell Ultra](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era)
- [Inside NVIDIA Rubin GPU Architecture](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai)，重点使用 Figure 2。

不再重复第五章 GPU 架构部分对 SM、Tensor Core、指令系统等内容的介绍。

### 4.2 AMD MI300X 与 MI350X 的三条读路径

对读 [MI350 架构](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi350.html) 与 CDNA 4 第 10–11 页和第 21 页 MI350-051。约 14% 指 MI355X 对 MI300X 的 IOD 峰值理论二分带宽增幅。等概率访问得到的 3/4 与 1/2 只描述跨片流量占比。

[fig-cdna3](images/cdna3.png) · [fig-xcd](images/xcd.png) · [fig-iods](images/iods.png) · [fig-cdna4](images/amd-paths.png)

[Alan Smith 访谈](https://old.chipsandcheese.com/2025/06/20/amds-freshly-baked-mi350-an-interview-with-the-chief-architect/) 说明传输功耗与计算功耗的预算关系。结合 CDNA 3 第 9–11 页、CDNA 4 第 10–11 页和 ROCm 的 NPS1/NPS2 说明，按读取 A、B、C 分析接口争用。按整次命令和数据返回计，MI350X 三条简化路径的跨界次数为 0、4、6。跨 IOD 返回字节与实际 HBM 读字节需分别计量，远端缓存命中时二者不同。

MI300X 的每片 IOD 直接服务两片 XCD 与两组 HBM，MI350X/MI355X 的每片 IOD 服务四片 XCD 与四组 HBM。组间连线只描述逻辑关系。

正文应重点说明：

- XCD 承载计算资源及局部缓存。
- IOD 承载共享缓存、存储控制器及互联资源。
- XCD 与 IOD 之间采用垂直堆叠。
- HBM 通过封装内互联访问。
- 本地缓存访问与其他裸片访问存在不同的物理路径。
- 从四个 IOD 到两个 IOD 的架构演进，反映了芯片对存储和通信资源的重新组织。

**AMD 架构白皮书**

1\. [AMD CDNA 3 Architecture White Paper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf)

- Figure 1：MI300 系列三维封装爆炸图。
- Figure 2：不同 MI300 产品的功能架构对比。

2\. [AMD CDNA 4 Architecture White Paper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf)

- Figure 1：MI350 多裸片封装结构。
- Figure 5：多裸片存储与 I/O 系统架构。

### 4.3 Intel Ponte Vecchio

Hot Chips 33 第 37 页与 ISSCC 2022 Figure 2.1.7 对照。基底连接计算和缓存 Tile，EMIB 提供横向通路。47 个功能 Tile 外另有 16 个散热 Tile。

[fig-ponte](images/ponte.png) · [fig-tiles](images/tiles.jpg)

尽管 Ponte Vecchio 并非最新一代产品，但它是讲解复杂多裸片异构封装非常有价值的案例。

该芯片集成了 47 个有源 Tile，并结合 EMIB 与 Foveros 技术。

利用原图讲解 Compute Tile、Rambo Cache Tile、Base Tile、Xe Link Tile，以及垂直和横向互联之间的关系。

推荐原图：

- [Hot Chips 33：Intel Advanced Packaging Tutorial](https://hc33.hotchips.org/assets/program/tutorials/Tutorial_Mahajan_Sane_HotChips_2021_Talk_final_Formatted_1.pdf#page=37)，重点使用第 37 页的封装爆炸图。
- [Hot Chips 34：Intel Ponte Vecchio GPU Architecture](https://hc34.hotchips.org/assets/program/conference/day1/GPU%20HPC/Intel_s%20Ponte%20Vecchio%20GPU%20-%20Architecture%20Systems%20and%20Software%20FINAL.pdf)

这三个案例形成非常好的对照：

- NVIDIA：同构计算裸片扩展。
- AMD：计算与 I/O 异构三维集成。
- Intel：复杂多功能 Tile 集成。

## 5. 韬定律与逻辑折叠

重点从路径缩短、时序、硅片结果与工艺约束四个方面讨论。

### 5.1 时间缩微与 LogicFolding

何庭波论文摘要给出 55% 的密度增幅，第 4 页的 155 → 238 MTr/mm² 可复算约 53.5%。跨层 NoC 数据通路投影占地减少 55% 是另一项指标。保留 SRAM 频率与核心线长证据，不推断宏单元内部布局。表 1 的等性能功耗降低 41% 与表 2 的频率分开读，2035 年系统集成是展望。

[fig-logicfolding](images/logicfolding.png) · [fig-critical](images/critical.png) · [fig-kirin](images/kirin.png)

根据何庭波 2026 年发表的论文，韬定律试图通过降低不同层级的特征时间常数，建立从半导体器件到电子系统的统一优化目标。

根据韬定律公开框架归纳的四个优化层级。本节主要讲器件层与电路层。

这里建议同时介绍传统电路的延迟来源。

$$
t_{\mathrm{critical}} \approx \sum_i t_{\mathrm{gate},i} + \sum_j t_{\mathrm{wire},j}
$$

对于简化的均匀分布 RC 互联线，其延迟量级可以表示为：

$$
t_{\mathrm{wire}}\propto rcL^2
$$

其中 $r$ 和 $c$ 分别表示单位长度电阻和电容，$L$ 为互联长度。

当先进工艺下互联延迟逐渐成为关键路径的重要组成部分时，缩短互联长度本身就可能带来性能与能效收益。

这里必须保留学术严谨性：韬定律是华为提出的产业演进原则与跨层优化框架，不能直接表述为已经普遍验证的、能够全面取代摩尔定律的物理定律。

**跨层关键路径**

保留无中继路径的交叉项 $rcL_1L_2$。只有水平缩线节省的时间超过新增接点的寄生延迟，所分析的路径才会变快。

逻辑折叠原理概念图：红线代表关键路径。用于解释三维划分的目的，不代表华为实际电路布局或实测路径长度。

普通 Chiplet 主要在功能模块层面进行拆分，例如将计算核心和 I/O 控制器分开。

LogicFolding 则试图进一步打破传统的平面电路布局，在更细粒度上划分逻辑和存储电路，通过超高密度垂直互联重新连接。

需要讲清楚：

- 组合逻辑与时序逻辑的物理实现。
- 寄存器之间的关键路径。
- 二维布局中的横向互联长度。
- 将部分电路划分到不同有源层后的路径变化。
- 关键路径优化对工作频率、电压和功耗的影响。

**期刊论文的电路图与剖面图**

- Figure 2：LogicFolding 原始原理示意图。
- Figure 3：麒麟 SoC 架构示意及键合界面剖面图。

原始论文：[A Time Scaling Theory for Multi-Layer Electronic Systems，正式出版版 PDF](https://scis.scichina.com/en/2026/183401.pdf)。

### 5.2 混合键合密度与 Gear Ratio

固定 30 µm 方窗讨论阵列上限。局部可达性受金属轨道、对准误差、TSV 禁布区、供电、地、时钟、冗余和修复机制限制。绕行要计回水平线长。

[fig-pitches](images/pitches.png)

这是普通先进封装介绍经常忽略的部分，但是要讲清楚逻辑折叠，必须说明为什么它需要远高于传统 Chiplet 的连接密度。

华为论文提出了 Gear Ratio，也就是混合键合互联间距与顶层金属布线间距之间的比例关系。

$$
g=\frac{p_{\mathrm{bond}}}{p_{\mathrm{metal}}}
$$

其中：

- $p_{\mathrm{bond}}$：混合键合连接间距。
- $p_{\mathrm{metal}}$：对应金属布线层间距。

**较大的 Gear Ratio**

跨层连接较稀疏，适合较粗粒度的模块划分。

**较小的 Gear Ratio**

跨层连接更密集，有机会支持更细粒度的电路划分。

Gear Ratio 的物理意义在于：当垂直连接密度逐渐接近片内线路所需要的互联密度时，电路设计受到的裸片边界约束有机会降低。

在理想二维阵列中，单位面积连接数量大致满足：

$$
\rho_{\mathrm{bond}}\propto \frac{1}{p_{\mathrm{bond}}^2}
$$

这能够从基本物理关系解释：

- 为什么传统封装不适合任意细粒度地拆分电路。
- 为什么 Hybrid Bonding 是逻辑折叠的重要基础。
- 为什么仅仅增加堆叠层数，还不足以实现逻辑折叠。

当然，实际可用连接密度还取决于信号、供电、接地、制造规则及布线资源，不能直接将几何连接密度等同于有效数据带宽。

### 5.3 三维逻辑集成与存算集成

用功能接口、完整存储模块、单周期组合逻辑三个粒度对照。直接回读 MI300 和论文 Figure 2，区分设计方法、制造顺序与存内运算的位置。

这里应该将华为 LogicFolding 放到更广泛的业界技术演进中，避免文章变成单一厂商技术介绍。

**Logic + SRAM**

通过三维集成扩展片上存储容量。

**Logic + Logic**

不同功能层之间进行三维集成。

**Logic + HBM**

研究探索更短的计算与主存连接路径。

**3D LogicFolding**

进一步关注电路级划分与关键路径优化。

推荐结合：

- [AMD 3D V-Cache](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html)
- [imec 3D-SOC Design and Backside Interconnects](https://www.imec-int.com/en/articles/imec-highlights-benefits-3d-soc-design-and-backside-interconnects-future-high-performance)
- [imec 3D HBM-on-GPU Thermal Study](https://www.imec-int.com/en/press/imec-mitigates-thermal-bottleneck-3d-hbm-gpu-architectures-using-system-technology-co)

这里也可以与 5.9 存算一体形成联系，讨论缩短存储与计算之间的物理距离。

但必须注意：**将存储和计算裸片垂直堆叠属于三维存算集成，不一定属于存内计算（CIM）。** 如果计算仍由独立逻辑单元执行，就不能称为存内计算。

## 6. 先进封装的系统设计约束

这一节应该将前面的先进封装与 Chiplet 技术统一到实际芯片的 PPA、成本和可靠性约束中。

### 6.1 互联带宽与通信能效

固定 $B_H=4$、$B_D=1$，单位 TB/s。静态上界 $B\le\min(B_H,B_D/q)$ 在 $q=25\%$ 转折，$q=0$ 取 HBM 上限。只追踪张量访问路径。

[fig-ceiling](images/ceiling.png)

建议重点使用以下四个指标：

| 指标     | 单位       | 物理意义            |
| ------ | -------- | --------------- |
| 总互联带宽  | TB/s     | 裸片之间的数据传输能力     |
| 边缘带宽密度 | GB/s/mm  | 单位裸片边缘长度的传输能力   |
| 面积带宽密度 | GB/s/mm² | 单位键合面积的数据传输能力   |
| 互联能效   | pJ/bit   | 每比特数据跨裸片传输的能量成本 |

把 $qB$ 用作跨片字节率，$B$ 用作 HBM 均衡读取的返回总量。若都要经过一个垂直端口，再取 $B_V$ 的上限。跨片返回功率按 $8qB e_{\mathrm{ret}}$ 计算，增量传输能耗与接口总能耗分开。
在对比 UCIe、BoW、NV-HBI 等接口时，要严格区分单向带宽、双向带宽、原始传输速率以及有效载荷带宽，避免将不同口径的数字直接放在同一张柱状图中。

### 6.2 供电、散热、测试与良率

沿 PCB、焊球、基板、C4、TSV 与电源网格对照供电和回流。用 $\Delta V\approx IR+L\,\mathrm dI/\mathrm dt$ 解释瞬态压降，回到 ISSCC 第 14、19 页核对去耦与相对时序。比较 2.5D 与 3D 的热源位置、投影面积与温升，再讨论良率及测试插入点。

[fig-pdn](images/pdn.png) · [fig-power](images/power.png) · [fig-stco](images/stco.jpg) · [fig-screening](images/screening.png)

结合 imec 的原始热分析图，对照相同冷却条件的基线与改变频率、冷却条件后的结果。

重点介绍：

- 多层有源逻辑的功耗密度。
- 不同堆叠层的热传导路径。
- 中间层热点以及温度分布不均匀。
- 垂直供电网络及 IR Drop。
- 缩短数据搬运路径带来的动态功耗收益。
- 散热结构、堆叠规划对持续工作频率的限制。

[何庭波 9 月预印本](https://arxiv.org/pdf/2609.04287) 第 4 页 Figure 1 给出 NPU、GPU 和 CPU 的不同工作点。

**预印本 Figure 1 中的 NPU 工作点**

|工作点|性能（TOPS）|归一化功耗|归一化功耗密度|
|---|---:|---:|---:|
|平面|29|1.00|1.00|
|折叠，等性能|29|0.34|0.27|
|折叠，Turbo|70|1.37|1.07|

不过，应该同时说明：

- 等性能模式下的功耗下降与 Turbo 模式下的性能提升是两个不同的工作点。
- 功耗密度下降不等于所有堆叠层的结温必然下降。
- 移动 SoC 的功耗结果不能直接外推到千瓦级 AI 加速器。
- 该数据是作者报告的研究结果，不应描述为独立第三方验证。

**封装良率、测试与制造成本**

先筛选，后装配，再验证完整互联。

重点包括：

- Known Good Die（KGD）筛选。
- 裸片测试与堆叠后测试。
- 键合界面的缺陷与可靠性。
- 多裸片组装的良率累积。
- Interposer、基板、HBM 和封装成本。
- 不同集成方案之间的性能、功耗、面积、成本及良率取舍。

用一段总结结束第五章硬件主线：AI 芯片的计算能力不仅取决于算术单元和制造节点，也取决于架构重新划分、存储组织、互联密度以及先进封装所允许的物理集成规模。

## 四、章节衔接

以一笔权重读取串联 5.4–5.6 的片上计算、5.7–5.9 的存算关系和本节的跨片与跨层集成。第 6 章延伸到设备间的带宽竞争。本节不展开模型容量、软件映射或实验。

## 五、韬定律原始资料

**华为发表韬（τ）定律**

2026 年 5 月，IEEE ISCAS 主旨演讲。

用于本节技术背景及四层优化框架。

[华为官方发布](https://www.huawei.com/cn/news/2026/5/ieee-iscas-tau-scaling)

**A Time Scaling Theory for Multi-Layer Electronic Systems**

2026 年 7 月，正式发表的立场论文。

作为韬定律、Gear Ratio、LogicFolding、混合键合及技术路线图的主要依据。

[期刊正式版](https://doi.org/10.1007/s11432-026-5028-5) · [论文 PDF](https://scis.scichina.com/en/2026/183401.pdf)

**Huawei's τ Chip Was Supposed to Melt?**

2026 年 9 月，热管理专题预印本。

用于三维集成的功耗、功耗密度与热管理分析。

[arXiv 原论文](https://arxiv.org/abs/2609.04287)

需要明确将论文中已报告的芯片数据、当前技术实现、未来产品路线图分开。例如华为关于 2031 年晶体管密度以及 2035 年硬件集成规模的预测，应标记为技术目标或路线图，不作为已经实现的产品性能。
