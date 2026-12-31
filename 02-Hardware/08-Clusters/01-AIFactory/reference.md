<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.1 从 HPC 到 AI 数据中心

[PLAN](PLAN.md) · [238 页与正文对应](lecture-pages.md) · [课件原图](course-images.md) · [分图与出处](image-sources.md)

**课程底稿**　ZOMI [《计算集群之路》系列](https://www.bilibili.com/video/BV1s5KfzzEbo)与[讲义目录](https://github.com/Infrasys-AI/AIInfra/tree/b97c0385ba07a62a717d82a0e7aed2927f12fc35/01AICluster/01Roadmap)。以下按仓库这一修订的 PDF 页序定位。讲义用来确定讲法，机器数量、生产部署和性能记录另查系统资料。

## 1 算力与集群计算

[01Define.pptx](01Define.pptx)

- **1.1 算力的基本概念**　P4-10。计算量、设备吞吐和限定时间内的有效产出有不同的量纲。
- **1.2 高性能计算的应用**　P11-15,26-27。数值求解的精度和时限共同决定需求。
- **1.3 并发计算与并行计算**　P16-17。分清任务交错推进与同时执行的条件。
- **1.4 计算集群的形态与分类**　P18-25,28-32。比较科学计算、云服务和智能计算的资源组织单位。

## 2 HPC 硬件发展趋势

[02TrendHard.pptx](02TrendHard.pptx)

- **2.1 高性能处理器**　P7-18,32。取舍向量、众核和异构路线时先看并行度和数据位置。
- **2.2 高性能互联**　P19-22。网卡卸载、网络拓扑与应用通信模式需要匹配。
- **2.3 高性能存储**　P23-27。让近端带宽、共享容量与持久性分别适应数据的使用周期。
- **2.4 高性能服务器**　P28-31,34。机架、刀片、整柜的共享边界决定密度和持续运行能力。

## 3 HPC 基础软件与应用软件

[03TrendSoft.pptx](03TrendSoft.pptx)

- **3.1 编译器与运行时**　P7-11。从主机编译扩展到多种设备目标和执行环境。
- **3.2 高性能计算库**　P12-16。数学接口把算法复用和硬件适配分开。
- **3.3 并行存储软件**　P17-20。区分文件接口、布局、元数据和数据通路。
- **3.4 通信中间件**　P21-24。将进程通信扩展到设备间的集合操作。
- **3.5 集群资源管理与调度**　P25-29。比较批作业和持续服务所需的资源保证。
- **3.6 行业应用软件**　P30-36,38。领域代码逐步沉淀为社区软件和多学科工作流。

## 4 计算产业的早期发展

[04Develop1.pptx](04Develop1.pptx)

- **4.1 奠基时代（1945—1970）**　P6-17。专用机器、兼容系列和不同价格带的计算机共存。
- **4.2 通用架构时代（1971—1995）**　P18-21。通用接口扩大产业规模，向量机保留专用优势。
- **4.3 从集中计算走向网络化计算**　P22-25。网络连接通用部件，牧村波解释标准化与定制化的往复。

## 5 互联网与云计算数据中心

[05Develop2.pptx](05Develop2.pptx)

- **5.1 传统 IDC 与互联网数据中心**　P6-14。从托管设备到分片服务和离线数据处理。
- **5.2 移动互联网数据中心**　P18,24。持续连接、实时更新和交易高峰改变状态放置。
- **5.3 云计算与大数据时代**　P15,18-21。通用组件、混部和存算解耦改变供给方式。
- **5.4 IaaS、PaaS 与 SaaS**　P13-17。以用户与服务商的管理责任区分服务。
- **5.5 超大规模数据中心的发展**　P19-39。从定制主板、开放机柜到园区模块，扩容单位随规模改变。

## 6 AI 计算集群的发展与挑战

[06Challenge.pptx](06Challenge.pptx)

- **6.1 大模型与 AI 算力发展**　P3-9。比较通算负载分散与模型计算集中，区分参数量与计算量。
- **6.2 从 HPC、云计算到 AI Infra**　P14-19。模型并行组成为资源池需要整体交付的单元。
- **6.3 大规模 AI 集群的系统挑战**　P10-15,23-29。用单机执行、并行扩展和有效运行时间分析损耗。
- **6.4 AI 集群软硬件体系**　P17-22。连接机房配套、硬件平台、软件和业务。

## 7 AI Infra 五层系统架构

[07Architecture.pptx](07Architecture.pptx)

- **7.1 AI Infra 五层系统架构总览**　P3-6。全栈垂直优化与横向资源复用是两条设计轴。
- **7.2 L0 基建楼宇系统**　P7-9。区分建设条件与可交付的机房空间。
- **7.3 L1 物理基础设施**　P8-11。供电、散热和承重共同限制设备密度。
- **7.4 L2 算力底座**　P12-23。结合计算节点、四个网络平面和多协议存储观察集群。
- **7.5 L3 算力使能平台**　P24-27。基础使能、平台、资源管理与跨域运维协同。
- **7.6 L4 应用与服务**　P5-6,27。从 HPC、AI、大数据业务回推各层需要提供的能力。

## 课程转写与核对

- 第一讲 P10 是历史预测，P27 的模型预算问题与第六讲 P8 连读。1.2 以 Frontier 机房和三维网格的笔形分区对照，六类科学计算图集作延伸阅读。第二讲 P16 的 A64FX 采用 512 位 SVE，48 个计算核心。P13 的核心数按 Fu 等原论文校正为 4 × (1 + 64)，区分芯片逻辑与整机网络。应用强扩展结果归入第三讲。
- 第四讲 P7、10、18、19 用作分期线索。第二段从 1971 起，避免 1970 重叠。P10、19 的时间轴有创立、发布及产品年份混用，改取 P11、14、21、22 的原始图组。贝尔讨论计算机类别，牧村讨论半导体定制周期。二者都是经验观察。
- 第五讲 P13–17 按运维责任划分服务，不把三种服务写成代际替换。P18、24 之间补出移动业务的独立视角。P25–36 涉及的异构平台和 DGX-1 与第六讲合读。
- 第六讲 P7 统计处理器周期，P8–9 的 MoE 总参数与激活参数按 DeepSeek-V3 原报告校正。P24–25 的经验拆解不当成无条件恒等式。第七讲 P7–11 合讲 L0/L1，按 P5–6 的职责拆开。P9–11 的占位数字不作为产品指标。L4 依据 P5–6 与第六讲 P21–22，独立成节。P17–22 是一套组网示例。

## 工程资料与统计口径

**图 3 · Frontier 上的湍流计算**　(a) [ORNL 机房实景](https://nccs.ornl.gov/) 与本节 Frontier 硬件组图使用同一原片。(b) 依据 [Yeung 与 Ravikumar，NASA AMS 讲座，2024](https://www.nas.nasa.gov/assets/nas/pdf/ams/2024/AMS_20240627_Yeung-Ravikumar.pdf#page=9) 的二维分解与数据重排绘制。每幅绿色长条表示该布局中的一个分区，分区数量仅作示意。对照 [原图集](images/science-workloads.png) 中 WRF 的近邻交换。

**六类科学计算的图像依据**　[Georgia Tech / OLCF，The New Frontier of Fluid Turbulence Simulations，2026](https://www.olcf.ornl.gov/2026/02/09/the-new-frontier-of-fluid-turbulence-simulations-35-trillion-grid-points/)展示 32,768³ 网格上的压力脉动。[Boeing / OLCF，Aircraft Simulations Scale New Heights with Frontier Supercomputer，2026](https://www.olcf.ornl.gov/2026/11/10/aircraft-simulations-scale-new-heights-with-frontier-supercomputer/)可对照看机翼上从层流到湍流的过渡。[NCAR 并行讲义第 11–13 页](https://www2.mmm.ucar.edu/wrf/wrf_tutorial_linked_files/WRF_Computation.pdf)讲解分区与 Halo 交换。[MFEM，Serial Tutorial，Example 2](https://mfem.org/serial-tutorial/)给出弹性梁变形。神威论文图 3 和图 8 分别对应 CAM 与 CLM 耦合的气压场和硅纳米线温度场。[Springel 等，The Millennium Simulation，2005，暗物质密度切片](https://wwwmpa.mpa-garching.mpg.de/galform/virgo/millennium/)按同一尺度选取两个红移。[Liu 等，swPHoToNs: Toward Trillion-Body-Scale Cosmological N-body Simulations on Sunway TaihuLight Supercomputer](https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.12640)用于分析负载重分配，图像没有混用两项研究的署名。[Belli、Hemman，Frontier Supercomputer Shines New Light on the Secret to Self-Heating Fusion Plasma，OLCF，2026](https://www.olcf.ornl.gov/2026/12/15/frontier-supercomputer-shines-new-light-on-the-secret-to-self-heating-fusion-plasma/)展示 JET 的 CGYRO 计算结果。

**应用手册与原始论文**　[WRF Software & Computation](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/wrf_software.html#computation) 读 patch、tile 和 halo。[Web Search for a Planet: The Google Cluster Architecture](https://storage.googleapis.com/gweb-research2023-media/pubtools/4448.pdf#page=2) 第 23 页图 1 区分索引与文档阶段。

**实物断代**　[Computer History Museum，Google server assembly，1999，Object ID 102662167，© Mark Richards](https://www.computerhistory.org/revolution/the-web/20/391/2074) 标注机架的引入年份。Google 查询路径取自 2003 年论文，照片不承担还原论文部署的功能。

**系统比较**　[The Tail at Scale](https://research.google/pubs/the-tail-at-scale/) 读多分片汇合。把持续在线与同步迭代的延迟来源分开。

**标准**　[NIST SP 800-145，The NIST Definition of Cloud Computing](https://csrc.nist.gov/pubs/sp/800/145/final) 的资源池与按需自助。照片与结构不是同一层证据。

**封装与机柜**　[Computer History Museum，Cray-1 Logic Column cutaway，© Mark Richards](https://www.computerhistory.org/revolution/supercomputers/10/7/17) 与 [Sandia National Laboratories，Sandia’s ASCI Red，2006](https://newsreleases.sandia.gov/releases/2006/asci-red-decom.html) 分别对应逻辑柱布线与可维护的机柜。[Sandia 讲义 PDF 第 5 页](https://www.sandia.gov/app/uploads/sites/210/2024/06/CSAIL-talk-v3SAND.pdf)单列不同上榜年份的系统数据，不能直接合并到 ORNL 三代节点对比中。

**系统论文和设计报告**　[Russell，The CRAY-1 Computer System](https://tcm.computerhistory.org/ComputerTimeline/Chap44_cray1_CS2.pdf) 表 1 与 Chaining。[ASCI Red](https://www.top500.org/resources/top-systems/asci-red-sandia-national-laboratory/) 和 [NASA Beowulf](https://spinoff.nasa.gov/Spinoff2020/it_1.html) 讨论通用器件与整机并行。[Fu 等，The Sunway TaihuLight supercomputer: system and applications](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，2016，[可读 PDF 第 4、9 页](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4) 图 1、2、4。用 4×65、40×4×256 核对两级数量，CAM 曲线只比较同核心组数下的程序。[Dongarra，Report on the Sunway TaihuLight System](https://www.netlib.org/utk/people/JackDongarra/PAPERS/sunway-report-2016.pdf) 图 6–10 看物理装配。[Frontier’s Architecture](https://www.olcf.ornl.gov/wp-content/uploads/Frontiers-Architecture-Frontier-Training-Series-final.pdf#page=8) 第 6、8、10 页核对封装、GCD、节点，另见 [2022 年 6 月 TOP500](https://top500.org/lists/top500/list/2022/06/)。

**历史数据与复算**　历史趋势图使用 [TOP500](https://www.top500.org/lists/top500/) 和 [Green500](https://www.top500.org/lists/green500/) 2014 至 2026 年偶数年 6 月的工作簿。[分期统计](images/top500-trends.csv) 给出七期数据、单位及 14 份原表地址。每期独立处理 500 条 TOP500 记录，跨期不去重，不能把同一机器历次参测当成新增装机。

- 取当期 TOP500 排名第一的 Rmax、Rpeak 和 Power。2014、2016 年的 GFLOPS 除以一百万，后续 TFLOPS 除以一千，统一为 PFLOPS。功率由 kW 除以一千得到 MW。2014 至 2026 年首位实测性能之比为 2198.4 ÷ 33.8627 ≈ 64.92，参测功率之比为 42.22 ÷ 17.808 ≈ 2.37。ORNL 设计规格不参与这一计算。

- 按 Accelerator/Co-Processor 字段归类。忽略大小写，含 NVIDIA、K20M、AMD Instinct、AMD FirePro、AMD Vega、ATI HD、Intel Data Center GPU 的记录计入 GPU，含不同协处理器的混合系统仅计一次。None 表示未列加速器，剩余为其他。该口径不判定处理器内部是否异构。GPU 系统台数除以 500 得到台数占比，其 Rmax 之和除以全榜 Rmax 之和得到性能占比，不能解释为 GPU 独自完成的运算比例。

- 优先将 Interconnect 型号含 Slingshot 的记录独立列出。其余按 Interconnect Family 合并 10G、Ethernet 和 Gigabit Ethernet 为以太网，Infiniband 单列，剩余为其他。不同年份家族标签可能变化，不能据此推断协议市场份额。

- 单独取同期 Green500 榜首的 HPL 能效。2014、2016 年 MFLOPS/W 除以一千，后续直接用 GFLOPS/W。两榜首位通常为不同系统，不能将两栏相除推导功率或能耗。

**网络实物与图解**　TH Express-2 原报告图 12、13、RIKEN 的 Tofu-D 接口与 [Glenski，Frontier System Architecture，HPE / OLCF，2023，第 9、11 页](https://www.olcf.ornl.gov/wp-content/uploads/2-15-23-Frontier-System-Architecture-public-v7.pdf) 中的 Slingshot 分组图共用一幅图。区分节点接口、交换层次和系统拓扑。

**架构资料**　[Dongarra，Visit to the National University for Defense Technology Changsha, China](https://www.netlib.org/utk/people/JackDongarra/PAPERS/tianhe-2-dongarra-report.pdf)，2013，图 1、2、12、13、15 对应 Xeon Phi 初版。核对 [2013 年榜单](https://www.top500.org/lists/top500/2013/06/highlights/)。[RIKEN，About Fugaku](https://www.r-ccs.riken.jp/en/fugaku/about/) 读 A64FX、Tofu Interconnect D、LLIO。ORNL 架构讲义第 13–18 页读分组，不把教学小图当作实际端口表。

**存储路径**　[Osborne，Bringing Lustre to the Masses Through a Fully-Managed Cloud Service，LUG 2023，第 11 页](https://wiki.lustre.org/images/1/13/LUG2023-Amazon_Lustre_FSX-Osborne.pdf#page=11) 标出客户端的两个角色。[OLCF，Orion，2022-P07557](https://www.olcf.ornl.gov/olcf-resources/data-visualization-resources/orion/) 配合 HPE 2023 年讲义的计算节点、交换网络与存储路径，服务节点数与存储目标数分开列出。另见 [RIKEN 2025 年 LLIO 讲义第 2、4–6 页](https://www.r-ccs.riken.jp/fugaku/docs/workshop/2025/others/Fugaku_User_Briefing_Topic-LLIO_202507.pdf)。

**系统手册**　[NCAR，Scratch Lustre file system](https://ncar-hpc-docs.readthedocs.io/en/stable/storage-systems/glade/lustre/) 的文件条带图和 [OLCF，Data and Storage](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html#data-and-storage) 的 Orion 与节点临时空间，区分写入完成与可跨作业重启。

**标准与用户文档**　[MPI 4.1](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/mpi41-report.htm)、[OpenMP 5.2](https://www.openmp.org/spec-html/5.2/openmpse3.html)、[LAPACK and the BLAS](https://www.netlib.org/lapack/lug/node11.html)、[MFEM 4.9 ex2p](https://docs.mfem.org/4.9/petsc_2ex2p_8cpp_source.html) 第 161、303、314、347 行。[Slurm Quick Start User Guide](https://slurm.schedmd.com/quickstart.html#arch) 图 1、2 与 [Frontier User Guide](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html#gpu-mapping) Example 3 核对作业步骤、16 个 rank 和 16 个设备。现行手册 9,856 节点与历史 9,408 分开。

**系统论文**　[GFS 图 1](https://storage.googleapis.com/gweb-research2023-media/pubtools/4446.pdf#page=3) 客户端读路径，[MapReduce 图 1](https://storage.googleapis.com/gweb-research2023-media/pubtools/4449.pdf#page=3) 与 §3.3 失败重算，[Bigtable 图 4](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/68a74a85e1662fe02ff3967497f31fda7f32225c.pdf#page=4) 定位 tablet。三篇分别解释存储、批处理和表访问，避免倒推 2003 年查询链。

**工程白皮书** AWS，[Regions — AWS Fault Isolation Boundaries](https://docs.aws.amazon.com/whitepapers/latest/aws-fault-isolation-boundaries/regions.html)

**数据库与服务论文**　[OceanBase 关系数据库架构](https://xblk.ecnu.edu.cn/EN/abstract/abstract25014.shtml)，2014，摘要的通用机与无共享设计。[OceanBase: A 707 Million tpmC Distributed Relational Database System](https://www.vldb.org/pvldb/vol15/p3385-xu.pdf)，2022，图 1、15 核对版本和事务。[PaxosStore: High-availability Storage Made Practical in WeChat](https://www.vldb.org/pvldb/vol10/p1730-lin.pdf)，2017，图 1、2 分开数据模型、共识与存储引擎。[神龙技术演进](https://developer.aliyun.com/article/767355) 中双十一数据为业务峰值，不能当作数据库基准。

**服务器侧的 I/O**　[阿里云开发者社区，阿里云发布新物种神龙云服务器，2017](https://developer.aliyun.com/article/223516) 的实例对照和物理接入图，配合 FAST 2023 盘古图 1，区分实例提供的接口和数据实际驻留的位置。

**资源与持久化**　[Fuxi: a Fault-Tolerant Resource Management and Job Scheduling System at Internet Scale](https://eprints.whiterose.ac.uk/id/eprint/91136/1/vldb2014.pdf) 图 1、2 和 5,000 台服务器的测试条件。[More Than Capacity: Performance-Oriented Evolution of Pangu in Alibaba](https://www.usenix.org/conference/fast23/presentation/li-qiang-deployed) 对应 [FAST 2023 正确版本](https://www.usenix.org/system/files/fast23-li-qiang_more.pdf) 图 1、2、9，区分不同代际。[Borg 图 1](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/)、[Borg, Omega, and Kubernetes](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/44843.pdf) 与 [EC2](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html) 比较交付对象。

**系统建设**　[WSC 第三版](https://pages.cs.wisc.edu/~shivaram/cs744-readings/dc-computer-v3.pdf#page=38) 图 2.1，[OCP Triplet](https://www.opencompute.org/documents/server-chassis-and-triplet-hardware-v10) 图 3、6，[Jupiter Rising](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/43837.pdf#page=8) 图 13、14。[阿里千岛湖数据中心湖水制冷绿色节能技术解析](https://developer.aliyun.com/article/218478) 和腾讯 [Why T-block？](https://developer.cloud.tencent.com/article/1659420) 追踪机房、供电、园区、预制与装配。

**设备接口**　[AWS X2gd](https://aws.amazon.com/ec2/instance-types/x2g/) 核对 Arm 实例，[NVIDIA BlueField](https://www.nvidia.com/en-us/networking/products/data-processing-unit/) 核对网络、存储卸载。

**早期 AI 系统**　[Large Scale Distributed Deep Networks](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/40565.pdf#page=3) 图 1、2。[第一代 TPU](https://arxiv.org/pdf/1704.04760v1#page=4) 图 3、4。区分 2015 年部署与 2017 年论文。 另参见 [NVIDIA DGX-1](https://developer.nvidia.com/blog/dgx-1-fastest-deep-learning-system/)。

**原图**　[第七讲原稿](07Architecture.pptx)第 5 页保留分层、机房剖面与引线。正文采用[原图的分组 SVG](images/AI-Infra-Five-Layer.svg)。另附[高性能计算 HPC 定义](01Define.pptx)、[发展历程上篇](04Develop1.pptx)和[下篇](05Develop2.pptx)。

**评价边界**　[Google 数据中心 PUE](https://datacenters.google/efficiency/) 说明同一统计范围内设施与 IT 用电的关系。

**业务口径**　[PaLM](https://arxiv.org/abs/2204.02311) 中的 Model FLOPs Utilization 用于解释模型、软件与硬件的共同影响。[DistServe](https://arxiv.org/abs/2401.09670) 用满足服务目标的请求率衡量服务能力。

## 计算集群之路

[合集](https://www.bilibili.com/video/BV1s5KfzzEbo/) · 5723781

| 视频 | 时长 | BV 号 | CID | 对应内容 |
|---|---|---|---|---|
| [01 什么是集群计算](https://www.bilibili.com/video/BV1s5KfzzEbo/) | 21:40 | BV1s5KfzzEbo | 30712332864 | 1.1–1.4 |
| [02 通过 HPC 看 AI Infra 发展](https://www.bilibili.com/video/BV16A3wzEELU/) | 32:24 | BV16A3wzEELU | 30765482532 | 2.1–2.4 |
| [03 深度剖析 HPC 软件和应用](https://www.bilibili.com/video/BV1Sr3YzXEQa/) | 23:19 | BV1Sr3YzXEQa | 30819877532 | 3.1–3.6 |
| [04 HPC 发展历程（上）](https://www.bilibili.com/video/BV1vugAzgEMK/) | 19:42 | BV1vugAzgEMK | 31102602285 | 4.1–4.3 |
| [05 HPC 发展历程（下）——从云到 AI 智算中心](https://www.bilibili.com/video/BV14kgizdEmc/) | 23:18 | BV14kgizdEmc | 31179934300 | 5.1–5.5 |
| [06 AI Infra 分层介绍](https://www.bilibili.com/video/BV1C28dzWErf/) | 36:16 | BV1C28dzWErf | 31364089815 | 6.1–6.4 |
| [07 AI Infra 五层系统架构详解](https://www.bilibili.com/video/BV1KD8zz2EeP/) | 20:03 | BV1KD8zz2EeP | 31385979244 | 7.1–7.6 |
## 新增资料核验

- **技术文档** [TOP500 · June 2026](https://www.top500.org/lists/top500/2026/06/)
- **技术文档** [NVIDIA · CUDA Compiler Driver NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)
- **技术文档** [华为 · CANN 昇腾异构计算架构](https://www.hiascend.com/cann)
- **技术文档** [NVIDIA · CUDA-X Libraries](https://developer.nvidia.com/cuda/cuda-x-libraries)
- **技术文档** [Lustre · Introduction to Lustre](https://wiki.lustre.org/Introduction_to_Lustre)
- **技术文档** [Ceph · Architecture](https://docs.ceph.com/en/mimic/architecture/)
- **技术文档** [SchedMD · Slurm Workload Manager Overview](https://slurm.schedmd.com/overview.html)
- **技术文档** [Kubernetes · Cluster Architecture](https://kubernetes.io/docs/concepts/architecture/)
- **产业史料** [University of Pennsylvania · ENIAC](https://penntoday.upenn.edu/news/penns-eniac-worlds-first-electronic-computer-turns-80)
- **产业史料** [IBM · System/360](https://www.ibm.com/history/system-360)
- **产业史料** [Gordon Bell · Bell’s Law for the Birth and Death of Computer Classes](https://www.microsoft.com/en-us/research/publication/bells-law-for-the-birth-and-death-of-computer-classes-a-theory-of-the-computers-evolution/)
- **产业史料** [IBM · The IBM Personal Computer](https://www.ibm.com/history/personal-computer)
- **产业史料** [Tsugio Makimoto · Makimoto’s Wave](https://www.shmj.or.jp/makimoto/en/pdf/makimoto_E_04_01A.pdf)
- **产业史料** [Parallelization in co-compilation for configurable accelerators](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1998/aspdac98/pdffiles/01b_3.pdf#page=1)
- **产业史料** [Alibaba Cloud · A Decade of Evolution of Alibaba’s Databases, Part 1](https://www.alibabacloud.com/blog/594444)
- **研究论文** [Kanev 等 · Profiling a Warehouse-Scale Computer，图 1、2](https://research.google/pubs/profiling-a-warehouse-scale-computer/)
- **研究论文** [Hoffmann 等 · Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- **研究论文** [DeepSeek-AI · DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- **技术文档** [华为 · Computing 2030](https://www.huawei.com/en/giv/computing-2030)
- **研究论文** [Hennessy 与 Patterson · A New Golden Age for Computer Architecture](https://doi.org/10.1145/3282307)
