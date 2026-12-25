# 6.4 配图来源

自绘图均提供同名 draw.io 源稿与 PNG。作者首轮提供 14 张例图，后续两轮各提供 5 张例图，定稿前另提供 3 张跨图对照示意，分别用于确定技术内容与构图。曲线和热图由实验数据生成。连续的硬件通路图用蓝色追踪请求、绿色追踪响应、紫色表示控制器与事务控制、橙色表示交换与信用反馈、灰色表示物理接口与通用结构。拓扑和工作负载图按各自图例阅读。下表所列厂商链接用于核对连接、协议和原图，书内图档的使用范围见下文。

| 正文文件 | 表达内容与依据 |
|---|---|
| scale-up | 定稿示意 1。从机柜放大到计算托盘 0、GPU A。计算和内存控制器经 NoC 连接端点控制器，托盘接入机柜级交换结构 |
| path（operations、publish 留存） | 例图 3–5 和定稿示意 2。A 发起、B 读出，本例按链路逐跳返还响应信用，读回程按标识匹配，DMA 本地事件与发布分开。发布条件参见 [NVSHMEM Signaling Operations](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html) |
| stack（留存） | 复审例图 1。跟踪一笔读的 TX/RX、读槽、信用与重放记录 |
| channels（留存） | 发送侧四通道与 FC 字段的关系。6.4 只讲通用控制器，协议层次见 6.6。流控计量另核对规范第 127 页表 5-26。白皮书[图 7](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL_UPDATED.pdf#page=7) 和规范[图 5-7](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink200_Specification_v1.0_Evaluation_Copy.pdf#page=126) 从原文查看，未复制评估版图面。© 2024–2025 ULTRA ACCELERATOR LINK CONSORTIUM, INC. ALL RIGHTS RESERVED. |
| [scale-options](scale-options.drawio) | 四种独立的设计示例。左上四卡六边，右上八卡双平面，左下按 NVIDIA [DGX Grace Blackwell Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) 核对计算与交换托盘数，线束仅示意。右下假设 16 颗 Leaf 各接 8 卡、上联 8 颗 Spine，区别于实验二的 64 颗 Leaf、2 颗 Spine。深蓝表示选取的路径或线束 |
| topologies、hierarchy、cut | 例图 8–10。橙色虚线为 Torus 回绕。端口和单向切面由连接关系计算，参见 [Bisection (Band)Width of Product Networks with Application to Data Centers](https://arxiv.org/abs/1202.6291) |
| relay、switch-compare | 复审例图 3、2 及终审例图 2。三种转发机制与 4×4 交换仲裁。依据 [gem5 Garnet 2.0](https://www.gem5.org/documentation/general_docs/ruby/garnet-2/) 的路由、VC 和仲裁逻辑，另设输出队列与反压示例，不对应特定产品电路 |
| reduction | 终审例图 3。公共上行链路的等宽载荷格对比，四格和一格只计向上归约 |
| eight-way | 八卡同预算对比。按两项实验共用的 graph(8, name) 的有向边枚举平衡切面，环、全互联和单级交换的最小单向跨边数分别为 2、16、4 |
| schedule、dit | 复审例图 4、5。八卡完全图高亮活跃链路。按 [Ring Attention](https://arxiv.org/abs/2310.01889) 和 LLMSys-Video 配置绘制四卡 Q 驻留、KV 逐站传递 |
| tp、ep | 例图 11、12。TP 采用全书 50B 配置，EP 图只表示跨 Rank 数据关系 |
| 实验一和实验二 | 拓扑对照使用同一图的端点、交换芯片、双工边与最窄切面。模型切分和链路负载参考例图 13、14。例图 7 的队列演示保留旧入口，见 [复算说明](../labs/README.md) |

## 产品图与原始图号

以下材料用于本地书稿中对具体部件、端口和拓扑的逐图分析。组合图在同名 draw.io 中嵌入独立原始图档，按比例排版，在图外增加分图标签。双击打开源稿后可分别选中原图。各分图缩放比例独立。单图直接使用原始 PNG。产品图的权利归原权利人所有。

| 书内图档 | 原始材料及核对内容 |
|---|---|
| [DGX H100/H200 托盘及端口](dgx-h100-tray.drawio) | NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)。上图来自 [GPU Tray Components](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-gpu-tray.png)，下图来自 [Network Ports](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-port-view.png)。[Table 6](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#network-modules) 核对 GPU 0 对 OSFP4P2、GPU 7 对 OSFP1P1。 |
| [系统拓扑](dgx-h100-topology.png) | NVIDIA，[DGX H100/200 System Topology](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#dgx-h100-200-system-topology)。同书 6.1 的 h100.png 与[官方 PNG](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-system-topology.png) 逐字节一致，直接沿用。参照 [Fabric Manager](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html) 核对四颗交换芯片上的链路分配。 |
| [板卡与机柜](domain.drawio) | 上排左为 ServeTheHome 2023 年 6 月 [MI300 系列发布报道](https://www.servethehome.com/amd-instinct-mi300-is-the-chance-to-chip-into-nvidia-ai-share/)的[八模组 UBB 实物](https://www.servethehome.com/wp-content/uploads/2023/06/AMD-Instinct-Infinity-8x-MI300X-OAM-UBB-Platform-1.jpg)。上排右为 NVIDIA [HGX H100 平台文章](https://developer.nvidia.com/blog/introducing-nvidia-hgx-h100-an-accelerated-server-platform-for-ai-and-high-performance-computing/)的[题图](https://developer-blogs.nvidia.com/wp-content/uploads/2022/03/HGX-H100-8-GPU_16x9.png)。图 1 核对板上四颗 NVSwitch。 |
| [DGX GB200](domain.png) | 下排取自 NVIDIA [硬件指南](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)。[四柜正视图](https://docs.nvidia.com/dgx/dgxgb200-user-guide/_images/hardware-rack-configuration.png)、[计算托盘俯视图](https://docs.nvidia.com/dgx/dgxgb200-user-guide/_images/hardware-compute-tray-top.png)、[交换托盘俯视图](https://docs.nvidia.com/dgx/dgxgb200-user-guide/_images/hardware-nvlink-switch-tray.png)。均取 GB200 版本，每柜单独计数。 |
| [MI300X 基板与节点拓扑](mi300-ubb.drawio) | 左为 Patrick Kennedy / ServeTheHome [SC23 报道第 2 页](https://www.servethehome.com/giagantic-amd-apu-at-sc23-meet-the-amd-mi300a-and-mi300x/2/)的[基板正面实拍](https://www.servethehome.com/wp-content/uploads/2023/11/AMD-MI300X-8-GPU-OAM-UBB-1.jpg)。右为 © 2023–2026 Advanced Micro Devices, Inc.，[ROCm 原图](https://github.com/ROCm/legacy-rocm-build/blob/63fd8390bf645ae3c0c715537025137127f892e3/docs/images/shared/mi300-node-level-arch.png)，保留[文档 MIT 许可](ROCm-LICENSE.txt)。另核对 [CDNA 3 图 9](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf#page=16)，图中使用 ROCm 版本。 |
| [DGX Station](dgx-station.drawio) | © 2018 NVIDIA Corporation，NVIDIA DGX Station: AI Workstation for Data Science and Research Teams，WP-V01。[图 2，PDF 第 6 页](https://www.nvidia.com/content/g/pdfs/dgx-station-wp.pdf#page=6) 与[图 6，PDF 第 14 页](https://www.nvidia.com/content/g/pdfs/dgx-station-wp.pdf#page=14)。直接提取两张内嵌 JPEG，分别为 1034 × 1186、688 × 842。图 2 的 3 号组件对应图 6 的桥接关系。 |
| [HCCS Mesh](hccs-mesh.png) | 昇腾社区，[HCCL集合通信算法开发Hello World示例（超详细）](https://www.hiascend.com/developer/techArticles/20240903-1)，2024。[四点原图](https://www.hiascend.com/p/resource/202409/508110c5bd6b4f7eaae05d72216e3422.png) 是这篇文章给定的 AllGather 示例条件。 |
| [DGX-1 P100](dgx1-system.drawio) | Mark Harris，[NVIDIA DGX-1: The Fastest Deep Learning System](https://developer.nvidia.com/blog/dgx-1-fastest-deep-learning-system/)，NVIDIA，2017。依次为[图 2 整机构成](https://developer.nvidia.com/blog/parallelforall/wp-content/uploads/2017/04/image03.png)、[图 3 Tesla P100](https://developer-blogs.nvidia.com/wp-content/uploads/2016/04/P100_SXM2.jpg)、[图 4 Hybrid Cube Mesh](https://developer-blogs.nvidia.com/wp-content/uploads/2017/04/NVLink-topology-e1491278374674.png)。使用原文 GPU 编号，0 与 2、2 与 6 有直连。 |
| [第三代 NVSwitch](nvswitch-hopper.drawio) | Ashraf Eassa、Alex Ishii、Ryan Wells，[Upgrading Multi-GPU Interconnectivity with the Third-Generation NVIDIA NVSwitch](https://developer.nvidia.com/blog/?p=53977)，NVIDIA，2022。依次为[图 3 芯片布局](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVSwitch-chip-characteristics-1.png)和[图 4 端口逻辑](https://developer-blogs.nvidia.com/wp-content/uploads/2022/08/NVSwitch-block-diagram-1.png)。前面的四端口仲裁教学图独立于这款芯片的实现。 |

[HardwareZone 的 H100 介绍](https://www.hardwarezone.com.sg/pc/components/tech-news-nvidia-h100-gpu-hopper-architecture-building-block-ai-infrastructure-dgx-h100-supercomputer/)和[东方财富转载的 GB200 机柜分解](https://caifuhao.eastmoney.com/news/20240925182420687108270)用于比对选图，正文使用 NVIDIA 自有平台图和硬件指南。DGX Station 旧组图保留备查，正文只用其链路配置作对照。

### 使用范围与待核事项

[ServeTheHome 编辑与版权条款](https://www.servethehome.com/about/editorial-copyright-policies/)对摘要引介及回链的单图使用有范围限制，未确认覆盖教材组图和可编辑源稿。两篇文章各取一张实拍供本地核对，公开发行前需另行确认许可。ROCm 的许可仅覆盖右侧拓扑。

本轮未对外发布。上述 NVIDIA 和昇腾原图不随书稿自动获得开放许可。DGX H100/H200 指南的 [Notices](https://docs.nvidia.com/dgx/dgxh100-user-guide/notices.html) 列有事先书面批准等条件，未核实已有授权。公开发行前逐项确认使用依据，范围包括原图、组图和嵌入原图的可编辑文件。保留原有的 [planes](planes.drawio)、[quad](quad.drawio)、[dgx1](dgx1.drawio) 独立示意源稿。旧图配色和重排编号仅适用于旧图。

### UALink 接口及流控图

- UALink 白皮书图 7 的题名为 Transaction Layer Interfaces。规范图 5-7 的题名为 Flow Control Field Relation to Credit Channels。参见[网站条款第 3–4 页](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-Website-Terms-of-Use-Policy_Approved-October-2024.pdf#page=3)和[评估版第 2 页](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink200_Specification_v1.0_Evaluation_Copy.pdf#page=2)。保留官方图页直链，未复制、裁切评估版页面或改动水印。

## TPU v4 论文图

© 2023 Norman P. Jouppi, George Kurian, Sheng Li, Peter Ma, Rahul Nagarajan, Lifeng Nai, Nishant Patil, Suvinay Subramanian, Andy Swing, Brian Towles, Cliff Young, Xiang Zhou, Zongwei Zhou, David Patterson. [TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://doi.org/10.1145/3579371.3589350), ISCA 2023. [出版版 PDF](https://courses.grainger.illinois.edu/CS533/sp2026/reading_list/13a.pdf) 首页标明 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。以下图片保留原作许可，各自取自出版版对应图面，裁掉页边、周边正文和外部图注，按原比例栅格化。未修改图内数据、标记或颜色。

- tpu-board.png 对应第 3 页图 2，封装与板卡原照片。
- tpu-cube.png 对应第 2 页图 1，立方体及 OCS 连接。
- tpu-torus.png 对应第 4 页图 5，常规和扭转环面。
