<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.5 NVLink 与 NVSwitch 资料与复算记录

本页配合[正文](main.md)使用。文献编号与正文相同。6.4 已给出有向切面与通信域的定义，本节用真实端口和布线核算容量，在 4.4 说明通向 6.6 开放互联标准的兼容边界。

## 原图与教学图

硬件原图版权归 NVIDIA，论文图版权归原权利人。下列组合图仅按分图裁切、独立等比缩放和增加外部说明。第三方素材用于本地教学分析，正式出版前需逐项核对授权。

| 正文位置 | 图源与处理方式 |
|---|---|
| 1 | [历代拓扑组图](images/evolution.drawio)依次使用文献 2 第 5、20 页，文献 3 图 2、文献 4 图 4、文献 5 图 11。附[原始节点对照页](images/generations.png)，其底部指标保留厂商口径。 |
| 2.1 | [Lane 与 Link](images/lanes.drawio)按单向 Lane 组织与标称容量列示。文献 6 与文献 5 的 Rubin 数字分开计算，不据此反推 Lane 数与物理线速。 |
| 2.2 | [端点组合](images/endpoint.drawio)合用 Hot Chips 2018 第 6 页、Hopper 架构文章图 1 及 Hot Chips 2022 第 3 页。 |
| 2.2 | [报文](images/packet.drawio)仅对 GP100 的两个包长示例按等效容量着色。[远端读](images/remote-read.drawio)上下行表示同一硬件的两个方向，4 KB 是多个读响应的总有效载荷。 |
| 3.1 | [五代 ASIC 对照](images/switch-generations.drawio)仅计公开端口。[第三代](images/sharp-asic.drawio)合用文献 18 图 3、4。[机柜交换](images/switch-pair.drawio)对照单颗芯片与整托盘，算力分别按 ASIC 与托盘统计。 |
| 4.1 | [DGX-1](images/dgx1.drawio)沿用白皮书图 2–4。[DGX-2](images/board-path.drawio)将 Hot Chips 2018 第 20、23 页与技术概览图 1 合用。 |
| 4.2 | [H100 扩展](images/h100-system.drawio)组合 Hot Chips 2022 第 16–19 页。该报告第 20 页的多节点拓扑见正文开篇的演进图。 |
| 4.2 | [EGM 原图](images/egm.png)来自[文献 20 图 11 的原始 PNG](https://developer-blogs.nvidia.com/wp-content/uploads/2022/11/memory-access-grace-hopper-superchip.png)。中央 NVLink 需结合文献 3 图 2 读，未画每级交换设备。 |
| 4.3 | [两代机柜](images/plane-compare.drawio)取 GB300 参考架构图 4 与 Rubin 架构文章图 11。机柜装配位置另见[原始机柜图](images/rack.png)。 |
| 4.3 | [144 GPU 假想平面](images/leaf-spine.drawio)中 4×36 = 2×72 = 144 条层间连接。若 36 股流都选相同的 18 条上行，仍有竞争。 |
| 4.3 | [二分容量图](images/cuts.drawio)按下表计算，横轴为对数。实测吞吐只在正文引用文献 8 的实验处使用。 |
| 4.3 | [实验一曲线](images/read-curve.drawio)按实验一默认配置绘制。纵轴为单向有效 GB/s，横轴按四倍间距采样。 |
| 5.1 | [Ulysses 原图](images/ulysses.png)从[原始论文](https://arxiv.org/pdf/2309.14509)第 4 页裁取图 2，保留符号说明。 |
| 5.1 | [TP 和 EP](images/tp-ep.drawio)左侧从[论文 PDF](https://arxiv.org/pdf/1909.08053)取图 3(a)，右侧为两条独立 token 路由示意。 |
| 5.2 | [单层时间图](images/moe-time.drawio)按实验二的默认输出绘制。各条时间线共用线性尺度。 |

## 容量与实验校验

下表只计 NVLink，端点与切面均取单向。对称全双工时，两个方向都跑满才对应两倍的总量。

| 系统 | GPU 数 | 每 GPU 发送 GB/s | 单向切面 GB/s 的来源 |
|---|---:|---:|---|
| DGX-1 | 8 | 80 | 4 × 20 = 80 |
| DGX-2 | 16 | 150 | 48 × 25 = 1,200 |
| DGX A100 | 8 | 300 | 4 × 300 = 1,200 |
| HGX H100 | 8 | 450 | 4 × 450 = 1,800 |
| 32 节点 H100 设计 | 256 | 450 | 16 × 72 × 25 = 28,800 |
| DGX GH200 | 256 | 450 | 128 × 450 = 57,600 |
| Blackwell NVL72 | 72 | 900 | 36 × 900 = 32,400 |
| Vera Rubin NVL72 | 72 | 1,500 | 36 × 1,500 = 54,000 |

[实验一](labs/lab.html?topology)用六套直连、节点和机柜配置对照，跨节点的两套 256 GPU 方案仅列在容量图中。Rubin 按 36 份等分估算，未从端点带宽反推 PHY 线速。

[实验二](labs/lab.html?moe)以 EP 32、Prefill 256×64 个 token、均匀路由、双向 BF16、每专家一行、端点单向 900 GB/s、每八卡域出口单向 400 GB/s 为默认工作点。每阶段启动 5 µs，专家持续算力假设为每 GPU 250 TFLOPS。

- 单域与分域两阶段通信分别为 226.7057067 和 3,029.89888 µs，分域除以单域为 13.364899 倍。
- 两者均加上 2,628.519985 µs 计算，得到 2.855226 和 5.658419 ms，比值为 1.981776 倍。各项在取比值前保留原始精度。
- 模型只串行计算 Dispatch、路由专家 GEMM 和 Combine。结果不代表端到端吞吐或 Goodput。

实验一默认把 G0 的数据送到 G8，八卡平台改为 G7。DGX-1 无此直连。128 × 4 KB 的窗口每 1 µs 周转一次，速率上限为 524.288 GB/s，两款 NVL72 在模型中同受此限。实验二按 93 MB × 1,048,576 B/MB 除以 900,000 B/µs，得到 108.35285 µs。

在本节目录运行以下命令可复查冻结配置、拓扑、专家路由和时间比。CUDA 示例需另备支持 P2P 的双卡主机。

```bash
python3 labs/sync.py --check
node labs/check.js
```

## 资料索引与阅读位置

1. []{#ref-1}**会议报告** Krishnan Geeyarpuram，[Building Custom AI Infrastructure with NVLink Fusion](https://hoti.org/assets/slides/2025_08_21_day2_Invited_talk_NVIDIA_NVLink_Fusion.pdf)，Hot Interconnects，2025

   第 4、7 页核对 NVL72 机柜、线缆与 18 个交换平面。第 9–13 页区分定制 CPU、XPU、DMA 与 PE 直接访存，以及 NCCL、管理软件的 HAL。

2. []{#ref-2}**会议报告** Alexander Ishii、Ryan Wells，[THE NVLINK-NETWORK SWITCH: NVIDIA’S SWITCH CHIP FOR HIGH COMMUNICATION-BANDWIDTH SUPERPODS](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)，Hot Chips 34，2022

   第 3、5 页给出端口语义和四代节点。第 12、16–20 页核对地址转换、外部网络、OSFP、32 台服务器和 18 台外部交换设备。

3. []{#ref-3}**技术文章** Pradyumna Desale，[Announcing NVIDIA DGX GH200: The First 100 Terabyte GPU Memory System](https://developer.nvidia.com/blog/announcing-nvidia-dgx-gh200-first-100-terabyte-gpu-memory-system/)，2023

   图 2 给出 DGX GH200 两级胖树。按八个 Superchip 一组、32 组、36 台二级设备核对。

4. []{#ref-4}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，NVIDIA NVL72 AI Factory

   图 3、4 将计算托盘内的 C2C、PCIe 与机柜 GPU 交换网络分开，核对 72 端点与 18 平面。

5. []{#ref-5}**技术文章** Kyle Aubrey，[Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)，2026 年 1 月 5 日，查阅于 2026 年 12 月 24 日

   图 11 核对 36 个交换平面，架构文章按双向 3.6 TB/s 每 GPU，整柜约 260 TB/s。核对托盘 SHARP 指标。

6. []{#ref-6}**产品规格** NVIDIA，[NVIDIA Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)，未标注发布日期，查阅于 2026 年 12 月 24 日

   产品规格表按 GPU、Superchip、机柜分别列出 3、6、216 TB/s。统一二分图和实验一采用此口径。该页未列发布日期，与文献 5 同于 2026 年 12 月 24 日查询。不推断差异成因。

7. []{#ref-7}**白皮书** NVIDIA，[NVIDIA Tesla P100: The Most Advanced Datacenter Accelerator Ever Built Featuring Pascal GP100, the World’s Fastest GPU](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper-v1.2.pdf)，WP-08019-001_v01.2，2016

   附录 A 第 35–36 页、图 25。核对 128 bit Flit、两个包长示例、重放和 CRC 的覆盖范围。

8. []{#ref-8}**会议报告** Alex Ishii、Denis Foley 等，[NVSWITCH AND DGX-2: NVLINK-SWITCHING CHIP AND SCALE-UP COMPUTE SERVER](https://www.old.hotchips.org/hc30/2conf/2.01_Nvidia_NVswitch_HotChips2018_DGX2NVS_Final.pdf)，Hot Chips 30，2018

   第 6、9–12 页看 GPC、XBAR、首代 NVSwitch 路由和可靠性。第 20、23、24 页核对 Plane Card、链路速率和并发读实测。

9. []{#ref-9}**白皮书** NVIDIA，[NVIDIA A100 Tensor Core GPU Architecture: UNPRECEDENTED ACCELERATION AT EVERY SCALE](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)，V1.0，2020

   第三代 NVLink 的物理速率与每 GPU 12 条 Link。用 4 条 Lane 复算每方向带宽。

10. []{#ref-10}**主题演讲** NVIDIA，[NVIDIA GTC 2024 Keynote](https://s201.q4cdn.com/141608511/files/doc_events/2024/Mar/18/nvidia-gtc-2024-keynote.pdf)，2024

   第 16 页芯片图。核对 NVLink 5 Switch 的两组 36 个端口、双向总量及 FP8 SHARP。

11. []{#ref-11}**白皮书** NVIDIA，[NVIDIA TESLA V100 GPU ARCHITECTURE: THE WORLD’S MOST ADVANCED DATA CENTER GPU](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)，WP-08608-001_v1.1，2017

   NVLink 2 与 POWER9。核对 CPU 侧访存、原子操作、缓存与 ATS 的适用平台。

12. []{#ref-12}**技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022

   图 1 的 H100 SXM 模组。NVLink Network 段落给出节点内外的连接与寻址边界。

13. []{#ref-13}**技术概览** NVIDIA，[NVIDIA NVSWITCH: The World’s Highest-Bandwidth On-Node Switch](https://images.nvidia.com/content/pdf/nvswitch-technical-overview.pdf)，2018

   图 1 的六组板间路径和路由、保护配置。对照 DGX-2 同板与跨板跳数。

14. []{#ref-14}**编程指南** NVIDIA，[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html)，CUDA 12.6.0

   Peer-to-Peer Memory Access 与 Unified Virtual Address Space。核对进程、设备方向及访问资格。

15. []{#ref-15}**接口文档** NVIDIA，[cudaPointerAttributes Struct Reference](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/structcudaPointerAttributes.html)，CUDA Runtime API 12.6.0

   device 字段只对示例中的设备内存解释为物理归属。不要将其泛化到 Managed Memory。

16. []{#ref-16}**接口文档** NVIDIA，[Device Management](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-runtime-api/group__CUDART__DEVICE.html)，CUDA Runtime API 12.6.0

   cudaDeviceGetP2PAttribute 查询原生原子支持，普通读测试单独验证。

17. []{#ref-17}**技术文章** Cory Perry、Nikolay Sakharnykh，[Introducing Low-Level GPU Virtual Memory Management](https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/)，2020

   VMM 示例把地址预留、物理分配、映射、权限设置分开。4 KB 读长度不决定映射粒度。

18. []{#ref-18}**技术文章** Ashraf Eassa、Alex Ishii、Ryan Wells，[Upgrading Multi-GPU Interconnectivity with the Third-Generation NVIDIA NVSwitch](https://developer.nvidia.com/blog/?p=53977)，2022

   图 3、4、7、9 分别核对第三代 ASIC、SHARP 端口、归约与组播示例、网络地址到目标 PA 的转换。 对照原文的安全处理器、端口分区与 FEC 说明，三种机制分别保护不同环节。

19. []{#ref-19}**管理指南** NVIDIA，[Overview — NVIDIA IMEX Service for NVLink Networks](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html)

   IMEX Overview 的导入导出图。分清进程 VA、物理页、Fabric Address 与共享句柄。

20. []{#ref-20}**技术文章** Jonathon Evans 等，[NVIDIA Grace Hopper Superchip Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth/)，2022

   图 2 核对 Grace Hopper 的一致性边界。图 11 对照远端 HBM3、远端 LPDDR5X 及本地 LPDDR5X。

21. []{#ref-21}**会议报告** Ronny Krashinsky、Olivier Giroux，[Inside the NVIDIA Ampere Architecture](https://developer.download.nvidia.com/video/gputechconf/gtc/2020/presentations/s21730-inside-the-nvidia-ampere-architecture.pdf)，GTC 2020

   第 34 页看第二代交换芯片端口总数和实际接入 GPU 的端口数。

22. []{#ref-22}**硬件指南** NVIDIA，[Hardware — NVIDIA DGX VR NVL72 User Guide](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)

   计算托盘与交换托盘俯视图。核对每托盘四颗交换 ASIC、连接数、冷板与管理部件。

23. []{#ref-23}**白皮书** NVIDIA，[NVIDIA DGX A100 System Architecture: The Universal System for AI Infrastructure](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/dgx-a100/dgxa100-system-architecture-white-paper.pdf)，WP-10083-001_v01，2020

   图 9 定位基板上的第二代芯片，按八卡每卡 12 个连接复算。

24. []{#ref-24}**白皮书** NVIDIA，[NVIDIA DGX-1 System Architecture: The Fastest Platform for Deep Learning](https://images.nvidia.com/content/pdf/dgx1-system-architecture-whitepaper1.pdf)，WP-08437-001_v02

   图 2–4 的装配、P100 模组与 Hybrid Cube-Mesh。无直连 GPU 对不计透明中继。

25. []{#ref-25}**管理指南** NVIDIA，[NVIDIA Fabric Manager](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/index.html)

   HGX H100 的四组连接按 5、4、4、5 分流。核对交换网络配置与管理。

26. []{#ref-26}**白皮书** NVIDIA，[NVIDIA DGX GH200 AI Supercomputer: AI Supercomputer for the Generative AI Era](https://www.zhaocs.info/wp-content/uploads/2024/04/dgx-gh200-whitepaper.pdf)，WP-11400-001_v01，2023

   第 6 页区分 NVLink 的 115.2 TB/s 与叠加 InfiniBand 的 128 TB/s。第 9 页给出每台二级设备 32 个 OSFP、128 个端口和两类远端内存。链接为 NVIDIA 原版白皮书的第三方存档。

27. []{#ref-27}**编程指南** NVIDIA，[4.20. Extended GPU Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/extended-gpu-memory.html)，CUDA Programming Guide

   EGM Platforms、Socket Identifiers 与 VMM 例程。检查主机 NUMA 位置、分配及访问映射。

28. []{#ref-28}**硬件指南** NVIDIA，[Hardware — NVIDIA DGX GB Rack Scale Systems User Guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)

   DGX GB 机柜后视图及 GB300 计算托盘。区分铜缆组件、单条 Link 和物理 Lane。

29. []{#ref-29}**技术文章** Ivan Goldwasser 等，[NVIDIA GB200 NVL72 Delivers Trillion-Parameter LLM Training and Real-Time Inference](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/)，2024

   第五代 NVLink 扩展规模的表述。576 是架构资料中的上限，单柜实物另按 72 颗 GPU 计。

30. []{#ref-30}**开源工具** NVIDIA，[nvbandwidth](https://github.com/NVIDIA/nvbandwidth)

   对比 device_to_device_memcpy_read_sm 与 device_to_device_memcpy_read_ce，区分单对测量和跨板并发测试。

31. []{#ref-31}**技术文章** Joe DeLaere，[Scaling AI Inference Performance and Flexibility with NVIDIA NVLink and NVLink Fusion](https://developer.nvidia.com/blog/scaling-ai-inference-performance-and-flexibility-with-nvidia-nvlink-and-nvlink-fusion/)，2025

   图 7、6 左右对照自定义 CPU 接入 C2C 和自定义 XPU 通过 Chiplet 接入 NVLink。

32. []{#ref-32}**标准目录** UALink Consortium，[Specifications](https://ualinkconsortium.org/specification/)

   按联盟公布的规范核对链路、协议和管理边界。开放标准与 Fusion 的平台集成范围不同。

33. []{#ref-33}**论文** Mohammad Shoeybi 等，[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)，arXiv:1909.08053v4，2020

   第 4 页图 3(a) 与前向函数 g。上投影按列切分，下投影按行切分，部分和归约恢复输出。

34. []{#ref-34}**软件文档** NVIDIA，[core.tensor_parallel.mappings](https://docs.nvidia.com/megatron-core/developer-guide/0.20.1/apidocs/core/core.tensor_parallel.mappings.html)，Megatron Core 0.20.1

   序列分片的 gather 与 reduce-scatter 前反向对应关系。注意反向行为取决于参数。

35. []{#ref-35}**软件文档** NVIDIA，[Mixture of Experts](https://docs.nvidia.com/megatron/0.21.0/moe)，Megatron Core 0.21.0

   Token dispatcher 与并行组。核对去程分发、回程合并及专家副本梯度同步。

36. []{#ref-36}**技术文章** Peter Kisfaludi 等，[Scaling AI Inference Across Multiple GPUs Using NVIDIA TensorRT with Multi-Device Inference Support](https://developer.nvidia.com/blog/?p=118972)，2026

   DeepSpeed Ulysses 小节。按序列分片和按 head 分片间的两次 All-to-All 不做部分和归约。

37. []{#ref-37}**论文** Sam Ade Jacobs 等，[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)，arXiv:2309.14509v2，2023

   第 4 页图 2 用两次 All-to-All 在序列分片与 head 分片之间转换。结合文献 36 的视频推理例子，与按专家路由的动态流量对照。
