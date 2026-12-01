<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.10 先进封装与 Chiplet

**大纲范围**　2.5D/3D、CoWoS、SoIC、Interposer、Chiplet；Die-to-Die、UCIe、Hybrid Bonding；HBM 集成、三维存算集成、带宽密度、功耗与散热

**贯穿模型写作切入点**　对照单封装、同托盘和跨服务器的带宽，标注两模型跨边界的张量。

## CoWoS、Interposer 与 2.5D/3D

- **原理教程** [TSMC HPC Platform: 3DFabric and Wafer-Level System Integration](<https://www.tsmc.com/english/dedicatedFoundry/technology/platform_HPC_tech_WLSI>) — 用平台示意图比较 SoIC、CoWoS 和 InFO 的堆叠位置，区分 die 级及封装级集成。
- **原理教程** [TSMC: 3DFabric Technology](<https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/3DFabric.htm>) — 用厂商技术分类厘清 2.5D interposer、3D 堆叠和 HBM 集成选项。
- **标准规范** [UCIe specifications](<https://www.uciexpress.org/specifications>) — 官方规范。看 die-to-die PHY、协议与封装选项。
- **官方资料** [TSMC CoWoS](<https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm>) — 厂商文档。区分 interposer 实现与 Chiplet、HBM 集成方式。

## Chiplet、UCIe 与 BoW

- **原理教程** [TSMC: 3DFabric Technology](<https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/3DFabric.htm>) — 用厂商技术分类厘清 2.5D interposer、3D 堆叠和 HBM 集成选项。
- **技术博客** [CXL Consortium: Making Memories at Hyperscale](<https://computeexpresslink.org/blog/making-memories-at-hyperscale-with-cxl-webinar-qa-recap-3236/>) — 看联盟技术答疑如何区分容量扩展、池化及实际部署边界。
- **标准规范** [UCIe specifications](<https://www.uciexpress.org/specifications>) — 官方规范。看 die-to-die PHY、协议与封装选项。
- **标准规范** [OCP Open Domain-Specific Architecture](<https://opencomputeproject.github.io/ODSA-BoW/bow_specification.html>) — 标准项目。由 BoW 规范与设计资料进入并行 die-to-die PHY。

## NVLink-C2C

- **官方资料** [NVIDIA NVLink and NVLink Switch](<https://www.nvidia.com/en-us/data-center/nvlink/>) — 官方规格。比较代际带宽、交换域，并核对单向与双向的口径。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。
- **官方资料** [NVIDIA GB300 NVL72](<https://www.nvidia.com/en-us/data-center/gb300-nvl72/>) — 官方规格。对照 GB200 和 GB300 的容量、计算精度和机柜互联。
- **官方资料** [NVIDIA GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>) — 官方规格。查 GPU、NVLink-C2C、机柜互联和计算托盘布局。
