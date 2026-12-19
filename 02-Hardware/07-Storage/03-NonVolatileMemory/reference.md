<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.3 非易失性存储

**大纲范围**　NAND Flash、SLC/MLC/TLC/QLC、3D NAND；Page、Block、Flash Controller、FTL、GC、Wear Leveling；NVMe SSD、HBF、HDD；存储密度、读写放大、访问时延与寿命

**贯穿模型写作切入点**　将专家权重冷层与 GPU 热层放进同一传输模型，扫描读取粒度、频率、容量和延迟。

## HBF 与 3D NAND

- **技术博客** [SK hynix: First HBF Standard Specifications](<https://news.skhynix.com/en/hbf-at-fms-2026/>) — 由厂商图示了解传统 NAND 与高带宽 Flash 设计目标和规范状态。
- **工程材料** [Sandisk: HBF Specification Release and Scope](<https://investor.sandisk.com/node/8126/pdf>) — 查看 OCP 规范发布材料，记录接口、标准范围与后续验证边界。
- **官方资料** [Sandisk and SK hynix: HBF OCP Technical Specification release](<https://www.sandisk.com/company/newsroom/press-releases/2026/2026-08-03-Sandisk-and-sk-hynix-advance-global-standardization-of-hbf>) — 官方公告。循标准链接查控制器、3D NAND 堆叠、容量和访问规格。
- **标准规范** [ONFI NAND Flash specifications](<https://onfi.org/specs.html>) — 标准入口。参照页、块与物理接口，理解 flash 容量、写入和擦除约束。

## 堆叠 DRAM、容量密度与访问差异

- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及Host可见性。
- **技术博客** [SK hynix: First HBF Standard Specifications](<https://news.skhynix.com/en/hbf-at-fms-2026/>) — 由厂商图示了解传统 NAND 与高带宽 Flash 设计目标和规范状态。
- **标准规范** [JESD270-4: High Bandwidth Memory DRAM (HBM4)](<https://www.jedec.org/standards-documents/docs/jesd270-4>) — 标准。查 HBM4 接口、通道、时序和速率定义。
- **官方资料** [Micron HBM3E](<https://www.micron.com/products/memory/hbm/hbm3e>) — 厂商规格。区分堆叠容量、带宽和平台可用规格。

## 关联章节

- [7.1 存储墙与分层架构](../01-StorageModel/reference.md)
- [7.7 模型权重与专家分层存储](../07-ExpertStorage/reference.md)
