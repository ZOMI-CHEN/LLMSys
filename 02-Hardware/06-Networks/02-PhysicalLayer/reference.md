<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.2 互联物理层与链路

**规划与性能分析**　从并行到串行，沿 PHY 的 PCS、PMA、PMD 追踪串行化、均衡、CDR 和解串。用 PCIe、NVLink、Ethernet、InfiniBand 区分 Lane、Link、Port，按符号率、每符号比特数和编码、FEC 开销推导有效带宽。对比背板、铜缆与光纤的距离、误码、功耗和带宽密度，结合端口计数器核对链路利用率。光模块与交换见 6.11。

**大纲范围**　SerDes、Lane、Link、NRZ/PAM4；信号完整性、BER、FEC、CRC、Retry；Retimer、Gearbox、PCB、DAC、AEC；传输速率、距离与能耗

本节待撰写，独立参考资料待补。

## 关联章节

- [6.3 PCIe 与 CXL 互联架构](../03-PCIeCXL/section.qmd)
- [6.6 新型 Scale-Up 互联架构](../06-OpenScaleUp/section.qmd)
- [6.11 光互联与光交换](../11-OpticalInterconnect/section.qmd)

[万卡集群布线与光链路维护](../11-OpticalInterconnect/section.qmd#facility)

## 性能分析资料

- **官方资料** [Linux kernel ethtool netlink interface](<https://docs.kernel.org/networking/ethtool-netlink.html>) — 内核文档。查链路、暂停帧和统计接口，联动硬件计数器诊断。
