# 6.2 配图来源

第三方图用于本地书稿中的技术解读，版权归各原权利人。部分图仅截取与正文相关的区域，未取得单独转载授权，公开发行前须核实授权范围。

- [ethernet.png](ethernet.png) · Ethernet Alliance，2018 年文章分层图，原 PNG · [The IEEE 802.3bs 200GbE and 400GbE Architecture](https://ethernetalliance.org/blog/2018/02/13/the-ieee-802-3bs-200gbe-and-400gbe-architecture/)
- [page62-57.png](page62-57.png) · Xilinx，DesignCon 2016，第 57 页 · [PAM4 Signaling for 56G Serial Link Applications − A Tutorial](https://www.xilinx.com/publications/events/designcon/2016/slides-pam4signalingfor56gserial-zhang-designcon.pdf)
- [page62-33.png](page62-33.png) · Xilinx，DesignCon 2016，第 33 页 · [PAM4 Signaling for 56G Serial Link Applications − A Tutorial](https://www.xilinx.com/publications/events/designcon/2016/slides-pam4signalingfor56gserial-zhang-designcon.pdf)
- [page62-8.png](page62-8.png) · Wang、Brown，2022 年提案第 8 页 · [800GbE PCS and PMA Baseline Proposals for 100 Gb/s per lane PHYs (Draft)](https://www.ieee802.org/3/df/public/adhoc/logic/22_0623/wang_3df_logic_220623a.pdf)
- [gb200.png](gb200.png) · NVIDIA，Compute Tray Block Diagram，沿用 6.1 本地原图 · [Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html#id7)
- [linkx.png](linkx.png) · NVIDIA，2024-10-07，第 8 页线缆与端点图 · [LinkX 400Gb/s Cables & Transceivers Main Deck](https://docs.nvidia.com/linkx-400gbe-ndr-combo-main-portfolio-100g-pam4.pdf)
- [page62-4.png](page62-4.png) · TI，第 4 页 · [Redriver and Retimer for 10GbE and Beyond](https://www.ti.com/content/dam/videos/external-videos/en-us/8/3816841626001/6260458716001.mp4/subassets/redriver_and_retimer_for_10gbe_and_beyond_1.pdf)

- [guo-rx.jpg](guo-rx.jpg) · Guo 等，2025 年论文图 1 · [A 112 Gbps DSP-based PAM4 SerDes receiver with a wide band equalization tuning AFE in 7 nm FinFET](https://www.jos.ac.cn/en/article/doi/10.1088/1674-4926/25030001)
- [oif-lr.png](oif-lr.png) · © 2026 OIF，OFC 第 14 页，截取 CEI-56G-LR 至 CEI-224G-LR 三列和行标题 · [OIF EEI Panel](https://www.oiforum.com/wp-content/uploads/OIF_EEI_Panel_OFC26.pdf#page=14)

扩展阅读采用 Ethernet Alliance 的分层图，组合图 conditioners 截取 TI 第 4 页的两张对照卡片。PCI-SIG 的字节布局原图和组合图已移到 [6.3](../../03-PCIeCXL/images/sources.md)。

[io-map](io-map.drawio) 将模型通信、芯片接口和托盘连接按数据流组织，芯片部分按作者给出的计算阵列与周边接口示意绘制。 [sync-tail](sync-tail.drawio) 展示四卡中一张卡多等 40 μs 的教学算例。两图均用 draw.io 导出。[波形与眼图](../labs/link.html?eyes)及[八卡热点通信矩阵](../labs/link.html?hot)直接由实验模型计算并交互显示，参数见[复算说明](../labs/README.md)。
