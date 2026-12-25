# 6.8 配图来源

图号以正文中的 Quarto 锚点为准。原稿授权范围以各权利人条款为准。第三方图片用于本地书稿中对具体结构的讲解，除列明的开放许可外，未取得独立的公开转载授权，出版前须复核。论文及手册图按原图边界节选，保留图内标签和图例，图号、来源另列在图注中。可编辑图源使用同名 draw.io 文件。

| 文件 | 用途 | 原始出处与处理 |
|---|---|---|
| [routes.png](routes.png) | 两条网络路线 | [draw.io 重绘](routes.drawio)，作者附件 1，英文标注，重新组织为并列技术选项 |
| [stacks.png](stacks.png) | 应用到物理层 | [draw.io 重绘](stacks.drawio)，作者附件 2，UET 取 IPv4/UDP 示例 |
| [roce-guide.png](roce-guide.png) | RoCEv1 与 v2 | [文献 7](https://www.roceinitiative.org/wp-content/uploads/2017/01/Demartek_IBTA_RoCE_Deployment_Guide_2017-01.pdf)，Demartek，2017，第 3 页右栏协议栈 |
| [dgx.png](dgx.png) | 计算接口 | [归档资料](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf)，NVIDIA，2020，图 3，PDF 第 13 页 |
| [superpod.png](superpod.png) | 跨 SU 计算网络 | [归档资料](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf)，NVIDIA，2020，图 4，PDF 第 14 页 |
| [hardware.png](hardware.png) | 端点与交换设备 | [文献 12](https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/)，NVIDIA 产品渲染图，分别嵌入 hardware.drawio 同一画布，按原比例独立缩放 |
| [sl-vl.png](sl-vl.png) | SL 到 VL 的映射 | [文献 16](https://network.nvidia.com/files/related-docs/whitepapers/deploying_qos_wp_10_19_2005.pdf)，Crupnicoff、Das、Zahavi，Mellanox 2379 Rev 1.0，图 5 |
| [sharp.png](sharp.png) | 八个输入的归约 | [draw.io 重绘](sharp.drawio)，作者附件 3，按正文文献 17 校对聚合职责，公式使用 LaTeX |
| [paths.png](paths.png) | 同一笔 RC Write | [draw.io 重绘](paths.drawio)，作者附件 4，沿发送方向加箭头 |
| [meta.png](meta.png) | AI Zone 互联 | [文献 28](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf)，Gangidi 等，Meta，SIGCOMM 2024，图 6，PDF 第 5 页 |
| [feedback.png](feedback.png) | 暂停与拥塞通知 | [draw.io 重绘](feedback.drawio)，作者附件 5，按正文文献 26 核对，分开相邻上游与端到端方向 |
| [spectrum.webp](spectrum.webp) | 多平面连接 | [文献 35](https://developer.nvidia.com/blog/giga-scale-ai-ethernet-evolution-spectrum-x-ethernet-rewrites-rules/)，Schultz，NVIDIA，2026，图 2，保留原 WebP |
| [jericho.png](jericho.png) | 内部 Cell 分发 | [文献 42](https://docs.broadcom.com/doc/Unleashing-the-Power-of-AI-ML)，Broadcom，AI-ML-Ethernet-WP100，2023，图 2 |
| [uet.png](uet.png) | 协议分层 | [文献 8](https://ultraethernet.org/wp-content/uploads/sites/20/2026/10/UE-Specification-1.1.pdf)，© 2026 Ultra Ethernet Consortium，1.1，第 180 页图 3-1，原图完整节选，未改绘，[CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/) |
| [gse.png](gse.png) | GSP、GSF 和 GSOS | [文献 60](https://www.zte.com.cn/content/dam/zte-site/res-www-zte-com-cn/mediares/magazine/publication/tech_cn/pdf/202504.pdf#page=29)，吕勇，《中兴通讯技术（简讯）》2025 年 4 期，图 1，印刷页 27，PDF 第 29 页 |

产品组图的两幅原素材均已内嵌于 [hardware.drawio](hardware.drawio)。

- [infiniband-x800-920x1080.jpeg](https://www.nvidia.com/content/nvidiaGDC/us/en_US/networking/products/infiniband/quantum-x800/_jcr_content/root/responsivegrid/nv_container_4108397/nv_image_copy.coreimg.jpeg/1785209476442/infiniband-x800-920x1080.jpeg)
- [connectx-8-supernic-ari.jpeg](https://www.nvidia.com/content/nvidiaGDC/us/en_US/networking/products/infiniband/quantum-x800/_jcr_content/root/responsivegrid/nv_container_1372394/nv_image.coreimg.jpeg/1785209476484/connectx-8-supernic-ari.jpeg)

作者附件 6 的交互原型由 [MoE 仿真](../labs/routing.html) 承接，路由、矩阵、利用率与曲线均使用相同输入实时计算。旧稿的 02RDMA01.jpeg、02RDMA03.jpg 保留归档，正文改用协议栈、部署指南原图和成对数据通路。

## RDMA 数据通路与实测

| 图源或原图 | 对应内容 | 核对依据 |
|---|---|---|
| [rdma-memory.drawio](rdma-memory.drawio) | 三种发送路径 | 作者修订例图 1，按 NVIDIA GPUDirect RDMA 的 PCIe P2P 条件重绘 |
| [rdma-stack.drawio](rdma-stack.drawio) | 集合操作和承载 | 作者修订例图 2，分支代表概念映射，不承诺库的兼容性 |
| [switch-paths.drawio](switch-paths.drawio) | 三种交换组织 | 作者修订例图 3，按 IB、Spectrum-X 与 Broadcom 白皮书对照，表示逻辑功能 |
| [meta-qp.png](meta-qp.png) | AllReduce 和 QP 分配 | [Gangidi 等，SIGCOMM 2024](https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf)，PDF 第 6 页图 7，原图截取，保留印刷单位 |
| [meta-te.png](meta-te.png) | E-ECMP 与 TE | 同一论文 PDF 第 7 页图 10，原图截取，图例 ECMP 的解释见论文第 4.4.2 节 |

## 硬件图组

组合图各面板独立缩放，同名 PNG 由 draw.io 导出，产品素材均已嵌入图源。型号与功能以各行链接中的厂商版本为准。上下游架构的箭头表示功能关系，不能用于推断未公开的芯片结构。

| 图源 | 面板 | 厂商原始资料 | 图像定位 |
|---|---|---|---|
| [spectrum-hw.drawio](spectrum-hw.drawio) | Spectrum-4 SN5600 正面 | [资料](https://networking-docs.nvidia.com/sn5000hw/introduction) | [厂商原图](https://networking-docs.nvidia.com/sn5000hw/__attachments/a_b2751a288b23de064176c3663c77290bf9e6ec5bb8a10d269b3ce2328196d1f2/image-2025-2-9_11-37-20.png?cb=21cb8481d2776ccf4b2ac5e4a19bde67) |
| [spectrum-hw.drawio](spectrum-hw.drawio) | BlueField-3 与两级交换网络 | [资料](https://developer.nvidia.com/blog/optimize-large-scale-ai-workloads-with-nvidia-spectrum-x/) | 下半图依据 NVIDIA 的 RoCE AR 与拥塞反馈说明绘制 |
| [arista-hw.drawio](arista-hw.drawio) | DCS-7060X6-64PE 与 -64PE-B | [资料](https://www.arista.com/assets/data/pdf/qsg/qsg-books/QS_7060X6.pdf) | DOC-07163-02，附录 C 图 C-1，前面板及引线，图例见原书第 44 页 |
| [arista-hw.drawio](arista-hw.drawio) | 7800R4 系列 | [资料](https://www.arista.com/assets/data/pdf/Datasheets/7800R4-Series-AI-Spine-Datasheet.pdf) | 2025 数据表第 1 页机框组图，系列示意，不指定线卡 |
| [arista-fabric.png](arista-fabric.png) | 7800R4 内部调度 | [资料](https://www.arista.com/assets/data/pdf/Datasheets/7800R4-Series-AI-Spine-Datasheet.pdf) | 第 2 页 7800R4 Series Fully Scheduled Architecture 原始内嵌图 |
| [cn-switches.drawio](cn-switches.drawio) | CloudEngine 9800 系列 | [资料](https://e.huawei.com/cn/products/switches/data-center-switches/ce9800) | [厂商原图](https://e-file.huawei.com/marketingcloud/pep/asset/2000000101/images/products/switches/data-center-switches/ce9800/list.png) |
| [cn-switches.drawio](cn-switches.drawio) | CloudEngine 16800 系列 | [资料](https://e.huawei.com/cn/products/switches/data-center-switches/ce16800) | [厂商原图](https://e-file.huawei.com/marketingcloud/pep/asset/20000001/productcontenthubdata/ce16800-overview-pc.png) |
| [cn-switches.drawio](cn-switches.drawio) | S9827-64EO | [资料](https://www.h3c.com/cn/Products_And_Solution/InterConnect/Products/Switches/Products/Data_Center_Switch/Aggregation_Switch/S9800/S9827/) | [厂商原图](https://resource.h3c.com/cn/202609/04/20260904_16728055_S9827-64EO_2684714_473262_0.webp) |
| [cn-switches.drawio](cn-switches.drawio) | S9828-128EP | [资料](https://www.h3c.com/cn/Products_And_Solution/InterConnect/Products/Switches/Products/Data_Center_Switch/Aggregation_Switch/S9800/S9828/) | [厂商原图](https://resource.h3c.com/cn/202608/25/20260825_16657698_S9828-128EP_Q_2842852_473262_0.webp) |
| [cn-switches.drawio](cn-switches.drawio) | RG-S9510-128OC2VS | [资料](https://www.ruijie.com.cn/jszl/929768/) | [厂商原图](https://www-file.ruijie.com.cn/other/2025/08/11/687823eb2f56413cb195659adb07c435.png) |
| [cn-switches.drawio](cn-switches.drawio) | ZXR10 9900X 系列 | [资料](https://www.zte.com.cn/china/product_index/ip_network/item03/zxr10-9900x/zxr10_9900x.html) | [厂商原图](https://www.zte.com.cn/content/dam/zte-site/res-www-zte-com-cn/mediares/zte/bn-files/zxr10-9900x/ZXR10%209900X.PNG) |

## 超节点、交换芯片与设备

本文的 GB300 比较统一按 8 柜、576 张 GPU，SuperPOD 与企业版的 SU 定义不同。下列图组由 draw.io 嵌入厂商原图，分别缩放。旧版 routes、dgx、superpod、switch-paths、arista-hw、cn-switches 等保留作资料归档。旧版 Spectrum-X 多平面图保留作延伸阅读。

| 文件 | 讲解对象与定位 | 来源与处理 |
|---|---|---|
| [rack-fabrics.drawio](rack-fabrics.drawio) | 作者本轮例图 1，重画两条独立路径 | [文献 1](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，按托盘图 3 和两套参考架构校正 PCIe 边界，见文献 2、4 |
| [gb-tray.drawio](gb-tray.drawio) | 计算托盘 | [文献 1](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，图 2，左上，[图片](https://docs.nvidia.com/reference-architectures/_fern-files/_img/7aac8f90784a0849a749ec623ea1fc04d280ef7ef140b57ba1ae456aa9495ad4.webp) |
| [gb-tray.drawio](gb-tray.drawio) | 计算托盘硬件逻辑图 | [文献 1](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，图 3，下方，按以太网方式拆分，[图片](https://docs.nvidia.com/reference-architectures/_fern-files/_img/6009d7336d0f5d0c870736e18a3913a420cf7e45534c0f51c24f88ba66f8c3c3.webp) |
| [gb-tray.drawio](gb-tray.drawio) | 双 ConnectX-8 夹层板 | [文献 10](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/networking-hardware)，图 6，右上，[图片](https://docs.nvidia.com/reference-architectures/_fern-files/_img/276b779c7c7b857b2783b05db43986d07a289fc932516044f28ada0c632b4251.webp) |
| [gb-pod.png](gb-pod.png) | DGX GB300 SuperPOD 计算网络 | [文献 2](https://docs.nvidia.com/pdf/dgx-spod-gb300-ra.pdf)，PDF 第 20 页图 8，提取内嵌原图。第 21 页表 3 为扩展后的设备计数 |
| [switch-asic.drawio](switch-asic.drawio) | 作者本轮例图 2，重画通用功能示意 | [文献 36](https://docs.broadcom.com/doc/12398014)，具体交换与队列结构另对照正文 IB、RoCE 与 Scheduled Fabric 文献，不表示特定 ASIC 的物理布局 |
| [port-budget.png](port-budget.png) | 双路 KV Cache 交接与 25 ms 时限 | [draw.io 源图](port-budget.drawio)，网卡取自 [NVIDIA 产品图](hardware.drawio)（文献 12），交换机面板取自 [SN5600 手册图](spectrum-hw.drawio)（文献 30），分别缩放。双路接线为算例，按实验一 RoCEv2 单路每块 1.28648 ms 计算，未测量图中产品 |
| [crossbar.png](crossbar.png) | 两输入、两输出，同一时隙的 FIFO 与 VOQ | [draw.io 源图](crossbar.drawio)，依据[文献 24](https://yuba.stanford.edu/~nickm/papers/ToN_April_99.pdf)中的输入排队模型自绘。A、B、C 与仲裁选择为本文算例，不对应具体设备 |
| [gb-ethernet.webp](gb-ethernet.webp) | Spectrum-X 双平面 | [文献 3](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/network-logical-architecture)，图 12，8 柜连接，原图直接保存，[图片](https://docs.nvidia.com/reference-architectures/_fern-files/_img/8349d17510709594819a00eb5330a1c3edc1022c682861d76640368ebeddc9c1.webp) |
| [tomahawk-arista.drawio](tomahawk-arista.drawio) | Tomahawk 4 顶层框图 | [文献 36](https://docs.broadcom.com/doc/12398014)，Broadcom 托管的技术报告第 1 页图 1。下方两幅沿用 arista-hw 记录的厂商图，7060X6 用 Tomahawk 5 |
| [ce-fabric.drawio](ce-fabric.drawio) | NSLB 配套 NPU 的工作机制 | [文献 45](https://info.support.huawei.com/info-finder/encyclopedia/zh/NSLB.html)，华为 NSLB 技术文档的同名原图，保留原始箭头与图中文字，[图片](https://download.huawei.com/mdl/image/download?uuid=fd53e958b9454373b08968b2f89f44c1) |
| [ce-fabric.drawio](ce-fabric.drawio) | CloudEngine 16800 内部跨线卡通路 | [文献 46](https://e.huawei.com/marketingcloud/pep/asset/20000001/Material/febdebe3cd4b4707ac45a8c99562e4c5/M3T1A590N1170050243418284097/%E5%8D%8E%E4%B8%BACloudEngine%2016800%E7%B3%BB%E5%88%97%E6%95%B0%E6%8D%AE%E4%B8%AD%E5%BF%83%E4%BA%A4%E6%8D%A2%E6%9C%BA%E8%AF%A6%E7%89%88%E5%BD%A9%E9%A1%B5.pdf)，手册第 5 页高品质的无阻塞交换架构，按功能绘制。上半的网络并未指定下半机型 |
| [switch-lineup.drawio](switch-lineup.drawio) | 上排右侧的 CE16804、CE16816、CE16808 | [文献 46](https://e.huawei.com/marketingcloud/pep/asset/20000001/Material/febdebe3cd4b4707ac45a8c99562e4c5/M3T1A590N1170050243418284097/%E5%8D%8E%E4%B8%BACloudEngine%2016800%E7%B3%BB%E5%88%97%E6%95%B0%E6%8D%AE%E4%B8%AD%E5%BF%83%E4%BA%A4%E6%8D%A2%E6%9C%BA%E8%AF%A6%E7%89%88%E5%BD%A9%E9%A1%B5.pdf)，手册第 2 页产品型号和外观。其他五幅沿用 cn-switches 中对应的官方产品图，9800 去除透明留白 |

### 往代设备和传输协议延伸资料

- **标准** Recio 等，[A Remote Direct Memory Access Protocol Specification](https://www.rfc-editor.org/rfc/rfc5040.txt)，IETF RFC 5040，2007
- **参考架构** NVIDIA，[NVIDIA DGX SuperPOD: Scalable Infrastructure for AI Leadership — NVIDIA DGX A100 System Reference Architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf)，RA-09950-001，2020
- **兼容性文档** NVIDIA，[Firmware Compatible Products](https://networking-docs.nvidia.com/connectx4fwrn/12284706/firmware-compatible-products)，ConnectX-4 Firmware 12.28.4706
- **产品资料** NVIDIA，[NVIDIA Quantum-2 InfiniBand Architecture](https://www.nvidia.com/en-gb/networking/quantum2/)
