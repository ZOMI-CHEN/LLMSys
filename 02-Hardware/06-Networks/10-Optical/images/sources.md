# 6.10 配图来源与编辑说明

本地书稿中有 28 幅正文图，另有三幅光路配对图用于实验。组合图的原始分图内嵌在同名 draw.io 文件中，可离线拆分。论文图从所列原文截取图面，移去页眉、页码与正文，保留原标识、图例及坐标。组合时等比缩放，各图的尺寸比例相互独立。正文按首次引用排序编号。

## 机制图与实验

| 作者例图 | 图源 | 读图位置 |
|---|---|---|
| 1 | [axes.drawio](axes.drawio) | 电光转换位置与 EPS、OCS 交换粒度，橙色为电通道，蓝色为光通道 |
| 2 | [reach.drawio](reach.drawio) | 封装、板卡、超节点及数据中心的代表性连接 |
| 3 | [transceiver.drawio](transceiver.drawio) | 外调制收发路径，核对 Eoptolink 第 1～2 页及 NVIDIA 的外置激光方案 |
| 4 | [integration.drawio](integration.drawio) | LPO 改变恢复通路，NPO、CPO 改变放置位置。参照 OIF ECOC 2022 第 5～7 页。功耗实验按同一图的四行切换 |
| 5 | [xpu.drawio](xpu.drawio) | 计算裸片与光 I/O 小芯片，外部光源可选 |
| 6 | [fabrics.drawio](fabrics.drawio) | NVSwitch、TPU ICI 与端侧 OCSTrx 的抽象对比。虚线只标已布候选纤路，未按实物比例或端口数绘制 |
| 7 | [A](phase-a.drawio)、[B](phase-b.drawio)、[C](phase-c.drawio) | 实验二对侧循环移位 0、1、2 位，色彩跟随源节点。图 C 保留截图的四对连接 |

[wdm.drawio](wdm.drawio) 和 [lanes.drawio](lanes.drawio) 分别解释四波长复用及八 Lane 标称容量，后者按 Reference 的八通道示例排布。[bypass.drawio](bypass.drawio) 展示实验使用的同一组物理资源。动态图、曲线、矩阵与热力图由 [dashboard.js](../labs/dashboard.js) 和 [view.js](../labs/view.js) 根据实验结果逐次绘制。

## 第三方图面

- [systems.drawio](systems.drawio) 的 (a) 来自下列 TPU v4 图 3，(b) 来自 Jupiter 图 2。后者保留原图上下两排物理、逻辑拓扑。
- [tpu.drawio](tpu.drawio) 的 (a)～(c) 取自 Jouppi 等 [TPU v4](https://arxiv.org/abs/2304.01433v3) 第 3、2 页图 2、3、1。[slices.drawio](slices.drawio) 取自第 3～4 页图 4、5。© 2023 Norman P. Jouppi 等，arXiv v3 标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。分图裁边、重排并增加英文标签，数值未修改。
- [jupiter.png](jupiter.png) 取自 [Jupiter Evolving](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/fab3f179641c4a568fa09ceb9c41cc2db381815b.pdf) 第 4 页图 5，六种状态保留原序。Leon Poutievski 等，SIGCOMM 2022，[DOI](https://doi.org/10.1145/3544216.3544265)。© 2022 作者／权利人，原文首页载有个人与课堂使用条件，其他用途须向权利人确认。
- [module.drawio](module.drawio) 来自充电头网 2026 年 8 月的[拆解报告](https://www.chongdiantou.com/archives/1787297030739.html)，采用其[什么值得买发布页](https://post.smzdm.com/p/awwkgx44/)的[开盖照片](https://am.zdmimg.com/202608/21/6a8804cc20ce21112.jpg_e1080.jpg)与[电路板照片](https://am.zdmimg.com/202608/21/6a8804cd5a4255381.jpg_e1080.jpg)，原图水印保留。Reference 中的 Utmel 检索素材换用此款双路 400G FR4 模块。
- [bailly.png](bailly.png) 为 Broadcom Optical Systems Division [TH5 51.2T Bailly CPO (Co-Packaged Optics)](https://docs.broadcom.com/doc/th5-51.2t-bailly-cpo) 第 10 页，整页保留，© 2023 Broadcom，All Rights Reserved。
- [switches.drawio](switches.drawio) 的 (a) 来自 Ashkan Seyedi 的 [Spectrum-X 技术文章](https://developer.nvidia.com/blog/scaling-power-efficient-ai-factories-with-nvidia-spectrum-x-ethernet-photonics/)图 2，(b) 来自同一作者的 [CPO 技术文章](https://developer.nvidia.com/blog/how-industry-collaboration-fosters-nvidia-co-packaged-optics/)图 1。© NVIDIA，2026、2025。
- [chiplets.drawio](chiplets.drawio) 的 (a) 来自 Intel [OCI 公告](https://www.intel.com/content/www/us/en/newsroom/news/intel-unveils-first-integrated-optical-io-chiplet.html) 的[首张实物图](https://www.intel.com/content/dam/www/central-libraries/us/en/images/2024-06/newsroom-intel-oci-chiplet-1-1.jpg)，© 2024 Intel Corporation。(b) 为 Mark Wade [Hot Chips 31 报告](https://old.hotchips.org/hc31/HC31_2.9_AyarLabs_20190820_HC_FINAL.pdf)第 28 页，保留 Ayar Labs、Intel 标识。封面标注 Approved for Public Release, Distribution Unlimited。此图对应早期架构，未将后来的 UCIe 规格回填到原图。
- [palomar.drawio](palomar.drawio) 的 (a)～(c) 分别来自 Ryohei Urata 等 [Mission Apollo](https://arxiv.org/abs/2208.10041v1) 第 5～6 页图 4～6，Google LLC，2022。保留原始光路颜色、监测光路及设备照片标注。arXiv 的非独占分发许可仅涉及论文托管。

## 新增硬件图与论文图

- [atlas.png](atlas.png) 为华为[昇腾 950 超节点真机](https://www.huawei.com/cn/news/2026/7/atlas-950-superpod)的 2026 WAIC 展示图。端口和分平面信息另查[华为云 A5 组网](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html)。
- [fibre.drawio](fibre.drawio) 为长飞[反谐振空芯光纤](https://en.yofc.com/view/2962.html)和[多芯光纤](https://en.yofc.com/view/3501.html)的产品图库首图。空芯图等比缩小，线盘不表示纤芯剖面。
- [npo.drawio](npo.drawio) 取自腾讯“鹅厂网事”[设计实践](https://www.c-fol.net/news/20_202610/20261015092148.html)图 2、3，© 深圳市腾讯计算机系统有限公司，原文明确要求官方授权。链接为光纤在线转载页。[ODCC 目录](https://www.odcc.org.cn/index.html)中检索 ODCC202603004 可见规范摘要，未使用会员文件。
- [centec.drawio](centec.drawio) 取自曦智科技 [WAIC 现场回顾](https://www.xztech.ai/about-us/news/dynamic/107)与 [CIOE 原型介绍](https://www.xztech.ai/about-us/news/dynamic/124)，后者是另一次展会的产品资料。
- [d2d.drawio](d2d.drawio) 为[奇点光子 WAIC 2026 公告](https://cn.photonicxai.com/news/details_524_903.html)中的两幅配图。保留公开组件布局，不推断具体 D2D 协议。
- [op32.drawio](op32.drawio) 取自曦智科技 [OP32 产品页](https://www.xztech.ai/solution/op32)的 OCS EXP 卡与 dOCS 模组。
- [InfiniteHBD 作者版](https://grace-liu.github.io/static/papers/25-SIGCOMM-infinitehbd.pdf)，Chenchen Shou 等，SIGCOMM 2025，[DOI](https://doi.org/10.1145/3718958.3750468)。第 5 页图 2、3 分别对应 [hbd.png](hbd.png)、[ocstrx.png](ocstrx.png)。[bundles.drawio](bundles.drawio) 取第 6～7 页图 4、5，[bench.drawio](bench.drawio) 取第 8 页图 8、10。裁掉页眉与图外正文，保留图例、测量轴与原分图字母。© 2025 作者或权利人，出版授权 ACM，原文首页列出个人、课堂复制条件及再出版许可要求。

以上第三方材料用于本地技术分析与书稿核对。除注明的许可外未取得开放转载授权，公开出版或对外分发前须核对相应使用依据，包含可编辑文件中的图面。原有的 02Solution-cover.jpg 与机房案例相关，本节未引用，保留原文件。
