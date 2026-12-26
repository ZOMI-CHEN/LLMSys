# 5.9 配图来源及使用范围

下表按正文锚点对应作者、原始页面和版本。文件名未标后缀时指 PNG。第三方原图用于本地书稿中针对图面内容的技术讲解，原权利归相应作者或机构。未取得额外转载许可。发布、再分发或用于其他版本前应逐项落实适用权利，不能把公开访问当成开放授权。

| 正文锚点或实验 | 文件 | 取材及处理 |
|---|---|---|
| fig-nm-projection、fig-position、fig-soc-path | compare、positions、hierarchy | 根据作者附件 3、4、2 用 draw.io 重绘。按计算位置区分逻辑，通用核心数量不对应产品 |
| fig-gh-full | hopper-zoom | NVIDIA，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，Fig. 3、4。在 draw.io 内嵌 5.4 的 gh100.png 和 sm.png，新增橙框和放大引线，分别标出完整 GH100 和单个 SM |
| fig-acc-hier、fig-acc-penalty、fig-acc-size、fig-acc-array | acc-hierarchy、acc-penalty、acc-size、acc-overlap | Chenhao Xue 等，[AccelCIM v1](https://arxiv.org/pdf/2604.17692v1)，DAC 2026，Fig. 1、3、11、12。原论文图面裁切，保留曲线和单位。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| fig-m50-soc | m50-map | 后摩 [M50 芯片产品简介 1.0.0](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/intro/index.html) 图 1.1，据附件 1 用 draw.io 简化重绘，下方数据依赖为教学示例 |
| fig-m50-soc 右侧 | m50-map | 后摩 [PostMo-Runtime 1.6.0](https://developer.houmoai.com/hmdoc/v3/software/software-manual/platform/pryxsyhzn/latest/runtime_user_guide/2_user_guide/2_func/hardware.html) 图 12，SFU、DMA 依据配套文字补足，未画未公开的物理连线 |
| fig-ports | ports | draw.io 教学图。两种行地址表示满足或违反读写依赖的情形，非后摩内部结构 |
| fig-cor12、fig-cor17、fig-cor20 | corsair-12、corsair-17、corsair-20 | Sudeep Bhoja / d-Matrix，[Hot Chips 2025](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf)。文件数字为页码。节选 Chiplet 层级、存储结构和封装互联图。© 2025 d-Matrix |
| fig-weight-grid、fig-block-path | weight-grid、block-path | 附件 5、6 的 draw.io 重绘。逻辑块与 INT8 教学通路，另附 MXINT8 两组尺度对齐示例 |
| fig-nm-split、fig-nm-tiles | split、tiles | 沿用本节 draw.io 源稿，统一输入颜色、零基下标与 INT32 部分和 |
| 实验一、实验二 | labs/model.js、labs/system.js、labs/view.js | 附件 7 的两种时序、实验曲线由计算结果生成。两组独立负载分别用于校准和上投影 |
| fig-reduce、fig-scopes | reduce、scopes | 附件 8 的归约拓扑和依据 Corsair 报告第 6、10、12、17、20 页标注的分层互联，逐颗标出本地 LPDDR5，draw.io 重绘 |
| fig-duo | duo-path、duo | 后摩 [LQ50 Duo M.2 1.0.6](https://developer.houmoai.com/hmdoc/m50/hardware-manuals/latest/product-manuals/lq50-duo-m.2/LQ50_DUO_M.2_product_introduction/intro/index.html) 图 1.1，draw.io 保留外观原图，附双芯任务划分，HM-Link 仅标板间级联 |
| fig-nm-upmem | upmem | Gómez-Luna 等，[arXiv:2105.03814v7](https://arxiv.org/abs/2105.03814v7) Fig. 1，沿用本节原图 |
| fig-nm-samsung | samsung-mac、samsung.jpg | Samsung Semiconductor，[Smart Memory Enables AI Growth](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)，在 draw.io 原图旁依据 [PIMSimulator](https://github.com/SAITPublic/PIMSimulator) 标注 MAC 依赖 |
| fig-nm-houmo | houmo | 后摩 [核心技术](https://www.houmoai.com/Technology.html)，SRAM CIM 和 3D CIM 两幅原图，沿用本节原有 draw.io 并排组图 |
| fig-vertical | vertical | draw.io 教学剖面，参照 H²-LLM Fig. 4–5 标注铜键合面与选通路径，区别 HB-NMP 与一种可选的 3D-CIM |
| fig-h-bond、fig-nm-hb-chip、fig-h-flow | h-bond、hb-chip、h-flow | Cong Li 等，[H²-LLM](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025，Fig. 4–6，PDF 第 4、5、6 页。沿用 Fig. 5，其余从原文裁出图面，去除周边正文 |
| fig-nand | nand | 本节 draw.io 原创示意。依据 Liang 等 [DIAMoND](https://doi.org/10.1109/ISCA66397.2026.00078) 的公开摘要，ISCA 2026。未获得论文全文，八选二与方块布局仅用于举例 |
| fig-workload | workloads | draw.io 双对数教学图。分散和共享专家采用相同的激活工作集，不绘制经验分界。每个点按正文给出的行数、列数、激活宽度计算，数值复核见 labs/check.js |
| 旧版跨节演示 | fusion0、fusion1、fusion2、cycle0、cycle1 | 由 labs/diagram.js 控制。保留 5.7 的历史链接及依赖，不在本节正文展示 |

后摩 [M50 手册版权声明](https://developer.houmoai.com/hmdoc/v3/m50/hardware-manuals/chip-manuals/mxpcpjj/latest/M50_chip_introduction/copyright/copyright_zh.html) 要求事先书面许可。H²-LLM 首页列有个人或课堂使用条件及版权声明，另列服务器发布及转载的许可要求，正式版本见 [ACM DOI](https://doi.org/10.1145/3695053.3731008)。除表中已标开放许可的材料，其余厂商或论文插图均未确认可自由转载。
