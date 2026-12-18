# 5.6 配图来源与使用记录

编号沿用 [5.6 正文文献](../main.md#参考与引用)。组合图的分图以原比例内嵌于同名 draw.io 文件，正文使用白底 PNG 导出。原图用于本地书稿中对具体结构、数据方向及芯片面积的逐图分析，原权利人保留权利。除已注明的许可外，未取得单独的公开转载授权。公开出版或对外分发前需复核相应原图和内嵌素材的使用依据。

| 正文位置与文件 | 作者、来源、版本 | 取图与用途 |
|---|---|---|
| AI Core 与计算单元组织 · davinci | Liao、Tu、Xia、Zhou，华为 [Hot Chips 31](https://old.hotchips.org/hc31/HC31_1.11_Huawei.Davinci.HengLiao_v4.0.pdf#page=9)，2019 | 第 9 页 DaVinci Core，截取框图，保留接口和队列。采用演讲者公开版 |
| AI Core 与计算单元组织 · modes | 华为 [CANN 8.0 RC2 基本架构](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html) | (a) 耦合架构 zh-cn_image_0000001949484014，(b) 分离架构 zh-cn_image_0000001979723417。保留图例，加分图标签 |
| Cube、Vector、指令控制 · cube、vector、queues | 华为 [CANN 9.1.0 Basic Architecture](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md) | 图 3、4、7，高亮区域分别为矩阵、向量和指令分类，原 PNG。原图位于 [asc-devkit 9.1.0](https://gitcode.com/cann/asc-devkit/tree/9.1.0/docs/en/guide/figures)，其[软件协议](https://raw.gitcode.com/cann/asc-devkit/raw/9.1.0/LICENSE)有使用范围限制，不能据此推定书稿转载许可 |
| TPU v1 · tpu-v1、tpu-board | Jouppi 等 [ISCA 2017](https://arxiv.org/pdf/1704.04760#page=3) | 第 3 页图 1、2，第 4 页图 3、4，分别裁取原图并添加 (a)、(b)，保留图例与面积标记 |
| TensorCore 与 MXU · tensorcore | Austin 等 [How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/)，Google DeepMind，2025 | [tpu-chip.png](https://jax-ml.github.io/scaling-book/assets/img/tpu-chip.png)，未改动，附 [MIT 许可](scaling-book-LICENSE.txt) |
| TPU 8t、8i · tpu8t、tpu8i | Gupta、Mugazambi，[Google Cloud](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)，2026-04-22 | [8t ASIC](https://storage.googleapis.com/gweb-cloudblog-publish/images/1_v4.max-1600x1600.png)、[8i ASIC](https://storage.googleapis.com/gweb-cloudblog-publish/images/4_v1_nUZDsJM.max-1800x1800.png) 两张原 PNG，未改动 |

原创教学图的源文件与导出文件同名。core、block、memory 对应基本组成、模型映射和供数假设。accumulate、residency、reduce 为投影分块和归约算例，存储定义见文献 4。paths 和 attention 对照文献 3 至 6 的可达路径和拆分条件。mxu 使用文献 9、10 的寄存器与 DMA 模型。框图表示数据依赖和功能分工，未按物理面积绘制。
