# 6.7 Scale-Out 网络架构配图来源

文献编号见[本节参考与引用](../main.md#参考与引用)。

## 拓扑示意图

| 配图 | 参考位置 |
| --- | --- |
| [传统三层与 Leaf-Spine](dc-evolution.png) | Cisco [9] 第 2 页、[10] 图 1、2 |
| [Meta 数据中心网络](meta-fabric.png) | 上图见 [11] 图 1、2，下图见 [12] 的 AI Zone 与跨区连接 |
| [DGX H100](h100-access.png) | NVIDIA [1] 图 2、3 和 [2] 图 4、5 |
| [GB200 托盘](gb200-tray.png)、[路径](path.png)与[接线](gb200-scale.png) | NVIDIA [3] 图 2–5、[6] 图 8–10 与表 3，选路为示例 |
| [四叉胖树](fat-tree.png)、[Dragonfly](dragonfly.png) 与[光电路分配](ocs.png) | 分别见 [14] 图 3、[23] 图 5、[26] 图 5，简化了端口与部署细节 |
| [Rubin 计算网](rubin-fabric.png) | NVIDIA [16] 图 6–8 和架构表 3 |

厂商插图的使用条件见 [H100](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/notices.html)、[GB200](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/notices.html) 和 [Rubin NVL8](https://docs.nvidia.com/dgx-superpod/reference-architecture/scalable-infrastructure-rubin-nvl8-spectrumx/latest/notices.html) 文档声明。

## 照片与论文插图

- [DGX GB200 机柜](gb200-rack.jpg) 由 Pokiiri 拍摄，见 [Nvidia DGX GB200](https://commons.wikimedia.org/wiki/File:Nvidia_DGX_GB200.jpg)，Wikimedia Commons，2025，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。原图未改动。
- Jouppi 等的 [TPU v4](https://arxiv.org/abs/2304.01433v3) 图 3、1 分别对应[机柜](tpu-racks.png)和[立方体边界](tpu-cube.png)，图 5、6 合为[扭转环面与实测吞吐](tpu-twist.png)。
- Wang、Ghobadi、Shakeri、Zhang 和 Hasani 的 [Rail-only](https://arxiv.org/abs/2307.12169v5) 图 3、9 分别对应[通信矩阵](rail-map.png)和[迭代时间](rail-sweep.png)，图 1、6 合为[两种网络组织](rail-paper.png)。

两篇论文的配图均取自作者发布的 arXiv 版本，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。截取图面，组合图并排放置并添加分图标题，保留原始图例和数值。
