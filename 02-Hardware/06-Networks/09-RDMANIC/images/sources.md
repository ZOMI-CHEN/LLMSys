# 6.9 配图索引

九张示意图按作者提供的九幅例图顺序列出。每个 draw.io 文件均有同名 PNG 供正文引用。

| 例图 | 图源 | 读图要点 |
|---|---|---|
| 1 | [dispatch.drawio](dispatch.drawio) | 专家派发、逐跳暂停、拥塞通知与可靠传输确认 |
| 2 | [memory.drawio](memory.drawio) | 两端主机中转与显存直连 |
| 3 | [engines.drawio](engines.drawio) | RNIC 内部功能及依赖 |
| 4 | [initiator.drawio](initiator.drawio) | 载荷路径与请求发起者 |
| 5 | [traffic.drawio](traffic.drawio) | 均衡、汇聚与持续热点 |
| 6 | [flow.drawio](flow.drawio) | 逐跳信用与 PFC 的时间顺序 |
| 7 | [cnp.drawio](cnp.drawio) | RoCEv2 的 CE 标记、CNP 与源端调速 |
| 8 | [offload.drawio](offload.drawio) | 专用传输、可编程数据平面与基础设施卸载 |
| 9 | [experts.drawio](experts.drawio) | 64 MB 传输窗口的两种目的分布 |

## 第三方图与组图

下表编号对应正文文献。组图保留原图编号与连线，两幅源图分别为 [CPU Proxy](nvidia-proxy.png) 和 [IBGDA](nvidia-direct.png)。第三方图片的权利归原权利人，出版授权需单独核实。

| 本地文件 | 来源与位置 |
|---|---|
| [qp.png](qp.png) | 6　[Zhao 等，图 3](https://www.usenix.org/system/files/nsdi25-zhao-chenxingyu.pdf) |
| [scaling.png](scaling.png) | 7　[Wang 等，图 2](https://www.usenix.org/system/files/nsdi23-wang-zilong.pdf) |
| [nvidia-dgx.png](nvidia-dgx.png) | 9　[NVIDIA，DGX H100/H200 系统拓扑](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) |
| [ibgda.drawio](ibgda.drawio) | 12　[Markthub 等，图 1 与图 2](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/) |
| [convergence.png](convergence.png) | 16　[Zhu 等，图 13](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/lossless.pdf) |
| [pollara.png](pollara.png) | 23　[AMD，产品简报第 1 页](https://www.amd.com/content/dam/amd/en/documents/pensando-technical-docs/product-briefs/pollara-product-brief.pdf) |
| [nvidia-dpu.png](nvidia-dpu.png) | 24　[NVIDIA，DOCA 2.5.4 功能分区图](https://networking-docs.nvidia.com/doca/archive/2-5-4/dpu-functional-diagram) |
| [dpa.png](dpa.png) | 6　[Zhao 等，图 1](https://www.usenix.org/system/files/nsdi25-zhao-chenxingyu.pdf) |
