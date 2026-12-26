# 6.9 配图索引

图号按本节正文顺序排列。原生 draw.io 对象和组图中的照片均可在本地编辑，组图内嵌原素材，每份源稿对应一张同名 PNG。下表方括号内编号对应正文文献。第三方原图的权利归原权利人，出版授权需单独核实。

| 图 | 源文件 | 内容与来源 |
|---|---|---|
| 1 | [nvidia-dgx.png](nvidia-dgx.png) | DGX H100/H200 系统拓扑，沿用 NVIDIA 用户指南原图 [[1]](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) |
| 2 | [ai-node.drawio](ai-node.drawio) | 四卡计算网络与基础设施网络分工，按作者的节点示意重绘  |
| 3 | [gb300-cx8.drawio](gb300-cx8.drawio) | 上图为 Wccftech 所载的 NVIDIA 平台架构，下图为 DirectNIC 的 PCIe 拓扑。右侧区分 GPU、独立 DMA 接口与网卡功能 [[2]](https://wccftech.com/nvidia-connectx-8-supernic-designed-for-blackwell-systems-pcie-g6-800gbe-speed/) [[3]](https://docs.nvidia.com/multi-node-nvlink-systems/grace-blackwell-cx8-gpudirect-rdma-guide/gpudirect_rdma_testing.html) |
| 4 | [nccl-proxy.jpg](nccl-proxy.jpg) | Hu 等的跨节点通信示意，保留 IB 与 Socket 两条路径 [[6]](https://arxiv.org/abs/2507.04786) |
| 5 | [initiator.drawio](initiator.drawio) | 主机中转、显存直连与 GPU 发起三条路径  |
| 6 | [nic-datapath.drawio](nic-datapath.drawio) | 按请求、访存、传输和发送控制划分 RNIC  |
| 7 | [ibgda.drawio](ibgda.drawio) | Markthub 等图 1、图 2。保留 [CPU 代理](nvidia-proxy.png) 与 [IBGDA](nvidia-direct.png) 原图编号。后者与作者提供的 NCCL EP 解读图相同 [[7]](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/) |
| 8 | [scaling.png](scaling.png) | Wang 等图 2，活跃 QP 与片上工作集 [[9]](https://www.usenix.org/system/files/nsdi23-wang-zilong.pdf) |
| 9 | [workload-demands.drawio](workload-demands.drawio) | 训练、MoE 解码、KV 交接与多模态通信的定性对照 |
| 10 | [traffic.drawio](traffic.drawio) | 均衡通信、同步汇聚与持续热点  |
| 11 | [path-or-port.drawio](path-or-port.drawio) | 对比逐包分散前后的路径与接收端负载，固定 64 MB，端口 400 Gb/s |
| 12 | [fabric-feedback.drawio](fabric-feedback.drawio) | 逐跳流控、拥塞反馈和可靠传输反馈的作用范围  |
| 13 | [convergence.png](convergence.png) | Zhu 等图 13，两条流的速率恢复实验 [[14]](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/lossless.pdf) |
| 14 | [experts.drawio](experts.drawio) | 实验二固定 64 MB 窗口的两种极端路由  |
| 15 | [ai-cards.drawio](ai-cards.drawio) | 从左到右为 NVIDIA ConnectX、AMD Pensando Pollara 400 与 NVIDIA BlueField。原照片分别取自 NVIDIA、Fusion Worldwide 与 NVIDIA 的产品页对应链接，未按物理尺寸缩放 [[15]](https://www.nvidia.com/en-us/networking/products/ethernet/supernic/) [[16]](https://www.fusionww.com/shop/product/4269629/Pollara-400-1Q400P) [[17]](https://www.nvidia.com/en-us/networking/products/data-processing-unit/) |
| 16 | [pollara-architecture.png](pollara-architecture.png) | Kevin Chu，AMD Pensando Pollara 400 AI NIC Architecture and Application，Hot Chips 2025，第 6 页原厂框图，整页渲染 [[21]](https://hc2025.hotchips.org/assets/program/conference/day1/HC%20Pollara%20400%20Final%2020250824.pdf#page=6) |
| 17 | [nvidia-dpu.png](nvidia-dpu.png) | NVIDIA DOCA 2.5.4 功能分区图 [[22]](https://networking-docs.nvidia.com/doca/archive/2-5-4/dpu-functional-diagram) |
| 18 | [dpa.png](dpa.png) | Zhao 等图 1，BlueField-3 和 DPA [[24]](https://www.usenix.org/system/files/nsdi25-zhao-chenxingyu.pdf) |
| 19 | [qp.png](qp.png) | Zhao 等图 3，发送调度与可编程出队控制 [[24]](https://www.usenix.org/system/files/nsdi25-zhao-chenxingyu.pdf) |
| 20 | [ai-evolution.drawio](ai-evolution.drawio) | 五项架构变化与对应的工程问题  |

两组交互实验及复算脚本见[实验说明](../labs/README.md)。
