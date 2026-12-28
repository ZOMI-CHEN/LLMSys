# 7.5 配图与来源

图号按[书页](../section.html)的阅读顺序排列。硬件组图中使用的产品图、机柜排布与接线资料归各原作者所有。彩色路径、版本、分片和资源池角色为本节示例。第三方材料可公开查阅，未明确列出开放许可的图片在对外出版前仍需核实复用授权。

## 机柜与节点底图

- NVIDIA B200 参考架构　[图 2](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image5.png) · [图 3](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image6.png) · [图 4](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image7.png) · [图 5](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image8.png) · [图 6](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image9.png) · [图 7](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/_images/image10.png)
- NVIDIA DGX B200 用户手册　[with-bezel](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-with-bezel.png) · [storage-nw](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-storage-nw.png) · [network-modules](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-network-modules.jpg) · [mb-tray-comp](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-mb-tray-comp.png) · [gpu-tray](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-gpu-tray.png) · [system-topology](https://docs.nvidia.com/dgx/dgxb200-user-guide/_images/dgx-b200-system-topology.png)

- 存储服务器正面取自 [Supermicro SSG-121E-NES24R](https://www.supermicro.com/en/products/system/Storage/1U/SSG-121E-NES24R)，复用 7.4 的图元。机柜和交换机取自 NVIDIA B200 参考架构图 2、7。千卡图每个机柜图标表示一柜，万卡图表示一个 SU，灰色链路抽样。
- [设备对照图](device-key.png)（[draw.io](device-key.drawio)）保留产品视图。DDN　[存储机柜局部](https://www.ddn.com/wp-content/uploads/2025/09/be425399-ddn-superpod-hero-ddn-superpod-1920x720_10000001fu0k001i000028.avif) · [AI400X3 系列](https://www.ddn.com/wp-content/uploads/2025/06/ddn-product-ai400x3-series.avif)。采用 DDN 官网产品图，图中机柜不用于推断型号、设备数量或布线。
- 芯片　[HardwareZone 刊载的 B200 封装](https://www.hardwarezone.com.sg/pc/components/feature-nvidia-blackwell-b200-gpu-will-tackle-xl-sized-generative-ai-models-secure-accelerated-computing) 取自本书 GPU 宏观架构一节的封装底图，[H200 模组](h200-sxm.jpg) 取自 7.1，[HBF 设计](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/corporate/Sandisk-Investor-Day_2025.pdf#page=98) 取自 7.2。DGX B200 机内没有 H200 和 HBF。
- [IEEE Spectrum 堆栈剖面](hbf-cutaway.jpg)与 [Tom’s Hardware 刊载的接口示意](hbf-stack.jpg) 嵌入 HBF 组图。保留 [ExpertFlow 含图注版](expertflow.jpg) 和 [Engram 转载图](engram-preview.jpg)，正文使用论文图面。
- 早期示意图另存为 [参数访问总览](weight-hierarchy.png)（[源稿](weight-hierarchy.drawio)）和 [专家搬运对照](expert-movement.png)（[源稿](expert-movement.drawio)）。新版采用同一套硬件位置追踪不同场景。

- [三种推理部署](serving-tiers.drawio) 中嵌入了 [Nextron 机柜图](https://images.openai.com/static-rsc-4/Uu70aQP3IftP2cIitF4977QnglUb3LrJ9sz1jFirFFvLxPd3AOtL38APFaXHwsB_7UAeFAnyB_etxkfRsP8rCVZIS77pVG_qnNpTVkZ-W4RPjUzFcNrEM3OUj5goFFjzDYwJiybLxVMxBP26dV2w7XP8Y1A_rplmXQ9l8ju1fzY?purpose=inline)、[FuriosaAI 设备照](https://images.openai.com/static-rsc-4/CwpGdgrg8zj_SL_k77HdMHoAT5a5j6_7dgse_i_9_3GyyBK5yEN1rgeThl3PPMGXqkqmN6matc8aEvyDOV3Ag_OzgV-0Eydf6_gnajywbEnzjZhQdQUkYs_mxcM42JM8-2coGQG5ZdSP_o1tZU6ZkxlGfBypYzbTrMB7EyX4fvM?purpose=inline)和 [OnePlus Community 内存图](https://images.openai.com/static-rsc-4/-bvtTxuRi-B2-_WqXl3owa-zHxr4noU9jVa_uC_L8UjZugFtipABk85uBSZm3vEk4bYzOb0Zzhc68zOC7LLGV3VMMvKjhCfH2aqG4CXjlYoI6ZO-p4oRcUDwh_b7p7rWJ9__SGhHAgRTMAO0Wdo4tn6VoCtj2pVYpjFHAtcAZFk?purpose=inline)。图下通路为示例，未将示意图片当作硬件配置依据。

## 正文图版

1. [fabric-map.png](fabric-map.png) · [draw.io](fabric-map.drawio)　1,024 卡集群中的一次权重分发。橙线从共享存储读出 v42，蓝线把它送到另一台 DGX，绿色标出同机第二份副本。设备取自 NVIDIA 与 Supermicro，连接为部署示例 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2) [[3]](../section.html#ref-3)
2. [pod.png](pod.png) · [draw.io](pod.drawio)　从机柜到交换网络。(a) 单个 SU，(b) 网络和管理机柜，(c) 存储网，(d) 计算网。NVIDIA DGX SuperPOD B200 参考架构图 2、3、6、5 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2)
3. [b200-node.png](b200-node.png) · [draw.io](b200-node.drawio)　DGX B200 节点。(a)–(d) 取自[b200-trays.png](b200-trays.png) · [draw.io](b200-trays.drawio)　节点放大。(a) 后面板，(b) 网络模块与 DPU，(c) 主板托盘，(d) GPU 托盘。箭头标示接口和器件位置。NVIDIA [[2]](../section.html#ref-2) [[4]](../section.html#ref-4)。(e)、(f) 取自[b200-pcie.png](b200-pcie.png) · [draw.io](b200-pcie.drawio)　从计算端口追到 GPU。组图 (e) 为 ConnectX-7 模块和 OSFP 端口映射，(f) 为双路 CPU、PCIe、BlueField-3、GPU 与 NVSwitch 的连接。NVIDIA [[4]](../section.html#ref-4)
4. [packages.png](packages.png) · [draw.io](packages.drawio)　芯片与存储介质。(a) B200 封装展示图，HardwareZone [[5]](../section.html#ref-5)，(b) NVIDIA H200 SXM 模组 [[6]](../section.html#ref-6)，(c) Sandisk HBF 堆栈方案 [[7]](../section.html#ref-7)
5. [dense.jpg](dense.jpg)　多头注意力中的投影矩阵与稠密 FFN 的两次线性变换。Huijeong Kim [[8]](../section.html#ref-8)
6. [moe.jpg](moe.jpg)　共享专家与路由专家在同一个 FFN 位置汇合。ByteByteGo [[9]](../section.html#ref-9)
7. [train-path.png](train-path.png) · [draw.io](train-path.drawio)　预训练时的两条路径。恢复和保存分别沿橙线向下、向上，训练步内的跨机聚合走蓝线。下方展开 R06、R38 的本地分片 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2) [[3]](../section.html#ref-3)
8. [megatron.png](megatron.png)　层内张量并行和层间流水线并行。Narayanan 等，Megatron-LM 图 2 [[13]](../section.html#ref-13)
9. [fsdp.png](fsdp.png)　前向与反向计算前的参数收集、释放和重新收集。Zhao 等，PyTorch FSDP 图 1，CC BY-NC-ND 4.0 [[14]](../section.html#ref-14)
10. [train-placement.png](train-placement.png) · [draw.io](train-placement.drawio)　千卡训练的放置示例。从四个流水线阶段放大到 SU 1 的四个副本组，再看 R06 第一台 DGX 的八张卡。分组为本文设计 [[1]](../section.html#ref-1) [[13]](../section.html#ref-13) [[14]](../section.html#ref-14)
11. [refit-path.png](refit-path.png) · [draw.io](refit-path.drawio)　SU 1、2 运行 Trainer，SU 3、4 运行 Rollout。A 在 D2 所接的共享存储交接，B 经计算网 P5 直接传送 v43。底部展示 TP4 到 TP2 的切片对应关系 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2) [[3]](../section.html#ref-3)
12. [tensorhub.png](tensorhub.png)　发布引用与读取实际权重走不同通路。Ye 等，TensorHub 图 2，CC BY 4.0 [[17]](../section.html#ref-17)
13. [deploy-path.png](deploy-path.png) · [draw.io](deploy-path.drawio)　冷启动的前两轮分发。蓝色实线为第一轮，蓝色虚线为第二轮。待跨机传输完成后，每个节点再经 NVSwitch 复制第二组 TP4 权重 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2) [[3]](../section.html#ref-3)
14. [serverlessllm.png](serverlessllm.png)　面向加载的检查点布局、地址绑定与分块搬运。ServerlessLLM 图 2 [[18]](../section.html#ref-18)
15. [loader.jpg](loader.jpg)　分级队列与固定页内存池中的并发加载。Chivier [[19]](../section.html#ref-19)
16. [aiturbo-fabrics.png](aiturbo-fabrics.png)　计算节点、两套网络及存储带宽成本。AITurbo 图 1 [[23]](../section.html#ref-23)
17. [aiturbo-load.png](aiturbo-load.png)　不同存储带宽、XPU 数与缓存状态下的检查点加载时间。AITurbo 图 17 [[23]](../section.html#ref-23)
18. [blitzscale.png](blitzscale.png)　全局参数池、模型来源、本地缓存和在线扩容调度。Zhang 等，BlitzScale 图 6 [[24]](../section.html#ref-24)
19. [modelexpress.png](modelexpress.png)　ModelExpress 中源副本、元数据服务与新副本的调用顺序。NVIDIA 技术文章图 2 [[25]](../section.html#ref-25)
20. [core-path.png](core-path.png) · [draw.io](core-path.drawio)　16,384 卡的计算网络。蓝色实线送第一份权重进入 G8，蓝色虚线在 G8 内继续转发。K、P、L 分别按每组 32、64、32 台交换机合并显示，八域分组是仿真假设 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2)
21. [active.jpg](active.jpg)　逐层选择专家。黄色标记当前 token 要用的专家，灰白色专家仍保有完整权重。AAA [[26]](../section.html#ref-26)
22. [expert-path.png](expert-path.png) · [draw.io](expert-path.drawio)　在线专家派发。蓝线表示跨 SU 的 Dispatch 与 Combine。若执行端缺少权重且需要访问远端后备存储，才会启用 D4 至 R38 的橙色虚线 [[1]](../section.html#ref-1) [[2]](../section.html#ref-2) [[3]](../section.html#ref-3)
23. [placement.jpg](placement.jpg)　大规模 EP 部署中的节点、GPU 与本地专家。部署示意及 LMSYS 工程案例 [[27]](../section.html#ref-27)
24. [eplb.png](eplb.png)　不同 EP 规模下启用和关闭 EPLB 的均衡度仿真。LMSYS [[27]](../section.html#ref-27)
25. [mixtral-routing.png](mixtral-routing.png)　Mixtral 的专家选择和缓存状态。Eliseev、Mazur 图 1 [[28]](../section.html#ref-28)，CC BY 4.0
26. [moe-infinity.png](moe-infinity.png)　同一条路由历史下的 LRU、累计计数和请求级预测。MoE-Infinity 图 6 [[30]](../section.html#ref-30)，CC BY-SA 4.0
27. [expertflow-paper.png](expertflow-paper.png)　预测缓存与执行期的高优先级纠错。ExpertFlow 图 5 [[31]](../section.html#ref-31)，CC BY-NC-ND 4.0
28. [serving-tiers.png](serving-tiers.png) · [draw.io](serving-tiers.drawio)　三种部署下的权重与激活通路。(a) GB200 NVL72，(b) FuriosaAI 推理卡，(c) 手机内存示意。产品图分别来自 Nextron、FuriosaAI 和 OnePlus Community，箭头表示部署假设 [[32]](../section.html#ref-32) [[33]](../section.html#ref-33) [[34]](../section.html#ref-34)
29. [sparse-address.png](sparse-address.png) · [draw.io](sparse-address.drawio)　条件计算与条件查表在地址生成时刻和读取粒度上的差别
30. [engram.png](engram.png)　确定性 N-gram 索引、并行查表与上下文门控。Cheng 等，Engram 图 1 [[35]](../section.html#ref-35)，CC BY 4.0
31. [flexgen.png](flexgen.png)　多批次逐行执行与按层分块执行的访问顺序。FlexGen 图 3 [[36]](../section.html#ref-36)
32. [hbf-package.png](hbf-package.png) · [draw.io](hbf-package.drawio)　Sandisk HBF 封装示意。(a) 堆栈与垂直互联，IEEE Spectrum [[37]](../section.html#ref-37)。(b) 逻辑裸片到计算端的接口，Tom’s Hardware [[38]](../section.html#ref-38)
33. [ocp-moe.png](ocp-moe.png)　MoE 专家等数据在 HBF 通道间交错与独立放置的示例。OCP HBF 图 50 [[40]](../section.html#ref-40)
34. [ocp-weight.png](ocp-weight.png)　大块权重的跨通道并行读取与条带布局。OCP HBF 图 51 [[40]](../section.html#ref-40)

## 直通路径补充资料

- [gds.jpg](gds.jpg)　经过系统内存的 bounce buffer 与 GDS 直接通路。NVIDIA，TechTarget 刊载 [[21]](../section.html#ref-21)
- [gds-remote.png](gds-remote.png)　本地 NVMe 和远端 NIC 作为数据源的 GDS 通路。NVIDIA 技术概述图 1 [[22]](../section.html#ref-22)

原始资料中另有三个网页站点标识链接，仅用于辨识出处，不参与技术图编号。[USENIX](https://www.google.com/s2/favicons?domain=https://www.usenix.org&sz=32)、[Sandisk](https://www.google.com/s2/favicons?domain=https://documents.sandisk.com&sz=32)、[arXiv](https://www.google.com/s2/favicons?domain=https://arxiv.org&sz=32)。
