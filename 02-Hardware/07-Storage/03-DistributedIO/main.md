<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.3 分布式存储与 AI I/O (DONE)

设想两个作业共用一套存储。一个在读训练样本，另一个每隔 20 分钟保存一次检查点（Checkpoint）。平时训练很平稳，可一到保存检查点的时候，总有几个进程迟迟拿不到下一批样本，整组 GPU 都得等。两个作业读写的是不同文件，监控上也还有空闲带宽，为什么会相互影响？

在 DeepSeek 3FS 的生产记录 [[1]](#ref-1) 中，240 台存储服务器同时服务后训练和评估作业。先看 @fig-io-production 下半幅。相邻两条竖向网格线相隔四小时，中间约有十二次写入尖峰。每隔约 20 分钟，一次检查点写入把带宽推到约 3 TiB/s（约 3.30 TB/s），持续约 6 秒。

![240 台存储节点同时服务后训练和评估作业，论文 Figure 3-DeepSeek [[1]](#ref-1)](images/3fs-production.png){#fig-io-production .lightbox width=85%}

原图的 1 TiB/s 等于 $2^{40}$ B/s，约合 1.10 TB/s。全天聚合读带宽平均为 0.96 TiB/s、峰值为 4.67 TiB/s，折合约 1.06 和 5.13 TB/s。写带宽平均为 0.25 TiB/s、峰值为 3.23 TiB/s，折合约 0.27 和 3.55 TB/s。论文另举的 DeepSeek-V4-Pro 单份检查点约为 10 TiB（约 11.00 TB）。这里统计多个作业的总流量，不能用一次尖峰的高度和持续时间反推单份文件大小。

**写入尖峰期间，读样本的 GPU 等了吗？** 上半幅只记录每秒读了多少数据。先找出同步训练中最后拿到样本的进程（Rank），将其预取队列耗尽、读请求完成和 GPU 等待的时刻与尖峰对齐。若等待发生在数据到达之后，应查客户端解码。若读请求本身变慢，再沿分片编号查服务盘、网口和可选副本。

以 NVIDIA DGX GB200 SuperPOD [[2]](#ref-2) 为例，@fig-io-su 左下方的八个计算机架组成一个可扩展单元（Scalable Unit，SU）。从右侧的 High Performance Storage 出发，沿黑色虚线到存储侧的叶交换机（Leaf），再沿橙色连线上行到脊交换机（Spine）。读出的样本从这里沿绿色连线回到计算侧 Leaf，最后进入左下方的机架。写检查点时，数据沿相反方向流动。

![一个可扩展单元内的存储与带内以太网，Figure 13-NVIDIA [[2]](#ref-2)](images/nv13.png){#fig-io-su .lightbox}

全双工链路可以同时收发，读和写未必会在网口上排队。可这两个文件的某些分片可能恰好落在同一块 SSD 上。若读请求排在一批写请求后面，其他盘即使空闲也帮不上忙。要缩短这次等待，就得知道样本还有哪些副本，能走哪些路径，以及 GPU 最晚什么时候要用到它。

::: {.source-credit}
By ZOMI、吴冠霆
:::

## AI 集群存储架构

最省带宽的做法，是让一部分读取留在计算节点里。同一份样本第一次读可能穿过整个数据中心，第二次读能否留在本机，取决于缓存的位置和作业的调度。

### 连接方式与访问语义 {#storage-access}

训练进程要读数据流 A 的第 70 号样本。索引告诉它，样本位于分片 A1 内。此时有三个不同的问题。机器怎样接到设备？加载器用什么名字找到这段字节？几台服务器合起来怎样保存和供应 A1？

**连接方式。** 计算托盘上的 NVMe 缓存盘经本地 PCIe 接入，这种直接连接称为 DAS（Direct Attached Storage）。若把设备接到交换网络上，主机就能经网络访问远端存储，这类连接可统称为 Fabric-Attached Storage。实际部署常用两个名称 [[37]](#ref-37)。存储区域网络（SAN）常把远端卷以块设备形式交给主机，由主机管理上面的文件系统。网络附加存储（NAS）则由服务端管理文件系统，客户端通过 NFS 等协议访问共享目录。两者都可以使用以太网，仅凭网线判断不了应用看到哪一层。

**访问语义。** 假设 A1 中每份样本占 1,000,000 B，不计头部，编号从 64 开始。A:70 的起点就是 6,000,000 B。沿 @fig-io-address 三条路径往下看，变化的是谁负责把这个偏移换算成设备请求。

![同一段样本的三种读取方式。(a) 块缓存，(b) 并行文件，(c) 对象范围读，(d) [Micron 9550](../01-StorageModel/section.qmd#fig-sm-devices)、DDN AI400X2T [[8]](#ref-8) 与华为 A800 [[7]](#ref-7) 的硬件示例。设备与上方接口没有逐列对应关系](images/addressing.png){#fig-io-address .lightbox width=100%}

- **(a) 块（Block）。** 若缓存管理器直接管理一个 NVMe 命名空间 [[38]](#ref-38)，它要记住 A1 在卷中的位置。假设 A1 连续存放且起点对齐，逻辑块大小为 4096 B。目标范围从相对逻辑块号（LBA）1464 开始，块内偏移为 3456 B，要读 245 块。控制器再把 LBA 映射到实际介质。改用 NVMe over Fabrics（NVMe-oF）访问远端命名空间，仍可以按块号读。
- **(b) 文件（File）。** 加载器按路径打开 A1，再从偏移 6,000,000 B 处读 1,000,000 B。NFS 客户端可以用文件句柄向服务器读数据。Lustre、3FS 等并行文件系统的客户端还可依据文件布局，向相应的存储节点发起读取。分片跨两台机器时，一次应用读取可能拆成多笔 I/O。
- **(c) 对象（Object）。** 若 A1 是桶中的一个对象，加载器可以按桶名和对象键发起 S3 GetObject 请求 [[39]](#ref-39)，指定 `Range: bytes=6000000-6999999`。区间两端都包含在内。服务端负责定位底层数据。若预计马上要读 A:71，也可以取回整片，放入[本地分片缓存](../04-TrainingStorage/section.qmd#fig-train-sample)。

**系统组织。** 看 (d) 中的盘和存储节点。单台服务器可以集中管理多块盘，也可以与其他服务器共同保存分片和副本。把这批服务器独立于 GPU 集群部署，就能分别扩充容量和算力。在计算端增加本地缓存后，第二次读 A1 可能完全不经过网络。集中或分布描述数据由谁管理，存算分离描述资源能否独立扩展，分层缓存决定一次读取实际走多远。

同理，Tensor、Vector 描述应用怎样组织数据，`.bin` 和 Safetensors 涉及文件命名或字节布局，检查点则是一组用于恢复的状态。它们都可以写成共享文件，也可以上传成对象。即便 Lustre 内部把数据交给对象存储服务器，训练进程看到的仍可以是文件路径。

### 从 AI 节点、超节点到数据中心 {#从-ai-节点超节点到数据中心}

训练进程一边同步梯度，一边预取下一批样本。沿 @fig-io-fabrics 追踪这两份数据，可以辨认三条通路。

- **域内互联（Scale-Up）**　沿绿色连线，同一超节点的 GPU 交换张量分片。互联域可以覆盖一台服务器，也可以跨越多个计算托盘。
- **跨域计算网（Scale-Out Compute Fabric）**　沿灰色实线，两个超节点同步梯度。扩容时，同一条路也可以传送已有 GPU 上的权重副本。
- **存储网（Storage Fabric）**　从底部 SSD 阵列沿蓝线上行，预取的样本进入计算节点。检查点写回时，数据沿相反方向流动。

![集群的三条数据通路。示例采用独立存储网，蓝色虚线穿过灰带处没有交换端口](images/fabrics.png){#fig-io-fabrics .lightbox}

图中三条路径按通信双方和用途划分。若跨域计算和存储 I/O 共用网卡或交换机上行口，就要把同一方向的流量合并核算。样本一旦命中本地 NVMe，便不再占用共享存储出口，但仍可能与通信缓冲区争用 PCIe 或主存带宽。

不过，即便 NVLink 已经把多个计算托盘连成了超节点，每块 SSD 仍接在某个托盘的 I/O 控制器上。以 DGX Vera Rubin NVL72 [[3]](#ref-3) 为例，@fig-io-rubin 两侧的 Bay B 各有两个 E1.S NVMe 缓存盘位，中央的 BlueField-4 DPU 负责以太网存储接入和系统管理通信。每个托盘另有一块 E1.S 启动盘。

![Vera Rubin 计算托盘正面，四个缓存盘位分列两侧-NVIDIA [[3]](#ref-3)](images/rubin-front.png){#fig-io-rubin .lightbox}

把面板和 @fig-io-rubin-pcie 对起来看，顶部四个 E1.S 图标就是缓存盘，CPU 1 右侧另有一块启动盘。以最左边的缓存盘为例，紫色的 PCIe 连线通向 CPU 0，CPU 0 再通过浅蓝色的 C2C 链路连接 GPU 0 和 GPU 1。若读者换成 GPU 3，它就位于 CPU 1 一侧，数据可能要多跨一个互联。底部密集的 NVLink 连线描述的是 GPU 之间的互联，单看它们无法判断本地盘读得有多快。

![计算托盘内的 NVMe、PCIe Switch、CPU 与 GPU 连接-NVIDIA [[3]](#ref-3)](images/rubin-pcie.png){#fig-io-rubin-pcie .lightbox width=85%}

Rubin 用户手册 [[4]](#ref-4) 给出了一种读缓存配置。四块盘用 RAID 0 组成一个卷，启用 `cachefilesd` 后，首次读取共享文件时可以在本地留一份。即使本地卷损坏，原文件仍在共享存储上。

本地读缓存丢了可以回源。最新检查点若只写到本机，整机失效时却可能丢失。因而要分别记录训练何时继续计算、另一台机器何时能从该版本恢复，详见 [7.4 的故障恢复](../04-TrainingStorage/section.qmd#fig-train-racks)。

### 计算网络与存储网络 {#计算网络与存储网络}

后台回写把网络传输推迟到了训练继续运行的时候。此时，写检查点和同步梯度就可能争用同一批端口。

GB200 SuperPOD [[2]](#ref-2) 把跨机架的 GPU 集合通信放在独立的 InfiniBand 网络上。@fig-io-super 里每层灰色底板都代表一个 SU，最前面那层复用了 @fig-io-su 的存储与带内管理以太网。新增的红线从本组两台 Spine 向上接到 Super Spine。这样一来，各组仍有自己的存储网络，跨组读写才需要走到最上层。

![经 Super Spine 互联的多个 SU，Figure 14-NVIDIA [[2]](#ref-2)](images/nv14.png){#fig-io-super .lightbox}

把[机架连接图](https://images.openai.com/static-rsc-4/3jUYadgYJ0OE2gbKfigE_fxbm_lCZk4L1F1OKh7vkqvedzEuE7Hk2LPwwHyNjU3Bl7Mre8N7YY-YI3F2aan5cRTHxfkll8JVlixZGJI1gTYpKdWREBVMkFWJ66ZKfo7MmZdNsRlS3JFUFpsxPzpavomFUS4aCepnBYUKBl_gPgk?purpose=inline)简化成 @fig-io-underlay，就能比较同一份样本放在不同位置时的路径。假设读者在左框的 GB200 Rack，样本也在左框的 High Speed Storage。读出的数据从右边一组 Leaf 上行到本组 Spine，再从左边一组 Leaf 下行，全程留在框内。若样本只在右框，数据就要沿斜线经过框外的 Super Spine 才能回来。多个 SU 同时读取右框的热门分片时，会争用右框通往上层的端口。即使为存储划出专用 VXLAN，这些物理端口的容量也不会增加。

![存储以太网的底层交换路径和端点，Figure 15-NVIDIA [[2]](#ref-2)](images/nv15.png){#fig-io-underlay .lightbox}

这套设计在每个 SU 的存储设备侧提供 16 路 800 Gb/s 连接，单向合计 1,600 GB/s。计算侧的下行与上行带宽之比为 5∶3，所有下行端口同时满速发送，上行便会排队。对反复被多个 SU 读取的热门数据，把副本放到读者所在的 SU，就能省下跨单元的那段带宽。

另一种做法是共用一套高速网络，尽量让流量留在本区。Fire-Flyer 2 [[5]](#ref-5) 把 GPU 通信和分布式文件系统 3FS 的读写都放到 InfiniBand 上。@fig-io-ff 中，上下两棵胖树分别属于 A、B 两区。区内的 Leaf 和 Spine 之间连线密集，跨区却只有中间两台交换机可走。

![Fire-Flyer 2 的双区胖树与有限的跨区连接，Figure 5-An 等 [[5]](#ref-5)](images/fireflyer.png){#fig-io-ff .lightbox width=82%}

图中蓝色箭头标出了 GPU 节点和存储节点在 Leaf 上的接入位置。按[两区的端口分配](https://images.openai.com/static-rsc-4/5hXsE7so4Y65mrWzYhT_f6YVpX0Eif4mnl12ApEsqFBHSZiTVVWxMnWiB7p51MAU5YBXMJFzevIvDdF980sv7pSEmvzZG41xK37Akwk9nUA6f6zNrnawTCHLy2JEfv_eigqEDFPN0GTh-DlJoKbjDxru2eupxA3y8owsD9poYsk?purpose=inline)，每区有 800 个端口，接入约 600 台计算节点。每台存储服务器把两张网卡分别接到两个区，因而两边都能就近读到同一批盘，不必绕经中间两台交换机。

这样保住了跨区带宽，区内却还有两处可能排队。梯度和文件数据经过同一个交换端口时，团队把 HFReduce、NCCL 和 3FS 流量分到不同虚拟通道，由交换机在队列间仲裁。几十台存储服务器同时向一台计算节点回送数据时，瓶颈又转到接收端。3FS 让服务端在发送前先申请许可，由接收端决定同一时刻放行多少个发送者。

有些作业选择共用网络，是因为单独留给存储的入口太窄了。以智能体发起的一次分布式查询为例，GPU 先扫描共享存储上的 Parquet 文件，再按分组键把记录重新分发给其他服务器（Shuffle）。扫描时最忙的是存储到计算节点的路径，重分发时最忙的可能是计算节点之间的路径。

NVIDIA 在这类负载上的测试与建模 [[6]](#ref-6) 显示，扫描最密集的压缩数据时，要让 GPU 充分发挥性能，每卡至少需要 35 GB/s 的存储供给。对照 @fig-io-scan 左侧，一台 Vera RTX PRO 服务器的八张 GPU 共用一颗 800 Gb/s 的 BlueField-4 DPU，Scale-In 入口均分下来每卡只有 12.5 GB/s。后端再加闪存，也填不上这个缺口。

![Vera RTX PRO 服务器的安全接入与数据传输路径，每卡带宽按单向线速计。依据 NVIDIA 数据处理参考架构 [[6]](#ref-6)](images/scan-fabric.png){#fig-io-scan .lightbox}

于是这套参考架构让存储读取和 Shuffle 都走右侧的 Scale-Out 网络。ConnectX SuperNIC 经 Spectrum-X 以太网为每卡提供最高 50 GB/s 的网络带宽，BlueField-4 继续负责安全接入。扫描与 Shuffle 错峰时，都能用到高速端口。若下一批文件已经开始预取，上一批记录还在重分发，两股流量就得分摊同一方向上的接收带宽。

因此，决定是否共用网络，关键在于哪些流量会在同一时段、同一方向上相遇。上述 35 GB/s 只针对高强度扫描。Rubin 手册 [[4]](#ref-4) 也为远端并行文件系统提供了多种接法，默认走融合以太网，也可用 InfiniBand。

## AI 分布式存储系统

现在把视角移到网线的另一端。计算节点还在等数据，交换机却没有排队，存储服务器的网卡也没跑满。沿着读请求往回查，先看这台服务器上到底有几块盘在工作。

### 全闪存存储节点与硬件架构 {#存储节点与全闪存硬件架构}

按照 Fire-Flyer 2 的单机配置 [[5]](#ref-5)，要让多少块盘同时工作，才能把两张网卡跑满？从 @fig-io-budget 底部的绿色横条往上看，50 GB/s 的单向出口由两张 200 Gb/s 的 ConnectX-6 网卡平分，每张最多传 25 GB/s。再往上，16 块 NVMe SSD 的读流量经中间灰框里的 PCIe 和存储服务汇入这两个出口。

![Fire-Flyer 2 单节点带宽预算，按论文 Table IV 的设备清单绘制，连线表示带宽汇聚关系 [[5]](#ref-5)](images/ff-budget.png){#fig-io-budget .lightbox width=85%}

如果 16 块盘均匀分担，每块只需提供 3.125 GB/s。假如这批请求恰好只读其中四块，每块就得提供 12.5 GB/s，连 PCIe 4.0 ×4 单向约 7.88 GB/s 的接口上限都不够。其余 12 块盘虽然空闲，却没有这批请求要读的数据。这时增加网口只会让更多带宽闲着。

沿 @fig-io-products 比较三种接法。A800 让两个控制器都能到达一块盘，DDN 把两个控制器分别接入两套交换路径，Ceres 将盘接到可共享的后端网络。追一笔读请求，三个位置都可能成为瓶颈。

[]{#fig-io-a800}[]{#fig-io-ddn}

![(a) 华为 A800 控制框 [[7]](#ref-7)，(b) DDN AI400X2T [[8]](#ref-8)，(c) VAST Ceres 开盖视图 [[9]](#ref-9)](images/flash-platforms.png){#fig-io-products .lightbox}

:::::: {.callout-note collapse="true" title="接线对照　双控制器与双交换平面分别保护什么"}

**控制器故障。** @fig-io-products (a) 的 OceanStor A800 在 8U 框内装有两个控制器和最多 64 块 SSD [[7]](#ref-7)。

解决办法是让两个控制器都能访问同一块盘。华为白皮书 [[10]](#ref-10) 给出了实物和接线的对照。@fig-io-a800-io (a) 中，控制器从正面插入，接口模块和硬盘盒从背面插入，连接器正交对接，省去公共背板。每个[控制器模块](images/a800-board.jpg)内有两层板，每层两颗 CPU，四颗 CPU 彼此直连。

![(a) A800 控制框的正交对插结构，(b) 共享接口模块与双控、双端口盘的互联。华为白皮书图 2-1、2-9 [[10]](#ref-10)](images/a800-io.png){#fig-io-a800-io .lightbox}

在 @fig-io-a800-io (b) 中，任选底部一个硬盘盒，沿黄色连线向上都能走到 Ctrl-A 和 Ctrl-B。PALM NVMe SSD 有两个端口，顶部的共享接口模块也能接入两控。即使 Ctrl-A 离线，从网口经 Ctrl-B 到原盘的路径仍然完整。

共享接口模块经 PCIe 5.0 ×16 接入，DPU [[11]](#ref-11) 可用 PCIe P2P 在接口与盘之间搬运数据。多框部署还可用[双平面互联](images/a800-matrix.png)隔离交换机故障。

**交换机故障。** @fig-io-products (b) 的 AI400X2T 提供 16 个 200 Gb/s 端口，标称顺序读上限为 115 GB/s，见[设备规格](images/ddn-spec.png) [[12]](#ref-12)。

在 HGX H100 参考设计 [[13]](#ref-13) 中，AI400X2T 实际接出八个数据口。@fig-io-ddn-io (a) 中，绿色分支线把 2、6、10、14 号口接到 A，蓝色分支线把 4、8、12、16 号口接到 B。两种颜色都跨过了上下控制器的分界。断开任意一台交换机，每个控制器仍有两个数据口可用。另有 I 口供控制器直连，M 和 B 口用于带外管理。

![(a) AI400X2T 后面板与两台 SN5600 的接线，(b) 127 台 HGX H100 共用的存储集群。DDN 参考架构 Figure 7–9 [[13]](#ref-13)](images/ddn-io.png){#fig-io-ddn-io .lightbox}

剩下四个 200 Gb/s 口，单向合计最多 100 GB/s。哪怕盘和控制器完全正常，此时也达不到标称的 115 GB/s。**能在故障后继续服务，与能在故障后维持原来的吞吐，是两项不同的设计目标。**

@fig-io-ddn-io (b) 中，127 台计算服务器共用 12 台存储设备。两台处理文件名和属性，另外十台提供文件内容。每台数据设备运行四个对象存储服务器实例（OSS），管理八个对象存储目标（OST）。所以，大文件读得很快，大量小文件却迟迟打不开，这两件事完全可能同时发生。

::::::

**从一块盘追到 GPU。** 对照 @fig-io-products (c) 和 @fig-io-ceres (a)，[Ceres 机箱](images/ceres-front.webp)右侧的 E1.L 闪存盘提供容量，八块 U.2 盘提供低延迟存储。左侧两只拉手对应两个可抽换的 DNode 托盘。沿 (b) 自下而上，闪存经冗余 PCIe Switch 接到两侧托盘。一次读只需选一条可用路径，经托盘的 DPU 和网口把数据送上后端网络。

[]{#fig-io-dbox}

![(a) Ceres 的双托盘与两组 SSD [[14]](#ref-14)，(b) DBox 中 DNode 经 PCIe 交换芯片访问两组介质的逻辑路径。VAST Data [[15]](#ref-15)](images/ceres-path.png){#fig-io-ceres .lightbox}

若一个 DNode 离线，另一个仍能访问原盘。数据经提供文件服务的计算节点和前端存储网络到达训练服务器的 NIC，最后经 host 缓冲或受支持的直通路径写入 GPU。增加盘数扩充容量，增加服务节点可以并行处理更多请求。两者若共用已饱和的上行口，GPU 收到数据的速率都不会提高。

网口和盘都留出了余量，处理协议、校验和加密的 CPU 仍可能先饱和。这些工作里，有些在数据经过网卡时就能完成。

NVIDIA 在 2026 年 3 月发布的 BlueField-4 STX 参考架构 [[16]](#ref-16) 把这部分工作交给专用处理器。@fig-io-stx (a) 中的[机架](images/stx-rack.jpg)按层装入 (b) 所示的[存储托盘](images/stx-tray.jpg)。托盘中央并排的两颗芯片，在 (c) 的[处理器板卡](images/stx-processor.jpg)上看得更清楚。Vera CPU 和 ConnectX-9 SuperNIC 组合在一起，让托盘在接入 Spectrum-X 以太网的同时，也能就地处理存储请求。

[]{#fig-io-roles}

![上组 (a) STX 机架 [[16]](#ref-16)，(b) 存储托盘 [[17]](#ref-17)，(c) 存储处理器 [[18]](#ref-18)。下组为计算、控制与存储托盘分工，NVIDIA 图 1 [[19]](#ref-19)](images/stx-path.png){#fig-io-stx .lightbox}

沿 @fig-io-stx 下组的浅色横带看，三类托盘都有 BlueField，承担的工作却不同。左侧是运行训练和推理的 Rubin GPU 托盘，中间是运行调度器等控制服务的 Vera CPU 托盘。两者都用集成 Grace CPU 的 BlueField-4 DPU 分担 host 的网络和存储接入工作。右侧的 STX 托盘直接连接 SSD，负责提供共享 KV Cache。

以读取缓存为例，按 NVIDIA 的部署方式 [[19]](#ref-19)，数据从右侧 SSD 读出，存储处理器可在传输途中完成校验和加密，再由左侧 DPU 接收。中间的调度器决定任务放在哪里，缓存内容无需经它转发。这样能腾出 CPU 时间，却解决不了前面只有四块盘在忙的问题。要让其余盘也参与，还得看文件是怎么写进去的。

### DeepSeek 3FS 与并行存储 {#分布式文件与对象的并行访问}

四个训练进程打开同一份样本文件，各读其中一段。整份文件若只放在一台服务器上，四个进程就得共用这台机器的出口带宽。若文件散布在上百台机器上，进程又该去哪里找自己要的那一段？

沿 @fig-io-address (b) 继续追踪 A1。应用只给出文件偏移和长度，客户端要把它们换成一组服务器地址。

DeepSeek 的 3FS [[1]](#ref-1) 把“找到文件”和“读出数据”分开处理。@fig-io-overview 中，两种应用接口都汇入同一个用户态客户端。打开文件时，客户端走左侧的 Metadata Path，向元数据服务查询目录项和文件属性，这些信息保存在底部的 FoundationDB 中。

拿到布局信息后，客户端就能在本地查右侧的放置表（Chain Table）。例如，图中 Data Chunk 的箭头指向第 2 行，这一行列出 A、B、D，正好对应下面三台块服务器。客户端据此沿 Data Path 直接向块服务器取数，不必每读一块就回头查一次目录。

![3FS 用户态客户端、元数据路径与数据放置，论文 Figure 1-DeepSeek [[1]](#ref-1)，[MIT 许可](images/3fs-vnext-LICENSE.txt)](images/3fs-overview.png){#fig-io-overview .lightbox width=77%}

回到那四个训练进程。把文件切成 12 个等大的数据块（Chunk），轮流放到四个目标上，这种排布称为条带化。@fig-io-stripes 只画出每块的一个可读位置。四个进程（各对应一个 Rank）同时读第 0、1、2、3 块时，四列各接到一个请求。可如果采样器接连要第 0、4、8 块，三个请求就会全挤到第一列。

![四个 Rank 并行读取同一文件的 12 个 Chunk，图中每个块只画出一个可读位置](images/stripes.png){#fig-io-stripes .lightbox}

**文件分布均匀，访问仍可能集中。** 若业务允许，可以先从不同列并发预取，再按采样顺序组批。若所有进程都急着读同一块，就得看有没有其他副本能帮忙。

还有一种情况是四列都有数据可读，客户端却发得太慢。小请求逐个提交、逐个等待，上一块还在路上，下一块所在的盘就只能闲着。3FS 的 `main` 分支 [[20]](#ref-20) 保留 FUSE 文件接口，同时允许应用通过 USRBIO 将一批请求放进共享环形队列。用户态客户端一次取出多个请求，分发给不同服务器。数据读出后，服务器用 RDMA Write 写入已注册的客户端缓冲区。

批量提交的好处，在带宽峰值上未必看得出来。3FS 论文 [[1]](#ref-1) 的单客户端测试中，POSIX 异步 I/O 和 USRBIO 在高并发下都能逼近 200 Gb/s 的网卡上限。固定请求大小和并发度再比较，USRBIO 通常能以更低的延迟交付数据。

**副本放在哪里，决定了谁来接手故障流量。** @fig-io-chain 顶部两条虚线分别把路由表和文件布局送给客户端。下面以两条三副本链为例，块 0 和块 2 放在绿色的链 0，块 1 和块 3 放在橙色的链 1。

以块 0 为例，写入沿灰色箭头从 A 传到 B，再传到 C。采用 CRAQ 链式复制后，只要没有并发改写，A、B、C 中任一台都能沿蓝色箭头把数据直接写回客户端缓冲区。读一次块 0 只需其中一台响应，另外两台可以同时服务其他读者。

![3FS 客户端取得路由和文件布局。链内灰箭头为写入转发，蓝箭头为读取返回。机制依据 DeepSeek [[20]](#ref-20) 与 Fire-Flyer 2 [[5]](#ref-5)](images/replicas.png){#fig-io-chain .lightbox}

故障会放大副本放置的差异。假如 A 上所有数据都只在 B、C 上留副本，A 一旦离线，整个集群里能接手这批请求的就只有 B、C。

3FS 论文 [[1]](#ref-1) 的表 4 给出了一个只有七台机器的例子。A 参加三条链，同链的伙伴分别是 B 和 C、E 和 D、F 和 G。A 离线后，六台幸存机器各出现在一条受影响的链上。只要三条链原先的访问热度相近，额外流量就有机会摊到六台机器上。

这种安排来自平衡不完全区组设计（BIBD）。部署工具 [[21]](#ref-21) 在上线前生成放置表，尽量让每台机器参与的链数相近，也让任意两台机器成为伙伴的次数相近。这种平衡针对的是节点组合，实际负载还要看每条链上的数据有多热。

**读取可以从多份副本里选一份，写入却得把每份都存好。** 对长期保留的训练集，副本占用的容量很可观。3FS 的 `vnext` 分支 [[22]](#ref-22) 引入了纠删码（EC）。按 1 KB 为 1,024 字节计，512 KB 的块存双副本要占 1,024 KB。换成 8+2 编码，把八个 64 KB 的数据片和两个同样大小的校验片分到十台机器，只占 640 KB。

读完整块时，原来只需等一台服务器，现在得凑齐八片，最慢的一片决定完成时间。3FS 可以在读八个数据片的同时多读一个校验片。若一片数据迟迟未到，就用先到的七个数据片和一个校验片还原它。这样多读了 64 KB，却不用等最慢的那块盘。

修改几个字节也变麻烦了，因为数据和校验要一起更新。3FS 对局部改写使用副本，已编码的块要先转回副本。写满且一段时间没有改动的块，可以在后台转成纠删码。若一次就写入完整块，客户端也可以直接编码写入。

推理引擎遇到的麻烦更早一步。新一轮对话到来时，它拿到的是输入前缀，想找的是此前为这段前缀算好的键值缓存（KV Cache）。早期 3FS 把缓存存成文件，引擎得先把缓存块对应到文件，才能读取。

对照 @fig-io-kv-path 的两行，变化发生在推理引擎和存储服务之间。上面的文件路径要先把缓存键映射到文件。下面的 `vnext` 专用客户端 [[23]](#ref-23) 允许引擎按键查表，直接调用 Chunk API。存储端按前缀哈希和缓存类型等信息定位块，仍能沿用文件数据的批量读写和 SSD 空间管理机制。图中的箭头表示接口调用，数据最终写入哪种内存还取决于传输路径。

![3FS 的文件访问与专用 KV Cache 访问路径-依据 DeepSeek 两个分支的接口说明 [[22]](#ref-22)](images/kv-path.png){#fig-io-kv-path .lightbox}

@fig-io-evolution 中间的蓝框保留了早期 3FS 的副本机制，又增加了纠删码。沿左支往下看，训练作业可以沿用 FUSE、USRBIO，也可以用原生文件或 Blob 客户端。论文中的 240 节点实例用双副本保存训练状态等数据。右支的 300 节点推理集群则用专用客户端访问缓存块，用纠删码保护数据。底部两框是两套部署实例，接口本身并不限定保护方式。

![从早期 3FS 到不同工作负载的客户端和生产部署。依据 Fire-Flyer 2 [[5]](#ref-5)、3FS 论文 [[1]](#ref-1) 和 vnext 接口说明 [[22]](#ref-22)](images/3fs-evolution.png){#fig-io-evolution .lightbox}

### 存算分离与新型 AI 存储架构 {#存算分离与-ai-存储集群}

增加一批 GPU，不必给每台新机器都配齐整个数据集。但如果新作业带来的文件打开请求压满了存储端 CPU，能否只增加文件服务的算力？这取决于计算和存储在哪一层分开。

@fig-io-levels 中有两层分离。第一层在蓝色的存储网络两端。GPU 节点按计算需求增减，训练数据留在共享存储里。3FS 和基于 Lustre 的 DDN EXAScaler [[24]](#ref-24) 都可以这样部署。至于能不能只增加文件服务的处理能力，要看虚线框里的第二层。

![计算集群与共享存储的边界，以及存储系统内部的服务与介质分离。虚线框内以 VAST DASE 为例 [[15]](#ref-15)](images/two-levels.png){#fig-io-levels .lightbox width=79%}

虚线框里，蓝色的 CNode 负责文件服务、元数据处理和数据保护，橙色的 DNode 留在盘柜里连接 SSD。两者之间还有一张后端网络 NVMe Fabric。

以 VAST DASE 为例，沿 @fig-io-dase 的共享访问路径从顶部任选两个 CNode 往下看，它们都连接到中间同一张网络，可以访问下方三个 DNode。最底部的 One Namespace 表示这些数据对外呈现为同一个命名空间。新增 CNode 不需要先搬来一份旧数据，就能开始分担请求。

![多个 CNode 通过 NVMe Fabric 访问同一命名空间中的数据-VAST Data [[15]](#ref-15)](images/vast-dase.png){#fig-io-dase .lightbox}

这正好适用于文件打开请求压满 CNode 的情形。若瓶颈在盘柜出口，更多 CNode 只会把请求更快地送到同一个队列。此时要看后端链路是否有余量，以及热门分片能否移到其他盘柜。

实际部署时，文件服务和介质接入也可以放回同一台机器。VAST 与 Supermicro 的 EBox [[25]](#ref-25) 就在一台服务器上运行一个 CNode 和两个 DNode 容器。软件仍能分别调度这些角色，但主机一旦掉电，三个实例会一起退出。

从 @fig-io-daos 左上角的单路服务器看，网卡和 NVMe 盘分别通过 PCIe 接到 CPU，CPU 上方是存放持久索引的存储级内存。DAOS [[26]](#ref-26) 通过用户态 SPDK 访问 NVMe。右上角的双路服务器把这组连接重复了两次。两颗 CPU 通过 UPI 互联，各有本地网卡和盘，各运行一个服务实例。

下半幅的两个黑圈指向同一种双路服务器，区别在于橙色节点放在哪里。左边采用集中部署（Pooled），橙色的存储节点都在机架右侧。右边的超融合部署（Hyper-converged）把它们分散在计算节点之间，本地作业和远端读者便要分享这些机器的 CPU 和网卡。

![DAOS 的单路与双路服务器、SCM 和 NVMe 数据布局，Figure 2-1-DAOS [[26]](#ref-26)，[项目许可](images/daos-LICENSE.txt)](images/daos.png){#fig-io-daos .lightbox}

多轮对话也有类似的取舍。第一轮由服务器 A 处理，KV Cache 留在 A 的本地盘。第二轮到来时 A 正忙，空闲的 B 要么等 A 传来缓存，要么重新计算前缀。如果始终让 A 处理这段对话，请求又得排队。

如果多台机器能读到同一份缓存，调度器就多了一种选择。NVIDIA CMX [[27]](#ref-27) 用 STX 存储托盘组成 @fig-io-cmx-rack 中的独立机架，让一组计算节点通过 Spectrum-X 以太网共享闪存。

![CMX 机架与存储托盘-NVIDIA [[17]](#ref-17)](images/cmx-platform.jpg){#fig-io-cmx-rack .lightbox width=72%}

先看 @fig-io-cmx 中蓝色区域右边的支路。本地 SSD（G3）接在系统内存（G2）这一侧。即使 GPU HBM（G1）里的缓存已经换出到 G3，它仍留在原来的机器上。再看蓝色区域下沿，存储前端和后端隔着一条标为 Spectrum-X Ethernet 的网络连接。越过这条边界，才到了多台机器都能访问的共享闪存 G3.5。最下方的 G4 继续保存需要持久化的文件、对象和历史状态。

![CMX 的计算侧前端、Spectrum-X Ethernet 与闪存后端-Blocks & Files [[28]](#ref-28)，分层依据 NVIDIA [[27]](#ref-27)](images/cmx-tier.jpg){#fig-io-cmx .lightbox width=88%}

现在让 B 接手这段对话。若前缀已在共享层，B 的 DPU 就从图中的 Storage Front End 发起 RDMA 请求，由 Storage Back End 的 STX 处理器访问 NVMe。DOCA Memos [[17]](#ref-17) 提供键值接口，Dynamo 也可以优先把请求送往已有缓存的节点。

3FS 的专用客户端让引擎按前缀找回缓存块，CMX 还定义了共享介质的位置和传输路径。无论采用哪种设计，一次命中能省下多少时间，取决于取回全部缓存和在 B 上重算前缀哪一个更快。

## AI I/O 与 GPU 直通

要比较取回和重算，就得把计时终点放在 GPU 真正能用上数据的那一刻。存储客户端报告读取完成时，数据可能还在 host 内存里。

### GPUDirect Storage 与数据通路 {#传统-io-与-gpudirect-storage}

假设远端返回了 1 MB 数据。沿 @fig-io-gds 的黄色箭头，网卡把它写入 host DRAM，GPU 的复制引擎再从这里把它读走。网络只传了 1 MB，内存控制器却至少承担了 1 MB 写和 1 MB 读。即使文件系统绕开了页缓存，这两次访问仍可能存在。

![传统 I/O、本地 GDS 和远端 GDS 的计算节点数据通路，Figure 1-NVIDIA [[29]](#ref-29)](images/gds-paths.png){#fig-io-gds .lightbox}

如果能提前告诉设备最后要写入哪段显存，就有机会省去这趟往返。NVIDIA GPUDirect Storage（GDS）[[29]](#ref-29) 让兼容设备直接以 GPU 内存为 DMA 端点。中间的绿色箭头对应[本地 P2P 读取](https://images.openai.com/static-rsc-4/Cwrbgo7F-XG55mB-Lw_jCwim_idQZ1XL615QrS0bthAfvBHHbXFYozmH7wIOLwDi1-l1D66ZasvVhI71p37riv6K31b0qtqXOj6uLKyMn_kG3zG79ehPSTSJOqImJxdEsbr5Da81VcJsEhN-lCsePHMhmDiGvBNZGbMSHqZD7_A?purpose=inline) [[30]](#ref-30)，NVMe 控制器经 PCIe 交换芯片把数据送进显存。右侧的远端读取则由计算节点的网卡完成最后一段传输。CPU 仍然负责打开文件、注册缓冲区和提交请求。

这也解释了为什么看到“支持 RDMA”还不够。3FS 服务端可以直接向客户端注册的缓冲区写数据，这段缓冲区仍可能在 host DRAM 里。GPUDirect RDMA 使网卡具备访问 GPU 内存的能力，文件系统和客户端还要把这次文件读取对应到正确的 GPU 缓冲区。

同一块网卡给两张 GPU 送数据，速度可能差很多。@fig-io-routing (a) 中，网卡与目标 GPU 0 共用一颗 PCIe 交换芯片，数据在芯片下面就能完成传输。换一种接法，网卡离 GPU 1 很近，去 GPU 0 却要跨越 PCIe 根端口。这时，多复制一次反而可能更快。

![(a) 同一 PCIe 交换芯片下的直接传输，(b) 通过邻近 GPU 和 NVLink 动态路由。依据 NVIDIA GDS Overview Guide 第 3.1.6 节 [[31]](#ref-31)](images/gds-routing.png){#fig-io-routing .lightbox}

在 @fig-io-routing (b) 中，cuFile 先让网卡把数据写到 GPU 1 的中转缓冲区，再经 NVLink 复制到 GPU 0。GDS 动态路由（Dynamic Routing）用这两段较快的传输替代一次代价高的跨根端口传输。收益取决于能省下多少跨端口时间，还要扣掉额外复制的开销。如果梯度同步也在占用 NVLink，训练时的收益就可能小于单独测试读取时的收益。

GDS v1.20 指南 [[31]](#ref-31) 中，网络文件系统的 `properties.rdma_dynamic_routing` 默认关闭。启用后，cuFile 根据挂载点、可用网卡和 GPU 拓扑选路。目标 GPU 已有高效路径时，无需中转。

本地盘也有类似的判断陷阱。@fig-io-rubin-pcie 中能找到从 SSD 到 GPU 的物理路径，但软件看到的是四盘组成的 RAID 0 卷。v1.20 发布说明 [[32]](#ref-32) 列出的限制是 NVMe P2PDMA 模式不支持 RAID 0 和多路径 NVMe。仅凭这张硬件图，无法断定缓存卷能用上这种模式。

要确认实际路径，可以先用 `nvidia-smi topo -m` 和 `gdscheck -p` 查看设备拓扑与驱动支持。再核对挂载点、缓冲区注册和请求对齐方式。即使应用调用了 cuFile [[33]](#ref-33)，请求仍可能在兼容模式下经 POSIX I/O 完成。

在同一挂载点用 `gdsio` 做一次对照。固定文件范围、请求大小和线程数，分别走 host 中转和 GDS，记录 `gds_stats` 的兼容路径计数，再对齐网卡收包量、host 内存流量和 GPU 接收字节。若交付给 GPU 的数据量相同，host 内存流量明显下降，总用时却几乎不变，该怎样解释？

### 存储带宽瓶颈与工程优化 {#端到端硬件数据通路与带宽瓶颈}

假如远端每秒只能送来 24 GB，而原来的中转路径已经接得住，省掉中转就只能释放内存带宽，装载时间仍由远端决定。对连续的大块读取，把存储控制器、两端网卡、交换网络、PCIe 和 GPU 入口都换算成同一方向、同一时间段内能向这组读者交付的有效带宽，流水线的理想供给上限为

$$
B_{\mathrm{IO}}=\min(B_1,B_2,\ldots,B_n).
$$

这里最容易高估的是共享资源。一张网卡服务八张 GPU，分给单卡的带宽只占一部分。若经 host 中转，也要扣除同一份数据先写后读的代价。

应用每次只提交几 KB，设备可能花大半时间等下一条请求。@fig-io-gds-size 给出了 NVIDIA 在两张网卡上测得的结果。沿横轴从左向右，请求逐渐增大。对照左轴，蓝柱是经 host 中转的读带宽，红柱是 GDS 读带宽。到 256 KB 时，两柱几乎等高。到 8 MB（横轴 8192）时，红柱已是蓝柱的约 1.5 倍。

![两张网卡下请求大小与 GPU 读取带宽的关系，Figure 2-NVIDIA [[29]](#ref-29)](images/gds-size.png){#fig-io-gds-size .lightbox width=85%}

再看右轴，黄色曲线表示吞吐比，青色虚线标出两条路径吞吐相等的位置。左端的黄色曲线虽然高于虚线，两根柱子却都很矮，说明相对增益并不意味着链路已经用满。绿色曲线另示 CPU 利用率的相对变化。

小请求时，合并相邻读取或增加在途请求，能让设备在等待一条请求完成时继续处理别的请求。曲线进入平台期后，再加并发可能只是拉长排队时间。

因此，要估计搬运 $D$ 字节需要多久，应选用相同请求大小、并发度和缓存条件下测得的有效带宽 $B_{\mathrm{eff}}$。

$$
T_{\mathrm{IO}}\approx\frac{D}{B_{\mathrm{eff}}}.
$$

**实验一　不同 I/O 路径下的模型装载。** 八张 GPU 均分 500 GB 权重。假设显存足够，本地缓存和远端存储可以同时读。把更多权重留在更快的本地盘上，装载时间会一直缩短吗？

<iframe src="labs/node.html" title="实验一　单节点权重装载与 I/O 路径" width="100%" height="1250" style="border:0"></iframe>

[独立打开单节点装载实验](labs/node.html)

先看远端独立读取。默认远端每秒能送来 24 GB，搬完 500 GB 至少需要 20.83 秒。本地盘每秒能读 40 GB。把命中率调到 25%，本地分走 125 GB，远端仍然最后完成，用时降到约 15.63 秒。

继续调到 62.5%，两路恰好同时完成，共享的 64 GB/s 入口也刚好用满。再往右调，远端先空闲下来，GPU 却还在等本地盘。曲线在这里掉头，是因为实验规定命中的字节都要从本地读，远端不能帮忙分担。

把共享入口降到 24 GB/s，情况又变了。无论数据从哪里来，都要经过这个入口。预热仍然能节省远端流量，却无法满足实验中每卡 4 GB/s 的目标。这个数取自一类高分辨率视觉训练需求 [[34]](#ref-34)，用在具体作业上时，应根据每步要读的字节数和允许的预取时间重新估算。

## AI 存储集群的规模化扩展

单机装载由最后完成的那一路决定。扩大到整个集群，最晚交付的那一份数据，却很容易淹没在所有节点的吞吐总和里。

### 真实集群与存储资源配比 {#并发-io-与存储带宽扩展}

扩容时，按容量配足了盘，未必也配足了带宽。把 Fire-Flyer 2 技术报告 [[5]](#ref-5) 与 3FS 论文 [[1]](#ref-1) 的两套配置按单台服务器对齐，就能看出差别。

| 硬件 | Fire-Flyer 2，180 台 | 3FS 新论文，240 台 |
|---|---|---|
| CPU | 64 核 AMD EPYC 7742 | 96 核 AMD EPYC 9A85 |
| DRAM | 512 GB DDR4 | 12 × 96 GB DDR5，合计 1,152 GB |
| NVMe SSD | 16 × 15.36 TB，PCIe 4.0 ×4 | 20 × 30.72 TB，PCIe 5.0 ×4 |
| RDMA 网卡 | 2 × 200 Gb/s ConnectX-6，InfiniBand | 2 × 400 Gb/s ConnectX-7，RoCE |
| 单台原始容量 | 245.76 TB | 614.4 TB |
| 单台单向端口总线速 | 50 GB/s | 100 GB/s |

单台原始容量增至 2.5 倍，网络出口只增至 2 倍。即便一直按端口线速向外传，读遍新机器上的数据也要多花四分之一的时间。容量还要给数据保护留出空间。240 台机器共有约 147.5 PB 原始容量，采用双副本后，论文报告的可用容量约为 64 PiB（约 72.06 PB）。

**压力测试看的是请求足够多时能读多快。** Fire-Flyer 2 的 2,880 块盘通过 360 张网卡对外服务，单向理论出口合计 9 TB/s，报告记录的聚合读取达到 8 TB/s。@fig-io-stress 是 3FS `main` 仓库 [[35]](#ref-35) 公布的另一轮测试。500 多台客户端同时发起大块读取，后台还有训练作业在跑。图中纵轴沿用 TiB/s。

![大块并发读取期间的聚合吞吐时间序列-DeepSeek [[35]](#ref-35)，© 2025 DeepSeek，[MIT 许可](images/3fs-LICENSE.txt)](images/3fs-stress.jpg){#fig-io-stress .lightbox}

从 07:30 到 07:40，读带宽在起初的爬升后大多保持在 6.6 TiB/s（约 7.26 TB/s）以上。深蓝线有几次陡降，但左轴从 6.0 起画，最深的谷底仍有约 6.3 TiB/s，随后带宽很快回升。把压测值与开篇 @fig-io-production 的峰值相比，后者反映作业实际发出的负载，不能用它判断集群的饱和带宽。

推理时，许多请求可能共用一段前缀。若缓存块分散在多块 SSD 上，一块盘失效就可能让许多请求同时读不全自己的前缀，迫使 GPU 重算。即使缓存丢了不影响结果的正确性，也值得为它留校验片。DeepSeek 用 300 台相同配置的服务器保存约 100 PiB（约 112.6 PB）的 KV Cache，其中 DeepSeek-V4 的缓存采用 10+2 纠删码。

@fig-io-kv-prod 上半幅记录这套 300 节点推理集群一天的流量。蓝线对应的**平均聚合读带宽为 6.3 TiB/s（约 6.93 TB/s），峰值为 10.8 TiB/s（约 11.87 TB/s）**。橙色写曲线贴近底部，全天平均仍达 530 GiB/s，峰值为 858 GiB/s，折合约 569 和 921 GB/s。这里的 GB/s 与网卡线速均按十进制换算。

![专用推理存储集群一天内的读写带宽和延迟分位数，论文 Figure 7-DeepSeek [[1]](#ref-1)](images/3fs-kv.png){#fig-io-kv-prod .lightbox width=85%}

把视线沿 16:00 的竖线移到下半幅。浅蓝色的读延迟中位数（P50）在十几毫秒，深蓝色的 P99 却超过了 100 ms。这里一次读取要等一条推理请求所需的缓存块全部到齐才算完成。全天读延迟中位数为 14.7 ms，但对最慢的那部分请求，按中位数安排预取就很可能来不及。

[7.6 的 DeepInfer 通路](../06-KVStorage/section.qmd#fig-deepinfer)把这段读取放回请求时间线。路由前要匹配前缀，读回的块还要逐层进入 HBM。只有未被其他工作覆盖的等待才会推迟首字。

反过来，单盘变慢也未必能从客户端察觉。3FS 论文 [[1]](#ref-1) 记录了一次约 108 分钟的单盘恢复。替换盘一边响应前台读写，一边接收恢复数据，I/O 延迟从约 2 ms 增至 4 ms，四个受观测客户端的带宽和延迟却基本稳定。前面讨论的副本布局在这里起了作用。一个文件分布在数十到数百条链上，只有少量请求会碰到正在恢复的盘。

### 并发 I/O 与 GPU 利用率 {#存储瓶颈与-gpu-利用率}

少量慢请求能否拖住整组 GPU，要看它们有没有赶上计算进度。训练进程一边计算当前批次，一边预取下一批。只要数据在本轮计算结束前到齐，慢一点也无妨。若下一步需要所有 Rank 同步，最后一个没拿到数据的 Rank 就决定了大家还要等多久。

**实验二　存储集群扩展与访问热点。** 先把存储节点数翻倍，观察图 A 的总带宽和图 B 的需求满足率。再保持硬件不变，只改变图 C 中一个 Rank 的延迟。两次调整中，哪一次能让 GPU 更早开始下一轮计算？

图 B 沿用每卡 4 GB/s 的示例目标。DDN 档用手册标称的顺序读上限，3FS 档只用两张网卡的单向总线速。生产实测值单独列出，不参与曲线计算。

<iframe src="labs/cluster.html" title="实验二　分布式存储扩展、带宽满足率与 Rank 等待" width="100%" height="1500" style="border:0"></iframe>

[独立打开存储集群扩展实验](labs/cluster.html)

默认 32 台教学节点已经能用满 800 GB/s 的网络，增加到 64 台，图 A 的蓝线继续上升，绿线却保持水平。把网络放宽到 4,096 GB/s，再让 10% 的读取固定落到同一台机器，其余均摊。这时从 32 台扩到 64 台，供给也只从约 312 增至 351 GB/s。新节点能分走均摊的部分，分不走那固定的 10%。要继续提速，得让更多节点也能读到热门分片。

重置后看图 C。八个 Rank 中有七个在 44 ms 内读完，只有 Rank 5 用了 100 ms。本轮计算持续 80 ms，前七个 Rank 即使再快一倍，也消不掉最后的 20 ms 等待。展开“高级参数”，把 Rank 5 的额外延迟调到零，最慢的 Rank 在 44 ms 就能完成。集群带宽没变，等待却消失了。

实验只画出了数据就绪对计算起点的影响。绿色时间段里，GPU 内部的执行单元有多忙，还需要用计算侧的性能计数器来判断。

真实作业还有解码和组批。可以用 MLPerf Storage 的 Training 测试 [[36]](#ref-36) 先测存储到客户端 DRAM 的供给能力。它用计算时间模拟加速器，Unet3D 偏重大块读取，RetinaNet 更容易暴露小文件打开和请求率的限制。再回到训练现场，把最后一笔读取完成、解码组批结束、首个依赖算子启动这三个时刻放在一起。假如视频早就读完，GPU 等的却是最后几帧解码，继续扩盘就无济于事。

[实验计算模型](labs/model.js) · [交互与曲线](labs/view.js) · [独立校验](labs/verify.py) · [公式、复算与 GDS 对照步骤](labs/README.md)

## 总结与思考

开篇两个作业碰巧同时读写，只给出了一个排查的时间窗口。先找到最后一个就绪的 Rank，看它等的是读盘、传输还是解码。若样本和检查点落在同一块盘上，写入尖峰过后这块盘的读延迟又恢复正常，可以只改一个条件，让该 Rank 在下一次保存期间从另一块盘上的副本读取。观察原盘仍在忙着写入时，样本能否赶在本轮计算结束前到达。即使集群总吞吐没有提高，只要这段等待消失了，训练就能更早进入下一步。

同一条通路，换了数据，截止时间也会变。[训练样本](../04-TrainingStorage/section.qmd)要在上一批算完前就绪，[权重分片](../05-ExpertStorage/section.qmd)要在副本接流量前对齐版本，[历史 KV](../06-KVStorage/section.qmd)则要赶上使用它的那一层。

## 参考与引用

1. []{#ref-1}**技术论文** DeepSeek，[Deployed System: 3FS: A High-Bandwidth Distributed File System for AI Infrastructure](https://github.com/deepseek-ai/3FS/blob/20e7166e210ee281e4a9994f148545c1e6a21006/docs/3fs_paper.pdf)，3FS vnext，20e7166
2. []{#ref-2}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html)，2025
3. []{#ref-3}**硬件手册** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)，NVIDIA DGX VR NVL72 User Guide
4. []{#ref-4}**用户手册** NVIDIA，[Storage](https://docs.nvidia.com/dgx/dgxvr-user-guide/storage.html)，NVIDIA DGX VR NVL72 User Guide
5. []{#ref-5}**论文** Wei An 等，[Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning](https://arxiv.org/pdf/2408.14158v1)，2024，arXiv:2408.14158v1
6. []{#ref-6}**技术文章** Hiral Jasani 等，[Scaling Data Processing for Agentic Workloads with NVIDIA Reference Architecture](https://developer.nvidia.com/blog/scaling-data-processing-for-agentic-workloads-with-nvidia-reference-architecture/)，NVIDIA，2026
7. []{#ref-7}**产品资料** 华为，[OceanStor A800 - Next-Gen High-Performance Distributed File Storage](https://e.huawei.com/en/products/storage/ai-storage/oceanstor-a800)
8. []{#ref-8}**技术报道** Joseph F. Kovar，[The 21 Hottest Products At Nvidia GTC 2024](https://www.crn.com/news/components-peripherals/2024/nvidia-gtc-2024-21-of-the-hottest-products-from-partners)，CRN，2024
9. []{#ref-9}**产品手册** VAST Data，[DBox DF-3015/DF-3060 Ceres Datasheet](https://docs.vastdata.com/reference/docs/dbox-df-3015df-3060-ceres-datasheet)
10. []{#ref-10}**白皮书** 华为，[OceanStor A800 V700R001C10 产品技术白皮书](https://e.huawei.com/cn/documents/products/storage/cb2b54f7f1824083984c5461b2b86b03)，第 2 章，2025
11. []{#ref-11}**产品资料** 华为，[OceanStor A800 新一代高性能 AI 存储](https://e.huawei.com/marketingcloud/pep/asset/20000001/Material/622634117547430898b2bd9444ea6d85/M3T1A590N1184511404857528593/%E5%8D%8E%E4%B8%BAOceanStor%20A800%20%E5%AD%98%E5%82%A8%E5%BD%A9%E9%A1%B5.pdf)，2025
12. []{#ref-12}**产品手册** DDN，[DDN A3I® Storage Platforms](https://www.ddn.com/wp-content/uploads/2024/09/ddn-a3i-data-sheet-2024-rebrand-v4-1.pdf)，2022
13. []{#ref-13}**参考架构** DDN，[DDN A3I Solutions for NVIDIA Cloud Partners](https://www.ddn.com/wp-content/uploads/2024/08/FINAL-DDN-NCP-RA-20240626-A3I-X2-Turbo-WITH-NCP-1.1-GA-1.pdf)，第 3.2–3.3 节，2024
14. []{#ref-14}**技术文章** Jeff Denworth，[Building The Storage Ecosystem For Hyperscale](https://www.vastdata.com/blog/ceres-storage-platform-concept)，VAST Data，2022
15. []{#ref-15}**白皮书** VAST Data，[The VAST AI Operating System White Paper](https://www.vastdata.com/whitepaper)
16. []{#ref-16}**发布资料** NVIDIA，[NVIDIA Launches BlueField-4 STX Storage Architecture With Broad Industry Adoption](https://nvidianews.nvidia.com/news/nvidia-launches-bluefield-4-stx-storage-architecture-with-broad-industry-adoption)，2026
17. []{#ref-17}**产品资料** NVIDIA，[NVIDIA CMX Context Memory Storage Platform](https://www.nvidia.com/en-us/data-center/ai-storage/cmx/)
18. []{#ref-18}**产品资料** NVIDIA，[Foundation for AI-Native Data Platforms | NVIDIA STX](https://www.nvidia.com/en-us/data-center/ai-storage/stx/)
19. []{#ref-19}**技术文章** Ronil Prasad，[Scaling Agentic AI Factories Through Extreme Co-Design with NVIDIA BlueField](https://developer.nvidia.com/blog/scaling-agentic-ai-factories-through-extreme-co-design-with-nvidia-bluefield/)，NVIDIA，2026
20. []{#ref-20}**设计文档** DeepSeek，[Design Notes](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md)，e23f2af
21. []{#ref-21}**部署文档** DeepSeek，[How to generate chain tables](https://github.com/deepseek-ai/3FS/blob/20e7166e210ee281e4a9994f148545c1e6a21006/deploy/data_placement/README.md)，3FS vnext，20e7166
22. []{#ref-22}**开源项目** DeepSeek，[Fire-Flyer File System (3FS)](https://github.com/deepseek-ai/3FS/blob/20e7166e210ee281e4a9994f148545c1e6a21006/README.md)，vnext，20e7166
23. []{#ref-23}**接口文档** DeepSeek，[kvcache-lib](https://github.com/deepseek-ai/3FS/blob/20e7166e210ee281e4a9994f148545c1e6a21006/src/client/kvcache/lib/README.md)，3FS vnext，20e7166
24. []{#ref-24}**工程指南** NVIDIA，[GPUDirect Storage Installation and Troubleshooting Guide](https://docs.nvidia.com/gpudirect-storage/pdf/troubleshooting-guide.pdf)，v1.20
25. []{#ref-25}**产品资料** VAST Data，[Supermicro & VAST Data Platform - Accelerate AI Pipelines](https://www.vastdata.com/technology/supermicro)
26. []{#ref-26}**架构文档** DAOS，[Architecture](https://docs.daos.io/latest/overview/architecture/)，v2.8
27. []{#ref-27}**技术文章** Moshe Anschel 等，[Introducing NVIDIA BlueField-4-Powered CMX Context Memory Storage Platform for the Next Frontier of AI](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/)，NVIDIA，2026
28. []{#ref-28}**技术报道** Chris Mellor，[Nvidia and its partners' KV Cache extenders](https://www.blocksandfiles.com/ai-ml/2026/03/30/nvidia-and-its-partners-kv-cache-extenders/5209284)，Blocks & Files，2026
29. []{#ref-29}**技术概述** NVIDIA，[Accelerating GPU-Storage Communication with NVIDIA Magnum IO GPUDirect Storage](https://developer.download.nvidia.com/public-files/magnum-io/accelerating-gpu-storage-communication-with-nvidia-magnum-io-gpudirect-storage-technical-overview.pdf)，2021
30. []{#ref-30}**技术报道** Carol Sliwa，[Nvidia finalizes GPUDirect Storage 1.0 to accelerate AI, HPC](https://www.techtarget.com/searchstorage/news/252503292/Nvidia-finalizes-GPUDirect-Storage-10-to-accelerate-AI-HPC)，TechTarget，2021
31. []{#ref-31}**工程指南** NVIDIA，[GPUDirect Storage Overview Guide](https://docs.nvidia.com/gpudirect-storage/pdf/overview-guide.pdf)，v1.20，第 3.1.6 节
32. []{#ref-32}**发布说明** NVIDIA，[GPUDirect Storage Release Notes](https://docs.nvidia.com/gpudirect-storage/pdf/release-notes.pdf)，v1.20，Known Limitations
33. []{#ref-33}**工程指南** NVIDIA，[Best Practices Guide](https://docs.nvidia.com/gpudirect-storage/pdf/best-practices-guide.pdf)，v1.20
34. []{#ref-34}**设计指南** NVIDIA，[Storage Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/storage-architecture.html)，2025
35. []{#ref-35}**开源项目** DeepSeek，[Fire-Flyer File System](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/README.md)，e23f2af
36. []{#ref-36}**基准测试** MLCommons，[Benchmark MLPerf Storage | MLCommons V3.0 Results](https://mlcommons.org/benchmarks/storage/)
37. []{#ref-37}**术语说明** SNIA，[Centralized vs. Distributed Storage](https://www.snia.org/sites/default/files/ESF/Centralized-vs-Distributed-Storage-Final.pdf#page=11)，第 11 页，DAS、SAN 与 NAS。
38. []{#ref-38}**接口说明** NVM Express，[NVMe Namespaces](https://nvmexpress.org/resource/nvme-namespaces/)，命名空间与逻辑块。
39. []{#ref-39}**对象接口** Amazon S3，[GetObject](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)，Key 与 Range。
