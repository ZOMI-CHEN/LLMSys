<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.4 Scale-Up 互联原理

混合专家模型（MoE）的一层刚刚完成路由。芯片 A 上的一个 token 选中了芯片 B 上的专家。隐藏维度为 6144，激活值用 BF16 存储，送过去的是一行 $6144\times 2=12{,}288$ B 的数据。若独占 256 GB/s 的单向有效带宽，送完这 12 KB 只需 48 ns。芯片 B 能在 48 ns 后启动专家计算吗？

先看 A 手上有什么。它知道专家编号，却还需要知道这一行该写进 B 的哪一块缓冲区。即使地址已经算好，A 也可能在等发送队列腾出位置。数据离开 A 之后，还要和其他芯片发往 B 的数据争用同一个出口。最后，B 必须有办法确认自己看到的是这一轮的完整输入。**48 ns 只计了数据占用一条链路的时间。**

这 12 KB 从哪里离开 A？沿 @fig-scale-up 的蓝色虚线，先找到机柜里的计算托盘 0，再放大托盘上的 GPU A。假设这一行已写入本地显存，计算单元通过片上网络（NoC）访问内存控制器，读出高带宽内存（HBM）里的这一行。发往 B 时，数据经 NoC 进入紫色的端点控制器，再由物理层（PHY）送上芯片间链路（C2C）。

![从机柜级超节点放大到托盘和芯片。蓝色虚线标出放大范围，实线表示硬件连接。中排四颗 GPU 各自接入上排的交换托盘，右上只画出一个托盘的出域路径](images/scale-up.png){#fig-scale-up width=100%}

本节容量按 $1\,\mathrm{KB}=2^{10}$ B、$1\,\mathrm{MB}=2^{20}$ B、$1\,\mathrm{GB}=2^{30}$ B 换算，带宽按 $1\,\mathrm{GB/s}=10^9$ B/s 计算。除特别说明外，链路、端口和切面都只计一个方向。

## Scale-Up 紧耦合计算域

把矩阵切成八份很容易，难的是让八颗芯片在执行下一次矩阵乘时，都能及时拿到各自需要的数据。分片放在哪里、谁来搬运、多久要等一次其他芯片，决定了哪些设备值得组织在同一个紧耦合计算域里。

### 从单芯片到多芯片计算域

回到[第五章的 GPU 宏架构](../../05-Chips/05-GPUMacroArch/section.qmd)。一个计算簇产生部分和，可以先留在寄存器或片上 SRAM 中，再经 NoC 送往共享缓存或 HBM。当一个线性层的输出要交给另一颗芯片时，这条数据通路多了一个物理边界。另一端有自己的地址转换、缓存和内存控制器，也有自己的任务队列。

先看 @fig-domain 上排。左边的基板照片 [[1]](#ref-1) 中，八组散热器下各装有一个 MI300X 加速模组（OAM）。按 AMD 的节点设计 [[2]](#ref-2)，模组之间通过基板直接互联。右边的 HGX H100 [[3]](#ref-3) 同样装了八颗 GPU，GPU 之间由板上的四颗 NVSwitch 提供交换通路，可并行使用多条路径。只数散热器，分不清这两种布线。

![八卡直连、八卡交换与机柜级互联。上排为 MI300X 基板实物和 HGX H100 产品图，下排为 DGX GB200 机柜正面及两种托盘俯视图。ServeTheHome [[1]](#ref-1)、NVIDIA [[3]](#ref-3) [[4]](#ref-4)](images/domain.png){#fig-domain width=100%}

放大[机柜与托盘组图](images/domain.png)，看左下方四个机柜中的一个。上方 10 个计算托盘、下方 8 个计算托盘，每个装 4 颗 GPU。夹在中间的 9 个交换托盘通过背部铜缆连接这 72 颗 GPU。对照右侧俯视图 [[4]](#ref-4)，计算托盘上的 GPU 和交换托盘上的 NVLink Switch 分别承担计算与转发。

**Scale-Up 的边界在哪里？** 看哪些芯片能通过域内互联频繁交换中间结果、协作完成同一层。在 GB200 NVL72 的 72×1 配置下 [[5]](#ref-5)，两颗 GPU 可以跨托盘留在同一计算域。多个域再通过网卡（NIC）组成 Scale-Out 网络，承担跨域的梯度同步、流水段传输或请求分派。

### Scale-Up 与 Scale-Out 的体系结构差异

沿用 [6.3 节](../03-PCIeCXL/section.qmd) 的 55 GB/s 有效带宽假设，单份 64 MB 激活可以在约 1.22 ms 内送完。若同一出口要接收七份这样的激活，单是数据就要占用约 8.54 ms。即使给每个发送方都配一条独立的 PCIe 链路，只要最后仍汇入同一个 55 GB/s 的端口，接收时间就无法缩短到单份所需的 1.22 ms。另一种限制出现在小消息上。每层都要提交一次通信、等待一次通知，固定开销重复几十次，增加线速能省下的时间已经很少。

在 NVIDIA DGX H100 上，GPU 0 要把一行激活送给 GPU 7，需要占用机箱背面的网络接口吗？把硬件指南 [[6]](#ref-6) 中的托盘和后面板放在一起看。@fig-h100-tray 上图中，八颗 GPU 在托盘中央排成两列，左侧另有四颗 NVSwitch。下图后面板中央有四个 OSFP 接口，每个接出两个 400 Gb/s 的计算网络端口。

![DGX H100/H200 的 GPU 托盘和后面板。上图左侧是域内交换芯片，下图中央是跨节点的计算网络接口。NVIDIA [[6]](#ref-6)](images/dgx-h100-tray.png){#fig-h100-tray width=90%}

在 @fig-planes 中找到最左侧的 GPU 0 和最右侧的 GPU 7。沿两者下方的彩色线束，都能走到四颗绿色的 NVSwitch。只要两端在同一个可通信的域中，GPU 0 经其中一颗交换芯片就能到达 GPU 7，无须绕到 CPU 或机箱外。若目的 GPU 在另一台服务器里，就要向上追到橙色的 ConnectX-7 网络模块。按该机型[硬件指南表 6](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#network-modules)的默认映射，GPU 0 对应 OSFP4P2，GPU 7 对应 OSFP1P1。排查跨机流量时，用这个映射才能找到应读的端口计数器。

![DGX H100/H200 官方系统拓扑。下方是 NVLink 交换网络，上方橙色模块连接计算网络，顶部蓝色网卡服务于存储和带内管理。NVIDIA [[6]](#ref-6)](images/dgx-h100-topology.png){#fig-planes width=100%}

这三条路径可以同时工作。假设一组 GPU 一边通过后端网卡同步梯度，一边在本地做 TP 归约。分开的网络能减少线上竞争，两个操作仍可能同时向同一颗 GPU 的 HBM 读数据。分析干扰时，应把通路一直追到共同的内存控制器。

从软件接口看，域内常见的路径是计算核心直接发出细粒度访存，或者拷贝引擎批量发起对等搬运。跨域常见的路径是通信库组织消息或远程直接内存访问（RDMA），网卡处理工作请求、数据传输和完成通知。RDMA 也可以单边读写，支持设备发起的实现还能缩短控制路径。PCIe 在具备合适路由和带宽的环境里同样能承担域内通信。

放进同一机箱的两张卡也可能受地址隔离限制，只能经缓冲区中转。判断一次通信会走哪条路径，先确认**谁能访问这段内存、谁发起搬运、谁在等结果**。

## 跨芯片内存访问与数据通路

回到开头的 12 KB。A 怎样找到 B 的接收槽？写完一行后，B 又凭什么知道这行数据可以用了？

### 地址映射与远端内存访问

假设 B 在自己的 HBM 上分配了一片接收区，运行时把这片内存的访问权授予 A，并在 A 的地址空间建立映射。若接收区在 A 看到的起始地址为 $v_A$，每槽 12 KB，槽号从 0 开始，那么第 7 槽的首地址为 $v_A+86{,}016$。映射把这段地址指向 B 管理的存储。B 上的消费者完全可以用另一个虚拟地址 $v_B+86{,}016$ 访问同一行。

这里有四个独立的问题。**统一虚拟寻址**确定指针怎样解释。**访问权限**决定 A 能否读写这段映射。**物理放置**决定由哪一侧提供数据。**缓存一致性**决定缓存中已有的副本如何参与这次更新。以 CUDA 的对等访问接口 [[7]](#ref-7) 为例，程序会先用 `cudaDeviceCanAccessPeer` 查询指定方向的能力，再在访问方上下文启用 `cudaDeviceEnablePeerAccess`。反向访问要另行确认，远端原子能力也要按设备对查询。

A 可以先读 B 的队列状态，再把一行输入写给 B。等专家算完，A 还可以从 B 读回一行结果。写入和读回的请求方向相同，12 KB 载荷走的方向却相反。把 @fig-scale-up 中的 GPU A 和 B 并排展开，就得到 @fig-path。沿蓝线追踪 A 的读请求，再沿绿线跟踪 B 发回的数据。

![A 访问 B 的 HBM。蓝线传读请求或带数据的写请求，绿线传读数据或协议规定的写响应（图中星号）。橙色虚线表示本例中响应通道的逐跳链路信用反馈](images/path.png){#fig-path width=100%}

**请求从 A 出发。** 内存管理单元（MMU）解析映射和权限。访问本地 HBM 时，请求从 NoC 去本地内存控制器。目标在 B 时，A 的端点控制器为读请求保留跟踪槽和标识（Tag），记下结果要交给谁，再经 PHY 和串并转换器（SerDes）发给交换芯片。

**数据从 B 返回。** 交换芯片选择通往 B 的出口。B 的控制器核对访问范围，经 NoC 把请求交给内存控制器。假设缓存未命中，数据从 B 的 HBM 读出，沿绿线回到 A。A 按 Tag 收齐数据、交付结果后回收读槽。B 的计算核心无须为这次读启动接收 Kernel。

**信用何时返回？** 本例采用逐跳链路流控。交换芯片腾出接收空间就能给 B 返还信用，此时数据可能还没到 A，A 的读槽仍被占用。A 则在自己的接收缓冲腾出空间后给交换芯片返还信用。其他协议也可以在事务层管理信用，判断一次信用更新意味着什么，要先看它对应哪一处缓冲。

第一次建立映射的耗时和稳态访问的耗时应分开测。若把申请内存、建立对等关系、首次缺页都放进一次 12 KB 的计时区间，得到的是首次使用成本。循环复用映射并预热后，才适合考察远端读本身的时延。

### Load/Store、Atomic 与 DMA

读队列状态时，A 发出的请求可能很短，真正的数据占用 B 到 A 的方向。写入 token 时，主要负载随写请求从 A 流向 B。@fig-operations 中读响应携带原来的 Tag 7。写操作的虚线表示有些接口会返回写响应，另一些接口允许先提交写入，后续再通过规定的同步机制确认进度。

![远端读、写、原子加与 DMA 批量写。时间向下，蓝色向右发送请求，绿色向左返回响应，紫色标出本地事件](images/operations.png){#fig-operations width=89%}

假设有两颗芯片都想取得下一处空槽。各自读一次尾指针再各自加一，可能拿到相同的槽号。若 B 支持相应宽度、对齐和作用域的远端原子加，双方可向同一计数器发出 Fetch-add。初值为 7 时，两个请求分别拿到 7 和 8，先后次序由原子操作的序列化顺序决定。计数器只解决了编号互斥，环形队列还要核对容量和代次，防止覆盖尚未消费的槽。所有发送方争抢同一个计数器还会形成串行瓶颈，批量预留一段编号可以减少原子操作次数。

取得槽位后，A 可以用普通 Store 直接写入计算产生的片段，也可以把源地址、目标地址和长度交给直接内存访问引擎（DMA）。后者按描述符读取源数据，产生一串读写事务，完成后在本地队列或执行流中报告进度。若改由 B 主动拉取，批量搬运仍由 DMA 执行，跨芯片事务却变成了读请求和读响应。

对等访问（P2P）描述**哪两个端点直接交换**，DMA 描述**谁组织搬运**，Load、Store 和 Atomic 描述**目标位置发生什么操作**。再往上一层，消息传递接口还描述应交付给哪个通信参与者（Rank）、写进哪块接收缓冲区、何时可以复用发送区。一次逻辑 Send 完全可能在底层用 P2P 写和一次通知实现。

### 内存序、一致性与同步

A 已经独占第 7 槽。它把整行写完，接着把 `ready[7]` 改为本轮的序号。B 若先观察到新序号，随后读到的却是上一轮的最后半行，专家计算仍然会出错。左侧的风险来自两个地址之间缺少顺序约束，即便标志位本身的更新是原子的，也不能据此推断其他地址已经可见。

在 @fig-publish 左侧，红线先到达消费者的观察点。这里画的是允许观察到的先后，具体原因可能是不同队列的推进速度、写合并，或消费侧提前取数。右侧的 Publish 代表一组由编程接口保证的动作。生产者把载荷排在发布之前，消费者确认这一轮通知后再使用载荷。

![同一接收槽的两种观察顺序。蓝线代表数据，红色或绿色箭头代表通知](images/publish.png){#fig-publish width=96%}

内存序（Memory Ordering）描述操作之间的先后约束，内存一致性模型（Memory Consistency Model）规定多个执行主体可以观察到哪些结果。缓存一致性（Cache Coherence）处理同一位置的多个缓存副本。原子性（Atomicity）约束一个操作能否被拆开观察。至于完成（Completion），必须说出在哪一个接口完成。源缓冲区可以改写、目标控制器已经接收、目标线程可以读到新值，可能对应三个时刻。

若存储系统支持覆盖两端的原子作用域，并且载荷写入受同一内存模型约束，可以由生产者执行 Release 发布，消费者用 Acquire 读到相应值后再取数据。若载荷由独立 DMA 引擎写入，发起线程还要先建立 DMA 与发布之间的依赖。仅在 CPU 上执行一道 Fence，无法替另一颗设备的独立队列补齐这条依赖。

以 NVSHMEM 的内存序接口 [[8]](#ref-8) 为例，`nvshmem_fence` 为规定范围内发往同一目标的操作建立顺序，`nvshmem_quiet` 还要求相关操作完成。带信号的 Put [[9]](#ref-9) 能把一行数据与一次通知绑定。B 用完该槽后还要归还所有权，A 才能覆盖下一轮数据。**应用缓冲区的寿命与链路信用分开管理。**

::: {.callout-note collapse="true" title="带信号的 Put 如何发布一行数据"}

下面的设备端伪代码只展示一个生产者和一个消费者，假定对称内存、单写者和合法槽位已经就绪，dst 是按字节寻址的指针，epoch 从 1 开始且 ready 初值为 0。

```cpp
// A，发送本轮的完整一行
nvshmem_putmem_signal(dst + slot * row_bytes, src, row_bytes,
                      ready + slot, epoch, NVSHMEM_SIGNAL_SET, pe_b);

// B，等待与这一行关联的信号
nvshmem_signal_wait_until(ready + slot, NVSHMEM_CMP_EQ, epoch);
consume(dst + slot * row_bytes);
```

若 A 把前半行用普通 Put 发出，只有后半行用了带信号的 Put，通知本身只保证与它绑定的后半行已交付。若有多个线程协作生产或消费，必须再补齐线程之间的同步。CPU 和 GPU 发起的操作也各有适用范围。

:::

## 互联控制器与事务传输

对 A 的程序来说，写入一行只需要提供地址和长度。对互联控制器来说，这一行可能要分成几十笔事务。每一笔都要找到可用的请求槽、数据缓冲和物理出口。哪一项先耗尽，哪一项就会决定计算核心还要等多久。

### 事务、传输、链路与物理层

先做一次拆分。假设地址对齐，每笔写最多携带 256 B，12 KB 恰好拆成 48 笔。若传输数据的基本单元每次承载 64 B 载荷，一笔满长写就占用四个这样的单元。首尾不对齐、跨越禁止跨越的地址边界或只更新部分字节，都可能增加事务数或引入字节使能信息。

把 @fig-path 左侧紫色的端点控制器（Endpoint Controller）放大，就能沿 @fig-stack 左列跟踪 A 发出的读请求。控制器先检查地址窗口和权限，确定目标与操作类型。请求入队时，控制器为每笔读分配一个标识（Tag），在跟踪表中记下返回数据的去处、预期长度和已到达的片段。若每笔读 256 B，表里只有 16 个空槽，48 笔读就不能同时发出。

![A 的端点控制器。蓝线向下发送读请求，绿线向上交付响应。紫色虚线更新事务或重放状态，橙色虚线更新发送信用](images/stack.png){#fig-stack width=96%}

**事务跟踪。** 发出请求只会腾出发送队列的位置。右列收到响应后，控制器用 Tag 找回表项，按偏移重组数据，经响应队列交给本地消费者。即使第 3 笔先于第 2 笔返回，两笔数据也各有去处。只有收齐所需片段并按协议完成交付，才可回收相应的读槽。$Q$ 是 A 能跟踪的未完成读（Outstanding Read）笔数。中间的信用管理器控制 A 发送请求。估算读回带宽时，应看 @fig-path 右侧 B 发送响应的信用窗口 $W$，还要检查交换芯片到 A 的下一跳。

**传输和路由。** 分包器（Packetizer）将事务组织成分组（Packet），按目标选择出口。仲裁器在有下游信用的虚通道缓冲中挑选下一份数据。硬件内部常把分组进一步表示为流控单元（Flit）。一个分组可以占多个 Flit，一个控制 Flit 也可能装入多个短请求。若将连续地址的多笔写分散到多条路径，可以并行使用更多端口，但不同路径的排队时间不同。需要有序交付时，发起端必须限制分流，或者由接收端按序号、偏移等信息重组。

**链路和物理层。** 支持逐跳重放的端口把已发单元暂存在重放缓冲（Replay Buffer）中，按相邻端口的确认或重试请求释放或重发。若逻辑链路由多条 Lane 组成，发送侧把数据条带化，接收侧恢复时钟、补偿各 Lane 的到达偏差并重新对齐。这和上层选择多条独立路由的粒度不同。前者对上层仍可呈现为一条有序链路，后者可能需要显式的多路径调度。

同一颗芯片还会响应别人的读请求。@fig-channels 把 @fig-stack 的发送侧按事务类型展开。对照 UALink 白皮书[图 7，Transaction Layer Interfaces](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL_UPDATED.pdf#page=7) [[10]](#ref-10)，沿蓝色分支看，本地发起方（Originator）送出请求及附带数据。沿绿色分支看，本地完成方（Completer）送出读响应及数据，或写响应。事务层（TL）把两路消息打包成右侧的 64 B TL Flit。这里画到事务层为止。再往下，@fig-stack 底部的 CRC 与重放缓冲负责链路检错和重传，PHY 负责把数据送上线。

![UALink 的发送通道和反向信用更新。依白皮书图 7、规范图 5-7 与表 5-26 整理 [[10]](#ref-10) [[11]](#ref-11)](images/channels.png){#fig-channels width=92%}

图中的橙色路径把收到的流控字段（FC）送回发送侧。它更新的是下一笔能否发送，与某笔读的 Tag 是否完成无关。UALink 规范第 1.5 节 [[11]](#ref-11) 还明确说明，加速器间不提供用于硬件一致性的 Snoop 事务。远端读写成功也不能推出其他芯片缓存中的旧副本已经失效。

### 信用流控、拥塞与可靠传输

假设接收端只留了 8 个槽，双方约定每个槽容纳一个数据 Flit。初始化时接收端通告可用空间，发送端得到 8 个信用（Credit）。连续发出 3 个 Flit，发送计数减为 5，已经上路的 Flit 即使还没到，也占用了预留名额。接收端取走一个 Flit 后才可归还一个信用。返还消息在路上时，发送端仍只知道自己能再发 5 个。

在这个简化队列中，令 $C$ 为可用信用，$I$ 为在途或已占用的槽，$R$ 为已经释放但尚未传回的信用。每发一次，$C$ 减一而 $I$ 加一。每消费一次，$I$ 减一而 $R$ 加一。信用返回时，$R$ 才转回 $C$。只要双方对计量单位和初始化状态的理解相同，就有 $C+I+R=8$。

回到 @fig-channels 底部。UALink 规范[图 5-7，Flow Control Field Relation to Credit Channels](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink200_Specification_v1.0_Evaluation_Copy.pdf#page=126) 及下一页表 5-26 [[11]](#ref-11) 将流控字段分成请求命令、响应命令、请求数据和响应数据四类。写载荷占请求数据缓冲，读回的载荷占响应数据缓冲。一个数据信用预留 64 B，四类信用各自区分跨虚通道共享的额度和指定虚通道的额度。即便两种载荷大小相同，也不能把写数据的剩余额度拿来接收读响应。

假设一笔写需要一个请求槽和四个数据槽。即使请求额度还有十个，数据额度只剩三个，要求一次预留完整载荷的实现仍要等。若它排在唯一队列的头部，排在后面、只需一个请求槽的读也会被挡住。这叫队头阻塞（Head-of-Line Blocking）。把不同的流分配到独立的虚通道（Virtual Channel，VC），让仲裁器从可发送的队列选取下一笔，能使空闲资源得到利用。多个 VC 仍共享物理出口，出口持续满载时，增加队列不会增加线速。

把两端之间再加一颗交换芯片。B 消费过慢，交换机发往 B 的队列先失去信用，随后交换机自己的接收缓冲逐渐填满，连接 A 的端口也停止返还信用。这种沿数据反方向传播的停顿称为反压（Backpressure）。此时在 A 侧看到的发送停顿可能源自几跳以外的 B。定位时可以从目标侧的消费速率开始，依次核对出口占用、排队深度和上游无信用周期。

信用约束的是空间，系统还要保证至少有一类操作能够向前推进。设请求占满所有共享缓冲，释放这些缓冲又必须先收到响应，而响应也需要分配同一池中的空槽。每个发送方都遵守了信用规则，整个环路仍然无法前进。为响应保留独立资源、限制通道之间的等待次序或为自适应路由保留无环的逃逸路径，都是打破依赖环的办法。增加 VC 数量后，仍需逐条检查资源依赖是否成环。

链路错误还引入另一组等待。带有本地重放机制的链路可以为尚未确认的单元保留副本，接收侧发现序号缺口或 CRC 错误时请求重传。下一跳确认接收，意味着本跳可以按协议释放重放记录。此时目标内存可能还没有收到写入。对于 Fetch-add，若响应丢失，仅凭超时就把整笔事务重新发一次，计数器可能多加一次。重试边界必须与去重、错误报告和恢复机制配合。

### 互联带宽与访问时延建模

[6.2 节](../02-PhysicalLayer/section.qmd) 从符号率和 Lane 数得到线上速率。这里先把所有并行 Lane 的**单向**原始速率换成字节率 $B_{\mathrm{raw}}$。每一秒传出的比特中，先扣除物理编码与纠错冗余，再扣除协议头等非载荷字节，最后计入等待信用、争用和空闲造成的损失，得到

$$
B_{\mathrm{eff}}=B_{\mathrm{raw}}\,
\eta_{\mathrm{phy}}\,\eta_{\mathrm{protocol}}\,\eta_{\mathrm{util}}.
$$

各效率项的分母是上一步剩下的容量。若接口已经给出扣除编码后的速率，不能再扣一次。若每包承载 $s$ B 数据、另有 $h$ B 头部，连续满包时 $\eta_{\mathrm{protocol}}=s/(s+h)$。同一条 256 GB/s 原始链路，取物理效率 97%、头部 16 B，载荷从 256 B 降到 64 B，净上限就从 233.71 GB/s 降到 198.66 GB/s。

**一次远端读。** 以请求方发起操作为起点、消费者收到最后一个所需字节为终点，可以分出四段时间。

$$
T_{\mathrm{read}}=T_{\mathrm{issue}}+T_{\mathrm{req}}+
T_{\mathrm{mem}}+T_{\mathrm{rsp}}.
$$

$T_{\mathrm{issue}}$ 包含发起侧处理，$T_{\mathrm{mem}}$ 包含目标端服务。中间两个网络方向分别计算。对经过 $J$ 个交换节点的单向路径，可写成

$$
\begin{aligned}
T_{\mathrm{path}}&=T_{\mathrm{serialization}}+T_{\mathrm{propagation}}\\
&\quad+\sum_{j=1}^{J}(T_{\mathrm{switch},j}+T_{\mathrm{queue},j}).
\end{aligned}
$$

假设一包共 $L$ B，各段等速且传输字节率为 $B$。存储转发（Store-and-forward）要等整包接完，经过 $J+1$ 段链路，串行化时间约为 $(J+1)L/B$。直通转发（Cut-through）在报头到齐、出口可用后就能开始，若每跳只需先收 $l$ B，理想串行化时间约为 $(L+Jl)/B$。这时交换处理项不再重复计入等待报头的时间。遇到慢出口、包尾校验或拥塞时，仍须考虑缓冲与排队。

**连续传输。** 一个信用代表 $S_{\mathrm{credit}}$ B 可用空间，发送端最多同时消耗 $N_{\mathrm{credit}}$ 个信用。从扣减到重新可用的时间为 $T_{\mathrm{credit}}$。在这段时间里最多有一个窗口 $W$ 的数据可以发出，因此

$$
\begin{aligned}
W&=N_{\mathrm{credit}}S_{\mathrm{credit}},\\
B_{\mathrm{credit}}&\leq \frac{W}{T_{\mathrm{credit}}},\\
W_{\min}&=B_{\mathrm{target}}T_{\mathrm{credit}}.
\end{aligned}
$$

最后一式是带宽时延积。若信用按整 Flit 计数，就用整 Flit 字节率算窗口，并向上取整到完整信用。若窗口只计载荷，就用载荷率。以 1 μs 往返为例，理想的 256 GB/s 需要 256,000 B，即 250 KB。若只给 64 KB，上限为 65.536 GB/s，占原始线速的 25.6%。换成刚才的 233.71 GB/s 净上限，只需约 228.24 KB 载荷窗口，64 KB 能发挥净上限的 28.04%。

**读并发度。** 回看 @fig-stack，橙色信用路径取决于缓冲何时释放、额度何时返回，紫色 Tag 表的读槽则要等绿色响应路径交回数据。假设程序允许 $N$ 笔读同时在途，控制器有 $Q$ 个未完成读槽，每笔返回 $s$ B。按平均在途字节数除以往返时间，读带宽还要满足

$$
B_{\mathrm{outstanding}}\leq\frac{\min(N,Q)s}{T_{\mathrm{read}}}.
$$

设 $B_0=B_{\mathrm{raw}}\eta_{\mathrm{phy}}$，读请求和响应头各为 $h$ B，目标端能持续提供 $B_{\mathrm{svc}}$。每秒返回 $B/s$ 笔，反向响应要传 $B(s+h)/s$，正向请求要传 $Bh/s$。模型允许双向同时工作，只对返回数据建模信用限制，假定其余跳不更紧。合并各项约束可得

$$
\begin{aligned}
B_{\mathrm{path}}&=\min\left(\frac{B_0s}{h},\frac{B_0s}{s+h},B_{\mathrm{svc}}\right),\\
B_{\mathrm{read}}&\leq\min\left(B_{\mathrm{path}},\frac{W}{T_{\mathrm{credit}}},
\frac{\min(N,Q)s}{T_{\mathrm{read}}}\right).
\end{aligned}
$$

在前面的 16 槽例子中，若每笔返回 256 B、读往返恰为 1 μs，最多只有 4096 B 在途，读带宽至多 4.096 GB/s。此时把 64 KB 信用窗口加倍也无济于事。

**实验一　窗口、消息与并发读。** 12 KB 的一行装得进 64 KB 窗口，首次发送不会因窗口耗尽而停顿。按默认的 1 μs 固定开销与 233.71 GB/s 净速率，估时约为 $1+12{,}288/233{,}713=1.053$ μs，尚未加入专家调度和就绪通知。

::: {.callout-note collapse="true" title="有限消息写满窗口后，还要等几次信用"}

下面取各上限的最小值作为稳态读估计。固定开销 $t_0$ 合并发起、传播、交换和固定目标处理，单读时间取 $t_0+(s+2h)/B_0$。实验把目标服务速率和读槽位作为独立限制，不模拟随机排队。写消息按至多 256 B 分包。设净发送率与目标服务速率中较小者为 $B_w$，消息长 $M_b$ B，每发完一个窗口，若首个信用尚未返回，就要补等剩余时间。

$$
\begin{aligned}
\Delta t&=\max\left(0,T_{\mathrm{credit}}-\frac{W}{B_w}\right),\\
T_{\mathrm{write}}&=t_0+\frac{M_b}{B_w}
+\left\lfloor\frac{M_b-1}{W}\right\rfloor\Delta t.
\end{aligned}
$$

这里假设初始窗口充足且信用按发送节奏返回。恰好写满最后一个窗口就结束计时，所以等待次数比窗口总数少一。

:::

<iframe src="labs/lab.html?link" title="实验一，消息带宽、信用窗口和远端读并发" width="100%" height="1150" style="border:0"></iframe>

[独立操作实验一](labs/lab.html?link) 时，先看 1 MB 写入。默认窗口要跨过 15 次返还边界，累计等待 10.79 μs，有效带宽只有 64.41 GB/s。将窗口从 64 KB 加到 256 KB，写等待消失。再看 256 B 读，默认 256 笔并发只能达到 65.46 GB/s。此时即使窗口已经加大，读带宽也几乎没有改变。把并发数提高到 1024，控制器也有 1024 个槽，才足以接近响应方向的净上限。

保持默认窗口，观察 0.5 μs 曲线，64 KB 处还有一个局部峰值。恰好一个窗口的消息发完就可以结束计时，第二个窗口却要等信用返回。这种先升后降的形状来自初始满窗口和有限消息长度，长时间连续发送仍受 65.536 GB/s 的上限约束。

三个横轴分别增加单次可摊销的字节、可在链路中保留的载荷和可同时等待的请求。页底的 8 槽队列可以单步操作。先把剩余 5 个槽发满，再释放一个槽，发送按钮仍然不可用。只有信用真正返回，发送方才能继续。这正是带宽时延积中往返时间的含义。

## Scale-Up 拓扑与交换架构

控制器有足够多的在途事务之后，数据还要找到到达目的地的路径。假设每颗芯片都能注入 256 GB/s，八颗芯片同时向各自的邻居发送，和四颗芯片同时向另外四颗发送，可能把压力放在完全不同的链路上。

### 直连、Ring、Mesh 与 Torus

把芯片看作端点，把一条双工物理链路看作两个方向独立的通道。设共有 $P$ 颗芯片，每颗有 $d$ 个端口，每口单向容量为 $b$。若芯片内的注入接口上限为 $B_{\mathrm{NI}}$，单芯片注入带宽就有 $B_{\mathrm{inj}}\leq\min(db,B_{\mathrm{NI}})$。这个乘积只说明能同时从多少出口发送，具体用得上几个出口取决于目的地和路由。

@fig-topologies 上排对比相同的八个端点。左侧每颗只有两个邻居，右侧每颗都有七个邻居。中排保留相同的二维坐标，右边用紫色虚线把每一行、每一列的首尾接起来。下排引入专门承担转发工作的交换芯片，端点无需为每个目的地单独引出一条线。

![固定邻居、直接全互联与交换网络。Multi-plane 是可以叠加在拓扑上的组织方式](images/topologies.png){#fig-topologies width=87%}

**双向环（Ring）。** 每个端点占两个端口，共 $P$ 条链路。若中间节点支持转发，最短路径取两个方向中较短的一条。偶数规模下，最远要走 $P/2$ 跳。8 卡平均约 2.29 跳，64 卡约 16.25 跳。但算法若只把数据交给相邻 Rank，每一步仍只走一跳。

**直接全互联（Full Mesh）。** 每对端点都有直连。若每对只铺一条双工链路，每颗芯片需要 $P-1$ 个端口。把所有端口加起来，每条链路就数了两遍，因此

$$
d=P-1,\qquad N_{\mathrm{link}}=\frac{P(P-1)}{2}.
$$

8、64、128 卡分别需要 28、2016、8128 条双工链路。若总注入带宽不变，均分到每个邻居的份额会按 $1/(P-1)$ 缩小。真实机器还可以把更多链路给某一对邻居。

再看 @fig-domain 中的直连方案。@fig-quad 左侧是 SC23 展出的 MI300X，八个模组装在一块通用基板（UBB）上。放大[基板与拓扑对照图](images/mi300-ubb.png)，看右侧 AMD 官方节点图 [[12]](#ref-12) 的电气连接。任挑一颗 GPU，沿红线可找到七个邻居。图中央的交叉点都是走线相交，向外延伸的黄色 PCIe 线另计。

![MI300X 八卡基板与 Infinity Fabric 直连拓扑。左为 ServeTheHome 展会照片 [[1]](#ref-1)，右为 AMD ROCm 原图 [[12]](#ref-12)，对照 CDNA 3 白皮书图 9 [[2]](#ref-2)](images/mi300-ubb.png){#fig-quad width=100%}

**邻居数和物理链路数也要分开。** NVIDIA DGX Station [[13]](#ref-13) 的四颗 V100 只有六对邻居，却用了八条双工 NVLink。Slot 3 到 Slot 5 有两条，到 Slot 1、7 各一条，前者的直连容量是后两者各自的两倍。

昇腾 HCCL 的 AllGather 示例 [[14]](#ref-14) 给出了另一种分配。@fig-hccs 中的 NPU 1 与其余三颗 NPU 各有一条独立 HCCS 链路，四点合计六条。两条对角线在中心跨过彼此，那里没有交换芯片。这里的 Mesh 指四点全互联，不能按二维网格来数跳数。

![昇腾 HCCL 示例采用的四 NPU Mesh。箭头表示示例假设的直连关系，具体机型需核对实际布线。昇腾社区 [[14]](#ref-14)](images/hccs-mesh.png){#fig-hccs width=60%}

**部分直连。** 如果每颗 GPU 仍只有四条链路，却要接八颗 GPU，该把哪几对接在一起？@fig-dgx1 左侧是 NVIDIA DGX-1 [[15]](#ref-15) 的整机分解图，八个 P100 模组安装在同一块基板上。右上是单个模组，右下才给出了决定通信路径的电气连接。

![DGX-1 的系统组成、Tesla P100 SXM2 模组和 Hybrid Cube Mesh。绿色为 NVLink，紫色为 PCIe。NVIDIA 技术文章图 2、3、4 [[15]](#ref-15)](images/dgx1-system.png){#fig-dgx1 width=100%}

只数绿色的线。GPU 0 把三条链路给了组内的 GPU 1、2、3，最后一条留给另一组的 GPU 4。两组各有六条组内链路，组间另有四条，共 16 条。四卡 TP 放在同一组，归约不必穿过组间切面。若每组放两卡，跨组流量就要与其他任务竞争这四条边。

从 GPU 0 到 GPU 6 没有单跳 NVLink。图上可以经 GPU 2 走两跳，但 GPU 2 会替 GPU 0 转发吗？把 GPU 0、2、6 依次记作 A、B、C，@fig-relay 展示了三种硬件与软件约定。

![同一段邻接关系下的直连访问、计算端点中转与硬件路由。第一行虚线只表示相邻端点可互访](images/relay.png){#fig-relay width=82%}

只支持**端点直连**时，A 能访问 B，B 能访问 C，不能由此推出 A 能对 C 发起 Load。若采用**显式中转**，B 用 DMA、通信引擎或 Kernel 收下再发。开头的 12 KB 若完整落入 B 的 HBM 再读出，就多出 24 KB 本地读写，还要占用缓冲、引擎和两次搬运之间的同步时间。换成 SRAM 暂存，仍要计入片上容量和带宽。若 B 有**硬件路由**，片上路由器或独立交换芯片可按目的地转发，不需要在 B 上提交第二次拷贝。此时才适合直接把多跳路径交给路由模型。

**二维网格与环面。** 设 $P=mn$，一个 $m\times n$ 的二维 Mesh 有 $m(n-1)+n(m-1)$ 条链路。角点、边界和内部节点分别有 2、3、4 个邻居。任意两点按行列距离相加，最远的两个角相距 $m+n-2$ 跳。二维 Torus 给每行、每列接上回绕链路。两维长度都至少为 3 时，每点四个端口，共 $2P$ 条链路。以 $8\times8$ 为例，回绕把直径从 14 跳减到 8 跳，平均距离从 5.33 跳降到 4.06 跳，代价是额外的长线和连接器。

::: {.callout-note collapse="true" title="双向环、二维网格和环面的平均跳数"}

对偶数 $P$ 的环，距离 $1$ 到 $P/2-1$ 各有两个目的地，最远处只有一个。排除自身后，

$$
\bar h_{\mathrm{ring}}=\frac{2\sum_{r=1}^{P/2-1}r+P/2}{P-1}
=\frac{P^2}{4(P-1)}.
$$

网格先允许两点重合。在长为 $m$ 的轴上，距离为 $r>0$ 的有序坐标对有 $2(m-r)$ 个，平均贡献为

$$
d_m=\frac{2}{m^2}\sum_{r=1}^{m-1}r(m-r)=\frac{m^2-1}{3m}.
$$

两个轴相加再排除同一端点，得到 $\bar h_{\mathrm{mesh}}=P(d_m+d_n)/(P-1)$。环面上按 $\min(r,m-r)$ 计距离，直径为 $\lfloor m/2\rfloor+\lfloor n/2\rfloor$。偶数长度的轴含自身时平均贡献为 $(2\sum_{r=1}^{m/2-1}r+m/2)/m=m/4$，故两维均为偶数时 $\bar h_{\mathrm{torus}}=P(m+n)/[4(P-1)]$。

:::

**从板卡走到三维环面。** Google TPU v4 [[16]](#ref-16) 提供了一个能把端口数和实物对应起来的例子。@fig-board 左边是单个封装，右边是装有四个液冷封装的板卡。四颗芯片在板内排成 $2\times2$，每颗芯片的六条芯片间互联（ICI）中，两条连板内邻居，余下四条需要离板。四颗合起来正好有 16 个离板方向的连接。

![TPU v4 封装和四芯片板卡。Jouppi 等，ISCA 2023，图 2 [[16]](#ref-16)，CC BY 4.0](images/tpu-board.png){#fig-board width=75%}

把 16 块这样的板组织成 $4\times4\times4$ 的立方体，内部用固定连接，六个面各有 16 个向外的端口。@fig-cube 上半部用三种颜色区分坐标轴。下半部沿任一种颜色追踪，可以看到正、负两个面的对应位置接入光路交换机（Optical Circuit Switch，OCS）。每一维有 16 对位置，三维共有 48 对。图中每组叠放的方块代表一组交换资源。

![立方体表面的 ICI 与三个方向的光路连接。Jouppi 等，图 1 [[16]](#ref-16)，CC BY 4.0](images/tpu-cube.png){#fig-cube width=60%}

OCS 在建立拓扑时选择哪些光纤端点互连。光路设好后，沿该路径传输的每个分组无须再让 OCS 解析目标地址。把相对的面按原坐标接回，就能形成常规环面。改变外部接线关系，还能在不移动板卡的条件下改变部分最短路径。

@fig-torus 用二维投影展示这个变化。对照上下两排，红色虚线表示的固定电连接保持原样，蓝色光路的回接位置发生变化。扭转后，沿一个维度越界还可以改变另一个维度的坐标。某些原本需要沿长边绕行的端点因此更接近。

![常规与扭转 Torus 的边界连接。Jouppi 等，图 5 [[16]](#ref-16)，CC BY 4.0](images/tpu-torus.png){#fig-torus width=62%}

TPU v5p 的配置说明 [[17]](#ref-17) 也区分了完整立方体与更小的 Slice。$4\times4\times4$ 及以上的对应配置有完整三维回绕连接，更小的 Slice 虽然保留三维邻接关系，却没有把边界闭合。估算子任务的通信距离时，应先拿到它实际分配到的链路图。

### Switch Fabric 与 Multi-plane

直连把端口成本留在每颗加速器上。引入交换芯片后，端点只需接入有限数量的端口，交换芯片根据目的地复用出口。交换芯片可连接的端口数称为 Radix。若有 $r$ 个等速端口，每口单向 $b$，要同时接收所有入口的满速流量，内部至少要承接 $rb$ 的单向输入，还要有相应的输出能力。

放大 @fig-path 中间橙色的 Switch。让四个入口各送一行 12 KB，每个出口都是 256 GB/s。@fig-switch 左上，四行去四个空闲出口，可以同时发完，出口只需各忙 48 ns。右上，四行都送往专家所在的出口 1，至少要排满 $4\times48=192$ ns。**无阻塞交换可以并行连接不同出口，同一出口仍只有一份带宽。**

![四端口交换芯片。上排比较四路并发与单出口热点，下图放大输入 0、2 争用出口 1 的一次仲裁。蓝线为获准路径，红色虚线表示等待，橙色虚线表示信用和队列空间反馈](images/switch-compare.png){#fig-switch width=98%}

沿下方的[交换通路](images/switch-compare.png)看，入口把校验后的 Flit 放入虚通道（VC）缓冲，路由逻辑按目标 ID 或地址映射结果查表。调度器采用轮询仲裁 [[18]](#ref-18)，从有下游空间的请求中选出获准的输入。这一拍输入 0 获准通过交叉开关（Crossbar），输入 2 留在队列。若出口 1 等不到下游信用，输出队列逐渐积满，调度器就会停止向它送数。输入缓冲也满后，反压继续传向上游。

在 NVIDIA 第三代 NVSwitch [[19]](#ref-19) 上，怎样找到 @fig-switch 中的入口、路由和交叉开关？先看 @fig-nvswitch 上图，绿色的物理接口排在上下两边，紫色的端口逻辑分居左右，中间是 XBAR。再从下图右侧的 NVLink 0 往左读。收发接口对应 PHY、DL 和 TL，路由在 Port Logic 0 中，左侧的 $64\times64$ XBAR 负责内部交换。这个对应只到功能模块为止，图中没有给出每个队列的位置或仲裁策略。

![第三代 NVSwitch 的芯片布局与端口逻辑。下图从右到左依次是 NVLink 接口、端口处理和交叉开关。NVIDIA 技术文章图 3、4 [[19]](#ref-19)](images/nvswitch-hopper.png){#fig-nvswitch width=87%}

端口逻辑里为什么还有算术单元和 SRAM？看 @fig-reduction。四个输入各有一份 $S$ 字节的部分和，普通转发要在公共上行链路发送 $4S$ 字节。支持**网络内归约**的交换芯片可以跟踪同一分块的参与者，在 SRAM 暂存中间结果，累加后只送出一份。

![同一条上行链路上的载荷。每格代表一份等长数据，假定结果与输入等宽，仅计算向上归约这一段](images/reduction.png){#fig-reduction width=94%}

张量并行（TP）的部分和可以这样合并。专家并行（EP）分派的不同 token 要分别送达，视频模型上下文并行（CP）也需要各自的 KV 分块。即使端口带宽相同，这三类通信从归约硬件获得的收益也不同。

@fig-hierarchy 把左边 28 条直连换成右边 8 条接入链路和 8 条上行链路。右图每颗 Leaf 有两个下行口、两个上行口，同一 Leaf 下的两颗 GPU 经两段链路互访。跨 Leaf 时要经过源 Leaf、一个 Spine 和目标 Leaf，共四段链路。若每颗 Leaf 只保留一条等速上行链路，两个下行端点同时向外发送时就会出现 $2:1$ 超售。

![同样八个端点，采用直接全互联或由四颗 Leaf、两颗 Spine 分级交换](images/hierarchy.png){#fig-hierarchy width=97%}

再看 @fig-planes 底部的四颗 NVSwitch。按 NVIDIA Fabric Manager 的硬件说明 [[20]](#ref-20)，每颗 GPU 通往其中两颗交换芯片的链路各有 4 条，通往另外两颗的各有 5 条。一个目的地可以经多颗交换芯片到达。这里的 18 条链路描述一颗 GPU 怎样接入网络，不能把它理解成 18 个独立对端，也不能把四颗并列的交换芯片数成四级串行转发。

增加交换级数可以容纳更多端点，也增加了排队点和故障点。即便上行总量足够，两条大流如果都选了同一个 Spine，另一个 Spine 也无法自动分担。按流选路有利于维持顺序，按分组条带化更容易分散热点，却要处理乱序和尾包等待。

多平面（Multi-plane）把端点接到多组可以独立转发的网络。以 @fig-topologies 右下角的 P0、P1 为例，若每个平面给每卡提供 128 GB/s，通信库把两个互不依赖的数据块均匀分给它们，合计可以接近 256 GB/s。若一笔有序流固定在 P0，它仍只能使用一个平面。P0 失效后，P1 能保持连通的前提是相关端点都接入了 P1，路由能够切换，还要能处理 P0 上尚未完成的事务。

### 二分带宽、链路竞争与故障域

把一个偶数规模的计算域均分成两半。@fig-cut 的两边各有 16 个端点，左边所有发往右边的数据只能沿四条橙色通道离开。每条单向容量为 $b$，这个方向的切面容量就是 $4b$。如果左右同时对发，应分别核算两个方向的流量。

![32 个端点的一种均分方式。箭头只计从左到右的容量](images/cut.png){#fig-cut width=89%}

这一刀只给出了一个候选值。令 $V$ 包含网络中所有节点，$U\subseteq V$ 是 $P$ 个加速器端点，$\delta^+(S)$ 表示从集合 $S$ 指向外部的有向边。交换节点可以放在任一侧，平衡条件只数加速器。**二分带宽**取所有平衡切分中容量最小的一个。

$$
B_{\mathrm{bisect}}=
\min_{\substack{S\subset V\\ |S\cap U|=P/2}}
\sum_{e\in\delta^+(S)}b_e.
$$

以每方向 128 GB/s 的双向环为例，连续半环向外只有两条边。无论 8 卡还是 64 卡，每卡都能向两个方向共注入 256 GB/s，二分带宽始终为 256 GB/s。若左半部每卡向右半部发送 12 MB，8 卡要跨过 48 MB，至少需要 196.61 μs。64 卡要跨过 384 MB，至少需要 1.57 ms。单卡规格完全相同，整体等待却增加了八倍。

要估算一轮通信至少需要多久，可以分别检查最忙的发送端、接收端、跨区切面和单条链路。各自要传的字节数除以可用带宽，取其中最长的一项。

::: {.callout-note collapse="true" title="怎样从通信矩阵求出最忙链路和时间下界"}

进一步用 $A_{ij}$ 记录一次通信中从 $i$ 发往 $j$ 的载荷字节。行和 $V_{\mathrm{send},i}$ 是发送量，列和 $V_{\mathrm{recv},j}$ 是接收量。给定一组单路径路由 $\mathcal P_{ij}$，每条有向边上的载荷为

$$
V_e=\sum_{i,j} A_{ij}\,\mathbf 1\{e\in\mathcal P_{ij}\}.
$$

若采用多路径，把指示函数换成该边承载的流量比例即可。对没有在网归约或复制的分阶段单播，再把同一切面、同一方向必须通过的流量记为 $V_{\mathrm{cross}}$，即可得到

$$
\begin{aligned}
T_{\mathrm{comm}}\geq\max\Bigg(&
\max_i\frac{V_{\mathrm{send},i}}{B_{\mathrm{inj},i}},
\ \max_j\frac{V_{\mathrm{recv},j}}{B_{\mathrm{rx},j}},\\
&\frac{V_{\mathrm{cross}}}{B_{\mathrm{cut}}},
\ \max_e\frac{V_e}{b_e}\Bigg).
\end{aligned}
$$

:::

若归约分成有依赖的多轮，必须逐轮计算后再相加。给定路由后，逐边负载已经包含过切面的那些字节，不能再把切面耗时加一遍。切面下界的另一个用处，是在选路之前就判断某个摆放方案有没有可能达到预期时间。

链路失效会同时改变路径和容量。环断一处后，剩余链路可能仍连通，但原来的单向闭环算法已经走不通。交换网络丢掉一个平面后，所有 Rank 可能仍互相可达，一次无法确定是否已执行的远端原子更新却足以迫使整个任务回滚。工程上要分开验证故障后的可达性、剩余吞吐、未完成事务的状态，以及通信组能否从一致的检查点恢复。

**八颗芯片，怎样分配同样的端口带宽？** 在 @fig-eight-way 中，每颗芯片都把单向 256 GB/s 均分给自己的端口。环上只有两条边跨过最窄的均分切面。全互联有 $4\times4=16$ 条跨边，但每条只能分到 $256/7$ GB/s。理想交换网络可以让左边四卡同时满速发往右边四个不同的出口。

![八卡的单向二分带宽。每卡单向注入 256 GB/s。端口数按每颗 GPU 计算，双工链路数按全网计算。单级交换内部无阻塞，图中均为理论容量](images/eight-way.png){#fig-eight-way width=100%}

交换方案只用了 8 条接入链路，却要求交换芯片提供 8 个等速端口，并能同时接收 $8\times256=2048$ GB/s。图中的 1024 GB/s 只计半数端点向另一半发送。要是四卡都发给同一位专家，瓶颈又回到 256 GB/s 的接收口。

| 互联方式 | 选型时先核对什么 |
|---|---|
| 直接全互联 | 4～8 卡能否给每个邻居留出足够的端口和走线，换取一跳到达？ |
| Ring、Mesh、Torus | 限制邻居数后，硬件能否转发，工作负载能否利用局部通信？ |
| Switch Fabric | 将布线集中到交换芯片后，端口规模、内部容量和上行带宽是否足够？ |
| Multi-plane | 多条路径能否并用，损失一个平面后还剩多少容量，故障能否隔离？ |

比较两套系统的带宽，先把数字对应到具体的硬件。**链路带宽（Link Bandwidth）**看一条链路单向能传多少，**端点注入带宽（Endpoint Injection Bandwidth）**看一颗 GPU 能同时向各端口送出多少。**交换容量（Switch Fabric Bandwidth）**统计整个交换结构能接纳的流量，**二分带宽（Bisection Bandwidth）**只数最窄均分切面上一个方向的容量。

再看开头那一行 12 KB。用交付给专家的有效字节数除以从发起写入到专家可读的时间，得到这次传输的**工作负载有效带宽（Effective Workload Bandwidth）**。启动、排队和同步都占时间。前四项涉及的端口数和范围各不相同，五个数没有固定的大小顺序。

## 大模型通信与 Scale-Up 扩展效率

同样是八张卡，TP 的每个环形归约阶段可能都要进行七轮邻居交换，EP 的目的地却会随每个 token 改变。要知道一张拓扑图是否合适，先从模型中提取每一轮的通信矩阵，再把非零项沿实际路径累加到链路上。本节使用全书 V1.2 的教学模型，三种负载的隐藏维度都取 $H=6144$，激活均按 BF16 计算。

### LLMSys-50B Dense 的张量并行

假设本次处理 $M$ 个 token，每个元素占 $q$ B。输入激活 $X$ 的形状为 $[M,H]$。采用 Megatron-LM [[21]](#ref-21) 的列并行接行并行思路，把 SwiGLU 中的 Gate 和 Up 两个投影沿输出列切分，再把 Down 投影沿对应的输入行切分。令中间维度为 $F$，第 $i$ 颗 GPU 的局部中间结果 $Z_i$ 形状为 $[M,F/P]$，局部输出 $Y_i$ 形状为 $[M,H]$。计算过程为

$$
\begin{aligned}
Z_i &= \operatorname{SiLU}(XW_{g,i})\odot (XW_{u,i}),\\
Y_i &= Z_iW_{d,i},\\
Y &= \sum_{i=0}^{P-1}Y_i.
\end{aligned}
$$

@fig-tp 中 $F=30{,}720$，四卡时每卡只产生 7680 列中间激活。Gate 和 Up 的相同列在同一颗卡上，可以本地完成逐元素运算。沿 Row · Down 再往下看，每份 $Y_i$ 又有完整的 6144 列。它缺少的是其他分片对每个元素的贡献，因此紫色汇合处执行求和归约。

![四卡切分一个 SwiGLU 子层，局部中间维度缩小，待归约的输出形状保持不变](images/tp.png){#fig-tp width=98%}

若下一段要求每个 Rank 都取得完整的 $Y$，一次 AllReduce 的逻辑张量大小为 $S_{\mathrm{act}}=MHq$。采用单逻辑环，每个 Rank 将张量分成 $P$ 块。ReduceScatter 用 $P-1$ 轮逐块累加，每轮发一块，每个 Rank 最后持有一块完整和。AllGather 再用 $P-1$ 轮传播这些结果。每个 Rank 的发送量为

$$
V_{\mathrm{AR}}=2(P-1)\frac{S_{\mathrm{act}}}{P}.
$$

若注意力输出投影和 FFN 输出投影各需要一次这样的归约，每层每卡发送 $V_{\mathrm{TP,layer}}=2V_{\mathrm{AR}}$，接收量与发送量相同。这里按发送方向计链路负载。如果下一段可以直接消费序列分片，便可把 ReduceScatter 和下一次 AllGather 放在不同的计算边界上。融合、分层归约、多个并行环或交换侧归约都会改变实际的路径与轮次。

以一次 $M=4096$ 的 Prefill 为例，单个激活是 48 MB。三个线性投影的单卡计算量为 $6MHF/P$ FLOPs。把两项放到一起，就能看出扩大 TP 后哪一项缩得更慢。

| TP 规模 | 每卡 FFN 中间列数 | 每卡 FFN 计算量相对四卡 | 每卡每层两次归约发送量 | 串行轮数 |
|---:|---:|---:|---:|---:|
| 4 | 7680 | 100% | 144 MB | 12 |
| 8 | 3840 | 50% | 168 MB | 28 |
| 16 | 1920 | 25% | 180 MB | 60 |
| 32 | 960 | 12.5% | 186 MB | 124 |

表中只算了要发多少字节。回到八卡 Full Mesh，@fig-schedule 左侧的 Rank 0 每轮只给 Rank 1 发数据。若 256 GB/s 均分到七个端口，这一轮只能用上约 36.57 GB/s。右侧把不同数据块发往多个邻居，才有机会同时使用其余端口。能否这样调度，还取决于归约顺序和数据依赖。

![同一个八卡全互联上的两种链路使用方式。实验二固定左侧的逻辑 Ring AllReduce。右侧仅示意并发通信，不代表具体归约算法或最优性能](images/schedule.png){#fig-schedule width=93%}

若 Decode 每轮只有 8 个请求各产生一个 token，$S_{\mathrm{act}}$ 降到 96 KB。八卡两次归约的发送量只有 336 KB，但仍有 28 轮，每轮仅 12 KB。假设每轮固定开销 0.56 μs，在 256 GB/s 下，串行发送只需 1.344 μs，固定开销却达到 15.68 μs。64 层都重复同一通信模式时，仅这些固定开销就约为 1.00 ms。

LLMSys-50B 的实际层序为三层 GDN 接一层 Gated GQA，共重复 16 次。Gated GQA 只有 4 个 KV head、32 个 query head，GDN 有 16 个 key head、64 个 value head。仅靠完整 head 不能支持任意规模的均匀切分。下文的大规模曲线把投影矩阵理想均分，用来观察通信压力。实际系统还要选择复制 KV、进一步切分维度或叠加其他并行方式，并重新核算副本和额外通信。

### LLMSys-500B-A40 MoE 的专家并行

把稀疏专家放到不同设备上，路由器的输出就决定了下一批消息的目的地。Switch Transformer [[22]](#ref-22) 给出了按专家分派再合并的基本过程。这里采用 LLMSys-500B-A40 自己的配置。48 层均使用 DSA 和 MoE，每层有 256 个路由专家、1 个共享专家，每个 token 选 16 个不同的路由专家，单专家中间宽度为 2176。共享专家在原 Rank 本地执行。

沿 @fig-ep 顶部 Rank 0 的蓝线看，同一个来源的不同路由项可以去多个专家组。Dispatch 按目标整理并发送输入，专家组从不同来源收齐属于自己的行，做局部矩阵乘。下半部分的 Combine 把专家输出送回原 Rank，原 Rank 按 token 位置和路由权重合并。为突出跨卡路径，图中省略了本地命中的连线。

![四个逻辑 Rank 的专家分派与合并。颜色追踪 token 的原始持有者，连线表示可能的通信关系](images/ep.png){#fig-ep width=92%}

设每个 Rank 原有 $M_{\mathrm{local}}$ 个 token，每个 token 选 $k$ 个专家，其中跨 Rank 的路由项占比为 $r_{\mathrm{remote}}$。按每个路由项各发送一次完整激活，Dispatch 与 Combine 的每元素字节数分别为 $q_d,q_c$。从原始 token 所在 Rank 的视角，发送输入和收回结果的字节数分别为

$$
\begin{aligned}
V_{\mathrm{dispatch}}&\approx M_{\mathrm{local}} k H q_d r_{\mathrm{remote}},\\
V_{\mathrm{combine}}&\approx M_{\mathrm{local}} k H q_c r_{\mathrm{remote}}.
\end{aligned}
$$

同一 Rank 在 Combine 时**发出**多少，由它在 Dispatch 时接到多少决定。令 $n_{ij}$ 为源 $i$ 路由到目标 $j$ 的专家调用数，忽略本地项后，$A^{(d)}_{ij}=n_{ij}Hq_d$，$A^{(c)}_{ji}=n_{ij}Hq_c$。即使某个 Rank 发出的输入不多，它仍可能因为接收列特别重，成为两个阶段的瓶颈。

在 8 卡上均分 256 个路由专家，每卡 32 个。若 1024 个 token 均分到各卡，每卡有 128 个，且专家等概率入选，远端比例的期望为 $7/8$。每卡平均要发送 $128\times16\times7/8=1792$ 行，每行就是开头的 12 KB，合计 21 MB。八卡共发送 168 MB，平均每个目标处理 2048 次路由专家调用，其中包含本地调用。

这个估算没有计入目的索引、路由权重、对齐填充、重排和丢弃。若同一个 token 选中的三个专家恰好在同一远端设备，可以只传一次激活，再在目标复制三份。此时应按去重后的目标数统计网络字节，专家计算仍要算三次。通过复制热点专家或改变放置也能减少某一列的负担，代价是增加权重驻留和调度复杂度。

### 多模态、Diffusion 与视频模型

多模态模型把图像和音频特征接入文本序列时，跨设备通信可能集中在编码器输出和后续长序列 Prefill。自回归世界模型则可能反复追加少量新位置，能否复用历史状态决定了每轮需要交换哪些数据。扩散 Transformer（DiT）[[23]](#ref-23) 在多个去噪步中反复处理整组潜空间 Patch，每步的输入都会更新。把文本 Decode 的每轮一行和历史 KV 复用直接套在这里，会漏掉大量通信。

以 LLMSys-Video 的 1280×720、24 帧/秒、5 秒视频为例。时间压缩 4 倍，空间两轴各压缩 8 倍，再切成 $1\times2\times2$ 的 Patch。每个维度逐步向上取整，得到 $30\times45\times80=108{,}000$ 个视频 token。再加入 256 个条件 token，联合序列长 $N=108{,}256$。同一配置只输入一帧时，时间轴仍保留一个位置，联合序列长为 3856。

@fig-dit 将联合序列切成四份，每份 27,064 行。沿紫色箭头跟踪 Rank 0，它保留自己的 Query，先算本地块，再依次收到 Rank 3、2、1 的 Key 和 Value。Ring Attention [[24]](#ref-24) 每到一块就更新行最大值、归一化因子和加权和。三次交换后，四个块都参与了本地输出的计算。

![视频 DiT 的上下文并行。图中标出初始 KV 归属，每轮沿环移动一站，本地 Query 和对应输出留在原 Rank。每个去噪步逐层重复](images/dit.png){#fig-dit width=97%}

设填充后每块有 $n=\lceil N/P\rceil$ 行，单个 K 或 V 的总宽度为 $H_{\mathrm{KV}}=h_{\mathrm{KV}}d_{\mathrm{head}}$。每轮发送 K、V 各一块。若 Query 总宽度为 $H$，各 head 的 Q、K、V 等宽，每卡每层发送量和每个注意力块的计算量分别为

$$
\begin{aligned}
V_{\mathrm{KV,layer}}&=2(P-1)nH_{\mathrm{KV}}q,\\
F_{\mathrm{block}}&\approx 4n^2H.
\end{aligned}
$$

实验采用全局多头注意力（MHA），48 个 head 各 128 维，$H_{\mathrm{KV}}=H=6144$。若改用 8 个 KV head 的 GQA，且传输前不复制，KV 字节数降到六分之一，48 个 Query head 仍要分别计算注意力。MQA 可取一个 KV head，采用其他压缩表示时应按实际传输的张量计数。

计算量一项中，$QK^\mathsf T$ 与注意力权重乘 $V$ 各约 $2n^2H$ FLOPs。发送下一块时可以计算当前块，最后一块仍要单独算完。若单轮启动与传输耗时为 $t_{\mathrm{round}}$、有效算力为 $C$，能完全掩盖传输的必要条件是 $4n^2H/C\geq t_{\mathrm{round}}$，还要有双缓冲和可并行推进的计算、通信资源。

8 卡单帧和视频每层每卡分别发送约 79.08 MB 和 2220.09 MB。视频的单卡分块更大，计算量随块长的平方增长，反而更有机会把通信藏在计算中。若 40 层都执行 30 个去噪步、单分支，每卡累计发送约 2601.67 GB。这是反复流过端口的字节总数，同时驻留的缓冲区只需容纳当前和即将到达的块。换成按 head 重排的 AllToAll 或空间邻域交换，通信矩阵也要随之改写。

### 模型并行规模与互联性能分析

**实验二　从流量矩阵到物理链路。** 固定全局工作量，在 4～128 卡之间按倍数扩展，Full Mesh 只到 16 卡。中间节点按 @fig-relay 第三行做硬件转发，不计显式中转的 HBM、DMA 和同步成本，不能直接套用到仅支持相邻直连的 GPU。单级 Switch 假设内部无阻塞，作为理想参照。Dense TP 固定使用逻辑 Ring AllReduce，曲线反映这一算法在不同布线上的表现。

[独立操作实验二](labs/lab.html?fabric) 时，先保留默认的理想单级交换和每卡单向 256 GB/s 的端点预算。看 TP 时比较计算和通信耗时，看 EP 时追踪最忙的接收口，看 DiT 时区分重叠通信与暴露通信。默认打开八卡均匀 EP。以下结果均为仿真估计。

<iframe src="labs/lab.html?fabric" title="实验二，模型分片、通信矩阵、物理链路与扩展效率" width="100%" height="1690" style="border:0"></iframe>

**Dense TP 在哪里出现拐点？** 对照时延分解和分段时延曲线。Prefill 从 8 卡增加到 32 卡，平均层估时从 3.23 ms 降到 1.46 ms。Decode 从 8 卡到 16 卡由 79.18 μs 降至 66.37 μs，到 32 卡却回升到 86.84 μs。从 16 卡加到 32 卡，每层两次逻辑 Ring AllReduce 的总轮数从 60 增到 124，省下的权重读取时间已经抵不过新增的启动开销。

**MoE EP 为什么少发了数据，反而更慢？** 固定八卡，把均匀路由切换成热点路由。首批 1024 个 token 中，均匀模式下 Rank 5 收到 1897 个远端路由项，连同本地共处理 2131 次调用。改为热点，Rank 0 收到 4592 项，连同本地共 5319 次。看通信矩阵里接收量最大的一列，对应的端口也会像 @fig-switch 右上角那样被多路发送方争用。

| 八卡 EP 的首批结果 | 均匀路由 | 热点路由 |
|---|---:|---:|
| 全组远端 Dispatch | 168.22 MB | 167.10 MB |
| 最忙目标收到的数据 | 22.23 MB | 53.81 MB |
| Dispatch / Combine 各耗时 | 91.62 μs | 220.98 μs |
| 专家计算侧耗时 | 882.38 μs | 1456.46 μs |
| MoE 子层总耗时 | 1066.11 μs | 1898.91 μs |

全组少发了约 1.1 MB，最忙接收口的负载却增至约 2.42 倍。专家计算也集中在少数卡上，整个子层耗时增加约 78%。沿 Rank 0 的接收端口反算，$4592\times12{,}288/256{,}000=220.416$ μs，加两跳和启动的 0.56 μs，正好得到表中的 Dispatch 时间。换一颗内部容量更大的交换芯片，仍要经过这个接收端口。更直接的办法是改变专家放置。扩到 32 卡时，每卡恰好放 8 个专家，热点仍全在 Rank 0。扩到 64 卡，热点才分散到两个 Rank。

**DiT CP 的通信有多少落在关键路径上？** 在时延分解里，先看有多少通信时间能与计算重叠。八卡单帧每层通信 327.82 μs，能与注意力重叠的只有 133.22 μs。视频每层通信增至 9.10 ms，在理想双缓冲条件下却可全部重叠。把视频扩到 128 卡后，每卡只剩 846 行，能重叠约 7.45 ms，通信却要 10.39 ms。余下约 2.94 ms 直接延长了这一层的执行时间。分片越小，每轮可用来掩盖传输的计算也越少。

::: {.callout-note collapse="true" title="交换容量、两种带宽预算与固定算法对照"}

两种带宽预算会改变比较结果。**固定端点**时，每卡注入与接收各限 256 GB/s，单链路按 $256/d_{\min}$ GB/s 配置，让最少端口的节点也能达到这个上限。Mesh 内部节点因此有额外的转发容量。**固定单链路**时，每口 64 GB/s，端点上限为端口数乘以 64 GB/s。这时八卡全互联每卡有 448 GB/s，单口接入交换机的每卡只有 64 GB/s。

**交换容量。** 单级 Switch 假设内部无阻塞，给出同一端口预算下的理想吞吐上界。128 卡各注入 256 GB/s，交换结构要接住 $128\times256=32{,}768$ GB/s，即单向 32.768 TB/s。128 个逻辑端口并不意味着一颗商用芯片就能实现。还要逐项核算物理 Radix、每口 SerDes 数、封装和功耗。实验中的两级方案把需求分给 64 颗四口 Leaf 和两颗 64 口 Spine，共用 256 条双工链路。实际系统还可以采用多平面。

**再换预算。** 八卡均匀 EP 在固定端点下，Switch 与 Full Mesh 分别约为 1066 和 1075 μs。固定每条链路 64 GB/s 后，两者变成 1612 和 993 μs。第二组中全互联用了七倍的端点端口。比较设备时若只给第二组曲线，很容易把端口投入产生的收益全部归给拓扑。

**固定算法再换拓扑。** 16 卡 Decode 的 64 层逐 token 时间（TPOT）分量约为 4.25 ms。换成同一规模的物理环，固定邻居每轮只走一跳，小消息甚至可能先于两跳的交换路径完成。八卡 Prefill 每层发送 168 MB，固定端点时，理想单级交换的两次归约合计 703.81 μs。换成两级交换，多出的两跳在 28 轮里累计增加 4.48 μs。换成 Full Mesh，单环只用一个发送口，传输时间增至 4816.90 μs，加启动后共 4830.34 μs。这组曲线比较同一个逻辑 Ring AllReduce 在不同布线上的表现，不能据此给各拓扑的最优通信性能排序。

:::

::: {.callout-note collapse="true" title="最短路径、两级选路与分阶段计时"}

网格按行编号，长宽尽量接近。长度为 2 的维度将重复邻居合成一条物理边。

最短路按邻居编号递增做广度优先搜索，同长路径可能挤在同一条边上。两级网络沿用 @fig-hierarchy 右侧的布线，每两个相邻 Rank 接一颗四口 Leaf，跨 Leaf 时按源 Rank 对 2 取余选择 Spine，回程重新选路。对每个阶段，核心计算只需把通信矩阵里的非零项沿路径累加。下面这段 Python 与实验使用的路由计数相同。`a` 按源、目的保存字节数，`routes` 给出有向边编号序列。对于顺序相同、每轮等长的逻辑环，可把各轮的流量相加，只把最长路径的启动代价按轮次重复计算。

```python
def route(g, a):
    loads = [0] * len(g["edges"])
    hops = 0
    for pair, amount in a.items():
        path = g["routes"][pair]
        hops = max(hops, len(path))
        for edge in path:
            loads[edge] += amount
    return loads, hops
```

设这一阶段有 $R$ 轮、最长已用路径为 $h_{\max}$ 跳，$T_{\mathrm{port}}$ 取最大注入与接收时间，$T_{\mathrm{edge}}$ 取最忙有向边的传输时间。假设各流可以连续共享链路，估计阶段时间为

$$
T_{\mathrm{phase}}\approx
R(\alpha+h_{\max}\tau)+\max(T_{\mathrm{port}},T_{\mathrm{edge}}).
$$

每轮启动 $\alpha=0.4$ μs，每跳 $\tau=0.08$ μs。EP 的两个方向分开路由，各算一轮。模型不追踪每包的队列时刻，图里的额外链路等待是相对于只看端口所多出的时间，即 $\max(0,T_{\mathrm{edge}}-T_{\mathrm{port}})$，已计入阶段耗时。链路利用率按该边发送量除以单向容量和传输期时长的乘积计算，启动时间另列。切面曲线取环上连续半环、网格的左右两半或其余拓扑按编号平分。两级交换把前半端点及其 Leaf 放在左侧，两颗 Spine 都放在右侧。实际通过量只统计从左到右的逻辑载荷除以阶段总时间。

:::

::: {.callout-note collapse="true" title="计算与容量假设、批次 P99 和扩展效率"}

**计算与容量假设。** 取每卡有效矩阵算力 300 TFLOPS、HBM 读带宽 3000 GB/s。只计所考察部分的矩阵计算量 $F$ 和一次权重读取 $D$，用 $T_{\mathrm{compute}}=\max(F/C,D/B_{\mathrm{HBM}})$ 估计计算侧耗时。Dense 取 64 层的平均注意力投影和 FFN，忽略注意力核心、递归更新和输出头。EP 只计一次 MoE 子层，按最忙卡的路由调用数加本地共享专家调用数计计算量，每卡读一遍本地专家权重。DiT 计一个完整块的线性层和全局注意力。三种负载的绝对时间不能直接当作三个模型的端到端性能排名。

每卡假设有 160 GB HBM，预留 16 GB 给运行时。Dense 均分 Backbone，MoE 只切路由专家，其余权重复制。两个模型额外的 80B N-gram 表留在主机，融合投影计入 Backbone。DiT 复制生成模块权重，条件特征预先给定。容量筛选只检查权重预算，不保证特定框架的缓存和工作区一定放得下。

以 MoE 为例，每个路由专家有 $3\times6144\times2176=40{,}108{,}032$ 个参数。设 Backbone 有 $N_b=501{,}384{,}950{,}784$ 个参数，其中路由专家合计 $N_r=48\times256\times40{,}108{,}032$，每卡 BF16 权重为

$$
D_{\mathrm{rank}}=2\left(N_b-N_r+\frac{N_r}{P}\right)\ \mathrm{B}.
$$

四卡超出预算，八卡每卡约 130.65 GB。

每批 1024 个 token，按序号对 $P$ 取余分给各 Rank，专家按编号连续放置。均匀模式无放回抽 16 个专家。热点模式中，每个 token 有一半概率先选定编号 0 至 7 的专家，再从其余专家补足 16 个，否则仍均匀抽样。同一批次在不同拓扑和规模下复用专家选择。

取种子 6400 至 6499，各生成一批。默认工作点和上方的八卡 EP 对照表使用首批。

切到 Batch Completion P99 曲线，实验使用 100 批独立抽样，每批所有 token 在 Combine 后同步结束，按第 99 个有序批次取值。八卡均匀与热点模式分别得到 1066.68 和 2054.12 μs。共 102,400 个 token，模型没有超时和失败。相同批内的完成时间完全相同，独立样本只有 100 个，不能把这个统计量当作异步服务的单请求尾时延。

强扩展效率以本组扫描中首个通过容量筛选的规模 $P_0$ 为基准，EP 从 8 卡起，其余从 4 卡起。把各通信阶段相加，再扣除与计算重叠的时间，每段额外计 0.5 μs 同步开销。

$$
\begin{aligned}
T_{\mathrm{layer}}&=T_{\mathrm{compute}}+T_{\mathrm{comm}}
-T_{\mathrm{overlap}}+T_{\mathrm{sync}},\\
\eta(P)&=\frac{T(P_0)P_0}{T(P)P}.
\end{aligned}
$$

Dense 和 EP 采用串行基线。DiT 只允许前 $P-1$ 块的注意力计算与通信重叠，重叠量取二者较小值。堆叠条里重叠部分占用一次墙钟时间。所有数值均为假设条件下的架构估计，未使用产品实测性能。

:::

将仿真与设备测量对照时，可以先固定 GPU 对和方向，预热映射，再分别测链式依赖读、并发读和大块写。链式读让下一次请求依赖上一次返回值，用来估计单次往返。并发读逐步增加在途数，记录带宽开始饱和的位置。大块写在目标端确认最后一行可见后停止计时。最后把同样的大块写改为多源汇入一个目标，若发送端合计带宽不再增长，就去核对接收计数和出口占用。这样能把启动、窗口和竞争三种限制分开验证。两项实验的[离线包](labs/scale-up.zip)保留了相同的模型参数、流量矩阵、结果和复算代码。

## 总结与思考

开头那一行 12 KB 数据占用链路的 48 ns，只解释了它在一段链路上要传多久。B 何时能启动专家，还取决于缓冲区所有权、写入与通知的顺序、写通道能否及时拿到信用，以及另外七颗芯片把多少行同时送到了 B。选择 Scale-Up 规模时，可以从下一段计算必须等到的那份数据出发，先画出发送矩阵，再追到最忙的端口和物理边。若时间消耗在几十轮短消息上，就该检查 TP 边界和轮次。若总流量相近而某一列特别重，就该先检查专家放置。若传输大多与计算重叠，真正需要守住的是每轮还能用于重叠的计算时间。[6.5 节](../05-NVLink/section.qmd) 和 [6.6 节](../06-OpenScaleUp/section.qmd) 将沿这些约束考察具体互联的实现。

## 参考与引用

1. []{#ref-1}**产品报道** ServeTheHome，[MI300 发布实拍](https://www.servethehome.com/amd-instinct-mi300-is-the-chance-to-chip-into-nvidia-ai-share/)及 [SC23 展会实拍](https://www.servethehome.com/giagantic-amd-apu-at-sc23-meet-the-amd-mi300a-and-mi300x/2/)，2023
2. []{#ref-2}**白皮书** AMD，[AMD CDNA 3 Architecture](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf#page=16)，图 9，八卡 MI300X 节点
3. []{#ref-3}**平台架构** NVIDIA，[Introducing NVIDIA HGX H100](https://developer.nvidia.com/blog/introducing-nvidia-hgx-h100-an-accelerated-server-platform-for-ai-and-high-performance-computing/)，2022，题图及图 1
4. []{#ref-4}**硬件指南** NVIDIA，[DGX Grace Blackwell Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)，DGX GB200 的机柜正面及计算、交换托盘俯视图
5. []{#ref-5}**系统指南** NVIDIA，[Understanding Your Grace-Blackwell Systems](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/system.html)，NVIDIA GB200 NVL Multi-Node Tuning Guide
6. []{#ref-6}**硬件指南** NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)，NVIDIA DGX H100/H200 User Guide
7. []{#ref-7}**编程指南** NVIDIA，[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#peer-to-peer-memory-access)，12.8.0
8. []{#ref-8}**接口文档** NVIDIA，[Memory Ordering](https://docs.nvidia.com/nvshmem/api/latest/gen/api/ordering.html)，NVSHMEM APIs
9. []{#ref-9}**接口文档** NVIDIA，[Signaling Operations](https://docs.nvidia.com/nvshmem/api/latest/gen/api/signal.html)，NVSHMEM APIs
10. []{#ref-10}**白皮书** Nathan Kalyanasundharam，[Introducing UALink 200G 1.0 Specification](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL_UPDATED.pdf)，UALink Consortium，2025
11. []{#ref-11}**技术规范** Ultra Accelerator Link Consortium, Inc.，[UALink_200 Rev 1.0 Specification](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink200_Specification_v1.0_Evaluation_Copy.pdf)，Evaluation Copy，2025
12. []{#ref-12}**节点架构** AMD，[AMD Instinct MI300 series microarchitecture](https://github.com/ROCm/legacy-rocm-build/blob/63fd8390bf645ae3c0c715537025137127f892e3/docs/reference/gpu-arch/mi300.md)，ROCm 文档，[八卡原图](https://github.com/ROCm/legacy-rocm-build/blob/63fd8390bf645ae3c0c715537025137127f892e3/docs/images/shared/mi300-node-level-arch.png)
13. []{#ref-13}**架构白皮书** NVIDIA，[NVIDIA DGX Station: AI Workstation for Data Science and Research Teams](https://www.nvidia.com/content/g/pdfs/dgx-station-wp.pdf)，WP-V01
14. []{#ref-14}**技术文章** 昇腾社区，[HCCL集合通信算法开发Hello World示例（超详细）](https://www.hiascend.com/developer/techArticles/20240903-1)，2024
15. []{#ref-15}**技术文章** Mark Harris，[NVIDIA DGX-1: The Fastest Deep Learning System](https://developer.nvidia.com/blog/dgx-1-fastest-deep-learning-system/)，NVIDIA Technical Blog，2017
16. []{#ref-16}**会议论文** Norman P. Jouppi 等，[TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://doi.org/10.1145/3579371.3589350)，ISCA 2023
17. []{#ref-17}**硬件文档** Google Cloud，[TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p)
18. []{#ref-18}**模拟器文档** gem5，[Garnet 2.0](https://www.gem5.org/documentation/general_docs/ruby/garnet-2/)
19. []{#ref-19}**技术文章** Ashraf Eassa、Alex Ishii、Ryan Wells，[Upgrading Multi-GPU Interconnectivity with the Third-Generation NVIDIA NVSwitch](https://developer.nvidia.com/blog/?p=53977)，NVIDIA Technical Blog，2022
20. []{#ref-20}**系统指南** NVIDIA，[NVIDIA Fabric Manager](https://docs.nvidia.com/hgx-platforms/fabric-manager-user-guide/index.html)
21. []{#ref-21}**论文** Mohammad Shoeybi 等，[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)，2019，arXiv:1909.08053
22. []{#ref-22}**期刊论文** William Fedus、Barret Zoph、Noam Shazeer，[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)，JMLR，2022
23. []{#ref-23}**会议论文** William Peebles、Saining Xie，[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)，ICCV 2023
24. []{#ref-24}**论文** Hao Liu、Matei Zaharia、Pieter Abbeel，[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)，2023，arXiv:2310.01889
