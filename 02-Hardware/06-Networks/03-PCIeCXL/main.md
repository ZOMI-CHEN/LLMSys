<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.3 PCIe 与 CXL 互联架构 (DONE)

一台八卡服务器正在恢复训练。四张 GPU 同时从主机内存加载各自的权重分片，另外四张已经开始交换激活值。每张卡都接在 PCIe 5.0 x16 插槽上。测量时，前四张卡各自只能读到十几 GB/s，后四张卡中却有两对能同时跑到每对五十多 GB/s。这样的读数是否矛盾？

先把它当作一道拓扑题。沿着数据走一遍，找出哪几张卡在争用同一个端口，就能解释这组假设读数。接下来再把权重换成长上下文推理的 KV Cache。此时，即使传输路径完全相同，加载一次和每生成一个 token 都要读取一次，对系统的要求也相差很远。

## PCIe 互联架构

[6.2 节](../02-PhysicalLayer/section.qmd) 从物理通道推到了链路速率。要把这个速率换算成 Tensor 的传输时间，还需要知道由谁发起读写、每次能请求多少数据、返回的数据怎样进入加速器。

### 节点内部互联与拓扑

在 @fig-server 中，两颗 CPU 分别连接本地 DRAM。处理器一侧的 Root Complex（RC，根复合体）把处理器和内存子系统接入 PCI Express（PCIe）层级。一个 RC 可以有多个 Root Port（RP，根端口），每个 RP 向下引出一条独立链路。图中每侧只画出一个 RP，它连接交换芯片朝向主机的上行端口。交换芯片再通过多个下行端口连接终端设备（Endpoint）。GPU、NPU、网络接口卡（NIC）、DPU 和 NVMe SSD 都可以是终端设备。

![双路八卡教学拓扑。每侧四张 GPU、一张网卡和一块 SSD 共用一条通往主机的 x16 链路](images/server.png){#fig-server width=100%}

沿左半边看，GPU 0 加载 CPU 0 本地的权重时，数据依次经过内存控制器、RC、RP、Switch 0 和 GPU 的 PCIe 控制器，最后进入高带宽内存（HBM）。把目标换成 GPU 3，最后一段链路变了，RP 到 Switch 0 这一段没变。若改从 CPU 1 的 DRAM 取数，还要经过图上方的处理器间互联。非一致内存访问（NUMA）带来的远近差异，在 DMA 读取主机页时同样存在。

“上行端口”描述端口在树中的位置。主机到设备（H2D）的数据通过这个端口**向下**传输，设备到主机（D2H）的数据则向上。PCIe 是全双工链路，两个方向可以同时工作。统计多卡流量时，应当为每个方向各记一笔。

真实机器上，四张卡未必共用一个根端口。对照 NVIDIA DGX A100 的[整机原图](https://docs.nvidia.com/dgx/dgxa100-user-guide/dgxa100-user-guide.pdf#page=22) [[1]](#ref-1)，沿每颗 CPU 向下能找到两条通向 GPU 交换芯片的分支。@fig-branches 按这四个局部连接域重新分组。每组两张 GPU、两张网卡和 NVMe 共用一颗交换芯片。图中只数连接这些分支的根端口，整机还有其他 I/O 连接。

![DGX A100 的四组 PCIe 连接。依据用户指南第 14 页整理，省略独立的 NVLink 与 NVSwitch 网络及管理连接](images/branches.png){#fig-branches width=100%}

先选一张 GPU 和同组 NIC。若两端允许对等访问，网卡取走梯度时可以在这一组内完成转发。换成同一颗 CPU 下另一组的 NIC，数据就可能上行至根复合体再下行，甚至需要主机暂存。换到另一颗 CPU 一侧，还要检查跨处理器路径。给训练进程绑定网卡时，值得先确认这三种位置关系。

### PCIe 控制器与事务传输 {#pcie-协议栈与事务传输}

一块激活值从计算核心送往另一张卡，经过的第一段互联通常在芯片内部。以 @fig-chiplet 的双 Die 加速器为例，AI Core 先把结果写进本地缓冲区。生产者发布就绪信号后，搬运引擎按描述符读出数据，向目标卡的映射窗口发起写入。图中两条路径在 I/O Die 分开，一条通向本地内存控制器，另一条通向封装外的交换芯片。若源数据已在 I/O Die 一侧的 HBM，且搬运引擎也放在那里，跨 Die 的可能只有命令和状态，不能把整个 Tensor 一律计入跨 Die 流量。

![教学用 Chiplet 加速器。左侧产生事务，右侧连接内存和外部端口。虚线支路要求系统支持相应的 CXL 访问](images/chiplet.png){#fig-chiplet width=100%}

这里要区分**事务接口和输送事务的网络**。AXI4 把读地址、读数据、写地址、写数据和写响应分成五个通道。片上网络（Network on Chip，NoC）可以把这些通道上的事务封装起来，送往不同目标，再把响应送回。若计算单元可以长期缓存对方的数据，还要有人跟踪副本和写权限。AMBA CHI 这类一致性协议提供探查、响应和数据交互。普通 AXI 接口上的一次读写握手本身没有提供这组能力。

**封装边界在哪里？** Synopsys 的 UCIe 协议栈 [[2]](#ref-2) 把跨 Die 传输分成三层。@fig-ucie 顶层有三个入口。协议层通过 FDI 连接 Die-to-Die Adapter，适配器再经 RDI 连接 PHY。适配器按协商模式处理复用、链路管理及适用的检错和重试。封装内链路有自己的流控和恢复范围，外部 PCIe 对端不能靠这里的一次成功传输来确认收到数据。

![Synopsys 白皮书 Figure 3。Streaming、CXL 和 PCIe 共享 UCIe 适配器与物理层](images/ucie.png){#fig-ucie width=54%}

Synopsys UCIe Controller IP [[3]](#ref-3) 支持通过 Streaming 适配 AXI、CXS 或 CHI C2C，也支持 PCIe 与 CXL 协议流量。沿 @fig-partition 上下两条路径各走一次，就能看到**同一次读请求由哪颗 Die 负责跟踪**。

![两种教学划分。箭头沿出站请求方向从左上走到右上，响应反向返回](images/partition.png){#fig-partition width=94%}

- **A，桥在 I/O Die。** Compute Die 的适配器把 AXI 地址、属性、ID 和必要的数据封装到 Streaming 上，对侧恢复事务，交给 I/O Die 的桥。发往 PCIe 的请求到这里才获得 Tag。若要跨 Die 保持一致性，可由两端匹配的 CHI C2C 网关传递一致性消息，保留探查与响应所需的状态。
- **B，协议处理前移。** Compute Die 先生成 PCIe 或 CXL 协议流量，经 UCIe 交给 I/O Die 的适配逻辑，后者处理外部链路与 PHY。若读请求在计算侧分配 Tag，相应的完成信息也必须送回计算侧。具体在哪一端终止链路、怎样分配缓冲和信用，需要两侧共同约定。

两种划分都可以实现同一个软件接口，芯片调试时观察的计数器却不同。A 可以比较跨 Die 的 AXI 突发数和外部读请求数，B 则要看已经分包的协议流量。这里采用通用设计举例，封装和 PHY 见 [5.10 节](../../05-Chips/10-Chiplets/section.qmd)。

**从主机读回 4 KB。** 假设 GPU 0 的直接内存访问引擎（DMA Engine）要把主机中一段连续的 4 KB 数据读入 HBM。提交操作之前，系统已经分配好源缓冲区，建立 DMA 地址映射，设备拿到自己能使用的地址。启用 IOMMU 时，这个地址可以是 I/O 虚拟地址，由平台完成翻译和权限检查。CPU 还需要一种通知设备开始工作的方式。枚举 PCIe 设备时，系统通过基址寄存器（BAR）配置设备暴露的地址窗口，驱动可将其中的寄存器映射到 CPU 地址空间，以内存映射 I/O（MMIO）写入门铃。

观察 AMD PG194 的 [Figure 1 原图](https://www.xilinx.com/support/documents/ip_documentation/axi_pcie3/v3_0/pg194-axi-bridge-pcie-gen3.pdf#page=8) [[4]](#ref-4)，从左侧 AXI4 总线出发有三条不同的路。上方 AXI4-Lite 接寄存器块，中间 Slave Bridge 接受片内主设备发出的访存请求，下方 Master Bridge 则把收到的 PCIe 请求变成对片内地址的访问。这里的 Master 和 Slave 是从 AXI 侧命名的。因此，若 GPU 采用这种桥，主动读主机内存时走的是中间的 Slave Bridge。这个 IP 展示了桥的分工，下面的位宽和拆包参数单独设定。

@fig-layers 把发出命令之后的工作分为三层。为看清两端的分工，图中省略了交换芯片。实际经过交换芯片时，每一跳都有自己的物理层和数据链路层，读事务的请求方与完成方仍然是图中两端。

![GPU 主动读取主机内存。蓝色请求和绿色数据完成包方向相反，链路确认和重放逐跳进行](images/layers.png){#fig-layers width=95%}

1. DMA 引擎取出描述符，经片上互联（NoC）向 PCIe 控制器提交地址和长度。事务层拆分请求，分配 Tag，把地址、请求方标识和 Tag 等写入 Memory Read 事务层包（TLP）。
2. 交换芯片按地址转发请求。主机侧检查地址映射和访问权限，通过平台的一致性与内存子系统取得数据。若最新副本在 CPU 缓存中，支持 I/O 一致性的平台可以从缓存取得数据。
3. 完成方返回一个或多个带数据的完成包（Completion with Data，CplD）。交换芯片按请求方标识把包送回 GPU。控制器根据 Tag 找到在途事务，结合返回的地址低位、剩余字节数等信息把数据送到正确位置。
4. 接收缓冲区经片上互联向 HBM 控制器写入数据。DMA 引擎在满足完成条件后更新状态。消费这个 Tensor 的计算任务还要遵守设备规定的同步关系。

读请求 [[5]](#ref-5) 需要等待 Completion，属于 Non-Posted 事务。反过来，GPU 也可以把计算结果连同目的地址装进 Memory Write（MWr）发往主机。这种 Posted Write 无须等对端为每次写返回事务层完成包。链路层确认只能说明相邻接收端收到了相应数据，不能据此断言另一颗处理器上的线程已经可以安全消费结果。生产者写数据、发布完成标志和消费者读取之间仍有顺序要求。

还有两个容易混淆的等待条件。**流控信用（Credit）**代表接收侧可接纳的包头和数据空间。发送端按事务类别检查额度，接收端释放空间后再通告更新。**重放缓冲区（Replay Buffer）**则在发送侧保留尚未确认的内容，供出错后重传。在传统非 FLIT 模式下，接收端检查链路序号和 LCRC，通过 ACK/NAK 等机制协助恢复。FLIT 模式把保护和重放的粒度改到固定长度的传输单元。信用耗尽时，即便没有误码，发送端也得暂停。

回到 4 KB 的读操作。最大读请求长度（MRRS）约束单个请求能索取多少数据，最大有效载荷（MPS）约束一个携带数据的 TLP 能装多少。设地址按 4 KB 对齐，MRRS 为 512 B，MPS 为 256 B，且每次按上限打包。GPU 发出 8 个读请求，主机返回 16 个 CplD。若改为等量的 Posted Write，可以用 16 个 MWr 送完。实际还要看地址对齐、请求不可跨越的 4 KB 边界、读完成边界及完成方的拆分策略。把 MRRS 调大一倍，完成包数量未必减少。

现在把这 8 个请求接回 AXI。@fig-burst 左侧是一次从 4 KB 边界开始的递增突发。AXI4 数据宽度取 256 bit，每拍 32 B，`ARSIZE=5` 表示每拍 $2^5$ B，`ARLEN=127` 表示 128 拍。一个 `ARID` 对应的这次突发正好覆盖 $128\times32=4096$ B。桥若同时发出全部读请求，就需要 8 个可区分的在途 Tag。

![4 KB 读取的请求与返回。虚线表示桥内保存的关联状态，右侧从下往上读](images/burst.png){#fig-burst width=96%}

对照传统 TLP 的[读请求头格式](https://cdrdv2-public.intel.com/654377/ug_pci_express_10_1.pdf#page=301) [[6]](#ref-6)，地址决定去向，Requester ID 标识谁在等数据，Tag 区分该请求方尚未完成的多次读取。桥可以为每个 Tag 记录原 AXI ID、突发内偏移和待收字节数。例如第 3 个请求对应偏移 1024 至 1535 B。即使它的两包数据先于第 2 个请求到齐，也只能先放进对应位置。桥须遵守 AXI 的顺序要求，用 `RID` 返回原读 ID，在最后一拍置 `RLAST`。一个 AXI ID 可以复用，不能直接拿来替代所有 PCIe Tag。

若 DMA 暂时拉低 `RREADY`，已置 `RVALID` 的返回数据要保持到握手成功。积压先消耗桥内缓冲，再可能影响后续读的发射和链路信用。写方向则分别接收 `AW` 地址和 `W` 数据，根据 MPS 与地址边界形成 MWr。AXI 的 `B` 通道返回桥侧写响应，远端 PCIe 设备并没有为每个 Posted Write 发回 Completion。

包边界到了链路层还会变化。PCI-SIG 的示例 [[7]](#ref-7) 中，@fig-flit 下方的 FLIT 10 装进了 TLP 4 和 5，TLP 7 却延续到后面的多个 FLIT。重放定位到链路传输单元，桥匹配的仍是读事务。因此 16 个 CplD 不能直接折算成 16 个 FLIT。

![PCI-SIG 教学材料第 16 页。下方分段示意 TLP 与 FLIT 边界，红叉表示链路错误](images/flit.png){#fig-flit width=100%}

### PCIe 链路带宽与传输效率

链路上有三种值得分开计量的带宽。$B_{\mathrm{raw}}$ 是按标称传输速率得到的单向原始带宽，$B_{\mathrm{link}}$ 是扣除线路编码或固定封装后可供事务使用的上限，$B_{\mathrm{payload}}$ 只计应用需要的有效数据。令 $R$ 为每 Lane 标称 GT/s 数值，$w$ 为 Lane 数，按 PCIe 公布的传输速率口径，有

$$
B_{\mathrm{raw}}=\frac{Rw}{8},\qquad
B_{\mathrm{link}}=B_{\mathrm{raw}}\eta_{\mathrm{link}},\qquad
B_{\mathrm{payload}}\le B_{\mathrm{link}}\eta_{\mathrm{TLP}}.
$$

带宽用十进制 GB/s，$1\ \mathrm{GB/s}=10^9\ \mathrm{B/s}$。PCIe 6.0 和 7.0 的 GT/s 数值已经反映 PAM4 带来的比特率，不再乘 2。参考 PCI-SIG 对 FLIT 的说明 [[8]](#ref-8)，下表把常见的 x16 单向标称值和能留给 TLP 的空间并列，便于辨别资料中的统计口径。

| PCIe | 每 Lane（GT/s） | 原始单向（GB/s） | 扣除的固定开销 | TLP 空间上限（GB/s） |
|:--|--:|--:|:--|--:|
| 3.0 | 8 | 16 | 128b/130b | 15.75 |
| 4.0 | 16 | 32 | 128b/130b | 31.51 |
| 5.0 | 32 | 64 | 128b/130b | 63.02 |
| 6.0 | 64 | 128 | 256 B FLIT | 118 |
| 7.0 | 128 | 256 | 256 B FLIT | 236 |

在 64 和 128 GT/s 下，一个 256 B FLIT 中有 236 B 用来容纳 TLP，另有 6 B 链路层载荷、8 B CRC 和 6 B 前向纠错（FEC）信息。接收端先尝试纠错，再用 CRC 检错，必要时重放。TLP 可以跨 FLIT，一个 FLIT 也能容纳多个 TLP 的内容。236 B 里面仍然有包头、可能的填充和其他非应用字节。PCI-SIG 发布的 7.0 规范给出的 x16 双向合计 512 GB/s，对应上表最后一行的两倍原始单向值。具体服务器能协商到哪一代、多少条 Lane，取决于整条路径的产品支持和部署情况。

在非 FLIT 链路上，若把一个数据包的固定开销合计为 $H$ 字节，数据为 $P$ 字节，连续满包时可粗估 $\eta_{\mathrm{TLP}}=P/(P+H)$。仅作敏感性分析，取 $H=20$ B，$P$ 从 64 B 提到 256 B，效率就从 76.2% 提到 92.8%。这个算例没有计入周期性的链路维护、反向请求、流控停顿和重传。短包尤其容易受包处理速率限制。

外部端口加宽后，片内能否跟上？设单方向 AXI 数据通道宽 $W$ bit，时钟 $f$ Hz，能并行工作的通道数为 $k$。每条通道每拍传一次，理想上限为 $B_{\mathrm{AXI}}=Wfk/8$ B/s。若每段都要通过同一份有效数据，且各段能流水工作，则

$$
B_{\mathrm{eff}}\le\min\left(
B_{\mathrm{NoC,compute}}, B_{\mathrm{AXI}}, B_{\mathrm{UCIe}},
B_{\mathrm{NoC,IO}}, B_{\mathrm{external}}, B_{\mathrm{target}}
\right).
$$

只把数据确实经过的段列入最小值。各段按同方向的有效数据计，AXI 握手有空拍时还要乘实际占用率。512 bit、1 GHz 的单通道理想带宽为 64 GB/s，恰好等于 Gen5 x16 原始单向速率，只及 Gen6 x16 的一半。即使把通道增到两条，若 UCIe 只分到 64 GB/s，瓶颈也只是移到了封装内。

即使数据包够大，读带宽还可能卡在**在途字节数**上。若每个请求平均取回 $Q\le\mathrm{MRRS}$ 字节，从发出到相应请求资源可复用的平均时间为 $RTT$，最多有 $N$ 个请求在途，那么一个往返周期内最多周转 $NQ$ 字节。令 $B_{\mathrm{eff}}$ 表示没有读窗口限制时的持续有效带宽，则

$$
B_{\mathrm{read}}\lesssim\min\left(B_{\mathrm{eff}},\frac{NQ}{RTT}\right),\qquad
N_{\min}=\left\lceil\frac{B_{\mathrm{eff}}RTT}{Q}\right\rceil .
$$

例如 $B_{\mathrm{eff}}=55$ GB/s，$RTT=0.5$ μs，链路要维持 27,500 B 在途。每次读 512 B，至少需要 54 个请求。32 个请求只能支撑 32.768 GB/s。可用 Tag 数 [[5]](#ref-5)、DMA 队列、完成缓冲空间以及请求发射速率中的任何一项都可能限制这个窗口。写入也会受信用和缓冲约束，但不需要靠读请求的 Tag 周转来供数。

对于一次大小为 $S$ 的独立传输，再加上提交、启动和首批数据返回等固定开销 $\alpha$。用 $B_\infty$ 表示该方向最终能维持的稳态吞吐，读方向取上述两项的较小值，写方向在本例中取 $B_{\mathrm{eff}}$。于是

$$
T(S)=\alpha+\frac{S}{B_\infty},\qquad
B_{\mathrm{app}}(S)=\frac{S}{T(S)}
=\frac{B_\infty}{1+\alpha B_\infty/S}.
$$

当 $S=\alpha B_\infty$ 时，固定开销恰好等于数据传输时间，应用吞吐达到稳态的一半。要达到 90%，块长需增至 $9\alpha B_\infty$。这里 $\alpha$ 只计一次，$RTT$ 用来估算稳态窗口，不再为每个读包串行加一次往返。该近似忽略了首尾不满批和短传输的离散效应。

下面的实验把 4.0、5.0、6.0 x16 的持续有效带宽分别设为 28、55、112 GB/s，均为教学输入。除厂商标称容量外，本节数据块与缓存容量按 $1\ \mathrm{KB}=1024$ B、$1\ \mathrm{MB}=1024$ KB、$1\ \mathrm{GB}=1024$ MB 换算。先观察默认 4 KB 的读操作，再把在途请求从 32 调到 128，最后切换成写操作。

<iframe src="labs/lab.html?link" title="AXI 与 UCIe 带宽匹配、PCIe 读窗口及事务分段" width="100%" height="1390" style="border:0"></iframe>

默认两条 512 bit 通道在 1 GHz 下并行，UCIe 也有 128 GB/s 可用。此时 5.0 和 6.0 的数据块吞吐曲线重合。两条链路同受 32.768 GB/s 限制，4 KB 传输用时约 $1+0.125=1.125$ μs，应用吞吐仅为 3.64 GB/s。放宽窗口后，两代链路在大块端才拉开距离。若把应用改成连续异步提交，多个小块还可能分摊启动成本，此时需要测整个队列的完成时间。

再选 Posted Write 和 1 MB，把时钟保持在 1 GHz，512 bit 通道从两条减到一条。Gen6 的稳态上限从 112 降到 64 GB/s，Gen5 仍受 55 GB/s 限制。接着把 UCIe 降到 32 GB/s，两者就再次重合。实验假设两侧 NoC 与目标足够快，另列一条经过相同片内接口的 CXL.mem 带宽对照，只比较通路供数能力，不套用 PCIe 的 MRRS 和 Tag 窗口。

## PCIe 交换与设备间互联

现在把一张 GPU 换成四张。单卡的请求窗口都足够深，仍可能只有一张卡的总吞吐。原因要从交换芯片怎样选择出口说起。

### PCIe Switch 芯片微架构 {#pcie-switch-硬件架构}

普通透明交换配置下，主机枚举到的是一组相连的 PCI-to-PCI 桥。上行端口连接根端，下行端口各自引出新的总线层级。枚举时建立的桥窗口告诉交换芯片，哪些地址属于某个下行子树。来自 GPU 0 的内存写如果命中 GPU 1 的对等窗口，且转发策略允许，就可以从另一个下行端口送出去。访问主机内存则通常走上行。配置请求和返回的完成包还会用到总线、设备和功能标识。

**跟踪一份从 GPU 0 写往 GPU 7 的 Tensor。** 在 Marvell Structera S 50256 [[9]](#ref-9) 上，假设两张卡分别接到 @fig-fabric 左侧最上和最下的 x16 口。GPU 0 把 Tensor 拆成一串 MWr。即使 CPU 此后完全不参与搬运，每个包仍要解决三个问题，即能否接收、送到哪里、什么时候能发。

![Marvell Structera S 50256 的芯片功能框图。两侧为端口与包处理单元，中央为共享存储、调度和服务模块](images/s50256.png){#fig-fabric width=70%}

1. **入口与路由。** 在 PPL0（Port Logic）一侧，GPU 0 依据相邻端口通告的 Posted Header 和 Posted Data 信用发送。与入口相连的 PPU0（Packet Processor Unit）对应包处理功能。交换芯片要根据地址窗口、分区和转发策略确定目标为端口 7。另一张 GPU 即使发出同样长度的包，目标地址不同，排队的位置也会不同。
2. **缓冲与调度。** 端口 7 忙时，需要有地方保存等待的包。图中的 MMF（Shared Multi-bank Memory Fabric）把共享缓冲分成多个存储体，便于不同端口并行存取。多个访问集中在同一存储体时，内部带宽也可能成为约束。虚拟输出队列（VOQ）按目标出口区分待发工作。若 GPU 0 紧接着还有一包发往空闲的 NIC，调度器 SCH 可以在顺序规则允许时先选这条队列，减轻队首阻塞。
3. **出口与背压。** 端口 7 一侧的 PPU7、PPL7 对应发往 GPU 7 的处理与链路接口。即便调度器已选好数据，出口也要有对端授予的信用。GPU 7 暂停接收，相关队列就会积压，入口释放缓冲并返还信用的速度随之下降。再加一张卡同时写 GPU 7，两条流最终仍要分同一个出口。

图中还有中央服务单元 CSU 和中央管理单元 CMU。I²C、UART、Flash 与调试接口接在管理侧。产品简报给出的是功能分工，没有给出每个包在 MMF 的读写次数、仲裁算法或精确流水级数，也没有依据把 CSU 或 CMU 画成所有 Tensor 必经的处理器。

这也解释了为什么“内部无阻塞”和“主机侧超售”可以同时成立。无阻塞描述内部能否承载符合端口限制的并发连接，多个源争用同一个出口仍受出口线速限制。对主要访问主机的负载，可用同一方向的下行总需求与主机上行容量之比估算超售程度。若只知道规格，可用下行端口容量之和替代需求，得到最坏满载比。

厂商资料往往同时给出 Lane 数、可配置端口数和应用拓扑。以 @fig-pex [[10]](#ref-10) 为例，上图的两颗 PEX88000 分别接入主机，下图则在 GPU 和 NIC 所在的下层交换芯片与上层之间增加了交叉连接。多主机下还需要配置设备归属和 I/O 共享关系，不能按一棵透明桥树任意选路。

![Broadcom PEX88000 的多主机 I/O 共享与多级交换应用，产品简报 Figure 3](images/pex.png){#fig-pex width=55%}

**管理面如何改变数据面的可达性？** Broadcom PEX89000 [[11]](#ref-11) 在 Base 模式下可关闭嵌入式 Arm CPU，作为普通扇出交换芯片运行。切到 Synthetic 模式，Arm CPU 运行固件，利用片上 RAM 为各主机构造可枚举的层级，分配端口、物理功能或虚拟功能，并处理热插拔和错误事件。建立路由后，数据面硬件按配置转发 TLP，管理核无须逐包执行拷贝。

例如把 GPU 0 至 3 和一张 NIC 分给主机 A，其余设备分给 B。分区决定各自能枚举和访问的资源。两个独立的 PCIe 地址域需要通信时，可通过非透明桥（NTB）设置对端窗口及地址转换，限定允许穿越的范围。两边可以各自使用相同的总线号，不能直接把 A 的总线地址交给 B 使用。分区提供可见性边界，内部缓冲、链路和带宽配额还需分别核查。

**八张卡要用多少端口？** Astera Labs 的八卡服务器拓扑 [[12]](#ref-12) 给出了两种接法。@fig-scorpio 中一颗 320 Lane 的 Scorpio P-Series 连接八张卡。左图的 Scale-Out 网卡和 GPU 都在这颗芯片下，允许 P2P 时只过一颗交换芯片。最上方 Front-End 网卡却直接接 CPU。右图把一部分连接资源留给 SSD。

![Astera Labs 八卡应用拓扑，单颗 320 Lane 交换芯片。左右分别展示扩展互联和存储连接](images/s4.png){#fig-scorpio width=100%}

换成 @fig-dual 的两颗 160 Lane 芯片，每组四张卡仍有就近的网卡。左图两颗芯片之间没有直连，跨组流量必须另找平台允许的路径。右图增加交换芯片间连接，却要在两端各花一组端口。多张卡同时向另一组的网卡发数据时，这条连接又成为共享资源。

![Astera Labs 八卡应用拓扑，两颗 160 Lane 交换芯片。右侧方案可配置芯片间连接](images/s5.png){#fig-dual width=100%}

单独做一次 Gen5 预算。设八张 GPU、两条 CPU 连接、四张 NIC 都用 x16，八块 SSD 各用 x4，交换芯片需要 22 个端口，共计

$$
L_{\mathrm{total}}=8\times16+2\times16+4\times16+8\times4=256.
$$

这份预算恰好用完 256 条 Lane，却不能照单接到 S 50256 上。简报列出 16 个 x16 或 32 个 x8 口，没有列出这里需要的 x4 拆分。若另加存储交换芯片，SSD 就会共享新的上行。简报的最高 2 TB/s 交换容量也要与单向有效载荷分开看。单按 Gen5 原始线速相加，256 条 Lane 单向为 1024 GB/s，双向合计为 2048 GB/s。

假设找到支持该拆分的芯片，内部交换足够快，各 x16 单向有效带宽为 55 GB/s，端点与路由都允许相应操作。不同流量会先打满不同端口。

| 同时传输的内容 | 首先受限的资源 | 单向合计上限 | 均分结果 |
|:--|:--|--:|--:|
| 两个主机口各供四张 GPU | 2 个主机口 | 110 GB/s | 每卡 13.75 GB/s |
| 四对互不重叠的 GPU 单向复制 | 4 个发送口和 4 个接收口 | 220 GB/s | 每对 55 GB/s |
| 每两张 GPU 向一张 NIC 写 | 4 个 NIC 接收口 | 220 GB/s | 每卡 27.5 GB/s |

第三行若把八张卡都绑到同一张 NIC，合计就只剩 55 GB/s。改变设备亲和性可以改变满载的出口，物理 Lane 数始终没变。

如果板上器件只负责恢复信号和重新定时，例如 [6.2 节](../02-PhysicalLayer/section.qmd) 中的 Retimer，它不会为 GPU 新增一个可路由的下行子树。在服务器框图上看到中间芯片时，先看它两侧是否仍属于同一条逻辑链路，才能判断有没有新的共享出口。

### DMA 与 Peer-to-Peer 数据通路

DMA 说明设备能够主动搬运数据。数据放在哪里，取决于描述符中的地址以及平台允许的路由。以 GPU 0 上一份 64 MB 的激活值为例，若 GPU 1 要使用它，可以先写入主机暂存区，再由 GPU 1 读回。CPU 核心无须逐字节复制，但主机内存子系统仍要接收一次写、服务一次读。

@fig-paths 左边的橙色箭头各携带 64 MB，公共上行链路一上一下共承载 128 MB 有效数据。右边的绿色箭头沿交换芯片直接把数据送入 GPU 1 暴露的窗口，这种设备间转发称为 Peer-to-Peer（P2P）。两个端点各自的链路仍要承载 64 MB，省下的是主机路径上的两次传输。

![主机暂存与同一交换芯片下的直接 P2P。箭头只追踪数据，不画反向读请求](images/paths.png){#fig-paths width=95%}

假定这里的 64 MB 为 $64\times2^{20}$ B，每段有效带宽均为 55 GB/s，忽略启动开销。一整块写完才开始读，约需 $2\times 1.22=2.44$ ms。直接转发且各跳流水工作时，理想稳态成本约为 1.22 ms。若把主机暂存区做成双缓冲，上一块向下读、下一块向上写可以同时进行，长流也可能接近单程吞吐。因此，直接路径带来的收益要同时看首块时延、主机内存流量和其他设备得到的剩余带宽。

能否走绿色路径需要逐层核验。目标设备要能暴露可访问的 BAR 窗口，两端控制器和软件要支持相应方向的访问。Linux 的 P2P DMA 文档 [[13]](#ref-13) 解释了桥层级如何影响可达性。桥上的访问控制服务（ACS） [[14]](#ref-14) 可能把对等请求重定向到上游。IOMMU 的映射、隔离域和设备对地址翻译的支持决定源设备能否使用目标地址。跨越 Root Port 甚至跨 Socket 的 P2P 还依赖平台是否支持转发。重定向经过 RC 与显式写入主机暂存区是两种不同的情况。Linux 对无法确认的跨桥路径会采取保守策略。

把右端 GPU 换成 NIC，就能追踪 GPUDirect RDMA [[15]](#ref-15) 在节点内的部分。发送时，NIC 可以发出 PCIe 读请求，从已注册的 GPU 缓冲区取得数据。接收时，NIC 可以直接向相应显存窗口写入。此时网卡的读并发度、GPU 对端读能力和二者之间的桥都可能限制带宽。可直达的内存仍需要明确的同步，例如 GPU 消费数据前要确认外部写入已按平台规定可见。P2P 路由本身没有授予双方对同一缓存行的一致性所有权。

同样地，GPUDirect Storage [[16]](#ref-16) 在受支持的本地读路径上，可让 NVMe 控制器把数据经交换芯片送入 GPU 缓冲区，减少经过 CPU 暂存区的拷贝。文件系统、存储驱动、对齐方式和拓扑都可能改变最终路径。判断权重加载是否受益，应比较相同文件、相同读粒度下的 GPU 到数时间和主机内存流量。

### 多加速器拓扑与性能瓶颈 {#多加速器拓扑与带宽瓶颈}

@fig-trees 每个子图都连接四张卡。左上角用四个 x16 根端口直连，占用主机 64 条 Lane。右上角把主机端压缩到 16 条 Lane。左下角分成两个 NUMA 域，若页都分配在 CPU 0 一侧，右侧两卡需要越过处理器间互联。右下角的两组 GPU 可以分别就近交换，跨组数据则必须经过上层交换机。

![四种四卡连接方式。橙色标出可能发生争用的公共链路](images/trees.png){#fig-trees width=98%}

只看右上角。四张 PCIe 5.0 x16 卡同时读取主机数据，若上行也是同代 x16，端口容量比为 $4:1$。编码后主机到 GPU 的总上限约为 63.02 GB/s，均分约 15.75 GB/s。换用前面 55 GB/s 的持续有效带宽，均分就只有 13.75 GB/s。现在把另外一侧的四张卡分成两对，分别从 GPU 4 发往 5、从 GPU 6 发往 7。若交换机内部无阻塞且允许本地 P2P，两对各跑 55 GB/s 也不会占用 CPU 侧上行。这就解释了开篇的读数。

对任意拓扑，把每一跳拆成两条有向边。记流 $f$ 经过的边集合为 $P_f$，有效速率为 $b_f$，边容量为 $C_e$。所有可行的同时传输都满足

$$
\sum_{f:e\in P_f} b_f \le C_e,\qquad
U_e=\frac{\sum_{f:e\in P_f} b_f}{C_e}.
$$

若一次交换中每条流携带 $D_f$ 字节，忽略启动和依赖，仍有一个无法突破的时间下界

$$
T_{\mathrm{round}}\ge
\max_e\frac{\sum_{f:e\in P_f}D_f}{C_e}.
$$

这个下界特别适合检查 MoE 路由矩阵。先按专家放置把 token 计数换成有向字节数，再把同一条边上的字节累加。若多个专家集中到同一张卡，最紧的约束可能从组间链路转移到这张卡的接收端口。

下面的实验考察持续发送的长流，每条 PCIe 链路每方向 55 GB/s，双 CPU 的 Socket 间链路每方向假定为 32 GB/s，主机内存和交换芯片内部没有额外瓶颈。假定所选路径均允许转发，所有 GPU 共用一张 NIC。在“本地 H2D”模式下，一条共享上行供给 $n$ 张卡时每卡分得 $55/n$ GB/s，两条独立上行各供一半时为 $110/n$ GB/s。若改用“CPU 0 供数”，另一半卡还要共享 32 GB/s 的处理器间链路。

程序按最大最小公平原则分配速率，先让所有流等速增长，某条边满载时固定经过它的流，其余流继续增长。核心一步可以写成下面的 Python 代码，`paths[i]` 给出第 $i$ 条流经过的有向边。

```python
from collections import Counter

def next_increment(paths, active, capacity, used):
    count = Counter(e for i in active for e in paths[i])
    return min((capacity[e] - used.get(e, 0)) / n
               for e, n in count.items())
```

长流能跑满，不保证小消息能及时到达。令 $H$ 为沿途经过的交换芯片数（Switch Hop），$t_i$ 为第 $i$ 跳的固定转发开销，$q_i$ 为它等待出口的时间。若沿途可以流水转发单向消息，最后一个字节到达的时间可近似为

$$
T_{\mathrm{msg}} \approx t_{\mathrm{src}}+
\sum_{i=1}^{H}(t_i+q_i)+\frac{S}{B_{\mathrm{path}}}+t_{\mathrm{dst}}.
$$

直通转发（Cut-through）允许读出路由信息后就启动下一跳。存储转发（Store-and-forward）要等一整个包，首包每跳还要等相应的收包时间。多包流水时不能把整个 Tensor 的 $S/B$ 重复加到每一跳。若做非流水读，还需另计反向请求与等待完成的开销。

实验下方单独扫描 1 至 3 跳，固定端点合计 0.5 μs、每跳转发 0.1 μs，先令排队为零。55 GB/s 下，64 B 从一跳的 0.601 μs 增至三跳的 0.801 μs，256 KB 则从 5.366 增至 5.566 μs。多出的 0.2 μs 相同，对短控制消息的影响大得多。将排队调到每跳 0.5 μs，三跳还要多等 1.5 μs。这里的等待是外部输入，仅凭稳态利用率无法推算突发到达时的队长。

先选两级交换、八卡全互发，观察矩阵中同组与跨组的色差。再切换到单级交换，或让 GPU 0 单独向末卡发送。链路图反映当前流量，矩阵始终保留全互发作为对照。单级八卡方案加一张 NIC 和一个主机口，正好用掉 $10\times16=160$ 条 Lane。把卡数改成 16，需求就增至 288 条，已经超过单颗 S 50256 的预算。此时曲线代表假想的更大交换芯片。

<iframe src="labs/lab.html?topo" title="PCIe 拓扑负载、全互发矩阵与逐跳时延" width="100%" height="1300" style="border:0"></iframe>

八卡分成两组时，每个方向有 $4\times4=16$ 条流穿过同一条 55 GB/s 的组间链路，跨组每流分到 $55/16=3.4375$ GB/s。每张卡有四条这样的流，剩下的 $55-4\times3.4375=41.25$ GB/s 由三条组内流均分，每条 13.75 GB/s。单级无阻塞交换时，每条流为 $55/7\approx7.86$ GB/s。两个拓扑的总发送速率都能达到 440 GB/s，**最慢一条流的速度却差了一倍多**。

若每对只发等长的有限消息，组内流先结束，矩阵不再保持稳态。设每对各发 64 MB，两级拓扑每方向跨组共 1024 MB，单看这一段就至少要 19.52 ms。单级拓扑每卡发 448 MB，端口下界约 8.54 ms。单独测一对 GPU 时两台机器却都可能跑到 55 GB/s。用单对数据预测整轮时间，漏掉的正是 16 条流同时经过同一个出口的事实。

在 Linux 服务器上，可以先用以下只读命令 [[14]](#ref-14) 把实机端口和拓扑图对齐。将示例设备地址替换为实际的域、总线、设备和功能号，并沿父桥向上逐跳检查。最后两条用于安装了相应 NVIDIA 工具的机器。

```bash
lspci -D -t
lspci -D -s 0000:41:00.0 -vv | grep -E 'LnkCap:|LnkSta:|DevCtl:|MaxPayload|ACSCtl:'
cat /sys/bus/pci/devices/0000:41:00.0/numa_node
nvidia-smi topo -m
nvidia-smi topo -p2p r
```

把 `lspci` 的父桥与 @fig-branches 中的分组对齐。`nvidia-smi topo -m` 中，`PIX` 表示至多经过一颗 PCIe 桥接芯片，`PHB` 表示经过主机桥，`SYS` 还要经过 NUMA 节点间的处理器互联。核对 `LnkCap` 与 `LnkSta`，区分端口能力和已协商速率。再固定主机页所属 NUMA 节点、传输块长与方向，预热后分别测单卡、四卡并发、单对以及两对不相交的 P2P。多卡总吞吐用公共时间窗内的总有效字节除以墙钟时间。若四卡合计接近一张卡、两对 P2P 却能并行，优先检查共享上行。若单卡也慢，先查降速、降宽和读窗口。还要排除设备实际通过 NVLink 等其他互联传输的情况。单看拓扑标签无法证明某次传输选择了哪条路。

## CXL 内存语义互联

沿着 P2P 路径，设备已经能读写另一端的地址。假如加速器还想把主机数据保留在自己的缓存中，下次访问时直接复用，谁来通知它 CPU 已经修改了同一行？反过来，主机想把扩展卡上的 DRAM 当作可缓存的内存使用，谁来把一次普通的 Load 送到那张卡上？Compute Express Link（CXL） [[17]](#ref-17) 为这两种访问分别定义了 CXL.cache [[18]](#ref-18) 和 CXL.mem。

### 从 PCIe I/O 到内存语义

考虑一个 CPU 产生、加速器消费的索引表。用 PCIe DMA，可以让 CPU 填好一批记录，发布描述符，再由设备读到本地。后续 CPU 更新了原表，先前搬到显存的那份副本并不会因此自动更新。软件需要安排何时重新读取，以及新旧批次如何交接。

传统 PCIe 支持内存读写事务，CPU 也可以用 Load/Store 访问映射的 BAR。有些主机平台还能保证设备 DMA 与 CPU 缓存之间的 I/O 一致性。这些能力各有作用。把设备本地缓存纳入主机的一致性协议，则要求系统能够跟踪设备持有哪些缓存行、谁可以写以及何时必须撤销旧副本。

@fig-semantics 从左向右分别给出了设备写回一个缓冲区、设备请求缓存一行主机数据、CPU 读取设备内存。中间和右边的箭头表示请求发起方向，返回的数据沿相反方向流动。CXL 与 PCIe 复用物理层技术，兼容的端口协商工作模式后，由控制器在链路上复用相应的协议流量。

![PCIe DMA 的数据方向与 CXL 两类内存请求的发起方向](images/semantics.png){#fig-semantics width=100%}

这种差异会改变访问粒度的选择。若设备要顺序扫描整个索引表，连续 DMA 可以摊薄每次提交的开销。若只访问少数分散的记录，按缓存行取数可以省掉大量无用拷贝。但若 CPU 和设备反复写同一行的不同字段，所有权可能在两端来回转移。此时把独立更新的字段分到不同缓存行，往往比增加链路宽度更直接。

### CXL 控制器与协议数据通路 {#cxl.iocxl.cache-与-cxl.mem}

**CXL.io** [[17]](#ref-17) 承担 PCIe 风格的枚举、配置、寄存器访问、中断和传统 I/O。主机需要先发现设备、了解其能力并建立可用的地址范围。之后，主机和设备可以在同一物理连接上通过 CXL.cache 或 CXL.mem 进行内存交互。三种协议分别定义了参与者的职责，共用链路时也会争用传输资源。

沿着刚才的 AXI 桥继续追踪，哪一种片内请求可以直接交给 I/O 桥，哪一种需要一致性代理？@fig-gateway 第一行的门铃只要求把一次 MMIO 访问送达寄存器。中间一行的内存控制器要把主机的缓存行请求交给介质。最后一行则要能反向接收探查，必要时交出数据并撤销副本。

![设备侧三类功能接口的教学示例。双箭头包含请求与响应，左侧接口由芯片设计选择](images/gateway.png){#fig-gateway width=96%}

以 Arm Neoverse CMN S3(AE) [[19]](#ref-19) 为例，在 [Figure 2-26 的原图](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=79) 右上角，CXL Gateway（CCG）一侧连着片内 Mesh 的交叉点 XP，另一侧引出 CXS。左侧的请求节点与网内 Home Node 通过 CHI 交互。CCG 在 CHI 与 CXS Issue B 之间桥接，CXS 是连接控制逻辑的接口，外面仍需要相应的协议控制器和物理链路。手册的 [Figure 2-17](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=61) 展开了网关内的 RA、HA 和 LA，分别对应请求、归属和链路侧的工作。

回到 Chiplet，网关放在计算侧时，跨 Die 可以承载已经转换的消息。若网关放在 I/O Die，跨 Die 通道就要能传递计算侧需要的一致性信息。两种情况下都要先确定哪个代理跟踪缓存状态、探查如何到达持有者。只把 AXI 地址通道拓宽，无法补上缺失的探查路径。

再看另一个独立的 IP 实现。Rambus CXL 3.1 Controller [[20]](#ref-20) 的 @fig-ram 顶部左侧是 Tx/Rx，右侧是两组 CPI。这里展示的是控制器内部的合流点，Arm 图中的 CXS 与这里的 CPI 不能按引脚直接相连。

![Rambus CXL 3.1 Controller 官方框图。上方是事务接口，下方通过 PIPE 接 PHY](images/ram.png){#fig-ram width=94%}

从上往下读，CXL.io 复用了该厂商 PCIe 6.1 控制器的事务层与数据链路层。缓存与内存流量分别从 CPI (.cache) 和 CPI (.mem) 接入，共用图右侧的 cache/mem 协议处理路径。两侧的链路逻辑在仲裁与复用模块（Arbiter and MUX）会合。沿图中的 LPIF 接口往下，逻辑子块通过 PIPE 接到 PHY。反向接收时，控制器要把流量分送回相应模块。三个协议入口可以同时有工作，却只能分享协商好的物理带宽。这也是为什么一张卡上有三个协议名，性能预算里仍只能数一次端口。

**加速器通过 CXL.cache 读取主机内存。** 假设 CPU 刚修改索引表，最新的 64 B 缓存行还在某个核心的私有缓存中。设备查自己的 Device Cache，发现未命中，向主机请求一份可共享的副本。主机的一致性代理（Home Agent）查询该地址的一致性状态。若另一缓存拥有最新数据，主机需要发起探查（Snoop），取得或促成转发最新副本，并协调原持有者的状态变化。设备收到数据及相应的权限授予后，才能按获准状态使用该行。

稍后 CPU 要再次写这条记录。若设备还保留共享副本，主机必须让相应副本失效，完成必要的确认后才能授予独占写权限。设备下一次访问就得重新取数。缓存一致性约束的是同一地址的副本。先填表、再发布“表已就绪”涉及两个地址，生产者和消费者仍需通过合适的原子操作、内存序或同步原语建立顺序。

**CPU 通过 CXL.mem 读取设备内存。** 现在把索引表放进主机管理的设备内存（Host-managed Device Memory，HDM）。CPU 执行 Load，经地址翻译得到主机物理地址（HPA）。缓存命中时，读取可以在主机侧结束。缓存未命中且需要访问介质时，主机按地址范围把请求送往相应的 CXL 主桥和端口。沿途的 HDM Decoder [[21]](#ref-21) 根据范围、交织粒度与目标列表选路，端点解码器再把 HPA 映射为设备物理地址（DPA）。设备内存控制器访问介质，经 CXL.mem 返回数据，主机完成填充。

以两个等容量设备、256 B 粒度、按模交织为例。设窗口基址为 $A_0$，访问地址相对基址的偏移为 $x=A-A_0$。略去设备内部的保留范围和各自的 DPA 基址，条带号 $i$、目标设备 $d$ 与设备内偏移 $o$ 分别为

$$
i=\left\lfloor\frac{x}{256}\right\rfloor,\qquad
d=i\bmod 2,\qquad
o=256\left\lfloor\frac{i}{2}\right\rfloor+(x\bmod256).
$$

偏移 0、256、512、768 B 依次落到设备 0、1、0、1。偏移 832 B 对应设备 1 内的 320 B。若程序每隔 512 B 取一条记录，从 0 开始就始终命中设备 0。两块设备都装好了、容量也都可见，访问模式却只用到一块的带宽。平台也可以采用其他交织和地址选择规则，实机应以解码器配置为准。

### CXL 设备与缓存一致性

把前面的两次访问放回控制器框图，可以看到不同设备省去了哪些电路。@fig-types 是 CXL 3.0 规范 [[17]](#ref-17) 的 Figure 2-1。三列右侧都有 I/O Bridge，区别集中在中间的 Coh Bridge 和左侧通向设备内存控制器（MC）的通路。

![CXL Device Types。© 2019-2022 COMPUTE EXPRESS LINK CONSORTIUM, INC. ALL RIGHTS RESERVED.](images/types.png){#fig-types width=100%}

左侧 **Type 1** 支持 CXL.io 和 CXL.cache。设备可以一致地缓存主机数据，图中没有向主机暴露的 HDM。中间 **Type 2** 同时支持三种协议，可以有自己的设备内存，也能参与主机一致性事务。图中的 Optional Coh Cache 表明具体缓存组织仍由设备实现决定。右侧 **Type 3** 支持 CXL.io 和 CXL.mem，典型实现是带内存控制器的扩展设备。主机能缓存从它读出的数据，并不要求它通过 CXL.cache 缓存主机内存。

Type 2 引入了一个额外的问题。若主机和加速器都可能修改设备内存，每次本地访问都要往返主机确认权限，设备的本地带宽优势就会打折。CXL 规范 [[17]](#ref-17) 为不同 HDM 区域规定了一致性管理方式。例如在采用偏置管理的场景下，可以把一段数据的密集访问集中到设备侧，切换访问方时再完成必要的状态转换。对于支持反向失效（Back Invalidation，BI） [[18]](#ref-18) 的 HDM-DB 区域，设备侧的一致性逻辑可以向主机发出失效探查，由主机处理缓存副本并返回响应。BI 针对设备所管理的地址，前面 CXL.cache 例子中的探查则由主机发向缓存了主机数据的设备。

现在让 GPU 读取 Type 3 上的一个 KV 块。@fig-routes 的三排箭头都沿**数据返回方向**。判断走哪一排，先看 GPU 发出什么请求，再看这批字节是否在主机 DDR 落地。

![扩展内存向加速器供数的三条路径。A 有显式暂存，B 保留主机路由，C 需要原生访问能力](images/routes.png){#fig-routes width=99%}

- **A，主机 DDR 暂存。** 主机把扩展页复制到本地 DDR 缓冲区，再让 GPU 读这块缓冲区。每取回 $D$ 字节，主机暂存区逻辑上多出 $D$ 字节写和 $D$ 字节读。两段可以用双缓冲重叠，第一块仍要等源数据就绪。
- **B，主机映射页 DMA。** 若主机允许把扩展页注册并映射给 GPU，GPU 可发出普通 PCIe MRd。RC 和主机地址路由把访问送往相应的 CXL 内存，GPU 收到 CplD 并写入 HBM。这里省去了显式 DDR 副本，主机桥和 GPU 的 PCIe 链路仍承担流量。
- **C，设备原生直访。** 只有请求方能发出相应的对等内存事务，Fabric 支持转发，目标区域也已授权时，才能沿这条路径取数。还要核对一致性与同步语义。普通 PCIe GPU 不能凭系统里装了 Type 3 就获得这种能力。

验证 B 时，可把相同大小的源页分别绑定在本地 DDR 和扩展层，确认实际页位置与设备注册结果，再对照 GPU 接收、主机 DDR 和 CXL 端口的字节计数。若读扩展页时主机 DDR 又多出接近整块的一写一读，应排查驱动回退或隐式暂存。同样地，主机 DDR 流量很低也无法单独证明走了 C，B 同样可能出现这种现象。

## CXL 内存扩展与池化

地址映射解决了数据能放在哪里。要决定把哪一部分数据移过去，还要看它会被谁访问、多久访问一次，以及有多长时间可以把它取回来。

### CXL Memory Controller 与内存扩展 {#cxl-内存扩展与分层}

在路径 A 和 B 上，主机发出的读最终都要落到存储介质。Marvell Structera X 2504 [[22]](#ref-22) 把 CXL 2.0 接口与四个 DDR5 控制器集成在一起。@fig-xmem 的上沿只有一组 x16 接口，下沿却有四条内存通道。通道增加带来了更大的容量和介质并行度，主机端能读出多少还取决于中间各级。

![Marvell Structera X 2504 内存扩展控制器功能框图。右上为主机接口，下方为四个 DDR5 控制器](images/x2504.png){#fig-xmem width=84%}

沿一次主机缓存未命中的 CXL.mem Read 往下看。右上的协议控制器接收请求，端点完成地址解码，片上网络把请求送往设备内存子系统。若 56 MB 末级缓存能提供有效数据，就有机会避免访问 DIMM。需要读介质时，内存控制器按设备地址选择通道，调度 DRAM 命令。数据准备好后经片上网络和 CXL 端口返回主机。每通道支持两条 DIMM，装满八条也只有四个通道。

图上还有内联 LZ4 压缩与解压模块、内存侧 AES-XTS 引擎和多通道 DMA。启用相应功能时，返回给主机的数据需要恢复为可用的原始内容。DMA 可用于批量搬运，不能据此给每个缓存行读取都额外加一次 DMA。左侧 Arm 核负责启动与配置。图中没有披露每种工作模式的缓存查找顺序或命中时延。

若只看持续的未命中读，把每一级都折算成每秒能交给主机的有效字节，有

$$
B_{\mathrm{expand}}\le\min\left(
 B_{\mathrm{CXL}}, B_{\mathrm{NoC}}, B_{\mathrm{DDR,eq}}, B_{\mathrm{process}}
\right).
$$

例如四条 DDR5-3200 通道各按 64 bit 有效数据计算，原始带宽合计 $4\times3.2\times8=102.4$ GB/s。若主机侧协商为 32 GT/s x16，原始单向上限只有 64 GB/s。压缩可能减少介质流量，主机仍要收到展开后的内容。评估压缩收益时，$B_{\mathrm{DDR,eq}}$ 要按实际压缩率折算，$B_{\mathrm{process}}$ 则计入启用的处理引擎。没有启用的阶段可以删去。

**控制器、板卡与模块是三个层次。** Astera Labs 的 Leo 产品简报 [[23]](#ref-23) 把控制器和 Aurora 扩展卡分开列出。@fig-aurora 的 A-Series 产品图 [[24]](#ref-24) 中，中央是控制器，四个长插槽装 DDR5 RDIMM，底部金手指连接主机。板卡占用一个 x16 插槽，主机端口还需支持 CXL 模式。

![Astera Labs Aurora A-Series 扩展卡正面。图中四个内存插槽尚未安装 DIMM](images/aurora.png){#fig-aurora width=62%}

Samsung CMM-D MD220 [[25]](#ref-25) 则把控制器和内存装进 @fig-sam 所示的 EDSFF E3.S 2T 模块。部署时更换的是整个模块，选型还要检查背板端口、散热、固件与可用的 CXL 地址窗口。外形相近的 NVMe 盘提供的是块设备接口，软件访问方式不同。

![Samsung CMM-D MD220 官方产品图，左侧为模块连接器](images/sam.png){#fig-sam width=49%}

@fig-tiers 给出一种推理服务器的逻辑分层。靠近计算单元的是 SRAM 和缓存，其下是承载高频权重与活跃状态的加速器内存。主机 DRAM 和 CXL 内存可承载更大的工作集，SSD 则可存放持久化的检查点和暂时不用的副本。图中的宽度表示可扩展容量的趋势，各层并不构成一条必须逐级穿越的物理总线。

![按复用和容量组织的逻辑存储层次。每层的可达路径要由平台拓扑确定](images/tiers.png){#fig-tiers width=82%}

把一份暂时不再生成的会话前缀放在扩展内存中，下次命中时整段取回，可以用一次传输换掉重复 Prefill。把同样大小、每个 Decode 步都要扫描的活跃 KV 移过去，却可能在每一步多出一轮等待。历史数据的年龄不能单独决定冷热。只要算法仍逐步访问完整历史，最早的一页也可能是热页。

类似地，训练的检查点在保存或恢复时集中读写，优化器状态随参数更新被使用，留待反向传播的激活值还有明确的最晚回迁时刻。若一块大小为 $D$ 的激活从卸载到再次使用之间有 $\Delta t$ 的空档，先扣掉写出、排队和两端的启动时间，剩下的时间才可用来预取。若仅回读就有 $D/B>\Delta t$，再增加扩展容量也无法把这次等待藏起来。

同一种 CXL 接口下，控制器、介质、CPU 预取和交换跳数都会改变延迟与带宽。Liu 等人的 Melody 研究 [[26]](#ref-26) 考察了 140 至 410 ns 等不同延迟条件，分析了多种设备和处理器上的负载敏感性与尾延迟。这个范围描述论文的研究条件，不能当作任意平台上的单次 CXL 访问时延。工程上应分别测试依赖链上的随机读、足够并发的顺序读和有背景写流量时的延迟。

### CXL Switch、Memory Pool 与 Fabric

对照 @fig-fabric 和 @fig-cswitch，Marvell Structera S 20256 [[27]](#ref-27) 同样在两侧布置 16 组 PPL 与 PPU，中间仍有多存储体共享缓冲、调度器、中央服务和管理单元。两份简报都列出 256 Lane、x16 或 x8 端口和 VOQ。两张框图甚至保留了相同的内部标识。判断设备能否接入内存池，需要读产品支持的协议与管理能力。

![Marvell Structera S 20256 CXL 2.0 交换芯片功能框图。保留原图端口标注](images/s20256.png){#fig-cswitch width=68%}

用 S 50256 转发 GPU 写时，要确定 TLP 的目标窗口归哪个端口。换成 S 20256 转发主机读，除了端口带宽，还要确认这台主机被分配了哪个逻辑设备、这段 HPA 经过哪些解码器、响应应该回到哪个层级。该产品简报列有 CXL.io、CXL.mem、CXL.cache、Type 2/3 设备及 Fabric Manager 支持。缓存行权限仍由参与协议的主机和设备代理协调，交换芯片不会自动把各主机变成一个一致性域。

先看内存归谁使用。@fig-regions 左边的两台主机各自连接一块扩展内存。中间的两台主机从同一资源池分别获得 Region 0 和 Region 1。右边两条绿色路径终止在同一区域，两台主机能在受支持的共享模式下同时访问它。

![单机内存扩展、跨主机分配和同一区域共享。中图表示某一时刻的分配结果](images/regions.png){#fig-regions width=100%}

**扩展（Expansion）**改变一台主机的可用容量。**池化（Pooling）**改变分配的灵活性。例如两台主机的额外峰值需求各为 192 GB，另一台在对方峰值期只需 64 GB。静态各配 192 GB 需要 384 GB。若峰值始终错开且资源能及时收回，256 GB 的池即可覆盖这两个时刻。两台同时达到峰值时仍然差 128 GB。

@fig-pool 来自 CXL 3.0 白皮书 [[28]](#ref-28) Figure 3。左侧按单逻辑设备分配，中间允许一个物理设备包含多个逻辑设备（MLD），右侧展示多端口直接连接的安排。观察中间不同颜色的条带，可以看出同一物理封装中的不同容量可以分别归属不同主机。

![CXL 2.0 的设备池化方式。白皮书从左到右给出单逻辑设备、混合逻辑设备与直接连接](images/pool.png){#fig-pool width=100%}

以两台主机各取 128 GB 为例。Fabric Manager 在交换芯片上为各主机配置虚拟 CXL 交换机（Virtual CXL Switch，VCS），把相应的下行资源绑定到虚拟桥。各主机从自己的根端口看到一棵虚拟层级（Virtual Hierarchy，VH）。单逻辑设备（SLD）可整体分配。若一个多逻辑设备（MLD）划出两个 128 GB 的逻辑设备，则可将 LD 0 绑定到 A、LD 1 绑定到 B，在通往 MLD 的共享链路上用 LD-ID 区分。各自主机再为获分配的范围设置 HDM 映射。两台机器各看见 128 GB，底层端口仍可能是同一个。

把 LD 0 从 A 交给 B 之前，要迁出仍在使用的页，停止旧映射上的访问，完成必要的清理和解绑，再让 B 建立映射并上线。若只需扩展 A 的容量，不能把 B 仍在使用的区域当成空闲页。这样的归属变更与逐次读取处在不同时间尺度。

**共享（Sharing）**进一步允许多台主机同时访问同一物理区域。@fig-share [[28]](#ref-28) 顶部 H1 和 H3 都标有 S1，底部 D4 标出了 S1 所在的区域。H1 和 H2 还共同访问 S2。其余独占分片仍可以按池化方式管理。具备相应硬件一致性支持时，系统能处理缓存副本的失效，但不会替程序解决两个写者的更新冲突、对象生命周期或故障恢复问题。

![共享区域与独占分片共存的 CXL Fabric，CXL 3.0 白皮书 Figure 4](images/share.png){#fig-share width=64%}

从代际看，CXL 1.x 建立了基础的 I/O、缓存一致性和设备内存访问协议，2.0 引入交换和池化，3.x 支持多级 Fabric，增强对等访问并扩展内存共享能力。交换层级增多后，到同一设备的流量仍然受路径上最窄的链路限制。八台主机读同一份权重可以节省副本容量，但若同时各读一遍，设备端还得服务八份读取。

在 Marvell 展示的 16 TB 内存池案例 [[29]](#ref-29) 中，@fig-mf 上半部两颗 CPU 分别连接 PCIe 交换芯片，下半部两颗 CXL 交换芯片连接内存盒。沿 GPU 向上追，能找到主机路径，却看不到 GPU 原生直连内存池的证据。右侧的吞吐与首 token 延迟数字是厂商案例结果，不能直接作为单条链路的加速比。

![Marvell 八卡双 CPU 内存池应用拓扑与厂商报告的推理结果。图中未指定每颗交换芯片的型号](images/mf.jpg){#fig-mf width=100%}

同文在 2026 年 3 月 17 日公布 Structera S 30260，列出 PCIe 6.0、CXL 3.x、260 Lane 和最高 4 TB/s 累计带宽，并说明 OFC 2026 演示及第三季度送样计划。累计值覆盖多个端口。公告中的演示和送样计划无法确认某台服务器已量产部署该芯片，也不能据此给上图指定型号。实机选型还要核对订货型号、固件版本和主机实际启用的协议。

CXL 4.0 [[30]](#ref-30) 把速率提升到 128 GT/s，并引入 Bundled Ports，增强内存可靠性、可用性和可维护性（RAS）。@fig-bundle 中，主机侧三个 RP 分别连接设备侧三个端口，虚线框把这些端口组织成一个逻辑连接。以图中的三个 x16 为例，单向原始带宽合计为 $3\times256=768$ GB/s。要兑现这部分带宽，还得有并行的控制器通路、足够的内存通道和能够分散到各条链路的请求。

![CXL 4.0 白皮书 Figure 1 的单个 Bundle。三条物理链路连接同一个 Type 1 或 Type 2 设备](images/bundle.png){#fig-bundle width=54%}

聚合扩展了一个逻辑连接可用的物理带宽，池化改变了容量归属。选型时应分别询问主机和设备是否支持目标端口组合、固件是否启用该模式，以及持续负载下的介质带宽。规范允许的组合不能直接代入已部署机器的性能预算。

## 大模型系统中的 PCIe 与 CXL

同一条 55 GB/s 链路，能否满足训练和推理的需要，取决于数据多久搬一次、搬多少，以及计算最晚何时需要它。把数据放置决策写成时间约束，可以将预训练、稀疏推理和视频生成放在一起比较。

### 训练、推理与多模态的数据通路

**训练数据与训练状态。** 假设每个训练步需从主机输入 $10^9$ B 数据，步间隔为 100 ms，平均需要 10 GB/s。如果数据可提前准备，就有机会通过双缓冲与上一轮计算重叠。若同一时刻还在执行梯度通信、写出检查点或从主机取回优化器状态，需要把它们分别计入经过的有向链路。只有在参数更新结束后才能产生的新权重，即使字节更少，也可能因为下一轮前向立即要用而延长整个训练步的执行时间。

**Dense 权重与稀疏查表。** 按 [全书参考模型 V1.2](https://github.com/ZOMI-CHEN/LLMSys/blob/main/model-spec.md)，LLMSys-50B Dense 有 50,416,609,280 个 Backbone 参数。BF16 权重约 $100.83\times10^9$ B，沿一条 55 GB/s 的路径加载，至少需要 1.83 s。若权重常驻，这笔传输开销只在启动时发生。若每一步都要从主机重新读取相同的权重，单靠扩大主机可用内存就无法维持交互式生成。两个参考模型还各有独立的 80B 参数 N-gram 表，默认在主机 DRAM。BF16 表占 $160\times10^9$ B，但每个文本 token 只取四行，每行 512 个元素，共 4096 B。分散的地址、请求并发和预取时机对这类访问尤其重要。

**MoE 权重与激活值。** LLMSys-500B-A40 的每层有 256 个路由专家，每个 token 选择 16 个，另有一个常开的共享专家。@fig-experts 只展开其中四个候选。虚线标出权重的驻留位置，紫色实线标出取回 E3 权重时经过的主机路径。若 E3 不常用，它可以暂时让出 HBM 空间。一旦路由器选中了 E3，执行这部分计算的 GPU 就要等权重就绪。

![路由专家与设备放置的局部映射。E0 至 E2 常驻，E3 经主机取回后仍由加速器执行](images/experts.png){#fig-experts width=100%}

每个 SwiGLU 专家有门控、上投影和下投影三个矩阵，参数量为 $3de=3\times6144\times2176=40{,}108{,}032$。单个 BF16 专家占 76.5 MB，经过 55 GB/s 链路仅传输就需约 1.46 ms。若再从 32 GB/s 的扩展内存串行读到主机 DDR，总时间增至约 3.97 ms。

另一个选择是把 token 发往已经持有该专家的 GPU。每份 BF16 激活只有 $6144\times2=12{,}288$ B，送去再取回共 24 KB。单看字节数，$80{,}216{,}064/24{,}576=3264$ 次这样的往返才相当于搬一次权重。这个交点要求权重取回后能一直复用，且两条路径带宽相同。实际还要比较远端计算是否排队、多个专家是否在同一卡上、Dispatch 和 Combine 是否跨越共享出口。

即便一个 token 只选出 16 个专家，整批涉及的权重也可能很大。若 $T$ 个 token 独立均匀地各选 16 个不同的专家，一个指定专家整批未被选中的概率是 $(1-16/256)^T$，因此期望命中的路由专家数为

$$
\mathbb E[N_{\mathrm{expert}}]=256\left[1-\left(1-\frac{16}{256}\right)^T\right].
$$

$T=32$ 时，期望已接近 224 个。批量增大可以提高权重复用，也会缩小“长期冷专家”的集合。每层单向 Dispatch 的逻辑数据量约为 $T\times16\times6144\times2$ B，本地命中和同卡合并会减少线上流量。判断能否跨交换机，应把实际目的卡计数放入前面的 $D_f$，并扣除路由结果产生之前无法使用的时间。

**多模态与视频生成。** 视觉编码器与 LLM 分置时，传送一次压缩后的视觉特征，可以让后续多步生成复用同一结果。视频 Diffusion 的节奏不同。按 LLMSys-Video 的 5 秒、24 fps、720×1280 算例，经过时间 4 倍、空间各 8 倍的压缩，单样本 Latent 的五维形状为 $[1,16,30,90,160]$。BF16 下是 13,824,000 B。若 30 步去噪每步都串行写出并读回，累计 829,440,000 B，55 GB/s 下至少占用 15.08 ms。以 $1\times2\times2$ 分块后，108,000 个视频位置的一份 6144 维 BF16 隐藏特征就有 1,327,104,000 B。把反复更新的中间特征留在计算侧，比单看原始视频文件大小更有助于控制传输时间。

### KV Cache 容量与跨链路读取量 {#kv-cache-的驻留容量与每步读取量}

推理时，先区分等待复用的前缀与当前仍在生成的序列。Agent 下一次调用才用到的 Prefix Cache 可以等待回迁。活跃序列的 KV 是否也有这样的余地，取决于注意力每一步真正读取哪些位置。记 $B$ 为等长序列数，$S$ 为每条序列已有的历史长度，$q$ 为每个元素的字节数。标准 GQA 有 $L$ 层，每层存储 $n_{\mathrm{kv}}$ 个 KV head，每个 head 的维度为 $d_h$。每个位置各存一份 Key 和 Value，故

$$
M_{\mathrm{KV}}=2LBSn_{\mathrm{kv}}d_hq.
$$

对于 LLMSys-50B，64 层中只有 16 层使用 Gated GQA。代入 4 个 KV head、256 维和 BF16，每条序列每增加一个位置需要 $2\times16\times4\times256\times2=65{,}536$ B。剩余 48 层 GDN 保存固定尺寸的 FP32 递归状态和 BF16 卷积状态。按四个卷积槽计算，单序列固定部分为

$$
F=48(64\times128\times128\times4+12{,}288\times4\times2)
=206{,}045{,}184\ \mathrm{B}.
$$

因此 $M_{\mathrm{Dense}}=B(F+65{,}536S)$。若 GQA 每步读取全部历史，GDN 每步读取一次旧状态，这也是一次 Decode 的逻辑历史读取量。新 KV 追加和 GDN 状态写回要另计。只把 16 层改成 64 层，会把长上下文部分高估四倍。

LLMSys-500B-A40 的 48 层使用 DSA。每层每个原始 token 存 512 维潜向量和 64 维旋转位置分量。每四层运行一次索引器，12 份独立索引缓存各存 128 维 Key。四层复用选中的**位置**，主 KV 仍逐层独立保存。以 BF16 为例，驻留容量 $M$ 和每步逻辑读取量 $R$ 分别为

$$
\begin{aligned}
M_{\mathrm{DSA}} &= 2BS[48(512+64)+12\times128],\\
R_{\mathrm{DSA}} &= 2B[48(512+64)\min(S,2048)+12\times128S].
\end{aligned}
$$

取 $S=128\mathrm{K}=131{,}072$，每条序列占 7.125 GB，其中主 KV 为 6.75 GB，索引为 384 MB。每步只读选中的 108 MB 主 KV，却仍需扫描 384 MB 索引。也就是说，每条序列读 492 MB，其中大部分是索引。若优先让索引留在 HBM，就能让每步的长扫描绕开扩展链路。Top-2048 限制了本步选取的记录数，不能据此删掉其余历史。

### Decode 关键路径与性能边界 {#从容量溢出到-decode-关键路径}

把 128K 的例子放到 @fig-instance 的八卡实例里。权重、工作区和暂存区已经另留空间。每卡给缓存 4 GB，合计 32 GB，只保存一份均匀分片的逻辑缓存。取八卡合计有效 HBM 带宽 3000 GB/s。八张卡同挂一颗 PCIe 交换芯片，共用一条通向主机的 Gen5 x16 链路，合计 55 GB/s。

![Decode 实验的教学拓扑。路径 A 和 B 共用主机的 CXL 端口和 PCIe 上行，图内带宽均按实例合计](images/instance.png){#fig-instance width=100%}

主机另外有一组 CXL 连接，经同一颗 CXL 交换芯片访问 512 GB 扩展层。把这一路的总有效带宽设为 16、32、64 或 128 GB/s，代表不同配置，不能给每卡各算一份。纯 DDR 对照组可用 128 GB 主机空间。路径 C 另假设以支持原生直访的设备替换图中 PCIe GPU，直接接入内存 Fabric，仍共享上述扩展层带宽。

固定状态或索引占用 $P$，优先驻留，主 KV 容量为 $M_a$，本步实际选中的主 KV 为 $R_a$。主 KV 的溢出量为 $E=\max(0,P+M_a-32\times2^{30})$。若 $P$ 本身超过预算，或扩展层容不下 $E$，当前策略不可行。

均匀访问下，远端读取量的期望为 $R_aE/M_a$。若热点放置能把这一项减少比例 $h$，还必须满足一个物理下界。即使每个本地字节都被选中，本地也只能提供 $M_a-E$ 字节。设本步远端读取量为 $D$，则

$$
D=\max\left[(1-h)R_a\frac{E}{M_a},\ R_a-(M_a-E)\right].
$$

当 $R_a=M_a$ 时，无论怎样提高热点命中率，都有 $D=E$。这个下界解释了为什么同一个优化滑条对 DSA 有效，对全历史扫描的 GQA 无效。实验把 $h$ 作为假设的访问偏斜收益，不预测真实路由或检索命中率。

接下来按四层一组推算时间。Dense 有 $G=16$ 组，MoE 有 $G=12$ 组。设每步新写的主 KV、索引及状态为 $W$，主机中转时，远端数据先写入 HBM 暂存区，再由计算单元读取一次。路径 A 和 B 的本地流量均为 $P+R_a+W+D$。假设加速器能直接消费远端数据且无须回填，改为 $P+R_a+W-D$。路径 C 因此少了一次暂存写入和一次本地读取。

每组执行时间 $C$ 等于全步本地耗时除以 $G$。全步耗时按本地字节数除以 3000 GB/s，再加 8 ms。两模型的权重访问、计算等固定工作统一假设为 8 ms，以隔离缓存差异。

令 $B_c$ 和 $B_p$ 分别表示共享 CXL 和 H2D 带宽，$\delta$ 是单段启动时间。沿用 @fig-routes 的三种接法，当 $D>0$ 时，各路径的单组传输时间为

$$
\begin{aligned}
X_A &= 2\delta+\frac{D}{G}\left(\frac{1}{B_c}+\frac{1}{B_p}\right),\\
X_B &= \delta+\frac{D}{G\min(B_c,B_p)},\\
X_C &= \delta+\frac{D}{G B_c}.
\end{aligned}
$$

A 等整组进入 DDR 才开始 H2D。B 把映射 DMA 视为一次提交，两段充分流水，较慢的一段决定持续带宽。A 和 B 都计入 HBM 暂存写。C 假设原生消费且无须回填。每段启动取 2 μs，DDR 对照只计算 H2D，$D=0$ 时三者均无远端启动。

没有预取时，每组先传再算。若能提前一组获知所需地址，第一组仍要等待 $X$，从第二组起，下一组传输与上一组计算并行。最后一组计算完成时才产出 token。均匀分组下，两种每步耗时分别为

$$
T_{\mathrm{serial}}=G(X+C),\qquad
T_{\mathrm{prefetch}}=X+(G-1)\max(X,C)+C.
$$

稳态的转折点在 $X=C$。当 $X>C$，每组都会暴露 $X-C$ 的等待。DSA 的下一组选取结果可能依赖尚未完成的计算，地址未必能提前得到。预取曲线给出地址预测准确且缓冲充足时的乐观情形。实验按稳定重复的 Decode 步估计平均输出 token 间隔（TPOT），不含 Prefill 和排队。

实验固定一个 Decode 步开始时的驻留状态，把远端读取聚合为每组一次传输。**持续生成时，KV 还会增长。** HBM 已满时，追加记录可能引起旧页逐出和远端写回。页搬迁、非连续访问的读放大、背景流量与排队也会改变预算。这里仅将新记录和状态写回计入本地，不模拟这些额外流量。

选择路径 A、B、C 比较串行执行，再选 A 的中转预取。切换“延迟与带宽”观察远端读取比例，切换“服务上限”查看满足时限的并发数。

<iframe src="labs/lab.html?kv" title="模型缓存、CXL 路径与逐组解码时间线" width="100%" height="1040" style="border:0"></iframe>

默认 8 条 128K 的 MoE 序列共占 57 GB，其中索引 3 GB，主 KV 54 GB。可用于本地主 KV 的空间还剩 29 GB，溢出 25 GB。均匀选择时，每步共读 $8\times108=864$ MB 主 KV，远端只需提供 $864\times25/54=400$ MB。32 GB/s 的 CXL 加 55 GB/s 的 H2D 给出 $X_A\approx1.732$ ms，而 $C\approx0.793$ ms。串行约 30.30 ms，预取后约 21.57 ms，仍然超过 20 ms 目标。

固定上述访问量，逐行提高共享 CXL 带宽。表中 TPOT 以 ms 计，前三条路径均关闭跨组预取。

| 共享 CXL（GB/s） | A 暂存 | B 映射 DMA | C 假设直读 | A 提前一组预取 |
|--:|--:|--:|--:|--:|
| 16 | 43.40 | 35.75 | 35.47 | 34.68 |
| 32 | 30.30 | 22.65 | 22.37 | 21.57 |
| 64 | 23.74 | 17.17 | 15.81 | 15.02 |
| 128 | 20.47 | 17.17 | 12.54 | 11.74 |

从 64 提到 128 GB/s，B 仍是 17.17 ms。此时 400 MB 已经要在 PCIe 上花掉 $400\times2^{20}/(55\times10^9)\approx7.63$ ms。A 即使有两段搬运，只要下一组地址能提前得到，预取后也可能比没有重叠的 C 更快。

保持容量不变，把热点减少的远端读比例调到 50%，每步需取 200 MB，预取后约 11.20 ms。再切换到 Dense，同样的八条序列要容纳约 65.54 GB。每步必须读取约 33.54 GB 的溢出历史，即使能预取，仍需约 1.78 s。两者所缺的容量处于相近数量级，实际跨链路的字节数却相差近两个数量级。

[]{#并发收益与实测边界}

增加并发可以摊薄固定工作，也可能迫使更多 KV 移出 HBM。为比较二者，设目标是 TPOT 不超过 20 ms，每请求按 128 个等成本生成步折算，忽略上下文增长。对于到达率 $\lambda$，在 $1\le B\le32$ 中枚举容量可行且时延达标的工作点，理想准入下的有效请求吞吐上限为

$$
\mathrm{Goodput}(\lambda)=
\min\left(\lambda,\ \max_{B:\,T(B)\le20\,\mathrm{ms}}
\frac{1000B}{128T(B)}\right).
$$

这里 $T(B)$ 的单位是 ms，可行集合为空时吞吐记为零。该曲线假设负载充足时可以组成目标批次，超额请求不进入服务。真实在线系统还有首 token 时延、到达波动和排队约束，不能用这条曲线代替线上 SLO 测量。

回到 128K MoE、无热点收益的例子。纯 HBM 最多容纳 4 条，达标吞吐上限约 3.60 请求/s。32 GB/s 的中转预取可以让 7 条序列达标，但最高吞吐出现在 6 条，约 4.76 请求/s。若去掉预取，虽然最多有 6 条达标，吞吐最优点又回到 4 条。**能多放两条序列，未必能多完成一个请求。**

改变算子位置，还会改变链路上运的内容。Wang 等人 [[31]](#ref-31) 评估的 FlexGen 在 Prefill 时由 GPU 执行 Attention 和 MLP。看 @fig-flex 虚线右侧，Decode 时 Attention 移到了 CPU，可以就近读主机侧 KV，GPU 继续执行 MLP。

![FlexGen 的 Prefill 与 Decode 数据路径。编号箭头标出加载、计算、卸载和设备间传输，原论文 Figure 10](images/flow.png){#fig-flex width=82%}

在 324 GB 配置下，输入长 2048，输出长 256，GPU 只保留 8% KV。@fig-rates 对比本地 DRAM 分别搭配远端 NUMA DRAM、CXL 内存和 NVMe 的结果。Prefill 和 Decode 都以 token/s 计，纵轴量程不同。

![LLaMA 65B 与 OPT 66B 的实测吞吐。三组柱分别表示 Prefill、Decode 和整体结果，原论文 Figure 11](images/rates.png){#fig-rates width=86%}

看最右侧的整体吞吐，论文报告本地 DRAM 加 CXL 与加远端 DRAM 的差距小于 3%，相对加 NVMe 则分别提高 24% 和 20%。这组结果包含具体的算子放置、硬件和卸载策略。前面仿真让加速器消费 KV，数据必须及时送到加速器，两组数字不能直接横向比较。

Beluga [[32]](#ref-32) 探索改变共享池的访问路径，CXL-NDP [[33]](#ref-33) 则尝试在设备侧减少实际传输的字节。回到本文的时间式，前者改变经过的链路，后者改变分子。专家放置、KV 管理与容量规划分别见 [7.7 节](../../07-Storage/07-ExpertStorage/section.qmd)、[7.8 节](../../07-Storage/08-KVStorage/section.qmd) 和 [7.10 节](../../07-Storage/10-StoragePerformance/section.qmd)。

## 总结与思考

开篇四张卡加载权重时共享同一条根端口链路，另外两对在交换芯片内部转发，所以一边每卡只有十几 GB/s，另一边却能同时跑满两对。把负载换成长期驻留的 KV 后，判断还要再往前走一步。从驻留集合中找出本轮实际读取的记录，把这些字节放回有向拓扑，再看最后一批数据是否赶得上计算。在 128K 的算例中，25 GB 的远端主 KV 每步只需读取 400 MB，能否隐藏这 400 MB 的传输，决定了增加容量后能否提高服务吞吐。

当主要流量变成每层都要交换的激活值时，数据产生得晚、消费得早，留给预取的时间更短。PCIe 也能连接多台加速器，CXL 也能构造共享 Fabric。[下一节](../04-ScaleUpArch/section.qmd) 将从加速器所需的访问语义、并发注入带宽和交换能力出发，讨论专用 Scale-Up 互联的设计。

1. 保持八卡两级拓扑不变，若把跨组的两条叶交换机上行都加宽一倍，跨组每流会立即翻倍吗？此时哪一个端口先饱和？
2. 在默认 MoE 实验中，若索引缓存也移到扩展内存，每步需要增加多少远端字节？即使所有选中的主 KV 都能本地命中，能否达到 20 ms 目标？

## 参考与引用

1. []{#ref-1}**用户指南** NVIDIA，[NVIDIA DGX A100 User Guide](https://docs.nvidia.com/dgx/dgxa100-user-guide/dgxa100-user-guide.pdf#page=22)，2026-09-08，第 1.3 节
2. []{#ref-2}**白皮书** Shekhar Kapoor，[How Multi-Die Systems Are Transforming Electronic Design: A Comprehensive Approach for Integrating Heterogeneous Dies](https://www.synopsys.com/content/dam/synopsys/solutions/multi-die/white-papers/multi-die-wp.pdf#page=3)，Synopsys，2023，Figure 3
3. []{#ref-3}**控制器资料** Synopsys，[UCIe Controller IP](https://www.synopsys.com/designware-ip/interface-ip/die-to-die/ucie-controller-ip.html)
4. []{#ref-4}**产品指南** AMD Xilinx，[AXI Bridge for PCI Express Gen3 Subsystem v3.0](https://www.xilinx.com/support/documents/ip_documentation/axi_pcie3/v3_0/pg194-axi-bridge-pcie-gen3.pdf#page=8)，PG194，2022-11-16，Figure 1
5. []{#ref-5}**应用说明** Intel，[AN 708: Application Note - PCI Express DMA Reference Design Using External Memory](https://cdrdv2-public.intel.com/666800/an708-683390-666800.pdf#page=17)，683390，2017
6. []{#ref-6}**用户指南** Altera，[PCI Express Compiler User Guide](https://cdrdv2-public.intel.com/654377/ug_pci_express_10_1.pdf#page=301)，2010，Appendix A
7. []{#ref-7}**技术讲座** PCI-SIG，[PCIe 6.0 Specification: The Interconnect for I/O Needs of the Future](https://pcisig.com/sites/default/files/files/PCIe%206.0%20Webinar_Final_.pdf#page=16)，2020，第 15–16 页
8. []{#ref-8}**技术问答** Debendra Das Sharma、Mohiuddin Mazumder，[PCIe 7.0 Specification: Next-Generation Performance to Meet the Needs of Advanced AI Applications Webinar Q&A](https://pcisig.com/blog/pcie-70-specification-next-generation-performance-meet-needs-advanced-ai-applications-webinar)，PCI-SIG，2025
9. []{#ref-9}**产品简报** Marvell，[Structera S 50256 PCIe Switch](https://www.marvell.com/content/dam/marvell/en/public-collateral/switching/marvell-structera-s-50256-PCIe-switch-product-brief.pdf)，XC51256_3，06/26
10. []{#ref-10}**产品简报** Broadcom，[PEX88000 Series Managed PCIe 4.0 Switches](https://docs.broadcom.com/doc/BC-0484EN)，BC-0484EN，2019
11. []{#ref-11}**产品简报** Broadcom，[PEX89000 Series Managed PCI Express 5.0 Switches Ranging from 144 to 24 Lanes](https://docs.broadcom.com/doc/PEX89000-Managed-PCI-Express-5.0-Switches)，PEX89000-PB102，2023
12. []{#ref-12}**应用拓扑** Astera Labs，[Scorpio Topologies](https://www.asteralabs.com/products/scorpio-smart-fabric-switch/scorpio-topologies/)，P-Series 8 GPU AI Server
13. []{#ref-13}**内核文档** Linux Kernel，[PCI Peer-to-Peer DMA Support](https://docs.kernel.org/driver-api/pci/p2pdma.html)
14. []{#ref-14}**工程指南** NVIDIA，[GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)，NCCL 2.32.3
15. []{#ref-15}**开发指南** NVIDIA，[GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)
16. []{#ref-16}**设计指南** NVIDIA，[Design Guide](https://docs.nvidia.com/gpudirect-storage/design-guide/index.html)，GPUDirect Storage
17. []{#ref-17}**规范** Compute Express Link Consortium，[Compute Express Link (CXL) Specification](https://computeexpresslink.org/wp-content/uploads/2024/02/CXL-3.0-Specification.pdf#page=58)，Revision 3.0，Version 1.0，2022
18. []{#ref-18}**论文** Debendra Das Sharma、Robert Blankenship、Daniel S. Berger，[An Introduction to the Compute Express Link (CXL) Interconnect](https://arxiv.org/abs/2306.11227v3)，arXiv:2306.11227v3，2024
19. []{#ref-19}**技术手册** Arm，[Arm Neoverse CMN S3(AE) Coherent Mesh Network Technical Reference Manual](https://documentation-service.arm.com/static/67ca2fbcfdbd9d54ee9450f2#page=79)，r0p1，107858_0001_03_en，2024
20. []{#ref-20}**控制器资料** Rambus，[CXL 3.1 Controller](https://www.rambus.com/interface-ip/cxl/cxl3-controller/)
21. []{#ref-21}**内核文档** Linux Kernel，[CXL Driver Operation](https://docs.kernel.org/driver-api/cxl/linux/cxl-driver.html)
22. []{#ref-22}**产品简报** Marvell，[Structera X 2504 Memory-Expansion Controller](https://jp.marvell.com/content/dam/marvell/en/public-collateral/assets/marvell-structera-x-2504-memory-expansion-controller-product-brief.pdf)，07/24
23. []{#ref-23}**产品简报** Astera Labs，[Leo CXL Smart Memory Controllers](https://www.asteralabs.com/wp-content/uploads/2024/05/231220_Product_Brief_Leo_CXL_Smart_Memory_Controllers.pdf)，2023 年 12 月，预生产版本
24. []{#ref-24}**产品图** Astera Labs，[Aurora A-Series CXL Smart Memory Add-in Card](https://www.asteralabs.com/product-details/aurora-a-series/)，A1000-1P4AA
25. []{#ref-25}**产品资料** Samsung，[CMM-D](https://semiconductor.samsung.com/cxl-memory/cmm-d/)，MD220
26. []{#ref-26}**论文** Jinshu Liu 等，[Systematic CXL Memory Characterization and Performance Analysis at Scale](https://www.microsoft.com/en-us/research/publication/systematic-cxl-memory-characterization-and-performance-analysis-at-scale/)，ASPLOS 2025，Vol. 2
27. []{#ref-27}**产品简报** Marvell，[Structera S 20256 CXL Switch](https://www.marvell.com/content/dam/marvell/en/public-collateral/switching/marvell-structera-s-20256-cxl-switch-product-brief.pdf)，XC50256_3，05/26
28. []{#ref-28}**白皮书** Debendra Das Sharma、Ishwar Agarwal，[Compute Express Link 3.0](https://computeexpresslink.org/wp-content/uploads/2023/12/CXL_3.0_white-paper_FINAL.pdf)，CXL Consortium
29. []{#ref-29}**厂商案例** Jianping Jiang，[Structera S: Scaling the AI Memory Wall with CXL Switching](https://www.marvell.com/blogs/structera-s-scaling-the-ai-memory-wall-with-cxl-switching.html)，Marvell，2026-03-17
30. []{#ref-30}**白皮书** Tony Benavides、Mahesh Wagh，[Introducing Compute Express Link® (CXL®) 4.0: Significant Improvements in Bandwidth, Connectivity, Memory Maintenance, and Security](https://computeexpresslink.org/wp-content/uploads/2025/11/CXL_4.0-White-Paper_FINAL.pdf)，CXL Consortium，2025
31. []{#ref-31}**论文** Xi Wang 等，[Performance Characterization of CXL Memory and Its Use Cases](https://pasalabs.org/papers/2025/IPDPS25_CXL.pdf#page=6)，IPDPS 2025
32. []{#ref-32}**预印本** Xinjun Yang 等，[Beluga: A CXL-Based Memory Architecture for Scalable and Efficient LLM KVCache Management](https://arxiv.org/abs/2511.20172v2)，arXiv:2511.20172v2，2025
33. []{#ref-33}**预印本** Rui Xie 等，[Amplifying Effective CXL Memory Bandwidth for LLM Inference via Transparent Near-Data Processing](https://arxiv.org/abs/2509.03377v1)，arXiv:2509.03377v1，2025
