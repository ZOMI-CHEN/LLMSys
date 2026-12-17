<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.5 GPU 宏架构

上一节，四个 Warp 协作更新一个矩阵输出块。现在沿输出矩阵的同一列往下看，连续四个输出块由四个线程块（Cooperative Thread Array，CTA）负责。它们各有一块输入激活，却都要乘同一个 16 KiB 的权重块。如果四个 CTA 分别发起加载，显存就要读四次吗？如果只从源端取一次，四个 SM 里还要留几份？当两个计算裸片共同执行这个算子时，这份权重放在哪一侧又有什么影响？

把这三个问题放进一次 LLM 投影 $Y=XW$。取 $X$ 的形状为 $2048\times4096$，$W$ 为 $4096\times4096$，输入用 BF16，累加用 FP32。每个 CTA 负责 $128\times128$ 的输出，沿归约维 $K$ 每次走 64 个元素。把第 $k$ 步的激活和权重分别记作 $A_{i,k}$、$B_{k,j}$，则

$$
Y_{ij}=\sum_{k=0}^{63} A_{i,k} B_{k,j},\qquad
N_{\mathrm{CTA}}=\frac{2048}{128}\frac{4096}{128}=16\times32=512.
$$

先固定一个 $k$，后文简记为 $A_i$ 和 $B_j$。一个 CTA 的两块输入各占 $128\times64\times2=16\,\mathrm{KiB}$。从 CTA 一侧把需求相加，再从矩阵一侧把相同地址去重，会得到两个相差 21.3 倍的数。

$$
\begin{aligned}
D_{\rm CTA}&=512(16+16)\,\mathrm{KiB}=16\,\mathrm{MiB},\\
D_{\rm unique}&=(16+32)\times16\,\mathrm{KiB}=768\,\mathrm{KiB}.
\end{aligned}
$$

区别来自两个方向。每个 $A_i$ 沿输出行被引用 32 次，每个 $B_j$ 沿输出列被引用 16 次。算完整个投影，CTA 合计索取 1 GiB 输入，矩阵本身只有 48 MiB。两个数都没有计入输出写回，也都不能直接当作硬件计数器上的 HBM 读取量。要知道重复需求在哪里消失，得跟着 CTA 从领到任务一直走到数据返回。

## GPU 全芯片组织与任务调度

512 个 CTA 在启动时就有确定的输出坐标，坐标却没有指定物理 SM。先在全芯片图里找出能接纳它们的资源，再看这些资源怎样随 CTA 完成而释放。

### GPC、TPC 与 SM 的物理组织

沿 @fig-gh100 从上往下读，顶部 PCIe 接口下方是橙色的 GigaThread Engine [[1]](#ref-1)，负责全局工作协调，周围成组的绿色计算单元负责执行。把视线从绿色区域移向中央，两条蓝色长带标出共享 L2 Cache，左右边缘的控制器通向 HBM。底部的 NVLink 则让数据越过设备边界。这样就能分别跟踪工作分配、SM 间协作、缓存与显存访问，以及跨区域的数据传输。

![完整 GH100 的计算区、L2、显存控制器与外部接口，NVIDIA [[1]](#ref-1)](images/gh100.png){#fig-gh100}

放大其中一组计算资源，如 @fig-gpc 所示。一个 GPU Processing Cluster（GPC）包含多个 Texture Processing Cluster（TPC）。完整 GH100 的每个 GPC 有 9 个 TPC，每个 TPC 有 2 个 Streaming Multiprocessor（SM）。因此全芯片有 $8\times9\times2=144$ 个 SM。图中每一对绿色方框都各有寄存器、共享内存和 Warp 调度资源。一个普通 CTA 从开始执行到完成，使用其中一个 SM 的驻留资源。

![完整 GH100 的一个 GPC，按资源数量展开，位置为示意 [[1]](#ref-1)](images/gpc.png){#fig-gpc}

对算子的波次数量、缓存容量和接口位宽做预算时，要换成实际产品启用的配置。NVIDIA 在同一份架构说明 [[1]](#ref-1) 里列出了以下两组数。

| 资源 | 完整 GH100 | H100 SXM5 80 GB |
|---|---:|---:|
| GPC | 8 | 8 |
| TPC | 72 | 66 |
| SM | 144 | 132 |
| L2 Cache | 60 MB | 50 MB |
| HBM 堆栈 | 6 | 5 |
| 512 bit 显存控制器 | 12 | 10 |

两列的 GPC 数相同，能同时承接工作的 SM 数却不同。$66/8=8.25$ 只给出平均值，无法据此给每个 GPC 指派同样数量的 TPC，也推不出具体关闭了哪些单元。若开启多实例 GPU（MIG），还要按实例分配到的计算、缓存和显存资源重算。全图的 MIG Control 提醒我们，程序能看到的设备还可能只是整颗芯片的一部分。

### 从 Grid 到驻留 CTA

启动 Kernel [[1]](#ref-1) [[2]](#ref-2)  时，程序给出 Grid 维度、每个 Block 的线程数、动态共享内存大小以及执行流等信息。工作满足流内依赖后，硬件可以把待执行 CTA 分配给有空间的 SM。@fig-dispatch 的紫色虚线表示放置约束。左边两个普通 CTA 可以独立安排，右边两个同簇 CTA 要在同一个 GPC 内共同获得资源。图中选了两个 GPC 示范这两种情况，实际的队列、选择顺序和仲裁策略没有在图中建模。

![从 Kernel 启动到 SM 接纳 CTA 的逻辑过程](images/dispatch.png){#fig-dispatch}

接纳一个 CTA 要同时有足够的寄存器、共享内存、Warp 和线程块名额。即使一个 SM 里还有空闲执行单元，只要剩余共享内存容不下下一个 CTA，它就得等。CTA 完成后，这些资源被收回。此前驻留的 Warp 由 SM 内的调度器逐条发射指令，全局工作分配只需决定下一份工作在哪里驻留。

假设各 CTA 等时，每个 SM 可同时驻留 $B_{\rm resident}$ 个同类 CTA，暂时忽略簇约束。把一次填满所有名额称为一波，则波数和名额填充率为

$$
P=N_{\rm SM}B_{\rm resident},\qquad
N_{\rm wave}=\left\lceil\frac{N_{\rm CTA}}{P}\right\rceil,\qquad
u_{\rm slot}=\frac{N_{\rm CTA}}{P N_{\rm wave}}.
$$

H100 SXM5 上每个 SM 若只能容纳一个 CTA，512 个 CTA 排成 4 波，最后剩 $512-3\times132=116$ 个，整体填充率为 96.97%。若网格刚好从 528 增至 529 个 CTA，末波就只有一个，填充率降至 80.15%。这种台阶称为波次量化（Wave Quantization）。真实硬件上先完成的 SM 可以继续接活，波与波之间没有全局屏障。长短任务混合时，尾部由最后完成的工作决定，填充率也不能代替 Tensor Core 利用率。

当一个逻辑 Tile 的准备工作很重，反复启动同样的 CTA 还会重复构造状态。@fig-workers 的三行给出了三种分工。普通 Grid 为每块工作提供独立 CTA，硬件动态分配。持久化 Kernel（Persistent Kernel）保留一批工作者，在循环里按固定步幅或从队列领取 Tile，能够复用初始化结果。固定步幅遇到长短任务可能失衡，动态队列则多了领取和协调的代价。

![普通 Grid、持久化工作者和 CLC 获得下一个 Tile 的方式](images/workers.png){#fig-workers}

Blackwell 的 Cluster Launch Control（CLC） [[3]](#ref-3) 保留大 Grid 的索引空间，允许运行中的 CTA 尝试取消尚未启动的工作。沿 @fig-clc 的上排，工作者初始化屏障，提交异步取消请求，再执行手头的计算。沿下排返回，等请求完成后才可检查结果。成功时接管被取消的索引并继续循环，失败时结束这条领取路径。已经运行的 CTA 继续执行。若把一次尝试直接当成成功，同一输出就有被重复计算的风险。

![异步取消与当前计算重叠的控制流，NVIDIA [[3]](#ref-3)](images/clc.png){#fig-clc}

**MoE 的专家边界会改变工作总数。** 以全书假想模型 LLMSys-500B-A40 的一次路由专家上投影为例。每个 Token 从 256 个路由专家中选 16 个，每个专家计算 $[T_e,6144]\times[6144,2176]$。只取其中四个专家收到的 512 条路由记录，忽略共享专家。不同专家的权重不同，不能把上一个专家末块的空行直接填入下一个专家的激活并仍用原权重。列宽为 128 时，每个行块产生 $2176/128=17$ 个 CTA。

$$
R=\sum_e\left\lceil T_e/M_b\right\rceil,\qquad
N_{\rm CTA}=17R,\qquad
u_{\rm row}=\frac{\sum_e T_e}{M_b R}.
$$

将第二个专家的 32 行转给第一个，行数从四个 128 变成 $(160,96,128,128)$。$M_b=128$ 时，CTA 从 68 增至 85，行填充率从 100% 降到 80%。在下方把行块调到 32，填充率恢复到 100%，CTA 却增至 272。沿用每个 K 切片 16 KiB 的权重块，独立加载的权重需求从 1360 KiB 增至 4352 KiB。小块减少填充浪费，也把更多重复请求交给了缓存。

<iframe src="labs/lab.html?moe" title="专家路由与行块填充" width="100%" height="760" style="border:0"></iframe>

## 跨 SM 协作与数据共享

前面的调度只要求每个输出块最终有人完成。如果希望四个 CTA 在同一时刻共享一个权重块，还要解决两个问题。四个参与者何时都在场？数据是留在一个 CTA 供其余 CTA 读取，还是分送到各自的共享内存？

### Thread Block Cluster 与分布式共享内存

Hopper 把线程块簇（Thread Block Cluster） [[1]](#ref-1) [[2]](#ref-2) 引入 CUDA 编程模型。@fig-grid 左侧的 Grid 直接由 Block 组成，右侧蓝框把若干 Block 编成一簇。硬件保证簇内 Block 在同一 GPC 中协同调度，程序可以做簇内同步。GPC 和 SM 是物理资源，簇的成员来自本次启动的 Block 索引。下一次启动可以改用另一种簇形状。

![普通 Grid 与带有线程块簇的 Grid，NVIDIA [[1]](#ref-1)](images/grid.jpg){#fig-grid}

把多个 CTA 编在一起会收紧调度条件。四个分散在不同 GPC 的空位可以容纳四个独立 CTA，却无法接纳一个四块簇。簇维度还要整除相应的 Grid 维度。CUDA 把 8 个 Block 作为可移植簇大小的上限，小型设备和较小的 MIG 实例可能更低，可用 `cudaOccupancyMaxPotentialClusterSize` [[2]](#ref-2)  查询配置限制。

这种约束换来了一条更短的交流路径。@fig-exchange 左侧，两个 A100 线程块经全局地址空间交换数据，需要写出和重新读取，并另行保证可见性。中间数据可能被 L2 接住。右侧 H100 [[1]](#ref-1)  在簇内暴露 SM 到 SM 的通路，一个 CTA 能访问同簇另一个 CTA 的共享内存。

![经全局内存交换与簇内直接交换的路径，NVIDIA [[1]](#ref-1)](images/exchange.jpg){#fig-exchange}

假设每个 CTA 分配 $S$ 字节共享内存，含 $c$ 个 CTA 的簇就能寻址 $cS$ 字节的分布式共享内存（Distributed Shared Memory，DSM）。这 $c$ 份存储由各 CTA 分别持有。沿 @fig-dsm 的绿色线，线程写自己分配的地址。沿橙色线，线程用目标 Block 的簇内编号和同一偏移量发起远端读取。远端请求需要经过 SM 间网络，访问频率和目标集中程度会影响开销。

![簇内相邻两个 rank 的本地写入和远端读取，箭头指向访问目标](images/dsm.png){#fig-dsm}

下面让四个 CTA 排成环，每个 CTA 只写自己的编号，再读下一个编号。启动 8 个 Block 形成两个簇，`blockIdx.x` 区分全局输出位置，`block_rank()` [[2]](#ref-2)  在每个簇里重新从零开始。

```cpp
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void __cluster_dims__(4, 1, 1) ring(int* out) {
    __shared__ int smem[1];
    auto cluster = cg::this_cluster();
    int rank = cluster.block_rank();
    if (threadIdx.x == 0) smem[0] = rank;
    cluster.sync();
    int peer = (rank + 1) % cluster.num_blocks();
    int* remote = cluster.map_shared_rank(smem, peer);
    if (threadIdx.x == 0) out[blockIdx.x] = remote[0];
    cluster.sync();
}
// out 指向至少 8 个 int 的设备缓冲区
void launch(int* out) { ring<<<8, 128>>>(out); }
```

第一次同步让所有成员都已开始执行并完成初始化。`map_shared_rank` 返回指向对端共享内存的指针，真正的传输发生在解引用时。第二次同步保护的是存储寿命。即使本 CTA 的读取已完成，前一个 CTA 也可能还没读完本地的 `smem[0]`。所有线程都要进入两次屏障。两个簇的预期输出均为 `1 2 3 0`，可用[完整 CUDA 示例](labs/ring.cu)检查。

### TMA 多播与权重块复用

环形交换中，每份数据只有一个远端读者。回到投影，同一个 $B_j$ 要供四个消费者反复使用。如果把它留在一个 CTA 内部，每轮远端读取都要走网络。另一种办法是在数据进入簇时就用 Tensor Memory Accelerator（TMA）多播，让随后的矩阵指令就近读取。

$$
\begin{bmatrix} C_{0j}\\C_{1j}\\C_{2j}\\C_{3j}\end{bmatrix}
=
\begin{bmatrix} A_0\\A_1\\A_2\\A_3\end{bmatrix}B_j .
$$

这里 $C_{ij}$ 表示一个 K 切片的部分积。沿 @fig-multicast 的橙色箭头，源端给出一个 $B_j$，四个目标在相同的共享内存偏移接收副本。PTX 的 `cp.async.bulk.tensor` 使用 `.multicast::cluster` [[4]](#ref-4)  修饰符和 16 bit 的 `ctaMask`，位号对应目标的簇内 rank。`0x000F` 选中 0 至 3。各目的地还要正确初始化对应的事务屏障，消费者等搬运完成后才能读，生产者等使用完毕后才能覆盖这一级缓冲。

![同一列带的四个 CTA 各取自己的激活，接收同一个权重块](images/multicast.png){#fig-multicast}

把源端请求和目标端容量分开计算，就能看出多播改变了哪一段。下表只计一个流水级的有效输入，不含屏障、对齐和额外缓冲。

| 统计位置 | 各自加载 | 多播权重 |
|---|---:|---:|
| A 源端 | 64 KiB | 64 KiB |
| B 源端 | 64 KiB | 16 KiB |
| 总源端 | 128 KiB | 80 KiB |
| 全部目标 SMEM | 128 KiB | 128 KiB |

权重请求减少 $1-16/64=75\%$，总输入请求减少 $1-80/128=37.5\%$。独立请求若已在 L2 复用同一份数据，HBM 一侧的节省可能很小。反过来，即便只取一次，目的端仍要写入四份数据，簇内分发也会消耗带宽。

**簇形状决定可以合并哪些请求。** 以输出行数在前、列数在后，令簇覆盖 $m\times n$ 个输出块。沿 @fig-shapes 的绿色方向共享激活，沿橙色方向共享权重。若两种输入都能理想多播，源端只需 $mS_A+nS_B$，目标端仍要 $mn(S_A+S_B)$。箭头表示共享集合，硬件无须让 CTA 按图中相邻顺序逐一转发。

![四个 CTA 的三种形状及单个 K 切片的唯一输入量](images/shapes.png){#fig-shapes}

固定 $mn=c$，由 $mS_A+cS_B/m\ge 2\sqrt{cS_AS_B}$，连续最优点满足 $m/n=S_B/S_A$。本例两块等大，$1\times4$、$2\times2$、$4\times1$ 分别需要 80、64、80 KiB。但若只支持对 B 做合并，需求变成 $cS_A+nS_B$，这时 $4\times1$ 反而更省。实际选择还要检查整数分块、网格边界、共享内存预算与簇驻留数。NVIDIA [[1]](#ref-1)  在不同算法上测得的簇收益也不同，直方图、FFT 和定价计算并没有一个通用加速比。

## L2 分区与 HBM 访问

四个 CTA 可以约好一起搬运，分属不同簇、相隔几波才开始执行的 CTA 却很难这样做。它们仍然可能复用同一个权重块，条件是第二次访问到来时，第一次取回的数据还在缓存里。

### 访存请求、缓存分区与显存控制器

跟踪一次已经离开 SM、需要访问 L2 的普通全局读。16 KiB 是算法分块的大小，硬件会将它拆成许多更小的事务。@fig-miss 把其中一笔读的地址和数据分开。左边紫色通路把地址送到负责它的 L2 分片，标签阵列（Tag Array）判断对应内容是否有效。若命中，数据阵列（Data Array）就能提供所需内容，沿右边绿色通路返回。图中标签与数据间的连线表达命中选择关系，两种阵列的具体访问时序由实现决定。

![一笔读请求的命中与缺失回填路径。队列、网络和阵列为功能示意](images/miss.png){#fig-miss}

若缺失，请求需要保留地址和等待者等信息，等待显存控制器安排读取。控制器结合通道、Bank 可用性及读写时序发出命令，HBM PHY 负责物理信号收发。数据返回后，缓存可以填入对应位置并唤醒等待者。假如另一条请求恰好在回填前到达，同一未完成地址的请求还可能合并。因此，多次查找、多个缺失和多次显存读之间没有固定的一一对应关系。

**容量解释能留下多少数据，端口解释同时能服务多少请求。** 数百个 SM 若都向一个集中端口发请求，芯片上再增加 SRAM 也无法让这个端口每周期接收更多地址。把 L2 分成多个可并行服务的分片后，不同地址可以同时查找、读取和回填。常把承担一组缓存和显存服务的区域称为 Memory Partition。分片、控制器、HBM 堆栈各自描述不同层次，具体映射需要硬件资料支持。

H100 采用分区交叉开关（Partitioned Crossbar） [[1]](#ref-1)，与某个分区直接相连的 GPC 可以利用该区的数据局部性。这意味着两次同为 L2 命中的请求，可能排在不同长度的队列里。热门权重不再消耗 HBM 带宽后，仍可能占满某个分片的数据出口。仅凭矩阵连续、地址对齐，还无法推断某块权重落在哪个物理分片。

**从接口位宽到在途请求。** H100 SXM5 启用 10 个 512 bit 控制器。把每个数据引脚的传输速率假设为 5.2 Gb/s，忽略刷新、命令间隔和方向切换，得到接口预算

$$
W_{\rm HBM}=10\times512=5120\ \mathrm{bit},\qquad
BW_{\rm peak}=\frac{5120\times5.2}{8}=3328\ \mathrm{GB/s}.
$$

这里用十进制 GB/s，假设速率用于演示位宽换算。即使接口每秒能传这么多数据，若程序每次都要等上一笔返回才能发下一笔，空闲时间仍会占去大半。设稳态平均每秒完成 $\lambda$ 笔，每笔平均返回 $S$ 字节，从发出到完成平均经历 $L$ 秒。由 Little 定律，观察区间内平均在途笔数 $Q=\lambda L$。代入 $BW=\lambda S$ 得

$$
Q=\frac{BW\,L}{S}
=\frac{3\times10^{12}\times400\times10^{-9}}{128}
=9375.
$$

若目标为 3 TB/s，平均延迟 400 ns，每笔有效数据 128 B，全设备平均要有 1.2 MB 数据在途。假如依赖链只允许 4096 笔并发，按同样的延迟，吞吐上界仅 $4096\times128/(400\,\mathrm{ns})=1.31072$ TB/s。更多活跃 Warp、独立加载和预取都能提高访存并行度。加深流水线又会占用共享内存，压低 CTA 驻留数。这里的 $L$ 和 $S$ 应在同一接口统计，不能把单条指令的端到端等待时间和另一层的事务粒度混用。

下方把接口上限固定为 3328 GB/s，滑动在途请求数可以看到并发受限区和接口受限区。以 400 ns、128 B 为例，9375 笔达到 3000 GB/s，要到 10400 笔才触及接口上限。若有效返回量减半而延迟不变，拐点就要向右移一倍。实际排队会让延迟随负载增加，曲线表示固定延迟下的乐观估计。

<iframe src="labs/lab.html?memory" title="在途请求数与显存带宽上界" width="100%" height="740" style="border:0"></iframe>

### CTA 遍历顺序与 L2 局部性

能否在不改一条乘加指令的情况下减少显存流量？考虑逐行遍历。处理完 $(0,0)$ 就处理 $(0,1)$，$A_0$ 可以马上复用，$B_0$ 却要等到 $(1,0)$ 才再次出现。若先访问 $(0,0),(1,0),(2,0),(3,0)$，连续四次都要 $B_0$。代价是要同时留住四块激活，下一列才能继续用。

沿 @fig-order 的箭头从左下角出发。左图先沿一行横走，复用绿色的 A，再折回下一行。右图把两行包在黄色区域里，每次沿一列向上走，复用底部红色的 B。两种顺序都覆盖同样六个输出块。

![逐行与两行分组的 Tile 顺序，Wright 等 [[5]](#ref-5)](images/order.png){#fig-order}

用 $G$ 表示每组的行数。令 $t$ 为从零开始的逻辑任务编号，每组有 $32G$ 个输出块。先取完整组号，再在组内按列遍历，得到

$$
i=G\left\lfloor\frac{t}{32G}\right\rfloor+(t\bmod G),\qquad
j=\left\lfloor\frac{t\bmod(32G)}{G}\right\rfloor .
$$

本例 $G$ 整除 16。普通 Grid 可以这样把 Block 编号映射成坐标，持久化工作者也可以在拿到任务号后做同样的变换。映射只改变哪些任务的编号接近，不能保证不同 SM 按编号依次完成。PyTorch 的 Triton Grouped GEMM 案例 [[5]](#ref-5) 就利用这个区别，把专家间的任务分配和专家内的 Tile 顺序分开考虑。

先把并发执行暂时拿掉，按 $t$ 顺序串行访问，每一步先读 $A_i$ 再读 $B_j$。缓存初始为空，全相联，按最近最少使用（LRU）替换，容量用 16 KiB 的整块计。实验只模拟一个 K 切片的输入，忽略写回、预取、缓存行和其他算子。下方网格显示前八列，序号来自完整的 32 列。把分组行数从 1 调到 4，观察相邻编号怎样从水平方向转到竖直方向。

<iframe src="labs/lab.html?lru" title="CTA 编号与全相联 LRU 缺失曲线" width="100%" height="1080" style="border:0"></iframe>

固定容量为 8 块，沿虚线读取五条曲线。每一项读入量都等于两类缺失次数之和乘以 16 KiB。只有 48 个不同的输入块，若都能保留，最少读入 0.75 MiB。

| 分组行数 $G$ | A 缺失 | B 缺失 | 读入量 |
|---:|---:|---:|---:|
| 1 | 16 | 512 | 8.25 MiB |
| 2 | 16 | 256 | 4.25 MiB |
| 4 | 16 | 128 | 2.25 MiB |
| 8 | 512 | 64 | 9 MiB |
| 16 | 512 | 32 | 8.5 MiB |

**从 4 行改成 8 行，B 缺失减半，总读入量却变为四倍。** 原因藏在两次访问同一块之间。把这段期间访问过的其他不同块数称为复用距离 $D$。在容量为 $C$ 块的全相联 LRU 中，下一次能命中的条件是 $D<C$。取 $G=8$，从第一列的 $A_0$ 到第二列的 $A_0$，中间有 $A_1$ 至 $A_7$ 和 $B_0$，共 8 块。容量恰好为 8 时，最早的 $A_0$ 已被逐出。

把容量加到 9，第一行能命中。对 $A_1$ 而言，在下一列读它之前还读了新的 $B_1$，间隔中出现 7 个其他 A 和两个 B。其余六行也如此。因此每组只有第一行能跨列命中，A 缺失仍有 $16+2\times31\times7=450$ 次。到 10 块时，所有 A 都能跨列复用，读入量骤降至 $(16+64)/64=1.25$ MiB。换一种访问次序，临界容量也会变。

这也给数据流术语加上了具体位置。连续消费 $B_j$ 使它在 L2 中短时驻留，表现出 Weight Stationary 的特征。与此同时，每个 CTA 沿 K 维把部分和留在寄存器等片上累加存储中，实现 Output Stationary。两种复用可以同时成立。若为了延长权重驻留时间而赶走更多激活，算子整体依然会吃亏。

真实设备上可以把改序前后的 Kernel 放进同一个性能分析器比较。@fig-gain 的顶部列出两次 H100 运行，分组版本约 2.32 ms，线性版本约 3.08 ms。红圈内是分组版本的 L2 命中率及相对变化。原文 [[5]](#ref-5) 报告约 $3.08/2.32\approx1.33$ 倍加速。图中的相对增幅约 60%，不能理解为增加 60 个百分点。

![H100 上分组与线性遍历的访存计数器对照，Wright 等 [[5]](#ref-5)](images/gain.png){#fig-gain}

这组测量只比较给定形状和实现下的调度。若要确定自己的算子是否也受益，应固定输入、Tile、精度和工作者数量，先检查输出一致性，再比较多次预热后的执行时间、L2 请求量、命中率和 DRAM 读字节。命中率提高时，如果请求总量也上升，显存读量仍可能增加。若显存流量下降而耗时基本不动，还需检查计算和片上端口是否已成为限制。

**视频 DiT 改变的是要访问的集合。** 设潜空间有 16 帧，每帧 256 个视觉 Token，单头维度 $d=128$，K 和 V 均为 BF16。每 128 个查询组成一个 Q 块，共 32 块。若每个块只看所属的 $w$ 帧非重叠窗口，且窗口与分块对齐，单头完整 K/V 仍有 $2\times4096\times d\times2$ 字节。每个 Q 块只需其中的 $w/16$，逻辑读取总量为

$$
D_{\rm KV}=32\times 2\times(256w)\times d\times2\ \mathrm{B}.
$$

在下方把全局的 16 帧调到 4 帧，连接矩阵由整片变成四个对角块。帧对从 256 减到 64，每个查询可见的 Token 从 4096 减到 1024。完整 K/V 仍占 2 MiB，每个 Q 块看到的部分从 2 MiB 缩至 0.5 MiB，32 块合计从 64 MiB 降至 16 MiB。

<iframe src="labs/lab.html?video" title="视频帧间连接与单头 K/V 工作集" width="100%" height="820" style="border:0"></iframe>

同一窗口内有 $2w$ 个 Q 块共享一份 K/V。窗口缩小后，单份工作集更容易放进缓存，潜在复用者也更少。若实现仍计算所有帧对再做掩码，就得不到跳过不可见块的读量收益。与 GEMM 改序不同，窗口化还切断了跨窗口的直接信息传递，需另行评估模型质量。

## 片上互联与跨裸片访问

假设权重已经全部命中 L2。每个 SM 仍要拿到自己的操作数，所有返回数据都得通过有限的端口。如果请求集中到同一个出口，另一个出口即使空闲也帮不上忙。双裸片 GPU 又在这条路径上增加了一种共享资源。

### Partitioned Crossbar 与端口争用

交叉开关（Crossbar）允许多组输入同时选择不同输出。两个输入选中同一输出且合计需求超过端口能力时，就需要仲裁和排队。@fig-fabric 把计算端和存储端各分成两个区域。沿紫色线可以到达本区的不同 L2 分片，若目标在另一侧，还要占用橙色连接。这里把跨区路径画成一条等效链路，便于分别计算本地和跨区压力。NVIDIA [[1]](#ref-1)  披露了 H100 的分区结构，具体端口数、路由与哈希函数不从这张图推断。

![分区交换、分片出口与显存控制器的等效连接](images/fabric.png){#fig-fabric}

片上网络（Network on Chip，NoC）还有其他组织方式。完整 Crossbar 的连接规模随输入、输出端口数的乘积增长。分区后，大量访问可以留在较小的局部交换结构里。Ring 沿相邻节点转发，远距离流量占用多段链路。Mesh 用二维相邻连接提供多条候选路径，流量能否分散取决于路由和缓冲。分层网络把局部交换和跨区传输分开，代价是上层连接可能聚集多个区域的流量。

先求一个与具体路由无关的必要条件。设 $n$ 个等带宽出口各能提供 $b$ 字节每秒，全部流量中有比例 $h$ 固定去出口 0，其余均摊到包括出口 0 在内的所有端口。若总吞吐为 $T$，最忙口的负载必须满足

$$
p_{\max}=h+\frac{1-h}{n},\qquad Tp_{\max}\le b.
$$

把 $T$ 除以全部出口的理想总带宽 $nb$，得到

$$
\eta=\frac{T}{nb}\le\frac{1}{np_{\max}}
=\frac{1}{1+(n-1)h}.
$$

在下方选择 8 个端口、50% 热点，热力图每一行代表一个等量请求源，第一列获得 56.25% 的请求，其他每列只有 6.25%。假设每口 100 GB/s，第一列满载时总量最多 177.78 GB/s，只占 800 GB/s 的 22.22%。若希望至少达到一半峰值，必须让 $h\le1/(n-1)$，八口时约为 14.29%。

<iframe src="labs/lab.html?port" title="源到目标流量热力图与出口容量上界" width="100%" height="760" style="border:0"></iframe>

增加端口数会让固定热点下的归一化曲线下降。绝对吞吐上限 $b/p_{\max}$ 仍可增长，只是增长越来越慢。对 GEMM 可以试着错开不同工作组读取同一列带的时刻，对 MoE 可以把热门专家分到不同服务位置。两种做法都需要再次检查缓存复用，错开时间过多可能让权重先被逐出。

端口模型没有包长、队列深度和路由，因而不能预测延迟分布。若继续用 BookSim 2.0 [[6]](#ref-6) 比较 Ring 与 Mesh，可固定总链路带宽预算和包长，分别注入均匀随机、转置、热点和全到一流量，再用 GEMM 或 MoE 的源目的矩阵替换合成流量。逐步提高注入率，同时记录接收吞吐、平均和 P99 延迟以及逐链路利用率。若某条中间链路先饱和，实际可达吞吐会低于上面的出口界。

### 两个计算裸片与局部性域

Blackwell 数据中心 GPU 把两个接近光刻掩模尺寸上限的计算裸片封装成一个逻辑 GPU。NVIDIA [[7]](#ref-7)  给出的片间互联规格为 10 TB/s。一个 Kernel 可以使用两侧的计算资源，程序也能用统一的设备指针引用数据。但从一个 SM 看出去，数据可能在本侧，也可能在另一侧。

@fig-domains 中每个局部性域（Locality Domain） [[8]](#ref-8) 都有计算资源、L2 和 DRAM，中间连接标为 L2 fabric。从左侧 SM 沿竖线向下，可以访问本地的存储层次。若请求需要右侧服务，域之间的连接也要承担流量。跨域通信消耗带宽和能量，即使软件只启动了一次单设备 Kernel。

![Blackwell 两个局部性域的存储层次，NVIDIA [[8]](#ref-8)](images/domains.webp){#fig-domains}

用开头的 $B_j$ 跟踪一次读取。若数据在本地 L2 命中，只使用本地返回通路。本地缺失且数据由本侧 HBM 提供时，增加一次本侧显存服务。若数据由对侧缓存提供，沿 @fig-remote 中间的紫线送出请求，橙线带回数据。若还要读对侧 HBM，右边的控制器也要参与。这里按最终服务位置分类，没有假设每一笔远端访问都先串行探测两级 L2。

![从 Die 0 观察本地服务和跨裸片返回，HBM 按服务归属分组](images/remote.png){#fig-remote}

**同时安排数据和计算。** 沿 N 维切投影，两侧分别保留一半权重列，各自产生一半输出列，代价是两侧都需要完整的 X。沿 M 维切分，X 可以各留一半，W 则需要双方访问。本例 X 为 16 MiB、W 为 32 MiB，若都采用复制缺少的那一份来消除远端读取，前者多存 16 MiB，后者多存 32 MiB。还要看后继算子要求按行还是按列接收 Y，以及权重副本能否跨多轮复用。

CUDA 13.5 [[9]](#ref-9)  提供了直接表达这种放置的方法。用 `cudaDeviceGetAttribute` 查询 `cudaDevAttrLocalityDomainCount` 和 `cudaDevAttrLocalityDomainMultiprocessorCount`。若可用域超过一个，可以用 Green Context 选择目标域的 SM 资源并创建执行流，同时用局部内存池或带 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` 的虚拟内存分配在对应域放置数据。只指定内存位置仍可能让计算在另一侧发生。域数受设备配置影响，程序应保留单域执行路径。

**少跨域不一定更快。** 考虑读取主导、缓存缺失后从 HBM 供数的阶段。把两侧 HBM 合计可用带宽记作 $B$，每侧为 $B/2$。较忙侧提供总读量的比例为 $p\in[0.5,1]$，返回数据中有比例 $r$ 需跨域，跨域有效容量为 $dB$。在时间 $\Delta t$ 内总共返回 $D$ 字节，则

$$
pD\le\tfrac12 B\Delta t,\qquad
rD\le dB\Delta t,\qquad
\eta=\frac{D}{B\Delta t}\le
\min\left(1,\frac{0.5}{p},\frac{d}{r}\right).
$$

$r=0$ 时去掉最后一项。这里的 $d$ 是给定流量方向下的教学参数，假设各方向均满足各自的容量约束。若两个方向各有独立上限，就要分别以 $r_{01},r_{10}$ 和 $d_{01},d_{10}$ 加入约束。不能把厂商的片间聚合规格直接当成某个方向的有效返回带宽。

在下方保持 $d=0.4$，先取 $p=0.5,r=0.5$。链路先满，吞吐上界为 80%。将跨域比例降到 10%，再把忙侧读取比例调到 80%，吞吐上界反而只有 62.5%。此时另一侧 HBM 只用到自身容量的 25%，跨域链路也只用到 15.625%。把 $d/r=0.5/p$ 解开得到分界 $r_*=2pd$。在分界左侧继续减少跨域流量，已经不能提高这个上界。

<iframe src="labs/lab.html?die" title="双裸片局部性与 HBM 负载的联合带宽约束" width="100%" height="820" style="border:0"></iframe>

热门专家正容易引出这种矛盾。把所有关联 Token 都调到权重所在侧，可以减少跨域读，却可能耗尽这一侧的计算名额和显存带宽。若权重只读且反复使用，可以在两侧复制热点专家，再按队列长度分配 Token。副本占用容量，更新后还要同步。若每轮路由都变化，维护副本的开销可能超过节省的读时间。

NVIDIA [[8]](#ref-8) 用 MIG 划分资源运行 Wilson-Dslash。@fig-power 的横轴为 GPU 功耗上限，纵轴是局部化相对于未局部化的加速比。在 400 W 处，作者报告最高约 2.25 倍加速。沿黑色的小规模曲线向右看，它很快落到 1 以下。功耗约束放宽后，减少跨域传输节省的功耗不再是决定因素，额外消息交换与启动延迟却仍然存在。

![不同工作规模和功耗上限下的 MIG 局部化收益，NVIDIA [[8]](#ref-8)](images/power.webp){#fig-power}

Wang 等 [[10]](#ref-10) 在八卡 B300 节点上研究 CUDA 局部性域，发现收益随访问模式而变，还观察到大块局部内存分配的额外开销。MIG 实验改变实例和通信方式，B300 研究则直接使用域级 API。验证算子时宜分开计量一次性分配、稳态执行和必要的数据重排。

## GPU I/O 与架构演进

如果 $B_j$ 还在主机内存，或者下一层要在另一颗 GPU 上消费 $Y$，片内的读写预算就只覆盖了部分工作。先辨认传输由谁发起、经过哪个边界，才能判断它能否与计算重叠。

### GPU 本地、封装内与设备间路径

@fig-io 左侧有两个数据搬运发起者。SM 可以执行加载、存储指令，把读到的数据马上交给算术指令。复制引擎（Copy Engine） [[2]](#ref-2) [[7]](#ref-7) 可以在支持的路径上执行独立的 DMA 传输，适合提前把下一批激活送到设备缓冲区。图中间的 D2D 连接在同一个 GPU 封装内，右边的 NVLink 和 PCIe 则连接其他设备。图中连线按功能分组，两个发起者都可能访问两侧内存。

![SM 访存、复制引擎和设备外部接口的逻辑边界](images/io.png){#fig-io}

以两个 GPU 接力执行投影为例。若拓扑和运行环境允许，可以先用 `cudaDeviceCanAccessPeer` [[2]](#ref-2)  查询，再在访问方启用对等访问（Peer-to-Peer，P2P）。消费者的 SM 就可以直接读取对端分配的地址。也可以先把一整块数据异步复制到本地，再由消费者重复使用。前者省去显式中转和本地副本，后者把多次远端读取换成一次批量传输。实际路径可能经过 NVLink，也可能经过 PCIe。直接寻址仍需保证生产者写完后消费者才开始读。

主机输入可以用页锁定内存、异步复制和不同的 Stream 组织双缓冲。让复制引擎写缓冲区 1 时，SM 读缓冲区 0，交换前通过事件确认传输完成和旧数据消费结束。若把每批传输和计算时间分别记为 $t_x,t_c$，处理 $q$ 批且两阶段资源独立，理想时间为

$$
T_{\rm serial}=q(t_x+t_c),\qquad
T_{\rm pipe}=t_x+t_c+(q-1)\max(t_x,t_c).
$$

例如 8 批数据每批复制 2 ms、计算 3 ms，串行需要 40 ms，理想流水需要 26 ms。首批输入和末批计算仍在关键路径上。复制写入 HBM 时，Kernel 也可能正从同一组控制器读权重。此时应在并发状态下重新测量两段时间。若二者都变长，即使时间线上出现重叠，也未必得到预计的加速。

### Hopper、Blackwell 与 Rubin 的全芯片对照

回看 @fig-gh100，Hopper 把同一计算裸片上的多个 GPC 连接到分区 L2，簇内可以经 DSM 交换数据。到 @fig-domains 所示的 Blackwell，两个计算裸片共享一个设备身份，CLC 能重新分配尚未开始的工作。这两项能力在不均衡算子中要一起考虑。把闲置工作者调来处理另一个区域的任务，可能在缩短计算尾部的同时增加远端读取。

继续沿 @fig-rubin 从中央向外看。两半计算区内反复出现 GPC 和 L2 Cache，HBM CTRL 分布在边缘。两个计算裸片由 NVIDIA High-Bandwidth Interface（NV-HBI） [[11]](#ref-11) 统一在一个封装内。左边标出面向 CPU 的 NVLink-C2C，右上角为 PCIe Gen 6，右侧 NVLink 6 通向 NVLink Switch。这几条接口有不同的目的端。

![Rubin 双计算裸片、HBM 控制器和外部接口，NVIDIA [[11]](#ref-11)](images/rubin.webp){#fig-rubin}

NVIDIA 为图中 Rubin 设计给出的上限为 224 个 SM、288 GB HBM4、22 TB/s 显存带宽和 3600 GB/s 的 NVLink 6 扩展带宽，具体可用资源随 SKU 变化。容量决定能同时放下多少权重和 KV Cache，显存带宽决定每秒能供给多少本地数据，NVLink 则影响设备间交换。一个只从本地读取的 Kernel 无法把最后两项相加作为可用读带宽。

为了比较同一条数据路径，@fig-generations 只保留计算裸片、对应 HBM 和设备互联。左列向中列增加了裸片间连接，中列向右列保留双裸片组织，同时升级显存和外部接口。图中每个绿色方框代表一组显存资源，方框数量不代表堆栈数。

![三代数据中心 GPU 的计算裸片、显存与 Scale-Up 接口 [[1]](#ref-1) [[7]](#ref-7) [[11]](#ref-11)](images/generations.png){#fig-generations}

按这三列分别做工程预算时，先确定比较的产品口径。下表取 H100 SXM5、Blackwell 数据中心双裸片设计和 Rubin 公开设计。NVLink 一行采用厂商给出的每 GPU 聚合规格，单方向有效负载还要扣除方向和协议等因素。

| 观察位置 | Hopper | Blackwell | Rubin |
|---|---|---|---|
| 计算裸片 | 1 | 2 | 2 |
| 代表性显存 | HBM3 | HBM3e | HBM4 |
| 封装内计算裸片互联 | 无需跨计算裸片 | 10 TB/s 片间互联 | NV-HBI |
| GPU 间 NVLink | 第四代，900 GB/s | 第五代，1800 GB/s | 第六代，3600 GB/s |
| 算子分析重点 | 簇内协作和分区复用 | 工作接管和域内放置 | 显存供数与外部交换的配合 |

假设下一颗 GPU 要接收全部投影结果，若累加完成后转成 BF16，输出是 $2048\times4096\times2=16$ MiB。无论前面如何多播权重或重排 CTA，这次完整传输的有效负载仍是 16 MiB。若下游恰好接受按列切分的结果，并且对应分片可以就地继续计算，才有机会消掉一部分设备间传输。这就把裸片内的局部性选择和下一层的并行布局联系起来了。

## 总结与思考

四个 CTA 读取同一个权重块，显存可能只服务一次，也可能因逐出而重复服务。TMA 多播可以把四次源端请求合为一次，四个目标仍各需一份副本。把观察范围扩大到全部 512 个 CTA，单看权重又会遗漏激活的代价，缓存仅容纳八块时，减少权重读取的收益，抵不过分组从四行扩大到八行时反复读回激活的损失。到了双裸片 GPU，减少跨域读取还可能把压力集中到一侧 HBM。判断一次优化是否有效，可以先写下各层实际需要交付的字节数，再找出这些字节经过的最忙端口，最后用相同工作负载下的完成时间验证判断。

::: {.callout-note collapse="true" title="配图来源与实验口径"}

NVIDIA 的 GH100、Grid、跨线程块交换图依次取自 [[1]](#ref-1) Figure 3、11、12，CLC 流程取自 [[3]](#ref-3) Figure 54，局部性域与功耗曲线取自 [[8]](#ref-8) Figure 1、7，Rubin 取自 [[11]](#ref-11) Figure 2。遍历顺序并排组合自 PyTorch [[5]](#ref-5) Figure 2、3，性能分析器对照取自 PyTorch [[5]](#ref-5) Figure 4。以上原图用于就图讲解，版权归各自权利人。其余结构图按公开机制和本节算例绘制。交互实验为解析计算与离散访问模拟，未用 GPU 实测校准。
:::

## 参考与引用

1. []{#ref-1}**技术文章** NVIDIA，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，2022
2. []{#ref-2}**编程指南** NVIDIA，[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html)，CUDA 12.9.1
3. []{#ref-3}**编程指南** NVIDIA，[4.14. Work Stealing with Cluster Launch Control](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html)，CUDA Programming Guide 13.5
4. []{#ref-4}**指令集规范** NVIDIA，[Parallel Thread Execution ISA Version 8.8](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html)，CUDA 12.9.1
5. []{#ref-5}**技术文章** Less Wright、Adnan Hoque、Garrett Goon，[Accelerating MoE's with a Triton Persistent Cache-Aware Grouped GEMM Kernel](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)，PyTorch，2025
6. []{#ref-6}**源码** BookSim，[BookSim 2.0](https://github.com/booksim/booksim2)
7. []{#ref-7}**架构资料** NVIDIA，[The Engine Behind AI Factories | NVIDIA Blackwell Architecture](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)
8. []{#ref-8}**技术文章** NVIDIA，[Accelerating Data Processing with NVIDIA Multi-Instance GPU and Locality Domains](https://developer.nvidia.com/blog/accelerating-data-processing-with-nvidia-multi-instance-gpu-and-numa-node-localization/)，2026
9. []{#ref-9}**编程指南** NVIDIA，[4.8. Locality Domains](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/04-special-topics/locality-domains.html)，CUDA Programming Guide 13.5
10. []{#ref-10}**预印本** Rocky Wang、Joyce Zhou、Keith Jiang、Jason Zhao，[Characterizing CUDA Locality Domains on Blackwell GPUs](https://arxiv.org/abs/2611.07535)，2026，arXiv:2611.07535v2
11. []{#ref-11}**技术文章** NVIDIA，[Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)，2026
