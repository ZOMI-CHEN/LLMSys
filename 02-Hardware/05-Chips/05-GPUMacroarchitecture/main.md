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

把输出送进下一层，问题还会变。若下一层的专家在另一块 GPU 上，留在本地 L2 的输入并不能直接供它使用。要先看目标 GPU 与发送方共享哪一层互联。以一台八卡服务器和一个 NVL72 机柜为例，可以从以下五条路径定位数据。箭头表示沿途经过的主要部件，实际读取还要沿返回方向传送数据。

| 数据所在位置 | 典型路径 | 主要共享资源 |
|---|---|---|
| 同一计算裸片 | SM → L2 → 本地 HBM | 分片端口、显存控制器 |
| 同一 GPU 的另一裸片 | 本地互联 → NV-HBI → 对侧存储层次 | 裸片间链路 |
| 同一 HGX 基板的另一颗 GPU | GPU → NVSwitch → GPU | NVLink 和交换端口 |
| 同一 NVL72 的另一计算托盘 | GPU → 铜缆背板 → Switch Tray → GPU | 机柜内 NVLink 网络 |
| 另一 NVL72 | GPU → NIC → Leaf → 必要的 Spine → NIC → GPU | 计算网注入和接收带宽 |

**操作系统的节点边界和 NVLink 域边界可以不同。** 一个计算托盘能运行自己的操作系统，多个托盘的 GPU 仍能通过 NVLink 相连。后面分析 MoE 路由时，我们会分别计算送出通信域的副本数，以及到达目标域后还要分发的副本数。

## 全芯片组织与任务分配 {#gpu-全芯片组织与任务调度}

512 个 CTA 在启动时就有确定的输出坐标，坐标却没有指定物理 SM。先在全芯片图里找出能接纳它们的资源，再看这些资源怎样随 CTA 完成而释放。

### GPC、TPC 与全芯片资源组织 {#gpctpc-与-sm-的物理组织}

沿 @fig-gh100 从上往下读，顶部 PCIe 接口下方是橙色的 GigaThread Engine [[1]](#ref-1)，负责全局工作协调，周围成组的绿色计算单元负责执行。把视线从绿色区域移向中央，两条蓝色长带标出共享 L2 Cache，左右边缘的控制器通向 HBM。底部的 NVLink 则让数据越过设备边界。这样就能分别跟踪工作分配、SM 间协作、缓存与显存访问，以及跨区域的数据传输。

![完整 GH100 的计算区、L2、显存控制器与外部接口，NVIDIA [[1]](#ref-1)](images/gh100.png){#fig-gh100}

放大其中一组计算资源，如 @fig-gpc 所示。一个 GPU Processing Cluster（GPC）包含多个 Texture Processing Cluster（TPC）。完整 GH100 的每个 GPC 有 9 个 TPC，每个 TPC 有 2 个 Streaming Multiprocessor（SM）。因此全芯片有 $8\times9\times2=144$ 个 SM。沿浅绿色引线看，左图选出一个 GPC，中图将它展开为九行，每行的两个红框对应两个 SM。再放大其中一个 SM，可以看到四个执行分区各有 Warp 调度和寄存器资源，底部的 L1 与共享内存资源由整个 SM 共用。一个普通 CTA 从开始执行到完成，使用其中一个 SM 的驻留资源。

![从完整 GH100 到一个 SM 的资源展开，左图叠加在 GH100 展示图上，右两栏按功能分组 [[1]](#ref-1) [[31]](#ref-31)](images/gpc.png){#fig-gpc}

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

沿 @fig-ultra 顶部中央的接口向下看，Blackwell Ultra 把两侧的计算区连成一颗 GPU。每侧都能找到 GPC、纵向排列的 L2 和上下两端的 HBM CTRL。外缘左侧是面向交换机的 NVLink 5，右侧是面向 CPU 的 NVLink-C2C，左上角还有 PCIe Gen 6。图中的 160 个 SM 和最高 288 GB HBM3e 属于 Blackwell Ultra 设计 [[12]](#ref-12)，不能套用到原代 B200。

![Blackwell Ultra 的双裸片与外部接口，NVIDIA [[12]](#ref-12)](images/ultra.webp){#fig-ultra}

从原代 Blackwell 开始，两个计算裸片已通过 NVIDIA High-Bandwidth Interface（NV-HBI）连接。Hot Chips 2024 的封装说明 [[13]](#ref-13) 把 10 TB/s 标在相邻裸片边缘，口径为双向合计。同一笔数据从左侧发出、右侧接收，只跨了一次界面。把两侧各自的标称数再加一次，就会重复计算。跨界后是否还要访问 HBM，要看数据由哪一级缓存提供。

::: {.callout-note collapse="true" title="封装细节：相邻裸片之间的 NV-HBI"}

@fig-hbi 右侧把连接位置标在两个裸片相邻的边上。左侧的 single edge 指这条物理边，带宽口径仍包含两个传输方向。

![原代 Blackwell 裸片边缘的互联，Tirumala 和 Wong [[13]](#ref-13)](images/hbi.png){#fig-hbi}

:::

继续沿 @fig-rubin 从中央向外看。两半计算区内反复出现 GPC 和 L2 Cache，HBM CTRL 分布在边缘。两个计算裸片由 NV-HBI [[11]](#ref-11) 统一在一个封装内。左边标出面向 CPU 的 NVLink-C2C，右上角为 PCIe Gen 6，右侧 NVLink 6 通向 NVLink Switch。这几条接口有不同的目的端。

![Rubin 双计算裸片、HBM 控制器和外部接口，NVIDIA [[11]](#ref-11)](images/rubin.webp){#fig-rubin}

NVIDIA 为图中 Rubin 设计给出的上限为 224 个 SM、288 GB HBM4、22 TB/s 显存带宽和 3600 GB/s 的 NVLink 6 扩展带宽，具体可用资源随 SKU 变化。容量决定能同时放下多少权重和 KV Cache，显存带宽决定每秒能供给多少本地数据，NVLink 则影响设备间交换。一个只从本地读取的 Kernel 无法把最后两项相加作为可用读带宽。

在 @fig-generations 上排，先从基板或计算托盘的绿色框里选出一颗 GPU。左边的 H100 模组上装有散热器，中间的 B200 基板露出了两列 GPU 的封装顶盖。右图的绿色框横跨两组液冷组件，四颗 Rubin 就在这两组冷板下面。再看下排，同样是一颗 GPU，Hopper 的 SM 与显存控制器在同一块计算裸片上，Blackwell 和 Rubin 的读请求则可能先跨越 NV-HBI，才到达负责目标地址的控制器。图中每组箭头表示显存接口，数量不对应物理通道数。

![从三代平台上的 GPU 模组看单颗 GPU 的裸片、显存与互联，从左至右为 ServeTheHome 基板实拍 [[35]](#ref-35) [[33]](#ref-33) 与 Ingrasys 托盘展示图 [[36]](#ref-36)](images/generations.png){#fig-generations}

按这三列分别做工程预算时，先确定比较的产品口径。下表取 H100 SXM5、Blackwell 数据中心双裸片设计和 Rubin 公开设计。NVLink 一行采用厂商给出的每 GPU 聚合规格，单方向有效负载还要扣除方向和协议等因素。

| 观察位置 | Hopper | Blackwell | Rubin |
|---|---|---|---|
| 计算裸片 | 1 | 2 | 2 |
| 代表性显存 | HBM3 | HBM3e | HBM4 |
| 封装内计算裸片互联 | 无需跨计算裸片 | 10 TB/s 片间互联 | NV-HBI |
| GPU 间 NVLink | 第四代，900 GB/s | 第五代，1800 GB/s | 第六代，3600 GB/s |
| 算子分析重点 | 簇内协作和分区复用 | 工作接管和域内放置 | 显存供数与外部交换的配合 |
| 代表系统 | HGX H100 | HGX B200、GB200 NVL72 | Vera Rubin NVL72 |

先从三张图共同拥有的计算区开始。即使总 SM 数足够，如果一个任务要求多个 CTA 同时落在同一个 GPC，整颗芯片的空闲名额也未必能凑成一组。

### 全局任务调度与动态工作分配 {#从-grid-到驻留-cta}

启动 Kernel [[1]](#ref-1) [[2]](#ref-2) 时，程序给出 Grid 维度、每个 Block 的线程数、动态共享内存大小以及执行流等信息。工作满足流内依赖后，硬件可以把待执行 CTA 分配给有空间的 SM。在 @fig-dispatch 中跟踪红色的 CTA 0 和 CTA 1。左图中两者独立调度，分别落在 GPC 0 和 GPC 1。右图中绿色框把两者编为一个簇，调度时必须在同一个 GPC 内为它们同时找到可用资源。图中选了两个 GPC 示范这两种情况，实际的队列、选择顺序和仲裁策略没有在图中建模。

![同一组 CTA 在独立调度和簇调度下的两种可能放置，GH100 底图见 [[31]](#ref-31)](images/dispatch.png){#fig-dispatch}

接纳一个 CTA 要同时有足够的寄存器、共享内存、Warp 和线程块名额。即使一个 SM 里还有空闲执行单元，只要剩余共享内存容不下下一个 CTA，它就得等。CTA 完成后，这些资源被收回。此前驻留的 Warp 由 SM 内的调度器逐条发射指令，全局工作分配只需决定下一份工作在哪里驻留。

假设各 CTA 等时，每个 SM 可同时驻留 $B_{\rm resident}$ 个同类 CTA，暂时忽略簇约束。把一次填满所有名额称为一波，则波数和名额填充率为

$$
P=N_{\rm SM}B_{\rm resident},\qquad
N_{\rm wave}=\left\lceil\frac{N_{\rm CTA}}{P}\right\rceil,\qquad
u_{\rm slot}=\frac{N_{\rm CTA}}{P N_{\rm wave}}.
$$

H100 SXM5 上每个 SM 若只能容纳一个 CTA，512 个 CTA 排成 4 波，最后剩 $512-3\times132=116$ 个，整体填充率为 96.97%。若网格刚好从 528 增至 529 个 CTA，末波就只有一个，填充率降至 80.15%。这种台阶称为波次量化（Wave Quantization）。真实硬件上先完成的 SM 可以继续接活，波与波之间没有全局屏障。长短任务混合时，尾部由最后完成的工作决定，填充率也不能代替 Tensor Core 利用率。

当一个逻辑 Tile 的准备工作很重，反复启动同样的 CTA 还会重复构造状态。@fig-workers 的三列都用两个 SM 处理四个 Tile。沿每列的左半边看，完成 Tile 0 后，接手 Tile 2 的可能是新启动的 CTA，也可能是仍驻留在 SM 上的原工作者。普通 Grid 为每块工作提供独立 CTA，硬件动态分配。持久化 Kernel（Persistent Kernel）保留一批工作者，在循环里按固定步幅或从队列领取 Tile，能够复用初始化结果。固定步幅遇到长短任务可能失衡，动态队列则多了领取和协调的代价。

![普通 Grid、持久化工作者与两次取消均成功的 CLC 示例，底图取自 B200 封装图 [[32]](#ref-32)](images/workers.png){#fig-workers}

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

任务数之外，每换一个专家还要找到新权重。以刚才的上投影为例，四个专家的权重矩阵形状和步长可以相同，首地址却各不相同。若按 BF16 紧密连续存储，一个专家占 $6144\times2176\times2=25.5$ MiB。第 $e$ 个专家的首地址为 $P_0+e\times25.5\,\mathrm{MiB}$。若矩阵分散分配，则从地址表读出 $P_e$。

@fig-descriptor 左侧为不同专家分别准备 TMA 描述符，右侧 Rubin [[11]](#ref-11) 让这些加载共用布局描述，在发出操作时内联覆盖指针等字段。这样，领取下一块任务的工作者可以直接带入新地址，省去反复维护内存中描述符的开销。若两个专家的布局或步长也不同，仅改变地址就不够了。这项优化减少准备工作，权重本身仍需搬运。

![相同张量布局下的专家描述符共享，NVIDIA [[11]](#ref-11)](images/descriptor.webp){#fig-descriptor}

## 跨 SM 协作与数据共享

前面的调度只要求每个输出块最终有人完成。如果希望四个 CTA 在同一时刻共享一个权重块，还要解决两个问题。四个参与者何时都在场？数据是留在一个 CTA 供其余 CTA 读取，还是分送到各自的共享内存？

### Thread Block Cluster 与分布式共享内存

Hopper 把线程块簇（Thread Block Cluster） [[1]](#ref-1) [[2]](#ref-2) 引入 CUDA 编程模型。@fig-grid 左侧的 Grid 直接由 Block 组成，右侧蓝框把若干 Block 编成一簇。硬件保证簇内 Block 在同一 GPC 中协同调度，程序可以做簇内同步。GPC 和 SM 是物理资源，簇的成员来自本次启动的 Block 索引。下一次启动可以改用另一种簇形状。

![普通 Grid 与带有线程块簇的 Grid，NVIDIA [[1]](#ref-1)](images/grid.jpg){#fig-grid}

把多个 CTA 编在一起会收紧调度条件。四个分散在不同 GPC 的空位可以容纳四个独立 CTA，却无法接纳一个四块簇。簇维度还要整除相应的 Grid 维度。CUDA 把 8 个 Block 作为可移植簇大小的上限，小型设备和较小的 MIG 实例可能更低，可用 `cudaOccupancyMaxPotentialClusterSize` [[2]](#ref-2) 查询配置限制。

这种约束换来了一条更短的交流路径。@fig-exchange 左侧，两个 A100 线程块经全局地址空间交换数据，需要写出和重新读取，并另行保证可见性。中间数据可能被 L2 接住。右侧 H100 [[1]](#ref-1) 在簇内暴露 SM 到 SM 的通路，一个 CTA 能访问同簇另一个 CTA 的共享内存。

![经全局内存交换与簇内直接交换的路径，NVIDIA [[1]](#ref-1)](images/exchange.jpg){#fig-exchange}

假设每个 CTA 分配 $S$ 字节共享内存，含 $c$ 个 CTA 的簇就能寻址 $cS$ 字节的分布式共享内存（Distributed Shared Memory，DSM）。这 $c$ 份存储由各 CTA 分别持有。沿 @fig-dsm 的青绿色线，线程写自己分配的地址。沿橙色线，线程用目标 Block 的簇内编号和同一偏移量发起远端读取。远端请求需要经过 SM 间网络，访问频率和目标集中程度会影响开销。

![四个 CTA 各写本地共享内存，橙线展示 rank 0 读取 rank 1 的路径，底图见 [[31]](#ref-31)](images/dsm.png){#fig-dsm}

同簇保证能够协作，远端访问的等待时间是否相同？Jin 等 [[14]](#ref-14) 在 H100 上改变请求 SM 和目标 SM 的位置，测量跨 SM 共享内存加载。@fig-cpc 右侧柱状图中，研究者标为 $(0,0)$ 和 $(2,2)$ 的两组平均延迟分别约为 196 和 213 个周期。即使两端都落在同一组内，不同组的结果也有差异。

![从 SM 间通信延迟推断的 GPC 内部分组，Jin 等 [[14]](#ref-14)](images/cpc.png){#fig-cpc}

左图将有相似访问特征的 TPC 归在一起，作者称这一级为 Compute Processing Cluster（CPC）。这是用微基准解释观测值的一种结构假说。程序能指定的是线程块簇，不能据此指定某个 CPC，更不能把 196 个周期当成所有远端加载的固定代价。

下面让四个 CTA 排成环，每个 CTA 只写自己的编号，再读下一个编号。启动 8 个 Block 形成两个簇，`blockIdx.x` 区分全局输出位置，`block_rank()` [[2]](#ref-2) 在每个簇里重新从零开始。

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

### TMA Multicast 与计算簇数据复用 {#tma-多播与权重块复用}

环形交换中，每份数据只有一个远端读者。回到投影，同一个 $B_j$ 要供四个消费者反复使用。如果把它留在一个 CTA 内部，每轮远端读取都要走网络。另一种办法是在数据进入簇时就用 Tensor Memory Accelerator（TMA）多播，让随后的矩阵指令就近读取。

$$
\begin{bmatrix} C_{0j}\\C_{1j}\\C_{2j}\\C_{3j}\end{bmatrix}
=
\begin{bmatrix} A_0\\A_1\\A_2\\A_3\end{bmatrix}B_j .
$$

这里 $C_{ij}$ 表示一个 K 切片的部分积。从 @fig-multicast 底部的 L2 向上看，每条青绿色箭头各送一块激活。红色箭头在簇内分叉，源端只给出一个 $B_j$，四个目标在相同的共享内存偏移接收副本。PTX 的 `cp.async.bulk.tensor` 使用 `.multicast::cluster` [[4]](#ref-4) 修饰符和 16 bit 的 `ctaMask`，位号对应目标的簇内 rank。`0x000F` 选中 0 至 3。各目的地还要正确初始化对应的事务屏障，消费者等搬运完成后才能读，生产者等使用完毕后才能覆盖这一级缓冲。

![同一列带的四个 CTA 各取自己的激活，接收同一个权重块，底图见 [[31]](#ref-31)](images/multicast.png){#fig-multicast}

把源端请求和目标端容量分开计算，就能看出多播改变了哪一段。下表只计一个流水级的有效输入，不含屏障、对齐和额外缓冲。

| 统计位置 | 各自加载 | 多播权重 |
|---|---:|---:|
| A 源端 | 64 KiB | 64 KiB |
| B 源端 | 64 KiB | 16 KiB |
| 总源端 | 128 KiB | 80 KiB |
| 全部目标 SMEM | 128 KiB | 128 KiB |

权重请求减少 $1-16/64=75\%$，总输入请求减少 $1-80/128=37.5\%$。独立请求若已在 L2 复用同一份数据，HBM 一侧的节省可能很小。反过来，即便只取一次，目的端仍要写入四份数据，簇内分发也会消耗带宽。

**簇形状决定可以合并哪些请求。** 以输出行数在前、列数在后，令簇覆盖 $m\times n$ 个输出块。沿 @fig-shapes 的青绿色箭头横向看，同一行的输出块共享激活。沿红色箭头纵向看，同一列的输出块共享权重。若两种输入都能理想多播，源端只需 $mS_A+nS_B$，目标端仍要 $mn(S_A+S_B)$。箭头表示共享集合，硬件无须让 CTA 按图中相邻顺序逐一转发。

![四个 CTA 的三种输出排布及单个 K 切片的唯一输入量，底图见 [[31]](#ref-31)](images/shapes.png){#fig-shapes}

固定 $mn=c$，由 $mS_A+cS_B/m\ge 2\sqrt{cS_AS_B}$，连续最优点满足 $m/n=S_B/S_A$。本例两块等大，$1\times4$、$2\times2$、$4\times1$ 分别需要 80、64、80 KiB。但若只支持对 B 做合并，需求变成 $cS_A+nS_B$，这时 $4\times1$ 反而更省。实际选择还要检查整数分块、网格边界、共享内存预算与簇驻留数。NVIDIA [[1]](#ref-1) 在不同算法上测得的簇收益也不同，直方图、FFT 和定价计算并没有一个通用加速比。

把 $2\times2$ 的输出排布翻译成 TMA 指令，先要约定编号。@fig-mask 左上角是 CTA 0，向下走到 CTA 1，向右走到 CTA 2。按这个顺序令 $\mathrm{rank}(m,n)=m+2n$。对一份输入的消费者集合 $\mathcal C$，把各消费者所在位设为 1，就有 $\mathrm{mask}=\sum_{q\in\mathcal C}2^q$。

![沿输出行和列分发两种矩阵输入，Colfax Research [[15]](#ref-15)](images/mask.png){#fig-mask}

例如 $A_0$ 供上面一行使用，选中第 0 和第 2 位，二进制为 `0101`。对照左侧的 A 块和上方的 B 块，四次多播可以逐笔列出。

| 源块 | 目标 rank | 目标掩码 |
|---|---|---|
| $A_0$ | 0、2 | `0x5` |
| $A_1$ | 1、3 | `0xA` |
| $B_0$ | 0、1 | `0x3` |
| $B_1$ | 2、3 | `0xC` |

四个掩码各有两位为 1，源端取 $4\times16=64$ KiB，目标端共写 $8\times16=128$ KiB。Colfax 的 Blackwell 示例 [[15]](#ref-15) 还区分了 TMA 的接收集合与 MMA 完成通知的目标。若两个 CTA 配对执行矩阵乘，必须按配对后的操作数所有权和屏障位置重算通知集合，不能照搬这四个加载掩码。

## L2 分区与显存访问 {#l2-分区与-hbm-访问}

四个 CTA 可以约好一起搬运，分属不同簇、相隔几波才开始执行的 CTA 却很难这样做。它们仍然可能复用同一个权重块，条件是第二次访问到来时，第一次取回的数据还在缓存里。

### L2 Cache、Memory Partition 与 HBM {#访存请求缓存分区与显存控制器}

在 @fig-gh100 里，横贯中部的 L2 与两侧控制器相邻。再看 @fig-ultra 和 @fig-rubin，缓存带改成纵向排列，控制器分布在各自计算区的上下边缘。框图说明哪些资源分布在一起，访问延迟需要通过测量确定。

Jin 等 [[14]](#ref-14) 按请求源和目标位置分别测量。@fig-latency 上排是 L2 命中延迟，下排是缺失后从全局内存补到 L2 的额外代价。比较中列 A100 和右列 H100，A100 上方有明显的近、远两组，H100 的 (c) 相对均匀，(f) 的缺失代价却仍有位置差异。H100 的局部缓存还会使相同地址在不同 GPC 对应不同分片，横坐标相同也不能断言物理分片完全相同。

![V100、A100、H100 上的 GPC 与存储分区访问延迟，Jin 等 [[14]](#ref-14)](images/latency.png){#fig-latency}

一次访问可以按时间顺序拆成请求传播、排队、服务和数据返回。若把未重叠的额外时间记为 $\Delta_{\rm miss}$，可写成

$$
\begin{aligned}
L_{\rm access}&=L_{\rm request}+L_{\rm queue}+L_{\rm service}+L_{\rm return},\\
L_{\rm miss}&=L_{\rm hit}+\Delta_{\rm miss},\\
\mathbb E[L]&=L_{\rm hit}+(1-h_{\rm L2})\Delta_{\rm miss}.
\end{aligned}
$$

最后一行用同一负载下的条件均值，$h_{\rm L2}$ 为命中概率。下排测量对应回填这一部分，不能当成总访问时间。若同一数据有很多等待者，缺失合并会减少下游事务，却未必消除每个等待者的排队时间。

跟踪一次已经离开 SM、需要访问 L2 的普通全局读。16 KiB 是算法分块的大小，硬件会将它拆成许多更小的事务。@fig-miss 把其中一笔读的地址和数据分开。两幅图中的红色通路都把地址送到负责它的 L2 分片，标签阵列（Tag Array）判断对应内容是否有效。若命中，数据阵列（Data Array）就能提供所需内容，沿青绿色通路返回。右图多出的两条显存连线对应缺失后的读请求与回填。图中标签与数据间的连线表达命中选择关系，两种阵列的具体访问时序由实现决定。

![同一笔全局读在 L2 命中和缺失时占用的资源，阵列与队列按功能排列，底图见 [[31]](#ref-31)](images/miss.png){#fig-miss}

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

### CTA 遍历顺序与数据局部性 {#cta-遍历顺序与-l2-局部性}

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

将全局注意力改为对齐的四帧窗口，连接矩阵由整片变成四个对角块。帧对从 256 减到 64，每个查询可见的 Token 从 4096 减到 1024。完整 K/V 仍占 2 MiB，每个 Q 块看到的部分从 2 MiB 缩至 0.5 MiB，32 块合计从 64 MiB 降至 16 MiB。

再把连续四帧放在一颗 GPU 上，四颗 GPU 各持有 0.5 MiB K/V。假设每颗 GPU 为本地所有 Q 块收齐所需的不同远端帧，每帧只接收一次。全局注意力下每卡缺 12 帧，需接收 1.5 MiB，四卡共 6 MiB。四帧窗口与分片对齐时，域外需求为零。

将下方连接方式改成错位窗口。实验把窗口循环平移半个窗口，首尾相接。仍取四帧，每卡的前两帧需要左邻的两帧，后两帧需要右邻的两帧。每帧 0.125 MiB，四卡合计接收 2 MiB。橙色格子表示远端依赖，计算流量时要在每个接收端按帧去重。两种四帧方案的逻辑读量相同，跨卡流量却不同。

<iframe src="labs/lab.html?video" title="视频帧间连接与单头 K/V 工作集" width="100%" height="820" style="border:0"></iframe>

同一窗口内有 $2w$ 个 Q 块共享一份 K/V。窗口缩小后，单份工作集更容易放进缓存，潜在复用者也更少。若实现仍计算所有帧对再做掩码，就得不到跳过不可见块的读量收益。与 GEMM 改序不同，窗口化还切断了跨窗口的直接信息传递，需另行评估模型质量。

## 片上互联与多裸片 GPU {#片上互联与跨裸片访问}

假设权重已经全部命中 L2。每个 SM 仍要拿到自己的操作数，所有返回数据都得通过有限的端口。如果请求集中到同一个出口，另一个出口即使空闲也帮不上忙。双裸片 GPU 又在这条路径上增加了一种共享资源。

### Partitioned Crossbar 与片上网络 {#partitioned-crossbar-与端口争用}

交叉开关（Crossbar）允许多组输入同时选择不同输出。两个输入选中同一输出且合计需求超过端口能力时，就需要仲裁和排队。@fig-fabric 把计算端和存储端各分成两个区域。沿红色线可以到达本区的不同 L2 分片。若左侧发出的请求要去分片 3，就要经过橙色的跨区连接，还可能与右侧 GPC 3 的请求争用同一个出口。这里把跨区路径画成一条等效链路，便于分别计算本地和跨区压力。NVIDIA [[1]](#ref-1) 披露了 H100 的分区结构，具体端口数、路由与哈希函数不从这张图推断。

![两个分区的本地请求与跨区请求，端口及控制器数量为示意，底图见 [[31]](#ref-31)](images/fabric.png){#fig-fabric}

片上网络（Network on Chip，NoC）还有其他组织方式。完整 Crossbar 的连接规模随输入、输出端口数的乘积增长。分区后，大量访问可以留在较小的局部交换结构里。Ring 沿相邻节点转发，远距离流量占用多段链路。Mesh 用二维相邻连接提供多条候选路径，流量能否分散取决于路由和缓冲。分层网络把局部交换和跨区传输分开，代价是上层连接可能聚集多个区域的流量。

实际端口会怎样表现？在 @fig-slice 中，研究者 [[14]](#ref-14) 固定一个 L2 分片，依次换不同的 SM 发起访问。左图 A100 的两个峰对应同分区和跨分区的带宽差异，右图 H100 的结果集中为单峰。结合 @fig-latency 的命中延迟，两组测量都表明 H100 的本地缓存改变了从 SM 一侧看到的访问特征。单峰并不保证大量 SM 同时访问时也没有争用。

![单个 L2 分片在不同请求源下的带宽分布，Jin 等 [[14]](#ref-14)](images/slice.png){#fig-slice}

下方把一个独立服务位置抽象成一个端口。论文测的是缓存分片，模型用的是等容量出口，稍后 NVSwitch 图里的端口则连接物理链路。三者都可用最忙出口约束总流量，端口数量与带宽需要在各自层次重新确定。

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

### NV-HBI 与双裸片局部性 {#两个计算裸片与局部性域}

Blackwell 数据中心 GPU 把两个接近光刻掩模尺寸上限的计算裸片封装成一个逻辑 GPU。NVIDIA [[7]](#ref-7) 给出的片间互联规格为 10 TB/s。一个 Kernel 可以使用两侧的计算资源，程序也能用统一的设备指针引用数据。但从一个 SM 看出去，数据可能在本侧，也可能在另一侧。

@fig-domains 中每个局部性域（Locality Domain） [[8]](#ref-8) 都有计算资源、L2 和 DRAM，中间连接标为 L2 fabric。从左侧 SM 沿竖线向下，可以访问本地的存储层次。若请求需要右侧服务，域之间的连接也要承担流量。跨域通信消耗带宽和能量，即使软件只启动了一次单设备 Kernel。

![Blackwell 两个局部性域的存储层次，NVIDIA [[8]](#ref-8)](images/domains.webp){#fig-domains}

用开头的 $B_j$ 跟踪一次读取。若数据在本地 L2 命中，只使用本地返回通路。本地缺失且数据由本侧 HBM 提供时，增加一次本侧显存服务。若数据由对侧缓存提供，沿 @fig-remote 中间的红线送出请求，橙线带回数据。若还要读对侧 HBM，右边的控制器也要参与。这里按最终服务位置分类，没有假设每一笔远端访问都先串行探测两级 L2。

![从 Die 0 观察本地服务和跨裸片返回，底图为 B200 封装展示图，HBM 按服务归属分组 [[32]](#ref-32)](images/remote.png){#fig-remote}

Wang 等 [[10]](#ref-10) 在 B300 上将发起访问的 SM 固定在裸片 0，分别把内存放在同侧、对侧，或用默认交错分配。@fig-ld 的 (a) 采用依赖加载绕过 L1。小工作集能留在 L2 时，8 MiB 一档的本地与远端分配只差约 3 ns。工作集扩大到 256 MiB 后，两者分别约为 295.3 ns 和 488.8 ns。分配在对侧的数据经首次访问后可以缓存在访问侧，因而不能给每次加载都加上固定的跨裸片延迟。

![B300 的依赖加载、持续读写与跨裸片计数器，Wang 等 [[10]](#ref-10)](images/locality.png){#fig-ld}

再看 (b) 分隔线左侧。在 256 MiB 流式访问下，同侧读带宽为 3628.1 GB/s，对侧为 2645.7 GB/s，比值约 73%。写带宽从 3219.5 降到 2351.6 GB/s。交错分配反而读到 5229.8 GB/s，因为它同时调动两侧显存。(c) 用对数坐标显示跨域传输的扇区计数，远端组比本地背景值高出多个数量级。把延迟、持续带宽和实际跨域计数一起看，才能区分数据曾被缓存、链路承担了传输和显存负载得到分散这三种现象。73% 是指定访问者和工作集的测量比值，不能直接代入下面的链路容量参数。

**同时安排数据和计算。** 沿 N 维切投影，两侧分别保留一半权重列，各自产生一半输出列，代价是两侧都需要完整的 X。沿 M 维切分，X 可以各留一半，W 则需要双方访问。本例 X 为 16 MiB、W 为 32 MiB，若都采用复制缺少的那一份来消除远端读取，前者多存 16 MiB，后者多存 32 MiB。还要看后继算子要求按行还是按列接收 Y，以及权重副本能否跨多轮复用。

CUDA 13.5 [[9]](#ref-9) 提供了直接表达这种放置的方法。用 `cudaDeviceGetAttribute` 查询 `cudaDevAttrLocalityDomainCount` 和 `cudaDevAttrLocalityDomainMultiprocessorCount`。若可用域超过一个，可以用 Green Context 选择目标域的 SM 资源并创建执行流，同时用局部内存池或带 `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` 的虚拟内存分配在对应域放置数据。只指定内存位置仍可能让计算在另一侧发生。域数受设备配置影响，程序应保留单域执行路径。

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

::: {.callout-note collapse="true" title="拓展阅读：MIG、功耗上限与局部化"}

NVIDIA [[8]](#ref-8) 用 MIG 划分资源运行 Wilson-Dslash。@fig-power 的横轴为 GPU 功耗上限，纵轴是局部化相对于未局部化的加速比。在 400 W 处，作者报告最高约 2.25 倍加速。沿黑色的小规模曲线向右看，它很快落到 1 以下。功耗约束放宽后，减少跨域传输节省的功耗不再是决定因素，额外消息交换与启动延迟却仍然存在。

![不同工作规模和功耗上限下的 MIG 局部化收益，NVIDIA [[8]](#ref-8)](images/power.webp){#fig-power}

这组实验同时改变了资源隔离、消息交换方式和功耗条件。验证 LLM 算子时，应另外控制内存放置和执行资源，分开计量一次性分配、稳态执行及必要的数据重排。

:::

## GPU 基板与超节点架构 {#gpu-io-与架构演进}

将开头投影的结果转回 BF16，$2048\times4096\times2=16$ MiB。若下一层放在另一颗 GPU，且需要完整的输出，这 16 MiB 至少要交付一次。上一层怎样多播权重、怎样改进 L2 命中率，都没有改变这次交付的大小。能否让两颗 GPU 直接交换数据，要从它们接在哪些芯片上看起。

### HGX、NVLink 与 NVSwitch {#gpu-本地封装内与设备间路径}

先看 @fig-host 的橙色线。从两颗 CPU 向下，PCIe Switch [[16]](#ref-16) 把 GPU、计算网卡和其他设备接入主机。沿某个 GPU 向上找到最近的交换芯片，再向下找一块网卡，就能初步判断两者之间的传输是否需要跨越 CPU 根端口。下方绿色框把整块 HGX 基板画成一个整体，GPU 之间还有一套图中没有展开的连接。

![双路主机、PCIe Switch、网络接口与八卡 HGX 基板，NVIDIA [[16]](#ref-16)](images/host.webp){#fig-host}

把绿色框放大到 @fig-boards。左侧 H100 基板 [[17]](#ref-17) 有八颗 GPU 和四颗 NVSwitch，右侧 B200/B100 基板仍有八颗 GPU，却只需两颗 NVSwitch。沿黑色 PCIe 线读，H100 的交换芯片能出现在主机枚举树里。右侧的主机软件经 ConnectX-7 Bridge 管理 NVSwitch。图中的 PCIe 树没有逐条绘出 NVLink。两侧 GPU 间的高速数据转发均由 NVSwitch 承担。给交换芯片发配置命令和让两颗 GPU 交换张量，走的是不同的路径。

![两代 HGX 基板上的 PCIe 管理与 NVLink 连接，NVIDIA [[17]](#ref-17)](images/boards.png){#fig-boards}

为什么 HGX H100 要装四颗 NVSwitch？先按端口数做下界估计。每颗 H100 有 18 条第四代 NVLink，八卡共需 $8\times18=144$ 个 GPU 侧链路终端。第三代 NVSwitch 每颗有 64 个 NVLink 端口，一颗或两颗都接不下。若所有端口都用于连接本机 GPU，单纯按数量只得到 $\lceil144/64\rceil=3$ 颗的下界。实际设计还要让每颗 GPU 能通过多颗交换芯片并行发送，并为向外扩展保留连接。Hot Chips 2022 给出的 DGX H100 配置 [[18]](#ref-18) 同时展示了机内全带宽与对外半带宽的设计目标。按另需 72 个外联端口计算，$144+72=216$，三颗只能提供 192 个，四颗才够。在这张设计图上，每颗 GPU 向四颗交换芯片分别引出 4、4、5、5 条链路，合计 18 条。具体机器是否装有外联模块需另查配置。

在 @fig-boardpath 的基板实拍图上，两列 GPU 中间是两颗 NVSwitch。以左上角的 GPU 0 向右下角的 GPU 7 写一块结果为例，发起端按对端地址产生写事务，数据沿 NVLink 发往交换芯片，再从目的端口送到 GPU 7。图中选取经过 NVSwitch 0 的一条路径，多条链路可以并行工作。

![HGX B200 上的一条跨卡写入路径，编号仅用于跟踪本例，摄影 Eric Smith，ServeTheHome [[33]](#ref-33)](images/boardpath.png){#fig-boardpath}

如果改由 GPU 7 发起远端读，小的请求先从 GPU 7 发往 GPU 0，大的返回数据仍从 GPU 0 流向 GPU 7。判断哪个方向先饱和时，要跟着有效载荷走。

@fig-switch 右侧是第三代 NVSwitch 的 NVLink 端口 [[18]](#ref-18) [[19]](#ref-19)，物理层 PHY 收发信号，数据链路层 DL 处理链路传输，事务层 TL 将事务交给端口逻辑。目的信息经 Routing 选择出口，数据穿过左侧 $64\times64$ 的交叉开关 XBAR，走到对应输出端口。若几个输入都向 GPU 7 的同一条链路发送数据，XBAR 能连接这些端口，出口却只能按自身的速率排出。

![第三代 NVSwitch 的端口、交叉开关与 SHARP 单元，AISystem [[19]](#ref-19)，原图见 Hot Chips [[18]](#ref-18)](images/switch.png){#fig-switch}

再沿端口逻辑下方的 SHARP Controller、SHARP ALU 和 Scratch SRAM 看另一种工作。若集合通信库为支持的归约建立了组，控制器跟踪参与者和进度，计算单元合并到达的部分结果，暂存区保存尚未完成的状态。这样可以先汇合再发送，减少部分链路上的重复传输。普通 P2P 写只需路由和转发，不执行这一步。后面的 MoE 加权合并也有自己的数值和同步要求，不能看到交换机有 ALU 就认定它会自动完成归约。

如果 $B_j$ 还在主机内存，或者下一层要在另一颗 GPU 上消费 $Y$，片内的读写预算就只覆盖了部分工作。先辨认传输由谁发起、经过哪个边界，才能判断它能否与计算重叠。

从 @fig-io 左下角的主机 DRAM 出发，一批输入经内存控制器、PCIe 根端口和 PCIe 链路进入 H100。右上角的复制引擎（Copy Engine） [[2]](#ref-2) [[7]](#ref-7) 可以用 DMA 把输入搬到设备缓冲区。沿旁边的红线看，SM 执行加载指令，把读到的数据交给算术指令。两条路径都会用到设备存储系统，所以复制和计算能够同时发起，仍可能争用显存带宽。图中的 PCIe 5.0 ×16 每方向约 64 GB/s 是取整后的标称值 [[1]](#ref-1)，实际有效载荷速率还要扣除协议开销。

![主机到 H100 SXM5 的 DMA 与 SM 访存路径，CPU 底图取自 ZOMI 示例，GH100 底图见 [[31]](#ref-31)](images/io.png){#fig-io}

::: {.callout-note collapse="true" title="对等访问与双缓冲"}

以两个 GPU 接力执行投影为例。若拓扑和运行环境允许，可以先用 `cudaDeviceCanAccessPeer` [[2]](#ref-2) 查询，再在访问方启用对等访问（Peer-to-Peer，P2P）。消费者的 SM 就可以直接读取对端分配的地址。也可以先把一整块数据异步复制到本地，再由消费者重复使用。前者省去显式中转和本地副本，后者把多次远端读取换成一次批量传输。实际路径可能经过 NVLink，也可能经过 PCIe。直接寻址仍需保证生产者写完后消费者才开始读。

主机输入可以用页锁定内存、异步复制和不同的 Stream 组织双缓冲。让复制引擎写缓冲区 1 时，SM 读缓冲区 0，交换前通过事件确认传输完成和旧数据消费结束。若把每批传输和计算时间分别记为 $t_x,t_c$，处理 $q$ 批且两阶段资源独立，理想时间为

$$
T_{\rm serial}=q(t_x+t_c),\qquad
T_{\rm pipe}=t_x+t_c+(q-1)\max(t_x,t_c).
$$

例如 8 批数据每批复制 2 ms、计算 3 ms，串行需要 40 ms，理想流水需要 26 ms。首批输入和末批计算仍在关键路径上。复制写入 HBM 时，Kernel 也可能正从同一组控制器读权重。此时应在并发状态下重新测量两段时间。若二者都变长，即使时间线上出现重叠，也未必得到预计的加速。

:::

### GB200 与 Vera Rubin NVL72 {#hopperblackwell-与-rubin-的全芯片对照}

把交换芯片从八卡基板移到独立托盘，计算节点的范围和 GPU 高速互联的范围就可以分别设计。@fig-gbtray 上半部有两个灰色区域 [[20]](#ref-20)，每区一颗 Grace CPU 通过 NVLink-C2C 连接两颗 Blackwell GPU，构成一个 GB200 Superchip。两组共用一个计算托盘。上边橙色的 ConnectX-7 提供计算网出口，侧边通过 PCIe 连接 BlueField 和本地设备。最下方是独立的交换托盘。

![GB200 计算托盘与九个交换托盘之间的实际连接，NVIDIA [[20]](#ref-20)](images/gbtray.png){#fig-gbtray}

从 GPU 0 下方选一束彩线，穿过 Cable Cartridge，到达下面九个 Switch Tray 中的一个。每个交换托盘装两颗交换 ASIC，图中每颗 GPU 都连到分布在九个托盘中的 18 颗交换芯片。要访问另一计算托盘的 GPU，可以从两者共同连接的交换芯片转出，无须依次经过九个托盘。交换层提供多条并行路径，九个托盘对应九组可选路径。

在 @fig-rack 左侧找到机柜中间的九层交换托盘。上方是十个计算托盘，下方还有八个。沿浅绿色引线看右上方的开盖实拍，后排并列四颗 Blackwell GPU，前面是两颗 Grace CPU。中间的交换托盘拆掉了冷板，可以看到两颗 NVSwitch 和向机柜背部引出的线束。

![GB200 NVL72 跨托盘写入。左侧为 NVIDIA 机柜正视图 [[20]](#ref-20)，右侧为 The Register 的开盖实拍 [[34]](#ref-34)，上下两幅复用同一张计算托盘照片](images/rack.png){#fig-rack}

顺着青绿色箭头，从上图最左边的 GPU 0 出发。数据经机柜背部的铜缆组件 [[21]](#ref-21) 到达中图左侧的 NVSwitch 0，再经另一束铜缆送到下图最右边的 GPU 67。虽然数据从机柜上部送到了下部，沿途只经过一颗交换芯片。

插入托盘时，后部连接器与固定在机架中的线缆组件对接。这里的 NVLink spine 指机柜背部布线，下一节中 Leaf 上方的 Spine 则是主动转发数据的网络交换机。

沿计算侧和交换侧各数一次，可以核对是不是漏算了连接。计算侧有 $18\times4=72$ 颗 GPU，交换侧有 $9\times2=18$ 颗 ASIC。按双向聚合口径，每颗 GPU 的 18 条链路各贡献 100 GB/s，每颗交换芯片连接 72 颗 GPU。于是

$$
\begin{aligned}
B_{\rm GPU}&=72\times1.8=129.6\ \mathrm{TB/s},\\
B_{\rm tray}&=9\times(2\times72\times0.1)=129.6\ \mathrm{TB/s}.
\end{aligned}
$$

两式数的是同一组链路的两端。若把它们相加，就把每条连接重复计数。单个发送者也无法独占这个总数。以全双工对称链路为例，单 GPU 单向上限为 900 GB/s。发送开头的 16 MiB，即使没有其他流量、忽略启动和协议开销，序列化时间也至少约 $16\times2^{20}/(900\times10^9)=18.64$ 微秒。

GB200 调优指南 [[22]](#ref-22) 将一个 NVL72 机柜划分为 18 个四卡计算托盘。同一机柜内两个不同操作系统实例的进程要先建立通信上下文、交换内存映射并协调访问权限。平台和软件支持多节点 NVLink 时，张量可以走上述机柜内路径。仅仅看到进程位于不同主机，还不足以断定它们一定要经过 RDMA 网卡。

Vera Rubin 保留了每托盘四颗 GPU 的组织。沿 @fig-vrtray 上面的横线看，两颗 Vera CPU 各连接两颗 Rubin GPU。再向下看，每颗 GPU 对应一组 ConnectX-9，每组有两个 SuperNIC，各向计算网提供一条 800 Gb/s 连接。中部的 BlueField-4 提供另一组网络服务。这里采用 NVIDIA Spectrum-X 参考设计 [[23]](#ref-23)，具体端口分工随平台配置而变。

![Vera Rubin 计算托盘的 CPU、GPU、ConnectX-9 与 BlueField-4，NVIDIA [[23]](#ref-23)](images/vrtray.webp){#fig-vrtray}

在 @fig-vrpath 左侧的计算托盘上，找到顶排最右边的 GPU 3。目标在本机柜的 NVLink 域内时，沿青绿色线就能找到机柜中段的交换托盘。若目标在另一机柜，沿蓝色虚线向下找到 ConnectX-9，两个端点分别接入两个计算网络平面。两条蓝色实线各标 800 Gb/s，表示这颗 GPU 对应的两个网络出口。中间的 BlueField-4 不在图示的计算网传输路径上。

![Vera Rubin 的两类通信出口，左侧为 Ingrasys 计算托盘展示图 [[36]](#ref-36)，右侧为 NVIDIA 机柜图 [[23]](#ref-23)，网口按双平面方案标注 [[29]](#ref-29)](images/vrpath.png){#fig-vrpath}

在 @fig-vrrack 左图中，沿铜管可以找到四块小冷板。图中的 S0 至 S3 标出冷板下方四颗交换 ASIC [[24]](#ref-24) [[25]](#ref-25) 的位置。底边的橙色保护盖罩住了对接机柜背部线缆的连接器。右侧将 72 颗 GPU 分上下两排绘出，中间的交换层共有 36 颗芯片，每颗提供 72 个面向 GPU 的 NVLink 6 端口。任选一颗 GPU，它连接全部 36 颗交换芯片。这个全互联语义由交换层实现，不需要为每对 GPU 各布一根直连线。

![Vera Rubin 的交换芯片位置与单个 NVLink 域，左图为 ServeTheHome 实拍 [[37]](#ref-37)，右图为 NVIDIA 拓扑图 [[24]](#ref-24)](images/vrrack.png){#fig-vrrack}

两代机柜占用相同数量的计算和交换托盘。区别在于相同托盘数背后，GPU 面向交换层的并行连接数量发生了变化。按下表从交换侧复算，Rubin 每托盘提供 $4\times72\times0.1=28.8$ TB/s，九个托盘恰好匹配 GPU 侧预算。

| 资源 | GB200 NVL72 | Vera Rubin NVL72 |
|---|---:|---:|
| 计算托盘 × 每托盘 GPU | 18 × 4 | 18 × 4 |
| GPU 总数 | 72 | 72 |
| 交换托盘 × 每托盘 ASIC | 9 × 2 | 9 × 4 |
| 交换 ASIC 总数 | 18 | 36 |
| 每 GPU 双向 NVLink | 1.8 TB/s | 3.6 TB/s |
| GPU 侧双向合计 | 129.6 TB/s | 259.2 TB/s |

交换芯片怎样管理链路和执行归约，见 [6.5 NVLink 与 NVSwitch](../../06-Networks/05-NVLink/section.qmd)。整机部署见 [8.2 超节点架构](../../08-Clusters/02-Supernodes/section.qmd)。

机柜内带宽翻倍后，哪些传输能变快？只要目标仍在这 72 颗 GPU 中，分发过程就有机会使用更多 NVLink 资源。一旦目标在另一个独立的 NVLink 域里，还要另算 ConnectX 和计算网络的容量。

## 跨节点数据通路与模型部署

回到投影层，如果目标专家在另一机柜，通常可以让它的权重留在当地 HBM，把需要参与运算的 Token 送过去。此时有两次选择会影响通信量。先选哪个 GPU 和网卡把 Token 送出本域，再决定目标域的多个专家是否各收一份远端副本。

### GPUDirect、ConnectX 与跨超节点通信

先观察 DGX H100 SuperPOD [[26]](#ref-26) 的计算网。@fig-superpod 底部按可扩展单元（Scalable Unit，SU）排列服务器，中间是 Leaf，上面是 Spine。不同节点的同编号网卡接入相同的一组接入交换机，这种按接口位置组织的通路称为 Rail。图中展示的是承载训练通信的 InfiniBand 计算网。训练数据和检查点可以走独立的存储网，设备配置与监控走管理网，不能把三者的端口相加估计一次 All-to-All。

![DGX H100 SuperPOD 的 InfiniBand 计算网，NVIDIA [[26]](#ref-26)](images/superpod.png){#fig-superpod}

以一次 GPUDirect RDMA 写 [[27]](#ref-27) 为例。发送方的 SM 先把结果写入 GPU 缓冲区。通信软件完成显存注册、建立队列和远端访问授权，确认数据已经就绪后，源端 ConnectX 可以通过 PCIe 直接读取显存中的有效载荷。报文经过计算网络，目标 NIC 按已授权的地址将数据 DMA 写入接收 GPU 的缓冲区。接收方还要按通信协议确认完成与可见性，才能让专家 Kernel 读取。省下的是两端经主机内存中转的大块复制，控制、同步和 PCIe 传输仍有成本。内存注册和完成通知的细节见 [6.8 RDMA 与 GPUDirect](../../06-Networks/08-RDMA/section.qmd)。

沿 @fig-pxn 的两种颜色追踪 DGX-A 的 GPU 0 到 DGX-B 的 GPU 3。若从近端 NIC 0 注入，而目的端接在 Leaf 3，报文可能从 Leaf 0 上行到 Spine 再下行。NCCL 2.12 的 PXN [[28]](#ref-28) 允许先用源节点的 NVLink 把数据送到 GPU 3 附近，再经 NIC 3 注入。若两端 NIC 3 挂在同一 Leaf，报文就能在接入层转出。

![同一对 GPU 直接跨 Rail 与借道 NVLink 的两条路径，NVIDIA [[28]](#ref-28)](images/pxn.png){#fig-pxn}

这条路径在源端多传了一次数据，换来的是避开部分上行链路，以及把多个发送者发往同一目的地的小消息聚合的机会。若源端 NVLink 已被其他通信占满，或者其他 GPU 也都选择同一代理，代理缓冲区、PCIe 路径和 NIC 队列就可能先饱和。选择代理之前，要看整条路径中最忙的一段。

换到 Vera Rubin 的 Spectrum-X 以太网参考设计 [[29]](#ref-29)，@fig-planes 下方是 @fig-vrtray 的四颗 GPU，上方是两个独立的计算网络平面。沿一颗 GPU 的两个 CX-9 端点向上，分别进入 Plane 1 和 Plane 2。每个平面有四台 Leaf 和两台 Spine。源和目的若在同一 Leaf，数据可在这一层转发，否则需要经过该平面的一台 Spine。

![三个 Vera Rubin NVL72 的双平面计算网络，NVIDIA [[29]](#ref-29)](images/planes.webp){#fig-planes}

在这个设计中，一个 SU 包含三个机柜，因而共有 $3\times18=54$ 个托盘、$54\times4=216$ 颗 GPU。每颗 GPU 有两条 800 Gb/s 计算网连接，共 432 条，每个平面分到 216 条。每个平面按四条 Rail 均分，每台 Leaf 向下接 54 条逻辑连接。这里统计的是端点链路，物理线缆可能合并多个端口。**这仍是三个独立的 72 GPU NVLink 域。** 两个平面负责把它们连起来，并没有将其合并为一个 216 GPU 的 NVLink 域。

以一颗 GPU 同向发出 16 MiB 为例。两条链路都能有效利用时，注入上限为 $2\times800/8=200$ GB/s，理想发送时间至少为 83.89 微秒。若实际只有一个平面承载这次传输，下界增至 167.77 微秒。这里还没有计入 PCIe、排队和接收端写入时间。反过来，若多颗 GPU 同时把数据发给一个热门专家，首先要检查的是目标的两条接收链路，即使全网其他端口仍然空闲。

### MoE Dispatch、Combine 与数据局部性

沿用前文的 LLMSys-500B-A40。一个 Token 的隐藏维度为 6144，BF16 激活大小为 $S=6144\times2=12288$ B，即 12 KiB。路由器在 256 个路由专家中选 16 个。假设其中 4 个在源域，另外 12 个分属三个远端域，每域四个不同 GPU 各运行一个目标专家。这里单独构造四个通信域的例子，未限定为上面的三机柜 SU。若一个节点对应一个域，就可以按节点去重。若多个计算托盘共享 NVLink，聚合范围还可扩大到整个域。

逐分支发送时，每个远端专家都收到完整输入，跨域共需 $12S=144$ KiB。若先按目标域分组，每域只接收一份。接收代理本身消费一份，再通过 NVLink 分给另外三颗 GPU。设远端分支数为 $F$，涉及的非空目标域数为 $R$，则

$$
D_{\rm direct}=FS,\qquad
D_{\rm network}=RS,\qquad
D_{\rm local}=(F-R)S.
$$

这个等式假设每个分支落在不同 GPU，所有接收代理都是消费者。若同一 GPU 承载多个目标专家，本地还可进一步去重。若代理并不消费数据，则要多算它向真正消费者的交付。源域四个专家的处理在两种方案中相同，表中略去。

| 每个 Token 的有效载荷 | 逐分支 | 按目标域去重 |
|---|---:|---:|
| 跨域 Dispatch | 144 KiB | 36 KiB |
| 目标域内额外分发 | 0 | 108 KiB |
| 两段合计 | 144 KiB | 144 KiB |

在下方增加目标域数量，观察每行首个深色方块。它代表一次独立的远端接收。12 个分支分布在 12 个域时，去重不再节省跨域流量。若集中在同一域，跨域只需 12 KiB，代理却要另外分出 11 份。实验将分支尽量均匀地分配到各域，只计算 Dispatch 激活，忽略路由索引、协议头、对齐、重传和 Combine。

<iframe src="labs/lab.html?ep" title="MoE 跨域 Dispatch 与域内扇出" width="100%" height="890" style="border:0"></iframe>

要判断节省的 75% 能否转成吞吐收益，可以把跨域和域内可用的单向有效带宽记为 $B_n$ 和 $B_l$。假设同一发送者串行注入，先按最保守的方式将域内转发也串行计入，且暂不计启动开销，则两种时间预算分别为

$$
T_{\rm direct}=\frac{FS}{B_n},\qquad
T_{\rm grouped}=\frac{RS}{B_n}+\frac{(F-R)S}{B_l}.
$$

当 $F>R$ 且 $B_l>B_n$ 时，省下的跨域传输时间超过新增的本地搬运时间。若三个目标代理可以并行，域内关键路径取最忙代理的字节数，本例是 36 KiB。若收发还能按块重叠，稳态间隔由较慢的一段决定。对小消息，额外排队与同步开销可能吃掉全部差额，因此字节数只给出第一步判断。

真实实现怎样让远端接收和域内分发衔接起来？看 Hybrid-EP [[30]](#ref-30) 的 Dispatch。@fig-epdispatch 以一个 CUDA Block 为一条处理通道，虚线框负责跨节点 RDMA。来自同一 Rail 的远端输入进入 GPU 内存后，G2S Warpgroup 把它和本地 Token 送进 SM 内的共享内存 FIFO，S2G Warpgroup 再按路由写往本节点各目标 GPU 的输出缓冲区。不同阶段在不同数据块上同时工作，FIFO 既缓冲速率差异，也需要为生产者和消费者提供同步。

![Hybrid-EP 的 Dispatch 数据通路，NVIDIA [[30]](#ref-30)](images/dispatch-ep.webp){#fig-epdispatch}

专家完成计算后，原 Token 需要的是 $y=\sum_{e\in\mathcal E}g_e f_e(x)$。每个专家的结果已经不同，再按输入地址去重会丢掉贡献。可行的办法是在本地先得到部分和 $y_r=\sum_{e\in\mathcal E_r}g_e f_e(x)$，再在源端累加各域的 $y_r$。权重应在约定阶段应用一次，部分和的精度、归约次序和回传格式共同决定数值误差及通信量。

@fig-epcombine 的上排先由域内工作组读入多个结果，在 SM 的 CUDA Core 上以较高精度做部分累加。RDMA 工作组 [[30]](#ref-30) 将部分结果送到对应 Rail 的 GPU，下排的接收与归约阶段完成剩余累加，再把结果写回。图中比 Dispatch 多出的归约工作组、两侧 FIFO 和中间缓冲都占用资源。即便每域最后只返回一个向量，也需要先确认传输精度，才能计算 Combine 的字节数。

![Hybrid-EP 的 Combine 分层累加与回传，NVIDIA [[30]](#ref-30)](images/combine-ep.webp){#fig-epcombine}

## 总结与思考

从一个 SM 出发，16 KiB 的权重块可能在本地 L2 命中，也可能要经 NV-HBI 从另一裸片取得。若专家已经在另一颗 GPU 上驻留，移动一个 12 KiB 的 Token 往往更合算。先查两颗 GPU 是否共享 NVLink 域，再沿 NVSwitch 或 ConnectX、Leaf、Spine 找到接收端。在 12 个远端分支的例子里，按目标域去重把 108 KiB 转到了域内，总交付量仍为 144 KiB。工程上应为每段路径分别记录方向、有效载荷和并发发送者，再用最忙端口的服务时间检验布局。这样才能判断下一步该改 CTA 顺序、调整专家位置，还是更换通信路径。


::: {.callout-note collapse="true" title="配图来源与实验口径"}

NVIDIA 的 GH100、Grid、跨线程块交换图依次取自 [[1]](#ref-1) Figure 3、11、12，CLC 流程取自 [[3]](#ref-3) Figure 54，局部性域与功耗曲线取自 [[8]](#ref-8) Figure 1、7，Rubin 取自 [[11]](#ref-11) Figure 2。遍历顺序并排组合自 PyTorch [[5]](#ref-5) Figure 2、3，性能分析器对照取自 PyTorch [[5]](#ref-5) Figure 4。Blackwell Ultra、NV-HBI、Rubin 描述符分别来自 [[12]](#ref-12) Figure 1、[[13]](#ref-13) 第 11 页、[[11]](#ref-11) Figure 3。CPC、访存延迟和分片带宽摘自 [[14]](#ref-14) Figure 7、8、13，多播示例来自 [[15]](#ref-15) Figure 2。B300 测量组合自 [[10]](#ref-10) Figure 1–3。

HGX 系统与基板见 [[16]](#ref-16) Figure 3 和 [[17]](#ref-17) Figure 1.5、1.6。交换芯片图采用 AISystem [[19]](#ref-19) 的 06DeepNvswitch11，对应 [[18]](#ref-18) 第 14 页。GB200 机柜及托盘连接图见 [[20]](#ref-20) Figure 2、5。Vera Rubin 机柜与计算托盘的对应关系见 [[23]](#ref-23) Figure 1–3，域内拓扑见 [[24]](#ref-24) Figure 11。计算网、PXN 和双平面分别来自 [[26]](#ref-26) Figure 5、[[28]](#ref-28) Figure 2、[[29]](#ref-29) Figure 16。Hybrid-EP 两图取自 [[30]](#ref-30) Figure 2、3。

GH100 底图取自 NVIDIA [[31]](#ref-31) 的 Hopper 芯片展示图。B200 封装展示图与 HGX B200 基板实拍分别取自 HardwareZone [[32]](#ref-32) 的产品报道和 ServeTheHome [[33]](#ref-33) 的基板特写。基板与托盘的斜拍图按同一平面的边缘校正透视，照片中的器件高度与遮挡仍会影响位置判断。GB200 开盖图展示拆去冷板的样机，Vera Rubin 托盘的芯片位置则依据 NVIDIA 硬件指南 [[25]](#ref-25) 标注在冷板上。SM 内部单元、队列与缓存分片按讲解需要展开，连线表示数据经过的部件。图示编号仅用于跟踪算例，箭头也不表示芯片或电路板的实际布线。

以上原图用于就图讲解，版权归各自权利人。其余结构图按公开机制和本节算例绘制。交互实验为解析计算与离散访问模拟，未用 GPU 实测校准。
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
12. []{#ref-12}**技术文章** NVIDIA，[Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)，2025
13. []{#ref-13}**会议报告** Ajay Tirumala、Raymond Wong，[NVIDIA Blackwell Platform: Advancing Generative AI and Accelerated Computing](https://hc2024.hotchips.org/assets/program/conference/day1/64_HC2024.NVIDIA.TirumalaWong.pdf)，Hot Chips 2024
14. []{#ref-14}**论文** Zhixian Jin 等，[Uncovering Real GPU NoC Characteristics: Implications on Interconnect Architecture](https://people.ece.ubc.ca/aamodt/publications/papers/realgpu-noc.micro2024.pdf)，MICRO 2024
15. []{#ref-15}**技术文章** Colfax Research，[CUTLASS Tutorial: GEMM with Thread Block Clusters on NVIDIA® Blackwell GPUs](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/)，2025
16. []{#ref-16}**参考架构** NVIDIA，[Components](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)，HGX AI Factory H100/H200/B200
17. []{#ref-17}**技术指南** NVIDIA，[NVIDIA Fabric Manager](https://docs.nvidia.com/datacenter/tesla/pdf/fabric-manager-user-guide.pdf)，Release 2.3，2025
18. []{#ref-18}**会议报告** Alexander Ishii、Ryan Wells，[THE NVLINK-NETWORK SWITCH: NVIDIA’S SWITCH CHIP FOR HIGH COMMUNICATION-BANDWIDTH SUPERPODS](https://hc34.hotchips.org/assets/program/conference/day2/Network%20and%20Switches/NVSwitch%20HotChips%202022%20r5.pdf)，Hot Chips 2022
19. []{#ref-19}**课程** ZOMI 团队，[NV Switch 深度解析](https://infrasys-ai.github.io/aisystem-docs/02Hardware04NVIDIA/06DeepNvswitch.html)，AI System
20. []{#ref-20}**参考架构** NVIDIA，[Key Components of the DGX SuperPOD](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html)，DGX GB200
21. []{#ref-21}**技术报道** Patrick Kennedy，[This is the NVIDIA DGX GB200 NVL72](https://www.servethehome.com/this-is-the-nvidia-dgx-gb200-nvl72/)，ServeTheHome，2024
22. []{#ref-22}**调优指南** NVIDIA，[Understanding Your Grace-Blackwell Systems](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/system.html)，NVIDIA GB200 NVL Multi-Node Tuning Guide
23. []{#ref-23}**参考架构** NVIDIA，[System Hardware](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware)，Vera Rubin NVL72 AI Factory
24. []{#ref-24}**技术文章** NVIDIA，[Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)，2026
25. []{#ref-25}**用户指南** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxvr-user-guide/hardware.html)，NVIDIA DGX VR NVL72 User Guide
26. []{#ref-26}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)，DGX H100 SuperPOD
27. []{#ref-27}**技术指南** NVIDIA，[Developing a Linux Kernel Module using GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/)，GPUDirect RDMA 13.5
28. []{#ref-28}**技术文章** NVIDIA，[Doubling all2all Performance with NVIDIA Collective Communication Library 2.12](https://developer.nvidia.com/blog/doubling-all2all-performance-with-nvidia-collective-communication-library-2-12/)，2022
29. []{#ref-29}**参考架构** NVIDIA，[Network Logical Architecture](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/network-logical-architecture)，Vera Rubin NVL72 AI Factory
30. []{#ref-30}**技术文章** NVIDIA，[Optimizing Communication for Mixture-of-Experts Training with Hybrid Expert Parallel](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/)，2026
31. []{#ref-31}**产品图** NVIDIA，[NVIDIA Hopper Architecture H100 Die](https://iprsoftwaremedia.com/219/files/20222/nvidia-hopper-architecture-h100-die.jpg)，2022
32. []{#ref-32}**技术报道** Vijay Anand，[NVIDIA’s new 200-billion transistor Blackwell B200 GPU will tackle XXXL-sized generative AI models](https://www.hardwarezone.com.sg/pc/components/feature-nvidia-blackwell-b200-gpu-will-tackle-xl-sized-generative-ai-models-secure-accelerated-computing)，HardwareZone，2024
33. []{#ref-33}**技术报道** Eric Smith，[New Shots of the NVIDIA HGX B200](https://www.servethehome.com/new-shots-of-the-nvidia-hgx-b200-astera-labs/)，ServeTheHome，2024
34. []{#ref-34}**技术报道** Tobias Mann，[One rack. 120kW of compute. Taking a closer look at Nvidia’s DGX GB200 NVL72 beast](https://www.theregister.com/on-prem/2024/03/21/a-closer-look-at-nvidias-120kw-dgx-gb200-nvl72-rack-system/912087)，The Register，2024
35. []{#ref-35}**技术报道** John Lee，[Touring the NVIDIA AI Servers at the ASUS SC23 Booth](https://www.servethehome.com/touring-the-ai-servers-at-the-asus-sc23-booth-nvidia/)，ServeTheHome，2023
36. []{#ref-36}**产品资料** Ingrasys，[NVIDIA Vera Rubin NVL72](https://www.ingrasys.com/solutions/NVIDIA/nvidia_verarubin_nvl72_/)
37. []{#ref-37}**技术报道** Patrick Kennedy，[Gigabyte NVIDIA Vera Rubin and More at NVIDIA GTC 2026](https://www.servethehome.com/gigabyte-nvidia-vera-rubin-and-more-at-nvidia-gtc-2026/)，ServeTheHome，2026
