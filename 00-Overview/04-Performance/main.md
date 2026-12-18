<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 0.4 大模型性能建模 (DONE)

::: {.source-credit}
By ZOMI
:::

一个推理服务每秒输出的 Token 数从 482.2 增加到 587.4，按时完成的请求却从每秒 23.99 个降到 14.25 个。用户在等什么？这组数据来自固定种子的 240 个请求教学仿真。保持 16 个活跃槽位，把目标到达率从 24 提高到 32 请求/s，首 Token 延迟的第 99 百分位就从 124.7 ms 升到了 775.3 ms。本节沿同一条请求轨迹，判断哪些等待让请求错过了时限。

@fig-performance-questions 给出分析顺序。先数计算量 $F$（FLOPs）、峰值驻留容量 $M$（字节）、指定存储边界上的访存量 $Q$（字节）和跨设备通信量 $V$（字节），再用算力、带宽与执行依赖估计耗时 $T$（秒）。把每次执行放回请求时间线，才能判断有多少请求同时满足首 Token 和逐 Token 延迟目标。

![性能建模的五个问题。从任务的工作量出发，解释资源约束、实际执行、服务体验与有效产出](images/performance-five-questions.png){#fig-performance-questions width="70%"}

## 大模型计算负载建模 {#sec-performance-workload}

@fig-performance-blocks 对比了两种模型的一层 FFN。Dense 对所有 Token 使用同一套权重。MoE 先按路由把 Token 分给专家，各专家用自己的权重处理收到的这批 Token，然后合并结果。图中标出了 Backbone 的参数总量和每个 Token 的激活参数量，均为近似值。单个 Token 的激活规模由 Top-k 等配置决定，整批请求会用到多少个专家，需要另外统计。

![同为 Transformer Block，Dense FFN 使用固定权重，MoE 路由使各专家接收不同数量的 Token](images/performance-dense-moe-blocks.png){#fig-performance-blocks}

即使使用同一种 Decode 算法，MoE 每个专家收到的 Token 数也会随路由变化，因而各专家的矩阵形状可能不同。@fig-performance-workload-variability 将这种变化与固定形状计算和动态生成放在一起。后一类任务的生成长度、迭代次数或工具分支往往要在运行时才能确定，因此除了估计均值，还要估计分布。

![固定形状、条件路由和动态生成的负载](images/performance-workload-variability.png){#fig-performance-workload-variability}

### 从矩阵乘得到计算量

先看一个 GEMM。设 $X\in\mathbb R^{m\times k}$、$W\in\mathbb R^{k\times n}$，输出 $Y=XW$ 的 $mn$ 个元素各需要 $k$ 次乘加。一次乘加计 2 FLOPs，故 $F=2mkn$。FLOPs 表示工作量，FLOP/s 才是执行速率。按第 0.3 节的三次矩阵乘估算训练量时，冻结层和只在末位置计算的 LM Head 都要按实际路径计数。

同样是增加输入行数，因果 Attention 的 Prefill 在每层有 $S(S+1)/2$ 个位置对，Decode 追加一个位置只需 $S+1$ 对。MoE 则把 $m$ 行分给专家。若每行路由到 $k_e$ 个专家，各专家收到 $m_e$ 行，则 $\sum_e m_e=mk_e$。对同宽的 SwiGLU 专家，三次投影共需 $6df_e\sum_e m_e$ FLOPs，其中 $d$、$f_e$ 分别是输入与中间宽度。相同的总计算量可以分成形状完全不同的 GEMM。

把模型前向和反向所需的计算，与执行中额外做的计算分开统计。$F_{\mathrm{model}}$ 是给定工作负载下按模型路径计入的有用运算。激活重计算会再次执行某些前向项，tile 对齐、辅助转换或训练算法则可能引入额外算术。执行 FLOPs 可分解为

$$
F_{\mathrm{executed}} = F_{\mathrm{model}} + F_{\mathrm{recompute}} + F_{\mathrm{extra}}.
$$

### 混合精度的计算和存储口径

同一个 GEMM 改用 FP8，乘加次数不变，输入的字节数和可用的矩阵指令却会变化。Transformer Engine [[1]](#ref-1) 的 FP8、MXFP8 和 NVFP4 配方还采用了不同粒度的缩放。比较字节数时，要把块缩放系数、填充和额外副本计入。

沿 @fig-performance-precision 的两条支路看，前向可以读取量化权重，优化器仍可保留高精度主权重。反向的累加、梯度通信和参数更新也能分别选精度。下文以 FP8 混合精度作训练比较基准，各阶段用实际指令对应的峰值估算时间。

![混合精度训练的主权重、激活、计算、通信与更新路径。每条支路的精度可独立配置](images/performance-precision-paths.png){#fig-performance-precision}

### 驻留、逻辑访存与物理流量

显存容量取决于某一时刻有哪些张量仍需保留。若第 $i$ 个张量有 $N_i$ 个元素、每元素 $b_i$ bytes，其逻辑容量是 $N_i b_i$。规划每设备容量时，需要在整条时间线上求同时存活张量之和的最大值，并加入通信缓冲、工作区及分配器余量。以 BF16 权重和梯度各 2 bytes、FP32 主权重 4 bytes、AdamW 两个 FP32 矩共 8 bytes 的教学基线为例，每个普通可训练参数占 16 bytes。分片以后须在每个 Rank 上计持久状态与临时反量化、聚合或梯度缓冲的峰值。稀疏更新的主机查表参数需要独立核算。

逐项核对每个张量何时分配、何时释放，就能算出哪些占用会叠加成显存峰值。以某个 Rank 的逻辑内存为例，$M_W$ 是模型权重，$M_G$ 是梯度，$M_O$ 包含优化器状态和另保留的主权重，$M_A$ 是保存给反向的激活。推理的 $M_{\mathrm{state}}$ 可包含固定递归状态及卷积缓存。令 $t$ 为执行时间，工作区和临时缓冲按各自生命周期计入，则

$$
\begin{aligned}
M_{\mathrm{train,peak}} &=
\max_t\,[M_W(t)+M_G(t)+M_O(t)+M_A(t)+M_{\mathrm{temp}}(t)],\\
M_{\mathrm{infer,peak}} &=
\max_t\,[M_W(t)+M_{\mathrm{KV}}(t)+M_{\mathrm{state}}(t)+M_{\mathrm{workspace}}(t)].
\end{aligned}
$$

回到 GEMM，假设输入、权重和输出同时驻留，分别占 $b_Xmk$、$b_Wkn$、$b_Ymn$ 字节。若每个输入只读一次、输出只写一次，三项之和也是理想访存量。连续执行十次时，同一份权重仍只占一份容量，但按次读取的逻辑字节要累计十次。缓存复用可能减少 HBM 流量，重复装载和对齐又可能增加流量，最终需要用硬件计数器核实。

::: {.callout-note collapse="true" title="纯权重容量的量级对照"}
![以 50B 和 500B 为 Backbone 规模的近似值，比较不同权重位宽的容量](images/performance-weight-capacity.png){#fig-performance-weights}
:::

推理状态也有这种差异。参考 MoE 在 32K 历史、单序列、BF16 下驻留约 1.781 GiB。一次 Decode 若每层选 2048 个历史位置，主 KV 只读 108 MiB，但索引键仍需扫描 96 MiB。历史拉长到 128K，前者不变，后者增到 384 MiB。只测主 Attention 会漏掉索引扫描的代价。

[第 0.5 节的状态实验](../05-Models/section.qmd#sec-reference-cache)可对照不同结构的驻留、读取和并发上限。只比较单序列容量时，也可查看[四种缓存布局的容量对照](labs/performance-lab.html?view=cache)。对于 MoE，整批用到的权重还取决于[专家覆盖和放置](../05-Models/section.qmd#sec-reference-routing-sensitivity)。

### 设备间有效载荷

以 W06 的一个 Decode 步为例。$B$ 条序列各生成一个 Token，每个 Token 选择 $k_e$ 个路由专家，远端分配占比为 $\rho$。一次 Dispatch 的总有效载荷为 $V=B k_e d b\rho$，其中 $d$ 是隐藏宽度、$b$ 是元素字节数。取 $B=32$、$k_e=16$、$d=6144$、BF16、$\rho=7/8$，每层发送 5.25 MiB。Combine 按同样形状返回，两段合计 10.5 MiB，索引和协议开销另计。

下面几种传输都可以先从张量形状和精度算字节，再注明统计的是单 Rank、整组还是某条链路。

| 传输语义 | 常见对象 | 计算范围 |
| --- | --- | --- |
| AllReduce | DP 梯度或 TP 部分和 | 每 Rank 输入与算法实际收发 |
| AllGather | 恢复分片参数或拼接输出 | 分片大小、参与 Rank 及落地完整副本 |
| ReduceScatter | 带归约的分片梯度 | 输入全块到输出分片的收发 |
| All-to-All | MoE Dispatch 与 Combine | 每对源和目标 Rank 的 Token 分配与远程命中 |
| 阶段间状态搬运 | Prefill–Decode 的 KV、Attention–FFN 的激活、Rollout 权重、多模态特征 | 按每条状态流的复用、版本、传输精度和批数计费 |

上例的 5.25 MiB 分布在整个并行组。哪台设备接收最多、哪些链路同时被多个专家占用，决定了最后一个结果何时返回。把字节数换成时间，必须注明所用带宽对应的设备或网络边界。

## 大模型系统性能建模 {#sec-performance-bounds}

给定模型的计算量和数据移动量，可以估算设备执行时间，再把通信、并行效率和串行依赖纳入端到端边界。

### 算术强度、Roofline 与 Memory Wall

Roofline [[2]](#ref-2) 以一个算子在指定存储边界搬运的字节数为分母。设工作量为 $F$ FLOPs，在 HBM 边界搬运 $Q$ bytes，计算峰值为 $P$ FLOP/s，带宽为 $B_{\mathrm{HBM}}$ bytes/s。则算术强度为 $I=F/Q$，吞吐上界和时间下界分别为

$$
P_{\mathrm{attainable}}\le \min(P,B_{\mathrm{HBM}}I),\qquad
T_{\mathrm{kernel}}\ge \max\!\left(\frac{F}{P},\frac{Q}{B_{\mathrm{HBM}}}\right).
$$

当 $I<P/B_{\mathrm{HBM}}$ 时，带宽给出的上界更低。转折处 $I^*=P/B_{\mathrm{HBM}}$ 称为平衡点。算力增长快于可用带宽时，算子需要更高的数据复用才能达到新的峰值。增加片上复用、减少中间结果写回或压缩操作数，都可以提高该边界的算术强度。

![片上寄存器和缓存、HBM 与互联的多级数据路径。各边界使用各自的流量计数](images/performance-memory-hierarchy.png){#fig-performance-memory-hierarchy width="70%"}

存储层次改变时，每层的 $Q_i$ 也要重新计算。考虑 HBM、片上缓存及跨主机接口时，可以写出 $\max(F/P,\max_i Q_i/B_i)$ 作为理想时间的共同下界。一个 tile 可能只从 HBM 读取一次，却在片上缓存和寄存器之间被多次分发。访问路径串行、核函数启动、低占用率与争用都会使实际时间超过这个下界。Nsight Compute 的分层 Roofline [[3]](#ref-3) 给出了把不同硬件层次的流量统计映射到各自上界的方法。

用 $Q_i$ 表示在层 $i$ 实际搬运的字节，$I_i=F/Q_i$。当每层认定为一个共享带宽约束，并用同一段执行的 $F$ 计数时，有

$$
P_{\mathrm{attainable}}
\leq \min(P_{\mathrm{peak}},B_{\mathrm{L2}} I_{\mathrm{L2}},
           B_{\mathrm{HBM}} I_{\mathrm{HBM}}, B_{\mathrm{link}} I_{\mathrm{link}}).
$$

如果加一层 L2 复用能减少 HBM 的物理读取，HBM 对应的性能上限就会提高，L2 本身的带宽保持原值。若主机查表或跨卡访问也位于依赖链上，互联项还可能成为新上界。还要沿执行时间线单独算通信启动和等待。

对 $X_{m\times k}W_{k\times n}=Y_{m\times n}$，可以独立指定三个张量的存储宽度。令 $b_W,b_X,b_Y$ 为平均每元素字节数，$Q_{\mathrm{extra}}$ 为同一存储边界额外穿越的缩放系数、转换缓冲或重读流量，则一次理想读写的算术强度为

$$
I(m)=\frac{2mkn}{b_Wkn+b_Xmk+b_Ymn+Q_{\mathrm{extra}}}.
$$

W4A16 可取 $b_W=0.5,b_X=2$，W8A8 可取 $b_W=b_X=1$。计算峰值单独选取，取决于反量化后实际使用 BF16 指令还是原生低精度计算。若已经将块缩放摊入 $b_W$ 或 $b_X$，$Q_{\mathrm{extra}}$ 只计其余流量。

以单个方形线性层 $X_{m\times 6144}W_{6144\times 6144}$ 为例。操作数按给定精度存储、输出为 BF16，假定三者各穿过 HBM 一次。用 $d=6144$、每操作数元素 $b$ bytes，可得

$$
I(m)=\frac{2md^2}{b(d^2+md)+2md}.
$$

固定 HBM 带宽 2 TB/s，默认用原生 FP8、峰值 1 PFLOP/s、$m=32$。工作点为 63.0 FLOP/B，低于 500 FLOP/B 的平衡点，上界约 126 TFLOP/s。若只把权重存成 8 位，输入仍为 BF16，就要回到通式取 $b_X=b_Y=2$，且峰值按实际计算指令另选。

面板把 BF16、FP8、MXFP8、FP4 的教学峰值分别设为 0.5、1、1、2 PFLOP/s。FP8 忽略张量缩放开销，MXFP8 每 32 个元素另计 1 字节，FP4 每 16 个元素另计 1 字节。固定 32 行，四种强度依次约为 31.7、63.0、61.1、111.1 FLOP/B。再固定原生 FP8，从 Decode 的 32 行切到 Prefill 的 256 行和训练的 1024 行，观察权重复用怎样使工作点跨过平衡点。三档只代表同一层的输入形状，整模型选项另按 8K 历史和逻辑流量估算。

<iframe title="混合精度 Roofline仿真" src="labs/performance-lab.html?view=roofline" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开 Roofline 仿真](labs/performance-lab.html?view=roofline)

[]{#sec-performance-ffn-intensity}**对照 Dense FFN 与专家上投影。** 将上面的通用公式应用于参考模型的一条 SwiGLU 输入投影。两种模型的输入宽度均为 6144。Dense 投影输出宽度为 30720，单个专家的宽度为 2176。固定输入与输出为 BF16，忽略缩放元数据与重读，并假设各张量只穿过 HBM 一次。

| 投影形状 | 输入行数 | BF16 权重 | 权重 1 byte/元素 |
| --- | ---: | ---: | ---: |
| Dense FFN 单分支 | 32 | 31.80 FLOP/byte | 63.21 FLOP/byte |
| 单专家 FFN 单分支 | 32 | 31.38 FLOP/byte | 61.55 FLOP/byte |
| 单专家 FFN 单分支 | 16 | 15.84 FLOP/byte | 31.38 FLOP/byte |

若一层有 256 个 Token，每个 Token 均匀选择 16 个路由专家，256 个专家平均各收到 16 行输入。单专家上投影使用表中的 16 行作形状对照，真实行数由路由决定。1 byte 权重列只折算搬运量，设备算力需要按内核实际使用的指令选择。[比较 Dense 与专家投影曲线](../05-Models/labs/architecture-lab.html?experiment=gemm)

H100 SXM 的产品规格 [[4]](#ref-4) 给出 80 GB HBM、3.35 TB/s HBM 带宽和带结构化稀疏的 Tensor Core 峰值。将 BF16、FP8 稀疏值减半，稠密理论峰值分别约 989.5、1979 TFLOP/s，平衡点约为 295、591 FLOP/B。前面的 $m=32$ 算例仍在 HBM 段。即使达到 3.35 TB/s，FP8 的理想上界也约为 211 TFLOP/s。若同一算子的片上 L2 搬运量达到 HBM 的 8 倍，且假设 L2 可用带宽 16 TB/s，L2 对应的上界就只有 $16\times63/8\approx126$ TFLOP/s。这里 L2 流量与带宽是教学设定，示范如何用实际计数替换它们，以及瓶颈为何会随缓存与低精度计算迁移。

**小 Batch Dense Decode 的权重读取。** @fig-performance-dense-trace 示意访存时间在单步中的占比。以参考 Dense 模型 Batch 1、8K 历史为例，每步约有 98.73 GB 逻辑访问量。若这些字节全部经过同一层存储，且 40 ms 全部用于搬运，达到 25 Token/s 至少需要约 2.47 TB/s 聚合带宽。实际部署中，跨步复用可能减少 HBM 读量，重读、分片不均与同步也会改变时间预算。

![权重读取占据较长时间时的小 Batch Dense Decode 时间线。阶段长度为示意](images/performance-dense-decode-trace.png){#fig-performance-dense-trace}

### Communication Wall 与 α–β 模型 {#sec-performance-network}

单次传输 $n$ bytes 可以先用 $\alpha+n\beta$ 拟合，$\alpha$ 为固定启动延迟，$\beta=1/B_{\mathrm{link}}$ 为每字节传输时间。小消息的改进空间通常在启动和轮数，大消息则主要受有效带宽、拓扑割带宽或最忙端口约束。对 $p$ 个 Rank 的 Ring AllReduce，每个 Rank 有 $n$ bytes 输入，Reduce-Scatter 和 AllGather 各走 $p-1$ 轮，每轮发送 $n/p$ bytes。忽略归约计算、调度与竞争时，

$$
T_{\mathrm{ring}}(p,n)\approx
2(p-1)\alpha+\frac{2(p-1)}{p}\frac{n}{B_{\mathrm{link}}}.
$$

这里 $B_{\mathrm{link}}$ 是该模型中的单向有效带宽，发送与接收可并行。推导依赖等分块、同时推进和均匀链路。机间与机内带宽不同，或者流量压在少数链路上时，应分层建模或直接用对应规模的通信曲线。对 All-to-All 来说，必须查看源到目的流量矩阵和最忙 Rank，应按实际通信过程分别计算各阶段时间。

**先找网络切面。** 取一组把通信两端分隔开的上联链路。设 $Q_{\mathrm{cut}}$ 为同一方向必须经过这些链路的字节数，$B_{\mathrm{cut}}$ 为该方向的可用总带宽，则这组流量完成的时间满足 $T\ge Q_{\mathrm{cut}}/B_{\mathrm{cut}}$。同时检查最忙发送和接收端口各自的注入或接收带宽，并取这些约束的最大值。多个独立方向应分别计数。对分为 Dispatch 和 Combine 的一次交换，还要检查两段之间的计算依赖，不能把往返字节直接代入单阶段单向带宽。

单阶段通信的平衡消息大小为 $D^*=\alpha B_{\mathrm{eff}}$。当链路为 100 GB/s、启动时间 5 µs 时，$D^*$ 为 500,000 bytes。1 KiB 消息约需 5.010 µs，256 KiB 约需 7.621 µs，4 MiB 约需 46.943 µs。对照启动项与传输项，减半启动时间主要影响小消息，加倍带宽主要影响大消息。大消息的实测曲线可能因链路共享出现多个斜率。

| 主约束 | 常见现象 | 对应检查 |
| --- | --- | --- |
| Compute Wall | 大 GEMM 或 DiT 的算术预算占主路径 | Tensor Core 指令类型与 tile 效率 |
| Memory Wall | 小 Batch Decode 或长上下文状态大量搬运 | HBM 字节、缓存命中和算术强度 |
| Communication Wall | 多节点 TP、MoE All-to-All 或策略权重同步形成暴露等待 | 每 Rank 字节、消息分段、远程比例和最慢链路 |

仿真固定全局工作量，单 Rank 计算时间 120 ms，每 Rank 梯度桶 1 GB，$\alpha=3\,\mu s$，$B_{\mathrm{link}}=100$ GB/s。假设 Rank 数翻倍可使计算时间减半，且一半计算时间与通信满足重叠依赖。$p=8$ 时，计算 15 ms，通信 17.542 ms，其中 7.5 ms 可隐藏，迭代约 25.042 ms。$p=16$ 时迭代降到 22.590 ms，设备数翻倍只缩短约 9.8% 的剩余时间。通信桶的传输量已接近每 Rank 2 GB，计算部分与供重叠的时间仍随 Rank 数缩短。

**PD 与 AF 的传输频次。** Prefill–Decode 分离在请求从 P 池迁到 D 池时交接模型状态。若预填充已经得到首 Token，交接通常位于首 Token 到后续生成的依赖链上。若入口等待交接后才提交首 Token，也要计入 TTFT。Attention–FFN 分离则在每个分离层发送激活，再取回 FFN 输出。先忽略重叠、切块和拓扑，令 $\alpha$ 为单次启动、$B_{\mathrm{link}}$ 为单向有效带宽，则

$$
T_{\mathrm{PD}}\simeq\alpha+\frac{V_{\mathrm{state}}}{B_{\mathrm{link}}},\quad
T_{\mathrm{AF}}\simeq2N_l\left(\alpha+\frac{B_{\mathrm{act}}d\,b}{B_{\mathrm{link}}}\right).
$$

这里 $N_l$ 是分离层数，$B_{\mathrm{act}}$ 是本轮输入行数，$d$ 和 $b$ 分别是宽度和每元素字节数。PD 主要看一次传输的状态量，AF 每层都要往返，启动时间也会累加。具体的资源池配比见[第 0.3 节](../03-Execution/section.qmd#sec-execution-inference)。

**MoE 的最慢分支。** 即使专家都放在 GB200 NVL72 [[5]](#ref-5) 的高速域内，路由不均也会推迟汇合。忽略阶段重叠时，一层的时间可近似写成

$$
T_{\mathrm{dispatch}}+\max_r\left[\max\left(\frac{F_r}{P_r},\frac{Q_r}{B_{\mathrm{HBM},r}}\right)\right]+T_{\mathrm{combine}}.
$$

这里 $r$ 表示 Rank。把热门专家分散到更多设备可能缩短最慢分支，但若因此跨域，Dispatch 和 Combine 也会变慢。

@fig-performance-moe-trace 将负载差异展开到各 Rank 的执行时间线上。热专家所在的 Rank 更晚到达汇合点，已完成本地计算的 Rank 会等待。解释某个 Rank 的 collective 耗时时，应区分到达时间差与实际传输时间。

![MoE 专家负载不均时的 Rank 时间线。最慢分支推迟汇合，阶段长度为示意](images/performance-moe-rank-trace.png){#fig-performance-moe-trace}

### 关键路径、局部加速和排队

把算子、传输、同步和主机调度写成带时长的有向无环图。若节点 $v$ 历时 $t_v$，$C(v)$ 为最早完成时间，则 $C(v)=t_v+\max_{u\in{\mathrm{pred}}(v)}C(u)$。根节点的前驱完成时间取零。独立资源上的分支可以并行，只有在汇合处等待较慢的分支。共享同一设备或链路的操作还需加入实际排队或资源互斥依赖。$\max(T_{\mathrm{comp}},T_{\mathrm{comm}})$ 对应完全重叠的理想情况，无法重叠的部分应沿实际关键路径累加。

@fig-performance-dag 的左支执行 3 和 2 ms 两段计算，右支先传输 4 ms 再计算 4 ms。若分支资源独立，汇合 1 ms 的总时间为 $\max(3+2,4+4)+1=9$ ms。同一组节点全串行需要 14 ms。若传输使计算也因共享内存控制器降速，就要更新阶段耗时，或者添加资源约束重排时间线。

![两个分支并行、在 Merge 汇合的关键路径](images/performance-critical-path.png){#fig-performance-dag}

分支图先画清哪些操作要等前一步完成。再到设备时间线上看，计算、数据搬运和通信有多少能同时进行。并行分支全部结束后才能继续，因此重叠到底省了多少时间，要看最后完成的那一支。

![串行与异步重叠的时间轴。重叠需要数据就绪，并使用可并行推进的资源](images/performance-compute-overlap.png){#fig-performance-overlap}

Amdahl 定律 [[6]](#ref-6) 给出固定负载下优化某个串行时间分量的直觉。若该分量原占端到端时间 $f$，提速 $s$ 倍，其余耗时固定，则总加速比为 $1/(1-f+f/s)$。例如 GEMM 占关键路径 60%，单独加速 2 倍，端到端约为 $1.43\times$。当通信或其他阶段变成新关键路径时，需要重算 $f$ 或直接更新执行图。

回到开头的服务。即使 GEMM 的性能接近上界，一个已经到达却还未获得槽位的请求仍在等待。估计用户延迟，还要把队列接到执行图之前。

在线服务还要记录 GPU 之前的排队。Little 定律 [[7]](#ref-7) 给出稳态平均在途数 $\bar L=\lambda\bar W$，其中 $\lambda$ 为同一统计边界的长期吞吐率，$\bar W$ 为平均停留时间。若平均吞吐为 20 请求/s，每个请求从进入队列到完成平均停留 0.5 s，平均约有 10 个请求在途。队列内的在途数需要使用纯等待时间，整条服务路径则包含执行时间。这条关系给出平均量的约束，尾延迟还取决于到达的突发性、服务时间分布和调度策略。

## 训练与后训练性能指标 {#sec-performance-training}

训练吞吐要结合有效的模型计算和实际工作量来看。后训练还要计入轨迹生成、反馈和策略更新占用的时间。

### 训练吞吐、MFU 与 HFU

这里把一次 optimizer 更新算作一个训练 step。若一次更新处理 $D_{\mathrm{step}}$ 个训练 Token，耗时 $T_{\mathrm{step}}$，全局吞吐为 $D_{\mathrm{step}}/T_{\mathrm{step}}$。需要交代有效输入 Token、填充 Token 和有监督的 Token 各自的口径。把吞吐除以设备数可以得到每设备归一化吞吐，单个 Rank 的工作份额还受并行方式影响。

PaLM [[8]](#ref-8) 的效率讨论区分模型有效运算和执行中的重计算。设每步模型口径的有效计算量为 $F_{\mathrm{model}}$，含重计算和其他额外操作的执行 FLOPs 为 $F_{\mathrm{executed}}$，设备匹配精度的合计理论峰值为 $P_{\mathrm{fleet}}$，则在统一计数口径下，

$$
{\mathrm{MFU}}=\frac{F_{\mathrm{model}}}{T_{\mathrm{step}}P_{\mathrm{fleet}}},\qquad
{\mathrm{HFU}}=\frac{F_{\mathrm{executed}}}{T_{\mathrm{step}}P_{\mathrm{fleet}}}.
$$

HFU 的额外计算可包括执行的激活重计算，需明示统计范围。若存在多种峰值口径，可规定一个参考精度报告归一化 MFU，并另报告混合路径的时间预算。GPU Busy 表示采样窗中设备执行活动的时间占比。一个长期活跃的访存 kernel 仍可能具有低 MFU。若重计算释放的内存用于增大 microbatch，某些 GEMM 可能效率更高，也可能增加每步工作量，需同时报告吞吐、MFU 和数值对应的工作负载。

保留参考峰值定义下的 MFU，再单独估计混合精度利用率。若 $N$ 个同类设备执行按精度或计算通路分组的 $F_d$，该组单设备峰值为 $P_d$，各组平均均衡、占用同一计算资源并在此资源上串行，则

$$
T_{\mathrm{ideal,compute}}=\sum_d\frac{F_d}{NP_d},\qquad
\eta_{\mathrm{mixed}}=\frac{T_{\mathrm{ideal,compute}}}{T_{\mathrm{step}}}.
$$

例如每设备执行 0.2 PFLOP 的 FP8 GEMM 和 0.1 PFLOP 的 BF16 GEMM，峰值分别为 1 和 0.5 PFLOP/s。理想计算时间是 0.4 s。如果完整 step 为 0.8 s，混合口径得到 50%。把全部 FLOP 都用 FP8 峰值归一化则得到 37.5%。两种分母回答不同问题，混合估计应写清分组与串并行假设。带重计算的 FLOP 也要按发生的精度归入对应项。

用 W01 的一次更新对比 MFU 和 HFU。取 128 卡，每卡参考峰值 2 PFLOP/s，全局 4,194,304 Token。Dense 已计入的算子约为 1.2574 EFLOPs/步，分块 GDN 核心等未展开项另计。假设激活重计算额外增加 20% 的运算，两种布局的步时如下。

| 训练指标 | 基线 | 开启重计算 |
| --- | ---: | ---: |
| 完整 Step Time | 8.930 s | 9.800 s |
| 模型 FLOPs | 1.2574 EFLOPs | 1.2574 EFLOPs |
| 含重计算的执行 FLOPs | 1.2574 EFLOPs | 1.5089 EFLOPs |
| 全局吞吐 | 469,668 Token/s | 427,990 Token/s |
| 每卡吞吐 | 3,669 Token/s | 3,344 Token/s |
| MFU | 55.0% | 50.1% |
| HFU | 55.0% | 60.1% |

这里的 Step Time 是算例设定值。开启重计算后设备执行了更多运算，HFU 升高，训练吞吐却下降了约 8.9%。如果重计算使更大的 microbatch 成为可能，应把峰值激活显存与重新测得的步时一起放进表中。

### 扩展收益与集群有效训练时间

固定全局工作量，$p_0$ 个设备的步时为 $T(p_0)$，扩容到 $p$ 个设备后的强扩展效率是

$$
\eta_{\mathrm{strong}}(p;p_0)=\frac{T(p_0)/T(p)}{p/p_0}.
$$

前面的梯度桶例子以假想的单 Rank 120 ms 为基准，8 Rank 约为 59.9%，16 Rank 约为 33.2%。真实模型应取能够装下权重、优化器和激活，且固定工作负载可以完整执行的最小集群作为基准。如果扩容时也按比例增加全局 Batch，使每设备负载大致保持不变，那么弱扩展可看 $T(p_0)/T(p)$。两者需要报告固定了哪些量。增大训练 Batch 可能改变优化轨迹，达到相同质量所需的 Token 数也要测量。

| 指标 | 常用范围 | 对应问题 |
| --- | --- | --- |
| Kernel Time | 单设备单个算子 | 算子本身在哪里受限 |
| Step Time | 一次完整参数更新 | 数据、执行与通信重叠后的关键路径 |
| Active Training Time | 工程定义的正常训练阶段 | 稳态吞吐能维持多久 |
| Wall-clock Time | 从开始到规定停止条件 | 保存、评估、故障与恢复是否吞掉扩展收益 |

长作业还需定义观测窗口。稳态训练步的活跃时间可以占作业墙钟时间的一部分，余下时间来自输入等待、保存、评估或故障恢复。把回滚后重做的 step 从净进度中扣除，可用最终持久化的有效 Token 数除以作业墙钟时间，得到集群有效吞吐。比较集群时同时列出稳态吞吐、墙钟吞吐与回滚损失，能区分算子慢和有效训练时间少这两类问题。

例如把稳态吞吐记为 $X$，若墙钟时间中有 92% 用于推进最终保留的训练步，则有效吞吐为 $0.92X$。若加卡后保存与恢复占用的时间上升，仅凭稳态步时会高估扩容收益。

### 混合精度与 Time-to-Quality

MLPerf Training [[9]](#ref-9) 将达到规定质量门槛用作训练计时的停止条件。设验证指标第一次满足预定阈值时已处理 $D_q$ 个 Token，平均有效吞吐为 $R$。在把训练阶段之外的固定开销另计的近似下，$T_q\simeq D_q/R+T_{\mathrm{fixed}}$。真实实验应固定数据、评估频率、停止规则和模型质量指标，报告门槛是否达到，必要时对多个随机种子估计方差。

只比较可随训练量变化的部分。设低精度吞吐为基线的 $s$ 倍，达到同一目标要额外处理比例为 $\delta$ 的 Token，则

$$
\frac{T_{\mathrm{low}}}{T_{\mathrm{base}}}=\frac{1+\delta}{s}.
$$

基线以 100,000 Token/s 处理 1T Token，需要约 115.74 天。取 $s=1.6$、$\delta=0.2$，低精度方案用时为基线的 75%，约 86.81 天。若多用 60% 的 Token，吞吐优势恰好抵消。可在[达标时间算例](labs/performance-lab.html?view=quality)中改变这两个量。

Cim 等 [[10]](#ref-10) 在 MI355X 上用 Llama 3.1–8B 与 C4 进行 MXFP4 预训练。论文报告，确定性 $H_{16}$ 配方相对 FP8 的稳态吞吐提高约 20%，达到目标多用 8%～9% 的 Token，端到端提速约 9%～10%。[验证困惑度曲线](https://arxiv.org/pdf/2605.09825v4#page=3)展示了各配方接近同一门槛的过程。换模型或数据后需要重新测量。

### RL Rollout 与策略更新

@fig-performance-rl 中，生成器采样轨迹，环境或奖励模型给出反馈，训练端消费轨迹并发布权重。同步采样时，同一提示的 8 条轨迹可能要等最慢的一次工具调用。异步执行则要检查等待过久的样本是否因策略过旧而失效。

![后训练的轨迹生成、环境、奖励、策略更新与权重同步。端到端训练用 Time-to-Quality 衡量](images/performance-rl-pipeline.png){#fig-performance-rl}

后训练需要分别计量生成、反馈和更新的产出。轨迹可能提前结束，也可能等到策略已更新后才进入训练，因此生成 Token 吞吐、有效轨迹数和实际消费量应各自记录。

| 后训练指标 | 计时或统计边界 |
| --- | --- |
| Rollout Token Throughput / Trajectories/s | 生成 Token 和终态轨迹分别计数，标明截断及失败轨迹 |
| Reward / Verifier Throughput | 反馈或验证完成量，记录失败与积压 |
| Weight Synchronization Latency | 从训练端发布到生成端可用 |
| Policy Staleness | 生成采用的策略版本与消费时最新已发布版本之差 |
| Environment Wait Time | 每轨迹等待外部工具、环境或沙箱的累计时间及分布 |
| Rollout/Training Balance | 有效轨迹的产生、丢弃和训练消费速率 |
| Time-to-Quality | 从作业开始到外部质量指标达标的墙钟时间 |

verl 的计时表 [[11]](#ref-11) 将生成、奖励、参考模型、Actor 更新、验证和权重同步都作为独立计时项。若系统先出现轨迹积压，再出现策略过旧和样本丢弃，这些量能区分“生成器慢”和“训练端消费不过来”。

MLPerf Training v6.1 的后训练任务 [[12]](#ref-12) 用固定的 grouped pass@4 质量目标计墙钟时间，将异步轨迹收集、策略权重传输、训练和评估纳入同一作业。单步 MFU 改善后，作业时间仍可能由环境或评估制约。比较完整方案时要固定质量门槛与验证规则。

若预筛在奖励模型之前，每秒生成 $R_g$ 条轨迹，有效比例为 $p_{\mathrm{valid}}$，奖励与训练容量分别为 $R_r,R_t$，消费率上限为 $\min(R_g p_{\mathrm{valid}},R_r,R_t)$。例如每秒生成 1000 条，筛后剩 800 条，奖励能处理 1000 条，训练只能消费 600 条。若不丢弃，每秒积压 200 条。此时增加生成卡只会让样本等待更久。

## 推理与生成性能指标 {#sec-performance-serving}

推理同时受到首 Token 延迟、生成速率和尾延迟约束。只有满足服务要求的请求才计入有效吞吐。

### 首 Token、逐 Token 和尾延迟

设请求到达客户端计时边界为 $a$，输出 $m$ 个 Token 的时间戳为 $u_1,\dots,u_m$。本书的计数口径如下，与 AIPerf [[13]](#ref-13) 对首 Token、Decode Duration 和流式间隔的区分相对应。若传输按 chunk 聚合，需保留 chunk 时间戳及 Token 数，按客户端真实可见粒度报告。

| 指标 | 计算 | 观察对象 |
| --- | --- | --- |
| TTFT | $u_1-a$ | 排队、Prefill、首 Token 后处理和传输 |
| ITL | $u_j-u_{j-1}$，$j\ge2$ | 相邻输出间隔及偶发停顿 |
| TPOT | $(u_m-u_1)/(m-1)$，$m\ge2$ | 每请求的平均后续输出间隔 |
| 输出结束时延 | $u_m-a$ | 从到达到最后一个 Token。若还需响应收尾，另记录完成时刻 |
| 输出吞吐 | 窗口内输出 Token 总数除以窗口长度 | 服务端总产出 |

把这些指标标到同一条时间线上，可以看到 TTFT 包含入口排队和首 Token 的执行时间，ITL 则只跨越相邻两个输出。

![请求经过排队、Prefill 和逐步 Decode。首输出落在 Prefill 结束处，ITL 在相邻输出之间测量](images/performance-request-timeline.png){#fig-performance-request}

从 @fig-performance-request 的终点也能得到 $\mathrm{TPOT}=(T_{\mathrm{last}}-\mathrm{TTFT})/(m-1)$，其中 $T_{\mathrm{last}}=u_m-a$。若协议收尾计入 E2E，计算 TPOT 时仍只用最后一个 Token 的时间戳。统计吞吐时应用同一窗口分别记录请求/s、输入 Token/s、输出 Token/s 和每 GPU 输出 Token/s，并记录 SLO 达成率，以免请求长度差异掩盖实际服务规模。

对单 Token 响应只报告 TTFT 和完成时延等可定义量。每请求 TPOT 的 P99 与把所有 ITL 展开后的 P99 使用不同样本权重，后者会让长输出贡献更多样本。分位数还应交代样本数、取样方法、失败或超时请求的处理。若只统计已成功完成请求的延迟，需要在同一份报告里给出失败率和超时率。

Prefill 通常能并行处理多个输入位置，但长上下文会让 Attention 计算更多位置对，也要读写更多数据。小 Batch Decode 则常把大量时间花在权重和历史状态读取上。假定每轮向 $B$ 个活跃序列各发一个 Token，轮时为 $\Delta$，则该轮服务吞吐是 $B/\Delta$，每个持续生成的请求输出速率为 $1/\Delta$。Batch 增加后，前者可以上升且后者下降。新请求提前加入共享 Prefill 时，现有请求的 ITL 还会因调度干扰进一步拉长。

### 吞吐、交互速度和 Goodput

DistServe [[14]](#ref-14) 将 TTFT 和 TPOT 的约束共同用于评估部署。在本节的有限请求队列中，逐个判断请求是否满足 $\tau_{\mathrm{first}}$ 和 $\tau_{\mathrm{token}}$。请求 Goodput 定义为

$$
G_{\mathrm{req}}=\frac{\sum_i \mathbf{1}[\mathrm{completed}_i
                  \land \mathrm{TTFT}_i\le\tau_{\mathrm{first}}
                  \land \mathrm{TPOT}_i\le\tau_{\mathrm{token}}]}{T_{\mathrm{win}}} .
$$

对包含单 Token 请求的工作负载，需约定其 TPOT 条件是否豁免。另一个容量指标是保持规定达成率（例如 99%）时的最大可承受请求到达率，适合做资源配置。这与某个具体负载点的达标请求/s可以并列。实际测试还要固定长度混合和随机种子，注明是开放到达、固定并发还是离线吞吐。MLPerf Inference [[15]](#ref-15) 的 Server 和 Offline 场景就采用不同的负载发生方式。

对同一批请求，还可用输出长度 $n_i$ 加权达标请求。设 $A_i$ 表示请求完成且满足该场景的全部 SLO，则

$$
G_{\mathrm{token}}=\frac{\sum_i n_i\mathbf{1}[A_i]}{T_{\mathrm{win}}}.
$$

$G_{\mathrm{req}}$ 衡量多少用户请求被按时服务，$G_{\mathrm{token}}$ 衡量这些达标请求产生了多少输出。若只增加达标集合中长请求的比例，两个量可以向不同方向变化。vLLM Speculators [[16]](#ref-16) 用多个负载点绘制吞吐–交互曲线，可借鉴这种比较方法，但应使用相同的长度分布、到达方式与硬件资源范围。

### 负载率、排队与连续批处理

活跃槽位填满后，新请求需要在入口等待。@fig-performance-concurrency 示意负载上升时等待位置的变化。

![低并发、适中并发与高并发时，活跃请求从填满设备到开始入口积压](images/performance-concurrency-stages.png){#fig-performance-concurrency}

先令服务台一次只处理一个完整请求。Poisson 到达率为 $\lambda$，服务时间 $S$ 独立同分布，按先到先服务。稳态要求 $\rho=\lambda\mathbb E[S]<1$。M/G/1 的 Pollaczek–Khinchine 均值公式 [[17]](#ref-17) 可用残余服务时间解释。一个长服务占据的时间更长，随机到达更容易落在长服务中。时长为 $s$ 的服务期间，残余时间从 $s$ 降到 0，对时间作积分的面积为 $s^2/2$。新请求要等当前剩余工作和队列里已有任务。到达看到的平均剩余服务量为 $\lambda\mathbb E[S^2]/2$，队列中已有任务的平均工作量为 $\lambda W_q\mathbb E[S]=\rho W_q$，于是

$$
W_q = \frac{\lambda\mathbb E[S^2]}{2(1-\rho)}
    = \frac{\rho\,\mathbb E[S](1+\mathrm{CV}^2)}{2(1-\rho)} .
$$

固定均值 40 ms、变异系数 CV 为 1，负载率从 50% 增至 80%、95%，平均等待从 40 ms 增至 160、760 ms。CV 为 2 时，80% 负载的平均等待为 400 ms。同负载率下，服务时间波动更大，平均等待也更长。M/G/1 的服务时间独立于队列状态。连续批处理的服务时间会随活跃槽位、Prefill 干扰及历史长度改变，所以接下来改用逐轮模拟估计尾延迟。

仿真使用固定种子的 240 个开放到达请求。请求间隔来自指数分布，提示长度在 256、512、1024、2048 中均匀取样，输出长度从 8、16、24、32 中取样。单设备有有限活跃槽位，按到达顺序在轮次边界接入。一轮中先处理新请求的 Prefill 并发出首 Token，再推进在场的老请求各一个 Token。新请求合计输入 $s$ 个 Token 时，Prefill 时间为 $3+s/125$ ms。若有 $b$ 条老序列继续生成，Decode 时间为 $6+0.75b$ ms。两项在本轮串行，各自为空时跳过。结果用从零时刻至排空队列的墙钟时间计算，包含初始空闲和尾部排空。这是校验调度因果的教学服务模型，阶段时延系数独立于参考模型的硬件部署。

| 平均目标到达率 请求/s | 输出吞吐 Token/s | 中位用户速率 Token/s | P99 TTFT ms | P99 TPOT ms | 完成请求/s | 达标请求/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 324.5 | 85.3 | 51.4 | 21.3 | 16.14 | 16.14 |
| 24 | 482.2 | 55.6 | 124.7 | 29.4 | 23.99 | 23.99 |
| 32 | 587.4 | 41.1 | 775.3 | 31.8 | 29.23 | 14.25 |
| 40 | 617.7 | 38.8 | 1703.8 | 33.5 | 30.73 | 11.78 |

下方默认选中 16 个活跃槽位、32 请求/s。先把到达率调回 24 请求/s，再逐档提高，观察完成率和 Goodput 何时分离。达标条件是 TTFT 不超过 250 ms 且 TPOT 不超过 70 ms。比较两项 P99，可以判断应先检查首 Token 之前的等待，还是后续生成速度。

<iframe title="推理服务与 Goodput仿真" src="labs/performance-lab.html?view=serving" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开推理服务与 Goodput仿真](labs/performance-lab.html?view=serving)

固定到达率 32 请求/s，再把槽位从 16 增到 32。更多请求可以提前开始，但每轮参与 Decode 的序列也随之增加。按 Dense 每个历史 Token 的 64 KiB GQA 缓存计算，轨迹中的峰值 KV 从约 1.37 GiB 增至 2.35 GiB，另需预留 GDN 固定状态和分页空间。

### Reasoning 与 Test-Time Scaling

Test-Time Scaling 增加推理长度、候选分支或验证计算，可能提高正确率，也会延长用户等待并增加成本。应固定问题集、判分规则和输出要求，再记录内部推理 Token、可见输出 Token、完整响应时延和正确率。若每题并行生成 $k$ 个候选，理想情况下，时延由最慢候选的生成时间和验证时间决定。计算量与费用则要把所有分支加在一起。比较配置时，同时看每秒有多少答案正确且按时交付，以及平均每答对一题要花多少钱。

![推理模型的首个生成 Token 和首个答案 Token。内部推理阶段可能占据两者之间的大部分时间](images/performance-reasoning-timeline.png){#fig-performance-reasoning}

流式推理可分开报告 TTFT 与 Time to First Answer Token。若服务端输出独立推理通道，按类型记推理 Token 数 $N_r$、答案 Token 数 $N_a$ 与推理占比 $N_r/(N_r+N_a)$。若服务仅输出答案，可测首个可见答案和完整响应时间，内部 Token 需由服务端遥测提供。对推测 Decode，同时记录已验证的候选数、接受数、每次验证提交的 Token 数与完整时间，避免高接受率掩盖验证开销。前缀缓存则应同时报告命中的输入 Token 比例和实际节省的 Prefill 工作量。

以 Best-of-$n$ 为例，单次正确概率为 $p$，候选独立。若验证器在存在正确候选时能以概率 $v$ 选中它，则 $P_{\mathrm{correct}}=v[1-(1-p)^n]$。每候选生成和验证成本为 $c_g,c_v$，一次请求的期望单位正确答案成本为 $n(c_g+c_v)/P_{\mathrm{correct}}$。$p=0.30$、$n=4$、$v=1$ 时，理想正确率为 75.99%，生成 \$0.080、验证 \$0.008，每正确答案约 \$0.116。增至 8 个候选，正确率约 94.24%，每正确答案约 \$0.187。并行候选的理想时延含最慢生成加验证，串行候选则要累加历时，并行设备的成本仍全部计入。

Snell 等 [[18]](#ref-18) 在 PaLM 2-S* 的 MATH 设置中使用过程奖励模型，图 3–4 按候选预算和题目难度对照搜索策略。低预算下 Beam Search 有一定优势，高预算下优势会减小或反转。[论文的 MATH 测试正确率曲线](https://arxiv.org/pdf/2408.03314#page=10) 显示，按难度分配搜索预算时，16 次生成接近 PRM Best-of-N 的 64 次生成结果。题目难度和验证器误判使实测曲线与独立、完美验证的估计不同，调预算时应观察难度分桶与按时正确率。

### 多模态、Diffusion 与世界模型生成性能

多模态工作负载首先要定义服务单元和质量条件。视频长度翻倍可能增加时序 Token，也可能改变分块、 decode 或帧率。因此应按整段视频、输出片段或一次控制更新来测，文本 Token/s 无法说明这些工作完成得有多快。

| 工作负载 | 服务指标 | 需要固定或随结果报告的量 |
| --- | --- | --- |
| VLM | 编码耗时、TTFT、视觉样本/s | 分辨率、帧数、视觉 Token、文本输入和输出长度 |
| Diffusion / Flow | 图像/s、单图延迟、NFE | 分辨率、采样器、条件分支、质量门槛 |
| 视频生成 | 首个可播放片段时延、整段延迟、视频/s | 帧率、帧数、分辨率、DiT 评估与 VAE decode |
| 流式语音 | 首音频时延、RTF 或 RTFx | 音频长度、采样率、质量和流式分块 |
| 世界模型 / VLA | 预测步/s、动作延迟、按期控制周期比例 | rollout 预测长度、动作块长度、任务成功率与控制周期 |

服务单位取决于一次执行推进什么状态。文本自回归每步推进 Token，扩散和流模型每步更新潜变量，多模态模型先完成编码与融合，世界模型则推进时空状态。

![四种生成路径的处理粒度。自回归推进 Token，迭代生成更新潜变量，多模态先编码融合，时空预测推进状态](images/performance-generation-paths.png){#fig-performance-modalities}

扩散或流生成的采样步可能包含多次模型评估。NFE（Number of Function Evaluations）应明确条件分支是否分别计数。即使分支合并为一次 Batch 调用，也要报告实际评估的样本数。对音视频，$\mathrm{RTF}=T_{\mathrm{processing}}/T_{\mathrm{media}}$，$\mathrm{RTFx}=1/\mathrm{RTF}$。RTF 小于 1 表示全段平均处理速度超过播放速度，首块延迟和播放期间的停顿仍要分别测。对于闭环控制，长动作块可能摊薄一次模型推理的开销，同时延迟对新观测的响应，宜将动作截止期和成功率放入同一次比较。

**视觉分辨率与 Prefill。** 若 patch 边长为 16 像素，正方形图像边长从 224 增到 448 像素，patch 数从 196 增到 784。全局视觉 Attention 的配对数变成 16 倍。编码后再做空间合并，可以减少送进语言模型的位置数，编码器已经完成的计算仍要计入。

**视频 Diffusion 的执行时间。** 对 10 秒成片，若编码 0.5 s，30 次 DiT 评估每次 0.8 s，VAE decode 3 s，其余 0.5 s，串行总时间为 $T_{\mathrm{encode}}+\sum_{j=1}^{N_{\mathrm{FE}}}T_{\mathrm{DiT},j}+T_{\mathrm{VAE}}+T_{\mathrm{other}}=28$ s，RTF 为 2.80，RTFx 为 0.357。若在相同潜变量形状和质量门槛下可降至 15 次评估，则耗时 16 s、RTF 1.6。若追求 RTF 小于 1，固定开销 4 s 留给 DiT 的时间低于 6 s，按 0.8 s/次最多做 7 次。质量是否保持需要测量，改变分辨率或视频长度时还要更新单次 DiT 时间。

**世界模型和 VLA 截止期。** 闭环频率定为 20 Hz 时，每个周期预算 50 ms。假设从新观测到执行需要感知 12 ms、语义推理 18 ms、动作生成 11 ms、执行接口 5 ms，串行合计 46 ms，余量 4 ms。一旦感知队列多等 8 ms，该周期超期。若一次出 4 个动作，可以摊薄推理次数，但这 4 步可能依据较旧的观测，应同时测动作提交截止期、闭环更新频率和任务成功率。

## Agent 性能、能效与成本 {#sec-performance-task}

Agent 任务的关键路径跨越模型和工具调用。把耗时、能耗和费用按成功任务归集，可以比较不同执行方案。

### 从调用链到任务成功

一个 Agent 任务可以先调用模型生成计划，再并行启动两个工具，最后把工具结果交给模型验证。若两个工具都必须返回，汇合时要等较慢的一支。若验证失败，新增的一轮推理与工具调用会再次推迟完成时间。把一次任务实际发生的重试展开，得到从请求进入到终态的执行图。任务延迟由带等待的关键路径决定，资源消耗则应累计各分支，包括并行分支、失败尝试及重试。@fig-performance-agent 的验证回边正是这部分开销的来源。

![Agent 任务的模型调用、工具等待、分支汇合和验证重试示意](images/performance-agent-task-graph.png){#fig-performance-agent}

固定任务集、成功判定、重试策略和最长执行期限，对 $N$ 个任务分别计完成率和成功率。完成意味着到达约定的终态，成功还需通过外部判定。令 $S_i$ 表示任务 $i$ 成功，$L_i$ 是完整任务耗时，$C_i$ 是它累计消耗的成本。对于统一截止时间 $\tau$，

$$
G_{\mathrm{task}}=\frac{\sum_i\mathbf{1}[S_i\land L_i\le\tau]}{T_{\mathrm{win}}},
\qquad C_{\mathrm{success}}=\frac{\sum_{i=1}^N C_i}{\sum_i\mathbf{1}[S_i]}.
$$

任务观测还应记录 Tokens/Task、Tool Calls/Task、Agent Steps、重试率和工具失败率。遇到任务变慢或成本上升时，可以把这些计数对回执行图，找出是哪次调用、哪个工具或哪一轮重试增加了开销。若一次失败验证触发全任务重来，模型调用可能翻倍。若只重试一个并发工具，成本增量可能很小，但该工具仍决定汇合后的时刻。用同一个任务 ID 汇总各次尝试，避免重试提高了表面的“任务完成数”。

零成功时成本指标没有有限值，应连同失败数一起报告。还可以把成功任务的分母加上 SLO 条件，得到每个按时成功任务的成本。定义成本时，Token、工具、外部服务和环境资源都应覆盖同一批任务。

教学算例将两种方案分别标记为 50B Dense 和 500B-A40 MoE。假设 Dense 的平均完整任务成本为 \$0.10、成功率 40%，MoE 为 \$0.20、成功率 90%。它们每成功任务成本分别为 \$0.250 与 \$0.222，后者低约 11.1%。此处每次提交的成本已经包含内部重试，成功率只是实验输入。若 Dense 保持原状，MoE 的持平成功率是 80%。假设二者都完成 2 任务/s，且各自成功任务的 90% 按时完成，则 Goodput 分别为 0.72 和 1.62 任务/s。重试策略变化会同时移动平均成本、成功率和任务延迟三个量。

| Agent 度量层 | 需要同时看什么 |
| --- | --- |
| 质量 | 完成率、外部判定成功率、按时成功率 |
| 性能 | 端到端时延、任务吞吐、Task Goodput |
| 资源 | Token、工具调用、能耗、尝试与总成本/任务 |

若计划用时 180 ms，两个并行工具分别等待 420 和 780 ms，验收再用 150 ms，首轮用时 1110 ms。若慢工具重试 650 ms 并重新验收，总时延增至 1910 ms。即使最终成功，超过截止期的任务也不能计入达标产出。

### 从设备功耗到有效产出

给定同一测量边界，窗口总能耗是 $E=\int_0^T P(t)\,dt$。设备 FLOP/s/W 描述给定工况的计算能效，服务层可以用 $N_{\mathrm{output}}/E$ 报告输出 Token/J，用 $N_{\mathrm{success}\cap\mathrm{SLO}}/E$ 报告有效任务/J。训练中的 Energy-to-Quality 则积分到质量门槛达到的时刻。如果更快的配置提高瞬时功率，但同时缩短关键路径，最终电量可能下降。将平均功率乘以完整墙钟时间，能把空闲、等待和恢复阶段纳入核算。

![加速器、模型服务和最终任务对应三种能效分母边界及产出单位](images/performance-energy-efficiency.png){#fig-performance-energy width="70%"}

@fig-performance-energy 中以成功任务/kWh 报告任务级能效。若已有 $N_{\mathrm{success}}/E$（任务/J），乘以 $3.6\times10^6$ 即可换算。对同一训练时窗也可累积 GPU 能耗和主机能耗，并用质量达标的同一停止点结算。

测量报告需要标明功耗的读取位置。加速卡、整机、集群 IT 和包含制冷的总能耗对应不同边界。做端到端对照时，设备功耗采样和服务计数要使用同一时间窗，并在相同的任务组成和质量要求下比较能耗。一个长时间开放的在线服务还应约定如何分摊容量保留和低谷空转。

### TCO 和有效产出单价

总拥有成本（TCO）包含计算资源、网络、存储、供电与服务运维等支出，分摊到相同窗口后才能比较。某些租赁价格已含硬件和电力，按照费用边界计入一次即可。以 $C_{\mathrm{total}}$ 为计入后的总成本，以 $N_{\mathrm{output}}$ 为输出 Token 数，则百万输出 Token 成本为 $10^6 C_{\mathrm{total}}/N_{\mathrm{output}}$。若改用整条满足 SLO 的请求所贡献的输出 Token 数作分母，应明确事务是否必须完成以及如何处理部分输出。对在线应用，可同时报告原始 Token 成本和达标请求或任务单价。

开头的教学仿真若按相同的每秒运行成本 $c$ 计费，每个达标请求的成本就从 $c/23.99$ 增至 $c/14.25$，约上升 68%。同期每个输出 Token 的成本却从 $c/482.2$ 降到 $c/587.4$。选择分母之前，先明确服务交付的是生成量还是按时完成的请求。

## 大模型性能测量与诊断 {#sec-performance-diagnosis}

开头的两次运行使用相同的请求长度和服务规则，为什么成本与吞吐给出了不同信号？沿 @fig-performance-workflow 的步骤，先复现用户看到的延迟，再追踪同一请求在系统内的等待。

![大模型系统性能测量与诊断流程。从选择指标、固定条件和采集数据，到定位原因并按原口径验证优化收益](images/performance-diagnostic-workflow.png){#fig-performance-workflow width="78%"}

### 性能指标与测量方法

**先从一次请求的时间线测起。** 客户端为每个请求记录发送时间、流式输出时间和最终状态。发送到收到首个有效输出 Token 的时间是 TTFT，包含网络、排队和首 Token 生成。后续的输出时间用来计算 TPOT 和 ITL。一个响应块可能包含多个 Token，此时要记录块的时间和 Token 数，按真实可见的粒度报告间隔 [[13]](#ref-13)。按事先约定的时限与成功条件给每个请求判定是否达标，再用达标数除以测量时长得到 Goodput。对于 Agent，同样从完整任务起止计时，用任务 ID 串起工具调用和重试，并以外部验证结果判定是否成功。

**再把慢请求对到设备上的活动。** 用请求 ID 对齐客户端记录与服务端 Execution Trace，检查等待发生在进入执行队列之前、等待活跃槽位时，还是已经开始 Prefill 或 Decode 之后。先用正常运行采集服务基线，再开 Profiler 抓一小段有代表性的负载。硬件计数器采集可能触发 Kernel 重放，剖析时的墙钟时间应单独报告 [[3]](#ref-3)。

接下来按怀疑的阶段缩小测量范围。**模型基准**可以固定 Batch、上下文和精度，在独立运行中测完整 Decode 步，观察延迟随 Batch 怎么变。**微基准**再把一个 GEMM 或一次 AllReduce 拿出来，固定形状、精度与设备配置，测这一个操作能达到的速率。设备异步执行时，CPU 上两次读时钟可能只量到提交开销。用同一设备流上的起止事件计 Kernel 时间，等结束事件完成后读差值。若怀疑小 Batch Decode 卡在读权重，就用 HBM 计数器取实际读写字节，对照事件时长与相同访问条件下的带宽。@fig-performance-dense-trace 展示了权重搬运占据单步时间的情形。

这些步骤会产出几种口径不同的数字。规格表给出峰值，Roofline 给出资源约束下的理论上界，代入微基准带宽可估算目标阶段的耗时。在假设的负载与调度规则下运行得到的是仿真结果。在指定模型、配置和负载下采集到的时延与吞吐才是该系统的实测值。报告时，应让读者知道每个结论依据哪一种数据。

### 性能测试与对比条件

假设要比较同一模型在两个推理引擎上的在线容量。先用一份请求轨迹固定输入长度、输出长度或停止规则，以及到达时刻。若一边跑 128 输入、128 输出，另一边跑 8K 输入、2K 输出，两边每个请求的 Prefill 工作量和 KV 驻留时间都不同，Tokens/s 的差异便无法归因到引擎。逐档扫描目标到达率时，按计划时刻继续发请求，即使之前的请求还在排队。等上一批完成再发下一批，会在系统变慢时自动压低实际到达率，掩盖积压。

每轮只改变要比较的设置。复测需要记下模型检查点和精度、设备与互联、引擎版本和并行配置，以及请求轨迹、质量门槛和 SLO。测前用相同规则预热，测后注明用了多长窗口、是否计入队尾排空、重复了几次。若目标是单用户交互，可以固定 Batch 1 扫描上下文长度。若目标是离线吞吐，则持续供给待处理请求，观察稳态输出。两种负载都可以用来解释在线结果，但在线容量仍需在目标到达过程和 SLO 下测量。

尾延迟要连同失败一起读。100 个样本中，最慢 1% 只有一个观测值，少数请求就能改变 P99 附近的结果。延长测试并检查多次运行的分位数是否稳定，同时报告 P99 所用的样本数、拒绝率和超时率。即使某个超时请求没有首 Token 时间，也要把它计入 SLO 达成率的分母，并判作未达标。否则，过载时被拒绝或等到超时的用户会从报告里消失。

### 性能指标的联合解读

回到[连续批处理教学仿真](#负载率排队与连续批处理)。16 个槽位下，到达率从 24 增至 32 请求/s，输出吞吐提高了 21.8%。高负载下每秒完成 29.23 个请求，只有 48.75% 同时满足两项门槛。因此 Goodput 约为 $29.23\times0.4875=14.25$ 请求/s，比原来下降 40.6%。

接着查用户到底在哪儿等。P99 TTFT 从 124.7 ms 升到 775.3 ms，P99 TPOT 仅从 29.4 ms 升到 31.8 ms。这个差异让排查先聚焦首 Token 之前。具体到每个慢请求，要用其到达、获准进入活跃槽位和发出首 Token 的时间，分别量出入口等待与入槽后的时间。不同阶段的 P99 可能来自不同请求，应先在同一请求上算出各阶段耗时，再看最慢的那批请求把时间花在了哪里。这个仿真的主要等待发生在入槽之前。

最后只改变槽位数。在同一条 32 请求/s 轨迹上，从 16 个槽位增加到 32 个，P99 TTFT 降至约 195 ms，Goodput 回升到 31.14 请求/s，中位用户生成速度却从 41.1 降到 28.8 Token/s。入口等待缩短了，单个用户看到的输出变慢了。部署前还要复测达标吞吐与峰值显存，确认新的调度方案满足同一组质量和资源约束。

## 总结与思考

大模型系统的性能评价从计算量、存储容量、访存量和通信量出发，结合硬件约束与实际执行过程衡量有效产出。@fig-performance-framework 汇总了不同工作负载的评价口径。预训练关注 MFU、训练吞吐与 Time-to-Quality，RL 后训练还要跟踪有效轨迹供给。推理服务关注 TTFT、TPOT、吞吐与 Goodput，多模态与非自回归生成关注生成时延、处理速率与实时性，Agent 则看任务成功率、完成时间与单位成功任务成本。联合解读这些指标，才能判断局部提速是否改善了整体表现。性能优化的目标是在满足质量和服务要求的前提下，以更少的资源、能耗和成本获得更多有效产出。

![大模型系统性能指标与建模体系。工作负载决定资源需求和测量口径，各类指标用于评价质量与服务约束下的有效产出、能效和成本](images/performance-framework.png){#fig-performance-framework}

## 参考与引用

以下资料提供性能边界、训练与推理指标以及工程基准的原始定义。

1. []{#ref-1}**官方文档** NVIDIA Transformer Engine，[Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)
2. []{#ref-2}**原始论文** Samuel Williams、Andrew Waterman、David Patterson，[Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures](https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf#page=2)，2009
3. []{#ref-3}**官方文档** NVIDIA，[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline)
4. []{#ref-4}**官方规格** NVIDIA，[H100 GPU Specifications](https://www.nvidia.com/en-us/data-center/h100/#specifications)
5. []{#ref-5}**官方规格** NVIDIA，[GB200 NVL72 Specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/#specifications)
6. []{#ref-6}**原始论文** Gene M. Amdahl，[Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)，AFIPS，1967
7. []{#ref-7}**原始论文** John D. C. Little，[A Proof for the Queuing Formula: L = λW](https://doi.org/10.1287/opre.9.3.383)，Operations Research，1961
8. []{#ref-8}**原始论文** Aakanksha Chowdhery 等，[PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)，2022
9. []{#ref-9}**官方基准** MLCommons，[MLCommons MLPerf Training Benchmark](https://mlcommons.org/benchmarks/training/)
10. []{#ref-10}**原始论文** Musa Cim 等，[Pretraining large language models with MXFP4 on Native FP4 Hardware](https://arxiv.org/html/2605.09825v4)，2026
11. []{#ref-11}**官方文档** verl，[Training Configuration Parameters and Metrics Description](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.html)
12. []{#ref-12}**官方基准** MLCommons，[MLPerf Training v6.1: First LLM Post-Training Benchmark](https://mlcommons.org/2026/09/mlperf-training-llm-post-training/)
13. []{#ref-13}**官方文档** NVIDIA AIPerf，[AIPerf Metrics Reference](https://docs.nvidia.com/aiperf/dev/reference/ai-perf-metrics-reference)
14. []{#ref-14}**原始论文** Yinmin Zhong 等，[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/html/2401.09670)，OSDI 2024
15. []{#ref-15}**官方规范** MLCommons，[MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
16. []{#ref-16}**官方文档** vLLM Speculators，[Throughput vs. Interactivity](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/tutorials/throughput_interactivity/)
17. []{#ref-17}**教材** Richard C. Larson、Amedeo R. Odoni，[Urban Operations Research §4.7 The M/G/1 Queueing System](https://www.mit.edu/course/other/urban_or_book/www/book/chapter4/4.7.html)
18. []{#ref-18}**原始论文** Charlie Snell 等，[Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/html/2408.03314)
