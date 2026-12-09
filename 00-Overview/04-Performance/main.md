<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.4 大模型性能建模 (DONE)

::: {.source-credit}
By ZOMI
:::

推理服务接入更多用户后，每秒输出的 token 可能增加，用户等到首个 token 的时间却可能更长。判断这次调整有没有收益，先看每秒有多少请求能按要求完成，再查耗时主要花在计算、读写显存、设备间通信，还是请求排队。

@fig-performance-questions 从五个问题展开。先算要做多少运算、搬多少字节，再结合硬件规格估计最快能跑到什么程度。用关键路径、并行和排队解释实际耗时，最后计算每秒能完成多少达标请求，以及每次达标的成本。

![性能建模的五个问题。从任务的工作量出发，解释资源约束、实际执行、服务体验与有效产出](images/performance-five-questions.png){#fig-performance-questions width="70%"}

## 大模型计算负载建模 {#sec-performance-workload}

@fig-performance-blocks 对比了两种模型的一层 FFN。Dense 对所有 token 使用同一套权重。MoE 先按路由把 token 分给专家，各专家用自己的权重处理收到的这批 token，然后合并结果。图中标出了 Backbone 的参数总量和每个 token 的激活参数量，均为近似值。单个 token 的激活规模由 Top-k 等配置决定，整批请求会用到多少个专家，需要另外统计。

![同为 Transformer Block，Dense FFN 使用固定权重，MoE 路由使各专家接收不同数量的 token](images/performance-dense-moe-blocks.png){#fig-performance-blocks}

即使使用同一种 Decode 算法，MoE 每个专家收到的 token 数也会随路由变化，因而各专家的矩阵形状可能不同。@fig-performance-workload-variability 将这种变化与固定形状计算和动态生成放在一起。后一类任务的生成长度、迭代次数或工具分支往往要在运行时才能确定，因此除了估计均值，还要估计分布。

![固定形状、条件路由和动态生成的负载](images/performance-workload-variability.png){#fig-performance-workload-variability}

### 从矩阵乘得到计算量

FLOP 用来数浮点运算的次数，FLOP/s 衡量每秒能做多少次。MAC 指一次乘加。以下每次 MAC 按两次浮点运算计。芯片规格中的 TOPS 如果对应整数运算或特定稀疏路径，要写明数据类型及硬件条件，并用相同口径与负载匹配。

设 $X\in\mathbb R^{m\times k}$、$W\in\mathbb R^{k\times n}$。输出 $XW$ 有 $mn$ 个元素，每个元素有 $k$ 次乘加。按一次 MAC 计 2 FLOPs，矩阵乘代价为 $2mkn$。训练的两次反向矩阵乘分别求 $dX=dY W^\top$ 和 $dW=X^\top dY$，二者各有 $2mkn$ FLOPs。若每个训练 token 都参与矩阵权重 $N_{\mathrm{mat}}$ 的前向和两次反向，$D$ 个 token 的三项合计约为 $6N_{\mathrm{mat}}D$。如果有冻结层，或者只在部分位置计算 logits，就按实际执行的矩阵乘重算。重计算、优化器更新和非矩阵运算另外统计。

序列长度还会改变 Attention 的计算量，例如 query-key 配对的次数。以全因果 Attention 为例，第 $t$ 个位置可见 $t$ 个位置，长度 $S$ 的 Prefill 在每层有 $S(S+1)/2$ 个 query-key 对。若每个头的键和值宽度均为 $a$，$h$ 个头的打分和聚合约需 $4ha$ FLOPs/对。Decode 在历史长度 $S$ 时只追加一个位置，此步每层有 $S+1$ 对。参考 MoE 每个查询的主 Attention 限制为最多 2048 个位置，独立索引层仍扫描可见历史。索引、主 Attention 和投影因此需要分项核算。Dense 的 GDN 层则有固定宽度的循环状态，逐 token 更新与 Prefill 中的分块执行使用各自的计算口径。

输入 Embedding 和 N-gram 表按行取数据，LM Head 按实际计算 logits 的位置计矩阵乘。MoE 的路由专家计算量也必须按实际分配计算。设一层每个 token 选 $k_e$ 个路由专家，专家 $e$ 收到 $m_e$ 个 token，则 $\sum_e m_e=mk_e$。对有三组权重矩阵的 SwiGLU 专家，输入宽 $d$、中间宽 $f_e$ 时，路由专家前向矩阵乘的合计为 $6df_e\sum_e m_e$，其中假定所有专家同宽。共享专家、路由和 Attention 另计。即使 $\sum_e m_e$ 固定，变动的 $m_e$ 也会改变每个专家的 GEMM 形状、设备间分工和同步时刻。

把模型前向和反向所需的计算，与执行中额外做的计算分开统计。$F_{\mathrm{model}}$ 是给定工作负载下按模型路径计入的有用运算。激活重计算会再次执行某些前向项，tile 对齐、辅助转换或训练算法则可能引入额外算术。执行 FLOPs 可分解为

$$
F_{\mathrm{executed}} = F_{\mathrm{model}} + F_{\mathrm{recompute}} + F_{\mathrm{extra}}.
$$

例如，按固定的 8K 序列核算一次训练更新时，先根据序列长度计算 Backbone 投影和 Attention 的前向运算量，再沿反向传播路径计算反向运算量。如果部分 Block 启用了激活检查点，只将重新执行的前向运算计入额外开销。由此可预见，实际硬件执行的 FLOPs 可以升高，训练处理的有效 token 数仍相同。

### 混合精度的计算和存储口径

浮点精度首先改变操作数的表示、搬运字节和可用的计算指令。使用 FP8 混合精度训练时，可以将线性层的部分前向和反向 GEMM 交给低精度计算单元，同时分别选择累加、归约、归一化、梯度保存及优化器状态的精度。Transformer Engine [[1]](#ref-1) 的训练配方展示了张量级 FP8 缩放、MXFP8 块缩放以及 NVFP4 缩放的不同实现。同为 8 位，张量级缩放和块缩放的量化误差、缩放元数据与转换开销都有差别。两个 FP4 元素可以打包进一字节，实际缓冲区还要容纳缩放系数、对齐填充以及执行所需的其他副本。

本书用 FP8 混合精度作为训练性能比较的出发点。这样可以用 BF16 作高精度参照，再考察 MXFP8、NVFP4 与 MXFP4 对硬件峰值、数据流和收敛的不同影响。选择 FP8 是为了固定工程比较口径。质量敏感的阶段、硬件支持范围和状态表示仍由实际配方决定。

| 精度或表示 | 建模时的用途 |
| --- | --- |
| FP32 | 优化器矩、主权重、适合高精度的累加或参考计算 |
| BF16 / FP16 | BF16 用于参照和敏感路径，FP16 用于兼容路径 |
| FP8 / MXFP8 | 训练中线性层的主要估算基准，以及细粒度缩放对照 |
| NVFP4 / MXFP4 | 部分或全部线性层 GEMM 的低精度配方，需以收敛与转换开销共同验证 |
| W8A8、W4A8、W4A16、W4A4 | 分别标记推理中的权重位宽与激活位宽。累加、输出及 KV 精度另列 |

确定数据格式后，还要分别核算各阶段的算力、暂存和传输需求。例如反向 GEMM 可能需要另一种权重布局，通信缓冲也可能保留更高精度。

| 预算项 | 核算粒度 | 常见遗漏 |
| --- | --- | --- |
| GEMM 计算 | 前向、输入梯度和权重梯度各自的形状与精度 | 形状过小和 tile 填充会影响可达吞吐 |
| 权重和激活 | 保存、转换及重用分别计字节 | 两种布局的量化副本、缩放系数、转换中间量 |
| 参数更新 | 按权重、梯度、主权重和优化器矩分列 | 分片聚合与更新流量 |
| 设备间传输 | 按实际通信的数据类型及参与 Rank 计有效载荷 | GEMM 低精度与通信精度可独立选择 |

观察量化支路与参数更新回路。前者将权重转换为 GEMM 的输入格式，后者保留供下一轮使用的主权重。

![混合精度训练的主权重、激活、计算、通信与更新路径。每条支路的精度可独立配置](images/performance-precision-paths.png){#fig-performance-precision}

线性层的前向、输入梯度和权重梯度需要的张量及访问布局不同，有时会为前向和反向各保存一份量化权重。梯度通信缓冲用什么精度，既影响显存占用，也影响线上发送多少字节。

后续算例以 FP8 混合精度为训练比较基准。计算 FLOPs 采用相同的矩阵乘计数，算力分母需要写明所采用的峰值精度和稀疏口径。按预定精度混合估算设备时间时，可对串行阶段分别用 $F_j/P_j$ 得到理想计算时间，其中 $F_j$、$P_j$ 分别是阶段的工作量和对应峰值。将这些项放回执行图，才能处理不同阶段的重叠。将全部工作量都除以 FP4 峰值会低估保留高精度阶段的时间。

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

纯权重容量先按存储位宽求得。单位为十进制 GB。表按实际参数量计算，主机侧 N-gram 表单列。各列仅计理想打包容量。

| 权重部分 | BF16（2 bytes） | FP8（1 byte） | FP4（0.5 byte） |
| --- | ---: | ---: | ---: |
| Dense Backbone | 100.83 | 50.42 | 25.21 |
| MoE Backbone | 1002.77 | 501.38 | 250.69 |
| 每个模型的四张 N-gram 表 | 160.00 | 80.00 | 40.00 |

MoE 激活参数按每元素 1 byte 换算约为 39.34 GB。这个数包含完整的输入 Embedding，而 Decode 只读取需要的行，因此计算每步读取量时应按实际索引和专家选择计数。对同一 Batch 的多个 token，专家可能被反复选中，同轮权重只需逻辑访问一次。

::: {.callout-note collapse="true" title="纯权重容量的量级对照"}
![以 50B 和 500B 为Backbone规模的近似值，比较不同权重位宽的容量](images/performance-weight-capacity.png){#fig-performance-weights}
:::

逻辑访问量随执行次数变化。权重即使只驻留一份，也可能每轮都被读入计算单元。相反，多个查询可以共享同一块缓存的物理读取。实际 HBM 流量还会受融合、缓存复用、缓存行放大、写回和重读影响。N-gram 表在默认 BF16 设置下驻留于主机 DRAM，每个 token 查出 4096 bytes 有效载荷，预取命中、重复行和总线传输粒度决定真正的链路流量。

MoE 的 Batch 会改变每层至少触及一次的专家集合。设一层有 $E$ 个路由专家，每个 token 均匀选取 $k_e$ 个不同专家，token 之间独立。在 $B$ 个 token 中，给定专家一次都未被选中的概率是 $(1-k_e/E)^B$。对专家的命中指示量求和，得到

$$
\mathbb E[U_B]=E\left[1-\left(1-\frac{k_e}{E}\right)^B\right].
$$

对于 $E=256$、$k_e=16$，$B=1$ 时触及 16 个路由专家，$B=32$ 时期望触及 223.54 个，$B=128$ 时已接近全部专家。因此需要分别统计单个 token 执行了多少专家、整层要存多少权重、每步实际读到哪些专家。线上路由可能偏向少数专家，不同 token 的选择也可能相关。部署时可用路由轨迹直接统计每步选中的专家。

下表为 8192 历史 token 的单步 Decode 算例。权重与 KV 使用 BF16，GDN 循环状态沿用规范的 FP32，主机表为 160 GB。权重访问假定每个触及的权重读取一次且无跨步复用。状态读写计入历史 KV、索引键、循环状态和本步写回，未纳入中间张量和物理流量放大。

| 模型 | 活跃序列 | Backbone权重 GB | 逻辑缓存 GiB | 权重访问 GB/步 | 状态读写 GB/步 | 算子小计 TFLOP/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1 | 100.83 | 0.692 | 97.78 | 0.95 | 0.102 |
| Dense | 32 | 100.83 | 22.141 | 97.78 | 30.26 | 3.278 |
| MoE | 1 | 1002.77 | 0.445 | 77.07 | 0.14 | 0.092 |
| MoE | 32 | 1002.77 | 14.250 | 876.18 | 4.43 | 2.930 |

同样推进 32 条序列，MoE 的算子小计比 Dense 低约 11%，但期望访问的权重约为 Dense 的 9 倍。Dense 的权重主项在 Batch 增大后几乎固定，状态读写却随独立序列增加。MoE 的索引每步读历史键，主 KV 只取入选位置，因此其同口径状态访问更低。表中数字是整个模型的逻辑总量，实际部署应按 TP、EP 或其他布局映射到每个设备。

要从参数量估计执行时间，可以先数单个 token 执行的专家，再数同一轮选中的不同专家。结合读取次数和跨 token 复用，算出需要访问多少字节。实际经过 HBM 的流量还受缓存命中、对齐、预取和重读影响。最后按权重在各 Rank 上的放置和互联拓扑拆分流量，找出哪台设备或哪条链路拖住了同步。全模型读写量可以比较两种负载，实际速度要看各设备的流量和关键路径。

### 改变注意力结构与路由分布

固定 BF16 KV、单序列长度与上下文档位，考察四种状态布局。Full GQA 用 64 个 Gated GQA 层替换 Dense 的混合布局，作为状态容量的单变量对照。原 Dense 只有 16 层全局 GQA，另外 48 层保留 GDN 的递归和卷积状态。MoE DSA 对每个历史位置保存潜空间主 KV，并为独立索引层保存索引键。主 Attention 只选最多 2048 个位置，索引键仍须扫描完整历史。V4-style 是独立缓存布局案例，使用滑动窗口加不同压缩率的历史摘要，结果仅比较逻辑缓存，不假定模型能力、参数量或 Kernel 相同。

读者可以从层数、张量形状和精度复算表格。用 $S$ 表示每序列历史 token 数，单序列状态如下。

| 资源 | 参数与计算 |
| --- | --- |
| Dense / MoE Backbone | 50,416,609,280 / 501,384,950,784 个参数，MoE Backbone激活参数为 39,340,422,144。权重字节量等于参数数乘表示字节数 |
| N-gram | 每模型四张 $39{,}062{,}500\times512$ 表，共 80B 元素。BF16 为 160 GB，每 token 查四行，逻辑数据量为 4096 bytes |
| Dense GQA | 16 层，每层 K 与 V 各有 4 个 KV 头、头宽 256，BF16。每 token 共 $16\times2\times4\times256\times2=65{,}536$ bytes |
| Dense GDN | 48 层，每层 FP32 递归状态 $64\times128\times128$，BF16 卷积缓存 $12{,}288\times4$。合计 206,045,184 bytes，约 0.192 GiB |
| MoE DSA | 48 层主 KV 是 512 个潜变量和 64 个位置维度，12 个独立索引各保存 128 维 BF16 键。每 token 共 $2[48(512+64)+12(128)] =58{,}368$ bytes |
| V4-style | 48 层保留窗口 128、宽 512，23 个 CSA 层每 4 token 存一项主 KV 与 128 维索引，23 个 HCA 层每 128 token 存一项主 KV |

因此 Dense 混合布局是 $206{,}045{,}184 + 65{,}536S$ bytes。DSA 驻留为 $58{,}368S$ bytes，其单步主 KV 逻辑读取为 $48\times576\times2\times\min(S,2048)$，索引读取为 $12\times128\times2S$。V4-style 忽略压缩器状态的 BF16 容量为 $2[48\min(S,128)512+23\lfloor S/4\rfloor(512+128)+23\lfloor S/128\rfloor512]$ bytes。实际 HBM 读取还取决于分块、跨请求复用、页布局和 Gather 放大，可从 HBM 计数器按 Indexer 与主 Attention 分别核对。

| 逻辑缓存布局 | 8K / GiB | 32K / GiB | 128K / GiB |
| --- | ---: | ---: | ---: |
| Full GQA 对照 | 2.000 | 8.000 | 32.000 |
| Dense 混合 | 0.692 | 2.192 | 8.192 |
| MoE DSA | 0.445 | 1.781 | 7.125 |
| V4-style（未计压缩器状态） | 0.063 | 0.236 | 0.927 |

缓存仿真比较的是驻留字节。读取量则要按实际访问的历史范围另算。单序列 DSA 从 8K 增到 128K，主 KV 的**每步历史读取**按 2048 个选中位置仍为 108 MiB，索引键单步逻辑读取却从 24 MiB 增至 384 MiB。若仅测主 Attention Kernel，会遗漏瓶颈转移到索引扫描的条件。优化索引后，应同时确认读字节、索引打分时间和选点质量。

<iframe title="注意力结构与缓存仿真" src="images/performance-lab.html?view=cache" loading="lazy" style="width:100%;height:450px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开注意力结构与缓存仿真](images/performance-lab.html?view=cache)

也可以在保持 Top-16 与每 token 专家计算量不变的条件下只改变路由。把 256 个路由专家分成 64 个热点专家和 192 个其余专家。每个 token 分别以 $q$、$1-q$ 的概率进入两组，并在组内选出 16 个不同专家。设某组有 $E_g$ 个专家，被选中概率为 $q_g$，其期望独立专家数为 $E_g[1-(1-q_gk_e/E_g)^B]$。当 $B=32$、$q$ 从 25% 增到 80%，两组的专家覆盖之和从 223.54 降到 143.82，热点组 Token 分配却达到均衡值的 3.2 倍。若只看覆盖变少，会倾向认为权重搬运改善。若热点集中在少数 Rank，同步和收发瓶颈可能同时加重。实际部署应结合专家放置和流量矩阵验证这种权衡。

### 设备间有效载荷

在专家并行域中，令 $T$ 为该域本轮的 token 总数，$k_e$ 为路由 Top-k，$d$ 为隐藏宽度，$b$ 为每元素字节，$\rho$ 为远程专家分配占比。一次 Dispatch 的聚合有效载荷是 $Tk_edb\rho$。若 Combine 返回同尺寸结果，其载荷相同。以 $T=128$、$k_e=16$、$d=6144$、BF16 传输、$\rho=7/8$ 为例，单层单方向是 22,020,096 bytes，即 21 MiB。两段合计 42 MiB，未计索引、填充和协议开销。

下面几种传输都可以先从张量形状和精度算字节，再注明统计的是单 Rank、整组还是某条链路。

| 传输语义 | 常见对象 | 计算范围 |
| --- | --- | --- |
| AllReduce | DP 梯度或 TP 部分和 | 每 Rank 输入与算法实际收发 |
| AllGather | 恢复分片参数或拼接输出 | 分片大小、参与 Rank 及落地完整副本 |
| ReduceScatter | 带归约的分片梯度 | 输入全块到输出分片的收发 |
| All-to-All | MoE Dispatch 与 Combine | 每对源和目标 Rank 的 token 分配与远程命中 |
| 阶段间状态搬运 | Prefill–Decode 的 KV、Attention–FFN 的激活、Rollout 权重、多模态特征 | 按每条状态流的复用、版本、传输精度和批数计费 |

这个数来自整个并行域。时间估计需要再查哪台设备发送最多、哪些链路承载了同时发生的流量，有无跨交换层转发。例如理想均衡的 8 Rank 每 Rank 平均发送 2.625 MiB，但热点专家所在设备的接收量可以显著高于平均值。只有明确了聚合范围、路径和重叠条件，字节数才能转换为时延。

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

设 HBM 为 2 TB/s，四种精度的抽象计算峰值依次为 0.5、1、1、2 PFLOP/s。FP8 含一个摊销可忽略的张量缩放因子。MXFP8 按每 32 个 8 位元素额外存 1 字节计。FP4 取每 16 个 4 位元素额外存 1 字节的教学布局，全局缩放和转换暂略。于是四种平衡点分别是 250、500、500、1000 FLOP/B。$m=32$ 时，BF16、FP8 与 FP4 的强度约为 31.7、63.0 和 111.1 FLOP/B，三者均受 HBM 上界支配。到 $m=512$，BF16、FP8、FP4 这三种精度的上界已由峰值算力决定。在下面的 Roofline 仿真中，拖动 Batch 会沿屋顶移动工作点。同一个矩阵形状可以对应不同的算术强度，因为各精度的字节数不同。面板中的方阵 GEMM 固定输入、输出为 BF16，便于单独观察权重精度的影响。也可以选 8K 历史下的 LLMSys Dense 或 MoE，比较按逻辑流量估计的整模型工作点。峰值算力与 HBM 带宽独立设置。对于整模型选项，两者是聚合预算，算子间同步、互联与 HBM 流量放大还需要另算。

<iframe title="混合精度 Roofline仿真" src="images/performance-lab.html?view=roofline" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开 Roofline 仿真](images/performance-lab.html?view=roofline)

[]{#sec-performance-ffn-intensity}**对照 Dense FFN 与专家上投影。** 将上面的通用公式应用于参考模型的一条 SwiGLU 输入投影。两种模型的输入宽度均为 6144。Dense 投影输出宽度为 30720，单个专家的宽度为 2176。固定输入与输出为 BF16，忽略缩放元数据与重读，并假设各张量只穿过 HBM 一次。

| 投影形状 | 输入行数 | BF16 权重 | 权重 1 byte/元素 |
| --- | ---: | ---: | ---: |
| Dense FFN 单分支 | 32 | 31.80 FLOP/byte | 63.21 FLOP/byte |
| 单专家 FFN 单分支 | 32 | 31.38 FLOP/byte | 61.55 FLOP/byte |
| 单专家 FFN 单分支 | 16 | 15.84 FLOP/byte | 31.38 FLOP/byte |

若一层有 256 个 token，每个 token 均匀选择 16 个路由专家，256 个专家平均各收到 16 行输入。单专家上投影使用表中的 16 行作形状对照，真实行数由路由决定。1 byte 权重列只折算搬运量，设备算力需要按内核实际使用的指令选择。[比较 Dense 与专家投影曲线](../05-Models/images/architecture-lab.html?experiment=gemm)

H100 SXM 的产品规格 [[4]](#ref-4) 给出 80 GB HBM、3.35 TB/s HBM 带宽和带结构化稀疏的 Tensor Core 峰值。将 BF16、FP8 稀疏值减半，稠密理论峰值分别约 989.5、1979 TFLOP/s，平衡点约为 295、591 FLOP/B。前面的 $m=32$ 算例仍在 HBM 段。即使达到 3.35 TB/s，FP8 的理想上界也约为 211 TFLOP/s。若同一算子的片上 L2 搬运量达到 HBM 的 8 倍，且假设 L2 可用带宽 16 TB/s，L2 对应的上界就只有 $16\times63/8\approx126$ TFLOP/s。这里 L2 流量与带宽是教学设定，示范如何用实际计数替换它们，以及瓶颈为何会随缓存与低精度计算迁移。

**小 Batch Dense Decode 的权重读取。** @fig-performance-dense-trace 示意访存时间在单步中的占比。以参考 Dense 模型 Batch 1、8K 历史为例，每步约有 98.73 GB 逻辑访问量。若这些字节全部经过同一层存储，且 40 ms 全部用于搬运，达到 25 token/s 至少需要约 2.47 TB/s 聚合带宽。实际部署中，跨步复用可能减少 HBM 读量，重读、分片不均与同步也会改变时间预算。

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

**PD 与 AF 的传输频次。** Prefill–Decode 分离在请求从 P 池迁到 D 池时交接模型状态。若预填充已经得到首 token，交接通常位于首 token 到后续生成的依赖链上。若入口等待交接后才提交首 token，也要计入 TTFT。Attention–FFN 分离则在每个分离层发送激活，再取回 FFN 输出。先忽略重叠、切块和拓扑，令 $\alpha$ 为单次启动、$B_{\mathrm{link}}$ 为单向有效带宽，则

$$
T_{\mathrm{PD}}\simeq\alpha+\frac{V_{\mathrm{state}}}{B_{\mathrm{link}}},\quad
T_{\mathrm{AF}}\simeq2N_l\left(\alpha+\frac{B_{\mathrm{act}}d\,b}{B_{\mathrm{link}}}\right).
$$

| 8K 历史，$\alpha=5\,\mu\mathrm{s}$，链路 100 GB/s | 单请求 PD 状态 | PD 理想交接 | Batch 32 每轮 AF 载荷及等待 |
| --- | ---: | ---: | ---: |
| Dense，64 层 | 708.50 MiB | 7.434 ms | 48 MiB，1.143 ms |
| MoE，48 层 | 456.00 MiB | 4.787 ms | 36 MiB，0.857 ms |

PD 计完整逻辑状态且无副本膨胀，Dense 包含 GDN 固定状态，MoE 包含 Indexer 键。AF 的激活宽 6144，BF16，每层往返合计 768 KiB，实际专家复制和本地命中另计。Dense 每轮 AF 的启动项就占 0.640 ms，同样的启动延迟在 PD 单次大块交接中只占 0.005 ms。将多个小传输合并有望降低 AF 开销，但要为分批和同步的节拍重新建模。

**超节点 MoE 的最慢 Rank。** GB200 NVL72 [[5]](#ref-5) 提供 72 GPU 互联域，规格公布每 GPU 折算的 HBM 峰值为 8 TB/s，整域 NVLink 聚合规格约 130 TB/s。教学部署从域内取 32 GPU 做 EP-32，把 256 个路由专家均分，每 Rank 每层 8 个。固定 Batch 32、BF16 原生稠密峰值 2500 TFLOP/s，假设有效单向链路 100 GB/s、每阶段启动 2 µs。这个链路值是人为设定的有效值，与整域标称值口径不同。只对路由 FFN 的工作建模，共享专家、Attention、专家输入输出缓冲与其余权重另计。若每个专家三块矩阵均驻留全层，专家 BF16 权重约 30.80 GB/Rank。

设 $A_r$ 为期望路由分配数，$U_r$ 为独立专家期望数。单专家的矩阵元素数 $W_e=3\times6144\times2176$。每个 Rank 的 $F_r=2A_rW_e$，期望权重读取 $Q_r=2U_rW_e$。输入发起端均布、只扣除同 Rank 的本地命中，按最忙接收端计算 Dispatch、按其反向计算 Combine。

| 路由配置与 Rank | $A_r$ | $U_r$ | 权重 GB | 强度 FLOP/B | 远程接收 KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 均衡，任意 Rank | 16.0 | 6.99 | 0.560 | 2.29 | 186.0 |
| 80% 热点流量，热点 Rank | 51.2 | 7.99 | 0.641 | 6.41 | 595.2 |
| 80% 热点流量，冷 Rank | 4.27 | 3.33 | 0.267 | 1.28 | 49.6 |

将 $T_{\mathrm{dispatch}}+\max_r[\max(F_r/P_r,Q_r/B_{\mathrm{HBM},r})]+T_{\mathrm{combine}}$ 作为串行阶段预算，均衡时约 77.9 µs/层，热点组集中在 8 Rank 时约 96.3 µs/层。计算使用期望负载代入公式，真实批次的最大 Rank 可能更高。热点若分摊到更多 Rank，可在基本维持批内专家覆盖总数时缩短关键路径。超节点域外若只有 25 GB/s 有效带宽，热点 Rank 同一份载荷的单向时间约 26.4 µs，域内约 8.1 µs。Wide-EP 的取舍因而要同时看权重驻留、Rank 负载、通信域和跨域参与度。

@fig-performance-moe-trace 将负载差异展开到各 Rank 的执行时间线上。热专家所在的 Rank 更晚到达汇合点，已完成本地计算的 Rank 会等待。解释某个 Rank 的 collective 耗时时，应区分到达时间差与实际传输时间。

![MoE 专家负载不均时的 Rank 时间线。最慢分支推迟汇合，阶段长度为示意](images/performance-moe-rank-trace.png){#fig-performance-moe-trace}

### 关键路径、局部加速和排队

把算子、传输、同步和主机调度写成带时长的有向无环图。若节点 $v$ 历时 $t_v$，$C(v)$ 为最早完成时间，则 $C(v)=t_v+\max_{u\in{\mathrm{pred}}(v)}C(u)$。根节点的前驱完成时间取零。独立资源上的分支可以并行，只有在汇合处等待较慢的分支。共享同一设备或链路的操作还需加入实际排队或资源互斥依赖。$\max(T_{\mathrm{comp}},T_{\mathrm{comm}})$ 对应完全重叠的理想情况，无法重叠的部分应沿实际关键路径累加。

@fig-performance-dag 的左支执行 3 和 2 ms 两段计算，右支先传输 4 ms 再计算 4 ms。若分支资源独立，汇合 1 ms 的总时间为 $\max(3+2,4+4)+1=9$ ms。同一组节点全串行需要 14 ms。若传输使计算也因共享内存控制器降速，就要更新阶段耗时，或者添加资源约束重排时间线。

![两个分支并行、在 Merge 汇合的关键路径](images/performance-critical-path.png){#fig-performance-dag}

分支图先画清哪些操作要等前一步完成。再到设备时间线上看，计算、数据搬运和通信有多少能同时进行。并行分支全部结束后才能继续，因此重叠到底省了多少时间，要看最后完成的那一支。

![串行与异步重叠的时间轴。重叠需要数据就绪，并使用可并行推进的资源](images/performance-compute-overlap.png){#fig-performance-overlap}

Amdahl 定律 [[6]](#ref-6) 给出固定负载下优化某个串行时间分量的直觉。若该分量原占端到端时间 $f$，提速 $s$ 倍，其余耗时固定，则总加速比为 $1/(1-f+f/s)$。例如 GEMM 占关键路径 60%，单独加速 2 倍，端到端约为 $1.43\times$。当通信或其他阶段变成新关键路径时，需要重算 $f$ 或直接更新执行图。

将同一公式用于可并行比例 50%、90%、99% 的任务，在无新增通信的假设下，理论加速极限分别是 $2\times$、$10\times$、$100\times$。纯粹增加并行度带来的收益会逐渐逼近串行部分，实际扩展还须扣除新出现的同步和通信等开销。

在线服务还要记录 GPU 之前的排队。Little 定律 [[7]](#ref-7) 给出稳态平均在途数 $\bar L=\lambda\bar W$，其中 $\lambda$ 为同一统计边界的长期吞吐率，$\bar W$ 为平均停留时间。若平均吞吐为 20 请求/s，每个请求从进入队列到完成平均停留 0.5 s，平均约有 10 个请求在途。队列内的在途数需要使用纯等待时间，整条服务路径则包含执行时间。这条关系给出平均量的约束，尾延迟还取决于到达的突发性、服务时间分布和调度策略。

## 训练与后训练性能指标 {#sec-performance-training}

训练吞吐要结合有效的模型计算和实际工作量来看。后训练还要计入轨迹生成、反馈和策略更新占用的时间。

### 训练吞吐、MFU 与 HFU

这里把一次 optimizer 更新算作一个训练 step。若一次更新处理 $D_{\mathrm{step}}$ 个训练 token，耗时 $T_{\mathrm{step}}$，全局吞吐为 $D_{\mathrm{step}}/T_{\mathrm{step}}$。需要交代有效输入 token、填充 token 和有监督的 token 各自的口径。把吞吐除以设备数可以得到每设备归一化吞吐，单个 Rank 的工作份额还受并行方式影响。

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

| 训练指标 | 单位或计算依据 | 工程用途 |
| --- | --- | --- |
| 全局 / 每卡训练吞吐 | 有效 token/s 与有效 token/s/卡 | 测执行进度和资源产出 |
| Step Time | ms/参数更新步 | 归因计算、通信、调度和数据等待 |
| MFU / HFU | 模型 / 实际 FLOPs 相对峰值 | 对照有用计算与重计算、填充等开销 |
| Scaling Efficiency | 相对明确基准集群的归一化吞吐 | 评价固定全局负载的扩展收益 |
| Compute Budget / Time-to-Quality | FLOPs / 达到规定质量的墙钟时间 | 识别额外工作、吞吐或收敛变化 |
| Tokens-to-Quality | 达到同一验证门槛前实际处理的 token 数 | 将收敛预算与每秒训练吞吐分开 |
| Effective Training Throughput | 净有效 token / 作业墙钟时间 | 将保存、恢复和回滚计入进度 |

**用同一训练步比较 MFU 和 HFU。** 固定 128 卡、每卡参考峰值 2 PFLOP/s、每步 4,194,304 个有效 token。以附近万卡算例用到的 Dense 算子小计（约 1.2574 EFLOPs/步）为基础，假设开启重计算后额外执行相当于模型算子小计 20% 的 FLOPs。固定全局 Batch 和数值配方，比较两种假设布局。

| 训练指标 | 基线 | 开启重计算 |
| --- | ---: | ---: |
| 完整 Step Time | 8.930 s | 9.800 s |
| 模型 FLOPs | 1.2574 EFLOPs | 1.2574 EFLOPs |
| 含重计算的执行 FLOPs | 1.2574 EFLOPs | 1.5089 EFLOPs |
| 全局吞吐 | 469,668 token/s | 427,990 token/s |
| 每卡吞吐 | 3,669 token/s | 3,344 token/s |
| MFU | 55.0% | 50.1% |
| HFU | 55.0% | 60.1% |

这里的 Step Time 是算例设定值。开启重计算后设备执行了更多运算，HFU 升高，训练吞吐却下降了约 8.9%。如果重计算使更大的 microbatch 成为可能，应把峰值激活显存与重新测得的步时一起放进表中。

### 扩展收益与集群有效训练时间

固定全局工作量，$p_0$ 个设备的步时为 $T(p_0)$，扩容到 $p$ 个设备后的强扩展效率是

$$
\eta_{\mathrm{strong}}(p;p_0)=\frac{T(p_0)/T(p)}{p/p_0}.
$$

前面的梯度桶例子以假想的单 Rank 120 ms 为基准，8 Rank 约为 59.9%，16 Rank 约为 33.2%。真实模型应取能够装下权重、优化器和激活，且固定工作负载可以完整执行的最小集群作为基准。如果扩容时也按比例增加全局 Batch，使每设备负载大致保持不变，那么弱扩展可看 $T(p_0)/T(p)$。两者需要报告固定了哪些量。增大训练 Batch 可能改变优化轨迹，达到相同质量所需的 token 数也要测量。

| 指标 | 常用范围 | 对应问题 |
| --- | --- | --- |
| Kernel Time | 单设备单个算子 | 算子本身在哪里受限 |
| Step Time | 一次完整参数更新 | 数据、执行与通信重叠后的关键路径 |
| Active Training Time | 工程定义的正常训练阶段 | 稳态吞吐能维持多久 |
| Wall-clock Time | 从开始到规定停止条件 | 保存、评估、故障与恢复是否吞掉扩展收益 |

长作业还需定义观测窗口。稳态训练步的活跃时间可以占作业墙钟时间的一部分，余下时间来自输入等待、保存、评估或故障恢复。把回滚后重做的 step 从净进度中扣除，可用最终持久化的有效 token 数除以作业墙钟时间，得到集群有效吞吐。比较集群时同时列出稳态吞吐、墙钟吞吐与回滚损失，能区分算子慢和有效训练时间少这两类问题。

**从最小可部署集群扩到 10,240 卡。** 使用 W01 的全局 4,194,304 token、序列 8192 与 1T token 预算。仓库的计算估算器按投影、LM Head、Attention、索引以及已覆盖的 GDN 路径计算一个 step，Dense 得 $1.2574\times10^{18}$ FLOPs，MoE 得 $1.0192\times10^{18}$ FLOPs。它们是已建模算子小计，GDN 分块核心的部分操作、额外重计算和优化器更新等未全部覆盖。用于分母的是按同一小计定义的假设 MFU，不从两个模型的 FLOPs 推测其能力。设每设备参考 FP8 峰值 2 PFLOP/s，128 卡作为假设已通过容量和执行验收的最小集群，有效训练时间比例取 92%。若相同负载从 128、1024 到 10,240 卡，稳态 MFU 分别取 55%、50%、45%，则

$$
T_{\mathrm{step}}=\frac{F_{\mathrm{step}}}{N P_{\mathrm{card}}\mathrm{MFU}},\quad
X_{\mathrm{wall}}=0.92\frac{4{,}194{,}304}{T_{\mathrm{step}}}.
$$

| 模型 | 设备 | Step Time | 稳态 M token/s | 墙钟 M token/s | 1T 墙钟天数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 128 | 8.930 s | 0.470 | 0.432 | 26.79 |
| Dense | 1,024 | 1.228 s | 3.416 | 3.143 | 3.68 |
| Dense | 10,240 | 136.44 ms | 30.742 | 28.283 | 0.409 |
| MoE | 128 | 7.238 s | 0.579 | 0.533 | 21.71 |
| MoE | 1,024 | 995.27 ms | 4.214 | 3.877 | 2.99 |
| MoE | 10,240 | 110.59 ms | 37.928 | 34.894 | 0.332 |

128 卡到万卡的相对强扩展效率为 $45/55\approx81.8\%$，是所选 MFU 假设的结果。若 Dense 的 136.44 ms 稳态 step 在另一个分解中拆成 100 ms 计算、可完全压进计算窗口的 26 ms 梯度传输和其他耗时，那么剩余 36.44 ms 仍需由时间线中的暴露等待、输入或调度解释。若跨域拥塞使其中 12 ms 通信移出重叠窗口，应将完整 step 更新到约 148.44 ms，对应约 28.26M 稳态 token/s，再重新计算 MFU。这个反事实将通信放回关键路径，避免先用包含等待的 MFU 计算步时，又把同一段通信加一次。真实方案还要验证并行映射、Rank 间梯度流量、全局 Batch 与检查点恢复耗时。

### 混合精度与 Time-to-Quality

MLPerf Training [[9]](#ref-9) 将达到规定质量门槛用作训练计时的停止条件。设验证指标第一次满足预定阈值时已处理 $D_q$ 个 token，平均有效吞吐为 $R$。在把训练阶段之外的固定开销另计的近似下，$T_q\simeq D_q/R+T_{\mathrm{fixed}}$。真实实验应固定数据、评估频率、停止规则和模型质量指标，报告门槛是否达到，必要时对多个随机种子估计方差。

用 FP8 训练基准 1T token、100,000 token/s，则训练部分约需 115.74 天。假设某 FP4 混合配方实现端到端训练吞吐 $1.6\times$，为了达到同一门槛需要额外比例 $\delta$ 的 token。保持固定开销相同，有

$$
\frac{T_{q,\mathrm{FP4}}-T_{\mathrm{fixed}}}{T_{q,\mathrm{FP8}}-T_{\mathrm{fixed}}}
=\frac{1+\delta}{1.6}.
$$

额外 20% token 时约需 86.81 天。额外 60% 是时间持平点。曲线上的额外 token 是对收敛效率的敏感度变量，真实收敛曲线由实验测得。在下面的仿真中，低精度曲线与 FP8 基准的交点就是持平点。若目标质量无法达到，时间比也失去比较意义。

<iframe title="Time-to-Quality仿真" src="images/performance-lab.html?view=quality" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开Time-to-Quality仿真](images/performance-lab.html?view=quality)

Cim 等人的 MXFP4 预训练实验 [[10]](#ref-10) 提供了实际对照。论文在原生支持 MXFP4 的 MI355X 上，用 Llama 3.1–8B 与 C4 数据逐一改变 Fprop、Dgrad 和 Wgrad 的执行精度，图 1–2 对比验证困惑度与 token 预算，表 1–2 分开列达到质量所需的额外 token 和训练速度。论文报告稳定的确定性 $H_{16}$ 配方相对 FP8 约提高 20% 的稳态吞吐，达到目标需多 8–9% token，端到端提速约 9–10%。这些结果对应论文特定模型、数据和门槛。$1.20/(1.08\text{–}1.09)\approx1.10\text{–}1.11$ 是将论文吞吐与 token 区间代入简式得到的近似比值，完整训练计时还取决于实际评估与其他开销。

原论文的 [验证困惑度曲线与后段放大图](https://arxiv.org/pdf/2605.09825v4#page=3) 可以沿训练 token 轴观察不同配方接近 3.3 门槛的过程。

论文附录图 3 标出的变换可以帮助理解为何算术路径与数值路径要分别建模。设 $H$ 为正交矩阵，将同一个变换施加到两个相乘的操作数，理想算术下 $(XH)(WH)^\top=XW^\top$。实际在变换后量化，舍入误差和缩放发生变化，执行中也要支付变换和转换开销。只加速前向可能损失一部分峰值收益，却保留高精度的 Wgrad 路径。这正是 Time-to-Quality 要和低精度吞吐一起测量的原因。

### RL Rollout 与策略更新

在在线强化学习的一轮中，生成器从当前策略采样轨迹，环境或奖励模块给出反馈，训练端再消费轨迹并更新策略。同步模式下，采样、奖励、更新和权重发布中有依赖的阶段排在同一条时间线上。对于同一 prompt 的 8 条 rollout，即使大多数回复很短，最慢的工具调用或最长的生成也可能拖延整组。记录每轮生成 token/s 的同时，还需记录每秒完成轨迹数、奖励完成率、每轮训练实际消费的样本数和各阶段等待。

![后训练的轨迹生成、环境、奖励、策略更新与权重同步。端到端训练用 Time-to-Quality 衡量](images/performance-rl-pipeline.png){#fig-performance-rl}

后训练需要分别计量生成、反馈和更新的产出。轨迹可能提前结束，也可能等到策略已更新后才进入训练，因此生成 token 吞吐、有效轨迹数和实际消费量应各自记录。

| 后训练指标 | 计时或统计边界 |
| --- | --- |
| Rollout Token Throughput / Trajectories/s | 生成 token 和终态轨迹分别计数，标明截断及失败轨迹 |
| Reward / Verifier Throughput | 反馈或验证完成量，记录失败与积压 |
| Weight Synchronization Latency | 从训练端发布到生成端可用 |
| Policy Staleness | 生成采用的策略版本与消费时最新已发布版本之差 |
| Environment Wait Time | 每轨迹等待外部工具、环境或沙箱的累计时间及分布 |
| Rollout/Training Balance | 有效轨迹的产生、丢弃和训练消费速率 |
| Time-to-Quality | 从作业开始到外部质量指标达标的墙钟时间 |

verl 的计时表 [[11]](#ref-11) 将生成、奖励、参考模型、Actor 更新、验证和权重同步都作为独立计时项。若系统先出现轨迹积压，再出现策略过旧和样本丢弃，这些量能区分“生成器慢”和“训练端消费不过来”。

异步流水允许生成、评分和更新在不同资源池并行。稳定吞吐受单位时间可生成、可评分、可消费轨迹的最慢阶段约束，并应扣除过旧或失败的样本。若策略发布后队列仍有很多旧轨迹，需要报告策略版本差距及其对质量的影响。Agentic RL 还要分列 Sandbox 或环境交互时间、每轨迹工具调用和失败重试。最终比较可用达到目标奖励或固定外部评测门槛的时间与成本，避免把更长的轨迹直接当成更多学习进度。

MLPerf Training v6.1 的后训练任务 [[12]](#ref-12) 用固定的 grouped pass@4 质量目标计墙钟时间，将异步轨迹收集、策略权重传输、训练和评估纳入同一作业。单步 MFU 改善后，作业时间仍可能由环境或评估制约。比较完整方案时要固定质量门槛与验证规则。

**有效轨迹吞吐。** 生成数、有效数与实际进入更新的轨迹数需要独立统计。若有效筛选发生在奖励模型前，有效候选到达率为 $R_g p_{\mathrm{valid}}$，令奖励、更新的容量为 $R_r,R_t$，长期实际消费率不会高于 $\min(R_g p_{\mathrm{valid}},R_r,R_t)$，还可能受版本过滤和上游空转影响。定义 $R_{\mathrm{valid}}=N_{\mathrm{valid}}/T$、$R_{\mathrm{consumed}}=N_{\mathrm{consumed}}/T$，每秒队列按 $Q_{s+1}=Q_s+N_{\mathrm{ready}}-N_{\mathrm{trained}}-N_{\mathrm{dropped}}$ 更新。若固定每秒发布一个策略版本、生成端即时更新，等待了 $j$ 秒的轨迹在消费点落后 $j$ 个版本。实际还要加上生成、验证和权重分发耗时。

每秒生成 1000 条，预筛后 800 条，奖励端容量 1000，训练容量 600。按秒推演队列，对照保留全部轨迹与最多等待 2 秒两种策略。12 秒后，两者均消费 7200 条，积压分别为 2400 与 1800 条。启用期限时累计丢弃 600 条，第 12 秒消费的平均等待为 2 秒，普通 FIFO 为 3 秒。此时扩 Rollout 提高不了训练消费率，先增加训练容量或降低生产侧的过量采样，才可能减少无效工作。新鲜度改变学习数据分布，最终仍需用同一质量门槛评估。

## 推理与生成性能指标 {#sec-performance-serving}

推理同时受到首 token 延迟、生成速率和尾延迟约束。只有满足服务要求的请求才计入有效吞吐。

### 首 token、逐 token 和尾延迟

设请求到达客户端计时边界为 $a$，输出 $m$ 个 token 的时间戳为 $u_1,\dots,u_m$。本书的计数口径如下，与 AIPerf [[13]](#ref-13) 对首 token、Decode Duration 和流式间隔的区分相对应。若传输按 chunk 聚合，需保留 chunk 时间戳及 token 数，按客户端真实可见粒度报告。

| 指标 | 计算 | 观察对象 |
| --- | --- | --- |
| TTFT | $u_1-a$ | 排队、Prefill、首 token 后处理和传输 |
| ITL | $u_j-u_{j-1}$，$j\ge2$ | 相邻输出间隔及偶发停顿 |
| TPOT | $(u_m-u_1)/(m-1)$，$m\ge2$ | 每请求的平均后续输出间隔 |
| 输出结束时延 | $u_m-a$ | 从到达到最后一个 token。若还需响应收尾，另记录完成时刻 |
| 输出吞吐 | 窗口内输出 token 总数除以窗口长度 | 服务端总产出 |

把这些指标标到同一条时间线上，可以看到 TTFT 包含入口排队和首 token 的执行时间，ITL 则只跨越相邻两个输出。

![请求经过排队、Prefill 和逐步 Decode。首输出落在 Prefill 结束处，ITL 在相邻输出之间测量](images/performance-request-timeline.png){#fig-performance-request}

从 @fig-performance-request 的终点也能得到 $\mathrm{TPOT}=(T_{\mathrm{last}}-\mathrm{TTFT})/(m-1)$，其中 $T_{\mathrm{last}}=u_m-a$。若协议收尾计入 E2E，计算 TPOT 时仍只用最后一个 token 的时间戳。统计吞吐时应用同一窗口分别记录请求/s、输入 token/s、输出 token/s 和每 GPU 输出 token/s，并记录 SLO 达成率，以免请求长度差异掩盖实际服务规模。

对单 token 响应只报告 TTFT 和完成时延等可定义量。每请求 TPOT 的 P99 与把所有 ITL 展开后的 P99 使用不同样本权重，后者会让长输出贡献更多样本。分位数还应交代样本数、取样方法、失败或超时请求的处理。若只统计已成功完成请求的延迟，需要在同一份报告里给出失败率和超时率。

Prefill 通常能并行处理多个输入位置，但长上下文会让 Attention 计算更多位置对，也要读写更多数据。小 Batch Decode 则常把大量时间花在权重和历史状态读取上。假定每轮向 $B$ 个活跃序列各发一个 token，轮时为 $\Delta$，则该轮服务吞吐是 $B/\Delta$，每个持续生成的请求输出速率为 $1/\Delta$。Batch 增加后，前者可以上升且后者下降。新请求提前加入共享 Prefill 时，现有请求的 ITL 还会因调度干扰进一步拉长。

### 吞吐、交互速度和 Goodput

DistServe [[14]](#ref-14) 将 TTFT 和 TPOT 的约束共同用于评估部署。在本节的有限请求队列中，逐个判断请求是否满足 $\tau_{\mathrm{first}}$ 和 $\tau_{\mathrm{token}}$。请求 Goodput 定义为

$$
G_{\mathrm{req}}=\frac{\sum_i \mathbf{1}[\mathrm{completed}_i
                  \land \mathrm{TTFT}_i\le\tau_{\mathrm{first}}
                  \land \mathrm{TPOT}_i\le\tau_{\mathrm{token}}]}{T_{\mathrm{win}}} .
$$

对包含单 token 请求的工作负载，需约定其 TPOT 条件是否豁免。另一个容量指标是保持规定达成率（例如 99%）时的最大可承受请求到达率，适合做资源配置。这与某个具体负载点的达标请求/s可以并列。实际测试还要固定长度混合和随机种子，注明是开放到达、固定并发还是离线吞吐。MLPerf Inference [[15]](#ref-15) 的 Server 和 Offline 场景就采用不同的负载发生方式。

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

仿真使用固定种子的 240 个开放到达请求。请求间隔来自指数分布，提示长度在 256、512、1024、2048 中均匀取样，输出长度从 8、16、24、32 中取样。单设备有有限活跃槽位，按到达顺序在轮次边界接入。一轮中先处理新请求的 Prefill 并发出首 token，再推进在场的老请求各一个 token。新请求合计输入 $s$ 个 token 时，Prefill 时间为 $3+s/125$ ms。若有 $b$ 条老序列继续生成，Decode 时间为 $6+0.75b$ ms。两项在本轮串行，各自为空时跳过。结果用从零时刻至排空队列的墙钟时间计算，包含初始空闲和尾部排空。这是校验调度因果的教学服务模型，阶段时延系数独立于参考模型的硬件部署。

| 平均目标到达率 请求/s | 输出吞吐 token/s | 中位用户速率 token/s | P99 TTFT ms | P99 TPOT ms | 完成请求/s | 达标请求/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 324.5 | 85.3 | 51.4 | 21.3 | 16.14 | 16.14 |
| 24 | 482.2 | 55.6 | 124.7 | 29.4 | 23.99 | 23.99 |
| 32 | 587.4 | 41.1 | 775.3 | 31.8 | 29.23 | 14.25 |
| 40 | 617.7 | 38.8 | 1703.8 | 33.5 | 30.73 | 11.78 |

在 16 槽位、250 ms TTFT 和 70 ms TPOT 门槛下，24 请求/s 时该轨迹全部达标，32 请求/s 时达成率降到 48.75%。表中 TPOT 仍有余量，主因是槽位前的队列拉长。实际调优可检查等待主要位于接入、Prefill 调度还是传输，再决定改变调度预算、槽位或资源配置。下面的仿真将完成请求与达标请求放在同一坐标上，可以读出高负载下两者开始分离的位置。

<iframe title="推理服务与 Goodput仿真" src="images/performance-lab.html?view=serving" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开推理服务与 Goodput仿真](images/performance-lab.html?view=serving)

增加槽位可以减少入口排队，却会降低每个用户的生成速度。32 请求/s 时把槽位从 8 增到 16 和 32，P99 TTFT 从 2090 ms 降至 775、195 ms，持续在场的用户中位交互速率却从 64.1 降至 41.1、28.8 token/s。用 Dense 中 16 个 GQA 层每历史 token 合计 64 KiB 的线性 KV 成本估算，该轨迹下三组槽位的峰值 GQA KV 约为 0.79、1.37 和 2.35 GiB。此估计按本轮写回后、完成请求释放前的驻留历史数计算，GDN 固定状态与分页开销另计。更大的 Batch 减轻了入口积压，同时抬高每轮成本和容量门槛。槽位填满以后，新增的负载主要积在队列里。

在同一仿真轨迹上，可将缓存约束直接加到接入策略中。新请求按 $S_{\mathrm{prompt}}+N_{\mathrm{output}}-1$ 预留历史位置，若队头暂时无法容纳便等待，维持 FCFS。32 槽、32 请求/s 下，GQA KV 预算 1、2、4 GiB 时，P99 TTFT 分别约 715、299、195 ms，达标率 52.9%、97.1%、100%。实际峰值 GQA KV 约 0.98、1.98、2.35 GiB。1 GiB 预算下，单 GPU 教学模型输出约 587 token/s，达标输出只有 305 token/s。按相同窗口统计，该点的 P99 TPOT 为 31.0 ms，P99 ITL 为 53.0 ms。前者按请求等权平均，后者按间隔计样本，一次被 Prefill 打断的长停顿可以在 ITL 中更明显。按 4 GiB 预算，每 GPU 约 626 token/s，P99 TPOT 和 ITL 则为 49.0 和 78.6 ms。

**千卡资源配比。** 对 1,024 GPU 的 MoE PD 部署，假设两个池都用 8 GPU 为资源分配粒度，每组 P、D 的容量已经在目标长度分布上分别校准为 80、30 请求/s。256 卡用于 P、768 卡用于 D，可分别处理 2,560 与 2,880 请求/s。将 24 卡由 D 调给 P，容量变为 2,800 与 2,790 请求/s。仅增加 P 的资源缓解了原有计算约束，但下面的链路上限会让两种配比达到相同的理论请求率。从表中的每请求 456 MiB 交接推算，2,790 请求/s 需要约 1.334 TB/s 单向跨池聚合有效带宽，倘若该割只有 1 TB/s，理论上限将收紧至约 2,091 请求/s，尚未扣除拥塞、排队、通信开销和 SLO 失败。对于 AF，可用每轮经过分离层的激活数核算链路占用，将往返串行延迟加到 Token 关键路径，再验证 TPOT。P、D、AF 的计算与链路预算都通过后，仍由实际达标 token 数除以总 GPU 时间确定单位 GPU Goodput。

### Reasoning 与 Test-Time Scaling

Test-Time Scaling 增加推理长度、候选分支或验证计算，可能提高正确率，也会延长用户等待并增加成本。应固定问题集、判分规则和输出要求，再记录内部推理 token、可见输出 token、完整响应时延和正确率。若每题并行生成 $k$ 个候选，理想情况下，时延由最慢候选的生成时间和验证时间决定。计算量与费用则要把所有分支加在一起。比较配置时，同时看每秒有多少答案正确且按时交付，以及平均每答对一题要花多少钱。

![推理模型的首个生成 token 和首个答案 token。内部推理阶段可能占据两者之间的大部分时间](images/performance-reasoning-timeline.png){#fig-performance-reasoning}

流式推理可分开报告 TTFT 与 Time to First Answer Token。若服务端输出独立推理通道，按类型记推理 token 数 $N_r$、答案 token 数 $N_a$ 与推理占比 $N_r/(N_r+N_a)$。若服务仅输出答案，可测首个可见答案和完整响应时间，内部 token 需由服务端遥测提供。对推测 Decode，同时记录已验证的候选数、接受数、每次验证提交的 token 数与完整时间，避免高接受率掩盖验证开销。前缀缓存则应同时报告命中的输入 token 比例和实际节省的 Prefill 工作量。

| Reasoning 指标 | 统计方法 |
| --- | --- |
| 首生成 / 首答案时延 | 分别在第一生成 token、第一答案 token 处记时 |
| 推理 token、答案 token、总推理 token | 分别计可见答案与内部推理，并另列输入部分 |
| 正确率与正确答案 Goodput | 使用固定问题集与外部验证，后者加截止期 |
| 每正确答案成本 | 全部候选、验证与失败的成本除以正确数 |
| Quality–Compute Curve | 横轴用生成预算、实际 FLOPs 或成本，纵轴固定质量指标 |

以 Best-of-$n$ 为例，单次正确概率为 $p$，候选独立。若验证器在存在正确候选时能以概率 $v$ 选中它，则 $P_{\mathrm{correct}}=v[1-(1-p)^n]$。每候选生成和验证成本为 $c_g,c_v$，一次请求的期望单位正确答案成本为 $n(c_g+c_v)/P_{\mathrm{correct}}$。$p=0.30$、$n=4$、$v=1$ 时，理想正确率为 75.99%，生成 \$0.080、验证 \$0.008，每正确答案约 \$0.116。增至 8 个候选，正确率约 94.24%，每正确答案约 \$0.187。并行候选的理想时延含最慢生成加验证，串行候选则要累加历时，并行设备的成本仍全部计入。

Snell 等 [[18]](#ref-18) 在 PaLM 2-S* 的 MATH 设置中使用过程奖励模型，图 3–4 按候选预算和题目难度对照搜索策略。低预算下 Beam Search 有一定优势，高预算下优势会减小或反转。[论文的 MATH 测试正确率曲线](https://arxiv.org/pdf/2408.03314#page=10) 显示，按难度分配搜索预算时，16 次生成接近 PRM Best-of-N 的 64 次生成结果。题目难度和验证器误判使实测曲线与独立、完美验证的估计不同，调预算时应观察难度分桶与按时正确率。

### 多模态、Diffusion 与世界模型生成性能

多模态工作负载首先要定义服务单元和质量条件。视频长度翻倍可能增加时序 token，也可能改变分块、 decode 或帧率。因此应按整段视频、输出片段或一次控制更新来测，文本 token/s 无法说明这些工作完成得有多快。

| 工作负载 | 服务指标 | 需要固定或随结果报告的量 |
| --- | --- | --- |
| VLM | 编码耗时、TTFT、视觉样本/s | 分辨率、帧数、视觉 token、文本输入和输出长度 |
| Diffusion / Flow | 图像/s、单图延迟、NFE | 分辨率、采样器、条件分支、质量门槛 |
| 视频生成 | 首个可播放片段时延、整段延迟、视频/s | 帧率、帧数、分辨率、DiT 评估与 VAE decode |
| 流式语音 | 首音频时延、RTF 或 RTFx | 音频长度、采样率、质量和流式分块 |
| 世界模型 / VLA | 预测步/s、动作延迟、按期控制周期比例 | rollout 预测长度、动作块长度、任务成功率与控制周期 |

服务单位取决于一次执行推进什么状态。文本自回归每步推进 token，扩散和流模型每步更新潜变量，多模态模型先完成编码与融合，世界模型则推进时空状态。

![四种生成路径的处理粒度。自回归推进 token，迭代生成更新潜变量，多模态先编码融合，时空预测推进状态](images/performance-generation-paths.png){#fig-performance-modalities}

扩散或流生成的采样步可能包含多次模型评估。NFE（Number of Function Evaluations）应明确条件分支是否分别计数。即使分支合并为一次 Batch 调用，也要报告实际评估的样本数。对音视频，$\mathrm{RTF}=T_{\mathrm{processing}}/T_{\mathrm{media}}$，$\mathrm{RTFx}=1/\mathrm{RTF}$。RTF 小于 1 表示全段平均处理速度超过播放速度，首块延迟和播放期间的停顿仍要分别测。对于闭环控制，长动作块可能摊薄一次模型推理的开销，同时延迟对新观测的响应，宜将动作截止期和成功率放入同一次比较。

**视觉分辨率与 Prefill。** 下面使用正方形图像，每个 patch 边长为 16 像素，视觉特征不压缩。分辨率 $224^2$、$448^2$、$896^2$ 分别生成 196、784、3136 个 patch。视觉编码器全局 Attention 的打分位置数按 $P^2$ 增长，比例为 $1:16:256$。若以单层视觉全局 Attention 宽度 768 估算，打分和价值聚合约 $4\times768P^2$，对应 0.118、1.888、30.21 GFLOPs，投影与 FFN 另计。拼接 512 文本 token 后，LLM Prefill 长度为 708、1296、3648，因果位置对约为 0.251M、0.840M、6.656M。视觉压缩会减少与文本拼接的视觉 token，从而降低 LLM Prefill 的计算量和 KV Cache 占用。如果压缩放在 Encoder 之后，视觉编码器仍要执行原有的 Attention 计算。视频帧若独立编码，编码注意力按帧数线性累加，合并全局时空注意力后应改用总 patch 数的平方。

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
| 资源 | token、工具调用、能耗、尝试与总成本/任务 |

例如一次任务先做 180 ms Prefill 与计划，两个并行工具分别等 420 和 780 ms，再验收 150 ms。首轮共 1110 ms。若只重试慢工具，再花 650 ms 加 150 ms 重验收，总耗时 1910 ms。即使计划延迟减半也只省 90 ms，关键路径仍由工具和重试决定。若单次尝试成功概率为 0.6，最多尝试两次且相互独立，成功率为 0.84，平均尝试 1.4 次。每尝试 \$0.10、80 J 时，任务平均消耗 \$0.14 和 112 J，每成功任务约 \$0.167 和 133 J。若第二次完成已超出 SLO，应从达标分母扣除这些结果，成本与能耗仍然累计。

### 从设备功耗到有效产出

给定同一测量边界，窗口总能耗是 $E=\int_0^T P(t)\,dt$。设备 FLOP/s/W 描述给定工况的计算能效，服务层可以用 $N_{\mathrm{output}}/E$ 报告输出 token/J，用 $N_{\mathrm{success}\cap\mathrm{SLO}}/E$ 报告有效任务/J。训练中的 Energy-to-Quality 则积分到质量门槛达到的时刻。如果更快的配置提高瞬时功率，但同时缩短关键路径，最终电量可能下降。将平均功率乘以完整墙钟时间，能把空闲、等待和恢复阶段纳入核算。

![加速器、模型服务和最终任务对应三种能效分母边界及产出单位](images/performance-energy-efficiency.png){#fig-performance-energy width="70%"}

@fig-performance-energy 中以成功任务/kWh 报告任务级能效。若已有 $N_{\mathrm{success}}/E$（任务/J），乘以 $3.6\times10^6$ 即可换算。对同一训练时窗也可累积 GPU 能耗和主机能耗，并用质量达标的同一停止点结算。

测量报告需要标明功耗的读取位置。加速卡、整机、集群 IT 和包含制冷的总能耗对应不同边界。做端到端对照时，设备功耗采样和服务计数要使用同一时间窗，并在相同的任务组成和质量要求下比较能耗。一个长时间开放的在线服务还应约定如何分摊容量保留和低谷空转。

### TCO 和有效产出单价

总拥有成本（TCO）包含计算资源、网络、存储、供电与服务运维等支出，分摊到相同窗口后才能比较。某些租赁价格已含硬件和电力，按照费用边界计入一次即可。以 $C_{\mathrm{total}}$ 为计入后的总成本，以 $N_{\mathrm{output}}$ 为输出 token 数，则百万输出 token 成本为 $10^6 C_{\mathrm{total}}/N_{\mathrm{output}}$。若改用整条满足 SLO 的请求所贡献的输出 token 数作分母，应明确事务是否必须完成以及如何处理部分输出。对在线应用，可同时报告原始 token 成本和达标请求或任务单价。

| 运行目标 | 与资源消耗配对的有效产出 |
| --- | --- |
| 预训练 | 达到同一验证质量，计时间、能耗和总成本 |
| 后训练 | 达到同一奖励或外部评测门槛 |
| 推理服务 | 达到时延 SLO 的请求或这些请求的输出 token |
| Reasoning | 通过统一判分且在期限内交付的答案 |
| 音视频生成 | 满足长度、分辨率和质量条件的媒体 |
| Agent | 按时成功的任务，成本含失败与重试 |

**从千卡吞吐换算能效和 TCO。** 另取一个 1,024 GPU 的教学容量点。每卡输出 1000 token/s，达标请求贡献 85% 的输出 token。每卡分摊 IT 平均功耗 1 kW，PUE 为 1.2，全包成本为 \$3/卡时。于是集群输出 1.024M token/s、Token Goodput 0.8704M/s、设施功耗 1.2288 MW。以设施为边界，输出能效为 0.833 token/J，达标输出能效降为 0.708 token/J。每百万输出 token 成本为 \$0.833，换成每百万达标 token 则为 \$0.980。此处 85% 是 token 加权达成率，不能替代请求数口径。全包成本只计一次，PUE 用于将 IT 功耗换算到设施边界。

## 大模型性能测量与诊断 {#sec-performance-diagnosis}

一份压测报告写着，增加请求后，推理服务每秒多生成了约 100 个 token。部署团队真正需要回答的是，这套系统能不能多接用户，让更多请求按时完成。为此，要先复现用户看到的延迟，再把慢请求追到系统内部。@fig-performance-workflow 展示了从选指标到复测的步骤。

![大模型系统性能测量与诊断流程。从选择指标、固定条件和采集数据，到定位原因并按原口径验证优化收益](images/performance-diagnostic-workflow.png){#fig-performance-workflow width="78%"}

### 性能指标与测量方法

**先从一次请求的时间线测起。** 客户端为每个请求记录发送时间、流式输出时间和最终状态。发送到收到首个有效输出 token 的时间是 TTFT，包含网络、排队和首 token 生成。后续的输出时间用来计算 TPOT 和 ITL。一个响应块可能包含多个 token，此时要记录块的时间和 token 数，按真实可见的粒度报告间隔 [[13]](#ref-13)。按事先约定的时限与成功条件给每个请求判定是否达标，再用达标数除以测量时长得到 Goodput。对于 Agent，同样从完整任务起止计时，用任务 ID 串起工具调用和重试，并以外部验证结果判定是否成功。

**再把慢请求对到设备上的活动。** 用请求 ID 对齐客户端记录与服务端 Execution Trace，检查等待发生在进入执行队列之前、等待活跃槽位时，还是已经开始 Prefill 或 Decode 之后。先用正常运行采集服务基线，再开 Profiler 抓一小段有代表性的负载。硬件计数器采集可能触发 Kernel 重放，剖析时的墙钟时间应单独报告 [[3]](#ref-3)。

接下来按怀疑的阶段缩小测量范围。**模型基准**可以固定 Batch、上下文和精度，在独立运行中测完整 Decode 步，观察延迟随 Batch 怎么变。**微基准**再把一个 GEMM 或一次 AllReduce 拿出来，固定形状、精度与设备配置，测这一个操作能达到的速率。设备异步执行时，CPU 上两次读时钟可能只量到提交开销。用同一设备流上的起止事件计 Kernel 时间，等结束事件完成后读差值。若怀疑小 Batch Decode 卡在读权重，就用 HBM 计数器取实际读写字节，对照事件时长与相同访问条件下的带宽。@fig-performance-dense-trace 展示了权重搬运占据单步时间的情形。

这些步骤会产出几种口径不同的数字。规格表给出峰值，Roofline 给出资源约束下的理论上界，代入微基准带宽可估算目标阶段的耗时。在假设的负载与调度规则下运行得到的是仿真结果。在指定模型、配置和负载下采集到的时延与吞吐才是该系统的实测值。报告时，应让读者知道每个结论依据哪一种数据。

### 性能测试与对比条件

假设要比较同一模型在两个推理引擎上的在线容量。先用一份请求轨迹固定输入长度、输出长度或停止规则，以及到达时刻。若一边跑 128 输入、128 输出，另一边跑 8K 输入、2K 输出，两边每个请求的 Prefill 工作量和 KV 驻留时间都不同，Tokens/s 的差异便无法归因到引擎。逐档扫描目标到达率时，按计划时刻继续发请求，即使之前的请求还在排队。等上一批完成再发下一批，会在系统变慢时自动压低实际到达率，掩盖积压。

每轮只改变要比较的设置。复测需要记下模型检查点和精度、设备与互联、引擎版本和并行配置，以及请求轨迹、质量门槛和 SLO。测前用相同规则预热，测后注明用了多长窗口、是否计入队尾排空、重复了几次。若目标是单用户交互，可以固定 Batch 1 扫描上下文长度。若目标是离线吞吐，则持续供给待处理请求，观察稳态输出。两种负载都可以用来解释在线结果，但在线容量仍需在目标到达过程和 SLO 下测量。

尾延迟要连同失败一起读。100 个样本中，最慢 1% 只有一个观测值，少数请求就能改变 P99 附近的结果。延长测试并检查多次运行的分位数是否稳定，同时报告 P99 所用的样本数、拒绝率和超时率。即使某个超时请求没有首 token 时间，也要把它计入 SLO 达成率的分母，并判作未达标。否则，过载时被拒绝或等到超时的用户会从报告里消失。

### 性能指标的联合解读

开头多出的约 100 个 token/s 来自第 4 节的[连续批处理教学仿真](#负载率排队与连续批处理)。固定 16 个活跃槽位，约定 TTFT 不超过 250 ms、TPOT 不超过 70 ms。目标到达率从 24 提到 32 请求/s 后，输出吞吐从 482.2 升到 587.4 token/s，多了 21.8%。同时，Goodput 从 23.99 降到 14.25 请求/s，少了 40.6%。高负载下系统每秒完成约 29.23 个请求，其中只有 48.75% 达标，所以即使设备产出了更多 token，按时完成的请求反而更少。

接着查用户到底在哪儿等。P99 TTFT 从 124.7 ms 升到 775.3 ms，P99 TPOT 仅从 29.4 ms 升到 31.8 ms。这个差异让排查先聚焦首 token 之前。具体到每个慢请求，要用其到达、获准进入活跃槽位和发出首 token 的时间，分别量出入口等待与入槽后的时间。不同阶段的 P99 可能来自不同请求，应先在同一请求上算出各阶段耗时，再看最慢的那批请求把时间花在了哪里。这个仿真的主要等待发生在入槽之前。

找到等待位置后，再用同一负载验证改动。第四节已在 32 请求/s 下比较过槽位数。把槽位从 16 增到 32，P99 TTFT 从约 775 ms 降到 195 ms，而中位用户生成速率从 41.1 降到 28.8 token/s。入口等待缩短了，入槽后的用户每秒看到的 token 也少了。实际部署中，应在相同到达轨迹和质量要求下复测 Goodput，并同时检查 TPOT 和峰值显存，确认首 token 提速没有把代价转移到后续生成或显存上。

## 总结与思考

大模型系统的性能评价从计算量、存储容量、访存量和通信量出发，结合硬件约束与实际执行过程衡量有效产出。@fig-performance-framework 汇总了不同工作负载的评价口径。预训练关注 MFU、训练吞吐与 Time-to-Quality，RL 后训练还要跟踪有效轨迹供给。推理服务关注 TTFT、TPOT、吞吐与 Goodput，多模态与非自回归生成关注生成时延、处理速率与实时性，Agent 则看任务成功率、完成时间与单位成功任务成本。联合解读这些指标，才能判断局部提速是否改善了整体表现。性能优化的目标是在满足质量和服务要求的前提下，以更少的资源、能耗和成本获得更多有效产出。

![大模型系统性能指标与建模体系。工作负载决定资源需求和测量口径，各类指标用于评价质量与服务约束下的有效产出、能效和成本](images/performance-framework.png){#fig-performance-framework}

## 参考与引用

以下资料提供性能边界、训练与推理指标以及工程基准的原始定义。

1. []{#ref-1}**官方文档** NVIDIA Transformer Engine，[**Using FP8 and FP4 with Transformer Engine**](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)
2. []{#ref-2}**原始论文** Samuel Williams、Andrew Waterman、David Patterson，[**Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures**](https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf#page=2)，2009
3. []{#ref-3}**官方文档** NVIDIA，[**Nsight Compute Profiling Guide**](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline)
4. []{#ref-4}**官方规格** NVIDIA，[**H100 GPU Specifications**](https://www.nvidia.com/en-us/data-center/h100/#specifications)
5. []{#ref-5}**官方规格** NVIDIA，[**GB200 NVL72 Specifications**](https://www.nvidia.com/en-us/data-center/gb200-nvl72/#specifications)
6. []{#ref-6}**原始论文** Gene M. Amdahl，[**Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities**](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)，AFIPS，1967
7. []{#ref-7}**原始论文** John D. C. Little，[**A Proof for the Queuing Formula: L = λW**](https://doi.org/10.1287/opre.9.3.383)，Operations Research，1961
8. []{#ref-8}**原始论文** Aakanksha Chowdhery 等，[**PaLM: Scaling Language Modeling with Pathways**](https://arxiv.org/abs/2204.02311)，2022
9. []{#ref-9}**官方基准** MLCommons，[**MLPerf Training**](https://mlcommons.org/benchmarks/training/)
10. []{#ref-10}**原始论文** Musa Cim 等，[**Pretraining Large Language Models with MXFP4 on Native FP4 Hardware**](https://arxiv.org/html/2605.09825v4)，2026
11. []{#ref-11}**官方文档** verl，[**Training Configuration Parameters and Metrics**](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.html)
12. []{#ref-12}**官方基准** MLCommons，[**MLPerf Training v6.1: First LLM Post-Training Benchmark**](https://mlcommons.org/2026/09/mlperf-training-llm-post-training/)
13. []{#ref-13}**官方文档** NVIDIA AIPerf，[**Metrics Reference**](https://docs.nvidia.com/aiperf/dev/reference/ai-perf-metrics-reference)
14. []{#ref-14}**原始论文** Yinmin Zhong 等，[**DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving**](https://arxiv.org/html/2401.09670)，OSDI 2024
15. []{#ref-15}**官方规范** MLCommons，[**MLPerf Inference Rules**](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
16. []{#ref-16}**官方文档** vLLM Speculators，[**Throughput vs. Interactivity**](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/tutorials/throughput_interactivity/)
17. []{#ref-17}**教材** Richard C. Larson、Amedeo R. Odoni，[**Urban Operations Research §4.7 The M/G/1 Queueing System**](https://www.mit.edu/course/other/urban_or_book/www/book/chapter4/4.7.html)
18. []{#ref-18}**原始论文** Charlie Snell 等，[**Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters**](https://arxiv.org/html/2408.03314)
