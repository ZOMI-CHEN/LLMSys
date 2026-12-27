<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.1 大模型通信负载 (DONE)

把一次矩阵乘法分给四张 GPU，每张卡只做四分之一的乘加，为什么每张卡写回的数据却没有缩小到四分之一？以 [5.1](../../05-Chips/01-ChipWorkloads/section.qmd) 中的 LLMSys-50B 为例，FFN 一次处理 4096 个 token。四张卡平分中间通道，每张卡用 FP8 计算每个输出元素的一部分，得到的 BF16 部分和仍有 48 MB。只有把四份部分和按位置相加，每张卡才能用完整结果更新残差。

是否需要通信，取决于谁产生数据、谁接着用它，以及两者是否在同一设备上。@fig-net-map 将计算图里的依赖对应到设备之间的连接。要判断这些连接够不够用，需要知道**传什么、传多少、多久传一次、最晚何时完成、沿哪条路径传**。

![FFN 输出归约的通信需求](images/map.png){#fig-net-map width=85%}

## 大模型通信负载的形成

四张卡各自算出一份 FFN 部分和，经过归约，每张卡都得到完整输出。为什么互联端口发送的字节数会比部分和本身还多？

### 从模型计算图到跨设备数据依赖

在计算图 $G=(V,E)$ 中，节点代表算子，边表示算子之间的数据依赖。把算子分配到 GPU 后，即使相邻两个算子用的是同一组卡，也要看**每张卡算出了哪些元素，下一步需要的值是否已经算完整**。缺少的值要由其他卡提供。

这里切分的是点积的求和范围，输出矩阵的行数和列数都没变。具体到 @fig-net-split，四张卡持有相同的输入 $X$。FFN 的 30,720 个中间通道均分后，GPU $i$ 得到中间激活 $Z_i$，形状为 $4096\times7680$。下投影权重 $W_i$ 的形状为 $7680\times6144$。把点积按通道分成四段，便有

$$
Y_i=Z_iW_i,\qquad
Y=ZW=\sum_{i=0}^{3}Y_i.
$$

![四卡矩阵乘法的部分和归约](images/split.png){#fig-net-split width=90%}

每个输出位置都需要四张卡各贡献一个数。因此，@fig-net-split 中每个橙色框里的 $Y_i$ 都有 $4096\times6144$ 个元素。按 BF16 保存，每份占 $4096\times6144\times2$ B，即 48 MB。若残差在四卡上各保留一份，一次 AllReduce 就能把相同位置上的元素相加，让每卡拿到绿色框中的完整 $Y$。

### 通信负载的五个基本属性

把一次跨设备依赖记为

$$
\mathcal W=(D,V,F,T_{\max},P).
$$

这里 $D$ 是通信对象，$V$ 是指定位置统计的字节数，$F$ 是触发频率。图中的对象是 FFN 部分和，每次前向计算执行 FFN 下投影时，都会触发一次归约。本例中，每张卡对应一个 rank。每卡提供 48 MB 的逻辑张量，用 BF16 执行四卡 Ring AllReduce 时，每卡发送 72 MB、接收 72 MB。本节容量按 $1\ \mathrm{KB}=2^{10}$ B、$1\ \mathrm{MB}=2^{20}$ B、$1\ \mathrm{GB}=2^{30}$ B 换算，速率 MB/s、GB/s 与 Gb/s 按十进制计算。

$T_{\max}$ 是从发送端备好数据到接收端必须用到它为止的时间。假设首 token 时延（TTFT）目标为 100 ms，排队、计算等其他串行工作占 60 ms，留给归约的时间就有 40 ms。若一次前向计算需要串行完成 128 次归约，均分后每次可用 $40/128=0.3125$ ms。这就是开篇图中 312.5 μs 的来源。实际分配时还要考虑哪些计算能与归约重叠。

最后一项 $P$ 是物理路径。将这四个分片从一个高速互联域分散到两个域，张量大小和使用时刻都没变，部分流量却要与其他任务共享网卡和交换机上行。

### 从逻辑数据传输到物理互联链路

两份数据即使一样大，只要目的设备不同，争用的端口就可能完全不同。沿 @fig-net-path 的绿色路径，GPU 0 从 HBM 读出 FFN 部分和，经互联端点注入 Scale-Up 网络，GPU 1 接收后写入本地 HBM。若 GPU 0 选中的专家在域 B 的 GPU 2 上，激活就要沿橙线依次经过设备 I/O、源网卡（NIC）、Scale-Out 交换网络、远端网卡和设备 I/O。Prefill 与 Decode 分离（P/D 分离）且跨域部署时，搬运模型状态也会占用这条路径上的资源。

![host 输入、域内归约与跨域传输](images/path.png){#fig-net-path width=90%}

这里把 CPU 所在的系统一侧称为 host。紫色虚线从 host 内存出发。以全书的 N-gram Embedding 为例，若在 host 上查四张表，每个 token 取回四个 512 维 BF16 向量，共 4 KB，须在融合投影前经 PCIe 等 host 接口送达加速器。host 侧编码器生成的输入特征也可走这条路径。具体经过哪些接口取决于模块位置和拓扑，同一个高速互联域可以跨越多个计算托盘。

## 大模型训练的通信负载

沿用 [5.2](../../05-Chips/02-NumericFormats/section.qmd) 的 FP8 混合精度训练示例，线性层用 FP8 做矩阵乘、FP32 做累加，结果可以按 BF16 写回。以 Transformer Engine 的 FP8 Attention [[14]](#ref-14) 为例，模块可用 BF16 输入和输出，内部两次矩阵乘用 FP8，Softmax 用 FP32。**估算通信量要看发送缓冲区里的数据格式。**

### 模型参数与梯度同步

两个模型副本处理了不同的样本，各自算出的梯度也不同。要让它们在更新后仍持有相同的参数，就得先合并对应的梯度。@fig-net-parallel 上方的两个 LLMSys-50B 副本以数据并行（DP）方式训练，每个副本分布在四张卡上。假设所有主干参数参与训练，梯度在本地用 FP32 累积，同步时转为 BF16。一份完整梯度有 100,833,218,560 B，按本节口径约 93.91 GB，按厂商常用的十进制口径约 100.83 GB。均分到四个 rank 后，每份为 $50\,416\,609\,280\times2/4$ B，约 23.48 GB。

![三种并行方式的通信，(a) 数据并行同步梯度; (b) 流水线并行传递激活与梯度; (c) 专家并行分发并合并 token](images/parallel.png){#fig-net-parallel width=90%}

假设两个副本分处不同高速域，持有相同参数分片的两个 rank 组成一组，执行 Ring AllReduce。每个 rank 在一个训练 step 内累计发送、接收各 23.48 GB。若每个 step 用时 500 ms，平均发送带宽约为 $25\,208\,304\,640/0.5\approx50.42\times10^9$ B/s，即 50.42 GB/s。多卡共用一张网卡时，还要把同一时间窗内各卡的发送量加起来。

训练框架通常把多份梯度合成一个 gradient bucket，等其中的梯度都算完后再发起同步。假设一个 step 中除通信外的关键路径耗时 480 ms，最多还能等 20 ms。若某个 bucket 就绪后还有 30 ms 的独立计算能与通信重叠，这组梯度就有 50 ms 完成同步。估算端口峰值时，需要检查各个 bucket 的发送时间窗有多少重叠。

若采用 PyTorch 的 Fully Sharded Data Parallel（FSDP）[[2]](#ref-2)，本卡还要在使用某层权重前收齐缺少的参数。因此除了更新前的梯度同步，每层计算开始前也可能出现接收峰值。

### 中间激活值与模型层间传输

采用张量并行（TP）时，同一层的多个分片需要交换计算结果。Megatron-LM [[1]](#ref-1) 的 @fig-net-tp 中，两条计算支路在输出侧汇合。开篇的四卡 FFN 也有这样的汇合点。如果归约多用 3 μs，依赖完整结果的残差计算也要推迟 3 μs。

![Megatron-LM 的张量并行，(a) MLP 分支在输出投影后归约; (b) 自注意力分支合并各头的计算结果-Narayanan 等 [[1]](#ref-1)](images/tp.png){#fig-net-tp width=70%}

流水线并行（PP）将模型划分成多个 stage，每个 stage 包含连续的若干层，由一张或多张卡执行。训练时，一个 batch 拆成多个 **micro batch**，依次通过各个 stage。在 @fig-net-parallel 的中间一行，橙色箭头向右传递 stage $i$ 的输出激活 $X_i$，棕色箭头向左传回损失 $L$ 对它的梯度 $\nabla_{X_i}L$。

假设一个 micro batch 共含 4096 个 token，$X_i$ 和梯度都是完整的 $4096\times6144$ BF16 张量。相邻 stage 之间，前向和反向各传 48 MB。若下一个 stage 位于另一高速域，且只留出 0.5 ms 接收激活值，忽略固定开销也需要 $48\times2^{20}/0.0005\approx100.66$ GB/s。如果每个 micro batch 只含 2048 个 token，单条消息就缩小到 24 MB。处理同样的 4096 个 token，每个方向都要发两次。

### MoE 的 token 路由与长上下文中的 KV 交换

LLMSys-500B-A40 每层有 256 个路由专家和一个共享专家。采用四路专家并行（EP），每卡放 64 个路由专家。@fig-net-parallel 下方，GPU 0 上的 Router 为一个 token 选出 16 个专家，恰好每张卡各四个。先假设输入和输出都用 BF16，每份输入占 $6144\times2$ B，即 12 KB。Dispatch 时，每个专家需要一份输入，共 192 KB。其中四份留在本卡，其余 12 份合计 144 KB，要发到另外三张卡。若输出的维度和精度不变，Combine 时还要收回 144 KB。

DeepSeek-V3 [[15]](#ref-15) 在训练时用 FP8 分发专家输入，Combine 保留 BF16。按图中的路由，若暂不计量化因子，发往其他卡的数据量降至 $12\times6=72$ KB，返回仍有 144 KB。双向合计从 288 KB 降到 216 KB，节省四分之一。

这样的 All-to-All 流量随路由变化。当多张卡同时把输入发往同一张卡时，接收端可能排队，推迟后续的 Combine。估算 DeepEP [[3]](#ref-3) 等通信库的实际发送量时，还要确认同一张卡上的多个专家能否共用一份输入，到达后再就地复制。跨域时，这一差异会直接反映在网卡出口上。

采用上下文并行（CP）时，每张卡要接收哪些 KV 块，取决于本地 query 能访问哪些位置。@fig-net-cp (a) 是 Megatron Core [[4]](#ref-4) 的 TP2 × CP2 原图。分图 (b) 只沿序列切四份，每卡保留全部 KV head。假设各卡都遍历其余三段 K、V，Ring Attention [[5]](#ref-5) 可让这些块逐轮到达。

![上下文并行的 KV 交换，(a) 张量并行与上下文并行的组合; (b) 四卡交换各自持有的 KV 块-Megatron Core [[4]](#ref-4)](images/context.png){#fig-net-cp width=90%}

设一层 GQA 有 $H_{\rm KV}$ 个 KV head，每个 head 的维度为 $d_h$，每个元素占 $b$ 字节。将 $N$ 个位置均分给 $p$ 张卡，遍历所有 KV 块时，每卡从远端接收

$$
V_{\rm remote}=\frac{p-1}{p}\,2NH_{\rm KV}d_hb.
$$

取 $N=4096,p=4,H_{\rm KV}=4,d_h=256,b=2$，每卡需收 12 MB。若域内传输预算为 100 μs，忽略启动开销，接收带宽至少要达到 125.83 GB/s。这里按完整遍历计算，若 attention mask 允许跳过整块，实际发送量就会减少。序列长度翻倍时，全局注意力中 query 和 key 的配对数增至四倍，KV 交换量只增至两倍。

GQA 用更少的 KV head 减少每个 token 的传输量。MLA 可以直接传压缩后的 KV latent 和位置编码分量，省去传输展开后的 K、V。GDN 若按序列连续切分，则要在分段处交接递归状态和卷积缓存。因此不能把一层 GQA 的流量乘以 64。

### 强化学习训练与推理的权重交换

训练端更新 Actor 后，Rollout 实例要用新版本采样。完整发送一份 50B 主干的 BF16 权重需要传输 93.91 GB，与整份 BF16 梯度相同。HybridFlow [[6]](#ref-6) 展示了[训练与推理的分片布局](../../../03-Software/12-RLSystems/03-WeightSync/section.qmd)的变化。目的设备已有的分片可以复用，向多组实例分发则可能增加端点发送量。

若训练与采样实例分处不同高速域，每 10 秒发送一份完整权重，平均带宽为 10.08 GB/s。若新一轮采样只允许停顿 0.5 秒，发布窗口内的有效带宽就要达到 201.67 GB/s。两个数相差二十倍，规划上行容量时要看发布窗口与其他作业重叠的程度。

## 大模型推理的通信负载

同一层 FFN 在处理提示词和生成下一个 token 时都要归约。进入 Decode 阶段，每次传输的张量行数大幅下降，每步的归约次数却保持不变。

### Prefill 与 Decode 的通信特征

设 batch size 为 $B$，每条请求的提示词长度为 $N$。Prefill 一次处理 $BN$ 个 token，常规 Decode 每步为每条活跃序列生成一个 token。忽略填充和分块，同一输出投影在两个阶段需要归约的逻辑张量大小分别为

$$
S_{\rm pre}=BNHb,\qquad S_{\rm dec}=BHb.
$$

取隐藏维度 $H=6144$，每个元素占 $b=2$ B。单请求 Prefill 处理 4096 行，一次归约的逻辑张量为 48 MB，四卡 Ring 每卡发、收各 72 MB。Decode 每步只新增一行，对应的两个数降为 12 KB 和 18 KB。当 batch size 增至 128 时，Decode 的逻辑张量回升到 1.5 MB。

**每步需要多少次归约，取决于输出张量如何分布在各张卡上。** 50B 的 64 层中有 48 层 GDN、16 层 GQA。以四路 TP 为例，GDN 的 16 个 key head、64 个 value head 可按组分给四卡，每卡持有 4 个 key head 和对应的 16 个 value head，卷积和递归状态随通道留在本地。GQA 每卡持有 1 个 KV head 和 8 个 query head。假设两类输出投影和 FFN 下投影都沿矩阵乘的求和维度切分，每张卡保留一份完整的残差。忽略框架额外的同步操作，每次前向计算共有 $48+16+64=128$ 次这类归约。若 GDN 整个模块在各卡复制，则只剩 $16+64=80$ 次，代价是重复计算和存储。若参数也分片存储，还需单独统计 AllGather 的流量。

假设 128 次归约依次执行，消息大小相同，且不与计算重叠。Prefill 沿用开篇的 40 ms 归约预算，每次可用 $40/128=0.3125$ ms。若 Decode 的每个输出 token 时延（TPOT）目标为 10 ms，其他工作占 9 ms，留给归约的 1 ms 分到每次就只有 $1000/128=7.8125$ μs。

在[归约时间轴实验](labs/timeline.html)中切换 Prefill 和 Decode，观察每卡的激活行数和收发量。两条时间轴分别按各自的单次预算绘制，虚线标出归约期限。先调高带宽，再调低固定开销，观察哪个操作能让 Decode 在期限内完成归约。

<iframe src="labs/timeline.html" title="Prefill 与 Decode 的归约时间轴实验" width="100%" height="750" style="border:0"></iframe>

默认带宽为 250 GB/s，单次固定开销为 9 μs。Prefill 每次归约约需 310.99 μs，累计 39.807 ms，刚好落在 40 ms 预算内。Decode 每次只需 9.074 μs，累计却要 1.161 ms。**紫色的固定开销一项就越过了 Decode 的预算线。** 增加带宽只能缩短橙色的传输时间。把固定开销降至 5 μs 后，每次还有 2.8125 μs 传输 18 KB，所需有效带宽约为 6.55 GB/s。

### KV Cache 与递归状态传输

在 P/D 分离的部署中，Decode 实例需要先拿到 Prefill 处理提示词时生成的模型状态。@fig-net-separation 上方将交接画在两个阶段之间。实际可以逐层分块传输，只要各块在第一次读取前到达。DistServe [[7]](#ref-7) 的架构图给出了两类实例的连接方式。

![分离式推理的两种通信边界，(a) P/D 在请求切换阶段交接状态; (b) A/F 在模型层内往返传输激活-DistServe、MegaScale-Infer [[7]](#ref-7) [[8]](#ref-8)](images/separation.png){#fig-net-separation width=90%}

在 MHA 或 GQA 层中，每个位置都要保存一份 K 和一份 V。单请求上下文长度为 $N$，有 $L$ 个这样的层，KV head 数为 $H_{\rm KV}$，每个 head 的维度为 $d_h$，每个元素占 $b_{\rm KV}$ 字节，逻辑容量为

$$
S_{\rm KV}=2LNH_{\rm KV}d_h b_{\rm KV}.
$$

50B 每四层只有一层 Gated GQA，因此每增加一个 token，BF16 格式的 KV Cache 增加 $2\times16\times4\times256\times2=65\,536$ B。其余 GDN 层在处理完一段输入后，只需保留递归矩阵和短卷积缓存。每层有 64 个 value head，各自保存一个 $128\times128$ 的 FP32 矩阵。卷积通道数为 $2\times16\times128+64\times128=12\,288$，全书 V1.2 配置指定每通道保留 4 个 BF16 缓存槽（`conv_cache_slots=4`），按完整卷积核长度计。48 层的递归矩阵合计 192 MB，卷积缓存合计 4.5 MB。单序列交接量为

$$
S_{\rm handoff}=N\times64\ \mathrm{KB}+196.5\ \mathrm{MB}.
$$

在[模型状态交接实验](labs/state.html)中，保持 BF16，依次选择 1K、4K 和 16K 上下文。蓝色的 K、V 两列每行代表 1024 个 token。上下文增长到原来的 16 倍，GQA 的历史缓存从 64 MB 增至 1024 MB，GDN 则始终在原有的 196.5 MB 空间内更新状态。

::: {.callout-note collapse="true" title="辅助演示　KV Cache 与递归状态交接"}

<iframe id="fig-net-state" src="labs/state.html" title="LLMSys-50B 的 GQA 与 GDN 状态交接实验" width="100%" height="540" style="border:0"></iframe>
:::

切回 4K，单序列需交接 452.5 MB。在 100 GB/s 的有效带宽下，仅传输数据就需要 4.745 ms。若只把 GQA 的 K/V 改为 FP8，忽略缩放因子，交接量降至 324.5 MB。**K/V 的字节数减半，整次交接量只减少了约 28%。** 上下文越短，固定状态所占的比例越大。

500B-A40 的 DSA 采用另一种布局。每层为每个位置保存 512 维 KV latent 和 64 维位置编码分量，每四层共享一份 128 维 index key。于是 BF16 缓存为

$$
\begin{aligned}
S_{\rm DSA}&=2N[48(512+64)+12\times128]\\
&=57N\ \mathrm{KB}.
\end{aligned}
$$

这里的 2 表示 BF16 的字节数。K 的内容分量和 V 共用同一份 KV latent，不需要分别计数。Indexer 每次最多选出 2048 个位置参与注意力计算。后续 query 可能访问本次未选中的位置，因此交接整段历史时仍需传输完整缓存。

若 Decode 端已有前 $C$ 个位置的 GQA 缓存，只需补传 $(N-C)\times64$ KB 的 K/V。但 GDN 仍需位置 $N$ 的最终状态。若只保留了前缀末端的快照，就要重新计算后续 token 的状态，或传送更新后的快照。如果两端按不同方式划分 head，一块连续的数据还可能要拆成小消息，经多个端口发送。

实验中的 5 ms 预算来自一次假设的跨节点交接。从状态就绪到首次使用有 15 ms，其中其他串行工作占 10 ms。将 4K 上下文的 K/V 恢复为 BF16，把有效带宽从 100 GB/s 降到 90 GB/s，传输时间的下界就超过了 5 ms。即使单请求独占链路，传完 452.5 MB 也至少需要 94.90 GB/s。这个期限对应第一步 Decode 的输入就绪时刻，首 token 若已由 Prefill 端返回，交接延迟可能体现在后续 token 的间隔中。

### MoE 专家分发与跨节点计算

注意力计算需要反复读取历史缓存，专家计算只需要当前 token 的激活。把两者分开放置（A/F 分离），可以让历史缓存留在 Attention 端，代价是每层都要等待激活往返。MegaScale-Infer [[8]](#ref-8) 的这次往返在 @fig-net-separation (b) 中画成一条折线。专家结果返回后，Attention 端合并结果、更新残差，下一层才能读取新的输入。若两组实例跨节点部署，原先留在本卡的四份激活也要经过网络。

以 500B-A40 为例，单请求每步生成一个 token，按专家分别传输输入与输出，暂不计共享专家和元数据。若两个方向都用 BF16，每层每个方向的传输量为 $16\times12=192$ KB，48 层累计 $2\times48\times192=18\,432$ KB，即 18 MB。若每个 Decode step 的通信预算为 1 ms，按 48 层均分，每层往返只有 20.83 μs。

若分发和返回各有 5 μs 固定开销，两个方向串行传输数据的时间只剩 $1000/48-2\times5\approx10.83$ μs。假设两方向有效带宽相同，单请求所需带宽为

$$
B_{\rm req}=\frac{2\times192\times1024}{(1000/48-10)\times10^{-6}}
\approx36.3\ \mathrm{GB/s}.
$$

对同一个 token，专家要先收到输入、完成计算，才能返回结果。即使链路全双工，两个方向的固定开销也要逐层相加。

## 多模态与生成模型的通信负载

视觉编码器可以把一张图的特征一次交给语言模型。视频生成网络却会在多轮去噪中反复读取相邻设备上的时空块。此时，切分边界和重复次数同样重要。

### 跨模态特征传输

把四个相邻位置合成一个位置，传输量就会降到四分之一吗？在 @fig-net-modal 中，设备 A 上的 Vision Encoder 将 $448\times448$ 图像按 $14\times14$ 切成 1024 个 patch，输出 $1024\times2048$ 的 BF16 特征。Merge 把相邻 $2\times2$ 个位置拼成一个向量，位置数减为四分之一，向量宽度却扩大四倍。结果形状为 $256\times8192$，仍占 4 MB。直到 Projector 把宽度映射到 6144，数据量才降到 3 MB。

![视觉特征的跨设备传输](images/modal.png){#fig-net-modal width=90%}

把 Merge 和 Projector 移到设备 B，链路上传的就变成 4 MB。若语言模型只留出 0.1 ms 接收每张图的特征，前后两种放置分别需要至少 31.46 和 41.94 GB/s。若设备 I/O 的有效带宽为 40 GB/s，忽略固定开销，投影放在设备 A 时只需 78.64 μs，移到设备 B 后则要 104.86 μs，超出预算。

### Diffusion 与视频模型的时空数据交换

生成视频时，设备之间传过一次的特征，下一轮去噪时可能还要重新计算、重新传输。@fig-net-xdit 上方的采样过程每轮都调用下方的 DiT 主干，最后由 VAE 解码。xDiT [[9]](#ref-9) 展示了不同切分位置。这里沿序列切分，考察哪些时空块必须读到其他设备上的 KV。

![xDiT 的采样循环与多维并行-xDiT [[9]](#ref-9)](images/xdit.png){#fig-net-xdit width=78%}

设视频的帧数、高、宽分别为 $D_t,D_h,D_w$，VAE 在三个轴上的压缩率为 $c_i$，潜空间中 patch 在各轴上的长度为 $p_i$。每个轴分别向上补齐，得到

$$
N_v=\prod_{i\in\{t,h,w\}}\left\lceil
\frac{\lceil D_i/c_i\rceil}{p_i}
\right\rceil.
$$

全书视频扩展取 120 帧、$720\times1280$，压缩率 $(4,8,8)$，patch 为 $(1,2,2)$，得到 $30\times45\times80=108\,000$ 个视频 token。主干还拼入 256 个条件 token。为单独考察视频分块带来的通信，实验只统计视频位置间的 K、V，不计条件、VAE、输出投影、CFG 额外分支及其他并行通信。

@fig-net-video 按时间连续切分，30 个时间片各含 3600 个位置。K、V 各宽 6144，按 BF16 传输。同一个位置的 K 和 V 只需向每张需要它的远端卡发送一次。采用全局注意力时，每个时间片都要发往另外三张卡，单层全组发送 $90\times3600\times2\times6144\times2$ B，约 7.416 GB。若注意力窗口只覆盖当前时间片和前后各一片，三处分界两侧各向对方发送一片，全组合计发送六个时间片的 K/V。

![视频分片间的双向 KV 依赖](images/video.png){#fig-net-video width=90%}

固定空间分辨率和卡数，帧数翻倍时，全局交换量翻倍，局部交换仍只经过三道边界。若改为沿高度切分，边界上的数据量取决于时间和宽度，帧数也会影响每次交换的字节数。局部注意力会改变感受野，生成质量需要另行评估。

在[通信矩阵实验的视频场景](labs/train.html?video)中，四卡依次持有 8、7、8、7 个时间片。全局模式下，持有八片的卡要发出 24 份，持有七片的卡要接收 23 份。全双工端点每方向 100 GB/s 时，仅最忙发送端就需要 21.23 ms。局部窗口模式下，中间两张卡各向左右邻卡发送一片，端点传输时间的下界降为 1.77 ms。若跨域上行更慢，还要检查相应方向上所有卡的合计流量。

每轮去噪经过 40 层，30 轮共触发 1200 次交换。若生成任务给这些交换预留 12 s，均分到每层只有 10 ms，全局模式仅看端点就会超时。两种模式的**四卡累计发送量**分别约为 8899 GB 和 593 GB，显存容量则取决于同一时刻驻留的块数。

### 语音与世界模型的实时通信

假设语音编码端每 20 ms 产生一块 $16\times1024$ 的 BF16 特征，每块 32 KB，每秒 50 块，平均仅 1.64 MB/s。特征可以经域内互联送到另一颗加速器，跨节点则要经过网卡。若从特征就绪到下游读取只允许 60 ms，合并五块会让首块在发送前就等 80 ms。即使单独发送，也要检查共享端口排队造成的尾时延。

世界模型和 VLA 在感知、预测与控制模块之间传递隐状态和动作序列。假设控制频率为 50 Hz，每轮只有 20 ms。感知和预测若已占 18 ms，留给跨设备交接与动作下发的总时间只有 2 ms。此时还要在训练或其他推理流量同时经过同一端口时检查尾时延。

## 从通信负载到网络硬件需求

给定通信对象和期限，还要确定哪一个端口承担了多少字节。回到开篇的四卡 FFN，先从部分和推导单卡流量，再检查具体路径和并发流量。

### 逻辑数据量、设备流量与链路流量

计算结束后，每张卡究竟需要完整结果，还是只要分给自己的一段？答案决定了归约之后还有多少数据要传。NCCL [[10]](#ref-10) 在 @fig-net-buffers 中用颜色标记数据来源。AllReduce 让每卡得到完整结果，ReduceScatter 只保留各自的一段，AllGather 可以再把各段拼齐。若各卡要拿到的是不同来源的指定片段，可用 All-to-All 交换。底部的 P2P 只连接指定的两个 rank。

![集合通信与点对点传输，(a) AllReduce 归约并同步结果; (b) AllGather 收集分片; (c) ReduceScatter 归约后分片; (d) All-to-All 交换分片; (e) P2P 在端点间传输-NVIDIA [[10]](#ref-10)](images/buffers.png){#fig-net-buffers}

设 AllReduce 输入的**逻辑大小**为 $S$。在理想的 Ring AllReduce 中，$p$ 张卡各自将输入均分为 $p$ 块。每张卡在 ReduceScatter 和 AllGather 两个阶段各发送 $p-1$ 块。因此每卡的**端点发送量**和接收量分别为

$$
V_{\rm send}=V_{\rm recv}=2\frac{p-1}{p}S.
$$

代入开头的 48 MB，四卡各发 72 MB、各收 72 MB，全组共发 288 MB。把发送和接收再相加，会重复计算同一次传递。若一份数据经过两跳，两条物理链路就各传输一次。按路径 $P_{ij}$ 统计链路 $e$ 上的有效载荷，固定单路径时为 $V_e=\sum_{i,j:e\in P_{ij}}M_{ij}$，这里的矩阵要用实际端点发送记录，$M_{ij}$ 是从 $i$ 到 $j$ 发送的字节数。多路径要按分流比例加权，计算链路上的实际比特数还要计入报头、编码和重传开销。

NCCL Tests [[11]](#ref-11) 用 $\mathrm{algbw}=S/T$ 报告操作处理逻辑数据的速率，AllReduce 的 $\mathrm{busbw}$ 再乘 $2(p-1)/p$。若上例耗时 1 ms，分别约为 50.33 和 75.50 GB/s。后一个指标适合按统一口径比较集合通信性能，具体哪条物理上行拥塞仍要看端口计数器。

**传输精度也会改变端口负载。** [5.2](../../05-Chips/02-NumericFormats/section.qmd) 中的计算格式与传输格式可以独立选择。即使矩阵乘采用 FP8，梯度仍可保留 BF16，专家输入和 KV Cache 也可以分别量化。对 $4096\times6144$ 的激活，BF16、FP8、紧密打包的 FP4 的理想载荷依次为 48、24、12 MB。若各阶段都按该位宽传输，四卡 Ring 每卡分别发送 72、36、18 MB。

以 MXINT8 为例，每 32 个元素共享一个 1 B 的缩放因子（scale），上例另需 0.75 MB，块未填满还可能要补齐。格式转换引入显存读写和额外启动。只有通信库支持所需的归约语义、数值误差可接受，且节省的传输时间超过转换开销，降低位宽才有收益。

### 带宽与时延预算

在同一端口统计有效载荷 $V$ 和持续有效带宽 $B_{\rm eff}$，以 $\alpha$ 表示一次完整操作的等效固定开销。在既定消息范围内，通信耗时的估计值和时延约束分别为

$$
T_{\rm comm}\approx\alpha+\frac{V}{B_{\rm eff}},
\qquad T_{\rm comm}\le T_{\max}.
$$

若按 Ring 每卡发送量代入 $V$，就要用相同口径的持续带宽，并把整个归约的固定开销只计一次。若统计的是物理链路实际传输的比特数，则用对应的线速计算，避免重复扣除协议开销。当 $T_{\max}>\alpha$ 时，可以反推

$$
B_{\rm req}=\frac{V}{T_{\max}-\alpha}.
$$

以开篇的 72 MB 为例，扣掉 9 μs 后，单次归约还有 303.5 μs，需要约 248.76 GB/s。若每次多等 3 μs，128 次就多用 0.384 ms，原先 39.807 ms 的 Prefill 也会超过 40 ms。频繁同步让微秒级的差异影响了首 token 时延。

再看 P/D 交接。设标称单向线速为 $R$，从线速到有效载荷的效率为 $\eta$，则 $R\ge8B_{\rm req}/\eta$。假设 5 ms 全用于传输，$\eta=85\%$，所需线速约 893.1 Gb/s。800 Gb/s 端口有效带宽 85 GB/s，传输要 5.58 ms。换成 1.6 Tb/s 后，端口本身只需 2.79 ms。

这次升级能节省多少时间，取决于 @fig-net-path 中沿途各段的剩余能力。将它们统一到同一方向、同一有效载荷口径，跨域通路满足

$$
B_{\rm eff}\le\min_{e\in P}B_e.
$$

这里 $B_e$ 是路径上资源 $e$ 可提供的有效带宽。若设备 I/O 只有 80 GB/s 可用，交接仍至少要 5.93 ms。两端的显存读写、接口注入、网卡收发和共享上行都可能成为限制。若还要给启动、排队和重分片留时间，可用于传输的窗口会更短。

### 流量分布、拓扑与硬件瓶颈

把源设备 $i$ 发往目的设备 $j$ 的字节记作 $M_{ij}$。以 MoE 为例，若逐份发送，$M_{ij}=n_{ij}Hb$，其中 $n_{ij}$ 是远端专家输入份数。矩阵行和是端点注入量，列和是接收量。两卡同属一个高速域时，交换这部分数据无需占用跨域上行。

下面的[通信矩阵与拓扑实验](labs/train.html)将 G0、G1 放在域 A，G2、G3 放在域 B。每卡 64 个 token，每个 token 选 16 个专家。两种合成路由都让 3072 份输入跨卡。切换到专家热点，观察第一列和两条橙色箭头。切换到视频场景时，同一张矩阵改由各卡需要的 KV 块生成。

<iframe src="labs/train.html" title="MoE 分发与视频注意力的端点、跨域流量和时间下界" width="100%" height="580" style="border:0"></iframe>

矩阵默认只统计 BF16 分发，按每份 12 KB 计数，显示值经过四舍五入。切换为 FP8 分发，同一路由下全组发送量从 36 MB 降到 18 MB。默认放置下，两条橙线分别承载矩阵右上角和左下角的跨域流量。全双工链路两个方向各有自己的容量。

设发送、接收和有向链路的可用带宽分别为 $B_i^{\rm tx}$、$B_j^{\rm rx}$ 和 $B_e$。按实际路由和分流比例把 $M_{ij}$ 分配到各条链路，得到各自的载荷 $V_e$。任何一项尚未传完，整轮交换都无法完成，因此纯数据传输时间满足

$$
\begin{aligned}
T_{\rm tx}&=\max_i\frac{\sum_j M_{ij}}{B_i^{\rm tx}},\\
T_{\rm rx}&=\max_j\frac{\sum_i M_{ij}}{B_j^{\rm rx}},\\
T_{\rm link}&=\max_e\frac{V_e}{B_e},\\
T_{\rm data}&\ge\max(T_{\rm tx},T_{\rm rx},T_{\rm link}).
\end{aligned}
$$

将分发格式切回 BF16。端点每方向 100 GB/s、域间每方向 200 GB/s 时，均匀路由每卡收发各 9 MB，端点下界为 94.37 μs，域间下界为 62.91 μs。切到专家热点，全组仍发 36 MB，G0 却收到 1963 份，约 23 MB。接收下界增至 241.21 μs，超过域间的 83.87 μs，也超过示例分发预算 150 μs。

恢复均匀路由，把域间单向带宽降到 50 GB/s。每方向 12 MB 的上行流量至少需要 251.66 μs，瓶颈便从端点转到上行。**下界已超过预算就必然超时，下界未超时仍需检查启动、排队和调度开销。**

一次实验只检查当前的设备分组。将设备等分成两组，计算所有跨组链路在同一方向上的总带宽。遍历所有等分方式，取其中的最小值，就得到按单向带宽定义的**二分带宽**。判断特定流量能否无阻塞地通过，还要检查实际路由是否集中在少数端口。

验证估算时，端口计数器要选对。同一张 GPU 既可能参加域内归约，也可能给另一台服务器上的专家发数据。在 DGX H100/H200 [[12]](#ref-12) 上，前者经过 @fig-net-h100 中绿色的 NVSwitch，后者经过橙色的 ConnectX-7 接口。只读网卡计数器，就会漏掉域内通信。

![DGX H100/H200 的域内交换与跨节点网络-NVIDIA [[12]](#ref-12)](images/h100.png){#fig-net-h100}

把 GPU 移到另一个托盘，也未必就要经过网卡。DGX GB200 [[13]](#ref-13) 的 NVLink 交换托盘把多个计算托盘连在同一域内。@fig-net-gb200 下方的交换托盘可以承载跨托盘激活，只有走对外网络的流量才计入顶部网卡。具体接线见 [6.5 的机柜级互联](../05-NVLink/section.qmd#blackwell-gb200-与-gb300-nvl72)。

![DGX GB200 计算托盘与交换托盘的线缆连接-NVIDIA [[13]](#ref-13)](images/gb200.png){#fig-net-gb200}

工程校验时，先把每个 rank 对应到 GPU、网卡和交换机端口。在同一个归约或分发窗口内，对照发送、接收和上行计数器，再看最后到达的数据阻塞了哪个算子。若恰好还在读样本或写检查点，需核实计算和存储流量是否共用出口。只看整机平均带宽，很容易漏掉这一小段等待。

## 总结与思考

[]{#net-demand}**怎样把一次通信交给硬件设计者分析？** 对每个同步窗口，记录通信对象 $D$、触发频率 $F$、各源设备 $i$ 和目的设备 $j$ 对应的 Rank、字节矩阵 $M_{ij}$、数据就绪时刻与最晚交付时刻。两者之差给出 $T_{\max}$。再按候选路径 $P$ 统计各方向的链路流量，分别核对注入带宽、接收带宽与跨区容量。

从同一时刻计时，全组完成时间取各 Rank 完成时刻的最大值。若通信与一段独立计算同时启动，下一步需要二者都结束，那么计算结束后还要等 $\max(0,T_{\rm comm}-T_{\rm compute})$。有多段依赖时，沿实际时间线只累计阻塞下一步的等待。

开篇的四卡 FFN 用 Ring AllReduce 合并 48 MB 的部分和，每卡发送 72 MB。从 312.5 μs 的预算中扣掉 9 μs 的固定开销，就能算出所需的有效带宽约为 249 GB/s。到了 Decode，同一层的每张卡只发 18 KB，首先要查的却是单次固定开销能否低于 7.8125 μs。沿着对象、规模、频率、期限和路径这五项逐一核算，就能判断该检查哪条链路、哪个方向和哪段时间。下一节[互联物理层与链路](../02-PhysicalLayer/section.qmd)继续讨论物理信号速率如何转化为可用带宽。

1. 若 GDN 在四卡上完整复制，1 ms 的 Decode 预算下，每次归约可以用多久？还需重新测量哪部分计算时间？
2. 把视频设备分组改为 G0、G2 同域，局部窗口交换有几道时间边界需要跨域？最忙端点发送量是否变化？
3. 若目的端已缓存前一半提示词，50B 的交接量能否减半？哪些状态仍需更新？

## 参考与引用

1. []{#ref-1}**论文** Narayanan 等，[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)，SC 2021，arXiv:2104.04473
2. []{#ref-2}**论文** Zhao 等，[PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)，2023，arXiv:2304.11277
3. []{#ref-3}**开源项目** DeepSeek，[DeepEP: an efficient expert-parallel communication library](https://github.com/deepseek-ai/DeepEP)
4. []{#ref-4}**官方文档** NVIDIA，[Context Parallel Overview](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel)，Megatron Core
5. []{#ref-5}**论文** Liu、Zaharia、Abbeel，[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)，arXiv:2310.01889
6. []{#ref-6}**论文** Sheng 等，[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)，EuroSys 2025，arXiv:2409.19256
7. []{#ref-7}**论文** Zhong 等，[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)，OSDI 2024，arXiv:2401.09670
8. []{#ref-8}**论文** Zhu 等，[MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263)，2025，arXiv:2504.02263
9. []{#ref-9}**论文** Fang 等，[xDiT: an Inference Engine for Diffusion Transformers (DiTs) with Massive Parallelism](https://arxiv.org/abs/2411.01738)，2024，arXiv:2411.01738
10. []{#ref-10}**官方文档** NVIDIA，[Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，NCCL 2.32.3
11. []{#ref-11}**性能说明** NVIDIA，[Performance reported by NCCL tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
12. []{#ref-12}**官方文档** NVIDIA，[Introduction to NVIDIA DGX H100/H200 Systems](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html#dgx-h100-200-system-topology)，NVIDIA DGX H100/H200 User Guide
13. []{#ref-13}**官方文档** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html#id7)，NVIDIA DGX GB Rack Scale Systems User Guide
14. []{#ref-14}**官方文档** NVIDIA，[Attention Is All You Need!](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.15/user-guide/examples/attention/attention.html#fp8-attention)，Transformer Engine 2.15.0
15. []{#ref-15}**技术报告** DeepSeek-AI，[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)，2024，arXiv:2412.19437
