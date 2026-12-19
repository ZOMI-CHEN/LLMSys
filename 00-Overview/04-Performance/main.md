<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 0.4 大模型性能建模 (DONE)

::: {.source-credit}
By ZOMI
:::

推理服务接入更多用户后，每秒输出的 token 可能增加，用户等到首个 token 的时间却可能更长。判断这次调整有没有收益，先看每秒有多少请求能按要求完成，再查耗时主要花在计算、读写显存、设备间通信，还是请求排队。

@fig-performance-questions 将本章串成一条线。先按工作负载计算运算量、驻留容量与数据移动量，再结合硬件边界、执行依赖和排队解释性能，最后按质量与服务要求统计有效产出、能耗和成本。

![由工作量推导性能，再以有效产出评价训练、推理和 Agent 系统](images/performance-workload-to-goodput.png){#fig-performance-questions}


## 大模型计算负载建模 {#sec-performance-workload}

@fig-performance-blocks 对比了两种模型的一层 FFN。Dense 对所有 token 使用同一套权重。MoE 先按路由把 token 分给专家，各专家用自己的权重处理收到的这批 token，然后合并结果。当序列长度、路由或生成步数变化时，还要按实际执行形状估算各阶段的工作量。

![Dense 和 MoE 的 FFN 路径，以及形状、路由和生成步数对负载的影响](images/performance-load-paths.png){#fig-performance-blocks}

### 模型计算量与混合精度

FLOP 用来数浮点运算的次数，FLOP/s 衡量每秒能做多少次。MAC 指一次乘加。以下每次 MAC 按两次浮点运算计。芯片规格中的 TOPS 如果对应整数运算或特定稀疏路径，要写明数据类型及硬件条件，并用相同口径与负载匹配。

设 $X\in\mathbb R^{m\times k}$、$W\in\mathbb R^{k\times n}$。输出 $XW$ 有 $mn$ 个元素，每个元素有 $k$ 次乘加。按一次 MAC 计 2 FLOPs，矩阵乘代价见下式。训练的两次反向矩阵乘分别求 $dX=dY W^\top$ 和 $dW=X^\top dY$，二者各有 $2mkn$ FLOPs。

$$
F_{\mathrm{GEMM}}=2mnk,\qquad F_{\mathrm{train}}\approx 6N_{\mathrm{mat}}D.
$$

这里的 $N_{\mathrm{mat}}$ 是参与前向和两次反向的矩阵权重数，$D$ 是训练 token 数。Attention 的位置间计算、冻结层和局部输出按实际路径另计。Dense 与 MoE 的总参数用于容量预算，活跃参数用于估计单 token 的模型路径，实际运算次数仍要依据张量形状和路由分布计算。

把模型前向和反向所需的计算，与执行中额外做的计算分开统计。$F_{\mathrm{model}}$ 是给定工作负载下按模型路径计入的有用运算。激活重计算会再次执行某些前向项，tile 对齐、辅助转换或训练算法则可能引入额外算术。执行 FLOPs 可分解为

$$
F_{\mathrm{executed}} = F_{\mathrm{model}} + F_{\mathrm{recompute}} + F_{\mathrm{extra}}.
$$

浮点精度首先改变操作数的表示、搬运字节和可用的计算指令。使用 FP8 混合精度训练时，可以将线性层的部分前向和反向 GEMM 交给低精度计算单元，同时分别选择累加、归约、归一化、梯度保存及优化器状态的精度。本书用 FP8 混合精度作为训练性能比较的出发点。这样可以用 BF16 作高精度参照，再考察 MXFP8、NVFP4 与 MXFP4 对硬件峰值、数据流和收敛的不同影响。计算、存储、累加和通信精度可独立配置，估算 FLOP/s 时需匹配实际指令路径的峰值。具体精度配方可参见 Transformer Engine [[1]](#ref-1)。

观察量化支路与参数更新回路。前者将权重转换为 GEMM 的输入格式，后者保留供下一轮使用的主权重。

![混合精度训练的主权重、激活、计算、通信与更新路径。每条支路的精度可独立配置](images/performance-precision-paths.png){#fig-performance-precision}

### 显存容量与访存量

显存容量取决于某一时刻有哪些张量仍需保留。若第 $i$ 个张量有 $N_i$ 个元素、每元素 $b_i$ bytes，其逻辑容量是 $N_i b_i$。规划每设备容量时，需要在整条时间线上求同时存活张量之和的最大值，并加入通信缓冲、工作区及分配器余量。

逻辑访问量随执行次数变化。权重即使只驻留一份，也可能每轮都被读入计算单元。多个查询可以共享同一块缓存的物理读取。物理流量按实际通过 HBM 等边界的字节数统计，会受缓存行放大、写回和重读影响。

| 参考负载 | Backbone 权重规模 | BF16 纯权重容量 | FFN 每 token 的权重路径 |
| --- | ---: | ---: | --- |
| LLMSys-50B Dense | 约 50B | 约 101 GB | 使用每层固定权重 |
| LLMSys-500B-A40 MoE | 约 500B | 约 1003 GB | 使用共享专家及每层选中的路由专家 |

两行只计 Backbone 的理想打包容量，使用十进制 GB。完整结构见[参考大模型](../05-Models/section.qmd)，缓存布局与算例见[计算附录](labs/performance-notes.md)。

MoE 的 Batch 会改变每层至少触及一次的专家集合。设一层有 $E$ 个路由专家，每个 token 均匀选取 $k_e$ 个不同专家，token 之间独立。在 $B$ 个 token 中，给定专家一次都未被选中的概率是 $(1-k_e/E)^B$。对专家的命中指示量求和，得到

$$
\mathbb E[U_B]=E\left[1-\left(1-\frac{k_e}{E}\right)^B\right].
$$

对于 $E=256$、$k_e=16$，$B=1$ 时触及 16 个路由专家，$B=32$ 时期望触及 223.54 个，$B=128$ 时已接近全部专家。因此需要分别统计单个 token 执行了多少专家、整层要存多少权重、每步实际读到哪些专家。下方实验展示覆盖率的增长。实际覆盖率还受热点和路由相关性影响。

<iframe title="Batch 与 MoE 专家覆盖率" src="labs/performance-lab.html?view=coverage" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开专家覆盖率实验](labs/performance-lab.html?view=coverage)。改变权重位宽可比较常驻容量，改变专家总数、Top-k 和 Batch 可比较本批触及的专家数及其占比。

### 通信量与数据移动

在专家并行域中，令 $T$ 为该域本轮的 token 总数，$k_e$ 为路由 Top-k，$d$ 为隐藏宽度，$b$ 为每元素字节，$\rho$ 为远程专家分配占比。一次 Dispatch 的聚合有效载荷是 $Tk_edb\rho$。若 Combine 返回同尺寸结果，其载荷相同。以 $T=128$、$k_e=16$、$d=6144$、BF16 传输、$\rho=7/8$ 为例，单层单方向是 22,020,096 bytes，即 21 MB。两段合计 42 MB，未计索引、填充和协议开销。

这个数来自整个并行域。时间估计需要再查哪台设备发送最多、哪些链路承载了同时发生的流量，有无跨交换层转发。例如理想均衡的 8 Rank 每 Rank 平均发送 2.625 MB，但热点专家所在设备的接收量可以显著高于平均值。只有明确了聚合范围、路径和重叠条件，字节数才能转换为时延。

## 大模型系统性能建模 {#sec-performance-bounds}

给定模型的计算量和数据移动量，可以估算设备执行时间，再把通信、并行效率和串行依赖纳入端到端边界。

### 算术强度与 Roofline 模型

Roofline [[2]](#ref-2) 以一个算子在指定存储边界搬运的字节数为分母。设工作量为 $F$ FLOPs，在 HBM 边界搬运 $Q$ bytes，计算峰值为 $P$ FLOP/s，带宽为 $B_{\mathrm{HBM}}$ bytes/s。则算术强度为 $I=F/Q$，吞吐上界和时间下界分别为

$$
P_{\mathrm{attainable}}\le \min(P,B_{\mathrm{HBM}}I),\qquad
T_{\mathrm{kernel}}\ge \max\!\left(\frac{F}{P},\frac{Q}{B_{\mathrm{HBM}}}\right).
$$

当 $I<P/B_{\mathrm{HBM}}$ 时，带宽给出的上界更低。转折处 $I^*=P/B_{\mathrm{HBM}}$ 称为平衡点。算力增长快于可用带宽时，算子需要更高的数据复用才能达到新的峰值。增加片上复用、减少中间结果写回或压缩操作数，都可以提高该边界的算术强度。这就是 Memory Wall 在该负载中的表现。平衡点左侧称为访存受限（Memory-bound），右侧称为算力受限（Compute-bound）。

存储层次改变时，每层的 $Q_i$ 也要重新计算。考虑 HBM、片上缓存及跨Host接口时，可以写出 $\max(F/P,\max_i Q_i/B_i)$ 作为理想时间的共同下界。一个 tile 可能只从 HBM 读取一次，却在片上缓存和寄存器之间被多次分发。访问路径串行、核函数启动、低占用率与争用都会使实际时间超过这个下界。Nsight Compute 的分层 Roofline [[3]](#ref-3) 给出了把不同硬件层次的流量统计映射到各自上界的方法。

[]{#sec-performance-ffn-intensity} 下方 Roofline 实验使用 $K=N=6144$ 投影，固定激活和输出为 2 字节，比较 BF16、FP8、4-bit 权重。统一假设峰值 1 PFLOP/s、HBM 2 TB/s，以观察权重字节数的影响。这里的 4-bit 档仅改变权重存储，实验界面以 INT4 表示。若使用 FP4 计算路径，还需独立选择设备支持的峰值并计入缩放与转换。Batch 由 1 增至 32、512 时，权重复用将工作点向右推。小批量三组都受带宽限制，大批量的 FP8 与 4-bit 权重工作点进入峰值算力限定区。

小 Batch Decode 中，权重搬运可能占掉单步的大部分时间。若片上复用减少了 HBM 流量，应以计数器测到的字节数重新计算工作点。

<iframe title="混合精度 Roofline仿真" src="labs/performance-lab.html?view=roofline" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开 Roofline 仿真](labs/performance-lab.html?view=roofline)

### 通信开销与端到端执行时间 {#sec-performance-network}

单次传输 $n$ bytes 可以先用 $\alpha+n\beta$ 拟合，$\alpha$ 为固定启动延迟，$\beta=1/B_{\mathrm{link}}$ 为每字节传输时间。小消息的改进空间通常在启动和轮数，大消息则主要受有效带宽、拓扑割带宽或最忙端口约束。通信模型写作 $T_{\mathrm{comm}}=\alpha+\beta V$，其中 $V$ 沿用所测路径的通信字节口径。

把算子、传输、同步和Host调度写成带时长的有向无环图。若节点 $v$ 历时 $t_v$，$C(v)$ 为最早完成时间，则 $C(v)=t_v+\max_{u\in{\mathrm{pred}}(v)}C(u)$。根节点的前驱完成时间取零。独立资源上的分支可以并行，只有在汇合处等待较慢的分支。共享同一设备或链路的操作还需加入实际排队或资源互斥依赖。$\max(T_{\mathrm{comp}},T_{\mathrm{comm}})$ 对应完全重叠的理想情况，无法重叠的部分应沿实际关键路径累加。

$$
T_{\mathrm{critical}}=\max_{p\in\mathcal P}\sum_{i\in p} t_i.
$$

@fig-performance-execution 使用同一对操作比较两种执行顺序。计算耗时 8 ms，通信耗时 5 ms，串行总耗时 13 ms。如果数据就绪后可以在第 5 ms 启动通信，计算和通信就会重叠 3 ms。计算在第 8 ms 结束，通信在第 10 ms 结束，因此汇合要等到第 10 ms。若通信必须等全部计算结束，或两者争用同一资源，应按实际依赖和阶段耗时重算。MoE 汇合也遵循这条规则。热点 Rank 晚到时，其他 Rank 的同步等待要与实际传输时间分开计算。

![同一对计算和通信操作从串行的 13 ms 缩短至重叠执行的 10 ms，隐藏 3 ms 通信时间](images/performance-execution-timeline.png){#fig-performance-execution}

Amdahl 定律 [[4]](#ref-6) 给出固定负载下优化某个串行时间分量的直觉。若该分量原占端到端时间 $f$，提速 $s$ 倍，其余耗时固定，则总加速比为 $1/(1-f+f/s)$。例如 GEMM 占关键路径 60%，单独加速 2 倍，端到端约为 $1.43\times$。当通信或其他阶段变成新关键路径时，需要重算 $f$ 或直接更新执行图。

在线服务还要记录 GPU 之前的排队。Little 定律 [[5]](#ref-7) 给出稳态平均在途数 $\bar L=\lambda\bar W$，其中 $\lambda$ 为同一统计边界的长期吞吐率，$\bar W$ 为平均停留时间。若平均吞吐为 20 请求/s，每个请求从进入队列到完成平均停留 0.5 s，平均约有 10 个请求在途。队列内的在途数需要使用纯等待时间，整条服务路径则包含执行时间。这条关系给出平均量的约束，尾延迟还取决于到达的突发性、服务时间分布和调度策略。

## 训练与后训练性能指标 {#sec-performance-training}

训练吞吐要结合有效的模型计算和实际工作量来看。后训练还要计入轨迹生成、反馈和策略更新占用的时间。

### 训练吞吐、MFU 与扩展效率

这里把一次 optimizer 更新算作一个训练 step。若一次更新处理 $D_{\mathrm{step}}$ 个训练 token，耗时 $T_{\mathrm{step}}$，全局吞吐为 $D_{\mathrm{step}}/T_{\mathrm{step}}$。需要交代有效输入 token、填充 token 和有监督的 token 各自的口径。把吞吐除以设备数可以得到每设备归一化吞吐，单个 Rank 的工作份额还受并行方式影响。

**模型 FLOPs 利用率（MFU，Model FLOPs Utilization）**衡量设备理论算力中有多少转化为模型训练所需的运算。**硬件 FLOPs 利用率（HFU，Hardware FLOPs Utilization）**把重计算等额外执行的运算也记入分子。两者使用同一计时和峰值口径。PaLM 的效率分析采用了这一区分。[[6]](#ref-8)

设每步模型口径的有效计算量为 $F_{\mathrm{model}}$，含重计算和其他额外操作的执行 FLOPs 为 $F_{\mathrm{executed}}$，设备匹配精度的合计理论峰值为 $P_{\mathrm{fleet}}$，则在统一计数口径下，

$$
{\mathrm{MFU}}=\frac{F_{\mathrm{model}}}{T_{\mathrm{step}}P_{\mathrm{fleet}}},\qquad
{\mathrm{HFU}}=\frac{F_{\mathrm{executed}}}{T_{\mathrm{step}}P_{\mathrm{fleet}}}.
$$

HFU 的额外计算可包括执行的激活重计算，需明示统计范围。若存在多种峰值口径，可规定一个参考精度报告归一化 MFU，并另报告混合路径的时间预算。GPU Busy 表示采样窗中设备执行活动的时间占比。一个长期活跃的访存 kernel 仍可能具有低 MFU。若重计算释放的内存用于增大 microbatch，某些 GEMM 可能效率更高，也可能增加每步工作量，需同时报告吞吐、MFU 和数值对应的工作负载。

**用同一训练步比较 MFU 和 HFU。** 固定 128 卡、每卡参考峰值 2 PFLOP/s、每步 4,194,304 个有效 token。@fig-performance-training 沿用原算例的设定值。两组步时分别为 8.93 s 和 9.80 s，模型计算量均约为 1.2574 EFLOPs/步，重计算额外执行约 20% 的 FLOPs。

同一全局 Batch 下，MFU 从 55.0% 降至 50.1%，HFU 从 55.0% 升至 60.1%，训练吞吐下降约 8.9%。重计算释放的显存可能让更大的 microbatch 成为可能，此时需要重新测量步时和吞吐。

![基线与开启重计算时的 MFU 和 HFU，柱高按各自步时归一化。数值来自教学估算](images/performance-training-evidence.png){#fig-performance-training}

固定全局工作量，$p_0$ 个设备的步时为 $T(p_0)$，扩容到 $p$ 个设备后的强扩展效率是

$$
\eta_{\mathrm{strong}}(p;p_0)=\frac{T(p_0)/T(p)}{p/p_0}.
$$

Megatron-LM 论文表 8 提供了一组实测对照。同一 1.2B 模型固定 Batch 8，V100 从 1 卡增至 8 卡，步时加速为 2.98 倍，约为理想线性的 37%。扩展报告还要写明基准、并行方式和全局 Batch。[[11]](#ref-19)

长作业还需定义观测窗口。稳态训练步的活跃时间可以占作业墙钟时间的一部分，余下时间来自输入等待、保存、评估或故障恢复。把回滚后重做的 step 从净进度中扣除，可用最终持久化的有效 token 数除以作业墙钟时间，得到集群有效吞吐。比较集群时同时列出稳态吞吐、墙钟吞吐与回滚损失，能区分算子慢和有效训练时间少这两类问题。

定位训练长尾时，同时报告稳态有效 token/s、P50/P95 步时和作业期净 token/s。全局 token 数按不同数据副本实际处理的有效位置计数，同一位置在 TP 或 PP 内的重复观测只算一次。对慢步按 Rank 记录处理的序列长度、有效 token、专家接收量和各阶段完成时刻。若部分 Rank 先结束计算、随后在集合通信中等待，先查数据分片、专家偏斜或慢设备。若所有 Rank 在相近时刻一起等待，再检查输入流水线、链路、Checkpoint 或同步。流水线空泡可按所测阶段因依赖而空闲的时间占比报告，并用执行轨迹确认空档是否在关键路径上。

### Time-to-Quality 与后训练效率

MLPerf Training [[7]](#ref-9) 将达到规定质量门槛用作训练计时的停止条件。设验证指标第一次满足预定阈值时已处理 $D_q$ 个 token，平均有效吞吐为 $R$。在把训练阶段之外的固定开销另计的近似下，$T_q\simeq D_q/R+T_{\mathrm{fixed}}$。真实实验应固定数据、评估频率、停止规则和模型质量指标，报告门槛是否达到，必要时对多个随机种子估计方差。

用 FP8 训练基准 1T token、100,000 token/s，则训练部分约需 115.74 天。假设某 FP4 混合配方实现端到端训练吞吐 $1.6\times$，为了达到同一门槛需要额外比例 $\delta$ 的 token。保持固定开销相同，有

$$
\frac{T_{q,\mathrm{FP4}}-T_{\mathrm{fixed}}}{T_{q,\mathrm{FP8}}-T_{\mathrm{fixed}}}
=\frac{1+\delta}{1.6}.
$$

额外 token 增加 60% 时，训练时间持平。实际收敛需用同一质量门槛验证。

在在线强化学习的一轮中，生成器从当前策略采样轨迹，环境或奖励模块给出反馈，训练端再消费轨迹并更新策略。同步模式下，采样、奖励、更新和权重发布中有依赖的阶段排在同一条时间线上。对于同一 prompt 的 8 条 rollout，即使大多数回复很短，最慢的工具调用或最长的生成也可能拖延整组。记录每轮生成 token/s 的同时，还需记录每秒完成轨迹数、奖励完成率、每轮训练实际消费的样本数和各阶段等待。

![后训练的轨迹生成、环境、奖励、策略更新与权重同步。端到端训练用 Time-to-Quality 衡量](images/performance-rl-pipeline.png){#fig-performance-rl}

**有效轨迹吞吐。** 生成数、有效数与实际进入更新的轨迹数需要独立统计。若有效筛选发生在奖励模型前，有效候选到达率为 $R_g p_{\mathrm{valid}}$，令奖励、更新的容量为 $R_r,R_t$，长期实际消费率不会高于 $\min(R_g p_{\mathrm{valid}},R_r,R_t)$，还可能受版本过滤和上游空转影响。以原算例的速率为例，每秒生成 1000 条轨迹，预筛后剩 800 条，训练端每秒消费 600 条，扩大 Rollout 无法增加该配置的训练消费量。沿同一轨迹 ID 记录生成和消费时的策略版本，可以定位积压是否伴随策略滞后。

Agentic RL 还应按池记录在途任务、最老待消费轨迹的年龄、生成到消费的策略版本差分布和按原因丢弃的比例。Rollout 已交出轨迹但工具或环境迟迟未返回时，看环境调用尾延迟和占用的 worker 时间。生成端产出增加、训练消费持平时，看奖励、过滤和更新各阶段的队列是否增长。用同一质量门槛下的达标时间和总资源消耗判断整条流水线是否提速。

## 推理与生成性能指标 {#sec-performance-serving}

推理同时受到首 token 延迟、生成速率和尾延迟约束。只有满足服务要求的请求才计入有效吞吐。

### 推理时延与吞吐

设请求到达客户端计时边界为 $a$，输出 $m$ 个 token 的时间戳为 $u_1,\dots,u_m$。**首 token 时延（TTFT，Time to First Token）**是从发出请求到收到第一个 token 的时间。**相邻 token 时延（ITL，Inter-Token Latency）**是两个相邻输出的间隔。**每输出 token 时间（TPOT，Time per Output Token）**在单个请求内平均首 token 后的间隔。TTFT 衡量开始响应的速度，ITL 暴露流式停顿，TPOT 衡量首 token 后的平均输出节奏。下式与 AIPerf [[8]](#ref-13) 对首 token、Decode Duration 和流式间隔的区分相对应。若传输按 chunk 聚合，需保留 chunk 时间戳及 token 数，按客户端真实可见粒度报告。

$$
\mathrm{TTFT}=u_1-a,\qquad\mathrm{ITL}_j=u_j-u_{j-1},\qquad\mathrm{TPOT}=\frac{u_m-u_1}{m-1},\qquad T_{\mathrm{E2E}}=c-a.
$$

把这些指标标到同一条时间线上，可以看到 TTFT 包含入口排队和首 token 的执行时间，ITL 则只跨越相邻两个输出。其中 $c$ 为完成时刻。若协议结束事件另有延迟，应计入端到端时延。

![一次流式请求的 TTFT、TPOT、ITL 与端到端时延。图示中末 token 到达即完成请求](images/performance-request-metrics.png){#fig-performance-request}

对单 token 响应只报告 TTFT 和完成时延等可定义量。每请求 TPOT 的 P99 与把所有 ITL 展开后的 P99 使用不同样本权重，后者会让长输出贡献更多样本。P50、P95 与 P99 分别是第 50、95、99 百分位，报告时还应交代样本数、取样方法、失败或超时请求的处理。若只统计已成功完成请求的延迟，需要在同一份报告里给出失败率和超时率。

Prefill 通常能并行处理多个输入位置，但长上下文会让 Attention 计算更多位置对，也要读写更多数据。小 Batch Decode 则常把大量时间花在权重和历史状态读取上。假定每轮向 $B$ 个活跃序列各发一个 token，轮时为 $\Delta$，则该轮服务吞吐是 $B/\Delta$，每个持续生成的请求输出速率为 $1/\Delta$。Batch 增加后，前者可以上升且后者下降。新请求提前加入共享 Prefill 时，现有请求的 ITL 还会因调度干扰进一步拉长。 输出吞吐按同一窗口内的输出 token 数除以墙钟时长计算。

压测报告应拆开三种速率。**逻辑输入吞吐**按窗口内纳入统计的输入 token 数除以墙钟时间，**Prefill 新算吞吐**只数这段时间实际执行 Prefill 的新位置，**Decode 输出吞吐**按 Decode 阶段确认产出的 token 数计。报告端到端输出吞吐时，再计入 Prefill 产出的首 token（若实现如此），并注明是用户收到的 token 还是服务端已提交的 token。速率应区分每用户、每卡和服务总量。Prefill 与 Decode 同池时，这些速率可能覆盖重叠的执行时间。判断瓶颈应联合观察各阶段排队、设备活动、HBM 流量及 TTFT、TPOT。比较 Batch 策略时，固定请求到达和长度分布，记录每轮新算 token、活跃序列数、轮时与被抢占的请求，再检查增加的吞吐是否伴随尾延迟或 Goodput 退化。推理引擎暴露的输入、生成、缓存与等待数据可作为采集起点。[[13]](#ref-21)

### Goodput 与服务容量 {#sec-performance-goodput}

服务等级目标（SLO，Service Level Objective）给出可接受的时限或达标率。DistServe [[9]](#ref-14) 将 TTFT 和 TPOT 的约束共同用于评估部署。Goodput 是单位时间内完成且满足这些约束的有效请求数。在本节的有限请求队列中，逐个判断请求是否满足 $\tau_{\mathrm{first}}$ 和 $\tau_{\mathrm{token}}$。请求 Goodput 定义为

$$
G_{\mathrm{req}}=\frac{\sum_i \mathbf{1}[\mathrm{completed}_i
                  \land \mathrm{TTFT}_i\le\tau_{\mathrm{first}}
                  \land \mathrm{TPOT}_i\le\tau_{\mathrm{token}}]}{T_{\mathrm{win}}} .
$$

对包含单 token 请求的工作负载，需约定其 TPOT 条件是否豁免。另一个容量指标是保持规定达成率（例如 99%）时的最大可承受请求到达率，适合做资源配置。这与某个具体负载点的达标请求/s可以并列。实际测试还要固定长度混合和随机种子，注明是开放到达、固定并发还是离线吞吐。MLPerf Inference [[10]](#ref-15) 的 Server 和 Offline 场景就采用不同的负载发生方式。

达成率以测试请求总数作分母，失败、拒绝和超时按未达标统计。活跃槽位填满后，新到的请求先在入口等待。负载越接近服务容量，突发到达越容易造成积压和高尾延迟。

**缓存命中与数据并行负载。** 前缀 KV 命中应写清统计单位。按输入 token 统计时，复用率为复用前缀 token 数除以纳入统计的输入 token 数，并区分本卡、Host和远端命中。用同一请求轨迹比较会话粘性、缓存感知路由与淘汰策略，同时记录新算 Prefill token、淘汰或抢占次数、KV 搬运时间及 P99 TTFT。一个远端命中只有在取回 KV 的开销低于省下的计算且排队可接受时才有端到端收益。数据并行负载均衡（DPLB，Data Parallel Load Balancing）决定新请求交给哪一个 DP Rank。即便两边请求数相等，长且未命中的 Prompt 与短且已命中的 Prompt 也会产生不同负载。应按 Rank 记录排队请求、剩余 Prefill 工作量、在途 Decode 序列和 KV 占用。[[13]](#ref-21)

**专家负载与迁移收益。** 专家并行负载均衡（EPLB，Expert Parallel Load Balancing）调整专家到 Rank 的放置或为热点专家增加副本。按同一层、同一步记录每专家接收的 token、每 EP Rank 的有效计算、Dispatch/Combine 字节和汇合等待。对同类负载可报告最忙 Rank 与平均 Rank 的比值，并观察该比值的时间分布，避免短时热点淹没在长窗平均值里。对照重排前后同一轨迹，检查最慢 Rank 的耗时和 Goodput，再计入迁移字节、暂停时间以及冗余专家挤占的 KV 空间。[[14]](#ref-22)

**还可以接多少请求。** 对固定的输入、输出长度和缓存冷热分布，逐档增加到达率，直到某个资源池的队列持续增长，或达成率低于服务目标。以满足目标的最高实测到达率减去当前到达率，给出该负载下的接入余量。分池部署时，分别观察 Prefill 池的未算 token、Decode 池的活跃序列与 KV 压力，以及跨池传输等待。以各池换算为同一请求分布后的持续服务能力做初筛，再用端到端 P99 和达成率确认哪个池先耗尽余量。

仿真使用固定种子的 240 个开放到达请求。请求间隔来自指数分布，提示长度在 256、512、1024、2048 中均匀取样，输出长度从 8、16、24、32 中取样。单设备有有限活跃槽位，按到达顺序在轮次边界接入。一轮中先处理新请求的 Prefill 并发出首 token，再推进在场的老请求各一个 token。新请求合计输入 $s$ 个 token 时，Prefill 时间为 $3+s/125$ ms。若有 $b$ 条老序列继续生成，Decode 时间为 $6+0.75b$ ms。两项在本轮串行，各自为空时跳过。结果用从零时刻至排空队列的墙钟时间计算，包含初始空闲和尾部排空。这是校验调度因果的教学服务模型，阶段时延系数独立于参考模型的硬件部署。

目标到达率从 24 增至 32 请求/s 时，输出速率由 482.2 增至 587.4 token/s（+21.8%），Goodput 由 23.99 降至 14.25 请求/s（下降 40.6%）。同一轨迹上的达成率从 100% 降至 48.75%，P99 TTFT 由约 125 ms 升至 775 ms。更多请求填满了设备，槽位之外也积起了等待。增加槽位后，入口等待有机会缩短，已在场的请求也可能分到更慢的生成节奏。第六节继续用这组结果验证这一判断。

<iframe title="推理服务与 Goodput仿真" src="labs/performance-lab.html?view=serving" loading="lazy" style="width:100%;height:420px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开推理服务与 Goodput 仿真](labs/performance-lab.html?view=serving)。实验中的对照区以相同槽位数的 24 请求/s 为基准，显示所选到达率下的输出吞吐、Goodput、P99 TTFT 和达标比例。

### 推理扩展与多模态生成

Test-Time Scaling 增加推理长度、候选分支或验证计算，可能提高正确率，也会延长用户等待并增加成本。应固定问题集、判分规则和输出要求，再记录内部推理 token、可见输出 token、完整响应时延和正确率。若每题并行生成 $k$ 个候选，理想情况下，时延由最慢候选的生成时间和验证时间决定。计算量与费用则要把所有分支加在一起。比较配置时，同时看每秒有多少答案正确且按时交付，以及平均每答对一题要花多少钱。流式推理可分开报告 TTFT 与 Time to First Answer Token。若推理结果可单独观测，可沿 @fig-performance-request 区分首个生成 token 和首个答案 token。

多模态工作负载首先要定义服务单元和质量条件。视频长度翻倍可能增加时序 token，也可能改变分块、 decode 或帧率。因此应按整段视频、输出片段或一次控制更新来测，文本 token/s 无法说明这些工作完成得有多快。

服务单位取决于一次执行推进什么状态。文本自回归每步推进 token，扩散和流模型每步更新潜变量，多模态模型先完成编码与融合，世界模型则推进时空状态。

![四种生成路径的处理粒度。自回归推进 token，迭代生成更新潜变量，多模态先编码融合，时空预测推进状态](images/performance-generation-paths.png){#fig-performance-modalities}

扩散或流生成的采样步可能包含多次模型评估。NFE（Number of Function Evaluations）应明确条件分支是否分别计数。即使分支合并为一次 Batch 调用，也要报告实际评估的样本数。对音视频，实时因子（RTF，Real-Time Factor）定义为 $\mathrm{RTF}=T_{\mathrm{processing}}/T_{\mathrm{media}}$，$\mathrm{RTFx}=1/\mathrm{RTF}$。RTF 小于 1 表示全段平均处理速度超过播放速度，首块延迟和播放期间的停顿仍要分别测。对于闭环控制，长动作块可能摊薄一次模型推理的开销，同时延迟对新观测的响应，宜将动作截止期和成功率放入同一次比较。

| 生成范式 | 可报告的产出与时延 |
| --- | --- |
| 自回归文本 | TTFT、TPOT、ITL、Tokens/s、Goodput |
| Diffusion / Flow Matching | 固定质量和分辨率的样本时延、Images/s、NFE |
| 视频与流式音频 | 首个可播放片段时延、整段时延、RTF（生成耗时除以媒体时长） |
| 世界模型与 VLA | 预测步/s、动作时延、控制周期达标率、任务成功率 |

## Agent 性能、能效与成本 {#sec-performance-task}

Agent 任务的关键路径跨越模型和工具调用。把耗时、能耗和费用按成功任务归集，可以比较不同执行方案。

### 任务成功率与任务性能

一个 Agent 任务可以先调用模型生成计划，再并行启动两个工具，最后把工具结果交给模型验证。若两个工具都必须返回，汇合时要等较慢的一支。若验证失败，新增的一轮推理与工具调用会再次推迟完成时间。把一次任务实际发生的重试展开，得到从请求进入到终态的执行图。任务延迟由带等待的关键路径决定，资源消耗则应累计各分支，包括并行分支、失败尝试及重试。@fig-performance-agent 的验证回边正是这部分开销的来源。

![Agent 任务的模型调用、工具等待、分支汇合和验证重试示意](images/performance-agent-task-graph.png){#fig-performance-agent}

固定任务集、成功判定、重试策略和最长执行期限，对 $N$ 个任务分别计完成率和成功率。完成意味着到达约定的终态，成功还需通过外部判定。任务成功率按通过外部判定的任务数除以总任务数计算。令 $S_i$ 表示任务 $i$ 成功，$L_i$ 是完整任务耗时，$C_i$ 是它累计消耗的成本。对于统一截止时间 $\tau$，

$$
G_{\mathrm{task}}=\frac{\sum_i\mathbf{1}[S_i\land L_i\le\tau]}{T_{\mathrm{win}}},
\qquad C_{\mathrm{success}}=\frac{\sum_{i=1}^N C_i}{\sum_i\mathbf{1}[S_i]}.
$$

任务观测还应记录 Tokens/Task、Tool Calls/Task、Agent Steps、重试率和工具失败率。遇到任务变慢或成本上升时，可以把这些计数对回执行图，找出是哪次调用、哪个工具或哪一轮重试增加了开销。

Agent 的到达负载以任务/s 表示，下游负载还取决于每任务的平均模型调用、工具调用和重试次数。用模型调用总数除以任务数得到调用放大倍数，乘以任务到达率可估计模型服务的平均请求率。容量测试还要保留任务类别、轮数与扇出分布，因为并行工具调用会产生瞬时峰值。测量 P95/P99 任务时延时，从同一个任务 ID 还原模型、工具、沙箱和上下文恢复的时间线，把并发分支按依赖归入关键路径，把所有尝试按任务归集成本。在相同成功规则和时限下逐档提高任务到达率，观察 Task Goodput、按时成功率和每成功任务成本，再以排队和资源占用定位先饱和的服务。

教学算例将两种方案分别标记为 50B Dense 和 500B-A40 MoE。假设 Dense 的平均完整任务成本为 \$0.10、成功率 40%，MoE 为 \$0.20、成功率 90%。它们每成功任务成本分别为 \$0.250 与 \$0.222，后者低约 11.1%。此处每次提交的成本已经包含内部重试，成功率只是实验输入。

### 能效与总拥有成本

给定同一测量边界，窗口总能耗是 $E=\int_0^T P(t)\,dt$。设备 FLOP/s/W 描述给定工况的计算能效，服务层可以用 $N_{\mathrm{output}}/E$ 报告输出 token/J，用 $N_{\mathrm{success}\cap\mathrm{SLO}}/E$ 报告有效任务/J。训练中的 Energy-to-Quality 则积分到质量门槛达到的时刻。如果更快的配置提高瞬时功率，但同时缩短关键路径，最终电量可能下降。将平均功率乘以完整墙钟时间，能把空闲、等待和恢复阶段纳入核算。

![芯片、模型服务和业务任务的有效产出单位，以及能耗与成本的共同统计边界](images/performance-energy-cost.png){#fig-performance-energy}

@fig-performance-energy 中以成功任务/kWh 报告任务级能效。若已有 $N_{\mathrm{success}}/E$（任务/J），乘以 $3.6\times10^6$ 即可换算。对同一训练时窗也可累积 GPU 能耗和Host能耗，并用质量达标的同一停止点结算。

测量报告需要标明功耗的读取位置。加速卡、整机、集群 IT 和包含制冷的总能耗对应不同边界。做端到端对照时，设备功耗采样和服务计数要使用同一时间窗，并在相同的任务组成和质量要求下比较能耗。一个长时间开放的在线服务还应约定如何分摊容量保留和低谷空转。

总拥有成本（TCO）包含计算资源、网络、存储、供电与服务运维等支出，分摊到相同窗口后才能比较。某些租赁价格已含硬件和电力，按照费用边界计入一次即可。 令 $N_{\mathrm{effective}}$ 为同一边界内的有效产出数，两个单位指标可写为

$$
\eta_E=\frac{N_{\mathrm{effective}}}{E_{\mathrm{total}}},\qquad C_{\mathrm{unit}}=\frac{C_{\mathrm{total}}}{N_{\mathrm{effective}}}.
$$

例如，每百万达标 token 成本为单位达标 token 成本乘以 $10^6$。比较前将折旧、能耗与运维等支出分摊到同一时间窗。

## 大模型性能测量与诊断 {#sec-performance-diagnosis}

一份压测报告写着，增加请求后，推理服务每秒多生成了约 100 个 token。部署团队真正需要回答的是，这套系统能不能多接用户，让更多请求按时完成。为此，要先复现用户看到的延迟，再把慢请求追到系统内部。

每轮只改变要比较的设置。复测需要记下模型检查点和精度、设备与互联、引擎版本和并行配置，以及请求轨迹、质量门槛和 SLO。测前用相同规则预热，测后注明用了多长窗口、是否计入队尾排空、重复了几次。若目标是单用户交互，可以固定 Batch 1 扫描上下文长度。若目标是离线吞吐，则持续供给待处理请求，观察稳态输出。两种负载都可以用来解释在线结果，但在线容量仍需在目标到达过程和 SLO 下测量。

在线压测按计划时刻持续投放请求。发送端等待上一批请求返回再发下一批，会在服务变慢时同步降低实际到达率。尾延迟要连同失败一起读。100 个样本中，最慢 1% 只有一个观测值，少数请求就能改变 P99 附近的结果。延长测试并检查多次运行的分位数是否稳定，同时报告 P99 所用的样本数、拒绝率和超时率。

[第四节的仿真](#sec-performance-goodput)给出了加压后的吞吐与 Goodput。接着查用户到底在哪儿等。P99 TTFT 从 124.7 ms 升到 775.3 ms，P99 TPOT 仅从 29.4 ms 升到 31.8 ms。这个差异让排查先聚焦首 token 之前。具体到每个慢请求，要用其到达、获准进入活跃槽位和发出首 token 的时间，分别量出入口等待与入槽后的时间。不同阶段的 P99 可能来自不同请求，应先在同一请求上算出各阶段耗时，再看最慢的那批请求把时间花在了哪里。这个仿真的主要等待发生在入槽之前。

用请求 ID 对齐客户端记录与服务端 Execution Trace，检查等待发生在进入执行队列之前、等待活跃槽位时，还是已经开始 Prefill 或 Decode 之后。先用正常运行采集服务基线，再开 Profiler 抓一小段有代表性的负载。硬件计数器采集可能触发 Kernel 重放，剖析时的墙钟时间应单独报告 [[3]](#ref-3)。@fig-performance-nsys 的 NVTX 区间标记了约 232 μs 的 Initialize，CUDA Overhead 轨道显示模块加载，GPU 轨道所选 Kernel 只执行约 1.7 μs。定位类似空档时，从设备活动回查 CPU 提交和依赖。判断通信或搬运与计算是否重叠，可对照两条设备活动轨道的时间区间。显式 memcpy 与 Kernel 内部的 HBM 访问应分别计量。[[12]](#ref-20)

![Palace 单元测试中 Initialize 区间的 Nsight Systems 实测。来源及授权见图源说明](images/performance-nsys.png){#fig-performance-nsys}

[截图来源与 Apache 2.0 许可](images/performance-nsys-source.md)。

找到等待位置后，再用同一负载验证改动。在同一仿真中，保持目标到达率 32 请求/s。把槽位从 16 增到 32，P99 TTFT 从约 775 ms 降到 195 ms，而中位用户生成速率从 41.1 降到 28.8 token/s。Goodput 从 14.25 升至 31.14 请求/s，P99 TPOT 从 31.8 升至 49.0 ms，仍低于 70 ms 门槛。按第四节所用请求轨迹，参考 Dense 的 GQA KV 驻留估计从 1.37 增至 2.35 GB。线上复测时要读取实机的峰值显存，检查更多按时完成的请求是否值得这一容量和生成速率的开销。

跨章节常用指标及专题诊断量的口径见[全书性能指标索引](labs/performance-metrics-index.md)。

## 总结与思考

大模型系统的性能评价从计算量、存储容量、访存量和通信量出发，通过 Roofline、通信模型与关键路径分析建立理论性能边界。训练系统关注计算利用率、训练吞吐和达到目标质量的时间，推理系统关注时延、吞吐与 Goodput，多模态生成和 Agent 系统还要衡量实时性和有效任务产出。性能优化的目标是在满足模型质量和服务要求的前提下，以更低的资源、能耗和成本获得更多有效产出。

## 参考与引用

以下资料提供性能边界、训练与推理指标以及工程基准的原始定义。

1. []{#ref-1}**官方文档** NVIDIA Transformer Engine，[**Using FP8 and FP4 with Transformer Engine**](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)
1. []{#ref-2}**原始论文** Samuel Williams、Andrew Waterman、David Patterson，[**Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures**](https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf#page=2)，2009
1. []{#ref-3}**官方文档** NVIDIA，[**Nsight Compute Profiling Guide**](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline)
1. []{#ref-6}**原始论文** Gene M. Amdahl，[**Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities**](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)，AFIPS，1967
1. []{#ref-7}**原始论文** John D. C. Little，[**A Proof for the Queuing Formula: L = λW**](https://doi.org/10.1287/opre.9.3.383)，Operations Research，1961
1. []{#ref-8}**原始论文** Aakanksha Chowdhery 等，[**PaLM: Scaling Language Modeling with Pathways**](https://arxiv.org/abs/2204.02311)，2022
1. []{#ref-9}**官方基准** MLCommons，[**MLCommons MLPerf Training Benchmark**](https://mlcommons.org/benchmarks/training/)
1. []{#ref-13}**官方文档** NVIDIA AIPerf，[**AIPerf Metrics Reference**](https://docs.nvidia.com/aiperf/dev/reference/ai-perf-metrics-reference)
1. []{#ref-14}**原始论文** Yinmin Zhong 等，[**DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving**](https://arxiv.org/html/2401.09670)，OSDI 2024
1. []{#ref-15}**官方规范** MLCommons，[**MLPerf Inference Rules**](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
1. []{#ref-19}**原始论文** Mohammad Shoeybi 等，[**Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism**](https://arxiv.org/abs/1909.08053)，2019，表 8。
1. []{#ref-20}**官方教程** AWS Palace，[**GPU Profiling with NVIDIA Nsight Systems and NVTX**](https://awslabs.github.io/palace/v0.16.0/developer/tutorial_gpu_profiling/)。
1. []{#ref-21}**官方文档** vLLM，[**Production Metrics**](https://docs.vllm.ai/en/stable/usage/metrics/)。
1. []{#ref-22}**官方文档** vLLM，[**Expert Parallel Deployment**](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)。
