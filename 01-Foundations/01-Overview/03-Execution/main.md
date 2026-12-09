<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.3 大模型计算范式 (DONE)

同一个模型在预训练时反复更新参数，在推理时保留生成状态，在强化学习时一边生成轨迹一边更新策略。进入 Agent 系统后，模型调用只是任务的一步。测试、检索或用户反馈返回后，任务才有条件继续。

这四种系统可以共享计算设备、存储和互联，却必须为不同的依赖安排执行。训练等待梯度归约，Decode 等待上一轮的生成状态，强化学习等待可用轨迹，Agent 等待环境反馈。@fig-execution-overview 从这些循环和状态出发，把模型执行连接到上一节介绍的系统软件与硬件。下文沿着同一条路径，从单个计算步骤讲到集群部署。

![训练、推理、强化学习与 Agent 的执行循环及共享底座](images/execution-overview.png){#fig-execution-overview width="82%" fig-alt="训练、推理、强化学习与 Agent 的执行循环及共享底座"}

## 大模型计算抽象与数据流 {#sec-execution-abstraction}

### 从张量计算到任务计算

GPU 上的一次矩阵乘法只消费输入张量和权重。模型运行时把矩阵乘法、归一化、注意力和通信组织成前向或反向过程。模型编排再决定执行几次前向、何时采样、什么时候更新参数。到任务层，系统还要把模型调用与文件读取、工具执行和环境反馈连起来。一次工具调用引起的计算，最终仍会经由模型运行时落到这一层层依赖上。

Token 描述信息的表示和计算粒度。它可以是矩阵中的一行，可以是自回归循环新生成的一个符号，也可以是服务器调度时计入本轮批次的一个工作单元。一个 Token 的含义取决于正在讨论的是张量、模型执行，还是服务调度。

![从任务、编排、模型执行到张量计算的四个抽象层级](images/execution-levels.png){#fig-execution-levels fig-alt="从任务、编排、模型执行到张量计算的四个抽象层级"}

### 统一模型计算与执行控制

一次模型调用既可能交付结果，也可能写回下一步要读取的状态。令 $x_t$ 为输入，$\theta$ 为模型参数，$s_t$ 为调用开始时需要保留的状态，则

$$
(y_t,s_{t+1})=F_\theta(x_t,s_t).
$$

在 Decode 中，$x_t$ 可以是一枚 Token，$s_t$ 包含 KV Cache，$y_t$ 包含下一位置的 logits。在扩散采样中，模型预测和采样器共同决定下一步 Latent。训练前向还会生成反向需要的中间激活，保存到反向消费完成即可释放。这三类数据的去向不同：输出交给调用方，临时激活保留到消费者执行完毕，跨步状态则由下一次计算接续。

![模型计算中的输入、参数、历史状态及三类输出](images/execution-state.png){#fig-execution-state fig-alt="模型计算中的输入、参数、历史状态及三类输出"}

整个过程可用四个要素描述。$\mathcal G$ 是计算图和依赖，$\mathcal S$ 是需要保留的数据，$\mathcal L$ 是推进计算的循环，$\mathcal C$ 是路由、反馈和终止条件。

$$
\mathcal E=(\mathcal G,\mathcal S,\mathcal L,\mathcal C).
$$

| 粒度 | 举例 | 决定什么 |
| --- | --- | --- |
| Tensor | 矩阵、激活块、归约缓冲区 | 算子形状、读写与设备间数据量 |
| Token | 文本位置、量化后的媒体符号 | 批处理、路由和生成步 |
| Patch / Latent | 图像块、视频潜变量 | 一次并行更新的时空范围 |
| State | KV、递归状态、世界状态 | 历史如何进入下一次计算 |
| Stage | Encoder、Backbone、DiT、VAE | 模型组件之间交接的数据 |
| Task | 多轮调用、工具、分支与重试 | 调度、持久化和恢复的边界 |

### Dense 与 MoE 的计算路径

对于输入 $X\in\mathbb R^{T\times d}$，Dense FFN 对每一行使用同一组矩阵。以 SwiGLU 为例，令 $W_g,W_u\in\mathbb R^{d\times f}$，$W_d\in\mathbb R^{f\times d}$，则

$$
Y=[\operatorname{SiLU}(XW_g)\odot (XW_u)]W_d.
$$

MoE 在 FFN 前增加路由器。令 $I(x)$ 为 Token $x$ 选中的专家集合，$\alpha_i(x)$ 为对应权重，$E_i$ 为专家变换，则

$$
y=\sum_{i\in I(x)}\alpha_i(x)E_i(x).
$$

始终执行的共享专家可以单独加在上式右侧。一批 Token 到达后，系统按专家重排输入，做专家矩阵乘，再按 Token 恢复顺序并按权重聚合。若专家放在不同设备，重排就变成跨设备派发与回传。

对 $E$ 个专家做均匀且相互独立的 Token 路由，每个 Token 选择 $k$ 个不同专家，$T$ 个 Token 触及的专家数期望为 $E[1-(1-k/E)^T]$。设 $E=256,k=16$，当 $T=1$ 时只触及 16 个专家，当 $T=32$ 时已触及约 224 个。下方先用六个专家演示路由，再用 256 个专家估算批次覆盖。切换 Token 会改变高亮的派发和聚合路径，调整 Batch 大小则会移动覆盖曲线上的标记。Top-16 曲线在小批次时上升很快，随后逐渐接近 256。每个 Token 只激活少数专家，一个批次却可能需要访问大部分专家权重。与此同时，多个 Token 汇入同一个专家也能提高矩阵乘中的权重复用。专家覆盖个数只回答访问范围，最忙专家的 Token 数、实际 HBM 读取量以及跨卡派发字节分别受路由分布、权重驻留和设备放置影响。后面的 Wide-EP 与 AF 会再次遇到这三个约束。

<iframe title="批次大小与专家覆盖" src="images/execution-lab.html?view=routing" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开批次大小与专家覆盖仿真](images/execution-lab.html?view=routing)

### 数据生命周期

计算图决定数据何时产生和被读取，存活区间决定这些数据会在显存中重叠多久。如果下一次消费发生在另一台设备，还要在数据释放前完成复制或迁移。

| 数据 | 保留到什么时候 | 访问方式 | 集群中的处理 |
| --- | --- | --- | --- |
| Weight | 跨步骤或跨请求 | 重复读取，训练时更新 | 分片、复制、版本同步 |
| Activation | 单次前向或前向至反向之间 | 写入、读取、释放或重算 | 流水线传递、按层卸载 |
| Gradient | 反向至参数更新 | 生成、累积、规约 | AllReduce 或 ReduceScatter |
| Optimizer State | 跨训练迭代 | 读取、更新、保存 | 分片和 Checkpoint |
| KV Cache | 跨自回归步骤，直到请求结束或缓存淘汰 | 追加和历史读取 | 分布式驻留、共享前缀、跨池迁移 |
| Recurrent State | 跨序列步骤 | 递推写回 | 状态分片或迁移 |
| Diffusion Latent | 跨采样步骤 | 迭代读取和写回 | 时空切分、交给媒体解码器 |
| Expert Token | 路由完成到专家输出聚合 | 派发、专家计算、回传 | All-to-All 或定制 Dispatch / Combine |
| Trajectory | Rollout 生成到学习消费 | 写入、筛选、批组装 | 跨资源池传输，携带策略版本 |
| Task State | 跨模型调用、工具执行与会话 | 更新、持久化、恢复 | 故障恢复和任务迁移 |

权重与优化器状态跨越多个训练循环。一次前向的激活保留至反向消费，梯度则保留到累积、同步和更新结束。同样的记账方法也适用于生成与任务执行。Decode 跨步持有 KV Cache，Agent 则在工具等待期间持有可恢复的任务状态。时间条只描述数据何时可用，容量还取决于张量规模及同时存活的副本数。

<iframe title="训练、生成与任务状态的生命周期" src="images/execution-lab.html?view=lifetime" loading="lazy" style="width:100%;height:365px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开数据生命周期仿真](images/execution-lab.html?view=lifetime)

### 从逻辑计算图到分布式执行图

资源层级决定一次张量交换要经过哪段链路。单卡首先受算力、HBM 带宽和容量限制。多卡服务器能分摊参数和状态。超节点把高带宽互联域延伸到更多设备，适合频繁交换数据的模型内并行。跨节点网络把副本、流水线阶段和不同资源池组织起来。@fig-execution-resources 中的设备数用于说明层次与连线。

域内扩展称为 Scale-up，跨节点扩大资源规模称为 Scale-out。NVIDIA GB200 NVL72 [[1]](#ref-1) 把 72 张 GPU 放在一个 NVLink 域内，跨域通常经过 InfiniBand 或以太网等集群网络。实际拓扑配置要区分域内带宽、跨域带宽以及网络争用。

物理连接可以从交换托盘读起。NVIDIA 的 IMEX 文档 [[1]](#ref-1) 在图 1-4 中将 GB200 NVL72 表示为 18 个计算托盘接入 9 个 NVLink 交换托盘。另一种设计是 CloudMatrix384 的两级 UB 交换，论文图 5 画出了机架内和跨机架交换器。两者都提醒读者，模型 Rank 是否在同一服务器，与两者是否拥有高速直连通信域，是两个放置问题。

![数据中心内的集群分区、超节点、域内互联与跨域网络](images/execution-resources.png){#fig-execution-resources fig-alt="数据中心内的集群分区、超节点、域内互联与跨域网络"}

集群图里的高速域后来会用于放置频繁通信的 TP 和 EP。CloudMatrix384 的计算节点把加速器、CPU 与 DPU 接到不同的路径上。一次算子间数据交换走哪条路，取决于源和目的设备。下面是 Zuo 等系统论文的计算节点原图。

![CloudMatrix384 的 Ascend 910 计算节点。Zuo 等，论文图 4，CC BY 4.0 原图](images/cloudmatrix-compute-node-paper.svg){#fig-execution-paper-cloudmatrix-node fig-alt="CloudMatrix384 计算节点中的 CPU、NPU、DPU 以及节点互联接口"}

将视角移到机架，计算节点的 UB 接口进入下面的两级交换网络。训练组放在哪些节点上，决定它需要跨过几级交换。

![Zuo 等，CloudMatrix384 v3 图 5，两级 UB 交换与交换托盘，CC BY 4.0 原图](images/cloudmatrix-switch-trays-paper.svg){#fig-execution-paper-cloudmatrix-switch-trays fig-alt="CloudMatrix384 机架内和跨机架的 UB 交换结构，以及真实交换托盘的结构"}

设 $\mathcal R$ 为设备、存储和互联拓扑。模型的逻辑执行过程可映射为具体执行计划 $\mathcal X$：

$$
\mathcal X=\operatorname{Mapping}(\mathcal E,\mathcal R).
$$

逻辑图约束层的先后关系。把层段映射到不同设备后，同一副本沿流水线传递激活，不同副本在对应层段归约梯度。这样的映射保留模型计算关系，同时改变每张设备上的驻留数据、通信路径与等待时间。

![从逻辑模型图映射到模型副本、流水线阶段与设备间通信](images/execution-mapping.png){#fig-execution-mapping fig-alt="从逻辑模型图映射到模型副本、流水线阶段与设备间通信"}

## 大模型训练计算 {#sec-execution-training}

### 一次 Training Step

设输入和标签分别为 $x,y$。一次训练更新先算预测 $\hat y$ 和损失 $\ell$，再由链式法则计算梯度 $g_t$，最后交给优化器。$u_t$ 表示优化器跨步保存的内部状态。

$$
\begin{aligned}
\hat y &= F_{\theta_t}(x),&
\mathcal L&=\ell(\hat y,y),\\
g_t&=\nabla_{\theta_t}\mathcal L,&
(\theta_{t+1},u_{t+1})&=\operatorname{Optimizer}(\theta_t,u_t,g_t).
\end{aligned}
$$

对一层 $Y=XW$，令反向传入的梯度为 $G=\partial\mathcal L/\partial Y$。反向同时需要 $GW^\top$ 向前一层传递输入梯度，以及 $X^\top G$ 产生权重梯度。优化器读取归约后的梯度和自身状态，再写回新权重。第二条路径需要前向的 $X$，这正是保存或重算激活的原因。三个矩阵乘的主项各约 $2Tdf$ FLOPs，因此前向加反向的矩阵计算约为同形状前向的三倍。优化器、重计算、归约和 Attention 的序列相关开销另计。训练的 $\mathcal G$ 包含前向、反向与优化器更新，$\mathcal S$ 中的权重与优化器状态跨步存活。每次 $\mathcal L$ 结束前，$\mathcal C$ 要确认本轮需要的梯度已经就绪，才能推进到下一版参数。

![一次训练更新的损失、梯度、优化器写回和激活依赖](images/execution-training-step.png){#fig-execution-training-step fig-alt="一次训练更新的损失、梯度、优化器写回和激活依赖"}

数据并行中，假设第 $r$ 个副本用 $n_r$ 个有效 Token 计算局部平均梯度 $g_r$，全局平均梯度为 $\sum_r n_r g_r/\sum_r n_r$。当批次有效长度不齐时，直接平均各副本的局部平均值会改变权重更新。梯度累积还要确定何时触发同步。参数分片时，ReduceScatter 可直接把归约后的分片交给对应设备。

### 参数容量与激活参数

贯穿本书的参考模型 [[2]](#ref-2) 将 Backbone 和标配的 80B N-gram 表分别计量。用冻结配置计算，LLMSys-50B Dense 的 Backbone 有 50.42B 参数，LLMSys-500B-A40 MoE 有 501.38B，后者单 Token 激活约 39.34B Backbone 参数。两种模型的完整参数量分别为 130.42B 和 581.38B。N-gram 每 Token 取出 2,048 个元素，随后做融合投影，整张表的容量和实际查表工作量应分开。

![Dense 与 MoE Backbone 的总容量和单 Token 激活路径，色块示意覆盖范围](images/execution-weights.png){#fig-execution-weights fig-alt="Dense 与 MoE Backbone 的总容量和单 Token 激活路径，色块示意覆盖范围"}

容量表按每个 BF16 参数 2 字节计算。MoE 的路由专家虽然只执行其中一部分，部署时仍须为完整专家权重安排驻留位置。

| 项目 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
| --- | ---: | ---: |
| Backbone 参数 | 50.42B | 501.38B |
| 激活 Backbone 参数 | 50.42B | 39.34B |
| BF16 Backbone 理想容量 | 100.83 GB | 1,002.77 GB |
| BF16 N-gram 表理想容量 | 160 GB | 160 GB |
| BF16 完整权重理想容量 | 260.83 GB | 1,162.77 GB |

按规模名做粗略心算，若把实际参与乘法的权重近似为 50B 或 40B，每 Token 的矩阵计算约为 100 或 80 GFLOPs。准确计算需要从激活参数中扣除查表权重，按实际 logits 位置计 LM Head，另外加入 Attention、索引、递归状态和其他算子。这个例子解释了 MoE 总容量与单 Token 算术量为何可以朝不同方向变化。批次覆盖的专家数继续增加时，系统还要为新增的权重访问和跨设备路由付出代价。

<iframe title="权重精度与驻留容量" src="images/execution-lab.html?view=weights" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开权重精度与驻留容量仿真](images/execution-lab.html?view=weights)

### FP8 混合精度

FP8 训练让适合低精度的 GEMM 使用更紧凑的输入。若尺度为 $s$，将高精度张量 $X$ 量化为 $X_q=Q(X/s)$，近似还原值为 $sX_q$。以张量尺度为例，两个量化输入的矩阵乘结果乘回 $s_Xs_W$。分块尺度要按块累加各自缩放后的部分积。更新权重、维护优化器状态、梯度累加和 GEMM 输入可以各用相应格式。Transformer Engine [[3]](#ref-3) 的 FP8 说明给出了尺度管理和缩放方案。

![FP8 GEMM 的输入转换、高精度累加和优化器更新](images/execution-fp8.png){#fig-execution-fp8 fig-alt="FP8 GEMM 的输入转换、高精度累加和优化器更新"}

同一线性层的 Forward、Dgrad 与 Wgrad 所读的矩阵分别是 $(X,W)$、$(G,W^\top)$ 与 $(X^\top,G)$。块缩放格式若依赖向量方向，转置后需要得到相应方向的低精度表示，分布式派发还要决定尺度何时生成、跟随哪些数据传输。低精度专家派发可以降低载荷，却可能增加量化、尺度元数据和误差。一次 FP8 GEMM 的输入精度不足以确定梯度归约、参数 AllGather 或 Checkpoint 的数据格式。

### 万卡集群中的并行与拓扑

分布式训练可以切样本、层内矩阵、层段、上下文或专家。每一种切法都会引入不同的设备间依赖。以八卡为例，DP=8 将样本分给八个完整副本，更新前交换梯度。TP=8 将同一层的矩阵切给八卡，合并部分结果后才能继续使用输出。PP=8 将模型切成八个连续层段，前向沿阶段传激活，反向沿相反方向传梯度。进一步切分同一条长序列或分散不同专家，就分别引入 CP 和 EP。

| 方式 | 切分对象 | 新增的数据依赖 |
| --- | --- | --- |
| DP | 样本或批次 | 同步不同副本的梯度 |
| TP | 层内矩阵或特征维 | 在算子之间合并部分输出 |
| PP | 网络层与阶段 | 前向传激活，反向传激活梯度 |
| CP | 序列上下文 | 在序列分片之间交换注意力需要的数据 |
| EP | 专家权重与专家计算 | 派发和聚合 Token |
| FSDP / ZeRO | 参数、梯度和优化器状态 | 按策略分片、收集或归约 |

MegaScale [[4]](#ref-4) 在万卡训练中同时处理流水线空泡、通信、慢设备和故障恢复，实际程序的并行布局必须与网络、分片和调度一起设计。下文用 $80\times128=10{,}240$ 张加速卡做布局练习。128 卡是为算例设定的高速域大小，GB200 NVL72 则采用前文的 72 GPU NVLink 域。

下表给出两套可以数清物理坐标的并行组合。Dense 的四个 GQA KV heads 用来约束 TP，MoE 的专家数用来约束 EP。

| 并行维度 | Dense | MoE |
| --- | ---: | ---: |
| TP | 4 | 8 |
| PP | 2 | 4 |
| CP | 2 | 2 |
| DP | 640 | 160 |
| EP | — | 16，嵌在 DP 域中 |
| 物理卡数 | 10,240 | 10,240 |

Dense 例用 TP=4，四个 GQA KV heads 可均匀分片。MoE 的 EP=16 从 DP 域取设备，每个专家副本组沿这一维的复制度为 $160/16=10$，总卡数仍为 $\mathrm{TP}\times\mathrm{PP}\times\mathrm{CP}\times\mathrm{DP}$。每个 PP 阶段理论上分别分到 32 或 12 层，实际应计入首尾 Embedding 和 LM Head 的偏斜。默认预训练工作负载是 512 条长 8192 的序列，Dense 的 DP=640 无法给所有副本各放一条完整序列。这张表只示范物理映射。若沿用该映射做负载实验，应明确另设能按副本分配的批次，或改变并行布局以保留默认全局批次。MoE 的 256 个路由专家可在 16 个 EP 位置上平均分配，每位置 16 个。这些组合满足表中并行维度的整除与设备数量约束。上线还需要选定 Microbatch、框架的 TP/EP 组合与 rank 顺序，并验证峰值显存及网络负载。

![80 个 128 卡高速域构成 10,240 卡教学集群，域内色块用于示意](images/execution-training-cluster.png){#fig-execution-training-cluster fig-alt="80 个 128 卡高速域构成 10,240 卡教学集群，域内色块用于示意"}

万卡规模的物理图只回答有多少资源域。分配时还要决定哪些并行组留在域内，哪些依赖会经过域间网络。

![域内与跨域并行映射示意](images/execution-topology.png){#fig-execution-topology fig-alt="域内与跨域并行映射示意"}

在 MoE 示例中，若把同一 PP 阶段内的 $8$ 个 TP 位置、$2$ 个 CP 位置和 $16$ 个 EP 位置都视为独立物理坐标，其乘积为 256，超过 128 卡。若 PP、DP 组按连续高速域布置，可以先让每个固定 CP 位置的一组 $8\times16$ 卡占满一个域，再评估跨域 CP 通信。把所有高频通信都放进高速域，需要改变布局或并行度。@fig-execution-topology 中的域内标签表示放置方向，具体映射受卡数约束。

### 流水线、通信与故障恢复

一个全局批次可以切成 Microbatch。第一阶段完成 Microbatch 1 的前向后，把激活交给第二阶段，同时开始 Microbatch 2。反向按相反方向回传，梯度可以按就绪顺序归约，最后更新参数。只有存在可独立执行的算子、通信缓冲区可用，且计算和网络没有争用同一关键资源时，归约才能藏在计算后面。

![四阶段教学流水线的前反向依赖与可穿插的集合通信](images/execution-pipeline.png){#fig-execution-pipeline fig-alt="四阶段教学流水线的前反向依赖与可穿插的集合通信"}

MegaScale 的交错 1F1B 把一个物理阶段再划成多个虚拟阶段，让一个 Microbatch 等待前向依赖时，设备可以执行另一个 Microbatch 的前向或反向。论文图 2 中不同编号的活动交错排列，反向仍须等待本批次自己的前向激活与下游梯度。论文报告在 12,288 张 GPU 上训练 175B 模型时得到 55.2% MFU。该数字对应其优化器、通信与数据流水线等整体配置。对一个训练作业，慢设备、输入断供、专家倾斜、网络拥塞和 Checkpoint 写入都可能把等待传到其它 Rank。

若 $N$ 个设备的故障独立且服从平均间隔 $M$ 的指数模型，任一设备故障都暂停作业，则作业中断率为 $N/M$，平均中断间隔为 $M/N$。令 $C$ 为 Checkpoint 周期，$d$ 为写入造成的停顿，$r$ 为恢复耗时。在中断稀少、周期内中断位置近似均匀时，时间损失比例的一阶估算为

$$
L(C)\approx \frac{d}{C}+\frac{C/2+r}{M/N}.
$$

第一项随周期拉长而下降，第二项上升。对 $C$ 求导得近似最优值 $C^\star=\sqrt{2dM/N}$。当 $M=10$ 年、$N=10{,}240$ 时，平均间隔约 8.55 小时。若 $d=1$ 分钟，$C^\star$ 约 32 分钟。相关故障、持续写入争用和异步快照会改变这个最优点。

<iframe title="设备规模与 Checkpoint" src="images/execution-lab.html?view=failure" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开设备规模与 Checkpoint仿真](images/execution-lab.html?view=failure)

## 大模型生成与推理计算 {#sec-execution-inference}

推理的共同任务是读入条件、运行模型并产生结果。生成机制决定一次更新的对象，自适应推理决定一个请求要执行多少轮、开多少分支。系统要分别识别这两种变化。

### 自回归生成与递归状态

标准自回归生成按条件概率分解：

$$
p_\theta(y_{1:T}\mid x)=\prod_{t=1}^T p_\theta(y_t\mid x,y_{<t}).
$$

Prefill 一次处理已知的 $L$ 个上下文位置，输入形状为 $[B,L,d]$，并为每层构建历史 KV。随后标准 Decode 每序列消费一个位置，输入形状为 $[B,1,d]$，复用历史 KV 并追加新位置。对于 $H_{\rm kv}$ 个 KV heads、每头宽度 $d_h$ 的标准 GQA，单层 $K,V$ 的逻辑形状各为 $[B,L,H_{\rm kv},d_h]$。处理完 Prompt 时即可从相应 logits 采样首枚输出，下一次前向再消费它。此时 $\mathcal G$ 可以反复运行同一个前向子图，$\mathcal S$ 保存每个请求的历史，$\mathcal L$ 每次推进一个位置，$\mathcal C$ 根据 EOS、长度预算或请求取消停止。

![Prefill 构造上下文 KV，Decode 逐步写入新位置](images/execution-prefill.png){#fig-execution-prefill fig-alt="Prefill 构造上下文 KV，Decode 逐步写入新位置"}

长 Prefill 可以把权重读入后用于许多位置。小 Batch Decode 的工作被拆到许多窄步骤，同一轮还要读历史状态。哪一类受算力或带宽限制，取决于并发、序列长度、模型和设备。PagedAttention [[5]](#ref-5) 把 KV 按块管理，让连续的逻辑位置对应分散的物理块，也允许满足条件的请求共享历史块。

块表还决定哪些物理块需要随生成追加。PagedAttention 论文图 6 中，七个输入位置占两块，第二块的最后一个槽位可以容纳下一次 Decode 写入的 KV。它写满后才分配第三块。逻辑连续性保留在块表中，物理块可以来自显存中互不相邻的位置。

![Kwon 等，PagedAttention 图 6，块表和物理 KV 块，CC BY 4.0 原图](images/pagedattention-block-table-paper.svg){#fig-execution-paper-paged-block-table fig-alt="七个 Prompt Token 填入物理块 7 与 1，后续写满后分配物理块 3"}

递归结构用固定形状的状态汇总历史。以一个教学式为例，$S_t=\lambda_t S_{t-1}+k_tv_t^\top$，$y_t=q_t^\top S_t$。$k_t,q_t\in\mathbb R^{d_k}$，$v_t\in\mathbb R^{d_v}$，则 $S_t$ 有 $d_kd_v$ 个元素，跨步递推只需保存最新状态。逐步 Decode、训练中的分块并行，以及门控或纠错项的实际实现分别计量。

![完整历史 KV 与固定维度递归状态的容量趋势，纵轴分别计量](images/sequence-state-growth.svg){#fig-execution-sequence-growth fig-alt="完整历史 KV 与固定维度递归状态的容量趋势，纵轴分别计量"}

对冻结模型做一次对比。Dense 的 16 层 GQA 每 Token 按 BF16 增长 64 KiB，其余 48 层的递归及卷积缓存合计 196.5 MiB。MoE 的 48 层 DSA 保存主 KV，每 4 层复用一次索引位置，12 份索引 Key 一起计入后每 Token 增长 57 KiB。于是 MoE 在 32 Ki Token 时占 1.78125 GiB，在 1 Mi Token 时占 57 GiB。DSA 每个查询只访问选中的位置，主 KV 仍为所有历史 Token 保存表示。参考模型还定义了一个压缩 Attention 的替代案例，可用下方曲线对照容量斜率。曲线只计逻辑状态，分页、预留和副本另计。在 128 Ki Token 时，Dense 约需 8.19 GiB，基准 MoE 约需 7.125 GiB，V4-style 压缩替代约需 0.93 GiB。最后一个结果只比较缓存格式和层配置变化后的逻辑容量，未计压缩器状态。

![参考模型的逻辑状态容量随上下文增长，单条活跃序列](images/execution-default-cache.svg){#fig-execution-default-cache fig-alt="Dense 曲线含固定递归状态和线性 KV 项，基准 MoE 是较缓的线性曲线，压缩替代的斜率进一步降低"}

### 扩散、流匹配与世界模型

扩散或流匹配模型通常一次评估就更新一整块 Latent。以确定性的一步流积分说明，设 $v_\theta$ 是模型估计的向量场，$c$ 为条件：

$$
z_{k+1}=z_k+\Delta t_k\,v_\theta(z_k,t_k,c).
$$

一般采样器可以写成 $z_{k+1}=\Phi_\theta(z_k,c,t_k,\Delta t_k)$，有些方案会额外注入随机量。Flow Matching [[6]](#ref-6) 给出训练连续向量场的一类方法。DiT [[7]](#ref-7) 则用 Transformer 处理 Latent Patch。一次采样步里，各 Patch 经过模型一起更新。不同采样步之间仍有状态依赖。这里的 $\mathcal G$ 是去噪网络和采样器，$\mathcal S$ 持有 Latent 和条件，$\mathcal L$ 按采样步推进，$\mathcal C$ 由时间步、求解器与停止条件决定。

![条件编码、Latent 迭代更新与媒体解码](images/execution-diffusion.png){#fig-execution-diffusion fig-alt="条件编码、Latent 迭代更新与媒体解码"}

在单次去噪评估里，DiT 先把 Latent 切成 Patch，再让这些 Patch 经过同一组 Transformer Block。时间步和类别条件在 AdaLN-Zero 路径上调节 Block，最终把输出还原成空间排列。由此可以把一次 Block 的计算成本与采样器重复调用的次数分开。

![Peebles 与 Xie，DiT 论文图 3 左侧两个面板。潜变量分块与 AdaLN-Zero，CC BY 4.0，原图节选](images/dit-architecture-paper.png){#fig-execution-paper-dit fig-alt="DiT 把潜变量切成 Patch，时间步与类别条件经 AdaLN-Zero 调节各 Transformer Block"}

视频 Latent 的示意形状为 $[B,T',H',W',C]$，$T',H',W'$ 分别为压缩后的时空长度。以 $p_t\times p_h\times p_w$ 的 Patch 划分时，可整除条件下序列长度为 $n=T'H'W'/(p_tp_hp_w)$。将 $T'$ 翻倍会让逐位置矩阵计算约翻倍，采用全局注意力时其配对数约变为四倍。若请求同时把采样轮数从 20 增至 40，重复评估次数也会翻倍。在该假设下，两项分别达到基准的 4 倍和 8 倍。分块、因果化或稀疏注意力改变配对范围，模型质量需要另行验证。片末还可能有独立的 VAE 解码和输出编码开销。

世界模型把观测 $o_t$ 编码为 $s_t$，再根据动作 $a_t$ 预测未来状态：

$$
s_t=\operatorname{Encoder}(o_t),\qquad \hat s_{t+1}=F_\theta(s_t,a_t).
$$

单条候选动作序列的多步预测有时间依赖，多条候选轨迹可以并行。若系统用于闭环控制，拿到真实观测后需要重新校正状态。发布给控制器的动作必须在控制周期内完成，因而围绕动作候选的排队和推演深度都是执行约束。若模型用于动作搜索，动力学前向构成 $\mathcal G$，预测状态是 $\mathcal S$，$\mathcal L$ 在预测时域内推进，而 $\mathcal C$ 要同时约束候选数和控制期限。时域内的模拟轨迹会随下一次真实观测重新规划。

![动作条件世界模型从当前观测与动作预测下一状态](images/action-conditioned-world-model.svg){#fig-execution-world fig-alt="动作条件世界模型从当前观测与动作预测下一状态"}

### 多模态多阶段执行

图像、音频和文本可分别经模态编码器或 Tokenizer，再进入语言与语义 Backbone。输出可以走文本 Head，也可以把条件张量交给 DiT、音频生成器或媒体解码器。部署时要先明确每类请求实际经过的阶段，以及这些阶段能否边生成边交接。

在 vLLM-Omni 0.34.0 [[8]](#ref-8) 的架构里，Stage 拥有模型组件、执行策略和运行资源。Orchestrator 管理跨 Stage 请求关联、取消、输出顺序与路由状态。OmniConnector 传输张量、KV 或流式数据块，StageRuntime 将逻辑 Stage 展开为具体执行实例。把一条输出路径拆开部署，能让 Encoder 批处理、Backbone Decode、DiT 去噪和媒体解码分别扩缩容。中间数据的格式、生命周期和搬运成本也随之成为接口设计的一部分。

在语音输出路径上，Thinker 可以直接输出文本，也可以经连接器把中间结果交给 Talker。随后 Code2wav 把语音码转成音频。这个例子说明 Stage 之间可以交换模型产物，并让文本和音频在不同位置完成输出。

![语言、视觉和音频的编码、Backbone 与输出分支](images/execution-omni.png){#fig-execution-omni fig-alt="语言、视觉和音频的编码、Backbone 与输出分支"}

通用结构里的每个输出分支在实际系统中有自己的完成条件。以语音为例，文本可以先返回，语音码还要经过下一阶段生成和解码，因此两路输出需要可独立推进。

![vLLM-Omni 的 Thinker、Talker 与 Code2wav 数据流。vLLM-Omni v0.34.0 官方原图，Apache-2.0，未修改](images/omni-stage-dataflow-official.png){#fig-execution-omni-source width="72%" fig-alt="vLLM-Omni 的 Thinker、Talker 与 Code2wav 数据流。vLLM-Omni v0.34.0 官方原图，Apache-2.0，未修改"}

### Test-Time Scaling 与动态预算

模型可以直接生成答案，也可以串行经历计划、推理、验证和修改，或并行生成多条候选，再验证选择。设本轮任务触发 $n$ 次调用，第 $i$ 次成本为 $C_i$，资源需求是 $\sum_i C_i$。端到端响应时间由关键路径决定，候选并行时通常为最慢候选的完成时间再加汇总和验证时间。扩大推理预算的研究 [[9]](#ref-9) 说明预算分配与题目难度、搜索策略和基础模型有关。

![直接生成、串行扩展及并行候选验证](images/execution-scaling.png){#fig-execution-scaling fig-alt="直接生成、串行扩展及并行候选验证"}

延长推理序列会增加 Decode 资源占用。Best-of-N 增加可并发的请求数，树搜索增加动态依赖和队列。Verifier 可以复用同一个模型，也可以独立成池。Early Exit 会使活跃请求提前退出，Recurrent Depth 则随输入改变内部迭代次数。草稿模型与目标模型协作的推测解码也会产生阶段调度，但它以保持目标分布或输出语义的方式加速生成，其目的与增加搜索预算有所区别。集群应记录父请求、预算、前缀缓存引用和分支取消，避免把已不需要的分支继续排入执行队列。

| 生成或推理机制 | 更新粒度 | 跨步状态 | 推进与终止 | 典型集群组织 |
| --- | --- | --- | --- | --- |
| 自回归 | Token | KV Cache | Decode，EOS 或长度预算 | PD 资源池、缓存感知路由 |
| 递归 | State / Token | 递归与卷积状态 | 状态推进，直到序列结束 | 状态切分、迁移与混合缓存 |
| Diffusion / Flow | Latent | 图像或视频 Latent | 采样器推进，预算耗尽 | DiT 资源池、时间或空间切分 |
| 世界模型 | 观测、动作、状态 | 世界状态 | 动作条件预测，达到预测跨度 | 交互推理、控制周期约束 |
| 多阶段 | Stage | 中间特征或 Latent | 依赖满足后运行下一组件 | EPD、媒体流水线 |
| 自适应推理 | Token、候选、分支 | 上下文与验证状态 | 搜索或修改，预算或验证终止 | 动态配额、验证池 |

### 超节点与 Wide-EP

普通专家并行将专家分布到多个设备。Wide-EP 进一步扩大参与的高速互联域，让多个输入分片把 Token 发往更广的一组专家设备。专家处理完再把结果送回 Token 所在位置。设备越多，每卡可以少放一些专家权重，但每个 Token 的派发仍要付出带宽与启动成本。热门专家的排队、跨域转发和未充分占满的专家 GEMM 仍可能限制吞吐。

![高速域内多批 Token 进入不同专家设备，专家输出回到原位置](images/execution-wide.png){#fig-execution-wide fig-alt="高速域内多批 Token 进入不同专家设备，专家输出回到原位置"}

例如，LLMSys-500B-A40 的近似 FP8 Backbone 容量为 501.38 GB，N-gram 表按 FP8 另计 80 GB。把 256 个路由专家均摊到 16 个逻辑位置，每个位置分得 16 个专家。公共层、共享专家、缓存和副本仍需独立核算。vLLM 的 Blackwell Wide-EP 实测 [[10]](#ref-10) 使用 DeepSeek 系列模型和 2K 输入、2K 输出负载。GB200 配置用四个双卡 Prefill 实例和一个八卡 Decode 实例，分别结合 DP 与 EP。工程报告给出的阶段吞吐为每 GPU 秒约 26.2K 个 Prefill Token 和 10.1K 个 Decode Token，分别以各阶段 GPU 和 Token 计数。它与精度、批处理和部署共同相关，不能替换下文教学模型中的速率假设。

### PD、AF 与多阶段解耦

Prefill 能在处理多个已知位置时复用权重，小批量 Decode 则频繁访问权重和历史状态。将两者同置时，长 Prompt 可争用 Decode 所需的算力与带宽。PD 分离让两阶段独立配置设备、并行方式和实例数，Prefill 完成后把 KV 或递归状态、请求位置和元数据交给 Decode。隔离资源的代价，是把原先本地的状态读取变成跨池交接。以 32 Ki Token 的参考 MoE 为例，完整 BF16 主 KV 与索引 Cache 的逻辑载荷合计 1.78125 GiB。若假设整个请求用一条有效 100 GB/s 的路径传递、全部缓存都要搬且不能重叠，单纯搬运约需 19.1 ms。复制、缓存命中、并行路径和布局转换会改变实际流量。DistServe [[11]](#ref-11) 还分别对首 Token 时延和输出 Token 间隔设置约束，并根据集群带宽安排跨阶段传输。

DistServe 的运行时把这次交接做成拉取。Prefill 完成后先保留 KV，等 Decode 端有容量时再由它取走。中央控制器分派请求，两边的实例可以按各自的队列推进。论文原图把请求调度、执行实例与 KV 路径画在同一个部署图中。

![DistServe 的运行时架构。Zhong 等，论文图 6，CC BY-SA 4.0 原图](images/distserve-runtime-paper.svg){#fig-execution-pd fig-alt="DistServe 中的中央控制器、Prefill 与 Decode 实例，以及实例之间的 KV Cache 传输路径"}

AF 分离发生在 Transformer 层内。Attention 池通常保存 KV，FFN 或专家池保存相应权重。前向流程跨池发送激活，专家计算后再送回 Attention 端以合并输出或进入下层。若路由和合并在 Attention 侧执行，$T$ 个 Token、每个选择 $k$ 个专家、隐藏维度 $d$、每元素 $b$ 字节时，全部路由条目的派发逻辑载荷约为 $Tkdb$，回传同阶。$T=128,k=16,d=6144,b=2$ 时单向为 24 MiB。先向 FFN 侧发送一份原始隐藏状态再在其中派发，跨池边界的载荷可能降为 $Tdb$，专家子网的流量另计。PD 通常为请求转移一次状态，AF 则每经过一个解耦层就要派发并回传，链路启动时间也会反复进入逐 Token 的关键路径。

![同置 Attention / FFN 与分离部署的层内激活路径](images/execution-af.png){#fig-execution-af fig-alt="同置 Attention / FFN 与分离部署的层内激活路径"}

vLLM AFD 插件的配置和连接器约束 [[12]](#ref-12) 说明，Attention 端的路由位置、FFN 侧的 TP 支持和同步方式都随连接器而变。CloudMatrix384 的系统报告 [[13]](#ref-13) 也展示了高带宽互联对 Attention 和专家解耦的作用。对照两类边界，PD 通常按请求交接生成状态，AF 通常按层和活跃批次反复交换激活。AE 是 MoE 场景里关注 Attention 与专家边界的一种表达。EPD 把 Encoder 的模态特征也列为独立交接，媒体生成还可解耦 DiT 与 VAE。

![EPD、AF、Wide-EP 与媒体生成阶段可以组合部署](images/execution-epd.png){#fig-execution-epd fig-alt="EPD、AF、Wide-EP 与媒体生成阶段可以组合部署"}

模型与工作负载决定哪些上下游模块适合分别部署。设计接口时应同时核对交换的数据和触发频次。按请求交接一次大缓存，与按层交接数百次激活，需要截然不同的链路预算。

| 边界 | 传输对象 | 典型触发时刻 |
| --- | --- | --- |
| Encoder → Prefill | 图像或音频特征 | 输入编码完成 |
| Prefill → Decode | KV、递归状态、请求元数据 | 请求进入逐步生成 |
| Attention ↔ FFN / Expert | 隐藏激活、专家输出 | 每个采用解耦的层 |
| Wide-EP 专家派发与聚合 | 路由后的 Token 与专家输出 | 每层专家计算前后 |
| DiT → VAE | 最终 Latent | 采样完成或产生可解码块 |
| 模型 ↔ 工具 | Action、Observation | 任务选择行动或收到反馈 |

CloudMatrix384 [[13]](#ref-13) 将 Prefill、Decode 和缓存访问组织为 PDC。读取 KV 的计算节点共享 UB 后端的缓存池，Decode 中又利用分批重叠 Attention 和 MoE 路径。共享缓存解决的是哪些节点能访问状态，微批重叠解决的是激活派发能否藏在另一批计算之后。

![Zuo 等，CloudMatrix384 v3 图 9，PDC 服务架构，CC BY 4.0 原图](images/cloudmatrix-serving-paper.png){#fig-execution-paper-cloudmatrix-serving fig-alt="Prefill 与 Decode 角色通过 UB 连接共享缓存池，前端请求由路由器分发"}

作者将 KV 上下文固定为 4,096 Token，在批次 96 的对照中，微批流水线通过重叠两批工作减少了约 10% 的层时延。单独看 Gating、Dispatch 或 MoE 计算，它们甚至可能因为计算资源重新分配而变慢。缩短的是重叠之后的关键路径，这也是下一小节检查逐 Token 时延时需要单列通信依赖的原因。

![Zuo 等，CloudMatrix384 v3 图 20(b)，有无微批流水线的 Decode 层时延，CC BY 4.0 原图](images/cloudmatrix-decode-latency-paper.svg){#fig-execution-paper-cloudmatrix-decode-latency fig-alt="对照显示重叠两个微批后总体层时延缩短，部分单算子时延上升" width="85%"}

### 千卡推理资源配比

假想集群由八个 128 卡高速域组成。一域做 Prefill，另七域做 Decode，每个 Decode 域内配置 32 张 Attention 卡和 96 张 FFN 卡。共计 Prefill 128、Attention 224、FFN 672 张卡。该布局说明 PD 与域内 AF、Wide-EP 可以组合，还需要检查专家放置、KV 容量、链路和请求时延才能用于部署。

设 $n_P,n_A,n_F$ 为三个角色的设备数，$u_P,u_A,u_F$ 是在给定负载下每卡的等效服务速率，单位为 Token/s。每个请求输入 $I$ Token、输出 $O$ Token，则阶段服务容量的一阶上限为

$$
Q=\min\left\{\frac{n_Pu_P}{I},\frac{n_Au_A}{O},\frac{n_Fu_F}{O}\right\}.
$$

取 $(u_P,u_A,u_F)=(2000,1600,600)$，$I=4096,O=512$ 时，三个上限分别为 62.5、700、787.5 请求/s，Prefill 最紧。保持设备数不变，$O$ 上升为 8192 时，三个上限变为 62.5、43.75、49.22 请求/s，瓶颈移动到 Attention。实验上方的八个超节点与正文使用同一配比。调整 Prefill 域数会改变各域的角色，调整 Attention 卡数则会重新着色 Decode 域内的 32 个卡组。默认曲线在输出长度约 5,734 Token 时发生瓶颈切换，即 $224\times1600/O$ 降到 62.5 请求/s。这个交点只由阶段服务能力决定。能否采用同一配比，还要过三项检查。

- **缓存容量。** 一个 Decode 域若同时维护 128 个达到 32 Ki Token 的请求，BF16 主 KV 与索引缓存合计 228 GiB。均匀分给 32 张 Attention 卡时，平均每卡约 7.125 GiB。部署还需给权重、增量缓存、分页和碎片留出余量，并核对分片导致的副本。
- **互联与逐 Token 时延。** 如果 48 层都跨池派发并回收，而且每层双向共 48 MiB，128 个 Token 的一轮就有 2.25 GiB 逻辑载荷。若全走同一条串行等效路径，并在 20 ms 内完成，即便把整轮预算都留给链路也至少需要约 121 GB/s。端到端还要计入算子、同步和排队，真实链路流量则受路由位置和本地命中影响。
- **专家负载。** 要看最忙专家能否在本轮预算内完成，以及它所在设备是否与其他专家争用带宽。批次触及不少专家时，负载仍可能集中到少数专家上。

这三项用来筛掉不可行的布局。完整的时延和 SLO 评估留给 1.4 与第 15 章。

<iframe title="千卡推理资源配比" src="images/execution-lab.html?view=serving" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开千卡推理资源配比仿真](images/execution-lab.html?view=serving)

## 训练与推理融合计算 {#sec-execution-rl}

### Rollout、Reward 与 Policy Update

预训练读取准备好的训练样本。强化学习和部分在线蒸馏的样本在运行中生成。设第 $v$ 版策略为 $\pi_{\theta_v}$，提示或任务集合为 $\mathcal P$，则一次理想的同步更新可以写作

$$
\begin{aligned}
\mathcal D_v&=\operatorname{Rollout}(\pi_{\theta_v},\mathcal P),\\
\mathcal R_v&=\operatorname{Reward}(\mathcal D_v),\\
\theta_{v+1}&=\operatorname{Update}(\theta_v,\mathcal D_v,\mathcal R_v).
\end{aligned}
$$

Rollout 引擎运行策略并保留 Token、行为策略概率及轨迹元数据。Reward 可以来自模型评分、规则、程序验证或环境。参考模型和 Critic 是否参与，以及如何计算优势，由算法决定。训练端组装批次并执行前反向。更新后的策略要经过转格式、传输和加载，新的 Rollout 才会采用它。

两条跨池路径的方向相反。轨迹、奖励和采样信息从生成池去训练池，权重和版本从训练池回生成池。前者决定训练端什么时候有可用样本，后者决定新样本所依据的策略。对应的 $\mathcal G$ 连接 Rollout、验证与训练，$\mathcal S$ 保存轨迹和策略版本，$\mathcal L$ 以生成与更新推进，$\mathcal C$ 约束可消费的样本和版本。两路资源可以共享、独占，或者分别部署在不同的加速器与环境设备上。

![RL 的数据闭环与权重闭环](images/execution-rl-loop.png){#fig-execution-rl-loop fig-alt="RL 的数据闭环与权重闭环"}

### 同步与异步执行

同步批次经常等待最慢的 Rollout。生成结束后训练端开始更新，Rollout 资源可能空闲。异步调度在一个批次进入更新阶段时，让下一批采样继续执行。对独立的两组资源，假设单批生成含评分的耗时为 $a$，更新的耗时为 $b$，从空流水线开始处理 $m$ 批：

$$
T_{\rm sync}=m(a+b),\qquad
T_{\rm async}=a+b+(m-1)\max(a,b).
$$

$a=8$ 秒、$b=4$ 秒、$m=5$ 时同步 60 秒，理想异步 44 秒。生产者写入批次后，消费者的开始时间是「该批完成时间」和「上一批训练完成时间」的最大值。等式以固定耗时和足够缓冲为前提。生成和训练速度长期不匹配时，需要队列限流、调整并发或重配资源。

异步还带来 $\Delta v=v_{\rm trainer}-v_{\rm rollout}$。策略版本差需要和轨迹一起记录，旧版本样本能否消费取决于算法和滞后约束。NeMo RL Async GRPO [[14]](#ref-14) 将采样与策略训练并行化，Single-Controller 路径仍标为 Beta。其 Ray 控制器经共享 TransferQueue 协调两个独立循环，采样端按提示组提交结果，训练端根据版本和队列状态选取样本。工程上还要区分已采样但尚未评分、已评分未入队以及已入队未被消费的轨迹。流水线时间缩短只表明固定批次数更早完成。如果版本滞后降低样本价值，达到同等质量可能需要更多更新，因此还须在相同质量目标下比较总耗时。

<iframe title="同步和异步 RL 执行" src="images/execution-lab.html?view=rl" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开同步和异步 RL 执行仿真](images/execution-lab.html?view=rl)

### 万卡 RL 集群与权重同步

按照上面 Single-Controller 的生产者、消费者与队列关系，可以把各工作负载分配到不同资源池。在 10,240 卡教学布局中，取 Rollout 5,120 卡、训练 4,096 卡、评分与验证 1,024 卡，CPU 环境和存储另配。评分池的 1,024 卡来自本例设定，规则验证或环境反馈占主导时，可以更多使用 CPU 或环境服务。Rollout 可以采用 PD、AF 和 Wide-EP。训练用 DP、TP、PP、EP 和参数分片分别适配反向、优化器与通信。模型相同也可能需要在两套不同的 rank 布局之间重新分片。

以近似 500B Backbone 为例，逻辑 BF16 参数载荷约 $500\times10^9\times2=1$ TB，FP8 理想载荷约 500 GB。同步 N-gram 表时应按实际范围和精度额外计量。对 100 GB/s 的单路径，1 TB 一次传输的理想时间为 10 秒。若四个完整副本都从同一上游瓶颈拉取，且没有共享传输或本地复用，瓶颈承载的物理载荷将达到 4 TB。即使用 200 GB/s 的有效聚合带宽，也至少需 20 秒。真实部署须按链路统计重分片、复制和格式转换，再找共享链路的最长传输时间。发布策略需要明确定义何时认定新版本可用，以及旧批次如何标记、完成或过期。

若固定评分池后还有 9,216 卡，令 $n$ 为 Rollout 卡数，假设生成与训练耗时理想反比缩放，$a(n)=12(5120/n)$ 秒，$b(n)=8[4096/(9216-n)]+2$ 秒，其中 2 秒为教学设置的同步开销。实验把卡数、资源池与同步和异步时间线放在一起。拖动 Rollout 卡数后，训练池随之调整，评分池固定不动。默认曲线比较的是固定批次数的完工时间。生成卡数从左侧增加时先缩短 Rollout，再因为训练资源被挤占而拉长更新；长流水线的最优区间靠近两个阶段等速的位置。环境响应太慢或评分池成为瓶颈时，继续扩展生成池的收益下降。

<iframe title="万卡 RL 的资源配比与流水线" src="images/execution-lab.html?view=pools" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开万卡 RL 的资源配比与流水线仿真](images/execution-lab.html?view=pools)

## 任务计算与基础设施 {#sec-execution-agent}

### 从模型调用到动态任务图

给定目标 $g$、观测 $o_t$、上下文与记忆 $m_t$，一个 Agent 迭代可写为

$$
\begin{aligned}
a_t &= \pi_\theta(o_t,m_t,g),\\
o_{t+1} &= \operatorname{Environment}(a_t),\\
m_{t+1} &= \operatorname{Update}(m_t,o_{t+1},a_t).
\end{aligned}
$$

动作可能是检索、运行测试、生成媒体、返回答案或等待确认。执行期间的控制流可以有循环，将某次实际运行的每一次动作和返回各记为一个节点，再按先后依赖连接，就得到该次运行的有向无环图。运行前可以确定任务模板和约束，实际分支长度要等环境反馈。这里的 $\mathcal G$ 是模型和工具依赖，$\mathcal S$ 保存上下文与任务进度，$\mathcal L$ 推进观察、行动及更新，$\mathcal C$ 用目标、反馈与调用预算控制继续、重试或停止。

以修复普通功能回归为例。Agent 读问题和仓库，选择最相关的实现及现有测试，生成修改，在 Sandbox 运行回归测试。测试通过后保存结果，失败则把失败信息写回任务状态，读取相关代码并决定修订或结束。给重试设置上限，能在测试持续失败时及时交付已知状态。第一次测试失败后，补丁生成与测试重新进入任务的关键路径，已经读入且版本一致的文件则可以复用。在任务图中提高重试次数，GPU/NPU 的修订节点与 Sandbox 测试节点会成对增加。

<iframe title="功能回归修复的动态任务图" src="images/execution-lab.html?view=trace" loading="lazy" style="width:100%;height:510px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开功能回归修复仿真](images/execution-lab.html?view=trace)

### Harness、持久状态和异构调度

Harness 的控制面决定何时调用模型和工具，执行面交换动作、参数和返回结果，持久化路径记录已完成步骤及其外部副作用。Model Gateway 管理模型路由与接口，Tool Gateway 管理工具调用，Sandbox 提供隔离边界，Session 与 Memory 保留跨调用状态，Trace 用来关联不同服务上的动作和结果。能否恢复取决于已提交的任务状态、依赖输入和已执行的外部副作用。对会写入外部状态的工具，重试前要识别上一次调用是否已经生效。Anthropic 的长任务 Harness 工程实践 [[15]](#ref-15) 用初始化步骤、进度记录和面向后续会话的交接来恢复长任务。后续工程案例把规划、生成和验收交给不同角色，并把可检查的工作产物交给下一轮。这让任务进度和评估结果成为显式依赖，恢复时可以从已验收的状态继续。

当任务规模扩大时，模型服务关心哪些 Token、请求或 Stage 能合批，任务调度器关心哪些任务依赖已经满足、哪些在等待外部工具、哪些需要恢复以及剩余预算。一个等待测试完成的任务可以释放加速器执行配额，保留任务记录和可复用的缓存引用。数据中心同时为许多任务调度通用 CPU、模型推理卡、媒体模型、存储、网络和 Sandbox。

![多任务通过分布式运行时共享模型、媒体、Sandbox 和状态资源](images/execution-agent-cluster.png){#fig-execution-agent-cluster fig-alt="多任务通过分布式运行时共享模型、媒体、Sandbox 和状态资源"}

比如生成一段 30 秒视频，先由语言模型制定镜头计划，再由检索和存储服务准备素材，DiT 生成，视觉模型检查画面与要求是否一致。若发现特定片段与要求不符，任务运行时可以只重跑该片段，并更新相关依赖。最终媒体解码结果、素材版本和验收信息一起写回任务状态。

![视频 Agent 的跨资源池生成、评估与片段重试](images/execution-video-agent.png){#fig-execution-video-agent fig-alt="视频 Agent 的跨资源池生成、评估与片段重试"}

### 模型时延与任务时延

每次模型调用固定开销为 $\tau$，平均输出 $o$ Token、生成速率 $v$，每次工具调用耗时 $w$，串行任务包含 $n$ 次模型调用与 $k$ 次工具调用，则

$$
T_{\rm task}=n(\tau+o/v)+kw.
$$

取 $n=8,\tau=0.5$ 秒、$o=600,v=100$ Token/s，模型执行 52 秒。运行 5 次工具，每次 8 秒，再加 40 秒，总计 92 秒。把 Decode 速度翻倍后模型端降至 28 秒，任务缩短到 68 秒，整体约加速 1.35 倍。若五次工具调用彼此独立，且都位于同一个模型前后的汇合点，等待从 $5w$ 降至 $w$，默认参数下总时延由 92 秒降至 60 秒。中间若有观察后才能规划的串行依赖，这些等待仍需相加。设备用量与费用则单独按各分支实际占用量加总。对于长任务，重试、缓存复用和排队通常也要作为独立项记录。

<iframe title="Decode 速度与 Agent 任务时延" src="images/execution-lab.html?view=task" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开Decode 速度与 Agent 任务时延仿真](images/execution-lab.html?view=task)

## 统一的计算基础设施 {#sec-execution-infrastructure}

训练、推理、RL 和 Agentic Infra 共享编译器、运行时、通信、存储与调度设施。它们在上层各自管理不同的循环和状态。Agentic Infra 管理任务执行，RL Infra 管理反馈学习。在 Agentic RL 中，RL 可以调用 Agent 执行设施生成训练轨迹。

将这些职责放到集群上，模型内通信频繁的部分可以留在同一高速域，同类请求或任务由跨域网络分发到副本。@fig-execution-infra 把逻辑上的服务调用展开为系统软件、超节点与跨域资源组织。

![四类计算基础设施、共享系统软件与超节点资源](images/execution-infra.png){#fig-execution-infra fig-alt="四类计算基础设施、共享系统软件与超节点资源"}

物理资源可以共享，每类系统仍需明确故障、排队或反馈会阻塞哪个调度对象。下表以基本单元和主要等待对照四种系统。

| 比较维度 | Training Infra | Inference Infra | RL Infra | Agentic Infra |
| --- | --- | --- | --- | --- |
| 基本单元 | Training Step、Microbatch | Request、Token、Stage | Rollout、Update | Task、Action、Session |
| 计算图与循环 | 前反向图、梯度归约与更新 | 序列、迭代或多阶段执行 | 轨迹生产消费与权重循环 | 动态任务图与反馈循环 |
| 需要跨步保存的状态 | 权重、梯度、优化器状态 | KV、Latent、递归状态 | 轨迹、权重与策略版本 | Context、Memory、任务进度 |
| 控制条件 | 批次、训练计划 | 采样、预算、终止条件 | 奖励、队列与版本约束 | 目标、环境反馈、任务预算 |
| 调度与放置 | 多维并行、流水线 | 副本、PD、AF、Wide-EP | 训练、采样、奖励和环境资源池 | 模型、媒体、工具与持久状态 |
| 主要等待 | 梯度同步、输入、恢复 | 历史状态、传输、排队 | 长尾轨迹、权重交接、版本滞后 | 工具、分支依赖、恢复 |
| 优化目标 | 达到目标质量所需时间 | SLO 下有效吞吐与成本 | 单位时间可用学习信号 | 成功率、任务时延和成功任务成本 |

## 总结与思考

计算图决定一步能执行什么，状态决定数据要保留多久，循环与控制条件决定下一步何时发生。四种范式共享底层资源，因而能够复用编译器、运行时和通信设施。它们等待的对象不同，优化也就需要落在各自的关键路径上。下一节 [大模型性能建模](../04-Performance/section.qmd) 将这些依赖进一步转成可估算、可测量的指标。

## 参考与引用 {.unnumbered}

1. []{#ref-1}**官方规格** NVIDIA，[GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>)，72 GPU NVLink 互联域。另见 [IMEX Overview 图 1-4](<https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html#nvidia-gb200-nvl72>)，单机柜计算与交换托盘
2. []{#ref-2}**本书规范** LLMSys，[参考大模型](<../05-Models/section.qmd>)，V1.2 冻结配置、状态与统一工作负载
3. []{#ref-3}**官方文档** NVIDIA，[Using FP8 and FP4 with Transformer Engine](<https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html>)，缩放与量化格式
4. []{#ref-4}**原始论文** Jiang 等，[MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs](<https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng>)，NSDI 2024，图 2 与 12,288 GPU 训练实验
5. []{#ref-5}**原始论文** Kwon 等，[Efficient Memory Management for Large Language Model Serving with PagedAttention](<https://arxiv.org/abs/2309.06180>)，SOSP 2023，分页与缓存共享。正文原图为 [arXiv v1 图 6](<https://arxiv.org/html/2309.06180v1#S4.F6>)，原样转载，[CC BY 4.0](<https://creativecommons.org/licenses/by/4.0/>)
6. []{#ref-6}**原始论文** Lipman 等，[Flow Matching for Generative Modeling](<https://arxiv.org/abs/2210.02747>)，ICLR 2023，向量场与流积分
7. []{#ref-7}**原始论文** Peebles 与 Xie，[Scalable Diffusion Models with Transformers](<https://arxiv.org/abs/2212.09748>)，ICCV 2023，Latent Patch 与 DiT 结构。正文节选 [arXiv v2 图 3 左侧两个面板](<https://arxiv.org/html/2212.09748v2#S1.F3>)，[CC BY 4.0](<https://creativecommons.org/licenses/by/4.0/>)
8. []{#ref-8}**官方文档** vLLM-Omni，[Architecture Overview](<https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/design/architecture_overview/>)，v0.34.0，Orchestrator、StageRuntime 与 OmniConnector。原图 [Data Flow Between Stages](<https://github.com/vllm-project/vllm-omni/blob/v0.34.0/docs/source/architecture/vllm-omni-dataflow-between-stages.png>)，随附 [Apache-2.0 许可证](images/omni-stage-dataflow-LICENSE.txt)
9. []{#ref-9}**原始论文** Snell 等，[Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](<https://arxiv.org/abs/2408.03314>)，ICLR 2025，候选搜索、修改与预算分配
10. []{#ref-10}**工程实测** vLLM，[Driving vLLM WideEP and Large-Scale Serving Toward Maturity on Blackwell (Part I)](<https://vllm.ai/blog/2026-02-03-dsr1-gb200-part1>)，2026，GB200 的 DP、EP 和分离部署对照
11. []{#ref-11}**原始论文** Zhong 等，[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>)，OSDI 2024，阶段拆分与带宽感知放置。正文转载 [arXiv v3 图 6](<https://arxiv.org/html/2401.09670v3#S4.F6>)，[CC BY-SA 4.0](<https://creativecommons.org/licenses/by-sa/4.0/>)
12. []{#ref-12}**开源源码** vLLM，[AFD Plugin Configuration](<https://github.com/vllm-project/afd-plugin/blob/main/docs/configuration.md>)，角色、连接器、路由位置和硬件约束
13. []{#ref-13}**系统报告** Zuo 等，[Serving Large Language Models on Huawei CloudMatrix384](<https://arxiv.org/html/2506.12708v3>)，arXiv:2506.12708v3。正文原图为 [图 4](<https://arxiv.org/html/2506.12708v3#S3.F4>)、[图 5](<https://arxiv.org/html/2506.12708v3#S3.F5>)、[图 9](<https://arxiv.org/html/2506.12708v3#S4.F9>) 与 [图 20(b)](<https://arxiv.org/html/2506.12708v3#S5.F20.sf2>)，原样转载，[CC BY 4.0](<https://creativecommons.org/licenses/by/4.0/>)
14. []{#ref-14}**官方文档** NVIDIA，[Train with Async GRPO](<https://docs.nvidia.com/nemo/rl/latest/guides/async-grpo.html>)，以及 [Train with Single-Controller](<https://docs.nvidia.com/nemo/rl/latest/guides/single-controller.html>)，策略并发、版本与轨迹传输
15. []{#ref-15}**官方工程文章** Anthropic，[Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>)，初始化、跨会话任务记录与恢复执行。另见 [Harness Design for Long-Running Apps](<https://www.anthropic.com/research/harness-design-long-running-apps>)，规划、生成与验收角色

