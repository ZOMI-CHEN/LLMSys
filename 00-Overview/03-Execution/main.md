<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.3 大模型计算范式 (DONE)

同一个模型在预训练时反复更新参数，在推理时保留生成状态，在强化学习时一边生成轨迹一边更新策略。进入 Agent 系统后，模型调用只是任务的一步。测试、检索或用户反馈返回后，任务才有条件继续。

这四种计算范式可以共享计算设备、存储和互联，但下一步开始前要等的结果不同。训练要等梯度归约完成才能更新参数。Decode 要用上一轮留下的生成状态，强化学习要等采样轨迹可用，Agent 则要根据环境反馈决定下一步动作。@fig-execution-overview 从这些循环和状态出发，把模型执行连接到上一节介绍的系统软件与硬件。下文从张量、模型与任务的计算粒度讲起，再说明计算如何映射到集群，以及四种范式如何使用共同的基础设施。

![训练、推理、强化学习与 Agent 的执行循环及共享底座](images/execution-overview.png){#fig-execution-overview width="82%" fig-alt="训练、推理、强化学习与 Agent 的执行循环及共享底座"}

## 大模型计算抽象 {#sec-execution-abstraction}

从一次矩阵乘法到一项多步任务，计算都受输入、状态和依赖约束。下面先定义这些对象，再看它们怎样映射到集群。

### 从张量计算到任务计算

GPU 执行一次矩阵乘法时，需要读取输入张量和权重。模型运行时把矩阵乘法、归一化、注意力和通信组织成前向或反向过程。模型编排再决定执行几次前向、何时采样、什么时候更新参数。到任务层，系统还要把模型调用与文件读取、工具执行和环境反馈连起来。如果工具返回的结果要交给模型继续处理，这次模型调用也会由运行时组织成一系列有先后关系的运算。

Token 描述信息的表示和计算粒度。它可以是矩阵中的一行，可以是自回归循环新生成的一个符号，也可以是服务器调度时计入本轮批次的一个工作单元。一个 Token 的含义取决于正在讨论的是张量、模型执行，还是服务调度。

![从任务、编排、模型执行到张量计算的四个抽象层级](images/execution-levels.png){#fig-execution-levels fig-alt="从任务、编排、模型执行到张量计算的四个抽象层级"}

### 统一模型计算与执行控制

一次模型调用既可能交付结果，也可能写回下一步要读取的状态。令 $x_t$ 为输入，$\theta$ 为模型参数，$s_t$ 为调用开始时需要保留的状态，则

$$
(y_t,s_{t+1})=F_\theta(x_t,s_t).
$$

在 Decode 中，$x_t$ 可以是一枚 Token，$s_t$ 包含 KV Cache，$y_t$ 包含下一位置的 logits。在扩散采样中，模型预测和采样器共同决定下一步 Latent。训练的前向计算还会生成反向所需的中间激活，等反向计算使用完毕后即可释放。这三类数据的去向不同：输出交给调用方，临时激活保留到消费者执行完毕，跨步状态则留给下一次计算读取和更新。

![模型计算中的输入、参数、历史状态及三类输出](images/execution-state.png){#fig-execution-state fig-alt="模型计算中的输入、参数、历史状态及三类输出"}

整个过程可用四个要素描述。$\mathcal G$ 是计算图和依赖，$\mathcal S$ 是需要保留的数据，$\mathcal L$ 是推进计算的循环，$\mathcal C$ 是路由、反馈和终止条件。

$$
\mathcal E=(\mathcal G,\mathcal S,\mathcal L,\mathcal C).
$$

### 从逻辑计算图到分布式执行图

资源层级决定一次张量交换要经过哪段链路。单卡首先受算力、HBM 带宽和容量限制。多卡服务器能分摊参数和状态。超节点把高带宽互联域延伸到更多设备，适合频繁交换数据的模型内并行。跨节点网络把副本、流水线阶段和不同资源池组织起来。@fig-execution-resources 中的设备数用于说明层次与连线。

域内扩展称为 Scale-up，跨节点扩大资源规模称为 Scale-out。NVIDIA GB200 NVL72 [[1]](#ref-1) 把 72 张 GPU 放在一个 NVLink 域内，跨域通常经过 InfiniBand 或以太网等集群网络。实际拓扑配置要区分域内带宽、跨域带宽以及网络争用。

物理连接可以从交换托盘读起。GB200 NVL72 的单柜配置由 18 个计算托盘和 9 个 NVLink 交换托盘组成 [[1]](#ref-1)。每个计算托盘装有 4 张 GPU，跨托盘的 GPU 可以通过柜内交换托盘通信。@fig-execution-gb200-rack 把柜体、托盘和互联路径放在一起。域外网络由计算托盘的网卡接入。

![GB200 NVL72 整柜、计算托盘与互联路径](images/execution-nvl72-hardware-local.png){#fig-execution-gb200-rack fig-alt="左侧为整柜实拍，中间是计算托盘实拍，右侧区分柜内 NVLink 与从计算托盘网卡进入域外网络的路径"}

同一个 NVLink 域可以覆盖多个计算托盘，因此映射模型 Rank 时，要分别确认进程所在的计算节点和通信所在的高速域。跨出这个域后，张量交换便要占用集群网络的端口与带宽。

![数据中心内的集群分区、超节点、域内互联与跨域网络](images/execution-resources.png){#fig-execution-resources fig-alt="数据中心内的集群分区、超节点、域内互联与跨域网络"}

华为 Atlas 900 A3 SuperPoD 将高速设备互联扩展到多个机柜。在 CloudMatrix384 的实现中，计算节点的 UB 接口进入两级交换网络 [[13]](#ref-13)。同柜和跨柜通信走过的交换层级不同，放置训练组时要确认哪些流量会经过跨柜链路。@fig-execution-atlas-rack 在实物旁标出这条路径。

![Atlas 900 A3 SuperPoD 展出实物与跨柜 UB 路径](images/execution-atlas-hardware-local.png){#fig-execution-atlas-rack fig-alt="左侧为 WAIC 2025 展出的 Atlas 机柜，右侧区分计算机柜、一级 UB 交换及连接机柜的二级 UB 交换"}

设 $\mathcal R$ 为设备、存储和互联拓扑。模型的逻辑执行过程可映射为具体执行计划 $\mathcal X$：

$$
\mathcal X=\operatorname{Mapping}(\mathcal E,\mathcal R).
$$

逻辑图约束层的先后关系。把层段映射到不同设备后，同一副本沿流水线传递激活，不同副本在对应层段归约梯度。这样的映射保留模型计算关系，同时改变每张设备上的驻留数据、通信路径与等待时间。

![从逻辑模型图映射到模型副本、流水线阶段与设备间通信](images/execution-mapping.png){#fig-execution-mapping fig-alt="从逻辑模型图映射到模型副本、流水线阶段与设备间通信"}

### 统一的计算基础设施 {#sec-execution-infrastructure}

执行计划确定后，运行时负责启动算子，通信库传输张量，存储系统保留状态，调度器分配设备。训练、推理、RL 和 Agent 共用这些设施，调度的对象却各不相同。Agentic Infra 管理任务执行，RL Infra 管理反馈学习。在 Agentic RL 中，RL 可以调用 Agent 执行设施生成训练轨迹。

@fig-execution-infra 把四种范式的调度对象与系统软件、超节点和跨域资源对应起来。前面以模型副本和流水线为例说明了设备放置，同一套设施也可以把推理请求送往副本，或把 Agent 的模型调用和工具调用派给不同资源池。

![四类计算基础设施、共享系统软件与超节点资源](images/execution-infra.png){#fig-execution-infra fig-alt="四类计算基础设施、共享系统软件与超节点资源"}

下表用相同的维度对照四种范式，重点看系统调度什么、跨步保留什么，以及什么会阻塞下一步。

| 比较维度 | Training Infra | Inference Infra | RL Infra | Agentic Infra |
| --- | --- | --- | --- | --- |
| 基本单元 | Training Step、Microbatch | Request、Token、Stage | Rollout、Update | Task、Action、Session |
| 计算图与循环 | 前反向图、梯度归约与更新 | 序列、迭代或多阶段执行 | 轨迹生产消费与权重循环 | 动态任务图与反馈循环 |
| 需要跨步保存的状态 | 权重、梯度、优化器状态 | KV、Latent、递归状态 | 轨迹、权重与策略版本 | Context、Memory、任务进度 |
| 控制条件 | 批次、训练计划 | 采样、预算、终止条件 | 奖励、队列与版本约束 | 目标、环境反馈、任务预算 |
| 调度与放置 | 多维并行、流水线 | 副本、PD、AF、Wide-EP | 训练、采样、奖励和环境资源池 | 模型、媒体、工具与持久状态 |
| 主要等待 | 梯度同步、输入、恢复 | 历史状态、传输、排队 | 长尾轨迹、权重交接、版本滞后 | 工具、分支依赖、恢复 |
| 优化目标 | 达到目标质量所需时间 | SLO 下有效吞吐与成本 | 单位时间可用学习信号 | 成功率、任务时延和成功任务成本 |

## 大模型训练 {#sec-execution-training}

训练的基本单位是一次参数更新。沿着前向、反向和更新这条路径，可以看出参数与激活占用，以及集群中的同步与恢复成本。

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

激活、梯度和优化器状态的存活时间不同。参数和优化器状态要跨步保存，激活从前向写出，保留到对应的反向计算读完。梯度在反向中逐步就绪，累积或归约后用于更新。@fig-execution-lifecycle 用相邻两步对照这些数据何时能够释放或覆盖。

![相邻两个训练步骤中权重、激活、梯度与优化器状态的存活区间](images/execution-lifecycle.png){#fig-execution-lifecycle fig-alt="相邻两个训练步骤中权重、激活、梯度与优化器状态的存活区间"}

### 参数容量与激活参数

贯穿本书的参考模型 [[2]](#ref-2) 将 Backbone 和标配的 80B N-gram 表分别计量。用冻结配置计算，LLMSys-50B Dense 的 Backbone 有 50.42B 参数，LLMSys-500B-A40 MoE 有 501.38B，后者单 Token 激活约 39.34B Backbone 参数。两种模型的完整参数量分别为 130.42B 和 581.38B。N-gram 每 Token 取出 2,048 个元素，随后做融合投影，整张表的容量和实际查表工作量应分开。

![Dense 与 MoE Backbone 的总容量和单 Token 激活路径，色块示意覆盖范围](images/execution-weights.png){#fig-execution-weights fig-alt="Dense 与 MoE Backbone 的总容量和单 Token 激活路径，色块示意覆盖范围"}

容量表按每个 BF16 参数 2 字节计算。MoE 每次只调用部分路由专家，部署时仍要为全部专家的权重安排存储位置。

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

同一个 MoE 层在不同 Token 上可能激活不同专家。以六专家、Top-2 为例，路由器先挑出两个专家，把输入分别派发，两个结果都就绪后再加权合并。专家分布到不同设备时，原本的层内分支就变成设备间的派发与回收。Dense 层的 FFN 则在这个例子中沿同一条固定路径执行。

![Dense 固定计算路径与 MoE 的 Top-2 选路和加权合并](images/execution-routing.png){#fig-execution-routing fig-alt="Dense 固定计算路径与 MoE 的 Top-2 选路和加权合并"}

同一组激活参数在不同精度下占用的字节数也不同。训练中可以用 FP8 矩阵乘减少数据搬运和计算成本。进入 GEMM 前，先按各张量的缩放因子转换操作数，例如 $X_q=Q(X/s_X)$。矩阵乘按后端支持的精度累加，并结合缩放因子恢复量级。反向生成梯度后，优化器按配方更新较高精度的主权重及状态，再产生下一步使用的低精度权重。具体采用逐张量还是块缩放，取决于硬件和精度配方 [[3]](#ref-3)。

![从主权重的缩放转换到 FP8 GEMM、反向与优化器更新](images/execution-fp8.png){#fig-execution-fp8 fig-alt="从主权重的缩放转换到 FP8 GEMM、反向与优化器更新"}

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

万卡是集群的规模，频繁交换张量的设备组通常会小得多。JUPITER Booster（@fig-execution-jupiter）有 5,884 个计算节点，各配 4 颗 NVIDIA GH200，每个节点通过 4 条 NDR InfiniBand 链路接入集群 [[16]](#ref-16)。在一项公开的 MoE 训练中，一个数据并行副本用了 96 个节点。专家并行留在每个节点的 4 张 GPU 之间，参数分片跨节点展开 [[17]](#ref-17)。

![JUPITER Booster 集群机柜与计算刀片实拍](images/execution-jupiter-hardware-local.png){#fig-execution-jupiter fig-alt="左侧为 JUPITER 机柜和布线桥架，右侧为柜内堆叠的计算刀片、线缆和液冷连接"}

MegaScale [[4]](#ref-4) 在万卡训练中同时处理流水线空泡、通信、慢设备和故障恢复，实际程序的并行布局必须与网络、分片和调度一起设计。下文用 $80\times128=10{,}240$ 张加速卡做布局练习。128 卡是为算例设定的高速域大小，GB200 NVL72 则采用前文的 72 GPU NVLink 域。

下表给出两套并行配置，并列出各维度如何分配设备。Dense 的四个 GQA KV heads 用来约束 TP，MoE 的专家数用来约束 EP。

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

图中的资源域划分说明万卡集群有多少个高速互联域。分配设备时，还要决定哪些并行组放在同一域内，以及哪些数据需要通过域间网络传输。

![域内与跨域并行映射示意](images/execution-topology.png){#fig-execution-topology fig-alt="域内与跨域并行映射示意"}

在 MoE 示例中，若把同一 PP 阶段内的 $8$ 个 TP 位置、$2$ 个 CP 位置和 $16$ 个 EP 位置都视为独立物理坐标，其乘积为 256，超过 128 卡。若 PP、DP 组按连续高速域布置，可以先让每个固定 CP 位置的一组 $8\times16$ 卡占满一个域，再评估跨域 CP 通信。把所有高频通信都放进高速域，需要改变布局或并行度。@fig-execution-topology 中的域内标签表示放置方向，具体映射受卡数约束。

### 流水线、通信与故障恢复

一个全局批次可以切成 Microbatch。第一阶段完成 Microbatch 1 的前向后，把激活交给第二阶段，同时开始 Microbatch 2。反向按相反方向回传，梯度可以按就绪顺序归约，最后更新参数。只有存在可独立执行的算子、通信缓冲区可用，且计算和网络没有争用同一关键资源时，归约才能藏在计算后面。

![四阶段教学流水线的前反向依赖与可穿插的集合通信](images/execution-pipeline.png){#fig-execution-pipeline fig-alt="四阶段教学流水线的前反向依赖与可穿插的集合通信"}

MegaScale 的交错 1F1B 把一个物理阶段再划成多个虚拟阶段，让一个 Microbatch 等待前向依赖时，设备可以执行另一个 Microbatch 的前向或反向。交错安排时，每个微批的反向仍须等待自己的前向激活和下游梯度。论文报告在 12,288 张 GPU 上训练 175B 模型时得到 55.2% MFU。该数字对应其优化器、通信与数据流水线等整体配置。对一个训练作业，慢设备、输入断供、专家倾斜、网络拥塞和 Checkpoint 写入都可能把等待传到其它 Rank。

若 $N$ 个设备的故障独立且服从平均间隔 $M$ 的指数模型，任一设备故障都暂停作业，则作业中断率为 $N/M$，平均中断间隔为 $M/N$。令 $C$ 为 Checkpoint 周期，$d$ 为写入造成的停顿，$r$ 为恢复耗时。在中断稀少、周期内中断位置近似均匀时，时间损失比例的一阶估算为

$$
L(C)\approx \frac{d}{C}+\frac{C/2+r}{M/N}.
$$

第一项随周期拉长而下降，第二项上升。对 $C$ 求导得近似最优值 $C^\star=\sqrt{2dM/N}$。当 $M=10$ 年、$N=10{,}240$ 时，平均间隔约 8.55 小时。若 $d=1$ 分钟，$C^\star$ 约 32 分钟。相关故障、持续写入争用和异步快照会改变这个最优点。

<iframe title="设备规模与 Checkpoint" src="images/execution-lab.html?view=failure" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开设备规模与 Checkpoint仿真](images/execution-lab.html?view=failure)

## 大模型推理 {#sec-execution-inference}

一个生成请求可以在单卡上从头跑到尾。规模扩大后，系统需要决定哪些工作由同一组设备反复执行，哪些可以拆成独立服务。这个决定取决于每步处理的数据、必须保留的状态，以及每次跨设备交接的成本。

### 单卡与单节点推理

模型权重、请求状态和工作区都能放进一张卡时，同一实例可以完成 Prefill 和 Decode。沿着 @fig-execution-prefill 的上下两条路径看，Prefill 一次处理已知的上下文，构建后续生成所需的 KV Cache。Decode 每轮为每条活跃序列推进一个位置，读取已有 KV，再写入新的状态。

![Prefill 构造上下文 KV，Decode 逐步写入新位置](images/execution-prefill.png){#fig-execution-prefill fig-alt="Prefill 构造上下文 KV，Decode 逐步写入新位置"}

两阶段需要的资源会随负载变化。长 Prompt 能在一次前向中复用权重，也可能挤占正在生成的请求所需的算力和带宽。小批量 Decode 则在许多窄步骤中反复读取权重和历史状态。部署同一实例时，要同时观察首 Token 时延和后续 Token 的输出间隔。

状态会进一步限制同一设备能并发处理多少请求。完整历史 KV 随上下文增长，固定形状的递归状态则跨步更新，混合模型可能同时保存两者。分页管理可以改善 KV 块的放置和共享 [[5]](#ref-5)。稀疏访问减少一次查询读取的位置，保留完整历史的配置仍需保存旧位置的 KV。下方仿真从各参考模型的层组出发，在改变上下文和活跃序列数后，分别显示主 KV、索引或递归状态的容量。

<iframe title="上下文长度与推理状态" src="images/execution-lab.html?view=cache" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开上下文长度与推理状态仿真](images/execution-lab.html?view=cache)

当权重和状态挤不进单卡，可以在单节点内用张量并行切分矩阵，或用专家并行把专家放到不同设备上。张量并行需要在层内合并部分结果，专家并行需要随路由派发及回收 Token。如果单卡能放下模型，增加独立副本也能提高吞吐。这样一来，单卡的容量问题变成节点内的通信问题，或者变成副本之间的请求分配问题。

### 生成负载与阶段边界

自回归模型把许多窄步骤串起来，递归或混合模型改变了每步要保留的状态。扩散或流匹配模型反复更新一组 Latent 位置，一步内可以并行处理许多位置，下一轮仍须等待上一轮完成 [[6]](#ref-6) [[7]](#ref-7)。动作条件预测也有类似的放置问题。不同候选轨迹可以并行展开，同一条轨迹通常要逐步接续。调度时要区分单步能并行多少，以及后续工作要等待哪个结果。

多模态请求会把这类依赖扩展到多个组件。@fig-execution-omni 中，编码器把模态特征送入 Backbone，文本、图像和音频可以沿不同路径产出。以 vLLM-Omni 为例，Thinker 可以返回文本，也可以把中间结果交给 Talker，再由 Code2wav 生成音频 [[8]](#ref-8)。如果语音和文本的请求比例变化，这些阶段可以各自合批和扩容，交接接口则要明确张量格式及是否按块传输。

![语言、视觉和音频的编码、Backbone 与输出分支](images/execution-omni.png){#fig-execution-omni fig-alt="语言、视觉和音频的编码、Backbone 与输出分支"}

请求内部的执行预算也会改变负载。@fig-execution-scaling 的串行路径要等验证后才能修订，会延长设备组被单个请求占用的时间。并行候选则推高同时活跃的序列数和状态容量。扩大推理预算的收益取决于任务难度和策略 [[9]](#ref-9)，服务端可以按请求限制分支数，共享满足条件的前缀缓存，并在验证结束后及时取消剩余分支。

![直接生成、串行扩展及并行候选验证](images/execution-scaling.png){#fig-execution-scaling fig-alt="直接生成、串行扩展及并行候选验证"}

当中间结果只需在阶段切换时交接，而且上下游的负载或资源需求不同，就值得考虑分别排队。若每一轮、每一层都依赖对侧返回，互联时延也会进入请求的关键路径。这一区别决定了下一步如何拆分推理服务。

### PD、AF 与超节点内的专家并行

Prefill–Decode 分离（PD）把处理 Prompt 与逐步生成放进不同资源池。沿 @fig-execution-pd 的路径，路由器先把请求交给 Prefill，建好状态后再交给能继续生成的 Decode 实例。在 DistServe 中，Prefill 保留 KV，等 Decode 有容量时再由后者拉取，两池可以分别按首 Token 时延和输出间隔配置 [[11]](#ref-11)。

![Prefill 池和 Decode 池独立调度，跨池交接 KV 或其他生成状态](images/execution-pd.png){#fig-execution-pd fig-alt="Prefill 池和 Decode 池独立调度，跨池交接 KV 或其他生成状态"}

隔离计算也会增加一次状态交接。以 32 Ki Token 的参考 MoE 为例，BF16 主 KV 和索引缓存合计 1.78125 GiB。全量状态若走单条有效带宽 100 GB/s 的链路，且传输无法与计算重叠，搬运本身约需 19.1 ms。实际流量还取决于缓存命中、并行传输和是否需要重排分片。

Attention–FFN 分离（AF）把交接点移到模型层内。@fig-execution-af 的分离路径中，Attention 池保存 KV，FFN 或专家池保存相应权重。隐藏激活送过去，计算结果再返回 Attention 侧，供后续层使用。PD 通常在请求进入 Decode 时交接状态，AF 在每个采用拆分的层都会发生，链路启动时间也随层数累积。

![同置 Attention / FFN 与分离部署的层内激活路径](images/execution-af.png){#fig-execution-af fig-alt="同置 Attention / FFN 与分离部署的层内激活路径"}

通信量还取决于路由在哪一侧执行。若 Attention 侧把 $T$ 个 Token 各派给 $k$ 个专家，隐藏维度为 $d$，每元素 $b$ 字节，则派发逻辑载荷约为 $Tkdb$。以 $T=128,k=16,d=6144,b=2$ 为例，单向约 24 MiB。若先把原始隐藏状态交给 FFN 池，再在池内派发，跨池的派发载荷可降至 $Tdb$，池内流量仍需计入。实际支持的路由位置和同步方式取决于连接器 [[12]](#ref-12)。

拆开 Attention 与 FFN 后，还要决定专家分布在哪些设备上。@fig-execution-wide 展示 Wide-EP 的放置方式，多路输入在高速互联域内共享更大一组专家设备。参考 MoE 的 256 个路由专家若均摊到 16 个位置，每个位置放 16 个。增加设备可分摊专家权重，路由倾斜仍可能让某些卡排队。因此要同时看每卡权重、派发所用链路和最忙专家的负载。

![高速域内多批 Token 进入不同专家设备，专家输出回到原位置](images/execution-wide.png){#fig-execution-wide fig-alt="高速域内多批 Token 进入不同专家设备，专家输出回到原位置"}

这些切分可以组合。@fig-execution-epd 上半部分的 Encoder、Prefill、Decode 按阶段交接模态特征和生成状态。Decode 域内的 Attention 与专家池则在每层来回传激活和结果。媒体生成完成后还可以独立交给解码器。CloudMatrix384 将缓存访问也组织成独立角色，Decode 可以让一批 Token 等待派发时，另一批继续执行 Attention。是否能藏住通信时间，需要看两批任务的依赖与资源争用 [[13]](#ref-13)。

![EPD、AF、Wide-EP 与媒体生成阶段可以组合部署](images/execution-epd.png){#fig-execution-epd fig-alt="EPD、AF、Wide-EP 与媒体生成阶段可以组合部署"}

路径明确后，才能决定哪些设备组需要近距离互联，以及整套布局要部署多少组。

### 千卡配比与万卡扩展

实际部署可以先按阶段的负载来配设备。vLLM 的 GB200 实测在 2K 输入、2K 输出负载下，用四个双卡 Prefill 实例与一个八卡 Decode 实例。按各阶段自己的 GPU 数量计，Prefill 约为 26.2K 输入 Token/GPU/s，Decode 约为 10.1K 输出 Token/GPU/s [[10]](#ref-10)。当线上输入输出比例改变，设备配比也需要重算。

用一个 1,024 卡教学配置说明这种变化。@fig-execution-inference-cluster 有八个 128 卡高速域，一域做 Prefill，另七域做 Decode。每个 Decode 域内配 32 张 Attention 卡和 96 张 FFN 卡，合计 128 张 Prefill 卡、224 张 Attention 卡和 672 张 FFN 卡。KV 随请求跨域进入 Decode，逐层交换的激活与专家输出留在各 Decode 域内。

![千卡推理中独立 Prefill 域与采用 AF、Wide-EP 的 Decode 域](images/execution-inference-cluster.png){#fig-execution-inference-cluster fig-alt="千卡推理中独立 Prefill 域与采用 AF、Wide-EP 的 Decode 域"}

设三个角色的设备数分别为 $n_P,n_A,n_F$，每卡等效服务速率分别为 $u_P,u_A,u_F$，单位为 Token/s。每个请求输入 $I$ Token、输出 $O$ Token，一阶吞吐上限取三个阶段中最低的容量：

$$
Q=minleft{rac{n_Pu_P}{I},rac{n_Au_A}{O},rac{n_Fu_F}{O}
ight}.
$$

取 $(u_P,u_A,u_F)=(2000,1600,600)$、$I=4096$。输出为 512 Token 时，Prefill 先到 62.5 请求/s。把输出拉长到 8192 Token，Prefill 容量不变，Attention 降到 43.75 请求/s，成为新的瓶颈。下面的仿真可以调配 Prefill 域数和 Decode 域内的卡数，观察瓶颈如何移动。

<iframe title="千卡推理资源配比" src="images/execution-lab.html?view=serving" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开千卡推理资源配比仿真](images/execution-lab.html?view=serving)

配比通过吞吐初筛后，还要检查显存和关键路径。一个 Decode 域同时保留 128 条 32 Ki Token 的请求时，主 KV 和索引缓存合计 228 GiB。均摊到 32 张 Attention 卡约 7.125 GiB/卡，仍需为权重、工作区和分片副本留出空间。若 48 层都按前述口径跨池传输，每层双向共 48 MiB，一轮合计 2.25 GiB。假设走单条串行等效路径且要求 20 ms 内完成，链路至少需要约 121 GB/s 有效带宽，计算和排队另计。专家侧也要核对最忙设备能否在同一轮内完成。

向万卡扩展可以在更多高速域上部署 Decode 组，再按负载调整 Prefill 域数。新增设备能处理多少请求，还要看跨域 KV 是否争用同一网络、缓存热点能否分散，以及掉线后剩余实例是否还有容量。布置时优先让反复发生的 AF 与专家通信留在域内，跨域网络承担请求与状态交接。完整的时延和 SLO 评估留给 1.4 与第 15 章。

## 训推融合 {#sec-execution-rl}

强化学习把生成轨迹和更新策略连成一个循环。采样和训练并行后，资源配比、等待时间与权重版本都会影响更新能用到哪些轨迹。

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

当训练与生成共用设备时，可以按时间切换角色，减少同时驻留两套资源的需求。两组资源独占时，生成可以与更新重叠，但策略版本需要跨池发布。若两侧的计算和环境负载差异很大，还可以分别配不同的加速器和 CPU 环境。

![共用资源、独立资源池与异构设备上的训推部署](images/execution-rl-placement.png){#fig-execution-rl-placement fig-alt="共用资源、独立资源池与异构设备上的训推部署"}

### 同步与异步执行

同步批次经常等待最慢的 Rollout。生成结束后训练端开始更新，Rollout 资源可能空闲。异步调度在一个批次进入更新阶段时，让下一批采样继续执行。对独立的两组资源，假设单批生成含评分的耗时为 $a$，更新的耗时为 $b$，从空流水线开始处理 $m$ 批：

$$
T_{\rm sync}=m(a+b),\qquad
T_{\rm async}=a+b+(m-1)\max(a,b).
$$

$a=8$ 秒、$b=4$ 秒、$m=5$ 时同步 60 秒，理想异步 44 秒。生产者写入批次后，消费者的开始时间是「该批完成时间」和「上一批训练完成时间」的最大值。等式以固定耗时和足够缓冲为前提。如果轨迹生成和训练更新的速度长期不匹配，就要限制队列流入、调整并发或重新分配资源。

异步还带来 $\Delta v=v_{\rm trainer}-v_{\rm rollout}$。策略版本差需要和轨迹一起记录，旧版本样本能否消费取决于算法和滞后约束。NeMo RL Async GRPO [[14]](#ref-14) 将采样与策略训练并行化，Single-Controller 路径仍标为 Beta。其 Ray 控制器经共享 TransferQueue 协调两个独立循环，采样端按提示组提交结果，训练端根据版本和队列状态选取样本。工程上还要区分已采样但尚未评分、已评分未入队以及已入队未被消费的轨迹。流水线时间缩短只表明固定批次数更早完成。如果版本滞后降低样本价值，达到同等质量可能需要更多更新，因此还须在相同质量目标下比较总耗时。

<iframe title="同步和异步 RL 执行" src="images/execution-lab.html?view=rl" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开同步和异步 RL 执行仿真](images/execution-lab.html?view=rl)

### 万卡 RL 集群与权重同步

按照上面 Single-Controller 的生产者、消费者与队列关系，可以把各工作负载分配到不同资源池。在 10,240 卡教学布局中，取 Rollout 5,120 卡、训练 4,096 卡、评分与验证 1,024 卡，CPU 环境和存储另配。评分池的 1,024 卡来自本例设定，规则验证或环境反馈占主导时，可以更多使用 CPU 或环境服务。Rollout 可以采用 PD、AF 和 Wide-EP。训练用 DP、TP、PP、EP 和参数分片分别适配反向、优化器与通信。模型相同也可能需要在两套不同的 Rank 布局之间重新分片。评分与 Rollout 产生的结果通过轨迹缓冲进入训练，更新后的权重走反向通路回到生成池。

![万卡 RL 的生成、训练、评分资源池与轨迹和权重路径](images/execution-rl-cluster.png){#fig-execution-rl-cluster fig-alt="万卡 RL 的生成、训练、评分资源池与轨迹和权重路径"}

以近似 500B Backbone 为例，逻辑 BF16 参数载荷约 $500\times10^9\times2=1$ TB，FP8 理想载荷约 500 GB。同步 N-gram 表时应按实际范围和精度额外计量。对 100 GB/s 的单路径，1 TB 一次传输的理想时间为 10 秒。若四个完整副本都从同一上游瓶颈拉取，且没有共享传输或本地复用，瓶颈承载的物理载荷将达到 4 TB。即使用 200 GB/s 的有效聚合带宽，也至少需 20 秒。真实部署须按链路统计重分片、复制和格式转换，再找共享链路的最长传输时间。发布策略需要明确定义何时认定新版本可用，以及旧批次如何标记、完成或过期。

若固定评分池后还有 9,216 卡，令 $n$ 为 Rollout 卡数，假设生成与训练耗时理想反比缩放，$a(n)=12(5120/n)$ 秒，$b(n)=8[4096/(9216-n)]+2$ 秒，其中 2 秒为教学设置的同步开销。实验把卡数、资源池与同步和异步时间线放在一起。拖动 Rollout 卡数后，训练池随之调整，评分池固定不动。默认曲线比较的是固定批次数的完工时间。生成卡数从左侧增加时先缩短 Rollout，再因为训练资源被挤占而拉长更新；长流水线的最优区间靠近两个阶段等速的位置。环境响应太慢或评分池成为瓶颈时，继续扩展生成池的收益下降。

<iframe title="万卡 RL 的资源配比与流水线" src="images/execution-lab.html?view=pools" loading="lazy" style="width:100%;height:565px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+2+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[单独打开万卡 RL 的资源配比与流水线仿真](images/execution-lab.html?view=pools)

## 任务与基础设施 {#sec-execution-agent}

Agent 把模型调用、工具执行和环境反馈连成任务图。运行时需要保存任务进度、调度不同资源，并从失败步骤继续执行。

### 从模型调用到动态任务图

给定目标 $g$、观测 $o_t$、上下文与记忆 $m_t$，一个 Agent 迭代可写为

$$
\begin{aligned}
a_t &= \pi_\theta(o_t,m_t,g),\\
o_{t+1} &= \operatorname{Environment}(a_t),\\
m_{t+1} &= \operatorname{Update}(m_t,o_{t+1},a_t).
\end{aligned}
$$

动作可能是检索、运行测试、生成媒体、返回答案或等待确认。执行期间的控制流可以有循环，将某次实际运行的每一次动作和返回各记为一个节点，再按先后依赖连接，就得到该次运行的有向无环图。运行前可以确定任务模板和约束，每个分支要执行多少步，取决于运行时收到的环境反馈。这里的 $\mathcal G$ 是模型和工具依赖，$\mathcal S$ 保存上下文与任务进度，$\mathcal L$ 推进观察、行动及更新，$\mathcal C$ 用目标、反馈与调用预算控制继续、重试或停止。

以修复普通功能回归为例。Agent 读问题和仓库，选择最相关的实现及现有测试，生成修改，在 Sandbox 运行回归测试。测试通过后保存结果，失败则把失败信息写回任务状态，读取相关代码并决定修订或结束。给重试设置上限，能在测试持续失败时及时交付已知状态。第一次测试失败后，补丁生成与测试重新进入任务的关键路径，已经读入且版本一致的文件则可以复用。每次修订与验证都会在已发生的执行路径上增加一对计算和测试节点。@fig-execution-agent-task 取一次失败、二次测试通过的运行。

![普通回归修复任务中模型调用、Sandbox 测试与一次重试](images/execution-agent-task.png){#fig-execution-agent-task fig-alt="普通回归修复任务中模型调用、Sandbox 测试与一次重试"}

### Harness、持久状态和异构调度

Harness 的控制面决定何时调用模型和工具，执行面交换动作、参数和返回结果，持久化路径记录已完成步骤及其外部副作用。Model Gateway 管理模型路由与接口，Tool Gateway 管理工具调用，Sandbox 提供隔离边界，Session 与 Memory 保留跨调用状态，Trace 用来关联不同服务上的动作和结果。能否恢复取决于已提交的任务状态、依赖输入和已执行的外部副作用。对会写入外部状态的工具，重试前要识别上一次调用是否已经生效。Anthropic 的长任务 Harness 工程实践 [[15]](#ref-15) 用初始化步骤、进度记录和面向后续会话的交接来恢复长任务。后续工程案例把规划、生成和验收交给不同角色，并把可检查的工作产物交给下一轮。这让任务进度和评估结果成为显式依赖，恢复时可以从已验收的状态继续。

调用结果需要沿反馈路径回到控制器。模型、工具及环境分别承担求解、动作执行与反馈，检查结果进入会话或持久状态后，后续步骤才能复用同一份任务上下文。

![单任务 Harness 内的上下文、模型调用、Sandbox、环境和持久状态](images/execution-harness.png){#fig-execution-harness fig-alt="单任务 Harness 内的上下文、模型调用、Sandbox、环境和持久状态"}

当任务规模扩大时，模型服务关心哪些 Token、请求或 Stage 能合批，任务调度器则要判断哪些任务已经具备执行条件、哪些还在等待外部工具、哪些需要恢复，以及各任务还剩多少预算。一个等待测试完成的任务可以释放加速器执行配额，保留任务记录和可复用的缓存引用。数据中心同时为许多任务调度通用 CPU、模型推理卡、媒体模型、存储、网络和 Sandbox。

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

## 总结与思考

计算图决定一步能执行什么，状态决定数据要保留多久，循环与控制条件决定下一步何时发生。四种范式共享底层资源，因而能够复用编译器、运行时和通信设施。它们等待的对象不同，优化也就需要落在各自的关键路径上。下一节 [大模型性能建模](../04-Performance/section.qmd) 将这些依赖进一步转成可估算、可测量的指标。

## 参考与引用 {.unnumbered}

以下资料对应正文的模型执行、集群部署和任务调度实例。

1. []{#ref-1}**官方规格** NVIDIA，[**GB200 NVL72**](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)、[**IMEX Overview**](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html#nvidia-gb200-nvl72)
2. []{#ref-2}**本书规范** LLMSys，[**参考大模型**](../05-Models/section.qmd)，V1.2
3. []{#ref-3}**官方文档** NVIDIA，[**Using FP8 and FP4 with Transformer Engine**](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html)
4. []{#ref-4}**原始论文** Jiang 等，[**MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs**](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)，NSDI 2024
5. []{#ref-5}**原始论文** Kwon 等，[**Efficient Memory Management for Large Language Model Serving with PagedAttention**](https://arxiv.org/abs/2309.06180)，SOSP 2023
6. []{#ref-6}**原始论文** Lipman 等，[**Flow Matching for Generative Modeling**](https://arxiv.org/abs/2210.02747)，ICLR 2023
7. []{#ref-7}**原始论文** Peebles 与 Xie，[**Scalable Diffusion Models with Transformers**](https://arxiv.org/abs/2212.09748)，ICCV 2023
8. []{#ref-8}**官方文档** vLLM-Omni，[**Architecture Overview**](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/design/architecture_overview/)，v0.34.0
9. []{#ref-9}**原始论文** Snell 等，[**Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters**](https://arxiv.org/abs/2408.03314)，ICLR 2025
10. []{#ref-10}**工程实测** vLLM，[**Driving vLLM WideEP and Large-Scale Serving Toward Maturity on Blackwell (Part I)**](https://vllm.ai/blog/2026-02-03-dsr1-gb200-part1)，2026
11. []{#ref-11}**原始论文** Zhong 等，[**DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving**](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)，OSDI 2024
12. []{#ref-12}**开源源码** vLLM，[**AFD Plugin Configuration**](https://github.com/vllm-project/afd-plugin/blob/main/docs/configuration.md)
13. []{#ref-13}**系统报告** Zuo 等，[**Serving Large Language Models on Huawei CloudMatrix384**](https://arxiv.org/html/2506.12708v3)，arXiv:2506.12708v3
14. []{#ref-14}**官方文档** NVIDIA，[**Train with Async GRPO**](https://docs.nvidia.com/nemo/rl/latest/guides/async-grpo.html)、[**Train with Single-Controller**](https://docs.nvidia.com/nemo/rl/latest/guides/single-controller.html)
15. []{#ref-15}**官方工程文章** Anthropic，[**Effective Harnesses for Long-Running Agents**](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)、[**Harness Design for Long-Running Apps**](https://www.anthropic.com/research/harness-design-long-running-apps)
16. []{#ref-16}**设施文档** Jülich Supercomputing Centre，[**JUPITER**](https://www.fz-juelich.de/en/jsc/systems/supercomputers/jupiter)
17. []{#ref-17}**工程报告** EUROPA Consortium，[**Training a 1T-Parameter MoE on EU Public Infrastructure with PyTorch and TorchTitan**](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/)，2026

<details>
<summary>配图来源与授权</summary>

- Pokiiri，[DGX GB200 NVL72 机柜](https://commons.wikimedia.org/wiki/File:Nvidia_DGX_GB200.jpg)，原照片，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
- 极客湾 Geekerwan，[COMPUTEX 2024 GB200 计算托盘实拍](https://commons.wikimedia.org/wiki/File:Eindr%C3%BCcke_von_der_COMPUTEX_2024_(_%E6%9E%81%E5%AE%A2%E6%B9%BEGeekerwan)_21.png)，视频画面缩放并转码为 JPEG，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。
- Xuthoria，[Atlas 900 A3 SuperPoD 展出实物](https://commons.wikimedia.org/wiki/File:WAIC_2025_-_Atlas_SuperPoD_01.jpg)，缩放，组图照片按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 使用。
- Forschungszentrum Jülich / Sascha Kreklau，[JUPITER Booster 计算机柜](https://commons.wikimedia.org/wiki/File:JUPITER_racks_with_logos_of_supporters_and_partners._Copyright-_Forschungszentrum_J%C3%BClich_-_Sascha_Kreklau.jpg)，原照片，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- Forschungszentrum Jülich / Sascha Kreklau，[JUPITER 计算刀片](https://www.fz-juelich.de/en/newsroom-jupiter/images-isc-2025/12_jupiter_049-3000.jpg)，按[新闻室条款](https://www.fz-juelich.de/en/newsroom-jupiter)署名用于介绍 JUPITER。

</details>
