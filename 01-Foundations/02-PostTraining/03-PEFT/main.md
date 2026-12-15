<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.3 参数高效微调

::: {.source-credit}
By: 李亚鹏, ZOMI
:::

同一个预训练模型，接入企业知识库时要学会引用证据，接入工业相机时要学会辨认缺陷，接入视频生成系统时又可能只需要改变运动风格。三类任务给模型的学习信号不同，可用来适配的模块也不同。SFT、DPO 和 RL 决定学习信号，全参数微调（Full Fine-Tuning，Full FT）和参数高效微调（Parameter-Efficient Fine-Tuning，PEFT）决定哪些参数可以随这个信号变化。Dense、MoE、VLM 和 DiT 则决定变化发生在哪里，以及梯度要经过哪些计算路径。

如 @fig-peft-framework 所示，四排模块依次回答学习目标、参数更新机制、模型架构和系统资源四个问题。例如，用 SFT 改善视频问答，可以先训练视觉连接器和 LLM 中的低秩分支，再由视频序列长度核算激活和微批大小。在这一配置里，Adapter 易于独立交付，长视觉序列依然会占据显著的训练资源。

![从基础模型到能力适配的四个决策维度](images/framework.svg){#fig-peft-framework width=78%}

本节以版本 1.2 的 [LLMSys 参考模型规格](../../../model-spec.md) 为算例口径。50B Dense Backbone 含 50,416,609,280 个逻辑参数，500B-A40 MoE 含 501,384,950,784 个，后者名义激活 Backbone 参数为 39,340,422,144。模型均另配 80B N-gram 表，表及其训练状态单列。以下 GB、TB 使用十进制，一次乘加计 2 FLOPs。交互实验以这些参考规格和明示的教学简化做解析计算。

## 全参数微调与高效学习

预训练已经建立了可供下游任务复用的表示。微调设计首先要判断现有表示能支撑哪些能力，再决定需要在多少参数方向上搜索，以及这些方向应当落在哪些层。

### 全参数空间与内在学习维度

给定预训练参数 $\theta_0$，输出为 $y=f(x;\theta_0)$。Full FT 优化 $\mathcal L(f(x;\theta_0+\Delta\theta),y^\star)$，允许在全部可优化坐标上学习 $\Delta\theta$。优化步骤通常要为参与训练的权重形成梯度并维护优化器状态。即使在多个设备上分片，这些状态仍要占用集群容量，且需按并行布局安排同步或重分片。

内在学习维度的实验 [[1]](#ref-1) 固定一个随机投影 $R\in\mathbb R^{P\times m}$，只学习 $\phi\in\mathbb R^m$，令 $\theta=\theta_0+R\phi$。达到指定任务表现所需的最小 $m$ 是该实验定义下的内在维度，依赖任务、阈值、基座与投影方式。这个全局子空间维数与单层更新的内在秩分别回答两类问题。后者关注 $\Delta W$ 的谱是否集中，是否可由少数外积逼近。标准 LoRA 的因子可同时改变，因此所有秩至多 $r$ 的权重增量构成受秩约束的集合，加法一般会把结果带出该集合。冻结其中一个因子后，才得到关于另一个因子的固定线性子空间。

### 四类更新机制

如 @fig-peft-taxonomy 所示，上排蓝色格子对应能直接更改的原权重，下排左侧用细长矩阵表示 $\Delta W$ 的因子，右侧则在原冻结层之间增加一条可训练路径。固定掩码、低秩因子和新增模块可以组合在同一次训练中。

![可训练权重、选择性掩码、低秩增量与 Adapter 插入](images/taxonomy.svg){#fig-peft-taxonomy}

记 $M$ 为固定的选择掩码，$\phi$ 为少量训练参数。按更新发生的位置可写成

$$
\begin{aligned}
\text{Full FT:}\quad &\theta^\star=\theta_0+\Delta\theta,\\
\text{Selective:}\quad &\theta^\star=\theta_0+M\odot\Delta\theta,\\
\text{Reparameterization:}\quad &\theta^\star=\theta_0+g(\phi),\\
\text{Additive:}\quad &y=f_{\rm adapt}(x;\theta_0,\phi).
\end{aligned}
$$

选择性方法可冻结整层、完整矩阵或仅优化部分元素。BitFit [[2]](#ref-2) 选择偏置参数，参考模型的普通线性层没有 bias，套用时必须先枚举真正可训练的偏置。细粒度稀疏掩码在数学上限制了更新坐标，通用线性核仍可能生成稠密梯度，优化器也可能按整个张量分配状态。要把理论比例兑现为显存收益，需要由分块布局、稀疏梯度或独立参数张量支撑。

瓶颈 Adapter [[3]](#ref-3) 让隐藏态通过降维、非线性与升维，再加回残差。Prompt Tuning [[4]](#ref-4) 学习输入端的连续向量，Prefix Tuning [[5]](#ref-5) 为各层注意力提供可训练前缀 K/V，IA³ [[6]](#ref-6) 用可学习的向量缩放 K、V 或 FFN 中间激活。前缀会占据额外注意力位置，非线性瓶颈分支会增加运行时计算。重参数化方法中，能写为线性权重增量的 LoRA [[7]](#ref-7) 则可以在交付时合并。典型 Hybrid FT 会更新跨模态连接器的全部参数、同时在 LLM 中学习低秩增量。

### 用六种指标做同一次比较

同一个 Adapter 可以极小，却安装在长上下文每一层。若损失到可训练位置之间仍跨过冻结层，那些层需要传播输入梯度。因而系统分析应当从可训练参数往前后两侧追踪，分别核算算子、被保存的张量及进出设备的字节。

| 维度 | 要比较的量 | 比较时固定的条件 |
|---|---|---|
| 参数效率 | 可训练参数、逻辑更新空间 | 模型、目标矩阵、共享方式与秩 |
| 显存效率 | 权重、梯度、优化器、激活与临时空间 | 精度、microbatch、分片、重算、卸载 |
| 计算效率 | FLOPs/token、有效 Tokens/s | 训练目标、序列分布、算子和硬件 |
| 通信效率 | 梯度字节、TP/EP/PP 数据移动 | 拓扑、并行域、张量布局、重叠 |
| 学习效率 | 目标质量、达到质量的步数与样本量、基线能力 | 任务、预算、数据、评估集 |
| 交付效率 | Checkpoint 大小、加载时间、推理开销 | 基座版本、缓存、批调度、量化 |

例如将序列长度翻倍，会增加激活并改变注意力的计算规模，但不会改变同一套 LoRA 权重的大小。相反，只给 FFN 增加秩，在固定序列长度下先影响参数、优化器与适配分支，随后才通过算子形状改变吞吐。实际 Tokens/s 需要测量融合核、小矩阵利用率等影响，下面先从可精确计数的矩阵乘入手。

## 低秩适配与学习空间优化

LoRA 把常规线性层的权重更新写成两个瘦矩阵的乘积。改变秩会扩大可用方向，改变目标模块则会改变信号能进入的计算路径，两者决定了怎样花掉同一份参数预算。

### 前向、反向与权重合并

采用列向量记法，输入为 $x\in\mathbb R^{d_{\rm in}}$，冻结基座为 $W_0\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$，设 $A\in\mathbb R^{r\times d_{\rm in}}$、$B\in\mathbb R^{d_{\rm out}\times r}$。训练前向可写成

$$
z=Ax,\qquad y=W_0x+sBz,\qquad s=\frac{\alpha}{r}.
$$

@fig-peft-rank 将 $B$ 的每一列和 $A$ 的对应行连成一对方向。每对方向贡献一个秩至多为 1 的外积，$r$ 对相加形成完整形状的 $BA$。增加 Rank 会增加方向数，也会为每一对方向同时增加输入侧和输出侧的参数。

![LoRA 因子的矩阵形状、方向与秩上限](images/lora-rank.svg){#fig-peft-rank}

由 $P_L=r(d_{\rm in}+d_{\rm out})$ 与 $P=d_{\rm in}d_{\rm out}$ 得参数比例 $\rho=P_L/P$，等宽方阵化简为 $2r/d$。实际代码常用行向量批量，乘法顺序转置。初始化通常令 $A$ 随机、$B=0$，使初始有效权重与基座相同。若启用 Adapter Dropout，通常在训练时先对低秩分支的输入应用掩码，推理时关闭。

令 $g=\partial\mathcal L/\partial y$，对 $y$ 做微分。$\mathrm dy$ 中的参数项为 $s(\mathrm dB)Ax+sB(\mathrm dA)x$，输入项为 $(W_0+sBA)\mathrm dx$。将其与 $g$ 做内积，得到

$$
\frac{\partial\mathcal L}{\partial B}=s\,g z^\mathsf{T},\qquad
\frac{\partial\mathcal L}{\partial A}=s\,B^\mathsf{T}g x^\mathsf{T},\qquad
\frac{\partial\mathcal L}{\partial x}=W_0^\mathsf{T}g+sA^\mathsf{T}B^\mathsf{T}g.
$$

同一个批次的权重梯度对 token 求和。零增量初始化时，第一次反向的 $\partial\mathcal L/\partial A=0$，而 $\partial\mathcal L/\partial B$ 一般非零。@fig-peft-lora 中，左侧蓝色实线向上穿过 $W$，橙色虚线向下回到输入，同时形成 $\nabla W$。右侧的冻结分支依然产生 $W_0^\mathsf{T}g$，可训练分支则保留 $\nabla A,\nabla B$。如果首个可训练节点位于更深处，且输入侧整个子图均冻结、无其他梯度消费者，那段子图才可在边界处停止记录梯度。

![Full FT 与 LoRA 的前向及梯度路径](images/lora-path.svg){#fig-peft-lora}

一个线性层的前向、输入梯度、权重梯度分别约为 $2P$ FLOPs/token。忽略重算、非线性、通信等成本，Full FT 约为 $6P$，冻结基座且需要输入梯度时约为 $4P$，LoRA 双因子的训练开销为 $6P_L$。当 $P_L/P\rightarrow 0$，该线性层的计算比趋近 $2/3$。例如 $d=6144,r=64$ 时，方阵 Adapter 只有约 2.08% 的参数，线性训练计算仍约为 Full FT 的 68.75%。此比例也给出理想盈亏边界 $P_L<P/3$，超过该值时低秩分支的训练开销抵消节省的权重梯度算术量。

推理时，静态选择同一个 Adapter 并关闭 Dropout 后，可以预先写入 $W'=W_0+sBA$，从而使用原 GEMM。PEFT 的合并实现 [[8]](#ref-8) 在 v0.15.2 中由 merge_and_unload 进入共同的卸载路径，选择 Adapter 后把增量交给对应层的 merge，再恢复基座层接口。safe_merge 会检查合并结果是否有限。浮点运算的加法顺序会改变舍入，比较合并前后的输出应设置数值容差。独立 Adapter 则保留热切换与共享基座的能力。

这个最小线性层实现使用单 token 列向量，展示 $Ax$ 和基座分支怎样在输出处汇合。给定数值时，两个输出为 $0.23$ 和 $0.20$。将 $B$ 置零会得到基座的输出 $0.05$ 和 $0.50$。

~~~js
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const x = [0.5, -1];
const W = [[0.3, 0.1], [0.2, -0.4]];
const A = [[0.2, 0.4]];
const B = [[-0.3], [0.5]];
const scale = 2;

const latent = A.map(row => dot(row, x));
const y = W.map((row, i) => dot(row, x) + scale * dot(B[i], latent));
console.log(y.map(value => value.toFixed(2)));
~~~

[配套校验程序](images/check-peft.mjs) 在同一工作点对 $A$、$B$ 和 $x$ 做中心差分，并核对显式双分支与合并后一次 GEMM 的输出。这样可以在引入 GPU kernel、量化与并行之前，先定位矩阵方向、缩放和合并误差。

### 目标矩阵、秩预算与优化动态

LLMSys-50B 的 64 层由 48 层 GDN 与 16 层 Gated GQA 构成。GDN 的 $Q,K,V$ 合并投影输出宽度为 $2K+U=12288$，其余可适配线性投影含输出门控、两个宽为 64 的控制投影和输出投影。Gated GQA 的 Q 与输出门控可合封为 16384 宽，K、V 各 1024，O 的输入宽 8192。两类层都有三块 $6144\leftrightarrow 30720$ 的 SwiGLU 矩阵。给融合 QKV 整块挂一个 Adapter 与分别修改 Q/V 切片是两个参数化方案，后者需要支持切片的实现。下表的 Q/V 使用独立因子，Q 门控保持冻结。

| 目标范围 | Rank 64 参数量 | 占冻结规格 Backbone | 主要可改变的路径 |
|---|---:|---:|---|
| Q/V 子矩阵 | 91.23 M | 0.181% | 查询与值表示 |
| Attention 投影 | 235.27 M | 0.467% | 含 GDN 门控与 Gated GQA 输出 |
| MLP | 452.98 M | 0.898% | SwiGLU 通道变换 |
| 主干线性投影 | 688.26 M | 1.365% | 上述 Attention 和 MLP 联合 |

在这里，主干线性投影不计输入 Embedding、LM Head、N-gram 融合投影及卷积/归一化。应用到具体框架时，all-linear 的规则以 PEFT 文档 [[9]](#ref-9) 和模型实现为准。要学新增词或改变词表输出，可分别训练输入 Embedding 的指定行、LM Head 或带适配分支的整个投影。权重绑定的模型还要确认输入输出是否保持同权。窄门控的名义秩若超过输出维数，参数仍可增加，有效矩阵秩上限已饱和。

下面的实验把相同目标上的 Rank 8 到 256 串成参数与 FLOPs 两组曲线。默认宽度下，主干线性投影含 47.35B 元素，对应 Full FT 284.10 GFLOPs/token 与 Rank 64 LoRA 193.53 GFLOPs/token。把目标切到 Q/V 后，Adapter 参数降到 91.23M，LoRA 仍约 189.95 GFLOPs/token。缩放层宽时，实验按同一比例缩放各投影维数，借此分离宽度平方项和低秩线性项。

<iframe src="images/lab-dense.html" title="Dense LoRA 参数量和训练 FLOPs" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

AdaLoRA [[10]](#ref-10) 将低秩增量写作 $P\operatorname{diag}(\lambda)Q$，以奇异值和对应向量的训练重要性估计分配全局预算，在训练进程中剪去贡献较小的分量。固定秩往往让每层拥有相同的名义容量，动态预算能让梯度更有信息的层保留更多方向。评估时要同时比较最终预算、动态训练开销和实际保存的可训练状态。

rsLoRA [[11]](#ref-11) 用 $s=\alpha/\sqrt r$。以独立、零均值且每分量方差近似稳定的低秩响应为简化模型，求和方差随 $r$ 增长。乘以 $\alpha/r$ 后，分支方差随 $1/r$ 衰减，而 $\alpha/\sqrt r$ 给出近似恒定的量级。这是理解缩放的直观推导，具体梯度统计还取决于零初始化、优化器和因子相关性。改变 Rank 时，应把缩放、学习率和训练长度一起纳入对照，避免将响应变小误判成高秩容量无用。

DoRA [[12]](#ref-12) 为每个输出方向增加一个可学习的幅值（本文按行表示方向，等价于论文的转置记法）。令 $v_i=(W_0+sBA)_{i,:}$，则 $w_i=m_i v_i/\lVert v_i\rVert_2$，初始化 $m_i=\lVert (W_0)_{i,:}\rVert_2$。在完整归一化的数学表达式里，方向微分经 $(I-\hat v_i\hat v_i^\mathsf T)/\lVert v_i\rVert_2$ 投影到单位球的切空间，幅值负责沿原方向缩放。论文还讨论了把归一化分母从反向图分离以降低开销的实现，实际梯度随选项变化。角度与幅值的解耦扩大了有效更新方式，也引入归一化与额外状态。

LoRA+ [[13]](#ref-13) 为两个因子设置不同的学习率，通常让 $B$ 比 $A$ 更快，分别调节输出修正和学习基的变化速度。因子分解允许 $BA=(BC)(C^{-1}A)$，同一个增量可对应多组因子。PEFT 的黎曼预条件优化器 [[9]](#ref-9) 为线性 LoRA 因子计算 $r\times r$ 的预条件矩阵，利用阻尼项减轻接近秩亏时求逆不稳定的问题。比较方法时要把这部分算术与状态一起计入。

### 初始子空间与结构化增量

PiSSA [[14]](#ref-14) 将 $W_0$ 的主奇异分量拿来初始化可训练因子，同时从冻结部分减去同一分量，使初始有效权重保持原值。EVA [[15]](#ref-15) 从输入激活的主方向挑选低秩基，倾向将容量用在任务数据频繁访问的方向。LoRA-GA [[16]](#ref-16) 从初始梯度估计设计因子，使早期有效权重更新与全参数梯度方向更接近。这三条路线分别观察权重、激活和梯度，预处理预算也各不相同。

VeRA [[17]](#ref-17) 跨层复用冻结随机低秩矩阵，学习向量缩放。OFT [[18]](#ref-18) 在权重一侧学习结构化正交变换，保持被共同旋转向量的内积。BOFT [[19]](#ref-19) 用 Butterfly 因子化扩大跨块混合能力。ReLoRA [[20]](#ref-20) 周期性将已学增量合入参考权重并重置低秩分支，多阶段增量之和可有更高的秩。采用累积合并时，需要额外处理基座版本、优化器状态及低精度舍入。

《LoRA Without Regret》 [[21]](#ref-21) 的实验中，覆盖 MLP 和 MoE 专家、选择合适的秩和学习率，是缩小与 Full FT 差距的重要条件。用在新任务时，可以固定训练 Token 与目标质量做两组扫描，一组固定目标范围扫 Rank，另一组固定 Adapter 预算改变模块覆盖，再以任务、通用能力与收敛步数决定是否放宽更新空间。

## 量化微调与训练资源优化

冻结权重梯度以后，基座本身常是最大的静态对象。QLoRA 让基座以低比特形式驻留，同时维持可反向传播的计算路径。序列变长以后，激活、反量化工作空间和分片峰值还会改变显存构成。

### NF4、反量化和可训练分支

QLoRA [[22]](#ref-22) 对冻结权重分块量化，NF4 使用与近似正态分布的权重分位点匹配的 4 bit 码本，块内用尺度和码字重建数值。每块 64 个元素时，一个 FP32 尺度需要 $32/64=0.5$ bit/权重。双重量化把第一级尺度以 8 bit 表示，每 256 个尺度再共享高精度尺度，约为 $8/64+32/(64\cdot256)=0.127$ bit/权重。计上 4 bit 权重后理想约为 $(4+0.127)/8\simeq0.516$ byte，实际还受张量例外、对齐、元数据和后端布局影响。

@fig-peft-qlora 左侧从 NF4 存储经过反量化进入基座 GEMM，右侧的 $A,B$ 在 BF16 或 FP32 等计算和参数精度下形成增量，两路加和后计算损失。合适的内核可在 tile 上反量化，减少完整 BF16 权重副本。对于确实需要输入梯度的层，冻结分支依旧用反量化权重作用在上游梯度上。Paged Optimizer 利用统一内存将部分优化器页迁移到主机内存，缓解瞬时峰值，代价是访问这些页时可能发生传输和等待。

![QLoRA 的量化存储、基座计算及 Adapter 更新路径](images/qlora-path.svg){#fig-peft-qlora}

@fig-peft-qlora-paper 从另一侧对照了状态和数据移动。原图的绿色箭头是梯度传播，蓝色箭头是参数更新，只有 QLoRA 右上角额外出现向 CPU 的品红色分页路径。图示和本节分项模型共同解释了量化降低基座容量、分页缓解瞬时驻留，而梯度仍经过冻结基座的原因。

![Full FT、LoRA 和 QLoRA 的状态、梯度与分页数据流。Dettmers 等，论文图 1 [[22]](#ref-22)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/qlora-paper-fig1.png){#fig-peft-qlora-paper}

写成矩阵式即 $y=D(Q(W_0))x+sBAx$。定义量化误差 $E_q=W_0-D(Q(W_0))$。LoftQ [[23]](#ref-23) 以 $\min_{Q,A,B}\lVert W_0-D(Q)-BA\rVert_F^2$ 初始化；固定量化结果后，截断 SVD 给出 Frobenius 范数下的最优秩 $r$ 近似。交替更新量化结果与低秩因子可让 Adapter 从更接近原浮点基座的位置开始训练，任务目标随后仍由下游损失决定。

在线相加保留原量化权重与独立 Adapter。若将二者合并为低比特权重，需先重建高精度近似、加增量再按目标格式量化，新的舍入误差可能改变任务表现。使用 GPTQ、AWQ 等预量化基座适配时，还需核对文件布局、梯度内核与合并接口的兼容性。QAT 在训练目标中模拟或显式考虑量化，常保留可更新的高精度权重。原生低精度训练还会在前向、反向或优化器路径中有选择地执行低精度算术，与只压缩冻结驻留权重的 QLoRA 分属不同的资源优化环节。

### 常驻状态与激活的两个工作点

统一记 $M_{\rm train}=M_W+M_G+M_O+M_A+M_{\rm workspace}$。采用 BF16 模型权重和梯度各 2 byte、FP32 master 权重 4 byte、FP32 Adam 两个矩共 8 byte 的教学配置。令基座参数数目为 $P$、Adapter 参数数目为 $P_L$，则全模型聚合静态状态可估为

$$
M_{\rm Full,static}=16P,\qquad
M_{\rm LoRA,static}=2P+16P_L,\qquad
M_{\rm QLoRA,static}\simeq0.516P+16P_L.
$$

取 $P_L/P=0.5\%$ 得到下表。这是十进制 GB 的 Backbone 口径，未假定所有状态驻留同一 GPU。N-gram 表若冻结并按 BF16 驻留主机，两模型各另占 160 GB 的主机容量，单 token 的逻辑查表量为 4096 byte。若要训练表，还需要按实际稀疏更新、状态与分片方式计算。

| Backbone | Full FT | LoRA | QLoRA 理想量化 |
|---|---:|---:|---:|
| LLMSys-50B | 806.67 GB | 104.87 GB | 30.05 GB |
| LLMSys-500B-A40 | 8022.16 GB | 1042.88 GB | 298.83 GB |

给定 microbatch 为 $B_\mu$、每条序列 $S$、隐藏宽度 $d$，只保留一份 BF16 检查点边界隐藏态时，教学模型为 $M_A^{\rm boundary}=2 B_\mu Sd\lceil L/c\rceil$，$c$ 为检查点间隔。默认 $B_\mu=1,S=8192,c=1$ 时，50B 边界激活为 6.44 GB。冻结权重从 BF16 改为 0.516 byte 可节省约 74.82 GB，这一份边界激活在约 95K token/序列达到同一量级。将 microbatch 提到 4，交点约降到 23.8K token。扩大检查点间隔会将曲线压低，但段内重算、峰值激活和 workspace 仍需实测。

<iframe src="images/lab-memory.html" title="不同微调方法的静态状态和长序列激活" loading="lazy" style="width:100%;height:740px;border:0"></iframe>

### 激活、优化器与低精度核

标准 LoRA 求 $\nabla A$ 要使用高维输入 $x$。LoRA-FA [[24]](#ref-24) 冻结 $A$、只更新 $B$，为适配分支的权重梯度保存 $Ax$ 即可。适配分支的保存量从按 $d_{\rm in}$ 缩放变为按 $r$ 缩放，基座的其他激活及更早层的输入梯度仍按依赖关系处理。Activation Checkpointing 重算未保留的中间结果，8-bit Optimizer [[25]](#ref-25) 压缩矩状态，Offloading 和分片把部分状态移动到主机或其他设备，各自交换的是额外算术、数据传输或聚合等待。

GaLore [[26]](#ref-26) 把高维梯度投影到低秩空间更新优化器状态，再把更新投回全权重空间，完整梯度是否会短暂形成取决于实现。LISA [[27]](#ref-27) 周期性选择待训练层，让状态及更新集中于部分层，随时间覆盖不同坐标。两者可在不同时间更新完整权重的不同方向，学习空间与部署形态均区别于持久低秩 Adapter。

FP8 可以分别用于权重、激活或梯度的 GEMM 输入，累加和更新精度仍可更高。FP4 是一类四位浮点格式，MXFP4 和 NVFP4 [[28]](#ref-28) 还规定了不同的分块缩放方式，bytes/parameter 应加上尺度。算子支持、缩放统计、布局和回退路径决定能否兑现算力收益。即使推理基座使用 NF4，训练中的 $A,B$ 和累加也可以独立选择 BF16/FP32。扩展到生成模型时，Diffusers 的 FLUX.2 DreamBooth LoRA 脚本 [[29]](#ref-29) 提供了考察 FP8 基座路径与目标模块的工程入口。

## MoE 与稀疏模型微调

MoE 在每个 token 上执行部分专家，却要为所有专家保留权重或加载途径。把参数总量、单 token 执行量、批次覆盖和通信量分开，才能判断应该适配共享模块、路由专家还是 Router。

### 路由集合与更新掩码

令 $x$ 为 token 隐藏态，$\mathcal T(x)$ 为 Router 的 Top-$k$ 结果，$g_i(x)$ 为合成权重，则

$$
y=E_{\rm shared}(x)+\sum_{i\in\mathcal T(x)}g_i(x)E_i(x),\qquad
W'_{ij}=W_{ij}+m_i s_{ij}B_{ij}A_{ij}.
$$

$m_i$ 表示该专家是否有可训练增量，$j$ 枚举专家内部投影。@fig-peft-moe 的 Shared 分支始终执行，Router 决定右侧哪些专家参与加权聚合。Expert 2 在被路由时照常计算，只使用冻结权重；Expert 1 即使有 LoRA，也只在该 token 命中时执行低秩分支。用于多个任务的 Mixture of LoRA Experts 则把不同增量当作可组合专家，可在 Dense 基座上实现，其路由发生在适配路径上。

![原生 MoE 的共享分支、路由专家与选择性 Adapter](images/moe-path.svg){#fig-peft-moe}

独立 Adapter 时，令 $p_i=\sum_j r_{ij}(d_{{\rm in},ij}+d_{{\rm out},ij})$，路由专家的总适配参数为 $\sum_i m_i p_i$，单 token 执行的适配参数为 $\sum_{i\in\mathcal T(x)}m_i p_i$。共有 $E$ 个路由专家时，均匀抽取 $k$ 个，$N$ 个选中专家的单 token 期望命中数为 $Nk/E$。对 $T$ 个独立 token，某专家始终未被调用的概率是 $(1-k/E)^T$，因此选中专家的期望覆盖数是 $N[1-(1-k/E)^T]$。同领域样本往往反复访问少数专家，覆盖曲线和实际负载直方图需要分别查看。

### 选择粒度、共享因子与训练状态

可以先统计任务数据的专家路由频率、门控质量和梯度贡献，再用验证集检验专家选择。MoE-Sieve [[30]](#ref-30) 用路由证据缩小 LoRA 的专家范围。Sub-expert Fine-Tuning [[31]](#ref-31) 进一步按中间通道分组，在 gate/up 的输出行和 down 的输入列上选择对应组，介于完整专家更新和独立权重掩码之间。近期三种骨干上的 MoE-PEFT 实证 [[32]](#ref-32) 提供了比较专家与公共模块的证据，目标域、路由统计和通用能力评估仍需跟随具体基座重做。Router-only 可改变已有专家的组合，联合更新还能改变专家本身，但应监控负载偏斜、冷门专家样本不足与路由漂移。

共享 $A$ 时写成 $\Delta W_i=B_iA_{\rm shared}$。若 $N$ 个同形专家用同一输入基，单投影的参数由 $Nr(d_{\rm in}+d_{\rm out})$ 降至 $r d_{\rm in}+Nr d_{\rm out}$。共享 $B$ 则统一输出基，保留不同输入基。共享让同一基底收集多个专家的训练信号，同时限制专家的独立方向。均匀固定 Rank 便于 Grouped GEMM，按专家分配 Rank 可利用不均匀的学习需求，却需要按形状分桶或专门 kernel。采用 $[E,d_{\rm out},d_{\rm in}]$ 等融合权重时，PEFT 文档 [[9]](#ref-9) 的 target_parameters 可定位参数张量；使用前要核对专家轴和前向布局，确认运行时按被路由的专家切片执行。

LLMSys-500B-A40 的每个专家包含三块 $6144\leftrightarrow 2176$ 矩阵，Rank 32 时每专家每层 $p_e=798720$。公共 Attention LoRA 本例只覆盖 DSA 五组主投影，按冻结规格的 Q/KV latent 和展开宽度分别计数，独立 Indexer、融合投影和 Embedding 均冻结。48 层合计的结果如下，单 token 列按均匀 Top-16 且含总是执行的共享分支。共享 A 的执行列按调用的因子元素计，不能拿它作持久存储量。

| 选用的更新位置 | 总可训练参数 | 单 token 适配参数 |
|---|---:|---:|
| Attention-only | 92.90 M | 92.90 M |
| Attention + Shared | 131.24 M | 131.24 M |
| Attention + Shared + 32 个路由专家 | 1358.07 M | 207.91 M |
| 32 个路由专家共享各投影的 $A$，公共分支同上 | 669.35 M | 207.91 M |
| Attention + Shared + 256 个路由专家 | 9945.91 M | 744.65 M |
| 上一行另加完整 Router 矩阵 | 10021.40 M | 820.15 M |

最后一行更新 Router 线性权重，本例保留 correction bias。Full FT 的参考上界要用 501.38B Backbone 及确实参与更新的 N-gram 表计算状态，不能拿 39.34B 名义激活 Backbone 折算总容量。推导矩阵 FLOPs 时则要数每 token 真正用到的投影，按 $4P+6P_L$ 核算带输入梯度的线性路径。对均匀路由的 32 专家策略，单 token 平均有 2 个可适配路由专家和 1 个可适配共享专家，仍需执行全部 16 个被选中的路由专家。

### EP 数据移动、DP 梯度与 TP 边界

设每个 EP 源 rank 有 $T$ 个 token，按 $k$ 分发，隐藏宽度 $d$、激活每元素 $b$ bytes。单层单方向 Dispatch 或 Combine 的逻辑发送量约为 $Tkdb(1-1/e)/t_p$，其中 $e$ 是 EP 宽度，$t_p$ 是假设在 EP 链路上发送的隐藏态分片数。实验累计前后向各一组 Dispatch/Combine，共乘 $4L$。实际实现可能复制完整隐藏态，需去掉 $1/t_p$，并另计路由索引、对齐和容量填充。Adapter 与专家共置时，其低秩计算可用既有分发结果，减少可训练专家数也不会自动减少基座的 Dispatch。

设同一专家分片有 $p$ 个 DP 副本，梯度分片为 $G$ byte，Ring AllReduce 每 rank 发送约 $2(p-1)G/p$。实验按 TP 理想等分、路由专家按 EP 理想等分，公共及共享专家在 EP 上按副本计算。共享 $A$ 时额外需要 EP 同步共享因子的梯度。独立 TP 域也有通信，例如 Attention 的列并行输入梯度与行并行输出各做一次 BF16 聚合时，采用相同的 Ring 估算，48 层每 rank 发送 $2L\cdot[2(t_p-1)/t_p]\cdot Tdb$。这只覆盖两处公共 Attention collective，具体实现还要核对 Sequence Parallel、局部 ReduceScatter/AllGather 和跨专家 TP。

下方默认工作点为 48 层、256 专家、Top-16、选中 32 专家、每 rank 256 个 token，DP/TP/EP 分别为 4/2/8。此时每 rank 约发送 0.427 GB DP 梯度和 4.228 GB EP 数据，两者的字节交点约在 25.85 token/rank。按同样的有效带宽和完全串行传输折算，字节多的一方占用链路更久。不同链路时，时间交点应乘以 $B_{\rm EP}/B_{\rm DP}$；实际时延还取决于分桶启动、带宽竞争和重叠。提高并行度前应先检查专家映射、热点和每个域的本地有效带宽。

<iframe src="images/lab-moe.html" title="MoE 适配策略、覆盖率与并行通信" loading="lazy" style="width:100%;height:1000px;border:0"></iframe>

在 GDN、线性注意力和 SSM 混合模型里，同样要按实际执行路径选择目标。门控投影、衰减、输入混合和输出映射的作用不同；一个低秩增量进入递推状态后会影响后续位置。训练按块保存或重算状态，代价也不同于单步推理的持久状态。冻结状态更新相关权重时，若其输入包含较早 Adapter 的输出，梯度仍须跨越该递推路径。

## 多模态大模型微调

多模态训练的第一步是找到错误出现的位置。看不见细粒度信息、视觉与词义对齐错误、看懂但无法按指令推理，分别指向编码器、连接器和联合 Backbone。

### 感知、对齐、推理与输出头

典型 VLM 对图像 $I$ 先计算 $z_v=E_v(I;\theta_v)$、$h_v=P(z_v;\theta_p)$，再令 $y=F([h_v,h_t];\theta_\ell)$。@fig-peft-vlm 将图像/视频、音频和文本分开进入各自表示模块。前两路经过跨模态 Connector，文本 Embedding 直接进入 Backbone。下方的 Text Head、Media Decoder 和 Action Head 是不同输出任务的接口，更新其中一条分支即可改变对应输出行为。

![多模态输入、编码、连接器、Backbone 和任务输出头](images/multimodal-path.svg){#fig-peft-vlm}

LLaVA [[33]](#ref-33) 使用视觉语言投影连接编码器与 LLM，BLIP-2 [[34]](#ref-34) 通过 Q-Former 向冻结的视觉和语言基座传递特征。Projector-only 适用于现有视觉特征能表达任务要素、主要缺少兼容语言表示的情况。Encoder-only 可针对新传感器、分辨率或领域纹理改善感知，但语言端若不适配，表示尺度或语义可能漂移。LLM-only 更直接地改变联合推理或输出格式。常见混合写法为

$$
(\Delta\theta_v,\Delta\theta_p,\Delta\theta_\ell)
=(0,\Delta W_p,\{s_jB_jA_j\}_{j\in\mathcal J_\ell}),
$$

其中 $\Delta W_p$ 代表连接器上无低秩约束的可训练增量。若新任务要求从原始输入中提取此前被压掉的信号，可把 Encoder 上游的视觉层或音频时序层也纳入适配，并在独立的感知任务上验证效果。

原生多模态 Transformer 可能早期融合多模态 token，或者用独立的 Cross-Attention 重复取用媒体特征。模态专用 Adapter 可围绕感知和输出，联合层的共享 Adapter 则承载跨模态推理。Omni 的音频输出还涉及 Talker、Codec 与时序对齐，不能只优化文本头。VLM 的 MoE 路由还要分别观测文本、图像和视频 token 的专家负载。VLA 中可将低秩更新放入视觉语言骨干、同时独立训练动作投影或策略头，例如 OpenVLA [[35]](#ref-35) 与 $\pi_0$ [[36]](#ref-36) 展示了不同动作表示；世界模型或 JEPA 则可在冻结感知表示后适配预测器或 Latent Dynamics，以目标任务的时序误差评估。

### 模态 Token、冻结边界与缓存

设 $T_{\rm total}=T_{\rm text}+T_{\rm image}+T_{\rm video}+T_{\rm audio}$。对宽高 $H,W$、Patch 边长 $p$ 和空间合并边长 $m$，逐帧视觉编码产生 $\lceil H/p\rceil\lceil W/p\rceil$ 个 Patch，按二维网格各自向上补齐后合并得到 $\lceil H/(pm)\rceil\lceil W/(pm)\rceil$ 个位置。时序压缩后的视频帧数乘到这个位置数上。音频位置数由帧移和编码器下采样决定。Qwen2.5-VL [[37]](#ref-37) 的动态分辨率与视频时间位置设计说明，批处理还需对齐网格和时间信息。按真实 token 长度与模态分桶、用明确的样本边界做 Packing，可避免 padding 放大激活与注意力成本。

若输入预处理、采样帧及编码器在训练中固定，可以预计算连接器输入，并在每次前向从缓存读入。编码器参与训练时，固定缓存无法为它提供依赖当前权重的梯度；随机增强如果发生在缓存之前也需要新的缓存键或在线计算。只训练 Projector 时，LLM 仍须把梯度传回媒体位置，冻结整个 LLM 也要根据这条路径保存或重算激活。

下面用简化的 LLMSys-VLM 演示这一差异。教材算例取 32 层、宽 2048 的逐帧 ViT（教学版使用 SwiGLU），Patch 14，连接器为 $2048\rightarrow4096\rightarrow6144$，Dense 50B Backbone，文本 1024 token，关闭 N-gram。默认 448 px 静态图像产生 1024 个 Patch，$2\times2$ 合并后产生 256 个媒体位置。连接器约 33.55M 参数，和 Rank 64 主干 LoRA 联合约 721.81M；每层存一份 BF16 边界隐藏态，Backbone 边界约 1.01 GB。将帧数改为 16，媒体位置变为 4096，Backbone 边界约为 4.03 GB，Gated GQA 中的全因果位置对约增加 16 倍。GDN 的块内与递推计算遵循另一条成本曲线。

<iframe src="images/lab-vlm.html" title="VLM 视觉序列、感知侧冻结与计算" loading="lazy" style="width:100%;height:850px;border:0"></iframe>

同一输入从冻结 Encoder 改为联合训练，实验会额外计入 ViT 边界激活和视觉反向。把组内池化从 $2\times2$ 提到 $4\times4$ 会降低 Backbone 的注意力和激活成本，预合并的视觉 Encoder 工作量保持原尺度。若主要错误来自模型忽略小物体，验证时可以固定编码器，比较不同合并率的感知准确率与资源成本。

## Diffusion 与 Flow 模型微调

生成模型的微调可以改变内容分布、主体身份、条件响应和时空一致性。先确定预测目标和条件注入的路径，才能选择有效的更新位置，并估计一次训练或在线采样需要执行多少次生成网络。

### 从下一 Token 到噪声和速度场

自回归 LLM 对序列优化 $\mathcal L_{\rm AR}=-\sum_i\log p_\theta(x_i\mid x_{<i})$。Latent Diffusion [[38]](#ref-38) 先把图像或视频编码成 $z_0$，再采样时间步 $t$ 和噪声 $\epsilon$，按给定噪声日程构造 $z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\epsilon$。采用噪声预测时，

$$
\mathcal L_{\rm Diff}=\mathbb E_{z_0,c,t,\epsilon}\big[\|\epsilon-\epsilon_\theta(z_t,t,c)\|_2^2\big].
$$

Flow Matching [[39]](#ref-39) 直接拟合概率路径的速度场。例取从噪声 $z_a$ 到数据 latent $z_b$ 的直线条件路径 $z_t=(1-t)z_a+tz_b$，目标 $u_t=z_b-z_a$。采样 $t$ 后优化

$$
\mathcal L_{\rm Flow}=\mathbb E_{z_a,z_b,c,t}\big[\|u_t-v_\theta(z_t,t,c)\|_2^2\big].
$$

推理则从噪声出发，用数值求解器沿模型速度积分。不同检查点可能用相反的时间方向、不同的噪声参数化或损失权重，训练时必须和基座调度一致。三类目标都可以使用相同的更新机制 $\theta=\theta_0+g(\phi)$，其中线性投影可取 $W'=W_0+sBA$。离散 Diffusion LLM 如 LLaDA [[40]](#ref-40) 采用被掩蔽 token 上的去噪学习，需要配合其离散腐蚀和迭代解码，不能套用连续 latent 上的平方损失。

### 结构、条件与个性化

U-Net 的下采样、上采样、跳连和 Cross-Attention 可分别承载空间纹理与文本条件。卷积 Adapter 要按卷积核张量拆分，例如 $k\times k$ 降秩卷积接 $1\times1$ 升维卷积时，参数量为 $rk^2C_{\rm in}+rC_{\rm out}$。LoCon 把低秩支路用于卷积，LoHa 与 LoKr 则用 Hadamard 或 Kronecker 结构组织增量，参数预算与有效秩不能直接用两个线性因子公式套算。

DiT [[41]](#ref-41) 以 latent Patch 为 token，Attention、MLP 和时间/条件投影均可独立适配。Stable Diffusion 3 的 MMDiT [[42]](#ref-42) 给文本和视觉流使用各自的权重，再在注意力中联合交互。@fig-peft-dit 的左路从训练样本得到 latent，中间路提供随机时间和噪声，右路编码文本条件；底部损失只对本次选择的噪声或速度目标计算。更新 Attention 影响 token 与条件的交互，更新 MLP 进一步改变局部通道表示。Video LoRA 还需考虑时间注意力、帧间一致性和运动生成能力所在的位置。

![从样本、噪声和文本条件到 DiT/MMDiT 监督损失](images/dit-path.svg){#fig-peft-dit}

DreamBooth [[43]](#ref-43) 用少量主体示例把唯一标识与主体绑定，并用类别先验保持降低对几张样例的过拟合。它描述个性化训练数据和目标，可用 Full FT 或 LoRA 实现。Textual Inversion [[44]](#ref-44) 将增量集中在可训练概念 Embedding；模型可表达的概念受文本空间和基座生成能力限制。ControlNet [[45]](#ref-45) 把边缘、深度或姿态条件经过额外网络送入冻结基座，零初始化连接使初始残差接近零。IP-Adapter [[46]](#ref-46) 让图像参考特征经独立条件投影与注意力支路注入，不占用已有文本条件的同一投影。多 Adapter 同时使用时应测试条件冲突和组合权重。

### 视频时空规模与在线采样

视频 latent 的长度由时间和空间同时决定。若 $F_l,H_l,W_l$ 能整除 Patch 尺寸 $p_t,p_h,p_w$，则 $N_l=(F_l/p_t)(H_l/p_h)(W_l/p_w)$。不能整除时，按每轴向上补齐。冻结 VAE 与 Text Encoder 且预处理确定时，可以缓存 latent 和条件特征，每次训练再采样噪声与时间步。视频裁剪、增强或文本条件策略变动时，要匹配缓存键，联合适配 VAE 或 Text Encoder 时则回到动态图。

对由 $t$ 帧 latent、每帧 $n$ 个空间位置和 $c$ 个条件位置构成的生成网络，联合全局 Attention 每层有 $(tn+c)^2$ 个位置对。一个教学时空分解块可以先做每帧空间注意力，再在相同空间位置做时间注意力，视觉对数由 $(tn)^2$ 变为 $tn^2+nt^2$。实验为分解块另保留 $2ctn+c^2$ 个条件交互对。它按每对 $4d$ FLOPs 估算 QK 与概率值乘法，按统一投影预算比较注意力结构。真实实现还要计分解引入的额外投影和调度。高效 Attention 内核可以分块避免显式存储完整分数矩阵，残差、QKV、FFN、时空状态及 LoRA 分支激活仍需核算。

如 @fig-peft-genrl 所示，左路一次监督更新从已有 latent 抽一个或少数时间步，通过损失反向即可。右路的在线 RL 首先从噪声采样完整轨迹，再用奖励组织策略更新。DDPO [[47]](#ref-47) 把采样看成多步决策并优化奖励，Flow-GRPO [[48]](#ref-48) 在流式生成采样上构造组内奖励信号，DiffusionNFT [[49]](#ref-49) 用在线生成和奖励选取训练信号，再通过前向加噪目标更新。已有成对偏好数据时，Diffusion-DPO [[50]](#ref-50) 可以直接使用离线样本。静态偏好对也有准备成本，在线 RL 的临界资源则包含轨迹生成、奖励、参考策略计算和训练反向。

![监督微调的随机时间步与在线生成 RL 的多步轨迹](images/generation-rl.svg){#fig-peft-genrl}

设每个条件生成 $G$ 个候选、每个候选评估 $J$ 次网络、每次使用 $C$ 条条件分支，则采样网络的主要工作量为 $GJC F_{\rm fwd}$。求解器一步可能评估多次网络，实验直接按网络评估次数计。默认取 120 帧、$512\times512$、时间压缩 4、空间压缩 8、latent Patch 为 $1\times2\times2$，得到 30,720 个 latent 位置；再拼接 256 个条件位置。简化 DiT 使用 40 层、宽 6144、MLP 中间宽 18432，秩 64 的 Attention 和 MLP LoRA 共约 251.66M 参数。一次监督更新估算 4.75 PFLOPs，30 次网络评估的单候选在线采样约 56.83 PFLOPs，后者仍需另加训练和奖励开销。

<iframe src="images/lab-dit.html" title="DiT 视频 Token、全局或分解注意力、监督与采样算力" loading="lazy" style="width:100%;height:850px;border:0"></iframe>

在默认分辨率下切换到时空分解，每层位置对从约 960M 降为约 48M。提高候选数量或使用双分支 CFG 进一步线性放大采样成本，即使 Adapter 参数保持不变。图中共享投影预算用于解释成本，实际部署应结合单步延迟、采样质量、输入时空分布和推理批调度测量。

## 能力适配与动态部署

如果同一基座要服务多个领域、Agent 和用户，每个任务的结束点从保存一个检查点变成管理一组可运行的增量。参数高效策略必须同时回答训练、Rollout 和 Serving 如何取用版本，以及切换时哪些中间状态可以复用。

### 从 SFT、DPO 到在线强化学习

SFT 用目标答案的 token 损失更新 Adapter，DPO 用偏好对相对于参考策略的 log-prob 差值更新同一组参数。在线 RL 则先由策略采样生成，再对奖励产生的更新求梯度。Reasoning RL 或 RLVR 可对长推理、代码测试等使用可验证奖励；Agentic RL 还要计工具调用、环境等待、失败重试和多轮采样。Adapter 减轻策略参数及梯度的状态负担，对 rollout 的 decode、KV 和奖励开销应分项估计。

策略和参考模型可从一个基座派生。例如参考等于原基座时，训练进程可用禁用 Adapter 的路径计算参考；参考若来自 SFT Adapter，则需固定保存那一版的增量并显式选择。同卡能否物理复用基座、分布式是否需要独立副本，都受运行时与并行拓扑约束。Rollout Worker 应一次加载完整的 Adapter 版本及对应配置，由请求绑定策略版本，确保记录的 log-prob 与本次采样权重一致。对采用旧策略采样的算法，版本标识还要和校正或样本丢弃逻辑一起检查。低秩同步有成本优势，及时同步、重分片和版本切换依然具有独立开销。

### 学习容量、遗忘与组合

关键任务可先固定训练数据、Tokenizer、评估集与质量门槛，比较多个 Rank、目标模块和 Full FT，在相同 token 预算与达到阈值所需步数上分别评估。有限更新空间往往更适合引出已有能力、学习局部领域行为或实现任务格式。若需要改变多层表示、补充大量训练知识或覆盖分布很广的数据，低秩方法可能受容量限制。《LoRA Learns Less and Forgets Less》 [[51]](#ref-51) 在其持续学习实验中观测到任务学习与基准能力保留的取舍，不能仅凭基座权重冻结保证启用 Adapter 时不发生行为退化。保留旧 Adapter、回放旧任务及为能力维持独立评估集，能定位问题来自基座升级还是能力增量冲突。

可把切换、静态组合和动态路由写为

$$
W'=W_0+\Delta W_i,\qquad
W'=W_0+\sum_i\lambda_i\Delta W_i,\qquad
y=W_0x+\sum_i g_i(x)s_i B_iA_i x.
$$

切换按请求选一个增量；静态组合在固定系数下可以合并，$\operatorname{rank}(\sum_i\lambda_i\Delta W_i)\le \sum_i r_i$；输入相关的路由需要在执行中使用门控。精确形成固定线性和时，可以拼接 $B_i$ 并纵向堆叠 $A_i$，直接分别相加两个因子会产生交叉项。LoRAHub [[52]](#ref-52) 在少样本数据上寻找适配组合，MoLE [[53]](#ref-53) 使用输入相关的分层组合。Model Soup、Task Arithmetic、TIES [[54]](#ref-54) 与 DARE [[55]](#ref-55) 分别涉及模型平均、增量算术、符号冲突处理、随机裁剪与重缩放；将它们用于 Adapter 时应先核对基座、权重坐标和合并表示，再评估目标能力之间的干扰。

### 多租户服务与前缀缓存

@fig-peft-serving 上排的领域、Agent 和用户 Adapter 独立管理。中间管理器按请求完成 Load、Switch、Merge 或 Route，下方 Training、RL Rollout、Serving 共用基座标识。物理权重能否复用取决于副本与设备布局。请求应关联基座版本、Tokenizer、目标层、Rank、Scaling、量化与 Adapter 版本，否则同名增量可能得到不同预测。端侧设备也可采用这一契约，下载能力增量并保留可切换的策略版本。

![共享基座上的训练、Rollout 与多 Adapter 服务](images/adapter-serving.svg){#fig-peft-serving}

Punica [[56]](#ref-56) 和 S-LoRA [[57]](#ref-57) 的服务设计把同一基座的请求并入批次，按请求或 token 聚合低秩算子、加载或分页不同 Adapter。适配请求越分散，冷加载、显存缓存、分桶效率和尾延迟越重要。若在激活前整个因果前缀走相同基座路径，则可以复用已有基座 KV。Activated LoRA [[58]](#ref-58) 通过调用序列建立这一边界。如 @fig-peft-alora 所示，触发串之前使用基座，匹配触发串后从其起点应用 Adapter。触发串及之后产生的缓存取决于所用增量。复用前缀还要求 token、位置、Mask、基座版本及实现兼容，不能仅凭文本内容相同复用缓存。

![Activated LoRA 的调用边界与可复用基座前缀](images/alora-cache.svg){#fig-peft-alora}

对 $N$ 项能力，设完整基座权重大小为 $S_0$、单个 Adapter 大小为 $S_A$、基座保留一个副本。独立交付需 $NS_0$，共享需 $S_0+NS_A$，严格省空间时 $N>S_0/(S_0-S_A)$，前提为 $S_A<S_0$。存储实验默认保留 50B 取整示例，BF16 基座为 100 GB、每个 Rank 64 Adapter 为 0.50 GB，100 项能力时分别为 10.00 TB 和 150.0 GB，相差约 66.7 倍。切换到冻结规格可得到基于 50.42B 参数的结果；秩变化时用线性比例，算例假设目标模块固定。以 25 GB/s 加载单个 0.50 GB Adapter 的理想传输时间为 20 ms，排队、解码首轮和同步另计。

<iframe src="images/lab-serving.html" title="共享基座与独立模型的权重存储和加载量" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

这一曲线可以反过来做服务容量设计。将常用增量驻留设备，冷 Adapter 放主机或存储层，按实测命中分布检查 P99；不断加载基座副本的服务拓扑则要把每个副本计入常驻预算。在线采用 per-request Adapter 时，还需权衡保持独立分支带来的计算与调度开销，以及合并后牺牲的切换能力。

## 总结与思考

参数高效微调先根据学习信号定位目标能力，再在承担该能力的模块里选择足够的更新空间。LoRA 缩小可训练权重，却仍要在冻结基座中传播梯度；QLoRA 压缩权重后，长序列可使激活成为新的容量约束；MoE 的专家存储、单 token 激活和 EP 通信也遵循不同尺度。多模态和生成任务还需要分别控制感知 token、时空结构与采样次数。确定微调方案时，可以固定一组质量与资源目标，先复算参数、FLOPs、状态与链路，再用有代表性的训练和服务工作点测量吞吐、质量、遗忘与加载时延。若参数预算已经放宽、目标模块也覆盖充分，仍达不到学习门槛，就应比较部分全参数更新和 Full FT 的增益；若质量达标且能力需要频繁更新或切换，独立 Adapter 的交付成本会成为决定部署形态的依据。

可以用三个反事实检查预算是否合理。只提高 Rank，哪些曲线应保持近似不变？MoE 的 Top-$k$ 翻倍且专家选择不变，为什么总可训练参数不变而 EP 字节会增长？固定 Adapter 参数和视频长度，将采样评估次数翻倍时，为什么监督微调的单步成本维持原值而在线生成成本增加？

## 参考与引用

1. []{#ref-1}**原始论文** Armen Aghajanyan 等，[Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)，ACL-IJCNLP 2021，arXiv:2012.13255
2. []{#ref-2}**原始论文** Elad Ben-Zaken 等，[BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models](https://arxiv.org/abs/2106.10199)，ACL 2022，arXiv:2106.10199
3. []{#ref-3}**原始论文** Neil Houlsby 等，[Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)，ICML 2019，arXiv:1902.00751
4. []{#ref-4}**原始论文** Brian Lester 等，[The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691)，EMNLP 2021，arXiv:2104.08691
5. []{#ref-5}**原始论文** Xiang Lisa Li、Percy Liang，[Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190)，ACL-IJCNLP 2021，arXiv:2101.00190
6. []{#ref-6}**原始论文** Haokun Liu 等，[Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638)，NeurIPS 2022，arXiv:2205.05638
7. []{#ref-7}**原始论文** Edward J. Hu 等，[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)，ICLR 2022，arXiv:2106.09685
8. []{#ref-8}**开源源码** Hugging Face，[peft/src/peft/tuners/lora/model.py at v0.15.2](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/lora/model.py#L801-L827)，v0.15.2
9. []{#ref-9}**官方文档** Hugging Face，[LoRA](https://huggingface.co/docs/peft/main/en/package_reference/lora)
10. []{#ref-10}**原始论文** Qingru Zhang 等，[AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512)，ICLR 2023，arXiv:2303.10512
11. []{#ref-11}**原始论文** Damjan Kalajdzievski，[A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732)，arXiv:2312.03732
12. []{#ref-12}**原始论文** Shih-Yang Liu 等，[DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)，ICML 2024，arXiv:2402.09353
13. []{#ref-13}**原始论文** Soufiane Hayou 等，[LoRA+: Efficient Low Rank Adaptation of Large Models](https://arxiv.org/abs/2402.12354)，ICML 2024，arXiv:2402.12354
14. []{#ref-14}**原始论文** Fanxu Meng 等，[PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948)，arXiv:2404.02948
15. []{#ref-15}**原始论文** Fabian Paischer 等，[Parameter Efficient Fine-tuning via Explained Variance Adaptation](https://arxiv.org/abs/2410.07170)，arXiv:2410.07170
16. []{#ref-16}**原始论文** Shaowen Wang 等，[LoRA-GA: Low-Rank Adaptation with Gradient Approximation](https://arxiv.org/abs/2407.05000)，arXiv:2407.05000
17. []{#ref-17}**原始论文** Dawid J. Kopiczko 等，[VeRA: Vector-based Random Matrix Adaptation](https://arxiv.org/abs/2310.11454)，ICLR 2024，arXiv:2310.11454
18. []{#ref-18}**原始论文** Zeju Qiu 等，[Controlling Text-to-Image Diffusion by Orthogonal Finetuning](https://arxiv.org/abs/2306.07280)，NeurIPS 2023，arXiv:2306.07280
19. []{#ref-19}**原始论文** Weiyang Liu 等，[Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization](https://arxiv.org/abs/2311.06243)，ICLR 2024，arXiv:2311.06243
20. []{#ref-20}**原始论文** Vladislav Lialin 等，[ReLoRA: High-Rank Training Through Low-Rank Updates](https://arxiv.org/abs/2307.05695)，ICLR 2024，arXiv:2307.05695
21. []{#ref-21}**技术报告** John Schulman 等，[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)，2025，DOI 10.64434/tml.20250929
22. []{#ref-22}**原始论文** Tim Dettmers 等，[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)，NeurIPS 2023，arXiv:2305.14314
23. []{#ref-23}**原始论文** Yixiao Li 等，[LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models](https://arxiv.org/abs/2310.08659)，ICLR 2024，arXiv:2310.08659
24. []{#ref-24}**原始论文** Longteng Zhang 等，[LoRA-FA: Efficient and Effective Low Rank Representation Fine-tuning](https://arxiv.org/abs/2308.03303)，arXiv:2308.03303
25. []{#ref-25}**原始论文** Tim Dettmers 等，[8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861)，ICLR 2022，arXiv:2110.02861
26. []{#ref-26}**原始论文** Jiawei Zhao 等，[GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection](https://arxiv.org/abs/2403.03507)，ICML 2024，arXiv:2403.03507
27. []{#ref-27}**原始论文** Rui Pan 等，[LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning](https://arxiv.org/abs/2403.17919)，arXiv:2403.17919
28. []{#ref-28}**官方文档** NVIDIA，[Batch-invariant MXFP8, MXFP4 and NVFP4 quantization](https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize)
29. []{#ref-29}**官方文档** Hugging Face，[Hugging Face Jobs](https://huggingface.co/docs/diffusers/en/training/jobs)
30. []{#ref-30}**原始论文** Andrea Manzoni，[MoE-Sieve: Routing-Guided LoRA for Efficient MoE Fine-Tuning](https://arxiv.org/abs/2603.24044)，arXiv:2603.24044
31. []{#ref-31}**原始论文** Zhentao Tan 等，[From Experts to Sub-experts: Fine-grained Parameter-Efficient Fine-Tuning for MoE LLMs](https://arxiv.org/abs/2609.25655)，arXiv:2609.25655
32. []{#ref-32}**原始论文** Minglei Li 等，[An Empirical Study of Parameter-Efficient Fine-Tuning for Mixture-of-Experts LLMs](https://arxiv.org/abs/2610.26370)，arXiv:2610.26370
33. []{#ref-33}**原始论文** Haotian Liu 等，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)，NeurIPS 2023，arXiv:2304.08485
34. []{#ref-34}**原始论文** Junnan Li 等，[BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)，ICML 2023，arXiv:2301.12597
35. []{#ref-35}**原始论文** Moo Jin Kim 等，[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)，arXiv:2406.09246
36. []{#ref-36}**原始论文** Kevin Black 等，[$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)，arXiv:2410.24164
37. []{#ref-37}**原始论文** Shuai Bai 等，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)，arXiv:2502.13923
38. []{#ref-38}**原始论文** Robin Rombach 等，[High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)，CVPR 2022，arXiv:2112.10752
39. []{#ref-39}**原始论文** Yaron Lipman 等，[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)，ICLR 2023，arXiv:2210.02747
40. []{#ref-40}**原始论文** Shen Nie 等，[Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)，arXiv:2502.09992
41. []{#ref-41}**原始论文** William Peebles、Saining Xie，[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)，ICCV 2023，arXiv:2212.09748
42. []{#ref-42}**原始论文** Patrick Esser 等，[Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206)，ICML 2024，arXiv:2403.03206
43. []{#ref-43}**原始论文** Nataniel Ruiz 等，[DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242)，CVPR 2023，arXiv:2208.12242
44. []{#ref-44}**原始论文** Rinon Gal 等，[An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion](https://arxiv.org/abs/2208.01618)，arXiv:2208.01618
45. []{#ref-45}**原始论文** Lvmin Zhang 等，[Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)，ICCV 2023，arXiv:2302.05543
46. []{#ref-46}**原始论文** Hu Ye 等，[IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721)，arXiv:2308.06721
47. []{#ref-47}**原始论文** Kevin Black 等，[Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301)，ICLR 2024，arXiv:2305.13301
48. []{#ref-48}**原始论文** Jie Liu 等，[Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470)，arXiv:2505.05470
49. []{#ref-49}**原始论文** Kaiwen Zheng 等，[DiffusionNFT: Online Diffusion Reinforcement with Forward Process](https://arxiv.org/abs/2509.16117)，arXiv:2509.16117
50. []{#ref-50}**原始论文** Bram Wallace 等，[Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908)，CVPR 2024，arXiv:2311.12908
51. []{#ref-51}**原始论文** Dan Biderman 等，[LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)，arXiv:2405.09673
52. []{#ref-52}**原始论文** Chengsong Huang 等，[LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition](https://arxiv.org/abs/2307.13269)，arXiv:2307.13269
53. []{#ref-53}**原始论文** Xun Wu 等，[Mixture of LoRA Experts](https://arxiv.org/abs/2404.13628)，ICLR 2024，arXiv:2404.13628
54. []{#ref-54}**原始论文** Prateek Yadav 等，[TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708)，NeurIPS 2023，arXiv:2306.01708
55. []{#ref-55}**原始论文** Le Yu 等，[Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099)，arXiv:2311.03099
56. []{#ref-56}**原始论文** Lequn Chen 等，[Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547)，MLSys 2024，arXiv:2310.18547
57. []{#ref-57}**原始论文** Ying Sheng 等，[S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)，MLSys 2024，arXiv:2311.03285
58. []{#ref-58}**原始论文** Kristjan Greenewald 等，[Activated LoRA: Fine-tuned LLMs for Intrinsics](https://arxiv.org/abs/2504.12397)，arXiv:2504.12397
