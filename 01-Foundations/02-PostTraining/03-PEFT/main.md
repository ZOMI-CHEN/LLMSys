<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 参数高效微调

::: {.source-credit}
By: 李亚鹏, ZOMI
:::

给同一个 50B 模型加一项设备诊断能力，显存只够保存一部分训练状态。把低秩分支从查询和值投影扩到主干线性层，可训练参数会变为原来的约 7.5 倍。每个 Token 的训练计算也会增加这么多吗？先找出梯度必须经过哪些矩阵，再决定把有限的参数放在哪里。

## 参数更新与适配位置

参数高效微调（PEFT）把训练预算集中在少量参数上。沿 @fig-peft-methods 从左向右看，先找优化器要写回的绿色模块，再看输入到输出之间多了哪些计算。全量微调（Full FT）更新整个模型。选择性更新可以只放开输出层，此时损失只需要输出层的输入特征，冻结的主干可以只做前向。

![四种更新方式。第三栏并列示意两种插入位置，第四栏的低秩分支与目标线性层并行。](images/peft-methods.png){#fig-peft-methods}

瓶颈 Adapter 在层内把隐藏态降维，经非线性变换再升维，加回残差路径。Prefix Tuning 给每层注意力额外提供一段可学习的 K/V，原查询会同时读取前缀和正文，注意力的键长随之增加。这两种插入方式可以单独使用。LoRA [[1]](#ref-1) 则在目标线性层旁加一条低秩分支，训练后可把线性增量合回原矩阵。

估计模型对某个任务的内在维度时，可以在全局参数空间中寻找能达到指定性能的低维子空间，考察需要多少个自由度。一次参数扰动可以同时改变许多矩阵。LoRA 的秩只约束某一块权重增量的行列空间。即使任务需要的全局自由度很少，也推不出每层都该用同一个秩。

## LoRA 的计算图与目标矩阵

设备诊断的答案由最后一层给出，最早的适配分支却可能在第一层。两者之间的冻结层需要把损失对输入的梯度继续传回去。

### 冻结矩阵为什么仍要反向计算

沿 @fig-peft-backward 的虚线从输出读回输入。左侧要用输入和输出梯度形成 $dW_0$。右侧省去这个外积，但基座和低秩分支各自对 $dx$ 有一份贡献，两份相加才能得到前一层需要的梯度。

![Full FT 与 LoRA 的反向路径。右侧保留 $W_0^\mathsf{T}g$，优化器只接收 $dA$ 和 $dB$。](images/lora-backward.png){#fig-peft-backward}

采用列向量记法，输入为 $x\in\mathbb R^{d_{\rm in}}$，冻结基座为 $W_0\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$，设 $A\in\mathbb R^{r\times d_{\rm in}}$、$B\in\mathbb R^{d_{\rm out}\times r}$。训练前向可写成

$$
z=Ax,\qquad y=W_0x+sBz,\qquad s=\frac{\alpha}{r}.
$$

由 $P_L=r(d_{\rm in}+d_{\rm out})$ 与 $P=d_{\rm in}d_{\rm out}$ 得参数比例 $\rho=P_L/P$，等宽方阵化简为 $2r/d$。实际代码常用行向量批量，乘法顺序转置。初始化通常令 $A$ 随机、$B=0$，使初始有效权重与基座相同。若启用 Adapter Dropout，通常在训练时先对低秩分支的输入应用掩码，推理时关闭。

令 $g=\partial\mathcal L/\partial y$，对 $y$ 做微分。$\mathrm dy$ 中的参数项为 $s(\mathrm dB)Ax+sB(\mathrm dA)x$，输入项为 $(W_0+sBA)\mathrm dx$。将其与 $g$ 做内积，得到

$$
\frac{\partial\mathcal L}{\partial B}=s\,g z^\mathsf{T},\qquad
\frac{\partial\mathcal L}{\partial A}=s\,B^\mathsf{T}g x^\mathsf{T},\qquad
\frac{\partial\mathcal L}{\partial x}=W_0^\mathsf{T}g+sA^\mathsf{T}B^\mathsf{T}g.
$$

这三项分别给出两个低秩因子的参数梯度和向前一层传递的输入梯度。最后一式里的 $W_0^\mathsf{T}g$ 正是冻结层要做的大矩阵乘。只要更早的模块需要梯度，就不能把这条路径截断。如果首个可训练模块之前的整个前缀都冻结，那个前缀才可以只做前向。

一个线性层的前向、输入梯度、权重梯度分别约为 $2P$ FLOPs/token。忽略重算、非线性、通信等成本，Full FT 约为 $6P$，冻结基座且需要输入梯度时约为 $4P$，LoRA 双因子的训练开销为 $6P_L$。当 $P_L/P\rightarrow 0$，该线性层的计算比趋近 $2/3$。例如 $d=6144,r=64$ 时，方阵 Adapter 只有约 2.08% 的参数，线性训练计算仍约为 Full FT 的 68.75%。此比例也给出理想盈亏边界 $P_L<P/3$，超过该值时低秩分支的训练开销抵消节省的权重梯度算术量。

### 第一次更新落在哪个因子上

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

这里 $z=0.2\times0.5-0.4=-0.3$。若从 $B=0$ 开始，$sBz=0$，首次前向恰好输出基座的两个数。取 $g=(1,-1)^\mathsf T$，首次反传时 $B^\mathsf T g=0$，所以 $dA=0$，而 $dB=2gz=(-0.6,0.6)^\mathsf T$。只要 $z$ 和 $g$ 非零，单样本的 $dB$ 就可以启动学习。若两个因子都置零，两条参数梯度都会消失。

[配套校验程序](images/check-peft.mjs) 在同一工作点对 $A$、$B$ 和 $x$ 做中心差分，并核对显式双分支与合并后一次 GEMM 的输出。这样可以在引入 GPU kernel、量化与并行之前，先定位矩阵方向、缩放和合并误差。

保持目标矩阵不变时，还可以改变分支的缩放、预算分配和参数化。下表中的方向按输出通道逐行归一化，对应本文的列向量记法。

|方法|改变了什么|对照时要控制的量|
|---|---|---|
|rsLoRA [[4]](#ref-4)|把 $\alpha/r$ 换成 $\alpha/\sqrt r$，减缓升秩时缩放系数的下降|目标层、学习率搜索范围|
|AdaLoRA [[3]](#ref-3)|按重要性裁剪奇异分量，让不同矩阵获得不同有效秩|总参数预算与裁剪进度|
|DoRA [[7]](#ref-7)|单独学习幅值，以 $W_0+BA$ 归一化后的方向更新权重|归一化开销与峰值显存|
|PiSSA [[5]](#ref-5)、LoRA-GA [[6]](#ref-6)|分别利用主奇异分量、初始梯度选择起点|起始有效权重与训练步数|

### 50B 的目标矩阵怎样计数

LLMSys-50B 的 64 层由 48 层 GDN 与 16 层 Gated GQA 构成。GDN 的 $Q,K,V$ 合并投影输出宽度为 $2K+U=12288$，其余可适配线性投影含输出门控、两个宽为 64 的控制投影和输出投影。Gated GQA 的 Q 与输出门控可合封为 16384 宽，K、V 各 1024，O 的输入宽 8192。两类层都有三块 $6144\leftrightarrow 30720$ 的 SwiGLU 矩阵。给融合 QKV 整块挂一个 Adapter 与分别修改 Q/V 切片是两个参数化方案，后者需要支持切片的实现。下表的 Q/V 使用独立因子，Q 门控保持冻结。

比较 @fig-peft-targets 前两行。整块投影共用一个 $A$，参数为 $r(6144+12288)$，K 行也能改变。只改 Q/V 时，两个分支各读一次 6144 维输入，合计 $r(6144+2048)+r(6144+8192)$。少改一个切片反而多了 $4096r$ 个参数，因为省下的 K 行比新增的输入因子小。

![适配块的边界决定因子数。Gated GQA 只选 Q/V 时跳过门控和 K，SwiGLU 的三个投影分别计数。](images/lora-targets.png){#fig-peft-targets}

把每个分支的输入、输出宽度相加，乘以秩和对应层数，得到下表的理论估算。Attention 全覆盖按融合块计，Q/V 行按独立切片计。

| 目标范围 | Rank 64 参数量 | 占冻结规格 Backbone | 主要可改变的路径 |
|---|---:|---:|---|
| Q/V 子矩阵 | 91.23 M | 0.181% | 查询与值表示 |
| Attention 投影 | 235.27 M | 0.467% | 含 GDN 门控与 Gated GQA 输出 |
| MLP | 452.98 M | 0.898% | SwiGLU 通道变换 |
| 主干线性投影 | 688.26 M | 1.365% | 上述 Attention 和 MLP 联合 |

参数量能否解释质量差异？@fig-peft-tml 横轴为训练步数，纵轴为测试集负对数似然（NLL），越低越好。左图红线的参数略多于黄色虚线，损失却更高。右图也能看到只改 Attention 与只改 MLP 的差距，但左图的参数预算不能套到右图的专家上。

![Thinking Machines Lab《LoRA Without Regret》图 4 [[17]](#ref-17)。Tulu3 指令微调，左为 Llama-3.1-8B（Attention Rank 256 约 0.25B，MLP Rank 128 约 0.24B），右为 Qwen3-30B-A3B-Base。](images/lora-without-regret-fig4.svg){#fig-peft-tml}

在这组实验中，联合覆盖的蓝线与只改 MLP 的曲线接近。设备诊断换了数据和架构，需要分别验证两个问题。增加同一矩阵的秩能否降低损失？把同样多的参数移到另一组矩阵又会怎样？

在这里，主干线性投影不计输入 Embedding、LM Head、N-gram 融合投影及卷积/归一化。应用到具体框架时，all-linear 的规则以 PEFT 文档 [[8]](#ref-8) 和模型实现为准。要学新增词或改变词表输出，可分别训练输入 Embedding 的指定行、LM Head 或带适配分支的整个投影。权重绑定的模型还要确认输入输出是否保持同权。窄门控的名义秩若超过输出维数，参数仍可增加，有效矩阵秩上限已饱和。

按[模型规格](../../../model-spec.md)的教学近似，主干线性层有约 47.35B 个参数。需要输入梯度时，把线性层开销写成 $4P+6P_L$。第一项约 189.4 GFLOPs/Token，两种方案都要支付。变化的是后面的低秩分支。

|Rank 64 工作点|可训练参数|按每参数 16 B 的分支状态|线性层 GFLOPs/Token|
|---|---:|---:|---:|
|只改 Q/V|91.23M|1.46 GB|189.95|
|覆盖主干线性投影|688.26M|11.01 GB|193.53|

从 Q/V 扩到主干，可训练参数变为 $688.26/91.23\approx7.54$ 倍，分支状态多约 9.55 GB。用表中舍入值计算，线性层 FLOPs 只增加 $(193.53-189.95)/189.95\approx1.88\%$（用未舍入的元素数计算为 1.886%）。试着在下面的实验里只切换目标矩阵。两条曲线的斜率不同，原因是冻结基座对参数增量的贡献为零，对计算的贡献却很大。

<iframe src="images/lab-dense.html" title="Dense LoRA 参数量和训练 FLOPs" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

第二组可以把 Q/V 的 Rank 固定为 64，令 MLP 的 Rank 为 13，后者有 $64\times3\times13\times(6144+30720)=92.01$ M 个参数，与 91.23 M 相差不到 1%。正式训练前逐层核验注入的模块、切片和因子形状，按去重后的可训练张量重新计数。两组的实测方法见本节末尾。

## QLoRA 与训练显存

即使分支很小，50B 基座按 BF16 保存也要约 101 GB。QLoRA [[2]](#ref-2) 把冻结权重压缩存储，计算时将近似值转换为浮点数。先看哪些状态常驻，再沿一层的计算看何时需要临时空间。

@fig-peft-qlora-paper 中绿色箭头表示梯度传播，蓝色箭头表示参数更新。LoRA 的绿色箭头仍然穿过冻结层，把误差信号送回更早的分支。QLoRA 进一步压缩基座，图右侧的分页优化器允许在显存压力较大时把部分状态移到主机，代价是额外的数据移动。

![Full FT、LoRA 和 QLoRA 的状态、梯度与分页数据流。Dettmers 等，论文图 1 [[2]](#ref-2)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/qlora-paper-fig1.png){#fig-peft-qlora-paper}

### 一次线性层计算中的三种精度

沿 @fig-peft-quant 上支路，每 64 个权重组成一块，以块内绝对值最大值为尺度，将归一化权重映射到 NF4 的 16 个非均匀代表值。每个权重只存 4 bit 索引。若尺度用 FP32，每个权重还要分摊 $32/64=0.5$ bit。

![QLoRA 的局部计算。上路按块恢复权重，下路用浮点因子计算增量，两路输出相加后共同影响损失。](images/qlora-linear.png){#fig-peft-quant}

双重量化先将一级尺度减去均值，用 8 bit 表示偏差，再让每 256 个一级尺度共用一个 FP32 二级尺度。忽略均值、码表、尾块填充和元数据，量化权重及其缩放常量平均占用

$$
\frac{4+8/64+32/(64\times256)}{8}
=0.515869\ldots\approx0.516\ \text{B/参数}
$$

计算时先恢复尺度，再查表并缩放，得到近似权重 $\widehat W_0$。以 BF16 计算为例，输出为 $\widehat W_0x+sB(Ax)$。反传仍需 $\widehat W_0^\mathsf T g$ 才能更新更早的分支，优化器只写回浮点 $A,B$。融合内核可以逐块使用反量化结果，若实现先展开整层，峰值还要容纳这份浮点副本。

### 长序列下哪些张量同时驻留

统一记 $M_{\rm train}=M_W+M_G+M_O+M_A+M_{\rm workspace}$。采用 BF16 模型权重和梯度各 2 byte、FP32 master 权重 4 byte、FP32 Adam 两个矩共 8 byte 的教学配置。令基座参数数目为 $P$、Adapter 参数数目为 $P_L$，则全模型聚合静态状态可估为

$$
M_{\rm Full,static}=16P,\qquad
M_{\rm LoRA,static}=2P+16P_L,\qquad
M_{\rm QLoRA,static}\simeq0.516P+16P_L.
$$

下面逐项列出 QLoRA 的预算。前三项对应上式的静态状态，后两项的峰值取决于执行顺序，不能简单相加各自的最大值。

|项目|聚合字节数或决定因素|
|---|---|
|权重 $M_W$|量化基座 $0.516P$ 加浮点分支 $2P_L$，保留高精度的层需单列|
|梯度 $M_G$|仅分支 $2P_L$，输入梯度随反向传播临时产生|
|优化器 $M_O$|主权重和两个矩共 $12P_L$，分页改变驻留位置|
|激活 $M_A$|保存的隐藏态、低秩中间量和反向所需张量，受序列长度与重算影响|
|工作区 $M_{\rm workspace}$|反量化缓冲、矩阵乘临时空间与通信缓冲|

取 $P_L/P=0.5\%$ 得到下表。这是十进制 GB 的 Backbone 口径，未假定所有状态驻留同一 GPU。N-gram 表若冻结并按 BF16 驻留主机，两模型各另占 160 GB 的主机容量，单 token 的逻辑查表量为 4096 byte。若要训练表，还需要按实际稀疏更新、状态与分片方式计算。

| Backbone | Full FT | LoRA | QLoRA 理想量化 |
|---|---:|---:|---:|
| LLMSys-50B | 806.67 GB | 104.87 GB | 30.05 GB |
| LLMSys-500B-A40 | 8022.16 GB | 1042.88 GB | 298.83 GB |

给定 microbatch 为 $B_\mu$、每条序列 $S$、隐藏宽度 $d$，只保留一份 BF16 检查点边界隐藏态时，教学模型为 $M_A^{\rm boundary}=2 B_\mu Sd\lceil L/c\rceil$，$c$ 为检查点间隔。默认 $B_\mu=1,S=8192,c=1$ 时，50B 边界激活为 6.44 GB。冻结权重从 BF16 改为 0.516 byte 可节省约 74.82 GB，这一份边界激活在约 95K token/序列达到同一量级。将 microbatch 提到 4，交点约降到 23.8K token。扩大检查点间隔会将曲线压低，但段内重算、峰值激活和 workspace 仍需实测。

<iframe src="images/lab-memory.html" title="不同微调方法的静态状态和长序列激活" loading="lazy" style="width:100%;height:740px;border:0"></iframe>

## MoE 的专家适配

若新术语在所有请求中都被误解，先测共享路径。若错误集中在路由到少数专家的领域样本上，再按路由频率选择专家分支。MoE-Sieve [[9]](#ref-9) 提供了基于路由筛选的例子。验收时按领域报告准确率和专家覆盖率，避免平均分掩盖长尾退化。

@fig-peft-moe 中每个 Token 都经过共享 Attention 和 Shared Expert。Router 读入 Attention 后的表示 $h$，选出集合 $T(h)$。忽略残差，输出为 $E_s(h)+\sum_{e\in T(h)}p_e(h)E_e(h)$。若输出梯度为 $g$，共享专家收到 $g$，入选专家收到 $p_e(h)g$。只有入选且挂了 Adapter 的路由专家才为这个 Token 产生分支参数梯度。冻结 Router 时，若门权重仍对输入可微，反传还要计入门权重对 $h$ 的导数。

![共享与路由路径。蓝色专家仍执行，绿色专家额外经过低秩分支，虚线表示汇合后的梯度返回共享主干。](images/moe-experts.png){#fig-peft-moe}

LLMSys-500B-A40 的每个专家包含三块 $6144\leftrightarrow 2176$ 矩阵，Rank 32 时每专家每层 $P_e=3\times32(6144+2176)=798720$。公共 Attention LoRA 本例只覆盖 DSA 五组主投影，按冻结规格的 Q/KV latent 和展开宽度分别计数，独立 Indexer、融合投影和 Embedding 均冻结。以下为 48 层合计的理论估算，单 token 列按均匀 Top-16 且含总是执行的共享分支。共享 A 的执行列按调用的因子元素计，不能拿它作持久存储量。

| 选用的更新位置 | 总可训练参数 | 单 Token 执行涉及的适配因子元素数 |
|---|---:|---:|
| Attention-only | 92.90 M | 92.90 M |
| Attention + Shared | 131.24 M | 131.24 M |
| Attention + Shared + 32 个路由专家 | 1358.07 M | 207.91 M |
| 32 个路由专家共享各投影的 $A$，公共分支同上 | 669.35 M | 207.91 M |
| Attention + Shared + 256 个路由专家 | 9945.91 M | 744.65 M |
| 上一行另加完整 Router 矩阵 | 10021.40 M | 820.15 M |

最后一行还计入全量训练的 Router 元素。每层从 256 个专家中选 16 个，若其中 32 个挂有分支且路由均匀，平均命中 $16\times32/256=2$ 个。于是持久参数约为 $131.23584+48\times32\times0.79872=1358.07$ M，执行列约为 $131.23584+48\times2\times0.79872=207.91$ M。真实训练按层记录每个专家接收的 Token 数 $n_e$，设适配集合为 $S$、原始 Token 数为 $N$，则命中率为 $\sum_{e\in S}n_e/(16N)$，每个 Token 的平均命中个数为 $\sum_{e\in S}n_e/N$。另查负载最高和最低的专家，识别拥塞与样本不足。

同一层的 32 个专家若逐投影共享 $A$，每层少存 $31\times32(2\times6144+2176)$ 个元素。表中仍按每次调用读取因子计数。若 Gate 和 Up 各自在分发前为同一输入算一次共享的 $Ax$，多个专家便能复用结果。Down 的输入已经过各自的非线性变换，通常仍要分开算。框架若将专家堆成三维参数，需核对 PEFT 的 `target_parameters` 和专家维度 [[8]](#ref-8)。

专家并行（EP）下，Dispatch 按路由把 Token 表示送到专家所在设备，Combine 将输出送回并加权合并，反向还要交换对应梯度。即使专家全部冻结，这些激活传输也可能保留。参数梯度同步发生在持有同一可训练参数副本的设备之间，例如同一专家的数据并行副本或跨 EP 复制的共享 $A$。在[路由与通信实验](images/lab-moe.html)中固定 Top-K，只改变适配专家数，就能分辨哪些字节随分支数变化。

## 多模态与生成模型的模块适配

表盘读数和视频生成都依赖条件信息。要判断信息在哪一步丢失，可以沿损失向前追踪梯度，再逐段改变可训练模块，观察哪一类错误随之减少。

### VLM 读错了表盘，还是填错了字段

用同一批设备照片做配对评测。先给原图和问题，再补充人工读数，保持输出格式和问题不变。补充读数后若答案改善，只能说明值得排查视觉输入路径。人工读数同时绕过了刻度识别和视觉到语言的对齐，无法单独指认连接器。

@fig-peft-vlm 采用视觉前缀架构。编码器产生 $N_v\times d_v$ 特征，Connector 映射为 $M\times d$ 视觉 Token，与问题一起送入 LLM。只对答案 Token 计算交叉熵。仅训练连接器时，可以缓存固定预处理下的编码器输出，但要保留从答案损失穿过 LLM 到视觉前缀的反向路径。增加 $M$ 会拉长 LLM 的输入，并增加注意力计算和激活。可对照 BLIP-2 的冻结策略 [[18]](#ref-18) 与视觉指令微调的分阶段训练 [[10]](#ref-10)。

![表盘读数的训练路径。沿虚线回到连接器，底部三处分别用于检查感知、对齐和输出。](images/vlm-training.png){#fig-peft-vlm}

在冻结的视觉特征上训练一个小型线性探针预测刻度，用独立设备的留出图测读数误差。探针成功说明特征里有可解码的数值信息，失败也可能源于探针能力不足。再从同一检查点出发，固定图片、分辨率和监督 Token 数做下列消融。

|训练范围|与哪组对照|主要观察量|
|---|---|---|
|仅 Connector|未适配基座|探针能读准时，原图回答的读数绝对误差是否下降|
|仅语言侧 LoRA|未适配基座|给定正确秒数后，毫秒换算正确率和字段合法率是否提高|
|Connector 加视觉末层|仅 Connector|小字与密集刻度子集的误差是否进一步下降，峰值显存增加多少|

解冻视觉末层后，缓存点要移到可训练层之前。若只提高图像分辨率，还要区分视觉编码器的序列增长与送入 LLM 的前缀增长。固定长度的查询模块可以让两者变化不同步。[视觉前缀与缓存实验](images/lab-vlm.html)

### DiT 与 Flow 如何学习颜色和动作

给定提示「红色机械臂抓起蓝盒」，把训练视频编码为干净的 latent $z_0$，另采样同形状噪声 $\epsilon$ 和时间步 $t$。@fig-peft-dit 上排把带噪张量、时间嵌入和文本条件 $c$ 送入生成骨干。损失直接比较连续张量，梯度经输出投影返回条件注入层、注意力和 MLP 中选定的分支。

![生成模型的两种训练路径。上排每个样本随机取一个时间步，下排先完成多步采样，再用奖励更新策略。](images/dit-training.png){#fig-peft-dit}

以噪声预测为例，构造 $z_t=\alpha_t z_0+\sigma_t\epsilon$，最小化 $\mathbb E\Vert f_\theta(z_t,t,c)-\epsilon\Vert_2^2$。若采用从数据指向噪声的直线插值 $z_t=(1-t)z_0+t\epsilon$，则目标速度为 $\partial_t z_t=\epsilon-z_0$，损失换成 $\mathbb E\Vert v_\theta(z_t,t,c)-(\epsilon-z_0)\Vert_2^2$。生成时从 $t=1$ 向 0 积分。反过来定义时间，速度符号也要跟着变。

DiT [[11]](#ref-11) 是骨干架构，训练目标由噪声过程和预测参数化决定。原始 DiT 用类别条件，文本和图像联合注意力可参考 MMDiT [[12]](#ref-12)。实际注入前要像检查 FLUX.2 训练代码 [[19]](#ref-19) 那样核对条件投影、时间采样和损失目标，不能假定每种骨干都有独立的交叉注意力。

|训练方式|一次更新的信号|主要开销|
|---|---|---|
|单时间步监督|已知噪声或插值速度，在采样点直接回归|该步前向、反向与保存的激活|
|生成 RL 的一种做法|多步 rollout 后给完整视频打分，按优势加权更新采样策略|反复调用骨干、奖励评估和轨迹保存或重算，通常无需贯穿整条轨迹反传|

固定提示、随机种子和采样步数，先只改条件相关投影，统计机械臂与盒子颜色同时正确的视频占比。再加入视频骨干的时空注意力分支，按相邻帧中机械臂都可见的帧对统计结构断裂率，同时检查抓取成功率，防止静止画面得到虚高的一致性。若每帧有 $N$ 个 Token，$F$ 帧全局注意力的分数矩阵有 $(FN)^2$ 个元素，降低 Rank 不能缩短这条序列。[视频长度与计算实验](images/lab-dit.html)

## 微调验证与 Adapter 交付

设备诊断上线前，先用固定的故障样本检查诊断准确率、单位换算和旧任务退化，再在相同硬件、序列长度和微批下测量峰值显存与每秒监督 Token 数。固定秩和固定参数预算回答不同的问题，可以先用小模型把对照跑通。

### 两组对照怎样读

[小模型实验](images/peft-tiny.py) 用宽度 48 的单层因果注意力模型，从六个干扰符号和一个数字中读出数字，在第八个位置回答。基座先学原样读数，微调时要求把读数加一并对 10 取模。各组共用初始基座和 6400 个监督 Token，分别尝试 0.003、0.01、0.03 三个学习率，按末步验证集 NLL 选取曲线。验证集和测试集各含 1024 个样本。

@fig-peft-tiny 每隔 1600 个监督 Token 记录一次测试 NLL。固定 Rank 8 看 Q/V 与全部六个投影，扩大覆盖后损失下降更快。配平到 1536 个参数再看 Q/V 与 MLP，后者在这个数字映射任务上更快适应。模型只在最后一个位置运行输出投影和 MLP，单独训练 MLP 时还能截断此前的反向路径。这两个条件都会影响吞吐。

![合成读数任务的单种子实测。纵轴为对数刻度，蓝线与橙线同秩，蓝线与绿线同参数量。](images/peft-tiny.svg){#fig-peft-tiny}

下表为 Apple Silicon 单线程 CPU、PyTorch 2.6.0、FP32 的一次运行。吞吐排除前 10 步和评测时间。三组均在 CPU 上运行，GPU 峰值显存未测，CUDA 复测时在预热后重置峰值计数，记录训练期间分配的显存峰值。

|目标矩阵|Rank|可训练参数|监督 Token/s|最终测试 NLL|
|---|---:|---:|---:|---:|
|Q/V|8|1536|64,548|0.00489|
|Q/K/V/O 与 MLP|8|6144|44,739|0.000329|
|MLP 两个投影|4|1536|98,172|0.000136|

这些测量只验证小模型上的比较方法。50B 与 500B-A40 的表格均为理论估算。真实任务还要固定数据顺序和监督预算，为各组提供相同调参机会，并在目标设备上重新测量。

### 合并权重还是动态加载

多个租户共用基座时保留独立 Adapter，连同基座版本、目标矩阵和缩放参数一起发布。固定只部署一个版本时，PEFT 的合并实现 [[13]](#ref-13) 可将 $W_0+sBA$ 写回权重。合并前后对同一批输入比较 logits 和任务指标。量化部署还要在重新量化后复测一次。

@fig-peft-serving 上排的领域、Agent 和用户 Adapter 独立管理。中间管理器按请求完成 Load、Switch、Merge 或 Route，下方 Training、RL Rollout、Serving 共用基座标识。物理权重能否复用取决于副本与设备布局。请求应关联基座版本、Tokenizer、目标层、Rank、Scaling、量化与 Adapter 版本，否则同名增量可能得到不同预测。端侧设备也可采用这一契约，下载能力增量并保留可切换的策略版本。

![共享基座上的训练、Rollout 与多 Adapter 服务](images/adapter-serving.svg){#fig-peft-serving}

Punica [[14]](#ref-14) 和 S-LoRA [[15]](#ref-15) 的服务设计把同一基座的请求并入批次，按请求或 token 聚合低秩算子、加载或分页不同 Adapter。适配请求越分散，冷加载、显存缓存、分桶效率和尾延迟越重要。

::: {.callout-note collapse="true"}
### 进阶阅读：aLoRA 的前缀缓存边界

若在激活前整个因果前缀走相同基座路径，则可以复用已有基座 KV。Activated LoRA [[16]](#ref-16) 通过调用序列建立这一边界。如 @fig-peft-alora 所示，触发串之前使用基座，匹配触发串后从其起点应用 Adapter。触发串及之后产生的缓存取决于所用增量。复用前缀还要求 token、位置、Mask、基座版本及实现兼容，不能仅凭文本内容相同复用缓存。

![Activated LoRA 的调用边界与可复用基座前缀](images/alora-cache.svg){#fig-peft-alora}

调用序列若从第 101 个 Token 开始，最多可直接复用此前 100 个 Token 的兼容基座缓存。切回基座时要丢弃从第 101 个 Token 起由增量生成的缓存，并按基座路径重新计算。
:::

对 $N$ 项能力，设完整基座权重大小为 $S_0$、单个 Adapter 大小为 $S_A$、基座保留一个副本。独立交付需 $NS_0$，共享需 $S_0+NS_A$，严格省空间时 $N>S_0/(S_0-S_A)$，前提为 $S_A<S_0$。存储实验默认保留 50B 取整示例，BF16 基座为 100 GB、每个 Rank 64 Adapter 为 0.50 GB，100 项能力时分别为 10.00 TB 和 150.0 GB，相差约 66.7 倍。切换到冻结规格可得到基于 50.42B 参数的结果；秩变化时用线性比例，算例假设目标模块固定。以 25 GB/s 加载单个 0.50 GB Adapter 的理想传输时间为 20 ms，排队、解码首轮和同步另计。

<iframe src="images/lab-serving.html" title="共享基座与独立模型的权重存储和加载量" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

这一曲线可以反过来做服务容量设计。将常用增量驻留设备，冷 Adapter 放主机或存储层，按实测命中分布检查 P99；不断加载基座副本的服务拓扑则要把每个副本计入常驻预算。在线采用 per-request Adapter 时，还需权衡保持独立分支带来的计算与调度开销，以及合并后牺牲的切换能力。

回到开篇，固定 Rank 64，50B 从 Q/V 扩到主干后，**可训练参数变为 7.54 倍**。两组都要做冻结基座的前向和输入梯度计算。按表中读数，**线性层 FLOPs 只增加约 1.88%**。**实际训练吞吐**还受小矩阵利用率、显存带宽、重算和通信影响，必须单独测量。

**思考题**　假设设备诊断质量已经达标，长对话仍然显存不足。固定序列长度，降低 Rank 后记录峰值变化；再恢复 Rank，把序列减半。哪一个结果更能说明下一轮应当压缩训练状态还是激活？

## 参考与引用

1. []{#ref-1}**原始论文** Edward J. Hu 等，[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)，ICLR 2022，arXiv:2106.09685
2. []{#ref-2}**原始论文** Tim Dettmers 等，[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)，NeurIPS 2023，arXiv:2305.14314
3. []{#ref-3}**原始论文** Qingru Zhang 等，[AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512)，ICLR 2023，arXiv:2303.10512
4. []{#ref-4}**原始论文** Damjan Kalajdzievski，[A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732)，arXiv:2312.03732
5. []{#ref-5}**原始论文** Fanxu Meng 等，[PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models](https://arxiv.org/abs/2404.02948)，arXiv:2404.02948
6. []{#ref-6}**原始论文** Shaowen Wang 等，[LoRA-GA: Low-Rank Adaptation with Gradient Approximation](https://arxiv.org/abs/2407.05000)，arXiv:2407.05000
7. []{#ref-7}**原始论文** Shih-Yang Liu 等，[DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)，ICML 2024，arXiv:2402.09353
8. []{#ref-8}**官方文档** Hugging Face，[LoRA](https://huggingface.co/docs/peft/main/en/package_reference/lora)
9. []{#ref-9}**原始论文** Andrea Manzoni，[MoE-Sieve: Routing-Guided LoRA for Efficient MoE Fine-Tuning](https://arxiv.org/abs/2603.24044)，arXiv:2603.24044
10. []{#ref-10}**原始论文** Haotian Liu 等，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)，NeurIPS 2023，arXiv:2304.08485
11. []{#ref-11}**原始论文** William Peebles、Saining Xie，[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)，ICCV 2023，arXiv:2212.09748
12. []{#ref-12}**原始论文** Patrick Esser 等，[Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206)，ICML 2024，arXiv:2403.03206
13. []{#ref-13}**开源源码** Hugging Face，[peft/src/peft/tuners/lora/model.py at v0.15.2](https://github.com/huggingface/peft/blob/v0.15.2/src/peft/tuners/lora/model.py#L801-L827)，v0.15.2
14. []{#ref-14}**原始论文** Lequn Chen 等，[Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547)，MLSys 2024，arXiv:2310.18547
15. []{#ref-15}**原始论文** Ying Sheng 等，[S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)，MLSys 2024，arXiv:2311.03285
16. []{#ref-16}**原始论文** Kristjan Greenewald 等，[Activated LoRA: Fine-tuned LLMs for Intrinsics](https://arxiv.org/abs/2504.12397)，arXiv:2504.12397
17. []{#ref-17}**技术报告** John Schulman 等，[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/#layers-where-lora-is-applied)，Thinking Machines Lab，2025，DOI 10.64434/tml.20250929
18. []{#ref-18}**原始论文** Junnan Li 等，[BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)，ICML 2023，arXiv:2301.12597
19. []{#ref-19}**开源源码** Hugging Face Diffusers，[train_dreambooth_lora_flux2.py](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux2.py)，main
