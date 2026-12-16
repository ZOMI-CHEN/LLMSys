<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 参数高效微调 (DONE)

::: {.source-credit}
By: 李亚鹏, ZOMI
:::

给同一个 50B 模型增加设备诊断能力，下一轮训练该只改查询和值投影，还是把 LoRA 扩到主干线性投影？固定 Rank 64，前者训练 91.23M 个参数，后者训练 688.26M 个。可训练参数变为 **7.54 倍**，为什么每个 Token 的线性层训练算术量却只增加 **约 1.9%**？先沿反向传播找出两套方案都要做的计算，再看多花的显存能换来多少质量收益。

同一批维修记录可以有几种用法。用工程师的诊断作示范，模型学习复现答案。给出两个诊断及偏好，模型学习提高优选答案的相对概率。让模型调用检测工具，按是否找到故障计分，训练还要承担生成与交互的开销。这三种学习信号都可以用全参数微调，也都可以只训练少量参数。

沿 @fig-peft-overview 向下读，学习目标决定损失，更新机制决定优化器能修改什么，模型结构决定梯度要经过什么。最后一行的系统代价还取决于张量保留多久、在哪些设备之间传输。下文以本书的两套假想规格为例，LLMSys-50B 用来逐矩阵计数，LLMSys-500B-A40 用来区分常驻权重和稀疏执行。视觉与视频算例另行给出假设。

![从基础模型到能力交付。每一行都要单独作出选择，同一个学习目标可以搭配不同更新机制。](images/peft-overview.png){#fig-peft-overview width=76%}

## 全参数微调与高效学习

设备诊断至少涉及两类变化。把已有判断写进规定字段，可能只需改变输出行为。分辨一组训练中从未出现过的仪表刻度，则可能要改变特征提取过程。参数高效微调（Parameter-Efficient Fine-Tuning，PEFT）的第一步是找出需要改变的计算。

### 哪些参数允许改变

记基座输出为 $y=f(x;\theta_0)$。全参数微调（Full FT）把全部权重交给优化器。以梯度下降为例，前向生成预测，反向计算 $g_t=\nabla_\theta\mathcal L_t$，再执行 $\theta_{t+1}=\theta_t-\eta_t g_t$。训练结束时所有步的改变量之和为 $\Delta\theta$。若优化器维护动量和二阶矩，每个可训练参数还要对应两份历史状态。

@fig-peft-methods 上排的每个小格代表原模型的一个参数，下排的蓝色则是新增参数。选择性更新可以只开放偏置，如 BitFit [[23]](#ref-23)，也可以按层、通道或权重掩码选择。若掩码很零散，优化器可以只维护选中的状态，底层矩阵乘仍可能按稠密形状执行。实现时还要阻止权重衰减和历史动量改写被冻结的元素。

![四种更新机制。上排比较原参数中允许更新的范围，下排分别用低秩乘积改变权重、在冻结层之间加入模块。](images/peft-methods.png){#fig-peft-methods}

若模型拓扑不变，把三种可写回原权重的结果并列起来，就能看到限制发生在何处。$M$ 为二值掩码，$\phi$ 是新引入的少量自由参数。

$$
\begin{aligned}
\text{Full FT}\quad &\theta^*=\theta_0+\Delta\theta,\\
\text{Selective FT}\quad &\theta^*=\theta_0+M\odot\Delta\theta,\\
\text{Reparameterization}\quad &\theta^*=\theta_0+g(\phi).
\end{aligned}
$$

插入新计算时，更一般的写法是 $y=f_{\rm aug}(x;\theta_0,\phi)$。例如瓶颈 Adapter [[21]](#ref-21) 把层内隐藏态 $h$ 变为 $h+U\sigma(Dh)$。先从 $d$ 维降到 $b$ 维，再升回原宽度，忽略偏置共需 $2db$ 个参数。非线性使这条路径通常无法折叠进相邻线性层，推理时仍要依次执行。

Prompt Tuning [[24]](#ref-24) 在输入端加入连续向量。Prefix Tuning [[22]](#ref-22) 给每层注意力提供额外 K/V，长度为 $m$ 的前缀使 $S$ 个正文查询每头多出 $Sm$ 个注意力位置对。IA³ [[25]](#ref-25) 用可学习向量按通道缩放键、值和前馈中间特征。工程上也常混合使用几种机制，例如放开新任务头、冻结视觉编码器、给语言层加低秩分支。

### 需要多少个自由度

估计任务的内在维度时，可以固定随机映射 $R\in\mathbb R^{P\times k}$，只学习 $u\in\mathbb R^k$，令 $\theta=\theta_0+Ru$。逐渐增大 $k$，在同一训练预算下测达到目标分数所需的维度 [[20]](#ref-20)。一次扰动可以同时改变许多层，这个值依赖任务、基座、子空间构造和达标门槛。

LoRA [[1]](#ref-1) 约束的是单块矩阵增量的秩。一个全局方向也可能在某层产生满秩矩阵，反过来，许多层独立的秩一增量可能包含大量自由度。因此要分开记录可训练参数比例、峰值显存、每 Token 运算量与实测吞吐、分布式通信量、达到目标分数的样本数与旧能力保留率，以及交付文件大小和加载延迟。下面先计算其中最容易混淆的两项。

## 低秩适配与学习空间优化

先看 Hu 等人的 [LoRA 论文图 1](https://arxiv.org/html/2106.09685#S1.F1) [[1]](#ref-1)。输入 $x$ 同时进入左侧的预训练矩阵和右侧的低秩分支。右侧先用 $A$ 把输入压到 $r$ 维，再用 $B$ 恢复输出宽度，两路结果在加号处汇合。

::: {.text-center}
![](images/lora-paper-fig1.svg){width=48% fig-alt="Hu 等，LoRA 原论文图 1。冻结权重与低秩因子并行计算。"}
:::

图中橙色分支用随机矩阵 $A$ 和零矩阵 $B$ 初始化，因此初始输出 $h$ 与基座相同。训练只更新右边的两个因子。要让前一层的分支也学到东西，损失对 $x$ 的梯度还得沿两路返回。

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
\begin{aligned}
\frac{\partial\mathcal L}{\partial B}&=s\,g z^\mathsf{T},\\
\frac{\partial\mathcal L}{\partial A}&=s\,B^\mathsf{T}g x^\mathsf{T},\\
\frac{\partial\mathcal L}{\partial x}&=W_0^\mathsf{T}g+sA^\mathsf{T}B^\mathsf{T}g.
\end{aligned}
$$

这三项分别给出两个低秩因子的参数梯度和向前一层传递的输入梯度。最后一式里的 $W_0^\mathsf{T}g$ 正是冻结层要做的大矩阵乘。只要更早的模块需要梯度，就不能把这条路径截断。如果首个可训练模块之前的整个前缀都冻结，那个前缀才可以只做前向。

一个线性层的前向、输入梯度、权重梯度分别约为 $2P$ FLOPs/Token。忽略重算、非线性、通信等成本，Full FT 约为 $6P$，冻结基座且需要输入梯度时约为 $4P$，LoRA 双因子的训练开销为 $6P_L$。当 $P_L/P\rightarrow 0$，该线性层的计算比趋近 $2/3$。例如 $d=6144,r=64$ 时，方阵 Adapter 只有约 2.08% 的参数，线性训练计算仍约为 Full FT 的 68.75%。此比例也给出理想盈亏边界 $P_L<P/3$，超过该值时低秩分支的训练开销抵消节省的权重梯度算术量。

把主干各线性层的参数数目相加记作 $P$，把已安装分支的参数数目相加记作 $P_L$。在这些层都需要输入梯度的近似下，两套方案都要算 $4P+6P_L$。冻结基座省去了 $dW_0$，但计算 $W_0^\mathsf T g$ 的代价仍在 $4P$ 里。

### 50B 的两套方案相差多少

按[模型规格](../../../model-spec.md)，50B 的主干线性投影共有约 47.35B 个参数。前向和输入梯度合计 $4P\approx189.40$ GFLOPs/Token。只适配 Q/V 时，分支另需约 $6\times0.09123=0.55$ GFLOPs/Token。覆盖主干时，分支另需约 $6\times0.68826=4.13$ GFLOPs/Token。

|Rank 64 工作点|可训练参数|按每参数 16 B 的分支状态|线性层 GFLOPs/Token|
|---|---:|---:|---:|
|Q/V 独立切片|91.23M|1.46 GB|189.95|
|覆盖主干线性投影|688.26M|11.01 GB|193.53|

**可训练参数变为 7.54 倍，线性层训练算术量只增加约 1.9%。** 前者是 $688.26/91.23$，后者是 $(193.53-189.95)/189.95$。两个分母解释了差距。分支参数从 91.23M 起算，训练算术量却从包含冻结基座的 189.95 GFLOPs/Token 起算。

要在自己的模型上复算这两行，先确认哪些矩阵在实现中合成了一块，以及分支实际覆盖了哪些切片。LLMSys-50B 的 64 层由 48 层 GDN 与 16 层 Gated GQA 构成。GDN 的 $Q,K,V$ 合并投影输出宽度为 $2K+U=12288$，其余可适配线性投影含输出门控、两个宽为 64 的控制投影和输出投影。Gated GQA 的 Q 与输出门控可合封为 16384 宽，K、V 各 1024，O 的输入宽 8192。两类层都有三块 $6144\leftrightarrow 30720$ 的 SwiGLU 矩阵。给融合 QKV 整块挂一个 Adapter 与分别修改 Q/V 切片是两个参数化方案，后者需要支持切片的实现。下表的 Q/V 使用独立因子，Q 门控保持冻结。

例如对一层 Gated GQA 单独加分支，Rank 64 的 Q、K、V、O 分别需要 917504、458752、458752、917504 个元素。Q 与门控合封时，整块变为 $64(6144+16384)=1441792$ 个元素，不能再给门控重复加一套输入因子。每层 SwiGLU 的 Gate、Up、Down 虽然方向不同，单块都需 $64(6144+30720)=2359296$ 个元素。

比较 @fig-peft-targets 前两行。整块投影共用一个 $A$，参数为 $r(6144+12288)$，K 行也能改变。只改 Q/V 时，两个分支各读一次 6144 维输入，合计 $r(6144+2048)+r(6144+8192)$。少改一个切片反而多了 $4096r$ 个参数，因为省下的 K 行比新增的输入因子小。

![适配块的边界决定因子数。Gated GQA 只选 Q/V 时跳过门控和 K，SwiGLU 的三个投影分别计数。](images/lora-targets.png){#fig-peft-targets}

把每个分支的输入、输出宽度相加，乘以秩和对应层数，得到下表的理论估算。Attention 全覆盖按融合块计，Q/V 行按独立切片计。

| 目标范围 | Rank 64 参数量 | 占冻结规格 Backbone | 主要可改变的路径 |
|---|---:|---:|---|
| Q/V 独立切片 | 91.23 M | 0.181% | 查询与值表示 |
| Attention 投影 | 235.27 M | 0.467% | 含 GDN 门控与 Gated GQA 输出 |
| MLP | 452.98 M | 0.898% | SwiGLU 通道变换 |
| 主干线性投影 | 688.26 M | 1.365% | 上述 Attention 和 MLP 联合 |

在这里，主干线性投影不计输入 Embedding、LM Head、N-gram 融合投影及卷积/归一化。应用到具体框架时，all-linear 的规则以 PEFT 文档 [[8]](#ref-8) 和模型实现为准。要学新增词或改变词表输出，可分别训练输入 Embedding 的指定行、LM Head 或带适配分支的整个投影。权重绑定的模型还要确认输入输出是否保持同权。窄门控的名义秩若超过输出维数，参数仍可增加，有效矩阵秩上限已饱和。

如果还能容纳额外约 9.55 GB 的聚合分支状态，可以先做同秩的覆盖实验，观察诊断准确率和旧任务表现。若分支状态已经挤满显存，先做等预算的位置对照。下面固定宽度 6144，切换目标矩阵。曲线给出算术预算，实际步时还要在相同微批、序列长度和硬件上测量。

<iframe src="images/lab-dense.html" title="Dense LoRA 参数量和训练 FLOPs" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

### 覆盖范围和更新位置怎样分开验证

参数量能否解释质量差异？@fig-peft-tml 横轴为训练步数，纵轴为测试集负对数似然（NLL），越低越好。左图红线的参数略多于黄色虚线，损失却更高。右图也能看到只改 Attention 与只改 MLP 的差距，但左图的参数预算不能套到右图的专家上。

![Thinking Machines Lab《LoRA Without Regret》图 4 [[17]](#ref-17)。Tulu3 指令微调，左为 Llama-3.1-8B（Attention Rank 256 约 0.25B，MLP Rank 128 约 0.24B），右为 Qwen3-30B-A3B-Base。](images/lora-without-regret-fig4.png){#fig-peft-tml}

在这组实验中，联合覆盖的蓝线与只改 MLP 的曲线接近。设备诊断换了数据和架构，需要分别验证两个问题。增加同一矩阵的秩能否降低损失？把同样多的参数移到另一组矩阵又会怎样？

第一组对照固定 Rank 64，只改变覆盖范围。第二组固定近似相同的参数预算时，可以把 Q/V 的 Rank 固定为 64，令 MLP 的 Rank 为 13，后者有 $64\times3\times13\times(6144+30720)=92.01$ M 个参数，与 91.23 M 相差不到 1%。正式训练前逐层核验注入的模块、切片和因子形状，按去重后的可训练张量重新计数。

这两组是 50B 的实验设计。按标准 LoRA 令 $s=\alpha/r$，可取 Q/V 和主干的 $(r,\alpha)=(64,64)$，MLP 取 $(13,13)$，使三组的显式缩放都为 1。若把 $\alpha$ 固定为 64，MLP 的缩放会升到 $64/13\approx4.92$，难以分辨收益来自位置还是步幅。即便缩放相同，改变秩仍会改变可表示的方向和优化动态，所以还应记录每层 $\Vert sBA\Vert_F/\Vert W_0\Vert_F$。

[小模型实验](images/peft-tiny.py) 用宽度 48 的单层因果注意力模型，从六个干扰符号和一个数字中读出数字，在第八个位置回答。基座先学原样读数，微调时要求把读数加一并对 10 取模。各组共用初始基座和 6400 个监督 Token，分别尝试 0.003、0.01、0.03 三个学习率，按末步验证集 NLL 选取曲线。验证集和测试集各含 1024 个样本。

脚本直接把 $B(Ax)$ 加到基座输出，等价于 $\alpha=r$。按下表顺序，三组的 $(r,\alpha)$ 分别为 $(8,8)$、$(8,8)$、$(4,4)$。每组各跑三个学习率，每次 100 步，验证集选出的学习率依次为 0.01、0.01、0.03。固定秩的比较允许参数量变化，等参数量的比较允许秩变化，两者都不能单独证明某个位置对所有任务都更好。

@fig-peft-tiny 每隔 1600 个监督 Token 记录一次测试 NLL。固定 Rank 8 看 Q/V 与全部六个投影，扩大覆盖后损失下降更快。配平到 1536 个参数再看 Q/V 与 MLP，后者在这个数字映射任务上更快适应。模型只在最后一个位置运行输出投影和 MLP，单独训练 MLP 时还能截断此前的反向路径。这两个条件都会影响吞吐。

![合成读数任务的单种子实测。纵轴为对数刻度，蓝线与橙线同秩，蓝线与绿线同参数量。](images/peft-tiny.png){#fig-peft-tiny}

下表为单种子、Apple Silicon 单线程 CPU、PyTorch 2.6.0、FP32 的一次运行。吞吐排除前 10 步和评测时间。三组均在 CPU 上运行，GPU 峰值显存未测，CUDA 复测时在预热后重置峰值计数，记录训练期间分配的显存峰值。

|目标矩阵|Rank|可训练参数|监督 Token/s|最终测试 NLL|
|---|---:|---:|---:|---:|
|Q/V|8|1536|64,548|0.00489|
|Q/K/V/O 与 MLP|8|6144|44,739|0.000329|
|MLP 两个投影|4|1536|98,172|0.000136|

这次单种子实验展示了怎样选下一组对照。若 MLP 在等预算下领先，下一轮可固定 MLP，单独扫描秩，检查优势能否在多个种子和真实故障留出集上复现。50B 和 500B-A40 表中的数字均为理论估算。

### 第一次更新落在哪个因子上

这个最小线性层实现使用单 Token 列向量，展示 $Ax$ 和基座分支怎样在输出处汇合。给定数值时，两个输出为 $0.23$ 和 $0.20$。将 $B$ 置零会得到基座的输出 $0.05$ 和 $0.50$。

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

### 缩放、秩分配与初始化

从几何上看，$A$ 决定读出输入的哪些方向，$B$ 决定增量可以写入输出的哪些方向。若 $Ax=0$，这个输入在该层得不到修正。若所需修正落在 $B$ 的列空间之外，当前分支也无法表示它。两个因子可以一起转动这些空间。对于可逆的 $r\times r$ 矩阵 $R$，$(BR)(R^{-1}A)=BA$，所以存储的参数数目还包含冗余。满列秩、满行秩的因子在秩恰为 $r$ 时对应 $r(d_{\rm in}+d_{\rm out}-r)$ 维的矩阵集合。

同一个秩可以对应不同的更新幅度，固定总参数量也可以把秩分给不同层。比较两套方案前，先确定下面三项，尤其要核对初始有效权重是否相同。

|选择|改变了什么|对照时固定什么|
|---|---|---|
|缩放|rsLoRA [[4]](#ref-4) 用 $\alpha/\sqrt r$ 替代 $\alpha/r$，减缓升秩时缩放系数的下降|目标层与学习率搜索范围|
|秩分配|AdaLoRA [[3]](#ref-3) 按重要性裁剪奇异分量，让不同矩阵保留不同的秩|全模型预算和裁剪进度|
|初始化|PiSSA [[5]](#ref-5) 取权重主分量，EVA [[27]](#ref-27) 用输入激活，LoRA-GA [[6]](#ref-6) 近似初始梯度|起始有效权重和训练步数|

DoRA [[7]](#ref-7) 还可以把幅值和方向分开学习。按列向量记法，取一行权重 $w_0=(3,4)$，幅值为 5。若低秩修正使方向向量变成 $v=(4,3)$，令 $w=m v/\Vert v\Vert_2$，则 $m=5$ 时只改变方向，$m=10$ 时得到 $(8,6)$。比较 DoRA 与 LoRA 时还要计入幅值参数和归一化运算。

::: {.callout-note collapse="true"}
### 进阶阅读：因子学习率与结构化更新

两个因子的梯度尺度不同。由乘积法则，一步更新对有效权重的影响为

$$
\delta W=s\left[(\delta B)A+B(\delta A)+(\delta B)(\delta A)\right].
$$

即使两边使用相同学习率，前两项也会受到另一侧因子范数的影响。LoRA+ [[26]](#ref-26) 把 $A,B$ 分到不同优化器组，通常让 $B$ 的学习率更大。调整两者比值时应记录 $\Vert sBA\Vert_F/\Vert W_0\Vert_F$ 和验证损失，避免把更新步幅的变化误读成容量收益。

初始化还可以从下游数据入手。EVA [[27]](#ref-27) 从输入激活的高方差方向构造基底，LoRA-GA 从初始梯度近似全量更新，而 PiSSA 分解预训练权重，把主分量交给分支、残差留在冻结部分。后两者若使用非零的初始乘积，要核对基座与分支之和。VeRA [[28]](#ref-28) 进一步共享冻结随机矩阵，只训练缩放向量，节省状态的同时限制可选方向。

若任务要求保留向量几何关系，可以让 OFT 用正交变换旋转权重，BOFT 用蝶形因子构造这种变换 [[29]](#ref-29)。若长期训练受固定秩约束，ReLoRA [[30]](#ref-30) 周期性合并增量再启动新分支。多轮增量相加的秩可以增长，但需要保存基座变化，并处理重启时的优化器状态。
:::

## 量化微调与训练资源优化

即使分支很小，50B 基座按 BF16 保存也要约 101 GB。QLoRA [[2]](#ref-2) 把冻结权重压缩存储，计算时将近似值转换为浮点数。先看哪些状态常驻，再沿一层的计算看何时需要临时空间。

@fig-peft-qlora-paper 中绿色箭头表示梯度传播，蓝色箭头表示参数更新。LoRA 的绿色箭头仍然穿过冻结层，把误差信号送回更早的分支。QLoRA 进一步压缩基座，图右侧的分页优化器允许在显存压力较大时把部分状态移到主机，代价是额外的数据移动。

![Full FT、LoRA 和 QLoRA 的状态、梯度与分页数据流。Dettmers 等，论文图 1 [[2]](#ref-2)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/qlora-paper-fig1.png){#fig-peft-qlora-paper}

### 一次线性层计算中的三种精度

沿 @fig-peft-quant 左支路，每 64 个权重组成一块，以块内绝对值最大值为尺度，将归一化权重映射到 NF4 的 16 个非均匀代表值。每个权重只存 4 bit 索引。若尺度用 FP32，每个权重还要分摊 $32/64=0.5$ bit。

![QLoRA 的局部计算。左路按块恢复权重，右路用浮点因子计算增量，两路输出相加后共同影响损失。](images/qlora-linear.png){#fig-peft-quant}

双重量化先将一级尺度减去均值，用 8 bit 表示偏差，再让每 256 个一级尺度共用一个 FP32 二级尺度。忽略均值、码表、尾块填充和元数据，量化权重及其缩放常量平均占用

$$
\frac{4+8/64+32/(64\times256)}{8}
\approx0.516\ \text{B/参数}
$$

计算时先恢复尺度，再查表并缩放，得到近似权重 $\widehat W_0$。以 BF16 计算为例，输出为 $\widehat W_0x+sB(Ax)$。反传仍需 $\widehat W_0^\mathsf T g$ 才能更新更早的分支，优化器只写回浮点 $A,B$。融合内核可以逐块使用反量化结果，若实现先展开整层，峰值还要容纳这份浮点副本。

### 量化误差会占用多少学习容量

记 $\widehat W_0=D(Q(W_0))$，其中 $Q$ 编码，$D$ 反量化。令 $E_q=W_0-\widehat W_0$，则同一输入上的输出误差为 $(sBA-E_q)x$。因此 $B=0$ 只保证起点与量化基座一致。若目标是在微调前尽可能接近浮点模型，LoftQ [[31]](#ref-31) 联合考虑量化码和低秩初始化，近似求解

$$
\min_{Q,A,B}\Vert W_0-D(Q)-sBA\Vert_F^2.
$$

固定量化结果时，可用残差的前 $r$ 个奇异分量构造因子，剩余平方误差为 $\sum_{i>r}\sigma_i(E_q)^2$。若误差集中在少数方向，低秩补偿就很有效。若谱很平，升秩的边际收益会较小。权重误差也不能完全预测输出误差，真实输入在各方向上的能量并不均匀。

QLoRA 冻结量化码，量化感知训练（QAT）在训练路径中模拟目标部署格式，并允许相关浮点权重继续调整。原生低精度训练还要说明哪些前反向矩阵乘实际使用 FP8 或 FP4。MXFP4、NVFP4 的块尺度布局和转换开销不同，估算时需分别列出数据位、尺度和累加精度。NF4 的 0.516 B 不能直接套到其他格式。

### 长序列下哪些张量同时驻留

下式中的 $P$ 改指整个 Backbone 的参数量。统一记 $M_{\rm train}=M_W+M_G+M_O+M_A+M_{\rm workspace}$。采用 BF16 模型权重和梯度各 2 byte、FP32 master 权重 4 byte、FP32 Adam 两个矩共 8 byte 的教学配置。记实际量化的基座参数量为 $P_q$，其余权重保留 BF16。冻结基座占 $M_0\simeq0.516P_q+2(P-P_q)$ 字节。再把分支的权重、梯度、主权重和两个矩加回去，得到

$$
\begin{aligned}
M_{\rm Full,static}&=16P,\\
M_{\rm LoRA,static}&=2P+16P_L,\\
M_{\rm QLoRA,static}&\simeq M_0+16P_L.
\end{aligned}
$$

下面逐项列出 QLoRA 的预算。前三项对应上式的静态状态，后两项的峰值取决于执行顺序，不能简单相加各自的最大值。

|项目|聚合字节数或决定因素|
|---|---|
|权重 $M_W$|冻结基座 $M_0$ 加浮点分支 $2P_L$|
|梯度 $M_G$|仅分支 $2P_L$，输入梯度随反向传播临时产生|
|优化器 $M_O$|主权重和两个矩共 $12P_L$，分页改变驻留位置|
|激活 $M_A$|保存的隐藏态、低秩中间量和反向所需张量，受序列长度与重算影响|
|工作区 $M_{\rm workspace}$|反量化缓冲、矩阵乘临时空间与通信缓冲|

沿用两组 Rank 64 配置。50B 主干共 $P=50\,416\,609\,280$ 个参数，全量微调的聚合静态状态约为 806.67 GB。下表采用十进制 GB，QLoRA 列先取 $P_q=P$ 作为理想下界。若有 1B 参数保留 BF16，该列两行各加 1.484 GB。

|50B · Rank 64|分支状态|LoRA 合计|QLoRA 合计|
|---|---:|---:|---:|
|Q/V 独立切片|1.46 GB|102.29 GB|27.47 GB|
|主干线性投影|11.01 GB|111.85 GB|37.03 GB|

压缩后还要用相同评测协议验收质量。QLoRA 论文表 4 [[2]](#ref-2) 在 LLaMA 7B 至 65B、Alpaca 和 FLAN v2 的八组设置上报告了五样本 MMLU 平均准确率，BF16 为 **53.0%**，FP4 为 **52.2%**，NF4 加双重量化为 **53.1%**。平均值接近，单项仍有差异。例如 33B 在 FLAN v2 上从 60.5% 降至 59.2%。设备诊断也应分故障类型检查漏判率。

表中统计全模型聚合容量，单卡驻留量还取决于分片与卸载。两套模型另有独立的 80B N-gram 表，若冻结并以 BF16 放在主机，各占 160 GB。实验的比例扫描另保留 0.5% 工作点，供跨规模比较。

每隔 $c$ 层保存一份 BF16 边界隐藏态，估值为 $M_A^{\rm boundary}=2B_\mu Sd\lceil L/c\rceil$。在 50B 上，$B_\mu=1,S=8192,c=1$ 时约为 6.44 GB。令它等于权重节省量 $(2-0.516)P_q$，得到**边界激活估值与权重节省量相等的序列长度**

$$
S_\times=\frac{1.484P_q}{2B_\mu d\lceil L/c\rceil}.
$$

全覆盖量化可节省约 74.82 GB，微批为 1 时交点约为 95K Token，微批为 4 时约为 23.8K Token。两套分支的交点相同，因为比较时分支状态抵消了。这个长度只用于比较两项容量，实际可训练长度还受段内激活、重算和工作区限制。

<iframe src="images/lab-memory.html" title="不同微调方法的静态状态和长序列激活" loading="lazy" style="width:100%;height:740px;border:0"></iframe>

### 显存不足时先改 Rank 还是序列长度

从一次能稳定运行的配置出发。固定基座版本、目标层、数值精度、优化器、微批、梯度累积、重算与分片方式。用同一批样本生成固定长度输入，先预热到优化器状态已经建立。每轮都在相同的清梯度位置按实际张量统计权重、梯度缓冲和优化器状态，另记峰值时已分配的显存。若清梯度会释放梯度缓冲，单列反向结束时的梯度字节，避免漏算。

每组预热后重置峰值计数，连续测 20 步，记录各 rank 的显存峰值、最忙 rank 的步时中位数和有效 Token/s。计时前后同步设备，保持统计范围一致。下表给出 50B 主干线性投影、微批为 1、每层保存边界时的理论对照，实测时每行都要填入上述读数。

|运行|Rank|序列长度|分支状态|边界激活|
|---|---:|---:|---:|---:|
|基线|64|8192|11.01 GB|6.44 GB|
|只降秩|32|8192|5.51 GB|6.44 GB|
|恢复秩，只缩短序列|64|4096|11.01 GB|3.22 GB|

先看降秩后静态状态和峰值是否一起下降。若二者降幅接近，优先试更低的秩或减少分支，复测质量。若状态下降而峰值变化小，查峰值出现在哪个算子。缩短序列后峰值明显下降，说明应优先排查激活和工作区。业务必须保留长上下文时，先减微批或增加重算，再比较步时和有效吞吐。

两次改动都可能影响临时张量，降秩也会缩小 $Ax$。单卡峰值取决于分片布局和同一时刻有哪些张量驻留。若在远低于 95K 或 23.8K 的位置就耗尽显存，用时间线核对反量化、通信和注意力缓冲，不能用交点推算单卡上限。

若长序列占主导，可以从反向公式判断哪些张量能提前释放。训练 $A$ 时，$dA$ 需要原输入 $x$。LoRA-FA [[32]](#ref-32) 固定 $A$，只训练 $B$，分支反向只需保存 $Ax$ 来求 $dB$。以 8192 个位置、输入宽 6144、秩 64 为例，单个 BF16 输入副本为 96 MiB，投影结果为 1 MiB。若残差、归一化或其他分支还在引用输入，实际释放量会更小。

优化器占主导时，8 位优化器 [[35]](#ref-35) 分块压缩历史状态，卸载则以主机传输换取设备容量。若每步要回传 $D$ 字节，单向带宽为 $b$，无重叠时仅传输就需 $D/b$ 秒。重算、分页和卸载分别增加算术、缺页和传输成本，比较时要同时看峰值与每步时间。

当任务需要改变完整权重，GaLore [[33]](#ref-33) 把梯度投影到低维空间维护优化器状态，再映射回原权重空间，投影基可以周期更新。LISA [[34]](#ref-34) 则分阶段抽取一部分层更新。它们都能在训练期间接触比分支持久参数更大的权重集合，最终交付时还要保存变化后的权重。

## MoE 与稀疏模型微调

若新术语在所有请求中都被误解，先测共享路径。若错误集中在路由到少数专家的领域样本上，再按路由频率选择专家分支。MoE-Sieve [[9]](#ref-9) 提供了基于路由筛选的例子。验收时按领域报告准确率和专家覆盖率，避免平均分掩盖长尾退化。

### 一次路由能训练哪些专家

LLMSys-500B-A40 约有 501.38B 个主干参数，按模型规格每个 Token 涉及的逻辑参数约 39.34B。前者决定保存全部权重的成本，后者包含共享模块，也不能直接代入稠密矩阵 FLOPs 公式。原生 MoE 已经有一套路由。额外给稠密层加多个可路由的 LoRA 分支时，选择的是增量，基础模型未必含有稀疏专家。

@fig-peft-moe 中每个 Token 都经过共享 Attention 和 Shared Expert。Router 读入 Attention 后的表示 $h$，选出集合 $T(h)$。忽略残差，输出为 $E_s(h)+\sum_{e\in T(h)}p_e(h)E_e(h)$。若输出梯度为 $g$，共享专家收到 $g$，入选专家收到 $p_e(h)g$。只有入选且挂了 Adapter 的路由专家才为这个 Token 产生分支参数梯度。冻结 Router 时，若门权重仍对输入可微，反传还要计入门权重对 $h$ 的导数。

![共享与路由路径。Shared 绕过路由，Expert 2 被选中时仍执行冻结矩阵，只有标出 LoRA 的模块额外计算增量。](images/moe-experts.png){#fig-peft-moe}

用 $m_i\in\{0,1\}$ 表示是否给专家 $i$ 安装分支，$W'_{ij}=W_{ij}+m_i s_{ij} B_{ij} A_{ij}$。把专家各投影的因子数加起来，记作 $a_i=\sum_j r_{ij}(d_{{\rm in},ij}+d_{{\rm out},ij})$。假定专家之间没有共享因子，单层路由部分有

$$
\begin{aligned}
P_L^{\rm total}&=\sum_{i=1}^E m_i a_i,\\
P_L^{\rm active}(h)&=\sum_{i\in T(h)}m_i a_i.
\end{aligned}
$$

左式取决于安装清单，右式还取决于输入。若只训练 48 层的 Router 矩阵，需要 $48\times6144\times256=75.50$ M 个参数。单独训练 Router 时，更新的是专家组合权重，离散 Top-K 的成员变化不能直接按普通可微函数求导。即使专家权重冻结，也要重新检查训练后的路由负载、溢出率和旧任务表现。

### 500B-A40 的参数与批次覆盖

LLMSys-500B-A40 的每个专家包含三块 $6144\leftrightarrow 2176$ 矩阵，Rank 32 时每专家每层 $P_e=3\times32(6144+2176)=798720$。公共 Attention LoRA 本例只覆盖 DSA 五组主投影，按冻结规格的 Q/KV latent 和展开宽度分别计数，独立 Indexer、融合投影和 Embedding 均冻结。以下为 48 层合计的理论估算，单 Token 列按均匀 Top-16 且含总是执行的共享分支。共享 A 的执行列按调用的因子元素计，不能拿它作持久存储量。

|更新位置（48 层）|总可训练参数|单 Token 执行涉及的 LoRA 因子元素数|可训练 Router 元素数|
|---|---:|---:|---:|
|Attention|92.90 M|92.90 M|0|
|再加 Shared|131.24 M|131.24 M|0|
|再加 32 个路由专家|1358.07 M|207.91 M|0|
|上述 32 个专家共享 $A$|669.35 M|207.91 M|0|
|Attention、Shared 与全部 256 个专家|9945.91 M|744.65 M|0|
|上一行另训 Router|10021.40 M|744.65 M|75.50 M|

最后两行只差 Router 是否更新。总参数列已包含可训练 Router，执行列只数 LoRA 因子。每层从 256 个专家中选 16 个，若其中 32 个挂有分支且路由均匀，平均命中 $16\times32/256=2$ 个。于是持久参数约为 $131.23584+48\times32\times0.79872=1358.07$ M，执行列约为 $131.23584+48\times2\times0.79872=207.91$ M。真实训练按层记录每个专家接收的 Token 数 $n_e$，设适配集合为 $S$、原始 Token 数为 $N$，则命中率为 $\sum_{e\in S}n_e/(16N)$，每个 Token 的平均命中个数为 $\sum_{e\in S}n_e/N$。另查负载最高和最低的专家，识别拥塞与样本不足。

批次越大，单 Token 的稀疏性越难转化为整批的稀疏性。若各 Token 独立均匀路由，$N$ 个 Token 对 $m$ 个适配专家的期望覆盖数是 $m[1-(1-k/E)^N]$。取 $m=32,k=16,E=256$，只看一个 Token 是 2 个，64 个 Token 已约为 31.49 个。梯度缓冲和优化器状态一般仍要为全部安装的分支预留。

### 共享因子和专家并行

同一层的 32 个专家若逐投影共享 $A$，每层少存 $31\times32(2\times6144+2176)$ 个元素。表中仍按每次调用读取因子计数。若 Gate 和 Up 各自在分发前为同一输入算一次共享的 $Ax$，多个专家便能复用结果。Down 的输入已经过各自的非线性变换，通常仍要分开算。框架若将专家堆成三维参数，需核对 PEFT 的 `target_parameters` 和专家维度 [[8]](#ref-8)。

共享 $A$ 让各专家从相同输入子空间取特征，独立的 $B_i$ 决定输出方向。共享 $B$ 则让所有修正落在同一个输出子空间。若专家内部只有部分通道响应新任务，可以联合选择 Gate、Up 的对应行和 Down 的对应列 [[36]](#ref-36)，或按重要性分配不同的 $r_i$。更细粒度的块对角或逐权重掩码要考虑内核是否支持。关于模块和粒度的比较可参阅 MoE 实证研究 [[37]](#ref-37) 的消融。Grouped GEMM 可以把同形状的专家调用分组，秩过于分散或每组 Token 太少时，启动和填充开销可能抵消节省的计算。

专家并行（EP）下，Dispatch 按路由把 Token 表示送到专家所在设备，Combine 将输出送回并加权合并，反向还要交换对应梯度。即使专家全部冻结，这些激活传输也可能保留。参数梯度同步发生在持有同一可训练参数副本的设备之间，例如同一专家的数据并行副本或跨 EP 复制的共享 $A$。

设数据、张量、专家并行度为 $D,T,H$，每个来源 rank 有 $N$ 个 Token，层数 $L$，隐藏宽 $d$。按 BF16、张量并行均分载荷、无容量填充、路由目的与来源独立估算。若本地有 $P_{\rm local}$ 个训练元素，环形 All-Reduce 和前反向共四次专家交换的单 rank 发送字节分别为

$$
\begin{aligned}
V_{\rm DP}&=2\frac{D-1}{D}\,2P_{\rm local},\\
V_{\rm EP}&=4LNk\frac{2d}{T}\left(1-\frac1H\right).
\end{aligned}
$$

默认 $D=4,T=2,H=8,N=256$，公共分支按 TP 均分，独立专家分支再按 EP 均分。在适配 32 个独立路由专家的假设下，单 rank 逻辑发送量为 DP 约 0.427 GB、EP 约 **4.228 GB**，100 GB/s 下后者折合 42.28 ms。两者约在每 rank 26 个 Token 时等量。这里分别计算逻辑载荷，公共副本的额外归约、实际拓扑和通信重叠需结合进程组测量。

把适配专家从 32 个扩到 256 个，DP 同步的梯度增多，EP 仍按每个 Token 选 16 个专家发送。把 Top-K 减半，EP 载荷才随之减半。若重新放置专家或改变 Token 的来源分布，还要把公式里的均匀跨设备比例换成路由日志测得的远端分配比例。

把固定命中前 16 个专家的比例从 0 调到 50%，其余 Token 仍均匀路由。前 32 个专家都安装分支时，平均命中从 2 增至 9，EP 总发送估算保持不变。每个热门专家却平均要处理这批输入中的 136 个 Token，冷门专家只有 8 个。即使总字节数不变，最忙设备也可能拖长整步时间。

<iframe src="images/lab-moe.html" title="专家覆盖、共享因子与每个并行进程的通信量" loading="lazy" style="width:100%;height:840px;border:0"></iframe>

类似的计数也适用于循环和混合架构。若一个 Recurrent Transformer 块重复调用四次并共享分支，持久状态只付一次，分支前向却要算四次。GDN 或 SSM 的门控和状态投影会改变信息在时间上的保留方式。比较它们与输出投影时，还要记录反向跨越的时间长度和保存的状态。

**下一轮先查路由日志。** 按层对比误诊样本和正确样本的专家命中率、每专家 Token 数，再看最忙 rank 的收发量和等待时间。若误诊持续集中在少数专家且样本足够，先只给这些专家加分支，与共享路径对照。若各组命中分布接近、只有某个 rank 拖慢整步，先调整专家放置或负载均衡，再决定是否扩大适配范围。

## 多模态大模型微调

设备诊断从读取报错代码扩展到看表盘、听异响时，输入端也承担了任务。沿 @fig-peft-modules 从左上角的图像到右下角的动作头，感知、对齐、联合推理和输出控制依次影响结果。若只看最终成功率，很难决定下一轮该训练哪一段。

![模块化多模态模型的适配位置。视觉和音频通过连接器进入主干，文本走嵌入路径，任务损失可从不同输出头传回。](images/vlm-modules.png){#fig-peft-modules}

以视觉输入为例，令 $z_v=E_v(I;\theta_v)$，$h_v=P(z_v;\theta_p)$，$y=F([h_v,h_t];\theta_l)$。一种混合微调方案是 $\Delta\theta_v=0$，全量更新 $\theta_p$，对 $\theta_l$ 中选定的矩阵使用 $sBA$。若把 $g_v$ 记为损失对视觉前缀 $h_v$ 的梯度，则连接器梯度为 $(J_{\theta_p}P)^\mathsf T g_v$，这里转置作用于整个雅可比矩阵。只有继续训练视觉编码器，才需要再向前求 $(J_{z_v}P)^\mathsf T g_v$。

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

解冻视觉末层后，缓存点要移到可训练层之前。若只提高图像分辨率，还要区分视觉编码器的序列增长与送入 LLM 的前缀增长。固定长度的查询模块可以让两者变化不同步。

### 分辨率、帧数与缓存位置

对直接拼接模态 Token 的模型，$T_{\rm total}=T_{\rm text}+T_{\rm image}+T_{\rm video}+T_{\rm audio}$。一段音频有 $n$ 个采样点，分析窗步幅为 $h$，再下采样 $q$ 倍，忽略边界时约产生 $n/(hq)$ 个位置。视频还要看时间压缩和空间合并。工程实现可对照 Qwen2.5-VL [[38]](#ref-38)。若使用独立交叉注意力，还要按查询长度与媒体长度的乘积核算。

下面的 LLMSys-VLM 假定逐帧编码，视觉骨干有 32 层、宽度 2048、前馈宽度 8192。448 像素的正方形图像用边长 14 的 Patch 划成 $32^2=1024$ 个位置。编码后每 $2\times2$ 格合成一个等宽向量，得到 256 个视觉 Token。拼上 1024 个文本位置后，50B 主干每层保留一份 BF16 输入共约 1.01 GB。改成 16 帧，序列增至 5120，边界激活为 4.03 GB。把合并边长调到 4 能压低主干开销，却不改变合并前的视觉计算。

两层 Projector 的形状为 $2048\to4096\to6144$，共 33.55M 个权重。与主干 Rank 64 联合训练时共 721.81M 个参数。令两块权重元素数为 $P_1,P_2$。视觉端冻结时，第一层只做前向和权重梯度，第二层还要算输入梯度，故每个视觉 Token 共约 $4P_1+6P_2$ FLOPs。再解冻视觉端，第一层多出 $2P_1$，视觉骨干也要恢复反传。

<iframe src="images/lab-vlm.html" title="分辨率、帧数、视觉特征缓存与训练策略" loading="lazy" style="width:100%;height:840px;border:0"></iframe>

图文混合训练可以按合并后的长度分桶，打包时隔离不同样本的注意力。若把 Dense 换成 MoE，还应分模态观察路由直方图。大量视觉 Token 可能挤占少数专家的容量，此时只给文本高频专家增加秩，未必能改善感知。原生多模态或 Omni 模型可能共享早期层，可对照模态专属分支和共享分支，同时验收语音、文本等输出。

视觉语言动作模型（VLA）还要区分动作表示。OpenVLA [[39]](#ref-39) 将动作离散化，适配结果可以从动作 Token 的预测误差检查。采用连续动作流的模型 [[40]](#ref-40) 则要检查动作块的速度预测与闭环执行成功率。对于 JEPA 一类在表征空间预测未来的模型，先固定编码器检查预测器，再判断是否需要一起改变状态表征。

**下一轮先做表盘配对测试。** 补充人工读数后答案改善，再用视觉特征探针检查刻度信息。若探针读得准而模型读错，先只训 Connector。若探针也读不准，先核对裁剪和分辨率，再与解冻视觉末层的方案比较。若人工读数正确、单位仍错，转向语言侧，单测字段和换算。

## Diffusion 与 Flow 模型微调

让模型解释一段机械臂视频，可以用自回归损失 $\mathcal L_{\rm AR}=-\sum_j\log p_\theta(x_j\mid x_{<j})$ 监督回答。要求模型生成这段视频时，同一句话变成了条件，预测对象换成带有时间和空间坐标的张量。两者都可以在投影层训练低秩增量，误差信号的来源和计算次数却很不一样。

### 一次监督更新预测什么

给定提示「红色机械臂抓起蓝盒」，把训练视频编码为干净的 latent $z_0$，另采样同形状噪声 $\epsilon$ 和时间步 $t$。@fig-peft-dit 的三条输入路径在生成骨干汇合，Transformer 同时接收带噪张量、时间嵌入和文本条件 $c$。损失直接比较连续张量，梯度经输出投影返回条件注入层、注意力和 MLP 中选定的分支。

![DiT 的监督训练路径。VAE 提供潜变量，噪声、时间和文本分别参与构造输入与条件，底部损失监督选定的注意力和 MLP 分支。](images/dit-training.png){#fig-peft-dit}

以噪声预测为例，构造 $z_t=\alpha_t z_0+\sigma_t\epsilon$，最小化 $\mathbb E\Vert f_\theta(z_t,t,c)-\epsilon\Vert_2^2$。在 Flow Matching [[42]](#ref-42) 中，若采用从数据指向噪声的直线插值 $z_t=(1-t)z_0+t\epsilon$，则目标速度为 $\partial_t z_t=\epsilon-z_0$，损失换成 $\mathbb E\Vert v_\theta(z_t,t,c)-(\epsilon-z_0)\Vert_2^2$。生成时从 $t=1$ 向 0 积分。反过来定义时间，速度符号也要跟着变。

DiT [[11]](#ref-11) 是骨干架构，训练目标由噪声过程和预测参数化决定。原始 DiT 用类别条件，文本和图像联合注意力可参考 MMDiT [[12]](#ref-12)。实际注入前要像检查 FLUX.2 训练代码 [[19]](#ref-19) 那样核对条件投影、时间采样和损失目标，不能假定每种骨干都有独立的交叉注意力。

以潜空间扩散模型 [[41]](#ref-41) 为例，冻结 VAE 可保持潜变量坐标稳定。固定裁剪、采样和文本处理时，可以缓存干净 latent 与冻结文本编码器的输出，每轮再抽噪声和时间。若缓存的是一次随机采样的 latent，就同时固定了这次编码噪声。训练文本概念向量、改变字幕或启用随机裁剪后，相关缓存也必须随之更新。

::: {.callout-note collapse="true"}
### 进阶阅读：主体、条件控制与卷积适配

要生成同一台机械臂，可以用 DreamBooth [[43]](#ref-43) 将少量参考图与特定标识关联，并用类别样本约束先验漂移。DreamBooth 定义训练样本与目标，可以和 LoRA 搭配。Textual Inversion [[44]](#ref-44) 只学习概念嵌入，模型其余部分冻结，适合先检验已有特征能否表示目标主体。

若每次都要按输入轮廓摆放手臂，ControlNet [[45]](#ref-45) 通过可训练条件分支向冻结骨干注入多尺度残差，零初始化的连接使新增路径起初不扰动基座。若输入是产品参考照片，IP-Adapter [[46]](#ref-46) 用独立的图像注意力读取参考特征，再与文本条件的结果相加。前者要保存条件分支激活，后者多出图像键值和注意力计算。

U-Net 的卷积核为 $C_o\times C_i\times k_h\times k_w$。无分组时，将输入通道与核展平再分解，可用一次空间卷积降到 $r$ 通道，接一次 $1\times1$ 卷积升维，参数为 $r(C_i k_h k_w+C_o)$。LoCon 将适配扩展到卷积，LoHa 用两个低秩结果逐元素相乘，LoKr 用 Kronecker 积构造增量 [[47]](#ref-47)。这些结构的参数预算要按实际因子逐一求和。
:::

### 一次训练和一轮采样各算几遍

@fig-peft-rollout 左侧的训练样本提供了构造监督目标所需的信息，模型可以直接跳到随机时间步。右侧只有初始噪声和条件，要先生成可评分的结果。两侧的蓝框分别承担一次预测和整条轨迹之后的评分。

![监督生成微调与在线生成 RL。左侧从已知样本加噪，右侧反复调用策略后才得到奖励。](images/dit-rollout.png){#fig-peft-rollout}

DDPO [[49]](#ref-49) 将逐步去噪视作决策序列。Diffusion-DPO [[50]](#ref-50) 可利用已有偏好对，比较模型相对参考模型的去噪误差。Flow-GRPO [[51]](#ref-51) 在采样阶段引入随机性，利用同条件下多份样本的相对奖励。DiffusionNFT [[52]](#ref-52) 则把正负反馈带回前向加噪过程构造流匹配训练信号。选择 LoRA 可以改变更新成本，却不会自动减少生成候选的次数。

|训练方式|一次更新的信号|主要开销|
|---|---|---|
|单时间步监督|已知噪声或插值速度，在采样点直接回归|该步前向、反向与保存的激活|
|生成 RL 的一种做法|多步 rollout 后给完整视频打分，按优势加权更新采样策略|反复调用骨干、奖励评估和轨迹保存或重算，通常无需贯穿整条轨迹反传|

若每帧有 $N$ 个 Token，$F$ 帧全局注意力的分数矩阵有 $(FN)^2$ 个元素，降低 Rank 不能缩短这条序列。要判断是否值得增加时空分支，先算一轮候选视频的生成预算。

### 视频长度如何放大训练成本

潜变量形状为 $F_l\times H_l\times W_l$，时空 Patch 为 $(p_t,p_h,p_w)$。在整除时 $T_{\rm latent}=(F_l/p_t)(H_l/p_h)(W_l/p_w)$，有填充时各维分别向上取整。下面将时间总压缩设为 4，空间每轴总压缩设为 16。120 帧、边长 512 的视频得到 $t=30$ 组时间位置，每组 $n=1024$ 个空间位置。再加 $c=256$ 个文本位置，全局和分解注意力的每层位置对分别为

$$
\begin{aligned}
J_{\rm full}&=(tn+c)^2,\\
J_{\rm split}&=tn^2+nt^2+2ctn+c^2.
\end{aligned}
$$

第二式把视觉位置对分解为逐帧空间注意力与逐位置时间注意力，保留双向文本交互。位置对从 959.51M 降至 48.17M。实际分解层可能增加投影，这里固定同一组投影来隔离位置对的影响。位置对描述运算规模，分块内核不必把整张分数矩阵保存在显存。

LLMSys-DiT 取 40 层、宽度 $d=6144$，每层四个方阵投影和两个连接 18432 维的前馈投影。令 $P,P_L$ 为这些矩阵和分支的全模型元素数，$S=tn+c$，$C_a=4LdJ$ 为注意力前向运算量。单次前向约为 $2(P+P_L)S+C_a$，一次监督更新约为 $(4P+6P_L)S+3C_a$。采样按网络评估次数、条件分支数、候选数相乘，每次只算前向。默认全局注意力下，监督更新约为 4.75 PFLOPs，30 次采样约为 56.83 PFLOPs，尚未加奖励与策略更新。

<iframe src="images/lab-dit.html" title="视频时空分解、低秩激活与多步生成成本" loading="lazy" style="width:100%;height:840px;border:0"></iframe>

在帧数曲线上把 Rank 从 64 提到 256。若每层六个分支都保存 BF16 的 $Ax$，这部分为 $2LS\cdot6r$ 字节，增长四倍，而每层入口隐藏态 $2LSd$ 不变。使用整层检查点时可以重算前者，两条曲线展示不同张量的大小，不能直接相加当作峰值。

扩散式语言模型还需换掉回归目标。例如 LLaDA [[48]](#ref-48) 对被掩码的离散位置预测词元分布，监督来自恢复缺失符号。迁移到视频世界模型时则要区分生成外观与预测状态转移，可固定初始帧和动作条件，分别测短期重建和多步预测漂移。

**下一轮先给机械臂视频分两类错误。** 固定提示、随机种子和采样步数，统计机械臂与盒子颜色同时正确的视频占比，以及两帧都能看见机械臂的相邻帧对中结构断裂的比例。颜色绑定差而动作连贯，先改条件投影。颜色稳定但跨帧断裂，先改时空注意力。每次只动一组模块，同时检查抓取成功率，防止模型靠减少运动改善一致性。

## 能力适配与动态部署

设备诊断上线前，先用固定的故障样本检查诊断准确率、单位换算和旧任务退化，再在相同硬件、序列长度和微批下测量峰值显存与每秒监督 Token 数。固定秩和固定参数预算回答不同的问题，可以先用小模型把对照跑通。

### 当学习目标从示范转向奖励

用 SFT 微调时，每个标注答案提供直接监督。DPO 通常要计算优选与拒绝回答在当前策略和固定参考模型下的对数概率。若参考策略恰好等于基座，可以关闭分支得到参考输出。若参考策略已经带有 SFT 增量，必须保留那个版本或预先缓存对应数据的参考分数。只关闭当前分支会改变比较基准。

在可验证奖励训练（RLVR）中，一道题可以采样多个推理过程，再按测试结果评分。Agent 的轨迹还包括工具返回和环境等待。把一次迭代拆成采样、评分、更新和策略同步四段，分支大小直接影响更新和同步，未合并的分支还会增加采样时的推理开销。若同步 688.26M 个 BF16 分支元素，每份约 1.38 GB，在 25 GB/s 下理想传输约 55 ms。多副本广播、重排和等待新版本都要另计。

训练进程发布时记录基座、分支和采样版本，Rollout 进程在约定的批次边界切换。多任务共训可按样本选择不同分支，分别维护梯度和优化器状态。若各任务共享主干且主干也在更新，旧分支的输入分布会跟着变化。持续学习应同时复测新任务、旧任务与通用能力。已有实验同时观察到适配不充分和遗忘较少 [[53]](#ref-53)，需要分开测量这两种现象。

::: {.callout-note collapse="true"}
### 进阶阅读：多个能力怎样组合

选择一个适配器时 $W'=W_0+\Delta W_i$。静态组合时先指定系数，令 $\Delta W_i=s_iB_iA_i$，可将多个增量写成一个较宽的分支。

$$
\sum_i\lambda_i\Delta W_i=
\begin{bmatrix}\lambda_1s_1B_1&\cdots&\lambda_ns_nB_n\end{bmatrix}
\begin{bmatrix}A_1\\\vdots\\A_n\end{bmatrix}.
$$

增量秩最多为各秩之和，还受输入输出维度限制。分别把 $A_i$ 和 $B_i$ 相加再相乘会出现 $B_iA_j$ 交叉项，结果通常不同。即使精确求和，两个任务也可能对相同方向提出相反要求。可以像 LoraHub [[54]](#ref-54) 那样利用少量目标样本选择组合系数。若系数随输入变化，MoLE [[55]](#ref-55) 一类门控方案可写成 $y=W_0x+\sum_i g_i(x)s_i B_iA_i x$，通常无法提前合成一个固定矩阵。

Model Soup 对兼容检查点求平均，Task Arithmetic 对相同起点的任务增量做运算。TIES [[56]](#ref-56) 筛掉小增量并协调冲突符号，DARE [[57]](#ref-57) 随机丢弃增量元素再缩放。这些操作发生在权重组合阶段。若组合后还需维持原秩，可对结果做截断分解，并把截断前后质量与每个原始任务一并验收。
:::

### 合并权重还是动态加载

多个租户共用基座时保留独立 Adapter，连同基座版本、目标矩阵和缩放参数一起发布。固定只部署一个版本时，PEFT 的合并实现 [[13]](#ref-13) 可将 $W_0+sBA$ 写回权重。合并前后对同一批输入比较 logits 和任务指标。量化部署还要在重新量化后复测一次。

@fig-peft-serving 上排的领域、Agent 和用户 Adapter 独立管理。中间管理器按请求完成 Load、Switch、Merge 或 Route，下方 Training、RL Rollout、Serving 共用基座标识。物理权重能否复用取决于副本与设备布局。请求应关联基座版本、Tokenizer、目标层、Rank、Scaling、量化与 Adapter 版本，否则同名增量可能得到不同预测。端侧设备也可采用这一契约，下载能力增量并保留可切换的策略版本。

![共享基座上的训练、Rollout 与多 Adapter 服务](images/adapter-serving.png){#fig-peft-serving}

Punica [[14]](#ref-14) 和 S-LoRA [[15]](#ref-15) 的服务设计把同一基座的请求并入批次，按请求或 token 聚合低秩算子、加载或分页不同 Adapter。适配请求越分散，冷加载、显存缓存、分桶效率和尾延迟越重要。

::: {.callout-note collapse="true"}
### 进阶阅读：aLoRA 的前缀缓存边界

若在激活前整个因果前缀走相同基座路径，则可以复用已有基座 KV。Activated LoRA [[16]](#ref-16) 通过调用序列建立这一边界。如 @fig-peft-alora 所示，触发串之前使用基座，匹配触发串后从其起点应用 Adapter。触发串及之后产生的缓存取决于所用增量。复用前缀还要求 token、位置、Mask、基座版本及实现兼容，不能仅凭文本内容相同复用缓存。

![Activated LoRA 的调用边界与可复用基座前缀](images/alora-cache.png){#fig-peft-alora}

调用序列若从第 101 个 Token 开始，最多可直接复用此前 100 个 Token 的兼容基座缓存。切回基座时要丢弃从第 101 个 Token 起由增量生成的缓存，并按基座路径重新计算。
:::

### 同一份 Adapter 怎样验收

以目标矩阵实验中的 Q/V 分支为例。把导出的因子重新加载到干净基座上，先确认与训练结束的模型输出一致。随后从同一份基座分别构建合并版和量化版。下面是[验收脚本](images/peft-tiny.py)在 CPU 上生成的记录，表中摘要取 SHA-256 前 12 位，脚本输出完整值。

|记录项|本次交付值|
|---|---|
|基座与分支版本|单层读数模型 `5ff5d3d0206d`，Q/V 分支 `4a091b0ef57c`|
|目标与缩放|`q.weight`、`v.weight` 两个完整的 $48\times48$ 矩阵，各有独立因子，$r=8$、$\alpha=8$、$s=1$|
|训练与导出|PyTorch 2.6.0，FP32 训练与导出，学习率 0.01，用上述 FP32 基座合并|
|固定输入|测试集 `06d5b366506f`，1024 条，比较最后位置全部 10 个 logits|
|量化范围|仅合并后的 Q、V 权重逐输出行对称量化为 INT8，再反量化到 FP32 计算|

以动态加载的 logits 为参照，取所有样本和类别上的最大绝对差。合并前关闭 Dropout，固定输入、位置和掩码。本例把 FP32 合并的最大绝对差上限设为 $10^{-4}$，量化后另看任务质量。

|执行路径|最大绝对差|测试 NLL|答对数|
|---|---:|---:|---:|
|动态加载|0|0.00488713|1024/1024|
|FP32 合并|$7.63\times10^{-6}$|0.00488713|1024/1024|
|合并后量化回读|0.02576|0.00490876|1024/1024|

三组答对数相同，量化后 NLL 已有变化。这里测的是权重舍入误差，未测 INT8 内核。设备诊断发布前还应预先规定各故障类别可接受的漏判率。若浮点合并已超差，先检查基座版本、切片顺序和缩放。若只有量化版超差，再逐层恢复高精度定位敏感矩阵。

QLoRA 训练还要保存量化基座版本、码表、分块与尺度。若要复现训练时的动态路径，合并起点应为该版本反量化得到的 $D(Q(W_0))$。若改用原始浮点 $W_0$ 合并，增量相同也会引入基座差异，应另记版本并重做三路验收。融合 QKV 还需登记实际张量名、切片索引和排列方式。

### 一份基座能节省多少交付空间

仍用同一个 50B 基座。训练时分支每参数占 16 B，导出 BF16 权重时只需 2 B，文件中的张量载荷为 $S_A=2P_L$。按 25 GB/s 单向带宽加载一次，理想时间为 $S_A/b$。下表的 100 项能力各有独立分支，基座只保留一份。

|50B · Rank 64|单份分支|加载一次|共享交付合计|
|---|---:|---:|---:|
|Q/V 独立切片|0.18 GB|7.30 ms|119.08 GB|
|主干线性投影|1.38 GB|55.06 ms|238.49 GB|

计算总量时使用未舍入的元素数。若每项能力都独立保存一份合并后的 BF16 模型，100 份约为 10.08 TB。一般地，独立交付需 $NS_0$，共享需 $S_0+NS_A$。当 $S_A<S_0$，共享方案在 $N>S_0/(S_0-S_A)$ 时开始节省空间。这里不计文件元数据、KV 缓存和额外副本。

<iframe src="images/lab-serving.html" title="共享基座与独立模型的权重存储和加载量" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

这一曲线可以反过来做服务容量设计。将常用增量驻留设备，冷 Adapter 放主机或存储层，按实测命中分布检查 P99；不断加载基座副本的服务拓扑则要把每个副本计入常驻预算。在线采用 per-request Adapter 时，还需权衡保持独立分支带来的计算与调度开销，以及合并后牺牲的切换能力。

## 总结与思考

回到开篇，固定 Rank 64，50B 从 Q/V 扩到主干后，**可训练参数变为 7.54 倍**。两组都要做冻结基座的前向和输入梯度计算。从 189.95 增至 193.53 GFLOPs/Token，**线性层 FLOPs 只增加约 1.9%**。**实际训练吞吐**还受小矩阵算子的硬件利用率、显存带宽、重算和通信影响，必须单独测量。

在同一份留出集和相同训练预算下，先固定 Rank 比较扩大目标矩阵覆盖的收益，再固定表现较好的目标层，比较增加 Rank 的收益。若两者仍达不到质量目标，用小规模全参数微调或分层解冻做基线。若训练损失已经很低而旧任务退化，先检查数据配比和分支隔离。

质量达标后，先核算静态状态，再实测峰值显存和步时，最后检查导出体积与加载延迟。基座权重占主导时，对照浮点和量化基座。峰值随序列长度明显变化时，先调整微批与重算。每次改变精度或交付路径，都用同一批输入重新验收。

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
20. []{#ref-20}**原始论文** Armen Aghajanyan 等，[Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)，arXiv:2012.13255
21. []{#ref-21}**原始论文** Neil Houlsby 等，[Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751)，arXiv:1902.00751
22. []{#ref-22}**原始论文** Xiang Lisa Li 等，[Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190)，arXiv:2101.00190
23. []{#ref-23}**原始论文** Elad Ben-Zaken 等，[BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models](https://arxiv.org/abs/2106.10199)，arXiv:2106.10199
24. []{#ref-24}**原始论文** Brian Lester 等，[The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691)，arXiv:2104.08691
25. []{#ref-25}**原始论文** Haokun Liu 等，[Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/abs/2205.05638)，arXiv:2205.05638
26. []{#ref-26}**原始论文** Soufiane Hayou 等，[LoRA+: Efficient Low Rank Adaptation of Large Models](https://arxiv.org/abs/2402.12354)，arXiv:2402.12354
27. []{#ref-27}**原始论文** Fabian Paischer 等，[Parameter Efficient Fine-tuning via Explained Variance Adaptation](https://arxiv.org/abs/2410.07170)，arXiv:2410.07170
28. []{#ref-28}**原始论文** Dawid J. Kopiczko 等，[VeRA: Vector-based Random Matrix Adaptation](https://arxiv.org/abs/2310.11454)，arXiv:2310.11454
29. []{#ref-29}**原始论文** Weiyang Liu 等，[Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization](https://arxiv.org/abs/2311.06243)，arXiv:2311.06243
30. []{#ref-30}**原始论文** Vladislav Lialin 等，[ReLoRA: High-Rank Training Through Low-Rank Updates](https://arxiv.org/abs/2307.05695)，arXiv:2307.05695
31. []{#ref-31}**原始论文** Yixiao Li 等，[LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models](https://arxiv.org/abs/2310.08659)，arXiv:2310.08659
32. []{#ref-32}**原始论文** Longteng Zhang 等，[LoRA-FA: Efficient and Effective Low Rank Representation Fine-tuning](https://arxiv.org/abs/2308.03303)，arXiv:2308.03303
33. []{#ref-33}**原始论文** Jiawei Zhao 等，[GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection](https://arxiv.org/abs/2403.03507)，arXiv:2403.03507
34. []{#ref-34}**原始论文** Rui Pan 等，[LISA: Layerwise Importance Sampling for Memory-Efficient Large Language Model Fine-Tuning](https://arxiv.org/abs/2403.17919)，arXiv:2403.17919
35. []{#ref-35}**原始论文** Tim Dettmers 等，[8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861)，arXiv:2110.02861
36. []{#ref-36}**原始论文** Zhentao Tan 等，[From Experts to Sub-experts: Fine-grained Parameter-Efficient Fine-Tuning for MoE LLMs](https://arxiv.org/abs/2609.25655)，arXiv:2609.25655
37. []{#ref-37}**原始论文** Minglei Li 等，[An Empirical Study of Parameter-Efficient Fine-Tuning for Mixture-of-Experts LLMs](https://arxiv.org/abs/2610.26370)，arXiv:2610.26370
38. []{#ref-38}**原始论文** Shuai Bai 等，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)，arXiv:2502.13923
39. []{#ref-39}**原始论文** Moo Jin Kim 等，[OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246)，arXiv:2406.09246
40. []{#ref-40}**原始论文** Kevin Black 等，[$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)，arXiv:2410.24164
41. []{#ref-41}**原始论文** Robin Rombach 等，[High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)，arXiv:2112.10752
42. []{#ref-42}**原始论文** Yaron Lipman 等，[Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)，arXiv:2210.02747
43. []{#ref-43}**原始论文** Nataniel Ruiz 等，[DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242)，arXiv:2208.12242
44. []{#ref-44}**原始论文** Rinon Gal 等，[An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion](https://arxiv.org/abs/2208.01618)，arXiv:2208.01618
45. []{#ref-45}**原始论文** Lvmin Zhang 等，[Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)，arXiv:2302.05543
46. []{#ref-46}**原始论文** Hu Ye 等，[IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721)，arXiv:2308.06721
47. []{#ref-47}**原始论文** Shih-Ying Yeh 等，[Navigating Text-To-Image Customization: From LyCORIS Fine-Tuning to Model Evaluation](https://arxiv.org/abs/2309.14859)，arXiv:2309.14859
48. []{#ref-48}**原始论文** Shen Nie 等，[Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)，arXiv:2502.09992
49. []{#ref-49}**原始论文** Kevin Black 等，[Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301)，arXiv:2305.13301
50. []{#ref-50}**原始论文** Bram Wallace 等，[Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908)，arXiv:2311.12908
51. []{#ref-51}**原始论文** Jie Liu 等，[Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470)，arXiv:2505.05470
52. []{#ref-52}**原始论文** Kaiwen Zheng 等，[DiffusionNFT: Online Diffusion Reinforcement with Forward Process](https://arxiv.org/abs/2509.16117)，arXiv:2509.16117
53. []{#ref-53}**原始论文** Dan Biderman 等，[LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)，arXiv:2405.09673
54. []{#ref-54}**原始论文** Chengsong Huang 等，[LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition](https://arxiv.org/abs/2307.13269)，arXiv:2307.13269
55. []{#ref-55}**原始论文** Xun Wu 等，[Mixture of LoRA Experts](https://arxiv.org/abs/2404.13628)，arXiv:2404.13628
56. []{#ref-56}**原始论文** Prateek Yadav 等，[TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708)，arXiv:2306.01708
57. []{#ref-57}**原始论文** Le Yu 等，[Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099)，arXiv:2311.03099
