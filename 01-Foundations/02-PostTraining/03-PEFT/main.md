<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.3 参数高效微调

::: {.source-credit}
By: 李亚鹏, ZOMI
:::

给同一个 50B 模型加一项设备诊断能力，显存只够保存一部分训练状态。把低秩分支从查询和值投影扩到主干线性层，可训练参数会增加约 7.5 倍。每个 Token 的训练计算也会增加这么多吗？先找出梯度必须经过哪些矩阵，再决定把有限的参数放在哪里。

## Full FT、LoRA 与 QLoRA 的更新路径

|方案|基座权重|更新对象|优先检查的资源|
|---|---|---|---|
|全参数微调（Full FT）|浮点，可训练|全部目标权重|梯度和优化器状态|
|LoRA [[1]](#ref-1)|冻结|选定矩阵旁的低秩分支|基座驻留、分支状态和激活|
|QLoRA [[2]](#ref-2)|低比特冻结，计算时反量化|浮点低秩分支|量化常量、临时工作区和峰值显存|

@fig-peft-qlora-paper 中绿色箭头表示梯度传播，蓝色箭头表示参数更新。LoRA 的绿色箭头仍然穿过冻结层，把误差信号送回更早的分支。QLoRA 进一步压缩基座，图右侧的分页优化器允许在显存压力较大时把部分状态移到主机，代价是额外的数据移动。

![Full FT、LoRA 和 QLoRA 的状态、梯度与分页数据流。Dettmers 等，论文图 1 [[2]](#ref-2)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)](images/qlora-paper-fig1.png){#fig-peft-qlora-paper}

### 冻结矩阵为什么仍要反向计算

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

::: {.callout-note collapse="true"}
### 进阶阅读：数值复算与低秩分支变体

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

|要改什么|代表方法|验证时固定什么|
|---|---|---|
|秩分配|AdaLoRA [[3]](#ref-3)|全模型总参数预算|
|分支缩放|rsLoRA [[4]](#ref-4)|目标模块和优化器|
|初始化|PiSSA [[5]](#ref-5)、LoRA-GA [[6]](#ref-6)|起始有效权重和训练步数|
|参数化|DoRA [[7]](#ref-7)|任务数据和峰值显存|
:::

## 目标矩阵、秩预算与训练开销

LLMSys-50B 的 64 层由 48 层 GDN 与 16 层 Gated GQA 构成。GDN 的 $Q,K,V$ 合并投影输出宽度为 $2K+U=12288$，其余可适配线性投影含输出门控、两个宽为 64 的控制投影和输出投影。Gated GQA 的 Q 与输出门控可合封为 16384 宽，K、V 各 1024，O 的输入宽 8192。两类层都有三块 $6144\leftrightarrow 30720$ 的 SwiGLU 矩阵。给融合 QKV 整块挂一个 Adapter 与分别修改 Q/V 切片是两个参数化方案，后者需要支持切片的实现。下表的 Q/V 使用独立因子，Q 门控保持冻结。

| 目标范围 | Rank 64 参数量 | 占冻结规格 Backbone | 主要可改变的路径 |
|---|---:|---:|---|
| Q/V 子矩阵 | 91.23 M | 0.181% | 查询与值表示 |
| Attention 投影 | 235.27 M | 0.467% | 含 GDN 门控与 Gated GQA 输出 |
| MLP | 452.98 M | 0.898% | SwiGLU 通道变换 |
| 主干线性投影 | 688.26 M | 1.365% | 上述 Attention 和 MLP 联合 |

在这里，主干线性投影不计输入 Embedding、LM Head、N-gram 融合投影及卷积/归一化。应用到具体框架时，all-linear 的规则以 PEFT 文档 [[8]](#ref-8) 和模型实现为准。要学新增词或改变词表输出，可分别训练输入 Embedding 的指定行、LM Head 或带适配分支的整个投影。权重绑定的模型还要确认输入输出是否保持同权。窄门控的名义秩若超过输出维数，参数仍可增加，有效矩阵秩上限已饱和。

按[模型规格](../../../model-spec.md)的教学近似，主干线性层有约 47.35B 个参数。需要输入梯度时，把线性层开销写成 $4P+6P_L$。第一项约 189.4 GFLOPs/Token，两种方案都要支付。变化的是后面的低秩分支。

|Rank 64 工作点|可训练参数|按每参数 16 B 的分支状态|线性层 GFLOPs/Token|
|---|---:|---:|---:|
|只改 Q/V|91.23M|1.46 GB|189.95|
|覆盖主干线性投影|688.26M|11.01 GB|193.53|

从 Q/V 扩到主干，分支状态多约 9.55 GB，计算量却只增加 $(193.53-189.95)/189.95\approx1.88\%$。试着在下面的实验里只切换目标矩阵。两条曲线的斜率不同，原因是冻结基座对参数增量的贡献为零，对计算的贡献却很大。

<iframe src="images/lab-dense.html" title="Dense LoRA 参数量和训练 FLOPs" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

::: {.callout-note collapse="true"}
### 进阶阅读：把训练状态与激活分开核算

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
:::

## MoE、多模态和生成模型的适配位置

### MoE 的错误集中在哪些专家

若新术语在所有请求中都被误解，先测共享路径。若错误集中在路由到少数专家的领域样本上，再按路由频率选择专家分支。MoE-Sieve [[9]](#ref-9) 提供了基于路由筛选的例子。验收时按领域报告准确率和专家覆盖率，避免平均分掩盖长尾退化。

LLMSys-500B-A40 的每个专家包含三块 $6144\leftrightarrow 2176$ 矩阵，Rank 32 时每专家每层 $p_e=798720$。公共 Attention LoRA 本例只覆盖 DSA 五组主投影，按冻结规格的 Q/KV latent 和展开宽度分别计数，独立 Indexer、融合投影和 Embedding 均冻结。48 层合计的结果如下，单 token 列按均匀 Top-16 且含总是执行的共享分支。共享 A 的执行列按调用的因子元素计，不能拿它作持久存储量。

| 选用的更新位置 | 总可训练参数 | 单 token 适配参数 |
|---|---:|---:|
| Attention-only | 92.90 M | 92.90 M |
| Attention + Shared | 131.24 M | 131.24 M |
| Attention + Shared + 32 个路由专家 | 1358.07 M | 207.91 M |
| 32 个路由专家共享各投影的 $A$，公共分支同上 | 669.35 M | 207.91 M |
| Attention + Shared + 256 个路由专家 | 9945.91 M | 744.65 M |
| 上一行另加完整 Router 矩阵 | 10021.40 M | 820.15 M |

只训练 32 个路由专家时，均匀路由下每个 Token 平均命中 $16\times32/256=2$ 个被适配的专家。状态要为全部 32 个专家保存，计算只随实际命中的分支增长。[改变路由覆盖和共享方式](images/lab-moe.html)

### VLM 读错了表盘，还是填错了字段

给设备面板图片，再给同一张图片的人工读数。若提供读数后能正确填表，先冻结视觉编码器，调整连接器并测小字识别准确率；若原始视觉特征已丢失刻度，再比较解冻末几层的收益。若读数正确却总把秒写进毫秒字段，优先调整语言侧投影，检查字段合法率和换算正确率。视觉指令微调 [[10]](#ref-10) 中的分阶段训练可用于设计这一对照。[视觉前缀与缓存实验](images/lab-vlm.html)

### DiT 与 Flow 应该改颜色还是改结构

同一段视频提示要求「红色机械臂抓起蓝盒」。颜色跟错对象时，先在条件注入相关投影上加分支，对照颜色绑定正确率。若动作顺序正确但机械臂在相邻帧断裂，再扩大到生成骨干的时空注意力，比较结构一致性和原有动作质量。DiT [[11]](#ref-11) 与多模态整流流模型 [[12]](#ref-12) 的条件入口不同，目标模块名要回到实现核对。[视频长度与计算实验](images/lab-dit.html)

## 从训练目标到微调方案

先在固定的设备验收集上测 Q/V，再用同一训练预算加上 MLP。相同秩适合比较资源，质量比较还要对齐看过的样本、调参机会与评测协议。若浮点基座本身已经放不下，再评估 QLoRA；若长序列激活主导峰值，先缩小微批或采用激活重算。

多个租户共用基座时保留独立 Adapter，连同基座版本、目标矩阵和缩放参数一起发布。固定只部署一个版本时，PEFT 的合并实现 [[13]](#ref-13) 可将 $W_0+sBA$ 写回权重。合并前后对同一批输入比较 logits 和任务指标。量化部署还要在重新量化后复测一次。

::: {.callout-note collapse="true"}
### 进阶阅读：多租户服务与前缀复用

### 多租户服务与前缀缓存

@fig-peft-serving 上排的领域、Agent 和用户 Adapter 独立管理。中间管理器按请求完成 Load、Switch、Merge 或 Route，下方 Training、RL Rollout、Serving 共用基座标识。物理权重能否复用取决于副本与设备布局。请求应关联基座版本、Tokenizer、目标层、Rank、Scaling、量化与 Adapter 版本，否则同名增量可能得到不同预测。端侧设备也可采用这一契约，下载能力增量并保留可切换的策略版本。

![共享基座上的训练、Rollout 与多 Adapter 服务](images/adapter-serving.svg){#fig-peft-serving}

Punica [[14]](#ref-14) 和 S-LoRA [[15]](#ref-15) 的服务设计把同一基座的请求并入批次，按请求或 token 聚合低秩算子、加载或分页不同 Adapter。适配请求越分散，冷加载、显存缓存、分桶效率和尾延迟越重要。若在激活前整个因果前缀走相同基座路径，则可以复用已有基座 KV。Activated LoRA [[16]](#ref-16) 通过调用序列建立这一边界。如 @fig-peft-alora 所示，触发串之前使用基座，匹配触发串后从其起点应用 Adapter。触发串及之后产生的缓存取决于所用增量。复用前缀还要求 token、位置、Mask、基座版本及实现兼容，不能仅凭文本内容相同复用缓存。

![Activated LoRA 的调用边界与可复用基座前缀](images/alora-cache.svg){#fig-peft-alora}

对 $N$ 项能力，设完整基座权重大小为 $S_0$、单个 Adapter 大小为 $S_A$、基座保留一个副本。独立交付需 $NS_0$，共享需 $S_0+NS_A$，严格省空间时 $N>S_0/(S_0-S_A)$，前提为 $S_A<S_0$。存储实验默认保留 50B 取整示例，BF16 基座为 100 GB、每个 Rank 64 Adapter 为 0.50 GB，100 项能力时分别为 10.00 TB 和 150.0 GB，相差约 66.7 倍。切换到冻结规格可得到基于 50.42B 参数的结果；秩变化时用线性比例，算例假设目标模块固定。以 25 GB/s 加载单个 0.50 GB Adapter 的理想传输时间为 20 ms，排队、解码首轮和同步另计。

<iframe src="images/lab-serving.html" title="共享基座与独立模型的权重存储和加载量" loading="lazy" style="width:100%;height:690px;border:0"></iframe>

这一曲线可以反过来做服务容量设计。将常用增量驻留设备，冷 Adapter 放主机或存储层，按实测命中分布检查 P99；不断加载基座副本的服务拓扑则要把每个副本计入常驻预算。在线采用 per-request Adapter 时，还需权衡保持独立分支带来的计算与调度开销，以及合并后牺牲的切换能力。
:::

## 总结与思考

假设设备诊断质量已经达标，长对话仍然显存不足。固定序列长度，降低 Rank 后记录峰值变化；再恢复 Rank，把序列减半。哪一个结果更能说明下一轮应当压缩训练状态还是激活？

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
