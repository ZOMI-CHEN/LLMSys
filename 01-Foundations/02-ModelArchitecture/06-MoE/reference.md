<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.6 MoE 专家与稀疏激活 (DONE)

**规划状态**　内容结构与技术方向已获作者确认（Gate 1）。REFERENCE 资料核对完成，待作者确认（Gate 2）。

**大纲范围**　专家架构包括 Shared Expert、Routed Expert、Fine-grained Expert 和 LatentMoE。路由部分覆盖 Top-k、Hash Routing 和 Auxiliary-Loss-Free。用总参数、每 token 激活参数及专家负载分布解释稀疏激活的收益与代价。以仓库最新版 [大纲](../../../outline.md) 和锁定的 [贯穿模型规范](../../../model-spec.md) 为依据。

**讲解顺序**　先回答为什么需要专家分工，以及为什么进一步引入条件计算。沿局部专家、LSTM 上的稀疏门控、GShard 与 Switch Transformers 展开，每个节点说明它面对的问题和作出的算法取舍。再用同一组小例子讲清 token 路由、专家结构和训练负载，最后用贯穿模型核算容量与计算量。

## 从局部专家到稀疏门控

- **为什么让专家分工**　用一个可拆成多个局部子任务的预测问题引出 Jacobs 等人的《Adaptive Mixtures of Local Experts》（1991）。讲清门控依输入给出混合权重，专家与门控联合学习，分工由训练数据和目标塑造。简述 Jordan 与 Jacobs 的层次化门控，随后从混合多个专家的预测过渡到只执行专家子集的条件计算问题。
- **MoE 如何进入 RNN**　结合 Shazeer 等人（2017）的结构图，解释堆叠 LSTM 提供带上下文的序列表征，稀疏 MoE 层插在 LSTM 层之间，由门控决定每个位置调用哪些前馈专家。借此区分序列建模和专家计算的分工，并解释增加专家数为何可以扩充参数容量，同时把每个位置的专家计算控制在少量分支内。
- **GShard 与 Switch Transformers**　先用 GShard 说明稀疏专家如何迁入 Transformer 的部分 FFN 层，以及 Top-2 候选、专家容量和均衡约束为什么要一起设计。再用 Switch 的 Top-1 说明只选一个专家如何简化路由和计算，以及容量与溢出问题为何仍然存在。历史段落讲清设计动机，细节交由后文的统一例子展开。

## Dense FFN 与 MoE 稀疏激活

- **稀疏性发生在哪里**　对照 Transformer 中每个 token 都经过的Dense FFN 与按 token 选择专家的 FFN 分支。教学示例用两层线性变换与常见的 ReLU 表示 FFN，用它说明专家内部的激活函数和 token 是否调用某个专家分别发生在哪一步。
- **一次前向如何执行**　参考课件的逐帧讲法，先追踪一个 token 从 Router 打分、选中专家到加权输出，再用两个 token、三个专家演示 Top-2、按专家聚集和按原 token 位置汇合。标注输入、分数、索引、专家输入和汇合输出的 shape。共享分支在介绍 Shared Expert 时再加到同一张图上。

## Top-k 与 Hash Routing

- **学习式 Top-k**　从 token 隐状态得到专家分数，以 Top-1 作为最小例子，再推广到 Top-k。解释选择分数与混合权重各自的职责，以及 sigmoid 或 softmax、选中后归一化和缩放出现在哪些位置。复用前向小例子，比较同一组分数下 Top-1 与 Top-2 的执行分支及混合权重。
- **Hash Routing**　以基于 token ID 的固定映射为例，解释如何得到专家索引、路由阶段省去哪些学习和打分，以及固定映射如何限制按上下文改变专家的能力。说明映射桶大小均匀时，受 token 频率影响，实际负载仍会偏斜。

## 专家组织与 LatentMoE

- **Routed Expert 与 Shared Expert**　沿前向图拆解按 token 选择和每个 token 都执行的两条路径，说明共享专家如何为所有 token 提供共同的变换，以及它如何计入每 token 的计算预算。以 DeepSeekMoE 作为结构案例。
- **Fine-grained Expert**　在近似保持每 token 专家 FFN 计算预算的条件下，对照较宽专家与更多较窄专家，解释专家宽度、专家总数和 Top-k 如何共同变化，以及组合空间与 token 分配数的变化。共享分支和 Router 开销分别计入。
- **LatentMoE**　沿 routed 分支画出从隐藏维降到潜空间、在潜空间执行专家与加权汇合、再投影回隐藏维的过程。标注 Router 的输入和共享分支的执行宽度。在固定专家数、Top-k 与中间宽度的例子中，对照专家参数、投影开销和逻辑 payload，解释缩小 routed 宽度的取舍。

## 专家容量与路由负载均衡

- **从分配直方图理解负载尾部**　把前向小例子扩展为一个偏斜 batch，定义同一层内第 $j$ 个 routed expert 的分配数 $T_j$。若 $T$ 个 token 各选择 $k$ 个专家，在容量限制前对全部 $E$ 个 routed experts 统计分配数，给出均值 $Tk/E$、最大负载及最大值相对均值。说明热点为什么可能延长同步执行的关键路径。再加上 expert capacity，对照容量限制前的选择和限制后的实际执行，结合例子解释溢出、重路由和采用可变长度执行时的工作量。
- **专家如何学习**　从已有正文提取专家专门化的问题，解释任务梯度如何经选中的专家分支回传，以及长期分配偏斜怎样影响专家获得训练信号的机会。把 token 路由统计作为观察分工的证据，案例结论按模型和数据条件核对。
- **辅助损失与 Auxiliary-Loss-Free**　沿同一个 batch 区分分配次数与门控权重汇总，用代表性的辅助均衡损失说明训练目标如何影响分配，再以基于负载调整 expert bias 的机制说明如何直接改变下一次选择。按具体实现核对偏置用于 Top-k 选择的位置、输出权重的来源及更新周期。解释均衡目标、专家专门化与路由稳定性之间的取舍。
- **从模型路由交到系统执行**　将本节的输出统一为专家索引、混合权重和 $T_j$。用一句话引出 EPLB 根据观测负载调整专家放置和复制，具体映射与通信交给后续章节。

## MoE 稀疏激活的计算负载

- **切入点**　在讲完通用路由后，用 LLMSys-500B-A40B 的一个 MoE 层复走前向流程。沿用 48 层、隐藏宽度 $d=6144$、专家中间宽度 $e=2176$、256 个 routed experts、1 个 shared expert、Top-16。Router 从每 token 的 256 个分数选出 16 个索引。沿用规范的 learned routing、sigmoid、Top-k 归一化、缩放 2.5 和 correction bias。Hash Routing 和 LatentMoE 用独立案例讲解。提供该模型的简单的MOE专家层的模型结构图。
- **先按层推导，再回到主干**　按贯穿模型锁定的无普通线性层 bias 的 SwiGLU 配置，从专家参数 $X=3de$ 出发，对照单层专家总量 $(256+1)X$ 与每 token 激活专家量 $(16+1)X$。全模型再加公共参数，分别复核主干总量 501,384,950,784 和Activation主干 39,340,422,144。另算专家矩阵前向 FLOPs，采用 MAC 计 2，将 Router 与查表按各自口径处理。
- **从单 token 推到Batch**　分别以Prefill和 Decode 为入口，按一次路由所见的有效 token 数定义 $T$，明确所统计的路由Batch范围。用均匀参考分布和同样 $T$、同样 Top-16 的偏斜教学分布，对照 $T_j$ 的均值和尾部，并观察 $\lvert\{j:T_j>0\}\rvert$ 所表示的Batch专家覆盖数。将激活参数、Batch涉及权重、权重读流量作为三个口径。最后引出专家驻留、权重复用与通信的业务需求和负载。

## 章节边界

| 关联章节 | 本节交接点 | 对方章节展开内容 |
|---|---|---|
| [1.6 贯穿全文的参考模型](../../01-SystemOverview/06-ModelCases/reference.md) | 用冻结参数复算 MoE 层和专家分支 | 全模型规格和统一工作负载 |
| [2.1 Transformer 基本原理 (DONE)](../01-TransformerBase/reference.md) | 从普通 FFN 接到专家 FFN | Transformer block 与 FFN 基础 |
| [2.4 Attention 架构演进 (DONE)](../04-AttentionVariants/reference.md)、[2.5 Linear Attention 与混合架构 (DONE)](../05-LinearAttention/reference.md) | 本节跟踪 token 到 FFN 专家的分配 | Attention 的序列访问、KV 或状态缓存 |
| [2.7 残差连接与循环计算](../07-ResidualLoops/reference.md) | MoE 输出接回标准残差路径 | 残差拓扑、循环与动态深度 |
| [6.9 大模型存算芯片架构](../../../02-Hardware/06-Chips/09-LLMCIM/reference.md)、[8.7 模型权重与专家分层存储](../../../02-Hardware/08-Storage/07-ExpertStorage/reference.md) | 交付专家总权重、激活量及Batch访问范围 | 芯片映射、权重驻留、分层与预取 |
| [11.6 MoE 通信与负载均衡](../../../03-Software/11-Collectives/06-MoECollectives/reference.md) | 展示逻辑 dispatch/combine 和负载偏斜的来源 | All-to-All、通信库、专家放置与复制、EPLB |
| [12.6 专家并行](../../../03-Software/12-PreTraining/06-ExpertParallel/reference.md) | 解释容量、溢出和每专家 token 数如何由路由产生 | 训练 EP/ETP、跨设备执行、容量策略实现和并行扩展 |
| [14.7 MoE 推理加速](../../../03-Software/14-Inference/07-MoEInference/reference.md) | 提供单 token 和Batch两种激活口径 | Grouped GEMM、Fused MoE、专家缓存、流水与实测性能 |

## 作者材料与图示安排

- [现有正文](main.md) 提供局部专家、条件计算与专家如何学习的讲解线索。后续研究核对其中的作者署名、模型数据与训练机制，再择取用于正文。
- [MoE 简史](02MOEHistory.pptx) 与 [早期论文走读](03MOECreate.pptx) 用于组织算法演进。[LSTM MoE](04MOERNN.pptx)、[GShard](05MOEGshard.pptx) 和 [Switch Transformers](06MOESwitch.pptx) 用于定位各节点的结构和路由取舍。
- [MoE 核心原理可视化](09MoECore.pptx) 是机制讲解的主要课件。参考 Router 与 Keep Top-K 部分按 token 展示选择和汇合，再沿用同一组专家绘制负载直方图、辅助损失的统计量和容量溢出。正式写作时根据核实的算法重绘，并注明参考来源。

## 已核对的参考资料

### 从局部专家到稀疏门控

- **原始论文**　Jacobs、Jordan、Nowlan 与 Hinton，1991。读 §1、Figure 1 和元音识别实验，比较加权输出误差与随机选择专家的训练建模，理解如何从监督样本中共同学习子任务分配和专家变换。用元音识别交代早期 MoE 的建模动机，现代 Top-k 条件执行接到后续论文。 [Adaptive Mixtures of Local Experts](<https://www2.bcs.rochester.edu/sites/robbie/jacobs.j.n.h.nc91.pdf>) · [作者摘要与署名](<https://www.cs.toronto.edu/~hinton/absps/jjnh91.html>)
- **原始论文**　Jordan 与 Jacobs，IJCNN 1993 会议版。读 Figure 1 和架构描述，定位内部节点的门控、叶节点的专家以及逐层加权汇合。正文用这一图解释层次化扩展，EM 推导留给原文。 [Hierarchical Mixtures of Experts and the EM Algorithm](<https://www.cs.toronto.edu/~fritz/absps/hme.pdf>)
- **原始论文**　Shazeer 等，2017。读 §1.2、Figure 1、§2.1 和 §4。Figure 1 对照堆叠 LSTM 与中间的前馈专家层。§2.1 跟踪 noisy Top-k 在 softmax 前屏蔽未选分数的流程，§4 及 Appendix A 分别查看 importance 和 load 的训练约束。 [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](<https://arxiv.org/html/1701.06538>)
- **原始论文**　Lepikhin 等，GShard 2020 预印本 v1。读 §2.1–2.2、Figure 3、式 (1)–(3) 和 Algorithm 1。Encoder 与 Decoder 交替使用普通 FFN 和 MoE FFN。专家用两层线性变换与 ReLU，第二路候选还受随机门控和组内容量约束。借此说明增加候选专家与实际执行次数之间的关系。 [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](<https://arxiv.org/pdf/2006.16668v1>)
- **原始论文**　Fedus、Zoph 与 Shazeer，JMLR 2022 正式版。读 §2.1–2.2、Figures 2–3、式 (1)–(6) 和 Appendix B。Switch 用全体专家的 softmax 得分选 Top-1，所选分数继续参与输出加权。对照 capacity factor、超额 token 的残差旁路和附录的实验性重路由。均衡损失分别读取 Top-1 分配比例与平均路由概率。 [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](<https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf>)

### FFN、Top-k 与 Hash Routing

- **大学课程讲义**　Anay Mehrotra，Stanford MS&E 319 第 4 讲，2026-10-01。读 §1、Figure 1 和 §2.1 的 Lemma 9，用两矩阵 FFN 校对通用示例的参数与 FLOPs，再核对固定 Top-k 下的分配数守恒。门控权重汇总等于 token 数的前提是每个 token 的所选权重和为 1。 [Mixtures of Experts](<https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf>)
- **原始论文**　Gale 等，2022 预印本。读 §2.1–2.4 和 Figure 3，跟踪 routing、permutation、expert computation、un-permutation 及加权求和。§3–4 对照固定容量的溢出、填充和按负载变化的 dropless 执行。本节引用逻辑流程，kernel 细节由后续章节展开。 [MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](<https://arxiv.org/html/2211.15841>)
- **原始论文**　Roller 等，2021，arXiv v3。读 §3.1 的 token 到桶映射和 §5.3.2 的 Figure 4。对照固定随机分桶和按训练 token 频率构造的 balanced hash。桶内词项数与运行时 token 次数使用不同口径。 [Hash Layers For Large Sparse Models](<https://arxiv.org/html/2106.04426>)
- **技术文章**　Hugging Face，2023。读 *What is a Mixture of Experts?* 与 *Switch Transformers*，借鉴单 token 路由和容量例子的讲解。精确权重和容量规则以对应论文为准。 [Mixture of Experts Explained](<https://huggingface.co/blog/moe>)

### 专家组织与 LatentMoE

- **原始论文**　Dai 等，2024，arXiv v1。读 §2、§3.1–3.2 和 Figure 2。先缩小专家中间宽度并增加专家数与每 token 选中数，再把一部分专家固定为所有 token 执行的共享分支。对照三种结构时采用图中的专家参数和专家计算口径，另列 Router 与 token 分配开销。 [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](<https://arxiv.org/html/2401.06066>)
- **原始论文**　Elango 等，2026，arXiv v1。读 §2–3、Figure 1 和式 (1)，沿原始隐藏宽度的 Router 与共享专家、潜空间的 routed experts 和汇合、回到隐藏宽度的上投影逐步核对。固定专家数、Top-k 与中间宽度的教学比较单列两次共享投影。论文中扩充专家数或 Top-k 的配置及 §4.3 的性能结果按各自设置解读。 [LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](<https://arxiv.org/html/2601.18089>)
- **官方研究说明**　NVIDIA Nemotron，2026。读 Figure 1 的标准 MoE 与 LatentMoE 对照，用于核对原创示意图中的投影位置、Router 输入和共享分支。文中的字节缩放对应 routed 路径。 [Think Smart About Sparse Compute: LatentMoE for Higher Accuracy per FLOP and per Parameter](<https://research.nvidia.com/labs/nemotron/LatentMoE/>)

### 专家学习、容量与负载均衡

- **原始论文**　Zoph 等，2022，arXiv v2。读 §7.1–7.3 和 Tables 13–15。论文在特定训练设置下观察到部分 Encoder experts 的 token 分布偏好，Decoder 中观察到的分工弱得多。用该案例讲清路由统计能支持的结论及其条件。 [ST-MoE: Designing Stable and Transferable Sparse Expert Models](<https://arxiv.org/html/2202.08906>)
- **原始论文**　Wang 等，2024，arXiv v1。读 §3 的式 (3)、Algorithm 1 与 §4.3。用历史 batch 的分配计数更新 expert bias，按照平均负载与各专家负载之差的符号决定更新方向。对照更新步长实验，避免把特定规模调出的步长当成通用配置。 [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](<https://arxiv.org/html/2408.15664>)
- **官方技术报告**　DeepSeek-AI，2024 预印本 v1。读 §2.1.2 的式 (12)–(20) 及 §4.5.3。校正偏置用于选专家，输出权重取原始 sigmoid 分数并在选中集合内归一化。报告同时披露了用于约束单序列极端偏斜的补充辅助损失。报告摘要的 671B 总参数与 37B 激活参数作为公开模型案例。 [DeepSeek-V3 Technical Report](<https://arxiv.org/html/2412.19437v1>)
- **官方文档**　Hugging Face Transformers v4.57.1。读 DeepseekV3Config 的专家数量、专家中间宽度、分组、Top-k、归一化与路由缩放字段，区分库文档默认值和全书参考模型配置。 [Transformers v4.57.1 · DeepSeek-V3](<https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/deepseek_v3>)
- **开源源码**　Hugging Face Transformers v4.57.1，同版本静态核对。沿 DeepseekV3TopkRouter 的 forward 和 get_topk_indices 跟踪 sigmoid、分组选择、原分数 gather、归一化和缩放。再沿 DeepseekV3MoE 的 forward 和 moe 查看按专家收集 token、按原位置累加和共享分支求和。训练时的偏置更新周期依据论文和技术报告。 [modeling_deepseek_v3.py](<https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py>)
- **技术文章**　NVIDIA 技术博客，2024。读 *Load balancing*、*Domain-expert assignment* 和 Figure 3，参考 Mixtral 8×7B 在 MMLU 上按专家统计 token 的图示。该案例适合说明如何观察热点，量化结论绑定模型、题集及聚合方式。 [Applying Mixture of Experts in LLM Architectures](<https://developer.nvidia.com/blog/applying-mixture-of-experts-in-llm-architectures/>)
- **开源源码与部署案例**　DeepSeek EPLB 的 README 和 eplb.py（main，2026-12-02 静态核对）以及 LMSYS/SGLang 的 96 张 H100 部署报告。读 rebalance_experts 的负载输入、逻辑专家到物理副本的映射，以及部署报告的 *Expert Parallelism Load Balancer*，用于与 11.6、12.6 和 14.7 交接。 [Expert Parallelism Load Balancer](<https://github.com/deepseek-ai/EPLB>) · [eplb.py](<https://raw.githubusercontent.com/deepseek-ai/EPLB/main/eplb.py>) · [Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](<https://www.lmsys.org/blog/2025-05-05-large-scale-ep/>)

###  MoE 稀疏激活的计算负载

- **全书规范**　读 V1.2 §2–5。每个 SwiGLU 专家有 40,108,032 个逻辑权重，以 257 个总专家和 17 个每 token 执行专家复核主干参数。公共参数含 Router（含 correction bias）与 N-gram 融合投影，80B N-gram 表单列。激活参数含完整输入 Embedding，前向计算按实际矩阵路径核算。 [LLMSys 参考模型与计算规范](../../../model-spec.md)
- **教学推导**　先对容量限制前的固定 Top-k 路由验证总分配数为 $Tk$，再计算专家覆盖数。全书规范的均匀参考模型假定各 token 独立选取均匀的 $k$ 元专家子集，单个专家未被整个 batch 命中的概率为 $(1-k/E)^T$。覆盖数由对各专家的命中指示变量取期望得到，供偏斜例子对照。该估算对应逻辑，物理流量另受权重驻留和复用影响。 [全书规范 §4](../../../model-spec.md#4-计算存储与通信)
- **现稿校对记录**　1991 年论文按四位作者署名。现稿的概率 L2 示例与 Switch 论文的分配比例乘平均概率公式各自对应不同目标，正式写作中的代表性公式采用 Switch 原文。 [作者摘要](<https://www.cs.toronto.edu/~hinton/absps/jjnh91.html>) · [Switch Transformers §2.2](<https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf#page=6>) · [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](<https://arxiv.org/html/2405.04434>) · [DeepSeek-V3 Technical Report](<https://arxiv.org/html/2412.19437v1>)
