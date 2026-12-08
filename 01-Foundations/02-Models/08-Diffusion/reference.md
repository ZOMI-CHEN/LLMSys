<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.8 扩散模型与生成架构 (DONE)

## 目录大纲

**大纲范围**　从连续扩散、潜空间和 DiT 推进到 Flow Matching、视频及离散语言生成。

**贯穿模型写作切入点**　图像、视频和音频采用独立的教学扩展，语言对照沿用书内工作负载，按压缩率、Token 数、去噪轮次和可见注意力对数核算成本。

**阶段**　REFERENCE（Gate 2），待作者确认。Gate 1 的七节结构与技术方向已获作者确认。依据作者修订的大纲、[全书大纲](../../../outline.md) 与 [LLMSys 模型规范 V1.2](../../../model-spec.md)。

**核心命题**　从噪声或不完整表示出发，模型如何通过多步状态变换生成有空间、时间或语言结构的内容？沿四个维度比较各架构：状态表示、训练预测目标、采样更新规则，以及每次更新可见的上下文。由此把生成行为落到 Token 网格、模型调用次数、Attention 计算和可跨轮复用的状态。

**技术展开**　先建立连续扩散的训练与采样关系，再用潜空间压缩和 Patch 化解释一次调用处理什么，用 Flow Matching 和少步生成解释调用如何减少。视频将空间网格扩展到时间轴，以整段生成与因果分块展示依赖的变化，再用离散语言扩散对照跨位置更新和定稿规则。最后用统一工作量指标比较各路径。ViT 在本节用于解释视觉 Token 与 Transformer Backbone，多模态理解与统一建模由 2.9 展开。训练系统实现与推理调度分别衔接 12.10、14.12，世界模型与动作生成衔接 2.11。

### 扩散模型基本原理

- 用同一张状态轨迹图贯穿 DDPM 的正向加噪、可直接采样的边缘分布 $q(x_t\mid x_0)$、反向后验和学习到的反向转移。由噪声调度定义信噪比，说明训练如何随机抽样时间并监督单次预测，生成如何从噪声沿采样路径反复调用模型。
- 从噪声预测连接去噪 Score Matching 与边缘分布的 score，交代 $x_0$、噪声和 velocity 参数化在给定调度下的转换，以及权重选择对训练目标的影响。以反向 SDE 和对应 probability-flow ODE 解释随机与确定性路径的关系，说明对应边缘分布的一致性所需的条件。
- 用 DDIM 展示在同一类训练模型上改变采样轨迹和时间点，区分训练时间网格、推理采样步与网络评估次数。把“用何种数值方法走轨迹”和“训练模型直接跨越更大时间间隔”留作第 4 小节的对照。[DDIM](https://arxiv.org/abs/2010.02502)

### 潜空间扩散与图像生成

- 对照像素空间与 VAE 潜空间。追踪输入、空间压缩、潜变量、去噪及 Decode的形状，解释压缩怎样减少Backbone处理量，以及过强压缩如何损失纹理、细节或可编辑性。区分文生图从潜变量噪声初始化与图生图对编码结果加噪。
- 用 Latent Diffusion 和 Stable Diffusion 的代表版本追踪文本编码器、U-Net 的多尺度路径和 Cross Attention。标出潜变量查询与文本条件键值的来源，并解释条件投影哪些可跨轮复用。[Latent Diffusion](https://arxiv.org/abs/2112.10752)
- 对照有条件与无条件预测，说明 Classifier-Free Guidance 的组合、引导强度与画质取舍。区分两分支分别执行和合并成一次加倍 Batch 的前向，并把计算口径传给第 7 小节。

### 从 ViT 到 Diffusion Transformer

- 从 ViT 提取 Patch Embedding、视觉 Token 与二维位置编码，追踪二维潜网格到序列及还原网格的形状。用 DiT 说明同类Backbone如何接收带噪潜变量和时间、类别等条件，再预测与潜网格对应的更新量。ViT 的分类任务只用于定位架构来源。
- 拆解 AdaLN-Zero 的条件调制与零初始化残差门控，区分条件直接调制各块、文本通过 Cross Attention 注入，以及文本和图像 Token 共同参与 Attention。用 MMDiT 描述分流投影、模态间交互，再对照双流到单流的实现，逐一交代哪些权重、Token 序列和可见范围被合并。[DiT](https://arxiv.org/abs/2212.09748) · [MMDiT](https://arxiv.org/abs/2403.03206)
- 用一类已公开路由机制的 MoE DiT 对照稠密 DiT，说明 Token 级专家路由如何改变 FFN 计算、权重驻留和负载均衡。用 Wan2.2 的高噪声/低噪声专家交接说明按时间段切换Backbone的另一种专家粒度，分别核算单次激活与总驻留。[Wan2.2 官方实现](https://github.com/Wan-Video/Wan2.2)

### 流匹配与生成加速

- 从给定概率路径和条件速度出发，说明 Flow Matching 怎样回归速度场，并沿 ODE 从噪声积分到数据。用 Rectified Flow 的线性插值与 reflow 解释轨迹和步长之间的关系，交代样本对的直线路径与学习到的边缘速度场之间的区别。
- 固定同一速度场，对照 Euler 等 ODE Solver 的步长、误差和每步评估次数。再按训练约束对照 Consistency Models 的同轨一致映射、DMD 的生成分布匹配，以及 MeanFlow 对区间平均速度的建模。说明各方法改变的是求解器、预测对象还是训练约束，并比较教师依赖、训练代价与少步或单步的质量边界。[MeanFlow](https://arxiv.org/abs/2505.13447)
- 把采样步、向量场评估次数、有条件/无条件分支次数作为三个可单独变化的量。用同一生成质量门槛比较求解器与少步模型。复用厂商示例时先核对分辨率、引导与评估口径。

### 视频生成与时空建模

- **表示与Backbone**　从帧数、分辨率和 Video VAE 的时空压缩推到时空 Patch 网格，解释 Causal VAE 的时间感受野、首帧边界和分段 Decode的衔接。说明独立时间/空间位置与 3D RoPE 如何编码坐标，再比较全时空、分解式及局部窗口 Attention 的可见性、计算规模与跨帧一致性。
- **条件与控制**　追踪 Video DiT 如何用文本、图像/首帧或参考视频建立条件。以图生视频和一种运动或镜头控制对照约束进入潜变量、附加 Token 或条件分支的位置，说明不同注入路径控制什么、增加哪些Backbone计算。
- **因果与流式**　对照整段双向去噪、因果分块去噪与流式交付。Diffusion Forcing 用各时间位置的噪声等级表达不同可用历史，CausVid 用双向教师蒸馏少步因果学生，Self Forcing 用训练中的自生成历史缩小训练与推理条件差异。把编 Decode因果性、生成 Attention 因果性与输出提交时点分别画出，说明已定稿历史在何种可见性下可以复用，以及滚动窗口怎样影响长期一致性。Rolling Forcing 与 Causal Forcing 各作一个近期机制补充，2026 年 11 月的条件偏移蒸馏只作候选前沿旁注。[CausVid](https://openaccess.thecvf.com/content/CVPR2025/html/Yin_From_Slow_Bidirectional_to_Fast_Autoregressive_Video_Diffusion_Models_CVPR_2025_paper.html) · [Self Forcing](https://arxiv.org/abs/2506.08009) · [Rolling Forcing](https://arxiv.org/abs/2509.25161) · [Causal Forcing](https://arxiv.org/abs/2602.02214) · [条件偏移预印本](https://arxiv.org/abs/2611.14033)
- **音视频联合生成**　以 LTX-2 追踪双模态潜变量、不同 Token 时间尺度、双流间交互与同步输出。对照联合去噪和视频生成后再配音，关注视听条件如何相互影响，以及双模态状态、对齐与 Decode开销。视频流的因果性和音视频联合流式交付能力分别取证。[LTX-2 官方实现](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md)

| 代表模型 | 在正文中说明的机制 |
| --- | --- |
| Sora | 用公开资料解释视频潜空间中的时空 Patch 与变长、变分辨率序列组织。内部配置只引用披露项。[Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/) |
| HunyuanVideo | 用公开实现串联因果 3D VAE、时空 Token 和双流到单流Backbone，回扣第 3 小节。[HunyuanVideo 官方实现](https://github.com/Tencent-Hunyuan/HunyuanVideo) |
| Wan2.x | 用 Wan2.1 说明基础视频链路，再按具体 Wan2.2 配置解释高低噪声专家或编 Decode器变化。配置按版本分别取证。[Wan2.1](https://github.com/Wan-Video/Wan2.1) · [Wan2.2](https://github.com/Wan-Video/Wan2.2) |
| LTX-2 | 用不对称双流与跨模态交互解释同步音视频生成，LTX-2.3 作为版本演进旁注。[LTX-2 官方实现](https://github.com/Lightricks/LTX-2) · [LTX-2.3 模型卡](https://huggingface.co/Lightricks/LTX-2.3) |

### 离散扩散与语言生成

- 从 D3PM 的类别转移矩阵到吸收态 `[MASK]`，解释状态从连续潜变量变为类别变量后，正向扰动和反向分布如何定义。以 MaskGIT 说明置信度驱动的迭代并行修正，再用 MDLM 的调度与掩码学习目标、LLaDA 的语言采样轨迹说明正式离散扩散模型如何训练与生成。[D3PM](https://arxiv.org/abs/2107.03006)
- 用八个响应位置的短例对照“同时评分、乱序填充、连续提交”，再用 Block Diffusion 解释块间自回归与块内迭代，以及双向活动块的重算与定稿前缀的精确缓存条件。与视频块生成共用依赖图，分别说明视觉潜变量积分和语言词表评分的不同成本。LLaDA2.1 的直接 Token 编辑只作 Iterative Refinement 旁例。[MDLM](https://arxiv.org/abs/2406.07524) · [LLaDA](https://arxiv.org/abs/2502.09992) · [Block Diffusion](https://arxiv.org/abs/2503.09573) · [LLaDA2.1](https://arxiv.org/abs/2602.08676)

### 生成架构的计算开销与仿真

**问题**　分辨率、帧数和少步策略各自怎样影响总成本？何时可以靠局部或因果 Attention 与历史复用降低计算，何时每轮Backbone投影、重复访问或 Decode成本会抵消收益？连续媒体与离散语言各自在哪些阶段反复计算、保留状态和交付输出？

| 负载 | 受控对照 | 输出指标 |
| --- | --- | --- |
| 图像创作 | 教学分辨率 512² / 1024² / 2048²，Batch 1 与 8。固定同一 DiT 宽度和层数，扫描空间压缩、Patch 大小、NFE 和 CFG 执行方式 | 图像 Token、每次与总 FLOPs、峰值显存、生成及 Decode时延估计 |
| 离线视频和流式视频 | 以 720p、24 fps、2 秒与 5 秒为教学输入，Batch 1。固定输出尺寸、时长和Backbone，分别对照整段全 Attention、整段时空分解和因果分块。因果路径单独扫描块长、历史窗口与每块 NFE | 时空 Token、Attention 可见对数、首个可播放块时间、段间隔、总 FLOPs、KV 及 Decode状态 |
| 音视频联合 | 延用视频场景，增加独立音频 Token 率、双流宽度与跨流 Attention 的开关。保留分阶段视频后配音作为执行路径对照 | 两流 Token 数、跨流注意力开销、 Decode与首个同步片段时间 |
| 离散语言对照 | 用书内 Agent 的 8K Prompt 和 512 Token 输出做单次调用对照，比较因果 AR 与块去噪。扫块宽和每块轮数，分别记录Backbone及实际词表评分位置 | 前向数、每次参与位置数、总 FLOPs、KV、TTFT 和提交间隔 |

- **统一口径**　先按具体编 Decode器的压缩、首帧与补齐规则得到潜网格 $(T_z,H_z,W_z)$，再按时空 Patch 对补齐后的网格计数。每次前向以实际查询数和可见 query-key 对数核算 Attention，另计投影、FFN 和跨流层。沿采样或分块轨迹累加实际模型评估及 CFG 分支，单列条件编码、缓存写入、VAE 音视频 Decode和上采样。有独立音频流时分别计 Token 和跨流可见对数。
- **业务目标与时间预算**　图像按首图时延和图/秒，离线视频按交付时限和每秒生成的视频秒数，流式视频按首个可播放块时限与稳态帧率，联合生成按首个同步片段和稳态同步交付，语言对照按 TTFT 和连续提交间隔。对 24 fps 的流式视频，若每次实际交付 $k$ 帧，稳态平均每 $k/24$ 秒需交付一块。首块另计条件编码和启动开销。将生成、 Decode、传输及可以重叠的阶段放到同一时间线上，按业务目标反推关键阶段的时间预算。
- **有效算力要求**　按阶段汇总实际 FLOPs，包括 CFG 分支、去噪重算、编 Decode器与上采样。对阶段 $i$，把可用时间记为 $\Delta t_i$，用 $F_i/\Delta t_i$ 给出有效 FLOP/s 需求，区分单请求关键路径和并发服务的汇总负载。按精度、批大小和阶段扫描有效算力参数，判断目标时延下每块可容纳的模型评估次数。
- **有效带宽要求**　分别估算权重读取、KV 和潜变量读写、编 Decode器与工作区流量。根据驻留、缓存命中、融合和分块假设给出各数据路径的物理流量估计区间。用 $D_{i,j}/\Delta t_i$ 反推数据路径 $j$ 的有效带宽要求，HBM 读写单列。仅在卸载、跨设备或落盘的配置中加入相应的主机内存、设备互联或存储 I/O，并区分链路方向及可重叠时间。逻辑张量字节单独报告，Attention 评分矩阵的流量按内核是否物化建模。
- **存储容量要求**　按执行时间线计算常驻权重和同一时刻的潜变量、条件状态、历史 KV、活动块激活、编 Decode器状态与采样工作区，取峰值作为设备显存下限。分别报告总容量和按设备分片后的峰值。若采用卸载或分阶段加载，另计主机内存峰值与模型权重落盘容量。输出介质按并发任务数、编码码率和保留时长另算，视频与音频分别计量。提高并发时同步扫容量和带宽，识别从可驻留转向卸载时新增的搬运成本。
- **资源可行性**　每类业务分别给出“交付目标、有效算力、有效带宽、峰值容量”结果表。在抽象设备上用各阶段计算时间与数据移动时间的最大值作为可重叠情况下的下界，将串行阶段、不能重叠的搬运和固定开销沿关键路径计入。先检查容量可行性，再比较算力和带宽瓶颈如何随分辨率、块长、并发及采样次数变化。结果按估算区间呈现，待版本和测量条件确认后才与具名硬件规格对照。
- **可复算的判据**　固定 Token 化扫描 NFE，固定评估次数扫描 Token 与 Attention 可见性，最后叠加两者找 FLOPs 或时延交叉点。视觉和语言的单 Token 语义不同，跨模态按完整交付物或请求比较总量，并同时给出各自的业务指标。以假设轨迹设计仿真，质量对齐与最终参数按版本另取证。图像、视频与音频按独立教学扩展核算，语言对照沿用书内负载与计算口径。本阶段核对输入依据与计数口径，数值仿真在后续阶段执行。

## REFERENCE 资料与阅读定位

- **原始论文** [Song 等，Denoising Diffusion Implicit Models](<https://arxiv.org/html/2010.02502#S4>) — §3.1–3.2 对照非马尔可夫构造与训练边缘，§4.1 式 (12) 区分确定性与含随机项的更新，§4.2 查时间子序列，§4.3 查与 ODE 的联系。

- **原始论文** [Ho、Jain、Abbeel，Denoising Diffusion Probabilistic Models（NeurIPS 2020）](<https://arxiv.org/pdf/2006.11239#page=4>) — 用 §3 和算法 1–2 对照前向加噪、反向去噪目标、训练采样与逐步生成的模型调用。

- **原始论文** [Song 等，Score-Based Generative Modeling through Stochastic Differential Equations](<https://arxiv.org/html/2011.13456#S3>) — §3.2–3.3 式 (6)–(7) 查反向 SDE 和加权去噪 Score Matching。§4.3 式 (17)、附录 D.1 查 probability-flow ODE 及同一 SDE 的边缘分布关系。陈述时统一时间方向，并区分理论 score 与网络近似。

- **原始论文** [Holderrieth 与 Erives，MIT 6.S184: An Introduction to Flow Matching and Diffusion Models](<https://arxiv.org/html/2506.02070>) — 按 “Score Functions and Score Matching” 查去噪 score 监督，按 “Simulating an ODE” 的式 (4) 对照 Euler 与紧接其后的 Heun 更新，按 “Classifier-Free Guidance” 的图 12 和相邻公式查条件引导。课程站的 2026 课程目录 用于查讲课顺序。阅读定位以可查阅的作者 HTML 版为准，时间方向须和原论文对齐。

- **课程与研究资料** [2026 课程目录](<https://diffusion.csail.mit.edu/>) — 用于查讲课顺序。阅读定位以可查阅的作者 HTML 版为准，时间方向须和原论文对齐。

- **技术资料** [Hugging Face，The Annotated Diffusion Model](<https://huggingface.co/blog/annotated-diffusion#defining-the-forward-diffusion-process>) — 在 “Defining the forward diffusion process” 查系数预计算，在 “Sampling” 查逆向循环，留意时间索引、批维广播和末步噪声。

- **原始论文** [Rombach 等，High-Resolution Image Synthesis with Latent Diffusion Models](<https://arxiv.org/html/2112.10752#S3>) — §3.1–3.3 和图 3 跟踪感知压缩、潜空间 U-Net 与条件融合，核对图像查询和文本条件 K/V 的来源。§4.1 查压缩率与细节/生成质量的取舍，§4.3 查文本条件实验。

- **原始论文** [Ho 与 Salimans，Classifier-Free Diffusion Guidance](<https://arxiv.org/html/2207.12598#S3>) — 算法 1–2 分别查训练时随机丢弃条件、生成时组合两路预测。API guidance scale 与论文引导权重须按组合公式换算。

- **官方文档** [Diffusers v0.35.1，Stable Diffusion Text-to-Image](<https://huggingface.co/docs/diffusers/v0.35.1/en/api/pipelines/stable_diffusion/text2img>) — · Stable Diffusion 采样循环。从 StableDiffusionPipeline.__call__ 跟到提示编码、潜变量初始化、Denoising loop、U-Net、CFG 合并、scheduler.step 和 VAE  Decode。按实际批维计算工作量，另计 Python 前向调用数。

- **开源源码** [Stable Diffusion 采样循环](<https://raw.githubusercontent.com/huggingface/diffusers/v0.35.1/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py#L939>) — 从 StableDiffusionPipeline.__call__ 跟到提示编码、潜变量初始化、Denoising loop、U-Net、CFG 合并、scheduler.step 和 VAE  Decode。按实际批维计算工作量，另计 Python 前向调用数。

- **原始论文** [Peebles、Xie，Scalable Diffusion Models with Transformers（ICCV 2023）](<https://arxiv.org/html/2212.09748>) — 读 §3.2 DiT Design Space 和图 3 的结构对照，再用图 5 核对各条件注入方案的消融结果，并从潜变量 Patch 推算 Token 数。

- **原始论文** [Esser 等，Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](<https://arxiv.org/html/2403.03206#S5.SS2>) — · Diffusers v0.35.1，transformer_flux.py。论文 §5.2.3 查 MMDiT 的模态专用权重、联合 Attention 与信息流，§3 查训练轨迹。对照 FluxTransformer2DModel.forward 的 transformer_blocks、single_transformer_blocks 和序列切分，明确联合 Attention 与共享投影各自发生在哪些层。

- **开源项目** [Wan2.2 官方实现](<https://github.com/Wan-Video/Wan2.2>) — 对应原文「从 ViT 到 Diffusion Transformer」中的相关机制或论述。

- **原始论文** [Dosovitskiy 等，An Image Is Worth 16×16 Words](<https://arxiv.org/html/2010.11929#S3.SS1>) — §3.1、图 1、式 (1) 定位 Patch 展平、线性投影与位置嵌入。§3.2 查更高分辨率下对学习式位置嵌入做二维插值，和 DiT 的二维 sin-cos 选择对照。

- **开源源码** [Meta Research DiT，models.py](<https://github.com/facebookresearch/DiT/blob/main/models.py>) — 静态核对 DiTBlock.forward、modulate、DiT.initialize_weights 中条件向量如何生成 shift、scale 和 gate，以及零初始化落在何处。

- **开源源码** [Diffusers v0.35.1，transformer_flux.py](<https://raw.githubusercontent.com/huggingface/diffusers/v0.35.1/src/diffusers/models/transformers/transformer_flux.py>) — 论文 §5.2.3 查 MMDiT 的模态专用权重、联合 Attention 与信息流，§3 查训练轨迹。对照 FluxTransformer2DModel.forward 的 transformer_blocks、single_transformer_blocks 和序列切分，明确联合 Attention 与共享投影各自发生在哪些层。

- **原始论文** [Fei 等，Scaling Diffusion Transformers to 16 Billion Parameters](<https://arxiv.org/html/2407.11633#S2>) — §2 的 Conditional computation with MoEs、Shared Expert Routing 与负载均衡一并阅读，核对 Token 级 FFN 路由和共享专家。与第 5 小节 Wan2.2 按去噪时间段选模型的做法分别计激活量与驻留量。

- **原始论文** [Geng 等，Mean Flows for One-step Generative Modeling](<https://arxiv.org/html/2505.13447#S3>) — §3 的 “The MeanFlow Identity” 与训练伪代码，串联区间平均速度、瞬时速度、JVP 和端点更新。原版可从头训练，引用单步结果时保留分辨率、引导方式和 NFE 口径。

- **原始论文** [Lipman 等，Flow Matching for Generative Modeling（ICLR 2023）](<https://arxiv.org/html/2210.02747>) — 读 §3.1–3.2 的条件概率路径和向量场目标，区分训练时的回归与推理时的 ODE 求解。

- **原始论文** [Liu 等，Flow Straight and Fast](<https://arxiv.org/html/2209.03003#S3>) — 逐步对照 Rectified Flow 算法 1 与 Reflow 算法 2 的输入和输出，区分端点耦合、直线训练监督与学习到的 ODE 轨迹。

- **原始论文** [Song 等，Consistency Models](<https://arxiv.org/html/2303.01469#S3>) — §3 读同轨映射、边界条件、算法 1 的少步采样。§4–5 对照算法 2 的蒸馏和算法 3 的独立训练，分别记录教师依赖和学习目标。

- **原始论文** [Yin 等，One-step Diffusion with Distribution Matching Distillation](<https://arxiv.org/html/2311.18828#S3>) — 定位 §3 的分布匹配梯度与回归项，追踪真实分布 score、随生成器更新的生成分布 score 和配对回归各自的训练作用。对比推理时单步生成器与端到端外围组件的工作量。

- **原始论文** [CausVid](<https://openaccess.thecvf.com/content/CVPR2025/html/Yin_From_Slow_Bidirectional_to_Fast_Autoregressive_Video_Diffusion_Models_CVPR_2025_paper.html>) — · Self Forcing · Rolling Forcing · Causal Forcing · 条件偏移预印本。

- **原始论文** [Self Forcing](<https://arxiv.org/html/2506.08009#S3>) — · Rolling Forcing · Causal Forcing。Self Forcing §3、图 3、算法 2 查自生成历史、滚动 KV 与首帧统计。Rolling Forcing 定位 rolling-window joint denoising、attention sink 与 §4.3 图 5，追踪长期状态和质量漂移。Causal Forcing §3.3 查因果教师 ODE 初始化与 frame-level injectivity。

- **原始论文** [Rolling Forcing](<https://arxiv.org/html/2509.25161>) — · Causal Forcing。Self Forcing §3、图 3、算法 2 查自生成历史、滚动 KV 与首帧统计。Rolling Forcing 定位 rolling-window joint denoising、attention sink 与 §4.3 图 5，追踪长期状态和质量漂移。Causal Forcing §3.3 查因果教师 ODE 初始化与 frame-level injectivity。

- **原始论文** [Causal Forcing](<https://arxiv.org/html/2602.02214>) — Self Forcing §3、图 3、算法 2 查自生成历史、滚动 KV 与首帧统计。Rolling Forcing 定位 rolling-window joint denoising、attention sink 与 §4.3 图 5，追踪长期状态和质量漂移。Causal Forcing §3.3 查因果教师 ODE 初始化与 frame-level injectivity。

- **原始论文** [Liu 等，Few-Step Streaming Video Generation via Condition Shifting](<https://arxiv.org/html/2611.14033#S3>) — §3 查共享网络估计生成分布速度、冻结教师与 Self-Replay 的分工，作为少步蒸馏训练结构的旁例。

- **开源源码** [LTX-2 ltx-core](<https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md>) — 报告图 1 和 “Asymmetric dual stream”“Cross-modal attention” 段落核对双流宽度差异、双向音视频交叉 Attention、时间 RoPE 与条件调制。实现文档的 “Denoising Loop” 查每轮输入与同步更新。2.3 版旁注沿用上表模型卡，流式交付能力需按具体管线另取证。

- **官方技术文章** [OpenAI，Video generation models as world simulators](<https://openai.com/index/video-generation-models-as-world-simulators/#spacetime-latent-patches>) — 阅读 “Video compression network”“Spacetime latent patches”“Scaling transformers for video generation” 和 “Image and video prompting”。用于说明 Sora 的压缩后时空 Patch、单帧图像和条件生成。全层配置、压缩倍率与可见性范围缺少公开复算依据。

- **开源项目** [HunyuanVideo 官方实现](<https://github.com/Tencent-Hunyuan/HunyuanVideo>) — 原文对应：HunyuanVideo。

- **开源项目** [Wan2.1](<https://github.com/Wan-Video/Wan2.1>) — 原文对应：Wan2.x。

- **开源项目** [LTX-2 官方实现](<https://github.com/Lightricks/LTX-2>) — 原文对应：LTX-2。

- **技术资料** [LTX-2.3 模型卡](<https://huggingface.co/Lightricks/LTX-2.3>) — 原文对应：LTX-2。

- **技术报告** [Kong 等，HunyuanVideo](<https://arxiv.org/html/2412.03603#S4>) — §4 图 5 为全链路证据。§4.1 查 Causal 3D VAE，§4.2 和表 2 查 full attention、双流到单流、3D RoPE 的三个轴及通道分配。版本选论文原版 HunyuanVideo。

- **原始论文** [Wan 团队，Wan: Open and Advanced Large-Scale Video Generative Models（2025）](<https://arxiv.org/html/2503.20314>) — 对照 Wan-VAE 网络设计、图 5 和Backbone生成部分，依次核算帧数、压缩倍率、Patch 尺寸和采样时的模型评估次数。

- **开源源码** [Wan2.2 T2V 采样源码](<https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/wan/text2video.py>) — · Wan2.2 Backbone源码。报告 §4.1.1、图 5 和 §4.1.3 定位首帧、时空压缩、VAE 特征缓存，Image-to-Video 小节查首帧条件。Wan2.2 查 WanT2V._prepare_model_for_timestep、generate 的 boundary 与引导，再查 rope_apply 与 WanModel.forward 的网格。用于区分 VAE 与去噪缓存，也区分高低噪声阶段专家与 Token 路由。

- **开源源码** [Wan2.2 Backbone源码](<https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/wan/modules/model.py>) — 报告 §4.1.1、图 5 和 §4.1.3 定位首帧、时空压缩、VAE 特征缓存，Image-to-Video 小节查首帧条件。Wan2.2 查 WanT2V._prepare_model_for_timestep、generate 的 boundary 与引导，再查 rope_apply 与 WanModel.forward 的网格。用于区分 VAE 与去噪缓存，也区分高低噪声阶段专家与 Token 路由。

- **原始论文** [Ho 等，Video Diffusion Models](<https://arxiv.org/html/2204.03458#S3>) — · Wang 等，MotionCtrl。前者 §3、图 1 定位帧内空间 Attention 和同坐标时间 Attention，可见性用于仿真的分解式对照。后者 §3 的两条条件分支定位相机姿态和物体轨迹注入，与首帧潜变量条件对照。

- **原始论文** [Wang 等，MotionCtrl](<https://arxiv.org/html/2312.03641#S3>) — 前者 §3、图 1 定位帧内空间 Attention 和同坐标时间 Attention，可见性用于仿真的分解式对照。后者 §3 的两条条件分支定位相机姿态和物体轨迹注入，与首帧潜变量条件对照。

- **原始论文** [Chen 等，Diffusion Forcing](<https://arxiv.org/html/2407.01392#S3>) — · Yin 等，CausVid。前者 §3、附录 B.2 查独立噪声等级与因果历史。后者 §4.2–4.3、图 6 查双向教师、少步因果学生、DMD 和 ODE 初始化。

- **原始论文** [Yin 等，CausVid](<https://arxiv.org/html/2412.07772#S4>) — 前者 §3、附录 B.2 查独立噪声等级与因果历史。后者 §4.2–4.3、图 6 查双向教师、少步因果学生、DMD 和 ODE 初始化。

- **原始论文** [HaCohen 等，LTX-2: Efficient Joint Audio-Visual Foundation Model](<https://arxiv.org/html/2601.03233>) — · LTX-2 ltx-core。报告图 1 和 “Asymmetric dual stream”“Cross-modal attention” 段落核对双流宽度差异、双向音视频交叉 Attention、时间 RoPE 与条件调制。实现文档的 “Denoising Loop” 查每轮输入与同步更新。2.3 版旁注沿用上表模型卡，流式交付能力需按具体管线另取证。

- **原始论文** [Austin 等，Structured Denoising Diffusion Models in Discrete State-Spaces](<https://arxiv.org/html/2107.03006#S3>) — §3 查类别转移与累计矩阵，附录 A.2.2 式 (7) 及 A.4.1 查吸收态与闭式表达。

- **原始论文** [Sahoo 等，Simple and Effective Masked Diffusion Language Models](<https://arxiv.org/html/2406.07524#S3>) — · Nie 等，Large Language Diffusion Models。MDLM §3.2.3–3.2.4、式 (12) 查 SUBS 与连续时间目标。LLaDA §2.2、§2.4、图 2 查训练和生成，附录 B 查置信度、画布与 EOS 的实验设置。

- **原始论文** [Nie 等，Large Language Diffusion Models](<https://arxiv.org/html/2502.09992#S2>) — MDLM §3.2.3–3.2.4、式 (12) 查 SUBS 与连续时间目标。LLaDA §2.2、§2.4、图 2 查训练和生成，附录 B 查置信度、画布与 EOS 的实验设置。

- **原始论文** [Arriola 等，Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models（ICLR 2025）](<https://arxiv.org/html/2503.09573>) — 读 §3 与块去噪采样伪代码，从块间自回归和块内迭代两层追踪 KV 写入、复用与可见区域。

- **原始论文** [LLaDA2.1](<https://arxiv.org/html/2602.08676v3#S4.SS3>) — Block Diffusion 图 1、§3 和算法 2 定位块间分解、块内去噪、定稿后缓存写入。LLaDA2.1 §4.3 查阈值 Decode、块内填充与编辑、多块回访。缓存依赖按实际 Attention mask 复算。

- **原始论文** [Chang 等，MaskGIT](<https://arxiv.org/html/2202.04200#S3>) — §3 的 mask scheduling 与图 2 查离散图像码本中并行预测、置信度保留、下一轮掩码与定稿顺序。

- **原始论文** [Dao 等，FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/html/2205.14135#S3>) — §3.1 算法 1 与 §3.2 定理 2 读精确 Attention 的分块、片上读写与 HBM I/O。注意力可见对数用于工作量估算，是否物化评分及 HBM 流量单独按内核建模。

- **官方文档** [NVIDIA Nsight Compute Profiling Guide](<https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline>) — “Roofline” 读算力上限、带宽线和拐点，“Memory Tables” 查 Device Memory 统计。采集时按阶段记录 FLOP/s、芯片 DRAM 流量、并行重叠与起止时刻，并核对精度。仿真先由目标时限反推资源，再以实测有效参数校准。

- **开源源码** [PyTorch CUDA memory.py](<https://raw.githubusercontent.com/pytorch/pytorch/v2.8.0/torch/cuda/memory.py#L526>) — 定位 max_memory_allocated、max_memory_reserved、reset_peak_memory_stats，区别 Tensor 已分配峰值、缓存分配器保留峰值与阶段采样窗口。设备外的内存峰值、磁盘容量和 I/O 按部署与保留策略另计。

- **内部资料** [全书大纲](../../../outline.md) — 与 LLMSys 模型规范 V1.2。

- **内部资料** [LLMSys 模型规范 V1.2](../../../model-spec.md) — 对应原文「目录大纲」中的相关机制或论述。

- **同一资料的原文链接** [DDIM](<https://arxiv.org/abs/2010.02502>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Ho 等，Denoising Diffusion Probabilistic Models](<https://arxiv.org/html/2006.11239#S2>) — §2 式 (2)–(7) 查正向链、闭式边缘及带干净样本条件的后验。§3.2 式 (11)–(12) 核对噪声参数化和简化损失。算法 1、2 对照训练抽样时间步与采样迭代回推，图 6 用于定位逐步重建现象。

- **同一资料的原文链接** [Latent Diffusion](<https://arxiv.org/abs/2112.10752>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [DiT](<https://arxiv.org/abs/2212.09748>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Peebles 与 Xie，Scalable Diffusion Models with Transformers](<https://arxiv.org/html/2212.09748#S3>) — · DiT models.py。§3、图 2–3 对照 Patch 化与四种条件注入，图 5 查消融。源码读 modulate、DiTBlock.forward、DiT.initialize_weights 和 unpatchify，核对缩放、平移、残差门与零初始化。附录 A 表 4 的 FLOPs 排除了 VAE，可用于第 7 小节校验分项口径。

- **同一资料的原文链接** [MMDiT](<https://arxiv.org/abs/2403.03206>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [MeanFlow](<https://arxiv.org/abs/2505.13447>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Lipman 等，Flow Matching for Generative Modeling](<https://arxiv.org/html/2210.02747#S3>) — §3.1–3.2 式 (6)–(9) 和定理 1–2 查条件路径、边缘速度与 CFM/FM 梯度关系，§4 查高斯条件路径。结合第 1 小节 MIT 讲义的 “Simulating an ODE”，对照 Euler 一次评估与 Heun 的两次评估。

- **同一资料的原文链接** [Self Forcing](<https://arxiv.org/abs/2506.08009>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Rolling Forcing](<https://arxiv.org/abs/2509.25161>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Causal Forcing](<https://arxiv.org/abs/2602.02214>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [条件偏移预印本](<https://arxiv.org/abs/2611.14033>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Sora 技术报告](<https://openai.com/index/video-generation-models-as-world-simulators/>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Wan 技术报告](<https://arxiv.org/html/2503.20314#S4>) — · Wan2.2 T2V 采样源码 · Wan2.2 Backbone源码。报告 §4.1.1、图 5 和 §4.1.3 定位首帧、时空压缩、VAE 特征缓存，Image-to-Video 小节查首帧条件。Wan2.2 查 WanT2V._prepare_model_for_timestep、generate 的 boundary 与引导，再查 rope_apply 与 WanModel.forward 的网格。用于区分 VAE 与去噪缓存，也区分高低噪声阶段专家与 Token 路由。

- **同一资料的原文链接** [D3PM](<https://arxiv.org/abs/2107.03006>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [MDLM](<https://arxiv.org/abs/2406.07524>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [LLaDA](<https://arxiv.org/abs/2502.09992>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Block Diffusion](<https://arxiv.org/abs/2503.09573>) — 原文所列的同一资料入口。

- **同一资料的原文链接** [Arriola 等，Block Diffusion](<https://arxiv.org/html/2503.09573#S3>) — · LLaDA2.1。Block Diffusion 图 1、§3 和算法 2 定位块间分解、块内去噪、定稿后缓存写入。LLaDA2.1 §4.3 查阈值 Decode、块内填充与编辑、多块回访。缓存依赖按实际 Attention mask 复算。

- **同一资料的原文链接** [LLaDA2.1](<https://arxiv.org/abs/2602.08676>) — 原文所列的同一资料入口。

- **编写说明** [算例与证据核对](../../../model-spec.md) — 模型配置证据 图像取第 3 小节 DiT 的表 1、表 4 和 Patch 化源码作锚点。视频参照第 5 小节 Wan 报告 §4.1.1 的网格与 §4.1.3 的 VAE 缓存，按 Wan2.2 采样循环校验阶段拆项。音视频分别数 Token，参照 LTX-2 的双流结构。语言用 Block Diffusion 算法 2 的去噪、定稿、写缓存事件。教学配置独立列出，MAC 计 2 FLOPs。 待校准的输入 业务交付目标、有效带宽/算力、同质量下的实际评估次数和峰值容量仍是仿真输入或测量量。首块与稳态分开，24 fps 流式视频的稳态下限按实际提交帧数计算。用于具名设备之前需要具体实现的工作集、数据路径和测量条件。 待确认 请确认本版资料、阅读定位与性能证据口径。源码采用静态核对，后续仿真以可公开复算的配置和教学假设为输入。
