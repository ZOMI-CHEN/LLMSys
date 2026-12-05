<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.8 扩散模型与生成架构

生成一张 $1024\times1024$ 图像时，模型可以先处理 $128\times128$ 的潜变量网格，再把每 $2\times2$ 个格点打成一个 Token。去噪器因此只接收 4096 个视觉 Token。但如果采样需要 20 次网络评估，同一张网格仍要经过主干 20 次。生成视频时，网格再多一个时间轴。模型也可以每次只去噪一段视频，让已完成的片段进入历史缓存，并提前交给播放器。

在每次更新中，生成架构决定四件事：当前状态用什么表示，网络预测什么，这次能看见哪些位置，更新结果何时能交付。空间压缩缩小了状态，少步模型减少了更新次数，因果布局改变了跨段依赖。三者对应不同的算力、带宽和状态容量。理解生成过程，就能解释为什么减少去噪步未必能按比例缩短端到端时延，以及为什么缓存只在特定可见性下成立。

## 扩散模型基本原理

### 从加噪样本推到反向更新

DDPM [[1]](#ref-1) 把生成问题变成一系列逐渐加噪的小转移。训练时有干净数据 $x_0$，可以构造任意噪声等级下的输入。推理时从高噪声状态开始，模型估计下一次反向转移。用 $t=1,\ldots,T$ 标记噪声等级，定义 $\beta_t\in(0,1)$、$\alpha_t=1-\beta_t$、$\bar\alpha_t=\prod_{j=1}^t\alpha_j$。一步和多步边缘分别为

$$
\begin{aligned}
q(x_t\mid x_{t-1}) &= \mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I),\\
q(x_t\mid x_0) &= \mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).
\end{aligned}
$$

第二行可以直接从方差递推得到。若上一步方差为 $1-\bar\alpha_{t-1}$，乘上 $\sqrt{\alpha_t}$ 后再加入独立噪声，方差变为 $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$。因此训练可一次构造 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$，其中 $\epsilon\sim\mathcal N(0,I)$。噪声调度通过 $\bar\alpha_t/(1-\bar\alpha_t)$ 决定每个等级的信噪比。只要终点信号足够弱，就可以用标准高斯近似采样的初态。

@fig-diffusion-path 把训练和生成放在同一条时间轴上。训练端可以跳到某个 $t$，因为知道 $x_0$。反向链每一轮必须先拿到当前状态的估计，才有下一轮的输入。

![正向边缘让训练直接抽取一个噪声等级，反向采样则逐步更新输入。依据 DDPM 的算法 1 和算法 2 绘制。](images/diffusion-path.png){#fig-diffusion-path fig-alt="干净样本到噪声的正向路径，以及从噪声逐步重建的反向路径"}

给定 $x_0$ 时，$q(x_{t-1}\mid x_t,x_0)$ 正比于 $q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)$。两个高斯因子相乘，精度相加，交叉项给出均值。把 $x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$ 代回，可得

$$
\begin{aligned}
\tilde\beta_t &= \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,\\
\tilde\mu_t(x_t,x_0)&=
\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\right).
\end{aligned}
$$

推理时把未知的 $\epsilon$ 换成 $\epsilon_\theta(x_t,t,c)$，其中 $c$ 是可选条件。对固定反向方差 $\sigma_t^2 I$，中间反向步的高斯 KL 中，与均值预测有关的项是均值平方误差除以 $2\sigma_t^2$。换成噪声参数化后，系数是 $\beta_t^2/[2\sigma_t^2\alpha_t(1-\bar\alpha_t)]$。DDPM 的简化目标去掉这项随时间变化的权重，用 $\mathbb E\|\epsilon-\epsilon_\theta(x_t,t,c)\|^2$ 训练，因而改变了各噪声等级的相对贡献。采样则在每轮用预测均值加上相应方差的随机量，标准算法的最后一步取均值。

### 从噪声预测到 Score 与连续时间

设 $a_t=\sqrt{\bar\alpha_t}$、$b_t=\sqrt{1-\bar\alpha_t}$。给定 $x_0$ 时，高斯核对 $x_t$ 的对数梯度为 $-(x_t-a_tx_0)/b_t^2=-\epsilon/b_t$。对边缘密度 $q_t(x_t)=\int q(x_t\mid x_0)q(x_0)\,dx_0$ 求导并除以 $q_t(x_t)$，得到

$$
\nabla_{x_t}\log q_t(x_t)=-\frac{\mathbb E[\epsilon\mid x_t]}{b_t}.
$$

平方损失的最优预测是条件期望，所以噪声模型除以 $-b_t$ 就给出边缘 Score 的估计。条件生成时使用 $\mathbb E[\epsilon\mid x_t,c]$。同一组 $(a_t,b_t)$ 下，也可以预测干净数据或旋转后的目标 $v_t=a_t\epsilon-b_tx_0$。由 $a_t^2+b_t^2=1$ 得 $x_0=a_tx_t-b_tv_t$ 和 $\epsilon=b_tx_t+a_tv_t$。这些表达可代数互换，直接对不同变量做未加权回归仍会改变各时间点在目标中的相对权重。

连续时间下，Score SDE [[2]](#ref-2) 写正向过程 $dx=f(x,t)\,dt+g(t)\,dW_t$。当扩散系数只依赖时间时，反向 SDE 的漂移为 $f-g^2\nabla_x\log p_t$，沿递减的 $t$ 积分。对应的 probability-flow ODE 漂移为 $f-\tfrac12g^2\nabla_x\log p_t$。从 Fokker–Planck 方程看，扩散项 $\tfrac12g^2\Delta p_t$ 可重写成 $-\nabla\cdot(-\tfrac12g^2p_t\nabla\log p_t)$，于是成为 ODE 连续性方程中的一部分。在精确 Score、相同端点分布与适用的正则性条件下，两条路径具有相同的单时刻边缘分布。随机轨迹与确定性轨迹的联合分布可以不同。

DDIM [[3]](#ref-3) 让同一类噪声模型沿选定的时间子序列更新。设从 $t$ 跳到 $s<t$，先估计 $\hat x_0=(x_t-b_t\hat\epsilon)/a_t$，再计算

$$
x_s=a_s\hat x_0+\sqrt{b_s^2-\sigma_{t\to s}^2}\,\hat\epsilon+\sigma_{t\to s}\xi,
\qquad \xi\sim\mathcal N(0,I).
$$

$\sigma_{t\to s}=0$ 时，给定初始噪声，后续路径确定。时间点变少可以减少网络评估，模型误差也会在更大的更新跨度上传播。训练时的噪声等级数、推理时间网格上的更新次数、实际模型评估次数（NFE）应分别记录。后文的求解器、CFG 和蒸馏分别会改变这些量之间的关系。

## 潜空间扩散与图像生成

### 压缩的是状态网格

Latent Diffusion [[4]](#ref-4) 在图像和去噪主干之间加入感知压缩。VAE 编码器 $E$ 把训练图像映射为潜变量 $z_0=E(x)$，去噪过程在 $z_t$ 上学习，解码器 $D$ 把生成的潜变量映回像素。文生图从潜空间噪声初始化。图生图可以先编码源图，再从一个中间噪声等级出发。起点越接近高噪声端，模型可以重画的内容越多，保留原图结构的约束也越弱。

以空间压缩率 8 的教学配置为例，$1024^2$ 像素变为 $128^2$ 潜格点，空间位置减少到 $1/64$，通道数另外计。VAE 解码仍要恢复整个像素网格。若细小文字或纹理在压缩时已丢失，延长采样链只能依据条件重新生成这些细节。早期 Stable Diffusion 的 U-Net 在潜网格上做多尺度处理。下采样扩大感受野，跳连将同尺度特征送给上采样侧，文本条件在含 Transformer 的块内影响去噪。对于 U-Net，每个尺度的算子和特征尺寸要分别核算。

### 条件如何进入去噪器

把某层空间特征展为 $X\in\mathbb R^{M\times d_x}$，文本编码为 $C\in\mathbb R^{L_c\times d_c}$。Cross Attention 把 $X$ 投影成 $Q$，把 $C$ 投影成 $K,V$，用 $\mathrm{softmax}(QK^\top/\sqrt{d_h})V$ 将文本信息写回 $M$ 个视觉位置。视觉查询随去噪状态变化。若该层的文本输入和投影矩阵固定，文本侧 K/V 可预投影，但是否实际复用取决于实现。@fig-latent-path 中间路径显示重复调用的 U-Net，末端解码发生在更新完成之后。

![潜空间去噪的张量路径。文本条件进入去噪主干，完成的潜变量交给 VAE 解码。依据 Latent Diffusion 图 3 独立绘制。](images/latent-path.png){#fig-latent-path fig-alt="训练图像经编码器得到潜变量，推理从噪声开始，去噪主干读取文本条件，最后经解码器生成图像"}

Classifier-Free Guidance [[5]](#ref-5) 在训练中用一定概率丢弃条件，让同一个网络支持条件与空条件。以常用框架尺度 $w$ 表示，推理组合为 $\hat\epsilon=\epsilon_{\varnothing}+w(\epsilon_c-\epsilon_{\varnothing})$。$w=1$ 回到条件预测。提高 $w$ 能强化提示词相关方向，也可能牺牲多样性或引入过度强化的颜色与边缘。

Diffusers 的 Stable Diffusion 实现 [[6]](#ref-6) 可把同一潜变量复制到批维两侧，分别接空条件和文本条件，再把一次 U-Net 调用的输出拆回两份。若原 Batch 为 $B$，主干此时处理的是 $2B$ 的工作量。权重可在同一次执行中复用，峰值工作区与计算需按扩大后的 Batch 估计。CFG 强度、分支数和调用数因此需要分开记录。

## 从 ViT 到 Diffusion Transformer

### 从视觉网格到 Token 序列

ViT [[7]](#ref-7) 把一块 $p\times p$ 的图像映射成一个向量。设输入为 $H_z\times W_z\times C_z$，使用步长等于核大小的 Patch 投影，补齐后的序列长度为 $N=\lceil H_z/p\rceil\lceil W_z/p\rceil$，每个 Patch 的输入有 $p^2C_z$ 个元素，经线性层进入宽度 $d$。当位置表来自训练分辨率，ViT 可以把其二维网格插值到更大的网格。行列坐标只有在展平规则和位置编码一致时才有意义。

DiT [[8]](#ref-8) 把这一操作搬到带噪潜变量上。上例以 $p=2$ 得到 $64\times64$ 的视觉 Token 网格。加位置编码后，每个 Block 在 $[B,N,d]$ 上更新全部 Token，输出头把每个 Token 投影成相应 Patch 的预测，按原网格还原为潜变量形状。原论文的 DiT 实现 [[9]](#ref-9) 用二维 sin-cos 位置编码，并在有学习方差的配置中让输出通道涵盖预测与方差相关分量。Patch 变大可以显著缩小序列，但模型必须在单个向量内表达更大范围的局部结构。

固定空间网格时，把 Patch 边长从 2 加到 4，会把有效位置从 4096 降为 1024。固定 $d$ 下，主干投影和 FFN 的位置相关部分约变为原来的 $1/4$，全局 Attention 的 query-key 对数变为原来的 $1/16$。输入输出 Patch 投影的每位置宽度同时增大，且画质要重新评估，不能从主干 FLOPs 比例推断等质收益。

### 条件对残差和模态交互的影响

AdaLN-Zero 把时间和条件投影为多组平移、缩放与残差门。以 Attention 子层为例，令 $c$ 表示条件向量，有

$$
u=(1+s(c))\odot\mathrm{LN}(X)+b(c),\qquad
X'=X+g(c)\odot\mathrm{Attn}(u).
$$

FFN 子层再用另一组参数调制 $X'$。原版将生成六组向量的末层初始化为零，使残差门从零开始，Block 初始行为为恒等。训练后，时间和条件既能改变注意力计算的输入分布，也能改变写回残差流的更新量。@fig-dit-conditions 左侧对应这条路径。若文本是多 Token 序列，只把它汇聚到一个向量会压缩词级信息，Cross Attention 或多流联合 Attention 可以保留这些位置。

MMDiT [[10]](#ref-10) 为文本和图像各自保留投影与调制参数，把两组查询、键和值沿序列维拼接后做联合 Attention，再拆分输出回各自模态。设两组长度为 $N_c,N_v$，联合评分覆盖 $(N_c+N_v)^2$ 对，其中两个跨模态方向共有 $2N_cN_v$ 对。文本流的深层状态可以从当前视觉状态读信息，跨去噪轮精确复用整条文本流需要满足更强的独立性条件。FLUX 的公开实现 [[11]](#ref-11) 先执行双流 Block，随后进入处理拼接序列的单流 Block。后者进一步共享计算路径。检查双流或单流实现时，序列可见性、QKV 投影是否共用、FFN 是否分流要分别看。

![AdaLN-Zero 的调制和残差门，以及 MMDiT 的跨模态 Attention。依据 DiT 图 3 和 MMDiT 的架构说明独立绘制。](images/dit-conditions.png){#fig-dit-conditions fig-alt="左侧条件调制后进入注意力，再经残差门写回；右侧分别投影的图像和文本进入联合注意力后拆分"}

DiT-MoE [[12]](#ref-12) 则把一部分稠密 FFN 换成多个专家。Router 读取每个视觉 Token 的特征，选择一组路由专家，将相应输出按权重汇合。共享专家可以处理各位置共同需要的变换。若有 $E$ 个等宽路由专家、每 Token 选择 $k$ 个，路由 FFN 的理论 Token-专家对数由 $NE$ 降到 $Nk$，共享专家和 Router 另计。小批量或专家集中时，实际权重读取、分组效率和设备间搬运可能限制收益。这个机制的路由粒度是 Token。后面 Wan2.2 的高低噪声专家则按整轮时间位置选主干，可以用相同的容量、激活和搬运口径分析。

## 流匹配与生成加速

### 学速度场，再积分

Flow Matching [[13]](#ref-13) 直接为概率路径构造速度监督。这里取 $\tau=0$ 为噪声，$\tau=1$ 为数据，与前文 DDPM 噪声等级的方向相反。用 $\epsilon$ 和 $x$ 表示一对端点，线性路径及其条件速度是

$$
z_\tau=(1-\tau)\epsilon+\tau x,\qquad
\dot z_\tau=x-\epsilon.
$$

同一个 $z_\tau$ 可能来自多组端点。网络在该位置以平方损失回归 $x-\epsilon$，最优解是条件均值 $v^*(z,\tau)=\mathbb E[x-\epsilon\mid z_\tau=z]$。对任意测试函数 $\phi$，沿路径求导得到 $\frac{d}{d\tau}\mathbb E[\phi(z_\tau)]=\mathbb E[\nabla\phi(z_\tau)\cdot v^*(z_\tau,\tau)]$。经分部积分可得 $\partial_\tau p_\tau=-\nabla\cdot(p_\tau v^*)$。在满足 ODE 适定性等条件时，积分该边缘速度场即可把噪声分布推进到目标分布。Flow Matching 还允许其他条件路径。线性构造是用于说明机制的一种选择。

Rectified Flow [[14]](#ref-14) 用直线路径监督，并可通过 reflow 重新组成端点对。先用已学习的流把噪声积分到生成端点，再用这些对应端点训练下一轮，有机会得到更直的实际轨迹。条件训练的单对端点即使用直线连接，许多路径的交叠也会令边缘速度场的积分曲线弯曲。这个差异决定了粗步积分会偏离多少。

### 少步来自求解器或新的学习目标

固定 $v_\theta$ 时，Euler 用 $z_{\tau+h}=z_\tau+h v_\theta(z_\tau,\tau)$。Heun 先用 Euler 预测 $\tilde z$，再对起点速度和 $(\tilde z,\tau+h)$ 的速度取平均。MIT 讲义 [[15]](#ref-15) 的这组更新说明，两个求解器即使步数相同，NFE 也可能不同。若每次场评估还用两路 CFG，同一时间步的分支计算要继续累加。

少步模型可以直接学习跨越更长时间的变换。Consistency Models [[16]](#ref-16) 让同一 probability-flow ODE 轨迹上不同噪声位置映射到同一个低噪声端点。训练时用相邻轨迹点建立一致约束，再以低噪声边界附近的恒等映射固定目标。蒸馏版本用教师构造相邻点，独立训练版本使用另一条目标估计路径。推理可一步映射，也可通过重新加噪继续细化。

DMD [[17]](#ref-17) 让学生输出的分布贴近目标分布。对学生生成结果再加噪，在共同噪声等级下估计目标分布和学生分布的 Score。两者的差提供调整生成器的方向，学生分布侧的估计随生成器更新。原论文还加入配对回归帮助稳定训练。这使少步成本转移到训练，服务端再按实际生成器次数核算。

MeanFlow [[18]](#ref-18) 学的是区间位移除以时长。对沿轨迹到达的 $z_t$，定义 $u(z_t,r,t)=(t-r)^{-1}\int_r^t v(z_\tau,\tau)\,d\tau$。固定 $r$ 沿轨迹对 $(t-r)u$ 求导得到 $u+(t-r)\,du/dt=v(z_t,t)$，且 $du/dt=\partial_t u+(\nabla_z u)v$。这个恒等式给出含 JVP 的训练目标。推理可用 $z_r=z_t-(t-r)u(z_t,r,t)$ 跨越一段区间，方向随所用时间约定变化。@fig-flow-steps 对照逐点评估和区间更新的对象。单步结果需要连同引导、分辨率与质量门槛比较。

![逐点评估速度与直接预测区间位移。依据 Flow Matching、MIT 6.S184 与 MeanFlow 的定义绘制。](images/flow-steps.png){#fig-flow-steps fig-alt="Euler 从当前点更新，Heun 增加一次终点速度评估，区间模型直接预测两个时间点间的位移"}

## 视频生成与时空建模

### 从视频帧到时空网格

视频首先放大的是状态。把每帧单独编码可以压缩空间，却会把帧间冗余留给去噪主干。Video VAE 在像素序列上做时空压缩，再以较低的空间分辨率和时间分辨率表示运动。因果编解码器中，当前时刻的输出仅依赖该时刻和过去的输入。因果卷积因而可以把短的历史特征留到下一段，减少分段编解码的重算。训练或生成时允许去噪器读取多少前后文，由另一个 Attention 布局决定。

Sora 的技术报告 [[19]](#ref-19) 将压缩视频切成时空 Patch，把不同尺寸和时长表示为不同形状的网格。单帧图像是时间轴长度为一的特例。HunyuanVideo [[20]](#ref-20) 给出更完整的执行链：Causal 3D VAE 构造潜变量，3D Patch 投影得到视频 Token，文本与视频先进入各自的流，再拼接送入单流 Block。其 3D RoPE 把每个头的 Q、K 通道划为时间、高度、宽度三组，对三个坐标分别施加旋转。因此相同的展平索引差在行尾、跨帧或同一行上的含义由对应坐标区分。

Wan2.1 的报告 [[21]](#ref-21) 给出了可复算的首帧边界。对满足 $F=1+4m$ 的帧序列，第一帧只压缩空间，后续每四帧形成一个潜时间位置。其空间压缩为 8，潜变量通道数为 16，主干 Patch 为 $(1,2,2)$。以 $720\times1280$、49 帧为例，潜网格是 $13\times90\times160$，Patch 网格成为 $13\times45\times80$，合计 46,800 个视觉 Token。若请求 48 帧，仿真先补到 49 帧，解码后再裁回 48 帧。对照框图 @fig-video-grid，帧数向上补齐和第一帧的处理发生在时间轴，两次空间缩放发生在另外两个轴。

![首帧边界、VAE 压缩与时空 Patch 形成的张量形状。依据 Wan 技术报告图 5、图 9 独立绘制。](images/video-grid.png){#fig-video-grid fig-alt="48 帧请求补齐为 49 帧，经 VAE 和时空 Patch 提取后得到 46800 个 Token"}

Wan2.2 的一些配置 [[22]](#ref-22) 在高噪声与低噪声阶段加载或选用不同的专家主干。T2V 采样在每轮根据当前时间步与边界决定用哪个模型。此时同一轮的全部视觉 Token 通过同一个专家，高噪声段承担早期结构形成，低噪声段承担后续细化。两套权重同时驻留时，显存要为两套模型留空间。若分阶段将权重换入设备，切换处要留出搬运和预取预算。Wan2.2 的其他配置可采用不同 VAE 或单个主干，容量估算必须标出检查点。

### Attention 的可见性与条件控制

设压缩并 Patch 化后的时间长度为 $T_p$，每个时刻有 $S=H_pW_p$ 个位置。全时空 Attention 的逻辑 query-key 对数为 $(T_pS)^2$。分解式 Attention [[23]](#ref-23) 可先让同帧的 $S$ 个位置相互交流，再让同一空间坐标上的 $T_p$ 个位置跨帧传播。如果两次都用全头宽，对数之和为 $T_pS^2+ST_p^2$，两次投影和中间状态另计。如果在同一个 Block 里把头宽分给两种可见性，投影量可保持一致，每类对数以相应的头宽加权。分解后，一次空间混合加一次时间混合可以传播远程信息，但其组合依赖与单次联合评分不同。局部窗口进一步限制每个查询的范围，需要靠重叠窗口、全局层或跨层传播保留长距离对应。FlashAttention 等实现会影响存储和 I/O，逻辑对数仍由可见范围决定。

文字控制通常通过 Cross Attention 或联合文本流进入主干。图生视频还可以把编码后的首帧与噪声潜变量、位置掩码或参考条件一起送入去噪器。这样首帧提供布局和外观，文本补充动作与语义。MotionCtrl [[24]](#ref-24) 把相机路径和物体轨迹作为不同来源的条件，分别描述全局视角变换与局部运动。相机姿态能约束镜头的时序关系，物体轨迹能指明局部位移，两条路径还需保留模型补全遮挡与生成新内容的空间。估算这些控制方式的成本时，先确定它们增加了主干序列长度、额外编码器，还是每个 Block 内的小投影。

### 从整段去噪到因果交付

整段双向去噪时，早期帧可读取后续帧。这样一整段能共同调整镜头和遮挡，但后续仍在更新时，前面的内容也会受到影响。因果分块允许活动块读取已定稿的前缀和块内位置，使定稿的前缀不再受到未来状态影响。一块完成后写入历史 KV，因果解码器可按边界把已完成的视频片段交给播放器。@fig-video-stream 的上半部分跟踪整段每轮重算的范围，下半部分跟踪活动块从噪声到写入历史再到提交的顺序。前缀仍稳定、模型与位置编码兼容时，历史 KV 可以精确复用。活动块内任一位置变化都会传播给其他位置，它们的状态通常还要随轮刷新。

![整段生成与块因果视频生成的执行时序。依据 CausVid 和 Self Forcing 的执行路径绘制。](images/video-stream.png){#fig-video-stream fig-alt="整段视频各轮去噪后统一交付，因果视频逐块去噪并将完成的块写入历史和交付"}

Diffusion Forcing [[25]](#ref-25) 给各时间位置独立分配噪声等级，让因果模型接触较干净的历史和较高噪声的新位置。生成时可以呈现不同时间位置不同噪声程度的对角进度。CausVid [[26]](#ref-26) 从多步双向教师构造 ODE 解对用于初始化，再用分布匹配蒸馏训练少步因果学生。这样可以把离线教师的生成质量迁移到可分块执行的学生。若教师利用了学生生成当前块时看不到的未来帧，直接做点对点映射会引入条件不一致。

Self Forcing [[27]](#ref-27) 在训练中也让模型先生成一段并将自己的输出送回历史，让后续块看到推理时会遇到的前缀误差。推理的滚动 KV 缓存保留最近窗口并逐步驱逐旧块。新块读到训练中更熟悉的历史分布，有限窗口却会逐渐丢失远期约束。Rolling Forcing [[28]](#ref-28) 在滑动窗口中联合去噪活动位置，并用保留初始帧 KV 的 attention sink 作为长程锚点。Causal Forcing [[29]](#ref-29) 则把因果性提前到 ODE 蒸馏的教师，从而让同一条件下的帧级噪声和目标对更符合学生的依赖关系。近期条件偏移研究 [[30]](#ref-30) 探索在一个网络内兼顾生成与生成分布的速度估计，主要改变蒸馏的训练状态和资源组织。这里以公开实验为证据，流式性能仍按具体管线分别测量。

播放器的约束取决于真实交付多少帧。24 fps 下，一个稳态块若交付 8 帧，每 $8/24=0.333$ 秒至少要生成并解码一块。若第一块包含独立首帧和后续四帧，同样两个潜时间位置只会产出 5 帧，首块预算应由产品交互要求单列。由此可以分别检查生成 Attention 的因果性、VAE 的分段输出能力以及播放器拿到完整块的时刻。

### 音视频需共同表示时间

视频潜变量是三维网格，音频潜变量通常是一维时间序列。两种 Token 的时间间隔和特征宽度可以不同。LTX-2 [[31]](#ref-31) 给视频和音频各自的编码器、去噪流和解码器，通过双向跨模态 Attention 将两条流耦合。视觉运动可以为音频事件提供时间线索，音频事件也可反向约束视觉变化。时间 RoPE 用于跨模态匹配，条件调制将时间步信息送入两条流。若视频和音频 Token 数为 $N_v,N_a$，两个方向各有 $N_vN_a$ 个逻辑可见对，另计两条流自己的 Attention、投影和 FFN。图像运动和音频相互影响的收益需要和增加的跨流前向开销一起评估。

先生成视频再配音时，音频只读取已经给定的画面，两个阶段可采用各自的采样计划。联合生成则在同一更新过程中协调两条时间轴。流式音视频还需要等相应视频帧、音频区间和解码缓冲都齐备，才能交付同步片段。LTX-2.3 [[32]](#ref-32) 可作为同系列版本入口。引用吞吐或显存时，应明确采样管线、两阶段细化和上采样是否计入。

## 离散扩散与语言生成

D3PM [[33]](#ref-33) 用类别转移矩阵替代高斯加噪。令 $x_t$ 是 one-hot 行向量，前向一步是 $q(x_t\mid x_{t-1})=\mathrm{Cat}(x_{t-1}Q_t)$，累计转移为 $\bar Q_t=Q_1\cdots Q_t$。若选用吸收态 $m$，未遮盖位置可以原样保留，或以概率 $\beta_t$ 进入 $m$，进入后保持。令 $a_t=\prod_{j\le t}(1-\beta_j)$。给定该位置在 $t$ 已被遮盖，且 $s<t$，由事件嵌套得

$$
\Pr(x_s=x_0\mid x_t=m,x_0)=\frac{a_s-a_t}{1-a_t}.
$$

模型估计该位置的干净类别，采样器决定本轮揭开哪些位置。MaskGIT [[34]](#ref-34) 在图像码本上用置信度控制多位置迭代，逐步缩小重新遮盖的集合。MDLM [[35]](#ref-35) 对吸收态转移施加仍未遮盖的 Token 继续保留、干净预测不输出掩码等约束，将连续时间目标化简为按噪声时刻加权的掩码交叉熵。LLaDA [[36]](#ref-36) 用固定 Prompt 和被掩码的响应训练语言去噪器，并可按置信度选择优先解掩码的位置。LLaDA2.1 [[37]](#ref-37) 再加入对已填位置的直接编辑，用单独阈值控制填入和纠错。这些策略改变的是写回规则，因此要连同训练目标说明。

以八个响应位置为例，第一轮先揭开第 3、7 位，第二轮再揭开第 1、2、4 位。此时连续可用的前缀长度最多为 4，且只有当采样器承诺定稿这 4 位时，才能对外提交。如果整段使用双向 Attention，固定 Prompt 的深层表示也可能随响应改变。Block Diffusion [[38]](#ref-38) 把联合概率分解为各块在已完成前缀下的条件概率，块内用多轮去噪，标准采样在当前块定稿后才初始化下一块。在块因果布局下，前缀不依赖活动块，定稿后才写入的 K/V 可供后续块精确复用。每轮的主干位置数、投影到词表的位置数、实际更新位置数和可提交数一般不同。连续视频块积分潜变量，离散语言块评分词表，两者都要沿这条提交路径单独计轮次和工作量。

![八个响应位置的乱序更新与连续提交。用全响应迭代展示评分、写回和提交的区别。前四位的定稿是示意的输出事件。](images/masked-positions.png){#fig-masked-positions fig-alt="第一轮只填第 3、7 位，第二轮增加第 1、2、4 位，第一块定稿后才交付前四位"}

## 生成架构的计算开销与仿真

### 从状态和可见性计算工作量

沿用上文的网格，设活动位置数为 $N$、各头加权后的可见 query-key 对数为 $P$、隐藏宽度为 $d$。一个简化 DiT Block 取相同宽度的 Q/K/V/O 和扩张倍数 4 的两层 FFN。以一次 MAC 计 2 FLOPs，四个注意力线性映射用 $8Nd^2$，FFN 用 $16Nd^2$，QK 评分与加权 V 大约用 $4dP$。$L$ 层的主干每分支计算量为

$$
F_{\mathrm{eval}} = L(24Nd^2+4dP),\qquad
N=\left\lceil\frac{T_z}{p_t}\right\rceil
  \left\lceil\frac{H_z}{p_h}\right\rceil
  \left\lceil\frac{W_z}{p_w}\right\rceil.
$$

同一序列的所有头有相同可见性时，$P$ 就是每个头的对数。分解式仿真把一半头宽给帧内 Attention，另一半给时间 Attention，因此 $P=(T_pS^2+ST_p^2)/2$，且四个线性投影保持同样宽度。因果分块用 $P=N(N+H)$，其中 $H$ 是缓存的历史位置数。每次网络评估按实际分支和 Batch 累加，词表投影加 $2N_{\mathrm{score}}dV$ FLOPs，其中 $N_{\mathrm{score}}$ 为真正打分的位置数，$V$ 为词表大小。音视频双流各自使用这一主干公式。若两次跨流 Attention 都用宽度 $d_a$，每层每分支另加 $8d_a(N_vd+N_ad_a)$ 的投影与 $8d_aN_vN_a$ 的双向评分和加权。主干公式省略归一化、激活函数、软最大、输入输出投影、文本编码器、VAE、采样器标量操作及上采样。各自的计量窗口要和端到端交付时间对齐。

仿真取 $L=24$、$d=1536$、BF16。按 $12Ld^2$ 计模型矩阵参数，权重约 1.36 GB。使用全宽 K/V，缓存 $H$ 个位置时单序列驻留为 $2LHd b$ 字节，其中 $b=2$。注意力的 $P$ 能决定部分工作量，显存却不必保存 $P$ 个评分。FlashAttention [[39]](#ref-39) 的分块和在线归一化可以避免在 HBM 物化整个评分矩阵。此处作显式流量情景假设：每次前向从 HBM 读一次权重，每层按活动张量读入和写回各一次，每分支每层读一次所需历史 KV，定稿时写入一次新 KV。音视频跨流层另计一次两流边界读写。峰值驻留估算用常驻权重、缓存以及按每分支 $8Nd b$ 预留的活动工作区，语言加词表缓冲。缓存命中、临时缓冲复用和算子内部溢写会改变实际流量，显存分配器保留峰值也可高于 Tensor 峰值。可分别用 Nsight Compute 的 DRAM 和 Roofline 指标 [[40]](#ref-40) 以及 PyTorch 的分配、保留峰值统计 [[41]](#ref-41) 校准。

### 从交付预算反推算力、带宽和容量

若阶段可用时间为 $\Delta t$，完成 $F$ FLOPs 和估计的 $D$ 字节 HBM 搬运，要求的有效算力与带宽分别为 $F/\Delta t$ 和 $D/\Delta t$。在算力 $C$ 与带宽 $B_w$ 可重叠的上限情形下，模型给出的阶段时延下界是 $\max(F/C,D/B_w)$。串行的编解码和不可重叠的传输要加到关键路径。容量由同时驻留的权重、KV 和工作区取峰值，独立于时限。若采用主机卸载，还须按对应时间窗口反推主机内存与互联带宽，多卡时分别报告全局和每卡容量。输出存储按码率乘以保留时长和并发流数计算。例如 100 路、每路 8 Mbit/s、各保留 60 秒的编码后视频约占 6 GB，持续写入约 100 MB/s，音频码率和封装另计。这是落盘场景参数，与模型显存容量独立。

下面结果由交互算例的默认配置逐项计算，Batch 为 1。图像用 1024²、20 次评估、2 个 CFG 分支，主干预算 2 秒。离线的两种视频和联合音视频都用 720p、24 fps、2 秒输出、20 次评估、2 个分支，主干预算 30 秒。分阶段配音对照保持相同的音视频形状，串行执行两组各 20 次评估，音频去噪以冻结的视频特征为单向条件。流式视频以两个潜时间位置为一块，历史窗口四个潜时间位置，稳态每块交付 8 帧。示例从 $1/3$ 秒的交付周期中给主干 0.28 秒，其余约 53 ms 留给解码和交付。块内使用四次去噪和一次定稿前向，单分支。音视频例将音频简化为每秒 25 个 Token、宽度 768，采用双向跨流层。语言对照沿用 8192 输入、512 输出的单次请求，使用相同宽度的教学主干和 32,768 词表。两者都从已有 Prompt KV 开始，解码阶段预算 8 秒，采用单分支。AR 以 512 个稳态位置近似，块扩散每 16 个位置用四轮去噪及一次定稿前向。定稿前向不投影词表。

| 路径 | 主干 FLOPs | HBM 情景读写 | 有效算力需求 | 有效带宽需求 | 估计峰值驻留 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 图像，全 Attention | 321.6 TFLOP | 51.3 GB | 160.8 TFLOP/s | 25.7 GB/s | 1.45 GiB |
| 离线视频，全时空 | 15,462.5 TFLOP | 303.2 GB | 515.4 TFLOP/s | 10.1 GB/s | 3.41 GiB |
| 离线视频，时空分解 | 3,042.6 TFLOP | 303.2 GB | 101.4 TFLOP/s | 10.1 GB/s | 3.41 GiB |
| 流式视频，每稳态块 | 163.6 TFLOP | 23.8 GB | 584.2 TFLOP/s | 84.9 GB/s | 4.40 GiB |
| 离线联合音视频 | 15,901.2 TFLOP | 593.1 GB | 530.0 TFLOP/s | 19.8 GB/s | 4.04 GiB |
| 视频生成后配音 | 15,682.2 TFLOP | 451.7 GB | 522.7 TFLOP/s | 15.1 GB/s | 3.88 GiB |
| 语言，AR | 1.39 TFLOP | 1,385.2 GB | 0.17 TFLOP/s | 173.2 GB/s | 2.55 GiB |
| 语言，块扩散 | 6.88 TFLOP | 429.9 GB | 0.86 TFLOP/s | 53.7 GB/s | 2.56 GiB |

离线视频用分解式 Attention 后，当前情景的主干 FLOPs 约降至 $1/5$，因为两者共享投影和活动张量字节假设，表中的边界流量相同。真实算子内部流量和两种布局的生成质量要分别校准。在示例设备有效算力 400 TFLOP/s、带宽 1200 GB/s、显存 8 GiB 的假设下，全时空视频主干下界约 38.7 秒，超过 30 秒预算。分解式下界约 7.6 秒，在主干预算内。这一变化来自减少 $P$。当帧内 Token 仍很密集或新引入的投影、重排很重时，节省量会变化。

流式视频每块的工作量远小于整段，却有更短的交付期限。它的算力需求高于两种离线方案，额外的历史 KV 也把峰值驻留推高。在 400 TFLOP/s 下，0.28 秒只允许 112 TFLOP。本例每次前向约 32.7 TFLOP，最多容纳三次，其中一次是定稿，于是只余两次去噪。若质量要求四轮，可以改活动块宽度、历史窗口、网格或可见性，再重新计帧交付节奏与条件质量。增加离线设备利用率的批处理不一定能缓解单流的实时期限。

联合音视频的两路更新共享同一采样循环，每轮要更新两条流。分阶段管线共执行 40 次前向，但后 20 次只更新音频，并读取冻结的视频特征，所以本例计算和 HBM 情景读写都较少。分阶段路径的时延下界按两个阶段分别取计算与搬运的最大时间后求和。相比双向耦合，单向条件的视觉部分已固定，同步质量需要另做评估。

语言块扩散的词表投影与活跃窗口重算使主干 FLOPs 约为 AR 的五倍，读写在此情景下降到约 31%。因为权重和完整前缀的访问从 512 次下降到 160 次，在假设设备上主干下界由约 1.15 秒降到 0.36 秒。若 AR 的并发批能充分摊薄权重访问，或者块扩散为维持质量需要更多轮次，差距会缩小甚至翻转。真实比较还要记录应用收到连续已定稿文本的时刻，尤其是首块和块间空档。

在算例中切换 2 秒和 5 秒视频，保持 720p 时潜时间位置分别为 13 和 31。全时空的 $P$ 增至约 5.69 倍，投影相关工作只增至约 2.38 倍。再对比缩减评估次数，便能将空间与时间可见性的收益与少步模型的收益区分开。这里的算力、带宽和驻留均为指定情景的工程估算。Sora 等未披露完整配置的模型，以及少步与多步的质量等价性，需要独立证据。

[在独立页面打开生成模型资源仿真](images/generation-lab.html)。

<iframe id="generation-resource-lab" src="images/generation-lab.html" title="生成模型算力、带宽与存储交互式仿真" width="100%" height="560" style="display:block;border:0" loading="lazy"></iframe>
<script>
window.addEventListener('message', function (e) {
  const frame = document.getElementById('generation-resource-lab');
  if (frame && e.origin === location.origin && e.source === frame.contentWindow
      && e.data?.kind === 'llmsys-generation-height' && Number.isFinite(e.data.height)) {
    frame.height = Math.max(200, Math.min(1600, e.data.height));
  }
});
</script>

## 总结与思考

扩散与流匹配让生成器在一个表示上反复执行受条件控制的状态更新。VAE 压缩和 Patch 化降低每次看到的位置数，求解器和少步训练改变同一内容需评估多少次，因果分块则把部分计算变成可复用状态并改变交付时刻。在算例里，时空分解显著降低了离线视频的计算量，而流式视频即使每块工作量更小，仍可能因短期限需要更高的有效算力。做生成架构选型时，先由业务确定交付粒度和时限，再沿执行路径计算实际前向、可见对数和状态驻留，才能判断该缩小网格、减少评估、降低可见性，还是改变存储与调度。

## 参考与引用

1. []{#ref-1} Ho, Jain, Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/html/2006.11239). NeurIPS 2020.
2. []{#ref-2} Song et al. [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/html/2011.13456). ICLR 2021.
3. []{#ref-3} Song, Meng, Ermon. [Denoising Diffusion Implicit Models](https://arxiv.org/html/2010.02502). ICLR 2021.
4. []{#ref-4} Rombach et al. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/html/2112.10752). CVPR 2022.
5. []{#ref-5} Ho, Salimans. [Classifier-Free Diffusion Guidance](https://arxiv.org/html/2207.12598). 2022.
6. []{#ref-6} Hugging Face. [Stable Diffusion Text-to-Image Pipeline, Diffusers v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py).
7. []{#ref-7} Dosovitskiy et al. [An Image Is Worth 16×16 Words](https://arxiv.org/html/2010.11929). ICLR 2021.
8. []{#ref-8} Peebles, Xie. [Scalable Diffusion Models with Transformers](https://arxiv.org/html/2212.09748). ICCV 2023.
9. []{#ref-9} Peebles, Xie. [DiT Official Implementation](https://github.com/facebookresearch/DiT/blob/main/models.py).
10. []{#ref-10} Esser et al. [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/html/2403.03206#S4). ICML 2024.
11. []{#ref-11} Hugging Face. [FLUX Transformer, Diffusers v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/transformer_flux.py).
12. []{#ref-12} Fei et al. [Scaling Diffusion Transformers to 16 Billion Parameters](https://arxiv.org/html/2407.11633). 2024.
13. []{#ref-13} Lipman et al. [Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747). ICLR 2023.
14. []{#ref-14} Liu, Gong, Liu. [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/html/2209.03003). ICLR 2023.
15. []{#ref-15} Holderrieth, Erives. [An Introduction to Flow Matching and Diffusion Models](https://arxiv.org/html/2506.02070). MIT 6.S184 讲义.
16. []{#ref-16} Song et al. [Consistency Models](https://arxiv.org/html/2303.01469). ICML 2023.
17. []{#ref-17} Yin et al. [One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/html/2311.18828). CVPR 2024.
18. []{#ref-18} Geng et al. [Mean Flows for One-step Generative Modeling](https://arxiv.org/html/2505.13447). 2025.
19. []{#ref-19} OpenAI. [Video Generation Models as World Simulators](https://openai.com/index/video-generation-models-as-world-simulators/). 2024.
20. []{#ref-20} Kong et al. [HunyuanVideo: A Systematic Framework for Large Video Generative Models](https://arxiv.org/html/2412.03603#S4). 2024.
21. []{#ref-21} Wan Team. [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/html/2503.20314#S4). 2025.
22. []{#ref-22} Wan Team. [Wan2.2 官方仓库](https://github.com/Wan-Video/Wan2.2) · [T2V 采样代码](https://github.com/Wan-Video/Wan2.2/blob/main/wan/text2video.py).
23. []{#ref-23} Ho et al. [Video Diffusion Models](https://arxiv.org/html/2204.03458#S3). NeurIPS 2022.
24. []{#ref-24} Wang et al. [MotionCtrl: A Unified and Flexible Motion Controller for Video Generation](https://arxiv.org/html/2312.03641). 2024.
25. []{#ref-25} Chen et al. [Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion](https://arxiv.org/html/2407.01392). NeurIPS 2024.
26. []{#ref-26} Yin et al. [From Slow Bidirectional to Fast Autoregressive Video Diffusion Models](https://arxiv.org/html/2412.07772#S4). CVPR 2025.
27. []{#ref-27} Huang et al. [Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion](https://arxiv.org/html/2506.08009). NeurIPS 2025.
28. []{#ref-28} Liu et al. [Rolling Forcing: Autoregressive Long Video Diffusion in Real Time](https://arxiv.org/html/2509.25161). ICLR 2026.
29. []{#ref-29} Zhu et al. [Causal Forcing: Autoregressive Diffusion Distillation Done Right for High-Quality Real-Time Interactive Video Generation](https://arxiv.org/abs/2602.02214). ICML 2026.
30. []{#ref-30} Liu et al. [Few-Step Streaming Video Generation via Condition Shifting](https://arxiv.org/html/2611.14033). 2026 预印本.
31. []{#ref-31} Lightricks. [LTX-2: Efficient Joint Audio-Visual Foundation Model](https://arxiv.org/html/2601.03233) · [LTX-2 官方实现](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md).
32. []{#ref-32} Lightricks. [LTX-2.3 模型卡](https://huggingface.co/Lightricks/LTX-2.3).
33. []{#ref-33} Austin et al. [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/html/2107.03006). NeurIPS 2021.
34. []{#ref-34} Chang et al. [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/html/2202.04200). CVPR 2022.
35. []{#ref-35} Sahoo et al. [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/html/2406.07524). NeurIPS 2024.
36. []{#ref-36} Nie et al. [Large Language Diffusion Models](https://arxiv.org/html/2502.09992). 2025.
37. []{#ref-37} Bie et al. [LLaDA2.1: Speeding Up Text Diffusion via Token Editing](https://arxiv.org/html/2602.08676v3). 2026.
38. []{#ref-38} Arriola et al. [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/html/2503.09573). ICLR 2025.
39. []{#ref-39} Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/html/2205.14135). NeurIPS 2022.
40. []{#ref-40} NVIDIA. [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline).
41. []{#ref-41} PyTorch. [CUDA memory statistics, v2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/memory.py).
