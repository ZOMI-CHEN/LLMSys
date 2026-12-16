<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.8 扩散模型与生成架构

从一张全是噪声的网格出发，生成模型要连续回答几个计算问题：下一步该改动哪些值，网格里保存的是像素还是潜变量，每个位置可以读取哪些其他位置。如果输出是一段视频，还要决定一帧生成时能看见多远的未来；如果输出是文本，状态就变成一串尚未填满的离散 Token。

沿 @fig-generation-roadmap 的主线从上往下读。DDPM 与 Score-based Model 先回答怎样从噪声生成数据。Latent Diffusion 接着把反复更新的对象移到压缩潜空间。ViT 从侧边接入 DiT，因为它提供了切分和处理 Patch 的方法。接下来，Flow Matching 改写的是训练目标和采样轨迹。图中两个绿色分支对应视频的时空建模与少步生成，底部另列离散扩散的技术方向。

这些选择可以组合。Stable Diffusion 可以在 VAE 潜空间使用 U-Net 与噪声预测，Wan2.1 可以在视频潜空间使用 DiT 与速度预测。压缩方式决定状态怎么表示，Backbone 决定信息怎么交换，预测目标和求解器决定当前状态怎样变成下一状态。

![扩散生成的技术路线。箭头表示章节的阅读顺序，ViT 从侧边接入 DiT，离散扩散在底部单列。](images/generation-roadmap.png){#fig-generation-roadmap .lightbox width=86%}

## 扩散模型基本原理

把一张照片逐渐淹没在噪声中很容易。反过来，即使知道加了多少噪声，也有许多张照片符合眼前的观察。扩散模型学习的是在这种不确定性下怎样迈出恢复图像的一步。

### 一张图片怎样消失，又怎样形成

从 @fig-ddpm-progressive 中随便选一行，例如第五行的青蛙。从左往右看，先出现成片的绿色和背景，后来才逐渐形成腿部轮廓。每行追踪一次独立的无条件生成，横向各列是模型在反向采样的不同时间点对干净图像给出的估计 $\hat x_0$。此时采样器手上还保有噪声等级为 $t$ 的状态 $x_t$，它根据模型输出计算下一状态，再继续采样。图里逐渐清晰的是对终点的估计，正因为状态还在反复变化，模型才来得及修正早先模糊的轮廓。

![DDPM 在 CIFAR-10 上的实际渐进生成。各行是独立样本，横向为反向采样过程中记录的干净图像估计。Ho、Jain 与 Abbeel，NeurIPS 2020，arXiv v2 图 6 原图 [[1]](#ref-1)。](images/ddpm-paper-fig6.jpg){#fig-ddpm-progressive width=82% .lightbox}

原图出自 [DDPM §4.3，图 6](https://arxiv.org/html/2006.11239v2#S4.F6)。

DDPM [[1]](#ref-1) 从人为构造的破坏过程学习怎样恢复结构。把一张真实图像逐渐混入高斯噪声，先还能看出轮廓，噪声足够大时就难以看出是哪张图。训练时程序同时知道干净图像和抽到的噪声，因此能够给一张带噪图像制作监督。在采样时，固定一个噪声等级下会有许多张图像产生相似的带噪状态，模型用训练中学到的结构估计反向转移。

沿 @fig-ddpm-chain 上排蓝箭头从左向右走，状态越来越接近标准高斯。训练时可以走蓝色虚线，直接构造任意一级的输入。图中同一对节点之间有两条回程路径。橙色虚线能用原图计算条件后验，绿色实线只能用当前状态和学习到的参数。两条路径之间的差距给出了训练信号。

![DDPM 的加噪链、边缘采样与反向一步。下方虚线额外依赖干净样本 [[1]](#ref-1)。](images/ddpm-chain.png){#fig-ddpm-chain .lightbox}

### 训练样本、监督目标和反向一步

训练和采样共享一个估计噪声的网络。训练端从样本分布抽一张干净图像，从时间步表抽一个 $t$，再抽一份高斯噪声。将图像和噪声按该时刻的系数混合，模型读取混合结果，程序把事先记录的那份噪声用作监督。生成端只有当前的带噪状态与时间步，需要先用模型估计噪声，再由采样器写回下一状态。这个差异对应原论文的 [算法 1 和算法 2](https://arxiv.org/html/2006.11239v2#S3.SS2)。

用 $x_0$ 表示干净图像，$x_t$ 是等级 $t$ 的带噪图像，$t$ 越大噪声越强。第 $t$ 步用 $\beta_t$ 控制注入噪声的方差。记 $\alpha_t=1-\beta_t$、$\bar\alpha_t=\prod_{j=1}^t\alpha_j$。一次加噪和从干净图像直接加噪的分布分别为

$$
\begin{aligned}
q(x_t\mid x_{t-1}) &= \mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I),\\
q(x_t\mid x_0) &= \mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).
\end{aligned}
$$ {#eq-ddpm-forward}

@eq-ddpm-forward 的第二行来自独立高斯噪声的方差相加。若上一步累积噪声方差是 $1-\bar\alpha_{t-1}$，新方差就是 $\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t$。沿链的信号系数同时乘成 $\sqrt{\bar\alpha_t}$。因此程序可跳过中间加噪步，直接生成训练输入

$$
x_t=a_tx_0+b_t\epsilon,\qquad
a_t=\sqrt{\bar\alpha_t},\quad b_t=\sqrt{1-\bar\alpha_t},\quad
\epsilon\sim\mathcal N(0,I).
$$

以图像中的一个归一化分量为例，取 $x_0=0.6,\epsilon=-0.8$ 和 $(a_t,b_t)=(0.8,0.6)$。两个分支分别是 $0.48$ 和 $-0.48$，所以模型输入 $x_t=0$。如果模型输出 $\hat\epsilon=-0.7$，这个分量的平方误差是 $0.01$，换算出的干净值 $\hat x_0=(x_t-b_t\hat\epsilon)/a_t=0.525$。噪声预测和直接预测干净图像由这个变换相连，训练时直接回归哪一个变量会改变不同噪声等级上的误差权重。噪声调度决定信噪比 $a_t^2/b_t^2$。选择整条 $\beta_t$ 序列，既要让终点残余信号足够小，以标准高斯近似初始采样，也要给中间等级留出足够的可恢复结构。DDPM 的经典配置让单步方差从小到大线性变化，累积信号系数则由连乘得到。训练一次随机选一个 $t$，是对所有噪声等级训练目标的抽样估计。

采样还需要回答“从现在的 $x_t$ 往前一级，应该得到怎样的 $x_{t-1}$”。训练时知道 $x_0$，因此可以先构造一个理想的反向一步作为目标。$q(x_{t-1}\mid x_0)$ 描述前一级可能在什么范围，$q(x_t\mid x_{t-1})$ 衡量这些候选生成当前观察值的可能性。把两项乘起来并归一化，两个高斯因子精度相加，得到后验方差和均值

$$
\begin{aligned}
\tilde\beta_t &= \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,\\
\tilde\mu_t(x_t,x_0)&=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{b_t}\epsilon\right).
\end{aligned}
$$ {#eq-ddpm-posterior}

将 @eq-ddpm-posterior 用于采样时，网络构造的反向分布 $p_\theta(x_{t-1}\mid x_t)$ 用预测 $\epsilon_\theta$ 替代均值式中的真实噪声。当 $t>1$ 且模型方差固定为 $\sigma_t^2 I$，真后验和预测高斯之间的 KL 中，依赖预测均值的部分是 $\|\tilde\mu_t-\mu_\theta\|^2/(2\sigma_t^2)$。代入两条均值表达，误差正比于噪声预测的平方误差，系数是 $\beta_t^2/[2\sigma_t^2\alpha_t(1-\bar\alpha_t)]$。首步的真实后验退化为已知数据点，在变分界中单独处理重建似然。DDPM 的简化目标去掉这项时刻权重，得到

$$
\mathcal L_\epsilon=\mathbb E_{x_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(x_t,t)\|^2\right].
$$

再看数值例子。若 $\bar\alpha_{t-1}=0.8$、$\alpha_t=0.8$，就有 $\bar\alpha_t=0.64$ 和 $\beta_t=0.2$。同一个输入 $x_t=0$，用预测噪声 $-0.7$ 得到反向均值约 $0.261$。采样器在这个均值上加一次由方差控制的随机扰动，形成 $x_{t-1}$；最后一步可以取均值。中间每步得到的 $\hat x_0$ 是对最终图像的当前估计，实际传给下一轮的是噪声等级降低后的 $x_{t-1}$。这正是可以直接构造训练输入、却需要重复执行推理的原因。

把上例的 $\hat x_0=0.525$ 和采样均值 $0.261$ 放在一起看。前者回答“最终图像的这个分量可能是多少”，对应 @fig-ddpm-progressive 每格显示的内容；后者是只走到相邻噪声等级后，$x_{t-1}$ 的条件均值。下一次网络评估从 $x_{t-1}$ 继续。这样即使当前对终点的估计还很粗糙，也可以在更低噪声下再估一次。

下面用一个标量复算这个差别。代码里的 `z` 是反向一步新抽取的标准高斯变量，与构造训练样本的噪声独立。取零可单看均值。

```python
from math import sqrt

def reverse_step(xt, eps_hat, alpha, prev_bar, z):
    beta = 1 - alpha
    noise_var = 1 - prev_bar * alpha
    clean = (xt - sqrt(noise_var) * eps_hat) / sqrt(prev_bar * alpha)
    mean = (xt - beta * eps_hat / sqrt(noise_var)) / sqrt(alpha)
    variance = beta * (1 - prev_bar) / noise_var
    return clean, mean + sqrt(variance) * z

print(reverse_step(0, -0.7, 0.8, 0.8, 0))  # 约 (0.525, 0.260875)
```

最后一次更新取 $\bar\alpha_0=1$，方差自然归零。回到图像张量，批内样本可以抽到不同的 $t$。若图像按 $[B,C,H,W]$ 存放，应把查表得到的 $B$ 个系数重排为 $[B,1,1,1]$。直接相乘会按末维对齐，当图像宽度恰好等于批大小时，程序甚至可能悄悄把时间系数施加到各列。

### 改变采样路径

扩散的反向更新也可以改用不同的数值路径。DDIM [[2]](#ref-2) 仍可使用噪声预测网络。得到 $\hat x_0=(x_t-b_t\hat\epsilon)/a_t$ 后，可选定靠近数据端的时刻 $s<t$，用 $\hat x_0$ 和预测噪声重新构造那个等级的状态。

$$
x_s=a_s\hat x_0+
\sqrt{b_s^2-\sigma_{t\to s}^2}\,\hat\epsilon+
\sigma_{t\to s}\xi,\qquad \xi\sim\mathcal N(0,I).
$$

如果 $\sigma_{t\to s}=0$，给定初始噪声后的 DDIM 更新是确定的。DDPM 的原始采样器按相邻等级更新，DDIM 可以选更稀疏的时间子序列。跨得更远可减少调用，但中间缺少重新估计噪声的机会，误差也可能放大。训练噪声等级数、实际采样 Step 和网络评估次数由此成为不同的量。

DDIM 常取 $\sigma_{t\to s}=\eta(b_s/b_t)\sqrt{1-\bar\alpha_t/\bar\alpha_s}$。把 $s=t-1$ 和 $\eta=1$ 代进去，平方后正好得到 @eq-ddpm-posterior 的 $\tilde\beta_t$。取 $\eta=0$ 并跳到 $s=0$ 时，噪声项和方向项同时消失，更新直接返回 $\hat x_0$。这也解释了为什么直接跳到终点可能代价很大。高噪声下的条件均值会把几种可能的轮廓平均在一起。

连续时间下，用 Score 描述概率密度在当前位置的变化方向。固定 $x_0$ 时，高斯核的对数梯度为 $-\epsilon/b_t$。对 $q_t(x_t)=\int q(x_t\mid x_0)q(x_0)\,dx_0$ 求导，再除以 $q_t(x_t)$，积分权重归一化为 $q(x_0\mid x_t)$，所以

$$
\nabla_{x_t}\log q_t(x_t)=-\frac{\mathbb E[\epsilon\mid x_t]}{b_t}.
$$ {#eq-noise-score}

平方损失下的最优噪声预测正是此处的条件平均。令 $p_t$ 表示同一扩散在连续时间的边缘密度，$s_t=\nabla_x\log p_t$。设正向漂移为 $f(x,t)$，扩散系数为 $g(t)$，正向过程写成 $\mathrm dx=f(x,t)\mathrm dt+g(t)\mathrm dW_t$。反向 SDE [[3]](#ref-3) 沿递减时间使用漂移 $f-g^2\nabla_x\log p_t$，并保留随机增量。Fokker–Planck 中的扩散项也可写成 $-\nabla\cdot(-\tfrac12 g^2 p_t\nabla\log p_t)$，与原漂移合并后得到 probability-flow ODE 的速度 $f-\tfrac12g^2\nabla_x\log p_t$。在精确 Score 和相同起点边缘等条件下，两者有相同的单时刻边缘分布。在 @fig-score-sde-paper 右半部，红色轨迹保留随机扰动，浅色轨迹按 probability-flow ODE 确定性地移动。左侧和右侧各画出了边缘密度，比较的是群体在同一时刻的分布；单条 ODE 轨迹无需追随某条 SDE 轨迹。EDM [[4]](#ref-4) 进一步把噪声调度、预处理、损失权重和采样器作为可以分别试验的选择。

![正向 SDE 将数据分布扰动到先验，反向 SDE 与 probability-flow ODE 从先验生成样本。Song 等，ICLR 2021，arXiv v2 图 2 原图 [[3]](#ref-3)。](images/score-sde-paper-fig2.png){#fig-score-sde-paper .lightbox}

图源见 [Score SDE 图 2](https://arxiv.org/html/2011.13456v2#S3.F2)。

## 潜空间扩散与图像生成

如果每次更新都在原始像素上执行，去噪器需要反复处理完整图像。Latent Diffusion [[5]](#ref-5) 在图像与去噪器之间放入编解码器，把生成器反复更新的状态换成更小的图像表示。

### 一张 512 × 512 图像的三条入口

以经典 Stable Diffusion 的形状为例。$512\times512$ RGB 图像有 786,432 个标量，VAE 将它编码成 $64\times64\times4$ 的潜变量，共 16,384 个标量，为原来的 $1/48$。这两个网格的数据排列分别记作

$$
x\in\mathbb R^{512\times512\times3},\qquad z\in\mathbb R^{64\times64\times4}.
$$

模型代码常用通道在前的 $[B,4,64,64]$。编码器估计潜空间后验的均值与方差，常写作 $q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x)))$。可用 $z=\mu_\phi(x)+\sigma_\phi(x)\odot\eta$、$\eta\sim\mathcal N(0,I)$ 抽取潜变量，再由解码器恢复图像。VAE 的重建目标使潜变量保存可还原的结构，KL 正则约束潜空间分布。这里编码器的随机性和稍后扩散调度加入的噪声对应两个操作。每个潜空间向量编码一片邻域里的结构，解码器通过学习恢复像素。压缩过强时细粒度纹理可能已经在编码中丢失，增加采样轮次只能让模型重新估计它们。表示自编码器 [[6]](#ref-6) 则探索用预训练视觉编码器保留更丰富的特征，同时学习能从这些特征恢复像素的解码器。$1/48$ 是状态元素数之比，去噪网络的宽度、尺度和层数还要另外计算。

沿 @fig-stable-path 底部三条路径读。训练时，编码器从真实图片得到 $z_0$，程序选一个时刻加噪，用记录的噪声监督去噪器。图生图也编码输入图片，但加噪等级决定保留多少原图结构。纯文生图时只有文本和噪声种子，程序直接在目标潜网格上抽取 $z_T$。三条入口都对齐到同一种潜张量形状。交给采样器的预测与潜变量同形，Scheduler 用它写回下一状态。到达末端后，VAE 解码器 一次恢复出 $512\times512$ RGB；训练去噪器时损失可直接在潜空间计算。

![同一个 Stable Diffusion 去噪器的三种入口，以及纯文生图的完整采样、条件注入和解码路径。训练损失从噪声预测处分出。](images/stable-diffusion-path.png){#fig-stable-path}

### U-Net 怎样结合粗结构、细节和文本

U-Net 的下采样路径先在 $64\times64$ 做局部计算，再压到 $32\times32$、$16\times16$ 等较粗网格。粗层的一个位置能够汇集更广的图像区域，适合协调物体布局。上采样路径回到较高分辨率时，把早先在相同尺度保存的特征拼回来，保住边界和局部信息。ResBlock 在每个尺度内改变特征而保留残差，并可以接收时间嵌入。@fig-latent-path 从底部的 $z_t$ 往上读。左侧蓝线跨过瓶颈，在右侧两个拼接点接入上采样流。顶部输出预测噪声，交给 @fig-stable-path 里的 Scheduler。

![一次潜空间 U-Net 前向。由下至上经过下采样、瓶颈、上采样，同尺度的特征在蓝线终点拼接。依据 LDM 的 Backbone 结构绘制。](images/latent-path.png){#fig-latent-path width=80%}

把某尺度的空间特征展平为 $X\in\mathbb R^{M\times d_x}$，$M$ 是该层网格位置数。文本编码器将提示词编码成 $C\in\mathbb R^{L_c\times d_c}$。以“红杯子放在蓝桌子上”为例，一处正在形成杯沿的空间位置用自身行向量投影出的 $Q$ 查询文本，从文本投影的 $K,V$ 取得语义线索。Cross Attention 计算 $\mathrm{softmax}(QK^\top/\sqrt{d_h})V$，输出仍有 $M$ 个位置，写回图像特征。@fig-ldm-compvis 中右侧条件编码器向中间多个尺度送入条件。这也解释了为什么同一份文本可以用于不同分辨率的特征。

![像素空间、潜空间和多尺度条件注入。Rombach 等，CVPR 2022，arXiv v2 图 3，从论文矢量原图裁切白边并导出 [[5]](#ref-5)。](images/ldm-compvis-architecture.png){#fig-ldm-compvis .lightbox}

图源见 [Latent Diffusion 论文图 3](https://arxiv.org/html/2112.10752v2#S3.F3) 和 [CompVis 官方项目中的同图](https://github.com/CompVis/latent-diffusion/blob/main/assets/modelfigure.png)。

对于第 $\ell$ 个交叉注意力层，$K_\ell=CW_\ell^K$ 和 $V_\ell=CW_\ell^V$ 只依赖文本与该层投影。如果提示词、投影权重和条件处理不变，可以跨去噪轮次复用。各层权重不同，缓存要逐层保存。相反，$Q_\ell=X_\ell(z_t,t)W_\ell^Q$ 每轮都随图像状态变化，连带评分和加权和也要重算。把提示词从“蓝桌子”改成“木桌子”，旧的文本缓存就失效了。

Classifier-Free Guidance [[7]](#ref-7) 再让同一个去噪器针对同一个 $z_t$ 各跑一个带文本、一个空条件的预测。训练时偶尔丢弃文本以学到空条件分支。采样时把两个预测相减，得到当前状态下文本条件引入的校正量，再调节这项校正的大小

$$
\hat\epsilon=\epsilon_{\mathrm{uncond}}
+w(\epsilon_{\mathrm{cond}}-\epsilon_{\mathrm{uncond}}).
$$

$w=1$ 使用带条件预测。若论文把条件预测再加上 $w_{\rm paper}$ 倍的差值，则这里 $w=1+w_{\rm paper}$。增大 $w$ 会放大文本方向，同时可能过度强化某些纹理和颜色。Diffusers 的实现 [[8]](#ref-8) 常把两份相同的潜变量沿批维拼起来，前向后再将两份结果拆开。在网络层看来仍有两路不同的条件输入。下一节把 U-Net 换成 Transformer，首先要解决的是把同一个 $64\times64$ 潜网格送进序列计算。

## 从 ViT 到 Diffusion Transformer

潜空间缩小了网格，却还没有规定两个远处的区域怎样交换信息。把网格切成 Patch 以后，注意力层可以直接连接任意两块。要让这样的网络承担去噪，还得保留每一块的输出，并把时间和生成条件送到各层。

### Vision Transformer（ViT）

Transformer 每次读取一行向量。图像的像素相邻关系原本在二维网格里，因此第一步要明确哪些像素属于同一行、这些行按什么顺序排。ViT [[9]](#ref-9) 把多个像素组织成一个小块来提供这一接口。

取单张 $224\times224\times3$ RGB 图像，用不重叠的 $16\times16$ Patch。高度和宽度都分成 14 份，因此有 196 块。取左上角 Patch 时，把它的 256 个像素各自的 3 个通道按固定顺序排成 768 个数。对每个 Patch 都使用同一个权重 $W_{\rm patch}\in\mathbb R^{768\times768}$。乘完得到的一行是对应局部区域的 768 维向量，称为一个视觉 Token。本例输入展平宽度恰好等于隐藏宽度，换成其他模型，两者可以不同。

$$
[224,224,3]\longrightarrow [196,16,16,3]
\longrightarrow [196,768]_{\rm flat}
\xrightarrow{\;\cdot W_{\rm patch}\;}[196,768]_{\rm embed}.
$$ {#eq-vit-patch}

一般地，在两个空间轴上可整除时，$N=(H/p)(W/p)$。不能整除的边界由实现裁切、填充或预先调整分辨率。步长等于核大小的卷积可以完成等价的 Patch 投影。把 196 行送进 Encoder 前，再加入一个可学习的 CLS Token，形成 $[197,768]$。位置嵌入告诉 Encoder 哪一行原来在哪个网格位置，例如同一行最右 Patch 和下一行最左 Patch 虽然在展平后相邻，在原图上却可能相隔很远。Self Attention 让某块里的局部特征可读取其他 Patch 的特征。最终分类头只读更新过的 CLS 行。

读 @fig-vit-paper 的左半，从底部的建筑照片找编号为 1 的 Patch。它先被展平，同其他 Patch 共用一个线性投影，再加上位置 1 的嵌入。编号为 0 的位置来自独立的可学习分类向量，左下角的星号标出了它。进入右半的 Encoder 后，Self Attention 让位置 0 聚合其他图像位置的信息。顶端的分类头只取更新后的第 0 行。原图画了 9 个 Patch 来说明顺序，本节的 $224\times224$ 算例按同样规则得到 196 个 Patch、197 行输入。

![ViT 的图像切分、Patch 投影与分类读出，右侧为 Encoder 层。Dosovitskiy 等，ICLR 2021，arXiv v2 图 1 原图 [[9]](#ref-9)。](images/vit-paper-fig1.png){#fig-vit-paper .lightbox}

图源见 [ViT 图 1 与 §3.1](https://arxiv.org/html/2010.11929v2#S3.F1)。

以 $224\times224$ 的 RGB 图像为例，边长 16 的 Patch 有 768 个分量，一张图得到 196 行。即便嵌入宽度恰好也等于 768，线性投影依然会混合颜色和空间信息。形状相同并不意味着投影可以省去。

### Diffusion Transformer（DiT）

回到上节 $[1,4,64,64]$ 的带噪潜变量。原来的 U-Net 与 DiT [[10]](#ref-10) 都要给采样器提供同一网格上的预测，因此替换 Backbone 后，整个扩散目标和采样接口仍可以沿用。Transformer 能替换 U-Net 的原因是：Patch 化后每个空间区域已经有独立的状态行，Self Attention 在一次更新里就能用其他区域的状态；顶部再把每一行恢复成原位置的局部预测。

这里设 $p=2$。每个 Patch 有 $2\times2\times4=16$ 个分量，网格共有 $32\times32=1024$ 个位置。用 DiT 的 Patch 权重把每行从 16 映射到 $d$，加上二维位置嵌入。时间和条件控制这些行如何更新。最后预测头对每一行输出 16 个数，再按照原 Patch 顺序摆回网格。原始 DiT 的实现 [[11]](#ref-11) 中存在同时预测方差的配置；这里追踪的是只预测与输入同形目标的路径。

$$
[1,4,64,64]\longrightarrow[1,1024,16]\longrightarrow[1,1024,d]
\xrightarrow{\text{Transformer}}[1,1024,d]
\longrightarrow[1,1024,16]\longrightarrow[1,4,64,64].
$$

现在把 @fig-dit-paper 左半与 ViT 原图并排思考。DiT 底部接收的是带噪潜张量，时间步 $t$ 和类别 $y$ 走独立的 Embed 分支，全部视觉 Patch 逐层通过 DiT Blocks。顶部的 Linear and Reshape 为每个 Patch 生成预测，再恢复到潜网格。原图使用 $32\times32\times4$ 的输入潜张量，且同时画出噪声和方差相关的两个预测头。本节的 $64\times64$ 示例沿同一条路径，只取同形的噪声预测来追踪形状。ViT 的分类头最终只消费一行，DiT 的采样器则需要所有位置的结果才能更新整张网格。原版 DiT 使用二维 sin-cos 位置嵌入保留 Patch 的行列坐标。

![DiT Backbone 与采用 AdaLN-Zero 的 DiT Block。Peebles 与 Xie，ICCV 2023，截自 arXiv v2 图 3 左侧两个面板 [[10]](#ref-10)。](images/dit-paper-fig3-adaln.png){#fig-dit-paper .lightbox width=88%}

图源及许可见 [DiT 图 3 完整原图](https://arxiv.org/html/2212.09748v2#S1.F3) 与 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

同一 Backbone 可以换不同 Patch 切分。对照 @fig-dit-patches ，同一个潜网格如果每维用两倍宽的 Patch，位置数约变为四分之一。图中顶部的 DiT Block 接收展平后的整列 Token。只要宽度不变，序列缩短到四分之一，逐位置投影就只剩四分之一，全局评分的配对数只剩十六分之一。

![固定潜空间尺寸和 DiT-XL Backbone 时，Patch 大小改变序列长度和一次前向的计算量。Peebles 与 Xie，arXiv v2 图 4，原图转 PNG [[10]](#ref-10)。](images/dit-paper-fig4.png){#fig-dit-patches .lightbox width=72%}

图源与许可见 [DiT 图 4](https://arxiv.org/html/2212.09748v2#S3.F4) 和 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

### 条件调制与 AdaLN-Zero

同一条视觉序列在高噪声时须优先形成粗结构，在低噪声时主要微调细节。沿 @fig-dit-paper 右半从 Input Tokens 往上读。底部的 Conditioning 经 MLP 分成两组参数。第一组 $\gamma_1,\beta_1$ 在 LayerNorm 之后缩放、平移特征，再交给 Self Attention；$\alpha_1$ 则乘在 Attention 的输出上。左侧旁路把输入直接送到第一个加法节点。上半部对前馈网络重复同一机制，使用独立的 $\gamma_2,\beta_2,\alpha_2$。下文用 $s,b,g$ 分别表示图中的缩放、平移和残差门。

LayerNorm 将每个 Token 的特征归一化。普通的可学习仿射参数在推理时对不同条件共享；AdaLN 的平移与缩放由 $c$ 生成。若某一通道归一化后的值为 $0.5$，当前缩放增量为 $0.2$、平移为 $-0.1$，进入 Attention 的是 $1.2\times0.5-0.1=0.5$。另一个通道可得到完全不同的变化。Gate 位于 Attention 之后，决定这一路的结果有多少写回原输入。用逐通道乘法 $\odot$ 表示

$$
\begin{aligned}
\operatorname{AdaLN}(X,c)&=(1+s(c))\odot\operatorname{LN}(X)+b(c),\\
X'&=X+g(c)\odot\operatorname{Attn}(\operatorname{AdaLN}(X,c)).
\end{aligned}
$$

FFN 子层接收 $X'$，再用另一组缩放、平移和残差门。AdaLN-Zero 将产生这六组向量的最后线性层初始化为零，所以两个残差增量初始为零，整个 Block 从恒等映射开始训练。模型训练后，变动的时间条件会改变两路增量，原输入仍可沿残差传播。

### MMDiT 与多流生成架构

把类别或文本摘要压进一个向量时，调制器能改变全局计算方式，但每个视觉位置缺少直接查询具体词语的接口。LDM 的 Cross Attention 补上了这个接口：视觉查询文本键值，更新写回视觉序列，预先编码好的文本继续作为条件。Stable Diffusion 3 的 MMDiT [[12]](#ref-12) 让两个序列都能读对方的状态，使当前图像特征也能反馈到下一层的文本表示。

跟踪 @fig-mmdit-joint 中两条分别投影的序列。让视觉端采用上一例的 1024 行，文本端假设有 77 行。两边用各自的参数生成 Q、K、V，先把视觉和文本的 Q 排成 1101 行，再对 K、V 做同样的拼接。联合 Attention 有 1101 个查询位置。第 5 个视觉查询可以读到 77 个文本位置；第 3 个文本查询也可以读到 1024 个图像位置。输出按原顺序切回 1024 行和 77 行，再用各自的输出投影、残差门和 FFN 写回。下一层拿到的文本向量因此也包含上一层读取过的视觉信息。注意这一过程更新的是内部条件表示，模型仍只用最终视觉头预测潜变量。

![MMDiT 的双路投影与联合 Attention。输入分别产生 Q、K、V，联合评分后按模态拆回输出。依据 MMDiT 图 2(b) 绘制。](images/mmdit-joint.png){#fig-mmdit-joint width=65%}

把这次交互写成分块矩阵，左上角是图像内部的 $1024^2$ 对，右下角是文本内部的 $77^2$ 对。其余两个矩形各有 $1024\times77=78\,848$ 对。联合注意力对每一行的全部键做一次 Softmax。即使保留全部四块，分开归一化再相加也会改变两种模态竞争权重的方式。

![从全局调制、单向文本条件到双向联合注意力。网格的行表示查询，列表示可读键；不同颜色区分视觉和文本序列。](images/conditioning-visibility.png){#fig-conditioning-visibility}

在 @fig-conditioning-visibility 中先找视觉行到文本列的区域，再找文本行到视觉列的区域。Cross Attention 只有前一个跨模态方向，Joint Attention 两个方向都执行。对应结构见 [Stable Diffusion 3，图 2(b)](https://arxiv.org/html/2403.03206v1#S4.F2.sf2)。FLUX 的公开实现 [[13]](#ref-13) 先用双流 Block 保留模态专用的投影与更新方式，同时让两路交流；之后用拼接序列进入单流 Block，在共享子层中继续融合。判断“双流”要看权重和写回哪些行，判断“联合”要看 Attention 能读取哪些行。

在下面的实验里把 Patch 边长从 2 调到 4。图像行数从 1024 降到 256，联合评分从 $1101^2$ 降到 $333^2$。橙色矩形的绝对面积对应的配对数也变小了，所占比例却上升了。切换到 Cross Attention，右侧只显示额外的条件读取，图像内部仍需单独计算。

<iframe src="images/mechanisms.html?patch" title="Patch、条件与评分矩阵" width="100%" height="640" style="display:block;border:0" onload="const f=this,b=f.contentDocument.body; new ResizeObserver(()=>f.height=Math.ceil(b.getBoundingClientRect().height)+4).observe(b)"></iframe>

### 专家按位置选，还是按噪声等级选

DiT-MoE [[14]](#ref-14) 可以在 FFN 位置按 Token 选专家。同一轮里的两个视觉位置可交给不同的 FFN。Wan2.2 的高、低噪声 Backbone 采取另一种粒度，根据当前去噪时刻在模型之间切换。前者改变一轮内部怎样分派张量，后者改变这一轮执行哪套 Backbone。

假设一个稀疏层有 $E$ 个等宽路由专家，每个专家有 $P_e$ 个参数，每个位置选 $k$ 个，另有 $P_s$ 个始终激活的共享参数。存下这一层要容纳 $P_s+EP_e$ 个参数，单个位置用到 $P_s+kP_e$ 个。1024 个位置做 Top-2 路由会发出 2048 份任务，分给 8 个专家时平均每个 256 份。如果最忙的专家收到 512 份，等速并行且不能转移任务时，这一阶段的完成时间可达均分时的两倍。整批仍有可能读遍所有专家权重。

Wan2.2 A14B [[45]](#ref-45) 则约有 27B 总参数，每一步激活约 14B。按 BF16 粗算，双专家一起驻留约需 54 GB 权重空间，单个活动专家约占 28 GB。若只放当前专家，交接时就要等另一套权重就绪。假设需要搬入 28 GB，单向有效带宽 56 GB/s，完全不能重叠时多出约 0.5 秒。并发请求处在不同噪声等级时，能否按专家分组又会影响实际切换次数。

## 流匹配与生成加速

即使每次前向都足够便宜，几十次有依赖的更新仍会拉长等待时间。要分析哪里可以少走一步，先把网络学到的局部方向和采样器实际跨过的区间分开。

### 从噪声预测到速度场

想象一团平面上的点，要把它们移动到环形区域。速度场回答的是：一个点此时经过这里，应当朝哪里走，多快？@fig-flow-transport 上部直接给点指定终点，再画出三个时刻的位置。实际训练时，端点样本提供监督；采样时程序只抽初始点，每走一步都要用新位置查询速度。

![二维点群的端点插值及两条条件路径交汇的示意。](images/flow-transport.png){#fig-flow-transport}

图的下部有两对等权端点，从 $(-1,0)$ 到 $(1,0)$，以及从 $(0,-1)$ 到 $(0,1)$。两条直线在 $t=1/2$ 都经过原点。这时同一个输入对应 $(2,0)$ 和 $(0,2)$ 两份监督，均方误差下应预测 $(1,1)$。周围位置的条件权重会变，沿平均速度积分出来的轨迹也可以弯曲。

![噪声、Score 与速度预测的对象。三个面板分别展示构造训练输入、局部密度梯度与状态切线。](images/flow-targets.png){#fig-flow-targets}

看 @fig-flow-targets ，噪声预测量对应混合式中的 $\epsilon$。Score 是对当前状态坐标求导的 $\nabla_x\log p_t(x)$。若 $x_t=a_t x_0+b_t\epsilon$，最优噪声回归与 Score 满足 $s_t(x)=-\mathbb E[\epsilon\mid x_t=x]/b_t$。要用 Score 生成，还须结合反向 SDE 或 probability-flow ODE 的漂移。一般可微插值的条件速度是 $\dot a_t x_0+\dot b_t\epsilon$。常见扩散参数化 $v_t=a_t\epsilon-b_t x_0$ 在 $a_t^2+b_t^2=1$ 时给出 $x_0=a_t x_t-b_t v_t$、$\epsilon=b_t x_t+a_t v_t$。它用于在两种预测量间转换，沿路径的导数还取决于时间调度。

写成 $a_t=\cos\theta(t), b_t=\sin\theta(t)$，直接求导便有 $\dot x_t=\dot\theta(t)v_t$。同一个 $v_t$ 在两种时钟下可以对应不同的速度。固定 $x_t$ 时还可得 $\delta\hat\epsilon=-(a_t/b_t)\delta\hat x_0$。所以在 $a_t,b_t>0$ 时，等权的噪声平方损失相当于用信噪比加权的干净样本平方损失。预测量能互相换算，训练时强调的噪声区间却会随损失改变。

### 条件路径与边缘速度场

令 $t=0$ 为噪声、$t=1$ 为数据。Flow Matching [[15]](#ref-15) 的一种简单构造是抽取噪声 $\epsilon$ 和数据 $x$，再抽中间时刻。一对端点给出当前状态和目标速度。

$$
z_t=(1-t)\epsilon+tx,\qquad u_t=x-\epsilon,\qquad
\mathcal L_\mathrm{FM}=\mathbb E\|v_\theta(z_t,t,c)-u_t\|^2.
$$ {#eq-flow-training}

$c$ 是可选的条件。平方损失的最优回归为 $v^*(z,t,c)=\mathbb E[u_t\mid z_t=z,c]$。固定条件，设边缘密度为 $p_t$。沿路径对任意光滑紧支撑的测试函数 $\phi$ 求导，并把速度换成条件平均，有

$$
\frac{\mathrm d}{\mathrm dt}\mathbb E[\phi(z_t)]
=\mathbb E[\nabla\phi(z_t)\cdot u_t]
=\mathbb E[\nabla\phi(z_t)\cdot v^*(z_t,t)].
$$

将右侧写成积分并分部积分，得到 $\partial_t p_t=-\nabla\cdot(p_tv^*)$。在 ODE 适定等条件下，从初始分布积分 $\mathrm dz_t/\mathrm dt=v^*(z_t,t)$ 会得到目标边缘分布。Stochastic Interpolants [[16]](#ref-16) 还可在条件路径加入随机项。SiT [[17]](#ref-17) 用相同 Transformer 比较路径、预测目标和求解器。

### Rectified Flow 与数值积分

Rectified Flow [[18]](#ref-18) 用端点连线训练。Reflow 从噪声点出发，用已学的流积分到生成端点，再用这两点重新组成监督。这样的配对有机会减少局部速度冲突，使积分轨迹更直。DDIM 和它都可用确定性更新。DDIM 复用扩散模型的噪声预测来跨时刻，Reflow 则通过训练改变速度场。

把 @fig-flow-transport 的两条条件路径放回 @fig-flow-steps 的坐标轴。紫色虚线是两条训练路径，横向、纵向端点给出 $(2,0)$ 和 $(0,2)$ 两个监督。在 $t=1/2$ 的交点 $O=(0,0)$ 等权取平均，得到 $k_1=(1,1)$。这个计算只确定了交点的速度。为了把采样的计算接着做下去，图中指定教学速度场 $v(x,y)=(1,1+x)$，它在 $O$ 处恰好给出同一根箭头。

从 $t=1/2$ 到 $t=1$，取一次更新的步长 $h=1/2$。沿蓝线用起点的箭头走，Euler 到达试探点 $E$。Heun 从 $E$ 再查一次速度（橙色箭头），随后用两次速度的平均值从原点重走一步：

$$
\begin{aligned}
E &= O+h\,k_1=(0.5,0.5),\\
k_2 &= v(E)=(1,1.5),\\
H &= O+\tfrac{h}{2}(k_1+k_2)=(0.5,0.625).
\end{aligned}
$$

图中的绿色曲线给出这个教学场的解析轨迹。因为 $\mathrm dx/\mathrm dt=1$，有 $\mathrm dy/\mathrm dx=1+x$，所以 $y=x+x^2/2$。该场中的竖直速度沿时间线性增加，因此 Heun 的落点 $H$ 恰好等于解析终点。一般学习到的速度场仍存在离散误差。两种算法各更新一次状态，分别消耗一次和两次场评估（NFE）。若用 CFG 实现一次场评估，还要计算条件和空条件分支。MIT 讲义 [[19]](#ref-19) 给出这些更新的构造。DPM-Solver [[20]](#ref-20) 则利用扩散 ODE 的半线性结构，有些多步形式可以复用历史预测。

![同一坐标中的条件训练路径、Euler 试探点、Heun 落点和解析轨迹。两条条件直线确定交点处的平均速度，周围速度由图中的教学场指定。](images/flow-steps.png){#fig-flow-steps .lightbox}

把竖直速度改成 $1+x+\lambda x^2$，解析轨迹就多出 $\lambda x^3/3$。先保持一步，将二次项系数从 0 推到 3。此时解析终点是 0.75，Heun 算到 0.8125，已经不能精确到达。再比较两步 Euler 和一步 Heun，两者都用两次评估。这里的误差仅来自积分，实验没有训练网络，也没有用终点距离代替图像质量。

<iframe src="images/mechanisms.html?flow" title="Euler 与 Heun 的等评估次数对照" width="100%" height="640" style="display:block;border:0" onload="const f=this,b=f.contentDocument.body; new ResizeObserver(()=>f.height=Math.ceil(b.getBoundingClientRect().height)+4).observe(b)"></iframe>

看 @fig-sit-nfe 的横轴。同一 SiT-B 检查点下，少量评估时 ODE 的 FID 较低，增加评估次数后，图上有 SDE 采样器取得更低的 FID。比较求解器时，应同时记录评估次数和对应的输出质量。

![SiT-B 的 ODE 与 SDE 比较，横轴为 NFE，纵轴为 FID-10K。Ma 等，arXiv v2 图 5，论文原图 [[17]](#ref-17)。](images/sit-paper-fig5.png){#fig-sit-nfe width=68% .lightbox}

图源见 [SiT 图 5](https://arxiv.org/html/2401.08740v2#S3.F5) 与 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

### 用新目标学习少步与单步生成

Euler 和 Heun 都在采样时查询瞬时速度。若希望减少查询，可以改变学生学习的对象。Progressive Distillation [[21]](#ref-21) 先让教师连续采样两步，再反求一个使学生一步到达同一位置的训练目标。反复蒸馏可以继续减少采样步数。其余几种方法分别约束同轨端点、生成分布和区间位移。沿用 @fig-flow-steps 的轨迹 $y=x+x^2/2$，在起点 $O=(0,0)$ 与终点 $H=(1/2,5/8)$ 之间取中点时刻的状态 $M=(1/4,9/32)$。@fig-few-step 的上栏和下栏都用这三个点。中栏单独把终点高度化成一维概率分布，用它解释分布监督。

![少步生成的三个预测与监督对象。上栏的两次训练预测共享终点 H，中栏比较学生与目标在同一噪声等级下的 Score，下栏用一次平均速度预测推进 O 到 H。依据 Consistency Models、DMD2、MeanFlow 绘制。](images/few-step-objectives.png){#fig-few-step .lightbox}

**Consistency Models [[22]](#ref-22)** 学习从轨迹上的当前位置直接输出低噪声端点。看 @fig-few-step 上栏，在前文从噪声端向数据端递增的时钟 $\tau$ 下，$O$ 和 $M$ 分别位于 $\tau=1/2$ 与 $3/4$，两次预测的目标都是 $H$。实际做一致性蒸馏时，教师求解器构造较近的同轨点，在线网络从噪声较强的点预测，目标网络从下一点给出同一端点的参考预测，后者在该次梯度更新中固定。低噪声边界必须满足恒等映射，本例对应 $f_\theta(H,1)=H$，用来确定共同输出锚在哪儿。原论文也给出独立训练方法。推理只给模型起点及其时刻，本例一次调用 $f_\theta(O,1/2)$ 就直接预测 $H$；多步版本还可从当前端点估计重新加噪再细化。[Consistency Models §3–5](https://arxiv.org/html/2303.01469#S3)

**DMD 与 DMD2** 用一批样本形成的分布指导学生。看 @fig-few-step 中栏，两种 Score 在同一噪声等级、同一个查询值处计算。取一维教学例子，让学生和目标在加噪后的高度分布分别是 $\mathcal N(1/2,1)$ 与 $\mathcal N(5/8,1)$。对单位方差的高斯，$s(y)=\partial_y\log p(y)=\mu-y$。在 $y=1/2$，学生 Score 为 $0$，目标 Score 为 $1/8$。方向差为正，产生把学生输出往更高处推的训练信号。一般会在一批加噪学生样本上计算该差，并沿加噪和生成器路径传回参数；这里的 $1/8$ 是教学例子的 Score 差。

DMD [[23]](#ref-23) 以预训练目标扩散模型和随学生更新的 Score 模型给出分布匹配梯度，初版还用配对回归稳定训练。DMD2 [[24]](#ref-24) 去掉配对回归，相对于生成器更频繁地更新学生分布的 Score 估计器，并加入在真实数据上训练的判别信号。训练少步生成器时，它还用学生自身的早期输出构造后续步输入，让这些步在训练中遇到推理时会出现的状态。部署时从噪声运行学生的生成步骤。训练中的两个 Score 估计器及判别器留在训练侧。[DMD2 §4.1–4.4](https://arxiv.org/html/2405.14867v2#S4)

**MeanFlow [[25]](#ref-25)** 学习从指定的当前时刻到指定目标时刻需要积累的平均速度。为和论文方向对齐，令 $t=1-\tau$，此时噪声方向的时间标号更大。设 $0\le r<t$，$z_t$ 为当前状态，$v$ 为这个时钟下的瞬时速度。定义 $u(z_t,r,t)=(t-r)^{-1}\int_r^t v(z_\xi,\xi)\,\mathrm d\xi$。固定 $r$，沿轨迹对 $(t-r)u$ 微分，得到

$$
u+(t-r)\left(\partial_tu+(\nabla_z u)v\right)=v(z_t,t).
$$ {#eq-meanflow}

训练时把瞬时速度和由 $(v,0,1)$ 指定的方向导数组合起来，给平均速度构造回归目标。该方向导数用 Jacobian 与向量的乘积（JVP）计算。原论文用样本对的条件速度提供监督，并停止回归目标的梯度。推理时只调用平均速度网络，然后计算 $z_r=z_t-(t-r)u_\theta(z_t,r,t)$。完整的单步采样以高斯噪声为 $z_1$，取 $(r,t)=(0,1)$。[MeanFlow §4.1 与算法 1–2](https://arxiv.org/html/2505.13447#S4.SS1)

看 @fig-few-step 下栏。沿前例的生成方向，$O$ 到 $H$ 的位移是 $(1/2,5/8)$。按 MeanFlow 的时钟，$t=1/2$ 对应 $O$，$r=0$ 对应 $H$，定义式里的积分按 $H$ 到 $O$ 的方向累计。于是这个区间的理想网络输出与一次采样更新为

$$
u(O,0,1/2)=\frac{O-H}{1/2}=\left(-1,-\frac54\right),\qquad
z_0=O-\frac12\left(-1,-\frac54\right)=H.
$$

作为对照，前文的 Heun 在同一区间查询两次瞬时速度，也算出了 $H$。这里一次调用能给出相同终点，依赖网络已经学到全区间的平均速度。真实模型的误差还取决于平均速度预测及步长选择。视频上的 Transition Matching Distillation [[26]](#ref-26) 则使用轻量 Flow Head 近似少步的随机转移。进入视频场景后，每个生成步还要决定让哪些时空位置一起更新。

## 视频生成与时空建模

当火车从画面左侧驶向右侧，模型既要画好每节车厢，又要让同一扇窗在相邻帧之间连续移动。下面沿时间轴分别追踪编码器保留几帧信息、注意力能读哪些帧，以及播放器什么时候能收到第一帧。

### Video VAE 与时空 Token 化

一张图只需要画出火车的位置。一段视频还要决定几帧之间它移动多远、尾部如何被遮挡。视频模型把单帧潜网格扩成有时间坐标的一叠网格。Sora 的公开说明 [[27]](#ref-27) 用时空 Patch 表示不同形状和时长的内容。CogVideoX [[28]](#ref-28) 展示了时空压缩与视频 Transformer 的具体实现。

Video VAE 的三维卷积核同时覆盖相邻像素和相邻帧，因此一个潜位置可以表示几帧共享的外观和局部变化。下采样决定多久保留一个时间位置，因果填充只允许用当前位置及之前的卷积输入。分段解码时，把卷积所需的历史特征传到下一段，能在片段边界延续相同的时间依赖。用 $T$ 表示原始帧数，$C$ 表示像素通道，两个网格及其进入 Backbone 的关系为

$$
x\in\mathbb R^{T\times H\times W\times C}
\xrightarrow{\;\mathrm{VAE}\;}
z\in\mathbb R^{T_z\times H_z\times W_z\times C_z}
\xrightarrow{\;\mathrm{Patchify}\;}
X\in\mathbb R^{(FS)\times d}.
$$

其中 $F$ 是时空 Patch 的时间位置数，$S$ 是每个时间位置的空间 Patch 数。若采用时间 Patch 为 2，每个 Token 还会同时含两个潜时间位置，但生成和解码仍须根据该模型的因果边界处理首帧。Wan2.1 的卷积缓存可从技术报告的 [图 5](https://arxiv.org/html/2503.20314v2#S4.F5) 查到。从 @fig-video-grid 底部读两秒、720p、24 fps 的例子。请求有 48 帧，帧大小为 $720\times1280$。采用 Wan2.1 风格的因果 VAE，首帧单独编码，之后每 4 帧对应一个潜时间位置，空间每维除以 8。补到 49 帧以对齐 $1+4k$，解码后裁回请求长度，潜张量 $[T_z,H_z,W_z,C_z]=[13,90,160,16]$。取 $1\times2\times2$ 的 Patch，每块展开为 64 个标量，经投影后网格为 $13\times45\times80$，即 $46\,800$ 个 Token。VAE 的时间算子只读取当前及过去的输入和边界状态。后续去噪器是否可看未来，由它自己的 Attention 决定。

![视频经过首帧对齐、VAE 与 Patch 化的形状。依据 Wan 技术报告绘制。](images/video-grid.png){#fig-video-grid width=70%}

### Video DiT 与时空 Attention

时空 Token 展平后还可用 $(t,h,w)$ 找回三维坐标。3D RoPE 将每个头的 Q、K 通道分组，分别按 $t,h,w$ 旋转。对某轴的一对查询和键做内积时，旋转后的贡献只与两者在该轴的相对位移有关。例如同一车厢跨帧移动与同帧相邻车厢的关系沿不同轴变化。位置编码表达这些坐标关系，Attention 掩码决定能否直接交换信息。

![同一查询的四种可见范围。行是时间，列是每帧的空间 Patch，金格为查询，蓝格及查询自身为可读键。](images/video-visibility.png){#fig-video-visibility}

看 @fig-video-visibility 中第二个时刻的第二个空间 Patch。空间 Attention 读同一行四格，时间 Attention 读同列三格，全时空可读全部十二格，块因果读当前与历史两行八格。推广到 $F$ 个潜时间位置、每帧 $S=H_pW_p$ 个空间位置。每帧有 $S$ 个查询各读 $S$ 个键，故帧内合计 $FS^2$ 对。固定空间坐标跨时间共 $SF^2$ 对。全时空是 $(FS)^2$ 对。按每个时间位置成块的因果 Attention，其第 $i$ 个时间块读到 $i$ 块，合计 $\tfrac{F(F+1)}2 S^2$ 对。把每种布局的对数乘上注意力宽度 $d$，得到评分和加权求和的主要计算阶数。例如全时空与先空间、再时间的两阶段分解分别为

$$
O(F^2S^2d),\qquad O(FS^2d+SF^2d).
$$ {#eq-video-attention}

用图上的 $F=3,S=4$ 检算，空间有 $3\times4^2=48$ 对，时间有 $4\times3^2=36$ 对，全时空则有 $12^2=144$ 对。这里只计查询与键的配对，投影、残差和 FFN 另计。

空间混合后接时间混合，可将同帧信息跨时刻传播。两次混合在各自的可见范围内归一化，计算路径与一次联合评分有区别。Video Diffusion Models [[29]](#ref-29) 给出这类分解的例子。局部窗口还能限制一个查询的范围，再通过窗口交叠或全局层建立远距离联系。

下面默认选中第二帧第二列。块因果模式每个时间位置自成一块，三个块各有 4 个查询，分别读 4、8、12 个键，共 96 对。把查询移到第一帧，蓝色区域缩小，总对数保持不变。再换成局部窗口，最后一帧会落在不足两行的尾窗，实际对数需要逐窗相加。

<iframe src="images/mechanisms.html?grid" title="视频注意力可见性与配对计数" width="100%" height="640" style="display:block;border:0" onload="const f=this,b=f.contentDocument.body; new ResizeObserver(()=>f.height=Math.ceil(b.getBoundingClientRect().height)+4).observe(b)"></iframe>

### 视频条件生成与控制

给定“红色火车向右驶出站台”，纯文本入口将文本特征送入 Attention，视频状态从噪声开始。若还给第一张图，可用 VAE 编码参考帧，与视频潜变量和位置掩码一起投影。首尾帧任务再提供列车离开后的画面，中间噪声位置由模型补全。编辑已有视频时也可提供视频潜变量和要重绘的范围。

![纯文本、首帧、首尾帧及轨迹条件的注入位置，绿色表示有参考的时间位置。](images/video-conditions.png){#fig-video-conditions}

沿 @fig-video-conditions 的额外控制分支读。跟拍需要各时刻的相机姿态以改变全局视点，列车沿给定路线走则需要指定车头的局部轨迹。MotionCtrl [[30]](#ref-30) 分开表示两者。ControlNet [[31]](#ref-31) 展示了另一类注入，将结构条件编码为逐层添加的 Backbone 残差。参考拼接、条件 Attention 和附加残差可以同时出现在一条管线中。

控制信号的代价取决于接入点。把掩码和首帧潜变量拼到通道维，会加宽输入投影，后续仍处理 $N$ 行。若改为追加 $R$ 行参考 Token 并让它们双向参与全注意力，每层增加 $2NR+R^2$ 对。只让视频读参考时则多出 $NR$ 对。后者在参考编码和各层投影都固定时还能预计算参考 K/V。

### 因果与流式视频生成

整段双向去噪时，开头可读到结尾。整个片段可以反复共同修正，后面的状态没定稿时，前面也可能变化。流式生成把时间切成块，活动块只读定稿前缀和当前块。沿 @fig-video-stream 下半部分，当前块完成后先交给因果解码器，再启动下一块。

![整段与因果分块视频的更新和交付顺序。依据 CausVid 与 Self Forcing 绘制。](images/video-stream.png){#fig-video-stream}

用一段列车视频的相邻三块 $A,B,C$ 来看训练时 $B$ 能读到什么。@fig-forcing-timeline 上半部分每行都以 $B$ 为查询：

- **双向教师**可同时读取带噪的 $A,B,C$。如果 $C$ 中车头已经出画，教师的 $B$ 可以用这个信息判断列车移出了多远。
- **Diffusion Forcing** [[32]](#ref-32) 允许每块独立选择噪声等级。图中用数据加噪得到的 $A$ 提供过去的条件，$B$ 读取 $A$ 与块内状态，因果掩码挡住 $C$。CausVid [[33]](#ref-33) 对学生采用这条条件路径。它先用双向教师生成的 ODE 轨迹对初始化学生，再让双向教师在分布蒸馏中提供监督。教师能读到未来，因果学生始终只按自身掩码计算。
- **Self Forcing** [[34]](#ref-34) 把数据加噪得到的 $A$ 换成学生在训练中先采样出的 $\hat A$。如果 $\hat A$ 中列车提早进入画面，接下来生成 $B$ 的网络会面对这个实际前缀，并被训练去延续它。其整段分布损失作用在这样逐块生成的片段上。

![同一组 A、B、C 的训练可见性与流式推理时序。上图比较计算 B 时的历史来源和未来遮蔽，下图使用两步去噪的串行教学设定标出 K/V 写入、解码和交付。](images/forcing-timeline.png){#fig-forcing-timeline .lightbox}

顺着图的下半部分走一遍推理，计时从提示词已编码、开始处理 $A$ 算起：

1. **$A$，0–170 ms。** 活动块从噪声出发。两次去噪各用 60 ms，$120$ ms 得到定稿潜变量 $\hat A$。随后花 20 ms 计算并写入它在定稿状态下的 K/V。因果 VAE 另用 30 ms 解码后，播放器在 $170$ ms 收到首块。采样结束、历史写入和首块交付是三个不同事件。
2. **$B$，170–340 ms。** 每次去噪都读取同一份 $\hat A$ 的历史 K/V，同时重新计算活动块 $B$ 的状态。两次更新后才把 $\hat B$ 写入历史并解码。尚未开始的 $C$ 无权改写 $A$ 或 $B$。
3. **$C$，340–510 ms。** 这次同时读 $\hat A,\hat B$ 的 K/V。若滚动窗口只能容纳一个历史块，开始处理 $C$ 时只能读 $\hat B$。窗口大小直接约束可用的长程信息。

这些数字用于区分事件和观察执行顺序。两次去噪是教学设定，缓存写入和解码在这里串行排队。按 24 fps，稳态块若各交付 8 帧，播放器平均每 $8/24\approx333$ ms 需要一块。首块交付耗时则从本次请求的开始计，实际系统还要计提示词编码和可见的传输延迟。

回到 @fig-causvid-paper ，上层是教师 ODE 轨迹对上的初始化，下层是使用双向教师的分布蒸馏。这两条路径发生在训练中。实际推理可对照各论文的算法 2，定稿后的块才沿时间方向进入缓存。[CausVid 算法 1–2](https://arxiv.org/html/2412.07772v4#S4.SS2) · [Self Forcing 算法 1–2 与 §3.4](https://arxiv.org/html/2506.08009v1#S3.SS2)

![CausVid 的 ODE 初始化和因果学生蒸馏。Yin 等，arXiv v4 图 6，论文原图 [[33]](#ref-33)。](images/causvid-paper-fig6.png){#fig-causvid-paper .lightbox}

图源见 [CausVid 图 6](https://arxiv.org/html/2412.07772v4#S4.F6) 与 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

Causal Forcing [[35]](#ref-35) 将因果性提前到蒸馏教师，Rolling Forcing [[36]](#ref-36) 用滑动窗口和起始帧锚点延长生成。条件偏移 [[37]](#ref-37)、表示空间监督 [[38]](#ref-38) 与语义状态 [[39]](#ref-39) 分别调整训练分布、少步监督和长程约束。

### 音视频联合生成

若车轮在某几帧压过铁轨接缝，声音尖峰应出现在对应时刻。视频潜变量有空间网格，音频潜变量的每个位置可能覆盖另一段时长。看 @fig-av-time 的下部，把不同长度的 Token 放到同一物理时间轴上，再沿箭头看视频查询怎样读取音频键，音频查询怎样读取视频键。时间对齐提供参考，跨流 Attention 的可见范围由具体模型决定。

![不同采样间隔的音频、视觉潜变量在同一时间轴上的位置及双向查询。依据 LTX-2 绘制。](images/av-time.png){#fig-av-time}

LTX-2 [[40]](#ref-40) 给音频和视频各自的 VAE、去噪流和解码器。沿 @fig-ltx2-paper 中文本连接器追踪提示词到两条流，双向 A–V Cross Attention 位于重复 Block 内。若视频有 $N_v$ 个位置、音频有 $N_a$ 个位置，两个方向各有 $N_vN_a$ 对。先生成视频再配音时，画面在第二阶段固定；联合采样则在同一轮更新两种状态。LTX-2.3 [[41]](#ref-41)、MiniMax-H3 [[42]](#ref-42) 和 Kandinsky 6.0 Video [[43]](#ref-43) 提供相关公开实现或模型说明。

![LTX-2 的文本连接器、双潜空间和双向跨流 Block。HaCohen 等，arXiv v1 图 1，论文原图 [[40]](#ref-40)。](images/ltx2-paper-fig1.png){#fig-ltx2-paper .lightbox}

图源见 [LTX-2 图 1](https://arxiv.org/html/2601.03233v1#S1.F1) 与 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

### 现代视频生成模型架构

沿 @fig-wan-official 跑一次 Wan2.1 [[44]](#ref-44) 的文生视频。提示词经 UMT5 编码器成为上下文，目标帧数和分辨率决定噪声潜张量形状。Backbone 切成时空 Patch，在时空 Attention 中混合网格信息，在 Cross Attention 中读文本。顶部预测恢复为潜张量形状，交给采样器按预测速度更新。同一潜变量循环更新到末端后，VAE 解码器 才恢复连续帧。可对照报告 [图 9](https://arxiv.org/html/2503.20314v2#S4.F9) 查看单个 Block 内的时空注意力、文本注意力及归一化调制。这里同时用到了潜空间压缩、DiT 和流积分。

![Wan2.1 的文本条件、视频 DiT 和因果 VAE。Wan 团队官方发布原图 [[44]](#ref-44)。](images/wan2-1-official-architecture.jpg){#fig-wan-official .lightbox}

把两秒 720p 的算例放进这张图。一个 Block 的输入是 $46\,800$ 行视频向量。时空 Self Attention 为每个位置组合可见视频的上下文，接下来的文本 Cross Attention 用这 $46\,800$ 行查询 UMT5 的文本键和值，输出仍按视频位置写回。顶层把每行投影成 $1\times2\times2\times16=64$ 个值，并按原来的坐标摆回 $[13,90,160,16]$ 的预测速度网格。采样器在潜空间把这张速度网格应用到当前状态；例如一阶更新将步长乘上对应位置的速度并加回。下一轮看到的是更新后的整张网格，终点潜变量才被解码。这样可以同时解释图中 Patch 头的输出形状和 VAE 解码器 为何只出现在采样循环之后。

图源见 [Wan2.1 官方架构图](https://github.com/Wan-Video/Wan2.1/blob/main/assets/video_dit_arch.jpg) 与 [Apache-2.0](https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt)。

Wan2.2 的 A14B 管线 [[45]](#ref-45) 根据噪声时间步选择专家。高噪声专家主要更新布局，低噪声专家更多负责细节。同一轮各位置共享所选专家；Token 级 MoE 则按位置选专家。HunyuanVideo [[46]](#ref-46) 用双流、单流组织视觉和文本，Stable Video Diffusion [[47]](#ref-47) 展示了潜扩散 U-Net 路径。若把 Wan 的整段更新与 Self Forcing 对照，后者每块重新从噪声开始，接入既有历史，完成少数去噪更新后写入新历史。两条路径的关键区别发生在活动边界和训练时所见的历史，时空潜表示仍然可以相似。

以一声汽笛为例，视频和音频即使有相同的起止时间，也可能把鸣笛动作和声音峰值放到不同位置。联合生成允许一条流在去噪时修正另一条流。若每个视频块还能读取未来音频，播放器就必须等那部分音频确定。要断言能够同步流式交付，还需同时检查两路编解码器、两侧自注意力和两个跨流方向的未来依赖。

## 离散扩散与语言生成

给一句话填空时，两个候选词的平均值通常没有词义。把连续噪声换成可追踪的类别转移，就可以保留逐步扰动、逐步恢复的训练思路，同时让模型输出词表上的概率。

### 离散扩散与掩码学习

类别 Token 无法像像素那样缩放后相加。可以随机遮住部分词，让模型利用保留的词猜出空格。原始句子提供监督，推理则由模型评价候选类别。D3PM [[48]](#ref-48) 用类别转移矩阵 $Q_t$ 来指定扰动。若 $x_t$ 是 one-hot 行向量，则 $q(x_t\mid x_{t-1})=\mathrm{Cat}(x_{t-1}Q_t)$，累计转移 $\bar Q_t=Q_1\cdots Q_t$。掩码是吸收态 $m$，进入后保持。设 $a_t=\prod_{j\le t}(1-\beta_j)$ 为存活概率，其中 $\beta_j$ 是尚未被遮住的位置在该步进入吸收态的概率。若 $t$ 时已遮盖，较早的 $s$ 时仍有原词，意味着首次遮盖发生在 $(s,t]$。因此

$$
\Pr(x_s=x_0\mid x_t=m,x_0)=\frac{a_s-a_t}{1-a_t},\qquad s<t.
$$

模型估计干净类别，采样器决定揭开哪些位置。MDLM [[49]](#ref-49) 用已知位置保留、干净预测排除掩码等约束，将目标化为按噪声时刻加权的掩码交叉熵。MaskGIT [[50]](#ref-50) 在视觉码本上先并行预测，再保留高置信度位置，其余位置留到下一轮。

更一般地，若当前位置观测到类别 $j$，干净类别为 $i$，前一级为 $k$ 的后验正比于 $(\bar Q_{t-1})_{ik}(Q_t)_{kj}$，归一化分母为 $(\bar Q_t)_{ij}$。吸收态大幅简化了这个求和。已经看见的词只能沿原词路径到达，尚未看见的词才需要模型判断。

把存活率连续化为递减的 $a(t)$。在 $t$ 已遮盖的条件下，向前回退 $\mathrm dt>0$ 时揭开的概率约为 $-a'(t)\mathrm dt/(1-a(t))$。把揭开时的负对数概率按这一概率累积，得到 MDLM 的单位置损失形式 [[49]](#ref-49)

$$
\mathcal L=\int_0^1 \frac{-a'(t)}{1-a(t)}
\mathbb E\!\left[\mathbf1_{\{x_t=m\}}\big(-\log p_\theta(x_0\mid x_t,\text{上下文})\big)\right]\,\mathrm dt .
$$

取 $a(t)=1-t$，权重是 $1/t$，而被遮盖的概率恰好是 $t$。两者在期望的数量级上抵消。实现时要避开直接除以零，并注意只对掩码求平均会改变归一化。按置信度挑选下一批位置又是采样器的选择，这个损失本身没有规定优先填写哪个词。

### 扩散 LLM

用八个教学位置 “The cat sat on the blue floor .” 演示。分词细节随 tokenizer 而变。在提示词之后，LLaDA [[51]](#ref-51) 一类模型可从八个掩码起步。第一轮先写第 3 位 sat 和第 7 位 floor，第二轮写入 The、cat 和 on。看 @fig-masked-positions ，此时连成四词前缀。是否提交取决于采样器是否承诺这些位置定稿。若第 7 位原先猜成 door，允许编辑的 LLaDA2.1 [[52]](#ref-52) 可以在新上下文到达后改成 floor。只解掩码的采样器通常保持早先写入的词。Dream [[53]](#ref-53) 是另一种掩码语言扩散实现。

![八个位置的分轮写回与连续提交。A 至 H 对应正文八词示例。](images/masked-positions.png){#fig-masked-positions}

下方实验固定优先级为 C、G、A、B、D、H、E、F，每轮只从当前块选取，已写入的位置保持不动。把每轮写入调成 3，第一轮就能提交 A，第二轮可以提交到 D。若把块宽缩为 4，第一轮 G 还没有进入候选集合。黑色竖线标记块边界，比较不同块宽下完成八个位置一共要重算多少行。

<iframe src="images/mechanisms.html?mask" title="语言块的写入、等待与提交" width="100%" height="640" style="display:block;border:0" onload="const f=this,b=f.contentDocument.body; new ResizeObserver(()=>f.height=Math.ceil(b.getBoundingClientRect().height)+4).observe(b)"></iframe>

### 块扩散与混合生成

自回归按 $\prod_i p_\theta(x_i\mid c,x_{<i})$ 逐词推进。Block Diffusion [[54]](#ref-54) 改为 $\prod_b p_\theta(x^{(b)}\mid c,x^{(<b)})$，每个块的条件分布再经多轮去噪生成。比如先在前四空并行猜词，定稿 “The cat sat on” 后才初始化下一块。看 @fig-block-diffusion-paper 的三条采样轨迹，活动区域分别是新位置、整句和当前块。块掩码若令历史表示独立于活动块，定稿后可缓存历史 K/V。双向整段的深层状态可能随活动响应变化，即使提示词字符串固定，也要检查依赖方向。

![自回归、整段扩散、块扩散的采样轨迹。Arriola 等，Block Diffusion 图 1，沿用第 1.3 节收录的论文原图 [[54]](#ref-54)。](../03-Train&Infer/images/block-diffusion-paper.png){#fig-block-diffusion-paper .lightbox}

图源见 [Block Diffusion 图 1](https://arxiv.org/html/2503.09573#S1.F1) 与 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

DiffusionGemma [[55]](#ref-55) 将前缀编码与活动块去噪拆开，活动块经交叉 Attention 读取前缀。Seed Diffusion [[56]](#ref-56) 和 Mercury [[57]](#ref-57) 给出产业实例。LLaDA2.x、iLLaDA [[58]](#ref-58) 与 LLaDA2.0-Uni [[59]](#ref-59) 还探索迭代编辑及共享生成状态。计算时要区分参加 Backbone 运算的位置、需要投影到词表的位置和可提交位置。

## 生成架构的计算开销与仿真

同样写着“四步生成”，可能是全片做四次前向，也可能是每个块各做四次，另加一次定稿。下面按交付一张图、一段视频、一个稳态块或一条完整回复分别计量。只有先固定交付对象，算力、带宽和容量才有可比的分母。

### 从网格规模算到一次前向

上文两秒视频的 $46\,800$ 个 Token 每轮都要进入离线去噪器。保持 720p、24 fps，按同样的因果边界把视频延长到五秒，潜时间位置从 13 增到 31，共 $111\,600$ 个 Token。全时空 Attention 的可见对数增长约 5.69 倍，线性投影的计算只增长约 2.38 倍。交互页的「视频 Token 规模」另有一组均匀时间压缩配置，120 帧对应 30 个潜时间位置、$108\,000$ 个 Token。两组的差值来自首帧处理和补齐规则。

用 $N$ 表示一次评估中的活动位置数，$P$ 表示按头宽归一加权的可见对数。一次乘加计两个 FLOPs。宽度为 $d$ 的 Q/K/V/O 映射用 $8Nd^2$，两次 Attention 矩阵乘用 $4dP$，普通两层 FFN 用 $4Ndd_\mathrm{ff}$。故 $L$ 层 Backbone 的一次分支评估约为

$$
C_\mathrm{eval}=L(8Nd^2+4dP+4Ndd_\mathrm{ff}),\qquad
N=\left\lceil\frac{T_z}{p_t}\right\rceil
\left\lceil\frac{H_z}{p_h}\right\rceil
\left\lceil\frac{W_z}{p_w}\right\rceil .
$$ {#eq-generation-work}

以下在 @eq-generation-work 中取 $d_\mathrm{ff}=4d$。全时空时 $P=N^2$。时空分解将一半头宽给空间、另一半给时间，故 $P=(FS^2+SF^2)/2$。以活动块读取 $H$ 个历史位置为例，因果块的 $P=N(N+H)$。若第 $j$ 个互不重叠窗口有 $N_j$ 个位置，则用 $\sum_jN_j^2$。词表投影另加 $2N_\mathrm{score}dV$，其中 $N_\mathrm{score}$ 是实际投影到 $V$ 类的位置数。音视频双流各自用同一公式。设视频宽度 $d$、音频和两次跨流 Attention 的宽度均为 $d_a$，每层每分支另计双向投影 $8d_a(N_vd+N_ad_a)$ 和双向评分、加权 $8d_aN_vN_a$。

Backbone 总量按实际前向和分支相加，另计文本编码、VAE、采样器操作及可能的上采样。这些公式忽略了归一化、激活和 Softmax 等项。固定 $L=24$、$d=1536$，把全注意力和线性部分相除得到 $N/(6d)$。在 $N=9216$ 处两者等量。1024 方图用 8 倍空间压缩和边长 2 的 Patch 得到 4096 个位置，投影和 FFN 仍占大头。两秒视频的 46,800 个位置已远过这个交点。此时只减少 FFN 激活参数，仍然要承担全时空评分。

按两分支 CFG、20 次评估，两秒全时空和半宽分解分别需要 15,462.5 和 3,042.6 TFLOP，计算减少约 80.3%。反过来，固定分解方案 20 次，等计算量的全时空评估次数为 $20\times3042.6/15462.5\approx3.94$。全时空即使降到四次，计算量仍略高。两种布局能否达到相同画质，仍需在同一验证集上检查。

### 根据交付期限反推算力、带宽和存储

BF16 下教学 Backbone 按 $12Ld^2$ 个矩阵参数计，权重约 1.36 GB。全宽 K/V 的单序列历史用 $2LHdb$ 字节（$b=2$），工作区再按每分支 $8Ndb$ 预留，语言路径还计词表缓冲。注意力评分的逻辑数量影响计算，FlashAttention [[60]](#ref-60) 一类算法可避免在 HBM 保存完整评分。据此估算流量时假设每次前向读一次权重，每层读取活动输入并写出结果，各分支读取所需的历史 KV，定稿时写入一次新 KV。跨流层另计两流的边界张量。实际流量、显存峰值可分别用 Nsight Compute [[61]](#ref-61) 和 PyTorch 内存统计 [[62]](#ref-62) 校准。

时限 $\Delta t$、计算量 $C$ 和 HBM 流量 $D$ 给出有效算力门槛 $C/\Delta t$ 和带宽门槛 $D/\Delta t$。若设备的有效算力 $C_\mathrm{dev}$ 与有效带宽 $B_\mathrm{dev}$ 可完全重叠，阶段时延下界为 $\max(C/C_\mathrm{dev},D/B_\mathrm{dev})$。不能重叠的编解码和传输在关键路径上相加。显存按权重、缓存和工作区的同时驻留取峰值。输出存储另按码率和保留期计算，例如 100 路各 8 Mbit/s、保留 60 秒，需约 6 GB 输出容量和 100 MB/s 持续写入，音频与封装另计。

上面比较的两个离线视频方案都给 Backbone 30 秒，在 400 TFLOP/s 的教学设备上，计算时延下界分别约 38.7 秒和 7.6 秒。流式视频的活动块用两个潜时间位置，历史窗口四个位置。稳态交付 8 帧，预留 53 ms 解码后 Backbone 只剩 0.28 秒。四次去噪加一次定稿共 163.6 TFLOP，需约 584.2 TFLOP/s、84.9 GB/s，峰值约 4.40 GiB。同一设备在这段时间只容纳三次前向，其中一次留给定稿。吞吐维度可看实时因子 $\mathrm{RTF}=\text{生成耗时}/\text{视频时长}$。流式服务还需单看首块与块间期限。

连续视频每轮对潜变量做投影和积分， LLM 还要对词表评分。交互案例中，语言 AR 与块扩散共享 8192 个缓存提示词位置并输出 512 个 Token。块扩散每 16 位四轮去噪加一次定稿，增加计算量（1.39 到 6.88 TFLOP），同时减少该访存假设下的 HBM 读写（1385.2 到 429.9 GB）。这是因权重和前缀被访问的次数从 512 降到 160。并发摊薄权重访问后，相对收益可能变化。联合音视频与先生成视频再配音也可在交互页比较，注意两者更新的活跃流和质量约束不同。所有读数都是理论计算或指定硬件情景估算，需用等质量实验和硬件测量才能确定实际加速。

下表把同一台抽象设备上的结果按交付单位列出。假定有效算力 400 TFLOP/s、带宽 1200 GB/s、容量 8 GiB。时间预算只分给主干，语言行含词表投影。表内带宽按每次前向读一遍权重的情景折算，容量含权重、KV 和活动工作区，未计编解码器等外围模块。GB 用十进制，GiB 用二进制。

| 交付对象 | 预算（秒） | 有效 TFLOP/s | HBM GB/s | 峰值 GiB | 时间下界（秒） |
|:--|--:|--:|--:|--:|--:|
| 1024 方图，20 次 | 2 | 160.8 | 25.7 | 1.45 | 0.804 |
| 两秒视频，全时空 | 30 | 515.4 | 10.1 | 3.41 | 38.656 |
| 两秒视频，分解 | 30 | 101.4 | 10.1 | 3.41 | 7.607 |
| 两秒视频，局部窗口 | 30 | 85.9 | 10.1 | 3.41 | 6.441 |
| 稳态 8 帧，单分支 | 0.28 | 584.2 | 84.9 | 4.40 | 0.409 |
| 两秒音视频，联合 | 30 | 530.0 | 19.8 | 4.04 | 39.753 |
| 两秒音视频，先视频后配音 | 30 | 522.7 | 15.1 | 3.88 | 39.206 |
| 512 词元，AR | 8 | 0.17 | 173.2 | 2.55 | 1.154 |
| 512 词元，块扩散 | 8 | 0.86 | 53.7 | 2.56 | 0.358 |

### 读懂一次请求的时间线

下面先选图像，保持两分支，切换合批与串行。合批 20 次读取主干权重，串行 40 次，差约 27.18 GB。两种方式都处理 40 份分支输入，计算时间相同的前提是它们达到相同的有效算力。再把 Batch 从 1 推到 8，权重按整批摊薄，工作区却随批量扩大。若设备容量超限，显示的时间只能作为假设全驻留时的参照。

曲线的黑点按阶段取计算与访存时间的较大值，再将串行阶段相加。总量交点 $B_*=DC_{\rm dev}/C$ 表示两项总时间相等时的带宽。若 Attention 评分落入 HBM，单层 $h$ 个头单序列仅一份 BF16 评分就占 $2hP$ 字节，写一次再读一次至少搬运 $4hP$ 字节。两秒全注意力取 16 头时，单份约 70.1 GB，已经放不进示例设备。这正是融合假设会改变可行性结论的地方。

媒体实验默认另付 30 ms 启动和 53 ms 解码、传输，均按串行常数处理。首块从空历史计算，后续按满窗口；首个双潜帧块只有 $1+4=5$ 帧，稳态才是 8 帧。整段音视频等两路都完成再交付，音频默认 25 Token/s、宽度 768。语言从已缓存的提示开始，用启动时间代理请求准备，首个提交单元耗时可用作整块提交策略的 TTFT 估算。真实 Prefill、流式提前提交和不同负载下的解码时间需要另测。

[在独立页面打开生成模型资源仿真](images/generation-lab.html)。

<iframe id="generation-resource-lab" src="images/generation-lab.html" title="生成模型算力、带宽与存储交互式仿真" width="100%" height="1050" style="display:block;border:0" loading="lazy"></iframe>
<script>
(() => {
  const frame = document.getElementById('generation-resource-lab');
  let observer;

  function observeLab() {
    const body = frame.contentDocument?.body;
    if (!body || !body.querySelector('#results')) return;
    observer?.disconnect();
    const resize = () => {
      const height = Math.ceil(body.getBoundingClientRect().height) + 12;
      if (height >= 200 && frame.height !== String(height)) frame.height = height;
    };
    observer = new ResizeObserver(resize);
    observer.observe(body);
    resize();
  }

  frame.addEventListener('load', observeLab);
  observeLab();
})();
</script>

### 从主干预算推到整机容量

回到 8 GiB 的设备。默认全时空视频主干峰值约为 3.41 GiB。若两路请求合批且权重共享，峰值约为 $1.266+2(3.408-1.266)=5.55$ GiB。四路合批约需 9.83 GiB，已经超限。仅卸载全部权重也腾不出足够空间。缩小批量、切分活动序列或减少并存的分支都有可能缓解这一限制。把设备数加倍时，只有能分片的部分可以直接除以二。

算整机时，可把同一时刻的存储拆成复制量 $R(t)$ 和均分量 $S(t)$。对 $m$ 台等容量设备，理想均分下单台至少要预留

$$
M_{\rm dev}=\max_t\left[R(t)+S(t)/m+M_{\rm comm}(t)\right].
$$

这里 $M_{\rm comm}$ 是单台的收发缓冲。以四路视频为例，若 1.266 GiB 权重复制到两台，活动工作区均分，每台约需 5.55 GiB，余量还要放通信缓冲、潜变量、条件和解码器。若解码器在主干释放工作区后才启动，取两阶段峰值的较大者；流水并行让两者同时运行时，就要在交叠区间相加。

流量也要沿时间线分开。假设第 $i$ 个阶段处理 $F_i$ 次浮点运算，经路径 $j$ 搬运 $D_{ij}$ 字节，则分到 $\Delta t_i$ 秒时需 $F_i/\Delta t_i$ 的有效算力和 $D_{ij}/\Delta t_i$ 的有效带宽。例如，某个解码器需要 8 TFLOP、36 GB HBM 读写，53 ms 中留 8 ms 给串行传输，剩下 45 ms 就要求约 178 TFLOP/s 和 800 GB/s。这组假设可以用来检查前面预留的时间，不能再把同一笔解码时间加一次。

卸载专家时，模型文件、主机副本和显存是三份不同的容量。前面的 27B 参数若不压缩，完整文件约 54 GB。若主机保留全部权重，另用 2 GB 独立暂存区，主机至少需要 56 GB。若能提前 0.3 秒发起那次 0.5 秒的传输，仍有 0.2 秒暴露在关键路径上，且提前加载期间新旧权重必须能同时放下。只在确实跨设备或跨存储层时计入这笔搬运。

## 总结与思考

从 DDPM 的一次去噪到 Video DiT 的整段迭代，判断算法可以从三个问题入手：网络的输入状态是什么，输出如何改变下一状态，哪些位置在当前轮可相互读取。ViT 到 DiT 改变了输出的粒度，Flow Matching 改变了状态更新所需的预测量，因果和块扩散改变了活动状态的边界。试着把两秒的视频改成五秒，分别预测潜网格、注意力配对数和 NFE 的变化，再用交互算例检验这三者怎样影响算力、带宽和容量。

## 参考与引用

1. []{#ref-1}**论文** Ho, Jain, Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/html/2006.11239). NeurIPS 2020，arXiv:2006.11239
2. []{#ref-2}**论文** Song, Meng, Ermon. [Denoising Diffusion Implicit Models](https://arxiv.org/html/2010.02502). ICLR 2021，arXiv:2010.02502
3. []{#ref-3}**论文** Song et al. [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/html/2011.13456). ICLR 2021，arXiv:2011.13456
4. []{#ref-4}**论文** Karras et al. [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)，arXiv:2206.00364
5. []{#ref-5}**论文** Rombach et al. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/html/2112.10752). CVPR 2022，arXiv:2112.10752
6. []{#ref-6}**论文** Zheng et al. [Diffusion Transformers with Representation Autoencoders](https://arxiv.org/abs/2510.11690)，arXiv:2510.11690
7. []{#ref-7}**论文** Ho, Salimans. [Classifier-Free Diffusion Guidance](https://arxiv.org/html/2207.12598). 2022，arXiv:2207.12598
8. []{#ref-8}**开源代码** Hugging Face. [Stable Diffusion Text-to-Image Pipeline, Diffusers v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py)
9. []{#ref-9}**论文** Dosovitskiy et al. [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/html/2010.11929). ICLR 2021，arXiv:2010.11929
10. []{#ref-10}**论文** Peebles, Xie. [Scalable Diffusion Models with Transformers](https://arxiv.org/html/2212.09748). ICCV 2023，arXiv:2212.09748
11. []{#ref-11}**开源代码** Peebles, Xie. [DiT Official Implementation](https://github.com/facebookresearch/DiT/blob/main/models.py)
12. []{#ref-12}**论文** Esser et al. [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/html/2403.03206#S4). ICML 2024，arXiv:2403.03206
13. []{#ref-13}**开源代码** Hugging Face. [FLUX Transformer, Diffusers v0.35.1](https://github.com/huggingface/diffusers/blob/v0.35.1/src/diffusers/models/transformers/transformer_flux.py)
14. []{#ref-14}**论文** Fei et al. [Scaling Diffusion Transformers to 16 Billion Parameters](https://arxiv.org/html/2407.11633). 2024，arXiv:2407.11633
15. []{#ref-15}**论文** Lipman et al. [Flow Matching for Generative Modeling](https://arxiv.org/html/2210.02747). ICLR 2023，arXiv:2210.02747
16. []{#ref-16}**论文** Albergo et al. [Stochastic Interpolants: A Unifying Framework for Flows and Diffusions](https://arxiv.org/abs/2303.08797)，arXiv:2303.08797
17. []{#ref-17}**论文** Ma et al. [SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers](https://arxiv.org/abs/2401.08740)，arXiv:2401.08740
18. []{#ref-18}**论文** Liu, Gong, Liu. [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/html/2209.03003). ICLR 2023，arXiv:2209.03003
19. []{#ref-19}**论文** Holderrieth, Erives. [An Introduction to Flow Matching and Diffusion Models](https://arxiv.org/html/2506.02070). MIT 6.S184 讲义，arXiv:2506.02070
20. []{#ref-20}**论文** Lu et al. [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://arxiv.org/abs/2206.00927)，arXiv:2206.00927
21. []{#ref-21}**论文** Salimans, Ho. [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)，arXiv:2202.00512
22. []{#ref-22}**论文** Song et al. [Consistency Models](https://arxiv.org/html/2303.01469). ICML 2023，arXiv:2303.01469
23. []{#ref-23}**论文** Yin et al. [One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/html/2311.18828). CVPR 2024，arXiv:2311.18828
24. []{#ref-24}**论文** Yin et al. [Improved Distribution Matching Distillation for Fast Image Synthesis](https://arxiv.org/abs/2405.14867)，arXiv:2405.14867
25. []{#ref-25}**论文** Geng et al. [Mean Flows for One-step Generative Modeling](https://arxiv.org/html/2505.13447). 2025，arXiv:2505.13447
26. []{#ref-26}**论文** Nie et al. [Transition Matching Distillation for Fast Video Generation](https://arxiv.org/abs/2601.09881)，arXiv:2601.09881
27. []{#ref-27}**技术资料** OpenAI. [Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/). 2024
28. []{#ref-28}**论文** Yang et al. [CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer](https://arxiv.org/abs/2408.06072)，arXiv:2408.06072
29. []{#ref-29}**论文** Ho et al. [Video Diffusion Models](https://arxiv.org/html/2204.03458#S3). NeurIPS 2022，arXiv:2204.03458
30. []{#ref-30}**论文** Wang et al. [MotionCtrl: A Unified and Flexible Motion Controller for Video Generation](https://arxiv.org/html/2312.03641). 2024，arXiv:2312.03641
31. []{#ref-31}**论文** Zhang et al. [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)，arXiv:2302.05543
32. []{#ref-32}**论文** Chen et al. [Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion](https://arxiv.org/html/2407.01392). NeurIPS 2024，arXiv:2407.01392
33. []{#ref-33}**论文** Yin et al. [From Slow Bidirectional to Fast Autoregressive Video Diffusion Models](https://arxiv.org/html/2412.07772#S4). CVPR 2025，arXiv:2412.07772
34. []{#ref-34}**论文** Huang et al. [Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion](https://arxiv.org/html/2506.08009). NeurIPS 2025，arXiv:2506.08009
35. []{#ref-35}**论文** Zhu et al. [Causal Forcing: Autoregressive Diffusion Distillation Done Right for High-Quality Real-Time Interactive Video Generation](https://arxiv.org/abs/2602.02214). ICML 2026，arXiv:2602.02214
36. []{#ref-36}**论文** Liu et al. [Rolling Forcing: Autoregressive Long Video Diffusion in Real Time](https://arxiv.org/html/2509.25161). ICLR 2026，arXiv:2509.25161
37. []{#ref-37}**论文** Liu et al. [Few-Step Streaming Video Generation via Condition Shifting](https://arxiv.org/html/2611.14033). 2026 预印本，arXiv:2611.14033
38. []{#ref-38}**论文** Xu et al. [Direct Forcing: Single-Stage Training with Representation-Space Supervision for Few-Step Autoregressive Video Generation](https://arxiv.org/abs/2610.30861)，arXiv:2610.30861
39. []{#ref-39}**论文** He et al. [Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation](https://arxiv.org/abs/2611.41909)，arXiv:2611.41909
40. []{#ref-40}**论文** HaCohen et al. [LTX-2: Efficient Joint Audio-Visual Foundation Model](https://arxiv.org/html/2601.03233) · [LTX-2 官方实现](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md)，arXiv:2601.03233
41. []{#ref-41}**模型卡** Lightricks. Lightricks. [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)
42. []{#ref-42}**模型卡** MiniMax. [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
43. []{#ref-43}**开源代码** Kandinsky Lab. [Kandinsky 6.0 Video: Foundation Models for Synchronized Video and Audio Generation](https://github.com/kandinskylab/kandinsky-6)
44. []{#ref-44}**论文** Wan Team. [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/html/2503.20314#S4). 2025，arXiv:2503.20314
45. []{#ref-45}**开源代码** Wan Team. [Wan2.2 官方仓库](https://github.com/Wan-Video/Wan2.2) · [T2V 采样代码](https://github.com/Wan-Video/Wan2.2/blob/main/wan/text2video.py)
46. []{#ref-46}**论文** Kong et al. [HunyuanVideo: A Systematic Framework For Large Video Generative Models](https://arxiv.org/html/2412.03603#S4). 2024，arXiv:2412.03603
47. []{#ref-47}**论文** Blattmann et al. [Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets](https://arxiv.org/abs/2311.15127)，arXiv:2311.15127
48. []{#ref-48}**论文** Austin et al. [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/html/2107.03006). NeurIPS 2021，arXiv:2107.03006
49. []{#ref-49}**论文** Sahoo et al. [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/html/2406.07524). NeurIPS 2024，arXiv:2406.07524
50. []{#ref-50}**论文** Chang et al. [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/html/2202.04200). CVPR 2022，arXiv:2202.04200
51. []{#ref-51}**论文** Nie et al. [Large Language Diffusion Models](https://arxiv.org/html/2502.09992). 2025，arXiv:2502.09992
52. []{#ref-52}**论文** Bie et al. [LLaDA2.1: Speeding Up Text Diffusion via Token Editing](https://arxiv.org/html/2602.08676v3). 2026，arXiv:2602.08676v3
53. []{#ref-53}**论文** Ye et al. [Dream 7B: Diffusion Large Language Models](https://arxiv.org/abs/2508.15487)，arXiv:2508.15487
54. []{#ref-54}**论文** Arriola et al. [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/html/2503.09573). ICLR 2025，arXiv:2503.09573
55. []{#ref-55}**论文** Google. [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146)，arXiv:2608.00146
56. []{#ref-56}**技术资料** ByteDance Seed. [Seed Diffusion Preview](https://seed.bytedance.com/en/seed_diffusion)
57. []{#ref-57}**技术资料** Inception. [Introducing Mercury 2](https://www.inceptionlabs.ai/blog/introducing-mercury-2)
58. []{#ref-58}**论文** Nie et al. [Improved Large Language Diffusion Models](https://arxiv.org/abs/2606.25331)，arXiv:2606.25331
59. []{#ref-59}**论文** Inclusion AI et al. [LLaDA2.0-Uni: Unifying Multimodal Understanding and Generation with Diffusion Large Language Model](https://arxiv.org/abs/2604.20796)，arXiv:2604.20796
60. []{#ref-60}**论文** Dao et al. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/html/2205.14135). NeurIPS 2022，arXiv:2205.14135
61. []{#ref-61}**技术资料** NVIDIA. [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline)
62. []{#ref-62}**开源代码** PyTorch. [CUDA memory statistics, v2.8.0](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/memory.py)
