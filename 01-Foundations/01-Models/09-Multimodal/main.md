<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.9 多模态大模型

::: {.source-credit}
By ZOMI
:::

一段 60 秒的会议录像里，演示者按下遥控器，屏幕切换到下一页，随后有人问：“刚才那声提示音响起时，右上角的数字已经变成 38 了吗？”请模型用一句话回答，再把答案念出来。

只给模型一份会议转写稿，里面可能连“38”都没有。给它一张清晰的截图，能读出数字，却不知道截图和提示音谁先谁后。即使把整段录像交给模型，每秒抽两帧也可能恰好跳过翻页动画。这个问题把多模态建模的几项困难放在了一起。**输入端要保留证据，推理时要能在正确的位置找到它，输出端还要把答案变成可以连续播放的声音。**

沿 @fig-mm-road 从上往下看，前两层解决不同模态怎样表示、怎样建立联系。中间的绿色模块决定哪些信息能在一次计算中相遇。最下方分出四种输出，读出一行字、画出一幅图、合成一段语音对中间表示有不同要求。一台能看视频的模型，可能只具备其中的文本输出路径。

![从异构输入到跨模态推理与生成](images/modalities.png){#fig-mm-road width=78%}

## 多模态信息表示

把录像送给模型之前，先沿着数据维度做一次变换。时间以秒计，画面以像素计，声音以采样点计。到了 Transformer 的入口，三者都要回答同一个问题，每一行向量代表原始信号中的多大一块？

### 从像素到时空 Patch

文本分词器给出整数索引 $u_i$，查表得到 $E[u_i]\in\mathbb R^d$。ViT[[1]](#ref-1)把图像切成小块，直接从像素算出向量。设 $I\in\mathbb R^{H\times W\times3}$，边长为 $P$ 的不重叠图块按行展开为 $x_i$。当尺寸整除时，有

::: {.overflow-auto}

$$
\begin{gathered}
N_{\rm image}=\frac HP\frac WP,\quad x_i\in\mathbb R^{3P^2},\\
e_i=x_iW_p+b_p+p_i,\quad W_p\in\mathbb R^{3P^2\times d_v}.
\end{gathered}
$$

:::

$p_i$ 表示位置嵌入。将卷积核与步长都设为 $P$，输出通道数设为 $d_v$，就可以一次完成各块共享的线性变换。以 $448\times448$、$P=14$ 为例，每个图块有 588 个输入分量，共 1,024 行。分类时可以从额外的汇聚位置读出整图类别，读屏幕上的数字则更需要保留哪些行对应右上角。

在 @fig-mm-rep 的第二行，把相邻帧同一位置的图块叠起来，就得到 ViViT[[2]](#ref-2)中的 Tubelet。对 $T$ 帧输入，时间、垂直、水平三个方向的步长分别是 $P_t,P_h,P_w$。每块有 $3P_tP_hP_w$ 个分量，投影后的位置数为

::: {.overflow-auto}

$$
N_{\rm video}=\frac T{P_t}\frac H{P_h}\frac W{P_w}.
$$

:::

![图像分块、视频时空块、音频时频特征与量化码本](images/representations.png){#fig-mm-rep}

同样是两帧变成一组，先做三维卷积和先逐帧编码再合并，计算顺序差别很大。前者第一层就能学习帧差，例如给两帧相反符号的权重；后者让单帧特征先经过全部空间层。若最后只取两帧平均，交换两帧次序不会改变均值，组内先后关系只能从其他路径补充。后面的计算案例采用逐帧编码，分别核算编码前后的长度。

### 声音有几种时间尺度

@fig-mm-rep 第三行左上角是时域波形。取一个长度为 $L_w$ 的窗 $w$，每次前移 $R$ 个采样点，得到短时傅里叶变换。再用 Mel 滤波器组 $B$ 汇聚频带能量，取对数压缩动态范围：

::: {.overflow-auto}

$$
\begin{gathered}
X_{n,k}=\sum_{\ell=0}^{L_w-1}x[nR+\ell]w[\ell]e^{-2\pi\mathrm i k\ell/L_w},\\
M_{n,b}=\log\left(\epsilon+\sum_k B_{bk}|X_{n,k}|^2\right).
\end{gathered}
$$

:::

16 kHz 采样、步长 160 点，特征间隔就是 10 ms。25 ms 的分析窗会让相邻帧重叠。同一声短促的提示音可能在几帧里都有能量。按每秒 100 帧、每帧 80 个 Mel 分量计，60 秒给出约 $6000\times80$ 个数。相邻两帧堆叠再投影，得到约 3,000 个音频位置。精确帧数还取决于首尾填充和分块方式。

回答“有没有响声”时，编码器可以把许多音色差异压到相近的表示上。要把一句话以指定声线念出来，解码器还需要基频、强弱、停顿和音色。生成路径常把一小段波形编码成一组可离散预测的声学码。同样称为 Audio Token，声学码的个数、编码帧数和进入 LLM 的行数要分别记录。

### 连续特征、离散码与潜变量

图像编码器输出的连续向量 $z_e$ 可以直接送到下一层。若希望像预测词一样预测图像，可以为它找一个有限词表。VQ-VAE[[3]](#ref-3)学习码本 $C\in\mathbb R^{K\times d_z}$，用最近的码字代替编码向量。@fig-mm-rep 最后一行下方的彩色向量就是候选码字。

::: {.overflow-auto}

$$
k^*=\arg\min_{k}\|z_e-C_k\|_2^2,\qquad z_q=C_{k^*}.
$$

:::

索引 $k^*$ 可以作为分类标签，送给解码器的 $z_q$ 仍然是向量。最近邻选择无法直接求导。训练时可在反向传播中把重建梯度直通编码器，用停止梯度算子 $\operatorname{sg}$ 将另外两项的更新对象分开：

::: {.overflow-auto}

$$
\begin{gathered}
\mathcal L_{\rm VQ}=\mathcal L_{\rm rec}(x,D(z_q))\\
+\|\operatorname{sg}(z_e)-z_q\|^2+\beta\|z_e-\operatorname{sg}(z_q)\|^2.
\end{gathered}
$$

:::

第二项让选中的码字靠近特征，第三项约束编码器输出靠近已选码字。VQGAN[[4]](#ref-4)进一步引入感知损失和局部对抗训练，让高压缩率下的重建保留更多感知细节。另一条路线直接保存连续 Latent $z\in\mathbb R^{h\times w\times c}$，绕开有限码本的选择，生成器需要学习这个连续空间中的分布。

音频 Codec 可以逐级修正量化误差。以 EnCodec[[5]](#ref-5)使用的残差向量量化（RVQ）为例，令 $r_0=z$，第 $j$ 个码本只拟合前面留下的残差：

::: {.overflow-auto}

$$
\begin{gathered}
k_j=\arg\min_k\|r_{j-1}-C^{(j)}_k\|^2,\\
r_j=r_{j-1}-C^{(j)}_{k_j},\\
\hat z=\sum_{j=1}^{J}C^{(j)}_{k_j}=z-r_J.
\end{gathered}
$$

:::

若每秒 50 个编码帧，每帧 8 个索引，码本大小均为 1,024，定长打包的裸码率是 $50\times8\times10=4000$ bit/s。逐个生成要预测 400 个索引，按帧组织则主模型每秒可以只推进 50 次，由帧内模块补码。这样的分工会直接影响语音生成延迟。

### 统一序列的接口

设模态 $m$ 的原始输入为 $X_m$，编码与连接模块合记为 $f_m$。它可以包含查表、编码、重采样和宽度投影。去掉 Batch 维度后，拼接路径的输入写成

::: {.overflow-auto}

$$
\begin{gathered}
Z_m=f_m(X_m)\in\mathbb R^{N_m\times d},\\
Z=\operatorname{Interleave}(Z_{\rm text},Z_{\rm vision},Z_{\rm audio})\in\mathbb R^{S\times d}.
\end{gathered}
$$

:::

按对话与媒体次序交错排列时，$S=\sum_m N_m+N_{\rm special}$。仅有 $Z$ 不足以重建输入的几何关系。还要保留模态标记、时空坐标和可见性掩码。例如，同一秒的提示音和画面可能相隔几百行，下一行却可能是由图像最右列换到下一行最左列的图块。

因此，检查多模态接口时要把三个量分开。$N_m$ 决定有多少位置，$d$ 决定每个位置有多宽，原始坐标说明它来自哪里。统一宽度只解决张量能否相加、拼接和做矩阵乘，语义联系还需要从数据中学习。

## 跨模态语义对齐

给视觉特征的每个通道做一次固定置换，同时反向置换原分类器的权重，图像分类结果完全不变。把置换后的向量交给同一个冻结的 LLM，它收到的内容却变了。两个模型各自在任务上表现良好，仍然缺少一套共同的读写方式。

### CLIP 与 SigLIP 的监督来自哪里

CLIP[[6]](#ref-6)把 $B$ 对图文分别送入两个编码器，经过投影和归一化得到 $\hat v_i,\hat t_j$。@fig-mm-clip 中三张画面和三句描述组成九个配对。绿色对角线是已知配对，蓝色格是批内其余组合。温度 $\tau>0$ 控制相似度差距被放大的程度。

![双编码器与批内图文相似度矩阵](images/contrast.png){#fig-mm-clip}

固定图像 $i$，沿行归一化，得到它匹配第 $j$ 条描述的条件概率。固定描述 $j$，沿列归一化，就能让检索反向进行。两项交叉熵取平均：

::: {.overflow-auto}

$$
\begin{gathered}
s_{ij}=\frac{\hat v_i^\top\hat t_j}{\tau},\\
\mathcal L_{I\to T}=-\frac1B\sum_i\log\frac{\exp s_{ii}}{\sum_j\exp s_{ij}},
\end{gathered}
$$

:::

::: {.overflow-auto}

$$
\begin{gathered}
\mathcal L_{T\to I}=-\frac1B\sum_j\log\frac{\exp s_{jj}}{\sum_i\exp s_{ij}},\\
\mathcal L_{\rm CLIP}=\tfrac12(\mathcal L_{I\to T}+\mathcal L_{T\to I}).
\end{gathered}
$$

:::

若第一行分数为 $(3,1,0)$，正确描述的概率约为 $0.844$。再加入一条得分同为 3 的相近描述，原概率降到 $0.458$ 左右。对行损失求导得到 $(p_{ij}-\mathbf1_{i=j})/B$，新描述会改变这一行所有配对的梯度。批量越大，越容易遇到有价值的难负例，也越可能把语义相同的描述当成负例。

SigLIP[[7]](#ref-7)把问题改写成逐对二分类。令 $y_{ij}$ 在对角线上为 $+1$，其余为 $-1$，加入可学习偏置 $b$，有

::: {.overflow-auto}

$$
\mathcal L_{\rm sig}=\frac1B\sum_{i,j}
\log(1+\exp[-y_{ij}(s_{ij}+b)]).
$$

:::

现在一个配对的损失无需等待整行或整列的分母，可以按块累加。选用跨设备负例仍需交换特征，遍历全部配对仍有 $B^2$ 项。偏置则可以补偿正负样本数的明显差异。两种目标都可以靠“这是一张演示文稿”得到不错的匹配分数，即使右上角的 38 被看成 36。细粒度任务需要另一种监督。

### 从全局匹配到逐位置投影

LLaVA[[8]](#ref-8)保留视觉编码器的图块特征 $V\in\mathbb R^{N_v\times d_v}$，用 $W\in\mathbb R^{d_v\times d}$ 得到 $Z_v=VW$。训练时把图像和问题作为条件，对答案位置计算 $-\sum_j\log p(a_j\mid V,q,a_{<j})$。回答数字出错产生的梯度，由语言层的注意力传回相应视觉位置，再更新投影器。

LLaVA-1.5[[9]](#ref-9)采用带非线性的两层 MLP，可写成 $Z_v=\operatorname{GELU}(VW_1)W_2$。当中间宽度为 $d_p$，两个矩阵共需 $d_vd_p+d_pd$ 个权重。只要每一行独立变换，输入 1,024 行仍会输出 1,024 行。在投影前拼起邻近的四行，才会把行数减到 256，同时把第一层的输入维度增大四倍。

### 用查询提取视觉证据

BLIP-2[[10]](#ref-10)的 Q-Former 在冻结的图像编码器和冻结的 LLM 之间放入一组可学习查询 $Q_0\in\mathbb R^{M\times d_q}$。一次跨注意力的权重矩阵为 $M\times N_v$，每个查询从整幅图像读取一个加权组合：

::: {.overflow-auto}

$$
U=\operatorname{softmax}\left(\frac{(Q_0W_Q)(VW_K)^\top}{\sqrt{d_k}}\right)VW_V.
$$

:::

@fig-mm-qformer 左侧的 Query 经过自注意力相互交换信息，隔层通过 Cross-Attention 读取图像。右侧三个掩码决定训练信号能走哪条路。图文匹配允许双向交流，图像条件文本生成允许文本读取查询和之前的文字，图文对比则隔开两路，防止匹配之前偷看对方。

![Q-Former 的查询路径、训练目标和三种可见性掩码[[10]](#ref-10)](images/qformer.png){#fig-mm-qformer}

第一阶段通过这些目标训练查询提取图文相关信息，第二阶段将查询输出投影到 LLM 的宽度，用条件生成训练语言接口。论文采用 32 个查询。若输入 1,024 个视觉位置，传给 LLM 的行数缩小 32 倍；提取查询时依然需要访问原始特征。让它描述一页幻灯片和让它逐格抄录整张表，对这 32 个位置的容量要求很不同。

Flamingo[[11]](#ref-11)的 Perceiver Resampler 也使用固定数量的潜在查询。它先展平带时间信息的视觉特征，更新时让查询读取视觉特征和潜在向量组成的键值集合，再把结果留给语言层反复读取。至此，对比目标、投影器与查询模块可以出现在同一系统中，分别负责学习相似性、变换通道和控制保留的信息量。

## 多模态融合架构

同一组视觉向量可以留在语言序列之外，供特定层查询；也可以占据语言序列中的一段位置，随每一层更新。两种做法决定了视觉信息从哪一层开始影响文本，以及每层为它付出多少计算。

### Cross-Attention 融合

@fig-mm-fusion 上半部的蓝色向量提供 K、V，绿色文本向量提供 Q。设语言状态 $H\in\mathbb R^{N_t\times d}$，重采样后的视觉记忆 $U\in\mathbb R^{M\times d_u}$。省略归一化与多头拼接，Flamingo 的门控跨注意力残差可写成[[11]](#ref-11)

::: {.overflow-auto}

$$
\begin{gathered}
B=\operatorname{softmax}\left(\frac{HW_Q(UW_K)^\top}{\sqrt{d_k}}+A\right),\\
H'=H+\tanh(\alpha)B\,UW_VW_O.
\end{gathered}
$$

:::

$\alpha$ 从零开始，新增支路初始不改变语言残差。$A$ 规定每段文字能读取哪些媒体。Flamingo 处理图文交错样本时让当前文字直接关注最近的前置图像，来自更早图像的信息仍能经文本自注意力传递。图中省略了 Resampler 和门控前馈层，蓝色位置数对应进入跨注意力的记忆长度。

![视觉记忆独立读取与投影后序列拼接[[11]](#ref-11)[[8]](#ref-8)](images/fusion.png){#fig-mm-fusion width=85%}

每头的跨注意力矩阵有 $N_tM$ 个元素。若有 $L_c$ 层执行跨注意力、每层 $h$ 个头、键和值维度同为 $a$，分数与加权求和约需 $4L_chaN_tM$ FLOPs。视觉记忆可以保持不变，各层的投影参数却可能不同。推理时可以保存每层投影后的 K/V，也可以保留一份 $U$，用重复投影换取容量。

### Token Concatenation 与因果方向

沿 @fig-mm-fusion 的下半部，投影后的视觉向量与文本嵌入直接组成 $H^0=[Z_v;Z_t]$。以全因果掩码为例，视觉在前，文本在后。每个文本位置能读全部图像，图像位置看不到后来的提问。视觉编码器内部已经做过双向交互，因此一个靠前的视觉位置仍可能携带整幅画面的信息。

记 $P(n)=n(n+1)/2$。单层单头的完整因果配对数可以按来源拆开：

::: {.overflow-auto}

$$
P(N_v+N_t)=\underbrace{P(N_v)}_{\text{视觉内部}}
+\underbrace{N_tN_v}_{\text{文本读取视觉}}+
\underbrace{P(N_t)}_{\text{文本内部}}.
$$

:::

令 $M=N_v$，只看读取图像的矩形区域，两种架构的配对数相同。差别出现在拼接后增加的视觉三角区，以及每层都要处理的 $N_v$ 行投影和 FFN。交叉注意力也有额外投影、门控与独立归一化的成本。若图像插在两段文字中间，前面的文字无法看到它，后面的文字才能利用它。改变输入顺序就改变了信息路径。

### 多层视觉特征注入

一个右上角的数字到了视觉编码器末层，可能已经同标题、背景和整页语义混合。只传最后一层，语言模型若想重新分辨字符笔画，只能从这份表示里找。@fig-mm-deep 下半部的三条虚线给中间特征各开了一条通向语言层的路径。

![输入层拼接与多层视觉残差注入[[12]](#ref-12)](images/deepstack.png){#fig-mm-deep width=84%}

Qwen3-VL[[12]](#ref-12)从 ViT 的三个不同深度取特征，分别经专属 Merger 投影，对应加到 LLM 前三层的视觉位置。设 $\mathcal I_v$ 是视觉位置集合，$F_\ell$ 是第 $\ell$ 个语言块，$\ell_j$ 是选取的视觉层，写成

::: {.overflow-auto}

$$
\begin{gathered}
\widetilde H^j=F_j(H^{j-1}),\\
H^j=\widetilde H^j+
\end{gathered}

\operatorname{Scatter}_{\mathcal I_v}\!\left(G_j(V^{\ell_j})\right).
$$

:::

$G_j$ 必须按相同的空间合并规则输出 $N_v\times d$，Scatter 在文本位置填零。加法之后，下一层的文本查询可以读到更新过的视觉状态。若一次保留三份 BF16 投影结果，$N_v=15360,d=6144$ 时共占 $3\times15360\times6144\times2=540$ MiB。按层消费后释放可以缩短其驻留时间。序列长度从头到尾没有增加。

Qwen3-VL 报告表 12[[12]](#ref-12) 使用内部 15B-A2B 模型，预训练 2,000 亿 Token 后直接评测，平均分从 74.7 到 76.0，InfoVQA 从 71.9 到 74.2，DocVQA 从 89.5 到 91.1，TVQA 则从 80.6 到 80.5。文档任务的变化符合细粒度信息更易读取的解释，单项结果也提示我们需要按任务验证收益。

下面把视觉和文本都缩到 4 个位置。因果拼接有 $10+16+10=36$ 对，切换到交叉注意力，文本侧只计算 $10+16=26$ 对。再切到 DeepStack，观察额外注入的 12 行向量有没有在矩阵里增加新列。这里按完整可见性计数，尚未施加稀疏选择。

<iframe src="images/lab.html#fusion" title="不同融合方式的注意力矩阵" width="100%" height="680" style="display:block;border:0" loading="lazy"></iframe>

### Early Fusion 与模态专属计算

拼接描述一次前向的输入形式，Early Fusion 还涉及训练阶段。Chameleon[[13]](#ref-13)将图像码与文本放进交错序列，在预训练阶段学习跨模态条件分布。Emu3[[14]](#ref-14)把这个思路扩展到视频。图像可以出现在上下文里，也可以成为需要预测的后续内容。训练时哪些位置计算损失，决定模型有没有机会学习生成这些模态。

共享一张注意力矩阵，也可以让各模态拥有自己的参数。Mixture-of-Transformers（MoT）[[15]](#ref-15)按位置的模态 $m_i$ 选用归一化、注意力投影和 FFN。以单头为例，

::: {.overflow-auto}

$$
\begin{gathered}
q_i=h_iW_Q^{(m_i)},\quad k_j=h_jW_K^{(m_j)},\\
v_j=h_jW_V^{(m_j)},\quad b_{ij}=q_ik_j^\top/\sqrt{d_k},\\
o_i=\sum_{j\in\mathcal A(i)}\frac{e^{b_{ij}}}{\sum_{u\in\mathcal A(i)}e^{b_{iu}}}v_j.
\end{gathered}
$$

:::

不同投影的结果要满足点积和聚合所需的维度约束，还要经共同训练建立可比较的分数尺度。实现时可按模态聚集行做矩阵乘，再恢复原始位置计算注意力。与第 1.6 节按内容学习 Top-k 路由的 MoE 相比，这里的分组依据可以在进入层前确定。图像行数远多于文本时，两个分支的矩阵规模会明显失衡。

::: {.overflow-auto}

| 观察角度 | 独立视觉记忆 | 输入拼接 | DeepStack | 模态专属 MoT |
|---|---|---|---|---|
| 信息在哪里相遇 | 指定跨注意力层 | 第一层起 | 输入及若干中间层 | 共享注意力处 |
| 哪些位置进入语言主干 | 文本 | 图文 | 图文 | 按序列组织的各模态 |
| 额外参数 | 重采样、跨注意力 | 输入投影 | 多组 Merger | 专属投影、归一化与 FFN |
| 主要变量 | 查询数与插入频率 | 序列长度与掩码 | 层间特征的留存 | 模态比例与参数复用 |

:::

这几列可以组合。例如把图文拼在一起做原生预训练，同时让视觉和文字使用各自的 FFN。理解一个模型时，先画出可见的键，再标出产生这些键的参数和所在层，就能区分“增加观察位置”“增加特征来源”和“增加专属参数”三种变化。

## 高分辨率与长视频建模

会议录像里的大部分画面几乎不动，右上角的两个数字却可能在几百毫秒内变化。提高分辨率有助于读字，提高采样率有助于定位变化，两者会相乘。如何分配观察预算，取决于问题需要哪一种证据。

### 从固定画布到动态分辨率

把 $1792\times896$ 的宽屏直接缩放到 $448\times448$，水平与垂直缩放倍率不同。保持长宽比并补成方形，实际画面只有 $448\times224$，一半位置可能用于填充。宽度仅 12 像素的笔画区域缩到 3 像素，后续再增加语言层数，很难恢复已经丢掉的边缘。

@fig-mm-resolution 左下是原始 AnyRes 的局部切片和全局缩略图，左上把切片从 $2\times2$ 加到 $3\times3$，并允许编码后插值控制送入 LLM 的位置数。LLaVA-NeXT[[16]](#ref-16)讨论了这类阈值插值。InternVL 2.5[[17]](#ref-17)也采用按宽高比选网格、组合局部块与缩略图的策略。全局视图保留版面关系，局部块给小字留下更多像素。

![动态切图与原生动态分辨率的编码路径[[16]](#ref-16)[[18]](#ref-18)](images/resolution.png){#fig-mm-resolution}

若每块 $448\times448$，经 $14\times14$ 分块和 $2\times2$ 合并后保留 256 行，四块加缩略图是 1,280 行，九块加缩略图是 2,560 行。把九块拼成的 $48\times48$ 特征图插值到 $32\times32$，再加缩略图，送入 LLM 的长度又回到 1,280。多算的五个局部视图已经经过编码器，节约的是下游计算。

右侧的 Qwen2-VL[[18]](#ref-18)允许不同长宽的图像产生不同大小的网格。图中保留原图尺寸的示意对应无需额外缩放的输入，实际处理还会按像素上下限和网格倍数调整尺寸。若以 $28$ 像素为合并后的有效步长，$896\times448$ 得到 $32\times16=512$ 行。相同面积换成竖屏，行数不变，二维位置必须随之改变。

### 帧率、时间跨度和事件遗漏

对时长 $D$ 秒的录像以 $f$ FPS 采样，约得到 $T=Df$ 帧。时间分组 $P_t$ 决定每组覆盖的采样时隙，名义间隔是 $P_t/f$ 秒。2 FPS 下每两帧成组，组间隔一秒，组内两个采样点相距半秒。一秒里发生的所有变化并不会自动写入该组。

Qwen2.5-VL[[19]](#ref-19)用动态 FPS 训练模型适应不同采样密度，并把时间坐标与绝对时间对齐。另一种动态策略是根据场景变化重新分配采样点。前者让同一段视频可用多种时间尺度读取，后者需要某种廉价信号先发现候选事件。若检测器只看整幅画面的平均差异，角落里改变的数字很容易被淹没。

在下面的四秒片段中，默认事件位于 $(1.15,1.35)$ 秒。均匀取 8 帧，最近两帧是 1.0 和 1.5 秒。把其中四个名额移到一个滞后 100 ms 的检测峰值附近，会有两帧落在区间内。把事件缩短到 100 ms，再移动中心，比较两条时间线上没有覆盖的区域。

<iframe src="images/lab.html#sampling" title="均匀采样与变化驱动采样" width="100%" height="680" style="display:block;border:0" loading="lazy"></iframe>

如果编码器接收 $G$ 个时间组、每组 $R$ 个空间位置，完整时空注意力每头需要 $(GR)^2$ 对。按 ViViT 的分解思路[[2]](#ref-2)，先在组内做空间注意力，再在同一网格位置沿时间做注意力，需要 $GR^2+RG^2$ 对。取 $G=60,R=256$，两者分别为 235,929,600 和 4,853,760。后者通过两次交互传递跨帧跨位置的信息。移动中的物体可能跨过多个网格，固定坐标的时间注意力还需要空间层协助跟踪。

### MRoPE 与显式时间戳

把时空坐标 $(t,h,w)$ 展平成一个整数 $tHW+hW+w$ 后，下一行正下方的邻居距离变成 $W$。宽度一变，相同的垂直位移就有了不同的一维距离。多模态旋转位置编码（MRoPE）[[18]](#ref-18)将旋转通道分给三个轴。对第 $k$ 对分量指定轴 $a(k)$ 和角频率 $\omega_k$，位置 $i$ 的旋转角写成 $\theta_{ik}=\omega_k p_{i,a(k)}$。旋转后的点积为

::: {.overflow-auto}

$$
\begin{gathered}
(R(\theta_{ik})q_{ik})^\top R(\theta_{jk})k_{jk}\\
=q_{ik}^\top R\!\left(\omega_k[p_{j,a(k)}-p_{i,a(k)}]\right)k_{jk}.
\end{gathered}
$$

:::

同一帧左右移动只改变宽度分量，同一位置跨帧只改变时间分量。文本让三轴一同递增，就能沿用一维次序。若频率按通道从高到低排列，再连续分给三个轴，三个轴获得的高低频范围并不对称。Qwen3-VL 的 Interleaved MRoPE[[12]](#ref-12)交错安排各轴的频率分量，使每个轴都能使用不同尺度的变化。

再看 10 秒处的一帧。1 FPS 下它可能是第 10 号样本，4 FPS 下则是第 40 号。按绝对时间映射旋转位置能消除这种差异，但长视频里位置数值会很大，稀疏采样又造成很大的跳跃。Qwen3-VL 为帧组加入显式文本时间戳[[12]](#ref-12)，让模型直接读到时间。时间戳本身占用上下文，精确到小数位的标记也无法补出未采到的画面。

### 压缩发生在哪一层

考虑同一段 120 帧视频。少取一半帧，会连逐帧 ViT 的工作一起省掉。在 ViT 之后把每帧位置数减半，前端成本保持不变。在第 20 个语言块之后才裁剪，前 20 层已经处理了完整序列。比较压缩率时，必须同时写出从哪一层开始生效。

::: {.overflow-auto}

| 位置 | 操作 | 后续少算的对象 | 最容易损失的证据 |
|---|---|---|---|
| 输入前 | 调整帧率、分辨率 | 全部后序模块的输入 | 短事件、小字 |
| 视觉编码器内 | 邻域池化、相似位置合并 | 剩余视觉层及主干的行 | 纹理和边界 |
| 模态连接层 | 查询重采样、空间合并 | 主干输入与缓存 | 大量独立细节 |
| LLM 内部 | 按问题相关性裁剪 | 后续层的行与交互 | 后面才会用到的区域 |
| 跨时间或模态 | 重复帧去重、音视频联合选择 | 重复描述同一事件的位置 | 细微变化与相互矛盾的线索 |

:::

ToMe[[20]](#ref-20)在视觉 Transformer 内按相似度匹配并合并 Token。若两行分别代表 $s_i,s_j$ 个原始位置，加权均值 $(s_ix_i+s_jx_j)/(s_i+s_j)$ 可以保持合并前的总和统计。FastV[[21]](#ref-21)利用早期语言层注意力筛选视觉位置，保留的行可以维持原始向量，被丢弃的行失去后续独立参与的机会。每个样本保留数不同，批量执行还要处理变长张量。

ReMo[[22]](#ref-22)考察视觉信息能否由其他位置或模态承载。OmniPack[[23]](#ref-23)在进入 LLM 前压缩结构性冗余，进入后再按问题细化音视频证据。提示音与翻页常常一起出现，但本例偏偏要检查两者是否同步。若压缩器把“通常同时发生”当作“可以相互替代”，恰好会删掉最值得检查的反例。

第 1.4 节的稀疏注意力改变每个 Query 读取哪些 Key。即使一个位置本轮没被选中，下轮仍可能用到它。序列压缩则改变后面还有多少行可供选择。两种策略可以叠加，保存的状态量需要按压缩发生的位置逐层相加。

### 从离线录像到持续感知

离线读取可以先扫过全片，找到翻页时刻，再回到原视频高密度补采。在线输入到达第 20 秒时，未来的画面还不存在。可行的组织方式是保留近期高分辨率帧、较早的低频摘要以及指向源媒体的时间索引。若只留下摘要，之后的问题再要求读旧画面上的小字，模型就失去了回看的依据。

设每秒进入 $r$ 个视觉位置，高精度窗口为 $W$ 秒，窗口外每秒留 $r_s$ 个摘要位置。经过 $D$ 秒，视觉长度近似为

::: {.overflow-auto}

$$
N(D)=r\min(D,W)+r_s\max(D-W,0).
$$

:::

取 $r=256,W=10,r_s=16,D=60$，共 3,360 个位置，低于全量的 15,360。只要 $r_s>0$，长期状态仍在增长。要维持固定容量，还需淘汰旧摘要或将它们移出活动上下文。若模型已用旧视觉状态计算出后面的文本 KV，直接替换旧图也不会自动重算那些文本状态。

## 多模态理解与推理

现在回到提示音响起的那一刻。识别数字只完成了第一步，回答“已经变成了吗”还要说明读的是哪个区域、对应哪个时刻，以及先后关系是否能由现有观测确定。

### 从感知到时空定位

分类、Caption、OCR 与 VQA 可以分别给出“演示文稿”“正在翻页”“38”和问题的简短答案。Spatial Grounding 进一步把“右上角”落实到一个点、矩形或区域掩码。以宽 1,792、高 896 的画面为例，归一化框 $(0.75,0,1,0.25)$ 对应横向 $[1344,1792)$、纵向 $[0,224)$。若先做了缩放和补边，映射回源图时应先减去偏移，再除以缩放倍率。

Temporal Grounding 给出事件的时间区间。设 12.0 秒最后一次读到 36，12.5 秒第一次读到 38，且期间只有一次切换，则 $t_v\in(12.0,12.5]$。若提示音起点 $t_a=12.3$ 秒，$t_v-t_a\in(-0.3,0.2]$。这个区间跨过零，不能从两帧判断谁先发生。把最近的一帧当成事件发生时刻，会把采样误差误写成确定的先后关系。

### 让新的观察改变结论

多模态 Chain-of-Thought 可以把问题拆成定位页码、读相邻帧、对齐声学时间和比较区间几个子问题。推理步骤之间最有用的中间结果是能再次检查的证据，如带源时间的裁剪框和数字。若音视频时钟各自有误差 $\epsilon_v,\epsilon_a$，时间差区间的两端还应各向外扩展 $\epsilon_v+\epsilon_a$。即使时间关系已经确定，先后也不足以证明提示音触发了翻页。

Thinking with Images 进一步把观察操作放进推理过程。S1-VL[[24]](#ref-24)让模型在受控环境中生成并执行图像处理代码，读取新图后继续判断。对录像可以把这一过程写成“选择时间与区域、从原始媒体取回局部、重新编码、更新证据”。下面的代码把原始帧坐标和时间一起保留，输入帧按 NumPy 的高、宽、通道排列。

```python
def revisit(frames, start=12.0, stop=12.5):
    for timestamp, image in frames:
        if start <= timestamp <= stop:
            h, w = image.shape[:2]
            x0, y1 = 3 * w // 4, h // 4
            yield timestamp, (x0, 0, w, y1), image[:y1, x0:w]
```

原片若保留 20 FPS，回看半秒只需检查含两端在内的 11 帧。每个 $448\times224$ 裁剪框在有效步长 28 下有 128 个位置，逐帧读取共增加 1,408 行。若补采发现 12.20 秒仍为 36、12.25 秒已为 38，且音视频时钟同步，切换至少比提示音早 50 ms。此时可以回答“是，提示音响起前已经变成 38”。如果只剩最初两幅缩略图，对它们做插值无法得到这个结论。

在下面的合成录像里，实际翻页时刻固定在 12.235 秒。先把回看帧率降到 2 FPS，再调回 20 FPS，观察橙色的切换区间如何收窄。保持 20 FPS，把两路时钟误差之和增至 60 ms，原先足够的 50 ms 余量就会被耗尽。实验假定每帧都能正确读出页码，单独考察时间不确定性。

<iframe src="images/lab.html#revisit" title="回看帧率、音视频时钟误差与证据区间" width="100%" height="680" style="display:block;border:0" loading="lazy"></iframe>

这个闭环改变了推理负载。一次 Prefill 后的连续文本 Decode 中间，插入了一次媒体读取、视觉编码和增量 Prefill。保留旧前缀并追加新证据时，新行需要访问前缀，旧行无需重新编码。把新图插回最初的问题前面，则会改变后面位置的可见上下文。

## 理解与生成统一架构

“把右上角的数字读出来”和“把这页幻灯片重新画出来”可以使用同一张输入图，训练目标却相差很远。读数时字体、背景和光照可以变化，重画时这些差异恰好属于需要恢复的内容。能共享到哪一层，取决于这些信息何时被压缩、还可以从哪里取回。

### 统一离散 Token 与下一位置预测

把文字和视觉码放在同一个离散序列里，用边界符标出图像的开始与结束。若 $z_i$ 表示第 $i$ 个符号，整段样本的概率按链式法则展开为

::: {.overflow-auto}

$$
\begin{gathered}
p(z_{1:N})=\prod_{i=1}^{N}p_\theta(z_i\mid z_{<i}),\\
\mathcal L_{\rm AR}=-\sum_{i\in\mathcal T}\log p_\theta(z_i\mid z_{<i}).
\end{gathered}
$$

:::

$\mathcal T$ 是参与监督的位置集合。若训练样本按“图、文”排列，模型学习根据图像续写描述；按“文、图”排列，模型就要预测视觉码。Chameleon[[13]](#ref-13)采用图文混合的早期融合。Emu3[[14]](#ref-14)及其后续发表的研究[[25]](#ref-25)把图片、视频和文本都组织成下一位置预测任务。

![Emu3 的离散输入、共享预测与分模态解码[[14]](#ref-14)](images/emu.png){#fig-mm-emu width=70%}

从 @fig-mm-emu 下方沿箭头向上，Tokenize 把媒体映射成符号，绿色的 Transformer 只负责预测后继符号。上方的 Detokenize 仍要区分视觉解码和文本还原。给定 $32\times32$ 的视觉码网格，逐码生成一张图需要 1,024 次条件预测，忽略边界符。训练可用已知真值并行计算所有位置的损失，推理的第 1,024 个码依赖之前已经采样的结果。

这种路线把不同模态的损失写成相同形式，却保留了两种不同的误差来源。把真实图像直接编码再解码，可以测量视觉分词器带来的重建损失；给定同一条件改用模型采样，才会进一步引入预测误差。若真实码重建的页码已经模糊，增加自回归模型的参数无法从这组码中推断出唯一的原图。

### Janus 的双视觉路径

Janus 系列把“看图时保留什么”和“生成时预测什么”分开。@fig-mm-janus 左侧的 Janus-Pro[[26]](#ref-26)用 SigLIP 视觉编码器提取语义特征，经适配后和指令一起送入 Transformer，输出语言分布。右侧生成分支用 VQ 分词器把目标图像转换成离散标签，图像码经另一套嵌入和适配器进入同一主干。

![Janus-Pro 的理解编码器、生成编码器和共享自回归主干[[26]](#ref-26)](images/janus.png){#fig-mm-janus}

右下角的目标图像主要解释训练时标签与历史码从哪里来。实际文生图从文本条件和图像起始符出发，采样第一个图像码，将它重新嵌入以预测下一个码，最后才由图像解码器重建像素。模型无需在推理前拿到想要生成的原图。

设共享隐藏状态宽度为 $d$，文本词表和视觉码本大小分别为 $V_t,K$，可以分别用 $W_t\in\mathbb R^{d\times V_t}$ 和 $W_g\in\mathbb R^{d\times K}$ 做分类。当前任务只需要其中一个头。解耦带来了额外的视觉参数，也让理解用的 Patch 尺寸和生成用的码网格可以独立调整。

### 文本自回归与图像连续生成

Transfusion[[27]](#ref-27)保留文本的离散预测，把图像表示成连续 Latent 分块。@fig-mm-transfusion 中蓝框标出文字及边界符，图像区域对应一整块待去噪向量。每一轮去噪把这一块一起送进网络，图像内部任意两个位置可以交换信息。

![Transfusion 交错序列中的离散预测和连续图像更新[[27]](#ref-27)](images/transfusion.png){#fig-mm-transfusion}

把序列写成前文 $A$、当前图像 $B$ 和后文 $C$。令 $L_n$ 表示含对角线的下三角可见矩阵，$\mathbf1$ 表示整个矩形可见，行是 Query，列是 Key。一个块级掩码为

::: {.overflow-auto}

$$
\mathcal M=
\begin{pmatrix}
 L_{|A|}&0&0\\
 \mathbf1&\mathbf1&0\\
 \mathbf1&\mathbf1&L_{|C|}
\end{pmatrix}.
$$

:::

中间一行允许图像读取全部前文和同一噪声时刻的其他图块，不能读取后文。后文可以描述已经完成的图像。回到融合实验，选择“图像块双向”，4 个图像位置会比因果三角区多出 $4\times3/2=6$ 对。若把后面的答案也开放给图像，前面的特征就可能在训练时泄漏答案。

推理到图像起始符时，模型先创建一块噪声，重复预测并更新，直至得到可以解码的 Latent，再恢复文本生成。固定前文在掩码下不依赖图像，可复用其状态；图像块每一轮都在变化，不能沿用上一轮未经更新的 K/V。相对于串行生成 1,024 个码，这里把串行依赖移到求解步之间，单步要并行更新大批位置。

### 生成目标与参数共享可以分别设计

Show-o2[[28]](#ref-28)通过两条路径融合视觉语义和低层特征，在语言头做自回归建模，在连续分支做 Flow Matching。BAGEL[[29]](#ref-29)让理解专家和生成专家采用各自的 Transformer 参数，在各层共享自注意力交互，文本用下一位置预测，图像用 Rectified Flow。前者要解决不同层次的特征怎样汇合，后者还把两类计算分配给不同的参数组。

沿用第 1.8 节的直线路径，令 $x_0$ 为噪声，$x_1$ 为目标 Latent，$x_t=(1-t)x_0+tx_1$，则速度为 $x_1-x_0$。给定上下文 $c$，可以写出一个用于比较架构的多目标例子：

::: {.overflow-auto}

$$
\begin{aligned}
\mathcal L_{\rm Flow}
 &=\mathbb E_{t,x_0,x_1}\|v_\theta(x_t,t,c)-(x_1-x_0)\|^2,\\
\mathcal L
 &=\lambda_{\rm text}\mathcal L_{\rm AR}
 +\lambda_{\rm vision}\mathcal L_{\rm Flow}
 +\lambda_{\rm audio}\mathcal L_{\rm audio}.
\end{aligned}
$$

:::

这里的音频项可以是逐码本交叉熵，扩散分支也可以换成噪声预测。这个表达式只说明多种目标如何共同训练。若每幅图有上千个位置，文本答案只有十几个词，直接把所有位置的损失相加，图像分辨率就会改变各任务的相对权重。按模态分别取均值后加权、按全序列统一取均值，会得到不同的训练信号。

### 从听懂问题到流式说出答案

一种语音问答链路先做语音识别，把转写文本送给 LLM，再合成声音。若转写结果只留词句，提示音、说话人的语气、说话与翻页的相对时间都可能在语言推理前丢失。Qwen2.5-Omni[[30]](#ref-30)把音视频信息按时间组织，Thinker 同时感知多种输入并生成文本，Talker 接收中间表示生成语音码，波形合成使用滑动窗口分块 DiT。

沿 @fig-mm-omni 的底部向上看，Qwen3-Omni[[31]](#ref-31)的视觉编码器和音频编码器 AuT 提供了两路连续输入。Thinker 的中间状态连到 Talker，文字回答还可以继续输出。右上角的矩阵沿横向推进声学帧，纵向堆叠同一帧的多个码本。Talker 先给出当前帧的首码，较小的 MTP 模块补齐残差码，再由只依赖左侧上下文的卷积解码器增量合成波形。

![Qwen3-Omni 的 Thinker、Talker、帧内多码本预测与流式波形解码[[31]](#ref-31)](images/omni.png){#fig-mm-omni width=80%}

把第 $u$ 帧的 $J$ 个码写成 $c_{u,1:J}$，把此刻已经可用的语义条件记作 $h_{\le a(u)}$。一种符合这种分工的条件分解为

::: {.overflow-auto}

$$
\begin{gathered}
p(c_{u,1:J}\mid c_{<u},h_{\le a(u)})\\
=p(c_{u,1}\mid c_{<u},h_{\le a(u)})\\
\times\prod_{j=2}^J p(c_{u,j}\mid c_{u,<j},g_u),
\end{gathered}
$$

:::

其中 $g_u$ 汇总 Talker 的历史与当前语义条件。Transformers v4.57.1 的实现[[32]](#ref-32)在首码之后调用 `code_predictor.generate`，新增码数为 `num_code_groups - 1`。同一帧里仍有小模型的预测依赖。评估首包时间要覆盖补码和波形合成，不能只测 Talker 的第一步。

Qwen3.5-Omni[[33]](#ref-33)在 Thinker 和 Talker 中都采用混合注意力 MoE。第 1.5 节的状态更新方式决定长序列历史怎样保留，第 1.6 节的专家选择决定当前行用哪些参数，两个维度可以分别变化。Qwen3.8-Omni-Flash 的报告[[34]](#ref-34)进一步讨论原生多模态联合训练和百万 Token 上下文。上下文上限回答“一次能放多少”，持续交互还要看每秒消费多少音视频、能否按时送出下一帧声音。

从输出接口看，能读图、听音、看视频并输出文本与语音，已经构成一类全模态交互。要输出视频，还需检查模型有没有视频预测目标、生成头和从潜变量还原视频帧的解码器。仅凭 Omni 名称推不出任意模态之间都能互相生成。

## 多模态模型计算分析

把前面的会议问答落到 LLMSys-500B-A40 上，沿原始帧、视觉编码、连接层、Backbone、生成头依次核算。先关闭音轨，复算只看录像的基线，再接入音频完成原问题。所有结果都是单请求的逻辑量，不能直接换算成设备实测时延。

### 独立模块与输入长度

按全书 V1.2，Backbone 有 501,384,950,784 个参数，激活参数口径为 39,340,422,144，另有 80B N-gram 表。LLMSys-Omni 配置中的独立扩展合计 7,059,866,112 个已知参数，包括视觉编码器、视觉投影、时间模块、音频编码和投影、Talker 与条件投影。Codec 解码器和图像生成器尚未定参，视频 DiT 单独计量。

基准输入取 60 秒、每秒 2 帧，每帧 $448\times448$，空间 Patch 为 14，空间合并边长为 2，文本为 1,024 个位置。独立扩展配置默认时间合并为 1，本例将 $P_t$ 设为 2，在逐帧 ViT 后对同一空间位置做两帧均值，作为时间分组的教学实现。它与前面 Tubelet 的输出长度相同，编码成本不同。暂不启用独立 16 层时间模块，也不计边界符、时间戳和填充以外的特殊位置。

::: {.overflow-auto}

$$
\begin{aligned}
N_{\rm raw}&=120\times32\times32=122{,}880,\\
N_v&=\frac{60\times2}{2}
 \times\left(\frac{448}{14\times2}\right)^2\\
&=15{,}360,\\
S&=N_v+1024=16{,}384.
\end{aligned}
$$

:::

视觉位置占 $93.75\%$。一般地，设空间合并边长为 $m$，音频特征帧数为 $F_a$，每两帧堆叠，非整除时对各轴补齐。下面的函数同时保留原始图块数和主干长度，避免用合并后的行数估算整个视觉编码器。

```python
from math import ceil

def positions(height, width, frames, text=1024, mel=0, merge=2, temporal=2):
    h, w = ceil(height / 14), ceil(width / 14)
    raw = frames * h * w
    video = ceil(frames / temporal) * ceil(h / merge) * ceil(w / merge)
    return raw, video, text + video + ceil(mel / 2)

assert positions(448, 448, 120) == (122880, 15360, 16384)
```

把 $P_t$ 调回 1，视频变为 30,720 行，逐帧编码器仍处理 122,880 个图块。把 $P_t$ 恢复为 2 并加入每秒 100 帧的 Mel 特征，主干长度变为 19,384。这个工作点才同时含有提示音和翻页画面。本例只对文本查 N-gram 表并执行融合投影，媒体边界重新开始文本历史。全书 W09 对整条混合序列关闭这一路径，两者相差 1,024 次查询和投影。

### 视觉编码与连接层的计算量

设逐帧空间位置数为 $R$，视觉层数 $L_v$、宽度 $d_v$、SwiGLU 中间宽度 $f_v$。每层 Q、K、V 和输出投影有 $4d_v^2$ 个矩阵权重，前馈三块矩阵有 $3d_vf_v$ 个权重。注意力的分数与加权求和各需 $2R^2d_v$ FLOPs。令一次乘加计两次运算，$T$ 帧的逐帧全注意力前向近似为

::: {.overflow-auto}

$$
\begin{gathered}
W_v=4d_v^2+3d_vf_v,\\
F_{\rm ViT}=2TR(3P^2d_v)\\
+TL_v(2RW_v+4R^2d_v).
\end{gathered}
$$

:::

代入 $T=120,R=1024,L_v=32,d_v=2048,f_v=8192$，得到约 561.047 TFLOPs。若一次保留一层全部 BF16 输出，仅这份 $[120,1024,2048]$ 的张量就占 480 MiB。逐帧分批可以降低同时驻留量。若改成全视频联合注意力，平方项中的 $TR^2$ 会变成 $(TR)^2$，本例的注意力部分扩大 120 倍。

时间均值后拼起 $m\times m$ 个邻居，经过 $m^2d_v\to d_p\to d$ 两层投影。取 $d_p=4096,d=6144$，有

::: {.overflow-auto}

$$
\begin{gathered}
F_{\rm proj}=2N_v(m^2d_vd_p+d_pd)\\
=2\times15360\times58{,}720{,}256\\
\approx1.804\ {\rm TFLOPs}.
\end{gathered}
$$

:::

当网格整除，增大 $m$ 使 $N_v$ 按 $1/m^2$ 缩小，第一项却因输入变宽而保持不变，第二项才按行数下降。切换合并倍率意味着要有相应宽度的投影权重。若接入音频，以 3,000 个堆叠帧、24 层、宽度 1,536、中间宽度 6,144 的全注意力编码器估算，计入 $160\to1536$ 输入和 $1536\to6144$ 输出投影，约增加 6.821 TFLOPs。流式分块时要按实际可见窗口重算平方项。

### 稀疏 Prefill 的两种配对数

LLMSys-500B-A40 的 48 层均用 DSA，每 4 层共享一次索引选择，12 个 Indexer 分别对完整可见前缀评分。位置 $i$ 只让主注意力读取 $\min(i,K)$ 项，$K=2048$。令 $k=\min(S,K)$，把前 $k$ 行三角形与剩余矩形相加：

::: {.overflow-auto}

$$
\begin{gathered}
P(S)=\frac{S(S+1)}2,\\
J(S)=\sum_{i=1}^S\min(i,K)\\=\frac{k(k+1)}2+(S-k)k.
\end{gathered}
$$

:::

基线上每个主注意力层有 $J=31{,}458{,}304$ 对，每个索引层有 $P=134{,}225{,}920$ 对。Prefill 采用展开表示，64 个头，非旋转键宽 128、旋转宽 64、值宽 128。每个 Indexer 有 32 个 128 维查询头。分别计入层数：

::: {.overflow-auto}

$$
\begin{aligned}
F_{\rm attn}&=48\times 2\times64(128+64+128)J(S),\\
F_{\rm index}&=12\times 2\times32\times128\,P(S).
\end{aligned}
$$

:::

矩阵项还包括 Q/KV 投影、输出投影、Router、每层 16 个路由专家和 1 个共享专家，以及实际运行的索引投影。对每个位置，去掉查表、归一化、路由修正偏置、N-gram 投影及输出头，矩阵权重数为

::: {.overflow-auto}

$$
\begin{aligned}
W_{\rm row}={}&48\big[(100010496-2048-512)\\
 &+6144\times256+17\times40108032\big]\\
 &+12(9371904-256)\\
={}&37{,}716{,}492{,}288.
\end{aligned}
$$

:::

因此主体矩阵乘为 $2SW_{\rm row}$，另加 $2\times1024\times2048\times6144$ 的文本融合和最后一个位置的 $2\times6144\times131072$ 输出头。激活参数中含完整输入词嵌入，直接套用两倍激活参数乘序列长度会把查表误算成矩阵乘。

::: {.overflow-auto}

| 工作点 | 主体矩阵与文本融合 | 主注意力 | Indexer 评分 | 主干合计，含末位输出头 |
|---|---:|---:|---:|---:|
| 仅视频与文本，16,384 行 | 1,235.920 TFLOPs | 61.850 TFLOPs | 13.195 TFLOPs | 1.311 PFLOPs |
| 加入音频，19,384 行 | 1,462.219 TFLOPs | 73.929 TFLOPs | 18.469 TFLOPs | 1.555 PFLOPs |

:::

两行均未计 Softmax、Top-k、逐元素运算、通信及设备填充。随着 $S$ 增长，$J$ 趋向线性，$P$ 仍按平方增长。令 $F_{\rm index}\ge F_{\rm attn}$，约去系数得到 $P(S)\ge20J(S)$，首次成立在 $S=80{,}883$。这个交点只比较两种注意力相关算术，不能据此断言索引器已占整机主要时间。

### 常驻缓存与一次读取

DSA 保存的是每个原始位置的潜向量和旋转分量。48 层主 KV 各留 $512+64$ 个元素，12 个独立 Indexer 各留 128 个键元素。Batch 为 1，BF16 每元素 2 字节，则

::: {.overflow-auto}

$$
\begin{gathered}
C_{\rm main}=2S\times48\times576,\\
C_{\rm index}=2S\times12\times128.
\end{gathered}
$$

:::

每行增加 54 KiB 主 KV 和 3 KiB 索引。视频的 15,360 行分别增加 **0.791 GiB 和 0.044 GiB**，加上文本共 0.890625 GiB。接入 3,000 行音频后总计约 1.054 GiB。这里只计逻辑状态，未含分页碎片、副本、临时索引、编码中间量及生成时新增状态。

下面保持 60 秒、2 FPS、两帧一组和 $2\times2$ 合并。把边长从 224 调到 448、896、1,344，视频行数依次为 3,840、15,360、61,440、138,240。观察 896 到 1,344 之间主注意力和评分的大小关系，再把空间合并边长调到 4，检查 ViT 的计算是否跟着下降。

<iframe src="images/lab.html#budget" title="多模态输入、Prefill 与主 KV 和 Indexer Cache 计算器" width="100%" height="680" style="display:block;border:0" loading="lazy"></iframe>

生成第一个答案 Token 的分布已经由末位输出头给出。再向前推进一个位置，按已有 16,384 行计算，理想情况下主 KV 只需读取 $2048\times54$ KiB，即 108 MiB；完整扫描索引键还要 $16384\times3$ KiB，即 48 MiB。下一次请求的 Top-k 集合可以完全不同，所以保存空间仍需覆盖所有位置。这里按选中向量每层只读一次估算，未计写入、新位置和任何实际访存放大。

Decode 默认在潜空间计算，每对用 $2\times64(2\times512+64)$ FLOPs，每层每个查询另计 $2\times64\times512(128+128)$ 的等价变换，替代显式 KV 上投影。包括索引评分、专家、输出头与当前文本融合，推进一次约 92.37 GFLOPs。若改为回看 11 个裁剪帧，一次追加 1,408 行的主注意力对数为 $1408\times2048$，评分对数则为 $1408\times16384+P(1408)$。按展开 Prefill 对旧前缀重新做一次 KV 上投影，增量主干约 127.44 TFLOPs，另计裁剪图的编码。

### 语音实时率与视频迭代生成

文本解码每次新增一行。语音生成要满足播放进度。以 Qwen3-Omni 报告的 12.5 Hz 声学帧率[[31]](#ref-31)为例，一帧代表 80 ms。若主码预测、残差补码和合成串行耗时总和为 $t_f$，准备时间为 $t_0$，则首帧在 $t_0+t_f$ 就绪，$n$ 帧的总实时率为

::: {.overflow-auto}

$$
\begin{gathered}
\operatorname{RTF}(n)=\frac{t_0+nt_f}{80n},\\
\operatorname{RTF}_{\infty}=\frac{t_f}{80},
\end{gathered}
$$

:::

其中时间统一用 ms。$t_0=200,t_f=60$ 时首帧需要 260 ms，四秒语音共 50 帧，末帧在 3.2 秒就绪。若 $t_f$ 增至 100 ms，即使第一帧很快到达，持续输出仍会每帧落后 20 ms。并行流水的稳态间隔应换成实际瓶颈阶段的服务间隔。

若用户要求重现一段五秒动画，连续视频生成又换了一种计算组织。取独立 LLMSys-Video 的 $1280\times720$、24 FPS、5 秒案例。VAE 时间压缩 4 倍、空间各 8 倍，再做 $1\times2\times2$ Patch，得到 $30\times45\times80=108{,}000$ 个视频位置。每轮拼入 256 个条件位置，总长 $N=108{,}256$。

40 层 DiT 采用全注意力，宽度 $d=6144$、前馈宽度 $3d$，每层矩阵参数为 $4d^2+9d^2=13d^2$。设 $U$ 为去噪步数乘引导分支数，则两项主要计算为

::: {.overflow-auto}

$$
\begin{gathered}
F_{\rm linear}=2U\times40\times13d^2N,\\
F_{\rm joint}=4U\times40\times dN^2.
\end{gathered}
$$

:::

相等时 $N=6.5d=39{,}936$。默认 30 步、单分支，线性层约 127.500 PFLOPs，联合注意力约 345.618 PFLOPs。加入逐步 Patch 输入输出、时间嵌入和每分支只算一次的条件投影，总计约 473.123 PFLOPs，不含条件主干与 VAE。缩短视频使 $N$ 降低，减少步数则同比缩小两个主项。

<iframe src="images/lab.html#generation" title="视频生成的 DiT 负载与语音实时率" width="100%" height="680" style="display:block;border:0" loading="lazy"></iframe>

试着把宽度减到 640，保持宽高比和 120 帧。高度 360 除以有效步长 16 需要向上取整到 23，联合长度为 $30\times23\times40+256=27{,}856$，线性层开始超过注意力。只把步数减半不会改变它们的比例。下方的语音实验采用独立的假设耗时，调整它不会改变上方视频模型的运算量。

## 总结与思考

再看开头的录像。要确定页码，得让空间网格留得下笔画；要确定先后，得让音频与视频在同一个时钟上有足够密的观测。提高采样率、保留更多视觉层、回到原片重新裁剪，分别改变了观察位置、特征来源和执行次数。只有第一种会在分组倍率固定时增加初次输入的时间位置，后两种可以把计算放在特定层或证据不足的时刻。

分析新的多模态模型，可以沿着一个具体问题追踪五个接口。先看 Tokenizer 把一秒媒体变成多少个码或连续向量，再看 Encoder 与连接层留下多少行。接着画出融合层允许的读写关系，按 Backbone 真正执行的层和位置计算状态。最后检查生成头每次推进一个词、一帧声音还是一整块 Latent。这样就能把模型能观察什么、能回答什么以及完成这次回答要付出的代价联系起来。

::: {.callout-note collapse="true" title="配图来源与改编说明"}

总览与机制图沿用本节教学示意。表示图参照 ViT 图 1[[1]](#ref-1)和 ViViT[[2]](#ref-2) 图 3，波形、时频图与码本为示意数据。对比矩阵据 CLIP 图 1[[6]](#ref-6)改编。融合图参考 Flamingo 图 3[[11]](#ref-11)、LLaVA 图 1[[8]](#ref-8)与 Qwen3-VL[[12]](#ref-12) 图 1。分辨率图依据 LLaVA-NeXT 的 AnyRes 对照[[16]](#ref-16)和 Qwen2-VL 图 2[[18]](#ref-18)重绘，文档与风景采用示意内容。

以下原图取自所引 arXiv 论文，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，仅截取图面并转为 PNG。Li 等的 BLIP-2 图 2[[10]](#ref-10)、Wang 等的 Emu3 图 1[[14]](#ref-14)、Chen 等的 Janus-Pro 图 3[[26]](#ref-26)、Zhou 等的 Transfusion 图 1[[27]](#ref-27)、Xu 等的 Qwen3-Omni[[31]](#ref-31) 图 2。作者、标题和原文链接见对应编号。
:::

## 参考与引用

1. []{#ref-1}**论文** Dosovitskiy 等，[An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)，2020，arXiv:2010.11929
2. []{#ref-2}**论文** Arnab 等，[ViViT: A Video Vision Transformer](https://arxiv.org/abs/2103.15691)，2021，arXiv:2103.15691
3. []{#ref-3}**论文** van den Oord 等，[Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)，2017，arXiv:1711.00937
4. []{#ref-4}**论文** Esser 等，[Taming Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2012.09841)，2020，arXiv:2012.09841
5. []{#ref-5}**论文** Défossez 等，[High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438)，2022，arXiv:2210.13438
6. []{#ref-6}**论文** Radford 等，[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)，2021，arXiv:2103.00020
7. []{#ref-7}**论文** Zhai 等，[Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)，2023，arXiv:2303.15343
8. []{#ref-8}**论文** Liu 等，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)，2023，arXiv:2304.08485
9. []{#ref-9}**论文** Liu 等，[Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)，2023，arXiv:2310.03744
10. []{#ref-10}**论文** Li 等，[BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597)，2023，arXiv:2301.12597
11. []{#ref-11}**论文** Alayrac 等，[Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)，2022，arXiv:2204.14198
12. []{#ref-12}**论文** Bai 等，[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)，2025，arXiv:2511.21631
13. []{#ref-13}**论文** Chameleon Team，[Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818)，2024，arXiv:2405.09818
14. []{#ref-14}**论文** Wang 等，[Emu3: Next-Token Prediction is All You Need](https://arxiv.org/abs/2409.18869)，2024，arXiv:2409.18869
15. []{#ref-15}**论文** Liang 等，[Mixture-of-Transformers: A Sparse and Scalable Architecture for Multi-Modal Foundation Models](https://arxiv.org/abs/2411.04996)，2024，arXiv:2411.04996
16. []{#ref-16}**技术文章** LLaVA 团队，[LLaVA-NeXT: What Else Influences Visual Instruction Tuning Beyond Data?](https://llava-vl.github.io/blog/2024-05-25-llava-next-ablations/)，2024
17. []{#ref-17}**论文** Chen 等，[Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling](https://arxiv.org/abs/2412.05271)，2024，arXiv:2412.05271
18. []{#ref-18}**论文** Wang 等，[Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)，2024，arXiv:2409.12191
19. []{#ref-19}**论文** Bai 等，[Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)，2025，arXiv:2502.13923
20. []{#ref-20}**论文** Bolya 等，[Token Merging: Your ViT But Faster](https://arxiv.org/abs/2210.09461)，2022，arXiv:2210.09461
21. []{#ref-21}**论文** Chen 等，[An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models](https://arxiv.org/abs/2403.06764)，2024，arXiv:2403.06764
22. []{#ref-22}**论文** Yoo 等，[Out of Sight, Still in Mind: Token Compression for Omni-LLMs](https://arxiv.org/abs/2607.21179)，2026，arXiv:2607.21179
23. []{#ref-23}**论文** Su 等，[OmniPack: Unified Token Compression for Efficient Omni-modal Large Language Models](https://arxiv.org/abs/2608.03812)，2026，arXiv:2608.03812
24. []{#ref-24}**论文** Li 等，[S1-VL: Scientific Multimodal Reasoning Model with Thinking-with-Images](https://arxiv.org/abs/2604.21409)，2026，arXiv:2604.21409
25. []{#ref-25}**期刊论文** Wang 等，[Multimodal learning with next-token prediction for large multimodal models](https://www.nature.com/articles/s41586-025-10041-x)，Nature，2026
26. []{#ref-26}**论文** Chen 等，[Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling](https://arxiv.org/abs/2501.17811)，2025，arXiv:2501.17811
27. []{#ref-27}**论文** Zhou 等，[Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model](https://arxiv.org/abs/2408.11039)，2024，arXiv:2408.11039
28. []{#ref-28}**论文** Xie 等，[Show-o2: Improved Native Unified Multimodal Models](https://arxiv.org/abs/2506.15564)，2025，arXiv:2506.15564
29. []{#ref-29}**论文** Deng 等，[Emerging Properties in Unified Multimodal Pretraining](https://arxiv.org/abs/2505.14683)，2025，arXiv:2505.14683
30. []{#ref-30}**论文** Xu 等，[Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215)，2025，arXiv:2503.20215
31. []{#ref-31}**论文** Xu 等，[Qwen3-Omni Technical Report](https://arxiv.org/abs/2509.17765)，2025，arXiv:2509.17765
32. []{#ref-32}**源码** Hugging Face，[modeling_qwen3_omni_moe.py](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py#L3177-L3187)，Transformers v4.57.1
33. []{#ref-33}**论文** Qwen Team，[Qwen3.5-Omni Technical Report](https://arxiv.org/abs/2604.15804)，2026，arXiv:2604.15804
34. []{#ref-34}**论文** Qwen Team，[Qwen3.8-Omni: Towards Native Omni-Modal Agents](https://arxiv.org/abs/2609.25611)，2026，arXiv:2609.25611
