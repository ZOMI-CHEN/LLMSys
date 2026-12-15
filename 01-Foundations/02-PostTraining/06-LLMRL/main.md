<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.6 大模型 RL 算法

::: {.source-credit}
By: 潘江, ZOMI
:::

上一节里，LLM 依次写出 `2`、`+`、`3`、`=`、`5`，最后得到 1 分。现在让它对同一道题独立答四次。如果另外三次也都答对了，这个 1 分还能给第一次回答带来多少梯度？

答案取决于拿谁作比较。价值网络可能只预期它有六成把握，第一条回答就超出了预期。如果用另外三条回答作基线，四次满分恰好把这份优势抵消了。两种算法看到完全相同的奖励，却会对同一批训练数据作出不同的取舍。

@fig-lrl-map 中间四步跟踪一个分数怎样进入参数更新。先决定和谁比，再决定哪些样本值得训练，接着计算每个生成位置分到的权重，最后核对生成这些数据的策略。走到下方的分叉，输入可以变成图像和视频，动作也可以变成一次连续的去噪转移。

![从一组回答到不同生成模型的策略更新](images/map.png){#fig-lrl-map width=74%}

## 大模型策略优化与优势估计

对同一条长回答，Critic 可以在每个前缀重新估值。同题采样只需要比较最终得分。换掉估值方法，训练集群上要保存的模型、要生成的回答和能够分辨的错误位置都会变。

### 从经典 PPO 到 LLM 的价值估计

在 PPO 中，Actor 生成第 $t$ 个 Token 前，Critic 根据 $s_t=(x,y_{<t})$ 预测未来回报 $V_\phi(s_t)$。即使环境只在结尾给分，也可以用相邻位置的价值差构造时序差分残差，再用 GAE 合并多步残差。一旦解题路径走进死胡同，准确的价值网络就有机会把优势的变化定位到那个前缀。

代价在于要对生成轨迹再做价值预测，还要反向传播训练 Critic。越接近开头，同一个前缀能接出的结局越多，拿单次结局作回归目标时噪声可能越大。若独立 Critic 与 Actor 等大，仅参数、梯度和优化器状态就要再准备一套。共享骨干接价值头会改变这笔账，也会让两个目标共同更新骨干。

@fig-lrl-baseline 左侧用参数拟合条件期望，右侧用已经得到的奖励构造比较基准。右侧可以省掉价值网络，却失去了逐前缀估值的直接来源。若要给长推理的中间步骤分别分配信用，还要引入步骤反馈、分支采样或其他估计。

![学习价值函数与利用采样奖励构造基线](images/baseline.png){#fig-lrl-baseline width=84%}

### REINFORCE++、ReMax 与 RLOO

一个 batch 里既有简单加法，又有困难证明题。REINFORCE++ [[1]](#ref-1) 用全局批次统计量标准化优势，能调节整体更新尺度，但加法题的满分仍可能高于批次均值。ReMax [[2]](#ref-2) 给每道题额外生成一条贪心回答，以它的得分作基线。若贪心路径已经满分，采样碰巧也拿满分，就没有超出基线的收益。贪心解码虽不需要训练，却仍占用生成时间。

既然同一个 Prompt $x$ 已有 $G$ 条随机回答，能否让它们相互作对照？RLOO（REINFORCE Leave-One-Out）[[3]](#ref-3) 在评估第 $i$ 条时，把它自己的得分留在均值之外。记 $\bar R=G^{-1}\sum_j R_j$，则

$$
\begin{gathered}
b_i=\frac{\sum_{j\ne i}R_j}{G-1}
=\frac{G\bar R-R_i}{G-1} \\
\hat A_i^{\rm RLOO}=R_i-b_i
=\frac{G}{G-1}(R_i-\bar R).
\end{gathered}
$$

这里 $G>1$。固定题目和其他回答，若各条轨迹独立采样，且其他回答的奖励不依赖本条，$b_i$ 就是常数。对当前策略采样的 $y_i$ 有

$$
\mathbb E_{y_i}\!\left[b_i\nabla_\theta\log\pi_\theta(y_i|x)\right]
=b_i\nabla_\theta\sum_{y_i}\pi_\theta(y_i|x)=0.
$$

因此在同策略、未裁剪的梯度估计里，减去这个停止梯度的基线保留了期望。若评委把四个回答放在一起排相对名次，别人的分数也会随当前回答变化，这个证明就需要重做。同样，代数上只差一个常数的组内中心化，一旦再除以随机标准差，也不能直接沿用这个无偏性结论。

### GRPO 如何把组分数送到每个 Token

DeepSeekMath 提出的组相对策略优化（Group Relative Policy Optimization，GRPO）[[4]](#ref-4) 同时讨论了结果监督和过程监督。先看结果监督。对每道题从 $\pi_{\rm old}(\cdot|x)$ 采出 $y_1,\ldots,y_G$，得到奖励向量 $\mathbf R$。沿用同一组的均值，以总体标准差衡量分差，

$$
\begin{gathered}
s_R=\sqrt{\frac1G\sum_j(R_j-\bar R)^2} \\
\hat A_i=\frac{R_i-\bar R}{s_R+\varepsilon} \\
\hat A_{i,t}=\hat A_i\quad(1\le t\le T_i).
\end{gathered}
$$

@fig-lrl-group 的四列对应同题的四种解法。以后的算例把短算式扩展到需要多步解释的任务，允许部分得分。奖励为 $(1,0.8,0.2,0)$，均值为 $0.5$，方差为 $(0.25+0.09+0.09+0.25)/4=0.17$。第一条回答以 $0.5$ 的分差得到约 $1.213$ 的优势。这个数会广播到整段回答，Prompt 和填充位置不参与动作损失。

![组内标准化前后的四条回答](images/group.png){#fig-lrl-group width=82%}

同样的得分也决定 RLOO 基线。A 的其他三条回答平均得分是 $1/3$，所以它的优势为 $2/3$。把长度一起记下来，后面可以检查 D 虽然和 A 的优势绝对值相等，是否也会给训练带来同等分量的更新。

|回答|生成长度|奖励|RLOO|GRPO|
|---|---:|---:|---:|---:|
|A，简短正确|512|1.0|0.667|1.213|
|B，基本正确|1,024|0.8|0.400|0.728|
|C，部分正确|2,048|0.2|−0.400|−0.728|
|D，冗长错误|4,096|0.0|−0.667|−1.213|

把下面四个分数依次调到 $0.55,0.53,0.47,0.45$。分差缩小为原来的十分之一，RLOO 也缩小十倍，GRPO 的条形却几乎不动。标准化让两道评分范围不同的题能一起训练，也可能把评分噪声放大到和真正的解题差异一样显眼。

<iframe src="images/lab.html?adv" title="四条回答的优势估计" style="width:100%;height:740px;border:0"></iframe>

实验取 $\varepsilon=10^{-8}$。把四项全部调成 $0.5$，分子同时归零。若工程实现改用样本标准差，忽略 $\varepsilon$ 后表中的 GRPO 数值还要乘 $\sqrt{3/4}$。复现曲线前应先核对标准差的分母、统计范围和零方差处理。

## 可验证强化学习与高效采样

把每道题的四条回答都送去验证，需要付出四次生成和检查的成本。对于组内比较，只有验证结果能把回答区分开，这笔计算才可能产生相对优势。

### 从 RLHF 到 RLVR

RLHF 通常把人类偏好训练出的奖励模型当作评分器，RLAIF 让 AI 提供反馈。可验证奖励强化学习（RLVR）利用任务本身可以检查的结果，例如符号等价、程序测试或输出结构。一个代码助手可以同时按单元测试计正确性、按偏好模型计可读性。选择哪种评分器和采用哪种策略更新可以分别决定。

沿 @fig-lrl-verify 的上排看，Actor 对同一输入生成多条回答，Verifier 从每条回答提取结果，逐条返回分数。下方的优化器把奖励向量变成更新，绿色回路把新策略送回下一轮。只要评分规则能反复调用，训练就能利用新生成的解法，无须先为每个位置标出正确 Token。

![从生成、验证到策略更新的 RLVR 闭环](images/rlvr.png){#fig-lrl-verify width=86%}

假设一道题的真实成功率为 $p$，验证器误收错误答案的概率为 $\alpha$，误拒正确答案的概率为 $\beta$。按全概率公式，看到的通过率为 $q=\alpha+(1-\alpha-\beta)p$。当 $p=0.1,\alpha=0.05,\beta=0$ 时，$q=0.145$，通过的样本里约 $0.045/0.145=31\%$ 其实答错了。难题上，少量误收就能显著改变正优势样本的组成。

### 推理路径怎样获得学习信号

DeepSeek-R1 报告 [[5]](#ref-5) 给出了两种起点。R1-Zero 直接从基础模型进入强化学习，以规则检查正确性和格式。R1 先用少量长推理样本做冷启动 SFT，再进行面向推理的 RL，后续还安排拒绝采样、监督微调和覆盖更多任务的强化学习。冷启动会改变第一轮能采到的路径，也会改变验证器能解析的回答比例。

设四条解法中，一条逐步推导正确，一条碰巧猜中，另外两条算错。只有最终正确性时，奖励为 $(1,1,0,0)$，前两条都获得约 $+1$ 的优势。每个位置的对数概率梯度各不相同，但奖励提供不了区分这两种成功方式的信息。把答案换成等价写法、替换题目中的数值或增加隐藏测试，可以分别检查解析器、解法泛化和测试覆盖。

### Dynamic Sampling 需要多少次生成

假定同题各次生成独立，验证准确，每条成功概率相同。二值奖励下，成功数 $K\sim{\rm Binomial}(G,p)$。只要 $K=0$ 或 $K=G$，本组的相对奖励项就全为零。两个事件互斥，因此

$$
u(G,p)=P(0<K<G)=1-(1-p)^G-p^G.
$$

若验证有独立误差，应将式中的 $p$ 换成观测通过率 $q$ 来估计留组率。上例中 $G=8$ 时，误收会让更多组出现分差。**差异组增多并不能证明正确的梯度增多。** 即使全组同分，另外加入的 KL 正则也仍可能产生梯度。

DAPO 的 Dynamic Sampling [[6]](#ref-6) 过滤全对和全错组，继续采样以补齐用于更新的题组。若各次尝试的留组概率相同，拿到一个差异组平均要尝试 $1/u$ 组，共生成 $G/u$ 条回答。下面横轴扫过单条成功率，四条曲线分别对应四种组大小。改变组大小时，读数同时给出留组率与生成代价。

<iframe src="images/lab.html?sample" title="差异组概率和采样预算" style="width:100%;height:660px;border:0"></iframe>

取 $p=0.1$，从 $G=8$ 增到 16，留组率从 $56.95\%$ 升到 $81.47\%$，每个差异组的平均回答数却从 14.05 增到 19.64。若目标是收集更多不同题目，后者反而更贵。若目标是让每个保留组包含更多成功路径，就需要再看 $K$ 的条件分布。

真实题库中各题的 $p_x$ 不同，混合留组率应取 $\mathbb E_x u(G,p_x)$。一半题必对、一半题必错时，全库平均成功率为一半，实际却没有一个差异组。反复补采还会把训练题目分布改成与 $P(x)u(G,p_x)$ 成正比。并发生成增加 KV Cache 占用，最长回答拖慢整组返回，线上比较时应同时记录被丢弃的生成 Token、验证时间和留下的题目分布。


## 策略更新与优化粒度

现在固定四条回答和它们的得分。A 有 512 个位置，D 有 4,096 个位置。如果两条回答的优势分别为 $+1.213$ 和 $-1.213$，优化器应该让两条回答各占一半，还是让每个生成位置分到一样的权重？这个问题在写下求和分母时就已经作了选择。

### 把梯度拆成五个可以检查的部分

记 $\ell_{i,t}$ 为一个位置上要最大化的代理目标，$m_{i,t}$ 为动作掩码，$T_i=\sum_t m_{i,t}$。约定所有入选回答都有有效动作，分数和旧概率均停止梯度，暂时拿掉额外的熵和 KL 项。许多自回归策略更新的梯度可以整理成

$$
\hat g=\frac1Z\sum_{i=1}^G\sum_t
m_{i,t}\,c_i\,w_{i,t}\,\hat A_{i,t}
\nabla_\theta\log\pi_\theta(y_{i,t}|s_{i,t}).
$$

其中 $c_i/Z$ 表示归约系数，$w_{i,t}$ 表示对代理目标求导后留下的局部权重。若实现最小化 Loss，取代理目标的相反数。这个写法描述的是求导结果，若把含 $\theta$ 的 $w$ 直接乘上对数概率再求导，通常会多出一项。

@fig-lrl-components 的前两行决定哪些回答进入求和，以及更新往哪个方向走。后三行分别管分母、计算概率比的范围和越界后的梯度。尤其要区分两种叫作 Sequence-level 的操作。先在回答内部求平均和用整条回答判断是否越界，可以独立选择。

![从采样到梯度权重的五个设计维度](images/components.png){#fig-lrl-components width=83%}

### GRPO、Dr.GRPO 与 DAPO 的归约分母

先把每条回答内部的代理项加起来，记 $U_i=\sum_t m_{i,t}\ell_{i,t}$。原始 GRPO 先求每条回答的均值，再求组平均。DAPO 按所有有效动作位置求均值。令 $N=\sum_iT_i$，两者分别为

$$
J_{\rm GRPO}=\frac1G\sum_i\frac{U_i}{T_i},
\qquad
J_{\rm DAPO}=\frac{\sum_i U_i}{N}.
$$

只抽出 A 和 D，把长回答在这个双样本实验里记为 B。两条的权重在 GRPO 下各为 $1/2$，在 DAPO 下为 $512/4608$ 和 $4096/4608$。前者的单位置系数分别为 $9.766\times10^{-4}$ 和 $1.221\times10^{-4}$，后者都是 $2.170\times10^{-4}$。长错误回答的每个动作在前者中受到的负向更新会被长度摊薄。

Dr.GRPO [[7]](#ref-7) 研究了两种依赖样本的缩放。第一种来自 $1/T_i$，第二种来自 $1/s_R$。对于二值奖励，若组内成功比例为 $f\in(0,1)$，则正例优势为 $\sqrt{(1-f)/f}$，负例为 $-\sqrt{f/(1-f)}$。同一个正例，在八答一对时的优势是 $\sqrt7$，在八答四对时只有 1。取消标准差后，两者分别是 $7/8$ 和 $1/2$，题目难度仍然通过组均值起作用。

用 $\hat A_i=R_i-\bar R$，再将分母固定为 $G L_{\max}$，就得到一种 Dr.GRPO 写法。固定上限和实际总长度都能让同一批内各位置的系数相同。区别在于整批长度减半时，固定分母会让总归约权重也减半。这处理了特定的归一化偏差，奖励偏好长答案、截断丢失结论等问题仍然存在。TRL 的 GRPO Trainer 文档 [[8]](#ref-8) 也按损失类型区分这些分母。

<iframe src="images/lab.html?loss" title="逐序列、逐 Token 和固定长度归约" style="width:100%;height:720px;border:0"></iframe>

实验固定 $L_{\max}=8192$。将 B 缩短到和 A 相等，蓝绿两条曲线相交，两种均值完全一致。紫色的固定分母曲线仍低于交点，因为大部分预算位置没有动作。分布式训练时还要检查分母的统计范围。若两个设备各处理一条回答，先各自求 Token 均值再等权平均，恰好又回到了逐回答平均。要得到全局 Token 均值，需要累加全局有效计数，并匹配梯度通信采用的求和或平均约定。

### 截断和裁剪分别改动哪一步

回答到了生成上限还没给出最终结果，验证器往往直接判错。这样训练会把中途截断和推理错误混在一起。DAPO [[6]](#ref-6) 讨论了屏蔽超长样本和在接近上限时逐渐施加惩罚。设最大长度为 $L$，缓冲长度为 $H>0$，一种等价的分段表达是

$$
r_{\rm len}(T)=-\min\!\left(1,\max\!\left(0,\frac{T-(L-H)}H\right)\right).
$$

取 $L=4096,H=512$，长度为 3,584、3,840 和 4,096 时，附加奖励依次为 $0,-0.5,-1$。该项若在组内标准化前相加，也会改变其他回答的优势。若四条都答对，按准确率筛组和按塑形后的总奖励筛组就可能选出不同数据。复现实验应明确筛选依据。

接下来才轮到概率比。用训练侧旧策略作分母，记 $r=\rho_{i,t}=\pi_\theta(y_{i,t}|s_{i,t})/\pi_{\rm old}(y_{i,t}|s_{i,t})$，令 $l=1-\epsilon_l,h=1+\epsilon_h$。记 $z=\log\pi_\theta(y_{i,t}|s_{i,t})$，PPO 风格的代理项及其对当前对数概率的导数为

$$
\begin{gathered}
F(r,A)=\min\{rA,\operatorname{clip}(r,l,h)A\},\\
\frac{\partial F}{\partial z}
=A\,r
\begin{cases}
0,& A>0,\ r>h\ \text{或}\ A<0,\ r<l,\\
1,& \text{其余可导位置}.
\end{cases}
\end{gathered}
$$

把组相对优势代入 $F$，就可以把原始 GRPO 的结果监督目标补全。设 $d_{i,t}$ 是相对于冻结参考策略的 KL 估计，$\beta$ 为正则强度，对单个题组有

$$
J=\frac1G\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left[F(\rho_{i,t},\hat A_i)-\beta d_{i,t}\right].
$$

例如令 $v=\pi_{\rm ref}(a|s)/\pi_\theta(a|s)$，取 $d=v-\log v-1$。当两策略同支持且动作来自当前策略时，$\mathbb E[v]=1$，因此其条件期望就是 $D_{\rm KL}(\pi_\theta\|\pi_{\rm ref})$。重用旧策略样本时，采样分布已经变化，直接求均值只是近似。即使裁剪让奖励项进入平台，参考约束仍可能改变参数。

判断奖励项是否进入平台，关键是先看优势符号。正优势在上界右侧进入平台，负优势在同一侧仍然要压低概率。DAPO 的 Clip-Higher 单独提高上界。若旧概率为 $0.01$、新概率为 $0.0125$，相对增长已经达到 $25\%$。正优势下，上界 $1.2$ 会把该项梯度置零，改到 $1.28$ 就能继续增加它。至此，动态补采、逐 Token 归约、超长奖励塑形和非对称裁剪分别作用在取样、归约、评分和求导四处。

### GSPO 把越界判断移到整条回答

一条回答的完整概率比来自自回归分解。在新旧策略都对同一条路径评分时，

$$
\begin{gathered}
\rho_i^{\rm full}=\prod_{t=1}^{T_i}\rho_{i,t} \\
s_i=\exp\!\left(\frac1{T_i}\sum_t\log\rho_{i,t}\right)
=(\rho_i^{\rm full})^{1/T_i}.
\end{gathered}
$$

GSPO [[9]](#ref-9) 使用右边的几何平均。在 4,096 步中，若每一步的比值都是 $1.001$，乘积约为 60，几何平均仍为 $1.001$。前者描述整条路径的相对概率，后者衡量每步平均的对数变化。**拿 $s_i$ 代替完整路径重要性权重，不能得到精确的换分布恒等式。**

令 $J_{\rm GSPO}=G^{-1}\sum_i F(s_i,\hat A_i)$。在未进入平台的区域，链式法则给出

$$
\nabla_\theta s_i=\frac{s_i}{T_i}\sum_t\nabla_\theta\log\pi_\theta(y_{i,t}|s_{i,t}).
$$

于是整条回答的所有位置共享一个裁剪判定。局部尖峰可能被相反方向的变化抵消，这对长序列和专家切换造成的局部波动有用，也可能掩盖某个位置的严重偏移。序列均值的波动范围通常更小，实际阈值应重新标定。

如果步骤奖励给出不同的 $\hat A_{i,t}$，GSPO-Token 可以构造 $s_{i,t}=\operatorname{sg}(s_i)\pi_\theta(y_{i,t}|s_{i,t}^{\rm state})/\operatorname{sg}(\pi_\theta(y_{i,t}|s_{i,t}^{\rm state}))$。这里 $\operatorname{sg}$ 表示停止梯度。前向数值仍等于 $s_i$，反向只经过当前位置的对数概率。再逐位置乘步骤优势、在序列内取均值，就能保留细粒度反馈。

### CISPO 和 SAPO 怎样保留梯度

MiniMax-M1 的 CISPO [[10]](#ref-10) 将裁剪放到重要性权重上。令 $z=\log\pi_\theta(y_{i,t}|s_{i,t})$，其最大化项和导数为

$$
\begin{gathered}
F_{\rm CISPO}=\operatorname{sg}(\operatorname{clip}(r,l,h))\,A z \\
\partial_z F_{\rm CISPO}=A\operatorname{clip}(r,l,h).
\end{gathered}
$$

取 $A=1,r=1.25,h=1.2$。PPO 的局部导数已经为零，CISPO 仍给出 $1.2$。若忘记停止梯度，区间内的 $rz$ 对 $z$ 求导会得到 $r(1+z)$，甚至可能改变符号。直接把裁剪后的比值乘优势、又不乘 $z$，则区间外依旧没有梯度。

SAPO [[11]](#ref-11) 用连续门控替代硬边界。记 $\sigma$ 为 Logistic 函数，按照优势符号选择正温度参数 $\tau_+$ 或 $\tau_-$。令 $p_r=\sigma(\tau(r-1))$，忽略与参数无关的常数，

$$
F_{\rm SAPO}=\frac4\tau p_r A,\qquad
\partial_z F_{\rm SAPO}
=A\,\underbrace{r}_{\partial_z r}
\underbrace{4p_r(1-p_r)}_{\text{软门控}}.
$$

$r=1$ 时门控为 1，两侧逐渐减小。设 $\tau=4,r=1.25$，门控约为 $0.7864$，乘上 $r$ 后的系数约为 $0.9831$。增大 $\tau$ 会收窄高权重区。实验灰线单独画门控，彩线画去掉优势后的系数，切换负优势时应将系数再乘负号。

<iframe src="images/lab.html?clip" title="四种机制的实际梯度系数" style="width:100%;height:880px;border:0"></iframe>

把概率比从 $1.25$ 移到 $0.75$，再切到负优势。PPO 和 DAPO 都进入下侧平台，因为实验只放宽了上界。CISPO 仍保留 $0.8$ 的权重。SAPO 在固定温度下对两种符号给出同一个门控，分别设置温度才会让两侧的衰减速度不同。

### 在同一批 Token 上复算更新

把 A 到 D 右填充到 4,096，四条回答一共留下 7,680 个动作。每个有效位置的旧概率取 $0.1$，新概率交替取 $0.125,0.075$，行为对数概率交替取 $\log 0.1-0.02,\log 0.1+0.02$。这是一组专门构造的所选动作概率，便于隔离局部变化。先只用新旧比，下一节再接入行为修正。

对 A 而言，一半位置超过 PPO 上界，另一半的比值是 $0.75$。于是 GRPO 系数和为 $1.212678\times0.75/8=0.113689$。四条回答的几何平均都等于 $\sqrt{1.25\times0.75}=0.968246$。为单独观察粒度，给 GSPO 也用 $[0.8,1.2]$，整条 A 通过裁剪，系数和变成 $1.212678\times0.968246/4=0.293543$。

|方法|A|B|C|D|
|---|---:|---:|---:|---:|
|GRPO|0.1137|0.0682|−0.1137|−0.1895|
|Dr.GRPO|0.0059|0.0070|−0.0234|−0.0781|
|DAPO|0.0808|0.0970|−0.1213|−0.4042|
|GSPO|0.2935|0.1761|−0.1761|−0.2935|
|CISPO|0.0808|0.0970|−0.1940|−0.6468|
|SAPO|0.0636|0.0763|−0.1526|−0.5086|

表中 Dr.GRPO 用固定分母 $4\times4096$，DAPO 上界用 $1.28$，CISPO 和 SAPO 都按有效 Token 平均，SAPO 取 $\tau=4$。DAPO 与 CISPO 在 A 上恰好相等，因为 $(1.25+0.75)/2=(1.2+0.8)/2$。看 D 就能区分两者。它的负优势会让 DAPO 丢掉下侧一半位置，CISPO 仍保留它们。表里只加了标量系数，各位置的参数梯度是方向不同的向量，不能据此给实际更新范数排序。

下面的最小实现把裁剪位置和归约分开。输入是已按动作对齐的对数概率，`adv` 形状为 $[G,1]$，`mask` 形状为 $[G,L]$，所有填充位置先写入有限值。只对一个非空批次求均值。

```python
def policy_loss(logp, old, adv, mask, method):
    r = (logp - old.detach()).exp()
    a = adv.detach()
    if method == "cispo":
        obj = r.clamp(0.8, 1.2).detach() * a * logp
    elif method == "sapo":
        obj = (4 * (r - 1)).sigmoid() * a  # tau = 4
    elif method in ("grpo", "dapo"):
        upper = 1.28 if method == "dapo" else 1.2
        obj = (r * a).minimum(r.clamp(0.8, upper) * a)
    else:
        raise ValueError(method)
    total = (obj * mask).sum(-1)
    length = mask.sum(-1)
    if method == "grpo":
        return -(total / length).mean()
    return -total.sum() / length.sum()
```

[逐 Token 复算程序](images/replay.py) 还给出 RLOO 基线和一个未裁剪的逐位置比值加权版本，以 $1/G$ 归约整条回答的求和。它保留了长度量级，便于检查从序列对数概率之和改成均值会差多少倍。用同一批旧样本做这种局部加权只是对照，不能视为完整轨迹的无偏校正。

回到五个设计维度，把常用组合列在一起，就能看出哪些改动可以独立替换。例如保留组优势、改成逐 Token 归约，并不要求同时放宽上界。

|方法|优势来源|概率比粒度|更新机制|关注点|
|---|---|---|---|---|
|PPO|价值网络与 GAE|Token|单侧平台|前缀信用分配|
|RLOO|其他回答均值|依实现|策略梯度或加权更新|省去独立 Critic|
|GRPO|组标准化|Token|硬裁剪|每条回答等权|
|Dr.GRPO|减组均值|Token|硬裁剪|固定归约分母|
|DAPO|组相对优势|Token|非对称裁剪|动态采样与有效位置|
|GSPO|组相对优势|序列|序列裁剪|共享越界判定|
|CISPO|可接组优势|Token|限幅并停止梯度|越界仍可更新|
|SAPO|可接组优势|Token|温度门控|平滑衰减|

局部导数可以解释单次更新，训练预算下的收益还要看完整曲线。@fig-lrl-scale 是 ScaleRL [[12]](#ref-12) 图 1 的 AIME-24 分图。横轴以千 GPU 小时计，两轴均为对数刻度。沿蓝线从 4 到 16，额外投入约 12,000 GPU 小时，通过率从约 0.40 上升到 0.51 左右。橙线后段仍有回落，单个终点不足以估计继续训练的收益。

![ScaleRL 的 Dense 与 MoE 训练曲线，Devvrit Khatri 等 [[12]](#ref-12)，CC BY 4.0](images/100k_aime24.png){#fig-lrl-scale width=65%}

两条曲线对应的模型规模和结构都不同，无法把差距单独归因于专家路由或一种裁剪方法。若要比较上表中的两种实现，应固定初始权重、题库、解码设置和评测方式，同时记录生成、筛选和更新占用的 GPU 时间。


## 训练推理一致性与 MoE RL

刚才把旧概率固定为 $0.1$。如果生成引擎实际以 $0.098$ 的概率选中了这个 Token，训练侧重算的 $0.1$ 和样本携带的 $0.098$ 应该各用在哪里？这个差别在第一次优化器更新前就可能存在。

### 四种策略对应哪些计算

@fig-lrl-mismatch 左列记录生成时实际使用的行为分布 $\mu$，右列计算训练侧概率。更新开始前先保存旧策略 $\pi_{\rm old}$ 的得分，反向时再求当前 $\pi_\theta$ 的得分。还有一个冻结的 $\pi_{\rm ref}$ 用于衡量偏离参考模型的程度，它可以跨越很多轮采样保持不变。

![生成引擎的行为概率与训练侧重算概率](images/mismatch.png){#fig-lrl-mismatch width=82%}

即使权重版本相同，低精度舍入、融合算子、张量并行的归约顺序也可能改变 logits。另一类差异来自采样本身。生成时若先调温度再做 Top-p，实际行为概率要在保留下来的集合内重新归一化。若接口只返回变换前的概率，直接把它当成 $\mu$ 会漏掉采样变换。

异步任务还有第三种偏移。某个请求排队时拿到版本 $v$，完成时训练侧可能已前进到 $v+3$。数值一致性研究 [[13]](#ref-13) 和关于偏移演化的实验 [[14]](#ref-14) 提示了两种不同的诊断办法。先固定权重、Token 和采样设置对齐两条计算路径，再按版本间隔统计对数概率差。前者能暴露同权重的执行误差，后者才能观察策略滞后。直接缩短同步间隔无法修复前一种差异。

### 两个概率比和有效样本量

verl 的 Rollout Correction [[15]](#ref-15) 区分采样和更新时的偏移。在同一前缀和同一已采样动作上，假设分母均为正，插入训练侧旧概率就能把变化分成两段。

$$
\frac{\pi_\theta(a|s)}{\mu(a|s)}
=\underbrace{\frac{\pi_\theta(a|s)}{\pi_{\rm old}(a|s)}}_{\rho\ \text{策略更新}}
\underbrace{\frac{\pi_{\rm old}(a|s)}{\mu(a|s)}}_{c\ \text{采样修正}}.
$$

前面算例的第一个位置有 $\rho=1.25,c=e^{0.02}$，总比值约 $1.2753$。若把 $c$ 作为固定外权重，写成 $cF(\rho,A)$，裁剪只约束策略更新。若直接写 $F(c\rho,A)$，采样误差也会触发裁剪。例如 $\rho=1.19,c=1.02$ 时，两种写法在正优势、上界 $1.2$ 下一个仍有梯度，另一个已进入平台。

单步 $c_t$ 只改变给定前缀上的动作分布。要把前缀出现的概率也换过去，需要累计 $C_t=\exp(\sum_{j\le t}\log c_j)$，整条轨迹则用 $C_T$。若 Top-k 删除了目标策略有正质量的动作，行为策略永远采不到这些路径，单靠已观测权重无法补回缺失的支持集。

截断重要性采样（TIS）把过大的权重限制为 $\min(C,b)$，掩码方法则把超出可信范围的项直接置零。两者都可能引入偏差。对一组非负权重 $w_i$，用

$$
{\rm ESS}=\frac{(\sum_i w_i)^2}{\sum_iw_i^2}
$$

估计权重集中程度。四条等权轨迹得到 4，只有一条占支配地位时接近 1。全被屏蔽时分母为零，应跳过这批数据并记录原因。ESS 不能检验奖励正确性，也没有计入同题样本之间的相关性。

<iframe src="images/lab.html?is" title="前缀修正累积与有效样本量" style="width:100%;height:690px;border:0"></iframe>

上一个算例的对数修正交替为正负，偶数步恰好相消。这里故意改成四条方向固定的轨迹，每步偏差分别是 $(-d,-d/2,d/2,d)$。取 $d=0.02$，走到 128 步，最大的权重约为 $12.94$，ESS 仅为 $1.58$。上限改成 2，ESS 回到 $2.35$，但最大的两条已被压成相同权重。若低 ESS 集中出现在旧版本上，可以过滤过期轨迹、缩短同步间隔，再检查丢掉多少生成工作。

### 专家路由为什么也需要对齐

把同一个隐藏向量送进 Top-2 Router。假设 E3 得分最高，E1 和 E2 在第二名附近相差极小，微小舍入就可能交换二者的次序。@fig-lrl-route 里左边执行 E1 和 E3，右边换成 E2 和 E3。此时进入下一层的向量已经改变，差异还会影响后续层的路由。

![同一位置在生成和训练时选择的专家集合](images/route.png){#fig-lrl-route width=85%}

固定权重做两次计算，可以检查执行不一致。权重更新后再比较，路由变化还可能是学习本身造成的。Zhang 等 [[16]](#ref-16) 研究了跨更新的 Router Shift 如何加剧离策略偏移，并用先前激活专家上的路由信息重新缩放比值。实际排查时可以逐层记录 $1-|E_{\rm old}\cap E_{\rm new}|/k$，图中的变化率是 $1/2$。再把它与同位置的 $|\log\rho|$、裁剪比例和各专家接收的 Token 数并排观察。

Routing Replay 保存选中的专家索引，让后续计算沿指定路径执行。verl 的实现 [[17]](#ref-17) 中，R2 在 Actor 计算旧对数概率时记录，更新时重放，生成侧的分叉仍可能存在。R3 由 Rollout 后端记录，再交给训练侧重放。若序列经过拼接、去填充和重新分片，索引必须跟随原来的样本、位置和层一起移动。

重放索引固定了离散选择。若在这些专家上重新计算可微门控权重，Router 仍能从组合权重获得梯度。若把权重一并缓存并断开计算图，这条梯度路径也会消失。重放还会延续旧批次的专家负载分布。检查索引一致以后，仍要检查门控数值、负载倾斜和训练后自由路由的表现。

### 省下一套 Critic 要付出多少采样成本

按全书参考模型 [[18]](#ref-18)，LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 都是教学配置。先用整数预算复现逻辑状态的数量级。Actor 和独立 Critic 各按每参数 16 B 训练状态，Reference 保留 BF16 权重。设 Actor 参数量为 $P$，Critic 为 $\eta P$，暂不含奖励模型、生成副本、激活和通信缓冲，

$$
\begin{gathered}
M_{\rm PPO}=(18+16\eta)P \\
M_{\rm no\ critic}=18P \\
\Delta M=16\eta P.
\end{gathered}
$$

当 $\eta=1$，50B 对应 $1.70\to0.90$ TB，500B 对应 $17.00\to9.00$ TB。这里用十进制 TB。MoE 每个位置只激活一部分专家，但整套专家都要保存状态。切到完整配置，两种骨干分别为 50.416609280B 和 501.384950784B，再各加 80B N-gram 表。若这些表也全量训练且各模型独立持有，MoE 的结果就变成约 $19.77\to10.46$ TB。

同一配置还决定重放记录的规模。对 $N_r$ 个位置、$L_{\rm MoE}$ 层、每层选 $k$ 个路由专家、每索引 $b_e$ 字节，

$$
M_{\rm route}=N_r L_{\rm MoE} k b_e.
$$

<iframe src="images/lab.html?cost" title="Dense 和 MoE 的全局模型状态与路由成本" style="width:100%;height:850px;border:0"></iframe>

默认 $N_r=131072$，48 层每层从 256 个专家里选 16 个，另一个共享专家固定执行，无须记录。每个索引 2 B，每位置就是 1,536 B，共 192 MiB。若索引从 0 到 255 且不需要额外哨兵值，1 B 就能编码，容量减半。实际传输还要另计掩码、权重和元数据。把骨干切到 Dense，专家格子换成每四层重复一次的三层 GDN 和一层 Gated GQA，整条索引曲线归零，模型训练状态依然存在。

**把状态节省换算到同一批工作量。** 沿用上一节 $128$ 道题、每题 4 条、输入 1,024、输出 4,096 的设置。生成 $N_o=2{,}097{,}152$ 个 Token，训练含前缀共 $N_t=2{,}621{,}440$ 个位置。用整数激活规模 $P_a=50$B 或 $40$B，矩阵前向按 $2P_a$，训练一次按 $6P_a$。假设 Critic 同规模，价值预测和训练前向分开执行。

|一次采样与一次更新，累计 PFLOPs|50B Dense|500B-A40 MoE|
|---|---:|---:|
|生成解码 $2P_aN_o$|209.7|167.8|
|Actor 训练 $6P_aN_t$|786.4|629.1|
|Reference 前向 $2P_aN_t$|262.1|209.7|
|Critic 旧价值前向 $2P_aN_t$|262.1|209.7|
|Critic 训练前向与反向 $6P_aN_t$|786.4|629.1|

只让解码量因补采扩大到 $1/u$ 倍，保留的训练批次不变。省掉 Critic 划算的粗略条件是 $2P_aN_o(1/u-1)<8P_aN_t$，即 $u>1/6$。取 $G=4,p=0.1$，$u=0.3438$，Dense 多花约 400 PFLOPs 解码，仍低于省下的约 1,049 PFLOPs。若 $p=0.01$，$u$ 只有约 $3.94\%$，结论反转。

这个交点只比较矩阵运算量。生成的预填充、注意力、验证和重算都没有计入，串行解码也未必能达到训练的设备利用率。实测可把保留组中通过动作掩码和更新门控、且优势非零的位置数除以所有设备累计占用的 GPU 小时，再对照独立验证集的进步。例如 8 张卡用半小时留下 160 万个这样的位置，就是每 GPU 小时 40 万个。若反复复用同一批数据，还应分别报告唯一位置和累计更新次数。


## 多模态大模型 RL

如果一题四答共享的是一段视频，生成之前就要解码视频帧、提取视觉特征。奖励还要检查回答是否真的用到了画面。两个环节分别决定哪些计算可以复用、哪些结果值得鼓励。

### 视觉条件和动作掩码

对于仍然生成文本的 VLM，将可用的模态记为 $X=(x_{\rm text},x_{\rm image},x_{\rm video},x_{\rm audio})$，条件策略可以写成

$$
\pi_\theta(y|X)
=\prod_t\pi_\theta(y_t|X,y_{<t}).
$$

@fig-lrl-modal 将各模态的输入处理合并画成一个编码模块。实际系统可让文本走词嵌入，图像和视频走视觉编码器，音频走独立前端，再经投影送入策略。下方的两条评分路径可以共存。SAPO 论文 [[11]](#ref-11) 报告了 Qwen3-VL 系列上的应用，更新时仍可对生成的文本 Token 使用前面的门控。

![多模态条件、策略骨干与两类奖励](images/modal.png){#fig-lrl-modal width=84%}

设视觉前缀有 1,024 个位置，每条回答有 128 个动作。四答展开后，策略共处理 4,096 个视觉位置和 512 个动作位置，另加文本提示。即使动作掩码排除了视觉前缀，后续 Token 仍然会注意这些位置。联合训练时，梯度还会通过键和值回到视觉编码器。

冻结编码器且图像预处理相同时，可以把特征算一次供四条回答读取。若连投影层都要缓存，投影参数也要保持不变。联合训练可以在同一次前向中复用有梯度的特征，将各分支梯度相加后再向编码器反传。跨更新复用旧的、已经断开计算图的特征就无法得到这份梯度。

<iframe src="images/lab.html?vision" title="视觉特征复用与候选数量" style="width:100%;height:650px;border:0"></iframe>

实验假设策略侧没有共享前缀 KV。默认绿色曲线只算一次编码，蓝线随候选数线性增长。切换到逐条重算，两条线重合。再切到联合训练，编码前向次数又降下来，但需要保留反向所需的激活。若多模态评分器重新读图，还应把它的编码次数单独加上。

### 把视觉推理和定位分别验算

**读图计算。** 柱状图里甲为 18、乙为 12，问题是甲比乙多多少。候选一读成 16 和 10，最后答 6。候选二读对两个数字，最后误算为 5。只看答案会奖励候选一。若有读数标注，令 $R=0.6\,\mathbf1_{\rm answer}+0.4\,\mathbf1_{\rm readings}$，两条分别得到 0.6 和 0.4，读数和答案都对的路径得到 1。把两根柱子的高度互换再提问，可以检查模型是否随输入改变答案。感知与推理奖励的实证研究 [[19]](#ref-19) 也发现不同类别对奖励设计的响应并不一致。

**视觉定位。** 规定输出左上角和右下角坐标，真值框为 $(0,0,100,100)$，预测框为 $(20,0,120,100)$。交集面积 8,000，并集面积 12,000，IoU 为 $2/3$。另一个候选若向右偏移 50，IoU 就降为 $1/3$。用连续 IoU 能区分两个都没达到 0.75 阈值的回答。若坐标通过文本生成，奖励作用于整段坐标序列。若换成连续动作头，就要按该头的概率密度计算更新。

同样的交并比可以用于视频时段。真值 $[10,20]$ 秒，预测 $[12,24]$ 秒，Temporal IoU 为 $8/14$。音频问答可检查转写和内容，跨模态生成还要评估语义一致性与感知质量。合并这些分数前先统一坐标、时间基准和评分范围。组标准化只能调整合成后的总分，无法恢复已被大尺度分项淹没的差异。

## Diffusion 与 Flow Matching RL

文本生成可以查到每一步选中 Token 的概率。若同一个提示生成四张图，验证器仍能比较最终图像，但一张图并没有天然的 Token 对数概率序列。此时需要决定训练时究竟保留哪些生成信息。

@fig-lrl-flow 左侧沿反向去噪过程记录每次转移；右侧保存生成结果，再沿前向加噪过程构造学习目标。两条路线都要生成样本和评分，分歧发生在计算梯度时。

![反向轨迹策略优化与奖励驱动的前向匹配](images/flow.png){#fig-lrl-flow width=86%}

### DDPO 如何利用随机去噪转移

设文本条件为 $c$，从与参数无关的噪声 $z_T$ 出发，经 $T$ 步得到 $z_0$。把一次随机去噪视为在状态 $(z_t,t,c)$ 下选择下一潜变量 $z_{t-1}$。DDPO [[20]](#ref-20) 利用轨迹的条件分解，

$$
\begin{gathered}
\tau=(z_T,\ldots,z_0) \\
p_\theta(\tau|c)=p(z_T)\prod_{t=1}^Tp_\theta(z_{t-1}|z_t,t,c).
\end{gathered}
$$

对固定评分器，$J(\theta)=\mathbb E_{\tau}[R(z_0,c)]$。将积分中的 $\nabla p_\theta$ 写成 $p_\theta\nabla\log p_\theta$，初始噪声项的导数消失，得到

$$
\nabla_\theta J=\mathbb E_{\tau}\left[
R(z_0,c)\sum_{t=1}^T\nabla_\theta\log p_\theta(z_{t-1}|z_t,t,c)
\right].
$$

若每次转移是均值 $m_\theta(z_t,t,c)$、协方差 $\sigma_t^2 I$ 的高斯分布，新旧策略使用同一非零方差，则归一化常数抵消。把同一个已采样的 $z_{t-1}$ 代回两个均值，

$$
\log\rho_t=
\frac{\|z_{t-1}-m_{\rm old}\|^2-\|z_{t-1}-m_\theta\|^2}{2\sigma_t^2}.
$$

一维时取 $z_{t-1}=0.3,m_{\rm old}=0.1,m_\theta=0.2,\sigma_t=0.2$，得到 $\log\rho_t=0.375$，比值约 1.455。DDPO 的重要性采样版本可由此构造逐步裁剪代理项。若方差很小，同样的均值变化会被放大。DPOK [[21]](#ref-21) 进一步用预训练模型约束微调中的漂移。同方差时一步的条件 KL 就是 $\|m_\theta-m_{\rm ref}\|^2/(2\sigma_t^2)$，要和相对于旧采样策略的比值分开计算。

### Flow-GRPO 如何从 ODE 得到可评分的步骤

Flow Matching 常用速度场 $v_\theta$ 解常微分方程 $dz=v_\theta(z,t,c)\,dt$。初始噪声不同仍然可以生成不同图片，但固定当前状态后，确定性求解器的下一步集中在一个点。直接给这条转移套上普通高斯密度，会把采样器没有使用的噪声写进训练目标。

Flow-GRPO [[22]](#ref-22) 构造与原流具有相同时间边缘分布的随机过程。为看清漂移修正的符号，这里统一用从噪声到数据递增的时间 $u$，记边缘密度为 $p_u$，扩散强度 $g_u$ 只随时间变化。对理想速度场和精确分数函数，可取

$$
\begin{gathered}
dZ_u=b_\theta\,du+g_u\,dW_u,\\
b_\theta=v_\theta(Z_u,u,c)+
\tfrac12 g_u^2\nabla_z\log p_u(Z_u|c).
\end{gathered}
$$

把漂移代入 Fokker–Planck 方程，附加漂移产生 $-\tfrac12g_u^2\nabla\cdot(p_u\nabla\log p_u)$，恰好抵消扩散项 $+\tfrac12g_u^2\Delta p_u$，剩下原来的连续性方程。若采用从大到小的噪声时间，必须同时换算时间方向和漂移符号。有限步长和模型近似都会使实际边缘偏离理想结果。

以线性插值 $Z_u=(1-u)\epsilon+uX$ 为例，$\epsilon\sim\mathcal N(0,I)$ 与数据独立。由 $v=\mathbb E[X-\epsilon|Z_u=z,c]$ 得 $\mathbb E[\epsilon|z,c]=z-uv$，所以内部时刻的分数为 $-(z-uv)/(1-u)$。这给出了用速度预测构造分数的途径，端点处要依照采样器的噪声日程处理。

记修正后的漂移为 $b_\theta$。Euler–Maruyama 一步采样为 $z'=z+b_\theta\Delta u+g_u\sqrt{\Delta u}\xi$，其中 $\xi$ 是独立标准高斯。只要 $g_u>0$，就能用上节的高斯式计算转移比。对同一条件生成一组图像，按最终得分计算 $\hat A_i$，再对随机步骤集合 $\mathcal S$ 求平均，

$$
J_{\rm step}=\frac1{G|\mathcal S|}\sum_i\sum_{t\in\mathcal S}F(\rho_{i,t},\hat A_i).
$$

@fig-lrl-path 上排保存已选 Token，下排保存相邻潜变量。二者都能把终局奖励广播给多步动作，但下排还必须知道时间点、步长和噪声强度。若生成实际使用确定性步骤，就不能把它混进这一组随机转移的密度比。

![离散 Token 与连续去噪轨迹的评分位置](images/trajectory.png){#fig-lrl-path width=87%}

### DiffusionNFT 与 Advantage Weighted Matching

如果只保存最终样本 $x$，仍可以重新抽取时间 $u$ 和噪声 $\epsilon$，构造带已知目标速度 $d=X-\epsilon$ 的插值样本，这里取 $X=x$。训练所需的监督量来自人工加噪过程，因此无需逐步重建生成时的反向转移。

DiffusionNFT [[23]](#ref-23) 把奖励映射到正负样本的权重。记固定旧速度为 $v_o$，当前预测为 $v_\theta$，构造 $v^\pm=v_o\pm\beta(v_\theta-v_o)$。若正向权重为 $q\in[0,1]$，忽略共同尺度，单点的两支回归写成

$$
\mathcal L=q\|v^+-d\|^2+(1-q)\|v^--d\|^2.
$$

令 $\delta=v_\theta-v_o$，展开后得到 $\|v_o-d\|^2+2\beta(2q-1)\langle v_o-d,\delta\rangle+\beta^2\|\delta\|^2$。当 $q$ 穿过 $1/2$，一阶方向反转，二次项仍限制偏移。负反馈在这里通过镜像速度参与学习，直接给普通平方误差加负号会失去这个二次约束。

Advantage Weighted Matching（AWM）[[24]](#ref-24) 从优势加权的去噪更新出发，把匹配目标改写到由最终样本构造的前向过程上。以 Flow Matching 表示，它的核心梯度结构可以写为

$$
-\mathbb E_{x,u,\epsilon}\!\left[
\lambda(u)\operatorname{sg}(\hat A(x,c))\,
\nabla_\theta\|v_\theta(Z_u,u,c)-d\|^2
\right].
$$

这里突出单次更新方向，时间权重、参数化和稳定化项会影响实际实现。相邻反向状态中的一次随机扰动不再直接充当回归目标，训练可以重新抽取多个时间点。带符号的优势也意味着不能把上式当作一个可无限重复最小化的普通非负损失。路径空间研究 [[25]](#ref-25) 尝试在统一假设下比较这些估计器的方差与权重选择，不能据此推断不同采样器、离散步长和裁剪设置会给出相同更新。

### 图像和视频轨迹要存多少数据

设一批有 $B$ 个条件，每个生成 $G$ 个样本，每个样本走 $S$ 步，每步做一次模型求值。潜变量有 $D_z$ 个元素，每个占 $b_z$ 字节。保存初态和每步结果时，

$$
\begin{gathered}
N_{\rm eval}=BGS \\
M_{\rm path}=BG(S+1)D_zb_z \\
M_{\rm end}=BGD_zb_z.
\end{gathered}
$$

$N_{\rm eval}$ 以单样本求值为单位。若整批同时计算，模型调用可以只有 $S$ 次。高阶求解器、多次条件引导会改变每步求值次数。仅保存终点也仍需完成整段生成，节省的是持久保留的中间状态。

<iframe src="images/lab.html?flow" title="图像与视频潜变量的求值和轨迹容量" style="width:100%;height:730px;border:0"></iframe>

默认 $B=8,G=4,S=20$，每张图的潜变量为 $16\times128\times128$，BF16 占 0.5 MiB。共需 640 样本次求值，完整轨迹占 336 MiB，终点仅占 16 MiB。把步数调到 40，前者变成 656 MiB，后者保持不变。恢复 20 步，换成多一个长度为 16 的时间维，轨迹立即增至 5.25 GiB。这里变大的是每个动作本身，模型求值次数没有变化，单次求值的运算量却会改变。

因此需要分开统计采样期的工作空间和更新前留存的轨迹。文本解码的 KV Cache 随上下文增长，训练可以从 Token 重算前缀。去噪采样可以滚动维护当前潜变量，若更新要重新评分相邻状态，就还得保存或重建它们。上述容量都没有算条件特征、时间步、旧对数概率、奖励模型和反向激活。

## 总结与思考

同一道题四答全对时，基于组内分差的奖励梯度为零，价值网络仍可能给出正优势。省去 Critic 后，计算成本转移到生成和验证，收益取决于能留下多少有用的回答。即使回答完全相同，归约分母、概率比粒度和裁剪位置也会改变每个动作的更新。实际排查时，可以先从一条回答复算奖励、掩码和梯度系数，再追溯它由哪个策略、哪组专家或哪一步随机转移生成。最后把丢弃的样本、重放记录和额外模型求值都计入预算，才能判断下一批算力用在哪里最值得。

## 参考与引用

1. []{#ref-1}**原始论文** Jian Hu 等，[REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization](https://arxiv.org/abs/2501.03262)，2025，arXiv:2501.03262
2. []{#ref-2}**原始论文** Ziniu Li 等，[ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models](https://arxiv.org/abs/2310.10505)，2023，arXiv:2310.10505
3. []{#ref-3}**原始论文** Arash Ahmadian 等，[Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)，2024，arXiv:2402.14740
4. []{#ref-4}**原始论文** Zhihong Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)，2024，arXiv:2402.03300
5. []{#ref-5}**原始论文** DeepSeek-AI 等，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)，2025，arXiv:2501.12948
6. []{#ref-6}**原始论文** Qiying Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)，2025，arXiv:2503.14476
7. []{#ref-7}**原始论文** Zichen Liu 等，[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)，2025，arXiv:2503.20783
8. []{#ref-8}**官方文档** Hugging Face，[GRPO Trainer](https://huggingface.co/docs/trl/grpo_trainer)，TRL
9. []{#ref-9}**原始论文** Chujie Zheng 等，[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)，2025，arXiv:2507.18071
10. []{#ref-10}**原始论文** MiniMax 等，[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585)，2025，arXiv:2506.13585
11. []{#ref-11}**原始论文** Chang Gao 等，[Soft Adaptive Policy Optimization](https://arxiv.org/abs/2511.20347)，2025，arXiv:2511.20347
12. []{#ref-12}**原始论文** Devvrit Khatri 等，[The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786)，2025，arXiv:2510.13786
13. []{#ref-13}**原始论文** Tianle Zhong 等，[Diagnosing Training Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference](https://arxiv.org/abs/2605.14220)，2026，arXiv:2605.14220
14. []{#ref-14}**原始论文** Yu Li 等，[On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2610.40945)，2026，arXiv:2610.40945
15. []{#ref-15}**官方文档** verl，[Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)
16. []{#ref-16}**原始论文** Di Zhang 等，[Towards Stable and Effective Reinforcement Learning for Mixture-of-Experts](https://aclanthology.org/2026.acl-long.1165/)，ACL 2026，2026.acl-long.1165
17. []{#ref-17}**官方文档** verl，[Adding DeepSeek V4 support](https://verl.readthedocs.io/en/latest/advance/deepseek_v4_integration.html)
18. []{#ref-18}**模型规范** LLMSys，[LLMSys 参考模型与计算规范](../../../model-spec.md)，V1.2
19. []{#ref-19}**原始论文** Omar Sharif 等，[Disentangling Perception and Reasoning in Multimodal LLMs via Reward Design](https://arxiv.org/abs/2601.00215)，2026，arXiv:2601.00215
20. []{#ref-20}**原始论文** Kevin Black 等，[Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301)，2023，arXiv:2305.13301
21. []{#ref-21}**原始论文** Ying Fan 等，[DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models](https://arxiv.org/abs/2305.16381)，2023，arXiv:2305.16381
22. []{#ref-22}**原始论文** Jie Liu 等，[Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470)，2025，arXiv:2505.05470
23. []{#ref-23}**原始论文** Kaiwen Zheng 等，[DiffusionNFT: Online Diffusion Reinforcement with Forward Process](https://arxiv.org/abs/2509.16117)，2025，arXiv:2509.16117
24. []{#ref-24}**原始论文** Shuchen Xue 等，[Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models](https://arxiv.org/abs/2509.25050)，2025，arXiv:2509.25050
25. []{#ref-25}**原始论文** Yixian Xu 等，[Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View](https://arxiv.org/abs/2608.14430)，2026，arXiv:2608.14430
