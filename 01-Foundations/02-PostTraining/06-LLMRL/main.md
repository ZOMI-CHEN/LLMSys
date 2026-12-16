<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.6 大模型 RL 算法 (DONE)

上一节，LLM 依次写下 `2`、`+`、`3`、`=`、`5`，在最后拿到 1 分。如果同一道题连续采样四次，四条回答都得 1 分，GRPO 给第一个 Token 的奖励优势却是 0。把另外三条回答换掉，保留这条满分回答，它的优势就可能超过 1。训练器究竟从哪些回答中学到了什么？

把五步算式扩展到一道需要写出证明的题。假设验证器按五个等权检查项给分，采样器保留了下面四条回答。为方便复算，长度取整，包含实际采样的结束符，去掉提示和填充。后面比较算法时固定这批数据。

|回答|通过检查项|奖励 $R_i$|动作长度 $T_i$|内容|
|---|---:|---:|---:|---|
|A|5|1.0|512|简短正确|
|B|4|0.8|1,024|缺少一个边界条件|
|C|1|0.2|2,048|只完成第一步|
|D|0|0.0|4,096|冗长且错误|

@fig-rl-map 中间四个节点对应训练器依次要做的决定。先为每条回答找比较基线，再决定哪些组进入更新。随后把奖励分配给有效位置，核对生成和训练时的概率。下方的分叉还要追问，模型接收的是图像，或者输出本身就是图像时，哪一部分仍能沿用？

![从优势估计和采样到策略更新，再到不同模型的生成路径](images/map.png){#fig-rl-map width=80%}

## 大模型策略优化与优势估计

给定问题 $x$，生成第 $t$ 个 Token 前的状态为 $s_{i,t}=(x,y_{i,<t})$。PPO 的 Critic 要根据这个前缀预测未来回报。同一道题有多条回答时，其他回答的成绩也提供了一种估计题目难度的办法。

### 基线能看见多少信息

假设 B 已经写完主体证明，还差最后一个边界条件。Critic 若能识别这个状态，就能给它与 D 不同的价值预测。配合 GAE，可以让同一条回答的前后位置获得不同优势。代价是训练价值网络，保存沿途预测，并让它跟上不断变化的长前缀分布。若最终只判一次分，许多不同前缀共享同一个监督目标。

DeepSeekMath [[4]](#ref-4) 的 @fig-rl-paper 上排有两个黄色的可训练模块，策略模型和价值模型。沿下排从同一个问题出发，策略生成一组回答，奖励经过组内计算后直接得到各条优势。蓝色参考模型仍可为 KL 约束提供概率。省去独立 Critic 后，还需要给回答打分。

![PPO 的价值估计与 GRPO 的组内计算，DeepSeekMath 图 4 [[4]](#ref-4)](images/GRPO.svg){#fig-rl-paper}

从样本估计基线有几种做法。REINFORCE++ [[1]](#ref-1) 使用全局批次统计量规范化优势，同一批中的其他题也会影响尺度。ReMax [[2]](#ref-2) 额外贪心生成一条回答，以它的奖励作同题基线。若这道题贪心就能拿满分，随机采样再拿满分的差值为零。

RLOO（REINFORCE Leave-One-Out）[[3]](#ref-3) 复用同题其他回答。设 $G>1$，$\bar R=G^{-1}\sum_iR_i$。把第 $i$ 条排除在自己的基线外，得到

$$
\begin{gathered}
b_i=\frac{\sum_{j\ne i}R_j}{G-1}=\frac{G\bar R-R_i}{G-1},\\
\hat A_i^{\rm RLOO}=R_i-b_i=\frac{G}{G-1}(R_i-\bar R).
\end{gathered}
$$

A 的基线是 $(0.8+0.2+0)/3=1/3$，优势为 $2/3$。在给定问题后独立采样的假设下，其他回答的奖励不依赖 A 的具体动作，因此基线项乘 A 的得分函数后期望为零。若直接减去包含自己的均值，差值会缩小到原来的 $(G-1)/G$。两种算法即便给出同样的排序，更新尺度也有区别。

### GRPO 如何把一组分数变成动作优势

为什么还要在减去均值之后除以标准差？RLOO 的优势保留了原始分差。若不同问题采用不同的评分尺度，就要进一步决定这些分差在批次中应该有多大的影响。

暂时假设生成分布等于训练侧旧策略，$y_i\sim\pi_{\rm old}(\cdot\mid x)$。只考虑结果奖励时，组相对策略优化（GRPO）把每条回答与组均值比较，再用组内标准差调整尺度。这里采用总体标准差，非零时取精确商，零方差组返回零。实际实现常在分母加入小量 $\varepsilon$。

$$
\begin{gathered}
\sigma_R=\sqrt{\frac1G\sum_i(R_i-\bar R)^2},\\
\hat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon},\\
\hat A_{i,t}=\hat A_i.
\end{gathered}
$$

在 @fig-rl-group 中，四个偏差依次为 $0.5,0.3,-0.3,-0.5$。方差为 $(0.25+0.09+0.09+0.25)/4=0.17$，所以 A 的 512 个动作位置都得到 $0.5/\sqrt{0.17}\approx1.213$。B 虽然漏掉一个条件，仍优于组均值。只凭这个分数，训练器无法定位遗漏发生在哪一步。

![四条回答的共享均值、总体标准差和相对优势](images/group.png){#fig-rl-group}

把实验中的奖励改为 $1,0.9,0.6,0.5$。相对均值的偏差全部减半，RLOO 优势随之减半，GRPO 的分母也减半，因此四个标准化值保持不变。再把四项都调到 1，观察完全相同的分数能否提供相对方向。

<iframe src="images/lab.html#advantage" title="优势估计实验" style="width:100%;height:760px;border:0"></iframe>

### 节省的模型状态与增加的采样

沿用上一节的整数规模估算。每个可训练参数共占 16 字节，冻结的参考参数占 2 字节。设 Actor 有 $P$ 个参数，独立 Critic 有 $cP$ 个，两种方案都保留等规模参考模型，旧策略只保存采样位置的概率。于是 $M_{\rm PPO}=(18+16c)P$，$M_{\rm GRPO}=18P$。按十进制 TB 计，$c=1$ 时 50B Dense 从 1.7 TB 降到 0.9 TB，500B-A40 MoE 从 17 TB 降到 9 TB。

换成等规模独立 Critic 的 MoE 配置，移除 Critic 省下 8 TB。若采样预算从只生成 A 扩展到四条回答，还要多生成 7,168 个 Token。前者是全局逻辑状态，后者是每组新增工作量。每个优化器参数都占空间，即使本次动作没有选中它对应的专家。实验中把 Critic 缩到 Actor 的四分之一，MoE 节省量从 8 TB 降为 2 TB。若共享骨干只增加价值头，应按实际新增参数计算。此处单列骨干，额外的 80B N-gram 表每份 BF16 为 160 GB，若独立全量训练且沿用 16 字节口径则每份为 1.28 TB。生成副本、奖励模型、激活与 KV 缓存也需另计。

<iframe src="images/lab.html#state" title="训练状态实验" style="width:100%;height:760px;border:0"></iframe>

四条回答一共生成 7,680 个 Token。设 $P_a$ 为参与计算的参数规模，对每个矩阵参数计一次乘加，前向约 $2P_aN$，前向加反向约 $6P_aN$。用 50B 和 40B 近似，在相同回答上，按一次更新、等规模 Critic 估算各阶段的累计运算量。

|仅计回答位置，单位 PFLOP|50B Dense|500B-A40 MoE|
|---|---:|---:|
|Rollout 解码|0.768|0.6144|
|Actor 前向与反向|2.304|1.8432|
|Critic 前向与反向（若训练）|2.304|1.8432|
|Reference 前向（若计算）|0.768|0.6144|

若只为 A 采样一次，解码 512 个位置。为了获得这组基线，又生成了 7,168 个位置。额外的解码能否抵消省下的价值计算，取决于实际采样预算与复用次数。按上一节完整词表的矩阵口径，排除输入查表等非矩阵项后，两种骨干分别约 48.888B、38.534B，解码约为 0.751、0.592 PFLOP。提示预填充、注意力、额外的旧价值预测和验证器开销均未计入。串行解码与并行训练的每秒有效算力也不同。

## 可验证强化学习与高效采样

前面假设验证器能给证明的五个检查项打分。实际任务往往更容易核对一个数值、运行一组测试，或者让形式化证明器检查一段证明。验证能力决定了哪些差异能进入奖励。

### 结果验证怎样影响推理路径

RLHF 以人的偏好为监督来源，RLAIF 可以由模型评价回答。可验证奖励强化学习（RLVR）把检查规则做成可执行的验证器。例如要求返回最小正整数解，验证器先解析答案，再检查代入结果和最小性。若只检查代入，任何更大的可行解也会得分。验证程序遗漏的条件会影响下一轮策略。

DeepSeek-R1-Zero 直接从基础模型开始 RL，以正确性和格式等规则提供反馈。看 @fig-rl-verify 时先追踪单次回答的表现。论文按每题 16 次采样估计训练期间的平均正确率，报告 AIME 2024 的 pass@1 从 15.6% 升至 71.0%。这条曲线描述整套训练的进展，不能拆出某一条验证规则的独立作用。

![DeepSeek-R1-Zero 在 AIME 2024 上的训练评估，横轴为 RL 步数，纵轴为准确率，蓝线为 pass@1，红线为 cons@16。DeepSeek-R1 v1 图 2 [[5]](#ref-5)](images/r1-aime.png){#fig-rl-verify}

论文表 2 把最终模型的 pass@1 和 cons@64 分列为 71.0% 和 86.7%。后者对 64 个候选做一致性投票，增加了推理预算。R1 又在推理 RL 前加入冷启动样本，改变最初能采到的回答分布。上图只记录 R1-Zero，无法从中量出冷启动带来的增益。

若把五项检查改成全部通过才得分，四条奖励变成 $(1,0,0,0)$，均值为 $1/4$，标准差为 $\sqrt3/4$。A 的优势为 $\sqrt3$，B、C、D 都是 $-1/\sqrt3$。B 的更新方向翻转了。终局分数可以提高整条成功推理路径的出现概率，其中碰巧得到正确答案的错误推导也可能一起被强化。

### 一个混合组需要生成多少条回答

固定问题，假设每条回答独立同分布，单次成功率是 $p$。全对与全错互斥，剩余事件恰好是二值奖励有组内差异，概率为

$$
q(p,G)=1-\underbrace{p^G}_{\text{全对}}-\underbrace{(1-p)^G}_{\text{全错}}.
$$

DAPO [[6]](#ref-6) 的动态采样过滤缺乏正确性差异的组，再补采到目标批量。若固定 $p$ 且每组独立，等到一个混合组平均要采 $1/q$ 组，生成 $G/q$ 条回答。实验默认 $p=0.1,G=8$，混合概率约 56.95%，平均需要 14.05 条回答。把 $G$ 增至 32，混合概率升到 96.57%，每个混合组的代价也增到约 33.14 条。

<iframe src="images/lab.html#sample" title="组采样概率实验" style="width:100%;height:760px;border:0"></iframe>

如果关心保留下来的回答数量，等长假设下每生成一条平均保留 $q$ 条。如果关心覆盖多少道不同的题，每生成一条只得到 $q/G$ 个混合组。两个指标可能支持不同的组大小。对难度不同的题，应先逐题计算 $q$ 再平均。重复解码高度相关时，独立假设还会高估对照机会。

把 $G=8$ 的例子扩展到收齐 100 个混合组。下表假定逐组补采，每条都单独验证，单次验证耗时为 $v$ 秒，未计并发和批末超采。所有读数都是期望值。

|生成量|保留量|验证与补采成本|
|---|---|---|
|$100/q\approx175.58$ 组，约 1,405 条|100 组，800 条|约 $1405v$ 验证秒，其中约 605 条来自首批 100 组以外的补采|

@fig-rl-dapo 的两条竖线标出了到达相近评测水平的步数。开启动态采样后约在 2,300 步达到对照组约 6,000 步的水平。论文还报告该设置下收敛用时缩短。图的横轴只计更新步，实际复现时应把生成、验收与补采的设备占用都纳入分母，用保留的混合组数除以总 GPU 小时。

![DAPO 的 Qwen2.5-32B 数学推理基线，横轴为训练步，纵轴为 AIME avg@32，对照开启与关闭动态采样。原图 6 [[6]](#ref-6)](images/dapo-sampling.svg){#fig-rl-dapo width=78%}

再看 @fig-rl-select，左图用已经生成的结果过滤零方差组，右图根据历史通过率改变下一轮选题，跳过通过率至少 0.9 的题。前者已经付出验证成本，后者可以少生成一部分容易题。两组对照的拟合渐近通过率均有提高，训练集分布也随选题发生变化。

![ScaleRL 的 8B Dense 数学任务，横轴为千 GPU 小时，纵轴为验证通过率。左侧比较零方差过滤，右侧比较自适应选题与均匀采样。原图 6(a,b) [[7]](#ref-7)](images/selection.png){#fig-rl-select}

ScaleRL [[7]](#ref-7) 图 1 以累计 GPU 小时跟踪验证集表现。做类似预算比较时，还可记录 $\sum_{\text{保留组}}\sum_i T_i/\text{GPU 小时}$，并把被过滤组的生成、验证和等待计入分母。这个量表示单位预算进入更新的动作位置数。结合固定验证集的成功率，才能判断更多位置是否真的改善策略。

## 策略更新与优化粒度

D 的负优势绝对值与 A 一样大，长度却是 A 的八倍。训练器应当给两条回答相同的总权重，还是给每个动作相同的系数？即使分母已经选好，还要决定一个概率异常的位置会影响自己，还是影响整条回答。

### 从一行梯度读出五个选择

令 $m_{i,t}$ 标记有效动作，$T_i=\sum_t m_{i,t}$。只看策略项，用梯度上升记号，把各算法在当前参数下的局部梯度写成

$$
\hat g=\frac1Z\sum_{i,t}m_{i,t}\,w_{i,t}\,\hat A_{i,t}
\nabla_\theta\log\pi_\theta(y_{i,t}\mid s_{i,t}).
$$

$Z$ 是公共分母，$w$ 可以包含逐回答的长度因子、概率比和门控。这里的 $w$ 已经是求导后的系数。若用自动微分直接构造 $w\log\pi_\theta$，要留意是否会额外求一次 $w$ 的导数。以下以 $J$ 表示最大化目标，框架最小化的策略损失为 $-J$，参考 KL 与熵项单独计算。

读 @fig-rl-axes 时，前三行先固定优势、样本和归约分母。后两行决定在哪里计算新旧概率比，越界时梯度还保留多少。改变其中一行，就能在同一批回答上单独观察它的作用。

![优势、采样、归约、概率比与梯度权重的分工](images/axes.png){#fig-rl-axes}

### 长度归一化改变了谁的权重

令 $\ell_{i,t}$ 为未归约的单位置损失。原始 GRPO 先对每条回答求均值，再对回答求均值。DAPO 把有效位置放进同一个分母。写成同一组的形式为

$$
\begin{gathered}
L_{\rm GRPO}=\frac1G\sum_i\frac{\sum_t m_{i,t}\ell_{i,t}}{T_i},
\\ L_{\rm DAPO}=\frac{\sum_{i,t}m_{i,t}\ell_{i,t}}{\sum_i T_i}.
\end{gathered}
$$

先只取 A 和 D，冻结优势以隔离归约差异。两条等权时，A 的每个位置占 $1/1024$，D 的每个位置占 $1/8192$。逐 Token 平均时，二者每个位置都占 $1/4608$。于是 D 的整条权重从 $50\%$ 升到 $4096/4608=88.89\%$。在实验中把两条都改成 512 个 Token，两种分母就给出相同的系数。

<iframe src="images/lab.html#length" title="归约方式实验" style="width:100%;height:760px;border:0"></iframe>

回到四条回答，GRPO 下每条占 $1/4$，DAPO 下 A 至 D 依次占 $1/15,2/15,4/15,8/15$。这只是损失前的系数。若 D 的某些位置已被裁剪，或者不同位置的参数梯度方向相反，整条梯度的范数就不会按这个比例增长。

Dr.GRPO [[8]](#ref-8) 还去掉了另一层随样本变化的缩放。两道题上同样的偏差 0.1，除以 0.5 和 0.1 后分别变成 0.2 和 1。采用 $R_i-\bar R$ 可以保留原始差值。再用固定长度上限 $T_{\max}$，令分母为 $GT_{\max}$，就去掉了逐回答的 $1/T_i$。它和 DAPO 都能让同批有效位置等权，但当批次实际总长度改变时，固定分母会保留总长度对梯度尺度的影响。

用实际训练检查这个推断。@fig-rl-dr 上排的奖励曲线接近，右图中 GRPO 的平均输出却继续增长，到第 150 步附近已超过 1,000 个 Token，Dr.GRPO 约为 500。下排分开统计正确和错误回答后，差距主要出现在错误回答。最右侧五项评测的均分没有随长度差距同步拉开。这里同时改了两种归一化，不能把全部差异归给 A/D 例子里的长度分母。

![Qwen2.5-1.5B 在 MATH 上训练，横轴为策略迭代步，纵轴依次为训练奖励与长度、评测中正确和错误回答的长度及五项均分。Liu 等图 5 [[8]](#ref-8)](images/dr-grpo.svg){#fig-rl-dr}

### 概率比在何处计算

记 $l_{i,t}^{\theta}$ 和 $l_{i,t}^{\rm old}$ 为同一前缀下实际选中动作的两份对数概率。逐 Token 比率、完整序列似然比和 GSPO [[9]](#ref-9) 的长度归一化比率分别为

$$
\begin{aligned}
\rho_{i,t}&=\exp(l_{i,t}^{\theta}-l_{i,t}^{\rm old}),\\
\rho_i&=\prod_{t:m_{i,t}=1}\rho_{i,t},\\
s_i&=\rho_i^{1/T_i}=\exp\left(\frac{\sum_t m_{i,t}\log\rho_{i,t}}{T_i}\right).
\end{aligned}
$$

若每个位置的比率都为 1.01，512 个位置连乘得到约 163，4,096 个位置就超过 $10^{17}$。两条的 $s_i$ 都为 1.01。几何平均便于在不同长度上比较变化幅度，它改变了重要性权重，不能据此宣称实现了完整轨迹的无偏换分布。

定义裁剪代理项 $C(r,A)=\min\{rA,\operatorname{clip}(r,l,h)A\}$。PPO 与原始 GRPO 在每个动作上计算 $C$，GSPO 对整条回答计算 $J=G^{-1}\sum_i C(s_i,\hat A_i)$。在未受裁剪限制的一侧，链式法则给出

$$
\nabla_\theta s_i=\frac{s_i}{T_i}\sum_t m_{i,t}\nabla_\theta l^\theta_{i,t}.
$$

例如让 A 的 512 个动作循环使用 $1.30,0.90,0.70,1.10$。几何平均为 $(1.30\times0.90\times0.70\times1.10)^{1/4}\approx0.97425$。为对照统一取区间 $[0.8,1.2]$。对于正优势，逐位置裁剪会让 128 个比率为 1.30 的位置失去该项梯度。序列比仍在区间内，GSPO 让全部位置参与。若 $s_i$ 越过上界，整条正优势回答又会同时失去该项梯度。实际两种比率的波动尺度不同，阈值要分别校准。

GSPO-Token 把数值相同的序列权重分配到动作上，用 $\operatorname{sg}(s_i)\exp(l^\theta_{i,t}-\operatorname{sg}(l^\theta_{i,t}))$ 构造局部比率。$\operatorname{sg}$ 表示停止梯度。前向值仍为 $s_i$，反向只经过当前位置，因此可以给不同 Token 指定不同优势。对偶发的 MoE 路由变化，序列平均能减弱单个异常值的影响，也可能掩盖局部误差。

::: {.callout-note collapse="true"}
### 一条回答被裁剪，统计时算几个 Token？

若 GSPO 把一条长 512 的回答整体裁掉，按 Token 统计就计 512 个。给每条回答的裁剪指示量乘以有效长度，再除以全批有效长度，才能和逐位置统计放在同一横轴上。

@fig-rl-clip 中 GSPO 和 GRPO 的平均裁剪比例分别为 0.15 和 0.0013。实验用的左右裁剪幅度分别为 $(0.0003,0.0004)$ 和 $(0.2,0.27)$。两种比率的尺度和门控单位都变了，裁剪比例不能直接充当样本效率。

![Qwen3-30B-A3B-Base 冷启动后的推理 RL，纵轴为方法，横轴为训练中被裁剪的 Token 平均占比。GSPO 图 2 [[9]](#ref-9)](images/clipping.svg){#fig-rl-clip width=82%}
:::

### 硬裁剪、限幅与软门控

在正优势下，$\rho>h$ 时 $C$ 选中常数 $hA$，梯度为零。在负优势下，$\rho<l$ 时才截断。反方向的变化依然需要纠正。DAPO 的 Clip-Higher [[6]](#ref-6) 将上下界分开设定，例如保持下界 0.8，把上界从 1.2 放宽到 1.28。其余三项改动分别是前面的动态采样、逐 Token 归约，以及在长度预算附近逐步加入超长惩罚。最后一项改变奖励，会先影响组内基线。

MiniMax-M1 的 CISPO [[10]](#ref-10) 把裁剪放到重要性权重上。以下省略下标，把 $\hat A$ 视为常数，

$$
J_{\rm CISPO}=\frac1Z\sum_{i,t}m_{i,t}
\operatorname{sg}\big(\operatorname{clip}(\rho,l,h)\big)\hat A\log\pi_\theta.
$$

因此即使 $\rho=1.30$ 超过上界 1.2，梯度系数仍为 1.2。若忘记停止梯度，区间内部会多出 $\log\pi_\theta\nabla_\theta\rho$ 一项。硬裁剪限制目标继续改善的空间，CISPO 限制乘到对数概率梯度上的比率。

上式是通用写法，下面的实验和复算表都用 $[0.8,1.2]$ 做双侧教学限幅。MiniMax-M1 论文公式（5）后明确说明，实际实验把下侧幅度设得足够大，只调上界。若 $\rho=0.3$，教学版把权重抬到 0.8，论文设置仍保留 0.3。在实验中切换限幅方式即可验证，两种模式都固定上界为 1.2，便于单独观察下界。

::: {.callout-note collapse="true"}
### MiniMax 的两倍加速按什么算？

@fig-rl-minimax 的箭头连接两条曲线达到相近 AIME 分数的位置。作者报告 CISPO 大约用 DAPO 一半的训练步达到该水平。

若每步生成长度、等待时间或设备数不同，步数减半并不保证 GPU 小时也减半。这里的对照模型是 Qwen2.5-32B-Base。

![Qwen2.5-32B-Base 上的 GRPO、DAPO、CISPO，横轴为训练步，纵轴为 AIME 2024 avg@32。MiniMax-M1 图 2 [[10]](#ref-10)](images/minimax.svg){#fig-rl-minimax width=76%}
:::

SAPO [[11]](#ref-11) 按优势正负选择 $\tau_+$ 或 $\tau_-$。令 $p_\tau=\operatorname{sigmoid}(\tau(\rho-1))$，用 $f_\tau(\rho)=4p_\tau/\tau$ 乘优势。先对比率求导，再对当前对数概率求导，得到

$$
\begin{gathered}
f'_\tau(\rho)=4p_\tau(1-p_\tau),\\
\frac{\partial(f_\tau\hat A)}{\partial\log\pi_\theta}
=\hat A\,\rho\,4p_\tau(1-p_\tau).
\end{gathered}
$$

沿 @fig-rl-sapo 从左往右读。左图橙线越过上界后水平延伸，右图对应的导数立即降到零。软门控在两侧平滑衰减。原图右侧画的是 $f'_\tau(\rho)$，还要乘 $\partial\rho/\partial\log\pi_\theta=\rho$ 才能和下面实验比较。例如 $\rho=1.25,\tau=4$ 时，原图纵坐标约为 0.786，乘 1.25 后约为 0.983。

![正优势下的解析曲线，横轴为新旧概率比，左为代理目标，右为目标对比率的导数，对照硬裁剪与不同温度的软门控。SAPO 图 1 [[11]](#ref-11)](images/sapo.svg){#fig-rl-sapo}

实验纵轴统一取去掉优势和归约因子的**对数概率梯度系数**。默认正优势、$\rho=1.25$、$\tau_+=4$，四个系数依次为 0、1.25、1.2、约 0.983。切换成负优势并将比率移到 0.7，前两条线重合为零。增大温度时，SAPO 在 1 附近保留高权重的范围缩小。

<iframe src="images/lab.html#gate" title="梯度权重实验" style="width:100%;height:760px;border:0"></iframe>

### 用同一批 logprob 复算

先固定 A 的优势为 $a=0.5/\sqrt{0.17}$。下表每行只换一项，给出 A 的第一个位置乘在 $\nabla\log\pi_\theta$ 前的有符号系数。第一行和第二行采用四条回答，第三行沿用 A 的循环比率。

|只改变哪一项|固定条件|两种结果|
|---|---|---|
|归约|$\rho=1$，不触发裁剪|序列等权 $a/2048$，位置等权 $a/7680$|
|门控|逐位置，$\rho=1.30$，上界 1.2，分母 7,680|硬裁剪为 0，权重限幅为 $1.2a/7680$|
|概率比粒度|同一硬裁剪区间，分母 $4\times512$|位置比 1.30 给 0，序列比 0.97425 给 $0.97425a/2048$|

把三行放在一起看，第一行只改变尺度，第二、三行都能让原先为零的系数重新出现，原因分别是保留越界权重和改变触发裁剪的单位。

下面的代码展示 A 的第一个有效位置如何参与更新。假设旧策略给它 0.10，当前策略给它 0.13，实际采样策略给它 0.08。先单独计算新旧比率，再保留旧策略与采样策略之比，方便检查偏差来源。

```python
from math import exp, log, sqrt

old, new, behavior = map(log, (0.10, 0.13, 0.08))
ratio = exp(new - old)
correction = exp(old - behavior)
advantage = 0.5 / sqrt(0.17)
grpo = (ratio if ratio <= 1.2 else 0.0) * advantage / (4 * 512)
cispo = min(1.2, max(0.8, ratio)) * advantage / 7680
```

这里计算的是正优势位置的上升系数，暂未乘分布修正。GRPO 得 0，CISPO 教学版得约 $1.895\times10^{-4}$。[逐位置复算程序](images/replay.py) 让四条回答轮换前面的四个概率比，用同一份奖励和掩码生成各列。加入提示和填充后共有 7,688 行位置，其中 7,680 行有效。程序把每条回答内部的系数相加，得到以下对照。

|方法|本例分母与权重|A 系数和|D 系数和|
|---|---|---:|---:|
|RLOO|旧策略处，序列得分函数求和后除以 4|85.3333|−682.6667|
|GRPO|组标准化，逐序列平均|0.2046|−0.2501|
|Dr.GRPO|只去均值，固定分母 $4\times4096$|0.0105|−0.1031|
|DAPO|逐 Token 平均，上界 1.28|0.0546|−0.5336|
|GSPO|序列比裁剪，逐序列平均|0.2954|−0.2954|
|CISPO 教学版|双侧限幅，逐 Token 平均|0.0808|−0.6468|
|SAPO|温度 4 和 8，逐 Token 平均|0.0676|−0.3753|

以 A 的 GRPO 为例，每四个位置的系数之和正比于 $0+0.9+0.7+1.1$。整条合计为 $(0.5/\sqrt{0.17})(2.7/4)/4\approx0.2046$。RLOO 这一列保留序列对数概率的求和，因此量级随长度增长。表中各列明确指定了教学归约，未模拟各论文的完整训练配置。系数和可以检查分母，无法代替乘上不同参数梯度后的向量和。

### 从启动脚本读到训练曲线

在 verl 的 [DAPO 配方说明](https://github.com/verl-project/verl-recipe/blob/main/dapo/README.md) [[23]](#ref-23) 中，四项改动分属采样、损失和奖励计算。对照 [Qwen2.5-32B 启动脚本](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh) [[24]](#ref-24)，每题生成 16 条回答，目标训练批含 512 道题。

下面摘出传给训练器的配置覆盖项，按启动脚本展开变量。

```ini
# 同题按正确性差异筛组，最多生成 10 批
algorithm.filter_groups.enable=True
algorithm.filter_groups.metric=acc
algorithm.filter_groups.max_num_gen_batches=10

# 用有效动作总数归约
actor_rollout_ref.actor.loss_agg_mode=token-mean

# 左右幅度对应裁剪区间 [0.80, 1.28]
actor_rollout_ref.actor.clip_ratio_low=0.20
actor_rollout_ref.actor.clip_ratio_high=0.28

# 最后 4,096 个位置进入长度惩罚区间
data.max_response_length=20480
reward_model.overlong_buffer.enable=True
reward_model.overlong_buffer.len=4096
reward_model.overlong_buffer.penalty_factor=1.0
```

例如 D 长 4,096，在这份配置中距离惩罚起点 16,384 还很远。它在四样本表中的高权重来自动作多。若只改 `overlong_buffer`，首先改变的是过长回答的奖励，继而改变同题其他回答的优势。

真正比较训练收益时，换到同一研究设置。ScaleRL [[7]](#ref-7) 在 PipelineRL-8 基线上比较三种损失。@fig-rl-loss 的星号是观测值，虚线延伸到拟合区间。图例中拟合的渐近通过率 $A$ 分别是 CISPO 0.595、GSPO 0.590、DAPO 0.520。固定预算看同一横坐标上的实测点，预测继续训练的趋势才读 $A$。这组结果没有测试 SAPO，也不能把三个拟合值解释成单独调整裁剪上界的收益。

![ScaleRL 的 8B Dense 可验证数学任务，横轴为千 GPU 小时，纵轴为验证通过率，双对数坐标下对照三种损失。原图 5(a) [[7]](#ref-7)](images/loss_type.png){#fig-rl-loss width=76%}

## 训练推理一致性与 MoE RL

上面的第一个位置还有一个尚未使用的数字。样本由概率 0.08 的策略产生，训练器重算出的旧概率却是 0.10。即使暂时不更新模型，按训练侧旧分布推导的估计式也已经面临采样偏差。

### 把两个概率比分开记录

@fig-rl-gap 左边的生成引擎保存实际行为分布 $\mu$ 的 logprob，右边训练引擎在同一前缀上计算旧策略 $\pi_{\rm old}$ 和当前策略 $\pi_\theta$ 的 logprob。冻结参考策略 $\pi_{\rm ref}$ 用于约束漂移，通常不承担采样分母的角色。

![生成与训练两侧的概率记录、偏差来源和修正位置](images/mismatch.png){#fig-rl-gap}

给定同一个前缀和有支持的动作，可以直接约去中间的旧策略概率，

$$
\frac{\pi_\theta(a\mid s)}{\mu(a\mid s)}
=\underbrace{\frac{\pi_\theta(a\mid s)}{\pi_{\rm old}(a\mid s)}}_{\text{策略更新}}
\underbrace{\frac{\pi_{\rm old}(a\mid s)}{\mu(a\mid s)}}_{\text{采样修正}}.
$$

前例的两项分别为 1.30 和 1.25，乘积为 1.625。若开始更新时 $\pi_\theta=\pi_{\rm old}$，第一项等于 1，第二项仍可能偏离 1。应先对齐输入模板、位置、温度、采样截断和动作掩码。若行为策略经过 Top-p 截断，保存截断前的概率会误报采样分布。若目标分布在被截掉的动作上仍有概率，现有样本也无法恢复那部分期望。

Zhong 等 [[12]](#ref-12) 研究了固定版本下的执行差异，排查时要考虑精度、量化、并行归约顺序和算子实现。Li 等 [[13]](#ref-13) 进一步区分了数值误差与异步更新造成的策略滞后。工程排查可以先固定权重重放同一批前缀，再按采样版本与训练版本之差分桶。前一项异常应检查执行路径，后一项过大可以限制队列深度、加快同步或过滤过旧轨迹。

@fig-rl-vexact 把同一批中每个位置的 $\delta_t=\log\pi_{\rm old}^{\rm train}-\log\mu^{\rm rollout}$ 取绝对值。右图均值很长一段时间接近零，左图最大值却多次逼近 1。此时两端对同一个动作给出的概率相差约 $e$ 倍。作者另在表 1 用相同的 Qwen3-8B BF16 权重重放 AIME 2024 前缀，单词 `that` 的 logprob 从 −0.694 变成 −0.827，训练端首选甚至换成了标点和换行。

![Qwen3-1.7B 在 DAPO 数学数据上的 GRPO，横轴为全局步数，纵轴为两引擎的绝对 logprob 差，左取批内最大值，右取均值。VeXact 图 1(a,b) [[12]](#ref-12)](images/vexact.png){#fig-rl-vexact}

排查时先让两端对同一条已采样回答打分。若各自重新生成，第一次选词不同以后，两个引擎看到的前缀也会改变。

|待区分的变化|固定条件与复算|应保存的读数|
|---|---|---|
|引擎数值误差|同权重、同前缀和同一采样变换，两端分别打分|逐位置差值、均值、尾部分位数和最大值|
|策略滞后|训练端先载入采样版本复算，再换到更新前的版本，保持引擎不变|两次训练端 logprob 之差和版本间隔|
|专家路由变化|在上述两个对照中逐层比较 Top-k 集合，并分别测试自由路由和重放|重合度、层号、专家负载、编号来自生成端还是训练端|

### 修正权重会集中到多少样本

设 $u_t=\pi_{\rm old}/\mu$。逐位置乘 $u_t$ 修正给定前缀的动作分布，早期动作造成的前缀分布差异仍在。完整序列修正要连乘 $\prod_t u_t$。在可逐步分解的期望中也可考虑截至当前位置的前缀乘积。长轨迹上极端权重可能主导估计。

截断重要性采样（TIS）令 $\tilde u=\min(u,C)$，保留限幅后的贡献。权重掩码可以把越界样本直接置零。两者都会引入偏差。比较时应同时记录被截断比例、被过滤比例和非负权重的有效样本量

$$
\mathrm{ESS}=\frac{(\sum_j u_j)^2}{\sum_j u_j^2}.
$$

四条轨迹的权重若为 $(1,1,1,9)$，ESS 为 $144/84\approx1.71$。截到 3 后为 $36/12=3$。丢掉最后一条后也为 3，但它的奖励已完全消失。ESS 可以诊断权重集中，不能说明估计无偏。若全部权重为零，应该跳过该批并检查采样配置。

在 verl 的 Rollout Correction [[25]](#ref-25) 中应分开看重要性加权与拒绝采样。上例限幅保留四条，接收率 100%，过滤只保留三条，接收率 75%。两者 ESS 相同，还要用独立验证集比较同预算表现，并核对被拒样本是否集中在长回答或特定题型。

### 专家路径为什么也要重放

在 @fig-rl-route 左侧，路由器选中 E1 和 E3，右侧改选 E2 和 E3。若 E1、E2 的分数接近 Top-k 边界，一个很小的数值扰动就能改变参与计算的专家。后续隐藏状态、动作概率和接收梯度的专家参数都会随之变化。可以对每层记录 $1-|S_{\rm rollout}\cap S_{\rm train}|/k$，图中为 $1/2$。

![同一 Token 的两次 Top-2 路由，绿色表示选中专家](images/route.png){#fig-rl-route width=68%}

结合 Zhang 等 [[14]](#ref-14) 对路由变化的分析，可以分开测量同版本重放出现的路径不一致与参数更新后的路由漂移。verl 的 Routing Replay [[15]](#ref-15) 提供两种记录位置。R2 在训练侧重算旧 logprob 时记录专家编号，在 Actor 更新时重放。R3 从 Rollout 后端记录编号，再交给训练侧使用。因此只有 R3 能直接带回图左侧的选择。

|verl 模式|记录路径|重放范围|
|---|---|---|
|R2|Megatron 在 Actor 计算旧 logprob 时记录|同一训练后端更新 Actor 时复用|
|R3|vLLM 在生成时记录，随轨迹传回|Megatron 重放生成端路径，覆盖打分与更新所需位置|

以文档的 DeepSeek V4 集成为例，vLLM 返回全部 MoE 层，Megatron 还要对齐前三层哈希路由，否则张量形状正确也会错层。R3 的掩码还要覆盖影响回答 logits 的前缀行，不能直接复制策略损失掩码。下面的 48 层教学模型单独按全层学习路由计算。

@fig-rl-replay 中，橙线起初与紫线接近，随后训练奖励下降，重放组则继续上升。作者在这组 MoE 的 GRPO 训练中缓存旧策略的选择，更新时复用。该实验没有直接比较 verl 的 R2 与 R3，纵轴也没有给出独立测试集成绩。

![GSPO 论文的 Qwen3-30B-A3B 系列 MoE 推理训练，横轴为训练计算投入，纵轴为训练奖励，对照 GRPO 开关路由重放。原图 3 [[9]](#ref-9)](images/routing_replay.svg){#fig-rl-replay}

固定入选编号后，如果重新计算入选专家的门控权重，路由器仍可通过这些连续权重接收梯度。若连权重也作为常量缓存，这条梯度路径就会改变。长期强制旧路径还会限制新路由的选择，应并列观察自由路由下的专家负载、路由差异和验证分数。

假设记录 $N$ 个位置、$L_{\rm MoE}$ 层，每层选 $k$ 个路由专家，每个编号 $b_e$ 字节，只存编号需要

$$
M_{\rm route}=NL_{\rm MoE}kb_e.
$$

500B-A40 MoE 有 48 层，每层从 256 个路由专家中选 16 个，另有一个始终执行的共享专家。用 2 字节存一个编号，四条回答需要 $7680\times48\times16\times2=11.25$ MiB。若还要重放提示位置，$N$ 应按实际记录位置重算。打包元数据、门控分数和多卡复制均未计入。

<iframe src="images/lab.html#route" title="路由成本实验" style="width:100%;height:760px;border:0"></iframe>

实验保留专家总数，只改变每个位置选中的数量。每个专家有 $3\times6144\times2176=40{,}108{,}032$ 个参数。把 Top-k 从 16 改成 8，编号降到 5.625 MiB，激活骨干减少 $48\times8\times40{,}108{,}032$ 个参数，约从 39.34B 降到 23.94B。完整骨干仍约 501.385B。这个结构实验只估计资源变化，不能据此推断训练质量。

## 多模态大模型 RL

把题目换成一张折线图，要求模型找出增幅最大的月份。模型既要读对坐标，又要算对差值。若输出仍是文字，动作概率可以继续按 Token 分解，变化发生在条件输入、验证器和共享计算上。

### 读图与时序定位的两种奖励

给定文本、图像、视频和音频，条件策略写成 $\pi_\theta(y\mid x_{\rm text},x_{\rm image},x_{\rm video},x_{\rm audio})$。在 @fig-rl-modal 中，图像和任务提示构成观测，模型写出的描述、推理与答案是动作。Sharif 等比较不同奖励设计，分别检查格式、结果或中间内容。下文用简化的两项打分演示它们怎样改变组内排序。

![Qwen2.5-VL-7B 视觉推理训练，对照不同验证信号怎样进入 GRPO。Sharif 等图 1 [[16]](#ref-16)](images/visual-reward.png){#fig-rl-modal}

假设图中一至三月的数值是 12、15、23。要求回答同时给出读数和最大增幅对应的月份。用 $R=0.4R_{\rm read}+0.6R_{\rm answer}$，两个分量各取 0 或 1。四条回答分别为两项都对、只答对月份、只读对数、两项都错，奖励便是 $(1,0.6,0.4,0)$。均值为 0.5，标准差为 $\sqrt{0.13}$。只猜对月份的回答仍获正优势。若读数是必要条件，可以改用乘积，或者更换图中数值并同步改变答案，检查模型是否依赖视觉证据。Sharif 等 [[16]](#ref-16) 分别考察了感知与推理对结果的影响。

@fig-rl-time 把问题换成「这段动作发生在什么时候」。图中取出菜板的标注区间为 13.5 至 18.1 秒，Time-R1 预测为 13.4 至 18.2 秒。Time-R1 把视频帧与问题作为观测，模型生成事件描述和起止时间戳。训练使用模板奖励和时间戳感知的 tIoU 奖励。下面只取普通时间交并比做几何演算，省去项目中的格式和时间戳处理。

![Time-R1 的视频时序定位与问答，比较模型对事件边界的预测及其推理过程。Wang 等项目原图 [[26]](#ref-26)](images/time-r1.png){#fig-rl-time}

视频定位则可以直接比较时间区间。目标为 $[10,18]$ 秒，预测为 $[12,20]$ 秒，时间交并比为 $6/10=0.6$。另外三个候选若得 1、0.4 和 0，预测 0.6 的回答优势为 $0.1/\sqrt{0.13}\approx0.277$。若输出是时间戳字符串，这个优势只广播到采样输出，视频帧位置的动作掩码为 0。连续坐标头则需要其自身的密度或训练目标。音频问答也要区分输入音频特征、输出文本与采样的音频码。

### 一次编码能供多少条回答使用

假设一张图变成 1,024 个视觉位置，文字提示有 256 个位置，每个候选生成 512 个 Token，$G=8$。逐条独立执行要编码八次图像，策略共处理 $8(1024+256+512)=14{,}336$ 个位置。冻结编码器且预处理相同时，复用视觉特征可省七次编码。若生成引擎还能共享完整前缀 KV，理想情况下只需处理 $1280+8\times512=5376$ 个不同位置。仅缓存图像特征时，语言骨干仍可能重复处理前缀。

|生成侧复用范围|视觉编码次数|骨干的条件位置|输出位置|合计位置|
|---|---:|---:|---:|---:|
|候选独立|8|10,240|4,096|14,336|
|只复用视觉特征|1|10,240|4,096|14,336|
|再共享完整前缀 KV|1|1,280|4,096|5,376|

共享后减少的是重复处理的前缀位置。生成每个新 Token 时，注意力仍要读取可见的前缀状态。

训练侧即使给输入打零掩码，回答仍会关注视觉位置。联合训练编码器时，可以共享同一计算图并汇总各分支梯度，跨参数更新复用已分离的旧特征则会丢失当前编码器的梯度。若另有多模态奖励模型，还要按它的输入分辨率和候选数计费。SAPO 在 Qwen3-VL 上也报告了实验 [[11]](#ref-11)，其逐位置门控作用在输出动作上，编码与验收的开销仍需单独测量。

## Diffusion 与 Flow Matching RL

现在要求模型直接画出「红球在蓝盒左侧」的图片。可以用检测器检查物体、颜色与相对位置，却找不到一个表示「左侧」的输出 Token。要让这项反馈改变生成过程，可以沿随机去噪路径计算梯度，也可以对生成结果重新加噪，训练带奖励权重的匹配目标。

### 从最终图片回到每次去噪

成图交给同一个检测器打分，更新时却可以使用两套不同的数据。@fig-rl-diff 上排用蓝框保存反向采样的相邻状态，更新时重算每一步的转移概率。下排只保留成图潜变量 $x_0$，沿红线重新加噪，在新采的时刻学习速度场。先看上排为什么要留下整条路径。

![条件图像生成中保存的训练数据，上排为反向随机轨迹，下排为前向加噪。DiffusionNFT 图 2 [[20]](#ref-20)](images/method1-crop.png){#fig-rl-diff}

DDPO [[17]](#ref-17) 将条件 $c$ 下的一次随机去噪写为轨迹 $\tau=(z_T,z_{T-1},\ldots,z_0)$。初始噪声分布与参数无关，最终奖励 $R(z_0,c)$ 可以来自不可微的检测器。设转移具有可求导密度，

$$
\begin{gathered}
p_\theta(\tau\mid c)=p(z_T)\prod_{t=1}^{T}p_\theta(z_{t-1}\mid z_t,t,c),
\\ J=\mathbb E_{\tau\sim p_\theta}[R(z_0,c)].
\end{gathered}
$$

对期望求导，代入 $\nabla p=p\nabla\log p$。连乘取对数后变成求和，初始噪声的导数消失，得到

$$
\nabla_\theta J=\mathbb E_\tau\big[R(z_0,c)\,U_\theta(\tau)\big],
$$

其中每一步贡献的得分函数相加得到

$$
U_\theta(\tau)=\sum_{t=1}^T\nabla_\theta\log p_\theta(z_{t-1}\mid z_t,t,c).
$$

若每步方差固定，更新均值相当于按奖励调整模型对已采样下一状态的偏好。DPOK [[18]](#ref-18) 进一步用 KL 正则限制微调策略偏离预训练模型。这里的 KL 可以沿去噪转移估计，和直接计算最终图像分布的 KL 有不同的计算要求。

### 确定性求解器如何得到随机转移

Flow Matching 常用 $\mathrm dz_t=v_\theta(z_t,t,c)\mathrm dt$ 生成。给定初值和确定性求解器，下一状态是一个点，无法直接套用普通高斯转移的概率比。Flow-GRPO [[19]](#ref-19) 公式（7）在从噪声向数据积分的时间方向上加入随机项，同时修正漂移，使连续过程在相应条件下保持原有的时刻边缘分布，

$$
\begin{aligned}
b_\theta&=v_\theta(z_t,t,c)-\frac{\sigma_t^2}{2}\nabla_z\log p_t(z_t\mid c),\\
\mathrm dz_t&=b_\theta\mathrm dt+\sigma_t\mathrm d\bar W_t.
\end{aligned}
$$

@fig-rl-flow 从提示词开始，把随机采样、成图评分和优化串起来。采样阶段只走 10 步，先为同一提示取得可比较的候选。验证器只看最终图像，更新时却要回到采样时刻，找到连续两个潜变量和旧策略在这里的转移密度。

![Flow-GRPO 图 2，文本生成图像时从 ODE 转到 SDE，缩短采样轨迹，再以组内奖励更新生成策略 [[19]](#ref-19)](images/flow-grpo.png){#fig-rl-flow}

沿修正后的漂移 $b_\theta$，用步长 $\Delta>0$ 从 $t$ 走到 $t-\Delta$，一次 Euler 离散化给出均值 $m_\theta=z_t-\Delta b_\theta$ 和协方差 $\sigma_t^2\Delta I$。在噪声强度相同且非零时，高斯归一化项相消，

$$
\log\rho_t=
\frac{\|z_{t-\Delta}-m_{\rm old}\|^2-\|z_{t-\Delta}-m_\theta\|^2}
{2\sigma_t^2\Delta}.
$$

沿 @fig-rl-paths 下排，同一提示生成四张图，对象、颜色和位置检查得到四个分数。按提示算出每张图的 $\hat A_i$，用旧轨迹上的相邻潜变量求 $\rho_{i,t}$，对选中的随机步骤平均 $C(\rho_{i,t},\hat A_i)$，再按需加入 KL 约束。分母中的方差解释了为何不能直接令 $\sigma_t=0$。有限步长的离散误差也要通过实际生成结果检验。

![离散 Token 概率与连续去噪转移密度的对应关系](images/paths.png){#fig-rl-paths}

### 从成图重新构造匹配任务

取已评分的干净潜变量 $z_0$，另采噪声 $\epsilon$ 和时间 $t$。沿直线插值 $z_t=(1-t)z_0+t\epsilon$，目标速度是 $v^\star=\epsilon-z_0$。这次加噪不需要找回原来的第十步。DiffusionNFT [[20]](#ref-20) 以旧速度为中心构造两个方向，

$$
\begin{gathered}
v^\pm=v_{\rm old}\pm\beta(v_\theta-v_{\rm old}),\\
L=\mathbb E\big[r\|v^+-v^\star\|^2\\{}+(1-r)\|v^--v^\star\|^2\big].
\end{gathered}
$$

这里 $r\in[0,1]$ 是处理后的奖励。若初始化在 $v_\theta=v_{\rm old}$，对当前速度求导得到 $2\beta(2r-1)(v_{\rm old}-v^\star)$。因此 $r>0.5$ 与 $r<0.5$ 会给出相反的初始方向。两个非负平方项也避免了直接用负数乘无界平方误差的风险。

Advantage Weighted Matching（AWM）[[21]](#ref-21) 用每个样本的优势重加权 Score 或 Flow Matching 损失。以速度匹配为例，回归目标可从成图 $z_0$ 与新采的噪声构造，避免用反向轨迹中另一个仍然带噪的端点充当目标。论文图 1(b) 对照了两种目标的来源。对照这些方法时，要核对噪声从何处采样、优势如何进入损失、旧模型是否参与构造目标。路径空间的统一分析 [[22]](#ref-22) 提供了比较这些假设的视角，实际训练仍要区分反向轨迹与重新加噪的数据需求。

把这三种更新放回同一个数据管线。表中列出直接实现所需的核心数据，若改用随机种子和确定性重算，还要保证能重建原来的状态。

|方法|Rollout 后保留|更新时计算|
|---|---|---|
|DDPO / Flow-GRPO|条件、奖励、参与更新的相邻状态和时间，重要性采样还需旧转移 logprob 或可重算它的旧策略|对原来的状态对算新转移密度，得到逐步比率|
|DiffusionNFT|条件、成图潜变量、处理后的奖励，另维护旧模型|重采时间和噪声，算旧速度与当前速度，构造正负两个方向|
|AWM|条件、成图潜变量和组奖励或优势|重新加噪，构造匹配目标，按优势加权，按配方计算正则项|

表中前两列解释存储差异，端到端的时间还取决于求值次数和达到目标分数所需的更新次数。@fig-rl-awm 上方用同一条 GenEval 水平线比较横坐标。AWM v2 的表 1 和实验段落以 Flow-GRPO 达到的 0.95 为参照，报告 AWM 达到相同水平的 GPU 小时约为前者的 $1/16.54$，最终得分为 0.985。下方两部分则解释匹配目标和目标方差的差异。

![Stable Diffusion 3.5 Medium 在 GenEval 上的收敛与目标对照，上图横轴为 GPU 小时，纵轴为 GenEval 分数。AWM v2 图 1 [[21]](#ref-21)](images/awm.png){#fig-rl-awm}

### 同一批图像要保存多少状态

设 $B$ 个条件各生成 $G$ 个候选，每条轨迹走 $S$ 步，每步求值 $m$ 次，每个潜变量有 $D_z$ 个元素，每元素 $b_z$ 字节。若全部保留步间端点，单样本模型求值总数和存储为

$$
\begin{gathered}
N_{\rm forward}=BGSm,\\ M_{\rm trajectory}=BG(S+1)D_zb_z.
\end{gathered}
$$

取 $B=4,G=8,S=20,m=1$，单张图潜变量为 BF16 的 $16\times128\times128$，每份 0.5 MiB。总计 640 次单样本求值，保留全部端点需要 $32\times21\times0.5=336$ MiB。只保存成图潜变量需要 16 MiB，但重新加噪、计算旧速度与训练仍消耗算力。

两种存储相差 21 倍，来自每条路径保存 21 个端点还是一个成图，与上面的 16.54 倍分属两个实验口径。Flow-GRPO 的[图 5(a)](https://arxiv.org/html/2505.05470v1#S5.F5) [[19]](#ref-19) 则固定算法，在关闭 KL 约束的去噪步数消融中把采集步数从 40 减至 10。作者观察到最终奖励相近、训练更快，继续减少步数时收益并不稳定。实验中令每步求值一次，分别代入 40 和 10，可复算求值次数从 1,280 降到 320。

<iframe src="images/lab.html#flow" title="去噪成本实验" style="width:100%;height:760px;border:0"></iframe>

把求解器改为每步两次求值，求值次数翻倍，若不保留内部阶段，端点存储不变。把潜变量边长从 128 改到 256，存储变成四倍。这里按样本累计求值，实际批处理会合并调用。训练激活、转移 logprob、条件编码和解码后的图片另计。对自回归模型，动作记录随输出长度增加。对去噪模型，除了步数，每步还要乘上整个潜变量的大小。

## 总结与思考

回到最初的满分回答。四条都正确时，它没有组内相对优势。获得有差异的同题样本后，它的优势变为 1.213。第一个位置的新旧比率为 1.30 时，逐位置硬裁剪、序列裁剪和重要性权重限幅又给出不同的学习信号。要复现这次更新，至少要留下同题组、动作掩码、采样概率、旧策略概率和归约规则。

|要做的决定|先复算|再用训练记录核对|
|---|---|---|
|是否增加同题采样|$G/q$ 和四条优势|每 GPU 小时保留的混合组数与独立验证通过率|
|是否换损失|A/D 权重、第一个位置的梯度系数|同一设置下固定 GPU 小时的实测分数|
|MoE 是否重放|两端 logprob、逐层重合度、11.25 MiB 编号|同版本误差、接收率与启停重放后的训练奖励|
|连续生成保留什么|640 次求值、336 MiB 与 16 MiB|达到同一 GenEval 分数的 GPU 小时|

若预算只能再生成 4,096 个 Token，你会把它们用于同一道题的第八条回答，还是一组新题？先估计两种选择能增加多少有奖励差异的组，再用实际长度、验证耗时和固定验证集上的改进检验选择。这个问题把采样效率与下一节的探索联系了起来。

## 参考与引用

1. []{#ref-1}**原始论文** Jian Hu 等，[REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization](https://arxiv.org/abs/2501.03262)，2025，arXiv:2501.03262
2. []{#ref-2}**原始论文** Ziniu Li 等，[ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models](https://arxiv.org/abs/2310.10505)，2023，arXiv:2310.10505
3. []{#ref-3}**原始论文** Arash Ahmadian 等，[Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740)，2024，arXiv:2402.14740
4. []{#ref-4}**原始论文** Zhihong Shao 等，[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300v3)，2024，arXiv:2402.03300v3
5. []{#ref-5}**原始论文** DeepSeek-AI 等，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948v1)，2025，arXiv:2501.12948v1
6. []{#ref-6}**原始论文** Qiying Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476v1)，2025，arXiv:2503.14476v1
7. []{#ref-7}**原始论文** Devvrit Khatri 等，[The Art of Scaling Reinforcement Learning Compute for LLMs](https://arxiv.org/abs/2510.13786v1)，2025，arXiv:2510.13786v1
8. []{#ref-8}**原始论文** Zichen Liu 等，[Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783v2)，2025，arXiv:2503.20783v2
9. []{#ref-9}**原始论文** Chujie Zheng 等，[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071v2)，2025，arXiv:2507.18071v2
10. []{#ref-10}**原始论文** MiniMax 等，[MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585v1)，2025，arXiv:2506.13585v1
11. []{#ref-11}**原始论文** Chang Gao 等，[Soft Adaptive Policy Optimization](https://arxiv.org/abs/2511.20347v1)，2025，arXiv:2511.20347v1
12. []{#ref-12}**原始论文** Tianle Zhong 等，[Diagnosing Training Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference](https://arxiv.org/abs/2605.14220v1)，2026，arXiv:2605.14220v1
13. []{#ref-13}**原始论文** Yu Li 等，[On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2610.40945)，2026，arXiv:2610.40945
14. []{#ref-14}**原始论文** Di Zhang 等，[Towards Stable and Effective Reinforcement Learning for Mixture-of-Experts](https://aclanthology.org/2026.acl-long.1165/)，ACL 2026
15. []{#ref-15}**官方文档** verl，[Adding DeepSeek V4 support](https://verl.readthedocs.io/en/latest/advance/deepseek_v4_integration.html)，verl documentation
16. []{#ref-16}**原始论文** Omar Sharif 等，[Disentangling Perception and Reasoning in Multimodal LLMs via Reward Design](https://arxiv.org/abs/2601.00215v3)，2026，arXiv:2601.00215v3
17. []{#ref-17}**原始论文** Kevin Black 等，[Training Diffusion Models with Reinforcement Learning](https://arxiv.org/abs/2305.13301)，2023，arXiv:2305.13301
18. []{#ref-18}**原始论文** Ying Fan 等，[DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models](https://arxiv.org/abs/2305.16381)，2023，arXiv:2305.16381
19. []{#ref-19}**原始论文** Jie Liu 等，[Flow-GRPO: Training Flow Matching Models via Online RL](https://arxiv.org/abs/2505.05470v1)，2025，arXiv:2505.05470v1
20. []{#ref-20}**原始论文** Kaiwen Zheng 等，[DiffusionNFT: Online Diffusion Reinforcement with Forward Process](https://arxiv.org/abs/2509.16117v1)，2025，arXiv:2509.16117v1
21. []{#ref-21}**原始论文** Shuchen Xue 等，[Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models](https://arxiv.org/abs/2509.25050v2)，2025，arXiv:2509.25050v2
22. []{#ref-22}**原始论文** Yixian Xu 等，[Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View](https://arxiv.org/abs/2608.14430)，2026，arXiv:2608.14430
23. []{#ref-23}**开源项目** verl-project，[Recipe: Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)](https://github.com/verl-project/verl-recipe/blob/main/dapo/README.md)，verl-recipe
24. []{#ref-24}**启动脚本** verl-project，[run_dapo_qwen2.5_32b.sh](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh)，verl-recipe
25. []{#ref-25}**官方文档** verl，[Rollout Correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)，verl documentation
26. []{#ref-26}**项目主页** Ye Wang 等，[Time-R1: Post-Training Large Vision Language Model for Temporal Video Grounding](https://xuboshen.github.io/Time-R1/#overall-contributions-and-illustration)，2025
