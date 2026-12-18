<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.11 世界模型与具身智能 (DONE)

::: {.source-credit}
By ZOMI
:::

机械臂正要抓起红杯，夹爪挡住了手腕相机。杯子还在原处吗？如果它刚被推偏，沿原来的路径合拢就会抓空。再拍一帧、比较两条抓取路径，也许能挽回这次操作。可一旦控制器已经下发合拢命令，再准确的预测也来不及改变这次抓取。

**观测不完整、环境又在变化时，预测未来能否改善下一次动作，并赶上执行期限？** 假设控制器每 20 ms 取一条命令，策略生成一块动作要 160 ms。一次执行 10 步，下一块有 200 ms 可以准备。改为每 5 步请求一次，理论上能更早看到杯子移位，留给计算的时间却只剩 100 ms。

## 世界模型与具身智能概述

先看机器人部署时要运行哪些网络。训练时用预测出的轨迹练习抓取，学好的策略可以直接出动作。若要在现场比较两条路径，预测和评分就得在控制器交接前完成。

| 部署选择 | 谁产生动作 | 上线时预测什么 | 新观测何时能改变动作 |
| --- | --- | --- | --- |
| 直接出动作 | 策略网络或动作专家 | 可只生成动作，不展开未来环境 | 新动作块就绪后，在可改写的槽位生效 |
| 用预测筛选候选 | 策略或采样器提议，规划器选优 | 每条候选的状态或回报 | 重新评分完成后，提交选中路径的首步或前缀 |
| 联合生成未来与动作 | 世界动作模型的生成网络 | 未来视觉或特征与动作共同更新 | 新观测写回历史，下一块采样完成并交接后生效 |

### 世界模型的定义与分类 {#世界状态动态和行动}

从桌面相机切换到手腕相机，杯子在图像里移动了。机械臂碰到杯子，杯子也会在图像里移动。怎样区分这两种变化？@fig-world-functions 上排的 Renderer 保持世界状态不变，换个视角观察同一场景。中排的 Simulator 接受动作并改变状态。下排的 Planner 则从目标出发，在可执行动作中作选择。三者在一次抓取中都可能被调用 [[3]](#ref-3)。

![渲染、模拟与规划的输入输出，按 World Labs 的功能视角组织](images/world-functions.png){#fig-world-functions .lightbox}

Ha 与 Schmidhuber 用视觉压缩和循环动力学学习环境，让控制器在模型生成的环境中学习或接受检验 [[1]](#ref-1)。LeCun 的预测式认知架构强调从观测学习抽象表征，再用层次化预测支持规划 [[2]](#ref-2)。World Labs 从能力出发讨论环境的呈现、模拟与规划 [[3]](#ref-3)。对红杯任务，换相机时要检查杯柄相对于杯身的位置，推杯子时要量它在桌面坐标系中的位移，换托盘时则要看路径是否随目标改变。

广义上，世界模型可以支撑对环境结构、动态或交互的建模。下文计算动作后果时使用狭义定义，即从当前状态和动作预测后继状态。LLM 生成语言序列，视觉语言模型（VLM）把图像和语言接入理解或生成过程，视觉语言动作模型（VLA）输出能够映射到机器人控制接口的动作。世界动作模型（WAM）把世界状态的演化和动作生成纳入同一个学习或生成接口。具身系统还需要状态估计、执行器、控制反馈和安全约束。

### 环境状态与部分可观测性 {#从摄像头观测估计任务状态}

若机械臂能直接获得决定下一步演化的完整状态 $s_t$，可以用马尔可夫决策过程（MDP）描述 $p(s_{t+1}\mid s_t,a_t)$。真机通常只获得观测 $o_t$，例如多视角图像与力传感器数据，以及单独记作 $q_t$ 的本体感知信息。两种物理状态可能产生同一帧图像：夹爪外观相同，杯子却可能已经滑动。在部分可观测的马尔可夫决策过程（POMDP）里，估计器先用上一步动作预测，再用新观测校正。为简洁起见，把本体感知并入下面的观测似然：

$$
\begin{aligned}
\bar b_t(s)&=\int p(s\mid s',a_{t-1})\,b_{t-1}(s')\,\mathrm ds',\\
b_t(s)&=\frac{p(o_t,q_t\mid s)\bar b_t(s)}
              {\int p(o_t,q_t\mid \tilde s)\bar b_t(\tilde s)\,\mathrm d\tilde s}.
\end{aligned}
$$

$b_t$ 是条件于历史的状态分布。神经模型常用有限维表征 $z_t=E_\phi(o_{\le t},q_{\le t},a_{<t})$ 近似提取其中与任务有关的信息。策略 $\pi$ 根据表征或观测历史和目标 $g$ 生成动作 $a_t$，动力学模型则回答该动作会如何改变 $z_t$。

可以把夹持状态简化为“已夹稳”和“未夹稳”。假设夹爪闭合后，先验给前者的概率是 $0.6$。某个触觉信号在这两类状态下出现的概率分别是 $0.9$ 和 $0.2$。收到信号后，夹稳的后验概率变成 $0.54/(0.54+0.08)\approx0.871$。若关掉触觉输入，而遮挡下的图像在两种状态下同样可能，后验就仍为 $0.6$。这组假设说明了传感器的作用。即使视觉分辨率提高一倍，也未必能替代一次能区分接触状态的测量。

全文以 @fig-world-cup 的三个阶段为例。定位时需要杯口朝向和可达空间，抓取时需要判断夹爪与杯子的接触状态，搬运时需要判断杯子是否到达托盘上方。三种判断需要的观测和预测都不同。动作块记为 $A_t=(a_t,\ldots,a_{t+H_a-1})$，$H_a$ 是动作预测步数，$H_w$ 是世界预测步数，$K\le H_a$ 是每次推进的实际执行步数，$M$ 是候选动作序列数。同一算例中，每步动作对应一个固定控制周期。

![统一任务：定位红杯、抓取并放入托盘](images/world-cup.png){#fig-world-cup .lightbox}

## 世界模型与环境动力学

世界模型需要两条更新路径。真实观测到达时，模型利用当前读数修正对夹持等隐状态的估计。未来观测尚未出现时，模型依据历史状态和候选动作递推。

### 潜空间动力学与 RSSM {#从循环动力学到-rssm}

早期 World Models 用变分自编码器压缩观测，用能输出高斯混合分布的循环网络预测下一个潜状态，并让控制器读取当前潜状态和循环记忆。PlaNet 把确定性递归和随机潜变量结合成循环状态空间模型（RSSM），直接用潜空间规划 [[6]](#ref-6)。DreamerV3 [[7]](#ref-7) 在这一动力学骨干上连接策略和价值估计。@fig-dreamerv3 的左半部分用真实数据训练世界模型。编码器与历史递归提供潜状态，观测重建、奖励和继续信号的预测头提供监督。右半部分从经验中的潜状态出发，Actor 产生动作，世界模型推进状态并给出奖励与继续概率，Critic 估计未来回报。Actor 根据这些想象轨迹更新，真实环境交互又向经验回放写入新数据。

![DreamerV3 的世界模型训练与想象轨迹中的 Actor–Critic 学习。Hafner 等，Nature 论文图 1，CC BY 4.0，原图 [[7]](#ref-7)](images/dreamerv3-figure1.png){#fig-dreamerv3 .lightbox}

将世界模型局部展开后，RSSM 的联合状态写为 $z_t=(h_t,\xi_t)$。$h_t$ 是确定性递归记忆，$\xi_t$ 是随机状态。@fig-dreamerv3 左侧每个时间步用真实观测更新状态，右侧只有轨迹起点读取真实观测，后续状态由先验递推。图中随机状态记作 $z_t$，对应这里的 $\xi_t$。

$$
\begin{aligned}
h_t &= f_\theta(h_{t-1},\xi_{t-1},a_{t-1}),\\
e_t &= E_\phi(o_t,q_t),\\
& p_\theta(\xi_t\mid h_t) &&\text{预测先验},\\
& q_\phi(\xi_t\mid h_t,e_t) &&\text{观测后验},\\
& p_\theta(o_t,r_t\mid h_t,\xi_t) &&\text{观测与奖励预测}.
\end{aligned}
$$

在 @fig-world-rssm 中，左侧两条支路先分别处理历史和观测，到了绿色后验节点才合并。橙色先验提前给出对夹持情况的预测。虚线对应训练时比较两个分布的 KL 项。顺着底部向右走，想象轨迹从这次校正过的状态出发，往上逐步递推。右侧没有未来相机输入，预测滑落的概率只取决于当前记忆、候选动作和学到的动力学 [[6]](#ref-6) [[7]](#ref-7)。

![RSSM 的一次观测校正和一次动作条件展开，绿色表示更新后的分布或状态](images/world-rssm.png){#fig-world-rssm .lightbox}

训练时有真实观测，想象时只能从先验取样。为了让两种状态接近，固定记忆 $h_t$，用观测后验 $q_\phi$ 近似真实后验。由 Jensen 不等式可得单步负对数似然的一个上界。用 $r_t$ 表示奖励，暂略继续信号，得到

$$
\mathcal L_t =
\mathbb E_{q_\phi}\left[-\log p_\theta(o_t,r_t\mid h_t,\xi_t)\right]
+D_{\mathrm{KL}}\big(q_\phi(\xi_t\mid h_t,e_t)\,\Vert\,p_\theta(\xi_t\mid h_t)\big).
$$

重建项迫使状态携带对观测和反馈有用的信息，KL 项把模型在想象中能获得的先验拉向观测校正后的分布。获得真实观测时，RSSM 从后验采样以更新潜空间状态。预测未来时，模型使用先验递推。确定性记忆可以保留接近方向，随机状态可以表达遮挡下的多种夹持结果。PlaNet 还讨论了多步潜空间训练，DreamerV3 使用离散潜变量，并将先验与后验的 KL 项拆成两项。动力学损失对后验停止梯度，使先验学习匹配后验。表征损失对先验停止梯度，约束后验编码的状态可被递推模型预测。

### 想象轨迹学习与预测式规划 {#在模型中学习策略或在执行时搜索}

假设有两条接近红杯的路径。直线接近更短，却可能碰到杯柄。绕到杯身侧面多走两步，有机会夹得更稳。DreamerV3 在训练时就反复比较这类后果。Actor 从想象状态采样动作，Critic 根据预测奖励、继续概率和后续价值估计回报。策略更新后，部署时仍需用相机和本体观测更新 RSSM，但可以省去逐条候选的在线展开 [[7]](#ref-7)。

PlaNet 把比较留到部署现场 [[6]](#ref-6)。当前杯柄朝向一变，规划器就从这次校正过的状态重新展开两条路径。若动作覆盖 $H_w$ 步，且 $z_t$ 已保留必要历史，条件分布可以逐步分解为

$$
p_\theta(z_{t+1:t+H_w}\mid z_t,A_t)
=\prod_{j=0}^{H_w-1}p_\theta(z_{t+j+1}\mid z_{t+j},a_{t+j}).
$$

模型预测控制（MPC）每轮从当前估计出发，以任务代价 $c(z,a;g)$ 和终端代价 $V_g$ 对候选序列评分：

$$
A_t^\star=\arg\min_{A\in\mathcal U^{H_w}}
\mathbb E_{p_\theta}\left[
\sum_{j=0}^{H_w-1}c(z_{t+j},a_{t+j};g)+V_g(z_{t+H_w})
\right].
$$

$\mathcal U$ 是允许的动作集合。把终端代价置零，并令 $c_j=-\gamma^j r(\hat z_{t+j},a_{t+j})$，就得到折扣回报最大化的形式，其中 $0\le\gamma\le1$。红杯任务可以在稳定提起时给正奖励，在滑落时扣分。若只在放入托盘时给分，预测时域又短到看不见放置动作，所有候选都可能得到零分。此时可以延长时域，或用末端价值估计尚未观察到的回报。

交叉熵方法可以从一批候选中选优，再用入选序列更新提议分布。控制器只提交最前面的动作，得到新观测后再规划。假设每个候选只采一个世界样本，单轮调用 $M H_w$ 次状态转移。$H_w=16$ 时，$M=1,4,8,16,32$ 对应 $16,64,128,256,512$ 次。增加搜索轮数或每条轨迹的随机样本都要继续乘进去。GPU 可以同时评估同一步的多个候选，递推模型仍要等待前一步状态，所以应分别检查总工作量与关键路径。

把搜索轮数记为 $R$，每个时间步最多并行评估 $B$ 条轨迹。若每个批次耗时 $t_b$，同一时间步的候选全部完成后再推进，搜索的工作量与耗时近似为

$$
W=R M H_w,\qquad
T_{\rm rollout}=R H_w\left\lceil M/B\right\rceil t_b.
$$

下方实验在前面单轮算例的基础上做两轮搜索。默认 $B=8$，每批假定用时 1 ms。16 条候选共需 512 次转移，分成 64 批。把候选数调到 17，第三批里只有一条轨迹，推演时间却升到 96 ms。若运行时可以让各条轨迹独立前进，或尾批开销更小，这个台阶就会改变。测量时应同时记录批大小、每批时间和完成一轮搜索的时间。

实验上半部分用一维位置 $x_0=0$、目标 1 演示其中一轮。每条候选给出一串增量 $a_t$，按 $x_{t+1}=x_t+a_t$ 推进，累计代价为 $\sum_t[(x_{t+1}-1)^2+0.1a_t^2]$。绿色轨迹的代价最低，橙点是实际提交的第一步。后续位置只是预测。下半部分按批次给候选分组，右侧横条按同一尺度标出各条轨迹的累计代价。计时覆盖全部搜索轮次，未模拟分布拟合。

<iframe src="labs/structure.html#search" title="候选轨迹批处理实验" width="100%" height="690" loading="lazy" style="border:0"></iframe>

[单独打开候选轨迹批处理实验](labs/structure.html#search)

下面是一次候选评分的最小实现。为了看清动作排序，沿桌面只保留一个坐标，目标设在 1。三条候选分别是原地不动、分两步接近、一步跨过目标。仍把动作加到位置上，这次只惩罚末端误差和动作平方和，观察目标函数改变后怎样选择首步。内层用向量同时推进所有候选，时间维仍需递推。

~~~python
import numpy as np

actions = np.array([[0., 0.], [0.5, 0.5], [1.2, 0.]])
x = np.zeros(len(actions))
for delta in actions.T:
    x += delta
cost = (x - 1.) ** 2 + 0.1 * (actions ** 2).sum(axis=1)
np.testing.assert_allclose(cost, [1., 0.05, 0.184])
first_action = actions[cost.argmin(), 0]
assert first_action == 0.5
~~~

第二条轨迹代价最低。控制器只提交首步 $0.5$。如果编码器随后测得实际位置只有 $0.42$，下一轮仿真就从 $0.42$ 开始。假如允许最后一步自由选择，最小化 $(0.42+a-1)^2+0.1a^2$ 得 $a=0.58/1.1\approx0.527$。这一步同时利用了测量和剩余动作代价。

若真实更新在相关区域对状态满足 Lipschitz 上界 $L$，而单步模型误差上界为 $\epsilon$，固定动作序列下由三角不等式得 $e_{j+1}\le L e_j+\epsilon$。初值一致时，$e_H\le\epsilon\sum_{i=0}^{H-1}L^i$。$L=1$ 时上界线性增长，$L>1$ 时长时域会放大误差。接触切换可能破坏所用的局部假设。计划覆盖整段搬运有助于避开死路，直接提交同样长的动作却让误差少了一次校正机会。

## 世界状态的三种表示 {#空间智能与现代世界模型}

模型可以预测可解码的未来视频、任务相关的潜状态，或保留能从新视角观察的三维场景。@fig-world-representations 从上到下并列 Genie 与 Cosmos Predict [[5]](#ref-5)、V-JEPA 2-AC 和 Marble 所代表的三类接口。视频预测和潜空间预测把动作作为预测条件，三维场景表示则以场景和视角为渲染条件。

![视频生成、潜空间预测和三维空间表示的三条路径](images/world-representations.png){#fig-world-representations .lightbox}

### 从交互视频到持久三维场景 {#视频预测抽象状态与三维场景}

同一个杯子，一次从左侧靠近，一次从右侧靠近，后续画面应当不同。Genie [[4]](#ref-4) 从没有动作标签的视频里学习这种分叉。视频分词器把各帧压成离散 token，潜动作模型从相邻帧推断动作码，动力学网络根据历史和动作码反复填补下一帧。下一次输入可以继续改变生成过程。Genie 3 和 Genie 4 展示了持续交互 [[8]](#ref-8) [[9]](#ref-9)。要让动作码驱动机械臂，还需要把它与实际位移、旋转和夹爪命令对齐。

若相机绕过遮挡再回到原位，关心的就是杯子是否仍在同一张桌子上。World Labs 的 Marble [[11]](#ref-11) 将多视角观测组织为可以重访的三维场景。新视角可以复用已有几何，但即使不同视角中的杯柄完全一致，也无法据此判断夹持后会不会滑落。后一个问题需要动作与接触结果之间的对应关系。

### V-JEPA 2-AC 如何选择下一步动作 {#潜空间预测世界模型}

[预测式学习](../10-Predictive/section.html)已经介绍视频表征的预训练。这里沿 @fig-vjepa-paper 最下面的分支读。V-JEPA 2-AC 冻结视频编码器，用 62 小时机器人数据学习从当前特征、末端位姿和动作预测后续特征 [[10]](#ref-10)。与生成像素相比，候选评分可以省去解码整段视频的过程。

![V-JEPA 2 的视频预训练、动作条件建模与视觉目标规划。Assran 等，论文图 1，CC BY 4.0，原图 [[10]](#ref-10)](images/vjepa2-figure1.png){#fig-vjepa-paper .lightbox}

给定一张红杯已进入托盘的目标图像 $o_g$，先计算 $z_g=E(o_g)$。目标不变时可以复用它。每次控制请求再编码当前帧得到 $z_t$，结合末端状态 $q_t$，用动作条件预测器 $F$ 展开候选 $A$。终点对应位置的特征越接近，代价越小。

$$
\hat z_{t+H_w}(A)=F^{(H_w)}(z_t,q_t,A),\qquad
J(A)=\|\hat z_{t+H_w}(A)-z_g\|_1 .
$$

交叉熵方法（CEM）从提议分布采样一批动作序列，按 $J$ 从小到大排序，用前几名更新均值和方差，再采样。迭代结束后只执行选定序列的第一个动作。若此时杯子偏移，新相机帧将替换预测状态，搜索重新开始。这个闭环能纠正位置偏差的前提是特征仍能区分偏移前后的杯子。

论文表 3 在实验室 2 用单张 RTX 4090 做闭环规划。两组都用 CEM，规划时域均为 1，迭代 10 轮，每项技能各评测 10 个任务 [[10]](#ref-10)。

| 预测模型 | 每轮候选 | 每个动作耗时 | 到达 | 抓杯 / 抓盒 | 搬杯 / 搬盒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 动作条件 Cosmos | 80 | 约 4 分钟 | 80% | 0% / 20% | 0% / 0% |
| V-JEPA 2-AC | 800 | 约 16 秒 | 100% | 60% / 20% | 80% / 50% |

两组的候选预算相差十倍，不能把耗时差全部归给表示。即使取较快的 16 秒，也容得下红杯算例的 80 个 200 ms 窗口。若机械臂需要在接触前持续纠偏，这样的搜索更适合选择较慢变化的子目标，短周期动作交给另一条执行路径。

### 世界表示与计算复杂度 {#表示怎样改变计算}

设一段视频生成 $\ell_t$ 个时间位置，每个位置含 $\ell_s$ 个空间 token，则视频段有 $N_v=\ell_t\ell_s$ 个 token。在全连接注意力中，每层注意力得分的计算随 $N_v^2$ 增长。以 Genie 的分解注意力为例，忽略因果掩码的常数因子，每层查询配对量为 $O(\ell_t\ell_s^2+\ell_s\ell_t^2)$。若每帧还要多轮掩码采样，单帧生成的重复前向需要另计。局部窗口和历史缓存也会改变实际工作量。潜空间表征也可能保留稠密时空块，其 token 和宽度应按实际表示计数。三维模型则要计入场景状态、更新以及每个请求视角的渲染成本。

把每帧的空间位置展成一行。全连接层中的每个查询都要读 $\ell_t\ell_s$ 个键。分解后，第一层只在该行内读取 $\ell_s$ 个键，第二层只在该列读取 $\ell_t$ 个键。第二层读到的是各帧已经混合过空间信息的结果，所以两个不同行、不同列的位置仍能通过中间节点交换信息。两次注意力的权重受到分解结构约束，通常不能复现任意全连接权重矩阵。

沿[第 1.8 节的时空可见性图](../08-Diffusion/section.qmd#fig-video-visibility)，先读同一帧的一行，再沿同一空间位置读一列。8 帧、每帧 16 个位置时，每头的配对量从 $128^2=16\,384$ 降到 $128(16+8)=3\,072$。把时间位置降到 1，分解路径反而多出 16 次自身配对。是否值得单设时间层，还要看投影、数据重排与算子启动的开销。

[单独打开时空注意力实验](labs/structure.html#space)

时空分解改变每次前向的成本，候选数和 CEM 轮数决定前向要做多少次。前面表 3 的一次动作只向前看一步，仍要反复调用预测器。若把这些调用移到训练阶段，部署时需要解决的问题就变成如何从当前条件直接生成一段动作。

## 视觉语言动作模型（VLA）

世界预测比较的是不同动作的后果，VLA 直接给机械臂生成动作。它把指令里的“红色杯子”绑定到图像中的目标，再依据本体状态给出控制接口可接收的数组。接口设计会一路影响监督信号、生成顺序和动作何时可用。

### 机器人动作空间与 Token 化 {#从机器人命令到动作序列}

示例采用七维末端动作 $a_t=(\Delta x,\Delta y,\Delta z,\Delta\omega_x,\Delta\omega_y,\Delta\omega_z,u_{\rm grip})$。前三维是指定坐标系中的位移增量，中间三维是局部旋转向量，最后一维是夹爪指令。部署时要约定参考坐标系、归一化范围、夹爪开闭语义和下发节拍。关节位置、关节速度和末端位姿的含义不同，即使数组形状相同，训练轨迹也不能直接混用。

一次预测 $H_a=50$ 步，每步 $d_a=7$ 维，输出矩阵 $A_t\in\mathbb R^{50\times7}$。按 FP16 存储只有 $50\times7\times2=700$ B。若用 300M 参数的动作专家，单是 BF16 权重已有 600 MB。即使最后只送出 700 B，十轮采样也可能从 HBM 读取 6 GB 权重，还要重复读取视觉语言条件的键和值。输出字节数解释不了动作为什么迟到。

把每维范围 $[l,u]$ 等分为 $B$ 桶，以桶中心还原时，区间内的绝对误差不超过 $(u-l)/(2B)$，范围外另有截断误差。RT-1 [[12]](#ref-12) 和 RT-2 [[13]](#ref-13) 采用离散动作。若每个标量单独编码，整块就有 350 个依次生成的符号。

OpenVLA 的 7B 模型将图像输入 DINOv2 和 SigLIP。两路特征按同一 patch 对齐并沿通道拼接，再由投影 MLP 映射到 Llama 2 的输入空间。图像 token 接到语言指令 token 前面。@fig-openvla-architecture 左侧展示视觉融合和 token 投影，右侧展示 Llama 2 输出的离散动作序列。训练只在动作 token 上计下一 token 交叉熵。每个动作维度按训练集第 1 到第 99 百分位划分为 256 桶，再复用词表尾部 256 个 ID。因果解码对应 $p(u_{1:n}\mid c_t)=\prod_{i=1}^{n}p(u_i\mid c_t,u_{<i})$。部署时使用训练数据对应的统计量反量化和反归一化。

![OpenVLA 从融合视觉特征、语言条件到动作 token 的网络。Kim 等，论文图 2，CC BY 4.0，原图 [[14]](#ref-14)](images/openvla-figure2.png){#fig-openvla-architecture .lightbox}

### 动作生成机制与 Action Chunking {#动作生成和分块是两个维度}

读下表时固定同一段运动。分块决定一次要预测多远，动作表示决定输出形状，采样算法决定有多少次计算必须等前一步完成。记 $n$ 为编码后的序列长度，$N$ 为采样轮数，表中忽略特殊符号。

| 路径 | 输出形状 | 串行生成次数 | 同次请求可复用的条件 |
| --- | --- | --- | --- |
| OpenVLA，逐维离散 [[14]](#ref-14) | 每步 $d_a$ 个 ID | 每步 $d_a$ 次自回归预测 | 图文前缀与已生成 token 的 KV |
| FAST，频域压缩 [[15]](#ref-15) | $n$ 个 ID，解码为 $H_a\times d_a$ | 自回归时为 $n$ 次，随轨迹而变 | 图文前缀及历史 KV |
| ACT，连续回归 [[16]](#ref-16) | $H_a\times d_a$ | 一次并行解码 | 各位置共享多视角编码和关节状态 |
| Diffusion Policy [[17]](#ref-17) | $H_a\times d_a$ | $N$ 次去噪 | 观测编码 |
| π₀ 及后续连续动作专家 [[18]](#ref-18) [[20]](#ref-20) [[21]](#ref-21) | $H_a\times d_a$ | $N$ 次速度场求值 | 图文前缀，具体缓存范围取决于实现 |
| GR00T N1 [[19]](#ref-19) | $H_a\times d_a$ | 论文配置 4 次 | Eagle-2 输出特征 |

从杯柄左侧和右侧绕行都可能成功，直接对两条示教做逐点均方回归，平均路径却可能撞上杯柄。ACT 在训练时用条件变分自编码器表达示教风格，推理时并行解码动作，还可融合相邻块对同一时刻的预测。扩散和流匹配则从噪声出发逐轮调整整段轨迹，代价是每轮都要读条件。

### π₀ 与连续动作生成架构 {#π₀-的动作专家与前缀缓存}

π₀ 把视觉与语言交给预训练骨干，把本体状态及带噪动作交给动作专家 [[18]](#ref-18)。给定图像、语言和本体状态组成的条件 $c_t$，沿 @fig-world-pi 下半部的注意力矩阵逐行读，视觉语言、本体状态、动作三块内部各自双向可见，跨块只能读取更早的块。状态不读取变化中的动作，因此**从依赖关系看**，同一次采样中的本体状态 KV 也允许复用。

![π₀ 的 VLM、动作专家、分块注意力和 Euler 采样。依据 Black 等论文图 1、§IV 和附录 A-B、A-D 重绘，时间方向沿 arXiv v4 [[18]](#ref-18)](images/world-pi.png){#fig-world-pi .lightbox}

实际缓存要看代码。OpenPI JAX 的 π₀ 路径在采样循环外调用 `embed_prefix` 并计算视觉语言 KV。进入循环后，`embed_suffix` 每轮都将本体状态投影成一个 token，与 $H_a$ 个带噪动作一起送入模型 [[38]](#ref-38)。这条实现每轮要处理 $H_a+1$ 个后缀位置。若另行把状态 KV 也移到循环外，才可以按 $H_a$ 个位置计算。

采用论文的时间方向，令 $A$ 为数据动作块，$\varepsilon$ 为同形状高斯噪声，$\tau\in[0,1]$ 是生成时间。直线路径及速度为

$$
A^\tau=(1-\tau)\varepsilon+\tau A,\qquad
\frac{\mathrm d A^\tau}{\mathrm d\tau}=A-\varepsilon.
$$

训练最小化 $\mathbb E\|v_\theta(A^\tau,\tau,c_t)-(A-\varepsilon)\|_F^2$，使模型学习给定当前噪声动作和观测条件下的速度。推理从 $A^0\sim\mathcal N(0,I)$ 出发，用 $N_{\rm eval}$ 次 Euler 更新从 $\tau=0$ 积分到 $1$。步长 $\Delta=1/N_{\rm eval}$ 时，更新为 $A^{\tau+\Delta}=A^\tau+\Delta v_\theta(A^\tau,\tau,c_t)$。这里的生成时间与控制器每 $20$ ms 消费一条动作的物理时间是两套坐标。

OpenPI 的 JAX 实现使用反向时间变量 $u=1-\tau$。在这套约定里，$u=1$ 是噪声，$u=0$ 是动作，训练速度改为 $\varepsilon-A$，Euler 步长也改成负值。对同一条路径，$\Delta u=-\Delta\tau$ 且 $v_u=-v_\tau$，两次符号变化相抵消。论文与本节架构图沿用 $\tau$，核对代码时需要一起转换时间和速度场。[OpenPI 的训练与采样源码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) [[38]](#ref-38)

例如在 π₀ 的折衣演示中 [[39]](#ref-39)，每轮速度场求值都在调整同一段双臂运动。夹爪真正碰到衣物后，下一次策略请求要根据新画面重建前缀。短期视觉历史与长期任务记忆可以保存离开视野的物体和已经完成的步骤 [[22]](#ref-22)，它们与单次采样内的 KV 复用服务于不同时间尺度。

### GR00T 与双系统动作架构

GR00T N1 的两个系统各有一套网络。System 2 用 Eagle-2 编码相机帧与任务文本，System 1 用独立的动作 DiT 生成连续命令 [[19]](#ref-19)。@fig-gr00t-n1 中，左侧 Eagle-2 的 Vision Encoder 和 Text Tokenizer 提供条件。论文配置对 $224\times224$ 图像编码并重排，每帧得到 64 个视觉 embedding。GR00T-N1-2B 从 LLM 第 12 层取得序列特征，视觉条件长度约为 $64n_{\rm img}$ 加文本和模板 token。动作采样对同一份条件反复读取。

![GR00T N1 的 Eagle-2、State/Action Encoder、交替注意力块与 Action Decoder。交叉注意力的 $Q$ 来自动作流，$K,V$ 来自 Eagle-2。NVIDIA，白皮书图 3，CC BY 4.0，原图 [[19]](#ref-19)](images/gr00t-n1-figure3.png){#fig-gr00t-n1 .lightbox}

机器人状态和带噪动作块各经过本体专用 MLP 编码。图右在 DiT 中交替执行两类注意力。Self-Attention 让机器人状态和动作 token 互相读取。Cross-Attention 则由动作侧隐状态提供 Query，Eagle-2 的视觉语言特征提供 Key、Value。采样步通过自适应层归一化调制 DiT，最后由本体专用 Action Decoder 将末尾 $H_a$ 个位置映射回动作速度场，维度与带噪动作块一致。白皮书 §2.1 报告用 4 步采样。VLM 条件可以跨步复用，动作侧的自注意力、交叉注意力及 MLP 每步仍需要计算。

π₀ 和 GR00T N1 都能在一次采样迭代中更新整个动作块。π₀ 让两组权重通过同一层自注意力读取前缀，GR00T N1 则用单独的 DiT 交叉读取 VLM 特征。工程上应分别统计 π₀ 的逐层前缀 KV，以及 N1 统一输出给动作模块的视觉语言特征与各交叉注意力层的 KV 投影。是否预先存储后者取决于部署实现。

### VLA 计算负载与推理时延 {#动作输出很小生成路径很长}

为估算一次抓取请求，采用本节教学配置 **LLMSys-Embodied**。三路相机各输入 $224\times224$ 图像，VLM 骨干为 3B，动作专家为 300M，预测 50 步七维动作，执行 10 步，控制频率 50 Hz。该配置借用 OpenPI 的前后缀划分，规模与时延均为教学假设，独立于全书 LLMSys-World 的 32 维、16 步动作接口。

把动作专家的矩阵参数近似为 $P_{\rm mat}=300$ M，每个位置的每个参数参与一次乘加。按 1 个本体位置和 50 个动作位置计算，每轮线性层约为 $2(H_a+1)P_{\rm mat}=30.6$ GFLOPs，十轮约 306 GFLOPs。8 ms 一轮至少需要 3.825 TFLOPs/s 的有效线性层吞吐。若把状态也缓存，动作位置本身的工作量是 30 GFLOPs，另计一次状态计算。这里没有计入注意力打分、归一化和适配层。

视觉语言前缀包含 $N_p$ 个位置，缓存 $L_p$ 层，每层有 $n_{\rm kv}$ 个 KV 头，头维 $d_h$，每个元素占 $b$ 字节。键、值各一份，容量为 $2bL_pN_p n_{\rm kv}d_h$。缓存省去了前缀重算，后缀仍要逐层读取这些条件。

进一步假设动作侧有 12 层，每层读取 4 个 KV 头，头维 128，前缀含 1024 个位置。按 BF16 计算，键和值合计 $25\,165\,824$ B，即 24 MiB。把这部分也计入一次求值，若权重和前缀都从 HBM 完整读一次，有效带宽 $B_{\rm eff}$ 与可用时间 $T_e$ 必须满足

$$
B_{\rm eff} T_e \ge bP_{\rm mat}+2b L_pN_p n_{\rm kv}d_h.
$$

@fig-vla-reuse 中，三条绿色路径读同一份前缀 KV。动作每轮都在变化，因此必须重算动作 Query。前缀固定只省去重复编码和投影，是否要重新访问 HBM 取决于缓存位置。

![视觉与语言前缀只建立一次，每轮动作去噪用新的 Query 读取它。](images/vla-reuse.svg){#fig-vla-reuse .lightbox}

以十进制 MB 和 GB/s 计算， 8 ms 内按 80 GB/s 能读 640 MB，扣除权重和前缀只余 14.83 MB。把 KV 头从 4 个增加到 8 个，余量变为 $-10.33$ MB。保持头数，仅把动作步数加倍，在权重与 KV 充分复用的假设下，这两类读取量不变，线性层工作量从 30.6 增至 60.6 GFLOPs。对比这两次改动，就能区分压缩缓存与缩短动作块各自节省的资源。这里的有效带宽是输入假设，尚未扣除其他算子竞争和激活访存。

[单独打开前缀与带宽实验](labs/structure.html#cache)

在视觉语言前缀只算一次、四类工作串行的假设下，把一轮推理分成视觉编码、VLM 骨干、动作专家、通信与调度四段。以毫秒计，参考时延为

$$
T_{\mathrm{policy}}=T_{\mathrm{vision}}+T_{\mathrm{VLM}}+
N_{\mathrm{eval}}T_{\mathrm{expert}}+T_{\mathrm{IO}}
=25+45+10\times8+10=160\,\mathrm{ms}.
$$

新相机帧通常需要重建条件，因此复用范围是一次采样内部。自回归生成瓶颈由动作 token 的依赖链决定，流匹配由求值次数决定，连续回归把两者缩短为一次动作头计算。它们的表达能力、输出质量和实际延迟仍需在相同的观测、机器人和任务上比较。π₀ 论文附录 A-D 表 I 给出了一个独立的实测口径。在 RTX 4090 上，图像编码为 14 ms、观测前向为 32 ms、10 次动作前向共 27 ms，论文报告的板上推理合计为 73 ms。这个案例展示如何用分段测量拆分路径，不能直接代入本节的教学模型。

## 世界动作模型（WAM）

单凭训练目标无法判断推理负载。下表按世界预测在训练和部署中的位置区分四类机制。它们可以共享预训练的数据和表示，实际部署的计算图各不相同。

| 机制 | 训练时的世界预测 | 部署时执行的工作 |
| --- | --- | --- |
| 世界预测辅助监督 | 用未来表征监督策略的共享骨干 | 可以移除预测头，保留产生动作条件的骨干 |
| 世界模型在线规划 | 学习动作条件动力学与价值 | 为多个候选动作计算未来、评分并选优 |
| 世界与动作联合生成 | 在共享生成器中学习两个目标 | 稀疏掩码或不同采样节奏可减少开销，世界 token 仍参与联合步骤 |
| 世界模型辅助蒸馏 | 使用世界模型、搜索或教师策略生成监督 | 学生策略直接输出动作，教师留在训练流程 |

### 世界动作联合建模 {#统一动作策略与前向逆向动力学}

用 $c_t$ 表示当前观测、机器人状态和指令，$Z$ 表示未来世界状态序列。VLA 直接学习 $p(A\mid c_t)$，正向动力学给出 $p(Z\mid A,c_t)$。在显式联合建模的 WAM 中，预测未来和产生动作可以写成同一个联合分布的两种分解。

$$
\begin{aligned}
p(A,Z\mid c)&=p(Z\mid c)\,p(A\mid Z,c),\\
            &=p(A\mid c)\,p(Z\mid A,c).
\end{aligned}
$$

第一式可用目标条件预测与逆动力学实现，第二式可用策略提议和正向模型实现。逆动力学 $p(a_t\mid z_t,z_{t+1})$ 可能多解。将杯子从桌面移到托盘有很多轨迹，中间的碰撞、夹持稳定性以及机器人关节极限都可能排除某些解。两个条件分布的写法说明变量如何关联，具体训练目标和实际生成顺序要从网络和代码确认。

@fig-world-fusion 的 A 路径先预测一个满足目标的未来，再结合当前状态推断去往该未来的动作。B 路径抽取多个候选，分别预测并评分，是显式规划，世界模型和策略可独立训练。C 路径让世界 token 和动作 token 在共享骨干或耦合分支中交互。分析 C 路径时要沿注意力掩码追踪真实条件，区分训练可见的未来目标、线上可见的历史观测和线上正在生成的未来。

![目标条件未来与逆动力学、候选搜索、世界动作联合生成](images/world-fusion.png){#fig-world-fusion .lightbox}

把同一块视频和动作交给不同的生成器，串行依赖也会变。判断部署开销时，先沿网络检查未来信息从哪里来。

| 路线 | 推理时的信息流 |
| --- | --- |
| WorldVLA [[30]](#ref-30) | 自回归地产生动作或未来视觉 token，生成顺序决定等待长度 |
| LingBot-VA [[31]](#ref-31) | 交错处理视频和动作，历史块约束后续生成 |
| Cosmos 3 [[29]](#ref-29) | 根据可见模态和掩码切换正向、逆向或联合生成 |

### 未来监督能否留在训练端 {#潜空间世界动作模型}

JEPA-WAM [[32]](#ref-32) 把未来监督加在视觉特征上。@fig-jepa-wam 的左支用冻结的 V-JEPA 2.1 处理每个相机的当前和未来图像，得到保留稠密 patch 对应关系的联合目标 $Y_{t,t+\delta}$。共享 Qwen2.5-0.5B predictor 从当前多视角特征、任务文字和动作占位 token 计算隐状态。在视觉位置上，预测头把隐状态投影回 $N_{\rm vis}\times d_J$，其中 $d_J$ 是目标表征宽度，用逐 patch 的余弦距离训练。这样同时约束哪些区域发生变化、哪些区域保持稳定。

![JEPA-WAM 的共享预测器、联合转移监督与动作专家。Lin 等，论文图 3，CC BY 4.0，原图 [[32]](#ref-32)](images/jepa-wam-figure3.png){#fig-jepa-wam .lightbox}

图右在动作占位位置抽取条件 $C_t$。带噪动作、本体状态和动作专家自身的 future tokens 进入 DiT，使用交叉注意力读取 $C_t$，并通过流匹配生成动作块。两项损失共同更新共享预测器。上线时移除未来目标编码和显式表征预测头，共享预测器和动作专家仍运行。这与 GR00T 2 在线去噪未来视频的成本结构不同，也与 V-JEPA 2-AC 对候选轨迹逐条预测并评分的用途不同。消融时应分别测共享预测器里的隐状态、显式未来头，以及动作专家采样路径。

把世界预测作为训练监督也能与策略蒸馏结合。规划器可以离线搜索高回报轨迹，再训练直接输出动作的学生。部署预算由学生的观测和动作路径决定。教师的世界模型影响训练质量、轨迹分布和覆盖范围，推理工况应单独说明是否还会回退到在线搜索。

### 从固定条件到在线生成未来 {#视频与潜空间骨干怎样参与动作生成}

GR00T N1 和 GR00T 2 都接收视觉、语言和本体状态，部署时要重复执行的模块却不同。以机械臂靠近红杯为例，N1 的采样器反复查询同一份场景特征。GR00T 2 在联合步骤中还要更新夹爪接近后的视觉表征，让动作读取正在生成的未来 [[19]](#ref-19) [[27]](#ref-27) [[28]](#ref-28)。

| 计算位置 | GR00T N1 | GR00T 2 |
| --- | --- | --- |
| 请求开始 | Eagle-2 编码当前图文 | VAE 编码历史视频，语言编码器提供条件 |
| 迭代时 | 动作 DiT 交叉读取固定 VLM 特征 | 视频与动作在联合步骤中交换信息 |
| 可复用部分 | 视觉语言输出，按实现缓存交叉注意力 KV | 不变的语言条件，纯动作步可读取最近视频步的 KV |
| 额外开销 | 动作采样与本体适配 | 未来视觉 token 的投影、注意力和更新 |

以 GR00T 2 基础模型的一个视角为例，$224\times320$ 画面经过两轴各 8 倍的空间压缩，潜网格为 $28\times40$。再按 $2\times2$ 分块，每个潜帧得到 280 个位置。四个视角就是 1120 个位置，还没计时间轴。将视频更新频率降到动作更新频率以下，可以少算视频侧的投影和前馈层，但只要动作仍然读取视频 KV，跨模态注意力就还在。

**DreamZero 的块因果联合生成。** DreamZero [[25]](#ref-25) 从预训练的视频扩散模型出发。@fig-dreamzero-paper 左侧，VAE 编码视频，动作编码器将连续动作映射到 Transformer 的表征空间，状态与语言提供条件。训练用真实过去帧作为干净上下文，同时对当前目标块的未来视觉 latent 与连续动作加噪。Video–Action DiT 在同一块内用双向注意力耦合两类 token，跨块保持因果依赖。联合流匹配约束两个输出速度场，视频和动作分别通过对应输出投影恢复形状。

![DreamZero 的块因果 Video–Action DiT、联合流匹配与真实观测回写。输出为预测视频 latent 与连续动作块。Ye 等，论文图 4，CC BY 4.0，原图 [[25]](#ref-25)](images/dreamzero-figure4.png){#fig-dreamzero-paper .lightbox}

图右展示在线推理。当前块的动作生成后立即交给控制端，下一轮将执行期间采到的真实帧编码后写入历史 KV。这样后续预测可以重新从实际环境出发。若部署只执行动作，可以把像素解码移出关键路径，DiT 中参与当前块联合去噪的世界 token 仍需要计算。论文的实时优化同时涉及因果缓存、闭环调度和 DreamZero-Flash 的采样加速。[DreamZero 官方评测视频库](https://dreamzero0.github.io/evals_gallery/) [[40]](#ref-40) 包含不同场景下的实际执行。

### 联合生成与计算开销 {#联合生成如何改变在线预算}

若一次生成需要 $N_{\rm eval}$ 轮，前缀缓存已就绪，动作 token 数为 $N_a$，世界 token 数为 $N_v$，在全连接块内注意力的教学近似中，每轮的注意力查询配对从 $N_a^2$ 增至 $(N_a+N_v)^2$。增量 $2N_aN_v+N_v^2$ 分别来自跨模态交互与世界 token 之间的交互。若采用独立 MLP、局部注意力或块稀疏掩码，应按实际可见边计数。给定 $N_a=50$，$N_v=200$ 时这部分配对量是纯动作的 $25$ 倍，$N_v=50$ 时是 $4$ 倍。该比值只刻画块内配对，无法直接换算端到端时延。前缀读取、专家权重、线性层、采样轮数和历史缓存也要计入。

如果前 $J$ 轮联合生成，剩余轮次只保留动作，而且这些轮次不再读世界键，那么每头每层累计的配对数是

$$
C=N_{\rm eval}N_a^2+J(2N_aN_v+N_v^2).
$$

@fig-wam-visibility 把世界位置放在动作位置之前。联合更新时四个区域都有配对。只算动作自注意力时，只有右下角保留。若动作还能读到世界缓存，左下角仍然参与计算，即使世界分支不再更新。

![世界与动作的联合注意力。行是 Query，列是 Key，灰色表示该区域不计算。](images/wam-visibility.svg){#fig-wam-visibility .lightbox}

对 10 轮采样，把联合轮数从 10 减到 2，总配对数就从 625,000 降至 145,000。若后八轮仍以动作查询读取缓存的世界键，还应加上 $8\times50\times200=80\,000$ 次配对。可见冻结世界分支、缓存世界分支和断开跨模态读取是三种不同的操作。

[单独打开联合生成配对实验](labs/structure.html#joint)

### 搜索带来的收益值得等多久

**Cosmos Policy 的 latent 槽位复用。** Cosmos Policy [[26]](#ref-26) 从 Cosmos-Predict2-2B 后训练，沿用视频扩散骨干。@fig-cosmos-policy 左侧是条件当前状态，右侧为目标序列。图中的红框显示了 latent 注入点。相机画面由原 Video VAE 编码，本体状态、连续动作块和回报则通过填充、重复和 reshape 写入占位 latent 帧。训练在视频 latent 空间去噪，再从动作槽位取回 $H_a\times d_a$ 数组。这里的动作不是 LLM 词表中的离散符号，也没有一套像 N1 那样独立迭代的动作 DiT。

![Cosmos Policy 的条件帧、动作与本体槽位、未来图像和价值槽位。Kim 等，论文图 8，CC BY 4.0，原图 [[26]](#ref-26)](images/cosmos-policy-figure8.jpg){#fig-cosmos-policy .lightbox}

用 $s,s',A,V$ 分别记当前状态、未来状态、动作块与回报槽位。策略训练从 $s$ 同时预测 $(A,s',V)$。世界模型固定 $(s,A)$，预测 $(s',V)$。价值训练再固定 $s'$，只把价值当作生成目标。改变槽位的可见和加噪方式，即可复用同一骨干。直接策略评测采用并行采样，执行时只消费动作，其他槽位仍参与生成。在线规划逐级生成动作、未来和价值，并用多次预测筛选候选。DreamZero 把时间依赖编码进块因果注意力，Cosmos Policy 用同一视频序列的潜帧位置和条件掩码区分训练任务及在线路径。

Cosmos Policy 的直接策略在一张 H100 上，LIBERO 和 RoboCasa 用 5 步去噪约需 0.61 s，ALOHA 用 10 步约需 0.95 s。两项测量的任务和输入都不同。要比较采样轮数，可以固定 RoboCasa，按论文附录 A.4.2 和表 2 对照 [[26]](#ref-26)。

| RoboCasa 去噪步数 | 墙钟时间 | 平均成功率 |
| ---: | ---: | ---: |
| 1 | 约 0.16 s | 66.4% |
| 5 | 约 0.61 s | 67.1% |

在这组测量中，多用约 450 ms 换来 0.7 个百分点的平均成功率差异。更大的决策变化来自对同一初态提出多个动作，再用未来结果排序。@fig-cosmos-planning 灰柱是直接策略，蓝柱用 $Q(s,a)$ 给动作打分，紫柱先预测 $s'$ 再用 $V(s')$ 评分。右侧是两项困难 ALOHA 任务的平均完成度评分。

![困难初态下，把糖果放入碗中和装入密封袋的完成度对照。Kim 等，Cosmos Policy 图 7，CC BY 4.0 [[26]](#ref-26)](images/cosmos-policy-figure7.png){#fig-cosmos-planning .lightbox}

三组均分为 59.5、61.3 和 72.0。基于世界模型的规划比直接策略高 **12.5 个评分点**，不能解读为二元成功率提高了 12.5 个百分点。规划检查点还经过策略执行轨迹的后训练，图中的差值包含额外训练和在线搜索两部分影响。

论文的 best-of-8 搜索为 8 个候选分别预测 3 个未来，每个未来再估计 5 次价值，合计 24 个未来和 120 次价值采样。8 张 H100 并行仍约需 4.9 s [[26]](#ref-26)。若目标和夹爪能保持不动，可以在合拢前花时间比较抓点。若杯子正在滑落，4.9 s 后的最优解可能仍针对旧位置。这时要量的是从采集到第一条修正命令生效的时间。

## 具身智能的学习与闭环执行

机械臂收到一条“向右移”的控制命令时，训练样本里的杯子可能已经离开相机拍到的位置。要知道策略学到了什么、执行时又错过了什么，先把一条真实轨迹的时间戳对齐。

### 具身数据与跨本体学习 {#示教经验与跨本体迁移}

看 @fig-droid-platform 上的两个外部视角、手腕相机和遥操作设备 [[34]](#ref-34)。相机记录场景，本体反馈记录关节与夹爪状态，操作端记录人的命令。以下用一段假设的抓杯日志说明如何生成训练样本，时间从一次曝光开始计算。

![DROID 采集平台上的相机、机械臂、夹爪与遥操作设备。Khazatsky 等，DROID v2，CC BY 4.0 [[34]](#ref-34)](images/droid-robot-platform.png){#fig-droid-platform .lightbox}

| 时间 | 记录 | 样本中的用途 |
| ---: | --- | --- |
| 0 ms | 手腕相机曝光，红杯偏右 | 观测，保留曝光时间与相机编号 |
| 4 ms | 本体状态到达，测量时刻为 −2 ms | 与曝光前最近的可用状态配对 |
| 20 ms | 操作员下发向右 5 mm 的命令 | 模仿学习的动作标签 |
| 40 ms | 编码器记录实际右移 3 mm | 动力学监督，保留命令和响应间的偏差 |
| 60 ms | 新画面中杯子随夹爪移动 | 核验接触结果，不能作为 20 ms 时的输入 |

若按日志行号拼接，就可能把 60 ms 的结果泄漏给 20 ms 的策略。跨本体训练还要统一时钟、坐标系、夹爪开闭语义和动作单位。Open X-Embodiment [[33]](#ref-33)、GR00T [[23]](#ref-23) 和 Gemini Robotics [[24]](#ref-24) 都面临如何复用任务知识并保留本体动作接口的问题。

行为克隆从已记录的命令学习。若示教只包含抓稳的轨迹，部署时杯子被推偏，策略就缺少恢复样本。可以用 Isaac Lab [[35]](#ref-35) 随机化相机位置、摩擦和执行延迟，补充失败与纠正轨迹，再用真机数据检验迁移 [[36]](#ref-36)。强化学习还可以把完成放置与等待时间一同计入回报。下面固定同一扰动，单独考察执行时序。

### 实时动作分块与异步执行 {#动作块控制节拍和异步缓冲}

把控制周期记为 $\Delta=1/f_c=20$ ms，策略耗时记为 $T$。50 步动作覆盖 1 s。同步执行先等策略返回，再执行 $K$ 步，等待期间保持位置。异步执行在消费旧块时生成下一块，理想供给余量为 $K\Delta-T$。令 $T=160$ ms，$K=10$ 时余量为 $+40$ ms，$K=5$ 时为 $-60$ ms。两种情况都要等 8 个控制周期才能拿到计算结果。

**能拿到动作和能执行动作之间，还隔着交接规则。** 实验采用一个推理线程，固定每 $K$ 步设一个交接边界。边界上先接收已完成的块，再发下一次请求。若计算还没完成，继续用旧块，跳过该边界的请求，不积压相机帧。迟到的结果等下一个边界才生效。设 $c$ 是实际采集步，$r$ 是就绪时刻，$d$ 是预定交接步，$u$ 是实际换块步，统一以控制周期计，则

$$
r=c+T/\Delta,\qquad d=c+K,\qquad
u=c+K\max\left(1,\left\lceil\frac{T}{K\Delta}\right\rceil\right).
$$

每个块从采集时刻编号，交接时跳过已过期的槽位。稳定节拍下，若两次实际换块间隔 $P=u-c$，旧块要覆盖等待和随后执行两段，需 $H_a\ge 2P$。实验用 50 步的绝对位置目标，初始缓冲已就绪。真机上只校验长度还不够。RTC [[37]](#ref-37) 将已经承诺的动作作为采样条件，对尚可调整的重叠区使用软约束，以减小接缝处的不连续。

### 闭环控制与性能仿真 {#可复现的时延规划和闭环仿真}

把抓杯过程缩到一条水平轴上。从夹爪已对准杯子的时刻开始，初始位置和目标都为 1。默认在第 23 步开始时，杯子突然移到 1.35。每个动作块重复给出采集时的目标位置，控制器每步最多移动 0.07，尚未生效的新块不能改变旧目标。记 $g_c$ 为采集时看到的位置，$x_t$ 为步首夹爪位置，在该块有效期内有

$$
x_{t+1}=x_t+\operatorname{clip}(g_c-x_t,-0.07,0.07).
$$

[下方实验]{#fig-world-sweep}把三种调度放到同一条时间轴。即时重算用零时延作为对照。同步和异步使用相同的策略耗时。图的纵轴是步首误差 $|g_t-x_t|$，下方圆点是实际换块，红叉表示错过交接。移动读取游标，对照夹爪、杯子与误差曲线。再改变移位步，观察第一次纠偏命令的采集和生效时间。

<iframe id="world-lab" src="labs/world-lab.html" title="具身策略与闭环控制仿真" width="100%" height="860" loading="lazy" style="border:0"></iframe>
<script>
window.addEventListener("message", (event) => {
  const lab = document.getElementById("world-lab");
  if (event.source === lab.contentWindow && event.data?.type === "world-lab-height") {
    lab.height = Math.ceil(event.data.height + 4);
  }
});
</script>

[单独打开闭环仿真](labs/world-lab.html)

**默认 $K=5$，推理耗时 160 ms。** 即时重算会在第 25 步看到扰动，但异步线程此时还在计算第 20 步的请求。第 25 步既没等到新块，也没能发出新请求。直到第 30 步才采集到变化，第 38 步就绪，错过第 35 步的交接，最终在第 40 步生效。

| 调度 | $K$ | 采集 → 就绪 → 预定 → 生效（步） | 生效时观测年龄 | 移位后恢复时间 |
| --- | ---: | --- | ---: | ---: |
| 即时 | 5 | 25 → 25 → — → 25 | 0 ms | 140 ms |
| 即时 | 10 | 30 → 30 → — → 30 | 0 ms | 240 ms |
| 同步 | 5 | 26 → 34 → — → 34 | 160 ms | 320 ms |
| 同步 | 10 | 36 → 44 → — → 44 | 160 ms | 520 ms |
| 异步 | 5 | 30 → 38 → 35 → 40 | 200 ms | 440 ms |
| 异步 | 10 | 30 → 38 → 40 → 40 | 200 ms | 440 ms |

两档异步执行都要等 7 步才采到新目标，随后经过 8 步推理和 2 步边界等待，最后用 5 步走完 0.35。第 45 步误差归零，恢复用时 $(7+8+2+5)\times20=440$ ms。观测年龄只包含采集后的推理和交接等待。同步 $K=5$ 在这次扰动下反而更快，因为第 26 步恰好发出了新请求。换一个扰动相位，排名可能改变。

**如果杯子在别的时刻移动呢？** 同步周期是 $5+8=13$ 步，异步周期是 $5\lceil8/5\rceil=10$ 步。两套时钟每 $\operatorname{lcm}(13,10)=130$ 步重新对齐。对每个移位步 $s=1,\ldots,130$，都从同一个初始状态独立运行。周期为 $P$ 时，到下一次采集还要等 $w_P(s)=P\lceil s/P\rceil-s$ 步。夹爪走完 0.35 需要 5 步，于是

$$
T_{\rm sync}=20[w_{13}(s)+8+5]\ \mathrm{ms},\qquad
T_{\rm async}=20[w_{10}(s)+10+5]\ \mathrm{ms}.
$$

同步等待采集的范围为 0～12 步，平均 6 步。异步为 0～9 步，平均 4.5 步。按最短、平均、最长排列，同步恢复时间为 **260、380、500 ms**，异步为 **300、390、480 ms**。异步减少了最坏情况下的等待，平均恢复却慢了 10 ms。这个排序取决于单线程、固定交接、速度限制和等权相位，不能当作真实机器人的时延测量。

**再固定 $K=5$，把耗时从 110 ms 调到 100 ms。** 这次推理赶上了交接，采集提前到第 25 步，生效提前到第 30 步，恢复只需 240 ms。这个台阶来自固定边界和忙时跳过请求的组合。允许就绪即换块，或用并行线程接收新帧，都会改变结果。部署时还应检查尾时延、缓冲耗尽次数以及实际执行的时间戳。

### 多时间尺度计算架构 {#不同时间尺度上的系统分工}

NVIDIA 的 Unitree G1 部署把决策、动作预测和运动控制分开。可选任务层指定目标，GR00T 2 Lightning 根据相机和本体状态预测一段全身运动，SONIC 再结合实时本体反馈生成关节目标。白皮书图 9 给出了三个不同的时间量 [[28]](#ref-28)。

| 接口 | 时间尺度 | 具体工作 |
| --- | --- | --- |
| 策略请求 | 约每秒一次 | 根据新观测重规划 |
| 单块覆盖 | 1.6 s | 预测 80 个运动 token 及夹爪宽度 |
| SONIC 消费 | 50 Hz，每 20 ms 一步 | 读取运动 token 和本体状态，输出关节目标 |

@fig-lightning-latency 的两幅图使用不同的横轴刻度。看右侧 Jetson Thor 120 W 一栏，基线为 720.41 ms，优化后为 123.97 ms。最后两条从 182.22 ms 降至 123.97 ms，对应视频去噪由 2 次减到 1 次、动作去噪由 4 次减到 2 次。更早几条还包含运行时、TensorRT、CUDA Graph 和 FP8 等优化。

![GR00T 2 Lightning 在 Unitree G1 上的预测时延中位数。NVIDIA 白皮书图 19，节选图表 [[28]](#ref-28)](images/gr00t2-figure19.png){#fig-lightning-latency .lightbox}

白皮书附录 H 与表 26 的 G1 口径包含 VAE 编码。约 **124 ms** 是预热 20 次后对 500 次模型预测取的中位数，没有覆盖从传感器曝光到关节响应的全部时间，也不能当作最坏时延。机器人可以在策略计算时继续按 50 Hz 消费旧块。这个部署的请求周期和缓冲方式与红杯实验不同，不能直接把 124 ms 代入教学模型来判断真机是否漏期。

## 总结与思考

夹爪挡住杯子时，先看触觉或历史观测能否区分夹稳和滑落。接着问预测能否改变动作选择。若预测只在训练时改善了策略，部署时可以直接出动作。若两条路径的风险要到现场才分得清，就要为候选搜索留出时间。若动作生成本身依赖未来画面，还要计入视觉 token 的迭代成本。最后沿时间戳检查这次修正赶上了哪次交接。红杯实验中，缩短请求间隔曾经一毫秒也没省，直到策略能在 100 ms 内交付，第 25 步看到的变化才真正提前改变了动作。

## 参考与引用

1. []{#ref-1}**原始论文** Ha 与 Schmidhuber，[World Models](<https://arxiv.org/abs/1803.10122>)，2018
2. []{#ref-2}**研究文章** LeCun，[A Path Towards Autonomous Machine Intelligence](<https://openreview.net/forum?id=BZ5a1r-kVsf>)，2022，v0.9.2
3. []{#ref-3}**技术文章** Fei-Fei Li / World Labs，[A Functional Taxonomy of World Models](<https://drfeifei.substack.com/p/a-functional-taxonomy-of-world-models>)
4. []{#ref-4}**原始论文** Bruce 等，[Genie: Generative Interactive Environments](<https://arxiv.org/abs/2402.15391>)，ICML 2024
5. []{#ref-5}**开源项目** NVIDIA，[NVIDIA Cosmos](<https://github.com/NVIDIA/Cosmos>)
6. []{#ref-6}**原始论文** Hafner 等，[Learning Latent Dynamics for Planning from Pixels](<https://proceedings.mlr.press/v97/hafner19a.html>)，ICML 2019
7. []{#ref-7}**原始论文** Hafner 等，[Mastering diverse control tasks through world models](<https://doi.org/10.1038/s41586-025-08744-2>)，Nature，2025
8. []{#ref-8}**官方技术资料** Google DeepMind，[Genie 3: A new frontier for world models](<https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/>)，2025
9. []{#ref-9}**官方技术资料** Google DeepMind，[Genie 4](<https://deepmind.google/models/genie/>)
10. []{#ref-10}**原始论文** Assran 等，[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](<https://arxiv.org/html/2506.09985v1>)，2025
11. []{#ref-11}**官方技术资料** World Labs，[Marble: A Multimodal World Model](<https://www.worldlabs.ai/blog/marble-world-model>)，2025
12. []{#ref-12}**原始论文** Brohan 等，[RT-1: Robotics Transformer for Real-World Control at Scale](<https://arxiv.org/abs/2212.06817>)，2022
13. []{#ref-13}**原始论文** Brohan 等，[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](<https://arxiv.org/html/2307.15818>)，2023
14. []{#ref-14}**原始论文** Kim 等，[OpenVLA: An Open-Source Vision-Language-Action Model](<https://arxiv.org/html/2406.09246v3>)，2024
15. []{#ref-15}**原始论文** Pertsch 等，[FAST: Efficient Action Tokenization for Vision-Language-Action Models](<https://arxiv.org/abs/2501.09747>)，2025
16. []{#ref-16}**原始论文** Zhao 等，[Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](<https://arxiv.org/abs/2304.13705>)，2023
17. []{#ref-17}**原始论文** Chi 等，[Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](<https://arxiv.org/abs/2303.04137>)，2023
18. []{#ref-18}**原始论文** Black 等，[$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control](<https://arxiv.org/html/2410.24164v4>)，2024
19. []{#ref-19}**技术报告** NVIDIA，[GR00T N1: An Open Foundation Model for Generalist Humanoid Robots](<https://arxiv.org/html/2503.14734v2>)，2025
20. []{#ref-20}**官方技术资料** Physical Intelligence，[Physical Intelligence (π) – Blog](<https://www.pi.website/blog>)
21. []{#ref-21}**技术报告** Physical Intelligence，[π₀.₇: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities](<https://www.pi.website/download/pi07.pdf>)，2026
22. []{#ref-22}**官方技术资料** Physical Intelligence，[VLAs with Long and Short-Term Memory](<https://www.pi.website/research/memory>)，2026
23. []{#ref-23}**官方技术资料** NVIDIA，[Isaac GR00T | Humanoid Robot Development Platform | NVIDIA](<https://developer.nvidia.com/isaac/gr00t>)
24. []{#ref-24}**原始论文** Gemini Robotics Team，[Gemini Robotics: Bringing AI into the Physical World](<https://arxiv.org/abs/2503.20020>)，2025
25. []{#ref-25}**原始论文** Ye 等，[World Action Models are Zero-shot Policies](<https://arxiv.org/html/2602.15922v1>)，2026
26. []{#ref-26}**原始论文** Kim 等，[Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning](<https://arxiv.org/html/2601.16163v1>)，2026
27. []{#ref-27}**官方技术资料** NVIDIA，[GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation](<https://research.nvidia.com/labs/gear/gr00t-2/>)，2026
28. []{#ref-28}**技术报告** NVIDIA，[GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation](<https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf>)，2026
29. []{#ref-29}**技术报告** NVIDIA，[Cosmos 3: Omnimodal World Models for Physical AI](<https://arxiv.org/html/2606.02800v4>)，2026
30. []{#ref-30}**原始论文** WorldVLA 项目组，[WorldVLA: Towards Autoregressive Action World Model](<https://arxiv.org/abs/2506.21539>)，2025
31. []{#ref-31}**原始论文** Robbyant，[Causal World Modeling for Robot Control](<https://arxiv.org/abs/2601.21998>)，2026
32. []{#ref-32}**原始论文** Lin 等，[JEPA-WAM: Learning Vision-Language-Action Policies with Joint-Embedding World Modeling](<https://arxiv.org/html/2608.09381v1>)，2026
33. []{#ref-33}**原始论文** Open X-Embodiment Collaboration，[Open X-Embodiment: Robotic Learning Datasets and RT-X Models](<https://arxiv.org/abs/2310.08864>)，ICRA 2024
34. []{#ref-34}**原始论文** Khazatsky 等，[DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](<https://arxiv.org/html/2403.12945v2>)，RSS 2024
35. []{#ref-35}**官方文档** NVIDIA，[Welcome to Isaac Lab!](<https://isaac-sim.github.io/IsaacLab/main/>)
36. []{#ref-36}**原始论文** Tobin 等，[Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](<https://arxiv.org/abs/1703.06907>)，IROS 2017
37. []{#ref-37}**原始论文** Black、Galliker 与 Levine，[Real-Time Execution of Action Chunking Flow Policies](<https://arxiv.org/html/2506.07339v2>)，2025
38. []{#ref-38}**源码** Physical Intelligence，[openpi/src/openpi/models/pi0.py](<https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py>)，main
39. []{#ref-39}**技术文章** Physical Intelligence，[Our First Generalist Policy](<https://www.pi.website/blog/pi0>)，2024
40. []{#ref-40}**项目演示** Ye 等，[DreamZero Tasks Visualizer](<https://dreamzero0.github.io/evals_gallery/>)，2026
