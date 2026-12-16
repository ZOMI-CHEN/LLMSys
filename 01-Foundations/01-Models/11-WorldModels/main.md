<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.11 世界模型与具身智能

<style>
@media (max-width: 767.98px) {
  main mjx-container[display="true"] {
    max-width: 100%;
    overflow-x: auto;
    overflow-y: hidden;
    padding-block: .25rem;
  }
}
</style>

机械臂收到指令：“把红色杯子放进托盘。”相机能看到杯子和托盘，手腕相机却会在接近时被夹爪挡住。杯子可能被推偏，也可能在提起时滑落。系统既要选对目标，也要在观测不完备、动作结果不确定的情况下持续修正。一次预测够不够，要看它保留了哪些状态、预测了多远，以及动作执行期间还能多快拿到新观测。

[扩散与生成架构](../08-Diffusion/section.html)提供了生成连续信号的方法，[多模态大模型](../09-Multimodal/section.html)解释了图像与语言如何进入同一计算流程，[预测式学习](../10-Predictive/section.html)把预测目标移到表征空间。沿 @fig-world-roadmap 的箭头读到多模态表征之后，先看决策时谁来选动作。世界模型由规划器把预测转成行动，VLA 直接生成动作块，世界动作模型在共享学习或生成路径中耦合预测与行动。三条路线都要接入执行反馈。

![从基础模型到具身闭环的技术路线](images/world-roadmap.png){#fig-world-roadmap .lightbox width="90%"}

## 世界模型与具身智能概述

同一个“世界模型”，在机器人规划、视频生成和三维内容制作中承担的工作不同。区分这些用法，最直接的办法是看模型接收什么、交付什么，以及下游据此做哪一步决策。

### 世界模型的定义与分类 {#世界状态动态和行动}

从桌面相机切换到手腕相机，杯子在图像里移动了。机械臂碰到杯子，杯子也会在图像里移动。怎样区分这两种变化？@fig-world-interfaces 左边的 Renderer 保持世界状态不变，换个视角观察同一场景。中间的 Simulator 接受动作并改变状态。右边的 Planner 则从目标出发，在可执行动作中作选择。三者在一次抓取中都可能被调用 [[3]](#ref-3)。

![世界状态与渲染、模拟、规划三个接口](images/world-interfaces.png){#fig-world-interfaces .lightbox width="85%"}

Ha 与 Schmidhuber 用视觉压缩和循环动力学学习环境，让控制器在模型生成的环境中学习或接受检验 [[1]](#ref-1)。LeCun 的预测式认知架构强调从观测学习抽象表征，再用层次化预测支持规划 [[2]](#ref-2)。World Labs 从能力出发讨论环境的呈现、模拟与规划 [[3]](#ref-3)。把 @fig-world-functions 的条件逐个固定下来，就能设计对照实验。固定状态 $s$ 改变视角 $v$，看杯柄是否仍在同一侧。固定初态改变动作 $a$，量杯子在桌面坐标系中的位移。固定场景改换目标 $g$，检查规划器是否会绕开挡在新路径上的物体。

![渲染、模拟与规划的输入输出，按 World Labs 的功能视角组织](images/world-functions.png){#fig-world-functions .lightbox}

广义上，世界模型可以支撑对环境结构、动态或交互的建模。下文计算动作后果时使用狭义定义，即从当前状态和动作预测后继状态。LLM生成语言序列，视觉语言模型（VLM）把图像和语言接入理解或生成过程，视觉语言动作模型（VLA）输出能够映射到机器人控制接口的动作。世界动作模型（WAM）把世界状态的演化和动作生成纳入同一个学习或生成接口。具身系统还需要状态估计、执行器、控制反馈和安全约束。

DeepMind 的 Genie 用可控视频生成构造交互环境 [[4]](#ref-4)。NVIDIA 的 Cosmos 把世界预测、条件生成与物理推理组织为面向 Physical AI 的模型和数据工具 [[5]](#ref-5)。交互环境的画面响应、操纵所需的接触动力学、机器人的控制命令可以由不同模块分别承担。

研究路线的区别还体现在什么结果算作有效。环境动力学需要正确区分不同动作后果，交互模拟还要求下一次输入可继续改变环境。下表先列出各路线的主要验证对象，随后再展开各自保留的表示。

| 研究路线 | 核心问题 | 代表工作及其验证对象 |
| --- | --- | --- |
| 环境动力学 | 执行动作后状态和奖励如何变化 | Dreamer，在学习到的环境里展开潜空间轨迹 |
| 预测式学习 | 哪些抽象状态足以支持预测和决策 | V-JEPA，预测视频表征与目标距离 |
| 空间智能 | 换视角后能否保持场景结构和对象位置 | Marble，重渲染持久三维场景 |
| 交互模拟 | 一次新的输入能否改变后续过程 | Genie，逐帧控制生成环境 |
| Physical AI | 如何组织物理预测、推理、数据和策略 | Cosmos，按任务设置条件与输出 |

这些路线可以共存。机器人可以先用三维表示定位物体，再用潜空间预测器比较候选动作。两项计算分别依赖什么观测，由部分可观测性决定。

### 环境状态与部分可观测性 {#从摄像头观测估计任务状态}

若机械臂能直接获得决定下一步演化的完整状态 $s_t$，可以用马尔可夫决策过程（MDP）描述 $p(s_{t+1}\mid s_t,a_t)$。真机通常只获得观测 $o_t$，例如多视角图像与力传感器数据，以及单独记作 $q_t$ 的本体感知信息。两种物理状态可能产生同一帧图像：夹爪外观相同，杯子却可能已经滑动。在部分可观测的马尔可夫决策过程（POMDP）里，估计器先用上一步动作预测，再用新观测校正。为简洁起见，把本体感知并入下面的观测似然：

$$
\begin{aligned}
\bar b_t(s)&=\int p(s\mid s',a_{t-1})\,b_{t-1}(s')\,\mathrm ds',\\
b_t(s)&=\frac{p(o_t,q_t\mid s)\bar b_t(s)}
              {\int p(o_t,q_t\mid \tilde s)\bar b_t(\tilde s)\,\mathrm d\tilde s}.
\end{aligned}
$$

$b_t$ 是条件于历史的状态分布。神经模型常用有限维表征 $z_t=E_\phi(o_{\le t},q_{\le t},a_{<t})$ 近似提取其中与任务有关的信息。策略 $\pi$ 根据表征或观测历史和目标 $g$ 生成动作 $a_t$，动力学模型则回答该动作会如何改变 $z_t$。@fig-world-loop 中的反馈箭头对应上式第二行。抓取期间如果杯子被移动，新的观测应改变对杯子位置和夹持状态的估计，再更新还未执行的动作。

![观测、策略或规划、动作执行和环境反馈](images/world-loop.png){#fig-world-loop .lightbox}

全文以 @fig-world-cup 的三个阶段为例。定位时需要杯口朝向和可达空间，抓取时需要判断夹爪与杯子的接触状态，搬运时需要判断杯子是否到达托盘上方。三种判断需要的观测和预测都不同。动作块记为 $A_t=(a_t,\ldots,a_{t+H_a-1})$，$H_a$ 是动作预测步数，$H_w$ 是世界预测步数，$K\le H_a$ 是每次推进的实际执行步数，$M$ 是候选动作序列数。同一算例中，每步动作对应一个固定控制周期。

![统一任务：定位红杯、抓取并放入托盘](images/world-cup.png){#fig-world-cup .lightbox}

可以把夹持状态简化为“已夹稳”和“未夹稳”。假设夹爪闭合后，先验给前者的概率是 $0.6$。某个触觉信号在这两类状态下出现的概率分别是 $0.9$ 和 $0.2$。收到信号后，夹稳的后验概率变成 $0.54/(0.54+0.08)\approx0.871$。若关掉触觉输入，而遮挡下的图像在两种状态下同样可能，后验就仍为 $0.6$。这组假设说明了传感器的作用。即使视觉分辨率提高一倍，也未必能替代一次能区分接触状态的测量。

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

这里 $r_t$ 是观测到的奖励或任务反馈，$q_\phi$ 表示概率模型，和本体状态 $q_t$ 是不同对象。真实轨迹训练时，从后验取样，再预测观测和奖励。固定 $h_t$，记 $y_t=(o_t,r_t)$，把边缘似然积分中的联合密度乘除以 $q_\phi$，即可把积分改写成后验下的期望。

$$
\begin{aligned}
\log p_\theta(y_t\mid h_t)
&=\log\mathbb E_{q_\phi}\left[
 \frac{p_\theta(y_t\mid h_t,\xi_t)p_\theta(\xi_t\mid h_t)}
 {q_\phi(\xi_t\mid h_t,e_t)}
 \right]\\
&\ge \mathbb E_{q_\phi}\!\left[\log p_\theta(y_t\mid h_t,\xi_t)\right]
-D_{\mathrm{KL}}\!\left(q_\phi\Vert p_\theta\right).
\end{aligned}
$$

不等式来自对数的凹性。处理整条轨迹时，还要对早期潜变量的后验取期望，因为它们参与决定 $h_t$。忽略继续信号等额外预测头时，单步负下界为

$$
\mathcal L_t =
\mathbb E_{q_\phi}\left[-\log p_\theta(o_t,r_t\mid h_t,\xi_t)\right]
+D_{\mathrm{KL}}\big(q_\phi(\xi_t\mid h_t,e_t)\,\Vert\,p_\theta(\xi_t\mid h_t)\big).
$$

重建项迫使状态携带对观测和反馈有用的信息，KL 项把模型在想象中能获得的先验拉向观测校正后的分布。获得真实观测时，RSSM 从后验采样以更新潜空间状态。预测未来时，模型使用先验递推。确定性记忆可以保留接近方向，随机状态可以表达遮挡下的多种夹持结果。PlaNet 还讨论了多步潜空间训练，DreamerV3 使用离散潜变量，并将先验与后验的 KL 项拆成两项。动力学损失对后验停止梯度，使先验学习匹配后验。表征损失对先验停止梯度，约束后验编码的状态可被递推模型预测。


### 想象轨迹学习与预测式规划 {#在模型中学习策略或在执行时搜索}

给定 $z_t$ 和候选动作 $A_t$，正向模型的滚动预测满足

$$
p_\theta(z_{t+1:t+H_w}\mid z_t,A_t)
=\prod_{j=0}^{H_w-1}p_\theta(z_{t+j+1}\mid z_{t+j},a_{t+j}),
$$

此处假设动作覆盖 $H_w$ 步，并由 $z_t$ 提供预测所需的历史。预测的下一状态会成为下一轮输入，因此一次前向的误差会改变后续计算的条件。Dreamer 的 Actor 在每个想象状态采样动作，Critic 将模型奖励、继续概率与后续价值组合成多步目标。已训练的 Actor 在部署时根据真实观测校正后的状态直接给出动作，单次执行仍需运行状态更新。PlaNet 则在执行阶段在线搜索候选动作序列。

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

<iframe src="images/structure.html#search" title="候选轨迹批处理实验" width="100%" height="690" loading="lazy" style="border:0"></iframe>

[单独打开候选轨迹批处理实验](images/structure.html#search)

下面是一次候选评分的最小实现。为了看清动作排序，沿桌面只保留一个坐标，目标设在 1。三条候选分别是原地不动、分两步接近、一步跨过目标。状态转移采用位置加增量，末端误差与动作平方和构成代价。内层用向量同时推进所有候选，时间维仍需递推。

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

## 空间智能与现代世界模型

模型可以预测可解码的未来视频、任务相关的潜状态，或保留能从新视角观察的三维场景。@fig-world-representations 从上到下并列 Genie 与 Cosmos Predict、V-JEPA 2-AC 和 Marble 所代表的三类接口。视频预测和潜空间预测把动作作为预测条件，三维场景表示则以场景和视角为渲染条件。

![视频生成、潜空间预测和三维空间表示的三条路径](images/world-representations.png){#fig-world-representations .lightbox}

### 生成式与交互式世界模型 {#视频预测抽象状态与三维场景}

一般的视频生成模型可以根据初始图像和文本合成一段演化。交互式模型还要在每一步接受新的操控输入，并根据其效果更新后续状态。Genie [[4]](#ref-4) 需要从无动作标签的视频中学习这一操控接口，因此拆出三个网络。[原论文图 2](https://arxiv.org/html/2402.15391v1#S1.F2)展示了感知、潜动作和动态预测怎样接入同一训练过程。


Video Tokenizer 使用时空 Transformer 和向量量化，将视频编码为离散帧 token $z_{1:T}$，并训练解码器恢复像素。Latent Action Model（LAM）从相邻帧及上下文估计离散潜动作 $\tilde a_t$。训练时，LAM 的解码器根据历史帧和该动作码重建下一帧，让码本提取能够解释帧间变化的信息。部署时，用户直接选择潜动作，LAM 的动作推断支路退出生成路径。潜动作只有在训练数据中学习出的语义，没有机器人关节或末端执行器的控制单位。

Dynamics Model 将历史帧 token 与潜动作一起输入时空 Transformer，以掩码预测方式学习下一帧的 token 分布。时空块先在同帧空间位置上做注意力，再在相同位置沿时间做因果注意力。在生成阶段，模型多轮填补下一帧 token，解码显示，并把生成帧加入历史。循环能接受新的操控输入，因而同一个初始画面会随不同输入演化。[Genie 原研究演示](https://sites.google.com/view/genie-2024/home)展示了条件图像与分叉轨迹。[Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/) [[8]](#ref-8) 和 Genie 4 [[9]](#ref-9) 进一步展示了更丰富的可交互场景，后续模型的公开演示与这里解析的第一代网络应按各自版本理解。

<iframe title="Genie 3 在操控输入下持续生成后续画面" src="https://www.youtube-nocookie.com/embed/PDKhUknuQDg" loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" allowfullscreen style="display:block;width:100%;aspect-ratio:16 / 9;border:0;margin:1rem 0 .25rem"></iframe>

**Genie 3 在操控输入下持续生成后续画面** · [官方视频](https://www.youtube.com/watch?v=PDKhUknuQDg) [[8]](#ref-8)

工业视频世界模型还可用于生成训练样本。Cosmos Predict 面向世界动态预测，Transfer 按结构条件改变视觉外观，Reason 处理视觉语言推理。用于机器人控制时，需要分别验证观察到的变化、动作条件的准确性和接触后的可执行性。

### 潜空间预测世界模型

V-JEPA 2 [[10]](#ref-10) 先在图像与视频上训练编码器和预测器，让预测器根据可见上下文恢复被遮挡区域的目标特征。动作条件阶段冻结视频编码器，再用 DROID 的图像、动作与本体状态训练 V-JEPA 2-AC 的帧因果预测器。两阶段使用的数据与计算不同。第一阶段学习通用视频表征，第二阶段学习具体动作怎样改变该表征。

@fig-vjepa-paper 从左到右展示这两个阶段及目标图像规划。动作条件预测器根据机器人状态和候选控制量得到未来特征 $\hat z_{t+H_w}(A)$。规划阶段常可概括为在同一编码器的表征空间比较预测与目标，即 $\min_A d(\hat z_{t+H_w}(A),E_\phi(o_{\rm goal}))$。这里 $d$ 表示任务所用的特征差异，论文 §4 按目标设计评分。评估候选时可以省去将每条轨迹解码为像素的开销。

![V-JEPA 2 的视频预训练、动作条件建模与视觉目标规划，候选按 $d(\hat z,E_\phi(o_{\rm goal}))$ 评分。Assran 等，论文图 1，CC BY 4.0，原图 [[10]](#ref-10)](images/vjepa2-figure1.png){#fig-vjepa-paper .lightbox}

@fig-vjepa-ac 进一步展示两阶段的训练网络。[左侧]{#fig-vjepa-pretrain-panel}的预训练预测器接收遮挡后的上下文，[右侧]{#fig-vjepa-action-panel}的预测器接收机器人动作与位姿。右侧两路冻结编码器分别处理已观测帧与后续目标帧，模型用 L1 特征误差训练动作条件预测器。

![V-JEPA 2 与 V-JEPA 2-AC 的训练网络。Assran 等，图 2 左右分图，CC BY 4.0 [[10]](#ref-10)](images/vjepa-training.png){#fig-vjepa-ac .lightbox}

若表征弱化夹持滑移等信息，特征距离较小也可能对应执行失败。需要在同一目标下比较候选排序和实际成功率，特别是遮挡和接触切换前后。视频预测与 latent 预测都可以用多步展开校验，区别在于输出空间和监督信号。

### 空间智能与三维世界表示

World Labs 的 Marble [[11]](#ref-11) 接收文本、单张图像、多张图像或视频等条件，生成可从不同视角查看的三维场景。用多图输入时，应先看给定视角间的相对位置，再绕场景检查未输入视角上的墙面、遮挡和物体关系。官方多图示例里的会议室可用桌面、窗和屏幕作为参照。[Marble 官方示例与可浏览场景](https://www.worldlabs.ai/blog/marble-world-model)

场景状态可以跨视角复用，渲染器按新相机姿态生成观测。这对多视角定位和重访尤为有用。可渲染结构对接触、支撑、摩擦等物理量没有直接约束，操纵还需要额外的几何碰撞表示或动力学模型。空间一致性和控制所需的动力学因此应分别评估。

<iframe title="World Labs Marble 的官方场景展示" src="https://www.youtube-nocookie.com/embed/UslQB4LUueI" loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" allowfullscreen style="display:block;width:100%;aspect-ratio:16 / 9;border:0;margin:1rem 0 .25rem"></iframe>

**World Labs Marble 的官方场景展示** · [官方视频](https://www.youtube.com/watch?v=UslQB4LUueI) [[11]](#ref-11)

### 世界表示与计算复杂度 {#表示怎样改变计算}

设一段视频生成 $\ell_t$ 个时间位置，每个位置含 $\ell_s$ 个空间 token，则视频段有 $N_v=\ell_t\ell_s$ 个 token。在全连接注意力中，每层注意力得分的计算随 $N_v^2$ 增长。以 Genie 的分解注意力为例，忽略因果掩码的常数因子，每层查询配对量为 $O(\ell_t\ell_s^2+\ell_s\ell_t^2)$。若每帧还要多轮掩码采样，单帧生成的重复前向需要另计。局部窗口和历史缓存也会改变实际工作量。潜空间表征也可能保留稠密时空块，其 token 和宽度应按实际表示计数。三维模型则要计入场景状态、更新以及每个请求视角的渲染成本。

把每帧的空间位置展成一行。全连接层中的每个查询都要读 $\ell_t\ell_s$ 个键。分解后，第一层只在该行内读取 $\ell_s$ 个键，第二层只在该列读取 $\ell_t$ 个键。第二层读到的是各帧已经混合过空间信息的结果，所以两个不同行、不同列的位置仍能通过中间节点交换信息。两次注意力的权重受到分解结构约束，通常不能复现任意全连接权重矩阵。

在下方矩阵中切换到“空间后接时间”。8 帧、每帧 16 个位置时，每头的配对量从 $128^2=16\,384$ 降到 $128(16+8)=3\,072$。把时间位置降到 1，分解路径反而多出 16 次自身配对。是否值得单设时间层，还要看投影、数据重排与算子启动的开销。

<iframe src="images/structure.html#space" title="时空注意力实验" width="100%" height="690" loading="lazy" style="border:0"></iframe>

[单独打开时空注意力实验](images/structure.html#space)

对抓取任务而言，省掉一次像素解码与省掉一次状态更新有不同后果。前者可能只影响操作者能看到的预览，后者会改变规划器能比较的动作序列。下表按下游需要保留的结果区分三种表示。

| 路线 | 主要状态或输出 | 优先验证的能力 | 主要计算来源 |
| --- | --- | --- | --- |
| 生成式世界模型 | 视频 token、视频 latent 或帧 | 给定动作后的可见结果与长时一致性 | 时空注意力、采样、可选解码 |
| 潜空间动力学 | 预测特征或随机潜变量 | 接触前后的状态区分和轨迹排序 | 循环更新或时空预测、多候选展开 |
| 空间世界模型 | 几何、对象与可渲染场景 | 多视角一致性、遮挡后对象持久性 | 场景维护、更新与视角渲染 |

可组合的设计是用三维状态维护杯子的位置、用潜空间模型预测动作后果，再在数据生成或诊断时把相关结果渲染出来。这样可以分别验证状态跟踪、物理预测与视觉呈现，也能看清线上规划需要为哪些模块付出计算代价。

## 视觉语言动作模型（VLA）

世界预测比较的是不同动作的后果，VLA 直接给机械臂生成动作。它把指令里的“红色杯子”绑定到图像中的目标，再依据本体状态给出控制接口可接收的数组。接口设计会一路影响监督信号、生成顺序和动作何时可用。

### 机器人动作空间与 Token 化 {#从机器人命令到动作序列}

示例采用七维末端动作 $a_t=(\Delta x,\Delta y,\Delta z,\Delta\omega_x,\Delta\omega_y,\Delta\omega_z,u_{\rm grip})$。前三维是指定坐标系中的位移增量，中间三维是局部旋转向量，最后一维是夹爪指令。部署时要约定参考坐标系、归一化范围、夹爪开闭语义和下发节拍。关节位置、关节速度和末端位姿的含义不同，即使数组形状相同，训练轨迹也不能直接混用。

均匀标量量化把归一化动作区间 $[l,u]$ 划为 $B$ 个等宽桶，用桶中心反量化时，区间内绝对误差上界为 $(u-l)/(2B)$。超过区间的输入还会出现截断误差。RT-1 用离散动作学习机器人控制 [[12]](#ref-12)，RT-2 把动作编码引入视觉语言模型的输出接口，并保留视觉语言训练信号 [[13]](#ref-13)，OpenVLA 提供开放的基于动作 token 的 VLA 路线 [[14]](#ref-14)。按每维一个 token 逐步输出，$50$ 步七维动作对应 $350$ 个动作 token，未计特殊符号。FAST 对动作块先做时间维离散余弦变换，再量化并压缩系数序列，可以减少输出 token，压缩效果与轨迹频率分布有关 [[15]](#ref-15)。

OpenVLA 的 7B 模型将图像输入 DINOv2 和 SigLIP。两路特征按同一 patch 对齐并沿通道拼接，再由投影 MLP 映射到 Llama 2 的输入空间。图像 token 接到语言指令 token 前面。@fig-openvla-architecture 左侧展示视觉融合和 token 投影，右侧展示 Llama 2 输出的离散动作序列。训练只在动作 token 上计下一 token 交叉熵。每个动作维度按训练集第 1 到第 99 百分位划分为 256 桶，再复用词表尾部 256 个 ID。因果解码对应 $p(u_{1:n}\mid c_t)=\prod_{i=1}^{n}p(u_i\mid c_t,u_{<i})$。部署时使用训练数据对应的统计量反量化和反归一化。

![OpenVLA 从融合视觉特征、语言条件到动作 token 的网络。Kim 等，论文图 2，CC BY 4.0，原图 [[14]](#ref-14)](images/openvla-figure2.png){#fig-openvla-architecture .lightbox}

图文前缀可做一次 Prefill 并保留 KV，随后每个动作 token 仍需一次因果 Decode。OpenVLA 基础模型一次预测一条动作，本节的 350 token 是对 50 步逐维序列的假设推算。原论文 §3.5 报告，未编译和未使用推测解码的 BF16 模型约需 15 GB GPU 内存，在单张 RTX 4090 上约为 6 Hz。这里的策略调用速率与后文执行器的控制频率有独立口径。

<video controls playsinline preload="none" aria-label="OpenVLA 在 WidowX 平台上将茄子放入碗中" style="display:block;width:100%;aspect-ratio:16 / 9;background:#101820;margin:1rem 0 .25rem">
  <source src="https://openvla.github.io/static/videos/carousel/bridge_pick_clutter.mp4" type="video/mp4">
</video>

**OpenVLA 在 WidowX 平台上将茄子放入碗中** · [项目原页](https://openvla.github.io/) [[14]](#ref-14)

### 动作生成机制与 Action Chunking {#动作生成和分块是两个维度}

@fig-world-action-heads 的四条路径可以共用同一个条件 $c_t=(o_{\le t},q_t,g)$。第一条把动作符号的概率按序分解，需要逐 token 解码。第二条直接回归连续数组，单次头部计算即可交付整个动作块。不过，两种绕障动作同时合理时，逐点平方误差可能把它们平均到障碍物上。ACT 将动作分块与条件变分自编码器结合，并在推理中用时间集成平滑相邻块对同一时刻的预测 [[16]](#ref-16)。分块定义的是一次预测覆盖多少控制步，也可以用于自回归、扩散和流匹配。第三条的 Diffusion Policy 对整个连续动作块进行多轮去噪，还可以滚动执行动作 [[17]](#ref-17)。第四条的流匹配学习连续速度场，每次求值更新整块。

![四种动作生成方式及各自的输出表示](images/world-action-heads.png){#fig-world-action-heads .lightbox}

[ACT 原论文附录的图 10](https://arxiv.org/html/2304.13705v1#A0.F10) 将训练专用的 CVAE encoder 与动作生成网络分开。编码器从当前关节状态和示教动作块估计风格变量的后验。生成网络把多相机的 ResNet 特征加上二维位置编码，与关节状态和风格变量送入 Transformer encoder。Decoder 的 $H_a$ 个位置查询同时读取这些条件，线性层将每个位置投影为关节动作。训练同时约束动作重建与后验 KL，推理时令风格变量为先验均值零，CVAE encoder 不再运行。时间集成对相邻调用给同一执行时刻产生的预测加权，与 decoder 一次并行生成整个块是两个过程。

ALOHA 的 ACT 演示可对照两只机械臂的动作。一只手稳定物体，另一只手将电池插入槽内。项目给出的执行率是 50 Hz，动作块长度为 90 步。视频显示的是整段闭环执行，可以观察连续动作块怎样支撑对准与插入。

<video controls playsinline preload="none" aria-label="ACT：ALOHA 双臂电池插槽任务" style="display:block;width:100%;aspect-ratio:16 / 9;background:#101820;margin:1rem 0 .25rem">
  <source src="https://tonyzhaozh.github.io/aloha/resources/slot_battery.mp4" type="video/mp4">
</video>

**ACT 的双臂电池插槽任务** · [ALOHA 项目原页](https://tonyzhaozh.github.io/aloha/) [[16]](#ref-16)


[Diffusion Policy 原论文图 2](https://arxiv.org/html/2303.04137v5#S1.F2)并列展示两种去噪网络。卷积版本用时间一维 U-Net，观测特征通过 FiLM 对卷积块通道做仿射调制。Transformer 版本对动作序列做因果自注意力，并用交叉注意力读取观测特征。两种网络都预测整块动作中的噪声，调度器反复更新 $H_a\times d_a$ 数组。动作维度数记作 $d_a$。视觉特征可以在同一轮采样中复用，去噪网络仍按采样次数重复执行。ACT 的主要在线成本是一次视觉编码和并行解码，而 Diffusion Policy 额外承担多轮去噪。

<video controls playsinline preload="none" aria-label="Diffusion Policy 的 Push-T 任务演示与动作采样" style="display:block;width:100%;aspect-ratio:16 / 9;background:#101820;margin:1rem 0 .25rem">
  <source src="https://diffusion-policy.cs.columbia.edu/videos/highlight_pusht_process.mp4" type="video/mp4">
</video>

**Diffusion Policy 的 Push-T 任务演示与动作采样** · [项目原页](https://diffusion-policy.cs.columbia.edu/) [[17]](#ref-17)

### π₀ 与连续动作生成架构 {#π₀-的动作专家与前缀缓存}

动作专家（Action Expert）解决了一处具体的计算重复。对于同一张桌面图像和同一句指令，采样的十轮里，改变的是待生成的动作。沿 @fig-world-expert 左侧向下读，图像和指令逐层形成条件。虚线把各层的键和值送到右侧，右边的回路更新整块动作矩阵。图中三层代表重复结构，层数与参数量依具体模型而定 [[18]](#ref-18)。

![从多视角观测到动作块，前缀条件在采样过程中保持不变](images/world-expert.png){#fig-world-expert .lightbox width="85%"}

π₀ 使用预训练视觉语言骨干建立任务条件，用专门的动作参数处理连续状态和动作 [[18]](#ref-18)。如 @fig-world-pi 所示，左边的视觉与语言 token 形成前缀，右侧的本体状态通过线性投影，带噪动作则经线性层和时间嵌入 MLP 得到后缀。π₀ 在同一 Transformer 中为两类 token 使用不同权重，并在每层通过自注意力交换信息。论文附录 A-B 把注意力划分为视觉语言、本体状态、带噪动作三块。每块内双向可见，只能跨块读取更早的块。因此视觉语言与本体状态的 KV 可以在本次采样中缓存，只有带噪动作块需要逐次重算。

![π₀ 的 VLM、动作专家、分块注意力和 Euler 采样。依据 Black 等论文图 1、§IV 和附录 A-B、A-D 重绘，时间方向沿 arXiv v4 [[18]](#ref-18)](images/world-pi.png){#fig-world-pi .lightbox}

采用论文的时间方向，令 $A$ 为数据动作块，$\varepsilon$ 为同形状高斯噪声，$\tau\in[0,1]$ 是生成时间。直线路径及速度为

$$
A^\tau=(1-\tau)\varepsilon+\tau A,\qquad
\frac{\mathrm d A^\tau}{\mathrm d\tau}=A-\varepsilon.
$$

训练最小化 $\mathbb E\|v_\theta(A^\tau,\tau,c_t)-(A-\varepsilon)\|_F^2$，使模型学习给定当前噪声动作和观测条件下的速度。推理从 $A^0\sim\mathcal N(0,I)$ 出发，用 $N_{\rm eval}$ 次 Euler 更新从 $\tau=0$ 积分到 $1$。步长 $\Delta=1/N_{\rm eval}$ 时，更新为 $A^{\tau+\Delta}=A^\tau+\Delta v_\theta(A^\tau,\tau,c_t)$。这里的生成时间与控制器每 $20$ ms 消费一条动作的物理时间是两套坐标。

OpenPI 的 JAX 实现使用反向时间变量 $u=1-\tau$。在这套约定里，$u=1$ 是噪声，$u=0$ 是动作，训练速度改为 $\varepsilon-A$，Euler 步长也改成负值。对同一条路径，$\Delta u=-\Delta\tau$ 且 $v_u=-v_\tau$，两次符号变化相抵消。论文与本节架构图沿用 $\tau$，核对代码时需要一起转换时间和速度场。[OpenPI 的训练与采样源码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) [[38]](#ref-38)

π₀ 的折衣任务需要在数次抓取、铺平与翻折之间持续调整。一次 $H_a$ 步的轨迹能保持两个夹爪在短时域内的运动协调，新观测则更新后续动作块。[Physical Intelligence 的 π₀ 移动操作演示](https://www.pi.website/blog/pi0) [[39]](#ref-39) 中可沿多次接触观察这种分工。@fig-pi-aloha 是另一组实验中的 π₀.₅ 实际动作序列。左侧的夹爪抓取位置偏差导致包装袋滑脱，可用来区分同一动作块内部的连贯性与任务最终是否完成。

![π₀.₅ 与 OpenVLA-OFT+ 在两项 ALOHA 双臂任务中的实际失败轨迹。Kim 等，Cosmos Policy 图 5，CC BY 4.0，原图 [[26]](#ref-26)](images/pi05-aloha-figure5.jpg){#fig-pi-aloha .lightbox}

### GR00T 与双系统动作架构

GR00T N1 的两个系统各有一套网络。System 2 用 Eagle-2 编码相机帧与任务文本，System 1 用独立的动作 DiT 生成连续命令 [[19]](#ref-19)。@fig-gr00t-n1 中，左侧 Eagle-2 的 Vision Encoder 和 Text Tokenizer 提供条件。论文配置对 $224\times224$ 图像编码并重排，每帧得到 64 个视觉 embedding。GR00T-N1-2B 从 LLM 第 12 层取得序列特征，视觉条件长度约为 $64n_{\rm img}$ 加文本和模板 token。动作采样对同一份条件反复读取。

![GR00T N1 的 Eagle-2、State/Action Encoder、交替注意力块与 Action Decoder。交叉注意力的 $Q$ 来自动作流，$K,V$ 来自 Eagle-2。NVIDIA，白皮书图 3，CC BY 4.0，原图 [[19]](#ref-19)](images/gr00t-n1-figure3.png){#fig-gr00t-n1 .lightbox}

机器人状态和带噪动作块各经过本体专用 MLP 编码。图右在 DiT 中交替执行两类注意力。Self-Attention 让机器人状态和动作 token 互相读取。Cross-Attention 则由动作侧隐状态提供 Query，Eagle-2 的视觉语言特征提供 Key、Value。采样步通过自适应层归一化调制 DiT，最后由本体专用 Action Decoder 将末尾 $H_a$ 个位置映射回动作速度场，维度与带噪动作块一致。白皮书 §2.1 报告用 4 步采样。VLM 条件可以跨步复用，动作侧的自注意力、交叉注意力及 MLP 每步仍需要计算。

π₀ 和 GR00T N1 都能在一次采样迭代中更新整个动作块。π₀ 让两组权重通过同一层自注意力读取前缀，GR00T N1 则用单独的 DiT 交叉读取 VLM 特征。工程上应分别统计 π₀ 的逐层前缀 KV，以及 N1 统一输出给动作模块的视觉语言特征与各交叉注意力层的 KV 投影。是否预先存储后者取决于部署实现。

@fig-gr00t-gr1 给出了 Fourier GR-1 上的语言条件双臂操作。相机和语言提供任务条件，每个本体的动作头适配自己的关节与夹爪接口。双手配合来自连续动作输出和控制器的闭环消费，也受训练示教和本体适配影响。

![Fourier GR-1 的实际双臂操作。NVIDIA，GR00T N1 白皮书图 8，CC BY 4.0，原图 [[19]](#ref-19)](images/gr00t-n1-gr1-figure8.png){#fig-gr00t-gr1 .lightbox}

### VLA 计算负载与推理时延 {#动作输出很小生成路径很长}

[LLMSys-World](https://github.com/ZOMI-CHEN/LLMSys/blob/main/configs/llmsys-world.yaml) 是全书的计算参考。其配置将多模态观测接到可选的潜状态动力学和 Flow Matching 动作模块。本节的 **LLMSys-Embodied** 沿用观测编码、条件/状态、迭代动作生成和周期执行这条计算路径。在这条路径上，用红杯任务的输入形状和控制时限替换全书模型的规模参数，得到可复算的局部工作负载。

| 层级 | 动力学与动作路径 | 动作接口与规模 |
| --- | --- | --- |
| LLMSys-World，全书参考 | 默认 16 层潜状态预测器，可另选视频动力学。Flow Matching 动作模块 12 层 | 状态维 1024，动作维 32，预测 16 步。使用全书级 Backbones |
| LLMSys-Embodied，本节教学配置 | 复用观测条件、潜状态预测和迭代动作生成的分析接口。异步仿真只分解时延，跟踪试验采用一维状态 | 三路 $224\times224$ 相机，3B VLM、300M 专家，七维动作，$H_a=50$、$K=10$、$f_c=50$ Hz、10 次动作求值 |

表中的相机、参数量、执行频率和时延均为本节教学输入。本节的七维动作接口是任务专用定义，将它映射到更宽的全书动作接口需要明确本体适配与有效维度。本节的 160 ms 预算也只随上述教学工作负载使用。

动作块含 $350$ 个标量，FP32 占 $1400$ B，FP16 占 $700$ B。若假设 3B 和 300M 参数均以 BF16 驻留，仅参数就需 $6.6$ GB（约 $6.15$ GiB），不含视觉侧独立参数、KV、激活和工作区。动作专家每次从 HBM 读取一遍 300M 个 BF16 参数时，权重流量为 $0.6$ GB，10 次合计 $6$ GB。如果进一步把专家矩阵参数近似为 $P_{\rm mat}=300$ M，且每个参数在每个动作位置参与一次乘加，则每次求值的线性层计算约为 $2H_aP_{\rm mat}=30$ GFLOPs。10 次合计约 $300$ GFLOPs，未计注意力打分、归一化、动作编码和输出等开销。对应 8 ms 的单次预算，只有权重就要求约 $75$ GB/s 的有效读带宽，只有线性层就要求约 $3.75$ TFLOPs/s 的有效计算速率。两项都是按假设反推的需求，实际 HBM 流量和耗时还受 KV 读取、缓存复用、量化与算子实现影响。对于每层 $n_{\rm kv}$ 个 KV 头、每头 $d_h$ 维、前缀长度 $N_p$、$L_p$ 层及每元素 $b$ 字节，单样本前缀 KV 容量为 $2L_p N_p n_{\rm kv}d_h b$。计算可复用不代表这些 KV 在后续求值中无需读取。

进一步假设动作侧有 12 层，每层读取 4 个 KV 头，头维 128，前缀含 1024 个位置。按 BF16 计算，键和值合计 $25\,165\,824$ B，即 24 MiB。把这部分也计入一次求值，若权重和前缀都从 HBM 完整读一次，有效带宽 $B_{\rm eff}$ 与可用时间 $T_e$ 必须满足

$$
B_{\rm eff} T_e \ge bP_{\rm mat}+2b L_pN_p n_{\rm kv}d_h.
$$

下方实验用十进制 MB 和 GB/s。默认 8 ms 内按 80 GB/s 能读 640 MB，扣除权重和前缀只余 14.83 MB。把 KV 头从 4 个增加到 8 个，余量变为 $-10.33$ MB。保持头数，仅把动作步数加倍，在权重与 KV 充分复用的假设下，这两类读取量不变，线性层工作量却翻倍。对比这两次改动，就能区分压缩缓存与缩短动作块各自节省的资源。这里的有效带宽是输入假设，尚未扣除其他算子竞争和激活访存。

<iframe src="images/structure.html#cache" title="前缀与带宽实验" width="100%" height="690" loading="lazy" style="border:0"></iframe>

[单独打开前缀与带宽实验](images/structure.html#cache)

在前缀只算一次、四类工作串行的假设下，把一轮推理分成视觉编码、VLM 骨干、动作专家、通信与调度四段。以毫秒计，参考时延为

$$
T_{\mathrm{policy}}=T_{\mathrm{vision}}+T_{\mathrm{VLM}}+
N_{\mathrm{eval}}T_{\mathrm{expert}}+T_{\mathrm{IO}}
=25+45+10\times8+10=160\,\mathrm{ms}.
$$

新相机帧通常需要重建条件，因此复用范围是一次采样内部。自回归生成瓶颈由动作 token 的依赖链决定，流匹配由求值次数决定，连续回归把两者缩短为一次动作头计算。它们的表达能力、输出质量和实际延迟仍需在相同的观测、机器人和任务上比较。π₀ 论文附录 A-D 表 I 给出了一个独立的实测口径。在 RTX 4090 上，图像编码为 14 ms、观测前向为 32 ms、10 次动作前向共 27 ms，论文报告的板上推理合计为 73 ms。这个案例展示如何用分段测量拆分路径，不能直接代入本节的教学模型。

不同路线也在改变训练信号。π₀.₅ 与 π*₀.₆ 的系列工作 [[20]](#ref-20) 分别关注开放环境泛化，以及用 RECAP 从成功、失败和人工纠正等经验改善策略。π₀.₇ [[21]](#ref-21) 进一步研究可引导技能组合。MEM [[22]](#ref-22) 用短期视觉历史与长期语言记忆保存离开视野的对象和已完成的操作阶段。GR00T N 系列和 Gemini Robotics 分别给出跨本体机器人基础模型与视觉语言能力进入控制的实例 [[23]](#ref-23) [[24]](#ref-24)。跨本体时视觉语义可以共享，动作空间、时间步和末端执行器仍需由数据或适配层对齐。

## 世界动作模型（WAM）

预测画面、比较候选和直接出动作可以发生在不同的时间点。把三种工作都放进一个模型时，需要先说明是哪两个变量产生了依赖，以及部署时是否还要生成未来状态。

### 世界动作联合建模 {#统一动作策略与前向逆向动力学}

抓取时，画面里夹爪上升可能意味着杯子被提起，也可能意味着夹爪空手返回。如果训练数据同时记录动作和后续画面，就可以询问模型在同一个动作下分别给这两种结果多大的概率。@fig-world-convergence 中的两条支路共享多模态输入，在紫色框处把动作与后果联系起来。图中的汇合表示可以联合建模，单独训练的 VLA 也能直接接入控制器。

![从多模态表征到世界预测与动作生成的融合](images/world-convergence.png){#fig-world-convergence .lightbox width="80%"}

@fig-world-objectives 的三行差别在于条件和输出。VLA 学习 $p_\theta(A_t\mid c_t)$。世界模型给定当前状态和动作，学习 $p_\theta(Z_{\rm future}\mid z_t,A_t)$。WAM 学习或隐式表示 $p_\theta(A_t,Z_{\rm future}\mid c_t)$。联合分布提供两种完全等价的概率分解：

$$
\begin{aligned}
p(A,Z\mid c)&=p(Z\mid c)\,p(A\mid Z,c),\\
            &=p(A\mid c)\,p(Z\mid A,c).
\end{aligned}
$$

第一式可用目标条件预测与逆动力学实现，第二式可用策略提议和正向模型实现。逆动力学 $p(a_t\mid z_t,z_{t+1})$ 可能多解。将杯子从桌面移到托盘有很多轨迹，中间的碰撞、夹持稳定性以及机器人关节极限都可能排除某些解。两个条件分布的写法说明变量如何关联，具体训练目标和实际生成顺序要从网络和代码确认。

![VLA、世界模型与 WAM 的建模条件和输出](images/world-objectives.png){#fig-world-objectives .lightbox}

@fig-world-fusion 的 A 路径先预测一个满足目标的未来，再结合当前状态推断去往该未来的动作。B 路径抽取多个候选，分别预测并评分，是显式规划，世界模型和策略可独立训练。C 路径让世界 token 和动作 token 在共享骨干或耦合分支中交互。分析 C 路径时要沿注意力掩码追踪真实条件，区分训练可见的未来目标、线上可见的历史观测和线上正在生成的未来。

![目标条件未来与逆动力学、候选搜索、世界动作联合生成](images/world-fusion.png){#fig-world-fusion .lightbox}

单凭训练目标无法判断推理负载。下表按世界预测在训练和部署中的位置区分四类机制。它们可以共享预训练的数据和表示，实际部署的计算图各不相同。

| 机制 | 训练时的世界预测 | 部署时执行的工作 |
| --- | --- | --- |
| 世界预测辅助监督 | 用未来表征监督策略的共享骨干 | 可以移除预测头，保留产生动作条件的骨干 |
| 世界模型在线规划 | 学习动作条件动力学与价值 | 为多个候选动作计算未来、评分并选优 |
| 世界与动作联合生成 | 在共享生成器中学习两个目标 | 稀疏掩码或不同采样节奏可减少开销，世界 token 仍参与联合步骤 |
| 世界模型辅助蒸馏 | 使用世界模型、搜索或教师策略生成监督 | 学生策略直接输出动作，教师留在训练流程 |

### 视频世界模型与动作联合生成 {#视频与潜空间骨干怎样参与动作生成}

从哪里取得初始权重，会改变机器人数据需要教给网络的内容。@fig-world-pretraining 左边从图文对齐出发，机器人轨迹补足“拿起”对应的运动。右边从视频变化出发，带动作的轨迹把画面运动和可控命令对齐。互联网视频里的人手可以挡住杯柄，机器人对应的夹爪却未必能从同一角度接近。两条路线都需要本体信息。底部虚线表示两类先验可以结合，效果还需在相同任务和数据预算下检验。

![图文与视频预训练向机器人控制迁移的两条路线](images/world-pretraining.png){#fig-world-pretraining .lightbox}

这条路线把视频预训练中的动力学先验带入动作生成。DreamZero 和 GR00T 2 将视频与动作分别投影成 token，并在同一生成器内交互。Cosmos Policy 则把动作和价值插入原有视频 latent 的槽位，通过改动条件和噪声掩码来切换任务。

**DreamZero 的块因果联合生成。** DreamZero [[25]](#ref-25) 从预训练的视频扩散模型出发。@fig-dreamzero-paper 左侧，VAE 编码视频，动作编码器将连续动作映射到 Transformer 的表征空间，状态与语言提供条件。训练用真实过去帧作为干净上下文，同时对当前目标块的未来视觉 latent 与连续动作加噪。Video–Action DiT 在同一块内用双向注意力耦合两类 token，跨块保持因果依赖。联合流匹配约束两个输出速度场，视频和动作分别通过对应输出投影恢复形状。

![DreamZero 的块因果 Video–Action DiT、联合流匹配与真实观测回写。输出为预测视频 latent 与连续动作块。Ye 等，论文图 4，CC BY 4.0，原图 [[25]](#ref-25)](images/dreamzero-figure4.png){#fig-dreamzero-paper .lightbox}

图右展示在线推理。当前块的动作生成后立即交给控制端，下一轮将执行期间采到的真实帧编码后写入历史 KV。这样后续预测可以重新从实际环境出发。若部署只执行动作，可以把像素解码移出关键路径，DiT 中参与当前块联合去噪的世界 token 仍需要计算。论文的实时优化同时涉及因果缓存、闭环调度和 DreamZero-Flash 的采样加速。[DreamZero 官方评测视频库](https://dreamzero0.github.io/evals_gallery/) [[40]](#ref-40) 包含不同场景下的实际执行。

**Cosmos Policy 的 latent 槽位复用。** Cosmos Policy [[26]](#ref-26) 从 Cosmos-Predict2-2B 后训练，沿用视频扩散骨干。@fig-cosmos-policy 左侧是条件当前状态，右侧为目标序列。图中的红框显示了 latent 注入点。相机画面由原 Video VAE 编码，本体状态、连续动作块和回报则通过填充、重复和 reshape 写入占位 latent 帧。训练在视频 latent 空间去噪，再从动作槽位取回 $H_a\times d_a$ 数组。这里的动作不是 LLM 词表中的离散符号，也没有一套像 N1 那样独立迭代的动作 DiT。

![Cosmos Policy 的条件帧、动作与本体槽位、未来图像和价值槽位。Kim 等，论文图 8，CC BY 4.0，原图 [[26]](#ref-26)](images/cosmos-policy-figure8.jpg){#fig-cosmos-policy .lightbox}

用 $s,s',A,V$ 分别记当前状态、未来状态、动作块与回报槽位。策略训练从 $s$ 同时预测 $(A,s',V)$。世界模型固定 $(s,A)$，预测 $(s',V)$。价值训练再固定 $s'$，只把价值当作生成目标。改变槽位的可见和加噪方式，即可复用同一骨干。直接策略评测采用并行采样，执行时只消费动作，其他槽位仍参与生成。在线规划逐级生成动作、未来和价值，并用多次预测筛选候选。DreamZero 把时间依赖编码进块因果注意力，Cosmos Policy 用同一视频序列的潜帧位置和条件掩码区分训练任务及在线路径。

<video controls playsinline preload="none" aria-label="Cosmos Policy 在 ALOHA 上双臂协作，将糖果放入袋中" style="display:block;width:100%;aspect-ratio:16 / 9;background:#101820;margin:1rem 0 .25rem">
  <source src="https://research.nvidia.com/labs/cosmos-lab/cosmos-policy/assets/cosmos_policy_aloha_put_candy_in_bag.mp4" type="video/mp4">
</video>

**Cosmos Policy 在 ALOHA 上双臂协作，将糖果放入袋中** · [项目原页](https://research.nvidia.com/labs/cosmos-lab/cosmos-policy/) [[26]](#ref-26)

在 NVIDIA 的技术体系里，可以按数据流读 @fig-world-nvidia。上层的 Predict 可生成未来片段，Transfer 可改变条件画面的外观，Reason 用于物理场景推理。中间的两支分别关注直接生成动作与联合建模，底部的 Isaac Lab 可以为训练和评估提供交互环境 [[5]](#ref-5) [[35]](#ref-35)。这里的连线表示能力可以配合使用。要确定某个模型继承了哪些权重，还得回到具体架构和训练配方。

![Cosmos、机器人策略、仿真与真机部署的关系](images/world-nvidia.png){#fig-world-nvidia .lightbox width="85%"}

**GR00T 2 的共享视频动作 Transformer。** GR00T 2 从 Cosmos-Predict2.5-2B 视频扩散 Transformer 初始化 [[27]](#ref-27) [[28]](#ref-28)。[白皮书图 1 与 §2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=4)展示了三路输入与视频、动作两路输出。联合步骤在历史视频条件下同时更新未来视觉 latent 和动作。机器人侧最多提供四路 $224\times320$ 视角，历史约 0.8 s、采样率 5 fps。冻结的 Wan 2.1 Video VAE 对各相机分别在时间压缩 4 倍、空间两轴各压缩 8 倍。潜帧再切 patch，按报告每个潜帧、每个视角对应 280 个视觉 token，并用视角 embedding 区分来源。语言由冻结的 Cosmos-Reason1 编码，作为交叉注意力条件。


本体状态和动作块通过各自的本体专用 MLP 进入共享序列。视频 token 能跨时间和视角交互，动作 token 可以读取当前采样轮正在生成的未来视觉 token。训练分别对视频 latent 与动作施加流匹配损失。视频输出投影返回未来 latent，本体专用动作解码器输出机器人接口需要的 $H_a\times d_a$ 数组。部署可以对两类 token 使用不同采样节奏。白皮书报告典型配置为视频 1–2 步、动作 2–4 步，纯动作步可复用最近视频步的 KV，语言条件在指令未变时也可复用。Turbo 使用空间压缩倍率更高的 Wan 2.2 VAE。压缩从每轴 8 倍提高到 16 倍使潜网格面积降为四分之一，动作时域保持不变。

GR00T N1 与 GR00T 2 的接口差异可以沿注意力路径逐项核对。N1 的 Eagle-2 特征是固定的交叉注意力条件，动作 DiT 只迭代状态与动作流。GR00T 2 通过交叉注意力读取外部语言特征，视觉序列分为历史条件和参与生成的未来 token，动作网络可读到后者。比较延迟需要统计 N1 的条件 KV 读取，以及 GR00T 2 的视频编码、视频动作联合步骤和纯动作步骤。两代都使用本体专用输入或输出适配，但它们的动作采样关键路径不同。

Cosmos 3 [[29]](#ref-29) 又提供了不同的共享方式。其 Mixture of Transformers 把理解分支的自回归计算与连续模态的扩散生成接到统一接口。@fig-cosmos3-paper 右侧三栏分别是联合结果、正向动力学和逆向动力学。沿模态图标读条件和生成目标，可以区分联合生成的未来图像与动作、带已知动作的未来图像和由视觉状态反推动作。也可以看到同一个模型家族如何在数据生成、预测和控制中承担不同任务。

![Cosmos 3 的多模态条件与输出。NVIDIA，技术报告图 1，CC BY 4.0，原图及原图注 [[29]](#ref-29)](images/cosmos3-figure1-reference.jpg){#fig-cosmos3-paper .lightbox}

@fig-cosmos3-mot 展开了内部网络。左侧的自回归 token 与连续扩散 token 共享同一个注意力算子，但各自使用独立的归一化层和 MLP。右侧掩码给出实际的信息流。自回归位置只能读取自回归子序列中截至自身的位置，扩散位置可以读取自回归条件和扩散子序列。语言条件可以先生成，后续扩散迭代继续读取已建立的条件。

![Cosmos 3 的 Mixture-of-Transformers、共享自注意力与分块掩码。NVIDIA，技术报告图 5，CC BY 4.0，原图的 PNG 导出 [[29]](#ref-29)](images/cosmos3-figure5.png){#fig-cosmos3-mot .lightbox}

WorldVLA [[30]](#ref-30) 用自回归模型学习世界和动作预测，LingBot-VA [[31]](#ref-31) 进一步考察因果视频与动作的交错生成。它们与上述模型的区别可以通过 token 类型和前后块的可见关系来理解。

### 潜空间世界动作模型

JEPA-WAM [[32]](#ref-32) 把未来监督加在视觉特征上。@fig-jepa-wam 的左支用冻结的 V-JEPA 2.1 处理每个相机的当前和未来图像，得到保留稠密 patch 对应关系的联合目标 $Y_{t,t+\delta}$。共享 Qwen2.5-0.5B predictor 从当前多视角特征、任务文字和动作占位 token 计算隐状态。在视觉位置上，预测头把隐状态投影回 $N_{\rm vis}\times d_J$，其中 $d_J$ 是目标表征宽度，用逐 patch 的余弦距离训练。这样同时约束哪些区域发生变化、哪些区域保持稳定。

![JEPA-WAM 的共享预测器、联合转移监督与动作专家。Lin 等，论文图 3，CC BY 4.0，原图 [[32]](#ref-32)](images/jepa-wam-figure3.png){#fig-jepa-wam .lightbox}

图右在动作占位位置抽取条件 $C_t$。带噪动作、本体状态和动作专家自身的 future tokens 进入 DiT，使用交叉注意力读取 $C_t$，并通过流匹配生成动作块。两项损失共同更新共享预测器。上线时移除未来目标编码和显式表征预测头，共享预测器和动作专家仍运行。这与 GR00T 2 在线去噪未来视频的成本结构不同，也与 V-JEPA 2-AC 对候选轨迹逐条预测并评分的用途不同。消融时应分别测共享预测器里的隐状态、显式未来头，以及动作专家采样路径。

把世界预测作为训练监督也能与策略蒸馏结合。规划器可以离线搜索高回报轨迹，再训练直接输出动作的学生。部署预算由学生的观测和动作路径决定。教师的世界模型影响训练质量、轨迹分布和覆盖范围，推理工况应单独说明是否还会回退到在线搜索。

### 联合生成与计算开销 {#联合生成如何改变在线预算}

若一次生成需要 $N_{\rm eval}$ 轮，前缀缓存已就绪，动作 token 数为 $N_a$，世界 token 数为 $N_v$，在全连接块内注意力的教学近似中，每轮的注意力查询配对从 $N_a^2$ 增至 $(N_a+N_v)^2$。增量 $2N_aN_v+N_v^2$ 分别来自跨模态交互与世界 token 之间的交互。若采用独立 MLP、局部注意力或块稀疏掩码，应按实际可见边计数。给定 $N_a=50$，$N_v=200$ 时这部分配对量是纯动作的 $25$ 倍，$N_v=50$ 时是 $4$ 倍。该比值只刻画块内配对，无法直接换算端到端时延。前缀读取、专家权重、线性层、采样轮数和历史缓存也要计入。

如果前 $J$ 轮联合生成，剩余轮次只保留动作，而且这些轮次不再读世界键，那么每头每层累计的配对数是

$$
C=N_{\rm eval}N_a^2+J(2N_aN_v+N_v^2).
$$

对 10 轮采样，把联合轮数从 10 减到 2，下方实验中的总数就从 625,000 降至 145,000。若后八轮仍以动作查询读取缓存的世界键，还应加上 $8\times50\times200=80\,000$ 次配对。可见冻结世界分支、缓存世界分支和断开跨模态读取是三种不同的操作。

<iframe src="images/structure.html#joint" title="联合生成配对实验" width="100%" height="690" loading="lazy" style="border:0"></iframe>

[单独打开联合生成配对实验](images/structure.html#joint)

上述配对数只解释局部计算差异，比较任务质量还需要统一评测协议。@fig-world-libero 根据 Cosmos Policy 表 1 重绘 [[26]](#ref-26)。Cosmos Policy 使用直接策略，在 Spatial、Object、Goal 和 Long 四个套件上分别为 98.1%、100.0%、98.2% 和 97.6%，总平均 98.5%。每个套件包含 10 项任务，Cosmos Policy 每任务 50 个试验、3 个随机种子，共 6000 次试验。各基线使用论文汇总的数据，图中没有控制跨模型的预训练来源和规模。

![LIBERO 四套件的平均任务成功率。根据 Kim 等 Cosmos Policy 表 1 绘制，取有完整平均值的策略 [[26]](#ref-26)](images/world-libero.png){#fig-world-libero .lightbox}

在同一工作的 LIBERO 表 4 中，消融控制梯度更新次数，移除辅助预测损失使平均成功率下降 1.5 个百分点，从随机初始化训练使其下降 3.9 个百分点。附录 A.4.2 的单 H100 墙钟时延报告，直接模式 5 次去噪约 0.61 s，ALOHA 10 次去噪约 0.95 s。该结果体现同一骨干中增加采样轮次的代价。ALOHA 的 best-of-8 规划还要展开未来样本和价值样本，即使并行使用 8 张 H100，论文也报告约 4.9 s 的单次搜索。

@fig-cosmos-forecast 给出同一动作候选下的预测差异。上排是直接策略检查点的预测，下排是从策略 rollout 数据后训练后的预测。以袋口和糖果的位置为参照，可以观察模型是否保留了决定任务结果的接触与相对位置。图展示预测的质性差异。论文的 ALOHA 规划评测另限定了两项更难的双臂任务和困难初始状态，不能用直接策略的 LIBERO 平均值推断这组真机收益。

![ALOHA 双臂任务的世界模型预测，直接策略检查点与 rollout 后训练检查点。Kim 等，Cosmos Policy 图 6，CC BY 4.0，原图 [[26]](#ref-26)](images/cosmos-policy-figure6.jpg){#fig-cosmos-forecast .lightbox}

联合建模的评估要拆开三项。其一，同一机器人与训练数据上，加入未来预测后任务成功率是否提高。其二，同一动作执行后，预测和真实观测在接触、位姿与任务结果上是否一致。其三，保持训练监督不变，只关闭可选的在线预测分支或使用蒸馏策略，收益还有多少。对机器人部署来说，预测视频漂亮、动作执行得快、遭遇分布外扰动后仍能纠偏，是不同指标。

## 具身智能的学习与闭环执行

一个能够生成动作的模型还需要学习现实中的动作后果，并在观测、推理和执行节拍不同的情况下持续交付有效命令。要判断端到端是否可用，需把训练数据的支持范围和运行中的控制约束放在一起。

### 具身数据与跨本体学习 {#示教经验与跨本体迁移}

@fig-world-data 顶部由宽到窄地接入图文、视频、人类示教、机器人轨迹、仿真和真实交互。图文提供对象和语言语义，普通视频提供可见动态，人类示教提供操作顺序，机器人遥操作轨迹提供状态与动作的时间对齐。Open X-Embodiment 汇集不同机器人的轨迹，DROID 提供真实场景下的大规模分布式采集 [[33]](#ref-33) [[34]](#ref-34)。不同记录的相机外参、执行频率、动作坐标系和夹爪量纲要在训练前对齐，并分别记录下发命令与实际执行结果。

![从多源数据到预训练、机器人后训练、真实交互与部署反馈](images/world-data.png){#fig-world-data .lightbox}

@fig-droid-platform 展示 DROID 采集实际轨迹的硬件。观察机械臂、手腕相机、两个外部视角和操作者输入设备的位置。遥操作产生控制指令，本体反馈与多视角图像按时间对齐并记录，使同一执行片段可用于模仿学习或动作条件预测。外部视角可以在同一硬件方案内移动，多场景采集仍要保存标定关系。

![DROID 标准采集平台的相机、Franka 机械臂、夹爪与遥操作设备。Khazatsky 等，DROID v2 Figure 0，CC BY 4.0，原图 [[34]](#ref-34)](images/droid-robot-platform.png){#fig-droid-platform .lightbox}

行为克隆最小化示教动作负对数似然。若示教从未覆盖杯子被推偏后的状态，策略运行到那里便缺少纠正数据。真实交互可增加人类纠正和失败轨迹，强化学习用回报区分同一状态下的行为。仿真允许反复采集稀有接触条件。Isaac Lab [[35]](#ref-35) 提供仿真训练与策略评估所需的环境和数据接口。Domain Randomization [[36]](#ref-36) 对外观、相机、摩擦或执行延迟等因素取样，训练时让策略覆盖一族环境。Sim-to-Real 还依赖标定与真实反馈来修正分布。在红杯任务中，应分别记录目标定位、稳定抓取、托盘放置和扰动恢复，以发现迁移主要在哪一步失效。

### 实时动作分块与异步执行 {#动作块控制节拍和异步缓冲}

把推理和执行画在一条时间轴上，最容易看到机器人何时会等模型。@fig-world-threads 上排每执行五步就出现一次等待，下排把生成任务提前到旧块尚未用完的时候。两处虚线标出新块交接的位置。这里的编号只说明先后顺序，实际要提前多少步取决于推理耗时。

![同步等待与双线程动作分块，绿色方格为控制步](images/world-threads.png){#fig-world-threads .lightbox}

同步执行等动作块算完后才下发，块间出现等待。@fig-world-timing 使用教学时延标出两条线程的共同时间轴。同步图在前 160 ms 没有新动作可用，异步图则在同一时段执行已有动作。新块在 160 ms 就绪，示例在 200 ms 的提交边界换块。动作生成使用的观测已经有一定年龄，拼接时还必须对齐每条命令的时间戳。Real-Time Chunking（RTC）把这段重叠显式纳入流采样，用已承诺动作作为条件约束新块，并对尚有调整余地的重叠区采用软掩码 [[37]](#ref-37)。

![同步和异步动作分块时序，编号表示控制步](images/world-timing.png){#fig-world-timing .lightbox}

定义 $\Delta t=1/f_c$。一次生成覆盖 $H_a/f_c$ 秒，理想的策略请求间隔为 $K/f_c$ 秒，前提是每推进 $K$ 个控制步请求一次，且系统具备可重叠的执行缓冲。默认 $H_a=50$、$K=10$、$f_c=50$ Hz，控制每 $20$ ms 更新，预测覆盖 $1$ s，策略每 $200$ ms 请求一次。若完成时延 $T_{\rm policy}=160$ ms，理想供给余量 $K/f_c-T_{\rm policy}=40$ ms。保持 $K=10$ 和该推理时延，零余量所对应的控制频率是 $10/0.16=62.5$ Hz。按控制步估计，生成期间已有 $\lceil T_{\rm policy}/\Delta t\rceil=8$ 步可能经过。若新块以请求时刻为起点，实际提交时要按时间戳跳过过时槽位。以图中的提交边界为例，前 8 步在推理中经过，到 200 ms 提交时已经经过 10 步。

@fig-rtc-paper 给出论文的分块执行方式。在新推理开始到就绪之间，旧块覆盖已承诺的动作。下一块可对未来尚未提交的动作进行重绘。已提交部分保证时间戳衔接，软掩码则让后面的部分随新画面改变。

![延迟、执行时域和动作块拼接。Black、Galliker 与 Levine，论文图 3，CC BY 4.0，原图 [[37]](#ref-37)](images/rtc-figure3.png){#fig-rtc-paper .lightbox}

如果部署要求含采集、排队和提交在内的时延 $T_{\rm req}$，并留出裕量 $J$，则可用 $T_{\rm req}+J\le K/f_c$ 做供给预算。需要连续执行时还要保证旧缓冲的有效覆盖，并限制观测年龄及衔接处的位姿、速度和执行风险。把 $f_c$ 从 $50$ Hz 提到 $100$ Hz 而保持 $K=10$，预算降至 $100$ ms。把 $K$ 增至 16 可将供给预算提高至 $160$ ms，此时预算恰好用完。执行长度增加也意味着两次策略更新之间执行更多未被更新观测修正的动作。

还有一个容易漏掉的约束。若新块从请求时刻开始编号，第 $K$ 步才切换，切换时只能使用索引 $K,\ldots,H_a-1$。为了再执行完整的 $K$ 步，必须有 $H_a-K\ge K$。例如把预测长度从 50 改为 16，保持 $K=10$，即便推理提前 40 ms 结束，交接时也只剩 6 步可用。若模型直接预测从未来交接时刻开始的动作，就应改用未来起点计算覆盖范围，并估计交接前的状态。这一约束取决于时间戳约定。

### 闭环控制与性能仿真 {#可复现的时延规划和闭环仿真}

[下方实验]{#fig-world-sweep}的第一张曲线图固定要覆盖的控制步数，展示有效控制频率变化怎样移动供给临界线。第二张图用相同提议数比较不同世界预测时域。第三张图用一维位置任务单独检验闭环反馈。模型预测杯子一直在 $x=1$，真实目标在第 23 个控制步被移至 $x=1.35$，每一步最多移动 $0.07$。开环策略只在起点规划。滚动策略每 $K$ 步获取目标位置并立即重算动作，单独忽略推理用时。若 $K=10$，下一次看到移动是第 30 步。若 $K=5$，则是第 25 步。三条曲线共用同一真实目标扰动。这个算例保留位置、速度上限和观测节拍，研究反馈延迟，不模拟碰撞、摩擦或三维接触。

交互页还可以切换动作回归、流式动作专家和联合世界动作头。结构卡与读数一起更新。联合分支采用与上一节相同的块内配对模型，在线时延只加明确标出的教学假设，避免把配对倍率换算为硬件测速。修改 $M,H_w$ 检查规划调用次数，修改 $H_a,K,f_c$ 检查控制与策略的两个节拍，并用误差曲线观测频率与扰动恢复的关系。

<iframe id="world-lab" src="images/world-lab.html" title="具身策略与闭环控制仿真" width="100%" height="860" loading="lazy" style="border:0"></iframe>
<script>
window.addEventListener("message", (event) => {
  const lab = document.getElementById("world-lab");
  if (event.source === lab.contentWindow && event.data?.type === "world-lab-height") {
    lab.height = Math.ceil(event.data.height + 4);
  }
});
</script>

[单独打开闭环仿真](images/world-lab.html)

用下面的代码检查默认流匹配路径。策略调用和候选搜索分开计数。若搜索也在交接前串行完成，就要把它的时间加到策略时延上。

~~~javascript
const controlHz = 50, executeSteps = 10, horizon = 50;
const expertEvals = 10, expertMs = 8;
const candidates = 16, worldHorizon = 16;
const periodMs = 1000 / controlHz;
const policyMs = 25 + 45 + expertEvals * expertMs + 10;
const budgetMs = executeSteps * periodMs;
const passedSteps = Math.ceil(policyMs / periodMs);
const rolloutTransitions = candidates * worldHorizon;
const ready = policyMs <= budgetMs && horizon >= 2 * executeSteps;
console.log({policyMs, budgetMs, passedSteps, rolloutTransitions, ready});
~~~

默认读数是 $160$ ms、$200$ ms 和 $8$ 步，$M=16$、$H_w=16$ 时为 $256$ 次转移。部署实现还要测持续运行的时延分位数和超时率，使用相机采集、推理开始、动作就绪与动作实际执行的时间戳区分推理延迟和反馈陈旧。遇到漏期时，控制器应依据动作有效期及本体状态决定能否继续消费旧块，或切换到已实现的保持、减速和恢复逻辑。

### 多时间尺度计算架构 {#不同时间尺度上的系统分工}

@fig-world-timescales 自上而下是任务解释、预测规划、连续动作生成、底层执行与安全控制。高层可在任务切换或失败时触发，预测规划可在接触与环境突变时重算，连续动作生成负责补充缓冲，底层控制按设备规定的周期运行。观察到杯子从夹爪滑出时，安全控制先处理当前可执行命令，策略更新短期动作，必要时再由任务层恢复到重新抓取。世界模型的在线计算可以按任务风险与变化频率调度，也可以留在训练时为策略提供监督或想象轨迹。


![多时间尺度的具身系统，虚线表示执行反馈](images/world-timescales.png){#fig-world-timescales .lightbox}

GR00T 2 Turbo 在 Unitree G1 的部署把这些接口落在三个时间尺度。任务规划器可选，负责选择当前任务。Turbo 根据相机和本体状态约每秒发出一次 1.6 s 的动作块，动作空间由 50 Hz 的 SONIC 潜运动命令和夹爪宽度组成。设备每 20 ms 将相应运动 token 与当前本体状态送入 SONIC，生成关节目标，夹爪宽度走独立接口。白皮书 §4.6.1 报告，在使用编译和推理优化的板载 Jetson Thor 上，策略的预测中位时延为 124 ms。在线服务与控制器的总预算还需计输入和执行端时延。官方演示中，G1 先保持站立完成双臂舀取，再移动并递送容器，可以据此区分任务切换、动作块预测与全身控制。[NVIDIA 的 GR00T 2 实际部署](https://research.nvidia.com/labs/gear/gr00t-2/#whole-body) [[27]](#ref-27) [[28]](#ref-28)

<video controls playsinline preload="none" width="860" style="display:block; width:100%; aspect-ratio:16 / 9; margin:1rem auto" aria-label="NVIDIA 官方演示：GR00T 2 Turbo 驱动 Unitree G1 舀取与递送">
  <source src="https://research.nvidia.com/labs/gear/gr00t-2/assets/video/g1_popcorn_delivery.mp4" type="video/mp4">
  <a href="https://research.nvidia.com/labs/gear/gr00t-2/#whole-body">观看官方部署演示</a>
</video>

## 总结与思考

机械臂能持续完成红杯任务，取决于它是否能从不完整观测中保留影响动作成败的状态，是否能估计动作后果，以及动作何时能依据新观测改写。RSSM 将观测校正和想象展开接在一起，VLA 直接生成控制命令，WAM 让预测与动作共享训练或推理信息。对 50 Hz 的教学机械臂，160 ms 的推理可以在 200 ms 的理想异步窗口内供给动作，但 40 ms 余量还要容纳系统抖动，而且已执行的动作无法撤回。选架构时，应同时看扰动下的任务结果、预测针对控制是否充分，以及从观测到执行的完整时延。

回到杯子即将离开桌面的那一刻。若需要先完成两轮候选搜索再生成动作，按前面固定批耗时的例子，$64+160=224$ ms，已经超过 200 ms 的窗口。把候选减到 8 条，搜索用时降到 32 ms，合计 192 ms。省出的时间能否换来更可靠的抓取，要在同一组遮挡、滑移和目标扰动下，同时统计漏期率与抓取成功率。若失败集中在触觉信号缺失的样本上，增加候选很可能只会反复评估同一个错误的初态。

## 参考与引用

1. []{#ref-1}**原始论文** Ha 与 Schmidhuber，[World Models](<https://arxiv.org/abs/1803.10122>)，2018
2. []{#ref-2}**研究文章** LeCun，[A Path Towards Autonomous Machine Intelligence](<https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf>)，2022，v0.9.2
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
