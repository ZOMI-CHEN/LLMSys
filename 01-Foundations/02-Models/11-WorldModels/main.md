<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.11 世界模型与具身智能

机械臂收到指令：“把红色杯子放进托盘。”相机能看到杯子和托盘，手腕相机却会在接近时被夹爪挡住。杯子可能被推偏，也可能在提起时滑落。系统既要选对目标，也要在观测不完备、动作结果不确定的情况下持续修正。一次预测够不够，要看它保留了哪些状态、预测了多远，以及动作执行期间还能多快拿到新观测。

[扩散与生成架构](../08-Diffusion/section.html)提供了生成连续信号的方法，[多模态大模型](../09-Multimodal/section.html)解释了图像与语言如何进入同一计算流程，[预测式学习](../10-Predictive/section.html)把预测目标移到表征空间。本节沿 @fig-world-roadmap 从多模态表征出发。左侧用状态和动作回答“接下来会发生什么”，右侧用观测与指令回答“现在做什么”，下方的世界动作模型把两种训练信号或推理路径接起来。最底层仍要回到真实环境，重新观测预测与执行的偏差。

![从基础模型到具身闭环的技术路线](images/world-roadmap.png){#fig-world-roadmap width="90%"}

## 世界模型与具身智能概述

同一个“世界模型”，在机器人规划、视频生成和三维内容制作中承担的工作不同。区分这些用法，最直接的办法是看模型接收什么、交付什么，以及下游据此做哪一步决策。

### 世界状态、动态和行动

Ha 与 Schmidhuber 用视觉压缩和循环动力学学习环境，让控制器在模型生成的环境中学习或接受检验 [[1]](#ref-1)。LeCun 的预测式认知架构强调从观测学习抽象表征，再用层次化预测支持规划 [[2]](#ref-2)。World Labs 从能力出发讨论环境的呈现、模拟与规划 [[3]](#ref-3)。这几种看法可以用同一张接口图区分。如 @fig-world-functions 所示，左支的渲染器给定状态即可生成某一视角的观测，中间的模拟器需要动作才能比较两个未来，右支的规划器还需要任务目标来选择行动。

![渲染、模拟与规划的输入输出，按 World Labs 的功能视角组织](images/world-functions.png){#fig-world-functions}

广义上，世界模型可以支撑对环境结构、动态或交互的建模。下文计算动作后果时使用狭义定义，即从当前状态和动作预测后继状态。语言模型（LLM）生成语言序列，视觉语言模型（VLM）把图像和语言接入理解或生成过程，视觉语言动作模型（VLA）输出能够映射到机器人控制接口的动作。世界动作模型（WAM）把世界状态的演化和动作生成纳入同一个学习或生成接口。具身系统还需要状态估计、执行器、控制反馈和安全约束。

DeepMind 的 Genie 用可控视频生成构造交互环境 [[4]](#ref-4)。NVIDIA 的 Cosmos 把世界预测、条件生成与物理推理组织为面向 Physical AI 的模型和数据工具 [[5]](#ref-5)。交互环境的画面响应、操纵所需的接触动力学、机器人的控制命令可以由不同模块分别承担。

### 从摄像头观测估计任务状态

若机械臂能直接获得决定下一步演化的完整状态 $s_t$，可以用马尔可夫决策过程（MDP）描述 $p(s_{t+1}\mid s_t,a_t)$。真机通常只获得观测 $o_t$，例如多视角图像与力传感器数据，以及单独记作 $q_t$ 的本体感知信息。两种物理状态可能产生同一帧图像：夹爪外观相同，杯子却可能已经滑动。在部分可观测的马尔可夫决策过程（POMDP）里，估计器先用上一步动作预测，再用新观测校正。为简洁起见，把本体感知并入下面的观测似然：

$$
\begin{aligned}
\bar b_t(s)&=\int p(s\mid s',a_{t-1})\,b_{t-1}(s')\,\mathrm ds',\\
b_t(s)&=\frac{p(o_t,q_t\mid s)\bar b_t(s)}
              {\int p(o_t,q_t\mid \tilde s)\bar b_t(\tilde s)\,\mathrm d\tilde s}.
\end{aligned}
$$

$b_t$ 是条件于历史的状态分布。神经模型常用有限维表征 $z_t=E_\phi(o_{\le t},q_{\le t},a_{<t})$ 近似提取其中与任务有关的信息。策略 $\pi$ 根据表征或观测历史和目标 $g$ 生成动作 $a_t$，动力学模型则回答该动作会如何改变 $z_t$。@fig-world-loop 中的反馈箭头对应上式第二行。抓取期间如果杯子被移动，新的观测应改变对杯子位置和夹持状态的估计，再更新还未执行的动作。

![观测、策略或规划、动作执行和环境反馈](images/world-loop.png){#fig-world-loop}

全文以 @fig-world-cup 的三个阶段为例。定位时需要杯口朝向和可达空间，抓取时需要判断夹爪与杯子的接触状态，搬运时需要判断杯子是否到达托盘上方。三种判断需要的观测和预测都不同。动作块记为 $A_t=(a_t,\ldots,a_{t+H_a-1})$，$H_a$ 是动作预测步数，$H_w$ 是世界预测步数，$K\le H_a$ 是每次推进的实际执行步数，$M$ 是候选动作序列数。同一算例中，每步动作对应一个固定控制周期。

![统一任务：定位红杯、抓取并放入托盘](images/world-cup.png){#fig-world-cup}

## 世界模型与环境动力学

仔细观察一次提杯动作。相机给出的是读数，夹爪是否确实夹住杯子需要从历史和反馈推断。世界模型既要利用已获取的观测更新状态，也要能在未来观测尚未出现时自行向前推演。

### 从循环动力学到 RSSM

早期 World Models 用变分自编码器压缩观测，用能输出高斯混合分布的循环网络预测下一个潜状态，并让控制器读取当前潜状态和循环记忆。PlaNet 把确定性递归和随机潜变量结合成循环状态空间模型（RSSM），直接用潜空间规划 [[6]](#ref-6)。本节把 RSSM 的联合状态写为 $z_t=(h_t,\xi_t)$，其中 $h_t$ 是递归记忆，$\xi_t$ 是随机状态。@fig-world-rssm 对齐同一个时间步的两条路径：

$$
\begin{aligned}
h_t &= f_\theta(h_{t-1},\xi_{t-1},a_{t-1}),\\
p_\theta(\xi_t\mid h_t)&\quad\text{预测先验},&
q_\phi(\xi_t\mid h_t,e_t)&\quad\text{观测后验},\qquad e_t=E_\phi(o_t,q_t),\\
p_\theta(o_t,r_t\mid h_t,\xi_t)&\quad\text{观测与奖励预测}.
\end{aligned}
$$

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

重建项迫使状态携带对观测和反馈有用的信息，KL 项把模型在想象中能获得的先验拉向观测校正后的分布。图中上方的观测分支只在拿到帧时有输入，推演未来必须改用先验。确定性记忆可以保留接近方向，随机状态可以表达遮挡下的多种夹持结果。PlaNet 还讨论了多步潜空间训练，DreamerV3 则使用离散潜变量、奖励和继续信号，并把动力学损失与表征损失拆开处理梯度和权重 [[7]](#ref-7)。

![RSSM 在真实观测和想象轨迹中分别使用后验与先验，依据 PlaNet §3 独立绘制](images/world-rssm.png){#fig-world-rssm}

### 在模型中学习策略，或在执行时搜索

给定 $z_t$ 和候选动作 $A_t$，正向模型的滚动预测满足

$$
p_\theta(z_{t+1:t+H_w}\mid z_t,A_t)
=\prod_{j=0}^{H_w-1}p_\theta(z_{t+j+1}\mid z_{t+j},a_{t+j}),
$$

此处假设动作覆盖 $H_w$ 步，并由 $z_t$ 提供预测所需的历史。预测的下一状态会成为下一轮输入，因此一次前向的误差会改变后续计算的条件。Dreamer 的 actor 和 critic 用模型生成的轨迹学习动作及长期价值，部署时由已训练的 actor 给出动作，仍需依据实际观测更新状态。PlaNet 用在线搜索选择动作，两者把计算花在了不同阶段。

模型预测控制（MPC）每轮从当前估计出发，以任务代价 $c(z,a;g)$ 和终端代价 $V_g$ 对候选序列评分：

$$
A_t^\star=\arg\min_{A\in\mathcal U^{H_w}}
\mathbb E_{p_\theta}\left[
\sum_{j=0}^{H_w-1}c(z_{t+j},a_{t+j};g)+V_g(z_{t+H_w})
\right].
$$

$\mathcal U$ 是允许的动作集合。交叉熵方法可以从一批候选中选优，再用入选序列更新提议分布。控制器只提交最前面的动作，得到新观测后再规划。假设每个候选只采一个世界样本，单轮调用 $M H_w$ 次状态转移。$H_w=16$ 时，$M=1,4,8,16,32$ 对应 $16,64,128,256,512$ 次。增加搜索轮数或每条轨迹的随机样本都要继续乘进去。GPU 可以同时评估同一步的多个候选，递推模型仍要等待前一步状态，所以应分别检查总工作量与关键路径。

若真实更新在相关区域对状态满足 Lipschitz 上界 $L$，而单步模型误差上界为 $\epsilon$，固定动作序列下由三角不等式得 $e_{j+1}\le L e_j+\epsilon$。初值一致时，$e_H\le\epsilon\sum_{i=0}^{H-1}L^i$。$L=1$ 时上界线性增长，$L>1$ 时长时域会放大误差。接触切换可能破坏所用的局部假设。计划覆盖整段搬运有助于避开死路，直接提交同样长的动作却让误差少了一次校正机会。

## 空间智能与现代世界模型

对红杯任务，可以预测未来画面、预测压缩状态，或建立一个跨视角的三维场景。三条路线保留的信息不同，检验它们时也需要不同的问题。

### 视频预测、抽象状态与三维场景

@fig-world-representations 的 A 路径生成可解码的视觉变化。视频 tokenizer 将时空帧压缩成离散 token 或连续 latent，具体取决于架构。动力学在这个表示上预测后续 token，或通过迭代去噪生成一段未来。无动作视频学习到的是数据中的典型演化。给定控制量的预测才支持比较“夹爪往左”和“夹爪往右”两个反事实。Genie 用从视频中学出的潜动作提供交互接口，潜动作的编号没有统一的机器人控制单位。Genie 3 和 Genie 4 延续了可交互环境生成的路线，公开展示涉及更丰富的场景与交互 [[8]](#ref-8) [[9]](#ref-9)。Cosmos Predict 的预测能力、Transfer 的条件视觉转换和 Reason 的视觉语言推理服务于不同的模型与数据环节。

B 路径把未来表示作为输出。V-JEPA 2 先在视频上学习上下文与目标表征，再冻结预训练编码器，利用有动作标注的机器人轨迹训练动作条件预测器 V-JEPA 2-AC [[10]](#ref-10)。给定当前观测及候选动作，预测器向前推演潜状态，使用目标图像编码后的特征距离给候选评分。这样可以跳过把每个候选解码成画面的开销。若杯柄方向、夹持滑移等信息在表征里不充分，较小的特征误差也可能对应错误动作。因此还要检查任务相关的可分辨性，以及多步预测的排序是否稳定。

C 路径显式维护可重渲染的空间表示。World Labs 的 Marble 接收文本、图像等输入生成可在不同视角查看的三维场景 [[11]](#ref-11)。任务中可以把持续存在的桌面、杯子和托盘坐标用于跨视角定位。接触、摩擦和支撑变化依赖额外状态或模型。换视角看到同一个杯子，与推动它后能正确计算滑移，是两项独立能力。

![视频生成、潜空间预测和三维空间表示的三条路径](images/world-representations.png){#fig-world-representations}

V-JEPA 2 论文的 @fig-vjepa-paper 将表征学习、世界建模与规划放到同一流程中。读图时可以沿预训练与机器人适配的分界理解数据成本。视频为编码器提供通用视觉变化，动作与本体读数则在后续阶段给预测器提供可控变量。动作选择比较的是候选在目标特征附近的预测结果。

![V-JEPA 2 的视频预训练、动作条件建模与视觉目标规划。Assran 等，论文图 1，CC BY 4.0，原图](images/vjepa2-figure1.png){#fig-vjepa-paper}

### 表示怎样改变计算

设一段视频生成 $\ell_t$ 个时间位置，每个位置含 $\ell_s$ 个空间 token，则视频段有 $N_v=\ell_t\ell_s$ 个 token。在全连接注意力中，每层注意力得分的计算随 $N_v^2$ 增长。时空分解、局部窗口和持久历史缓存会改变这个关系，逐段生成还会引入串行依赖。潜空间表征也可能保留稠密时空块，其 token 和宽度应按实际表示计数。三维模型则要计入场景状态、更新以及每个请求视角的渲染成本。

| 路线 | 主要状态或输出 | 优先验证的能力 | 主要计算来源 |
| --- | --- | --- | --- |
| 生成式世界模型 | 视频 token、视频 latent 或帧 | 给定动作后的可见结果与长时一致性 | 时空注意力、采样、可选解码 |
| 潜空间动力学 | 预测特征或随机潜变量 | 接触前后的状态区分和轨迹排序 | 循环更新或时空预测、多候选展开 |
| 空间世界模型 | 几何、对象与可渲染场景 | 多视角一致性、遮挡后对象持久性 | 场景维护、更新与视角渲染 |

可组合的设计是用三维状态维护杯子的位置、用潜空间模型预测动作后果，再在数据生成或诊断时把相关结果渲染出来。这样可以分别验证状态跟踪、物理预测与视觉呈现，也能看清线上规划需要为哪些模块付出计算代价。

## 视觉语言动作模型（VLA）

世界预测比较的是不同动作的后果，VLA 直接给机械臂生成动作。它把指令里的“红色杯子”绑定到图像中的目标，再依据本体状态给出控制接口可接收的数组。接口设计会一路影响监督信号、生成顺序和动作何时可用。

### 从机器人命令到动作序列

示例采用七维末端动作 $a_t=(\Delta x,\Delta y,\Delta z,\Delta\omega_x,\Delta\omega_y,\Delta\omega_z,u_{\rm grip})$。前三维是指定坐标系中的位移增量，中间三维是局部旋转向量，最后一维是夹爪指令。部署时要约定参考坐标系、归一化范围、夹爪开闭语义和下发节拍。关节位置、关节速度和末端位姿的含义不同，即使数组形状相同，训练轨迹也不能直接混用。

均匀标量量化把归一化动作区间 $[l,u]$ 划为 $B$ 个等宽桶，用桶中心反量化时，区间内绝对误差上界为 $(u-l)/(2B)$。超过区间的输入还会出现截断误差。RT-1 用离散动作学习机器人控制 [[12]](#ref-12)，RT-2 把动作编码引入视觉语言模型的输出接口，并保留视觉语言训练信号 [[13]](#ref-13)，OpenVLA 提供开放的基于动作 token 的 VLA 路线 [[14]](#ref-14)。按每维一个 token 逐步输出，$50$ 步七维动作对应 $350$ 个动作 token，未计特殊符号。FAST 对动作块先做时间维离散余弦变换，再量化并压缩系数序列，可以减少输出 token，压缩效果与轨迹频率分布有关 [[15]](#ref-15)。

### 动作生成和分块是两个维度

@fig-world-action-heads 的四条路径可以共用同一个条件 $c_t=(o_{\le t},q_t,g)$。第一条把动作符号的概率按序分解，需要逐 token 解码。第二条直接回归连续数组，单次头部计算即可交付整个动作块。不过，两种绕障动作同时合理时，逐点平方误差可能把它们平均到障碍物上。ACT 将动作分块与条件变分自编码器结合，并在推理中用时间集成平滑相邻块对同一时刻的预测 [[16]](#ref-16)。分块定义的是一次预测覆盖多少控制步，也可以用于自回归、扩散和流匹配。第三条的 Diffusion Policy 对整个连续动作块进行多轮去噪，还可以滚动执行动作 [[17]](#ref-17)。第四条的流匹配学习连续速度场，每次求值更新整块。

![四种动作生成方式及各自的输出表示](images/world-action-heads.png){#fig-world-action-heads}

### π₀ 的动作专家与前缀缓存

π₀ 使用预训练视觉语言骨干建立任务条件，用专门的动作参数处理连续状态和动作 [[18]](#ref-18)。如 @fig-world-pi 所示，左边的视觉与语言 token 形成前缀，右边的本体状态与带噪动作构成后缀。π₀ 在同一 Transformer 中为两类 token 使用不同权重，并在每层通过自注意力交换信息。论文附录 A-B 把注意力划分为视觉语言、本体状态、带噪动作三块。每块内双向可见，只能跨块读取更早的块。因此视觉语言与本体状态的 KV 可以在本次采样中缓存，只有带噪动作块需要逐次重算。

![π₀ 的视觉语言前缀、逐层注意力条件和连续动作更新，依据原论文图 1 及附录改绘](images/world-pi.png){#fig-world-pi}

采用论文的时间方向，令 $A$ 为数据动作块，$\varepsilon$ 为同形状高斯噪声，$\tau\in[0,1]$ 是生成时间。直线路径及速度为

$$
A^\tau=(1-\tau)\varepsilon+\tau A,\qquad
\frac{\mathrm d A^\tau}{\mathrm d\tau}=A-\varepsilon.
$$

训练最小化 $\mathbb E\|v_\theta(A^\tau,\tau,c_t)-(A-\varepsilon)\|_F^2$，使模型学习给定当前噪声动作和观测条件下的速度。推理从 $A^0\sim\mathcal N(0,I)$ 出发，用 $N_{\rm eval}$ 次 Euler 更新从 $\tau=0$ 积分到 $1$。步长 $\Delta=1/N_{\rm eval}$ 时，更新为 $A^{\tau+\Delta}=A^\tau+\Delta v_\theta(A^\tau,\tau,c_t)$。这里的生成时间与控制器每 $20$ ms 消费一条动作的物理时间是两套坐标。

### 动作输出很小，生成路径很长

本节用 **LLMSys-Embodied** 教学设定估算一次抓取推理。它独立于 [LLMSys-World 规格](../../../model-spec.md)，不沿用后者的 32 维动作和 16 步时域。三路 $224\times224$ 相机进入 3B VLM 骨干，300M 动作专家以 10 次求值生成 $H_a=50$ 步七维动作，控制更新频率 $f_c=50$ Hz，默认消费 $K=10$。这些均为教学输入。

动作块含 $350$ 个标量，FP32 占 $1400$ B，FP16 占 $700$ B。若假设 3B 和 300M 参数均以 BF16 驻留，仅参数就需 $6.6$ GB（约 $6.15$ GiB），不含视觉侧独立参数、KV、激活和工作区。动作专家每次从 HBM 读取一遍 300M 个 BF16 参数时，权重流量为 $0.6$ GB，10 次合计 $6$ GB。如果进一步把专家矩阵参数近似为 $P_{\rm mat}=300$ M，且每个参数在每个动作位置参与一次乘加，则每次求值的线性层计算约为 $2H_aP_{\rm mat}=30$ GFLOPs。10 次合计约 $300$ GFLOPs，未计注意力打分、归一化、动作编码和输出等开销。对应 8 ms 的单次预算，只有权重就要求约 $75$ GB/s 的有效读带宽，只有线性层就要求约 $3.75$ TFLOPs/s 的有效计算速率。两项都是按假设反推的需求，实际 HBM 流量和耗时还受 KV 读取、缓存复用、量化与算子实现影响。对于每层 $n_{\rm kv}$ 个 KV 头、每头 $d_h$ 维、前缀长度 $N_p$、$L_p$ 层及每元素 $b$ 字节，单样本前缀 KV 容量为 $2L_p N_p n_{\rm kv}d_h b$。计算可复用不代表这些 KV 在后续求值中无需读取。

在前缀只算一次、四类工作串行的假设下，把一轮推理分成视觉编码、VLM 骨干、动作专家、通信与调度四段。以毫秒计，参考时延为

$$
T_{\mathrm{policy}}=T_{\mathrm{vision}}+T_{\mathrm{VLM}}+
N_{\mathrm{eval}}T_{\mathrm{expert}}+T_{\mathrm{IO}}
=25+45+10\times8+10=160\,\mathrm{ms}.
$$

新相机帧通常需要重建条件，因此复用范围是一次采样内部。自回归生成瓶颈由动作 token 的依赖链决定，流匹配由求值次数决定，连续回归把两者缩短为一次动作头计算。它们的表达能力、输出质量和实际延迟仍需在相同的观测、机器人和任务上比较。π₀ 论文附录 A-D 表 I 给出了一个独立的实测口径。在 RTX 4090 上，图像编码为 14 ms、观测前向为 32 ms、10 次动作前向共 27 ms，论文报告的板上推理合计为 73 ms。这个案例展示如何用分段测量拆分路径，不能直接代入本节的教学模型。

不同路线也在改变训练信号。π₀.₅ 与 π*₀.₆ 的系列工作 [[19]](#ref-19) 分别关注开放环境泛化，以及用 RECAP 从成功、失败和人工纠正等经验改善策略。π₀.₇ [[20]](#ref-20) 进一步研究可引导技能组合。MEM [[21]](#ref-21) 用短期视觉历史与长期语言记忆保存离开视野的对象和已完成的操作阶段。GR00T N 系列和 Gemini Robotics 分别给出跨本体机器人基础模型与视觉语言能力进入控制的实例 [[22]](#ref-22) [[23]](#ref-23)。跨本体时视觉语义可以共享，动作空间、时间步和末端执行器仍需由数据或适配层对齐。

## 世界动作模型（WAM）

预测画面、比较候选和直接出动作可以发生在不同的时间点。把三种工作都放进一个模型时，需要先说明是哪两个变量产生了依赖，以及部署时是否还要生成未来状态。

### 统一动作策略与前向、逆向动力学

@fig-world-objectives 的三行差别在于条件和输出。VLA 学习 $p_\theta(A_t\mid c_t)$。世界模型给定当前状态和动作，学习 $p_\theta(Z_{\rm future}\mid z_t,A_t)$。WAM 学习或隐式表示 $p_\theta(A_t,Z_{\rm future}\mid c_t)$。联合分布提供两种完全等价的概率分解：

$$
\begin{aligned}
p(A,Z\mid c)&=p(Z\mid c)\,p(A\mid Z,c),\\
            &=p(A\mid c)\,p(Z\mid A,c).
\end{aligned}
$$

第一式可用目标条件预测与逆动力学实现，第二式可用策略提议和正向模型实现。逆动力学 $p(a_t\mid z_t,z_{t+1})$ 可能多解。将杯子从桌面移到托盘有很多轨迹，中间的碰撞、夹持稳定性以及机器人关节极限都可能排除某些解。两个条件分布的写法说明变量如何关联，具体训练目标和实际生成顺序要从网络和代码确认。

![VLA、世界模型与 WAM 的建模条件和输出](images/world-objectives.png){#fig-world-objectives}

@fig-world-fusion 的 A 路径先预测一个满足目标的未来，再结合当前状态推断去往该未来的动作。B 路径抽取多个候选，分别预测并评分，是显式规划，世界模型和策略可独立训练。C 路径让世界 token 和动作 token 在共享骨干或耦合分支中交互。分析 C 路径时要沿注意力掩码追踪真实条件，区分训练可见的未来目标、线上可见的历史观测和线上正在生成的未来。

![目标条件未来与逆动力学、候选搜索、世界动作联合生成](images/world-fusion.png){#fig-world-fusion}

### 视频与潜空间骨干怎样参与动作生成

DreamZero 从预训练视频扩散模型出发，联合预测未来视频 latent 和连续动作 [[24]](#ref-24)。论文图 4 的块内双向注意力耦合视频与动作，跨块使用因果依赖，训练与自回归执行中需分别处理历史缓存、当前真实观测与想象结果。真正下发的是动作块。论文把闭环响应作为单独的工程问题，并通过异步执行、缓存和采样加速缩小响应差距。把视频解码器移出关键路径可以省去像素解码，参与联合去噪的世界 token 仍会消耗算力。

@fig-dreamzero-paper 对照了 DreamZero 的两条执行路径。左侧给视频和动作同时加噪并训练联合去噪，右侧将过去帧和真实观测接回缓存。右侧的视频与动作各有解码头。底部绿线表示真实观测反馈，它和上方的未来视频来自不同路径。

![DreamZero 的联合训练与异步闭环执行。Ye 等，论文图 4，CC BY 4.0，原图及原图注](images/dreamzero-figure4-reference.jpg){#fig-dreamzero-paper}

Cosmos Policy 在预训练的视频去噪接口里用 latent 槽位承载动作、未来状态和价值等信号，兼有直接策略和预测后评分的使用方式 [[25]](#ref-25)。WorldVLA 用自回归模型同时学习世界与动作预测 [[26]](#ref-26)，LingBot-VA 结合因果视频建模与动作预测以利用动作和未来视频的关系 [[27]](#ref-27)。JEPA-WAM 则把 V-JEPA 的未来表征监督与连续动作学习放进共享预测器，避免像素级重建成为部署的必需工作 [[28]](#ref-28)。这些设计可以放在 @fig-world-pretraining 的两条预训练路线中理解。图左重用图文语义，图右重用视频动态，底部的混合路线可以同时借用两类表示。

![图文预训练与视频动力学预训练对动作模型的不同贡献](images/world-pretraining.png){#fig-world-pretraining}

NVIDIA 的公开工作把这些选择放到了同一工程图景中。@fig-world-nvidia 上面一层用于数据与世界表示，中间是策略和世界动作路线，下方的 Isaac Lab [[29]](#ref-29) 支持仿真训练、数据生成与策略评估，最后一层是实际部署。GR00T 2 使用同一个扩散 Transformer 去噪未来视频和动作，再通过本体专用动作头适配具体机器人 [[30]](#ref-30)。其 Turbo 版本在保持动作时域的同时，将联合 Transformer 缩到 2B，并提高视频压缩率。项目在 Unitree G1 的 Jetson Thor 上报告单次预测中位时延 124 ms，约每秒规划一次、每次覆盖 1.6 s，SONIC 控制器仍以 50 Hz 执行。这个公开结果体现的是模型结构、异步调度和控制接口的共同作用。箭头表示这些组件可以处在同一技术体系中，模型的实际预训练来源与训练顺序以各项目为准。Cosmos 3 进一步把自回归推理与扩散生成接入混合 Transformer 接口，覆盖语言、视频与动作等任务 [[31]](#ref-31)。

![Cosmos、GR00T、DreamZero 与 Isaac Lab 在机器人系统中的角色](images/world-nvidia.png){#fig-world-nvidia}

@fig-cosmos3-paper 展开了 Cosmos 3 的条件与输出接口。右侧三个面板尤其贴近本节的统一记法。联合预测面板同时生成动作和视觉结果，正向动力学面板把动作作为条件并返回视觉结果，逆向动力学面板根据视觉状态推断动作。按面板左右两边的模态图标读，可以区分共享骨干上的三种任务接口。

![Cosmos 3 的多模态条件与输出。NVIDIA，技术报告图 1，CC BY 4.0，原图及原图注](images/cosmos3-figure1-reference.jpg){#fig-cosmos3-paper}


### 联合生成如何改变在线预算

若一次生成需要 $N_{\rm eval}$ 轮，前缀缓存已就绪，动作 token 数为 $N_a$，世界 token 数为 $N_v$，在全连接块内注意力的教学近似中，每轮的注意力查询配对从 $N_a^2$ 增至 $(N_a+N_v)^2$。增量 $2N_aN_v+N_v^2$ 分别来自跨模态交互与世界 token 之间的交互。若采用独立 MLP、局部注意力或块稀疏掩码，应按实际可见边计数。给定 $N_a=50$，$N_v=200$ 时这部分配对量是纯动作的 $25$ 倍，$N_v=50$ 时是 $4$ 倍。该比值只刻画块内配对，无法直接换算端到端时延。前缀读取、专家权重、线性层、采样轮数和历史缓存也要计入。

联合建模的评估要拆开三项。其一，同一机器人与训练数据上，加入未来预测后任务成功率是否提高。其二，同一动作执行后，预测和真实观测在接触、位姿与任务结果上是否一致。其三，保持训练监督不变，只关闭可选的在线预测分支或使用蒸馏策略，收益还有多少。对机器人部署来说，预测视频漂亮、动作执行得快、遭遇分布外扰动后仍能纠偏，是不同指标。

## 具身智能的学习与闭环执行

一个能够生成动作的模型还需要学习现实中的动作后果，并在观测、推理和执行节拍不同的情况下持续交付有效命令。要判断端到端是否可用，需把训练数据的支持范围和运行中的控制约束放在一起。

### 示教、经验与跨本体迁移

@fig-world-data 顶部由宽到窄地接入图文、视频、人类示教、机器人轨迹、仿真和真实交互。图文提供对象和语言语义，普通视频提供可见动态，人类示教提供操作顺序，机器人遥操作轨迹提供状态与动作的时间对齐。Open X-Embodiment 汇集不同机器人的轨迹，DROID 提供真实场景下的大规模分布式采集 [[32]](#ref-32) [[33]](#ref-33)。不同记录的相机外参、执行频率、动作坐标系和夹爪量纲要在训练前对齐，并分别记录下发命令与实际执行结果。

![从多源数据到预训练、机器人后训练、真实交互与部署反馈](images/world-data.png){#fig-world-data}

行为克隆最小化示教动作负对数似然。若示教从未覆盖杯子被推偏后的状态，策略运行到那里便缺少纠正数据。真实交互可增加人类纠正和失败轨迹，强化学习用回报区分同一状态下的行为。仿真允许反复采集稀有接触条件。Domain Randomization 对外观、相机、摩擦或执行延迟等因素取样，训练时让策略覆盖一族环境 [[34]](#ref-34)。Sim-to-Real 还依赖标定与真实反馈来修正分布。在红杯任务中，应分别记录目标定位、稳定抓取、托盘放置和扰动恢复，以发现迁移主要在哪一步失效。

### 动作块、控制节拍和异步缓冲

同步执行等动作块算完后才下发，块间出现等待。异步执行在消费旧动作的同时计算新块，如 @fig-world-timing 所示，底图控制线程保持推进，推理线程在提交边界前写入新块。动作生成使用的观测已经有一定年龄，拼接时还必须对齐每条命令的时间戳。Real-Time Chunking（RTC）把这段重叠显式纳入流采样，用已承诺动作作为条件约束新块，并对尚有调整余地的重叠区采用软掩码 [[35]](#ref-35)。

![同步和异步动作分块时序，编号表示控制步](images/world-timing.png){#fig-world-timing}

定义 $\Delta t=1/f_c$。一次生成覆盖 $H_a/f_c$ 秒，理想的策略请求间隔为 $K/f_c$ 秒，前提是每推进 $K$ 个控制步请求一次，且系统具备可重叠的执行缓冲。默认 $H_a=50$、$K=10$、$f_c=50$ Hz，控制每 $20$ ms 更新，预测覆盖 $1$ s，策略每 $200$ ms 请求一次。若完成时延 $T_{\rm policy}=160$ ms，理想供给余量 $K/f_c-T_{\rm policy}=40$ ms。保持 $K=10$ 和该推理时延，零余量所对应的控制频率是 $10/0.16=62.5$ Hz。按控制步估计，生成期间已有 $\lceil T_{\rm policy}/\Delta t\rceil=8$ 步可能经过。若新块以请求时刻为起点，这些槽位不能直接按“现在”重新执行。

@fig-rtc-paper 给出论文的分块执行方式。在新推理开始到就绪之间，旧块覆盖已承诺的动作。下一块可对未来尚未提交的动作进行重绘。已提交部分保证时间戳衔接，软掩码则让后面的部分随新画面改变。

![延迟、执行时域和动作块拼接。Black、Galliker 与 Levine，论文图 3，CC BY 4.0，原图](images/rtc-figure3.svg){#fig-rtc-paper}

如果部署要求含采集、排队和提交在内的时延 $T_{\rm req}$，并留出裕量 $J$，则可用 $T_{\rm req}+J\le K/f_c$ 做供给预算。需要连续执行时还要保证旧缓冲的有效覆盖，并限制观测年龄及衔接处的位姿、速度和执行风险。把 $f_c$ 从 $50$ Hz 提到 $100$ Hz 而保持 $K=10$，预算降至 $100$ ms。把 $K$ 增至 16 可将供给预算提高至 $160$ ms，此时预算恰好用完。执行长度增加也意味着两次策略更新之间执行更多未被更新观测修正的动作。

### 可复现的时延、规划和闭环仿真

@fig-world-sweep 左侧固定要覆盖的控制步数，展示有效控制频率变化怎样移动供给临界线。中图用相同提议数比较不同世界预测时域。右图用一维位置任务单独检验闭环反馈。模型预测杯子一直在 $x=1$，真实目标在第 23 个控制步被移至 $x=1.35$，每一步最多移动 $0.07$。开环策略只在起点规划。滚动策略每 $K$ 步获取目标位置并重算动作；若 $K=10$，下一次看到移动是第 30 步；若 $K=5$，则是第 25 步。三条曲线共用同一真实目标扰动。这个算例保留位置、速度上限和观测节拍，研究反馈延迟，不模拟碰撞、摩擦或三维接触。

![动作供给余量、候选状态转移次数和目标移动后的跟踪误差，均为教学仿真](images/world-sweep.svg){#fig-world-sweep}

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

可单独运行[交互仿真](images/world-lab.html)，或用下列命令从本节目录复算默认配置和关键边界。模块与交互页共用计算，脚本也会重新生成上方的静态曲线。

~~~bash
node images/world-lab.js --verify
~~~

~~~javascript
const periodMs = 1000 / controlHz;
const policyMs = 25 + 45 + expertEvals * expertMs + 10;
const budgetMs = executeSteps * periodMs;
const passedSteps = Math.ceil(policyMs / periodMs);
const rolloutTransitions = candidates * worldHorizon;
~~~

默认读数是 $160$ ms、$200$ ms 和 $8$ 步，$M=16$、$H_w=16$ 时为 $256$ 次转移。部署实现还要测持续运行的时延分位数和超时率，使用相机采集、推理开始、动作就绪与动作实际执行的时间戳区分推理延迟和反馈陈旧。遇到漏期时，控制器应依据动作有效期及本体状态决定能否继续消费旧块，或切换到已实现的保持、减速和恢复逻辑。

### 不同时间尺度上的系统分工

@fig-world-timescales 自上而下是任务解释、预测规划、连续动作生成、底层执行与安全控制。高层可在任务切换或失败时触发，预测规划可在接触与环境突变时重算，连续动作生成负责补充缓冲，底层控制按设备规定的周期运行。观察到杯子从夹爪滑出时，安全控制先处理当前可执行命令，策略更新短期动作，必要时再由任务层恢复到重新抓取。世界模型的在线计算可以按任务风险与变化频率调度，也可以留在训练时为策略提供监督或想象轨迹。

![多时间尺度的具身系统，虚线表示执行反馈](images/world-timescales.png){#fig-world-timescales}

## 总结与思考

机械臂能持续完成红杯任务，取决于它是否能从不完整观测中保留影响动作成败的状态，是否能估计动作后果，以及动作何时能依据新观测改写。RSSM 将观测校正和想象展开接在一起，VLA 直接生成控制命令，WAM 让预测与动作共享训练或推理信息。对 50 Hz 的教学机械臂，160 ms 的推理可以在 200 ms 的理想异步窗口内供给动作，但 40 ms 余量还要容纳系统抖动，而且已执行的动作无法撤回。选架构时，应同时看扰动下的任务结果、预测针对控制是否充分，以及从观测到执行的完整时延。

## 参考与引用

1. []{#ref-1}**原始论文** Ha 与 Schmidhuber，[World Models](<https://arxiv.org/abs/1803.10122>)，2018，§2–3
2. []{#ref-2}**研究文章** LeCun，[A Path Towards Autonomous Machine Intelligence](<https://openreview.net/forum?id=BZ5a1r-kVsf>)，2022
3. []{#ref-3}**技术文章** Fei-Fei Li / World Labs，[A Functional Taxonomy of World Models](<https://drfeifei.substack.com/p/a-functional-taxonomy-of-world-models>)，世界模型的功能分类
4. []{#ref-4}**原始论文** Bruce 等，[Genie: Generative Interactive Environments](<https://arxiv.org/abs/2402.15391>)，ICML 2024，§2
5. []{#ref-5}**开源项目** NVIDIA，[Cosmos World Foundation Models](<https://github.com/NVIDIA/Cosmos>)，Predict、Transfer 与 Reason
6. []{#ref-6}**原始论文** Hafner 等，[Learning Latent Dynamics for Planning from Pixels](<https://proceedings.mlr.press/v97/hafner19a.html>)，ICML 2019，§3–4、图 2
7. []{#ref-7}**原始论文** Hafner 等，[Mastering Diverse Domains through World Models](<https://arxiv.org/html/2301.04104>)，arXiv:2301.04104v2，§2
8. []{#ref-8}**官方技术资料** Google DeepMind，[Genie 3: A new frontier for world models](<https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/>)，2025
9. []{#ref-9}**官方技术资料** Google DeepMind，[Genie 4](<https://deepmind.google/models/genie/>)，交互式世界生成
10. []{#ref-10}**原始论文** Assran 等，[V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](<https://arxiv.org/html/2506.09985v1>)，2025，§3–4、图 1–2
11. []{#ref-11}**官方技术资料** World Labs，[Marble: A Multimodal World Model](<https://www.worldlabs.ai/blog/marble-world-model>)，2025
12. []{#ref-12}**原始论文** Brohan 等，[RT-1: Robotics Transformer for Real-World Control at Scale](<https://arxiv.org/abs/2212.06817>)，2022
13. []{#ref-13}**原始论文** Brohan 等，[RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](<https://arxiv.org/html/2307.15818>)，2023
14. []{#ref-14}**原始论文** Kim 等，[OpenVLA: An Open-Source Vision-Language-Action Model](<https://arxiv.org/abs/2406.09246>)，2024
15. []{#ref-15}**原始论文** Pertsch 等，[FAST: Efficient Action Tokenization for Vision-Language-Action Models](<https://arxiv.org/abs/2501.09747>)，2025
16. []{#ref-16}**原始论文** Zhao 等，[Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](<https://arxiv.org/abs/2304.13705>)，2023，§IV
17. []{#ref-17}**原始论文** Chi 等，[Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](<https://arxiv.org/abs/2303.04137>)，2023，§III
18. []{#ref-18}**原始论文** Black 等，[π₀: A Vision-Language-Action Flow Model for General Robot Control](<https://arxiv.org/html/2410.24164>)，2024，图 1、§IV 和附录 A-B、A-D
19. []{#ref-19}**官方技术资料** Physical Intelligence，[Physical Intelligence Research](<https://www.pi.website/blog>)，π₀.₅、π*₀.₆ 与 RECAP
20. []{#ref-20}**技术报告** Physical Intelligence，[π₀.₇: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities](<https://www.pi.website/download/pi07.pdf>)，2026
21. []{#ref-21}**官方技术资料** Physical Intelligence，[VLAs with Long and Short-Term Memory](<https://www.pi.website/research/memory>)，2026，MEM
22. []{#ref-22}**官方技术资料** NVIDIA，[NVIDIA Isaac GR00T](<https://developer.nvidia.com/isaac/gr00t>)，GR00T N 系列
23. []{#ref-23}**原始论文** Gemini Robotics Team，[Gemini Robotics: Bringing AI into the Physical World](<https://arxiv.org/abs/2503.20020>)，2025
24. []{#ref-24}**原始论文** Ye 等，[World Action Models are Zero-shot Policies](<https://arxiv.org/html/2602.15922v1>)，2026，§3、图 4、附录 D
25. []{#ref-25}**原始论文** Kim 等，[Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning](<https://arxiv.org/abs/2601.16163>)，2026
26. []{#ref-26}**原始论文** WorldVLA 项目组，[WorldVLA: Towards Autoregressive Action World Model](<https://arxiv.org/abs/2506.21539>)，2025
27. []{#ref-27}**原始论文** Robbyant，[Causal World Modeling for Robot Control](<https://arxiv.org/abs/2601.21998>)，2026
28. []{#ref-28}**原始论文** Lin 等，[JEPA-WAM: Learning Vision-Language-Action Policies with Joint-Embedding World Modeling](<https://arxiv.org/abs/2608.09381>)，2026
29. []{#ref-29}**官方文档** NVIDIA，[Isaac Lab](<https://isaac-sim.github.io/IsaacLab/main/>)，训练与仿真基础设施
30. []{#ref-30}**官方技术资料** NVIDIA，[GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation](<https://research.nvidia.com/labs/gear/gr00t-2/>)，2026，GR00T 2 与 Turbo
31. []{#ref-31}**技术报告** NVIDIA，[Cosmos 3: Omnimodal World Models for Physical AI](<https://arxiv.org/html/2606.02800v4>)，2026，图 1 与混合 Transformer 接口
32. []{#ref-32}**原始论文** Open X-Embodiment Collaboration，[Open X-Embodiment: Robotic Learning Datasets and RT-X Models](<https://arxiv.org/abs/2310.08864>)，ICRA 2024
33. []{#ref-33}**原始论文** Khazatsky 等，[DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](<https://arxiv.org/abs/2403.12945>)，RSS 2024
34. []{#ref-34}**原始论文** Tobin 等，[Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](<https://arxiv.org/abs/1703.06907>)，IROS 2017
35. []{#ref-35}**原始论文** Black、Galliker 与 Levine，[Real-Time Execution of Action Chunking Flow Policies](<https://arxiv.org/html/2506.07339v2>)，2025，§2–3、图 3
