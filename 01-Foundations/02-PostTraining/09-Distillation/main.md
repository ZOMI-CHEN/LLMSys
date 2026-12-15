<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.9 知识蒸馏与能力迁移

::: {.source-credit}
By 曾薇敏, ZOMI
:::

只拿到一段对话，能教会另一个模型推理吗？假如问题是“Python 如何遍历前 $n$ 个下标”，教师给出 `range(n)`。学生从这条样本中能学到下标从零开始、右端点不包含在内。可一旦学生自己写下 `range(1,`，下一个数字应该怎么填？原来的回答没有在这个位置给过示范。

2026 年 2 月 23 日，Anthropic 在一份报告 [[1]](#ref-1) 中指称 DeepSeek、Moonshot 和 MiniMax 通过超过 1,600 万次交互获取 Claude 的输出，用于未经授权的蒸馏。同年 9 月，该公司又在威胁情报报告 [[2]](#ref-2) 中讨论了类似活动。这些是企业公开陈述。交互量本身无法确定某个模型的训练配方、数据占比或能力来源。要理解这场争议背后的技术问题，可以从一次授权调用开始，沿着回答进入学生的训练过程。

@fig-evolution 中，前两行改变了学生可以观察到的信号，第三行把生成上下文的主动权交给学生，最后两行改变了谁来提供监督。这几个选择可以同时出现。例如，一个代码助手可以先学习教师写好的程序，再运行自己写的程序，让读过报错信息的同一个模型指导它修改。

![从分布学习、行为学习到轨迹学习、能力融合与自我改进](images/evolution.png){#fig-evolution width=77%}

## 知识蒸馏的基本原理与学习信号

知识蒸馏（Knowledge Distillation，KD）让学生借助教师的预测或示范学习任务。早期压缩工作 [[3]](#ref-3) 希望用一次小模型前向替代整个模型集成。对 LLM 而言，参数量可以保持不变，只要训练时的教师多掌握一份解法或一次执行结果，就有机会把这种条件优势迁移给部署时的学生。

### 对话为什么能够传递知识

固定输入 $x$，令 $y=(y_1,\ldots,y_L)$ 为包含结束符的回答，$s_t=(x,y_{<t})$。自回归模型给整个回答分配的概率是 $p(y\mid x)=\prod_t p(y_t\mid s_t)$。如果教师真的按 $p_T$ 采样，那么即使接口只返回字符串，学生也可以重新分词，计算序列蒸馏（Sequence KD） [[4]](#ref-4) 的负对数似然。

$$
\begin{gathered}\mathcal L_{\rm SeqKD}(x,y)=-\log p_\theta(y\mid x)\\
=-\sum_{t=1}^L\log p_\theta(y_t\mid s_t).\end{gathered}
$$

先假定双方使用同一序列空间，学生为每个教师可能给出的回答分配正概率。在期望中加上再减去教师自身的对数概率，得到

$$
\begin{aligned}
\mathbb E_{y\sim p_T}\mathcal L_{\rm SeqKD}
&=-\sum_y p_T(y\mid x)\log p_T(y\mid x)\\
&\quad+\sum_y p_T(y\mid x)\log\frac{p_T(y\mid x)}{p_\theta(y\mid x)}\\
&=H(p_T)+D_{\rm KL}(p_T\Vert p_\theta).
\end{aligned}
$$

教师固定后，第一项与学生参数无关。**对话可以承载知识，因为序列本身就提供了条件分布的样本。** 例如同一个问题有两条等价解法，教师以 0.7 和 0.3 的概率选择它们。重复独立采样能让学生看到两条路径的相对频率。如果每次只保留最可能的答案，即使收集一万次，也可能始终看不到第二条路径。

实践中要把等式里的 $p_T$ 换成真正产出数据的分布 $q$。Kim 和 Rush [[4]](#ref-4) 用 Beam Search 找到高分译文，近似处理指数规模的序列求和。贪心解码、Top-p、系统提示以及拒绝采样都会改变 $q$。若只在固定题库上取样，等式还只约束这些输入附近的行为。一个教师可以在题库上与另一个教师完全一致，在题库外给出截然不同的预测。

### 白盒、灰盒和黑盒分别看得到什么

@fig-signals 左侧的柱子保留了多个候选词的相对概率，右侧的文本只记录已经发生的选择。白盒访问通常能运行教师、读取 Logits 或中间特征。提供少量候选及其对数概率的接口处在两者之间，常称灰盒。实际选损失时要查清返回的是截断前的概率、截断后重新归一化的概率，还是未经归一化的分数。

![白盒分布监督与黑盒行为监督](images/signals.png){#fig-signals width=85%}

设词表有三个候选，教师给出 $(0.70,0.29,0.01)$。只看到第一个词的硬标签时，学生把剩余质量都给第二个或第三个词，当前交叉熵相同。软目标能区分这两种错误。对同一个前缀，令 $z_i$ 为第 $i$ 个 Logit，$p_i^\tau=\exp(z_i/\tau)/\sum_j\exp(z_j/\tau)$。经典的 Logit KD [[3]](#ref-3) 将软目标和真实标签一起使用。

$$
\begin{aligned}
\mathcal L_{\rm KD}&=\tau^2D_{\rm KL}(p_T^\tau\Vert p_\theta^\tau),\\
\mathcal L&=\alpha\mathcal L_{\rm SFT}+(1-\alpha)\mathcal L_{\rm KD},\quad 0\le\alpha\le1.
\end{aligned}
$$

硬标签一般用温度 1。对学生第 $i$ 个分数求导，未乘 $\tau^2$ 的 KL 梯度是 $(p_{\theta,i}^\tau-p_{T,i}^\tau)/\tau$。高温下，$p_i^\tau\approx 1/V+(z_i-\bar z)/(V\tau)$，概率差也缩小约 $1/\tau$。乘回平方可以补偿这两次缩放。若把上面的三个概率当作温度 1 的结果，温度 2 对应开平方再归一化，约为 $(0.567,0.365,0.068)$。低概率项现在更显眼，教师的噪声也可能随之放大。

特征蒸馏（Feature KD）还可以在输出之前施加约束。把学生第 $\ell$ 层的行向量 $h^S_{\ell,t}$ 乘以可学习投影 $W_\ell\in\mathbb R^{d_S\times d_T}$，再与教师所选层 $g(\ell)$ 比较。

$$
\mathcal L_{\rm feat}=\frac{1}{|\mathcal I|}\sum_{(\ell,t)\in\mathcal I}
\left\|h^S_{\ell,t}W_\ell-\operatorname{sg}(h^T_{g(\ell),t})\right\|_2^2.
$$

这里 $\operatorname{sg}$ 表示停止梯度，$\mathcal I$ 只含已对齐的层和有效位置。投影解决了宽度不同的问题，却不能保证两层拥有相同语义。即使隐藏宽度相同，对特征做一个正交旋转再在下一层抵消，输出仍可不变，逐维误差却可能很大。比较位置间的内积矩阵 $HH^\top$ 对这种旋转不敏感，代价是长度为 $L$ 的序列要处理 $L^2$ 个关系。

### 同一对分布，两种 KL 方向

令 $p$ 是教师分布，$q$ 是学生分布。两种 KL 的区别可以直接从求期望的一方读出来。

$$
D_{\rm F}=\sum_i p_i\log\frac{p_i}{q_i},\qquad
D_{\rm R}=\sum_i q_i\log\frac{q_i}{p_i}.
$$

假设两种正确解法之间夹着一个错误解法，$p=(0.49,0.02,0.49)$。宽峰学生 $q_A=(0.33,0.34,0.33)$ 覆盖两种答案，但也经常落在中间。窄峰学生 $q_B=(0.97,0.02,0.01)$ 几乎放弃第二种正确解法。下表以自然对数计算，单位为 nat。

| 学生 | Forward KL | Reverse KL | 代价最大的行为 |
|---|---:|---:|---|
| $q_A$ | 0.331 | 0.702 | 学生常选教师极少选的中间项 |
| $q_B$ | 1.572 | 0.623 | 教师常选的右峰几乎得不到概率 |

下面让两个学生各自在同一组单高斯中寻找自己的最优解。蓝线表示教师，橙色虚线表示学生。用 $[-10,10]$ 上间距 0.125 的格点归一化，教师两峰标准差均为 1。枚举学生均值 $-4$ 到 4、步长 0.125，标准差 0.6 到 5、步长 0.1。默认峰距为 6，观察哪条曲线愿意在两峰之间分配概率。

<iframe src="images/modes.html" title="双峰教师与两类 KL 的最优拟合" style="width:100%;height:970px;border:0"></iframe>

把半峰距调小，两种拟合会靠近。再切换为能表达教师的双峰学生，两种最小值都回到零。模式覆盖与模式选择是容量受限时可能出现的倾向。另一种办法是取 $0<\beta<1$，引入混合分布 $m=\beta p+(1-\beta)q$，计算广义 Jensen–Shannon 散度

$$
D_{\rm JS}^{\beta}=\beta D_{\rm KL}(p\Vert m)+(1-\beta)D_{\rm KL}(q\Vert m).
$$

即使两个支持集分离，这个量也不超过 $-\beta\log\beta-(1-\beta)\log(1-\beta)$，因为 $m_i\ge\beta p_i$ 且 $m_i\ge(1-\beta)q_i$。有界性有助于理解极端失配时的数值行为，具体选哪个方向仍取决于允许学生漏掉什么、又希望避免它生成什么。

## 黑盒蒸馏与推理能力迁移

只拿到回答时，最值得设计的是教师要展示什么，以及什么证据足以让学生相信这次示范。一个数值答案、一段带有单位检查的推导和一次可以重新执行的工具调用，虽然都能编码成文本，能教给学生的行为却不同。

### 从回答到可以验证的轨迹

@fig-pipeline 的三条分支对应三种记录粒度。回答可以直接构成指令对，推理文本需要检查步骤与结论是否相容，工具轨迹还要记录当时可见的观察。三条路径在橙色框汇合。这里做出的选择会改变训练分布。

![授权任务通过教师生成、验证与筛选进入学生训练](images/pipeline.png){#fig-pipeline width=80%}

指令蒸馏可以让教师同时构造任务条件与回答，Response Distillation 则可以固定真实问题，只替换回答。两者都能沿用 3.2 节的 SFT 实现。若教师只负责给两个候选排序，学生得到的是 $y^+\succ y^-$。这种偏好蒸馏可以沿用 3.4 节的成对目标，训练时应交换候选次序检查位置偏差，保留不确定或平局信息。只取胜者做 SFT 会丢掉教师究竟排斥什么。

| 迁移目标 | 教师可观察的输出 | 能揭示失败的测试 |
|---|---|---|
| 指令遵循 | 多条件指令、结构化回答 | 新组合约束下能否通过解析 |
| 语言表达 | 翻译、改写、摘要 | 换领域后实体与数字是否保真 |
| 数学推理 | 分步解法、最终答案 | 改数值、换单位后重算 |
| 代码生成 | 程序、解释、测试 | 隐藏用例与边界输入 |
| 复杂推理 | 分解、反思、改错 | 注入错误中间结论后能否恢复 |
| Agent 行为 | 工具选择、参数、观察、重试 | 更换环境状态后重放任务 |
| 多模态理解 | 图文问答、区域定位、视频描述 | 替换图像或打乱时间后预测是否随之改变 |
| 参数与隐状态 | 普通文本接口不提供 | 单靠回答无法唯一确定内部表示 |

假设一个工具返回“日期字段缺失”。把成功调用粘到原始问题之后，学生只能学到成功格式。保留第一次失败、返回信息和第二次调用，才能教它何时补字段。把环境返回放进上下文，但将这些位置的损失掩掉，否则学生还会被训练去编造工具结果。评测时要在新环境里执行，检查最终状态，不能只比较两串 JSON。

### 筛选如何改变学生学到的推理

对候选 $y\sim q(\cdot\mid x)$，令 $a(x,y)\in[0,1]$ 表示接受概率。反复采样直到接受，留下来的序列服从

$$
q_{\rm keep}(y\mid x)=
\frac{q(y\mid x)a(x,y)}{\sum_{y'}q(y'\mid x)a(x,y')}.
$$

分母 $Z(x)$ 同时决定成本。若每次独立尝试的通过率为 0.2，平均要生成 5 条才得到一条。把上限设为 4 条，至少得到一条的概率只有 $1-0.8^4=59.04\%$。直接丢掉空题会让难题在数据集中变少。保留所有通过样本还会进一步提高容易题的权重。应同时统计每题覆盖率、通过率和保留长度，区分验证器太弱、题目太难与学生学不会这三种情况。

推理蒸馏可以把解释与答案拼成一条序列，也可以拆成两项任务。Hsieh 等 [[5]](#ref-5) 在 Distilling Step-by-Step! 中用不同任务前缀分别预测标签与自然语言解释。例如，同一个题干既对应“蕴含”这个标签，又对应指出前提如何支持结论的句子。测试时可以只请求标签。论文在 ANLI 上报告，使用 80% 训练数据的 770M T5 准确率达到 66.4%，对照的 540B PaLM 少样本 CoT 为 65.6%。这个结果依赖特定任务和示范条件。

解释之所以有用，是因为它把一次最终判断展开成多个可学习的位置。它也可能给出正确答案和错误理由。只检查最后一个数字会把凑巧算对的路径留下来。可以对中间等式做代入检查，对代码做独立测试，再用改变条件的题目测迁移。可观察的 CoT 记录了模型写下的推理，无法据此还原其全部内部计算。

### DeepSeek-R1-Distill 的公开实验

DeepSeek-R1 报告附录 B.3.3 和 F [[6]](#ref-6) 给出了一条可追踪的数据路径。约 60 万条推理相关样本经过多次生成、正确性判断和可读性过滤，另有约 20 万条写作、事实问答等非推理样本，其中复用了部分 DeepSeek-V3 数据。将这约 80 万条样本用于微调 Qwen 和 Llama 系列，得到 1.5B、7B、8B、14B、32B 和 70B 等 Dense 学生。报告中的这组蒸馏模型采用 SFT，未在蒸馏后继续做 RL。

下面摘录报告附录中 32B 对照的数据 [[6]](#ref-6)，三个模型依次为 QwQ-32B-Preview、Qwen2.5-32B-Zero 和 DeepSeek-R1-Distill-Qwen-32B，成绩均为百分数。pass@1 衡量单次生成的成功率，cons@64 使用 64 个候选的共识答案。后者增加推理预算，横向比较要固定同一行。

| 评测与指标 | QwQ 预览版 | Zero | R1 蒸馏版 |
|---|---:|---:|---:|
| AIME 2024 pass@1 | 50.0 | 47.0 | 72.6 |
| AIME 2024 cons@64 | 60.0 | 60.0 | 83.3 |
| MATH-500 pass@1 | 90.6 | 91.6 | 94.3 |
| GPQA Diamond pass@1 | 54.5 | 55.0 | 62.1 |
| LiveCodeBench pass@1 | 41.9 | 40.2 | 57.2 |

在 AIME 2024 上，蒸馏学生相对 Zero 的单次成绩高 25.6 个百分点，在 MATH-500 上差距为 2.7 个百分点。前者说明高质量示范能帮助学生进入原先很难靠探索找到的解题路径。两个任务的差距不同，也提醒我们要分任务看收益。这组对照没有固定教师训练投入、数据生产成本和学生探索预算，无法据此判定任意预算下蒸馏都比 RL 划算。

## On-Policy Distillation 与分布偏移

即便教师示范全对，学生部署后仍要接着自己写下的内容往下走。离线损失低，只说明学生擅长在训练集出现过的前缀上续写。一旦前缀发生变化，应该把监督送到哪里？

### 学生在哪一步离开了示范

@fig-policy 上半部分的教师从 $A$ 走到 $B$。学生走到 $B'$ 后，直接拿原来的 $C$ 当标签可能已经不合适。回到开头的代码例子，若任务要求遍历全部零基下标，写下 `range(1,` 之后，即使补上 `n+1)` 也会遗漏 0 并访问越界。教师可以在下一段建议改写循环。若输出格式不允许回退，当前轨迹可能已经无法挽救。

![固定教师轨迹与学生实际前缀上的教师评分](images/policy.png){#fig-policy}

训练时持续接触示范、推理时接触自身历史，这种暴露差异称为 Exposure Bias。它引起的状态分布偏移（Distribution Shift）可以用一个两状态模型量化。设处在正常状态时每步以概率 $e$ 偏离，偏离后以概率 $r$ 恢复。令 $u_t$ 是走完 $t$ 步后仍在偏离状态的概率，从 $u_0=0$ 开始，

$$
\begin{gathered}u_{t+1}=(1-u_t)e+u_t(1-r),\\
u_t=\frac{e}{e+r}\left[1-(1-e-r)^t\right].\end{gathered}
$$

“曾经偏离”的概率则是 $1-(1-e)^t$。默认每步偏离率 5%、恢复率 20%，走 32 步，约 80.63% 的轨迹曾经偏离，当前仍偏离的约为 20%。橙线与蓝线的间距对应已经恢复的样本。把恢复率调成零，观察两条线如何重合。

<iframe src="images/shift.html" title="前缀偏移与混合采样" style="width:100%;height:740px;border:0"></iframe>

把学生采样占比从一半提高到全部，绿色曲线从约 10% 升到约 20%。变的是训练能覆盖多少偏离状态。仿真没有让 $e,r$ 随优化更新，因此不能把绿线读作训练后的错误率。真实系统要另外测量学生能否从错误前缀恢复，以及偏离是否只是换了一种正确表达。

### 轨迹来自谁，损失就在哪里计算

固定输入分布 $\rho$，令 $x\sim\rho$，再按 $y\sim\mu(\cdot\mid x)$ 采样，用 $D$ 决定同一前缀上的比较方式。把两者分开，便得到 GKD（Generalized Knowledge Distillation） [[7]](#ref-7) 采用的一类目标。

$$
\begin{gathered}\mathcal L(\mu,D)=\mathbb E_{x,y}\\
\left[\sum_{t=1}^{L}D\big(p_T(\cdot\mid s_t),p_\theta(\cdot\mid s_t)\big)\right].\end{gathered}
$$

固定人工答案或教师轨迹得到 Off-Policy 训练。令 $\mu=p_{\theta_{\rm old}}$，每轮先采当前学生再立即更新，就得到 On-Policy 蒸馏。混合方式可以对每条样本抛一次硬币，以概率 $\gamma$ 采用学生轨迹，否则使用固定数据。GKD 的算法把采样结果当作常量，在这些前缀上反传散度梯度。训练中也可按长度取均值，这会改变长短样本的权重。

这里有一个容易混淆的等式。把教师和学生的序列概率都按自回归方式展开，再对下一个词取条件期望，得到 KL 的链式法则。

$$
\begin{gathered}D_{\rm KL}(p_T(y\mid x)\Vert p_\theta(y\mid x))\\
=\mathbb E_{p_T}\sum_t D_{\rm KL}\big(p_T(\cdot\mid s_t)\Vert p_\theta(\cdot\mid s_t)\big).\end{gathered}
$$

反转左右两方时，外层期望也要改成学生分布。因此在学生轨迹上算前向 KL 是合理的局部教学目标，但通常不等于序列前向 KL。MiniLLM 从序列反向 KL 出发 [[8]](#ref-8)，定义 $r_t=\log p_T(y_t\mid s_t)-\log p_\theta(y_t\mid s_t)$，则 $-D_{\rm KL}(p_\theta\Vert p_T)=\mathbb E_{p_\theta}\sum_t r_t$。在支持集固定、教师冻结时，显式求导产生的额外得分函数期望为零，按因果性去掉过去回报后得到

$$
\nabla_\theta(-D_{\rm KL})=\mathbb E_{p_\theta}
\sum_t\nabla_\theta\log p_\theta(y_t\mid s_t)
\left(\sum_{j\ge t}r_j\right).
$$

当前词会改变后续访问哪些状态，所以梯度中有未来的概率比。MiniLLM 进一步采用单步分解、教师混合采样和长度归一化等办法控制方差。只对固定前缀上的局部 KL 反传，会省去通过轨迹分布产生的这一部分梯度。两种方法即便都使用学生样本，更新也会不同。

### 一次在线蒸馏更新

学生先自回归生成，再把整条序列交给教师做一次因果前向。教师能并行给每个前缀打分，无须按学生走过的路线重新逐词生成。下面的 PyTorch 函数实现同词表、同模板、右填充条件下的局部前向 KL。`response` 标识要学习的目标词，包含有效结束符，排除提示、工具返回与填充。传入的 `ids` 已经由采样器生成。

```python
import torch
import torch.nn.functional as F

def token_kd(student, teacher, ids, attention, response, tau=1.0):
    if tau <= 0:
        raise ValueError("temperature must be positive")
    keep = response[:, 1:].bool() & attention[:, 1:].bool()
    keep = keep & attention[:, :-1].bool()
    if not keep.any():
        raise ValueError("no supervised next token")

    def scores(model):
        logits = model(input_ids=ids, attention_mask=attention,
                       use_cache=False).logits
        return F.log_softmax(logits[:, :-1][keep].float() / tau, dim=-1)

    with torch.no_grad():
        log_teacher = scores(teacher)
    log_student = scores(student)
    return tau**2 * F.kl_div(log_student, log_teacher,
                             log_target=True, reduction="batchmean")
```

调用前将独立教师设为 `eval()`。第 $t-1$ 行预测第 $t$ 个词，两个切片相差一位。布尔索引把有效位置展成 $[N_{\rm sup},V]$，此时 `batchmean` 的分母才是监督词数。若直接传入三维张量，分母会变成序列条数。可以先用同一个确定性模型跑两遍，检查 KL 接近零，再故意换掉一行预测检查掩码。这个教学实现会物化完整 Logits 和 FP32 临时量，大词表需要沿位置分块或在分片上归约。

@fig-gkd 把摘要、翻译和数学推理并排放在一起。横轴是三个学生规模，绿色星号表示在线 GKD。右图的数学推理允许使用计算器，纵轴与左边的 ROUGE-2、中间的 BLEU 各不相同。看同一面板内同一规模的垂直差距，才能判断更换监督方式带来的收益。

![三个模型规模下的四种训练方法，Agarwal 等，图 1 [[7]](#ref-7)](images/gkd.svg){#fig-gkd}

GKD 论文附录 [[7]](#ref-7) 的摘要实验中，贪心评测时教师 ROUGE-2 为 22，蒸馏前 T5-small、base、large 分别为 13.4、17.9、19.6。作者观察到在线与混合策略优于只用固定监督的变体，几种在线散度的差距较小。生产时还要检查采样器与训练器是否使用同一版本的学生，记录解码温度、截断和权重滞后。NeMo RL [[9]](#ref-9) 将在线蒸馏作为单独训练流程提供。对于多轮 Agent，教师评分还必须匹配每次工具调用时已经可见的历史，不能提前泄露下一轮观察。

## 多教师蒸馏与模型自我改进

让一个通用助手处理数学题、写代码、读图和操作工具，很难保证同一个教师在每种任务上都可靠。训练系统可以为不同问题寻找不同教师，也可以让同一个模型在获得补充材料后重新判断。

### 多教师如何监督同一条学生轨迹

在 @fig-routing 中，数学与代码教师可以分别负责证明和实现。若题目要求“读图后编程求交点”，路由器还要决定谁能看到原图、谁来验证坐标、谁来检查程序。图中的四个教师是任务角色，选择学生时要为需要的模态接上相应编码器。这里的 Teacher Routing 选择监督来源，与 MoE 层内为某个 Token 选择 FFN 专家分属两个层次。

![专业教师通过任务选择、分布对齐与冲突处理共同指导学生](images/routing.png){#fig-routing width=82%}

设 $d_\theta$ 为学生访问状态的分布，$w_k(s)\ge0$ 且 $\sum_k w_k(s)=1$。在共享事件空间上，多教师在线蒸馏（MOPD）可以写成

$$
\mathcal L_{\rm multi}=\mathbb E_{s\sim d_\theta}
\sum_{k=1}^{K}w_k(s)D\big(p_{T_k}(\cdot\mid s),p_\theta(\cdot\mid s)\big).
$$

若只有一个权重为 1，系统只需访问被选中的教师。若每个教师都给出分布，融合规则取决于散度。记 $p_k=p_{T_k}$、$q=p_\theta$、$\bar p=\sum_k w_kp_k$。固定权重时，在对数中插入 $\bar p$ 可以把前向 KL 拆成

$$
\sum_k w_kD_{\rm KL}(p_k\Vert q)
=D_{\rm KL}(\bar p\Vert q)+\sum_k w_kD_{\rm KL}(p_k\Vert\bar p).
$$

第二项与学生无关，衡量教师之间的分歧。即使学生精确学到混合分布，原损失也可能很高。反向 KL 则会把 $\sum_k w_k\log p_k$ 放进目标，归一化后对应 $\prod_k p_k^{w_k}$。例如两个等权教师对一个动作的概率分别为 0.99 和 0.5，算术平均为 0.745，几何合并后约为 0.909。若某教师因看不到图像而对正确动作给出接近零的概率，几何合并可能压掉正确答案。路由前应先检查信息是否齐全，再谈置信度。

MiMo-V2-Flash 技术报告 [[10]](#ref-10) 把专门训练的教师提供的逐词信号与可验证的最终结果奖励放在同一个后训练阶段。这可以处理“程序写法有多种，测试结果有硬约束”的情况。NVIDIA 的 Nemotron 3.5 Super 训练说明 [[11]](#ref-11) 则把 Agentic、Reasoning、Alignment、Vision 等专长与两阶段 MOPD 放在混合架构视觉语言模型的训练流程中。公开配方列出了未公开的数据和组件，读者可以核对训练阶段，不能由此假定完整结果可直接复现。

工程上需要同时看每个任务的路由比例和迁移前后的能力变化。假设每个教师只服务四分之一的请求，按题路由平均每题评分一次，四路全评要四次。前者若常驻四套权重，容量仍然没有减少。可以只对路由不确定的题目追加第二位教师，记录分歧和验证通过率，并在训练中回放旧任务，防止高频领域逐渐挤掉低频技能。

### 同一个模型为什么能教自己

离线自蒸馏可以先让旧检查点生成多种答案，验证后把成功样本交给下一轮训练。这里的改进信息来自搜索与选择。若从完全相同的模型无偏采样，在相同条件下立刻学习，期望得分梯度 $\sum_y p_\theta(y)\nabla_\theta\log p_\theta(y)=\nabla_\theta 1=0$。只靠重复采样没有指明应往哪里改进。

@fig-self 让两条分支看到不同的信息。学生先答题，教师带着参考解法 $z$ 阅读学生已经写下的前缀。两条分支对下一词的判断可以不同，即使底层权重相同。On-Policy Self-Distillation（OPSD） [[12]](#ref-12) 利用这种条件差异。

![同一基础模型在普通上下文与特权上下文中的两次前向](images/self.png){#fig-self width=83%}

$$
\begin{aligned}
p_S&=p_\theta(\cdot\mid x,y_{<t}),\\
p_T&=\operatorname{sg}\left[p_{\bar\theta}(\cdot\mid x,z,y_{<t})\right],\\
\mathcal L_{\rm self}&=\mathbb E_{y\sim p_\theta}\sum_t D(p_T,p_S).
\end{aligned}
$$

教师可以是停止梯度的共享分支，或单独维护的检查点。额外提示改变了位置编号，计算损失时要按回答中的相对位置取出分布。若把整条提示直接逐行对齐，很可能在拿学生的答案预测去匹配教师对参考材料的预测。训练结束要去掉 $z$ 再评测，否则测到的依然是带提示解题的能力。

SDFT [[13]](#ref-13) 让教师在上下文中看到示范，在学生自己的轨迹上提供反馈，用于持续学习。Privileged Information Distillation [[14]](#ref-14) 进一步研究训练期特有信息能迁移到什么程度。设 $z$ 是掷骰子后才揭晓的点数，$x$ 与点数独立。即使教师次次预测正确，最小化期望前向 KL 的学生也只能学到 $\mathbb E_{z\mid x}p_T(\cdot\mid x,z)$。提示若补充的是可复用的解法，就有机会泛化。若它只泄露独立随机结果，部署时仍无法预测这一次的点数。

### 把环境报错变成逐词反馈

@fig-feedback 左边的环境只告诉模型答案得了多少分，右边还可以返回测试失败的具体原因。SDPO（Self-Distillation Policy Optimization） [[15]](#ref-15) 让看到反馈的模型重新评估刚才的回答。例如“期望 5 次循环，实际执行 6 次”能把教师注意力引向边界条件。

![标量奖励与可读反馈的区别，Hübotter 等，图 2 [[15]](#ref-15)](images/feedback.png){#fig-feedback}

再看 @fig-credit 的加号。上方同一条失败序列的各个已采样词共享负向信号。下方教师读过反馈后，对 `+` 的评价与对前面 `range` 的评价不同，还能指出这个位置有哪些更好的候选。这解释了在代码问题上，反馈文本为什么可能比单个通过标志更有用。

![循环上界错误的信用分配，Hübotter 等，图 9 [[15]](#ref-15)](images/credit.png){#fig-credit width=78%}

这种局部信号能否减少采样，要看相同生成预算下的学习曲线。@fig-accuracy 横轴为累计生成次数，纵轴为准确率。在 Qwen3-8B 的 LiveCodeBench v6 实验中 [[15]](#ref-15)，绿色 SDPO 曲线约在 5,000 次生成时接近蓝色 GRPO 在 20,000 次附近的成绩。阴影表示三个随机种子的标准差，灰线是外部模型参照。

![相同代码任务上的生成预算与准确率，Hübotter 等，图 1 [[15]](#ref-15)](images/accuracy.svg){#fig-accuracy width=70%}

这里的约四倍差距用生成次数衡量。每轮多了一次带反馈的前向，耗时要另算。若报错不完整、测试覆盖率低，教师也可能过度惩罚正确的替代方案。持续训练时可以固定旧任务留出集，同步追踪新任务通过率、旧任务相对初始点的下降以及多次采样得到的不同成功解法数。只看新任务平均分会漏掉遗忘与多样性退化。

## 跨架构与多模态能力迁移

跨架构蒸馏要先找到双方都能表达的对象。两个模型可以用完全不同的计算图写出同一段程序，一幅图也可以用区域、语义向量或文字描述来表示。能否逐项比较，取决于每一项在两边是否指向同一件事。

### 从 Dense、MoE 到混合架构

@fig-transfer 第一行中，MoE 教师通过不同的专家路径产生一个词表分布，Dense 学生可以直接拟合路由完成后的预测。学生无须复现专家编号。反过来，Dense 教师能给 MoE 学生提供行为目标，却没有告诉它如何把问题分给各个专家，仍需单独检查负载与专家利用率。

![不同模型之间可传递的输出、特征和生成轨迹](images/transfer.png){#fig-transfer width=84%}

MoE 到 MoE 也不能默认同编号专家功能一致。把专家和路由器输出一起做相同置换，模型行为可以完全不变。若确实希望迁移专家专长，可以先在共同样本上比较各专家的响应或路由共现，再决定分组映射。Transformer 到混合架构时，递归状态没有与注意力矩阵逐项对应的轴，适合从块边界表示或最终序列入手。

| 迁移方向 | 优先对齐 | 部署时需要复核的收益 |
|---|---|---|
| Dense → Dense | 下一词分布、推理轨迹 | 缩小层数或宽度后吞吐如何变化 |
| MoE → Dense | 聚合后行为、专业任务结果 | 减少专家通信后计算量是否上升 |
| Dense → MoE | 通用能力与指令行为 | 激活规模与路由开销能否平衡 |
| MoE → MoE | 整体预测、映射后的专家响应 | 专家规模、热点与跨卡通信 |
| Transformer → Hybrid | 块输出、长序列行为 | 缓存减少后远距离检索是否退化 |
| VLM → VLM | 区域特征、图文语义、定位结果 | 视觉 Token 减少后小目标是否消失 |
| Diffusion / Flow | 多步端点、状态映射或分布 | 每次生成调用多少次网络 |

### Tokenizer 不同时，先对齐事件

假设教师把 `playing` 切成 `play` 和 `ing`，学生把它视为一个词。即便两个词表一样大，索引相同也可能代表不同文本。若教师词表 128K、学生 150K，补零只能补齐形状。更稳妥的黑盒方案是保存原文，用学生的 Tokenizer 重新编码，再检查特殊符号、空白、Unicode 规范化和聊天模板。

若能访问两边的分数，可以在共同文本边界上比较。设教师沿指定切分给出 0.6 和 0.5，学生对整词给出 0.25。两边路径对数似然之差是 $\log 0.6+\log 0.5-\log 0.25=\log 1.2$。教师的第二项必须以 `play` 为条件。若存在多种能解码成同一字符串的路径，严格的字符串概率还要把路径概率相加。

Universal Logit Distillation（ULD） [[16]](#ref-16) 在对齐的位置上比较排序后的概率质量，可以在较短向量末尾补零，免去逐词建立字典。它能约束分布的集中程度，却无法单靠排序区分两个概率互换的词。若有可靠的公共词表映射，可以把落入同一事件的概率相加，另留未映射质量。Approximate Likelihood Matching（ALM） [[17]](#ref-17) 则利用共同边界之间的文本片段构造似然匹配，并结合表示对齐。两条技术路线保留的信息不同，测试时应增加罕见符号、数值和多语言边界样本。

### 视觉特征和行为可以分开迁移

假设教师使用 $32\times32$ 个图像块，学生只用 $16\times16$ 个。若两者看的是同一裁剪区域，可以在每个 $2\times2$ 邻域内池化教师特征，得到 256 个对应位置，再投影学生通道。若教师看的是整页，学生看到的却是局部切片，就要先把坐标变换回原图。直接按序号比较可能把页眉对齐到表格正文。

对一层宽度为 1,024 的 BF16 教师特征，原始缓存每图 $1024\times1024\times2=2$ MiB。先池化再缓存，每图只需 0.5 MiB。一百万张图、四个监督层，原始数据约 8.39 TB，池化后约 2.10 TB。代价是同一格里两行小字可能混在一起。可以同时蒸馏整图与文本的相似度、局部框坐标和最终回答，再用遮挡证据区域的测试确认学生确实在看图。

### 压缩生成过程，学生一次要走多远

@fig-steps 的蓝色路径从噪声到样本走了八次，绿色路径只走两次。竖虚线标记共同时间点。即使每次调用的网络同样大，减少串行调用也能缩短关键路径。Progressive Distillation [[18]](#ref-18) 先教学生一步近似教师两步，再把学生作为下一轮教师，如此逐轮减半。

![多步教师与少步学生的生成端点](images/steps.png){#fig-steps}

令 $F^T_{t\to u}$ 表示一次确定性采样更新，$t>u>v$。训练目标可以直接比较 $F^S_{t\to v}(x_t)$ 与 $F^T_{u\to v}(F^T_{t\to u}(x_t))$。Consistency Distillation [[19]](#ref-19) 学习把同一概率流 ODE 轨迹上的不同状态映射到共同端点，并在低噪声边界约束映射接近恒等。Distribution Matching Distillation（DMD） [[20]](#ref-20) 从生成分布入手，用真实目标与当前生成器在加噪空间中的分数估计之差指导更新。DMD2 [[21]](#ref-21) 改进了估计器与生成器的更新节奏，引入对抗训练，并处理多步推理中学生会遇到自身输出的问题。

对 Flow Matching 的速度场，$x_{t+h}=x_t+\int_t^{t+h}v(x_s,s)\,ds$。步长增加后，左端点速度乘以步长未必接近这段积分。可以用教师轨迹的割线速度 $(x_{t+h}-x_t)/h$ 监督学生，也可以像 Rectified Flow [[22]](#ref-22) 的再流化过程那样重新配对起终点，使路径更直、更容易少步积分。

下面用正向时间 $t\in[0,1]$、$x_0=1$、$\dot x=-\lambda x$ 做可精确核算的例子。教师用 32 步显式 Euler，终值 $T=(1-\lambda/32)^{32}$。学生直接减到 $n$ 步得到 $(1-\lambda/n)^n$。若学会每步乘 $T^{1/n}$，就能匹配教师端点。默认 $\lambda=1,n=2$ 时，直接减步得 0.25，教师约为 0.3621，连续真解约为 0.3679。

<iframe src="images/flow.html" title="少步映射、轨迹误差与生成延迟" style="width:100%;height:980px;border:0"></iframe>

上面的两排色块分别表示教师和学生的网络调用。固定开销 40 ms、每步 20 ms 时，耗时从 680 ms 降到 80 ms，这个延迟模型给出的加速比为 8.5。调高固定开销，收益会继续收窄。这个线性例子有解析映射，真实图像生成还要检验不同提示与噪声下的保真度和多样性，不能从端点误差推断图像质量。

## 知识蒸馏的计算、存储与系统代价

教师每给出一个训练信号，都要经过生成或评分、保存或传输、学生更新中的若干环节。一次性投入发生在训练侧，节省则在部署后按请求逐次累积。要决定值不值得蒸馏，先沿着一条样本数清每个环节做了多少次工作。

### 三条数据路径与三种 Token 计数

@fig-paths 的第一条路径把自回归生成放在数据生产阶段。第二条允许教师并行读入已有序列，代价转移到 Logit Cache。第三条中，学生更新后要重新生成轨迹，旧缓存只对旧前缀有效。自蒸馏能共享权重，但带额外上下文的评分前向仍要执行。

![离线序列蒸馏、离线 Logit 蒸馏和在线蒸馏的执行路径](images/paths.png){#fig-paths}

假设有 $M$ 个问题，每题提示长 $P$，生成 $G$ 条长度为 $L$ 的候选，平均保留比例 $a$，保留序列中参与损失的位置占回答的比例为 $f$。忽略取整和长度差异，则

$$
\begin{gathered}N_{\rm gen}=MGL,\quad N_{\rm sup}=MGaLf,\\
N_{\rm train}=EMGa(P+L).\end{gathered}
$$

$E$ 是学生训练轮数。提示通常没有直接标签，却参与训练前向，也通过后续位置接收梯度。如果先过滤再评分且逐条重算提示，教师评分处理 $MGa(P+L)$ 个位置；若先评分再过滤，就要去掉因子 $a$。生成时同题共享提示 KV 可以把提示预填充从 $MGP$ 降到 $MP$，并不会减少实际生成的 $MGL$ 个词。

取 10 万题、每题 4 条、提示 500 词、回答 2,500 词，保留一半且所有回答位置都受监督。生成了 10 亿个 Token，能缓存的有效监督为 5 亿个，训练两轮实际处理 12 亿个位置。若把三者都写成“十亿 Token”，教师生成、缓存和训练的估算就会分别落在不同的误差上。

### 256 TB 是怎么来的

下面单独把监督量固定为 $N=10^9$，词表大小按十进制取 $V=128000$。每个 BF16 分数 2 B，每个 Token ID 4 B。一行完整 Logits 就有 $128000\times2=256000$ B。只留 Top-$K$ 时，每个候选必须同时保留分数和索引。

$$
S_{\rm full}=2NV,\qquad S_K=6NK,\qquad S_{\rm seq}=4N.
$$

默认 $K=64$，三种数据分别为 256 TB、384 GB 和 4 GB。Top-64 相对全量缩小约 666.7 倍，但仍是单个序列 ID 的 96 倍。这里比较的是监督载荷，未计提示、位置索引、文件封装或额外归一化信息。实际使用稀疏分数还要保留能重建前缀的序列。

设某位置保留集合 $A$ 的教师概率质量为 $m$。如果只保存原始候选 Logits，再在子集内做 softmax，得到的是条件概率 $p_i/m$。当 $m=0.6$，所有保留项都会放大到原来的 1.67 倍。若另存全量 log-sum-exp，就能在相同温度下恢复候选的绝对概率，将尾部合并为一个事件。记学生保留质量为 $n=\sum_{i\in A}q_i$，则

$$
D_{\rm coarse}=\sum_{i\in A}p_i\log\frac{p_i}{q_i}
+(1-m)\log\frac{1-m}{1-n}.
$$

完整前向 KL 与它的差正好是 $(1-m)D_{\rm KL}(p_{\bar A}\Vert q_{\bar A})$，这里尾部两个分布都在补集内归一化。它说明丢失了哪些信息。每行多存一个 FP32 归一化量只增加 4 GB，却能保留尾部总量。若改变温度，原先的归一化量通常不再适用。

### 什么时候读取缓存比重新评分快

设每个监督位置的记录为 $b$ 字节，端到端有效带宽为 $B$ B/s，教师实际每秒能处理 $R$ 个监督位置，提示开销已摊入 $R$。不考虑流水重叠，读取一轮耗时 $Nb/B$，重算耗时 $N/R$。两者相等时 $B_*=bR$。这条边界也适用于跨设备传输，只要用实测有效带宽代替链路标称值。

下方保留 10 亿监督 Token、128K 词表与 Top-64 的工作点。默认每秒评分 10 万个位置、有效带宽 25 GB/s。全量读取约需 10,240 秒，重新评分约需 10,000 秒，等时带宽为 25.6 GB/s。Top-64 只需 15.36 秒，但监督信息也变了。第一幅曲线看 $K$ 如何改变容量，第二幅用对数纵轴观察带宽如何改变耗时。

<iframe src="images/cache.html" title="蒸馏数据存储、带宽与重算边界" style="width:100%;height:1150px;border:0"></iframe>

把教师切到 LLMSys-50B，完整缓存变为 496.64 TB，切到 LLMSys-500B-A40 则为 262.144 TB。评分速度保持不变是为了单独观察词表影响。切回教学例，若原始缓存尚未生成，离线方案还要先支付一次评分和写入。设写带宽为 $B_w$、读带宽为 $B_r$，独立建库后读 $E$ 轮，比每轮重算更快的条件为

$$
E\left(\frac1R-\frac{b}{B_r}\right)>\frac1R+\frac{b}{B_w}.
$$

括号若非正，再多轮次也无法抵销建库时间。若首轮训练顺便写出缓存，左边应按后续 $E-1$ 轮节省计算，右边只计写入。在线轨迹每轮变化，必须先确认命中的是相同上下文、模板、教师版本和温度，才能使用这笔复用收益。

### Dense 和 MoE 教师的算力与容量

先用模型名的取整预算做数量级判断。把一次乘加算作两次浮点操作，令 $P_{\rm active}$ 近似为每个位置参与矩阵乘的参数量，$N$ 为该阶段处理的位置数。前向约 $2P_{\rm active}N$，训练还要计算输入梯度和权重梯度，合计约 $6P_{\rm active}N$。BF16 权重容量则由总参数决定。

| 取整的主干预算 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---:|---:|
| 总量 / 每 Token 激活 | 50B / 50B | 500B / 40B |
| BF16 主干权重 | 100 GB | 1,000 GB |
| 单位置近似前向 | 100 GFLOPs | 80 GFLOPs |
| 十亿位置近似前向 | 100 EFLOPs | 80 EFLOPs |
| 十亿位置近似训练 | 300 EFLOPs | 240 EFLOPs |

这组数便于估量资源。具体到全书 V1.2 冻结模型，名称只代表主干预算。两者都另外配置了 80B 参数的 N-gram 表。下表按仓库 `model-spec.md` 的标准配置计算，容量用十进制，均为教学模型。

| 冻结规格 | LLMSys-50B Dense | LLMSys-500B-A40 MoE |
|---|---:|---:|
| 主干总参数 | 50,416,609,280 | 501,384,950,784 |
| 主干激活参数 | 50,416,609,280 | 39,340,422,144 |
| 层数 / 隐藏宽度 | 64 / 6,144 | 48 / 6,144 |
| 词表 | 248,320 | 131,072 |
| BF16 主干 | 100.83 GB | 1,002.77 GB |
| 含查找表的 BF16 权重 | 260.83 GB | 1,162.77 GB |

80B 表默认在主机内存中，单次查四行、每行 512 个 BF16 元素，有效载荷 4,096 B。它增加 160 GB 容量，不能按每个位置遍历 80B 参数计乘加。输入 Embedding 同样按行查找。若只在 $N_s$ 个位置计算 LM Head，令 $P_m$ 为去掉输入表、输出头和非矩阵参数后参与乘法的激活权重，则更细的主项为 $2NP_m+2N_s dV$。例如 Dense 每少算一行输出头，约减少 $2\times6144\times248320\approx3.05$ GFLOPs。

MoE 的 256 个路由专家每次选 16 个，另有一个共享专家。某个位置只用到少数权重，一批不同的词却可能访问大部分专家。实际教师服务还要计入专家交换、负载偏斜、DSA 索引和 KV Cache。Dense 的 GDN 与 GQA 也有不同的序列计算。两边的长上下文注意力、视觉编码、缓存读写、优化器和重计算均未纳入上面的主项。因而 80 与 100 GFLOPs 的比较无法给出两台服务的延迟排序。

再看一次完整的在线更新。沿用取整口径，假设 MoE 教师与 Dense 学生各自处理十亿个位置，学生先生成再训练一次，三项分别约为 100、80、300 EFLOPs，总计约 480 EFLOPs。若四位同规模教师全评，评分升到 320 EFLOPs，总计约 720 EFLOPs。这个比较固定双方各自的工作量。真实的两套冻结词表不同，不能直接交换 Logits 做逐词 KL，需用前述文本对齐方法并分别实测分词长度。

### 蒸馏与强化学习共用哪些资源

离线序列 KD 可以把数据生产分摊到多个学生，On-Policy KD 与 RLVR 则都需要不断采样。二者都可能受长回答拖累，区别在于学生答完后需要启动的服务，以及服务返回什么。

| 维度 | Offline KD | On-Policy KD | RLVR |
|---|---|---|---|
| 学生在线生成 | 可省略 | 需要 | 需要 |
| 教师 | 建库时生成或评分 | 按当前前缀评分 | 可省略 |
| 环境或验证器 | 可选筛选 | 可追加反馈 | 提供可验证结果 |
| 监督信号 | 序列、特征或缓存分布 | 逐词分布或概率比 | 任务奖励与优势 |
| 主要压力 | 数据生产、容量、反复读取 | 学生生成、教师评分、更新 | 多候选生成、执行与验证 |
| 优化目标 | 拟合给定示范 | 学生状态下迁移能力 | 提高任务回报 |

同样的代码题，RLVR 可以奖励任何通过测试的实现，教师分布还会偏好某种实现习惯。若需要同时利用这两种信号，可以最小化 $\mathcal L_{\rm total}=\mathcal L_{\rm RL}+\lambda\mathcal L_{\rm KD}$，其中 RL 项按最小化约定取负回报或策略损失。应先统一按序列还是按有效 Token 归一化，否则回答变长就可能悄悄改变两项的相对权重。

@fig-timing [[15]](#ref-15) 把前面 SDPO 的样本效率换到时间维度。深色部分排除代码环境，加入教师评分等工作后单步时间增加 17.1%。浅色延伸到包含环境的总时间，两组都要等待执行，增幅缩小到 5.8%。判断达到同一准确率需要多久，还要乘以对应的训练步数，并核对每步生成数和回答长度。

![是否计入代码执行环境对单步耗时的影响，Hübotter 等，图 5 [[15]](#ref-15)](images/timing.svg){#fig-timing width=58%}

最后把成本摊回部署。设新增数据、训练、验证成本为 $C_0$，达到相同质量门槛时教师和学生每个成功请求的成本分别为 $c_T,c_S$。若 $c_T>c_S$，回本请求数约为 $C_0/(c_T-c_S)$。假设新增成本 12 万元，每次成功请求从 0.08 元降到 0.02 元，需要约 200 万次。若学生每次先花 0.02 元，还有四分之一请求要回退到教师，平均成本就变为 0.04 元，门槛升到 300 万次。这里假设回退后全部成功，实际还要纳入重试、人工复核和更新周期。

## 总结与思考

回到开头的循环下标。教师写出 `range(n)`，学生就有了可学习的示范。要让学生识别自己写下的错误上界，需要把那个前缀送去评分。再把失败用例交给教师，原本只有“没有通过”的一次反馈就有机会定位到一个加号。每多获取一种信息，都对应一次具体的数据生产、传输或计算。

设计蒸馏方案时，可以先用授权文本建立基线，按任务观察学生在哪些状态失败。若错误来自很少见到的前缀，增加学生采样覆盖；若教师之间结论冲突，检查任务路由与事件对齐；若质量已达标，再比较缓存、重算与部署回本周期。第 5.3 节继续讨论数据合成和筛选，第 13.8 节展开教师资源池、异步流水线和分布式调度。


## 参考与引用

1. []{#ref-1}**企业报告** Anthropic，[Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks)，2026-02-23
2. []{#ref-2}**企业报告** Anthropic，[Countering misuse of AI: September 2026](https://www.anthropic.com/threat-intelligence-report-september-2026)，2026-09
3. []{#ref-3}**论文** Hinton、Vinyals、Dean，[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)，2015，arXiv:1503.02531
4. []{#ref-4}**论文** Kim、Rush，[Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)，EMNLP 2016，arXiv:1606.07947
5. []{#ref-5}**论文** Hsieh 等，[Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://arxiv.org/abs/2305.02301)，Findings of ACL 2023，arXiv:2305.02301
6. []{#ref-6}**技术报告** DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)，2025，arXiv:2501.12948
7. []{#ref-7}**论文** Agarwal 等，[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)，ICLR 2024，arXiv:2306.13649
8. []{#ref-8}**论文** Gu 等，[MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)，ICLR 2024，arXiv:2306.08543
9. []{#ref-9}**官方文档** NVIDIA，[On-policy Distillation](https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html)
10. []{#ref-10}**技术报告** Xiaomi-MiMo，[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)，2026，arXiv:2601.02780
11. []{#ref-11}**官方文档** NVIDIA，[Nemotron 3.5 Super Training Recipe](https://docs.nvidia.com/nemotron/latest/nemotron/super35/README.html)
12. []{#ref-12}**论文** Zhao 等，[Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)，2026，arXiv:2601.18734
13. []{#ref-13}**论文** Shenfeld 等，[Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897)，2026，arXiv:2601.19897
14. []{#ref-14}**论文** Penaloza 等，[Privileged Information Distillation for Language Models](https://arxiv.org/abs/2602.04942)，2026，arXiv:2602.04942
15. []{#ref-15}**论文** Hübotter 等，[Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802)，2026，arXiv:2601.20802
16. []{#ref-16}**论文** Boizard 等，[Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs](https://arxiv.org/abs/2402.12030)，2024，arXiv:2402.12030
17. []{#ref-17}**论文** Minixhofer、Ponti、Vulić，[Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching](https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html)，NeurIPS 2025
18. []{#ref-18}**论文** Salimans、Ho，[Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)，ICLR 2022，arXiv:2202.00512
19. []{#ref-19}**论文** Song 等，[Consistency Models](https://arxiv.org/abs/2303.01469)，ICML 2023，arXiv:2303.01469
20. []{#ref-20}**论文** Yin 等，[One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/abs/2311.18828)，CVPR 2024，arXiv:2311.18828
21. []{#ref-21}**论文** Yin 等，[Improved Distribution Matching Distillation for Fast Image Synthesis](https://arxiv.org/abs/2405.14867)，NeurIPS 2024，arXiv:2405.14867
22. []{#ref-22}**论文** Liu 等，[Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)，ICLR 2023，arXiv:2209.03003
