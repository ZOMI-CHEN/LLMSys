<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.2 监督微调与指令学习

把「50B 模型采用 BF16 存储，权重占多少显存？」交给预训练后的 Base Model，它可能给出答案，也可能沿着已有文本继续列出几道问题。把同一个请求交给经过监督微调（Supervised Fine-Tuning，SFT）的模型，训练示范可以要求它先确定参数量与每个参数的字节数，再调用计算工具，最后报告结果和适用范围。若训练序列包含工具的返回值，模型还需要分清哪一段该自己生成，哪一段要等待环境提供。

从单轮回答到多轮工具调用，训练可以始终使用下一 token 预测。变化的是示范呈现给模型的历史、参与监督的位置、各位置的权重，以及处理这些历史所需的资源。@fig-sft-stages 中，两个蓝色 SFT 位置分别用于建立初始行为和学习筛选后的优质轨迹。教师供给与阶段回路用虚线表示，具体配方可以按任务组织。

![监督微调在现代 LLM 后训练流程中的位置](images/post-training-sft.png){#fig-sft-stages}

## 监督微调基本原理

预训练和 SFT 可以用同一个自回归模型实施。要理解两者怎样产生不同的输出行为，先看数据如何定义预测条件，再看训练时每个位置要预测什么。

### 条件化的自回归监督

自回归预训练以语料中的 token 为目标。在给定前缀下，模型学习语料中下一 token 的条件分布。继续预训练（Continued Pretraining，CPT）通常保留这一目标，调整领域、语种、上下文长度或语料混合。中训练（Mid-training）是按训练阶段命名的工程用语，常用于基础预训练与后训练之间的能力强化，实际目标取决于配方。SFT 从一个已有检查点开始，在指定上下文中优化目标示范的似然，数据通常有显式的指令、回答或动作边界。Instruct 与 Reasoning 模型的名称描述交付行为，具体训练路径可能包含多轮 SFT、RL 或蒸馏。

@fig-sft-objectives 上行从连续文本取下一 token 目标。下行把「请解释什么是 AI」作为条件前缀，用绿色标出回答监督。若把同一完整序列交给全序列语言建模，指令本身也会被预测。在回答监督的 SFT 配方中，只对回答段的预测计损失，指令仍供模型读取。

![连续文本的下一 token 监督与条件回答监督。方块表示文本片段，实际边界由 Tokenizer 决定](images/pretrain-sft-objectives.png){#fig-sft-objectives}

设训练集为 $\mathcal D=\{(x_i,y_i)\}_{i=1}^{N}$，$x_i$ 是指令及其上下文，$y_i$ 是示范输出，$\theta$ 是模型参数。按概率链式法则展开 $p_\theta(y\mid x)$，对训练集取经验平均，可得按样本累加的负对数似然。

$$
\begin{aligned}
p_\theta(y\mid x)&=\prod_{t=1}^{|y|}p_\theta(y_t\mid x,y_{<t}),\\
\mathcal L_{\rm SFT}(\theta)
&=-\mathbb E_{(x,y)\sim\mathcal D}\log p_\theta(y\mid x)\\
&=-\frac{1}{N}\sum_{i=1}^N\sum_{t=1}^{|y_i|}
   \log p_\theta(y_{i,t}\mid x_i,y_{i,<t}).
\end{aligned}
$$

训练时，示范中的真实 $y_{i,<t}$ 作为前缀，这就是 Teacher Forcing。例如要预测回答里的「GB」，训练用的是示范中的「100」，即使当前模型会采出「50」。因果 Attention 保证当前位置只能读取已知前缀，所有位置可以一次前向并行求值。若完整输入为 $u_0,\ldots,u_{L-1}$，从 $u_{t-1}$ 所在位置取得的 logits 预测 $u_t$。推理时则要把第 $t$ 步实际采出的 token 写回前缀，再算第 $t+1$ 步。早期单位写错后仍能否纠正，要用生成评测检查。

训练 step 先把示范渲染为序列并组 batch，再做前向、对齐 logits 与 labels、归约损失、反向传播和优化器更新。固定数据集上，用总监督 token 数替换 $N$ 只改变整集目标的整体尺度。实际 batch 和 microbatch 的有效长度各不相同，归一化要随真实分母一起计算。

### 指令遵循、能力激发与能力获取

Instruction Tuning 把多种任务转写成「用自然语言说明要求 → 生成对应输出」的共同接口。FLAN 将六十余个数据集按任务簇组织，训练时留出完整任务簇，再做零样本测试。例如用翻译、常识推理、情感分类等任务训练，再检查模型能否遵循自然语言推断指令。论文 Figure 1 展示了这一路径，任务簇留出使评测能测试跨任务迁移。InstructGPT 则用标注员示范训练初始 SFT 策略，再采样候选回答供偏好标注和后续训练。两项工作分别说明了 SFT 的多任务泛化设计和它在多阶段流程中的作用 [[1]](#ref-1) [[2]](#ref-2)。

LIMA 用 1,000 条精心组织的示范微调 65B 基座，在其开放式评测中观察到显著的回答行为变化，并提出表层对齐假设。这个结果支持一种解释：当基座已经会做某些任务时，少量示范就可能教会它何时以及如何调用已有能力。评估能力获取需要更严格的对照。比如比较基座在充分提示下是否已经会做显存换算，再检查微调后能否处理训练中留出的工具 schema、精度和量化分组组合。格式改善、已知能力更容易被引出，以及掌握新协议或求解程序，可以同时发生。随着基座增强，简单问答的边际收益可能缩小，新工具和新任务分布仍然需要示范 [[3]](#ref-3)。

示范可以来自人工，也可以由 LLM 生成。Self-Instruct 从少量种子扩展指令和对应实例，并筛除无效、重复或过于相似的样本。教师生成的文本作为硬目标时，学生只看到被选中的 token。若训练端读取教师的词表分布并最小化分布距离，则属于另一种监督接口 [[4]](#ref-4)。

## 指令学习与对话建模

单轮问答有一个明显的回答起点。多轮对话需要把角色、工具调用、工具结果及回合边界全部序列化，好让模型在正确的边界继续生成。

### 从记录结构到 Chat Template

一条 Prompt-Completion 记录显式划分前缀和完成段。Conversation Modeling 将历史保存为消息序列，常见角色是 System、User、Assistant 与 Tool。System 提供行为约束和可用工具信息，User 发出任务和补充条件，Assistant 写回复或动作，Tool 记录外部结果。结构化输出可以只是固定格式的文本，也可以经运行时解析为可执行的调用。两者可以共享训练目标，部署接口却有不同的验证责任。

| 数据组织 | 模型看到的条件 | 典型目标 |
|---|---|---|
| Instruction / Prompt-Completion | 指令、给定资料或示例 | 回答 |
| Conversation | 多轮历史，可能含 System 约束 | 一个或多个 Assistant 回复 |
| Structured Output | 指令、输出约束或 schema | JSON、代码等结构化 token |
| Tool Calling | 当前请求、工具定义 | 工具名、参数及调用定界符 |
| Multi-turn Tool Use | 已执行调用及匹配的返回值 | 后续动作、终止和回答 |

如 @fig-chat-template 所示，结构化记录本身没有模型可用的 token 边界。Chat Template 决定角色标记、回合分隔符以及工具声明与调用的文本布局。Tokenizer 再把完整渲染结果转换为 token IDs。底部绿色的 Call 与 Answer 都源自 Assistant，金色的 Tool 段由运行时回填。颜色同时标出了后续标注监督位置时需要保存的角色信息。

![从结构化消息经 Chat Template 和 Tokenizer 生成训练序列](images/chat-template-pipeline.png){#fig-chat-template}

角色标记可以是一个注册的特殊 token，也可以是多 token 文本。EOT 结束一条消息或回合，EOS 结束一段序列，两者在具体 tokenizer 中可能复用。工具调用结束后，运行时要截出调用，校验名称、参数及调用 ID，再执行并追加 Tool 消息。添加 Assistant 起始标记后，模型才进入下一次生成。训练完整消息通常不额外附加 generation prompt，推理则按具体模型模板在新增 Assistant 轮之前补齐需要的起始标记。若先渲染文本再单独分词，还要防止 tokenizer 重复插入模板已有的 BOS/EOS [[5]](#ref-5)。

### 一个显存问答的两个生成边界

用户问的是参数预算为 50B 的骨干。本例的工具是纯算术函数，接收参数个数和每个参数占用的 bytes，返回整数 bytes。下列片段用可读标签表示消息边界，真实协议的标记和字段名由模型与运行时定义。

```text
<System> 你是一名 LLM 系统工程师，可以调用计算工具。
<User> 50B 模型采用 BF16 存储，仅权重需要多少显存？
<Assistant> calculate({"parameters": 50000000000, "bytes": 2}) <EOT>
<Tool> 100000000000 bytes <EOT>
<Assistant> 仅权重约需 100 GB（约 93.13 GiB），另计缓存和运行时开销。 <EOT>
```

这里有两次生成边界。第一次从 User 消息之后开始，模型根据工具定义生成调用。第二次从 Tool 消息之后开始，模型读取返回值再组织回复。上面的完整序列可在一次因果前向中训练。线上执行需要等到调用结束、参数解析完成且工具已经返回，才有第二次生成所用的前缀。将工具返回值误写成 Assistant 文本，会给模型提供自行生成环境结果的示范。

工程上先对同一个样本做训练和服务的模板对照。检查去掉最后一条 Assistant 消息后，服务端生成前的 token IDs 是否与训练目标起点之前的 IDs 一致。工具调用结构、回合结束符、角色边界、模板版本与 tokenizer 版本要一起核对。组合分词有时会跨字符串拼接边界，因此监督 span 应从完整模板渲染的 token 位置得到。TRL 的 Assistant-only 路径借助模板标注生成区域，常见模板用 Jinja 的 `{% generation %}` 标记该区域 [[5]](#ref-5) [[6]](#ref-6)。

## 监督信号与损失优化

同一条渲染后的对话可以训练多种策略。Loss Mask 决定监督哪些目标位置，权重决定这些位置怎样参与梯度汇总，Attention 依赖则决定模型能用哪些上下文预测它们。

### 监督位置、移位与归一化

把第 $i$ 个完整训练序列记为 $u_i$，取目标位置 $t\ge 1$，令 $m_{i,t}\in\{0,1\}$ 为监督标记，$w_{i,t}\ge 0$ 为监督权重，$M=\sum_{i,t}m_{i,t}$ 为有效监督 token 数。在 $M>0$ 时，本节采用以下归一化。

$$
\mathcal L=-\frac{1}{M}\sum_i\sum_{t=1}^{|u_i|-1}
  m_{i,t}w_{i,t}\log p_\theta(u_{i,t}\mid u_{i,<t}).
$$

Full Sequence Loss 监督所有可作为段内目标的非 padding 位置。Completion-only Loss 监督数据记录的 completion 后缀，其边界来自 Prompt-Completion 对。Assistant-only Loss 依据模板标记的 Assistant 生成区域，可以覆盖多个不连续区间。显存示例若把 Call、Tool、Answer 都放进 completion，还需与 Assistant Mask 求交才能只学习 Call 和 Answer。若把前缀明确设为截至 Tool 消息的历史，Completion-only 就会退化为图中的 Final Answer-only。角色起始标记和 EOT 是否监督，要与服务端负责生成还是预填这些 token 的职责一致。

@fig-loss-positions 中的 1 和 0 是目标标签位置的标记。Assistant-only 行把 Call 和 Answer 置为 1。最后一行只学习 Answer，工具调用作为已有条件，因此这条样本的 loss 无法直接训练模型选择工具。系统段第一个 token 若缺少段内前驱，也要排除在 Full Sequence Loss 的实际目标之外。

![同一条工具对话的全序列监督、Assistant-only 和最终回答监督](images/sft-loss-masking.png){#fig-loss-positions}

Weighted SFT 可以给演算正确的步骤、关键参数或结束符分配权重，也可按样本质量给整条示范同一权重。若改用 $W=\sum m_{i,t}w_{i,t}$ 归一化，在权重固定或停止梯度时，整体缩放权重不改变该 batch 的梯度。按 $M$ 归一化则会保留这一整体缩放。若每条样本先按自己的监督长度平均，再对样本平均，也会改变长短回答的贡献。做梯度累积或跨 rank 汇总时，要先对齐总分子和总分母。例如两步分别有 200 和 800 个有效 token，按 token 等权时两步权重是 $0.2$ 和 $0.8$。直接平均两步的局部均值会采到另一套权重。整次更新的 $M=0$ 时应跳过更新，并检查截断或模板是否吞掉了目标。

### Attention 依赖与工程实现

Attention Mask 决定某个 query 能读哪些 key。Loss Mask 决定某个目标有没有直接梯度。在显存案例中，Answer 必须读到先前的 Tool 返回值，即使 Tool 段没有直接 loss。反向传播仍可从 Answer 的隐状态经过 Attention 路径到达 Tool 段的激活值，以及此前计算这些激活值的共享参数。因此 Mask 会改变投影损失的求和项。普通实现仍对所有输入位置计算模型主体。要缩减 LM Head 的工作量，须在词表投影之前实际挑选行，或采用能跳过未监督行的算子。

TRL v0.24.0 在 collator 中以输入 ID 初始化或接收 labels，将 padding 以及 completion/assistant mask 排除的位置置为 `-100`。预测移位由模型或 loss 路径实施，调用方不要先移一次再让模型移一次。Packing 时，除了对新段首的目标设 ignore，还需要让注意力内核按文档段隔离可见范围。仅重置 position ID 是否足够取决于底层内核如何读取边界。下面的实现显式先选目标行，再做稳定的 log-sum-exp，并可切换标准交叉熵和 DFT。配套例子检查 `Call, Answer, EOT` 三个有效目标 [[6]](#ref-6) [[7]](#ref-7)。

```python
def shifted_objective(logits, input_ids, supervise, *, dft=False):
    # logits: [batch, sequence, vocab]; this function owns the shift.
    labels = input_ids[:, 1:]
    mask = supervise[:, 1:].bool()
    rows = logits[:, :-1, :][mask].float()
    if rows.shape[0] == 0:
        raise ValueError("No supervised next-token targets")
    target = rows.gather(1, labels[mask].unsqueeze(1))
    log_p = target.squeeze(1) - rows.logsumexp(dim=1)
    weight = log_p.detach().exp() if dft else 1.0
    return -(weight * log_p).mean()
```

此处 `supervise` 定义在输入 token 时间轴上，已排除 padding 与分段首位，避免监督跨样本预测。代码接收已经计算好的 logits，所以先选行只节省后续 loss 的工作。要节省投影，应在同一 shift 规则下先从隐状态取行再调用 LM Head。可运行的最小校验见 [掩码与梯度算例](images/verify-sft-loss.py)。

### 从固定权重到动态权重

在一个监督位置，记正确 token 的索引为 $k$，第 $j$ 个 logit 为 $z_j$，softmax 概率为 $p_j$，简记 $p=p_k$。将标准交叉熵写成 $-z_k+\log\sum_j e^{z_j}$，对所有 logit 求导得到：

$$
\begin{aligned}
\frac{\partial(-\log p)}{\partial z_j}
&=p_j-\mathbf 1[j=k],\\
\frac{\partial\mathcal L}{\partial z_{i,t-1,j}}
&=\frac{m_{i,t}w_{i,t}}{M}\bigl(p_j-\mathbf 1[j=k]\bigr).
\end{aligned}
$$

上式把 $w$ 视为固定值或已经停止梯度。注意对概率 $p$ 求导的 $-1/p$ 与对目标 logit 求导的 $p-1$ 是不同坐标下的量。目标 logit 上的标准交叉熵梯度有界。对隐状态和参数的实际更新还取决于模型的 Jacobian、归约和优化器。

Dynamic Fine-Tuning（DFT）每次前向用当前模型的目标 token 概率作权重，但停止该权重的梯度。记停止梯度为 $\operatorname{sg}$，忽略共同的归一化因子，在单个已选目标上有：

$$
\begin{aligned}
\ell_{\rm DFT}&=-\operatorname{sg}(p)\log p,\\
\frac{\partial\ell_{\rm DFT}}{\partial z_j}
&=p\,(p_j-\mathbf 1[j=k])
=-\frac{\partial p}{\partial z_j}.
\end{aligned}
$$

若直接对 $-p\log p$ 两个因子都求导，则导数是 $-(1+\log p)\,\partial p/\partial z_j$，学习行为会变。DFT 论文从序列级的监督与奖励视角出发，并在实现中采用 token 级重加权。TRL 提供 `loss_type="dft"`。模型原本很难预测的 token，在 DFT 中相对标准 SFT 获得更小的局部梯度。难样本可能是噪声，也可能是模型尚未掌握的新技能，收益依赖基座与数据 [[8]](#ref-8) [[6]](#ref-6)。

下面的曲线以当前正确 token 概率 $p$ 为横轴，仅观察目标 logit 梯度绝对值。标准 SFT 的 $1-p$ 单调下降，DFT 的 $p(1-p)$ 在 $p=0.5$ 时取峰值 $0.25$，固定权重只把标准曲线乘一个常数。把 $p$ 调到 $0.05$ 可看到 $0.95$ 与 $0.0475$ 的差距。两条曲线在 $p\to1$ 时都趋近零。

<iframe src="images/sft-lab.html?mode=gradient" title="SFT、固定加权和 DFT 的局部梯度曲线" width="100%" height="650" style="display:block;border:0;" loading="lazy"></iframe>

Compatibility-Aware DFT 把调整延伸到样本层。它用模型对整条示范的似然构造随训练变化的兼容性，调节样本贡献，并研究对持续低兼容样本做延迟、低频改写。这里要区分「模型当前能否跟上示范」与「示范是否正确」。改变表达风格可能提高兼容性，也可能删掉原本要迁移的困难步骤。比较方法时需要分别检查新技能子集、训练外任务和原有能力 [[9]](#ref-9)。

## 推理与智能体监督学习

当输出从一句答案延伸为推理过程或环境动作时，训练序列里会出现新的边界。@fig-sft-evolution 把四种任务放在同一条演进线上。绿色块是模型生成的监督目标，金色块是运行时产生的环境反馈。最下面一行的动作 2 只有在读到观察后才有确定的决策条件。

![从回答监督、推理过程监督到工具调用和多步决策监督](images/sft-supervision-evolution.png){#fig-sft-evolution}

### 推理轨迹与冷启动

Reasoning SFT 把示范推理 $r$ 与最终回答 $y$ 一起写入目标。按顺序生成 $r$ 再生成 $y$ 时，联合似然分为：

$$
p_\theta(r,y\mid x)=p_\theta(r\mid x)p_\theta(y\mid x,r).
$$

两项分别展开为各自段的 token 损失。以显存题为例，轨迹可以先分别列出骨干参数与附加表，确定 BF16 占两个字节，然后换算为 GB 和 GiB。只监督结果「100 GB」时，模型没有收到关于如何选择参数范围、核对单位或说明排除项的直接示范。加入过程后，每个有效步骤都可被监督。若对全部 token 等权，数千 token 的 Long-CoT 也能在 batch 中压过很多短回答。可以分测步骤正确率、结果正确率和多余步骤，并用段权重调节不同目标的份额。终值匹配也可能来自两次互相抵消的单位错误，长度与正确性要分别检查。

Cold-start SFT 用一批可检查的轨迹建立初始策略，例如让模型熟悉推理格式、结束标记、核验和改正步骤。后续若做 RL，初始 rollout 就更可能落进能产生有效反馈的区域。DeepSeek-R1 在初次推理 RL 前用了冷启动示范，之后又用拒绝采样获取训练数据。R1-Zero 的路线则从基座直接做 RL。s1 在 Qwen2.5-32B-Instruct 上用 1,000 条筛选推理轨迹做 SFT，并另用推理时的预算控制改变输出长度，论文分别考察了数据筛选和测试时预算 [[10]](#ref-10) [[11]](#ref-11)。

@fig-deepseek-r1-stages 给出了原论文中的检查点和数据路径。左侧 R1-Zero 生成的轨迹经筛选与修正进入冷启动，中间的 Dev2 是首轮 RL 后的采样来源，右侧 Dev3 来自混合推理与非推理示范的 SFT。原图采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权 [[10]](#ref-10)。

![DeepSeek-R1 训练流程。Guo 等，Nature 2025，Figure 2，原图 [[10]](#ref-10)](images/deepseek-r1-training-figure-2.png){#fig-deepseek-r1-stages}

Qwen3 技术报告 Figure 1 展示了另一种阶段组织。旗舰模型的 Long-CoT Cold Start 和 Reasoning RL 之后，Thinking Mode Fusion 用 SFT 整合思考与直接作答两类行为，然后接 General RL。报告也展示了轻量模型的蒸馏分支。读这张图时可以对照 @fig-sft-stages 的两个 SFT 位置，看到冷启动与能力整合如何服务不同的交付目标 [[12]](#ref-12)。

### 拒绝采样微调

在 Rejection Sampling Fine-Tuning（RFT）中，先用教师模型或当前策略对同一个请求生成多个候选轨迹，再用规则、Verifier 或可重放的环境校验筛出示范。@fig-rejection-loop 并列画出三个候选，验证器下方将保留轨迹交给 SFT，将失败轨迹交给丢弃或修正流程。修正后重新验证，训练更新后的模型可选地进入下一轮候选采样。

![候选生成、Verifier 筛选、监督更新与可选的数据回流](images/rejection-sampling-loop.png){#fig-rejection-loop}

若候选来自分布 $q(y\mid x)$，每个候选以概率 $a(x,y)$ 通过，且保留所有通过的候选，某个具有非零通过概率的指令上，保留样本来自：

$$
q_{\rm keep}(y\mid x)=
\frac{q(y\mid x)a(x,y)}{\sum_{y'}q(y'\mid x)a(x,y')}.
$$

若独立采样 $K$ 次，单次通过概率为 $s(x)$，至少命中一次的概率为 $1-(1-s(x))^K$。例如 $s=0.2$、$K=4$ 时约为 $59.04\%$。增加候选数会增加生成和验证成本，近重复的候选也会削弱独立采样假设。将每个通过候选都投入训练时，容易通过的指令通常得到更多样本。若按题设配额或只保留最高分候选，保留分布又会变化。用 50B 显存题做 Verifier 时可分别校验调用参数、返回值、单位以及最终回复是否注明权重范围，防止仅靠数值匹配保留碰巧答对的过程。

| 比较维度 | 拒绝采样微调 | 强化学习 |
|---|---|---|
| 候选轨迹 | 教师或模型采样，离线筛选也可重复 | 常随策略迭代采样 |
| 优化信号 | 保留轨迹上的目标 token | 奖励、优势等 |
| 参数更新 | 最大化筛选示范的条件似然 | 依据反馈更新策略 |
| 低质量轨迹 | 过滤，或修正并重验 | 可作为负反馈或对比样本 |

这两种更新可以交替。DeepSeek-R1 用首轮 RL 检查点采样，收集约 60 万条推理示范，再与约 20 万条非推理样本一起做 SFT，最后进入下一阶段 RL。采样及验证是上一阶段产出训练数据的方式，SFT 更新本身可复用前面推导的有掩码交叉熵 [[10]](#ref-10)。

### 工具调用与 Agent 轨迹

单次工具调用学习「何时调用、选什么工具、如何填参数」。Toolformer 通过候选调用及后续文本的语言建模损失来筛选有帮助的工具调用，展示了如何把自监督信号用于工具示范构造。现代工具 SFT 还常根据实际接口构造结构化消息，让助手区分调用文本、等待的外部结果和最终回复。进入多轮时，动作质量取决于模型能否根据真实观察改变决定 [[13]](#ref-13)。

设初始任务状态为 $s_0$，$a_t$ 为模型动作，$o_{t+1}$ 为执行 $a_t$ 后环境返回的观察。轨迹写作 $\tau=(s_0,a_0,o_1,a_1,\ldots,o_T,a_T)$，其中 $a_T$ 可表示最终回答或结束动作。用 $h_t=(s_0,a_0,o_1,\ldots,o_t)$ 表示动作之前的可见历史。当 $a_t$ 是一串 token 时，行为克隆目标可以展开为：

$$
\begin{aligned}
\mathcal L_{\rm Agent}
&=-\sum_{t=0}^{T}\log\pi_\theta(a_t\mid h_t)\\
&=-\sum_{t=0}^{T}\sum_{j=1}^{|a_t|}
    \log p_\theta(a_{t,j}\mid h_t,a_{t,<j}).
\end{aligned}
$$

@fig-agent-trajectory 的绿色动作节点是这两层求和对应的目标。第一条动作可以尝试按字符串 `"50B"` 调用计算工具，观察 $O_1$ 返回 `expected integer`。如果数据目标是教错误恢复，可把该失败调用和报错保留为上下文，只监督修正后的数值参数调用 $A_1$ 和基于 $O_2$ 的最终回答。对所有 Assistant token 统一标 1 会同时学到第一次错误动作。构造训练数据时可以标注哪些历史动作属于有意保留的负面上下文，哪些动作属于本次要学的示范。

![Agent 动作、真实环境观察与行为监督位置。绿色条表示可监督的模型输出位置](images/agent-trajectory-sft.png){#fig-agent-trajectory}

Kimi K2 的报告 §3.1.1 和 Figure 8 从工具定义、任务与评分细则出发生成多步轨迹，结合质量筛选与真实执行环境。ProCUA-SFT 把地面真实的数据依赖继续推进到应用初始状态。其任务先在带真实内容的桌面上检查前置条件，再执行并整理为步级监督样本。它也报告了直接换用另一种人类演示数据时的负迁移，说明动作协议、环境分布和训练接口需要一起对齐 [[14]](#ref-14) [[15]](#ref-15)。

长程任务可按决策边界切出训练窗口，保留工具 schema、尚未完成的调用 ID 与足以重建当前决策的状态，避免截断后把下一步变成无条件猜测。多 Agent 场景还需要标记谁扮演当前策略、其余参与者发来的哪些消息在该时刻可见。训练可以在执行、筛选、SFT 和 RL 之间循环，工程验证应重放固定的环境初态，分别检查动作参数合法性、状态达成、错误恢复和任务终止。仅在日志上测最后一条答案的相似度，很难定位多步失败。

## 监督微调的训练分析

从显存问答走到长推理和 Agent 轨迹，每条记录会消耗更多输入位置，但环境观察的大量增加可能压低监督比例。计算和存储需要同时看处理 token、有效监督 token、模型结构，以及运行时是否真的跳过某些操作。

### 计算量与监督密度

设样本数 $N$，训练轮数 $E$，第 $i$ 条有效长度 $L_i$，有效监督标签数 $M_i$。假设每轮访问相同的训练集一次，则处理量 $D$ 和有效监督量 $D_{\rm sup}$ 为：

$$
\begin{aligned}
D&=E\sum_i L_i=EN\bar L,\
D_{\rm sup}&=E\sum_i M_i=\rho_{\rm sup}D,\
\rho_{\rm sup}&=\frac{\sum_i M_i}{\sum_i L_i}.
\end{aligned}
$$

训练记录长度统计包括输入与输出，监督比例是按 token 加权的全局比率。动态 padding 会增加 kernel 处理位置。Packing 可减少 padding，仍应维持样本边界并按段长计算有效因果 token 对。平均长度足够描述线性的 token 数，不能单独决定注意力的二次项。

先用 Reference 的简化口径建立同一比较基线。一个线性层做前向乘法，再计算输入和权重的梯度。若一次乘加计两个 FLOPs，三次矩阵乘给出矩阵权重主导的近似 $C\approx6N_{\rm active}D$。此处保留 Reference 的 50B 与 40B 整数近似作教学对照。每个场景使用 100,000 条样本，训练两轮。

| 场景 | $\bar L$ | $\rho_{\rm sup}$ | 处理 token（M） | 监督 token（M） | 50B Dense 基线（EFLOPs） | 500B-A40 MoE 基线（EFLOPs） |
|---|---:|---:|---:|---:|---:|---:|
| Instruction SFT | 2,048 | 50% | 409.6 | 204.8 | 122.88 | 98.30 |
| Reasoning SFT | 8,192 | 80% | 1,638.4 | 1,310.72 | 491.52 | 393.22 |
| Agent SFT | 16,384 | 35% | 3,276.8 | 1,146.88 | 983.04 | 786.43 |

在这组三点里，Agent 阶段比 Reasoning 阶段处理两倍 token，直接监督的 token 却更少。按每千个监督 token 折算，固定算子路径、长度与样本分布下，成本为 $1000C/D_{\rm sup}$。若把监督比例从 50% 降到 25%，主体的计算预算大致不变，同等监督数的算力成本约翻倍。使用按行裁剪的 LM Head 时，只有被选中的预测位置参与投影，成本变化要另计。

### 长序列算子与模型对照

全书冻结规格中，LLMSys-50B Dense 的 64 层由 48 层 GDN 和 16 层 Gated GQA 组成。LLMSys-500B-A40 的 48 层 DSA 每四层共享一次索引、主 Attention 每 query 最多选 2,048 个可见位置，FFN 路由 16 个专家并执行 1 个共享专家。两者精确的骨干名义激活参数分别为 50.4166B 与 39.3404B。名义激活口径包含查表型输入 Embedding。逐 token 的矩阵 FLOPs 应按实际矩阵计算，并把词表投影、注意力核与索引评分单列。[模型规格](../../../model-spec.md)

对一条长度为 $L$ 的等长仿真序列，定义因果对数 $A(L)$ 及稀疏选择的对数 $J(L,K)$，令 $u=\min(L,K)$：

$$
A(L)=\frac{L(L+1)}{2},\qquad
J(L,K)=\frac{u(u+1)}{2}+(L-u)u.
$$

Dense 的 GQA 部分用 $A(L)$，MoE 的 DSA 主 Attention 用 $J(L,2048)$。Indexer 需要为可见历史评分，本仿真按 12 个独立 Indexer、每对 $2\cdot32\cdot128$ 个前向 FLOPs 乘以 $A(L)$，并使用与矩阵乘一致的训练因子 3。于是当 $L$ 超过 2,048 时，DSA 的主 Attention 项逐步转向线性，Indexer 评分仍按因果对增长。GDN 的分块核心及其反向在本书共享估算器中单列为未估项，不能把其递归推理公式替换进训练小计。

算子分解口径下，三种场景的 Dense / MoE 全长投影小计依次为 120.81 / 97.30、491.17 / 398.11、1003.45 / 802.64 EFLOPs。它们与表中的基线回答不同的问题。基线按名义激活矩阵近似放大，分解数去掉输入 Embedding 的全矩阵假设，并加入可计算的注意力对、索引评分与其他已计项。两者都没有包含重计算、真实路由通信、工具执行和数据管线等成本。

### 参数状态、激活与仿真

权重、梯度和优化器状态跟随全体常驻参数。BF16 骨干权重分别约为 100.83 GB 和 1002.77 GB，两类模型各有 160 GB 的 BF16 N-gram 表。因此显存工具例子的约 100 GB 是对 50B 骨干的整数预算。冻结的完整 Dense 模型有约 260.83 GB 的权重。若骨干使用教学设定的 AdamW，每参数计 BF16 权重和梯度各 2 bytes、FP32 主权重 4 bytes、一阶和二阶矩共 8 bytes，只含骨干的逻辑状态约为 806.67 GB 与 8.02 TB。全量表如果也按稠密 16 bytes/param 分配，将再用 1.28 TB。稀疏表的梯度、优化器状态、Host 驻留和分片取决于实现。上述数字用于逻辑容量，单卡占用还要按实际并行和分配核算。[模型规格](../../../model-spec.md)

训练激活则跟随实际执行。设 microbatch 含 $b$ 条等长输入、宽度为 $d$、层数为 $H$。若每层只计一份 BF16 层输入，就是 $2bLHd$ bytes。普通全长度 LM Head 的隐状态形状为 $[b,L,d]$，若物化 BF16 logits，矩阵为 $[b,L,V]$，占 $2bLV$ bytes。选择监督行可将投影和等效矩阵缩到约 $\rho_{\rm sup}$ 倍。融合或分块交叉熵可进一步避免整矩阵驻留。这里的两个容量只是张量尺寸示例，Attention 中间值、FFN 路由缓冲、其他激活、精度与重计算策略都可能改变峰值。以默认 Dense 8K、$b=1$ 为例，两项分别约为 6.44 GB 和 4.07 GB。选择 50% 的监督行后，后一项约 2.03 GB。

下方实验默认使用 100,000 条 8K 样本、两个 Epoch、50% 监督和全长词表投影。可切换三种训练场景，也可单独改长度、监督比例或 microbatch。长度按 1K 至 128K 的离散档位取值。看「算子分解」可追踪 DSA 主 Attention 与 Indexer 的增长差异。根据上面的配对公式，在这一估算中，MoE 的 Indexer 评分与主 Attention 核心约在 $L=80,882$ 左右相交，从 64K 调到 128K 可以跨过这个工作点。切换 Top-8 或 Top-32 后，只改每 token 路由的专家数，专家总数、权重容量和 DSA 索引上限固定。这样可以把名义活跃权重、算力与完整训练状态的差异分开观察。曲线使用算术估算，未拟合训练速度或模型质量。

<iframe src="images/sft-lab.html" title="监督微调的训练算量、张量容量与模型结构仿真" width="100%" height="1000" style="display:block;border:0;" loading="lazy"></iframe>

### 数据规模、训练强度与泛化边界

样本数量、独立任务覆盖与 token 预算回答不同问题。重复相似问答容易学到稳定格式，对留出的 API、环境状态和推理组合帮助有限。较高学习率或重复过多轮可能令目标子集的训练 loss 继续下降，同时使未覆盖的通用能力退化。判断数据量和训练强度时，可以保存多个检查点，在相同生成预算下分别评估格式、任务成功率和保留能力，再对照可用的示范、学习率、轮数及混合比例。无需假定所有 SFT 场景遵循同一个规模定律。

Teacher Forcing 使用正确的参考历史，部署历史含模型自己的早期动作。这个分布差异常被称为 Exposure Bias。长轨迹如果只含一次成功路径，遇到工具超时或参数被拒绝时，模型可能缺少恢复示范。回放与分支用例可检查失败后能否继续，并用筛选后的恢复轨迹改善覆盖。当问题需要比较若干可接受的回答、利用执行奖励或对齐教师分布时，后续可分别用偏好学习、RL 或蒸馏补充信号。SFT 仍可以作为这些阶段的起点，也可以用来吸收迭代返回的新示范。

## 总结与思考

监督微调把「模型在什么历史下应做什么」落实为序列、目标位置和梯度。问答示范用于学会响应请求，推理轨迹把可核验的求解步骤变成训练目标，Agent 轨迹把动作和环境观察接在同一历史上。有效标签越少，每个监督 token 分摊的上下文成本可能越高。前述 Agent 教学配置处理两倍于 Reasoning SFT 的 token，却提供更少的监督 token。训练配方应同时跟踪目标覆盖、有效监督量、序列长度与可见边界，再用生成或环境执行检验训练要交付的行为。

## 参考与引用

以下资料给出实验、流程与接口的原始出处。

1. []{#ref-1}**原始论文** Wei 等，[Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652)，ICLR 2022，arXiv:2109.01652v5
2. []{#ref-2}**原始论文** Ouyang 等，[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，NeurIPS 2022，arXiv:2203.02155
3. []{#ref-3}**原始论文** Zhou 等，[LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)，NeurIPS 2023，arXiv:2305.11206
4. []{#ref-4}**原始论文** Wang 等，[Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560)，ACL 2023，arXiv:2212.10560v2
5. []{#ref-5}**官方文档** Hugging Face Transformers，[Chat templates](https://huggingface.co/docs/transformers/chat_templating)
6. []{#ref-6}**官方文档** Hugging Face TRL，[SFT Trainer](https://huggingface.co/docs/trl/en/sft_trainer)
7. []{#ref-7}**开源源码** Hugging Face TRL，[sft_trainer.py](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/sft_trainer.py#L133-L190)，v0.24.0
8. []{#ref-8}**原始论文** Wu 等，[On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification](https://arxiv.org/abs/2508.05629v3)，2026，arXiv:2508.05629v3
9. []{#ref-9}**预印本** Zhou 等，[Compatibility-Aware Dynamic Fine-Tuning for Large Language Models](https://arxiv.org/abs/2606.11206)，2026，arXiv:2606.11206
10. []{#ref-10}**原始论文** Guo 等，[DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://www.nature.com/articles/s41586-025-09422-z)，Nature 645，633–638，2025
11. []{#ref-11}**原始论文** Muennighoff 等，[s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393)，2025，arXiv:2501.19393v3
12. []{#ref-12}**技术报告** Yang 等，[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)，2025，arXiv:2505.09388
13. []{#ref-13}**原始论文** Schick 等，[Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761)，NeurIPS 2023，arXiv:2302.04761
14. []{#ref-14}**技术报告** Kimi Team，[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)，2025，arXiv:2507.20534
15. []{#ref-15}**技术报告** Jung 等，[ProCUA-SFT Technical Report](https://arxiv.org/abs/2606.17321)，2026，arXiv:2606.17321
