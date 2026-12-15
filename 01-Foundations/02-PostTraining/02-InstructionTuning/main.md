<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 监督微调

「50B 模型用 BF16 存权重，需要多少显存？」基座模型读到这句话，可能接着写「第二题，换成 FP32 呢？」我们希望助手把它当作请求，回答「按 50B 整数估算，BF16 骨干权重约占 100 GB」。

## SFT 的训练目标与指令泛化

两种续写都合乎语法。监督微调（Supervised Fine-Tuning，SFT）用示范告诉模型，在给定请求下，哪一种续写应该获得更高的概率。

### 从连续文本到条件似然

预训练语料里，一张试卷可能把几道题连续排在一起。模型预测完第一道题的问号，下一项训练目标就可能是「第二题」。把同一道题配上解答，模型在问号和助手起始标记之后看到的目标就变成了解答的开头。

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

因此，验证损失回答的是「给定正确历史，下一步能否预测准确」。部署时还要让模型独立作答，检查它在自己生成的历史上能否同时写对数值和单位。

### 如何检验指令泛化

指令微调（Instruction Tuning）把多种任务写成自然语言请求与示范输出。若训练集和测试集只换了数字，模型套用同一个换算公式就能得分。FLAN [[6]](#ref-6) 把六十余个数据集按任务簇组织，每轮留出整个任务簇，再给模型一条指令，让它在没有示例的条件下处理该类任务。

看 @fig-flan 上半图，左侧有常识推理、翻译等训练任务，右侧的自然语言推断（NLI）整簇留出。模型要根据前提判断假设是否成立。下半图第一组中，FLAN 的零样本得分为 56.2，GPT-3 的零样本和少样本得分分别为 42.9 和 53.2。图中只展示改善较明显的三类任务，且不同模型的对比还包含基座差异，不能把柱高之差当成所有任务上微调的平均收益。

![FLAN 的任务簇留出设计与三类任务的结果。Wei 等，Figure 1 [[6]](#ref-6)](images/flan-figure-1.png){#fig-flan}

LIMA [[8]](#ref-8) 用 1,000 条精心组织的示范微调 LLaMA 65B，在论文的开放式问答评测中观察到回答行为明显改变。如果基座已经会做换算，少量示范就可能让它在合适的时机用上这项能力。这个样本量不能直接外推到其他基座和任务。

要区分这些变化，可以固定基座和测试题，分别记录三组结果。

| 评估问题 | 对照设计 | 指标 |
|---|---|---|
| 能否遵循格式 | 指定只输出数值与单位，单独解析结构 | 格式通过率 |
| 能否稳定引出已有能力 | 先找出基座在充分提示下能做对的题，再让基座与微调模型用多种简短问法作答 | 同一题在所有改写下均答对的比例 |
| 能否迁移到新任务 | 训练时留出一类工具或任务，评测时给出新工具定义，要求实际执行 | 留出任务完成率 |

## 对话序列化与监督标签

一次工具问答里，助手先生成调用，等工具返回，再生成答案。训练时可以一次读入整条记录。要让训练和服务对齐，先找出每次生成前模型已经读到了什么，再决定哪些位置要计分。

### 从消息到两次生成

下面的 `messages` 用简化的工具协议保存结构化参数。50B 按 500 亿个参数计，BF16 每个参数 2 字节，暂不计缓存和运行时开销。

```json
[
  {"role":"system","content":"可调用 calculate(parameters, bytes) 计算权重字节数。"},
  {"role":"user","content":"50B 模型用 BF16 存权重，需要多少显存？"},
  {"role":"assistant","tool_calls":[{"id":"c1","name":"calculate","arguments":{"parameters":50000000000,"bytes":2}}]},
  {"role":"tool","tool_call_id":"c1","content":"100000000000 bytes"},
  {"role":"assistant","content":"仅权重约 100 GB，约合 93.13 GiB。"}
]
```

Chat Template [[1]](#ref-1) 把角色、参数和回合结束标记排成模型读取的序列。下列 `①`、`②` 标出线上暂停拼接、开始生成的位置，实际输入不含这两个编号。

```text
<System> 可调用 calculate(parameters, bytes) 计算权重字节数。<EOT>
<User> 50B 模型用 BF16 存权重，需要多少显存？<EOT>
<Assistant> ① calculate#c1({"parameters":50000000000,"bytes":2}) <EOT>
<Tool#c1> 100000000000 bytes <EOT>
<Assistant> ② 仅权重约 100 GB，约合 93.13 GiB。 <EOT>
```

沿 @fig-chat-template 逐列向下读。模板把调用 ID 和参数写进文本，Tokenizer 将整段文本编码成 `input_ids`。图中第三行用半开区间表示各段在 ID 数组中的位置。最后一行只复制两段助手输出的 ID，其余位置写入交叉熵的忽略值 `-100`。

![从 messages 到 labels。助手头随前缀提供，回合结束符 EOT 由助手生成](images/chat-template-pipeline.png){#fig-chat-template}

沿 @fig-mask-boundaries 从左向右读。第一次生成前只有系统消息、用户问题和助手头。助手发出调用并生成 EOT 后，服务端执行工具，把带有同一调用 ID 的返回值和新的助手头拼入前缀。第二次生成才能使用这次计算结果。

![同一条工具对话的两次生成、因果上下文与监督标签](images/mask-boundaries.svg){#fig-mask-boundaries}

### 同一条序列的四种监督范围

Attention Mask 决定每个位置能读哪些输入。这里用因果注意力，预测调用时看不到将来的工具返回，预测答案时可以读到它。Loss Mask 决定哪些预测计入损失。保持因果关系和输入序列不变，只改标签，就能得到 @fig-loss-positions 的四行。

![同一条对话的四种 Loss Mask。每格代表一段 token，省略起始符与填充](images/sft-loss-masking.png){#fig-loss-positions}

**Full Sequence** 对所有有前驱的有效 token 计分，包括用户问题。**Completion-only** 依赖数据集划定的 prompt 与 completion 边界。图中 prompt 止于第一个助手头，completion 从 Call 首个 token 一直延伸到最后的 EOT，连工具返回也要预测。若把分界移到第二个助手头之后，这条样本就只剩最终回答受监督。

**Assistant-only** 取两个助手输出区间的并集 $S=[a,b)\cup[c,d)$，跳过工具返回和模板提供的助手头。**Final Answer-only** 只取 $[c,d)$，适合练习根据现成的调用结果作答。若还希望模型学会发起调用，就需要给 Call 段提供监督。TRL [[2]](#ref-2) 的两类掩码分别依赖数据中的 completion 边界与模板提供的助手区间。

### 标签移位与梯度归一化

以 Assistant-only 为例，若第一个 Call token 在位置 $a=12$，它的 ID 为 731，就写 `labels[12] = 731`。预测它的是助手头末尾的 `logits[11]`。即使 `labels[11] = -100`，第 11 行 logits 仍要用于下一词元预测。TRL 的数据整理器 [[3]](#ref-3) 先标记忽略位置。模型内部完成移位时，调用方只需让标签与原 token 同位。

设完整序列为 $u$，两个助手区间的并集为 $S$。用位置 $t-1$ 的输出预测 $u_t$，平均损失为

$$
\mathcal L=-\frac1{|S|}\sum_{t\in S}\log p_\theta(u_t\mid u_{<t}).
$$

把一个目标移出 $S$，对应预测就不再产生直接的交叉熵梯度。工具返回仍会影响后面的答案。例如预测「100」时，助手可以通过注意力读取返回值。答案的损失沿这条路径反向传播，更新处理工具文本的共享参数。把工具段从上下文删掉，会连这条路径一起删掉。

若一次更新累积两个 microbatch，分别有 200 和 800 个移位后有效目标，局部平均损失为 $L_1,L_2$，每个 token 等权要求使用 $(200L_1+800L_2)/1000=0.2L_1+0.8L_2$。直接平均局部均值会给两批各 0.5 的权重，第一批的单个 token 就有第二批的 4 倍权重。实现时可先累计损失之和，再除以同一次更新的有效目标总数。

### 置信度怎样改变局部梯度

在已选中的位置上，还可以改变每个目标的权重。把下面实验的正确 token 概率 $p$ 调到 0.05。略去共同的归一化因子，标准交叉熵对目标 logit 的梯度幅值为 $1-p=0.95$，动态微调（DFT）[[10]](#ref-10) 用停止梯度的 $p$ 乘这项损失，幅值变成 $p(1-p)=0.0475$。

<iframe src="images/sft-lab.html?mode=gradient" title="SFT、固定加权和 DFT 的局部梯度曲线" width="100%" height="650" style="display:block;border:0;" loading="lazy"></iframe>

低置信度也可能出现在模型尚未学会的事实或技能上。DFT 论文 [[10]](#ref-10) §4.5 的 Natural Questions 实验中，基座得分为 31.24%，标准 SFT 后为 36.62%，DFT 后为 30.14%。如果目标是补充知识，应该单独评测这些原本低置信的正确答案。

::: {.callout-note collapse="true" title="展开推导梯度与动态权重"}

把单条对话扩到一批样本。用 $i$ 标记样本，$t$ 标记目标位置，$m_{i,t}$ 表示这个位置是否受监督，$M=\sum_{i,t}m_{i,t}$ 是有效目标总数。给每个位置乘以权重 $w_{i,t}$，分母仍取 $M$。在一个监督位置，记正确 token 的索引为 $k$，第 $j$ 个 logit 为 $z_j$，softmax 概率为 $p_j$，简记 $p=p_k$。将标准交叉熵写成 $-z_k+\log\sum_j e^{z_j}$，对所有 logit 求导得到：

$$
\begin{aligned}
\frac{\partial(-\log p)}{\partial z_j}
&=p_j-\mathbf 1[j=k],\\
\frac{\partial\mathcal L}{\partial z_{i,t-1,j}}
&=\frac{m_{i,t}w_{i,t}}{M}\bigl(p_j-\mathbf 1[j=k]\bigr).
\end{aligned}
$$

上式把 $w$ 视为固定值或已经停止梯度。注意对概率 $p$ 求导的 $-1/p$ 与对目标 logit 求导的 $p-1$ 是不同坐标下的量。目标 logit 上的标准交叉熵梯度有界。对隐状态和参数的实际更新还取决于模型的 Jacobian、归约和优化器。

Dynamic Fine-Tuning（DFT） [[10]](#ref-10) 每次前向用当前模型的目标 token 概率作权重，但停止该权重的梯度。记停止梯度为 $\operatorname{sg}$，忽略共同的归一化因子，在单个已选目标上有：

$$
\begin{aligned}
\ell_{\rm DFT}&=-\operatorname{sg}(p)\log p,\\
\frac{\partial\ell_{\rm DFT}}{\partial z_j}
&=p\,(p_j-\mathbf 1[j=k])
=-\frac{\partial p}{\partial z_j}.
\end{aligned}
$$

若直接对 $-p\log p$ 两个因子都求导，则导数是 $-(1+\log p)\,\partial p/\partial z_j$，学习行为会变。DFT 论文从序列级的监督与奖励视角出发，并在实现中采用 token 级重加权。TRL [[2]](#ref-2) 提供 `loss_type="dft"`。模型原本很难预测的 token，在 DFT 中相对标准 SFT 获得更小的局部梯度。难样本可能是噪声，也可能是模型尚未掌握的新技能，收益依赖基座与数据。

Compatibility-Aware DFT [[11]](#ref-11) 把调整延伸到样本层。它用模型对整条示范的似然构造随训练变化的兼容性，调节样本贡献，并研究对持续低兼容样本做延迟、低频改写。这里要区分「模型当前能否跟上示范」与「示范是否正确」。改变表达风格可能提高兼容性，也可能删掉原本要迁移的困难步骤。比较方法时需要分别检查新技能子集、训练外任务和原有能力。
:::

### 复核训练和服务的前缀

用同一条记录回放服务流程，第一次在生成调用前截取输入 ID，第二次在写入示范调用和对应工具返回后截取。这里要固定历史动作，否则模型自己生成的不同参数也会改变第二段前缀。

对整条对话只做一次模板渲染和分词。下列检查接收助手区间与线上两次实际发起生成的输入 ID。这里将 ID 表示为一维整数列表。若前缀不同，先找首个不一致位置，再检查重复的 BOS、工具参数序列化和助手头。

```python
def check_labels(ids, spans, online_prefixes):
    assert len(spans) == len(online_prefixes) == 2
    (a, b), (c, d) = spans
    assert 0 < a < b <= c < d <= len(ids)
    labels = [-100] * len(ids)
    for (start, end), prefix in zip(spans, online_prefixes):
        assert ids[:start] == prefix
        labels[start:end] = ids[start:end]
    assert all(x == -100 for x in labels[b:c])
    return labels
```

## 从答案示范到推理与工具轨迹

同一个「100 GB」可以来自直接作答、逐步换算或工具执行。沿 @fig-sft-evolution 的三列读，绿色部分逐渐从一个结果扩展到中间步骤和动作。右列的黄色返回值只有在调用完成后才进入下一段生成的条件。

![同一显存题的三种示范，工具调用用位置参数简写](images/sft-supervision-evolution.png){#fig-sft-evolution}

把三列写成训练记录，验证器能检查的内容也随之改变。直接回答只暴露结果，写出算式后可以定位换算错误，保存调用与返回后还能查出模型是否碰巧算对。

| 示范 | 模型读取的条件 | 要模仿的输出 | 可验证的结果 |
|---|---|---|---|
| 直接回答 | 50B、BF16，只问骨干权重 | `100 GB` | 数值及十进制单位 |
| 写出换算 | 同一问题，要求列式 | `500 亿 × 2 字节 = 1000 亿字节，除以 10 亿得 100 GB。` | 参数量、字节数与每步等式 |
| 调用工具 | 问题与工具定义，第二轮再读调用和返回的 `100000000000 bytes` | 先生成 `calculate(50000000000, 2)`，再生成 `仅权重约 100 GB，约合 93.13 GiB。` | 参数、调用 ID、执行结果与回答一致 |

### 拒绝采样如何选出示范

人工可以直接编写示范，也可以让模型先生成候选。Self-Instruct [[9]](#ref-9) 从种子任务扩展指令和实例，筛除无效或重复的记录。若问题已确定，还可以对同一问题采样多条解法，用验证器筛选。看 @fig-rejection-loop 的第三列，25B 个参数乘 4 字节也能得到 100 GB，只验最终答案就会把错误调用选进训练集。

![同一问题的四条候选。验算结果之外，还要核对请求中的参数和执行记录](images/rejection-sampling-loop.png){#fig-rejection-loop}

假设每次独立采样通过验证的概率都是 20%，四次全部失败的概率为 $0.8^4$，至少一次通过的概率为 $1-0.8^4=59.04\%$。若每题固定生成四条并全部检查，1,000 道题需要生成和验证各 4,000 条候选，预计约 590 道题能留下至少一条。候选共享同一种错误时，独立假设可能高估覆盖率。验证器漏检时，通过率也会高估正确率。

### DeepSeek-R1 的两次 SFT

[2.1 后训练流程](../01-PostTrainingFlow/section.qmd)介绍了不同阶段如何传递权重和训练记录。InstructGPT [[7]](#ref-7) 用标注员示范训练初始策略，再从策略采样供偏好标注。DeepSeek-R1 [[4]](#ref-4) 还把推理强化学习（RL）之后筛出的轨迹用于新一轮 SFT。

先看 @fig-deepseek-r1-stages 中列。DeepSeek-V3-Base 用冷启动长推理示范做 SFT，得到 **Dev1**。从 Dev1 出发，用基于规则的奖励和语言一致性奖励做 RL，更新到 **Dev2**。接下来的 Sampling 箭头表示用 Dev2 生成推理候选，采样本身不更新权重。

![DeepSeek-R1 训练流程。冷启动 SFT 得到 Dev1，RL 得到 Dev2，筛选样本后从基座再次 SFT 得到 Dev3。Guo 等，Nature 2025，Figure 2 [[4]](#ref-4)](images/deepseek-r1-training-figure-2.png){#fig-deepseek-r1-stages}

再看右列顶部的 DeepSeek-V3-Base。约 60 万条筛选后的推理样本与约 20 万条非推理样本组成新的训练集，基座用它们做 SFT 得到 **Dev3**。Dev2 提供候选，右列顶部的基座提供初始权重。轨迹一旦固定，训练器就可以逐 token 计算损失，无须每次更新都重新采样和验证。

### 工具轨迹的生产与恢复

Kimi K2 的[原报告 Figure 8](https://arxiv.org/html/2507.20534#S3.F8) [[5]](#ref-5) 把数据生产分成两部分。图 (a) 收集或合成工具定义，给 Agent 配置工具，再构造任务和评分细则。以显存问题为例，工具定义只规定两个参数要填整数，评分细则还要规定这两个整数应当对应用户指定的参数量和精度。

图 (b) 让用户、Agent 和工具环境交互，再依据评分细则筛选整条轨迹。对照 @fig-kimi-tools 的后两行，有状态的模拟器能把上一步的操作结果保留到下一步，例如先写入文件，再读取修改后的内容。需要检查程序能否实际运行时，可以在真实沙箱执行并采集反馈。

![Kimi K2 工具数据流程。大规模合成主要使用有状态的工具模拟器，真实沙箱补充需要实际执行反馈的场景。据 Figure 8 整理 [[5]](#ref-5)](images/kimi-tools.svg){#fig-kimi-tools}

整条轨迹通过验收后，还要逐步选择训练目标。看 @fig-agent-trajectory 下行，助手第一次传错类型，看到报错才改用整数。若要训练故障恢复，错误动作要留在历史里，才能解释下一步为什么改参数。此时直接套用 Assistant-only 会连错误动作一起模仿，需要再用动作级标记排除它。

![首次成功与失败后恢复的监督位置。下行只学习修正调用和最终回答](images/agent-trajectory-sft.png){#fig-agent-trajectory}

### 换成图像输入或输出

同样可以用「模型读取什么、训练时预测什么」拆解多模态示范。LLaVA [[12]](#ref-12) 把图像特征加入上下文，预测助手回答时仍可沿用文本标签和因果移位。

| 模型与任务 | 条件 | 监督目标 |
|---|---|---|
| Dense / MoE 文本模型 | 指令、对话历史和已有输出 | 助手的下一个 token |
| LLaVA 视觉指令学习 | 图像特征、指令与历史 | 助手文本 token |
| InstructPix2Pix 图像编辑 [[13]](#ref-13) | 原图、编辑指令、时间步和加噪后的目标图像 latent | 加到目标 latent 上的噪声 |

InstructPix2Pix 训练时先把编辑后的目标图编码到潜空间，再按时间步加入已知噪声。模型根据表中的条件估计这份噪声，用预测值与实际噪声的均方误差训练。这里的监督单位已经换成潜空间中的数值，文本的标签移位规则也就不再适用。

## 监督密度、训练成本与评估

设每条样本平均长度为 $\bar L$，10 万条样本训练两轮，处理量 $D=200000\bar L$。直接监督量为 $D_{\rm sup}=\rho_{\rm sup}D$，其中 $\rho_{\rm sup}$ 按全体非填充位置加权。下表按活跃参数 50B 和 40B 估算主矩阵计算 $6P_{\rm active}D$，暂不计注意力、重算和填充。

| 场景 | $\bar L$ | $\rho_{\rm sup}$ | 处理 token（M） | 监督 token（M） | 50B Dense 基线（EFLOPs） | 500B-A40 MoE 基线（EFLOPs） |
|---|---:|---:|---:|---:|---:|---:|
| Instruction SFT | 2,048 | 50% | 409.6 | 204.8 | 122.88 | 98.30 |
| Reasoning SFT | 8,192 | 80% | 1,638.4 | 1,310.72 | 491.52 | 393.22 |
| Agent SFT | 16,384 | 35% | 3,276.8 | 1,146.88 | 983.04 | 786.43 |

先在下方实验选择「单位监督成本」，保持 10 万条样本、两轮、8K 长度和全长投影，把监督比例从 50% 降到 25%。处理量仍为 16.384 亿 token，监督量从 8.192 亿减至 4.096 亿。相同算量分摊到一半的目标上，每千个监督 token 的成本就翻了一倍。横轴是序列长度，纵轴是该指标下的 TFLOPs。

<iframe src="images/sft-lab.html" title="监督微调的训练算量、张量容量与模型结构仿真" width="100%" height="1000" style="display:block;border:0;" loading="lazy"></iframe>

实验按全书参考模型做算术估算。把 LM Head 切到「只投影监督行」，在 25% 监督比例下，只需选出目标前一位置的隐状态做词表投影，省去约 75% 的输出投影算量。骨干仍要处理提供上下文的 token。实际 GPU 时间与峰值显存需在目标硬件上另行采集。

回到表中，Agent SFT 的处理量是 Reasoning SFT 的 **2 倍**，监督量的比值却只有 $2\times 0.35/0.80=0.875$，即**少了 12.5%**。工具日志增加了需要读取的历史，却未必增加助手要生成的动作。若压缩日志，应同时检查错误码、调用 ID 和关键数值是否还足以支持下一步决策。

### 长上下文中的注意力与索引

全书冻结规格中，LLMSys-50B Dense 的 64 层由 48 层 GDN 和 16 层 Gated GQA 组成。LLMSys-500B-A40 的 48 层 DSA 每四层共享一次索引、主 Attention 每 query 最多选 2,048 个可见位置，FFN 路由 16 个专家并执行 1 个共享专家。两者精确的骨干名义激活参数分别为 50.4166B 与 39.3404B。名义激活口径包含查表型输入 Embedding。逐 token 的矩阵 FLOPs 应按实际矩阵计算，并把词表投影、注意力核与索引评分单列。[模型规格](../../../model-spec.md)

对一条长度为 $L$ 的等长仿真序列，定义因果位置对数量 $A(L)$ 及稀疏选择的位置对数量 $J(L,K)$，令 $u=\min(L,K)$：

$$
A(L)=\frac{L(L+1)}{2},\qquad
J(L,K)=\frac{u(u+1)}{2}+(L-u)u.
$$

Dense 的 GQA 部分用 $A(L)$，MoE 的 DSA 主 Attention 用 $J(L,2048)$。Indexer 需要为可见历史评分，本仿真按 12 个独立 Indexer、每对 $2\cdot32\cdot128$ 个前向 FLOPs 乘以 $A(L)$，并使用与矩阵乘一致的训练因子 3。于是当 $L$ 超过 2,048 时，DSA 的主 Attention 项逐步转向线性，Indexer 评分仍按因果对增长。GDN 的分块核心及其反向在本书共享估算器中单列为未估项，不能把其递归推理公式替换进训练小计。

算子分解口径下，三种场景的 Dense / MoE 全长投影小计依次为 120.81 / 97.30、491.17 / 398.11、1003.45 / 802.64 EFLOPs。它们与表中的基线回答不同的问题。基线按名义激活矩阵近似放大，分解数去掉输入 Embedding 的全矩阵假设，并加入可计算的注意力对、索引评分与其他已计项。两者都没有包含重计算、真实路由通信、工具执行和数据管线等成本。

在实验中选择 500B-A40 和「算子分解」，从 64K 切到 128K。按上述估算，Indexer 评分与 DSA 主注意力核心的算量约在 $L=80{,}882$ 处相交。主注意力只取有限个位置，找出这些位置的代价仍会随历史增长。

### 参数状态、激活与仿真

权重、梯度和优化器状态跟随全体常驻参数。BF16 骨干权重分别约为 100.83 GB 和 1002.77 GB，两类模型各有 160 GB 的 BF16 N-gram 表。因此显存工具例子的约 100 GB 是对 50B 骨干的整数预算。冻结的完整 Dense 模型有约 260.83 GB 的权重。若骨干使用教学设定的 AdamW，每参数计 BF16 权重和梯度各 2 bytes、FP32 主权重 4 bytes、一阶和二阶矩共 8 bytes，只含骨干的逻辑状态约为 806.67 GB 与 8.02 TB。全量表如果也按稠密 16 bytes/param 分配，将再用 1.28 TB。稀疏表的梯度、优化器状态、Host 驻留和分片取决于实现。上述数字用于逻辑容量，单卡占用还要按实际并行和分配核算。[模型规格](../../../model-spec.md)

训练激活则跟随实际执行。设 microbatch 含 $b$ 条等长输入、宽度为 $d$、层数为 $H$。若每层只计一份 BF16 层输入，就是 $2bLHd$ bytes。普通全长度 LM Head 的隐状态形状为 $[b,L,d]$，若物化 BF16 logits，矩阵为 $[b,L,V]$，占 $2bLV$ bytes。选择监督行可将投影和等效矩阵缩到约 $\rho_{\rm sup}$ 倍。融合或分块交叉熵可进一步避免整矩阵驻留。这里的两个容量只是张量尺寸示例，Attention 中间值、FFN 路由缓冲、其他激活、精度与重计算策略都可能改变峰值。以默认 Dense 8K、$b=1$ 为例，两项分别约为 6.44 GB 和 4.07 GB。选择 50% 的监督行后，后一项约 2.03 GB。

### 训练损失与交付指标

在相同数据、模板和掩码下比较验证损失，可以追踪模型对示范的拟合程度。若把困难的调用段从标签中去掉，平均损失可能立刻下降。要判断用户能否顺利得到答案，还要让模型从请求开始自由生成并实际执行调用。

| 指标 | 统计方法 | 可以定位的问题 |
|---|---|---|
| 训练 loss | 计分位置的负对数似然之和除以有效目标数 | 在固定监督范围内是否学会示范 |
| 格式通过率 | 通过协议解析的调用数 / 生成的调用数 | 字段缺失、参数类型错误 |
| 工具执行成功率 | 成功执行的请求数 / 要求调用工具的请求数，漏调计失败 | 工具选择、权限与执行错误 |
| 失败后恢复率 | 修正调用并最终答对的样本数 / 注入可恢复错误的样本数 | 能否利用错误反馈修正动作 |
| 端到端正确率 | 数值、单位与请求均一致的答案数 / 全部测试请求数 | 执行成功后是否正确解释结果 |

比较两个检查点时，固定测试请求、工具版本、错误注入方式和重试预算。若格式通过率提高而正确率不变，可以先查参数合法但取值错误的调用，再查工具返回正确却换错单位的回答。

## 总结与思考

示范把一条记录分成预测时可读的条件和需要模仿的目标。因果注意力限制前缀，Loss Mask 选择目标，位置权重与归一化决定各项损失在更新中的占比。从直接回答扩展到工具轨迹后，环境观察能帮助模型决策，也会占用上下文。比较训练成本时，要同时数清处理了多少 token、其中多少受到监督。

**练习**　保留开头的系统消息和用户问题。工具要求 `parameters` 为整数，服务端提供每轮的助手头。下面是一条最终成功的记录。

```text
助手  calculate#c1({"parameters":"50B","bytes":2}) <EOT>
工具  #c1 参数类型错误，parameters 必须是整数。 <EOT>
助手  calculate#c2({"parameters":50000000000,"bytes":2}) <EOT>
工具  #c2 100000000000 bytes <EOT>
助手  仅权重约 100 GB，约合 93.13 GiB。 <EOT>
```

若只训练失败后的恢复，请在每段下画出 0/1 掩码，把助手头和 EOT 单独标出。分别圈出生成修正调用和最终回答时可读的前缀。与首次调用成功的样本相比，如果预处理后第二次生成的前缀仍然完全相同，该检查什么？

::: {.callout-tip collapse="true" title="核对掩码"}

按五行内容依次标为 **0、0、1、0、1**，各行 EOT 跟随本行，所有角色头、系统消息与用户问题均标 0。错误调用和报错作为历史保留。修正调用看得到类型错误，最终回答还能看到修正后的参数和新返回。

第一次生成前两条样本的前缀相同。第二次生成前已出现不同的调用和工具消息。若此时 ID 仍相同，逐段比较原始消息、模板渲染结果与截断后的 ID，检查是否复用了旧前缀、遗漏工具消息或取错助手区间。
:::

## 参考与引用

1. []{#ref-1}**官方文档** Hugging Face Transformers，[Chat templates](https://huggingface.co/docs/transformers/chat_templating)
2. []{#ref-2}**官方文档** Hugging Face TRL，[SFT Trainer](https://huggingface.co/docs/trl/en/sft_trainer)
3. []{#ref-3}**开源源码** Hugging Face TRL，[sft_trainer.py](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/sft_trainer.py#L133-L190)，v0.24.0
4. []{#ref-4}**原始论文** Guo 等，[DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://www.nature.com/articles/s41586-025-09422-z)，Nature 645，633–638，2025
5. []{#ref-5}**技术报告** Kimi Team，[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)，2025，arXiv:2507.20534
6. []{#ref-6}**原始论文** Wei 等，[Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652v5)，ICLR 2022，arXiv:2109.01652v5
7. []{#ref-7}**原始论文** Ouyang 等，[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，NeurIPS 2022，arXiv:2203.02155
8. []{#ref-8}**原始论文** Zhou 等，[LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)，NeurIPS 2023，arXiv:2305.11206
9. []{#ref-9}**原始论文** Wang 等，[Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560v2)，ACL 2023，arXiv:2212.10560v2
10. []{#ref-10}**原始论文** Wu 等，[On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification](https://arxiv.org/abs/2508.05629v3)，2026，arXiv:2508.05629v3
11. []{#ref-11}**预印本** Zhou 等，[Compatibility-Aware Dynamic Fine-Tuning for Large Language Models](https://arxiv.org/abs/2606.11206)，2026，arXiv:2606.11206
12. []{#ref-12}**原始论文** Liu 等，[Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)，NeurIPS 2023，arXiv:2304.08485
13. []{#ref-13}**原始论文** Brooks 等，[InstructPix2Pix: Learning to Follow Image Editing Instructions](https://arxiv.org/abs/2211.09800)，CVPR 2023，arXiv:2211.09800
