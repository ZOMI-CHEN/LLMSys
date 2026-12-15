<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 监督微调与指令学习

用户问「50B 模型用 BF16 存权重，需要多少显存？」助手先调用计算工具，再根据返回值给出答案。线上要生成两次，训练却能把整条对话放进一次前向。关键是找准两次生成从哪里开始。

## 一条工具对话的两个生成边界

### 原始消息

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

### 模板渲染后的序列

Chat Template [[1]](#ref-1) 把角色、参数和回合结束标记排成模型读取的序列。下列 `①`、`②` 标出线上暂停拼接、开始生成的位置，实际输入不含这两个编号。

```text
<System> 可调用 calculate(parameters, bytes) 计算权重字节数。<EOT>
<User> 50B 模型用 BF16 存权重，需要多少显存？<EOT>
<Assistant> ① calculate#c1({"parameters":50000000000,"bytes":2}) <EOT>
<Tool#c1> 100000000000 bytes <EOT>
<Assistant> ② 仅权重约 100 GB，约合 93.13 GiB。 <EOT>
```

### 先找角色区间，再写 labels

把模板给出的两个助手输出区间记成半开区间 $[a,b)$ 和 $[c,d)$，包含各自的结束符。助手起始标记随前缀给出。第一次生成只看到系统、用户和助手起始标记。第二次还读到了完整调用和工具返回。把返回值写成助手自己的话，会教模型在等待工具的位置编造结果。

|位置|角色区间|训练标签 `labels`|
|---|---|---|
|$[0,a)$|系统、用户、第一段助手头|−100|
|$[a,b)$|调用及结束符|原 Token ID|
|$[b,c)$|工具结果、第二段助手头|−100|
|$[c,d)$|回答及结束符|原 Token ID|

## 从 Chat Template 到监督标签

工具返回的 `100000000000 bytes` 是第二次生成的条件。@fig-mask-boundaries 上排表示这些位置随因果前缀变得可读，下排只标记模型要学会生成的目标。TRL 的助手监督选项 [[2]](#ref-2) 依靠模板提供正确的生成区间。

![同一条工具对话的两次生成、因果上下文与监督标签](images/mask-boundaries.svg){#fig-mask-boundaries}

预训练时，常用前面的文本预测序列中每个有效的下一词元。监督微调（SFT）仍做下一词元预测，但可以指定要模仿的角色。在这条对话里，工具结果作为条件参与第二次生成，其标签不计入交叉熵。

设完整序列为 $u$，两个助手区间的并集为 $S$。用位置 $t-1$ 的输出预测 $u_t$，平均损失为

$$
\mathcal L=-\frac1{|S|}\sum_{t\in S}\log p_\theta(u_t\mid u_{<t}).
$$

### 复核训练和服务的前缀

对整条对话只做一次模板渲染和分词。下列检查接收助手区间与线上两次实际发起生成的输入 ID。这里将 ID 表示为一维整数列表。若前缀不同，先找首个不一致位置，再检查重复的 BOS、工具参数序列化和助手头。TRL v0.24.0 的数据整理器 [[3]](#ref-3) 在标签上使用忽略值，模型损失内部完成移位时，调用方不要再次移位。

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

## 从答案监督到推理与工具轨迹

### 筛选后的推理可以再次作为示范

DeepSeek-R1 [[4]](#ref-4) 在第一轮推理 RL 前用冷启动示范建立初始策略。随后从检查点采样，按正确性与可读性筛选，留下约 60 万条推理样本，与约 20 万条非推理样本合并用于 SFT。筛选发生在准备数据时。一旦轨迹固定，训练时就按保存的目标逐步预测，不必在每次更新时重新运行验证器。

![DeepSeek-R1 训练流程。Guo 等，Nature 2025，Figure 2，原图 [[4]](#ref-4)](images/deepseek-r1-training-figure-2.png){#fig-deepseek-r1-stages}

### 工具轨迹怎样通过筛选

Kimi K2 [[5]](#ref-5) 的[原报告图 8](https://arxiv.org/html/2507.20534#S3.F8)先从真实和合成的工具定义生成任务，再由多方交互产生轨迹并筛选。沿 @fig-kimi-tools 看，参数合法只通过了执行前的检查，任务完成度还要在执行后判断。

![从工具定义到可监督的交互轨迹，依据 Kimi K2 图 8 整理](images/kimi-tools.svg){#fig-kimi-tools}

回到显存问答，检查工具调用 ID 是否匹配、参数是否为 500 亿和 2、返回值是否等于二者乘积、最终答案是否区分 GB 与 GiB。通过后，原始消息和工具结果一起保存，送进训练器的记录可压缩表示为

```text
input_ids = 前缀① | calculate#c1(…) <EOT> | 工具返回及助手头 | 100 GB … <EOT>
labels    = 忽略   | 调用的原始 ID         | 忽略             | 答案的原始 ID
```

## 监督密度与训练开销

设每条样本平均长度为 $\bar L$，10 万条样本训练两轮，处理量 $D=200000\bar L$。直接监督量为 $D_{\rm sup}=\rho_{\rm sup}D$，其中 $\rho_{\rm sup}$ 按全体非填充位置加权。下表按活跃参数 50B 和 40B 估算主矩阵计算 $6P_{\rm active}D$，暂不计注意力、重算和填充。

| 场景 | $\bar L$ | $\rho_{\rm sup}$ | 处理 token（M） | 监督 token（M） | 50B Dense 基线（EFLOPs） | 500B-A40 MoE 基线（EFLOPs） |
|---|---:|---:|---:|---:|---:|---:|
| Instruction SFT | 2,048 | 50% | 409.6 | 204.8 | 122.88 | 98.30 |
| Reasoning SFT | 8,192 | 80% | 1,638.4 | 1,310.72 | 491.52 | 393.22 |
| Agent SFT | 16,384 | 35% | 3,276.8 | 1,146.88 | 983.04 | 786.43 |

Agent SFT 处理约 **32.77 亿** Token，是 Reasoning SFT 的两倍，直接监督量却从约 **13.11 亿降至 11.47 亿**。在工具日志里追加一段详细诊断，序列更长，助手动作可能一个都没增加。排查成本时同时记录处理量、监督量和每千个监督位置的 GPU 时间。

::: {.callout-note collapse="true"}
### 进阶阅读：指令泛化与动态权重

Instruction Tuning 把多种任务转写成「用自然语言说明要求 → 生成对应输出」的共同接口。FLAN [[6]](#ref-6) 将六十余个数据集按任务簇组织，训练时留出完整任务簇，再做零样本测试。例如用翻译、常识推理、情感分类等任务训练，再检查模型能否遵循自然语言推断指令。论文 Figure 1 展示了这一路径，任务簇留出使评测能测试跨任务迁移。InstructGPT [[7]](#ref-7) 则用标注员示范训练初始 SFT 策略，再采样候选回答供偏好标注和后续训练。两项工作分别说明了 SFT 的多任务泛化设计和它在多阶段流程中的作用。

LIMA [[8]](#ref-8) 用 1,000 条精心组织的示范微调 65B 基座，在其开放式评测中观察到显著的回答行为变化，并提出表层对齐假设。这个结果支持一种解释：当基座已经会做某些任务时，少量示范就可能教会它何时以及如何调用已有能力。评估能力获取需要更严格的对照。比如比较基座在充分提示下是否已经会做显存换算，再检查微调后能否处理训练中留出的工具 schema、精度和量化分组组合。格式改善、已知能力更容易被引出，以及掌握新协议或求解程序，可以同时发生。随着基座增强，简单问答的边际收益可能缩小，新工具和新任务分布仍然需要示范。

示范可以来自人工，也可以由 LLM 生成。Self-Instruct [[9]](#ref-9) 从少量种子扩展指令和对应实例，并筛除无效、重复或过于相似的样本。教师生成的文本作为硬目标时，学生只看到被选中的 token。若训练端读取教师的词表分布并最小化分布距离，则属于另一种监督接口。

### 从固定权重到动态权重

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

下面的曲线以当前正确 token 概率 $p$ 为横轴，仅观察目标 logit 梯度绝对值。标准 SFT 的 $1-p$ 单调下降，DFT 的 $p(1-p)$ 在 $p=0.5$ 时取峰值 $0.25$，固定权重只把标准曲线乘一个常数。把 $p$ 调到 $0.05$ 可看到 $0.95$ 与 $0.0475$ 的差距。两条曲线在 $p\to1$ 时都趋近零。

<iframe src="images/sft-lab.html?mode=gradient" title="SFT、固定加权和 DFT 的局部梯度曲线" width="100%" height="650" style="display:block;border:0;" loading="lazy"></iframe>

Compatibility-Aware DFT [[11]](#ref-11) 把调整延伸到样本层。它用模型对整条示范的似然构造随训练变化的兼容性，调节样本贡献，并研究对持续低兼容样本做延迟、低频改写。这里要区分「模型当前能否跟上示范」与「示范是否正确」。改变表达风格可能提高兼容性，也可能删掉原本要迁移的困难步骤。比较方法时需要分别检查新技能子集、训练外任务和原有能力。
:::

::: {.callout-note collapse="true"}
### 进阶阅读：DSA 索引、长序列计算和激活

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
:::

## 总结与思考

把工具返回换成「参数类型错误」，保留用户问题。第一次生成的前缀应当完全相同，第二次的监督目标要改为修复调用。若预处理后两个样本的第二段前缀仍相同，应该检查哪一步？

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
