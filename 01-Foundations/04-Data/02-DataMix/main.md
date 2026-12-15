<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.2 大模型训练数据 (DONE)

假设一个代码仓库里有 100 份源文件、20 个已修复的 Issue、30 个 Pull Request 和 50 个单元测试。用它做预训练，可以让模型根据上文续写一行代码。用它做 Agent 训练，可以把环境恢复到修复前的提交，让模型自己查找文件、修改代码并运行测试。两次训练读取的是同一项目，监督信号却有不同的来源。前者在文档里已经写好，后者要等模型行动、环境执行之后才能取得。

一条通过测试的修复轨迹可以回到示范池，供下一版模型模仿。这样，上一轮训练的产物就成为下一轮的数据。@fig-training-lifecycle 给出推理模型的一条代表性路线。每一行都有自己的输入、学习目标和模型版本，各阶段共享配比、采样与组批机制。实际训练可以跳过中间训练或冷启动，也可以多次回到同一阶段。

![数据资产、模型版本与训练阶段的对应关系](images/training-lifecycle.png){#fig-training-lifecycle}

## 训练数据生命周期

5.1 交给训练端的是一份冻结的 Manifest 和它索引的分片。沿用上一节的清单示例，样本 `attention-017-rewrite-1` 从 `crawl-017` 派生，生产配方为 `web-clean-v3`，位于 `tokens-0002.bin` 的半开区间 $[2048,2176)$。用 `dense-v1` 解码时，训练端应读到 128 个 token。切换分词器后，原偏移需要重新核对。[5.1 数据流水线](../01-DataPipeline/section.qmd)

训练端另存一份配方，固定域权重、随机种子、阶段、截断规则和预算。假设一次训练读取上述区间的前 96 个 token，在单段因果语言建模下，首位置没有段内前驱，在其余位置均监督的约定下能构造 95 个预测目标。将 `batch_id`、样本 ID、读取子区间、96 个处理位置和 95 个监督位置一起记入账本，就能从一步参数更新反查源文档，也能区分同一记录的两次曝光。@fig-manifest-ledger 展示这个教学接口。评测结果可反馈到下一版配方，合成样本仍按父 ID 继承数据划分。

![从数据资产、训练配方到一次参数更新的消费记录](images/manifest-ledger.png){#fig-manifest-ledger}

本节追踪各种数据何时参与训练，以及回流后怎样计量。构造新样本的方法见 [5.3 数据合成与蒸馏](../03-DataDistillation/section.qmd)，模态表示与对齐见 [5.4 多模态数据](../04-MultimodalData/section.qmd)，选择能力指标及隔离评测集见 [5.5 大模型测评](../05-ModelEval/section.qmd)。

### 从目标能力到训练数据

先把“会建模”改写成一个能验收的动作，例如在指定客厅中恢复茶几位置，保持其余家具不动。考察基础模型时，分别给它 API 文档、可执行环境和运行后的观察。如果它能写对位移代码却总是选错对象，第一批示范应包含从场景树定位对象的过程。再收集一万段平移代码，对这个缺口帮助有限。

|目标能力|已有基础数据|第一批示范|后续反馈|
|---|---|---|---|
|数学推理|教材与公式|可核验的推导|数值代入或证明检查|
|编程|仓库与 API|定位、修改与复测|隐藏测试与回归结果|
|Blender 建模|图形学、脚本与资产|选取、编辑与复位|几何误差、渲染与误改检查|
|办公软件|文档与工作簿|公式及跨表操作|更换输入后重算文件|
|长程 Agent|工具协议与工作流|中断后恢复任务|跨步骤状态与最终交付|
|视频生成|视频与描述|按条件生成和局部编辑|时间一致性与偏好|
|具身操作|视频、传感器与动作|遥操作示范|仿真探索与实机反馈|

这几列可以同时供数。互联网资料解释坐标系，专家定义可接受的误差，教师生成候选脚本，解释器报告执行结果。交互记录补上纠错过程，仿真器改变初始条件，当前策略继续搜索新路径。统计覆盖度时，应按资产家族、动作类型和失败原因分桶。同一间客厅的千次平移仍只覆盖一种布局。

### 数据资产与学习信号

把静态样本写成 $d=(x,c,y,s,m)$。$x$ 是输入或观测，$c$ 是条件，$y$ 是要预测的对象，$s$ 说明如何形成监督，$m$ 保存出处、版本与采样属性。Document 保留原文边界，Sample 是一次交给模型的实例，Pair 还记录两个候选在同一条件下的关系。@fig-supervision-types 中，偏好数据的两个答案共享 prompt，因而可以约束相对顺序。把它们拆开，会丢失这层信息。

![五种数据结构及其提供的监督](images/supervision-types.png){#fig-supervision-types}

在线交互首先交付任务 $q=(x,\mathcal E,V,\mathcal C)$，分别给定输入、环境、验证器与执行约束。固定任务后，策略 $\pi_\theta$ 与环境共同诱导轨迹分布 $\tau\sim P(\tau\mid q,\pi_\theta,\mathcal E)$。Trajectory 是记录下来的状态与行动序列，Episode 则有明确的重置条件和结束原因。模型更新后，即使重新派发同一任务，也可能走向不同状态。静态训练可从分片与采样器恢复，在线训练还需恢复策略版本、任务队列和未完成的交互。

### 同一数据在不同训练阶段的用途

同一个 Issue 可以产生四种训练输入（@fig-repository-lifecycle）。预训练读取修复涉及的文件，中间训练把调用者与依赖放进同一上下文，SFT 给出经过复核的修复轨迹，RL 则只暴露旧代码、问题描述、工具和判分规则。目标补丁可供离线评审，若它出现在 Agent 初始工作区，成功率便不再衡量独立修复能力。

![同一代码仓库在四个阶段的用途](images/repository-lifecycle.png){#fig-repository-lifecycle}

再取一段机械臂抓杯子的视频。图文模型可以用关键帧与描述学习匹配，视频生成模型可在文字条件下重建运动，世界模型则把抓取前的观测和动作作为条件预测后续观测。若记录里只有摄像头帧，无法区分“夹爪主动闭合”与“杯子被外力推走”，动作条件预测还需要对齐控制日志。资产能支持哪些目标，首先取决于采集时保留了哪些变量。

这些阶段也适用于不同的输入载体，但并非每类模型都要经历在线 RL。扩散模型可直接学习去噪，语音模型要对齐说话人、声学序列与轮次，动作模型还要保留控制时刻。@fig-model-families 列出了各条路线可以复用的资产与各自新增的条件。比较它们的数据规模时，必须说明一条样本代表文档、音频片段还是完整 episode。

![五类模型的数据生命周期与可选训练阶段](images/model-families.png){#fig-model-families}

## 预训练数据

预训练的采样单位决定了条件分布。把文件切成互不相见的函数片段可以保留语法和局部语义，但导入语句、类定义与调用点若总被切开，模型就很少有机会利用跨文件线索。提高 token 预算也无法恢复被预处理永久拆散的关系。

### 文本与代码数据

Common Crawl 提供网页抓取快照，C4 和 FineWeb 从网页构造训练语料，The Pile 与 Dolma 则把多种来源组织成集合。数学和科学文本还要保住公式与上下文、表格与单位、论文内部引用的关联。比较数据处理方案时，DataComp-LM [[2]](#ref-2) 固定训练和评估设置，FineWeb [[1]](#ref-1) 通过消融比较筛选与去重选择，使数据本身的贡献有可比的基线。

FineWeb [[21]](#ref-21) 的一个实际样本来自 `sample-10BT/train` 第 3 行（从 0 起算）。它保留了网页标题、抓取批次和语言分类结果。下面节选原字段，`text` 仅列首行。

```{.json .chapter-code}
{"id":"<urn:uuid:c970d9a2-a5ce-4050-9ea3-58d7bbd609a8>",
 "text":"Free the Cans! Working Together to Reduce Waste",
 "dump":"CC-MAIN-2013-20","date":"2013-05-18T05:49:03Z",
 "language":"en","language_score":0.9323602318763733,"token_count":575}
```

原行还有网页 `url` 和 WARC 的 `file_path`。导入 Manifest 时可用它们定位来源，用 `id` 连接原记录；训练分片中的区间要用本次 tokenizer 重新生成。`token_count=575` 描述上游对完整文档的计数。一份预算若按新切片读取三次，账本应增加三次实际读取量，唯一文档数只增加一。

FineWeb 团队把两个版本的 WARC 提取文本分别用于训练。@fig-paper-fineweb 的横轴是已消费的训练 token（十亿），纵轴是多项任务的聚合准确率。蓝线使用提取后的网页文本，橙线在此基础上增加基础过滤。在相同的横坐标比较两条线，就能把语料选择造成的差别与增加训练预算造成的差别分开。这项对照使用约 28B 训练 token，图中的差值只对应这组消融条件。

![基础过滤在固定训练预算下的消融。Penedo 等，FineWeb，原论文 Figure 2 [[1]](#ref-1)](images/fineweb-base-filter.png){#fig-paper-fineweb width=73%}

组织上下文时，文档级样本以 EOS 标明边界（@fig-corpus-context），仓库级样本按项目关系组织多个文件，交错文档则保存图像、文字和视频的原始顺序。EOS 是模型可学习的分隔符。若要求两个样本严格独立，还要让注意力算子读取边界。对于多语言文本，同一批字符用不同 tokenizer 编码后的长度也可能不同，因此唯一语料规模和领域配比应注明 tokenizer 版本。

![从独立文档到仓库上下文与交错文档](images/corpus-context.png){#fig-corpus-context}

对于代码补全，还可以切出前缀 $P$、中段 $M$、后缀 $S$。@fig-fim-sequence 的下行把 $S$ 提前，模型在生成 $M$ 时就能同时利用前后两个条件。训练仍可用因果语言建模，改变的是序列化方法。生成中段的损失为 $-\sum_j\log p_\theta(M_j\mid P,S,M_{<j},\text{控制符})$。实现时须记录切点，并在截断后检查目标中段是否仍有有效位置。

![Prefix–Suffix–Middle 顺序的 FIM 样本](images/fim-sequence.png){#fig-fim-sequence}

### 多模态与生成数据

一张图和对应描述可以组成对比学习的正对，其他样本可用来构造负例。交错文档还要保存图文顺序，音视频数据则要把音轨、视频帧和字幕映射到同一时间轴（@fig-aligned-media）。“汽车接近路口”对应一段帧区间，只按文件名关联会失去事件发生的时刻。语音生成还可能需要说话人、韵律条件与声学 token。Qwen3.5-Omni [[3]](#ref-3) 的全模态路线提供了联合处理这些输入的实例。

![配对、交错与音视频时间对齐](images/aligned-media.png){#fig-aligned-media}

例如，一条离线记录可以保存为 `{"image":"robot_001.png","caption":"机械臂正在抓取桌面上的杯子","width":1024,"height":768,"quality_score":0.93}`。其中的分辨率供分桶，caption 供条件编码，质量分供采样器使用。重新描述图像可补充物体位置和动作细节，描述中也可能混入画面无法支持的断言。以噪声预测参数化为例，编码器得到 $z_0$，训练时再抽时间步 $t$ 和 $\epsilon\sim\mathcal N(0,I)$，构造

$$
z_t=\alpha_t z_0+\sigma_t\epsilon,\qquad
\mathcal L=\mathbb E_{z_0,c,t,\epsilon}\left[\|\epsilon-f_\theta(z_t,t,c)\|_2^2\right].
$$

同一张图像可以对应许多不同的去噪目标（@fig-diffusion-sample）。缓存 latent 可以节省重复编码，但要记录 VAE 版本以及所用裁剪、缩放方式。同一 latent 可在不同 $t$ 上重复使用。流匹配则按路径构造速度目标，JEPA 类方法用可见上下文预测被遮挡区域的目标表示。世界模型若以动作为条件，还要在 episode 边界内选择历史窗和未来窗，避免从下一条视频取到伪造的“未来”。

![从图文数据资产构造扩散训练样本](images/diffusion-sample.png){#fig-diffusion-sample}

回到抓杯子的视频，动作条件世界模型可使用 $(o_{1:t},a_{t:t+h-1},o_{t+1:t+h})$ 构造预测窗。滑动窗口提高了训练样本数，相邻样本却共享大量帧，所以评估应按 episode 或场景划分。Cosmos 3 [[19]](#ref-19) 的资料展示了语言、视觉、音频与动作的联合处理。账本可按独立场景、轨迹时长、未来窗跨度及闭环任务成功率分别记录覆盖与效果。离线未来预测、模仿学习以及闭环策略改进各自可以使用同一资产的不同视图。

@fig-cosmos-gripper 是 Cosmos 3 官方演示提供的实际输入。任务要求把桌上的花放进红色瓶子，并用图像坐标表示夹爪应经过的位置。此时红瓶与另外两只瓶子的区别是语言条件的一部分，花和夹爪的相对位置则来自像素。这个样例可用来检查目标定位和二维路径；若要学习可执行的物理动作，还需相机标定、深度或机器人状态以及控制时间戳。读者可以在原演示的 *Vision-Language Reasoning* 区域逐点查看轨迹。

![机械臂、目标花朵与容器的输入观测。NVIDIA Cosmos Lab，Cosmos 3 官方轨迹推理样例 [[19]](#ref-19)](images/cosmos-gripper-input.png){#fig-cosmos-gripper width=80%}

Open X-Embodiment 的 Berkeley Cable Routing [[30]](#ref-30) 则同时保留观测和动作。在 0.1.0 版 test 首个分片的第一条 TFRecord 中，指令是 `route cable`，四个相机视角各有 17 个 PNG 观测。对应的 `robot_state` 展开为 $17\times7$，平移 `world_vector` 和旋转 `rotation_delta` 各为 $17\times3$。取第 $t$ 步观测和动作预测下一步时，须检查 `is_last` 并丢弃跨终止位置的窗口。这个留出集记录只用来说明字段；训练配方应从 train 划分抽样。

### 数据规模与训练预算

令 $D_i$ 为域 $i$ 在固定去重和分词口径下的唯一 token 数，$T_i$ 为实际送入训练的 token 数。平均曝光 $E_i=T_i/D_i$ 的单位是次。5T 唯一 token 支撑 20T 训练 token 时，整体平均为四次。各域内若按质量加权，单文档的实际次数可能远离这个均值。有放回抽样时，平均一次曝光也不能保证覆盖了每个文档。

Chinchilla [[4]](#ref-4) 的计算预算研究把模型规模和训练 token 数作为联合决策变量。采用矩阵乘加计两次运算、反向约为前向两倍的粗估，权重主导的 Dense 模型有 $C\simeq 6NT$。这里 $T$ 是实际处理量。对采用稀疏路由的模型，还需识别每 token 激活的矩阵，对长上下文还需另计注意力对数。下文用仓库估算器分别核算两个冻结架构。

## 中间训练数据

基础模型会写局部代码，仍可能在真实仓库中找错文件。如果直接让它反复试错，一个稀疏的最终奖励很难指出它在哪一步失去了上下文。中间训练把跨文件依赖、长文档推理、工具调用和执行痕迹提前放进训练分布，改变进入在线探索时的起点。

沿用前面的修复任务，中间训练可以保留调用者、被调用函数和对应的构建日志，仍用下一个 token 作为目标。与 SFT 的区别在于，这时没有指定要模仿的 Assistant 回复。Continued Pre-training 描述从已有权重继续优化，Mid-training 描述为下一阶段准备能力，Annealing 描述后段学习率或数据配比的调度。一次提高长文本权重、同时衰减学习率的训练，可以兼有三种属性。

长上下文数据可来自完整书籍、跨文件项目和围绕同一事实组织的多文档证据。单纯拼长序列只能增加长度，无法保证目标需要远距离证据。可以构造一组消融，把调用点保持不变，只删除远端类型定义，观察验证损失和修复成功率是否随之变化。对机器人视频则可延长观测跨度、加入时间对齐的控制量，用跨时刻目标检验模型是否利用了动作先验。

Ai2 的 Olmo 3 Model Flow [[5]](#ref-5) 给出了可追踪的阶段检查点与数据来源，其中 Dolmino 从约 2.2T token 池抽出 100B 训练 token，混合数学、科学、代码、指令遵循和阅读理解。随后 Longmino 从约 639B 的候选池抽取约 50B token，用长文档与中间训练数据学习远距离依赖。这四个数字分别计量可选资产和实际消费。面向 Agent 的开放中间训练工作 [[6]](#ref-6) 把打包的仓库、PR、提交历史和构建日志与少量 Agent 轨迹混合。在 Nemotron 3.5 Lightning 上，增加 500B token 中间训练并保持后续完整 SFT 相同，SWE-bench Verified 从 60.7 提升到 64.5。这里比较的是相同后训练条件下的最终表现。

可从较早的 Dolmino Mix 1124 [[28]](#ref-28) 看出一份中间训练配方如何保留通用能力。其 DCLM 分片首条记录是一篇关于 EADS 更名的航空业文章，`source="dclm-hero-run-fasttext_for_HF"`，`version="1.0"`，`attributes` 中教育分数的跨度记录为 `[0,3558,2.0]`。文本仍能直接构造续写目标。把它与数学、代码样本混采，改变的是接下来一批数据的组成。1124 是这里用于检查字段的独立版本；上面的 Olmo 3 预算来自相应技术报告。

Olmo 3 分别发布预训练、中间训练和长上下文检查点，可以在后训练前直接测量基座能力的变化（@fig-paper-olmo）。右侧 SFT、DPO、RL 则使用后训练评测。图的左右纵轴分别为 Base Eval Average 和 Post-train Eval Average；比较某一侧的变化时须沿同一套评测读数，不能用两侧端点相减估计 SFT 的增益。

![开放检查点与阶段评测的对应关系。Ai2，Olmo 3 技术报告，原论文 Figure 1 [[20]](#ref-20)](images/olmo-model-flow.png){#fig-paper-olmo}

工程评估应同时保留原分布的验证集，并固定后续 RL 的任务与生成预算，分别测量通用能力保持、初始成功率和达到目标成功率所需的轨迹数。

## 监督微调与冷启动数据

SFT 的示范回答决定模型应该输出什么。面向 RL 的冷启动还要考虑示范如何改变最初几轮探索。例如一个模型学会读取失败日志、修改一行代码再重试，可能第一次就到达此前从未访问过的环境状态。数据设计需要同时看示范质量和可执行行为的覆盖。

### 对话数据与 Loss Mask

Tülu 3 [[22]](#ref-22) 的训练记录 `oasst1_3407` 来自 `ai2-adapt-dev/oasst1_converted`。这是一段西班牙语对话，前两条消息从问候开始，第二轮用户想找话题消遣，助手请对方选择感兴趣的主题。原始 `messages` 中四个角色按 `user → assistant → user → assistant` 排列，记录没有预先存好的 token 或标签。

|消息位置|真实 `role`|真实 `content` 节选|
|---|---|---|
|0|user|Hola, cómo estás?|
|1|assistant|Muy bien y dispuesto a ayudarte.|
|2|user|Simplemente quería tener una conversación|
|3|assistant|Claro, ¿qué tema te interesa?|

使用 Tülu 3 8B [[29]](#ref-29) 发布的模板和分词器对**完整四条消息**编码，关闭额外特殊符插入，得到 115 个输入位置。按本文的 Assistant-only 口径，两个回答正文和各自的 EOS 共占 59 个监督位置。下面是零基半开区间 $[12,20)$ 的实际切片，角色标记末尾之后，第一个回答从 ID 44 开始。[样本与版本](images/public-records.json) 和 [分词示例](images/tokenize-dialog.py) 可以复算完整数组。

```{.python .chapter-code}
input_ids[12:20] = [91, 78191, 91, 397, 44, 4168, 14707, 379]
labels[12:20]    = [-100, -100, -100, -100, 44, 4168, 14707, 379]
```

两个回答的监督区间是 $[16,35)$ 和 $[75,115)$。@fig-assistant-mask 的灰色位置仍参与前向计算，绿色位置对应损失的 59 个目标。某些模板对 Assistant 角色标记也加监督，是否包含 EOS 决定模型从哪里学习停机。设 $m_t\in\{0,1\}$ 标记目标 token，单批的 token 平均损失为

$$
\mathcal L_{\rm SFT}=-\frac{\sum_t m_t\log p_\theta(x_t\mid x_{<t})}{\sum_t m_t}.
$$

![Tülu 3 两轮真实对话的输入 ID、回答区间与 Loss Mask](images/assistant-mask.png){#fig-assistant-mask}

拼接多轮对话时，应按轮标记各条回答。截断可能令整条样本都变成 prompt，分母为零时应剔除或在批级安全跳过。分布式训练按全局有效 token 数归一化，可以避免每卡分别求均值导致短回答获得更大权重。图像编辑指令的源图与操作描述可作为条件，语音对话还要保留说话人和轮次边界。

### 推理能力的冷启动

推理示范要同时检查最终答案和解题过程。OpenThoughts3-1.2M [[23]](#ref-23) 的 `train` 第 605014 行来自 `ai2-adapt-dev/openmath-2-math`，`domain="math"`，`difficulty=null`。`conversations` 的两项分别用 `from="human"` 和 `from="gpt"` 标记，题目和示范都在各自的 `value` 中。题目要求从 100 到 999 均匀抽数，求“可被 3 整除、数字未严格递增”的概率。示范先数出 300 个整除项，再排除 30 个递增项，最后给出 $270/900=3/10$。枚举 900 个数即可独立核验这个结果。验证是本文加的步骤，原行没有单独的验证结果字段。它展示了公开推理 SFT 的数据形态，DeepSeek-R1 报告没有发布与该行对应的冷启动原样本。

构造示范时可以对同一题采样多条路径（@fig-reasoning-candidates）。相同的终值有时来自中间错误抵消。先核对步骤，再保留不同的有效解法，才能同时控制推理质量与回答长度。工具任务还要检查调用参数和返回顺序；只保留每步都成功的记录，会丢掉如何根据失败反馈修复的示范。

![多候选推理的答案验证与过程筛选](images/reasoning-candidates.png){#fig-reasoning-candidates}

冷启动影响后续 RL 的一个可测量量是初始策略在同一批任务上的单次成功率。设每题独立生成 16 条轨迹，奖励仅为对或错。若单次成功率从 1% 提高到 20%，全错组从 $0.99^{16}=85.15\%$ 降至 $0.8^{16}=2.81\%$；同时含成功和失败的组从 **14.85% 升至 97.19%**。前一种策略平均要生成约 100 条才遇到一次成功，后一种约需 5 条。可在 @fig-rl-lab 改变组大小和采样相关性复算。这是两种假设策略的比较，不是 R1 的冷启动消融结果。成功率接近 1 时，全成功组同样失去组内奖励差异，R1-Zero 则提供了直接从基座探索的路线。

### 专业技能与 Agent 冷启动

先让基础模型在固定预算内试做一批开发任务。任务分成选取、移动、恢复和交付四步，每一步都记录进入数与通过数。假设 100 次尝试中只有 60 次选对茶几，其中 54 次位移正确，那么端到端通过这两步的比例是 54%，而选对后的位移成功率是 90%。直接按最终失败数补平移脚本，会把上游选错对象的 40 次也算到坐标变换上。

|子能力|首批数据从哪里来|独立验收与补数方向|
|---|---|---|
|API 调用|版本化文档、最小可执行脚本|检查异常类型，补接口迁移示范|
|对象选择|设计师标明同名对象和层级|比对对象 ID，补遮挡和同名干扰|
|空间变换|程序产生平移、旋转与父级变换|量世界坐标误差，补坐标转换|
|几何与材质|工程部件、修改器和贴图|检查拓扑、尺寸、材质依赖|
|异常恢复|教师重放失败并修复|比较修复前后状态，保留触发观察|
|交付|专家演示打包、重载和继续编辑|在干净目录复测，补外部依赖缺失案例|

每个能力桶至少同时报告独立资产数、首次成功率和每条合格轨迹的成本。按源资产聚合后再比较新旧策略，避免一个高频客厅反复出现，掩盖其余布局上的失败。

有了成品，专家可以只示范难以从终态反推的决策，例如两个同名对象中该编辑哪一个。程序保存原场景、扰动目标对象，教师在副本上尝试恢复。筛选时单列“首次成功”和“发现错误后恢复”两个桶。后者要保留触发修正的观察，例如桌子朝相反方向移动后，模型检查父对象旋转，再改用世界坐标。

在独立同分布的二元奖励下，每组 $G$ 条轨迹全错的概率为 $(1-p)^G$，同时出现两种奖励的概率为 $1-p^G-(1-p)^G$。取 $G=16$，可读出 @fig-rl-lab 中独立采样曲线的几个工作点。

|单次成功率|全错组|奖励有差异的组|
|---:|---:|---:|
|0.1%|98.41%|1.59%|
|1%|85.15%|14.85%|
|5%|44.01%|55.99%|
|20%|2.81%|97.19%|
|50%|0.0015%|99.997%|
|99%|$10^{-30}$%|14.85%|

若策略连工具都很少调通，先补短示范更容易获得正反馈。若同一任务已有稳定的成败差异，就可以直接探索。几乎次次成功的桶可增加遮挡或引入父级变换。这个判断适用于依赖组内奖励差异的更新，轨迹共享同一个错误计划时，独立假设会高估有效组数。

一次失败的测试可以成为下一步修复的条件（@fig-tool-demo）。若删掉中间观察，仅保留两次修改，会把第二次动作变成缺乏依据的示范。一个可重放样本应至少保存有序消息、工具版本、参数与结果、退出原因，并标记哪些段由策略生成。后面算例会用长工具返回量化这种上下文成本。

![包含失败、反馈与修复的工具示范](images/tool-demo.png){#fig-tool-demo}

## 强化学习与交互数据

监督学习可提前准备答案，在线 RL 则先准备能执行的任务。一个代码任务可只交付仓库快照、Issue、允许的工具、十秒超时、最大生成长度和独立测试集。例如下面的任务记录把验证器绑定到不可变快照，超时和长度预算随任务一起派发。

```{.json .chapter-code}
{"task_id": "repo-total-017", "snapshot": "repo-snapshot-17",
 "prompt": "修复 calculate_total 对空列表的处理",
 "tools": ["read_file", "edit_file", "run_tests"],
 "verifier": {"kind": "unit_test", "suite": "totals-v3"},
 "max_output_tokens": 8192, "timeout_seconds": 10}
```

正确补丁可以有多种，验证器检查可观察的行为。训练集中的公开测试与留出测试应分开，否则系统可能只学会满足这几个断言。

### RL Task 与 Experience Batch

对同一输入采样四次，可能得到长度不同、终局奖励也不同的回答（@fig-rollout-batch）。生成 worker 记录 token、策略版本与逐动作 logprob，执行器记录观测和终止原因，验证器再返回标量奖励。组装器按 task、group 和 trajectory ID 关联它们，构造带掩码的 Experience Batch。低奖励轨迹与成功轨迹共同提供比较信号，只保留成功者会改变在线更新的分布。

DAPO-Math-17k [[24]](#ref-24) 的原始 Parquet 首行提供了一个几何任务。其 `data_source="math_dapo"`、`ability="MATH"`，用户消息要求根据三角形的角与长度关系推导答案；`extra_info.index` 为 `9a9b6eb4-a1cb-49d1-8c1e-62eaf2f74079`。读取时只把 `prompt` 编码为策略输入。`reward_model={"ground_truth":"34","style":"rule-lighteval/MATH_v2"}` 交给判分端。这里的 `reward_model` 描述规则判分所需的信息，拆分好任务不等于已经得到一次奖励。

![变长候选、二值奖励与策略更新](images/rollout-batch.png){#fig-rollout-batch}

保留这道 DAPO 题的真实标准答案，把生成过程缩到可以逐项检查的大小。以下是教学策略采样两次后的实际输出。用 `[31,32]` 代指题面，5 表示中间动作，终止 token 7 解码为 34，6 解码为 33。示例判分器比较整数答案，产生一对二值奖励。冻结策略在首步给 5、6、7 的概率分别为 0.3、0.3、0.4，生成 5 后两种答案等概率。按长度排序后短轨迹在前，0 为 padding。轨迹和行为概率来自教学策略；DAPO 提供的是题面与答案。[配套 Python 实例](images/batch-example.py)

```{.python .chapter-code}
input_ids     = [[31,32,7,0], [31,32,5,6]]
response_mask = [[ 0, 0,1,0], [ 0, 0,1,1]]
old_logprobs  = [[ 0, 0,-0.9163,0], [0,0,-1.2040,-0.6931]]
rewards       = [1, 0]
advantages    = [[0,0,0.5,0], [0,0,-0.5,-0.5]]
group_id      = [17,17]
trajectory_id = [1,0]
policy_version = ["v3","v3"]
```

短轨迹的动作对数概率为 $\log(0.4)$，长轨迹末动作的对数概率为 $\log(0.5)$。数组按**被选中的动作 token** 对齐，取当前策略概率时用前一位置的 logits。此例的优势仅减组均值 0.5，逐动作广播，提示与 padding 的占位值由掩码排除。若组装器只重排 ID，旧概率就可能配到另一条轨迹。为此实例连同组号、策略版本和旧概率整行排序，然后按轨迹 ID 检查对齐。

预算表里的平均输出长度也会随策略更新。@fig-paper-r1 中，DeepSeek-R1-Zero 的横轴为 RL 训练步数，纵轴为每条响应的平均 token 数。到约 8,000 步时，深蓝线已经从训练早期的几百 token 升至数千。即使任务数和每题候选数相同，后段要生成和存储的 token 也会显著增加。这是 R1-Zero 训练集上的观测，下面的成本实验允许单独改变平均长度来检验这种影响。

![RL 训练期间平均响应长度的变化。DeepSeek-AI，DeepSeek-R1 初版报告，原论文 Figure 3 [[11]](#ref-11)](images/r1-zero-response-length.png){#fig-paper-r1 width=82%}

反馈的类型决定可重用的字段。对两个候选的相对偏好可构造 $(x,y^+,y^-)$ 训练奖励模型或用于 DPO，单个评分可做点式监督。Outcome reward 只评估终局，process reward 需要定位到步骤，环境奖励可来自任务状态。混合正确性、风格、延迟和工具成本时，应保存分项及权重版本。测试超时、环境崩溃和答案错误需要独立编码，后续才有可能重新评价。

例如 UltraFeedback [[27]](#ref-27) 首条记录针对同一条 C++ 编程指令保存了四项 `completions`。其中 `starchat` 和 `alpaca-7b` 的 `annotations.helpfulness.Rating` 分别为字符串 `"5"` 和 `"2"`。若明确只按 helpfulness 配对，可以选前者为 chosen、后者为 rejected；原记录保留的是多维评价。这样的偏好对可监督奖励模型，在线策略产生的动作和行为概率仍须在 rollout 时记录。

对专业软件，可以把可重放记录写成 $D_i=(g_i,s_0,\mathcal A,\mathcal E,\tau_i,V_i)$。目标 $g_i$ 和初态 $s_0$ 定义任务，动作集 $\mathcal A$ 和环境 $\mathcal E$ 决定可执行的操作。轨迹 $\tau_i=(o_0,a_0,o_1,\ldots,a_{T-1},o_T)$ 交替记录观察与动作。验证器 $V_i$ 可读取隔离保存的目标状态。下面是教学记录，坐标采用米，动作在世界坐标系中执行。

~~~json
{
"task_id": "placement-001",
  "task": "按参考图恢复茶几的位置",
  "environment": {"software": "Blender 4.3.2", "scene": "room.blend", "seed": 42},
  "asset_hash": "sha256:<资产摘要>",
  "camera_config": {"type": "ORTHO", "scale_m": 3.1, "resolution": [720, 470]},
  "policy_version": "student-07",
  "visible": ["initial.png", "reference.png"],
  "actions": ["inspect", "translate"],
  "trajectory": [
    {"t_ms": 0, "action": "inspect", "object": "Coffee table", "xyz": [0.8, 0, 0.006]},
    {"t_ms": 820, "action": "translate", "delta": [-0.8, 0, 0], "view": "after.png"}
  ],
  "termination_reason": "submitted",
  "audit": {"verifier_version": "placement-v1", "error_m": 0,
            "reward_components": {"position": 1, "preservation": 1}}
}

~~~

摘要占位符和时间戳用于示意。外部验收服务按任务 ID 保存目标工程与阈值，执行环境仅挂载初始副本。采样器只把截至当前的可见历史交给模型。归档时再关联资产摘要、相机、策略版本和验收日志。若把末尾的审计字段拼回初始提示，就泄露了未来反馈。

|用途|训练器或评测器读取的内容|
|---|---|
|SFT|已验收轨迹中的动作，观察作为上下文|
|DPO|相同任务和初态下有可靠优劣顺序的两条轨迹|
|RLVR|任务、环境和可计算的奖励规则|
|在线 RL|当前策略实际采集的轨迹及对应策略信息|
|蒸馏|强教师通过验收的动作和修复路径|
|评测|按资产家族独立隔离的初态、验收器与预算|

### 任务难度与动态采样

对同一任务，若每条轨迹以概率 $p$ 独立通过二值验证，$G$ 条候选中成功数 $K\sim\mathrm{Binomial}(G,p)$。全对与全错互斥，故 $P(0<K<G)=1-p^G-(1-p)^G$。当 $p=0.5,G=8$ 时两端各占 0.39%，中间占 99.22%。仅依赖组内相对奖励时，常数奖励组无法产生这一项的相对优势。DAPO [[8]](#ref-8) 的动态采样会筛掉组内准确率为 0 或 1 的组，并继续采样补足更新批次。

@fig-rl-lab 对照小组和大组的曲线。对 $Q$ 个任务，轨迹数为 $QG$，逻辑输入量为 $QGL_{\rm prompt}$，生成量为 $QGL_{\rm out}$。假设 10,000 个任务、每题 16 条、提示长 1,024、生成长 4,096，得到 160,000 条轨迹和 655,360,000 个生成 token。按假设的集群聚合速率 10,000 token/s，仅生成需 18.20 小时。共享前缀可减少物理 prefill，环境、验证和更新仍要另计。

将单次成功率调到 0.1%，图会放大到 0–1% 区间。设共享同一结果的组占 $q$，其余组独立，混合组概率为 $(1-q)[1-p^G-(1-p)^G]$。获得一万个混合组的期望轨迹数等于 $10000G$ 除以这个概率。把共享比例调到 100%，增加采样量也无法得到混合组。实验用集群实测或假设的总速率换算墙钟时间，再乘 GPU 数计算设备时间。

::: {#fig-rl-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#rl" title="二值奖励下有差异的任务组与生成预算" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/rl-lab.png" alt="二值奖励下有差异的任务组与生成预算的默认参数结果" style="display:none">

二值奖励下有差异的任务组与生成预算 · [独立打开实验](images/data-lab.html#rl)

:::

在实验中把“共享结果组”从 0 调到 25%，可以检验独立假设。设每组以概率 $q$ 共用一次伯努利结果，其余组独立采样，每条轨迹的边际成功率仍为 $p$。因此有差异的组概率变为 $(1-q)[1-p^G-(1-p)^G]$。在默认工作点，25% 的共享组使该概率从 97.19% 降至 72.89%，轨迹总数和预期通过数均不变。实验同时以固定种子逐组抽样，可将有限样本读数与解析值对照。这是刻画相关性的一种教学模型。

若固定的是轨迹总数 $R$，则预期有差异的任务组数为 $(R/G)[1-p^G-(1-p)^G]$。例如 $R=160000,p=0.2$，把 $G$ 从 8 提到 16，单组有差异的概率从 83.22% 升到 97.19%，可覆盖的组数却从约 16,645 降到 9,719。前一个指标适合衡量同题探索，后一个指标计量任务覆盖。实际任务的成功率不同，应先逐题算概率再平均；重复采样高度相关时，独立公式会高估多样性。按近期成功率分桶并保留探索配额，可在模型变强后逐步移入难题。

实际训练可以检查动态采样是否改善达到目标分数所需的更新步数。@fig-paper-dapo 的纵轴是 AIME avg@32，紫色为启用动态采样，青色为关闭。沿横向虚线读，两条轨迹抵达同一分数的位置相差数千步。横轴记录训练 step，换算端到端时间还要知道每步为凑够有差异的组额外生成了多少候选，以及这些候选能否并行生成。

![动态采样消融中的训练进度。Yu 等，DAPO，原论文 Figure 6 [[8]](#ref-8)](images/dapo-dynamic-sampling.png){#fig-paper-dapo width=82%}

### Agent 环境与异步数据

一次完整的修复可以包含读取、编辑、运行测试、再次修复（@fig-agent-episode）。代码任务要恢复初始提交、依赖和工具协议，GUI 任务要校验终态，具身任务还要固定重置分布并对齐动作和观测。搜索任务的检索快照和引用判断也属于环境版本。Kimi K2 [[9]](#ref-9) 的工具调用数据与联合强化学习提供了从任务构造到执行反馈的实例。

SWE-Gym [[25]](#ref-25) 的 `getmoto__moto-7365` 要修复 DynamoDB 模拟表更新时的数值精度问题。任务指向 `getmoto/moto` 的提交 `7f6c9cb1deafb280fe7fcc7551c38e397f11a706` 和版本 `5.0`。验证端应在对应实例环境中运行 `FAIL_TO_PASS` 中的 `test_update_item_add_float`，同时保持 `PASS_TO_PASS` 中原先通过的用例。任务行另有 `patch` 和 `test_patch`，策略初始上下文只需问题与旧仓库。版本串不能代替基础提交、依赖和项目发布的实例镜像。

实际工具返回也可能被序列化成普通消息。SWE-Gym 发布的 OpenHands SFT [[26]](#ref-26) 成功轨迹第 0 行处理的是另一项 mypy 任务，共 29 条 `messages`。第 2 条（从 0 起）是 Assistant 发出的 `str_replace_editor` 调用，`command=view`，路径为 `/workspace/python__mypy__0.820`。第 3 条以 `EXECUTION RESULT of [str_replace_editor]:` 开头，角色却是 `user`。按角色盲目提取“用户提问”会把目录列表当成新指令；训练时应利用工具协议识别观测，把下一个编辑或测试动作作为监督目标。

![修复任务中的动作、日志与终止状态](images/agent-episode.png){#fig-agent-episode}

异步生成缩短训练端等待，也会让长轨迹落后于当前策略。@fig-policy-versions 中训练 worker 已到 v104，队列里 v100、v101、v102 的版本差分别为 4、3、2。$\Delta v=v_t-v_b$ 可作队列统计。真正的动作分布偏移还要看相同状态下的概率比 $\rho_t=\exp(\log\pi_{\rm current}(a_t\mid s_t)-\log\pi_{\rm behavior}(a_t\mid s_t))$。生成时应留存行为 logprob、时间戳、采样配置、重用次数及终止类型。按版本差一刀切还可能优先丢掉执行时间最长的难题。GLM-5 [[10]](#ref-10) 对长程 Agent 任务的异步训练讨论了这类系统依赖。

![同一更新批次中的多版本轨迹](images/policy-versions.png){#fig-policy-versions}

## 数据回流与蒸馏

经过验证的成功轨迹可以进入示范池，同题候选可以配成偏好数据，环境错误则应留作修复任务。回流时保存父任务、生成检查点、验证器版本和去重键；这样另一轮训练读到相同答案时，可以查清是独立示范还是先前模型的输出。5.3 展开候选如何生成，本节追踪这些候选更新了哪个模型。

### DeepSeek-R1 与 Qwen3 的数据回流

@fig-r1-model-flow 中，DeepSeek-R1 [[11]](#ref-11) 的后续 SFT 和蒸馏分支都用到约 60 万条推理样本与 20 万条非推理样本。两条支路分别从论文中的 DeepSeek-V3-Base 和各自的学生基座开始。数据资产可去重登记一次，训练预算要按各支路实际读取的 Token 分开累计。候选的生成和拒绝采样见[第 5.3 节](../03-DataDistillation/section.qmd)。

![DeepSeek-R1 的检查点、验证与混合示范](images/r1-model-flow.png){#fig-r1-model-flow}

Qwen3 [[12]](#ref-12) 在长推理冷启动和 Reasoning RL 后，用继续 SFT 融合 thinking 与 non-thinking 模式，再进入 General RL。模板中的控制标记使同一个模型可以按条件选择行为，非思考样本提供直接回答的目标，复杂问题可保留长推理或工具辅助轨迹。混合时按条数均衡仍可能由长回答主导 token 平均损失，所以还应分模式审计监督 token 数、输出长度和各自的验证指标。

Qwen3 的旗舰模型在 Reasoning RL 后融合思考模式，再做 General RL；轻量模型从自己的基座出发，接收旗舰模型的蒸馏信号（@fig-paper-qwen3）。因而相同的 thinking / non-thinking 接口可以由两种训练路径得到，统计数据成本时要区分旗舰模型的在线探索与轻量模型的教师监督。

![旗舰模型的四阶段后训练与轻量模型的蒸馏路径。Yang 等，Qwen3 Technical Report，原论文 Figure 1 [[12]](#ref-12)](images/qwen3-post-training.png){#fig-paper-qwen3}

### 多教师数据与在线蒸馏

来自多位教师的轨迹要先统一工具协议、验证结果与动作空间，再按能力混合。DeepSeek-V3.2 [[13]](#ref-13) 的专家训练与能力整合给出了实例。若两个教师对同一任务给出不同的有效路径，保留来源有助于控制难度和多样性；若两条轨迹只是转述同一解法，按条数混合会重复放大这条路径。

离线蒸馏可以缓存教师回答，训练时由教师前缀决定学生看到的状态。部署时学生可能早一步选错工具，进入示范从未覆盖的状态。On-policy distillation 让学生先采样，再由教师在学生访问的前缀上提供分布或纠正信号。给定相同输入，前者可以多次复用生成成本，后者要协调学生 rollout 与教师评分的时效性。若词表不同，逐 token 的分布对齐还要处理 token 映射，序列级示范则可由学生重新分词。

## 数据配比与动态调度

同一个采样权重可能指文档、token、任务或 episode 的概率。若按样本概率 $s_i$ 选域，域内平均长度为 $\bar L_i$，长期处理 token 占比趋近 $s_i\bar L_i/\sum_j s_j\bar L_j$。两个域同样各占一半样本，若其中一个平均长度是另一个的四倍，它将消耗约 80% 的 token。@fig-cross-stage-controls 的四列说明，配比、调度和批构造跨越训练阶段，改变的是各阶段采样对象和预算单位。

![不同训练阶段共享的配比、调度和训练喂入机制](images/cross-stage-controls.png){#fig-cross-stage-controls}

### 静态域权重与重复曝光

设 $P_i(x)$ 是域 $i$ 内的样本分布，在同一采样单位下，先选域再取样诱导 $P_{\rm train}(x)=\sum_{i=1}^K w_iP_i(x)$。按 token 设定目标比例时，采样器还要补偿各域的平均样本长度。假设五个互斥域共享 20T token 预训练预算，$T_i=w_iT$，$\sum_iw_i=1$。下表保留唯一规模与实际消费两个分母。数学域只占 0.5T 的唯一资产，却要承担 2T 训练量，四次平均曝光会先于总体预算耗尽而出现。

|域|唯一 token（T）|目标权重|训练 token（T）|平均曝光|
|---|---:|---:|---:|---:|
|通用文本|6|50%|10|1.67|
|代码|1.5|20%|4|2.67|
|数学|0.5|10%|2|4.00|
|科学与专业数据|1|10%|2|2.00|
|其他语言及任务|1|10%|2|2.00|
|合计|10|100%|20|2.00|

另一种域划分按语言统计。给定自然频率 $f_i=D_i/\sum_jD_j$ 和温度 $u>0$，使用 $w_i=f_i^{1/u}/\sum_j f_j^{1/u}$。$u=1$ 保留自然分布，$u$ 增大时各域趋向等概率。@fig-temperature-lab 用 90%、9%、1% 的原始三域复算。$u=2$ 时采样率约为 70.3%、22.2%、7.4%，最后一域曝光从两次增加到约 14.8 次。增加采样权重可以提高可见度，同时也要验证低资源语料重复带来的边际收益。

::: {#fig-temperature-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#temperature" title="三个语言域随温度变化的采样率与曝光" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/temperature-lab.png" alt="三个语言域随温度变化的采样率与曝光的默认参数结果" style="display:none">

三个语言域随温度变化的采样率与曝光 · [独立打开实验](images/data-lab.html#temperature)

:::

### DoReMi 与 RegMix

配比决策首先取决于训练前能观察到什么。固定规则只需要资产规模和先验；训练一次参考模型后，可以估计某个域还有多少可学习的误差；有了多次代理实验，才可以预测尚未试过的配方。训练中继续读取验证反馈，还能在线调整下一窗口的权重（@fig-mix-methods）。

![静态权重、损失驱动、预测驱动和动态配比](images/mix-methods.png){#fig-mix-methods}

DoReMi [[14]](#ref-14) 先按基线配比训练参考模型，再用小代理模型估计各域相对参考模型的超额损失。若一个域本身难以预测，只看绝对损失就可能持续增加它的权重。参考损失给出同样本基线。下列伪代码中的 $e_i$ 对 token 的正超额取均值，指数更新临时放大表现落后的域，小比例均匀混合防止权重退到零。设平滑系数为 $\lambda$，域数为 $k$。更新式 $u_i=w_i\exp(\eta e_i)$、$w_i^+=(1-\lambda)u_i/\sum_j u_j+\lambda/k$ 保证权重和为一。如果两域初始等权，且 $e_1-e_2=0.4$、$\eta=1$，平滑前的权重比会从 1 变成 $e^{0.4}\approx1.49$。主模型使用代理训练期间的平均权重重新采样。

```{.python .chapter-code}
ref = train_reference(baseline_mix)
weights = uniform(domains)
for batch in domain_balanced_batches:
    excess = positive_part(proxy.token_nll(batch) - ref.token_nll(batch))
    e = mean_by_domain(excess, valid_tokens)
    weights = smooth(normalize(weights * exp(eta * e)), uniform(domains))
    update(proxy, sum(weights[i] * mean_token_nll(proxy, batch[i]) for i in domains))
    record(weights)
train_main_model(resample(corpus, mean(recorded_weights)))
```

参考模型提供同一 token 的难度基线，代理模型负责寻找相对落后的域。两者的产物是主训练用的一组平均权重。@fig-paper-doremi 中主模型从重采样的语料读取数据，不需要在每一步重新计算参考模型损失。

![从参考分布、代理优化到主模型重采样。Xie 等，DoReMi，原论文 Figure 1 [[14]](#ref-14)](images/doremi-reweighting.png){#fig-paper-doremi}

RegMix 则将配比选择转化成跨实验的回归问题（@fig-proxy-mixtures）。一次代理实验交付一行特征 $\mathbf w$ 和验证损失 $y$，拟合 $\hat y=f(\mathbf w)$ 后再搜索候选单纯形。其关键假设是不同规模下候选配比的排序可迁移。RegMix [[15]](#ref-15) 用 512 个 1M 非嵌入参数的代理模型训练，每个消费 1B token，再在未见配比和更大模型上验证排序。验证损失必须在固定分布上计算，否则换训练配比也换了考题。

![DoReMi 的域级反馈与 RegMix 的跨实验回归](images/proxy-mixtures.png){#fig-proxy-mixtures}

```{.python .chapter-code}
for w in sample_simplex(num_proxy_runs):
    proxy = train_from_common_recipe(corpus, w, fixed_budget)
    rows.append((w, evaluate(proxy, fixed_validation_set)))
fit_rows, holdout = split_by_mixture(rows)
regressor = fit(fit_rows)
check_rank_correlation(regressor, holdout)
best = argmin_over_candidates(regressor, feasible_mixtures)
validate_on_larger_model(best, baseline)
```

在 @fig-paper-regmix 中，每一行代理实验都以 Hacker News、GitHub 和 PhilPapers 的比例作为输入，用 **StackExchange** 上的损失作目标。右下图只画两个比例轴，第三个比例由和为一确定。沿步骤 ③ 到 ④，示例回归器把 22.8%、67.0%、10.2% 选作候选，给出预测损失 5.34。这个数在图上标为 *Predicted*；要知道候选在主模型上的表现，还需真正训练和验证。

![RegMix 的代理实验、回归曲面与候选配方。Liu 等，RegMix，原论文 Figure 3 [[15]](#ref-15)](images/regmix-mixture-search.png){#fig-paper-regmix}

RegMix-D [[16]](#ref-16) 将代理训练的终点扩展为损失轨迹，从不同训练进度估计适合的阶段配比。离线方案在主训练前生成完整配比表，在线方案再使用主训练观测到的损失。该研究在 Pile 的 25B token、1B 参数目标模型上进行评估。代理模型未经历过的长上下文、稀疏路由或全新数据域都会影响外推，因此需要在目标架构上以留出配方验证。在线 RL 另有动态信号，可按最近成功率与单位生成成本调整任务池，监测覆盖率以免持续丢掉高成本的难题。

把选择落实到同一份资产上，可以直接计量找配方的成本。@fig-mixture-design 的三个域各有 600、180、60 条合成记录，对应通用文本、代码和数学三个域名。每条记录是一个上下文编号与下一个类别。三个域共享 8 种上下文和 3 种输出，但条件分布和噪声率不同。一个共享的 $8\times3$ logits 表要在有冲突的目标之间取舍。所有运行从同一零初始化出发，使用相同的学习率、批量 30 和固定验证样本，每域 30 条。综合损失以 0.3、0.3、0.4 加权，采用自然对数，单位为 nats。

![三种配比方法共享的数据资产、代理模型与评估口径](images/mixture-design.png){#fig-mixture-design}

固定配方为 65%、25%、10%。超额损失方案用这组比例训练参考模型 30 步，再用均衡的分域批次训练代理 30 步，每步按相对参考模型的正超额损失更新权重，最终用平均权重采样。回归方案以 8 个互异配方各训练 30 步，拟合含交互项的二次曲面，再从步长 5% 的单纯形网格选择低损失配方。另有 8 个留出配方只用于核查预测误差。@fig-mixture-study 可切换权重轨迹与留出散点；对角线表示预测值与短程实测值相等。代理第 1 步的文本、代码、数学权重分别为 35.0%、31.6%、33.4%，第 30 步变为 68.3%、18.4%、13.2%。交给最终训练的是 30 步均值 57.5%、23.0%、19.4%（四舍五入）。留出 RMSE 为 0.0068 nats，只检验该预算下跨配方的预测。

::: {#fig-mixture-study .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#study" title="三域代理训练的权重、预测误差、曝光与搜索成本" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/mixture-study.png" alt="三域代理训练的权重、预测误差、曝光与搜索成本" style="display:none">

三域代理训练的权重、预测误差、曝光与搜索成本 · [独立打开实验](images/data-lab.html#study)

:::

|预算约束|配方|搜索 / 最终更新（等价步）|文本 / 代码 / 数学验证损失|综合损失|
|---|---|---:|---|---:|
|最终均训练 720 步|固定|0 / 720|0.816 / 1.020 / 1.234|1.044|
|同上|超额损失|70 / 720|0.902 / 1.081 / 1.011|0.999|
|同上|回归预测|496 / 720|1.224 / 0.876 / 0.837|0.965|
|总预算 721 等价步|固定|0 / 720|0.816 / 1.020 / 1.234|1.044|
|同上|超额损失|70 / 650|0.888 / 1.075 / 1.042|1.006|
|同上|回归预测|496 / 224|1.300 / 0.966 / 0.710|0.964|

这里把一次 30 条样本的前向加反向计作 1 等价步，纯前向按三分之一折算。每次对 90 条样本做最终验证另计 1 步。超额损失多花的 70 步包括两次 30 步训练和 10 步参考打分；回归的 496 步是 16 次训练和验证，包含留出审计。回归拟合、网格枚举和数据搬运未折算为模型步数。在固定最终训练量下，加上最终验证，三种方案分别花费 721、791、1217 步。数学域在固定配方下实际读取 2,216 条，平均曝光 36.9 次；回归配方读取 6,466 条，平均 107.8 次，文本域验证损失同时升高。将搜索也计入预算，回归方案只剩 224 步更新，其文本域损失由 1.224 升到 1.300，数学域却由 0.837 降到 0.710。合成三域的目标在共享上下文上相互冲突，按给定权重求和会掩盖这些反向变化。要为文本优先的任务选配方，应先改验证目标。这个单种子合成实验展示的是预算与目标之间的取舍，独立测试集上的能力收益仍需另外测量。[训练脚本](images/mixture-study.py) · [实测结果](images/mixture-study.json)

### 分阶段调度与多模态配比

Curriculum 把较短或较易的样本排在前面；Annealing 在训练后段降低学习率，也可提高精选数据占比；Adaptive Mixing 则要等到新反馈到达才更新配方。例如每个窗口保留各域验证损失，和上一窗口比较，给改善滞后且仍可学习的域增加下一窗口的抽样概率，同时复核小域曝光和原分布损失。评估间隔太短会追逐噪声，太长则可能在错误配方上花完整个阶段。

把阶段比例放回同一本账（@fig-lifecycle-weights），预训练的代码占 20T 的 20%，即 4T；中间训练的代码占 500B 的 25%，实际只有 125B。提高占比与增加绝对预算是两件事。后段若从这 500B 中划出 100B 做退火，须在原阶段内记账。切换到冷启动或 RL，采样单位随之变成示范条数或任务数。一个既是数学题又需要工具的任务要约定主类别，才能使各桶总量与账本相等。

::: {#fig-lifecycle-weights .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#lifecycle-weights" title="跨阶段任务分布的教学示例" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/lifecycle-weights.png" alt="跨阶段任务分布的教学示例的默认参数结果" style="display:none">

跨阶段任务分布的教学示例 · [独立打开实验](images/data-lab.html#lifecycle-weights)

:::

多模态训练可为每个桶保存四个量，即样本数、编码后序列长度、有效目标数和估算计算量。假设文本长 512、图像编码为 1,024 个视觉 token，各一条时图像已占三分之二的位置，视觉编码器的开销还要另加。视频按帧数和分辨率分桶，语音按时长和采样率分桶。Kimi K2.5 [[17]](#ref-17) 的联合视觉语言训练说明，理解模态贡献还需要观察预训练、SFT 与联合 RL 各阶段的混合和任务评估。

视觉数据应该何时加入，直接影响同一份预算能支持的能力（@fig-paper-kimi）。Kimi K2.5 团队改变视觉数据的引入时刻，以及引入后视觉与文本的比例。上排观察视觉知识、推理和 OCR，下排观察文本知识、推理与代码。在较晚才引入视觉的配置中，部分文本曲线经历下降和恢复。做同预算消融时，账本应同时保存全程累计 token 和各阶段配比，否则两套实验可能具有相同总量，却经历不同的能力演化过程。

![固定视觉与文本预算下，三种注入时间和配比的学习曲线。Kimi Team，Kimi K2.5，原论文 Figure 9 [[17]](#ref-17)](images/kimi-vision-mix.png){#fig-paper-kimi}

## 数据采样与批构造

采样器把目标概率变成一串实际记录，DataLoader 再将这些记录组成设备可执行的批。@fig-stage-loaders 中四行的末端分别是定长 token、带监督区间的序列、带行为概率的经验，以及带噪 latent。仅在入口统一成 dataset 接口，无法替代对这些字段的逐阶段检查。

![预训练、SFT、在线 RL 与扩散训练的消费路径](images/stage-loaders.png){#fig-stage-loaders}

### Sampling 与 Shuffle

在 Megatron Core [[18]](#ref-18) 的 GPTDataset 中，Document Index 指定文档遍历顺序，可包含多个 epoch。Sample Index 保存定长样本的起点及边界位置，Shuffle Index 把读取顺序映射到样本编号。沿 @fig-dataset-indices 从下往上查，读取顺序的第一个元素是 Sample 2，先查它在 token 流上的起止点，再从对应文档分片取数。构建一次索引后可以内存映射和复用，减少每个 worker 重扫大语料的开销。

![从文档顺序到训练样本的随机访问](images/dataset-indices.png){#fig-dataset-indices}

域间按权重采样，域内可先打乱分片、再在有限窗口内打乱样本。窗口太小会保留爬取时间或来源网站的局部相关性，完全随机的物理访问又会削弱顺序读取效率。数据并行的各个 rank 应按全局样本游标分工。保存语料版本、索引哈希、随机种子、当前 epoch 和已消费的全局样本数，才能在 checkpoint 恢复时续接原顺序。若 world size 改变，还需重新分片未消费的后缀。

### Sequence Packing 与样本隔离

令块容量为 $L$，样本长度 $l_i$ 已含所需分隔符。逐条 pad 到 $L$ 需 $nL$ 个位置，若装入 $k$ 个块，则利用率 $\eta_{\rm fill}=\sum_i l_i/(kL)$。@fig-packing-example 的六条样本合计 8,192 个 token。容量为 4,096 时，A、B、D 填满第一块，E、C、F 填满第二块，分配位置从 24,576 降到 8,192。减少的三分之二是空槽，实际加速还取决于 kernel、对齐和通信。

::: {#fig-packing-example .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#six" title="六段序列从逐条 Padding 到两个满块" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/packing-example.png" alt="六段序列从逐条 Padding 到两个满块的默认参数结果" style="display:none">

六段序列从逐条 Padding 到两个满块 · [独立打开实验](images/data-lab.html#six)

:::

顺序装箱只检查当前块能否继续容纳下一段，Best Fit Decreasing 先按长度降序，再选放入后剩余容量最小的可行块。后者会重排样本，实际实现常限定缓冲区大小以控制内存与扰动。@fig-packing-lab 的固定 20 样本在 4K 容量下占 7 块，剩余 1,792 个位置，利用率 93.75%。改成以长样本为主时，超过半块的段无法两两共存，即使换装箱策略也很难消除空槽。

::: {#fig-packing-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#packing" title="相同长度输入下三种装箱策略的容量利用率" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/packing-lab.png" alt="相同长度输入下三种装箱策略的容量利用率的默认参数结果" style="display:none">

相同长度输入下三种装箱策略的容量利用率 · [独立打开实验](images/data-lab.html#packing)

:::

将序列拼在一起后还要处理三个边界。@fig-packed-causal-mask 左图的红色区域表示样本 B 能读取 A，右图用块对角因果掩码隔离两者。变长 attention 可传入各段累积起点，让 kernel 只计算允许的块。需要样本内位置编码时重置 position IDs，并屏蔽从 A 末尾预测 B 首 token 的跨段目标。重置位置编号本身不会切断注意力，对带卷积或递归状态的层还需要在段首重置状态。

![普通因果可见性与按样本隔离的块对角掩码](images/packed-causal-mask.png){#fig-packed-causal-mask}

段间隔离之后，还需在段内区分动作和环境观测（@fig-agent-mask）。此例中推理、工具调用和最终回答带有策略监督，系统消息、用户输入和工具结果只提供条件。此处的 action mask 表示哪些 token 是行为策略实际产生的动作；环境中常见的“哪些动作合法”的掩码具有另一种形状和用途。训练端需分别保存二者。

![Agent 轨迹内部的上下文与动作位置](images/agent-mask.png){#fig-agent-mask}

### Batch Construction 与 Token Budget

两条独立 SFT 样本装入同一物理块时，最容易漏掉的是“谁预测下一位置”。可运行的 [Python 示例](images/batch-example.py) 用种子 52 和权重 0.6、0.4 对 A、B 有放回抽取 12 次，打乱**读取事件**后按全局序号分给两个 rank。实际 A、B 各出现 7 和 5 次；rank 0 收到 B、A、A、A、B、B。两侧各自按容量 7 顺序装箱，其中 `batch_id=2` 收到读取事件 6 和 8，正好组成下列 A+B 块，ID 来自教学词表。8 个块合计处理 43 个 token，监督 24 个。@fig-packed-tensors 将同一位置上的输入、标签和段号对齐。

![独立 SFT 样本装箱后的实际张量切片与序列边界](images/packed-tensors.png){#fig-packed-tensors}

```{.python .chapter-code}
input_ids       = [11,12,13,14,21,22,23]
labels          = [-100,-100,13,14,-100,22,23]
position_ids    = [0,1,2,3,0,1,2]
sequence_id     = [0,0,0,0,1,1,1]
cu_seqlens      = [0,4,7]
max_seqlen      = 4
loss_mask       = [0,0,1,1,0,1,1]
shifted_targets = [-100,13,14,-100,22,23,-100]
processed_tokens, supervised_tokens = 7, 4
```

`labels` 与被预测的 token 对齐，`shifted_targets` 与发出预测的 logits 对齐。A 的最后一行 logits 对应忽略值，B 的第一个 token 不会成为 A 的目标。参考实现用“同段且列号不大于行号”执行注意力，并与逐段独立计算对照；单独重置 position ID 无法提供这种隔离。送入变长自注意力内核时可用相同的半开边界构造 Q 和 K 各自的累积长度，并按接口要求转换为设备上的 int32。

同一实例还可用 PyTorch 做算子对照。将 7 个 ID 查表为形状 `[1,1,7,8]` 的 Q、K、V，用布尔块对角掩码执行一次 SDPA；随后把 A、B 拆开，各执行一次因果 SDPA。两条路径共用嵌入和输出头，得到形状 `[7,32]` 的 logits。本次 CPU 双精度运行的最大 logits 差为 0，四个目标上的平均交叉熵均为 3.401360 nats，两个参数张量的梯度也通过逐元素容差检查。这个对照验证样本隔离与目标移位，训练吞吐还要在目标内核上测量。

取系统提示 512、用户任务 256、推理 2,048、工具调用 256、工具返回 8,192、最终回复 512 个 token。定义监督密度 $\eta_{\rm sup}=T_{\rm supervised}/T_{\rm processed}$。在上述全动作监督设定下，$T_{\rm sup}=2816$，$T_{\rm processed}=11776$。@fig-mask-lab 固定相同动作、仅改变返回长度，比较 $2816/(3584+L_{\rm obs})$ 与只监督调用和最终回复的 $768/(3584+L_{\rm obs})$。默认读数分别为 23.91% 与 6.52%。在没有专门优化时，未计入损失的位置仍需参与序列计算，其表示还能通过后续有监督位置接收梯度。

::: {#fig-mask-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#mask" title="工具返回长度对两种监督目标的影响" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/mask-lab.png" alt="工具返回长度对两种监督目标的影响的默认参数结果" style="display:none">

工具返回长度对两种监督目标的影响 · [独立打开实验](images/data-lab.html#mask)

:::

@fig-batch-length 的两批都含四条序列，处理量却分别为 4,096 和 32,768 token。token-based batch 约束 $\sum_{i\in B}l_i\le B_{\rm token}$。对采用样本隔离的全注意力，因果位置对数为 $\sum_i l_i(l_i+1)/2$，可再约束 $\sum_i(a l_i+b l_i^2)\le B_{\rm compute}$，其中 $a,b$ 由架构和成本单位决定。同为 8,192 token，一条长序列的二次项约为八条 1,024 序列的八倍。多卡步时还受最慢 rank 限制，可在长度桶或模态桶内平衡预测成本，同时保留全局域权重。在线 RL 若按长度重排，别丢掉用于计算组内优势的 group ID。

若改成每批固定 32,768 token，A 可放 32 条长度 1,024 的序列，B 只能放 4 条长度 8,192 的序列。逐 token 投影处理相同数量的位置，完整因果注意力访问的位置对数之比为 $8193/1025\approx7.99$。可切换下方实验的“固定条件”检查两种情形。理想有效位置对、内核实际执行的算术量与端到端吞吐还要分别测量。

::: {#fig-batch-length .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#batch" title="相同样本数下两种长度分布的 token 预算" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/batch-length.png" alt="相同样本数下两种长度分布的 token 预算的默认参数结果" style="display:none">

相同样本数下两种长度分布的 token 预算 · [独立打开实验](images/data-lab.html#batch)

:::

## 训练数据预算与系统分析

前面的实验分别改变领域权重、监督位置和每题候选数。把它们放进一次训练计划时，需要区分唯一资产、训练读取、模型生成和环境执行。下表采用教学预算，T 和 B 分别为十进制万亿和十亿。本表的 4K、8K 用十进制 4,000、8,000 做计划估算，前面按 4,096 个位置装箱的实验采用二进制容量。

### 跨阶段数据账本

一次预算计划至少要同时回答准备了多少唯一资产、训练读了多少位置、在线生成了多少新内容，以及其中多少位置真正参与更新。

|阶段|计划输入|可核对的消费或产出|另记的指标|
|---|---|---|---|
|Pre-training|五域、10T 唯一 token|20T 训练 token|分域曝光、文档覆盖|
|Mid-training|500B 训练 token|若代码占 25%，消费 125B 代码 token|长程依赖评估、原分布验证损失|
|Cold-start SFT|50K 条 × 4K|200M 处理 token|监督比例、轨迹可执行率|
|Reasoning RL|100K 题 × 16 条 × 8K 输出|1.6M 条轨迹，12.8B 生成 token|逻辑输入、有效组、验证成本|
|Rejection Sampling|从上行按题筛选|按保留率与去重后计数|题目覆盖与难度偏移|
|Mixed SFT|1M 条 × 4K|4B 处理 token|推理与通用监督 token 分开统计|
|Agentic RL|100K 题 × 8 episodes|800K episodes|逐步动作、观察、重试及环境秒数|
|Distillation|离线教师示范或学生在线轨迹|记录教师生成或评分、学生生成及训练量|学生访问状态覆盖|

这里的 12.8B 生成 token 与混合 SFT 的 4B 处理 token 可以来自同一轨迹被两次消费。做容量规划应分别计入两次计算，审计唯一数据时则按血缘去重。若验证器偏爱短解，拒绝采样还会改变长度分布，混合 SFT 的平均 4K 应以筛选后的直方图复核。

### Dense 与 MoE 的数据计算成本

全书冻结的 LLMSys-50B Dense 混用 GDN 和 Gated GQA，LLMSys-500B-A40 则使用 DSA 和按 token 路由的专家。专家权重只按实际选中部分计矩阵乘法，两者的 N-gram 表查找另计访存。这样才能把同一长度分布映射到各自的算子小计。

@fig-cost-lab 使用从仓库 FLOPs 估算器导出的冻结算子系数，固定总 token 预算、全位置 logits 和满长独立序列，可直接拖动长度、选择模型或切换阶段预算。对长度 $L$，全因果项累计 $L(L+1)/2$ 对；DSA 的主注意力累计 $\sum_{t=1}^{L}\min(t,k)$ 对，索引评分仍按全因果对数计算。实验分别乘以每对算术成本，加上与 token 数成正比的算子，再除以 $L$ 得到纵轴读数。4,096 长度时，Dense 和 MoE 已建模的训练算子小计分别为每 token 296.56 和 240.87 GFLOPs。乘以 20T 分别为 $5.931\times10^{24}$ 和 $4.817\times10^{24}$ FLOPs。改为 500B 的中间训练，同长度小计均降为原来的 1/40。增加上下文长度时，两条曲线因 GQA 的可见位置数与 DSA 的索引评分、稀疏选取而呈现不同斜率。

::: {#fig-cost-lab .training-data-experiment}

<iframe class="training-data-frame" src="images/data-lab.html#cost" title="两个冻结架构的训练算子小计随序列长度变化" style="width:100%;height:435px;border:0;display:block"></iframe>
<img class="training-data-print" src="images/cost-lab.png" alt="两个冻结架构的训练算子小计随序列长度变化的默认参数结果" style="display:none">

两个冻结架构的训练算子小计随序列长度变化 · [独立打开实验](images/data-lab.html#cost)

:::

这个算子小计排除了 GDN 分块核心及其反向、重计算、通信和优化器更新。MoE 还需专家分发与汇合，两种架构都要读取 N-gram 表；因此该曲线只回答固定输入下已建模的算术量。切换实验中的架构后，可在当前长度读取逐 token 算子、完整因果位置对和稀疏位置对三项成本。

预算分配最终要落到每个阶段的可交付量。预训练按域记录唯一规模和实际曝光，中间训练同时核查长序列占用，冷启动与混合 SFT 按有效目标计量，在线 RL 另记生成 token、有效任务组与环境时间。将这些实测量与冻结架构的算术估计放在一起，才可以比较“多读一轮小域数据”和“多验证一批新任务”各自消耗什么资源、改善什么能力。

## 总结与思考

同一仓库能用来学习续写、模仿修复，也能让模型在测试反馈下产生新的训练轨迹。贯穿这些阶段的是一条可追溯的记录：资产版本决定模型可以看到什么，配比决定哪些样本反复出现，采样和组批决定设备实际处理的长度与监督位置。进入在线 RL 后，模型又成为数据生产者。把每次读取、生成、验证与更新记在同一本账上，才能判断下一份预算应花在补充语料、改进示范，还是扩大任务覆盖。对客厅任务，选错对象要补定位示范，选对后移错方向要补坐标变换。两者需要不同的初态与反馈，这些记录可以从现有工程中反向构造。

<style>
@media print {
  .training-data-frame { display:none !important }
  .training-data-print { display:block !important; width:100% }
}
</style>
<script>
(() => {
  const frames = [...document.querySelectorAll("iframe.training-data-frame")];
  function fit(frame) {
    const panel = frame.contentDocument?.querySelector("main");
    if (panel) frame.style.height = Math.ceil(panel.getBoundingClientRect().height + 4) + "px";
  }
  frames.forEach(frame => {
    frame.addEventListener("load", () => fit(frame));
    fit(frame);
  });
  window.addEventListener("message", e => {
    if (e.origin !== location.origin || !e.data?.labHeight) return;
    const frame = frames.find(f => f.contentWindow === e.source);
    if (frame) fit(frame);
  });
})();
</script>

## 参考与引用

1. []{#ref-1}**技术报告** Penedo 等，[The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557)，2024
2. []{#ref-2}**原始论文** Li 等，[DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794)，2024
3. []{#ref-3}**技术报告** Qwen Team，[Qwen3.5-Omni Technical Report](https://arxiv.org/abs/2604.15804)，2026
4. []{#ref-4}**原始论文** Hoffmann 等，[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)，2022
5. []{#ref-5}**技术资料** Ai2，[Olmo 3: Charting a Path Through the Model Flow](https://allenai.org/blog/olmo3)，2025
6. []{#ref-6}**原始论文** Singhal 等，[Priming Base Models for Agentic Post-Training: An Open Midtraining Recipe](https://arxiv.org/abs/2610.22019)，2026
7. []{#ref-7}**官方文档** Hugging Face，[TRL SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)
8. []{#ref-8}**原始论文** Yu 等，[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)，2025
9. []{#ref-9}**技术报告** Kimi Team，[Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)，2025
10. []{#ref-10}**技术报告** GLM Team，[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)，2026
11. []{#ref-11}**技术报告** DeepSeek-AI，[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/html/2501.12948v1)，2025
12. []{#ref-12}**技术报告** Yang 等，[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)，2025
13. []{#ref-13}**技术报告** DeepSeek-AI，[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)，2025
14. []{#ref-14}**原始论文** Xie 等，[DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429)，NeurIPS 2023
15. []{#ref-15}**原始论文** Liu 等，[RegMix: Data Mixture as Regression for Language Model Pre-training](https://arxiv.org/abs/2407.01492)，2024
16. []{#ref-16}**原始论文** Zhao 等，[RegMix-D: Dynamic Data Mixing via Proxy Training Trajectories](https://arxiv.org/abs/2606.18663)，2026
17. []{#ref-17}**技术报告** Kimi Team，[Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276)，2026
18. []{#ref-18}**官方源码** NVIDIA，[Megatron Core · GPTDataset](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.12.0/megatron/core/datasets/gpt_dataset.py)，core_v0.12.0
19. []{#ref-19}**技术资料** NVIDIA，[Cosmos 3: Omnimodal World Models for Physical AI](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)，2026
20. []{#ref-20}**技术报告** Team Olmo 等，[Olmo 3](https://arxiv.org/abs/2512.13961)，2025

21. []{#ref-21}**公开数据集** HuggingFaceFW，[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc)，版本 `9bb295dd`

22. []{#ref-22}**公开数据集** Ai2，[Tülu 3 SFT Mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be)，版本 `b14afda6`

23. []{#ref-23}**公开数据集** OpenThoughts，[OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M/tree/61bcf9d4eb38b30295efc2021227a63cc5bb34c8)，版本 `61bcf9d4`

24. []{#ref-24}**公开数据集** BytedTsinghua-SIA，[DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674)，版本 `65877096`

25. []{#ref-25}**公开数据集** SWE-Gym，[SWE-Gym](https://huggingface.co/datasets/SWE-Gym/SWE-Gym/tree/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb)，版本 `bb94ed9e`

26. []{#ref-26}**公开数据集** SWE-Gym，[OpenHands SFT Trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories/tree/4aaa5a4a4b5861f4799d2336908760c190ac3b17)，版本 `4aaa5a4a`

27. []{#ref-27}**公开数据集** OpenBMB，[UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e)，版本 `40b43656`

28. []{#ref-28}**公开数据集** Ai2，[Dolmino Mix 1124](https://huggingface.co/datasets/allenai/dolmino-mix-1124/tree/0712510b8ad35d5ee5995ed0109f32da75dbcf72)，版本 `0712510b`

29. []{#ref-29}**模型与分词器** Ai2，[Llama 3.1 Tülu 3 8B](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B/tree/666943798adbde0b1aff34626007e26986a3c107)，版本 `66694379`

30. []{#ref-30}**机器人数据集** Berkeley，[Berkeley Cable Routing](https://www.tensorflow.org/datasets/catalog/berkeley_cable_routing)，Open X-Embodiment，0.1.0
