<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.7 知识蒸馏与能力迁移

## 内容与阅读顺序

让学生写一段程序，依次输出 0 到 $n-1$。教师写出了 `for i in range(n): print(i)`。你能拿到最终代码、通过测试的修复过程，还是每一步的候选概率？如果学生已经写到 `range(1,`，教师还能在这个前缀上给出指导吗？这两个问题分别决定监督的内容和位置。

![章节地图](images/evolution.png)

沿图从分布、行为、轨迹读到多教师和自蒸馏，读者应能逐步指出新增的监督来自哪个接口、哪个前缀或哪份额外信息。最后两节把这些选择落到可比较的表示和实际资源上。

### 1. 蒸馏的学习信号与基本原理

只看回答为什么能传递行为？从序列负对数似然推到入库分布的熵与前向 KL，再比较 Logit KD、特征投影和两种 KL。Kim 与 Rush §2、Hinton 等 §2 和 MiniLLM 图 2 分别支撑序列近似、温度补偿和模式选择。

- [signals.png](images/signals.png) 放在序列推导后。读者应能解释为何只记 `n` 无法区分 `0` 和 `1`。
- [modes.html](images/modes.html) 放在三候选表后的选读区。读者应能解释放宽学生分布族后，两种 KL 为什么都能取到零。

### 2. 黑盒蒸馏与推理能力迁移

一次失败是否值得保留？依次写出答案、解释和测试轨迹，再对比成对偏好。区分给定问题下的回答分布与问题本身的入库概率。

- [pipeline.png](images/pipeline.png) 放在三条记录前。读者应能指出测试返回如何进入前缀、哪些动作参与损失，以及筛选在哪一步改变样本权重。
- [DeepSeek-R1 附录 B.3.3、F 和表 16](https://arxiv.org/html/2501.12948#A6.T16) 接在筛选之后。读者应能在 AIME 2024 同一行比较 Zero 和蒸馏版，并区分 pass@1 和 cons@64。

### 3. 在线蒸馏与前缀分布偏移

哪一方采样，哪一方为局部散度加权？先比较三种方法，再展开 KL 链式法则。对照 [MiniLLM 图 3 与 §2.2](https://arxiv.org/html/2306.08543#S2.SS2)，解释固定轨迹反传为何缺少未来回报项。

- [prefix-fork.svg](images/prefix-fork.svg) 放在开头。读者应能续写 `range(1,`，并说明为何不能照搬另一条路径的标签。
- [shift.html](images/shift.html) 接在 PyTorch 实现后。读者应能区分曾偏离、仍偏离和混合训练覆盖率。
- [gkd.svg](images/gkd.svg) 为 [GKD 图 1](https://arxiv.org/html/2306.13649v3#S1.F1)。读者应能在同一面板同一规模下比较方法，解释为何任务总分不能替代强制偏离测试。

### 4. 多教师蒸馏与自蒸馏

同一前缀多读什么信息能改变评分？按条件差异、反馈、逐词评分、采样预算展开，再比较按题路由和分布融合。下列 SDPO 图号均按[论文 v2](https://arxiv.org/html/2601.20802v2)。

- [self.png](images/self.png) 引入 OPSD。读者应能指出两次前向共享的学生轨迹及教师独有的上下文。
- [feedback.png](images/feedback.png) 为图 2。读者应能解释文字反馈比标量多提供了什么。
- [credit.png](images/credit.png) 为图 9。读者应能沿同一列解释 `+` 和闭括号为何获得不同评价。
- [accuracy.svg](images/accuracy.svg) 为图 1。读者应能沿相同准确率读出约 5,000 和 20,000 次生成，并说明这不代表耗时比。
- [routing.png](images/routing.png) 放在读图编程题前。读者应能把核对坐标和验证程序分配给不同教师，并区分任务路由和专家路由。
- [MiMo-V2-Flash 图 6](https://arxiv.org/html/2601.02780v2#S4.F6) 收束多教师部分。读者应能按图例比较 ORM、纯 MOPD 和联合训练，指出两个面板末点排序的差别。正文数字按曲线估读。

### 5. 跨架构、多模态与少步生成

师生在哪个空间可以比较？从预测、共同文本边界和坐标切换到去噪端点。求交点时分开测坐标误差、真实坐标下的代码通过率和端到端成功率。

- [transfer.png](images/transfer.png) 放在节首。读者应能解释为何专家编号或词表下标不能自动对齐。
- [steps.png](images/steps.png) 放在 DDIM 推导前。读者应能用两轮二合一解释图中的八步到两步。
- [Progressive Distillation 算法 2](https://arxiv.org/pdf/2202.00512#page=4) 后接[图 4](https://arxiv.org/pdf/2202.00512#page=8)。读者应能比较相同步数的 FID，并识别压到一两步的质量损失。
- [flow.html](images/flow.html) 留作选读。读者应能解释匹配离散教师端点与逼近连续真解的差别。

### 6. 教师服务、学生训练与缓存成本

生成、评分、缓存和更新分别数什么？依次核算位置、权重和激活矩阵、通信与读写时间。

- [paths.png](images/paths.png) 放在计数公式前。读者应能找出三条路径中可复用的产物及每轮必须重做的工作。
- [timing.svg](images/timing.svg) 为 SDPO 图 5，放在成本进阶区。读者应能解释计入环境后相对开销从 17.1% 变为 5.8% 的分母变化。
- [cache-size.svg](images/cache-size.svg) 放在独立教学算例中。读者应能逐项说明三种载荷保留了哪些信息。
- [cache.html](images/cache.html) 放在等时带宽推导后。读者应能用实测评分速度和带宽判断重算与读取的交点。

## 来源与复算

GKD 和 SDPO 的原图按 arXiv 标示的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，未裁切或改动。MiMo 和 Progressive Distillation 的 arXiv 记录列出非独占发行许可，正文链接原图。机制图保留同名 draw.io 源文件，四项实验共用 [lab.js](images/lab.js) 和全书仿真样式。

- 三候选表按自然对数求和。独立尝试四次的覆盖率为 $1-0.8^4=0.5904$。表 16 的差为 $72.6-47.0=25.6$ 个百分点。
- 在本节目录用 Python 3 和 PyTorch 2.8 运行 `python3 images/check_kd.py`，读取正文函数验证移位、掩码、梯度与空监督。偏移实验默认 $u_{32}=0.2(1-0.75^{32})$，绿线取一半。少步实验以 $(31/32)^{32}$ 为目标，时延比为 $680/80$。
- 40 万条候选乘 2,500 得 10 亿生成位置，保留 20 万条得 5 亿监督位置。按每条 3,000 计，评分一次处理 6 亿位置，训练两轮处理 12 亿位置。
- [模型规格 §2–4](../../../model-spec.md) 给出主干与激活参数。BF16 主干按总量乘 2，另加 160 GB 表。全位置评分矩阵主项约 $2N(P_{\rm active}-6144V)$，跳过提示输出头再减 $2N_{\rm prompt}6144V$。专家分发和合并各按每层每位置 $16\times6144\times2$ B 核算。
- 独立缓存算例取十亿监督位置、128,000 词表，十进制容量。每行分别为 256,000、384、4 B。每秒十万行的全量交点为 25.6 GB/s，25 GB/s 下读取需 10,240 s。

## REFERENCE 资料与阅读定位

- **原始论文** [Kim、Rush，Sequence-Level Knowledge Distillation（EMNLP 2016，arXiv:1606.07947）](<https://aclanthology.org/D16-1139.pdf#page=2>) — §2.1–2.3 的词级、序列级及序列插值三个训练目标。定位词级蒸馏、序列级近似及教师 Beam Search，讨论固定教师输出与在线学生序列的分布差异。

- **原始论文** [Hinton、Vinyals、Dean，Distilling the Knowledge in a Neural Network（2015，arXiv:1503.02531）](<https://arxiv.org/pdf/1503.02531#page=2>) — 读 §2 的温度、软目标及混合损失，核对教师概率分布与硬标签提供的不同信息。

- **技术报告** [DeepSeek-AI，DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（2025，arXiv:2501.12948）](<https://arxiv.org/abs/2501.12948>) — 核对推理轨迹筛选与学生微调路径。

- **原始论文** [Agarwal 等，On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes（ICLR 2024，arXiv:2306.13649）](<https://arxiv.org/abs/2306.13649>) — §3.1 与训练流程伪代码。查 GKD 定义及算法，核对学生生成序列、教师条件分布和散度选择，定位在线采样增加的成本。

- **原始论文** [Hübotter 等，Reinforcement Learning via Self-Distillation（2026，arXiv:2601.20802）](<https://arxiv.org/abs/2601.20802>) — 检查自蒸馏信号如何参与策略更新。

- **原始论文** [Zhao 等，Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models（2026，arXiv:2601.18734）](<https://arxiv.org/abs/2601.18734>) — 区分同一模型在不同上下文中的师生角色。

- **技术报告** [Xiaomi LLM-Core Team，MiMo-V2-Flash Technical Report（2026，arXiv:2601.02780）](<https://arxiv.org/abs/2601.02780>) — 核对多教师分工与分任务指标。

- **原始论文** [Minixhofer、Ponti、Vulić，Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching（NeurIPS 2025）](<https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html>) — 核对跨词表近似似然匹配的目标。

- **原始论文** [Salimans、Ho，Progressive Distillation for Fast Sampling of Diffusion Models（ICLR 2022，arXiv:2202.00512）](<https://arxiv.org/abs/2202.00512>) — 追踪教师多步更新到学生单步的映射。

- **原始论文** [Gu 等，MiniLLM: On-Policy Distillation of Large Language Models（ICLR 2024，arXiv:2306.08543）](<https://arxiv.org/abs/2306.08543>) — 检查反向 KL 的采样分布与梯度估计。

### 延伸阅读

- **企业报告** [Anthropic，Detecting and preventing distillation attacks（2026-02-23）](<https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks>) — 区分企业披露的观测与归因判断。

- **企业报告** [Anthropic，Countering misuse of AI: September 2026（2026-09）](<https://www.anthropic.com/threat-intelligence-report-september-2026>) — 核对报告日期和案例适用范围。

- **原始论文** [Hsieh 等，Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes（Findings of ACL 2023，arXiv:2305.02301）](<https://arxiv.org/abs/2305.02301>) — 区分解释步骤与最终标签的监督。

- **官方文档** [NVIDIA，On-policy Distillation](<https://docs.nvidia.com/nemo/rl/latest/about/algorithms/on-policy-distillation.html>) — 追踪学生生成和教师打分的执行顺序。

- **官方文档** [NVIDIA，Nemotron 3.5 Super Training Recipe](<https://docs.nvidia.com/nemotron/latest/nemotron/super35/README.html>) — 检查教师配置和学生训练阶段。

- **原始论文** [Shenfeld 等，Self-Distillation Enables Continual Learning（2026，arXiv:2601.19897）](<https://arxiv.org/abs/2601.19897>) — 比较新任务学习和旧任务保持。

- **原始论文** [Penaloza 等，Privileged Information Distillation for Language Models（2026，arXiv:2602.04942）](<https://arxiv.org/abs/2602.04942>) — 定位训练时额外信息的可见边界。

- **原始论文** [Boizard 等，Towards Cross-Tokenizer Distillation: the Universal Logit Distillation Loss for LLMs（2024，arXiv:2402.12030）](<https://arxiv.org/abs/2402.12030>) — 对照不同分词器下的对齐单位。

- **原始论文** [Song 等，Consistency Models（ICML 2023，arXiv:2303.01469）](<https://arxiv.org/abs/2303.01469>) — 检查同一生成轨迹上不同时间点的一致性。

- **原始论文** [Yin 等，One-step Diffusion with Distribution Matching Distillation（CVPR 2024，arXiv:2311.18828）](<https://arxiv.org/abs/2311.18828>) — 区分生成分布与目标分布的打分网络。

- **原始论文** [Yin 等，Improved Distribution Matching Distillation for Fast Image Synthesis（NeurIPS 2024，arXiv:2405.14867）](<https://arxiv.org/abs/2405.14867>) — 核对分布匹配训练的稳定化措施。

- **原始论文** [Liu 等，Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow（ICLR 2023，arXiv:2209.03003）](<https://arxiv.org/abs/2209.03003>) — 分析路径拉直与采样步数的关系。

- **技术资料** [Thinking Machines Lab，On-Policy Distillation](<https://thinkingmachines.ai/blog/on-policy-distillation/>) — 追踪学生采样、教师评分与逐词元更新的先后顺序。
