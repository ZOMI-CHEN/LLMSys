# 1.1 Figure Inventory

清单记录当前使用的图片及其来源。图号列用 Quarto 锚点定位。

| 原文件 | 原图锚点 | 正文位置 | 论文与图号 / 说明 | 用途 | 原尺寸 px | 分类 | 处理路径 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| overview.png | fig-overview | 开篇 | 左侧为五种 Scaling 总览，右侧根据作者提供的演讲图重绘为五种扩展的概念曲线 | 原理示意 | 2651×1245 | Must Keep | overview.drawio |
| scaling-trend.png | fig-timeline | Scaling Law 5 大原则发展与演进 | 训练计算量的历史趋势与 Scaling 研究演进 | 原理或架构 | 1500×820 | Must Keep | 原位保留 |
| 01ScalingLaw01.png | fig-kaplan | Pre-Training Scaling：预训练扩展 | Kaplan 等图 1。三条经验幂律各自对应其他资源相对充足的区间 | 论文证据 | 1175×364 | Must Keep | 原位保留 |
| 01ScalingLaw03.png | fig-kaplan-fixed-data | Pre-Training Scaling：预训练扩展 | Kaplan 2020 图 9 左 | 论文证据 | 1635×882 | Merge | figure-qa/kaplan-boundaries.png |
| 01ScalingLaw14.png | fig-chin-envelope | Pre-Training Scaling：预训练扩展 | Hoffmann 2022 图 2 | 论文证据 | 1833×487 | Merge | figure-qa/chinchilla-compute-optimal.png |
| 01ScalingLaw15.png | fig-chin-isoflop | Pre-Training Scaling：预训练扩展 | Hoffmann 2022 图 3 | 论文证据 | 1282×378 | Merge | figure-qa/chinchilla-compute-optimal.png |
| paper-routed-scaling.png | fig-routed-scaling | Pre-Training Scaling：预训练扩展 | Clark 2022 图 1 | 论文证据 | 1003×274 | Must Keep | 原位保留 |
| paper-dit-fid.png | fig-dit-fid | Pre-Training Scaling：预训练扩展 | Peebles 与 Xie 图 8。DiT 的前向 GFLOPs 与 ImageNet FID-50K | 论文证据 | 921×682 | Must Keep | 原位保留 |
| paper-multimodal-transfer.png | fig-multimodal-transfer | Pre-Training Scaling：预训练扩展 | 2610.14423v3 图 3 | 论文证据 | 1352×399 | Must Keep | 原位保留 |
| 01ScalingLaw19.png | fig-emergence-tasks | Pre-Training Scaling：预训练扩展 | Wei 等的多任务曲线。注意横轴与模型系列及随机基线 | 论文证据 | 1211×820 | Must Keep | 原位保留 |
| paper-mirage-metrics.png | fig-mirage-metrics | Pre-Training Scaling：预训练扩展 | Schaeffer 等图 3 的乘法实验分图。（左）严格匹配准确率。（右）负 token 编辑距离 | 论文证据 | 1620×586 | Must Keep | 原位保留 |
| paper-lifetime-optimal.png | fig-lifetime-optimal | Pre-Training Scaling：预训练扩展 | Sardana 等 v3 图 2 | 论文证据 | 1780×482 | Must Keep | 原位保留 |
| train-vs-test.png | fig-train-vs-test | Post-Training Scaling：后训练扩展 | 更新模型权重的后训练与固定权重的推理时计算 | 原理或架构 | 1692×940 | Must Keep | 原位保留 |
| paper-o1-compute.png | fig-o1-compute | Post-Training Scaling：后训练扩展 | OpenAI o1 技术报告的原始双图。左为训练时计算，右为测试时计算 | 论文证据 | 1980×1113 | Must Keep | 原位保留 |
| paper-rl-cross-scale.png | fig-rl-cross-scale | Post-Training Scaling：后训练扩展 | Tan 等 ACL 2026 版图 1(c–d)。Base 与 Instruct 的模型内计算外推 | 论文证据 | 1620×522 | Must Keep | 原位保留 |
| paper-r1-accuracy.png | fig-r1-accuracy | Post-Training Scaling：后训练扩展 | DeepSeek-R1 v2 图 1(a) | 论文证据 | 955×706 | Merge | 原位保留 |
| 02TTScaling03.png | fig-r1-length | Post-Training Scaling：后训练扩展 | DeepSeek-R1 v2 图 1(b) | 论文证据 | 1260×782 | Merge | 原位保留 |
| paper-scalerl.png | fig-scalerl | Post-Training Scaling：后训练扩展 | Khatri 等 v1 图 1 | 论文证据 | 1620×645 | Must Keep | 原位保留 |
| rl-loop.png | fig-rl-loop | Post-Training Scaling：后训练扩展 | 后训练的 Rollout、环境、验证和权重更新循环 | 原理或架构 | 1676×902 | Must Keep | 原位保留 |
| 02TTScaling01.png | fig-cot | Inference-Time Scaling：推理时扩展 | 思维链提示。对照直接回答和带中间步骤的示例 | 论文证据 | 1567×772 | Must Keep | 原位保留 |
| inference-paths.png | fig-inference-paths | Inference-Time Scaling：推理时扩展 | 推理时扩展的三种方向：深度、宽度与搜索 | 原理或架构 | 1540×1176 | Must Keep | 原位保留 |
| 02TTScaling02.png | fig-prm | Inference-Time Scaling：推理时扩展 | Snell 等的过程奖励搜索。对照搜索树中保留、丢弃和继续展开的路径 | 论文证据 | 1551×742 | Must Keep | 原位保留 |
| paper-snell-allocation.png | fig-snell-allocation | Inference-Time Scaling：推理时扩展 | Snell 等 v1 图 7 | 论文证据 | 2034×710 | Must Keep | 原位保留 |
| verifier-scaling.png | fig-verifier-scaling | Inference-Time Scaling：推理时扩展 | 生成模型与验证模型的双重计算扩展 | 原理或架构 | 1668×1054 | Must Keep | 原位保留 |
| 02TTScaling06.png | fig-grm-performance | Inference-Time Scaling：推理时扩展 | DeepSeek-GRM。不同奖励模型在采样预算下的表现 | 论文证据 | 673×437 | Must Keep | 原位保留 |
| 02TTScaling07.png | fig-grm-spct | Inference-Time Scaling：推理时扩展 | DeepSeek-GRM。SPCT 的训练与推理流程 | 论文证据 | 1332×866 | Must Keep | 原位保留 |
| adaptive-budget.png | fig-adaptive-budget | Inference-Time Scaling：推理时扩展 | LLMSys 原创示意 | 原理或架构 | 1682×780 | Must Keep | 原位保留 |
| paper-diffusion-nfe.png | fig-diffusion-nfe | Inference-Time Scaling：推理时扩展 | Novikov 2025 图 1 | 论文证据 | 791×648 | Merge | 原位保留 |
| agent-loop.png | fig-agent-loop | Agentic Scaling：智能体扩展 | 从模型内部计算扩展到外部环境交互 | 原理或架构 | 1676×1062 | Must Keep | 原位保留 |
| paper-metr-horizon.png | fig-metr-horizon | Agentic Scaling：智能体扩展 | METR 论文图 1。模型发布时点与 50% 任务完成时域，阴影为置信区间 | 论文证据 | 1628×894 | Must Keep | 原位保留 |
| 02TTScaling08.png | fig-ttd-dr | Agentic Scaling：智能体扩展 | TTD-DR 图 2。研究计划、检索与报告改写的反馈过程 | 论文证据 | 886×236 | Must Keep | 原位保留 |
| parallel-agents.png | fig-parallel-agents | Multi-Agent Scaling：多智能体扩展 | 串行单 Agent 与中心管理的并行 Agent | 原理或架构 | 1676×772 | Must Keep | 原位保留 |
| 02TTScaling09.png | fig-tumix-loop | Multi-Agent Scaling：多智能体扩展 | TUMIX 的工具 Agent、跨轮共享与答案评估 | 论文证据 | 1313×555 | Must Keep | 原位保留 |
| agent-topologies.png | fig-agent-topologies | Multi-Agent Scaling：多智能体扩展 | Kim 等 v1 表 2 | 原理或架构 | 2656×464 | Must Keep | figure-qa/agent-topologies.png |
| scaling-lifecycle.png | fig-scaling-lifecycle | Multi-Agent Scaling：多智能体扩展 | 五种 Scaling 扩展范式在模型生命周期中的关系 | 原理或架构 | 1604×1242 | Must Keep | 原位保留 |

## 使用中的再提取图与重绘图

| 新资产 | 来源 | 网页资产尺寸 | 处理与可读性检查 |
| --- | --- | ---: | --- |
| [kaplan-boundaries.png](images/figure-qa/kaplan-boundaries.png) | [Kaplan 等 v1 图 9 左、图 4 左](https://arxiv.org/pdf/2001.08361) | 3240×982 | (a)(b) 横排，编号居中置于图下 |
| [step-law.png](images/figure-qa/step-law.png) | [Step Law v7 图 1](https://arxiv.org/pdf/2503.04715v7) | 1825×1466 | (c) 的单图素材留存 |
| [chinchilla-compute-optimal.png](images/figure-qa/chinchilla-compute-optimal.png) | [Hoffmann 等图 2、图 3](https://arxiv.org/pdf/2203.15556) | 3240×1734 | 两种估计方法左右并列，保留各自三个子图 |
| [chinchilla-fit-exponents.png](images/figure-qa/chinchilla-fit-exponents.png) | [Hoffmann 等图 4、表 2](https://arxiv.org/pdf/2203.15556) | 3240×907 | 联合拟合在左，指数表在右 |
| [iso-frontier.png](images/figure-qa/iso-frontier.png) | [Cheng 等图 6](https://proceedings.mlr.press/v306/cheng26n.html) | 2139×979 | 保留两个题组、rollout 数和奖励刻度 |
| [agent-topology-results.png](images/figure-qa/agent-topology-results.png) | [Kim 等 v1 图 2](https://arxiv.org/pdf/2512.08296v1) | 3246×2459 | 保留四个基准、共同图例和相对变化值 |
| [agent-topologies.png](images/figure-qa/agent-topologies.png) | [Kim 等 v1 的实验设置](https://arxiv.org/html/2512.08296v1) | 2484×1249 | draw.io 重绘。五种拓扑用两行展示 |

再提取的论文 PNG 从 PDF 页面裁出。部分 PDF 内嵌位图，图片细节受原始素材限制。
