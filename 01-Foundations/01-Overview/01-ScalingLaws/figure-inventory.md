# 1.1 Figure Inventory

清单覆盖本轮处理前的正文和图片目录。图号列用 Quarto 锚点定位。组合和再提取使用独立文件名，源文件保留在原位置。

| 原文件 | 原图锚点 | 正文位置 | 论文与图号 / 说明 | 用途 | 原尺寸 px | 分类 | 处理路径 |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| overview.png | fig-overview | 开篇 | 从预训练扩展到智能系统的五种资源投入 | 原理或架构 | 1232×1238 | Must Keep | 原位保留 |
| scaling-trend.png | fig-timeline | Scaling Law 5 大原则发展与演进 | 训练计算量的历史趋势与 Scaling 研究演进 | 原理或架构 | 1500×820 | Must Keep | 原位保留 |
| 01ScalingLaw01.png | fig-kaplan | Pre-Training Scaling：预训练扩展 | Kaplan 等图 1。三条经验幂律各自对应其他资源相对充足的区间 | 论文证据 | 1175×364 | Must Keep | 原位保留 |
| 01ScalingLaw03.png | fig-kaplan-fixed-data | Pre-Training Scaling：预训练扩展 | Kaplan 2020 图 9 左 | 论文证据 | 1635×882 | Merge | figure-qa/kaplan-boundaries.png |
| 01ScalingLaw05.png | fig-kaplan-fixed-size | Pre-Training Scaling：预训练扩展 | Kaplan 2020 图 4 左 | 论文证据 | 1168×650 | Merge | figure-qa/kaplan-boundaries.png |
| 01ScalingLaw02.png | fig-kaplan-samples | Pre-Training Scaling：预训练扩展 | Kaplan 2020 图 2 | 论文证据 | 986×419 | Merge | figure-qa/kaplan-generalization.png |
| 01ScalingLaw12.png | fig-kaplan-shift | Pre-Training Scaling：预训练扩展 | Kaplan 2020 图 8 | 论文证据 | 817×503 | Merge | figure-qa/kaplan-generalization.png |
| paper-step-law.png | fig-step-law | Pre-Training Scaling：预训练扩展 | Step Law v7 图 1 | 论文证据 | 1192×983 | Merge | figure-qa/kaplan-generalization.png (c) |
| 01ScalingLaw14.png | fig-chin-envelope | Pre-Training Scaling：预训练扩展 | Hoffmann 2022 图 2 | 论文证据 | 1833×487 | Merge | figure-qa/chinchilla-compute-optimal.png |
| 01ScalingLaw15.png | fig-chin-isoflop | Pre-Training Scaling：预训练扩展 | Hoffmann 2022 图 3 | 论文证据 | 1282×378 | Merge | figure-qa/chinchilla-compute-optimal.png |
| 01ScalingLaw16.png | fig-chin-contours | Pre-Training Scaling：预训练扩展 | Hoffmann 2022 图 4 | 论文证据 | 1370×576 | Merge | figure-qa/chinchilla-fit-exponents.png |
| 01ScalingLaw17.png | fig-chin-exponents | Pre-Training Scaling：预训练扩展 | Hoffmann 2022 表 2 | 论文证据 | 1261×207 | Merge | figure-qa/chinchilla-fit-exponents.png |
| paper-routed-scaling.png | fig-routed-scaling | Pre-Training Scaling：预训练扩展 | Clark 2022 图 1 | 论文证据 | 1003×274 | Must Keep | figure-qa/routed-scaling.png |
| paper-dit-fid.png | fig-dit-fid | Pre-Training Scaling：预训练扩展 | Peebles 与 Xie 图 8。DiT 的前向 GFLOPs 与 ImageNet FID-50K | 论文证据 | 921×682 | Must Keep | 原位保留 |
| paper-mixed-modal.png | fig-mixed-modal | Pre-Training Scaling：预训练扩展 | Aghajanyan 等 v1 图 4 | 论文证据 | 1580×1190 | Must Keep | figure-qa/mixed-modal.png |
| paper-data-optima.png | fig-data-optima | Pre-Training Scaling：预训练扩展 | Shukor 等 2025 图 5 | 论文证据 | 440×357 | Must Keep | figure-qa/data-optima.png |
| paper-multimodal-transfer.png | fig-multimodal-transfer | Pre-Training Scaling：预训练扩展 | 2610.14423v3 图 3 | 论文证据 | 1352×399 | Must Keep | figure-qa/multimodal-transfer.png |
| 01ScalingLaw19.png | fig-emergence-tasks | Pre-Training Scaling：预训练扩展 | Wei 等的多任务曲线。注意横轴与模型系列及随机基线 | 论文证据 | 1211×820 | Must Keep | 原位保留 |
| paper-mirage-metrics.png | fig-mirage-metrics | Pre-Training Scaling：预训练扩展 | Schaeffer 等图 3 的乘法实验分图。（左）严格匹配准确率。（右）负 token 编辑距离 | 论文证据 | 1620×586 | Must Keep | 原位保留 |
| paper-lifetime-optimal.png | fig-lifetime-optimal | Pre-Training Scaling：预训练扩展 | Sardana 等 v3 图 2 | 论文证据 | 1780×482 | Must Keep | figure-qa/lifetime-optimal.png |
| train-vs-test.png | fig-train-vs-test | Post-Training Scaling：后训练扩展 | 更新模型权重的后训练与固定权重的推理时计算 | 原理或架构 | 1692×940 | Must Keep | 原位保留 |
| paper-o1-compute.png | fig-o1-compute | Post-Training Scaling：后训练扩展 | OpenAI o1 技术报告的原始双图。左为训练时计算，右为测试时计算 | 论文证据 | 1980×1113 | Must Keep | 原位保留 |
| paper-rl-cross-scale.png | fig-rl-cross-scale | Post-Training Scaling：后训练扩展 | Tan 等 ACL 2026 版图 1(c–d)。Base 与 Instruct 的模型内计算外推 | 论文证据 | 1620×522 | Must Keep | 原位保留 |
| paper-r1-accuracy.png | fig-r1-accuracy | Post-Training Scaling：后训练扩展 | DeepSeek-R1 v2 图 1(a) | 论文证据 | 955×706 | Merge | figure-qa/r1-training.png |
| 02TTScaling03.png | fig-r1-length | Post-Training Scaling：后训练扩展 | DeepSeek-R1 v2 图 1(b) | 论文证据 | 1260×782 | Merge | figure-qa/r1-training.png |
| 02TTScaling04.png | fig-r1-prompt | Post-Training Scaling：后训练扩展 | DeepSeek-R1 v2 训练提示模板 | 论文证据 | 751×132 | Remove | 正文代码块 |
| paper-scalerl.png | fig-scalerl | Post-Training Scaling：后训练扩展 | Khatri 等 v1 图 1 | 论文证据 | 1620×645 | Must Keep | figure-qa/scalerl.png |
| paper-iso-frontier.png | fig-iso-frontier | Post-Training Scaling：后训练扩展 | Cheng 等 v1 图 6 | 论文证据 | 908×389 | Must Keep | figure-qa/iso-frontier.png |
| rl-loop.png | fig-rl-loop | Post-Training Scaling：后训练扩展 | 后训练的 Rollout、环境、验证和权重更新循环 | 原理或架构 | 1676×902 | Must Keep | 原位保留 |
| 02TTScaling01.png | fig-cot | Inference-Time Scaling：推理时扩展 | 思维链提示。对照直接回答和带中间步骤的示例 | 论文证据 | 1567×772 | Must Keep | 原位保留 |
| 01ScalingLaw18.png | fig-emergence-protocol | Inference-Time Scaling：推理时扩展 | Wei 等少样本评测流程 | 论文证据 | 1042×277 | Remove | 正文 CoT 示例 |
| inference-paths.png | fig-inference-paths | Inference-Time Scaling：推理时扩展 | 推理时扩展的三种方向：深度、宽度与搜索 | 原理或架构 | 1540×1176 | Must Keep | 原位保留 |
| 02TTScaling02.png | fig-prm | Inference-Time Scaling：推理时扩展 | Snell 等的过程奖励搜索。对照搜索树中保留、丢弃和继续展开的路径 | 论文证据 | 1551×742 | Must Keep | 原位保留 |
| paper-snell-allocation.png | fig-snell-allocation | Inference-Time Scaling：推理时扩展 | Snell 等 v1 图 7 | 论文证据 | 2034×710 | Must Keep | figure-qa/snell-allocation.png |
| paper-snell-tradeoff.png | fig-snell-tradeoff | Inference-Time Scaling：推理时扩展 | Snell 等 v1 图 9 | 论文证据 | 2040×722 | Must Keep | figure-qa/snell-tradeoff.png |
| verifier-scaling.png | fig-verifier-scaling | Inference-Time Scaling：推理时扩展 | 生成模型与验证模型的双重计算扩展 | 原理或架构 | 1668×1054 | Must Keep | 原位保留 |
| 02TTScaling05.png | fig-reward-types | Inference-Time Scaling：推理时扩展 | DeepSeek-GRM 的奖励生成范式与评分模式 | 论文证据 | 1301×657 | Must Keep | 原位保留 |
| 02TTScaling06.png | fig-grm-performance | Inference-Time Scaling：推理时扩展 | DeepSeek-GRM。不同奖励模型在采样预算下的表现 | 论文证据 | 673×437 | Must Keep | 原位保留 |
| 02TTScaling07.png | fig-grm-spct | Inference-Time Scaling：推理时扩展 | DeepSeek-GRM。SPCT 的训练与推理流程 | 论文证据 | 1332×866 | Must Keep | 原位保留 |
| adaptive-budget.png | fig-adaptive-budget | Inference-Time Scaling：推理时扩展 | LLMSys 原创示意 | 原理或架构 | 1682×780 | Must Keep | figure-qa/adaptive-budget.png |
| paper-diffusion-search.png | fig-diffusion-search | Inference-Time Scaling：推理时扩展 | Novikov 2025 图 2 | 论文证据 | 1136×321 | Merge | figure-qa/diffusion-search-results.svg |
| paper-diffusion-nfe.png | fig-diffusion-nfe | Inference-Time Scaling：推理时扩展 | Novikov 2025 图 1 | 论文证据 | 791×648 | Merge | figure-qa/diffusion-search-results.svg |
| agent-loop.png | fig-agent-loop | Agentic Scaling：智能体扩展 | 从模型内部计算扩展到外部环境交互 | 原理或架构 | 1676×1062 | Must Keep | 原位保留 |
| paper-metr-horizon.png | fig-metr-horizon | Agentic Scaling：智能体扩展 | METR 论文图 1。模型发布时点与 50% 任务完成时域，阴影为置信区间 | 论文证据 | 1628×894 | Must Keep | 原位保留 |
| paper-metr-fit.png | fig-metr-fit | Agentic Scaling：智能体扩展 | METR v4 图 4 | 论文证据 | 2250×1800 | Must Keep | figure-qa/metr-fit.png |
| 02TTScaling08.png | fig-ttd-dr | Agentic Scaling：智能体扩展 | TTD-DR 图 2。研究计划、检索与报告改写的反馈过程 | 论文证据 | 886×236 | Must Keep | 原位保留 |
| parallel-agents.png | fig-parallel-agents | Multi-Agent Scaling：多智能体扩展 | 串行单 Agent 与中心管理的并行 Agent | 原理或架构 | 1676×772 | Must Keep | 原位保留 |
| paper-anthropic-research.png | fig-anthropic-research | Multi-Agent Scaling：多智能体扩展 | Anthropic 工程博客架构图 | 工程架构 | 4584×2579 | Must Keep | figure-qa/anthropic-research.png |
| 02TTScaling09.png | fig-tumix-loop | Multi-Agent Scaling：多智能体扩展 | TUMIX 的工具 Agent、跨轮共享与答案评估 | 论文证据 | 1313×555 | Must Keep | 原位保留 |
| agent-topologies.png | fig-agent-topologies | Multi-Agent Scaling：多智能体扩展 | Kim 等 v1 表 2 | 原理或架构 | 2656×464 | Must Keep | figure-qa/agent-topologies.png |
| paper-agent-topology-results.png | fig-agent-topology-results | Multi-Agent Scaling：多智能体扩展 | Kim 等 v1 图 2 | 论文证据 | 962×710 | Must Keep | figure-qa/agent-topology-results.png |
| paper-agent-count.png | fig-agent-count | Multi-Agent Scaling：多智能体扩展 | Kim 等 v1 图 5 | 论文证据 | 1185×491 | Must Keep | figure-qa/agent-count.png |
| paper-agent-cost-v1.png | fig-agent-cost | Multi-Agent Scaling：多智能体扩展 | Kim 等 v1 图 3 | 论文证据 | 900×332 | Must Keep | figure-qa/agent-cost.png |
| scaling-lifecycle.png | fig-scaling-lifecycle | Multi-Agent Scaling：多智能体扩展 | 五种 Scaling 扩展范式在模型生命周期中的关系 | 原理或架构 | 1604×1242 | Must Keep | 原位保留 |
| 01ScalingLaw04.png | — | Kaplan 基础背景 | 下一 token 预测示意 | 原理 | 1653×703 | Remove | 作者版本已从正文撤下，原素材留存 |
| model-structure.png | — | 1.1 图源 | 原有配图 | 存档或 Reference | 1708×1188 | Optional | 保留原资产 |

## 本轮交付的图片

| 新资产 | 来源 | 网页资产尺寸 | 处理与可读性检查 |
| --- | --- | ---: | --- |
| [kaplan-boundaries.png](images/figure-qa/kaplan-boundaries.png) | [Kaplan 等 v1 图 9 左、图 4 左](https://arxiv.org/pdf/2001.08361) | 3240×982 | (a)(b) 横排，编号居中置于图下 |
| [kaplan-generalization.png](images/figure-qa/kaplan-generalization.png) | [Kaplan 等 v1 图 2、图 8 左](https://arxiv.org/pdf/2001.08361)、[Step Law v7 图 1](https://arxiv.org/pdf/2503.04715v7) | 3240×835 | (a) 样本效率、(b) 跨语料评测与 (c) Step Law 横排 |
| [step-law.png](images/figure-qa/step-law.png) | [Step Law v7 图 1](https://arxiv.org/pdf/2503.04715v7) | 1825×1466 | (c) 的单图素材留存 |
| [chinchilla-compute-optimal.png](images/figure-qa/chinchilla-compute-optimal.png) | [Hoffmann 等图 2、图 3](https://arxiv.org/pdf/2203.15556) | 3240×1734 | 两种估计方法左右并列，保留各自三个子图 |
| [chinchilla-fit-exponents.png](images/figure-qa/chinchilla-fit-exponents.png) | [Hoffmann 等图 4、表 2](https://arxiv.org/pdf/2203.15556) | 3240×907 | 联合拟合在左，指数表在右 |
| [routed-scaling.png](images/figure-qa/routed-scaling.png) | [Clark 等图 1](https://proceedings.mlr.press/v162/clark22a/clark22a.pdf) | 3240×987 | 三幅图等高横排，共享图例在上，编号居中置于图下 |
| [mixed-modal.png](images/figure-qa/mixed-modal.png) | [Aghajanyan 等图 4](https://arxiv.org/pdf/2305.17247) | 2686×2026 | 保留四种模态组合的坐标及各自色条 |
| [data-optima.png](images/figure-qa/data-optima.png) | [Shukor 等 v2 图 5](https://arxiv.org/pdf/2507.09404v2) | 1732×1367 | 三元图单独放大，保留形状图例、色条及三条轴 |
| [multimodal-transfer.png](images/figure-qa/multimodal-transfer.png) | [Khandelwal、Tarun 等 v3 图 3](https://arxiv.org/pdf/2610.14423v3) | 3240×1006 | 迁移矩阵、音频复用与视觉复用三幅图横排 |
| [lifetime-optimal.png](images/figure-qa/lifetime-optimal.png) | [Sardana 等 v3 图 2](https://arxiv.org/pdf/2401.00448v3) | 3240×992 | 三幅图等高横排，保留各自色条与轴标 |
| [r1-training.png](images/figure-qa/r1-training.png) | [DeepSeek-R1 v2 图 1(a–b)](https://arxiv.org/pdf/2501.12948v2) | 3240×1273 | 准确率与回答长度并排，统一分图标记 |
| [scalerl.png](images/figure-qa/scalerl.png) | [Khatri、Madaan 等图 1](https://proceedings.iclr.cc/paper_files/paper/2026/hash/75ea88aca02640cca54c1231db8cacdd-Abstract-Conference.html) | 3240×1360 | 拟合与下游对照横排，保留原坐标与图例 |
| [iso-frontier.png](images/figure-qa/iso-frontier.png) | [Cheng 等图 6](https://proceedings.mlr.press/v306/cheng26n.html) | 2139×979 | 保留两个题组、rollout 数和奖励刻度 |
| [snell-allocation.png](images/figure-qa/snell-allocation.png) | [Snell 等图 7](https://arxiv.org/pdf/2408.03314) | 3240×1290 | 比例扫描和分组柱状图横排 |
| [snell-tradeoff.png](images/figure-qa/snell-tradeoff.png) | [Snell 等图 9](https://arxiv.org/pdf/2408.03314) | 3226×1226 | 保留两个实验面板和共同难度色条 |
| [diffusion-search-results.svg](images/figure-qa/diffusion-search-results.svg) | [Novikov 等 v1 图 2、图 1](https://arxiv.org/html/2501.09732v1) | SVG | 原始矢量机制和结果并排，编号置于图下 |
| [metr-fit.png](images/figure-qa/metr-fit.png) | [Kwa 等 v4 图 4 节选](https://arxiv.org/pdf/2503.14499v4) | 3240×1990 | 正文并排放大两个代表模型 |
| [metr-fit-full.png](images/figure-qa/metr-fit-full.png) | [Kwa 等 v4 图 4](https://arxiv.org/pdf/2503.14499v4) | 2246×1792 | 完整原图留档 |
| [agent-topology-results.png](images/figure-qa/agent-topology-results.png) | [Kim 等 v1 图 2](https://arxiv.org/pdf/2512.08296v1) | 3246×2459 | 保留四个基准、共同图例和相对变化值 |
| [agent-count.png](images/figure-qa/agent-count.png) | [Kim 等 v1 图 5](https://arxiv.org/pdf/2512.08296v1) | 2613×1147 | 独立呈现两个基座模型的 agent 数量实验 |
| [agent-cost.png](images/figure-qa/agent-cost.png) | [Kim 等 v1 图 3](https://arxiv.org/pdf/2512.08296v1) | 3226×1233 | 保留三个模型家族的坐标轴、误差线与图例 |
| [agent-topologies.png](images/figure-qa/agent-topologies.png) | [Kim 等 v1 的实验设置](https://arxiv.org/html/2512.08296v1) | 2484×1249 | draw.io 重绘。五种拓扑用两行展示 |
| [anthropic-research.png](images/figure-qa/anthropic-research.png) | [Anthropic Research 工程文章](https://www.anthropic.com/engineering/multi-agent-research-system) | 2280×1330 | draw.io 重绘。保留 Lead、Worker、Tools、Memory 和引用关系 |
| [adaptive-budget.png](images/figure-qa/adaptive-budget.png) | LLMSys 机制示意 | 2077×790 | draw.io 重绘。对齐三档预算，减少空白 |

论文 PNG 直接从 PDF 页面裁出，按 480–600 DPI 渲染后组版。部分 PDF 本身嵌入位图，导出尺寸增大不会增加原始细节。Diffusion 保留作者发布的原始 SVG。

## 退出正文与替换

- `01ScalingLaw04.png` 为作者版本已撤下的下一 token 图。
- `01ScalingLaw18.png` 的 Few-shot 情感分类图撤下。前一幅 CoT 图继续展示带中间步骤的示例。
- `02TTScaling04.png` 的 R1-Zero Prompt 截图改为正文代码块。
- 组合图与重绘图的旧素材按上表保留，正文切换到 `images/figure-qa/`。三份重绘的 `.drawio` 源文件与 PNG 同名。
- Multi-Agent 拓扑和数量的实验图各自保留，避免四组箱线图与两个数量对照图共用展示宽度。
