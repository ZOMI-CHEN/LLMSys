# 配图来源

evolution、access、transfer、prefixes、architectures、steps、paths 按本节作者提供的相应示意图逐项重绘。第十一张存储计算器由 kd.html#cache 实现。

gkd.png 取自 Agarwal、Vieillard、Zhou、Stanczyk、Ramos、Geist、Bachem 的 [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/pdf/2306.13649#page=1)，ICLR 2024，图 1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。仅裁去图外正文和说明，保留全部面板、坐标及图例。

## 论文图、技术报告与项目原图

正文图注使用原始图号链接。除下列裁切、组图外保留原始图例和坐标。arXiv 非独占分发许可仅说明作者允许 arXiv 分发，未确认其他转载权的图片仅用于本地审阅，对外发布前需核清授权。

| 文件 | 原始来源与内容 | 使用与许可记录 |
|---|---|---|
| toy2.svg、acc.svg | Gu 等 [MiniLLM v6](https://arxiv.org/html/2306.08543v6) 图 2（连续变量、密度）与图 6（生成长度、ExAccErr 百分比） | 原始 SVG，arXiv 非独占分发 |
| framework.png | Hsieh 等 [Distilling Step-by-Step! v2](https://arxiv.org/html/2305.02301v2#S1.F2) 图 2，任务前缀 | 原始 PNG，arXiv 非独占分发 |
| imitation.png | Gudibande 等 [v1 图 1](https://arxiv.org/html/2305.15717v1#S1.F1)，模仿数据量或模型规模对人工评价、NQ 准确率 | 三幅 SVG 内嵌同名 draw.io 文件，按原序组装，arXiv 非独占分发 |
| gkd7.png | Agarwal 等 [ICLR 2024 图 7](https://arxiv.org/pdf/2306.13649#page=8)，横轴散度、纵轴学生数据占比 | 第 8 页裁出热图，许可同图 1 |
| mimo.png、mopd.png | Xiaomi [MiMo-V2-Flash v2](https://arxiv.org/html/2601.02780v2) 图 3 训练流程、图 6 训练步数与准确率 | 原 PNG 与双面板 SVG 原序组图，后者内嵌同名 draw.io 文件，arXiv 非独占分发 |
| opsd.svg | Zhao 等 [OPSD v3 图 1](https://arxiv.org/html/2601.18734v3#S1.F1)，双分支 | 未修改，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| sdpo.svg | Hübotter 等 [SDPO v2 图 1](https://arxiv.org/html/2601.20802v2#S1.F1)，生成次数与准确率 | 未修改，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| chunk.png | Minixhofer 等 [ALM v4 图 1](https://arxiv.org/html/2503.20083v4#S1.F1)，片段对齐 | 未修改，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| vis.png | Cai 等 [LLaVA-KD v1 图 2](https://arxiv.org/html/2410.16236v1#S3.F2)，训练阶段和关系矩阵 | 原始 PNG，arXiv 非独占分发 |
| sample2.jpg | Yin 等 [DMD2 项目](https://tianweiy.github.io/dmd2/) 四步 SDXL 展示区 [001.jpg](https://tianweiy.github.io/dmd2/static/images/gallery_pools/001.jpg) | 未修改，项目样张的单独授权未确认 |
| aime.svg | Lu 等 [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/svgs/experiment-on-policy-distillation-loras.svg)，追加计算量与 AIME’24 | 原始 SVG，2025，未确认转载许可 |

## 复算

在本目录使用 Node.js 20+ 运行 `node recovery.mjs` 输出五组两档预算读数，`node verify.mjs` 检查基础算例，安装 PyTorch 后运行 `python3 check_kd.py` 检查正文函数。订单模型不加载外部权重。测试按状态枚举概率，D 组使用 2026 至 2037 的首调采样种子。
