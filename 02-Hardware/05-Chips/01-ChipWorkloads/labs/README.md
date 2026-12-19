# 5.1 计算负载实验

在本目录运行 `python3 reproduce.py`。依赖 Python 3.9+、Node.js 18+ 和本仓库的 configs、scripts。脚本运行 check.cjs，复算预训练和视频理解的负载，检查两组骨干配置，汇总公开微基准并重建 baseline.csv。正文方向导数示例另需 NumPy。

lab.html 与 Node 校验共用 model.js。构建后使用正文内的滑条。入口参数依次为 P（序列配对）、D（专家）、S（状态）、A（复用）、B（异形矩阵）、G（投影梯度）、C（生成网络）、F（融合）、T（训练）。每个面板可以导出当前配置下的 CSV 和曲线 SVG。图中连接离散点的线仅作引导。

baseline.csv 中 M 为输入行数，配对项按单条等长序列、一个对应层计算。单位后缀 B 为字节，us 为微秒，tok_s 为每卡每秒有效 token。训练综合模型只扫描 128 到 8192 行，其余留空。训练估计按同一组 FP8 峰值假设，其他对照默认 BF16。所有模型均为教学估计。

ldgsts_tput.csv 和 tma2d_tput_results.csv 来自 [SemiAnalysisAI/microbench-blackwell](https://github.com/SemiAnalysisAI/microbench-blackwell/tree/9a068d853d5c3676939eb46fe21ff6d6a2a4133b/compare_mem_throughput)，保留其原始字段和 B/s 单位。复算时按每个 SM 在途字节数取最高带宽，没有将它拟合到教学芯片。

第二轮补充的 W、H、U、R 沿用同一实验入口。W 由 reproduce.py 调用全书 estimate_model_flops 分别计算 2K 至 128K，按模块核对后写入 workload-data.js。U 从两份原始 CSV 取匹配的在途字节档位和各档带宽最大值。H 对比固定 A、只改峰值的 B 和只改 HBM 与 SRAM 的 C。R 用 Google 的十进制 FP4 与 HBM 规格求折点。S 的 Dense 权重使用名义 100 GB，专家数是跨 token 独立、单 token 内无放回抽样的期望。A 的当前下界只包括计算与最低 HBM 流量，cold 字段为全部冷读写的微秒数。
