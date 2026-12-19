# 5.2 数值实验复算

在本目录使用 Node.js 20 或更新版本、Python 3.9 或更新版本。校验不需要安装第三方包。

```sh
node verify.js
python3 check_blocks.py
```

第一条命令复算浮点边界、舍入、部分和、低秩误差、缓存与四个投影工作点。第二条命令独立枚举五种微浮点码点和相邻中点，交叉检查 JavaScript 的饱和与最近偶数舍入。再按低半字节在先打包 E2M1，测试 16 和 32 两种块长、尾块补零、逐项解码与分段恢复的点积。张量级尺度用双精度容器计算，容量按 4 B 计。这里只检验数值关系，不模拟 GPU 指令内部截断或物理 swizzle。

从仓库根目录预览，保留共享样式表的相对路径。

```sh
python3 scripts/book.py render 02-Hardware/05-Chips/02-NumericFormats/section.qmd
python3 -m http.server 8080 --bind 127.0.0.1 --directory _book
```

访问 [本节](http://127.0.0.1:8080/02-Hardware/05-Chips/02-NumericFormats/section.html)。正文实验一[数据格式与精度选择](explore.html?accuracy)复用 numeric.js 和实测 tensors.js。MXFP6 采用 E3M2。MX 按每组最大绝对值向上选二次幂尺度，NVFP4 使用张量尺度与 E4M3 块尺度，均为教学策略。峰值倍率为 1 时保留原样本。尾组分配完整尺度，元素不补齐。

实验二[张量布局与数据预取](explore.html?layout)以 128×64 和 64×128 两块输入计算。每次访问对位地址除以 256 向下取整，去重得到 32 B 扇区数。双缓冲 NVFP4 为 18 KiB，BF16 为 64 KiB。流水把搬运和计算各建模为串行资源，发起第 i 次搬运须等上次搬运和同槽的上次计算都结束。装填等待纳入利用率。张量为合成尺寸，FP4 与 FP8 为裸码。执行 `node verify_explore.js` 复算。

视频样本按逻辑形状 [1,2,4,128,80] 取数。NTHWC 每行 80 个通道，NCTHW 每行 128 个宽度位置，行距向上对齐到 16 B。MXFP6 的两个数据区分别为 65536 B 和 61440 B，尺度从各自数据区末尾开始，每行独立分组。验证脚本检查两种布局的地址、填充与末组尺度。

默认按扇区估计六块，另两档使用正文的四块模型。固定 C 为 6，L 为 4 时单、双、三级用时依次为 40、28、28，L 为 8 时依次为 56、38、38。固定档的利用率包含解包，与默认档的纯 MMA 占比口径不同。

### 扩展实验

保留原版[编码](lab.html?A)、[张量](lab.html?B)、[归约](lab.html?C)、[块格式](lab.html?D)、[Roofline](lab.html?E)、[旁路](lab.html?rank)和[路由](lab.html?router)的独立入口。下表仅对应扩展实验。

| 入口 | 数据和默认复核值 |
|---|---|
| A | E4M3FN，1.19 → 1.25。每步减 0.00001，FP16 最近偶数、随机、FP32 一万步后分别为 1、0.8994140625、0.8998641968 |
| B | 实测 Q 的峰值 1.698922，教学模式 FFN Down 第 8 列放大 32 倍，动态缩放在第 20 步有 1/256 越界 |
| C | 6 × 1024 × 6，BF16 顺序累加，输入项 0.002893，累加项 0.030761，总误差 0.031434 |
| D | 8 × 128，MXFP4 32 个块，4.25 bit/元素，NMSE 0.04097。NVFP4 计 4 B 全局尺度，NMSE 0.009141 |
| E | Dense 单行 NVFP4 前向 28.558304 μs，额外开销 67.831968 μs 持平。Dense 32K 单行 BF16 缓存 2.19189453125 GiB |
| rank / router | 秩 4、谱衰减 1，相对误差 0.048128。BF16 Top-4 有 17/256 个集合改变 |

### 实测张量复现

网页直接加载 tensors.js。重新采集使用 Python 3.12 和 NumPy 2.3.5，在 labs/ 下执行。仅需下载一次 [makemore 姓名语料](https://github.com/karpathy/makemore/blob/master/names.txt)，脚本先校验 SHA-256。使用与 [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) 同类的单层字符 Transformer，本地重新训练，无预训练权重依赖。

```sh
curl -fL https://raw.githubusercontent.com/karpathy/makemore/master/names.txt -o /tmp/llmsys-names.txt
python3 capture.py /tmp/llmsys-names.txt
```

使用 NumPy default_rng(52)、FP64、4 头、16 通道、长度上限 16 和 64 维 ReLU 中间层。逐姓名训练 1000 步，Adam 学习率从 0.01 线性衰减。输入 olivia，记录查询权重、投影、第一头概率、ReLU 激活、残差输出梯度和查询权重梯度。交叉熵约 2.32875，八组参数各取最大绝对梯度的位置做中心差分。不同 BLAS 和版本可能影响末位。合成模式独立使用 JavaScript 种子 52，参考值为 binary64，量化不改变实际数组字节数。

### 系统估算

GB 为十进制，MiB 和 GiB 为二进制。4 TB/s 与各格式峰值为教学假设。没有峰值参数的格式只计容量。训练按需转换不计临时内存，其他策略计算常驻副本。N-gram 仅计 BF16 查表本体。DiT 只计单次视频投影，MoE 时间为单个活跃专家。状态与计时分别建模，均不含额外布局填充。NVFP4 系统估计略去固定的 4 B，W4A16 每 128 个元素有 2 B 尺度，融合解包且不写回展开权重。
