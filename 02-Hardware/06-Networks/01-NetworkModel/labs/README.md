# 6.1 通信负载复算

在本目录执行以下命令，使用 Python 3.9+ 和 Node.js 标准库。配置来自仓库根目录的 configs 和 model-spec.md。容量 KB、MB、GB 按 1024 进位，速率 GB/s、Gb/s 按 1000 进位。

~~~sh
python3 figures.py
node verify.cjs
python3 video.py
~~~

第一条调用全书 scripts/llmsys_common.py，核对主干参数、四槽卷积状态和三个上下文长度的交接量，重建 spec.js 与九份可编辑图源，组合图从 images/ 读取论文原图。第二条验证模型参数、路由守恒、掩码、时间和端口下界。第三条单独从视频配置遍历所有时间片的目的卡。下载 video.py 后应在仓库的本目录运行。两套实验的 SVG 从 spec.js 读取与 draw.io 共用的字号、边框和线宽，动态公式用 MathML 排版。图源有变动时，在 images/ 下使用 draw.io 桌面版导出。

~~~sh
draw.io -x -f png -s 3 -b 8 -o . map.drawio split.drawio path.drawio parallel.drawio context.drawio separation.drawio modal.drawio video.drawio state.drawio
~~~

回到仓库根目录执行以下命令，构建书页后用 HTTP 打开。

~~~sh
python3 scripts/verify_model_params.py
python3 scripts/book.py render 02-Hardware/06-Networks/01-NetworkModel/section.qmd
~~~

## 实验一

[同一模型的 Prefill 与 Decode](generate.html)使用同一组 TP 分片，假设各卡保留完整残差，输出投影沿求和维度切分。切换 GDN 复制可以去掉 48 次输出归约。FP8 对应理想载荷，未计缩放因子、格式转换和数值误差。蓝色条纹表示张量行数，箭头两侧的色带表示传输量，两者均用对数刻度。时间轴只表示先后顺序。固定开销计一次完整归约，固定占比条按时间比例绘制。预算只含归约。默认切换 Decode 后，固定开销由 9 降至 5 μs 即可通过 1 ms 教学预算。

## 实验二

[MoE](train.html)与[视频](train.html?video)共用一个矩阵和拓扑。各端点和跨域上行均为单方向、对称全双工，假定域内交换容量充足，跨域流量同时占用端点和上行。取发送、接收和两方向上行所需时间的最大值，再加一次整轮固定开销。未模拟排队、实际协议和传输的先后约束。矩阵显示 MB，计算使用未舍入的字节。

MoE 默认统计 BF16 分发。展开参数选择 FP8，每份由 12 KB 变成 6 KB，全组由 36 MB 降至 18 MB。未计量化尺度与转换，Combine 保持 BF16，不计入分发矩阵。切换到视频后使用独立的 BF16 配置。

MoE 每源 64 个 Token，每行共 1024 份专家输入，扣掉本地副本。均匀场景每个远端各 256 份，热点场景按截图的整数 MB 换算成最接近的整份向量，再给两格各补一份以保持总量。合计 3072 份，G0 收 1963 份。两组矩阵仅用于展示接收热点。video.py 和 model.js 都按时间维将 30 片连续分给四卡，相同目的卡的多个查询共用一份远端 KV。默认 40 层、30 步、单分支，窗口半径为一片。
