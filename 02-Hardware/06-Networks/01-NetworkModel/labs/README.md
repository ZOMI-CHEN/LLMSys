# 6.1 通信负载复算

在本目录执行以下命令，使用 Python 3.9+ 和 Node.js 标准库。配置来自仓库根目录的 configs 和 model-spec.md。容量 KB、MB、GB 按 1024 进位，速率 GB/s、Gb/s 按 1000 进位。

~~~sh
python3 figures.py --spec-only
node verify.cjs
python3 video.py
~~~

第一条调用全书 scripts/llmsys_common.py，核对主干参数、四槽卷积状态和三个上下文长度的交接量，只更新 spec.js，保留已编辑的 draw.io 源稿。第二条验证模型参数、路由守恒、掩码、时间和端口下界。第三条单独从视频配置遍历所有时间片的目的卡。下载 video.py 后应在仓库的本目录运行。两套实验的 SVG 从 spec.js 读取与 draw.io 共用的字号、边框和线宽，动态公式用 MathML 排版。图源有变动时，在 images/ 下使用 draw.io 桌面版导出。

~~~sh
draw.io -x -f png -s 3 -b 8 -o . map.drawio split.drawio path.drawio parallel.drawio context.drawio separation.drawio modal.drawio video.drawio
~~~

回到仓库根目录执行以下命令，构建书页后用 HTTP 打开。

~~~sh
python3 scripts/verify_model_params.py
python3 scripts/book.py render 02-Hardware/06-Networks/01-NetworkModel/section.qmd
~~~

## 实验一 · 推理通信

[归约时间轴](timeline.html)对比同一组 TP 分片的 Prefill 和 Decode。每条时间轴从数据就绪时开始，虚线对应阶段预算除以串行归约次数。两行采用独立的时间刻度，固定开销按一次完整归约计算。默认 128 次归约，复制 GDN 后减少 48 次。按默认配置切到 Decode，将固定开销从 9 μs 降到 5 μs，累计耗时就会低于 1 ms。原入口 [generate.html](generate.html) 保留跳转。

[模型状态交接](state.html)复用 LLMSys-50B 的 GQA 和 GDN 配置。每条蓝色横线代表 1024 个 token，宽度表示 K/V 的位宽。下方容量条满刻度固定为 16K、BF16 的交接量。仅切换 K/V 格式，递归矩阵保持 FP32，卷积缓存保持四槽 BF16。按总字节数和单向有效带宽估算传输时间下界，预算为 5 ms。

两个入口都按理想有效载荷计数，未计量化元数据、格式转换与排队开销。

## 实验二

[MoE](train.html)与[视频](train.html?video)共用一个矩阵和拓扑。各端点和跨域上行均为单方向、对称全双工，假定域内交换容量充足，跨域流量同时占用端点和上行。取发送、接收和两方向上行所需时间的最大值，再加一次整轮固定开销。未模拟排队、实际协议和传输的先后约束。矩阵显示 MB，计算使用未舍入的字节。

MoE 默认统计 BF16 分发。展开参数选择 FP8，每份由 12 KB 变成 6 KB，全组由 36 MB 降至 18 MB。未计量化尺度与转换，Combine 保持 BF16，不计入分发矩阵。切换到视频后使用独立的 BF16 配置。

MoE 每源 64 个 Token，每行共 1024 份专家输入，扣掉本地副本。均匀场景每个远端各 256 份，热点场景按截图的整数 MB 换算成最接近的整份向量，再给两格各补一份以保持总量。合计 3072 份，G0 收 1963 份。两组矩阵仅用于展示接收热点。video.py 和 model.js 都按时间维将 30 片连续分给四卡，相同目的卡的多个查询共用一份远端 KV。默认 40 层、30 步、单分支，窗口半径为一片。
