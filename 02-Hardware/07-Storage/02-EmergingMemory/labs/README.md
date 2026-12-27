# 7.2 两个访存实验

在本目录运行。静态网页直接使用 memory.js 和 view.js，样式依赖四级上目录的 assets/simulation.css 和本地 memory.css。无需安装额外软件包。命令行复算使用 Node.js 18+ 和 Python 3.9+，verify.py 还要读取仓库中的 scripts 与 configs。

```sh
node check.cjs
node check.cjs --csv > sweep.csv
python3 verify.py
```

第一项遍历两个模型、六档上下文、128 档 Batch 下的六种系统，另对 MoE 枚举四种驻留数。检查分条守恒、最大通路时间、能耗、整页利用率、重叠、容量边界与反求带宽。CSV 输出实验一全表与实验二驻留 224 个时的三组基线。放不下时留空，实验二不估能耗。第三项直接调用全书模型 v1.2 的参数及状态函数，独立核对权重、追加后的容量和逐步读写。

用下面的命令查找 Batch 16、32K、10 ms 的驻留区间。

```sh
node -e 'const m=require("./memory.js");for(let hot=0;hot<=256;hot++){const r=m.hybrid({...m.defaults,batch:16,hot});if(r.flash.fit&&r.flash.ms<=10)console.log(hot,r.flash.need/1e9,r.flash.ms)}'
```

实验一默认 MoE、Batch 8、32K，HBM4E 约 4.881 ms。实验二默认 Batch 12，其余参数见 memory.js 中 defaults，约 9.278 ms。只把页内利用率从 75% 降到 50%，应显示 12.881 ms，超过默认的 10 ms 预算。模型参数、单位、来源及适用范围见正文。GB 是十进制，512 × 2^30 B 的外置容量约合 549.76 GB。实验二使用单外置路径，服务时间按 48 层启动开销加有效流量除以带宽计算，未模拟队列、算力、分片通信或实测设备。热力图的颜色判定使用未舍入值。

在仓库根目录运行以下命令生成嵌入页。

```sh
python3 scripts/book.py render 02-Hardware/07-Storage/02-EmergingMemory/section.qmd
```

[实验技术说明](notes.md) 保留完整推导、硬件参数与工作点，网页使用 [离线 MathML 版](notes.html)。修改说明后可从本目录重新生成。Stream Blocking 校验仅验证字节顺序和载荷守恒。

```sh
quarto pandoc notes.md --standalone --mathml --include-in-header=notes-style.html -o notes.html
python3 stream_blocking.py
```
