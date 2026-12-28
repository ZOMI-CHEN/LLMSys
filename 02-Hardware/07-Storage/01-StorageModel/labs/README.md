# 7.1 实验复现

在仓库根目录使用 Python 3.10+ 与 Node.js 18+，无需安装额外包。两份页面直接使用同一个 model.js。脚本从 scripts/ 和 configs/ 读取 V1.2 规范，运行正文 Python 示例，交叉检查模型、传输、会话容量和视频算例，并把 JS 队列逐事件结果与独立的闭式计算和 16 种命中组合逐一比较。

```bash
python3 scripts/verify_model_params.py
python3 02-Hardware/07-Storage/01-StorageModel/labs/verify.py
python3 scripts/book.py render 02-Hardware/07-Storage/01-StorageModel/section.qmd
python3 -m http.server 8000 --bind 127.0.0.1 --directory _book
```

[本地书页](http://127.0.0.1:8000/02-Hardware/07-Storage/01-StorageModel/section.html) 也可直接访问同目录下的 labs/load.html 与 labs/lookup.html。单设备容量按 1 GB = 10^9 Byte 计算，行和请求大小直接使用 Byte。数据均由解析模型生成，无硬件采样。

连续加载默认使用 25 GB/s 聚合读、200 GB/s Host Memory 读写合计、50 GB/s 单向链路及 500 GB/s 接收端。改 SSD 为 100 后，时间从 6.4 秒降到 3.2 秒。切换直达去掉 Host Memory 双向流量。热力图每格按当前对象重新计算。

随机读取默认按 90% 独立行命中、4096 Byte 粒度、80 μs 固定时延、队列 32、512 个可发请求和 40 μs 窗口计算。曲线的持续未命中流与隔离的四行查询分开计时。固定时延可并行，下层和回传分别串行，槽位在收到行后释放。换成 Host Memory 预设后，粒度、固定时延、下层带宽重置为 1024 Byte、1 μs、100 GB/s。所有路径均忽略软件开销、额外拷贝和背景负载。

实验二的稳态 I/O 读数与四行查找的时间线分开计算。默认每次 4096 B、平均在途 32、平均完成延迟 100 μs，对应 320,000 IOPS 和 1.31072 GB/s。改为 64 KB（65,536 B）后需要 20.97152 GB/s，超过对照链路的 10 GB/s。此时仅传输就要求平均完成延迟至少为 209.7152 μs。延迟下限按持续传输计算，设备的 IOPS 上限和额外排队可能使延迟更高。重置恢复两个区域的默认值。
