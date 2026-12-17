# 5.3 实验复算

在本节目录运行，需要 Node.js 20+、Python 3.9+、C11 编译器与仓库 configs/。不需要第三方包。

```sh
node labs/verify.js
python3 labs/check.py
```

第一条命令枚举掩码，逐拍核算 PE 工作，按地址集合统计每组的读写，检查容量单调性和路由尾块。第二条读取冻结配置和正文源码，编译 C 示例，运行 Python 生成器，并独立对比在线和整行 Softmax。CUDA 片段用于说明线程索引，未纳入 CPU 校验。

从仓库根目录构建并预览。

```sh
python3 scripts/book.py render 02-Hardware/05-Chips/03-ParallelDataflow/section.qmd
python3 -m http.server 8053 --bind 127.0.0.1 --directory _book
```

在浏览器打开 [5.3](http://127.0.0.1:8053/02-Hardware/05-Chips/03-ParallelDataflow/section.html)。lab.html 的查询串 branch、wave、shape、traffic、route 对应五组仿真，loops 和 five 是结构演示。拖动后可用方向键微调，复位恢复正文工作点。波前从 t=0 起算。曲线使用等间距的参数档位，容量与矩阵形状相邻档位的数值差可以不同。

所有结果均为教学模型。traffic 以 32×32 块为单位，输出和部分和用 FP32。route 只统计行槽，采用确定性路由，不启动共享专家。硬件计数器数据、指令发射时延、片外实际流量以及多设备通信不在模拟范围。

## 调度与设备放置

运行 `python3 labs/route.py` 可输出 512 个 token、64 行块下每隔 5 个百分点的热点扫描。Python 按完整轮数和剩余组直接分配计数，JavaScript 逐 token 模拟。check.py 比较全部 840 个工作点，检查 16 台设备的峰均比。比值以实际收到的有效行数计算，未模拟网络、排队和副本调度。

branch 的排列对照固定一半为真。shape 的供数上界只描述长期满块稳态，不修正有限块的理想周期。traffic 对同总量 OS 分组按最小和最大 a 取代表，端口下界使用独立带宽，忽略启动时延。loops 与 five 在正文折叠区内，可展开操作。
