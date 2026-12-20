# 6.2 实验复算

在本目录运行 `node check.js`。只需 Node.js 18 或更新版本，计算和浏览器共用 model.js。回归测试覆盖三种线路速率、直连与均衡、再生、三种并行度的路由守恒、四卡归约和缓存迁移。运行 `node check.js --csv` 可以输出正文中的误码对照。

在仓库根目录运行 `python3 -m http.server 8062 --bind 127.0.0.1`，访问 [信号](http://127.0.0.1:8062/02-Hardware/06-Networks/02-PhysicalLayer/labs/link.html?signal)、[带宽](http://127.0.0.1:8062/02-Hardware/06-Networks/02-PhysicalLayer/labs/link.html?rate) 或 [路由](http://127.0.0.1:8062/02-Hardware/06-Networks/02-PhysicalLayer/labs/link.html?traffic)。样式来自仓库 assets/simulation.css。曲线用左右键读数，刷新恢复默认值。

- eyes.png 为信号默认参数下的波形与眼图。种子 62，线性同余伪随机数和 Box–Muller 高斯采样，每次扫描重置序列。显示前 200 个滑动窗口。采样抖动仅影响判决时刻，不移动示波时间轴。直连曲线始终关闭三种均衡与再生。纵轴下限 0.00001 是零误码显示位置。
- hot.png 为图 22 的静态复算样例。书页直接嵌入交互实验，默认值为八卡 MoE、50% 热点。将热点比例调整至 0% 即可复现均匀路由。连续专家放置，源卡 i 的非热点 token j 访问 (32i + 16j + k) mod 256，k 为 0 至 15。热点只选择 0 至 15。时间线将 Dispatch 和 Combine 分列在计算两侧。TP 和 KV 简化为一次通信阶段及后继计算。带宽横轴为离散消息档位。每轮时间按最忙端点计算，不含交换和排队。
- 两张结果图使用 840 CSS px 页面宽度和 2 倍像素密度。曲线 X 轴离散等距。三个实验均为教学模型，没有导入实测板卡数据。
