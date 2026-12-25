# 6.8 实验复算

两个页面与命令行共用 [network.js](network.js)，无需安装第三方包。界面入口为 [报文效率](transfer.html) 和 [MoE 路由](routing.html)。在本目录使用 Python 3 和 Node.js 18 或更高版本运行下列命令。

```sh
python3 verify.py
node replay.js transfer > /tmp/ibe-transfer.csv
node replay.js injection > /tmp/ibe-injection.csv
node replay.js routing 68 dispatch grouped 2 > /tmp/ibe-dispatch.json
node replay.js routing 68 dispatch striped 2 > /tmp/ibe-striped.json
node replay.js routing 68 combine grouped 2 > /tmp/ibe-combine.json
```

- 校验从仓库的 configs 和 scripts 读取 V1.2 规格及独立估算结果，需要保留仓库相对路径。浏览器和 replay.js 可单独运行。本文未测量硬件。消息大小按二进制换算（1 KB = 1024 B，1 MB = 1024 KB），GB/s 按十进制。
- verify.js 另行复算 8,192 B 写入的两帧长度、400 Gb/s 下直通与存储转发的起发时间差，以及两个入口汇聚到单个出口的积压和排空时间。这些算例独立于实验一的固定网络时延，避免重复计费。
- transfer 生成三种封装、两档线速、三档有效载荷 MTU 及全部消息档位的组合。CSV 末三列 `fixed_us`、`payload_us`、`overhead_us` 分别记录固定时间、有效载荷串行化时间、封装及间隔时间，三者之和为 `total_us`。固定成本为 3 μs，剩余效率 95%，额外开销 0 B。按 IB 子网内 RC Write、RoCEv2 IPv4 RC Write 与 UET 1.1 IPv4/UDP RUD 标准请求分别计费，不对单向数据量叠加反向 ACK。
- injection 复用单卡传输内核，取 4,096 B 载荷上限，固定 32 个等长块。每张网卡拥有独立的对端与路径带宽，单卡串行、各卡并发。扫描三种封装、两档单卡速率、十档网卡数与全部块大小。rounds 为发送轮数，last_nics 为末轮活跃网卡数。单卡协议曲线不随网卡数改变。
- routing 参数依次为种子 63–73、通信方向、专家放置、重组时延 0–20 μs。每个输出含九个热点档位。matrix_B 是 32 × 32 的行主序矩阵，行是发送端。tokenExperts 以源节点和原始 token 序号排列，每个 token 有 16 个不同专家。expertHits 按专家编号统计。
- link_B 与 utilization 的前 32 项为各节点发送，其后 32 项为接收。再后两组各 32 项分别表示 Leaf 到 Spine、Spine 到 Leaf，按 Leaf 编号乘 4 加 Spine 编号索引。sortedFCT_us 以一条非空有向节点对流为一个样本，升序排列。P99 采用最近秩。容量分配的时间步长为 1 μs，速率为每条有向链路 50,000 B/μs。
- verify.js 比较包数、尾包、字节数、速率关系、Top-16 唯一性、放置对照、两向矩阵、各级链路流量与容量约束。另用 0.25 μs 步长复算 24 个工作点，并对 11 个种子比较路径策略。verify.py 将结果与全书参数和通信估算器核对。

从仓库根目录构建单节后，打开生成的 section.html 可检查嵌入布局。

```sh
python3 scripts/book.py render 02-Hardware/06-Networks/08-IBEthernet/section.qmd
```
