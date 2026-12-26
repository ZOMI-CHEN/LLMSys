# 6.9 复算与工程校验

下列命令在本目录运行。模型和校验只依赖 Node.js 标准库，已用 Node.js 24 验证。页面与命令行共用 model.js，两个 HTML 入口复用仓库的 assets/simulation.css。页面内的 P99 扫描由 sweep.js 在 Worker 中计算。各次运行使用相同初始状态，无需随机种子。

~~~sh
node check.js
node replay.js roof > /tmp/roof.jsonl
node replay.js roof '{"gen":6,"nic":800,"bytes":4096}'
node replay.js dispatch > /tmp/dispatch.jsonl
node replay.js dispatch '{"skew":8}' > /tmp/incast.jsonl
node replay.js dispatch '{"sources":8,"gap":4,"delay":16,"mark":256,"mode":3}' > /tmp/eight.jsonl
~~~

每行是一个 JSON 对象。实验一包含参数、分项上限、饱和点和时间段，窗口为 1 时无有限饱和点，JSON 中为 null。实验二包含配置、汇总、1024 个完成时刻与采样序列。若不指定 mode，导出四条策略。所有时间用 μs，所有百分位采用 nearest rank，容量单位 KB、MB 按 1024 换算，速率单位 Gb/s 和 GB/s 用十进制。内嵌页面复算可从仓库根目录执行以下命令。

~~~sh
python3 scripts/book.py render 02-Hardware/06-Networks/09-RDMANIC/section.qmd
python3 -m http.server 8765 --bind 127.0.0.1 --directory _book
~~~

浏览器打开 [6.9 本地书页](http://127.0.0.1:8765/02-Hardware/06-Networks/09-RDMANIC/section.html)。

## 通信 Roofline

gen 取 4、5、6，nic 取 400、800，bytes 是单次载荷，depth 是全卡在途请求数，hbm 是可供 DMA 使用的显存带宽，share 是均分总带宽的活跃 GPU 数。各 GPU 共用同一个总窗口，未建模 QP 抢占与缓存失效。三条路径都收取生产 0.25 μs、传输固定成本 1 μs 和同步 0.5 μs。中转、直连与 GPU 发起的提交时间分别是 1.2、1、0.25 μs。中转前后还各有 0.55 μs 启动成本。提交率与提交时间分别代表稳态流水线能力和单次等待。

以下公式中带宽用 B/s，时延用 s，请求率用次/s。直连路径的带宽 $B_0$ 取可用 HBM、PCIe、NIC 载荷带宽中的最小值。PCIe Gen4、Gen5、Gen6 x16 单向基准依次取 31.5、63、120 GB/s，再乘 85%。端口线速乘 94%，默认可用 HBM 为 180 GB/s。直连时 $B=B_0$。中转基线的两次复制串行执行，单次带宽 $B_c$ 取可用 HBM、有效 PCIe 与 42 GB/s 中的最小值，因此 $B=(1/B_0+2/B_c)^{-1}$。

按中转、CPU 提交直连、GPU 发起的顺序，固定时延 $L_0$ 分别为 4.05、2.75、2.00 μs，提交率上限 $R_{\rm req}$ 分别为每秒 600 万、1200 万、4000 万条。单条请求在无排队时占用 $L_0+S/B$ 秒，在途深度 $D$ 最多覆盖 $DS$ 字节。取三项上限的最小值作乐观估计。

$$
B_{\rm eff}=\min\left(B,\ R_{\rm req} S,\ \frac{DS}{L_0+S/B}\right).
$$

要让后两项均不小于 $B$，需要 $S\ge B/R_{\rm req}$ 且 $(D-1)S\ge BL_0$。在 $D>1$ 时，能达到带宽上限的最小整字节载荷为

$$
S_{\rm sat}=\left\lceil\max\left(\frac{B}{R_{\rm req}},\frac{B L_0}{D-1}\right)\right\rceil .
$$

默认 32 条在途请求时，CPU 提交直连与 GPU 发起的饱和点分别为 4751 B 与 3455 B。前者在 4 KB 时的提交上限是 49.152 GB/s，实际还受到窗口约束。代码用 GB/s、μs 和每微秒请求数，1 GB/s 在 1 μs 内传输 1000 B。

校验对每个工作点核对窗口守恒、请求率上界、可用数据带宽、单调性和饱和点。PCIe 基准是建模参数，Gen6 的 120 GB/s 已为 FLIT 等固定开销留出预算。没有用硬件代际推定实际 PCIe 事务效率。

## 专家派发

默认 sources 为 4，skew 为 4，E0 份额 62.5%，四个目的端分别接收 40、8、8、8 MB。skew 为 0 时均分，为 8 时 100% 发往 E0。页面放大时以各策略最早的 CE、Xoff 或 Retry 为基准，从该时刻向下取整至整微秒后往前 8 μs 开始，最早从零开始，逐拍复算 64 μs。无事件时从零开始。默认区间为 160 至 224 μs。命令行导出仍保留原有的 opening 字段，使用 dispatch(defaults, true, 160) 可复算页面放大窗口。

sources 取 2、4、8。skew 从 0 到 8，E0 的份额为 (8 + 3 × skew) / 32，其余各为 (8 − skew) / 32。以 64 KB 为块，所有可选配置的矩阵均为整数块。gap 是相邻源启动时间差，delay 是出队至源端处理 CNP 的额外时间，mark 是硬标记水位，buffer 是每个出口的最大占用，二者都用 KB。mode 从 0 到 3 依次为无控制、仅 PFC、仅 ECN 调速、PFC 与 ECN 调速。

- 每拍 81.92 ns。延迟向上取整为拍数。先处理到期反馈与重传，再处理入口暂停、每流额度和源调度。各源轮转目的队列，同拍的源仲裁起点循环变化。满队列丢弃新包，丢弃后 40 μs 重新具备发送资格，优先于同一流的新包。每个出口最后服务一个包。没有对未丢失的包做推测补发。
- 每个源到每个目的地有独立速率状态。令牌每拍按当前归一化速率补充，累计小于两包，发送消耗一个令牌。初始速率、目标和 α 均为 1，最小速率为 0.01。接收端每流至少间隔 8 μs 通知一次。反馈时保存旧速率并乘以 1 − α/2，再将 α 向 1 更新 1/16。连续无反馈每 50 μs 衰减到原来的 15/16。
- 反馈后每 55 μs 或 256 个发送包触发一次恢复，先到者重置计时与计数。前五次取当前和目标的均值，之后每次先将目标提高 0.025，上限为 1，再取均值。未模拟原 DCQCN 的随机标记、完整多阶段增长、固件定时器精度和多瓶颈公平性。端侧控制引起的同步振荡与参数相关。
- PFC 对源入口同优先级的所有流共同生效，按这些流仍在出口等待的总包数代替入口缓冲记账。Xoff/Xon 为 96/48 包，暂停与恢复都延迟 2 μs。模型只有一跳，未模拟死锁和看门狗。入口与出口不共享同一个阈值。
- opening 逐拍记录前 64 μs 的时间与服务后 E0 队深，最后一拍取到覆盖 64 μs 为止。series 每 64 拍及最后一拍采样。q 是服务后的 E0 队深，src 是源 0 的实际总发送速率，cap 是源 0 到 E0 的限速，out 是 E0 吞吐，input 是所有源的总注入。summary.peak 取所有出口逐拍服务前的最大值。反馈事件只计最后一个包交付前已处理的事件。
- 检查源端总发送量等于 16384 个有效包加全部重传，所有块完成，队列不越界，整轮完成不早于最忙出口或最晚源的串行化下界。当前实验不模拟 GPU 内核、真实交换芯片或完整 RC 协议。

## 双机测量路径

以下是复核步骤，尚未在 GPU 集群执行。两端记录 GPU、网卡、固件、驱动、CUDA、通信库和 linux-rdma/perftest 版本，核实端口与 GPU 的物理路径。使用相同版本与参数，在独占或获准的测试网络运行。先用 host 内存，再用已支持 CUDA 的 perftest 重复。将设备和对端地址替换为测试环境值。

~~~sh
nvidia-smi topo -m
lspci -tv
ibv_devinfo
ib_write_bw --version
# 服务端
ib_write_bw -d mlx5_0 -s 65536 -t 32 -D 10 --report_gbits --use_cuda=0
# 客户端，PEER 为服务端地址
ib_write_bw -d mlx5_0 -s 65536 -t 32 -D 10 --report_gbits --use_cuda=0 "$PEER"
~~~

host 内存基线在两端同时去掉 GPU 选项。若使用 DMA-BUF 路径，按本地构建选项同时指定 --use_cuda_dmabuf。带宽结果除以 8 得十进制 GB/s。显存测试仍可由 CPU 提交，不能据此推断 GPU 发起路径。更换消息大小、发送深度、QP 数及 GPU 位置时一次只改一项。另测 D2H 和 H2D、中转分块重叠与 CPU 占用。将 NVSHMEM 的 shmem_put_bw 固定为同一对 GPU 和相同总量，分别核实 IBRC、IBGDA 实际选中的传输后端，再扫描 CTA、QP 和消息大小。单向的 GPU 可读时刻需要显式接收端同步和时间戳，不能用发送完成或半个往返直接替代。

在多源条件下对齐 NIC 和交换机端口。记录计数器区间差值、单位和设备时钟，区分 CE 标记、CNP 收发、PFC 帧与暂停时长、重传字节及队列峰值。计时应保留每块的完成序列、每轮最大值和多轮分布。训练任务的跨轮 P99 需要独立采样，不能沿用本实验的块 P99。
