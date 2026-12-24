# 6.4 Scale-Up 互联实验

下载 [离线实验包](scale-up.zip) 后先解压，用浏览器打开 lab.html 查看实验一，打开 fabric.html 查看实验二。两页无需联网或启动服务器。仓库内的两个入口为 lab.html?link 和 lab.html?fabric。

在本目录使用 Python 3.9 或更新版本和 Node.js 18 或更新版本。计算只用标准库，不分配模型权重。默认设置来自本书 V1.2，均为教学仿真。

```sh
python3 simulate.py --check
python3 check.py
node check.js
```

第一条命令重算参数、跨语言测试点和全部曲线，逐字节比对现有文件。去掉 --check 将重新生成 parameters.json、link-check.json、results.js。固定随机流使用 Python random.Random 和 sample，建议用 Python 3.9 复现归档。第二条检查容量、矩阵行列、节点流量守恒、切面、带宽、重叠范围及关键工作点。第三条将实验一浏览器核与 Python 的四组结果核对。修改假设时同步修改相应断言。

仓库内从 scripts/llmsys_common.py 读取 configs/ 下的 llmsys-50b、llmsys-500b-a40、llmsys-ngram、llmsys-video，用 scripts/estimate_video_workload.py 得到两组联合序列。脱离仓库时，请把 simulate.py 与 parameters.json 放在同一目录。该快照已经包含复算所需的派生量。仓库内执行 python3 package.py 重新打包，压缩包将公共样式一起带出。要在书页中使用，保持共享 assets/simulation.css 相对位置。从根目录构建并打开生成的 section.html。

```sh
python3 scripts/book.py render 02-Hardware/06-Networks/04-ScaleUpArch/section.qmd
```

- [实验一](lab.html?link) 由 link.js 计算。写入为满窗口起步，消息按 2 的幂取值，窗口、信用、服务带宽均按 payload 核算。固定开销不含线上串行化。读请求和响应头长度相同。接收队列的单步示例单独用 8 个槽，只演示预留、释放与信用返还。读槽和接收信用属于不同限制。
- [实验二](lab.html?fabric) 从 results.js 直接读 Python 的结果。cases 按模式和规模索引，flows 每行为源、目的、字节，第一阶段的 loads 对应 topology.edges 中的有向边。时间为 μs，带宽为十进制 GB/s，容量按 1024 进位。inj 固定端点上限并按最小度数分配边速率，edge 固定单边速率。Switch 只建一个交换节点，编号为 P。cut 是指定平衡切分的有向容量，cross 是首阶段穿过该切面的有效载荷率。全互联仅到 16 卡。Ring、Mesh 和 Torus 假定中间节点能转发，按序号递增的 BFS 选最短路径，未模拟重传、交换缓冲和自适应路由。
- TP 用逻辑单环两次归约，重复轮数计入启动。EP 按专家连续分组，批内 token 编号对规模取余确定来源。种子 6400 至 6499，每批在所有规模和拓扑上复用路由项。首批用于矩阵、时延分解和扩展效率，100 批用于均值和最近秩 Batch Completion P99（第 99 个顺序统计量，单位是同步批次，不代表请求级 P99）。DiT 使用全局 MHA，48 个 head 各 128 维，单个 K 或 V 的总宽度 hkv = 6144。每卡持有完整权重，只按序列切分，补齐到 P 的倍数，估计前 P−1 次 KV 传输与当前块的注意力计算重叠。TPOT 分量只计平均层乘 64。30 步估时只计 40 层 DiT 块乘 30。
- 图中的额外链路等待为最忙链路相对端口下界的超额时间，重叠优先抵消其他通信，剩余等待不超过暴露通信。所有曲线按离散倍增档位绘制。模型公式及排除项见正文。

## 实验二的拓扑假设

所有中间节点都有硬件转发能力。模型不含计算端点中转的缓存、显存读写、DMA 启动或额外同步，曲线不能直接用作 GPU P2P 或芯片间直连的实测值。Dense 固定使用 Rank 递增的逻辑单环 AllReduce，未搜索各物理拓扑的最优调度。

- Switch 是单级无阻塞的吞吐参考上界。128 个逻辑端口各以 256 GB/s 注入，共需 32.768 TB/s 单向输入。物理 Radix、SerDes、封装与功耗须另行核算。
- Leaf-Spine 每对相邻端点接一个四口 Leaf，各 Leaf 均连两颗 Spine。Leaf 编号从 P 开始，Spine 编号从 P + P/2 开始。图中 L、S 各自从 0 标号。跨 Leaf 同长路径按源 Rank 对 2 取余选择 Spine，Combine 重新选路。增量开销来自额外跳数和路径竞争，未模拟交换芯片内部排队。切面左侧含前半端点及其 Leaf，两颗 Spine 均在右侧。
