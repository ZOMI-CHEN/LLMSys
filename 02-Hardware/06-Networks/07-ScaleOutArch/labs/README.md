# 6.7 Scale-Out 网络架构实验

从仓库根目录进入 `02-Hardware/06-Networks/07-ScaleOutArch/labs/`，使用 Python 3.9+ 和 Node.js 18+，无需安装第三方包。

```sh
python3 check.py
node replay.js > results.csv
```

直接打开 [scale.html](scale.html) 或 [traffic.html](traffic.html) 可检查交互。保留相邻的 images 目录和仓库 assets/simulation.css。网页与命令行共用 model.js。CSV 按 study、parameters、metric、value、unit 分列。未扫描的参数保持 model.js 中 base 和 mix 的默认值。单向速率按十进制计，容量按 1024 进位。

- physical 是实验一的统一口径。t 从 0 到 6，依次为自动选层、Star、Leaf-Spine、三层 Fat-Tree、Mesh、Torus 和 Dragonfly。设备数、独立链路数、设备侧端口数、平均物理距离、直径、单向平衡割的边数与线速分别记为 devices、links、ports、avgLinks、diameter、cut、cutTb。portsPer 和 linksPer 除以端点数。feasible 为 0 表示不能构建，此时没有性能值。
- fabric 的 k、r、n 分别是 Radix、下行与上行比、NIC 数。自动选层不可行时返回容量上限。兼容旧数据的 avg 和 worst 统计交换机台数，较 physical 的物理链路跳数少 1。
- traffic 的 work 从 0 到 3 分别是梯度桶、专家派发、Dense 状态交接、DSA 状态交接。fab 从 0 到 2 分别是普通 Clos、Rail-Optimized、Rail-Only。inj、skew、rotate 为百分数，local 为每卡每方向剩余 GB/s，burst 为每对节点每批的请求数，len 为 token 数。unstable 表示网络阶段超过到达周期。
- training 的对照基准固定为 1,024 卡、45 GB/s，保留上一版的理想强扩展算例供复核。
- check.py 用独立端口计数、成对距离、图遍历和对称流量闭式解复核网页模型。参考架构数值来自正文文献 2、6、15 中的设备与布线表。另以 16 SU、1,040 台交换机和 27,648 条链路构图，固定一个网卡，广度优先遍历其余 9,215 个目的端。最短路按交换机序列去重，并行线只在端口校验中展开。校验限定为拓扑与容量模型，未测量真实设备。

核查任一工作点的原始矩阵、逐向链路字节数与容量可运行以下示例。

```sh
node -e "const {mix,simulate}=require('./model.js');console.log(JSON.stringify(simulate({...mix,work:1,skew:50}),null,2))"
```

## 复现 MoE 曲线与补充算例

在本目录运行以下命令。第一步由同一套解析模型生成四份可编辑图源，检查两个交点两侧的时间次序、强扩展基准和 P/D 稳态边界。第二步需要 Draw.io Desktop，macOS 可将 `drawio` 换为 `/Applications/draw.io.app/Contents/MacOS/draw.io`。

```sh
node figures.js
for name in moe-relay moe-skew strong-scaling pd-goodput
do
  drawio -x -f png -s 2 -b 14 "../images/$name.drawio"
done
```

两幅 MoE 图固定 16 卡、2∶1、45 GB/s，分别扫描剩余域内带宽和槽位 0 的定向比例。曲线额外采样 67.5 GB/s、1/9 和 1/3，命令行回放使用较粗的规则档位。补充的强扩展图用 1,024 卡、45 GB/s 的 2 s 步长定义理想线性扩展基准。Goodput 图仅连接稳定的整数批量，普通 Clos 从 4 起失稳，Rail-Optimized 从 8 起失稳。以上为容量模型估算。

## 实验一的构图与距离

端点数只取页面上的离散档位。图为局部示意，设备、端口、连线和曲线来自同一工作点。一条边表示一条全双工链路。距离以链路为单位，均匀抽取两个不同端点。交换机和路由器的端口数不含外接 NIC 端，近邻图则计入每条边两端的芯片口。rate、chipRate、groupRate 的默认单向值为 400、200、400 Gb/s，均为教学参数。割边数乘对应线速得到单向二分带宽。载荷效率只用于有效带宽估算。

~~~sh
node -e "const {physical}=require('./model.js');for(let t=0;t<7;t++) console.log(physical({t,n:16384,chipRate:400}))"
~~~

**Clos。** 每台 Leaf 预留 $u=\lfloor k/(1+r)\rfloor$ 条上行和 $d=ru$ 条下行。三层设计在每个已启用 Pod 配齐所有聚合上行，并预装全部 Core。固定 Leaf 的左右归属，二层的所有 Spine 面对相同邻居，所以可把它们都放在 Leaf 较多的一侧。三层中每个聚合位置连接一组独立 Core。组内各 Core 的邻居相同，取同侧最优解后，每台聚合交换机有 $k/2$ 条上行，至少与下行一样多，移到 Core 同侧不会增加割边。每个位置都可选 Leaf 较多的一侧。

若少数侧有 $m$ 台 Leaf、共接 $S$ 个端点，把端点精确平分的最少割边数为 $mu+|S-N/2|$。只需枚举 $m$ 及最后一个不满的 Leaf 在哪一侧。单层星形单独取 $N/2$。核验脚本用逐台 Leaf 分配端点的动态规划复查小规模超订阅配置。

**Mesh 和 Torus。** dim 为 2 或 3。把二的幂次尽量均分到各轴，十万端点固定为 400 × 250 或 50 × 50 × 40。各轴均为偶数，Torus 要求每维至少为 4，排除两方向重复连接同一邻居的退化配置。沿最长轴对半切开，Mesh 的二分宽度为 $N/q_{\max}$，Torus 为两倍。统计 ICI 数据边，不把用于重配边界的 OCS 当作逐跳分组设备。小规模检查显式连边并逐源广度优先搜索。

**Dragonfly。** group 为每组路由器数 $a$，每台有 $p=a/2$ 个端点口、$a-1$ 个组内口和最多 $h=a/2$ 个全局口。仅构造偶数个完整组 $g=N/(ap)$，每对组一条全局边，要求 $2\le g\le ah+1$。正文九组示意用于讲结构，实验统一取偶数组以便平分。每组从下一组起按循环顺序把远端组轮流分给路由器。任意路由器对最多相隔三条边。利用组号循环平移对称性，只需对第零组所有路由器分别计算一跳邻居、去重后的二跳邻居和余下的三跳目的，再按各路由器的端点数加权，补入两端接入线。检查脚本对可行的小网络另做全源搜索。

为什么可以用 $g^2/4$ 作为此处的最小平衡割？先取任意平分端点的方案。设一组中左侧端点比例为 $x$，左侧路由器为 $t$ 台，令 $y=t/a$。本组至少割断 $ap|x-y|$ 条端点边和 $t(a-t)$ 条组内边。现在以概率 $x$ 将整组放左边，同时保证恰有半数组在左边。这样的舍入可以把各组比例按顺序累加成区间，用同一个 $[0,1)$ 均匀随机偏移加整数的点落入哪些区间来选择组。

舍入消除了全部端点割边和组内割边。每组期望移动的路由器数为 $a[x(1-y)+(1-x)y]$，至多为 $2t(a-t)/a+a|x-y|$。每台至多影响 $h$ 条全局边，由 $h\le a/2$ 且 $h\le p$，期望新增全局割边不超过消除的两项。所有整组平分方案都恰好割断 $g^2/4$ 条全局边，所以任意原方案都不可能更小。这一结论依赖当前组内全互连、每对组一条全局边和等速端口约束。

## 实验二的物理路径

默认按 2∶1 和每端口 45 GB/s 有效载荷计算。矩阵只记原始需求，热力图按有向边把分流与转发分别累加。各接法的瓶颈列表取跨节点阶段最忙的一条边，若存在串行域内转发则另列该阶段最忙的发送或接收端。多条边并列时取第一条，矩阵及热力图保留所有边。下例复算 P/D 的轮转与跨池开销。

~~~sh
node -e "const {mix,simulate}=require('./model.js');for(const rotate of [0,100])for(const fab of [0,1,2]){const v=simulate({...mix,work:2,burst:2,rotate,fab});console.log({rotate,fab,path:v.example.path,viaSpine:v.upper/v.volume,ms:v.time*1000})}"
~~~
