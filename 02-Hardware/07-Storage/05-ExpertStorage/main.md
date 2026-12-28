<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.5 模型权重 (DONE)

一条请求在第 12 层选中了 37 号专家。此刻，推理节点的存储网卡上可能没有一个字节的模型流量，计算网卡却在忙着收发数据。再往前看几分钟，恰好相反。这个节点刚加入服务时，还没有请求，网卡却已经收到了几百 GB 权重。

跟踪同一组参数 **L12 / E37**。预训练时多张卡共同更新它，后训练时 Trainer 把不同版本交给 Rollout。发布后，仓库保存可供加载的文件。冷启动时权重流向 GPU，在线服务时则轮到 token 的激活去找权重。

## 大模型权重组织与物理存储架构

推理集群刚发布 v42。R06 从共享存储装入第 12 层的 E37，R38 也要这版权重。第二次加载还需要读盘吗？

### v42 从共享存储到第二个副本

按 NVIDIA DGX SuperPOD B200 参考架构 [[1]](#ref-1) 的规划值，四个可扩展单元（SU）共 64 个机柜，每柜两台八卡 DGX，合计 1,024 张 GPU。[7.4 的双网示例](../04-TrainingStorage/section.qmd#fig-train-flow)每柜放四台，机架编号只在各自算例内有效。在 @fig-w-map 中，先沿橙线找到 v42 的第一个接收者，再沿蓝线和绿线看它怎样把分片交给其他 GPU。

![1,024 卡集群中的一次权重分发。橙线从共享存储读出 v42，蓝线把它送到另一台 DGX，绿色标出同机第二份副本。设备取自 NVIDIA 与 Supermicro，连接为部署示例 [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)](images/fabric-map.png){#fig-w-map .lightbox}

把 [7.3 的三条通路](../03-DistributedIO/section.qmd#fig-io-fabrics)放回这次分发，沿颜色数一数整份 v42 传了几次。

- **橙线读盘（Storage Fabric）**　分片经 D1、S1、L1 和 BlueField-3 进入 R06。每增加一个直接读盘的副本，存储出口就要再送一份。
- **蓝线跨机（Scale-Out Compute Fabric）**　沿第 0 条 rail，R06 的源 GPU 经 SU 1 的 C1.0、脊交换机 P5 和 SU 3 的 C3.0 把分片送到 R38。其余分片可以经另外七条 rail 并行发送。
- **绿线机内复制（Scale-Up Fabric）**　R38 前四张卡把 W0 至 W3 经 NVLink 和 NVSwitch 复制给后四张卡。整机只接收一份跨机权重，就有了两组可执行副本。

以 LLMSys-500B-A40 为例，**501.38 GB 是一份 FP8 主干的净载荷**，含融合投影。另行部署的 80B 查找表若用 BF16，还需 160 GB。[7.2](../02-EmergingMemory/section.qmd) 的 290.692 GB 则把主干和表都按理想 FP4 计。两种估算都未计入量化尺度、填充、索引和额外副本。

图中 32 台计算网叶交换机和 16 台脊交换机采用参考架构规划值。存储网扇出、端口和作业分区为教学假设，跨池复制以双方网络可达并允许互访为前提。

:::::: {.callout-note collapse="true" title="规划值和实装值　四个 SU 一定有 1,024 张卡吗？"}

对照 @fig-w-pod (a)、(b)，每个 SU 按 16 柜、32 台 DGX 规划。@fig-w-pod (c) 接共享存储，@fig-w-pod (d) 把同一条 rail 的计算接口接到同一台叶交换机。

![从机柜到交换网络。(a) 单个 SU，(b) 网络和管理机柜，(c) 存储网，(d) 计算网。NVIDIA DGX SuperPOD B200 参考架构图 2、3、6、5 [[1]](#ref-1) [[2]](#ref-2)](images/pod.png){#fig-w-pod .lightbox}

这里有一个会影响作业分组的细节。网络文档 [[2]](#ref-2) 表 4 的四 SU 接线例给统一网络管理系统（UFM）腾出端口，少接一台 DGX，实际只有 127 台、1,016 张 GPU。按 1,024 卡排好并行组后直接提交到这套设备上，最后一组会少八张卡。下文的规模实验使用整节点规划值。

::::::

### 从服务器后面板到 GPU 封装

根据 DGX B200 用户手册 [[4]](#ref-4)，从 @fig-w-trays (a) 中央的四个双端口 OSFP 向机箱内看，@fig-w-trays (b) 把它们接到八个 ConnectX-7 计算接口，每个最高 400 Gb/s。两侧另有两张双端口 BlueField-3 DPU，各提供一个存储端口，另一个端口服务带内管理。后面板下方还有单独的带外管理口。看到一根 400 Gb/s 的线，还要查它接的是哪套交换网络。

[]{#fig-w-pcie}

![DGX B200 节点放大。(a) 后面板，(b) 网络模块，(c) 主板托盘，(d) GPU 托盘，(e) 端口映射，(f) PCIe 与 NVSwitch 连接。NVIDIA [[2]](#ref-2) [[4]](#ref-4)](images/b200-node.png){#fig-w-trays .lightbox}

从 @fig-w-trays (c) 中的 DPU 收到的文件块，可以暂存在双路 CPU 旁的 DDR，再由 GPU 复制引擎送到 @fig-w-trays (d) 中某张 B200 的 HBM。机内还有八块 3.84 TB 的 NVMe 数据缓存盘，和系统启动盘分开。把某一版的本地分片留在这里，下次重启能够省掉远端读取。若新作业改变了本机负责的层，缓存盘上可能只有一部分分片可用。

对照 @fig-w-trays (e) 的接口编号与 @fig-w-trays (f) 的 PCIe 分支。橙色 ConnectX 邻近绿色 GPU，蓝色 BlueField-3 在另一条分支。若接收网卡能直写目标卡，传输到此结束。若先写邻近 GPU 再经下方的 NVSwitch 转发，就要多计一次机内复制。

最后把一张 GPU 放大。@fig-w-h200 (a) 中计算裸片上下排列着 HBM，@fig-w-h200 (b) 给出同类封装放到 SXM 模组上的样子。DGX B200 用户手册所列八卡总显存为 1,440 GB，平均每卡 180 GB。@fig-w-h200 (c) 的高带宽闪存（High Bandwidth Flash，HBF）仍是另一种封装方案，不能把它的容量加到这台机器上。

![芯片与存储介质。(a) B200 封装展示图，HardwareZone [[5]](#ref-5)，(b) NVIDIA H200 SXM 模组 [[6]](#ref-6)，(c) Sandisk HBF 堆栈方案 [[7]](#ref-7)](images/packages.png){#fig-w-h200 .lightbox}

从封装到进程还有一步。八张 GPU 的容量之和只给出了上限。每个进程能否分配成功，取决于它的分片、额外副本和临时工作区能否同时装进所在卡的 HBM。

### 从权重矩阵确定放置粒度

如 @fig-w-dense 所示，注意力模块 [[8]](#ref-8) 的输入分成三路，分别乘以 $W_Q$、$W_K$ 和 $W_V$，多个 head 的结果合并后再乘 $W_O$。这四个矩阵是训练得到的权重。同一张图中，缓存的 Key、Value 来自当前请求，它们随着序列增长。即使两个请求复用同一份 $W_K$，各自生成的 Key 也要分开保存。

![多头注意力中的投影矩阵与稠密 FFN 的两次线性变换。Huijeong Kim [[8]](#ref-8)](images/dense.jpg){#fig-w-dense .lightbox width=83%}

沿图中的 FFN 继续向下看，输入先扩维，经过非线性变换，再投影回隐藏维度。设本轮同时处理 $T$ 个位置，输入矩阵 $X$ 的形状为 $T\times d$。对一个 $d\times f$ 的上投影矩阵 $W$，$Y=XW$ 要做 $Tdf$ 次乘加。若内核能让这 $T$ 行输入共享一次权重读取，每个权重元素就在这次运算中用到 $T$ 次。这也是大批量 Prefill 与小批量 Decode 对权重带宽敏感程度不同的原因。

全书的稠密模型 LLMSys-50B 采用门控 FFN，有两个上行矩阵和一个下行矩阵。它的 $d=6144$，$f=30720$，一层 FFN 有 566,231,040 个参数。64 层合计 36.239B。每个 token 都经过这 64 组矩阵。同一个模型中的输入 Embedding 则按 token ID 取行，整张表要保存，每次只读取其中很少的一部分。

把 FFN 换成混合专家（Mixture of Experts，MoE）后，如 @fig-w-moe 所示，路由器（Router）只控制粉色区域的路由专家。黄色的共享专家接收每个 token，输出在加号处与路由分支汇合。图中用 16 个路由专家示意这种结构 [[9]](#ref-9)，专家数与每次选择的数量可以独立设计。

![共享专家与路由专家在同一个 FFN 位置汇合。ByteByteGo [[9]](#ref-9)](images/moe.jpg){#fig-w-moe .lightbox width=78%}

[0.5 参考大模型](../../../00-Overview/05-Models/section.qmd) 中的 LLMSys-500B-A40 有 48 层，每层含 1 个共享专家和 256 个路由专家。每个 token 选择其中 16 个路由专家。E37 的门控、上投影和下投影三块矩阵共有 $3\times6144\times2176=40{,}108{,}032$ 个参数。三块一起按 BF16 保存占 80.22 MB，按 FP8 保存占 40.11 MB。下文 MB、GB 和 GB/s 均按十进制计算，低精度净载荷先略去量化元数据。

全模型 12,288 个路由专家合计约 492.85B 参数，加上共享专家、注意力、投影等约 8.54B，主干达到 501.38B。单个 token 按每层 16 个路由专家计，名义激活量只有 39.34B。部署时如果只按后一个数申请容量，其他 token 选到的专家就无处安放。另有 80B 参数的 N-gram 表，每次按 token ID 取几行。表的投影已经计入主干，查找表本身另计。

取第 12 层 E37 的上投影为例。Hugging Face 的分片 Safetensors 索引 [[10]](#ref-10) 用 `weight_map` 把参数名映射到文件。如果 256 个专家按编号连续打包，按专家并行（Expert Parallelism，EP）把它们顺序分给八张卡，每卡连续读 32 个专家即可。若用张量并行（Tensor Parallelism，TP）把中间维切成四份，上投影每行只取 544 列，下投影则取连续的 544 行。同样是 TP4，前者往往需要重排，后者可以整块读取。

低比特权重还要带上量化元数据。INT4 每 128 个元素配一个 BF16 缩放因子（scale），每 64 Byte 多出 2 Byte，增加 3.125%。第一片的 544 列覆盖四个完整组和第五组的前 32 个元素，接手这一组的两张卡都要能找到对应的 scale。**文件索引只解决去哪里读，分片边界和量化布局决定读来的数据能否直接计算。**

## 大规模预训练权重存储

第一份 E37 从哪里来？从零训练时，集群可以直接在负责该参数的设备上生成初值。故障重启时，设备得找回上一次提交的数值。两条路径在第一次前向计算开始前汇合，此后大多数训练步都只访问计算节点中已有的权重。

### 分布式初始化与检查点恢复

在 @fig-w-train 中，四个 SU 都分给预训练作业。看 R06 与 R38 的第一台 DGX，它们各有八张卡，合成一个 16 进程的分片组。底部 s0 至 s15 是同一份 E37 的十六个分片，按进程在组内的编号（rank）放置。这里特意把一个专家分到两个 SU，用来追踪跨脊交换机的字节。稍后将为整个模型另排一套千卡布局。

![预训练时的两条路径。恢复和保存分别沿橙线向下、向上，训练步内的跨机聚合走蓝线。下方展开 R06、R38 的本地分片 [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)](images/train-path.png){#fig-w-train .lightbox}

从零训练时，图上方的橙线可以保持空闲。用 PyTorch FSDP2 [[11]](#ref-11) 可以先在 meta 设备上构造只有形状和类型的模型，划定分片后再在本卡分配存储并初始化。这样就避免了先在 rank 0 的 host 内存中生成完整模型，再拆给其他 15 个进程。

分布式初始化也有一致性约束。复制同一块参数的两个数据并行组应拿到同一初值，负责矩阵不同区间的进程则要得到各自对应的随机数。一个可复现的办法是用全局参数名和种子确定随机数流，再按全局元素偏移定位。初始化器所需的输入、输出维度也要按逻辑矩阵计算，否则仅仅改变切分度就会改变初始化分布。

恢复时则沿两条橙线并行读。R06 通过 D1、S1、L1 取回 s0 至 s7，R38 通过 D3、S3、L5 取回 s8 至 s15。若先在每台 DGX 内收集八份，再让两台机器交换各自的一半，蓝色路径只需双向各传约 40.11 MB 的 BF16 权重。接收端再经 NVSwitch 分发远端的一半。若从 v42 恢复，在下一次保存点沿橙线反向写出更新后的 v43，每台机器又各写 40.11 MB。

如果恢复后分片布局改变，就按已提交版本的清单重新确定每个读区间。例如旧训练组把 E37 上投影按列切成四块，新组改为两块。新 rank 0 需要第 0 至 1087 列，旧分片 0、1 各贡献 544 列。新 rank 1 只要另两块。PyTorch Distributed Checkpoint（DCP）[[12]](#ref-12) 支持在加载时重新分片，目标张量及其布局必须提前准备好。

如果两个新进程各自读完整矩阵再丢掉一半，文件接口读出的有效载荷已经翻倍。即使只请求所需区间，源文件按行交错、按大块压缩或底层按页读取，也可能让磁盘多读。工程上应分别记录文件系统实际读取量、流经存储网的字节数和进入最终分片的字节数。多组数据并行副本恢复同一层时，还可以指定一组读取相同区间，再经计算网广播。收益取决于空闲的是哪张网。

### 驻留分片如何参与每一次计算

先分清哪几张卡共同算一个矩阵。Megatron-LM [[13]](#ref-13) 的 @fig-w-mega 将一个 Transformer 层中的矩阵切给两个张量并行进程，又把相邻层交给不同流水线阶段。沿水平方向跨越阶段边界的是中间激活。第 12 层一旦分给某个阶段，下一阶段不会为处理它的输出而再加载一套 E37。

![层内张量并行和层间流水线并行。Narayanan 等，Megatron-LM 图 2 [[13]](#ref-13)](images/megatron.png){#fig-w-mega .lightbox}

把频繁交换数据的张量并行组放在同一台 DGX 内，可以让对应集合通信留在 NVLink 域。跨机的阶段边界再尽量匹配计算网卡的 rail。若一个 PP 阶段内还有多个数据并行副本，就要进一步决定每个副本是否长期保存完整的本地 TP 分片。

全分片数据并行（Fully Sharded Data Parallel，FSDP）[[14]](#ref-14) 和 ZeRO-3 [[15]](#ref-15) 可以把参数沿数据并行维度继续切开。@fig-w-fsdp 中，一个 FSDP 单元要执行时，各卡用 All-gather 凑齐该单元的参数。在 TP 与 FSDP 组合下，这里的“齐”只到当前 TP 进程所需的范围。GPU 从本机 HBM 读出这部分矩阵，计算完成后可以释放临时聚合区。

![前向与反向计算前的参数收集、释放和重新收集。Zhao 等，PyTorch FSDP 图 1，CC BY-NC-ND 4.0 [[14]](#ref-14)](images/fsdp.png){#fig-w-fsdp .lightbox width=82%}

把 LLMSys-500B-A40 的整个主干放回 1,024 张卡上，哪些机器需要第 12 层的 E37？从 @fig-w-layout 顶行看，四个流水线并行（Pipeline Parallelism，PP）阶段各占一个 SU，依次承担第 1 至 12、13 至 24、25 至 36、37 至 48 层。输入 Embedding 和第 2 层入口处的 N-gram 融合投影放在首段，输出头放在末段。80B 查找表另放在 host DDR。这样，只有 SU 1 的 32 台 DGX 要保存第 12 层的专家。

![千卡训练的放置示例。从四个流水线阶段放大到 SU 1 的四个副本组，再看 R06 第一台 DGX 的八张卡。分组为本文设计 [[1]](#ref-1) [[13]](#ref-13) [[14]](#ref-14)](images/train-placement.png){#fig-w-layout .lightbox}

先看最下面一行。每台 DGX 内，注意力和共享专家的大矩阵用 TP8。到了路由专家，把八张卡分成四对，每对负责 64 个专家，按专家编号除以 4 的余数选卡对。E37 落在编号为 1 的卡对，由 GPU 2 和 GPU 3 各算一半，分别记作 T0、T1。因而节点内的专家布局是 EP4、专家 TP2。切换布局时还需要在节点内重排激活。

再看中间一行。同一阶段的 32 台机器提供 32 个数据并行（DP）位置。每四柜八台组成一个 FSDP 组，组内分片，组间复制。R01 至 R04、R05 至 R08、R09 至 R12、R13 至 R16 各自合起来都有完整的 E37。更新时还要在四组间同步对应分片的梯度。按柜号、柜内机器号依次计数，R06 的第一台机器在第二组中持有 s2。

这时 E37 的 80.22 MB BF16 权重先按 TP 分成两份，每份 40.11 MB，再各切成八片。R06 的 GPU 2 常驻其中 5.01 MB，只与 R05 至 R08 八台机器上的 GPU 2 收集 T0。GPU 3 在另一组收集 T1。环形 All-gather 时每卡接收缺少的七片，也发送七片，各约 35.09 MB。统计跨机流量时只累加发送量。**分片组划在哪里，决定了哪些网卡会在这一层计算前同时忙起来。**

让 FSDP2 [[11]](#ref-11) 在前向结束后立即重新分片，可以降低峰值显存，反向用到权重时就要再聚合一次。保留到反向则以显存换通信。还可以让第 11 层的计算与第 12 层的聚合并行。预取过早，会同时占着当前单元、下一单元的完整缓冲区和原有分片。调大预取深度前，先看时间线上计算流究竟等了多久，再看显存峰值是否还有余量。

在 TorchAO 与 FSDP2 支持的配置 [[16]](#ref-16) 下，可以在发送前把适用的线性层权重转为 FP8，并让接收端取得匹配的 scale。上述每卡 35.09 MB 的 BF16 净接收量可降到约 17.55 MB。求缩放因子、格式转换及对齐都有成本。仅启用 FP8 矩阵乘并不能证明网络已经在传 FP8，更不能据此推断持久化检查点的精度。

### 更新、持久化与故障边界

反向传播结束后，持有本地分片的进程应用更新。下一步聚合就能取到新值。普通数据并行可能只同步梯度，参数在各副本本地更新。全分片方案则可能在下一次使用前重新聚合参数。这些动作都发生在计算资源内。[7.4 训练数据](../04-TrainingStorage/section.qmd) 中的训练样本可以每一步持续从远端流入，**稳态训练通常无需每一步从存储池重读模型权重**。

保存时沿用 [7.4 的检查点提交规则](../04-TrainingStorage/section.qmd#fig-train-racks)。恢复 E37 时要从同一已提交版本读齐三块矩阵，按新并行组需要的全局区间切分。单个写入完成事件只能证明相应分片的进展。

这给训练监控提供了一个直接的检查办法。把保存区间与普通 step 分开，按参数名对齐文件读取、DPU 收发和 All-gather 事件。若每一步都能看到接近一份模型大小的存储读取，应检查是否主动配置了参数卸载，或进程正在反复重建模型。若只有计算网出现周期性峰值，先查分片组与重新聚合时机。

## 后训练与权重同步

现在把 v42 到 v43 的这次更新放到后训练中看。训练进程（Trainer）已生成 v43，负责生成样本的 Rollout 仍在用 v42 处理一批请求。现在集群里同时存在两个都合法的 E37。哪一个能覆盖，哪一个能借给新节点，还取决于哪些进程正在读它。

### 两个资源池怎样交换一版权重

Trainer 和 Rollout 若分时使用同一批 GPU，训练结束可以就地转换权重布局，再切换执行引擎。两边若各有一组服务器，Rollout 就需要得到可在本地执行的新参数。@fig-w-refit 的 A 路径通过共享存储交换版本，B 路径通过计算网络直接传送。两种路径可以同时存在，例如平时走 B，远端资源池失联后从 A 恢复。

![SU 1、2 运行 Trainer，SU 3、4 运行 Rollout。A 在 D2 所接的共享存储交接，B 经计算网 P5 直接传送 v43。底部展示 TP4 到 TP2 的切片对应关系 [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)](images/refit-path.png){#fig-w-refit .lightbox}

图中只跟踪第 12 层 E37 的一块上投影。$6144\times2176$ 个 FP8 元素合计 13.37 MB。若只有一个接收组，A1 写入和 A2 读出各传 13.37 MB，B 只在跨机网上传一次 13.37 MB。下面把统计范围扩大到整个主干。

**沿 A 走一遍。** R06 上的 Trainer 将 v43 分片从 HBM 暂存到 host DDR，经 DPU、L1、S1、D2 写入共享文件系统。清单提交后，R38 上的 Rollout 从 D2 经 S3、L5 读回，再经本机 DPU 和 PCIe 进入 HBM。两边不必同时在线。若发布物为一份 501.38 GB 的 FP8 主干，写一次、四个组各独立读一次，共有约 2,506.92 GB 有效载荷经过存储网。这里只统计权重，服务器内部冗余写入另计。

**沿 B 再走一遍。** 当两池的计算网可达且支持 GPUDirect RDMA 时，Trainer 注册可供读取的 GPU 缓冲区，Rollout 根据分片目录找到源地址。沿蓝线跟踪其中一块数据，它从源 HBM 经 PCIe 和 ConnectX-7 离开 R06，经过 C1.0、P5、C3.0，从 R38 的 ConnectX-7 写入目标 HBM。接收方发起读请求，权重仍从 Trainer 流向 Rollout。若有四份独立目标，接收端合计仍要写入约 2,005.54 GB。可让已经拿到 v43 的 Rollout 参与转发，降低 Trainer 的出口压力。

计算网直接传送要求源缓冲区在对端读完前一直有效。若 Trainer 急着在原地址开始下一次更新，可以先把新版本冻结在另一个缓冲区，或复制到 host DDR 后再发布。前者消耗显存，后者增加 PCIe 流量。如果可用端口同时承载训练通信，还需限制同步并发，检查对训练步长的影响。无论选择哪条路，Rollout 返回的生成样本应携带实际使用的版本号，不能根据返回时间猜测。

### 重新分片时哪些字节可以直接复用

以 E37 的上投影为例，四个 Trainer 进程各有 544 列。Rollout 改用 TP2，目标 rank 0 需要源 0 和 1，目标 rank 1 需要源 2 和 3。若源和目标都是连续行优先矩阵，直接把两块完整缓冲区首尾相接会得到错误顺序。正确做法是每行先放前 544 列，再放后 544 列。下投影沿行切分，在步长和格式一致时才可整块拼接。

下面的代码把列数缩小，复现一行跨两个源分片的情况。真实传输可以先把多行合成一块，再由接收 GPU 进行布局转换，避免为每行提交一个小请求。

```python
rows = [[10 * r + c for c in range(8)] for r in range(3)]
trainer = [[row[i:i+2] for row in rows] for i in range(0, 8, 2)]
rollout = [
    [a + b for a, b in zip(trainer[i], trainer[i+1])]
    for i in (0, 2)
]
assert rollout[0][1] == [10, 11, 12, 13]
assert [a + b for a, b in zip(*rollout)] == rows
```

同一节点内的源分片可以先经 NVSwitch 拼好，由相邻计算网卡发出。另一个选择是多张源卡直接把各自的片段送到目标端，由目标卡重排。前者会增加源端 Scale-Up 流量，后者需要接收端保留片段目录和临时空间。若要从 BF16 转成 FP8，在源端做可减少跨机字节，但量化分组必须和目标内核一致。分组跨越两个源 rank 时，先求共同的缩放因子可能又引入一次通信。

### TensorHub 如何让已有副本成为数据源

即使已经选定 B，仍有一个问题。Trainer 每发布一次，是否要再复制一整版到专用的权重服务？TensorHub [[17]](#ref-17) 的做法见 @fig-w-hub。橙色箭头将引用送到 Reference Server，绿色箭头直接连接两个工作进程的内存。目录知道某版本的哪些分片仍然可读，新增的 Rollout 可以从已有副本取得载荷。

![发布引用与读取实际权重走不同通路。Ye 等，TensorHub 图 2，CC BY 4.0 [[17]](#ref-17)](images/tensorhub.png){#fig-w-hub .lightbox width=85%}

源进程先注册张量并发布版本，接收进程取得引用后把数据复制进自己的缓冲区。复制结束，接收方也可以成为下一次复制的源。这里省去的是专门为中转服务长期保存的一整份副本。接收端还要为计算保存自己的参数，分片转换也仍需由系统安排。TensorHub 的训练示例在发布之前准备好推理所需的格式。

**什么时候可以覆盖 v42？** 源进程先撤销发布，阻止发出新的引用，再等在途传输结束。若这是需要保留的版本的最后一份可用副本，TensorHub 的保留协议可要求先卸载一份再释放。这样的保留机制能应付部分工作进程退出，整个资源池失效后的恢复仍需要持久化检查点。

目的端也有一道边界。假设 TP2 的第一个进程已经收齐 v43，另一个还缺下投影，组内就不能开始用 v43 对新请求做前向。可等正在执行的批次退出后原地更新，也可以先装入备用区，校验全部分片后统一切换版本。若传输失败，前者要暂停接单并重新装载，后者可继续用 v42，但要留足两版重叠的空间。考察同步时延，应从版本可读计到最后一个目标 rank 可以安全执行。

## 大规模推理权重与专家存储

上线时的问题是怎样让一组空闲 GPU 尽快拥有完整的可执行副本。上线后，问题变成了怎样把每个 token 送到持有相应权重的 GPU。两段时间使用同一批设备，流量相差几个数量级。

### 集群权重加载与弹性分发

**怎样把一次训练更新交给推理集群？** 以 v43 为例。[训练检查点的全局清单](../04-TrainingStorage/section.qmd#fig-train-byte-shards)记录了参数和优化器分片。导出程序按张量名和全局坐标取出这一版用于推理的权重，保留训练原件供续训。优化器矩、随机数状态和样本游标不随推理副本分发。若要从 BF16 转为 FP8，还须按目标格式生成并保存量化尺度，核对张量布局和推理结果。

以分片 Safetensors [[10]](#ref-10) 为例，仓库索引把 E37 的参数名映射到文件，文件头再给出类型、形状和数据区间。模型配置、分词器、量化信息和另行部署的查找表都要绑定到同一份发布清单。导出端可以逐张量读齐所需范围、逐文件写出，无需让一台服务器同时容纳整份训练状态。校验通过后才把 v43 交给部署端。

**仓库里的一份文件能装到几张卡？** 若 E37 由一张卡执行，就把完整专家送到那张卡。换成 TP4，加载器按前面的矩阵切法为四张卡分别取列或取行。再把服务从一组 TP4 扩到两组，第二组可以复制第一组已经排好的分片。文件数、每组的卡数和服务副本数由三个不同的决定产生。

沿 @fig-w-deploy 的橙线，R06 先从存储池读到一份 v43。第一轮沿蓝色实线经过 P5，把副本交给 R38。第二轮看蓝色虚线，R06 经 P2 送到 R22，同时 R38 经 P11 送到 R54。经过两轮，四个 SU 各有了一台可以继续转发的服务器。此后每个 SU 可以在自己的 32 台服务器间继续分发，不必每次都穿过脊交换机。

![冷启动的前两轮分发。蓝色实线为第一轮，蓝色虚线为第二轮。待跨机传输完成后，每个节点再经 NVSwitch 复制第二组 TP4 权重 [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)](images/deploy-path.png){#fig-w-deploy .lightbox}

如果 R38 已经缓存同一版本和布局，可以跳过跨机读取。若没有可用的种子节点，也没有本地缓存，就要从共享存储装载。下面分别看这几条路径占用的设备。

**经 host DDR 中转。** 对本地 NVMe SSD，存储控制器先把一个数据块写入 host 内存，GPU 的复制引擎再把它送到 HBM。远端文件还要先通过存储网络送达。若加载器按张量逐个分配、读取、复制，第二段在等第一段，读下一个张量时 GPU 复制引擎又闲下来。

ServerlessLLM [[18]](#ref-18) 把这条路径拆成两件可同时推进的事。沿 @fig-w-server 中的 Tensor index file 找到目标 GPU、偏移和长度，加载进程就可以向预分配的目标区域写数据。推理进程初始化模型结构，拿到基地址后再加偏移，建立参数与显存的对应关系。图底部的分块搬运可以在这之前开始。

![面向加载的检查点布局、地址绑定与分块搬运。ServerlessLLM 图 2 [[18]](#ref-18)](images/serverlessllm.png){#fig-w-server .lightbox width=79%}

有了大块连续的源数据，运行时还要保证缓冲区能周转。如 @fig-w-queues 所示，加载调度器 [[19]](#ref-19) 分别为 NIC、SSD 和 GPU 排队。蓝色分块正在从固定页内存（pinned memory）送到一张卡时，另一组 I/O 线程可以把后续分块读进空闲区域。只有接收方确认复制完成，前一块缓冲区才能重新交给读取线程。

![分级队列与固定页内存池中的并发加载。Chivier [[19]](#ref-19)](images/loader.jpg){#fig-w-queues .lightbox width=66%}

图中的 Direct I/O 与直接送达 GPU 是两个不同的条件。绕过文件系统页缓存后，数据仍然可以写进应用准备的 host 缓冲区。若加载过程还要在 CPU 上解压、校验或重新打包，这个中转位置正好可以用于处理数据。图中的各项加速比依赖该实现及测量基线，不能逐项相乘来预测另一台服务器的冷启动时间。

本地缓存命中应逐块判定。一个节点上次只运行流水线的后半段，即使磁盘目录名与目标模型完全相同，也不能供应前半段。可以用版本、参数名、全局切片、格式和校验值检索，命中块直接排入本机复制队列，缺失块才向外请求。这样即使没有任何单台服务器保存整套文件，也能从多台机器凑出完整副本。

[]{#fig-w-gds}[]{#fig-w-remote}

**哪些分片可以直接装进 HBM？** 沿 [7.3 的 GDS 路径](../03-DistributedIO/section.qmd#fig-io-gds)，本地 NVMe 或远端 NIC 可在受支持的条件下直接写入目标显存 [[20]](#ref-20)。若 E37 已按目标精度和切片连续打包，整个分片可以直接落位。若文件按训练组切分，还要为拼接、转置或量化留出临时空间。比较加载时间时，应一直计到 GPU 能使用该分片为止。

[host 中转对照图](images/gds.jpg) [[21]](#ref-21) · [本地与远端直通图](images/gds-remote.png) [[22]](#ref-22)

**经计算网络分发副本。** 假设同时启动 $R$ 份相同模型，每份权重 $V$ Byte。各副本独立读取时，共享后端最多要发出 $RV$ Byte。若同一数据块只从后端读取一次，再由已拿到该块的节点转发，后端读取量可降到 $V$，其他副本仍要接收合计 $(R-1)V$ Byte。先收到不同分块的节点可以同时转发，不必让一台服务器先收齐整份模型。

AITurbo [[23]](#ref-23) 在分组读取时识别重复块，用节点的 host DRAM 暂存，再安排跨节点传送。@fig-w-fabric (a) 中 S-NIC 连接存储网络，C-NIC 连接计算网络。@fig-w-fabric (b) 中按节点接入的存储带宽由多个 XPU 共享，计算网络则按 XPU 提供通路。@fig-w-fabric (c) 给出作者所研究环境下的存储带宽成本。将重复传输移到计算网络能减少后端压力，同时也会占用推理的通信资源。

![(a) 计算节点、(b) 两套网络及 (c) 存储带宽成本。AITurbo 图 1 [[23]](#ref-23)](images/aiturbo-fabrics.png){#fig-w-fabric .lightbox width=80%}

@fig-w-broadcast 要分别读黑线和红线。黑线对应 AITurbo 首次从存储读取，红线对应 host DRAM 中已有一份检查点。论文中 Qwen 72B 的一份检查点为 135 GB，每份至少占 8 个 XPU。后端只提供 1 GB/s 时，8 个 XPU 首次读取约需 173 s。扩大到 64 个 XPU 后，可以把第一份分发给其他实例。若在开始计时前已有缓存，论文报告的部署时间为 2.25 s。这两个数字的设备数和初始状态都不同。

![不同存储带宽、XPU 数与缓存状态下的检查点加载时间。AITurbo 图 17 [[23]](#ref-23)](images/aiturbo-load.png){#fig-w-broadcast .lightbox width=100%}

另一个可用的数据源是正在提供推理服务的实例。BlitzScale [[24]](#ref-24) 维护全局参数目录。@fig-w-blitz 中的模型既有 GPU 上的在线副本，也有其他服务器 CPU 内存中的缓存。调度器接到扩容请求后，先找出哪些位置能提供分片，再安排传输与执行。选择离目标最近的源还不够，若该网卡正在承担延迟敏感的在线通信，扩容可能拖慢已有请求。

![全局参数池、模型来源、本地缓存和在线扩容调度。Zhang 等，BlitzScale 图 6 [[24]](#ref-24)](images/blitzscale.png){#fig-w-blitz .lightbox width=83%}

BlitzScale 还考察了模型尚未完全载入时如何让新旧实例协同执行。这要求运行时知道哪些层已经就绪、其余层仍由谁执行。因而“首个请求开始执行”“所有权重到达”和“整个副本可以独立接流量”是三个不同的时刻。

NVIDIA ModelExpress [[25]](#ref-25) 把端点间的动作展开成 @fig-w-mx。先由源副本注册内存并公布元数据，新副本获得对应信息后，在自己的设备上准备目标地址。顺着绿色箭头看，NIXL 发起的读取把权重从已有 GPU 送到新 GPU，模型目录服务没有转发这份载荷。该箭头对应前面集群图的蓝线。若两台机器之间没有受支持的 RDMA 通路，就要另选缓存或存储源。

![ModelExpress 中源副本、元数据服务与新副本的调用顺序。NVIDIA 技术文章图 2 [[25]](#ref-25)](images/modelexpress.png){#fig-w-mx .lightbox}

把 TensorHub [[17]](#ref-17)、BlitzScale [[24]](#ref-24) 和 ModelExpress [[25]](#ref-25) 放回 R06 与 R38 这两个端点，可以看出一条共同的设计原则。**权重目录集中管理元数据，实际参数分布在各节点，由数据源直接送往目标。** 目录在逻辑上提供统一视图，服务本身可以分布式部署。

例如 R38 请求 v43 的 E37 上投影，目录先按版本、全局切片和格式找出仍可借用的源。若 R06 有匹配的 TP 分片且网卡空闲，就从它的 HBM 读。若源已退役，就换一个副本或回到已提交的文件。前者占计算网，后者占存储网，目录只需返回定位信息。接收端完成重排与校验、通知源端释放引用后，才可安全地复用这块源缓冲区。

### 拓扑感知的万卡权重分发

把规模从四个 SU 扩到 64 个 SU，计算网多了一层核心交换机。@fig-w-core 的 SU 一行中，每个机柜图标代表一个 SU，即 16 柜、32 台服务器。按参考架构表 3 [[1]](#ref-1)，计算网共有 512 台叶交换机、512 台脊交换机和 256 台核心交换机。为了跟踪副本，图中把每八个 SU 划为一个域，每域 256 台机器，假定域内流量可在本域脊交换层折返。

![16,384 卡的计算网络。蓝色实线送第一份权重进入 G8，蓝色虚线在 G8 内继续转发。K、P、L 分别按每组 32、64、32 台交换机合并显示，八域分组是仿真假设 [[1]](#ref-1) [[2]](#ref-2)](images/core-path.png){#fig-w-core .lightbox}

沿蓝色实线上行，从 SU 01 的 L1、P1 到核心组 K4，再沿 P8、L15 下行到 SU 57。SU 57 得到副本后，可以沿蓝色虚线经 L15、P8、L16 送到 SU 61。这次数据仍要离开源服务器，却不再经过 K4。因而只统计全部跨机字节，无法判断核心层会不会拥塞。

假设从一台已就绪的机器出发，每轮每台已有副本的机器只能带起一台新机器。**先跨域**，前三轮依次发送 1、2、4 份，八个域就都有了种子。随后各域独立做八轮复制。**先填满源域**，前八轮把一个域的 256 台机器装满，后三轮再向其他域发送 256、512 和 1,024 份。两种顺序都经过 11 轮，都产生 2,047 份跨机复制，但经过核心层的分别只有 7 份和 1,792 份。两者相差 256 倍。只有核心层成为瓶颈时，这一差异才会直接影响加载时间。

**实验一　集群权重加载与分发。** 实验覆盖 128 至 16,384 卡，每节点八卡、两份独立的 TP4 副本。默认使用 FP8 主干，单份 $W=501.38$ GB，每卡约 125.35 GB，另预留 10 GB。共享读取和远端 GDS 让两组各自读自己的分片。本地命中假设每节点已经预置一份可用权重。P2P 冷启动只从共享存储读一份，随后每轮允许一个已完成节点再带起一个新节点，最终各节点经 NVSwitch 复制第二份。实验中的一份完整主干可以分散在四张卡或多个文件中，不要求每个节点预存完整文件。

初始 1,024 卡对应 128 台机器。存储池出口取 800 GB/s，单节点存储入口 40 GB/s，跨机和机内复制分别按每节点 160、400 GB/s 计。经 host 时按八个等大块流水，GDS 使用端到端带宽。每 256 个节点划为一域。普通 P2P 先填满源域，拓扑感知 P2P 先把种子送到各域。两者在只有一个域时重合。

一轮中若有 $c$ 份权重跨域，源节点发一份需要 $W/B_{\rm node}$ 秒，核心层通过这些载荷至少需要 $cW/B_{\rm core}$ 秒。同一批字节边发边过交换机，轮次耗时取两者较大值，再逐轮累加。节点带宽按在线业务占用比例折减，核心层直接填写扣除背景业务后的净带宽，避免扣两次。实验把首份读取、各轮传送和机内复制都完成的时刻记为权重就绪，未计进程启动、内存注册和内核预热。

<iframe src="labs/residency.html" title="实验一　集群权重分发、加载与扩容" width="100%" height="1600" style="border:0"></iframe>

[独立打开集群分发实验](labs/residency.html)

默认状态下，独立读取的存储网流量为 $256W$，约 128,354.55 GB。即使省去 host 中转，远端 GDS 仍需约 160.44 s。P2P 的存储网、跨机网、机内互联分别承担 $W$、$127W$、$128W$，三项相加恰好是 256 份权重。首份读取用 12.53 s，七轮跨机复制用 21.94 s，最后机内复制用 1.25 s，合计 35.72 s。首轮完成前，其他 127 台机器再多的空闲入口也加速不了首份读取。

现在新增 32 台机器。假设各域还有空位，新机器都能在域内找到源，只需从已有 128 台中选 32 个源，一轮跨机复制就能完成分发。加上机内复制约 4.39 s，两段各传 16,044.32 GB。若把可用跨机带宽降到 20 GB/s，扩容会用到约 26.32 s，慢于默认本地缓存的 23.12 s。后者要求每台新机器事先持有一份有效缓存，预置成本并未消失。

把初始规模调到 16,384 卡。普通 P2P 和拓扑感知 P2P 经过核心层的流量分别为 898,481.83 GB 和 3,509.69 GB，均已包含在 Scale-Out 总量中。核心层净带宽为 25,600 GB/s、节点没有其他业务时，两者用时分别为 **73.95 s 和 48.26 s**。普通 P2P 最后一轮有 1,024 台同时跨域发送，要让它们都跑满 160 GB/s，核心层需要 163,840 GB/s。把滑块移到这个值，两条曲线在万卡处也重合了。

再将核心层调回 25,600 GB/s，在线业务占用节点计算网的 50%。两种顺序分别需要 100.28 s 和 82.73 s。此时每轮端点发送时间翻倍，核心层多出的等待反而变短。**核心层流量降到原来的 1/256，能省多少时间，取决于有多少轮需要等它。**

还有一个容易误读的交点。独立 GDS 读取若也改成每节点只读一份、再经机内复制，存储流量立刻减半。这个收益来自消除重复读取。比较 GDS 和 host 中转本身时，应保持分片分配和副本数一致。真实集群还要把同一时间段的训练通信从可用计算带宽中扣除。

### 专家放置与分层存储

如 @fig-w-active 所示，逐层加载示例 [[26]](#ref-26) 中的 token 依次经过三层，每层由 Router 重新选出黄色的专家。不同层里编号相同的专家也各有一套权重。实际系统给专家缓存查找条目时，至少要区分模型版本、层号和专家号。若专家矩阵又做了 TP 切分，还要区分分片与量化布局。

![逐层选择专家。黄色标记当前 token 要用的专家，灰白色专家仍保有完整权重。AAA [[26]](#ref-26)](images/active.jpg){#fig-w-active .lightbox width=90%}

**选中专家，网络上搬的是哪份数据？** 在 @fig-w-move 中，R06 的 GPU 0 选中 E37，执行端是 R38 的 GPU 5。这时服务已从 v42 切到 v43。若目标卡的 HBM 已有 v43 的 E37，蓝线只派发激活（Dispatch）并取回结果（Combine）。即便还留着 v42 的同名专家，也不能代替 v43。若权重已卸载到主存或 SSD，执行前还须调回。只有缺块来自远端后备存储时，才走橙色虚线。

![在线专家派发。蓝线表示跨 SU 的 Dispatch 与 Combine。若执行端缺少权重且需要访问远端后备存储，才会启用 D4 至 R38 的橙色虚线 [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)](images/expert-path.png){#fig-w-move .lightbox}

对图中的 E37，先确定在哪张卡执行，再比较到下一次换版或淘汰之前，这张卡能接到多少次调用。以下只计一次专家选择的净载荷，采用十进制带宽，暂不计排队、启动和计算。

| 选择 | 经过的路径 | 一次搬运与复用条件 |
|---|---|---|
| 派发激活 | R06 经计算网到 R38，计算后原路返回 | 一个 6144 维 BF16 向量往返 $2\times6144\times2=24{,}576$ B。若同机已有 E37，可改走 NVLink |
| 复制专家 | R38 的 HBM 经计算网送到 R06，机内再按需转发 | FP8 三块矩阵共 40,108,032 B。复制后在 R06 本地执行，直至换版或腾出显存 |
| 预取冷专家 | 在 R38 从本机 DDR 或 NVMe 经 PCIe 调入，远端缺块沿橙线经存储网补齐 | 同样要装入 40.11 MB。若仍在 R38 执行，R06 与 R38 之间的激活往返仍然存在 |

**复制一次要复用多久？** $40{,}108{,}032/24{,}576=1632$。当 R06 本地能接住第 1,633 次原本要跨机的调用时，复制才开始节约两端合计的计算网字节。假设同一版本每步有 128 次这样的调用，至少要留到第 13 步。其他机架的调用若仍要跨机，不能算进这 128 次。批量派发能合并消息，双向链路也能同时收发，因此这个交点只比较字节。

**冷加载能赶上路由吗？** 假设本机可用 25 GB/s，远端有效带宽为 10 GB/s，传一份 E37 分别至少用 1.60 ms 和 4.01 ms。若预测只提前 2 ms，本地尚有约 0.40 ms 留给发起和排队，远端即使空闲也要再等约 2.01 ms。误判还会占用本可留给 KV 的槽位。在线决策要把这段等待同持有者的排队和派发时间比较。

在有足够多加速器的服务集群，专家可以分布在各卡的 HBM 中。@fig-w-place 把每个 H100 旁的 Expert 单独画出。每个框代表设备本地的一组权重。沿图看 Prefill 和 Decode 的资源分配，两池都需要能执行自己的那一段请求。

![大规模 EP 部署中的节点、GPU 与本地专家。部署示意及 LMSYS 工程案例 [[27]](#ref-27)](images/placement.jpg){#fig-w-place .lightbox width=84%}

Prefill 一次处理许多输入位置，Decode 每轮为每条活跃序列生成一个新 token。两池可以分别选择 TP 和 EP 度数，各自保有执行所需的权重。LMSYS 的 SGLang 案例 [[27]](#ref-27) 使用 12 个八卡 H100 节点，分阶段评测时，Prefill 用 4 节点 EP32，Decode 用 9 节点 EP72。这两次测试不能相加推算同时占用的机器数。

当一个请求从 Prefill 交给 Decode，接收端已经有本版本的 E37。此时主要传递的是该请求的 KV Cache 和必要的请求信息，详见 [7.6](../06-KVStorage/section.qmd)。如果 Decode 池要再加一组机器，才要重新查目录、搬运和切分模型权重。排查跨池流量时，可以分别对齐请求交接时间和实例上线时间。

只要某一张卡接到的 token 过多，其他卡可能已做完矩阵乘，却要等它返回结果。LMSYS 的专家并行负载均衡器（EPLB）案例在 256 个逻辑专家之外留出 32 个冗余位置，形成 288 个物理位置。热门专家可以有多个副本，也可以把中等热度的专家与冷专家放在一起。若在 LLMSys 模型每层照此增加 32 个 FP8 副本，48 层要额外付出 $48\times32\times 0.040108032\approx61.61$ GB。这个容量估算沿用 LLMSys 的专家尺寸。

@fig-w-eplb 的纵轴是各 GPU 平均计算时间与最慢 GPU 计算时间之比，作者用分到的 token 数估计计算时间。蓝点比红点更靠近 1，说明副本与放置调整能减轻这组路由下的负载偏斜。图中展示的是负载仿真，副本更新时传了多少字节、真实请求延迟下降多少，都还需要单独测量。

![不同 EP 规模下启用和关闭 EPLB 的均衡度仿真。LMSYS [[27]](#ref-27)](images/eplb.png){#fig-w-eplb .lightbox width=69%}

复制也需要一次真实的数据搬运。先为目标卡分配位置，从同版本源传入矩阵和 scale，记录完成事件，最后才把副本加入路由表。缩容则先停止向旧副本派发，等在途调用完成再释放。一个逻辑专家即使有三份副本，路由选中它一次仍只执行一次。若训练或后训练又发布新版本，旧版的热点副本不能继续计入新版可用容量。

如果执行卡只能常驻一部分专家，应按缺少的权重块统计调入量。例如四个 token 分别选择 E0 与 E2、E2 与 E5、E0 与 E5、E2 与 E7。八次调用只用到四个专家。若 E0、E2 已驻留，两个需要 E5 的请求可以等待同一次传输，实际只调入 E5、E7 两块。

若 32 个 token 独立地从 256 个专家中均匀选 16 个，一名专家全程没被选到的概率是 $(15/16)^{32}$。因此每层平均会用到约 223.54 个不同专家。按每个不同专家只取一次，48 层累计触及约 430.36 GB 的 FP8 权重。**被计算触及的权重与需要从下层搬来的权重有多大重叠，取决于部署。** 如果专家全部驻留，这 430 GB 中没有一个字节需要从存储网调入。

Eliseev 和 Mazur [[28]](#ref-28) 给出了 Mixtral-8×7B-Instruct 的逐 token 访问记录。如 @fig-w-mixtral 所示，沿一列看，两个蓝格表示这个位置选中了两个专家。沿一行看，连续或间隔几个位置出现的蓝格揭示了复用距离。颜色深浅对应路由权重，灰色小方块是作者叠加的 LRU 缓存状态。路由权重再小，只要专家仍被执行，就要能取到它的矩阵。

![Mixtral 的专家选择和缓存状态。Eliseev、Mazur 图 1 [[28]](#ref-28)，CC BY 4.0](images/mixtral-routing.png){#fig-w-mixtral .lightbox}

Liang 等 [[29]](#ref-29) 对 20 个 MoE 模型的比较指出，观察段较短时，不同模型的局部路由一致性可能接近，窗口加长后差异会扩大。一个实用的诊断办法是保留同一批路由记录，打乱时间顺序再回放。若保留顺序时命中率明显更高，近期访问有预测价值。若两者接近，但按历史频率常驻少量专家仍然有效，收益可能主要来自长期偏斜。

**再决定哪些权重留下来。** 在单卡、边缘设备或显存紧张的节点，其他卡上未必有一份现成的专家可供派发。这时可以在 host DDR 保留一份完整的专家池，把 HBM 的一部分用作 Expert Cache。推理权重通常只读，因此淘汰一份干净副本时无需把几十 MB 再写回 host。运行时要等最后一个使用它的内核结束，才可以覆盖这块显存。

一次请求经历查表、等待在途数据、使用和释放。若专家已经就绪，可以马上执行。若数据正在搬运，新请求订阅同一个完成事件。真正缺失时才分配接收区、提交复制，并在完成后让等待的计算流继续。缓存满时仍在执行或传输的条目要暂时锁定。如果给预取占满所有接收区，真正需要的专家反而会排队。

MoE-Infinity [[30]](#ref-30) 利用请求的专家激活历史来安排预取和淘汰。它把已经经过的层和专家记录成激活矩阵，参考相似历史轨迹估计后续需要的专家。@fig-w-infinity (a) 中，LRU 调入 $E[2,1]$ 时挤掉了将要访问的 $E[2,2]$。@fig-w-infinity (b) 的累计频次没有利用当前请求将走哪条分支。@fig-w-infinity (c) 保留 $E[2,2]$ 并为后面的 $E[3,2]$ 安排位置，使 R2、R3 都能命中。

![同一条路由历史下的 (a) LRU、(b) 累计计数和 (c) 请求级预测。MoE-Infinity 图 6 [[30]](#ref-30)，CC BY-SA 4.0](images/moe-infinity.png){#fig-w-infinity .lightbox width=93%}

预取还有一个时间约束。预测得太晚，即使猜对也来不及送达。过早发出的大量错误预测又会堵住真正的需求。ExpertFlow [[31]](#ref-31) 将提前安排的传输与纠错传输分开排队。@fig-w-flow 的高优先级队列处理漏掉的 $e_{24}$，同时处理误取的 $e_{23}$。如果设备能先执行已经就绪的 $e_{22}$，这段计算就能遮住一部分纠错时间。

![预测缓存与执行期的高优先级纠错。ExpertFlow 图 5 [[31]](#ref-31)，CC BY-NC-ND 4.0](images/expertflow-paper.png){#fig-w-flow .lightbox width=83%}

论文中 8 选 2 的轨迹也可以单独复核。配套脚本按 @fig-w-mixtral 的蓝色格子提取 64 个位置，逐步核对实际选中的专家编号。下一个实验用参考模型的 256 选 16 生成并发请求，避免把一条短序列当作集群路由分布。

### 专家存储架构与性能优化

把一个热门专家复制到邻卡、留在本卡，或压缩后放进共享内存，哪一种更划算？@fig-w-tiers 将三种设备按同一顺序排开，图下方标出了推理时最值得跟踪的一段搬运。

![三种部署下的权重与激活通路。(a) GB200 NVL72，(b) FuriosaAI 推理卡，(c) 手机内存示意。产品图分别来自 Nextron、FuriosaAI 和 OnePlus Community，箭头表示部署假设 [[32]](#ref-32) [[33]](#ref-33) [[34]](#ref-34)](images/serving-tiers.png){#fig-w-tiers .lightbox}

**云端超节点。** @fig-w-tiers (a) 的 GB200 NVL72 把 72 张 GPU 接进一个 NVLink 域。原来跨 DGX 的部分派发现在可以留在 Scale-Up 内。大 Batch 的请求共同访问许多专家，适合让专家分散常驻各卡 HBM。若少数卡拖慢整批请求，可以用空余容量多放一份热门专家，再把请求分给两处。衡量这份副本的价值，要看每秒多产出了多少个满足延迟目标的 token，即有效吞吐（Goodput）。

**单节点多卡。** 若八张卡能合放一整套专家，可在机内按专家分片，缺少 E37 的卡经 NVLink 派发。只有热点卡排队拖慢整组时，才考虑用另一张卡的空闲 HBM 换一个副本。扩到多个节点后还要检查跨机派发量。Batch 增大虽能分摊一次读权重的代价，最忙专家若把请求拖过时限，每卡达标吞吐（Goodput/GPU）反而会下降。

**边缘独立推理卡。** @fig-w-tiers (b) 以 PCIe 连接的 RNGD 为例，单卡有 48 GB HBM3。小 Batch 下，一次未命中可能只服务一个 token。假设运行时支持从 host DDR 调入，PCIe 实际可用 16 GB/s，搬一个 40.11 MB 的 FP8 专家就要 2.51 ms。能否在前一层提前发起、低比特专家能否直接执行，都会影响每个输出 token 的时间（TPOT）。可先比较不同驻留量下的 TPOT 和单卡服务成本，再判断是否值得增卡。HBF 是后文讨论的候选容量层，这里不把它计入 RNGD 的配置。

**端侧 SoC。** @fig-w-tiers (c) 中 CPU 与加速器共享 LPDDR。以配有 16 GB LPDDR5X 和 UFS 4.0 的手机为例，系统和应用也占用这部分内存。可以把压缩模型保存在闪存，优先把常用矩阵和热点专家留在 LPDDR。以单请求的 7B 稠密模型估算，INT4 净权重 3.5 GB，若每个 token 都要从内存读一遍，10 token/s 就需要 35 GB/s。即使模型装得下，持续读取也有功耗代价。测试时应固定输出速率，比较生成一段文本消耗的能量除以输出 token 数，并记录持续运行后的降频情况。

下面回到 @fig-w-tiers (a) 所代表的多卡服务场景，用前文的八卡 DGX 作节点，考察增加 Batch 后哪些策略仍能按时返回结果。

**实验二　专家分布与分层存储。** 这次固定同一批请求，改变 E37 所在的位置。默认两个八卡节点，按从零开始的全局编号给 GPU 排序。跨节点专家并行时，专家 $e$ 由 $e\bmod16$ 号卡持有，因而 E37 在节点 A 的 GPU 5。将节点数改成 4，E37 仍在同一张卡，E21 却从节点 A 的 GPU 5 移到了节点 C 的 GPU 5。热力图中可以逐个选择专家检查归属。

全量方案在每个节点内把所有专家平分给八张卡。跨节点 EP 只在全组保留一套。热点方案在每个节点补齐编号 0 到 15 的专家，优先在请求所在节点执行。分层方案按 EP 指定执行卡，但只常驻前 128 个专家，其他权重从该节点的下层读入，同一步内去重，下一步不保留。每张卡先扣掉 10 GB 预留空间和本节点均分的非路由参数，再计算可用专家容量。选择远端存储时，调入量单列到 Storage Fabric。选择本地 DDR、NVMe 或假想 HBF 时，这些字节只占本地通路。

默认每步 32 个 token 按序轮流分到各卡，路由按固定种子和 Zipf 分布抽取，64 步取平均。逐层按最忙端口的收发量估算通信，跨节点直达目标卡，省去机内中继。以最忙卡的调用数乘每次 4 μs 近似专家计算，加 20 ms 固定基线，再串行计入派发、调入和返回，得到本步 TPOT。这里把每一步采样的一层负载外推到 48 层，未拟合真实分组矩阵乘或通信重叠。

工作集按每层不同专家去重，同一专家有多个副本也只算一次。负载比取每步最忙卡的调用数除以全组每卡平均调用数，再对 64 步取平均，越接近 1 越均衡。实验按同步 Decode 计时，一步达标就计入整个 Batch 的输出，超时则该步贡献为零。**Goodput 等于达标 token 总数除以全部 64 步用时**，分母包含超时步骤。这个指标只约束相邻输出的间隔，没有计入排队与首 token 等待。下方可行域按平均 TPOT 和容量着色，单步是否达标另看 Goodput。

<iframe src="labs/cache.html" title="实验二　专家权重部署、三类通信与 TPOT 可行域" width="100%" height="1900" style="border:0"></iframe>

[独立打开专家部署实验](labs/cache.html)

默认跨节点 EP 共占 492.85 GB 专家空间，每步跨机和机内分别传约 0.299 GB 和 0.266 GB。增加 30.80 GB 热点副本后，跨机降到 0.173 GB，机内升到 0.377 GB，最忙卡的计算时间也从 10.06 ms 降到 8.66 ms。TPOT 从 31.19 ms 降到 29.37 ms。每节点全量常驻能进一步降到 28.81 ms，却要占 985.69 GB。把路由改成均匀分布，可以检查固定复制低编号专家还值不值得。

默认 Batch 为 32，每层平均触及 163.45 个专家，48 层的工作集合计 314.68 GB。复制热点没有改变逻辑工作集，但把最忙卡与平均卡的负载比从 1.64 降到 1.41。以 50 ms 为限，跨节点 EP 和热点复制的有效吞吐分别为 1,026.12 和 1,089.43 token/s。

继续看热点复制。Batch 增至 64，工作集扩大到 405.79 GB，平均 TPOT 为 37.92 ms，64 步全部达标，Goodput 增至 1,687.97 token/s。Batch 再翻倍，工作集达到 467.28 GB，平均 TPOT 为 54.99 ms，64 步全部超时。机器仍在生成 token，但在这条延迟约束下，达标吞吐降到了零。可以调宽目标，观察转折点怎样移动。

分层方案只留 246.42 GB，却每步平均要额外调入 112.65 GB。两台机器各有 48 GB/s 本地有效带宽，哪怕完全均分也要超过 1.17 s，按各层最忙节点累计约 1.28 s。将常驻数拖到 256，分层曲线应与跨节点 EP 重合。改用八节点并切到远端后，将存储池上限从 800 GB/s 调低到 100 GB/s，可以观察本地瓶颈怎样变成全组争用的存储出口。图中的可行域同时受单卡容量与 TPOT 目标约束。

## 大容量条件存储与异构存储架构

要等路由器给出结果，执行端才知道该用哪几块专家矩阵。若把一部分模型知识放进按 token 序列寻址的大表，集群仍要解决分片、重复读取和版本管理，但现在能在计算抵达之前就把请求发出去。

### N-gram Embedding 与分布式查表

沿 @fig-w-address 的 MoE 路径，只有当前层的隐藏状态到达 Router，才能确知专家号。提前读出的专家有可能用不上。沿 N-gram 路径，前两个 token 和当前 token 的 ID 一旦确定，就可以构造当前位置的 2-gram 与 3-gram。只要分词版本、边界处理和映射函数固定，读取的行号就固定了。需要等待隐藏状态的是取回数据之后的特征融合。

![条件计算与条件查表在地址生成时刻和读取粒度上的差别](images/sparse-address.png){#fig-w-address width=94%}

以 Engram [[35]](#ref-35) 为例，如 @fig-w-engram 所示，读到 Great 时，两个后缀分别是 “the Great” 和 “Alexander the Great”。不同阶、不同 head 的映射将后缀送到各自的 Embedding 表，取出的向量拼接后再投影。注意图中 Input Hidden 另有一路直接通向门控计算。即使两个上下文恰好查到相同的表项，模型仍可以依据当前语境调节这部分信息的权重。

![确定性 N-gram 索引、并行查表与上下文门控。Cheng 等，Engram 图 1 [[35]](#ref-35)，CC BY 4.0](images/engram.png){#fig-w-engram .lightbox width=96%}

在这条路径上，哈希冲突与错误预取是两个问题。不同短语可能映射到同一行，在模型内部共享了同一组参数。系统只要按既定规则取到这行，就没有猜错地址。真正可能错过的是使用时间。如果从启动查表到第二个 block 需要数据只隔了 20 μs，而整批读取、搬运和重排用了 28 μs，仍会暴露 8 μs 的等待。

Prefill 开始时，整段输入已经可见，可以跨多个位置组织请求。自回归 Decode 只有在上一步采样完成后，才知道新加入的 token。较早知道当前查表地址，并不代表可以提前知道未来生成的词。把融合点向更深层移动能拓宽预取窗口，也会改变模型使用这些特征的层次，部署时不能直接改动训练好的融合位置。

全书参考模型使用两张 2-gram 表和两张 3-gram 表，各有 39,062,500 行，每行 512 个元素。以 BF16 保存共 160 GB，每个位置只取四行，共 4,096 Byte。这里令 1 KB = 1,024 Byte。按行分布到 16 张卡，每卡平均只需 10 GB。若 16 张卡分属两台 DGX，每个位置的四次查询却可能分别落在本卡、同机其他卡和对端节点。

一种实现是对每张表按行号取模确定所有者。查询端先按模型版本、表号和行号去重，保存每个原始位置对应的索引，再按所有者打包发送。对端从自己的 HBM 收集行，按原路返回。组内可以用变长 All-to-all 交换索引与向量。本卡命中不经过交换机，同机请求走 NVSwitch，跨机请求走计算网。只有查表服务本身要从独立存储补页时，才会再出现存储网流量。

例如 32 个位置产生 128 次行查询，去重后剩 96 行，其中 16 行已在本地，剩下 80 行的返回载荷为 80 KB。若其中 48 行在同机、32 行在另一台机器，Scale-Up 和 Scale-Out 分别返回 48 KB 与 32 KB，另有索引和消息头。若全部从本机 host DDR 取回，则这两张网都没有行载荷。若下层每次必须读一个 4 KB 页，80 行紧排时只需读 20 页，散在不同页上就要读 320 KB。普通 DDR 访问不必每次取回一整页。

在 Engram 论文 [[35]](#ref-35) 第 6.4 节的实验中，作者在 H800 上将 100B 参数的表全部放到 host DRAM，并在第一个 block 计算时预取第二个 block 的数据。测试包含 512 条序列，长度在 100 到 1024 之间。按表 4 的读数，4B Dense 的吞吐从 9031.62 降到 8858.28 token/s，8B Dense 从 6315.52 降到 6140.02 token/s，分别下降约 1.92% 和 2.78%。这组结果说明在给定负载下，早期计算可以遮住大部分搬运时间。它没有给出小 batch 下每次随机读的延迟保证。

### HBM、HBF、DDR 与 SSD 怎样协同

**从 host 或 SSD 按需加载。** GPU 与 host 通过 PCIe 相连时，最好让读取线程、源内存和 GPU 尽量位于同一 NUMA 节点。若专家池放在另一个 CPU 插槽或通过 CXL 扩展的内存上，送到 GPU 前还会经过额外的互联。CXL 扩展的容量能否被加速器直接访问，取决于系统映射和设备支持。SSD 还能再扩大容量，但一块专家若直到路由完成后才开始读，存储排队也会出现在生成的关键路径上。

如果每层都要从慢速存储调入，怎样才能少搬几次？FlexGen [[36]](#ref-36) 的 @fig-w-flex (a) 沿一行先走完一个小批次。等下一行走到同一层时，前一行用过的权重可能已被移走。@fig-w-flex (b) 在一列里连续处理多个小批次，再移向下一层。这样一块权重在 GPU 上停留的这段时间内，可以服务更多输入。

![多批次的访问顺序。(a) 逐行执行，(b) 按层分块执行。FlexGen 图 3 [[36]](#ref-36)](images/flexgen.png){#fig-w-flex .lightbox width=72%}

假设有 4 个小批次，一层权重每次调入 1 GB，换层后被完全淘汰。逐行执行需要为这一层调入 4 GB，按列执行只需 1 GB。代价是要保存多个批次的中间状态，先到的请求也要等其他批次。这种调度对追求总吞吐的离线生成更有吸引力。在线服务还要约束同一请求相邻两个 token 之间的等待。

**HBM 与 HBF 协同。** 沿 [7.2 的页读取路径](../02-EmergingMemory/section.qmd#fig-hbf-path)，@fig-w-package (a)、(b) 的两种封装构想都让权重从 NAND 经逻辑底座送往邻近计算芯片 [[37]](#ref-37) [[38]](#ref-38)。若把 E37 放在这里，首先要确定一次选中能用上多少页内数据。

![Sandisk HBF 封装示意。(a) 堆栈与垂直互联，IEEE Spectrum [[37]](#ref-37)。(b) 逻辑裸片到计算端的接口，Tom’s Hardware [[38]](#ref-38)](images/hbf-package.png){#fig-w-package .lightbox}

Sandisk 2025 年 7 月的技术资料 [[39]](#ref-39) 给出首代 16 层堆栈 512 GB、读取带宽 1.6 TB/s 的设计指标。资料中与无限容量 HBM 的性能对比来自特定 8 bit Llama 3.1 405B 权重读取仿真。它没有测量 256 个专家中随机命中几个时，一块专家权重多快能到达正在执行的 GPU 内核。

OCP HBF v0.7.0 [[40]](#ref-40) 的[图 41](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=113) 举例说明，HBM 和 HBF 可分区管理，再把 HBF 地址映射到通道。以 MoE 为例，@fig-w-hbfmoe 中一个选择是将同一专家的数据条带化到多个通道，另一个选择是把不同专家分配给不同通道。前者有利于加快一个大专家的读取，后者允许多个互不相干的请求并行。若连续几次选中的专家恰好集中在同一个通道，其他通道即使空闲也帮不上忙。

![MoE 专家等数据在 HBF 通道间交错与独立放置的示例。OCP HBF 图 50 [[40]](#ref-40)](images/ocp-moe.png){#fig-w-hbfmoe .lightbox width=85%}

具体到一组权重，@fig-w-hbfread 中模型 A 和 B 各占一片地址区域。每一行的箭头横跨多个 UCIe 通道，控制器可以并行发出一组页读取。这里沿用规范中的页大小，1 KB = 1024 Byte。一个 FP8 专家的 40,108,032 Byte 在页对齐且连续存放时恰好占 9792 个 4 KB 页，具备并行读的空间。若只读一小段 scale，情况会完全不同。

![大块权重的跨通道并行读取与条带布局。OCP HBF 图 51 [[40]](#ref-40)](images/ocp-weight.png){#fig-w-hbfread .lightbox width=78%}

如果专家和查找表都放在 host，还要检查两类传输是否共用复制队列。一个 40.11 MB 的专家占用 64 GB/s 链路约 627 μs。即使一批查表行只需传 1.28 μs，排在这个大块之后也可能完全错过融合窗口。按块切分长传输、为短请求预留提交机会，再观察融合点的等待分布，往往比只提高平均带宽更能说明问题。

把这一点放回集群里看，给每台服务器多配容量只有在确实减少了关键路径上的传输或等待时才有用。对版本稳定、频繁访问的分片，优先评估本卡常驻和同机复制。若其他节点已有就绪副本，先比较派发激活与复制权重两条路。确实放不下的部分，再按访问粒度和可提前的时间选择分层位置。存储池始终需要保存能独立恢复的版本，即使在线流量计数长期为零。

## 总结与思考

回看 L12 / E37 的五个时刻。预训练时它是可更新的参数分片，后训练时要让 Rollout 读到一致的策略版本，发布时要能按仓库索引找到它。冷启动按目标卡重新分片，在线执行则先查驻留位置。一次选中可能只产生 24,576 B 的往返激活，也可能要先调入 40.11 MB 的 FP8 权重。权重能跨请求复用，每条会话积累的历史却要单独管理，详见 [7.6 推理与 KV Cache](../06-KVStorage/section.qmd)。

**配图与复算**　[图源与可编辑文件](images/sources.md) · [实验说明](labs/README.md) · [模型配置生成](labs/spec.py) · [访问与时延模型](labs/model.js) · [Mixtral 轨迹提取](labs/trace.py) · [独立校验](labs/verify.py)

## 参考与引用

1. []{#ref-1}**参考架构** NVIDIA，[DGX SuperPOD Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/dgx-superpod-architecture.html)，B200 版，图 2、3 及表 3
2. []{#ref-2}**参考架构** NVIDIA，[Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-b200/latest/network-fabrics.html)，图 4 至 7 及表 4
3. []{#ref-3}**产品资料** Supermicro，[全闪存储 SSG-121E-NES24R](https://www.supermicro.com/en/products/system/Storage/1U/SSG-121E-NES24R)，DDN，[AI Factories](https://www.ddn.com/solutions/ai-factories/)，[机柜图](https://www.ddn.com/wp-content/uploads/2025/09/be425399-ddn-superpod-hero-ddn-superpod-1920x720_10000001fu0k001i000028.avif)，[AI400X3M](https://www.ddn.com/products/ai400x3m/)，[AI400X3 系列产品图](https://www.ddn.com/wp-content/uploads/2025/06/ddn-product-ai400x3-series.avif)
4. []{#ref-4}**产品手册** NVIDIA，[Introduction to NVIDIA DGX B200](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)，系统拓扑、接口及托盘
5. []{#ref-5}**技术报道** Vijay Anand，[NVIDIA’s Blackwell B200 GPU](https://www.hardwarezone.com.sg/pc/components/feature-nvidia-blackwell-b200-gpu-will-tackle-xl-sized-generative-ai-models-secure-accelerated-computing)，HardwareZone，2024，封装展示图
6. []{#ref-6}**产品资料** NVIDIA，[NVIDIA H200 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/h200/)
7. []{#ref-7}**技术资料** Sandisk，[Investor Day 2025](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/corporate/Sandisk-Investor-Day_2025.pdf#page=98)，第 98 页
8. []{#ref-8}**技术文章** Huijeong Kim，[\[Paper Review; Transformer Inference\] Transformer Architecture - 구조와 연산 소개](https://huijeong-kim.github.io/post/2025-05-10-transformer-architecture/)，2025，[MHA 与 FFN 例图](https://images.openai.com/static-rsc-4/HA3sM20oV9rb82DyE5v558vHszpR3k9TBuSTrjBUMyDCSS6rBmkxzzNcroEedAXHf9y_G2cs4uRo61uS9L_C8dk9D_ej0I0IWQUu9ye5F-yXcPqrfWHJk-9JhWzuRVmKZijqSqiK0pbmh_MfMFrl5Xlm65wJY1HG3tBvPQteQ0A?purpose=inline)
9. []{#ref-9}**技术文章** ByteByteGo，[The Architecture Behind Open-Source LLMs](https://blog.bytebytego.com/p/the-architecture-behind-open-source)，[MoE 例图](https://images.openai.com/static-rsc-4/GEb46jj-Rh2OQBa5WA_X6OaekGveSomQy925rXz__Hm0tLl1N8jkB9vY6CxyEiX5zI8aS2rhSPXFKaiw5oJXDUjfTQdcxWb_wMgMLg3hk4PqZF7BRXt-6L0086DbRBEdGBb-9kBHODQRdGzLHcbiX1A2TOqUAyg4TewZ9ok4QTM?purpose=inline)
10. []{#ref-10}**工程文档** Hugging Face，[Instantiate a big model](https://huggingface.co/docs/transformers/main/en/big_models)
11. []{#ref-11}**工程文档** PyTorch，[FSDP2 fully_shard](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)，[FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
12. []{#ref-12}**工程文档** PyTorch，[Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)，[分布式加载示例](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)
13. []{#ref-13}**论文** Narayanan 等，[Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)，SC 2021，[图 2](https://arxiv.org/pdf/2104.04473#page=3)
14. []{#ref-14}**论文** Zhao 等，[PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)，[图 1](https://arxiv.org/pdf/2304.11277#page=3)，[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)
15. []{#ref-15}**论文** Rajbhandari 等，[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)，SC 2020
16. []{#ref-16}**工程案例** PyTorch，[Supercharging Training using float8 and FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/)，[Enabling Float8 All-Gather in FSDP2](https://dev-discuss.pytorch.org/t/enabling-float8-all-gather-in-fsdp2/2359)
17. []{#ref-17}**论文** Ye 等，[TensorHub: Scalable and Elastic Weight Transfer for LLM RL Training](https://arxiv.org/abs/2604.09107)，[图 2](https://arxiv.org/pdf/2604.09107#page=5)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
18. []{#ref-18}**论文** Fu 等，[ServerlessLLM: Low-Latency Serverless Inference for Large Language Models](https://www.usenix.org/conference/osdi24/presentation/fu)，OSDI 2024，[论文与图 2](https://www.usenix.org/system/files/osdi24-fu.pdf#page=6)
19. []{#ref-19}**技术文章** Chivier，[第一视角下关于 ServerlessLLM 的故事（上）](https://blog.chivier.site/2024-07-18/2024/第一视角下关于-ServerlessLLM-的故事（上）/)，2024，[加载队列例图](https://images.openai.com/static-rsc-4/58VLUZ1v1wehoMMRMuGPwsEXVIiI_oCrHu7yODgdteng7PuNfjZ96sPny7lcqpmlf-Cmh3LiST_VieyheBTI3Ed_u8HFaPoiG0fJUMTP8K4-RUjL1YpKmSuTImX7z_2lWSdxE_gT-Y8d-ooIBu6HMRVHVrXjU8KeS8aSOZJq99o?purpose=inline)
20. []{#ref-20}**工程文档** NVIDIA，[GPUDirect Storage Overview Guide](https://docs.nvidia.com/gpudirect-storage/overview-guide/)，[Functional Overview](https://docs.nvidia.com/gpudirect-storage/overview-guide/functional-overview.html)
21. []{#ref-21}**技术报道** TechTarget，[Nvidia finalizes GPUDirect Storage 1.0 to accelerate AI, HPC](https://www.techtarget.com/news/Nvidia-finalizes-GPUDirect-Storage-10-to-accelerate-AI-HPC/862433/)，[NVIDIA 通路图](https://images.openai.com/static-rsc-4/Cwrbgo7F-XG55mB-Lw_jCwim_idQZ1XL615QrS0bthAfvBHHbXFYozmH7wIOLwDi1-l1D66ZasvVhI71p37riv6K31b0qtqXOj6uLKyMn_kG3zG79ehPSTSJOqImJxdEsbr5Da81VcJsEhN-lCsePHMhmDiGvBNZGbMSHqZD7_A?purpose=inline)
22. []{#ref-22}**技术概述** NVIDIA，[Accelerating GPU-Storage Communication with NVIDIA Magnum IO GPUDirect Storage](https://developer.download.nvidia.com/public-files/magnum-io/accelerating-gpu-storage-communication-with-nvidia-magnum-io-gpudirect-storage-technical-overview.pdf)，2021
23. []{#ref-23}**论文** Hao 等，[Fast Cloud Storage for AI Jobs via Grouped I/O API with Transparent Read/Write Optimizations](https://www.usenix.org/system/files/fast26-hao.pdf)，FAST 2026
24. []{#ref-24}**论文** Zhang 等，[BlitzScale: Fast and Live Large Model Autoscaling with O(1) Host Caching](https://www.usenix.org/conference/osdi25/presentation/zhang-dingyan)，OSDI 2025，[图 6](https://www.usenix.org/system/files/osdi25-zhang-dingyan.pdf#page=6)
25. []{#ref-25}**工程案例** NVIDIA，[ModelExpress: Distributing Model Artifacts at the Speed of Light](https://developer.nvidia.com/blog/modelexpress-distributing-model-artifacts-at-the-speed-of-light/)，[图 2](https://developer-blogs.nvidia.com/wp-content/uploads/2026/07/image4-14.webp)
26. []{#ref-26}**技术文章** AAA (All About AI)，[Fast Inference of Mixture-of-Experts Language Models with Offloading](https://seunghan96.github.io/llm/nlp/Fast_inference_of_MoE/)，[逐层加载例图](https://images.openai.com/static-rsc-4/z-hrMe_VbBLsLBOMptnlbchyUk1hVrVw0ROw4IjPhadUwqU69AN2gJgvLC3md69b9GNiccYV87SCV-cLLJ8yCSy1fuVMSgvHzXlAP8tZXJQfcufMAqeHbMoglp1V2IH0W0NoAcPSEvR2ZbHrtaVYrFJJ4_mGQhAU7iz2k2x1G-g?purpose=inline)
27. []{#ref-27}**工程案例** LMSYS，[Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)，2025，[EPLB 原图](https://www.lmsys.org/images/blog/large_scale_ep/eplb-balancedness.png)。部署示意另引自 CSDN [DeepSeek 大型 MoE 模型大规模部署压测学习](https://images.openai.com/static-rsc-4/NjfPNRqXqe_AvNS6XBBKmcKmoLPThldrUDqCIIsqGxkRR7bqU3j0qMkJKnGZZpOnpzbjFMEB7LcD7EPlaTOOjgFg669Fa9-PfVroRYxY594aRgaw4cBWC0CX_UVmRcZJVP9eXzv7HRrlSz978Or65lInrnSBwGBUomLR4f_ogIs?purpose=inline)
28. []{#ref-28}**论文** Eliseev、Mazur，[Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238)，arXiv:2312.17238v1，图 1 及从图中提取的[专家编号](labs/mixtral.js)遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
29. []{#ref-29}**论文** Liang 等，[Not All Models Suit Expert Offloading: On Local Routing Consistency of Mixture-of-Expert Models](https://arxiv.org/abs/2505.16056)，arXiv:2505.16056v3
30. []{#ref-30}**论文** Xue 等，[MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache](https://arxiv.org/abs/2401.14361)，arXiv:2401.14361v3，图 6 依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 引用
31. []{#ref-31}**论文** He 等，[ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling](https://arxiv.org/html/2410.17954v2)，arXiv:2410.17954v2，图 5 依 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 引用，[作者讲解配图](https://images.openai.com/static-rsc-4/xik6BfQ44Kezozlndh2kg3SUwBdoLQM_oargMtzAcPhQ7OZ8U0gm-mL8BhZrNZbajG7OT74inLencucUzrZjoHMbORrmeLoYcnJv3WRcY0Zs5uOht7R2a3fZb7azuvFs4mzOO7sCnbpd7_5YNsYKKvVxwiWzO18CoIS2tBTNfH4?purpose=inline)与[含原图注的版本](images/expertflow.jpg)
32. []{#ref-32}**产品资料** NVIDIA，[GB200 NVL72](https://www.nvidia.com/en-gb/data-center/gb200-nvl72/)，[Nextron 机柜图](https://images.openai.com/static-rsc-4/Uu70aQP3IftP2cIitF4977QnglUb3LrJ9sz1jFirFFvLxPd3AOtL38APFaXHwsB_7UAeFAnyB_etxkfRsP8rCVZIS77pVG_qnNpTVkZ-W4RPjUzFcNrEM3OUj5goFFjzDYwJiybLxVMxBP26dV2w7XP8Y1A_rplmXQ9l8ju1fzY?purpose=inline)
33. []{#ref-33}**产品资料** FuriosaAI，[RNGD](https://furiosa.ai/rngd)，[FuriosaAI 推理卡照片](https://images.openai.com/static-rsc-4/CwpGdgrg8zj_SL_k77HdMHoAT5a5j6_7dgse_i_9_3GyyBK5yEN1rgeThl3PPMGXqkqmN6matc8aEvyDOV3Ag_OzgV-0Eydf6_gnajywbEnzjZhQdQUkYs_mxcM42JM8-2coGQG5ZdSP_o1tZU6ZkxlGfBypYzbTrMB7EyX4fvM?purpose=inline)
34. []{#ref-34}**产品资料** OnePlus，[OnePlus 13 规格](https://www.oneplus.in/13/specs)，[OnePlus Community 内存示意图](https://images.openai.com/static-rsc-4/-bvtTxuRi-B2-_WqXl3owa-zHxr4noU9jVa_uC_L8UjZugFtipABk85uBSZm3vEk4bYzOb0Zzhc68zOC7LLGV3VMMvKjhCfH2aqG4CXjlYoI6ZO-p4oRcUDwh_b7p7rWJ9__SGhHAgRTMAO0Wdo4tn6VoCtj2pVYpjFHAtcAZFk?purpose=inline)，图示仅说明器件位置关系
35. []{#ref-35}**论文** Cheng 等，[Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)，arXiv:2601.07372v2，图 1 依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 引用。另见 [DeepSeek Engram: A Second Brain for LLMs](https://rewire.it/blog/engram-how-deepseek-added-second-brain-to-llm) 的[架构例图](https://images.openai.com/static-rsc-4/jt2vx7x-5lXWGVx3oSCD728WvLfPApGgdb23F4CIedehXYSiPSvEnxby2Jk0Ld5QUDIIVtrHWxWfty0NYPEhVQ_HjQYP5_zWlbzGRTdgyI6ccHBUFbswEOcjBRy6wmiYl_h71Kw6KDYyJr8He8Oru2Nl7cOSHUSSt7_y-3QEFcc?purpose=inline)与[本地版本](images/engram-preview.jpg)
36. []{#ref-36}**论文** Sheng 等，[FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](https://proceedings.mlr.press/v202/sheng23a/sheng23a.pdf)，ICML 2023
37. []{#ref-37}**技术报道** IEEE Spectrum，[High Bandwidth Flash Unlocks Massive Model Storage](https://spectrum.ieee.org/high-bandwidth-flash)，[堆栈剖面](https://images.openai.com/static-rsc-4/gCKUZJCW4_fw5CIPuQVClD5qnihsT6pMhZhr9jYNahVzr21jLTbX38hJaeSGdCRqLMjHkKJWJVB_0ghKp5qxnbb18xD0t7QWczGdQAntAH1OnMDdudCSYF3xJWabRFtLFWGI7p6MqZMfoPPDUsV9uRNpynPSTq5RHlMLg1wCRZA?purpose=inline)与[本地分图](images/hbf-cutaway.jpg)
38. []{#ref-38}**技术报道** Tom’s Hardware，[SanDisk's new High Bandwidth Flash memory enables 4TB of VRAM on GPUs, matches HBM bandwidth at higher capacity](https://www.tomshardware.com/pc-components/dram/sandisks-new-hbf-memory-enables-up-to-4tb-of-vram-on-gpus-matches-hbm-bandwidth-at-higher-capacity)，[封装例图](https://images.openai.com/static-rsc-4/fahsHHq_CNrHueb_-XjtW-_qEVLkYGb9-etcKzCfkGCX7KuRF3i7YVJEXqsDVCA-62bpOrFM7_guOPFO7bHLHYs5C6-yI-QhCp1Ijal5NI1hRvh2J_wRTNQWKHEjgCdmhh6JvkUeHo08xQkK1KWraIjLSk7U3is5q2bJsAE8j5A?purpose=inline)与[本地分图](images/hbf-stack.jpg)
39. []{#ref-39}**技术资料** Sandisk，[Sandisk Unveils the Future of Memory Architecture for AI Introducing: High Bandwidth Flash](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/sandisk/collateral/company/Sandisk-HBF-Fact-Sheet.pdf)，HBF Fact Sheet，2025 年 7 月
40. []{#ref-40}**规范** Ballapuram、Lee，[High Bandwidth Flash (HBF™) High-Level Base Die Specification](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)，OCP v0.7.0，2026 年 8 月 3 日
