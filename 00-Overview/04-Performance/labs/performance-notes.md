<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 性能建模计算附录

本附录保留 0.4 的详细算例。参考模型与硬件假设沿用各算例给出的口径。

[缓存与 Attention 状态实验](performance-lab.html?view=cache) · [Time-to-Quality 实验](performance-lab.html?view=quality)

## 参考模型的驻留、访问与注意力状态

纯权重容量先按存储位宽求得。单位为十进制 GB。表按实际参数量计算，主机侧 N-gram 表单列。各列仅计理想打包容量。

| 权重部分 | BF16（2 bytes） | FP8（1 byte） | FP4（0.5 byte） |
| --- | ---: | ---: | ---: |
| Dense Backbone | 100.83 | 50.42 | 25.21 |
| MoE Backbone | 1002.77 | 501.38 | 250.69 |
| 每个模型的四张 N-gram 表 | 160.00 | 80.00 | 40.00 |

MoE 激活参数按每元素 1 byte 换算约为 39.34 GB。这个数包含完整的输入 Embedding，而 Decode 只读取需要的行，因此计算每步读取量时应按实际索引和专家选择计数。对同一 Batch 的多个 token，专家可能被反复选中，同轮权重只需逻辑访问一次。

下表为 8192 历史 token 的单步 Decode 算例。权重与 KV 使用 BF16，GDN 循环状态沿用规范的 FP32，主机表为 160 GB。权重访问假定每个触及的权重读取一次且无跨步复用。状态读写计入历史 KV、索引键、循环状态和本步写回，未纳入中间张量和物理流量放大。

| 模型 | 活跃序列 | Backbone权重 GB | 逻辑缓存 GiB | 权重访问 GB/步 | 状态读写 GB/步 | 算子小计 TFLOP/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1 | 100.83 | 0.692 | 97.78 | 0.95 | 0.102 |
| Dense | 32 | 100.83 | 22.141 | 97.78 | 30.26 | 3.278 |
| MoE | 1 | 1002.77 | 0.445 | 77.07 | 0.14 | 0.092 |
| MoE | 32 | 1002.77 | 14.250 | 876.18 | 4.43 | 2.930 |

同样推进 32 条序列，MoE 的算子小计比 Dense 低约 11%，但期望访问的权重约为 Dense 的 9 倍。Dense 的权重主项在 Batch 增大后几乎固定，状态读写却随独立序列增加。MoE 的索引每步读历史键，主 KV 只取入选位置，因此其同口径状态访问更低。表中数字是整个模型的逻辑总量，实际部署应按 TP、EP 或其他布局映射到每个设备。

要从参数量估计执行时间，可以先数单个 token 执行的专家，再数同一轮选中的不同专家。结合读取次数和跨 token 复用，算出需要访问多少字节。实际经过 HBM 的流量还受缓存命中、对齐、预取和重读影响。最后按权重在各 Rank 上的放置和互联拓扑拆分流量，找出哪台设备或哪条链路拖住了同步。全模型读写量可以比较两种负载，实际速度要看各设备的流量和关键路径。

### 改变注意力结构与路由分布

固定 BF16 KV、单序列长度与上下文档位，考察四种状态布局。Full GQA 用 64 个 Gated GQA 层替换 Dense 的混合布局，作为状态容量的单变量对照。原 Dense 只有 16 层全局 GQA，另外 48 层保留 GDN 的递归和卷积状态。MoE DSA 对每个历史位置保存潜空间主 KV，并为独立索引层保存索引键。主 Attention 只选最多 2048 个位置，索引键仍须扫描完整历史。V4-style 是独立缓存布局案例，使用滑动窗口加不同压缩率的历史摘要，结果仅比较逻辑缓存，不假定模型能力、参数量或 Kernel 相同。

读者可以从层数、张量形状和精度复算表格。用 $S$ 表示每序列历史 token 数，单序列状态如下。

| 资源 | 参数与计算 |
| --- | --- |
| Dense / MoE Backbone | 50,416,609,280 / 501,384,950,784 个参数，MoE Backbone激活参数为 39,340,422,144。权重字节量等于参数数乘表示字节数 |
| N-gram | 每模型四张 $39{,}062{,}500\times512$ 表，共 80B 元素。BF16 为 160 GB，每 token 查四行，逻辑数据量为 4096 bytes |
| Dense GQA | 16 层，每层 K 与 V 各有 4 个 KV 头、头宽 256，BF16。每 token 共 $16\times2\times4\times256\times2=65{,}536$ bytes |
| Dense GDN | 48 层，每层 FP32 递归状态 $64\times128\times128$，BF16 卷积缓存 $12{,}288\times4$。合计 206,045,184 bytes，约 0.192 GiB |
| MoE DSA | 48 层主 KV 是 512 个潜变量和 64 个位置维度，12 个独立索引各保存 128 维 BF16 键。每 token 共 $2[48(512+64)+12(128)] =58{,}368$ bytes |
| V4-style | 48 层保留窗口 128、宽 512，23 个 CSA 层每 4 token 存一项主 KV 与 128 维索引，23 个 HCA 层每 128 token 存一项主 KV |

因此 Dense 混合布局是 $206{,}045{,}184 + 65{,}536S$ bytes。DSA 驻留为 $58{,}368S$ bytes，其单步主 KV 逻辑读取为 $48\times576\times2\times\min(S,2048)$，索引读取为 $12\times128\times2S$。V4-style 忽略压缩器状态的 BF16 容量为 $2[48\min(S,128)512+23\lfloor S/4\rfloor(512+128)+23\lfloor S/128\rfloor512]$ bytes。实际 HBM 读取还取决于分块、跨请求复用、页布局和 Gather 放大，可从 HBM 计数器按 Indexer 与主 Attention 分别核对。

| 逻辑缓存布局 | 8K / GiB | 32K / GiB | 128K / GiB |
| --- | ---: | ---: | ---: |
| Full GQA 对照 | 2.000 | 8.000 | 32.000 |
| Dense 混合 | 0.692 | 2.192 | 8.192 |
| MoE DSA | 0.445 | 1.781 | 7.125 |
| V4-style（未计压缩器状态） | 0.063 | 0.236 | 0.927 |

缓存仿真比较的是驻留字节。读取量则要按实际访问的历史范围另算。单序列 DSA 从 8K 增到 128K，主 KV 的**每步历史读取**按 2048 个选中位置仍为 108 MiB，索引键单步逻辑读取却从 24 MiB 增至 384 MiB。若仅测主 Attention Kernel，会遗漏瓶颈转移到索引扫描的条件。优化索引后，应同时确认读字节、索引打分时间和选点质量。

也可以在保持 Top-16 与每 token 专家计算量不变的条件下只改变路由。把 256 个路由专家分成 64 个热点专家和 192 个其余专家。每个 token 分别以 $q$、$1-q$ 的概率进入两组，并在组内选出 16 个不同专家。设某组有 $E_g$ 个专家，被选中概率为 $q_g$，其期望独立专家数为 $E_g[1-(1-q_gk_e/E_g)^B]$。当 $B=32$、$q$ 从 25% 增到 80%，两组的专家覆盖之和从 223.54 降到 143.82，热点组 Token 分配却达到均衡值的 3.2 倍。若只看覆盖变少，会倾向认为权重搬运改善。若热点集中在少数 Rank，同步和收发瓶颈可能同时加重。实际部署应结合专家放置和流量矩阵验证这种权衡。

## Roofline 的投影对照

对 $X_{m\times k}W_{k\times n}=Y_{m\times n}$，可以独立指定三个张量的存储宽度。令 $b_W,b_X,b_Y$ 为平均每元素字节数，$Q_{\mathrm{extra}}$ 为同一存储边界额外穿越的缩放系数、转换缓冲或重读流量，则一次理想读写的算术强度为

$$
I(m)=\frac{2mkn}{b_Wkn+b_Xmk+b_Ymn+Q_{\mathrm{extra}}}.
$$

W4A16 可取 $b_W=0.5,b_X=2$，W8A8 可取 $b_W=b_X=1$。计算峰值单独选取，取决于反量化后实际使用 BF16 指令还是原生低精度计算。若已经将块缩放摊入 $b_W$ 或 $b_X$，$Q_{\mathrm{extra}}$ 只计其余流量。

以单个方形线性层 $X_{m\times 6144}W_{6144\times 6144}$ 为例。操作数按给定精度存储、输出为 BF16，假定三者各穿过 HBM 一次。用 $d=6144$、每操作数元素 $b$ bytes，可得

$$
I(m)=\frac{2md^2}{b(d^2+md)+2md}.
$$

设 HBM 为 2 TB/s，四种精度的抽象计算峰值依次为 0.5、1、1、2 PFLOP/s。FP8 含一个摊销可忽略的张量缩放因子。MXFP8 按每 32 个 8 位元素额外存 1 字节计。FP4 取每 16 个 4 位元素额外存 1 字节的教学布局，全局缩放和转换暂略。于是四种平衡点分别是 250、500、500、1000 FLOP/B。$m=32$ 时，BF16、FP8 与 FP4 的强度约为 31.7、63.0 和 111.1 FLOP/B，三者均受 HBM 上界支配。到 $m=512$，BF16、FP8、FP4 这三种精度的上界已由峰值算力决定。在下面的 Roofline 仿真中，拖动 Batch 会沿屋顶移动工作点。同一个矩阵形状可以对应不同的算术强度，因为各精度的字节数不同。面板中的方阵 GEMM 固定输入、输出为 BF16，便于单独观察权重精度的影响。也可以选 8K 历史下的 LLMSys Dense 或 MoE，比较按逻辑流量估计的整模型工作点。峰值算力与 HBM 带宽独立设置。对于整模型选项，两者是聚合预算，算子间同步、互联与 HBM 流量放大还需要另算。

[]{#sec-performance-ffn-intensity}**对照 Dense FFN 与专家上投影。** 将上面的通用公式应用于参考模型的一条 SwiGLU 输入投影。两种模型的输入宽度均为 6144。Dense 投影输出宽度为 30720，单个专家的宽度为 2176。固定输入与输出为 BF16，忽略缩放元数据与重读，并假设各张量只穿过 HBM 一次。

| 投影形状 | 输入行数 | BF16 权重 | 权重 1 byte/元素 |
| --- | ---: | ---: | ---: |
| Dense FFN 单分支 | 32 | 31.80 FLOP/byte | 63.21 FLOP/byte |
| 单专家 FFN 单分支 | 32 | 31.38 FLOP/byte | 61.55 FLOP/byte |
| 单专家 FFN 单分支 | 16 | 15.84 FLOP/byte | 31.38 FLOP/byte |

若一层有 256 个 token，每个 token 均匀选择 16 个路由专家，256 个专家平均各收到 16 行输入。单专家上投影使用表中的 16 行作形状对照，真实行数由路由决定。1 byte 权重列只折算搬运量，设备算力需要按内核实际使用的指令选择。[比较 Dense 与专家投影曲线](../../05-Models/labs/architecture-lab.html?experiment=gemm)

H100 SXM 的产品规格 [[4]](#ref-4) 给出 80 GB HBM、3.35 TB/s HBM 带宽和带结构化稀疏的 Tensor Core 峰值。将 BF16、FP8 稀疏值减半，稠密理论峰值分别约 989.5、1979 TFLOP/s，平衡点约为 295、591 FLOP/B。前面的 $m=32$ 算例仍在 HBM 段。即使达到 3.35 TB/s，FP8 的理想上界也约为 211 TFLOP/s。若同一算子的片上 L2 搬运量达到 HBM 的 8 倍，且假设 L2 可用带宽 16 TB/s，L2 对应的上界就只有 $16\times63/8\approx126$ TFLOP/s。这里 L2 流量与带宽是教学设定，示范如何用实际计数替换它们，以及瓶颈为何会随缓存与低精度计算迁移。

## 通信与拓扑算例

$$
T_{\mathrm{ring}}(p,n)\approx
2(p-1)\alpha+\frac{2(p-1)}{p}\frac{n}{B_{\mathrm{link}}}.
$$

这里 $B_{\mathrm{link}}$ 是该模型中的单向有效带宽，发送与接收可并行。推导依赖等分块、同时推进和均匀链路。机间与机内带宽不同，或者流量压在少数链路上时，应分层建模或直接用对应规模的通信曲线。对 All-to-All 来说，必须查看源到目的流量矩阵和最忙 Rank，应按实际通信过程分别计算各阶段时间。

**先找网络切面。** 取一组把通信两端分隔开的上联链路。设 $Q_{\mathrm{cut}}$ 为同一方向必须经过这些链路的字节数，$B_{\mathrm{cut}}$ 为该方向的可用总带宽，则这组流量完成的时间满足 $T\ge Q_{\mathrm{cut}}/B_{\mathrm{cut}}$。同时检查最忙发送和接收端口各自的注入或接收带宽，并取这些约束的最大值。多个独立方向应分别计数。对分为 Dispatch 和 Combine 的一次交换，还要检查两段之间的计算依赖，不能把往返字节直接代入单阶段单向带宽。

单阶段通信的平衡消息大小为 $D^*=\alpha B_{\mathrm{eff}}$。当链路为 100 GB/s、启动时间 5 µs 时，$D^*$ 为 500,000 bytes。1 KiB 消息约需 5.010 µs，256 KiB 约需 7.621 µs，4 MiB 约需 46.943 µs。对照启动项与传输项，减半启动时间主要影响小消息，加倍带宽主要影响大消息。大消息的实测曲线可能因链路共享出现多个斜率。

| 主约束 | 常见现象 | 对应检查 |
| --- | --- | --- |
| Compute Wall | 大 GEMM 或 DiT 的算术预算占主路径 | Tensor Core 指令类型与 tile 效率 |
| Memory Wall | 小 Batch Decode 或长上下文状态大量搬运 | HBM 字节、缓存命中和算术强度 |
| Communication Wall | 多节点 TP、MoE All-to-All 或策略权重同步形成暴露等待 | 每 Rank 字节、消息分段、远程比例和最慢链路 |

仿真固定全局工作量，单 Rank 计算时间 120 ms，每 Rank 梯度桶 1 GB，$\alpha=3\,\mu s$，$B_{\mathrm{link}}=100$ GB/s。假设 Rank 数翻倍可使计算时间减半，且一半计算时间与通信满足重叠依赖。$p=8$ 时，计算 15 ms，通信 17.542 ms，其中 7.5 ms 可隐藏，迭代约 25.042 ms。$p=16$ 时迭代降到 22.590 ms，设备数翻倍只缩短约 9.8% 的剩余时间。通信桶的传输量已接近每 Rank 2 GB，计算部分与供重叠的时间仍随 Rank 数缩短。

**PD 与 AF 的传输频次。** Prefill–Decode 分离在请求从 P 池迁到 D 池时交接模型状态。若预填充已经得到首 token，交接通常位于首 token 到后续生成的依赖链上。若入口等待交接后才提交首 token，也要计入 TTFT。Attention–FFN 分离则在每个分离层发送激活，再取回 FFN 输出。先忽略重叠、切块和拓扑，令 $\alpha$ 为单次启动、$B_{\mathrm{link}}$ 为单向有效带宽，则

$$
T_{\mathrm{PD}}\simeq\alpha+\frac{V_{\mathrm{state}}}{B_{\mathrm{link}}},\quad
T_{\mathrm{AF}}\simeq2N_l\left(\alpha+\frac{B_{\mathrm{act}}d\,b}{B_{\mathrm{link}}}\right).
$$

| 8K 历史，$\alpha=5\,\mu\mathrm{s}$，链路 100 GB/s | 单请求 PD 状态 | PD 理想交接 | Batch 32 每轮 AF 载荷及等待 |
| --- | ---: | ---: | ---: |
| Dense，64 层 | 708.50 MiB | 7.434 ms | 48 MiB，1.143 ms |
| MoE，48 层 | 456.00 MiB | 4.787 ms | 36 MiB，0.857 ms |

PD 计完整逻辑状态且无副本膨胀，Dense 包含 GDN 固定状态，MoE 包含 Indexer 键。AF 的激活宽 6144，BF16，每层往返合计 768 KiB，实际专家复制和本地命中另计。Dense 每轮 AF 的启动项就占 0.640 ms，同样的启动延迟在 PD 单次大块交接中只占 0.005 ms。将多个小传输合并有望降低 AF 开销，但要为分批和同步的节拍重新建模。

**超节点 MoE 的最慢 Rank。** GB200 NVL72 [[5]](#ref-5) 提供 72 GPU 互联域，规格公布每 GPU 折算的 HBM 峰值为 8 TB/s，整域 NVLink 聚合规格约 130 TB/s。教学部署从域内取 32 GPU 做 EP-32，把 256 个路由专家均分，每 Rank 每层 8 个。固定 Batch 32、BF16 原生稠密峰值 2500 TFLOP/s，假设有效单向链路 100 GB/s、每阶段启动 2 µs。这个链路值是人为设定的有效值，与整域标称值口径不同。只对路由 FFN 的工作建模，共享专家、Attention、专家输入输出缓冲与其余权重另计。若每个专家三块矩阵均驻留全层，专家 BF16 权重约 30.80 GB/Rank。

设 $A_r$ 为期望路由分配数，$U_r$ 为独立专家期望数。单专家的矩阵元素数 $W_e=3\times6144\times2176$。每个 Rank 的 $F_r=2A_rW_e$，期望权重读取 $Q_r=2U_rW_e$。输入发起端均布、只扣除同 Rank 的本地命中，按最忙接收端计算 Dispatch、按其反向计算 Combine。

| 路由配置与 Rank | $A_r$ | $U_r$ | 权重 GB | 强度 FLOP/B | 远程接收 KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 均衡，任意 Rank | 16.0 | 6.99 | 0.560 | 2.29 | 186.0 |
| 80% 热点流量，热点 Rank | 51.2 | 7.99 | 0.641 | 6.41 | 595.2 |
| 80% 热点流量，冷 Rank | 4.27 | 3.33 | 0.267 | 1.28 | 49.6 |

将 $T_{\mathrm{dispatch}}+\max_r[\max(F_r/P_r,Q_r/B_{\mathrm{HBM},r})]+T_{\mathrm{combine}}$ 作为串行阶段预算，均衡时约 77.9 µs/层，热点组集中在 8 Rank 时约 96.3 µs/层。计算使用期望负载代入公式，真实批次的最大 Rank 可能更高。热点若分摊到更多 Rank，可在基本维持批内专家覆盖总数时缩短关键路径。超节点域外若只有 25 GB/s 有效带宽，热点 Rank 同一份载荷的单向时间约 26.4 µs，域内约 8.1 µs。Wide-EP 的取舍因而要同时看权重驻留、Rank 负载、通信域和跨域参与度。

## 训练集群估算

保留参考峰值定义下的 MFU，再单独估计混合精度利用率。若 $N$ 个同类设备执行按精度或计算通路分组的 $F_d$，该组单设备峰值为 $P_d$，各组平均均衡、占用同一计算资源并在此资源上串行，则

$$
T_{\mathrm{ideal,compute}}=\sum_d\frac{F_d}{NP_d},\qquad
\eta_{\mathrm{mixed}}=\frac{T_{\mathrm{ideal,compute}}}{T_{\mathrm{step}}}.
$$

例如每设备执行 0.2 PFLOP 的 FP8 GEMM 和 0.1 PFLOP 的 BF16 GEMM，峰值分别为 1 和 0.5 PFLOP/s。理想计算时间是 0.4 s。如果完整 step 为 0.8 s，混合口径得到 50%。把全部 FLOP 都用 FP8 峰值归一化则得到 37.5%。两种分母回答不同问题，混合估计应写清分组与串并行假设。带重计算的 FLOP 也要按发生的精度归入对应项。

**从最小可部署集群扩到 10,240 卡。** 预训练的全局批量为 4,194,304 个 token，序列长度为 8192，总预算为 1T token。仓库的计算估算器按投影、LM Head、Attention、索引以及已覆盖的 GDN 路径计算一个 step，Dense 得 $1.2574\times10^{18}$ FLOPs，MoE 得 $1.0192\times10^{18}$ FLOPs。它们是已建模算子小计，GDN 分块核心的部分操作、额外重计算和优化器更新等未全部覆盖。用于分母的是按同一小计定义的假设 MFU，不从两个模型的 FLOPs 推测其能力。设每设备参考 FP8 峰值 2 PFLOP/s，128 卡作为假设已通过容量和执行验收的最小集群，有效训练时间比例取 92%。若相同负载从 128、1024 到 10,240 卡，稳态 MFU 分别取 55%、50%、45%，则

$$
T_{\mathrm{step}}=\frac{F_{\mathrm{step}}}{N P_{\mathrm{card}}\mathrm{MFU}},\quad
X_{\mathrm{wall}}=0.92\frac{4{,}194{,}304}{T_{\mathrm{step}}}.
$$

| 模型 | 设备 | Step Time | 稳态 M token/s | 墙钟 M token/s | 1T 墙钟天数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 128 | 8.930 s | 0.470 | 0.432 | 26.79 |
| Dense | 1,024 | 1.228 s | 3.416 | 3.143 | 3.68 |
| Dense | 10,240 | 136.44 ms | 30.742 | 28.283 | 0.409 |
| MoE | 128 | 7.238 s | 0.579 | 0.533 | 21.71 |
| MoE | 1,024 | 995.27 ms | 4.214 | 3.877 | 2.99 |
| MoE | 10,240 | 110.59 ms | 37.928 | 34.894 | 0.332 |

128 卡到万卡的相对强扩展效率为 $45/55\approx81.8\%$，是所选 MFU 假设的结果。若 Dense 的 136.44 ms 稳态 step 在另一个分解中拆成 100 ms 计算、可完全压进计算窗口的 26 ms 梯度传输和其他耗时，那么剩余 36.44 ms 仍需由时间线中的暴露等待、输入或调度解释。若跨域拥塞使其中 12 ms 通信移出重叠窗口，应将完整 step 更新到约 148.44 ms，对应约 28.26M 稳态 token/s，再重新计算 MFU。这个反事实将通信放回关键路径，避免先用包含等待的 MFU 计算步时，又把同一段通信加一次。真实方案还要验证并行映射、Rank 间梯度流量、全局 Batch 与检查点恢复耗时。

## 排队与服务部署

先令服务台一次只处理一个完整请求。Poisson 到达率为 $\lambda$，服务时间 $S$ 独立同分布，按先到先服务。稳态要求 $\rho=\lambda\mathbb E[S]<1$。M/G/1 的 Pollaczek–Khinchine 均值公式 [[17]](#ref-17) 可用残余服务时间解释。一个长服务占据的时间更长，随机到达更容易落在长服务中。时长为 $s$ 的服务期间，残余时间从 $s$ 降到 0，对时间作积分的面积为 $s^2/2$。新请求要等当前剩余工作和队列里已有任务。到达看到的平均剩余服务量为 $\lambda\mathbb E[S^2]/2$，队列中已有任务的平均工作量为 $\lambda W_q\mathbb E[S]=\rho W_q$，于是

$$
W_q = \frac{\lambda\mathbb E[S^2]}{2(1-\rho)}
    = \frac{\rho\,\mathbb E[S](1+\mathrm{CV}^2)}{2(1-\rho)} .
$$

固定均值 40 ms、变异系数 CV 为 1，负载率从 50% 增至 80%、95%，平均等待从 40 ms 增至 160、760 ms。CV 为 2 时，80% 负载的平均等待为 400 ms。同负载率下，服务时间波动更大，平均等待也更长。M/G/1 的服务时间独立于队列状态。连续批处理的服务时间会随活跃槽位、Prefill 干扰及历史长度改变，所以接下来改用逐轮模拟估计尾延迟。

在同一仿真轨迹上，可将缓存约束直接加到接入策略中。新请求按 $S_{\mathrm{prompt}}+N_{\mathrm{output}}-1$ 预留历史位置，若队头暂时无法容纳便等待，维持 FCFS。32 槽、32 请求/s 下，GQA KV 预算 1、2、4 GiB 时，P99 TTFT 分别约 715、299、195 ms，达标率 52.9%、97.1%、100%。实际峰值 GQA KV 约 0.98、1.98、2.35 GiB。1 GiB 预算下，单 GPU 教学模型输出约 587 token/s，达标输出只有 305 token/s。按相同窗口统计，该点的 P99 TPOT 为 31.0 ms，P99 ITL 为 53.0 ms。前者按请求等权平均，后者按间隔计样本，一次被 Prefill 打断的长停顿可以在 ITL 中更明显。按 4 GiB 预算，每 GPU 约 626 token/s，P99 TPOT 和 ITL 则为 49.0 和 78.6 ms。

**千卡资源配比。** 对 1,024 GPU 的 MoE PD 部署，假设两个池都用 8 GPU 为资源分配粒度，每组 P、D 的容量已经在目标长度分布上分别校准为 80、30 请求/s。256 卡用于 P、768 卡用于 D，可分别处理 2,560 与 2,880 请求/s。将 24 卡由 D 调给 P，容量变为 2,800 与 2,790 请求/s。仅增加 P 的资源缓解了原有计算约束，但下面的链路上限会让两种配比达到相同的理论请求率。从表中的每请求 456 MiB 交接推算，2,790 请求/s 需要约 1.334 TB/s 单向跨池聚合有效带宽，倘若该割只有 1 TB/s，理论上限将收紧至约 2,091 请求/s，尚未扣除拥塞、排队、通信开销和 SLO 失败。对于 AF，可用每轮经过分离层的激活数核算链路占用，将往返串行延迟加到 Token 关键路径，再验证 TPOT。P、D、AF 的计算与链路预算都通过后，仍由实际达标 token 数除以总 GPU 时间确定单位 GPU Goodput。

## 集群功耗与单价

**从千卡吞吐换算能效和 TCO。** 另取一个 1,024 GPU 的教学容量点。每卡输出 1000 token/s，达标请求贡献 85% 的输出 token。每卡分摊 IT 平均功耗 1 kW，PUE 为 1.2，全包成本为 \$3/卡时。于是集群输出 1.024M token/s、Token Goodput 0.8704M/s、设施功耗 1.2288 MW。以设施为边界，输出能效为 0.833 token/J，达标输出能效降为 0.708 token/J。每百万输出 token 成本为 \$0.833，换成每百万达标 token 则为 \$0.980。此处 85% 是 token 加权达成率，不能替代请求数口径。全包成本只计一次，PUE 用于将 IT 功耗换算到设施边界。

### 参考与引用

以下资料提供性能边界、训练与推理指标以及工程基准的原始定义。

1. []{#ref-1}**官方文档** NVIDIA Transformer Engine，[Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)
2. []{#ref-2}**原始论文** Samuel Williams、Andrew Waterman、David Patterson，[Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures](https://escholarship.org/content/qt78h8v7mr/qt78h8v7mr.pdf#page=2)，2009
3. []{#ref-3}**官方文档** NVIDIA，[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline)
4. []{#ref-4}**官方规格** NVIDIA，[H100 GPU Specifications](https://www.nvidia.com/en-us/data-center/h100/#specifications)
5. []{#ref-5}**官方规格** NVIDIA，[GB200 NVL72 Specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/#specifications)
6. []{#ref-6}**原始论文** Gene M. Amdahl，[Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities](https://www.cs.cmu.edu/~18742/papers/Amdahl1967.pdf)，AFIPS，1967
7. []{#ref-7}**原始论文** John D. C. Little，[A Proof for the Queuing Formula: L = λW](https://doi.org/10.1287/opre.9.3.383)，Operations Research，1961
8. []{#ref-8}**原始论文** Aakanksha Chowdhery 等，[PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)，2022
9. []{#ref-9}**官方基准** MLCommons，[MLCommons MLPerf Training Benchmark](https://mlcommons.org/benchmarks/training/)
10. []{#ref-10}**原始论文** Musa Cim 等，[Pretraining large language models with MXFP4 on Native FP4 Hardware](https://arxiv.org/html/2605.09825v4)，2026
11. []{#ref-11}**官方文档** verl，[Training Configuration Parameters and Metrics Description](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.html)
12. []{#ref-12}**官方基准** MLCommons，[MLPerf Training v6.1: First LLM Post-Training Benchmark](https://mlcommons.org/2026/09/mlperf-training-llm-post-training/)
13. []{#ref-13}**官方文档** NVIDIA AIPerf，[AIPerf Metrics Reference](https://docs.nvidia.com/aiperf/dev/reference/ai-perf-metrics-reference)
14. []{#ref-14}**原始论文** Yinmin Zhong 等，[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/html/2401.09670)，OSDI 2024
15. []{#ref-15}**官方规范** MLCommons，[MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
16. []{#ref-16}**官方文档** vLLM Speculators，[Throughput vs. Interactivity](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/tutorials/throughput_interactivity/)
17. []{#ref-17}**教材** Richard C. Larson、Amedeo R. Odoni，[Urban Operations Research §4.7 The M/G/1 Queueing System](https://www.mit.edu/course/other/urban_or_book/www/book/chapter4/4.7.html)
