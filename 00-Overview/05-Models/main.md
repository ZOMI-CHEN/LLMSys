<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.5 参考大模型 (DONE)

<style>
@page { margin: 14mm 15mm; }
@media print {
  iframe[src^="images/reference-model-lab.html"], #quarto-sidebar, #quarto-margin-sidebar { display: none !important; }
  #quarto-content { display: block !important; }
  #quarto-document-content { width: auto !important; max-width: none !important; margin: 0 !important; }
  .quarto-figure { break-inside: avoid; }
}
</style>

一个约有 500B 参数的 MoE 模型，每生成一个 token，按公共权重和所选专家的权重计算，激活参数约为 40B。把同一段长提示词交给它和 50B Dense 模型，哪个能更快生成下一个 token？如果几十个请求一起执行，这些请求选中的专家又不完全相同，结果会不会变？

前面的[性能建模](../04-Performance/section.qmd)给出了计算量、存储量和通信量的计数办法。要回答这些具体问题，还需要知道模型怎样保存历史、每个 token 经过哪些层，以及系统同时处理多少请求。本书选择 LLMSys-50B 和 LLMSys-500B-A40 作为面向 2028 年计算需求的假想参考模型。后续章节可以固定模型和请求，只改变所研究的算法、硬件或调度办法。

@fig-ref-family 展示了两个 Backbone 的共用接口。图像、音频和视频先由编码器转成 LLM 可以使用的特征。若任务需要输出语音、视频或动作，再由专门的生成模块处理。

![两个参考 Backbone 与语言、多模态、视频生成及世界模型的关系](images/reference-family.png){#fig-ref-family}

| 参考模型 | 组成 | 主要分析对象 |
| --- | --- | --- |
| LLMSys-50B | Dense Backbone | 混合 Attention、稠密矩阵与运行状态 |
| LLMSys-500B-A40 | MoE Backbone | 按 token 选择专家、稀疏 Attention 与路由通信 |
| LLMSys-Omni | Backbone、模态编码器和输出模块 | 视觉与音频特征如何进入语言序列 |
| LLMSys-Video | 语言条件、视频生成网络和 Decoder | 时空序列长度与反复评估的计算量 |
| LLMSys-World | 观测编码、未来状态预测与动作生成 | 候选推演、动作执行与环境反馈 |

50B 和 500B-A40 指 Backbone 的规模，B 表示十亿。条件记忆表与多模态扩展分别计入容量。

## Transformer 的统一结构

读到「开发人员把模型装入服务器，然后启动了它」时，只看最后一个「它」很难判断所指。模型需要结合句中较早出现的词，才能更新当前位置的表示。Attention 承担这种位置之间的信息交互。结合上下文后，每个位置还要继续加工自己的特征，这一步由 FFN 完成。

两种参考模型都包含这两类计算，具体实现可以不同。位置之间的信息交互称为 **Sequence Mixer**。它可以直接查阅历史位置，也可以通过随 token 更新的状态保存历史信息。每个位置上的特征变换称为 **Channel Mixer**。同一组 FFN 可以处理所有 token，也可以为每个 token 选出几组不同的 FFN。

每个 Transformer block 接收形状为 $[B,S,d]$ 的隐藏状态。$B$ 是序列数，$S$ 是序列长度，$d$ 是每个位置的特征维数。每个模块先接收经过 RMSNorm 归一化的输入，再把计算结果加回归一化前的残差流。跨层传递的这条路径称为 Residual Stream。设 $x_\ell$ 为第 $\ell$ 层输入，$u_\ell$ 为第一次残差相加后的结果。

$$
\begin{aligned}
u_\ell &= x_\ell + \operatorname{SeqMix}_\ell(\operatorname{RMSNorm}_{\ell,1}(x_\ell)),\\
x_{\ell+1} &= u_\ell + \operatorname{ChannelMix}_\ell(\operatorname{RMSNorm}_{\ell,2}(u_\ell)).
\end{aligned}
$$

沿着残差流，隐藏状态保持相同的形状。经过最后一层后，LM Head 根据隐藏状态为词表中的每个候选 token 计算采样前的分数，即 logits。推理读入一整段提示词时，通常只计算末位置的 logits 来生成首个 token。训练可以在多个位置计算监督信号，因此词表投影的计算量取决于实际需要 logits 的位置数。

两种模型的 FFN 都采用 SwiGLU。它使用两张 $[d,f]$ 的升维矩阵，其中一条分支控制另一条分支的特征强度，再用一张 $[f,d]$ 的矩阵映射回原来的宽度。三张矩阵共有 $3df$ 个权重。参数量由矩阵形状确定，执行时一次乘加计为 2 FLOPs。[第 2.1 节](../../01-Foundations/01-Models/01-Transformer/section.qmd)给出完整的 Transformer 前向过程。

## Dense 与 MoE 参考模型

两个 Backbone 都使用 $d=6144$。下面分别看 Dense 如何控制长序列缓存、MoE 如何限制每个 token 访问的历史和执行的专家数。

### Dense 混合架构

LLMSys-50B 的 FFN 对所有 token 使用同一组权重。它的主要变化发生在 Attention 侧。传统的自回归 Attention 保留历史位置的 Key 和 Value。当前 Query 为历史 Key 打分，再根据分数汇总相应的 Value。只要还要访问这些位置，就要保存这部分历史状态，也就是 KV Cache。

Dense 将 64 层分为 16 组，每组 3 层 GDN 和 1 层 Gated GQA。GDN 用固定大小的递归状态保存已经读过的信息。处理下一个 token 时，会读取并更新这份状态，因此无需为每个历史位置单独保存 KV。短卷积另外保存最近几个位置的特征。

Gated GQA 保留可按位置访问的 KV Cache。32 个 Query 头分成 4 组，每组共享一对 KV 头。门控根据当前输入调节 Attention 输出。@fig-ref-dense 右侧画出了两种状态。16 层 GQA 的 K 和 V 各为 $[B,S,4,256]$，48 层 GDN 各维护 $[B,64,128,128]$ 的递归状态与 $[B,12288,4]$ 的短卷积状态。长请求只会扩大前一条分支的缓存。混合布局可参照 Qwen3.8-Next 报告 [[1]](#ref-1) 的 §2.1，递归更新在[第 2.5 节](../../01-Foundations/01-Models/05-LinearAttention/section.qmd)展开。

![Dense 的残差流与两种历史状态。右侧分别是随长度增长的 KV 和定长 GDN 状态](images/reference-dense.png){#fig-ref-dense}

FFN 每层有 $3\times6144\times30\,720=566\,231\,040$ 个权重。GDN 和 Gated GQA 的每层参数分别为 $A=176\,996\,608$ 和 $G=163\,578\,368$，前者计入卷积、门控和状态更新所需参数，后者计入 Q/K/V、输出、输出门控和 Q/K 归一化。仅 Gated GQA 的矩阵项可由三个宽为 $32\times256$ 的投影和两个宽为 $4\times256$ 的投影直接复算。再加上两张词表矩阵、RMSNorm 和条件记忆的融合投影，有

$$
N_{\mathrm D}
=2Vd+48A+16G+64(3df+2d)+d+2048d
=50\,416\,609\,280.
$$

Dense FFN 占约 36.24B，是最大的权重项。增加上下文长度不改变这些矩阵的形状，但会让全局 Attention 访问更多历史位置。模型权重主要集中在 FFN。处理长请求时，Attention 读取历史状态以及处理这些数据，也可能耗费大量时间。

### MoE 稀疏架构

LLMSys-500B-A40 先压缩每个历史位置的存储，再限制主 Attention 读取的位置数。MLA 把可以用于构造各头 Key 和 Value 的信息保存为 512 维向量，另存 64 维带旋转位置编码的 Key。每个历史位置仍有一条记录，只是供不同 Attention 头共用的表示比展开后的 K 和 V 窄。

在此基础上，DSA 通过 Indexer 筛选访问位置。Indexer 先对历史位置做轻量打分，再将分数较高的至多 2048 个位置交给主 Attention。@fig-ref-moe 的虚线表示索引复用。每四层只计算一次位置索引，后面三层沿用选中的位置。主 Attention 依然读取本层保存的数据。GLM-5.3 配置 [[2]](#ref-2) 提供了共享索引的实现参照，[第 2.4 节](../../01-Foundations/01-Models/04-AttentionVariants/section.qmd)进一步比较各类机制。

![MoE Backbone 的历史读取、位置索引复用与专家数据流](images/reference-moe.png){#fig-ref-moe}

FFN 侧的每个专家是一组独立的 SwiGLU 权重。Router 给 256 个路由专家打分，每个 token 只执行选中的 16 个（Top-16）以及一个始终启用的共享专家。这样可以扩大整层的权重规模，同时控制每个 token 需要执行的 FFN 数量。

路由分数的形状是 $[B,S,256]$，选出的索引为 $[B,S,16]$。第 $i$ 个专家如果分到 $T_i$ 个 token，就组成 $[T_i,6144]$ 的输入，并升维得到 $[T_i,2176]$ 的中间结果。每个专家只处理自己收到的 token。算完后，系统按原 token 位置把各专家的输出加权合并。[第 2.6 节](../../01-Foundations/01-Models/06-MoE/section.qmd)讨论路由和负载均衡。

单专家参数量 $X=3de=40\,108\,032$。设 $P=6\,612\,268\,032$ 为非专家部分，包含两张词表矩阵、48 层 MLA、12 个 Indexer、Router、归一化和条件记忆投影。每层保存 257 个专家，每个 token 在该层执行其中 17 个，得到

$$
\begin{aligned}
N_{\mathrm M}&=P+48\cdot257X=501\,384\,950\,784,\\
N_{\mathrm M,active}&=P+48\cdot17X=39\,340\,422\,144.
\end{aligned}
$$

@fig-ref-activation 中深色的 16 格表示单个 token 选中的路由专家。激活参数包括这些专家、共享专家以及每个 token 共用的部分。按照本书的比较口径，输入 Embedding 矩阵完整计入公共部分。真正执行时，输入 Embedding 只查 token ID 对应的一行，LM Head 也只在需要 logits 的位置运行。计算矩阵 FLOPs 时，应使用这些实际执行的形状。

![MoE 总参数、单 token 激活参数，以及一层中选中的 16 个路由专家](images/reference-moe-activation.png){#fig-ref-activation}

### Backbone 规格对照

| 属性 | LLMSys-50B | LLMSys-500B-A40 |
| --- | ---: | ---: |
| Transformer 层数、宽度 | 64 层，6144 | 48 层，6144 |
| 词表大小 $V$ | 248,320 | 131,072 |
| 序列交互 | 48 层 GDN、16 层 Gated GQA | 48 层 DSA，每四层共用一组索引位置 |
| FFN | SwiGLU 宽度 30,720 | 专家宽度 2176，256 个路由专家取 16，另有 1 个共享专家 |
| Embedding 与 LM Head | 独立矩阵 | 独立矩阵 |
| 设计上下文 | 256K | 1M |
| Backbone 总参数（含 N-gram 投影） | 50.4166B | 501.3850B |
| 单 token 激活参数 | 50.4166B | 39.3404B |
| 激活比例 | 100% | 7.85% |
| BF16 Backbone 权重 | 100.833 GB | 1002.770 GB |
| 独立 N-gram 表 | 80B 参数 | 80B 参数 |
| BF16 历史缓存每 token 增量 | 64 KiB | 57 KiB |
| 每序列固定状态 | 196.5 MiB | 无单列固定状态 |
| FFN 矩阵执行 | Dense GEMM | 按专家分组的矩阵乘，可用 Grouped GEMM |
| 跨设备专家路由 | 不涉及 | 专家分布在不同设备时发生 |

K 表示 $2^{10}$，上下文 1M 表示 $2^{20}$。每层有两个 RMSNorm，末尾另有一个。表中的逻辑容量未计分页、量化元数据、工作区或额外实现状态。

MoE 要加载全部专家，Backbone 权重约为 Dense 的十倍。每个 token 只经过部分专家，激活规模反而更小。每增加一个历史 token，缓存要多占多少空间，取决于哪些层保留历史，以及每层为这个 token 保存多少特征。同一轮能复用多少专家权重，则取决于 Decode 的 batch 大小和路由结果。

## 条件记忆与运行状态

专家路由决定用哪些专家的权重做矩阵乘。条件记忆根据当前位置和此前的几个 token ID 算出表地址，取回对应的特征，再加到 Backbone 的隐藏状态中。

两个 Backbone 各有 4 张表。当前及之前的 token ID 构成 2-gram 和 3-gram，各使用两张表。每张表有 39,062,500 行、每行 512 个元素。序列开头缺少历史 ID 时使用固定边界标记。哈希地址由离散 token ID 决定，进入第一个 block 前就已知，查表可以和这个 block 的计算重叠。

在 @fig-ref-memory 中，查到的四行拼成 2048 维，乘 $W_m\in\mathbb R^{2048\times6144}$，再与第一个 block 的输出相加，作为第二个 block 的输入。Engram [[3]](#ref-3) 的 §2 介绍了条件查表的设计背景。

![四张 N-gram 表沿因果顺序查找、拼接和投影，在第 2 个 block 输入端相加](images/reference-memory.png){#fig-ref-memory}

整个表有 80B 个参数，BF16 权重占 160 GB。一个 token 只读取四行，有效数据量为 4096 字节。融合投影需要 $2\times2048\times6144$ FLOPs。表默认放在主机内存，预取、重复地址和缓存命中会改变实际传输量。专家执行的主要成本来自矩阵乘、权重读取与跨设备交换。条件查表的主要成本则是按地址从大表读取少量数据。

[]{#sec-reference-ngram-sensitivity}**增加行数与加宽行。** 令 $m$ 为表数、$R$ 为每表行数、$w$ 为行宽、$b_e$ 为每元素字节、$d$ 为主干隐藏宽度。假定每 token 每表查一行，则

$$
C_{\mathrm{table}}=mRw b_e,\qquad
Q_{\mathrm{lookup}}=mw b_e,\qquad
F_{\mathrm{proj}}\simeq 2mwd.
$$

后两项按每 token 计。参考模型以 BF16 存表，查表有效载荷为 4096 bytes，融合投影约为 25.166 MFLOP。只将行数翻倍，或只将行宽翻倍，都会将总容量增至 320 GB。只增加行数时，每个 token 读取的字节数和投影计算量保持不变。行宽翻倍时，两者分别增至 8192 bytes 和约 50.332 MFLOP。

若设备端查表缓存的字节命中率为 $h$，每 token 需要从主机补 $(1-h)mw b_e$ 个有效字节。以基线 BF16 表和 75% 命中率为例，缺失行对应 1024 bytes/token。缓存行、重复地址、预取粒度、NUMA 路径和总线请求开销会改变物理流量，命中率也要根据访问轨迹估计。[比较 N-gram 扩容曲线](images/architecture-lab.html?experiment=lookup&metric=bytes)

权重和记忆表加载后可以服务许多请求。KV Cache、索引键和递归状态则隶属于各个请求。Prefill 建立这些状态，Decode 逐 token 更新，请求结束后释放。

| 对象 | 生命周期 | 容量的主要变量 |
| --- | --- | --- |
| Backbone 权重 | 随模型实例加载 | 参数量、存储精度、分片与副本 |
| N-gram 表 | 随模型实例加载，单 token 读取少数行 | 桶数、行宽、精度与存储介质 |
| GQA KV 或 MLA 主 KV | 随请求历史追加 | 层数、历史长度、每位置宽度 |
| DSA 索引键 | 随请求历史追加 | 索引组数、序列长度、键宽 |
| GDN 递归与短卷积状态 | 每序列分配，随 token 更新 | GDN 层数、状态形状与精度 |

令 $S$ 为当前历史长度。按 BF16 保存 KV、Indexer key 和短卷积状态，按 FP32 保存递归状态，对单序列有

$$
\begin{aligned}
M_{\mathrm D}(S)
 &=\underbrace{16\cdot2\cdot4\cdot256\cdot2S}_{\mathrm{Gated\ GQA\ KV}}
 +\underbrace{48\cdot64\cdot128^2\cdot4}_{\mathrm{recurrent}}
 +\underbrace{48\cdot12288\cdot4\cdot2}_{\mathrm{conv}}
 =65\,536S+206\,045\,184,\\
M_{\mathrm M}(S)
 &=\underbrace{48\cdot(512+64)\cdot2S}_{\mathrm{main\ KV}}
 +\underbrace{12\cdot128\cdot2S}_{\mathrm{index\ keys}}
 =58\,368S .
\end{aligned}
$$

结果单位为字节。请求很短时，Dense 也要为 GDN 的定长状态留出显存。上下文越长，两种模型的缓存容量差异就越取决于每个历史 token 需要保存多少字节。DSA 的 2048 个选中位置约束的是一次主 Attention 的读取范围，每个原始位置仍要保存在缓存里。全 Gated GQA 对照把 48 个 GDN 层换成和其余 16 层形状相同的 Gated GQA。四种结构可以按以下方式比较。

| 结构 | 保存的历史 | 影响每步访问的机制 |
| --- | --- | --- |
| 全 Gated GQA | 64 层均按原始 token 保存分组 KV | 各层访问完整可见历史 |
| Dense Hybrid | 16 层保存分组 KV，48 层保存固定大小的递归和短卷积状态 | Gated GQA 访问显式历史，GDN 读取并更新定长状态 |
| MoE DSA | MLA 压缩每个位置的特征宽度，仍逐位置保存主 KV。索引键由四层分组共享 | Indexer 扫描全部可见位置，主 Attention 只访问筛出的最多 2048 个位置 |
| V4-style | 局部窗口与按序列分组压缩的历史并存。CSA 还保存压缩位置的索引键 | SWA 访问局部窗口，CSA 稀疏读取压缩历史，HCA 访问全部可见压缩历史 |

V4-style 沿用 Model Spec V1.2 的独立容量案例。48 层都保存最近 128 个位置的滑窗，其中 2 层只执行 SWA。23 个 CSA 层每 4 个位置形成一个压缩 KV，用宽 128 的索引键筛选最多 512 个压缩位置。另 23 个 HCA 层每 128 个位置形成一个压缩 KV。共享 KV 的宽度为 512。乘以每元素字节数 $b$ 后，单序列的逻辑容量是

$$
M_{\mathrm{V4}}(S)=b\left[
48\min(S,128)\cdot512
+23\left\lfloor S/4\right\rfloor(512+128)
+23\left\lfloor S/128\right\rfloor\cdot512
\right].
$$

这个公式计入已经形成的压缩条目和滑窗，压缩器工作状态另计。压缩特征宽度、缩短所存序列、减少某一步访问的位置、维护定长状态，各自会改变存储或读取开销。专门压缩 Indexer（如 QSA）的设计还可以单独改变索引成本。V4 架构资料 [[4]](#ref-4) 给出了 SWA、CSA 和 HCA 的实现背景。

## 多模态理解与生成

接入图像、语音或视频时，先把输入转成 Backbone 可以处理的向量。各模态得到这些向量的方式不同，输出也要由对应的模块生成。

### 多模态理解与语音交互

给 LLM 输入一张图像时，首先要把像素变成与词嵌入同宽的向量。Vision Encoder 把画面切成 patch，提取各块特征。Vision Projector 合并相邻位置的特征，再投影到 Backbone 的输入维度。视频与图像可以复用逐帧编码器，再用时序模块处理帧与帧之间的关系。Audio Encoder 则把声学特征转为一组能与文本一起使用的向量。

@fig-ref-omni 上半部分显示图像、视频、音频与文本如何汇入 Backbone，下半部分显示输出由哪些模块处理。Qwen2.5-Omni 报告 [[5]](#ref-5) 中的感知、位置编码和流式输出提供了实现参照。

![Omni 的模态编码、交错序列和输出支路](images/reference-omni.png){#fig-ref-omni}

| 模块 | Omni 教学配置 | 参数小计 |
| --- | --- | ---: |
| Vision Encoder | 32 层，宽 2048，16 头，14×14 patch | 2.149B |
| 视频时序模块 | 复用逐帧 Vision Encoder，另用 16 层、宽 2048、16 头处理时间信息。W09 采样 32 帧，默认不再做时间合并，采样帧率由任务决定 | 1.074B |
| Vision Projector | 拼接 2×2 个位置后做 $8192\to4096\to6144$ 投影 | 58.72M |
| Audio Encoder 与投影 | 80 维 Mel 频谱，每两帧拼接。24 层、宽 1536、12 头，映射到 6144。输入帧率由前端决定 | 编码器 906.29M，投影 9.44M |
| Audio Talker 与条件投影 | 自回归音频模型，28 层、宽 3072、24 个 Query 头、8 个 KV 头，音频词表 8192。W10 接口预算为 50 token/s | Talker 2.844B，条件投影 18.87M |
| Codec Decoder、独立图像生成器 | 仅定义输出接口，结构与参数未定 | — |
| 已定义 Omni 模块合计 | Backbone、独立视频生成器和未定模块另计 | 7.060B |

以 W09 为例，$224\times448$ 的一帧切成 $14\times14$ 的图块，有 $16\times32$ 个位置。32 帧合计 16,384 个视觉 patch。每四个空间位置合并成一个后，4096 个视觉 token 与 256 个文本 token 合并为 4352 个 Prefill token。@fig-ref-omni-count 标出了文本加入的位置。

![32 帧的视觉序列和 256 个文本 token 如何组成 4352 个 Prefill token](images/reference-prefill.png){#fig-ref-omni-count}

这里省略特殊 token。合并后的视觉位置仍有时间、高度和宽度坐标。Omni 为整个交错序列传入形状为 $[B,S,3]$ 的位置坐标。文本位置的三个坐标同步递增，图像和视频使用合并后的空间网格及帧坐标，音频使用编码后的时间位置并在三轴复用。旋转频段如何分给各轴，以及音频和视频时间如何对齐，由具体实现决定。

连续视觉或音频特征没有离散文本 ID。W09 对整条混合序列关闭 N-gram，文本位置也跳过查表及融合投影。纯文本按标准 Backbone 规格启用 N-gram。

如果在视觉编码后把每两帧合并为一帧的特征，Vision Encoder 仍处理 16,384 个 patch。进入 Backbone 的长度却降到 2304。全局因果 Attention 的位置配对数约为合并前的 28%。这个比例只解释语言阶段能省下哪部分计算。

<iframe title="多模态 Prefill 仿真" src="images/reference-model-lab.html?view=omni" loading="lazy" style="width:100%;height:460px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开多模态 Prefill 仿真](images/reference-model-lab.html?view=omni)

语音输出先由 Audio Talker 使用 Backbone 的输出特征，自回归生成音频 token。Codec Decoder 再把这些 token 还原为波形。流式部署需要同时维护语言生成和音频输出的进度。W10 中的 token 速率给出的是接口负载。

### 视频生成模型

生成视频时，Backbone 编码提示词，接口向 DiT 提供 256 个宽度为 6144 的语义向量。每个条件分支只做一次条件投影。投影的输出在每轮评估开始时与当前视频 token 拼接，随后参与本轮所有 DiT block 的联合 Attention。下一轮更新的是视频 latent，语义条件仍取自该分支的投影结果。

视频本身在压缩后的时空网格上生成，网格中的连续特征称为视频 latent。DiT 多轮更新这个网格，最后由 Video VAE 的 Decoder 还原成视频帧。DiT [[6]](#ref-6) 提供了在 latent 上使用 Transformer 的计算框架。看 @fig-ref-video 右侧的反馈箭头，同一个网格会参与每一轮评估。生成目标和求解方法见[第 2.8 节](../../01-Foundations/01-Models/08-Diffusion/section.qmd)。

| 组成 | W11 教学配置 |
| --- | --- |
| Video DiT | 40 层，宽 6144，48 个 Attention 头，SwiGLU 中间宽度 18,432 |
| 条件融合 | 256 个语义 token 和视频 token 拼为联合序列，使用全局时空 Attention。时间步特征由两层线性层生成 |
| Video VAE 接口 | latent 16 通道，时空压缩 $(4,8,8)$，latent patch $(1,2,2)$。仅定义接口，VAE 权重与计算另计 |
| 默认负载 | 1280×720、24 fps、5 秒，30 次 DiT 评估，单条件分支 |
| 已定义 DiT 与附加投影 | 19.743873024B 参数，VAE 与 Backbone 另计 |

时空编码按各轴补齐，设原始尺寸为 $(T,H,W)$、VAE 压缩倍数为 $(c_t,c_h,c_w)$、latent patch 尺寸为 $(p_t,p_h,p_w)$，视频 token 数为

$$
N_v=\left\lceil\frac{T}{c_t p_t}\right\rceil
    \left\lceil\frac{H}{c_h p_h}\right\rceil
    \left\lceil\frac{W}{c_w p_w}\right\rceil .
$$

![Video DiT 联合视觉 latent 与语义条件，迭代更新视频 latent 后交给 VAE decode](images/reference-video.png){#fig-ref-video}

720p、5 秒、24 fps 给出 120 帧。经过压缩和 patch 切分，视频序列长 $N_v=30\times45\times80=108\,000$。加上 $C=256$ 个条件位置，每轮联合处理 $N=N_v+C=108\,256$ 个位置。设 $L_v=40$、$d_v=6144$、$f_v=18\,432$，则核心矩阵有 $P_v=L_v(4d_v^2+3d_vf_v)$ 个权重。矩阵投影随 $N$ 线性增长，Attention 在每对位置之间计算分数并汇总特征，因而包含 $N^2$。

下表来自 W11 统一估算器。$R=30$ 为评估次数，$p=16\times1\times2\times2=64$ 为 latent patch 宽度，$d_b=6144$ 为条件 Backbone 宽度。

| 计算项 | W11 计数 | FLOPs |
| --- | --- | ---: |
| 逐位置投影与 FFN | $2RNP_v$ | $1.2749965\times10^{17}$ |
| 全局时空 Attention 配对 | $4RL_vd_vN^2$ | $3.4561803\times10^{17}$ |
| latent patch 输入与输出投影 | $4RN_vpd_v$ | $5.09608\times10^{12}$ |
| 时间步两层线性投影 | $4Rd_v^2$ | $4.52985\times10^{9}$ |
| 条件投影，每条件分支只做一次 | $2Cd_bd_v$ | $1.93274\times10^{10}$ |
| **合计** | 单样本、单条件分支 | **473.123 PFLOPs** |

@fig-ref-video-scaling 固定分辨率、帧率和评估次数，只增加时长。视频从 5 秒延长到 10 秒时，序列长度接近翻倍，Attention 的配对计算则接近四倍。总量还包括逐位置的线性项，所以增幅略低于四倍。表和曲线均未计 Backbone、VAE encode 和 decode、softmax、额外求解评估或运行时开销。

![固定 720p、24 fps 和 30 次评估时，DiT 解析计算量随视频时长的变化](images/reference-video-scaling.svg){#fig-ref-video-scaling}

<iframe title="视频 DiT 计算负载仿真" src="images/reference-model-lab.html?view=video" loading="lazy" style="width:100%;height:490px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开视频 DiT 仿真](images/reference-model-lab.html?view=video)

### 世界模型与动作生成

视频生成的目标是得到画面。在控制任务中，世界模型的预测还可以用于选择动作。动作执行后，环境会返回新观测。例如，机械臂要从桌面拾取物体，可以根据当前图像、已有动作和任务指令推演几条动作序列。执行其中一小段后，新观测便会反映机械臂、物体和环境实际发生的变化。@fig-ref-world 底部的箭头表示从动作回到观测的反馈路径。

![世界模型的观测、状态预测、动作输出和环境反馈](images/reference-world.png){#fig-ref-world}

世界模型的状态预测模块可以直接预测 latent 中的未来状态，也可以用视频网络生成未来观测。前者给规划模块提供状态特征，后者还要处理时空网格。V-JEPA 2 [[7]](#ref-7) 展示了潜状态预测用于规划的实例，[第 2.11 节](../../01-Foundations/01-Models/11-WorldModels/section.qmd)介绍动作与环境的闭环。

| 模块 | 教学配置 | 已定义参数 |
| --- | --- | ---: |
| World Dynamics | 16 层、宽 2048、16 头，状态 1024 维，独立的未来状态预测 Step 尚未固定 | 约 1.091B，含状态和条件投影 |
| Action Head | 12 层、宽 1024、8 头，动作 32 维，每次输出 16 步，评估次数未定 | 约 209.8M，含动作、条件及时间步投影 |
| 观测与推演 | W12 输入 1024 个观测 token。8 条候选、每条 16 步用于教学推演 | 环境与观测编码单列 |
| 视频动力学变体 | 用 Video DiT 推演未来帧，作为潜状态预测器的替代方案 | 按视频模块核算 |

W12 的一个动作块含 $16\times32=512$ 个值。若一轮评估 8 条候选，就要处理 128 个候选步，即使实际只提交第一步。闭环耗时还取决于候选能否合批、动作头需要执行几次，以及环境返回新观测的速度。

## 参考工作负载与系统成本

模型规格决定每层做哪些计算，工作负载决定这些计算要做多少次、要为多少序列保留状态。W01–W12 固定了常用的比较条件。视频、语音和动作场景也能按这些条件估算，尚未定型的模块只给出接口，相关开销单列。

| ID | 工作负载 | 规模与计数口径 |
| --- | --- | --- |
| W01 | 预训练 | 8K 序列，全局 batch 4,194,304 token，以 1T 训练 token 归一化 |
| W02 | 长上下文训练 | 128K 序列，示例 microbatch 为 1 |
| W03 | SFT | 8K 序列，解析例计算全序列 logits。实际任务记录 packing 与 loss mask |
| W04 | RL 后训练 | 2K prompt，每组 8 条 rollout，生成上限 8K |
| W05 | Prefill | 8K、32K、128K 及各模型上下文目标，Batch 1 或 8 |
| W06 | 云端 Decode | 历史 8K 或 32K，活跃序列 32、128 或 256，每序列每步 1 个 token |
| W07 | 边缘端 Decode | 历史 2K 或 8K，Batch 1 或 4，每序列每步 1 个 token |
| W08 | Agent 长任务 | 10 次模型调用，每次输入 8192、输出 512 token，工具与环境耗时另计 |
| W09 | 多模态理解 | 32 帧、256 文本 token，空间合并后共 4352 个 Backbone 输入 token |
| W10 | 实时语音 | 50 个音频 token/s、10 s 的流式接口预算 |
| W11 | 视频生成 | 720p、5 s、24 fps、30 次 DiT 评估、单条件分支 |
| W12 | 世界模型与动作 | 1024 个观测 token，16 步 × 32 维动作 |

### Prefill 与状态构建

先把一段含 32K 个 token 的提示词送给模型，Batch 为 1。模型读入提示词、建立推理状态，并用末位置的 logits 生成第一个输出 token。这一阶段称为 Prefill。对于 Dense 的 16 个全局 Attention 层，第一个位置只和自己配对，第二个位置和前两个位置配对，以此类推。长度为 $S$ 的序列在每一层共有 $1+2+\cdots+S=S(S+1)/2$ 个位置对。

MoE 的主 Attention 在第 $t$ 个位置只处理 $\min(t,2048)$ 个位置。Indexer 仍要给所有可见位置打分，才能决定哪些进入主 Attention。因此需要对这两项分别求和。MLA 在 Prefill 默认将参与本次计算的历史位置和新位置的 K、V 各展开一次。设 Attention 头数为 $h$，每头内容键、位置键和值的宽度分别为 $n,p,v$，每个位置对的点积和聚合共需 $2h(n+p+v)$ FLOPs，展开投影另计。Decode 默认在宽度为 $r$ 的压缩特征上计算。键上投影等价地移到查询端，值上投影移到聚合之后。每个位置对的计算变为 $2h(2r+p)$，每个查询还要单独计入两次等价投影 $2hr(n+v)$。这两种算法共用同一个历史缓存口径。

GDN 从输入分别投影出 Q、K、V，以及输出门控、写入门控和状态衰减所需的特征。Q、K、V 经过窗口宽度为 4 的逐通道短卷积。从更新后的递归状态读出结果，再做归一化、输出门控和输出投影。

设每个值头的键宽为 $d_k$、值宽为 $d_v$。逐 token 执行时，脚本把递归核心分成状态衰减 $d_kd_v$、旧值预测 $2d_kd_v$、预测误差及其缩放 $2d_v$、状态写回 $2d_kd_v$ 和输出读取 $2d_kd_v$，合计 $7d_kd_v+2d_v$ FLOPs。按 Dense 的 48 个 GDN 层与每层 64 个值头，单序列 Decode 每步的这部分开销约为 0.353 GFLOPs。输出归一化与门控的基本算术和输出投影另列。

Prefill 和训练默认按块执行 GDN（chunk-wise GDN）。块内计算和块间状态传递取决于具体实现，当前小计包含投影、短卷积和前向输出端算术。分块核心及其反向、门控非线性和 Q/K 归一化另计。

输入读完时，Dense 的单序列状态由 2 GiB KV 和约 0.192 GiB 固定 GDN 状态组成，MoE 则保存约 1.688 GiB 主 KV 和 0.094 GiB 索引键。@fig-ref-cache-scaling 给出了四种结构。到 128K 时，全 Gated GQA 约需 32 GiB，Dense 混合架构约需 8.192 GiB，MoE DSA 约需 7.125 GiB，V4-style 约需 0.927 GiB。DSA 限制的是主 Attention 读取范围，V4-style 还减少了保存的历史条目数。下文会按执行方式另外计算每步访问量。

![单序列逻辑状态容量。KV 和索引键使用 BF16，Dense 固定状态采用前述精度。横轴按上下文档位等距排列](images/reference-cache-scaling.svg){#fig-ref-cache-scaling}

<iframe title="上下文长度与推理状态容量仿真" src="images/reference-model-lab.html?view=cache" loading="lazy" style="width:100%;height:490px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开推理状态容量仿真](images/reference-model-lab.html?view=cache)

### Decode 与 Batch 执行

接下来的 Decode 每次只处理一个新 token。取 W06 中的 32 条请求，都已建立 32K 历史。它们各需一份缓存，但可以把当前 token 合成一批执行。同一张 Dense 权重矩阵可以一次处理多行输入。对 MoE 来说，要先数清这 32 个 token 合起来选中了多少专家。比如两个 token 都选中专家 3，该专家在并集中只算一次。

设每个 token 在 $E$ 个专家中均匀无放回选 $k$ 个，token 间独立。某个专家连续 $T$ 次未被选中的概率为 $(1-k/E)^T$，所以每层专家并集的期望是

$$
\bar U(T)=E\left[1-(1-k/E)^T\right].
$$

取 $E=256$、$k=16$、$T=32$，得 $\bar U(32)\approx223.54$。若以 BF16 计算本步涉及的不同 Backbone 权重，并按最多 32 行输入词表计，Dense 约为 97.78 GB，MoE 约为 876.18 GB。两个结果都包含融合投影，N-gram 的查表数据另计。各档位沿用同一组路由假设。

| Batch | 每层路由专家数期望 | 覆盖率 | 每步涉及的 BF16 MoE Backbone 权重 |
| ---: | ---: | ---: | ---: |
| 1 | 16.00 | 6.25% | 77.07 GB |
| 4 | 58.25 | 22.75% | 239.73 GB |
| 32 | 223.54 | 87.32% | 876.18 GB |
| 128 | 255.93 | 99.97% | 1000.91 GB |
| 256 | 256.00 | 100.00%（四舍五入） | 1001.16 GB |

在 Batch 1 时，每个选中的路由专家只处理一个 token。Batch 变大后，更多 token 可以共享同一专家的权重。Batch 256 每层约有 $256\times16$ 次专家分配，平均每个专家可处理约 16 个 token，适合合并为更大的矩阵乘。同时，整批涉及的专家权重接近全量。专家负载分布、设备缓存和调度决定实际 HBM 访问和计算效率。

下面单独算这一轮要读多少历史状态。忽略对齐和重复加载，Dense 的 32 条请求需逻辑读取 64 GiB 历史 KV，另读约 6.14 GiB GDN 状态。MoE 若每层从 2048 个历史位置读取 latent，主 KV 约 3.375 GiB。12 组 Indexer 各扫描整段历史，索引键再读 3 GiB。这里只计历史逻辑读取，当前 token 的追加写入、分块缓存和临时工作区另计。

如果选中的专家位于其他设备，输入特征需要先发给专家，计算结果再送回原位置。设跨设备路由比例为 $\rho$，每个激活元素占 $b_a$ 字节，每层的 Dispatch 和 Combine 各需发送约 $\rho Tkd b_a$ 的有效数据。取 $\rho=87.5\%$ 且用 BF16，每个方向为 5.25 MiB。这是专家并行组的逻辑通信量，链路拓扑、每设备负载和通信重叠会影响实际开销。

<iframe title="Batch 与专家覆盖仿真" src="images/reference-model-lab.html?view=routing" loading="lazy" style="width:100%;height:470px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开专家覆盖仿真](images/reference-model-lab.html?view=routing)

#### 路由宽度与跨域放置 {#sec-reference-routing-sensitivity}

固定 256 个路由专家和 32 个 token，沿用同一均匀独立路由假设。Top-8、Top-16、Top-32 对应的专家覆盖期望分别为 163.31、223.54 和 252.43。Top-$k$ 增大后，覆盖逐渐接近专家总数，专家分派次数仍与 $k$ 成正比。

![固定 256 个路由专家，比较三个 Top-k 值的覆盖期望。横轴按二倍间距采样。](images/architecture-coverage.svg){#fig-architecture-coverage width=88%}

若 $\rho_{\mathrm{cut}}$ 为分派里跨过指定域边界的比例，沿用逐专家传输、返回形状和精度相同的假设，则 Dispatch 与 Combine 在该边界的有效载荷各为 $\rho_{\mathrm{cut}}Tkd b_a$。两阶段合计 $2\rho_{\mathrm{cut}}Tkd b_a$。取 $T=256$、$k=16$、$d=6144$、BF16 激活，当跨域比例为 12.5% 和 50% 时，两阶段合计分别约为 12.583 MB 和 50.332 MB。跨域比例需要由路由和专家位置共同决定。这个算例按逐专家有效字节汇总，索引、对齐、去重和传输开销需按实现另计。

<iframe src="images/architecture-lab.html?experiment=traffic" title="参考模型结构变化与跨域流量" style="width:100%;height:600px;border:0;display:block" loading="lazy"></iframe>

[打开 Top-k 专家覆盖对照](images/architecture-lab.html?experiment=coverage) · [打开跨域流量对照](images/architecture-lab.html?experiment=traffic)

### 系统资源与性能分析 {#sec-reference-system-resources}

对照同一组请求在 Prefill 和 Decode 阶段的结果，可以看出两种架构在哪些地方节省了计算或数据读取，以及增加了哪些开销。

| 工作负载与计数项 | Dense | MoE |
| --- | ---: | ---: |
| 单请求 32K Prefill，已展开算子小计 | 3.386 PFLOPs | 2.653 PFLOPs |
| Prefill 完成后的单请求运行状态 | 2.192 GiB | 1.781 GiB |
| Batch 32 Decode，每步历史状态逻辑读取 | 70.141 GiB | 6.375 GiB |
| Batch 32 Decode，每步涉及的 BF16 Backbone 权重 | 97.78 GB | 876.18 GB（均匀路由期望） |
| Batch 32 Decode，每层跨设备发送，Dispatch 与 Combine 各计 | — | 5.25 MiB（远端比例 87.5%） |

Prefill 小计包括矩阵乘、显式 Attention 配对、索引打分、GDN 短卷积与前向输出端基本算术。Dense 的分块 GDN 核心、两者的 softmax 等算子均另计。历史读取列计入主 KV、索引键或 GDN 状态，省略当前 token 写入，并使用前述访问假设。表中 GB 为十进制，GiB 为二进制。

在这个 Decode 步中，MoE 的主 Attention 只从少数历史位置读取 latent，索引扫描另算。历史读取量因此远小于 Dense。但当 Batch 增大，不同 token 可以选中更多专家，这一轮要读的专家权重可能变多，也可能要发送更多跨设备数据。对 Dense，长历史可能成为主要开销。对 MoE，同一组输入更值得检查专家权重如何放置、每设备分到了多少 token。还需要用实测数据判断哪项开销最终限制了处理速度。

资源能否容纳模型，要先看全量权重。假设每台设备有 80 GB 显存，而且权重可以完全均分。对含 $P$ 个参数、每参数占 $b_w$ 字节的 Backbone，所需设备数量的下界是 $\lceil Pb_w/(80\cdot10^9)\rceil$。这里仅给出容量下界。部署还需考虑量化元数据、运行状态、工作区、分片粒度与副本。N-gram 表默认放在主机内存，单独计量。

| 存储精度 | Dense Backbone | MoE Backbone | 每模型 N-gram 表 | Dense / MoE 含表合计 | Backbone 设备容量下界，Dense / MoE |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 100.833 GB | 1002.770 GB | 160 GB | 260.833 / 1162.770 GB | 2 / 13 |
| FP8 | 50.417 GB | 501.385 GB | 80 GB | 130.417 / 581.385 GB | 1 / 7 |
| INT4 理想打包 | 25.208 GB | 250.692 GB | 40 GB | 65.208 / 290.692 GB | 1 / 4 |

<iframe title="Backbone 与条件记忆权重仿真" src="images/reference-model-lab.html?view=weights" loading="lazy" style="width:100%;height:325px;border:0;display:block" onload="const f=this;if(f.contentDocument){const fit=()=>f.style.height=Math.ceil(f.contentDocument.body.getBoundingClientRect().height)+'px';new ResizeObserver(fit).observe(f.contentDocument.body);fit();}"></iframe>

[打开权重容量仿真](images/reference-model-lab.html?view=weights)

[第 1.1 节](../01-ScalingLaws/section.qmd)以模型规模和训练 token 数描述计算预算。把这两个量代入具体 Backbone 时，先数每个 token 实际执行的矩阵。对 $Y=XW$，前向、输入梯度和权重梯度各有一次同阶矩阵乘，所以用 $6DP_{\rm mat}$ 估计 $D$ 个训练 token 的矩阵计算。$P_{\rm mat}$ 包含执行的 FFN、Attention 投影、Router 与融合投影，并按 logits 实际覆盖位置计 LM Head。按照 W01 的 1T token，假设每个位置计算 logits，Dense 的矩阵计算约为 $2.93\times10^{23}$ FLOPs，MoE 约为 $2.31\times10^{23}$ FLOPs。Attention 的历史配对、GDN 状态更新、激活重计算和优化器更新分别计量。Ultra-Scale Playbook [[8]](#ref-8) 的训练计数方法可用于对照这些口径。

权重用 FP8 存储，只说明存储时每个元素按 1 字节估算。训练还需要分别指定矩阵计算的数据类型与累加精度、保存的权重、梯度和优化器状态。例如按 BF16 AdamW 估算，若同时保存 BF16 权重与梯度、FP32 主权重和两组 FP32 矩，每个参数合计占 16 字节，激活另计。推理状态也要单列。本节基准用 BF16 保存 KV、索引键和短卷积状态，用 FP32 保存递归状态。切换 KV 存储精度时，递归状态的精度不会随之改变。

按上述精度和存储方式，W01 的 Dense Backbone 权重和梯度各约 100.83 GB，FP32 主权重约 201.67 GB，两组 FP32 矩合计约 403.33 GB。MoE 对应为各约 1002.77 GB、2005.54 GB 和 4011.08 GB。训练激活随 microbatch、序列长度和重计算策略变化。例如 W01 中单条 8K 序列的一份 BF16 隐藏状态 $[1,8192,6144]$ 就占 96 MiB。保留多少份中间结果，需要结合实际反向传播和重计算方案。

[第 1.3 节](../03-Execution/section.qmd)里的后训练与任务执行涉及多次模型调用。W04 的一次 RL Rollout 为同一个 2K 提示采样 8 条响应。按每条独立 Prefill，合计读入 16,384 个输入 token，最多生成 65,536 个输出 token。奖励模型若逐条读取完整序列来打分，最多再处理 81,920 个位置。策略学习还要对这些轨迹执行前向与反向。统一脚本单列一次学习遍历，奖励模型结构及后续更新次数由训练方案决定。扩大采样数量会先增加生成负载，再增加需要评分和学习的数据量。

W08 把计算扩展到有工具反馈的长任务。10 轮累计提交 81,920 个输入 token 并生成 5120 个输出 token。冷缓存需要对全部输入做 Prefill。若第 2–10 轮均能复用前 4096 个 token 的对应状态，新 Prefill 总量降为 $8192+9\times4096=45\,056$ 个 token。前缀之外的新位置仍要访问历史，所以新增 token 数和计算量的降幅可能不同。工具实际执行和等待环境返回分别计时。这样既能分析模型的执行开销，也能解释用户看到的端到端时间。

同样的 FLOPs 与逻辑字节数可以对应不同的运行结果。HBM 实际读写取决于缓存命中、数据布局与分片，互联流量还取决于拓扑和路由。首 token 时延、每 token 时间和请求吞吐需要用具体设备及软件版本验证。

### 工程复现

[Model Spec](../../model-spec.md) 给出完整参数账本，其中包括 GDN 的 $A$、MoE 的非专家参数 $P$ 和状态容量公式。[configs 配置目录](https://github.com/ZOMI-CHEN/LLMSys/tree/main/configs)保存机器可读规格与 W01–W12 输入，[scripts 计算目录](https://github.com/ZOMI-CHEN/LLMSys/tree/main/scripts)提供估算入口，运行说明见[工程配置页](../../../config.md)。

从仓库根目录执行下列命令，可以分别核对 Backbone 和扩展模块参数、Dense Prefill、MoE Decode 以及 Video DiT 的 FLOPs 明细。脚本输出 JSON。

~~~bash
python3 scripts/verify_model_params.py
python3 scripts/run_reference_workload.py --model dense --id W05
python3 scripts/run_reference_workload.py --model moe --id W06
python3 scripts/estimate_model_flops.py --model dense --mode decode --seq 32768 --gdn-mode recurrent
python3 scripts/estimate_model_flops.py --model moe --mode decode --seq 32768 --mla-mode latent
python3 scripts/estimate_video_workload.py --model dense
python3 scripts/build_reference_lab.py --check
python3 00-Overview/05-Models/images/architecture_lab.py
~~~

## 从参考模型到大模型系统

同一个 32K 请求，在不同章节会提出不同的工程问题。模型章节解释 GDN 怎样用定长状态保存历史、DSA 怎样选取历史位置。数据章节说明训练样本怎样分词、打包，以及哪些位置参与监督。后训练和 Agent 场景还会改变一次任务要调用模型几次。@fig-ref-system-map 把这些条件对应到计算量、内存占用与数据传输，再说明各系统层要解决的问题。

![参考模型与工作负载如何为全书各技术层提供统一输入](images/reference-system-map.png){#fig-ref-system-map}

以 MoE 的 Batch 32 Decode 为例。Dispatch 每层发送 5.25 MiB 的有效数据，只规定了专家之间要交换多少内容。芯片和存储章节要问权重能否驻留、小 batch 下的矩阵乘能用上多少计算单元。互联与集合通信章节要问交换跨越哪些设备和链路、哪些传输可以与计算重叠。不同专家收到的 token 数不同，编译器和算子库需要处理由此产生的不同矩阵形状。

训练和推理系统把这些操作安排成完整的执行过程。训练需要组织前向、反向、参数更新和跨设备同步。推理引擎要决定哪些请求一起执行、为谁保留缓存，以及新到的 Prefill 会如何影响已有 Decode 请求。任务有多轮模型调用和工具反馈时，分布式及 Agent 系统再决定这些阶段怎样协作。各章分析的对象可以不同，但都可以用同一组结构和请求核对计算、容量与数据移动的变化。

## 总结与思考

回到开篇的问题，MoE 每个 token 的激活规模较小，Batch 32 时却可能涉及 876.18 GB 的 Backbone 权重。它读取的历史状态又少于同批 Dense。要判断哪一个更快，先问设备瓶颈落在计算、权重读取、历史读取还是通信，再在同一场景验证运行性能。参考模型的用途，就是让这些问题都有明确的输入和可复算的起点。

## 参考与引用

以下来源提供参考模型选用的架构、配置与工作负载口径。

1. []{#ref-1}**技术报告** Qwen Team，[**On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability**](https://arxiv.org/html/2608.30320)，arXiv:2608.30320，2026
2. []{#ref-2}**官方配置** Z.ai，[**GLM-5.3 config.json**](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)
3. []{#ref-3}**原始论文** DeepSeek-AI，[**Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models**](https://arxiv.org/html/2601.07372)，arXiv:2601.07372，2026
4. []{#ref-4}**架构资料** Hugging Face Transformers，[**DeepSeek-V4**](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
5. []{#ref-5}**技术报告** Qwen Team，[**Qwen2.5-Omni Technical Report**](https://arxiv.org/html/2503.20215)，arXiv:2503.20215，2025
6. []{#ref-6}**原始论文** Peebles 和 Xie，[**Scalable Diffusion Models with Transformers**](https://arxiv.org/abs/2212.09748)，ICCV 2023
7. []{#ref-7}**原始论文** Assran 等，[**V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning**](https://arxiv.org/abs/2506.09985)，arXiv:2506.09985，2025
8. []{#ref-8}**技术资料** Nanotron Team，[**The Ultra-Scale Playbook**](https://nanotron-ultrascale-playbook.static.hf.space/index.html)
