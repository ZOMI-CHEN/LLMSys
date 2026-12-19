# LLMSys 参考模型与计算规范

版本：V1.2（已锁定）

`configs/` 提供本规范的可执行配置，`scripts/verify_model_params.py` 复算冻结参数，`scripts/run_reference_workload.py` 运行 12 种参考负载。长上下文训练、监督微调、多模态理解、实时语音、视频生成和动作预测中未在本规范冻结的扩展输入由 `configs/reference-workloads.yaml` 提供教学设置。章节交互的数据由 `scripts/build_reference_lab.py` 从同一组估算器导出。

## 1. 使用原则

LLMSys-50B Dense 与 LLMSys-500B-A40 是面向2028年计算需求的假想参考模型，不是规模预测、实际训练模型或官方产品。名称仅指 Backbone 参数预算；两者均标配额外80B N-gram Embedding。Dense 参考 Qwen3.8 混合注意力；MoE 默认参考 GLM-5.3 的 DSA，采用不进行主 KV 序列压缩的潜空间缓存；DeepSeek-V4 CSA/HCA 作为明确区分的高压缩替代架构。不能将不同架构的缓存或参数公式混用。ViT、音频 Encoder、DiT、Flow Matching、World Model、VLA、MTP 与 mHC 作为独立扩展，另计参数、计算和存储。所有配置未验证训练质量。

## 2. 标准模型配置

| 参数 | LLMSys-50B Dense | LLMSys-500B-A40 |
|---|---:|---:|
| Backbone（含 N-gram 融合投影） | 50,416,609,280 | 501,384,950,784 |
| 激活Backbone参数 | 50,416,609,280 | 39,340,422,144 |
| N-gram 表 | 80,000,000,000 | 80,000,000,000 |
| 完整参数量 | 130,416,609,280 | 581,384,950,784 |
| 层数 L | 64 | 48 |
| Hidden Size d | 6144 | 6144 |
| 词表 V | 248320 | 131072 |
| Attention | [GDN,GDN,GDN,Gated GQA]×16 | DSA，全48层；每4层共享一次索引 |
| FFN | SwiGLU，f=30720 | SwiGLU，e=2176 |
| Routed / Shared / Top-k | — | 256 / 1 / 16 |
| 残差 | 标准 | 标准 |
| 上下文目标 | 262144 | 1048576 |

无普通线性层 bias；独立输入 Embedding 与 LM Head；每层两个 RMSNorm、末尾一个 RMSNorm。MoE 全层 learned routing，sigmoid 打分、Top-k 归一化、路由 scale 2.5、每专家 correction bias（逻辑模型状态计入）；不使用 GLM 前三层 Dense FFN。Backbone 的激活参数计入完整输入 Embedding，不等于实际矩阵运算量。每 Token 另查2048个 N-gram 表元素，不计整张表为激活参数。上下文仅为系统设计目标。

### Dense 混合注意力

- GDN：key heads=16，value heads=64，key/value head dim=128；K=2048，U=8192；depthwise causal Conv1D kernel=4，QKV 合并通道 2K+U=12288；output gate 维度 U，beta/decay 每 value head 一个标量。常驻 recurrent state [B,64,128,128]，卷积缓存 [B,12288,4]（按实现可仅保留3个历史位置）。
- Gated GQA：Q heads=32，KV heads=4，head dim=256，sigmoid output gate，Q/K RMSNorm，partial RoPE=0.25，theta=10^7。

### MoE：GLM-style DSA

- Q latent rank q=2048，KV latent rank r=512，h=64，non-RoPE dim n=128，RoPE dim p=64，value dim v=128；RoPE theta=8×10^6。主 KV 每原始 token 保存 r+p=576 元素，不压缩序列。Q 展开 [B,S,h,n+p]，逻辑 K/V 展开仅为计算表示，默认不常驻。
- Indexer：32 query heads、head dim=128，独立单头 key cache，每原始 token 128 元素；top-2048 原始 token。第0,4,...,44层执行索引，其余3层复用同组索引位置；主 KV 不跨层共享。Indexer Q 从 q 投影，K 从 d 投影，score weights 从 d 投影，K LayerNorm 含 weight/bias。前缀不足2048时用所有可见条目。该简化共享策略为自定义，不是官方 GLM 配置。
- MoE：router logits [B,S,256]，索引 [B,S,16]，专家输入 [T_e,6144]，中间 [T_e,2176]；shared expert 始终执行。默认标准残差，mHC 作为 V4 扩展而非默认混搭。

### N-gram 标配（两个模型各自独立）

4 张独立哈希表，各39,062,500行×512维；2-gram/3-gram 各2张表，每 token 各查1行。采用确定性因果 hash（序列边界使用固定 sentinel），拼接2048维，经无 bias 投影 W[2048,6144] 后加到第2个 Transformer block 的输入。参数80B+12,582,912（投影计入 Backbone）。这是教学设计，哈希与融合方式并非 Qwen 官方实现。默认 Host DRAM 驻留，异步预取；HBM热点缓存、CXL、HBF等为部署变量。BF16表160 GB，每token有效查表4096 bytes；FP8 80 GB/2048 bytes；INT4 40 GB/1024 bytes（均不计元数据与传输放大）。投影每token 25,165,824 FLOPs。训练需计表梯度、优化器、更新通信、Host/设备传输；不能套用仅按激活参数计算的完整训练成本。查表数据量不等于物理 IO，考虑重复哈希、cache line、 Batch 、NUMA、PCIe 与预取命中。

## 3. 参数量校验

所有参数为逻辑元素数（含 correction bias），B=10^9；不含运行时缓存、量化元数据、MTP 或多模态模块。

- Dense GDN 每层 A=d(2K+3U+2h_v)+4(2K+U)+2h_v+128=176,996,608；Gated GQA 每层 G=d(3ha+2ga)+2a=163,578,368（h=32,g=4,a=256）。N=2Vd+48A+16G+64(3df+2d)+d+2048d=50,416,609,280。
- MoE Attention A=dq+qh(n+p)+d(r+p)+rh(n+v)+hvd+q+r=100,010,496；每个独立 indexer I=q×32×128+d×128+d×32+2×128=9,371,904；专家 X=3de=40,108,032；router R=dE+E。公共 P=2Vd+48(A+2d+R)+12I+d+2048d=6,612,268,032。N=P+48×257X=501,384,950,784；N_a=P+48×17X=39,340,422,144。
- 完整参数量各加80B。不能以完整参数量直接估计每token FLOPs；输入 Embedding 和 N-gram 表均为查表。训练与推理不假设所有参数均驻留同一设备。

## 4. 计算、存储与通信

- FLOPs：MAC计2；矩阵乘2mnq；前向加反向矩阵乘约前向3倍，不含优化器/重计算。6ND仅为矩阵权重主导近似；MoE用实际激活矩阵，Embedding 查表不套用全矩阵。LM Head按实际 logits 位置计。GQA每 query-key 对约4ha FLOPs；GDN 分列 Q/K/V、门控与衰减量投影、输出投影、短卷积、递归核心和输出端算术。设键和值的每头宽度为 $d_k,d_v$，逐 token 执行时，每个值头每次更新计 $7d_kd_v+2d_v$ FLOPs。Prefill 和训练默认选择分块实现，块内运算、块间状态传递及反向另计。逐步更新公式只适用于 Recurrent 模式。两种模式都单列 SiLU、Q/K 归一化、门控及衰减非线性和输出 rsqrt 等尚未计入的操作。
- DSA：主 Attention 可见条目 J=min(t,2048)，t为可见原始 token 数；展开计算的每 query-key 对约2h(n+p+v) FLOPs；Prefill 与训练默认使用该口径，显式 KV 上投影每个位置计一次。Decode 默认在压缩 KV 上执行（Latent Attention），将内容键的上投影移到查询端，将值的上投影移到聚合之后。设压缩宽度为 $r$，每对约 $2h(2r+p)$ FLOPs，每个查询另计 $2hr(n+v)$ 的等价投影。两个模式分别报告，均仍计入 Indexer。每个执行 indexer 的层需对 t 个条目评分，约2×32×128×t FLOPs，另计 top-k、投影与 softmax。Prefill对各 query 求和；稀疏核心 Attention 不等于全部计算恒定，也不意味着缓存只存2048条。
- 理想权重容量=N×字节（BF16=2，FP8=1，INT4/FP4 理想打包=0.5），Backbone 与表分列。AdamW 教学例16 bytes/param（BF16权重/梯度各2，FP32 master 4，矩8）；稀疏表更新、梯度格式及分片按实现核算。
- Dense逻辑缓存：16×2×4×256×S 个BF16 KV元素；48×64×128×128 个FP32递归元素；48×12288×4 个BF16卷积元素。单序列32K约2.192 GiB。
- MoE DSA逻辑缓存：S×[48×(512+64)+12×128] 个元素，默认BF16；每token 57 KiB，32K 1.78125 GiB，128K 7.125 GiB，1M 57 GiB。假设12个独立 indexer key cache，其余层复用位置；不含临时索引、分页、复制、预分配与量化元数据。若实现不支持跨层共享，使用48个indexer缓存重新核算。N-gram 表与缓存独立计量。
- 高压缩扩展：按 configs/llmsys-v4-style-cache.yaml 核算的独立 V4-style 48层（2 SWA+23 CSA+23 HCA），窗口128，共享KV宽512，CSA压缩率4、Top-512、indexer宽128，HCA压缩率128；逻辑缓存元素=48×min(S,128)×512+23×floor(S/4)×(512+128)+23×floor(S/128)×512；另计压缩器状态。此为替代 Attention 的负载案例，不能假定参数量、FLOPs或质量等于DSA基准；使用时重新核算。QSA（压缩 indexer 而不等同压缩主KV）亦为扩展案例。
- MoE均匀独立路由教学覆盖 E[1-(1-k/E)^T]；实际分布、权重复用、驻留和流量分开。Dispatch/Combine 逻辑有效数据量各约 Tkd b bytes，扣除本地命中并计元数据/拓扑；Ring AllReduce每rank发送2(p-1)/p×有效数据量。

## 5. 统一工作负载（默认教学场景，可按文章明确覆盖）

| 场景 | 默认设置 |
|---|---|
| 预训练 | 序列 8192；global token batch 4,194,304；总训练 token 数以 1T 归一化示例，另做 scaling 分析；microbatch 由并行方案确定 |
| RL 后训练 | prompt 2048、生成上限 8192、每 prompt 8 条 rollout；实际长度分布及奖励开销单列 |
| Prefill | 单序列 8192 / 32768 / 131072 token；另分析 Dense 262144 与 MoE 1048576 长上下文；Batch 1/8，资源不够时说明不可行 |
| 云端 Decode | 活跃序列 32/128/256；缓存长度 8192/32768；每次每序列生成1 token |
| 端边 Decode | Batch 1/4；缓存长度 2048/8192；若模型不能驻留则分析分层或卸载，不假定可部署 |
| Agent | 示例任务含10次模型调用、每次输入8192、输出512 token；冷缓存按累计输入计 Prefill，复用示例从第 2 次调用起命中 4096 个前缀 token；工具执行与环境等待分别计时 |

Omni 的位置接口为 $[B,S,3]$，文本三轴同进，视觉采用合并后的时空网格，音频按编码后的时间坐标并在三轴复用。多模态理解时，整条混合序列关闭 N-gram 及其融合投影。生成视频时，Backbone 提供 256 个语义位置，条件投影按分支执行一次，条件与视频 token 在每轮 DiT 评估中拼接。Backbone 编码、Video VAE 及音频 Codec  Decode由各自的执行阶段单独核算。

硬件不预设2028年虚构规格。使用具名硬件的已核查规格，注明每设备算力、HBM容量/带宽、互联单向带宽、功耗和软件版本；或使用明确标记的抽象参数。并行配置是分析变量，按模型、硬件、工作负载验证容量、整除、rank 映射与通信域，不强行固定统一卡数。不复制 KV heads 的基础 TP 可优先考察 Dense 的 2/4，MoE 的 2/4/8（latent cache 可能复制，须单列）；EP 考察 8/16/32，需校验专家与设备映射；PP、DP、CP、SP 按需组合，禁止默认将所有并行度简单相乘。

## 6. 统一术语与性能口径

- FLOP 是运算量，FLOP/s 是速率；GB/TB 为十进制，GiB/TiB 为二进制。Batch 区分序列数、活跃 token 数、global/microbatch。参数 B 与 batch B 按局部公式明确定义。
- 算术强度=FLOPs/实际数据移动字节；Roofline 上界=min(峰值算力, 带宽×算术强度)。理论峰值须匹配数据精度与稀疏口径。
- MFU=模型有效 FLOPs/s÷对应设备理论峰值合计；明确是否计重计算及额外运算。HFU 另行定义，不与 MFU 混用。
- TTFT=请求到首 token 的时延；TPOT=(末 token 时刻−首 token 时刻)/(输出 token 数−1)，仅对输出至少2 token 定义；区分 ITL、端到端时延、P99 与吞吐。Goodput 需明确 SLO 与统计单位。单 token 成本与单位产出能耗应同时注明质量、SLO、负载和计费口径。
- Agent 以任务成功率、端到端任务时延、Cost per Task 和成功任务成本评价；明确失败与重试的计入方式。
- 沿用行业惯用术语，易混淆的概念在首次出现时定义。区分 Attention/注意力、Activation/激活值、Activated Parameters/激活参数、Expert/专家、Prefill/预填充、Decode/ Decode、KV Cache/KV 缓存、Scale-Up/Scale-Out/Scale-Across。Runtime 等惯用术语可直接使用。与书内已冻结术语冲突时报告，不自行改全书。
- 理论、估算、教学示例、仿真与实测严格区分。性能结果不得由峰值直接冒充实测。详细指标以第1.4节为准。

## 7. 参考来源与校验

- Qwen3.8-27B：https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json
- Qwen3.8-Next 技术报告：https://arxiv.org/html/2608.30320 （混合注意力、QSA、N-gram、Gated Residual）
- DeepSeek-V2：https://arxiv.org/html/2405.04434 （MLA 与吸收投影，§2.1）
- GLM-5.3：https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json （DSA、共享索引、MoE）
- GLM-5.2：https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json
- DeepSeek-V4-Flash：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
- DeepSeek-V4 实现：https://huggingface.co/docs/transformers/model_doc/deepseek_v4

所有自定义参数为教学设计，公式按逻辑张量计数，未实例化、训练或实测。不能根据理论容量推断实际模型质量。未经作者批准不得变更基准。
