# 《大模型系统》全书大纲

**贯穿模型：50B Dense Transformer、500B-A40 MoE Transformer**

定位为面向2028年计算需求的两种代表性假想参考模型，而非未来模型规模预测。统一模型规格、张量形状、计算量、存储量、通信量、并行配置及性能分析口径。按章节需要选用参考模型及统一工作负载；对于多模态、扩散模型、世界模型与 VLA，可使用独立补充案例。

## 第一篇　大模型基础

### 第 1 章　大模型系统概述

1.1 大模型发展与计算范式（模型架构演进：Transformer、MoE、多模态、Loop Transformer；学习与推理范式：Pretraining、Post-training、Reasoning Model；应用演进：Agent、Physical AI、RSI）

1.2 Scaling Law 与扩展范式（Pre-Training Scaling：参数、数据、训练计算量、Compute-Optimal Scaling；Post-Training Scaling：后训练数据、Rollout、RL计算量；Inference-Time Scaling：推理计算预算；Agentic Scaling：任务时域与环境交互；Multi-Agent Scaling：Agent 数量、专业化分工、协作拓扑与集体智能）

1.3 大模型系统架构（硬件体系：芯片、存储、互联、服务器、超节点与集群；软件体系：编译器、算子库、集合通信、运行时、训练框架、推理引擎；软硬件分层与协同）

1.4 大模型执行范式（Training Infra、Inference Infra、Agentic Infra；从 Tensor、Model、Token 到 Task 的计算抽象；训练、推理与 Agent 的工作负载、资源组织与优化目标；系统执行范式对比）

1.5 评价指标与性能建模（负载建模：FLOPs、Memory Footprint、Memory Access、Communication Volume；性能建模：Arithmetic Intensity、Roofline、Memory Wall、α-β Model、Amdahl's Law、Little's Law；训练指标：MFU、HFU、Scaling Efficiency；推理指标：Tokens/s、TTFT、TPOT、Goodput、P99；Agent 指标：Task Success、Cost per Task；能效与 TCO；端到端性能分析：理论上限、执行时间分解、瓶颈定位、Profiler/Execution Trace/Hardware Counter、优化收益验证；理论、估算、仿真与实测口径）

1.6 贯穿全文的参考模型（面向2028年计算需求的代表性假想模型：50B Dense Transformer、500B-A40 MoE Transformer；模型规格、张量形状、总参数与激活参数校验；统一工作负载：预训练、RL 后训练、长上下文 Prefill、云端大 Batch Decode、边缘小 Batch Decode、Agent 任务轨迹；计算量、存储量、通信量、硬件配置与系统映射）

### 第 2 章　大模型算法架构

2.1 Transformer 基本原理 (DONE)（Encoder/Decoder、Embedding、Self-Attention、FFN、Residual、RMSNorm、SwiGLU；数值稳定性：QK-Norm、QK-Clip；张量形状、参数量与计算复杂度）

2.2 Tokenization 与位置编码 (DONE)（分词算法：BPE、WordPiece、Unigram；分词框架：SentencePiece；位置编码：RoPE、ALiBi、YaRN、长上下文扩展）

2.3 大模型生成范式 (DONE)（Next-Token Prediction、Multi-Token Prediction、Masked Prediction、辅助预测与辅助损失；自回归与非自回归生成）

2.4 Attention 架构演进 (DONE)（标准 Attention 与计算复杂度；KV 共享与压缩：MHA、MQA、GQA、MLA；稀疏访问与序列压缩：Sliding Window、Block Sparse、MoBA、NSA、DSA、CSA、HCA；KV Cache 与访存成本）

2.5 Linear Attention 与混合架构 (DONE)（Linear Attention、Delta Rule、Gated DeltaNet、KDA、Gated Attention；Full/Linear Attention 混合、State Cache；Qwen3-Next、Kimi Linear）

2.6 MoE 专家与稀疏激活 (DONE)（专家架构：Shared Expert、Routed Expert、Fine-grained Expert、LatentMoE；路由机制：Top-k、Hash Routing、Auxiliary-Loss-Free；总参数、激活参数与负载均衡）

2.7 残差连接与循环 Transformer (DONE)（残差演进：Hyper-Connections、mHC、Attention Residuals；循环计算：Loop Transformer、Recurrent Depth、Adaptive Computation；参数共享与动态深度）

2.8 扩散模型与生成架构 (DONE)（扩散模型基本原理：DDPM、DDIM、Score Matching、SDE；潜空间扩散与图像生成：VAE、U-Net、Latent Diffusion、Stable Diffusion、CFG；从 ViT 到 Diffusion Transformer：Patch Embedding、DiT、AdaLN-Zero、MMDiT、MoE DiT；流匹配与生成加速：Flow Matching、Rectified Flow、ODE Solver、Consistency Models、DMD、MeanFlow；视频生成与时空建模：Video VAE、Video DiT、时空 Attention、因果与流式生成、音视频联合生成，Sora、HunyuanVideo、Wan2.x、LTX-2；离散扩散与语言生成：D3PM、MaskGIT、MDLM、LLaDA、Block Diffusion；生成架构的计算开销与仿真：时空 Token、模型调用、FLOPs、显存与访存）

2.9 多模态大模型（多模态理解：CLIP、ViT、Q-Former、VLM；统一建模：Multimodal Tokenizer、Native Multimodal Modeling；多模态生成：DiT、Flow Matching；Omni、Speech-to-Speech）

2.10 超越传统 Transformer（状态空间：SSM、SSD、Mamba；递归状态：RWKV、RetNet；预测式表征学习：JEPA、V-JEPA、Latent Prediction；状态压缩、并行递归与潜空间建模）

2.11 世界模型与具身智能（世界模型：状态表征、World Dynamics、Action-conditioned Prediction；VLA：动作表示、Action Expert、Action Chunking；World-Action Model：预测式规划、动作生成与闭环决策）

### 第 3 章　后训练与微调算法

3.1 后训练与学习范式（预训练与后训练的学习目标；监督学习、偏好学习、强化学习与知识蒸馏；SFT、RLHF、RLVR、Reasoning RL、Agentic RL；监督信号、采样分布、能力迁移与能力提升）

3.2 监督微调与指令学习（监督学习目标、Instruction Tuning、Conversation Modeling、Loss Masking；指令遵循、多轮对话与工具调用学习）

3.3 参数高效微调（全参数微调：Full Fine-Tuning；参数高效微调：PEFT、Adapter；低秩适配：LoRA、QLoRA、DoRA；参数效率与显存开销）

3.4 奖励建模与偏好优化（偏好建模：Bradley–Terry、Reward Model；反馈机制：RLHF、RLAIF、Outcome/Process Reward；直接偏好优化：DPO、IPO、SimPO）

3.5 强化学习基础（决策建模：MDP、Reward、Return；策略学习：Policy Gradient、REINFORCE；价值与优势估计：Value Function、Actor-Critic、GAE；策略更新：PPO、KL Constraint；On-policy 与 Off-policy）

3.6 大模型 RL 算法（可验证奖励：RLVR、Verifier；优势估计：RLOO、GRPO；策略更新与采样优化：DAPO、GSPO、CISPO；Importance Sampling、Token/Sequence-level Optimization）

3.7 RL 稳定性与探索（训练稳定性：Entropy Collapse、Length Bias；奖励失效：Reward Hacking、Reward Sparsity；探索与采样：Entropy Regularization、Dynamic Sampling、Curriculum Learning）

3.8 Agentic RL 与长轨迹学习（环境交互：POMDP、Multi-turn Rollout、Environment Reward；长程优化：Hierarchical Credit Assignment、Trajectory Learning；能力扩展：Self-Play、Environment Scaling）

3.9 知识蒸馏与能力迁移（知识表示：Logit KD、Sequence KD；轨迹学习：Offline Distillation、GKD、On-Policy Distillation；教师机制：Multi-Teacher Distillation、On-Policy Self-Distillation；Distribution Shift、蒸馏与强化学习）

3.10 持续学习与能力演进（持续更新：Continual Pre-Training、Continual Fine-Tuning；知识保持：Replay、Catastrophic Forgetting、Knowledge Retention；能力迁移与持续提升）

### 第 4 章　大模型应用与 Agent

4.1 Agent 计算范式（Workflow 与 Agent、Agentic Reasoning；感知、推理、决策、行动与反馈；自主性、环境交互、长周期任务与计算负载）

4.2 任务规划与推理决策（任务规划：Task Decomposition、Plan-and-Execute；推理与行动：ReAct、Action Selection；推理搜索：Tree of Thoughts、LATS、Best-of-N；反馈决策：Verification、Replanning；长程规划与动态计算预算）

4.3 上下文与知识增强（信息选择、Context Budget、Context Compaction、Context Isolation；知识增强：RAG、Agentic Retrieval；长上下文与动态知识获取）

4.4 记忆与经验学习（记忆层次：Working、Episodic、Semantic、Procedural Memory；记忆机制：Write、Retrieve、Consolidate、Forget；经验反思、经验迁移、Skill Abstraction 与个性化适应）

4.5 多 Agent 协同（任务分解与角色分工、Dynamic Delegation；协同推理、知识共享、Negotiation、Arbitration；Collective Intelligence、Multi-Agent Scaling、协调成本与能力边界）

4.6 RSI 与自我进化（反馈改进：Self-Rewarding、Self-Refine、Reflexion；能力进化：Memory/Skill Evolution；进化搜索：AlphaEvolve；自我修改：Darwin Gödel Machine、Harness Evolution；Recursive Self-Improvement、能力增长与验证边界）

### 第 5 章　数据工程与模型评估

5.1 数据流水线与质量控制（数据获取、解析与清洗；质量判定：正确性、多样性、难度与信息密度；数据过滤、去重、污染检测与 Data Utility）

5.2 数据配比与训练喂入（数据配比：Domain Mixing、DoReMi、RegMix；动态配比：Curriculum、Annealing、Adaptive Mixing；训练喂入：Sampling、Shuffle、Sequence Packing、Batch Construction、Token Budget）

5.3 数据蒸馏（教师学生机制、Teacher Generation；指令、推理、多模态与 Agent 轨迹蒸馏；数据筛选、难度匹配、多教师融合、真实与合成数据配比）

5.4 后训练数据与自我对话（后训练数据：Instruction、Preference Pair、CoT、Rejection Sampling、Verifiable Task；自我生成与自举学习：Self-Instruct、Self-Dialogue、STaR；自我博弈：Self-Play、Absolute Zero；自我评价、数据反馈闭环与 Model Collapse）

5.5 多模态数据工程（图文、视频、音频与交错文档；时空采样、跨模态对齐与数据合成；物理世界数据：Observation-Action Trajectory、Teleoperation、Simulation Data）

5.6 模型评测（评价机制：规则验证、Human Evaluation、LLM-as-Judge；评价方法：Pass\@k、Pass^k、Pairwise Comparison、Arena/Elo；代表性评测：GPQA、HLE、SWE-bench、τ²-bench、MMMU、Video-MME、MMAU；评测可信度、质量与性能成本联合评价）

## 第二篇　计算硬件

### 第 6 章　AI 芯片与计算架构

6.1 大模型计算负载（50B Dense、500B-A40 MoE；Attention、FFN、MoE 的张量形状与计算特征；GEMM、GEMV、Reduction；前向与反向计算、大小 Batch 推理；计算量、数据复用、算术强度、算力与访存瓶颈；芯片性能上限、算力密度与能效）

6.2 计算精度与数据格式（数值表示：FP32、TF32、FP16、BF16、FP8、FP4、INT8/INT4；低精度格式：MXFP8、MXFP6、MXFP4、NVFP4；Block Scaling、累加精度与混合精度）

6.3 并行计算与数据流（计算单元：Scalar、Vector、Tensor、MAC；并行机制：SIMD、SIMT、Spatial Parallelism；计算阵列：PE Array、Systolic Array；数据流：Weight/Output/Row Stationary；矩阵分块、数据复用与计算效率）

6.4 GPU 微架构（SM、Warp、Warp Scheduler、Register File、CUDA Core、Tensor Core；Shared Memory/L1、Tensor Memory、Load/Store、TMA；Instruction Pipeline、Occupancy 与异步执行）

6.5 GPU 宏架构（GPC、TPC、SM Cluster、全局任务调度；L2 Cache、HBM Interface、Memory Controller；NoC、Crossbar、GPU IO；以 NVIDIA Hopper、Blackwell、Rubin 为例分析架构演进）

6.6 NPU 架构（昇腾 Da Vinci：Cube/Vector/Scalar、L0/L1、Unified Buffer、显式数据搬运；Google TPU：MXU、Systolic Array、Vector/Scalar Unit、片上 Buffer；计算阵列、Dataflow、存储组织与调度对比）

6.7 存算一体计算原理（Memory Wall、Data Movement；存算融合：CIM、PIM、Near-Memory Computing；Computing-centric 与 Memory-centric 架构；存储介质：SRAM、DRAM、HBM、RRAM、Flash；算力密度、存储密度与能效）

6.8 数字存算计算架构（SRAM Bitcell、CIM Macro；计算机制：Bit-serial、Bit-parallel、Bit-slicing、Adder Tree；浮点存算：指数对齐、尾数计算、累加与归一化；低精度存算：FP8、FP4、MXFP CIM；阵列组织、Dataflow 与 PPA）

6.9 大模型存算芯片架构（异构计算：NPU+CIM+PIM、HBM-PIM、DRAM-PIM、3D NAND-CIM；权重驻留、KV Cache、MoE 专家映射、Prefill/Decode 数据流；软硬件协同与设计空间探索；H2-LLM、AccelCIM、DIAMoND；参考模型的算力、容量、带宽与能效分析）

6.10 先进封装与 Chiplet（2.5D/3D、CoWoS、SoIC、Interposer、Chiplet；Die-to-Die、UCIe、Hybrid Bonding；HBM 集成、三维存算集成、带宽密度、功耗与散热）

### 第 7 章　AI 互联与网络

**公共互联基础**

7.1 大模型通信负载（50B Dense、500B-A40 MoE；参数、梯度、Activation、Token 与 KV 状态传输；通信模式、消息大小、通信频率与流量局部性；计算面、参数面、存储面、业务面、控制面与管理面；Scale-Up/Scale-Out/Scale-Across；带宽、时延、Bisection Bandwidth 与拓扑需求）

7.2 互联物理层（SerDes、Lane、Link、NRZ/PAM4；信号完整性、BER、FEC、CRC、Retry；Retimer、Gearbox、PCB、DAC、AEC；传输速率、距离与能耗）

**Scale-Up 互联**

7.3 Scale-Up 架构与语义（Load/Store、Atomic、Memory Mapping、Ordering、Cache Coherence；P2P、DMA、Remote Memory Access；Direct Connect、Full Mesh、Switch Fabric、Multi-plane、Credit-based Flow Control）

7.4 PCIe 与 CXL（PCIe 5.0/6.0/7.0、Root Complex、Switch、TLP、FLIT Mode、P2P、地址映射；CXL.io、CXL.cache、CXL.mem、Memory Expansion、Memory Pooling；设备互联与内存一致性）

7.5 NVLink 与 NVSwitch（NVLink 协议与代际演进、NVLink-C2C、NVLink Fusion；NVSwitch 架构、GPU P2P、内存访问语义、全互联拓扑、NVLink SHARP 与带宽分析）

7.6 Scale-Up 互联演进（UALink、灵衢 UnifiedBus、Scale-Up Ethernet：ESUN、SUE-T；协议语义、交换架构、流控机制、异构互联与规模扩展）

**Scale-Out 网络**

7.7 Scale-Out 网络架构（InfiniBand、Ethernet、网络协议栈；Leaf-Spine、Clos、Fat-Tree、Dragonfly、Torus；Oversubscription、Rail-optimized Architecture、网络拓扑与流量组织）

7.8 RDMA 与 GPUDirect（Verbs、Queue Pair、Completion Queue、Memory Registration；Send/Recv、RDMA Read/Write、RoCEv2、GPUDirect RDMA；Zero-copy、地址映射与同步机制）

7.9 NIC 与 DPU 架构（NIC、SmartNIC、DPU、IPU；硬件架构：DMA Engine、RDMA Engine、Programmable Core、Queue Manager；数据处理：Packet Processing、Transport Offload、Storage Offload；基础设施卸载、异构数据移动与超节点协同；ConnectX、BlueField、Pensando）

7.10 网络交换芯片架构（Switch ASIC、Ingress/Egress Pipeline、Switch Fabric；Packet Buffer、VOQ、Head-of-Line Blocking；Store-and-Forward、Cut-through Switching；Port Radix、Switching Capacity；SHARP、In-Network Computing）

7.11 网络传输与拥塞控制（流量控制：PFC；拥塞反馈与控制：ECN、DCQCN、TIMELY、HPCC、Swift；负载均衡：ECMP、Adaptive Routing、Packet Spraying；Ultra Ethernet、UET、多路径传输与拥塞遥测）

**互联演进与性能分析**

7.12 光互联与交换（硅光、光模块、800G/1.6T/3.2T；光电集成：LPO、NPO、CPO；光交换：OCS、MEMS、光路重构；光电混合网络、带宽密度、传输距离与能耗）

7.13 网络性能分析（P2P Bandwidth/Latency、RDMA Benchmark、链路利用率、Port Counter、ECN/PFC、重传与拥塞热点；50B Dense、500B-A40 MoE 的 TP/EP/DP/PP 通信需求、Scale-Up 域配置、Scale-Out 带宽、拓扑映射与网络瓶颈）

### 第 8 章　AI 存储系统

8.1 存储墙与分层架构（50B Dense、500B-A40 MoE；训练状态、模型权重、激活值、KV Cache 与任务状态；数据生命周期、访问频率与局部性；Capacity/Bandwidth/Latency/IO Wall；Hot/Warm/Cold Data、Data Placement、Caching、Prefetch、Offload；数据分层与搬移成本）

8.2 易失性存储（SRAM、DRAM、DDR、LPDDR、GDDR、HBM；存储单元、Row Buffer、Bank、Rank、Channel、Memory Controller；内存访问、并行读写、刷新机制、带宽与时延）

8.3 非易失性存储（NAND Flash、SLC/MLC/TLC/QLC、3D NAND；Page、Block、Flash Controller、FTL、GC、Wear Leveling；NVMe SSD、HBF、HDD；存储密度、读写放大、访问时延与寿命）

8.4 分布式存储与 IO（Block/File/Object Storage、Metadata、Striping、Replication、Erasure Coding；Lustre、Ceph、DeepSeek 3FS；Direct IO、Async IO、DMA、GPUDirect Storage、NVMe-oF；存储网络与端到端数据通路）

8.5 训练数据加载（Dataset Sharding、Streaming Dataset、DataLoader、Prefetch、Pinned Memory；本地缓存、数据本地性、IO Pipeline；数据吞吐与训练 IO 瓶颈）

8.6 Checkpoint 存储与加载（模型权重、Optimizer State、训练状态；Sharded Checkpoint、Async/Incremental Checkpoint；多级存储与一致性；Parallel Loading、Hierarchical Loading、Resharding；故障恢复与带宽建模）

8.7 模型权重与专家分层存储（Weight Residency、Model Loading、Cold Start；HBM/DRAM/HBF/SSD 分层；MoE Expert Residency、Expert Cache、Offloading、Prefetch；路由感知存储与权重访问优化）

8.8 KV Cache 存储（Active KV、Prefix KV、Session KV；GPU/DRAM/SSD 分层缓存、共享存储、缓存复用与持久化；LMCache、Mooncake Store、HiCache；缓存命中率、数据搬移与重计算成本）

8.9 Agent 存储（Session State、Task Snapshot、Episodic/Semantic/Procedural Memory、Artifact；长期记忆与任务状态持久化；向量、文件与对象存储；Multi-Agent Shared State、版本管理、一致性与存储规模扩展）

8.10 存储容量与性能分析（50B Dense、500B-A40 MoE；训练状态、Checkpoint、模型权重、KV Cache 与 Agent 数据容量；HBM/DRAM/SSD/分布式存储配置、有效带宽、加载时间、数据搬移量、能效与成本优化）

### 第 9 章　AI 集群与超节点

9.1 HPC 到 AI 数据中心（HPC、Supercomputer、AI Cluster、AI Factory；计算集群演进、系统分层与建设模式；计算、通信、存储、供电与散热协同）

9.2 超节点架构（Scale-Up Domain、计算域与通信域、Switch Fabric、内存访问语义、跨机柜扩展；代表架构：NVIDIA NVL72/NVL576、华为 Atlas、AMD Helios、Google TPU Pod；架构对比与扩展边界）

9.3 集群执行架构与数据流（预训练、后训练与推理的集群执行流程；多网络平面：计算面、参数面、存储面、业务面、控制面与管理面；Scale-Up/Scale-Out Fabric、Storage Fabric、In-band/Out-of-Band Management；业务接入、任务分发、训推资源池、权重同步、PD 分离；多平面组网、流量隔离与端到端数据通路）

9.4 AI 服务器与 IO（CPU、GPU/NPU、NIC、DPU；Host 与加速器协同、PCIe Root Complex、PCIe Switch、NUMA、GPU-NIC Affinity；Host DRAM、SOCAMM、CXL Memory Expansion；硬件拓扑、Host 内存路径与数据通路）

9.5 AI 机柜结构（Rack-Scale Architecture、Compute Tray、Switch Tray、Backplane、Blind Mate、Busbar；机柜空间、承重、线缆组织、信号完整性与可维护性）

9.6 供配电与散热（供电体系：变压器、UPS、PDU、PSU、HVDC、800 VDC、BESS；散热体系：风冷、冷板式液冷、浸没式液冷、CDU、冷却回路；功率密度、供电效率、PUE 与 WUE）

9.7 万卡集群建设与交付（Supernode、Pod、Scalable Unit、Cluster；50B Dense、500B-A40 MoE 的芯片、超节点、网络与存储配置；多网络面组网、带宽规划与冗余设计；机房布局、模块化建设、容量规划；硬件可靠性、故障域、Burn-in 与分层交付验收；万卡与十万卡集群案例）

9.8 集群硬件压测（单卡算力与访存测试、单机 IO 测试、超节点通信测试、跨节点网络测试、存储吞吐测试；GEMM、GEMV、P2P、NCCL/HCCL Tests、HPL；计算效率、通信效率、稳定性与硬件瓶颈定位）

9.9 大模型压测与集群评估（50B Dense、500B-A40 MoE 的预训练、后训练与推理压测；MFU、Tokens/s、TTFT、TPOT、Goodput、Scaling Efficiency；MLPerf、集群有效算力、模型扩展线性度、能效与 TCO）

## 第三篇　系统软件

### 第 10 章　AI 编译器与运行时

**编译基础**

10.1 大模型编译与执行（从模型计算到设备执行；Attention/FFN 的计算表示与编译过程；训练算子库、动态推理与静态图执行路径；编译产物、运行时接口与软硬件映射）

10.2 计算架构与编译映射（SIMT 线程映射、SIMD 向量映射、Spatial Dataflow 张量阵列映射；指令与编程模型、Layout、显式数据搬运、片上存储管理；静态与动态调度；GPU、NPU 与数字存算架构对比）

10.3 编译器架构与编译流程（编译分层：Graph Compiler、Tensor Compiler、Kernel Compiler；编译表示：多层 IR、计算图、张量与指令表示；编译流程：Frontend、Middle-end、Backend、Pass、Lowering、AOT/JIT；硬件抽象、目标架构描述、Schedule、Auto-tuning、Cost Model；自动优化与代码生成；LLVM、MLIR、Triton、TileLang、CuTe DSL、AI 辅助算子生成）

**训练编译**

10.4 训练算子库与框架适配（PyTorch Backend、ATen、Dispatcher、Dispatch Key；前向与反向算子、Autograd、Autocast；Custom Operator、算子注册、算子分解、Fallback；算子库交付、算子覆盖与硬件适配）

10.5 训练图编译与优化（torch.compile、TorchDynamo、AOTAutograd、TorchInductor；Graph Capture、Graph Break、Guard、Dynamic Shape；前后向图优化、算子融合、内存规划；SPMD Partitioning、分布式编译与编译缓存）

**推理编译**

10.6 动态推理编译（运行时驱动：vLLM、SGLang、llama.cpp/GGML；Kernel Dispatch、算子库调用、动态 Shape 与 Kernel Specialization；Piecewise Compilation、CUDA Graph、Compilation Cache；编译器与推理引擎协同）

10.7 静态推理图编译（模型转换：torch.export、ONNX、Graph IR；图规范化：算子分解、Functionalization、Shape Inference；全图优化：常量折叠、算子融合、Layout Transformation、量化适配、图分区；AOT 编译与可执行图生成）

10.8 动态图静态化（Dynamic Batch、Variable Sequence Length、动态控制流；Shape Specialization、Bucketing、Padding/Unpadding、Mask、Packed/Ragged Tensor、Bounded Shape；Prefill/Decode 多图编译、KV 状态更新；MoE 动态路由、Token Dispatch/Combine、专家容量与动态计算映射）

10.9 静态图映射（GPU/NPU/数字存算；计算阵列映射、权重驻留、专家放置、Tiling、Layout、Tensorization；全局内存规划、Buffer Allocation/Reuse、Dataflow Scheduling；异构算子协同、异步 Pipeline、指令生成、Command Stream 与 Executable；算力、容量、带宽约束与映射优化）

**设备执行**

10.10 设备 Runtime（Driver、Firmware、Device Runtime；编译产物加载、输入输出绑定、Memory Allocator、Memory Pool；Stream、Event、Command Queue、Host-Device 交互、异步提交、执行开销与同步；算子正确性、数值一致性、执行时延与硬件利用率）

### 第 11 章　集合通信与通算协同

**通信基础**

11.1 分布式计算与通信（参考模型的多设备张量分布；局部计算与全局结果、通信依赖与同步关系；Rank、Process Group；集合通信的输入输出语义、通信量、Algorithm Bandwidth、Bus Bandwidth、执行时间与性能下界）

11.2 集合通信原语与算法（通信原语：AllReduce、AllGather、ReduceScatter、All-to-All/Alltoallv、Broadcast、Send/Recv；通信算法：Ring、Tree、Recursive Doubling、Hierarchical Collective；消息分块、算法复杂度与通信效率）

11.3 集合通信库架构（以 NCCL 为例；Communicator、Topology Discovery、Channel、Collective Kernel、Transport；设备侧通信、CPU Proxy、通信 Buffer 与异步进度管理；算法与协议选择、通信执行流程；Scale-Up/Scale-Out 拓扑映射、分层通信与异构硬件适配）

**大模型通信**

11.4 训练集合通信（DP、TP、PP、SP、CP、EP 的通信模式；参数与梯度同步、Activation 通信；AllReduce、ReduceScatter、AllGather、Gradient Bucket；训练通信量、带宽需求、扩展效率；后训练权重同步与 Resharding）

11.5 推理集合通信（Prefill/Decode 通信特征；TP/EP、Activation 通信、小消息集合通信；低时延 AllReduce、Custom AllReduce、通信图复用；Scale-Up 域内通信、跨域通信；通信时延、TTFT、TPOT 与推理吞吐）

11.6 MoE 通信与负载均衡（Token Dispatch/Combine、All-to-All/Alltoallv；DeepEP、NCCL EP、高吞吐与低时延通信、低精度通信；Expert Placement、Expert Replication、EPLB；Token Skew、Hot Expert、跨超节点通信与专家负载均衡）

**通算协同**

11.7 通算融合与通信优化（Async Collective、Stream/Event、Gradient Overlap；Dispatch/Compute/Combine Pipeline、GEMM-Collective Fusion、Tile-level Overlap；通信编译、Triton-distributed、TileLink；计算与通信资源竞争、联合调度与融合优化）

11.8 通信性能分析（50B Dense、500B-A40 MoE；训练与推理通信量、Scale-Up/Scale-Out 带宽需求、超节点拓扑映射；NCCL Tests、有效带宽、暴露通信时间、通算重叠效率；通信瓶颈与硬件配置优化）

### 第 12 章　预训练

12.1 预训练执行流程（50B Dense、500B-A40 MoE；一次 Training Step 的完整执行：输入数据、Forward、Loss、Backward、Optimizer Step；模型权重、Activation、Gradient、Optimizer State 的生命周期；Global Batch、Microbatch、Gradient Accumulation；单设备执行与分布式训练需求）

**分布式并行**

12.2 数据并行与参数分片（DP、DDP；训练状态分片：Distributed Optimizer、ZeRO-1/2/3、FSDP/FSDP2、Hybrid Sharding；参数、梯度与优化器状态分布；通信重叠、显存优化与扩展效率）

12.3 张量并行与序列并行（TP、SP；Column/Row Parallel、Attention 与 FFN 切分、Activation Sharding；前向与反向计算、AllGather、ReduceScatter；张量切分算法、通算重叠与硬件映射）

12.4 流水线并行（PP、Microbatch、GPipe、1F1B、Interleaved Pipeline、Zero Bubble、DualPipe；Pipeline Bubble、Stage Balance、激活存储；流水线调度算法、双向流水线与通算重叠）

12.5 上下文并行（CP、Ring Attention、Ulysses、Dynamic CP；Variable-length Training、Sequence Packing、Attention Load Balance；序列切分、Attention 通信、长上下文计算与混合架构并行）

12.6 专家并行（EP、Expert Tensor Parallel、Expert Placement；Router、Token Dispatch/Combine、Grouped GEMM、Expert Capacity、EPLB；稀疏计算、动态专家负载、专家并行加速与跨超节点映射）

12.7 多维并行与自动并行（DP/TP/PP/SP/CP/EP 组合；DeviceMesh、DTensor、Parallel Folding；Sharding、Resharding、自动分片、Cost Model、并行策略搜索；计算、显存、通信约束与超节点拓扑映射）

**训练加速**

12.8 低精度训练与优化器（BF16、FP8、MXFP8、NVFP4、MXFP4；Mixed Precision、Block Scaling、Stochastic Rounding、Hadamard Transform；AdamW、Muon、MuonClip、Fused Optimizer；低精度计算、数值稳定性与收敛效率）

12.9 训练加速算法（Attention 加速：FlashAttention、稀疏 Attention；矩阵计算：DeepGEMM、Grouped GEMM、低精度 GEMM；激活优化：Activation Checkpointing、Selective Recomputation、Activation Offload；算子融合、内存复用、计算与访存优化）

12.10 多模态与新型模型训练（VLM、Omni、DiT、Diffusion LM、World Model、VLA；多模态编码与异构模块训练、变长时空序列、视频与音频负载均衡；扩散模型训练、Latent 计算、时空并行；Linear Attention/SSM 并行扫描、Action Expert 联合训练；新型模型架构与分布式训练协同）

**训练系统**

12.11 分布式训练控制与执行（训练控制架构：Controller、Launcher、Worker；集群资源组织、任务分发、分布式进程启动；Rank、World Size、Rendezvous、Process Group、DeviceMesh；模型初始化与分片、数据加载、全局训练执行；控制流、数据流、计算流与通信流；超节点与跨数据中心训练、Scale-Across、分层同步）

12.12 大规模预训练实践（50B Dense、500B-A40 MoE；训练 Token Budget、GPU/NPU 数量、多维并行配置、超节点映射；计算量、显存占用、通信带宽、训练吞吐、MFU、Scaling Efficiency、训练周期、能耗与 TCO）

### 第 13 章　大模型后训练系统

**后训练基础**

13.1 后训练系统架构（50B Dense、500B-A40 MoE；SFT 与蒸馏执行路径简述；一次强化学习更新的完整执行：策略采样、奖励计算、优势估计、轨迹组织与参数更新；Trainer、Rollout Engine、Reward Worker、Trajectory Buffer；训练、推理与奖励资源池；控制流、计算依赖、轨迹流、权重流与执行闭环）

**训推协同**

13.2 训推共置与训推分离（Colocated、Disaggregated、Hybrid Engine；训练与推理资源池、显存复用、训推阶段切换；GPU/NPU/存算芯片异构训推、低精度 Rollout、资源配比与动态资源分配）

13.3 训推同步与一致性（权重同步：Weight Sync、Parameter Broadcast、Resharding、增量权重更新、量化布局与精度转换、权重版本一致性；数值一致性：Training-Inference Mismatch、Logprob Mismatch、Batch Invariance、Kernel Alignment、Deterministic Execution；路由一致性：Router Replay、R3；概率分布校正、Zero-TIM）

**强化学习系统**

13.4 Rollout 推理加速（Parallel Rollout、Group Sampling、Shared Prefix；Continuous Batching、Speculative Decoding 在 RL 中的应用；Long-CoT Rollout、长尾生成、Tail Batching、Partial Rollout、RollPacker；采样并行、有效轨迹生成与推理吞吐优化）

13.5 同步与异步强化学习（Synchronous/Asynchronous RL、Rollout-Training Pipeline；Weight Version、Policy Staleness、Bounded Staleness、Off-policy Correction；异步缓冲、Backpressure、动态调度；AReaL、DORA；训推流水线、有效学习吞吐与 Time to Quality）

13.6 奖励计算与轨迹管理（Reward Model、Rule-based Reward、Verifier；Outcome/Process Reward、Reward Aggregation、Advantage；Trajectory、Logprob、动态采样、有效样本筛选；Context Budget、Trajectory Truncation、数据回流与训练样本构建）

13.7 RL 训练与长轨迹优化（训练序列组织：Sequence Packing、Token-balanced Batching、Response/Loss Mask；损失与梯度计算：Token-level/Sequence-level Loss、Loss Aggregation、Global Token Normalization、分布式梯度聚合；长上下文优化：Dynamic CP、Activation Recomputation；训练负载均衡、梯度计算正确性与学习稳定性）

**知识蒸馏与多模态后训练**

13.8 知识蒸馏系统（Teacher-Student Architecture、Offline Distillation、On-Policy Distillation、Multi-Teacher Distillation、Self-Distillation；教师推理、学生采样与训练、Logit/Trajectory Transfer；教师计算复用、Top-k Logits 压缩；动态数据生成、异构计算与教师学生资源配比）

13.9 多模态与物理 AI 后训练（VLM、Omni、Video RL、DiT/Flow Matching RL、World Model、VLA；多模态编码、时空数据组织、多模态生成与奖励；动作轨迹、Physics Simulation、Simulation Rollout、Real2Sim2Real；异构计算、仿真并行与训练闭环）

### 第 14 章　大模型推理引擎

**推理基础与架构**

14.1 大模型推理执行流程（从输入请求到输出 Token；Prefill 与 Decode 的逐层执行、张量形状、KV 状态生成与更新；Logits Processing、Temperature、Top-k、Top-p、Structured Output 与流式输出；50B Dense、500B-A40 MoE 的大小 Batch 计算与访存分析；推理时延组成、资源消耗与成本瓶颈）

14.2 NVIDIA GPU 推理架构（以 vLLM 为例解释动态推理：Scheduler、KV Cache Manager、Model Runner、Sampler；动态 batch、变长序列与执行元数据；单算子调度、动态 Kernel 分派与算子库；局部图编译、CUDA Graph 与 eager fallback；CPU 调度、Kernel 提交与 CPU/GPU 重叠；SGLang、DeepInfer 等 GPU 引擎的动态推理加速）

14.3 存算 NPU 推理架构（静态图推理、Compiled Model、Device Runtime；模型加载、输入输出绑定、图规格选择、Dynamic Batch、Padding；权重驻留、存算阵列执行、KV Cache 管理、异构算子协同；小 Batch GEMV、大 Batch GEMM、阵列利用率、访存与能效优化；Host Runtime 与预编译图执行协同、推理调度）

**推理调度与存储**

14.4 推理请求调度（Static/Dynamic/Continuous Batching、Iteration-level Scheduling；Chunked Prefill、Token Budget、Admission Control、Preemption；大 Batch 吞吐调度、小 Batch 低时延调度、Batch Size 自适应；异步调度、静态图规格匹配、Padding 开销；SLO-aware Scheduling、吞吐与时延优化）

14.5 KV Cache 管理（PagedAttention、KV Block、Page Table、Copy-on-Write；Prefix Cache、RadixAttention、缓存共享、Eviction；KV Offload、Cache Layout、缓存命中率、数据搬移与重计算成本）

**推理加速算法**

14.6 Attention 加速（Prefill/Decode Attention 计算特征；FlashAttention、FlashDecoding、FlashMLA、FlashInfer；Split-KV、Online Softmax、分块计算、稀疏访问；算子融合、Attention 数据流与访存优化）

14.7 MoE 推理加速（EP/TP/DP、Grouped GEMM、Fused MoE、DeepGEMM、DeepEP；Expert Residency、Expert Cache、Weight Prefetch；专家负载均衡、Dispatch/Compute/Combine Pipeline；大 Batch 专家计算聚合、小 Batch 稀疏专家执行、专家激活覆盖率与权重复用；专家执行优化）

14.8 推测解码与并行生成（Draft Model、Self-Speculation、Speculative Sampling、EAGLE、MTP；Tree Verification、Token Acceptance、状态回滚；动态推测长度、接受率、验证开销与单 Token 成本优化）

14.9 模型转换与推理量化（模型结构转换、权重 Layout、目标硬件适配；量化工具架构：QuantTool、Calibration、精度选择与量化策略；量化算法：PTQ、QAT、GPTQ、AWQ、SmoothQuant；量化对象：Weight-only、Weight-Activation、KV Cache Quantization；FP8、NVFP4、MXFP4、INT4；混合精度、已有量化模型适配、权重打包、低精度计算与量化精度验证）

14.10 长上下文与混合架构推理（KV 状态压缩：MLA；上下文压缩与稀疏访问：NSA、DSA、CSA/HCA、Sliding Window、DeepSelect；递归状态计算：Linear Attention、Gated DeltaNet、KDA、SSM；State Cache、Hybrid KV Cache；状态复用、混合模型执行与长序列加速）

**多模态与新型模型推理**

14.11 多模态大模型推理（VLM、Omni、Vision/Audio/Video Encoder；多模态 Token、Encoder Cache、跨模态计算、变长输入；Streaming Audio、Speech-to-Speech；多模态流式调度、Encoder 与 Backbone 解耦及异构执行）

14.12 迭代生成与动作推理（Diffusion LM、Masked Diffusion、Block Diffusion；DiT、Flow Matching、迭代生成、Step Batching、特征缓存；时空并行、World Model、VLA、Action Chunking；并行生成、实时交互与动作推理）

**并行推理**

14.13 并行推理（推理并行：TP、PP、DP、EP、CP；权重、KV 状态与计算的分片和复制；Prefill 与 Decode 的并行配置、rank 映射与通信域；大 batch 权重复用、小 batch 低时延；显存容量、拓扑、通信与时延约束下的并行选型；50B Dense 与 500B-A40 MoE 配置案例）

### 第 15 章　分布式推理与 Agentic Infra

**分布式推理**

15.1 分布式推理架构（从单引擎到集群推理服务；模型并行、资源池化、请求分发；业务面、控制面、计算面与存储面；分布式推理执行流程、服务吞吐、时延与单 Token 成本）

15.2 推理计算解耦（推理阶段、模型模块与模态计算解耦；PD、AF、AE、EPD 分离；计算负载匹配、状态与中间结果传输、计算流水线；独立扩展、通信开销与资源配比）

15.3 异构推理与调度（GPU、NPU 与数字存算异构资源池；模型状态兼容、KV/Activation 数据传输、跨设备内存访问；计算任务分配、拓扑感知调度、缓存感知路由、动态负载均衡；异构计算协同与服务成本优化）

**个人智能计算**

15.4 云端与个人计算架构（公共计算与个人计算架构；云端大 Batch、高并发、高吞吐；端边小 Batch、低时延、低功耗；共享资源与个人专属资源、个人上下文、本地数据与独立执行环境；算力配置、存储组织、能效与计算成本）

**Agentic Infra**

15.5 Agent 执行架构（从模型请求到智能任务；Agent 执行循环、模型调用、工具交互与反馈；Harness、Runtime、上下文与任务状态管理；任务状态机、事件驱动执行、持续执行、任务暂停与恢复；执行重试与幂等性）

15.6 Agent 计算环境（个人工作空间、计算环境与环境生命周期；CPU/GPU/NPU、文件系统、工具服务与存储；Sandbox、Container、MicroVM；环境隔离、权限控制、状态持久化、CPU/内存/IO 密集型任务与模型推理资源协同）

15.7 Agent 分布式计算（多任务并发与单任务计算扩展；任务分解、依赖关系、关键路径、并行执行、动态委派与结果融合；多 Agent 通信、共享状态与一致性；模型、工具及环境资源池、任务调度与计算预算；Agentic Scaling、Multi-Agent Scaling；任务质量、执行时延与 Cost per Task）

15.8 Agentic RL 系统（真实任务与环境交互；多轮 Rollout、任务轨迹采集、反馈与验证；并行环境、异步执行、环境扩展与计算资源配比；Harnessed Agentic RL、轨迹回流与策略学习闭环）

---

## 写作导航与跨章节边界（Skill 执行附录）

以上为作者提供的完整大纲，原有篇、章、节、知识点及编号保持不变。以下为写作执行规则，不是新增出版目录。

### 1. 使用方法

- 从目标 `reference.md` 的标题和大纲范围定位对应节；以该节知识点为覆盖边界，以 reference.md 为具体研究任务。标题或范围有实质冲突时报告，不自行调整全书目录。
- 优先读取当前节、同章相关节及下面的边界表。无须在每篇正文重复全书背景。必要前置知识简述后引用主讲章节；链接使用实际项目路径，未知路径不编造。
- 第 1 章统一系统概念和性能建模口径；第 1.6 节与 `model-spec.md` 统一参考模型与工作负载。未冻结参数不得自行补为全书标准。
- 以下依赖与边界是编辑导航建议，不要求严格按章节顺序写作或将同一技术限制在唯一一节。跨层内容允许出现，但应服务于不同层次的问题。

### 2. 各章主讲职责

| 章 | 主讲职责 | 关联前置或交叉章节 |
|---|---|---|
| 1 | 全局计算范式、统一性能指标与模型配置 | 全书 |
| 2 | 模型结构、数学机制、张量形状与复杂度 | 1；实现参见 6、10、12、14 |
| 3 | 后训练学习目标、损失、奖励与策略算法 | 2；系统参见 13、15.8 |
| 4 | Agent 决策、规划、上下文、记忆与协同能力 | 2、3；运行基础设施参见 15 |
| 5 | 数据质量、数据生产与配比、评测方法 | 2–4；加载和执行参见 8、12、13 |
| 6 | 芯片计算单元、数据格式、存算、封装与硬件映射 | 1、2；编译和加速参见 10、12、14 |
| 7 | 互联物理层、协议语义、网络拓扑与传输 | 1、6；集群与集合通信参见 9、11 |
| 8 | 存储介质、分层、IO、权重/KV/任务状态持久化 | 1、6、7；运行时管理参见 14、15 |
| 9 | 服务器、机柜、超节点、集群集成、交付与压测 | 6–8；训练与推理实践参见 12–15 |
| 10 | 计算表示、编译转换、代码生成、设备 Runtime | 2、6；引擎执行参见 12、14 |
| 11 | 集合通信语义、算法、库、通算协同与通信性能 | 7、9、10；并行策略参见 12、14 |
| 12 | 预训练执行、多维并行、训练加速与规模化实践 | 2、5–11 |
| 13 | 后训练资源组织、训推协同、轨迹与学习吞吐 | 3、5、8、11、12、14 |
| 14 | 单引擎执行、请求调度、缓存、算子与模型推理加速、多 GPU 并行配置 | 2、6、8、10、11 |
| 15 | 集群推理、异构解耦、个人计算与 Agentic Infra | 4、7–9、13、14 |

### 3. 高频交叉主题的分工

| 主题 | 各节讲解重点 |
|---|---|
| Attention / FlashAttention | 2.1、2.4、2.5：数学与架构；12.9：训练前后向及激活优化；14.6、14.10：Prefill/Decode、访存与状态优化 |
| MoE | 2.6：专家及路由算法；6.9、8.7：权重驻留与硬件/存储映射；11.6：通信及负载均衡；12.6：训练并行；14.7：推理专家执行 |
| 低精度 | 6.2：数值格式与计算表示；10.7：图编译量化适配；12.8：训练精度与收敛；14.9：模型转换、量化算法和部署验证 |
| KV Cache | 2.4：状态来源与复杂度；8.8：分层存储、共享及持久化；14.5：引擎内存分配与缓存管理；14.6、14.10：算子访问与状态压缩；15.2、15.3：跨资源池传输与调度 |
| 并行与通信 | 7：网络机制与带宽；11：通信原语及库实现；12.2–12.7：训练张量切分及执行策略；14.13：推理并行选型；14.7：MoE 专家执行；9：物理集群组织 |
| 编译与 Runtime | 10：IR、Lowering、静态/动态编译与设备执行；14.2、14.3：引擎如何调用并组织这些能力，不重复编译器全流程 |
| 强化学习与蒸馏 | 3：学习算法；5.3、5.4：数据生产与筛选；13：训推协同与执行效率；15.8：Agent 环境扩展与真实任务闭环 |
| 推理与解耦 | 14：单引擎及局部调度；15.1–15.3：集群资源池、跨阶段/模块状态传输与服务成本；9.3：物理集群数据通路；13.2：后训练训推资源组织 |
| Agent | 4：能力机制；8.9：状态与记忆存储；15.5–15.7：Harness、环境、任务调度和分布式执行；3.8：学习算法；15.8：学习基础设施 |
| 性能分析 | 1.5：统一定义与建模；6.1、7.13、8.10、9.8–9.9、11.8、12.12、13–15：按各层工作负载展开，不混淆峰值、理论估算和实测 |
| 多模态与新型模型 | 2.8–2.11：架构和生成机制；5.5：数据；12.10：训练；13.9：后训练；14.11、14.12：推理；15.2：跨模块解耦。必要时使用独立补充案例 |

### 4. 维护

作者更新全书目录时，以新确认的大纲整体替换上方原文，并复核导航映射。未经确认不新增、删除、重命名或重新编号章节。不将本附录自动复制到出版正文。
