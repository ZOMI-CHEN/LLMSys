<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.1 后训练系统架构

**大纲范围**　50B Dense、500B-A40 MoE；SFT 与蒸馏执行路径简述；一次强化学习更新的完整执行：策略采样、奖励计算、优势估计、轨迹组织与参数更新；Trainer、Rollout Engine、Reward Worker、Trajectory Buffer；训练、推理与奖励资源池；控制流、计算依赖、轨迹流、权重流与执行闭环

## 后训练完整执行流程

**贯穿模型写作切入点**　给两模型画 SFT 与 RLVR 的进程图，标注 prompt、样本、reward 和权重的传输方向。

### SFT、RLVR 与 Reward

- **技术博客** [A Guide to Reinforcement Learning Post-Training for LLMs](<https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms>) — 按实际后训练步骤对照 PPO、DPO、GRPO 等目标和工程成本。
- **工程案例** [Hugging Face Open R1](<https://github.com/huggingface/open-r1>) — 用 recipe 区分监督、GRPO、生成数据与评测四条流水线。
- **官方资料** [Hugging Face TRL SFT Trainer](<https://huggingface.co/docs/trl/sft_trainer>) — 官方文档。查 chat format、packing、loss mask 与 PEFT 集成。
- **论文** [DeepSeek-R1](<https://arxiv.org/abs/2501.12948>) — 技术报告。追踪 R1-Zero、冷启动、多阶段 RL 与小模型蒸馏的关系。

### Rollout Worker、Trainer 与 Policy Update

- **工程教程** [NVIDIA NeMo RL: An In-Depth Walkthrough of PPO](<https://docs.nvidia.com/nemo/rl/nightly/guides/ppo.html>) — 逐步追踪 sampled responses、优势计算、actor/critic 和参考策略。
- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **论文** [HybridFlow: A Flexible and Efficient RLHF Framework](<https://arxiv.org/abs/2409.19256>) — 原始论文。读控制流、训练–生成 resharding 与资源放置。
- **官方资料** [verl official documentation](<https://verl.readthedocs.io/en/latest/>) — 官方文档。对照 trainer、rollout、reward manager 与 FSDP/Megatron backend。

### 训推流水线与队列背压 {#policy-queues}

假设生成侧用版本 $v$ 采出一批回答，验证侧按题收齐分数，训练侧算出优势并更新到 $v+1$。同步执行时，生成侧要等新权重发布才能开始下一轮。若旧版本继续采样，提交时训练侧已经走到 $v+3$，这批数据虽然在线产生，却落后了三个版本。

生成端同一序列要逐 Token 解码，训练端已知整条轨迹，可以并行处理各位置再算梯度。对同步组批，最慢的长回答或工具调用可阻塞整轮。异步流水可以重叠不同批次，但采样权重可能已落后于训练权重。轨迹可带行为版本、有效 Token 掩码、采样 Log Probability 和奖励版本，以定位分布偏移。

对可重叠的三个专用阶段，用 $\mu_g,\mu_r,\mu_u$ 表示每秒可处理的完整轨迹数。稳定产出上限由三者的最小值限制。令前两阶段向学习侧的持续供给为 $\lambda=\min(\mu_g,\mu_r)$。在反馈供给恒定、空队列起步的流体近似下，无界缓冲的积压为 $Q(t)=(\lambda-\mu_u)_+t$。有界缓冲填满后，上游要降速、等待或按规则舍弃。$Q/\mu_u$ 估计排队时间，策略版本差还取决于这段时间内实际发布了几次权重。

<iframe src="images/policy-queues.html" title="合成训推时间线、吞吐与队列背压" style="width:100%;height:900px;border:0;display:block"></iframe>

实验以三批等量轨迹对照同步执行和各阶段可重叠的时间线，同时给出流体积压。默认每批 32 条，生成、检查和更新速率分别为 16、32、8 条/秒。首批分别用 2、1、4 秒，同步序列 7 秒一批。流水稳态上限为 8 条/秒，计划供给的 16 条/秒中有一半超出学习能力。持续供给后 10 秒累积 80 条。三批同步执行共 21 秒，重叠执行时首批仍需 7 秒，随后每隔 4 秒完成一批，总计 15 秒。

切到工具调用，默认每批多等 3 秒，反馈能力降为 $32/(1+3)=8$ 条/秒，恰好与训练持平。此时待训练队列停止增长，待验证队列却每秒多 8 条。两条队列的增长率分别为 $[\min(\mu_g,\mu_r)-\mu_u]_+$ 和 $[\mu_g-\mu_r]_+$，其中 $[z]_+=\max(z,0)$。时间线只画三批，队列曲线假定持续供给、无限缓冲。后一条曲线不能直接当作三批运行结束时的剩余量。

这里假设三段分别使用专用资源，可以理想重叠。21 秒与 15 秒来自合成调度，不代表真实训练加速比，也无法据此推断模型收敛时间。

## 强化学习训练框架

**贯穿模型写作切入点**　把两模型的 DP/TP/EP 放到实际框架进程图中，比较后端和 rollout 选择。

### VeRL、FSDP 与 Megatron

- **代码教程** [PyTorch: Getting Started with FSDP2](<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>) — 顺着 fully_shard、prefetch、分布式状态与 MixedPrecisionPolicy 的例子理解通信。
- **工程解读** [NeMo RL: Training Backends](<https://docs.nvidia.com/nemo/rl/latest/design-docs/training-backends.html>) — 比较 Megatron 和 DTensor 后端的建模接口、状态分片和兼容性。
- **官方资料** [verl official documentation](<https://verl.readthedocs.io/en/latest/>) — 官方文档。对照 trainer、rollout、reward manager 与 FSDP/Megatron backend。
- **工程教程** [Megatron Core parallelism strategies](<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html>) — 官方指南。比较 DP、TP、PP、CP、EP 和支持的组合。

### OpenRLHF、Slime 与 Ray

- **工程教程** [AReaL: Agentic RL Tutorial](<https://github.com/areal-project/AReaL/blob/main/docs/en/tutorial/agentic_rl.md>) — 看多轮采样、环境奖励、异步轨迹收集以及与 trainer 的边界。
- **工程解读** [NeMo RL: Colocated PPO Streaming](<https://docs.nvidia.com/nemo/rl/nightly/design-docs/ppo-colocated-streaming.html>) — 用 trainer 与 generator 共置的内存复用、权重更新与数据传输时序解释开销。
- **源码教程** [OpenRLHF](<https://github.com/OpenRLHF/OpenRLHF>) — 官方实现。查 Ray actor、vLLM rollout、并行模式和在线 RL。
- **源码教程** [slime: an LLM post-training framework](<https://github.com/THUDM/slime>) — 官方实现。看 Megatron 和 SGLang 间的权重、数据和资源组织。
- **官方资料** [Ray placement groups](<https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>) — 官方文档。比较 PACK、SPREAD 和成组预留。
