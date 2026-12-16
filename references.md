# 《大模型系统》参考资料索引

按作者确认的[全书大纲](outline.md)排列。各节的 `reference.md` 记录写作范围、资料及研究线索，跨章节分工见[写作导航](outline.md#写作导航与跨章节边界skill-执行附录)。

[参考模型规格](model-spec.md)统一记录 50B Dense Transformer 和 500B-A40 MoE Transformer 的工作负载和模型配置。引用性能数据时请注明硬件拓扑、软件版本、精度、 Batch 、序列长度和测量口径。

## 概述：大模型系统

- [0.1 Scaling Law (DONE)](00-Overview/01-ScalingLaws/reference.md)
- [0.2 大模型系统架构 (DONE)](00-Overview/02-SystemArch/reference.md)
- [0.3 大模型计算范式 (DONE)](00-Overview/03-Execution/reference.md)
- [0.4 大模型性能建模 (DONE)](00-Overview/04-Performance/reference.md)
- [0.5 参考大模型 (DONE)](00-Overview/05-Models/reference.md)

## 第一篇 大模型基础

### 第01章 大模型算法架构

**LLM 基础**

- [1.1 Transformer 基本原理 (DONE)](01-Foundations/01-Models/01-Transformer/reference.md)
- [1.2 Tokenization 与位置编码 (DONE)](01-Foundations/01-Models/02-Token&Embedding/reference.md)
- [1.3 大模型生成范式 (DONE)](01-Foundations/01-Models/03-Train&Infer/reference.md)

**Transformer 演进**

- [1.4 Attention 架构演进 (DONE)](01-Foundations/01-Models/04-AttentionVariants/reference.md)
- [1.5 Linear Attention 与混合架构 (DONE)](01-Foundations/01-Models/05-LinearAttention/reference.md)
- [1.6 MoE 专家与稀疏激活 (DONE)](01-Foundations/01-Models/06-MoE/reference.md)
- [1.7 残差连接与循环 Transformer (DONE)](01-Foundations/01-Models/07-Residual&Loops/reference.md)

**新模型架构**

- [1.8 扩散模型与生成架构](01-Foundations/01-Models/08-Diffusion/reference.md)
- [1.9 多模态大模型](01-Foundations/01-Models/09-Multimodal/reference.md)
- [1.10 超越传统 Transformer](01-Foundations/01-Models/10-Predictive/reference.md)
- [1.11 世界模型与具身智能](01-Foundations/01-Models/11-WorldModels/reference.md)

### 第02章 后训练与微调算法

- [2.1 后训练与学习范式](01-Foundations/02-PostTraining/01-PostTrainingFlow/reference.md)

**微调**

- [2.2 监督微调与指令学习](01-Foundations/02-PostTraining/02-InstructionTuning/reference.md)
- [2.3 参数高效微调](01-Foundations/02-PostTraining/03-PEFT/reference.md)
- [2.9 知识蒸馏与能力迁移](01-Foundations/02-PostTraining/09-Distillation/reference.md)
- [2.10 持续学习与能力演进](01-Foundations/02-PostTraining/10-ContinualLearning/reference.md)

**RL 后训练**

- [2.4 奖励与人类偏好](01-Foundations/02-PostTraining/04-PreferenceOpt/reference.md)
- [2.5 强化学习基础](01-Foundations/02-PostTraining/05-RLFoundations/reference.md)
- [2.6 大模型 RL 算法](01-Foundations/02-PostTraining/06-LLMRL/reference.md)
- [2.7 RL 稳定性与探索](01-Foundations/02-PostTraining/07-RLStability/reference.md)
- [2.8 Agentic RL 与长轨迹学习](01-Foundations/02-PostTraining/08-AgenticRL/reference.md)

### 第03章 大模型应用与 Agent

- [3.1 Agent 循环与决策](01-Foundations/03-Agents/01-AgentWorkload/reference.md)
- [3.2 Agent 知识与记忆](01-Foundations/03-Agents/02-ContextEngineering/reference.md)
- [3.3 Agent Harness](01-Foundations/03-Agents/03-AgentApplications/reference.md)
- [3.4 多 Agent 协作](01-Foundations/03-Agents/04-MultiAgent/reference.md)
- [3.5 RSI 递归自改进](01-Foundations/03-Agents/05-RSI/reference.md)


### 第04章 数据工程与模型评估

- [4.1 数据流水线 Pipeline](01-Foundations/04-Data/01-DataPipeline/reference.md)
- [4.2 大模型训练数据](01-Foundations/04-Data/02-DataMix/reference.md)
- [4.3 数据合成与蒸馏](01-Foundations/04-Data/03-DataDistillation/reference.md)
- [4.4 多模态数据](01-Foundations/04-Data/04-MultimodalData/reference.md)
- [4.5 大模型测评](01-Foundations/04-Data/05-ModelEval/reference.md)

## 第二篇 大模型计算硬件

### 第05章 AI 芯片与计算架构

- [5.1 大模型计算负载](02-Hardware/05-Chips/01-ChipWorkloads/reference.md)
- [5.2 计算精度与数据格式](02-Hardware/05-Chips/02-NumericFormats/reference.md)
- [5.3 并行计算与数据流](02-Hardware/05-Chips/03-ParallelDataflow/reference.md)
- [5.4 GPU 微架构](02-Hardware/05-Chips/04-GPUMicroarchitecture/reference.md)
- [5.5 GPU 宏架构](02-Hardware/05-Chips/05-GPUMacroarchitecture/reference.md)
- [5.6 NPU 架构](02-Hardware/05-Chips/06-NPUArchitecture/reference.md)
- [5.7 存算一体计算原理](02-Hardware/05-Chips/07-NearMemory/reference.md)
- [5.8 数字存算计算架构](02-Hardware/05-Chips/08-DigitalCIM/reference.md)
- [5.9 大模型存算芯片架构](02-Hardware/05-Chips/09-LLMCIM/reference.md)
- [5.10 先进封装与 Chiplet](02-Hardware/05-Chips/10-Chiplets/reference.md)

### 第06章 AI 互联与网络

**公共互联基础**

- [6.1 大模型通信负载](02-Hardware/06-Networks/01-NetworkModel/reference.md)
- [6.2 互联物理层](02-Hardware/06-Networks/02-PhysicalLayer/reference.md)

**Scale-Up 互联**

- [6.3 Scale-Up 架构与语义](02-Hardware/06-Networks/03-ScaleUpSemantics/reference.md)
- [6.4 PCIe 与 CXL](02-Hardware/06-Networks/04-PCIeCXL/reference.md)
- [6.5 NVLink 与 NVSwitch](02-Hardware/06-Networks/05-NVLink/reference.md)
- [6.6 Scale-Up 互联演进](02-Hardware/06-Networks/06-OpenScaleUp/reference.md)

**Scale-Out 网络**

- [6.7 Scale-Out 网络架构](02-Hardware/06-Networks/07-ScaleOut/reference.md)
- [6.8 RDMA 与 GPUDirect](02-Hardware/06-Networks/08-RDMA/reference.md)
- [6.9 NIC 与 DPU 架构](02-Hardware/06-Networks/09-NICDPU/reference.md)
- [6.10 网络交换芯片架构](02-Hardware/06-Networks/10-SwitchASIC/reference.md)
- [6.11 网络传输与拥塞控制](02-Hardware/06-Networks/11-Congestion/reference.md)

**互联演进与性能分析**

- [6.12 光互联与交换](02-Hardware/06-Networks/12-Optics/reference.md)
- [6.13 网络性能分析](02-Hardware/06-Networks/13-NetworkPerformance/reference.md)

### 第07章 AI 存储系统

- [7.1 存储墙与分层架构](02-Hardware/07-Storage/01-StorageModel/reference.md)
- [7.2 易失性存储](02-Hardware/07-Storage/02-VolatileMemory/reference.md)
- [7.3 非易失性存储](02-Hardware/07-Storage/03-NonVolatileMemory/reference.md)
- [7.4 分布式存储与 IO](02-Hardware/07-Storage/04-DistributedIO/reference.md)
- [7.5 训练数据加载](02-Hardware/07-Storage/05-DataLoading/reference.md)
- [7.6 Checkpoint 存储与加载](02-Hardware/07-Storage/06-Checkpoints/reference.md)
- [7.7 模型权重与专家分层存储](02-Hardware/07-Storage/07-ExpertStorage/reference.md)
- [7.8 KV Cache 存储](02-Hardware/07-Storage/08-KVStorage/reference.md)
- [7.9 Agent 存储](02-Hardware/07-Storage/09-AgentState/reference.md)
- [7.10 存储容量与性能分析](02-Hardware/07-Storage/10-StoragePerformance/reference.md)

### 第08章 AI 集群与超节点

- [8.1 HPC 到 AI 数据中心](02-Hardware/08-Clusters/01-AIFactory/reference.md)
- [8.2 超节点架构](02-Hardware/08-Clusters/02-Supernodes/reference.md)
- [8.3 集群执行架构与数据流](02-Hardware/08-Clusters/03-ClusterExecution/reference.md)
- [8.4 AI 服务器与 IO](02-Hardware/08-Clusters/04-ServerIO/reference.md)
- [8.5 AI 机柜结构](02-Hardware/08-Clusters/05-RackArchitecture/reference.md)
- [8.6 供配电与散热](02-Hardware/08-Clusters/06-PowerCooling/reference.md)
- [8.7 万卡集群建设与交付](02-Hardware/08-Clusters/07-ClusterDelivery/reference.md)
- [8.8 集群硬件压测](02-Hardware/08-Clusters/08-HardwareBenchmarks/reference.md)
- [8.9 大模型压测与集群评估](02-Hardware/08-Clusters/09-ModelBenchmarks/reference.md)

## 第三篇 大模型系统软件

### 第09章 AI 编译器与运行时

**编译基础**

- [9.1 大模型编译与执行](03-Software/09-Compilers/01-ExecutionFlow/reference.md)
- [9.2 计算架构与编译映射](03-Software/09-Compilers/02-ComputeMapping/reference.md)
- [9.3 编译器架构与编译流程](03-Software/09-Compilers/03-CompilerPipeline/reference.md)

**训练编译**

- [9.4 训练算子库与框架适配](03-Software/09-Compilers/04-TrainingLibraries/reference.md)
- [9.5 训练图编译与优化](03-Software/09-Compilers/05-TrainingGraph/reference.md)

**推理编译**

- [9.6 动态推理编译](03-Software/09-Compilers/06-DynamicInference/reference.md)
- [9.7 静态推理图编译](03-Software/09-Compilers/07-StaticInference/reference.md)
- [9.8 动态图静态化](03-Software/09-Compilers/08-GraphSpecialization/reference.md)
- [9.9 静态图映射](03-Software/09-Compilers/09-StaticMapping/reference.md)

**设备执行**

- [9.10 设备 Runtime](03-Software/09-Compilers/10-DeviceRuntime/reference.md)

### 第10章 集合通信与通算协同

**通信基础**

- [10.1 分布式计算与通信](03-Software/10-Collectives/01-CollectiveModel/reference.md)
- [10.2 集合通信原语与算法](03-Software/10-Collectives/02-Primitives/reference.md)
- [10.3 集合通信库架构](03-Software/10-Collectives/03-CollectiveLibraries/reference.md)

**大模型通信**

- [10.4 训练集合通信](03-Software/10-Collectives/04-TrainingCollectives/reference.md)
- [10.5 推理集合通信](03-Software/10-Collectives/05-InferenceCollectives/reference.md)
- [10.6 MoE 通信与负载均衡](03-Software/10-Collectives/06-MoECollectives/reference.md)

**通算协同**

- [10.7 通算融合与通信优化](03-Software/10-Collectives/07-ComputeOverlap/reference.md)
- [10.8 通信性能分析](03-Software/10-Collectives/08-CommPerformance/reference.md)

### 第11章 预训练

- [11.1 预训练执行流程](03-Software/11-PreTraining/01-TrainingFlow/reference.md)

**分布式并行**

- [11.2 数据并行与参数分片](03-Software/11-PreTraining/02-DataParallel/reference.md)
- [11.3 张量并行与序列并行](03-Software/11-PreTraining/03-TensorSeqParallel/reference.md)
- [11.4 流水线并行](03-Software/11-PreTraining/04-PipelineParallel/reference.md)
- [11.5 上下文并行](03-Software/11-PreTraining/05-ContextParallel/reference.md)
- [11.6 专家并行](03-Software/11-PreTraining/06-ExpertParallel/reference.md)
- [11.7 多维并行与自动并行](03-Software/11-PreTraining/07-AutomaticParallelism/reference.md)

**训练加速**

- [11.8 低精度训练与优化器](03-Software/11-PreTraining/08-LowPrecision/reference.md)
- [11.9 训练加速算法](03-Software/11-PreTraining/09-TrainingAcceleration/reference.md)
- [11.10 多模态与新型模型训练](03-Software/11-PreTraining/10-MultimodalTraining/reference.md)

**训练系统**

- [11.11 分布式训练控制与执行](03-Software/11-PreTraining/11-TrainingControl/reference.md)
- [11.12 大规模预训练实践](03-Software/11-PreTraining/12-TrainingCases/reference.md)

### 第12章 大模型后训练系统

**后训练基础**

- [12.1 后训练系统架构](03-Software/12-RLSystems/01-RLFlow/reference.md)

**训推协同**

- [12.2 训推共置与训推分离](03-Software/12-RLSystems/02-RolloutPlacement/reference.md)
- [12.3 训推同步与一致性](03-Software/12-RLSystems/03-WeightSync/reference.md)

**强化学习系统**

- [12.4 Rollout 推理加速](03-Software/12-RLSystems/04-RolloutServing/reference.md)
- [12.5 同步与异步强化学习](03-Software/12-RLSystems/05-AsyncRL/reference.md)
- [12.6 奖励计算与轨迹管理](03-Software/12-RLSystems/06-RewardTrajectories/reference.md)
- [12.7 RL 训练与长轨迹优化](03-Software/12-RLSystems/07-LongTrajectoryTraining/reference.md)

**知识蒸馏与多模态后训练**

- [12.8 知识蒸馏系统](03-Software/12-RLSystems/08-DistillationSystems/reference.md)
- [12.9 多模态与物理 AI 后训练](03-Software/12-RLSystems/09-PhysicalAI/reference.md)

### 第13章 大模型推理引擎

**推理基础与架构**

- [13.1 大模型推理执行流程](03-Software/13-Inference/01-InferenceFlow/reference.md)
- [13.2 NVIDIA GPU 推理架构](03-Software/13-Inference/02-GPUInference/reference.md)
- [13.3 存算 NPU 推理架构](03-Software/13-Inference/03-CIMInference/reference.md)

**推理调度与存储**

- [13.4 推理请求调度](03-Software/13-Inference/04-EngineScheduling/reference.md)
- [13.5 KV Cache 管理](03-Software/13-Inference/05-KVCache/reference.md)

**推理加速算法**

- [13.6 Attention 加速](03-Software/13-Inference/06-AttentionAcceleration/reference.md)
- [13.7 MoE 推理加速](03-Software/13-Inference/07-MoEInference/reference.md)
- [13.8 推测 Decode与并行生成](03-Software/13-Inference/08-SpecDec/reference.md)
- [13.9 模型转换与推理量化](03-Software/13-Inference/09-QuantInference/reference.md)
- [13.10 长上下文与混合架构推理](03-Software/13-Inference/10-LongContext/reference.md)

**多模态与新型模型推理**

- [13.11 多模态大模型推理](03-Software/13-Inference/11-MultimodalInference/reference.md)
- [13.12 迭代生成与动作推理](03-Software/13-Inference/12-IterativeInference/reference.md)

**并行推理**

- [13.13 并行推理](03-Software/13-Inference/13-ParallelInference/reference.md)

### 第14章 分布式推理与 Agentic Infra

**分布式推理**

- [14.1 分布式推理架构](03-Software/14-DistributedServing/01-DistributedModel/reference.md)
- [14.2 推理计算解耦](03-Software/14-DistributedServing/02-InferenceDisaggregation/reference.md)
- [14.3 异构推理与调度](03-Software/14-DistributedServing/03-HeterogeneousScheduling/reference.md)

**个人智能计算**

- [14.4 云端与个人计算架构](03-Software/14-DistributedServing/04-CloudPersonalCompute/reference.md)

**Agentic Infra**

- [14.5 Agent 执行架构](03-Software/14-DistributedServing/05-AgentExecution/reference.md)
- [14.6 Agent 计算环境](03-Software/14-DistributedServing/06-AgentEnvironment/reference.md)
- [14.7 Agent 分布式计算](03-Software/14-DistributedServing/07-DistributedAgents/reference.md)
- [14.8 Agentic RL 系统](03-Software/14-DistributedServing/08-AgenticRLSystems/reference.md)
