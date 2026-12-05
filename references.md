# 《大模型系统》参考资料索引

按作者确认的[全书大纲](outline.md)排列。各节的 `reference.md` 记录写作范围、资料及研究线索，跨章节分工见[写作导航](outline.md#写作导航与跨章节边界skill-执行附录)。

[参考模型规格](model-spec.md)统一记录 50B Dense Transformer 和 500B-A40 MoE Transformer 的工作负载和模型配置。引用性能数据时请注明硬件拓扑、软件版本、精度、批量、序列长度和测量口径。

## 第一篇 大模型基础

### 第01章 大模型系统概述

- [1.1 大模型发展与计算范式](01-Foundations/01-SystemOverview/01-SystemEvolution/reference.md)
- [1.2 Scaling Law 与扩展范式](01-Foundations/01-SystemOverview/02-ScalingLaws/reference.md)
- [1.3 大模型系统架构](01-Foundations/01-SystemOverview/03-SystemArchitecture/reference.md)
- [1.4 大模型执行范式](01-Foundations/01-SystemOverview/04-ExecutionParadigms/reference.md)
- [1.5 评价指标与性能建模](01-Foundations/01-SystemOverview/05-PerformanceModel/reference.md)
- [1.6 贯穿全文的参考模型](01-Foundations/01-SystemOverview/06-ModelCases/reference.md)

### 第02章 大模型算法架构

- [2.1 Transformer 基本原理 (DONE)](01-Foundations/02-ModelArchitecture/01-TransformerBase/reference.md)
- [2.2 Tokenization 与位置编码 (DONE)](01-Foundations/02-ModelArchitecture/02-TokenPosEncoding/reference.md)
- [2.3 大模型生成范式 (DONE)](01-Foundations/02-ModelArchitecture/03-TrainingObjectives/reference.md)
- [2.4 Attention 架构演进 (DONE)](01-Foundations/02-ModelArchitecture/04-AttentionVariants/reference.md)
- [2.5 Linear Attention 与混合架构 (DONE)](01-Foundations/02-ModelArchitecture/05-LinearAttention/reference.md)
- [2.6 MoE 专家与稀疏激活 (DONE)](01-Foundations/02-ModelArchitecture/06-MoE/reference.md)
- [2.7 残差连接与循环 Transformer (DONE)](01-Foundations/02-ModelArchitecture/07-ResidualLoops/reference.md)
- [2.8 扩散模型与生成架构 (DONE)](01-Foundations/02-ModelArchitecture/08-DiffusionLM/reference.md)
- [2.9 多模态大模型](01-Foundations/02-ModelArchitecture/09-Multimodal/reference.md)
- [2.10 新架构与预测式学习](01-Foundations/02-ModelArchitecture/10-PredictiveArchitectures/reference.md)
- [2.11 世界模型与具身智能](01-Foundations/02-ModelArchitecture/11-WorldModels/reference.md)

### 第03章 后训练与微调算法

- [3.1 后训练与学习范式](01-Foundations/03-PostTraining/01-PostTrainingFlow/reference.md)
- [3.2 指令微调](01-Foundations/03-PostTraining/02-InstructionTuning/reference.md)
- [3.3 参数微调](01-Foundations/03-PostTraining/03-PEFT/reference.md)
- [3.4 奖励建模与偏好优化](01-Foundations/03-PostTraining/04-PreferenceOpt/reference.md)
- [3.5 强化学习基础](01-Foundations/03-PostTraining/05-RLFoundations/reference.md)
- [3.6 大模型 RL 算法](01-Foundations/03-PostTraining/06-LLMRL/reference.md)
- [3.7 RL 稳定性与探索](01-Foundations/03-PostTraining/07-RLStability/reference.md)
- [3.8 Agentic RL 与长轨迹学习](01-Foundations/03-PostTraining/08-AgenticRL/reference.md)
- [3.9 知识蒸馏与能力迁移](01-Foundations/03-PostTraining/09-Distillation/reference.md)
- [3.10 持续学习与能力演进](01-Foundations/03-PostTraining/10-ContinualLearning/reference.md)

### 第04章 大模型应用与 Agent

- [4.1 Agent 计算范式](01-Foundations/04-Agents/01-AgentWorkload/reference.md)
- [4.2 任务规划与推理决策](01-Foundations/04-Agents/02-AgentPlanning/reference.md)
- [4.3 上下文与知识增强](01-Foundations/04-Agents/03-ContextEngineering/reference.md)
- [4.4 记忆与经验学习](01-Foundations/04-Agents/04-AgentMemory/reference.md)
- [4.5 多 Agent 协同](01-Foundations/04-Agents/05-MultiAgent/reference.md)
- [4.6 RSI 与自我进化](01-Foundations/04-Agents/06-RSI/reference.md)

### 第05章 数据工程与模型评估

- [5.1 数据流水线与质量控制](01-Foundations/05-DataEvaluation/01-DataPipeline/reference.md)
- [5.2 数据配比与训练喂入](01-Foundations/05-DataEvaluation/02-DataMix/reference.md)
- [5.3 数据蒸馏](01-Foundations/05-DataEvaluation/03-DataDistillation/reference.md)
- [5.4 后训练数据与自我对话](01-Foundations/05-DataEvaluation/04-PostTrainData/reference.md)
- [5.5 多模态数据工程](01-Foundations/05-DataEvaluation/05-MultimodalData/reference.md)
- [5.6 模型评测](01-Foundations/05-DataEvaluation/06-ModelEval/reference.md)

## 第二篇 计算硬件

### 第06章 AI 芯片与计算架构

- [6.1 大模型计算负载](02-Hardware/06-Chips/01-ChipWorkloads/reference.md)
- [6.2 计算精度与数据格式](02-Hardware/06-Chips/02-NumericFormats/reference.md)
- [6.3 并行计算与数据流](02-Hardware/06-Chips/03-ParallelDataflow/reference.md)
- [6.4 GPU 微架构](02-Hardware/06-Chips/04-GPUMicroarchitecture/reference.md)
- [6.5 GPU 宏架构](02-Hardware/06-Chips/05-GPUMacroarchitecture/reference.md)
- [6.6 NPU 架构](02-Hardware/06-Chips/06-NPUArchitecture/reference.md)
- [6.7 存算一体计算原理](02-Hardware/06-Chips/07-NearMemory/reference.md)
- [6.8 数字存算计算架构](02-Hardware/06-Chips/08-DigitalCIM/reference.md)
- [6.9 大模型存算芯片架构](02-Hardware/06-Chips/09-LLMCIM/reference.md)
- [6.10 先进封装与 Chiplet](02-Hardware/06-Chips/10-Chiplets/reference.md)

### 第07章 AI 互联与网络

**公共互联基础**

- [7.1 大模型通信负载](02-Hardware/07-Networks/01-NetworkModel/reference.md)
- [7.2 互联物理层](02-Hardware/07-Networks/02-PhysicalLayer/reference.md)

**Scale-Up 互联**

- [7.3 Scale-Up 架构与语义](02-Hardware/07-Networks/03-ScaleUpSemantics/reference.md)
- [7.4 PCIe 与 CXL](02-Hardware/07-Networks/04-PCIeCXL/reference.md)
- [7.5 NVLink 与 NVSwitch](02-Hardware/07-Networks/05-NVLink/reference.md)
- [7.6 Scale-Up 互联演进](02-Hardware/07-Networks/06-OpenScaleUp/reference.md)

**Scale-Out 网络**

- [7.7 Scale-Out 网络架构](02-Hardware/07-Networks/07-ScaleOut/reference.md)
- [7.8 RDMA 与 GPUDirect](02-Hardware/07-Networks/08-RDMA/reference.md)
- [7.9 NIC 与 DPU 架构](02-Hardware/07-Networks/09-NICDPU/reference.md)
- [7.10 网络交换芯片架构](02-Hardware/07-Networks/10-SwitchASIC/reference.md)
- [7.11 网络传输与拥塞控制](02-Hardware/07-Networks/11-Congestion/reference.md)

**互联演进与性能分析**

- [7.12 光互联与交换](02-Hardware/07-Networks/12-Optics/reference.md)
- [7.13 网络性能分析](02-Hardware/07-Networks/13-NetworkPerformance/reference.md)

### 第08章 AI 存储系统

- [8.1 存储墙与分层架构](02-Hardware/08-Storage/01-StorageModel/reference.md)
- [8.2 易失性存储](02-Hardware/08-Storage/02-VolatileMemory/reference.md)
- [8.3 非易失性存储](02-Hardware/08-Storage/03-NonVolatileMemory/reference.md)
- [8.4 分布式存储与 IO](02-Hardware/08-Storage/04-DistributedIO/reference.md)
- [8.5 训练数据加载](02-Hardware/08-Storage/05-DataLoading/reference.md)
- [8.6 Checkpoint 存储与加载](02-Hardware/08-Storage/06-Checkpoints/reference.md)
- [8.7 模型权重与专家分层存储](02-Hardware/08-Storage/07-ExpertStorage/reference.md)
- [8.8 KV Cache 存储](02-Hardware/08-Storage/08-KVStorage/reference.md)
- [8.9 Agent 存储](02-Hardware/08-Storage/09-AgentState/reference.md)
- [8.10 存储容量与性能分析](02-Hardware/08-Storage/10-StoragePerformance/reference.md)

### 第09章 AI 集群与超节点

- [9.1 HPC 到 AI 数据中心](02-Hardware/09-Clusters/01-AIFactory/reference.md)
- [9.2 超节点架构](02-Hardware/09-Clusters/02-Supernodes/reference.md)
- [9.3 集群执行架构与数据流](02-Hardware/09-Clusters/03-ClusterExecution/reference.md)
- [9.4 AI 服务器与 IO](02-Hardware/09-Clusters/04-ServerIO/reference.md)
- [9.5 AI 机柜结构](02-Hardware/09-Clusters/05-RackArchitecture/reference.md)
- [9.6 供配电与散热](02-Hardware/09-Clusters/06-PowerCooling/reference.md)
- [9.7 万卡集群建设与交付](02-Hardware/09-Clusters/07-ClusterDelivery/reference.md)
- [9.8 集群硬件压测](02-Hardware/09-Clusters/08-HardwareBenchmarks/reference.md)
- [9.9 大模型压测与集群评估](02-Hardware/09-Clusters/09-ModelBenchmarks/reference.md)

## 第三篇 系统软件

### 第10章 AI 编译器与运行时

**编译基础**

- [10.1 大模型编译与执行](03-Software/10-Compilers/01-ExecutionFlow/reference.md)
- [10.2 计算架构与编译映射](03-Software/10-Compilers/02-ComputeMapping/reference.md)
- [10.3 编译器架构与编译流程](03-Software/10-Compilers/03-CompilerPipeline/reference.md)

**训练编译**

- [10.4 训练算子库与框架适配](03-Software/10-Compilers/04-TrainingLibraries/reference.md)
- [10.5 训练图编译与优化](03-Software/10-Compilers/05-TrainingGraph/reference.md)

**推理编译**

- [10.6 动态推理编译](03-Software/10-Compilers/06-DynamicInference/reference.md)
- [10.7 静态推理图编译](03-Software/10-Compilers/07-StaticInference/reference.md)
- [10.8 动态图静态化](03-Software/10-Compilers/08-GraphSpecialization/reference.md)
- [10.9 静态图映射](03-Software/10-Compilers/09-StaticMapping/reference.md)

**设备执行**

- [10.10 设备 Runtime](03-Software/10-Compilers/10-DeviceRuntime/reference.md)

### 第11章 集合通信与通算协同

**通信基础**

- [11.1 分布式计算与通信](03-Software/11-Collectives/01-CollectiveModel/reference.md)
- [11.2 集合通信原语与算法](03-Software/11-Collectives/02-Primitives/reference.md)
- [11.3 集合通信库架构](03-Software/11-Collectives/03-CollectiveLibraries/reference.md)

**大模型通信**

- [11.4 训练集合通信](03-Software/11-Collectives/04-TrainingCollectives/reference.md)
- [11.5 推理集合通信](03-Software/11-Collectives/05-InferenceCollectives/reference.md)
- [11.6 MoE 通信与负载均衡](03-Software/11-Collectives/06-MoECollectives/reference.md)

**通算协同**

- [11.7 通算融合与通信优化](03-Software/11-Collectives/07-ComputeOverlap/reference.md)
- [11.8 通信性能分析](03-Software/11-Collectives/08-CommPerformance/reference.md)

### 第12章 预训练

- [12.1 预训练执行流程](03-Software/12-PreTraining/01-TrainingFlow/reference.md)

**分布式并行**

- [12.2 数据并行与参数分片](03-Software/12-PreTraining/02-DataParallel/reference.md)
- [12.3 张量并行与序列并行](03-Software/12-PreTraining/03-TensorSeqParallel/reference.md)
- [12.4 流水线并行](03-Software/12-PreTraining/04-PipelineParallel/reference.md)
- [12.5 上下文并行](03-Software/12-PreTraining/05-ContextParallel/reference.md)
- [12.6 专家并行](03-Software/12-PreTraining/06-ExpertParallel/reference.md)
- [12.7 多维并行与自动并行](03-Software/12-PreTraining/07-AutomaticParallelism/reference.md)

**训练加速**

- [12.8 低精度训练与优化器](03-Software/12-PreTraining/08-LowPrecision/reference.md)
- [12.9 训练加速算法](03-Software/12-PreTraining/09-TrainingAcceleration/reference.md)
- [12.10 多模态与新型模型训练](03-Software/12-PreTraining/10-MultimodalTraining/reference.md)

**训练系统**

- [12.11 分布式训练控制与执行](03-Software/12-PreTraining/11-TrainingControl/reference.md)
- [12.12 大规模预训练实践](03-Software/12-PreTraining/12-TrainingCases/reference.md)

### 第13章 大模型后训练系统

**后训练基础**

- [13.1 后训练系统架构](03-Software/13-RLSystems/01-RLFlow/reference.md)

**训推协同**

- [13.2 训推共置与训推分离](03-Software/13-RLSystems/02-RolloutPlacement/reference.md)
- [13.3 训推同步与一致性](03-Software/13-RLSystems/03-WeightSync/reference.md)

**强化学习系统**

- [13.4 Rollout 推理加速](03-Software/13-RLSystems/04-RolloutServing/reference.md)
- [13.5 同步与异步强化学习](03-Software/13-RLSystems/05-AsyncRL/reference.md)
- [13.6 奖励计算与轨迹管理](03-Software/13-RLSystems/06-RewardTrajectories/reference.md)
- [13.7 RL 训练与长轨迹优化](03-Software/13-RLSystems/07-LongTrajectoryTraining/reference.md)

**知识蒸馏与多模态后训练**

- [13.8 知识蒸馏系统](03-Software/13-RLSystems/08-DistillationSystems/reference.md)
- [13.9 多模态与物理 AI 后训练](03-Software/13-RLSystems/09-PhysicalAI/reference.md)

### 第14章 大模型推理引擎

**推理基础与架构**

- [14.1 大模型推理执行流程](03-Software/14-Inference/01-InferenceFlow/reference.md)
- [14.2 NVIDIA GPU 推理架构](03-Software/14-Inference/02-GPUInference/reference.md)
- [14.3 存算 NPU 推理架构](03-Software/14-Inference/03-CIMInference/reference.md)

**推理调度与存储**

- [14.4 推理请求调度](03-Software/14-Inference/04-EngineScheduling/reference.md)
- [14.5 KV Cache 管理](03-Software/14-Inference/05-KVCache/reference.md)

**推理加速算法**

- [14.6 Attention 加速](03-Software/14-Inference/06-AttentionAcceleration/reference.md)
- [14.7 MoE 推理加速](03-Software/14-Inference/07-MoEInference/reference.md)
- [14.8 推测解码与并行生成](03-Software/14-Inference/08-SpecDec/reference.md)
- [14.9 模型转换与推理量化](03-Software/14-Inference/09-QuantInference/reference.md)
- [14.10 长上下文与混合架构推理](03-Software/14-Inference/10-LongContext/reference.md)

**多模态与新型模型推理**

- [14.11 多模态大模型推理](03-Software/14-Inference/11-MultimodalInference/reference.md)
- [14.12 迭代生成与动作推理](03-Software/14-Inference/12-IterativeInference/reference.md)

**并行推理**

- [14.13 并行推理](03-Software/14-Inference/13-ParallelInference/reference.md)

### 第15章 分布式推理与 Agentic Infra

**分布式推理**

- [15.1 分布式推理架构](03-Software/15-DistributedServing/01-DistributedModel/reference.md)
- [15.2 推理计算解耦](03-Software/15-DistributedServing/02-InferenceDisaggregation/reference.md)
- [15.3 异构推理与调度](03-Software/15-DistributedServing/03-HeterogeneousScheduling/reference.md)

**个人智能计算**

- [15.4 云端与个人计算架构](03-Software/15-DistributedServing/04-CloudPersonalCompute/reference.md)

**Agentic Infra**

- [15.5 Agent 执行架构](03-Software/15-DistributedServing/05-AgentExecution/reference.md)
- [15.6 Agent 计算环境](03-Software/15-DistributedServing/06-AgentEnvironment/reference.md)
- [15.7 Agent 分布式计算](03-Software/15-DistributedServing/07-DistributedAgents/reference.md)
- [15.8 Agentic RL 系统](03-Software/15-DistributedServing/08-AgenticRLSystems/reference.md)
