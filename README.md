<p align="center">
  <img src="assets/logo-wordmark.png" alt="LLMSys 标志" width="380">
</p>

# 

文字内容和课件正在逐节更新，欢迎参与维护、提出勘误和补充工程案例。

[在线阅读](https://zomi-chen.github.io/LLMSys/) · [B 站 ZOMI 酱](https://space.bilibili.com/517221395) · [YouTube](https://www.youtube.com/@ZOMI666) · [构建与发布](config.md)

## 课程背景

开源项目英文名为 **LLMSys**，中文名为 **大模型系统**。书中从芯片、互联和集群讲到编译器、分布式训练与推理，再延伸到 Agent 的执行环境与调度。我们希望和关注大模型工程的读者一起梳理这套软硬件栈，欢迎用可复核的实验和工程经验补充书稿。

全书使用 **50B Dense Transformer** 和 **500B-A40 MoE Transformer** 两个参考模型，贯穿预训练、后训练、推理和 Agent 工作负载。参数口径和工作负载见[参考模型规格](model-spec.md)。

## 全书目录

### 第一篇 大模型基础


#### 第01章 大模型系统概述

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 1.1 大模型发展与计算范式 | [正文](01-Foundations/01-SystemOverview/01-SystemEvolution/main.md)&nbsp;·&nbsp;[参考](01-Foundations/01-SystemOverview/01-SystemEvolution/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/01-SystemOverview/01-SystemEvolution/) | 有正文 |
|  | 1.2 Scaling Law 与扩展范式 | [正文](01-Foundations/01-SystemOverview/02-ScalingLaws/main.md)&nbsp;·&nbsp;[参考](01-Foundations/01-SystemOverview/02-ScalingLaws/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/01-SystemOverview/02-ScalingLaws/) | 有正文 |
|  | 1.3 大模型系统架构 | [参考](01-Foundations/01-SystemOverview/03-SystemArchitecture/reference.md) | 有资料 |
|  | 1.4 大模型执行范式 | [参考](01-Foundations/01-SystemOverview/04-ExecutionParadigms/reference.md) | 有资料 |
|  | 1.5 评价指标与性能建模 | [参考](01-Foundations/01-SystemOverview/05-PerformanceModel/reference.md) | 有资料 |
|  | 1.6 贯穿全文的参考模型 | [参考](01-Foundations/01-SystemOverview/06-ModelCases/reference.md) | 有资料 |

#### 第02章 大模型算法架构

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 2.1 Transformer 基本原理 (DONE) | [正文](01-Foundations/02-ModelArchitecture/01-TransformerBase/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/01-TransformerBase/reference.md)&nbsp;·&nbsp;[课件&nbsp;×2](01-Foundations/02-ModelArchitecture/01-TransformerBase/) | 有正文 |
|  | 2.2 Tokenization 与位置编码 (DONE) | [正文](01-Foundations/02-ModelArchitecture/02-TokenPosEncoding/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/02-TokenPosEncoding/reference.md)&nbsp;·&nbsp;[课件&nbsp;×2](01-Foundations/02-ModelArchitecture/02-TokenPosEncoding/) | 有正文 |
|  | 2.3 大模型生成范式 (DONE) | [正文](01-Foundations/02-ModelArchitecture/03-TrainingObjectives/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/03-TrainingObjectives/reference.md) | 有正文 |
|  | 2.4 Attention 架构演进 (DONE) | [正文](01-Foundations/02-ModelArchitecture/04-AttentionVariants/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/04-AttentionVariants/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/02-ModelArchitecture/04-AttentionVariants/) | 有正文 |
|  | 2.5 Linear Attention 与混合架构 (DONE) | [正文](01-Foundations/02-ModelArchitecture/05-LinearAttention/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/05-LinearAttention/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/02-ModelArchitecture/05-LinearAttention/) | 有正文 |
|  | 2.6 MoE 专家与稀疏激活 (DONE) | [正文](01-Foundations/02-ModelArchitecture/06-MoE/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/06-MoE/reference.md)&nbsp;·&nbsp;[课件&nbsp;×3](01-Foundations/02-ModelArchitecture/06-MoE/) | 有正文 |
|  | 2.7 残差连接与循环 Transformer (DONE) | [正文](01-Foundations/02-ModelArchitecture/07-ResidualLoops/main.md) · [参考](01-Foundations/02-ModelArchitecture/07-ResidualLoops/reference.md) | 待补 |
|  | 2.8 扩散模型与生成架构 (DONE) | [参考](01-Foundations/02-ModelArchitecture/08-DiffusionLM/reference.md) | 有资料 |
|  | 2.9 多模态大模型 | [正文](01-Foundations/02-ModelArchitecture/09-Multimodal/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/09-Multimodal/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/02-ModelArchitecture/09-Multimodal/) | 有正文 |
|  | 2.10 新架构与预测式学习 | [正文](01-Foundations/02-ModelArchitecture/10-PredictiveArchitectures/main.md)&nbsp;·&nbsp;[参考](01-Foundations/02-ModelArchitecture/10-PredictiveArchitectures/reference.md)&nbsp;·&nbsp;[课件&nbsp;×2](01-Foundations/02-ModelArchitecture/10-PredictiveArchitectures/) | 有正文 |
|  | 2.11 世界模型与具身智能 | [参考](01-Foundations/02-ModelArchitecture/11-WorldModels/reference.md) | 有资料 |

#### 第03章 后训练与微调算法

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 3.1 后训练与学习范式 | [正文](01-Foundations/03-PostTraining/01-PostTrainingFlow/main.md)&nbsp;·&nbsp;[参考](01-Foundations/03-PostTraining/01-PostTrainingFlow/reference.md) | 有正文 |
|  | 3.2 指令微调 | [参考](01-Foundations/03-PostTraining/02-InstructionTuning/reference.md) | 有资料 |
|  | 3.3 参数微调 | [正文](01-Foundations/03-PostTraining/03-PEFT/main.md)&nbsp;·&nbsp;[参考](01-Foundations/03-PostTraining/03-PEFT/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/03-PostTraining/03-PEFT/) | 有正文 |
|  | 3.4 奖励建模与偏好优化 | [正文](01-Foundations/03-PostTraining/04-PreferenceOpt/main.md)&nbsp;·&nbsp;[参考](01-Foundations/03-PostTraining/04-PreferenceOpt/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/03-PostTraining/04-PreferenceOpt/) | 有正文 |
|  | 3.5 强化学习基础 | [正文](01-Foundations/03-PostTraining/05-RLFoundations/main.md)&nbsp;·&nbsp;[参考](01-Foundations/03-PostTraining/05-RLFoundations/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/03-PostTraining/05-RLFoundations/) | 有正文 |
|  | 3.6 大模型 RL 算法 | [正文](01-Foundations/03-PostTraining/06-LLMRL/main.md)&nbsp;·&nbsp;[参考](01-Foundations/03-PostTraining/06-LLMRL/reference.md) | 有正文 |
|  | 3.7 RL 稳定性与探索 | [参考](01-Foundations/03-PostTraining/07-RLStability/reference.md) | 待补 |
|  | 3.8 Agentic RL 与长轨迹学习 | [参考](01-Foundations/03-PostTraining/08-AgenticRL/reference.md) | 有资料 |
|  | 3.9 知识蒸馏与能力迁移 | [正文](01-Foundations/03-PostTraining/09-Distillation/main.md)&nbsp;·&nbsp;[参考](01-Foundations/03-PostTraining/09-Distillation/reference.md) | 有正文 |
|  | 3.10 持续学习与能力演进 | [参考](01-Foundations/03-PostTraining/10-ContinualLearning/reference.md) | 有资料 |

#### 第04章 大模型应用与 Agent

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 4.1 Agent 计算范式 | [参考](01-Foundations/04-Agents/01-AgentWorkload/reference.md) | 有资料 |
|  | 4.2 任务规划与推理决策 | [参考](01-Foundations/04-Agents/02-AgentPlanning/reference.md) | 有资料 |
|  | 4.3 上下文与知识增强 | [正文](01-Foundations/04-Agents/03-ContextEngineering/main.md)&nbsp;·&nbsp;[参考](01-Foundations/04-Agents/03-ContextEngineering/reference.md) | 有正文 |
|  | 4.4 记忆与经验学习 | [参考](01-Foundations/04-Agents/04-AgentMemory/reference.md) | 有资料 |
|  | 4.5 多 Agent 协同 | [参考](01-Foundations/04-Agents/05-MultiAgent/reference.md) | 有资料 |
|  | 4.6 RSI 与自我进化 | [参考](01-Foundations/04-Agents/06-RSI/reference.md) | 有资料 |

#### 第05章 数据工程与模型评估

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 5.1 数据流水线与质量控制 | [正文](01-Foundations/05-DataEvaluation/01-DataPipeline/main.md)&nbsp;·&nbsp;[参考](01-Foundations/05-DataEvaluation/01-DataPipeline/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/05-DataEvaluation/01-DataPipeline/) | 有正文 |
|  | 5.2 数据配比与训练喂入 | [正文](01-Foundations/05-DataEvaluation/02-DataMix/main.md)&nbsp;·&nbsp;[参考](01-Foundations/05-DataEvaluation/02-DataMix/reference.md) | 有正文 |
|  | 5.3 数据蒸馏 | [参考](01-Foundations/05-DataEvaluation/03-DataDistillation/reference.md) | 待补 |
|  | 5.4 后训练数据与自我对话 | [正文](01-Foundations/05-DataEvaluation/04-PostTrainData/main.md)&nbsp;·&nbsp;[参考](01-Foundations/05-DataEvaluation/04-PostTrainData/reference.md) | 有正文 |
|  | 5.5 多模态数据工程 | [参考](01-Foundations/05-DataEvaluation/05-MultimodalData/reference.md) | 待补 |
|  | 5.6 模型评测 | [正文](01-Foundations/05-DataEvaluation/06-ModelEval/main.md)&nbsp;·&nbsp;[参考](01-Foundations/05-DataEvaluation/06-ModelEval/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](01-Foundations/05-DataEvaluation/06-ModelEval/) | 有正文 |

### 第二篇 计算硬件


#### 第06章 AI 芯片与计算架构

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 6.1 大模型计算负载 | [参考](02-Hardware/06-Chips/01-ChipWorkloads/reference.md) | 有资料 |
|  | 6.2 计算精度与数据格式 | [正文](02-Hardware/06-Chips/02-NumericFormats/main.md)&nbsp;·&nbsp;[参考](02-Hardware/06-Chips/02-NumericFormats/reference.md) | 有正文 |
|  | 6.3 并行计算与数据流 | [参考](02-Hardware/06-Chips/03-ParallelDataflow/reference.md) | 待补 |
|  | 6.4 GPU 微架构 | [参考](02-Hardware/06-Chips/04-GPUMicroarchitecture/reference.md) | 有资料 |
|  | 6.5 GPU 宏架构 | [参考](02-Hardware/06-Chips/05-GPUMacroarchitecture/reference.md) | 有资料 |
|  | 6.6 NPU 架构 | [参考](02-Hardware/06-Chips/06-NPUArchitecture/reference.md) | 有资料 |
|  | 6.7 存算一体计算原理 | [参考](02-Hardware/06-Chips/07-NearMemory/reference.md) | 有资料 |
|  | 6.8 数字存算计算架构 | [参考](02-Hardware/06-Chips/08-DigitalCIM/reference.md) | 待补 |
|  | 6.9 大模型存算芯片架构 | [参考](02-Hardware/06-Chips/09-LLMCIM/reference.md) | 待补 |
|  | 6.10 先进封装与 Chiplet | [参考](02-Hardware/06-Chips/10-Chiplets/reference.md) | 有资料 |

#### 第07章 AI 互联与网络

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
| 公共互联基础 | 7.1 大模型通信负载 | [参考](02-Hardware/07-Networks/01-NetworkModel/reference.md) | 有资料 |
| 公共互联基础 | 7.2 互联物理层 | [参考](02-Hardware/07-Networks/02-PhysicalLayer/reference.md) | 待补 |
| Scale-Up 互联 | 7.3 Scale-Up 架构与语义 | [正文](02-Hardware/07-Networks/03-ScaleUpSemantics/main.md)&nbsp;·&nbsp;[参考](02-Hardware/07-Networks/03-ScaleUpSemantics/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](02-Hardware/07-Networks/03-ScaleUpSemantics/) | 有正文 |
| Scale-Up 互联 | 7.4 PCIe 与 CXL | [参考](02-Hardware/07-Networks/04-PCIeCXL/reference.md) | 有资料 |
| Scale-Up 互联 | 7.5 NVLink 与 NVSwitch | [参考](02-Hardware/07-Networks/05-NVLink/reference.md) | 有资料 |
| Scale-Up 互联 | 7.6 Scale-Up 互联演进 | [参考](02-Hardware/07-Networks/06-OpenScaleUp/reference.md) | 有资料 |
| Scale-Out 网络 | 7.7 Scale-Out 网络架构 | [正文](02-Hardware/07-Networks/07-ScaleOut/main.md)&nbsp;·&nbsp;[参考](02-Hardware/07-Networks/07-ScaleOut/reference.md) | 有正文 |
| Scale-Out 网络 | 7.8 RDMA 与 GPUDirect | [正文](02-Hardware/07-Networks/08-RDMA/main.md)&nbsp;·&nbsp;[参考](02-Hardware/07-Networks/08-RDMA/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](02-Hardware/07-Networks/08-RDMA/) | 有正文 |
| Scale-Out 网络 | 7.9 NIC 与 DPU 架构 | [参考](02-Hardware/07-Networks/09-NICDPU/reference.md) | 有资料 |
| Scale-Out 网络 | 7.10 网络交换芯片架构 | [参考](02-Hardware/07-Networks/10-SwitchASIC/reference.md) | 待补 |
| Scale-Out 网络 | 7.11 网络传输与拥塞控制 | [正文](02-Hardware/07-Networks/11-Congestion/main.md)&nbsp;·&nbsp;[参考](02-Hardware/07-Networks/11-Congestion/reference.md) | 有正文 |
| 互联演进与性能分析 | 7.12 光互联与交换 | [参考](02-Hardware/07-Networks/12-Optics/reference.md) | 有资料 |
| 互联演进与性能分析 | 7.13 网络性能分析 | [参考](02-Hardware/07-Networks/13-NetworkPerformance/reference.md) | 有资料 |

#### 第08章 AI 存储系统

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 8.1 存储墙与分层架构 | [参考](02-Hardware/08-Storage/01-StorageModel/reference.md) | 有资料 |
|  | 8.2 易失性存储 | [参考](02-Hardware/08-Storage/02-VolatileMemory/reference.md) | 有资料 |
|  | 8.3 非易失性存储 | [参考](02-Hardware/08-Storage/03-NonVolatileMemory/reference.md) | 有资料 |
|  | 8.4 分布式存储与 IO | [正文](02-Hardware/08-Storage/04-DistributedIO/main.md)&nbsp;·&nbsp;[参考](02-Hardware/08-Storage/04-DistributedIO/reference.md) | 有正文 |
|  | 8.5 训练数据加载 | [参考](02-Hardware/08-Storage/05-DataLoading/reference.md) | 有资料 |
|  | 8.6 Checkpoint 存储与加载 | [正文](02-Hardware/08-Storage/06-Checkpoints/main.md)&nbsp;·&nbsp;[参考](02-Hardware/08-Storage/06-Checkpoints/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](02-Hardware/08-Storage/06-Checkpoints/) | 有正文 |
|  | 8.7 模型权重与专家分层存储 | [参考](02-Hardware/08-Storage/07-ExpertStorage/reference.md) | 有资料 |
|  | 8.8 KV Cache 存储 | [参考](02-Hardware/08-Storage/08-KVStorage/reference.md) | 有资料 |
|  | 8.9 Agent 存储 | [参考](02-Hardware/08-Storage/09-AgentState/reference.md) | 有资料 |
|  | 8.10 存储容量与性能分析 | [参考](02-Hardware/08-Storage/10-StoragePerformance/reference.md) | 待补 |

#### 第09章 AI 集群与超节点

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 9.1 HPC 到 AI 数据中心 | [正文](02-Hardware/09-Clusters/01-AIFactory/main.md)&nbsp;·&nbsp;[参考](02-Hardware/09-Clusters/01-AIFactory/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](02-Hardware/09-Clusters/01-AIFactory/) | 有正文 |
|  | 9.2 超节点架构 | [参考](02-Hardware/09-Clusters/02-Supernodes/reference.md) | 有资料 |
|  | 9.3 集群执行架构与数据流 | [正文](02-Hardware/09-Clusters/03-ClusterExecution/main.md)&nbsp;·&nbsp;[参考](02-Hardware/09-Clusters/03-ClusterExecution/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](02-Hardware/09-Clusters/03-ClusterExecution/) | 有正文 |
|  | 9.4 AI 服务器与 IO | [正文](02-Hardware/09-Clusters/04-ServerIO/main.md)&nbsp;·&nbsp;[参考](02-Hardware/09-Clusters/04-ServerIO/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](02-Hardware/09-Clusters/04-ServerIO/) | 有正文 |
|  | 9.5 AI 机柜结构 | [参考](02-Hardware/09-Clusters/05-RackArchitecture/reference.md) | 待补 |
|  | 9.6 供配电与散热 | [参考](02-Hardware/09-Clusters/06-PowerCooling/reference.md) | 有资料 |
|  | 9.7 万卡集群建设与交付 | [参考](02-Hardware/09-Clusters/07-ClusterDelivery/reference.md) | 有资料 |
|  | 9.8 集群硬件压测 | [参考](02-Hardware/09-Clusters/08-HardwareBenchmarks/reference.md) | 有资料 |
|  | 9.9 大模型压测与集群评估 | [参考](02-Hardware/09-Clusters/09-ModelBenchmarks/reference.md) | 有资料 |

### 第三篇 系统软件


#### 第10章 AI 编译器与运行时

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
| 编译基础 | 10.1 大模型编译与执行 | [参考](03-Software/10-Compilers/01-ExecutionFlow/reference.md) | 有资料 |
| 编译基础 | 10.2 计算架构与编译映射 | [参考](03-Software/10-Compilers/02-ComputeMapping/reference.md) | 有资料 |
| 编译基础 | 10.3 编译器架构与编译流程 | [参考](03-Software/10-Compilers/03-CompilerPipeline/reference.md) | 有资料 |
| 训练编译 | 10.4 训练算子库与框架适配 | [正文](03-Software/10-Compilers/04-TrainingLibraries/main.md)&nbsp;·&nbsp;[参考](03-Software/10-Compilers/04-TrainingLibraries/reference.md) | 有正文 |
| 训练编译 | 10.5 训练图编译与优化 | [参考](03-Software/10-Compilers/05-TrainingGraph/reference.md) | 有资料 |
| 推理编译 | 10.6 动态推理编译 | [参考](03-Software/10-Compilers/06-DynamicInference/reference.md) | 有资料 |
| 推理编译 | 10.7 静态推理图编译 | [参考](03-Software/10-Compilers/07-StaticInference/reference.md) | 有资料 |
| 推理编译 | 10.8 动态图静态化 | [参考](03-Software/10-Compilers/08-GraphSpecialization/reference.md) | 待补 |
| 推理编译 | 10.9 静态图映射 | [参考](03-Software/10-Compilers/09-StaticMapping/reference.md) | 待补 |
| 设备执行 | 10.10 设备 Runtime | [参考](03-Software/10-Compilers/10-DeviceRuntime/reference.md) | 有资料 |

#### 第11章 集合通信与通算协同

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
| 通信基础 | 11.1 分布式计算与通信 | [正文](03-Software/11-Collectives/01-CollectiveModel/main.md)&nbsp;·&nbsp;[参考](03-Software/11-Collectives/01-CollectiveModel/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](03-Software/11-Collectives/01-CollectiveModel/) | 有正文 |
| 通信基础 | 11.2 集合通信原语与算法 | [正文](03-Software/11-Collectives/02-Primitives/main.md)&nbsp;·&nbsp;[参考](03-Software/11-Collectives/02-Primitives/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](03-Software/11-Collectives/02-Primitives/) | 有正文 |
| 通信基础 | 11.3 集合通信库架构 | [正文](03-Software/11-Collectives/03-CollectiveLibraries/main.md)&nbsp;·&nbsp;[参考](03-Software/11-Collectives/03-CollectiveLibraries/reference.md)&nbsp;·&nbsp;[课件&nbsp;×2](03-Software/11-Collectives/03-CollectiveLibraries/) | 有正文 |
| 大模型通信 | 11.4 训练集合通信 | [参考](03-Software/11-Collectives/04-TrainingCollectives/reference.md) | 有资料 |
| 大模型通信 | 11.5 推理集合通信 | [参考](03-Software/11-Collectives/05-InferenceCollectives/reference.md) | 待补 |
| 大模型通信 | 11.6 MoE 通信与负载均衡 | [参考](03-Software/11-Collectives/06-MoECollectives/reference.md) | 有资料 |
| 通算协同 | 11.7 通算融合与通信优化 | [正文](03-Software/11-Collectives/07-ComputeOverlap/main.md)&nbsp;·&nbsp;[参考](03-Software/11-Collectives/07-ComputeOverlap/reference.md) | 有正文 |
| 通算协同 | 11.8 通信性能分析 | [参考](03-Software/11-Collectives/08-CommPerformance/reference.md) | 有资料 |

#### 第12章 预训练

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
|  | 12.1 预训练执行流程 | [正文](03-Software/12-PreTraining/01-TrainingFlow/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/01-TrainingFlow/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](03-Software/12-PreTraining/01-TrainingFlow/) | 有正文 |
| 分布式并行 | 12.2 数据并行与参数分片 | [正文](03-Software/12-PreTraining/02-DataParallel/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/02-DataParallel/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](03-Software/12-PreTraining/02-DataParallel/) | 有正文 |
| 分布式并行 | 12.3 张量并行与序列并行 | [正文](03-Software/12-PreTraining/03-TensorSeqParallel/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/03-TensorSeqParallel/reference.md)&nbsp;·&nbsp;[课件&nbsp;×2](03-Software/12-PreTraining/03-TensorSeqParallel/) | 有正文 |
| 分布式并行 | 12.4 流水线并行 | [正文](03-Software/12-PreTraining/04-PipelineParallel/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/04-PipelineParallel/reference.md)&nbsp;·&nbsp;[课件&nbsp;×1](03-Software/12-PreTraining/04-PipelineParallel/) | 有正文 |
| 分布式并行 | 12.5 上下文并行 | [正文](03-Software/12-PreTraining/05-ContextParallel/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/05-ContextParallel/reference.md) | 有正文 |
| 分布式并行 | 12.6 专家并行 | [正文](03-Software/12-PreTraining/06-ExpertParallel/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/06-ExpertParallel/reference.md) | 有正文 |
| 分布式并行 | 12.7 多维并行与自动并行 | [参考](03-Software/12-PreTraining/07-AutomaticParallelism/reference.md) | 有资料 |
| 训练加速 | 12.8 低精度训练与优化器 | [正文](03-Software/12-PreTraining/08-LowPrecision/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/08-LowPrecision/reference.md) | 有正文 |
| 训练加速 | 12.9 训练加速算法 | [正文](03-Software/12-PreTraining/09-TrainingAcceleration/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/09-TrainingAcceleration/reference.md) | 有正文 |
| 训练加速 | 12.10 多模态与新型模型训练 | [参考](03-Software/12-PreTraining/10-MultimodalTraining/reference.md) | 待补 |
| 训练系统 | 12.11 分布式训练控制与执行 | [正文](03-Software/12-PreTraining/11-TrainingControl/main.md)&nbsp;·&nbsp;[参考](03-Software/12-PreTraining/11-TrainingControl/reference.md) | 有正文 |
| 训练系统 | 12.12 大规模预训练实践 | [参考](03-Software/12-PreTraining/12-TrainingCases/reference.md) | 有资料 |

#### 第13章 大模型后训练系统

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
| 后训练基础 | 13.1 后训练系统架构 | [参考](03-Software/13-RLSystems/01-RLFlow/reference.md) | 有资料 |
| 训推协同 | 13.2 训推共置与训推分离 | [参考](03-Software/13-RLSystems/02-RolloutPlacement/reference.md) | 有资料 |
| 训推协同 | 13.3 训推同步与一致性 | [参考](03-Software/13-RLSystems/03-WeightSync/reference.md) | 待补 |
| 强化学习系统 | 13.4 Rollout 推理加速 | [参考](03-Software/13-RLSystems/04-RolloutServing/reference.md) | 有资料 |
| 强化学习系统 | 13.5 同步与异步强化学习 | [参考](03-Software/13-RLSystems/05-AsyncRL/reference.md) | 有资料 |
| 强化学习系统 | 13.6 奖励计算与轨迹管理 | [参考](03-Software/13-RLSystems/06-RewardTrajectories/reference.md) | 有资料 |
| 强化学习系统 | 13.7 RL 训练与长轨迹优化 | [参考](03-Software/13-RLSystems/07-LongTrajectoryTraining/reference.md) | 有资料 |
| 知识蒸馏与多模态后训练 | 13.8 知识蒸馏系统 | [参考](03-Software/13-RLSystems/08-DistillationSystems/reference.md) | 有资料 |
| 知识蒸馏与多模态后训练 | 13.9 多模态与物理 AI 后训练 | [参考](03-Software/13-RLSystems/09-PhysicalAI/reference.md) | 有资料 |

#### 第14章 大模型推理引擎

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
| 推理基础与架构 | 14.1 大模型推理执行流程 | [正文](03-Software/14-Inference/01-InferenceFlow/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/01-InferenceFlow/reference.md)&nbsp;·&nbsp;[课件&nbsp;×2](03-Software/14-Inference/01-InferenceFlow/) | 有正文 |
| 推理基础与架构 | 14.2 NVIDIA GPU 推理架构 | [正文](03-Software/14-Inference/02-GPUInference/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/02-GPUInference/reference.md)&nbsp;·&nbsp;[课件&nbsp;×3](03-Software/14-Inference/02-GPUInference/) | 有正文 |
| 推理基础与架构 | 14.3 存算 NPU 推理架构 | [参考](03-Software/14-Inference/03-CIMInference/reference.md) | 有资料 |
| 推理调度与存储 | 14.4 推理请求调度 | [正文](03-Software/14-Inference/04-EngineScheduling/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/04-EngineScheduling/reference.md) | 有正文 |
| 推理调度与存储 | 14.5 KV Cache 管理 | [正文](03-Software/14-Inference/05-KVCache/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/05-KVCache/reference.md)&nbsp;·&nbsp;[课件&nbsp;×3](03-Software/14-Inference/05-KVCache/) | 有正文 |
| 推理加速算法 | 14.6 Attention 加速 | [参考](03-Software/14-Inference/06-AttentionAcceleration/reference.md) | 有资料 |
| 推理加速算法 | 14.7 MoE 推理加速 | [正文](03-Software/14-Inference/07-MoEInference/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/07-MoEInference/reference.md) | 有正文 |
| 推理加速算法 | 14.8 推测解码与并行生成 | [正文](03-Software/14-Inference/08-SpecDec/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/08-SpecDec/reference.md) | 有正文 |
| 推理加速算法 | 14.9 模型转换与推理量化 | [正文](03-Software/14-Inference/09-QuantInference/main.md)&nbsp;·&nbsp;[参考](03-Software/14-Inference/09-QuantInference/reference.md) | 有正文 |
| 推理加速算法 | 14.10 长上下文与混合架构推理 | [参考](03-Software/14-Inference/10-LongContext/reference.md) | 有资料 |
| 多模态与新型模型推理 | 14.11 多模态大模型推理 | [参考](03-Software/14-Inference/11-MultimodalInference/reference.md) | 有资料 |
| 多模态与新型模型推理 | 14.12 迭代生成与动作推理 | [参考](03-Software/14-Inference/12-IterativeInference/reference.md) | 待补 |
| 并行推理 | 14.13 并行推理 | [参考](03-Software/14-Inference/13-ParallelInference/reference.md) | 待补 |

#### 第15章 分布式推理与 Agentic Infra

| **大纲** | **小结** | **链接** | **状态** |
| --- | --- | --- | --- |
| 分布式推理 | 15.1 分布式推理架构 | [参考](03-Software/15-DistributedServing/01-DistributedModel/reference.md) | 有资料 |
| 分布式推理 | 15.2 推理计算解耦 | [正文](03-Software/15-DistributedServing/02-InferenceDisaggregation/main.md)&nbsp;·&nbsp;[参考](03-Software/15-DistributedServing/02-InferenceDisaggregation/reference.md) | 有正文 |
| 分布式推理 | 15.3 异构推理与调度 | [参考](03-Software/15-DistributedServing/03-HeterogeneousScheduling/reference.md) | 有资料 |
| 个人智能计算 | 15.4 云端与个人计算架构 | [参考](03-Software/15-DistributedServing/04-CloudPersonalCompute/reference.md) | 有资料 |
| Agentic Infra | 15.5 Agent 执行架构 | [参考](03-Software/15-DistributedServing/05-AgentExecution/reference.md) | 有资料 |
| Agentic Infra | 15.6 Agent 计算环境 | [参考](03-Software/15-DistributedServing/06-AgentEnvironment/reference.md) | 有资料 |
| Agentic Infra | 15.7 Agent 分布式计算 | [参考](03-Software/15-DistributedServing/07-DistributedAgents/reference.md) | 有资料 |
| Agentic Infra | 15.8 Agentic RL 系统 | [参考](03-Software/15-DistributedServing/08-AgenticRLSystems/reference.md) | 有资料 |

## 本地阅读

安装 Python 3 和 [Quarto](https://quarto.org/docs/download/)，在仓库根目录运行：

```bash
python3 scripts/book.py preview
```

更多写作和发布步骤见[构建与发布](config.md)。

## 反馈与贡献

欢迎在 [Issues](https://github.com/ZOMI-CHEN/LLMSys/issues) 反馈勘误或失效链接，也可通过 Pull Request 补充正文、资料与课件。请附上节编号和可复核的来源。

部分文章和课件来自 [AIInfra](https://github.com/Infrasys-AI/AIInfra)，保留作者署名和[原许可](LICENSE-AIInfra)。文章内保留原文链接。首页的章节表参考了 [AIInfra README](https://github.com/Infrasys-AI/AIInfra/blob/main/README.md)。
