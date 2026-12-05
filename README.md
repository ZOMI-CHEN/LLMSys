<p align="center">
  <img src="assets/logo-wordmark.png" alt="LLMSys 标志" width="380">
</p>

# LLMSys · 大模型系统

文字内容和课件正在逐节更新，欢迎参与维护、提出勘误和补充工程案例。

[在线阅读](https://zomi-chen.github.io/LLMSys/) · [B 站 ZOMI 酱](https://space.bilibili.com/517221395) · [YouTube](https://www.youtube.com/@ZOMI666) · [构建与发布](https://zomi-chen.github.io/LLMSys/config.html)

## 课程背景

开源项目英文名为 **LLMSys**，中文名为 **大模型系统**。书中从芯片、互联和集群讲到编译器、分布式训练与推理，再延伸到 Agent 的执行环境与调度。我们希望和关注大模型工程的读者一起梳理这套软硬件栈，欢迎用可复核的实验和工程经验补充书稿。

全书使用 **50B Dense Transformer** 和 **500B-A40 MoE Transformer** 两个参考模型，贯穿预训练、后训练、推理和 Agent 工作负载。参数口径和工作负载见[参考模型规格](https://zomi-chen.github.io/LLMSys/model-spec.md)。

<!-- course-directory:start -->
## 🎬 课程内容大纲

| 序列 | 教程内容 | 简介 | 技术主线 | 地址 |
| --- | --- | --- | --- | --- |
| 01 | 🏁 [第一篇 大模型基础](#课程细节-1) | 系统概述、模型架构、后训练、Agent、数据与评估 | 模型如何学习、生成与行动，以及怎样度量这些过程的成本 | [在线阅读](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/01-SystemEvolution/section.html) |
| 02 | 🏁 [第二篇 计算硬件](#课程细节-2) | AI 芯片、互联网络、存储与集群 | 从芯片、互联到存储与集群，找到算力兑现的条件 | [在线阅读](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/01-ChipWorkloads/section.html) |
| 03 | 🏁 [第三篇 系统软件](#课程细节-3) | 编译器、集合通信、训练、推理与 Agentic Infra | 从算子编译到训推调度，把算力转化为吞吐、时延与任务能力 | [在线阅读](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/01-ExecutionFlow/section.html) |

✅ 正文已完成　⭕ 参考资料或课程可阅读

## 课程细节

<a id="课程细节-1"></a>

### 第一篇 大模型基础

#### [第01章 大模型系统概述](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/01-SystemEvolution/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 1.1 大模型发展与计算范式 | 从 Transformer 到 Agent，计算负载如何从令牌扩展到任务 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/01-SystemEvolution/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/01-SystemEvolution/section.html#section-slide-downloads) | ⭕ |
|  | 1.2 Scaling Law 与扩展范式 | 怎样在参数、数据和训练、推理预算之间分配计算量 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/02-ScalingLaws/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/02-ScalingLaws/section.html#section-slide-downloads) | ⭕ |
|  | 1.3 大模型系统架构 | 从芯片到框架，软硬件各层怎样分工 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/03-SystemArchitecture/section.html) | ⭕ |
|  | 1.4 大模型执行范式 | 训练、推理和 Agent 各执行什么，分别优化哪些指标 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/04-ExecutionParadigms/section.html) | ⭕ |
|  | 1.5 评价指标与性能建模 | 用算力、访存和通信模型定位瓶颈，验证优化收益 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/05-PerformanceModel/section.html) | ⭕ |
|  | 1.6 贯穿全文的参考模型 | 用 Dense 和 MoE 参考模型统一张量、工作负载与成本口径 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/01-Overview/06-ModelCases/section.html) | ⭕ |

#### [第02章 大模型算法架构](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/01-Transformer/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 2.1 Transformer 基本原理 | 沿 Attention、FFN 和残差流追踪一次模型前向 | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/01-Transformer/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/01-Transformer/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/01-Transformer/section.html#本节视频) | ✅ |
|  | 2.2 Tokenization 与位置编码 | 从文本切分到向量表示，位置和距离怎样进入 Attention | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/02-Token%26Embedding/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/02-Token%26Embedding/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/02-Token%26Embedding/section.html#本节视频) | ✅ |
|  | 2.3 大模型生成范式 | 训练在什么位置提供监督，生成按什么顺序确定 Token | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/03-Train%26Infer/section.html) | ✅ |
|  | 2.4 Attention 架构演进 | 从特征宽度、访问范围、序列压缩和跨层复用分析 KV 开销 | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/04-AttentionVariants/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/04-AttentionVariants/section.html#section-slide-downloads) | ✅ |
|  | 2.5 Linear Attention 与混合架构 | 把逐 Token 查历史改为更新固定状态，比较并行与递归执行 | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/05-LinearAttention/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/05-LinearAttention/section.html#section-slide-downloads) | ✅ |
|  | 2.6 MoE 专家与稀疏激活 | 让每个 Token 只激活少数专家，处理路由和负载不均 | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/06-MoE/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/06-MoE/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/06-MoE/section.html#本节视频) | ✅ |
|  | 2.7 残差连接与循环 Transformer | 跨层连接和循环如何改变深度信息流与算力分配 | [正文](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/07-Residual%26Loops/section.html) | ✅ |
|  | 2.8 扩散模型与生成架构 | 从噪声或掩码迭代恢复内容，比较生成步骤和并行空间 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/08-Diffusion/section.html) | ⭕ |
|  | 2.9 多模态大模型 | 图像、音频和视频如何变成模型能联合处理的表示 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/09-Multimodal/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/09-Multimodal/section.html#section-slide-downloads) | ⭕ |
|  | 2.10 超越传统 Transformer | 用递归状态或潜空间预测替代对完整历史的显式访问 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/10-Predictive/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/10-Predictive/section.html#section-slide-downloads) | ⭕ |
|  | 2.11 世界模型与具身智能 | 学习环境如何随动作变化，再用预测支持规划和控制 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/02-Models/11-WorldModels/section.html) | ⭕ |

#### [第03章 后训练与微调算法](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/01-PostTrainingFlow/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 3.1 后训练与学习范式 | 后训练是什么，如何进行学习的 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/01-PostTrainingFlow/section.html) | ⭕ |
|  | 3.2 监督微调与指令学习 | 如何学习给定的指令与行为 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/02-InstructionTuning/section.html) | ⭕ |
|  | 3.3 参数高效微调 | 低成本更新大模型的参数 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/03-PEFT/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/03-PEFT/section.html#section-slide-downloads) | ⭕ |
|  | 3.4 奖励建模与偏好优化 | 学习人类偏好，让模型更像人 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/04-PreferenceOpt/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/04-PreferenceOpt/section.html#section-slide-downloads) | ⭕ |
|  | 3.5 强化学习基础 | 从给定的奖励反馈中学习 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/05-RLFoundations/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/05-RLFoundations/section.html#section-slide-downloads) | ⭕ |
|  | 3.6 大模型 RL 算法 | 优化大型策略与推理能力 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/06-LLMRL/section.html) | ⭕ |
|  | 3.7 RL 稳定性与探索 | RL训练难，如何稳定、高效地后训练 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/07-RLStability/section.html) | ⭕ |
|  | 3.8 Agentic RL 与长轨迹学习 | 从环境交互与长程任务中学习 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/08-AgenticRL/section.html) | ⭕ |
|  | 3.9 知识蒸馏与能力迁移 | 偷知识，蒸馏来实现知识与能力迁移 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/09-Distillation/section.html) | ⭕ |
|  | 3.10 持续学习与能力演进 | 每天都保鲜，保持已有能力并持续获得新能力 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/03-PostTraining/10-ContinualLearning/section.html) | ⭕ |

#### [第04章 大模型应用与 Agent](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/01-AgentWorkload/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 4.1 Agent 计算范式 | 从单次模型调用到感知、决策、行动与反馈的循环 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/01-AgentWorkload/section.html) | ⭕ |
|  | 4.2 任务规划与推理决策 | 把长任务拆成步骤，用搜索、验证和反馈修正计划 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/02-AgentPlanning/section.html) | ⭕ |
|  | 4.3 上下文与知识增强 | 在有限上下文中筛选、检索、压缩和组织证据 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/03-ContextEngineering/section.html) | ⭕ |
|  | 4.4 记忆与经验学习 | 选择哪些经验要写入、检索、合并或遗忘 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/04-AgentMemory/section.html) | ⭕ |
|  | 4.5 多 Agent 协同 | 分配角色和任务，权衡并行收益与协调成本 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/05-MultiAgent/section.html) | ⭕ |
|  | 4.6 RSI 与自我进化 | 用反馈、记忆和搜索改进策略，并验证改进能否持续 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/04-Agents/06-RSI/section.html) | ⭕ |

#### [第05章 数据工程与模型评估](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/01-DataPipeline/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 5.1 数据流水线与质量控制 | 从采集到清洗、去重和去污染，控制训练语料质量 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/01-DataPipeline/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/01-DataPipeline/section.html#section-slide-downloads) | ⭕ |
|  | 5.2 数据配比与训练喂入 | 用数据比例、采样和 Packing 决定每步实际读到的 Token | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/02-DataMix/section.html) | ⭕ |
|  | 5.3 数据蒸馏 | 用教师生成、筛选并组合学生模型可学习的数据 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/03-DataDistillation/section.html) | ⭕ |
|  | 5.4 后训练数据与自我对话 | 从指令、偏好与可验证任务构建后训练数据闭环 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/04-PostTrainData/section.html) | ⭕ |
|  | 5.5 多模态数据工程 | 对齐图文、音视频和动作轨迹，保留跨模态时空关系 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/05-MultimodalData/section.html) | ⭕ |
|  | 5.6 模型评测 | 设计可复核的评测，联合比较任务质量和计算成本 | [参考](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/06-ModelEval/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/01-Foundations/05-Data/06-ModelEval/section.html#section-slide-downloads) | ⭕ |

<a id="课程细节-2"></a>

### 第二篇 计算硬件

#### [第06章 AI 芯片与计算架构](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/01-ChipWorkloads/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 6.1 大模型计算负载 | 从模型张量形状判断芯片受算力还是访存限制 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/01-ChipWorkloads/section.html) | ⭕ |
|  | 6.2 计算精度与数据格式 | 用低精度、块缩放和累加精度平衡范围、带宽与误差 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/02-NumericFormats/section.html) | ⭕ |
|  | 6.3 并行计算与数据流 | 将并行运算映射到计算阵列，通过分块提高数据复用 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/03-ParallelDataflow/section.html) | ⭕ |
|  | 6.4 GPU 微架构 | 追踪一条指令在 SM 内的调度、执行和数据搬运 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/04-GPUMicroarchitecture/section.html) | ⭕ |
|  | 6.5 GPU 宏架构 | 从计算簇、L2 和片上网络追踪任务与数据如何分发 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/05-GPUMacroarchitecture/section.html) | ⭕ |
|  | 6.6 NPU 架构 | 比较昇腾和 TPU 如何组织计算阵列、缓存和搬运 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/06-NPUArchitecture/section.html) | ⭕ |
|  | 6.7 存算一体计算原理 | 把计算移向存储，衡量节省的搬运量与付出的硬件成本 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/07-NearMemory/section.html) | ⭕ |
|  | 6.8 数字存算计算架构 | 在数字存储阵列中组织位运算、乘加和累加 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/08-DigitalCIM/section.html) | ⭕ |
|  | 6.9 大模型存算芯片架构 | 将权重、专家和 KV 放到合适的存算层次 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/09-LLMCIM/section.html) | ⭕ |
|  | 6.10 先进封装与 Chiplet | 用封装和 Chiplet 连接计算与 HBM，权衡带宽、功耗和散热 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/06-Chips/10-Chiplets/section.html) | ⭕ |

#### [第07章 AI 互联与网络](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/01-NetworkModel/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
| 公共互联基础 | 7.1 大模型通信负载 | 根据并行策略计算通信量，将流量映射到各层互联 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/01-NetworkModel/section.html) | ⭕ |
| 公共互联基础 | 7.2 互联物理层 | 从 SerDes 到物理链路，理解距离、速率和误码的取舍 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/02-PhysicalLayer/section.html) | ⭕ |
| Scale-Up 互联 | 7.3 Scale-Up 架构与语义 | 让加速器跨设备访问内存，处理地址映射与流控 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/03-ScaleUpSemantics/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/03-ScaleUpSemantics/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/03-ScaleUpSemantics/section.html#本节视频) | ⭕ |
| Scale-Up 互联 | 7.4 PCIe 与 CXL | 用 PCIe 连接设备，用 CXL 扩展或池化内存 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/04-PCIeCXL/section.html) | ⭕ |
| Scale-Up 互联 | 7.5 NVLink 与 NVSwitch | 用 NVLink 和 NVSwitch 组织域内点对点访问与交换 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/05-NVLink/section.html) | ⭕ |
| Scale-Up 互联 | 7.6 Scale-Up 互联演进 | 比较不同 Scale-Up 互联的内存语义、交换和扩展方式 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/06-OpenScaleUp/section.html) | ⭕ |
| Scale-Out 网络 | 7.7 Scale-Out 网络架构 | 按流量与超额订阅约束选择跨节点拓扑 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/07-ScaleOut/section.html) | ⭕ |
| Scale-Out 网络 | 7.8 RDMA 与 GPUDirect | 沿 RDMA 请求追踪队列、内存注册和设备直连传输 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/08-RDMA/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/08-RDMA/section.html#section-slide-downloads) | ⭕ |
| Scale-Out 网络 | 7.9 NIC 与 DPU 架构 | 把数据传输、网络协议和基础设施任务卸载到网卡 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/09-NICDPU/section.html) | ⭕ |
| Scale-Out 网络 | 7.10 网络交换芯片架构 | 从入口缓冲到交换矩阵和出口调度，解释转发瓶颈 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/10-SwitchASIC/section.html) | ⭕ |
| Scale-Out 网络 | 7.11 网络传输与拥塞控制 | 用拥塞反馈、流控和多路径缓解热点与尾时延 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/11-Congestion/section.html) | ⭕ |
| 互联演进与性能分析 | 7.12 光互联与交换 | 比较光电集成和光交换的距离、带宽密度与重构代价 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/12-Optics/section.html) | ⭕ |
| 互联演进与性能分析 | 7.13 网络性能分析 | 用链路计数器和带宽测试定位分布式通信瓶颈 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/07-Networks/13-NetworkPerformance/section.html) | ⭕ |

#### [第08章 AI 存储系统](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/01-StorageModel/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 8.1 存储墙与分层架构 | 按状态的访问频率、容量和带宽需求组织存储层 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/01-StorageModel/section.html) | ⭕ |
|  | 8.2 易失性存储 | 从存储单元到通道控制，解释 DRAM 与 HBM 的读写效率 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/02-VolatileMemory/section.html) | ⭕ |
|  | 8.3 非易失性存储 | 从闪存页块到 SSD 控制器，理解写入放大与介质寿命 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/03-NonVolatileMemory/section.html) | ⭕ |
|  | 8.4 分布式存储与 IO | 沿计算节点到存储集群的数据路径解释吞吐与故障容忍 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/04-DistributedIO/section.html) | ⭕ |
|  | 8.5 训练数据加载 | 用分片、缓存与预取让数据加载跟上训练速度 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/05-DataLoading/section.html) | ⭕ |
|  | 8.6 Checkpoint 存储与加载 | 用分片和异步保存缩短检查点写入与故障恢复时间 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/06-Checkpoints/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/06-Checkpoints/section.html#section-slide-downloads) | ⭕ |
|  | 8.7 模型权重与专家分层存储 | 按访问热度分层放置模型与专家权重，选择缓存和预取策略 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/07-ExpertStorage/section.html) | ⭕ |
|  | 8.8 KV Cache 存储 | 复用 KV 前缀和会话状态，在存储成本与重算之间权衡 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/08-KVStorage/section.html) | ⭕ |
|  | 8.9 Agent 存储 | 持久化会话、长期记忆和任务状态，支持恢复和共享 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/09-AgentState/section.html) | ⭕ |
|  | 8.10 存储容量与性能分析 | 估算权重、检查点及运行状态容量，并核对搬运带宽 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/08-Storage/10-StoragePerformance/section.html) | ⭕ |

#### [第09章 AI 集群与超节点](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/01-AIFactory/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 9.1 HPC 到 AI 数据中心 | 从 HPC 到 AI 数据中心，理解计算、网络、存储和机电的要求 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/01-AIFactory/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/01-AIFactory/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/01-AIFactory/section.html#本节视频) | ⭕ |
|  | 9.2 超节点架构 | 把加速器组成高速互联域，识别域内带宽与跨域边界 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/02-Supernodes/section.html) | ⭕ |
|  | 9.3 集群执行架构与数据流 | 沿训练和推理的数据流划分网络平面与资源池 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/03-ClusterExecution/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/03-ClusterExecution/section.html#section-slide-downloads) | ⭕ |
|  | 9.4 AI 服务器与 IO | 追踪 CPU、加速器、网卡和存储之间的 I/O 路径 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/04-ServerIO/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/04-ServerIO/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/04-ServerIO/section.html#本节视频) | ⭕ |
|  | 9.5 AI 机柜结构 | 把计算、交换、供电和冷却装进可交付的机柜 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/05-RackArchitecture/section.html) | ⭕ |
|  | 9.6 供配电与散热 | 从机柜功率密度反推配电与冷却方案 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/06-PowerCooling/section.html) | ⭕ |
|  | 9.7 万卡集群建设与交付 | 按故障域、冗余和验收流程把集群扩展到万卡 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/07-ClusterDelivery/section.html) | ⭕ |
|  | 9.8 集群硬件压测 | 用单卡、节点和集群压测分辨硬件与网络瓶颈 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/08-HardwareBenchmarks/section.html) | ⭕ |
|  | 9.9 大模型压测与集群评估 | 用真实模型负载评估集群扩展效率、吞吐和时延 | [参考](https://zomi-chen.github.io/LLMSys/02-Hardware/09-Clusters/09-ModelBenchmarks/section.html) | ⭕ |

<a id="课程细节-3"></a>

### 第三篇 系统软件

#### [第10章 AI 编译器与运行时](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/01-ExecutionFlow/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
| 编译基础 | 10.1 大模型编译与执行 | 沿模型图到设备指令的路径理解编译和执行的边界 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/01-ExecutionFlow/section.html) | ⭕ |
| 编译基础 | 10.2 计算架构与编译映射 | 按 GPU 或 NPU 的计算与存储结构映射张量运算 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/02-ComputeMapping/section.html) | ⭕ |
| 编译基础 | 10.3 编译器架构与编译流程 | 用多层 IR、Pass 和 Lowering 把模型逐步变成机器代码 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/03-CompilerPipeline/section.html) | ⭕ |
| 训练编译 | 10.4 训练算子库与框架适配 | 将训练算子接入框架分派、自动微分和混合精度 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/04-TrainingLibraries/section.html) | ⭕ |
| 训练编译 | 10.5 训练图编译与优化 | 捕获并优化前后向图，处理图断点、融合与内存规划 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/05-TrainingGraph/section.html) | ⭕ |
| 推理编译 | 10.6 动态推理编译 | 让动态推理复用已编译图和 Kernel，同时处理形状变化 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/06-DynamicInference/section.html) | ⭕ |
| 推理编译 | 10.7 静态推理图编译 | 从模型导出到静态图优化和 AOT 可执行产物 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/07-StaticInference/section.html) | ⭕ |
| 推理编译 | 10.8 动态图静态化 | 用分桶、掩码和形状特化把动态负载映射到静态图 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/08-GraphSpecialization/section.html) | ⭕ |
| 推理编译 | 10.9 静态图映射 | 做分块、驻留和 Buffer 复用，让静态图适配设备 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/09-StaticMapping/section.html) | ⭕ |
| 设备执行 | 10.10 设备 Runtime | 用流、事件、内存池与队列协调设备异步执行 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/10-Compilers/10-DeviceRuntime/section.html) | ⭕ |

#### [第11章 集合通信与通算协同](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/01-CollectiveModel/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
| 通信基础 | 11.1 分布式计算与通信 | 从张量分片与数据依赖推导分布式通信需求 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/01-CollectiveModel/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/01-CollectiveModel/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/01-CollectiveModel/section.html#本节视频) | ⭕ |
| 通信基础 | 11.2 集合通信原语与算法 | 比较 Ring、Tree 等算法的步骤、流量和拓扑约束 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/02-Primitives/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/02-Primitives/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/02-Primitives/section.html#本节视频) | ⭕ |
| 通信基础 | 11.3 集合通信库架构 | 沿集合通信调用追踪拓扑选择、传输通道和设备执行 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/03-CollectiveLibraries/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/03-CollectiveLibraries/section.html#section-slide-downloads) | ⭕ |
| 大模型通信 | 11.4 训练集合通信 | 为梯度、参数和激活选择集合通信原语和重叠时机 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/04-TrainingCollectives/section.html) | ⭕ |
| 大模型通信 | 11.5 推理集合通信 | 比较 Prefill 和 Decode 的通信粒度、频率与时延 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/05-InferenceCollectives/section.html) | ⭕ |
| 大模型通信 | 11.6 MoE 通信与负载均衡 | 按专家路由组织 Token 收发，降低热点与尾部开销 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/06-MoECollectives/section.html) | ⭕ |
| 通算协同 | 11.7 通算融合与通信优化 | 在计算、搬运和通信间安排流水重叠与融合 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/07-ComputeOverlap/section.html) | ⭕ |
| 通算协同 | 11.8 通信性能分析 | 用通信时间、有效带宽和 Trace 找出扩展性瓶颈 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/11-Collectives/08-CommPerformance/section.html) | ⭕ |

#### [第12章 预训练](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/01-TrainingFlow/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
|  | 12.1 预训练执行流程 | 从数据喂入到反向和更新，拆解一次预训练 step | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/01-TrainingFlow/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/01-TrainingFlow/section.html#section-slide-downloads) | ⭕ |
| 分布式并行 | 12.2 数据并行与参数分片 | 用数据并行维持训练吞吐，用分片降低每卡状态占用 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/02-DataParallel/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/02-DataParallel/section.html#section-slide-downloads)&nbsp;·&nbsp;[视频](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/02-DataParallel/section.html#本节视频) | ⭕ |
| 分布式并行 | 12.3 张量并行与序列并行 | 拆分层内权重与序列激活，核对切分后的通信 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/03-TensorSeqParallel/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/03-TensorSeqParallel/section.html#section-slide-downloads) | ⭕ |
| 分布式并行 | 12.4 流水线并行 | 将模型分段并调度微批，减少流水空泡 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/04-PipelineParallel/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/04-PipelineParallel/section.html#section-slide-downloads) | ⭕ |
| 分布式并行 | 12.5 上下文并行 | 切分长序列，利用跨设备传输完成全局 Attention | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/05-ContextParallel/section.html) | ⭕ |
| 分布式并行 | 12.6 专家并行 | 将专家分布到不同设备，组织 Token 路由和负载均衡 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/06-ExpertParallel/section.html) | ⭕ |
| 分布式并行 | 12.7 多维并行与自动并行 | 组合多维并行，从拓扑、容量和依赖约束搜索方案 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/07-AutomaticParallelism/section.html) | ⭕ |
| 训练加速 | 12.8 低精度训练与优化器 | 用混合精度和优化器状态分配平衡训练稳定性与效率 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/08-LowPrecision/section.html) | ⭕ |
| 训练加速 | 12.9 训练加速算法 | 用算子融合、重算和访存优化提高每步训练效率 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/09-TrainingAcceleration/section.html) | ⭕ |
| 训练加速 | 12.10 多模态与新型模型训练 | 对齐不同模态和生成结构的负载，安排并行和资源 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/10-MultimodalTraining/section.html) | ⭕ |
| 训练系统 | 12.11 分布式训练控制与执行 | 组织任务控制、检查点、故障恢复与分布式执行 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/11-TrainingControl/section.html) | ⭕ |
| 训练系统 | 12.12 大规模预训练实践 | 从算力与网络预算反推并行配置，核对实际训练吞吐 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/12-PreTraining/12-TrainingCases/section.html) | ⭕ |

#### [第13章 大模型后训练系统](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/01-RLFlow/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
| 后训练基础 | 13.1 后训练系统架构 | 串起采样、奖励、轨迹与参数更新的后训练闭环 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/01-RLFlow/section.html) | ⭕ |
| 训推协同 | 13.2 训推共置与训推分离 | 比较训推共置与分离的显存复用、同步和调度开销 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/02-RolloutPlacement/section.html) | ⭕ |
| 训推协同 | 13.3 训推同步与一致性 | 在训练器与采样器之间同步权重、路由和数值语义 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/03-WeightSync/section.html) | ⭕ |
| 强化学习系统 | 13.4 Rollout 推理加速 | 用并行采样、前缀复用和批处理增加有效 Rollout | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/04-RolloutServing/section.html) | ⭕ |
| 强化学习系统 | 13.5 同步与异步强化学习 | 权衡异步采样吞吐与策略版本滞后 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/05-AsyncRL/section.html) | ⭕ |
| 强化学习系统 | 13.6 奖励计算与轨迹管理 | 从奖励计算、验证到轨迹筛选和训练数据回流 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/06-RewardTrajectories/section.html) | ⭕ |
| 强化学习系统 | 13.7 RL 训练与长轨迹优化 | 组织长轨迹的分批、掩码和梯度归一化 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/07-LongTrajectoryTraining/section.html) | ⭕ |
| 知识蒸馏与多模态后训练 | 13.8 知识蒸馏系统 | 调度教师生成和学生训练，降低 Logit 与轨迹搬运成本 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/08-DistillationSystems/section.html) | ⭕ |
| 知识蒸馏与多模态后训练 | 13.9 多模态与物理 AI 后训练 | 联合管理多模态奖励、仿真环境和动作轨迹 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/13-RLSystems/09-PhysicalAI/section.html) | ⭕ |

#### [第14章 大模型推理引擎](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/01-InferenceFlow/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
| 推理基础与架构 | 14.1 大模型推理执行流程 | 沿请求到输出 Token 追踪 Prefill、Decode 和采样 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/01-InferenceFlow/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/01-InferenceFlow/section.html#section-slide-downloads) | ⭕ |
| 推理基础与架构 | 14.2 NVIDIA GPU 推理架构 | 协调 GPU 推理的调度器、执行器、缓存与 Kernel | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/02-GPUInference/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/02-GPUInference/section.html#section-slide-downloads) | ⭕ |
| 推理基础与架构 | 14.3 存算 NPU 推理架构 | 用预编译图和权重驻留适配存算阵列的执行方式 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/03-CIMInference/section.html) | ⭕ |
| 推理调度与存储 | 14.4 推理请求调度 | 用连续批处理和分块 Prefill 平衡吞吐与时延 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/04-EngineScheduling/section.html) | ⭕ |
| 推理调度与存储 | 14.5 KV Cache 管理 | 通过分页、前缀复用和驱逐控制 KV 占用 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/05-KVCache/section.html)&nbsp;·&nbsp;[课件](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/05-KVCache/section.html#section-slide-downloads) | ⭕ |
| 推理加速算法 | 14.6 Attention 加速 | 用分块和融合减少 Attention 的显存读写 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/06-AttentionAcceleration/section.html) | ⭕ |
| 推理加速算法 | 14.7 MoE 推理加速 | 优化 Token 派发、专家计算和回收的执行流水 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/07-MoEInference/section.html) | ⭕ |
| 推理加速算法 | 14.8 推测解码与并行生成 | 并行提出和验证候选 Token，权衡接受率与验证开销 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/08-SpecDec/section.html) | ⭕ |
| 推理加速算法 | 14.9 模型转换与推理量化 | 把模型权重和算子转换到设备支持的布局与精度 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/09-QuantInference/section.html) | ⭕ |
| 推理加速算法 | 14.10 长上下文与混合架构推理 | 在长上下文中组合稀疏访问、KV 压缩和递归状态 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/10-LongContext/section.html) | ⭕ |
| 多模态与新型模型推理 | 14.11 多模态大模型推理 | 协调视觉、音频编码与语言模型，复用编码结果并流式输出 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/11-MultimodalInference/section.html) | ⭕ |
| 多模态与新型模型推理 | 14.12 迭代生成与动作推理 | 调度扩散迭代和动作生成，平衡步数、延迟与实时性 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/12-IterativeInference/section.html) | ⭕ |
| 并行推理 | 14.13 并行推理 | 按请求、阶段和模型维度组织推理并行，核算同步开销 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/14-Inference/13-ParallelInference/section.html) | ⭕ |

#### [第15章 分布式推理与 Agentic Infra](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/01-DistributedModel/section.html)

| **大纲** | **小结** | **技术主线** | **链接** | **状态** |
| --- | --- | --- | --- | --- |
| 分布式推理 | 15.1 分布式推理架构 | 从单引擎到资源池，分配请求并控制端到端时延 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/01-DistributedModel/section.html) | ⭕ |
| 分布式推理 | 15.2 推理计算解耦 | 拆分 Prefill、Decode 或编码模块，权衡状态搬运与扩展能力 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/02-InferenceDisaggregation/section.html) | ⭕ |
| 分布式推理 | 15.3 异构推理与调度 | 根据设备能力、拓扑和缓存命中率做异构路由 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/03-HeterogeneousScheduling/section.html) | ⭕ |
| 个人智能计算 | 15.4 云端与个人计算架构 | 在云端吞吐与端侧时延、能耗和数据驻留之间取舍 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/04-CloudPersonalCompute/section.html) | ⭕ |
| Agentic Infra | 15.5 Agent 执行架构 | 用状态机编排模型调用和工具执行，使任务可暂停和恢复 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/05-AgentExecution/section.html) | ⭕ |
| Agentic Infra | 15.6 Agent 计算环境 | 用隔离环境组织工具、算力和持久状态，管理生命周期 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/06-AgentEnvironment/section.html) | ⭕ |
| Agentic Infra | 15.7 Agent 分布式计算 | 分解任务依赖、调度共享资源并控制关键路径 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/07-DistributedAgents/section.html) | ⭕ |
| Agentic Infra | 15.8 Agentic RL 系统 | 扩展环境和采样并行度，把验证结果回流到策略训练 | [参考](https://zomi-chen.github.io/LLMSys/03-Software/15-DistributedServing/08-AgenticRLSystems/section.html) | ⭕ |
<!-- course-directory:end -->

## 本地阅读

安装 Python 3 和 [Quarto](https://quarto.org/docs/download/)，在仓库根目录运行：

```bash
python3 scripts/book.py preview
```

更多写作和发布步骤见[构建与发布](https://zomi-chen.github.io/LLMSys/config.html)。

## Contributing to LLMSys

欢迎参与 LLMSys 的编写和维护。开始前请阅读[贡献指南](https://zomi-chen.github.io/LLMSys/about.html)，了解勘误、写作和课件提交方式。

可以从修正一处错字、公式或失效链接开始。请注明节编号及可核对的来源，再提交你的第一个 [Pull Request](https://github.com/ZOMI-CHEN/LLMSys/pulls)。也欢迎通过 [Issues](https://github.com/ZOMI-CHEN/LLMSys/issues) 提出建议。

[![LLMSys 贡献者](https://contrib.rocks/image?repo=ZOMI-CHEN%2FLLMSys)](https://github.com/ZOMI-CHEN/LLMSys/graphs/contributors)

贡献者图由 [contrib.rocks](https://contrib.rocks) 生成。

部分文章和课件来自 [AIInfra](https://github.com/Infrasys-AI/AIInfra)，保留作者署名和[原许可](https://zomi-chen.github.io/LLMSys/LICENSE-AIInfra)。文章内保留原文链接。首页的章节表参考了 [AIInfra README](https://github.com/Infrasys-AI/AIInfra/blob/main/README.md)。
