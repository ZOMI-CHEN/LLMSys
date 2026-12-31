<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.4 AI 集群执行架构

**大纲范围**　沿预训练、后训练和在线推理的执行流程，追踪任务分发、样本读取、集合通信、权重同步与 KV Cache 交接。把每条数据流映射到具体的加速器、网卡和交换网络，找出共享链路与流量隔离的边界。

## 多网络平面与物理连接

**贯穿模型写作切入点**　沿用 8.3 的超节点拓扑，分别标出计算面、参数面、存储面、业务面、控制面和管理面的端点。对照 Scale-Up、Scale-Out 和存储网络（Storage Fabric）的物理连接，区分带内管理与带外管理，检查哪些逻辑平面共用端口和上行链路。

- **参考架构** [NVIDIA DGX SuperPOD: Network Fabrics](<https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html>) — 对照 GB200 的计算网络、存储网络和管理网络，核对单柜与跨柜接线。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。

## 预训练与后训练的数据通路

**贯穿模型写作切入点**　对比 50B Dense 的梯度同步与 500B-A40 MoE 的专家分发。固定并行组规模，改变组内设备的位置，统计每步跨域发送的字节数，再检查同时写入检查点时是否争用同一出口。

- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **工程教程** [PyTorch Distributed Checkpoint](<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>) — 核对各训练进程保存和恢复分片的路径，区分存储流量与进程间通信。
- **官方资料** [verl fully asynchronous policy training](<https://github.com/verl-project/verl/blob/main/docs/advance/fully_async.md>) — 跟踪生成端把轨迹送往训练池、训练端把新权重发回生成池的两个方向，标明每批轨迹对应的策略版本。

## 在线推理与资源池分离

**贯穿模型写作切入点**　从业务接入和请求路由开始，比较 Prefill 与 Decode（PD）共置和分离时的执行路径。固定输入长度和请求到达率，估算跨池传输 KV Cache 所需的带宽，再检查请求排队和传输等待分别影响哪个时延指标。

- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 对照拓扑约束下的部署实验，区分首字时延、逐 token 时延与达标吞吐。
- **技术博客** [NVIDIA: How Dynamo 1.0 Powers Multi-Node Inference](<https://developer.nvidia.com/blog/?p=113961>) — 从部署图定位请求路由、KV 管理和两类计算实例，核对控制消息与数据传输的端点。

## 资源管理与调度（延伸阅读）

比较成组申请的预留、优先级、队列等待和拓扑约束。结合 GPU、NIC 与 NUMA 的位置，检查共享和独占部署下的任务放置如何改变上述数据通路。

### 任务分发与成组调度

- **官方资料** [Kueue concepts](<https://kueue.sigs.k8s.io/docs/concepts/>) — 官方文档。查队列、配额、资源 flavor 和 topology-aware scheduling。
- **官方资料** [Volcano Gang Scheduling](<https://volcano.sh/en/docs/plugins/#gang>) — 官方文档。查 PodGroup 和成组调度条件。
- **官方资料** [Kubernetes Dynamic Resource Allocation](<https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/>) — 官方文档。查 ResourceClaim、DeviceClass 和版本条件。
- **官方资料** [Slurm GRES scheduling](<https://slurm.schedmd.com/gres.html>) — 官方文档。查 GPU、MPS 与资源绑定。
- **官方资料** [Ray placement groups](<https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>) — 官方文档。比较 PACK、SPREAD 和成组预留。

### 设备共享与拓扑感知调度

- **官方资料** [Kubernetes Topology Manager](<https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>) — 官方文档。查看 CPU 和设备的 NUMA 拓扑对齐。
- **源码教程** [HAMi project](<https://github.com/Project-HAMi/HAMi>) — 官方实现。读 GPU 共享与 Kubernetes 调度接口。
- **工程教程** [NVIDIA GPU Operator with MIG](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.3/gpu-operator-mig.html>) — 对照 MIG 配置、节点 label、设备切分和共享策略。
- **工程教程** [NVIDIA GPU Operator: GPU Sharing with Time-Slicing](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>) — 以 Pod 资源示例讲调度配额、time-slicing 两类隔离边界及监控限制。
- **官方资料** [NVIDIA MIG User Guide](<https://docs.nvidia.com/datacenter/tesla/mig-user-guide/>) — 官方文档。查硬件切分、计算和显存 profile。
- **官方资料** [NVIDIA MPS documentation](<https://docs.nvidia.com/deploy/mps/>) — 官方文档。对照并发进程共享、资源划分和隔离。
- **官方资料** [NVIDIA vGPU documentation](<https://docs.nvidia.com/vgpu/>) — 官方文档。核对虚拟化配置和支持矩阵。

## 关联章节

- [6.7 Scale-Out 网络架构](../../06-Networks/07-ScaleOutArch/section.qmd)
- [7.4 训练数据](../../07-Storage/04-TrainingStorage/section.qmd)
- [7.6 推理与 KV Cache](../../07-Storage/06-KVStorage/section.qmd)
- [8.3 超节点架构](../03-Supernodes/reference.md)
- [8.6 万卡集群建设与交付](../06-ClusterDelivery/reference.md)
