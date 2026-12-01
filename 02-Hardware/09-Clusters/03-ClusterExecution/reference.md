<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 9.3 集群执行架构与数据流

**大纲范围**　预训练、后训练与推理的集群执行流程；多网络平面：计算面、参数面、存储面、业务面、控制面与管理面；Scale-Up/Scale-Out Fabric、Storage Fabric、In-band/Out-of-Band Management；业务接入、任务分发、训推资源池、权重同步、PD 分离；多平面组网、流量隔离与端到端数据通路

## 集群资源管理与调度

**贯穿模型写作切入点**　为两模型分别写成组申请，比较预留、优先级、队列等待和拓扑约束。

### Kubernetes、Kueue、Volcano 与 DRA

- **工程教程** [NVIDIA GPU Operator with MIG](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.3/gpu-operator-mig.html>) — 对照 MIG 配置、节点 label、设备切分和共享策略。
- **工程教程** [NVIDIA GPU Operator: GPU Sharing with Time-Slicing](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>) — 以 Pod 资源示例讲调度配额、time-slicing 两类隔离边界及监控限制。
- **官方资料** [Kueue concepts](<https://kueue.sigs.k8s.io/docs/concepts/>) — 官方文档。查队列、配额、资源 flavor 和 topology-aware scheduling。
- **官方资料** [Volcano Gang Scheduling](<https://volcano.sh/en/docs/plugins/#gang>) — 官方文档。查 PodGroup 和成组调度条件。
- **官方资料** [Kubernetes Dynamic Resource Allocation](<https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/>) — 官方文档。查 ResourceClaim、DeviceClass 和版本条件。

### Slurm、Ray 与 Gang Scheduling

- **官方资料** [Kueue concepts](<https://kueue.sigs.k8s.io/docs/concepts/>) — 官方文档。查队列、配额、资源 flavor 和 topology-aware scheduling。
- **工程教程** [NVIDIA GPU Operator with MIG](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.3/gpu-operator-mig.html>) — 对照 MIG 配置、节点 label、设备切分和共享策略。
- **工程教程** [Hugging Face: The Ultra-Scale Playbook](<https://huggingface.co/spaces/nanotron/ultrascale-playbook>) — 按图推导显存、梯度累积与 DP/TP/PP、专家并行，图注和例子可用于复核通信口径。
- **官方资料** [Slurm GRES scheduling](<https://slurm.schedmd.com/gres.html>) — 官方文档。查 GPU、MPS 与资源绑定。
- **官方资料** [Ray placement groups](<https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html>) — 官方文档。比较 PACK、SPREAD 和成组预留。

## GPU 共享与拓扑感知调度

**贯穿模型写作切入点**　对照共享 GPU 和独占部署的资源边界，按 GPU、NIC、NUMA 联合放置。

### MIG、MPS 与 vGPU

- **工程教程** [NVIDIA GPU Operator with MIG](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.3/gpu-operator-mig.html>) — 对照 MIG 配置、节点 label、设备切分和共享策略。
- **工程教程** [NVIDIA GPU Operator: GPU Sharing with Time-Slicing](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>) — 以 Pod 资源示例讲调度配额、time-slicing 两类隔离边界及监控限制。
- **官方资料** [NVIDIA MIG User Guide](<https://docs.nvidia.com/datacenter/tesla/mig-user-guide/>) — 官方文档。查硬件切分、计算和显存 profile。
- **官方资料** [NVIDIA MPS documentation](<https://docs.nvidia.com/deploy/mps/>) — 官方文档。对照并发进程共享、资源划分和隔离。
- **官方资料** [NVIDIA vGPU documentation](<https://docs.nvidia.com/vgpu/>) — 官方文档。核对虚拟化配置和支持矩阵。

### HAMi、GPU/NIC Affinity 与联合放置

- **工程教程** [NVIDIA GPU Operator with MIG](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/26.3/gpu-operator-mig.html>) — 对照 MIG 配置、节点 label、设备切分和共享策略。
- **工程教程** [NVIDIA GPU Operator: GPU Sharing with Time-Slicing](<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>) — 以 Pod 资源示例讲调度配额、time-slicing 两类隔离边界及监控限制。
- **源码教程** [HAMi project](<https://github.com/Project-HAMi/HAMi>) — 官方实现。读 GPU 共享与 Kubernetes 调度接口。
- **官方资料** [Kubernetes Topology Manager](<https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>) — 官方文档。查看 CPU 和设备的 NUMA 拓扑对齐。
- **技术报告** [NCCL Deep Dive: Cross Data Center Communication and Network Topology Awareness](<https://developer.nvidia.com/blog/nccl-deep-dive-cross-data-center-communication-and-network-topology-awareness/>) — 厂商工程报告。读多级网络、rail 和跨域拓扑映射。
