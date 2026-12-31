<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.4 AI 集群执行架构

::: {.source-credit}
By ZOMI
:::

同一批加速卡可以分配给一次训练作业，也可以拆成两个推理资源池。设备数量相同，等待数据的地方却不同。训练进程可能在等最后一份梯度，推理进程可能在等另一个节点送来的 KV Cache。要找到瓶颈，先沿着模型的执行顺序找出谁在发送、谁在等待，再把这条路径放回[超节点架构](../03-Supernodes/section.qmd)中。

@fig-training-serving 左侧的进程需要一起推进训练，右侧两个副本可分别接收请求。前者要同时拿到一组可协作的设备，后者还要能在一个副本退出时把新请求送到另一个副本。

![训练与在线推理的典型逻辑架构。(a) 一个同步训练作业，虚线表示成组分配。(b) 两个可独立接单的模型副本，橙线表示权重与请求状态的数据路径](images/training-serving.png){#fig-training-serving .lightbox}

## 网络平面与物理连接

一次训练作业启动时，调度器通过控制面分配资源，训练进程通过存储面读取样本，随后通过计算网络交换张量。运维人员还需要通过管理网络查看节点状态。这里按用途划分流量，同一条物理链路可以承载多类流量。

@fig-ai-fabrics 把跨域张量交换和存储访问分开画。要判断两者会不会互相争用带宽，还要查机柜实际接到了哪些端口。

![AI 数据中心的逻辑网络平面。蓝色为域内 Scale-Up，绿色为跨域 Scale-Out，橙色为存储访问，灰色为服务接入与管理。不同用途可以共享物理设施](images/ai-fabrics.png){#fig-ai-fabrics .lightbox}

以 [GB200 的网络平面](../../06-Networks/07-ScaleOutArch/section.qmd#网络平面与硬件数据通路)为例，域内通信走 NVLink，跨域计算通信经网卡进入 Scale-Out 网络，存储和带内管理共享以太网。判断两股流量是否争用带宽时，要逐段核对网卡端口、交换机上行链路和传输方向。

在 @fig-superpod-fabrics 中，从主机端口分别追到计算、存储和管理交换机，可以核对每类流量经过的物理链路。

![DGX SuperPOD H100 的物理网络。(a) 主机端口。(b)(c) 计算与存储网络。(d)(e) 带内与带外管理网络。[NVIDIA 参考架构图 4、5、6、8、10](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)](images/superpod-fabrics.png){#fig-superpod-fabrics .lightbox}

物理网络也可以合用。DeepSeek 团队披露的 [Fire-Flyer 2](https://arxiv.org/abs/2408.14158) 使用 10,000 张 PCIe A100。@fig-fire-flyer (a) 的节点内有八张 GPU，共用一个 InfiniBand 网络接口。(b) 把集群分成两个区，每区采用 800 端口胖树，连接约 600 个 GPU 节点。存储服务器用两个接口分别接入两区，让两边共享数据。

![Fire-Flyer 2 的 (a) PCIe 计算节点和 (b) 计算存储融合网络，[SC24 论文图 4、5](https://arxiv.org/abs/2408.14158)](images/fire-flyer.png){#fig-fire-flyer .lightbox}

## 预训练与后训练的数据通路

设两个数据并行副本分别位于两个超节点。每个副本读入不同的样本，在本域内完成一层的张量并行计算。反向传播产生梯度后，两个副本中持有相同参数分片的进程需要跨域同步梯度。若同步尚未结束，依赖这份梯度的更新就得等待。保存[训练检查点](../../07-Storage/04-TrainingStorage/section.qmd#训练状态与-checkpoint-存储)时，进程还要把状态分片写入存储系统。

在生成和训练分池的强化学习任务中，数据还要往返于两个资源池。生成池用当前策略采样，把[生成轨迹](../../07-Storage/04-TrainingStorage/section.qmd#大规模后训练动态数据存储)交给训练池。训练池更新参数，再把新权重同步给生成池。评估跨池流量时，需要分别记录两个方向的传输量和更新频率。

## 在线推理与资源池分离

业务入口收到请求后，路由器把它交给处理输入的 Prefill 实例。若同一实例继续执行 Decode，就可以直接使用本地的 KV Cache。若两阶段分属不同的超节点，Decode 实例必须先拿到所需的 KV 分片，才能用这些历史状态生成后续 token。

此时，分发请求的控制消息与传输 KV Cache 的数据量相差很大。把两个实例放得更远，可能让许多请求同时经过同一组上行链路。可以沿用 [7.6 的跨区带宽算例](../../07-Storage/06-KVStorage/section.qmd#推理状态存储的系统性能分析)，只统计实际穿过该组链路的同向流量。

Kimi 的生产推理系统 [Mooncake](https://www.usenix.org/conference/fast25/presentation/qin)，[原文图 2，第 156 页](https://www.usenix.org/system/files/fast25-qin.pdf#page=3) 把这项开销纳入请求调度。沿 @fig-mooncake 左侧看，全局调度器 Conductor 要为同一条请求选定预填充实例和解码实例。GPU 节点上的 CPU、DRAM、SSD 和支持 RDMA 的网卡共同支撑分布式 KV 缓存池。缓存留在不同机器上，调度器能查到哪些前缀可用、取回它们要经过什么路径。

![Kimi 的 Mooncake 推理架构。预填充池、解码池与分布式 KV 缓存池通过传输引擎协作，[Qin 等 FAST 2025 图 2](https://www.usenix.org/conference/fast25/presentation/qin)，[原文图 2，第 156 页](https://www.usenix.org/system/files/fast25-qin.pdf#page=3)](images/mooncake.png){#fig-mooncake width=87% .lightbox}

## Kubernetes 控制面的容器编排与作业管理

上述数据路径取决于进程最终运行在哪些节点上。下面以 Kubernetes 为例，说明控制面如何启动容器、维持服务副本和管理批处理任务。

@fig-hypercomputer 将硬件、软件与资源供给放在同一张图上。云平台先向租户交付一组有特定互联关系的机器，租户的编排系统再决定哪些进程运行在这些机器上。

![AI Hypercomputer 的硬件、开放软件与资源供给方式，Google Cloud，[2023 年发布架构](https://cloud.google.com/blog/products/ai-machine-learning/introducing-cloud-tpu-v5p-and-ai-hypercomputer)](images/google-ai-hypercomputer.png){#fig-hypercomputer width=72% .lightbox}

> Author by: 何晨阳

k8s 本质上是面向数据中心的操作系统，容器编排和作业管理是云原生架构的核心支撑。其中容器编排负责应用容器的自动部署、扩缩容、负载均衡和自愈，保证服务高可用运行。同时作业管理则专注于批处理和定时任务的自动调度与容错，提升任务执行可靠性和自动化水平。

### 容器编排

首先我们来思考为什么需要容器编排？其有哪些优势？其实现原理是什么？

#### 容器编排的由来

随着复杂应用和大规模部署的挑战，使用复杂脚本来管理大规模机器的方法变的越来越力不从心。同时在面对服务扩缩容、故障自愈、资源优化等问题时，也缺少一套统一的方案来应对。于是“容器编排”这项技术应运而生。

这项技术正是基于前文介绍的 Cgroups 与 Namespaces 等基础技术，为容器发展奠定了基础。Linux Containers 是早期容器实现，后面随着 Docker 诞生，提供了标准化的容器镜像格式和相应的命令行工具，但是此时还缺乏自动化等编排能力。随着 Docker Compose、Docker Swarm 等编排工具的发展，容器逐步具备了调度编排等能力。随着 Kubernetes 的开源，其逐步成为容器编排领域内的事实标准，拥有全球最大的开源社区，并构建了丰富的生态工具，引领着云原生技术发展。

#### 容器编排的优势

**其最大的优势便是自动部署与管理**，只需要开发运维人员预先定义好期望的状态，系统便能自动运行，直至达到期望的状态。

**弹性扩缩容的能力**，可以根据负载自动增加或减少容器副本数，优化资源利用率，提升服务的弹性。

**故障自愈能力**，随着机房机器规模的增长，机器故障也逐渐成为常态。其能够自动检测容器和节点故障，实现自动重启、迁移或替换，保障服务的高可用。

#### 实现原理

Pod 是 k8s 中最核心的设计之一，本质上是一组超亲密容器集合，容器间共享 IPC、Network、UTS 等命名空间，是 k8s 中最基本的单位。引入 Pod 后，应该如何让 Pod 内的容器能够共享资源和数据呢？

答案见下图中的 infra container。它作为 Pod 中第一个启动的容器，负责申请基础的 UTS、IPC、网络等命名空间，而其他容器通过 setns 共享该命名空间。但是 PID 和文件系统的命名空间仍然是隔离的，因为容器需要独立的文件系统，并且避免某些容器进程缺少 PID=1 的进程。当然，如果想要共享 PID 命名空间，也可以在 Pod 的 yaml 中设置 shareProcessNamespace:true 来实现。

![CRI 架构](images/01pod.png)

有了 Pod 作为最小调度单元后，于是又抽象出 Deployment 这个概念，用于管理应用发布。它可以通过定义 Pod 模版，来控制 ReplicSet 的创建和更新，实现滚动更新等管理功能。

以如下代码为例，其定义了期望的 Pod 副本数。可以看出 Deployment 的设计哲学是，通过声明式 API 定义期望的状态，只关注要做什么，不关注实现过程。

```yaml
apiVersion: apps/v1
kind: Deployment
spec:
  replicas: 3          # 期望的 Pod 副本数
  revisionHistoryLimit: 10  # 保留的旧 ReplicaSet 数量
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 1       # 允许超出期望副本数的最大 Pod 数
      maxUnavailable: 0 # 更新期间允许不可用的 Pod 数
  template:            # Pod 模板
    spec:
      containers:
      - name: nginx
        image: nginx:1.25.3

```

完成 Pod 相关功能定义后，再向上一层就需要对外暴露底层服务。这个功能就是通过**Service**和**Ingress**来实现。

Service 通过为变化的 Pod 提供稳定的访问入口，屏蔽 Pod Ip 变化带来的影响。Ingress 基于域名、路径等 L7 规则将外部请求路由到不同的 Service，比如 example.com/app1 路由到 app1-svc，example.com/app2 路由到 app2-svc。

如下图定义了 k8s 中核心功能模块关系图，本章节重点介绍了 Pod、Deployment、Service 和 Ingress 等概念，后续章节将继续介绍剩下的模块。

![k8s 核心功能模块图](images/01k8score.png)

#### 控制器模型

为了实现对不同的对象、资源的编排操作，核心就是通过控制器模型实现的。如下图所示，其首先会通过上半部分定义期望的状态，下半部分定义被控制对象的模版组成。

![CRI 架构](images/01controller.png)

定义完期望状态后，会通过控制循环，来将目标对象调谐到指定的状态，执行逻辑如下：

```go
for {
  实际状态 := 获取集群中对象 X 的实际状态（Actual State）
  期望状态 := 获取集群中对象 X 的期望状态（Desired State）
  if 实际状态 == 期望状态{
    什么都不做
  } else {
    执行编排动作，将实际状态调整为期望状态
  }
}
```

#### 关键功能

Kubernetes 通过声明式配置与控制循环机制，将容器编排抽象为四大核心能力，通过对这四种能力的总结，能进一步了解其设计背景与价值所在。

**资源分配智能化**的核心在于调度算法的优化与资源感知。k8s 调度器持续监控集群中各节点的资源状态，包括实时 CPU 利用率、内存剩余量、存储类型及网络拓扑。当用户提交 Pod 部署请求时，调度器不仅考虑基本的资源请求（requests）和限制（limits），还会结合节点亲和性规则（nodeAffinity）决定最优部署位置。例如，针对需要 GPU 加速的工作负载，调度器会筛选带有特定标签的节点，同时避免将高内存消耗的 Pod 部署到磁盘 I/O 密集型节点，防止资源竞争。存储的动态供给机制则通过 StorageClass 实现自动化卷创建，当 PersistentVolumeClaim 声明存储需求时，系统自动关联匹配的存储后端并挂载到 Pod，这种机制有效解决了传统运维中手动配置存储的繁琐问题。

**故障恢复自动化**依赖于控制器模式与健康检查机制的协同。每个 Deployment 控制器持续监听 APIServer 的状态变化，当检测到实际运行的 Pod 副本数低于预期时，立即触发 ReplicaSet 创建新实例。健康探针在此过程中起到关键作用：存活探针（LivenessProbe）定期检测应用进程状态，若连续失败则重启容器；就绪探针（ReadinessProbe）确保 Pod 完成初始化后再接入服务流量，避免请求分发到未准备好的实例。当底层节点发生故障时，节点控制器会标记节点状态为 NotReady，并启动驱逐流程，将受影响 Pod 重新调度到健康节点。这种设计使得单个节点或 Pod 的故障对整体服务的影响被控制在毫秒级，实现了系统层面的高可用性。

**基础设施抽象化**通过分层设计屏蔽环境差异。在存储层面，PersistentVolume 将物理存储设备抽象为统一接口，开发者只需声明所需存储大小和访问模式，无需关心底层是 NFS、云盘还是本地 SSD。（存储、网络等相关知识，后文会详细介绍）网络抽象则通过 Service 和 CNI 插件实现，ClusterIP 类型的 Service 为 Pod 集合提供稳定的虚拟 IP，Ingress 资源定义七层路由规则，而具体流量转发由 IngressController（如 Nginx、Traefik）实现。这种抽象机制使得应用可以无缝迁移跨公有云、私有云甚至边缘节点，运维人员通过统一 API 管理异构资源，显著降低了环境适配成本。

**变更操作无损化**的实现依赖于版本控制与流量管理策略。Deployment 控制器在更新镜像时，会创建新的 ReplicaSet 并逐步调整新旧副本集的比例，通过 maxSurge 参数控制同时创建的新 Pod 数量，maxUnavailable 参数确保最少可用实例数。在 Pod 终止阶段，kubelet 先发送 SIGTERM 信号触发应用优雅关闭流程，等待 terminationGracePeriodSeconds 后强制终止，确保进行中的请求处理完毕。对于需要零停机的高敏感服务，PreStop 钩子可执行自定义清理脚本，如从负载均衡器摘除节点。金丝雀发布场景下，通过 ServiceMesh 或 IngressAnnotation 将部分流量路由到新版本，验证通过后再全量切换，这种渐进式更新最大限度降低了变更风险。

一些主要功能的配置如下所示：

| 功能 | 描述 | 配置示例 |
|------|------|----------|
| 自动调度 | 基于资源需求和节点亲和性 | `nodeSelector: {disk: ssd}` |
| 自愈能力 | 自动重启故障容器 | `restartPolicy: Always` |
| 滚动更新 | 零停机部署 | `strategy: {type: RollingUpdate}` |
| 存储编排 | 动态挂载持久卷 | `persistentVolumeClaim: my-pvc` |

#### Deployment 配置示例

Deployment 是管理无状态应用的核心抽象对象，下面是一个配置示例，其定义了 Kubernetes Deployment 的 YAML 配置文件，用于部署一个 Nginx 服务的多副本实例：

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: nginx-deploy
spec:
  replicas: 3
  selector:
    matchLabels:
      app: nginx
  template:
    metadata:
      labels:
        app: nginx
    spec:
      containers:
      - name: nginx
        image: nginx:1.25
        ports:
        - containerPort: 80
```

### 作业管理（Job Management）

Kubernetes 作业管理通过 Job 和 CronJob 实现了对非持续型任务的精细化控制，主要包括一次性任务和定时执行任务。

#### Job（一次性任务）

运行直到**成功完成**（退出码为 0）的离散任务，配置示例如下所示，定义了完成任务总数、同时运行 Pod 数量等：

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: data-processing
spec:
  completions: 6     # 需要完成的任务总数
  parallelism: 2     # 同时运行的 Pod 数量
  backoffLimit: 3    # 失败重试次数
  template:
    spec:
      containers:
      - name: processor
        image: data-tool:v3.2
        command: ["python", "/app/process.py"]
      restartPolicy: OnFailure  # 失败时自动重启
```

#### CronJob（定时执行任务）

下面定义了一个每天 3 点运行的任务示例：

```yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: daily-report
spec:
  schedule: "0 3 * * *"  # 每天 3 点运行
  jobTemplate:
    spec:
      template:
        spec:
          containers:
          - name: report-generator
            image: report-tool:latest
          restartPolicy: OnFailure
```

#### 关键参数

作业管理的一些关键配置参数如下所示：

| 参数| 作用 | 示例值 |
|------|------|----------|
| backoffLimit | 失败重试次数 | 3 |
| activeDeadlineSeconds | 任务超时时间 | 3600 |
| successfulJobsHistoryLimit | 保留成功 Job 记录数 | 5 |
| failedJobsHistoryLimit | 保留失败 Job 记录数 | 2 |

#### 容器编排 vs 作业管理对比

下面比较了容器编排和作业管理各自适用的场景以及一些策略差别：

| 维度| 容器编排（Deployment） | 作业管理（Job/CronJob） |
|------|------|----------|
| 设计目标 | 长期运行服务 | 离散任务执行 |
| 生命周期 | 持续运行 | 运行到完成/超时 |
| 重启策略 | Always (默认) | OnFailure/Never |
| 扩缩容机制 | HPA 自动扩缩 | parallelism 手动控制并发 |
| 典型场景 | Web 服务/数据库 | 批处理/定时报表/数据迁移 |

#### 最佳实践

下面是使用时的推荐的一些最佳配置：

- **资源限制：为 Job 设置 resources.requests/limits 避免资源竞争。**
- **超时控制：使用 activeDeadlineSeconds 防止任务卡死。**
- **存储分离：Job 中挂载临时卷（emptyDir）避免数据残留。**
- **监控：通过 Prometheus 监控 Job 执行状态和时长。**

k8s 通过容器编排和作业管理，实现了大规模容器部署，解决了手动调度效率低、易出错等问题，通过 Job/CronJob 优化了批处理任务管理。借助这两大能力，实现了从基础设施到应用层的全栈自动化，构建了现代分布式系统的基石。

## 总结与思考

把两个进程从同一超节点移到不同超节点后，哪些通信会改走网卡？如果这时训练任务开始写检查点，哪些链路上的流量会增加？回答这两个问题，需要同时知道进程的位置、数据的去向和网络的接线方式。

## 参考与引用

- https://aws.amazon.com/cn/what-is/container-orchestration/
- [Kubernetes 工作负载管理](https://kubernetes.io/docs/concepts/workloads/)
- https://www.thebyte.com.cn/container/summary.html
