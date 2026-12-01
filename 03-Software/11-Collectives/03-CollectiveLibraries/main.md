# 11.3 集合通信库架构

## NCCL 整体架构

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/04CommLibrary/04NCCLIntro.md)
:::

Author by: 刘军

在使用 GPU/NPU 进行大模型训练或推理时，因为模型太大所以需要使用多张卡组成集群，此时多卡之间的通信离不开 NCCL 通信库，本节主要介绍 NCCL 的通讯架构和工作原理。

### NCCL 基本介绍

本节主要参考英伟达官网（[https://developer.nvidia.com/nccl](https://developer.nvidia.com/nccl，)）关于 NCCL 的介绍，NCCL 是英伟达为实现 GPU 和 GPU 之间互联通信的集合通信库，提供相关协议和 API 接口。相关代码实现在 Github（[https://github.com/NVIDIA/nccl](https://github.com/NVIDIA/nccl)）开源，同时提供相关性能测试参考。

![NCCL 开源](images/04NCCLIntro01.png)

在整个深度学习软件栈中，最底层的是英伟达 GPU 相关硬件组成的多卡集群，中间层是 CUDA，更上层是基于 CUDA 实现的 NCCL，CUDNN 和 CUBLAS 等相关库，最上层就是 Tensorflow，PyTorch 等各种深度学习框架。

![CUDA 软件栈](images/04NCCLIntro02.png)

#### 神经网络训练流程

在单张 GPU 卡上进行神经网络训练时，首先将数据 Batch 加载到 GPU，然后模型前向计算预测和损失，之后自动微分反向计算梯度，优化器用梯度更新模型参数，然后重复上面的过程。

+ 数据加载 (Data Loading)：数据样本被组合成一个 Batch（批次）。Batch Size（批次大小）是一个关键的超参数，决定了每次迭代用于计算梯度的样本数量。例如，Batch Size = 32 意味着每次处理 32 张图片或 32 个文本序列。

+ 前向传播 (Forward Pass)：模型根据存储在 GPU 显存中的当前参数（Parameters / Weights）逐层（Layer by Layer）进行计算，例如卷积、矩阵乘法、激活函数，每一层的输出是下一层的输入。经过所有层后，模型产生最终的预测输出（Predictions），例如图像分类的类别概率、回归的预测值。

+ 反向传播 (Backward Pass / Backpropagation)：前向传播计算得到的损失值（Loss），根据链式法则（Chain Rule），自动微分引擎计算损失值相对于模型每一层参数的偏导数（Partial Derivatives），这些偏导数就是梯度（Gradients）。 最终引擎计算出损失值相对于模型所有可训练参数的梯度，这些梯度存储在 GPU 显存中，与对应的参数形状相同。

+ 参数更新 (Parameter Update / Optimization Step)：反向传播计算得到的所有参数的梯度，优化器利用梯度和其内部状态以及学习率（Learning Rate）等超参数，计算出每个参数实际的更新量，参数更新旨在沿着梯度下降的方向，稍微改进模型在这个 Batch 上的表现。

+ 循环迭代 (Iteration Loop)：遍历整个训练数据集一次称为一个 训练轮次（Epoch），模型通常需要训练多个 Epoch 才能收敛到较好的性能。

![单张 GPU 神经网络训练](images/04NCCLIntro03.png)

在使用多 GPU 进行数据并行训练时核心思想是复制相同的模型到多个 GPU 上，每个 GPU 处理不同的数据子集（Batch），然后聚合所有 GPU 计算出的梯度，并用聚合后的梯度更新所有 GPU 上的模型副本，确保所有副本始终保持一致。全局 Batch Size 是单卡 Batch Size 乘以 GPU 数量，例如，4 个 GPU，单卡 Batch Size=32，则全局 Batch Size=128。这些子 Batch 被分发到各个参与训练的 Local GPU（本地 GPU）的显存中。每个 GPU 获得一个互不重叠的子 Batch，每个 GPU 上的模型副本（Model Replica）具有完全相同的初始参数，独立地进行前向传播计算。每个 GPU 独立计算出损失值相对于其本地模型副本所有参数的本地梯度（Local Gradients），这些梯度存储在各自 GPU 的显存中。

为了计算能代表整个全局 Batch（128 个样本）的梯度，需要聚合所有 GPU 上计算出的本地梯度（每个只基于 32 个样本），这是数据并行中最核心的通信步骤。使用高性能通信库 NCCL 执行 Allreduce 操作（通常使用 SUM 或 AVERAGE 操作）。经过 Allreduce (+ Averaging) 操作后，所有 Local GPU 上存储的每个参数的梯度值都变得完全相同，且代表了整个全局 Batch 的平均梯度信息，这一步确保了模型更新的梯度在所有副本上是一致的。

然后进行本地参数更新，由于每个 Local GPU 现在拥有相同的、基于全局 Batch 的平均梯度。经过一次迭代后，多 GPU 训练更新的模型参数与在单个超大 GPU 上使用全局 Batch 进行一次训练更新的结果是等效的，然后循环迭代。

![多张 GPU 神经网络训练](images/04NCCLIntro04.png)

#### 节点内和节点间通信

在使用多 GPU 进行数据并行训练时，使用 NCCL Allreduce (通常 Sum + Average) 将所有 GPU 的本地梯度聚合为全局平均梯度，并确保每个 GPU 都获得一份相同的副本。大小相同的子 Batch 能确保每个 GPU 的计算负载相对均衡，避免某些 GPU 等待其他 GPU 完成计算（负载不均衡），可以最大限度地利用所有 GPU 的算力。

NCCL 通过三大硬件协调通信过程，其中 GPU 负责执行 Reduce 操作并在缓冲区之间迁移数据；CPU 负责启动计算 Kernel 及 Host 端的协调管理；NIC 网卡承担跨节点数据包传输任务。

##### 节点内数据传输

NCCL 采用层次化架构来实现节点内通信，优先选择同一物理机内 GPU 间延迟最低、带宽最高的传输路径。该策略深度依赖 NVIDIA 的 GPUDirect P2P 技术，使 GPU 能够直接访问彼此的显存，不需要通过 CPU 系统内存进行中转。

![节点内数据传输](images/04NCCLIntro05.png)

##### 节点间数据传输

NCCL 根据可用硬件在两种主要网络传输协议之间进行选择，首先是基于套接字的通信，当 NIC 不支持 RDMA 时，NCCL 采用套接字传输，在此模式下，中间缓冲区被分配为 Host 内存中的 CUDA 固定内存。

针对 IB 或 RoCE 等高性能网络，NCCL 采用传输方案利用 RDMA 技术，在最小化 CPU 干预的情况下实现节点间的直接数据传输。与套接字传输类似，所有传输均通过中间缓冲区进行中转，但该缓冲区的具体位置取决于硬件支持及配置参数。

![节点间数据传输](images/04NCCLIntro06.png)

实际 GPU 和 GPU 进行通信的目的是同步神经网络模型里面的参数，同步的过程可以分为节点内（Intra-node）使用 NVLink/PCI 通信和节点之间（Inter-node）使用 Sockets/RDMA 进行通信，一般来说通信的带宽和效率，节点内会高于节点之间。

![节点内/间数据传输带宽比较](images/04NCCLIntro07.png)

### 初始化过程

NCCL 用于在多个 GPU 之间进行高效的通信，在开始集合通信（如 AllReduce、Broadcast 等）之前，NCCL 必须初始化并建立通信所需的连接。NCCL 提供了相关 API，接下来解释相关 API 是如何定义和工作的。

#### 建立通信所需的连接

初始化的执行过程主要分为 worker0 和 workers，worker0 可以看作是一个父节点或者父线程，首先初始化一个具体的 id 来声明自己是一个主线程，然后通知通信域中的所有其它 rank，其它并行的线程在感知或接受主线程的 id 之后会进行初始化去获取它相关的 IP，在拿到对应的 IP 信息之后开始真正去执行对应的 All-reduce 完成集合通信的操作。

![Bootstrap 基本过程](images/04NCCLIntro08.png)

可以看出在整个初始化过程中，NCCL Bootstrap 在同一个任务中使用 TCP/IP sockets 去连接不同的 Ranks，然后提供一个带外信道在 Ranks 间传输不同的数据。Bootstrap 操作在 NCCL 整个生命周期内都是可用的，不过主要用于初始化阶段，当然也可以用于动态连接时 send/recv 操作。

![初始化过程](images/04NCCLIntro09.png)

#### Bootstrap 代码实例

NCCL Bootstrap 过程是这一初始化的关键部分，目标是让所有参与通信的进程（每个进程通常对应一个 GPU）相互发现并建立连接。这个过程通常包括以下步骤：

1.**启动参数**：每个进程在启动时知道自己的信息（如本地 IP 地址、端口号、rank 等）以及一个共同的“引导信息”，这个信息通常包括一个或多个根进程的地址，用于协调发现过程。

2.**建立初始连接**：在 NCCL 中，通常使用一个或多个“引导服务器”或指定一个进程作为根（root）来协调。每个进程首先连接到这个根进程，并交换自己的网络地址信息。

3.**信息交换**：根进程收集所有进程的信息（如 IP 地址、端口号、rank 等），然后将这些信息广播给所有进程。这样每个进程就知道了所有其他进程的网络位置。

4.**建立对等连接**：每个进程使用获取到的信息与其他进程直接建立连接，这些连接将用于后续的集合通信操作。

5.**握手与验证**：建立连接后，进程之间会进行握手，验证彼此的身份，并协商通信参数（如协议、缓冲区大小等）。

在 NCCL 中，这个 Bootstrap 过程通常是通过一个名为 `ncclCommInitRank`或 `ncclCommInitAll`的 API 函数触发的。在底层，NCCL 使用套接字（sockets）进行初始的通信，然后可能会切换到更高效的传输方式（如 InfiniBand Verbs，或者通过 NVLink 进行 GPU Direct 通信）。

值得注意的是，NCCL 的 Bootstrap 过程需要确保所有进程能够相互通信，因此网络配置必须允许这些进程之间的连接。下面是一个简化的代码示例，展示如何使用 NCCL 进行初始化（包括 Bootstrap 过程）：

```c
#include<nccl.h>
#include<mpi.h> // 假设使用 MPI 来启动多个进程

int main(intargc, char*argv[]) {
  MPI_Init(&argc, &argv);
  int world_rank, world_size;

  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);

  ncclUniqueId id;

  if (world_rank == 0) {
    ncclGetUniqueId(&id); // 根进程生成唯一的 ID
  }

  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD); // 广播给所有进程

  ncclComm_t comm;
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  ncclCommInitRank(&comm, world_size, id, world_rank); // 初始化 NCCL 通信器

  // ... 使用 NCCL 进行集合通信 ...
  ncclCommDestroy(comm);
  cudaStreamDestroy(stream);
  MPI_Finalize();

  return 0;
}
```

在这个例子中使用 MPI 来启动多个进程。根进程（rank 0）调用 `ncclGetUniqueId`生成一个唯一的 ID，然后通过 MPI 广播给所有进程。每个进程（包括根进程）调用 `ncclCommInitRank`，传入这个 ID、总的进程数和自己的 rank。在 `ncclCommInitRank`函数内部，NCCL 执行了 Bootstrap 过程：每个进程尝试连接到根进程（通过 ID 中包含的地址信息），交换各自的地址信息，然后建立相互之间的连接。

需要注意的是，这个例子使用了 MPI 来广播 NCCL 的唯一 ID，但实际上，NCCL 并不依赖 MPI。任何能够将唯一 ID 从根进程传递到其他进程的方法都可以使用。

NCCL 的 Bootstrap 过程是一个关键步骤，它使得所有参与通信的进程能够相互发现并建立连接，为后续的集合通信做好准备。这个过程依赖于一个共同的引导信息（唯一 ID）和初始的根进程来协调信息的交换。

### 通信架构

在使用 NCCL 进行多 GPU 或多节点通信时，高性能计算和分布式计算中常见的通信初始化流程主要包括拓扑检测、图搜索，图连接和 Kernel 执行，在完成 Bootstrap 初始化之后，主要分为 4 步来进行通信：

+ 拓扑检测（Topology Detection）：首先 NCCL 会感知具体的物理拓扑，比如 GPU 之间的通信、CPU 之间的通信，使用 NVLink 或者 NVSwitch 通信；

+ 图搜索（Graph Search）：在获得了具体的拓朴信息之后，会进一步检索查找到拓扑关系中具体的环或者树结构；

+ 图连接（Graph Connection）：有了拓朴信息之后进行图连接，把节点和节点之间的连接关系转变为对应的序列形成图；

+ Kernel 执行（Kernel Execution）：得到图之后可以通过 CUDA 执行具体的集合通信操作。

![通信初始化 4 个流程，拓扑检测、图搜索，图连接，Kernel 执行](images/04NCCLIntro10.png)

#### 拓扑检测

拓扑检测是通信初始化的第一步，其目的是确定计算节点（如 GPU 或 CPU）之间的物理连接关系。具体来说 NCCL 会检测系统中的硬件资源，例如 GPU 的数量、位置以及它们之间的连接方式。对于 GPU，NCCL 会检查它们是否通过 NVLink 或 NVSwitch 连接。

NCCL 还会识别不同硬件之间的通信路径。例如，它会确定哪些 GPU 可以直接通过 NVLink 通信，哪些需要通过 PCIe 总线或网络接口进行通信。对于 CPU 之间的通信，它会检测 CPU 之间的 NUMA 拓扑结构。在检测拓扑的同时，NCCL 还会评估不同通信路径的性能，例如带宽和延迟。这些信息对于后续的通信优化至关重要，因为不同的通信路径可能具有不同的性能特性。

#### 图搜索

在拓扑检测完成后，NCCL 会根据检测到的拓扑信息进行图搜索，以确定最优的通信结构。NCCL 会尝试在拓扑图中找到环（Ring）或树（Tree）结构。这些结构是集合通信（如 AllReduce、Broadcast 等）的常用拓扑形式。

在环结构中，每个节点（GPU 或 CPU）都与两个相邻节点相连，形成一个闭环。这种结构适用于某些类型的集合通信，例如环形 AllReduce。在树结构中，节点以层次化的方式连接，通常有一个根节点，其他节点通过分支连接。树结构适用于广播（Broadcast）和归约（Reduce）等操作。

NCCL 会根据拓扑检测阶段收集的性能数据，选择最优的通信结构。例如，如果某些 GPU 之间的 NVLink 连接具有高带宽和低延迟，NCCL 可能会优先选择这些连接来构建通信结构。

![拓扑检测和图搜索过程](images/04NCCLIntro11.png)

#### 图连接

在确定了通信结构（环或树）之后，NCCL 会进行图连接，将节点之间的连接关系具体化。NCCL 会为每个节点之间的连接建立通信通道。这些通道可以是 NVLink、PCIe 或其他网络连接。具体来说，NCCL 会配置每个节点的通信接口，确保它们能够按照预定的拓扑结构进行通信。

NCCL 会将节点之间的连接关系序列化，形成一个具体的通信图。这个图定义了每个节点在通信过程中的角色和通信顺序。例如，在环结构中，每个节点会知道它的前驱和后继节点是谁；在树结构中，每个节点会知道它的父节点和子节点。

NCCL 还会为每个通信通道配置合适的通信协议。例如，对于 NVLink 连接，NCCL 会使用专为 NVLink 优化的协议；对于网络连接，它会使用 TCP/IP 或其他网络协议。

![图连接过程](images/04NCCLIntro12.png)

#### Kernel 执行

最后一步是 Kernel 执行，即在构建好的通信图上执行具体的集合通信操作。NCCL 会通过 CUDA API 调用 GPU 上的 Kernel 来执行通信操作。这些 Kernel 是预先编写好的，用于实现各种集合通信算法，例如 AllReduce、Broadcast、Reduce 等。

在 Kernel 执行过程中，数据会在节点之间传输。NCCL 会确保数据传输的正确性和同步性。例如，在 AllReduce 操作中，每个节点会将自己的数据发送给其他节点，并接收其他节点的数据，最终每个节点都获得全局聚合的结果。NCCL 在 Kernel 执行阶段还会进行一些性能优化，它会根据通信图的拓扑结构和节点之间的连接性能，动态调整数据传输的顺序和方式，以提高通信效率。

上面四个步骤共同构成了 NCCL 在多 GPU 或多节点环境中的通信初始化和执行流程。拓扑检测提供了硬件连接信息，图搜索确定了最优的通信结构，图连接将通信关系具体化，而 Kernel 执行则实现了具体的通信操作。通过这一系列步骤，NCCL 能够高效地完成大规模并行计算中的集合通信任务。

![Kernel 执行过程](images/04NCCLIntro13.png)

### 节点间通信

在节点之间通信，首先需要明确多 GPU 节点和交换机之间的连接方式，英伟达采用了多轨的连接方式，比如不同节点上的 GPU 连接到同一个交换机上。当假设通过 NIC 网口可以在节点间进行高效通信，那么具体的连接方式就是对每个节点的 Rings 进行相互连接。

![节点间通信](images/04NCCLIntro14.png)

节点之间通信采用环（Rings）和树（Trees）两种方式，当采用环的通信方式时会把不同 GPU 组成一个具体的环连接，采用树的通信方式则是把不同节点组成一个子树图，节点内通过多块 NIC 网卡聚合带宽，实际的节点之间通信取决于物理拓扑的感知结果。

![节点间通信需要考虑实际的物理拓扑](images/04NCCLIntro15.png)

当节点规模很大的时候，节点间通信采用双二叉树（Dual binary tree）进行建图和通信，此时两棵树二叉树有两种模式，两棵互补二叉树，每一棵树处理一半的数据，充分利用网络带宽，可以最大化局部通信。

![双二叉树建立图和通信](images/04NCCLIntro16.png)

### CUDA 执行核心

GPU 核心内通过 GPU 内 FIFO 队列从其他 GPU 中接收和发送数据，同时使用本地和远程缓冲区执行 reductions 和 copy 操作，相关操作结束之后再通过 FIFO 输出到下一个 GPU 中。

![节点内 CUDA 执行](images/04NCCLIntro17.png)

GPU0 和 GPU1 之间可能通过 NVLink 或者 NVSwitch 进行连接，当发生跨节点时就需要通过交换机并使用 Sockets 或者 Infiniband 网络从一个节点的 CPU 发送一个代理的线程到另一个节点的 CPU。

![节点之间 CUDA 执行](images/04NCCLIntro18.png)

### 数据发送和接收

在数据发送和接收过程中，NCCL 对外提供了 send、recv、gather、scatter、alltoall、neighbor 等相关通信原语以及相关 API。例如 recvReduceSend 表示 GPU 从对端接收数据，与本地缓冲区执行归约操作，并将结果发送至下一个 GPU 的步骤。在执行过程中，NCCL 运行时通过循环步骤迭代调度这些原语，从而实现对不同算法、拓扑结构和传输层的灵活协调。

![不同通信原语](images/04NCCLIntro19.png)

通过网络模型的优化，通过比较不同 Alltoall 实现算法在不同 GPU 数量时的带宽和时延，可以看出随节点数增加，网络时延也会增加，因此在上万卡集群中时延会达到更高的峰值。随着节点数的增多，集群规模越大，网络处在满带宽的情况，因此带宽理论值可以指引优化方向。

![Alltoall 算法在不同 GPU 数量时的带宽和时延](images/04NCCLIntro20.png)

### 通信协议对比与使用

NCCL 使用 3 种不同的协议，分别是 LL、LL128 和 Simple，分别具有不同延迟（1us，2us 和 ~6us），不同带宽（50%、95% 和 100%）以及其他影响其性能的差异。时延越长带宽越高，时延越高带宽越长，不同协议在带宽和延迟之间做出了不同的权衡 。

![NCCL 通信协议对比](images/04NCCLIntro21.png)

LL，Low Latency 协议可以优化小数据量传输，比如在小数据量情况下，打不满传输带宽时，优化同步带来的延迟。8 bit 原子存储操作，提供低延迟通信。LL128，Low Latency 128 协议依赖硬件 NVLink 实现，128 bit 原子存储实现低延迟，能够以较低延迟达到较大带宽，NCCL 会在带有 NVLink 硬件上默认使用该协议。Simple 协议使用场景较少，比如 CPU 与 GPU 通过 PCIe 的场景进行通信。以下是 NCCL 通信协议的对比总结：

| **特性** | **Simple 协议** | **LL 协议** | **LL128 协议** | **选择策略** |
| --- | --- | --- | --- | --- |
| **设计目标** | 最大化**大消息带宽** | 优化**小消息低延迟** | 兼顾**低延迟 + 高带宽**（NVLink 优化） | 动态适配消息大小与硬件条件 |
| **同步机制** | 内存屏障（高开销） | 轻量级标志同步（4B 数据+4B 标志） | 轻量级标志同步（120B 数据+8B 标志） |  |
| **传输单元** | 大块数据 | 8 字节原子操作（含数据+标志） | 128 字节原子操作（含数据+标志） |  |
| **关键优势** | 大消息接近**峰值带宽** | 小消息**延迟极低** | 带宽利用率高（≈95%峰值） | • **小消息** → LL/LL128（优先延迟）   • **大消息** → Simple（优先带宽） |
| **核心限制** | 小消息**延迟高**（屏障开销主导） | **带宽严重受限**（峰值 25-50%）   • 禁用 GPUDirect RDMA   • 中间缓冲强制位于主机内存 | **依赖硬件支持**   • 需 128 字节原子写   • 跨节点流水线受限 | • 受 `NCCL_PROTO` 设置、系统拓扑、GPU 架构约束   • NCCL 自动调优 |
| **适用场景** | 大规模数据并行（如 AI 训练） | 延迟敏感型小消息（如参数同步） | 需平衡延迟与带宽的中小消息 |  |

NCCL 在运行时根据用户配置（如 NCCL_PROTO 参数）、集合通信算法及内部性能启发式规则，动态选择 Simple、LL 和 LL128 三种协议。若未显式指定协议，系统将基于拓扑结构、GPU 架构、消息大小等性能指标构建调优模型，自动选择最优的算法-协议组合。典型场景下，针对小消息采用 LL/LL128 以降低通信延迟，而对大消息则选用 Simple 以实现最大吞吐量。NCCL 支持 5 种集合通信操作的算法与通信协议，提供 6 种算法，但并非每种算法均适合每种协议。

![集合通信操作的算法支持的通信协议](images/04NCCLIntro22.png)

此外，不同节点通信拓扑结构，比如通信方式采用环或者树相关算法，很大程度上也会影响通信带宽。采用 16 个配备 NVIDIA GH200 的计算节点。每个节点提供 150GB/s 的节点内互联带宽，并通过 25GB/s 单向网络链路接入 Cray Slingshot 互连架构，基于此对 3 种 NCCL 通信协议在节点内与节点间 AllReduce 操作的性能进行了对比：

+ 在节点间，对于 Tree 和 Ring 算法：LL 协议与 LL128 协议在小消息（小于 64 KiB）场景表现最优。当 AllReduce 消息规模扩展至跨 16 节点的千兆字节量级时，其性能较 Simple 协议显著下降。

+ 在节点内通信场景中：LL128 协议凭借其充分利用 NVLink 的优势，在所有消息尺寸下均展现出稳定的性能表现。LL 与 Simple 分别在两个极端场景表现最优，Simple 协议擅长处理大消息。LL 协议则专精于小消息传输。

无论在节点内还是节点间通信环境下，Ring 算法在大消息传输中表现卓越，而 Tree 算法则更适用于小消息场景。

![通信方式采用环或者树相关算法对通信带宽的影响](images/04NCCLIntro23.png)

### 设备侧通信

NCCL 从 2.28 起提供设备侧通信 API，允许用户编写的 CUDA kernel 直接发起特定通信操作。对称窗口注册给各 rank 的缓冲区建立可供设备端定位的布局。节点内 load/store、NVLink 多播及 GPU 发起的网络通信各有不同的互连和运行环境要求。使用这些接口做计算通信融合时，应先确认目标环境支持的路径，并对照传统主机发起路径测量收益。

- [NCCL Device-Initiated Communication](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/usage/deviceapi.html)
- [NCCL User Buffer Registration](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2307/user-guide/docs/usage/bufferreg.html)

### 总结与思考

在单张和多张 GPU 卡上进行神经网络训练的基本过程中需要使用 NCCL 集合通信实现数据并行，梯度聚合确保每个 GPU 都获得一份相同的副本，同时大小相同的子 Batch 能确保每个 GPU 的计算负载相对均衡，避免某些 GPU 等待其他 GPU 完成计算（负载不均衡），可以最大限度地利用所有 GPU 的算力。

节点内数据传输优先选择同一物理机内 GPU 间延迟最低、带宽最高的传输路径。该策略深度依赖 NVIDIA 的 GPUDirect P2P 技术，使 GPU 能够直接访问彼此的显存，不需要通过 CPU 系统内存进行中转。

在进行节点间数据传输时，NCCL 根据可用硬件在两种主要网络传输协议之间进行选择，首先是基于套接字的通信，当 NIC 不支持 RDMA 时，NCCL 采用套接字传输，针对 IB 或 RoCE 等高性能网络，NCCL 采用传输方案利用 RDMA 技术。一般来说节点内通信的带宽和效率会高于节点之间的通信。

NCCL Bootstrap 过程是初始化的关键部分，目标是让所有参与通信的进程（每个进程通常对应一个 GPU）相互发现并建立连接，为后续的集合通信做好准备。

在使用 NCCL 进行多 GPU 或多节点通信时，拓扑检测提供了硬件连接信息，图搜索确定了最优的通信结构，图连接将通信关系具体化，而 Kernel 执行则实现了具体的通信操作。通过这一系列步骤，NCCL 能够高效地完成大规模并行计算中的集合通信任务。

NCCL 使用 LL、LL128 和 Simple 3 种不同的通信协议，分别具有不同延迟（1us，2us 和 ~6us），不同带宽（50%、95% 和 100%）以及其他影响其性能的差异。时延越长带宽越高，时延越高带宽越长，不同协议在带宽和延迟之间做出了不同的权衡 。与此同时不同节点通信拓扑结构，比如通信方式采用环或者树相关算法，很大程度上也会影响通信带宽。

### 内容参考

Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms，[https://www.arxiv.org/abs/2507.04786](https://www.arxiv.org/abs/2507.04786)

NCCL 系列之深入理解内部原理和运行机制，[https://mp.weixin.qq.com/s/EtPXyXD6l8Xt18pvMJxSLg](https://mp.weixin.qq.com/s/EtPXyXD6l8Xt18pvMJxSLg)

### 本节视频

<iframe src="https://player.bilibili.com/player.html?isOutside=true&aid=112991261428456&bvid=BV1SWpXe2Epa&cid=500001655289821&p=1" width="100%" height="500" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>

## XCCL 与异构通信

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/04CommLibrary/02XCCL.md)
:::

Author by: 刘军

本节主要介绍围绕 NCCL 衍生出的各种通信库（统称为 XCCL）。重点分析各种通信库的具体内容，比如 GLOO，MSCCL，HCCL 等。同时介绍业界有哪些有名的集合通信库，公司在训练自己的大模型时都会使用哪些库，以及在大模型训练过程中用到的集合通信库 XCCL 都有哪些优缺点。

### XCCL 基本概念

XCCL（XXXX Collective Communication Library）集合通信库，大体上会遵照 MPI 提供 API 的接口规定，实现包括点对点通信（SEND，RECV 等），集合通信（REDUCE，BROADCAST，ALLREDUCE）等相关接口。同时针对统一通信原语，在不同的网络拓扑实现不同的优化算法。每个公司可以根据自己的硬件设计或者是系统需要，在底层实现上进行相应改动，保证接口的稳定和性能。因此有了业界常见的通信库，如英伟达的 NCCL，微软的 MSCCL、Meta 的 GLOO、华为的 HCCL 等。

![基于 NCCL 的通信库](images/02XCCL01.png)

XCCL 在整个 AI 系统中是基于网络通信的拓扑之上进行构建的，向上层提供 AllReduce、AllGather、All2All 和 P2P 相关的通信原语，所有通信原语会集成在 AI 框架中，提供给 Megatron-LM，例如 MindSpeed 相关的分布式通讯库进行集成。这么多不同的 XCCL 通信库，核心功能都是实现点对点（P2P）和集合通信（CC）算法。

![XCCL 在 AI 系统中的位置](images/02XCCL02.png)

通信的具体算法在基本固定的情况下，各大厂家会基于 NCCL 在以下 3 个方面进行创新和改进：

（1）基础/集合通信算法创新：对开源网络拓扑编排算法进行优化，对基础通信算子&集合通信算法进行优化；

（2）网络传输优化：对拥塞控制、路由控制进行优化，对传输协议层、路由协议层等进行细化操作；

（3）端网协同专用优化：端网协同自研协议栈，匹配自研交换机，适配自研的网络架构进行优化。

以华为的 HCCL 为例，下面的架构图包括公共组件和用户 API，也是相关创新的具体要素。

![华为 HCCL](images/02XCCL03.png)

### NVIDIA NCCL

英伟达通信库 NCCL（Nvidia Collective Communication Library）作为业界标杆，具有以下优点：

（1）低延迟与高带宽：英伟达根据自己的 DGX 服务器优化通信路径和数据传输策略，实现了低延迟和高带宽；

（2）并行性：支持多并发集合操作，可以在不同数据流上同时进行通信，进一步提高了计算效率；

（3）容错性：GPU/网络连接出现故障，NCCL 自动重新配置通信路径，确保系统的健壮性和可靠性；

如下图所示，英伟达使用 Ring 网络结构在不同 GPU 和平台之间搬运数据。

![ring 网络](images/02XCCL04.png)

同时 NCCL 也支持多网卡集合通信操作，GPU Direct RDMA 技术以及节点内多进程和单进程使用。在使用 Flat Ring、Hierarchical Rings 和 Tree 不同通信算法时，ResNet-50 在不同数量 GPU 时的图像生成速度有所差异。

![不同算法的差异](images/02XCCL05.png)

NCCL 的优点在于其生态开源，支持用户按需自定义新的集合通信算法（ACCL、TCCL 等），同时内置基础通信算子开箱即用。同时灵活解耦，CUDA 等其它组件解耦并单独开发，版本独立演进和发布，在不同层级提供 API，灵活兼顾自定义性能增强算法，具有开发易用性，提供 NCCL Net Plugin 等 API。

同时 NCCL 也存在以下不足：

（1）节点间拓扑识别能力、流量监控、信息获取能力有限；

（2）GPU 和 Infiniband 搭配使用效果更好，但是对 RDMA 等网络支持的程度一般，因为英伟达主要在推动 Infiniband 相关的自家网络产品；

（3）缺乏对异构网络（clos/tours/RDMA）通信传输的系统级优化，需要用户基于原有接口进一步开发；

（4）集合通信算法编排不感知物理拓扑，当前内置 ring、tree 算法只适合 ring、tree 特定类型的物理拓扑；

（5）容错管理粒度粗，任意执行过程出错会导致 NCCL 重启。

因为以上不足，业界出现了多种多样的通信库。

### AMD RCCL

AMD 开源的通信库 RCCL（ROCm Communication Collectives Library）是 AMD ROCm 生态的一部分。在 AMD 自己的 GPU 软硬件生态中，RCCL 通常用于替代 NCCL，在 GPU 互联方面 Infinity Fabric 替代节点内的 NVSwitch，可以看出 AMD 拥有和 NVIDIA 相对等的软件和硬件产品以及相关生态。

![AMD ROCm 生态](images/02XCCL06.png)

AMD 的 RCCL 主要特性包括 GPU 到 GPU（P2P）直接通信操作，支持通过 PCIe 和 xGMI 互连在本地传输数据，支持通过 InfiniBand Verbs 和 TCP/IP 套接字在网络上传输数据。对标 CUDA 使用 NCCL 相同 API，所以 RCCL 还支持通信器和拓扑等特性，RCCL 中流特性与 NCCL 中流特性不同，它使用 HIP 流而不是 CUDA 流。下图是 AMD MI300X GPU 通过使用  Infinity Fabric 实现了 8 个 GPU 硬件的全互联。

![AMD MI300X GPU Infinity Fabric](images/02XCCL07.png)

### Intel oneCCL

oneCCL（oneAPI Collective Communications Library） 是 Intel 开发的一个高效通信库，作为 oneAPI 生态系统的一部分，支持不同设备之间的通信。

![oneCCL](images/02XCCL08.png)

oneCCL 支持多种通信模式，包括点对点、广播、规约等，同时支持 SYCL，可与最底层的驱动层配合，充分利用 Intel 的 NPU 和 GPU 硬件资源。提供自动线程亲和性设置功能，可以优化多核处理器上的并行性能。对于低精度数据类型，例如 BF16 提供专门的优化支持。

![oneCCL 性能](images/02XCCL09.png)

分别以 MPI 和 oneCCL 作为集合通信的后端，可以看出 oneCCL 通信效率明显高于 MPI。

![MPI 和 oneCCL 通信比较](images/02XCCL10.png)

### Meta Gloo

Meta 研发的通信库 Gloo 也是开源的，相关集合通信库主要集成在 Pytorch 的后端，是一个类似 MPI 的集合通信库。Gloo 提供一系列基于 CUDA-aware 的 All reduce 实现。Mate 开源机器学习集合通信库，对 all reduce 提供多种实现方案，比如 allreduce_ring、allreduce_ring_chunked、allreduce_halving_doubling 和 allreducube_bcube。集成 GPU-Direct，实现多 GPU 内存缓冲区间数据传输，减少 Host-Device 内存复制。Gloo 支持通过 PCIe 和 NVLink 等互连进行多 GPU 通信，同时 Gloo 支持不同的数据传输方式进行节点间和节点内的数据通信。

![Meta Gloo](images/02XCCL11.png)

在 Pytorch 的官方文档（[https://pytorch.org/docs/stable/distributed.html](https://pytorch.org/docs/stable/distributed.html)）中，特别说明了什么场景适合用 GLoo 以及在什么场景适合用 NCCL。在 CPU 分布式训练、使用 InfiniBand 或以太网交换机的场景中推荐使用 Gloo 作为后端，在 GPU 分布式训练场景中推荐使用 NCCL。

![Pytorch with Gloo](images/02XCCL12.png)

### Microsoft MSCCL

微软集合通信库 MSCCL（Microsoft collective communication library）是一个专为 Microsoft Azure 提供的异构加速平台，用于执行自定义集合通信算法。MSCCL 建立在 NCCL 之上，并利用其构建块来执行用户自定义的集合通信算法，从而提供一个统一、高效且可扩展的框架，以跨多个加速器执行集合通信算法，其关键特性之一是可编程性。由于加速器之间的互连具有不同的时延和带宽，通用的集合通信算法可能并不适用于所有拓扑和缓冲区大小。

在不同节点数量 A100 GPU 情况下，通过测试 MSCCL 支持的 AllToAll 算法带宽，其通信带宽明显优于 NCCL，尤其在通信时的 buffer size 比较大的情况下，优势更为明显。

![MSCCL 通信效率](images/02XCCL13.png)

通过在 H100 上进行测试，使用 msccl-tests-nccl 对 FP16 All-Reduce 和 All-Gather 算法进行了测试和比较，在时延方面，MSCCL 都做到了一定的加速效果，目前 MSCCL 也是一个开源的支持自定义集合通信算法的开源集合通信库。

![MSCCL 减少时延 ](images/02XCCL14.png)

### 阿里 ACCL

ACCL（Alibaba Collective Communication Library）是基于 NCCL 面向阿里云灵骏架构设计的集合通信库。结合阿里云自身网络特点以及丰富的大模型任务通信调优经验，提供更高的通信性能，并且具备一定的故障诊断和自愈能力。对万卡规模的 AI 集群提供无拥塞、高性能的集群通讯能力。

ACCL 的关键特性包括异构拓扑感知，如节点内 PCIe 与 NVLink/NVSwitch、节点间多轨 RDMA 网络，分层混合充分利用不同互连带宽。端网协同选路，算法与拓扑协同设计实现无拥塞通信，支撑训练性能上规模可扩展。在网多流负载均衡，多任务并发、资源争抢时保障整体吞吐。

![阿里灵骏 ACCL](images/02XCCL15.png)

更多技术细节来自于阿里 2021 年发表的一篇论文：EFLOPS: Algorithm and System Co-design for a High Performance Distributed Training Platform (2021)。阿里集合通信库主要实现了 BigGraph 网络拓扑，两层交换机分组互联，每层一个交换机和另一层交换机全互联，两层交换机间至少存在 N/2 个物理链路可用。两层交换机间最短路径确认，接入不同层次任意两个设备之间最短路径具有唯一性并等长。

![阿里 ACCL 组网](images/02XCCL16.png)

在不同数量 GPU 组成的集群场景下，在整体和单个 GPU 吞吐量方面，阿里的 ACCL 优于 NCCL。在大规模的场景，ACCL 为集群节点间 AllReduce 实现 Halving-Doubling 算法，比 Ring 有更优的通信开销控制效果，在典型的集合通信方法测试中可将性能提升 20%以上。

![ACCL 优于 NCCL](images/02XCCL17.png)

同时提供了 HD（Halving-Doubling）算法逻辑连接和 BigGraph 拓扑物理链路进行映射，避免链路争用，彻底解决网络拥塞。Halving-Doubling with rank-mapping（HDRM），从集合通信管理层面分配链路。在万卡规模下，可达 80%以上的线性集群能力。在百卡规模下，有效（计算）性能可达 95%以上，可满足 80%以上的业务场景需求。

![Halving-Doubling with rank-mapping](images/02XCCL18.png)

### 腾讯 TCCL

腾讯提供了计算加速套件 TACO Kit（TencentCloud Accelerated Computing Optimization Kit），其中 TACO Train 基于腾讯内部的 AI 业务场景，提供自底向上的网络通信、分布式策略及训练框架等多层级的优化，是一套全生态的训练加速方案，其中 TCCL 为 AI 大模型训练提供更高效的网络通信性能。

![腾讯计算加速套件 TACO Kit](images/02XCCL19.png)

TCCL（Tencent Collective Communication Library）是针对腾讯云星脉网络架构定制的高性能加速通信库。主要功能是依托星脉网络硬件架构，为 AI 大模型训练提供更高效的网络通信性能，同时具备网络故障快速感知与自愈的智能运维能力。TCCL 基于开源的 NCCL 代码做了扩展优化，完全兼容 NCCL 的功能与使用方法。TCCL 目前支持主要特性包括：

+ 双网口动态聚合优化，发挥 bonding 设备的性能极限。

+ 全局 Hash 路由（Global Hash Routing），负载均衡，避免拥塞。

+ 拓扑亲和性流量调度，最小化流量绕行。

+ 为 AI 大模型训练提供更高效的网络通信性能，同时具备网络故障快速感知与自愈的智能运维能力。

![腾讯云星脉网络架构](images/02XCCL20.png)

腾讯自研星脉高性能计算网络支持单集群 10 万卡组网，规模翻倍网络通信效率提升 60%，让大模型训练效率提升 20%。集合通信库 TCCL2.0 采用 NVLINK+NET 异构并行通信，相当于为 GPU 新建了一条网络通道，以实现数据的并行传输。通信性能提升 30%，让大模型的训练效率再提升 10%。TCCL 主要特性包括双网口动态聚合优化，端网协同自研协议栈，发挥 GPU 性能极限。全局哈希路由（Global Hash Routing），实现负载均衡从而避免拥塞。同时支持拓扑亲和组网，流量调度监控，最小化流量绕行，自研交换机和可编程 RDMA 拥塞控制算法。

图 6（a）中蓝色线的性能上限表示，在 1 Gbit/s 通信量下 AllReduce 的集合通信带宽的理论上限（单机 8 个网卡带宽之和，即 200 Gbit/s）。在相同条件下，TCCL 几乎达到该理论极限，较 NCCL 提升了 22%。对于 64 MB 及以上的通信量，采用异构通信优化的 TCCL 始终优于 NCCL，性能提升幅度为 9%～25%。然而，当通信量小于 64 MB 时，TCCL 与 NCCL 性能相近。这是因为此时性能受限于通信网络时延，所有的数据都会优先通过 NVLink 网络传输（NVLink 的传输时延为 200 ns，远小于 RoCE 的传输时延 2 μs）。这意味着 TCCL 方案效果和 NCCL 方案一致，因此两者最终的 AllReduce Busbw 性能也一致。异构并行策略优化不仅对 AllRe‐duce 场景有效，还能提升其他集合通信操作（如 AlltoAll）的性能。如图 6（b）所示，在 1 GB 通信量下采用异构并行优化的 AlltoAll 性能提升了 20%。

为进一步验证该优化的有效性，在 64 台 H800 服务器上开展对比实验，分别使用 TCCL 与 NCCL 对类 GPT 模型进行训练，并对两者的耗时情况进行对比分析。如图 6（c）所示，采用异构通信优化的 TCCL 在每轮训练迭代中平均节省约 2.5% 的时间。此外，如图 6（d）所示，运行时对 TP AllReduce 的带宽监测显示，AllGather 和 ReduceScatter 操作分别实现了 8% 和 11% 的性能提升。这些结果充分证明了异构通信优化在不同类型集合通信操作中的广泛有效性。

![TCCL 异构并行通信优化的性能评估](images/02XCCL21.png)

### 百度 BCCL

百度百舸 AI 异构计算平台是面向大模型的高性能云原生 AI 计算平台，为模型算法专家和运维专家提供全面的集群运维支持和任务全生命周期管理，在网络方面，百舸支持了万卡级别的 RDMA 网络，配合拓扑感知调度和高性能通信库 BCCL 可以有效降低网络延迟，提升带宽利用率。其中 BCCL（Baidu Collective Communication Library） 是百度智能云推出的一款面向大模型训练场景优化的集合通信库，基于开源的 NCCL 进行了功能扩展和能力增强。

BCCL 支持集合通信带宽实时统计功能，为故障诊断排除、训练性能调优等提供数据支撑。支持集合通信 hang 时故障诊断能力，快速进行任务的异常检测。网络故障容错能力增强，针对于偶发性异常故障场景（如单端口的偶发 updown），增加相应重试重传超次机制，提升训练任务的健壮性。

![百度百舸 AI 异构计算平台](images/02XCCL22.png)

BCCL 针对百度智能云提供的主流的 GPU 芯片进行了深度优化。以双机 H800 测试环境为例，BCCL 相比 NCCL 带宽利用率可提升 10%。借助 BCCL 在运维能力和稳定性进行的优化，使得百度百舸平台的有效训练时长达到 98%，带宽的有效利用率可以达到 95%。

![All_reduce 算法百度 BCCL 与 NCCL 对比](images/02XCCL23.png)

![All_gather 算法百度 BCCL 与 NCCL 对比](images/02XCCL24.png)

### 总结与思考

不同 XCCL 通信库的对比如下表所示，比较了不同通信库的优缺点以及核心设计目标，其中英伟达的 NCCL 处于行业标杆的位置，Intel、AMD 和华为分别基于自己的硬件设计了自己的通信库，但是 AMD 的 ACCL 和华为的 HCCL 无法支持异构通信。腾讯、阿里等互联网大厂则是基于 NCCL 开发了属于自己的通信库。

| 通信库 | 厂商      | 是否基于 NCCL | 是否开源 | 是否支持异构通信 | 拓扑感知强化 | 流量监控强化 | 集群容错 | 核心设计目标                                 |
| ------ | --------- | ------------- | -------- | ---------------- | ------------ | ------------ | -------- | -------------------------------------------- |
| NCCL   | NVIDIA    | 是            | 是       | 否               | 是           | 是           | 是       | 针对 NVIDIA GPU 调优，集合通信标杆           |
| RCCL   | AMD       | 否            | 是       | 否               | 是           | 是           | 是       | 为 AMD 的 GPU 硬件进行通信加速               |
| oneCCL | Intel     | 否            | 是       | 是               | 是           | 是           | 是       | 为 Intel 的异构芯片进行加速                  |
| Gloo   | Mate      | 否            | 是       | 是               | 是           | 是           | 是       | 为 CPU-GPU 之间通信进行加速                  |
| MSCCL  | Microsoft | 是            | 是       | 是               | 是           | 是           | 是       | 专为自己的云平台提供异构加速，自定义通信算法 |
| ACCL   | 阿里      | 是            | 否       | 是               | 是           | 是           | 是       | 面向阿里云灵骏架构设计优化性能               |
| TCCL   | 腾讯      | 是            | 否       | 是               | 是           | 是           | 是       | 为腾讯星脉网络定制通信库极致优化性能         |
| BCCL   | 百度      | 是            | 否       | 是               | 是           | 是           | 是       | 异构通信故障诊断容错性能优化                 |
| HCCL   | 华为      | 否            | 是       | 否               | 是           | 是           | 是       | 基于昇腾硬件 NPU 之间通信进行加速            |

### 内容参考

Weingram A, Li Y, Qi H et al. xCCL: A survey of industry-led collective communication libraries for deep learning. JOURNAL OF COMPUTER SCIENCE AND TECHNOLOGY 38(1): 166−195 Jan. 2023. DOI:  10.1007/s11390-023-2894-6. [https://jcst.ict.ac.cn/cn/article/doi/10.1007/s11390-023-2894-6](https://jcst.ict.ac.cn/cn/article/doi/10.1007/s11390-023-2894-6)

NCCL [https://github.com/NVIDIA/nccl,](https://github.com/NVIDIA/nccl,) [https://developer.nvidia.com/nccl](https://developer.nvidia.com/nccl)

RCCL [https://github.com/rocm/rccl,](https://github.com/rocm/rccl,) [https://rocm.docs.amd.com/projects/rccl/en/latest/](https://rocm.docs.amd.com/projects/rccl/en/latest/)

oneCCL [https://github.com/intel/torch-ccl,](https://github.com/intel/torch-ccl,)  [https://oneapi-src.github.io/oneCCL/introduction/sample.html](https://oneapi-src.github.io/oneCCL/introduction/sample.html)

Gloo [https://github.com/pytorch/gloo,](https://github.com/pytorch/gloo,)

MSCCL [https://github.com/microsoft/msccl,](https://github.com/microsoft/msccl,) [https://arxiv.org/pdf/2201.11840v1](https://arxiv.org/pdf/2201.11840v1)

ACCL [https://help.aliyun.com/zh/pai/user-guide/accl-alibaba-high-performance-collective-communication-library](https://help.aliyun.com/zh/pai/user-guide/accl-alibaba-high-performance-collective-communication-library), EFLOPS: Algorithm and System Co-design for a High Performance Distributed Training Platform (2021)

TCCL [https://cloud.tencent.com/document/product/1646/93319](https://cloud.tencent.com/document/product/1646/93319), [https://mp.weixin.qq.com/s/w5lG3maG1_2RFQKIF8yhYQ](https://mp.weixin.qq.com/s/w5lG3maG1_2RFQKIF8yhYQ)
李宝嘉, 何春志, 夏寅贲, 等. 星脉网络：面向 GPU 集群集合通信与集中式路由的协同优化 [J]. 中兴通讯技术, 2025, 31(2): 3-13.DOI: 10.12142/ZTETJ.202502002

BCCL [https://mp.weixin.qq.com/s/SJ7SCA2T0ILqZ4Ln5Zvg-Q](https://mp.weixin.qq.com/s/SJ7SCA2T0ILqZ4Ln5Zvg-Q)

HCCL [https://gitee.com/ascend/cann-hccl](https://gitee.com/ascend/cann-hccl), [https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha002/hccl/hcclug/hcclug_000001.html](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha002/hccl/hcclug/hcclug_000001.html)

智算场景下集合通信库的挑战与发展趋势([https://www.telecomsci.com/zh/article/doi/10.11959/j.issn.1000-0801.2025048/](https://www.telecomsci.com/zh/article/doi/10.11959/j.issn.1000-0801.2025048/))

### 本节视频

<iframe src="https://player.bilibili.com/player.html?isOutside=true&aid=1756291116&bvid=BV1o4421U7mo&cid=1652341860&p=1" width="100%" height="500" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>

<iframe src="https://player.bilibili.com/player.html?isOutside=true&aid=1506297164&bvid=BV1bS421X7uN&cid=1654063780&p=1" width="100%" height="500" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>
