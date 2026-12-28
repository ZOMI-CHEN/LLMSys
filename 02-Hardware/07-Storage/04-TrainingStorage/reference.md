<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.4 训练数据

## 本轮整合计划与依据

**图文分工**　沿 600–602 步划分实际等待，实物端口置于折叠对照。Seed Figure 11 与 Table 5 区分跨主机最大值、平均值和 §5.2 的取数精度。视频抽帧为延伸示例。

**原课件对照**　ZOMI，[06Optimizer.pdf，第 16–26 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/06Optimizer.pdf#page=16)的 Shuffle 与 I/O 等待映射到第 601 步。[07Checkpoint.pdf，第 18–24 页](https://github.com/Infrasys-AI/AIInfra/blob/main/02StorComm/05StorforAI/07Checkpoint.pdf#page=18)的六种优化分别对照文件数、复制量、分块重叠、提交与重启。按 [PyTorch 序列化说明](https://docs.pytorch.org/docs/stable/notes/serialization)区分归档内部条目和独立文件。

以第 600 步的可恢复边界贯穿输入、评估与重启。Chen 等，[OSDI 2026 论文主页](https://www.usenix.org/conference/osdi26/presentation/chen-luofan)及[会议版 PDF](https://www.usenix.org/system/files/osdi26-chen-luofan.pdf)，2026 年 7 月。Figure 1（p.350）用于伴随评估，Figures 10、11（p.358）配合 Table 5 和 §5.3–5.4 讲确定性加载与变换，Figure 8（p.356）配合 §4.4 讲 2,048 卡恢复。四图分别从会议 PDF 裁取，原图版权归原权利人，按 [USENIX 复用说明](https://www.usenix.org/production-faq)，出版前向作者核实图件复用许可。

---

**大纲范围**　训练数据集、分片加载与预取；训练中的权重、激活值、梯度、优化器状态和 Offloading；RL Rollout 轨迹；周期性 Checkpoint、异步保存与分布式恢复。计划占全章 20%。

**贯穿模型写作切入点**　跟踪同一批样本从数据集到参数更新、再到故障后继续训练的整个过程。为两种参考模型各做一张时间线，分别标出每步输入量、同一时刻的驻留峰值和一次可恢复快照的字节数。用这三个量决定预取深度、卸载位置和检查点周期。

# **7.4 训练数据**

## **一、整体评价：8/10**

我完整阅读了你提供的 `reference.md`。这一稿的技术选题比较准确，也已经跳出了传统存储设备、文件系统、数据库的介绍方式。

不过，目前存在一个比较明显的问题：**更像是从训练软件的角度介绍数据管理，而不是从 AI 存储系统的角度研究训练负载对存储架构的影响。**

建议重点调整五个地方：

- 强化大规模 AI 训练集群的真实存储架构，而不仅仅介绍 DataLoader。
- 强化文本、图像、视频、Diffusion、世界模型等不同训练负载对存储系统的差异化要求。
- 保留训练状态与 Offloading，但压缩训练算法和框架实现细节。
- 强化分布式 Checkpoint 的系统架构、异步写入、故障恢复与分层持久化。
- 补充 RL 后训练产生的新型动态数据负载，但不要展开 RL 算法。

本节最核心的技术主线应该是：

**训练数据如何进入计算集群，训练状态如何跨存储层流动，以及训练任务如何在大规模集群故障后恢复。**

## **二、重新梳理本节的技术主线**

建议在开篇放置一张贯穿整篇文章的系统架构图，而不是直接介绍数据集格式或者 DataLoader。

训练数据读取

训练状态持久化

RL 动态数据流

建议的全节主线示意图。具体部署中的数据可能绕过部分存储层，并不要求逐层经过。

整篇文章围绕三种性质完全不同的数据流展开：

| 数据类型       | 主要访问特点         | 核心约束          |
| ---------- | -------------- | ------------- |
| 训练数据       | 持续读取、随机采样      | 吞吐、IOPS、预取效率  |
| 运行状态       | 高频更新、跨层搬运      | 容量、带宽、驻留时间    |
| Checkpoint | 周期性突发写入、故障恢复读取 | 一致性、写入带宽、恢复时间 |
| RL 轨迹      | 动态生成与消费        | 数据新鲜度、缓冲容量    |

这才是 AI 训练存储区别于传统存储负载的核心。

## **三、推荐的章节目录**

建议保留现有标题 **7.4 训练数据与训练状态存储**，但重新组织为四个二级小节，避免三级标题过于零碎。

## **7.4 训练数据**

**1. AI 训练数据的存储架构**

1.1 多模态训练数据与存储负载

1.2 数据分片、缓存与分布式加载

**2. 训练状态与分层存储**

2.1 模型训练状态的容量与生命周期

2.2 HBM、DRAM 与 SSD 协同 Offloading

**3. RL 后训练的动态数据存储**

3.1 Rollout 轨迹的数据组织与生命周期

3.2 数据缓冲与策略版本一致性

**4. 分布式 Checkpoint 与训练恢复**

4.1 分布式快照与分层持久化

4.2 异步保存、重新分片与故障恢复

4.3 Checkpoint 周期与存储性能

建议正文篇幅分配：

AI 训练数据的存储架构

30%

训练状态与分层存储

25%

RL 后训练的动态数据存储

10%

分布式 Checkpoint 与训练恢复

35%

Checkpoint 应该是本节的重点，而不是 PyTorch 数据加载教程。

## **四、各小节的具体写作建议**

### **1. AI 训练数据的存储架构**

#### **1.1 多模态训练数据与存储负载**

你原稿已经考虑了文本、图像和视频，但我建议进一步从数据表示与访问特征出发，覆盖全书涉及的 AI 模型类型。

[What Is Pre-Training? From Raw Data to Model Weights](https://images.openai.com/static-rsc-4/426PjCsdj-MlBfCG9TQ-c7lw5BNmDaB9qfwJnETMm4fYaDsM3iXDN6Q3ZiTDkdhJBrEulggx8OjA6aVeakpKX1ZnUnhisznS0yWQFpgZG3kF1wfZwWlnY7z9iUmqhsrwPvBqvWjwbY020wjPye-DzFdJ5GQqmXHt8gCKheSREiE?purpose=inline)

**LLM 文本训练**

预分词 Token ID、二进制分片、样本索引、Sequence Packing。重点是顺序读取、样本组织和并行消费。

[Generative AI](https://images.openai.com/static-rsc-4/IOZkOWALLBAec5InVagkKx556Tmo1tdt92Xt_MellWJZ63xqWo0e6OcbdgUqOzvV-S8Z_PCcRdsMYa8t8cbbjzqkOzOAkLgQ1LVt3b2qEfy-3k1ilZw4o2-o3A3YjCeIqaV0vm4STRAIV1LL9gH_DS7xsLbwhU735CIefGMy-SQ?purpose=inline)

**多模态与 Diffusion**

原始压缩图像、解码后的像素张量、离线 VAE Latent。重点是不同存储表示引起的容量与计算开销变化。

[阿里云视频生成大模型万相2.1（Wan）重磅开源（文生视频&图生视频）\_wan2.1-CSDN博客](https://images.openai.com/static-rsc-4/7-F9UkKOiofKMxZNPpGfkGusiZP-eqDYHNeBV1v7FAOsDqBE5ZgCC4gWZlsT-638QOQBKU_D881ZANLmyCB98EHFIpkCUBXYKpqCEAvD0DjQWGm0mXmxEkQVwghzvg3oEzxKtHezRwOZmTAY0jC0qioIXVkXJrYTPjaFQG3tL3o?purpose=inline)

**视频生成与世界模型**

视频片段、连续帧、时空 Latent，以及状态、动作序列。重点是时间维度、可变长度样本与时序数据读取。

[Audio Deep Learning Made Simple - Automatic Speech Recognition (ASR), How it Works | Ketan Doshi Blog](https://images.openai.com/static-rsc-4/GO1vxWo99Brb9a_f6Ukxj5Ocbx5JP1DMp5s9oZriFTLaZlBPSiV8YdF0au3JzWkGoJ0x3K8_8nwTefHfcFq80DtvuMuH2zIwKay9ZZMaOXehiUmO4LM8sFQa9BO5nEu11t-OvO4TiRUwhZya-lgRiQsFtTkL3b2rrwv87a4lDjY?purpose=inline)

**语音与音频模型**

压缩音频、PCM Waveform、Mel 特征、Audio Token。重点是采样率、序列长度和在线特征提取。

这里需要强调：**不能简单地认为模型参数量越大，训练数据的读取带宽就越大。**

例如，原稿中的算例：

\\[ 10^6 \times 4\ \text{Bytes}=4\ \text{MB/s} \\]

对于已经预分词的文本训练数据，即使集群每秒消费 100 万个 Token，有效载荷也只有 4 MB/s。

但对于每批次需要加载视频、图像、音频，并进行解码、变换和特征提取的训练任务，数据 I/O 压力可能完全不同。

建议增加一个多模态数据表示的定量算例，从压缩文件、解码张量到 Latent 逐级计算字节数，区分：

- 存储介质实际读取的数据量；
- DRAM 中解码后的数据量；
- GPU 实际消费的数据量；
- 在线编码和离线编码的计算成本。

不需要展开 VAE、DiT 等模型原理，这些已经在第一章介绍过。

#### **1.2 数据分片、缓存与分布式加载**

这一部分建议从真实 AI 集群架构出发，再讲数据组织与预取。

**推荐引入以下三个第三方案例。**

[Network Fabrics — NVIDIA DGX SuperPOD: Next Generation Scalable Infrastructure for AI Leadership Reference Architecture Featuring NVDIA DGX GB200](https://images.openai.com/static-rsc-4/3jUYadgYJ0OE2gbKfigE_fxbm_lCZk4L1F1OKh7vkqvedzEuE7Hk2LPwwHyNjU3Bl7Mre8N7YY-YI3F2aan5cRTHxfkll8JVlixZGJI1gTYpKdWREBVMkFWJ66ZKfo7MmZdNsRlS3JFUFpsxPzpavomFUS4aCepnBYUKBl_gPgk?purpose=inline)

**NVIDIA DGX SuperPOD Storage Architecture**

展示计算集群、本地 NVMe、并行存储和存储网络之间的关系。官方架构文档也明确区分了不同 AI 训练负载的存储性能需求。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

docs.nvidia.com+1



[官方架构文档](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/storage-architecture.html?utm_source=chatgpt.com)

[Tectonic-Shift: A Composite Storage Fabric for Large-Scale ML Training | Stanford MAST Lab](https://images.openai.com/static-rsc-4/e2W7mC8wb09nbjX0o_WFg8qcG3XOuDfAQ6NPgn9vgIsAHFhw23eUVyS0k-TLU5zHGVsgRrNpT6QZdo4T2RNuiI7RiaPrXEhnjk7HVUwALxiGmdsCxuJpzVpYrHjsxuhCe0TWeLDP6MXWAF6Id3luo7WbFU9YbSUZ6xoeEJAZ8z8?purpose=inline)

**Meta Tectonic-Shift**

特别推荐。它是 Meta 面向生产级大规模机器学习训练的存储架构，能够说明为什么 AI 训练需要 HDD 大容量存储与 Flash 高 I/O 性能协同，而不是简单地全面替换存储介质。

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

usenix.org+1



[ATC 2023 原始论文](https://www.usenix.org/conference/atc23/presentation/zhao?utm_source=chatgpt.com)

[🧠 Main Concepts - Streaming](https://images.openai.com/static-rsc-4/Y4wpB7_SphpnMhzwJWr5FjeXYBC3QE4BI4Svfmgm92LGyBHSJ_IzWCZEZs2PYGoLYBKxs9IKK0-dD6WC9iFa_USQgwUL56ARmBpXCIUB2Bep0nd4HW6-Ok-1YlJi5kiCV8LVwuoMADxSSo8nCNXKvffNv4Z1DxyxZMPkS9AcoFs?purpose=inline)

**MosaicML StreamingDataset**

从远端对象存储、数据分片下载、本地缓存、CPU Worker 到 GPU 消费，展示完整的数据加载路径。

[image](https://www.google.com/s2/favicons?domain=https://docs.mosaicml.com\&sz=32)

Streaming



[官方技术文档](https://docs.mosaicml.com/projects/streaming/en/stable/getting_started/main_concepts.html?utm_source=chatgpt.com)

通过上述真实架构图，再引出：

- 为什么需要把大量小文件组织成较大的 Shard；
- 为什么全局随机采样会影响存储访问局部性；
- 为什么需要节点级数据缓存；
- 为什么预取能够隐藏部分 I/O 延迟；
- 为什么增加 Worker 和预取深度并不总能提高训练吞吐。

PyTorch DataLoader、Pinned Memory、NVIDIA DALI 等作为具体实现案例即可，不需要逐个介绍 API。

### **2. 训练状态与分层存储**

这一小节值得保留，但是要明确与后续训练并行、显存优化章节的边界。

#### **2.1 模型训练状态的容量与生命周期**

建议沿用全书的两种统一参考模型：

- LLMSys-50B Dense
- LLMSys-500B-A40 MoE

按照原稿的 AdamW 教学配置：

### **每参数运行状态容量**

2 B

2 B

4 B

4 B

4 B

BF16 权重

BF16 梯度

FP32 主权重

一阶矩

二阶矩

50B Dense

# **800 GB**

全局模型运行状态

500B-A40 MoE

# **8 TB**

全局模型运行状态

这里有三个必须纠正或者澄清的技术点。

**第一，MoE 不能按照 40B 激活参数计算全部训练状态。**

40B 激活参数主要影响单 Token 的计算量。完整权重和优化器状态通常仍然需要按照全部需要训练的参数计算。

**第二，FP8 训练不代表所有训练状态都以 FP8 存储。**

需要与 5.2 Numeric Formats 保持一致，分别说明计算精度、权重存储精度、梯度精度和优化器精度。

这里的 16 Bytes/Parameter 是教学配置，不是所有 FP8 或混合精度训练框架的固定值。

**第三，运行状态容量与持久化快照容量不同。**

假设在优化器更新完成后保存，不保存梯度，但保留 BF16 权重、FP32 主权重和一、二阶矩，那么快照容量为 14 Bytes/Parameter：

模型运行状态

持久化快照

0 TB3 TB6 TB9 TB50B Dense500B-A40 MoE

这还没有计入激活、临时计算缓冲、通信缓冲以及其他辅助状态。实际框架也可能省去可重建的权重副本。

对于全书的 N-gram Embedding 查找表，应根据其是否参与训练、是否已经计入总参数量以及采用的优化器，独立核算，避免重复计算。

#### **2.2 HBM、DRAM 与 SSD 协同 Offloading**

[从啥也不会到DeepSpeed————一篇大模型分布式训练的学习过程总结 - Ilyee Blog](https://images.openai.com/static-rsc-4/db4eBL6HRU4hg6bjBxne385NuWTeIXxP0c786ShA54jv7L8JvcQw8zSKqvVKvm7ckxA5lz2EEpI5xgSRxDOpkSe01Rm4KXMuedvQt-vWFI_7r0ZagEdq5rQ2eP1qV1KHLOp8lzDoPBsmDkZ-jQKttDqjMDjeIgpHMSX2d5VTQ34?purpose=inline)

[ilyee.github.io](https://ilyee.github.io/2024/03/06/distributed-training/?utm_source=chatgpt.com)

推荐重点引用 [ZeRO-Infinity 原始论文](https://arxiv.org/abs/2104.07857?utm_source=chatgpt.com) 的 **Figure 4**，这张图直接展示了模型参数、梯度、优化器状态在 GPU、CPU、NVMe 之间的分片与搬运过程。

[image](https://www.google.com/s2/favicons?domain=https://minjiazhang.github.io\&sz=32)

minjiazhang.github.io



正文重点回答四个问题：

1. 哪些训练状态需要持续驻留在 HBM？
2. 哪些状态可以卸载到 DRAM 或 SSD？
3. 每次计算之前需要调入多少数据？
4. 存储带宽能否满足计算窗口的要求？

需要建立最基本的带宽约束：

\\[ T\_{\mathrm{IO}}=\frac{D\_{\mathrm{offload}}}{B\_{\mathrm{effective}}} \\]

只有当数据调入能够被计算窗口覆盖时，Offloading 才不会直接增加这一阶段的执行时间。

这里不需要详细展开 ZeRO-1、ZeRO-2、ZeRO-3 的并行原理，也不需要详细介绍 Activation Checkpointing 算法。重点是**训练状态在不同存储层的放置、移动及带宽约束**。

需要指出的是，持久化存储 Offloading 并不一定是高性能大规模训练的默认选择；SSD 虽然可以解决容量问题，但也可能引入严重的带宽瓶颈。

### **3. RL 后训练的动态数据存储**

这一部分是原稿中比较有价值的内容，建议保留，但是不用占太多篇幅。

传统预训练的数据集通常在训练之前就已经准备完成，而 RL 后训练的数据可以在训练期间持续生成。

RL 训练的数据不再仅来自静态数据集，而是在生成、评价与优化过程中不断产生和消费。

建议引用 HybridFlow 论文的 RLHF Dataflow 架构图。

[\[Infra\] 高性能强化学习训练框架 - verl（HybridFlow）调研-CSDN博客](https://images.openai.com/static-rsc-4/s1j7_6Wk5KtvSPng_JSJiOvHQyMlkVxFHXj9p4A9zueypXe8LQSyYpfv6hm-xWuR8Ab1_jj4GCU0WZTFBKOJJ2Rd2QSSjajSLIK26LmGU0Y9of78YwWIMLh2ItI-U-YIJ1VpVD_H49nZ_dLwM-AmL6kZzLzs4pUxWMFY_GB3DiI?purpose=inline)

[blog.csdn.net](https://blog.csdn.net/Asaba_ML/article/details/151867630?utm_source=chatgpt.com)

- [HybridFlow 原始论文](https://arxiv.org/abs/2409.19256?utm_source=chatgpt.com)
- [verl DataProto 源码](https://github.com/verl-project/verl/blob/main/verl/protocol.py?utm_source=chatgpt.com)

HybridFlow 本身采用数据流方式组织 RLHF 的不同计算阶段，适合进一步分析这些阶段之间的数据依赖与存储需求。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



建议集中讲清楚：

- Rollout 阶段产生了哪些数据；
- 哪些是临时 KV Cache，哪些是真正需要保留的训练轨迹；
- 轨迹数据需要存储多长时间；
- 生产速度高于消费速度时，缓冲区如何增长；
- 不同策略版本产生的数据是否能够混合消费。

对于 VLA、世界模型和 Agentic RL，可以补充图片、视频、状态、动作和环境反馈等轨迹表示。

不需要展开 PPO、GRPO、Replay Buffer 算法细节，也不需要展开 Rollout 推理调度。

### **4. 分布式 Checkpoint 与训练恢复**

这是我认为原稿中最应该强化的部分。

大模型系统的 Checkpoint 已经不只是把模型权重保存成一个文件，而是一个涉及多节点、多存储层和分布式一致性的系统工程问题。

#### **4.1 分布式快照与分层持久化**

建议增加真实的大模型 Checkpoint 系统案例：

[ByteCheckpoint助力大模型高效训练，I/O性能提升高达529倍 - AI资讯 - 冷月清谈](https://images.openai.com/static-rsc-4/vAiwK9OKcrHdnXadcMglk9SWHCWJjACHcGYaGd1BnUFUURbpMR2VrYmrQsySq4FDtTyK2-wqMQ6kVtU4BP_DnioP-a_RNzC0mwyNCmNFKDJePPE9MNVuoSTbpUNAryn2MbZCKoa-N4UMh-AwfGUg9dQsGXQMs_7uWj2hpOV0EZA?purpose=inline)

**ByteCheckpoint — 字节跳动，NSDI 2025**

建议作为本小节的核心案例，重点引用论文 Figure 4，讲解与训练框架解耦的快照表示、保存与恢复计划、I/O 执行引擎及跨并行配置重新分片。

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

usenix.org+1



[原始论文](https://www.usenix.org/conference/nsdi25/presentation/wan-borui?utm_source=chatgpt.com)

[Researchers Receive Best Paper Award for New Checkpointing Approach for Large Language Models | Argonne National Laboratory](https://images.openai.com/static-rsc-4/BNfoMzvCTBnyarQsxUaqkxNa1yyjScXvsv3ivtBHChd5squ2fQzeZywS3U61A9G3z3eC6i5RpHZ5NxHbABIl4FvRdtnDZgqq8MJAvMqlFPfJBib673GnMHtphmg90Hey1SdWPsvHY7OARcZAaZRy9uzlMZPWvi0eiYmsS8BzdxM?purpose=inline)

**DataStates-LLM**

利用训练张量在特定计算阶段不会发生修改的时间窗口，实现多级异步保存，适合讲解计算与存储 I/O 重叠的原理。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



[原始论文](https://arxiv.org/abs/2406.10707?utm_source=chatgpt.com)

[Elastic training and optimized checkpointing improve ML Goodput | Google Cloud Blog](https://images.openai.com/static-rsc-4/hb29QcLgKYBou2WD1NsMfmNj71Xkx5w-8-9n6dh75-C2C2PEi-QWN06WvTITeO9v5nA1r8eQt5NQiZXL2WH0M7snHzVc9OuSdev1fQOkfFheBxf08xDeCHULDLA-3EVaX1IEvgah5K3WsHSl7tjmyhPzh6GGHglBAW7Hf6dEFqc?purpose=inline)

**CheckFreq — FAST 2021**

用于解释两阶段保存、计算与 I/O 流水化，以及 Checkpoint 频率与重复训练成本之间的关系。

[image](https://www.google.com/s2/favicons?domain=https://www.usenix.org\&sz=32)

usenix.org



[原始论文](https://www.usenix.org/conference/fast21/presentation/mohan?utm_source=chatgpt.com)

还可以补充一个较新的研究：[TierCheck（2026）](https://arxiv.org/abs/2605.17821?utm_source=chatgpt.com)，其核心是针对不同故障范围，将轻量增量快照保存在本地或对端内存，将基准快照异步迁移至远端持久化存储。目前适合作为研究趋势，而非已经普遍部署的工业方案。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



这里需要阐述不同存储层所能覆盖的故障范围：

GPU HBM / Host DRAM

快速暂存，不能独立保证节点故障恢复

本地 NVMe SSD

快速本地恢复，可能无法覆盖整节点损坏

对端节点副本

覆盖部分单节点故障，依赖故障域隔离

远端持久化存储

跨节点恢复，持久化程度取决于实际保护策略

示意不同存储层及副本策略的故障保护范围，并非定量可靠性排名。

#### **4.2 异步保存、重新分片与故障恢复**

这一部分强烈建议增加时间线原理图。

异步保存可以显著缩短显式训练暂停时间，但并不消除实际存储 I/O，也可能增加主机内存占用与带宽竞争。

特别需要区分：

- 训练状态是否已经生成逻辑一致的快照；
- GPU 数据是否搬运到主机暂存区；
- 写入请求是否真正完成；
- 当前 Checkpoint 是否可以用于可靠恢复。

PyTorch 的官方 DCP 文档也明确区分了后台异步写盘与 GPU 到 CPU 的 staging 阶段；后者同样可能成为训练暂停的瓶颈。

[image](https://www.google.com/s2/favicons?domain=https://docs.pytorch.org\&sz=32)

PyTorch Tutorials 2.16.0+cu132 documentation



此外，建议增加一张 **保存时与恢复时并行配置发生变化** 的示意图，例如从 8 Rank 保存、恢复到 4 Rank，说明为什么不能简单地让每个 Rank 只读取原来的文件。

ByteCheckpoint 的重新分片机制非常适合支撑这一内容。

#### **4.3 Checkpoint 周期与存储性能**

这一部分要与集群总体训练效率相关联，而不是只计算 SSD 的读写性能。

例如对于 500B-A40 MoE，假设一次完整 Checkpoint 为 7 TB，每隔 10 分钟保存一次，则最低长期平均写带宽为：

\\[ B\_{\mathrm{avg}}=\frac{7{,}000}{600} \approx 11.67\ \mathrm{GB/s} \\]

如果希望在 30 秒内完成持久化：

\\[ B\_{\mathrm{burst}}=\frac{7{,}000}{30} \approx 233.33\ \mathrm{GB/s} \\]

两者存在约 20 倍的差距。

这就是为什么 AI 训练存储系统既要关注持续读吞吐，也要关注 Checkpoint 的突发写入性能，以及本地暂存缓冲。

还建议引入 [MLPerf Storage Checkpointing Benchmark](https://mlcommons.org/2025/08/storage-2-checkpointing/?utm_source=chatgpt.com) 作为实际存储系统评价依据。MLCommons 已经将 Checkpointing 作为独立的存储基准负载。

[image](https://www.google.com/s2/favicons?domain=https://mlcommons.org\&sz=32)

MLCommons



## **五、实验规划：只保留两个实验**

我不建议为 DataLoader、Offloading、RL Buffer、Checkpoint 分别设计实验，这样会使得文章过于冗长。

两个实验分别覆盖训练数据读取与训练状态保存的核心问题。

### **实验一：训练数据组织与 GPU 等待时间**

**放置位置：1.2 数据分片、缓存与分布式加载之后。**

实验对比：

- 大量独立小文件；
- Shard 分片存储；
- Shard + 本地缓存；
- Shard + 本地缓存 + 异步预取。

同时设置文本 Token 和图像/视频两种数据负载。

实验应该输出三种可视化：

预取深度与计算利用率

分析预取收益饱和点。

训练 Step 时间组成

定位主要时间开销。

训练数据加载流水线变化

上述三图均为建议的实验可视化形式，曲线和时间分配属于示意，并非实测结果。

实验最终要证明：**存储带宽、文件访问粒度、解码能力和预取机制必须匹配计算设备消费速度，单独增加磁盘带宽并不一定能够解决 GPU 空闲问题。**

### **实验二：Checkpoint 性能与训练集群有效利用率**

**放置位置：4.3 Checkpoint 周期与存储性能。**

以 LLMSys-50B 和 LLMSys-500B-A40 为参考模型，比较：

1. 同步远端 Checkpoint；
2. DRAM 暂存 + 异步 Checkpoint；
3. DRAM / NVMe 分层暂存 + 异步远端持久化。

实验变量包括：

- Checkpoint 容量；
- Checkpoint 周期；
- 存储写入带宽；
- 主机暂存容量；
- 集群平均无故障运行时间；
- 后台写入与训练 I/O 的资源竞争。

建议采用以下形式展示核心计算关系。

### **Checkpoint 存储带宽交互仿真**

采用每参数 14 Bytes 的完整快照教学配置。

LLMSys-50B Dense

LLMSys-500B-A40 MoE

聚合存储写入带宽

100 GB/s

Checkpoint 周期

10 min

集群平均无故障时间

4 h

单次快照容量

# **7.00 TB**

完整写入耗时

# **70.0 s**

最低长期平均写带宽

# **11.67 GB/s**

故障平均回退时间

# **5.0 min**

长期写入带宽满足需求

同步保存开销

故障回退开销

合计开销

这是简化的同步保存开销模型，假设故障随机发生，不包含故障恢复耗时、异步资源竞争及未完成快照等额外影响。正式实验需进一步补充这些因素。

正式的实验建议最终输出：

- Checkpoint 容量与保存时间曲线；
- Checkpoint 周期与有效训练时间曲线；
- 同步和异步保存时间线对比；
- 不同故障注入阶段对应的恢复时间与丢失训练进度。

最后一个尤其值得做，可以让实验从简单的带宽计算升级为真正的系统行为仿真。

## **六、与其他章节的技术边界**

为了避免第七章重新变得庞大，需要提前约束本节的内容。

| 章节                  | 技术边界                  |
| ------------------- | --------------------- |
| 7.1 存储介质与分层架构       | 存储介质、容量、延迟、带宽         |
| 7.2 新型 AI 存储架构      | HBF、3D RAM 等新型存储硬件    |
| 7.3 分布式存储与 AI I/O   | 存储网络、文件系统、数据通路        |
| **7.4 训练数据** | **训练负载、分层状态、持久化与恢复**  |
| 7.5 模型权重       | 推理阶段的模型与专家权重加载、放置     |
| 后续训练系统章节            | ZeRO、FSDP、训练并行算法及调度实现 |
| 后续 RL 系统章节          | Rollout 调度、推理加速与训练协同  |

本节不需要再重复 SSD 内部架构、NAND Flash、RAID、RDMA、GDS 等已经在前面展开的内容。

对于你提出的微观芯片图要求，我认为不必在本节强行增加。本节真正需要的是**真实训练节点、存储集群、训练数据路径和分布式快照架构图**，而不是 SSD 控制器内部结构图。

## **七、建议给 Codex 的修改指令**

可以直接将下面的要求交给 Codex，先完成 `reference.md` 与 PLAN 的修改，再进入正文撰写。

请重新规划 LLMSys 7.4《训练数据与训练状态存储》的 reference.md 和独立 PLAN，遵循全书统一的参考模型、技术边界和写作规范。

本节核心主线为：训练数据如何进入计算集群，训练状态如何在 HBM、DRAM、NVMe 和远端存储之间流动，以及训练任务如何在大规模集群故障后恢复。

将正文调整为四个二级小节：

1. AI 训练数据的存储架构
2. 训练状态与分层存储
3. RL 后训练的动态数据存储
4. 分布式 Checkpoint 与训练恢复

具体要求：

- 开篇增加一张 AI 训练集群存储技术主线图，串联训练数据读取、运行状态存储、RL 动态数据以及 Checkpoint 持久化。
- 补充文本、图像、视频、音频、Diffusion 和世界模型训练数据的访问特征，重点分析实际存储字节数、解码后容量及计算设备消费速率。
- 增强真实工业存储架构案例，引用 NVIDIA DGX SuperPOD、Meta Tectonic-Shift、MosaicML StreamingDataset 等官方或原始论文架构图。
- 保留 ZeRO-Infinity Figure 4，讲清楚权重、梯度、优化器状态在 HBM、DRAM 与 NVMe 之间的移动，不展开 ZeRO 并行算法。
- 统一使用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，分别计算运行状态容量、单卡分片容量、Checkpoint 容量及存储带宽需求。注意区分全部参数、激活参数和 N-gram Embedding，避免重复计算。
- 压缩 PyTorch DataLoader、Pinned Memory、Activation Checkpointing 等软件实现细节。
- 保留 HybridFlow 原始数据流图，集中讲解 RL 轨迹的存储、缓冲、消费及版本一致性，不展开 RL 算法。
- 重点强化 ByteCheckpoint、DataStates-LLM、CheckFreq、PyTorch Distributed Checkpoint，增加分布式快照、异步暂存、持久化完成、跨并行配置重新分片以及故障恢复原理。
- 增加 MLPerf Storage Checkpointing Benchmark 作为工程评价依据。
- 全节只设计两个可复现实验：训练数据组织与 GPU 等待时间；Checkpoint 性能与训练集群有效利用率。实验融入对应正文，不单独集中放在文章末尾。
- 实验必须输出曲线、时间线、数据路径或存储状态变化等可视化内容，不能仅输出数据表。
- 尽量引用第三方原始架构图，记录来源、图号、版本和使用许可；自行绘制的主线图采用白色或透明背景，避免大量装饰性图标。
- 先完成 reference.md 与 PLAN，核实论文、图源和公式，达到 PLAN/READY 后再进行正文写作。

## **八、最终建议**

我认为 7.4 最值得读者掌握的不是具体的数据加载框架或者 Checkpoint API，而是三个系统级问题：

1. **数据供给与计算消费之间的匹配。**
2. **训练状态容量与存储层次之间的匹配。**
3. **训练故障恢复成本与存储系统性能之间的匹配。**

围绕这三个问题展开，7.4 才能够真正体现大模型训练给存储系统带来的变化，与前面三节形成完整的知识体系。

本次建议基于你提供的大纲及检索到的论文、官方技术资料；具体图号、图片版本与转载许可仍应在 Codex 正式收集图片时逐一核实。文中的仿真示意也不应直接作为实验结果写入书籍。