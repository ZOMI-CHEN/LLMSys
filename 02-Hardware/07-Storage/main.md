---
title: "第07章 AI 存储系统"
aliases: ["/02-Hardware/07-Storage/10-StoragePerformance/section.html"]
---

一张 80B 参数的 BF16 查找表占 160 GB，每生成一个 Token 却可能只需要其中四行。把整张表加载到设备上，首先要考虑容量和持续带宽。把表留在主机内存中按需读取，又要判断这四行能否在计算开始前到达。**数据有多大、一次读写多少、何时必须到达**，共同决定 AI 系统怎样组合存储硬件。

## AI 存储硬件架构

**[7.1 存储介质与分层架构](01-StorageModel/section.qmd)**　从 SRAM、DRAM 与 NAND 的差异出发，对照训练、云端推理和边缘设备的工作集，估算各层容量与搬移时间。

**[7.2 新型 AI 存储架构](02-EmergingMemory/section.qmd)**　比较 HBM4/4E 与定制底座、3D DRAM 和 3D SRAM 的垂直集成，再看 HBM 与高带宽闪存 HBF 如何分担不同的读写负载。

**[7.3 分布式存储与 AI I/O](03-DistributedIO/section.qmd)**　从本地 NVMe 和 CXL 内存池扩展到存储集群，沿 GPU、网卡与存储节点之间的数据路径找出共享带宽瓶颈。

## AI 数据存储架构

**[7.4 训练数据与训练状态存储](04-TrainingStorage/section.qmd)**　跟踪输入分片、激活值、梯度、优化器状态与 Rollout 轨迹，区分每步读取、运行峰值和故障恢复所需的快照。

**[7.5 模型权重与专家存储](05-ExpertStorage/section.qmd)**　把整模型加载、热点专家驻留与 N-gram 查表放在一起，比较分片、量化、缓存与预取的代价。

**[7.6 KV Cache 与推理状态存储](06-KVStorage/section.qmd)**　计算历史 KV、递归状态和生成过程中的潜变量占用，判断共享前缀、跨节点搬移和重算各在什么条件下更快。

**[7.7 Agent 与知识存储](07-AgentState/section.qmd)**　从一次中断的任务出发，区分可重建的知识索引、需要保留的记忆和多 Agent 共享的任务记录。
