---
title: "第10章 集合通信 XCCL"
---

## 集合通信原语与通信库

本章把 AllReduce、AllGather、ReduceScatter 和 All-to-All 等原语放回分布式计算的数据依赖中，说明集合通信算法如何使用拓扑，通信库如何组织执行。

## 通信优化与性能分析

接着比较训练、推理与 MoE 的通信模式，讨论负载均衡、计算与通信重叠以及融合优化，最后从消息规模、带宽和等待时间分析实际收益。

从 [10.1 分布式计算与通信](01-CollectiveModel/section.qmd) 开始阅读。
