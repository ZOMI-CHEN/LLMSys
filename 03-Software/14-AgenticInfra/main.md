---
aliases: ["/03-Software/14-DistributedServing/main.html"]
title: "第14章 Agentic Infra"
---

## 分布式推理与调度

当单个推理引擎扩展到多个设备或节点，系统需要决定请求在哪执行、哪些阶段拆开，以及状态如何跨节点传递。本章先讲分布式推理架构、计算解耦、异构调度和云端与个人设备的分工。

## Agent 执行与训练系统

随后把执行单位从模型请求扩展到 Agent 任务，讨论工具运行环境、任务的分布式执行，以及如何把环境交互、轨迹采样与 Agentic RL 的训练过程衔接起来。

从 [14.1 分布式推理架构](01-DistributedModel/section.qmd) 开始阅读。
