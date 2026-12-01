<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.7 多维并行与自动并行

**大纲范围**　DP/TP/PP/SP/CP/EP 组合；DeviceMesh、DTensor、Parallel Folding；Sharding、Resharding、自动分片、Cost Model、并行策略搜索；计算、显存、通信约束与超节点拓扑映射

本节待撰写。

## 研究入口

- **官方资料** [PyTorch DTensor](<https://docs.pytorch.org/docs/stable/distributed.tensor.html>) — 对照 DeviceMesh 和 Placement，记录重分布触发的通信。

## 关联章节

- [12.2 数据并行与参数分片](../02-DataParallel/reference.md)
- [12.3 张量并行与序列并行](../03-TensorSeqParallel/reference.md)
- [12.4 流水线并行](../04-PipelineParallel/reference.md)
- [12.5 上下文并行](../05-ContextParallel/reference.md)
- [12.6 专家并行](../06-ExpertParallel/reference.md)
