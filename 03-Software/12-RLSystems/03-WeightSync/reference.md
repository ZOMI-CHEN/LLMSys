<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 12.3 训推同步与一致性

**大纲范围**　权重同步：Weight Sync、Parameter Broadcast、Resharding、增量权重更新、量化布局与精度转换、权重版本一致性；数值一致性：Training-Inference Mismatch、Logprob Mismatch、Batch Invariance、Kernel Alignment、Deterministic Execution；路由一致性：Router Replay、R3；概率分布校正、Zero-TIM

## 训练与生成之间的权重重分片

HybridFlow 的 3D-HybridEngine 利用训推分片的重合减少通信。沿 @fig-hybridflow-reshard 中 G0 到 G7 的编号观察，上半部先汇集权重再取生成分片，下半部重新安排生成组，保留本地已有的分片。比较两种布局时，按每张目的卡缺少的编号累计传输量。

![训练与生成布局之间的权重重分片，Sheng 等，HybridFlow 图 8 [[1]](#ref-1)](images/hybridflow-reshard.png){#fig-hybridflow-reshard}

## 关联章节

- [7.6 Checkpoint 存储与加载](../../../02-Hardware/07-Storage/06-Checkpoints/reference.md)
- [12.2 训推共置与训推分离](../02-RolloutPlacement/reference.md)
- [12.5 同步与异步强化学习](../05-AsyncRL/reference.md)
- [12.7 RL 训练与长轨迹优化](../07-LongTrajectoryTraining/reference.md)


## 参考与引用

1. []{#ref-1}**论文** Sheng 等，[HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256v2)，EuroSys 2025，arXiv:2409.19256v2
