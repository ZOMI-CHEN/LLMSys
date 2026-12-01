<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.7 存算一体计算原理

**大纲范围**　Memory Wall、Data Movement；存算融合：CIM、PIM、Near-Memory Computing；Computing-centric 与 Memory-centric 架构；存储介质：SRAM、DRAM、HBM、RRAM、Flash；算力密度、存储密度与能效

**贯穿模型写作切入点**　用 decode 权重流量筛选可近存的子算子，并计入主机搬运、ADC/DAC 和精度成本。

## PIM 与 Near-Memory

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、加速器和部署讲次，概括资源受限场景中的软硬件取舍。
- **论文** [A 64-core mixed-signal in-memory compute chip based on phase-change memory](<https://www.nature.com/articles/s41928-023-01010-1>) — 原始论文。查数据转换、精度、校准及端到端能效。
- **论文** [Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](<https://arxiv.org/abs/2105.03814>) — 原始论文。看 UPMEM 实测和数据传输边界。

## SRAM-CIM、Analog CIM 与 ADC/DAC

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、加速器和部署讲次，概括资源受限场景中的软硬件取舍。
- **论文** [A 64-core mixed-signal in-memory compute chip based on phase-change memory](<https://www.nature.com/articles/s41928-023-01010-1>) — 原始论文。查数据转换、精度、校准及端到端能效。
- **论文** [A 137.5 TOPS/W SRAM Compute-in-Memory Macro with 9-b Memory Cell-Embedded ADCs](<https://arxiv.org/abs/2307.05944>) — 原始芯片论文。对照 SRAM 阵列、数据精度和芯片级效率。
