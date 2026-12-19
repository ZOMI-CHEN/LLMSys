<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.8 数字存算计算架构

**大纲范围**　SRAM Bitcell、CIM Macro；计算机制：Bit-serial、Bit-parallel、Bit-slicing、Adder Tree；浮点存算：指数对齐、尾数计算、累加与归一化；低精度存算：FP8、FP4、MXFP CIM；阵列组织、Dataflow 与 PPA



## 数字宏的计算组织与面积预算

![AccelCIM 的数字存算宏模板，Xue 等，Fig. 4 [[1]](#ref-1)](images/acc-macro.png){.lightbox #fig-nm-acc-macro width=76%}

@fig-nm-acc-macro 的位权恢复算例见 [5.7](../07-NearMemory/section.qmd#fig-nm-acc-macro)。做宏级设计时，同一组分片既可以共享驱动，也可以复制读口并行供数。比较两种组织，要同时统计每个 Bank 能保存的权重、边缘加法树的数量以及每次广播的扇出。

假设面积预算固定，把芯片划为互不重叠的阵列、计算逻辑、外围电路及互联区域。若部分逻辑已嵌入单元，面积只计一次。用 $C_{\mathrm{usable}}$ 表示去除冗余编码后能放下的有效权重容量，

$$
\begin{aligned}
A_{\mathrm{total}}&=A_{\mathrm{array}}+A_{\mathrm{compute}}\\
 &\quad+A_{\mathrm{peripheral}}+A_{\mathrm{NoC}},\\
\rho_{\mathrm{storage}}&=\frac{C_{\mathrm{usable}}}{A_{\mathrm{total}}},\\
\rho_{\mathrm{compute}}&=\frac{\mathrm{Peak\ OPS}}{A_{\mathrm{total}}},\\
\eta_{\mathrm{energy}}&=\frac{\mathrm{Effective\ OPS}}{P_{\mathrm{power}}}.
\end{aligned}
$$

举例来说，原本能容纳 360 MiB 的区域若拿出四分之一给计算和读出，假设其余部分密度不变，只能留下 270 MiB。若缺少的 90 MiB 每次都要通过 4 TB/s 接口重新取得，光是这部分传输就需约 $23.59\ \mu\mathrm{s}$。增加并行读出通道虽然提高峰值计算密度，却可能因此失去整层驻留的条件。

计算密度还要扣掉未用满的行列。宽度 2176 的专家投影用 256 列的块要占 9 块，最后一块只有 128 列有效。若不能拼入别的任务，列利用率为 $2176/(9\times256)=94.44\%$。对照 Houshmand 等 [[2]](#ref-2) 的能效数据，还要固定工艺、位宽和面积范围。

## 从宏到核心的功耗

![不同阵列规模下宏外组件的功耗与面积占比，Xue 等，Fig. 10 [[1]](#ref-1)](images/acc-power.png){.lightbox #fig-nm-acc-power}

@fig-nm-acc-power 固定总计算能力，改变宏的组织。左图中宏外功耗占比一直低于 20%，右侧广播方案的面积占比却随规模明显上升。大量目的端需要更长的连线和更多缓冲，脉动传递则主要使用相邻连线。这里结合了布局布线后的分析和周期仿真，计算能量还需把各阶段功率分别乘以持续时间再求和。

单个宏的测试值也取决于输入。在一款采用 4 bit 输入、4 bit 权重、9 bit 读出的 SRAM 宏中，改变输入稀疏度，实测能效就在 95.6～137.5 TOPS/W 之间变化 [[3]](#ref-3)。推算整层能效时，还要加上宏外传输和其余算子的能耗。

## 参考与引用

1. []{#ref-1}**预印本** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/abs/2604.17692v1)，2026，arXiv:2604.17692v1
2. []{#ref-2}**论文** Pouya Houshmand 等，[Benchmarking and modeling of analog and digital SRAM in-memory computing architectures](https://arxiv.org/abs/2305.18335v1)，2023，arXiv:2305.18335v1
3. []{#ref-3}**论文** Xiaomeng Wang 等，[A 137.5 TOPS/W SRAM Compute-in-Memory Macro with 9-b Memory Cell-Embedded ADCs and Signal Margin Enhancement Techniques for AI Edge Applications](https://arxiv.org/abs/2307.05944v3)，2023，arXiv:2307.05944v3
