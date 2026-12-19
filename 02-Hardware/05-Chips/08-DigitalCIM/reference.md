<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.8 数字存算计算架构

## **一、章节定位**

5.7 存算一体计算原理

## **Bitcell → MAC**

存储单元、数字逻辑、模拟计算、物理累加、位权恢复

5.8 数字存算计算架构 · 本节

## **MAC → CIM Macro → Core**

整数计算、浮点计算、低精度计算、阵列组织、数据流与物理实现

5.9 大模型存算芯片架构

## **Core → Chip → Model**

异构计算、三维存储、权重驻留、大模型映射与系统性能

5.8 应当重点回答五个问题。

1. 数字存算如何将 SRAM 阵列与乘加电路组织成计算宏？
2. Bit-serial、Bit-parallel、Bit-slicing 如何决定计算吞吐、面积和功耗？
3. 数字存算如何从整数乘加扩展到真正的浮点乘加？
4. FP8、FP4、MXFP、MXINT 等数据格式如何改变存算硬件的数据通路？
5. 多个数字存算宏如何组成计算核心，实现高效的数据分发、归约与流水执行？

建议全文控制在 **7500～8500 字、5 个核心二级目录、15 个三级目录、2 个仿真实验**。

## **二、完整章节规划**

### **5.8 建议篇幅分配**

1\. 数字存算宏的硬件组织

1,200 字

2\. 整数存算计算架构

1,700 字

3\. 浮点存算计算架构

2,000 字

4\. 低精度与混合精度存算

1,500 字

5\. 宏阵列组织与 PPA 优化

1,600 字

正文合计

# **约 8,000 字**

| 二级目录             | 三级目录                     |
| ---------------- | ------------------------ |
| 1. 数字存算宏的硬件组织    | 1.1 从 SRAM 阵列到 CIM Macro |
|                  | 1.2 存储单元与局部计算组织          |
|                  | 1.3 数字宏的计算与存储密度          |
| 2. 整数存算计算架构      | 2.1 位串行与位并行计算            |
|                  | 2.2 位切片与有符号乘法            |
|                  | 2.3 加法树与流水累加             |
| 3. 浮点存算计算架构      | 3.1 浮点乘加与定点存算的差异         |
|                  | 3.2 指数对齐与尾数阵列计算          |
|                  | 3.3 浮点累加、归一化与精度恢复        |
| 4. 低精度与混合精度存算    | 4.1 FP8 与 FP4 存算架构       |
|                  | 4.2 MXFP 与 MXINT 块缩放计算   |
|                  | 4.3 混合精度与可重构计算通路         |
| 5. 宏阵列组织与 PPA 优化 | 5.1 CIM Core 的阵列组织与数据流   |
|                  | 5.2 权重更新与计算流水            |
|                  | 5.3 数字存算的设计空间探索          |

我认为其中最值得深入撰写的是第三、第四部分。传统 INT8 数字存算已经具备较成熟的研究基础，但面向现在的大模型，浮点和低精度格式的硬件实现才是本节需要体现的技术价值。

# **三、逐节写作建议**

## **1. 数字存算宏的硬件组织**

本部分从 5.7 的局部数字乘法自然过渡到计算宏。

### **1.1 从 SRAM 阵列到 CIM Macro**

开篇建议以传统 NPU 的矩阵计算单元与数字 CIM Macro 进行对比。

重点比较在同一个矩阵向量乘法中，输入、权重和部分和的实际位置。

建议采用的开篇对照关系。具体计算宏结构应优先使用后续论文的原始架构图。

这一小节需要明确 Bitcell、Subarray、Bank、Macro、Core 之间的层级。

建议引用司鑫、孙广宇及后摩智能研究人员参与的 **AccelCIM（2026）**。

原论文：[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/html/2604.17692v1?utm_source=chatgpt.com)

重点引用以下两张原图。

- Fig. 1，数字存算计算引擎的层级结构。
- Fig. 4，数字 CIM Macro 的完整架构。

AccelCIM 将 SRAM 子阵列和局部计算电路组织为宏，再通过确定的数据流组织多个宏，进一步构成计算核心。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



本节应当沿 Fig. 4 实际解释 Input Buffer、Wordline Driver、SRAM Subarray、局部乘法器、Channel-wise Adder Tree 和 Weight-wise Adder Tree 的关系。

### **1.2 存储单元与局部计算组织**

5.7 已经解释过 SRAM 的存储原理，这里不需要再次详细推导 6T SRAM 读取过程。

重点比较三种硬件组织方式。

- 普通 6T SRAM 加阵列边缘数字逻辑。
- 带局部乘法能力的 8T 或其他扩展存储单元。
- 集成数字乘法及局部累加逻辑的定制 CIM Bitcell。

建议引入两个典型研究。

**Colonnade，JSSC 2021**

[Colonnade: A Reconfigurable SRAM-Based Digital Bit-Serial Compute-In-Memory Macro](https://doi.org/10.1109/JSSC.2021.3061508?utm_source=chatgpt.com)

该架构将 XNOR 和全加器结合到存储计算单元中，支持可重构的位串行计算。

[image](https://www.google.com/s2/favicons?domain=https://pure.kaist.ac.kr\&sz=32)

pure.kaist.ac.kr



适合引用其原始 Bitcell、电路连接和多位计算组织图。

**台积电 3 nm Fully-Digital CIM，ISSCC 2024，Paper 34.4**

[ISSCC 2024 原始会议资料](https://submissions.mirasmart.com/ISSCC2024/PDF/ISSCC2024AdvanceProgram.pdf?utm_source=chatgpt.com#page=54)

该研究采用 Foundry 6T SRAM 单元和并行 MAC 架构，实现 INT12×INT12 数字存算。

[image](https://www.google.com/s2/favicons?domain=https://static1.squarespace.com\&sz=32)

2-12-2024



建议通过两者解释定制 Bitcell、标准 SRAM 密度、计算并行性和逻辑面积之间的权衡。

这里不需要罗列十多种 SRAM Bitcell，选择两三个具有代表性的实现即可。

### **1.3 数字宏的计算与存储密度**

保留你上传的 reference 中关于面积预算的内容。

\\[ A\_{\mathrm{macro}}= A\_{\mathrm{array}}+ A\_{\mathrm{compute}}+ A\_{\mathrm{peripheral}} \\]

如果有独立宏内互联，也应计入相应面积。

分别定义：

\\[ \rho\_{\mathrm{storage}} =\frac{C\_{\mathrm{usable}}}{A\_{\mathrm{macro}}} \\]

\\[ \rho\_{\mathrm{compute}} =\frac{P\_{\mathrm{peak}}}{A\_{\mathrm{macro}}} \\]

重点解释一个数字存算独有的设计问题。增加局部乘法器、读端口和加法树，可能提高计算密度，却会降低等面积芯片中的有效权重存储容量。

建议引用 AccelCIM Fig. 2 的真实设计分析，观察不同宏规模下的能效与工作频率变化。

原 reference 中 360 MiB 权重减少至 270 MiB 后需要经过 4 TB/s 接口重新装载的详细推导，留给 5.9。5.8 重点分析面积与有效存储容量之间的关系。

## **2. 整数存算计算架构**

这一部分是后续浮点存算与低精度存算的技术基础。

### **2.1 位串行与位并行计算**

5.7 已经通过两拍计算解释了位权恢复，5.8 需要进一步说明三种硬件架构。

### **同一个 8 bit 输入的三种处理方式**

教学假设为权重位平面已并行展开，仅比较输入位处理周期。实际硬件还存在流水线与归约延迟。

设输入位宽为 \\(b_x\\)，每个周期并行处理 \\(p_x\\) 个输入位，则在这一假设下：

\\[ T\_{\mathrm{compute}}= \left\lceil\frac{b_x}{p_x}\right\rceil \\]

结合原有的 AccelCIM Fig. 4，讲解每拍广播两个输入位平面的具体实现。

AccelCIM 中输入按照两位一组供给，同一个 Macro 的多个 Bank 并行完成不同点积，计算结果再经过流水化的通道和权重归约。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



还要进一步说明，Bit-parallel 增加后，乘法器规模、输入驱动扇出、加法树宽度和功耗都会发生变化。

### **2.2 位切片与有符号乘法**

重点介绍 Bit-slicing 如何解决多位权重的存储与局部计算问题。

例如一个 INT8 权重，可以拆分到四个 2 bit 子阵列。

\\[ w_i=\sum\_{s=0}^{3}4^sw\_{i,s} \\]

对于补码编码，最高分片还需要正确处理负位权。

需要讲清楚：

- 权重如何写入不同物理子阵列。
- 输入怎样广播到所有分片。
- 同位权部分积如何执行通道归约。
- 不同位权部分积如何进行移位与合并。
- 补码符号扩展为什么增加额外硬件。
- 如何通过编码与电路结构减少符号处理开销。

**建议重点引用司鑫团队 2024 年的全数字存算论文。**

[A 28 nm 16-kb Sign-Extension-Less Digital-Compute-in-Memory Macro](https://doi.org/10.1109/TVLSI.2024.3418888?utm_source=chatgpt.com)

这篇论文直接研究有符号计算、部分和符号处理、移位累加和精度可调加法树，适合作为本小节的核心实际架构案例。

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore



要求 Codex 从原论文选取符号扩展前后的计算结构、计算单元原图以及加法树实现。

如果加入 Booth 编码，建议只作为减少部分积数量的一个优化机制，结合具体实现说明编码、符号处理与面积收益。

### **2.3 加法树与流水累加**

这里需要区分数字存算中至少三个层次的累加。

局部乘积首先沿通道归约，随后完成不同位权的对齐和跨周期累加。真实架构可能采用压缩树、流水寄存器或多级组合实现。

建议重点讲解：

- 二叉加法树。
- Carry-Save Adder。
- 4:2 Compressor。
- Wallace Tree / Dadda Tree。
- Pipeline Register。
- Shift-Accumulator。

不需要把这部分写成独立的数字电路课程，而应说明这些结构如何解决 CIM 大规模并行乘积归约的问题。

同时介绍累加器位宽。

对于 \\(K\\) 项无符号整数点积，精确累加所需位宽为：

\\[ b\_{\mathrm{acc}}= \left\lceil \log_2\left[ K(2^{b_x}-1)(2^{b_w}-1)+1 \right] \right\rceil \\]

例如 INT8×INT8，假设无符号且累加长度为 128，需要最多 23 bit 累加器。

建议引用 Guo、司鑫等人混合存算论文中的数字 4:2 Compressor Adder Tree 部分，并与前面全数字存算论文中的归约结构对照。

5.7 已详细介绍过这项工作的模拟 ASQC，这里只关注数字压缩树、误差和硬件开销。

### **融入实验一 · 整数存算计算组织**

实验扫描输入位宽、权重位宽、位切片宽度、每拍处理位数及累加长度。使用同一组权重和输入比较不同计算组织。

需要输出：

1. Bit-serial、部分并行和全并行的计算时序图。
2. 乘法器数量、输入位处理周期与峰值吞吐的关系曲线。
3. 累加器位宽随点积长度变化的曲线。
4. 固定计算逻辑预算时，不同并行方式的性能权衡。

重点是让读者理解**并行度变化怎样改变硬件结构**。

## **3. 浮点存算计算架构**

**建议将这一部分作为全文最重要的内容。**

不少存算文章只介绍 INT4、INT8，最终局限于传统 CNN 定点推理。面向大模型系统，必须进一步讲清楚浮点数进入 CIM 计算宏以后，指数、尾数和符号分别怎样处理。

### **3.1 浮点乘加与定点存算的差异**

沿用 5.2 的浮点数据格式定义，不再重复介绍 BF16、FP16、FP8 的完整编码规则。

对于有限非零浮点数，令：

\\[ x_i=(-1)^{s\_{x,i}}m\_{x,i}2^{e\_{x,i}} \\]

\\[ w_i=(-1)^{s\_{w,i}}m\_{w,i}2^{e\_{w,i}} \\]

则：

\\[ y=\sum_i(-1)^{s_i}m\_{x,i}m\_{w,i}2^{E_i} \\]

其中：

\\[ s_i=s\_{x,i}\oplus s\_{w,i} \\]

\\[ E_i=e\_{x,i}+e\_{w,i} \\]

如果各个乘积具有不同的指数，就不能直接对尾数乘积执行普通的整数加法树。

需要引入以下三个实现路线。

- **定点化存算**，计算前完成量化，CIM 内部执行整数乘加。
- **指数预对齐存算**，先确定公共指数，再使用定点尾数阵列计算。
- **原生浮点存算**，在计算数据通路中支持指数、尾数、符号及浮点结果恢复。

需要特别说明，第三种路线也可以采用共享指数和宽定点累加器实现浮点点积，具体语义以实际硬件为准。

### **3.2 指数对齐与尾数阵列计算**

建议重点引用司鑫团队的另一项非常相关的研究。

[**A 28-nm 64-kb 31.6-TFLOPS/W Digital-Domain Floating-Point-Computing-Unit and Double-Bit 6T-SRAM CIM Macro**](https://doi.org/10.1109/JSSC.2024.3375359?utm_source=chatgpt.com)

这项工作最早于 ISSCC 2023 发表，后续扩展到 JSSC 2024，也是 AccelCIM 数字宏模板引用的相关研究。

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore+2



建议将这篇论文作为浮点存算的核心第三方资料，重点引用其中：

- Floating-Point Computing Unit 的总体结构。
- 指数处理及对齐路径。
- Double-Bit 6T SRAM 的尾数计算电路。
- 浮点计算的流水时序。

还可以结合中山大学的公开论文：

[An energy-efficient floating-point compute SRAM with pipelined in-memory bit-parallel exponent and bitwise mantissa processing](https://doi.org/10.1049/ell2.12885?utm_source=chatgpt.com)

它的 Fig. 1 直接展示指数求和、最大指数检测、尾数乘法及移位对齐的数据通路，适合辅助教学。

对一个长度为 \\(K\\) 的浮点点积，可以先确定参考指数：

\\[ E\_{\max}=\max_i E_i \\]

随后计算移位量：

\\[ d_i=E\_{\max}-E_i \\]

浮点点积转化为公共指数下的定点累加：

\\[ A=\sum_i(-1)^{s_i} \left(m\_{x,i}m\_{w,i}2^{-d_i}\right) \\]

\\[ y=2^{E\_{\max}}A \\]

### **浮点 CIM 的完整数据通路**

建议正文采用的逻辑分解。指数和尾数的计算先后、对齐位置及硬件共享方式，应根据引用的实际架构进一步解释。

如果指数计算与尾数计算可以流水重叠，还需要配合一张时序图解释两个阶段如何交替执行。

### **3.3 浮点累加、归一化与精度恢复**

这部分必须有具体数值案例。

例如计算：

\\[ y=1.5\times2.0-1.25\times1.0 \\]

两个局部乘积分别为：

\\[ 3.0=1.5\times2^1 \\]

\\[ -1.25=-1.25\times2^0 \\]

当参考指数设为 1 时，第二个乘积需要右移一个二进制位。

\\[ y=(1.5-0.625)\times2^1 \\]

\\[ =0.875\times2^1 =1.75 \\]

通过这个例子讲清楚乘积指数、尾数移位、加法树累加和结果归一化。

进一步解释：

- 为什么较小的乘积可能因过度右移而丢失。
- 为什么尾数乘法结果通常需要比输入更宽。
- 为什么需要 Guard、Round、Sticky 等附加信息。
- 为什么累加器精度会影响最终任务准确率。
- 逐项浮点累加与分块对齐后的定点累加有什么数值差异。

司鑫团队 2025 年的另一篇论文也可以引入。

[A 28 nm 128-kb Exponent- and Mantissa-Computation-in-Memory Dual-Macro for Floating-Point and INT CNNs](https://doi.org/10.1109/JSSC.2025.3558322?utm_source=chatgpt.com)

该工作将指数计算 ECIM 和尾数计算 MCIM 组织为双宏架构，设置专门的指数尾数对齐模块，并结合近似加法树。需要注意，其中还包含模拟整数乘加功能，适合作为浮点计算组织的补充案例。

[image](https://www.google.com/s2/favicons?domain=https://www.researchgate.net\&sz=32)

researchgate.net



## **4. 低精度与混合精度存算**

这是 5.8 与当前大模型技术趋势结合最紧密的部分。

### **4.1 FP8 与 FP4 存算架构**

5.2 已经讲过数值格式，这里重点比较数值格式改变以后，数字 CIM 内部电路发生什么变化。

| 格式          | 主要硬件需求           |
| ----------- | ---------------- |
| INT8 / INT4 | 整数局部乘法、加法树       |
| BF16        | 较宽指数处理、尾数乘法与对齐   |
| FP8 E4M3    | 低位尾数乘法、指数对齐      |
| FP8 E5M2    | 更大指数动态范围、尾数对齐    |
| FP4 E2M1    | 极低位尾数计算、块尺度或精度恢复 |

这里需要强调 FP8、FP4 的位宽降低之后，并非所有硬件都能够同比例缩小。

例如：

- 尾数乘法器可以明显缩小。
- 指数处理仍然需要独立逻辑。
- 对齐移位器可能需要较大移位范围。
- 加法树及累加器通常仍需保留更高精度。

推荐引用：

[Reconfigurable Precision INT4-8/FP8 Digital Compute-in-Memory Macro for AI Acceleration，ISCAS 2025](https://doi.org/10.1109/ISCAS56072.2025.11044064?utm_source=chatgpt.com)

该研究在同一数字计算宏中组织 INT4、INT8、FP8 计算路径，并针对浮点模式引入尾数并行对齐机制。

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore



适合引用其总体宏架构、整数与浮点模式的共享计算电路。

FP4 的部分如果无法找到公开的全数字原生 FP4-CIM 电路图，可以提供明确标注为教学设计的架构示意。不要把 GPU 的 FP4 Tensor Core 或模拟 MXFP4 宏直接当成数字存算原型。

### **4.2 MXFP 与 MXINT 块缩放计算**

这是本节应该重点体现产业实践的地方。

OCP Microscaling 采用块内元素编码与块共享尺度的组合。以标准 32 元素块为例，MXFP8、MXFP6、MXFP4、MXINT8 共享一个 8 bit 的 E8M0 Scale。

[image](https://www.google.com/s2/favicons?domain=https://www.opencompute.org\&sz=32)

OCP Microscaling Formats (MX) Specification



参照 [OCP MX Formats Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/?utm_source=chatgpt.com) 的原始格式图。

### **块缩放数值与存算阵列**

公共尺度可以移到块内点积之外处理。MXFP 元素内部仍有各自的低位浮点指数，实际硬件处理这些指数的方式需要进一步说明。

对两个具有块尺度的向量：

\\[ x_i=S\_{x,g}p\_{x,i} \\]

\\[ w_i=S\_{w,g}p\_{w,i} \\]

可得：

\\[ y=\sum_g S\_{x,g}S\_{w,g} \underbrace{\sum\_{i\in g}p\_{x,i}p\_{w,i}}\_{\text{块内点积}} \\]

这个公式非常适合解释 MX 格式的硬件价值。

对于 MXINT，块内主要进行低位整数计算，再处理共享尺度。对于 MXFP，块内还需要考虑元素自身的指数和尾数。

**强烈建议引用 d-Matrix 的 Corsair 原始技术资料。**

[Hot Chips 2025 — Corsair: An In-Memory Computing Chiplet Architecture](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com)

其中三页尤其适合放在 5.8：

- [第 13 页：Energy Efficient DIMC Architecture](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com#page=13)，SRAM 数字存算阵列，位串行与位并行的组合。
- [第 15 页：Core Architecture](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com#page=15)，DIMC、Stash SRAM、局部部分积归约和 SIMD。
- [第 16 页：Dataflow with Block Floating-Point Numerical Formats](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com#page=16)，块浮点数值与数字存算的数据流。

这些公开资料给出了 MXINT8 的 64×64 矩阵计算及 MXINT4 的 64×128 矩阵计算方式，并描述了数字存算阵列的串行与并行组合组织。

[image](https://www.google.com/s2/favicons?domain=https://hc2025.hotchips.org\&sz=32)

hc2025.hotchips.org



这比仅仅引用 Corsair 的产品图具有更高的技术价值。

另外，针对你之前特别关注的 **MXINT4、MXINT6、MXINT8**，也建议在这里给出实现原理。

需要严格区分 OCP MX v1.0 明确列出的标准格式与厂商扩展格式。MXINT4、MXINT6 可以作为更广泛的块缩放整数设计讨论，具体编码和块尺度必须以对应产品或研究资料为依据。

### **4.3 混合精度与可重构计算通路**

进一步讲解同一个数字 CIM Macro 如何复用不同精度计算资源。

建议覆盖以下模式。

- INT8×INT8。
- INT4×INT4。
- FP8×FP8。
- FP8 Activation × INT4 Weight。
- MXFP4 与 MXINT4/8 计算。

重点讨论权重存储格式、输入计算格式和累加格式可以相互独立。

例如在 W4A8 或浮点激活与整数权重混合计算中，需要考虑：

- 低位权重是否直接参与计算。
- 是否必须先反量化成 FP8 或 BF16。
- 尺度恢复位于局部乘法之前还是部分和之后。
- 计算精度改变时，能否复用乘法器、加法树和累加寄存器。
- 存储密度提升以后，计算通路是否同步获得吞吐提升。

还可以引入 2026 年的 [A Synthesizable Mixed-Precision DCIM Macro with Parallel Write and Compute](https://doi.org/10.1109/ISCAS66217.2026.11562594?utm_source=chatgpt.com)。

该工作研究 FP8×INT2/4/6 的直接混合精度计算，以及采用双缓冲实现权重装入与计算重叠的设计。

[image](https://www.google.com/s2/favicons?domain=https://scixplorer.org\&sz=32)

scixplorer.org



### **融入实验二 · 浮点对齐与块尺度精度**

建议以一组可重复的浮点点积为计算对象，比较：

- FP32 参考结果。
- FP8 E4M3。
- FP8 E5M2。
- FP4 E2M1。
- MXFP4。
- MXINT8 及明确编码定义的扩展 MXINT 格式。

实验在这里重点分析硬件对齐与累加过程。5.2 已经介绍过基础数值格式，不需要重复生成大量单值量化格式的对比实验。

建议输出以下可视化：

- 各乘积指数的分布直方图。
- 尾数对齐前后的位平面变化。
- 累加器位宽与点积相对误差的曲线。
- Block Size、数据异常值与精度损失的关系曲线。
- 共享尺度、权重存储和实际有效位宽的结构对比。

例如，对于 32 元素标准 MX 块，有：

\\[ b\_{\mathrm{effective}}=b\_{\mathrm{element}}+\frac{8}{32} \\]

### **MX 格式的理论有效存储位宽**

仅计算元素位宽和 E8M0 尺度开销，未计地址对齐、ECC 或其他元数据。

元素位宽

共享尺度摊销

0 bit3 bit6 bit9 bitMXFP4MXFP6MXFP8MXINT8

理论有效位宽分别为 4.25、6.25、8.25 和 8.25 bit/元素。

实验应当观察不同精度引发的存储组织、指数处理和数据通路变化，而不仅是报告最后的误差数字。

## **5. 宏阵列组织与 PPA 优化**

这一部分承接你目前 `reference(9).md` 中已有的 AccelCIM 宏阵列分析。

### **5.1 CIM Core 的阵列组织与数据流**

重点介绍多个 Macro 怎样组成 CIM Core。

包括：

- Macro Array。
- 共享 Input Buffer。
- Weight Buffer / Stash SRAM。
- Activation Broadcast。
- Partial Sum Reduction。
- 局部互联。
- 权重驻留模式和输出驻留模式。

建议主要使用 **AccelCIM Fig. 5**，这张图尤其符合本小节的技术范围。

原论文比较了 Weight-stationary、Output-stationary 与 Broadcast、Systolic 的组合，形成四种阵列级 Dataflow。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



**WS-Broadcast**

权重驻留 · 广播

**WS-Systolic**

权重驻留 · 相邻传递

**OS-Broadcast**

输出驻留 · 广播

**OS-Systolic**

输出驻留 · 相邻传递

上面只是建议对比的四类组织关系，正式正文优先采用 AccelCIM 原始 Fig. 5，并结合其具体激活与权重传输时序展开。

需要避免重复 5.3 中对通用脉动阵列的基础介绍。重点解释数字存算的存储与计算耦合关系为什么会改变 Dataflow 的设计。

### **5.2 权重更新与计算流水**

数字存算 Macro 里面虽然可以保存权重，但权重并非永远保持不变。

在宏级和核心级，可能需要不断选择不同权重行，或者更新局部 SRAM。

建议讲清楚：

- Local Storage Length。
- Wordline Selection。
- 权重装入端口与计算读端口。
- Compute-I/O Overlap。
- Ping-pong Buffer。
- 部分和流水归约。

假设权重更新需要 \\(T_s\\)，执行计算需要 \\(T_c\\)，则在简化的稳态模型下：

\\[ T\_{\mathrm{serial}}=T_s+T_c \\]

\\[ T\_{\mathrm{overlap}}=\max(T_s,T_c) \\]

同时需要说明首轮装入和末轮流水排空的额外开销。

增加独立写端口、双缓冲和并行控制，可以减少等待时间，却需要额外面积和动态功耗。AccelCIM 将计算与权重更新的重叠作为独立设计变量，并分析其性能和能效影响。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



建议直接引用论文 Fig. 3 或 Fig. 12，配合绘制一个简洁的周期时序图。

至于整模型权重是否放得下、何时搬运，以及 Prefill 和 Decode 如何切换，留给 5.9。

### **5.3 数字存算的设计空间探索**

这是当前 reference 中的第二个重要内容，需要完整保留并强化。

建议围绕真实的 PPA 设计流程展开。

**第一层，Macro 参数。**

- Accumulation Length，AL。
- Local Storage Length，LSL。
- Parallel Channel，PC。
- Pipeline Level。
- 输入与权重位宽。
- Compute-I/O Overlap。

**第二层，Core 参数。**

- Macro Array 行列数量。
- 共享 Buffer 带宽。
- 广播或脉动互联。
- 局部归约结构。
- 实际利用率。

**第三层，物理实现。**

- 逻辑综合。
- SRAM Macro 时序模型。
- Floorplan。
- Placement & Routing。
- Critical Path。
- 工作频率与面积、功耗。

重点引用：

- AccelCIM Fig. 6，物理设计评估流程。
- Fig. 7，CIM Macro 布局以及宏阵列布线。
- Fig. 10，宏外组件功耗与面积占比。
- Fig. 11，不同计算宏规模的能效与面积效率。
- Fig. 12，计算和权重更新重叠的影响。

特别值得讲解的是 AccelCIM 的一个结论。扩大单个宏可以减少一部分宏外组织开销，但过大的宏也可能受到内部广播和布线限制，因此最高能效与最高面积效率可能对应不同的宏规模。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



建议同时引用其使用的开源项目 [CIAL-CIMCompiler](https://github.com/Richard-Hui/CIAL-CIMCompiler?utm_source=chatgpt.com)，帮助读者认识真实的数字存算物理设计流程。

# **四、建议使用一个贯穿全文的数字 CIM 教学宏**

5.7 使用小矩阵解释计算原理。5.8 建议进一步使用一个参数化的教学 Macro，把数学推导、硬件架构、计算周期和存储密度联系起来。

可以沿用 AccelCIM 的参数定义，构建一个简化宏实例。

### **参数化数字存算宏**

根据选定的存储参数和计算并行度，观察宏存储容量与理论计算吞吐的变化。

并行通道 PC64

累加长度 AL128

本地存储长度 LSL16

输入和权重位宽

4 bit8 bit

每拍处理输入位数

1 bit2 bit4 bit

理论有效权重容量

# **128 KiB**

输入位处理周期

# **4 拍**

稳态平均 MAC/cycle

# **2,048**

500 MHz 下理论吞吐

# **2.048 TOPS**

教学假设为所有权重分片完全并行、各 Bank 满载、流水线已填满。未考虑 ECC、外围存储、实际物理面积、时序与带宽限制。500 MHz 为固定示例频率。

这个例子可以贯穿整个章节。

在第一部分解释容量，在第二部分解释计算周期，在第三部分加入浮点指数处理，在第四部分切换 INT4、FP8 和 MX 格式，在第五部分扩展到多个 Macro 的组织。

需要注意，教学宏应明确标注为参考参数模型，不能用它推算后摩实际量产芯片的内部规格。

LLMSys-50B、LLMSys-500B-A40、ViT 和 DiT 在本节可以作为局部矩阵尺寸、位宽需求以及计算通路选择的背景。完整模型的驻留、映射与系统级性能仍统一放在 5.9。

# **五、重点第三方原图和论文引用规划**

我认为这一节最适合采用 **司鑫团队的计算电路研究 → 孙广宇等人的宏阵列研究 → d-Matrix 产业架构和低精度计算实践** 作为主要证据链。

以下是建议优先融入正文的原始资料。

| 来源                                                                                                                                      | 推荐原图                   | 对应小节    |
| --------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ------- |
| [Colonnade，JSSC 2021](https://doi.org/10.1109/JSSC.2021.3061508?utm_source=chatgpt.com)                                                 | Bitcell、位串行计算架构        | 1.2、2.1 |
| [司鑫团队，TVLSI 2024](https://doi.org/10.1109/TVLSI.2024.3418888?utm_source=chatgpt.com)                                                    | 符号扩展优化、Adder Tree      | 2.2、2.3 |
| [Guo、司鑫等，JSSC 2024](https://doi.org/10.1109/JSSC.2024.3375359?utm_source=chatgpt.com)                                                   | 浮点计算单元、Double-Bit SRAM | 3.2     |
| [Guo、司鑫等，JSSC 2025](https://doi.org/10.1109/JSSC.2025.3558322?utm_source=chatgpt.com)                                                   | ECIM、MCIM 双宏架构与指数对齐    | 3.3     |
| [AccelCIM，2026](https://arxiv.org/html/2604.17692v1?utm_source=chatgpt.com)                                                             | Fig. 1、4、5、7、10～12     | 1、2、5   |
| [INT4-8/FP8 DCIM，ISCAS 2025](https://doi.org/10.1109/ISCAS56072.2025.11044064?utm_source=chatgpt.com)                                   | 整数与浮点共享计算路径            | 4.1     |
| [d-Matrix，Hot Chips 2025](https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf?utm_source=chatgpt.com) | 第 13、15、16 页           | 4.2、4.3 |
| [OCP MX Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/?utm_source=chatgpt.com)   | 块缩放格式原图                | 4.2     |
| [CIAL-CIMCompiler](https://github.com/Richard-Hui/CIAL-CIMCompiler?utm_source=chatgpt.com)                                              | 实际宏生成与物理设计资料           | 5.3     |

其中 AccelCIM 与 d-Matrix 的公开原图比较容易定位。司鑫团队部分 JSSC、TVLSI 论文的完整图面需要通过正式论文渠道取得，我目前已核实论文出处及技术内容，但没有核实所有原图编号，因此不建议让 Codex 猜测图号，也不能使用未经确认的替代图冒充原图。

正式撰写时，建议保留 **16～22 幅有技术解释价值的图片**，以计算电路、数据通路、时序图、实际布局和性能曲线为主。

# **六、给 Codex 的章节撰写要求**

### **5.8 完整写作 Prompt**

&#x20;复制给 Codex

请完成《LLMSys》5.8 数字存算计算架构的 reference/main 撰写。\
\
一、章节定位\
5.7 已介绍数字、模拟及数模混合存算计算原理。5.8 聚焦数字 CIM Macro 到 Core 的计算组织、整数与浮点计算通路、混合精度、数据流及 PPA。5.9 负责大模型存算芯片架构、异构计算、三维堆叠、权重驻留、KV Cache、MoE 及模型映射。避免章节重复。\
\
二、锁定目录\
1\. 数字存算宏的硬件组织\
1.1 从 SRAM 阵列到 CIM Macro\
1.2 存储单元与局部计算组织\
1.3 数字宏的计算与存储密度\
\
2\. 整数存算计算架构\
2.1 位串行与位并行计算\
2.2 位切片与有符号乘法\
2.3 加法树与流水累加\
\
3\. 浮点存算计算架构\
3.1 浮点乘加与定点存算的差异\
3.2 指数对齐与尾数阵列计算\
3.3 浮点累加、归一化与精度恢复\
\
4\. 低精度与混合精度存算\
4.1 FP8 与 FP4 存算架构\
4.2 MXFP 与 MXINT 块缩放计算\
4.3 混合精度与可重构计算通路\
\
5\. 宏阵列组织与 PPA 优化\
5.1 CIM Core 的阵列组织与数据流\
5.2 权重更新与计算流水\
5.3 数字存算的设计空间探索\
\
三、重点参考\
以司鑫团队浮点存算和全数字存算研究、孙广宇及后摩相关研究人员参与的 AccelCIM 为核心学术案例。重点引用 JSSC 2024 DOI 10.1109/JSSC.2024.3375359、TVLSI 2024 DOI 10.1109/TVLSI.2024.3418888、JSSC 2025 DOI 10.1109/JSSC.2025.3558322，以及 AccelCIM arXiv:2604.17692v1。\
保留已有 acc-macro.png、acc-power.png 和对应参考材料。补充 AccelCIM 宏阵列 Dataflow、真实布局、频率与能效分析原图。\
重点引用 d-Matrix Hot Chips 2025 原始资料第13、15、16页，解释数字存算、MXINT 计算与 Core 数据通路。参考 OCP MX 标准。区分标准格式和厂商扩展，区分原生 FP、块缩放整数和先量化再进行整数计算的方案。\
\
四、技术主线\
建立参数化教学宏，采用 AccelCIM 的 AL、LSL、PC 等参数。贯穿整数计算组织、存储密度、浮点对齐、混合精度、吞吐计算和宏阵列组织。\
每条数据通路必须明确存储什么、输入如何供给、局部乘积在哪里形成、部分和怎样归约、跨拍结果如何保存以及输出怎样恢复。\
浮点部分必须讲清楚符号、指数求和、最大指数、尾数计算、对齐移位、宽位累加、归一化和舍入。给出实际数值例子，并结合第三方原图分析。\
保留大模型参考模型的局部矩阵和精度案例，但完整模型映射与性能建模留到5.9。\
\
五、实验\
只保留两个实验，融合在对应小节正文中。\
实验一：模拟整数存算的位串行、位并行、位切片、累加位宽和计算周期，输出硬件结构变化、时序和吞吐曲线。\
实验二：模拟浮点指数对齐、共享尺度与块内累加，输出指数分布、位平面、累加精度和量化误差曲线。\
不要将未经校准的面积或能耗模型称为真实 PPA。PPA 分析主要使用原论文的实际布局和测量或仿真结果。\
\
六、写作与验收\
正文控制在7500～8500汉字，共15个三级目录。重点写浮点存算和低精度存算。每个核心技术段落遵循硬件问题、计算原理、公式、数值算例、原始架构图、技术权衡的顺序。\
优先第三方原图，核查图号、版权、信号方向及统计口径。保留已有有效资料，避免重复引用整个芯片的产品图。\
先完成 reference 和原图来源核实，再完成 main。不要把联合学术研究的原型架构直接当成后摩量产产品内部架构。
