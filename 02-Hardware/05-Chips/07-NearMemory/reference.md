<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.7 存算一体计算原理

## 本轮定稿范围

5.7 追踪 Bitcell 到 MAC，使用四行点积比较数字、电流、电荷与脉宽编码。数字宏与 PPA 材料见 [5.8](../08-DigitalCIM/reference.md)，原系统案例和驻留实验已转入 [5.9](../09-LLMCIM/reference.md)。下列历次规划供溯源。

## 三审教材结构与图源

以同一点积的两条路径开篇，采用五部分、十六小节和二十二幅编号图。广播与归约分别从处理单元切分、跨阵列流量两层解释。图 1 采用原生 Draw.io 组合架构与厂商素材。后摩两款芯片分别见 [M30](https://www.houmoai.com/55/ProductType.html)、[M50](https://houmoai.com/60/ProductType.html)，[Corsair 产品说明](https://www.d-matrix.ai/wp-content/uploads/2024/11/d-Matrix-Corsair-Product-Brief-FINAL.pdf) 第 3 页提供卡面。以下保留此前资料记录。

## 二审定稿依据与图源索引

本轮沿一次乘加依次追踪操作数位置、局部乘积、列累加、跨块归约和最终输出。下列定位优先于初稿笔记。第三部分补全权重分片、模拟读出和混合部分积。两个性能实验共用原投影形状，新增的逐拍、位权与算子边界视图只演示计算过程。

| 材料 | 原图定位与使用边界 |
|---|---|
| AMD、NVIDIA | Zen 4 p.4、Hopper Fig. 4。后者复用 5.4，操作数约束按 PTX |
| Google、华为 | TPU v1 Fig. 1–2、Da Vinci p.9 复用 5.6 |
| Qualcomm、Apple | Fig. 4 p.8 与 M1 封装照。WWDC 说明统一内存，ANE 文章 Fig. 2 讨论带宽，封装照不能证明内部电路 |
| Samsung、后摩智能 | [HBM-PIM](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/) 与 [SRAM CIM、3D CIM](https://www.houmoai.com/Technology.html) 为厂商示意，PCU 寄存器另按公开模型 |
| Li 等 | H²-LLM Fig. 4–6，键合与单通道数据流，整网调度留到 5.9 |
| Si 等 | [机构摘要](https://scholars.nthu.edu.tw/esploro/outputs/journalArticle/A-Local-Computing-Cell-and-6T/9957777405206774) 仅支持 LCC、位线选择与感测设计，未取得可核对的 2021 原图。后续论文电路单独标明 |
| Xue 等 | AccelCIM v1 Fig. 1、4、10，层次、宏数据通路、外围开销，CC BY 4.0 |
| Le Gallo、Wang 等 | [HERMES](https://arxiv.org/abs/2212.02872v1) Fig. 1c 与 Extended Data Fig. 4，[SRAM](https://arxiv.org/abs/2307.05944v3) Fig. 2、3。分别解释双路转换与复用放电 |
| Guo 等 | [期刊入口](https://scis.scichina.com/en/2025/222401.pdf)，图号依 CityUHK 作者稿 Fig. 4–7、10–11。粗计数高五位为 12，最低位为 0，余量码 13 |
| Wan、Xu、Heo 等 | [NeuRRAM](https://www.nature.com/articles/s41586-022-04992-8) Fig. 2、[NASiC v1](https://arxiv.org/abs/2605.23294v1) Fig. 4、[NeuPIMs](https://arxiv.org/abs/2403.00579v3) Fig. 1 |

备选图核对后，Houshmand Fig. 2–4、7 的映射与开销由 AccelCIM 图及统一算例承接。Wang Fig. 7 仅取能效数据。NeuPIMs Fig. 4、7 的详细调度留到 5.9。Wang、Xu、Heo 的 arXiv 页面标示的是[存档分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/)，不等于 CC BY。Guo 等采用机构库接收稿，未将机构库的阅读权限解释为出版授权。

仅限对照正文具体分析的插图摘引，版权归原作者或权利人。公开可读与再发行许可分开记录。未明确开放授权的资料不得随仓库统一授予下游使用权，正式出版前须逐项复核。

- **会议报告** Kai Troester、Ravi Bhargava，[AMD Next Generation “Zen 4” Core and 4th Gen AMD EPYC™ 9004 Server CPU](https://hc2023.hotchips.org/assets/program/conference/day1/CPU1/HC_Zen4_Epyc_Final_20230825%20-%20Embargoed%20until%20Aug%2029%202023.pdf#page=4)，Hot Chips 35，2023
- **技术文章** Michael Andersch 等，[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)，NVIDIA，2022
- **指令手册** NVIDIA，[Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/archive/12.5.1/parallel-thread-execution/index.html)，CUDA 12.5.1，Asynchronous Warpgroup Level Matrix Instructions
- **会议论文** Norman P. Jouppi 等，[In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760)，ISCA 2017
- **会议报告** Heng Liao，[DaVinci: A Scalable Architecture for Neural Network Computing](https://old.hotchips.org/hc31/HC31_1.11_Huawei.Davinci.HengLiao_v4.0.pdf#page=9)，Hot Chips 31，2019
- **白皮书** Qualcomm，[Unlocking on-device generative AI with an NPU and heterogeneous computing](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Unlocking-on-device-generative-AI-with-an-NPU-and-heterogeneous-computing.pdf#page=8)，2024
- **厂商资料** Apple，[Apple unleashes M1](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/)，2020
- **技术报告** Apple，[Explore the new system architecture of Apple silicon Macs](https://developer.apple.com/videos/play/wwdc2020/10686/)，WWDC20
- **技术文章** Apple，[Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers)，2022
- **会议论文** Young-Cheon Kwon 等，[A 20nm 6GB Function-In-Memory DRAM, Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit Using Bank-Level Parallelism, for Machine Learning Applications](https://doi.org/10.1109/ISSCC42613.2021.9365862)，ISSCC 2021，25.4
- **模拟器** Samsung SAIT，[PIMSimulator](https://github.com/SAITPublic/PIMSimulator)，PIM Block 与 PIM ISA
- **会议论文** Cong Li 等，[H²-LLM: Hardware-Dataflow Co-Exploration for Heterogeneous Hybrid-Bonding-based Low-Batch LLM Inference](https://chenzhangsjtu.github.io/files/2025-H2_LLM_ISCA25.pdf)，ISCA 2025
- **预印本** Chenhao Xue 等，[AccelCIM: Systematic Dataflow Exploration for SRAM Compute-in-Memory Accelerator](https://arxiv.org/abs/2604.17692v1)，2026，arXiv:2604.17692v1
- **期刊论文** Xin Si 等，[A Local Computing Cell and 6T SRAM-Based Computing-in-Memory Macro With 8-b MAC Operation for Edge AI Chips](https://doi.org/10.1109/JSSC.2021.3073254)，IEEE JSSC，2021
- **期刊论文** An Guo 等，[A 22-nm 64-kB lightning-like hybrid computing-in-memory macro with a compressed adder tree and analog-storage quantizers for transformer and CNNs](https://doi.org/10.1007/s11432-025-4642-0)，Science China Information Sciences 68，222401，2025，[作者接收稿](https://scholars.cityu.edu.hk/ws/portalfiles/portal/418140296/371269602.pdf)

## 初稿资料与推导记录

- 一个存储单元为什么能够参与乘法？
- SRAM 中存储的 0 和 1 怎样参与逻辑计算？
- 多行同时激活为什么能够实现累加？
- 交叉阵列怎样实现矩阵向量乘法？
- 数字 CIM 和模拟 CIM 的根本区别是什么？
- 为什么模拟 CIM 需要 ADC，数字 CIM 需要加法树？
- 为什么阵列越大，实际计算精度和效率可能越差？

这些内容应该占本节至少三分之一的篇幅。

## 3. 存储介质、计算位置和计算方式混在了一起

建议建立三个相互独立的分类维度。

| 分类维度 | 核心问题 | 技术类型 |
|---|---|---|
| 计算位置 | 在哪里计算 | Near-Memory、Bank-level PIM、In-Array CIM |
| 计算方式 | 用什么物理机制计算 | Digital、Analog、Mixed-Signal |
| 存储介质 | 数据保存在哪里 | SRAM、DRAM、RRAM、PCM、Flash |

这里需要特别注意三个容易写错的地方。

- HBM 是基于 DRAM 的高带宽堆叠存储体系，和 SRAM、RRAM 并不处于完全相同的分类层级。
- SRAM-CIM 既可以采用数字计算，也可以采用模拟或混合信号计算。
- PIM 和 CIM 在学术界、产业界存在术语交叉，需要给出本书采用的分类约定。

## 4. 缺少真实产业架构的支撑

目前 reference 中两个 MIT 课程重复出现，IBM 的论文也重复出现。真正用于解释存算架构的独立材料偏少。

建议重点补充以下五类案例。

| 案例 | 在本节承担的教学任务 |
|---|---|
| UPMEM | 近存处理器、主机交互与数据传输成本 |
| Samsung HBM-PIM | DRAM Bank 附近的计算单元与内部带宽 |
| 后摩智能 SRAM CIM、3D CIM | 存内计算与近存计算的结合 |
| IBM HERMES | PCM 模拟矩阵计算、转换电路与芯片集成 |
| NeuRRAM | RRAM 存算阵列及精度约束 |

每一个案例都应该对应一个需要解释的原理，避免按照公司逐家介绍产品。

## 5. 缺少对存算一体负面成本的系统分析

存算一体最容易被写成一篇只强调高能效、高带宽的技术介绍。

但从芯片设计角度看，真正的问题是，减少了一部分数据搬运之后，又引入了多少新的成本？

例如：

- 存储密度下降。
- 计算逻辑占用存储阵列面积。
- 权重写入和重新编程成本。
- 部分和传输与跨阵列归约。
- ADC、输入编码和外围数字电路。
- 存储工艺与逻辑工艺之间的差异。
- 阵列利用率和计算精度损失。

我认为这些内容应该成为本节的一个独立重点。

## 6. 与 5.8、5.9 存在潜在重复

根据你目前仓库中的规划，建议明确三节的分工。

| 章节 | 核心问题 | 内容重点 |
|---|---|---|
| **5.7 存算一体计算原理** | 为什么存储能够参与计算 | 数据移动、物理原理、计算位置、收益边界 |
| **5.8 数字存算计算架构** | 数字存算单元怎样实现 | Bitcell、Bit-serial、Adder Tree、浮点存算、Macro |
| **5.9 大模型存算芯片架构** | 一颗大模型存算芯片怎样设计 | 权重驻留、MoE、KV Cache、异构架构、芯片设计空间 |

5.7 要把原理讲透，但不要提前把 5.8 的数字电路和 5.9 的完整芯片组织全部讲完。

---

# 二、建议调整后的整体大纲

```markdown
# 5.7 存算一体计算原理

## 1 从冯·诺依曼架构到存算一体

### 1.1 存算分离的计算机体系结构
### 1.2 CPU、GPU 与 NPU 的数据通路
### 1.3 移动 SoC 与统一内存
### 1.4 存储墙与数据搬运开销

## 2 近存计算与存内计算

### 2.1 计算位置与存算架构分类
### 2.2 DRAM 近存计算与 UPMEM
### 2.3 HBM-PIM 与 Bank 级计算
### 2.4 三维近存计算与混合键合
### 2.5 从近存计算到 SRAM 存内计算

## 3 存储阵列的计算原理

### 3.1 存储单元与矩阵向量乘法
### 3.2 数字存算与局部逻辑计算
### 3.3 模拟存算与电流、电荷累加
### 3.4 多比特计算与跨阵列归约
### 3.5 数模混合存算

## 4 存储介质与存算架构

### 4.1 SRAM 与 DRAM
### 4.2 RRAM 与 PCM
### 4.3 Flash 与三维存储
### 4.4 存储密度与计算密度

## 5 存算一体的精度与能效

### 5.1 输入编码与数据转换
### 5.2 多周期累加与精度恢复
### 5.3 从阵列能效到系统能效

## 6 大模型计算中的存算选择

### 6.1 权重复用与计算强度
### 6.2 Dense、MoE 与多模态计算
### 6.3 算子切分与存算收益边界

## 总结与思考

## 参考与引用
```

按二审范围，约 1.4 万汉字。架构原图按技术路径分组，逐拍、位权和算子切分采用交互演示，数值实验保留两组。

其中第 2、3、5 节是重点。第 4 节应适当收敛，避免写成存储器件百科。

---

# 三、端到端章节规划与写作建议

## 1 从存储墙到存算一体

**建议篇幅约 15%，配图 2～3 幅。**

这一部分负责承接 5.1 的计算负载和 5.6 的 NPU 架构。

### 1.1 计算能力与存储带宽的差距

建议沿用你已经在 [5.1 大模型计算负载](https://zomi-chen.github.io/LLMSys/02-Hardware/05-Chips/01-ChipWorkloads/section.html) 中使用的 LLMSys-50B FFN 上投影，连矩阵形状都不要改变。

可以直接采用下面的写作开头。

> 在 5.1 节中，LLMSys-50B 的一个 FFN 上投影包含一块 \(6144\times30720\) 的权重矩阵。使用 BF16 保存时，这块矩阵占用 360 MiB。
>
> 在单请求 Decode 阶段，每生成一个 Token，输入向量只有 12 KiB，输出向量只有 60 KiB。为了得到这 60 KiB 的计算结果，处理器却可能需要从外部存储中读取 360 MiB 的权重。
>
> 如果权重已经保存在存储器中，能否直接把 12 KiB 的输入送过去，在权重所在的位置完成乘加，再把计算结果送回来？

这个切入点比直接讲 Memory Wall 的历史更符合整本书的风格。

接着给出统一计算表达式。

\[
Y=XW
\]

其中，

\[
X\in\mathbb{R}^{M\times K},\quad
W\in\mathbb{R}^{K\times N}
\]

\[
K=6144,\qquad N=30720
\]

对于 BF16 数据。

\[
D_W=2KN=360\text{ MiB}
\]

\[
D_X=2MK,\qquad D_Y=2MN
\]

当 \(M=1\) 时，权重数据量是输入、输出数据量之和的 **5120 倍**。

这里一定要说明，这是特定计算边界下的字节量对比，不能直接当作性能加速比。

**建议配图 1：同一份 FFN 权重在传统计算和存算一体中的数据路径。**

直接复用 5.1 的权重矩阵视觉元素，增加存储与计算边界，突出权重读取、输入广播和结果回传三条路径。

### 1.2 数据搬运的时间与能量开销

这一部分要从芯片物理实现解释为什么搬运数据昂贵。

按照距离逐步展开。

- MAC 内部寄存器之间的数据传输。
- SRAM 读取。
- 跨计算核心的 NoC 传输。
- HBM 或 DDR 读取。
- 跨芯片、跨板卡数据传输。

建议引入两个公式。

\[
T_{\mathrm{memory}}=\frac{D}{BW_{\mathrm{eff}}}
\]

\[
E_{\mathrm{total}}
=
N_{\mathrm{MAC}}e_{\mathrm{MAC}}
+
\sum_l D_l e_l
+
E_{\mathrm{control}}
\]

其中 \(e_l\) 表示对应存储层次每单位数据搬运所消耗的能量。

**建议配图 2：不同存储层次的数据访问能耗。**

优先参考以下材料。

- [Mark Horowitz，Computing's Energy Problem，ISSCC 2014](https://doi.org/10.1109/ISSCC.2014.6757323)
- [MIT 6.5940 Efficient AI Computing](https://hanlab.mit.edu/course)
- [Eyeriss，数据复用与能耗分析](https://eyeriss.mit.edu/)

Horowitz 的经典能耗图值得保留，但必须标明工艺和年代。不要直接用历史工艺下的能耗数字推算当前 HBM、SRAM 和计算芯片的实际能效。

### 1.3 从计算中心到存储中心

重点比较两种数据组织思想。

传统 Computing-centric 架构通过缓存、分块、预取和数据复用提高计算单元利用率。

Memory-centric 架构进一步围绕数据的位置组织计算，把部分运算放到存储器附近或存储阵列内部。

这里应当回答一个关键问题。

**既然增加 SRAM、扩大 Cache、提高 HBM 带宽也能解决访存问题，什么时候还需要改变计算位置？**

留出这个问题，后面通过原理和仿真回答。

---

## 2 近存计算与存内计算

**建议篇幅约 20%，配图 3～4 幅。**

这一部分要使用真实的第三方硬件架构图，尽量避免自己重新绘制厂商架构。

### 2.1 存算架构的分类

建议自绘一张统一的存算架构分类图。这张图是整篇最重要的总览图之一。

横向保持四种架构使用完全相同的矩阵计算任务，纵向保持存储层次一致。

| 架构 | 主要计算位置 | 仍需搬运的数据 |
|---|---|---|
| GPU/NPU | 独立计算核心 | 权重、激活、结果 |
| Near-Memory | 存储附近的逻辑单元 | 局部权重、激活、结果 |
| Bank-level PIM | Bank 旁的计算单元 | Bank 内部数据、广播输入、部分和 |
| In-Array CIM | 存储阵列及其外围电路 | 输入、读出结果、部分和 |

图中应当直接标出 Memory Array、Row Buffer、MAC、Accumulator 和外部接口。

建议用不同粗细的箭头表示不同数据流量，让读者直观看到，计算位置变化后，哪一级数据搬运被缩短。

### 2.2 DRAM 近存计算

以 UPMEM 作为第一个产业案例。

#### 推荐原论文

[Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture](https://arxiv.org/abs/2105.03814)

重点使用两张原图。

- [Figure 1，UPMEM 整体系统和 DPU 内部架构，PDF 第 4 页](https://arxiv.org/pdf/2105.03814#page=4)
- [Figure 10，CPU 与 DPU 之间的实际传输带宽，PDF 第 14 页](https://arxiv.org/pdf/2105.03814#page=14)

论文同时给出了系统架构和不同传输方式下的实际带宽，非常适合解释主机搬运成本。[arxiv.org](https://arxiv.org/pdf/2105.03814?utm_source=chatgpt.com)

正文跟着原图讲清楚四个部分。

1. 主机 CPU 如何分配数据和任务。
2. DRAM Bank 与 DPU 的对应关系。
3. DPU 怎样通过局部存储执行计算。
4. 多个 DPU 之间的数据交换和结果收集。

可以用一个矩阵向量乘法解释。

将权重按照输出维度拆分。

\[
W=[W_1,W_2,\ldots,W_P]
\]

每个处理单元执行

\[
Y_i=XW_i
\]

最终得到

\[
Y=[Y_1,Y_2,\ldots,Y_P]
\]

这时输入需要广播，各个输出可以拼接。

如果改为沿 \(K\) 维切分，则变成

\[
Y=\sum_{i=1}^{P}X_iW_i
\]

此时必须额外完成部分和归约。

**这里建议加入一张自绘的矩阵切分图。** 这是从模型计算图过渡到存算硬件映射的重要一步。

### 2.3 HBM-PIM 与 Bank 级并行

这一节重点采用 Samsung HBM-PIM。

#### 推荐官方原图

[Samsung 官方技术文章：The Industry's First HBM-PIM](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/)

[HBM 与 HBM-PIM 官方架构对比原图](https://image.semiconductor.samsung.com/image/samsung/p6/semiconductor/newsroom/tech-blog/the-industrys-first-hbm-pim-detail02.jpg)

![Samsung HBM 与 HBM-PIM 官方对比图](https://image.semiconductor.samsung.com/image/samsung/p6/semiconductor/newsroom/tech-blog/the-industrys-first-hbm-pim-detail02.jpg)

Samsung 在 HBM 内部增加了可编程计算单元 PCU，利用存储内部的并行性执行部分计算，减少存储器与外部处理器之间的数据交换。[Samsung Semiconductor Global](https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/?utm_source=chatgpt.com)

这张图适合解释整体概念，但仅靠这一张图还不够。

建议继续配合原始芯片论文阅读。

[Function-In-Memory DRAM，Samsung ISSCC 2021 论文检索](https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=Function-In-Memory%20DRAM)

具体讲解以下数据通路。

- 权重保存在 DRAM Bank 中。
- 输入向量发送到存储侧计算单元。
- PCU 完成局部乘加。
- 寄存器或者局部累加单元保留中间结果。
- 归约后的结果返回外部处理器。

这里需要区分三个带宽。

\[
BW_{\mathrm{external}}
\]

\[
BW_{\mathrm{internal}}
\]

\[
BW_{\mathrm{effective}}
\]

存储内部存在大量并行数据通路，但内部理论带宽最终能够转化为多少有效计算吞吐，还取决于 Bank 调度、冲突、计算能力和指令控制。

### 2.4 从近存计算到存内计算

这里建议首次正式引入后摩智能。

后摩公开的技术路径恰好可以用于解释 SRAM 存内计算和三维近存计算之间的关系。

#### 后摩智能官方原图

[后摩智能核心技术](https://www.houmoai.com/Technology.html)

[SRAM CIM 官方原图](https://www.houmoai.com/assets/images/cim.png?v=7391ede)

![后摩 SRAM CIM](https://www.houmoai.com/assets/images/cim.png?v=7391ede)

[3D CIM 官方原图](https://www.houmoai.com/assets/images/3d_cim.png?v=7391ede)

![后摩 3D CIM](https://www.houmoai.com/assets/images/3d_cim.png?v=7391ede)

后摩公开资料将 SRAM-CIM 与多层三维存储介质附近的计算结合起来，适合作为多层次存算架构的产业案例。[存算一体·后摩智能科技有限公司](https://www.houmoai.com/Technology.html?utm_source=chatgpt.com)

建议在这里提出两个不同层次的问题。

- SRAM-CIM 主要解决局部计算过程中的存储访问和数据搬运。
- 三维近存计算进一步处理更大容量权重的存储与供给。

这两张原图属于技术概念图，能够说明路线，但还不足以解释具体计算通路。如果能够获得后摩已经公开的 Macro 结构、计算核心结构或者技术大会演讲原图，建议优先加入。

具体数字存算电路留给 5.8，完整芯片架构留给 5.9。

---

## 3 存储阵列的计算原理

**建议篇幅约 25%，配图 3～4 幅。这是全篇最重要的部分。**

### 3.1 从存储单元到矩阵向量乘法

建议不要一开始就展示复杂的芯片版图。

先用一个可以手算的 \(4\times4\) 二值矩阵解释计算原理。

\[
X=
\begin{bmatrix}
1&0&1&1
\end{bmatrix}
\]

\[
W=
\begin{bmatrix}
1&0&1&0\\
0&1&1&0\\
1&1&0&1\\
0&1&1&1
\end{bmatrix}
\]

计算得到

\[
Y=XW=
\begin{bmatrix}
2&2&2&2
\end{bmatrix}
\]

在传统计算架构中，需要取出权重并送到乘加单元。

在存算阵列中，可以尝试让权重保持在原来的存储位置，通过输入信号选择需要参与计算的存储单元，再沿列完成累加。

**建议自绘图：4×4 存储阵列执行一次矩阵向量乘法。**

图中需要真正画出以下内容。

- 横向 Word Line。
- 纵向 Bit Line。
- 16 个存储单元及存储值。
- 输入向量对应的行激活状态。
- 每一列的局部计算结果。
- 底部累加或读出电路。

建议电子书增加逐步执行的交互效果。点击不同输入向量以后，激活行、参与计算的存储单元和输出结果同步变化。

这张教学图的价值比普通的 CIM 框图大得多。

### 3.2 数字存算的逻辑运算与累加

先从最简单的二值无符号乘法开始。

\[
p_{ij}=x_i\land w_{ij}
\]

\[
y_j=\sum_i p_{ij}
\]

对于采用 \(\{-1,+1\}\) 编码的二值神经网络，还可使用 XNOR 和 Popcount 实现。

\[
y_j=
2\operatorname{Popcount}
\left(\operatorname{XNOR}(X,W_j)\right)-K
\]

这里应当明确区分 AND 和 XNOR 分别对应的数值编码。

随后自然引入多比特计算。

\[
x_i=\sum_{a=0}^{b_x-1}2^ax_{i,a}
\]

\[
w_{ij}=\sum_{b=0}^{b_w-1}2^bw_{ij,b}
\]

对于无符号数，

\[
y_j=
\sum_{a,b}2^{a+b}
\sum_i x_{i,a}w_{ij,b}
\]

让读者看到，INT4、INT8 乘法可以拆分为位运算、移位和累加。有符号补码则需要额外处理符号位。

#### 推荐原图

[Benchmarking and Modeling of Analog and Digital SRAM In-Memory Computing Architectures](https://arxiv.org/abs/2305.18335)

- [Figure 2，存储阵列与计算映射](https://arxiv.org/pdf/2305.18335#page=2)
- [Figure 3，数字 CIM 和模拟 CIM 的统一架构模型](https://arxiv.org/pdf/2305.18335#page=3)

这篇论文特别适合本节，因为它在统一的建模框架中比较数字与模拟存算，并分析了外围计算和数据搬运开销。[arxiv.org](https://arxiv.org/pdf/2305.18335?utm_source=chatgpt.com)

这里讲到数字累加为什么存在即可，不需要展开完整的 Adder Tree、Booth 编码和浮点指数对齐实现。

### 3.3 模拟存算的电流与电荷计算

这一部分要讲清物理原理。

对于采用电导表示权重的交叉阵列，输入电压施加在阵列行上。

根据欧姆定律，

\[
I_{ij}=V_iG_{ij}
\]

根据基尔霍夫电流定律，

\[
I_j=\sum_iV_iG_{ij}
\]

因此，阵列可以在一定条件下通过物理过程实现矩阵向量乘法。

\[
\mathbf I=\mathbf V\mathbf G
\]

接下来必须补上三个容易被忽略的问题。

**第一，负数权重。**

电导本身通常不能直接表示负数，可以通过差分电导编码。

\[
w_{ij}=\alpha(G_{ij}^{+}-G_{ij}^{-})
\]

**第二，输入编码。**

不同架构可以使用电压幅度、脉冲宽度、位串行等方式表示输入。

**第三，结果读出。**

模拟电流或电荷需要经过感测、转换和数字后处理，才能继续参与后续计算。

#### 重点推荐 IBM 原始芯片图

[A 64-core mixed-signal in-memory compute chip based on phase-change memory](https://arxiv.org/abs/2212.02872)

- [Figure 1，完整芯片、单个 PCM 核心和数字处理单元](https://arxiv.org/pdf/2212.02872#page=13)
- [Extended Data Figure 4，模拟矩阵向量乘法的输入调制与读出](https://arxiv.org/pdf/2212.02872#page=22)

IBM 的原图可以直接看到 PCM Crossbar、PWM 输入调制器、ADC、局部数字处理单元以及芯片内部连接关系。[arxiv.org](https://arxiv.org/pdf/2212.02872?utm_source=chatgpt.com)

建议将 Figure 1c 单独放大展示，逐个解释数据经过哪些电路。

同时补充，模拟 SRAM-CIM 还可以采用电荷共享、电容耦合、位线放电等方式，不能把所有模拟存算都解释成 RRAM 电导交叉阵列。

### 3.4 多比特计算与部分和归约

这一部分要将前面的物理原理重新带回 LLMSys-50B。

假设教学阵列能够容纳 \(256\times256\) 个逻辑权重。

原始权重矩阵为

\[
W\in\mathbb{R}^{6144\times30720}
\]

需要划分为

\[
N_K=\frac{6144}{256}=24
\]

\[
N_N=\frac{30720}{256}=120
\]

因此，一共需要

\[
N_{\mathrm{tile}}=24\times120=2880
\]

个逻辑权重块。

每个输出通道还需要累加来自 24 个不同分块的部分和。

\[
Y_j=\sum_{i=1}^{24}X_iW_{ij}
\]

这里的 2880 是逻辑分块数量。真实物理阵列数量还需要考虑权重位宽、位切片、差分编码和阵列复用。

**建议自绘图：从完整权重矩阵到 2880 个逻辑分块。**

整张图采用四个连续的视图。

1. 原始 \(6144\times30720\) 权重矩阵。
2. 按照 \(256\times256\) 切分。
3. 输入向量向不同阵列广播。
4. 同一输出列上的 24 组部分和归约。

这里还能得到一个很直观的数字。

如果所有分块都先输出 FP32 部分和，再统一传输和归约，那么单行输入产生的部分和数据量约为

\[
24\times30720\times4
=2.8125\text{ MiB}
\]

最终 BF16 输出仅有 60 KiB。

**部分和的数据量可能达到最终输出的 48 倍。**

这就能自然解释，为什么存算芯片仍然需要局部累加器、互联以及专门的归约结构。

---

## 4 存储介质与存算架构

**建议篇幅约 12%，配图 2 幅。**

这一部分不建议按照五种存储介质分别撰写五个相互独立的原理介绍。

应该围绕三个问题展开。

- 权重能够保存多少？
- 权重多久更新一次？
- 在存储位置能够完成什么计算？

### 4.1 SRAM 与 DRAM 存算

SRAM 重点讲解以下特征。

- 逻辑工艺兼容性。
- 较低的访问延迟。
- 较高的读写灵活性。
- 存储单元面积和容量限制。
- 数字、模拟两种计算方式。

DRAM 重点讲解以下特征。

- 更高的存储密度。
- Bank、Row Buffer 和 Sense Amplifier。
- 内部并行读取能力。
- 刷新和存储时序约束。
- DRAM 工艺中逻辑计算的实现限制。

这一部分建议放回前面后摩和 Samsung 的案例，形成对照。

### 4.2 RRAM 与 PCM 存算

重点解释：

- 非易失性。
- 多级电导状态。
- 权重编程。
- 器件间差异。
- 电导漂移。
- 写入耐久性和校准成本。

#### 推荐第三方原图

[NeuRRAM，A Compute-in-Memory Chip Based on Resistive Random-Access Memory，Nature 2022](https://www.nature.com/articles/s41586-022-04992-8)

[NeuRRAM Figure 1，芯片与存算核心架构](https://www.nature.com/articles/s41586-022-04992-8/figures/1)

NeuRRAM 可以与 IBM 的 PCM 芯片形成两种非易失存算路线的对照。[nature.com](https://www.nature.com/articles/s41586-022-04992-8?utm_source=chatgpt.com)

建议重点展示存储单元、计算阵列和数字控制单元之间的关系，器件材料物理不宜展开过深。

### 4.3 Flash 与三维存算

这一节要给 5.9 的大容量权重驻留做好铺垫。

先提出 LLMSys-500B-A40 的容量问题。

对于一个假设所有参数均采用相同位宽保存的 500B 模型，仅原始权重就需要：

- BF16 约 1000 GB。
- INT8 约 500 GB。
- INT4 约 250 GB。

尚未计入量化 Scale、索引、冗余副本和其他运行状态。

即使每次只激活约 40B 参数，系统通常仍然需要为完整的专家权重提供存储。

这就是 Flash、3D NAND 和多层存储架构值得研究的原因。

需要明确区分以下两条技术路线。

- 直接利用 Flash 存储阵列参与计算。
- 将高密度 Flash 存储与独立计算逻辑进行近距离集成。

两者在读取延迟、计算精度、权重更新和数据通路方面存在明显差异。

### 4.4 存储密度与计算密度

这一小节是我建议新增的内容。

从芯片面积分配开始。

\[
A_{\mathrm{total}}
=
A_{\mathrm{array}}
+
A_{\mathrm{compute}}
+
A_{\mathrm{peripheral}}
+
A_{\mathrm{NoC}}
\]

定义三个指标。

\[
\rho_{\mathrm{storage}}
=
\frac{\mathrm{Capacity}}{A_{\mathrm{total}}}
\]

\[
\rho_{\mathrm{compute}}
=
\frac{\mathrm{Peak\ OPS}}{A_{\mathrm{total}}}
\]

\[
\eta_{\mathrm{energy}}
=
\frac{\mathrm{Effective\ OPS}}{P}
\]

**建议配图：存储密度、面积效率与能效之间的设计空间。**

优先使用前面 SRAM-CIM 建模论文中的 [Figure 4](https://arxiv.org/pdf/2305.18335#page=3)，展示已有设计的能效和面积效率分布。

不同论文的工艺、数据位宽、计算操作定义和测量范围不同，需要统一口径或用颜色、形状分组，避免直接做简单排名。

---

## 5 存算一体的精度与能效

**建议篇幅约 18%，配图 2～3 幅，嵌入一个仿真实验。**

### 5.1 数据转换与外围电路

这里建议展示模拟 CIM 芯片完整的数据路径。

```mermaid
flowchart LR
    A["数字输入"] --> B["输入编码"]
    B --> C["存算阵列"]
    C --> D["感测与 ADC"]
    D --> E["数字部分和"]
    E --> F["归约与输出"]
```

正式书稿中应使用真实的原论文电路图来展开这条路径。

推荐继续使用你 reference 中已经列出的论文。

[A 137.5 TOPS/W SRAM Compute-in-Memory Macro with 9-b Memory Cell-Embedded ADCs](https://arxiv.org/abs/2307.05944)

重点推荐：

- [Figure 2，SRAM CIM Macro 整体结构](https://arxiv.org/pdf/2307.05944#page=2)
- [Figure 3，MAC 与 ADC 的时序和计算原理](https://arxiv.org/pdf/2307.05944#page=2)
- [Figure 7，芯片照片及面积布局](https://arxiv.org/pdf/2307.05944#page=3)

该设计支持 4×4-bit MAC 和 9-bit 有符号输出，并利用存储单元相关电路完成转换，适合说明 ADC 的实现方式及其优化。[arxiv.org](https://arxiv.org/abs/2307.05944?utm_source=chatgpt.com)

特别需要解释，论文标题中的 137.5 TOPS/W 是特定精度、特定条件下的 Macro 指标，不能直接等同于芯片或者大模型推理系统能效。

### 5.2 计算误差与精度恢复

建立一个简化的模拟计算误差模型。

\[
\hat Y=
Q_{\mathrm{ADC}}
\left(
X(W+\Delta W)+n
\right)
\]

其中：

- \(\Delta W\) 表示权重编程及器件变化造成的偏差。
- \(n\) 表示读出噪声等附加误差。
- \(Q_{\mathrm{ADC}}\) 表示量化和饱和。

使用归一化误差评价输出。

\[
\epsilon=
\frac{\|\hat Y-Y\|_2}{\|Y\|_2}
\]

建议配合 IBM 原论文的 [Figure 2，MVM 实际误差分布及时间漂移](https://arxiv.org/pdf/2212.02872#page=14)。

原论文给出了芯片上多个计算核心的误差分布、不同编程方式的差异，以及随时间变化的误差，能够为这部分提供实际硬件证据。[arxiv.org](https://arxiv.org/pdf/2212.02872?utm_source=chatgpt.com)

### 仿真实验一：ADC 位宽、量程与计算误差

这个实验直接放在 5.2 小节内部，不需要独立建立实验章节。

我按照前面的 LLMSys-50B 投影分块方式，实际运行了一组简化的数值仿真，生成了下面的示例曲线。



[原系统实验](../09-LLMCIM/labs/lab.html?adc)

实验设置如下。

- \(K=6144\)，沿归约维度划分为 24 个分块。
- 每块包含 256 个输入。
- 选取 128 行输入和 256 个输出通道。
- 使用 4、6、8 bit 理想对称量化。
- 扫描 ADC 量程。
- 每个分块量化之后再做浮点归约。

这个实验真正值得讲解的是曲线的形状。

当 ADC 量程过小时，大幅值部分和被截断，增加位宽也难以消除饱和误差。

当 ADC 量程过大时，有限的数字编码需要覆盖更宽的范围，量化间隔增大，误差再次上升。

在这组教学仿真中，6 bit 量化的最低相对误差约为 3.29%，量程过窄时则超过 20%。

这组结果只反映理想读出量化和指定输入分布，不能直接推导实际芯片精度或大模型任务准确率。

**电子书交互建议**

增加三个滑动条。

- ADC Bits。
- ADC Range。
- Array Rows。

右侧同时更新部分和分布、量化读出曲线以及最终输出误差，读者就能够直观理解阵列并行度和转换精度之间的关系。

### 5.3 从阵列能效到系统能效

建议引入完整的能耗分解。

\[
\begin{aligned}
E_{\mathrm{CIM}}={}&
E_{\mathrm{input}}
+E_{\mathrm{array}}\\
&+E_{\mathrm{ADC}}
+E_{\mathrm{acc}}\\
&+E_{\mathrm{NoC}}
+E_{\mathrm{memory}}\\
&+\frac{E_{\mathrm{program}}}{R}
\end{aligned}
\]

其中 \(R\) 表示两次权重编程之间的有效复用次数。

数字 CIM 应将模拟读出项目替换为相应的数字逻辑、移位和加法树开销。

推荐原图：

[SRAM AIMC/DIMC 建模论文 Figure 7，Macro 能耗分解和外部数据流量](https://arxiv.org/pdf/2305.18335#page=6)

这张图能够帮助读者理解，Macro 内部的能效提升与整个存储层次的数据传输之间存在怎样的关系。[arxiv.org](https://arxiv.org/pdf/2305.18335?utm_source=chatgpt.com)

这里建议明确给出四个不同层级的评价指标。

- Macro 级 TOPS/W。
- Core 级有效 TOPS/W。
- Chip 级应用吞吐与功耗。
- System 级 Token/J、J/image 或 J/frame。

不要在同一张图中直接比较这四个不同统计边界的指标。

---

## 6 大模型计算中的存算选择

**建议篇幅约 10%，配图 2 幅，嵌入一个仿真实验。**

这一节重点是让读者能够应用前面的知识，判断一个算子是否适合迁移到存储侧。

### 6.1 权重复用与计算强度

继续使用开篇的矩阵形状。

传统计算路径的简化时间下界为

\[
T_{\mathrm{base}}=
T_{\mathrm{launch}}+
\max\left(
\frac{2MKN}{P_{\mathrm{base}}},
\frac{D_W+D_X+D_Y}{BW_{\mathrm{ext}}}
\right)
\]

近存计算路径可以近似为

\[
\begin{aligned}
T_{\mathrm{PIM}}={}&T_{\mathrm{ctrl}}+
\frac{D_X+D_Y}{BW_{\mathrm{ext}}}\\
&+
\max\left(
\frac{2MKN}{P_{\mathrm{PIM}}},
\frac{D_W}{BW_{\mathrm{int}}}
\right)\\
&+\frac{T_{\mathrm{placement}}}{R}
+T_{\mathrm{reduce}}
\end{aligned}
\]

这里采用外部输入输出串行、内部读取与计算可以重叠的教学假设。不同硬件需要根据实际流水线关系修改。

定义加速比。

\[
S=\frac{T_{\mathrm{base}}}{T_{\mathrm{PIM}}}
\]

只有当 \(S>1\) 时，这个计算迁移才具有时间上的收益。

### 仿真实验二：权重驻留与存算收益边界

我沿用了你 5.1 中的教学芯片参数，增加一个假想的近存计算单元，生成了下面的仿真。



[原系统实验](../09-LLMCIM/labs/lab.html?placement)

仿真参数如下。

- 常规计算侧峰值 1 PFLOP/s。
- 外存带宽 4 TB/s。
- 近存计算侧峰值 100 TFLOP/s。
- 近存内部带宽 16 TB/s。
- 常规发射开销 2 μs。
- 近存控制开销 6 μs。
- 假设归约已在存储侧完成，暂不额外计时。
- 对比权重已经就位、每四次额外装入一次、每次额外装入一次三种情况。

这张曲线能够说明三个问题。

**第一，小 Batch Decode 更容易从减少权重搬运中获得收益。**

当 \(M=1\) 且权重已经就位时，教学模型得到约 3.26 倍的上投影加速比。

**第二，权重放置成本可能抵消全部收益。**

如果每次执行之前都要额外装入一次权重，同样的 \(M=1\) 只得到约 0.78 倍速度，近存路径反而更慢。

**第三，随着权重复用增加，常规计算阵列能够逐步发挥算力优势。**

在这组假设下，权重已经就位时，\(M\) 从 23 增加到 24，近存路径开始失去速度优势。

这个交叉点由假设的算力、带宽和控制开销共同决定，不代表任何真实芯片的固定阈值。

这才是我认为 5.7 应该建立的核心判断能力。

两个实验的代码已经实际运行验证，可以直接交给 Codex 继续改造成书内交互实验。

[原系统实验](../09-LLMCIM/labs/readout.py)

### 6.2 Dense、MoE 与多模态计算

这里不要局限在大语言模型 Decode。

建议用同一套判断标准观察不同模型结构，重点增加模型计算图上的算子标注。

#### LLMSys-50B Dense

画出完整的一个 Transformer Block。

将以下算子分别标注。

- QKV Projection。
- Attention。
- Output Projection。
- Gate Projection。
- Up Projection。
- Down Projection。
- RMSNorm 与激活函数。

用颜色区分权重密集型、动态数据访问型、归约型和非线性算子。

#### LLMSys-500B-A40 MoE

复用 5.1 中的 256 个路由专家、Top-16 和共享专家设置。

Dense 层中有 \(M\) 行输入共同复用权重。在均匀路由的理想条件下，每个路由专家平均得到

\[
\mathbb E[M_e]=\frac{16M}{256}=\frac{M}{16}
\]

例如，原始 Batch 为 128 时，每个路由专家平均只有 8 行输入。

这意味着一个看似具有较高 Batch 的整体任务，进入专家计算后，局部权重复用可能仍然较低。

建议在模型结构图上直接画出这个变化。

```mermaid
flowchart TD
    A["128 行输入"] --> B["Dense FFN"]
    A --> C["MoE Router"]
    B --> D["同一组权重复用 128 行"]
    C --> E["256 个路由专家"]
    E --> F["每行选择 16 个专家"]
    F --> G["平均每个专家处理 8 行"]
    C --> H["共享专家处理 128 行"]
```

同时说明，热点专家、权重驻留、路由不均衡和跨设备传输可能改变最终结果。实际芯片映射交给 5.9 展开。

#### 多模态、视频生成与世界模型

建议至少加入三个简短案例。

- **视觉编码器 ViT**。大量 Patch 同时参与矩阵乘法，权重复用较高，需要重新判断近存计算的收益。
- **视频生成 DiT**。空间和时间 Token 共同增加输入行数，多轮去噪又产生跨步权重复用，单步计算强度和跨步权重驻留需要分开分析。
- **流式语音与世界模型**。小时间窗口、历史状态读取、实时动作输出可能带来局部访存压力，适合分析状态位置和计算位置的关系。

这里还可以直接引用 IBM 的真实多模态案例。

[IBM HERMES Figure 5，图像描述模型及其芯片映射](https://arxiv.org/pdf/2212.02872#page=17)

这张图同时包含模型网络结构、硬件映射、任务精度和生成结果。其 CNN 特征提取位于芯片外，LSTM 和输出层映射到存算核心，特别适合解释异构计算边界。[arxiv.org](https://arxiv.org/pdf/2212.02872?utm_source=chatgpt.com)

**我非常建议保留这张图。** 它能够把前面讲的存储器件、计算阵列、芯片互联和模型结构重新连接起来。

### 6.3 存算一体的适用边界

最后通过一篇现代大模型系统论文收尾。

[NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing，ASPLOS 2024](https://arxiv.org/abs/2403.00579)

优先引用：

- [Figure 1，模型计算与异构加速路径](https://arxiv.org/pdf/2403.00579#page=2)
- [Figure 4，不同 Decoder 算子的计算强度](https://arxiv.org/pdf/2403.00579#page=3)
- [Figure 7，NPU-PIM 完整架构](https://arxiv.org/pdf/2403.00579#page=5)

其中 Figure 1 和 Figure 4 适合本节，Figure 7 建议留给 5.9。

NeuPIMs 的价值在于，它展示了同一个 Decoder Block 内部不同算子的计算强度差异，以及 NPU 和 PIM 之间可以采用的异构执行方式。[arxiv.org](https://arxiv.org/pdf/2403.00579?utm_source=chatgpt.com)

这一案例也可以纠正一个容易出现的误解。不能简单地将所有 Decode 计算都交给 PIM。

最终应根据以下条件进行判断。

1. 权重是否能够长期驻留。
2. 权重在一次计算中能够复用多少次。
3. 迁移后减少了哪一级的数据搬运。
4. 输入广播和部分和归约需要多少通信。
5. 存储侧的计算能力是否足够。
6. 数据转换和计算误差是否满足任务要求。

---

# 四、全文图文设计建议

我建议这一节采用 **第三方真实架构图为主、自绘原理图和仿真曲线为辅** 的方式。

优先安排以下 14 张核心图。

| 图号 | 图片内容 | 建议来源 |
|---|---|---|
| 图 1 | 360 MiB 权重的两种计算路径 | 自绘 |
| 图 2 | 不同存储层次的数据访问能耗 | Horowitz / MIT |
| 图 3 | 计算位置与存算架构分类 | 自绘 |
| 图 4 | UPMEM 系统与 DPU 架构 | 原论文 Fig. 1 |
| 图 5 | HBM 与 HBM-PIM 对照 | Samsung 官方 |
| 图 6 | SRAM CIM 与 3D CIM | 后摩官方 |
| 图 7 | 4×4 存储阵列执行矩阵乘法 | 自绘交互 |
| 图 8 | 数字与模拟 SRAM-CIM | SRAM 建模论文 Fig. 3 |
| 图 9 | PCM 存算核心与完整芯片 | IBM Fig. 1 |
| 图 10 | 权重分块与部分和归约 | 自绘 |
| 图 11 | SRAM-CIM 的 MAC 与 ADC | Wang 等 Fig. 2、3 |
| 图 12 | ADC 位宽、量程与误差曲线 | 仿真实验 |
| 图 13 | 权重驻留与计算收益曲线 | 仿真实验 |
| 图 14 | 模型计算图与异构存算映射 | IBM Fig. 5 / NeuPIMs Fig. 1 |

其他原图可以根据篇幅放入正文折叠区域或者扩展阅读。

对于第三方图片，保留出处、原始图号、论文链接及必要的授权信息。厂商原图保持原始结构，解释以中文正文和图注完成。

对于自绘教学图，建议沿用全书白色背景、明亮配色、1.6 左右线宽的 draw.io 风格，保持颜色语义一致。

- 蓝色表示计算单元。
- 绿色表示存储单元。
- 橙色表示数据搬运。
- 紫色表示部分和与归约。
- 红色表示误差、冲突和额外开销。

---

# 五、建议的开篇与结尾

## 开篇

> 在上一节的 NPU 中，矩阵计算阵列通过片上缓冲不断获得输入和权重。只要一块权重能够被足够多的输入复用，从外部存储读取它的代价就可以分摊到大量乘加操作上。
>
> 但在大模型逐 Token 生成时，这个条件并不总能满足。LLMSys-50B 的一个 FFN 上投影需要读取 360 MiB 的 BF16 权重，单请求输入却只有 12 KiB。即使继续增加矩阵计算单元，权重也必须及时到达这些单元，新增的算力才能发挥作用。
>
> 如果让权重保留在原来的位置，把输入送到存储器附近，甚至直接利用存储阵列完成乘加，计算过程会发生什么变化？

## 结尾

> 从 DRAM Bank 附近的处理单元，到直接参与乘加的 SRAM 和非易失存储阵列，存算一体在不同层次上缩短了数据移动的距离。计算位置改变后，芯片能够利用存储内部的并行性，也需要处理输入广播、部分和归约、数据转换和权重更新等新的问题。
>
> 对于同一块权重矩阵，输入行数、驻留时间和计算精度的变化，都可能改变最合适的执行位置。
>
> 在这些技术路线中，数字存算能够利用成熟的数字逻辑完成确定性的算术运算。下一节将进一步拆开 SRAM 存储单元、乘法逻辑和累加结构，观察一块数字存算阵列怎样完成整数与浮点计算。

---

# 六、可以直接交给 Codex 的撰写要求

```markdown
请重新完善 02-Hardware/05-Chips/07-NearMemory 的
reference.md，并根据确认后的 reference 撰写正文。

章节标题保持《5.7 存算一体计算原理》。

一、章节定位

承接 5.1 大模型计算负载、5.2 计算精度、5.3 并行计算与数据流、
5.6 NPU 架构。

本节重点解释存算一体的物理计算原理、计算位置变化、
数据搬运收益和硬件代价。

数字存算的完整电路实现放到 5.8。
大模型存算芯片的整体设计和专家、KV 映射放到 5.9。

二、严格按照以下结构组织

1 从存储墙到存算一体
1.1 计算能力与存储带宽的差距
1.2 数据搬运的时间与能量开销
1.3 从计算中心到存储中心

2 近存计算与存内计算
2.1 存算架构的分类
2.2 DRAM 近存计算
2.3 HBM-PIM 与 Bank 级并行
2.4 从近存计算到存内计算

3 存储阵列的计算原理
3.1 从存储单元到矩阵向量乘法
3.2 数字存算的逻辑运算与累加
3.3 模拟存算的电流与电荷计算
3.4 多比特计算与部分和归约

4 存储介质与存算架构
4.1 SRAM 与 DRAM 存算
4.2 RRAM 与 PCM 存算
4.3 Flash 与三维存算
4.4 存储密度与计算密度

5 存算一体的精度与能效
5.1 数据转换与外围电路
5.2 计算误差与精度恢复
5.3 从阵列能效到系统能效

6 大模型计算中的存算选择
6.1 权重复用与计算强度
6.2 Dense、MoE 与多模态计算
6.3 存算一体的适用边界

三、统一贯穿案例

直接读取全书参考模型配置以及 5.1 已经使用的案例。

LLMSys-50B 使用 K=6144、N=30720 的 FFN 上投影。
BF16 权重 360 MiB。
M=1 时输入 12 KiB，输出 60 KiB。

先用 4×4 矩阵解释存储阵列内部的物理计算，
再扩展到 256×256 逻辑阵列和 2880 个逻辑权重分块。

明确区分逻辑阵列数量和物理阵列数量。

LLMSys-500B-A40 使用 256 个路由专家、Top-16 和共享专家，
分析专家收到的局部输入行数及其对权重复用的影响。

补充 ViT、视频 DiT、流式语音和世界模型的计算特征。

四、图片要求

全文约 12～15 幅图。
优先使用原论文、官方技术文章中的架构图和实测曲线。

重点检查并引入以下来源。

1. UPMEM 原论文 Fig.1、Fig.10
https://arxiv.org/pdf/2105.03814

2. Samsung HBM-PIM 官方架构图
https://semiconductor.samsung.com/news-events/tech-blog/the-industrys-first-hbm-pim/

3. 后摩智能 SRAM CIM 和 3D CIM 官方技术图
https://www.houmoai.com/Technology.html

4. SRAM Analog/Digital CIM 建模论文 Fig.3、Fig.4、Fig.7
https://arxiv.org/pdf/2305.18335

5. IBM HERMES 原论文 Fig.1、Fig.2、Fig.5、
Extended Data Fig.4
https://arxiv.org/pdf/2212.02872

6. SRAM-CIM Macro 原论文 Fig.2、Fig.3、Fig.7
https://arxiv.org/pdf/2307.05944

7. NeuRRAM 原论文
https://www.nature.com/articles/s41586-022-04992-8

8. NeuPIMs 原论文 Fig.1、Fig.4
https://arxiv.org/pdf/2403.00579

第三方硬件架构优先使用原图，不重新绘制厂商内部架构。
核对原图内容、来源、图号与使用许可。
没有公开证据的硬件参数不得自行补全。

自绘图重点用于统一教学案例、矩阵分块、计算机制与数据流。
使用白色背景、明亮配色、1.6 线宽和 LaTeX 公式。

所有图片必须融入对应的小节。
正文必须解释图中的计算单元、数据路径、计算过程与结论。
不能只放图片和图注。

五、仿真实验

全文只安排两个实验，分别嵌入 5.2 和 6.1。

实验一
ADC 位宽、量程与计算误差。
展示误差曲线、部分和分布和量化传输特性。

实验二
权重驻留与存算收益边界。
沿用 5.1 教学芯片参数。
展示 M、权重复用次数与加速比曲线。
明确标识交叉点及其形成原因。

结合前述 LLMSys-5.7.py 进行复现和改进。

所有实验提供可执行脚本、参数、固定随机种子和静态结果图。
电子书支持时增加滑动条和动态变化的矩阵结构图。

禁止用假设数据冒充真实芯片测量结果。
禁止把 Macro TOPS/W 当作系统推理能效。
禁止将数据搬运减少倍数直接等同于性能提升倍数。

六、写作要求

全文以技术原理、真实硬件证据、贯穿模型案例和定量分析组织。

重点讲清楚存储为什么可以参与计算，
计算位置改变后减少了什么，
新增了什么硬件和系统成本，
以及什么条件下存算一体才有收益。

避免论文综述化、厂商产品介绍化和实验报告化。
减少表格，优先使用真实结构图、计算过程图、矩阵映射和曲线。
避免重复介绍 5.8 和 5.9 将要展开的内容。
```
