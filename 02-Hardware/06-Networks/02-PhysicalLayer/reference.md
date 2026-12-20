<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.2 互联物理层与链路互联物理层与链路

我认为最需要调整的，不是继续增加通信领域的术语，而是建立一条从**大模型计算产生的数据，到芯片之间真实的物理信号，再到有效传输性能**的完整技术链路。

具体有五个需要优化的地方：

- **缺少模型数据与物理信号之间的联系。** 读者需要理解一个 Tensor 如何从并行数据变成高速串行电信号。
- **SerDes 的内部硬件架构不够突出。** 应当深入解释发送端、接收端、时钟恢复、信号均衡和并行化恢复。
- **缺少高速互联演进的物理原理。** 为什么从 NRZ 发展到 PAM4，为什么 112G 向 224G 演进越来越困难？
- **缺乏完整的链路性能模型。** 除了带宽，还需要解释延迟、误码、纠错、传输距离和每比特能耗之间的制约关系。
- **过于容易写成通信原理教材。** 需要围绕 AI 芯片、加速卡、超节点及 AI 集群实际使用的高速互联展开，而非泛泛讨论通信理论。

建议保留原标题 **《6.2 互联物理层与链路》**，但重新组织内部结构。

## **二、本节的核心技术主线**

6.1 解决的是大模型系统**为什么需要通信、需要传输什么数据、需要多大的通信带宽**。

6.2 则应该进一步解决：这些通信需求在芯片和物理链路上是怎样实现的。

建议作为 6.2 的开篇技术主线图。中间抽象的是通用功能，具体协议中的子层划分与实现位置并不完全一致。

全节围绕六个问题展开：

1. 芯片内部的并行数据为什么需要转换为串行信号？
2. 一个高速 SerDes 的发送端和接收端如何工作？
3. 一条 Lane 为什么能够达到 100Gbps 乃至 200Gbps？
4. 多条 Lane 如何组成 Link 和 Port？
5. 高速信号在 PCB、背板和铜缆中为什么会发生失真，如何保证数据正确性？
6. 物理层的速率、误码、距离与功耗如何影响大模型的通信性能？

## **三、推荐最终目录**

建议采用六个二级小节，不需要再单独设置实验章节。

```
6.2 互联物理层与链路

1. 从并行数据到高速串行互联
   1.1 芯片并行数据与串行传输
   1.2 PHY 分层与物理数据通路

2. 高速 SerDes 与信号传输
   2.1 SerDes 发送端与接收端
   2.2 NRZ 与 PAM4 信号调制
   2.3 SerDes 速率演进与链路训练

3. 信号完整性与链路可靠性
   3.1 信道损耗、串扰与抖动
   3.2 信号均衡、时钟恢复与眼图
   3.3 BER、FEC、CRC 与 Retry

4. Lane、Link 与端口带宽
   4.1 多 Lane 聚合、对齐与速率转换
   4.2 物理速率与有效带宽
   4.3 PCIe、NVLink、Ethernet 与 InfiniBand

5. 物理传输介质与链路延伸
   5.1 PCB、封装与背板互联
   5.2 DAC、AEC 与光纤连接
   5.3 Redriver、Retimer 与 Gearbox

6. AI 互联链路性能分析
   6.1 带宽、延迟、距离与能耗
   6.2 模型并行结构与物理链路映射
   6.3 链路状态与硬件计数器
```

这里最重要的内容是第 2、3、4 节。这三节应该占据正文的大部分篇幅。

建议各小节内容比重

并行数据与 PHY

12%

SerDes 与信号传输

23%

信号完整性与可靠性

23%

Lane 与链路带宽

20%

物理介质与链路延伸

12%

AI 链路性能分析

10%

# **四、端到端章节写作建议**

## **1. 从并行数据到高速串行互联**

### **1.1 芯片并行数据与串行传输**

这一小节承接第五章 GPU、NPU 和存算一体芯片的硬件架构。

芯片内部通常采用较宽的并行数据通路，而在芯片外部，受限于封装引脚数量、PCB 布线、时钟偏差和信号完整性，需要使用高速串行互联。

建议采用一个具体例子说明：

假设芯片内部总线宽度为 256 bit，每个周期输出一组数据。如果芯片内部总线频率是 1 GHz，那么理论数据速率为 256 Gbps。

芯片对外可以使用多条高速串行 Lane 承载这些并行数据，而不需要对每个数据位都配置一条独立的外部信号线。实际 Lane 数还需要考虑编码开销、协议开销和链路所需的带宽余量。

这张图建议自己绘制，因为需要与上文模型 Tensor 的数据排布保持一致。

这里解释清楚：

- 并行总线与串行链路的区别。
- 同步并行互联中的时钟偏差问题。
- Pin 数量、封装面积和布线成本。
- SerDes 如何通过更高的单 Lane 速率降低外部互联的引脚压力。

不要在此处过多展开 SPI、UART、I²C 等低速通信总线。

### **1.2 PHY 分层与物理数据通路**

建议使用 Ethernet 的 PHY 分层作为具体案例，解释 PCS、PMA、PMD 的功能分工，然后与其他高速互联建立联系。

以现代高速 Ethernet 的功能分层为例。PCIe、NVLink 等协议不能直接套用完全相同的分层名称。

**推荐第三方原图：**

- Ethernet Alliance：[The IEEE 802.3bs 200GbE and 400GbE Architecture](https://ethernetalliance.org/blog/2018/02/13/the-ieee-802-3bs-200gbe-and-400gbe-architecture/?utm_source=chatgpt.com)。
- IEEE 802.3：[800GbE PCS and PMA Baseline Proposals](https://www.ieee802.org/3/df/public/adhoc/logic/22_0623/wang_3df_logic_220623a.pdf?utm_source=chatgpt.com)。

Ethernet Alliance 的资料特别适合解释 PCS、PMA、PMD 的功能分层，以及现代高速 Ethernet 将 FEC 纳入 PCS 的设计原因。

[image](https://www.google.com/s2/favicons?domain=https://ethernetalliance.org\&sz=32)

Ethernet Alliance+1



这里必须强调：**SerDes 是实现物理信号收发的关键硬件，并不等同于整个 PHY，更不等同于整个链路协议。**

## **2. 高速 SerDes 与信号传输**

这是本节最重要的硬件架构知识之一，建议达到第五章 GPU 微架构类似的技术深度。

### **2.1 SerDes 发送端与接收端**

不要只用两个 Serializer 和 Deserializer 方框解释 SerDes，而应深入到内部硬件功能模块。

SerDes 功能示意图。实际实现可以采用不同的模拟前端、采样器、ADC 和 DSP 架构，DFE 与采样判决通常存在反馈关系，不能简单理解为严格串行的独立流水级。

发送端重点说明：

- Parallel Data：接收数字并行数据。
- Serializer：将低速并行数据转换为高速串行数据。
- PLL：生成所需要的发送时钟。
- TX FFE：预补偿信道中的高频损耗。
- Driver：将数据转换成符合电气规范的高速信号。

接收端重点说明：

- Analog Front End：接收已经发生衰减和失真的模拟信号。
- CTLE：连续时间线性均衡，补偿信道的频率响应。
- CDR：从接收数据中恢复采样时钟。
- DFE：利用先前的判决结果消除部分码间干扰。
- Deserializer：恢复芯片内部的并行数据。

对于 112G、224G SerDes，可以进一步引入 ADC-based DSP SerDes 架构，但不必深入 ADC 的晶体管级电路设计。

**推荐第三方架构资料：**

[A 112 Gbps DSP-based PAM4 SerDes receiver with a wide band equalization tuning AFE in 7 nm FinFET](https://images.openai.com/static-rsc-4/eVN3FPH86KHtEFM4IL8YygQRcFMfztsCOD0INoYm5RWKzaP4Hbxr2nUkdkLYhtxrC3YXvLri9dmEP-WDRsCCltbykpdQw_KQNqaME3J-Ws0Qmp5uETv_4vz1_Jp70C00UiumpJ-o3Yxo_EP3uv2jsd3IfqMSO1SR9RQSXx6UzhU?purpose=inline)

**Xilinx：PAM4 Signaling for 56G Serial Interfaces**

[原始 DesignCon 技术演示文稿](https://www.xilinx.com/publications/events/designcon/2016/slides-pam4signalingfor56gserial-zhang-designcon.pdf?utm_source=chatgpt.com)

建议重点参考其中的发送端、接收端、CTLE 和 PAM4 电气特性图。

### **2.2 NRZ 与 PAM4 信号调制**

不能仅仅说 NRZ 有两个电平，PAM4 有四个电平。

应该讲清楚：**在相同符号率和相近信道带宽条件下，为什么 PAM4 可以承载两倍的数据比特数，以及为此付出的代价。**

[Simeon Research (@SimeonResearch\_) on X](https://images.openai.com/static-rsc-4/6dyhGikefKdk0tioQgxgCpr2s4beIQHmyiCpgocdPZ8UqHp4gVXhp0TvlIiO3cc7NqWZ9SIdpiTrsIJS-Qvh64IZkrXACk3s3XntxIgPhTdTCyQLMT9JG9HcDOdtIchxNg-Us4npCG06QFQq0i7N1dWJNSFGCp9UNMaP44rya-4?purpose=inline)

**NRZ：一个眼开口**

[PCIe® Test – Compliance and Debugging Solutions for Electrical (PHY) Layer, CXL® and NVMe™ Testing-Teledyne Lecroy](https://images.openai.com/static-rsc-4/YTbhFhndLOmcgRhylni8WjnWb55nD8vkso0q12npaaKLx6dgfZYr3QsOuvoOyhNDsDYBJ8rrrQ0kC_lvQt8azeJbyPGIE519MwwrdT7t46fiqAPS40EgxvoO-YpfHo38uoqBulpyoWC5wvbQgCziPd6UBy3KqkfFif9_Kni5xi0?purpose=inline)

**PAM4：三个眼开口**

引入基本数学关系：

\\[ R\_{\mathrm{bit}}=R\_{\mathrm{baud}}\log_2 M \\]

其中：

- \\(R\_{\mathrm{baud}}\\)：单位时间内传输的符号数量。
- \\(M\\)：信号电平数量。
- \\(R\_{\mathrm{bit}}\\)：编码开销扣除前的原始比特率。

例如：

| 调制方式 | 符号率     | 原始比特率    |
| ---- | ------- | -------- |
| NRZ  | 25 GBd  | 25 Gbps  |
| PAM4 | 25 GBd  | 50 Gbps  |
| PAM4 | 56 GBd  | 112 Gbps |
| PAM4 | 112 GBd | 224 Gbps |

更重要的是讨论 PAM4 的代价：

- 相同峰峰值摆幅下，相邻电平的间隔更小。
- 接收端需要区分更多判决阈值。
- 对噪声、抖动、非线性失真更加敏感。
- 需要更复杂的均衡和纠错技术。
- 相同 PAM4 调制方式下继续提高符号率，仍然会面临更严重的信道损耗。

### **2.3 SerDes 速率演进与链路训练**

建议将 SerDes 速率演进作为 AI 互联硬件发展的主线之一，而不是列举所有通信标准的历史。

典型 SerDes 速率等级演进示意，并非所有协议统一采用的精确速率。

建议重点引入 **OIF CEI（Common Electrical I/O）** 规范。

OIF 的 CEI-112G 与 CEI-224G 从电气接口角度定义不同传输距离下的信号和信道要求。CEI-224G-MR 和 LR 等规范尤其适合用来解释芯片之间、背板及较长电气链路的设计取舍。

[image](https://www.google.com/s2/favicons?domain=https://www.oiforum.com\&sz=32)

oiforum.com+1



原始资料：

- [OIF Common Electrical I/O 6.0 Implementation Agreement](https://www.oiforum.com/wp-content/uploads/OIF-CEI-06.0.pdf?utm_source=chatgpt.com)
- [OIF CEI 224G MR / LR 技术说明](https://www.oiforum.com/oif-publishes-common-electrical-i-o-cei-6-0-ia-with-new-224g-long-reach-and-medium-reach-specifications/?utm_source=chatgpt.com)

同时增加简短的链路初始化与训练内容：

- 信道检测。
- 速率与链路能力协商（具体机制取决于协议）。
- 发送端均衡参数调整。
- 接收端均衡与时钟恢复。
- Lane 对齐。
- 链路进入正常数据传输状态。

PCIe 的 LTSSM 等协议专属机制留给 6.3，不在本节详细展开。

## **3. 信号完整性与链路可靠性**

这一节非常重要，否则读者虽然知道 SerDes 可以做到 224G，却无法理解高速互联为什么如此困难。

### **3.1 信道损耗、串扰与抖动**

[How to Reduce Insertion Loss in High-Speed PCB Design](https://images.openai.com/static-rsc-4/lRQWl0sFab6LZ0CHl7hibKA8VH8VojQjPMyylzc5PT6SNh1ykwySWpm-otCNSbczD9eiSnmOzpGcWLIUoD1Tf0va91GLVsXG0B52TVO9GvOQtvsKwKmgRYIRcZJOqzOB3_B8SfNE2rei_4uCHFYhnZHOCS-tVPLUhIfho0ztk-M?purpose=inline)

[PPT - Impedance Measurements on a PCB PowerPoint Presentation, free download - ID:3946607](https://images.openai.com/static-rsc-4/p_DXOuxB63I4NojACjgl7vq0zL8VW-_XqlH85OP99kkTjyd7OlPbr6SvuCyLUPJQq_kK-JBdG3zOssZ5cObf2z2H9iqpiHJ7Wd6jZnKB0vgPsKZubLRR8zFj9v_G07H_0_Fp0DvQKJFMCE2Ow6VYpAvtSPUZOsJh3BvyzJC-P-U?purpose=inline)

[Cracking the Code: Pad-to-Pad Spacing for High-Speed Signal Integrity](https://images.openai.com/static-rsc-4/qRCO1N1c8rsHhSdlft34LO6nerYuoDiK7Qmk8eUHHotJ-0uwqaL9uxxWZy3mJ46OJJiKe-Wp1n76ClVNTR6NW4_rSATejTnpnlqVIefW8sAyUDiMHRIpizEKbxYpzQHsVYQ7seCD1YSf_UGxkYrcozq56LaiM4O5n_0uNeUE82w?purpose=inline)

11

建议重点介绍四种物理现象：

- 插入损耗（Insertion Loss）。
- 反射与回波损耗（Return Loss）。
- 码间干扰（ISI）。
- 串扰、噪声和时钟抖动。

不必从麦克斯韦方程开始推导，而应该从 AI 芯片 PCB 的实际布线出发。

例如，以一个 GPU 或 AI 加速卡到交换芯片的物理通路为案例，解释高速信号为什么会经过：

```
Die → 封装基板 → BGA → PCB 走线
    → Via → Connector → 线缆或背板
    → Connector → PCB → 接收芯片
```

每一个结构都可能带来额外损耗或阻抗不连续。

需要解释 S 参数的工程意义，特别是 \\(S\_{21}\\) 与 \\(S\_{11}\\)，但不需要展开完整的射频网络理论。

### **3.2 信号均衡、时钟恢复与眼图**

这一小节一定要图文并茂。

[Eye diagram and Bit error rate](https://images.openai.com/static-rsc-4/Ddz5UOF0A54FXFaVgGrrhUrTnB2A05-SvLPwICsSuK1q858k_juD-b92VQer_Spd2O8mzG-xVW71O4NK1rRMIbBMpT5fJNTZmvHFJpaRRu4pRpRrhlL26PPW6Z004vdso6xUZ3FDtZo3hez-eEyMKKX7t9fKMzI0oY2Il9RYlMw?purpose=inline)

发送端眼图

具有一定的时间和电压裕量。

[Test Happens - Teledyne LeCroy Blog: Rise-Time Degradation and ISI Jitter](https://images.openai.com/static-rsc-4/VNS0-RnIqMAwA5GTDwWEFKTo9LY4Kx2sCiRrqQx6GeRY9PUuyJidPobwrqCfof5GkWMmVTnASYe_ojFszGvoKkClLssZDxtixEHg8sD3h1WxyvanS3DGJTLzu_T0RBPAaraEVkErAAuFnAAtmFPMT7lEjBV3AzYa7LN5rdYM-_s?purpose=inline)

信道损耗后

码间干扰导致眼开口减小。

[224Gbps(PAM4)差動伝送ケーブル用コネクタ「HSPシリーズ」開発のお知らせ｜ケル株式会社](https://images.openai.com/static-rsc-4/zZQIyLYlrXw6ckPgF-l0pWDwitkelAd7Vge8Ncma47xx1FlFAwJrooC7jiBJD2m2tqr6PMSxYtxtt3MKFm3rchFFe5JuHlQPcC7MI-UYCrFGVGgSHz91CwBSvQqgV-dyelIJOxE_dIeUD7Q4Ht5Ve316KwKoxdDP6sBccCZAGRM?purpose=inline)

接收端均衡后

采样与判决裕量得到改善。

这三个图在这里仅作视觉示意。正式文章最好采用同一份技术资料或同一仿真生成的三幅图，以保证相同的信号速率、信道和坐标范围，不能把三份不同来源的眼图直接当作对照实验。

原理需要回答：

- FFE 为什么需要预补偿？
- CTLE 为什么能够改善接收信号的高频分量？
- DFE 为什么可以消除部分码间干扰？
- CDR 为什么能够恢复采样时钟？
- 均衡为什么不能无限补偿信道损耗？

推荐参考 [Texas Instruments：Redrivers, Retimers and Active Switches Overview](https://www.ti.com/content/dam/videos/external-videos/en-us/8/3816841626001/6260458716001.mp4/subassets/redriver_and_retimer_for_10gbe_and_beyond_1.pdf?utm_source=chatgpt.com)，其中第 4 页具有原始信号处理框图与眼图。

[image](https://www.google.com/s2/favicons?domain=https://www.ti.com\&sz=32)

ti.com



这里融入本节第一个仿真，具体方案见后面。

### **3.3 BER、FEC、CRC 与 Retry**

当前大纲将这四种知识点放在一起是合理的，但必须建立清晰的因果关系。

以采用 FEC、CRC 和链路 Retry 的实现为例。是否进行自动重传，以及重传所处的协议层，取决于具体互联协议。

需要明确区分：

- BER：表示传输中的错误比特率。
- FEC：使用冗余编码纠正一定数量或特定模式的错误。
- CRC：检测数据完整性问题，本身不是纠错机制。
- Retry：在协议支持的情况下重新发送错误数据。

还需要区分 Pre-FEC BER、Post-FEC BER 和不可纠正错误。

例如，假设链路原始比特率为 800 Gbps，Pre-FEC BER 为 \\(10^{-6}\\)，那么平均每秒产生的原始错误比特数约为：

\\[ 8\times10^{11}\times10^{-6} =8\times10^5 \\]

这个例子可以直观说明高速链路为什么需要硬件纠错。

但必须说明，这并不意味着应用程序每秒会收到 80 万个错误比特，因为其中很多错误可能已被 FEC 纠正，实际残余错误率还取决于编码及误码分布。

建议重点引入 PCIe 6.0 原始 FLIT 结构。

**PCIe 6.0 的 256 Byte FLIT**

依据 PCI-SIG 公布的 FLIT 格式示意绘制，236 Byte TLP 区域并非全部为应用数据，还包含 TLP 自身的协议开销。

PCI-SIG 在 PCIe 6.0 规范中采用了 PAM4、低延迟 FEC、CRC 与 FLIT 机制，是解释物理信号变化如何推动链路协议变化的非常好的工程案例。

[image](https://www.google.com/s2/favicons?domain=https://pcisig.com\&sz=32)

PCI-SIG+1



**推荐原始图：**

- [PCI-SIG：PCIe 6.0 Webinar，PDF 第 15 页](https://pcisig.com/sites/default/files/files/PCIe%206.0%20Webinar_Final_.pdf?utm_source=chatgpt.com)
- [PCIe 6.0 FEC、CRC 与 Retry 原理](https://pcisig.com/blog/pcie%C2%AE-60-specification-webinar-qa-error-detection-and-correction-fec?utm_source=chatgpt.com)

正文应优先使用 PCI-SIG 的原始 FLIT 与多 Lane 布局图。

## **4. Lane、Link 与端口带宽**

这是大模型系统工程师最需要理解的部分之一。

目前很多技术文章直接列出 PCIe、NVLink、Ethernet 和 InfiniBand 的带宽，却没有解释这些带宽数字究竟是怎么得到的。

### **4.1 多 Lane 聚合、对齐与速率转换**

需要区分以下概念：

- Lane：基本的并行链路组织单位，其物理含义需结合具体协议。
- Link：由一条或多条 Lane 形成的连接。
- Port：设备对外提供的通信接口。
- Logical Lane：PCS 等子层中的逻辑数据分发单位。
- Physical Lane：实际的电气或光信号通道。

尤其需要说明，**逻辑 Lane、芯片 SerDes Lane、模块电气 Lane 和光学通道数并不总是一一对应**。

多个 Lane 之间还需要进行数据分发、对齐与 Deskew。

建议配一张图，显示连续数据块分发到多个 Lane，由于传播和处理延迟存在差异，到达接收端后再经过 Deskew Buffer 恢复原来的数据顺序。

### **4.2 物理速率与有效带宽**

建议全节统一以下计算口径：

\\[ B\_{\mathrm{raw}}= N\_{\mathrm{lane}}R\_{\mathrm{baud}}\log_2 M \\]

\\[ B\_{\mathrm{payload}}= \frac{B\_{\mathrm{raw}}}{8} \eta\_{\mathrm{coding}} \eta\_{\mathrm{FEC}} \eta\_{\mathrm{protocol}} \eta\_{\mathrm{util}} \\]

其中效率因子必须按照实际协议定义，不能重复扣除已经包含在标称速率中的开销。

对于不同协议，可以采用下列三个例子。

**案例一：PCIe 5.0 x16**

\\[ B=\frac{16\times32\times128}{8\times130} \approx63.0\ \mathrm{GB/s} \\]

这是扣除 128b/130b 编码开销后的单方向速率上限，尚未扣除实际事务协议开销。

**案例二：PCIe 6.0 x16**

\\[ B\_{\mathrm{raw}}=\frac{16\times64}{8} =128\ \mathrm{GB/s} \\]

单方向原始速率为 128 GB/s，双方向合计为 256 GB/s。

基于 FLIT 中 236 Byte 的 TLP 区域：

\\[ B\_{\mathrm{TLP,max}}= 128\times\frac{236}{256} =118\ \mathrm{GB/s} \\]

这里的 118 GB/s 是 TLP 区域的理论速率上限，不是模型 Tensor 的实测吞吐量。

[image](https://www.google.com/s2/favicons?domain=https://pcisig.com\&sz=32)

PCI-SIG+1



**案例三：800GbE**

以采用 8 条 106.25 Gbps 物理 Lane 和 RS(544,514) FEC 的结构为例：

\\[ B\_{\mathrm{raw}}=8\times106.25=850\ \mathrm{Gbps} \\]

\\[ 850\times\frac{256}{257}\times\frac{514}{544} =800\ \mathrm{Gbps} \\]

对应的 800GbE 标称速率是 100 GB/s，但仍不等于 RDMA 或应用层的有效数据吞吐量。

IEEE 802.3 的 800GbE PCS/PMA 提案中给出了这一类编码、FEC 和多 Lane 分发结构。

[image](https://www.google.com/s2/favicons?domain=https://www.ieee802.org\&sz=32)

ieee802.org



建议将这些计算转化为一个可交互的教学示例。

## **物理链路带宽计算器**

Lane 数量

14816

单 Lane 符号率

**53.125 GBd**

信号调制

NRZPAM4

综合链路效率

**94.1%**

原始单向比特率

# **850.0**

Gbps

有效单向带宽

# **100.00**

GB/s

有效数据比例综合开销 5.9%

抽象链路速率模型，用于展示 Lane 数量、符号率、调制方式和开销的关系，不代表任意参数组合均为可实现的实际硬件规范。

### **4.3 PCIe、NVLink、Ethernet 与 InfiniBand**

这里不需要详细介绍四种协议的完整架构，而是通过实际产品来说明 Lane、Link 与 Port 的区别。

[想像以上に冷える大型3連ファンクーラーの「MSI GeForce RTX 5070 Ti 16G GAMING TRIO OC PLUS」 - AKIBA PC Hotline!\[Sponsored\]](https://images.openai.com/static-rsc-4/EVb39avUgAeeBui8CGfzKFN8eaag6DoTy45g6JFwE3oE3E6qEFcdT4GsvnC7goaZKDyu2Y79kqWz3trIzg3BJQcNPgeAATiHT0aW1LL7WucZzRX01WA_7r6nAp-D9aSB4nUOxl2EYQEdWvKFM3UGrGiehtlvHUjAaCB86dAQV9g?purpose=inline)

**PCIe x16**

重点说明 Lane 数与链路宽度。

[Серверы Nvidia GB200 NVL72 пока не справляются с обучением передовых ИИ — SemiAnalysis / Хабр](https://images.openai.com/static-rsc-4/VG8Vs3dj_lNHqAUz8-vlYmoKrxGkwIhw8LW_gZmvNeHLCR7EkWyNyLu1T1WFemEe66svDo4yLnZ9u_ymjQtndtVaIPebxnO_EFZEUZWDvDCcVvJR2pLWlh-NSLonwuHRKo08oWQyshquTFwmqm4uY2KYmgvcIg-lniqxfeGiYrM?purpose=inline)

**NVLink**

重点说明多条 Link 聚合成 GPU 总互联带宽。

[Edgecore AS800-64O Switch | ASA Computers](https://images.openai.com/static-rsc-4/FiUINqUaFzKsn6qs7IgyiyehrOnQBN0av1uNe84_Zg7x7z6D95HqFFO6d7rlGJMue-QZpFBP-_J6VhgXmpYqJrD1POtgOZ92hd5pKb5wPu3b2V3HWMwAWpqCodUYmVpQ7OvdLKkgytMUmnUlDoz-n2fpXZ5SPPkXebTHLLamx48?purpose=inline)

**Ethernet**

重点说明端口标称速率与电气 Lane。

[NVIDIA Networking Buyers Guide | Scan UK | SCAN UK](https://images.openai.com/static-rsc-4/_HZu6i0dRzM6fRzOlNDOMr6utGTi8zpEUzBsU-lrapOEG_iXJhkA_FO7kkNgQlk57t91W3Jl2UemB2FZ4UEONkQdD6il-APYcNYSyg4Qa6T9Ngm9INjwkTRrtoy-rwE_si5z68DlZYMCRdv96Qi_7c96L9ZRoK9W03SCd527Po4?purpose=inline)

**InfiniBand**

重点说明端口速率与多 Lane 组织形式。

只保留一张精简的对照表即可。

| 互联技术           | 带宽实例           | 单向带宽口径         |
| -------------- | -------------- | -------------- |
| PCIe 5.0       | x16            | 约 63 GB/s，扣除编码 |
| PCIe 6.0       | x16            | 128 GB/s，原始    |
| NVLink 5       | 单 GPU 18 Links | 900 GB/s，厂商标称  |
| 800GbE         | 单 800G 端口      | 100 GB/s，标称    |
| InfiniBand XDR | 单 800G 端口      | 100 GB/s，标称    |

NVIDIA Blackwell 的官方技术白皮书给出了第五代 NVLink 每 GPU 18 条 Link、双向合计 1.8 TB/s 的带宽组成。NVIDIA XDR InfiniBand 官方文档则可以作为 800G 端口的具体案例。

[image](https://www.google.com/s2/favicons?domain=https://resources.nvidia.com\&sz=32)

resources.nvidia.com+1



这张表不是应用性能排名，不能直接用带宽数值判断哪个协议更适合训练或推理。

## **5. 物理传输介质与链路延伸**

### **5.1 PCB、封装与背板互联**

建议以实际 AI 服务器以及超节点的物理结构为主，而不是简单罗列传输介质。

[NVIDIA HGX H100 8-GPU Platform | AI & HPC Acceleration](https://images.openai.com/static-rsc-4/BtRmNF-pMhR5CvLkhBPcF_ZDOZSBXTFyE1R0dMxSFtFX6qkqcrgzQBrFVzmFybhkn4C8M-nfwyvz_DwhGHTY5JcZTyAVYPCUlTIj6IS-PjCjNrh5doH2kkZ541kV1I4thy9cdlOOLidraBJCWSl1Ov4FDNT1hdQwCEWCtfOQ_Z0?purpose=inline)

[Серверы Nvidia GB200 NVL72 пока не справляются с обучением передовых ИИ — SemiAnalysis / Хабр](https://images.openai.com/static-rsc-4/VG8Vs3dj_lNHqAUz8-vlYmoKrxGkwIhw8LW_gZmvNeHLCR7EkWyNyLu1T1WFemEe66svDo4yLnZ9u_ymjQtndtVaIPebxnO_EFZEUZWDvDCcVvJR2pLWlh-NSLonwuHRKo08oWQyshquTFwmqm4uY2KYmgvcIg-lniqxfeGiYrM?purpose=inline)

[Paladin® HD2 224 Gb/s Backplane Cable | Backplane Cable | Amphenol](https://images.openai.com/static-rsc-4/nGLs08Nbza3Vz4rrEG5WvKUOX__XxbO-pJ-KFN3dJUwTX2YnEm2ui2BJ3Fpy9Tx_DohQKOiBP2aRpcN3ShZZQR0Uu3VjlUWJku07uMmccCE13uTAqMfVPyBD8ntBLtN2l0h84eD89h2xAdWNZpDe2VO62NO1MxPGsF-MMVRIvZw?purpose=inline)

12

结合实物说明：

- 板内 Chip-to-Chip 通信。
- 加速卡到主板或交换芯片。
- Compute Tray 与 Switch Tray 连接。
- 通过铜缆实现机柜内部 Scale-Up 互联。
- 更长距离通过光纤实现互联。

建议引入真实的 NVIDIA NVL72 硬件通路作为一个案例，而不要重复第五章整张 GPU 宏架构图。

[NVIDIA GB200 NVL72 Reference Architecture](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components?utm_source=chatgpt.com) 对于这一小节有很高的参考价值。

### **5.2 DAC、AEC 与光纤连接**

[NVIDIA/Mellanox MCP4Y10-N001-FLT Compatible 1m (3ft) 800G OSFP InfiniBand NDR Passive Direct Attach Copper Cable DAC ｜NADDOD](https://images.openai.com/static-rsc-4/aX_6BeRGQjbrasSrMw_AuuMhJ5bFvGUFgEGFa62eU8x2A9HA9BDK4PNhRo02eJf4JtwqEtwMYGFR1vOIxUYj9qn2Pxg-ldet2VbRxSFqBTLU_-jlze4CjSJSYcVsQ8oDQmOouNoktJNqwyVP3GY5dKJq7qx7Pcoww4DU66rQyRs?purpose=inline)

**DAC**

无源铜缆。

[Credo’s HiWire™ 800G AEC Cables - BREAKOUT » Open Compute Project](https://images.openai.com/static-rsc-4/aONJijcRER7-qLJUYzKRV7RdfdtSrflasJE7IpSrTJEhqm_K2cc2n3mjb-5OktPkbjGZGB8HXQQ33UpjYOToMugFLfKGMEOkXkhVsBo38OgVOenGs-1AlG0lRmi12Fknga8JPnaryX_d-iS5flVT_SD84s6inPwn6d-E0YXSxdo?purpose=inline)

**AEC**

使用主动信号处理延伸电气链路。

[InnoLight Technology: 800G OSFP112 LRO AOC | Lightwave Online](https://images.openai.com/static-rsc-4/ecpSjCbcGydBPYoJA7h2owOeZ4azfheDPxWDX_VcgftK_j0YoaaIVweuAAvX1OoNkIVXxKjiLR_DBYmE3FJQwIijmgheQgs2UQKA9ldtjuYYW0vyGs7s63Tals24_o7xZS4wFK0jUYINgEhiDQrIjtwiIRbH3Yor6EcWJq-UstA?purpose=inline)

**光互联**

电光转换后通过光纤传输。

不同介质的对比，建议围绕以下核心变量：

- 传输距离。
- 支持的 Lane 速率。
- 功耗与散热。
- 延迟。
- 带宽密度。
- 布线与维护复杂度。

不要使用绝对化的“铜缆只能传输几米”“光纤一定更低功耗”等结论。必须结合具体速率、线规、信道预算与模块类型。

例如 NVIDIA 的特定高速 DAC 产品指导文档给出了 0.5–2 米直连铜缆、部分分接线缆达到 3 米的产品实例。它适合作为工程案例，但不能当作所有 DAC 的统一距离上限。

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

docs.nvidia.com



### **5.3 Redriver、Retimer 与 Gearbox**

这部分当前大纲需要增强，因为这三种硬件在高速互联中非常重要，也容易被混淆。

推荐通过 TI 的原始框图解释 Redriver 与 Retimer 的区别：

- [TI：PCIe Signal Conditioning Solutions](https://www.ti.com/lit/ml/slyp867/slyp867.pdf?utm_source=chatgpt.com) 第 5 页。
- [TI：Retimer Functions in PCIe](https://www.ti.com/content/dam/videos/external-videos/en-us/9/3816841626001/6306852224112.mp4/subassets/retimer_functions_in_pcie_-_slides.pdf?utm_source=chatgpt.com) 第 2 页。

这些资料直接展示了均衡、CDR、驱动器等内部结构。

[image](https://www.google.com/s2/favicons?domain=https://www.ti.com\&sz=32)

ti.com+1



Gearbox 应该结合 400G、800G、1.6T 的链路组织进行说明。

例如：

\\[ 8\times100\ \mathrm{Gbps} \longleftrightarrow 4\times200\ \mathrm{Gbps} \\]

在相同标称总速率下，物理通道数量和单通道速率发生变化。

此处不需要深入光模块 DSP、激光器、调制器、CPO、OCS 等技术，留给 6.11。

## **6. AI 互联链路性能分析**

前面已经详细介绍了物理原理，最后一节应该重新回到 LLMSys 的大模型系统性能。

### **6.1 带宽、延迟、距离与能耗**

链路传输时间可以简化为：

\\[ T\_{\mathrm{link}}= T\_{\mathrm{fixed}}+ \frac{S}{B\_{\mathrm{eff}}}+ \frac{d}{v}+ T\_{\mathrm{retry}} \\]

其中固定延迟包含模型所需考虑的编码、纠错、SerDes、Retimer 等处理延迟，应避免对可流水化的处理过程重复计时。

还可以引入每比特传输能耗：

\\[ E\_{\mathrm{comm}}=N\_{\mathrm{bits}}\cdot e\_{\mathrm{bit}} \\]

\\[ P\_{\mathrm{comm}}=R\_{\mathrm{bit}}\cdot e\_{\mathrm{bit}} \\]

需要强调，每比特能耗是 AI 硬件非常重要的指标。

当 GPU、NPU 的计算能力快速增长，而模型并行通信需要越来越大的带宽时，SerDes 本身也可能成为不可忽略的芯片面积与功耗开销。

### **6.2 模型并行结构与物理链路映射**

这里需要延续 6.1 的统一参考模型：

- LLMSys-50B Dense。
- LLMSys-500B-A40 MoE。

重点不是重新讨论模型参数量或计算过程，而是将模型通信数据与物理链路真正对应起来。

模型并行分片与物理 Lane 不存在固定的一一映射关系。模型消息需要经过链路调度和数据分发后，由底层物理通道承载。

不同模型需要说明不同的通信数据来源，但不能因此再写成一遍模型通信章节：

- Dense、ViT、DiT：张量并行中的中间 Activation。
- MoE：专家分发与聚合过程中传输的 Token。
- 视频生成与世界模型：潜空间表示、时空 Token 的分片数据。
- Prefill/Decode 分离：跨设备传输的 KV Cache。

重点讨论物理链路如何承载这些不同规模、不同频率的通信请求。

### **6.3 链路状态与硬件计数器**

保留你目前 reference 中的 Linux ethtool 资料，但是建议将其升级为一套简洁的链路性能诊断思路：

1. 确认实际链路速率与宽度。
2. 确认链路是否降速或降宽。
3. 查看 FEC 已纠正与不可纠正错误。
4. 查看 CRC 错误、链路重传等协议支持的计数器。
5. 检查实际传输字节数与链路利用率。
6. 区分信号质量问题、流量不足和上层拥塞。

官方资料：[Linux ethtool netlink interface](https://docs.kernel.org/networking/ethtool-netlink.html?utm_source=chatgpt.com)。其中包含 FEC 已纠正数据块等统计接口。

[image](https://www.google.com/s2/favicons?domain=https://docs.kernel.org\&sz=32)

The Linux Kernel documentation



不同厂商和协议的计数器定义可能存在差异，不能把所有计数器都当成标准化的通用指标。

# **五、仿真设计：不止是数据和曲线**

我建议本节只保留 **两个核心仿真实验**，分别融入 3.2 和 6.2，不再专门设置实验章节。

但每个实验都应具有三类可视化：**硬件或模型结构、数据流动过程、性能变化结果**。

## **实验一：SerDes 信号传输与均衡**

**放置位置：3.2 信号均衡、时钟恢复与眼图。**

这个实验应该能够直观展示 NRZ 和 PAM4 信号经过不同信道后，硬件结构为什么需要发生变化。

仿真不仅改变信道参数，还应同步改变发送端和接收端的功能结构。

建议使用 Python + NumPy + SciPy 实现简化数字基带仿真。

### **仿真内容**

- 使用相同随机数据生成 NRZ 和 PAM4 符号序列。
- 通过低通滤波器或经过明确说明的简化信道冲激响应模拟信道损耗和 ISI。
- 注入噪声与采样抖动。
- 分别增加 TX FFE、CTLE 或 DFE。
- 将 Retimer 建模为分段接收判决与重新发送，不是简单的增益放大器。
- 统计符号判决和比特错误。

### **必须输出的可视化**

1\. **可变化的 SerDes 结构图**

&#x20;  根据不同实验方案，分别高亮 TX FFE、CTLE、DFE、Retimer 等模块。

2\. **连续信号变化图**

&#x20;  并行比特数据、调制后的符号、通过物理信道后的波形、均衡后的波形。

3\. **眼图对比**

&#x20;  使用同一组实验数据和坐标尺度，展示信道损伤前后以及均衡后的信号变化。

4\. **错误判决可视化**

&#x20;  在原始比特和接收比特矩阵中标出错误比特的位置。

5\. **BER 与信噪比曲线**

&#x20;  比较 NRZ、PAM4、均衡前与均衡后的 BER。

这里有一个重要限制：**不能将简化 Python 信道仿真伪装成真实 112G/224G SerDes 的标准合规仿真**。除非获得实际 S 参数、真实器件模型和测量数据，否则它只能作为物理机制的教学实验。

## **实验二：大模型并行结构与物理链路性能**

**放置位置：6.2 模型并行结构与物理链路映射。**

这一实验是避免整篇文章变成通信教材的关键。

不仅需要展示带宽变化后的传输时间曲线，还需要展示模型本身如何分片、数据怎样从计算节点流向物理通信通道。

建议采用 LLMSys-500B-A40 MoE 的一个 MoE Layer 作为主要案例，同时采用 Dense TP 作为对照。

### **MoE 模型部署结构与通信数据可视化**

说明专家部署变化怎样影响跨设备通信。这里为机制示意，并非声称完整的 500B MoE 模型可以集中部署在单张 GPU 上；正式实验需遵守参考模型的显存容量和专家部署约束。

具体实验应分为两组变量。

**第一组：模型并行结构**

- TP 或 EP 的并行规模。
- Expert 在不同计算芯片上的分布。
- Token Routing 与远端 Token 比例。
- 单次通信数据量和传输频率。

**第二组：物理链路结构**

- 物理 Lane 数量。
- 单 Lane 速率。
- 链路有效带宽。
- 固定延迟与链路传输距离。
- 链路降速或降宽的影响。

首先固定模型结构考察物理链路变化，再固定物理链路考察模型并行结构变化。不要同时改变所有条件，导致实验无法解释性能变化的具体原因。

### **建议制作的交互式仿真**

可以让读者选择并行结构、通信数据大小和物理链路速率，实时观察物理链路的活跃 Lane、数据序列化过程以及传输时间变化。

下面是一个可进一步扩展的交互原型：

## **模型通信与物理链路仿真**

Dense TPMoE EPKV Cache 迁移

有效 Lane 数量

×4×8×16

单 Lane 净速率

50G100G200G

单次通信数据量

64 KiB1 MiB4 MiB16 MiB

链路单向净带宽

# **100**

GB/s

消息序列化时间

# **41.943**

μs

这是固定消息大小的教学模型。切换工作负载改变逻辑结构示意，正式实验应根据参考模型计算消息大小、远端流量和通信次数。未包含交换拥塞、集合通信算法、传播延迟和重传。

最终正式实验还需要输出：

- 模型分片结构图。
- Expert Token 路由热力图。
- Tensor 数据块到物理 Lane 的分发动画。
- Lane 链路降宽前后的硬件结构对比图。
- 通信与计算时间线。
- 传输时间随消息大小、Lane 数量变化的曲线。

建议使用 HTML 交互式仿真作为正文补充，同时导出关键状态的静态图片，使电子书即使不运行交互组件，仍然能够完整解释技术原理。

# **六、推荐优先引用的第三方原始图**

我建议这一节的图片主要来自工程标准、芯片公司技术资料和真实硬件产品，而不是全部由 Codex 自行绘制。

## **1. PHY 分层架构**

[The IEEE 802.3bs 200GbE and 400GbE Architecture - Ethernet Alliance](https://images.openai.com/static-rsc-4/om96NCl2nzO31NX-ou3j8k11P0UwRJzjbAJVDCKJu9kzJUTkx9PcLxzaRleryXS6cBO3QuyP0g5lRvA4PuQI20SQ5Hpv0EYesmM0VNQ9sCPlCJePJXC652Jl0KwAnGjtAkak3y975cEfsBsLc1D-k5A2F9Ur7nGtwv0yPQZeiy4?purpose=inline)

**IEEE / Ethernet Alliance**

用于理解 PCS、PMA、PMD 分层，FEC 位置与多 Lane 分发。

[200GbE and 400GbE Architecture 原始文章](https://ethernetalliance.org/blog/2018/02/13/the-ieee-802-3bs-200gbe-and-400gbe-architecture/?utm_source=chatgpt.com)

## **2. PAM4 与 SerDes**

[56Gbps PAM-4/NRZ Receiver RX56-PAM4 RX56-PAM4 MidasMicro | シンクランド株式会社](https://images.openai.com/static-rsc-4/PAiYtpThgSQ3p2J14vau-o8QXZiAyrZRu-Pp8LMBUq0K3edaa9YYUcgdCulm-_D3ziAlsTQ7MjB25NdsmCYAuFTKL3URO3Z5QB1noS-giM1wCwKLhFiEEv48D-uLZih1MdUipbk_VrtmY18dCwf3E5CVTFJvUVGVu8W9uZRrYiA?purpose=inline)

**Xilinx DesignCon**

用于解释 PAM4 接收机和 CTLE、DFE。

[PAM4 Signaling for 56G Serial Interfaces](https://www.xilinx.com/publications/events/designcon/2016/slides-pam4signalingfor56gserial-zhang-designcon.pdf?utm_source=chatgpt.com)

## **3. Retimer 与 Redriver**

[\[IF\]リドライバ(Redriver)、リタイマ(Retimer)、リピータ(Repeater) ICの違いと構造 - 映像と回路](https://images.openai.com/static-rsc-4/S1f1XdwD_Ku_SaHi6JhNfaXeurRXulE_S45QkssC9bwy3beeViJSA5G4WoACL4rukIsowUm-2gjLgUdlgWjT7EveJ0EM8kPQloCg2d42vrm5QL5h6pfLPvry2rLAHqGApEyBDkzLBWYKpNvM40Wa2OFYO_S28h8lrQSi32Mhwq4?purpose=inline)

**Texas Instruments**

用于说明均衡、重新定时和链路延伸。

[PCIe Signal Conditioning Solutions](https://www.ti.com/lit/ml/slyp867/slyp867.pdf?utm_source=chatgpt.com)

## **4. FEC、CRC 与 FLIT**

[What’s the Difference Going from PCIe 3.0 to PCIe 6.0? | Electronic Design](https://images.openai.com/static-rsc-4/oqImxFl3-ptDpP9bmQu4funkOaz-8FqmPMIaIoQNbLmkwB_8Nop7kCXDbwmv6FEXjh0x-f_7lb10g2YLkwjTHHtZW0P3dZ8pabydAcCWOVaSmUxG7gw0L_2E26cwu-7nih_Po1vQXWNdowNjS0Hk5XUGbftgN9uM6XKE797N4FI?purpose=inline)

**PCI-SIG**

用于解释 FEC 在 FLIT 中的实际位置以及数据如何映射到多个 Lane。

[PCIe 6.0 Specification Webinar](https://pcisig.com/sites/default/files/files/PCIe%206.0%20Webinar_Final_.pdf?utm_source=chatgpt.com)

## **5. 800G PCS 与 Lane 组织**

[Hyperscalers Set The Pace For 800G Ethernet](https://images.openai.com/static-rsc-4/dUBPPkyQ86Ncsk7DrnnxDKggxrNPAZFLo67F-XDs-bxmgJS5b41P8n3qGx2uovJOIl-ZC8Me25V0HgbSH4BC9mzUIqwqgBgsKK_mTzHO8zeqEnAz7uEpIm6TmybQYZMp4CpC8yTg1f-iMUEoEJJDbREZ_dy2BNwHG_2lP0bhYuY?purpose=inline)

**IEEE 802.3**

用于解释 800G 的编码、FEC、逻辑 Lane 和数据分发。

[800GbE PCS and PMA Baseline Proposals](https://www.ieee802.org/3/df/public/adhoc/logic/22_0623/wang_3df_logic_220623a.pdf?utm_source=chatgpt.com)

## **6. 224G SerDes 与电气信道距离**

[TEF 2025｜OIF：448G以太网高速铜/光互连技术的演进与挑战(Broadcom/Altera/Ranovus/Keysight)-腾讯云开发者社区-腾讯云](https://images.openai.com/static-rsc-4/coXOop1XWnmpqVxr80ErvbBNT6byXMRlM5zZPVPdy622LevilKrbQtNPMdr8tQR2k1a5CPr7ofxONoFYh-QRMzpMVu3e_ZGrzarjmRg7a0C0I8ni-IIqVp71iopXlNxZbDtl5nF9WqYLUmuDADBAIxNYK5wfW8JFG_ZcLjTEtx0?purpose=inline)

**OIF CEI**

用于解释不同电气链路距离的物理限制，特别是 112G 到 224G 的发展。

[OIF CEI 6.0 Implementation Agreement](https://www.oiforum.com/wp-content/uploads/OIF-CEI-06.0.pdf?utm_source=chatgpt.com)

## **7. AI 超节点实际物理连接**

[Серверы Nvidia GB200 NVL72 пока не справляются с обучением передовых ИИ — SemiAnalysis / Хабр](https://images.openai.com/static-rsc-4/VG8Vs3dj_lNHqAUz8-vlYmoKrxGkwIhw8LW_gZmvNeHLCR7EkWyNyLu1T1WFemEe66svDo4yLnZ9u_ymjQtndtVaIPebxnO_EFZEUZWDvDCcVvJR2pLWlh-NSLonwuHRKo08oWQyshquTFwmqm4uY2KYmgvcIg-lniqxfeGiYrM?purpose=inline)

**NVIDIA GB200 NVL72**

用于展示 PCB、连接器、铜缆、Compute Tray 和 Switch Tray 形成的实际互联。

[GB200 NVL72 Reference Architecture](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components?utm_source=chatgpt.com)

以上预览图片用于帮助选择素材，正式写作以链接中的原始图为准。建议检查具体图号、版本和转载许可，IEEE 提案也不能直接标注为最终标准。

# **七、控制与后续章节的内容边界**

这点比较重要，否则 6.2 很容易写得过长，提前消耗后面十节的核心内容。

| 6.2 保留              | 留给后续章节                      |
| ------------------- | --------------------------- |
| PCIe Lane、FLIT、FEC  | PCIe、CXL 协议与事务架构            |
| NVLink 的物理 Link 和速率 | NVLink、NVSwitch、Scale-Up 架构 |
| 通用链路训练、均衡机制         | 具体互联协议的状态机                  |
| Ethernet、IB 端口速率    | Ethernet、IB 网络协议及交换架构       |
| 铜缆、PCB、光纤作为传输介质     | 光模块、CPO、光交换                 |
| 物理链路的延迟与带宽          | 网络拓扑、拥塞、集合通信性能              |
| 通用高速电气接口规范          | SUE、UB、OISA、UALink 协议架构     |

6.2 不需要系统展开 RoCE、RDMA、PFC、ECN、路由、集合通信算法和网络拓扑。

同样，不应该在这一节详细讨论第五章已经介绍过的先进封装、Chiplet 和 UCIe 架构，只需要说明短距离电气信道与高速板级互联之间的联系。

# **八、可以直接交给 Codex 的执行 Prompt**

# 6.2 互联物理层与链路

请基于当前 LLMSys 仓库、全书写作规范和本节 reference.md，完成第六章 6.2《互联物理层与链路》的端到端章节规划与正文撰写。

## 一、技术定位

本节承接 6.1 大模型通信负载与网络性能需求，将模型通信数据进一步映射到实际芯片互联物理链路。

以 Tensor 数据、并行总线、PHY、SerDes、Lane、Link、Port、物理介质、有效带宽、传输延迟、可靠性与能耗为技术主线。

重点讲解硬件架构、硬件数据通路和信号变化过程，而不是写成网络通信协议综述。

## 二、章节目录

1. 从并行数据到高速串行互联
   - 芯片并行数据与串行传输
   - PHY 分层与物理数据通路
2. 高速 SerDes 与信号传输
   - SerDes 发送端与接收端
   - NRZ 与 PAM4 信号调制
   - SerDes 速率演进与链路训练
3. 信号完整性与链路可靠性
   - 信道损耗、串扰与抖动
   - 信号均衡、时钟恢复与眼图
   - BER、FEC、CRC 与 Retry
4. Lane、Link 与端口带宽
   - 多 Lane 聚合、对齐与速率转换
   - 物理速率与有效带宽
   - PCIe、NVLink、Ethernet 与 InfiniBand
5. 物理传输介质与链路延伸
   - PCB、封装与背板互联
   - DAC、AEC 与光纤连接
   - Redriver、Retimer 与 Gearbox
6. AI 互联链路性能分析
   - 带宽、延迟、距离与能耗
   - 模型并行结构与物理链路映射
   - 链路状态与硬件计数器

## 三、核心技术要求

- 深入解释 Serializer、Deserializer、PLL、Driver、FFE、CTLE、DFE、CDR 与 ADC/DSP SerDes 的内部硬件功能和数据通路。
- 解释 NRZ 到 PAM4、56G 到 112G 和 224G 的物理原理和工程限制。
- 引用 OIF CEI 规范，说明不同电气信道距离与速率的约束关系。
- 详细说明逻辑 Lane、物理 Lane、Link、Port、Gearbox 和 Lane Deskew。
- 使用 PCIe 5.0、PCIe 6.0、800GbE、NVLink 5 和 InfiniBand XDR 为实际案例。
- 区分 GBd、GT/s、Gbps、GB/s、单向和双向带宽、原始带宽及实际有效带宽。
- 重点解释 FEC、CRC、Retry 的不同职责，以及物理误码如何影响链路可靠性。

## 四、图形与第三方资料

优先引用 OIF、IEEE、Ethernet Alliance、PCI-SIG、TI、Xilinx 和 NVIDIA 官方资料的原始架构图。

不应将已有权威原图全部替换成自行绘制的示意图。

对于统一模型通信数据流、并行 Tensor 到串行 Lane 的映射等缺乏适配原图的内容，可以采用 Draw\.io 自绘。

图形保持白色或透明背景，技术模块使用明亮且统一的颜色，保留必要的中文功能说明和技术符号。

正文中的技术原理应直接结合图形讲解。避免文字和图片各自独立，避免连续罗列多幅图却没有解释对应的硬件行为。

第三方图需要记录原始来源、具体图号、标准或文档版本以及引用位置。

## 五、仿真实验

只设置两个核心实验，并分别融入正文 3.2 和 6.2，不单独设置实验章节。

实验一：SerDes 信号传输、信道损伤和均衡。

必须具有动态硬件结构图、信号波形、眼图、错误比特位置以及 BER 曲线。

实验二：大模型并行结构与物理链路映射。

采用全书统一参考模型 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE，从现有参考模型配置读取真实的隐藏维度、专家数量和数据格式，不自行修改模型参数。

展示 Dense TP、MoE EP、KV Cache 迁移等典型负载中的模型结构、数据分片、芯片映射、物理 Lane 组织以及链路性能变化。

实验不得只有数据表格和性能曲线。必须同时包含模型或硬件结构变化、数据流变化与性能结果变化，最好支持 HTML 可交互展示，并提供静态图片作为回退。

明确区分教学仿真、规范理论值和实际硬件测试结果。

## 六、写作边界

本节以高速电气物理链路为主，不深入 PCIe/CXL 事务协议、NVLink/NVSwitch 架构、新型 Scale-Up 协议、RDMA、拥塞控制、网络拓扑和光模块内部架构。

光互联在本节只作为物理传输介质进行简要对比，详细内容留给 6.11。

尽可能少使用表格。需要展示定量比较时优先考虑结构对照图、数据流图、层级组织图和性能曲线。

先完整输出本节 reference.md、原始图引用清单、实验设计与章节 PLAN。完成 Gate 1 检查后，再进入 main 正文的撰写。

## **九、最终建议**

6.2 应该达到这样一个效果：读者读完以后，再看到 PCIe 6.0 x16、NVLink 1.8 TB/s、800G Ethernet、224G SerDes 这些规格时，不只是记住数字，而是真正理解这些数字对应的**芯片硬件结构、物理通道数量、信号传输方式和有效性能**。

我尤其建议加强三个内容：

1. **SerDes 内部硬件及收发数据通路。** 这是理解高速互联最基础、最重要的硬件知识。
2. **物理信号失真、均衡、纠错的因果关系。** 这是理解为什么高速互联存在物理限制的关键。
3. **从模型并行结构到物理 Lane 的可视化。** 这是 LLMSys 区别于普通高速通信技术教材的地方。

本次规划基于你上传的 6.2 reference、已有的 LLMSys 章节体系及上述技术资料；GitHub 第六章目录页面未能直接读取，因此具体章节边界和参考模型参数，仍建议 Codex 在仓库中进行最终核对。本回答中的仿真原型与自绘图是规划阶段的教学示例，并非真实芯片的测试结果。