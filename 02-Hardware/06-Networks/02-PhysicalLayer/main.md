<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.2 互联物理层与链路

[6.1](../01-NetworkModel/section.qmd) 中，LLMSys-50B 的四张 GPU 各自算出了一个 $4096\times6144$ 的 BF16 部分和。一次 Ring All-Reduce 中，每卡要发出 72 MB，也要接收 72 MB。如果每张卡只有一个全双工 800GbE 端口，多久能把这些数据送出去？

先算一道除法。800 Gbps 对应单向 100 GB/s，发送至少需要 $72\times 2^{20}/10^{11}\approx755\ \mu\mathrm{s}$。收发可以同时进行，不必把时间翻倍。再往芯片引脚上看，一种实现用了八条 106.25 Gbps 的发送通道，合起来却有 850 Gbps。多出来的 50 Gbps 去了哪里？如果八条通道里只有一条信号变差，另外七条还能照常传输吗？

@fig-phy-path 中，沿绿色一行从左到右读，一块激活数据先被封装、编码，再变成随时间变化的电压。沿黄色一行反向追查，端口能维持多大带宽，取决于能同时工作多少条通道、每条通道多久判决一次、每次判决能可靠地区分几个电平。

![模型数据从链路接口进入物理介质，底部列出系统可观察的性能指标](images/path.png){#fig-phy-path}

下文容量按 $1\ \mathrm{KB}=1024\ \mathrm{B}$、$1\ \mathrm{MB}=2^{20}\ \mathrm{B}$ 换算。速率使用十进制，$1\ \mathrm{GB/s}=10^9\ \mathrm{B/s}$。除特别注明外，带宽都按单方向计算。

## 从并行数据到高速串行互联

芯片内部一次可以读出一整行数据的一部分。到了封装边缘，设计者要决定用多少个引脚、多少个时钟周期把这组数据送到另一颗芯片。

### 芯片并行数据与串行传输

假设片内接口宽 256 bit，时钟频率为 1 GHz，每拍送一个字。一个字恰好容纳 16 个 BF16 元素，连续工作时每秒送出 $256\times10^9$ bit。把这条总线直接拉到板外，采用单端并行传输，仅数据就要 256 个信号引脚，还要安排时钟、电源、地和返回电流路径。封装焊球能否引出，PCB 在有限层数内能否把这些线布通，都关系到成本。

同步并行接口还有一个时间约束。最晚到的那一位必须赶在采样沿前稳定，最早到的下一组数据又必须在保持时间结束后才改变。走线长度、负载和驱动器的差异会使各位到达时间错开，这个偏差称为 skew。时钟周期缩短，同样的偏差会占掉更大比例的采样窗口。

@fig-phy-serial 左边的蓝色矩阵表示待发送的并行数据。串行器（Serializer）按约定次序选出其中的位，把空间上并排的数据排成时间序列。接收端的解串器（Deserializer）再把连续判决结果拼成宽字。两者合称 SerDes。图中四种颜色代表四条独立的串行通道（Lane），每条通道可以有自己的采样相位。

![并行张量数据经四条串行 Lane 传送，图中只画一个方向](images/serial.png){#fig-phy-serial}

若每条 Lane 在同一接口边界能净送 64 Gbps，四条刚好接住片内接口。若 64 Gbps 是原始线速，只有 94% 能传这些数据，四条只能送 240.64 Gbps。连续满速输入时，队列每微秒增加 1920 B。加深队列能吸收短突发，长期仍须提高线速、选择更宽的受支持配置，或让上游暂停发送。

### PHY 分层与物理数据通路

物理层（Physical Layer，PHY）要保证对端知道哪些位属于同一块、哪些块在传控制信息，以及多个串行通道的数据如何重新拼接。以 Ethernet 为例，@fig-phy-stack 中发送端从上向下处理，接收端从下向上恢复。横跨两端的是受介质约束的信号，交给 MAC 的则是按接口规则排列的数据与控制信息。

![Ethernet 单向收发通路中的 PCS、PMA 和 PMD](images/phy.png){#fig-phy-stack}

物理编码子层（Physical Coding Sublayer，PCS）对数据和控制字符进行块编码、扰码，按规定插入对齐标记并分发数据。在 200GBASE-R 和 400GBASE-R [[1]](#ref-1) 中，前向纠错（FEC）也集成在 PCS 内。接收端要找回码块边界和通道顺序，才能把属于同一码字的数据交给译码器。

物理介质连接子层（Physical Medium Attachment，PMA）负责适配不同宽度和速度的数据通路，可包含复用、解复用、串并转换和时钟恢复等功能。物理介质相关子层（Physical Medium Dependent，PMD）规定面向具体介质的收发特性。换一种铜缆或光接口时，上层仍可使用同样的 MAC 帧格式。

在 Ethernet Alliance 的 @fig-phy-ea 中，先找左右两列共同的 MAC，再向下看 200GMII 和 400GMII 分出的两条路径。PCS 以下仍有 PMA 和 PMD，底部的 MDI 才是连接介质的接口。芯片规格里列出的 SerDes 速率只能说明其中一部分硬件能力。PCIe 和 NVLink 各有自己的层次和接口定义，不能照搬这两列名称。

![IEEE 802.3bs 的两种速率如何接入共同的 MAC 架构，Ethernet Alliance 原图 [[1]](#ref-1)](images/ethernet.png){#fig-phy-ea width=78%}

## 高速 SerDes 与信号传输

沿一条 Lane 看，发送端要把数字序列变成电压，接收端只看到一条已经失真的连续波形。恢复原始数据需要同时确定两件事，每个符号在什么时候采样，采到的幅度又代表什么。

### SerDes 发送端与接收端

@fig-phy-serdes 的上半部画出了发送时钟与数据的关系。锁相环（PLL）以参考时钟为基准产生高速时钟及所需相位。串行器可以用多级复用器逐级缩小并行宽度，末级按相位轮流选出数据。例如 32 路符号输入每路每秒更新 17.5 亿次，交织后即可形成 56 GBd 的符号流。高速时序压力集中在最后几级。

![SerDes 的发送、接收和反馈路径，虚线表示时钟相关连接](images/serdes.png){#fig-phy-serdes}

发送端前馈均衡器（Feed-Forward Equalizer，FFE）让相邻符号共同决定当前驱动强度。考虑两抽头实现，令 $a_k\in\{-1,+1\}$，驱动值为

$$
x_k=\frac{a_k-\alpha a_{k-1}}{1+\alpha},\qquad 0<\alpha<1.
$$

连续两个符号同号时，输出幅度是 $(1-\alpha)/(1+\alpha)$，发生翻转时幅度为 1。取 $\alpha=0.2$，两者分别是 $2/3$ 和 1。这样既能突出边沿，又能把峰值限制在驱动器允许的范围内。代价是长连码的摆幅降低。实际电路可将多个延迟分支接到分段驱动器，按抽头权重叠加电流。图中的串行器、FFE 和 Driver 表示功能关系，抽头计算可以提前在并行域完成。

接收端的模拟前端（AFE）先提供端接、增益和必要的带宽。连续时间线性均衡器（CTLE）调整高低频分量的相对增益。采样器按恢复出的时钟取样，判决器将样值与门限比较。@fig-phy-serdes 下方绿色回路把已经判出的符号送回下一次判决，这就是判决反馈均衡器（DFE）最紧张的一段时序路径。

Xilinx [[2]](#ref-2) 在 @fig-phy-quarter 中给出了一个具体实现。左边四个采样保持电路分别使用相差四分之一周期的时钟，中间四个接收分支各负责每四个符号中的一个。右侧反馈逻辑把历史判决送回各分支。这样可降低每个分支的工作频率，却仍要解决相邻符号落在不同分支时的反馈依赖。

![四相采样、四抽头 FFE 与五抽头 DFE，Xilinx DesignCon 2016 第 57 页 [[2]](#ref-2)](images/page62-57.png){#fig-phy-quarter}

另一种接收机用模数转换器（ADC）保留多位幅度信息，再由数字信号处理器（DSP）完成均衡、相位调整和判决。多位样值能告诉自适应算法一次采样离门限还有多远。高速 ADC 常需多个子通道交织采样，通道之间的增益、偏置和相位误差都要校准。提高采样率或分辨率还会增加转换和后续数字运算的功耗。

### NRZ 与 PAM4 信号调制

符号率 $R_{\mathrm{baud}}$ 表示每秒发出多少个符号，单位为 Bd。若每个符号可从 $M$ 个电平中选择一个，连续 $n$ 个符号就有 $M^n$ 种组合。对 $M$ 为 2 的整数次幂的定长映射，取以 2 为底的对数可得编码开销扣除前的比特率及单位间隔（Unit Interval，UI）：

$$
\begin{aligned}
R_{\mathrm{bit}}&=R_{\mathrm{baud}}\log_2 M,\\
T_{\mathrm{UI}}&=\frac{1}{R_{\mathrm{baud}}}.
\end{aligned}
$$

二电平不归零信号（NRZ）每个 UI 送 1 bit。四电平脉冲幅度调制（PAM4）可以按幅度从低到高映射为 00、01、11、10。使用这种 Gray 映射，若噪声只让判决越过相邻的一道门限，就只错一位。

| 调制 | 符号率 | 每符号比特数 | 原始比特率 | UI |
|---|---:|---:|---:|---:|
| NRZ | 25 GBd | 1 | 25 Gbps | 40 ps |
| PAM4 | 25 GBd | 2 | 50 Gbps | 40 ps |
| PAM4 | 56 GBd | 2 | 112 Gbps | 17.86 ps |
| PAM4 | 112 GBd | 2 | 224 Gbps | 8.93 ps |

比较前两行，交替发送最高和最低电平时，波形每两个 UI 重复一次，基频都是 12.5 GHz。PAM4 在相近信道带宽内多送了一倍比特。比较后两行，调制方式相同，奈奎斯特频率 $f_N=R_{\mathrm{baud}}/2$ 从 28 GHz 升到 56 GHz，板上走线必须在更高频率下保留足够的信号。真实边沿还含更高频分量。

再看幅度。峰峰值同为 $V_{\mathrm{pp}}$ 时，NRZ 电平到中间门限的距离为 $V_{\mathrm{pp}}/2$，等间隔 PAM4 只有 $V_{\mathrm{pp}}/6$。若其他条件相同，允许的噪声标准差要缩小到原来的三分之一，幅度比折算为 $20\log_{10}3\approx9.54$ dB。这是几何间距的差异，不能直接当成某款器件的实测信噪比损失。

@fig-phy-eye-types 左下把部分跳变单独画了出来。只看三连符号，NRZ 有 $2^3=8$ 种组合，PAM4 有 $4^3=64$ 种。不同起点、终点的边沿穿越门限的时刻不同。把轨迹叠在一起，右下出现三个眼口。驱动器非线性会压缩某一对电平的间距，因此验收时要分别看三个眼口的裕量。

![PAM4 跳变轨迹和叠加眼图，Xilinx DesignCon 2016 第 33 页 [[2]](#ref-2)](images/page62-33.png){#fig-phy-eye-types}

### SerDes 速率演进与链路训练

从 56G、112G 到 224G，器件名称常给出速率等级。具体接入 100G 级 Ethernet 电通道时可能跑在 53.125 GBd，采用 PAM4 得到 106.25 Gbps。若按名字直接填入 112 Gbps，八条通道就会多算 46 Gbps。

速率等级还要和传输范围（reach）一起读。OIF 的通用电气接口（CEI）按使用场景规定发送端、参考信道和接收端的要求。延续 112G 级接口按距离划分应用的思路，CEI 6.0 [[3]](#ref-3) 中的 CEI-224G-MR-PAM4 面向芯片间等中距离连接，CEI-224G-LR-PAM4 则覆盖高速背板、铜缆等长距离场景。同为 224G，选型时仍需比较测试参考面之间的损耗、抖动以及接收机能处理的信道条件。

硬件上电时，接收端还不知道当前板卡、插槽和线缆组合对应哪组均衡参数。支持协商的链路先检测对端和可用通道，确定共同支持的速率与宽度。进入训练后，发送端发出已知序列，接收端借助跳变锁定采样相位，调节增益、判决门限和均衡抽头。支持反馈训练时，接收端还可以请求对端改变发送系数，观察误差是否收敛。

各 Lane 可以先后锁定。接收端还要找到数据块边界，校正通道顺序与相对延迟，才能交付完整数据。某一条 Lane 持续失败时，有些协议允许重新训练并选择更低速率或更窄宽度，有些固定模式只能报告链路不可用。排障时应先读实际训练结果，再查业务吞吐。

## 信号完整性与链路可靠性

发送器能生成 112 GBd 的波形，只解决了发送一端的问题。接收端每隔 8.93 ps 就要判决一次，此时前几个符号留下的电压、邻线的跳变以及采样时钟的偏差都会影响结果。

### 信道损耗、串扰与抖动

从加速卡到交换芯片，信号离开裸片（Die）后，先穿过封装基板和 BGA 焊球，在 PCB 上经过走线与换层过孔（Via），再经连接器进入线缆或背板。到达另一块板以后，还要沿相反方向穿过一组类似结构。工程上要把这整段路径连起来看。例如两端各有一段长走线，仅凭中间那根线缆的测试报告，很难判断远端眼口有多大。

在两端参考阻抗给定、另一端匹配的条件下，散射参数 $S_{21}(f)$ 表示从端口 1 传到端口 2 的波幅比，$S_{11}(f)$ 表示返回端口 1 的反射波与入射波之比。用正值表示损耗时，

$$
\begin{aligned}
\mathrm{IL}(f)&=-20\log_{10}|S_{21}(f)|,\\
\mathrm{RL}(f)&=-20\log_{10}|S_{11}(f)|.
\end{aligned}
$$

插入损耗 IL 越大，传到远端的信号越弱。回波损耗 RL 越大，反射反而越小。比如 IL 为 20 dB 表示传输幅度只剩十分之一，而 RL 为 20 dB 表示反射幅度是入射幅度的十分之一。对差分线对，通常要读取混合模参数中的差分传输 $S_{\mathrm{dd21}}$ 和差分反射 $S_{\mathrm{dd11}}$，并核对测试夹具是否已经去嵌入。

高频时导体趋肤效应和介质损耗使边沿变缓。过孔残桩、连接器和阻抗变化又会带来延迟到达的反射。若发一个短脉冲，接收端往往能在后续几个 UI 里看到它的尾部。把采样时刻的主响应记为 $h_0$，相邻符号的贡献记为 $h_i$，则

$$
y_k=h_0a_k+\sum_{i\ne0}h_i a_{k-i}+c_k+n_k.
$$

求和项是码间干扰（ISI）。$i>0$ 的后游标来自过去的符号，$i<0$ 的前游标反映相对选定主采样点更早出现的脉冲分量。$c_k$ 是相邻通道耦合进来的串扰，$n_k$ 汇集其他噪声。单 Lane 测试通过、所有 Lane 同时运行时误码上升，就值得检查邻线活动与供电扰动。

抖动改变的是边沿或采样时刻。采样偏移 $\Delta t$ 较小时，电压误差近似为 $\Delta V\approx V'(t_s)\Delta t$。因此同样的相位偏差，在平坦处和陡峭边沿上有完全不同的后果。1 ps 的偏移在 56 GBd 下占 5.6% UI，升到 112 GBd 就占 11.2% UI。

### 信号均衡、时钟恢复与眼图

FFE 在发送前改变符号权重。接收端的 CTLE 则通过零点和极点调整频率响应。以一阶低通信道 $H_c(s)=1/(1+s\tau)$ 为例，若均衡器的零点恰好抵消信道极点，则

$$
\begin{aligned}
H_e(s)&=\frac{1+s\tau}{1+s\tau_e},\\
H_c(s)H_e(s)&=\frac{1}{1+s\tau_e},\qquad \tau_e<\tau.
\end{aligned}
$$

等效时间常数变小，脉冲尾部衰减得更快。但从均衡器前端进入的高频噪声也会被提升。信道若在某段频率有很深的凹陷，强行恢复这一段需要很大的增益，可能先让放大器饱和。

DFE 利用了另一个条件。若上一个符号已经判成 $\hat a_{k-1}$，可以估算它在当前采样点留下的尾巴。以 $L$ 个反馈抽头为例，判决器 $Q$ 的输入变为

$$
\hat a_k=Q\left(\frac{y_k-\sum_{i=1}^{L}h_i\hat a_{k-i}}{h_0}\right).
$$

设 $h_0=1$、$h_1=0.3$，当前读到 0.15。上一个符号若为 $+1$，扣除尾部后只剩 $-0.15$，NRZ 判决随之翻转。DFE 能消除已知历史的影响，也可能把一次错误带到后续符号。它无法直接利用尚未判决的未来数据消除前游标。

时钟数据恢复电路（CDR）从接收波形中估计边沿相对于本地时钟是偏早还是偏晚，经环路滤波后调整采样相位。跟踪太慢会漏掉相位漂移，跟踪太快又可能把高频抖动带入采样时钟。将波形按恢复出的 UI 切开并叠加，就能观察到眼图。眼高反映采样相位处的电压余量，眼宽反映特定门限上的时间余量。比较眼图时必须知道观察点在均衡前还是均衡后。

@fig-phy-cases 给出三种可供对照的硬件路径。A 用短信道直接判决。B 在长信道两端分别加入 FFE 和接收均衡。C 在中间做一次完整判决，再把恢复的符号重新发出。若第一段已经判错，第二段即使波形非常干净，也会忠实地送出那个错误符号。

![低损耗直连、端点均衡和分段再生的三种路径](images/cases.png){#fig-phy-cases}

[信号实验](labs/link.html?signal)固定随机种子，用同一串 16,384 bit 分别构造 NRZ 和 Gray 编码 PAM4。幅度归一到 $[-1,1]$，时间以 UI 为单位。若一个 UI 内驱动值为 $x_k$，起点电压为 $v_k$，则任意相位 $u$ 的信道输出为

$$
\begin{aligned}
v_k(u)&=x_k+(v_k-x_k)e^{-u/\tau},\\
v_{k+1}&=v_k(1).
\end{aligned}
$$

默认 $\tau=0.65$，TX FFE 取 $\alpha=0.12$，CTLE 使等效时间常数降到 $\tau/1.6$。在 $u=0.75$ 处计算主游标与第一后游标，DFE 仅减去第一项反馈。采样抖动取标准差 0.04 UI 的高斯变量，相位截在当前 UI 内。这里固定了名义相位，没有模拟 CDR 的锁定过程。

噪声每个符号独立抽取一次，在该 UI 内保持不变。参考 SNR 定义为原始符号平均功率与注入噪声方差之比，NRZ 功率为 1，PAM4 为 $5/9$。开启 CTLE 时用 1.25 倍的噪声标准差近似噪声增强。开启 Retimer 时，每段时间常数取原值的一半，分别注入噪声和抖动。这个分段假设用于比较判决结构，无法由它推算真实铜缆的可达米数。

@fig-phy-eyes 取自同一次 PAM4 运行。第一列可以看到 FFE 对翻转的加强，中间一列的脉冲在下一个 UI 开始时还没有稳定，右列减去历史符号的贡献后，四组轨迹在采样点附近重新分开。右列表示归一化判决输入，包含反馈，不能在 PCB 上用探头直接量到。

![同一组符号的前 16 UI 波形和 200 个双 UI 眼窗，三列使用相同幅度刻度](images/eyes.png){#fig-phy-eyes}

先把时间常数调到 0.25 UI 并关闭所有处理，再升到 0.65 UI，依次打开 FFE、CTLE 和 DFE。下方两行比特矩阵会定位到首个差错附近。选择 Retimer 后，波形显示末段，误码仍与最初输入比较。

<iframe src="labs/link.html?signal" title="SerDes 波形、眼图与判决误差" width="100%" height="1260" style="border:0"></iframe>

在 20 dB、0.65 UI 下，PAM4 直接判决错了 1975 bit，三种均衡全开后错了 59 bit，再加入分段再生后错了 33 bit。沿曲线向右看，即使把参考 SNR 提到 32 dB，未均衡的 PAM4 仍错了 1933 bit。此时决定判决结果的主要因素是相邻符号留下的尾部，继续降低随机噪声的收益很小。

在相同的均衡配置下，NRZ 在 20 dB 这批样本中没有出现错误。若每一位独立且出错概率恒为 $p$，连续 $N$ 位零错误的概率是 $(1-p)^N$。令它等于 0.05，单侧 95% 上界为 $1-0.05^{1/N}\approx3/N$，这里约为 $1.83\times10^{-4}$。遇到突发误码时连独立假设都需要重新检查。验证真实 112G 或 224G 接口还需要实测 S 参数、器件模型、规定的压力条件和长时间误码测试。

### BER、FEC、CRC 与 Retry

比特误码率（BER）按观察点上错误位数除以所检查的总位数计算。假设一组通道合计原始速率是 800 Gbps，纠错前的 Pre-FEC BER 为 $10^{-6}$，每秒平均会有

$$
8\times10^{11}\times10^{-6}=8\times10^5
$$

个原始错误比特。这里的 800 Gbps 是假设的原始速率。若按开篇八条 Lane 的线路侧计数，分母应换成 850 Gbps。接收器随后会利用码字中的冗余信息做前向纠错。纠错后的残余比特错误率称为 Post-FEC BER。译码器声明无法纠正的码字还有单独的计数，一个码字可能包含多处错误。

以 RS(544,514) [[4]](#ref-4) 为例，每个码字符号有 10 bit，514 个信息符号加上 30 个校验符号。最小距离为 $544-514+1=31$，未知错误位置时可保证纠正 $\lfloor(31-1)/2\rfloor=15$ 个错误符号。这里的符号属于有限域，与一个 PAM4 电平承载的两位含义不同。16 个错位若集中在两个 RS 符号里仍可纠正，若分散在 16 个符号里就超出了保证范围。

因此，即使 Pre-FEC BER 相同，误码的聚集方式也会改变交付结果。交织把相邻线路数据分摊到不同码字，有机会让一次突发落在每个码字纠错能力以内。代价是两端要按确定的顺序收集、分配和恢复这些符号。

@fig-phy-retry 中，红块表示受损的数据。FEC 尝试就地恢复，接着循环冗余检查（CRC）检测数据完整性。CRC 失败时，支持链路重放的协议可以根据序号从发送缓冲区取回原数据。普通 Ethernet 帧校验失败通常导致丢帧，后续恢复取决于上层机制。即便在支持重传的链路上，偶发重传也可能让等待最慢一张卡的同步操作出现长尾。

![带链路重放的接收流程，虚线表示协议允许时的重传路径](images/retry.png){#fig-phy-retry}

PCIe 6.0 [[5]](#ref-5) 在 64 GT/s 档采用 PAM4，将低延迟 FEC、CRC 和重放组织在固定长度的流控单元（FLIT）上。@fig-phy-flit 按字节数画出了四个区域。236 B 用于事务层包（TLP），6 B 用于数据链路信息（DLP），8 B 用于 CRC，6 B 用于 FEC。固定边界让硬件知道何时已收够一个保护单元。

![PCIe 6.0 的 256 B FLIT，各字段按容量比例排列 [[5]](#ref-5)](images/flit.png){#fig-phy-flit}

再看 PCI-SIG 的 @fig-phy-pcie，右侧每列对应 x8 连接的一条 Lane。沿第一行读出字节 0 到 7，第二行继续传 8 到 15。同一列相邻两个位置相差 8 B。分散到多条 Lane 的字节最终要按同一个 FLIT 边界恢复，单条 Lane 的错误可能触发整个单元的重放。

![PCI-SIG 技术讲座第 15 页，右侧给出 x8 上的 FLIT 字节布局 [[5]](#ref-5)](images/page62-15.png){#fig-phy-pcie}

## Lane、Link 与端口带宽

从一列字节扩展到整个端口，首先要知道各列如何并行工作，然后才能判断规格表里的数字已经扣除了哪些开销。

### 多 Lane 聚合、对齐与速率转换

以 PCIe 为例，一条 Lane 含一对发送差分线和一对接收差分线。@fig-phy-lanes 中，蓝色箭头把数据从 A 送到 B，绿色箭头同时把另一组数据送回来。四条 Lane 合成一条 x4 Link。Port 是设备对外提供连接的接口，其支持的最大宽度和当前 Link 训练出的宽度可能不同。

![两端各用四组 SerDes 构成一条全双工 x4 Link](images/lanes.png){#fig-phy-lanes}

发送端可以把连续块轮流分给四条 Lane。编号为 $j$ 的块在第 $\lfloor j/4\rfloor$ 轮走第 $j\bmod4$ 条 Lane。接收时，每条 Lane 的恢复时钟相位、走线长度和内部流水线深度都有差异。仅确认每一条 Lane 内部的次序正确，还无法保证跨 Lane 的数据属于同一轮。

@fig-phy-deskew 中，最先到达的 B0 需要在先入先出缓冲区（FIFO）中等待 B1、B2 和 B3。实际 PCS 可以根据周期性对齐标记识别 Lane 编号和相对位置，再调整各 FIFO 的读指针。若最大偏差为 $\Delta t$、每条 Lane 的块间隔为 $T_b$，仅吸收偏差就需预留至少 $\lceil\Delta t/T_b\rceil$ 个块的位置，实际还要留时钟漂移等余量。

![四条 Lane 上的到达偏差和 Deskew 后恢复的三组数据块](images/deskew.png){#fig-phy-deskew}

逻辑 Lane 描述编码块的分发次序，物理 Lane 则在特定接口上传输信号。两者之间可以复用或变换宽度。@fig-phy-pcs 左侧从 64B/66B 编码走到 256B/257B 转码，再经历扰码、对齐标记插入、FEC 和交织分发。右侧提到允许 PCS Lane 映射到不同物理 Lane。这份 IEEE 802.3df 工作组材料 [[4]](#ref-4) 是架构提案，图中的八路组织对应所讨论的 100 Gb/s 每 Lane 方案。

![800GbE 发送 PCS 的处理次序，Wang 与 Brown 基线提案第 8 页 [[4]](#ref-4)](images/page62-8.png){#fig-phy-pcs}

### 物理速率与有效带宽

对于 $N_{\mathrm{lane}}$ 条同速、同时传输的单向通道，先算原始比特率，再按经过的接口逐层计算单位时间交付的有效字节数：

$$
\begin{aligned}
B_{\mathrm{raw}}&=N_{\mathrm{lane}}R_{\mathrm{baud}}\log_2M,\\
B_{\mathrm{payload}}&=\frac{B_{\mathrm{raw}}}{8}
\eta_{\mathrm{coding}}\eta_{\mathrm{FEC}}
\\
&\quad{}\times\eta_{\mathrm{protocol}}\eta_{\mathrm{util}}.
\end{aligned}
$$

这里 $B_{\mathrm{raw}}$ 用 bit/s，$B_{\mathrm{payload}}$ 用 B/s。每个效率因子都用该步骤的输出量除以输入量。最后一项计入空闲、供数不足等利用率损失。若观测到的净吞吐已经包含重传造成的空闲，后面计算时间时就不能再加同一笔损失。

**PCIe 5.0 x16。** GT/s 计量协议定义的传输次数。PCIe 5.0 使用 NRZ，32 GT/s 对应 32 GBd。每 130 个线路比特承载 128 个编码前的比特，扣除同步头后，单向带宽上限为

$$
B_5=\frac{16\times32}{8}\frac{128}{130}
\approx63.015\ \mathrm{GB/s}.
$$

**PCIe 6.0 x16。** 64 GT/s 档的物理符号率仍是 32 GBd。每个 PAM4 符号带 2 bit，64 这个数已经包含了调制带来的倍增。原始单向带宽为 $16\times64/8=128$ GB/s，双向合计 256 GB/s。按 @fig-phy-flit 的分区，

$$
B_{\mathrm{TLP,max}}=128\times\frac{236}{256}=118\ \mathrm{GB/s}.
$$

每个 FLIT 在 x16 上占用 $256/(128\times10^9)=2$ ns，在 x8 上需要 4 ns。这个时间只计串行发送。236 B 中还有 TLP 自己的包头等开销，小事务和填充也会降低张量数据的占比。

**800GbE。** @fig-phy-pcs 中四个 66 bit 块携带 $4\times64=256$ bit 的原始内容，转码后占 257 bit。原先的同步头已经转换，不再额外乘一次 $64/66$。把转码和 RS 码率相乘，得到

$$
\begin{aligned}
B_{\mathrm{raw}} &=8\times53.125\times2=850\ \mathrm{Gbps},\\
\eta &=\frac{256}{257}\frac{514}{544}=\frac{16}{17},\\
B_{\mathrm{MAC}} &=850\times\frac{16}{17}=800\ \mathrm{Gbps}.
\end{aligned}
$$

现在可以逐项找回开篇的 50 Gbps。沿接收方向先扣除 FEC 冗余，$850\times514/544=803.125$ Gbps，再扣除转码开销 3.125 Gbps，余下 800 Gbps。这是连续速率匹配口径，标记插入等由相应的空闲字符调整配合。MAC 帧头、帧间隔以及上层协议仍会占去一部分服务能力。

[带宽计算器](labs/link.html?rate)默认停在这个工作点。将 Lane 数减至四条，观察满足同一目标还缺多少条通道。若把调制改成 NRZ 而保持符号率不变，每条 Lane 的容量还会再减半。滑条允许组合抽象参数，实际设备还需支持对应的端口模式。

<iframe src="labs/link.html?rate" title="单向带宽与所需 Lane 数" width="100%" height="410" style="border:0"></iframe>

### PCIe、NVLink、Ethernet 与 InfiniBand

读规格表时，先在数字旁边写下它属于哪个对象。NVIDIA GB200 NVL72 的每个 GPU [[6]](#ref-6) 有 18 条第五代 NVLink，合计双向 1800 GB/s。按收发对称折算，每条 Link 单向 50 GB/s，每 GPU 单向合计 900 GB/s。一个远端 GPU 能拿到多少还取决于它们之间的路径和同时发生的其他通信。

InfiniBand XDR 的 4X 端口 [[7]](#ref-7) 则把四条 200G 级 Lane 组织成一个标称 800 Gbps 的接口。它和上面的八路 800GbE 都能写成 100 GB/s，单 Lane 的工作条件却不同。下表保留各自的计量边界，便于检查换算。

| 互联 | 计量对象 | 单向带宽 | 计量边界 |
|---|---|---:|---|
| PCIe 5.0 | x16 Link | 63.015 GB/s | 扣除 128b/130b |
| PCIe 6.0 | x16 Link | 128 GB/s | 原始，TLP 区域至多 118 GB/s |
| NVLink 5 | 单 GPU 的 18 条 Link | 900 GB/s | 双向标称值折半 |
| 800GbE | 单端口 | 100 GB/s | MAC 标称 |
| InfiniBand XDR | 单 4X 端口 | 100 GB/s | 端口标称 |

把表中任一项代入模型性能估算前，还要确认数据会经过哪些接口。例如 GPU 经过独立网卡向外发送时，即使网络端口可提供 100 GB/s，若数据必须先走一条 PCIe 5.0 x16，持续吞吐上限已被前一段限制在约 63 GB/s 以下。

## 物理传输介质与链路延伸

端口的目标速率定下来以后，还要把发送器和接收器真正接起来。两颗芯片之间的直线距离只是起点，信号经过多少段 PCB、几次换层和多少个可插拔连接器，都会改变可用的损耗预算。

### PCB、封装与背板互联

板内芯片相邻时，可以通过封装出线和 PCB 差分走线直接连接。若加速卡需要经插槽访问主板上的芯片，路径中就多了卡边连接器、主板走线和过孔。为了比较两种布局，可以在同一奈奎斯特频率、相同参考面和近似匹配的条件下，先把各段插入损耗以 dB 相加。

例如假设某项目允许 28 dB，两端封装合计占 6 dB，两处连接器各占 2 dB，再留 3 dB 工程余量，走线与过孔就只剩 $28-6-2\times2-3=15$ dB。若板材在该频率的单位长度损耗是 0.5 dB/cm，忽略过孔也只有 30 cm。这是布局初筛的假设值。存在较大反射时，要级联各段网络参数并检查整个频带，单点相加可能漏掉谐振凹陷。

到了机柜尺度，计算托盘和交换托盘之间还要跨越可维护的机械边界。@fig-phy-tray 上方是计算托盘，沿 GPU 向下可看到密集的线缆连接，再往下才是交换托盘。GB200 NVL72 [[6]](#ref-6) 的九个 NVLink 交换托盘 [[8]](#ref-8) 各有两颗 NVSwitch，每个 GPU 通过铜背板分别连接这 18 颗交换芯片。

![DGX GB200 计算托盘到交换托盘的线缆连接，NVIDIA 硬件指南原图 [[8]](#ref-8)](images/gb200.png){#fig-phy-tray}

线缆背板让一部分较长路径离开 PCB，也把设计难点移到连接器密度、弯曲半径、插拔公差和风道上。若一组 Link 在更换托盘后同时劣化，检查共享连接器及线缆组件通常比逐颗 GPU 更换更容易定位问题。

### DAC、AEC 与光纤连接

无源直连铜缆（Direct Attach Copper，DAC）在两端之间没有主动数据再生电路。芯片侧的 SerDes 要承担板上走线、连接器和铜缆的合计损耗。加粗线径有助于降低损耗，却会使成束线缆更难弯折，增加端口密集区的布线压力。

主动电缆（Active Electrical Cable，AEC）可在端部引入均衡、时钟恢复和重新驱动。不同产品的主动处理深度有差别，选型时要确认信号是否重新定时、每端从笼子取多少电，以及散热和管理接口是否兼容。光纤方案在两端进行电光和光电转换，长距离段改由光纤承载，芯片到光模块的电气段仍要满足信号预算。

@fig-phy-linkx 左上绿色框 [[9]](#ref-9) 给出一组 100G-PAM4 的交换机直连产品。无源铜缆列出 0.5、0.75、1、1.5 和 2 m，主动铜缆列出 3、4 和 5 m。沿左列向下看，部分分接铜缆列到了 3 m。右上方还有不同外形和速率的主动光缆。长度要连同端点、分接方式和产品代际一起读。

![NVIDIA LinkX 产品组合第 8 页，比较直连、分接和不同端点的线缆选项 [[9]](#ref-9)](images/linkx.png){#fig-phy-linkx}

从整机看，短距离无源连接能省掉一部分端部电功耗。若铜缆束占满风道，减小线径、换主动线缆或将长段改成光纤，又可能提高面板可用带宽密度。比较同一条业务路径时，需要同时计入两端模块、主机 SerDes、处理延迟、可更换部件和实际可布的端口数。

### Redriver、Retimer 与 Gearbox

@fig-phy-extend 第一行的线性 Redriver 用接收均衡器补偿一部分高频损耗，再放大并驱动下一段。它可以使边沿变陡，却没有独立的判决和时钟恢复边界。若输入信号已经带有较大的相位误差或噪声，后半段仍能看到这些损伤。

![三种中间器件分别改变模拟响应、采样时钟边界和通道组织](images/extend.png){#fig-phy-extend}

第二行的 Retimer 先恢复时钟并作出判决，再用新的发送器生成波形。它将一条较难满足预算的路径分为两段可独立验收的信道，新增了接收、恢复和发送的延迟与功耗。实际输出仍有本地时钟噪声和环路传递的抖动。

对照 TI 的 @fig-phy-ti，左侧信号经过 CTLE 和驱动器，右侧多出了 CDR 以及时钟相关路径。决定是否加入 Retimer 时，可以先测哪一段的眼口已经闭合。把 Retimer 放在信号已无法可靠判决的位置，重新驱动也恢复不了正确数据。

![Redriver 与 Retimer 的信号处理路径和眼图，Texas Instruments 第 4 页 [[10]](#ref-10)](images/page62-4.png){#fig-phy-ti}

Gearbox 解决的是两侧通道组织不同的问题。@fig-phy-extend 第三行把四路 100G 与八路 50G 对接。类似地，800G 可以在 $8\times100$ Gbps 与 $4\times200$ Gbps 之间转换，1.6T 可以由八路 200G 承载。这里均按同一层的标称速率计。若两侧编码或 FEC 不同，器件还要处理相应的速率匹配与边界转换。一个芯片可以同时包含 Gearbox 和 Retimer 功能，设计时仍需分别检查通道映射和时钟恢复。

## AI 互联链路性能分析

现在回到 GPU 的发送队列。对一次模型通信，端口要传多少字节、要启动多少轮、最忙的接收端在哪里，都可以从模型切分和物理链路的配置中算出下界。

### 带宽、延迟、距离与能耗

从发送端备好数据到接收端收到最后一位，设消息有效字节数为 $S$，持续有效带宽为 $B_{\mathrm{eff}}$，物理路径长度为 $d$，传播速度为 $v$。忽略排队时，单向传输时间可写成

$$
T_{\mathrm{link}}=T_{\mathrm{fixed}}+\frac{S}{B_{\mathrm{eff}}}+\frac{d}{v}+T_{\mathrm{retry}}.
$$

$T_{\mathrm{fixed}}$ 计入编码、纠错、SerDes 和 Retimer 等流水线启动及排空所需的固定时间。若各级能连续工作，稳定阶段由最慢一级决定吞吐，不能在每一级都加一次完整消息的发送时间。$T_{\mathrm{retry}}$ 只计尚未在有效带宽中体现的额外等待与重放。

假设 $T_{\mathrm{fixed}}=0.5$ μs，$d=2$ m，$v=2\times10^8$ m/s。传播需要 0.01 μs。在 100 GB/s 下，序列化时间与固定加传播时间相等的消息大小为

$$
\begin{aligned}
S_* &= B_{\mathrm{eff}}(T_{\mathrm{fixed}}+d/v)\\
&=51\,000\ \mathrm{B}\approx49.80\ \mathrm{KB}.
\end{aligned}
$$

一行 6144 维 BF16 激活只有 12 KB，序列化需 0.12288 μs。带宽翻倍，也只节省 0.06144 μs。换成 4 MB 的消息，序列化需 41.943 μs，带宽翻倍能省约 20.97 μs。对频繁同步的小消息，减少一次串行依赖往往更有价值。

能耗也要统一测量边界。若每传一个线路比特的增量能耗为 $e_{\mathrm{bit}}$，同一边界内的传输能量与动态功率分别为

$$
\begin{aligned}
E_{\mathrm{comm}}&=N_{\mathrm{bits}}e_{\mathrm{bit}},\\
P_{\mathrm{comm}}&=R_{\mathrm{bit}}e_{\mathrm{bit}}.
\end{aligned}
$$

假设收发两端合计每线路比特消耗 5 pJ，850 Gbps 满载时就是 4.25 W。若向 MAC 交付 4 MB，按 $16/17$ 的效率折算，线路要送 $4\times2^{20}\times8\times17/16$ bit，约耗 178.26 μJ。更多 Lane 还要占用芯片边缘面积、模拟电源和时钟资源。若要估算低利用率时的整端口功耗，还需加上独立测得的静态及空闲功耗。

### 模型并行结构与物理链路映射

@fig-phy-map 左侧，Dense 的张量并行（TP）把矩阵计算拆开，各卡对同一批位置产生部分和。右侧，MoE 的专家并行（EP）按路由结果把不同 Token 送到专家所在设备，再把结果送回。两条路径最终都经过发送队列和链路分发逻辑。即使并行度和 Lane 数恰好都是八，也没有哪条 Lane 专门属于第八个专家。

![Dense TP 与 MoE EP 在链路接口汇合，底层按传输单元分发到 Lane](images/map.png){#fig-phy-map}

对 ViT、DiT 中的并行投影，同样可以从参与交换的激活行数出发。视频生成和世界模型还要看潜空间中有多少时空 Token 跨过设备边界。Prefill 与 Decode 分离时，发送的是随上下文长度增长的 KV Cache。下面固定参考模型的结构，分别计算这些数据到达端口时的大小。

**先看单层 MoE。** @fig-phy-place 只抽出四个专家和来自 GPU 0 的一组 Token。左边四个专家都在本地，右边 E2 和 E3 移到了 GPU 1，红色虚线对应新增的远端路径。左图用来隔离放置的影响，不能由此推出整套模型能装进单卡。

![同一批专家调用在两种放置方式下产生不同的跨卡流量](images/placement.png){#fig-phy-place}

LLMSys-500B-A40 每层有 256 个路由专家和一个共享专家，每个 Token 选 16 个路由专家。实验将路由专家等分到 $P$ 张卡，共享专家在本地执行。单个 SwiGLU 专家的三块 BF16 权重占 $3\times6144\times2176\times2=76.5$ MB。八卡时，每卡这一层的 32 个路由专家占 2448 MB。即使实验最小的四卡配置，一层路由权重也只需每卡 4896 MB。这里只模拟单层，可在假设每卡为该层预留 8 GB 权重空间的条件下容纳共享专家和路由专家。全模型部署还要另外安排其余层、缓存、工作区及主机侧 N-gram 表。

记 $C_{ij}$ 为源卡 $i$ 的 Token 在目标卡 $j$ 上发起的专家调用次数。每次调用发送一行 BF16 激活，即 $D=6144\times2=12\,288$ B。同一 Token 命中同一卡的多个专家时，这里按调用分别发送，不合并副本。排除对角线上的本地调用，得到

$$
\begin{aligned}
S_i^{\mathrm{tx}} &=D\sum_{j\ne i}C_{ij},\\
S_j^{\mathrm{rx}} &=D\sum_{i\ne j}C_{ij},\\
S_{\mathrm{peak}}&=\max\left(\max_i S_i^{\mathrm{tx}},\max_j S_j^{\mathrm{rx}}\right).
\end{aligned}
$$

当各端点都是同速全双工接口，Dispatch 阶段至少需要 $S_{\mathrm{peak}}/B_{\mathrm{eff}}$ 的序列化时间。假设 Combine 每次送回同样大小的结果，通信矩阵转置，峰值不变。两阶段之间有专家计算依赖，合起来需要两次启动。若先按目标卡合并同一 Token 的副本，应改为统计每个目标上不同的 Token 数，不能沿用这张调用矩阵直接乘 $D$。

默认每卡 256 个 Token，每个源卡发起 $256\times16=4096$ 次调用。均匀路由时，每个目标收到其中 512 次，扣除本地后每卡需要发送 3584 份，也就是 42 MB。八条 100 Gbps 净速率 Lane 共同提供 100 GB/s，单阶段需要 $440.40192+0.51=440.91192$ μs。

现在只改变路由。每张源卡前一半 Token 都选择 E0 至 E15，其余仍均匀分布。连续放置时，前 32 个专家全在 GPU 0。@fig-phy-hot 中每行第一格增至 2304，其余格降到 256。第一列剔除 GPU 0 自己后仍有 $7\times2304=16\,128$ 份，单阶段达 189 MB。**全组远端比例仍是 87.5%，最忙接收端的流量却增至 4.5 倍。**

![50% 热点 Token、连续放置与八条活动 Lane 下的路由矩阵、时间线和降宽对照](images/hot.png){#fig-phy-hot}

把专家 $e$ 改放到 $e\bmod P$ 号卡，前 16 个专家就会均匀落到八张卡上，最忙端点回到 42 MB。为了单独观察通信变化，实验把专家计算固定为 20 μs。真实热点还可能让某些专家排队，因而这里的时间线只表示给定计算时长下的串行预算。

**再看另外两种数据来源。** LLMSys-50B 的一次 Ring All-Reduce 若有 $N$ 行激活，按每轮每卡发送 $ND/P$ B、共 $2(P-1)$ 轮计算。取 $P=4,N=4096$，每轮 12 MB，六轮正好 72 MB。LLMSys-500B-A40 的 DSA 缓存则包含 48 层各 576 个元素及 12 份共享索引键，每个位置占 $2[48(512+64)+12\times128]=57$ KB。实验假设把 $N$ 个位置一次迁往另一个端点，未计分页元数据。

在[模型通信实验](labs/link.html?traffic)中，可以先保持默认路由，把八条 Lane 减为四条，再恢复八条，将热点比例调至 50%，切换连续和轮转放置。播放按钮按每条 Lane 每拍分到一个 16 B 逻辑块演示分发次序，拍长不代表真实硬件时钟。曲线给出不同宽度下的通信时间，计算时间只出现在时间线和请求预算里。

<iframe src="labs/link.html?traffic" title="模型分片、专家路由与端口序列化" width="100%" height="1510" style="border:0"></iframe>

均匀路由时，八路与四路的两阶段通信时间分别约为 881.824 μs 和 1762.628 μs。加上 20 μs 计算，在每秒 1000 次请求、请求间完全串行的假设下，八路能在 1 ms 内结束，四路会积压。即使保持八路，连续放置下的热点也会把通信推到 3964.637 μs。此时先把专家分散开，比单纯把 Lane 从八条增加到十六条更有效。

### 链路状态与硬件计数器

遇到吞吐骤降，第一步是记录当前训练出的能力。PCIe 设备可对照 `LnkCap` 和 `LnkSta` 的速度与宽度，沿设备到上游桥逐跳检查。Ethernet 要读当前 Speed、链路状态及 FEC 模式。单个网口报告的速率未必能告诉你模块内部每条 Lane 的状态，这部分通常要结合网卡和交换机的诊断工具。

下面是一组 Linux 只读采样命令。把接口名和 PCI 地址换成待测端点，在稳定流量下对链路两端同时采样。`--include-statistics` 需要相应的 ethtool 和驱动支持。

```bash
iface=ens5f0
bdf=0000:41:00.0
lspci -s "$bdf" -vv | grep -E 'LnkCap:|LnkSta:'
ethtool "$iface"
for sample in 1 2; do
    date +%s
    ethtool --include-statistics --show-fec "$iface"
    ethtool -S "$iface" | grep -Ei 'fec|crc|retry|replay|discard|pause'
    ip -s link show dev "$iface"
    if [ "$sample" = 1 ]; then sleep 10; fi
done
```

Linux 的 FEC 统计 [[11]](#ref-11) 区分已纠正块、不可纠正块和已纠正比特。接口还可能同时提供总计和分 Lane 数据。若十秒内已纠正块增长 5000，只能说速率是 500 块每秒。要估算 BER，仍需同一观察点、同一时间窗的错误比特数和总比特数。驱动没有提供某字段时应记为未知。计数器复位、回绕或中途重新训练的区间要单独处理。

再用相同窗口的字节增量计算利用率。令 $\Delta X$ 为接口发送字节增量，$R$ 为端口单向标称 bit/s，则 $U=8\Delta X/(R\Delta t)$。例如十秒发出 $6\times10^{11}$ B，平均为 60 GB/s，对 800 Gbps 端口是 60%。若接口字节计数不含前导码与帧间隔，这个值表示该统计层的利用率，不能直接解释成线路空闲了 40%。

| 同一窗口内的现象 | 下一步核查 |
|---|---|
| 速率或宽度比预期低 | 比较两端能力、每一跳训练结果、插槽配置和重新训练记录 |
| 纠正块持续增多，集中在某条 Lane | 在相同速率、负载和温度下换线或换端口，看异常是否随部件迁移 |
| 不可纠正块与 CRC、重放或丢包同时增加 | 对齐两端时间戳，区分本地纠错失败与上层恢复，检查尾延迟 |
| 物理计数稳定，发送队列常空 | 核对上游供数、计算间隔、消息大小与并行度 |
| 发送队列积压，少量接收端接近满载 | 比较逐端口字节增量和路由矩阵列和，再查暂停、拥塞及下游处理能力 |

## 总结与思考

回到开篇的四卡归约，755 μs 只覆盖理想序列化。若六轮各用 0.51 μs 启动和传播，即使没有排队也要约 758.03 μs。若只有一条 Lane 失去锁定，接收端将缺少恢复完整数据块所需的一列。此时要看设备是否重新训练到另一种有效模式，不能自行按七条 Lane 折算带宽。只有确认链路仍以预期模式稳定工作，才适合用端点字节数和通信轮次解释剩下的时间差。

可以用两个问题检查自己的判断。

1. 保持总带宽不变，把八条 100G 级通道改成四条 200G 级通道，若都用 PAM4，UI 和奈奎斯特频率各怎样变化？原来的背板还需要补测哪些指标？
2. 在八卡 MoE 实验中，连续放置且热点比例为 50% 时，如果每个 Token 对同一张目标卡只发送一份激活，第一列的远端字节数会减少多少？此时还应如何统计专家计算量？

## 参考与引用

1. []{#ref-1}**技术文章** Ethernet Alliance，[The IEEE 802.3bs 200GbE and 400GbE Architecture](https://ethernetalliance.org/blog/2018/02/13/the-ieee-802-3bs-200gbe-and-400gbe-architecture/)，2018
2. []{#ref-2}**技术讲座** Hongtao Zhang、Brandon Jiao、Yu Liao、Geoff Zhang，[PAM4 Signaling for 56G Serial Link Applications − A Tutorial](https://www.xilinx.com/publications/events/designcon/2016/slides-pam4signalingfor56gserial-zhang-designcon.pdf)，DesignCon 2016
3. []{#ref-3}**技术公告** OIF，[OIF Publishes Common Electrical I/O (CEI) 6.0 IA with New 224G Long Reach and Medium Reach Specifications](https://www.oiforum.com/oif-publishes-common-electrical-i-o-cei-6-0-ia-with-new-224g-long-reach-and-medium-reach-specifications/)，2026
4. []{#ref-4}**工作组提案** Xinyuan Wang、Matt Brown，[800GbE PCS and PMA Baseline Proposals for 100 Gb/s per lane PHYs (Draft)](https://www.ieee802.org/3/df/public/adhoc/logic/22_0623/wang_3df_logic_220623a.pdf)，IEEE 802.3df，2022，wang_3df_logic_220623a
5. []{#ref-5}**技术讲座** PCI-SIG，[PCIe® 6.0 Specification: The Interconnect for I/O Needs of the Future](https://pcisig.com/sites/default/files/files/PCIe%206.0%20Webinar_Final_.pdf)，PCI-SIG® Educational Webinar Series
6. []{#ref-6}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，NVIDIA Reference Architectures
7. []{#ref-7}**用户手册** NVIDIA，[NVIDIA Q32xx and Q34xx XDR 800Gb/s InfiniBand Switch Systems User Manual](https://docs.nvidia.com/networking/display/nvidia-q32xx-and-q34xx-xdr-800gb-s-infiniband-switch-systems-user-manual.pdf)
8. []{#ref-8}**硬件指南** NVIDIA，[Hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html#id7)，NVIDIA DGX GB Rack Scale Systems User Guide
9. []{#ref-9}**产品资料** NVIDIA，[LinkX 400Gb/s Cables & Transceivers Main Deck](https://docs.nvidia.com/linkx-400gbe-ndr-combo-main-portfolio-100g-pam4.pdf)，2024-10-07
10. []{#ref-10}**技术讲座** Texas Instruments，[Redriver and Retimer for 10GbE and Beyond](https://www.ti.com/content/dam/videos/external-videos/en-us/8/3816841626001/6260458716001.mp4/subassets/redriver_and_retimer_for_10gbe_and_beyond_1.pdf)，High Speed Signal Conditioning
11. []{#ref-11}**内核文档** Linux Kernel，[Netlink interface for ethtool](https://docs.kernel.org/networking/ethtool-netlink.html)
