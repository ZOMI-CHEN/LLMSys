<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

---
pagetitle: "6.2 扩展阅读 · 高速串行链路的实现与验证"
---

# 高速串行链路的实现与验证

[返回 6.2 AI 互联物理层与链路](section.qmd)　·　[操作眼图实验](#fig-phy-eyes)　·　[打开带宽计算器](labs/link.html?rate)

## 从并行数据到高速串行互联

芯片内部一次可以读出一整行数据的一部分。到了封装边缘，设计者要决定用多少个引脚、多少个时钟周期把这组数据送到另一颗芯片。

### 芯片并行数据与串行传输

假设片内接口宽 256 bit，时钟频率为 1 GHz，每拍送一个字。一个字恰好容纳 16 个 BF16 元素，连续工作时每秒送出 $256\times10^9$ bit。把这条总线直接拉到板外，采用单端并行传输，仅数据就要 256 个信号引脚，还要安排时钟、电源、地和返回电流路径。封装焊球能否引出，PCB 在有限层数内能否把这些线布通，都关系到成本。

同步并行接口还有一个时间约束。最晚到的那一位必须赶在采样沿前稳定，最早到的下一组数据又必须在保持时间结束后才改变。走线长度、负载和驱动器的差异会使各位到达时间错开，这个偏差称为 skew。时钟周期缩短，同样的偏差会占掉更大比例的采样窗口。

串行器把并行字拆成有序的比特流，接收端的解串器再把各条 Lane 送来的数据恢复为并行字。以四条 Lane 为例，每一条都要独立找准采样时刻，接收端还要消除各路之间的时延差。

若每条 Lane 在同一接口边界能净送 64 Gbps，四条刚好接住片内接口。若 64 Gbps 是原始线速，只有 94% 能传这些数据，四条只能送 240.64 Gbps。连续满速输入时，队列每微秒增加 1920 B。加深队列能吸收短突发，长期仍须提高线速、选择更宽的受支持配置，或让上游暂停发送。

### PHY 分层与 AI 芯片物理互联通路

物理层（Physical Layer，PHY）要保证对端知道哪些位属于同一块、哪些块在传控制信息，以及多个串行通道的数据如何重新拼接。沿 @fig-phy-stack 的两列从上往下看，可以对照两代以太网接口怎样完成这个任务。

![200G 与 400G 以太网的分层对照，Ethernet Alliance 原图 [[1]](#ref-1)](images/ethernet.png){#fig-phy-stack}

物理编码子层（Physical Coding Sublayer，PCS）对数据和控制字符进行块编码、扰码，按规定插入对齐标记并分发数据。在 200GBASE-R 和 400GBASE-R [[1]](#ref-1) 中，前向纠错（FEC）也集成在 PCS 内。接收端要找回码块边界和通道顺序，才能把属于同一码字的数据交给译码器。

物理介质连接子层（Physical Medium Attachment，PMA）负责适配不同宽度和速度的数据通路，可包含复用、解复用、串并转换和时钟恢复等功能。物理介质相关子层（Physical Medium Dependent，PMD）规定面向具体介质的收发特性。换一种铜缆或光接口时，上层仍可使用同样的 MAC 帧格式。

回到 @fig-phy-stack ，先找左右两列共同的 MAC，再向下看 200GMII 和 400GMII 分出的两条路径。PCS 以下仍有 PMA 和 PMD，底部的 MDI 才是连接介质的接口。芯片规格里列出的 SerDes 速率只能说明其中一部分硬件能力。PCIe 和 NVLink 各有自己的层次和接口定义，不能照搬这两列名称。

## 高速 SerDes 与信号传输

沿一条 Lane 看，发送端要把数字序列变成电压，接收端只看到一条已经失真的连续波形。恢复原始数据需要同时确定两件事，每个符号在什么时候采样，采到的幅度又代表什么。

### SerDes 收发硬件架构

@fig-phy-serdes 的上半部画出了发送时钟与数据的关系。锁相环（PLL）以参考时钟为基准产生高速时钟及所需相位。串行器可以用多级复用器逐级缩小并行宽度，末级按相位轮流选出数据。例如 32 路符号输入每路每秒更新 17.5 亿次，交织后即可形成 56 GBd 的符号流。高速时序压力集中在最后几级。

![SerDes 的发送、接收和反馈路径，虚线表示时钟相关连接](images/serdes.png){#fig-phy-serdes}

发送端前馈均衡器（Feed-Forward Equalizer，FFE）让相邻符号共同决定当前驱动强度。考虑两抽头实现，令 $a_k\in\{-1,+1\}$，驱动值为

$$
x_k=\frac{a_k-\alpha a_{k-1}}{1+\alpha},\qquad 0<\alpha<1.
$$

连续两个符号同号时，输出幅度是 $(1-\alpha)/(1+\alpha)$，发生翻转时幅度为 1。取 $\alpha=0.2$，两者分别是 $2/3$ 和 1。这样既能突出边沿，又能把峰值限制在驱动器允许的范围内。代价是长连码的摆幅降低。实际电路可将多个延迟分支接到分段驱动器，按抽头权重叠加电流。图中的串行器、FFE 和 Driver 表示功能关系，抽头计算可以提前在并行域完成。

接收端的模拟前端（AFE）先提供端接、增益和必要的带宽。连续时间线性均衡器（CTLE）调整高低频分量的相对增益。采样器按恢复出的时钟取样，判决器将样值与门限比较。沿 @fig-phy-serdes 下方的蓝色回路看，判决结果先存进寄存器，延迟一到多个符号，再分别乘以抽头系数。求和点从当前输入 $y_k$ 减去这份历史贡献，按主游标 $h_0$ 归一化，最后才判决当前符号。判决反馈均衡器（DFE）最紧张的时序路径就在相邻两次判决之间。

Xilinx [[2]](#ref-2) 在 @fig-phy-quarter 中给出了一个具体实现。左边四个采样保持电路分别使用相差四分之一周期的时钟，中间四个接收分支各负责每四个符号中的一个。右侧反馈逻辑把历史判决送回各分支。这样可降低每个分支的工作频率，却仍要解决相邻符号落在不同分支时的反馈依赖。

![四相采样、四抽头 FFE 与五抽头 DFE，Xilinx DesignCon 2016 第 57 页 [[2]](#ref-2)](images/page62-57.png){#fig-phy-quarter}

同样一个 PAM4 符号，采到 0.68 或 0.98，在门限为 $2/3$ 时都会判成最高电平。第一个样值却只比门限高出约 0.013。直接判决的输出已经丢掉了这段距离，多位模数转换器（ADC）则把它保留下来。数字信号处理器（DSP）可以先对相邻样值做加权求和，再判决符号，还能用幅度误差调节抽头和采样相位。

怎样让数字电路跟上 112 Gbps 的串行输入？沿 @fig-phy-adc 中 Guo 等人 [[3]](#ref-3) 的 7 nm 接收机时钟分支向上看，32 路逐次逼近型（SAR）ADC 错开采样，相邻两路依次接手下一个符号。每个符号采一次，整组要达到 56 GS/s，每路只需 $56/32=1.75$ GS/s。若按每个样值 7 bit 计算，DSP 每轮并行处理 32 个样值，内部数据率就达到 $56\times7=392$ Gbps。

![112 Gbps 接收机的模拟前端、32 路交织 ADC 与时钟环路，Guo 等原论文图 1 [[3]](#ref-3)](images/guo-rx.jpg){#fig-phy-adc}

交织让每个子 ADC 有更长的转换时间，代价是更多的并行运算和校准电路。以图中的 31 抽头数字 FFE 为例，直接实现时每秒要计算约 $31\times56\times10^9$ 个抽头乘积。硬件用并行乘加阵列和流水寄存器分担运算，跨批次还要保存相邻样值。一个抽头的 DFE 仍需上一符号的判决，因而相邻分支要传递判决结果，或先计算几种候选结果再选择。

图中的时钟恢复环路从均衡结果估计采样偏差，滤波后调整采样时钟。各子 ADC 的失调、增益和采样时刻若不一致，即使输入完全相同，也会每隔 32 个样值重复一次偏差。校准电路需要分别累积各路误差，保存修正系数并微调相位。交织路数越多，时钟树负载、布线和寄存器开销也越大。

Segal 等人的 5 nm、224 Gbps 接收机 [[4]](#ref-4) 把交织路数增至 64，前端用电感峰化与源极退化扩展 CTLE 的调节范围，后端配合 16 抽头数字 FFE。此时每个符号只有约 8.93 ps，时钟分配网络也采用电感来抑制抖动。ISSCC 公布的测量条件 [[5]](#ref-5) 是奈奎斯特频率处插入损耗 31 dB，误码率低于 $10^{-5}$。论文标题中的 **1.41 pJ/bit 只覆盖接收机模拟部分**，按 224 Gbps 换算约为 316 mW。估算整个端口还需计入数字处理、发送端和其余通道。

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

假设一个 800G 端口有两种 PAM4 实现，线路到标称速率的效率同取 $16/17$。@fig-phy-rate 的两种接法都要传 850 Gbps。分到八条 Lane，每路为 106.25 Gbps，分到四条则为 212.5 Gbps。每个符号携带两位，单路符号率分别为 53.125 和 106.25 GBd。由 $T_{\mathrm{UI}}=1/R_{\mathrm{baud}}$、$f_N=R_{\mathrm{baud}}/2$ 可得图中的时间与频率。

![相同 800G 标称带宽下，两种单向电接口的 SerDes 数量、单位间隔与奈奎斯特频率](images/lane-rate.png){#fig-phy-rate}

四路方案使每端的收发通道数减半。按每路一对发、一对收计算，高速信号引脚从 32 个减到 16 个，封装出线也更容易。但同样的 1 ps 时序偏差，原来占 0.053 UI，现在占 0.106 UI。原先只在 26.56 GHz 验过的走线，还要检查 53.125 GHz 附近的损耗和反射。若忽略共享电路，只有新通道的单路功耗低于旧通道的两倍，四路方案才更省电。需要额外再生时，还要计入再生器的功耗。这里用相同编码效率隔离通道数的影响，实际接口还要分别核对 FEC 和介质规范。

速率等级还要和传输范围（reach）一起读。OIF 的通用电气接口（CEI）按使用场景规定发送端、参考信道和接收端的要求。延续 112G 级接口按距离划分应用的思路，CEI 6.0 [[6]](#ref-6) 中的 CEI-224G-MR-PAM4 面向芯片间等中距离连接，CEI-224G-LR-PAM4 则覆盖高速背板、铜缆等长距离场景。同为 224G，选型时仍需比较测试参考面之间的损耗、抖动以及接收机能处理的信道条件。

OIF 在 OFC 2026 展示的长距离接口对比见 @fig-phy-lr。沿三列读下去，铜缆距离设计目标从 3 m、2 m 缩短到 1 m。56G 和 112G 列分别给出 14 GHz 处 30 dB、28 GHz 处 28 dB，参考面都在两端封装焊球（Ball）处。224G 列的 40 dB 对应 56 GHz，参考面移到两端裸片凸点（Bump），两侧封装也算进去了。拿 40 减去 28，得不到线缆多出的可用预算。

![CEI 长距离电接口的参考面、插入损耗与距离目标，OIF OFC 2026 第 14 页 [[7]](#ref-7)](images/oif-lr.png){#fig-phy-lr}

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

可以在下方实验中比较三种路径。短信道直接判决，长信道在两端加入 FFE 和接收均衡，分段再生则在中间做一次完整判决，再把恢复的符号重新发出。若第一段已经判错，第二段即使波形很干净，也可能把错误符号送到终点。

[信号实验](labs/link.html?eyes)固定随机种子，用同一串 16,384 bit 分别构造 NRZ 和 Gray 编码 PAM4。幅度归一到 $[-1,1]$，时间以 UI 为单位。若一个 UI 内驱动值为 $x_k$，起点电压为 $v_k$，则任意相位 $u$ 的信道输出为

$$
\begin{aligned}
v_k(u)&=x_k+(v_k-x_k)e^{-u/\tau},\\
v_{k+1}&=v_k(1).
\end{aligned}
$$

默认 $\tau=0.65$，TX FFE 取 $\alpha=0.12$，CTLE 使等效时间常数降到 $\tau/1.6$。在所选采样相位（默认 $u=0.75$）处计算主游标与第一后游标，DFE 仅减去第一项反馈。采样抖动取标准差 0.04 UI 的高斯变量，相位截在当前 UI 内。每次调整相位都会重算均衡参数，实验不模拟 CDR 的锁定过程。

比较 NRZ 和 PAM4 时固定符号率与发送峰峰值，PAM4 的原始比特率是 NRZ 的两倍。噪声每个符号独立抽取一次，在该 UI 内保持不变。参考 SNR 定义为原始符号平均功率与注入噪声方差之比，NRZ 功率为 1，PAM4 为 $5/9$。相同参考 SNR 下两种调制注入的噪声方差不同，曲线不能用于推断器件的绝对功耗或所需信噪比差值。开启 CTLE 时用 1.25 倍的噪声标准差近似噪声增强。开启 Retimer 时，每段时间常数取原值的一半，分别注入噪声和抖动。这个分段假设用于比较判决结构，无法由它推算真实铜缆的可达米数。

@fig-phy-eyes 默认显示同一组 PAM4 符号。左列看 FFE 对翻转的加强，中列看信道输出，右列看判决器内部输入。沿 0.75 UI 竖线看相邻轨迹之间的空隙，可以比较三个眼口的眼高。沿 $-2/3$、0、$+2/3$ 三条门限横向看，则能比较容许的采样时间范围。右列经过主游标归一化，开启 DFE 后还扣除了历史反馈，无法在 PCB 上直接测到。

读数取每个眼窗的第一个 UI。对每道门限，按发送电平把 200 条轨迹分成上下两组。眼高取名义采样处上组最低值与下组最高值之差，重叠时记零。眼宽取门限仍在两组之间、包含名义相位的连续采样区间，按 $1/24$ UI 网格的首末点之差估计。默认中眼高约 0.130、宽约 0.167 UI，下眼已闭合。这是有限样本的几何读数，不能代替指定误码率下的合规测量。

默认第一个符号应为 $-1/3$，实际在 0.801 UI 采到约 $-0.706$，已越过 $-2/3$ 门限，因而被判为 $-1$。红点来自这次采样。把 DFE 关掉，观察实验框内与 @fig-phy-serdes 对应的反馈支路变灰，再打开 Retimer 观察中间判决与再发送。此时眼图和红点只看末段，收发比特和 BER 则比较两端，第一段造成的差错也会计入。

::: {#fig-phy-eyes}

<iframe src="labs/link.html?eyes" title="SerDes 波形、眼图与判决误差" width="100%" height="1350" style="border:0"></iframe>

波形与眼图交互实验。上排为前 16 UI 的波形，下排叠加 200 个双 UI 窗口。点击眼图或拖动滑条可改变名义采样相位（[独立运行](labs/link.html?eyes)）

:::

先把采样相位从 0.75 UI 调到 0.50 UI。保持比特、噪声和抖动序列不变，中眼高度从约 0.130 收窄到 0.024，错误比特从 59 增至 184。波形还没充分稳定，判决器就提前取了样。

点击“重置”，将时间常数调到 0.25 UI 并关闭所有处理，再升到 0.65 UI，依次打开 FFE、CTLE 和 DFE。在 20 dB、0.65 UI 下，PAM4 直接判决错了 1975 bit，三种均衡全开后错了 59 bit，再加入分段再生后错了 33 bit。沿曲线向右看，即使把参考 SNR 提到 32 dB，未均衡的 PAM4 仍错了 1933 bit。此时决定判决结果的主要因素是相邻符号留下的尾部，继续降低随机噪声的收益很小。

在相同的均衡配置下，NRZ 在 20 dB 这批样本中没有出现错误。若每一位独立且出错概率恒为 $p$，连续 $N$ 位零错误的概率是 $(1-p)^N$。令它等于 0.05，单侧 95% 上界为 $1-0.05^{1/N}\approx3/N$，这里约为 $1.83\times10^{-4}$。遇到突发误码时连独立假设都需要重新检查。验证真实 112G 或 224G 接口还需要实测 S 参数、器件模型、规定的压力条件和长时间误码测试。

### BER、FEC、CRC 与 Retry

比特误码率（BER）按观察点上错误位数除以所检查的总位数计算。假设一组通道合计原始速率是 800 Gbps，纠错前的 Pre-FEC BER 为 $10^{-6}$，每秒平均会有

$$
8\times10^{11}\times10^{-6}=8\times10^5
$$

个原始错误比特。这里的 800 Gbps 是假设的原始速率。若按开篇八条 Lane 的线路侧计数，分母应换成 850 Gbps。接收器随后会利用码字中的冗余信息做前向纠错。纠错后的残余比特错误率称为 Post-FEC BER。译码器声明无法纠正的码字还有单独的计数，一个码字可能包含多处错误。

以 RS(544,514) [[8]](#ref-8) 为例，每个码字符号有 10 bit，514 个信息符号加上 30 个校验符号。最小距离为 $544-514+1=31$，未知错误位置时可保证纠正 $\lfloor(31-1)/2\rfloor=15$ 个错误符号。这里的符号属于有限域，与一个 PAM4 电平承载的两位含义不同。16 个错位若集中在两个 RS 符号里仍可纠正，若分散在 16 个符号里就超出了保证范围。

因此，即使 Pre-FEC BER 相同，误码的聚集方式也会改变交付结果。交织把相邻线路数据分摊到不同码字，有机会让一次突发落在每个码字纠错能力以内。代价是两端要按确定的顺序收集、分配和恢复这些符号。

FEC 尝试就地修复受损的数据，接着循环冗余检查（CRC）检测数据完整性。CRC 失败时，支持链路重放的协议可以根据序号从发送缓冲区取回原数据。普通 Ethernet 帧校验失败通常导致丢帧，后续恢复取决于上层机制。即便在支持重传的链路上，偶发重传也可能让等待最慢一张卡的同步操作出现长尾。

PCIe FLIT 的字节布局与重放粒度见 [6.3 PCIe 与 CXL 互联架构](../03-PCIeCXL/section.qmd#fig-phy-flit)。

## Lane、Link 与端口带宽

从一列字节扩展到整个端口，首先要知道各列如何并行工作，然后才能判断规格表里的数字已经扣除了哪些开销。

### 多 Lane 聚合与数据对齐

以 PCIe 为例，一条 Lane 含一对发送差分线和一对接收差分线。@fig-phy-lanes 中，蓝色箭头把数据从 A 送到 B，绿色箭头同时把另一组数据送回来。四条 Lane 合成一条 x4 Link。Port 是设备对外提供连接的接口，其支持的最大宽度和当前 Link 训练出的宽度可能不同。

![两端各用四组 SerDes 构成一条全双工 x4 Link](images/lanes.png){#fig-phy-lanes}

发送端可以把连续块轮流分给四条 Lane。编号为 $j$ 的块在第 $\lfloor j/4\rfloor$ 轮走第 $j\bmod4$ 条 Lane。接收时，每条 Lane 的恢复时钟相位、走线长度和内部流水线深度都有差异。仅确认每一条 Lane 内部的次序正确，还无法保证跨 Lane 的数据属于同一轮。

例如，四条 Lane 上依次到达 B0、B1、B2 和 B3。最先到达的 B0 需要在先入先出缓冲区（FIFO）中等待 B1、B2 和 B3。实际 PCS 可以根据周期性对齐标记识别 Lane 编号和相对位置，再调整各 FIFO 的读指针。若最大偏差为 $\Delta t$、每条 Lane 的块间隔为 $T_b$，仅吸收偏差就需预留至少 $\lceil\Delta t/T_b\rceil$ 个块的位置，实际还要留时钟漂移等余量。

逻辑 Lane 描述编码块的分发次序，物理 Lane 则在特定接口上传输信号。两者之间可以复用或变换宽度。@fig-phy-pcs 左侧从 64B/66B 编码走到 256B/257B 转码，再经历扰码、对齐标记插入、FEC 和交织分发。右侧提到允许 PCS Lane 映射到不同物理 Lane。这份 IEEE 802.3df 工作组材料 [[8]](#ref-8) 是架构提案，图中的八路组织对应所讨论的 100 Gb/s 每 Lane 方案。

![800GbE 发送 PCS 的处理次序，Wang 与 Brown 基线提案第 8 页 [[8]](#ref-8)](images/page62-8.png){#fig-phy-pcs}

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

**PCIe 6.0 x16。** 64 GT/s 档的物理符号率仍是 32 GBd。每个 PAM4 符号带 2 bit，64 这个数已经包含了调制带来的倍增。原始单向带宽为 $16\times64/8=128$ GB/s，双向合计 256 GB/s。按 [6.3 的 FLIT 字段划分](../03-PCIeCXL/section.qmd#fig-phy-flit) [[9]](#ref-9)，

$$
B_{\mathrm{TLP,max}}=128\times\frac{236}{256}=118\ \mathrm{GB/s}.
$$

每个 FLIT 在 x16 上占用 $256/(128\times10^9)=2$ ns，在 x8 上需要 4 ns。这个时间只计串行发送。236 B 中还有 TLP 自己的包头等开销，小事务和填充也会降低张量数据的占比。

**PCIe 7.0 x16。** PCI-SIG [[10]](#ref-10) 保留 PAM4 和 FLIT，把符号率从 32 GBd 提到 64 GBd，对应 128 GT/s。于是单向原始带宽为

$$
B_{\mathrm{PCIe7,raw}}=\frac{16\times128}{8}=256\ \mathrm{GB/s}.
$$

这个数字恰好等于上一代的双向合计。比较两代设备时，要先把方向和协议开销对齐。

**800GbE。** @fig-phy-pcs 中四个 66 bit 块携带 $4\times64=256$ bit 的原始内容，转码后占 257 bit。原先的同步头已经转换，不再额外乘一次 $64/66$。把转码和 RS 码率相乘，得到

$$
\begin{aligned}
B_{\mathrm{raw}} &=8\times53.125\times2=850\ \mathrm{Gbps},\\
\eta &=\frac{256}{257}\frac{514}{544}=\frac{16}{17},\\
B_{\mathrm{MAC}} &=850\times\frac{16}{17}=800\ \mathrm{Gbps}.
\end{aligned}
$$

线路与 MAC 相差的 50 Gbps 可以逐项核算。沿接收方向先扣除 FEC 冗余，$850\times514/544=803.125$ Gbps，再扣除转码开销 3.125 Gbps，余下 800 Gbps。这是连续速率匹配口径，标记插入等由相应的空闲字符调整配合。MAC 帧头、帧间隔以及上层协议仍会占去一部分服务能力。

[带宽计算器](labs/link.html?rate)默认停在这个工作点。将 Lane 数减至四条，观察满足同一目标还缺多少条通道。再将符号率提高到 106.25 GBd，就能复现 @fig-phy-rate 的四路方案。若把调制改成 NRZ 而保持符号率不变，每条 Lane 的容量还会再减半。滑条允许组合抽象参数，实际设备还需支持对应的端口模式。

### PCIe、NVLink、Ethernet 与 InfiniBand

读规格表时，先在数字旁边写下它属于哪个对象。NVIDIA GB200 NVL72 的每个 GPU [[11]](#ref-11) 有 18 条第五代 NVLink，合计双向 1800 GB/s。按收发对称折算，每条 Link 单向 50 GB/s，每 GPU 单向合计 900 GB/s。一个远端 GPU 能拿到多少还取决于它们之间的路径和同时发生的其他通信。

InfiniBand XDR 的 4X 端口 [[12]](#ref-12) 则把四条 200G 级 Lane 组织成一个标称 800 Gbps 的接口。它和上面的八路 800GbE 都能写成 100 GB/s，单 Lane 的工作条件却不同。下表保留各自的计量边界，便于检查换算。

| 互联 | 计量对象 | 单向带宽 | 计量边界 |
|---|---|---:|---|
| PCIe 5.0 | x16 Link | 63.015 GB/s | 扣除 128b/130b |
| PCIe 6.0 | x16 Link | 128 GB/s | 原始，TLP 区域至多 118 GB/s |
| PCIe 7.0 | x16 Link | 256 GB/s | 原始，未扣 FLIT 开销 |
| NVLink 5 | 单 GPU 的 18 条 Link | 900 GB/s | 双向标称值折半 |
| 800GbE | 单端口 | 100 GB/s | MAC 标称 |
| InfiniBand XDR | 单 4X 端口 | 100 GB/s | 端口标称 |

把表中任一项代入模型性能估算前，还要确认数据会经过哪些接口。例如 GPU 经过独立网卡向外发送时，即使网络端口可提供 100 GB/s，若数据必须先走一条 PCIe 5.0 x16，持续吞吐上限已被前一段限制在约 63 GB/s 以下。

## 链路状态与硬件计数器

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

Linux 的 FEC 统计 [[13]](#ref-13) 区分已纠正块、不可纠正块和已纠正比特。接口还可能同时提供总计和分 Lane 数据。若十秒内已纠正块增长 5000，只能说速率是 500 块每秒。要估算 BER，仍需同一观察点、同一时间窗的错误比特数和总比特数。驱动没有提供某字段时应记为未知。计数器复位、回绕或中途重新训练的区间要单独处理。

再用相同窗口的字节增量计算利用率。令 $\Delta X$ 为接口发送字节增量，$R$ 为端口单向标称 bit/s，则 $U=8\Delta X/(R\Delta t)$。例如十秒发出 $6\times10^{11}$ B，平均为 60 GB/s，对 800 Gbps 端口是 60%。若接口字节计数不含前导码与帧间隔，这个值表示该统计层的利用率，不能直接解释成线路空闲了 40%。

| 同一窗口内的现象 | 下一步核查 |
|---|---|
| 速率或宽度比预期低 | 比较两端能力、每一跳训练结果、插槽配置和重新训练记录 |
| 纠正块持续增多，集中在某条 Lane | 在相同速率、负载和温度下换线或换端口，看异常是否随部件迁移 |
| 不可纠正块与 CRC、重放或丢包同时增加 | 对齐两端时间戳，区分本地纠错失败与上层恢复，检查尾延迟 |
| 物理计数稳定，发送队列常空 | 核对上游供数、计算间隔、消息大小与并行度 |
| 发送队列积压，少量接收端接近满载 | 比较逐端口字节增量和路由矩阵列和，再查暂停、拥塞及下游处理能力 |

## 参考与引用

1. []{#ref-1}**技术文章** Ethernet Alliance，[The IEEE 802.3bs 200GbE and 400GbE Architecture](https://ethernetalliance.org/blog/2018/02/13/the-ieee-802-3bs-200gbe-and-400gbe-architecture/)，2018
2. []{#ref-2}**技术讲座** Hongtao Zhang、Brandon Jiao、Yu Liao、Geoff Zhang，[PAM4 Signaling for 56G Serial Link Applications − A Tutorial](https://www.xilinx.com/publications/events/designcon/2016/slides-pam4signalingfor56gserial-zhang-designcon.pdf)，DesignCon 2016
3. []{#ref-3}**论文** Huanan Guo、Yufeng Yao、Jiazhen Ni、Xiang Gao，[A 112 Gbps DSP-based PAM4 SerDes receiver with a wide band equalization tuning AFE in 7 nm FinFET](https://www.jos.ac.cn/en/article/doi/10.1088/1674-4926/25030001)，Journal of Semiconductors，2025，46(6)，062204
4. []{#ref-4}**论文** Yoav Segal 等，[A 1.41pJ/b 224Gb/s PAM-4 SerDes Receiver with 31dB Loss Compensation](https://doi.org/10.1109/ISSCC42614.2022.9731794)，ISSCC 2022，114–116
5. []{#ref-5}**会议资料** IEEE，[ISSCC 2022 Press Kit](https://www.isscc.org/s/ISSCC2022PressKit.pdf#page=28)，Session 6，2022
6. []{#ref-6}**技术公告** OIF，[OIF Publishes Common Electrical I/O (CEI) 6.0 IA with New 224G Long Reach and Medium Reach Specifications](https://www.oiforum.com/oif-publishes-common-electrical-i-o-cei-6-0-ia-with-new-224g-long-reach-and-medium-reach-specifications/)，2026
7. []{#ref-7}**技术讲座** OIF，[Energy Efficient Interfaces Driving Optical Interconnect Specs for AI](https://www.oiforum.com/wp-content/uploads/OIF_EEI_Panel_OFC26.pdf#page=14)，OFC 2026，第 14 页
8. []{#ref-8}**工作组提案** Xinyuan Wang、Matt Brown，[800GbE PCS and PMA Baseline Proposals for 100 Gb/s per lane PHYs (Draft)](https://www.ieee802.org/3/df/public/adhoc/logic/22_0623/wang_3df_logic_220623a.pdf)，IEEE 802.3df，2022，wang_3df_logic_220623a
9. []{#ref-9}**技术讲座** PCI-SIG，[PCIe® 6.0 Specification: The Interconnect for I/O Needs of the Future](https://pcisig.com/sites/default/files/files/PCIe%206.0%20Webinar_Final_.pdf)，PCI-SIG® Educational Webinar Series
10. []{#ref-10}**技术问答** PCI-SIG，[PCIe 7.0 Specification: Next-Generation Performance to Meet the Needs of Advanced AI Applications Webinar Q&A](https://pcisig.com/blog/pcie-70-specification-next-generation-performance-meet-needs-advanced-ai-applications-webinar)
11. []{#ref-11}**参考架构** NVIDIA，[System Hardware & Components](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components)，NVIDIA Reference Architectures
12. []{#ref-12}**用户手册** NVIDIA，[NVIDIA Q32xx and Q34xx XDR 800Gb/s InfiniBand Switch Systems User Manual](https://docs.nvidia.com/networking/display/nvidia-q32xx-and-q34xx-xdr-800gb-s-infiniband-switch-systems-user-manual.pdf)
13. []{#ref-13}**内核文档** Linux Kernel，[Netlink interface for ethtool](https://docs.kernel.org/networking/ethtool-netlink.html)
