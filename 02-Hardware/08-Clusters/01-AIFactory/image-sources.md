<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.1 从 HPC 到 AI 数据中心 · 图片来源清单

[逐页索引](lecture-pages.md) · [课件原图与导出坐标](course-images.md) · [资料](reference.md)

**使用范围**　作者截图按本节语义重绘。第三方照片、图表和组合图中的原图仍归原权利人，draw.io 源文件只代表编排或示意可编辑。来源核对与出版授权分开记录。下列链接用于追溯，未取得单独授权的第三方素材在正式出版前须核对用途和版本，不能把本仓库许可直接套用到原图。

共 86 幅，含 48 幅直接取自七讲的图或图组。第 1 讲第 10 页原图给出的 AI 算力约 108 ZFLOPS，华为公开预测只用于核对增长倍数与数量级。课件中已有的标记与署名随原图保留。技术对照链接用于核查系统或图示含义，不等同于单张照片的首次发表或出版许可。未确认单图首发者的项目以原课件页为可追溯来源。

**01**　[全球数据量与通用、AI 算力需求的预测](images/course-demand.png) · [01Define.pptx](01Define.pptx) 第 10 页 · image15.png。

- 对照资料　**技术文档** [华为 · Computing 2030](https://www.huawei.com/en/giv/computing-2030)

**02**　[算天、算地、算人、算物](images/course-domains.png) · [01Define.pptx](01Define.pptx) 第 26 页 · 原课件同版 PDF 组合图导出，区域 22,210,936,471。

- 对照资料　[Event Horizon Telescope · M87](https://eventhorizontelescope.org/press-release-april-10-2019)

- 对照资料　[NVIDIA Earth-2](https://www.nvidia.com/en-us/high-performance-computing/earth-2/)

**03**　[Frontier 机房与笔形分区](images/frontier-pencils.png) · [draw.io](images/frontier-pencils.drawio)

(a) [ORNL，Frontier 机房](https://nccs.ornl.gov/)，取自本节 frontier-hardware.drawio 的机房原片。(b) 据 [Yeung 与 Ravikumar，NASA AMS，2024，第 9、32 页](https://www.nas.nasa.gov/assets/nas/pdf/ams/2024/AMS_20240627_Yeung-Ravikumar.pdf#page=9) 自绘。两个方向各突出一个进程的本地数据，不表示把一整条数据直接旋转。计算规模与科研可视化参见 [4]。

**1.2 补充图集**　[science-workloads](images/science-workloads.png) · [draw.io](images/science-workloads.drawio) · 可编辑组图或示意图

六类科学计算。(a) 滑铁卢大学的机翼流场 [5] 与 Georgia Tech 的湍流压力脉动 [4]。(b) WRF 分区 [6] 与神威 CAM、CLM 耦合计算的气压场 [7]。(c) MFEM 弹性梁 [8] [9]。(d) Millennium 暗物质分布 [10]。(e) 神威硅纳米线温度场 [7]。(f) CGYRO 等离子体湍流，General Atomics / ORNL [11]

(a) 右为 Georgia Tech 在 Frontier 上的压力脉动等值面及放大图。(b) 右为 Fu 等 2016 年图 3，(e) 为同文图 8，分别在 PDF 第 8、12 页。(c) 左用 MFEM 的 ex2-beam-quad2，右为三维问题。(d) Springel 等，2005，同一尺度 D，先 z=1.4 后 z=0。swPHoToNs 仅为正文算法出处。(f) Emily Belli / General Atomics 与 Jill Hemman / ORNL、美国能源部。

- [5] **工程实例** [University of Waterloo，Mathematical modelling and computational fluid dynamics informing aeronautic sustainability](https://uwaterloo.ca/news/mathematics/mathematical-modelling-and-computational-fluid-dynamics)
- [4] **科研可视化** [Georgia Tech / OLCF，The New Frontier of Fluid Turbulence Simulations，2026](https://www.olcf.ornl.gov/2026/02/09/the-new-frontier-of-fluid-turbulence-simulations-35-trillion-grid-points/)
- [6] **用户指南** [NCAR，WRF Software & Computation](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/wrf_software.html#computation)
- [7] **论文** [Fu 等，The Sunway TaihuLight Supercomputer: System and Applications，2016](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，[论文全文](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4)
- [8] **教程** [MFEM，Serial Tutorial，Example 2](https://mfem.org/serial-tutorial/)
- [9] **应用案例** [MFEM，Example 2: Linear Elasticity](https://mfem.org/examples/#example-2-linear-elasticity)
- [10] **科研可视化** [Springel 等，The Millennium Simulation，2005，暗物质密度切片](https://wwwmpa.mpa-garching.mpg.de/galform/virgo/millennium/)
- [11] **科研可视化** [Belli、Hemman，Frontier Supercomputer Shines New Light on the Secret to Self-Heating Fusion Plasma，OLCF，2026](https://www.olcf.ornl.gov/2026/12/15/frontier-supercomputer-shines-new-light-on-the-secret-to-self-heating-fusion-plasma/)
- [12] **程序实例** [MFEM 4.9，PETSc Parallel Elasticity Example](https://docs.mfem.org/4.9/petsc_2ex2p_8cpp_source.html)
- 分图原件　[压力脉动](https://www.olcf.ornl.gov/wp-content/uploads/pos_neg_press_32k-scaled.png) · [弹性梁](https://mfem.org/img/tutorial/ex2-beam-quad2.png) · [z=1.4](https://wwwmpa.mpa-garching.mpg.de/galform/virgo/millennium/seqD_037a_half.jpg) · [z=0](https://wwwmpa.mpa-garching.mpg.de/galform/virgo/millennium/seqD_063a_half.jpg) · [CGYRO](https://www.olcf.ornl.gov/wp-content/uploads/CGYRO.jpg)

**04**　[任务分时与多核并行](images/course-concurrency.png) · [01Define.pptx](01Define.pptx) 第 17 页 · 原课件同版 PDF 组合图导出，区域 42,38,898,512。

**05**　[主板、机内部件与机柜](images/course-board-rack.png) · [01Define.pptx](01Define.pptx) 第 22 页 · 原课件同版 PDF 组合图导出，区域 44,194,900,495。

**06**　[不同规模计算集群的应用](images/course-scale.png) · [01Define.pptx](01Define.pptx) 第 23 页 · 原课件同版 PDF 组合图导出，区域 7,190,946,409。

**07**　[dc-gallery](images/datacenter-gallery.png) · [draw.io](images/datacenter-gallery.drawio) · 可编辑组图或示意图

三类计算设施与系统设计目标。(a) Summit，ORNL [18]，(b) Google 数据中心，Connie Zhou [19]，(c) xAI Colossus，ServeTheHome [20]。下方比较典型架构，各类系统可以共用技术

- [18] **照片** ORNL，Tom’s Hardware，[Summit supercomputer gets virtual farewell on Zoom — supercomputer going full tilt until last possible moment](https://www.tomshardware.com/tech-industry/supercomputers/summit-supercomputer-gets-virtual-farewell-on-zoom-supercomputer-going-full-tilt-until-last-possible-moment)
- [19] **照片** Google，Connie Zhou，[Google’s data centers: an inside look](https://blog.google/innovation-and-ai/infrastructure-and-cloud/global-network/googles-data-centers-inside-look/)，2012
- [20] **照片** ServeTheHome，Tom’s Hardware，[First in-depth look at Elon Musk’s 100,000 GPU AI cluster — xAI Colossus reveals its secrets](https://www.tomshardware.com/desktops/servers/first-in-depth-look-at-elon-musks-100-000-gpu-ai-cluster-xai-colossus-reveals-its-secrets)

六维对照为作者归纳。编程与调度的对照另存为[补充图](images/software-stacks.drawio)。

- [55] **标准** [MPI Forum，MPI 4.1](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/mpi41-report.htm)
- [91] **系统论文** Verma 等，[Large-scale cluster management at Google with Borg](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/)，EuroSys 2015
- [89] **论文** [Zhang 等，Fuxi: a Fault-Tolerant Resource Management and Job Scheduling System at Internet Scale，PVLDB 2014](https://eprints.whiterose.ac.uk/id/eprint/91136/1/vldb2014.pdf)

**08**　[Xeon 与 Opteron](images/course-processors.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 9 页 · 原课件同版 PDF 组合图导出，区域 60,203,871,479。

**09**　[Tesla 加速卡与并行计算阵列](images/course-tesla.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 12 页 · 原课件同版 PDF 组合图导出，区域 50,199,927,478。

**10**　[tianhe-node](images/tianhe-node.png) · [draw.io](images/tianhe-node.drawio) · 可编辑组图或示意图

天河二号初版，(a) 主处理器和众核协处理器，(b) 计算刀片的两半。Dongarra 2013 年考察报告图 1、2 [22]

- [22] **考察报告** [Dongarra，Visit to the National University for Defense Technology Changsha, China，2013](https://www.netlib.org/utk/people/JackDongarra/PAPERS/tianhe-2-dongarra-report.pdf)

**11**　[sunway-chip](images/sunway-chip.png) · 原始资料配图

SW26010 的四个核心组、各组内存控制器和片上网络，Fu 等 2016 年原论文图 2 [7]

- [7] **论文** [Fu 等，The Sunway TaihuLight Supercomputer: System and Applications，2016](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，[论文全文](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4)

**12**　[sunway-machine](images/sunway-machine.png) · [draw.io](images/sunway-machine.drawio) · 可编辑组图或示意图

神威·太湖之光，(a) 国家超级计算无锡中心实景 [25]，(b) 从计算超节点到存储与管理系统，Fu 等图 1 [7]

- [25] **系统与照片** [国家超级计算无锡中心，神威·太湖之光](https://www.nsccwx.cn/about/74.html)
- [7] **论文** [Fu 等，The Sunway TaihuLight Supercomputer: System and Applications，2016](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，[论文全文](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4)

**13**　[鲲鹏 920 与服务器](images/course-kunpeng.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 15 页 · 原课件同版 PDF 组合图导出，区域 54,184,900,503。

**14**　[fugaku-machine](images/fugaku-machine.png) · [draw.io](images/fugaku-machine.drawio) · 可编辑组图或示意图

富岳的 (a) 计算机房，The Next Platform [27] 与 (b) A64FX 处理器，RIKEN / Fujitsu [26]

- [27] **照片** [The Next Platform，With Fugaku Supercomputer Installed, RIKEN Takes On Coronavirus](https://www.nextplatform.com/hpc/2020/05/18/with-fugaku-supercomputer-installed-riken-takes-on-coronavirus/1657973)
- [26] **系统资料** [RIKEN，About Fugaku](https://www.r-ccs.riken.jp/en/fugaku/about/)

**15**　[hpc-comparison](images/hpc-comparison.png) · [draw.io](images/hpc-comparison.drawio) · 作者本轮截图 1 重绘

四种节点分工，(a) 天河二号初版 [22]，(b) 神威·太湖之光 [7]，(c) 富岳 [26] [28]，(d) Frontier [29] [30]。年份取各系统首次登顶 TOP500 的年份，连线表示协作关系，省略内部端口

- [22] **考察报告** [Dongarra，Visit to the National University for Defense Technology Changsha, China，2013](https://www.netlib.org/utk/people/JackDongarra/PAPERS/tianhe-2-dongarra-report.pdf)
- [7] **论文** [Fu 等，The Sunway TaihuLight Supercomputer: System and Applications，2016](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，[论文全文](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4)
- [26] **系统资料** [RIKEN，About Fugaku](https://www.r-ccs.riken.jp/en/fugaku/about/)
- [28] **榜单** [TOP500，June 2020，Fugaku](https://top500.org/lists/top500/2020/06/)
- [29] **架构讲义** Scott Atchley，[Frontier’s Architecture](https://www.olcf.ornl.gov/wp-content/uploads/Frontiers-Architecture-Frontier-Training-Series-final.pdf)，ORNL，Preparing For Frontier Training Series，2022 年 7 月 12 日
- [30] **基准记录** TOP500，[TOP500 List - June 2022](https://top500.org/lists/top500/list/2022/06/?page=1)
- [23] **榜单** [TOP500，June 2013 Highlights](https://www.top500.org/lists/top500/2013/06/highlights/)

**16**　[从榜单看性能、加速器、互联和能效](images/top500-trends.png) · [draw.io](images/top500-trends.drawio) · [统计及 14 份工作簿链接](images/top500-trends.csv)

(a) TOP500 首位的 HPL 与峰值，(b)(c) 按台数分组，(d) 两榜首位分别取功率与能效。作者按官方工作簿统计，字段与口径见 [2.1 资料说明](reference.md)。

- [31] **历史榜单** TOP500，[List Archive](https://www.top500.org/lists/top500/)，2014–2026 年隔年 6 月各期完整榜单，Rmax、Rpeak、Power、Accelerator/Co-Processor、Interconnect 与 Interconnect Family
- [32] **历史榜单** TOP500，[Green500](https://www.top500.org/lists/green500/)，同期各榜第一名的 HPL 能效

**17**　[以太网与 Myrinet 适配器](images/course-nics.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 20 页 · 原课件同版 PDF 组合图导出，区域 20,215,933,508。

- 对照资料　**论文** [Boden 等，Myrinet: A Gigabit-per-Second Local Area Network，IEEE Micro，1995](https://www.computer.org/csdl/magazine/mi/1995/01/m1029/13rRUwfZC2z)

**18**　[高速交换设备与主机通道适配器](images/course-adapters.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 21 页 · 原课件同版 PDF 组合图导出，区域 19,251,929,499。

- 对照资料　**架构讲义** Scott Atchley，[Frontier’s Architecture](https://www.olcf.ornl.gov/wp-content/uploads/Frontiers-Architecture-Frontier-Training-Series-final.pdf)，ORNL，Preparing For Frontier Training Series，2022 年 7 月 12 日

**19**　[hpc-networks](images/hpc-networks.png) · [draw.io](images/hpc-networks.drawio) · 拓扑示意与硬件实例

上部比较 (a) Mesh / Torus、(b) Fat-Tree、(c) Dragonfly。下部按代表性论文或系统年份列出互联实例，各行与三种拓扑没有逐列对应关系

- [74] **系统档案** [NASA Spinoff，Beowulf，2020](https://spinoff.nasa.gov/Spinoff2020/it_1.html)
- [34] **论文** [Boden 等，Myrinet: A Gigabit-per-Second Local Area Network，IEEE Micro，1995](https://www.computer.org/csdl/magazine/mi/1995/01/m1029/13rRUwfZC2z)
- [35] **论文** [Petrini 等，The Quadrics Network (QsNet): High-Performance Clustering Technology，2001](https://frachtenberg.com/eitan/pubs/papers/petrini01%3Aqsnet.pdf)
- [22] **考察报告** [Dongarra，Visit to the National University for Defense Technology Changsha, China，2013](https://www.netlib.org/utk/people/JackDongarra/PAPERS/tianhe-2-dongarra-report.pdf)
- [26] **系统资料** [RIKEN，About Fugaku](https://www.r-ccs.riken.jp/en/fugaku/about/)
- [36] **系统资料** [OLCF，Summit，双轨 EDR InfiniBand 与计算节点](https://www.olcf.ornl.gov/olcf-resources/compute-systems/summit/)
- [29] **架构讲义** Scott Atchley，[Frontier’s Architecture](https://www.olcf.ornl.gov/wp-content/uploads/Frontiers-Architecture-Frontier-Training-Series-final.pdf)，ORNL，Preparing For Frontier Training Series，2022 年 7 月 12 日

**20**　[tianhe-fabric](images/tianhe-fabric.png) · [draw.io](images/tianhe-fabric.drawio) · 可编辑组图或示意图

三种系统的互联实现。(a)(b) 天河二号的分级交换和机柜布线，Dongarra 图 12、13 [22]。(c) 富岳的 Tofu-D 接口，RIKEN / Fujitsu [26]。(d) Frontier 的 Slingshot 分组与端口，Glenski 第 9 页 [37]

(c) 图中 TNI、TNR 是节点接口和路由器。六维 Mesh/Torus 见 RIKEN 系统说明。(d) 2023 年 HPE 讲义第 9 页右侧，组、交换机与端口图完整保留。

- [22] **考察报告** [Dongarra，Visit to the National University for Defense Technology Changsha, China，2013](https://www.netlib.org/utk/people/JackDongarra/PAPERS/tianhe-2-dongarra-report.pdf)
- [26] **系统资料** [RIKEN，About Fugaku](https://www.r-ccs.riken.jp/en/fugaku/about/)
- [37] **系统讲义** [Glenski，Frontier System Architecture，HPE / OLCF，2023，第 9、11 页](https://www.olcf.ornl.gov/wp-content/uploads/2-15-23-Frontier-System-Architecture-public-v7.pdf)

**21**　[处理器与堆叠式高带宽内存的封装关系](images/course-memory.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 26 页 · 原课件同版 PDF 组合图导出，区域 527,235,926,492。

**22**　[机械盘、固态盘与闪存模块](images/course-disks.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 24 页 · 原课件同版 PDF 组合图导出，区域 48,220,887,511。

**23**　[fugaku-io](images/fugaku-io.png) · 原始资料配图

富岳的轻量级分层 I/O（LLIO）与共享文件系统 FEFS，RIKEN 官方架构图 [26]

- [26] **系统资料** [RIKEN，About Fugaku](https://www.r-ccs.riken.jp/en/fugaku/about/)

**24**　[orion-system](images/orion-system.png) · [draw.io](images/orion-system.drawio) · OLCF 机柜与 HPE 讲义组合

Frontier 如何访问 Orion。(a) Slingshot 上的计算、支持与存储节点 [37]。(b) Orion 机柜，OLCF [39]。(c) 按 2023 年 HPE 架构讲义第 11 页整理的服务与存储目标数量 [37]

(b) OLCF Orion 设备相册，文件 2022-P07557。(c) 采用 HPE 讲义中的设计配置，不代表实时可用量。

- [37] **系统讲义** [Glenski，Frontier System Architecture，HPE / OLCF，2023，第 9、11 页](https://www.olcf.ornl.gov/wp-content/uploads/2-15-23-Frontier-System-Architecture-public-v7.pdf)
- [39] **实物照片** [OLCF，Orion，2022-P07557](https://www.olcf.ornl.gov/olcf-resources/data-visualization-resources/orion/)
- 分图原件　[Orion](https://www.olcf.ornl.gov/wp-content/uploads/2022-P07557-1536x1229.jpg)

**25**　[刀片服务器与机架式服务器](images/course-blade.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 29 页 · 原课件同版 PDF 组合图导出，区域 40,188,888,511。

**26**　[olcf-nodes](images/olcf-nodes.png) · [draw.io](images/olcf-nodes.drawio) · 可编辑组图或示意图

Titan、Summit 与 Frontier 的节点组成和系统网络，按 ORNL 讲义第 8、10 页绘制 [29]。年份取三机首登 TOP500 榜首的时间 [40] [36] [30]

- [29] **架构讲义** Scott Atchley，[Frontier’s Architecture](https://www.olcf.ornl.gov/wp-content/uploads/Frontiers-Architecture-Frontier-Training-Series-final.pdf)，ORNL，Preparing For Frontier Training Series，2022 年 7 月 12 日
- [40] **榜单** [TOP500，Titan，Oak Ridge National Laboratory，2012](https://www.top500.org/resources/top-systems/titan-oak-ridge-national-laboratory/)
- [36] **系统资料** [OLCF，Summit，双轨 EDR InfiniBand 与计算节点](https://www.olcf.ornl.gov/olcf-resources/compute-systems/summit/)
- [30] **基准记录** TOP500，[TOP500 List - June 2022](https://top500.org/lists/top500/list/2022/06/?page=1)

**27**　[frontier-hardware](images/frontier-hardware.png) · [draw.io](images/frontier-hardware.drawio) · 可编辑组图或示意图

Frontier 从节点到整机，(a) Bard Peak 节点 [29]，(b) 计算刀片，Tom’s Hardware [42]，(c) 机柜装配，ORNL 讲义第 6 页 [29]，(d) 机房，ORNL [43]

- [29] **架构讲义** Scott Atchley，[Frontier’s Architecture](https://www.olcf.ornl.gov/wp-content/uploads/Frontiers-Architecture-Frontier-Training-Series-final.pdf)，ORNL，Preparing For Frontier Training Series，2022 年 7 月 12 日
- [42] **照片** [Tom’s Hardware，AMD sets new supercomputer record, runs CFD simulation over 25x faster on Instinct MI250X GPUs](https://www.tomshardware.com/tech-industry/supercomputers/amd-sets-new-supercomputer-record-runs-cfd-simulation-over-25x-faster-on-instinct-mi250x-gpus)
- [43] **系统与照片** [ORNL，National Center for Computational Sciences](https://nccs.ornl.gov/)

**28**　[机柜散热与供液](images/course-cooling.png) · [02TrendHard.pptx](02TrendHard.pptx) 第 30 页 · 原课件同版 PDF 组合图导出，区域 24,290,944,507。

**29**　[hpc-stack](images/hpc-stack.png) · [draw.io](images/hpc-stack.drawio) · 可编辑组图或示意图

第 03 讲第 7–29 页的软件分工。左侧执行依赖与右侧作业管理并列，三条分支分别对应本地计算、通信与文件 I/O。

- [44] **课程讲义** [高性能计算发展趋势 · 基础软件与应用](03TrendSoft.pptx)，第 7–36 页

- [55] **标准** [MPI Forum，MPI 4.1](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/mpi41-report.htm)
- [45] **标准** [OpenMP 5.2，Execution Model](https://www.openmp.org/spec-html/5.2/openmpse3.html)
- [56] **用户指南** [SchedMD，Slurm Quick Start User Guide](https://slurm.schedmd.com/quickstart.html#arch)
- [41] **用户指南** [OLCF，Frontier User Guide，GPU Mapping](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html#gpu-mapping)

**30**　[CUDA 编译路径](images/course-nvcc.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 10 页 · image15.png。

- 对照资料　**技术文档** [NVIDIA · CUDA Compiler Driver NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html)

**31**　[CANN 软件架构中的编译器、算子库与通信库](images/course-cann.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 14 页 · image18.png。

- 对照资料　**技术文档** [华为 · CANN 昇腾异构计算架构](https://www.hiascend.com/cann)

**32**　[从 CUDA 到 CUDA-X 库和上层服务](images/course-libraries.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 15 页 · image20.png。

- 对照资料　**技术文档** [NVIDIA · CUDA-X Libraries](https://developer.nvidia.com/cuda/cuda-x-libraries)

**33**　[parallel-fs](images/parallel-fs.png) · [draw.io](images/parallel-fs.drawio) · 可编辑组图或示意图

Lustre 的三种视图。(a) 元数据和数据路径，Blocks & Files [50]。(b) 文件条带与存储目标，NCAR [51]。(c) 客户端和服务端的分工，Osborne，LUG 2023 第 11 页 [52]

(c) 为 LUG 2023 原讲义第 11 页，© Amazon Web Services，旁注为中文说明。

- [50] **架构图** [Blocks & Files，A quick primer on HPE Cray Frontier’s parallel file system storage](https://www.blocksandfiles.com/data-management/2022/06/04/a-quick-primer-on-hpe-cray-frontiers-parallel-file-system-storage/1593259)
- [51] **用户指南** [NCAR，Scratch Lustre File System](https://ncar-hpc-docs.readthedocs.io/en/stable/storage-systems/glade/lustre/)
- [52] **架构讲义** [Osborne，Bringing Lustre to the Masses Through a Fully-Managed Cloud Service，LUG 2023，第 11 页](https://wiki.lustre.org/images/1/13/LUG2023-Amazon_Lustre_FSX-Osborne.pdf#page=11)

**34**　[Lustre 与 Ceph 的接口及存储组织](images/course-fs.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 19 页 · 原课件同版 PDF 组合图导出，区域 55,226,901,511。

- 对照资料　**技术文档** [Lustre · Introduction to Lustre](https://wiki.lustre.org/Introduction_to_Lustre)

- 对照资料　**技术文档** [Ceph · Architecture](https://docs.ceph.com/en/mimic/architecture/)

**35**　[MPI 进程、线程与通信缓冲区](images/course-mpi.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 22 页 · image24.png。

- 对照资料　**标准** [MPI Forum，MPI 4.1](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/mpi41-report.htm)

**36**　[Slurm 与 Kubernetes 的管理架构](images/course-scheduler.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 27 页 · 原课件同版 PDF 组合图导出，区域 36,201,942,506。

- 对照资料　**技术文档** [SchedMD · Slurm Workload Manager Overview](https://slurm.schedmd.com/overview.html)

- 对照资料　**技术文档** [Kubernetes · Cluster Architecture](https://kubernetes.io/docs/concepts/architecture/)

**37**　[飞机流场、制造与工程仿真](images/course-manufacturing.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 35 页 · 原课件同版 PDF 组合图导出，区域 22,341,931,507。

**38**　[天气、观测与地震剖面](images/course-earth.png) · [03TrendSoft.pptx](03TrendSoft.pptx) 第 36 页 · 原课件同版 PDF 组合图导出，区域 72,338,897,511。

**39**　[sunway-cam](images/sunway-cam.png) · 原始资料配图

大气环流模式 CAM 的运行进度，横轴为核心组数，纵轴为每天完成的模式年数。Fu 等图 4，原始测量 [7]

- [7] **论文** [Fu 等，The Sunway TaihuLight Supercomputer: System and Applications，2016](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，[论文全文](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4)

**40**　[计算产业的四个时期](images/course-periods.png) · [04Develop1.pptx](04Develop1.pptx) 第 7 页 · 原课件同版 PDF 组合图导出，区域 50,199,937,496。

**41**　[ENIAC 机房](images/course-foundation.png) · [04Develop1.pptx](04Develop1.pptx) 第 11 页 · image23.png。

- 对照资料　**产业史料** [University of Pennsylvania · ENIAC](https://penntoday.upenn.edu/news/penns-eniac-worlds-first-electronic-computer-turns-80)

**42**　[IBM System/360](images/course-ibm.png) · [04Develop1.pptx](04Develop1.pptx) 第 14 页 · 原课件同版 PDF 组合图导出，区域 85,268,864,480。

- 对照资料　**产业史料** [IBM · System/360](https://www.ibm.com/history/system-360)

**43**　[小型机设计者戈登·贝尔](images/course-bell.png) · [04Develop1.pptx](04Develop1.pptx) 第 16 页 · 原课件同版 PDF 组合图导出，区域 107,205,853,440。

- 对照资料　**产业史料** [Gordon Bell · Bell’s Law for the Birth and Death of Computer Classes](https://www.microsoft.com/en-us/research/publication/bells-law-for-the-birth-and-death-of-computer-classes-a-theory-of-the-computers-evolution/)

**44**　[IBM PC 与个人计算机的普及](images/course-general.png) · [04Develop1.pptx](04Develop1.pptx) 第 21 页 · 原课件同版 PDF 组合图导出，区域 107,259,801,483。

- 对照资料　**产业史料** [IBM · The IBM Personal Computer](https://www.ibm.com/history/personal-computer)

**45**　[hpc-gallery](images/hpc-gallery.png) · [draw.io](images/hpc-gallery.drawio) · 可编辑组图或示意图

五个系统的代表事件与计算组织，(a) Cray-1，Christie’s [66]，逻辑柱剖面 © Mark Richards / CHM [67]，(b) Beowulf，NASA Goddard 借展，© Mark Richards / CHM [68]，(c) ASCI Red，TOP500 / TECH+ [69]，开柜实物 Sandia [70]，(d) Summit，ORNL [71] [72]，(e) Colossus，ServeTheHome [20] [73]

(a) 左为整机，右为 Cray Research 捐赠的逻辑柱剖面。(c) 右为 Sandia 2006 年退役报道中的开柜照片。

- [66] **藏品照片** Christie’s，Data Center Dynamics，[Cray-1 supercomputer from Microsoft co-founder Paul Allen’s collection to be auctioned off](https://www.datacenterdynamics.com/en/news/cray-1-supercomputer-amongst-collection-of-microsoft-co-founder-paul-allens-to-be-auctioned-off/)
- [67] **馆藏** [Computer History Museum，Cray-1 Logic Column cutaway，© Mark Richards](https://www.computerhistory.org/revolution/supercomputers/10/7/17)
- [68] **馆藏** Computer History Museum，[Early Beowulf cluster](https://www.computerhistory.org/revolution/supercomputers/10/71/909)，Object ID 500002007，Loan of NASA Goddard Spaceflight Center
- [69] **技术文章与照片** TECH+，[コンピュータアーキテクチャの話(436) Pentium Proを擁して1997年6月のTop500で1位を獲得したASCI Redスパコン](https://news.mynavi.jp/techplus/article/architecture-436/)
- [70] **实物照片** [Sandia National Laboratories，Sandia’s ASCI Red，2006](https://newsreleases.sandia.gov/releases/2006/asci-red-decom.html)
- [71] **系统与照片** ORNL，[Resources](https://nccs.ornl.gov/resources/)
- [72] **系统与照片** ORNL，[ORNL Launches Summit Supercomputer](https://www.ornl.gov/news/ornl-launches-summit-supercomputer)，2018
- [20] **照片** ServeTheHome，Tom’s Hardware，[First in-depth look at Elon Musk’s 100,000 GPU AI cluster — xAI Colossus reveals its secrets](https://www.tomshardware.com/desktops/servers/first-in-depth-look-at-elon-musks-100-000-gpu-ai-cluster-xai-colossus-reveals-its-secrets)
- [73] **工程资料** [NVIDIA，NVIDIA Ethernet Networking Accelerates World’s Largest AI Supercomputer, Built by xAI，2024](https://nvidianews.nvidia.com/news/spectrum-x-ethernet-networking-xai-colossus/)
- [64] **历史档案** [Computer History Museum，Cray Research, Inc.](https://www.computerhistory.org/brochures/a-c/cray-research-inc/)
- [75] **系统档案** [TOP500，ASCI Red，Sandia National Laboratory](https://www.top500.org/resources/top-systems/asci-red-sandia-national-laboratory/)
- [74] **系统档案** [NASA Spinoff，Beowulf，2020](https://spinoff.nasa.gov/Spinoff2020/it_1.html)
- 分图原件　[逻辑柱](https://images.computerhistory.org/revonline/images/x438.84p-03-02.jpg?w=600) · [开柜](https://newsreleases.sandia.gov/releases/2006/images/ascired-stulen-wheat_nr.jpg)

**46**　[Sun 的网络计算理念与机柜](images/course-sun.png) · [04Develop1.pptx](04Develop1.pptx) 第 22 页 · 原课件同版 PDF 组合图导出，区域 49,223,904,493。

**47**　[标准化与定制化之间的摆动](images/course-makimoto.png) · [04Develop1.pptx](04Develop1.pptx) 第 23 页 · image53.png。

- 对照资料　**产业史料** [Parallelization in co-compilation for configurable accelerators](https://www.cecs.uci.edu/~papers/compendium94-03/papers/1998/aspdac98/pdffiles/01b_3.pdf#page=1)

- 对照资料　**产业史料** [Tsugio Makimoto · Makimoto’s Wave](https://www.shmj.or.jp/makimoto/en/pdf/makimoto_E_04_01A.pdf)

**48**　[主机托管、网站托管与云服务](images/course-hosting.png) · [05Develop2.pptx](05Develop2.pptx) 第 10 页 · image13.png。

**49**　[大型机与多服务器集群](images/course-machines.png) · [05Develop2.pptx](05Develop2.pptx) 第 11 页 · 原课件同版 PDF 组合图导出，区域 35,233,900,478。

**50**　[search-cluster](images/search-cluster.png) · [draw.io](images/search-cluster.drawio) · 可编辑组图或示意图

Google 搜索系统的两个观察尺度。(a)(b) 1999 年机架的 PC 与以太网布线，© Mark Richards / CHM [79]。(c) 查询的索引检索与文档提取，Barroso 等 2003 年图 1 [15]

与图 70 为同件馆藏的不同视角，CHM 编号 102662167，Mark Richards 摄。

- [79] **馆藏** [Computer History Museum，Google server assembly，1999，Object ID 102662167，© Mark Richards](https://www.computerhistory.org/revolution/the-web/20/391/2074)
- [15] **论文** [Barroso、Dean、Hölzle，Web Search for a Planet: The Google Cluster Architecture，2003](https://storage.googleapis.com/gweb-research2023-media/pubtools/4448.pdf#page=2)
- [116] **照片** [Coding Horror，To ECC or Not To ECC](https://blog.codinghorror.com/to-ecc-or-not-to-ecc/)
- 分图原件　[服务器](https://images.computerhistory.org/revonline/images/102662167p-03-04.jpg?w=600) · [接线](https://images.computerhistory.org/revonline/images/102662167p-03-05.jpg?w=600)

**51**　[gfs-mapreduce](images/gfs-mapreduce.png) · [draw.io](images/gfs-mapreduce.drawio) · 可编辑组图或示意图

Google 的三种分布式系统，(a) GFS 文件访问，Ghemawat 等图 1 [80]，(b) MapReduce 执行流程，Dean 与 Ghemawat 图 1 [81]，(c) Bigtable 的 Tablet 定位，Chang 等图 4 [82]

- [80] **论文** [Ghemawat、Gobioff、Leung，The Google File System，SOSP 2003](https://storage.googleapis.com/gweb-research2023-media/pubtools/4446.pdf#page=3)
- [81] **论文** [Dean、Ghemawat，MapReduce: Simplified Data Processing on Large Clusters，OSDI 2004](https://storage.googleapis.com/gweb-research2023-media/pubtools/4449.pdf#page=3)
- [82] **论文** [Chang 等，Bigtable: A Distributed Storage System for Structured Data，OSDI 2006](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/68a74a85e1662fe02ff3967497f31fda7f32225c.pdf#page=4)

**52**　[web-mobile](images/web-mobile.png) · [draw.io](images/web-mobile.drawio) · 可编辑组图或示意图

(a) 网页请求经过 Web、应用和数据库，(b) 移动终端经网关访问多类服务。两图选取典型路径，长连接与分布式服务在两个时期均有应用

- [15] **论文** [Barroso、Dean、Hölzle，Web Search for a Planet: The Google Cluster Architecture，2003](https://storage.googleapis.com/gweb-research2023-media/pubtools/4448.pdf#page=2)
- [83] **论文** [Zheng 等，PaxosStore: High-availability Storage Made Practical in WeChat，PVLDB 2017](https://www.vldb.org/pvldb/vol10/p1730-lin.pdf)

**53**　[wechat](images/wechat.png) · 原始资料配图

微信 PaxosStore 的编程模型、共识协议与存储引擎，Zheng 等图 1 [83]

- [83] **论文** [Zheng 等，PaxosStore: High-availability Storage Made Practical in WeChat，PVLDB 2017](https://www.vldb.org/pvldb/vol10/p1730-lin.pdf)

**54**　[ocean](images/ocean.png) · 原始资料配图

OceanBase 的应用、代理、数据库节点和多区部署，Yang 等 2022 年图 1 [86]

- [86] **论文** [Yang 等，OceanBase: A 707 Million tpmC Distributed Relational Database System，PVLDB 2022](https://www.vldb.org/pvldb/vol15/p3385-xu.pdf)

**55**　[apsara](images/apsara.png) · [draw.io](images/apsara.drawio) · 可编辑组图或示意图

(a) 飞天平台中伏羲与盘古的位置，(b) 资源请求、分配和任务执行，Zhang 等 2014 年图 1、2 [89]

- [89] **论文** [Zhang 等，Fuxi: a Fault-Tolerant Resource Management and Job Scheduling System at Internet Scale，PVLDB 2014](https://eprints.whiterose.ac.uk/id/eprint/91136/1/vldb2014.pdf)

**56**　[sigma-fuxi](images/sigma-fuxi.jpg) · 官方原图，等比例缩小

Sigma 在线服务与 Fuxi 批任务的同机混部，Alibaba Cluster Trace 2018 第 1 节 [90]

- [90] **生产记录** [Alibaba Cluster Trace 2018，§1 混部架构与 §2.1 数据范围](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md)，[Sigma 与 Fuxi 混部原图](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/sigma-fuxi-collocation.jpg)

**57**　[borg-cell](images/borg-cell.png) · 原始资料配图

Borg 的 Cell、调度器与节点代理，Google，原论文图 1 [91]

- [91] **系统论文** Verma 等，[Large-scale cluster management at Google with Borg](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/)，EuroSys 2015

**58**　[pangu-shenlong](images/pangu-shenlong.png) · [draw.io](images/pangu-shenlong.drawio) · 可编辑组图或示意图

(a) 盘古的存储架构，Li 等 FAST 2023 图 1 [93]，(b) 神龙 MOC 的虚拟化卸载路径，阿里云 [84]，(c)(d) 神龙实例的虚拟化分工与物理网络接入，2017 年发布资料 [94]

(c)(d) 取自 2017 年 10 月 13 日阿里云开发者社区文章第二、三张插图，文内版权声明为原作者保留。

- [93] **论文** [Li 等，More Than Capacity: Performance-Oriented Evolution of Pangu in Alibaba，FAST 2023](https://www.usenix.org/conference/fast23/presentation/li-qiang-deployed)，[论文全文](https://www.usenix.org/system/files/fast23-li-qiang_more.pdf)
- [84] **工程资料** [阿里云，神龙架构的软硬融合与三代技术演进](https://developer.aliyun.com/article/767355)
- [94] **产品发布** [阿里云开发者社区，阿里云发布新物种神龙云服务器，2017](https://developer.aliyun.com/article/223516)
- 分图原件　[实例](https://yqfile.alicdn.com/a9e3f7d410496c14612469fbc72851cb2059255a.png) · [接入](https://yqfile.alicdn.com/696c635c2a54703cbde3661a4dd677d4d856c7ff.png)

**59**　[本地部署、IaaS、PaaS、SaaS 的管理边界](images/course-cloud.png) · [05Develop2.pptx](05Develop2.pptx) 第 17 页 · image31.png。

- 对照资料　**标准** Mell、Grance，[The NIST Definition of Cloud Computing](https://csrc.nist.gov/pubs/sp/800/145/final)，NIST SP 800-145，2011

**60**　[wsc-book](images/wsc-stack.png) · 原始资料配图

Google 仓库规模计算机的硬件与软件栈，Barroso 等，第三版图 2.1 [97]

- [97] **专著** Barroso、Hölzle、Ranganathan，[The Datacenter as a Computer: Designing Warehouse-Scale Machines](https://research.google/pubs/the-datacenter-as-a-computer-designing-warehouse-scale-machines/)，Morgan & Claypool，第三版，2018，[出版社页面](https://link.springer.com/book/10.1007/978-3-031-01761-2)，[原著第 18 页](https://pages.cs.wisc.edu/~shivaram/cs744-readings/dc-computer-v3.pdf#page=38)

**61**　[Google 数据中心分布与机房、加速器及配套设施](images/course-google.png) · [05Develop2.pptx](05Develop2.pptx) 第 19 页 · 原课件同版 PDF 组合图导出，区域 46,224,911,505。

- 对照资料　**照片** Google，Teknisk Ukeblad，[Se Googles hemmelige datasentre](https://www.tu.no/it/se-googles-hemmelige-datasentre/2196818)

- 对照资料　**论文** [Jouppi 等，In-Datacenter Performance Analysis of a Tensor Processing Unit，ISCA 2017](https://arxiv.org/pdf/1704.04760v1#page=4)

**62**　[通用处理器的单任务性能增长](images/course-cpu.png) · [05Develop2.pptx](05Develop2.pptx) 第 22 页 · image44.png。

- 对照资料　**研究论文** [Hennessy 与 Patterson · A New Golden Age for Computer Architecture](https://doi.org/10.1145/3282307)

**63**　[cloud-hardware](images/cloud-hardware.png) · [draw.io](images/cloud-hardware.drawio) · 检索与云存储的三种部署方式，独立绘制

同一份数据的三种组织方式。(a) 业务服务器接入共享阵列。(b) 机柜内的标准节点各带本地盘，跨机复制。(c) 实例与云盘分别分配。连线表示访问关系

- [84] **工程资料** [阿里云，神龙架构的软硬融合与三代技术演进](https://developer.aliyun.com/article/767355)
- [101] **产品文档** [AWS，Amazon EBS persistent block storage for Amazon EC2 instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/storage_ebs.html)
- [104] **论文** [Singh 等，Jupiter Rising: A Decade of Clos Topologies and Centralized Control in Google’s Datacenter Network，SIGCOMM 2015](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/43837.pdf#page=8)

**64**　[开放计算标识与服务器模块](images/course-ocp.png) · [05Develop2.pptx](05Develop2.pptx) 第 20 页 · 原课件同版 PDF 组合图导出，区域 80,273,889,507。

- 对照资料　**硬件规范** [Open Compute Project，Server Chassis and Triplet Hardware v1.0](https://www.opencompute.org/documents/server-chassis-and-triplet-hardware-v10)，[OCP Rack & Power](https://www.opencompute.org/projects/rack-and-power)

- 对照资料　**工程资料** [Amir Michael，Inside the Open Compute Project Server，Facebook，2011](https://engineering.fb.com/2011/04/08/core-infra/inside-the-open-compute-project-server/)

**65**　[rack-fabric](images/rack-fabric.png) · [draw.io](images/rack-fabric.drawio) · 可编辑组图或示意图

从服务器到网络模块，(a)(b) OCP 机箱与 Triplet，规范图 3、6 [102]，(c) Facebook 的开放计算机柜 [103]，(d)(e) Google Jupiter 与中间级交换模块，论文图 13、14 [104]

(c) 使用 2011 年 Facebook 工程文章的机柜照片。(d)(e) 取自 2015 年 Google Jupiter 论文，两个案例分属不同运营商。

- [102] **硬件规范** [Open Compute Project，Server Chassis and Triplet Hardware v1.0](https://www.opencompute.org/documents/server-chassis-and-triplet-hardware-v10)，[OCP Rack & Power](https://www.opencompute.org/projects/rack-and-power)
- [103] **工程资料** [Amir Michael，Inside the Open Compute Project Server，Facebook，2011](https://engineering.fb.com/2011/04/08/core-infra/inside-the-open-compute-project-server/)
- [104] **论文** [Singh 等，Jupiter Rising: A Decade of Clos Topologies and Centralized Control in Google’s Datacenter Network，SIGCOMM 2015](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/43837.pdf#page=8)
- 分图原件　[OCP](https://engineering.fb.com/wp-content/uploads/2011/04/851560_628597663830975_244589704_n.jpg)

**66**　[facility](images/facility.png) · [draw.io](images/facility.drawio) · 原腾讯文章的四代时间轴与园区组图

(a) 阿里千岛湖机房 [105]，(b) 腾讯 T-block 模块与 (c) 园区示意，(d) 腾讯四代数据中心原图，腾讯数据中心《Why T-block？》[106]

- [105] **工程资料** [阿里云，阿里千岛湖数据中心湖水制冷绿色节能技术解析](https://developer.aliyun.com/article/218478)
- [106] **工程资料** [腾讯云，Why T-block？](https://developer.cloud.tencent.com/article/1659420)

**67**　[仓库规模计算机上的应用分布](images/course-workload.png) · [06Challenge.pptx](06Challenge.pptx) 第 7 页 · 原课件同版 PDF 组合图导出，区域 65,157,897,403。

- 对照资料　**研究论文** [Kanev 等 · Profiling a Warehouse-Scale Computer，图 1、2](https://research.google/pubs/profiling-a-warehouse-scale-computer/)

**68**　[不同训练预算下的模型规模与等损失线](images/course-isoloss.png) · [01Define.pptx](01Define.pptx) 第 27 页 · image37.png。

- 对照资料　**研究论文** [Hoffmann 等 · Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

**69**　[early-ai](images/early-ai.png) · [draw.io](images/early-ai.drawio) · 可编辑组图或示意图

两种早期设计，(a) 面向推理的第一代 TPU，Jouppi 等图 3 [113]，(b) 面向训练的 DGX-1 [115]，NVIDIA 技术文章图 1 [114]

- [113] **论文** [Jouppi 等，In-Datacenter Performance Analysis of a Tensor Processing Unit，ISCA 2017](https://arxiv.org/pdf/1704.04760v1#page=4)
- [115] **发布资料** [NVIDIA，NVIDIA Launches World’s First Deep Learning Supercomputer，2016](https://nvidianews.nvidia.com/news/nvidia-launches-world-s-first-deep-learning-supercomputer)
- [114] **工程资料** [NVIDIA，DGX-1 System Architecture](https://developer.nvidia.com/blog/dgx-1-fastest-deep-learning-system/)

**70**　[workload-evolution](images/workload-evolution.png) · [draw.io](images/workload-evolution.drawio) · 四行年代与真实系统对照

计算系统的应用、架构与典型产品演进。(a) 神威·太湖之光 [25] [7]。(b) Google 1999 年机架，© Mark Richards / CHM [79]，另附早期服务器近景 [116]，2003 年为搜索架构论文发表时间 [15]。(c) 腾讯清远园区，腾讯供图 [117] [106]。(d) GB200 NVL72，NVIDIA [118] [119]

(b) 左为馆藏 102662167，Mark Richards 摄，Google 捐赠。右为另一幅早期机架近景。

- [25] **系统与照片** [国家超级计算无锡中心，神威·太湖之光](https://www.nsccwx.cn/about/74.html)
- [7] **论文** [Fu 等，The Sunway TaihuLight Supercomputer: System and Applications，2016](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7)，[论文全文](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf#page=4)
- [79] **馆藏** [Computer History Museum，Google server assembly，1999，Object ID 102662167，© Mark Richards](https://www.computerhistory.org/revolution/the-web/20/391/2074)
- [116] **照片** [Coding Horror，To ECC or Not To ECC](https://blog.codinghorror.com/to-ecc-or-not-to-ecc/)
- [15] **论文** [Barroso、Dean、Hölzle，Web Search for a Planet: The Google Cluster Architecture，2003](https://storage.googleapis.com/gweb-research2023-media/pubtools/4448.pdf#page=2)
- [117] **现场照片** [南方日报，华南最大新基建项目来了！腾讯清远云计算数据中心开服，腾讯供图，2020](https://pc.nfnews.com/13600/3726433.html)
- [106] **工程资料** [腾讯云，Why T-block？](https://developer.cloud.tencent.com/article/1659420)
- [118] **产品资料** [NVIDIA，GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
- [119] **发布资料** [NVIDIA，NVIDIA Blackwell Platform Arrives to Power a New Era of Computing，2024](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing)
- 分图原件　[CHM 机架](https://images.computerhistory.org/revonline/images/102662167p-03-02.jpg?w=600)

**71**　[ai-origins](images/ai-datacenter.png) · [draw.io](images/ai-datacenter.drawio) · 可编辑组图或示意图

HPC 的组内协同与 WSC 的资源池化在 AI 数据中心汇合。照片为 Summit [72]、Google 数据中心 [120] [121] 和 Colossus [20]，资源分组为示意

- [72] **系统与照片** ORNL，[ORNL Launches Summit Supercomputer](https://www.ornl.gov/news/ornl-launches-summit-supercomputer)，2018
- [120] **照片** Google，Teknisk Ukeblad，[Se Googles hemmelige datasentre](https://www.tu.no/it/se-googles-hemmelige-datasentre/2196818)
- [121] **照片** Google，Data Center Dynamics，[Microsoft, Amazon, and Google operate half the world’s 600 hyperscale data centers](https://www.datacenterdynamics.com/en/news/microsoft-amazon-and-google-operate-half-the-worlds-600-hyperscale-data-centers/)
- [20] **照片** ServeTheHome，Tom’s Hardware，[First in-depth look at Elon Musk’s 100,000 GPU AI cluster — xAI Colossus reveals its secrets](https://www.tomshardware.com/desktops/servers/first-in-depth-look-at-elon-musks-100-000-gpu-ai-cluster-xai-colossus-reveals-its-secrets)

**72**　[集群训练效率的三个观察角度](images/course-goals.png) · [06Challenge.pptx](06Challenge.pptx) 第 25 页 · 原课件同版 PDF 组合图导出，区域 26,166,930,488。

**73**　[训练样本、模型并行组与检查点](images/course-parallel.png) · [06Challenge.pptx](06Challenge.pptx) 第 14 页 · image17.png。

**74**　[从物理配套到模型应用的软硬件参考架构](images/course-solution.png) · [06Challenge.pptx](06Challenge.pptx) 第 22 页 · 原课件同版 PDF 组合图导出，区域 5,84,954,503。

**75**　[AI 集群物理设备与计算域](images/cluster-hardware.png) · [draw.io](images/cluster-hardware.drawio)

(a) 复用 8.2 [机柜原图](../02-ServerIO/images/ai-machines.drawio) 的 GB200 NVL72，(b) 取自图 65 的 Jupiter 中间级，(c) 取自图 24 的 Orion 存储机柜。照片来自不同系统，下方逻辑组织由作者绘制，不代表某一厂商现场布线。

- [118] **产品资料** [NVIDIA，GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
- [104] **论文** [Singh 等，Jupiter Rising: A Decade of Clos Topologies and Centralized Control in Google’s Datacenter Network，SIGCOMM 2015](https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/43837.pdf#page=8)
- [39] **实物照片** [OLCF，Orion，2022-P07557](https://www.olcf.ornl.gov/olcf-resources/data-visualization-resources/orion/)

**76**　[AI Infra 五层系统架构（作者自绘）](images/AI-Infra-Five-Layer.svg) · [高清 PNG](images/AI-Infra-Five-Layer.png) · [第七讲源文件](07Architecture.pptx) 第 5 页

保留原稿中的机房剖面、五层位置、分区、文字和红色引线，去除幻灯片页眉及页脚。SVG 内嵌原始位图，文字轮廓与引线为矢量对象。修改文字时使用源讲义。

**77**　[跨资源池复用与面向业务的垂直优化](images/course-pools.png) · [07Architecture.pptx](07Architecture.pptx) 第 6 页 · 原课件同版 PDF 组合图导出，区域 20,96,941,503。

**78**　[机房与机电路径](images/hall-delivery.png) · [draw.io](images/hall-delivery.drawio)

(a)(b) 取自第七讲第 8 页的原始机房照片，源文件内分别为 image13.jpeg、image10.png。照片未标设施名称，不推断厂商和设备参数，转载权仍须核实。(c) 为依据讲义和 DOE 热量传递图绘制的教学示意，非照片现场管线图。

- [123] **课程讲义** [AI 计算集群系统架构](07Architecture.pptx)，第 5–9、13–25 页
- [124] **工程指南** 美国能源部，[Cooling Water Efficiency Opportunities for Federal Data Centers](https://www.energy.gov/cmei/femp/cooling-water-efficiency-opportunities-federal-data-centers)，图 2

**79**　[风冷与液冷服务器的温度分布](images/course-liquid.png) · [07Architecture.pptx](07Architecture.pptx) 第 10 页 · 原课件同版 PDF 组合图导出，区域 534,165,899,375。

- 对照资料　**课程原稿** 《计算集群之路》07 [AI Infra 五层系统架构](07Architecture.pptx)

**80**　[计算节点的物理布局与逻辑连接](images/course-node.png) · [07Architecture.pptx](07Architecture.pptx) 第 15 页 · 原课件同版 PDF 组合图导出，区域 87,144,920,510。

**81**　[域内扩展、跨域组网与分级存储](images/course-access.png) · [07Architecture.pptx](07Architecture.pptx) 第 13 页 · 原课件同版 PDF 组合图导出，区域 34,318,909,504。

**82**　[集群四个网络平面](images/course-planes.png) · [07Architecture.pptx](07Architecture.pptx) 第 18 页 · 原课件同版 PDF 组合图导出，区域 18,83,947,506。

**83**　[训练服务器、分级存储与外部数据接入](images/course-data.png) · [07Architecture.pptx](07Architecture.pptx) 第 21 页 · 原课件同版 PDF 组合图导出，区域 25,95,639,511。

- 对照资料　**课程原稿** 《计算集群之路》07 [AI Infra 五层系统架构](07Architecture.pptx)

**84**　[单机效率、并行扩展与中断恢复](images/course-enable.png) · [07Architecture.pptx](07Architecture.pptx) 第 25 页 · 原课件同版 PDF 组合图导出，区域 38,134,933,504。

**85**　[模型应用、开发工具与智算平台](images/course-services.png) · [06Challenge.pptx](06Challenge.pptx) 第 21 页 · 原课件同版 PDF 组合图导出，区域 7,126,945,395。

**86**　[工作负载与资源组织](images/workload-map.png) · [draw.io](images/workload-map.drawio)

按工作负载的主要约束归纳可能的资源组织，作者自绘。指标口径见正文 4.6。

- [122] **系统论文** Chowdhery 等，[PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311)，Model FLOPs Utilization
- [129] **系统论文** Zhong 等，[DistServe](https://arxiv.org/abs/2401.09670)，服务时限与 Goodput 的定义

**本节视频封面**　来自《计算集群之路》各讲对应的 B 站视频，BV 号、CID 和时长见[视频清单](reference.md#计算集群之路)。

[第 01 讲](images/roadmap-cover01.jpg) · [第 02 讲](images/roadmap-cover02.jpg) · [第 03 讲](images/roadmap-cover03.jpg) · [第 05 讲](images/roadmap-cover05.jpg) · [第 06 讲](images/roadmap-cover06.jpg) · [第 07 讲](images/roadmap-cover07.jpg)

## 转入其他小节的图源

**8.2**　[ai-machines](../02-ServerIO/images/ai-machines.png) · [draw.io](../02-ServerIO/images/ai-machines.drawio) · 可编辑组图或示意图

(a) Broadberry 双路服务器，(b) DGX H100 计算组件，iThome，(c) NVIDIA GB200 NVL72 机柜

- **产品照片** [Broadberry，Configure Online Dual Processor Socket Server](https://www.broadberry.fr/dual-processor-sockets-rackmount-servers)
- **产品照片** [iThome，搭 H100 與第四代 Xeon-SP，輝達 AI 整合應用設備今年上半登場](https://www.ithome.com.tw/review/155129)
- **产品资料** [NVIDIA，GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)
- **发布资料** [NVIDIA，NVIDIA Announces DGX H100 Systems，2022](https://nvidianews.nvidia.com/news/nvidia-announces-dgx-h100-systems-worlds-most-advanced-enterprise-ai-infrastructure)
- **发布资料** [NVIDIA，NVIDIA Blackwell Platform Arrives to Power a New Era of Computing，2024](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing)

**8.2**　[dgx-system](../02-ServerIO/images/dgx-system.png) · [draw.io](../02-ServerIO/images/dgx-system.drawio) · NVIDIA 官方硬件图和机柜配置

NVIDIA 的硬件组织示例。(a) HGX H100/H200 底板，参考架构图 1。(b) DGX H100/H200 的 GPU 托盘。(c)(d) DGX SuperPOD H100 的单个 SU 与管理机柜示例，参考架构图 2、3

© NVIDIA。HGX 参考架构网页图 1、DGX H100/H200 用户手册 GPU Tray Components，以及 2025 年 SuperPOD H100 参考架构的图 2、3。

- **硬件架构** [NVIDIA，HGX H100/H200 8-GPU Baseboard，图 1](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components.html)
- **用户手册** [NVIDIA，DGX H100/H200 User Guide，GPU Tray Components](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)
- **参考架构** [NVIDIA，DGX SuperPOD Architecture，H100 版，图 2、3](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/dgx-superpod-architecture.html)
- 分图原件　[HGX](https://docs.nvidia.com/reference-architectures/_fern-files/_img/9cf0ed3f8b170eac3c4f9dca8d0de480bcae584822a386ce5b7eee0a44d95641.webp) · [GPU Tray](https://docs.nvidia.com/dgx/dgxh100-user-guide/_images/dgx-h100-gpu-tray.png) · [SU](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/superpod-h100-arch-01.png) · [管理柜](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/superpod-h100-arch-02.png)

**8.3**　[tpu-optical](../03-Supernodes/images/tpu-optical.png) · 原始资料配图

TPU v4 的芯片块与光路交换连接，Jouppi 等 ISCA 2023 图 1

- **论文** [Jouppi 等，TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings，ISCA 2023](https://arxiv.org/abs/2304.01433)

**8.3**　[domain-mapping](../03-Supernodes/images/domain-mapping.png) · [draw.io](../03-Supernodes/images/domain-mapping.drawio) · 可编辑组图或示意图

同一批设备的两种组织方式，(a) 按安装位置分柜，(b) 按协作关系跨柜分域。字母标识同一台机器

**8.3**　[cm-planes](../03-Supernodes/images/cloudmatrix-planes.png) · 原始资料配图

CloudMatrix384 的节点、域内 UB 交换及对外网络平面，华为，原论文图 2

- **系统报告** Zuo 等，[Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/html/2506.12708v3)，arXiv:2506.12708v3

**8.4**　[training-serving](../04-ClusterExecution/images/training-serving.png) · [draw.io](../04-ClusterExecution/images/training-serving.drawio) · 作者本轮截图 2 重绘

训练与在线推理的典型逻辑架构。(a) 一个同步训练作业，虚线表示成组分配。(b) 两个可独立接单的模型副本，橙线表示权重与请求状态的数据路径

- **工程报告** Meta，[Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，2024
- **论文** [Zhong 等，DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving，OSDI 2024](https://arxiv.org/abs/2401.09670)
- **论文** [Qin 等，Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot，FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin)，[原文图 2，第 156 页](https://www.usenix.org/system/files/fast25-qin.pdf#page=3)
- **软件文档** [PyTorch 2.8，torchrun，Failure Modes](https://docs.pytorch.org/docs/2.8/elastic/run.html#failure-modes)

**8.4**　[ai-fabrics](../04-ClusterExecution/images/ai-fabrics.png) · [draw.io](../04-ClusterExecution/images/ai-fabrics.drawio) · 可编辑组图或示意图

AI 数据中心的逻辑网络平面。蓝色为域内 Scale-Up，绿色为跨域 Scale-Out，橙色为存储访问，灰色为服务接入与管理。不同用途可以共享物理设施

- **工程报告** Meta，[Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，2024
- **论文** [DeepSeek，Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning，SC24](https://arxiv.org/abs/2408.14158)

**8.4**　[superpod-fabrics](../04-ClusterExecution/images/superpod-fabrics.png) · [draw.io](../04-ClusterExecution/images/superpod-fabrics.drawio) · NVIDIA 网络端口和拓扑原图

DGX SuperPOD H100 的物理网络。(a) 主机端口。(b)(c) 计算与存储网络。(d)(e) 带内与带外管理网络。NVIDIA 参考架构图 4、5、6、8、10

© NVIDIA。2025 年 11 月 19 日版 Network Fabrics。计算和存储网络取图 5、6，带内和带外管理取图 8、10。

- **参考架构** [NVIDIA，DGX SuperPOD Network Fabrics，H100 版，图 4–6、8、10](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html)
- 分图原件　[端口](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/network-arch-01.png) · [计算](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/network-arch-02.png) · [存储](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/network-arch-03.png) · [带内](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/network-arch-05.png) · [带外](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/_images/network-arch-07.png)

**8.4**　[fire-flyer](../04-ClusterExecution/images/fire-flyer.png) · [draw.io](../04-ClusterExecution/images/fire-flyer.drawio) · 可编辑组图或示意图

Fire-Flyer 2 的 (a) PCIe 计算节点和 (b) 计算存储融合网络，SC24 论文图 4、5

- **论文** [DeepSeek，Fire-Flyer AI-HPC: A Cost-Effective Software-Hardware Co-Design for Deep Learning，SC24](https://arxiv.org/abs/2408.14158)

**8.4**　[mooncake](../04-ClusterExecution/images/mooncake.png) · 论文原图，裁去无关正文和图注

Kimi 的 Mooncake 推理架构。预填充池、解码池与分布式 KV 缓存池通过传输引擎协作，Qin 等 FAST 2025 图 2

- **论文** [Qin 等，Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot，FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin)，[原文图 2，第 156 页](https://www.usenix.org/system/files/fast25-qin.pdf#page=3)

**8.4**　[hypercomputer](../04-ClusterExecution/images/google-ai-hypercomputer.png) · 原始资料配图

AI Hypercomputer 的硬件、开放软件与资源供给方式，Google Cloud，2023 年发布架构

- **架构发布** Vahdat、Lohmeyer，[Enabling next-generation AI workloads: Announcing TPU v5p and AI Hypercomputer](https://cloud.google.com/blog/products/ai-machine-learning/introducing-cloud-tpu-v5p-and-ai-hypercomputer)，Google Cloud，2023

**8.6**　[meta-system](../06-ClusterDelivery/images/meta-genai.png) · 原始资料配图

训练集群中的计算机柜、网络、软件与存储，Meta

- **工程报告** Meta，[Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，2024

**8.6**　[meta-communication](../06-ClusterDelivery/images/meta-communication.png) · 原始资料配图

小集群、大集群初始配置与联合优化后的 AllGather 归一化带宽，Meta

- **工程报告** Meta，[Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，2024

**7.4 备图**　[ai-data-paths](../../07-Storage/04-TrainingStorage/images/ai-data-paths.png) · [draw.io](../../07-Storage/04-TrainingStorage/images/ai-data-paths.drawio) · 可编辑组图或示意图

共享数据与节点工作集。各节点展示可利用的存储位置，实际传输可跳过本地盘或 host 中转

- **工程报告** Meta，[Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，2024
- **论文** [Qin 等，Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot，FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin)，[原文图 2，第 156 页](https://www.usenix.org/system/files/fast25-qin.pdf#page=3)

## 附件图源核对

下表按附件首次出现顺序归并相同链接。定位到正文图号或说明保留为补充阅读的原因。检索站缩略图、网站图标和重复链接不作为出版素材。只有署名或公开下载入口的原图，转载许可按待核处理。

| 资料 | 使用位置与处理 |
|---|---|
| [滑铁卢翼型研究](https://uwaterloo.ca/fluid-mechanics-research-lab/research/airfoils-low-reynolds-numbers) | 补充图集 (a) 沿用滑铁卢的飞机绕流图，实验室翼型研究作补充 |
| [ORNL 湍流](https://www.ornl.gov/news/frontier-simulations-test-turbulence-theories-record-35-trillion-grid-points) | 补充图集 (a) 采用同项研究的 OLCF 压力脉动原图 |
| [Boeing 机翼](https://www.olcf.ornl.gov/2026/11/10/aircraft-simulations-scale-new-heights-with-frontier-supercomputer/) | 1.2 正文引用。另见[局部流动原图](https://www.olcf.ornl.gov/wp-content/uploads/Boeing-_story-1024x967.jpg)，与补充图集 (a) 的两项算例分开 |
| [WRF Computation](https://www2.mmm.ucar.edu/wrf/wrf_tutorial_linked_files/WRF_Computation.pdf) | 补充图集 (b) 用 WRF 用户指南的分区图。讲义第 11–13 页补充进程和 Halo |
| [WRF Overview](https://www2.mmm.ucar.edu/wrf/users/tutorial/presentation_pdfs/201501/OVERVIEW.pdf) | 补充图集 (b) 同题讲义，未重复插图 |
| [MFEM Serial](https://mfem.org/serial-tutorial/) | 补充图集 (c) 二维梁 |
| [MFEM Solvers](https://mfem.org/tutorial/solvers/) | 1.2 用并行弹性问题程序说明求解，补充图集 (c) 保留梁的结果 |
| [神威系统论文 PDF](https://aiichironakano.github.io/cs653/Fu-TaihuLight-SCIS16.pdf) | 补充图集 (b)、(e) 及图 11、12、39 |
| [swPHoToNs](https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.12640) | 1.2 仅引分区方法，补充图集 (d) 用有两期切片的 Millennium |
| [神威系统论文 DOI](https://www.sciengine.com/doi/10.1007/s11432-016-5588-7) | 同一论文，补充图集及图 11、12、39 |
| [OLCF 聚变](https://www.olcf.ornl.gov/2026/12/15/frontier-supercomputer-shines-new-light-on-the-secret-to-self-heating-fusion-plasma/) | 补充图集 (f) |
| [Google 馆藏](https://www.computerhistory.org/revolution/the-web/20/391/2074) | 图 70b、50a、50b |
| [Google 搜索](https://research.google/pubs/web-search-for-a-planet-the-google-cluster-architecture/) | 图 50c |
| [腾讯 T-block](https://developer.cloud.tencent.com/article/1659420) | 图 70c、66 |
| [千岛湖](https://www.alibabagroup.com/en-US/document-1491471557812289536) | 图 66，园区建设的补充资料 |
| [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) | 图 70d、8.2 服务器对照图 (c) |
| [CloudMatrix384 摘要](https://arxiv.org/abs/2506.12708) | 8.3 CloudMatrix384 |
| [Cray-1A 馆藏](https://www.computerhistory.org/revolution/supercomputers/10/7/16) | 图 45a 保留原有整机照片，馆藏用于对照 |
| [Cray-1 逻辑柱](https://www.computerhistory.org/revolution/supercomputers/10/7/17) | 图 45a |
| [Beowulf](https://www.computerhistory.org/revolution/supercomputers/10/71/909) | 图 45b |
| [ASCI Red](https://newsreleases.sandia.gov/releases/2006/asci-red-decom.html) | 图 45c |
| [Sandia 跨代对比](https://www.sandia.gov/app/uploads/sites/210/2024/06/CSAIL-talk-v3SAND.pdf) | PDF 第 5 页对比 1997 和 2022 年，列为延伸阅读，正文保留 ORNL 三代同口径数据 |
| [天河二号](https://www.netlib.org/utk/people/JackDongarra/PAPERS/tianhe-2-dongarra-report.pdf) | 图 10、20a、20b |
| [RIKEN 富岳](https://www.r-ccs.riken.jp/en/fugaku/about/) | 图 14、20c、23 |
| [HPE Frontier 讲义](https://www.olcf.ornl.gov/wp-content/uploads/2-15-23-Frontier-System-Architecture-public-v7.pdf) | 图 20d、24，节点细节见图 27 的 ORNL 讲义 |
| [Frontier 用户指南](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html) | 图 27、24 的设备和存储说明 |
| [Fujitsu 规格](https://global.fujitsu/en-global/technology/research/fugaku/specifications) | 图 14b 使用 RIKEN 发布的 A64FX 图 |
| [Lustre 2008](https://wiki.lustre.org/images/5/56/Lustre_workshop_Oleg.pdf) | 图 33 采用较新讲义和 NCAR 条带图，旧版第 3 页列作对读 |
| [LUG 2023](https://wiki.lustre.org/images/1/13/LUG2023-Amazon_Lustre_FSX-Osborne.pdf) | 图 33c |
| [Orion](https://www.olcf.ornl.gov/olcf-resources/data-visualization-resources/orion/) | 图 24b |
| [LLIO 2025](https://www.r-ccs.riken.jp/fugaku/docs/workshop/2025/others/Fugaku_User_Briefing_Topic-LLIO_202507.pdf) | 图 23 用 RIKEN 系统图，补充讲义第 2、4–6 页 |
| [GFS](https://research.google/pubs/the-google-file-system/) | 图 51a |
| [MapReduce](https://research.google/pubs/mapreduce-simplified-data-processing-on-large-clusters/) | 图 51b |
| [Bigtable](https://research.google/pubs/bigtable-a-distributed-storage-system-for-structured-data/) | 图 51c |
| [WSC](https://research.google/pubs/the-datacenter-as-a-computer-designing-warehouse-scale-machines/) | 图 60 |
| [PaxosStore](https://www.vldb.org/pvldb/vol10/p1730-lin.pdf) | 图 53 |
| [OceanBase](https://docs.oceanbase.com/oceanbase-database/oceanbase-architecture) | 图 54 选用系统论文图，产品手册另作参考 |
| [Fuxi](https://eprints.whiterose.ac.uk/id/eprint/91136/1/vldb2014.pdf) | 图 55 |
| [Sigma 与 Fuxi](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md) | 图 56 |
| [Pangu](https://www.usenix.org/conference/fast23/presentation/li-qiang-deployed) | 图 58a |
| [神龙 2017](https://developer.aliyun.com/article/223516) | 图 58c、58d |
| [Borg](https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/) | 图 57 |
| [Facebook 开放计算](https://engineering.fb.com/2011/04/08/core-infra/inside-the-open-compute-project-server/) | 图 65c |
| [Triplet 规范](https://www.opencompute.org/documents/server-chassis-and-triplet-hardware-v10) | 图 65a、65b |
| [Jupiter](https://research.google/pubs/jupiter-rising-a-decade-of-clos-topologies-and-centralized-control-in-googles-datacenter-network/) | 图 65d、65e |
| [TPU v1](https://research.google/pubs/in-datacenter-performance-analysis-of-a-tensor-processing-unit/) | 图 69a |
| [DGX-1](https://developer.nvidia.com/blog/?p=7684) | 图 69b |
| [DGX H100](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) | 8.2 DGX 组图 b |
| [HGX 底板](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components.html) | 8.2 DGX 组图 a |
| [SuperPOD](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/dgx-superpod-architecture.html) | 8.2 DGX 组图 (c)(d) |
| [CloudMatrix384 论文](https://arxiv.org/pdf/2506.12708) | 8.3 CloudMatrix384 |
| [Meta GenAI](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/) | 8.6 Meta 集群与带宽图 |
| [Fire-Flyer 2](https://arxiv.org/pdf/2408.14158) | 8.4 Fire-Flyer |
| [TPU v4](https://arxiv.org/pdf/2304.01433) | 8.3 TPU v4 |
| [Network Fabrics](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/network-fabrics.html) | 8.4 SuperPOD |
| [Storage Architecture](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-h100/latest/storage-architecture.html) | 8.4 SuperPOD 网络图 (c) |
| [Mooncake](https://www.usenix.org/system/files/fast25-qin.pdf) | 8.4 Mooncake |
| [AI Hypercomputer](https://docs.cloud.google.com/ai-hypercomputer/docs/overview) | 8.4 AI Hypercomputer 保留 Google 发布资料原图，概览文档补充 |

## 出版核对

OceanBase 的 2022 年论文载有 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 声明，采用未重绘图 1。PaxosStore 首页同样标有 CC BY-NC-ND 4.0，Fuxi 首页标有 [CC BY-NC-ND 3.0](https://creativecommons.org/licenses/by-nc-nd/3.0/)。商业出版及改编须另行确认授权。照片授权须由原权利方确认，新闻转载页只用来核对来源。正式出版前特别核对商业用途、单图权利和重新组合条件。
