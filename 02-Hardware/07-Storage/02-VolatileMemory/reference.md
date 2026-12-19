<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.2 易失性存储

**大纲范围**　SRAM、DRAM、DDR、LPDDR、GDDR、HBM；存储单元、Row Buffer、Bank、Rank、Channel、Memory Controller；内存访问、并行读写、刷新机制、带宽与时延

## 存储介质与层次

**贯穿模型写作切入点**　给每类状态指定顺序/随机模式、访问粒度和读写比例，比较各层 IOPS 与带宽。

### HBM、HBF、DRAM 与容量

- **原理教程** [Linux Kernel: CXL Devices and Protocols](<https://docs.kernel.org/driver-api/cxl/devices/device-types.html>) — 用 Type 1/2/3 设备说明 CXL.io/cache/mem 的组合及Host可见性。
- **技术博客** [SK hynix: First HBF Standard Specifications](<https://news.skhynix.com/en/hbf-at-fms-2026/>) — 由厂商图示了解传统 NAND 与高带宽 Flash 设计目标和规范状态。
- **标准规范** [JESD270-4: High Bandwidth Memory DRAM (HBM4)](<https://www.jedec.org/standards-documents/docs/jesd270-4>) — 标准。查 HBM4 接口、通道、时序和速率定义。
- **官方资料** [Sandisk and SK hynix: HBF OCP Technical Specification release](<https://www.sandisk.com/company/newsroom/press-releases/2026/2026-08-03-Sandisk-and-sk-hynix-advance-global-standardization-of-hbf>) — 官方公告。循标准链接查控制器、3D NAND 堆叠、容量和访问规格。
- **标准规范** [Compute Express Link specifications](<https://computeexpresslink.org/cxl-specification/>) — 联盟规范。读 CXL.io/cache/mem、Type 3、池化及一致性模型。

### NVMe SSD、Object Storage、IOPS 与 Latency

- **代码教程** [PyTorch Data Loading Optimization](<https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>) — 逐项增加 worker、prefetch 和 pinned memory，通过测量辨识前台等待。
- **官方资料** [NVIDIA GPUDirect Storage Overview](<https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html>) — 官方文档。看 DMA 直达 GPU 的路径、兼容性与 fallback。
- **标准规范** [NVM Express specifications](<https://nvmexpress.org/specifications/>) — 标准入口。查队列、命令、namespace 和控制器接口。
- **官方资料** [Amazon S3 data consistency model](<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html#ConsistencyModel>) — 官方文档。查对象级一致性、更新语义和限制。
- **基准官网** [MLPerf Storage](<https://mlcommons.org/benchmarks/storage/>) — 基准官网。查训练数据读取、checkpoint 和模拟NPU吞吐。

## HBM 与先进堆叠存储

**贯穿模型写作切入点**　按每NPU可用容量、带宽和实际硬件功率预算，估算两模型的最小驻留设备数。

### HBM3E、容量与带宽

- **技术博客** [Inside NVIDIA Rubin GPU Architecture](<https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/>) — 厂商工程文章。查 Rubin 计算精度、HBM4 与架构特性。
- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **官方资料** [Micron HBM3E](<https://www.micron.com/products/memory/hbm/hbm3e>) — 厂商规格。区分堆叠容量、带宽和平台可用规格。

### HBM4、TSV、Pseudo Channel 与功耗

- **课程讲义** [ANU Parallel Systems: GPU Memory Model and Management](<https://comp.anu.edu.au/courses/comp4300/assets/lectures/Lecture_GPUs_partIII.pdf>) — 查寄存器、shared memory 和全局内存的数据通路与访问代价。
- **标准规范** [JESD270-4: High Bandwidth Memory DRAM (HBM4)](<https://www.jedec.org/standards-documents/docs/jesd270-4>) — 标准。查 HBM4 接口、通道、时序和速率定义。
- **官方资料** [Micron HBM4](<https://www.micron.com/products/memory/hbm/hbm4>) — 厂商资料。对照实际产品规格、堆叠密度、接口宽度和速率。
- **技术博客** [Inside NVIDIA Rubin GPU Architecture](<https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/>) — 厂商工程文章。查 Rubin 计算精度、HBM4 与架构特性。
