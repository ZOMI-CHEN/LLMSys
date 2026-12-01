<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.6 NPU 架构

**大纲范围**　昇腾 Da Vinci：Cube/Vector/Scalar、L0/L1、Unified Buffer、显式数据搬运；Google TPU：MXU、Systolic Array、Vector/Scalar Unit、片上 Buffer；计算阵列、Dataflow、存储组织与调度对比

## TPU、NPU 与专用加速器

**贯穿模型写作切入点**　对同一矩阵映射比较 SIMT、systolic array 和专用数据流，记录数据搬运和算子覆盖。

### SIMT 与 Systolic Array

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与加速器讲次，配合 slide 图示。
- **官方资料** [CUDA Programming Guide](<https://docs.nvidia.com/cuda/cuda-programming-guide/>) — 官方手册。按执行模型、内存模型和异步数据移动章节查 CUDA 语义。
- **论文** [In-Datacenter Performance Analysis of a Tensor Processing Unit](<https://arxiv.org/abs/1704.04760>) — 原始论文。读矩阵阵列、片上缓存、数据通路与工作负载分析。

### DSA、Dataflow 与 Da Vinci

- **课程讲义** [MIT 6.5900: Accelerators II](<https://csg.csail.mit.edu/6.5900/Lectures/L24split.pdf>) — 用专用加速数据流示例说明计算单元复用和局部存储的设计约束。
- **论文** [Understanding Reuse, Performance, and Hardware Cost of DNN Dataflows](<https://arxiv.org/abs/1805.02566>) — 原始论文。对照数据复用、映射、带宽与利用率模型。
- **论文** [Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural Networks](<https://doi.org/10.1109/JSSC.2016.2616357>) — 原始论文。比较重用、数据搬运及 row-stationary dataflow。
- **论文** [DaVinci: A Scalable Architecture for Neural Network Computing](<https://ieeexplore.ieee.org/document/8835279>) — 原始论文。读 Cube、Vector 与 Scalar 单元及内存层次。

### 国产 GPU/NPU 软件接口

- **官方资料** [Ascend C operator development](<https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0063.html>) — 厂商文档入口。查异构计算核、Global/Local Tensor 与流水层。
- **官方资料** [AscendNPU IR compiler: Introduction](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/AscendNPUIR/docs/source/en/introduction/introduction.md>) — 官方文档。核对 Ascend 编译层次、IR 目标和后端集成。
- **官方资料** [后摩大道 M30 TCIM 用户手册](<https://developer.houmoai.com/hmdoc/m30/software-manual/latest/model-build-and-inference/tcim_user_guide/1_intro/index.html>) — 厂商中文文档。查看模型编译输入、配置、编译产物和执行限制。
- **官方资料** [Huawei CANN](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/index/index.html>) — 厂商栈入口。查看图引擎、算子库、编译器和运行时的层次。
- **官方资料** [vLLM Ascend documentation](<https://docs.vllm.ai/projects/ascend/en/latest/>) — 官方文档。核对支持模型、CANN 及设备版本、图模式与并行策略。

## 端侧 AI 芯片架构

**贯穿模型写作切入点**　按端侧功耗与内存上限估算可部署的蒸馏模型版本，将两个大模型用作云侧参考。

### SoC NPU 与异构 backend

- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、加速器和部署讲次，概括资源受限场景中的软硬件取舍。
- **代码教程** [Hugging Face LeRobot: π₀](<https://huggingface.co/docs/lerobot/pi0>) — 对照策略配置、动作 chunk 和部署入口，复核 VLA 推理的时序。
- **官方资料** [Qualcomm AI Engine Direct](<https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk>) — 官方入口。看异构 backend、性能与设备支持。
- **官方资料** [PyTorch ExecuTorch](<https://docs.pytorch.org/executorch/stable/index.html>) — 官方文档。了解 export、backend delegate、量化及端侧部署。

### 独立 NPU、PCIe NPU、功耗与算子覆盖

- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、加速器和部署讲次，概括资源受限场景中的软硬件取舍。
- **课程讲义** [MIT: TinyML and Efficient Deep Learning Computing](<https://hanlab.mit.edu/courses/2023-fall-65940>) — 按硬件、量化和部署专题定位历史课程资料，比较端侧算力与能效。
- **官方资料** [Microchip Hailo-10H](<https://www.microchip.com/en-us/product/hailo-10h>) — 产品文档。核对独立加速器的 PCIe、片上存储、支持模型和功耗口径。
- **官方资料** [Intel OpenVINO: NPU Device](<https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html>) — 官方文档。查编译缓存、支持性和设备性能配置。
- **基准官网** [MLPerf Client benchmark](<https://mlcommons.org/benchmarks/client/>) — 基准官网。查看端侧生成负载、指标与提交细则。
