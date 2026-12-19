<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.2 超节点架构

**大纲范围**　Scale-Up Domain、计算域与通信域、Switch Fabric、内存访问语义、跨机柜扩展；代表架构：NVIDIA NVL72/NVL576、华为 Atlas、AMD Helios、Google TPU Pod；架构对比与扩展边界

## NVIDIA 超节点体系

**贯穿模型写作切入点**　以平台规格表核对两模型的 HBM 驻留、域内通信字节和跨域路径。

### HGX、GB200 与 GB300 NVL72

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。
- **官方资料** [NVIDIA HGX](<https://www.nvidia.com/en-us/data-center/hgx/>) — 厂商规格。把板级平台和机柜级系统纳入同一拓扑比较。
- **官方资料** [NVIDIA GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>) — 官方规格。查 GPU、NVLink-C2C、机柜互联和计算托盘布局。
- **官方资料** [NVIDIA GB300 NVL72](<https://www.nvidia.com/en-us/data-center/gb300-nvl72/>) — 官方规格。对照 GB200 和 GB300 的容量、计算精度和机柜互联。

### Rubin、NVLink Switch 与 Rack-Scale

- **厂商公告** [NVIDIA Vera Rubin Ramps Into Full Production](<https://nvidianews.nvidia.com/news/vera-rubin-full-production-agentic-ai-factory>) — 记录 2026 年量产公告与机柜、网络组合。厂商性能倍数需要结合测试条件阅读。
- **技术博客** [NVIDIA: Understanding NCCL Tuning to Accelerate GPU-to-GPU Communication](<https://developer.nvidia.com/blog/?p=103262>) — 通过消息大小及拓扑例子解释如何选择 algorithm、protocol 和 channel。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。
- **官方资料** [NVIDIA NVLink and NVLink Switch](<https://www.nvidia.com/en-us/data-center/nvlink/>) — 官方规格。比较代际带宽、交换域，并核对单向与双向的口径。

## 国产超节点架构

**贯穿模型写作切入点**　把 Dense TP 与 MoE EP 映射到公开拓扑，单独记录平台披露的链路、计算域和通信域。

### 昇腾 Atlas 与计算域

- **官方资料** [Huawei SuperPoD interconnect overview](<https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech>) — 厂商发布。提取灵衢 UB 的互联设计动机、公开语义和系统范围。
- **工程教程** [Huawei Cloud: Atlas 950 SuperPoD Overview](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html>) — 对照逻辑计算单元、交换互联和Host节点，厘清 scale-up 的系统层级。
- **官方资料** [Huawei CANN](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/index/index.html>) — 厂商栈入口。查看图引擎、算子库、编译器和运行时的层次。
- **官方资料** [Huawei Atlas 950 SuperPoD topology](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html>) — 官方中文文档。查超节点内组网、计算节点和交换边界。

### 灵衢 UB 与通信域

- **工程教程** [Huawei Cloud: Atlas 950 SuperPoD Overview](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html>) — 对照逻辑计算单元、交换互联和Host节点，厘清 scale-up 的系统层级。
- **官方资料** [Huawei Atlas 950 SuperPoD topology](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html>) — 官方中文文档。查超节点内组网、计算节点和交换边界。
- **官方资料** [UALink Consortium specifications](<https://ualinkconsortium.org/specification/>) — 联盟白皮书。读 memory semantics、交换端口和协议层。
- **官方资料** [Huawei SuperPoD interconnect overview](<https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech>) — 厂商发布。提取灵衢 UB 的互联设计动机、公开语义和系统范围。
- **官方资料** [Huawei HCCL API reference](<https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/API/hcclapiref/hcclcpp_07_0001.html>) — 官方接口文档。定位通信组、集合原语和接口约束。
