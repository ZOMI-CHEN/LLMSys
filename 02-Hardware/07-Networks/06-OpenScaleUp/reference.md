<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.6 Scale-Up 互联演进

**大纲范围**　UALink、灵衢 UnifiedBus、Scale-Up Ethernet：ESUN、SUE-T；协议语义、交换架构、流控机制、异构互联与规模扩展

**贯穿模型写作切入点**　用相同表格比较链路、协议访问、寻址、交换与公开生态。

## UALink、协议语义与交换

- **技术博客** [UALink Consortium: 200G 1.0 Specification Overview](<https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/>) — 用拓扑和链路图理解开放 scale-up、交换结构和协议范围。
- **官方资料** [Huawei Atlas 950 SuperPoD topology](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html>) — 官方中文文档。查超节点内组网、计算节点和交换边界。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [UALink Consortium specifications](<https://ualinkconsortium.org/specification/>) — 联盟白皮书。读 memory semantics、交换端口和协议层。

## 灵衢 UB 与超节点拓扑

- **工程教程** [Huawei Cloud: Atlas 950 SuperPoD Overview](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html>) — 对照逻辑计算单元、交换互联和主机节点，厘清 scale-up 的系统层级。
- **技术博客** [UALink Consortium: 200G 1.0 Specification Overview](<https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/>) — 用拓扑和链路图理解开放 scale-up、交换结构和协议范围。
- **官方资料** [Huawei SuperPoD interconnect overview](<https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech>) — 厂商发布。提取灵衢 UB 的互联设计动机、公开语义和系统范围。
- **官方资料** [Huawei Atlas 950 SuperPoD topology](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html>) — 官方中文文档。查超节点内组网、计算节点和交换边界。
