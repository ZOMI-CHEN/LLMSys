<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 6.6 新型 Scale-Up 互联架构

**规划与性能分析**　以 NVLink 为基线，跟踪同一次远端访问，比较五种方案的场景、物理层、协议栈、端点与控制器、交换路径、地址映射、一致性、可靠性、流控、拥塞、网络内计算、拓扑、有效带宽、时延、开放性与兼容性。分别记录规范能力、已实现产品、商用规模和路线图。

**大纲范围**　UALink、灵衢 UnifiedBus、Scale-Up Ethernet：ESUN、SUE-T；协议语义、交换架构、流控机制、异构互联与规模扩展

**贯穿模型写作切入点**　用相同表格比较链路、协议访问、寻址、交换与公开生态。

## UALink、协议语义与交换

- **技术博客** [UALink Consortium: 200G 1.0 Specification Overview](<https://ualinkconsortium.org/blog/ualink-200g-1-0-specification-overview-802/>) — 用拓扑和链路图理解开放 scale-up、交换结构和协议范围。
- **官方资料** [UALink Consortium specifications](<https://ualinkconsortium.org/specification/>) — 联盟白皮书。读 memory semantics、交换端口和协议层。

## 灵衢 UB 与超节点拓扑

- **工程教程** [Huawei Cloud: Atlas 950 SuperPoD Overview](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html>) — 对照逻辑计算单元、交换互联和Host节点，厘清 scale-up 的系统层级。
- **官方资料** [Huawei SuperPoD interconnect overview](<https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech>) — 厂商发布。提取灵衢 UB 的互联设计动机、公开语义和系统范围。
- **官方资料** [Huawei Atlas 950 SuperPoD topology](<https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html>) — 官方中文文档。查超节点内组网、计算节点和交换边界。

## 统一比较路径

- Broadcom SUE、SUE-Lite、SUE-T、OCP ESUN 与 UEC 的 Scale-Up 扩展。核对 Ethernet 如何承载 Load/Store/Atomic、低开销封包、链路重传与信用流控，追踪 Tomahawk Ultra 交换路径。Scale-Out 见 6.8。
- UALink 从 Accelerator Endpoint 到 Switch，核对协议分层、事务、寻址、可靠传输、流控与域扩展。
- 华为灵衢 UnifiedBus 从 HCCS 演进到 UB，按 UB 1.0、2.0 和后续公开规范核对 Load/Store、URMA、UMMU、资源池化、UB Fabric 与 CXL 的语义边界。
- 中国移动 OISA 全向智感互联按协议层次追踪 OISA 2.0、IP Core、端点与交换芯片，核对异构 GPU/NPU 互通和开放 IP 生态。
