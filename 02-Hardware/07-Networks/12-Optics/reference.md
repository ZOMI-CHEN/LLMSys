<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 7.12 光互联与交换

**大纲范围**　硅光、光模块、800G/1.6T/3.2T；光电集成：LPO、NPO、CPO；光交换：OCS、MEMS、光路重构；光电混合网络、带宽密度、传输距离与能耗

**贯穿模型写作切入点**　比较换代后链路带宽、每 bit 功耗、重构时间，以及 MoE 跨机调度对重构的容忍度。

## 800G/1.6T、Silicon Photonics、CPO 与 NPO

- **技术讲义** [OIF: Co-Packaging Interoperability Demonstration](<https://www.oiforum.com/wp-content/uploads/OIF_ECOC2022_Co-Packaging_Demo_Slideset.pdf>) — 看光源、光引擎、封装与电连接的演示图，适合画系统组件位置。
- **论文** [Jupiter Evolving: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking](<https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/>) — 原始论文。看从 Clos 演进到光电混合拓扑的容量与重构条件。
- **标准规范** [IEEE P802.3dj Task Force](<https://www.ieee802.org/3/dj/>) — 标准工作组。核对 800 Gb/s 和 1.6 Tb/s 电气、光学接口的进度与范围。
- **标准规范** [OIF: Co-Packaging](<https://www.oiforum.com/technical-work/hot-topics/co-packaging/>) — 标准项目。查共封装光学接口、外置光源及规范边界。

## OCS、MEMS 与光电混合拓扑

- **技术讲义** [OIF: Co-Packaging Interoperability Demonstration](<https://www.oiforum.com/wp-content/uploads/OIF_ECOC2022_Co-Packaging_Demo_Slideset.pdf>) — 看光源、光引擎、封装与电连接的演示图，适合画系统组件位置。
- **标准规范** [IEEE P802.3dj Task Force](<https://www.ieee802.org/3/dj/>) — 标准工作组。核对 800 Gb/s 和 1.6 Tb/s 电气、光学接口的进度与范围。
- **论文** [Mission Apollo: Landing Optical Circuit Switching at Datacenter Scale](<https://arxiv.org/abs/2208.10041>) — 原始论文。查大规模光路交换的硬件实现、编排及部署限制。
- **论文** [Jupiter Evolving: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking](<https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/>) — 原始论文。看从 Clos 演进到光电混合拓扑的容量与重构条件。
