<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.6 集群供配电 & 散热

**大纲范围**　供电体系：变压器、UPS、PDU、PSU、HVDC、800 VDC、BESS；散热体系：风冷、冷板式液冷、浸没式液冷、CDU、冷却回路；功率密度、供电效率、PUE 与 WUE

**贯穿模型写作切入点**　分别记录满载训练和突发推理的 IT 功率、配电和冷却，按同一 PUE 边界估算成本。

## Rack-Scale、Compute Tray 与 Liquid Cooling

- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **官方资料** [Inside the NVIDIA Vera Rubin Platform](<https://developer.nvidia.com/blog/inside-the-NVIDIA-rubin-platform-six-new-chips-one-ai-supercomputer/>) — 官方工程解读。跟踪 GPU、CPU、NIC、DPU、交换与机柜组合。
- **官方资料** [NVIDIA GB200 NVL72](<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>) — 官方规格。查 GPU、NVLink-C2C、机柜互联和计算托盘布局。
- **标准规范** [OCP Advanced Cooling Solutions](<https://www.opencompute.org/documents/ocp-acs-liquid-cooling-cold-plate-requirements-pdf>) — 规范项目。沿冷板、冷却液与 CDU 文档查机柜散热接口。

## CDU、HVDC、800V DC 与 PUE

- **工程白皮书** [OCP: Modular TCS at Cloud Scale](<https://www.opencompute.org/documents/ocp-wp-submittal-modular-tcs-at-cloudscale-design-delivery-selection-guidance-dlm1-docx-pdf>) — 用技术冷却系统流程补足机柜、冷却分配和设施热交换的设计条件。
- **工程白皮书** [NVIDIA DGX SuperPOD A100 Reference Architecture](<https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/gated-resources/nvidia-dgx-superpod-a100.pdf>) — 由计算、管理、存储和 IB 网络的独立平面推导集群拓扑，硬件型号用于历史案例。
- **标准规范** [OCP Advanced Cooling Solutions](<https://www.opencompute.org/documents/ocp-acs-liquid-cooling-cold-plate-requirements-pdf>) — 规范项目。沿冷板、冷却液与 CDU 文档查机柜散热接口。
- **技术报告** [NVIDIA 800 VDC Architecture for AI Factories](<https://developer.nvidia.com/blog/nvidia-800-v-hvdc-architecture-will-power-the-next-generation-of-ai-factories/>) — 厂商工程报告。查看 AC/DC 转换边界、配电和功率密度。
- **官方资料** [The Green Grid: PUE comprehensive examination](<https://archive.thegreengrid.org/en/resources/library-and-tools/20-PUE%3A-A-Comprehensive-Examination-of-the-Metric>) — 定义方资料。查设施能耗、IT 能耗和测量边界。

## 智算中心的设施侧设计

- **标准组织** [OCP Open Data Center for AI](<https://www.opencompute.org/projects/strategic-initiatives/open-data-centers-for-ai/>) — 从站点供电、机柜设施和水系统衔接理解高密度 AI 集群的建设约束。
- **标准组织** [OCP Cooling Environments](<https://www.opencompute.org/projects/cooling-environments/>) — 对照冷板、CDU 和后门换热器的边界，区分设施水环路与 IT 设备侧冷却。
