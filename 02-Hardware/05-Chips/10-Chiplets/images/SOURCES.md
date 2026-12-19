# 5.10 配图来源与使用范围

文件名的主干对应正文图号锚点 `fig-主干`。编号对应本节文末文献。五张教学图保留同名 draw.io 源文件，均为独立绘制，尺寸不按比例。网页原图保持原始内容，PDF 图截取图面，未改动数据。原图著作权归各权利人。

Tingbo He © 2026 的 [21] Figures 2、3 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 引用，裁去页面正文和图注。其他第三方图用于本地书稿中针对原图的技术讲解与核对，未取得统一的对外转载授权，公开分发前需逐项确认使用依据。

|文件|原始资料|正文用途及定位|
|---|---|---|
|[hopper.png](hopper.png)|2 [Michael Andersch 等](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) NVIDIA，2022|单片上限，GH100 完整配置，Figure 3|
|[cross-sections.png](cross-sections.png) · [源稿](cross-sections.drawio)|6 [TSMC](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/cowos.htm) |横向布线，S、R、L 产品结构说明|
|[emib.png](emib.png)|7 [Intel Foundry](https://www.intel.com/content/www/us/en/foundry/packaging.htm) |局部桥，EMIB 2.5D 栏 EMIB-T，裁去透明边距|
|[bonding.png](bonding.png) · [源稿](bonding.drawio)|8 [TSMC](https://3dfabric.tsmc.com/english/dedicatedFoundry/technology/SoIC.htm) |装配粒度与朝向，SoIC-X CoW、WoW 及 [10]，通用剖面|
|[foveros.png](foveros.png)|9 [Intel Foundry](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2025-11/foveros-direct-3d-tech-brief.pdf) 2025|有源基底，第 2 页 Figure 2|
|[interface.jpg](interface.jpg)|10 [imec](https://www.imec-int.com/en/expertise/cmos-advanced/connect/3d-integration) |键合界面，Die-to-wafer 栏 2 µm 测试结构 TEM|
|[tsv.png](tsv.png)|11 [Uksong Kang](https://news.skhynix.com/en/creating-new-values-in-dram-using-through-silicon-via-technology-for-continued-scaling-in-memory-system-performance-and-capacity/) SK hynix，2019|堆栈内部，3D-TSV DRAM and HBM|
|[hbm.png](hbm.png)|11 [Uksong Kang](https://news.skhynix.com/en/creating-new-values-in-dram-using-through-silicon-via-technology-for-continued-scaling-in-memory-system-performance-and-capacity/) SK hynix，2019|堆栈外部，SoC-HBM System-in-Package|
|[partition.png](partition.png) · [源稿](partition.drawio)|4 [AMD](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf) 2026，PID#2258402-D|划分粒度，结合 [2][3] 归纳三种组织|
|[read-path.png](read-path.png) · [源稿](read-path.drawio)|13 [Debendra Das Sharma](https://www.uciexpress.org/_files/ugd/0c1418_c5970a68ab214ffc97fab16d11581449.pdf) UCIe Consortium，2022|远端读事务，依据第 4 页分层原理，缓存和流向为教学假设|
|[ucie.png](ucie.png)|13 [Debendra Das Sharma](https://www.uciexpress.org/_files/ugd/0c1418_c5970a68ab214ffc97fab16d11581449.pdf) UCIe Consortium，2022|协议与介质，第 4 页 Figure 4 (a)(b)|
|[blackwell.webp](blackwell.webp)|3 [Kyle Aubrey、Nick Stam](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era) NVIDIA，2025|双裸片，Figure 1|
|[rubin.webp](rubin.webp)|17 [Eduardo Alvarez、Vishal Mehta、Farshad Ghodsian](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai) NVIDIA，2026|互联与控制器，Figure 2|
|[cdna3.png](cdna3.png)|18 [AMD](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf) 2025，PID#2258402-B|MI300 系列，第 3 页 Figure 1，包含 CCD|
|[xcd.png](xcd.png)|18 [AMD](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-3-white-paper.pdf) 2025，PID#2258402-B|计算与存储层次，第 9 页 Figure 6，红线按端点和第 11 页解读|
|[cdna4.png](cdna4.png)|4 [AMD](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf) 2026，PID#2258402-D|MI350 系列，第 10 页 Figure 5|
|[ponte.png](ponte.png)|19 [Ravi Mahajan、Sandeep Sane](https://hc33.hotchips.org/assets/program/tutorials/Tutorial_Mahajan_Sane_HotChips_2021_Talk_final_Formatted_1.pdf) Hot Chips 33，2021|横纵互联，保留完整第 37 页|
|[critical.png](critical.png) · [源稿](critical.drawio)|21 [Tingbo He](https://link.springer.com/content/pdf/10.1007/s11432-026-5028-5.pdf) Science China Information Sciences，2026，69(8)，183401|寄存器路径，依据第 4 节独立构造单次跨层例子|
|[logicfolding.png](logicfolding.png)|21 [Tingbo He](https://link.springer.com/content/pdf/10.1007/s11432-026-5028-5.pdf) Science China Information Sciences，2026，69(8)，183401|跨层组合逻辑，第 4 页 Figure 2|
|[kirin.png](kirin.png)|21 [Tingbo He](https://link.springer.com/content/pdf/10.1007/s11432-026-5028-5.pdf) Science China Information Sciences，2026，69(8)，183401|堆叠与界面，第 5 页 Figure 3 (a)(b)|
|[soc.jpg](soc.jpg)|24 [imec](https://www.imec-int.com/en/articles/imec-highlights-benefits-3d-soc-design-and-backside-interconnects-future-high-performance) 2021|逻辑与存储，Figure 1，未来架构概念|
|[power.png](power.png)|22 [Tingbo He](https://arxiv.org/pdf/2609.04287) arXiv:2609.04287v1，2026|工作点，第 4 页 Figure 1，四组完整坐标|
|[stco.jpg](stco.jpg)|25 [imec](https://www.imec-int.com/en/press/imec-mitigates-thermal-bottleneck-3d-hbm-gpu-architectures-using-system-technology-co) IEDM 2025|热约束，Figure 2，累积优化步骤|
