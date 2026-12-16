<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 1.11 世界模型与具身智能

## 目录大纲

**大纲范围**　世界模型的不同定义与技术视角；环境状态表示、World Dynamics、RSSM、Action-conditioned Prediction；生成式世界模型、潜空间世界模型、空间智能与三维世界表示；VLA 的动作表示、Action Tokenizer、Action Expert、Action Chunking 与连续动作生成；World-Action Model、预测式规划、世界动作联合建模；具身智能的数据、学习范式、Sim-to-Real、实时动作生成与闭环执行。

**贯穿模型写作切入点**　以机器人根据语言指令抓取红色杯子并放入托盘为统一任务，引入 LLMSys-Embodied 教学参考模型。持续追踪环境观测、潜空间状态、候选动作、预测轨迹、动作矩阵及实际控制周期，分别计算视觉编码、VLM Backbone、Action Expert、动作块采样、世界预测、轨迹搜索与实际动作执行的时间及计算开销。

**核心技术主线**　世界表示 → 环境动力学 → 世界预测 → 动作生成 → 世界动作融合 → 闭环执行。

### 世界模型与具身智能概述

从 1.8–1.10 的生成、模态信息表示与潜空间预测承接世界建模，并比较不同研究传统的定义。

- LLM、VLM、VLA、World Model、WAM 的区别与联系。
- 世界模型在学术界与产业界的不同定义。
- Ha、Schmidhuber、Hafner 的环境动力学视角。
- Yann LeCun 的预测式认知视角。
- 李飞飞与 World Labs 的空间智能及功能分类视角。
- Google DeepMind 的交互式世界模拟视角。
- NVIDIA 的 Physical AI 与 World Foundation Model 视角。
- 建立本书采用的广义与狭义世界模型定义。
- Observation、State、Latent、Action、Policy、Dynamics。
- MDP、POMDP 与具身智能感知行动闭环。
- 建立全文统一数学符号与机器人抓取案例。

### 世界模型与环境动力学

用 RSSM、Dreamer 与动作条件预测说明状态更新和想象轨迹的用途。

- World Models、PlaNet、Dreamer、DreamerV3。
- 状态编码与潜空间世界状态。
- Recurrent State-Space Model（RSSM）。
- 确定性状态与随机潜变量。
- Forward Dynamics 与 Action-conditioned Prediction。
- Latent Imagination 与 Imagined Rollout。
- 基于世界模型的策略学习与预测式规划。
- Model Predictive Control（MPC）。
- 多步状态预测、计算成本与预测误差累积。

### 空间智能与现代世界模型

并列比较视频生成、三维世界表示、潜空间预测和交互模拟。

- 从视频生成到动作条件世界预测。
- Video Tokenizer、时空 Latent 与世界动态建模。
- Genie 系列与交互式世界模型。
- NVIDIA Cosmos 系列与物理世界基础模型。
- JEPA、V-JEPA 2 与潜空间世界预测。
- Action-conditioned Latent Prediction 与预测式规划。
- 李飞飞、World Labs 与空间智能。
- 三维世界结构、空间一致性与持久世界状态。
- 视频、抽象表征与三维空间状态的表示及计算差异。
- 世界模型的物理可靠性、长期一致性与交互局限。

### 视觉语言动作模型（VLA）

沿 Action Token、ACT、Diffusion Policy 和 π 系列对照动作生成形式。

- 机器人动作空间及连续动作表示。
- Action Tokenizer 与动作离散化。
- RT-1、RT-2、OpenVLA 与 FAST。
- 连续动作回归。
- ACT 与 Action Chunking。
- Diffusion Policy 与连续动作分布建模。
- π₀ 的 VLM Backbone、Action Expert 与 Flow Matching。
- π₀.₅、π\*₀.₆、π₀.₇ 等技术演进。
- NVIDIA GR00T N 系列与 Gemini Robotics。
- 跨本体学习、技能组合与具身记忆。
- 自回归与连续生成式 VLA 的计算、缓存与时延差异。

### 世界动作模型（WAM）

用预测规划和统一基础模型接口解释世界预测与动作生成的组合方式。

- World Model、VLA 与 WAM 的统一数学框架。
- Forward Dynamics 与 Inverse Dynamics。
- 基于未来世界状态预测的动作生成。
- 基于候选动作的世界预测与轨迹筛选。
- 世界状态与动作的联合建模。
- WorldVLA、DreamZero、Cosmos Policy、GR00T 2 等代表架构。
- 视频生成Backbone与潜空间预测Backbone的世界动作建模。
- VLM-based、World Model-based 与 Hybrid World-Action 路线。
- NVIDIA Cosmos、GR00T、DreamZero 等模型的技术关系。
- 世界模型是否需要参与在线推理。
- 世界动作联合建模的泛化收益、物理可靠性、计算成本与未解问题。

### 具身智能的学习与闭环执行

在数据和学习范式中保留 Sim-to-Real，并用实时动作控制算例分析多时间尺度闭环。

- 图文、视频、人类示教、机器人遥操作与真实交互数据。
- Open X-Embodiment、DROID 等机器人数据体系。
- Behavior Cloning、模仿学习、强化学习与经验学习。
- Cross-Embodiment Learning。
- 仿真数据、合成数据、Domain Randomization 与 Sim-to-Real。
- Action Chunking、Prediction Horizon 与 Execution Horizon。
- Control Frequency 与 Policy Frequency。
- Real-Time Chunking、异步动作生成与动作缓冲。
- 世界预测、模型推理、动作执行与闭环反馈。
- 具身智能多时间尺度计算架构与系统性能分析。

**写作原则**

- 不将世界模型等同于视频生成，不将具身智能等同于 VLA。
- 不按照厂商或者模型发布时间简单罗列技术。
- 不将不同研究机构的技术视角描述为相互排斥的定义。
- 不将 Action Chunking 与动作生成算法混为同一技术维度。
- 不将世界模型训练阶段的想象轨迹学习等同于推理阶段的在线规划。
- 不将所有世界模型与策略模型的组合都定义为 WAM。
- 不预设 WAM 必然替代 VLA，不预设任何厂商的技术路线已经最终收敛。
- 将 2026—2028 年的前沿技术及发展趋势自然融入各正文小节，不单独设置趋势章节。
- 使用统一数学符号、贯穿任务和教学参考模型。
- 计算分析融入各模型架构介绍，严格区分理论计算、教学假设与实际实验结果。
- 承接 1.8、1.9、1.10，不重复 Diffusion、Flow Matching、VLM 和 JEPA 的基础原理。
- 以算法架构、数学原理、计算特征为核心，不展开机械设计、运动学求解、仿真器使用教程与推理引擎实现。
- 全文规划约 12 张统一风格的核心技术图。

尤其需要保持一个基本判断：**世界模型与具身智能仍然是一个开放的技术领域。本节应教会读者理解和分析不同技术路线，而不是过早给出哪一种架构必然成为未来主流的结论。**

## **一、文章定位与核心技术主线**

**我建议将本节定位为从大模型的信息预测能力，走向物理世界的理解、预测、决策与行动。** 重点建立世界模型、视觉语言动作模型（VLA）、世界动作模型（WAM）之间的统一认知框架，而不是按照机器人模型的发展历史罗列技术。

作为《大模型系统》第一章的收尾，本节需要自然承接前三节的内容：

- **1.8 扩散模型与生成架构**：如何生成连续、高维的数据。
- **1.9 多模态大模型**：如何理解与表示不同模态的信息。
- **1.10 新架构与预测式学习**：如何学习抽象表征与预测未来。
- **1.11 世界模型与具身智能**：如何将世界理解、未来预测与物理行动结合起来。

图 1.11-1：从大模型基础架构到具身智能的技术全景。箭头表示技术联系与融合方向，而不是必然的架构替代关系。

![从大模型基础架构到具身智能的技术全景。箭头表示技术联系与融合方向，而不是必然的架构替代关系。](images/world-convergence.png)

与前面相对成熟的 Transformer、Attention、MoE 等技术不同，世界模型与具身智能目前仍然处于多种技术范式并行探索的阶段。

因此，本节需要同时兼顾两个目标：

一是建立具有长期价值的数学与技术基础；二是让读者理解业界正在探索哪些方向、为什么存在这些方向，以及目前还有哪些问题没有解决。

不单独设置 2026—2028 年技术趋势章节，而是将前沿进展融入各个技术小节。

## **三、每个小节具体应该怎么写**

### **01 世界模型与具身智能概述**

**核心问题：什么是世界模型？为什么学术界与产业界至今没有形成统一的定义？**

这是本次修改后新增的重要内容。我建议不要急着给出定义，而是先展示不同研究者到底在解决什么问题。

[浅谈世界模型（上篇）-腾讯云开发者社区-腾讯云](https://images.openai.com/static-rsc-4/JYKGGjiXxa1nCqjD8KY-3Fl4xCYFfkF8AL-rJ7LRhU1_LPFkVJMAjafk4-KhfALgDOrsMfaGqsRz5Xz0WHELfPOjwC39tDna4mbCeAGiUyWR4tfP-WZ7ULo3GwIJt1_ahM2kEVR_JXXy2wc1PS-q_JQsRTEuOF58scCRJEWB5js?purpose=inline)

**Ha、Schmidhuber、Hafner：环境动力学**

在模型内部学习环境状态的演化规律，利用想象轨迹进行策略学习与规划。

代表：World Models、PlaNet、Dreamer

[World Models Part 2: JEPA, V-JEPA 2 & LeWorld - Slidev](https://images.openai.com/static-rsc-4/L7yp_Jq-1IMjZuyyS7iztM37nGQL0_GF1phsw-O2Chyg27LT2tgwBQObPw98UDwyKV9YyurgD-e03waFfIV0HqhxguKNI5etATGDvlBMe1FWKezhR5LkcLOeViBoElcu9UE054UR39uOBhTG6FrkyUyTzGN4dSWPm07HK7AzDXw?purpose=inline)

**Yann LeCun、Meta：预测式认知**

不必重建全部视觉细节，而是学习能够支持预测、推理和决策的抽象世界表征。

代表：JEPA、V-JEPA 2

[World Labs、テキストや画像から3D世界を生成する「Marble」を一般公開－アーティストとエンジニアのための3D世界生成プラットフォーム「Marble Labs」も開設](https://images.openai.com/static-rsc-4/E9hMet3ZN1_0Y3FKviAsCS1K3MYGvYa8IzEbydFb__i7jXjRdYJ6Wg-GiY6tw5h5suLCtc2waaL846dle84MNW1rjw7NikY5H0_LyeLNQDfTEHYgQ5JB5TY7Z8NPoriFW452qeh-n1KMybcdpZ9Aanm4B_25naY2TXxO4IQFa5c?purpose=inline)

**李飞飞、World Labs：空间智能**

强调三维世界的结构、空间关系、持久状态以及感知和交互能力。

代表：Marble、Spatial World Models

[Genie: DeepMind가 공개한, 생성적 상호작용 환경 모델(Generative Interactive Environments) - 읽을거리&정보공유 - PyTorchKR](https://images.openai.com/static-rsc-4/5HbREhTdoXdXpk_BH7F5U3VXVcnExI4KPDzJdbR-t4xXv7r-Tn-pRl3cu01Xp1gGt_PN4ag4wfB_fEBAKcnQocVyhAUwZIAWMsrTGuTqwx47SEEYCCXwoX0DZYl2-l7VWvUSmvA1myzmcC9TEQq2qZrt4MtT8CIYaK1fRMu1Q7I?purpose=inline)

**Google DeepMind：交互式世界模拟**

通过生成式模型模拟环境对动作的响应，使生成的世界能够被持续交互。

代表：Genie 系列

[ヒューマノイド開発を支援「NVIDIA Cosmos世界基盤モデル」とは・・ 世界モデルと世界基盤モデルの違いを解説　「NVIDIA AI Day Tokyo」レポート(2) | ロボスタ - ロボット･AI情報WEBマガジン](https://images.openai.com/static-rsc-4/GPzZR7k6jOyaJPx_u83YHoI1KM8LiWeGVdV7wS_e5WEVfHDr9VKttD-M-NwFz0ZIGCHBoBvnH5OtbDuHshVG686QK6eyA_EZTpSyhCWgXVAXNgM4EsbEQdgb_VOM3DNzHHOrdVTgBjHEs1SWy3VdcwU9jPMEyA21qqFCiZHADzU?purpose=inline)

**NVIDIA：物理 AI 基础模型**

将世界生成、物理推理、环境预测、合成数据与机器人策略学习结合起来。

代表：Cosmos、GR00T 相关研究

上述五类是为教材组织而归纳的研究视角，不是相互排斥的学术分类。

尤其建议重点参考李飞飞在 2026 年 6 月发表的 [A Functional Taxonomy of World Models](https://drfeifei.substack.com/p/a-functional-taxonomy-of-world-models?utm_source=chatgpt.com)。这篇文章尝试按照系统承担的功能，对世界模型进行分类，而不是按照使用的网络架构分类。

[image](https://www.google.com/s2/favicons?domain=https://drfeifei.substack.com\&sz=32)

Dr. Fei-Fei Li+2

图 1.11-2：基于功能视角理解世界模型，概念图参考 World Labs 的分类思想。

![基于功能视角理解世界模型，概念图参考 World Labs 的分类思想。](images/world-functions.png)

在介绍完不同观点后，给出本书自己的教学定义。

**广义世界模型：** 对环境的结构、状态、时间演化及交互规律进行学习和表示的计算模型，为世界理解、生成、预测、模拟和决策提供基础。

**狭义世界模型：** 对环境状态转移规律进行建模，预测给定动作条件下未来环境状态的模型。

\\[ p\_\theta(s\_{t+1}\mid s_t,a_t) \\]

进一步引入具身智能的基本闭环。

图 1.11-3：贯穿全文的机器人抓取任务与具身智能闭环。

![贯穿全文的机器人抓取任务与具身智能闭环。](images/world-loop.png)

由此建立两条最基本的数学关系：

世界如何变化：

\\[ s\_{t+1}\sim P(s\_{t+1}\mid s_t,a_t) \\]

智能体如何选择动作：

\\[ a_t\sim\pi\_\theta(a_t\mid o\_{\leq t},q_t,g) \\]

其中 \\(o_t\\) 表示环境观测，\\(s_t\\) 表示真实环境状态，\\(q_t\\) 表示机器人本体感知，\\(g\\) 表示任务目标。

**这一对数学关系，就是后面 World Model 和 VLA 两条技术路线的出发点。**

本小节简要引入 MDP、POMDP 即可，不需要深入强化学习算法。

### **02 世界模型与环境动力学**

**核心问题：智能体能否在模型内部预测行动的后果，而不必每次都在真实物理环境中试错？**

本小节从最经典的世界模型开始建立数学基础。

2018

**World Models**

VAE + 循环动力学 + Controller

2019

**PlaNet**

RSSM 与潜空间规划

2020

**Dreamer**

在想象轨迹中学习策略

2023

**DreamerV3**

面向多任务环境的通用世界模型学习

年份采用代表性论文首次公开或发表时间的常用口径。

建议以 DreamerV3 为核心案例详细拆解，而不是平均介绍每一篇论文。

世界模型的基本结构可以统一为：

\\[ z_t=E\_\phi(o\_{\leq t},a\_{\<t}) \\]

\\[ \hat z\_{t+1}\sim F\_\theta(z_t,a_t) \\]

\\[ \hat o\_{t+1}=D\_\psi(\hat z\_{t+1}) \\]

分别对应状态编码、动力学预测与观测重建。其中观测 Decode器是可选模块，并非所有世界模型都需要。

![RSSM 与动作条件潜空间预测的简化概念架构](images/world-rssm.png)

需要重点讲解 RSSM 中的确定性状态与随机潜变量：

\\[ h_t=f\_\theta(h\_{t-1},z\_{t-1},a\_{t-1}) \\]

\\[ z_t\sim q\_\phi(z_t\mid h_t,o_t) \\]

当未来真实观测不可用时，利用模型先验进行预测：

\\[ \hat z_t\sim p\_\theta(z_t\mid h_t) \\]

这里特别要区分两个应用方向。

**训练阶段**

世界模型

想象轨迹

策略与价值学习

代表：DreamerV3

**推理阶段**

候选动作序列

未来状态预测

评价与动作选择

代表：基于模型的 MPC

预测式规划可以抽象为：

\\[ A^\*=\arg\max_A\mathbb E \left[\sum\_{k=0}^{H-1}\gamma^k r(\hat z\_{t+k},a\_{t+k})\right] \\]

结合贯穿案例解释不同抓取动作可能产生的结果，例如成功抓取、杯子滑落或者动作受阻，并引出模型预测误差累积和长期规划的问题。

**本小节的重点是理解世界模型的数学内核，而不是介绍最新的大规模生成模型。**

### **03 空间智能与现代世界模型**

**核心问题：世界模型到底应该预测像素、抽象表征，还是具有持续结构的三维物理世界？**

这是整篇文章中世界模型部分最值得扩展的小节。

建议从三个方向展开。

**A. 生成式世界模型**

预测可还原为视觉观测的未来世界状态。

**B. 潜空间世界模型**

直接预测抽象世界表征，不要求生成完整像素。

**C. 空间智能与三维世界模型**

重点表示持久空间结构、几何关系及对象状态。

图 1.11-5：现代世界模型的三种代表性研究方向。三者可以相互组合，并非互斥类别。

![现代世界模型的三种代表性研究方向。三者可以相互组合，并非互斥类别。](images/world-representations.png)

#### **生成式世界模型**

[Project Genie do Google permite criar mundos 3D interativos com uso da IA](https://images.openai.com/static-rsc-4/ou5hTciBJjfJFqCJTv2Xc27WeQk3KEWQYruC5B1JpPPxFNcMByy_OhGGYBNWIt5yHNkgk6lICkR33L8EIdAnQppRy-7XWAwN7gcSlBrwu8wIY-xQVwmo0xTk7Nji4TTsSTzzYRGvjKBhQY_XOrqF3KILhbfkfvt34hpGBCTFrsA?purpose=inline)

[\*\*Topic 24: What is Cosmos World Foundation Model Platform?\*\*](https://images.openai.com/static-rsc-4/p9Pe1Ze_NwhhvtpIOiQoS4ifdOZrEiuK0XqDDm7np7-2O2q8FB65bnBcZcHPuolQd4RRm837NScdxIJ5uPOeZpMHwuutcuyMMgKDRuPxsJAYlO0Z_1TeqbL5ejq_VUTKPPLdNSYxUGI2BQrdSgg5FjKA4xRmqWt2105TXw9gK30?purpose=inline)

[Google DeepMind、操作可能で一貫性を保つ3Dワールドモデル「Genie 2」 - Impress Watch](https://images.openai.com/static-rsc-4/odzqYusEVQna30sPHMUV1jZEw-DLiurtbRtgRolBl3xbLGMGNJJi429e70XYUi4fftSl1WbVX8PqskOQWZjXRIPyIwF22DMVaAnb4mfMVHpwpB2qaPTLnfDvXu9YE6COvgN_kN2_aSYsFY_dZvf69FlD4zqyRWJ_GvW_K1wiGho?purpose=inline)

参考上面链接增加图

11

重点介绍 Genie 与 Cosmos 系列，关注：

- Video Tokenizer 与时空 Latent。
- 自回归、Diffusion 与 Flow Matching 世界预测。
- Action-conditioned Generation。
- 交互式世界生成。
- 长时间状态保持与物理一致性。

传统视频生成可以抽象为：

\\[ p\_\theta(o\_{\mathrm{future}}\mid o\_{\mathrm{past}},g) \\]

动作条件世界预测则可以抽象为：

\\[ p\_\theta(o\_{\mathrm{future}}\mid o\_{\mathrm{past}},A) \\]

关键区别在于，后者需要建模动作与未来环境变化之间的关系，而不只是生成视觉上合理的内容。

NVIDIA 在 2026 年发布的 Cosmos 3 已经将世界生成、视觉推理与动作模拟纳入更统一的模型体系。这部分应该作为生成式世界模型向物理 AI 扩展的案例。

[image](https://www.google.com/s2/favicons?domain=https://nvidianews.nvidia.com\&sz=32)

NVIDIA Newsroom

#### **潜空间世界模型**

[Meta unveils AI that thinks and sees the world like humans - India Today](https://images.openai.com/static-rsc-4/jJqFfsQYSN500XaqSBwwQylkcE9eNrA-sCm6x6qp_IEJsd2TgsVEc3QjkHTsvhCOD7ALBWxPTq61CrYLE17qqI4iD8k1lRjZxuAS_ypODP28mkoEFVOPnzH0CMnB9OUsIFrfpV3367Rf7N0QAxMjs8X1JoWawyvTw1e4-SuNhiU?purpose=inline)

[indiatoday.in](https://www.indiatoday.in/technology/news/story/meta-unveils-ai-that-thinks-and-sees-the-world-like-humans-2739620-2025-06-12?utm_source=chatgpt.com)

参考上面链接增加图，承接 1.10 的 JEPA，不重复介绍自监督学习的基本原理，而是重点讲解：

- 如何从视频学习抽象世界状态。
- 如何引入机器人动作作为预测条件。
- 如何根据目标状态进行潜空间规划。
- 为什么不生成像素也可以支持机器人控制。

\\[ \hat z\_{t+1:t+H} =F\_\theta(z\_{\leq t},A\_{t:t+H-1}) \\]

\\[ A^\*=\arg\min_A d(\hat z\_{t+H},z\_{\mathrm{goal}}) \\]

Meta 的 V-JEPA 2 是这一方向的重要代表，将视频表征学习、动作条件预测与机器人规划连接起来。

[image](https://www.google.com/s2/favicons?domain=https://ai.meta.com\&sz=32)

ai.meta.com

#### **空间智能与三维世界模型**

[Marble by World Labs: AI That Builds 3D Worlds from Anything](https://images.openai.com/static-rsc-4/u4wajzJ14ULKQcZDIYSqvOmXhl7pr08nu4FEFOTLNqJqqNW0xiPuDmlJ6n7N8hCMXMgcFN_Cn5_4qL0fMilclRgRfU64_ICvfAuQSF_vVb_8-JEjr8DuZ7j0e11PfpqM-uvOIKE5yrz9br9eMU_dT75GnbpUrEtN_3IZkSXLrJc?purpose=inline)

[Fei-Fei Li's Marble World Model: How Does It Truly Understand and Predict Reality? - Abaka AI](https://images.openai.com/static-rsc-4/cmLMIJTOupW-9WyMlEDRsujv3isBc6kE0evpDfm18l3-t9lTImAxHWzw34d0PwP7yLnhbN-lZphEdxjfKSK_mquYfgA-q6L0flxjzwBcoyCIW6moCq5qJdf1RcBeso0V06Hz6glT3dWrO38lXOQCZefkbRfpzqwfWq5KYzGBtEc?purpose=inline)

[Marble Turns An Image Into A WebXR Volumetric Scene In Minutes](https://images.openai.com/static-rsc-4/DMDBaDcL6DeankEVZlGjgpVqiMuqv_4v9P4uoY64QHH3E1SZ1oDiBirC0oSVU9mleumwtM2fDd4HfQ0E-IJeFvpFR55ydg5rAhOxs6kKb4AJwh1voJzLR6269AD1Pra5lLW7_5ooLt3SE1EwPUzR4c7rkkI6WVB7hsCQ8ROIugI?purpose=inline)

根据上面链接增加链接，重点介绍李飞飞与 World Labs 的空间智能路线，包括：

- 三维世界结构。
- 多视角一致性。
- 对象关系与空间推理。
- 持久世界状态与空间记忆。
- 场景生成、渲染与交互。

这里需要注意，具有稳定三维空间结构的世界模型，不一定具有准确的物理动力学预测能力；能够生成新的观察视角，也不等于能够模拟机器人操作造成的物理变化。

最终建立统一对比：

| 技术维度   | 生成式世界模型      | 潜空间世界模型        | 空间世界模型   |
| ------ | ------------ | -------------- | -------- |
| 主要研究对象 | 视觉世界演化       | 抽象状态演化         | 空间结构及对象  |
| 典型输出   | 视频、视觉 latent | 预测特征           | 几何、场景、观测 |
| 主要优势   | 丰富视觉表达       | 有望降低预测成本       | 空间一致性    |
| 核心挑战   | 物理可靠性        | 表征充分性          | 动态交互建模   |
| 代表模型   | Genie、Cosmos | Dreamer、V-JEPA | Marble 等 |

本小节最后自然讨论各路线的融合方向，而不是判断哪一种架构一定会胜出。

### **04 视觉语言动作模型（VLA）**

**核心问题：如何将多模态大模型的语义理解能力，转换为连续、精确、可执行的机器人动作？**

建议将 VLA 作为本节最重要的技术内容之一，与世界模型形成两条并行的技术主线。

[RT-2: Vision-Language-Action Models](https://images.openai.com/static-rsc-4/I8GFnJd9AZ4QrlGiO3CAmC5ayCLXwCEYQfJtYV0mcofcC7NSKErTsSPDY9KMVMC4SN1HeW6usgGKkYMiEb5DZMFxvAJ86nCFoZpsIo2CFh4M2z5rIy5xvzN_AlqC18bQA-1YMgp3hkWKvQ52icQOPqgPSJjmmTBkTy52eboGGaw?purpose=inline)

[Incredible generalist robots do your laundry and dishes](https://images.openai.com/static-rsc-4/LSnL8CiJY_sst626uuXoS-SXMGl7VImhTjsNhcQBz643wpHI_OsI6c4INBJAxSjM0pBrHgILBFo_HI_PkVWR5nuG-xITrEQLpqE5UjGUo75maiHlAeWc8WD4VzTn7dGAe6AjoDE8khxQYylgSt6TvwjBgWrH3jjYW9qjyY9wDBY?purpose=inline)

[NVIDIAが人型ロボット用オープン基盤モデル「Isaac GR00T N1」を発表、多様な環境で動作する汎用ロボットの開発に役立つ - GIGAZINE](https://images.openai.com/static-rsc-4/5BVzzYR1EGV3DLsRAt5_x7Sd5V5dTZ_Af7OX10tDigOQuA93RaScjIR9E-ZVqiVBc_-wM2UfZSlYMB8V3heI9clEYpsET5n8O0duIBCoXGygOwu_v2wzjAifFDqWRk-rmTIUzOSN8ayng6EWSGyudEHDB-BK39ntmjSxmmNOpzg?purpose=inline)

根据上面链接增加示例图

#### **首先讲清楚动作的表示**

对于 LLM ，其输出是离散 Token；但是对于机器人，模型最终输出的是物理控制指令。

例如贯穿全文的机械臂抓取任务，可以使用七维动作向量：

\\[ a_t=[\Delta x,\Delta y,\Delta z, \Delta r_x,\Delta r_y,\Delta r_z,u_g] \\]

前三维表示末端执行器的平移，接下来三维表示旋转，最后一维表示夹爪控制。

需要介绍不同动作空间之间的区别：

- Joint Space：关节空间。
- Cartesian Space：笛卡尔空间。
- End-effector Pose：末端执行器位姿。
- Action Token：离散动作表示。
- Action Chunk：连续时间上的动作序列。

具体机器人采用哪种控制接口，需要根据其硬件与控制系统确定。

#### **VLA 的四种动作生成方式**

图 1.11-6：四种具有代表性的 VLA 动作生成机制。示意图省略各模型具体网络结构。

![四种具有代表性的 VLA 动作生成机制。示意图省略各模型具体网络结构。](images/world-action-heads.png)

这里需要修正原来大纲中的一个分类问题：**Action Chunking 不是独立的生成算法，而是动作序列的时间组织方式。**

因此，建议采用两个相对独立的分类维度。

| 分类维度   | 技术路线                                            |
| ------ | ----------------------------------------------- |
| 动作生成机制 | 离散自回归、连续回归、Diffusion、Flow Matching              |
| 时间组织机制 | Single-step、Action Chunking、Hierarchical Action |

自回归模型可以生成动作块，Diffusion Policy 和 Flow Matching 同样可以生成动作块。

#### **VLA 的代表性技术演进**

2022

**RT-1**

将 Transformer 用于大规模机器人策略学习

2023

**RT-2**

视觉语言知识迁移与动作 Token 化

2023

**ACT / Diffusion Policy**

动作分块与连续动作分布建模

2024

**OpenVLA / π₀**

开放式 VLA 与 Flow Matching Action Expert

2025

**FAST / π₀.₅ / GR00T N1**

动作编码效率、开放环境泛化与跨本体学习

2025—2026

**π\*₀.₆ / π₀.₇ / GR00T N1.7**

经验学习、技能组合、长期记忆与物理推理

这张演进图是代表性研究节点，而不是严格的模型继承关系。

其中，RT-2、ACT、Diffusion Policy、π₀ 应当作为核心架构进行讲解。FAST、π₀.₅、π\*₀.₆、π₀.₇、Gemini Robotics 和 GR00T 则用于说明不同技术方向的演进。

Physical Intelligence 在 2026 年进一步探索了多尺度具身记忆、高效在线强化学习及技能泛化。这些内容应该自然融入 VLA 的架构发展，而不是放入单独的未来趋势章节。

[image](https://www.google.com/s2/favicons?domain=https://www.pi.website\&sz=32)

Blog

#### **重点拆解 π₀ 与 Action Expert**

图 1.11-7：π₀ 类 VLA 的简化概念架构。具体层结构、注意力掩码与缓存实现需依据原始论文绘制。

![π₀ 类 VLA 的简化概念架构。具体层结构、注意力掩码与缓存实现需依据原始论文绘制。](images/world-expert.png)

这一部分重点解释：

1. Vision Encoder 如何编码不同视角的机器人观测。
2. VLM Backbone 如何形成视觉语言条件。
3. Action Expert 如何利用条件信息生成连续动作。
4. Flow Matching 如何将随机噪声转换为动作序列。
5. 为什么视觉语言前缀可以在多次动作采样计算中复用。

沿用 1.8 的 Flow Matching 数学框架：

\\[ A\_\tau=(1-\tau)\epsilon+\tau A \\]

\\[ v\_\theta(A\_\tau,\tau,c_t) \approx A-\epsilon \\]

推理时，通过数值积分生成连续动作：

\\[ \frac{dA\_\tau}{d\tau} =v\_\theta(A\_\tau,\tau,c_t) \\]

区别在于这里生成的不再是图像 Latent，而是未来一段时间的机器人动作矩阵。

这部分是全书前面扩散模型、多模态模型、Attention 与 KV Cache 等知识的重要应用案例。

### **05 世界动作模型（World-Action Model）**

**核心问题：能否让模型同时学习应该如何行动，以及行动后世界会发生什么变化？**

这一部分应该成为本节另一项重点内容。

尤其是我重新核查了 NVIDIA 在 2026 年 11 月的进展，发现一个值得补充到 PLAN 中的重要变化：**GR00T 2 已经明确采用 World-Action Model 的技术路线。**

因此，不能再仅仅将 GR00T 系列作为传统 VLA 介绍。

#### **首先建立三类模型的统一数学认知**

图 1.11-8：VLA、World Model 与 WAM 的建模目标对比。

![VLA、World Model 与 WAM 的建模目标对比。](images/world-objectives.png)

VLA 主要建模动作分布：

\\[ p\_\theta(A_t\mid o\_{\leq t},q_t,g) \\]

世界模型主要建模动作条件下的未来状态：

\\[ p\_\theta(Z\_{t+1:t+H}\mid z_t,A_t) \\]

WAM 则可以抽象为联合建模：

\\[ p\_\theta(A_t,Z\_{t+1:t+H} \mid o\_{\leq t},q_t,g) \\]

这些公式属于统一教学抽象，不意味着每一种 WAM 都必须采用相同的概率分解方式、网络结构和训练目标。

#### **世界预测与动作生成的三种融合方式**

**A. 先预测世界，再反推动作**

先生成期望达到的未来状态，再通过逆向动力学生成对应动作。

**B. 先生成动作，再预测和筛选**

世界模型参与候选动作的评价与预测式规划，不一定属于狭义的 WAM。

**C. 世界与动作联合生成**

通过共享Backbone或耦合预测模块，学习未来状态与动作之间的联合关系。

图 1.11-9：从世界模型与策略模型协同，到世界动作联合建模的三类机制。

![从世界模型与策略模型协同，到世界动作联合建模的三类机制。](images/world-fusion.png)

这三个机制应该成为 WAM 部分的核心知识，而不是仅仅介绍某一个新模型。

#### **重点关注 NVIDIA 的技术路线**

[NVIDIA Cosmos 3: 물리 추론과 월드 생성, 행동 생성을 하나로 통합한 피지컬 AI 오픈 모델 - 읽을거리&정보공유 - PyTorchKR](https://images.openai.com/static-rsc-4/aT3TdDZQFr2WTeQ3OZRXAHYJbDWCtf2oYYS8g8T_6ptLe7xJXFOuJMFt9B5ki2_s5SNXuafgRqRtGCaQPUKIo3_zEn1xp2b8PU-vCBNYcE04e1BZsivjN2Hqd8j8GWeevBTtq7L1XvM4gPGmsWcVZW-UDmITNwLAzbZNRVEGsvc?purpose=inline)

[GR00T N1.5](https://images.openai.com/static-rsc-4/Fd72XS9YYstdmoDpmYo3th3yYFmD80whxLsEmDWqi-0bUzdO3O03jBV8tFIyy8PJc8iKpkshYEX31YLesXLCEw5OUweoce5o0TiLvszWdB_0KCy3kmi4KPkohJWgGn-YhGi48g_V_BC3EhyYyOHUIiLJWXh-pydAQ_ubtdihNec?purpose=inline)

[英伟达物理AI基础模型Cosmos3让数据和模型全免费 - 知乎](https://images.openai.com/static-rsc-4/47wEoo9fSpKuTFZKSNPLFx1CxHXvfkdR325I8beY5WO_JJ1MEhlWwhKgHAu6sk64U35iZBBFdonmppTLBB9zreKVEVLc1BHTDaSobFZig7Bdv9_lqqJTHNG5Jvwq0nz1d15JxKLHSHoFyBQLc36jVf-TNrJcahd3r3gqKL8utcY?purpose=inline)

根据上面链接提供图例，或者视频

NVIDIA 是目前非常适合作为综合技术案例的厂商，因为其布局并不局限于单一的机器人策略模型。

| 模型或平台           | 技术定位              | 建议融入位置      |
| --------------- | ----------------- | ----------- |
| Cosmos Predict  | 世界动态与视觉预测         | 生成式世界模型     |
| Cosmos Transfer | 条件视觉转换及合成数据       | 数据与仿真       |
| Cosmos Reason   | 物理与视觉语言推理         | 多模态认知       |
| Cosmos 3        | 世界生成、推理与动作模拟的统一探索 | 现代世界模型      |
| GR00T N1/N1.7   | VLA 机器人基础模型       | VLA         |
| DreamZero       | 视频与动作联合预测         | WAM         |
| Cosmos Policy   | 世界模型向机器人策略适配      | WAM         |
| GR00T 2 / Lightning | 世界动作模型及推理效率优化     | WAM         |
| Isaac Lab       | 仿真、训练与策略评估基础设施    | Sim-to-Real |

其中值得重点补充的是两个最新进展：

- **Cosmos 3**：2026 年发布，进一步探索物理世界生成、视觉推理与动作模拟的统一。
- **GR00T 2**：2026 年 11 月 9 日在 CoRL 期间公布，明确以 WAM 为技术定位。其 Lightning 版本通过缩小联合视频动作 Transformer、提高视频编码压缩程度等方式，降低世界动作建模的计算成本。

  [image](https://www.google.com/s2/favicons?domain=https://nvidianews.nvidia.com\&sz=32)

  NVIDIA Newsroom+2

图 1.11-10：NVIDIA 具身智能相关模型与基础设施的概念性关系图，不代表所有模型共享同一Backbone或必须遵循图中的训练顺序。

![NVIDIA 具身智能相关模型与基础设施的概念性关系图，不代表所有模型共享同一Backbone或必须遵循图中的训练顺序。](images/world-nvidia.png)

这部分内容能够很好地说明你之前提到的判断：NVIDIA 正在探索多个不同层次的技术问题，而不是只有一种具身智能模型。

不过，需要把两个结论区分开来：

- GR00T 2 的出现，说明 NVIDIA 已经在旗舰机器人模型中积极采用 WAM。
- 但这并不能证明整个产业已经确定 WAM 是替代 VLA 的最终技术路线。

#### **建议重点介绍的 WAM 架构**

| 代表研究          | 技术贡献             | 写作优先级   |
| ------------- | ---------------- | ------- |
| V-JEPA 2-AC   | 动作条件潜空间预测与规划     | P0，作为过渡 |
| WorldVLA      | 世界预测与动作学习融合      | P1      |
| DreamZero     | 视频与连续动作联合生成      | P0      |
| Cosmos Policy | 世界模型向策略模型迁移      | P0      |
| GR00T 2       | 更大规模的世界动作基础模型    | P0      |
| LingBot-VA    | 视频与动作联合建模的另一代表路线 | P1      |
| JEPA-WAM      | 潜空间世界动作建模        | P1      |

建议重点拆解 DreamZero 和 GR00T 2，并与第四节的 π₀ 形成对照。

DreamZero 已经展示了将预训练视频扩散模型转换为联合预测视频和动作的机器人策略。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

[NVIDIA's DreamZero Robotics Model Explained: How the World-Action Model Topped Two Benchmarks - Houdao AI](https://images.openai.com/static-rsc-4/5yeJmR_aIuZ-rPfnHvRcFkO7b7UtP-9s0Az9wygQvyuY5crvCn5tnpLSlCkmRoWST-_aV5BeAhYcjb367p5QwP61uvl4_bValvAwosrytQA0fIGTvbC-Xw1Yq6-Hv0X6k5TGugcceSCnqwELc3hrOXsAQI23oF_BYr5xbfXGg5M?purpose=inline)

[houdao.com](https://www.houdao.com/d/4272-NVIDIA-s-DreamZero-Robotics-Model-Explained-How-the-WorldAction-Model-Topped-Two-Benchmarks?utm_source=chatgpt.com)

通过上述案例，建立两种不同的预训练基础模型路线，以及两者的融合方向。

图 1.11-11：不同预训练基础上的机器人模型路线及可能的融合方向，虚线表示研究探索而非确定结果。

![不同预训练基础上的机器人模型路线及可能的融合方向，虚线表示研究探索而非确定结果。](images/world-pretraining.png)

这一节最后应该讨论四个尚未解决的技术问题：

1. 世界预测是否真正能够改善动作泛化，还是只提供额外的训练监督？
2. 世界模型是否必须在机器人在线推理时运行？
3. 世界动作联合预测是否能够保证动作和未来状态之间的物理一致性？
4. 视频与动作联合生成带来的额外计算成本，能否满足实时控制需求？

这些问题比简单预测 WAM 未来会不会替代 VLA 更有教材价值。

### **06 具身智能的学习与闭环执行**

**核心问题：如何让一个能够理解世界、预测未来、生成动作的大模型，真正稳定地运行在物理世界中？**

这一节应该将前面所有的算法架构统一到一个真实的具身智能系统中。

建议从数据、学习范式、实时动作生成和多时间尺度计算四个方面展开。

#### **具身智能的数据体系**

[GR-Dexter Technical Report](https://images.openai.com/static-rsc-4/gFWmYvEj3W2tfpgHpl069e_LC9Bn8OyPbTvTFaACxnm9UQFvSXJMcKp79wwcMSQ5yAumxK19mcQaptDwl3BX1W2OlR-m__mFPdrkXbWoSGzojMSTE78iX1lVfem9x6_8YrBQBPao-6_OUuzzp2WBVcsNogNJAQYWRCzuiTywOo4?purpose=inline)

[How Isaac Lab Accelerates Reinforcement Learning — Getting Started With Isaac Lab](https://images.openai.com/static-rsc-4/j6tK4tr8jTQl94WKXoZGdCFo15PR7_OB2SdH_PN0XxGzgZYytu1hNpWabwWOTxNKfcdbxKMJG8LmXooP44LRfX6Tlf6BhfVN3kUPyiJTS7tsos_JsXWcQmfaUxSL4uPJbhvY-NF7YvL0kSYZEjO3MmCEbgxo7fjYYLfWDrOU6oI?purpose=inline)

[EgoDex: 从大规模第一人称视频中学习灵巧操纵 | alphaXiv](https://images.openai.com/static-rsc-4/lWkyeVIVv9nHFoNv7R47zrDJ7rvUekR1HG_dGZbEzDChrJhKavgYmGIDECNiPQkWPDoevPwlMvlUIDuOciLDwwrFHyEe-RBMJSBeVx7y4ZArJYLnEWuxDEE5_2I5ZIK-8K5ZTPRnCZADGGUttwgT0jSU0unHg-HPFWs4Xu-3nEA?purpose=inline)

根据上面链接，提供图例或者视频

与传统 LLM 相比，具身智能面临一个更大的问题：互联网存在大量文本和视频，但缺少与物理世界严格对齐的机器人动作数据。

| 数据来源     | 学习目标      | 核心局限      |
| -------- | --------- | --------- |
| 互联网图文    | 语义理解、任务知识 | 缺少动作监督    |
| 互联网视频    | 时序变化、物理先验 | 缺少精确控制量   |
| 人类第一视角视频 | 操作过程、技能先验 | 人与机器人本体不同 |
| 机器人遥操作   | 视觉与动作对齐   | 采集成本较高    |
| 仿真数据     | 大规模交互与探索  | 现实域差距     |
| 世界模型生成数据 | 场景与轨迹扩展   | 物理可靠性     |
| 真实机器人交互  | 策略改进、经验学习 | 安全性与采集效率  |

图 1.11-12：多源数据、具身基础模型学习与真实环境反馈。属于概念性流程，并非所有模型必须采用相同训练阶段。

![多源数据、具身基础模型学习与真实环境反馈。属于概念性流程，并非所有模型必须采用相同训练阶段。](images/world-data.png)

建议重点补充：

- Open X-Embodiment、DROID 等机器人数据集。
- Behavior Cloning 与模仿学习。
- Cross-Embodiment Learning。
- 人类视频向机器人技能迁移。
- Domain Randomization 与 Sim-to-Real。
- 自主经验学习、人工纠正与强化学习。

将 Sim-to-Real 纳入数据与学习范式，说明现实部署前的数据与训练约束。

因为对于大规模具身基础模型，当前的问题已经不仅仅是如何将模拟器中的策略迁移到真实世界，还包括如何利用互联网视频、人类经验、跨机器人数据和真实交互进行统一学习。

#### **Action Chunking 与实时控制**

这里需要重点建立四个概念。

| 概念                 | 含义             |
| ------------------ | -------------- |
| Control Frequency  | 机器人动作指令更新频率    |
| Policy Frequency   | 大模型策略重新计算频率    |
| Prediction Horizon | 一次预测的动作长度      |
| Execution Horizon  | 重新规划前实际执行的动作长度 |

假设模型一次生成 50 个动作，但机器人只执行前 10 个动作，随后根据新的环境观测重新生成动作序列。

这就是 Prediction Horizon 与 Execution Horizon 的区别。

图 1.11-13：同步与异步动作分块执行时序。

[红杯闭环实验，同步等待与异步交接共用控制时间轴](labs/world-lab.html)

Physical Intelligence 提出的 Real-Time Action Chunking（RTC）进一步通过动作序列补全等机制，使生成下一动作块的过程能够与当前动作执行重叠，并关注相邻动作块之间的连续性。

[image](https://www.google.com/s2/favicons?domain=https://www.pi.website\&sz=32)

Physical Intelligence

这里正好能够引出大模型系统的几个核心问题：

- 模型推理频率与机器人控制频率解耦。
- 动作缓冲区及异步调度。
- 环境观测的时效性。
- 推理时延波动与控制截止时间。
- 动作序列连续性及失败恢复。
- 独立安全控制器与紧急停止机制。

#### **多时间尺度具身智能架构**

图 1.11-14：具身智能多时间尺度计算架构，一种可能的分层设计，而非所有具身模型的固定结构。

![具身智能多时间尺度计算架构，一种可能的分层设计，而非所有具身模型的固定结构。](images/world-timescales.png)

这一架构能够自然承接后面的大模型推理引擎、异构计算、端边云协同等内容。

第一章重点解释为什么会产生不同时间尺度的计算需求，而具体的硬件选型、Runtime、算子优化和任务调度机制，则留到后续系统章节展开。

## **四、统一数学框架与贯穿案例**

这一部分建议继续沿用《大模型系统》前面章节的写作原则：**统一数学符号、统一参考模型、统一计算案例。**

### **1. 统一数学符号**

| 数学符号      | 定义        |
| --------- | --------- |
| \\(o_t\\) | 当前传感器观测   |
| \\(s_t\\) | 真实世界状态    |
| \\(z_t\\) | 潜空间世界状态   |
| \\(q_t\\) | 机器人本体感知状态 |
| \\(a_t\\) | 单步动作      |
| \\(A_t\\) | 动作序列      |
| \\(g\\)   | 任务目标或语言指令 |
| \\(r_t\\) | 奖励或环境反馈   |
| \\(H_a\\) | 动作预测长度    |
| \\(H_w\\) | 世界预测长度    |
| \\(K\\)   | 实际执行动作长度  |
| \\(M\\)   | 候选动作轨迹数量  |

整节所有架构都应该围绕以下数学关系展开，而不是每介绍一个模型就重新建立一套符号。

状态编码 · State Representation

\\[ z_t=E\_\phi(o\_{\leq t},a\_{\<t}) \\]

正向动力学 · Forward Dynamics

\\[ p\_\theta(z\_{t+1}\mid z_t,a_t) \\]

逆向动力学 · Inverse Dynamics

\\[ p\_\theta(a_t\mid z_t,z\_{t+1}) \\]

动作策略 · VLA Policy

\\[ p\_\theta(A_t\mid o\_{\leq t},q_t,g) \\]

世界动作联合建模 · WAM

\\[ p\_\theta(A_t,Z\_{\mathrm{future}}\mid o\_{\leq t},q_t,g) \\]

### **2. 贯穿全文的机器人任务**

图 1.11-15：贯穿全文的机械臂抓取任务。

![贯穿全文的机械臂抓取任务。](images/world-cup.png)

| 正文小节 | 贯穿案例的推进             |
| ---- | ------------------- |
| 第一节  | 理解指令，建立观测、状态和动作     |
| 第二节  | 预测不同抓取动作的后果         |
| 第三节  | 比较视频、Latent 和三维空间表示 |
| 第四节  | 生成机械臂连续动作序列         |
| 第五节  | 联合预测动作与未来场景         |
| 第六节  | 动作执行、环境变化、重新规划      |

建议在执行过程中增加一个简单的环境变化，例如杯子位置被移动或者出现遮挡，以说明为什么需要闭环反馈，而不能只执行最初生成的动作序列。

### **3. LLMSys-Embodied 教学参考模型**

全书采用 LLMSys-50B Dense 与 LLMSys-500B-A40 MoE 作为贯穿模型，但在具身智能中，直接使用这样的模型进行高频低层动作生成并不合理。

建议引入一个辅助参考模型。

| 模块                   | LLMSys-Embodied |
| -------------------- | --------------- |
| 摄像头数量                | 3 路             |
| 图像分辨率                | 224 × 224       |
| VLM Backbone         | 3B              |
| Action Expert        | 300M            |
| 动作维度                 | 7               |
| Action Chunk         | 50 步            |
| Execution Horizon    | 10 步            |
| 动作更新频率               | 50 Hz           |
| Flow Matching 函数求值次数 | 10              |
| 世界模型                 | 可选视频或潜空间模块      |

这是一套教学假设配置，不是真实发布模型，也不是硬件实测配置。

LLMSys-50B 和 LLMSys-500B-A40 不作为高层语义推理、复杂任务规划的参考模型，不强制用于低层机器人控制。

## **五、统一计算与系统性能分析**

这一节需要体现《大模型系统》区别于一般算法教材的特色。

不仅解释模型的结构，还需要让读者理解不同模型架构为什么会产生不同的计算负载。

### **1. 动作表示与输出数据量**

假设一次生成 50 步七维动作：

\\[ A_t\in\mathbb R^{50\times7} \\]

动作数值数量：

\\[ 50\times7=350 \\]

| 数据格式 | 单次动作块输出大小   |
| ---- | ----------- |
| FP32 | 1,400 Bytes |
| FP16 | 700 Bytes   |

由此可以发现，机器人策略的最终动作输出数据量非常小，主要计算负担集中在模型权重、视觉编码、条件表征、动作采样以及世界状态预测上。

### **2. VLA 推理计算分解**

对于支持视觉语言前缀复用的 Flow Matching VLA，可以建立简化的串行时延模型：

\\[ T\_{\mathrm{policy}}= T\_{\mathrm{vision}}+ T\_{\mathrm{VLM}}+ N\_{\mathrm{eval}}T\_{\mathrm{expert}}+ T\_{\mathrm{IO}} \\]

LLMSys-Embodied 教学参考时延

# **160 ms**

25 ms

45 ms

80 ms

视觉编码

25 ms

VLM Backbone计算

45 ms

Action Expert（8 ms × 10）

80 ms

通信与调度

10 ms

以上全部为教学假设，不能作为实际模型或硬件性能指标。

### **3. 动作生成与实时控制交互仿真**

## **VLA 实时动作控制模拟器**

调整动作块长度、控制频率和采样计算，观察策略计算与机器人控制之间的关系。

动作更新频率

20 Hz50 Hz100 Hz

预测动作长度 H

50 步

实际执行长度 K

10 步

Flow Matching 函数求值次数

10 次

单次 Action Expert 计算

8 ms

模型推理时延

# **160 ms**

动作更新周期

# **20 ms**

预测动作覆盖时间

# **1.00 s**

策略计算时间预算

# **200 ms**

&#x20;理想异步调度下满足基本动作供给预算。

视觉、VLM、通信与调度合计固定为 80 ms。该仿真不包含最坏时延、观测过期、动作衔接及安全控制等额外约束。恢复默认配置

在默认参数下，机器人每 20 ms 更新一次动作，而模型一次推理需要 160 ms。

如果每次实际执行 10 个动作，异步生成下一动作块的时间预算就是 200 ms，因此仍有 40 ms 的余量。

这说明机器人动作更新频率与大模型推理频率并不需要完全相同。

### **4. 世界模型与 WAM 的计算特征**

对于需要显式候选轨迹搜索的世界模型，可以建立简化计算关系：

\\[ C\_{\mathrm{planning}} \approx M\times H_w\times C\_{\mathrm{step}} \\]

其中 \\(M\\) 为候选轨迹数量，\\(H_w\\) 为世界预测长度。

### **候选轨迹数量与预测计算量**

假设每条轨迹预测 16 个状态转移。

1 条轨迹

16 次

4 条轨迹

64 次

8 条轨迹

128 次

16 条轨迹

256 次

32 条轨迹

512 次

此处统计的是状态转移计算次数，而非实际串行推理时延。批处理和并行预测可能改变执行时间。

最终建议形成一个不同具身智能模型计算特征的统一对比。

| 技术架构      | 核心计算负载                      | 主要系统约束    |
| --------- | --------------------------- | --------- |
| 自回归 VLA   | Prefill、Action Token Decode | 串行生成时延    |
| 连续回归 VLA  | VLM Backbone、动作头                  | 表达能力与精度   |
| Flow VLA  | VLM 前缀、多次 Action Expert     | 采样次数、访存   |
| 潜空间世界模型   | 状态转移、Latent Rollout         | 预测跨度、误差累积 |
| 视频世界模型    | 视频 Token、时空 Attention、生成迭代  | 计算量、显存、时延 |
| 显式规划系统    | 多候选轨迹搜索                     | 搜索规模、实时性  |
| 联合生成式 WAM | 视频与动作联合计算                   | 联合生成成本、缓存 |

这些分析应分散融入对应的模型架构介绍，而不是全部堆积在正文最后。

## REFERENCE 资料与阅读定位

- **技术资料** [A Functional Taxonomy of World Models](<https://drfeifei.substack.com/p/a-functional-taxonomy-of-world-models?utm_source=chatgpt.com>) — 原文对应：空间智能；P0。

- **技术资料** [indiatoday.in](<https://www.indiatoday.in/technology/news/story/meta-unveils-ai-that-thinks-and-sees-the-world-like-humans-2739620-2025-06-12?utm_source=chatgpt.com>) — 对应原文「潜空间世界模型」中的相关机制或论述。

- **技术资料** [houdao.com](<https://www.houdao.com/d/4272-NVIDIA-s-DreamZero-Robotics-Model-Explained-How-the-WorldAction-Model-Topped-Two-Benchmarks?utm_source=chatgpt.com>) — 对应原文「建议重点介绍的 WAM 架构」中的相关机制或论述。

- **原始论文** [World Models](<https://arxiv.org/abs/1803.10122?utm_source=chatgpt.com>) — 原文对应：世界模型定义；P0。

- **原始论文** [A Path Towards Autonomous Machine Intelligence](<https://openreview.net/forum?id=BZ5a1r-kVsf&utm_source=chatgpt.com>) — 原文对应：世界模型定义；P0。

- **原始论文** [PlaNet](<https://arxiv.org/abs/1811.04551?utm_source=chatgpt.com>) — 原文对应：潜空间动力学；P1。

- **原始论文** [DreamerV3](<https://arxiv.org/abs/2301.04104?utm_source=chatgpt.com>) — 原文对应：经典世界模型；P0。

- **原始论文** [Genie](<https://arxiv.org/abs/2402.15391?utm_source=chatgpt.com>) — 原文对应：交互式世界模型；P0。

- **开源项目** [NVIDIA Cosmos](<https://github.com/NVIDIA/Cosmos?utm_source=chatgpt.com>) — 原文对应：物理世界模型；P0。

- **技术资料** [V-JEPA 2](<https://ai.meta.com/vjepa/?utm_source=chatgpt.com>) — 原文对应：潜空间预测；P0。

- **技术资料** [World Labs](<https://www.worldlabs.ai/?utm_source=chatgpt.com>) — 原文对应：三维世界模型；P0。

- **原始论文** [RT-1](<https://arxiv.org/abs/2212.06817?utm_source=chatgpt.com>) — 原文对应：机器人 Transformer；P1。

- **原始论文** [RT-2](<https://arxiv.org/abs/2307.15818?utm_source=chatgpt.com>) — 原文对应：视觉语言动作模型；P0。

- **原始论文** [OpenVLA](<https://arxiv.org/abs/2406.09246?utm_source=chatgpt.com>) — 原文对应：开源 VLA；P0。

- **原始论文** [ACT](<https://arxiv.org/abs/2304.13705?utm_source=chatgpt.com>) — 原文对应：动作分块；P0。

- **原始论文** [Diffusion Policy](<https://arxiv.org/abs/2303.04137?utm_source=chatgpt.com>) — 原文对应：连续动作扩散；P0。

- **原始论文** [Black 等，π₀: A Vision-Language-Action Flow Model for General Robot Control（2024）](<https://arxiv.org/html/2410.24164>) — 图 1、附录 A-D Inference，并回看动作专家和训练目标。查架构与训练目标，跟踪视觉语言Backbone、动作专家、连续动作块和条件流匹配。

- **原始论文** [FAST](<https://arxiv.org/abs/2501.09747?utm_source=chatgpt.com>) — 原文对应：动作编码；P1。

- **技术资料** [Physical Intelligence π 系列](<https://www.pi.website/blog?utm_source=chatgpt.com>) — 原文对应：具身基础模型；P0。

- **官方技术资料** [NVIDIA Isaac GR00T](<https://developer.nvidia.com/isaac/gr00t?utm_source=chatgpt.com>) — 原文对应：具身基础模型；P0。

- **技术资料** [DreamZero](<https://dreamzero0.github.io/?utm_source=chatgpt.com>) — 原文对应：世界动作联合预测；P0。

- **官方技术资料** [GR00T 2](<https://research.nvidia.com/labs/gear/gr00t-2/?utm_source=chatgpt.com>) — 原文对应：世界动作模型；P0。

- **官方技术资料** [NVIDIA: The Rise of World-Action Models](<https://developer.nvidia.com/blog/?p=117282&utm_source=chatgpt.com>) — 原文对应：WAM 技术演进；P0。

- **技术资料** [Real-Time Action Chunking](<https://www.pi.website/research/real_time_chunking?utm_source=chatgpt.com>) — 原文对应：实时控制；P0。

- **原始论文** [Domain Randomization](<https://arxiv.org/abs/1703.06907?utm_source=chatgpt.com>) — 原文对应：真实环境适应；P1。

- **开源项目** [OpenPI](<https://github.com/Physical-Intelligence/openpi?utm_source=chatgpt.com>) — 原文对应：工程实现；P1。

- **开源项目** [LeRobot](<https://github.com/huggingface/lerobot?utm_source=chatgpt.com>) — 原文对应：工程实现；P1。

- **技术资料** [Isaac Lab](<https://isaac-sim.github.io/IsaacLab/main/?utm_source=chatgpt.com>) — 原文对应：仿真训练；P2。

- **技术资料** [TRANSIC](<https://transic-robot.github.io/?utm_source=chatgpt.com>) — 原文对应：真实环境校正；P2。

- **原始论文** [Hafner 等，Learning Latent Dynamics for Planning from Pixels（ICML 2019）](<https://proceedings.mlr.press/v97/hafner19a/hafner19a.pdf#page=3>) — §3–4，RSSM 图及潜空间规划。读 RSSM 与潜空间规划，核对确定性状态、随机状态和动作条件滚动预测的依赖。

- **原始论文** [Black 等，Real-Time Execution of Action Chunking Flow Policies（2025）](<https://arxiv.org/html/2506.07339>) — §3.1「Inference-Time Inpainting with Flow Matching」及相邻执行时序图。读动作块重叠、延迟与引导采样，区分预测时域、执行时域和机器人控制周期。

- **原始论文** [DreamZero: World Action Models are Zero-shot Policies（2026）](<https://arxiv.org/html/2602.15922>) — 图 4、§3.1 和实时部署部分。定位视频和动作联合预测及闭环执行，比较联合建模与将世界模型和动作策略串联的路径。

- **原文图源** [浅谈世界模型（上篇）-腾讯云开发者社区-腾讯云](<https://images.openai.com/static-rsc-4/JYKGGjiXxa1nCqjD8KY-3Fl4xCYFfkF8AL-rJ7LRhU1_LPFkVJMAjafk4-KhfALgDOrsMfaGqsRz5Xz0WHELfPOjwC39tDna4mbCeAGiUyWR4tfP-WZ7ULo3GwIJt1_ahM2kEVR_JXXy2wc1PS-q_JQsRTEuOF58scCRJEWB5js?purpose=inline>) — 原文「01 世界模型与具身智能概述」中的图源或展示入口。

- **原文图源** [World Models Part 2: JEPA, V-JEPA 2 & LeWorld - Slidev](<https://images.openai.com/static-rsc-4/L7yp_Jq-1IMjZuyyS7iztM37nGQL0_GF1phsw-O2Chyg27LT2tgwBQObPw98UDwyKV9YyurgD-e03waFfIV0HqhxguKNI5etATGDvlBMe1FWKezhR5LkcLOeViBoElcu9UE054UR39uOBhTG6FrkyUyTzGN4dSWPm07HK7AzDXw?purpose=inline>) — 原文「01 世界模型与具身智能概述」中的图源或展示入口。

- **原文图源** [World Labs、テキストや画像から3D世界を生成する「Marble」を一般公開－アーティストとエンジニアのための3D世界生成プラットフォーム「Marble Labs」も開設](<https://images.openai.com/static-rsc-4/E9hMet3ZN1_0Y3FKviAsCS1K3MYGvYa8IzEbydFb__i7jXjRdYJ6Wg-GiY6tw5h5suLCtc2waaL846dle84MNW1rjw7NikY5H0_LyeLNQDfTEHYgQ5JB5TY7Z8NPoriFW452qeh-n1KMybcdpZ9Aanm4B_25naY2TXxO4IQFa5c?purpose=inline>) — 原文「01 世界模型与具身智能概述」中的图源或展示入口。

- **原文图源** [Genie: DeepMind가 공개한, 생성적 상호작용 환경 모델(Generative Interactive Environments) - 읽을거리&정보공유 - PyTorchKR](<https://images.openai.com/static-rsc-4/5HbREhTdoXdXpk_BH7F5U3VXVcnExI4KPDzJdbR-t4xXv7r-Tn-pRl3cu01Xp1gGt_PN4ag4wfB_fEBAKcnQocVyhAUwZIAWMsrTGuTqwx47SEEYCCXwoX0DZYl2-l7VWvUSmvA1myzmcC9TEQq2qZrt4MtT8CIYaK1fRMu1Q7I?purpose=inline>) — 原文「01 世界模型与具身智能概述」中的图源或展示入口。

- **原文图源** [ヒューマノイド開発を支援「NVIDIA Cosmos世界基盤モデル」とは・・ 世界モデルと世界基盤モデルの違いを解説 「NVIDIA AI Day Tokyo」レポート(2) | ロボスタ - ロボット･AI情報WEBマガジン](<https://images.openai.com/static-rsc-4/GPzZR7k6jOyaJPx_u83YHoI1KM8LiWeGVdV7wS_e5WEVfHDr9VKttD-M-NwFz0ZIGCHBoBvnH5OtbDuHshVG686QK6eyA_EZTpSyhCWgXVAXNgM4EsbEQdgb_VOM3DNzHHOrdVTgBjHEs1SWy3VdcwU9jPMEyA21qqFCiZHADzU?purpose=inline>) — 原文「01 世界模型与具身智能概述」中的图源或展示入口。

- **原文图标链接** [站点图标：https://drfeifei.substack.com](<https://www.google.com/s2/favicons?domain=https://drfeifei.substack.com&sz=32>) — 原文「01 世界模型与具身智能概述」中的图源或展示入口。

- **原文图源** [Project Genie do Google permite criar mundos 3D interativos com uso da IA](<https://images.openai.com/static-rsc-4/ou5hTciBJjfJFqCJTv2Xc27WeQk3KEWQYruC5B1JpPPxFNcMByy_OhGGYBNWIt5yHNkgk6lICkR33L8EIdAnQppRy-7XWAwN7gcSlBrwu8wIY-xQVwmo0xTk7Nji4TTsSTzzYRGvjKBhQY_XOrqF3KILhbfkfvt34hpGBCTFrsA?purpose=inline>) — 原文「生成式世界模型」中的图源或展示入口。

- **原文图源** [\*\*Topic 24: What is Cosmos World Foundation Model Platform?\*\*](<https://images.openai.com/static-rsc-4/p9Pe1Ze_NwhhvtpIOiQoS4ifdOZrEiuK0XqDDm7np7-2O2q8FB65bnBcZcHPuolQd4RRm837NScdxIJ5uPOeZpMHwuutcuyMMgKDRuPxsJAYlO0Z_1TeqbL5ejq_VUTKPPLdNSYxUGI2BQrdSgg5FjKA4xRmqWt2105TXw9gK30?purpose=inline>) — 原文「生成式世界模型」中的图源或展示入口。

- **原文图源** [Google DeepMind、操作可能で一貫性を保つ3Dワールドモデル「Genie 2」 - Impress Watch](<https://images.openai.com/static-rsc-4/odzqYusEVQna30sPHMUV1jZEw-DLiurtbRtgRolBl3xbLGMGNJJi429e70XYUi4fftSl1WbVX8PqskOQWZjXRIPyIwF22DMVaAnb4mfMVHpwpB2qaPTLnfDvXu9YE6COvgN_kN2_aSYsFY_dZvf69FlD4zqyRWJ_GvW_K1wiGho?purpose=inline>) — 原文「生成式世界模型」中的图源或展示入口。

- **原文图标链接** [站点图标：https://nvidianews.nvidia.com](<https://www.google.com/s2/favicons?domain=https://nvidianews.nvidia.com&sz=32>) — 原文「生成式世界模型」中的图源或展示入口。

- **原文图源** [Meta unveils AI that thinks and sees the world like humans - India Today](<https://images.openai.com/static-rsc-4/jJqFfsQYSN500XaqSBwwQylkcE9eNrA-sCm6x6qp_IEJsd2TgsVEc3QjkHTsvhCOD7ALBWxPTq61CrYLE17qqI4iD8k1lRjZxuAS_ypODP28mkoEFVOPnzH0CMnB9OUsIFrfpV3367Rf7N0QAxMjs8X1JoWawyvTw1e4-SuNhiU?purpose=inline>) — 原文「潜空间世界模型」中的图源或展示入口。

- **原文图标链接** [站点图标：https://ai.meta.com](<https://www.google.com/s2/favicons?domain=https://ai.meta.com&sz=32>) — 原文「潜空间世界模型」中的图源或展示入口。

- **原文图源** [Marble by World Labs: AI That Builds 3D Worlds from Anything](<https://images.openai.com/static-rsc-4/u4wajzJ14ULKQcZDIYSqvOmXhl7pr08nu4FEFOTLNqJqqNW0xiPuDmlJ6n7N8hCMXMgcFN_Cn5_4qL0fMilclRgRfU64_ICvfAuQSF_vVb_8-JEjr8DuZ7j0e11PfpqM-uvOIKE5yrz9br9eMU_dT75GnbpUrEtN_3IZkSXLrJc?purpose=inline>) — 原文「空间智能与三维世界模型」中的图源或展示入口。

- **原文图源** [Fei-Fei Li's Marble World Model: How Does It Truly Understand and Predict Reality? - Abaka AI](<https://images.openai.com/static-rsc-4/cmLMIJTOupW-9WyMlEDRsujv3isBc6kE0evpDfm18l3-t9lTImAxHWzw34d0PwP7yLnhbN-lZphEdxjfKSK_mquYfgA-q6L0flxjzwBcoyCIW6moCq5qJdf1RcBeso0V06Hz6glT3dWrO38lXOQCZefkbRfpzqwfWq5KYzGBtEc?purpose=inline>) — 原文「空间智能与三维世界模型」中的图源或展示入口。

- **原文图源** [Marble Turns An Image Into A WebXR Volumetric Scene In Minutes](<https://images.openai.com/static-rsc-4/DMDBaDcL6DeankEVZlGjgpVqiMuqv_4v9P4uoY64QHH3E1SZ1oDiBirC0oSVU9mleumwtM2fDd4HfQ0E-IJeFvpFR55ydg5rAhOxs6kKb4AJwh1voJzLR6269AD1Pra5lLW7_5ooLt3SE1EwPUzR4c7rkkI6WVB7hsCQ8ROIugI?purpose=inline>) — 原文「空间智能与三维世界模型」中的图源或展示入口。

- **原文图源** [RT-2: Vision-Language-Action Models](<https://images.openai.com/static-rsc-4/I8GFnJd9AZ4QrlGiO3CAmC5ayCLXwCEYQfJtYV0mcofcC7NSKErTsSPDY9KMVMC4SN1HeW6usgGKkYMiEb5DZMFxvAJ86nCFoZpsIo2CFh4M2z5rIy5xvzN_AlqC18bQA-1YMgp3hkWKvQ52icQOPqgPSJjmmTBkTy52eboGGaw?purpose=inline>) — 原文「04 视觉语言动作模型（VLA）」中的图源或展示入口。

- **原文图源** [Incredible generalist robots do your laundry and dishes](<https://images.openai.com/static-rsc-4/LSnL8CiJY_sst626uuXoS-SXMGl7VImhTjsNhcQBz643wpHI_OsI6c4INBJAxSjM0pBrHgILBFo_HI_PkVWR5nuG-xITrEQLpqE5UjGUo75maiHlAeWc8WD4VzTn7dGAe6AjoDE8khxQYylgSt6TvwjBgWrH3jjYW9qjyY9wDBY?purpose=inline>) — 原文「04 视觉语言动作模型（VLA）」中的图源或展示入口。

- **原文图源** [NVIDIAが人型ロボット用オープン基盤モデル「Isaac GR00T N1」を発表、多様な環境で動作する汎用ロボットの開発に役立つ - GIGAZINE](<https://images.openai.com/static-rsc-4/5BVzzYR1EGV3DLsRAt5_x7Sd5V5dTZ_Af7OX10tDigOQuA93RaScjIR9E-ZVqiVBc_-wM2UfZSlYMB8V3heI9clEYpsET5n8O0duIBCoXGygOwu_v2wzjAifFDqWRk-rmTIUzOSN8ayng6EWSGyudEHDB-BK39ntmjSxmmNOpzg?purpose=inline>) — 原文「04 视觉语言动作模型（VLA）」中的图源或展示入口。

- **原文图标链接** [站点图标：https://www.pi.website](<https://www.google.com/s2/favicons?domain=https://www.pi.website&sz=32>) — 原文「VLA 的代表性技术演进」中的图源或展示入口。

- **原文图源** [NVIDIA Cosmos 3: 물리 추론과 월드 생성, 행동 생성을 하나로 통합한 피지컬 AI 오픈 모델 - 읽을거리&정보공유 - PyTorchKR](<https://images.openai.com/static-rsc-4/aT3TdDZQFr2WTeQ3OZRXAHYJbDWCtf2oYYS8g8T_6ptLe7xJXFOuJMFt9B5ki2_s5SNXuafgRqRtGCaQPUKIo3_zEn1xp2b8PU-vCBNYcE04e1BZsivjN2Hqd8j8GWeevBTtq7L1XvM4gPGmsWcVZW-UDmITNwLAzbZNRVEGsvc?purpose=inline>) — 原文「重点关注 NVIDIA 的技术路线」中的图源或展示入口。

- **原文图源** [GR00T N1.5](<https://images.openai.com/static-rsc-4/Fd72XS9YYstdmoDpmYo3th3yYFmD80whxLsEmDWqi-0bUzdO3O03jBV8tFIyy8PJc8iKpkshYEX31YLesXLCEw5OUweoce5o0TiLvszWdB_0KCy3kmi4KPkohJWgGn-YhGi48g_V_BC3EhyYyOHUIiLJWXh-pydAQ_ubtdihNec?purpose=inline>) — 原文「重点关注 NVIDIA 的技术路线」中的图源或展示入口。

- **原文图源** [英伟达物理AI基础模型Cosmos3让数据和模型全免费 - 知乎](<https://images.openai.com/static-rsc-4/47wEoo9fSpKuTFZKSNPLFx1CxHXvfkdR325I8beY5WO_JJ1MEhlWwhKgHAu6sk64U35iZBBFdonmppTLBB9zreKVEVLc1BHTDaSobFZig7Bdv9_lqqJTHNG5Jvwq0nz1d15JxKLHSHoFyBQLc36jVf-TNrJcahd3r3gqKL8utcY?purpose=inline>) — 原文「重点关注 NVIDIA 的技术路线」中的图源或展示入口。

- **原文图标链接** [站点图标：https://github.com](<https://www.google.com/s2/favicons?domain=https://github.com&sz=32>) — 原文「建议重点介绍的 WAM 架构」中的图源或展示入口。

- **原文图源** [NVIDIA's DreamZero Robotics Model Explained: How the World-Action Model Topped Two Benchmarks - Houdao AI](<https://images.openai.com/static-rsc-4/5yeJmR_aIuZ-rPfnHvRcFkO7b7UtP-9s0Az9wygQvyuY5crvCn5tnpLSlCkmRoWST-_aV5BeAhYcjb367p5QwP61uvl4_bValvAwosrytQA0fIGTvbC-Xw1Yq6-Hv0X6k5TGugcceSCnqwELc3hrOXsAQI23oF_BYr5xbfXGg5M?purpose=inline>) — 原文「建议重点介绍的 WAM 架构」中的图源或展示入口。

- **原文图源** [GR-Dexter Technical Report](<https://images.openai.com/static-rsc-4/gFWmYvEj3W2tfpgHpl069e_LC9Bn8OyPbTvTFaACxnm9UQFvSXJMcKp79wwcMSQ5yAumxK19mcQaptDwl3BX1W2OlR-m__mFPdrkXbWoSGzojMSTE78iX1lVfem9x6_8YrBQBPao-6_OUuzzp2WBVcsNogNJAQYWRCzuiTywOo4?purpose=inline>) — 原文「具身智能的数据体系」中的图源或展示入口。

- **原文图源** [How Isaac Lab Accelerates Reinforcement Learning — Getting Started With Isaac Lab](<https://images.openai.com/static-rsc-4/j6tK4tr8jTQl94WKXoZGdCFo15PR7_OB2SdH_PN0XxGzgZYytu1hNpWabwWOTxNKfcdbxKMJG8LmXooP44LRfX6Tlf6BhfVN3kUPyiJTS7tsos_JsXWcQmfaUxSL4uPJbhvY-NF7YvL0kSYZEjO3MmCEbgxo7fjYYLfWDrOU6oI?purpose=inline>) — 原文「具身智能的数据体系」中的图源或展示入口。

- **原文图源** [EgoDex: 从大规模第一人称视频中学习灵巧操纵 | alphaXiv](<https://images.openai.com/static-rsc-4/lWkyeVIVv9nHFoNv7R47zrDJ7rvUekR1HG_dGZbEzDChrJhKavgYmGIDECNiPQkWPDoevPwlMvlUIDuOciLDwwrFHyEe-RBMJSBeVx7y4ZArJYLnEWuxDEE5_2I5ZIK-8K5ZTPRnCZADGGUttwgT0jSU0unHg-HPFWs4Xu-3nEA?purpose=inline>) — 原文「具身智能的数据体系」中的图源或展示入口。

- **同一资料的原文链接** [π₀](<https://arxiv.org/abs/2410.24164?utm_source=chatgpt.com>) — 原文对应：Flow Matching VLA；P0。

- **编写说明** [选材与写作说明](#目录大纲) — P0 为必须精读并融入正文，P1 为技术演进与补充资料，P2 为工程拓展阅读。

- **核对说明** [资料核对与适用边界](#目录大纲) — 另外，在 Reference 阶段应继续核实 Dreamer 后续版本、Genie 后续版本、Cosmos Policy、LingBot-VA、JEPA-WAM 等研究的原始论文及最新进展，不直接依据综述或者宣传材料确定具体架构。

## 正文配图来源

下表保留作者图例的索引。渲染、模拟与规划合用一张接口图，同步与异步时序由闭环实验动态绘制。未在正文展开的路线图留作阅读材料。RSSM 结合 DreamerV3 论文图 1 和正文公式讲解。

| 截图时间 | 正文图文件名 |
| --- | --- |
| 19:14:38 | world-convergence · 扩展图 world-roadmap |
| 19:16:23 | world-functions |
| 19:16:35 | `world-loop` |
| 19:17:39 | `world-representations` |
| 19:19:38 | `world-action-heads` |
| 19:20:10 | world-expert · 扩展图 world-pi |
| 19:20:26 | `world-objectives` |
| 19:20:49 | `world-fusion` |
| 19:21:30 | `world-nvidia` |
| 19:21:50 | `world-pretraining` |
| 19:22:18 | `world-data` |
| 19:22:33 | [交接时间轴](labs/world-lab.html) |
| 19:22:44 | `world-timescales` |
| 19:23:01 | `world-cup` |

| 正文图文件 | 原始出处 | 使用情况 |
| --- | --- | --- |
| `vjepa2-figure1.png` | Assran 等，[V-JEPA 2，图 1](https://arxiv.org/html/2506.09985v1#S1.F1) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原图 |
| `dreamzero-figure4-reference.jpg` | Ye 等，[World Action Models are Zero-shot Policies，图 4](https://arxiv.org/html/2602.15922v1#S2.F4) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，保留 Reference 截图内的两个面板及原图注 |
| `cosmos3-figure1-reference.jpg` | NVIDIA，[Cosmos 3: Omnimodal World Models for Physical AI，图 1](https://arxiv.org/html/2606.02800v4) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，保留 Reference 截图及原图注 |
| `rtc-figure3.png` | Black、Galliker 与 Levine，[Real-Time Execution of Action Chunking Flow Policies，图 3](https://arxiv.org/html/2506.07339v2#S2.F3) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原图 |
| `world-lab.html` | `labs/world-lab.js` | 单推理线程、忙时跳过、边界换块。50 Hz，扰动在第 23 步。 |

Reference 正文链接中的图片已保存到本地学习资料目录，公开书页使用上表的论文图片和重绘图。第三方站点图标仅用于辨认来源。

## 第二轮正文架构、实景与评测图源

重绘图与规划按上文时间索引追溯。本轮保留 V-JEPA 2、DreamZero、Cosmos 3、RTC 的论文原图，其中 V-JEPA 2 换为完整解码的同版原图。后续补充 V-JEPA 2 原论文图 2 的两个面板与 DreamZero 图 4 的高清直接导出。在用 draw.io 图改用直线或直角连线，导出同名 PNG。图文并列的原图使用许可在下表与原论文处可核查。

| 正文锚点、素材 | 技术定位与直接出处 | 处理方式 |
| --- | --- | --- |
| \`fig-dreamerv3\` · \`dreamerv3-figure1.png\` | Hafner 等，[Nature 论文图 1](https://www.nature.com/articles/s41586-025-08744-2#Fig1)，对照世界模型与 Actor–Critic 两条训练路径 | CC BY 4.0，原图 |
| \`fig-openvla-architecture\` · \`openvla-figure2.png\` | Kim 等，[OpenVLA v3 图 2](https://arxiv.org/html/2406.09246v3#S3.F2) | CC BY 4.0，原图 |
| \`fig-world-pi\` · \`world-pi.png\` | Black 等，[π₀ v4 图 1、§IV、附录 A-B 与 A-D](https://arxiv.org/html/2410.24164v4)；[OpenPI JAX 实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) | 独立绘制网络与块掩码，沿论文的噪声时间方向；源码采用反向时间变量 |
| \`fig-pi-aloha\` · \`pi05-aloha-figure5.jpg\` | Kim 等，[Cosmos Policy 图 5](https://arxiv.org/html/2601.16163v1#S5.F5)，π₀.₅ 与 OpenVLA-OFT+ 真机失误 | CC BY 4.0，原图 |
| \`fig-gr00t-n1\`、\`fig-gr00t-gr1\` · \`gr00t-n1-figure3.png\`、\`gr00t-n1-gr1-figure8.png\` | NVIDIA，[GR00T N1 v2 图 3](https://arxiv.org/html/2503.14734v2#S2.F3)、[图 8](https://arxiv.org/html/2503.14734v2#S4.F8) | CC BY 4.0，原图 |
| \`fig-cosmos-policy\`、\`fig-cosmos-forecast\` · \`cosmos-policy-figure8.jpg\`、\`cosmos-policy-figure6.jpg\` | Kim 等，[Cosmos Policy v1 图 8](https://arxiv.org/html/2601.16163v1#A1.F8)、[图 6](https://arxiv.org/html/2601.16163v1#S5.F6)，latent 注入、规划检查点预测 | CC BY 4.0，原图 |
| \`fig-jepa-wam\` · \`jepa-wam-figure3.png\` | Lin 等，[JEPA-WAM 图 3、§3.1–3.3](https://arxiv.org/html/2608.09381v1#S2.F3) | CC BY 4.0，原图 |
| \`fig-droid-platform\` · \`droid-robot-platform.png\` | Khazatsky 等，[DROID v2 标准机器人采集平台](https://arxiv.org/html/2403.12945v2#S3.F0) | CC BY 4.0，原图 |

Genie 3、Marble、OpenVLA、ACT、Diffusion Policy、Cosmos Policy 和 GR00T 2 的公开演示嵌在对应小节。视频由发布方提供，播放器旁附原页面。原有 NVIDIA 产品关系图与预训练总览图继续留作参考图源，正文改用分模型架构和部署案例讲解。


## 原论文增补及项目演示

- **V-JEPA 2 图 2**：[Assran 等，arXiv v1](https://arxiv.org/html/2506.09985v1#S1.F2)。保留左右原始分图，在 vjepa-training.drawio 合成并导出 PNG，CC BY 4.0。
- **DreamZero 图 4**：[Ye 等，arXiv v1](https://arxiv.org/html/2602.15922v1#S2.F4)。正文改用论文页面的完整高清原图，CC BY 4.0。上一轮 Reference 截图仍可作为来源对照。
- **保留原文入口的架构**：[Genie 图 2–4](https://arxiv.org/html/2402.15391v1#S1.F2)、[ACT 图 10](https://arxiv.org/html/2304.13705v1#A0.F10)、[Diffusion Policy 图 2](https://arxiv.org/html/2303.04137v5#S1.F2) 与 [GR00T 2 白皮书图 1](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=4)。对应正文沿原图路径介绍模块。
- **演示出处**：[Google DeepMind Genie 3](https://www.youtube.com/watch?v=PDKhUknuQDg)、[World Labs Marble](https://www.youtube.com/watch?v=UslQB4LUueI)、[OpenVLA](https://openvla.github.io/)、[ACT / ALOHA](https://tonyzhaozh.github.io/aloha/)、[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)、[Cosmos Policy](https://research.nvidia.com/labs/cosmos-lab/cosmos-policy/)、[GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/#whole-body)。
- **Cosmos 3 图 5**：[NVIDIA，Cosmos 3 技术报告](https://arxiv.org/html/2606.02800v4#S2.F5)。保留架构和注意力掩码的原图的 PNG 导出，CC BY 4.0。

交互计算复算（在本节目录运行）

~~~bash
node labs/structure.js
node labs/world-lab.js --verify
~~~

- **闭环成本** [V-JEPA 2 表 3](https://arxiv.org/html/2506.09985v1) 记录 80 与 800 个候选两种预算。
- **动作缓存** [OpenPI JAX π₀](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py) 的 sample_actions 在循环外计算前缀，非 π₀.₅ 的 embed_suffix 在循环内加入本体位置。
- **困难初态规划** [Cosmos Policy 图 7](https://arxiv.org/html/2601.16163v1) 原图转存 images/cosmos-policy-figure7.png，CC BY 4.0。时延和采样配置见附录 A.4.2。
- **Lightning 部署** [NVIDIA 2026 年 12 月白皮书](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=23) 图 19 截取两幅原始柱状图，保留坐标与数据，见 images/gr00t2-figure19.png。图 9、附录 H 和表 26 给出部署接口、VAE 计时边界及中位数。
