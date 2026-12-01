<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 5.6 模型评测

**大纲范围**　评价机制：规则验证、Human Evaluation、LLM-as-Judge；评价方法：Pass\@k、Pass^k、Pairwise Comparison、Arena/Elo；代表性评测：GPQA、HLE、SWE-bench、τ²-bench、MMMU、Video-MME、MMAU；评测可信度、质量与性能成本联合评价

## 通用模型能力评估

**贯穿模型写作切入点**　固定模板、版本、采样预算和评分器，分别报告单次准确率、pass@k 与生成 token。

### MMLU、GPQA 与 HLE

- **课程视频** [Stanford CS336, Lecture 12: Evaluation](<https://www.youtube.com/watch?v=JpAxdTWQJxM>) — 从题型、评分到污染解释评测设计，适合组织方法章节。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **论文** [Measuring Massive Multitask Language Understanding](<https://arxiv.org/abs/2009.03300>) — 原始论文。读任务划分和评测设置。
- **论文** [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](<https://arxiv.org/abs/2311.12022>) — 原始论文。核对专家验证和 Diamond 子集。
- **论文** [Humanity's Last Exam](<https://arxiv.org/abs/2501.14249>) — 原始论文。查看难题来源、多模态题和校准评估。

### AIME、LiveCodeBench 与 Pass@k

- **课程视频** [Stanford CS336, Lecture 12: Evaluation](<https://www.youtube.com/watch?v=JpAxdTWQJxM>) — 从题型、评分到污染解释评测设计，适合组织方法章节。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **论文** [LiveCodeBench](<https://arxiv.org/abs/2403.07974>) — 原始论文。看按发布时间切分的评测和持续更新设计。
- **官方资料** [MAA American Invitational Mathematics Examination](<https://maa.org/student-programs/amc/maa-american-mathematics-competitions-policies/>) — 主办方说明。区分赛事年份与 AIME I、II，再对照模型报告的采样规则。
- **论文** [Evaluating Large Language Models Trained on Code](<https://arxiv.org/abs/2107.03374>) — 原始论文。附录可查 pass@k 的无偏估计式与采样要求。

## 长上下文与多模态评估

**贯穿模型写作切入点**　绘制两类模型在不同长度和证据位置下的质量、prefill 时延与内存曲线。

### RULER、LongBench 与 Needle-in-a-Haystack

- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **课程视频** [Stanford CS336, Lecture 12: Evaluation](<https://www.youtube.com/watch?v=JpAxdTWQJxM>) — 从题型、评分到污染解释评测设计，适合组织方法章节。
- **论文** [RULER: What's the Real Context Size of Your Long-Context Language Models?](<https://arxiv.org/abs/2404.06654>) — 原始论文。用长度扫点观察检索、聚合、追踪任务的有效上下文。
- **论文** [LongBench](<https://arxiv.org/abs/2308.14508>) — 原始论文。对照真实长文任务、语言组成和指标。
- **源码教程** [Needle In A Haystack test](<https://github.com/gkamradt/LLMTest_NeedleInAHaystack>) — 作者实现。查看插入深度、长度网格和单针检索脚本。

### 视觉、视频与音频

- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和语言模型的交互说明图文任务和推理开销。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **论文** [MMMU](<https://arxiv.org/abs/2311.16502>) — 原始论文。查看跨学科视觉题与人工验证。
- **论文** [Video-MME](<https://arxiv.org/abs/2405.21075>) — 原始论文。区分短中长视频及字幕、音频设定。
- **论文** [AudioBench](<https://arxiv.org/abs/2406.16020>) — 原始论文。区分语音识别、音频理解及说话者任务。

## Agent 与具身智能评估

**贯穿模型写作切入点**　统一工具权限和任务预算，分开核对代码、终端、浏览器与机器人任务的成功判据。

### SWE-bench Verified 与 Terminal-Bench

- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **课程视频** [Stanford CS336, Lecture 12: Evaluation](<https://www.youtube.com/watch?v=JpAxdTWQJxM>) — 从题型、评分到污染解释评测设计，适合组织方法章节。
- **官方资料** [Introducing SWE-bench Verified](<https://openai.com/index/introducing-swe-bench-verified/>) — 官方发布。看人工验证流程、成功条件与原始 SWE-bench 的可解性差异。
- **官方资料** [Terminal-Bench benchmark](<https://www.tbench.ai/>) — 官方站点。查看任务定义、复现环境、版本与评分方式。

### τ²-bench 与 WebArena

- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **论文** [τ²-Bench: A Benchmark for Conversational Agents in Dual-Control Environments](<https://arxiv.org/abs/2506.07982>) — 原始论文。看用户与 agent 都能改变环境时的成功判定。
- **论文** [WebArena: A Realistic Web Environment for Building Autonomous Agents](<https://arxiv.org/abs/2307.13854>) — 原始论文。核对网页任务环境、功能验证和成功率。

### 具身智能与 Sim-to-Real

- **技术博客** [Physical Intelligence: π₀](<https://www.physicalintelligence.company/blog/pi0>) — 用作者演示理解通用机器人策略、视觉语言主干与连续动作输出。
- **官方资料** [Isaac Lab documentation](<https://isaac-sim.github.io/IsaacLab/main/>) — 官方文档。查向量化模拟、域随机化和 RL 环境。
- **技术博客** [Google DeepMind: RT-2 Translates Vision and Language into Action](<https://deepmind.google/blog/rt-2-new-model-translates-vision-and-language-into-action/>) — 用作者实例说明动作 token、网络知识迁移和真实控制评估。
- **论文** [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](<https://arxiv.org/abs/2307.15818>) — 原始论文。看动作序列化、联合训练和迁移实验。
- **论文** [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](<https://arxiv.org/abs/1703.06907>) — 原始论文。记录随机化变量与真实域验证设置。

## 模型质量与系统性能联合评估

**贯穿模型写作切入点**　比较满足同一任务成功率和延迟 SLO 的最小单位任务成本，记录方差、基准版本和环境。

### Accuracy、Task Success 与可信度

- **工程教程** [UK AISI: Inspect AI](<https://inspect.aisi.org.uk/tutorial.html>) — 用 dataset、solver、scorer 的最小示例拆开模型评测任务，能对照日志与复现。
- **技术博客** [How to Build and Maintain an Agentic Evaluation](<https://huggingface.co/blog/agentic-evals>) — 从任务完成条件、轨迹与 grader 示例组织 agent 评测，适合梳理写作术语。
- **论文** [Holistic Evaluation of Language Models](<https://arxiv.org/abs/2211.09110>) — 原始论文。用 scenarios × metrics 组织准确率、鲁棒性和效率。
- **源码教程** [EleutherAI LM Evaluation Harness](<https://github.com/EleutherAI/lm-evaluation-harness>) — 官方实现。检查 few-shot、prompt 模板、任务版本与结果复现。
- **论文** [τ²-Bench: A Benchmark for Conversational Agents in Dual-Control Environments](<https://arxiv.org/abs/2506.07982>) — 原始论文。看用户与 agent 都能改变环境时的成功判定。

### Latency、Throughput、Cost 与 Goodput

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **课程讲义** [Harvard CS2680: LLM Serving Basics](<https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf>) — 关注 KV 头共享的示意图、prefill/decode 与服务吞吐的联系。
- **基准官网** [MLPerf Inference: Datacenter](<https://mlcommons.org/benchmarks/inference-datacenter/>) — 基准官网。按规则核对负载、质量门槛、延迟约束、运行场景和提交结果。
- **论文** [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving](<https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin>) — 原始论文。读 TTFT、TPOT、goodput 的定义及拓扑约束下的部署实验。
- **官方资料** [vLLM serve benchmark CLI](<https://docs.vllm.ai/en/stable/cli/bench/serve/>) — 官方文档。查请求速率、数据集、百分位、goodput 和测量参数。
