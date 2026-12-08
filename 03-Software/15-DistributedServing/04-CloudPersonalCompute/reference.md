<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.4 云端与个人计算架构

**大纲范围**　公共计算与个人计算架构；云端大 Batch、高并发、高吞吐；端边小 Batch、低时延、低功耗；共享资源与个人专属资源、个人上下文、本地数据与独立执行环境；算力配置、存储组织、能效与计算成本

## 端边云推理协同

**贯穿模型写作切入点**　把两大模型设为云侧候选，加入端侧小模型，扫网络 RTT、路由阈值和升级率。

### On-device、Edge 与 Cloud

- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、NPU和部署讲次，概括资源受限场景中的软硬件取舍。
- **代码教程** [Hugging Face LeRobot: π₀](<https://huggingface.co/docs/lerobot/pi0>) — 对照策略配置、动作 chunk 和部署入口，复核 VLA 推理的时序。
- **官方资料** [PyTorch ExecuTorch](<https://docs.pytorch.org/executorch/stable/index.html>) — 官方文档。了解 export、backend delegate、量化及端侧部署。
- **基准官网** [MLPerf Client benchmark](<https://mlcommons.org/benchmarks/client/>) — 基准官网。查看端侧生成负载、指标与提交细则。

### Model Routing、网络约束与大小模型协同

- **技术博客** [UC San Diego Hao AI Lab: Maximizing Goodput with Prefill–Decode Disaggregation](<https://haoailab.com/blogs/distserve/>) — 论文作者用示意图讲 prefill/decode 干扰、TTFT/TPOT 约束及 goodput。
- **技术博客** [NVIDIA: Deploying a Cost-Efficient LLM Router](<https://developer.nvidia.com/blog/?p=98006>) — 从策略阈值、模型选择和端到端代价的实例理解小模型先答与大模型升级。
- **论文** [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](<https://arxiv.org/abs/2305.05176>) — 原始论文。看模型级联、成本阈值和任务准确率。
- **论文** [RouteLLM: Learning to Route LLMs with Preference Data](<https://arxiv.org/abs/2406.18665>) — 原始论文。看大小模型路由在质量与成本之间的收益。
- **论文** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](<https://arxiv.org/abs/2311.18677>) — 原始论文。比较阶段拆分、资源异构和不同负载下的调度。

## 端侧推理运行时与多模态

**贯穿模型写作切入点**　比较端侧小模型或蒸馏模型的加载、显存、生成及音频时间，再与云端贯穿模型的服务开销对照。

### llama.cpp、MLC-LLM 与 MLX

- **工程教程** [Hugging Face: Optimizing Inference](<https://huggingface.co/docs/transformers/main/llm_optims>) — 用 KV caching、量化和编译示例复核部署时的成本和兼容性。
- **课程** [MIT 6.5940: TinyML and Efficient AI Computing](<https://hanlab.mit.edu/course>) — 从课程表定位量化、NPU和部署讲次，概括资源受限场景中的软硬件取舍。
- **官方资料** [llama.cpp](<https://github.com/ggml-org/llama.cpp>) — 官方运行时。查 GGUF、混合设备卸载、量化和多模态入口。
- **官方资料** [MLC LLM documentation](<https://llm.mlc.ai/docs/>) — 官方文档。查看编译工具链和端侧硬件后端。
- **官方资料** [Apple MLX](<https://ml-explore.github.io/mlx/build/html/index.html>) — 官方文档。查统一内存、lazy execution 和硬件后端。

### ExecuTorch、QNN、Streaming Audio 与 VLM

- **技术博客** [Qwen2.5-Omni: See, Hear, Talk, Write](<https://qwenlm.github.io/blog/qwen2.5-omni/>) — 读 Thinker–Talker 架构图、流式语音与混合输入输出，画出多模态请求时序。
- **技术博客** [Hugging Face: Vision Language Models in 2025](<https://huggingface.co/blog/vlms-2025>) — 以视觉编码器、projector 和 LLM 的交互说明图文任务和推理开销。
- **官方资料** [PyTorch ExecuTorch](<https://docs.pytorch.org/executorch/stable/index.html>) — 官方文档。了解 export、backend delegate、量化及端侧部署。
- **官方资料** [Qualcomm AI Engine Direct](<https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk>) — 官方入口。看异构 backend、性能与设备支持。
- **论文** [Qwen2.5-Omni Technical Report](<https://arxiv.org/abs/2503.20215>) — 技术报告。定位 Thinker–Talker、交错编码与流式语音输出。
