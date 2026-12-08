<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 10.4 训练算子库与框架适配

**大纲范围**　PyTorch Backend、ATen、Dispatcher、Dispatch Key；前向与反向算子、Autograd、Autocast；Custom Operator、算子注册、算子分解、Fallback；算子库交付、算子覆盖与硬件适配

## 高性能算子库与 Attention Kernel

**贯穿模型写作切入点**　按 head 维度、序列、精度和 token 分布选择算子，并记录小 Batch量下的性能拐点。

### cuBLASLt、CUTLASS、DeepGEMM 与 Grouped GEMM

- **代码教程** [Triton Tutorial: Matrix Multiplication](<https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html>) — 从 block tensor、内存寻址和分组排序推导 kernel，并演示 autotuning。
- **技术博客** [NVIDIA: High-Performance Matrix Multiply in CUDA Tile](<https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/>) — 用逐步 tiling 示例讲 shared memory、Tensor Core 和数据复用。
- **官方资料** [NVIDIA cuBLASLt documentation](<https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublaslt-api>) — 官方文档。查 GEMM descriptor、layout、heuristic 和 epilogue。
- **官方资料** [NVIDIA CUTLASS: Efficient GEMM in CUDA](<https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md>) — 官方设计说明。读层次化 tiling、双缓冲和 Hopper warp specialization。
- **源码教程** [DeepSeek DeepGEMM](<https://github.com/deepseek-ai/DeepGEMM>) — 官方源码。看块尺度 GEMM、grouped masked/contiguous layout 与硬件支持。

### FlashAttention 1–4 与低精度 attention

- **技术博客** [PyTorch: FlashAttention-3](<https://pytorch.org/blog/flashattention-3/>) — 用 H100 架构与时序图说明为什么 warp specialization、ping-pong 与 FP8 能带来收益。
- **技术博客** [Colfax Research: FlashAttention-4 Pipeline Co-Design](<https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/>) — 作者用数据流和分块表解释 Blackwell 上 matmul、softmax 与共享内存瓶颈。
- **论文** [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/abs/2205.14135>) — 原始论文。推导在线 softmax、分块和 HBM I/O。
- **论文** [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](<https://arxiv.org/abs/2307.08691>) — 原始论文。分析工作分区、非 matmul FLOPs 和 occupancy。
- **论文** [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>) — 原始论文。读 warp specialization、异步 tensor 操作和 FP8。
- **论文** [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](<https://arxiv.org/abs/2603.05451>) — 原始论文。看 Blackwell 下非对称吞吐与 kernel 流水重排。
- **技术博客** [Low Precision Flash Attention 4](<https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/>) — 官方技术文章。读端到端块尺度、误差和 kernel 约束。

### FlashMLA 与 FlashInfer

- **课程讲义** [Stanford MS&E 319, Lecture 5: KV Caching, Sparse Attention, and Compression](<https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf>) — 按缓存尺寸、注意力稀疏性和压缩方式比较长上下文代价。
- **原理教程** [Attention Variants: MHA, MQA, GQA, MLA and the KV Cache](<https://mseyfi.github.io/llm-vlm/transformers/attention-variants-1-mha-mqa-gqa-mla.html>) — 用张量形状对比头分组与 MLA 潜空间，适合复算每 token 缓存字节。
- **技术博客** [Colfax Research: FlashAttention-4 Pipeline Co-Design](<https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/>) — 作者用数据流和分块表解释 Blackwell 上 matmul、softmax 与共享内存瓶颈。
- **源码教程** [DeepSeek FlashMLA](<https://github.com/deepseek-ai/FlashMLA>) — 官方源码。对照 dense/sparse MLA 和各 GPU 的 kernel。
- **论文** [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](<https://arxiv.org/abs/2501.01005>) — 原始论文。查 ragged/paged 数据结构和可组合 kernel。

## 厂商编译器与国产适配

**贯穿模型写作切入点**　制作每个平台的 attention、grouped GEMM 和 collective 支持矩阵，注明编译或回退路径。

### CUDA/PTX 与 ROCm

- **工程教程** [NVIDIA GPU Performance Background](<https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/>) — 以线程块、waves 和访存带宽解释吞吐，对照 compute、memory 与 launch 约束。
- **课程目录** [Stanford CS149: Parallel Computing Lectures](<https://gfxcourses.stanford.edu/cs149/fall25/lecture/>) — 定位 GPU architecture and CUDA programming、访存与NPU讲次，配合 slide 图示。
- **官方资料** [NVIDIA PTX ISA](<https://docs.nvidia.com/cuda/parallel-thread-execution/>) — 官方 ISA。查 cp.async、bulk tensor copy、barrier 和 tensor 指令。
- **官方资料** [AMD HIP programming model](<https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html>) — 官方文档。比较 CUDA 与 HIP 的 kernel、stream 和执行层。

### CANN 与国产 NPU Backend

- **技术博客** [Huawei: Ascend Open Software Stack](<https://www.huawei.com/cn/huaweitech/publication/202503/new-ecology-of-ascend-computing-power>) — 用中文工程图理解图编译、算子和运行时层次及生态。
- **官方资料** [后摩大道 M30 TCIM 用户手册](<https://developer.houmoai.com/hmdoc/m30/software-manual/latest/model-build-and-inference/tcim_user_guide/1_intro/index.html>) — 厂商中文文档。查看模型编译输入、配置、编译产物和执行限制。
- **官方资料** [Huawei CANN](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/index/index.html>) — 厂商栈入口。查看图引擎、算子库、编译器和运行时的层次。
- **官方资料** [Ascend C operator development](<https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0063.html>) — 厂商文档入口。查异构计算核、Global/Local Tensor 与流水层。
- **官方资料** [vLLM Ascend documentation](<https://docs.vllm.ai/projects/ascend/en/latest/>) — 官方文档。核对支持模型、CANN 及设备版本、图模式与并行策略。

### TCIM

- **工程教程** [HoumoAI PostMo-Bench: TCIM Performance](<https://developer.houmoai.com/hmdoc/v3/software/software-manual/latest/toolchain/bench_user_guide/tcim_perf/intro.html>) — 看模型编译产物如何进入性能测量，明确适用环境与耗时口径。
- **工程教程** [HoumoAI: Basic Software Quick Start](<https://developer.houmoai.com/hmdoc/v3/software/software-manual/latest/getting-started/quickstart_guide/intro/index.html>) — 从厂商的组件说明和工具链图理解模型编译、适配和推理顺序。
- **工程教程** [HoumoAI PostMo-Runtime User Guide](<https://developer.houmoai.com/hmdoc/v3/software/software-manual/latest/platform/runtime_user_guide/index.html>) — 查模型加载、执行和内存管理，将编译产物与运行时接口连接起来。
- **官方资料** [后摩大道 M30 TCIM 用户手册](<https://developer.houmoai.com/hmdoc/m30/software-manual/latest/model-build-and-inference/tcim_user_guide/1_intro/index.html>) — 厂商中文文档。查看模型编译输入、配置、编译产物和执行限制。

### Tile 编译 IR 与算子兼容

- **代码教程** [PyTorch: Introduction to torch.compile](<https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html>) — 运行逐步示例对照 eager、graph capture、warm-up、动态形状与性能。
- **技术博客** [NVIDIA: High-Performance Matrix Multiply in CUDA Tile](<https://developer.nvidia.com/blog/how-to-write-high-performance-matrix-multiply-in-nvidia-cuda-tile/>) — 用逐步 tiling 示例讲 shared memory、Tensor Core 和数据复用。
- **官方资料** [AscendNPU IR compiler: Introduction](<https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/AscendNPUIR/docs/source/en/introduction/introduction.md>) — 官方文档。核对 Ascend 编译层次、IR 目标和后端集成。
- **论文** [TileLang: A Composable Tiled Programming Model for AI Systems](<https://arxiv.org/abs/2504.17577>) — 原始论文。比较 tile 抽象、layout 和 lowering。
- **论文** [MLIR: A Compiler Infrastructure for the End of Moore's Law](<https://arxiv.org/abs/2002.11054>) — 原始论文。理解可组合 IR、dialect 与 lowering。
