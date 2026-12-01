<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 8.8 KV Cache 存储

**大纲范围**　Active KV、Prefix KV、Session KV；GPU/DRAM/SSD 分层缓存、共享存储、缓存复用与持久化；LMCache、Mooncake Store、HiCache；缓存命中率、数据搬移与重计算成本

**贯穿模型写作切入点**　以 prefix 命中率、远端载入字节和重复 prefill 成本设分层策略。

## GPU、CPU、SSD、Remote KV 与 LMCache

- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **工程教程** [SGLang Mooncake Store Integration](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/mooncake_store/README.md>) — 看模型引擎、传输和存储的边界，复现实验所需的部署参数与版本。
- **原理教程** [Hugging Face: Caching](<https://huggingface.co/docs/transformers/main/en/cache_explanation>) — 用自回归循环解释复用 K/V、cache position、attention mask，包含简化生成示例。
- **官方资料** [LMCache documentation](<https://docs.lmcache.ai/>) — 官方文档。查 CPU、本地和远端 KV 层、chunk、索引与回收。

## Mooncake Store、HiCache 与 Prefix Cache

- **技术博客** [SGLang: HiCache for Hybrid Models](<https://www.sglang.io/blog/hicache>) — 沿多层缓存图解释 CPU/共享存储中的状态复用、回收及工作负载收益。
- **工程教程** [SGLang Mooncake Store Integration](<https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/mooncake_store/README.md>) — 看模型引擎、传输和存储的边界，复现实验所需的部署参数与版本。
- **源码教程** [Mooncake Store and Transfer Engine](<https://github.com/kvcache-ai/Mooncake>) — 官方源码。对照远端 KV 的对象管理、传输后端和引擎集成。
- **论文** [Mooncake: Trading More Storage for Less Computation](<https://www.usenix.org/conference/fast25/presentation/qin>) — 原始论文。看池化存储、远程 KV、负载偏斜与缓存命中。
- **官方资料** [SGLang HiCache architecture](<https://docs.sglang.ai/advanced_features/hicache_design.html>) — 官方文档。查 GPU/CPU/存储层和 cache write/read policy。
- **官方资料** [vLLM Automatic Prefix Caching design](<https://docs.vllm.ai/en/stable/design/prefix_caching/>) — 官方设计。看 block hash、回收、prefix 共享与缓存边界。

## 关联章节

- [14.5 KV Cache 管理](../../../03-Software/14-Inference/05-KVCache/reference.md)
- [15.2 推理计算解耦](../../../03-Software/15-DistributedServing/02-InferenceDisaggregation/reference.md)
