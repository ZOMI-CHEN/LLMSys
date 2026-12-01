<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 2.2 Tokenization 与位置编码

**大纲范围**　分词算法：BPE、WordPiece、Unigram；分词框架：SentencePiece；位置编码：RoPE、ALiBi、YaRN、长上下文扩展

**贯穿模型写作切入点**　给两模型选择相同语料、词表口径与上下文长度，比较每文本 token 数、embedding 参数量、prefill FLOPs 和 KV 占用。

## BPE

**原理与写作线索**　BPE 由高频相邻符号对逐步合并，训练输出是词表和 merge 顺序。用一小段重复语料可以分别演示训练时合并与推理时按已学规则编码。

- **原理教程** [Hugging Face LLM Course: Byte-Pair Encoding](<https://huggingface.co/learn/llm-course/chapter6/5>) — 用手算例子和 Python 复现 pair frequency、合并顺序及编码。
- **课程视频** [Stanford CS336 Spring 2026, Lecture 1: Overview, Tokenization](<https://www.youtube.com/watch?v=JuoVZkPBiKk>) — 大学课程视频。先看 UTF-8 与 byte-level BPE，再按论文复核合并和词表构建。
- **论文** [Neural Machine Translation of Rare Words with Subword Units](<https://aclanthology.org/P16-1162/>) — 原始论文。读 Algorithm 1 的合并过程与解码，再观察词表大小和序列长度的权衡。
- **课程讲义** [Hugging Face LLM Course: Tokenizers](<https://huggingface.co/learn/llm-course/chapter6/1>) — 官方课程。逐步对照 BPE、WordPiece、Unigram 的词表构建及切分示例。

## SentencePiece

**原理与写作线索**　SentencePiece 是 tokenizer 工具链，可选择 BPE 或 Unigram 等模型。用中英文、空格与标点混排演示规范化、空格标记和训练输入，再比较同一语料在不同算法下的切分。

- **源码教程** [Google SentencePiece](<https://github.com/google/sentencepiece>) — 用 train、encode 和 decode 样例理解直接从原始文本训练、空格符和规范化。
- **原理教程** [Hugging Face LLM Course: Unigram Tokenization](<https://huggingface.co/learn/llm-course/chapter6/7>) — 从候选词表和序列概率解释 Unigram，适合与 SentencePiece 的 BPE 路径对照。
- **原理教程** [Hugging Face LLM Course: Byte-Pair Encoding](<https://huggingface.co/learn/llm-course/chapter6/5>) — 用手算例子和 Python 复现 pair frequency、合并顺序及编码。
- **论文** [SentencePiece](<https://aclanthology.org/D18-2012/>) — 原始论文。读从原始文本直接训练、空格处理及 BPE 与 unigram 支持。

## WordPiece

**原理与写作线索**　可用 BERT 词表演示 WordPiece 的前缀与后续词片、贪心最长匹配及未知词行为，再与 BPE 按 merge rank 切分的过程对照。

- **原理教程** [Hugging Face LLM Course: WordPiece Tokenization](<https://huggingface.co/learn/llm-course/chapter6/6>) — 以词片拆分展示得分规则与贪心 longest match，并核对 BERT 的实现口径。
- **官方资料** [Japanese and Korean Voice Search](<https://research.google/pubs/japanese-and-korean-voice-search/>) — 原始工作。查 WordPiece 的语言建模背景，与 BERT 的应用相连。
- **论文** [BERT](<https://arxiv.org/abs/1810.04805>) — 原始论文。核对 WordPiece 和 masked language modeling。
- **课程讲义** [Hugging Face LLM Course: Tokenizers](<https://huggingface.co/learn/llm-course/chapter6/1>) — 官方课程。逐步对照 BPE、WordPiece、Unigram 的词表构建及切分示例。

## RoPE

**原理与写作线索**　RoPE 按 token 位置与各维频率旋转 Q、K 的二维分量。将两次旋转代入内积后，旋转项由两位置之差决定。可用一对二维向量推导，再把相对位置联系到长上下文外推。

- **技术博客** [You Could Have Designed State-of-the-Art Positional Encoding](<https://huggingface.co/blog/designing-positional-encoding>) — 从位置编码的设计需求推导旋转及距离偏置，并比较不同位置编码策略。
- **课程讲义** [Harvard CS2680: Transformers and LLM Foundations](<https://cs2680.seas.harvard.edu/notes/transformers>) — 看解码器基础、投影矩阵、归一化和 gated FFN，适合从张量形状搭建章节。
- **课程讲义** [Stanford CME295, Lecture 3: LLM Techniques](<https://cme295.stanford.edu/slides/fall25-cme295-lecture3.pdf?v=1760677126>) — 在位置编码与共享 attention heads 的讲段比较相对位置表示和 KV 结构。
- **论文** [RoFormer: Enhanced Transformer with Rotary Position Embedding](<https://arxiv.org/abs/2104.09864>) — 原始论文。读第 3 节的成对旋转、相对位置性质及多维扩展。
- **源码教程** [Transformers RoPE utilities](<https://huggingface.co/docs/transformers/main/en/internal/rope_utils>) — 官方实现说明。核对各 variant 的配置参数和可复用实现。

## ALiBi

**原理与写作线索**　ALiBi 在 softmax 前给每个 head 的 attention logits 加与距离成线性关系的偏置。画出短窗口里不同 slope 对远距离 token 的衰减，再对比 RoPE 的向量旋转。

- **代码教程** [LabML: Attention with Linear Biases](<https://nn.labml.ai/transformers/alibi/index.html>) — 逐行读 slope 计算、相对位置矩阵和 causal mask，用小张量复算加到 logits 的偏置。
- **原理教程** [MosaicML Composer: ALiBi](<https://docs.mosaicml.com/projects/composer/en/stable/method_cards/alibi.html>) — 说明如何在训练中替换位置嵌入和修改注意力，并介绍适用性与配置。
- **源码教程** [ALiBi Author Implementation](<https://github.com/ofirpress/attention_with_linear_biases>) — 看作者解释与 mask 改动，核对 slope 如何随 head 变化。
- **论文** [Train Short, Test Long: Attention with Linear Biases](<https://arxiv.org/abs/2108.12409>) — 原始论文。复核逐 head 线性偏置的定义、长度外推基线与实验条件。

## YaRN

**原理与写作线索**　YaRN 对不同旋转频段采用不同的缩放策略，并调整 attention 尺度。对比直接外推、统一插值和分频缩放时，应保持模型、训练长度和评测任务一致。

- **工程教程** [vLLM: Context Extension](<https://docs.vllm.ai/en/latest/features/context_extension/>) — 用 YaRN 的实际部署配置查 original_max_position_embeddings、factor 和模型长度设置。
- **源码教程** [YaRN Reference Implementations](<https://github.com/jquesnelle/yarn>) — 用作者的配置和实现定位按频段处理的 RoPE，更容易复核论文中的参数。
- **工程案例** [Microsoft LongRoPE](<https://github.com/microsoft/LongRoPE>) — 用长窗口搜索和短上下文校正流程比较 YaRN 与非均匀插值。
- **论文** [YaRN: Efficient Context Window Extension of Large Language Models](<https://arxiv.org/abs/2309.00071>) — 原始论文。看分频缩放、温度调整及扩展训练成本。
- **源码教程** [Transformers RoPE utilities](<https://huggingface.co/docs/transformers/main/en/internal/rope_utils>) — 官方实现说明。核对各 variant 的配置参数和可复用实现。

## 上下文扩展

**原理与写作线索**　配置窗口、评测能有效使用的长度、系统能承载的长度是三个可分别测量的量。模型对比时记录 RULER 的检索、聚合和追踪分项，并核算 KV 容量与 prefill 延迟。

- **工程教程** [vLLM: Context Extension](<https://docs.vllm.ai/en/latest/features/context_extension/>) — 用 YaRN 的实际部署配置查 original_max_position_embeddings、factor 和模型长度设置。
- **工程案例** [Microsoft LongRoPE](<https://github.com/microsoft/LongRoPE>) — 用长窗口搜索和短上下文校正流程比较 YaRN 与非均匀插值。
- **论文** [Extending Context Window of Large Language Models via Positional Interpolation](<https://arxiv.org/abs/2306.15595>) — 原始论文。比较插值与直接外推，提取扩窗微调和评测条件。
- **论文** [YaRN: Efficient Context Window Extension of Large Language Models](<https://arxiv.org/abs/2309.00071>) — 原始论文。看分频缩放、温度调整及扩展训练成本。
- **论文** [RULER: What's the Real Context Size of Your Long-Context Language Models?](<https://arxiv.org/abs/2404.06654>) — 原始论文。用长度扫点观察检索、聚合、追踪任务的有效上下文。
