<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 3.3 参数高效微调

**大纲范围**　全参数微调：Full Fine-Tuning；参数高效微调：PEFT、Adapter；低秩适配：LoRA、QLoRA、DoRA；参数效率与显存开销

**贯穿模型写作切入点**　对 dense 投影和 MoE 专家分别选目标层，比较全参、LoRA 和 QLoRA 的梯度、优化器和通信字节。

## Full Fine-tuning、LoRA 与 QLoRA

- **工程教程** [Hugging Face: Parameter-Efficient Fine-Tuning](<https://huggingface.co/docs/transformers/en/peft>) — 比较 adapter 与全参更新，跟读加载、训练、切换与保存的示例。
- **技术博客** [Making LLMs Even More Accessible with bitsandbytes, 4-bit Quantization and QLoRA](<https://huggingface.co/blog/4bit-transformers-bitsandbytes>) — 通过权重精度、NF4、double quantization 和低秩适配的示例解释 QLoRA。
- **工程教程** [Hugging Face PEFT: LoRA and DoRA](<https://huggingface.co/docs/peft/en/package_reference/lora>) — 用目标模块、rank、量化协作和 use_dora 开关理解实际参数更新路径。
- **论文** [LoRA: Low-Rank Adaptation of Large Language Models](<https://arxiv.org/abs/2106.09685>) — 原始论文。推导低秩更新参数量及推理合并。
- **论文** [QLoRA: Efficient Finetuning of Quantized LLMs](<https://arxiv.org/abs/2305.14314>) — 原始论文。读 NF4、double quantization 与 paged optimizers。

## DoRA、Adapter 与 Prefix Tuning

- **工程教程** [Hugging Face: Parameter-Efficient Fine-Tuning](<https://huggingface.co/docs/transformers/en/peft>) — 比较 adapter 与全参更新，跟读加载、训练、切换与保存的示例。
- **工程教程** [Hugging Face PEFT: LoRA and DoRA](<https://huggingface.co/docs/peft/en/package_reference/lora>) — 用目标模块、rank、量化协作和 use_dora 开关理解实际参数更新路径。
- **论文** [DoRA: Weight-Decomposed Low-Rank Adaptation](<https://arxiv.org/abs/2402.09353>) — 原始论文。比较权重大小和方向的参数化。
- **论文** [Parameter-Efficient Transfer Learning for NLP](<https://arxiv.org/abs/1902.00751>) — 原始论文。看 bottleneck adapter 插入位置与额外参数。
- **论文** [Prefix-Tuning: Optimizing Continuous Prompts for Generation](<https://arxiv.org/abs/2101.00190>) — 原始论文。比较连续 prefix 与全参微调。
