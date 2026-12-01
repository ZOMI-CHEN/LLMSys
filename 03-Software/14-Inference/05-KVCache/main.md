# 14.5 KV Cache 管理

先看 KV 的分页分配、复用和回收，再用推理内存稿估算 KV 工作集。算例中的权重和临时缓冲帮助核对整机显存占用。分层存储方案见 8.8。

## KV Cache 管理与缓存复用

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/05Infer/02InferSpeedUp/01KVCache.md)
:::

<!--Copyright © ZOMI 适用于[License](https://github.com/Infrasys-AI/AIInfra)版权许可-->


> Author by: 张艺蓉

随着 LLM 的发展，模型生成的 Token 长度不断增加，**注意力计算成为推理性能核心瓶颈**。KV Cache 是解决这一问题的关键措施，它通过缓存已计算的 Key 和 Value 矩阵，避免自回归生成过程中重复计算历史 Token 的注意力分数，从而显著降低推理延迟、提升吞吐量。

本节旨在对 KV Cache 技术进行全面梳理。我们将从大模型推理的基本流程出发，解析其计算瓶颈与 KV Cache 的设计动机；在此基础上，深入阐述 KV Cache 的核心原理与具体实现方案；最后通过定量分析，明确 KV Cache 的显存开销特征及长序列场景下的挑战。

### 大模型推理流程

#### 推理阶段划分

大模型推理的核心是**自回归生成**：模型依据历史 Token 序列 $[t_1, t_2,...,t_n]$ 预测下一个最可能的 Token $t_{n+1}$，生成的 Token 会与输入序列拼接，作为下一轮推理的输入 $[t_1, t_2,...,t_n,t_{n+1}]$，重复该过程直至遇到终止符或达到最大长度。

![大模型两阶段示意图](images/01KVCache04.jpg)

为实现高效推理，该过程被划分为两个核心阶段，二者在计算方式、并行度上存在显著差异：

1. Prefill 阶段（Prompt 处理阶段）：一次性并行处理用户输入的全部 Prompt，计算所有 Token 的 K、V 向量及初始注意力状态，为第一个新 Token 生成提供基础。
2. Decode 阶段（Token 生成阶段）：逐一生成新 Token，每一步仅输入上一轮生成的单个 Token，利用历史缓存的 KV 向量计算注意力，避免重复处理已有的历史序列。

#### 推理计算瓶颈分析

在未启用 KV Cache 时，推理过程的核心计算流程如下（以单个 Token 自回归为例），各模块依次执行：

1. Embedding 层：将输入 Token 映射为固定维度的词向量（Embedding Vector）。
2. QKV 计算：词向量与权重矩阵 $W_q$、$W_k$、$W_v$ 相乘，生成 Query（查询）、Key（键）、Value（值）向量。
3. Causal Attention 层：计算当前 Token 与所有历史 Token 的注意力分数，且仅允许关注“当前及之前”的 Token（通过掩码屏蔽未来位置）。
4. FFN 层：注意力输出经 FFN 变换后，作为当前层输出（或用于最终 Token 预测）。

整个过程的核心是**注意力计算**，其基础公式为：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

其中，$Q$、$K$、$V$ 矩阵由输入序列 $X$ 与对应权重矩阵相乘得到：

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
$$

$\sqrt{d_k}$ 为缩放因子（$d_k$ 为 Key 向量维度），用于缓解注意力分数过大导致的 softmax 梯度消失问题，后续公式中为简化表述暂不体现。

由于因果注意力的约束，第 $t$ 个 Token 的注意力计算仅依赖前 $t$ 个 Token 的 K、V 向量，公式可展开为：

$$
Att_t = \text{softmax}\left( q_t K_t^T \right) V_t \quad \text{其中 } K_t = \begin{pmatrix} k_1 \\ \vdots \\ k_t \end{pmatrix}, V_t = \begin{pmatrix} v_1 \\ \vdots \\ v_t \end{pmatrix}
$$

为直观展示计算过程，下文用 $\text{softmaxed}(·)$ 表示 softmax 运算后的结果。

##### 无 KV Cache 时计算冗余

以生成序列“hello”为例，分步拆解无 KV Cache 时的注意力计算：

1. 输入“h”（$t_1$），生成“e”（$t_2$）：

   ![without cache 计算示意图 1](images/01KVCache05.jpg)

   计算公式：$\text{Att}_1 = \text{softmaxed}(q_1 k_1^T) \cdot v_1$

2. 输入“he”（$t_1, t_2$），生成“l”（$t_3$）：

   ![without cache 计算示意图 2](images/01KVCache06.jpg)

   计算公式：$\text{Att}_2 = \text{softmaxed}(q_2 k_1^T) \cdot v_1 + \text{softmaxed}(q_2 k_2^T) \cdot v_2$

3. 输入“hel”（$t_1, t_2, t_3$），生成“l”（$t_4$）：

   ![without cache 计算示意图 3](images/01KVCache01.jpg)

   计算公式：$\text{Att}_3 = \text{softmaxed}(q_3 k_1^T) \cdot v_1 + \text{softmaxed}(q_3 k_2^T) \cdot v_2 + \text{softmaxed}(q_3 k_3^T) \cdot v_3$

可见，无 KV Cache 时，每一步生成新 Token 都需**重新输入全部历史序列**，重复计算所有历史 Token 的 K、V 向量及注意力分数。这导致总计算复杂度与生成序列长度 $T$ 呈**平方关系**（$O(T^2)$）——当序列长度达到 1k、10k 时，计算量会呈指数级增长，推理延迟急剧升高，完全无法满足实际应用需求。

### KV Cache 核心原理

#### 设计核心前提

KV Cache 的优化逻辑源于一个关键观察：**因果注意力中，历史 Token 的 K、V 向量是“静态不变”的**。

在自回归生成过程中，第 $t$ 个 Token 的 K、V 向量仅由其自身的词向量和模型权重决定，与后续生成的 Token 无关。一旦计算完成，这些 K、V 向量在后续所有步骤中都不会改变，可被永久复用。

基于这一前提，自然的优化思路是：**将历史 Token 的 K、V 向量缓存至显存，后续生成新 Token 时，仅需计算当前 Token 的 Q 向量，直接与缓存的 K、V 矩阵进行注意力计算**，无需重复处理历史序列。

#### 优化后计算流程

仍以生成“hello”的第三步（输入“hel”生成“l”）为例，启用 KV Cache 后的计算流程如下：

![with cache 计算示意图](images/01KVCache02.jpg)

此时，注意力计算仅需两步：

1. 计算当前 Token（$t_3$）的 Q 向量 $q_3$；
2. 直接调用缓存的历史 K 矩阵（$k_1, k_2$）和 V 矩阵（$v_1, v_2$），与 $q_3$ 计算注意力分数，再叠加当前 Token 的 $k_3$、$v_3$ 结果。

计算公式简化为：

$$
\text{Att}_3 = \text{softmaxed}(q_3 [\text{Cache}_K^T, k_3^T]) \cdot [\text{Cache}_V^T, v_3^T]^T
$$

其中 $\text{Cache}_K = [k_1, k_2]^T$、$\text{Cache}_V = [v_1, v_2]^T$ 为缓存的历史 K、V 矩阵。

#### 有无 Cache 对比

下图直观展示了 KV Cache 的优化效果：

![with cache 与 withoutcache 计算对比图](images/01KVCache07.jpg)

- 无 KV Cache：每步需输入全部历史序列，重复计算所有 K、V 向量，计算量随序列长度平方增长；
- 有 KV Cache：仅需输入当前 Token，复用历史 K、V 缓存，计算量随序列长度线性增长（$O(T)$），大幅降低推理开销。

#### 为何无需缓存 Q 向量

一个关键疑问是：为何仅缓存 K、V 而非 Q？核心原因是**Q 向量的“使用场景唯一性”**：

- K、V 向量的作用是“提供历史信息”，所有后续 Token 的注意力计算都需要调用；
- Q 向量的作用是“查询历史信息”，仅用于当前 Token 的注意力计算，后续 Token 生成时无需复用（每个 Token 的 Q 向量都是独立的）。

缓存 Q 向量不仅无法降低计算量，还会额外占用显存，因此 KV Cache 仅聚焦于 K、V 矩阵的缓存。

#### 完整工作流程

KV Cache 在大模型推理中的完整流程如下：

![KV Cache 流程](images/01KVCache03.jpg)

1. Prefill 阶段：并行处理输入 Prompt 的所有 Token，计算每个 Token 的 K、V 向量，缓存至显存，同时完成初始注意力计算，生成第一个新 Token；
2. Decode 阶段：
   - 输入上一轮生成的单个 Token，计算其 Q、K、V 向量；
   - 将新 Token 的 K、V 向量拼接至缓存的 KV 矩阵中，更新 Cache；
   - 用新 Token 的 Q 向量与更新后的 KV 矩阵计算注意力分数，经 FFN 后生成下一个 Token；
3. 重复 Decode 阶段，直至生成终止符或达到最大序列长度。

### KV Cache 实现方案

KV Cache 的核心实现逻辑是“缓存历史 K、V 向量 + 新向量拼接更新”，随着大模型框架的发展，实现方式从早期的手动拼接演进为标准化的 Cache 类封装，灵活性和扩展性显著提升。

#### 早期手动拼接实现

以 Hugging Face Transformers 库中 GPT-2 的早期实现为例，KV Cache 通过元组（Tuple）存储，手动进行张量拼接更新：

```python
# 检查是否存在上一轮的缓存 (layer_past)
if layer_past is not None:
        past_key, past_value = layer_past
        # 将之前的 key 和当前计算出的 key 拼接（维度：-2 对应序列长度维度）
        key = torch.cat((past_key, key), dim=-2)
        # 将之前的 value 和当前计算出的 value 拼接
        value = torch.cat((past_value, value), dim=-2)

    if use_cache is True:
        # 将拼接后、更新过的 key 和 value 作为新的缓存 (present) 准备返回
        present = (key, value)
    else:
        present = None
```

##### 缓存数据结构说明

早期实现中，`layer_past` 存储每层每个注意力头的 K、V 向量，维度为 `[2, batch_size, num_heads, seq_len, head_dim]`，各维度含义如下：

- 第一维（2）：固定存储 Key（索引 0）和 Value（索引 1）；
- 第二维（batch_size）：推理批次大小（如同时处理 16 条请求则为 16）；
- 第三维（num_heads）：注意力头数量（如 GPT-2 每层 12 个头）；
- 第四维（seq_len）：当前缓存的序列长度（Prompt 长度 + 已生成 Token 数）；
- 第五维（head_dim）：单个注意力头的向量维度（如 GPT-2 总隐藏层维度 768，12 个头则为 64）。

#### 标准 Cache 类实现

早期手动拼接方案存在明显缺陷：代码冗余（每个模型需重复实现拼接逻辑）、扩展性差（无法适配复杂缓存策略）。为此，Transformers 库引入了 `Cache` API（[transformers/src/transformers/cache_utils.py](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py)），将 KV 缓存封装为专用类，统一管理存储、更新、重排等逻辑。

##### Cache 类核心接口

```python
class Cache:
    """
    所有缓存类的基类（抽象类），具体逻辑由子类实现
    """
    is_compileable = False

    def __init__(self):
        super().__init__()

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        核心更新方法：将新计算的 K/V 向量更新到指定层缓存
        参数：
            key_states/value_states：当前 Token 的 K/V 向量
            layer_idx：当前层索引（如第 3 层 Transformer 块）
            cache_kwargs：额外参数（如 cache_position 指定拼接位置）
        返回：更新后的完整 K/V 向量
        """
        raise NotImplementedError("Make sure to implement `update` in a subclass.")

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        """返回指定层缓存的序列长度"""

    def get_max_cache_shape(self) -> Optional[int]:
        """返回缓存的最大容量（支持的最大序列长度）"""

    def get_usable_length(self, new_seq_length: int, layer_idx: Optional[int] = 0) -> int:
        """根据新输入序列长度，返回当前缓存的可用长度（适配滑动窗口等策略）"""

    def reorder_cache(self, beam_idx: torch.LongTensor):
        """为束搜索（Beam Search）重排缓存：根据选定的束索引调整 K/V 顺序"""
```

##### 模型集成方式

现在模型仅需调用 `Cache` 类的 `update` 方法即可完成缓存管理，无需关注底层拼接逻辑，代码简洁且可复用：

```python
# 检查是否存在缓存对象 (past_key_value)
if past_key_value is not None:
    if isinstance(past_key_value, EncoderDecoderCache):
        if is_cross_attention: # 交叉注意力层：取出对应的交叉注意力缓存
            past_key_value = past_key_value.cross_attention_cache
        else: # 自注意力层：取出自注意力缓存
            past_key_value = past_key_value.self_attention_cache
    # 缓存更新参数（cache_position 标记新 Token 的序列位置）
    cache_kwargs = {"cache_position": cache_position}
    # 调用 update 方法更新缓存，返回完整 K/V 向量
    key_states, value_states = past_key_value.update(
        key_states, value_states, self.layer_idx, cache_kwargs=cache_kwargs
    )
```

##### 启用/关闭方式

Transformers 库的 `generate` 方法通过 `use_cache` 参数控制 KV Cache：

- `use_cache=True`（默认）：启用 KV Cache，优先保证推理速度；
- `use_cache=False`：关闭 KV Cache，节省显存（适用于显存不足的场景）。

#### 核心优化点

标准化 `Cache` 类的设计带来两大核心优势：

1. 支持复杂缓存策略：如 `SinkCache`（抛弃早期 Token 以支持超长序列）、`SlidingWindowCache`（滑动窗口缓存，仅保留最近 N 个 Token 的 K/V）等，可通过子类扩展实现；
2. 兼容模型并行与分布式推理：缓存对象可被多个 GPU 节点共享，支持跨设备缓存同步，适配大规模模型部署。

#### PagedAttention 的块映射与共享

每个请求保存一张块表，把序列中的逻辑块映射到 GPU 上的物理块。Prefill 为输入 token 分配块并写入 K/V。Decode 通过块表找到历史 K/V，只有当前块装满时才为新增 token 分配下一个块。请求结束后，运行时回收不再被引用的块。

同一个提示生成多个候选时，可以共享只读前缀块。如果两个候选共享着尚未填满的尾块，其中一个需要写入时应先复制该块。跨请求的前缀缓存还需要确认前缀 token 和影响 K/V 的模型配置一致。分页解决的是分配碎片，前缀共享减少的是重复计算与存储，可用末块空槽数、共享块数和前缀命中率分别衡量。[AIInfra 原文：PagedAttention](https://github.com/Infrasys-AI/AIInfra/blob/main/05Infer/02InferSpeedUp/06PagedAttention.md)

### KV Cache 显存开销分析

KV Cache 虽能降低计算量，但会显著占用显存——其显存开销与序列长度呈线性增长，是长序列推理的核心显存瓶颈。

#### 显存占用公式

KV Cache 的显存占用可通过以下公式精确计算：

$$
\text{Cache}_\text{Memory} = 2 \times \text{num_layers} \times \text{batch_size} \times \text{seq_len} \times \text{hidden_size} \times \text{precision}_\text{bytes}
$$

各参数含义：

- `2`：需同时缓存 K 和 V 两个矩阵；
- `num_layers`：模型的 Transformer 块层数（如 GPT-3 为 96 层）；
- `batch_size`：推理批次大小（同时处理的请求数）；
- `seq_len`：缓存的序列总长度（Prompt 长度 + 已生成 Token 数）；
- `hidden_size`：模型的总隐藏层维度（如 GPT-3 为 12288）；
- `precision_bytes`：数据精度对应的字节数（FP32=4、FP16=2、BF16=2、INT8=1、INT4=0.5）。

#### 典型模型量化示例

以 GPT-3 175B 模型为例，对比不同序列长度、精度下的 KV Cache 显存占用（批次大小=16）：

| 模型参数       | 数值       |
|----------------|------------|
| 参数量         | 175B       |
| 层数（num_layers） | 96         |
| 隐藏层维度（hidden_size） | 12288 |

##### 常规序列长度（seq_len=1024）

- FP32 精度：$2 \times 96 \times 16 \times 1024 \times 12288 \times 4 / 1024^3 = 144$ GB；
- FP16/BF16 精度：$2 \times 96 \times 16 \times 1024 \times 12288 \times 2 / 1024^3 = 72$ GB；
- INT8 量化：$2 \times 96 \times 16 \times 1024 \times 12288 \times 1 / 1024^3 = 36$ GB；
- INT4 量化：$2 \times 96 \times 16 \times 1024 \times 12288 \times 0.5 / 1024^3 = 18$ GB。

可见，FP16 精度下 KV Cache 显存占用已达 72 GB，约为 GPT-3 模型参数量（FP16 下约 350 GB）的 20%——这一开销在多批次、长序列场景下会急剧扩大。

#### 长序列场景瓶颈

当前大模型推理逐渐向超长上下文（如 32k、64k、128k）演进，而 KV Cache 显存占用与序列长度呈线性增长，成为核心制约因素。

仍以 GPT-3 175B 模型（batch_size=16、FP16 精度）为例，当序列长度扩展至 32k 时：

$$
\text{Cache}_\text{Memory} = 2 \times 96 \times 16 \times 32768 \times 12288 \times 2 / 1024^3 = 2304 \text{ GB} = 2.25 \text{ TB}
$$

2.25 TB 的显存需求远超当前单卡最大显存（如 A100 为 80 GB、H100 为 80/160 GB），即使采用多卡模型并行，也需数十张 GPU 才能满足——未经优化的 KV Cache 完全无法支撑超长序列推理。

#### 显存优化技术方向

长序列场景下的 KV Cache 显存瓶颈，催生了一系列针对性优化技术：

1. 量化压缩：如 FP8/INT8/INT4 量化 KV Cache，在保证精度损失可控的前提下降低显存占用；
2. 分页管理：如 PagedAttention，将 KV Cache 拆分为固定大小的块，动态分配显存，减少碎片；
3. 滑动窗口注意力：仅缓存最近 N 个 Token 的 KV，丢弃早期 Token（例如 [Mistral 7B](https://arxiv.org/abs/2310.06825)）。只有相关层采用窗口限制时，才可安全丢弃该层窗口以外的缓存；
4. 稀疏注意力：仅计算当前 Token 与部分历史 Token 的注意力。能否释放未选中的 KV 取决于稀疏模式是否可能在后续步骤再次访问它们。

### 总结与思考

KV Cache 的本质是以空间换时间，通过缓存历史 Token 的 K、V 矩阵，使长度为 $T$ 的上下文上，单步解码的注意力计算从重算全序列的 $O(T^2)$ 降到 $O(T)$。这不改变稠密注意力在整个预填充阶段的二次计算量。

Decode 阶段仅需输入当前 Token，计算其 Q 向量后，与缓存的 KV 矩阵直接进行注意力计算，无需重复处理历史序列；新 Token 的 K、V 向量会拼接至缓存，供后续步骤复用。

标准多头注意力或 GQA 中，若各层形状相同、K/V 采用相同精度，则 KV 缓存的张量数据约为 $2LBTH_{kv}d_hb$ 字节。这里 $L$ 是层数，$B$ 是批大小，$T$ 是缓存序列长度，$H_{kv}$ 是 KV 头数，$d_h$ 是每头维度，$b$ 是每元素的字节数。此式未计入页表、分配器开销、量化元数据和并行分片。 [GQA](https://arxiv.org/abs/2305.13245) · [PagedAttention](https://arxiv.org/abs/2309.06180)

### 引用与参考

[1] Patel 等，[Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677)。

[2] 机器学习算法与 Python 学习。大模型推理优化： speculative decoding 原理与实践 (EB/OL). (2023-05-12) (2025-11-03). https://zhuanlan.zhihu.com/p/624740065.

[3] rossiXYZ. 深入解析 vLLM 推理框架的性能优化技巧 (EB/OL). (2024-04-10) (2025-11-03). https://www.cnblogs.com/rossiXYZ/p/18799503.

[4] 人工智能前沿科技。大模型分布式推理：模型并行与数据并行实践 (EB/OL). (2023-06-08) (2025-11-03). https://zhuanlan.zhihu.com/p/630832593.

[5] 深度学习算法工程师。大模型 KV Cache 优化：从原理到工程实现 (EB/OL). (2023-09-15) (2025-11-03). https://zhuanlan.zhihu.com/p/662498827.

Taoqick. (2024, March 18). vLLM inference framework deployment and performance tuning guide. CSDN. https://blog.csdn.net/taoqick/article/details/137476233

Ningyanggege. (2023, November 10). Large model inference memory optimization: PagedAttention and video memory scheduling strategies. CSDN. https://blog.csdn.net/ningyanggege/article/details/134564203

## 两类模型的推理分析

::: {.source-credit}
By ZOMI · [AIInfra 原文](https://github.com/Infrasys-AI/AIInfra/blob/main/01AICluster/04Performance/06InferenceMemory.md)
:::

<!--Copyright © ZOMI 适用于[License](https://github.com/Infrasys-AI/AIInfra)版权许可-->


> Author by: 周浩杰

在大模型落地应用中，推理阶段的内存占用与参数计算是决定硬件适配性、运行效率的核心问题，直接影响模型响应速度与资源利用率。本文将围绕这一关键主题展开系统讲解。

### 大模型推理内存计算

在大模型运行推理任务的过程中，总显存的占用情况直接影响着模型的运行效率、响应速度以及硬件资源的适配性。不同的优化策略，会导致总显存需求产生巨大差异。

#### 内存占用情况

!!!!!!!!!给我的感觉是这里可以继续深入，模型的参数到底怎么分类，到底分别占比是多少，LLM 和多模态的。

大模型推理的显存开销大头是**模型参数**。其余的开销会包括输入输出的结果、计算的中间结果、内存碎片等：

- **模型参数**（包括权重、偏置等）在推理启动时需要全部加载到内存中，且在整个推理过程中持续占用内存，其占用量与模型参数精度密切相关，因为精度越高，占用的比特位越多。
- **计算中间结果**是动态生成的，在推理过程中，模型需要对输入数据进行多轮神经网络层的计算（如注意力层、激活函数层等），每一层计算都会生成大量中间结果（如注意力权重矩阵），当依赖该中间结果的计算完成后则释放这些中间结果的内存占用。
- **输入输出数据**的占比相对来说很小。

#### 计算例子

我们以 **1B 参数的模型** 举例，假设推理使用的数据类型是 **float16**，那么 1 个参数就占用 **2 Byte**，模型总大小为： $10^9 \times 2 / 2^{30} \approx 1.86\ \text{GB}$ 为了便于估算可以近似为 **2 GB**。

!!!!!!!可以增加当前热门的模型参数，从 7B 到当下 MOE 的 1T，模型参数量是怎么计算的。另外多模态的模型参数量是怎么计算的？多模态例如 Qwen2-VL，是否一样？前面的 embedding 会不会占用更多。

以下代码展示了 GPT-2 模型参数的显存占用。

```python
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model_name = "gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"
max_new_tokens = 13

tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()

total_params = sum(p.numel() for p in model.parameters())
print(f"总参数量 : {total_params:,}")
print(f"数据类型 : {next(model.parameters()).dtype}")
print(f"参数大小 : {total_params * 4 / 1024**2:.2f} MB\n")

in_text = "Lionel Messi is a"
input_ids = tokenizer.encode(in_text, return_tensors="pt").to(device)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

with torch.no_grad():
    outputs = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id
    )

memory_used = torch.cuda.max_memory_allocated() / 1024**2  # MB
text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"模型参数占推理显存比例: {total_params * 4 / (memory_used * 1024**2) * 100:.2f} %")
print(f"生成文本: {text}")
print(f"显存占用峰值: {memory_used:.2f} MB")
```

输出示例：

```Text
总参数量 : 124,439,808
数据类型 : torch.float32
参数大小 : 474.70 MB

模型参数占推理显存比例: 90.71 %
生成文本: Lionel Messi is a player who has been a key part of the team's success.
显存占用峰值: 523.30 MB
```

### 大模型推理过程

#### 推理过程

目前大模型主流的推理方式是**自回归生成（autoregressive generation）** 来产生输出。其核心思想如下图所示：基于已经生成的所有 token 来产生下一个 token。新生成的 token 和前一次的输入 tokens（记为前缀序列）组成新的输入 tokens，通过多个 decoder 层生成下一个 token，不断重复这个过程，直到产生终止符。

![](images/06InferenceMemory01.gif)

![](images/06InferenceMemory02.gif)

#### 推理实例

以下代码展示大模型自回归生成的过程。核心过程代码将当前的 token 序列 `in_tokens` 输入到 GPT-2 模型中，模型返回每个位置对应的 logits 输出，然后选择出现概率最高的那个 token 作为下一个输出 token。新生成的 token 被拼接到原始序列的末尾，形成新的输入序列。

```python
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model_name = "gpt2"

# 下载并加载预训练的模型和分词器
print("正在下载模型...")
model = GPT2LMHeadModel.from_pretrained(model_name, torchscript=True).eval()
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
print("模型下载完成！")

# 输入文本
in_text = "Lionel Messi is a"
in_tokens = torch.tensor(tokenizer.encode(in_text))

# 推理
token_eos = torch.tensor([198])  # 行结束符号
out_token = None
i = 0

# 核心过程代码
with torch.no_grad():
    while out_token != token_eos:
        logits, _ = model(in_tokens)
        out_token = torch.argmax(logits[-1, :], dim=0, keepdim=True)
        in_tokens = torch.cat((in_tokens, out_token), 0)
        text = tokenizer.decode(in_tokens)
        print(f'step {i} input: {text}', flush=True)
        i += 1

out_text = tokenizer.decode(in_tokens)
print(f'Input: {in_text}')
print(f'Output: {out_text}')
```

输出示例：

!!!!!!!!输出用 text 来表示，不要用截图

![](images/06InferenceMemory03.png)

### KV Cache 显存占用

**KV Cache** 是自回归生成模型加速推理的常用技术。在 Transformer 模型进行自回归生成任务时，每次生成一个新 token，都需要基于当前输入序列重新计算整个注意力机制的 **Key 矩阵** 和 **Value 矩阵**（关于什么是 Key 和 Value 请了解本书 6.1.1 Transformer 架构）。

但实际上，推理阶段 **Wk 和 Wv 矩阵不变**，因而前缀序列（2.1 节中提到）得到的 **Key 和 Value 也是不变的**，重新计算 Key 和 Value 会导致大量不必要的推理时间，尤其在长序列生成时，计算开销会显著增加。为了解决这个问题，**KV Cache** 技术应运而生。

#### KV Cache 原理

带 KV Cache 的推理流程分 **prefilling 阶段** 和 **decoding 阶段**：

- **prefilling**：当输入第一个 prompt 时，模型会对 prompt 中的每个 token 进行处理，计算出对应的 Key 和 Value，并将这些 Key 和 Value 存储到 KV Cache 中。同时，模型会根据这些 Key 和 Value 以及 Query 生成第一个输出 token。
- **decoding**：在生成后续输出 token 时，模型首先会对前一个输出 token 进行处理，计算出对应的 Query。然后，模型会从 KV Cache 中读取之前存储的所有 Key 和 Value，与当前的 Query 进行注意力计算，得到注意力权重。最后，模型根据注意力权重对 Value 进行加权求和等操作生成新的输出 token。同时，新生成 token 对应的 Key 和 Value 会被追加到 KV Cache 中，为下一次生成 token 做好准备。

以下图片展示了有 KV Cache 的推理过程，注意这里简化掉了 scale 和 softmax 操作。我们的目标是为了生成下一个 token，记为 $Token_i$。我们已经有的条件是以往生成的所有 $Token_0$ … $Token_{i-1}$。

在没有 KV Cache 时，我们为了计算得到 $Token_i$，需要算出 $K_i$ 和 $V_i$（形状都是 `i × embed_size`），以及 $Q_i$（形状是 `1 × embed_size`）。但是 $K_{i-1}$ 和 $V_{i-1}$（形状是 `i-1 × embed_size`）在生成 $Token_{i-1}$ 时已经计算过。如果我们将这些计算结果存储起来，无需重新通过 $W_kX$、 $W_vX$ 计算，这就是 **KV Cache**。

![](images/06InferenceMemory04.png)

![](images/06InferenceMemory05.png)

![](images/06InferenceMemory06.png)

#### 显存占用分析

我们考虑自回归模型结构的显存占用，也就是 **decoder-only 架构**（比如 GPT-2）。它的参数有：

- **batch_size**：并行处理多少个序列，记为 $b$
- **max_sequence_length**：最大输出多少个 token，记为 $s$
- **layer_numbers**：有多少个 layer，layer 指 masked multihead attention、ffn 和残差连接的复合结构，记为 $l$
- **d_model**：输出的维度，有时也用 hidden size 表示，记为 $d$
- **head numbers**：multihead 中 head 的个数，记为 $h$
- 单个 head 中 KV 维度：也就是 3.1 图中的 $emb\_size$
- 每个参数占用的字节大小为 $u$ 字节

在 3.1 节中，我们知道，输出一个 token，每个 self-attention 需要存储新增的 **K 向量** 和 **V 向量** 参数各 $embed_size$ 个，需要存储的参数量为 $2 × embed_size$，然后有 $h$ 个 head 的结果拼接在一起，所以参数量要再乘 $h$。此外，有 $l$ 个 layer，每个 layer 中都有一个 multihead attention 模块，所以参数量要再乘 $l$。最多要输出 $s$ 个 token，这种情况需要参数量乘上 $s$。如果是批处理的情况，再乘上 $b$。每个参数占 $u$ 字节，所以最终 **KV Cache 的显存占用** 为：

$
2 \times b \times s \times l \times h \times embed\_size \times u
$$

因为一般情况 $d\_model = h × embed\_size$，所以显存占用可以表示为：

$$2bsldu \text{字节}$$

详细内容请参考 5.2.1 KV Cache 原理一节也可以了解相关内容。

### 总结与思考

这章我们了解了大模型推理显存占用以及快速估计的方法，知道大模型推理过程中 token 是反复迭代生成的，明白了 **KV Cache** 的意义、原理以及显存占用计算方法。

### 参考与引用

- [The Illustrated GPT-2 (Visualizing Transformer Language Models)](https://jalammar.github.io/illustrated-gpt2/)
- [A Survey on Efficient Inference for Large Language Models](https://arxiv.org/pdf/2404.14294)
- [大模型推理性能优化之 KV Cache 解读](https://zhuanlan.zhihu.com/p/630832593)
- [Transformers KV Caching Explained](https://medium.com/@joaolages/kv-caching-explained-276520203249)
- [GPT-2 Detailed Model Architecture](https://medium.com/@hsinhungw/gpt-2-detailed-model-architecture-6b1aad33d16b)

### 本节视频

<iframe src="//player.bilibili.com/player.html?isOutside=true&aid=279258479&bvid=BV1Rc411S7jj&cid=1357101901&p=1&as_wide=1&high_quality=1&danmaku=0&t=30&autoplay=0" width="100%" height="500" scrolling="no" border="0" frameborder="no" framespacing="0" allowfullscreen="true"> </iframe>
