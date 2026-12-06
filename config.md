# LLMSys 相关配置

## 构建与发布

LLMSys 使用 **Quarto + Cosmo** 来组织在线电子书。

### 安装与预览

安装 Python 3.11 级以上更新版本和 Quarto。GitHub Actions 使用 Quarto **1.9.38**。macOS 可以从官方发布页下载安装。Windows 上可将下面的 `python3` 替换成 `py -3`。 [Quarto 发行包](https://github.com/quarto-dev/quarto-cli/releases/tag/v1.9.38)

在项目根目录运行下面的命令执行静态页面预览：

```bash
quarto --version
python3 scripts/book.py preview
```

普通预览优先复用 `_book/`，缺少首页或搜索索引时才构建。更新书稿、课件或模板后，运行下面命令重新构建静态页面并预览：

```bash
 python3 scripts/book.py preview --rebuild
```

浏览地址为 http://127.0.0.1:4200/。服务启动后，按 Ctrl+C 或 Ctrl+Z 都会退出并释放端口。

编辑一个小节时，优先在保存后运行下方的单页构建命令，再刷新预览。小节有 `main.md` 就显示正文，否则显示 `reference.md`。`prepare` 只同步到 `section.qmd`。Quarto 实时预览监听生成的构建输入，在预览已经启动后修改正文时，需要再次执行 `prepare` 才会把改动传给它。需要在启动实时预览时就强制构建，可运行：

```bash
python3 scripts/book.py prepare
quarto preview --render html
```

只构建整站时，运行 `python3 scripts/book.py render`，输出位于 `_book/`。

例如只更新 **14.2 GPU 推理架构**，在项目根目录复制执行：

```bash
python3 scripts/book.py render 03-Software/14-Inference/02-GPUInference/section.qmd
```

命令参数是 `section.qmd`，输出是 `_book/03-Software/14-Inference/02-GPUInference/section.html`。已有本地预览时刷新该页即可，也可用 `python3 scripts/book.py preview` 打开已生成的 HTML。

### 写一节正文

下面是 2.1 的目录布局。

```text
01-Foundations/02-Models/01-Transformer/
├── reference.md            # 分类参考资料
├── main.md                 # 开始写正文时新建
├── media/                  # 可选，图片和本地视频
│   ├── block.png
│   └── walkthrough.mp4
├── images/
│   └── 01-transformer-cover.jpg
├── 01-transformer.pptx
└── 02-normalization.pptx
```

- 页面优先读取 `main.md`，没有正文文件时读取 `reference.md`。`(DONE)` 用于标记完成状态。README 的课程目录和状态在构建准备时自动同步。两种情况共用同一条 `section.html` 地址。
- 每个小节内，正文的 `##`、`###` 和 `####` 独立编号，例如 `1`、`1.1`、`1.1.1`。右侧目录使用相同编号，首页标题不编号。若个别标题需要跳过编号，可在标题末尾加 `{.unnumbered}`。
- 正文使用 Markdown 文本。页面标题和编号来自 `references.md` 的索引，正文可以直接从段落或 `##` 开始。可选的开篇一级标题会被页面标题替代，即使前面有版权注释。构建脚本会把节内 Markdown 的版权注释放到首行，并规范已有的作者署名块。全书元数据写在 `_quarto.yml`。
- 将课件 `.ppt`、`.pptx` 放到节根目录。右栏显示完整文件名，文末自动生成 **Materials** 下载表。**Date** 取自 PPTX 文档属性中的最后修改日期，缺失时显示 `—`。用 `01-`、`02-` 前缀调整顺序。要手工编辑文末表格或填写已确认的发布日期，在节目录创建 `downloads.md`，按 Title、Type、Date、Materials 四列填写。
- 引用其他节时，使用对应的相对页面路径，例如 `[Tokenization](../02-Token&Embedding/section.qmd)`。Quarto 会将内部链接转为 HTML。
- 添加新节时，在篇／章下建立带编号的英文目录并创建 `reference.md`。然后同时更新 `references.md` 和 `_quarto.yml` 的章节清单，顺序保持一致。脚本会核查两份清单。

`section.qmd` 由脚本生成，日常编辑以 `main.md`、`reference.md` 和本节资源为准。 [Quarto 网站导航](https://quarto.org/docs/websites/website-navigation.html) · [Quarto 网站配置项](https://quarto.org/docs/reference/projects/websites.html)

### 插入代码、公式、图和视频

正文插图使用 PNG 或 JPEG。draw.io 图保留可编辑的 `.drawio` 源文件，导出 PNG 后在 Markdown 中引用。带文字或线条的示意图优先用 PNG。

下面的 Markdown 可以直接写到 `main.md`。图片和 MP4 路径相对于本节目录。将视频示例里的 `VIDEO_ID` 替换为实际 ID。

````markdown
## 注意力计算

行内公式用 $d_k$。下面是一条带交叉引用标签的独立公式。

$$
\operatorname{Attention}(Q,K,V)
= \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$ {#eq-attention}

见 @eq-attention。

![Transformer block 数据流](media/block.png){#fig-block}

```python
def kv_bytes(tokens: int, heads: int, width: int, bytes_per_value: int) -> int:
    return 2 * tokens * heads * width * bytes_per_value
```

{{< video https://www.youtube.com/watch?v=VIDEO_ID >}}

{{< video media/walkthrough.mp4 >}}
````

普通代码块会高亮并带复制按钮。项目默认关闭构建时执行代码，所以 GitHub Actions 构建不依赖 Jupyter、CUDA 或训练环境。大视频适合托管在视频平台，页面中放嵌入或观看链接。 [Quarto 视频](https://quarto.org/docs/authoring/videos.html) · [Quarto 交叉引用](https://quarto.org/docs/authoring/cross-references.html)

在 `## 本节视频` 下连续插入视频 `<iframe>`，页面会按正文可用宽度自动排成三列、两列或单列。可以给 iframe 写 `title` 和 `data-poster="封面图片地址"`，默认显示封面，点击后加载播放器。省略封面时直接使用平台播放器的预览画面。B 站嵌入默认关闭自动播放。


### 发布到 GitHub Pages

1. 在仓库的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
2. 在 **Actions → Publish LLMSys** 检查构建和部署。工作流在推送 `main` 时运行，也可以用 **Run workflow** 手动启动。若正式分支使用其他名称，同步修改 `.github/workflows/pages.yml` 和 `_quarto.yml` 中的分支配置。
3. 部署成功后打开 **Settings → Pages** 提供的地址。默认项目站地址通常是 `https://zomi-chen.github.io/LLMSys/`。确认后可在 `_quarto.yml` 的 `website:` 中设置 `site-url`。

若部署日志提示同一次运行有多个同名 Pages 产物，请将修复后的工作流推送到 `main`，或在最新提交上启动新的 **Publish LLMSys**。新版工作流按运行编号和尝试编号命名产物，并由部署任务读取构建任务实际使用的名称。旧提交的重试仍会使用旧工作流。

### 页面导航与外观

- 首页 `README.md` 为唯一内容来源，构建时自动同步，顶部 About 在 `about.qmd`，顶部 Config `在config.md`。
- 左栏搜索由 Quarto 提供，在 `website.search` 配置。顶栏搜索弹窗由 `assets/navigation.js` 实现，与左栏共用生成的 `search.json`。请通过本地预览地址或发布后的网站测试搜索。字号、颜色和两侧导航的行距集中在 `styles.css`。


## LLMSys 参考大模型配置

本包对应 1.6「参考大模型」中使用到的大模型的架构。它是**张量形状与理论系统负载的解析计算工具**。

### 快速开始（macOS / Linux）

将 ZIP 解压到临时目录，检查文件后将 `configs/`、`scripts/`、`tests/` 和本 README 合并到 LLMSys 仓库根目录。若仓库已有同名文件，请先进行 diff，不要盲目覆盖；本包未读取现有 `model-spec.md`，也不替换该文件。

Python 3.9+（仅标准库），不需要 GPU、PyTorch 或网络。配置使用 JSON 兼容的 YAML 1.2 写法，故无需安装解析器；若改成常规缩进 YAML，可选 `python3 -m pip install pyyaml`。

```bash
python3 scripts/verify_model_params.py
python3 -m unittest discover -s tests -v
python3 scripts/run_reference_workload.py --model moe --id W05
```

每个脚本输出 JSON，方便 Quarto/Python 读取或保存，示例：

```bash
python3 scripts/run_reference_workload.py --model dense --id all > dense-workloads.json
python3 scripts/run_reference_workload.py --model moe --id all > moe-workloads.json
```

### 配置清单

| 文件 | 内容 |
|---|---|
| llmsys-50b.yaml | 48 层 GQA、SwiGLU Dense |
| llmsys-500b-a40.yaml | 64 层 MLA、128 路由专家 + 1 共享专家、Top-8 |
| llmsys-ngram.yaml | 两张分别用于 2-gram、3-gram 的 78,125,000×512 表；第 2 层（零基编号）门控融合 |
| llmsys-omni.yaml | Vision / Temporal / Audio Encoder、Projector、Audio Talker |
| llmsys-video.yaml | 40 层 DiT、联合序列全局注意力、VAE 压缩接口 |
| llmsys-world.yaml | 潜状态预测器、动作 Flow Head；可选 Video Dynamics |
| reference-workloads.yaml | W01–W12 参考负载 |

两个 Backbone 默认均带独立的 80B N-gram 表。名称只标识 Backbone；不是包含表和扩展模块的总参数。`--no-ngram` 用于消融。N-gram 数量、插入层及门控形式是本包新拟定的候选设计，并非公开模型复刻：两张表各查一行，拼接后线性投影到 d；标量门控接收原始 hidden state 与拼接特征，融合形式为 `x + sigmoid(gate([x,m])) * W(m)`。哈希算法、训练策略和碰撞处理尚未冻结。

### 脚本使用

以下示例均从根目录运行。每个 CLI 支持 `--help`；`--model` 接受 `dense`、`moe` 或语言配置路径。

```bash
# 参数精确核算（含各扩展模块已定义参数）
python3 scripts/verify_model_params.py --model all
python3 scripts/verify_model_params.py --model moe --no-ngram

# 20T tokens 预训练（按 8192 长度独立序列打包）
python3 scripts/estimate_model_flops.py --model dense --mode train --seq 8192 --tokens 20000000000000
# 128K prefill，只计算末 token 的 LM head
python3 scripts/estimate_model_flops.py --model moe --mode prefill --seq 131072 --logits last
# 128K 已有上下文，64 条序列，各执行 512 次 decode forward
python3 scripts/estimate_model_flops.py --model moe --mode decode --seq 131072 --batch 64 --output 512

# INT4 权重 + FP8 KV，N-gram 表独立使用 INT8
python3 scripts/estimate_memory.py --model moe --seq 131072 --batch 4 --weight-dtype int4 --kv-dtype fp8 --ngram-dtype int8
# 全参 AdamW 参考状态（不含激活）
python3 scripts/estimate_memory.py --model dense --training
# 已知 Omni 模块权重；未定义组件明确排除
python3 scripts/estimate_memory.py --model dense --extension omni

# MoE 通信：EP 组全局 8192 tokens，87.5% 路由跨设备
python3 scripts/estimate_communication.py --model moe --tokens 8192 --remote-fraction 0.875 --dp 8
# Decode 单步专家权重访问量：均匀独立路由假设
python3 scripts/estimate_decode_workload.py --model moe --batch 64 --context 131072

# 多模态输入 token 数
python3 scripts/estimate_multimodal_workload.py --width 448 --height 224 --frames 32 --text-tokens 256
# 720p、5 秒、24fps、30 次 DiT forward；CFG 两分支可显式指定
python3 scripts/estimate_video_workload.py --model dense --width 1280 --height 720 --fps 24 --duration 5 --steps 30 --cfg-branches 1

# 使用参考工作负载配置
python3 scripts/run_reference_workload.py --model moe --id W11
```

### 冻结前核算结果

| 项目 | Dense | MoE |
|---|---:|---:|
| Backbone 精确参数 | 49,392,918,528 | 502,109,444,096 |
| 单 token 激活参数（全词表 logits） | 49,392,918,528 | 40,064,915,456 |
| N-gram 表 | 80,000,000,000 | 80,000,000,000 |
| 表 + 投影 + 门控参数 | 80,008,397,825 | 80,006,298,625 |
| 基础总参数（含 N-gram） | 129,401,316,353 | 582,115,742,721 |
| BF16 KV/token | 196,608 B | 73,728 B |
| BF16 KV，128K，B=1 | 24 GiB | 9 GiB |
| Omni 已定义扩展参数 | 7,077,691,904 | 7,059,866,112 |
| Video 已定义扩展参数 | 19,756,455,936 | 19,743,873,024 |
| World 已定义扩展参数（不含观察编码器） | 1,306,684,416 | 1,300,392,960 |

### 张量与计算约定

- 权重为无 bias 线性层（N-gram gate 例外），SwiGLU 三矩阵，RMSNorm 带尺度参数，无学习式位置表；语言输入与输出共享权重。MLA 额外计入 Q/KV 低秩 RMSNorm。参数量不含 MTP、其他残差变体、混合注意力替换层。
- 激活参数采用“单 token 触达的唯一权重，计算完整词表 logits”定义；用于 FLOPs 的矩阵参数不包含 embedding 查表、归一化尺度。对未共享词表，只访问输入的一行并计算输出全词表。
- 乘加为 2 FLOPs。训练用前向的约 3 倍表示前向、输入梯度及权重梯度。Attention 按理想因果三角统计。MLA FLOPs 为展开式 Q/K/V 参考，不包含缓存重建成本或矩阵吸收实现差异；缓存容量按压缩表示统计，两者并非实际 fused kernel 性能。
- Decode CLI 的 `--seq` 指当前已有 context；每次 forward 输入一个新 token，访问当前 token 和已有 context。`--output` 是 forward 次数，不是包含 prefill 首 token 的生成长度。W04/W08 单独处理首 token；W06/W07 为 decode-only。没有跨步前缀共享。
- N-gram lookup 字节与投影计算分离；W09 混合连续模态输入暂禁用 N-gram，待定义文本位置选择策略。权重字节为理想打包容量（INT4 向上取整），不含量化 scale/zero point、分片复制和对齐。GB=10^9 B，GiB=2^30 B。
- EP 通信是整个 EP 组跨 rank 的逻辑 payload，forward dispatch/combine 各一次，backward 同等两次；DP ring 是独立全模型复制 baseline 的单 rank 发送/接收字节，不能直接和 EP 的全组流量相加。未定义实际 TP/PP/CP 拓扑或集群网络性能。
- Decode 权重访问量是每步逻辑唯一权重集合，在均匀独立 Top-k 选择下，期望专家数 `E*(1-(1-k/E)^B)`；不等同 HBM 实际读流量。忽略缓存驻留、专家重载、量化元数据。
- DiT 使用 joint full attention（不是因果 attention）、共享时间步 MLP 加法条件、独立语义投影；condition tokens 默认 256 并参与所有层计算。每次 step 按一次完整 forward；CFG branches 另计，复杂 solver 多次调用请相应调整 steps。视频压缩按各轴 ceil 补齐；不是某个真实 VAE 的边界行为。
- Omni 使用标准 MHA/SwiGLU 编码器，Vision patch projection、2×2 拼接 MLP、时序模块、mel frame stack、Audio Talker 等均有张量级计数。音频 codec decoder、独立 image generator 尚未定义；Video VAE 只有压缩接口，没有权重结构；World 默认 latent predictor，不自动叠加视频动力学网络或 Omni 编码器。所有扩展结果为**已知参数小计**，不能视为完整可训练产品模型。
- W10/W12 目前提供接口负载预算，不估计实时率或环境闭环性能。无真实训练、生成质量、GPU/NPU 吞吐、时延、功耗数据。混合注意力、稀疏时空注意力、模型结构变更需要额外配置和公式，不会用 GQA/MLA 公式静默代替。


