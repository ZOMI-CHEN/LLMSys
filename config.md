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

普通预览优先复用 `_book/`。缺少构建产物，或目录、节标题、完成状态有变化时，脚本会重新构建全书。更新书稿、课件或模板后，可运行下面的命令重新构建静态页面并预览：

```bash
python3 scripts/book.py preview --rebuild
```

浏览地址为 http://127.0.0.1:4200/。服务启动后，按 Ctrl+C 或 Ctrl+Z 都会退出并释放端口。

同一个工作区一次只运行一个构建命令。Quarto 先在各节目录生成 HTML，再移动到 `_book/`。并发运行构建会争用同一个临时 HTML 文件，可能在移动时报告 `NotFound`。优先通过 `scripts/book.py` 构建，脚本会拦截第二个构建。静态预览可以继续打开，构建完成后刷新即可。

编辑一个小节时，优先在保存后运行下方的单页构建命令，再刷新预览。小节有 `main.md` 就显示正文，否则显示 `reference.md`。每节至少提供其中一份。`prepare` 只同步到 `section.qmd`。

只构建整站时，运行 `python3 scripts/book.py render`，输出位于 `_book/`。

例如只更新 **13.2 GPU 推理架构**，在项目根目录复制执行：

```bash
python3 scripts/book.py render 03-Software/13-Inference/02-GPUInference/section.qmd
```

命令参数是 `section.qmd`，输出是 `_book/03-Software/13-Inference/02-GPUInference/section.html`。若目录发生变化，例如正文标题增删 `(DONE)`，同一命令会自动重建全书，更新每页的侧栏。已有本地预览时刷新即可。

### 写一节正文

下面是 1.1 的目录布局。

```json
01-Foundations/01-Models/01-Transformer/
├── reference.md            # 参考稿，有正文时可选
├── main.md                 # 开始写正文时新建
├── media/                  # 可选，图片和本地视频
│   ├── block.png
│   └── walkthrough.mp4
├── images/
│   └── 01-transformer-cover.jpg
├── labs/                   # 实验入口、脚本、配置和数据
│   ├── transformer-lab.html
│   └── transformer-lab.js
├── 01-transformer.pptx
└── 02-normalization.pptx
```

- 页面优先读取 `main.md`，没有正文文件时读取 `reference.md`。已完成的小节可以只保留 `main.md`。`(DONE)` 用于标记完成状态。README 的课程目录和状态在构建准备时自动同步。两种情况共用同一条 `section.html` 地址。
- 每个小节内，正文的 `##`、`###` 和 `####` 独立编号，例如 `1`、`1.1`、`1.1.1`。右侧目录使用相同编号，首页标题不编号。若个别标题需要跳过编号，可在标题末尾加 `{.unnumbered}`。
- 正文使用 Markdown 文本。页面标题和编号来自 `_quarto.yml` 侧栏清单中各节的 `aria-label`，正文可以直接从段落或 `##` 开始。可选的开篇一级标题会被页面标题替代，即使前面有版权注释。构建脚本会把节内 Markdown 的版权注释放到首行，并规范已有的作者署名块。全书元数据写在 `_quarto.yml`。
- 将课件 `.ppt`、`.pptx` 放到节根目录。右栏显示完整文件名，文末自动生成 **Materials** 下载表。**Date** 取自 PPTX 文档属性中的最后修改日期，缺失时显示 `—`。用 `01-`、`02-` 前缀调整顺序。要手工编辑文末表格或填写已确认的发布日期，在节目录创建 `downloads.md`，按 Title、Type、Date、Materials 四列填写。
- 引用其他节时，使用对应的相对页面路径，例如 `[Tokenization](../02-Token&Embedding/section.qmd)`。Quarto 会将内部链接转为 HTML。
- 添加新节时，在篇／章下建立带编号的英文目录并创建 `main.md` 或 `reference.md`。然后在 `_quarto.yml` 的 `website.sidebar.contents` 中添加对应的 `href` 和 `aria-label`。这份清单使用 JSON 数组语法，统一定义侧栏顺序、首页目录、节编号和标题。

`section.qmd` 由脚本生成，日常编辑以 `main.md`、`reference.md` 和本节资源为准。 [Quarto 网站导航](https://quarto.org/docs/websites/website-navigation.html) · [Quarto 网站配置项](https://quarto.org/docs/reference/projects/websites.html)

每节的实验文件放在与 `images/` 平级的 `labs/`，文件平铺并用前缀区分不同实验。实验入口、脚本、样式、配置、数据和校验文件都放在这里。正文配图和图源放在 `images/`。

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

本仓库的 `configs/` 和 `scripts/` 为 0.5《参考大模型》提供张量形状与解析负载计算，Backbone 和标准工作负载对应 [Model Spec V1.2](model-spec.md)。多模态、DiT 和世界模型配置用于独立教学工作负载。Codec Decoder、图像生成器和 Video VAE 全量参数仍缺少完整结构。

### 快速开始

模型脚本使用标准库，配置文件采用 JSON 兼容的 YAML 1.2。运行以下命令核对 Backbone 参数、工作负载和浏览器数据。

```bash
python3 scripts/verify_model_params.py
python3 -m unittest discover -s tests -v
python3 scripts/run_reference_workload.py --model moe
python3 scripts/build_reference_lab.py --check
```

更新配置或估算器后，运行 `python3 scripts/build_reference_lab.py` 重新导出章节中交互图使用的采样数据。浏览器读取脚本生成的结果。

### 配置清单

| 文件 | 内容 |
|---|---|
| llmsys-50b.yaml | 64 层，48 GDN + 16 Gated GQA，Dense SwiGLU |
| llmsys-500b-a40.yaml | 48 层 DSA，每四层共享一次索引，256 路由专家 + 1 共享专家，Top-16 |
| llmsys-v4-style-cache.yaml | 独立的滑窗、CSA、HCA 逻辑容量对照 |
| llmsys-ngram.yaml | 四张 39,062,500×512 哈希表，拼接投影后直接加到第 2 个 block 输入 |
| llmsys-omni.yaml | Vision / Temporal / Audio Encoder、Projector、Audio Talker 教学配置 |
| llmsys-video.yaml | 40 层 DiT、联合序列全局注意力、VAE 压缩接口 |
| llmsys-world.yaml | 潜状态预测器、动作 Flow Head，可选 Video Dynamics |
| reference-workloads.yaml | 预训练、推理、生成等 12 种参考负载 |

两个 Backbone 默认均配独立的 80B N-gram 表。Backbone 参数计入融合投影，表独立核算。`--no-ngram` 同时移除表与融合投影。

### 脚本使用

以下示例均从根目录运行。每个 CLI 支持 `--help`；`--model` 接受 `dense`、`moe` 或语言配置路径。

```bash
# 参数精确核算（含各扩展模块已定义参数）
python3 scripts/verify_model_params.py --model all
python3 scripts/verify_model_params.py --model moe --no-ngram

# 1T tokens 预训练（按 8192 长度独立序列打包）
python3 scripts/estimate_model_flops.py --model dense --mode train --seq 8192 --tokens 1000000000000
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

# 使用默认视频生成配置估算 MoE 模型的负载
python3 scripts/estimate_video_workload.py --model moe
```

### 计数口径

- `verify_model_params.py` 同时报出 Backbone 总参数、激活参数（均含融合投影）及加上完整表的权重。激活量计入输入 Embedding 矩阵，Decode 按实际词表行访问与全词表 LM Head 估算。
- 一次乘加计 2 FLOPs。Attention 按因果可见位置计数。DSA 的主 Attention 用选中的原始位置，Indexer 单列完整历史打分。GDN 通过 `--gdn-mode` 选择逐 token 递归或分块口径，分块核心及反向另计。MLA 通过 `--mla-mode` 选择展开或潜空间实现。脚本报告各子项以及部分算子小计。`--seq` 在 Decode 模式指已有 context，`--output` 指一次输入一个 token 的 forward 次数。
- `estimate_memory.py` 的 `language_cache_bytes` 为主 KV、Indexer key、FP32 递归状态与 BF16 短卷积状态之和。`estimate_decode_workload.py` 的读写是逻辑量，不含分片副本、分页、对齐、重复读取和工作区。权重以 GB 计，缓存以 GiB 计。
- EP Dispatch 与 Combine 分列每层和全模型逻辑有效数据量。DP ring 是独立全模型复制条件下每 rank 的发送或接收量。实际流量需按拓扑、协议与分布重算。
- 多模态理解时，整条混合序列关闭 N-gram 和融合投影，位置接口记录时间、高度和宽度。视频生成时，256 个 Backbone 条件 token 按分支做一次条件投影，每轮均参与 DiT 联合注意力。Backbone 编码与 Video VAE 分开计量。实时语音和动作预测只给接口规模。扩展参数结果是已定义模块小计。
