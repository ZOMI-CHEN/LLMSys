# LLMSys 构建与发布

LLMSys 使用 **Quarto + Cosmo** 来组织在线电子书。

## 1. 安装与预览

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

编辑一个小节时，优先在保存后运行下方的单页构建命令，再刷新预览。存在 `main.md` 的小节以正文为页面来源，`reference.md` 用于参考资料。`prepare` 只同步到 `section.qmd`。Quarto 实时预览监听生成的构建输入，在预览已经启动后修改正文时，需要再次执行 `prepare` 才会把改动传给它。需要在启动实时预览时就强制构建，可运行：

```bash
python3 scripts/book.py prepare
quarto preview --render html
```

只构建整站时，运行 `python3 scripts/book.py render`，输出位于 `_book/`。

### 只构建一个小节

例如只更新 **14.2 GPU 推理架构**，在项目根目录复制执行：

```bash
python3 scripts/book.py render 03-Software/14-Inference/02-GPUInference/section.qmd
```

命令参数是 `section.qmd`，输出是 `_book/03-Software/14-Inference/02-GPUInference/section.html`。已有本地预览时刷新该页即可，也可用 `python3 scripts/book.py preview` 打开已生成的 HTML。

## 2. 写一节正文

下面是 2.1 的目录布局。

```text
01-Foundations/02-ModelArchitecture/01-TransformerBase/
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

- 没有 `main.md` 时，电子书展示 `reference.md`。存在 `main.md` 时，电子书展示正文，参考资料可从仓库目录表打开。两种情况共用同一条 `section.html` 地址。
- 每个小节内，正文的 `##`、`###` 和 `####` 独立编号，例如 `1`、`1.1`、`1.1.1`。右侧目录使用相同编号，首页标题不编号。若个别标题需要跳过编号，可在标题末尾加 `{.unnumbered}`。
- 正文使用 Markdown 文本。页面标题和编号来自 `references.md` 的索引，正文可以直接从段落或 `##` 开始。可选的开篇一级标题会被页面标题替代，即使前面有版权注释。构建脚本会把节内 Markdown 的版权注释放到首行，并规范已有的作者署名块。全书元数据写在 `_quarto.yml`。
- 将课件 `.ppt`、`.pptx` 放到节根目录。右栏显示完整文件名，文末自动生成 **Materials** 下载表。**Date** 取自 PPTX 文档属性中的最后修改日期，缺失时显示 `—`。用 `01-`、`02-` 前缀调整顺序。要手工编辑文末表格或填写已确认的发布日期，在节目录创建 `downloads.md`，按 Title、Type、Date、Materials 四列填写。
- 引用其他节时，使用对应的相对页面路径，例如 `[Tokenization](../02-TokenPosEncoding/section.qmd)`。Quarto 会将内部链接转为 HTML。
- 添加新节时，在篇／章下建立带编号的英文目录并创建 `reference.md`。然后同时更新 `references.md` 和 `_quarto.yml` 的章节清单，顺序保持一致。脚本会核查两份清单。

`section.qmd` 由脚本生成，日常编辑以 `main.md`、`reference.md` 和本节资源为准。 [Quarto 网站导航](https://quarto.org/docs/websites/website-navigation.html) · [Quarto 网站配置项](https://quarto.org/docs/reference/projects/websites.html)

## 3. 插入代码、公式、图和视频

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

## 4. 提交到 GitHub

目标仓库为 [ZOMI-CHEN/LLMSys](https://github.com/ZOMI-CHEN/LLMSys)。先检查远程是否已有分支。

```bash
git ls-remote --symref https://github.com/ZOMI-CHEN/LLMSys.git HEAD 'refs/heads/*'
```

命令成功且无输出时，按空仓库处理。有分支时走克隆流程。若命令报权限或网络错误，先确认 GitHub 登录和仓库访问权限。

### 远程是空仓库

在整理后的项目根目录执行：

```bash
git init
git symbolic-ref HEAD refs/heads/main
git add -A -- . ':(exclude).agents'
git diff --cached --stat
git commit -m "Reorganize LLMSys around the new book outline"
git remote add origin https://github.com/ZOMI-CHEN/LLMSys.git
git push -u origin main
```

### 远程已有提交

从整理后的项目根目录执行：

```bash
git clone https://github.com/ZOMI-CHEN/LLMSys.git ../LLMSys-upload
git -C ../LLMSys-upload switch -c restructure-book
rsync -av --exclude='.git/' --exclude='.agents/' --exclude='_book/' --exclude='.quarto/' \
  --exclude='_freeze/' --exclude='_home-content.md' --exclude='section.html' --exclude='section.qmd' --exclude='__pycache__/' \
  --exclude='.DS_Store' ./ ../LLMSys-upload/
```

若远程已有旧版书稿，在克隆中对照当前大纲和目录核对旧路径，同时检查同名文件和工作流的差异。确认修改范围后提交并推送分支，再在 GitHub 上向默认分支发起 Pull Request。

```bash
git -C ../LLMSys-upload add -A
git -C ../LLMSys-upload diff --cached --stat
git -C ../LLMSys-upload commit -m "Reorganize LLMSys around the new book outline"
git -C ../LLMSys-upload push -u origin restructure-book
```

## 5. 发布到 GitHub Pages

1. 在仓库的 **Settings → Pages → Build and deployment → Source** 选择 **GitHub Actions**。
2. 在 **Actions → Publish LLMSys** 检查构建和部署。工作流在推送 `main` 时运行，也可以用 **Run workflow** 手动启动。若正式分支使用其他名称，同步修改 `.github/workflows/pages.yml` 和 `_quarto.yml` 中的分支配置。
3. 部署成功后打开 **Settings → Pages** 提供的地址。默认项目站地址通常是 `https://zomi-chen.github.io/LLMSys/`。确认后可在 `_quarto.yml` 的 `website:` 中设置 `site-url`。

若部署日志提示同一次运行有多个同名 Pages 产物，请将修复后的工作流推送到 `main`，或在最新提交上启动新的 **Publish LLMSys**。新版工作流按运行编号和尝试编号命名产物，并由部署任务读取构建任务实际使用的名称。旧提交的重试仍会使用旧工作流。

## 页面导航与外观

- 首页 `README.md` 为唯一内容来源，构建时自动同步，顶部 About 在 `about.qmd`，顶部 Config `在config.md`。
- 左栏搜索由 Quarto 提供，在 `website.search` 配置。顶栏搜索弹窗由 `assets/navigation.js` 实现，与左栏共用生成的 `search.json`。请通过本地预览地址或发布后的网站测试搜索。字号、颜色和两侧导航的行距集中在 `styles.css`。