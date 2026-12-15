<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 4.4 多模态数据

## 目录大纲

**大纲范围**　多模态数据的组成、表示与数据流；图文配对、区域标注、交错文档与空间采样；视频时空结构、动态帧率与事件采样；音频、语音与音乐数据的时间组织；跨模态语义、空间和时间对齐；面向理解、生成、编辑及原生全模态交互的训练样本构造；物理世界数据、Observation-Action Trajectory、Teleoperation、Simulation Data、多传感器同步与空间坐标一致性。

**贯穿模型写作切入点**　以 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 作为多模态理解侧的系统分析案例，同时采用独立的视频生成、音乐生成和物理世界模型的数据表示。统一计算 Raw Data Size、Sampling Ratio、Token/Latent Budget、Alignment Error 与 Sample Structure。

下面这份可以作为后续 `reference.md` 规划的基础。

### 多模态数据组成与数据流

沿原始媒体、 Decode、采样、Token 及 Latent 建立数据流，并区分配对、交错与同步输入。

从一维文本序列扩展到图文 Pair、编辑 Triplet、Interleaved Sequence、Synchronized Streams、Multi-view 和 Observation-Action Trajectory。介绍原始媒体、 Decode数据、采样数据、模型 Token 和连续 Latent 等不同表示层次，建立统一的多模态数据结构。

### 图像与交错文档数据

结合区域标注和交错文档样例比较切图、动态分辨率和上下文预算。

结合 Image-Text Pair、Region-Text、Grounding、OCR 与空间标注，介绍图像和文本之间的关联关系。分析固定分辨率、动态分辨率、Tiling 和 Crop 的空间采样机制，计算视觉 Token Budget。以 OBELICS、MINT-1T 和 Qwen-VL 为例介绍交错图文文档及阅读顺序的组织。

### 视频与时空数据

用时间轴和事件采样展示帧率、关键帧及跨镜头对齐对训练样本的影响。

介绍 Video、Shot、Clip、Frame 等数据粒度，分析均匀采样、运动感知采样、事件感知采样及动态 FPS。比较视频理解与视频生成的数据需求，建立视频时长、分辨率、采样帧率、Visual Tokens 和 Video Latent 的数学关系。

### 音频与音乐数据

区分语音、音频和音乐在采样、字幕及时间粒度上的数据组织。

介绍 Waveform、Spectrogram、Audio Features 和 Codec Tokens 等数据表示，分析音频采样率、时间窗口和数据规模。以语音、音效和完整歌曲为案例，介绍语音文本时间对齐、说话人、歌词、节奏、曲式、和弦及音轨的数据组成。

### 跨模态对齐与生成数据构造

以理解、生成、编辑和交互目标对照配对、Triplet 和原生多模态样本。

建立语义、空间、时间及动作结果关联的统一认知。比较多模态理解、图像生成、图像编辑、视频生成、视频编辑、音乐生成和可控生成的条件与目标关系。分析多模态合成样本的一致性约束，以及 Omni 模型中的音视频同步、交错输入输出和流式交互数据。

### 物理世界与具身数据

沿观测和动作轨迹考察遥操作、仿真、多传感器同步和坐标对齐。

从被动视频观测扩展到 Observation-Action Trajectory，介绍 Episode、Robot State、Action、Reward 和 Future Observation。分析 Teleoperation、Simulation、自主数据采集、多传感器同步、坐标系转换及多视角数据。结合 Open X-Embodiment、LeRobot 和 Cosmos，介绍真实世界、仿真及生成式世界模型的数据构造。

## 章节定位与写作思路

**我建议将 4.4 的核心定位为「多模态数据的组成、数据流与学习关系构造」，而不是多模态数据清洗，也不是多模态模型原理。**

经过前面 4.1 的重新划分，这一节应该重点解决三个技术问题：

- 不同模态的数据由什么组成，如何表示和组织？
- 不同空间、时间尺度的数据，如何采样、同步与对齐？
- 面向理解、生成、编辑、世界模型和具身智能，如何构造不同的学习样本？

尤其需要注意，不能只围绕 VLM 的图文问答和视频理解展开。图像生成、图像编辑、视频生成、语音生成、音乐生成、原生全模态模型以及世界模型，都应该进入这一节的技术体系。

## 整个章节的技术主线

图 4.4-1：多模态数据工程的统一技术框架。不同原始模态经过表示、采样、对齐和任务构造，形成具有不同学习关系的训练数据。

![多模态数据的表示、采样、对齐与任务构造](images/sample-flow.png)

建议将正文收敛为六个小节。

| 正文目录         | 核心技术问题 |
| ------------ | ------------------ |
| 多模态数据组成与数据流  | 不同模态如何形成统一训练样本？ |
| 图像与交错文档数据    | 如何保留空间结构和图文关系？ |
| 视频与时空数据      | 如何保留运动、事件和时间关系？ |
| 音频与音乐数据      | 如何组织连续声学信号和时间结构？ |
| 跨模态对齐与生成数据构造 | 如何建立正确的条件、目标与监督关系？ |
| 物理世界与具身数据    | 如何组织观测、动作和世界状态变化？ |

这六个小节不是简单介绍六类数据，而是逐步增加数据结构的复杂度：**静态空间 → 动态时空 → 多模态关联 → 动作与状态变化。**

## 多模态数据组成与数据流

**核心问题：多模态模型的数据，与传统 LLM 的数据究竟有什么本质区别？**

 LLM 的数据通常可以组织为一维 Token 序列，但是多模态数据同时具有空间、时间、语义以及不同模态之间的对应关系。

建议开篇直接展示不同类型的数据流，而不是重复介绍多模态模型的发展历史。

**纯文本数据流**

**图文交错数据流（Interleaved Data）**

**音视频同 Step 据流**

**物理世界数据流**

图 4.4-2：四种不同的数据组织与流转方式。示意图中的 Token 数量不代表具体模型配置。

![四类多模态数据组织方式](images/sample-layouts.png)

### 建立统一的多模态数据表示

建议将多模态训练样本抽象为：

\\[ \mathcal X=\\{(m_i,x_i,\tau_i,g_i)\\}\_{i=1}^{N} \\]

其中：

- \\(m_i\\)：模态类型，例如文本、图像、视频、音频。
- \\(x_i\\)：模态数据本身或者对应的数据引用。
- \\(\tau_i\\)：时间戳或者有效时间区间。
- \\(g_i\\)：空间位置、坐标系等信息。

时间和空间信息可以根据具体任务省略。

然后通过不同的数据组织方式建立模型的学习关系。

| 数据组织形式               | 数据结构                          | 代表任务      |
| -------------------- | ----------------------------- | --------- |
| Pair                 | Image + Text                  | 图文对齐、图像生成 |
| Triplet              | Source + Instruction + Target | 图像及视频编辑   |
| Interleaved Sequence | Text + Image + Text + Video   | 多模态理解     |
| Synchronized Streams | Video + Audio + Timestamp     | 全模态理解与生成  |
| Trajectory           | Observation + State + Action  | 具身智能、世界模型 |
| Multi-view           | Camera Images + Pose          | 三维重建、空间智能 |

这张表应该成为整篇文章的基础认知，后续各小节不断扩展这些数据结构。

### 原始数据、编码数据与模型输入

这是我希望 4.4 特别加强的系统技术点。

多模态数据存在多个不同的表示层次。

| 表示层次  | 图像            | 视频           | 音频             |
| ----- | ------------- | ------------ | -------------- |
| 原始媒体  | JPEG / PNG    | MP4          | WAV / FLAC     |
|  Decode数据  | RGB Tensor    | Frame Tensor | Waveform       |
| 采样数据  | Crop / Resize | Frame / Clip | Chunk          |
| 模型表示  | Visual Tokens | Video Tokens | Audio Tokens   |
| 生成式表示 | VAE Latent    | Video Latent | Codec / Latent |

不同模型可能使用连续特征、离散 Token 或 Latent，不能把它们简单视为完全相同的表示。

这里要让读者理解，原始文件容量、 Decode后的 Tensor 容量、模型 Token 数量和训练计算量，是四个不同的概念。

例如，一张 1024×1024 RGB 图像：

\\[ S\_{\mathrm{raw}}=1024^2\times3 \approx3.15\ \mathrm{MB} \\]

经过视觉编码器后，可能变成几百至几千个 Visual Tokens；经过生成模型的 VAE 后，则可能变成一个低分辨率、多通道的连续 Latent Tensor。

具体的模型架构交给 1.9，具体的训练计算执行交给 11.10，本节只讨论数据表示和数据规模如何变化。

## 图像与交错文档数据

**核心问题：如何保留图像的空间信息，以及图像与文本之间的对应关系？**

这一节不能只介绍 Image-Text Pair，因为现代多模态模型需要的数据远比简单图文配对复杂。

### 从图文配对到空间定位

图 4.4-3：全局图像描述与区域级图文对齐的区别。

![全局 Caption 与区域标注](images/region-caption.png)

同一张图像可以构造多种训练样本。

```
{
  "image": "car.jpg",
  "caption": "一辆红色汽车停在山间公路上",
  "regions": [
    {
      "bbox": [48, 310, 390, 490],
      "label": "红色汽车"
    }
  ],
  "qa": [
    {
      "question": "汽车是什么颜色？",
      "answer": "红色"
    }
  ]
}
```

这是教学用的统一样本格式，并非某个模型真实使用的 Schema。

建议通过这个例子解释：

Image-Text Pair 解决全局语义关联，Region-Text Pair 解决局部信息关联，Bounding Box 和 Mask 进一步建立空间对应关系，而 OCR、Document Layout 则要求保存文字、位置和阅读顺序。

### 动态分辨率与空间采样

不同图像的分辨率和长宽比差异很大。如果所有图像都缩放到相同大小，可能导致小字、局部目标和细粒度纹理信息丢失。

这里应该深入分析三种方式。

**固定分辨率**

统一尺寸，可能损失细节或改变比例。

**动态分辨率**

保留长宽比，允许可变视觉 Token 数。

**Tiling / Crop**

局部高分辨率，增加空间定位与数据组织复杂度。

图 4.4-4：图像空间采样的三种方式。

![固定分辨率、动态分辨率与 Tiling](images/spatial-sampling.png)

推荐结合 Qwen2.5-VL 的动态分辨率和动态 FPS 机制展开，这是有公开技术报告支持的代表性方案。

arXiv+1

#### 图像 Token Budget 仿真

#### 交互仿真 A：图像分辨率与视觉 Token 数量

![图像分辨率与视觉 Token Budget 仿真截图](images/image-lab.png)

图像宽度1024 px

图像高度1024 px

Patch Size

141632

空间 Merge 边长

1×12×24×4

未压缩 RGB8 容量

**3.15 MB**

视觉 Token 数量

**1,024**

简化 Patch + Spatial Merge 模型，假设通过 Padding 补齐尺寸，不包含特殊 Token。网格过大时采用缩略显示，不对应具体 Qwen 模型配置。

对应数学关系为：

\\[ N\_{\mathrm{vision}}= \left\lceil\frac{H}{pm}\right\rceil \left\lceil\frac{W}{pm}\right\rceil \\]

其中 \\(p\\) 是 Patch Size，\\(m\\) 是空间 Merge 边长。

这部分最终要建立图像分辨率、视觉信息保留和模型计算负载之间的联系。

### 交错文档数据

交错文档应该作为一个独立技术重点，而不能只用一句「图文混排」带过。

例如网页教程中的两张图片，可能分别对应不同的操作步骤。如果将整篇正文分别与每张图片进行配对，就可能破坏原本的局部语义关系。

**原始文档**

**保留阅读顺序的数据**

Text Segment 1

Image 1

Text Segment 2

Text Segment 3

Image 2

Text Segment 4

图 4.4-5：交错文档数据需要保留原始文档中图片和文本的相对顺序与局部关联。

![图文交错文档顺序](images/interleaved-document.png)

这里推荐重点研究 OBELICS 和 MINT-1T，而不是再重复 4.1 的 HTML、PDF 解析算法。

4.1 负责把文档解析出来，4.4 负责解释解析后的图文关系应该如何组织为多模态训练序列。

## 视频与时空数据

**核心问题：视频不是简单的多张图像，如何在有限的数据预算下保留运动、事件和时空信息？**

我认为视频数据应该是本节的重点之一，因为从图像发展到视频，数据工程的复杂度不仅增加了时间维度，还增加了运动连续性、事件关系和长程依赖。

### 视频数据的层次组成

图 4.4-6：Video、Shot、Clip 和 Frame 四个数据粒度。Clip 可以根据训练目标滑窗截取，并不一定与镜头边界完全一致。

![Video、Shot、Clip 和 Frame](images/video-granularity.png)

需要区分两个概念：

视频理解模型通常希望以较少的帧覆盖尽可能多的事件信息；视频生成模型则通常需要保留更连续的运动过程和更完整的时序细节。

因此，不能用完全相同的视频采样策略处理两类模型的数据。

| 数据特征 | 视频理解模型                    | 视频生成模型            |
| ---- | ------------------------- | ----------------- |
| 采样方式 | 稀疏或自适应采样                  | 相对连续的时空采样         |
| 时间覆盖 | 长视频、完整事件                  | 局部连续运动            |
| 主要信息 | 物体、事件、语义关系                | 外观、运动、变化过程        |
| 时间精度 | 事件级或秒级，依任务而定              | 通常需要更精细的帧间关系      |
| 数据表示 | Visual Tokens 等           | Video Latent 等    |
| 典型样本 | Video + Question + Answer | Condition + Video |

### 均匀采样与动态采样

假设有一段 10 秒视频，包含一个持续时间只有 0.5 秒的关键事件。

图 4.4-7：均匀采样可能遗漏短时事件，而自适应采样可以在候选关键事件附近增加采样密度。

![均匀采样与事件感知采样](images/event-sampling.png)

这里建议真正分析 Uniform Sampling、Motion-aware Sampling 和 Event-aware Sampling 的区别，以及动态采样可能产生的时间偏差。

关键不是简单追求更多帧，而是根据任务判断哪些信息必须保留。

例如，均匀周期采样间隔为 \\(\Delta t\\)，事件持续时间为 \\(d\\)，如果事件相位均匀随机，那么至少采到一次事件的概率可简化为：

\\[ P\_{\mathrm{hit}}=\min\left(1,\frac{d}{\Delta t}\right) \\]

这可以很好地解释低 FPS 视频理解为什么容易遗漏快速动作。

### 视频时空表示与数据规模

#### 交互仿真 B：视频数据采样与 Token Budget

![视频采样与 Token Budget 仿真截图](images/video-lab.png)

视频时长

**10 秒**

原始帧率

**24 FPS**

视频分辨率

360p720p1080p

训练采样帧率2 FPS

原始视频帧数

**240**

采样后帧数

**20**

原始 Decode RGB8 容量

**663.6 MB**

采样后 RGB8 容量

**55.3 MB**

保留的视频帧比例

**8.33%**

简化视觉 Token 数量（每帧独立编码）

**18,400 Tokens**

假设 Patch Size=16、Spatial Merge=2×2，Padding 补齐，无时间压缩。原始容量指 Decode后的 RGB8 数据，而非 MP4 文件大小。所有参数为教学假设。

对于视频生成模型，还需要介绍 Video VAE Latent 的数据表示。

假设时间压缩倍率为 \\(c_t\\)，空间压缩倍率为 \\(c_s\\)，Latent 通道数为 \\(C_z\\)，那么可以近似得到：

\\[ N_z= \left\lceil\frac{T}{c_t}\right\rceil \left\lceil\frac{H}{c_s}\right\rceil \left\lceil\frac{W}{c_s}\right\rceil \\]

\\[ S_z=N_z C_z b_z \\]

其中 \\(b_z\\) 是每个 Latent 元素的存储字节数。

实际视频 VAE 可能采用特殊的首帧处理及非均匀时间压缩规则，需要根据具体实现修正。

这一节推荐对比 Qwen-VL 视频理解和 Wan 视频生成的数据表示。Wan 的公开技术报告涵盖文本生成视频、图像生成视频及指令式视频编辑等多个任务，适合用于分析同一种媒体如何服务不同学习目标。

arXiv+1

## 音频与音乐数据

**核心问题：如何从连续的声学信号中提取语言、声音、节奏和音乐结构？**

这里不应该只介绍语音识别的数据，因为音乐生成、音效生成和语音生成所需要的数据关系并不相同。

### 音频数据的组成

图 4.4-8：音频从原始波形到时频表示，再到多码本 Codec Tokens 的示意。不同模型也可以直接使用连续音频特征。

![波形、频谱与 Codec Tokens](images/audio-representations.png)

这里需要计算音频数据规模：

\\[ S\_{\mathrm{PCM}}=T f_s C b \\]

其中 \\(f_s\\) 为采样率，\\(C\\) 为声道数，\\(b\\) 为每个采样值的字节数。

例如，同样是一小时未压缩音频：

| 音频规格                | 数据量        |
| ------------------- | ---------- |
| 16 kHz、单声道、16-bit   | 115.2 MB   |
| 24 kHz、单声道、16-bit   | 172.8 MB   |
| 44.1 kHz、双声道、16-bit | 635.04 MB  |
| 48 kHz、双声道、24-bit   | 1,036.8 MB |

接下来介绍音频采样率、时间窗口、频谱帧数和 Codec Token Rate 的关系，不需要重复 1.9 中音频编码器的网络结构。

### 语音数据与音乐数据的区别

**语音数据：语言内容与时间对齐**

**音乐数据：多层时序结构**

图 4.4-9：语音数据关注语言与时间对应，而完整歌曲还具有曲式、歌词、节拍、和弦及音轨结构。均为教学示意。

![语音对齐与歌曲多轨数据](images/speech-song.png)

我建议将完整歌曲作为贯穿案例，给出下面这样的结构化样本。

```
{
  "audio": "song.wav",
  "duration": 180.0,
  "sample_rate": 48000,
  "bpm": 120,
  "key": "C major",
  "structure": [
    {
      "type": "intro",
      "start": 0.0,
      "end": 16.0
    },
    {
      "type": "verse",
      "start": 16.0,
      "end": 48.0,
      "lyrics": "..."
    },
    {
      "type": "chorus",
      "start": 48.0,
      "end": 80.0,
      "lyrics": "..."
    }
  ],
  "description": {
    "genre": "pop",
    "instruments": ["piano", "guitar", "drums"],
    "mood": "relaxed"
  }
}
```

该格式为教学设计，不是实际项目的原始 Schema。

建议重点研究腾讯 SongPrep。该项目提供完整歌曲的曲式解析、歌词转录和时间戳预测，是一个非常适合本节的真实工程案例。

GitHub+1

然后用 MusicGen、SongGen、YuE、ACE-Step 等生成模型补充说明不同的训练样本组织方式，而不是深入介绍它们的生成网络。

## 跨模态对齐与生成数据构造

**核心问题：多模态数据的价值不仅来自不同模态本身，更来自这些模态之间正确的关系。**

我认为这一部分是整篇文章最重要的统一理论。

### 四种不同的跨模态对齐

**语义对齐**

Semantic Alignment：文本是否描述了正确的内容？

**空间对齐**

Spatial Alignment：文字对应图像中的哪个区域？

**时间对齐**

Temporal Alignment：声音、动作与描述是否发生在相同时间？

**动作与状态关联**

Action–Outcome Alignment：观测变化是否与所记录动作一致？

图 4.4-10：从静态语义关联发展到时空关联与动作结果关联。动作相关性本身不等于已经建立严格的因果关系。

![语义、空间、时间及动作结果对齐](images/alignment-types.png)

这四种关系应该成为多模态数据工程的统一认知。

例如，CLIP 可以计算全局图文语义相似度：

\\[ q\_{\mathrm{semantic}}= \frac{f_I(I)^\top f_T(c)} {\\|f_I(I)\\|\\|f_T(c)\\|} \\]

但是即使两条 Caption 与同一张图像都具有较高的语义相似度，它们也可能在目标数量、颜色、位置和动作方向上存在错误。

因此，多模态质量评价不能只依赖一个 Embedding 相似度，而需要根据学习任务检查具体的对应关系。

### 从理解数据到生成与编辑数据

同一张图片可以被组织成理解、生成、编辑和可控生成等多类样本。

图 4.4-11：不同多模态任务所需要的输入、条件与预测目标。

![多模态学习任务的输入与目标](images/learning-targets.png)

建议重点展开图像编辑，因为它能够很好地解释多模态数据中不仅存在对齐约束，还存在保持与变化的约束。

例如，将红色汽车改为蓝色汽车。

图 4.4-12：图像编辑训练样本的条件、目标及保持关系。

![图像编辑的条件与保持关系](images/edit-preservation.png)

训练数据可以表示为：

\\[ \mathcal D\_{\mathrm{edit}} =\\{(I_s,e,I_t,M)\\} \\]

其中 \\(I_s\\) 是原始图像，\\(e\\) 是编辑指令，\\(I_t\\) 是目标图像，\\(M\\) 是可选的编辑区域 Mask。

对于只要求局部编辑、图像严格配准的任务，可以使用非编辑区域差异作为基础验证指标：

\\[ E\_{\mathrm{preserve}}= \frac{\sum(1-M)\odot|I_s-I_t|} {\sum(1-M)+\epsilon} \\]

实际应用还可以使用感知特征相似度，因为某些合理的编辑也会引入局部光照和阴影变化。

推荐参考 Qwen-Image、Qwen-Image-2.0、ImgEdit、Step1X-Edit 等技术路线。2026 年的 Qwen-Image-2.0 技术报告也可以作为更新后的参考材料。

arXiv+1

这里必须控制和 4.3 的边界：

- 4.3 介绍如何利用 Teacher 和 Generator 生产合成样本。
- 4.4 介绍合成样本应该具有什么数据组成，以及如何验证不同模态之间的关系。

### 原生全模态数据流

这是我建议增加的新技术重点。

随着 Omni 模型的发展，数据不再只是把一张图片放到一段文本前面，而是可以包含持续的视频、声音、文本输入以及交错的响应输出。

图 4.4-13：原生全模态交互数据流。不同输入模态具有不同的数据频率，但需要保留共享的时间关系。

![原生全模态交互的数据流](images/omni-timeline.png)

建议进一步讨论：

- 视频帧、Audio Chunk 和文本 Segment 的时间对应。
- 多模态输入与输出交错的数据格式。
- 多轮对话中持续的视觉与声学上下文。
- 流式语音交互中的轮次边界、打断、响应和重叠语音。

Qwen2.5-Omni 已经提供了音视频 Token 按时间对齐进行交错组织的实现，可以作为这一部分的代表性公开案例。

arXiv+1

这部分在 1.9 讲模型如何处理全模态数据，在 4.4 则讲训练数据本身如何形成连续、同步的多模态信息流。

## 物理世界与具身数据

**核心问题：如何从对世界的被动观察，发展到对世界状态、动作和未来变化的学习？**

### 从视频数据到 Observation-Action Trajectory

图 4.4-14：机器人观测、状态与动作组成完整的训练轨迹，而不是相互独立的视频帧。

![机器人观察、状态与动作序列](images/robot-trajectory.png)

一个通用 Episode 可以表示为：

\\[ \mathcal E= \left\\{ (o_t,s_t,a_t,r_t,o\_{t+1}) \right\\}\_{t=0}^{T-1} \\]

其中：

- \\(o_t\\)：当前视觉、深度、触觉等观测。
- \\(s_t\\)：机器人位置、关节角、速度等可记录状态。
- \\(a_t\\)：执行的动作。
- \\(r_t\\)：可选奖励或任务反馈。
- \\(o\_{t+1}\\)：下一时刻观测。

这里要明确，不同任务需要不同的数据组成。

| 模型任务     | 输入条件                      | 学习目标                       |
| -------- | ------------------------- | -------------------------- |
| 被动世界预测   | 历史观测                      | 未来观测                       |
| 动作条件世界模型 | 历史观测、动作                   | 未来状态或观测                    |
| VLA      | 图像、语言、当前状态                | 下一步动作或动作序列                 |
| 行为克隆     | Observation、State         | Human Demonstration Action |
| 具身强化学习   | Observation、Action、Reward | 策略或价值相关监督信号                |

世界模型不一定都需要动作标签，但是动作条件世界模型和具身控制模型对于动作及状态对应关系有更严格的要求。

### 物理世界数据如何获得？

[What is an Aloha Machine Learning Research Kit?](https://images.openai.com/static-rsc-4/_eiJFIpcrv8z-lpBoo6hztUEOLNBM-rCWBxgNH9G3dZ1KpwrhdrRSzILGUSFq2jUykYaWdjTHNthgueedBW8HUiJLVxKd1H5kz8TKF3C_bIuJ5nV8H_edEQc3CCCedPfGh-i1oxuuJXv4g4Qwnlg1fdiYvLpb_wBb14_R5gAeyk?purpose=inline)

**Teleoperation**

人类遥操作产生真实机器人观测与动作。

[Isaac Sim - Robotics Simulation and Synthetic Data Generation | NVIDIA Developer](https://images.openai.com/static-rsc-4/mLKeKqnHKV60wwmd5b_01iu4f5_ULZzCF9_KhpeFXapw5ileDs9PUQFnkhy3aMBCiYs8k_9GSZCVp1v-AYGdSDF7nWVs8KLkoLMSGzRZrivM9EzUEXlvdXu5yZS7l15U0V7DAPvSbwup1iUek-OHWSZcy5-0y3pobb6e5enWxyU?purpose=inline)

**Simulation**

通过仿真获得深度、分割、状态和动作等结构化数据。

[Multi-Task Robotic Reinforcement Learning at Scale](https://images.openai.com/static-rsc-4/wd80tWPJgnAjiM-lFlcKwVM8s1U5k0mm4-QHaLNcpHMztMaMTRdNCkMMghVliaGPA7S9v9W-FHZEQz88vlOYxC2RAGSJYUh5MJBZAQbAygSOR8ootnTJzkwTf310PbqMJXFW4A60yEQVsbuM3RgBjTlrds56CMDw2PafB_ljYMA?purpose=inline)

**自主采集**

机器人自主执行任务，记录成功与失败经验。

这一部分需要深入比较三种数据来源，而不仅仅介绍概念。

| 特征     | 遥操作     | 仿真              | 自主采集      |
| ------ | ------- | --------------- | --------- |
| 物理真实性  | 高       | 依赖仿真精度          | 高         |
| 数据规模化  | 受人力限制   | 易于并行扩展          | 受设备与任务限制  |
| 标签完整性  | 取决于传感器  | 通常较完整           | 取决于记录系统   |
| 主要偏差   | 人类操作习惯  | Sim-to-Real Gap | 策略分布偏差    |
| 数据构造重点 | 示范轨迹与同步 | 环境随机化、状态记录      | 任务结果与异常轨迹 |

参考 Open X-Embodiment 和 LeRobot 等公开项目，研究如何统一不同机器人、不同任务和不同传感器的数据格式。

robotic-transformer-x.github.io+1

### 多传感器时间同步

这一部分具有非常强的系统工程价值，应该重点写。

假设一台机器人包含如下数据源：

图 4.4-15：不同采样率的多传感器数据。构建训练样本时需要明确时间基准、动作生效区间和同步策略。

![不同采样率的多传感器数据](images/sensor-clock.png)

如何从这些不同频率的数据中构造一致的 Observation-Action 样本？

不同数据可以采用不同的时间处理方式，例如相机最近邻匹配、机器人状态插值、动作零阶保持、力传感器窗口聚合，同时保留原始时间戳和有效性标记。

建议给出最简单的时间同步误差计算：

\\[ \Delta x=v\Delta t \\]

#### 交互仿真 C：机器人时间同步误差

机械臂运动速度

**0.9 m/s**

观测和动作时间偏差

**40 ms**

观测位置

动作对应位置

由时间同步偏差引起的位置误差

**36.0 mm**

匀速直线运动假设下的数学仿真。实际系统还需要考虑加速度、旋转、控制延迟和传感器时钟漂移。

这个例子可以清晰地说明：视频画面质量高，并不代表它就是高质量的具身智能数据。

### 空间坐标与多视角数据

除了时间同步，世界模型、自动驾驶和具身智能还需要空间坐标一致性。

图 4.4-16：多个相机观测同一个物理目标，需要结合相机标定及坐标变换组织数据。

![多视角相机与世界坐标系](images/camera-frames.png)

这里应该介绍 RGB、Depth、Point Cloud、Camera Pose、Camera Intrinsics、Extrinsics、Robot Base Coordinate 等数据的组成，并给出坐标转换的基本表达。

例如，约定 \\(T\_{WC}\\) 将相机坐标转换为世界坐标：

\\[ \begin{bmatrix}p_W\\\1\end{bmatrix} = T\_{WC} \begin{bmatrix}p_C\\\1\end{bmatrix} \\]

重点是解释为什么这些参数需要保存在数据集里面，而不是深入推导三维视觉模型。

### 物理世界的合成数据

最后以真实数据、仿真数据和生成式世界模型的数据闭环结束全文。

图 4.4-17：真实数据、仿真数据与生成式世界模型相结合的数据构造框架。

![真实、仿真与世界模型数据生成](images/world-generation.png)

推荐重点研究 NVIDIA Cosmos。

Cosmos-Predict2.5 的公开报告介绍了约 2 亿段经过整理的预训练视频片段，并提供面向机器人动作条件预测的模型。Cosmos-Transfer2.5 则支持使用 Depth、Segmentation、Edge 等控制信号生成视觉场景，这些信号可以来自仿真或真实视频。

Cosmos Lab+1

这个技术方向很好地说明了多模态数据从互联网数据向物理世界数据发展的趋势。

但是必须明确：生成的视频具有较好的视觉真实性，并不等于它具有正确的物理动力学或者可以直接作为机器人控制的监督信号。需要单独验证几何、动作和状态一致性。

## 整篇文章的贯穿案例设计

与 4.1 不同，我不建议强行使用 LLMSys-50B Dense 和 LLMSys-500B-A40 MoE 解释所有生成式模型的数据。

这两个模型可以作为多模态理解侧的系统案例，但它们不能直接代表视频 VAE、音乐 Codec 或具身控制模型。

建议采用两组贯穿场景。

[Singer-songwriter Paula Mattheus for Seat :: Behance](https://images.openai.com/static-rsc-4/ySJ615Cj8Ih2lEqyT97c19ZESrxT1SGwTvZE-DoeJQm5wnGFXCBGYVxTcEMOzc9yfJ_GhrHM_P19q-fEoDxGxVR3JUCBUKTh2-W7niL6sTNYGzRhleVTQegWB1AGSMzWEHDIokAIZXeyCF6WDSZKexpguPxWaBTREoHI4aulif8?purpose=inline)

**案例 A：数字内容数据**

从一张图像、一段带声音的视频和对应描述出发，构造图文理解、图像生成、图像编辑、视频生成、语音及音乐数据。

贯穿第 1–5 小节。

[ICML Poster Pre-training Auto-regressive Robotic Models with 4D Representations](https://images.openai.com/static-rsc-4/xLojvoWT3LWSJNXAyYIb6NNOz1-n2eqlfe2BbK7rC3cENlNAmykZNjHy6Il9mXaZlLPQvtI1a0aSggTkAI_tjWvTeBRwHkBTkC_yV8dUj2fQeSVpdwz6i_uGZ3hj4UdLV_ZwgciiiThHTOd_zyLJLyIQwvhRKHYAwZgyyC1TLiM?purpose=inline)

**案例 B：物理世界数据**

从机器人抓取红色方块的过程出发，构造多视角图像、视频、空间坐标、传感器状态、动作及仿真数据。

贯穿第 5–6 小节。

模型侧则统一计算五个指标：

| 系统指标             | 计算内容                   |
| ---------------- | ---------------------- |
| Raw Data Size    | 未压缩数据容量                |
| Sampling Ratio   | 时空采样后的数据保留比例           |
| Encoded Size     | 编码后的 Token 或 Latent 规模 |
| Alignment Error  | 时间、空间及任务对应误差           |
| Sample Structure | 输入、条件、目标与监督信号组成        |

这样才能在不强行统一模型架构的情况下，建立统一的数据工程数学认知。

## 与其他章节的边界

| 章节               | 应该负责的内容                     | 4.4 不重复展开                |
| ---------------- | --------------------------- | ------------------------ |
| 1.2 Tokenization | Tokenizer、位置编码              | 编码器算法原理                  |
| 1.9 多模态大模型       | 多模态架构、融合与理解                 | Encoder、Projector、Fusion |
| 1.11 世界模型与具身智能   | 世界预测、决策与动作模型                | 世界模型架构与学习机制              |
| 4.1 数据流水线        | 清洗、去重、AI 评分、Agent           | 通用数据处理算子                 |
| 4.2 数据配比与组织      | Sampling、Mixing、Packing     | 数据集之间的训练采样策略             |
| 4.3 数据蒸馏         | Teacher、Generator、Verifier  | 教师能力迁移与合成方法              |
| **4.4 多模态数据**    | **数据组成、数据流、时空采样、对齐、任务样本构造** | —                        |
| 11.10 多模态与新型模型训练 | 多模态训练目标与计算执行                | Loss、分布式训练与优化            |

这里尤其需要区别两种 Sampling：

4.2 的 Sampling 是从整个数据集中决定选取哪些训练样本；4.4 的 Sampling 是从一张图像、一段视频、一段声音或者一条轨迹内部，决定保留哪些空间及时间信息。

两者并不重复。

## REFERENCE 资料与阅读定位

- **开源项目** [MINT-1T](<https://github.com/mlfoundations/MINT-1T?utm_source=chatgpt.com>) — 原文对应：交错图文文档、海量图文序列。MINT-1T 文本规模。Text Tokens。MINT-1T 图像规模。

- **原始论文** [Qwen2.5-VL](<https://arxiv.org/abs/2502.13923?utm_source=chatgpt.com>) — 原文对应：动态分辨率、动态 FPS、时间定位。

- **原始论文** [Qwen2.5-Omni](<https://arxiv.org/abs/2503.20215?utm_source=chatgpt.com>) — 原文对应：音视频时间对齐、原生全模态数据流。

- **原始论文** [Qwen-Image-2.0](<https://arxiv.org/abs/2605.10730?utm_source=chatgpt.com>) — 原文对应：图像生成、编辑与多任务数据。

- **原始论文** [Wan](<https://arxiv.org/abs/2503.20314?utm_source=chatgpt.com>) — 原文对应：视频生成、图生视频与视频编辑。

- **开源项目** [SongPrep](<https://github.com/tencent-ailab/songprep?utm_source=chatgpt.com>) — 原文对应：完整歌曲的曲式、歌词和时间戳。

- **技术资料** [Open X-Embodiment](<https://robotic-transformer-x.github.io/?utm_source=chatgpt.com>) — 原文对应：跨机器人轨迹数据。

- **官方文档** [LeRobotDataset v3](<https://huggingface.co/docs/lerobot/main/lerobot-dataset-v3?utm_source=chatgpt.com>) — 原文对应：Episode、传感器数据、视频及索引。

- **官方技术资料** [Cosmos-Predict2.5](<https://research.nvidia.com/labs/cosmos-lab/cosmos-predict2.5/?utm_source=chatgpt.com>) — 原文对应：物理世界视频与动作条件数据。Cosmos-Predict2.5。

- **官方技术资料** [Cosmos-Transfer2.5](<https://research.nvidia.com/labs/cosmos-lab/cosmos-transfer2.5/?utm_source=chatgpt.com>) — 原文对应：仿真条件与多模态可控合成。

- **原始论文** [Laurençon 等，OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents（NeurIPS 2023）](<https://arxiv.org/html/2306.16527>) — §3.2–3.4，重点看 Node-level Image Filtering 和 Document-level Filtering。查网页解析、互文图文顺序、文档与图像过滤，以及图像与文本的匹配粒度。

- **原始论文** [Bain 等，Frozen in Time: A Joint Video and Image Encoder for End-to-End Retrieval（ICCV 2021）](<https://arxiv.org/pdf/2104.00650#page=9>) — 附录的 Datasets 段及 WebVid-2M 介绍。定位 WebVid-2M 数据来源、视频与弱文本配对及抽帧设置，区分数据对齐质量和模型训练采样。

- **官方数据文档** [Hugging Face LeRobot，LeRobotDataset v3.0](<https://huggingface.co/docs/lerobot/lerobot-dataset-v3>) — 「Format design」与「Directory layout (simplified)」。按 Features、File Structure 与读写示例定位帧、视频、观测、动作与 Episode 的索引关系。LeRobotDataset v3。Episode-aware。统一组织多摄像头视频与传感器运动信号。

- **原始论文** [Walke 等，BridgeData V2: A Dataset for Robot Learning at Scale（CoRL 2023）](<https://arxiv.org/html/2308.12952>) — 数据采集方法与遥操作来源。查机器人轨迹、遥操作及任务覆盖，核对观测和动作记录在同一轨迹的组织方式。

- **原文图源** [What is an Aloha Machine Learning Research Kit?](<https://images.openai.com/static-rsc-4/_eiJFIpcrv8z-lpBoo6hztUEOLNBM-rCWBxgNH9G3dZ1KpwrhdrRSzILGUSFq2jUykYaWdjTHNthgueedBW8HUiJLVxKd1H5kz8TKF3C_bIuJ5nV8H_edEQc3CCCedPfGh-i1oxuuJXv4g4Qwnlg1fdiYvLpb_wBb14_R5gAeyk?purpose=inline>) — 原文「物理世界数据如何获得？」中的图源或展示入口。

- **原文图源** [Isaac Sim - Robotics Simulation and Synthetic Data Generation | NVIDIA Developer](<https://images.openai.com/static-rsc-4/mLKeKqnHKV60wwmd5b_01iu4f5_ULZzCF9_KhpeFXapw5ileDs9PUQFnkhy3aMBCiYs8k_9GSZCVp1v-AYGdSDF7nWVs8KLkoLMSGzRZrivM9EzUEXlvdXu5yZS7l15U0V7DAPvSbwup1iUek-OHWSZcy5-0y3pobb6e5enWxyU?purpose=inline>) — 原文「物理世界数据如何获得？」中的图源或展示入口。

- **原文图源** [Multi-Task Robotic Reinforcement Learning at Scale](<https://images.openai.com/static-rsc-4/wd80tWPJgnAjiM-lFlcKwVM8s1U5k0mm4-QHaLNcpHMztMaMTRdNCkMMghVliaGPA7S9v9W-FHZEQz88vlOYxC2RAGSJYUh5MJBZAQbAygSOR8ootnTJzkwTf310PbqMJXFW4A60yEQVsbuM3RgBjTlrds56CMDw2PafB_ljYMA?purpose=inline>) — 原文「物理世界数据如何获得？」中的图源或展示入口。

- **原文图源** [Singer-songwriter Paula Mattheus for Seat :: Behance](<https://images.openai.com/static-rsc-4/ySJ615Cj8Ih2lEqyT97c19ZESrxT1SGwTvZE-DoeJQm5wnGFXCBGYVxTcEMOzc9yfJ_GhrHM_P19q-fEoDxGxVR3JUCBUKTh2-W7niL6sTNYGzRhleVTQegWB1AGSMzWEHDIokAIZXeyCF6WDSZKexpguPxWaBTREoHI4aulif8?purpose=inline>) — 原文「整篇文章的贯穿案例设计」中的图源或展示入口。

- **原文图源** [ICML Poster Pre-training Auto-regressive Robotic Models with 4D Representations](<https://images.openai.com/static-rsc-4/xLojvoWT3LWSJNXAyYIb6NNOz1-n2eqlfe2BbK7rC3cENlNAmykZNjHy6Il9mXaZlLPQvtI1a0aSggTkAI_tjWvTeBRwHkBTkC_yV8dUj2fQeSVpdwz6i_uGZ3hj4UdLV_ZwgciiiThHTOd_zyLJLyIQwvhRKHYAwZgyyC1TLiM?purpose=inline>) — 原文「整篇文章的贯穿案例设计」中的图源或展示入口。

- **编写说明** [选材与写作说明](#目录大纲) — 这次建议围绕具体数据格式、数据构造方法和工程实现选择核心参考资料，而不是依据模型排行榜选择模型。 数据规模及技术特点来自项目公开资料，不代表不同数据集之间可以直接比较。 这些项目比单纯罗列各类多模态数据集更加有参考价值，因为它们覆盖了从互联网图文数据、视频数据到物理世界轨迹数据的不同组织方式。

- **编写说明** [图表与引用说明](#目录大纲) — 其中，有三个公开项目尤其值得在正文中引用实际的数据规模和实现方式。

## 本节配图来源与复算入口

上文图 4.4-1 至 4.4-17 依作者提供的机制示意重绘。各图的 PNG 与同名 Draw.io 源稿位于 images/，图中的场景、轨迹、色块和波形均为可编辑的教学示意。数据组成图与学习关系图按本篇图例绘制，曲式、码本与传感器时间轴用于说明结构，未使用论文实测波形。图像和视频实验的静态视图取自本节交互页的默认状态。采样曲线按输入参数实时计算，同步实验沿用上述 0.9 m/s 与 40 ms 的算例。

[图像预算](images/sampling-lab.html?mode=image) · [视频预算](images/sampling-lab.html?mode=video) · [同步误差](images/sampling-lab.html?mode=robot) · [计算函数与边界断言](images/sampling-model.js) · [样本与公式复算](images/verify-samples.py)

[多图输入](images/quality-lab.html?mode=load) · [短时事件](images/quality-lab.html?mode=hit) · [同预算采样](images/quality-lab.html?mode=budget) · [时间偏差](images/quality-lab.html?mode=iou)

[读取三类记录](images/read-records.py) 锁定 Python 依赖、数据快照和媒体校验值。OBELICS 默认训练集第 0 分片的行 409 取自 Green Car Reports，记录两张图的 URL 和三段原文，按原序交给 Qwen2.5-VL Processor。音频取 whisper.cpp 的 jfk.wav。PushT 使用 v3 的 MP4、Parquet 和任务元数据，窗口检查覆盖第 0、100、158、160 步。[逐帧实验](images/pusht-events.py) 独立读取全部 206 条轨迹，状态只用于评测，输出[原始计数](images/pusht-counts.js)，由[曲线代码](images/quality-lab.js)计算比率。环境与复算命令在各脚本开头。

作者示例的四张可编辑图稿分别为[数据组成](images/training-corpus.drawio)、[码本排列](images/codec-order.drawio)、[交互时钟](images/stream-turns.drawio)和[轨迹窗口](images/episode-window.drawio)。在原有要素上补充动作轨迹、延迟交错、播放尾段与秒刻度。轨迹图直接嵌入 [LeRobot PushT](https://huggingface.co/datasets/lerobot/pusht) 第 0 条轨迹第 97 至 104 帧，状态坐标取整，数据集卡标注 MIT。短事件、时间偏移两张示例由实时计算生成。

### 第三方原图与指定素材的去向

以下图像用于本节相邻段落的技术讲解。论文单图保留作者图中的面板、标记与图例，书页图号由 Quarto 生成。独立素材和组图均存于本节 images/。论文页面的许可与模型权重、代码、数据集的许可分别核对。

| 交付图 | 原始出处与版本 | 使用内容与处理 |
|---|---|---|
| [查看图](images/qwen-vl-architecture.jpg) | [Bai 等，Qwen2.5-VL v1 图 1](https://arxiv.org/html/2502.13923v1#S2.F1) | 使用原 JPEG，核对输入尺寸、FPS 和解码器位置数 |
| [查看图](images/mint-documents.png) | [Awadalla 等，MINT-1T v5 图 2](https://arxiv.org/html/2406.11271v5#S0.F2) | 三个来源的样本是作者原有组图，保留全幅；论文标注 CC BY 4.0 |
| [查看图](images/wan-video-vae.png) | [Wan 团队，Wan v2 图 5](https://arxiv.org/html/2503.20314v2#S4.F5) | 使用原 PNG，保留首帧和 Latent 形状 |
| [查看图](images/songprep-structure.png) | [Tan 等，SongPrep v1 图 1](https://arxiv.org/html/2509.17404v1#S1.F1) | 使用原 PNG，保留流水线、E2E 和共同的输出格式 |
| [查看图](images/qwen-edit-examples.png) | [Qwen 团队，Qwen-Image-2.0 v1 图 4](https://arxiv.org/html/2605.10730v1#S0.F4) | 保留完整编辑展示，论文标注 CC BY 4.0 |
| [查看图](images/qwen-omni-time.png) | [Xu 等，Qwen2.5-Omni v1 图 3](https://arxiv.org/html/2503.20215v1#S2.F3) | 保留三轴坐标和原有时间括号，论文标注 CC BY 4.0 |
| [查看图](images/arm4r-camera-setup.jpg) | [Niu 等，ARM4R，附录 F 图 8](https://arxiv.org/html/2502.13142) | 沿用 Reference 给定的设备照片，保留 left camera 和 right camera 原始标注 |
| [查看图](images/lerobot-shards.png) | [Hugging Face，LeRobotDataset v3.0 / Format design](https://huggingface.co/docs/lerobot/lerobot-dataset-v3#format-design) | 按官方文档图像路径从同一公开 documentation-images 数据集镜像获取，保留完整目录树 |
| [查看图](images/cosmos-depth-pair.png) | [NVIDIA，Cosmos-Transfer2.5 / Depth](https://research.nvidia.com/labs/cosmos-lab/cosmos-transfer2.5/) | 取官方 Depth input 和 Depth output 两个 GIF 各自的首帧；同一 Draw.io 画布等比例并列，增加分图标签 |
| [查看图](images/onevision-mixture.png) | [Li 等，LLaVA-OneVision v3 图 5](https://arxiv.org/html/2408.03326v3#S4.F5) | 采用独立发布的左侧完整分布图 ov_stage_pie.png，右侧为论文另排的统计表。[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| [查看图](images/imgedit-comparison.png) | [Ye 等，ImgEdit v1 图 6](https://arxiv.org/html/2505.20275v1#S5.F6) | 完整保留原图的源图、指令、模型列及全部对照行。CC BY 4.0 |
| [查看图](images/qwen3-omni.png) | [Qwen 团队，Qwen3-Omni v1 图 2](https://arxiv.org/html/2509.17765v1#S2.F2) | 全图，右上角展示 0 至 15 号码本与流式解码。CC BY 4.0 |
| [查看图](images/droid-interactions.png) | [Khazatsky 等，DROID 官方项目](https://droid-dataset.github.io/) | [原始交互点图](https://droid-dataset.github.io/figures/droid_interaction_points.png)，保留四组相对基座的点云。项目页面未列出此图的单独许可 |
| [查看图](images/egoverse-capture.jpg) | [EgoVerse 团队，v2 图 2](https://arxiv.org/html/2604.07607v2#S3.F2) | 完整保留采集装置与三维标注。页面标注 arXiv 非独占分发许可，未确认独立转载许可 |
| [采集现场组图](images/robot-acquisition-originals.png) | 上文 Reference 的 ALOHA、Isaac Sim、MT-Opt 三个原文图源 | 依次为 Trossen Robotics 设备照片、NVIDIA Developer 仿真画面、Google Robotics 现场照片。直接采用给定图源，等比例并排，加分图标签 |

摄影参考取自 Markus Henttonen 的 [Paula Mattheus for Seat 原作页](https://www.behance.net/gallery/160486105/Singer-songwriter-Paula-Mattheus-for-Seat)。该作品标注 © All Rights Reserved 并要求显式许可，正文采用作品链接讨论静态画面的标注边界。未把作品集照片纳入本地图片包。

[CC BY 4.0 许可正文](https://creativecommons.org/licenses/by/4.0/) 适用于上表明确标注该许可的论文。其他原图保留原作者权利，本节的就地署名和技术评论不改变原图许可。
