# 5.5 大模型测评实验

在本目录运行。验证环境为 Python 3.13，使用 Inspect AI 的本地 mockllm 与固定预测，无需模型密钥。首次安装需要联网。除最后的 Node.js 校验外，复算均由 Python 完成。

~~~bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_eval.py
python scripts/compare_checkpoints.py
python scripts/simulate_eval_scheduler.py
python scripts/plot_eval_results.py
python scripts/check_sampling.py
python scripts/test_eval.py
node images/verify-labs.cjs
~~~

- 在 configs/eval_suite.yaml 选择两个版本、任务和预测。data 中的 JSONL 是手工构造的退款案例。金额单位为分，未授权请求必须输出 DENY。任务按 ID 严格配对，缺失、重复或答案键不同均报错。
- results/scores.jsonl 逐题记录动作、目标、得分、失败类别、词法 token 数和 Inspect 样本耗时。每个英文单词、整数或独立标点算一个 token。results/run.json 保存输入与脚本摘要和逐版本墙钟秒数。计时与机器和缓存有关。运行后可执行 `inspect view --log-dir .inspect/55` 查看本地日志。原始日志可能包含本机路径，下载包只含提取后的记录。
- configs/release_gate.yaml 控制门槛和重采样。results/comparison.json 和 paired.svg 展示 16 个配对差值的均值、双侧 95% 百分位区间和权限门槛。示例应拒绝候选。独立题设用于演示，实际有共享来源时应按簇重采样。test_eval.py 对原始教学配置断言，改参数后要相应修改预期值。
- results/scheduler.json 与 images/scheduler-data.js 由同一脚本写入。单位时间等于两份权重的到达间隔，容量以百万生成 token 计。每个周期末全量，第 100 份强制全量。额外告警仅计算期望量，不进入 FIFO。data/olmo3.csv 来自 [Olmo 3 v1 表 13](https://arxiv.org/html/2512.13961v1#S3.T13)，曲线只连接三个公开工作点。
- results/sampling.json 枚举列车视频的采样起点。复算直接读取包内的 40 帧标准片段。人工窗口按第 25 至 27 帧标记，时基 4 FPS，从零计数。改变标注会改变覆盖率。固定输入消融没有调用多模态模型。
- [Frank Vincentz 的车站实拍](https://commons.wikimedia.org/wiki/File:Wuppertal_Oberbarmen_-_Berliner_Platz_-_Schwebebahn_station_Oberbarmen_%28mT%29_04_ies.ogv)截取第 17 至 27 秒并降采样，节选及其派生素材按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 发布。

## 从上游素材重新制备

这一可选步骤用于仓库中的媒体更新。将以下源文件置于同一目录，运行 `python scripts/prepare_media.py 源文件目录`。程序将覆盖本节同名派生媒体。WorldScore 原片按作者仓库版本放在 images/worldscore.mp4，许可全文为 images/worldscore-LICENSE.txt。

| 源文件名 | 作者、来源及许可 |
| --- | --- |
| train.ogv | 上述 Frank Vincentz 原片 |
| rock.mp4 | Bansal 等，[VideoPhy-2 Wan2.1](https://videophy2.github.io/videos/wan_bad/A_small_rock_tumbles_down_a_steep,_rocky_hillside,_displacing_soil_and_small_stones.mp4)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| leaves.mp4 | Bansal 等，[VideoPhy-2 Hunyuan](https://videophy2.github.io/videos/hunyuan/A_leaf_blower_is_pointed_at_a_patch_of_leaves_on_a_lawn.mp4)，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| images/worldscore.mp4 | Haoyi Duan，[WorldScore Overview](https://github.com/haoyi-duan/WorldScore/blob/096c75fc4ada9c7d92e03140c3c1f0c8f383b61f/assets/overview.mp4)，MIT |

VideoPhy-2 节选及帧条均按原网站许可发布。WorldScore 取第 15 秒。完整仓库另有 images/reproduce.py，依赖全书模型配置和 FLOPs 估算器。下载包内的 JavaScript 验证只使用已经导出的数据。
