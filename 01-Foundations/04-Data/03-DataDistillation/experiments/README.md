# GPU 编程助手实验

在本节目录运行以下命令。Python 3 标准库即可执行。首次运行会生成与本目录相同的 JSONL 和 CSV；使用 `--out /tmp/warp-run` 可复算到新目录。

~~~bash
python3 scripts/run_synthesis.py --out /tmp/warp-run
diff experiments/metrics.csv /tmp/warp-run/metrics.csv
python3 -c 'import json; print(json.load(open("/tmp/warp-run/rounds.json")))'
~~~

`configs/synthesis.json` 固定字节、线程、步长与按绝对首地址隔离的 train、diagnostic、release 参数组合。A–D 共用 25 道题；每题最多发布一个答案。A、B 先选首答，程序仅作事后审计；C 先验算再发布；D 顺序尝试三种近似规则，全失败时改用合并区间的教师。calls 是规则求值次数。E 单列在 rounds.json，学生按监督标签在四条候选规则中最小化错误数，同分取序号小的规则。该教学模型已知正确解法属于假设空间，只测规则选择与数据路径。所有操作在 CPU 执行。

按 sample_tasks → candidates → verified 查看第二轮任务、候选以及两轮累计的监督集。diagnostic_failures 保存第一轮的能力诊断失败题。sample_trajectories 来自重置的环境，记录一次工具调用和奖励。sft 导出成功对话和工具定义；rl_tasks 导出可重置任务。node_logs 和 node_sft 对应同一轨迹中单个工具选择节点。release 样本只参与最终比较。

在全书仓库内运行 `python3 scripts/build_cost.py` 可调用全书算量模型再生 images/cost-profile.js。GPU·s 是书页中按假设服务速率折算的资源需求。另用 `python3 scripts/export_r1_row.py --out /tmp/r1-sft.jsonl` 从公开数据服务导出正文引用的真实 OpenR1 样本（首次需要联网）。
