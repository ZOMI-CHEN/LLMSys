# 6.3 实验复算

在 LLMSys 工作树的本目录使用 Python 3.9+ 与 Node.js 18+。无需安装第三方包。

```bash
python3 simulate.py --check
node check.js
```

去掉 `--check` 可以用当前冻结配置重建 `inputs.js`。计算从仓库的 `scripts/llmsys_common.py` 读取两个模型，依赖 `configs/llmsys-50b.yaml` 与 `configs/llmsys-500b-a40.yaml`。生成文件包含每位置字节、固定状态、三项实验的参数、80 张网络的流量解和 160 组解码参考输出。前端用同一组输入绘图。Node 校验器逐项比对有效与不可行点，并检查窗口、预取和流量守恒。

打开 [链路](lab.html?link)、[交换](lab.html?topo) 或 [缓存](lab.html?kv) 即可离线交互。页面复用仓库根目录 assets 下的 simulation.css。容量以 1024 进位，速率用十进制 GB/s。点击重置恢复正文工作点。

- 链路设置 28、55、112 GB/s 的持续带宽，启动开销与 RTT 分别计量。默认 4 KB、32 个 512 B 请求、RTT 0.5 μs、启动 1 μs。Gen5 的读上限 32.768 GB/s，完成需 1.125 μs。分段图假定对齐，包头不按比例显示，改变 MPS 不重拟合持续带宽。
- 交换模型为树上唯一路由，双向独立，GPU 和 NIC 端口均为 55 GB/s，双路 CPU 间为 32 GB/s。CPU 转发假设平台允许。所有流持续积压，逐轮等量增加未冻结流的速率，达到容量时冻结。默认 8 卡两级全互发，组内和组间为 13.75 和 3.4375 GB/s。单对测的是 GPU 0 到末卡。单 NIC 接第一组。忽略 TLP 反向控制流、仲裁偏好和有限消息尾部。
- 解码实验用完整模型的一份缓存，另外预留权重和流水缓冲。固定状态与索引留在 HBM，主 KV 溢出到一个扩展层。均分到各组，忽略逐出、页放大和排队。每组传输启动按每段 2 μs 计，预取允许提前一组获知地址。默认 8 条 128K MoE、32 GB/s、无热点收益。主 KV 溢出 25 GB，单步远端读 400 MB。中转串行 30.30 ms，提前一组 21.57 ms。Goodput 枚举 1 至 32 条，并按 20 ms 目标和每请求 128 步折算，无 TTFT 与排队保证。

## 默认结果

[链路](../images/lab-link.png) · [交换](../images/lab-topo.png) · [解码](../images/lab-kv.png) · [服务上限](../images/lab-service.png)

使用安装了 Playwright 与 Chrome 的 Node.js 环境运行 `node snapshots.js` 可从实时实验重新生成四张 PNG。交互页和数值校验本身不需要这两个依赖。平移对数轴按 log10(1 + 数值) 映射，标签显示原单位。远端占比扫描单独改变选中的主 KV 传输比例，固定主机串行中转，用于比较路径成本。
