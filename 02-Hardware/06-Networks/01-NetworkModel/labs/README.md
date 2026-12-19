# 通信负载复算

在本目录执行 `node verify.cjs`。仅依赖 Node.js 标准库，读取仓库 configs 下的 V1.2 配置。网页和校验都直接调用 model.js。回到仓库根目录可执行以下命令构建书页。

```sh
python3 scripts/verify_model_params.py
python3 scripts/book.py render 02-Hardware/06-Networks/01-NetworkModel/section.qmd
```

- train.html 默认 EP4，每源 64 行，Top-16，域容量 2。首行起点由源编号乘 31 给出，后续逐行加一，对 256 取模。均衡模式按 256/k 等距取不同专家。热点模式先固定前 ceil(k/2) 个专家，其余用步长 17 补齐。域限定模式在同编号域内按步长 17 选取。专家按编号连续分卡。调整 Top-k、精度和路由只是通信敏感性分析。
- generate.html 默认 4096 个输入位置，完整交接一次，步数表示交接后又处理的 Token 数。A/F 以每源一个 Decode 批次统计，分离后两池同编号的域也要经过互联。视频的四个 Rank 分别占用独立出口，局部掩码随切分轴一起旋转。
- 单次时间取最忙域的单向字节数除以域带宽，训练和 A/F 同时检查卡端收发上限，另加一次启动。单次可重叠窗口为输入的独立计算时间。全程未模拟协议、拥塞、算子耗时或真实 GPU 性能。
