# 自动检查

Python 3 标准库，无额外依赖。由 Work 在授权范围内按需执行。

```bash
python scripts/validate.py /path/to/article
python scripts/validate.py /path/to/article --reference-sha256 <approved_digest>
python scripts/check_references.py /path/to/article/reference.md
# 可选网络探测（仅针对已确认的公开链接）
python scripts/check_references.py /path/to/article/reference.md --online
```

validate.py 检查常见 Markdown 图片路径、空文件、代码围栏、独立 $$ 定界符及可选 reference 摘要一致性。不能覆盖所有 Quarto 语法，也不判定事实或公式正确。check_references.py 提取 URL 候选；HEAD 失败不等于链接失效，成功不等于资料已阅读。作者确认必须实际取得，不能用脚本替代。Quarto 可用时在项目根目录按项目配置渲染目标文章并人工/模型检查输出。绘图按 figure-guide.md 与 assets/figure-style.yaml 生成具体可复现脚本，不预设通用渲染器。
