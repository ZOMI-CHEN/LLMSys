# LLMSys Writing Skill V1.0

主要运行环境：ChatGPT Work。将整个 llmsys-writing 目录提供给执行环境，并同时提供目标电子书工作区；具体加载、访问和文件写回能力取决于实际环境。首先读取 SKILL.md，再按需加载六份 references。不能假设 Work 已安装此 Skill 或具有本地 Git/Quarto 权限。

## 使用示例

1. PLAN：按 book-outline.md 为第14.4节规划 reference.md，仅设计知识范围、讲解顺序、贯穿模型切入点；停在 Gate 1。
2. 作者明确确认规划后，REFERENCE：按知识点查找并核对原始论文、官方文档、大学教材、源码、技术文章，补充 reference.md；停在 Gate 2。
3. 作者明确确认该 reference.md 后，WRITE：生成 main.md 和 images/，自动审查并修复，汇报重要 P0/P1 和验证状态，不汇报 P2。

BATCH 可按章分别执行上述阶段，不能自动跨越人工确认。已有明确批准的 reference.md 可直接进入 WRITE。明确目标文章目录；不猜测项目路径，不擅自覆盖人工成果。跨任务可记录文件 SHA-256 或 Git commit 以识别批准版本，但摘要不是批准本身。

## 内容

- SKILL.md：核心流程
- references/：六份规范（含完整原始大纲与参考模型 V1.2）
- examples/：作者输入与正文样例、五篇在线样例索引、16张参考图、规划模板
- assets/：配图样式 YAML
- scripts/：轻量静态检查与 URL 提取工具

样例正文原有图片未上传，五篇在线样例保留链接而非离线副本。正式文章不应复制样例缺失的图片路径。当前包仅完成工程整合及脚本基础测试，尚未进行实际 Work/Quarto 端到端测试。
