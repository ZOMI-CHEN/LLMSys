---
name: llmsys-lab-layout
description: Organize, migrate, and verify LLMSys chapter experiments and their resources.
---

# LLMSys 实验文件布局

每节的实验文件统一放入与 `images/` 平级的 `labs/`。实验入口、JavaScript、Python、样式、配置、数据、复算脚本和实验包全部平铺在 `labs/` 下。多个实验用文件名前缀区分，`labs/` 下不建子目录。

正文配图、可编辑图源和作为插图展示的实验结果留在 `images/`。实验需要读取这些素材时，从 `labs/` 使用 `../images/` 相对引用。共享样式和通用脚本使用仓库现有的 `assets/` 与 `scripts/`。

迁移时同步更新 `main.md`、`reference.md`、iframe、导入、数据读写路径和运行命令。检查 Quarto 全站和单节构建是否复制实验资源，并运行受影响的实验校验。
