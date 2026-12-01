<!--Copyright © ZOMI 适用于[License](https://github.com/ZOMI-CHEN/LLMSys)版权许可-->

# 15.6 Agent 计算环境

**大纲范围**　个人工作空间、计算环境与环境生命周期；CPU/GPU/NPU、文件系统、工具服务与存储；Sandbox、Container、MicroVM；环境隔离、权限控制、状态持久化、CPU/内存/IO 密集型任务与模型推理资源协同

## Agent Sandbox 与多任务编排

**贯穿模型写作切入点**　用统一的受控工具任务估算沙箱启动、资源等待、并行子任务与结果合并成本。

### Container、MicroVM、E2B 与 Daytona

- **技术博客** [AWS: Sandboxing AI Agents from Shared Kernels to MicroVMs](<https://builder.aws.com/content/3ML9btqBk7BPRYGAwBtc1ecInMt/sandboxing-ai-agents-from-shared-kernels-to-microvms-and-how-to-choose>) — 从进程、容器到 microVM 的隔离和启动成本理解池化设计。
- **工程教程** [E2B: Sandbox Persistence](<https://e2b.dev/docs/sandbox/persistence>) — 按暂停、恢复和超时的接口示例理解生命周期和状态保留。
- **论文** [Firecracker: Lightweight Virtualization for Serverless Applications](<https://www.usenix.org/conference/nsdi20/presentation/agache>) — 原始论文。读 microVM 架构、启动、资源开销和隔离边界。
- **官方资料** [E2B Sandbox documentation](<https://e2b.dev/docs>) — 官方文档。了解沙箱生命周期、文件状态、超时与恢复的接口。
- **官方资料** [Daytona documentation](<https://www.daytona.io/docs/>) — 官方文档。查 sandbox、snapshot、资源规格和生命周期。

### MCP、A2A、Subagents 与 Task Graph

- **工程教程** [MCP: Build an MCP Server](<https://modelcontextprotocol.io/docs/develop/build-server>) — 沿最小 server 示例看工具发现、schema 和调用如何接入客户端。
- **原理教程** [A2A Protocol: Key Concepts](<https://a2a-protocol.org/latest/topics/key-concepts/>) — 从角色、发现、任务状态与 artifact 的图解理解跨 agent 交接。
- **标准规范** [Model Context Protocol Specification](<https://modelcontextprotocol.io/specification>) — 官方规范。核对角色、传输、tools/resources/prompts 与能力协商。
- **标准规范** [Agent2Agent Protocol Specification](<https://a2a-protocol.org/latest/specification/>) — 官方规范。核对 Agent Card、Message、Task、Artifact 及终止状态。
- **官方资料** [LangGraph overview](<https://docs.langchain.com/oss/python/langgraph/overview>) — 官方说明。查看状态图、持久化、中断和 durable execution。

## Agent 沙箱与环境并行

**贯穿模型写作切入点**　按启动、reset、保存与恢复时间，计算环境池与模型 worker 并行度。

### Container 与 MicroVM

- **技术博客** [AWS: Sandboxing AI Agents from Shared Kernels to MicroVMs](<https://builder.aws.com/content/3ML9btqBk7BPRYGAwBtc1ecInMt/sandboxing-ai-agents-from-shared-kernels-to-microvms-and-how-to-choose>) — 从进程、容器到 microVM 的隔离和启动成本理解池化设计。
- **技术博客** [Anthropic: Effective Harnesses for Long-Running Agents](<https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents>) — 通过跨会话任务案例讲初始化、持久进度和恢复，适合映射 harness 数据流。
- **论文** [Firecracker: Lightweight Virtualization for Serverless Applications](<https://www.usenix.org/conference/nsdi20/presentation/agache>) — 原始论文。读 microVM 架构、启动、资源开销和隔离边界。
- **官方资料** [E2B Sandbox documentation](<https://e2b.dev/docs>) — 官方文档。了解沙箱生命周期、文件状态、超时与恢复的接口。

### Snapshot、Environment Pool、Timeout 与 Reset

- **技术博客** [AWS: Sandboxing AI Agents from Shared Kernels to MicroVMs](<https://builder.aws.com/content/3ML9btqBk7BPRYGAwBtc1ecInMt/sandboxing-ai-agents-from-shared-kernels-to-microvms-and-how-to-choose>) — 从进程、容器到 microVM 的隔离和启动成本理解池化设计。
- **工程教程** [E2B: Sandbox Persistence](<https://e2b.dev/docs/sandbox/persistence>) — 按暂停、恢复和超时的接口示例理解生命周期和状态保留。
- **官方资料** [Firecracker snapshots](<https://github.com/firecracker-microvm/firecracker/blob/main/docs/snapshotting/snapshot-support.md>) — 官方文档。核对 full/diff snapshot、恢复和兼容条件。
- **源码教程** [SkyRL](<https://github.com/NovaSky-AI/SkyRL>) — 官方实现。查 trainer、generation、rollout 环境接口与配置。
