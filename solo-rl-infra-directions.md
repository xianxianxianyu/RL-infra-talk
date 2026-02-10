# Solo RL Post-Training Infra — 切入方向分析

> 目标受众：个人开发者 / 小型团队
> 基于 ref.md 和 existing-work-survey.md 的 gap analysis

---

## 方向 A：Training-time Observability Platform

### 定位
训练侧的可观测性中间层。底层信号已有（energy loss、ICDS、Echo Trap），推理侧平台已有（Langfuse、Arize），但训练侧的聚合、结构化、可视化、告警系统几乎空白。

### 做什么
一个轻量级 dashboard，聚合 reward 分布、trajectory 可视化、行为漂移检测、reward hacking 告警。类似 "Langfuse for RL training"。

### 核心功能
- Reward 分布实时监控（均值、方差、趋势）
- Trajectory 逐步展开查看（step-level inspection）
- 行为模式聚类与失败分类
- Reward hacking 检测（energy loss / ICDS 集成）
- 自适应告警（非平稳性感知的基线漂移）
- 能力矩阵热力图（task type × difficulty）

### 优势
- 纯工程问题，不需要算法创新
- 每个做 RL 的人都需要但没人做
- 可以作为 verl/TRL 的插件，不正面竞争

### 风险
- 用户群相对窄
- 需要和主流框架集成才有实际价值

### 技术栈参考
- 后端：Python, FastAPI, ClickHouse/SQLite
- 前端：React, D3.js/ECharts
- 集成：Prometheus, verl callback, TRL trainer hook

---

## 方向 B：Lightweight Single-Node RL Training Toolkit

### 定位
"single-node first" 的 RL post-training 工具包。当前 verl、TRL 等框架默认面向多机集群，个人开发者拿 1-4 张卡想跑 GRPO/PPO 配置门槛极高。

### 做什么
预置常见 recipe（math reasoning、code gen、tool use），一条命令启动训练。类似 "llama.cpp 之于推理，这个之于 RL 训练"。

### 核心功能
- 单机 1-4 GPU 开箱即用
- 内置 PPO / GRPO / ReMax recipe
- Rollout 和 Training 的 GPU 时分复用（利用环境等待时间）
- 预置评测环境（code sandbox、math verifier、tool use）
- 一键启动：`forge train --recipe code-agent --model Qwen2.5-7B --gpus 2`

### 优势
- 受众最广，个人开发者痛点最直接
- 懂 vLLM 内部，可以做 rollout/training GPU 复用优化
- 降低 RL post-training 的入门门槛

### 风险
- 和 TRL/verl 存在一定竞争关系
- 需要明确差异化定位（single-node + 极简体验）

### 技术栈参考
- 核心：Python, PyTorch, vLLM (rollout engine)
- 算法：PPO, GRPO, ReMax, REINFORCE
- 环境：Docker containers, code sandbox
- 配置：YAML recipe files

---

## 方向 C：Environment Controllability Toolkit

### 定位
RL 训练的环境管理层。gap analysis 中最大的空白——环境版本化、状态快照/fork、漂移检测、API mock 几乎没人做。

### 做什么
一个独立的环境管理工具，用 Docker/microVM 封装 RL 训练环境，提供 snapshot/fork/restore、canary trajectory 漂移检测、外部 API mock/freeze。作为 verl/TRL 的插件使用。

### 核心功能
- 环境容器化与生命周期管理（创建/销毁/超时回收）
- 环境状态快照与 fork（支持树搜索、回溯）
- 环境版本锁定（依赖 + API 行为冻结）
- Canary trajectory 漂移检测（固定策略+固定动作，检测环境变化）
- 外部 API mock/freeze（确定性重放）
- 环境池管理（环境是有状态服务，不是无状态函数）

### 优势
- ref.md 已经把架构想清楚了（L0 层）
- 作为插件而非框架，不和任何人竞争
- 解决真实痛点（环境不确定性导致训练不稳定）
- 纯工程问题，可以快速出 MVP

### 风险
- 概念偏新，需要教育市场
- 需要用户已经在做 agent RL 才有需求

### 技术栈参考
- 容器：Docker, Firecracker/microVM
- 快照：CRIU (Checkpoint/Restore In Userspace)
- 编排：Python, asyncio
- 接口：GEM-compatible environment API
- 集成：verl plugin, TRL callback

---

## 综合判断

方向 C（环境可控性）和方向 A（可观测性）最适合组合：

1. ref.md 已经论证了两者"深度耦合"——检测非平稳性本身就是可观测性问题
2. 都是纯工程问题，可以快速出 MVP
3. 作为独立工具/插件定位，不和主流框架竞争
4. 闭环控制：可观测性检测异常 → 环境可控性响应 → 监控响应效果

方向 B（轻量训练工具包）可以作为后续扩展，在 A+C 的基础上包装成完整的单机 RL 训练体验。

---

## 命名待定

需要一个符合航海主题的名字，与 Sailor（水手）和 Maelstrom（大漩涡）形成系列。
