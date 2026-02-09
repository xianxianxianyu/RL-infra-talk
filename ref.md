# 单 Agent LLM RL Post-Training Infra 调研

## 一、Agentic RL Infra 最重要的五条特性

### 1. 可扩展的环境编排（Scalable Environment Orchestration）

Agentic RL 的核心瓶颈往往不是模型训练，而是环境交互。基础设施必须能：
- 并行管理成千上万个异构环境实例（代码沙箱、浏览器、API、工具链等）
- 高效地 checkpoint/reset/fork 环境状态
- 处理环境实例的生命周期（超时、崩溃、资源回收）

没有这一层，采样效率会成为致命瓶颈。

### 2. 长轨迹（Long-Horizon Trajectory）的采集与管理

与传统 RL（几步到几百步）不同，agentic 场景的 episode 可能包含数百轮多模态交互（思考、工具调用、观察、修正）。基础设施需要：
- 高效存储和索引变长、嵌套结构的轨迹
- 支持轨迹的 streaming 写入（episode 未结束就可用于训练）
- 支持 trajectory-level 和 step-level 的检索与回放

### 3. 灵活的奖励组合与异步评估（Reward Composition & Async Evaluation）

Agentic 场景的奖励信号极其多样且往往延迟、稀疏：
- Outcome reward（最终结果对不对）
- Process reward（中间推理步骤质量）
- Verifier-based reward（代码能否通过测试、数学证明是否正确）
- AI/Human feedback

基础设施需要将奖励计算解耦为独立的异步管线，支持多种 reward signal 的组合、加权和 credit assignment。

### 4. 生成与训练的高效交织（Generation-Training Interleaving）

Agentic RL 的一个核心矛盾：生成（rollout）是 IO 密集的，训练是计算密集的。好的基础设施必须：
- 将 rollout 和 gradient update 解耦，允许异步流水线化
- 在等待环境响应时复用 GPU 做训练或其他 rollout 的推理
- 支持 on-policy 和 near-on-policy 的灵活切换（纯 on-policy 在长 episode 下代价极高）

这直接决定了 GPU 利用率和整体训练吞吐。

### 5. 鲁棒的容错与可观测性（Fault Tolerance & Observability）

Agentic RL 的 episode 可能运行数分钟甚至数小时，失败模式远比传统 RL 复杂：
- 环境崩溃、API 限流、沙箱逃逸、死循环
- 需要细粒度的 checkpointing，使得单个 episode 失败不会浪费整个 batch
- 需要丰富的可观测性：轨迹可视化、reward 分布监控、策略行为漂移检测

没有这一层，大规模训练几乎不可调试。

**总结**：Agentic RL infra 的核心挑战在于——它不再是"模型 + Gym 环境"的简单循环，而是一个分布式、异步、长时序、多信源的复杂系统工程问题。

---

## 二、核心架构五层模型

```
┌─────────────────────────────────────────────┐
│  L5: Experiment / Curriculum Management     │
├─────────────────────────────────────────────┤
│  L4: Training Loop (PPO/GRPO/ReMax/...)     │
├─────────────────────────────────────────────┤
│  L3: Reward & Evaluation Pipeline           │
├─────────────────────────────────────────────┤
│  L2: Trajectory Store & Replay              │
├─────────────────────────────────────────────┤
│  L1: Rollout Engine                         │
├─────────────────────────────────────────────┤
│  L0: Environment & Tool Runtime             │
└─────────────────────────────────────────────┘
```

### L0: Environment & Tool Runtime
- 沙箱化：每个 episode 需要隔离的执行环境（Docker/microVM/Firecracker）
- 状态快照：支持 fork/restore，用于 tree search 或 backtracking
- 工具注册表：统一的 tool schema，agent 通过标准接口调用
- 关键设计：环境是有状态服务，不是无状态函数。需要一个 environment pool manager

### L1: Rollout Engine
- 负责驱动 agent 与环境的交互循环
- 管理推理请求的 batching 与调度
- 处理 episode 的生命周期（启动、暂停、恢复、终止）

### L2: Trajectory Store & Replay
- 高效存储变长、嵌套结构的轨迹数据
- 支持 streaming 写入和多级检索
- 存储格式建议用列式（Parquet/Lance），方便切片查询
- 对于超长 episode，考虑分段存储 + 懒加载

### L3: Reward & Evaluation Pipeline
- Outcome Verifier（结果对不对）→ global reward
- Process Reward Model（每步质量）→ per-step reward
- Reward Aggregator → 最终 advantage 估计
- 奖励计算解耦为独立异步管线

### L4: Training Loop
- 支持 PPO / GRPO / ReMax / REINFORCE 等算法
- rollout 与 gradient update 解耦，异步流水线化
- 支持 on-policy 和 near-on-policy 灵活切换

### L5: Experiment / Curriculum Management
- Curriculum：从简单场景逐步增加复杂度
- 可复现性：固定所有随机种子 + 环境版本 + 模型 checkpoint
- 实验追踪与对比

---

## 三、聚焦问题：非平稳性环境 & 可观测性

> 以下内容聚焦单 Agent LLM RL Post-Training 场景下的两大核心难题。

### 问题 A：非平稳性环境（Non-Stationarity）

#### A1. 什么是单 Agent 场景下的非平稳性？

在单 agent LLM post-training 中，"非平稳性"不是来自对手策略变化，而是来自以下几个更隐蔽的来源：

**来源一：环境本身的时变性**
- 外部 API 的行为随时间变化（版本更新、限流策略变化、返回格式变化）
- 代码执行环境的依赖版本漂移（pip 包更新导致同一代码不同结果）
- 网页内容变化（如果 agent 需要浏览网页）
- 数据库/知识库的内容更新

这意味着：**同一个 policy 在 t1 时刻采集的轨迹和 t2 时刻采集的轨迹，即使 action 完全相同，得到的 reward 可能不同。** 这直接破坏了 RL 算法的基本假设——环境是马尔可夫且平稳的。

**来源二：训练过程中 policy 自身的漂移**
- LLM post-training 的 policy 更新会改变生成分布
- 新的 policy 会探索到之前未见过的环境状态空间区域
- 这些新区域的 reward 信号可能与训练数据的分布完全不同
- 形成反馈循环：policy 变 → 探索新区域 → 遇到新的 reward 模式 → 进一步改变 policy

**来源三：Reward Model 本身的非平稳性**
- 如果使用 learned reward model（如 PRM），它对 out-of-distribution 的 policy 输出的打分可能不可靠
- 随着 policy 变强，它生成的内容可能超出 reward model 的训练分布
- Reward hacking：policy 学会利用 reward model 的盲点，而非真正提升能力

**来源四：Curriculum / 任务分布的变化**
- Post-training 通常会逐步调整任务难度或任务分布
- 每次调整都相当于切换了一个新环境
- 如果切换太快，policy 来不及适应；太慢则训练效率低

#### A2. 非平稳性的具体危害

1. **训练不稳定 / 震荡**：loss 曲线剧烈波动，reward 忽高忽低，无法收敛
2. **Advantage 估计偏差**：GAE 依赖 value function 的准确性，而 value function 在非平稳环境下持续过时
3. **样本效率暴跌**：旧轨迹在新环境下的价值迅速衰减，experience replay 的有效窗口极短
4. **灾难性遗忘**：在新任务分布上训练时，丢失在旧分布上学到的能力
5. **Reward hacking 加速**：非平稳的 reward 信号给了 policy 更多可利用的缝隙

#### A3. 应对策略（Infra 层面）

**策略一：环境版本化与快照**
```
Environment Registry:
  env_v1.2.3:
    docker_image: "sandbox:v1.2.3"
    pip_freeze: "requirements_v1.2.3.txt"
    api_mocks: "mocks_v1.2.3/"  # 可选：冻结外部 API 行为
    seed: 42
```
- 每次训练 run 锁定完整的环境版本
- 外部 API 调用可选择 mock 模式（牺牲真实性换取平稳性）
- 环境变更必须显式版本化，不允许隐式漂移

**策略二：Policy Lag 感知的采样**
- 维护 policy version 与 trajectory 的映射关系
- 训练时根据 policy lag（当前 policy 版本 - 采样时 policy 版本）加权或丢弃旧样本
- 设置最大可容忍的 policy lag 阈值

**策略三：Reward Model 的在线校准**
- 定期用 ground-truth verifier 校准 learned reward model 的输出
- 监控 reward model 在当前 policy 分布上的 calibration error
- 当 calibration error 超过阈值时，触发 reward model 的微调或回退到 rule-based reward

**策略四：渐进式 Curriculum 与回放**
- 任务分布的变化必须平滑（混合新旧任务，逐步调整比例）
- 维护一个"核心能力"任务集，始终以一定比例混入训练
- 定期在旧任务集上评估，检测灾难性遗忘

**策略五：环境一致性检测**
- 在每个 training epoch 开始前，运行一组"金丝雀"轨迹（固定 policy + 固定 action 序列）
- 对比金丝雀轨迹的 reward 与历史基线
- 如果偏差超过阈值，发出告警并暂停训练

---

### 问题 B：可观测性（Observability）

#### B1. 为什么 LLM RL Post-Training 的可观测性特别难？

传统 RL 的可观测性相对简单：reward 曲线 + episode length + 几个关键指标。但 LLM post-training 面临的挑战完全不同：

**挑战一：轨迹是非结构化的自然语言**
- 传统 RL 的 state/action 是数值向量，可以直接统计分析
- LLM 的 action 是 token 序列，observation 是文本，无法直接做数值聚合
- 需要将文本轨迹"结构化"后才能监控

**挑战二：Episode 极长且结构复杂**
- 一个 episode 可能包含数十轮 thought → action → observation 循环
- 每轮内部还有嵌套结构（tool call 的参数、返回值、错误信息）
- 失败可能发生在任何层级：推理错误、工具调用错误、环境错误、超时

**挑战三：因果链极长且模糊**
- 最终 reward 与具体哪一步决策相关？在 50 步的 episode 中，这几乎不可能人工判断
- Process reward 可以缓解但不能完全解决——PRM 本身也可能出错

**挑战四：规模化后的信息洪流**
- 同时运行数千个 episode，每个产生大量文本
- 需要从海量轨迹中自动识别"有趣"的模式和异常

#### B2. 可观测性的分层设计

**Layer 1: 指标层（Metrics）— 数值化的全局视图**

基础指标（必须有）：
- episode reward 分布（mean / median / p5 / p95 / histogram）
- episode length 分布
- 环境交互成功率（tool call success rate）
- token 消耗量（per episode / per step）
- GPU 利用率 / rollout 吞吐量

进阶指标（强烈建议）：
- reward 的方差和变化趋势（检测非平稳性）
- KL divergence（当前 policy vs reference policy）
- entropy of action distribution（探索程度）
- per-task-type reward breakdown（不同任务类型的表现差异）
- advantage 估计的方差（value function 质量的代理指标）
- policy lag 分布（on-policy 程度）

高级指标（锦上添花）：
- 行为聚类指标（policy 是否在坍缩到少数几种行为模式）
- reward model 与 ground-truth verifier 的一致性
- 轨迹多样性指标（unique action sequences / unique tool call patterns）

**Layer 2: 轨迹层（Traces）— 单 episode 的深度审查**

```
Episode Trace Viewer:
┌─────────────────────────────────────────────────────┐
│ Episode #12847  |  Reward: 0.0  |  Steps: 34       │
│ Task: "Fix the failing test in auth_module.py"      │
├─────────────────────────────────────────────────────┤
│ Step 1: [THINK] "I need to first understand..."     │
│   └─ PRM score: 0.82                               │
│ Step 2: [TOOL:read_file] auth_module.py             │
│   └─ Result: 200 lines | PRM score: 0.79           │
│ Step 3: [THINK] "The issue is in line 45..."        │
│   └─ PRM score: 0.91                               │
│ Step 4: [TOOL:edit_file] auth_module.py:45          │
│   └─ Result: SUCCESS | PRM score: 0.85             │
│ ...                                                 │
│ Step 31: [TOOL:run_tests]                           │
│   └─ Result: TIMEOUT (300s) ← ⚠️ 异常标记          │
│ Step 32: [THINK] "Tests timed out, let me try..."   │
│ Step 33: [TOOL:run_tests]                           │
│   └─ Result: TIMEOUT (300s) ← ⚠️ 重复失败          │
│ Step 34: [GIVE_UP]                                  │
│                                                     │
│ 诊断: 死循环模式 - 重复相同失败操作                    │
│ 根因: 测试超时非代码问题，而是环境配置问题              │
└─────────────────────────────────────────────────────┘
```

关键能力：
- 按 step 展开/折叠
- 每步标注 PRM score 和异常标记
- 自动检测常见失败模式（死循环、重复操作、工具调用错误链）
- 支持按 reward 范围、任务类型、失败模式筛选 episode

**Layer 3: 聚合分析层（Analytics）— 跨 episode 的模式发现**

这一层回答的核心问题是："policy 在系统性地做什么？"

关键分析维度：
- **行为模式聚类**：将 episode 按行为模式（tool call 序列的抽象表示）聚类，发现 policy 的主要策略
- **失败模式分类**：自动将失败 episode 归类（推理错误 / 工具使用错误 / 环境问题 / 超时 / reward hacking）
- **能力矩阵**：按任务类型 × 难度等级的 reward 热力图，直观展示 policy 的强弱项
- **时序趋势**：上述所有维度随训练步数的变化趋势（检测退化或突破）

**Layer 4: 告警层（Alerts）— 自动化的异常检测**

必须配置的告警：
- reward 均值连续 N 个 epoch 下降
- KL divergence 突然飙升（policy 剧烈变化）
- 环境错误率超过阈值
- 特定任务类型的 reward 突然归零（灾难性遗忘信号）
- reward model 校准误差超过阈值
- GPU 利用率持续低于阈值（rollout 瓶颈信号）
- 行为多样性指标持续下降（策略坍缩信号）

#### B3. 可观测性的工程实现建议

**数据流架构**：
```
Rollout Engine
    │
    ├─→ [streaming] Trajectory Store (L2层)
    │       │
    │       ├─→ Metrics Aggregator → Prometheus/VictoriaMetrics → Grafana
    │       ├─→ Trace Indexer → Elasticsearch/ClickHouse → Trace Viewer UI
    │       └─→ Analytics Engine (定时任务) → 聚合报告 + 告警
    │
    └─→ [streaming] Training Loop
```

**关键设计原则**：
1. **采样而非全量**：不需要对每个 episode 做深度分析，按比例采样 + 异常触发的全量记录
2. **异步处理**：可观测性管线不能阻塞训练主循环
3. **分层存储**：指标热数据（最近 N 小时）放内存/Redis；轨迹温数据放 ClickHouse；历史冷数据放对象存储
4. **标准化 schema**：所有轨迹数据必须有统一的 schema，方便跨实验对比

---

## 四、两个问题的交叉点

非平稳性和可观测性不是独立问题，它们深度耦合：

1. **检测非平稳性本身就是可观测性问题**：你需要先"看到"环境在变，才能应对
2. **可观测性系统必须感知非平稳性**：如果 baseline 在漂移，固定阈值的告警会失效，需要自适应基线
3. **非平稳性增加了可观测性的难度**：当一切都在变时，区分"正常的训练进展"和"异常的环境漂移"变得极其困难
4. **闭环设计**：理想状态是可观测性系统检测到非平稳性 → 自动触发应对策略（如暂停训练、切换环境版本、调整 curriculum）

```
┌─────────────────────────────────────────────────┐
│              闭环控制系统                         │
│                                                 │
│  Observability ──检测──→ Non-Stationarity       │
│       │                        │                │
│       │                   ┌────▼─────┐          │
│       │                   │ 应对策略  │          │
│       │                   │ 选择器   │          │
│       │                   └────┬─────┘          │
│       │                        │                │
│       └──监控效果──← 执行策略 ←─┘                │
└─────────────────────────────────────────────────┘
```
