# Forge 船坞 — 愿景与场景分析

> Forge 是一个独立的 RL post-training infra 项目，面向个人开发者微调 1B-7B 小模型
> 与 Sailor（信息收集）、Maelstrom（信息分析）同属航海系列，但各自独立运作
> 核心目标：让 RL 微调像 SFT 一样简单，同时保证在线训练阶段的系统稳定性

---

## 一、Forge 的模块化 Pipeline 架构与可行性分析

### 1.1 核心设计理念：模块化 Pipeline

Forge 不是一个单体训练脚本，而是一组**可组合的模块**，通过标准化的中间状态传递组成 pipeline。基于 TRL 做增量设计，每个模块封装一个训练阶段的能力。

```mermaid
graph LR
    subgraph ForgePipeline["Forge Pipeline"]
        A[Data Prep<br/>Module] -->|StateArtifact| B[Offline Train<br/>Module]
        B -->|StateArtifact| C[Online Train<br/>Module]
        C -->|StateArtifact| D[Export &<br/>Eval Module]
    end

    subgraph Buses
        E["State Bus - 中间状态传递"]
        F["Observability Bus - 可观测性"]
    end

    A -.-> E
    B -.-> E
    C -.-> E
    D -.-> E
    A -.-> F
    B -.-> F
    C -.-> F
    D -.-> F
```

关键原则：
- 每个模块独立可用，也可组合成 pipeline
- 模块间通过标准化的 **State Artifact** 传递中间状态
- 全程有 **Observability Bus** 采集训练信号
- 用户可以只用离线模块（SFT/DPO），也可以接上在线模块（GRPO + agent loop）

### 1.2 两个训练阶段的本质差异

这是 Forge 架构设计的核心分界线——离线阶段和在线阶段是**完全不同的系统工程问题**：

| 维度 | 离线阶段 (Offline) | 在线阶段 (Online) |
|------|-------------------|-------------------|
| 算法 | SFT / DPO | GRPO + LLM-as-Judge + Agent Loop |
| 数据流 | 静态数据集 → 模型 | 模型 ↔ 环境 ↔ Judge ↔ 工具 |
| 环境交互 | 无 | 有（MCP 工具、API、沙箱） |
| 外部依赖 | 无 | Judge 模型、工具服务、环境运行时 |
| 确定性 | 确定性训练 | 非确定性（环境响应、Judge 评分、工具返回） |
| 失败模式 | 简单（OOM、NaN） | 复杂（环境崩溃、API 超时、Judge 不一致、agent 死循环、reward hacking） |
| 可观测性需求 | 低 | 极高 |

**离线阶段**本质上是经典的监督学习变体，TRL 已经做得很好。Forge 在这一层的价值是 recipe 封装和数据接入的便利性。

**在线阶段**才是 Forge 的核心战场。一旦引入 agent loop + LLM-as-Judge + MCP 工具，整个系统变成了一个**分布式、异步、多组件的实时系统**，稳定性成为第一优先级。

### 1.3 在线阶段的系统拓扑

当 Forge 进入在线训练阶段，实际运行的系统拓扑如下：

```mermaid
graph TB
    subgraph OnlineTrainingLoop["Online Training Loop"]
        subgraph AgentLoop["Agent Loop"]
            Policy["Policy<br/>(小模型)"] -->|Action / tool call| EnvRuntime
            subgraph EnvRuntime["Environment Runtime"]
                MCP["MCP Tools"]
                API["API Calls"]
                Other["..."]
            end
            EnvRuntime -->|Observation| Policy
            EnvRuntime -->|Trajectory| Judge
            Judge["LLM-as-Judge<br/>(大模型)"] -->|Reward Signal| GRPOTrainer
        end
        GRPOTrainer["TRL GRPOTrainer<br/>(gradient update)"] -->|Updated Policy| Policy
    end

    subgraph Observability["Observability Layer"]
        Metrics["Metrics"]
        Traces["Traces"]
        Drift["Drift Detection"]
        Alerts["Alerts"]
    end

    AgentLoop -.->|streaming| Observability
    GRPOTrainer -.->|streaming| Observability
```

这个拓扑中有**五个可能失败的组件**：

| 组件 | 失败模式 | 影响 |
|------|----------|------|
| Policy 模型 (小模型) | OOM、生成死循环、输出格式错误 | 单 episode 失败 |
| MCP 工具 | 超时、返回错误、服务不可用 | 阻塞 agent loop |
| 外部 API | 限流、格式变化、网络中断 | 环境非平稳性 |
| LLM-as-Judge (大模型) | API 超时、评分不一致、成本超预算 | Reward 信号中断 |
| Agent Loop 本身 | 死循环、步数爆炸、状态泄漏 | 资源耗尽 |

### 1.4 中间状态传递设计

模块间需要传递的不仅是模型 checkpoint，而是一个完整的 **State Artifact**：

```python
@dataclass
class ForgeStateArtifact:
    """模块间传递的标准化中间状态"""

    # 模型状态
    model_checkpoint: Path          # 模型权重 / LoRA adapter
    tokenizer: Path                 # tokenizer 配置
    model_config: dict              # 模型超参数

    # 训练状态
    phase: str                      # "offline" | "online" | "eval"
    step: int                       # 全局训练步数
    metrics_snapshot: dict          # 当前阶段的关键指标快照

    # 数据状态
    dataset_version: str            # 数据集版本标识
    curriculum_state: dict          # curriculum 进度（在线阶段）

    # 环境状态（仅在线阶段）
    env_version: str                # 环境版本锁定
    tool_registry: dict             # 可用工具列表及版本
    judge_config: dict              # Judge 模型配置

    # 可观测性
    trace_log_path: Path            # 轨迹日志路径
    alert_state: dict               # 当前告警状态
```

**状态传递的关键场景**：

```mermaid
graph TD
    subgraph A["场景 A：离线 → 在线平滑过渡"]
        A1["Offline Module<br/>输出 StateArtifact<br/>(含 SFT/DPO checkpoint)"]
        A2["Online Module<br/>读取 checkpoint 作为<br/>GRPO 初始 policy"]
        A3["初始化 env_version<br/>tool_registry<br/>judge_config"]
        A4["开始 Agent Loop"]
        A1 --> A2 --> A3 --> A4
    end

    subgraph B["场景 B：在线训练中断恢复"]
        B1["Online Module<br/>定期写入 StateArtifact"]
        B2["中断发生"]
        B3["从最近 StateArtifact 恢复<br/>⚠️ env_version 必须一致"]
        B1 --> B2 --> B3
    end

    subgraph C["场景 C：模块热替换"]
        C1["用户修改<br/>StateArtifact.judge_config"]
        C2["Online Module<br/>热加载新 Judge"]
        C3["训练继续<br/>无需重启"]
        C1 --> C2 --> C3
    end
```

### 1.5 在线阶段的稳定性架构

这是 Forge 最核心的技术挑战。当 agent loop 跑起来，整个系统的稳定性取决于三层防护：

```mermaid
graph TB
    subgraph L1["第一层：组件级容错"]
        MCP_CB["MCP Tool Call<br/>timeout 30s → skip + penalty<br/>error → retry 3 → error obs<br/>circuit breaker 5/min → disable"]
        Judge_CB["LLM-as-Judge<br/>timeout 60s → rule-based fallback<br/>error → retry 2 → skip episode<br/>cost limit → cheaper judge"]
        API_CB["External API<br/>timeout 10s → cached response<br/>rate limit → backoff + queue<br/>format change → alert + pause"]
    end

    subgraph L2["第二层：Episode 级隔离"]
        E1["E1 ✅"] --- EGroup["Episode Pool"]
        E2["E2 ✅"] --- EGroup
        E3["E3 ❌ 工具超时"] --- EGroup
        E4["E4 ✅"] --- EGroup
        E3 -->|标记 invalid<br/>不参与 gradient update| Drop["丢弃"]
        EGroup -->|有效数 < 阈值| Resample["告警 + 补充采样"]
    end

    subgraph L3["第三层：训练级保护"]
        R["Reward 健康检查<br/>· 分布合理性<br/>· 方差为零 → Echo Trap<br/>· 均值突变 → 漂移告警"]
        P["Policy 健康检查<br/>· KL divergence 范围<br/>· 生成多样性下降 → 坍缩<br/>· 梯度范数异常 → 不稳定"]
        Env["环境健康检查<br/>· 工具成功率下降<br/>· API 响应时间增加<br/>· 金丝雀轨迹偏离基线"]
    end

    subgraph Degrade["自动降级策略"]
        Mild["轻度：记录告警<br/>继续训练"]
        Medium["中度：暂停在线<br/>回退离线 DPO"]
        Severe["重度：暂停所有<br/>保存 State<br/>等待人工介入"]
    end

    L1 --> L2 --> L3
    L3 --> Degrade
```

每个 episode 的资源限制：

| 限制项 | 默认值 | 目的 |
|--------|--------|------|
| max_steps | 50 | 防止死循环 |
| max_tokens | 8192 | 防止输出爆炸 |
| max_tool_calls | 20 | 防止工具滥用 |
| max_wall_time | 300s | 防止挂起 |

### 1.6 可观测性设计：贯穿两个阶段

可观测性不是一个独立模块，而是贯穿整个 pipeline 的 **Bus**：

```mermaid
graph TB
    subgraph Offline["离线阶段（轻量）"]
        O1["loss 曲线 | eval metrics | 数据统计"]
        O2["→ TRL 内置 + W&B/TensorBoard 足够"]
    end

    subgraph Online["在线阶段（重量）"]
        L1_["Layer 1: Metrics<br/>reward 分布 · episode length · tool success rate<br/>KL divergence · policy entropy · judge consistency<br/>GPU util · rollout throughput · judge latency"]
        L2_["Layer 2: Traces<br/>episode step-by-step viewer<br/>tool call 参数/返回值/耗时<br/>judge 评分理由 · 异常标记"]
        L3_["Layer 3: Diagnostics<br/>reward hacking 检测 (energy loss / ICDS)<br/>Echo Trap 检测 (reward variance cliff)<br/>环境漂移检测 (canary trajectory)<br/>策略坍缩检测 (behavior diversity)"]
        L4_["Layer 4: Alerts + Auto-Response<br/>告警 → 自动降级策略<br/>在线 → 离线回退<br/>Judge 切换（大模型 → 小模型 → rule-based）"]
        L1_ --> L2_ --> L3_ --> L4_
    end
```

### 1.7 与 TRL 的集成策略

Forge 不 fork TRL，而是通过三个扩展点挂载：

```mermaid
graph LR
    subgraph TRL["TRL Core"]
        Callback["TrainerCallback<br/>hooks"]
        RewardFunc["reward_func<br/>callable"]
        EnvAPI["OpenEnv<br/>integration"]
    end

    subgraph Forge["Forge Extensions"]
        FO["ForgeObservability<br/>Callback<br/>→ 采集指标/轨迹"]
        FR["ForgeReward<br/>Composer<br/>→ 多维 reward 组合"]
        FE["ForgeEnv<br/>Wrapper<br/>→ 版本锁定/容错/监控"]
    end

    FO -->|注册到| Callback
    FR -->|注册到| RewardFunc
    FE -->|注册到| EnvAPI
```

```python
# 扩展点 1: TrainerCallback — 可观测性注入
class ForgeObservabilityCallback(TrainerCallback):
    """采集训练指标、轨迹数据，推送到 Observability Bus"""
    def on_step_end(self, args, state, control, **kwargs):
        self.bus.emit_metrics(state)
    def on_log(self, args, state, control, logs=None, **kwargs):
        self.bus.emit_logs(logs)
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        self.bus.emit_eval(metrics)

# 扩展点 2: reward_func — 多维 Reward 组合
class ForgeRewardComposer:
    """组合 rule-based + LLM-as-Judge + downstream outcome"""
    def __call__(self, completions, **kwargs):
        rewards = []
        for r in self.reward_sources:
            rewards.append(r.evaluate(completions))
        return self.aggregate(rewards)  # 加权组合

# 扩展点 3: Environment Wrapper — 环境可控性
class ForgeEnvWrapper(OpenEnvBase):
    """在 OpenEnv 之上增加版本锁定、容错、监控"""
    def step(self, action):
        with self.circuit_breaker:
            obs, reward, done, info = self.inner_env.step(action)
        self.observability.record_step(action, obs, reward)
        return obs, reward, done, info
```

### 1.8 可行性评估

| 设计要素 | 可行性 | 依赖 | 风险 |
|----------|--------|------|------|
| 模块化 pipeline + State Artifact | 高 | 纯工程设计 | 接口设计需要迭代 |
| 离线阶段 (SFT/DPO) | 高 | TRL 已完备 | 几乎无风险 |
| 在线阶段 agent loop | 中 | TRL GRPOTrainer + OpenEnv | GRPO 多轮 bias 问题尚在研究中 |
| 组件级容错 (circuit breaker) | 高 | 标准工程模式 | 需要调参（超时、重试次数） |
| Episode 级隔离 | 高 | asyncio / multiprocessing | 资源管理需注意 |
| LLM-as-Judge 集成 | 中 | 需要 Judge API 稳定 | Judge 一致性、成本控制 |
| MCP 工具集成 | 中 | MCP 协议标准化程度 | 工具行为不确定性 |
| 可观测性 Layer 1-2 | 高 | TRL Callback + 简单存储 | 工程量可控 |
| 可观测性 Layer 3-4 | 中 | 需要实现检测算法 | energy loss/ICDS 集成需验证 |
| 环境版本锁定 | 高 | Docker image + pip freeze | 个人开发者环境多样性 |
| 状态快照/fork (CRIU) | 低 | CRIU 跨平台支持差 | Windows/macOS 不可用，MVP 跳过 |
| 金丝雀轨迹漂移检测 | 中 | 需要基线数据 + 统计检验 | 阈值设定需经验 |

**总体判断**：

- **离线阶段**：TRL 已经铺好路，Forge 做 recipe 封装 + 数据接入即可，可行性高
- **在线阶段**：核心挑战在于 agent loop 的稳定性工程。组件容错、episode 隔离、自动降级这三层防护是 MVP 必须有的。可观测性可以从 Layer 1-2 开始，Layer 3-4 逐步迭代
- **环境可控性**：MVP 阶段做版本锁定 + 组件容错即可，快照/fork 等重型能力放后续
- **最大风险**：GRPO 在多轮 agent loop 中的训练稳定性（turn-level credit assignment、self-inclusion bias），这是学术界仍在研究的问题，Forge 需要密切跟踪 TRL 和社区的进展

### 1.9 现有项目源码对比分析

> 以下分析基于对 TRL、GEM、OpenTinker、Agent Lightning、AgentGym-RL、ARES 六个项目源码的深度阅读。

#### 1.9.1 Pipeline 能力对比

Forge 第一章设计了一个模块化 pipeline（Data Prep → Offline Train → Online Train → Export & Eval），模块间通过 StateArtifact 传递状态。现有项目在这方面的实现情况：

| 项目 | Pipeline 编排 | 阶段串联 (SFT→RL) | 中间状态管理 | 评价 |
|------|--------------|-------------------|-------------|------|
| **TRL** | 无 | 手动 save/load checkpoint | 无标准化状态对象 | 每个 Trainer 独立，串联靠用户脚本 |
| **Agent Lightning** | 有（隐式） | `initial_resources` 传递起始状态 | `LightningStore` 统一管理 resources/spans/rollouts | **最接近 Forge 设计**，但无显式 pipeline DAG |
| **OpenTinker** | 无 | 不支持 | 无跨阶段状态 | 单次训练 run，client→scheduler→server 线性流程 |
| **GEM** | 无 | 不涉及（纯环境层） | 无 | 环境库，不负责训练编排 |
| **AgentGym-RL** | 弱 | SFT trainer 独立存在，无自动串联 | checkpoint resume 恢复训练状态 | `RoundsScheduler` 是唯一的阶段性概念 |
| **ARES** | 无 | 不涉及（纯环境层） | 无 | 环境+评估框架，不负责训练 |

**关键发现**：

- **没有任何项目实现了显式的多阶段 pipeline 编排**。TRL 的 SFT→DPO→GRPO 串联完全靠用户手动 save/load。
- **Agent Lightning 的 LightningStore 是最接近 Forge StateArtifact 的设计**：它用 immutable versioned resources 管理模型权重/prompt 模板/LLM endpoint，算法每轮迭代发布新 resources，runner 自动拉取最新版本。但它没有跨训练阶段的编排。
- **AgentGym-RL 的 RoundsScheduler 是唯一的 curriculum 机制**：通过 `StepRoundsScheduler` 逐步增加 agent-environment 交互轮数（如 8→12→15），但仅限于 horizon 长度这一个维度。
- **Forge 的 StateArtifact 设计是独特的**——没有现有项目定义了一个包含模型状态+训练状态+环境状态+可观测性状态的统一中间对象。

#### 1.9.2 可观测性对比

```mermaid
graph LR
    subgraph L1["Layer 1: Metrics"]
        TRL_M["TRL<br/>reward/KL/entropy/clip_ratio<br/>tool call freq/failure freq<br/>profiling per phase"]
        AGL_M["Agent Lightning<br/>LightningStore spans<br/>Dashboard: rollouts/traces/<br/>resources/workers"]
        OT_M["OpenTinker<br/>game stats per step<br/>timing metrics<br/>MFU"]
        AGR_M["AgentGym-RL<br/>score/rounds/rewards<br/>timing/MFU/GPU mem"]
    end

    subgraph L2["Layer 2: Traces"]
        TRL_T["TRL<br/>completion parquet files<br/>Weave eval traces"]
        AGL_T["Agent Lightning<br/>OTel spans with<br/>full parent-child tree<br/>per-rollout trace viewer"]
        OT_T["OpenTinker<br/>JSON/JSONL rollout traces<br/>Weave + MLflow tracing"]
        AGR_T["AgentGym-RL<br/>JSON conversation dumps<br/>per step per GPU"]
    end

    subgraph L3["Layer 3: Diagnostics"]
        None_["所有项目: 无"]
    end

    subgraph L4["Layer 4: Alerts"]
        None2_["所有项目: 无"]
    end
```

| 项目 | Metrics | Traces | Diagnostics | Alerts | 总评 |
|------|---------|--------|-------------|--------|------|
| **TRL** | 丰富（reward/KL/entropy/clip/profiling） | completion parquet + Weave eval | 无 | 无 | Metrics 最全，但无结构化 trace |
| **Agent Lightning** | OTel spans + Dashboard UI | **最强**：完整 span tree，parent-child 关系，per-rollout 查看 | 无 | 无 | **唯一有 trace viewer 的项目** |
| **OpenTinker** | game stats + timing + MFU | JSON/JSONL rollout traces + Weave/MLflow | 无 | 无 | 多后端支持，但无实时 UI |
| **AgentGym-RL** | score/rounds/timing/MFU/GPU mem | JSON conversation dumps | 无 | 无 | 指标覆盖好，trace 原始 |
| **GEM** | EpisodeTrackingWrapper（step count + cumulative reward） | 无 | 无 | 无 | 最弱 |
| **ARES** | StatTracker（timing） | 无 | 无 | 无 | 最弱（纯环境层） |

**关键发现**：

- **Layer 3（Diagnostics）和 Layer 4（Alerts）在所有项目中完全空白**。没有任何项目实现了 reward hacking 检测、Echo Trap 检测、环境漂移检测、策略坍缩检测或自动告警。这验证了 `ref.md` 的核心判断——"中间层几乎不存在"。
- **Agent Lightning 的可观测性最强**：基于 OpenTelemetry 的 span 系统 + React Dashboard，是唯一提供 trace viewer UI 的项目。Forge 应重点参考其 `emitter → tracer → LightningStore → Dashboard` 的数据流架构。
- **TRL 的 metrics 最丰富**：reward/KL/entropy/clip_ratio/profiling 等指标覆盖全面，但全部是 scalar metrics，无结构化 trace。Forge 通过 TrainerCallback 可以直接获取这些指标。

#### 1.9.3 容错能力对比

| 项目 | Episode 级隔离 | 组件级容错 | 训练级保护 | 自动降级 |
|------|---------------|-----------|-----------|---------|
| **TRL** | 无（一个 episode 失败 → 整个 step 崩溃） | tool call 有 try/except | 无 | 无 |
| **Agent Lightning** | **最强**：rollout 级 try/except，失败标记 `"failed"`，不影响其他 rollout | attempt 级重试（`max_attempts` + `retry_condition`），watchdog 健康检查（timeout/unresponsive 检测），内存压力自动 evict | 无 | 无 |
| **OpenTinker** | 无 | HTTP client 1000 次重试，reward 函数 3 次重试 | 无 | 无 |
| **AgentGym-RL** | 有：单个 trajectory 异常 → score=0，继续其他 trajectory | env client 连接重试（10 次） | 无 | 无 |
| **GEM** | 无（AsyncVectorEnv 一个 env 失败 → 整个 batch 失败） | code execution timeout，Docker container cleanup | 无 | 无 |
| **ARES** | 无 | Container Janitor（atexit 清理），LLM client 3 次重试 | 无 | 无 |

**关键发现**：

- **Agent Lightning 的容错设计最完善**，也最接近 Forge 1.5 节设计的三层防护：
  - 它有 rollout 级隔离（≈ Forge 的 episode 级隔离）
  - 它有 attempt 级重试 + watchdog 健康检查（≈ Forge 的组件级容错）
  - 但它**没有训练级保护和自动降级**（Forge 设计的第三层）
- **TRL 的容错几乎为零**——`rollout_func` 是实验性 API，环境失败直接崩溃训练。这是 Forge 最大的增值空间。
- **没有任何项目实现了自动降级策略**（在线→离线回退、Judge 切换）。这是 Forge 设计中完全独特的能力。

#### 1.9.4 环境可控性对比

| 项目 | 容器化 | 接口标准化 | 版本化 | 状态快照 | 漂移检测 | 确定性保证 |
|------|--------|-----------|--------|---------|---------|-----------|
| **TRL + OpenEnv** | Docker/HF Spaces | Gymnasium API | 无 | 无 | 无 | 无 |
| **GEM** | Docker（DockerEnv） | Gym-like（text in/out） | 无 | 部分（ad-hoc get_state/set_state） | 无 | 弱（全局 RNG，非线程安全） |
| **OpenTinker** | 无（HTTP 远程环境） | AbstractGame（reset/step） | 无 | 无 | 无 | 无 |
| **AgentGym-RL** | 无（外部 AgentGym 服务器） | AgentGym HTTP API | 无 | 无 | 无 | 无 |
| **ARES** | Docker + Daytona 云容器 | dm_env 协议 | 无 | 无 | 无 | 无 |
| **Agent Lightning** | 无（agent 自带环境） | 无标准环境 API | 无 | 无 | 无 | 无 |

**关键发现**：

- **环境版本化、状态快照、漂移检测在所有项目中完全空白**。这再次验证了 `ref.md` 和 `existing-work-survey.md` 的 gap analysis。
- **GEM 是唯一有 get_state/set_state 的项目**，但它是 ad-hoc 的（不在基类上，仅部分环境实现），且没有 snapshot/fork 语义。
- **ARES 的 Container Janitor 模式值得参考**——用 atexit + signal handler 确保容器清理，即使异常退出也不泄漏资源。

#### 1.9.5 Forge 设计的独特价值总结

```mermaid
graph TB
    subgraph Existing["现有项目已覆盖"]
        E1["基础 Metrics<br/>(TRL/AgentGym-RL)"]
        E2["Span-based Tracing<br/>(Agent Lightning)"]
        E3["Rollout 级隔离<br/>(Agent Lightning/AgentGym-RL)"]
        E4["Attempt 级重试<br/>(Agent Lightning)"]
        E5["容器化环境<br/>(GEM/ARES/TRL+OpenEnv)"]
        E6["Horizon Curriculum<br/>(AgentGym-RL)"]
    end

    subgraph ForgeUnique["Forge 独特设计（无人实现）"]
        F1["显式多阶段 Pipeline<br/>+ StateArtifact"]
        F2["Layer 3-4 Diagnostics<br/>reward hacking / Echo Trap /<br/>漂移检测 / 策略坍缩"]
        F3["自动降级策略<br/>在线→离线回退<br/>Judge 切换"]
        F4["环境版本锁定<br/>+ 金丝雀轨迹"]
        F5["闭环控制<br/>检测→响应→验证"]
        F6["多维 Reward 组合<br/>rule + judge + outcome"]
    end

    subgraph ForgeBorrow["Forge 应借鉴的设计"]
        B1["Agent Lightning<br/>OTel span 系统<br/>+ Dashboard UI"]
        B2["Agent Lightning<br/>LightningStore<br/>资源版本化"]
        B3["ARES<br/>Container Janitor<br/>资源清理"]
        B4["AgentGym-RL<br/>RoundsScheduler<br/>curriculum 机制"]
        B5["TRL<br/>丰富的 training metrics<br/>+ profiling"]
    end
```

| Forge 设计要素 | 现有最接近的实现 | Forge 的增量价值 |
|---------------|-----------------|-----------------|
| StateArtifact pipeline | Agent Lightning 的 `LightningStore` resources | 显式跨阶段编排 + 环境/Judge 状态纳入 |
| 三层容错 | Agent Lightning 的 rollout 隔离 + attempt 重试 | 增加训练级保护 + 自动降级（无人实现） |
| 四层可观测性 | Agent Lightning 的 OTel spans + TRL 的 metrics | 增加 Layer 3 诊断 + Layer 4 告警（无人实现） |
| 环境版本锁定 | GEM 的 ad-hoc get_state/set_state | 系统化版本管理 + 金丝雀检测（无人实现） |
| 多维 Reward 组合 | TRL 的 `reward_weights` 多 reward 函数 | 增加 circuit breaker + Judge fallback |
| 闭环控制 | 无 | 完全独特 |

#### 1.9.6 对 Forge 架构的修正建议

基于源码分析，对第一章设计提出以下修正：

1. **借鉴 Agent Lightning 的 OTel span 模型**，而非自建 Observability Bus。Agent Lightning 已经证明 `emitter → tracer → store → dashboard` 的架构可行，且基于 OpenTelemetry 标准。Forge 的 `ForgeObservabilityCallback` 应该 emit OTel spans 而非自定义事件。

2. **StateArtifact 应包含 `resources_version`**，参考 Agent Lightning 的 immutable versioned resources 设计。每次模块输出新 StateArtifact 时，resources 版本自增，下游模块可以精确引用上游的特定版本。

3. **TRL 的 `rollout_func` 是关键集成点但标记为实验性**。Forge 的 `ForgeEnvWrapper` 不应依赖 OpenEnv 的 `step()` API（因为 TRL 的 OpenEnv 集成也是通过 `rollout_func` 实现的），而应直接实现 `rollout_func` callable，在其中封装完整的 agent loop + 容错 + 监控。

4. **Episode 隔离应参考 AgentGym-RL 的模式**：单个 trajectory 异常时 score=0 并继续，而非 Agent Lightning 的 attempt 重试模式。对于个人开发者的单机场景，重试的收益不如快速跳过。

5. **Curriculum 机制应纳入 StateArtifact**：参考 AgentGym-RL 的 `RoundsScheduler`，但扩展为多维度（horizon 长度 + 任务难度 + 环境复杂度），状态保存在 `StateArtifact.curriculum_state` 中。

---

## 二、六个垂类微调场景

以下场景面向个人开发者用 Forge 微调小模型的真实需求。每个场景展示了从离线到在线的渐进路径。

### 场景 1：智能路由 — Subagent Task Dispatcher

**问题**：在多 agent 系统中，用户输入一个任务，需要判断应该分发给哪个 subagent（搜索 agent、代码 agent、分析 agent、写作 agent 等）。用大模型做路由太贵，用关键词匹配太蠢。

**微调目标**：训练一个 1B-3B 的路由模型，输入任务描述，输出最佳 subagent + 置信度。

**数据来源**：
- 历史任务分发记录
- 任务-agent 匹配模式的标注数据

**为什么 RL 比 SFT 好**：
- 路由决策的好坏可以通过下游 agent 的执行结果来验证（天然的 outcome reward）
- SFT 只能学到"历史上怎么分发的"，RL 可以学到"怎么分发效果最好"
- 任务分布会随时间变化（新 agent 加入、任务类型演变），RL 的在线适应能力更强

**Forge 的价值**：
```yaml
forge train \
  --recipe task-router \
  --model Qwen2.5-1.5B \
  --data ./task-logs \
  --reward downstream-success-rate \
  --gpus 1
```

**效果预期**：
- vs 关键词/规则匹配：准确率从 ~70% → 90%+
- vs GPT-4 路由：准确率相当，成本降低 50-100x
- 延迟：< 50ms（1.5B 模型本地推理）

---

### 场景 2：知识库索引匹配 — Resource Retriever

**问题**：给定一个查询（如"找到关于 transformer attention 机制的论文"），需要从多个知识库中定位最相关的资源。传统 embedding 检索召回率不够，大模型 rerank 太贵。

**微调目标**：训练一个 1B-3B 的检索增强模型，输入 query + 候选资源列表，输出排序后的相关资源 + 相关性理由。

**数据来源**：
- 知识库索引（结构化的文档/论文/笔记）
- 知识图谱和分类体系
- 用户历史查询和点击行为

**为什么 RL 比 SFT 好**：
- 检索质量可以通过用户反馈（点击、使用、忽略）作为 reward signal
- 知识库内容持续更新，静态数据集会过时
- RL 可以学到"什么样的匹配逻辑让用户满意"，而非仅仅"历史上匹配了什么"

**Forge 的价值**：
```yaml
forge train \
  --recipe resource-retriever \
  --model Qwen2.5-3B \
  --data ./knowledge-index \
  --reward user-click-through \
  --gpus 1
```

**效果预期**：
- vs BM25/TF-IDF：相关性提升 30-40%
- vs embedding cosine similarity：长尾查询准确率显著提升
- vs GPT-4 rerank：质量接近，成本降低 20-50x

---

### 场景 3：论文结构化摘要 — Paper Digest

**问题**：大量论文 PDF/markdown 需要提取结构化信息：核心贡献、方法、实验结果、局限性。用大模型逐篇处理成本高，用正则/规则提取质量差。

**微调目标**：训练一个 3B-7B 的论文摘要模型，输入论文 markdown，输出结构化摘要（JSON 格式：title, contribution, method, results, limitations, related_work）。

**数据来源**：
- 论文 markdown / PDF
- 已有的结构化分析结果作为标注数据
- 人工校正的高质量摘要作为种子

**为什么 RL 比 SFT 好**：
- 摘要质量可以用多维 verifier 评估：
  - 结构完整性（JSON schema 校验）→ rule-based reward
  - 事实准确性（关键数字/结论是否与原文一致）→ rule-based reward
  - 信息密度（摘要是否涵盖了核心内容）→ LLM-as-Judge
- SFT 容易学到"模板化"摘要，RL 可以学到"针对不同论文类型调整摘要策略"
- 不同领域的论文结构差异大（ML vs 生物 vs 社科），RL 的适应性更强

**Forge 的价值**：
```yaml
forge train \
  --recipe paper-digest \
  --model Qwen2.5-7B \
  --data ./papers \
  --reward schema-valid + fact-check + llm-judge-density \
  --gpus 2
```

**效果预期**：
- vs 正则/规则提取：结构化准确率从 ~50% → 85%+
- vs GPT-4 提取：质量达到 90%，成本降低 30-50x
- 吞吐：单 GPU 可处理 ~200 篇/小时（3B 模型）

---

### 场景 4：多源信息融合判断 — Conflict Resolver

**问题**：分析多个知识库时，经常遇到信息冲突（不同来源对同一问题的描述矛盾）。需要判断哪个来源更可信、如何融合。用规则难以处理语义级冲突，用大模型成本高。

**微调目标**：训练一个 3B 的冲突检测与解决模型，输入多个来源的相关段落，输出：是否冲突、冲突类型（事实矛盾/时效差异/视角差异）、推荐采信来源及理由。

**数据来源**：
- 跨源分析记录
- 同主题多源内容
- 人工标注的冲突案例

**为什么 RL 比 SFT 好**：
- 冲突判断的正确性可以通过后续验证（查阅权威来源、时间线比对）获得 reward
- 这是一个需要"推理"的任务，不是简单的模式匹配——RL 在推理任务上的泛化优势明显
- 信息冲突的模式会随领域和时间变化，RL 的在线适应能力关键

**Forge 的价值**：
```yaml
forge train \
  --recipe conflict-resolver \
  --model Qwen2.5-3B \
  --data ./conflict-cases \
  --reward resolution-accuracy + reasoning-quality \
  --gpus 1
```

**效果预期**：
- vs 规则匹配：冲突检测 F1 从 ~60% → 85%+
- vs 大模型：判断准确率接近，推理成本降低 20x
- 额外价值：可解释性——模型输出冲突理由，便于人工复核

---

### 场景 5：自适应内容标签 — Auto Tagger

**问题**：内容需要打标签（领域、主题、难度、质量等级），用于分类检索。现有方案要么是人工标注（慢），要么是关键词匹配（粗糙），要么是大模型（贵）。

**微调目标**：训练一个 1B 的多标签分类模型，输入内容 markdown，输出多维标签（领域标签、主题标签、难度等级、质量评分、时效性标记）。

**数据来源**：
- 已有的人工分类结果
- 知识图谱节点作为标签体系
- 用户对内容的使用频率和反馈作为质量信号

**为什么 RL 比 SFT 好**：
- 标签体系会演化（新领域出现、旧标签合并），RL 可以在线适应
- 标签质量可以通过下游检索效果间接评估（打了好标签 → 检索更准 → reward）
- 多标签之间有关联性（"transformer" + "attention" 经常共现），RL 可以学到这种结构

**Forge 的价值**：
```yaml
forge train \
  --recipe auto-tagger \
  --model Qwen2.5-1.5B \
  --data ./content-with-tags \
  --reward tag-accuracy + downstream-retrieval \
  --gpus 1
```

**效果预期**：
- vs 关键词匹配：标签准确率从 ~55% → 85%+
- vs 大模型标注：准确率达到 90%，成本降低 100x
- 延迟：< 30ms（1.5B 模型），可实时标注新收集的内容

---

### 场景 6：Prompt 优化与压缩 — Prompt Distiller

**问题**：在多 agent 系统中，发给大模型的 prompt 往往很长（包含大量上下文、few-shot 示例、指令）。能否训练一个小模型，把冗长的 prompt 压缩成更短但同样有效的版本，或者直接替代大模型完成简单子任务？

**微调目标**：训练一个 3B 的 prompt 压缩/蒸馏模型，输入原始长 prompt + 任务描述，输出压缩后的 prompt 或直接输出答案（当任务足够简单时）。

**数据来源**：
- 历史 prompt-response 对
- 大模型的输出作为 teacher signal
- 压缩后 prompt 的效果对比数据

**为什么 RL 比 SFT 好**：
- 压缩质量可以通过"压缩后 prompt 送给大模型的输出质量"来评估（天然的 outcome reward）
- 不同任务类型的最优压缩策略不同，RL 可以学到自适应压缩
- 存在明确的优化目标：在保持输出质量的前提下，最小化 token 数

**Forge 的价值**：
```yaml
forge train \
  --recipe prompt-distiller \
  --model Qwen2.5-3B \
  --data ./prompt-response-pairs \
  --reward output-quality-preserved + token-reduction \
  --gpus 2
```

**效果预期**：
- Prompt 长度压缩 40-60%，输出质量损失 < 5%
- 简单子任务直接由小模型完成，绕过大模型调用
- 整体 token 成本降低 30-50%

---

## 三、六个场景的统一分析

### 3.1 场景共性

```mermaid
graph LR
    subgraph Input["输入来源"]
        D1["用户数据"]
        D2["标注数据"]
        D3["行为反馈"]
    end

    M["小模型<br/>1B - 7B"]

    subgraph Reward["Reward 信号"]
        R1["下游效果验证"]
        R2["Rule-based verifier"]
        R3["LLM-as-Judge"]
    end

    D1 -->|训练数据| M
    D2 -->|训练数据| M
    D3 -->|训练数据| M
    R1 -.->|优化信号| M
    R2 -.->|优化信号| M
    R3 -.->|优化信号| M
```

六个场景可以归纳为三类 reward 模式：

| Reward 类型 | 适用场景 | 实现复杂度 |
|-------------|----------|------------|
| Rule-based (确定性验证) | 路由准确率、标签 F1、JSON schema 校验 | 低 |
| Downstream outcome (下游效果) | 检索点击率、压缩后输出质量 | 中 |
| LLM-as-Judge (语义评估) | 摘要质量、冲突解决推理质量 | 高 |

### 3.2 Forge 应该优先支持哪些场景？

按"价值 × 可行性"排序：

| 优先级 | 场景 | 理由 |
|--------|------|------|
| P0 | 场景 1: 智能路由 | reward 明确（路由准确率），模型小（1.5B），见效快 |
| P0 | 场景 5: 自适应标签 | reward 明确（标签准确率），模型小（1.5B），数据现成 |
| P1 | 场景 2: 知识库索引 | 需要用户反馈闭环，但价值极高 |
| P1 | 场景 3: 论文摘要 | 需要多维 reward 组合，但需求普遍 |
| P2 | 场景 4: 冲突解决 | 推理任务，RL 优势大但数据构造难 |
| P2 | 场景 6: Prompt 压缩 | 创新性强但评估体系复杂 |

---

## 四、现有技术栈与 Forge 的映射

### 4.1 TRL 作为训练基底

| TRL 已提供 | Forge 需要补充 |
|------------|---------------|
| GRPOTrainer | Recipe 封装（一条命令启动） |
| DPOTrainer | 通用数据接入层 |
| SFTTrainer | 多维 Reward 组合框架 |
| TrainerCallback | 训练时可观测性 (方向 A) |
| vLLM 集成 (rollout) | 环境可控性 (方向 C) |
| LoRA/QLoRA | 个人开发者友好的 CLI |
| OpenEnv 集成 | 自动化评估与对比 |

### 4.2 OpenEnv / GEM / OpenTinker 的角色

| 项目 | 在 Forge 中的角色 | 具体用途 |
|------|-------------------|----------|
| **OpenEnv** | 环境运行时基底 | 提供沙箱隔离、Gymnasium API、环境 Hub |
| **GEM** | 接口设计参考 | 环境与训练框架解耦的 API 设计 |
| **OpenTinker** | 架构参考 | 关注点分离（算法/执行/环境）的设计模式 |
| **Agent Lightning** | 集成参考 | 最小侵入式 RL 训练的实现方式 |

### 4.3 Forge 的分层架构

```mermaid
graph TB
    CLI["Forge CLI<br/>forge train --recipe name --model model --gpus n"]

    subgraph Recipe["Recipe Layer（场景封装）"]
        R1["task-router"]
        R2["paper-digest"]
        R3["auto-tagger"]
        R4["custom"]
    end

    subgraph Core["Training Core"]
        Reward["Reward Composition<br/>rule-based | outcome | llm-as-judge"]
        TRL["TRL<br/>GRPOTrainer / DPOTrainer / SFTTrainer"]
        Env["Environment Layer（OpenEnv Extension）<br/>versioning | circuit breaker | canary | API mock"]
        Data["Data Layer（通用数据接入）"]
        Reward <--> TRL
        TRL <--> Env
        Env <--> Data
    end

    Obs["Observability Layer（跨层）<br/>reward monitoring | trace viewer | drift detection | alerts"]

    CLI --> Recipe
    Recipe --> Core
    Core -.->|streaming| Obs
```

---

## 五、关键决策点

### 5.1 先 SFT/DPO 还是先 RL？

**建议：MVP 先支持 SFT + DPO，第二版加 GRPO。**

理由：
- 个人开发者的第一需求是"能跑起来"，SFT/DPO 门槛最低
- SFT/DPO 的结果可以作为 GRPO 的初始化 policy（冷启动）
- 先积累用户和场景，再做 RL 的复杂度封装

### 5.2 环境可控性的优先级

**建议：MVP 阶段简化为"环境版本锁定"，快照/fork 放后续。**

理由：
- 六个场景中，大部分不需要复杂的环境交互（不是 coding agent 那种需要沙箱执行的场景）
- 版本锁定（Docker image + pip freeze）已经能解决 80% 的确定性问题
- CRIU 快照在 Windows/macOS 上支持差，个人开发者环境多样

### 5.3 可观测性的优先级

**建议：MVP 阶段做 reward 分布监控 + 基础 trace viewer。**

理由：
- 个人开发者最关心的是"训练有没有在变好"
- Reward 分布 + loss 曲线 + 简单的 episode 查看器就能满足 80% 需求
- 行为聚类、能力矩阵等高级功能放后续

---

## 六、参考资料

- [SFT memorizes, RL generalizes](https://aiwithmike.substack.com/p/sft-memorizes-rl-generalizes)
- [GRPO on 1.5B models](https://arxiv.org/html/2503.16219)
- [LLM-as-Judge practical guide](https://hamel.dev/blog/posts/llm-judge/)
- [DPO vs GRPO comparison](https://anukriti-ranjan.medium.com/preference-tuning-llms-ppo-dpo-grpo-a-simple-guide-135765c87090)
- [RAG vs Fine-tuning tradeoffs](https://www.trantorinc.com/blog/rag-vs-fine-tuning)
- [Small LLMs for government data](https://www.govtech.com/voices/using-secure-small-language-models-to-navigate-big-data-sets)
- [Hybrid chatbot stack with intent routing](https://aipmguru.substack.com/p/the-hybrid-chatbot-stack-when-to)
- [InstructGPT: small model + RL beats large model](https://arxiv.org/abs/2203.02155)
- [Turn-Level Credit Assignment for GRPO](https://arxiv.org/html/2512.17008v1)
- [TRLOO: Unbiased Multi-Turn GRPO](https://huggingface.co/papers/2602.05885)
- [Fission-GRPO: Multi-Turn Tool Error Recovery](https://huggingface.co/papers/2601.15625)
- [OpenEnv: Meta + HuggingFace Environment Hub](https://huggingface.co/openenv)
