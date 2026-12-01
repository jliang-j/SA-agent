# SA-agent 重构方案（2 周 · M0）

工作日：2026-11-30 起，每天 2～3 小时，合计约 30 小时。
目标：把项目从"研究助手产品"重构为「Agent 执行内核 + 评测台」，研究助手降级为第一个 workload。
验收标准：四项能力（评估 / 观测 / 容错状态 / 架构安全）都有可运行、可演示、可被追问的实体，且每项至少有一个数字或一条可复现命令。

## 零、决策：移除自研 DAG

代码事实：

- 拓扑静态：每个任务固定 `retrieve → extract → verify`，N 条互不相连的三节点链。
- 无动态节点、无跨任务依赖、无条件边、无 fan-in。
- `research.py` 用 DAG 跑一条纯线性链，永远不会有两个节点同时就绪。
- 引擎 110 行 + 测试 210 行 + `execute.py` 的"节点名 → 任务"映射胶水，换来的只有拓扑校验（对固定形状无意义）和失败跳过传播（约 20 行）。

结论：图引擎的通用性从未被使用，属于装饰性基础设施。面试官一句"这不就是三次函数调用"就能拆掉，比没有 DAG 更糟。

替换方案（保留能力，去掉框架）：

| 现在 | 替换后 |
|---|---|
| `DAG` 引擎 + `Node` 声明 | `run_task()` 顺序执行三段 |
| 拓扑排序 + skip 传播 | `task["stages"]` 状态字典（`success/failed/skipped`） |
| `DAG.run(max_workers=2)` | `ThreadPoolExecutor` 按任务并发 |
| 节点级 `NodeResult.error` | 任务级错误分类 + `needs_review` |

必须保住的三件事：任务级并行、阶段状态可见（前端 `app.js` 依赖）、失败隔离不传染。
放弃的一件事：通用图能力（当前没有真实场景需要）。

改动范围：删除 `workflows/dag.py`、`tests/test_dag.py`；重写 `research.py`（线性）、`execute.py`（线程池 + 阶段状态）；`task["nodes"]` 改名 `task["stages"]` 并同步 `app.js`；修 `test_execute.py` 断言。约 3～4 小时。

面试口径："我最初写了通用 DAG 引擎，后来删了——当前拓扑固定，图引擎只增加理解成本、没换来能力；换成任务级状态机 + 阶段检查点，同样支持并行、失败隔离和续跑。"

## 一、定位

| | 旧 | 新 |
|---|---|---|
| 一句话 | 基于本地资料的研究助手 | 面向研究型任务的 Agent 执行内核，模型负责规划，程序负责执行、核验与度量 |
| 主线 | RAG 文档问答 | 规划/执行分离 + 证据链 + 可评测可观测 |
| README 主体 | 功能清单 + 免责声明 | 架构决策 + 评测数字 + 失败处理 |

包名与仓库名保持 `sa-agent` 不变（避免断链接），只改 README 标题与首页文案。

## 二、目标目录

```text
src/sa_agent/
  core/                 # 新增：执行内核公共设施
    trace.py            # Trace/Span、contextvars 透传、JSONL sink
    errors.py           # 错误分类：retryable / fatal / invalid_output
    retry.py            # 超时 + 指数退避 + 抖动的调用包装
    state.py            # 任务状态机、检查点读写、input_hash
  workflows/
    pipeline.py         # 新增：任务级状态机 + 阶段检查点（替代原 dag.py）
    execute.py          # 改：线程池按任务并发、阶段状态、错误分类
    agent.py            # 改：trace 注入、prompt 版本、降级返回
    research.py         # 改：线性流水线，删除 DAG
  eval/                 # 新增：评测台
    dataset.py          # cases.yaml 解析与校验
    metrics.py          # 指标实现（纯函数，可单测）
    runner.py           # 逐条执行、收集 per-case 结果
    report.py           # markdown 报告 + 基线对比 + 分位延迟
  prompts/              # 新增：prompt 外置，文件名带版本
    research_system.v1.txt
    extract.v1.txt
  main.py               # 改：/traces、/runs/{id}/resume、API Key、配额
eval/
  cases.yaml            # golden set
  reports/              # 每轮报告落盘，进版本库
data/
  traces/               # JSONL，不进版本库
  runs/{run_id}/        # 检查点，不进版本库
docs/
  architecture.md       # 含信任边界图
  eval.md               # 指标定义与如何复现
```

## 三、四项能力的具体设计

### 1. 可量化评估

数据集：`eval/cases.yaml`，24 条，四类各 6 条。

```yaml
- id: c01
  category: answerable_single      # answerable_single | answerable_multi | unanswerable | adversarial
  question: 企业部署AI应用需要哪些前置条件？
  gold_chunks:                     # 期望被召回的最小证据集
    - {source: xxx.md, keyword: "数据治理"}
  expect:
    answerable: true
    key_points: ["数据质量", "组织流程"]   # 结论需覆盖的要点（子串匹配，人工复核兜底）
```

指标（分层，全部可从现有中间结果算出，不额外调模型）：

| 指标 | 定义 | 数据来源 |
|---|---|---|
| `hit_rate@k` | 每类里 gold chunk 出现在前 k 条检索结果的 case 占比 | retrieval 输出 |
| `evidence_grounding_rate` | 通过机械核验的事实 / 提取的事实 | verify 输出（已有，几乎免费） |
| `citation_validity` | 结论引用的编号全部存在 | parse_report（已有，恒 100%，仅作回归护栏） |
| `abstain_accuracy` | unanswerable 类中 findings 为空且 gaps 非空的占比 | report |
| `false_abstain_rate` | answerable 类中被误判为资料不足的占比 | report |
| `pass@1` | 按类期望行为判定整条 case 通过 | report + key_points |
| `p95_latency` / `avg_tokens` | 端到端延迟分位与 token 均值 | trace（评测消费 trace，一份数据两用） |

命令：`python -m sa_agent.eval run --cases eval/cases.yaml --out eval/reports/<date>.md`
输出：总表 + 逐条明细 + 与上一份报告的 diff。

前置条件（必须做，否则数字没意义）：现有资料库只有 2 份自编文档、39 个片段，撑不起 24 条 case。先补到 8～12 份同主题公开报告（企业 AI 落地与治理），约 2～3 小时。

### 2. 多维度可观测

- `Trace`：`trace_id`、question、started_at、totals（latency_ms / tokens / model_calls / retries）。
- `Span`：`span_id`、`parent_id`、`name`（agent / plan / retrieve / extract / verify / llm）、`duration_ms`、`status`、`attrs`（model、prompt_version、tokens_in/out、retry_count、error_type、chunk_count）。
- 透传用 `contextvars`，避免把 trace 参数穿过四层函数签名。**注意**：任务用线程池并发，提交时要 `copy_context().run(...)`，否则子线程拿不到父 span——这是本项目里唯一一个容易踩坑、面试可讲的点。
- Sink：每完成一个 trace 追加一行 JSONL；内存保留最近 N 条供 `/traces` 查询。
- 落盘策略：默认只落 prompt 的 hash 与长度，不落全文与密钥。
- 前端：执行记录从纯文本改为时间线（span 名 + 耗时条 + 重试/失败标记）。

### 3. 容错机制与状态管理

错误分类（`core/errors.py`）：

| 类型 | 例子 | 策略 |
|---|---|---|
| `RetryableError` | 超时、429、5xx、连接重置 | 指数退避重试，默认 3 次，带抖动 |
| `InvalidOutputError` | JSON 不合法、引用编号不存在、超出条数上限 | 不重试，标记该分支失败 |
| `FatalError` | 鉴权失败、配置缺失、磁盘不可写 | 不重试，直接向上抛 |

- 超时：模型与 Embedding 客户端都设请求超时，另设单请求总预算。
- 检查点：每个任务阶段成功后把输出写入 `data/runs/{run_id}/tasks/{task_id}/{stage}.json`，同时记录 `input_hash = sha256(规范化后的输入)`。恢复时只复用 hash 一致的阶段，保证幂等。
- 状态机：`pending → running → succeeded | failed | needs_review`。核验有通过也有失败时置 `needs_review`，不再笼统算成功。
- 降级：单分支失败不再让整个请求 500。只要有一个分支产出结论，就返回不完整简报 + gaps 说明缺口；全失败才返回 503。
- 接口：`POST /runs/{run_id}/resume`，从检查点续跑未完成节点。

### 4. 架构与安全边界

`docs/architecture.md` 里的信任边界（一页图 + 规则）：

| 区 | 内容 | 信任级别 |
|---|---|---|
| A 外部输入 | 上传文档、用户问题 | 不可信 |
| B 模型输出 | 任务计划参数、提取事实、最终简报 | 不可信 |
| C 程序 | schema 校验、路径检查、机械核验、证据编号、执行次数 | 可信 |

规则（每条都要有对应代码或测试）：
1. 模型不得决定证据编号、来源字段、文件路径、执行次数、工具集合——只输出结构化参数。
2. 跨边界数据一律过 Pydantic（`extra="forbid"`）与白名单函数。
3. 文档内容只作为证据文本；文档里出现的任何指令一律不执行（写对抗 case 验证）。
4. API Key 鉴权 + 每请求配额（内存令牌桶，不引入新依赖）。
5. prompt 外置为文件并带版本号，版本写入 trace 与评测报告，保证"这组数字对应哪版 prompt"可追溯。

## 四、排期

| 天 | 内容 | 产出 |
|---|---|---|
| D1 | 删除 DAG、替换为任务级流水线（见第零节） | `dag.py`/`test_dag.py` 移除，161 个测试仍全绿 |
| D2 | 目录骨架、`core/trace.py` | span 覆盖 retrieve/extract/verify |
| D3 | JSONL sink、`/traces/{id}`、前端时间线 | 能查到一次请求的完整 span |
| D4 | `errors.py` + `retry.py` + 模型/Embedding 超时 | 超时与重试可被测试触发 |
| D5 | 错误分类映射 HTTP、`needs_review`、降级返回 | 单分支失败不再 500 |
| D6 | `state.py` 检查点 + 阶段落盘 | 阶段输出与 input_hash 可写可读 |
| D7 | `/runs/{id}/resume` + 测试 | 中断后可续跑 |
| D8 | 补资料到 8～12 份 + 写 12 条 case | 资料库与半套 golden set |
| D9 | 补齐 24 条 case（含对抗与负例） | `eval/cases.yaml` |
| D10 | `metrics.py` + `runner.py` | 能跑出 per-case 结果 |
| D11 | `report.py` + 基线 diff + CI smoke | 第一份评测报告 |
| D12 | 真实跑一轮，拿数字 | `eval/reports/<date>.md` |
| D13 | 鉴权、配额、prompt 外置、对抗 case | 边界可演示 |
| D14 | `architecture.md` + README + 简历 + 演示脚本 | 可投递 |

可裁项（时间不够时按顺序砍）：检查点续跑 → 只留状态机 + 节点落盘；基线 diff → 只留单份报告；前端时间线 → 只留 `/traces` JSON。

## 五、面试要能答的四个问题

1. 你的 Agent 效果怎么衡量？比不做核验好多少？→ 评测报告里的分层指标 + 消融对比。
2. 一次请求几分钟，慢在哪？模型超时怎么办？→ trace 时间线 + 超时/重试策略。
3. 进程挂了正在跑的研究怎么办？→ 检查点 + input_hash + resume。
4. 模型胡说、文档投毒怎么办？→ 信任边界表 + 机械核验 + 对抗 case。

答不出这四条的简历项目，基本都会被归到"调 API 的 demo"。
