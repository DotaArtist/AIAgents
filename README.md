# AIAgents

基于 [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) 与 Langfuse 的 Agent 骨架：同一个 Agent，可以通过命令行、HTTP API 或轨迹合成工作台使用，每一轮都会在 Langfuse 里留下一条 trace。

## 组件

| 组件 | 作用 | 来源 |
|---|---|---|
| `claude-agent-sdk` | 驱动 Claude Code CLI 执行任务 | PyPI，CLI 随包分发，是原生二进制，不需要 Node |
| `langfuse` | OTel SDK 加 OTLP/HTTP 导出器，把 span 送到 Langfuse | PyPI |
| `openinference-instrumentation-claude-agent-sdk` | 自动给 `query()` 调用埋点 | PyPI |
| `fastapi` + `uvicorn` | HTTP API | PyPI |
| `nicegui` | 轨迹合成工作台的界面 | PyPI，属于 `workbench` 依赖组，`uv sync` 默认安装 |
| 模型凭据 | `ANTHROPIC_API_KEY`，或 `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` | 你在 `.env` 里填 |
| Langfuse 项目 key | trace 的存储和查询后端 | 你在 `.env` 里填 |

```
cli / http api ──────────────► AgentRunner ──► claude_agent_sdk.query() ──► Claude Code CLI ──► 模型 API
                                  ▲                    │
轨迹合成工作台 ─► 合成核心 ────────┘                    └─ OpenInference 埋点 ─┐
                 （模拟用户 / 人工审批）                                      │
                                  └─ Tracing：每轮一个根 span ──────────────┴─► Langfuse（OTLP/HTTP）
```

## 快速开始

```bash
uv sync
cp .env.example .env      # 填模型凭据和 Langfuse key
uv run aiagents doctor    # 检查 Python、CLI、凭据、Langfuse 连通性
uv run aiagents trace-check   # 向 Langfuse 上报一条合成 trace 并读回逐字段核对
uv run aiagents run "总结这个项目的结构"
uv run aiagents-workbench      # 轨迹合成工作台；没有模型凭据时也能先演练
```

`doctor` 只检查环境，不调用模型。`trace-check` 不调用模型，会在 Langfuse 里留下一条标签为 `aiagents`、`selftest` 的测试 trace。工作台不需要 Langfuse。

## 模型接入

两种方式二选一，都在 `.env` 里配置。

**Anthropic 官方 API**

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
```

**自定义 Anthropic 兼容端点**（以智谱 GLM 为例）

```dotenv
ANTHROPIC_BASE_URL=https://open.bigmodel.cn/api/anthropic
ANTHROPIC_AUTH_TOKEN=你的 GLM Coding Plan key
ANTHROPIC_DEFAULT_HAIKU_MODEL=glm-4.7
ANTHROPIC_DEFAULT_SONNET_MODEL=glm-5.2[1m]
ANTHROPIC_DEFAULT_OPUS_MODEL=glm-5.2[1m]
```

所有 `ANTHROPIC_*` 和 `CLAUDE_CODE_*` 变量都会原样转给 CLI 子进程，`CLAUDE_CODE_SESSION_ID` 和 `CLAUDE_CODE_ENTRYPOINT` 除外。自定义端点模式下如果同时设置了 `ANTHROPIC_AUTH_TOKEN` 和 `ANTHROPIC_API_KEY`，后者不会被转发。

自定义端点的代价：Anthropic 官方不支持把 Claude Code 指向非 Claude 模型；`auto` 权限模式在端点之后会退化为询问或拒绝；费用按 Claude 的价格表估算，对其他模型不准。

## 命令行

```bash
uv run aiagents run "任务描述"                 # 单次任务，流式输出
uv run aiagents run "任务描述" --yes           # 自动批准需要确认的工具
uv run aiagents run "任务描述" --json          # stdout 只输出最终结果的 JSON
uv run aiagents run "任务描述" --resume <会话 id>
uv run aiagents chat                           # 多轮会话，/reset 新建，/exit 退出
uv run aiagents doctor                         # 环境自检
uv run aiagents trace-check                    # 验证 Langfuse trace 链路
```

`--cwd` 指定工作目录，`--mode` 指定权限模式，`--model` 指定模型。agent 的正文写到 stdout，工具调用、审批记录和结果摘要写到 stderr。任务失败时退出码为 1。

## HTTP API

```bash
uv run aiagents-api --host 127.0.0.1 --port 8000
```

| 接口 | 说明 |
|---|---|
| `GET /healthz` | 存活检查 |
| `POST /v1/run` | 单次任务，返回结果 JSON |
| `POST /v1/chat` | 单轮对话，以 SSE 返回逐条事件 |

请求体三个接口共用：

```json
{
  "prompt": "列出当前目录的文件",
  "session_id": "上一轮返回的会话 id，可省略",
  "user_id": "写入 trace 的用户标识，可省略",
  "cwd": "相对工作区根目录的路径，可省略",
  "auto_approve": false,
  "permission_mode": "default"
}
```

```bash
curl -s -X POST localhost:8000/v1/run -H 'Content-Type: application/json' \
  -d '{"prompt":"列出当前目录的文件","auto_approve":true}'

curl -N -X POST localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"prompt":"你好"}'
```

- **HTTP 200 不代表任务成功**，必须看返回里的 `is_error`。失败时 `text` 是原因。
- `auto_approve` 为 `false`（默认）时，需要确认的工具调用一律拒绝，服务端不会停下来等人。
- `cwd` 必须位于 `AIAGENTS_WORKSPACE_ROOT` 之内，否则返回 400。
- 设置 `AIAGENTS_API_KEY` 后，`/v1/*` 需要 `Authorization: Bearer <key>` 或 `X-API-Key` 请求头。
- 服务默认只监听本机。会话由 Claude Code 自己持久化，服务可以无状态重启。

SSE 的事件类型：`system`、`text_delta`、`thinking_delta`、`assistant`、`tool_use`、`tool_result`、`permission`、`result`、`error`。每一轮以 `result` 或 `error` 结束；任务失败时两者都会出现，`result` 带完整字段，`error` 带 SDK 的异常信息。`result` 里附有 `trace_id` 和 `trace_url`。

## 轨迹合成工作台

多轮 Agent 轨迹合成的人机协同数据工作台（a human-in-the-loop workbench for multi-turn agent trajectory synthesis）。它叠在 `AgentRunner` 之上，不改动 Agent、命令行和 HTTP API：每段对话由「种子 → 模拟用户与 Agent 交替 → 人工审批与接管 → 审阅 → 导出」组成。

```bash
uv run aiagents-workbench            # http://127.0.0.1:8060
uv run aiagents-workbench --demo     # 即使配置了模型，也只用内置脚本
```

没有模型凭据时，它以**演练模式**启动：流程完整可用，但 Agent 的回复和模拟用户的发言都来自内置脚本，不调用模型。配置齐全后自动是 **Live 模式**：Agent 走真实的 Claude Agent SDK，模拟用户走一个 Anthropic 兼容的模型端点。页头上会显示当前是哪种模式，以及 Live 模式还缺什么。

### 四个页签

| 页签 | 做什么 |
|---|---|
| 合成 | 选种子、每个种子的对话数和最大轮数，开始一段任务。多段对话同时进行，右侧按步显示轨迹：用户发言、Agent 的思考与正文、工具调用与返回、审批记录 |
| 审阅 | 对已经结束的对话给出结论（接受 / 拒绝）、评分、标签和备注，按结论筛选，逐条翻看 |
| 种子 | 增删改画像、场景和期望结果，改动即时保存 |
| 导出 | 按结论勾选，导出 OpenAI chat 格式的 JSONL，可以先预览前几行 |

人工在环都发生在「合成」页签：

- Agent 请求工具时停在一张审批卡片上等人。可以「允许」「拒绝」「该工具本次总是允许」，或把本段对话设为全部自动允许。审批是每段对话各自的。
- 输入框可以替模拟用户说下一句；切换成「人工接管」后，每一轮都等人发言，随时可以交还给模拟用户。
- 暂停会等当前这一轮结束再停下；停止会中断这一轮并把对话记为「已停止」。

一条种子是画像、场景和可选的期望结果。首次启动时写入三条示例种子。

### 导出格式

每行一段对话，下面是一行展开后的样子：

```json
{
  "messages": [
    {"role": "user", "content": "…"},
    {"role": "assistant", "content": "…", "tool_calls": [
      {"id": "toolu_…", "type": "function", "function": {"name": "Bash", "arguments": "{\"command\": \"…\"}"}}
    ]},
    {"role": "tool", "tool_call_id": "toolu_…", "content": "…"}
  ],
  "metadata": {
    "conversation_id": "…", "job_id": "…", "mode": "live", "status": "completed", "turn": 3,
    "verdict": "accepted", "rating": 4, "labels": ["…"], "seed": {"persona": "…", "scenario": "…"}
  }
}
```

思考过程不导出。完整记录（含思考过程和原始工具输出）在数据目录的 `runs/<任务>/<对话>.json` 里。

### 配置

| 变量 | 作用 |
|---|---|
| `AIAGENTS_SIM_MODEL` | 模拟用户用的模型，例如 `glm-4.7` 或 `claude-haiku-4-5` |
| `AIAGENTS_SIM_MAX_TOKENS` | 模拟用户每句的 token 上限，默认 1024 |
| `AIAGENTS_SIM_TEMPERATURE` | 模拟用户的采样温度，默认 1.0 |
| `AIAGENTS_SYNTH_MAX_TURNS` | 新建任务时「最大轮数」的默认值，默认 6 |
| `AIAGENTS_WORKBENCH_HOST`、`AIAGENTS_WORKBENCH_PORT` | 监听地址和端口，默认 `127.0.0.1:8060` |
| `AIAGENTS_WORKBENCH_DIR` | 数据目录 |

模拟用户复用「模型接入」里的凭据和端点。Live 模式需要它们和 `AIAGENTS_SIM_MODEL` 都齐全；同时进行的对话数沿用 `AIAGENTS_MAX_CONCURRENCY`。

数据目录默认是 `~/.aiagents/workbench/<工作区名>-<哈希>`，刻意放在工作区之外：被测的 Agent 列出自己的工作目录时，不应该读到它正被按哪张画像测试。工作区指 `AIAGENTS_WORKSPACE_ROOT`，留空为启动时的目录。

### 已知限制

- 工作台没有登录鉴权，只应监听本机或受信任的网络。
- 正在进行的对话只在内存里，服务重启后不会恢复；已经结束的对话从磁盘读出，不受影响。
- 多人同时打开页面看到的是同一批对话，审批也是共享的，没有按人隔离。
- 模拟用户只看得到对话里的文字，看不到工具调用和思考过程。

## Langfuse 里的 trace

每一轮对话是一条 trace，同一会话的多轮通过会话 id 聚合。

- **根 span** `aiagents.turn`，类型 `AGENT`。输入是 prompt，输出是结果文本，带模型名、token 用量、费用、轮数和耗时。会话 id、用户 id、标签都写在它上面。
- **子 span** `ClaudeAgentSDK.query`，由 OpenInference 埋点产生，带 prompt、输出、模型名和 token 计数。工具调用各自成 span。
- 这些属性名由 `aiagents trace-check` 从 Langfuse 读回核对过。

关于读取 trace：Langfuse Cloud 在 2026-11-16 移除了 v3 的公开接口，包括 `GET /api/public/traces/{id}`。现在读取要走 `GET /api/public/v2/observations`，按 `traceId` 过滤并带上时间窗口，见[迁移说明](https://langfuse.com/faq/all/deprecated-api-migration#traces)。

`trace_url` 需要项目 id，它在启动时随鉴权一起获取。把 `AIAGENTS_LANGFUSE_VERIFY` 设为 `false` 会跳过这次请求，也就没有链接。

`LANGFUSE_TIMEOUT` 在项目里默认是 30 秒，Langfuse 自带的默认值是 5 秒。跨境连接下 5 秒容易让 span 上报超时丢失；在 `.env` 里显式设置可以覆盖。

## 权限

`can_use_tool` 回调是唯一的审批入口，`allowed_tools` 刻意留空，因为写在那里会在回调之前就被放行，审批逻辑会分散在两处。

| 工具 | 处理 |
|---|---|
| Read、Glob、Grep、LS 等只读工具 | 直接放行 |
| 本项目自己的工具（`mcp__aiagents__*`） | 直接放行 |
| `AIAGENTS_TRUSTED_TOOLS` 里列出的 | 直接放行 |
| 其余 | 交给审批：命令行逐个询问，`--yes` 全部放行；HTTP API 看 `auto_approve`；工作台在页面上询问 |

`AIAGENTS_PROFILE=readonly` 会移除 Bash、Write、Edit，并放行 WebFetch 和 WebSearch。

轨迹合成工作台也走这个入口：它把自己的审批器传给 `AgentRunner`，上表里自动放行的工具照旧放行，其余一律要人在页面上点过。

## 配置

所有配置项见 `.env.example`。命令行开关 `--cwd`、`--mode`、`--model` 会覆盖对应的环境变量。

`setting_sources` 固定为空，Agent 不读取你本机的 `~/.claude/settings.json`，保证运行可复现。

## 添加工具

`src/aiagents/tools.py` 里用 `@tool` 定义的工具会通过进程内 MCP server 挂给 Agent，照着 `get_current_time` 的写法加即可。

## 已验证与未验证

已验证：

- `uv run pytest`，105 个测试。其中 `tests/test_pipeline.py` 用一个脚本化的假传输层驱动真实的 `claude_agent_sdk.query()` 和真实的 OpenInference 埋点，不联网，断言了 span 的嵌套关系和属性。
- 工作台的合成循环，包括用同一个假传输层驱动真实 `AgentRunner` 的一轮：工作台给出的审批结果能传回 CLI 那一侧。
- 工作台的 4 个页面测试，用 NiceGUI 的页面模拟驱动真实的页面代码：启动、审批、接管、暂停与停止、审阅、筛选、导出下载、种子的增删改和删除确认。
- 演练模式下在浏览器里（1440×806）走通了同一条流程：审批卡片和输入框始终在首屏内，整页不滚动。
- `aiagents trace-check` 对 Langfuse Cloud 的真实往返，11 个字段全部一致，连跑 3 次都通过。
- `aiagents-api` 的 `/healthz`、`/v1/run`、`/v1/chat`，以及工作区边界的拒绝。
- 没有模型凭据时的失败路径：CLI 子进程真实启动，一轮内返回明确的失败原因。

未验证：

- 真实模型的调用。本机没有 Anthropic 或 GLM 的凭据，所以带工具调用的完整任务、流式输出的 token 事件、自定义端点下的行为都没有实际跑过。
- 工作台的 Live 模式，也就是真实的 Agent 和真实的模拟用户对话。模拟用户那一侧只对假传输层测过。
- 工作台里的 Langfuse 上报。Langfuse 链路本身验证过，但没有从工作台发起过。
- 多人同时使用工作台。
- 命令行的交互式审批提示，需要终端。

## 已知限制

- 费用由 CLI 按 Claude 的价格表估算。
- span 上报失败不会抛异常，Langfuse SDK 只记一条错误日志，那一轮在 Langfuse 里就没有 trace。`aiagents trace-check` 会捕获这条日志并明确报告「上报失败」。
- 埋点是尽力而为：上报失败只记一条警告，不影响 Agent 的结果。
- 第一版不含 LiteLLM 网关。Langfuse 里的 span 用的是 OpenInference 的属性名，不是 `gen_ai` 语义约定。需要时可以用 pip 装 LiteLLM 挂在 `ANTHROPIC_BASE_URL` 上，不需要 Docker。

## 目录

```
src/aiagents/
├── config.py        从环境变量加载配置
├── permissions.py   工具审批策略
├── tools.py         本项目自己的工具
├── tracing.py       Langfuse 根 span 与 OpenInference 埋点
├── agent.py         AgentRunner，把 SDK 消息归一化成事件
├── cli.py           aiagents 命令
├── api.py           aiagents-api 服务
├── synthesis/       轨迹合成核心，不依赖界面
│   ├── seeds.py             种子
│   ├── store.py             种子文件与每段对话的记录文件
│   ├── conversation.py      一段对话：按步的轨迹、状态、审阅结论
│   ├── user_simulator.py    模拟用户的提示词与停止标记
│   ├── anthropic_user.py    调用 Anthropic Messages API 的模拟用户
│   ├── hitl.py              等人审批的审批器
│   ├── demo.py              演练模式用的内置 Agent
│   ├── orchestrator.py      对话循环：模拟用户或人 ↔ Agent
│   └── export.py            OpenAI chat 格式导出
└── workbench/       NiceGUI 界面
    ├── app.py               aiagents-workbench 命令与 FastAPI 应用
    ├── context.py           进程内共享的配置、存储、运行管理器
    └── pages.py             页面
tests/
├── scripted_transport.py   播放预设 CLI 输出的假传输层
├── workbench_main.py       页面测试用的应用入口
└── test_*.py
```
