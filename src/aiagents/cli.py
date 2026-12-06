"""Command line entry point: ``aiagents doctor | run | chat``."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import claude_agent_sdk

from . import __version__
from .agent import AgentRunner, credential_hint
from .config import (
    CREDENTIAL_KEYS,
    PERMISSION_MODES,
    ConfigError,
    Settings,
    load_env_file,
    load_settings,
)
from .permissions import AlwaysApprove, PromptApprover
from .tracing import Tracing

MARKS = {"ok": "✓", "fail": "✗", "skip": "-"}


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | fail | skip
    detail: str

    @property
    def passed(self) -> bool:
        return self.status != "fail"


def bundled_cli_path() -> Path:
    name = "claude.exe" if sys.platform == "win32" else "claude"
    return Path(claude_agent_sdk.__file__).parent / "_bundled" / name


def run_doctor(settings: Settings) -> list[Check]:
    """Probe every piece the agent needs, without contacting the model."""
    checks = [_python_check(), _cli_check(), _model_check(settings), _langfuse_check(settings), _api_check(), _workspace_check(settings)]
    return checks


def _python_check() -> Check:
    info = sys.version_info
    status = "ok" if (info.major, info.minor) >= (3, 11) else "fail"
    return Check("python", status, f"{info.major}.{info.minor}.{info.micro}")


def _cli_check() -> Check:
    cli = bundled_cli_path()
    if not cli.is_file():
        return Check("claude-code-cli", "fail", f"打包的 CLI 不存在: {cli}")
    try:
        from claude_agent_sdk._cli_version import __cli_version__ as cli_version

        completed = subprocess.run(
            [str(cli), "--version"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired, ImportError) as exc:
        return Check("claude-code-cli", "fail", f"无法执行 {cli}: {exc}")
    if completed.returncode != 0:
        return Check(
            "claude-code-cli",
            "fail",
            f"`{cli} --version` 退出码 {completed.returncode}: {(completed.stderr or '').strip()[:200]}",
        )
    reported = (completed.stdout or completed.stderr).strip().splitlines()[:1]
    return Check(
        "claude-code-cli",
        "ok",
        f"版本 {cli_version} · 原生二进制，无需 Node · `--version` 输出 {reported}",
    )


def _model_check(settings: Settings) -> Check:
    if problems := settings.credential_problems():
        return Check("model", "fail", "；".join(problems))
    present = [key for key in CREDENTIAL_KEYS if settings.cli_env.get(key)]
    where = f"自定义端点 {settings.base_url}" if settings.provider == "custom" else "Anthropic 官方 API"
    return Check(
        "model",
        "ok",
        f"{where} · 凭据 {', '.join(present)} · 模型 {settings.model or 'CLI 默认'}",
    )


def _langfuse_check(settings: Settings) -> Check:
    if not settings.langfuse_enabled:
        return Check(
            "langfuse",
            "skip",
            "未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，trace 不会上报",
        )
    tracing = Tracing(settings)
    status = tracing.init()
    tracing.flush()
    tracing.shutdown()
    if not status.enabled:
        return Check("langfuse", "fail", status.reason)
    note = "" if settings.langfuse_verify else "（未验证鉴权）"
    return Check("langfuse", "ok", f"已连接 {settings.langfuse_base_url}{note}")


def _api_check() -> Check:
    missing = [name for name in ("fastapi", "uvicorn") if importlib.util.find_spec(name) is None]
    return Check("http-api", "fail" if missing else "ok", "缺少 " + ", ".join(missing) if missing else "fastapi / uvicorn 可导入")


def _workspace_check(settings: Settings) -> Check:
    return Check(
        "workspace",
        "ok",
        f"工作区 {settings.workspace_root} · 工作目录 {settings.cwd} · "
        f"profile={settings.profile} · mode={settings.permission_mode}",
    )


def _doctor(settings: Settings, *, as_json: bool) -> int:
    checks = run_doctor(settings)
    if as_json:
        print(json.dumps([asdict(check) for check in checks], ensure_ascii=False, indent=2))
    else:
        for check in checks:
            print(f"{MARKS[check.status]} {check.name}: {check.detail}", flush=True)
    failed = [check.name for check in checks if not check.passed]
    if failed:
        _warn(f"未通过的检查: {', '.join(failed)}")
    return 1 if failed else 0


TRACE_CHECK_PROMPT = "aiagents trace-check（合成数据，不调用模型）"
TRACE_CHECK_EXPECTED_USAGE = {"input": 12, "output": 7, "cacheRead": 3}
# Field groups of the v2 observations API; unrequested groups come back absent.
OBSERVATION_FIELDS = "core,basic,usage,io,trace_context,model,metadata"


def _fetch_observations(
    settings: Settings,
    trace_id: str,
    *,
    started_at: datetime,
    attempts: int = 20,
    delay: float = 1.0,
) -> list[dict[str, Any]]:
    """Poll the v2 observations API until the freshly exported trace is queryable.

    Langfuse Cloud removed ``GET /api/public/traces/{id}`` on 2026-11-16: traces
    are read back as observation rows grouped by ``traceId``, and a query is
    expected to carry a start-time window.
    """
    import httpx

    url = f"{settings.langfuse_base_url.rstrip('/')}/api/public/v2/observations"
    params = {
        "traceId": trace_id,
        "fromStartTime": (started_at - timedelta(minutes=5)).isoformat(),
        "toStartTime": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
        "fields": OBSERVATION_FIELDS,
        "limit": 100,
    }
    for attempt in range(attempts):
        try:
            response = httpx.get(
                url,
                params=params,
                auth=(settings.langfuse_public_key, settings.langfuse_secret_key),
                timeout=20,
            )
        except httpx.HTTPError as exc:
            _warn(f"查询 observation 失败: {exc}")
            return []
        if response.status_code == 200:
            if rows := response.json().get("data") or []:
                return rows
            if attempt < attempts - 1:
                time.sleep(delay)
                continue
            return []
        if response.status_code in (403, 404, 410):
            _warn("当前 Langfuse 不支持 /api/public/v2/observations，trace-check 需要 Langfuse v4")
        else:
            _warn(f"查询 observation 返回 {response.status_code}: {response.text[:200]}")
        return []
    return []


def _usage_ok(actual: Any, expected: dict[str, int]) -> bool:
    return isinstance(actual, dict) and all(actual.get(key) == value for key, value in expected.items())


def _short(value: Any, limit: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


def evaluate_trace(
    rows: list[dict[str, Any]], *, session_id: str, prompt: str
) -> list[tuple[str, Any, Any, bool]]:
    """Compare what Langfuse stored against what the synthetic turn asked for.

    ``rows`` are v2 observation rows of one trace: the root is the row without
    a parent, and trace-level attributes (name, tags) ride on it.
    """
    root = next((row for row in rows if row.get("parentObservationId") is None), {})
    metadata = root.get("metadata") if isinstance(root.get("metadata"), dict) else {}
    cost = root.get("costDetails") if isinstance(root.get("costDetails"), dict) else {}
    tags = set(root.get("tags") or [])
    return [
        ("trace 名称", "aiagents.turn", root.get("traceName"), root.get("traceName") == "aiagents.turn"),
        ("会话 id", session_id, root.get("sessionId"), root.get("sessionId") == session_id),
        ("用户 id", "trace-check", root.get("userId"), root.get("userId") == "trace-check"),
        ("标签", "aiagents, selftest", ", ".join(sorted(tags)), tags == {"aiagents", "selftest"}),
        ("根 span 类型", "AGENT", root.get("type"), root.get("type") == "AGENT"),
        ("模型", "trace-check", root.get("model"), root.get("model") == "trace-check"),
        ("输入", prompt, root.get("input"), root.get("input") == prompt),
        ("输出", "trace-check", root.get("output"), root.get("output") == "trace-check"),
        (
            "token 用量",
            TRACE_CHECK_EXPECTED_USAGE,
            root.get("usageDetails"),
            _usage_ok(root.get("usageDetails"), TRACE_CHECK_EXPECTED_USAGE),
        ),
        ("费用", {"USD": 0.0}, root.get("costDetails"), cost.get("USD") == 0.0),
        ("元数据 num_turns", 1, metadata.get("num_turns"), metadata.get("num_turns") == 1),
    ]


class _ExportSpy(logging.Handler):
    """Collects the errors the OTLP exporter logs: ``flush()`` itself never raises."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _trace_check(settings: Settings) -> int:
    """Upload one synthetic turn, then read it back to prove the mapping end to end."""
    tracing = Tracing(settings)
    status = tracing.init()
    if not status.enabled:
        _warn(f"Langfuse 未启用: {status.reason}")
        return 1

    started_at = datetime.now(timezone.utc)
    session_id = f"trace-check-{uuid.uuid4().hex[:8]}"
    result_event = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "session_id": session_id,
        "num_turns": 1,
        "duration_ms": 1,
        "total_cost_usd": 0.0,
        "usage": {"input_tokens": 12, "output_tokens": 7, "cache_read_input_tokens": 3},
        "result": "trace-check",
        "errors": None,
    }
    with tracing.turn(
        prompt=TRACE_CHECK_PROMPT,
        session_id=None,
        user_id="trace-check",
        tags=["aiagents", "selftest"],
    ) as turn:
        turn.finish(result_event, model="trace-check")
        trace_id, trace_url = turn.trace_id, turn.trace_url

    spy = _ExportSpy()
    exporter_logger = logging.getLogger("opentelemetry.exporter.otlp")
    exporter_logger.addHandler(spy)
    try:
        tracing.flush()
        tracing.shutdown()
    finally:
        exporter_logger.removeHandler(spy)

    if not trace_id:
        _warn("没有产生 trace id")
        return 1
    print(f"trace id: {trace_id}")
    if trace_url:
        print(f"trace 链接: {trace_url}")

    if spy.messages:
        _warn(f"上报失败，Langfuse 没有收到这条 trace: {spy.messages[0][:300]}")
        _warn("通常是网络超时；可在 .env 里调大 LANGFUSE_TIMEOUT（秒）后重试")
        return 1

    rows = _fetch_observations(settings, trace_id, started_at=started_at)
    if not rows:
        _warn("Langfuse 没有查到这条 trace，可能是摄取延迟；请稍后打开上面的链接确认")
        return 1

    failed = 0
    for name, expected, actual, ok in evaluate_trace(
        rows, session_id=session_id, prompt=TRACE_CHECK_PROMPT
    ):
        failed += not ok
        print(f"{MARKS['ok' if ok else 'fail']} {name}: 期望 {_short(expected)} · 实际 {_short(actual)}")
    return 1 if failed else 0


def _warn(message: str) -> None:
    print(f"! {message}", file=sys.stderr)


class _Printer:
    """Agent text goes to stdout; tool calls, approvals and the summary to stderr."""

    def __init__(self, *, streaming: bool, quiet: bool):
        self.streaming = streaming
        self.quiet = quiet
        self._mid_line = False

    def _end_line(self) -> None:
        if self._mid_line:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._mid_line = False

    def _note(self, text: str) -> None:
        self._end_line()
        print(text, file=sys.stderr, flush=True)

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "text_delta":
            if self.streaming and not self.quiet:
                sys.stdout.write(event.get("text", ""))
                sys.stdout.flush()
                self._mid_line = True
        elif kind == "assistant":
            self._end_line()
            if not self.quiet and not self.streaming:
                text = "".join(
                    block.get("text", "") for block in event["content"] if block["type"] == "text"
                )
                if text:
                    print(text)
        elif kind == "tool_use":
            self._note(f"● {event['name']} {_preview(event.get('input'))}")
        elif kind == "tool_result" and event.get("is_error"):
            self._note(f"  ⚠ 工具结果标记为错误: {str(event.get('content'))[:200]}")
        elif kind == "permission":
            mark = "✔ 已允许" if event["allowed"] else "✘ 已拒绝"
            reason = f"：{event['reason']}" if event.get("reason") else ""
            self._note(f"{mark} {event['tool_name']}{reason}")
        elif kind == "result":
            self._end_line()
            self._note(_summary(event))
        elif kind == "error":
            self._end_line()
            self._note(f"错误: {event.get('message')}")


def _preview(data: Any, limit: int = 120) -> str:
    text = json.dumps(data, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


def _summary(event: dict[str, Any]) -> str:
    parts = [
        f"{event.get('num_turns', 0)} 轮",
        f"{event.get('duration_ms', 0) / 1000:.1f}s",
    ]
    if isinstance(cost := event.get("total_cost_usd"), (int, float)):
        parts.append(f"${cost:.4f}")
    parts.append(f"会话 {event.get('session_id')}")
    if event.get("trace_url"):
        parts.append(f"trace {event['trace_url']}")
    text = "— " + " · ".join(parts)
    if event.get("is_error"):
        # The CLI reports failures as ``subtype: success``; the reason is the result text.
        reason = (
            "; ".join(event.get("errors") or [])
            or (event.get("result") or "").strip()
            or str(event.get("subtype"))
        )
        text += f" · 失败: {reason}{credential_hint(reason)}"
    return text


def _approver(args: argparse.Namespace) -> PromptApprover | AlwaysApprove:
    return AlwaysApprove() if args.yes else PromptApprover()


async def _consume(
    runner: AgentRunner, printer: _Printer, prompt: str, **kwargs: Any
) -> dict[str, Any] | None:
    """Print one turn and return its final event: ``result``, else ``error``."""
    final: dict[str, Any] | None = None
    async for event in runner.stream(prompt, **kwargs):
        if event["type"] == "result":
            final = event
            printer(event)
        elif event["type"] == "error":
            if final is None:
                final = event
                printer(event)
            # Otherwise the SDK is restating a failed result as an exception.
        else:
            printer(event)
    return final


def _run(settings: Settings, tracing: Tracing, args: argparse.Namespace) -> int:
    runner = AgentRunner(settings, approver=_approver(args), tracing=tracing)
    printer = _Printer(streaming=settings.stream, quiet=args.json)
    final = asyncio.run(
        _consume(runner, printer, args.prompt, resume=args.resume, user_id=args.user_id, tags=["cli"])
    )
    if args.json and final is not None:
        print(json.dumps(final, ensure_ascii=False, default=str))
    succeeded = final is not None and final["type"] == "result" and not final["is_error"]
    return 0 if succeeded else 1


async def _chat_loop(runner: AgentRunner, *, resume: str | None, user_id: str | None) -> None:
    session_id = resume
    interactive = sys.stdin.isatty()
    if interactive:
        _warn(f"会话 {session_id or '（新）'} · /exit 退出 · /reset 新建会话")
    while True:
        try:
            line = await asyncio.to_thread(input, "\n> " if interactive else "")
        except EOFError:
            return
        prompt = line.strip()
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "/quit"}:
            return
        if prompt.lower() == "/reset":
            session_id = None
            _warn("已新建会话")
            continue
        final = await _consume(
            runner,
            _Printer(streaming=runner.settings.stream, quiet=False),
            prompt,
            resume=session_id,
            user_id=user_id,
            tags=["cli", "chat"],
        )
        if final is not None:
            session_id = final.get("session_id") or session_id
        print()


def _chat(settings: Settings, tracing: Tracing, args: argparse.Namespace) -> int:
    runner = AgentRunner(settings, approver=_approver(args), tracing=tracing)
    asyncio.run(_chat_loop(runner, resume=args.resume, user_id=args.user_id))
    return 0


def _settings_for(args: argparse.Namespace) -> Settings:
    """Apply command line switches on top of the environment."""
    env = dict(os.environ)
    if getattr(args, "cwd", None):
        env["AIAGENTS_CWD"] = args.cwd
    if getattr(args, "mode", None):
        env["AIAGENTS_PERMISSION_MODE"] = args.mode
    if getattr(args, "model", None):
        env["AIAGENTS_MODEL"] = args.model
    if getattr(args, "no_stream", False):
        env["AIAGENTS_STREAM"] = "false"
    return load_settings(env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiagents", description="基于 Claude Agent SDK 与 Langfuse 的 Agent"
    )
    parser.add_argument("--env-file", help="环境文件路径（默认 .env）")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    def agent_options(command: argparse.ArgumentParser, *, prompt: bool) -> None:
        if prompt:
            command.add_argument("prompt", help="任务描述")
        command.add_argument("--cwd", help="Agent 的工作目录")
        command.add_argument("--mode", choices=PERMISSION_MODES, help="权限模式")
        command.add_argument("--model", help="模型别名或完整模型名")
        command.add_argument("--resume", metavar="SESSION_ID", help="继续指定会话")
        command.add_argument("--user-id", help="写入 trace 的终端用户标识")
        command.add_argument(
            "--yes", action="store_true", help="自动批准所有需要确认的工具调用"
        )

    run = commands.add_parser("run", help="执行单次任务")
    agent_options(run, prompt=True)
    run.add_argument("--no-stream", action="store_true", help="结束后一次性输出")
    run.add_argument("--json", action="store_true", help="stdout 只输出最终结果的 JSON")

    chat = commands.add_parser("chat", help="多轮会话")
    agent_options(chat, prompt=False)

    doctor = commands.add_parser("doctor", help="检查运行环境")
    doctor.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")

    commands.add_parser("trace-check", help="向 Langfuse 上报一条合成 trace 并读回逐字段核对")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    try:
        load_env_file(args.env_file)
        settings = _settings_for(args)
    except ConfigError as exc:
        _warn(f"配置错误: {exc}")
        return 2

    if args.command == "doctor":
        return _doctor(settings, as_json=args.json)
    if args.command == "trace-check":
        return _trace_check(settings)

    tracing = Tracing(settings)
    status = tracing.init()
    if not status.enabled:
        _warn(f"Langfuse 未启用: {status.reason}")
    try:
        if args.command == "run":
            return _run(settings, tracing, args)
        return _chat(settings, tracing, args)
    finally:
        tracing.flush()
        tracing.shutdown()


if __name__ == "__main__":
    sys.exit(main())
