"""Run one agent turn and normalise SDK messages into plain event dicts."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import claude_agent_sdk
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    PermissionMode,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from .config import Settings
from .permissions import AlwaysDeny, Approver, build_can_use_tool
from .tools import build_mcp_servers
from .tracing import TURN_OBSERVATION_NAME, Tracing

WRITE_TOOLS = ("Bash", "Edit", "NotebookEdit", "Write")
WEB_TOOLS = ("WebFetch", "WebSearch")


class AgentError(RuntimeError):
    """The turn ended without a result message."""


logger = logging.getLogger(__name__)


def _error_event(exc: BaseException) -> dict[str, Any]:
    return {
        "type": "error",
        "message": describe_error(exc),
        "error_type": type(exc).__name__,
    }


def _record(turn: Any, method: str, *args: Any, **kwargs: Any) -> None:
    """Tracing is best effort: a reporting failure must never break the turn."""
    try:
        getattr(turn, method)(*args, **kwargs)
    except Exception:
        logger.warning("Langfuse 上报失败，已忽略", exc_info=True)


def _block(block: Any) -> dict[str, Any]:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ThinkingBlock):
        return {"type": "thinking", "thinking": block.thinking}
    if isinstance(block, ToolUseBlock):
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    if isinstance(block, ToolResultBlock):
        return {
            "type": "tool_result",
            "tool_use_id": block.tool_use_id,
            "content": block.content,
            "is_error": block.is_error,
        }
    return {"type": type(block).__name__, **asdict(block)} if is_dataclass(block) else {"type": "unknown"}


def _stream_events(message: StreamEvent) -> list[dict[str, Any]]:
    if message.event.get("type") != "content_block_delta":
        return []
    delta = message.event.get("delta") or {}
    if delta.get("type") == "text_delta":
        return [{"type": "text_delta", "text": delta.get("text", "")}]
    if delta.get("type") == "thinking_delta":
        return [{"type": "thinking_delta", "thinking": delta.get("thinking", "")}]
    return []


def to_events(message: Any) -> list[dict[str, Any]]:
    """Translate one SDK message into zero or more JSON-serialisable events."""
    if isinstance(message, StreamEvent):
        return _stream_events(message)

    if isinstance(message, AssistantMessage):
        content = [_block(entry) for entry in message.content]
        events: list[dict[str, Any]] = [
            {
                "type": "assistant",
                "model": message.model,
                "message_id": message.message_id,
                "stop_reason": message.stop_reason,
                "content": content,
            }
        ]
        events.extend(entry for entry in content if entry["type"] == "tool_use")
        return events

    if isinstance(message, UserMessage):
        if isinstance(message.content, list) and all(
            isinstance(entry, ToolResultBlock) for entry in message.content
        ):
            return [_block(entry) for entry in message.content]
        body = (
            message.content
            if isinstance(message.content, str)
            else [_block(entry) for entry in message.content]
        )
        return [{"type": "user", "content": body}]

    if isinstance(message, ResultMessage):
        return [
            {
                "type": "result",
                "subtype": message.subtype,
                "is_error": message.is_error,
                "session_id": message.session_id,
                "num_turns": message.num_turns,
                "duration_ms": message.duration_ms,
                "duration_api_ms": message.duration_api_ms,
                "result": message.result,
                "total_cost_usd": message.total_cost_usd,
                "usage": message.usage,
                "permission_denials": message.permission_denials,
                "errors": message.errors,
                "api_error_status": message.api_error_status,
            }
        ]

    if isinstance(message, SystemMessage):
        data = message.data or {}
        # The SDK nests the whole raw frame under ``data``, with the payload one
        # level deeper; older shapes had the fields at the top level.
        payload = data.get("data") if isinstance(data.get("data"), dict) else data
        return [
            {
                "type": "system",
                "subtype": message.subtype,
                "data": {
                    key: payload[key]
                    for key in ("model", "permissionMode", "cwd", "session_id")
                    if key in payload
                },
            }
        ]

    return [
        {
            "type": "raw",
            "kind": type(message).__name__,
            "data": asdict(message) if is_dataclass(message) else str(message),
        }
    ]


LOGIN_HINT = "未检测到模型凭据：在 .env 里配置 ANTHROPIC_API_KEY，或 ANTHROPIC_BASE_URL + ANTHROPIC_AUTH_TOKEN"
_CREDENTIAL_ERRORS = ("Not logged in", "invalid x-api-key", "authentication_failed")
# The CLI labels its own error text with this instead of a real model.
SYNTHETIC_MODEL = "<synthetic>"


def credential_hint(text: str) -> str:
    """A pointer to the credential variables when a message looks like an auth failure."""
    return f"（{LOGIN_HINT}）" if any(marker in text for marker in _CREDENTIAL_ERRORS) else ""


def describe_error(exc: BaseException) -> str:
    text = str(exc)
    name = type(exc).__name__
    if name == "CLINotFoundError":
        return f"找不到可执行的 Claude Code CLI: {text}"
    if name == "CLIConnectionError":
        return f"无法连接 Claude Code CLI 子进程: {text}"
    return f"{name}: {text}{credential_hint(text)}"


@dataclass
class RunResult:
    """The outcome of one turn, as reported by the SDK's result message."""

    session_id: str
    text: str | None
    is_error: bool
    subtype: str
    num_turns: int
    duration_ms: int
    total_cost_usd: float | None
    usage: dict[str, Any] | None
    permission_denials: list[Any] | None
    trace_id: str | None = None
    trace_url: str | None = None

    @classmethod
    def from_result_event(cls, event: dict[str, Any]) -> RunResult:
        return cls(
            session_id=event["session_id"],
            text=event.get("result"),
            is_error=bool(event.get("is_error")),
            subtype=str(event.get("subtype") or ""),
            num_turns=int(event.get("num_turns") or 0),
            duration_ms=int(event.get("duration_ms") or 0),
            total_cost_usd=event.get("total_cost_usd"),
            usage=event.get("usage"),
            permission_denials=event.get("permission_denials"),
            trace_id=event.get("trace_id"),
            trace_url=event.get("trace_url"),
        )


class AgentRunner:
    """Builds SDK options from settings and streams normalised events per turn."""

    def __init__(
        self,
        settings: Settings,
        *,
        approver: Approver | None = None,
        tracing: Tracing | None = None,
        transport: claude_agent_sdk.Transport | None = None,
    ):
        self.settings = settings
        self.approver: Approver = approver or AlwaysDeny()
        self.tracing = tracing or Tracing(settings)
        self.transport = transport

    def build_options(
        self,
        *,
        resume: str | None = None,
        permission_mode: PermissionMode | None = None,
        approver: Approver | None = None,
        cwd: Path | None = None,
        on_decision: Callable[[dict[str, Any]], None] | None = None,
    ) -> ClaudeAgentOptions:
        settings = self.settings
        trusted = set(settings.trusted_tools)
        disallowed: list[str] = []
        if settings.profile == "readonly":
            trusted.update(WEB_TOOLS)
            disallowed = list(WRITE_TOOLS)

        system_prompt = None
        if settings.system_prompt_append:
            system_prompt = {
                "type": "preset",
                "preset": "claude_code",
                "append": settings.system_prompt_append,
            }

        return ClaudeAgentOptions(
            cwd=str(cwd or settings.cwd),
            env=dict(settings.cli_env),
            model=settings.model,
            permission_mode=permission_mode or settings.permission_mode,
            # No allowed_tools on purpose: an entry there is approved before the
            # callback runs, so every approval would have two places to live.
            disallowed_tools=disallowed,
            setting_sources=[],
            max_turns=settings.max_turns,
            max_budget_usd=settings.max_budget_usd,
            include_partial_messages=settings.stream,
            system_prompt=system_prompt,
            mcp_servers=build_mcp_servers(),
            can_use_tool=build_can_use_tool(
                approver or self.approver,
                trusted=frozenset(trusted),
                on_decision=on_decision,
            ),
            resume=resume,
        )

    async def stream(
        self,
        prompt: str,
        *,
        resume: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        permission_mode: PermissionMode | None = None,
        approver: Approver | None = None,
        cwd: Path | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield the events of one turn; always ends with ``result`` or ``error``."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        options = self.build_options(
            resume=resume,
            permission_mode=permission_mode,
            approver=approver,
            cwd=cwd,
            on_decision=queue.put_nowait,
        )

        call: dict[str, Any] = {"prompt": prompt, "options": options}
        if self.transport is not None:
            call["transport"] = self.transport

        async def pump() -> None:
            model: str | None = None
            stream = claude_agent_sdk.query(**call)
            try:
                # The span is opened inside this task so the OpenInference spans
                # created by query() nest under it, whatever the consumer does.
                with self.tracing.turn(
                    prompt=prompt, session_id=resume, user_id=user_id, tags=tags
                ) as turn:
                    try:
                        # Looked up on the package at call time: the OpenInference
                        # instrumentor installs itself by rebinding this attribute.
                        async for message in stream:
                            for event in to_events(message):
                                if event["type"] == "system" and event["subtype"] == "init":
                                    model = event["data"].get("model") or model
                                elif event["type"] == "assistant" and event.get("model") != SYNTHETIC_MODEL:
                                    model = event.get("model") or model
                                elif event["type"] == "result":
                                    _record(turn, "finish", event, model=model)
                                    event = {
                                        **event,
                                        "trace_id": turn.trace_id,
                                        "trace_url": turn.trace_url,
                                    }
                                queue.put_nowait(event)
                    except Exception as exc:
                        _record(turn, "error", exc)
                        queue.put_nowait(_error_event(exc))
            except Exception as exc:
                # Tracing itself failed to open or close the span.
                queue.put_nowait(_error_event(exc))
            finally:
                try:
                    # Close the generator in the task that iterated it: the
                    # OpenInference wrapper attaches OTel context and can only
                    # detach it from the same context.
                    with contextlib.suppress(Exception):
                        await stream.aclose()
                finally:
                    queue.put_nowait(None)

        task = asyncio.create_task(pump())
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def run(self, prompt: str, **kwargs: Any) -> RunResult:
        """Await one turn and return its result, discarding intermediate events.

        A failed turn still returns, with ``is_error`` set and ``text`` saying
        why. The SDK restates such a result as a ``ResultError`` right after
        yielding it; that repeat is dropped instead of hiding the details.
        """
        outcome: dict[str, Any] | None = None
        async for event in self.stream(prompt, **kwargs):
            if event["type"] == "result":
                outcome = event
            elif event["type"] == "error" and not (outcome and outcome.get("is_error")):
                raise AgentError(str(event.get("message")))
        if outcome is None:
            raise AgentError("Agent 没有返回结果")
        return RunResult.from_result_event(outcome)


__all__ = [
    "TURN_OBSERVATION_NAME",
    "AgentError",
    "AgentRunner",
    "RunResult",
    "credential_hint",
    "describe_error",
    "to_events",
]
