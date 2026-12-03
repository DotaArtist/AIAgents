"""Run one agent turn and normalise SDK messages into plain event dicts."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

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
    query,
)

from .config import Settings
from .permissions import READ_ONLY_TOOLS, AlwaysDeny, Approver, build_can_use_tool
from .tools import build_mcp_servers, sdk_tool_names
from .tracing import TURN_OBSERVATION_NAME, Tracing

WRITE_TOOLS = ("Bash", "Edit", "NotebookEdit", "Write")


class AgentError(RuntimeError):
    """The turn ended without a result message."""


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
        return [
            {
                "type": "system",
                "subtype": message.subtype,
                "data": {key: data[key] for key in ("model", "permissionMode", "cwd") if key in data},
            }
        ]

    return [
        {
            "type": "raw",
            "kind": type(message).__name__,
            "data": asdict(message) if is_dataclass(message) else str(message),
        }
    ]


def describe_error(exc: BaseException) -> str:
    name = type(exc).__name__
    if name == "CLINotFoundError":
        return f"找不到可执行的 Claude Code CLI: {exc}"
    if name == "CLIConnectionError":
        return f"无法连接 Claude Code CLI 子进程: {exc}"
    return f"{name}: {exc}"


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
    ):
        self.settings = settings
        self.approver: Approver = approver or AlwaysDeny()
        self.tracing = tracing or Tracing(settings)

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
        mcp_tools = sdk_tool_names()
        if settings.profile == "readonly":
            allowed = sorted(READ_ONLY_TOOLS) + mcp_tools
            disallowed = list(WRITE_TOOLS)
        else:
            allowed = mcp_tools
            disallowed = []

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
            allowed_tools=allowed,
            disallowed_tools=disallowed,
            setting_sources=[],
            max_turns=settings.max_turns,
            max_budget_usd=settings.max_budget_usd,
            include_partial_messages=settings.stream,
            system_prompt=system_prompt,
            mcp_servers=build_mcp_servers(),
            can_use_tool=build_can_use_tool(
                approver or self.approver,
                trusted=settings.trusted_tools,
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

        async def pump() -> None:
            model: str | None = None
            try:
                # The span is opened inside this task so the OpenInference spans
                # created by query() nest under it, whatever the consumer does.
                with self.tracing.turn(
                    prompt=prompt, session_id=resume, user_id=user_id, tags=tags
                ) as turn:
                    try:
                        async for message in query(prompt=prompt, options=options):
                            for event in to_events(message):
                                if event["type"] == "assistant":
                                    model = event.get("model") or model
                                elif event["type"] == "result":
                                    turn.finish(event, model=model)
                                    event = {**event, "trace_url": turn.trace_url}
                                queue.put_nowait(event)
                    except Exception as exc:
                        turn.error(exc)
                        queue.put_nowait(
                            {
                                "type": "error",
                                "message": describe_error(exc),
                                "error_type": type(exc).__name__,
                            }
                        )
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
        """Await one turn and return its result, discarding intermediate events."""
        outcome: dict[str, Any] | None = None
        async for event in self.stream(prompt, **kwargs):
            if event["type"] == "result":
                outcome = event
            elif event["type"] == "error":
                raise AgentError(str(event.get("message")))
        if outcome is None:
            raise AgentError("Agent 没有返回结果")
        return RunResult.from_result_event(outcome)


__all__ = [
    "TURN_OBSERVATION_NAME",
    "AgentError",
    "AgentRunner",
    "RunResult",
    "describe_error",
    "to_events",
]
