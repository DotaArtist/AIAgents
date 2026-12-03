"""Decide what the agent may do without asking a human.

The SDK only invokes ``can_use_tool`` for calls that would otherwise prompt, so
read-only calls auto-approved by the CLI never reach this module. What does
reach it is either allowed outright (read-only tools, our own in-process
tools, anything in ``trusted``) or handed to an :class:`Approver`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from claude_agent_sdk import (
    CanUseTool,
    PermissionResult,
    PermissionResultAllow,
    PermissionResultDeny,
    ToolPermissionContext,
)

READ_ONLY_TOOLS = frozenset({"Read", "Glob", "Grep", "LS", "NotebookRead", "TodoWrite"})
SDK_TOOL_PREFIX = "mcp__aiagents__"
NON_INTERACTIVE_REASON = (
    "非交互环境无法确认工具调用；命令行加 --yes，HTTP 请求把 auto_approve 设为 true"
)
_PROMPT_LIMIT = 500


@dataclass(frozen=True)
class Decision:
    """An approver's verdict for one tool call."""

    allow: bool
    reason: str = ""
    interrupt: bool = False  # stop the whole run instead of just this call


class Approver(Protocol):
    def __call__(
        self, tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext | None
    ) -> Awaitable[Decision]: ...


async def _settle(decision: Decision) -> Decision:
    return decision


class AlwaysApprove:
    def __call__(
        self, tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext | None = None
    ) -> Awaitable[Decision]:
        return _settle(Decision(True, "自动批准"))


class AlwaysDeny:
    def __init__(self, reason: str = "当前策略不允许该工具"):
        self.reason = reason

    def __call__(
        self, tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext | None = None
    ) -> Awaitable[Decision]:
        return _settle(Decision(False, self.reason))


class PromptApprover:
    """Ask on the terminal, one call at a time; "a" stops asking for that tool."""

    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] | None = None,
        output_fn: Callable[[str], None] | None = None,
    ):
        self._input = input_fn
        self._output = output_fn or (lambda text: print(text, file=sys.stderr, flush=True))
        self.remembered: set[str] = set()

    def __call__(
        self, tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext | None = None
    ) -> Awaitable[Decision]:
        return self._decide(tool_name, tool_input)

    async def _decide(self, tool_name: str, tool_input: dict[str, Any]) -> Decision:
        if tool_name in self.remembered:
            return Decision(True, "本会话已允许")
        if self._input is None and not sys.stdin.isatty():
            return Decision(False, NON_INTERACTIVE_REASON)

        preview = json.dumps(tool_input, ensure_ascii=False)
        if len(preview) > _PROMPT_LIMIT:
            preview = preview[:_PROMPT_LIMIT] + "…"
        question = (
            f"\n⚠ Agent 请求使用工具 {tool_name}\n  输入: {preview}\n"
            "允许？[y=允许 / n=拒绝 / a=本次会话不再询问该工具]: "
        )
        try:
            answer = await asyncio.to_thread(self._input or input, question)
        except EOFError:
            return Decision(False, "用户中断", interrupt=True)
        self._output("\n")

        choice = answer.strip().lower()
        if choice == "a":
            self.remembered.add(tool_name)
            return Decision(True, "本会话不再询问")
        if choice == "y":
            return Decision(True, "用户允许")
        return Decision(False, "用户拒绝", interrupt=choice in {"q", "quit"})


def build_can_use_tool(
    approver: Approver,
    *,
    trusted: frozenset[str] = frozenset(),
    on_decision: Callable[[dict[str, Any]], None] | None = None,
) -> CanUseTool:
    """Bind an approver into the callback the SDK expects."""
    auto_allowed = READ_ONLY_TOOLS | frozenset(trusted)

    async def can_use_tool(
        tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext
    ) -> PermissionResult:
        if tool_name in auto_allowed or tool_name.startswith(SDK_TOOL_PREFIX):
            decision = Decision(True, "只读或受信任的工具")
        else:
            decision = await approver(tool_name, tool_input, context)
        if on_decision is not None:
            on_decision(
                {
                    "type": "permission",
                    "tool_name": tool_name,
                    "allowed": decision.allow,
                    "reason": decision.reason,
                }
            )
        if decision.allow:
            return PermissionResultAllow()
        return PermissionResultDeny(message=decision.reason, interrupt=decision.interrupt)

    return can_use_tool
