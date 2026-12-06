"""A Transport that plays back canned CLI output instead of spawning the CLI.

It lets tests drive the *real* ``claude_agent_sdk.query()`` (and whatever wraps
it) through one complete turn: the prompt goes in through ``write()``, a
``can_use_tool`` control request comes back, the SDK answers it through our
permission callback, and then the model's messages and the result arrive.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from claude_agent_sdk import Transport

SESSION_ID = "sess-fake"
MODEL = "claude-fake"


def init_frame() -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": SESSION_ID,
        "data": {"model": MODEL, "cwd": "/tmp/workspace", "permissionMode": "default"},
    }


def permission_request(request_id: str, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "control_request",
        "request_id": request_id,
        "request": {
            "subtype": "can_use_tool",
            "tool_name": tool_name,
            "input": tool_input,
            "tool_use_id": f"toolu_{request_id}",
        },
    }


def assistant_frame(text: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "uuid": "msg_uuid_1",
        "session_id": SESSION_ID,
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 12, "output_tokens": 7},
        },
    }


def result_frame(text: str = "done") -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "duration_ms": 1200,
        "duration_api_ms": 900,
        "num_turns": 1,
        "result": text,
        "session_id": SESSION_ID,
        "total_cost_usd": 0.01,
        "usage": {
            "input_tokens": 12,
            "output_tokens": 7,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 0,
        },
    }


class ScriptedTransport(Transport):
    """One scripted turn: init, one permission request, one assistant reply, result."""

    def __init__(self, *, ask_tool: tuple[str, dict[str, Any]] | None = ("Bash", {"command": "ls"})):
        self.written: list[dict[str, Any]] = []
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.ask_tool = ask_tool
        self._ready = False

    async def connect(self) -> None:
        self._ready = True
        self.queue.put_nowait(init_frame())

    async def write(self, data: str) -> None:
        frame = json.loads(data)
        self.written.append(frame)
        kind = frame.get("type")
        if kind == "control_request":
            # The SDK always opens with an initialize handshake, even for a
            # string prompt; it only stores the answer.
            if frame["request"].get("subtype") == "initialize":
                self.queue.put_nowait(
                    {
                        "type": "control_response",
                        "response": {
                            "subtype": "success",
                            "request_id": frame["request_id"],
                            "response": {"commands": {}},
                        },
                    }
                )
        elif kind == "user" and self.ask_tool is not None:
            self.queue.put_nowait(permission_request("req_1", *self.ask_tool))
        elif kind == "user":
            self.queue.put_nowait(assistant_frame("done"))
            self.queue.put_nowait(result_frame())
        elif kind == "control_response":
            self.queue.put_nowait(assistant_frame("done"))
            self.queue.put_nowait(result_frame())

    def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        async def frames() -> AsyncIterator[dict[str, Any]]:
            while (frame := await self.queue.get()) is not None:
                yield frame

        return frames()

    async def end_input(self) -> None:
        self.queue.put_nowait(None)

    async def close(self) -> None:
        self._ready = False
        self.queue.put_nowait(None)

    def is_ready(self) -> bool:
        return self._ready

    @property
    def permission_response(self) -> dict[str, Any] | None:
        """The answer the SDK gave to our scripted permission request."""
        for frame in self.written:
            if frame.get("type") == "control_response":
                return frame["response"]
        return None
