"""In-process tools exposed to the agent over the SDK's MCP bridge."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from claude_agent_sdk import McpSdkServerConfig, SdkMcpTool, create_sdk_mcp_server, tool

from . import __version__

MCP_SERVER_NAME = "aiagents"


@dataclass
class CurrentTimeInput:
    """IANA timezone name to report the time for, e.g. ``Asia/Shanghai``."""

    timezone: str


@tool("get_current_time", "返回指定 IANA 时区（如 Asia/Shanghai）的当前日期和时间。", CurrentTimeInput)
async def get_current_time(args: CurrentTimeInput) -> dict[str, Any]:
    try:
        now = datetime.now(ZoneInfo(args.timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return {"error": f"未知时区: {args.timezone}"}
    return {"timezone": args.timezone, "iso_time": now.isoformat(timespec="seconds")}


SDK_TOOLS: tuple[SdkMcpTool, ...] = (get_current_time,)


def sdk_tool_names() -> list[str]:
    """Permission names of our tools, as the CLI sees them."""
    return [f"mcp__{MCP_SERVER_NAME}__{entry.name}" for entry in SDK_TOOLS]


def build_mcp_servers() -> dict[str, McpSdkServerConfig]:
    return {
        MCP_SERVER_NAME: create_sdk_mcp_server(
            MCP_SERVER_NAME, version=__version__, tools=list(SDK_TOOLS)
        )
    }
