"""HTTP API: ``POST /v1/run``, ``POST /v1/chat`` (SSE) and ``GET /healthz``."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any

from claude_agent_sdk import PermissionMode
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .agent import AgentError, AgentRunner
from .config import ConfigError, Settings, load_env_file, load_settings
from .permissions import AlwaysApprove, AlwaysDeny
from .tracing import Tracing


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1)
    session_id: str | None = Field(None, description="上一轮返回的会话 id；传入则继续该会话")
    user_id: str | None = Field(None, description="写入 trace 的终端用户标识")
    cwd: str | None = Field(
        None, description="Agent 的工作目录：相对工作区根目录，或其内的绝对路径"
    )
    auto_approve: bool = Field(
        False, description="为 false 时，需要确认的工具调用一律拒绝"
    )
    permission_mode: PermissionMode | None = Field(None, description="覆盖默认权限模式")


class RunResponse(BaseModel):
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


def sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _require_api_key(
    request: Request,
    authorization: str | None = Header(None),
    x_api_key: str | None = Header(None),
) -> None:
    """Enforce ``AIAGENTS_API_KEY`` when one is configured; otherwise stay open."""
    expected: str | None = request.app.state.settings.api_key
    if not expected:
        return
    presented = x_api_key or (authorization.split(" ", 1)[-1].strip() if authorization else "")
    if not presented or not secrets.compare_digest(presented, expected):
        raise HTTPException(status_code=401, detail="无效或缺失的 API key")


def _turn_kwargs(request: Request, body: RunRequest) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    try:
        workdir = settings.resolve_workspace(body.cwd)
    except ConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "resume": body.session_id,
        "user_id": body.user_id,
        "tags": ["api"],
        "permission_mode": body.permission_mode,
        "cwd": workdir,
        "approver": AlwaysApprove() if body.auto_approve else AlwaysDeny(),
    }


def _error_event(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}


def create_app(settings: Settings | None = None, runner: AgentRunner | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings or _settings_from_environment()
        app.state.tracing = Tracing(app.state.settings)
        status = app.state.tracing.init()
        if not status.enabled:
            print(f"! Langfuse 未启用: {status.reason}", file=sys.stderr)
        app.state.semaphore = asyncio.Semaphore(app.state.settings.max_concurrency)
        app.state.runner = runner or AgentRunner(app.state.settings, tracing=app.state.tracing)
        try:
            yield
        finally:
            app.state.tracing.flush()
            app.state.tracing.shutdown()

    app = FastAPI(title="aiagents", version=__version__, lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/run", response_model=RunResponse, dependencies=[Depends(_require_api_key)])
    async def run(body: RunRequest, request: Request) -> RunResponse:
        kwargs = _turn_kwargs(request, body)
        agent: AgentRunner = request.app.state.runner
        async with request.app.state.semaphore:
            try:
                result = await agent.run(body.prompt, **kwargs)
            except AgentError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except ConfigError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return RunResponse(**asdict(result))

    @app.post("/v1/chat", dependencies=[Depends(_require_api_key)])
    async def chat(body: RunRequest, request: Request) -> StreamingResponse:
        kwargs = _turn_kwargs(request, body)
        agent: AgentRunner = request.app.state.runner

        async def events() -> AsyncIterator[str]:
            async with request.app.state.semaphore:
                try:
                    async for event in agent.stream(body.prompt, **kwargs):
                        yield sse(event)
                except (AgentError, ConfigError) as exc:
                    yield sse(_error_event(str(exc)))

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def _settings_from_environment() -> Settings:
    load_env_file()
    return load_settings()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aiagents-api", description="aiagents HTTP 服务")
    parser.add_argument("--env-file", help="环境文件路径（默认 .env）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机）")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
