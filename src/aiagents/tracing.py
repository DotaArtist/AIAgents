"""Langfuse tracing: one root span per agent turn, OpenInference underneath.

The OpenInference instrumentor wraps ``claude_agent_sdk.query`` and friends,
so its spans land under whichever span is current when ``query()`` runs. Each
turn therefore opens exactly one root observation here.

Nothing in this module performs I/O inside a turn: credentials and the project
id are resolved once at startup, and a failure to record never surfaces to the
agent.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from opentelemetry import trace as otel_trace

from .config import Settings

TURN_OBSERVATION_NAME = "aiagents.turn"
# SDK usage keys (snake_case after normalisation) -> Langfuse usage details.
_USAGE_KEYS = {
    "input_tokens": "input",
    "output_tokens": "output",
    "cache_read_input_tokens": "cacheRead",
    "cache_creation_input_tokens": "cacheWrite",
}

_instrumented = False


def _default_client() -> Any:
    from langfuse import get_client

    return get_client()


def _install_instrumentor() -> None:
    global _instrumented
    if _instrumented:
        return
    from openinference.instrumentation.claude_agent_sdk import ClaudeAgentSDKInstrumentor

    ClaudeAgentSDKInstrumentor().instrument()
    _instrumented = True


def usage_details(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """Keep the token counters Langfuse understands, whatever case the SDK used."""
    details: dict[str, int] = {}
    for raw_key, value in (usage or {}).items():
        mapped = _USAGE_KEYS.get(re.sub(r"(?<!^)(?=[A-Z])", "_", str(raw_key)).lower())
        if mapped and isinstance(value, int) and not isinstance(value, bool):
            details[mapped] = value
    return details


@dataclass(frozen=True)
class TracingStatus:
    enabled: bool
    reason: str


class _NoopTurn:
    trace_id: str | None = None
    trace_url: str | None = None

    def finish(self, result_event: Mapping[str, Any], *, model: str | None) -> None:
        pass

    def error(self, exc: BaseException) -> None:
        pass


class _Turn:
    def __init__(self, span: Any, root: otel_trace.Span, url_for: Callable[[str], str | None]):
        self._span = span
        self._root = root
        context = root.get_span_context()
        self.trace_id: str | None = format(context.trace_id, "032x") if context.is_valid else None
        self._url_for = url_for
        self.trace_url: str | None = None

    def finish(self, result_event: Mapping[str, Any], *, model: str | None) -> None:
        is_error = bool(result_event.get("is_error"))
        cost = result_event.get("total_cost_usd")
        updates: dict[str, Any] = {
            "output": result_event.get("result"),
            "metadata": {
                "num_turns": result_event.get("num_turns"),
                "duration_ms": result_event.get("duration_ms"),
                "total_cost_usd": cost,
                "session_id": result_event.get("session_id"),
                "subtype": result_event.get("subtype"),
            },
        }
        if is_error:
            updates["level"] = "ERROR"
            updates["status_message"] = "; ".join(result_event.get("errors") or []) or str(
                result_event.get("subtype")
            )
        self._span.update(**updates)

        # The OpenInference child span is current by now, so trace-level
        # attributes go through the reference captured when the root was opened.
        session_id = result_event.get("session_id")
        if session_id:
            self._root.set_attribute("langfuse.session.id", str(session_id))
        if model:
            self._root.set_attribute("langfuse.observation.model.name", model)
        details = usage_details(result_event.get("usage"))
        if details:
            self._root.set_attribute("langfuse.observation.usage_details", json.dumps(details))
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            self._root.set_attribute("langfuse.observation.cost_details", json.dumps({"USD": cost}))
        self.trace_url = self._url_for(self.trace_id or "")

    def error(self, exc: BaseException) -> None:
        self._span.update(level="ERROR", status_message=str(exc)[:1000])


class Tracing:
    """Connects to Langfuse lazily, and stays inert when no keys are configured."""

    def __init__(self, settings: Settings, *, client_factory: Callable[[], Any] | None = None):
        self._settings = settings
        self._client_factory = client_factory or _default_client
        self._client: Any = None
        self._status: TracingStatus | None = None
        self._project_id: str | None = None

    @property
    def enabled(self) -> bool:
        return self._status is not None and self._status.enabled

    def init(self) -> TracingStatus:
        """Verify the credentials once and cache what trace links need."""
        if self._status is not None:
            return self._status
        settings = self._settings
        if not settings.langfuse_enabled:
            self._status = TracingStatus(False, "未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY")
            return self._status

        client = self._client_factory()
        if settings.langfuse_verify:
            try:
                projects = client.api.projects.get()
            except Exception as exc:
                client.shutdown()
                self._status = TracingStatus(
                    False, f"Langfuse 鉴权失败（{type(exc).__name__}），请检查 key 与 LANGFUSE_BASE_URL"
                )
                return self._status
            data = getattr(projects, "data", None) or []
            self._project_id = data[0].id if data else None

        # After the client: Langfuse registers the global tracer provider on
        # first use, and the instrumentor binds to whatever is global.
        _install_instrumentor()
        self._client = client
        self._status = TracingStatus(True, "")
        return self._status

    def trace_url(self, trace_id: str | None) -> str | None:
        """Same shape as the Langfuse SDK's ``get_trace_url``, without its HTTP lookup."""
        if not trace_id or not self._project_id:
            return None
        base = self._settings.langfuse_base_url.rstrip("/")
        return f"{base}/project/{self._project_id}/traces/{trace_id}"

    @contextmanager
    def turn(
        self,
        *,
        prompt: str,
        session_id: str | None,
        user_id: str | None,
        tags: Sequence[str] | None,
    ) -> Iterator[Any]:
        if not self.enabled:
            yield _NoopTurn()
            return

        # Module-level in the Langfuse SDK: it rides on OTel context, so the
        # OpenInference spans started by query() inherit these attributes too.
        from langfuse import propagate_attributes

        with (
            propagate_attributes(
                user_id=user_id, session_id=session_id, tags=list(tags or [])
            ),
            self._client.start_as_current_observation(
                name=TURN_OBSERVATION_NAME, as_type="agent", input=prompt
            ) as span,
        ):
            yield _Turn(span, otel_trace.get_current_span(), self.trace_url)

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()

    def shutdown(self) -> None:
        if self._client is not None:
            self._client.shutdown()
            self._client = None
            self._status = TracingStatus(False, "已关闭")
