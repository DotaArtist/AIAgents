"""End to end without a model or network: the real ``query()``, the OpenInference
wrapper, our Langfuse root span, and a scripted transport standing in for the CLI.
"""

import json
from contextlib import contextmanager

import pytest
from langfuse import Langfuse
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from aiagents.agent import AgentRunner
from aiagents.config import load_settings
from aiagents.permissions import AlwaysDeny
from aiagents.tracing import Tracing
from scripted_transport import MODEL, SESSION_ID, ScriptedTransport


@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    # Registered once per process, exactly like Langfuse's own default: the
    # OpenInference instrumentor must pick up the same provider.
    provider = TracerProvider(resource=Resource.create({"service.name": "aiagents-test"}))
    otel_trace.set_tracer_provider(provider)
    return InMemorySpanExporter()


def build(tmp_path, exporter: InMemorySpanExporter) -> tuple[Tracing, AgentRunner, ScriptedTransport]:
    settings = load_settings(
        {
            "AIAGENTS_WORKSPACE_ROOT": str(tmp_path),
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "AIAGENTS_LANGFUSE_VERIFY": "false",
        }
    )
    client = Langfuse(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        tracer_provider=otel_trace.get_tracer_provider(),
        span_exporter=exporter,
    )
    tracing = Tracing(settings, client_factory=lambda: client)
    transport = ScriptedTransport()
    runner = AgentRunner(settings, approver=AlwaysDeny("禁止"), tracing=tracing, transport=transport)
    return tracing, runner, transport


async def test_real_sdk_turn_nests_openinference_under_our_root(tmp_path, exporter):
    tracing, runner, transport = build(tmp_path, exporter)
    assert tracing.init().enabled

    events = [event async for event in runner.stream("hello", resume=SESSION_ID, user_id="u1", tags=["t1"])]
    tracing.flush()

    # What the caller sees, in order.
    assert [event["type"] for event in events] == ["system", "permission", "assistant", "result"]
    assert events[0]["data"]["model"] == MODEL
    assert events[1] == {"type": "permission", "tool_name": "Bash", "allowed": False, "reason": "禁止"}
    assert events[2]["content"] == [{"type": "text", "text": "done"}]

    # The SDK carried our denial back to the CLI side.
    assert transport.permission_response["response"] == {"behavior": "deny", "message": "禁止"}

    # One trace: our root span with the OpenInference agent span underneath it.
    result = events[-1]
    spans = {span.name: span for span in exporter.get_finished_spans()}
    root, openinference = spans["aiagents.turn"], spans["ClaudeAgentSDK.query"]
    assert openinference.parent is not None
    assert openinference.parent.span_id == root.context.span_id
    assert format(root.context.trace_id, "032x") == result["trace_id"]

    attributes = dict(root.attributes)
    # Propagated by Langfuse's propagate_attributes, under these exact names.
    assert attributes["user.id"] == "u1"
    assert attributes["session.id"] == SESSION_ID
    assert attributes["langfuse.trace.tags"] == ("t1",)
    # Written by us, so a session whose id only appears in the result is still linked.
    assert attributes["langfuse.session.id"] == SESSION_ID
    assert attributes["langfuse.observation.type"] == "agent"
    assert attributes["langfuse.observation.model.name"] == MODEL
    assert json.loads(attributes["langfuse.observation.usage_details"])["input"] == 12
    assert json.loads(attributes["langfuse.observation.usage_details"])["cacheRead"] == 3
    assert json.loads(attributes["langfuse.observation.cost_details"])["USD"] == pytest.approx(0.01)
    assert attributes["langfuse.observation.metadata.num_turns"] == "1"

    # What OpenInference recorded for the same turn, inheriting our propagation.
    openinference_attributes = dict(openinference.attributes)
    assert openinference_attributes["openinference.span.kind"] == "AGENT"
    assert openinference_attributes["input.value"] == "hello"
    assert openinference_attributes["output.value"] == "done"
    assert openinference_attributes["llm.model_name"] == MODEL
    assert openinference_attributes["user.id"] == "u1"
    assert openinference_attributes["langfuse.trace.tags"] == ("t1",)


async def test_tracing_failures_never_break_the_turn(tmp_path, exporter):
    """A broken trace link or exporter must not cost the caller its result."""
    tracing, runner, _ = build(tmp_path, exporter)
    tracing.init()

    class ExplodingTurn:
        trace_id = "0" * 32
        trace_url = None

        def finish(self, *args, **kwargs):
            raise RuntimeError("reporting is down")

    @contextmanager
    def broken_turn(**kwargs):
        yield ExplodingTurn()

    tracing.turn = broken_turn  # type: ignore[method-assign]
    events = [event async for event in runner.stream("hello")]

    assert events[-1]["type"] == "result" and events[-1]["trace_id"] == "0" * 32
    assert not any(event["type"] == "error" for event in events)
