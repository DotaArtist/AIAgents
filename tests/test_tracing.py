from aiagents.config import load_settings
from aiagents.tracing import Tracing, usage_details


def test_usage_details_accepts_both_naming_cases():
    usage = {
        "input_tokens": 10,
        "cacheReadInputTokens": 4,
        "cache_creation_input_tokens": 1,
        "output_tokens": 2,
        "server_tool_use": {"web_search_requests": 1},
        "service_tier": "standard",
    }
    assert usage_details(usage) == {"input": 10, "output": 2, "cacheRead": 4, "cacheWrite": 1}
    assert usage_details(None) == {}


def test_tracing_stays_inert_without_keys(tmp_path):
    settings = load_settings({"AIAGENTS_WORKSPACE_ROOT": str(tmp_path)})
    tracing = Tracing(settings)

    assert not tracing.enabled
    status = tracing.init()
    assert not status.enabled and "LANGFUSE" in status.reason

    with tracing.turn(prompt="p", session_id=None, user_id=None, tags=None) as turn:
        turn.finish({"type": "result", "is_error": False}, model=None)
        turn.error(RuntimeError("ignored"))
        assert turn.trace_url is None
