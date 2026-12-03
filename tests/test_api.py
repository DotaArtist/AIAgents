import json
from pathlib import Path

from starlette.testclient import TestClient

from aiagents.agent import RunResult
from aiagents.api import create_app
from aiagents.config import load_settings
from aiagents.permissions import AlwaysApprove, AlwaysDeny

RESULT = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "session_id": "sess-1",
    "num_turns": 1,
    "duration_ms": 5,
    "duration_api_ms": 4,
    "result": "hi",
    "total_cost_usd": 0.001,
    "usage": None,
    "permission_denials": None,
    "errors": None,
    "api_error_status": None,
}


class FakeRunner:
    """Stands in for AgentRunner so the API is tested without a model."""

    def __init__(self, events: list[dict]):
        self.events = events
        self.calls: list[dict] = []

    async def run(self, prompt, **kwargs):
        self.calls.append(kwargs)
        return RunResult.from_result_event(self.events[-1])

    async def stream(self, prompt, **kwargs):
        self.calls.append(kwargs)
        for event in self.events:
            yield event


def make_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    return {"AIAGENTS_WORKSPACE_ROOT": str(root), **extra}


def start(tmp_path: Path, events=(RESULT,), **extra: str) -> TestClient:
    runner = FakeRunner(list(events))
    return TestClient(create_app(load_settings(make_env(tmp_path, **extra)), runner=runner)), runner


def test_healthz(tmp_path):
    client, _ = start(tmp_path)
    with client:
        assert client.get("/healthz").json() == {"status": "ok"}


def test_run_returns_the_result_and_denies_tools_by_default(tmp_path):
    client, runner = start(tmp_path)
    with client:
        response = client.post("/v1/run", json={"prompt": "hi", "session_id": "sess-0", "user_id": "u1"})

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "sess-1" and body["text"] == "hi" and body["is_error"] is False

    kwargs = runner.calls[0]
    assert kwargs["resume"] == "sess-0" and kwargs["user_id"] == "u1"
    assert kwargs["cwd"] == (tmp_path / "root").resolve()
    assert isinstance(kwargs["approver"], AlwaysDeny)


def test_run_can_auto_approve_tools(tmp_path):
    client, runner = start(tmp_path)
    with client:
        assert client.post("/v1/run", json={"prompt": "hi", "auto_approve": True}).status_code == 200
    assert isinstance(runner.calls[0]["approver"], AlwaysApprove)


def test_cwd_inside_the_workspace_is_resolved(tmp_path):
    (tmp_path / "root" / "sub").mkdir(parents=True)
    client, runner = start(tmp_path)
    with client:
        assert client.post("/v1/run", json={"prompt": "hi", "cwd": "sub"}).status_code == 200
    assert runner.calls[0]["cwd"] == (tmp_path / "root" / "sub").resolve()


def test_cwd_outside_the_workspace_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    client, runner = start(tmp_path)
    with client:
        response = client.post("/v1/run", json={"prompt": "hi", "cwd": str(outside)})
    assert response.status_code == 400
    assert runner.calls == []


def test_unknown_permission_mode_is_rejected(tmp_path):
    client, runner = start(tmp_path)
    with client:
        response = client.post("/v1/run", json={"prompt": "hi", "permission_mode": "yolo"})
    assert response.status_code == 422 and runner.calls == []


def test_chat_streams_sse_events(tmp_path):
    events = [{"type": "text_delta", "text": "你"}, {"type": "text_delta", "text": "好"}, RESULT]
    client, _ = start(tmp_path, events)
    with client:
        response = client.post("/v1/chat", json={"prompt": "hi"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = [frame for frame in response.text.split("\n\n") if frame]
    parsed = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert parsed == events


def test_api_key_is_enforced_only_when_configured(tmp_path):
    open_client, _ = start(tmp_path)
    with open_client:
        assert open_client.post("/v1/run", json={"prompt": "hi"}).status_code == 200

    client, _ = start(tmp_path, AIAGENTS_API_KEY="s3cret")
    with client:
        assert client.post("/v1/run", json={"prompt": "hi"}).status_code == 401
        assert (
            client.post("/v1/run", json={"prompt": "hi"}, headers={"Authorization": "Bearer wrong"})
            .status_code
            == 401
        )
        assert (
            client.post("/v1/run", json={"prompt": "hi"}, headers={"Authorization": "Bearer s3cret"})
            .status_code
            == 200
        )
        assert client.post("/v1/chat", json={"prompt": "hi"}, headers={"X-API-Key": "s3cret"}).status_code == 200
