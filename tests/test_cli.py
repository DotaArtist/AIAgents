import json

from aiagents.cli import _doctor, bundled_cli_path, evaluate_trace
from aiagents.config import load_settings

# What Langfuse's `GET /api/public/traces/{id}` is expected to return for the
# synthetic turn that `aiagents trace-check` uploads.
STORED = {
    "name": "aiagents.turn",
    "sessionId": "sess-9",
    "userId": "trace-check",
    "tags": ["selftest", "aiagents"],
    "observations": [
        {
            "id": "child",
            "parentObservationId": None,
            "type": "agent",
            "model": "trace-check",
            "usageDetails": {"input": 12, "output": 7, "cacheRead": 3, "total": 22},
            "costDetails": {"USD": 0.0},
            "output": "trace-check",
            "metadata": {"num_turns": 1},
        },
        {"id": "leaf", "parentObservationId": "child", "type": "agent"},
    ],
}


def test_evaluate_trace_passes_on_a_faithful_copy():
    results = evaluate_trace(STORED, session_id="sess-9")
    assert [name for name, _, _, ok in results if not ok] == []


def test_evaluate_trace_flags_every_drifted_field():
    drifted = {**STORED, "name": "other", "sessionId": None, "tags": []}
    drifted["observations"] = [
        {
            **STORED["observations"][0],
            "model": "m2",
            "usageDetails": {"input": 1},
            "costDetails": {},
            "output": "x",
            "metadata": None,
        }
    ]
    failed = {name for name, _, _, ok in evaluate_trace(drifted, session_id="sess-9") if not ok}
    assert failed == {
        "trace 名称",
        "会话 id",
        "标签",
        "模型",
        "token 用量",
        "费用",
        "输出",
        "元数据 num_turns",
    }


def test_doctor_without_any_keys_never_touches_the_network(tmp_path, capsys):
    root = tmp_path / "root"
    root.mkdir()

    assert _doctor(load_settings({"AIAGENTS_WORKSPACE_ROOT": str(root)}), as_json=True) == 1

    checks = {check["name"]: check for check in json.loads(capsys.readouterr().out)}
    assert checks["python"]["status"] == "ok"
    assert checks["claude-code-cli"]["status"] == "ok"
    assert "2." in checks["claude-code-cli"]["detail"]
    assert checks["model"]["status"] == "fail"
    assert checks["langfuse"]["status"] == "skip"
    assert checks["http-api"]["status"] == "ok"
    assert checks["workspace"]["status"] == "ok"


def test_bundled_cli_is_a_native_executable():
    assert bundled_cli_path().is_file()
    assert bundled_cli_path().stat().st_mode & 0o111
