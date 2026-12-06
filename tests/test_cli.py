import json

from aiagents.cli import (
    OBSERVATION_FIELDS,
    TRACE_CHECK_PROMPT,
    _doctor,
    bundled_cli_path,
    evaluate_trace,
)
from aiagents.config import load_settings

# What Langfuse's `GET /api/public/v2/observations` returns for the synthetic
# turn that `aiagents trace-check` uploads (the root row plus one child).
ROOT_ROW = {
    "id": "root",
    "traceId": "t1",
    "parentObservationId": None,
    "type": "AGENT",
    "name": "aiagents.turn",
    "traceName": "aiagents.turn",
    "model": "trace-check",
    "input": TRACE_CHECK_PROMPT,
    "output": "trace-check",
    "usageDetails": {"input": 12, "output": 7, "cacheRead": 3, "total": 22},
    "costDetails": {"USD": 0},
    "userId": "trace-check",
    "sessionId": "sess-9",
    "tags": ["selftest", "aiagents"],
    "metadata": {"num_turns": 1, "session_id": "sess-9"},
}
ROWS = [ROOT_ROW, {**ROOT_ROW, "id": "child", "parentObservationId": "root"}]


def test_evaluate_trace_passes_on_a_faithful_copy():
    results = evaluate_trace(ROWS, session_id="sess-9", prompt=TRACE_CHECK_PROMPT)
    assert [name for name, _, _, ok in results if not ok] == []


def test_evaluate_trace_flags_every_drifted_field():
    drifted = [
        {
            **ROOT_ROW,
            "traceName": "other",
            "sessionId": None,
            "tags": [],
            "type": "SPAN",
            "model": "m2",
            "input": "x",
            "output": "y",
            "usageDetails": {"input": 1},
            "costDetails": {},
            "metadata": None,
        }
    ]
    failed = {name for name, _, _, ok in evaluate_trace(drifted, session_id="sess-9", prompt=TRACE_CHECK_PROMPT) if not ok}
    assert failed == {
        "trace 名称",
        "会话 id",
        "标签",
        "根 span 类型",
        "模型",
        "输入",
        "输出",
        "token 用量",
        "费用",
        "元数据 num_turns",
    }


def test_observation_fields_cover_everything_the_check_reads():
    for group in ("core", "basic", "usage", "io", "trace_context", "model", "metadata"):
        assert group in OBSERVATION_FIELDS.split(",")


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
