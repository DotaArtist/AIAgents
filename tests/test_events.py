import asyncio
from dataclasses import dataclass

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    CLINotFoundError,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolPermissionContext,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

import aiagents.agent as agent_module
from aiagents.agent import AgentError, AgentRunner, RunResult, describe_error, to_events
from aiagents.config import load_settings
from aiagents.permissions import READ_ONLY_TOOLS, AlwaysDeny

RESULT = ResultMessage(
    subtype="success",
    duration_ms=1200,
    duration_api_ms=900,
    is_error=False,
    num_turns=3,
    session_id="sess-1",
    result="done",
    total_cost_usd=0.0123,
)


def test_text_delta_stream_event():
    message = StreamEvent(
        uuid="u",
        session_id="s",
        event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "你"}},
    )
    assert to_events(message) == [{"type": "text_delta", "text": "你"}]


def test_other_stream_events_are_ignored():
    message = StreamEvent(uuid="u", session_id="s", event={"type": "message_start"})
    assert to_events(message) == []


def test_assistant_message_emits_content_and_tool_uses():
    message = AssistantMessage(
        content=[
            TextBlock(text="hi"),
            ThinkingBlock(thinking="hmm", signature="sig"),
            ToolUseBlock(id="t1", name="Bash", input={"command": "ls"}),
        ],
        model="claude-x",
    )
    events = to_events(message)
    assert events == [
        {
            "type": "assistant",
            "model": "claude-x",
            "message_id": None,
            "stop_reason": None,
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "thinking", "thinking": "hmm"},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ],
        },
        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
    ]


def test_tool_results_become_events():
    message = UserMessage(content=[ToolResultBlock(tool_use_id="t1", content="ok", is_error=False)])
    assert to_events(message) == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "ok", "is_error": False}
    ]


def test_plain_user_message():
    assert to_events(UserMessage(content="hello")) == [{"type": "user", "content": "hello"}]


def test_result_message_and_run_result():
    event, *_ = to_events(RESULT)
    result = RunResult.from_result_event(event)
    assert result.session_id == "sess-1" and result.text == "done"
    assert result.is_error is False and result.num_turns == 3
    assert result.total_cost_usd == pytest.approx(0.0123)


def test_system_message_keeps_only_key_fields():
    message = SystemMessage(
        subtype="init", data={"model": "m", "cwd": "/x", "tools": ["Read"], "apiKeySource": "env"}
    )
    assert to_events(message) == [
        {"type": "system", "subtype": "init", "data": {"model": "m", "cwd": "/x"}}
    ]


def test_unknown_message_is_wrapped_not_dropped():
    @dataclass
    class TaskStarted:
        task_id: str

    assert to_events(TaskStarted("t")) == [
        {"type": "raw", "kind": "TaskStarted", "data": {"task_id": "t"}}
    ]


def test_describe_error_names_missing_cli():
    assert describe_error(CLINotFoundError("nope")).startswith("找不到可执行的 Claude Code CLI")


def make_runner(tmp_path, **extra) -> AgentRunner:
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    env = {"AIAGENTS_WORKSPACE_ROOT": str(root), "ANTHROPIC_API_KEY": "sk-ant", **extra}
    return AgentRunner(load_settings(env), approver=AlwaysDeny("禁止"))


def test_build_options_is_isolated_and_wires_our_tools(tmp_path):
    options = make_runner(tmp_path).build_options(resume="sess")

    assert options.setting_sources == []
    assert options.cwd == str((tmp_path / "root").resolve())
    assert options.env == {"ANTHROPIC_API_KEY": "sk-ant"}
    assert options.resume == "sess" and options.permission_mode == "default"
    assert options.max_turns == 30 and options.max_budget_usd == 5.0
    assert "mcp__aiagents__get_current_time" in options.allowed_tools
    assert options.disallowed_tools == []
    assert "aiagents" in options.mcp_servers


def test_readonly_profile_removes_write_tools(tmp_path):
    options = make_runner(tmp_path, AIAGENTS_PROFILE="readonly").build_options()
    assert set(READ_ONLY_TOOLS) <= set(options.allowed_tools)
    assert set(options.disallowed_tools) == {"Bash", "Edit", "NotebookEdit", "Write"}


def test_system_prompt_file_is_appended_to_the_preset(tmp_path):
    (tmp_path / "AGENTS.md").write_text("回答用中文", encoding="utf-8")
    runner = make_runner(tmp_path, AIAGENTS_SYSTEM_PROMPT_FILE=str(tmp_path / "AGENTS.md"))
    assert runner.build_options().system_prompt == {
        "type": "preset",
        "preset": "claude_code",
        "append": "回答用中文",
    }


def fake_query_factory():
    async def fake_query(*, prompt, options=None, transport=None):
        # The real SDK answers permission requests from a concurrent task.
        asyncio.create_task(
            options.can_use_tool("Bash", {"command": "ls"}, ToolPermissionContext(suggestions=[]))
        )
        await asyncio.sleep(0)
        yield StreamEvent(
            uuid="u", session_id="s", event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": "done"}}
        )
        yield AssistantMessage(content=[TextBlock(text="done")], model="claude-x")
        yield RESULT

    return fake_query


async def test_stream_merges_permission_events_and_ends_with_result(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_module, "query", fake_query_factory())

    events = [event async for event in make_runner(tmp_path).stream("hello", resume="sess", user_id="u1")]

    assert [event["type"] for event in events] == ["permission", "text_delta", "assistant", "result"]
    assert events[0] == {
        "type": "permission",
        "tool_name": "Bash",
        "allowed": False,
        "reason": "禁止",
    }
    assert events[-1]["session_id"] == "sess-1" and events[-1]["trace_url"] is None


async def test_run_returns_the_result(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_module, "query", fake_query_factory())
    result = await make_runner(tmp_path).run("hello")
    assert result == RunResult.from_result_event(to_events(RESULT)[0])


async def test_stream_surfaces_query_failures(tmp_path, monkeypatch):
    async def boom(*, prompt, options=None, transport=None):
        raise CLINotFoundError("nope")
        yield  # pragma: no cover

    monkeypatch.setattr(agent_module, "query", boom)

    events = [event async for event in make_runner(tmp_path).stream("hello")]

    assert events == [
        {
            "type": "error",
            "message": "找不到可执行的 Claude Code CLI: nope",
            "error_type": "CLINotFoundError",
        }
    ]
    with pytest.raises(AgentError):
        await make_runner(tmp_path).run("hello")


async def test_run_fails_when_no_result_arrives(tmp_path, monkeypatch):
    async def silent(*, prompt, options=None, transport=None):
        yield AssistantMessage(content=[TextBlock(text="partial")], model="m")

    monkeypatch.setattr(agent_module, "query", silent)

    with pytest.raises(AgentError):
        await make_runner(tmp_path).run("hello")
