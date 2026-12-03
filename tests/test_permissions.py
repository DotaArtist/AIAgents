import sys

from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny, ToolPermissionContext

from aiagents.permissions import (
    NON_INTERACTIVE_REASON,
    AlwaysApprove,
    AlwaysDeny,
    Decision,
    PromptApprover,
    build_can_use_tool,
)


def ctx() -> ToolPermissionContext:
    return ToolPermissionContext(suggestions=[])


class Recorder:
    """An approver that answers with a fixed decision and remembers what it was asked."""

    def __init__(self, decision: Decision):
        self.decision = decision
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, tool_name, tool_input, context=None):
        self.calls.append((tool_name, tool_input))

        async def settle():
            return self.decision

        return settle()


async def test_read_only_tools_skip_the_approver():
    recorder = Recorder(Decision(False, "不该被问到"))
    can_use_tool = build_can_use_tool(recorder)
    for name in ("Read", "Glob", "Grep", "LS"):
        assert isinstance(await can_use_tool(name, {}, ctx()), PermissionResultAllow)
    assert recorder.calls == []


async def test_sdk_tools_and_trusted_tools_skip_the_approver():
    recorder = Recorder(Decision(False))
    can_use_tool = build_can_use_tool(recorder, trusted=frozenset({"Bash"}))
    for name in ("mcp__aiagents__get_current_time", "Bash"):
        assert isinstance(await can_use_tool(name, {}, ctx()), PermissionResultAllow)
    assert recorder.calls == []


async def test_other_tools_go_to_the_approver():
    recorder = Recorder(Decision(False, "用户拒绝", interrupt=True))
    events: list[dict] = []
    can_use_tool = build_can_use_tool(recorder, on_decision=events.append)

    result = await can_use_tool("Write", {"file_path": "/tmp/x"}, ctx())

    assert isinstance(result, PermissionResultDeny)
    assert result.message == "用户拒绝" and result.interrupt is True
    assert recorder.calls == [("Write", {"file_path": "/tmp/x"})]
    assert events == [
        {"type": "permission", "tool_name": "Write", "allowed": False, "reason": "用户拒绝"}
    ]


async def test_allowance_is_reported_to_the_event_stream():
    events: list[dict] = []
    can_use_tool = build_can_use_tool(AlwaysApprove(), on_decision=events.append)

    assert isinstance(await can_use_tool("Bash", {"command": "ls"}, ctx()), PermissionResultAllow)
    assert events == [
        {"type": "permission", "tool_name": "Bash", "allowed": True, "reason": "自动批准"}
    ]


async def test_always_deny():
    result = await build_can_use_tool(AlwaysDeny("策略禁止"))("Bash", {}, ctx())
    assert isinstance(result, PermissionResultDeny) and result.message == "策略禁止"


async def test_prompt_approver_stops_asking_after_answer_a():
    answers = iter(["a", "y"])
    asked: list[str] = []
    approver = PromptApprover(
        input_fn=lambda question: (asked.append(question), next(answers))[1],
        output_fn=lambda _: None,
    )

    first = await approver("Bash", {"command": "ls"}, None)
    second = await approver("Bash", {"command": "pwd"}, None)
    third = await approver("Write", {}, None)

    assert first == Decision(True, "本会话不再询问")
    assert second == Decision(True, "本会话已允许")
    assert third == Decision(True, "用户允许")
    assert len(asked) == 2 and "Bash" in asked[0] and "Write" in asked[1]


async def test_prompt_approver_denies_on_no():
    approver = PromptApprover(input_fn=lambda _: "n", output_fn=lambda _: None)
    assert await approver("Bash", {}, None) == Decision(False, "用户拒绝")


async def test_prompt_approver_denies_on_eof():
    def eof(_):
        raise EOFError

    approver = PromptApprover(input_fn=eof, output_fn=lambda _: None)
    assert await approver("Bash", {}, None) == Decision(False, "用户中断", interrupt=True)


async def test_prompt_approver_denies_without_a_tty(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert await PromptApprover()("Bash", {}, None) == Decision(False, NON_INTERACTIVE_REASON)
