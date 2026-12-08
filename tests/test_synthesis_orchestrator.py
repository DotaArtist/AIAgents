"""The conversation loop: simulated user ↔ agent, with a human able to step in."""

import asyncio

import pytest
from aiagents.agent import AgentRunner
from aiagents.config import load_settings
from aiagents.synthesis import (
    Review,
    RunManager,
    ScriptedUserSimulator,
    Seed,
    WorkbenchStore,
)
from aiagents.synthesis.conversation import Conversation
from aiagents.synthesis.demo import DemoAgent
from aiagents.tracing import Tracing
from scripted_transport import MODEL, SESSION_ID, ScriptedTransport


async def until(predicate, *, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("等待条件超时")
        await asyncio.sleep(0.01)


async def answer_when_asked(manager: RunManager, conversation_id: str, allowed=True, **kwargs) -> None:
    """Play the human: answer the first tool approval that comes up."""
    conversation = manager.conversations[conversation_id]
    await until(lambda: conversation.approver.pending is not None or not conversation.is_active)
    manager.decide(conversation_id, allowed, **kwargs)


def rehearsal(tmp_path, **agent_options) -> RunManager:
    return RunManager(WorkbenchStore(tmp_path / "wb"), demo_agent=DemoAgent(**agent_options))


SEED = Seed("seed-1", "急性子的测试用户", "想知道项目怎么启动")


# ── the loop itself ──────────────────────────────────────────────────────────


async def test_rehearsal_runs_to_the_simulated_users_stop(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    job = manager.start_job([SEED], max_turns=6, mode="demo")
    conversation_id = job.conversation_ids[0]
    assert job.mode == "demo" and job.max_turns == 6

    asyncio.create_task(answer_when_asked(manager, conversation_id, allowed=True, remember=True))
    await manager.wait_until_finished(conversation_id)
    conversation = manager.conversations[conversation_id]

    assert conversation.status == "completed" and conversation.turn == 3
    assert conversation.end_reason == "模拟用户判断对话可以结束"
    users = [step for step in conversation.steps if step.source == "user"]
    assert [step.data["author"] for step in users] == ["simulated"] * 3
    assert [step.kind for step in conversation.steps if step.source == "assistant"] == [
        "thinking",
        "text",
        "tool_use",
        "text",
        "thinking",
        "text",
        "text",
        "thinking",
        "text",
        "text",
    ]
    decision = next(step for step in conversation.steps if step.source == "permission")
    assert decision.data == {"tool_name": "Bash", "allowed": True, "reason": "人工批准"}

    # The record on disk is the one in memory.
    stored = manager.store.load_conversations()[0]
    assert stored["status"] == "completed" and len(stored["steps"]) == len(conversation.steps)
    assert stored["session_id"] == conversation.session_id


async def test_denying_the_tool_leaves_it_out_of_the_trajectory(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    asyncio.create_task(answer_when_asked(manager, conversation_id, allowed=False))
    await manager.wait_until_finished(conversation_id)
    conversation = manager.conversations[conversation_id]

    decision = next(step for step in conversation.steps if step.source == "permission")
    assert decision.data == {"tool_name": "Bash", "allowed": False, "reason": "人工拒绝"}
    assert not any(step.kind == "tool_use" for step in conversation.steps)
    reply = next(step for step in conversation.steps if step.turn == 1 and step.kind == "text" and "工具调用被拒绝" in step.data["text"])
    assert "人工拒绝" in reply.data["text"]


async def test_conversation_stops_at_the_turn_limit(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], max_turns=2, mode="demo").conversation_ids[0]
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(conversation_id)
    conversation = manager.conversations[conversation_id]

    assert conversation.status == "max_turns" and conversation.turn == 2


async def test_replicates_start_one_conversation_per_copy(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    job = manager.start_job([SEED, Seed("seed-2", "b", "c")], replicates=2, mode="demo")
    assert len(job.conversation_ids) == 4
    assert [manager.conversations[cid].seed.id for cid in job.conversation_ids] == [
        "seed-1",
        "seed-1",
        "seed-2",
        "seed-2",
    ]
    for conversation_id in job.conversation_ids:
        asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(*job.conversation_ids)
    assert len(manager.store.load_conversations()) == 4


async def test_an_agent_error_ends_the_conversation_as_failed(tmp_path):
    class ExplodingAgent:
        async def stream(self, prompt, **kwargs):
            yield {"type": "text_delta", "text": "hi"}
            raise RuntimeError("CLI 崩了")

    manager = RunManager(
        WorkbenchStore(tmp_path), agent=ExplodingAgent(), make_simulator=lambda: ScriptedUserSimulator(["你好"])
    )
    conversation_id = manager.start_job([SEED], mode="live").conversation_ids[0]
    await manager.wait_until_finished(conversation_id)
    conversation = manager.conversations[conversation_id]

    assert conversation.status == "failed" and conversation.error == "RuntimeError: CLI 崩了"
    assert conversation.steps[-1].source == "error" and conversation.turn == 0


def test_start_job_rejects_what_it_cannot_run(tmp_path):
    manager = rehearsal(tmp_path)
    with pytest.raises(ValueError, match="至少选择一个种子"):
        manager.start_job([], mode="demo")
    with pytest.raises(ValueError, match="缺少 scenario"):
        manager.start_job([Seed("s", "p", "")], mode="demo")
    with pytest.raises(ValueError, match="live 模式没有可用的 Agent"):
        manager.start_job([SEED], mode="live")


# ── human-in-the-loop ────────────────────────────────────────────────────────


async def test_a_person_can_take_over_one_user_turn(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    assert manager.speak_as_user(conversation_id, "  这是人工写的第一句  ") is True
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(conversation_id)

    users = [step for step in manager.conversations[conversation_id].steps if step.source == "user"]
    # The person's line goes in first; the simulated user then continues from there.
    assert [step.data["author"] for step in users] == ["human", "simulated", "simulated", "simulated"]
    assert users[0].data["text"] == "这是人工写的第一句" and users[0].turn == 1


async def test_human_mode_waits_for_each_user_turn(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], max_turns=2, mode="demo").conversation_ids[0]
    conversation = manager.conversations[conversation_id]
    manager.set_user_mode(conversation_id, "human")

    await until(lambda: conversation.status == "waiting_for_user")
    await asyncio.sleep(0.05)
    assert conversation.status == "waiting_for_user" and conversation.steps == []
    assert manager.pending_approval(conversation_id) is None

    assert manager.speak_as_user(conversation_id, "你好") is True
    await answer_when_asked(manager, conversation_id)
    await until(lambda: conversation.status == "waiting_for_user")
    assert conversation.turn == 1

    manager.speak_as_user(conversation_id, "再来一句")
    await manager.wait_until_finished(conversation_id)
    assert conversation.status == "max_turns"
    assert [step.data["author"] for step in conversation.steps if step.source == "user"] == ["human", "human"]


async def test_handing_the_user_back_to_the_simulator_wakes_a_parked_loop(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    conversation = manager.conversations[conversation_id]
    manager.set_user_mode(conversation_id, "human")
    await until(lambda: conversation.status == "waiting_for_user")

    manager.set_user_mode(conversation_id, "simulated")
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(conversation_id)
    assert conversation.status == "completed"
    assert [step.data["author"] for step in conversation.steps if step.source == "user"] == ["simulated"] * 3


async def test_pause_finishes_the_turn_in_flight_then_waits(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    conversation = manager.conversations[conversation_id]
    manager.pause(conversation_id)

    await until(lambda: conversation.status == "paused")
    await asyncio.sleep(0.05)
    assert conversation.status == "paused" and conversation.steps == []

    manager.resume(conversation_id)
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(conversation_id)
    assert conversation.status == "completed"


async def test_stop_interrupts_an_agent_turn(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0.05)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    conversation = manager.conversations[conversation_id]
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await until(lambda: conversation.turn == 0 and any(step.source == "assistant" for step in conversation.steps))

    manager.stop(conversation_id)
    await manager.wait_until_finished(conversation_id)
    assert conversation.status == "cancelled" and conversation.end_reason == "人工停止"
    assert manager.store.load_conversations()[0]["status"] == "cancelled"


async def test_stopping_a_queued_conversation_still_records_it(tmp_path):
    """A conversation waiting for a free slot never starts, so it cannot record its own end."""
    manager = RunManager(
        WorkbenchStore(tmp_path / "wb"), demo_agent=DemoAgent(chunk_delay=0.05), concurrency=1
    )
    job = manager.start_job([SEED], replicates=2, mode="demo")
    first, queued = job.conversation_ids
    manager.allow_all(first)
    await until(lambda: manager.conversations[first].status == "running")

    manager.stop(queued)
    await manager.wait_until_finished(queued, first)
    assert manager.conversations[queued].status == "cancelled"
    assert manager.conversations[queued].steps == []
    assert manager.record(queued)["status"] == "cancelled"


async def test_approvals_are_scoped_to_their_conversation(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    job = manager.start_job([SEED], replicates=2, mode="demo")
    first, second = job.conversation_ids
    manager.allow_all(first)
    await until(lambda: manager.conversations[second].approver.pending is not None)
    assert manager.conversations[first].approver.auto is True
    assert manager.conversations[second].approver.auto is False
    assert manager.pending_approval(second) == {
        "tool_name": "Bash",
        "tool_input": {"command": "git status --short", "description": "查看工作区改动（演练，不会执行）"},
    }
    for conversation_id in job.conversation_ids:
        manager.allow_all(conversation_id)
    await manager.wait_until_finished(*job.conversation_ids)


# ── records and review ───────────────────────────────────────────────────────


async def test_review_reaches_records_that_are_only_on_disk(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(conversation_id)

    # A fresh process: nothing in memory, only files.
    reopened = rehearsal(tmp_path)
    updated = reopened.set_review(conversation_id, Review.create("rejected", 2, "跑题", "答非所问"))
    assert updated["review"]["verdict"] == "rejected"
    assert reopened.all_records()[0]["review"]["labels"] == ["跑题"]
    assert reopened.store.load_conversations()[0]["review"]["rating"] == 2
    with pytest.raises(KeyError):
        reopened.set_review("missing", Review.create("accepted"))
    # Opening one works the same way, and an unknown or malformed id is simply not found.
    assert reopened.record(conversation_id)["id"] == conversation_id
    assert reopened.record("missing") is None
    assert reopened.record("../../seeds") is None


async def test_records_survive_a_reload_with_their_steps(tmp_path):
    manager = rehearsal(tmp_path, chunk_delay=0)
    conversation_id = manager.start_job([SEED], mode="demo").conversation_ids[0]
    asyncio.create_task(answer_when_asked(manager, conversation_id))
    await manager.wait_until_finished(conversation_id)
    record = manager.store.load_conversations()[0]

    reloaded = Conversation.from_dict(record)
    assert reloaded.status == "completed" and reloaded.seed == SEED
    assert [(s.source, s.kind) for s in reloaded.steps] == [
        (s.source, s.kind) for s in manager.conversations[conversation_id].steps
    ]
    assert reloaded.transcript()[0] == {"role": "user", "content": "想知道项目怎么启动，能帮我看看吗？"}
    assert reloaded.transcript()[1]["role"] == "assistant"


# ── the real backend ─────────────────────────────────────────────────────────


async def test_a_live_turn_runs_through_agent_runner_and_its_permission_callback(tmp_path):
    """The scripted transport drives the real ``query()``; the workbench answers the CLI."""
    settings = load_settings({"AIAGENTS_WORKSPACE_ROOT": str(tmp_path)})
    transport = ScriptedTransport()
    runner = AgentRunner(settings, tracing=Tracing(settings), transport=transport)
    manager = RunManager(
        store=WorkbenchStore(tmp_path / "wb"), agent=runner, make_simulator=lambda: ScriptedUserSimulator(["你好"])
    )

    conversation_id = manager.start_job([SEED], max_turns=1, mode="live").conversation_ids[0]
    manager.allow_all(conversation_id)
    await manager.wait_until_finished(conversation_id)
    conversation = manager.conversations[conversation_id]

    assert conversation.status == "max_turns" and conversation.session_id == SESSION_ID
    assert conversation.model == MODEL
    assert [(s.source, s.kind) for s in conversation.steps] == [
        ("user", "message"),
        ("permission", "decision"),
        ("assistant", "text"),
    ]
    assert conversation.steps[1].data == {"tool_name": "Bash", "allowed": True, "reason": "本对话已设为全部自动允许"}
    assert conversation.steps[2].data["text"] == "done"
    assert conversation.usage["input_tokens"] == 12 and conversation.total_cost_usd == 0.01
    # The backend carried the workbench's approval back to the CLI side.
    assert transport.permission_response["response"]["behavior"] == "allow"
