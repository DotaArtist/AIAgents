"""The building blocks of synthesis: seeds, storage, the human approver, the
simulated user and export. None of them needs a model or a network."""

import asyncio
import json

import httpx
import pytest

from aiagents.permissions import Decision
from aiagents.synthesis import (
    Review,
    Seed,
    ScriptedUserSimulator,
    WorkbenchStore,
    export_jsonl,
    parse_user_reply,
    simulator_system_prompt,
)
from aiagents.synthesis.anthropic_user import AnthropicUserSimulator
from aiagents.synthesis.export import to_openai_messages
from aiagents.synthesis.hitl import HumanApprover
from aiagents.synthesis.seeds import parse_seeds, render_seeds, sample_seeds
from aiagents.synthesis.user_simulator import STOP_MARKER, render_transcript

# ── seeds ────────────────────────────────────────────────────────────────────


def test_seeds_round_trip_through_json_lines():
    seeds = [Seed.create("急性子", "查日志", "给出根因", ["ops"]), Seed("seed-fixed", "审查者", "核对文档")]
    text = render_seeds(seeds)
    assert text.count("\n") == 2
    restored = parse_seeds(text)
    assert [seed.to_dict() for seed in restored] == [seed.to_dict() for seed in seeds]


def test_parse_seeds_reports_the_bad_line():
    with pytest.raises(ValueError, match="第 2 行"):
        parse_seeds('{"id": "a", "persona": "x", "scenario": "y"}\nnot json\n')


def test_seed_problems_names_the_missing_field():
    assert Seed("s1", "有人格", "").problems() == ["种子 s1 缺少 scenario"]
    assert Seed("s2", "", "有场景").problems() == ["种子 s2 缺少 persona"]
    assert Seed("s3", "a", "b").problems() == []
    assert all(not seed.problems() for seed in sample_seeds())


# ── store ────────────────────────────────────────────────────────────────────


def test_store_writes_samples_on_first_launch_only(tmp_path):
    store = WorkbenchStore(tmp_path / "wb")
    assert store.load_seeds() == []
    first = store.load_seeds_or_samples()
    second = store.load_seeds_or_samples()
    assert [seed.id for seed in first] == [seed.id for seed in second]
    assert store.seeds_path.is_file()
    edited = [Seed.create("改过的人", "改过的场景")]
    store.save_seeds(edited)
    assert [seed.persona for seed in store.load_seeds()] == ["改过的人"]


def test_store_keeps_one_file_per_conversation_and_lists_newest_first(tmp_path):
    store = WorkbenchStore(tmp_path)
    first = {"id": "c1", "job_id": "job-a", "status": "completed"}
    second = {"id": "c2", "job_id": "job-b", "status": "running"}
    store.save_conversation(first)
    store.save_conversation(second)
    assert store.conversation_path("job-b", "c2").name == "c2.json"
    assert store.load_conversation("job-a", "c1") == first
    assert [record["id"] for record in store.load_conversations()] == ["c2", "c1"]


def test_store_skips_unreadable_records(tmp_path):
    store = WorkbenchStore(tmp_path)
    store.save_conversation({"id": "ok", "job_id": "job", "status": "completed"})
    store.conversation_path("job", "broken").write_text("{not json", encoding="utf-8")
    assert [record["id"] for record in store.load_conversations()] == ["ok"]


# ── the human approver ───────────────────────────────────────────────────────


async def call(approver, tool="Bash"):
    return await approver(tool, {"command": "ls"}, None)


async def test_approver_parks_the_call_until_a_person_answers():
    approver = HumanApprover()
    changes = []
    approver.bind(lambda: changes.append(approver.pending is not None))
    task = asyncio.create_task(call(approver))
    await asyncio.sleep(0)
    assert approver.pending is not None and approver.pending.tool_name == "Bash"
    assert not task.done()

    assert approver.resolve(True, remember=True) is True
    decision = await task
    assert decision == Decision(True, "人工批准")
    assert approver.pending is None
    assert approver.remembered == {"Bash"}
    assert changes == [True, False]
    assert approver.resolve(True) is False  # nothing left to answer


async def test_remembered_tools_and_allow_all_stop_asking():
    approver = HumanApprover()
    approver.remembered.add("Bash")
    decision = await call(approver)
    assert decision.allow and "总是允许" in decision.reason

    approver.allow_all()
    assert (await call(approver, "Write")).allow
    assert approver.history == []


async def test_allow_all_and_cancel_unblock_a_parked_call():
    approver = HumanApprover()
    task = asyncio.create_task(call(approver))
    await asyncio.sleep(0)
    approver.allow_all()
    assert (await task).allow is True

    approver.auto = False
    task = asyncio.create_task(call(approver))
    await asyncio.sleep(0)
    approver.cancel()
    assert (await task).allow is False


# ── the simulated user ───────────────────────────────────────────────────────


def test_user_reply_keeps_only_the_words_and_stops_on_the_marker():
    assert parse_user_reply('  "日志里最后一行是什么意思？"  ') == "日志里最后一行是什么意思？"
    assert parse_user_reply("<think>想一想</think>还没解决") == "还没解决"
    assert parse_user_reply(f"搞定了，谢谢{STOP_MARKER}") is None
    assert parse_user_reply("   ") is None


def test_simulator_prompt_carries_the_seed_and_only_the_seed():
    prompt = simulator_system_prompt(Seed("s", "急性子的运维", "服务 502", "给出根因"))
    assert "急性子的运维" in prompt and "服务 502" in prompt and "给出根因" in prompt
    assert STOP_MARKER in prompt
    assert "期望的结果" not in simulator_system_prompt(Seed("s", "a", "b"))


def test_transcript_rendering_distinguishes_speakers():
    first = render_transcript([])
    assert "还没有开始" in first
    later = render_transcript([{"role": "user", "content": "你好"}, {"role": "assistant", "content": "请讲"}])
    assert "[用户] 你好" in later and "[助手] 请讲" in later


async def test_scripted_simulator_replays_then_ends():
    simulator = ScriptedUserSimulator(["一", "", "二"])
    assert simulator.remaining == 2
    replies = [await simulator.next_message([], system_prompt="s") for _ in range(3)]
    assert replies == ["一", "二", None]


def fake_api(reply: str, *, status: int = 200):
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            {"url": str(request.url), "headers": dict(request.headers), "body": json.loads(request.content)}
        )
        return httpx.Response(status, json={"content": [{"type": "text", "text": reply}]})

    transport = httpx.MockTransport(handler)
    transport.calls = calls  # type: ignore[attr-defined]
    return transport


async def test_anthropic_simulator_sends_one_stateless_request_per_turn():
    transport = fake_api("服务怎么启动？")
    simulator = AnthropicUserSimulator(
        model="glm-x", api_key="sk-test", base_url="https://example.test/anthropic/", transport=transport
    )
    reply = await simulator.next_message([], system_prompt="SYS")
    await simulator.aclose()

    assert reply == "服务怎么启动？"
    (call,) = transport.calls
    assert call["url"] == "https://example.test/anthropic/v1/messages"
    assert call["headers"]["x-api-key"] == "sk-test"
    assert call["body"] == {
        "model": "glm-x",
        "system": "SYS",
        "messages": [{"role": "user", "content": render_transcript([])}],
        "max_tokens": 1024,
        "temperature": 1.0,
    }


async def test_anthropic_simulator_uses_bearer_token_and_reads_the_stop_marker():
    transport = fake_api(f"好的，谢谢。{STOP_MARKER}")
    simulator = AnthropicUserSimulator(model="m", auth_token="tok", transport=transport)
    transcript = [{"role": "assistant", "content": "你好"}]
    reply = await simulator.next_message(transcript, system_prompt="S")
    await simulator.aclose()

    assert reply is None
    (call,) = transport.calls
    assert call["url"] == "https://api.anthropic.com/v1/messages"
    assert call["headers"]["authorization"] == "Bearer tok"
    assert "x-api-key" not in call["headers"]
    assert "[助手] 你好" in call["body"]["messages"][0]["content"]


async def test_anthropic_simulator_surfaces_http_errors():
    simulator = AnthropicUserSimulator(model="m", api_key="k", transport=fake_api("", status=401))
    with pytest.raises(RuntimeError, match="HTTP 401"):
        await simulator.next_message([], system_prompt="S")
    await simulator.aclose()


def test_anthropic_simulator_needs_a_model_and_credentials():
    with pytest.raises(ValueError, match="AIAGENTS_SIM_MODEL"):
        AnthropicUserSimulator(model="", api_key="k")
    with pytest.raises(ValueError, match="凭据"):
        AnthropicUserSimulator(model="m")


# ── export ───────────────────────────────────────────────────────────────────


def record(*steps, verdict="accepted"):
    return {
        "id": "c1",
        "job_id": "job-1",
        "mode": "demo",
        "status": "completed",
        "turn": 1,
        "seed": {"id": "s1", "persona": "p", "scenario": "x"},
        "review": {"verdict": verdict, "rating": 4, "labels": []},
        "steps": list(steps),
    }


def test_export_maps_tool_calls_into_openai_chat_format():
    conversation = record(
        {"source": "user", "kind": "message", "data": {"text": "查一下"}},
        {"source": "assistant", "kind": "thinking", "data": {"thinking": "内部推理"}},
        {"source": "assistant", "kind": "text", "data": {"text": "我来看看。"}},
        {"source": "assistant", "kind": "tool_use", "data": {"id": "t1", "name": "Bash", "input": {"command": "ls"}}},
        {"source": "tool", "kind": "result", "data": {"tool_use_id": "t1", "text": "a.txt"}},
        {"source": "assistant", "kind": "text", "data": {"text": "只有一个文件。"}},
    )
    assert to_openai_messages(conversation, system_prompt="SYS") == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "查一下"},
        {
            "role": "assistant",
            "content": "我来看看。",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "a.txt"},
        {"role": "assistant", "content": "只有一个文件。"},
    ]


def test_export_only_includes_wanted_verdicts():
    accepted = export_jsonl([record(verdict="accepted"), record(verdict="rejected")])
    assert accepted.count(b"\n") == 1
    exported = json.loads(accepted)
    assert exported["metadata"]["verdict"] == "accepted"
    assert exported["metadata"]["seed"]["id"] == "s1"
    assert export_jsonl([record(verdict="rejected")]) == b""


def test_review_validates_form_input():
    with pytest.raises(ValueError, match="结论"):
        Review.create("maybe")
    with pytest.raises(ValueError, match="评分"):
        Review.create("accepted", rating=9)
    review = Review.create("rejected", 2, "跑题， 重复,,", "备注")
    assert review.labels == ["跑题", "重复"] and review.reviewed_at
