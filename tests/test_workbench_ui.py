"""The pages, driven through NiceGUI's simulated user: real handlers, no browser.

``tests/workbench_main.py`` builds the app for each test; the test reads its
context back through ``aiagents.workbench.pages.current()``.

The page syncs itself with the conversations every quarter of a second, so a
test always waits for an element before clicking it.
"""

import asyncio
import importlib
import json

import pytest

pytestmark = pytest.mark.nicegui_main_file("tests/workbench_main.py")


def context():
    return importlib.import_module("aiagents.workbench.pages").current()


async def until(predicate, *, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("等待条件超时")
        await asyncio.sleep(0.02)


async def settle(ctx, predicate, *, timeout: float = 10.0) -> None:
    """Like ``until``, but says where every conversation is when it gives up."""
    try:
        await until(predicate, timeout=timeout)
    except AssertionError:
        picture = "; ".join(
            f"{c.id[-2:]}: {c.status} 第{c.turn}轮 用户侧={c.user_mode}"
            f"{' 待审批' if c.approver.pending else ''}"
            for c in ctx.manager.conversations.values()
        )
        raise AssertionError(f"等待条件超时。当前对话状态：{picture}") from None


async def wait_for(user, marker: str, predicate=lambda element: True, *, timeout: float = 10.0):
    """Wait for the element carrying ``marker`` to satisfy ``predicate`` and return it.

    Refreshed parts of the page are rebuilt as new elements, so it is looked
    up again on every attempt.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            element = next(iter(user.find(marker=marker).elements))
            if predicate(element):
                return element
        except AssertionError:
            pass
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"等待 {marker} 满足条件超时")
        await asyncio.sleep(0.02)


async def click(user, marker: str) -> None:
    """Click the element carrying ``marker``, waiting for it to show up."""
    await wait_for(user, marker)
    user.find(marker=marker).click()


async def wait_gone(user, marker: str, *, timeout: float = 5.0) -> None:
    """Wait until no element carries ``marker`` any more."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            next(iter(user.find(marker=marker).elements))
        except AssertionError:
            return
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"{marker} 没有从页面上消失")
        await asyncio.sleep(0.05)


def user_steps(conversation) -> list[str]:
    return [step.data["author"] for step in conversation.steps if step.source == "user"]


async def open_page(user):
    await user.open("/")
    return context()


# ── the whole flow ───────────────────────────────────────────────────────────


async def test_rehearsal_from_start_through_review_to_export(user):
    ctx = await open_page(user)
    await user.should_see("新建合成任务")
    await user.should_see("演练模式")

    await click(user, "start-job")
    await settle(ctx, lambda: len(ctx.manager.conversations) == 3)
    first, second, third = ctx.manager.conversations.values()
    await settle(ctx, lambda: all(c.approver.pending is not None for c in (first, second, third)))
    await user.should_see("Agent 请求使用工具：Bash")

    # The first conversation is on screen: remember the approval for this tool.
    await click(user, "approve-remember")
    await settle(ctx, lambda: first.turn == 1)
    assert first.approver.remembered == {"Bash"}

    # Open another one from the list. Queue the person's line while the approval
    # is still open (it becomes the next user turn) and hand the user's side over
    # before that turn ends, then let the conversation approve itself.
    user.find(marker="conversation-table").trigger("rowClick", args=third.id)
    user.find(marker="speaker").type("这是人工写的下一句").trigger("keydown.enter")
    (await wait_for(user, "user-mode")).value = "human"
    await click(user, "approve-all")
    await settle(ctx, lambda: third.turn == 2 and user_steps(third)[:2] == ["simulated", "human"])
    ctx.manager.decide(second.id, False)
    await settle(ctx, lambda: third.status == "waiting_for_user" and third.turn == 2)
    await user.should_see("轮到你发言了")

    user.find(marker="speaker").type("再来一句").trigger("keydown.enter")
    await settle(ctx, lambda: third.status == "waiting_for_user" and third.turn == 3)
    assert user_steps(third) == ["simulated", "human", "human"]
    (await wait_for(user, "user-mode")).value = "simulated"

    # Two turns were spoken by the person, so the simulated user had two lines left.
    await settle(ctx, lambda: first.status in {"completed", "max_turns"})
    await settle(ctx, lambda: third.status == "completed", timeout=20)
    assert third.turn == 5 and user_steps(third) == ["simulated", "human", "human", "simulated", "simulated"]
    await settle(ctx, lambda: second.status == "completed")
    assert second.steps[1].data["allowed"] is False

    # Review. The denied conversation shows its decision; then mark the first one
    # accepted, with a rating and a note.
    await click(user, "tab-review")
    await wait_for(user, "review-table", lambda element: len(element.rows) == 3)
    user.find(marker="review-table").trigger("rowClick", args=second.id)
    await user.should_see("审批 Bash：拒绝")
    user.find(marker="review-table").trigger("rowClick", args=first.id)
    await user.should_see("审批 Bash：允许")
    (await wait_for(user, "verdict")).value = "accepted"
    (await wait_for(user, "rating")).value = 4
    await wait_for(user, "labels")
    user.find(marker="labels").type("清晰, 贴合画像")
    await wait_for(user, "note")
    user.find(marker="note").type("第二轮的回答偏题")
    await click(user, "save-review")
    await settle(ctx, lambda: ctx.manager.record(first.id)["review"]["verdict"] == "accepted")

    review = ctx.store.load_conversation(first.job_id, first.id)["review"]
    assert (review["verdict"], review["rating"], review["labels"], review["note"]) == (
        "accepted",
        4,
        ["清晰", "贴合画像"],
        "第二轮的回答偏题",
    )
    # Moving along the list carries the highlight, both ways.
    await click(user, "save-next-review")
    await wait_for(user, "review-table", lambda table: [row["id"] for row in table.selected] == [second.id])
    await user.should_see("审批 Bash：拒绝")
    await click(user, "prev-review")
    await wait_for(user, "review-table", lambda table: [row["id"] for row in table.selected] == [first.id])
    await user.should_see("审批 Bash：允许")

    # A filter that matches nothing leaves no table behind; stepping still works.
    (await wait_for(user, "review-filter")).value = "rejected"
    await user.should_see("没有符合条件的对话。")
    await click(user, "save-next-review")
    await user.should_see("审批 Bash：拒绝")

    # The list follows the verdict: filtering by "accepted" leaves exactly one row.
    (await wait_for(user, "review-filter")).value = "accepted"
    await wait_for(user, "review-table", lambda element: len(element.rows) == 1)

    # Export: only the accepted one goes out, tool calls included.
    await click(user, "tab-export")
    await click(user, "export-preview-button")
    preview = (await wait_for(user, "export-preview", lambda element: bool(element.content.strip()))).content
    assert '"role": "tool"' in preview and '"tool_calls"' in preview

    await click(user, "export")
    response = await user.download.next(timeout=5)
    rows = [json.loads(line) for line in response.content.decode("utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["metadata"]["verdict"] == "accepted"
    assert rows[0]["metadata"]["conversation_id"] == first.id
    assert rows[0]["messages"][0]["role"] == "user"
    await user.should_see("已导出 1 段对话")


async def test_pause_deny_and_stop_are_reachable_from_the_page(user):
    ctx = await open_page(user)
    for seed in ctx.seeds[1:]:
        (await wait_for(user, f"seed-check-{seed.id}")).value = False

    await click(user, "start-job")
    await settle(ctx, lambda: len(ctx.manager.conversations) == 1)
    (conversation,) = ctx.manager.conversations.values()
    await settle(ctx, lambda: conversation.approver.pending is not None)

    await click(user, "deny")
    await settle(ctx, lambda: conversation.turn == 1)
    assert not any(step.kind == "tool_use" for step in conversation.steps)

    await click(user, "pause")
    await settle(ctx, lambda: conversation.status == "paused")
    turns_while_paused = conversation.turn
    await asyncio.sleep(0.1)
    assert conversation.turn == turns_while_paused
    await click(user, "resume")
    await settle(ctx, lambda: conversation.status == "running" and conversation.turn >= 2)

    await click(user, "stop")
    await settle(ctx, lambda: conversation.status == "cancelled")
    await user.should_see("人工停止")
    assert ctx.store.load_conversations()[0]["status"] == "cancelled"
    # A finished conversation no longer offers the controls.
    await user.should_not_see(marker="stop")
    await user.should_not_see(marker="pause")
    # …and the composer says so instead of dropping the message silently.
    user.find(marker="speaker").type("还在吗").trigger("keydown.enter")
    await settle(ctx, lambda: user.notify.contains("对话已经结束"))


async def test_live_mode_refuses_to_start_until_it_is_configured(user):
    ctx = await open_page(user)
    assert ctx.live_problems()
    (await wait_for(user, "mode")).value = "live"
    await click(user, "start-job")
    await settle(ctx, lambda: user.notify.contains("Live 模式还不可用"))
    assert ctx.manager.conversations == {}


# ── seeds ────────────────────────────────────────────────────────────────────


async def test_seeds_tab_edits_reach_the_start_form_without_a_reload(user):
    ctx = await open_page(user)
    kept = ctx.seeds[0]
    (await wait_for(user, f"seed-check-{kept.id}")).value = False

    await click(user, "tab-seeds")
    before = len(ctx.seeds)
    await click(user, "add-seed")
    await settle(ctx, lambda: len(ctx.seeds) == before + 1)
    seed = ctx.seeds[-1]
    assert ctx.store.load_seeds()[-1].id == seed.id
    await wait_for(user, "seeds-table", lambda table: len(table.rows) == before + 1)

    ctx.update_seed(seed.id, "persona", "改过的画像")
    await wait_for(user, f"seed-check-{seed.id}", lambda box: "改过的画像" in box.text)
    # Typing in a cell reaches the seed and the file; a cell sends (row id, new text).
    user.find(marker="seed-scenario").trigger("update:modelValue", args=[seed.id, "改过的场景"])
    await settle(ctx, lambda: next(s for s in ctx.seeds if s.id == seed.id).scenario == "改过的场景")
    assert ctx.store.load_seeds()[-1].scenario == "改过的场景"
    # A tick that was cleared before the list refreshed stays cleared.
    assert (await wait_for(user, f"seed-check-{kept.id}")).value is False

    # Deleting asks first: "取消" keeps the seed, "删除" removes it. (A closed dialog is still
    # "on the page" for the simulation, so the dialog's own state tells whether it is open.)
    dialog = next(iter(user.find(marker="confirm-dialog").elements))
    user.find(marker="seed-delete").trigger("click", args=seed.id)
    await until(lambda: dialog.value is True)
    await click(user, "confirm-cancel")
    await until(lambda: dialog.value is False)
    assert any(s.id == seed.id for s in ctx.seeds)
    user.find(marker="seed-delete").trigger("click", args=seed.id)
    await until(lambda: dialog.value is True)
    await click(user, "confirm-delete")
    await settle(ctx, lambda: all(s.id != seed.id for s in ctx.seeds))
    await wait_gone(user, f"seed-check-{seed.id}")
    assert ctx.store.load_seeds()[-1].id != seed.id
