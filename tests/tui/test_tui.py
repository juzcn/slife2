"""The TUI, driven headlessly by Textual's pilot.

`run_test()` never writes to the console, which is what makes these safe on the
Windows CI runner — the one place console encoding differs.  Nothing here
asserts on captured stdout for the same reason; assertions are on widget state,
taken *inside* the `async with` block, because the widgets are gone once it
exits.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re

import pytest
from fakes import (
    FakeAgentClient,
    FakeAgentTaskClient,
    FakeMeshClient,
    FakeWatchClient,
    FakeWindowClient,
    RefusingMeshClient,
)
from fastmcp.exceptions import ToolError
from textual.widgets import Static

import slife2.helpers.timeouts as _T
from slife2.clients.toolclient import ServerCounts, ToolCounts
from slife2.libs.host import configfile
from slife2.libs.host.config import load
from slife2.libs.plugin.vocabulary import NOTE, Handover
from slife2.libs.turn.context import turn_failed_note, turn_interrupted_note
from slife2.libs.turn.events import (
    PREVIEW_CHARS,
    ContextRebuilt,
    MessageCutIn,
    TextDelta,
    ThinkingDelta,
    ToolApprovalRequested,
    ToolCallFinished,
    ToolCallStarted,
    ToolsCounted,
    TurnFinished,
    UsageReported,
    ViewCompacted,
)
from slife2.libs.turn.messages import Message, ToolCall, Usage
from slife2.libs.turn.tools import (
    CHECK_NEW_INPUT,
    CONTEXT_COMPACT,
    FUNC_TOOL_UNLOAD,
    HARNESS_CALL_PREFIX,
)
from slife2.libs.turn.watch import Closed, Snapshot, TaskBrief, TurnStarted
from slife2.tui.app import SlifeApp, TurnEventMessage
from slife2.tui.client import MCPAgentClient, TurnReply
from slife2.tui.theme import GLYPHS, PALETTE
from slife2.tui.watch import WatchScreen
from slife2.tui.widgets import (
    AssistantMessage,
    ChatView,
    ConversationPicker,
    HistoryInput,
    ModelPicker,
    PlanView,
    QuestionStrip,
    StatusBar,
    ToolCallWidget,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

SIZE = (100, 30)


def make_app(respond, *, connect_error: Exception | None = None) -> SlifeApp:
    client = FakeAgentClient(respond, connect_error=connect_error)
    return SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model_label="deepseek/deepseek-flash",
        agent="jack",
    )


def answering(text: str, *, tokens: int = 0, context: int | None = None):
    """A scripted client that streams `text` one character at a time.

    `tokens` is what the turn cost and `context` is the size it left the
    conversation at.  They are the same number unless a test says otherwise,
    which is the truth for a turn that took one model call — and a test that
    cares about the difference is the only way to tell a display that reads the
    right one from a display that reads the other.
    """

    def respond(prompt: str, on_event):
        for char in text:
            on_event(TextDelta(char))
        on_event(
            TurnFinished(
                text=text,
                usage=Usage(completion_tokens=tokens),
                last_usage=Usage(
                    completion_tokens=tokens if context is None else context
                ),
                iterations=1,
                stop_reason="stop",
            )
        )
        return text

    return respond


def tool_turn(*, ok: bool = True, result: str = "42"):
    """A scripted client that runs one tool and then answers."""

    def respond(prompt: str, on_event):
        on_event(ThinkingDelta("I should call the tool"))
        on_event(TextDelta("checking"))
        on_event(ToolCallStarted(call_id="c1", name="calc", arguments={"e": "6*7"}))
        on_event(
            ToolCallFinished(
                call_id="c1",
                name="calc",
                ok=ok,
                result_preview="42" if ok else "unknown tool",
                result_chars=len(result),
                elapsed_ms=3,
            )
        )
        on_event(TextDelta("it is 42"))
        return "checkingit is 42"

    return respond


def shown(app: SlifeApp) -> str:
    return app.query_one(ChatView).plain_text()


def status(app: SlifeApp) -> str:
    return str(app.query_one(StatusBar).content)


async def submit(pilot, text: str) -> None:
    pilot.app.query_one(HistoryInput).text = text
    await pilot.press("enter")
    await pilot.pause()


def visible_lines(app: SlifeApp) -> list[str]:
    """The text the terminal is showing — the compositor's own output.

    Not `scroll_y`: the offset was always right, and every assertion that read
    it passed while the screen stood still.  What the reader sees is the
    compositor's strips, so a repaint is only testable here.
    """
    strips = app.screen._compositor.render_strips()
    return ["".join(segment.text for segment in strip) for strip in strips]


async def repainted(app: SlifeApp, pilot, previous: list[str], tries: int = 20):
    """The screen once it differs from `previous` — a repaint, waited for."""
    lines = visible_lines(app)
    for _ in range(tries):
        if lines != previous:
            break
        await pilot.pause()
        lines = visible_lines(app)
    return lines


async def settled(pilot, condition, *, tries: int = 20) -> bool:
    """`condition` once it holds — polled, because a scroll lands a turn late.

    `scroll_to` and `scroll_end` do not move the offset when they are called:
    both defer, and the deferred scroll runs once the widget is next idle — a
    turn *after* the `pilot.pause` written to cover it.  The read right after
    that pause therefore compared the old position with itself.
    """
    for _ in range(tries):
        if condition():
            return True
        await pilot.pause()
    return bool(condition())


def wheel_over(widget, *, up: bool):
    """A wheel event over *widget*, as the driver would deliver it."""
    from textual import events

    x, y = widget.region.x + 1, widget.region.y + 1
    cls = events.MouseScrollUp if up else events.MouseScrollDown
    return cls(
        widget=None,
        x=x,
        y=y,
        delta_x=0,
        delta_y=0,
        button=0,
        shift=False,
        meta=False,
        ctrl=False,
        screen_x=x,
        screen_y=y,
        style=None,
    )


async def settle(pilot, app: SlifeApp, *, tries: int = 200) -> None:
    """Let every queued turn finish, however many there are.

    A single `pause()` is not enough once the app owns a queue: each turn ends
    by handing control back to the drain, which starts the next one, and the
    whole chain has to be pumped.  Polling the flag rather than sleeping a fixed
    time keeps this from being a race that passes on a fast machine.
    """
    for _ in range(tries):
        await pilot.pause()
        if not app._draining:
            return
    raise AssertionError("the queue never drained")


# --- the transcript ----------------------------------------------------------


async def test_a_submitted_prompt_is_streamed_into_one_block() -> None:
    """Deltas accumulate in the trailing block rather than one per token."""
    app = make_app(answering("hello"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        text = shown(app)
        assert "hello" in text
        # One user bubble plus one assistant block: two widgets, not six.
        assert (
            len(
                list(app.query_one(ChatView).query(".user-message, .assistant-message"))
            )
            == 2
        )


async def test_the_user_message_carries_a_timestamp_and_prefix() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hello")
        assert "You> hello" in shown(app)


async def test_both_sides_of_the_conversation_are_signed() -> None:
    """`You> ...` and `jack> ...`, so neither side is the unmarked one."""
    app = make_app(answering("hello"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        text = shown(app)

    assert "You> hi" in text
    assert "jack> hello" in text


async def test_the_answer_carries_its_token_count() -> None:
    app = make_app(answering("hello", tokens=830))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert "830 tokens" in shown(app)


async def test_a_turn_with_nothing_to_say_leaves_nothing_behind() -> None:
    """No empty block, and no bill hung on the previous turn's answer.

    `begin_assistant` promises a turn that says nothing leaves nothing behind,
    and the block is opened by the *answer* — so an empty one has to open
    nothing.  It used to open an `AssistantMessage` regardless, whose dim `…` is
    the widget's "still working" affordance: a turn that had finished, saying it
    was working, forever.

    The bill is the other half of the same turn.  `TurnFinished` arrives before
    the answer does, so the count was aimed at a block that did not exist and
    fell back to `_last_assistant` — the *previous* turn's — printing the silent
    turn's tokens under somebody else's words.
    """

    def respond(prompt: str, on_event):
        if prompt == "first":
            on_event(TextDelta("hello"))
            on_event(
                TurnFinished(
                    text="hello",
                    usage=Usage(completion_tokens=3),
                    last_usage=Usage(completion_tokens=3),
                    iterations=1,
                    stop_reason="stop",
                )
            )
            return "hello"
        # A turn that hit the iteration cap having said nothing: no deltas, no text.
        on_event(
            TurnFinished(
                text="",
                usage=Usage(completion_tokens=99),
                last_usage=Usage(completion_tokens=99),
                iterations=8,
                stop_reason="max_iterations",
            )
        )
        return ""

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "first")
        await settle(pilot, app)
        await submit(pilot, "second")
        await settle(pilot, app)
        text = shown(app)
        blocks = list(app.query(AssistantMessage))

    assert len(blocks) == 1, "the silent turn opened a block of its own"
    assert text.count("3 tokens") == 1, "the first turn still has its own count"
    assert "99 tokens" not in text, "the silent turn's bill landed somewhere"
    assert [row for row in text.splitlines() if row.strip() == "…"] == [], (
        "a finished turn left the working ellipsis behind"
    )


def reasoning_turn():
    """A scripted client that thinks before it answers."""

    def respond(prompt: str, on_event):
        on_event(ThinkingDelta("let me think about this"))
        on_event(TextDelta("the answer"))
        on_event(
            TurnFinished(
                text="the answer",
                usage=Usage(),
                last_usage=Usage(),
                iterations=1,
                stop_reason="stop",
            )
        )
        return "the answer"

    return respond


async def test_reasoning_on_the_answer_is_shown() -> None:
    """The final answer's reasoning is shown, not folded away.

    It is the interesting case — it is how you tell whether the model understood
    the question — so it is the one that stays open.  Collapsing is the
    *intermediate* iteration's treatment, not the default.
    """
    app = make_app(reasoning_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        widget = app.query_one(AssistantMessage)
        text = shown(app)

    assert widget.thinking == "let me think about this"
    assert widget.thinking_expanded is True
    assert "Thinking" in text
    assert "let me think about this" in text
    assert "the answer" in text


async def test_reasoning_can_be_folded_away() -> None:
    app = make_app(reasoning_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        widget = app.query_one(AssistantMessage)
        widget.action_toggle_thinking()
        await pilot.pause()

        assert widget.thinking_expanded is False
        text = shown(app)
        assert "let me think about this" not in text
        assert f"({len('let me think about this')} chars)" in text
        # ...and the answer is untouched by folding the reasoning.
        assert "the answer" in text


async def test_an_intermediate_step_folds_its_reasoning() -> None:
    """An iteration that ends in a tool call is machinery, and reads better as a line.

    The distinction is only knowable here: a tool call following a block is what
    makes that block intermediate, so it is the tool call that folds it.
    """
    app = make_app(tool_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        blocks = list(app.query(AssistantMessage))

    assert len(blocks) == 2
    assert blocks[0].thinking_expanded is False, "the pre-tool iteration should fold"
    assert blocks[1].thinking_expanded is True, "the answer should not"


async def test_a_block_with_only_reasoning_is_not_signed() -> None:
    """The signature signs an *answer*, so a reasoning-only iteration has none.

    A block is opened by whatever has something to put in it — the first delta,
    a resumed stream after a tool panel, the final answer — so a signature
    painted at construction left a bare `jack>` row in the transcript for every
    iteration that had only reasoning to show.  On a reasoning model that
    is one per tool call, and it reads as the prompt being printed over and over
    down the conversation.
    """

    def reasons_then_calls(prompt, on_event):
        on_event(ThinkingDelta("first, what is six times seven"))
        on_event(ToolCallStarted(call_id="c1", name="calc", arguments={"e": "6*7"}))
        on_event(
            ToolCallFinished(
                call_id="c1",
                name="calc",
                ok=True,
                result_preview="42",
                result_chars=2,
                elapsed_ms=1,
            )
        )
        on_event(ThinkingDelta("now say it"))
        on_event(TextDelta("42"))
        return "42"

    app = make_app(reasons_then_calls)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        rows = shown(app).splitlines()

    assert [row for row in rows if row.strip() == "jack>"] == [], (
        "a signature with nothing under it"
    )
    assert "jack> 42" in rows, "and the answer is still signed"


async def test_reasoning_is_never_mixed_into_the_answer() -> None:
    """The two are displayed differently, so they must arrive separately.

    Asserted on the fields rather than on the rendered transcript: reasoning is
    *visible* now, so its presence in the output proves nothing.  What matters
    is that it is the widget's reasoning and not part of its answer — an adapter
    that let it through as text would put the model's private working into the
    middle of its reply, which is hard to notice and impossible to undo.
    """
    app = make_app(reasoning_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        widget = app.query_one(AssistantMessage)

    assert widget.text == "the answer"
    assert widget.thinking == "let me think about this"
    assert "let me think" not in widget.text


async def test_final_answer_replaces_what_was_streamed() -> None:
    """The tool result is authoritative; a lossy stream is corrected, not kept."""

    def respond(prompt: str, on_event):
        on_event(TextDelta("garb"))
        return "the real answer"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        text = shown(app)

    assert "the real answer" in text
    assert "garb" not in text


async def test_a_note_mid_answer_still_trims_the_authoritative_text() -> None:
    """A cut-in is a new call: the block after the note is its whole answer.

    The note ends the iteration it arrived in, and the deltas after it belong to
    the next call — whose authoritative text is drawn whole, not as the
    remainder of a block the previous call had already closed.
    """

    def respond(prompt: str, on_event):
        on_event(TextDelta("The answer"))
        on_event(MessageCutIn(text="note"))
        on_event(TextDelta(" is 42"))
        return "The answer is 42"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        await settle(pilot, app)
        blocks = [widget.text for widget in app.query(AssistantMessage)]

    assert blocks == ["The answer", "The answer is 42"], (
        "the next call's answer is drawn whole after the cut-in"
    )


async def test_a_compaction_note_is_drawn_mid_turn() -> None:
    """The machinery's own call is a note; its answer is the line's text."""
    report = "Dropped 2 message(s) from this turn's model context."

    def respond(prompt: str, on_event):
        on_event(
            ToolCallFinished(
                call_id=f"{HARNESS_CALL_PREFIX}context_compact_test",
                name=CONTEXT_COMPACT,
                ok=True,
                result_preview=report,
                result_chars=len(report),
                elapsed_ms=1,
            )
        )
        on_event(TextDelta("done"))
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        await settle(pilot, app)
        notes = [str(widget.render()) for widget in app.query(".system-message")]

    assert any(report in text for text in notes)


async def test_a_model_called_compaction_is_a_panel_not_a_note() -> None:
    """The model may call `_context_compact`; that call is the model's tool use.

    A panel is the ordinary shape for a call the model made; the machinery's
    own call is the note.  The transcript shows the panel and no note.
    """
    report = "Dropped 2 message(s) from this turn's model context."

    def respond(prompt: str, on_event):
        on_event(ToolCallStarted(call_id="c1", name=CONTEXT_COMPACT, arguments={}))
        on_event(
            ToolCallFinished(
                call_id="c1",
                name=CONTEXT_COMPACT,
                ok=True,
                result_preview=report,
                result_chars=len(report),
                elapsed_ms=1,
            )
        )
        on_event(TextDelta("done"))
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        await settle(pilot, app)
        notes = [str(widget.render()) for widget in app.query(".system-message")]
        panels = [panel.tool_name for panel in app.query(ToolCallWidget)]

    assert panels == [CONTEXT_COMPACT], "a model's own call is an ordinary panel"
    assert not any(report in text for text in notes)


async def test_a_model_called_check_new_input_is_a_panel() -> None:
    """The call-id rule has no exception for `_check_new_input`.

    The message may come from any channel, and a model's own poll of the inbox
    is the model's tool call: a panel.  The delivered message's own note is the
    `MessageCutIn` line, which this turn did not emit.
    """

    def respond(prompt: str, on_event):
        on_event(ToolCallStarted(call_id="c1", name=CHECK_NEW_INPUT, arguments={}))
        on_event(
            ToolCallFinished(
                call_id="c1",
                name=CHECK_NEW_INPUT,
                ok=True,
                result_preview="hello",
                result_chars=5,
                elapsed_ms=1,
            )
        )
        on_event(TextDelta("done"))
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        await settle(pilot, app)
        panels = [panel.tool_name for panel in app.query(ToolCallWidget)]
        notes = [str(widget.render()) for widget in app.query(".system-message")]

    assert panels == [CHECK_NEW_INPUT], "a model's own call is an ordinary panel"
    assert not any("hello" in text for text in notes)


async def test_a_note_before_a_tool_call_does_not_trim_the_final_answer() -> None:
    """The account is bounded to the model call in flight.

    The authoritative answer is the *last* call's text, and a tool panel ends
    the call that streamed before it.  A note that closed a block in an earlier
    iteration recorded words the final answer does not contain — carrying them
    across the panel trimmed an answer that happened to begin with them:
    "Let me check the results: 42" became " the results: 42".
    """

    def respond(prompt: str, on_event):
        on_event(TextDelta("Let me check"))
        on_event(MessageCutIn(text="note"))
        on_event(ToolCallStarted(call_id="c1", name="calc", arguments={"e": "6*7"}))
        on_event(
            ToolCallFinished(
                call_id="c1",
                name="calc",
                ok=True,
                result_preview="42",
                result_chars=2,
                elapsed_ms=1,
            )
        )
        on_event(TextDelta("Let me check the results: 42"))
        return "Let me check the results: 42"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        await settle(pilot, app)
        blocks = [widget.text for widget in app.query(AssistantMessage)]

    assert blocks[-1] == "Let me check the results: 42", (
        "an earlier iteration's words trimmed the final answer"
    )


async def test_a_cut_in_does_not_trim_the_final_answer() -> None:
    """A cut-in closes an iteration the same way a tool panel does.

    The message is taken at a tool boundary — the cut-in's note closes the block
    it arrived in — and the answer still coming is the next call's text.  What
    streamed before the note is not a prefix of it, so the drawn-prefix account
    starts over there too.
    """

    def respond(prompt: str, on_event):
        on_event(TextDelta("Let me check"))
        on_event(MessageCutIn(text="note"))
        on_event(MessageCutIn(text="also look at the logs", channel="wechat"))
        on_event(TextDelta("Let me check the results: 42"))
        return "Let me check the results: 42"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        await settle(pilot, app)
        blocks = [widget.text for widget in app.query(AssistantMessage)]
        text = shown(app)

    assert "also look at the logs" in text
    assert blocks[-1] == "Let me check the results: 42", (
        "the words before the cut-in trimmed the final answer"
    )


async def test_a_cut_in_note_strips_the_channel_marker() -> None:
    """The delivered words, not the address the model needs.

    A channel hands its message over with the marker its reader strips: wechat
    prefixes the peer's two ids, a peer agent its own envelope.  The marker is
    content in the conversation — the model replies through it — and the window
    takes it back off everywhere it draws somebody's words (`ChatView.add_user`
    does, and SDD §10.2 states the rule).  The cut-in note is the other place a
    channel's words are drawn, so it must strip the same vocabulary rather than
    put `peer_wechat_id` on somebody's screen.
    """
    marked = '[Wechat:{"peer_wechat_id": "peer-1"}] hello'

    def respond(prompt: str, on_event):
        on_event(MessageCutIn(text=marked, channel="wechat"))
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "start")
        text = shown(app)

    assert "[hello]" in text
    assert "peer_wechat_id" not in text, "the marker is the model's, not the person's"


async def test_a_cut_in_from_this_window_keeps_words_that_look_like_a_marker() -> None:
    """A marker-shaped word is only stripped where it is the sender's envelope.

    The person's own messages carry no marker, so text they typed that merely
    begins like one is their words and stays as typed — the same rule the user
    line keeps (`is_own_channel`).
    """
    typed = '[Wechat:{"peer_wechat_id": "peer-1"}] hello'

    def respond(prompt: str, on_event):
        on_event(MessageCutIn(text=typed, channel="tui"))
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "start")
        text = shown(app)

    assert "peer_wechat_id" in text, "a person's own words are not rewritten"


async def test_model_output_is_not_parsed_as_markup() -> None:
    """`[bold]` from a model is text, not an instruction to the renderer.

    Rich's markup would raise on a stray `[`, and model output is full of them,
    so the distinction is kept by construction: every string that came from a
    model goes through `Text(...)`, which does not interpret tags.
    """
    hostile = "use [bold red]this[/] and [unclosed"
    app = make_app(answering(hostile))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert hostile in shown(app)


async def test_the_prompt_is_addressed_to_this_agent() -> None:
    """The placeholder names the agent, not the program.

    It is the only place the name is read before anything has been said, which
    is exactly why a hard-coded one is easy to miss: it looks right for the
    default and is wrong for every other name.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert app.query_one(HistoryInput).placeholder == "Message jack…"


async def test_enter_submits_and_clears_the_box() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hello")
        assert app.query_one(HistoryInput).text == ""
        assert "You> hello" in shown(app)


async def test_shift_enter_inserts_a_newline() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        prompt = app.query_one(HistoryInput)
        prompt.text = "line one"
        prompt.move_cursor(prompt.document.end)
        await pilot.press("shift+enter")
        await pilot.pause()
        assert "\n" in app.query_one(HistoryInput).text


async def test_shift_enter_is_a_newline_when_the_console_says_only_enter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Windows console drops the Shift from Shift+Enter's key record.

    Textual's Windows driver forwards only the character, so the prompt reads
    the modifier from the keyboard while it handles the Enter.  This is that
    path: the key it was handed says `enter`, and Shift being down makes it a
    line break rather than a send.
    """
    monkeypatch.setattr("slife2.tui.widgets._shift_held", lambda: True)
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        prompt = app.query_one(HistoryInput)
        prompt.text = "line one"
        prompt.move_cursor(prompt.document.end)
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one(HistoryInput).text == "line one\n"

        # With Shift up the same key sends and empties the box.
        monkeypatch.setattr("slife2.tui.widgets._shift_held", lambda: False)
        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one(HistoryInput).text == ""


async def test_the_prompt_starts_at_one_row_and_grows_with_the_draft() -> None:
    """One row is what an empty prompt costs, and the draft makes it taller.

    The box is empty most of the time and the transcript is what the screen is
    for, so the floor is a single row.  `height: auto` is what keeps a pasted
    paragraph readable in place: the box grows line by line, and by the rows a
    long line wraps onto, rather than becoming a one-row window onto the draft.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        prompt = app.query_one(HistoryInput)
        assert prompt.size.height == 1, "an empty prompt is one row"

        prompt.text = "one\ntwo\nthree"
        await pilot.pause()
        assert prompt.size.height == 3, "three lines of draft take three rows"

        # One long line wraps, and the wrapped rows grow the box the same way a
        # newline does.
        prompt.text = "x" * 500
        await pilot.pause()
        assert prompt.size.height > 1


async def test_the_prompt_rule_does_not_follow_the_focus() -> None:
    """The line above the prompt is a separator, not a focus cue.

    It stays drawn while the draft is being typed in, and it is still there
    when the keys are elsewhere — what the screen keeps is the boundary
    between the conversation and the prompt, whatever the focus is doing.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        prompt = app.query_one(HistoryInput)
        assert prompt.has_focus
        focused = prompt.styles.border_top
        app.set_focus(None)
        await pilot.pause()
        assert not prompt.has_focus
        assert prompt.styles.border_top == focused
        assert focused[0] == "solid"
        assert focused[1].hex.lower() == PALETTE["border"]


async def test_empty_input_is_not_submitted() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "   ")
        assert "You>" not in shown(app)


async def test_up_walks_back_through_previous_prompts() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "first")
        await submit(pilot, "second")
        prompt = app.query_one(HistoryInput)
        assert prompt.text == ""

        await pilot.press("up")
        await pilot.pause()
        assert prompt.text == "second"
        await pilot.press("up")
        await pilot.pause()
        assert prompt.text == "first"
        await pilot.press("down")
        await pilot.pause()
        assert prompt.text == "second"


# --- tool calls --------------------------------------------------------------


async def test_a_tool_call_is_a_panel_showing_what_it_ran() -> None:
    """The header says `calc: 6*7`, not just `calc`.

    Which tool ran is the least interesting part; what it was asked is the part
    worth a row.
    """
    app = make_app(tool_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        panel = app.query_one(ToolCallWidget)
        text = panel.plain_text()

    assert "Calc" in text
    assert "6*7" in text
    assert "done" in text


async def test_a_tool_panel_says_which_step_of_the_turn_it_is() -> None:
    """**The turn's counter**, on the row a reader already has in front of them.

    Three spellings, and each is a different answer to "how far into this turn
    are we": `(2/30)` while the turn is capped — the iteration over the cap —
    a bare `(3)` when it is not (`max_iterations` of 0 means no cap, so there is no
    denominator to write), and nothing at all for a call that arrived without a
    iteration: a rebuilt transcript keeps no such column, and `(0)` would be an iteration
    the turn never had.
    """

    def respond(prompt: str, on_event):
        on_event(
            ToolCallStarted("c1", "calc", {"e": "1"}, iteration=2, max_iterations=30)
        )
        on_event(ToolCallStarted("c2", "calc", {"e": "1"}, iteration=3))
        on_event(ToolCallStarted("c3", "calc", {"e": "1"}))
        return ""

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        rows = [panel.plain_text() for panel in app.query(ToolCallWidget)]

    assert "(2/30)" in rows[0]
    assert "(3)" in rows[1]
    assert "(" not in rows[2], "nobody said is not `(0)`"


async def test_an_expanded_panel_scrolls_its_result() -> None:
    """A long result is read by scrolling the panel, not by pushing the
    transcript off the screen.

    The panel is a scroll region of its own, and the wire carries enough of the
    result (`events.PREVIEW_CHARS`) for that region to be worth scrolling: the
    paging keys belong to the focused panel, and the transcript underneath does
    not move.
    """
    lines = "\n".join(f"line {number}" for number in range(200))

    def respond(prompt: str, on_event):
        on_event(ToolCallStarted("c1", "read_file", {"path": "big.txt"}))
        on_event(ToolCallFinished("c1", "read_file", True, lines, len(lines), 4))
        return ""

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "read it")
        panel = app.query_one(ToolCallWidget)
        panel.action_toggle_detail()
        await pilot.pause()

        assert "line 199" in panel.plain_text(), "the whole result, not a teaser"
        assert panel.max_scroll_y > 0, "the panel holds more than it shows"
        assert panel.scroll_y == 0

        panel.focus()
        await pilot.pause()
        await pilot.press("pagedown")
        await pilot.pause()

        assert panel.scroll_y > 0, "PageDown pages the panel"
        assert app.query_one(ChatView).scroll_y == 0, "the transcript stayed put"


async def test_a_tool_panel_starts_collapsed() -> None:
    app = make_app(tool_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        panel = app.query_one(ToolCallWidget)
        assert panel.collapsed is True
        assert "Arguments" not in panel.plain_text()


async def test_toggling_a_tool_panel_expands_it() -> None:
    app = make_app(tool_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        panel = app.query_one(ToolCallWidget)
        panel.action_toggle_detail()
        await pilot.pause()

        text = panel.plain_text()
        assert panel.collapsed is False
        assert "Arguments" in text
        assert "Result" in text
        assert "e = 6*7" in text
        assert "42" in text


async def test_a_collapsed_tool_says_how_long_it_took() -> None:
    """The event has carried a duration from the beginning.

    Short key, codec, and two tests — and the loop filled it with a zero, so
    the header could not have shown one whatever it did with it.  A tool that
    hung is worth seeing without expanding anything: it is the one thing about
    a finished call that the result text does not say.
    """
    app = make_app(tool_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        panel = app.query_one(ToolCallWidget)

        collapsed = panel.plain_text()

    assert panel.collapsed is True, "the header is the whole point of collapsing"
    assert "3ms" in collapsed, "the duration is on the row that is always visible"


async def test_a_failed_tool_says_error() -> None:
    app = make_app(tool_turn(ok=False))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "weather?")
        panel = app.query_one(ToolCallWidget)
        row = panel.plain_text()
        panel.action_toggle_detail()
        expanded = panel.plain_text()

    assert "error" in row
    assert "Error" in expanded


async def test_a_running_tool_says_running() -> None:
    """Before the result lands the row has to say something is happening.

    **Read while the turn is still going**, which is the only time this state is
    true of a panel.  A turn that is over settles whatever it left open
    (`ChatView.settle_tools`), so the same panel read after the turn ended says
    `interrupted` — see the two tests above.  The earlier spelling of this test
    had the client return immediately, so the turn it read the panel in was
    already over.
    """
    started = asyncio.Event()

    async def calls_then_hangs(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        on_event(ToolCallStarted(call_id="c1", name="calc", arguments={"e": "1"}))
        started.set()
        await asyncio.sleep(30)
        return TurnReply("")

    app = make_app(answering("unused"))
    app._client_factory().run_turn = calls_then_hangs  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await pilot.pause()
        assert "running" in app.query_one(ToolCallWidget).plain_text()
        await pilot.press("escape")


async def test_text_after_a_tool_panel_opens_a_new_block() -> None:
    """A tool panel ends the text block, not the turn — text resumes below it."""
    app = make_app(tool_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "6*7?")
        assert "it is 42" in shown(app)
        blocks = app.query_one(ChatView).query(".assistant-message")
        assert len(list(blocks)) == 2, "text after a tool panel is its own block"


async def test_tool_panels_do_not_pile_up_across_turns() -> None:
    """Every panel stays on screen; the map holds only calls still in flight.

    The map the transcript keeps is what a result finds its panel through, and it
    was never pruned: one widget handle per call, for the life of the window, so
    a day of agent work — thousands of calls, each with its own id — retained
    thousands of handles that nothing would ever look up again.  A completed call
    is removed when its result lands, and a new turn clears whatever is left
    (`add_user`), which is also what settles what a reused id means: a call id is
    unique only within the turn that used it, so a later turn registering `c1`
    cannot complete the earlier turn's panel of the same name.

    Distinct ids per turn are the point of the count — one id reused five times
    overwrites itself and would read as bounded even while leaking.
    """

    def respond(prompt: str, on_event):
        call = f"call-{prompt}"
        on_event(ToolCallStarted(call_id=call, name="calc", arguments={"e": "1"}))
        on_event(
            ToolCallFinished(
                call_id=call,
                name="calc",
                ok=True,
                result_preview="1",
                result_chars=1,
                elapsed_ms=1,
            )
        )
        return "1"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        for index in range(5):
            await submit(pilot, f"q{index}")
            await settle(pilot, app)
        chat = app.query_one(ChatView)
        panels = list(app.query(ToolCallWidget))

    assert len(panels) == 5, "the transcript is still the whole conversation"
    assert len(chat._tools) == 0, "no completed call is still addressable"


# --- scrolling the transcript -------------------------------------------------


#: An answer taller than the 30-row test screen, so the transcript really does
#: have somewhere to scroll to.
SCROLLABLE = "\n".join(f"line {n}" for n in range(60))


async def overflowing_transcript(pilot, app: SlifeApp) -> ChatView:
    """Submit a prompt whose answer overflows the screen, and return the view.

    Every test here starts from "the reader is at the tail", so the start is
    asserted rather than assumed: a `scroll_end` is deferred, and a test that
    began somewhere else would pass or fail for the wrong reason.
    """
    await submit(pilot, "hi")
    transcript = app.query_one(ChatView)
    await settle(pilot, app)
    assert await settled(pilot, lambda: transcript.max_scroll_y > 0), (
        "the answer has to overflow, or none of this section means anything"
    )
    assert await settled(
        pilot, lambda: transcript.scroll_y == transcript.max_scroll_y
    ), "and it has to come to rest at its tail"
    return transcript


async def test_page_up_and_page_down_move_the_transcript() -> None:
    """PageUp/PageDown page the transcript, not the three-row draft.

    `TextArea` claims both keys to page through its *own* text, and the prompt
    is what always has focus — so without a binding here to take them back, the
    transcript's only ways to move were the wheel and a scrollbar the stylesheet
    hides.  The keys were simply dead.
    """
    app = make_app(answering(SCROLLABLE))
    async with app.run_test(size=SIZE) as pilot:
        transcript = await overflowing_transcript(pilot, app)

        await pilot.press("pageup")
        assert await settled(
            pilot, lambda: transcript.scroll_y < transcript.max_scroll_y
        )
        paged_up = transcript.scroll_y

        await pilot.press("pagedown")
        assert await settled(pilot, lambda: transcript.scroll_y > paged_up)


async def test_home_and_end_jump_to_the_ends() -> None:
    """Home/End go to the transcript even though the prompt has focus.

    `priority=True` on the app's bindings is what does it: the priority pass
    runs *before* the focused widget, and the focused widget is the prompt,
    whose `TextArea` binds both keys to the ends of the line the cursor is on.
    What the draft keeps is the Emacs spelling of each, which is the bargain
    this window makes.
    """
    app = make_app(answering(SCROLLABLE))
    async with app.run_test(size=SIZE) as pilot:
        transcript = await overflowing_transcript(pilot, app)

        await pilot.press("home")
        assert await settled(pilot, lambda: transcript.scroll_y == 0)
        reading = transcript._at_tail

        await pilot.press("end")
        assert await settled(
            pilot, lambda: transcript.scroll_y == transcript.max_scroll_y
        )
        following = transcript._at_tail

    assert reading is False, "scrolling up into history stopped the following"
    assert following is True, "and End resumed it"


def watch_snapshot(*, turns: int = 12) -> Snapshot:
    """A watched conversation long enough for its transcript to scroll."""
    return Snapshot(
        [
            stored(
                Message(role="user", content=f"question {index}"),
                Message(role="assistant", content="word " * 60),
                turn_id=index + 1,
            )
            for index in range(turns)
        ]
    )


async def test_a_connection_error_is_shown_literally_not_as_markup() -> None:
    """A transport's sentence is text, not markup.

    `Static.update` parses its argument as Textual markup, and the connection
    reason is an exception's own words: a `[bold]` was swallowed (the reason
    read with words missing) and a `[/]` raised `MarkupError` out of the status
    refresh — killing the drain that was reporting the failure.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE):
        bar = app.query_one(StatusBar)
        bar.update_status(connection="refused [bold] [/] broken", connected=False)
        # The doubled brackets are Textual's escape, which is what makes the
        # sentence render as text instead of being swallowed or raising.
        assert "refused [[bold] [[/] broken" in str(bar.content)


async def test_the_status_bar_names_the_post_a_run_holds() -> None:
    """**The bar shows the role beside the name**: `jack.coder.dev`, the same
    spelling `--post coder.dev` takes.  The claim is the binding, so a take or
    leave while the window is open moves the bar with it.
    """
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now("jack", post="coder", post_profile="dev"))
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE):
        assert "jack.coder.dev" in status(app)

        write_claim(AgentClaim.now("jack"))  # clocked off
        app._refresh_status()
        assert "jack.coder.dev" not in status(app)
        assert "jack" in status(app)


async def test_home_and_end_follow_the_watch_screen_not_the_hidden_one() -> None:
    """The app's priority scroll keys act on the screen in front.

    `_transcript` resolves through the app's own DOM, which is the *default*
    screen: with a watch pushed, Home/End moved the transcript underneath while
    the watched one — the only one anybody can see — stayed where it was.
    """
    watch = FakeWatchClient((watch_snapshot(),), finish=True)
    app = window(FakeAgentClient(answering("ok")))
    async with app.run_test(size=SIZE) as pilot:
        app.push_screen(WatchScreen("scout", lambda: watch))
        await asyncio.wait_for(watch.watching.wait(), timeout=5)
        await pilot.pause()
        await pilot.pause()

        watched = app.screen.query_one(ChatView)
        assert watched.max_scroll_y > 0, "the watch has somewhere to scroll"
        watched.scroll_home(animate=False)
        await pilot.pause()

        await pilot.press("end")
        assert await settled(pilot, lambda: watched.scroll_y == watched.max_scroll_y), (
            "End moved the watched transcript"
        )

        await pilot.press("home")
        assert await settled(pilot, lambda: watched.scroll_y == 0), (
            "Home brought the watched transcript back to its top"
        )

        await pilot.press("escape")
        await pilot.pause()


async def test_ctrl_s_on_a_watch_screen_does_not_mount_a_hidden_picker() -> None:
    """The model picker is the window's own screen's, like the subagent picker.

    Without the guard, Ctrl+S mounted a `ModelPicker` in the transcript
    underneath the watch, focused it there, and latched `_switching` — so the
    key looked dead and the picker was only found after Esc closed the watch.
    """
    watch = FakeWatchClient((Snapshot([]),), finish=True)
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        app.push_screen(WatchScreen("scout", lambda: watch))
        await asyncio.wait_for(watch.watching.wait(), timeout=5)
        await pilot.pause()

        await pilot.press("ctrl+s")
        await pilot.pause()

        assert len(app.screen_stack) == 2, "the watch stayed in front"
        assert not app.screen.query(ModelPicker), "nothing mounted on the watch"
        assert not app.query(ModelPicker), "nothing mounted in the hidden window"
        assert app._switching is False, "the key is not latched"

        await pilot.press("escape")
        await pilot.pause()


async def test_a_scroll_repaints_what_is_on_screen() -> None:
    """A scroll must repaint, not just move the offset.

    `ChatView.watch_scroll_y` overrides Textual's watcher, and the override has
    to delegate: the base one is what repaints the widget at the new offset.
    Dropping the delegation moved the offset and left the screen exactly as it
    was — which is why this section reads the compositor rather than `scroll_y`,
    and why every assertion on the offset stayed green through the bug.
    """
    app = make_app(answering(SCROLLABLE))
    async with app.run_test(size=SIZE) as pilot:
        transcript = await overflowing_transcript(pilot, app)
        at_tail = visible_lines(app)

        transcript.scroll_to(y=0, animate=False)
        moved = await repainted(app, pilot, at_tail)

    assert moved != at_tail, "the offset moved and the screen stood still"
    assert moved[0] != at_tail[0], "the top row is a different row now"


async def test_the_wheel_over_the_prompt_moves_the_transcript() -> None:
    """A tick aimed at the bottom of the screen still moves the reading.

    Textual delivers a wheel tick to the widget under the pointer, and that
    widget is the prompt whenever the pointer sits low on the screen — where it
    lands after typing.  The draft has nothing to scroll and the base handler
    neither moved it nor stopped the tick, so the tick bubbled to a Screen with
    no scroll to give it and the transcript never moved.
    """
    app = make_app(answering(SCROLLABLE))
    async with app.run_test(size=SIZE) as pilot:
        transcript = await overflowing_transcript(pilot, app)
        prompt = app.query_one(HistoryInput)
        prompt.focus()
        await pilot.pause()

        before = transcript.scroll_y
        app.screen._forward_event(wheel_over(prompt, up=True))
        assert await settled(pilot, lambda: transcript.scroll_y < before)
        focused = app.focused

    assert isinstance(focused, HistoryInput), "the wheel must not move focus"


async def test_a_streaming_turn_does_not_drag_a_reader_back_to_the_tail() -> None:
    """The other half of the bug: tokens undid every page the reader turned.

    Every token and every mounted widget landed on an unconditional
    `scroll_end`, so the wheel and the keys both looked dead while the model was
    working and worked again once it was idle.  Following is sticky — it holds
    while the reader asks for the end, and stops the moment they ask for
    anything else.
    """
    arrived = asyncio.Event()
    release = asyncio.Event()

    async def streams_in_two(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        on_event(TextDelta(SCROLLABLE))
        arrived.set()
        await release.wait()
        on_event(TextDelta("\nand more"))
        return TurnReply(SCROLLABLE + "\nand more")

    app = make_app(answering("unused"))
    app._client_factory().run_turn = streams_in_two

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await asyncio.wait_for(
            arrived.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        transcript = app.query_one(ChatView)
        assert await settled(pilot, lambda: transcript.max_scroll_y > 0)

        await pilot.press("pageup")
        assert await settled(
            pilot, lambda: transcript.scroll_y < transcript.max_scroll_y
        )
        held = transcript.scroll_y

        release.set()
        await settle(pilot, app)
        after = transcript.scroll_y

    assert after == held, "a streamed token dragged the reader back to the tail"


async def test_sending_a_message_returns_to_the_tail() -> None:
    """The reader's own send goes to the end, however far up they had read.

    Sticky following is what keeps a streaming turn from pulling the page out
    from under a reader in history; the other half of it is that the reader's
    own message is not held back with the stream.  Without the re-arm the
    message is written below the fold and the answer under that, so a reader who
    had scrolled up sees nothing at all happen.
    """
    app = make_app(answering(SCROLLABLE))
    async with app.run_test(size=SIZE) as pilot:
        transcript = await overflowing_transcript(pilot, app)

        await pilot.press("pageup")
        assert await settled(
            pilot, lambda: transcript.scroll_y < transcript.max_scroll_y
        )

        await submit(pilot, "another")
        await settle(pilot, app)
        assert await settled(
            pilot, lambda: transcript.scroll_y == transcript.max_scroll_y
        )


# --- the keyboard, once the transcript has it ---------------------------------


async def test_typing_after_focusing_a_message_still_reaches_the_prompt() -> None:
    """A click lands focus on a message; typing has to go on working.

    The transcript's widgets are focusable — that is what gives a message Enter
    and Space to unfold its reasoning, and a tool panel the same to open — so a
    click is enough to take the keyboard off the prompt, and the next letter
    typed would go nowhere.
    """
    app = make_app(answering("hello"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        app.query_one(AssistantMessage).focus()
        await pilot.pause()

        await pilot.press("o", "k")
        await pilot.pause()
        typed = app.query_one(HistoryInput).text

    assert typed == "ok"


async def test_space_on_a_message_unfolds_its_reasoning() -> None:
    """Space is the message's, not the redirect's.

    It is printable, so a redirect that took every printable key would type a
    space into the prompt instead of running the binding the message was made
    focusable for.
    """
    app = make_app(reasoning_turn())
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        block = app.query_one(AssistantMessage)
        block.focus()
        await pilot.pause()

        await pilot.press("space")
        await pilot.pause()
        expanded = block.thinking_expanded
        typed = app.query_one(HistoryInput).text

    assert expanded is False, "space did not reach the message's own binding"
    assert typed == "", "and it did not fall through into the prompt"


# --- a window opened after a restart ------------------------------------------


def stored(
    *messages: Message,
    turn_id: int = 1,
    asked: str = "",
    context: int = 0,
    channel: str = "tui",
) -> dict:
    """One stored turn, as the server hands it back.

    Built from the real message model rather than by writing the dicts out by
    hand: the tool-call half of the shape (`arguments` as a JSON *string*,
    nested under `function`) is exactly the kind of thing a fixture that spells
    it itself gets subtly wrong and then proves itself right about.

    `context` is how large the conversation had become by the end of the turn —
    `TurnRecord.context_tokens`, which `to_wire` always sends and the bar reads.

    `channel` is where the turn came in on: this window's own (`tui`), or the key
    a plugin runs under for a turn somebody else's message started.
    """
    return {
        "turn_id": turn_id,
        # `to_record`, because that is what the turn log is written with: the
        # wire's message plus the display metadata it does not carry (a cut-in's
        # channel).  A fixture built from `to_wire` would prove a rebuilt
        # transcript works on a shape the server never stores.
        "messages": [message.to_record() for message in messages],
        "created_at": asked,
        "completed_at": None,
        "channel": channel,
        "what_model": "fake",
        "token_count": context,
        "context_tokens": context,
    }


def answering_with(*turns: dict, text: str = "ok"):
    """A client that has a previous conversation and answers plainly."""
    client = FakeAgentClient(answering(text))
    client.turns = list(turns)
    return client


def window(client: FakeAgentClient, **kwargs) -> SlifeApp:
    return SlifeApp(
        "http://test/mcp", client_factory=lambda: client, agent="jack", **kwargs
    )


CONVERSATION = [
    stored(
        Message(role="user", content="what is 6*7?"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="calc", arguments={"e": "6*7"})],
        ),
        Message(role="tool", content="42", tool_call_id="c1"),
        Message(role="assistant", content="it is 42"),
        turn_id=1,
    ),
    stored(
        Message(role="user", content="and times two?"),
        Message(role="assistant", content="84"),
        turn_id=2,
    ),
]


async def restored(pilot, app: SlifeApp) -> None:
    """Wait for the window's one read of the history to have landed."""
    assert await settled(pilot, lambda: app._restored), "the history was never read"


async def test_a_restarted_window_shows_the_conversation_it_left() -> None:
    """The whole point: nothing about the screen should say "restart".

    The server has restored the *context* the moment it builds a loop, so a
    window that drew nothing was the only part of the system acting as though
    the conversation were over — blank, while the model went on answering from a
    history the user could not see.
    """
    client = answering_with(*CONVERSATION)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)
        panels = list(app.query(ToolCallWidget))

    assert "You> what is 6*7?" in text
    assert "jack> it is 42" in text
    assert "You> and times two?" in text
    assert "jack> 84" in text
    # ...and the work between the question and the answer, which a rebuild that
    # only replayed the text would leave out.
    assert len(panels) == 1
    assert "Calc" in panels[0].plain_text()


async def test_the_status_bar_shows_the_display_mode_and_ctrl_l_toggles_it() -> None:
    """**The mode is visible and the key switches it.**  Classic is the
    default; Ctrl+L toggles, the bar says which mode is active, and the choice
    is written to `tui.display:` so the next start restores it."""
    path = configfile.config_path()
    client = FakeAgentClient(answering("ok"))
    app = window(client)
    app._config_path = str(path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert "classic mode" in status(app)
        assert "Live mode" not in status(app)

        await pilot.press("ctrl+l")
        await pilot.pause()
        assert "Live mode" in status(app)
        assert load(path).tui.display == "live"

        await pilot.press("ctrl+l")
        await pilot.pause()
        assert "classic mode" in status(app)
        assert load(path).tui.display == "classic"


async def test_live_mode_still_renders_the_restored_history_at_startup() -> None:
    """**Live mode is special only on a change.**  Opening in live mode still
    draws the stored conversation just as classic does."""
    client = answering_with(*CONVERSATION)
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)
    assert "You> what is 6*7?" in text
    assert "jack> it is 42" in text
    assert "You> and times two?" in text
    assert "jack> 84" in text


async def test_classic_leaves_the_view_alone_when_a_compaction_hides_messages() -> None:
    """The classic transcript is unchanged: a view-change event draws nothing."""

    def respond(prompt: str, on_event) -> str:
        on_event(ViewCompacted(("1.1", "1.2")))
        on_event(TextDelta("answer"))
        return "answer"

    client = answering_with(*CONVERSATION)
    client._respond = respond
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "hi")
        await settle(pilot, app)
        text = shown(app)
    assert "You> what is 6*7?" in text
    assert "Calc" in text
    assert "jack> it is 42" in text


async def test_live_mode_hides_what_a_compaction_hides_and_shows_it_on_a_rebuild() -> (
    None
):
    """**Live mode follows the model's projection.**  A compaction hides the
    tool exchange it dropped; a rebuild resets that projection and shows it
    again."""

    def respond(prompt: str, on_event) -> str:
        on_event(ViewCompacted(("1.1", "1.2")))
        on_event(TextDelta("answer"))
        return "answer"

    client = answering_with(*CONVERSATION)
    client._respond = respond
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "hi")
        await settle(pilot, app)
        hidden_text = shown(app)
        assert "You> what is 6*7?" in hidden_text
        assert "Calc" not in hidden_text
        assert "jack> it is 42" in hidden_text

    # A second window whose turn compacts and then rebuilds the context: the
    # rebuild's reset makes the hidden exchange visible again.
    client = answering_with(*CONVERSATION)
    gate = asyncio.Event()

    async def related(prompt, on_event, **kwargs):
        on_event(ViewCompacted(("1.1", "1.2")))
        on_event(ContextRebuilt((1, 2)))
        on_event(TextDelta("answer"))
        await gate.wait()
        return TurnReply("answer")

    client.run_turn = related  # type: ignore[method-assign]
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        reads = client.reads
        await submit(pilot, "hi")
        assert await settled(pilot, lambda: client.reads > reads)
        assert await settled(pilot, lambda: "Calc" in shown(app))
        text = shown(app)
        assert "You> hi" in text
        assert "jack> answer" in text
        gate.set()
        await settle(pilot, app)


async def test_live_mode_hides_a_compacted_exchange_of_the_running_turn() -> None:
    """**The running turn's messages are addressable too.**  A compaction names
    the live ids of this turn's tool exchange; its streamed text and panel go
    with it."""
    gate = asyncio.Event()
    client = FakeAgentClient(answering("unused"))

    async def run_turn(prompt, on_event, **kwargs):
        on_event(TextDelta("checking"))
        on_event(
            ToolCallStarted(
                call_id="c1", name="calc", arguments={"e": "6*7"}, mid="cur.1"
            )
        )
        on_event(
            ToolCallFinished(
                call_id="c1",
                name="calc",
                ok=True,
                result_preview="42",
                result_chars=2,
                elapsed_ms=1,
                mid="cur.2",
            )
        )
        on_event(ViewCompacted(("cur.1", "cur.2")))
        on_event(TextDelta("answer"))
        await gate.wait()
        return TurnReply("checkinganswer")

    client.run_turn = run_turn  # type: ignore[method-assign]
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "hi")
        await pilot.pause()
        text = shown(app)
        assert "You> hi" in text
        assert "checking" not in text
        assert "Calc" not in text
        assert "jack> answer" in text
        gate.set()
        await settle(pilot, app)


async def test_switching_classic_to_live_applies_a_compaction_already_seen() -> None:
    """What classic ignored is tracked, so Ctrl+L shows the current view."""
    gate = asyncio.Event()
    client = answering_with(*CONVERSATION)

    async def run_turn(prompt, on_event, **kwargs):
        on_event(ViewCompacted(("1.1", "1.2")))
        on_event(TextDelta("answer"))
        await gate.wait()
        return TurnReply("answer")

    client.run_turn = run_turn  # type: ignore[method-assign]
    app = window(client)  # classic
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "hi")
        await pilot.pause()
        assert "Calc" in shown(app), "classic keeps what it drew"
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert "Calc" not in shown(app), "live applies the hidden set it tracked"
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert "Calc" in shown(app), "classic shows the transcript whole again"
        gate.set()
        await settle(pilot, app)


async def test_live_mode_hides_a_later_turns_compaction_of_an_earlier_turn() -> None:
    """**A turn that ran live is redrawn under its historical ids.**  A
    compaction in the next turn names `{turn_id}.{index}`; the redraw on the
    view change gives the earlier turn's widgets those ids before hiding."""
    client = FakeAgentClient(answering("unused"))
    gate = asyncio.Event()
    turns_run = 0

    async def run_turn(prompt, on_event, **kwargs):
        nonlocal turns_run
        turns_run += 1
        if turns_run == 1:
            on_event(TextDelta("checking"))
            on_event(
                ToolCallStarted(
                    call_id="c1", name="calc", arguments={"e": "6*7"}, mid="cur.1"
                )
            )
            on_event(
                ToolCallFinished(
                    call_id="c1",
                    name="calc",
                    ok=True,
                    result_preview="42",
                    result_chars=2,
                    elapsed_ms=1,
                    mid="cur.2",
                )
            )
            on_event(TextDelta("it is 42"))
            # The server stores the turn before answering its caller.
            client.turns = [CONVERSATION[0]]
            return TurnReply("checkingit is 42")
        on_event(ViewCompacted(("1.1", "1.2")))
        on_event(TextDelta("second"))
        await gate.wait()
        return TurnReply("second")

    client.run_turn = run_turn  # type: ignore[method-assign]
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "one")
        await settle(pilot, app)
        assert "Calc" in shown(app)
        reads = client.reads
        await submit(pilot, "two")
        assert await settled(pilot, lambda: client.reads > reads)
        assert await settled(pilot, lambda: "Calc" not in shown(app))
        text = shown(app)
        assert "jack> it is 42" in text
        assert "You> two" in text
        assert "jack> second" in text
        gate.set()
        await settle(pilot, app)


async def test_switching_live_back_to_classic_restores_the_classic_transcript() -> None:
    """**The classic transcript is kept, not replaced.**  A live rebuild drops
    a turn and recalls another, and a compaction hides a message; switching to
    classic shows the original classic history and the running turn whole, and
    switching back to live re-applies the live view."""
    recalled = stored(
        Message(role="user", content="recalled question"),
        Message(role="assistant", content="recalled answer"),
        turn_id=9,
    )
    client = answering_with(*CONVERSATION)
    gate = asyncio.Event()

    async def run_turn(prompt, on_event, **kwargs):
        client.turns = [CONVERSATION[1], recalled]
        on_event(ContextRebuilt((2, 9)))
        on_event(ViewCompacted(("2.0",)))
        on_event(TextDelta("answer"))
        await gate.wait()
        return TurnReply("answer")

    client.run_turn = run_turn  # type: ignore[method-assign]
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        reads = client.reads
        await submit(pilot, "now")
        assert await settled(pilot, lambda: client.reads > reads)
        assert await settled(pilot, lambda: "recalled question" in shown(app))
        text = shown(app)
        assert "You> what is 6*7?" not in text
        assert "You> and times two?" not in text
        assert "jack> answer" in text

        await pilot.press("ctrl+l")
        await pilot.pause()
        classic = shown(app)
        assert "You> what is 6*7?" in classic, "the dropped turn is back"
        assert "jack> it is 42" in classic
        assert "You> and times two?" in classic, "the hidden message is back"
        assert "recalled question" not in classic, "the live-only recall is gone"
        assert "You> now" in classic
        assert "jack> answer" in classic

        reads = client.reads
        await pilot.press("ctrl+l")
        assert await settled(pilot, lambda: client.reads > reads)
        assert await settled(
            pilot,
            lambda: (
                "recalled question" in shown(app)
                and "You> what is 6*7?" not in shown(app)
            ),
        )
        live = shown(app)
        assert "You> and times two?" not in live
        assert "You> now" in live
        assert "jack> answer" in live
        gate.set()
        await settle(pilot, app)


async def test_live_mode_redraws_the_history_after_a_rebuild_and_keeps_the_turn() -> (
    None
):
    """**The rebuild redraw.**  The window reads the rebuilt stored context and
    replaces the history above the running turn: dropped turns disappear,
    recalled turns appear, and the turn's own bubble and answer stay."""
    recalled = stored(
        Message(role="user", content="recalled question"),
        Message(role="assistant", content="recalled answer"),
        turn_id=9,
    )
    client = answering_with(*CONVERSATION)
    gate = asyncio.Event()
    client.prompts = []

    async def run_turn(prompt, on_event, **kwargs):
        # The rebuild lands mid-turn: the history is replaced while the running
        # turn's own widgets must stay.
        client.turns = [CONVERSATION[1], recalled]
        on_event(ContextRebuilt((2, 9)))
        on_event(TextDelta("answer"))
        await gate.wait()
        return TurnReply("answer")

    client.run_turn = run_turn  # type: ignore[method-assign]
    app = window(client, display_mode="live")
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        reads = client.reads
        await submit(pilot, "now")
        assert await settled(pilot, lambda: client.reads > reads)
        assert await settled(pilot, lambda: "recalled question" in shown(app))
        text = shown(app)
        assert "You> what is 6*7?" not in text, "the dropped turn is gone"
        assert "You> and times two?" in text
        assert "jack> 84" in text
        assert "You> recalled question" in text
        assert "jack> recalled answer" in text
        assert "You> now" in text
        assert "jack> answer" in text
        assert text.index("recalled answer") < text.index("You> now")
        assert "[restored" not in text, "a redraw is not a restore"
        gate.set()
        await settle(pilot, app)


async def test_a_restored_failed_turn_reads_as_the_harness_line_not_an_answer() -> None:
    """The ending the harness wrote is the harness's, and the screen says so.

    The record carries a turn's failure as an assistant message, because that is
    where a turn's ending lives and there is no column for it; drawing that as
    an answer would show the model saying something it never said.  What the
    person sees is the same kind of line as `[interrupted]`, with the reason
    quoted.
    """
    client = answering_with(
        stored(
            Message(role="user", content="one"),
            Message(
                role="assistant",
                content=turn_failed_note("RuntimeError: the provider answered 500"),
            ),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

    assert "You> one" in text
    assert "turn failed: RuntimeError: the provider answered 500" in text
    assert "jack> [TURN-FAILED" not in text, "the harness's line is not the model's"


async def test_a_restored_interrupted_turn_reads_as_the_harness_line_not_an_answer() -> (
    None
):
    """A cancelled turn's marker is the harness's line, not the model's words.

    The record closes every turn with an assistant message; a turn cut short
    closes with `[TURN-INTERRUPTED:…]` and its reason.  Drawing that as an
    answer would show the model saying something it never said, so the restored
    transcript draws the same kind of line as `[interrupted]`.
    """
    client = answering_with(
        stored(
            Message(role="user", content="one"),
            Message(role="assistant", content=turn_interrupted_note("cancelled")),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

    assert "You> one" in text
    assert "turn interrupted: cancelled" in text
    assert "jack> [TURN-INTERRUPTED" not in text, (
        "the harness's line is not the model's"
    )


async def test_an_unload_note_is_drawn_mid_turn() -> None:
    """The trim is a machinery call; its five lists become the names that left."""
    answer = json.dumps(
        {
            "unloaded": ["subagent_group_member_list"],
            "refused": [],
            "no_load_state": [],
            "unknown": [],
            "not_loaded": [],
        }
    )

    def respond(prompt: str, on_event):
        on_event(
            ToolCallFinished(
                call_id=f"{HARNESS_CALL_PREFIX}func_tool_unload_test",
                name=FUNC_TOOL_UNLOAD,
                ok=True,
                result_preview=answer,
                result_chars=len(answer),
                elapsed_ms=1,
            )
        )
        on_event(TextDelta("done"))
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        await settle(pilot, app)
        notes = [str(widget.render()) for widget in app.query(".system-message")]

    assert any("[unloaded: subagent_group_member_list]" in text for text in notes)


async def test_a_restored_compaction_reads_as_the_tools_own_output() -> None:
    """The machinery's pair is a note; the model's own call is an ordinary panel.

    The machinery's answer is the note, the same text the model read and the
    live line showed.  A model's own call to the same tool keeps its own id and
    draws a panel — the call is the model's.
    """
    report = "Dropped 2 message(s) from this turn's model context."
    own = "Dropped 1 message(s) from this turn's model context."
    client = answering_with(
        stored(
            Message(role="user", content="one"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id=f"{HARNESS_CALL_PREFIX}context_compact_test",
                        name=CONTEXT_COMPACT,
                    )
                ],
            ),
            Message(
                role="tool",
                content=report,
                tool_call_id=f"{HARNESS_CALL_PREFIX}context_compact_test",
            ),
            Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c1", name=CONTEXT_COMPACT)],
            ),
            Message(role="tool", content=own, tool_call_id="c1"),
            Message(role="assistant", content="done"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)
        panels = list(app.query(ToolCallWidget))

    assert f"[{report}]" in text
    assert f"[{own}]" not in text, "the model's own call is not a note"
    assert [panel.tool_name for panel in panels] == [CONTEXT_COMPACT], (
        "a model's own call is an ordinary panel"
    )


async def test_a_name_that_has_never_run_shows_nothing() -> None:
    """No empty heading, and no "restored 0 turns": that is inventing an event."""
    app = window(answering_with())
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert shown(app) == ""
        assert app.query_one(PlanView).plain_text() == "", "no plan, no strip"
        assert not app.query_one(PlanView).display


PLAN_ITEMS = [
    {"text": "read the config", "status": "done"},
    {"text": "run the tests", "status": "active"},
]


async def test_the_plan_comes_back_with_the_history() -> None:
    """The plan is conversation state, and a window that opens must show it.

    It is read with the history rather than scavenged from the restored turns:
    a rebuild may have dropped the turn that wrote it, and the file is what the
    model's next turn will be given regardless.
    """
    client = answering_with(*CONVERSATION)
    client.plan = PLAN_ITEMS
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        view = app.query_one(PlanView)
        text = view.plain_text()
        showing = view.display

    assert "plan 1/2" in text
    assert "read the config" in text
    assert "run the tests" in text
    assert showing


def plan_turn(items: list[dict[str, str]], *, ok: bool = True):
    """A scripted turn that writes one plan and then answers."""

    def respond(prompt: str, on_event):
        on_event(
            ToolCallStarted(call_id="p1", name="plan_write", arguments={"items": items})
        )
        on_event(
            ToolCallFinished(
                call_id="p1",
                name="plan_write",
                ok=ok,
                result_preview='{"done": 0, "total": 2}',
                result_chars=24,
                elapsed_ms=1,
            )
        )
        on_event(
            TurnFinished(
                text="planned",
                usage=Usage(),
                last_usage=Usage(),
                iterations=1,
                stop_reason="stop",
            )
        )
        return "planned"

    return respond


async def test_a_successful_plan_write_updates_the_strip_live() -> None:
    """The tool's call is the event, and a successful one is the new plan."""
    app = make_app(plan_turn(PLAN_ITEMS))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "plan it")
        text = app.query_one(PlanView).plain_text()

    assert "plan 1/2" in text
    assert "read the config" in text
    assert "run the tests" in text


async def test_a_long_plan_is_reachable_by_scrolling() -> None:
    """The strip's cap is a window, not a clip.

    A plan may hold 24 items (`plan.MAX_ITEMS`) and the stylesheet caps the
    strip at eight rows, so a longer plan is readable only if the strip
    scrolls.  A `Static` capped in height measures the cap and keeps the rows
    below it out of its virtual size — `QuestionStrip`'s own docstring states
    the rule — so the active step (the one the person is watching for) can be
    unreachable no matter what key or wheel is used.
    """
    items = [
        {"text": f"step {index}", "status": "active" if index == 15 else "pending"}
        for index in range(20)
    ]
    app = make_app(plan_turn(items))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "plan it")
        view = app.query_one(PlanView)
        assert view.display
        assert view.max_scroll_y > 0, "the rows under the cap are not reachable"
        view.scroll_end(animate=False)
        assert await settled(pilot, lambda: view.scroll_y > 0)
        assert view.scroll_y == view.max_scroll_y
        assert "step 15" in "\n".join(visible_lines(app))


async def test_a_refused_plan_write_is_not_drawn() -> None:
    """A refused write is a plan the server never stored, so the strip keeps
    the plan it had — the tool panel shows the refusal, not the strip."""
    client = FakeAgentClient(
        plan_turn([{"text": "a plan nobody wrote", "status": "pending"}], ok=False)
    )
    client.plan = PLAN_ITEMS
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "plan it")
        text = app.query_one(PlanView).plain_text()

    assert "plan 1/2" in text, "the previous plan still stands"
    assert "a plan nobody wrote" not in text


async def test_a_cancelled_turn_leaves_no_parked_plan_write() -> None:
    """A write whose outcome never came is parked no longer than its turn.

    The parking is by call id, and only a matching finish pops it — a turn
    cancelled mid-write left the entry for the session's life, and a later
    turn's reused id popped it and drew a stale plan as a committed one.  The
    settle every ending passes through clears it; the old plan stands.
    """
    started = asyncio.Event()
    stale = [{"text": "a plan never committed", "status": "active"}]

    async def writes_then_hangs(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        on_event(
            ToolCallStarted(call_id="p1", name="plan_write", arguments={"items": stale})
        )
        started.set()
        await asyncio.sleep(30)
        return TurnReply("never")

    app = make_app(answering("unused"))
    app._client_factory().run_turn = writes_then_hangs  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "plan it")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await pilot.pause()
        view = app.query_one(PlanView)
        assert view._started, "the write is parked while its turn runs"

        await pilot.press("escape")
        await settle(pilot, app)
        assert "[interrupted]" in shown(app)
        assert not view._started, "the cancelled turn's write leaked"
        assert not view.display, "a write never committed draws no plan"

        # A later turn reuses the id and finishes it without a start of its
        # own: nothing is parked for it, so the stale items are not drawn.
        async def finishes_only(
            prompt, on_event, *, channel="tui", images=None, receipt=""
        ):
            on_event(
                ToolCallFinished(
                    call_id="p1",
                    name="plan_write",
                    ok=True,
                    result_preview="{}",
                    result_chars=2,
                    elapsed_ms=1,
                )
            )
            return TurnReply("done")

        app._client_factory().run_turn = finishes_only  # type: ignore[method-assign]
        await submit(pilot, "again")
        await settle(pilot, app)
        text = view.plain_text()

    assert "a plan never committed" not in text, (
        "a reused call id popped the cancelled turn's stale write"
    )
    assert not view.display


def rebuild_of(report: str):
    """A scripted client whose turn carries the rebuild's answer first."""

    def respond(prompt: str, on_event):
        on_event(MessageCutIn(text=report))
        on_event(TextDelta("ok"))
        on_event(
            TurnFinished(
                text="ok",
                usage=Usage(),
                last_usage=Usage(),
                iterations=1,
                stop_reason="stop",
            )
        )
        return "ok"

    return respond


async def test_the_rebuilds_answer_is_reported_under_the_prompt() -> None:
    """The harness pair's answer is the model's and the person's one line.

    It lands between the prompt and the answer because that is what it is
    about: the context the answer was written from, not a comment on how it
    went.  The counts and the estimate are the tool's own report.
    """
    report = "kept 12/20, recalled 3/40, estimated message tokens ~48,000 (4.8%)."
    app = window(FakeAgentClient(rebuild_of(report)))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        blocks = [widget.classes for widget in app.query_one(ChatView).children]
        text = shown(app)

    assert report in text
    assert "user-message" in blocks[0]
    assert "system-message" in blocks[1], "the note is the harness's line"
    assert "assistant-message" in blocks[-1]


async def test_a_failed_decision_is_reported_in_the_rebuilds_answer() -> None:
    """No decision is a tool error the model reads, not a zero it must explain."""
    report = "the decision model did not answer (timeout)"
    app = window(FakeAgentClient(rebuild_of(report)))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        text = shown(app)

    assert "the decision model did not answer (timeout)" in text


async def test_the_restored_history_says_how_much_came_back() -> None:
    app = window(answering_with(*CONVERSATION))
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "[restored 2 turns]" in shown(app)


async def test_a_restored_conversation_shows_how_full_the_window_is() -> None:
    """The bar was the one part of the window that did not know it had a history.

    Measured on a restart: the transcript said `[restored 14 turns]` and the bar
    directly under it said `0 (0.0%)`, because `_context_tokens` is set from a
    live turn's `last_usage` and a window that has only restored has run no turn.
    `context_of` reads it from the last restored turn instead — the same
    quantity, since a turn records how large the conversation had become by the
    end of it, which is what a percentage of the window is a percentage of.

    The newest turn carries the larger number on purpose: a bar filled from the
    first restored turn, or from a sum over all of them, would read differently.
    """
    app = window(
        answering_with(
            stored(Message(role="user", content="a"), turn_id=1, context=1_000),
            stored(Message(role="user", content="b"), turn_id=2, context=65_514),
        ),
        model="m",
        context_window=100_000,
    )
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "65,514 (65.5%)" in status(app)


async def test_a_restored_message_is_stamped_when_it_was_sent() -> None:
    """Not when the window opened.

    A conversation from March that says every line arrived this second is worse
    than one with no timestamps at all — it is the transcript making a claim
    about the record that the record contradicts.
    """
    client = answering_with(
        stored(Message(role="user", content="hello"), asked="2020-03-04T09:05:00+08:00")
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "[2020-03-04 09:05] You> hello" in shown(app)


async def test_a_stored_moment_that_will_not_parse_is_no_moment_at_all() -> None:
    """A damaged timestamp is not the moment the window opened.

    `_timestamp` accepts the ISO string a turn records so a rebuilt line can
    carry when it was sent; a value that would not parse fell through to "now",
    so yesterday's turns wore the moment the window opened — the transcript
    making a claim about the record that the record contradicts (SDD
    SDD §5.5).  The line is drawn with no stamp rather than a false one — and the
    live path still stamps, because an *absent* moment is this one.
    """
    client = answering_with(
        stored(Message(role="user", content="hello"), asked="yesterday")
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

        restored_line = next(ln for ln in text.splitlines() if "You> hello" in ln)
        assert restored_line.startswith("You> hello"), (
            "a damaged moment was drawn as a moment"
        )
        assert "[] You> hello" not in text, "a bracket with nothing in it is a lie too"

        await submit(pilot, "hi")
        live_line = next(ln for ln in shown(app).splitlines() if "You> hi" in ln)
        assert re.match(r"\[\d\d:\d\d\] You> hi$", live_line), (
            "the live path lost its moment, which is the one it may show"
        )


async def test_a_restored_message_from_another_channel_wears_it() -> None:
    """A WeChat turn is not the person's own line, and it does not print its ids.

    The marker is for the model — it is how a reply learns which peer and which
    thread — and it is *stored*, so a rebuild reads it back out of the row.  On
    the screen both halves of that belong to the channel: the bubble says
    `Wechat> ` and the marker comes off, because the two ids in it are of no use
    to somebody reading over the model's shoulder.  The split is deliberate: the
    channel picks the prefix, and the widget unwraps the text.
    """
    client = answering_with(
        stored(
            Message(
                role="user",
                content='[Wechat:{"peer_wechat_id": "peer-1"}] 你好',
            ),
            asked="2020-03-04T09:05:00+08:00",
            channel="wechat",
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "[2020-03-04 09:05] Wechat> 你好" in shown(app)
        assert "peer-1" not in shown(app), "the marker reached the screen"


async def test_a_restored_subagent_message_unwraps_its_own_envelope() -> None:
    """**The fifth marker, which the config owns and no plugin exports.**

    The local network is a second envelope rather than a second name for the
    remote one — `[Subagent:` against `[PeerAgent:` — and the window already
    knows the channel, because `channel_prefix` gives it `Subagent(jill)> `. The
    strip list held the four prefixes the plugins export and missed this one, so
    a subagent's handed-over answer was drawn with its raw envelope in front of
    it: the exact failure that list exists to prevent.
    """
    client = answering_with(
        stored(
            Message(
                role="user",
                content='[Subagent:{"from": "jill", "type": "message"}] 查一下',
            ),
            asked="2020-03-04T09:05:00+08:00",
            channel="subagent:jill",
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "[2020-03-04 09:05] Subagent(jill)> 查一下" in shown(app)
        assert "[Subagent:" not in shown(app), "the marker reached the screen"


async def test_a_restored_image_reference_is_not_drawn() -> None:
    """The `[Image:…]` address is the model's, like `[TURN:…]`.

    A kept picture leaves a cabinet address in the row.  The transcript shows
    what was *said*; the JSON is what the model reads to attach the picture
    again, and a person looking over its shoulder has no use for it.
    """
    client = answering_with(
        stored(
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "看看这张图"},
                    {
                        "type": "text",
                        "text": '[Image:{"key": "pictures/ab12.png", "mime": "image/png"}]',
                    },
                ],
            ),
            asked="2020-03-04T09:05:00+08:00",
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "看看这张图" in shown(app)
        assert "[Image:" not in shown(app), "the marker reached the screen"
        assert "pictures/ab12.png" not in shown(app)


async def test_the_persons_own_words_are_never_unwrapped() -> None:
    """Typing a marker-shaped message is not a way to lose the front of it.

    Unwrapping is for a turn that arrived over *another* channel.  This window's
    own turns are the person's words — a question about the marker, a paste, a
    line of a log — and they are shown as typed, which is the one place the guard
    can be checked from: through the window, on its own channel.
    """
    typed = '[Wechat:{"peer_wechat_id": "peer-1"}] hello'
    client = answering_with(stored(Message(role="user", content=typed)))
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        # Restored, on this window's channel: shown verbatim.
        await restored(pilot, app)
        assert typed in shown(app)
        # And typed live, which is the same claim through the other path.
        await submit(pilot, typed)
        assert f"You> {typed}" in shown(app)


async def test_a_row_with_no_channel_keeps_the_persons_words_whole() -> None:
    """An absent channel is this window's own, and the strip must agree.

    The bubble is decided by `channel_prefix`, which reads `""` as `You> ` —
    the only rows without a channel are rows this window wrote before there was
    a column for one (`DEFAULT ''`), and it is also what a caller that names no
    channel sends.  The marker-strip guard had its own test for the same
    question (`channel != "tui"`), so an absent channel *was* unwrapped: a
    person's own message that happened to start with a marker lost its front on
    the way back — the one outcome the guard beside this one exists to prevent.
    """
    typed = '[Wechat:{"peer_wechat_id": "peer-1"}] hello'
    client = answering_with(stored(Message(role="user", content=typed), channel=""))
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert f"You> {typed}" in shown(app)
        assert "peer-1" in shown(app), "their own words, marker and all"


async def test_a_restored_message_says_which_turn_it_opened() -> None:
    """The id the model addresses turns by, shown to the person watching.

    It is the *same* footnote the model reads inside `[TURN:{…}]` — one function,
    two readers — and showing it is what makes a keep-list legible from the
    outside: a model that says it is keeping turn 12 is naming a number its
    reader can point at, and a channel besides.  What a screen shows is the
    payload; `[TURN:` is the machine's marker and stays behind.
    """
    client = answering_with(
        stored(
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
            turn_id=12,
            asked="2026-08-10T14:03:00+08:00",
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

    assert '{"turn_id": 12, "channel": "tui", "begin": "2026-08-10 14:03"}' in text
    assert "[TURN:" not in text, "the envelope is the model's, not the reader's"


async def test_every_restored_turn_says_which_one_it_was() -> None:
    """One footnote per turn, on the message that opened it."""
    client = answering_with(*CONVERSATION)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

    assert text.count('"turn_id": 1') == 1
    assert text.count('"turn_id": 2') == 1


async def test_a_live_message_carries_no_turn_footnote() -> None:
    """A turn has no id until it is stored, and the bubble is drawn before that.

    The footnote is metadata about a *stored* turn, so it appears in a rebuilt
    transcript and never beside something being typed.
    """
    app = make_app(answering("hi"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hello")
        text = shown(app)

    assert "You> hello" in text
    assert "turn_id" not in text


async def test_a_restored_tool_panel_opens_and_shows_what_it_returned() -> None:
    client = answering_with(*CONVERSATION)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        panel = app.query_one(ToolCallWidget)
        collapsed = panel.collapsed
        panel.action_toggle_detail()
        await pilot.pause()
        expanded = panel.plain_text()

    assert collapsed is True, "a panel is born collapsed, restored or not"
    assert "Result" in expanded
    assert "42" in expanded
    assert "e = 6*7" in expanded


async def test_a_restored_cut_in_is_a_note_not_a_tool_panel() -> None:
    """A message that jumped the queue is a harness note, live and rebuilt.

    The pair is in the turn log because that is how a mid-turn message enters
    the conversation, but what it carries is something somebody said; the
    unified line is the note, and the harness call itself is not a tool panel.
    """
    client = answering_with(
        stored(
            Message(role="user", content="start"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="_harness_check_new_input_1",
                        name="_check_new_input",
                        arguments={},
                    )
                ],
            ),
            Message(
                role="tool",
                content="and this",
                tool_call_id="_harness_check_new_input_1",
                channel="wechat",
            ),
            Message(role="assistant", content="both answered"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)
        panels = [panel.tool_name for panel in app.query(ToolCallWidget)]

    assert "[and this]" in text
    assert "_check_new_input" not in text, "the harness call is not a tool panel"
    assert panels == []
    assert text.index("You> start") < text.index("[and this]")
    assert text.index("[and this]") < text.index("both answered")


async def test_a_restored_cut_in_strips_the_channel_marker() -> None:
    """The rebuilt line is the live one, marker taken back off.

    The stored tool message is what the model read — the marker included — and
    the rebuild draws it through the same note the live turn used.  A rebuild
    that passed the envelope through would make the same message read two ways
    depending on whether the window was open when it arrived.
    """
    client = answering_with(
        stored(
            Message(role="user", content="start"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCall(
                        id="_harness_check_new_input_1",
                        name="_check_new_input",
                        arguments={},
                    )
                ],
            ),
            Message(
                role="tool",
                content='[Wechat:{"peer_wechat_id": "peer-1"}] hello',
                tool_call_id="_harness_check_new_input_1",
                channel="wechat",
            ),
            Message(role="assistant", content="both answered"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

    assert "[hello]" in text
    assert "peer_wechat_id" not in text


async def test_a_restored_result_reads_like_a_live_one() -> None:
    """A preview and a true count, not the whole thing.

    The wire caps what a panel displays, so 100 KB of tool output is not
    duplicated into every widget and log line.  A rebuild that passed the stored
    text through unshaped would make the restored panel the one place a tool's
    entire output is rendered — and the one place a call looks different from
    the same call seen live.
    """
    long = "x" * (PREVIEW_CHARS + 100)
    client = answering_with(
        stored(
            Message(role="user", content="read it"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "big"})],
            ),
            Message(role="tool", content=long, tool_call_id="c1"),
            Message(role="assistant", content="read"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        panel = app.query_one(ToolCallWidget)
        panel.action_toggle_detail()
        await pilot.pause()
        expanded = panel.plain_text()

    assert long not in expanded, "the whole result was rendered"
    assert f"{len(long):,} characters in all" in expanded


async def test_a_restored_step_that_only_called_a_tool_gets_no_empty_block() -> None:
    """The live transcript could not have shown one, so a rebuild must not.

    An assistant message with tool calls and no text exists in the record for
    the model's benefit.  Opening a block for it would put a stray `…` — or,
    worse, a bare signature — between the question and the work.
    """
    client = answering_with(*CONVERSATION)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        rows = shown(app).splitlines()
        # One block per turn: the callee's "it is 42", and "84".  Not three.
        assert len(list(app.query(AssistantMessage))) == 2

    assert [row for row in rows if row.strip() in ("jack>", "…")] == []


async def test_a_restored_step_shows_the_reasoning_it_had() -> None:
    """The reasoning is part of what happened, and the record is where it lives.

    It is not on the API wire — a model is never sent its own earlier reasoning
    — so a store written as `to_wire` output loses it, and the transcript comes
    back with a hole exactly where the reader was looking.  It rides the
    message, which is what the turn log stores.
    """
    client = answering_with(
        stored(
            Message(role="user", content="6*7?"),
            Message(
                role="assistant",
                content="42",
                thinking="six sevens are forty-two",
            ),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        block = app.query_one(AssistantMessage)
        text = shown(app)

    assert block.thinking == "six sevens are forty-two"
    assert "Thinking" in text
    assert "six sevens are forty-two" in text
    # The final answer's reasoning stays open, as it does live.
    assert block.thinking_expanded is True


async def test_a_restored_step_that_ended_in_a_tool_call_folds_its_reasoning() -> None:
    """And the rule is not restated here: the tool call is what folds it.

    An iteration on the way somewhere is machinery and reads better as one line; the
    answer keeps its own reasoning open.  Restore drives the transcript with the
    live calls, so `add_tool_start` does that by itself — a rebuild that set the
    fold explicitly would be a second place that knows the rule.
    """
    client = answering_with(
        stored(
            Message(role="user", content="6*7?"),
            Message(
                role="assistant",
                content="",
                thinking="first, what is six times seven",
                tool_calls=[ToolCall(id="c1", name="calc", arguments={"e": "6*7"})],
            ),
            Message(role="tool", content="42", tool_call_id="c1"),
            Message(role="assistant", content="it is 42", thinking="now say it"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        blocks = list(app.query(AssistantMessage))

    assert len(blocks) == 2
    assert blocks[0].thinking_expanded is False, "the pre-tool iteration should fold"
    assert blocks[1].thinking_expanded is True, "the answer should not"


async def test_a_tool_result_without_a_panel_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """**A miss is said, not dropped.**  A live pair always has its start (the
    tap replays from the beginning); a replayed transcript with a duplicate
    call id is the reachable miss.  The result still belongs to the
    conversation, so the line is what makes the absent panel findable.
    """
    view = ChatView()
    with caplog.at_level(logging.WARNING, logger="slife2.tui.widgets"):
        view.add_tool_end("missing", True, "the result", 10, 0)

    assert "call_id=missing" in caplog.text


async def test_a_restored_model_called_harness_tool_is_a_panel() -> None:
    """A model's own call to a harness tool keeps its id and is an ordinary panel.

    `func_tool_unload` is in the model's list, so the model may call it; that
    call is the model's tool use, and only a pair the harness wrote (`_harness_…`)
    is a note.
    """
    client = answering_with(
        stored(
            Message(role="user", content="trim please"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name=FUNC_TOOL_UNLOAD, arguments={}),
                    ToolCall(id="c2", name="calc", arguments={"e": "1"}),
                ],
            ),
            Message(role="tool", content="dropped 3", tool_call_id="c1"),
            Message(role="tool", content="1", tool_call_id="c2"),
            Message(role="assistant", content="done"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        names = [panel.tool_name for panel in app.query(ToolCallWidget)]
        text = shown(app)

    assert names == [FUNC_TOOL_UNLOAD, "calc"]
    assert "[dropped 3]" not in text, "the model's own call is not a note"


async def test_a_restored_model_called_check_new_input_is_a_panel() -> None:
    """A stored model-called `_check_new_input` pair is a panel, not a note.

    The harness-written pair is the delivery note (`test_a_restored_cut_in_is_a_note_not_a_tool_panel`);
    a model's own poll keeps its own id and is the ordinary panel.
    """
    client = answering_with(
        stored(
            Message(role="user", content="start"),
            Message(
                role="assistant",
                content=None,
                tool_calls=[ToolCall(id="c1", name=CHECK_NEW_INPUT, arguments={})],
            ),
            Message(
                role="tool",
                content="and this",
                tool_call_id="c1",
                channel="wechat",
            ),
            Message(role="assistant", content="both answered"),
        )
    )
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        panels = [panel.tool_name for panel in app.query(ToolCallWidget)]
        text = shown(app)

    assert panels == [CHECK_NEW_INPUT]
    assert "[and this]" not in text, "the model's own call is not a note"


async def test_a_live_harness_tool_call_is_a_note_not_a_panel() -> None:
    """The live half of the same rule: a harness pair is not a tool panel.

    `_check_new_input` reaches the screen as the `MessageCutIn` line, and
    `func_tool_unload` as its answer's note.  Drawing a tool panel for either
    is how a cut-in came to appear twice — once as the message it was, and once
    as the machinery's call that carried it.
    """

    def respond(prompt: str, on_event):
        on_event(
            ToolCallStarted(
                call_id="_harness_check_new_input_1",
                name="_check_new_input",
                arguments={},
            )
        )
        on_event(
            ToolCallFinished(
                call_id="_harness_check_new_input_1",
                name="_check_new_input",
                ok=True,
                result_preview="a note",
                result_chars=6,
                elapsed_ms=1,
            )
        )
        on_event(MessageCutIn(text="a note", channel="wechat"))
        on_event(
            ToolCallStarted(
                call_id="_harness_func_tool_unload_2",
                name=FUNC_TOOL_UNLOAD,
                arguments={},
            )
        )
        unloaded = json.dumps(
            {
                "unloaded": ["subagent_group_member_list"],
                "refused": [],
                "no_load_state": [],
                "unknown": [],
                "not_loaded": [],
            }
        )
        on_event(
            ToolCallFinished(
                call_id="_harness_func_tool_unload_2",
                name=FUNC_TOOL_UNLOAD,
                ok=True,
                result_preview=unloaded,
                result_chars=len(unloaded),
                elapsed_ms=1,
            )
        )
        on_event(TextDelta("done"))
        on_event(
            TurnFinished(
                text="done",
                usage=Usage(completion_tokens=1),
                last_usage=Usage(completion_tokens=1),
                iterations=1,
                stop_reason="stop",
            )
        )
        return "done"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "go")
        names = [panel.tool_name for panel in app.query(ToolCallWidget)]
        text = shown(app)

    assert names == [], "the harness's calls are not tool panels"
    assert "[a note]" in text, "the cut-in is the harness note's line"
    assert "unloaded: subagent_group_member_list" in text, (
        "the trim's five lists become the names that left"
    )
    assert "_check_new_input" not in text
    assert FUNC_TOOL_UNLOAD not in text


async def test_a_restored_history_ends_at_its_tail() -> None:
    """The reader is put where a live session would have left them."""
    many = [
        stored(
            Message(role="user", content=f"question {n}"),
            Message(role="assistant", content="a long answer\n" * 20),
            turn_id=n,
        )
        for n in range(1, 6)
    ]
    client = answering_with(*many)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        transcript = app.query_one(ChatView)
        assert await settled(
            pilot, lambda: transcript.scroll_y == transcript.max_scroll_y
        )
        assert transcript.max_scroll_y > 0


async def test_a_history_that_cannot_be_read_does_not_close_the_window() -> None:
    """Losing the sight of the conversation is not losing the conversation."""
    client = FakeAgentClient(answering("ok"))

    async def refuse() -> list[dict]:
        raise ConnectionError("the transcript call died")

    client.transcript = refuse  # type: ignore[method-assign]
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.pause()
        running = app.is_running
        bar = status(app)

    assert running is True
    assert "disconnected" in bar


async def test_a_stored_row_that_is_not_a_mapping_does_not_kill_the_drain() -> None:
    """`restore` drops a row it cannot draw; the bar must drop it too.

    `transcript` validates that `turns` is a list, never its elements, and
    `context_of` read the *last* one directly — so a None (or a number) in that
    position raised out of `_restore`, which `_drain` awaits before popping the
    queue: the worker died and the message the person was waiting on was never
    run.
    """
    from slife2.tui.app import context_of

    good = stored(
        Message(role="user", content="a question"),
        Message(role="assistant", content="an answer"),
        context=42,
    )
    client = answering_with(good, None)  # type: ignore[arg-type]
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        assert "[restored 1 turn]" in shown(app)
        assert "a stored turn could not be drawn" in shown(app)
        assert app._context_tokens == 42, "the readable row still sizes the bar"

    assert context_of([None]) == 0
    assert context_of([good, 7, None]) == 42  # type: ignore[list-item]


async def test_one_unreadable_stored_row_does_not_kill_the_drain() -> None:
    """A row the screen cannot parse costs that row, not the turn behind it.

    `_restore` is awaited at the top of `_drain`, before the queue is popped
    from — so an exception out of the rebuild does not merely lose the history.
    It escapes the loop, the worker dies, `_draining` goes False, and the
    message the person is waiting on is never run and never shown: the window
    sits there saying "working" with `1 queued` in the bar.  A record a failed
    write left half-finished can carry a shape a field-by-field read does not
    expect — a `turn_id` that is not a number is one, and a tool call that is
    not a mapping is another — and neither is this module's to trust.
    """
    bad = stored(
        Message(role="user", content="a question nobody can read"),
        Message(role="assistant", content="an answer"),
    )
    bad["turn_id"] = "not-a-number"
    client = answering_with(bad)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        # The count is what was *drawn* — the row was dropped, so it is 0 — and
        # the drop is named on the terminal, not only in the log.
        assert "[restored 0 turns]" in shown(app)
        assert "a stored turn could not be drawn" in shown(app)
        await submit(pilot, "hi")
        await settle(pilot, app)
        text = shown(app)

    assert "You> hi" in text, "the queued message never ran"
    assert "not-a-number" not in text


async def test_a_turn_whose_body_is_unreadable_is_drawn_as_damage() -> None:
    """**Damage is not an empty turn on the screen either.**

    The store reports a row whose body it could not read (`unreadable`), and the
    window draws the error rather than an empty exchange; the count is what was
    actually drawn, so the damaged row is not counted as restored.  The live
    context refuses the row separately (`TurnRuntime.restore`).
    """
    damaged = stored(
        Message(role="user", content="the question nobody can read"),
        Message(role="assistant", content="an answer"),
    )
    damaged["unreadable"] = True
    intact = stored(
        Message(role="user", content="a question"),
        Message(role="assistant", content="an answer"),
    )
    client = answering_with(damaged, intact)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        text = shown(app)

    assert "a stored turn could not be drawn" in text
    assert "the question nobody can read" not in text
    assert "[restored 1 turn]" in text, "the damaged row is not counted"


async def test_the_history_is_read_once() -> None:
    """Not once per turn: a second read would draw a second copy of it."""
    client = answering_with(*CONVERSATION)
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "hi")
        await settle(pilot, app)
        text = shown(app)

    assert client.reads == 1
    assert text.count("You> what is 6*7?") == 1


async def test_a_turn_that_begins_during_the_rebuild_waits_for_it() -> None:
    """The history cannot land under a turn that started while it was read.

    `_drain` asks `_ensure_connected` before it mounts anything, and that call
    used to stop at "connected" — but the connect sets the connected flag
    *before* it reads the history, so a prompt typed in that window mounted its
    line and its answer first and the whole restored conversation arrived
    underneath them.  The read is held open here the way a large one really
    takes a moment, and the prompt is typed into it: the transcript may not show
    a single line of the new turn until the history is up.
    """
    client = answering_with(*CONVERSATION, text="new answer")
    reading = asyncio.Event()
    release = asyncio.Event()
    original = client.transcript

    async def held_open() -> list[dict]:
        reading.set()
        await release.wait()
        return await original()

    client.transcript = held_open  # type: ignore[method-assign]
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await asyncio.wait_for(
            reading.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await submit(pilot, "hi")
        # The drain is parked on the read that is still in flight, so nothing of
        # the new turn may be on screen yet.
        assert "You> hi" not in shown(app)

        release.set()
        await settle(pilot, app)
        text = shown(app)

    assert text.index("You> what is 6*7?") < text.index("You> hi"), (
        "the restored history landed under a turn that started during the read"
    )
    assert text.index("[restored 2 turns]") < text.index("You> hi")
    assert "jack> new answer" in text


async def test_a_prompt_typed_before_the_servers_were_up_still_restores() -> None:
    """The cold-start case, and the reason the read sits on `_connect`.

    A window opened first and the daemons started after is ordinary.  The lazy
    reconnect inside the first turn is the first moment there is anything to
    ask, and it is also the last moment it may happen — the turn opens its
    block next.
    """
    client = answering_with(*CONVERSATION, text="new answer")
    attempts = {"n": 0}
    connect = client.connect

    async def flaky() -> None:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("nothing is listening yet")
        await connect()

    client.connect = flaky  # type: ignore[method-assign]
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await settle(pilot, app)
        text = shown(app)

    assert attempts["n"] > 1, "the prompt never retried the connection"
    assert "You> what is 6*7?" in text
    assert "jack> new answer" in text


# --- the palette -------------------------------------------------------------


async def test_the_stylesheet_reads_the_palette() -> None:
    """Colours live in one place: the app publishes them, the CSS reads them."""
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE):
        variables = app.get_css_variables()

    assert variables["slife-bg"] == PALETTE["bg"]
    assert variables["slife-amber"] == PALETTE["amber"]
    # And the app did not lose Textual's own variables doing it.
    assert "$primary" in str(variables) or "primary" in variables


async def test_the_screen_is_painted_with_the_palette() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        # Textual normalises a hex colour to a Color; compare the channels.
        assert app.screen.styles.background.hex.lower() == PALETTE["bg"]


# --- connection states -------------------------------------------------------


async def test_a_dead_server_does_not_kill_the_app() -> None:
    """Recoverable, not fatal: the status bar says why and the app stays up."""
    app = make_app(
        answering("ok"), connect_error=ConnectionError("http://test/mcp: refused")
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert "disconnected" in status(app)
        assert PALETTE["red"] in status(app), "a failed connection is the error colour"
        await submit(pilot, "hi")
        assert "not connected" in shown(app)


class DroppingTurn(FakeAgentClient):
    """A client whose turn dies at the transport once the drain is waiting on it."""

    def __init__(self) -> None:
        super().__init__(answering("never"))
        self.drop = asyncio.Event()

    async def run_turn(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        await self.drop.wait()
        self.connected = False
        raise ConnectionError("the agent server went away")


async def test_a_turn_that_loses_the_transport_disconnects_the_bar() -> None:
    """**The transcript says the turn failed; the bar says the link did.**

    A turn that dies at the transport closes the client, and nothing wrote the
    window's own flag but a connect or a failed history read — so the bar went
    on looking healthy until the next prompt reconnected, which is the one thing
    it exists to prevent.  The client's `connected` is the authority: a server
    that answered with a failure keeps the link, and a dropped one does not.
    """
    client = DroppingTurn()
    app = window(client)
    async with app.run_test(size=SIZE) as pilot:
        await restored(pilot, app)
        await submit(pilot, "hi")
        # The drain is now parked on the turn; the drop lands under it.
        assert await settled(pilot, lambda: app._turn is not None)
        client.drop.set()
        assert await settled(pilot, lambda: "disconnected" in status(app))
        assert "the agent server went away" in shown(app), "the turn said why"
        text = status(app)

    assert PALETTE["red"] in text, "a dropped link is the error colour"


class PendingConnect(FakeAgentClient):
    """A client whose first connection stays pending until the test opens the gate."""

    def __init__(self, respond) -> None:
        super().__init__(respond)
        self.release = asyncio.Event()

    async def connect(self) -> None:
        await self.release.wait()
        await super().connect()


async def test_a_pending_connection_is_not_painted_as_an_error() -> None:
    """The first frame is a start, not a failure.

    `connected` is false while the window is opening, exactly as it is after
    the server refuses, and the bar used to paint both red — a normal start
    flashed `connecting` in the error colour, which reads as a failure and
    leaves nothing behind in a log to confirm it.  Red stays for the attempt
    that came back with nothing.
    """
    client = PendingConnect(answering("ok"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        text = status(app)
        assert "connecting" in text
        assert PALETTE["red"] not in text, text
        assert PALETTE["dim"] in text, text

        client.release.set()
        assert await settled(pilot, lambda: "connecting" not in status(app))
        assert PALETTE["red"] not in status(app)


async def test_a_dropped_connection_is_retried_by_the_next_prompt() -> None:
    """One lost stream must not cost the session.

    A turn that fails at the transport drops the connection inside the client,
    so the window has to ask the client rather than trust a flag of its own:
    with a latch it stays "connected" to a server nothing is talking to and
    every later turn fails the same way.
    """
    calls = {"n": 0}

    def respond(prompt: str, on_event):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("the stream dropped")
        on_event(TextDelta("second"))
        return "second"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "one")
        assert "the stream dropped" in shown(app)

        await submit(pilot, "two")
        assert "second" in shown(app), "the window never reconnected"


async def test_ctrl_s_survives_a_server_that_has_died() -> None:
    """A key binding that raises takes the whole app down with it.

    Textual's message pump turns an exception out of an action into a fatal
    error, so Ctrl+S against a server that is not answering would close the
    window — the one outcome a window built to survive a dead server must not
    have.  It is also the key somebody presses *because* something is broken,
    which is the worst moment to lose the window they are working in.
    """
    client = FakeAgentClient(answering("ok"))

    async def dead(ref: str) -> str:
        raise ConnectionError("the server died")

    client.switch_model = dead  # type: ignore[method-assign]
    client.models_answer = [
        {
            "ref": "deepseek/deepseek-flash",
            "provider": "deepseek",
            "model": "deepseek-flash",
            "name": "DeepSeek Flash",
            "marks": ["default"],
            "context_window": 0,
            "max_tokens": 0,
        }
    ]
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model_label="deepseek/deepseek-flash",
        agent="jack",
        model="deepseek/deepseek-flash",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)
        await pilot.press("enter")
        await pilot.pause()

        assert app.is_running, "the window closed on a failed switch"
        assert "was not switched" in shown(app), "and it says so"
        assert isinstance(app.focused, HistoryInput), "and the prompt is back"


async def test_a_failing_turn_is_reported() -> None:
    def respond(prompt: str, on_event):
        raise RuntimeError("the model exploded")

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert "the model exploded" in shown(app)
        assert GLYPHS["failed"] in shown(app)


# --- status and cancellation -------------------------------------------------


async def test_status_bar_shows_the_agent_the_model_and_the_context() -> None:
    app = make_app(answering("hello", tokens=42))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        bar = status(app)

    assert "jack" in bar
    assert "deepseek/deepseek-flash" in bar
    # No window configured for this model, so a count and no percentage.
    assert "42" in bar
    assert "%" not in bar


async def test_the_status_bar_shows_loaded_and_total_from_the_start() -> None:
    """Both numbers are the hub's, and they are there before the first turn.

    The start-up ask that makes the catalogue is what knows them
    (`slife2._open_catalogue`), so a window opened the ordinary way has them
    immediately rather than waiting for a model call to report one.  The loaded
    half is the model's list; the total is everything the catalogue holds, so
    the two are not the same question.
    """
    client = FakeAgentClient(answering("hello"))
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        tool_counts=ToolCounts(loaded=24, total=253),
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert "tools 24/253" in status(app)


class FakeServersClient:
    """A :class:`~slife2.tui.client.ServersClient` that answers a scripted count.

    More than one answer scripts a cold start: the first read may find servers
    still connecting, and the next is the settled one.
    """

    def __init__(self, *answers: ServerCounts) -> None:
        self.answers = list(answers)
        self.reads = 0
        self.closed = False

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        self.closed = True

    async def counts(self) -> ServerCounts:
        self.reads += 1
        return self.answers[min(self.reads - 1, len(self.answers) - 1)]


async def test_the_status_bar_counts_the_servers_and_names_the_one_that_is_down() -> (
    None
):
    """The fraction beside the tools, and the one name that makes it actionable.

    The tools count says how much the catalogue holds; this says whether the
    servers behind it answered.  One failure is named because a name is the
    whole of what a person needs to go and look; several are counted because
    the bar is a row, not a table.  A switched-off entry is out of the
    denominator, and a window with nothing switched on says nothing at all.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE):
        bar = app.query_one(StatusBar)
        bar.update_status(
            connection="",
            connected=True,
            servers=ServerCounts(
                ready=16,
                total=19,
                failed=1,
                connecting=1,
                off=1,
                failed_names=("desk",),
            ),
        )
        rendered = str(bar.content)
        assert "servers 16/18" in rendered, rendered
        assert f"{GLYPHS['failed']}desk" in rendered, rendered

        bar.update_status(
            connection="",
            connected=True,
            servers=ServerCounts(
                ready=15,
                total=19,
                failed=2,
                connecting=1,
                off=1,
                failed_names=("a", "b"),
            ),
        )
        rendered = str(bar.content)
        assert f"{GLYPHS['failed']}2" in rendered, rendered

        bar.update_status(
            connection="",
            connected=True,
            servers=ServerCounts(ready=0, total=2, failed=0, connecting=0, off=2),
        )
        assert "servers" not in str(bar.content), "nothing to say when all are off"


async def test_the_window_reads_the_server_count_on_mount() -> None:
    """The count is there before the first turn, from the hub's own answer.

    The read is started with the connect rather than behind it — it needs the
    hub, not the agent — and the client it used is closed with the window.  No
    timer asks again: a turn's ending is the next ask, which is the freshness
    the bar promises.
    """
    servers = FakeServersClient(
        ServerCounts(ready=2, total=3, failed=0, connecting=0, off=1)
    )
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: FakeAgentClient(answering("ok")),
        agent="jack",
        servers_client_factory=lambda: servers,
    )
    async with app.run_test(size=SIZE) as pilot:
        assert await settled(pilot, lambda: "servers 2/2" in status(app)), status(app)

    assert servers.reads == 1
    assert servers.closed, "the window closes the read's client with itself"


async def test_the_server_count_settles_while_servers_are_still_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first count is a cold start's snapshot, not the final answer.

    Nineteen external servers take seconds to connect, so a bar that read once
    at mount froze on `2/23` until a turn ended.  While anything is still
    connecting the read repeats; the moment the last one answers it stops —
    this is a settle loop, not a heartbeat.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "status_poll", 0.01)
    servers = FakeServersClient(
        ServerCounts(ready=2, total=3, failed=0, connecting=1, off=0),
        ServerCounts(ready=3, total=3, failed=0, connecting=0, off=0),
    )
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: FakeAgentClient(answering("ok")),
        agent="jack",
        servers_client_factory=lambda: servers,
    )
    async with app.run_test(size=SIZE) as pilot:
        assert await settled(pilot, lambda: "servers 3/3" in status(app), tries=200), (
            status(app)
        )
        assert servers.reads >= 2
    assert servers.closed


async def test_a_catalogue_count_from_a_turn_moves_the_bar() -> None:
    """The bar follows the hub, and both halves arrive on the same ask.

    A loaded count of 24 against a catalogue of 253 is the whole point of
    showing both: what the model's list holds, and how much there is to find.
    """

    def respond(prompt: str, on_event):
        on_event(ToolsCounted(loaded=24, total=253))
        on_event(TextDelta("ok"))
        on_event(
            TurnFinished(
                text="ok",
                usage=Usage(),
                last_usage=Usage(),
                iterations=1,
                stop_reason="stop",
            )
        )
        return "ok"

    app = make_app(respond)
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert "tools 24/253" in status(app)
        # The count is the bar's fact, not a line in the transcript.
        assert "tools 24/253" not in shown(app)


async def test_a_usage_report_moves_the_bar_per_model_call() -> None:
    """**The context figure follows a turn's calls**, not only its ending.

    A turn that calls tools makes several model calls, so waiting for
    `TurnFinished` held the previous turn's number for the whole run — exactly
    when a long loop makes the figure worth watching.  This turn scripts the
    per-call report and no `TurnFinished` at all (a stream whose last line was
    dropped), so only the report can have moved the bar.
    """

    def respond(prompt: str, on_event):
        on_event(UsageReported(last_usage=Usage(completion_tokens=25_000)))
        on_event(TextDelta("working"))
        return "working"

    client = FakeAgentClient(respond)
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model="m",
        context_window=100_000,
    )
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await settle(pilot, app)
        assert "25,000 (25.0%)" in status(app)


async def test_the_status_bar_wraps_instead_of_clipping_at_a_narrow_width() -> None:
    """**The bar is a row of facts, not a row of the screen.**

    At 60 columns the agent, the model, the token count and the key hints do
    not fit on one line.  `height: 1` clipped the tail — the hints, as it
    happened — with nothing saying they were there.  The bar's height follows
    the wrapped content now, and the transcript (`1fr`) gives up the rows.
    """
    app = make_app(answering("hello", tokens=25_000))
    async with app.run_test(size=(60, 20)) as pilot:
        await submit(pilot, "hi")
        await pilot.pause()
        bar = app.query_one(StatusBar)
        height, lines = bar.size.height, visible_lines(app)

    # The size is read inside the session: closing it unmounts the widgets and
    # their layout goes with them.
    assert height > 1, "the facts did not fit on one row"
    rendered = " ".join(lines[-height:])
    assert "Ctrl+S" in rendered and "Ctrl+O" in rendered, rendered


async def test_the_context_is_shown_as_a_percentage_of_the_window() -> None:
    """When the config says how big the model's window is, show how full it is."""
    client = FakeAgentClient(answering("hello", tokens=25_000))
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model="deepseek/deepseek-flash",
        context_window=100_000,
    )
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert "25,000 (25.0%)" in status(app)


async def test_the_context_is_the_latest_turn_not_a_running_total() -> None:
    """A sum over every turn only ever grows, so it cannot be a context.

    What the percentage is a percentage *of* is the conversation as it stands,
    which is the last turn's count and not the total of all of them.
    """
    client = FakeAgentClient(answering("hello", tokens=30))
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model="m",
        context_window=100,
    )
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "one")
        await submit(pilot, "two")
        # 30 twice would be 60%, which is what accumulating would show.
        assert "(30.0%)" in status(app)


async def test_the_context_is_the_last_call_not_the_turn_s_bill() -> None:
    """What a turn *cost* and how big it *is* are two numbers, and only one of
    them belongs in the status bar.

    A turn that called a tool twice made three model calls: the bill is the sum
    of all three, while the conversation is the size of the last one.  Showing
    the bill reads as a context near three times fuller than it is — and it is
    the tempting mistake, because `usage` is the number that is right there.
    """
    client = FakeAgentClient(answering("hello", tokens=245, context=135))
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model="m",
        context_window=1000,
    )
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert "135 (13.5%)" in status(app)
        # ...while the line under the answer still reports what the turn cost.
        assert "245 tokens" in shown(app)


async def test_a_named_file_is_left_to_the_model(tmp_path) -> None:
    """The terminal sends the prompt as written and attaches nothing itself.

    **`@` is gone, and this is what replaced it**: a path in a sentence is text,
    and the model attaching it is the one call that `attach_image` is for.  A
    terminal that resolved paths itself would be a second implementation of one
    rule, and the place the two would disagree is which file a person meant.
    """
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"pretend png bytes")
    client = FakeAgentClient(answering("I see it"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, f"what is this? {shot.as_posix()}")
        assert shot.name in shown(app)

    assert client.prompts == [f"what is this? {shot.as_posix()}"]
    assert client.images == [[]], "nothing is read here — the model attaches it"


async def test_only_one_connection_is_opened_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`connect` has an await between its check and its use.

    A prompt typed while the mount-time connect worker is still handshaking
    overlaps in that gap — the ordinary case on a slow start — and both callers
    used to enter a client, leaving whichever finished last to be the only one
    that `close` could reach.
    """
    from slife2.tui import client as client_module

    opened = 0

    async def slow_open(*args, **kwargs):
        nonlocal opened
        opened += 1
        await asyncio.sleep(0.05)
        return _Opened()

    monkeypatch.setattr(client_module, "open_server", slow_open)
    client = MCPAgentClient("http://test/mcp", agent="jack")

    await asyncio.gather(client.connect(), client.connect(), client.connect())

    assert opened == 1, "three callers, three connections"
    await client.close()


class _Opened:
    """The smallest thing `MCPAgentClient` treats as a connection."""

    async def __aenter__(self) -> _Opened:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


async def test_the_status_bar_stops_saying_working_when_the_turn_ends() -> None:
    """The bar has to be told about the transition, not asked during it.

    The drain's `finally` refreshes the status, and that line runs while the
    worker is still `RUNNING` — it is the last statement of the worker's own
    body.  So it reports "working" for the turn that has just finished, and
    nothing afterwards corrects it: the bar says working until the next turn,
    and then until the one after that.
    """
    app = make_app(answering("hello"))
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        worker = app._worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()
        assert "working" not in status(app)


async def test_ctrl_c_cancels_a_running_turn() -> None:
    """A terminal where you cannot stop a runaway turn is not usable."""
    started = asyncio.Event()

    async def never_finishes(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        # `images` is keyword-only on the real client, so a stand-in that
        # omitted it would fail on every call rather than never finishing —
        # which is a different test.
        started.set()
        await asyncio.sleep(30)
        return "never"

    app = make_app(answering("unused"))
    app._client_factory().run_turn = never_finishes  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        assert app._turn is not None and not app._turn.done()

        await pilot.press("ctrl+c")
        await pilot.pause()

        assert "[interrupted]" in shown(app)
        assert app.is_running


async def test_ctrl_c_quits_when_no_turn_is_running() -> None:
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert app._turn is None
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert not app.is_running


async def test_ctrl_c_interrupts_a_turn_that_is_still_connecting() -> None:
    """The cold-start window: the drain is connecting and restoring, and the
    submission's call is already in flight.

    `_turn` is None until the drain mounts the first block, but the send started
    the moment the words arrived — so ctrl+c here interrupts work that is
    running rather than quitting over it.  The call is cancelled; when the
    connect lands, the drain draws the line and `[interrupted]`, and the app
    stays up.
    """
    gate = asyncio.Event()
    client = FakeAgentClient(answering("unused"))

    async def slow_connect() -> None:
        await gate.wait()
        client.connected = True

    client.connect = slow_connect  # type: ignore[method-assign]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert app._turn is None and app._order, "the drain is still connecting"

        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running, "ctrl+c quit over a turn that was still in flight"
        assert app._interrupting is True

        gate.set()
        await settle(pilot, app)
        assert "[interrupted]" in shown(app)
        assert app.is_running

    assert client.prompts == [], "the cancelled send never reached run_turn"


async def test_ctrl_c_does_not_quit_while_a_replys_tail_is_flushed() -> None:
    """The post-reply window: the answer arrived, and the drain is applying the
    turn's last events before it finalises the entry.

    `_turn` is done but `_order` still holds the submission — work is in flight,
    so ctrl+c is not the "nothing to stop" that quits.  The reply already
    arrived, so the interrupt changes nothing about the answer: it lands, and
    the app stays up.
    """
    app = make_app(answering("the answer"))
    gate = asyncio.Event()
    flush = app._flush_events

    async def held_flush() -> None:
        await gate.wait()
        await flush()

    app._flush_events = held_flush  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        assert await settled(
            pilot, lambda: app._turn is not None and app._turn.done()
        ), "the reply never came back"
        assert app._order, "the entry was finalised before the flush"

        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running, "ctrl+c quit while the reply was being finalised"

        gate.set()
        await settle(pilot, app)
        assert "the answer" in shown(app)
        assert "[interrupted]" not in shown(app)


async def test_a_cancelled_turn_accepts_nothing_more() -> None:
    """The tail of a cancelled turn is dropped, ticket and turn alike.

    A delta can be handled after the turn it belongs to is over — the module
    docstring says so about `finish_assistant`, and the cancel is the same seam
    from the other side: an event already in Textual's pump, or one the client's
    reader task posted as it unwound.  Leaving the ticket on the cancelled turn
    accepted them, and `[interrupted]` is drawn by `add_note`, which does not close
    a turn — so a late delta opened a fresh block under the cancel line and a late
    tool call mounted a panel there, a transcript reading as though the turn had
    gone on after the person stopped it.
    """
    started = asyncio.Event()

    async def streams_then_hangs(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        on_event(TextDelta("partial"))
        started.set()
        await asyncio.sleep(30)
        return TurnReply("never")

    app = make_app(answering("unused"))
    app._client_factory().run_turn = streams_then_hangs  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await pilot.pause()
        ticket = app._render_ticket
        assert ticket is not None

        await pilot.press("escape")
        await pilot.pause()
        assert "[interrupted]" in shown(app)
        assert app.query_one(ChatView)._turn_open is False

        # Both halves of the seam, on the ticket the turn really used.
        app.post_message(TurnEventMessage(ticket, TextDelta("LATE-FRAGMENT")))
        app.post_message(TurnEventMessage(ticket, ToolCallStarted("late", "sneak", {})))
        await pilot.pause()
        text = shown(app)
        names = [panel.tool_name for panel in app.query(ToolCallWidget)]

    assert "LATE-FRAGMENT" not in text, "a late delta reopened the cancelled turn"
    assert names == [], "a late tool call mounted a panel under the cancel"
    assert text.index("partial") < text.index("[interrupted]")


async def test_a_tool_panel_still_running_is_settled_by_the_cancel() -> None:
    """A call the turn was waiting on must not claim to be running afterwards.

    **The panel's only ending is a `ToolCallFinished` event**, and a cancelled
    turn stops receiving them — so the panel that opened for the call keeps
    saying "running" for the rest of the session, which is the ordinary "cancel
    a slow render" path rather than an edge case.  A status is a claim about
    right now, and this one stops being true the moment the turn is given up on.

    What it becomes is **not** an error: the tool did not fail, and the window
    never learned whether it finished on the server.  So the fourth state says
    the one thing that is known — the turn ended first — and the glyph and the
    wording are both apart from the two that carry a verdict.

    The second half is the same seam from the failure side: a turn that raises
    is as over as one that was cancelled, so its late `ToolCallStarted` must not
    mount a fresh panel either — it would mount *under* the error line, after
    the settling pass, and say "running" for ever.
    """
    started = asyncio.Event()

    async def calls_then_hangs(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        on_event(ToolCallStarted("c1", "slow_tool", {"path": "x"}))
        started.set()
        await asyncio.sleep(30)
        return TurnReply("never")

    app = make_app(answering("unused"))
    app._client_factory().run_turn = calls_then_hangs  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await pilot.pause()
        ticket = app._render_ticket
        assert ticket is not None
        panel = app.query_one(ToolCallWidget)
        assert "running" in panel.plain_text(), "the call is in flight to begin with"

        await pilot.press("escape")
        await pilot.pause()

        # Read from the panel that was already there, and not from a fresh query:
        # what is under test is that this one stopped claiming to run.
        assert "[interrupted]" in shown(app)
        settled = app.query_one(ToolCallWidget)
        assert settled is panel, "the panel was settled, not replaced"
        assert "running" not in settled.plain_text()
        assert "interrupted" in settled.plain_text()
        # The note is only drawn when the panel is expanded, like every other
        # detail: a collapsed row is one line and says its state in one word.
        settled.action_toggle_detail()
        assert "no result to show" in settled.plain_text()
        assert "error" not in settled.plain_text()

        # A call arriving after the cancel mounts nothing: the ticket is retired
        # by the cancel itself, so this is dropped rather than settled later.
        app.post_message(TurnEventMessage(ticket, ToolCallStarted("late", "sneak", {})))
        await pilot.pause()
        names = [widget.tool_name for widget in app.query(ToolCallWidget)]

    assert names == ["slow_tool"], "a late tool call mounted a panel after the cancel"


async def test_a_tool_panel_still_running_is_settled_by_the_failure() -> None:
    """A failed turn is as over as a cancelled one, and settles the same way.

    The failure branch used to leave the ticket live, so a `ToolCallStarted` the
    client posted as it unwound mounted a panel under the `[✗ …]` line — below the
    settling pass, and so never settled itself, saying "running" for the rest of
    the session.  This is that panel.

    **The failure is held open until the ticket has been read**, because the turn
    ending is what moves the ticket: posting the late call afterwards is what
    makes it late, and a test that read the ticket after the turn failed would be
    posting an event for *this* turn and proving the opposite.
    """
    started = asyncio.Event()
    fail = asyncio.Event()

    async def calls_then_fails(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        on_event(ToolCallStarted("c1", "slow_tool", {}))
        started.set()
        await fail.wait()
        raise RuntimeError("the provider said no")

    app = make_app(answering("unused"))
    app._client_factory().run_turn = calls_then_fails  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await pilot.pause()
        ticket = app._render_ticket
        assert ticket is not None

        fail.set()
        await pilot.pause()

        app.post_message(TurnEventMessage(ticket, ToolCallStarted("late", "sneak", {})))
        await pilot.pause()
        text = shown(app)
        names = [widget.tool_name for widget in app.query(ToolCallWidget)]

    assert "the provider said no" in text, "the turn failed"
    assert "interrupted" in text, "the panel the turn left open was settled"
    assert names == ["slow_tool"], "a late tool call mounted a panel after the failure"


async def test_escape_cancels_and_stops_there() -> None:
    """The cancel key, and the only thing it does.

    Slife's rule.  Escape is pressed by reflex — to back out of a half-typed
    thought, to dismiss what is not there — and a terminal where that reflex
    closes the window is one nobody dares press it in.  Ctrl+C is the way out;
    with no turn running this leaves the app up.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert app._turn is None
        await pilot.press("escape")
        await pilot.pause()
        assert app.is_running


# --- the approval row ---------------------------------------------------------


def asking(call_id: str = "call-1", name: str = "sensitive", request_id: str = "req-1"):
    """A scripted turn that puts one tool call to the person, then answers.

    The request arrives as a progress event and the answer cannot travel back on
    it, so the window draws a row and answers it on its own call.  What is under
    test here is the row, not the handshake — `tests/tui/test_approval.py` holds that
    half.
    """

    def respond(prompt: str, on_event):
        on_event(
            ToolApprovalRequested(call_id, name, {"path": "/tmp/notes.md"}, request_id)
        )
        return "done"

    return respond


async def test_a_keystroke_while_a_call_awaits_an_answer_does_not_refuse_it() -> None:
    """Typing your next thought is not an answer, and must not be read as one.

    `ApprovalPrompt` treated losing focus as a denial, and two things take focus
    on purpose: every printable key (`redirect_printable` lands it in the
    prompt) and `Ctrl+S`.  So an `a`, or a paste, silently refused the call the
    model was parked on — the person's next keystroke deciding a question they
    had not been asked to answer.  A blur now leaves the row up and pending; the
    keys `y`/`n`/`Esc` and a cancelled turn are the answers.

    The row is also the one thing the transcript's own `plain_text` used not to
    read — its class was drawn by nothing and selected by nothing — so the last
    assertion is that the question is part of what the screen reports.
    """
    client = FakeAgentClient(asking())
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "do it")
        await pilot.pause()
        assert app._approval is not None, "the row was drawn"
        assert "requests approval" in shown(app), "and the transcript reads it"

        await pilot.press("a")
        await pilot.pause()

        assert app._approval is not None, "a keystroke refused the call"
        assert app._approval.pending is True
        typed = app.query_one(HistoryInput).text

    assert client.answers == [], "an answer was sent for a call nobody decided"
    assert typed == "a", "the keystroke went to the draft, which is where it was aimed"


async def test_a_turn_that_fails_under_an_approval_settles_the_question() -> None:
    """A prompt whose turn died is a question nobody is waiting on.

    The server refuses an unanswered request after its own bound, but a
    transport that drops while the turn is parked reaches the window as a
    failed turn and never as a `TurnFinished`.  The row otherwise stays
    `pending`: `y`/`n` answer a dead turn and `Ctrl+O` refuses to open while it
    is up — the state both `TurnFinished` and the cancel path settle, and the
    third ending was missing it.
    """
    client = FakeAgentClient(answering("unused"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async def dies_parked(
        prompt: str, on_event, *, channel: str = "tui", images=None, receipt: str = ""
    ):
        on_event(
            ToolApprovalRequested("call-1", "sensitive", {"path": "/tmp/x"}, "req-1")
        )
        # The row has to be mounted before the failure, or `_turn_over` drops
        # the request and there is no pending question to settle.  The pump
        # runs while this task yields, so this is a matter of turns rather than
        # of wall time; the bound only keeps a broken app from hanging.
        for _ in range(500):
            if app._approval is not None:
                break
            await asyncio.sleep(0.01)
        raise ConnectionError("the stream went away while the turn was parked")

    client.run_turn = dies_parked  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "do it")
        assert await settled(pilot, lambda: app._approval is None)
        assert await settled(pilot, lambda: bool(client.answers))
        assert client.answers == [("req-1", False)]
        assert "requests approval" not in shown(app)


# --- the model switch ---------------------------------------------------------

#: Two models, so "switch" has somewhere to switch to, and with different
#: capabilities, so a bar that kept the old model's facts is visible.  The rows
#: are the `model_list` answer the agent server gives, not the config itself:
#: the picker is built from what the server says now.
MODEL_ROWS = [
    {
        "ref": "local/big",
        "provider": "local",
        "model": "big",
        "name": "Big",
        "marks": ["default", "reasoning"],
        "context_window": 100_000,
        "max_tokens": 0,
    },
    {
        "ref": "local/small",
        "provider": "local",
        "model": "small",
        # Unnamed: `model_list` answers the model's own id, and the picker must
        # not draw it as a name somebody wrote.
        "name": "small",
        "marks": ["image"],
        "context_window": 8_000,
        "max_tokens": 0,
    },
]


def model_app(respond, **kwargs) -> SlifeApp:
    """A window whose Ctrl+S has something to offer."""
    client = FakeAgentClient(respond)
    client.models_answer = MODEL_ROWS
    return SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
        **kwargs,
    )


async def test_ctrl_s_lists_the_models_and_opens_on_the_one_in_use() -> None:
    """The cursor starts on the model already answering, so Enter is a no-op.

    That is the difference between a list and a menu with a default: the row
    under the cursor is the one in front of you, and pressing Enter on it is
    how somebody who opened the picker to *look* gets out again without
    changing anything.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        listing = app.query_one(ModelPicker).plain_text()
        assert "local/big" in listing and "local/small" in listing
        assert "ctx 100,000" in listing, "what the model is, beside its name"
        assert "Big" in listing and "thinking" in listing

        # The cursor is on that row, so a bare Enter chooses the model already
        # in use — which is a switch the server has nothing to do about.
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert client.switches == ["local/big"]
        assert "local/big" in status(app)


async def test_ctrl_s_lists_the_models_the_server_answers_with_now() -> None:
    """**The list is read at the key**, so a model removed a moment ago is gone.

    A list captured when the window opened outlived the config it came from: the
    model could run `model_remove` in a turn, and the next Ctrl+S still offered
    the model it had deleted — a row that `model_switch` would then refuse.  The
    key asks the agent server, which reads the file, so the picker draws the
    config as it is now.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        # The config moved under the window, as `model_remove` makes it move.
        client.models_answer = MODEL_ROWS[:1]
        await pilot.press("ctrl+s")
        # One picker: the cancelled one was replaced by its line in the
        # transcript, and the new question took the strip.
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        latest = app.query(ModelPicker)[-1]
        assert "local/big" in latest.plain_text()
        assert "local/small" not in latest.plain_text(), "a deleted model was offered"


async def test_a_model_the_list_does_not_offer_is_said_so_and_enter_picks_nothing() -> (
    None
):
    """No row under the cursor is not row 0.

    A conversation running a model the config no longer lists is ordinary after
    an edit.  A cursor defaulting to row 0 turns the documented no-op `Enter`
    into a switch onto whichever model happens to be first — silently changing
    what the conversation runs on.  The row says which model is missing, and a
    bare `Enter` picks nothing.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/gone",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        listing = app.query_one(ModelPicker).plain_text()
        assert "local/gone" in listing, "the model in use is named"
        assert "not one of these" in listing

        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        assert client.switches == [], "a bare Enter switched a model"
        assert isinstance(app.focused, ModelPicker), "and nothing was chosen"

        # Escape still leaves, and the conversation keeps its model.
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        assert "local/gone" in status(app)


async def test_choosing_a_model_switches_it_and_the_bar_follows() -> None:
    """**The whole point of the key**: pick a model, and it is the one in use.

    What the bar says about a model is a fact about the *model* — its window,
    whether it reads pictures — so a bar that kept the old window's percentage
    and the old model's capability marks would be describing something that is
    not answering any more.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)
        await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()

        assert client.switches == ["local/small"]
        # **No "Selected" line**: the note below is the window's whole record
        # of the switch, and a second line saying the same thing is noise.
        assert "Selected" not in shown(app), "the choice wrote its own line"
        # And the window's note, drawn from the server's *facts* — which model it
        # is now, which it was, and how many conversations moved, which is the
        # half only the server knows.
        assert "`default:` is now `local/small`; it was `local/big`." in shown(app)
        bar = status(app)
        assert "local/small" in bar and GLYPHS["vision"] in bar
        assert "local/big" not in bar and GLYPHS["thinking"] not in bar
        assert isinstance(app.focused, HistoryInput)


async def test_escape_offers_nothing_and_changes_nothing() -> None:
    """A picker is a question, and a question can be left unanswered.

    Nothing is switched, the conversation keeps its model, and the prompt has
    the keys back — the picker is not a mode that has to be exited from.  `Esc`
    is silent: a question closed without a choice is not a fact the transcript
    records.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

        assert client.switches == []
        assert shown(app) == "", "a cancelled question left a line"
        assert not app.query_one(QuestionStrip).display, "the question is still up"
        assert "local/big" in status(app)
        assert isinstance(app.focused, HistoryInput)
        assert app.is_running


async def test_a_second_ctrl_s_does_not_stack_a_picker() -> None:
    """The re-entry guard, and the reason for it.

    A second picker would leave the first one's future unresolved, and the
    window would then be waiting on a decision nobody can make — every later
    Ctrl+S doing nothing, which reads as a broken key.
    """
    app = model_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)
        await pilot.press("ctrl+s")
        await pilot.pause()

        assert len(app.query(ModelPicker)) == 1

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app._switching, "and a later Ctrl+S opens one again"


async def test_the_other_key_is_ignored_while_a_question_is_open() -> None:
    """**One question at a time, and only the user ends it.**

    `Ctrl+O` while `Ctrl+S` is asking must not open a second picker: the
    second would take the focus, and the blur would cancel the first — two
    questions gone and no answer.  A stray letter is not an answer either;
    the choice or `Esc` is, and the other key works again after it.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    client.subagents_answer = [{"name": "scout"}]
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        await pilot.press("ctrl+o")
        await pilot.press("a")
        await pilot.pause()
        assert not app.query(ConversationPicker), "a second question opened"
        assert len(app.query(ModelPicker)) == 1, "the open question was dismissed"
        assert app._switching, "and its latch is still the one waiting"

        # `Esc` is the way out, and the other key works again.
        await pilot.press("escape")
        assert await settled(pilot, lambda: not app._switching)
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: len(app.query(ConversationPicker)) == 1)


async def test_a_question_waits_in_the_fixed_strip_not_the_transcript() -> None:
    """**A question is current state, not history, while it asks.**

    A picker mounted in the transcript scrolled away under a running turn: the
    keys kept reaching it while the list stopped being readable.  It now waits
    in the fixed strip, so what the loop draws lands above it and moves
    nothing.
    """
    client = FakeAgentClient(answering("ok"))
    client.subagents_answer = [{"name": "scout"}]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: len(app.query(ConversationPicker)) == 1)
        picker = app.query_one(ConversationPicker)
        assert app.query_one(QuestionStrip).query(ConversationPicker), "left the strip"
        assert not app.query_one(ChatView).query(ConversationPicker), (
            "the question is in the transcript"
        )

        # What the loop draws lands above the question; the question stays.
        for index in range(40):
            app.query_one(ChatView).add_note(f"line {index}")
        await pilot.pause()
        assert "Watch a subagent or agent task" in "\n".join(visible_lines(app))
        assert app.query_one(ConversationPicker) is picker


async def test_a_question_stacks_above_the_plan_and_the_plan_stays_put() -> None:
    """**The plan is not displaced by a question.**  The plan is the strip
    directly above the prompt; the later question stacks above it, and both
    stay visible.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        app.query_one(PlanView).set_plan(
            [{"text": "map the module", "status": "pending"}]
        )
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        lines = visible_lines(app)
        plan_top = next(i for i, line in enumerate(lines) if "map the module" in line)
        question_top = next(i for i, line in enumerate(lines) if "local/big" in line)
        assert question_top < plan_top, (
            "the later question did not stack above the plan"
        )
        assert "Switch model" in "\n".join(lines)


async def test_a_long_picker_scrolls_to_keep_the_cursor_in_view() -> None:
    """The strip is capped; the cursor is not.

    Every row stays reachable: the cap makes the list scroll, and the widget
    scrolls the row under the cursor into view — otherwise a choice below the
    cap is one the person cannot read.
    """
    client = FakeAgentClient(answering("ok"))
    client.models_answer = [
        {
            "ref": f"local/m{index}",
            "provider": "local",
            "model": f"m{index}",
            "name": f"m{index}",
            "marks": [],
            "context_window": 0,
            "max_tokens": 0,
        }
        for index in range(20)
    ]
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/m0",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        for _ in range(15):
            await pilot.press("down")
        await pilot.pause()

        strip = app.query_one(QuestionStrip)
        assert strip.scroll_y > 0, "the capped list did not scroll"
        assert "local/m15" in "\n".join(visible_lines(app))


async def test_ctrl_s_over_an_approval_does_not_refuse_the_call() -> None:
    """The other focus-stealer: the switch, opened while a call waits.

    `action_switch_model` focuses the picker it mounts, and that blur used to
    deny the call — which sent a refocus back to the prompt, which blurred *the
    picker*, which cancelled the question ctrl+s had just opened.  So the one
    key refused a call the model was parked on and then threw away its own
    question; both are read as nothing here.
    """
    client = FakeAgentClient(asking())
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "do it")
        await pilot.pause()
        assert app._approval is not None, "the row was drawn"

        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)

        assert app._approval is not None, "and the call is still being asked about"
        assert app._approval.pending is True

        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()

    assert client.answers == [], "ctrl+s refused a call nobody decided"
    assert client.switches == [], "and nothing was switched either"


async def test_a_refused_switch_moves_nothing_and_says_why() -> None:
    """A refusal is a failure, and the one thing it must not do is move the bar.

    The server writes nothing when it refuses, so a window that showed the new
    model anyway would be the one place in the system claiming a switch that
    did not happen.  **That a refusal arrives as a raised `ToolError`** is what
    makes this the app's ordinary failure path rather than a sentence it has to
    read a prefix out of.
    """
    client = FakeAgentClient(answering("ok"))
    client.switch_error = ToolError("`local/nope` is not a model this config defines.")
    client.models_answer = MODEL_ROWS
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        model="local/big",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: len(app.query(ModelPicker)) == 1)
        await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()

        assert "is not a model" in shown(app)
        assert "local/big" in status(app), "the bar still names the model in use"


async def test_ctrl_s_says_so_when_there_is_nothing_to_switch_to() -> None:
    """An empty picker is a key that looks broken; the fix is a tool with a name."""
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: FakeAgentClient(answering("ok")),
        agent="jack",
        model_label="deepseek/deepseek-flash",
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+s")
        assert await settled(pilot, lambda: "no models are configured" in shown(app))

        assert len(app.query(ModelPicker)) == 0


async def test_ctrl_c_copies_the_selection_in_the_prompt() -> None:
    """Ctrl+C is the copy key, and the prompt is where a person copies from.

    Which is why the app's binding is not priority: the priority pass runs
    *before* the focused widget, so a priority ctrl+c here takes the key from
    `TextArea`'s own copy, and from the screen's, which is what copies a mouse
    selection out of the transcript.  Both copy actions skip themselves when
    there is nothing selected, and that skip is the only reason the key ever
    reaches the app.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        prompt = app.query_one(HistoryInput)
        prompt.text = "copy me"
        prompt.select_all()
        await pilot.press("ctrl+c")
        await pilot.pause()

        assert app.clipboard == "copy me"
        # Copying is not cancelling, and it is not a way to lose the draft.
        assert app.is_running
        assert prompt.text == "copy me"


async def test_copying_from_a_blank_last_row_does_not_crash() -> None:
    """A trailing newline renders a row that the text's own lines do not know.

    `Selection.extract` splits the widget's text with `str.splitlines()`, which
    drops the empty line a trailing newline renders as.  A selection starting
    on that row then indexed past the extracted lines and raised `IndexError`
    from the copy key, taking the window down (Textualize/textual#6708, open in
    every release through 8.2.8).  The row holds none of that message's text, so
    the copy skips the message and carries what the selection ran into.
    """
    app = make_app(answering("ok"))
    async with app.run_test(size=SIZE) as pilot:
        chat = app.query_one(ChatView)
        chat.add_user("peer words\n", channel="peer_agent:slife2")
        chat.add_user("second words")
        await pilot.pause()
        await pilot.pause()
        first, second = list(chat.query(".user-message"))

        # The first message's second row is the blank line its trailing newline
        # renders; its content begins one cell in, past the bubble's padding.
        # The drag ends on the message below, as a person's selection does.
        await pilot.mouse_down(widget=first, offset=(1, 1))
        await pilot.mouse_up(widget=second, offset=(99, 0))
        await pilot.press("ctrl+c")
        await pilot.pause()

        assert app.clipboard == str(second.content)
        assert app.is_running


async def test_copying_from_the_padding_of_a_wrapped_row_carries_its_tail() -> None:
    """The left cell of a wrapped row is padding, and Textual records its row.

    A click there lands before the content, so the content offset falls back to
    the rendered row — `(0, 1)` — which is not a line of the text.  The copy
    used to index the text with it and take the window down; the row's first
    segment knows the source offset it began at, so the selection starts there
    and the wrapped tail is copied instead of dropped.
    """
    footnote = (
        '{"turn_id": 9, "channel": "peer_agent:slife2", '
        '"begin": "2026-11-27 11:11", "end": "11:11"}'
    )
    app = make_app(answering("ok"))
    # 126 characters (127 cells — the thumbs-up is wide) in a 120-column window:
    # one source line that wraps, with a second rendered row to click.
    async with app.run_test(size=(120, 30)) as pilot:
        chat = app.query_one(ChatView)
        chat.add_user(
            "👍",
            moment="2026-11-27T11:11:11",
            footnote=footnote,
            channel="peer_agent:slife2",
        )
        chat.add_user("second words")
        await pilot.pause()
        await pilot.pause()
        first, second = list(chat.query(".user-message"))

        await pilot.mouse_down(widget=first, offset=(0, 1))
        await pilot.mouse_up(widget=second, offset=(99, 0))
        await pilot.press("ctrl+c")
        await pilot.pause()

        assert app.is_running
        # The end of the first line, which only the wrapped row shows.
        assert '"11:11"}' in app.clipboard
        assert str(second.content) in app.clipboard


async def test_a_selection_keeps_ctrl_c_off_a_running_turn() -> None:
    """The price of the key being copy first: the turn keeps running.

    Escape is the way out of exactly this state — nothing claims it, and it
    never quits — unlike ctrl+c, which the focused widget takes whenever it has
    something to copy.  A terminal that cannot copy is worse than one that asks
    for a second key to stop a runaway turn; the second key is checked here
    rather than in a test of its own because *this* is the state that needs it.
    """
    started = asyncio.Event()

    async def never_finishes(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        started.set()
        await asyncio.sleep(30)
        return "never"

    app = make_app(answering("unused"))
    app._client_factory().run_turn = never_finishes  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "hi")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        prompt = app.query_one(HistoryInput)
        prompt.text = "still typing"
        prompt.select_all()

        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.clipboard == "still typing"
        assert app._turn is not None and not app._turn.done()

        await pilot.press("escape")
        await pilot.pause()
        assert "[interrupted]" in shown(app)


async def test_a_second_prompt_waits_and_both_are_answered() -> None:
    """The behaviour this whole change exists for, seen from the window.

    What it replaced: a second Enter ran `exclusive=True`, which cancelled the
    turn already running and threw it away — its text stayed on screen, and
    neither it nor the user's message ever reached the conversation.  Now the
    second prompt queues, and the order the turns happened in is the order they
    are drawn in.
    """
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_then_fast(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        if prompt == "alpha":
            started.set()
            await release.wait()
        answer = f"answer to {prompt}"
        on_event(TextDelta(answer))
        return TurnReply(answer)

    app = make_app(answering("unused"))
    app._client_factory().run_turn = slow_then_fast  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "alpha")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await submit(pilot, "beta")
        await pilot.pause()

        # Waiting, and said so rather than shown in the wrong place: a queued
        # message drawn above the answer still being written would report the
        # turns out of order.
        assert "1 queued" in status(app)
        assert "You> beta" not in shown(app)

        release.set()
        await settle(pilot, app)

        text = shown(app)
        assert (
            text.index("You> alpha")
            < text.index("answer to alpha")
            < text.index("You> beta")
            < text.index("answer to beta")
        )
        assert "queued" not in status(app)


async def test_a_second_prompt_is_sent_while_the_first_turn_runs() -> None:
    """The window does not hold the message; the server's inbox does.

    This is the defect the whole arrangement exists to fix: a message typed
    while a turn ran used to sit in the window until the turn *ended*, so the
    one caller the person can see was the only one whose messages could not cut
    in.  The proof is the client's own call list: `beta` has been handed to the
    server before `alpha` has been released.
    """
    started = asyncio.Event()
    release = asyncio.Event()
    sent: list[tuple[str, str]] = []

    async def slow_then_fast(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        sent.append((prompt, receipt))
        if prompt == "alpha":
            started.set()
            await release.wait()
        answer = f"answer to {prompt}"
        on_event(TextDelta(answer))
        return TurnReply(answer)

    client = FakeAgentClient(answering("unused"))
    client.run_turn = slow_then_fast  # type: ignore[method-assign]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "alpha")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await submit(pilot, "beta")
        await pilot.pause()

        # Sent, not queued: both calls are in flight on the server's side, and
        # each names itself so a cut-in can be matched back to the submission.
        assert sent == [("alpha", "1"), ("beta", "2")]

        release.set()
        await settle(pilot, app)


async def test_a_cut_in_is_drawn_inside_the_running_turn_and_answered_once() -> None:
    """The one display rule for a folded message: a line, not a second turn.

    `beta`'s call produces no events of its own — the server folded it into
    `alpha`'s turn and said so on *that* stream, with `receipt` naming which
    submission it took.  The line is drawn under the answer still being written,
    the block stays open, and `beta`'s `injected` reply draws no second answer.
    """
    started = asyncio.Event()
    cut_in = asyncio.Event()

    async def fold_beta_in(prompt, on_event, *, channel="tui", images=None, receipt=""):
        if prompt == "alpha":
            started.set()
            await cut_in.wait()
            # Exactly what the agent server emits when its inbox hands a
            # waiting message to the running turn: the words, the channel, and
            # the receipt of the submission it answered.
            on_event(MessageCutIn(text="beta", channel="tui", receipt="2"))
            on_event(TextDelta("answer to both"))
            return TurnReply("answer to both")
        # The folded caller: no events, the absorbing turn's answer, and the
        # flag that says it ran no turn of its own.
        cut_in.set()
        return TurnReply("answer to both", injected=True)

    client = FakeAgentClient(answering("unused"))
    client.run_turn = fold_beta_in  # type: ignore[method-assign]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "alpha")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await submit(pilot, "beta")
        await settle(pilot, app)

        text = shown(app)
        assert text.index("You> alpha") < text.index("[beta]")
        assert text.index("[beta]") < text.index("answer to both")
        assert text.count("answer to both") == 1, "one turn answered both messages"
        assert "beta" not in status(app), "a folded message is not still queued"


async def test_a_handed_over_cut_in_is_drawn_and_answered_once() -> None:
    """**Another channel's message is a cut-in like a typed one.**

    The window's own input and a channel hand-over take the same `_submit` and
    the same receipt, so the cut-in rule has one implementation.  This is the
    half the typed-prompt test cannot prove: its channel is `tui`, and the
    receipt and note line of a hand-over are the ones that have to reach the
    transcript.
    """
    started = asyncio.Event()
    cut_in = asyncio.Event()

    async def fold_handover(
        prompt, on_event, *, channel="tui", images=None, receipt=""
    ):
        if prompt == "alpha":
            started.set()
            await cut_in.wait()
            on_event(MessageCutIn(text="beta", channel="subagent:gamma", receipt="2"))
            on_event(TextDelta("answer to both"))
            return TurnReply("answer to both")
        cut_in.set()
        return TurnReply("answer to both", injected=True)

    client = FakeAgentClient(answering("unused"))
    client.run_turn = fold_handover  # type: ignore[method-assign]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "alpha")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        app.deliver("beta", "subagent:gamma")
        await settle(pilot, app)

        text = shown(app)
        assert "[beta]" in text
        assert text.index("You> alpha") < text.index("[beta]")
        assert text.index("[beta]") < text.index("answer to both")
        assert text.count("answer to both") == 1, "one turn answered both messages"
        assert "beta" not in status(app), "a folded message is not still queued"


async def test_a_cancelled_turn_does_not_take_the_queue_with_it() -> None:
    """Ctrl+C stops one turn.  The messages behind it are still wanted."""
    started = asyncio.Event()

    async def first_hangs(prompt, on_event, *, channel="tui", images=None, receipt=""):
        if prompt == "alpha":
            started.set()
            await asyncio.sleep(30)
        answer = f"answer to {prompt}"
        on_event(TextDelta(answer))
        return TurnReply(answer)

    app = make_app(answering("unused"))
    app._client_factory().run_turn = first_hangs  # type: ignore[method-assign]

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "alpha")
        await asyncio.wait_for(
            started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        await submit(pilot, "beta")
        await pilot.pause()

        await pilot.press("ctrl+c")
        await settle(pilot, app)

        # The turn the user gave up on stopped; the one they are still waiting
        # for ran.
        assert "[interrupted]" in shown(app)
        assert "answer to beta" in shown(app)
        assert "answer to alpha" not in shown(app)


async def test_the_model_s_capabilities_are_shown_beside_its_name() -> None:
    """Reasoning and vision, from the model's config, before anything is typed.

    Both are facts about the model rather than about a turn, so they are there
    from the first frame.  Vision especially: a picture the person names is
    either going to work or be refused, and a person should know which before
    they type it.
    """
    client = FakeAgentClient(answering("hi"))
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model="deepseek/deepseek-flash",
        thinking=True,
        vision=True,
    )
    async with app.run_test(size=SIZE):
        bar = status(app)

    assert f"{GLYPHS['thinking']} thinking" in bar
    assert f"{GLYPHS['vision']} vision" in bar


async def test_a_text_only_model_claims_no_capabilities() -> None:
    """No badge rather than a crossed-out one: the bar says what is true."""
    app = make_app(answering("hi"))
    async with app.run_test(size=SIZE):
        bar = status(app)

    assert "thinking" not in bar
    assert "vision" not in bar


async def test_the_context_indicator_is_there_before_the_first_turn() -> None:
    """From zero, because the window is a fact about the model.

    An indicator that only appears once it has something to say is one nobody
    knows is there — which is what "our TUI doesn't show the context" looks like
    from the outside.
    """
    client = FakeAgentClient(answering("hi"))
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model="m",
        context_window=1000,
    )
    async with app.run_test(size=SIZE):
        assert f"{GLYPHS['up']} 0 (0.0%)" in status(app)


async def test_a_message_handed_over_by_another_channel_runs_as_if_typed() -> None:
    """The pass-through, and the whole of it: words in this window's queue.

    `deliver` is what the window's inbox calls.  What it does is what the person
    typing does — nothing more — so the line, the turn and the record are the ones
    this window already draws, and the channel rides along for the two things that
    depend on it: the bubble and where the turn came from.
    """
    client = FakeAgentClient(answering("你好"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")
    async with app.run_test(size=SIZE) as pilot:
        app.deliver('[Wechat:{"peer_wechat_id": "p1"}] hi', "wechat")
        await settle(pilot, app)
        text = shown(app)
        channels = client.channels

    assert "Wechat> hi" in text
    # The marker is the model's and not the reader's, exactly as for a turn read
    # back out of the record.
    assert "peer_wechat_id" not in text
    assert "jack> 你好" in text
    assert channels == ["wechat"]


async def test_images_handed_over_by_a_channel_travel_with_the_turn() -> None:
    """A channel's image data URL rides `deliver` into `run_turn(images=…)`."""
    client = FakeAgentClient(answering("看到了"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")
    image = "data:image/png;base64,AAAA"
    async with app.run_test(size=SIZE) as pilot:
        app.deliver("[image]", "wechat", (image,))
        await settle(pilot, app)

    assert client.prompts == ["[image]"]
    assert client.channels == ["wechat"]
    assert client.images == [[image]]


async def test_the_window_attaches_to_its_inbox_and_a_push_reaches_the_queue() -> None:
    """The half above `deliver`: the window holds a session open, and is pushed to.

    A window no longer *serves* anything — it attaches to `slife2-tui` on mount
    and keeps that call open for its life, which is what makes a message able to
    find one window out of several.  The plugin is faked here because the real
    one is a socket and a second process; `tests/plugins/tui/test_tui_control.py`
    runs that end to end over a port.

    The assertion is the same one as above, deliberately: what arrives on the
    push is the *person's own typing* by the time it is done, or the seam is in
    the wrong place.
    """
    client = FakeAgentClient(answering("你好"))
    window = FakeWindowClient()
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        control_url="http://test/inbox",
        window_factory=lambda: window,
    )
    async with app.run_test(size=SIZE) as pilot:
        assert await settled(pilot, window.attaching.is_set), "never attached"
        window.push("hello")
        await settle(pilot, app)
        text = shown(app)
        channels = client.channels

    assert "Wechat> hello" in text
    assert channels == ["wechat"]


async def test_a_window_with_no_inbox_attaches_to_nothing() -> None:
    """`control_url` empty is a window that serves no purpose for other channels.

    That is what a unit test wants and what a window started without a config
    address gets, and it has to mean *nothing happens* rather than a worker
    retrying against an empty string forever.
    """
    client = FakeAgentClient(answering("ok"))
    window = FakeWindowClient()
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        window_factory=lambda: window,
    )
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()

    assert not window.attaching.is_set()
    assert not window.connected


async def test_a_pushed_note_is_drawn_and_does_not_wait_for_a_turn() -> None:
    """A note is a line, not a message: drawn now, run never.

    Both kinds arrive on the same held call (`slife2.plugins.tui.server`), and this is
    the branch between them.  `push` here is deliberately *not* followed by a
    turn: a presence line that waited for the queue would be telling the person
    about a peer who has since gone.
    """
    client = FakeAgentClient(answering("ok"))
    window = FakeWindowClient()
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        control_url="http://test/inbox",
        window_factory=lambda: window,
    )
    async with app.run_test(size=SIZE) as pilot:
        assert await settled(pilot, window.attaching.is_set), "never attached"
        window.push_note("⚡ jill online")
        await settled(pilot, lambda: "jill online" in shown(app))
        text = shown(app)

    # The harness's own shape, applied by the widget and not by the plugin.
    assert "[⚡ jill online]" in text
    assert client.prompts == [], "a note is not a turn"
    assert "PeerAgent(jill)>" not in text


async def test_a_pushed_note_is_drawn_by_the_pump_not_by_the_push() -> None:
    """**The inbox callback is not a widget thread.**

    The push arrives on the MCP client's task, so a note drawn straight from it
    can jump ahead of a `TextDelta` already queued in Textual's pump: a line
    about a peer arriving lands above text that streamed before it.  The
    hand-over is carried in a `Message` and branched in its handler, which is
    the road every turn event already takes — so the callback itself leaves the
    transcript alone, and the pump draws the line in queue order.
    """
    client = FakeAgentClient(answering("ok"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")
    async with app.run_test(size=SIZE) as pilot:
        app._take(Handover(ticket=1, text="⚡ jill online", channel="", kind=NOTE))
        assert "jill online" not in shown(app), "the push drew a widget itself"

        await pilot.pause()

        assert "[⚡ jill online]" in shown(app)


async def test_a_window_holds_its_agent_on_the_mesh_and_lets_go_with_it() -> None:
    """The window is the enrollment: joining is the call, leaving is its cancel.

    **Nothing is drawn for it**, here or at the other end: a window showing jack
    is jack, so `⚡ jack online` in it would be the harness telling somebody what
    they already are.  What this asserts is the lifetime — the call is held while
    the window is up, and its cancellation is the departure.
    """
    client = FakeAgentClient(answering("ok"))
    window = FakeWindowClient()
    mesh = FakeMeshClient()
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        control_url="http://test/inbox",
        mesh_url="http://test/mesh",
        window_factory=lambda: window,
        mesh_factory=lambda: mesh,
    )
    async with app.run_test(size=SIZE) as pilot:
        assert await settled(pilot, mesh.holding.is_set), "never joined the mesh"
        assert shown(app) == "", "arriving on the mesh is not news to yourself"

    # The window is gone, so the call it held is gone with it — which is what
    # publishes the offline card, and why there is no `leave` to send.
    assert not mesh.connected


async def test_a_refused_mesh_says_so_once_and_keeps_trying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A taken name is worth one line, not one every two seconds.

    The retry itself is `_attach_inbox`'s rule and is right here too: a plugin
    that is not answering must not make the window unusable.  What must not be
    repeated is the *sentence* — it is the same sentence each time, and a
    terminal left open beside a broker holding the name would otherwise fill the
    transcript with it.
    """
    # The cadence, not the rule: the retry is what is under test, and the real
    # two seconds would be a test that waits for them.
    monkeypatch.setattr(_T.timeouts.pacing, "reconnect", 0.01)
    client = FakeAgentClient(answering("ok"))
    mesh = RefusingMeshClient()
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        agent="jack",
        mesh_url="http://test/mesh",
        mesh_factory=lambda: mesh,
    )
    async with app.run_test(size=SIZE) as pilot:
        assert await settled(pilot, lambda: mesh.attempts >= 2), "never retried"
        await pilot.pause()
        text = shown(app)

    assert text.count("not on the mesh") == 1
    assert "already in use" in text, "the reason, verbatim"


# --- watching a subagent -----------------------------------------------------


async def test_ctrl_o_offers_the_subagents_the_server_lists() -> None:
    """The picker's rows are the agent server's directories, one call.

    Not the mesh roster: `subagent_list` connects the network and wakes members
    to answer, and a key that only asks what exists must not do either.
    """
    client = FakeAgentClient(answering("ok"))
    client.subagents_answer = [{"name": "scout"}, {"name": "researcher"}]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: len(app.query(ConversationPicker)) == 1)

        listing = app.query_one(ConversationPicker).plain_text()
        assert "scout" in listing and "researcher" in listing
        assert "Watch a subagent or agent task" in listing
        assert "subagent" in listing

        # Escape closes the question silently: nothing happened to report.
        await pilot.press("escape")
        await pilot.pause()
        await pilot.pause()
        assert not app.query(ConversationPicker)
        assert shown(app) == "", "a cancelled question left a line"


async def test_ctrl_o_with_nothing_to_watch_names_the_tools_that_make_one() -> None:
    """An empty list is said, not shown as a picker with no rows."""
    client = FakeAgentClient(answering("ok"))
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: "nothing to watch yet" in shown(app))
        assert not app.query(ConversationPicker)
        assert "`subagent_create`" in shown(app)
        assert "`agent_task_start`" in shown(app)


async def test_choosing_a_subagent_watches_it_and_escape_returns_to_the_window() -> (
    None
):
    """The screen is a read over the window, not a replacement for it.

    The window's own conversation is still there underneath — it has drawn
    nothing here because nothing was said — and closing the screen leaves it
    exactly as it was.  The watch call, which is the screen's lifetime, is
    cancelled with it.
    """
    client = FakeAgentClient(answering("ok"))
    client.subagents_answer = [{"name": "scout"}]
    watch = FakeWatchClient(
        (
            Snapshot([]),
            TurnStarted("what is 6*7?", "subagent:jack"),
            TextDelta("It is 42."),
            TurnFinished(
                text="It is 42.",
                usage=Usage(),
                last_usage=Usage(),
                iterations=1,
                stop_reason="stop",
            ),
        )
    )
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        watch_client_factory=lambda name: watch,
        agent="jack",
    )

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: len(app.query(ConversationPicker)) == 1)
        await pilot.press("enter")
        assert await settled(pilot, lambda: isinstance(app.screen, WatchScreen))
        await asyncio.wait_for(watch.watching.wait(), timeout=5)
        await pilot.pause()

        text = app.screen.query_one(ChatView).plain_text()
        assert "what is 6*7?" in text
        assert "It is 42." in text

        # `Ctrl+O` is the window's key, not the watch's: with the screen up it
        # does nothing rather than mounting a picker underneath it.  The first
        # press's picker was removed when it was decided, so the count is what
        # says a second one was not mounted.
        mounted = len(app.query(ConversationPicker))
        await pilot.press("ctrl+o")
        await pilot.pause()
        assert len(app.screen_stack) == 2, "no second screen was pushed"
        assert len(app.query(ConversationPicker)) == mounted, "no picker under it"

        await pilot.press("escape")
        assert await settled(pilot, lambda: len(app.screen_stack) == 1)
        # The choice left no line in the window's transcript — the watch
        # header was its record while it was up — and nothing the watched
        # conversation said is in it.
        assert shown(app) == ""
        assert "what is 6*7?" not in shown(app)
        assert "It is 42." not in shown(app)

    assert watch.closed is True, "leaving the screen is the detach"


async def test_ctrl_o_offers_running_tasks_beside_subagents() -> None:
    """The picker is one question over two servers.

    Tasks are read from the agent-task server and only the running ones are
    offered: a stopped task has no events left to watch.  The list client is
    the picker's own and is closed when the read is done.
    """
    client = FakeAgentClient(answering("ok"))
    client.subagents_answer = [{"name": "scout"}]
    tasks = FakeAgentTaskClient()
    tasks.tasks_answer = [
        {"name": "research", "status": "running"},
        {"name": "done", "status": "finished"},
    ]
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        task_client_factory=lambda: tasks,
        agent="jack",
    )

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: len(app.query(ConversationPicker)) == 1)

        listing = app.query_one(ConversationPicker).plain_text()
        assert "subagent  scout" in listing
        assert "task  research" in listing
        assert "done" not in listing, "a stopped task has nothing left to watch"

    assert tasks.closed is True, "the picker's list connection is its own lifetime"


async def test_choosing_a_task_watches_its_brief_and_its_turn() -> None:
    """A task's screen is its description, then the one turn it runs.

    `TaskBrief` is drawn as a block above the transcript rather than as a user
    message: the description is what the task was given, and nobody in the
    conversation said it.  The assistant's words wear the task's bubble, the
    same `AsyncTask(name)>` the window uses for its answer.
    """
    client = FakeAgentClient(answering("ok"))
    tasks = FakeAgentTaskClient()
    tasks.tasks_answer = [{"name": "research", "status": "running"}]
    watch = FakeWatchClient(
        (
            Snapshot([]),
            TaskBrief(
                "research",
                "Find the retry policy.",
                "running",
            ),
            TextDelta("The policy is in retry.py."),
            TurnFinished(
                text="The policy is in retry.py.",
                usage=Usage(),
                last_usage=Usage(),
                iterations=1,
                stop_reason="stop",
            ),
            Closed("the task finished; its answer was delivered to the conversation"),
        )
    )
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        task_client_factory=lambda: tasks,
        task_watch_client_factory=lambda name: watch,
        agent="jack",
    )

    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+o")
        assert await settled(pilot, lambda: len(app.query(ConversationPicker)) == 1)
        await pilot.press("enter")
        assert await settled(pilot, lambda: isinstance(app.screen, WatchScreen))
        await asyncio.wait_for(watch.watching.wait(), timeout=5)
        await pilot.pause()

        header = str(app.screen.query_one("#watch-header", Static).content)
        assert "watching task research" in header
        brief = str(app.screen.query_one("#watch-brief", Static).content)
        assert "task research — running" in brief
        assert "Find the retry policy." in brief

        text = app.screen.query_one(ChatView).plain_text()
        assert "AsyncTask(research)>" in text
        assert "The policy is in retry.py." in text
        assert "the task finished" in text

        await pilot.press("escape")
        assert await settled(pilot, lambda: len(app.screen_stack) == 1)
        # The choice wrote nothing: the watch header carried the name while
        # the screen was up.
        assert shown(app) == ""

    assert watch.closed is True, "leaving the screen is the detach"


async def test_a_late_cut_in_callback_does_not_swallow_the_folded_message() -> None:
    """**The displayed flag is set where the event is applied, not where it is
    announced.**  The MCP dispatcher runs progress callbacks in spawned tasks,
    so a cut-in can be announced after the absorbing turn's ticket is retired —
    the pump then drops the event by the `_last_finished` rule.  Marking the
    submission drawn in the callback instead suppressed its own line too, and
    the person's message vanished from the transcript with no note and no error.
    """
    alpha_started = asyncio.Event()
    beta_started = asyncio.Event()
    alpha_release = asyncio.Event()
    beta_release = asyncio.Event()

    async def late_cut_in(prompt, on_event, *, channel="tui", images=None, receipt=""):
        if prompt == "alpha":
            alpha_started.set()
            await alpha_release.wait()
            on_event(TextDelta("answer to both"))
            return TurnReply("answer to both")
        beta_started.set()
        await beta_release.wait()
        return TurnReply("answer to both", injected=True)

    client = FakeAgentClient(answering("unused"))
    client.run_turn = late_cut_in  # type: ignore[method-assign]
    app = SlifeApp("http://test/mcp", client_factory=lambda: client, agent="jack")

    async with app.run_test(size=SIZE) as pilot:
        await submit(pilot, "alpha")
        await asyncio.wait_for(
            alpha_started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )
        await submit(pilot, "beta")
        await asyncio.wait_for(
            beta_started.wait(),
            timeout=2,  # timeouts: the value this test is built around, not a budget
        )
        # Finish alpha, so its ticket is retired while beta's send is still in
        # flight and beta's own block has not opened.
        alpha_release.set()
        assert await settled(pilot, lambda: app._last_finished >= 1), (
            "alpha's ticket was never retired"
        )
        # The callback lands now: after alpha's ticket is over, before beta's
        # line is drawn.
        app._on_event(1, MessageCutIn(text="beta", channel="tui", receipt="2"))
        await pilot.pause()
        beta_release.set()
        await settle(pilot, app)

        text = shown(app)

    assert "You> beta" in text or "[beta]" in text, "the folded message is on screen"
    assert "answer to both" in text
