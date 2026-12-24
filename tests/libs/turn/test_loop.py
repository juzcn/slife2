"""The agent loop.

Driven entirely by a scripted backend, so each of the loop's claims — that the
result wins over the deltas, that a tool error is a message rather than an
exception, that a broken observer cannot end a turn — is a direct assertion
rather than something inferred from a live model.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from fakes import (
    FakeBackend,
    ListObserver,
    RaisingObserver,
    ScriptedTurn,
    evaluate,
    text_turn,
)

import slife2.libs.harness.async_tasks as async_tasks
from slife2.libs.harness.async_tasks import cancel_async
from slife2.libs.model.base import Chunk, ToolCallDelta
from slife2.libs.turn import attachments
from slife2.libs.turn.context import turn_interrupted_reason
from slife2.libs.turn.events import (
    PREVIEW_CHARS,
    MessageCutIn,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    TurnFinished,
    UsageReported,
)
from slife2.libs.turn.loop import AgentLoop, AutoCall
from slife2.libs.turn.messages import (
    Message,
    StreamChatResult,
    ToolCall,
    ToolSpec,
    Usage,
)
from slife2.libs.turn.tools import (
    CATALOGUE_PRESENT,
    INTERRUPTED,
    CatalogueAnswer,
    Tool,
    ToolAnswer,
    ToolRegistry,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def a_tool(name: str, run) -> Tool:
    return Tool(
        spec=ToolSpec(name=name, description="", parameters={"type": "object"}),
        run=run,
    )


def registry() -> ToolRegistry:
    return ToolRegistry(tools())


def tools() -> list[Tool]:
    """Two tools, defined here rather than fetched from a server.

    The loop is handed a registry and must not care where it came from, so its
    tests build one instead of talking to a server — what is under test is the
    round trip, not the arithmetic.  `evaluate` is `fakes`' four-function
    calculator because writing an expression parser to test a loop would be
    silly, and `now` is real because a tool that returns text is all this file
    needs.
    """

    async def calc(arguments: dict[str, Any]) -> str:
        return str(evaluate(str(arguments.get("e") or "")))

    async def now(_arguments: dict[str, Any]) -> str:
        return datetime.now(UTC).isoformat()

    return [a_tool("now", now), a_tool("calc", calc)]


def tool_turn(*calls: ToolCall, text: str = "") -> ScriptedTurn:
    """A scripted model response that asks for tools.

    The result carries the complete calls — as the LLM server delivers them —
    while the chunks carry fragments, as the provider streams them.  Keeping
    both means the loop is exercised against the real arrangement.
    """
    chunks = [Chunk(text=text)] if text else []
    for index, call in enumerate(calls):
        chunks.append(
            Chunk(tool_call_deltas=(ToolCallDelta(index, id=call.id, name=call.name),))
        )
    return ScriptedTurn(
        result=StreamChatResult(
            text=text, tool_calls=tuple(calls), stop_reason="tool_calls"
        ),
        chunks=chunks,
    )


# --- the basic shapes --------------------------------------------------------


async def test_text_only_turn() -> None:
    backend = FakeBackend(text_turn("hello there", chunks=["hello", " there"]))
    observer = ListObserver()
    messages: list[Message] = []

    result = await AgentLoop(backend, registry()).run_turn(messages, "hi", observer)

    assert result.text == "hello there"
    assert result.iterations == 1
    assert result.stop_reason == "stop"
    assert observer.kinds() == [
        "TextDelta",
        "TextDelta",
        "UsageReported",
        "TurnFinished",
    ]
    assert [m.role for m in messages] == ["user", "assistant"]


async def test_reasoning_lands_on_the_message_the_way_text_does() -> None:
    """Off the *result*, not off the deltas — the same rule as the answer.

    Both are streamed to the reader and both are kept, and only one of those two
    channels is allowed to drop fragments.  Scripted contradictorily on purpose:
    the chunks spell one thing and the result another, so a loop that
    reassembled the reasoning from what it forwarded would be caught here.  That
    it rides the wire is `to_wire`'s, and `tests/libs/model/test_wire.py` states
    it; whether a provider is sent it again is the adapter's decision
    (`Message.thinking`).
    """
    turn = ScriptedTurn(
        result=StreamChatResult(text="42", thinking="six sevens are forty-two"),
        chunks=[Chunk(thinking="six sevens are a dozen")],
    )
    backend = FakeBackend(turn)
    messages: list[Message] = []

    await AgentLoop(backend, registry()).run_turn(messages, "6*7?")

    assert messages[-1].thinking == "six sevens are forty-two"


async def test_the_result_wins_over_the_deltas() -> None:
    """Progress notifications are display; the call result is the truth.

    Scripted deliberately contradictory: the deltas spell one thing and the
    result says another.  A dropped or late notification must not corrupt the
    conversation, and this is what that guarantee costs.
    """
    turn = ScriptedTurn(
        result=StreamChatResult(text="authoritative", stop_reason="stop"),
        chunks=[Chunk(text="garbage")],
    )
    backend = FakeBackend(turn)
    messages: list[Message] = []

    result = await AgentLoop(backend, registry()).run_turn(messages, "hi")

    assert result.text == "authoritative"
    assert messages[-1].content == "authoritative"


@pytest.mark.parametrize("text", ["", " \n\t"])
async def test_a_final_call_that_answers_nothing_fails_the_turn(text: str) -> None:
    """**An empty answer is a failure, not a verdict.**

    A provider can legitimately stop without producing text, and that result is
    the same shape as a call that produced nothing at all.  Read as a verdict it
    becomes a turn recorded as finished with no answer in it — a blank screen,
    and nothing anywhere saying a thing was missing.  The loop is the one place
    that knows the call ended the turn, so it is where the decision is made,
    once (SDD §5.1, Appendix C).  Whitespace alone is nothing too: it renders
    blank.
    """
    backend = FakeBackend(
        ScriptedTurn(result=StreamChatResult(text=text, stop_reason="length"))
    )
    observer = ListObserver()
    messages: list[Message] = []

    with pytest.raises(RuntimeError, match="no text and no tool call") as raised:
        await AgentLoop(backend, registry()).run_turn(messages, "hi", observer)

    assert "'length'" in str(raised.value), "the stop reason is part of the account"
    assert [m.role for m in messages] == ["user"], "no empty answer was written down"
    assert observer.kinds() == [], "a failed turn announces no end"


# --- the tool round trip -----------------------------------------------------


async def test_tool_call_runs_and_feeds_back() -> None:
    backend = FakeBackend(
        tool_turn(
            ToolCall(id="c1", name="calc", arguments={"e": "2+2"}), text="let me check"
        ),
        text_turn("It is 4."),
    )
    observer = ListObserver()
    messages: list[Message] = []

    result = await AgentLoop(backend, registry()).run_turn(messages, "2+2?", observer)

    assert result.text == "It is 4."
    assert result.iterations == 2
    # The structure, not the chunking: how the answer is split into deltas is
    # the provider's business and asserting on it would make this test break
    # for a reason that is not a regression.
    assert [k for k in observer.kinds() if k != "TextDelta"] == [
        "UsageReported",
        "ToolCallStarted",
        "ToolCallFinished",
        "UsageReported",
        "TurnFinished",
    ]

    # The conversation now holds the whole exchange, in order.
    assert [m.role for m in messages] == ["user", "assistant", "tool", "assistant"]
    tool_message = messages[2]
    assert (tool_message.tool_call_id, tool_message.content) == ("c1", "4")

    # And the second model call saw it.
    second_call_messages = backend.calls[1][0]
    assert [m.role for m in second_call_messages] == ["user", "assistant", "tool"]


async def test_a_harness_tool_is_called_through_the_registry() -> None:
    """The auto-invoke: the *same* path the model's own calls take.

    The point is where the pair's text comes from.  The harness names a tool and
    the loop runs it out of `self._tools` — the registry whose `specs` went out
    with the last request — so the text is the tool's own answer rather than
    something written beside it, exactly as `trim_tools` gets the trim's text
    from `func_tool_unload`.  A pair that could say something the tool would not
    say is the second source of truth this arrangement exists to avoid.
    """
    calls: list[dict[str, Any]] = []
    delivered = False

    async def check_new_input(arguments: dict[str, Any]) -> str:
        calls.append(arguments)
        return "the second message"

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="calc", arguments={"e": "2+2"})),
        text_turn("It is 4."),
    )
    harness_tools = [*tools(), a_tool("_check_new_input", check_new_input)]

    async def auto() -> AutoCall | None:
        """Asked at the top of *every* iteration; delivers once, on the second.

        The gate is the caller's, and it is the cheap half of the split: whether
        anything arrived is answerable without a call, and which tool answers it
        is this side's business only because there is one.
        """
        nonlocal delivered
        if backend.calls and not delivered:
            delivered = True
            return AutoCall("_check_new_input", channel="tui", receipt="submission-1")
        return None

    observer = ListObserver()
    messages: list[Message] = []
    result = await AgentLoop(backend, ToolRegistry(harness_tools)).run_turn(
        messages, "one", observer, auto=auto
    )

    assert result.text == "It is 4."
    # Called once, with no arguments: there is nothing for the harness to choose.
    assert calls == [{}]

    # The pair is the tool's call and the tool's answer, in that shape — written
    # between the tool call the model made and the answer it gave afterwards.
    assert [m.role for m in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    opened, answered = messages[3], messages[4]
    assert opened.role == "assistant" and opened.content is None
    call = opened.tool_calls[0]
    assert call.name == "_check_new_input"
    assert call.id.startswith("_harness_check_new_input_")
    assert (answered.role, answered.tool_call_id) == ("tool", call.id)
    assert answered.content == "the second message"
    # The channel rides the tool message as display metadata — the turn log
    # keeps it so a rebuilt line wears the right bubble — and the loop echoes
    # both it and the submission's receipt on one event.  That event is the
    # display's whole account of a message that arrived mid-turn.
    assert answered.channel == "tui"
    assert [e for e in observer.events if isinstance(e, MessageCutIn)] == [
        MessageCutIn(
            text="the second message",
            channel="tui",
            receipt="submission-1",
            mids=("cur.3", "cur.4"),
        )
    ]

    # The model's next request carries it — which is the only reason the pair is
    # written at all — and nothing pretended the call was the model's.
    assert [m.role for m in backend.calls[1][0]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    # Nobody watching is shown a tool call for it: the auto-invoke routes around
    # the tool-execution path, so the reader sees the model's `c1` and no other.
    assert [
        event.call_id for event in observer.events if isinstance(event, ToolCallStarted)
    ] == ["c1"]


async def test_a_failed_argument_assembly_writes_the_pair_without_running_the_tool() -> (
    None
):
    """**A helper's LLM failure is the harness tool's result, and the tool does
    not run.**  The pair is still written under the tool's own name, so the
    agent reads the failure where it reads the tool's answers; no call with
    empty arguments is dispatched to the tool.
    """
    called: list[dict[str, Any]] = []

    async def rebuild(arguments: dict[str, Any]) -> str:
        called.append(arguments)
        return "rebuilt"

    failure = (
        "argument assembly failed: TimeoutError: slow; nothing was rebuilt, and "
        "the context in hand is kept"
    )
    backend = FakeBackend(text_turn("done"))
    harness_tools = [*tools(), a_tool("_context_rebuild", rebuild)]
    observer = ListObserver()
    messages: list[Message] = []
    asked = 0

    async def auto() -> AutoCall | None:
        nonlocal asked
        asked += 1
        if asked == 1:
            return AutoCall("_context_rebuild", failure=failure)
        return None

    result = await AgentLoop(backend, ToolRegistry(harness_tools)).run_turn(
        messages, "one", observer, auto=auto
    )

    assert result.text == "done"
    assert called == [], "the tool did not run on an empty call"
    assert [m.role for m in messages] == ["user", "assistant", "tool", "assistant"]
    call = messages[1].tool_calls[0]
    assert (call.name, call.arguments) == ("_context_rebuild", {})
    assert call.id.startswith("_harness_context_rebuild_")
    assert (messages[2].tool_call_id, messages[2].content) == (call.id, failure)
    assert [e for e in observer.events if isinstance(e, MessageCutIn)] == [
        MessageCutIn(text=failure, mids=("cur.1", "cur.2"))
    ]
    assert not [e for e in observer.events if isinstance(e, ToolCallStarted)], (
        "a helper failure is not a tool panel"
    )


async def test_a_large_cut_in_is_fitted_like_any_other_result() -> None:
    """**The harness's own pair is a tool result too** (SDD §5.2.4).

    A message typed while a turn runs arrives through `auto`, and the pair the
    loop writes carries its text.  That road used to skip `_fit` entirely while
    the same tool called by the model went through it — so a large paste entered
    the conversation, its row and every later request whole, and the dump the
    window exists for was never written.  The event still carries the person's
    words for the live line; only the conversation's copy is bounded.
    """
    big = "a log line\n" * 900

    async def check_new_input(_arguments: dict[str, Any]) -> str:
        return big

    backend = FakeBackend(text_turn("done"))
    harness_tools = [*tools(), a_tool("_check_new_input", check_new_input)]
    observer = ListObserver()
    messages: list[Message] = []
    asked = 0

    async def auto() -> AutoCall | None:
        nonlocal asked
        asked += 1
        if asked == 1:
            return AutoCall("_check_new_input", channel="tui", receipt="s-1")
        return None

    async def compress(_call: ToolCall, _text: str) -> str:
        return "the fitted head"

    await AgentLoop(backend, ToolRegistry(harness_tools), compress=compress).run_turn(
        messages, "one", observer, auto=auto
    )

    answered = [m for m in messages if m.role == "tool" and m.channel == "tui"]
    assert [m.content for m in answered] == ["the fitted head"]
    assert [e for e in observer.events if isinstance(e, MessageCutIn)] == [
        MessageCutIn(text=big, channel="tui", receipt="s-1", mids=("cur.1", "cur.2"))
    ]


async def test_an_auto_call_that_took_nothing_is_not_a_cut_in() -> None:
    """The delivery verdict is the inbox's, not the gate's optimism.

    `auto()` says a message was waiting, but the call can fail or answer
    "nothing waiting" (the queue emptied between the two calls, or refused an
    image).  The pair is still the record of the harness's call; the tool
    message wears no channel and no `MessageCutIn` is sent, because the window
    marks a submission drawn on that event and this message is still queued for
    its own turn.
    """

    async def nothing_waiting(_arguments: dict[str, Any]) -> str:
        return "Nothing waiting."

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="calc", arguments={"e": "2+2"})),
        text_turn("It is 4."),
    )
    harness_tools = [*tools(), a_tool("_check_new_input", nothing_waiting)]
    observer = ListObserver()
    messages: list[Message] = []
    asked = 0

    async def auto() -> AutoCall | None:
        nonlocal asked
        asked += 1
        if asked == 1:
            return AutoCall("_check_new_input", channel="tui", receipt="s-1")
        return None

    await AgentLoop(backend, ToolRegistry(harness_tools)).run_turn(
        messages, "one", observer, auto=auto, injected=lambda: 0
    )

    answered = [m for m in messages if m.role == "tool" and m.channel == "tui"]
    assert answered == [], "nothing was taken, so no line wears the bubble"
    assert not [
        event for event in observer.events if isinstance(event, MessageCutIn)
    ], "a message that is still queued was not handed over"


async def test_a_message_the_model_takes_early_is_the_same_cut_in() -> None:
    """`_check_new_input` is declared, so the model can call it itself.

    The early call must not be a poorer account of the same message: the tool
    message keeps the channel and the loop emits the `MessageCutIn` with the
    submission's receipt.  Without that the window had no cut-in to mark the
    submission drawn, and drew the line again below the turn's answer.
    """
    taken: list[str] = []

    async def check_new_input(arguments: dict[str, Any]) -> str:
        taken.append("one")
        return "the message the model took"

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="_check_new_input", arguments={})),
        text_turn("done"),
    )
    harness_tools = [*tools(), a_tool("_check_new_input", check_new_input)]
    observer = ListObserver()
    messages: list[Message] = []

    result = await AgentLoop(backend, ToolRegistry(harness_tools)).run_turn(
        messages,
        "start",
        observer,
        folded=lambda: ("wechat", "submission-9"),
        injected=lambda: len(taken),
    )

    assert result.text == "done"
    answered = messages[2]
    assert (answered.role, answered.tool_call_id) == ("tool", "c1")
    assert answered.content == "the message the model took"
    assert answered.channel == "wechat", "the rebuilt line needs the bubble"
    assert [e for e in observer.events if isinstance(e, MessageCutIn)] == [
        MessageCutIn(
            text="the message the model took",
            channel="wechat",
            receipt="submission-9",
            mids=("cur.1", "cur.2"),
        )
    ]


async def test_a_failing_tool_is_fed_back_as_text() -> None:
    """The model gets to see the mistake and correct itself."""
    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="calc", arguments={"e": "1/0"})),
        text_turn("That divides by zero."),
    )
    observer = ListObserver()
    messages: list[Message] = []

    result = await AgentLoop(backend, registry()).run_turn(messages, "1/0", observer)

    assert result.text == "That divides by zero."
    finished = [e for e in observer.events if isinstance(e, ToolCallFinished)]
    assert finished[0].ok is False
    assert "ZeroDivisionError" in (messages[2].content or "")


async def test_an_unknown_tool_is_fed_back_as_text() -> None:
    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="wether", arguments={})),
        text_turn("No such tool."),
    )
    observer = ListObserver()
    messages: list[Message] = []

    await AgentLoop(backend, registry()).run_turn(messages, "weather?", observer)

    finished = [e for e in observer.events if isinstance(e, ToolCallFinished)]
    assert finished[0].ok is False
    assert "wether" in (messages[2].content or "")


async def test_parallel_tool_calls_all_run() -> None:
    backend = FakeBackend(
        tool_turn(
            ToolCall(id="c1", name="calc", arguments={"e": "1+1"}),
            ToolCall(id="c2", name="calc", arguments={"e": "2+2"}),
        ),
        text_turn("2 and 4."),
    )
    messages: list[Message] = []

    await AgentLoop(backend, registry()).run_turn(messages, "add", ListObserver())

    assert [m.content for m in messages if m.role == "tool"] == ["2", "4"]


async def test_a_catalogued_tool_is_acquired_and_run_in_the_same_turn() -> None:
    """**The harness invokes the load, so the model spends no call on it.**

    The name is outside the request's list; `acquire` is the caller's hook that
    loads a catalogued name and returns the tool.  From there the call takes the
    ordinary path — announced, timed, fitted, answered — and the tool is in the
    list the *next* request carries.
    """
    acquired: list[str] = []

    async def weather(_arguments: dict[str, Any]) -> str:
        return "sunny"

    async def acquire(name: str) -> Tool | None:
        acquired.append(name)
        return a_tool("weather", weather) if name == "weather" else None

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="weather", arguments={"city": "北京"})),
        text_turn("sunny."),
    )
    found = ToolRegistry(tools(), acquire=acquire)
    messages: list[Message] = []

    await AgentLoop(backend, found).run_turn(messages, "weather?", ListObserver())

    assert acquired == ["weather"]
    assert [m.content for m in messages if m.role == "tool"] == ["sunny"]
    assert "weather" in {spec.name for spec in backend.calls[1][1]}


async def test_a_refused_acquire_leaves_the_call_to_the_unknown_path() -> None:
    """The three sentences are unchanged; a name the hub will not load is one."""

    async def acquire(_name: str) -> Tool | None:
        return None

    async def present(_name: str) -> CatalogueAnswer:
        return CATALOGUE_PRESENT

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="weather", arguments={"city": "北京"})),
        text_turn("right."),
    )
    found = ToolRegistry(tools(), acquire=acquire, exists=present)
    messages: list[Message] = []

    await AgentLoop(backend, found).run_turn(messages, "weather?", ListObserver())

    (answer,) = [m.content for m in messages if m.role == "tool"]
    assert "in the catalogue" in (answer or "")
    assert "func_tool_load" in (answer or "")


async def test_tool_result_preview_is_truncated_but_the_model_gets_it_all() -> None:
    """The model sees the whole result; the progress stream sees a preview."""
    long_value = "x" * (PREVIEW_CHARS + 5000)
    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="calc", arguments={"e": long_value})),
        text_turn("done"),
    )
    observer = ListObserver()
    messages: list[Message] = []

    await AgentLoop(backend, registry()).run_turn(messages, "go", observer)

    finished = next(e for e in observer.events if isinstance(e, ToolCallFinished))
    assert len(finished.result_preview) == PREVIEW_CHARS + 3
    # The tool message is the error text for an invalid expression, but the
    # point stands: it is not truncated anywhere in the conversation.
    assert finished.result_chars == len(messages[2].content or "")


# --- limits and failure ------------------------------------------------------


async def test_max_iterations_cuts_off_a_runaway_loop() -> None:
    """A model that keeps calling tools produces a result, not a hang."""
    backend = FakeBackend(
        *[tool_turn(ToolCall(id=f"c{i}", name="now", arguments={})) for i in range(3)]
    )
    observer = ListObserver()
    messages: list[Message] = []

    result = await AgentLoop(backend, registry(), max_iterations=3).run_turn(
        messages, "go", observer
    )

    assert result.stop_reason == "max_iterations"
    assert result.iterations == 3
    assert len(backend.calls) == 3
    final = observer.events[-1]
    assert isinstance(final, TurnFinished)
    assert final.stop_reason == "max_iterations"
    assert messages[-1].role == "assistant", "the capped turn still ends assistant"
    assert turn_interrupted_reason(messages[-1].content) == "max_iterations"


async def test_the_step_travels_with_the_call() -> None:
    """The panel's counter is built from the event, so the loop has to send it.

    Two tool calls in two iterations, the second of which ends the turn: the pair of
    numbers shown beside a running tool (`(3/30)`) is these two fields, and
    the loop is the only thing that knows both.
    """
    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="now", arguments={})),
        tool_turn(ToolCall(id="c2", name="now", arguments={})),
        text_turn("done"),
    )
    observer = ListObserver()

    await AgentLoop(backend, registry(), max_iterations=3).run_turn([], "go", observer)

    started = [e for e in observer.events if isinstance(e, ToolCallStarted)]
    assert [(e.call_id, e.iteration, e.max_iterations) for e in started] == [
        ("c1", 1, 3),
        ("c2", 2, 3),
    ]


async def test_no_cap_runs_until_the_model_stops() -> None:
    """**`max_iterations` of 0 is no cap**, and it is the loop's default too.

    Twenty tool calls is past the sixteen an unset cap used to produce, which
    is what makes this the test of the change: a loop that still stopped at a
    number would stop here, before the model had said anything.  That it got
    as far as the text turn is itself part of the assertion — `FakeBackend`
    raises on a call it has no scripted answer for — so `stop_reason` below
    says who ended the turn, not that anything had to end it.

    Both spellings are run: the parameter's own default, and the config's
    written zero (`slife2.libs.host.config.AgentSettings.max_iterations` reads an absent key
    as the same 0).
    """
    for kwargs in ({}, {"max_iterations": 0}):
        backend = FakeBackend(
            *[
                tool_turn(ToolCall(id=f"c{i}", name="now", arguments={}))
                for i in range(20)
            ],
            text_turn("done"),
        )

        result = await AgentLoop(backend, registry(), **kwargs).run_turn([], "go")

        assert result.stop_reason == "stop"
        assert result.text == "done"
        assert result.iterations == 21
        assert len(backend.calls) == 21


async def test_a_broken_observer_cannot_end_a_turn() -> None:
    """The answer is still correct and still returned."""
    backend = FakeBackend(text_turn("hello"))
    messages: list[Message] = []

    result = await AgentLoop(backend, registry()).run_turn(
        messages, "hi", RaisingObserver()
    )

    assert result.text == "hello"
    assert messages[-1].content == "hello"


async def test_cancellation_leaves_the_history_well_formed() -> None:
    """A turn cut off mid-stream must not leave a dangling user message pair.

    The loop appends the assistant message only after the stream completes, so
    an interrupted turn leaves the list ending in `user`.  What the loop
    guarantees is that nothing half-written is in the list; what happens to that
    trailing user message is the owner's decision, and the owner is the agent
    server — which keeps it, and records it, because losing it is the failure
    the whole loop design exists to prevent.  See SDD §5.6.
    """
    backend = FakeBackend(
        text_turn(
            "slow",
            chunks=["s", "l", "o", "w"],
            delay=0.05,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
    )  # timeouts: the value this test is built around, not a budget
    messages: list[Message] = []

    task = asyncio.create_task(AgentLoop(backend, registry()).run_turn(messages, "hi"))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user"]


async def test_a_cancelled_turn_keeps_the_usage_of_the_calls_that_completed() -> None:
    """A cancellation has no result, so the bill is read off the loop.

    The turn makes one model call that answers and asks for a tool, then is cut
    off inside the second call.  The first call's tokens were spent — the whole
    reason `AgentLoop.usage` is published after each result rather than only
    returned at the end — and the next turn starts from zero rather than
    inheriting the cancelled one's bill.
    """
    started = asyncio.Event()

    async def answered(_arguments: dict[str, Any]) -> str:
        started.set()
        return "done"

    spent = Usage(prompt_tokens=11, completion_tokens=7, cache_read=5, cache_creation=2)
    backend = FakeBackend(
        ScriptedTurn(
            result=StreamChatResult(
                text="checking",
                usage=spent,
                tool_calls=(ToolCall(id="c1", name="now", arguments={}),),
                stop_reason="tool_calls",
            )
        ),
        text_turn(
            "never finished",
            delay=0.05,  # timeouts: the value this test is built around, not a budget
        ),  # timeouts: the value this test is built around, not a budget
        text_turn(
            "third",
            delay=0.05,  # timeouts: the value this test is built around, not a budget
        ),  # timeouts: the value this test is built around, not a budget
    )
    loop = AgentLoop(backend, ToolRegistry([a_tool("now", answered)]))
    messages: list[Message] = []

    interrupted = asyncio.create_task(loop.run_turn(messages, "one"))
    # The first call has answered and its tool has run; the cancellation lands
    # inside the second call's stream.
    await started.wait()
    interrupted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await interrupted

    assert loop.usage == spent
    assert loop.last_usage == spent

    interrupted = asyncio.create_task(loop.run_turn(messages, "two"))
    await asyncio.sleep(0.01)
    interrupted.cancel()
    with pytest.raises(asyncio.CancelledError):
        await interrupted

    assert loop.usage == Usage(), "a new turn starts its own bill"
    assert loop.last_usage == Usage()


async def test_an_interrupted_batch_keeps_the_answers_it_already_had() -> None:
    """A batch cut short is completed, not dropped.

    A call that answered has done something no later request can reconstruct,
    so its answer is kept; the calls that never answered say so.  The assistant
    message is appended with a full set of results, which is what makes the
    list well formed *and* lets the next turn resume from the work that was
    done.  The synthetic sentence is the one a rebuilt list uses for an orphan
    (`slife2.libs.turn.context.consistent`), so the live list and a rebuilt one
    describe the interruption the same way.
    """
    started = asyncio.Event()

    async def first(_arguments: dict[str, Any]) -> str:
        return "the first answer"

    async def second(_arguments: dict[str, Any]) -> str:
        started.set()
        await asyncio.Event().wait()  # cancelled by the turn, never returns
        return "never arrives"

    calls = (
        ToolCall(id="c1", name="first", arguments={}),
        ToolCall(id="c2", name="second", arguments={}),
    )
    backend = FakeBackend(tool_turn(*calls))
    loop = AgentLoop(
        backend,
        ToolRegistry([a_tool("first", first), a_tool("second", second)]),
    )
    messages: list[Message] = []

    task = asyncio.create_task(loop.run_turn(messages, "go"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user", "assistant", "tool", "tool"]
    assert [call.id for call in messages[1].tool_calls] == ["c1", "c2"]
    assert [m.tool_call_id for m in messages[2:]] == ["c1", "c2"]
    assert [m.content for m in messages[2:]] == ["the first answer", INTERRUPTED]


async def test_an_interruption_in_the_fit_keeps_the_result_it_had() -> None:
    """The result was in hand before the fit was cut, so it is not a lie.

    `_fit` is an await, so an interruption can land after the tool answered and
    before the windowed copy was chosen.  The answer goes in unfitted rather
    than being replaced by `INTERRUPTED`: the tool did produce it, and a size
    decision is not a fact about whether the call ran.
    """
    started = asyncio.Event()

    async def fit(_call, _text) -> str:
        started.set()
        await asyncio.Event().wait()  # cancelled by the turn, never returns
        return "never chosen"

    async def answer(_arguments: dict[str, Any]) -> str:
        return "the real answer"

    backend = FakeBackend(tool_turn(ToolCall(id="c1", name="tool", arguments={})))
    loop = AgentLoop(backend, ToolRegistry([a_tool("tool", answer)]), compress=fit)
    messages: list[Message] = []

    task = asyncio.create_task(loop.run_turn(messages, "go"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user", "assistant", "tool"]
    assert messages[-1].content == "the real answer"


async def test_an_interrupted_cut_in_keeps_the_channel_of_the_message_it_took() -> None:
    """A message folded just before the interruption is still a cut-in.

    The batch's cancel path completes the pair with the answer the call had
    returned — and when that answer is a message's own words, the channel has
    to ride it exactly as the success path writes it: a rebuilt transcript
    draws the line from this field, and without it the line wears the window's
    bubble (`slife2.tui.restore`), as though the person had typed it there.
    """
    taken: list[str] = []
    committed: list[bool] = []
    started = asyncio.Event()

    async def check_new_input(_arguments: dict[str, Any]) -> str:
        taken.append("one")
        return "the message that arrived mid-turn"

    async def fit(_call, _text) -> str:
        started.set()
        await asyncio.Event().wait()  # cancelled by the turn, never returns
        return "never chosen"

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="_check_new_input", arguments={}))
    )
    loop = AgentLoop(
        backend,
        ToolRegistry([*tools(), a_tool("_check_new_input", check_new_input)]),
        compress=fit,
    )
    messages: list[Message] = []

    task = asyncio.create_task(
        loop.run_turn(
            messages,
            "go",
            folded=lambda: ("wechat", "submission-9"),
            folded_commit=committed.append,
            injected=lambda: len(taken),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user", "assistant", "tool"]
    assert messages[-1].content == "the message that arrived mid-turn"
    assert messages[-1].channel == "wechat", "the rebuilt line needs the bubble"
    assert committed == [1], "the completed pair is a delivery"


async def test_an_interrupted_cut_in_that_never_answered_is_not_a_delivery() -> None:
    """**A take whose words were never written stays owed its own turn.**

    The call took the message and was cut before it answered, so the batch
    writes `INTERRUPTED` instead of the person's words.  Crediting the take
    would answer its parked sender "delivered, no text" and the message would
    be in neither the inbox nor the conversation.  It is committed as zero
    written takes, and the `INTERRUPTED` line wears no bubble: the person's
    message will run its own turn and draw itself there.
    """
    taken: list[str] = []
    committed: list[int] = []
    started = asyncio.Event()

    async def check_new_input(_arguments: dict[str, Any]) -> str:
        taken.append("one")
        started.set()
        await asyncio.Event().wait()  # cancelled by the turn, never returns
        return "never arrives"

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="_check_new_input", arguments={}))
    )
    loop = AgentLoop(
        backend,
        ToolRegistry([*tools(), a_tool("_check_new_input", check_new_input)]),
    )
    messages: list[Message] = []

    task = asyncio.create_task(
        loop.run_turn(
            messages,
            "go",
            folded=lambda: ("wechat", "submission-9"),
            folded_commit=committed.append,
            injected=lambda: len(taken),
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user", "assistant", "tool"]
    assert messages[-1].content == INTERRUPTED
    assert messages[-1].channel == "", "the harness line is not the person's bubble"
    assert committed == [0], "a wordless take is not committed as delivered"


async def test_an_interruption_in_the_closing_event_keeps_the_answer() -> None:
    """The tool has returned before the event is emitted, so its answer stands.

    `ToolCallFinished` is an await.  A cancellation landing in it used to lose
    the pair the call had already produced: the batch was completed with
    `INTERRUPTED`, so the model read that a tool which ran never answered — and
    a resume could run its side effect a second time.
    """

    async def answer(_arguments: dict[str, Any]) -> str:
        return "the work's answer"

    backend = FakeBackend(tool_turn(ToolCall(id="c1", name="tool", arguments={})))
    loop = AgentLoop(backend, ToolRegistry([a_tool("tool", answer)]))
    messages: list[Message] = []
    holder: list[asyncio.Task[Any]] = []

    class Cancelling:
        async def on_event(self, event: object) -> None:
            if isinstance(event, ToolCallFinished):
                holder[0].cancel()
                await asyncio.sleep(0)  # deliver the cancel inside the emit

    task = asyncio.create_task(loop.run_turn(messages, "go", Cancelling()))
    holder.append(task)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user", "assistant", "tool"]
    assert messages[-1].content == "the work's answer"


async def test_an_interruption_in_the_usage_report_keeps_the_model_s_request() -> None:
    """The call completed before the report, so its request is not lost.

    `UsageReported` is an await between a completed call and the batch that
    writes it down.  A cancellation landing in it — the report is emitted
    through an observer whose `on_event` awaits — completes the batch with
    `INTERRUPTED` rather than leaving the model's request unwritten: none of
    the calls ran, and the sentence is what promises no result is coming.  It
    is the same repair the batch loop makes for a cancellation inside a batch.
    """

    async def answer(_arguments: dict[str, Any]) -> str:
        return "never asked"

    backend = FakeBackend(tool_turn(ToolCall(id="c1", name="tool", arguments={})))
    loop = AgentLoop(backend, ToolRegistry([a_tool("tool", answer)]))
    messages: list[Message] = []
    holder: list[asyncio.Task[Any]] = []

    class Cancelling:
        async def on_event(self, event: object) -> None:
            if isinstance(event, UsageReported):
                holder[0].cancel()
                await asyncio.sleep(0)  # deliver the cancel inside the emit

    task = asyncio.create_task(loop.run_turn(messages, "go", Cancelling()))
    holder.append(task)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [m.role for m in messages] == ["user", "assistant", "tool"]
    assert messages[-1].content == INTERRUPTED


async def test_observer_receives_deltas_in_order() -> None:
    backend = FakeBackend(text_turn("abc", chunks=["a", "b", "c"]))
    observer = ListObserver()

    await AgentLoop(backend, registry()).run_turn([], "hi", observer)

    assert [e.text for e in observer.events if isinstance(e, TextDelta)] == [
        "a",
        "b",
        "c",
    ]


async def test_each_model_call_reports_the_size_it_left() -> None:
    """**The bar follows the conversation per call, not per turn.**

    A turn that calls a tool makes several model calls, and the context grows
    with each.  Waiting for `TurnFinished` held the previous turn's figure for
    the whole run — on a long tool loop, minutes of a bar describing a
    conversation nobody is in any more.  Each report is that call's own usage,
    never the running bill, and it arrives after the call's answer and before
    the tool it asked for runs.
    """
    first = Usage(prompt_tokens=10, completion_tokens=2)
    second = Usage(prompt_tokens=20, completion_tokens=3)
    backend = FakeBackend(
        ScriptedTurn(
            result=StreamChatResult(
                text="checking",
                usage=first,
                tool_calls=(ToolCall(id="c1", name="now", arguments={}),),
                stop_reason="tool_calls",
            )
        ),
        ScriptedTurn(result=StreamChatResult(text="done", usage=second)),
    )
    observer = ListObserver()

    await AgentLoop(backend, registry()).run_turn([], "go", observer)

    reports = [e for e in observer.events if isinstance(e, UsageReported)]
    assert [report.last_usage for report in reports] == [first, second]
    assert [k for k in observer.kinds() if k != "TextDelta"] == [
        "UsageReported",
        "ToolCallStarted",
        "ToolCallFinished",
        "UsageReported",
        "TurnFinished",
    ]


async def test_usage_accumulates_across_steps() -> None:
    backend = FakeBackend(
        ScriptedTurn(
            result=StreamChatResult(
                tool_calls=(ToolCall(id="c1", name="now", arguments={}),),
                usage=Usage(prompt_tokens=10, completion_tokens=2),
                stop_reason="tool_calls",
            )
        ),
        ScriptedTurn(
            result=StreamChatResult(
                text="done", usage=Usage(prompt_tokens=20, completion_tokens=3)
            )
        ),
    )

    result = await AgentLoop(backend, registry()).run_turn([], "go")

    assert result.usage.prompt_tokens == 30
    assert result.usage.completion_tokens == 5


async def test_tool_specs_are_advertised_to_the_model() -> None:
    backend = FakeBackend(text_turn("hi"))
    await AgentLoop(backend, registry()).run_turn([], "hi")
    _, tools = backend.calls[0]
    assert {t.name for t in tools} == {"now", "calc"}


async def test_the_tool_list_is_asked_for_before_every_model_call() -> None:
    """Not once per turn — once per call, so a change lands mid-turn.

    A turn that takes several iterations makes several requests to the model, and
    each carries its own tool list.  Asking once per turn would leave the
    second call advertising a tool the first call's answer had just removed.
    """
    asked = 0

    async def growing() -> ToolRegistry:
        nonlocal asked
        asked += 1
        late = (
            [a_tool("late", lambda arguments: asyncio.sleep(0, result="ok"))]
            if asked > 1
            else []
        )
        return ToolRegistry([*tools(), *late])

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="now", arguments={})), text_turn("done")
    )
    loop = AgentLoop(backend, await growing(), refresh=growing)

    await loop.run_turn([], "go")

    assert asked == 3, "once when it was built, then once per model call"
    assert [sorted(spec.name for spec in sent) for _, sent in backend.calls] == [
        ["calc", "late", "now"],
        ["calc", "late", "now"],
    ]


async def test_the_seed_list_is_the_loops_own_until_it_is_refreshed() -> None:
    """No refresh given, nothing is asked for: an injected backend's registry
    stands, which is what keeps the loop runnable without a hub at all."""
    backend = FakeBackend(text_turn("hi"))
    await AgentLoop(backend, registry()).run_turn([], "hi")
    _, tools = backend.calls[0]
    assert {t.name for t in tools} == {"now", "calc"}


async def test_a_refresh_that_fails_ends_the_turn() -> None:
    """Deliberately not swallowed.

    A model called with the previous iteration's tool list is a silently wrong
    request; a turn that fails is a visible one.  See
    `slife2.libs.plugin.protocol.open_server`.
    """

    async def broken() -> ToolRegistry:
        raise ConnectionError("the toolhub is gone")

    backend = FakeBackend(text_turn("hi"))
    with pytest.raises(ConnectionError):
        await AgentLoop(backend, registry(), refresh=broken).run_turn([], "hi")


async def test_tool_call_started_precedes_finished() -> None:
    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="now", arguments={})), text_turn("done")
    )
    observer = ListObserver()

    await AgentLoop(backend, registry()).run_turn([], "go", observer)

    kinds = observer.kinds()
    started, finished = kinds.index("ToolCallStarted"), kinds.index("ToolCallFinished")
    assert started < finished
    event = observer.events[started]
    assert isinstance(event, ToolCallStarted)
    assert (event.call_id, event.name) == ("c1", "now")


async def test_cancelling_a_finished_background_call_keeps_its_result() -> None:
    """`check_async` is not the only door onto a finished task's answer.

    A background call the loop started keeps its result whenever the hand-back
    did not provably land (`Task.delivered`/`result`), and `cancel_async` reaches
    that very state whenever it is called *after* the work is over.  Answering
    the state alone and popping the task would throw that result away — the one
    copy of an answer nobody can ask for a second time — which is `SDD
    SDD §7.7's "the alternative to returning it is losing it", and losing it in
    silence is the worse of the two.  So the answer carries it, exactly as
    `check_async` would have: `status` says the call was already over (and so
    that *this* call cancelled nothing), and `result` is the answer itself.
    """
    finished = asyncio.Event()

    async def read_policy(_arguments: dict[str, Any]) -> tuple[str, bool]:
        finished.set()
        return "the retry policy is three tries", True

    # No `deliver`, so the hand-back never lands and the task keeps its answer —
    # the state this is about, and the one a late `cancel_async` meets.
    task_id = async_tasks.schedule(
        read_policy({}), call_id="call-2", tool="read_policy"
    )
    await asyncio.wait_for(
        finished.wait(),
        timeout=1.0,  # timeouts: the value this test is built around, not a budget
    )
    # `finished` is set from *inside* the coroutine, so the task is only half
    # done: `_runner` still has to record the result.  Wait for the registry's
    # own task to stop, rather than racing it with a sleep.
    for _ in range(100):
        if async_tasks._tasks[task_id].handle.done():
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("the background call never finished")

    reply = await cancel_async({"task_id": task_id})

    assert reply["status"] == async_tasks.FINISHED, "already over: cancelled nothing"
    assert reply["result"] == "the retry policy is three tries", (
        "the undelivered result was dropped"
    )


async def test_a_tool_results_media_is_handed_to_the_loops_media_callback() -> None:
    """A media-bearing result stays text on the wire and gains parts via its callback.

    The loop knows nothing about conversations or models: it hands the media
    descriptors and the live message list to the server's handler and appends
    the handler's note to the tool result so the model reads what happened.
    """
    media = (attachments.media_item("image", "image/png", "aGk="),)

    async def shot(_arguments: dict[str, Any]) -> ToolAnswer:
        return ToolAnswer(
            "taken\n[ImageContent: image/png, 4 characters]", True, media=media
        )

    seen: list[tuple[ToolCall, tuple[dict[str, Any], ...]]] = []

    async def attach(call, items, messages) -> str:
        seen.append((call, items))
        return attachments.attach_media(
            messages,
            items,
            accepted={"image": True, "audio": False, "document": False},
            model="vision-model",
        )

    backend = FakeBackend(
        tool_turn(ToolCall(id="c1", name="shot", arguments={})),
        text_turn("I see the shot."),
    )
    messages: list[Message] = []
    loop = AgentLoop(backend, ToolRegistry([a_tool("shot", shot)]), media=attach)

    await loop.run_turn(messages, "take a screenshot")

    assert [call.id for call, _items in seen] == ["c1"]
    assert seen[0][1] == media
    assert messages[0].role == "user"
    assert any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for part in messages[0].content
    )
    tool_result = next(message for message in messages if message.role == "tool")
    assert isinstance(tool_result.content, str)
    assert "image attached: image/png" in tool_result.content
