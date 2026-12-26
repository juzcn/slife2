"""The turn runtime: the middle both turn-running servers are built on.

Everything is driven by doubles at the runtime's two protocol seams — the
context store's `call_tool`, and `open_server`/`open_backend` — so the claims
are about how an answer is read and how the caches are keyed, not about a live
daemon.  The two plugin suites are the behaviour's gate; these pin the rules
that moved into the library.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import FakeBackend, text_turn

from slife2.clients.model import MCPBackend
from slife2.libs.host.config import (
    CONTEXT_SERVER_NAME,
    TOOLHUB_SERVER_NAME,
    default_config,
)
from slife2.libs.live_context.contract import (
    AgentContext,
    HelperArguments,
    measured_tokens,
)
from slife2.libs.live_context.kinds.dual_granularity import DUAL_GRANULARITY
from slife2.libs.live_context.kinds.dual_granularity.compact import report
from slife2.libs.live_context.kinds.dual_granularity.compact import view as compact_view
from slife2.libs.live_context.kinds.dual_granularity.runtime import (
    DualLiveState,
    DualRuntime,
)
from slife2.libs.live_context.kinds.dual_granularity.tools import (
    CONTEXT_COMPACT_HELPER,
    CONTEXT_REBUILD_HELPER,
)
from slife2.libs.live_context.registry import kind_runtime
from slife2.libs.plugin.protocol import UnreadableAnswer, unreadable
from slife2.libs.turn.context import context_usage
from slife2.libs.turn.messages import Message, ToolCall, Usage
from slife2.libs.turn.runtime import ModelRef, TurnRuntime
from slife2.libs.turn.tokens import estimate_turn_tokens
from slife2.libs.turn.tools import ToolRegistry

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

IDENTITY = ("jack", "")
REF = ModelRef(
    "deepseek/deepseek-flash",
    "deepseek",
    "openai-completions",
    "deepseek-flash",
)


class Store:
    """A context plugin answering by tool name, and remembering what it asked."""

    def __init__(self, **answers: Any) -> None:
        self.answers = answers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        return SimpleNamespace(data=self.answers[name])


class Hub:
    """A toolhub whose one answer is fixed, counted by call."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.calls = 0

    async def call_tool(
        self, name: str, arguments: dict[str, Any], **kwargs: Any
    ) -> Any:
        self.calls += 1
        return SimpleNamespace(data=self.answer)


def wired(store: Store) -> TurnRuntime:
    return TurnRuntime(default_config(), context_client=store)


def dual() -> DualRuntime:
    return kind_runtime(DUAL_GRANULARITY)  # type: ignore[return-value]


def context(
    transport: Any,
    *,
    messages: list[Message] | None = None,
    state: DualLiveState | None = None,
    model: str = REF.reference,
    prompt_window: int = 0,
    context_tokens: int = 0,
    live: Any = None,
    policy: Any = DUAL_GRANULARITY,
) -> AgentContext:
    """The agent context one dual runtime call is handed."""
    return AgentContext(
        identity=IDENTITY,
        policy=policy,
        state=DualLiveState() if state is None else state,
        messages=list(messages or []),
        model=model,
        prompt_window=prompt_window,
        context_tokens=context_tokens,
        live=live,
        transport=transport,
        logger=logging.getLogger("tests.test_turn_runtime"),
    )


# ── restore ──────────────────────────────────────────────────────────────────


async def test_restore_reports_the_conversation_and_its_size() -> None:
    """The answer's two halves, the count they cover, and the bar's figure."""
    head = Message(role="system", content="you are jack")
    store = Store(
        restore={
            "messages": [
                {"role": "system", "content": "you are jack"},
                {"role": "user", "content": "hello"},
            ],
            "turn_ids": [7],
            "turns": [{"turn_id": 7, "context_tokens": 1200}],
        }
    )

    restored = await dual().restore(wired(store), IDENTITY, [head])

    assert [message.role for message in restored.messages] == ["system", "user"]
    assert restored.state.turn_ids == [7]
    assert [message.role for message in restored.messages] == ["system", "user"]
    assert restored.context_tokens == 1200
    assert store.calls == [
        (
            "restore",
            {
                "agent": "jack",
                "subagent": "",
                "messages": [head.to_wire()],
            },
        )
    ]


@pytest.mark.parametrize(
    ("answer", "sentence"),
    [
        ({"turn_ids": [], "turns": []}, "message list"),
        ({"messages": [], "turns": []}, "turn-id list"),
        ({"messages": [], "turn_ids": []}, "stored turns"),
    ],
)
async def test_restore_refuses_an_answer_it_cannot_read(
    answer: dict[str, Any], sentence: str
) -> None:
    """Every half of one answer is read strictly, and in the asserted order.

    `messages` and `turn_ids` are one context; `turns` is part of the same
    shape, written even when empty.  Reading a missing half as absent would
    make a store from another build indistinguishable from a decision.
    """
    with pytest.raises(UnreadableAnswer, match=sentence):
        await dual().restore(wired(Store(restore=answer)), IDENTITY, [])


@pytest.mark.parametrize("turn_ids", [[True], ["7"], [3.9], [None]])
async def test_restore_refuses_a_turn_id_that_is_not_one(
    turn_ids: list[Any],
) -> None:
    """A damaged id is not a turn, and it is refused before anything is adopted.

    `True` is an `int` to `isinstance` and names turn 1; `int("7")` and
    `int(3.9)` coerce rather than complain; `None` used to raise `TypeError`
    out of the restore.  Each is a store answer this build did not write, and
    an id that got in would be written back into the live-context list by the
    next publishing rebuild — the same rule `Recorder.remember_turn` and
    `context_compact_helper` keep for the ids they read.
    """
    store = Store(restore={"messages": [], "turn_ids": turn_ids, "turns": []})
    with pytest.raises(UnreadableAnswer, match="turn-id list"):
        await dual().restore(wired(store), IDENTITY, [])


@pytest.mark.parametrize(
    "messages", [["not a message"], [{"role": "user", "content": "x"}, 7]]
)
async def test_restore_refuses_a_message_that_is_not_a_mapping(
    messages: list[Any],
) -> None:
    """A list of something else is not a short conversation.

    `Message.from_wire` reads a mapping; a string or a number in its place
    raised `AttributeError` out of the restore — an internal error where the
    sentence naming the build mismatch belongs.
    """
    store = Store(restore={"messages": messages, "turn_ids": [], "turns": []})
    with pytest.raises(UnreadableAnswer, match="message list"):
        await dual().restore(wired(store), IDENTITY, [])


@pytest.mark.parametrize(
    "turns",
    [
        [],
        [{"turn_id": 1}],
        [{"turn_id": 1, "context_tokens": "big"}],
        [{"turn_id": 1, "context_tokens": True}],
        ["not a row"],
    ],
)
async def test_restore_reads_an_unmeasurable_size_as_zero(
    turns: list[Any],
) -> None:
    """A display fact is not a reason to fail a restore."""
    store = Store(restore={"messages": [], "turn_ids": [], "turns": turns})
    assert (await dual().restore(wired(store), IDENTITY, [])).context_tokens == 0


@pytest.mark.parametrize(
    ("field", "damaged"),
    [("missing", [404]), ("unreadable", [7])],
)
async def test_restore_refuses_a_damaged_context(
    field: str, damaged: list[int]
) -> None:
    """**A conversation is not built on a hole.**

    The store reports a live-context id with no row, or a turn whose body cannot
    be read, rather than dropping it or reading it as empty.  The live context
    refuses to run on either; the ids and the repair are the sentence.
    """
    store = Store(
        restore={
            "messages": [],
            "turn_ids": [],
            "turns": [],
            field: damaged,
        }
    )
    with pytest.raises(RuntimeError, match="cannot be restored") as raised:
        await dual().restore(wired(store), IDENTITY, [])

    assert str(damaged[0]) in str(raised.value)
    assert "repair the turn store" in str(raised.value)


@pytest.mark.parametrize("damage", ["not a list", 7])
async def test_restore_refuses_a_damage_report_it_cannot_read(damage: Any) -> None:
    """The damage half of the answer is read strictly too: a shape this build
    cannot read is a store from another build, not "no damage"."""
    store = Store(
        restore={
            "messages": [],
            "turn_ids": [],
            "turns": [],
            "missing": damage,
        }
    )
    with pytest.raises(UnreadableAnswer, match="damage"):
        await dual().restore(wired(store), IDENTITY, [])


# ── rebuild ──────────────────────────────────────────────────────────────────


async def test_rebuild_carries_the_running_turn_and_reports_the_decision() -> None:
    """`carried` is the running turn's messages from its opening user message on.

    A rebuild triggered by the user's message at the first boundary carries
    that message alone; one the agent triggers mid-turn carries the opening and
    everything appended since — the same rule.  The store rebuilds from its
    snapshot and re-appends that tail verbatim; the returned `covered` counts
    the rebuilt list before it.
    """
    store = Store(
        rebuild={
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "kept"},
                {"role": "assistant", "content": "answer"},
            ],
            "turn_ids": [7, 8],
            "changed": True,
            "kept": 2,
            "in_hand": 2,
            "outside": 1,
            "recalled": 1,
            "keep_in_hand": 2,
            "recalled_pool": 1,
            "rerank": "unavailable",
            "screen": "failed",
            "decision": "",
            "reason": "",
        }
    )
    messages = [
        Message(role="system", content="sys"),
        Message(role="user", content="old"),
        Message(role="assistant", content="old answer"),
        Message(role="user", content="now"),
    ]

    rebuilt = await dual().rebuild(
        context(
            wired(store),
            messages=messages,
            state=DualLiveState(turn_ids=[7, 8]),
            context_tokens=1234,
            prompt_window=8192,
        )
    )

    assert rebuilt.covered == 2, "three rebuilt messages minus the carried user"
    assert rebuilt.state.turn_ids == [7, 8]
    assert (
        rebuilt.changed,
        rebuilt.kept,
        rebuilt.in_hand,
        rebuilt.outside,
        rebuilt.recalled,
    ) == (True, 2, 2, 1, 1)
    assert (rebuilt.keep_in_hand, rebuilt.recalled_pool) == (2, 1)
    assert (rebuilt.rerank, rebuilt.screen, rebuilt.decision) == (
        "unavailable",
        "failed",
        "",
    )
    name, arguments = store.calls[0]
    assert name == "rebuild"
    assert arguments == {
        "agent": "jack",
        "subagent": "",
        "messages": [message.to_wire() for message in messages],
        "state": {"kind": "dual_granularity", "state": {"turn_ids": [7, 8]}},
        "model": REF.reference,
        "carried": 1,
        "publish": True,
        "context_tokens": 1234,
        "prompt_window": 8192,
        "selection": None,
    }


async def test_rebuild_carries_the_live_ids_and_channels_back_unchanged() -> None:
    """**The hop's two derived fields survive the no-op echo.**

    `_mid` is the id a compaction names and `channel` is the bubble a folded
    cut-in draws; neither is stored and neither goes to a provider, so both are
    added to the rebuild's messages explicitly and `Message.from_wire` reads
    them back.  A hop that dropped them left the live list with no historical
    ids — a compaction could not name a saved turn — and with a cut-in's
    channel gone from the row that was next written.
    """
    echoed = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello", "_mid": "7.0"},
        {
            "role": "tool",
            "content": "cut in",
            "tool_call_id": "c1",
            "channel": "tui",
            "_mid": "7.1",
        },
    ]
    store = Store(
        rebuild={
            "messages": echoed,
            "turn_ids": [7],
            "changed": False,
            "kept": 1,
            "in_hand": 1,
            "outside": 0,
            "recalled": 0,
            "keep_in_hand": 0,
            "recalled_pool": 0,
            "rerank": "",
            "decision": "",
            "reason": "",
        }
    )
    messages = [
        Message(role="system", content="sys"),
        Message(role="user", content="hello", mid="7.0"),
        Message(
            role="tool",
            content="cut in",
            tool_call_id="c1",
            channel="tui",
            mid="7.1",
        ),
    ]

    ctx = context(wired(store), messages=messages, state=DualLiveState(turn_ids=[7]))
    ctx.publish = False
    rebuilt = await dual().rebuild(ctx)

    _name, arguments = store.calls[0]
    sent = arguments["messages"]
    assert sent[1]["_mid"] == "7.0"
    assert sent[2]["channel"] == "tui", "the record's display metadata"
    assert sent[2]["_mid"] == "7.1"
    assert [message.mid for message in rebuilt.messages] == ["", "7.0", "7.1"]
    assert rebuilt.messages[2].channel == "tui"


async def test_a_private_rebuild_asks_for_no_write_and_adopts_its_own_answer() -> None:
    """An agent task decides on a clone: it publishes nothing.

    `publish=False` is the task's pre-turn work.  It asks the same question and
    reads the same answer, but the conversation's live-context list is not the
    task's to move.
    """
    store = Store(
        rebuild={
            "messages": [{"role": "system", "content": "sys"}],
            "turn_ids": [],
            "changed": True,
            "kept": 0,
            "in_hand": 0,
            "outside": 0,
            "recalled": 0,
            "keep_in_hand": 0,
            "recalled_pool": 0,
            "rerank": "",
            "decision": "",
            "reason": "",
        }
    )

    ctx = context(
        wired(store),
        messages=[Message(role="system", content="sys")],
        state=DualLiveState(turn_ids=[]),
    )
    ctx.publish = False
    rebuilt = await dual().rebuild(ctx)

    name, arguments = store.calls[0]
    assert name == "rebuild"
    assert arguments["publish"] is False
    assert rebuilt.state.turn_ids == [], "the task adopts the clone's own decision"


@pytest.mark.parametrize(
    ("answer", "sentence"),
    [
        (
            {
                "turn_ids": [],
                "changed": True,
                "kept": 0,
                "in_hand": 0,
                "outside": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
                "rerank": "",
                "decision": "",
            },
            "message list",
        ),
        (
            {
                "messages": [],
                "changed": True,
                "kept": 0,
                "in_hand": 0,
                "outside": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
                "rerank": "",
                "decision": "",
            },
            "turn-id list",
        ),
        (
            {"messages": [], "turn_ids": [], "changed": True},
            "counts",
        ),
        (
            {
                "messages": [],
                "turn_ids": [],
                "changed": True,
                "kept": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
                "rerank": "",
                "decision": "",
            },
            "counts",
        ),
        (
            {
                "messages": [],
                "turn_ids": [],
                "changed": True,
                "kept": 0,
                "in_hand": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
                "rerank": "",
                "decision": "",
            },
            "counts",
        ),
        (
            {
                "messages": [],
                "turn_ids": [],
                "changed": True,
                "kept": 0,
                "in_hand": 0,
                "outside": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
            },
            "rerank status",
        ),
        (
            {
                "messages": [],
                "turn_ids": [],
                "changed": True,
                "kept": 0,
                "in_hand": 0,
                "outside": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
                "rerank": "",
            },
            "decision's status",
        ),
        (
            {
                "messages": [],
                "turn_ids": [],
                "changed": True,
                "kept": 0,
                "in_hand": 0,
                "outside": 0,
                "recalled": 0,
                "keep_in_hand": 0,
                "recalled_pool": 0,
                "rerank": "",
                "decision": "",
                "reason": "",
                "screen": 5,
            },
            "screen's status",
        ),
    ],
)
async def test_rebuild_refuses_an_answer_it_cannot_read(
    answer: dict[str, Any], sentence: str
) -> None:
    """A reply missing the counts is not a rebuild of zero of each."""
    with pytest.raises(UnreadableAnswer, match=sentence):
        await dual().rebuild(context(wired(Store(rebuild=answer))))


@pytest.mark.parametrize("turn_ids", [[True], ["8"], [3.9]])
async def test_rebuild_refuses_a_turn_id_that_is_not_one(
    turn_ids: list[Any],
) -> None:
    """The rebuilt list is an id list too, and read the same way as a restore's."""
    answer = {
        "messages": [],
        "turn_ids": turn_ids,
        "changed": True,
        "kept": 0,
        "in_hand": 0,
        "outside": 0,
        "recalled": 0,
        "keep_in_hand": 0,
        "recalled_pool": 0,
        "rerank": "",
        "decision": "",
    }
    with pytest.raises(UnreadableAnswer, match="turn-id list"):
        await dual().rebuild(context(wired(Store(rebuild=answer))))


@pytest.mark.parametrize(("kept", "recalled"), [(True, 0), ("2", 1), (0, 2.0)])
async def test_rebuild_refuses_counts_that_are_not_ints(
    kept: Any, recalled: Any
) -> None:
    """A count is the note's whole content; a coercion is a figure nobody gave.

    `True` would draw `kept 1`, a numeric string would read as the number it
    spells, and a float is not a count of turns — the store writes ints, so
    anything else is another build speaking.
    """
    answer = {
        "messages": [],
        "turn_ids": [],
        "changed": True,
        "kept": kept,
        "in_hand": 0,
        "outside": 0,
        "recalled": recalled,
        "keep_in_hand": 0,
        "recalled_pool": 0,
        "rerank": "",
        "decision": "",
    }
    with pytest.raises(UnreadableAnswer, match="counts"):
        await dual().rebuild(context(wired(Store(rebuild=answer))))


async def test_a_malformed_rebuild_leaves_the_callers_list_alone() -> None:
    """Everything is read before anything is adopted.

    The store may have replaced its list, but this turn did not take the
    answer: the list the caller holds is still the list it held.  The store's
    list is what a restart replays; until then, this loop and the store may
    disagree about a decision this build could not read.
    """
    store = Store(
        rebuild={
            "messages": [{"role": "user", "content": "other"}],
            "turn_ids": [1],
            "changed": True,
        }
    )
    messages = [Message(role="system", content="sys")]

    with pytest.raises(UnreadableAnswer, match="counts"):
        await dual().rebuild(context(wired(store), messages=messages))

    assert messages == [Message(role="system", content="sys")]


# ── the live compaction ──────────────────────────────────────────────────────


def a_view() -> list[Message]:
    """A saved turn with one tool exchange in its middle, then the turn running.

    An exchange is the historical message compaction may drop: the turn's
    opening user message and its closing assistant reply are fixed, so a
    droppable historical message has to lie between them.
    """
    return [
        Message(role="system", content="sys"),
        Message(role="user", content="old question", mid="6.0"),
        Message(
            role="assistant",
            content=None,
            thinking="old reasoning",
            tool_calls=[ToolCall(id="c1", name="fake__echo")],
            mid="6.1",
        ),
        Message(role="tool", content="old result", tool_call_id="c1", mid="6.2"),
        Message(role="assistant", content="old answer", mid="6.3"),
        Message(role="user", content="now"),
        Message(role="assistant", content="still here"),
    ]


async def test_a_model_selection_is_read_by_the_selector_parser() -> None:
    """The model's own call and the selector's answer are one shape, one read."""
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(Store()), messages=a_view(), state=state, prompt_window=8192),
        selection=["6.1", "6.2"],
    )

    assert (result.dropped, result.refused) == (2, "")
    assert state.hidden == {"6.1", "6.2"}


async def test_a_compaction_reports_the_view_it_leaves() -> None:
    """**The report's figure is estimated after the hiding.**  A compaction
    changes what the next request carries and no model call has measured that
    list; the estimate is over the projection the model will be sent, so the
    dropped message is not in it and the annotations are."""
    messages = [
        Message(role="system", content="sys"),
        Message(role="user", content="old question", mid="6.0"),
        Message(
            role="assistant",
            content=None,
            thinking="spent " * 500,
            tool_calls=[ToolCall(id="c1", name="fake__echo")],
            mid="6.1",
        ),
        Message(role="tool", content="old result", tool_call_id="c1", mid="6.2"),
        Message(role="assistant", content="old answer", mid="6.3"),
        Message(role="user", content="now"),
    ]
    state = DualLiveState()
    before = estimate_turn_tokens([message.to_record() for message in messages])

    result = await dual().apply_compaction(
        context(
            wired(Store()),
            messages=messages,
            state=state,
            context_tokens=600,
            prompt_window=8192,
        ),
        selection=["6.1", "6.2"],
    )

    assert result.dropped == 2
    after = estimate_turn_tokens(
        [message.to_record() for message in compact_view(messages, state.hidden)]
    )
    assert after < before, "the dropped message is not in the estimate"
    assert result.tokens == context_usage(after, 8192)[0]
    assert report(result).endswith(f"Estimated message tokens ~{result.tokens}.")


def an_exchange_view() -> list[Message]:
    """A turn with two tool exchanges, both whole and addressable."""
    return [
        Message(role="system", content="sys"),
        Message(role="user", content="now"),
        Message(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="c1", name="fake__echo")],
            mid="cur.1",
        ),
        Message(role="tool", content="first", tool_call_id="c1", mid="cur.2"),
        Message(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="c2", name="fake__echo")],
            mid="cur.3",
        ),
        Message(role="tool", content="second", tool_call_id="c2", mid="cur.4"),
    ]


async def test_a_half_named_exchange_stays_while_the_rest_is_applied() -> None:
    """**The pair is the unit of legality, not the selection.**

    A selection that names one member of an exchange keeps that exchange whole;
    the other ids the model named are still applied.  Refusing the whole answer
    would let one missed member discard every valid drop beside it.
    """
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(Store()), messages=an_exchange_view(), state=state, prompt_window=8192),
        selection=["cur.1", "cur.2", "cur.3"],
    )

    assert (result.dropped, result.refused) == (2, "")
    assert result.held == [["cur.3", "cur.4"]]
    assert state.hidden == {"cur.1", "cur.2"}


async def test_a_half_named_exchange_alone_drops_nothing() -> None:
    """The old refusal's case: only one member is named, so nothing moves."""
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(Store()), messages=an_exchange_view(), state=state, prompt_window=8192),
        selection=["cur.3"],
    )

    assert (result.dropped, result.refused) == (0, "")
    assert result.held == [["cur.3", "cur.4"]]
    assert state.hidden == set()


async def test_a_selection_naming_an_id_the_view_does_not_offer_is_refused() -> None:
    """Filtering would apply half a selection; the whole answer is refused.

    A fixed message and an id no build wrote are ids the view did not offer; the
    caller turns the refusal into a tool error for the model's own call.
    """
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(Store()), messages=a_view(), state=state, prompt_window=8192),
        selection=["6.1", "9.9"],
    )

    assert result.dropped == 0
    assert "does not offer" in result.refused
    assert state.hidden == set(), "nothing named is applied when part cannot be"


async def test_an_already_hidden_id_is_not_an_error() -> None:
    """A model repeating a cumulative list is asking for the same view."""
    state = DualLiveState(hidden={"6.1", "6.2"})

    result = await dual().compact_context(
        context(wired(Store()), messages=a_view(), state=state, prompt_window=8192),
        selection=["6.1", "6.2"],
    )

    assert (result.dropped, result.refused) == (0, "")


async def test_a_malformed_model_selection_is_refused_as_unreadable() -> None:
    """A string is iterable; reading it as ids would hide the wrong messages."""
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(Store()), messages=a_view(), state=state, prompt_window=8192),
        selection="6.1",
    )

    assert result.dropped == 0
    assert "could not be read" in result.refused
    assert state.hidden == set()


async def test_a_compaction_with_no_selection_asks_the_selector() -> None:
    """The direct-caller seam: no selection, one `__context_compact_helper` call.

    Both servers ask the helper before the call, so this is the context
    plugin's asking path kept for a caller that holds no selection — the same
    seam `rebuild` keeps.  The answer is read by `parse_live`, the model's own
    call's parser.
    """
    store = Store(
        **{
            CONTEXT_COMPACT_HELPER: {
                "arguments": '{"compact": ["6.1", "6.2"]}',
                "failure": "",
            }
        }
    )
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(store), messages=a_view(), state=state, prompt_window=8192)
    )

    assert (result.dropped, result.decision, result.refused) == (2, "", "")
    assert state.hidden == {"6.1", "6.2"}
    name, arguments = store.calls[0]
    assert name == CONTEXT_COMPACT_HELPER
    assert arguments["selectable"] == ["6.1", "6.2"]


async def test_a_selector_failure_is_reported_and_nothing_is_hidden() -> None:
    """A provider failure is a decision's absence, not an empty answer."""
    store = Store(
        **{CONTEXT_COMPACT_HELPER: {"arguments": "", "failure": "RuntimeError: down"}}
    )
    state = DualLiveState()

    result = await dual().compact_context(
        context(wired(store), messages=a_view(), state=state, prompt_window=8192)
    )

    assert (result.dropped, result.decision) == (0, "RuntimeError: down")
    assert state.hidden == set()
    assert "did not answer" in report(result)


async def test_the_automatic_arguments_carry_a_failure_as_the_tools_result() -> None:
    """One sentence for both servers: the failure is the tool pair's result.

    A helper's only failure is its model call failing; the result names the
    tool's argument assembly, the provider's own words, and the fallback.
    """
    runtime = wired(
        Store(
            **{
                CONTEXT_COMPACT_HELPER: {
                    "arguments": "",
                    "failure": "RuntimeError: down",
                }
            }
        )
    )
    assert await dual().compact_arguments(
        runtime, IDENTITY, a_view(), ["6.0"], REF.reference, prompt_window=1024
    ) == HelperArguments(
        failure=(
            "argument assembly failed: RuntimeError: down; nothing was compacted, "
            "and the turn continues on its full view"
        )
    )

    runtime = wired(
        Store(
            **{
                CONTEXT_REBUILD_HELPER: {
                    "arguments": "",
                    "failure": "TimeoutError: slow",
                }
            }
        )
    )
    assert await dual().rebuild_arguments(
        runtime, IDENTITY, a_view(), REF.reference, prompt_window=1024
    ) == HelperArguments(
        failure=(
            "argument assembly failed: TimeoutError: slow; nothing was rebuilt, and "
            "the context in hand is kept"
        )
    )


async def test_a_decision_in_another_shape_is_passed_to_the_tool() -> None:
    """Assembling arguments does not check them; the tool is the one check.

    An answer shaped `{"context": …}` is mapped to the tool's own argument names
    as it came — a missing `keep` stays `None` — and reaches `_context_rebuild`,
    which is where a selection that cannot be read becomes the tool error.
    """
    runtime = wired(
        Store(
            **{
                CONTEXT_REBUILD_HELPER: {
                    "arguments": '{"context": [1], "recall": {}}',
                    "failure": "",
                }
            }
        )
    )
    result = await dual().rebuild_arguments(
        runtime, IDENTITY, a_view(), REF.reference, prompt_window=1024
    )

    assert result == HelperArguments(arguments={"keep": None, "recall": {}})
    assert result.failure == "", "a wrong shape is not a helper failure"

    runtime = wired(
        Store(
            **{
                CONTEXT_REBUILD_HELPER: {
                    "arguments": '{"keep": {"turn_ids": [7]}, "recall": {}}',
                    "failure": "",
                }
            }
        )
    )
    assert await dual().rebuild_arguments(
        runtime, IDENTITY, a_view(), REF.reference, prompt_window=1024
    ) == HelperArguments(arguments={"keep": {"turn_ids": [7]}, "recall": {}})


class Down(Store):
    """A context plugin whose tool call never comes back."""

    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self.failure = failure

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        raise self.failure


async def test_a_helper_that_cannot_be_called_is_not_a_helper_failure() -> None:
    """A transport failure is the plugin's, not the helper's LLM call failing.

    Only the model call failing is a helper failure the pair reports; an
    unreachable context plugin fails the turn like any missing plugin.
    """
    runtime = TurnRuntime(
        default_config(), context_client=Down(RuntimeError("the provider is down"))
    )

    with pytest.raises(RuntimeError, match="the provider is down"):
        await dual().rebuild_arguments(runtime, IDENTITY, a_view(), REF.reference)
    with pytest.raises(RuntimeError, match="the provider is down"):
        await dual().compact_arguments(runtime, IDENTITY, a_view(), ["6.0"], REF.reference)


async def test_the_helper_carries_the_conversation_as_the_agent_holds_it() -> None:
    """Decision-input shaping is the context plugin's; the helper is transport.

    The harness writes a pair into the conversation and the agent keeps it;
    the plugin shapes the one-shot decision input before the model call, so
    the helper hands the conversation over unchanged.
    """
    rebuild_call = ToolCall(
        id="_harness_context_rebuild_valid",
        name="_context_rebuild",
        arguments={"keep": {"turn_ids": [1]}, "recall": {}},
    )
    messages = [
        Message(role="user", content="status?"),
        Message(role="assistant", content=None, tool_calls=[rebuild_call]),
        Message(role="tool", content="kept 1/1", tool_call_id=rebuild_call.id),
    ]
    store = Store(
        **{
            CONTEXT_REBUILD_HELPER: {
                "arguments": '{"keep": {"turn_ids": [1]}, "recall": {}}',
                "failure": "",
            }
        }
    )

    await dual().rebuild_helper(wired(store), IDENTITY, messages, REF.reference)

    sent = store.calls[0][1]["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "tool"]
    assert len(messages) == 3


async def test_an_unreadable_answer_fails_the_turn_rather_than_becoming_arguments() -> (
    None
):
    """A store from another build is a build mismatch, not a provider failure.

    Reading it as an answer would keep the context for a reason nobody can
    see; `UnreadableAnswer` is the type that fails the turn (SDD Appendix C).
    """
    failure = unreadable("the context store", "return the helper's answer", {})
    runtime = TurnRuntime(default_config(), context_client=Down(failure))

    with pytest.raises(UnreadableAnswer):
        await dual().rebuild_arguments(runtime, IDENTITY, a_view(), REF.reference)
    with pytest.raises(UnreadableAnswer):
        await dual().compact_arguments(runtime, IDENTITY, a_view(), ["6.0"], REF.reference)


async def test_the_context_figure_falls_back_to_the_saved_measurement() -> None:
    """A turn with no completed call yet has no figure of its own."""
    live = SimpleNamespace(last_usage=Usage(prompt_tokens=300, completion_tokens=50))
    empty = SimpleNamespace(last_usage=Usage())

    assert measured_tokens(live, 999) == 350
    assert measured_tokens(empty, 999) == 999
    assert measured_tokens(None, 999) == 999


# ── the model ────────────────────────────────────────────────────────────────


async def test_the_cache_shares_a_client_and_keys_each_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One connection per model server, one backend per reference, one key per
    conversation — and the key is a view, not a split of the cache."""
    import slife2.libs.turn.runtime as runtime_module

    opened: list[tuple[str, str]] = []
    client = SimpleNamespace(name="client")

    async def fake_open(
        url: str,
        model: str,
        *,
        provider: str = "",
        name: str = "mcp",
        server_name: str = "",
    ) -> tuple[Any, MCPBackend]:
        opened.append((url, name))
        return client, MCPBackend(client, model, provider=provider, name=name)

    monkeypatch.setattr(runtime_module, "open_backend", fake_open)
    runtime = TurnRuntime(default_config())

    first = await runtime.model(("jack", ""), REF)
    again = await runtime.model(("jack", ""), REF)
    other = await runtime.model(("jill", ""), REF)

    assert len(opened) == 1, "one connection for one model server"
    assert first._client is again._client is other._client  # type: ignore[attr-defined]
    assert first is not again, "each conversation gets its own view"
    assert first._key == ("jack", "")  # type: ignore[attr-defined]
    assert other._key == ("jill", "")  # type: ignore[attr-defined]

    elsewhere = ModelRef("deepseek/other", "deepseek", "openai-completions", "other")
    another = await runtime.model(("jack", ""), elsewhere)
    assert len(opened) == 1, "one connection per model server, even for a second model"
    assert another._client is first._client  # type: ignore[attr-defined]
    assert another is not first, "a second reference is a second backend"
    assert another.name == elsewhere.reference  # type: ignore[attr-defined]
    assert first.name == REF.reference  # type: ignore[attr-defined]


async def test_an_injected_backend_is_returned_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test's backend has no model server to name a conversation to."""
    import slife2.libs.turn.runtime as runtime_module

    async def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the model cache must not be reached")

    monkeypatch.setattr(runtime_module, "open_backend", refuse)
    backend = FakeBackend(text_turn("ok"))
    runtime = TurnRuntime(default_config(), backend=backend)

    assert await runtime.model(IDENTITY, REF) is backend


# ── the peers, and the loop's construction ───────────────────────────────────


async def test_each_endpoint_gets_its_own_context_and_hub_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The address is read per call, and the cache is keyed by it.**

    A shared server may serve two homes whose `servers:` blocks name different
    context or hub daemons.  One cached client would send the second home's
    turns into the first home's store; the model path already keys its clients
    by URL, and these two follow it.
    """
    import slife2.libs.turn.runtime as runtime_module

    opened: list[tuple[str, str]] = []

    async def fake_open(url: str, *, name: str, **_kwargs: Any) -> Any:
        opened.append((url, name))
        return SimpleNamespace(name=name, url=url)

    monkeypatch.setattr(runtime_module, "open_server", fake_open)

    def home(port: int) -> Any:
        return SimpleNamespace(
            server=lambda name: SimpleNamespace(url=f"http://127.0.0.1:{port}/{name}")
        )

    current = [home(1)]
    runtime = TurnRuntime(default_config(), source=lambda: current[0])

    first = await runtime.memory()
    assert first is await runtime.memory()
    first_hub = await runtime.hub()

    current[0] = home(2)
    second = await runtime.memory()
    second_hub = await runtime.hub()

    assert first is not second
    assert first_hub is not second_hub
    assert [url for url, _name in opened] == [
        "http://127.0.0.1:1/context",
        "http://127.0.0.1:1/toolhub",
        "http://127.0.0.1:2/context",
        "http://127.0.0.1:2/toolhub",
    ]
    assert [name for _url, name in opened] == [
        CONTEXT_SERVER_NAME,
        TOOLHUB_SERVER_NAME,
        CONTEXT_SERVER_NAME,
        TOOLHUB_SERVER_NAME,
    ]


async def test_close_lets_its_peers_reopen_and_leaves_injected_ones_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed client must also be forgotten, or the next session is handed
    one already shut; an injected client belongs to whoever handed it in."""
    import slife2.libs.turn.runtime as runtime_module

    opened: list[str] = []
    closed: list[Any] = []

    async def fake_open(url: str, *, name: str, **_kwargs: Any) -> Any:
        opened.append(name)
        return SimpleNamespace(name=name)

    async def fake_close(client: Any) -> None:
        closed.append(client)

    monkeypatch.setattr(runtime_module, "open_server", fake_open)
    monkeypatch.setattr(runtime_module, "close_server", fake_close)
    runtime = TurnRuntime(default_config())

    memory = await runtime.memory()
    hub = await runtime.hub()
    await runtime.close()

    assert opened == [CONTEXT_SERVER_NAME, TOOLHUB_SERVER_NAME]
    assert closed == [memory, hub]

    again = await runtime.memory()
    assert again is not memory
    assert opened.count(CONTEXT_SERVER_NAME) == 2

    injected_context = SimpleNamespace(name="injected-context")
    injected_hub = SimpleNamespace(name="injected-hub")
    given = TurnRuntime(
        default_config(),
        context_client=injected_context,
        hub_client=injected_hub,
    )
    assert await given.memory() is injected_context
    assert await given.hub() is injected_hub
    closed.clear()
    await given.close()
    assert closed == [], "an injected client is not this runtime's to close"


async def test_make_loop_opens_the_model_before_tools_and_refreshes_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The initial list and the per-call refresh are two asks.

    The agent server's first build carries no observer, so the two factories
    are deliberately distinct; the loop asks the refresh one before every model
    call.
    """
    import slife2.libs.turn.runtime as runtime_module

    client = SimpleNamespace(name="client")

    async def fake_open(
        url: str,
        model: str,
        *,
        provider: str = "",
        name: str = "mcp",
        server_name: str = "",
    ) -> tuple[Any, MCPBackend]:
        return client, MCPBackend(client, model, provider=provider, name=name)

    monkeypatch.setattr(runtime_module, "open_backend", fake_open)
    asked: list[str] = []

    def factory(label: str):
        async def build() -> ToolRegistry:
            asked.append(label)
            return ToolRegistry([])

        return build

    runtime = TurnRuntime(default_config(), backend=FakeBackend(text_turn("done")))
    loop = await runtime.make_loop(
        IDENTITY,
        REF,
        factory("first"),
        refresh=factory("again"),
    )

    assert asked == ["first"]
    result = await loop.run_turn([], "hi")
    assert result.text == "done"
    assert asked == ["first", "again"]
