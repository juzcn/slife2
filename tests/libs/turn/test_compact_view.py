"""The live view: what a turn's model is sent, and what it may drop.

The projection is the whole mechanism: the list the loop advances, the turn's
saved row and the store's `covered` are the record, and a compaction only ever
changes the list a model call is handed.  These cases are about the three
questions that decide it — where the turn opens, what is fixed, and whether a
compaction already happened.
"""

from __future__ import annotations

import pytest

from slife2.libs.turn.compact import (
    Compacted,
    due,
    opening,
    projection,
    report,
    selectable,
    split_exchanges,
    unknown_ids,
    usage_report,
    view,
    view_usage,
)
from slife2.libs.turn.messages import Message, ToolCall

pytestmark = pytest.mark.unit


def system() -> Message:
    return Message(role="system", content="you are jack")


def user(text: str, mid: str = "") -> Message:
    return Message(role="user", content=text, mid=mid)


def answer(text: str = "", mid: str = "", thinking: str = "") -> Message:
    return Message(role="assistant", content=text, mid=mid, thinking=thinking)


def call(call_id: str, name: str = "fake__echo") -> Message:
    return Message(
        role="assistant", content=None, tool_calls=[ToolCall(id=call_id, name=name)]
    )


def result(call_id: str, text: str = "ok", mid: str = "") -> Message:
    return Message(role="tool", content=text, tool_call_id=call_id, mid=mid)


def test_the_turn_opens_at_the_last_user_message() -> None:
    """**The last one, because a turn starts with one.**  A message that arrives
    mid-turn is a harness pair, never a second user message."""
    messages = [system(), user("old"), answer("a"), user("now"), call("c1")]

    assert opening(messages) == 3


def test_a_conversation_with_no_user_message_has_no_opening() -> None:
    assert opening([system()]) is None


def test_the_view_annotates_only_what_the_model_reads() -> None:
    """Tool results and thinking carry the id; no message's own words do.

    **A user message never gets one**: every user message opens its turn, and
    a turn's opening is fixed — the current turn's is the live question, and a
    historical turn's opening is its turn's anchor (a historical turn is
    dropped whole by `_context_rebuild`).  **An assistant message's content
    never gets one**: it is what the model said, and a marker written there is
    a sentence it never wrote that it copies into the next answer (the `cur.N`
    chain a live session showed).  Its id is still kept on the view's copy for
    the exchange rule.
    """
    first = user("a", "7.0")
    exchange = Message(
        role="assistant",
        content=None,
        thinking="hmm",
        tool_calls=[ToolCall(id="c1", name="fake__echo")],
        mid="7.1",
    )
    tool = result("c1", "ok", "7.2")
    closing = answer("b", "7.3", thinking="final thoughts")
    third = user("c")

    got = view([first, exchange, tool, closing, third], [])

    assert [m.mid for m in got] == ["7.0", "7.1", "7.2", "7.3", "cur.0"]
    assert got[0].content == "a", "a turn's opening is fixed and carries no id"
    assert got[1].thinking == 'hmm [MESSAGE:{"id": "7.1"}]'
    assert got[1].content is None, "the model's own words, untouched"
    assert got[2].content == 'ok [MESSAGE:{"id": "7.2"}]'
    assert got[3].content == "b"
    assert got[3].thinking == "final thoughts", "a turn's closing reply is fixed"
    assert got[4].content == "c", "the opening is fixed and needs no id"
    assert first.content == "a", "the view is a copy"
    at = opening(got)
    assert at is not None
    assert selectable(got, got[at].mid) == ["7.1", "7.2"]


def test_a_message_with_no_text_is_not_given_one() -> None:
    """A tool-call-only assistant message has nothing to write an annotation in.

    Writing one there made the model believe it had said it, and its next
    answer repeated it — the reported `slife2> [MESSAGE:…]` line.
    """
    tool_call = Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id="c1", name="fake__echo")],
        mid="cur.1",
    )
    got = view([system(), user("now"), tool_call, result("c1")], [])

    assert got[2].content is None
    assert got[3].content == 'ok [MESSAGE:{"id": "cur.2"}]'


def test_the_view_drops_hidden_ids_and_keeps_order() -> None:
    first = Message(role="user", content="a", mid="7.0")
    second = Message(role="assistant", content="b", mid="7.1")
    third = user("c")

    got = view([first, second, third], ["7.1"])

    assert [m.mid for m in got] == ["7.0", "cur.0"]
    assert [m.content for m in got] == ["a", "c"]


def test_the_system_and_every_turns_opening_are_not_selectable() -> None:
    """A user message is never a candidate — historical or current.

    Every user message opens its turn; hiding a historical turn's opening would
    orphan its answer and could put an assistant message first in the request.
    Tool results and exchange leaders (and thinking messages) are the model's
    to drop."""
    head = system()
    past = Message(role="user", content="old", mid="7.0")
    now, tool = user("now"), result("c1")

    got = view([head, past, now, tool], [])
    at = opening(got)
    assert at is not None
    opening_mid = got[at].mid

    assert selectable(got, opening_mid) == ["cur.1"]


def test_a_half_named_exchange_is_split_and_a_whole_one_is_not() -> None:
    """**A pair moves whole or not at all.**

    Naming one member is a split: the caller keeps the pair in the view and
    applies the rest of the selection.  Naming both is the only way to drop the
    exchange.
    """
    exchange = Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id="c1", name="fake__echo")],
        mid="cur.1",
    )
    result = Message(role="tool", content="ok", tool_call_id="c1", mid="cur.2")
    later = Message(role="assistant", content="done", mid="cur.3")
    got = [system(), user("now"), exchange, result, later]

    assert split_exchanges(got, ["cur.2"]) == [["cur.1", "cur.2"]], "the result alone"
    assert split_exchanges(got, ["cur.1"]) == [["cur.1", "cur.2"]], "the call alone"
    assert split_exchanges(got, ["cur.1", "cur.2"]) == [], "the pair is whole"
    assert split_exchanges(got, ["cur.3"]) == [], "a plain message is alone"
    assert split_exchanges(got, []) == []


def test_a_thinking_assistant_message_carries_its_id_in_its_thinking() -> None:
    """**Thinking is annotated; the assistant's own content never is.**

    The model reads its previous thinking back, so the id goes there — the
    answer text stays exactly what the model wrote, and a message that carries
    thinking is nameable and droppable.  The selector reads the same view the
    turn's model does (one annotation rule for both).
    """
    thinking = Message(
        role="assistant",
        content=None,
        thinking="weighing the options",
        tool_calls=[ToolCall(id="c1", name="fake__echo")],
        mid="cur.1",
    )
    result = Message(role="tool", content="ok", tool_call_id="c1", mid="cur.2")

    projected, candidates = projection([system(), user("now"), thinking, result], set())

    assert projected[2].thinking == 'weighing the options [MESSAGE:{"id": "cur.1"}]'
    assert projected[2].content is None, "the model's own words stay untouched"
    assert projected[3].content == 'ok [MESSAGE:{"id": "cur.2"}]'
    assert candidates == ["cur.1", "cur.2"]


def test_an_exchange_without_thinking_is_named_by_the_one_before_rule() -> None:
    """An assistant message with no thinking and no content carries no
    annotation; the schema names its id as the one before the first result's,
    and it is still a candidate because the exchange is its unit."""
    exchange = Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id="c1", name="fake__echo")],
        mid="cur.1",
    )
    result = Message(role="tool", content="ok", tool_call_id="c1", mid="cur.2")

    got = view([system(), user("now"), exchange, result], set())
    at = opening(got)
    assert at is not None

    assert got[2].content is None, "no annotation is written into the assistant"
    assert selectable(got, got[at].mid) == ["cur.1", "cur.2"]


def test_an_id_the_view_did_not_offer_is_named() -> None:
    """The selection's membership rule, beside the shape rule `parse_live` holds.

    An already-hidden id is not unknown — a model that repeats a cumulative
    list is asking for the same view — but a fixed message or an id no build
    wrote leaves the whole selection refused by the caller.
    """
    assert unknown_ids(["cur.1", "7.0"], ["7.0", "cur.1"]) == []
    assert unknown_ids(["cur.1"], ["7.0", "cur.1"]) == ["7.0"]
    assert unknown_ids(["cur.1"], ["7.0"], {"7.0"}) == []


def test_a_due_compaction_answers_the_view_and_its_candidates() -> None:
    """**The threshold check and the ask are one projection.**

    The caller that finds a compaction due is handed the view the selector reads
    and the ids it may name, so the two servers build no second copy of either.
    """
    messages = [
        system(),
        Message(role="user", content="old", mid="7.0"),
        user("now"),
        result("c1"),
    ]

    asked = due(
        messages,
        set(),
        last_tokens=900,
        prompt_window=1000,
        compact_at=0.9,
        held=False,
    )

    assert asked is not None
    got, candidates = asked
    assert [m.mid for m in got] == ["", "7.0", "cur.0", "cur.1"]
    assert candidates == ["cur.1"]


def test_a_compaction_is_not_due_below_the_fraction_or_while_held() -> None:
    messages = [system(), user("now"), answer("x")]

    for facts in (
        {"last_tokens": 899, "compact_at": 0.9, "held": False},
        {"last_tokens": 900, "compact_at": 0.0, "held": False},
        {"last_tokens": 900, "compact_at": 0.9, "held": True},
    ):
        assert due(messages, set(), prompt_window=1000, **facts) is None, facts


def test_a_turn_with_nothing_to_drop_is_not_due() -> None:
    """The system prompt and the opening are the fixed two; a turn made of them
    has no selection to ask for."""
    assert (
        due(
            [system(), user("now")],
            set(),
            last_tokens=900,
            prompt_window=1000,
            compact_at=0.9,
            held=False,
        )
        is None
    )


def test_the_report_names_the_record() -> None:
    assert "turn log keeps every one" in report(Compacted(seen=5, dropped=2))
    assert "did not answer" in report(Compacted(seen=4, dropped=0, decision="failed"))
    assert "does not offer" in report(
        Compacted(seen=4, dropped=0, refused="the view does not offer '9.9'")
    )
    assert "Nothing dropped" in report(Compacted(seen=4, dropped=0))


def test_the_report_carries_the_view_estimate_it_was_handed() -> None:
    """**The figure is the view's, and the report marks it an estimate.**  The
    compaction itself measures nothing; `apply_compaction` estimates the
    projection it leaves and hands the text in, so this function only decides
    where it is written — after whatever the selection did, so a drop, a keep
    and a failed decision all say how full the view is now."""
    text = report(Compacted(seen=5, dropped=2, tokens="45,231 (25.1%)"))

    assert text.endswith("Estimated message tokens ~45,231 (25.1%).")
    assert "Estimated message tokens" not in report(Compacted(seen=5, dropped=2))


def test_view_usage_estimates_the_view_after_the_hiding() -> None:
    """**The report's figure is an estimate because it has to be.**  A
    compaction hides messages from the projection, not from the record, so no
    call has measured the list the next request carries; the hidden message is
    out of the estimate and the annotations the request carries are in it."""
    messages = [
        system(),
        Message(role="user", content="spent " * 500, mid="6.0"),
        Message(role="assistant", content="old answer", mid="6.1"),
        user("now"),
    ]

    whole = view_usage(messages, set(), 8192)
    after = view_usage(messages, {"6.0"}, 8192)
    assert after != whole, "the hidden message is not in the estimate"


def test_the_usage_report_is_the_last_measurement_and_the_threshold() -> None:
    """**A measurement, not an estimate.**  The tool answers with the provider's
    own figure for the last completed call — the one the automatic pass compares
    — and names the threshold it will be judged by."""
    text = usage_report(600, 8192, compact_at=0.9)

    assert text == (
        "Last model call: token usage 600 (7.3%). The harness compacts "
        "automatically at 90%."
    )


def test_the_usage_report_names_no_figure_or_threshold_it_was_not_given() -> None:
    """A provider that reported nothing and a window nobody declared are
    silence, not a zero and not a made-up deadline."""
    assert usage_report(0, 8192, compact_at=0.9) == (
        "The last model call reported no token usage. The harness compacts "
        "automatically at 90%."
    )
    assert "compacts automatically" not in usage_report(600, 8192, compact_at=0)
    assert usage_report(600, 0, compact_at=0) == ("Last model call: token usage 600.")


def test_the_report_names_the_pair_a_partial_selection_kept() -> None:
    """A drop beside a half-named exchange reports both, so the pair's
    survival is not read as a failed drop."""
    text = report(Compacted(seen=6, dropped=2, held=[["cur.3", "cur.4"]]))

    assert text.startswith("Dropped 2 message(s)")
    assert "named only in part" in text
    assert "stayed in the view" in text

    nothing = report(Compacted(seen=6, dropped=0, held=[["cur.3", "cur.4"]]))
    assert "Nothing dropped" in nothing
    assert "named only in part" in nothing

    two = report(
        Compacted(seen=7, dropped=2, held=[["cur.3", "cur.4"], ["cur.5", "cur.6"]])
    )
    assert "2 tool exchanges were named only in part" in two


def test_a_task_report_claims_no_record() -> None:
    """A task records no turn; a report that named a log would be a false fact."""
    text = report(Compacted(seen=5, dropped=2), recorded=False)

    assert "Dropped 2 message(s)" in text
    assert "turn log" not in text


def test_the_two_compaction_refusals_are_one_sentence_each() -> None:
    """Both servers that serve `_context_compact` read these; the copies they each
    carried were model-facing text that could drift."""
    from slife2.libs.turn import compact as compact_module

    assert compact_module.NO_SELECTION.startswith("a compaction needs a selection")
    assert (
        compact_module.unreadable_selection("the selector call failed")
        == "the compaction selection could not be read: the selector call failed"
    )
