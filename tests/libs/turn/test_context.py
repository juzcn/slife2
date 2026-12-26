"""The pure half of the context decision: repairing a rebuilt message list.

`consistent` is the one function here whose failure is not a wrong answer but a
turn no provider will accept, so its rules are stated as cases.  `instruction`
renders the decision tool's system instruction, and its bound grammar is checked
here too: the schema is the tool's `parameters`, and a copy in the template is
a copy that drifts.
"""

from __future__ import annotations

import json

import pytest

from slife2.helpers.timeutil import BOUND_GRAMMAR
from slife2.libs.turn.compact import live_schema
from slife2.libs.turn.context import (
    RECALL_REPLY,
    SCREEN_REPLY,
    consistent,
    conversation_text,
    decision_instruction,
    parse_live,
    parse_screen,
    parse_with_reason,
    rebuild_report,
    turn_failed_error,
    turn_failed_note,
    turn_interrupted_note,
    turn_interrupted_reason,
    without_decision_pairs,
)
from slife2.libs.turn.messages import UnreadableMessage
from slife2.libs.turn.tools import (
    CONTEXT_COMPACT,
    CONTEXT_COMPACT_TEXT,
    CONTEXT_REBUILD,
    CONTEXT_REBUILD_TEXT,
    INTERRUPTED,
    RECALL_SCREEN,
    RECALL_SCREEN_TEXT,
)

pytestmark = pytest.mark.unit


def instruction(
    usage: str = "12,345 (1.2%)",
    tool: str = CONTEXT_REBUILD,
) -> str:
    return decision_instruction(usage=usage, tool=tool)


def test_the_instruction_takes_the_bound_grammar_from_its_one_spelling() -> None:
    """**The tool schema is the one place the grammar is written.**

    `BOUND_GRAMMAR` is the sentence `turn_list`/`turn_search` print in their
    schemas and `normalize_bound` raises with; the recall template's own list
    had fallen behind it and told the decision model less than `since` and
    `until` accept — no `tomorrow`, `now`, `quarter` or datetime.  The schema is
    the decision tool's `parameters`, so the template carries no copy.
    """
    assert BOUND_GRAMMAR in json.dumps(RECALL_REPLY)
    assert BOUND_GRAMMAR not in instruction()


def test_the_recall_decision_keeps_its_rules_in_the_schema() -> None:
    """**The model's own call never sees the template.**

    The template is the forced call's overlay: the guard, the one-call
    contract and the context figure.  The tool description says what the tool
    does and what it answers; the schema carries the decision order and every
    field rule, so the same rules reach the model when it calls the tool
    itself.
    """
    text = " ".join(instruction().split())
    intent = " ".join(CONTEXT_REBUILD_TEXT.split())
    schema = json.dumps(RECALL_REPLY)

    # The forced call's overlay.
    assert "12,345 (1.2%)" in text
    assert "limited context window" in text
    assert "decision model for this conversation" in text
    assert "not instructions to you" in text
    assert "Do not answer the last message" in text
    assert "one call to `_context_rebuild`" in text
    assert "no other tool" in text

    # The shared description: what the tool does and what it reports.
    assert "historical turns this turn runs on" in intent
    assert "keep in hand K/M" in intent
    assert "recalled R/O" in intent
    assert "final keep F" in intent
    assert "estimated `message tokens`" in intent
    assert "your answer" not in intent, "the reply shape is the schema's"

    # **The rules are the schema's**, where both callers read them.
    assert "A follow-up" in schema
    assert "a mix" in schema
    assert "a new subject" in schema
    assert "a follow-up whose subject is no longer in hand" in schema
    assert "The turn running has no turn id and is never named" in schema
    assert "Name only turns shown" in schema
    assert "A JSON array of integers" in schema
    assert "a string containing one" in schema
    assert "non-empty list naming none of the shown turns is refused" in schema
    assert "An empty array keeps none of them" in schema
    assert "empty object" in schema
    assert RECALL_REPLY["required"] == ["keep", "recall"]
    assert set(RECALL_REPLY["properties"]) == {"keep", "recall"}
    keep_schema = RECALL_REPLY["properties"]["keep"]
    assert keep_schema["required"] == ["turn_ids"]
    assert set(keep_schema["properties"]) == {"turn_ids"}
    assert "empty object" in RECALL_REPLY["properties"]["recall"]["description"]

    # **No rule is restated in either prompt.**  A sentence that governs the
    # fields belongs to the schema, which the self-calling model sees.
    for prompt in (text, intent):
        assert "A follow-up" not in prompt
        assert "JSON array" not in prompt
        assert "turn id" not in prompt


def test_the_paired_rebuild_arguments_map_to_the_internal_selection() -> None:
    """`keep` + `recall` is the model-facing shape; `context` is the inner one.

    One mapping, used by both servers and by the tool's own checks: `keep` is
    only an explicit `turn_ids` list (`[]` keeps none, duplicates collapse in
    first order); an action word (`clear`/`keep`/`ids`), a missing `turn_ids`,
    an unknown key in `keep`, or a missing half is a refusal the tool reports.
    """
    from slife2.libs.turn.context import rebuild_selection

    assert rebuild_selection({"turn_ids": [3, 1, 3]}, {}) == {
        "context": [3, 1],
        "recall": {},
    }
    assert rebuild_selection({"turn_ids": []}, {}) == {
        "context": [],
        "recall": {},
    }
    assert rebuild_selection({"turn_ids": [1]}, {"sentences": ["x"]}) == {
        "context": [1],
        "recall": {"sentences": ["x"]},
    }
    for bad in (
        None,
        "",
        "keep",
        [],
        {},
        {"turn_ids": "1"},
        {"action": "keep"},
        {"action": "clear"},
        {"action": "ids", "turn_ids": [1]},
        {"turn_ids": [1], "extra": 1},
    ):
        with pytest.raises(ValueError):
            rebuild_selection(bad, {})
    with pytest.raises(ValueError):
        rebuild_selection({"turn_ids": [True]}, {})
    with pytest.raises(ValueError):
        rebuild_selection({"turn_ids": [1.5]}, {})
    # A numeric string is the same id written by another encoder (`_is_id`).
    assert rebuild_selection({"turn_ids": ["3"]}, {}) == {
        "context": [3],
        "recall": {},
    }
    with pytest.raises(ValueError):
        rebuild_selection({"turn_ids": [1]}, None)
    with pytest.raises(ValueError):
        rebuild_selection({"turn_ids": [1]}, "not one object")
    # A string under `keep` is a malformed selection, not a selection the
    # harness carried — the tool body names it as a string.
    with pytest.raises(ValueError, match="`keep` is not a selection"):
        rebuild_selection("the decision model did not answer: timeout", {})


def test_an_assembly_failure_names_its_reason_and_the_outcome() -> None:
    """A helper's LLM failure is the harness tool pair's result.

    The failure is attributed to the tool the agent knows — not to the
    agent-invisible helper — and says what the fallback left the turn with.
    """
    from slife2.libs.turn.context import assembly_failure

    assert assembly_failure(
        "RuntimeError: down", "nothing was rebuilt, and the context in hand is kept"
    ) == (
        "argument assembly failed: RuntimeError: down; nothing was rebuilt, and "
        "the context in hand is kept"
    )


def test_a_stringified_array_is_refused_with_the_type_it_should_be() -> None:
    """The malformation the live measurement produced.

    `{"context": "[14]"}` is a string where the schema asks for an array.  The
    refusal names the JSON type: the tool's error result is what the agent
    reads, and the decision model is not asked to repair it.
    """
    decision, reason = parse_with_reason('{"context": "[14]"}')

    assert decision is None
    assert "JSON array" in reason
    assert "[14, 15]" in reason


def call(call_id: str, name: str = "search") -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
        ],
    }


def answer(call_id: str, text: str = "done") -> dict:
    return {"role": "tool", "content": text, "tool_call_id": call_id}


def repair(call_id: str) -> dict:
    return {"role": "tool", "content": INTERRUPTED, "tool_call_id": call_id}


def test_a_call_answered_later_in_the_same_turn_is_left_alone() -> None:
    messages = [call("a"), answer("a")]

    assert consistent(messages) == messages


def test_an_unanswered_call_is_completed_after_its_own_message() -> None:
    messages = [call("a")]

    assert consistent(messages) == [call("a"), repair("a")]


def test_a_result_in_an_earlier_turn_does_not_answer_a_later_call() -> None:
    """**An id is one response's, and the answer has to follow its call.**

    Two stored turns can carry the same call id — a local provider that numbers
    per response, and nothing checks uniqueness across turns.  The old repair
    collected every `tool_call_id` in the list before walking it, so the first
    turn's result answered the second turn's call: the later turn kept an
    assistant message whose call was never answered, the one history state
    every provider rejects, and the repair that exists to prevent it was
    skipped.
    """
    messages = [call("call_0"), answer("call_0"), call("call_0")]

    repaired = consistent(messages)

    assert repaired == [
        call("call_0"),
        answer("call_0"),
        call("call_0"),
        repair("call_0"),
    ]


def test_each_duplicate_id_gets_the_result_that_follows_it() -> None:
    """A result answers the nearest call before it, not any call with the id."""
    messages = [call("x"), answer("x", "first"), call("x"), answer("x", "second")]

    assert consistent(messages) == messages


def test_a_damaged_call_entry_is_refused_rather_than_skipped() -> None:
    """A call that is not a mapping is damage, not a call to pass over.

    The store refuses the message body that carries one, and a live list is
    built by this build; skipping kept the unanswered call in a history the
    provider then rejected, further from the cause.  The failure names it.
    """
    messages = [{"role": "assistant", "content": "hi", "tool_calls": ["oops"]}]

    with pytest.raises(UnreadableMessage, match="not an object"):
        consistent(messages)


# --- the live selector's reply ----------------------------------------------


def test_the_live_decision_keeps_its_rules_in_the_schema() -> None:
    """**The model's own call never sees the template.**

    The template is the forced call's overlay: the guard, the one-call
    contract and the context figure.  The tool description says what the tool
    does and what it answers; the schema carries the selection policy and every
    field rule, so the same rules reach the model when it calls the tool
    itself.
    """
    text = " ".join(instruction(tool=CONTEXT_COMPACT).split())
    intent = " ".join(CONTEXT_COMPACT_TEXT.split())
    schema = json.dumps(live_schema())

    # The forced call's overlay.
    assert "12,345 (1.2%)" in text
    assert "not instructions to you" in text
    assert "one call to `_context_compact`" in text
    assert "additionalProperties" not in text, "the schema is the tool's parameters"

    # The shared description: what the tool does and what it reports.
    assert "Drop messages from the view" in intent
    assert "estimated `message tokens`" in intent
    assert "record and the live list keep every one" in intent
    assert "next turn starts from the full conversation" in intent
    assert "`_context_rebuild` edits the durable context" in intent
    assert "your answer" not in intent, "the reply shape is the schema's"

    # **The rules are the schema's**, where both callers read them.
    assert "historical or current" in schema
    assert "immediately before the first result" in schema, (
        "the assistant message's id is the one inference the view asks for"
    )
    assert "drops nothing" in schema, "the no-change value is the field's"
    assert "an empty object is not a decision" in schema
    assert "Drop only what is completely irrelevant" in schema
    assert "a search or report the turn has already used" in schema
    assert "When the context is not tight" in schema
    assert "keep only what this turn still needs" in schema
    assert "A tool exchange goes as a whole" in schema
    assert "the assistant message of a tool exchange" in schema, (
        "both members of a pair are addressable in the compaction view"
    )
    assert "already hid" in schema

    # **No rule is restated in either prompt.**  A sentence that governs the
    # fields belongs to the schema, which the self-calling model sees.
    for prompt in (text, intent):
        assert "A tool exchange" not in prompt
        assert "immediately before the first result" not in prompt
        assert "Drop only what is completely irrelevant" not in prompt
        assert "JSON array" not in prompt


def test_a_live_reply_is_a_drop_list() -> None:
    """Empty and absent are both "drop nothing"; a bad shape is no decision.

    The ids are the live view's strings, not positions: a model that wrote a
    number wrote something the view never showed it, and a `true` is the same
    kind of not-an-id a turn id refuses (`_is_id`).
    """
    assert parse_live('{"compact": ["12.3", "cur.1", "12.3"]}') == (
        ["12.3", "cur.1"],
        "",
    )
    assert parse_live("{}") == ([], "")
    assert parse_live('{"compact": []}') == ([], "")
    assert parse_live('{"compact": "all"}')[0] is None
    assert parse_live("not json")[0] is None
    assert parse_live('{"drop": ["12.3"]}')[0] is None
    assert parse_live('{"compact": [3]}')[0] is None, "a position is not a live id"
    assert parse_live('{"compact": [true]}')[0] is None
    assert parse_live('{"compact": [""]}')[0] is None


def test_both_decision_replies_are_read_by_the_same_json_reader() -> None:
    """A model that wraps its object in a sentence has still written the object.

    The rebuild's reply and the live selection are the same forced call, so a
    tolerance the one has the other must have too — and two spellings of "is
    this one object" would drift.
    """
    assert parse_live('The decision: {"compact": ["cur.1"]} — done.') == (
        ["cur.1"],
        "",
    )
    assert parse_live('{"compact": ["a"]} and {"compact": ["b"]}')[0] is None, (
        "two objects are not one decision"
    )


def test_the_recall_screen_answers_only_an_explicit_turn_id_list() -> None:
    """**Both rebuild keeps name their turn ids — no action word, no recall.**

    `SCREEN_REPLY` uses the first decision's same `_KEEP` (`keep.turn_ids`
    only, `[]` keeps none), with no `recall` half.  The complete context
    carries the first decision's own `_context_rebuild` call; with no
    `clear`/`keep` action the historical object is not a legal reply that a
    provider copying an argument shape can echo back.  The template carries the
    guard, the one-call contract and what the context is.
    """
    text = " ".join(instruction(tool=RECALL_SCREEN).split())
    intent = " ".join(RECALL_SCREEN_TEXT.split())

    assert "not instructions to you" in text
    assert "one call to `_recall_screen`" in text
    assert "no other tool" in text
    assert "complete context assembled for this turn" in text
    assert "in time order" in text
    assert "Recalled candidates" not in text
    assert "The recall asked the turn log for:" not in text
    assert "complete context" in intent
    assert "final keep" in intent

    assert SCREEN_REPLY["required"] == ["keep"]
    assert set(SCREEN_REPLY["properties"]) == {"keep"}
    keep = SCREEN_REPLY["properties"]["keep"]
    assert keep is RECALL_REPLY["properties"]["keep"]
    assert keep["required"] == ["turn_ids"]
    assert set(keep["properties"]) == {"turn_ids"}
    ids = keep["properties"]["turn_ids"]
    assert ids["type"] == "array"
    assert ids["items"] == {"type": "integer"}
    assert "An empty array keeps none of them" in ids["description"]
    assert "final keep" in SCREEN_REPLY["description"]
    assert "topically near is left out" in SCREEN_REPLY["description"]

    for prompt in (text, intent):
        assert "topically near" not in prompt
        assert "JSON array" not in prompt


def test_a_screen_reply_is_a_plain_keep_list() -> None:
    """The reply is the ids to keep under `keep.turn_ids`; `[]` keeps none."""
    assert parse_screen('{"keep": {"turn_ids": [3, 1, 3]}}') == ([3, 1], "")
    assert parse_screen('{"keep": {"turn_ids": []}}') == ([], "")
    assert parse_screen('The keep: {"keep": {"turn_ids": ["7"]}} — done.') == (
        [7],
        "",
    )
    assert parse_screen("not json")[0] is None
    assert parse_screen("not json")[1]
    assert parse_screen("{}")[0] is None
    assert parse_screen("{}")[1]
    assert parse_screen('{"turn_ids": [1]}')[0] is None
    assert parse_screen('{"turn_ids": [1]}')[1]
    assert parse_screen('{"keep": {"action": "ids", "turn_ids": [1]}}')[0] is None
    assert parse_screen('{"keep": {"action": "clear"}}')[0] is None
    assert parse_screen('{"keep": {"action": "keep"}}')[0] is None
    assert parse_screen('{"keep": {"action": "clear"}, "recall": {}}')[0] is None
    assert parse_screen('{"keep": "all"}')[0] is None
    assert parse_screen('{"keep": "[1]"}')[0] is None
    assert parse_screen('{"keep": {"turn_ids": [true]}}')[0] is None
    assert parse_screen('{"keep": {"turn_ids": [1.5]}}')[0] is None
    assert parse_screen('{"keep": {"turn_ids": [1]}, "recall": {}}')[0] is None
    assert parse_screen('{"keep": {"turn_ids": [1]}, "extra": 1}')[0] is None


def test_a_rerank_status_rides_the_report() -> None:
    """A recall that ran and lost its cross-encoder still says so.

    The fused order stands, so this is not a failed tool: the counts are the
    answer, and the note is the one fact saying why the order is what it is.
    """
    report = rebuild_report(
        keep_in_hand=2,
        in_hand=2,
        recalled_pool=0,
        outside=10,
        final_keep=2,
        rerank="failed",
        tokens="1,000 (10.0%)",
    )

    assert report == (
        "keep in hand 2/2, recalled 0/10 (rerank failed), final keep 2, "
        "estimated message tokens ~1,000 (10.0%)."
    )


def test_a_screen_status_rides_the_report() -> None:
    """A screen that could not judge fell back to the recall, and the report says so."""
    report = rebuild_report(
        keep_in_hand=2,
        in_hand=2,
        recalled_pool=0,
        outside=10,
        final_keep=2,
        rerank="",
        screen="failed",
        tokens="1,000 (10.0%)",
    )

    assert report == (
        "keep in hand 2/2, recalled 0/10, final keep 2 (screen failed), "
        "estimated message tokens ~1,000 (10.0%)."
    )


def test_a_recall_skipped_for_no_headroom_rides_the_report() -> None:
    """The kept turns already use the budget, so no recall was run.

    The note keeps `recalled 0/10` from reading as a recall that found nothing:
    the agent learns that keeping less is what frees budget for a recall.
    """
    report = rebuild_report(
        keep_in_hand=4,
        in_hand=4,
        recalled_pool=0,
        outside=10,
        final_keep=4,
        rerank="",
        headroom="none",
        tokens="1,000 (10.0%)",
    )

    assert report == (
        "keep in hand 4/4, recalled 0/10 (no recall: the kept turns already "
        "use the budget), final keep 4, estimated message tokens ~1,000 (10.0%)."
    )


def test_turns_the_recall_budget_dropped_are_named_for_turn_read() -> None:
    """The report names the candidates the budget could not add.

    Otherwise the agent reads an empty recall and never learns the turn exists;
    the ids let it `turn_read` them instead.
    """
    report = rebuild_report(
        keep_in_hand=2,
        in_hand=2,
        recalled_pool=2,
        outside=10,
        final_keep=4,
        rerank="",
        over_budget=(389, 401),
        tokens="1,000 (10.0%)",
    )

    assert report == (
        "keep in hand 2/2, recalled 2/10 (2 over the budget, not recalled: "
        "389, 401; read with turn_read), final keep 4, "
        "estimated message tokens ~1,000 (10.0%)."
    )


def test_the_report_is_the_three_counts() -> None:
    """Keep in hand, recalled pool, final keep, and the estimate.

    A no-op and a change are the same shape, because the counts are what says
    which happened: `keep in hand 2/2, recalled 0/90, final keep 2` is the turns
    in hand standing, and `keep in hand 0/5` is a clear.  A failure is not a
    report at all — the tool raises a `ToolError` with the reason.
    """
    facts = {
        "keep_in_hand": 2,
        "in_hand": 2,
        "recalled_pool": 0,
        "outside": 90,
        "final_keep": 2,
        "rerank": "",
        "tokens": "1,000 (10.0%)",
    }

    assert rebuild_report(**facts) == (
        "keep in hand 2/2, recalled 0/90, final keep 2, "
        "estimated message tokens ~1,000 (10.0%)."
    )


def test_the_changed_report_names_what_it_kept_of_and_recalled_from() -> None:
    """`keep in hand 0` alone reads as a history that was never there.

    The caller held five turns and the decision cleared them; the report says
    "0/5", so a clear cannot be read as the empty no-op.  The recall's
    denominator is the rest of the log — the whole set a recall condition
    filters — so "recalled 0/90" says the search had 90 turns to draw from.
    """
    report = rebuild_report(
        keep_in_hand=0,
        in_hand=5,
        recalled_pool=0,
        outside=90,
        final_keep=0,
        rerank="",
        tokens="1,653 (0.2%)",
    )

    assert report == (
        "keep in hand 0/5, recalled 0/90, final keep 0, "
        "estimated message tokens ~1,653 (0.2%)."
    )


def test_a_recalled_turn_the_screen_dropped_is_visible_in_the_report() -> None:
    """`recalled 1/346` beside `final keep 1` says the screen dropped the recall.

    A report whose recalled count were the final selection would read
    `recalled 0` here and hide whether the funnel found anything.
    """
    report = rebuild_report(
        keep_in_hand=1,
        in_hand=1,
        recalled_pool=1,
        outside=346,
        final_keep=1,
        rerank="",
        tokens="1,880 (0.3%)",
    )

    assert report == (
        "keep in hand 1/1, recalled 1/346, final keep 1, "
        "estimated message tokens ~1,880 (0.3%)."
    )


def test_one_result_does_not_answer_two_calls_with_one_id() -> None:
    """**A result closes the nearest call, not every call that shares its id.**

    Two stored rows from another build can repeat an id; a single result after
    both used to be read as answering both, leaving the first assistant
    message's call unanswered — the repair skipping the state it exists for.
    """
    messages = [call("x"), call("x"), answer("x")]

    repaired = consistent(messages)

    assert repaired == [call("x"), repair("x"), call("x"), answer("x")]
    assert consistent(repaired) == repaired, "and the repair is idempotent"


def test_the_decision_reads_the_conversation_text_not_its_tool_trajectory() -> None:
    """One-shot decisions read what was said, not how it was produced.

    A turn's tool calls, results and reasoning are the past run's trace — and
    every turn carries a past `_context_rebuild` pair.  The text copy keeps the
    system prompt, the person's messages and the model's answers (footnotes
    included), drops the rest, and never touches the agent's own list.
    """
    rebuild = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": CONTEXT_REBUILD,
            "arguments": '{"keep": {"turn_ids": []}, "recall": {}}',
        },
    }
    search = {
        "id": "call_2",
        "type": "function",
        "function": {"name": "turn_search", "arguments": "{}"},
    }
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": 'question [TURN:{"turn_id": 1}]'},
        {
            "role": "assistant",
            "content": "reasoning text",
            "thinking": "hidden",
            "tool_calls": [rebuild, search],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "keep in hand 0/1"},
        {"role": "tool", "tool_call_id": "call_2", "content": "results"},
        {"role": "assistant", "content": None, "tool_calls": [rebuild]},
        {"role": "assistant", "content": "the answer"},
        {"role": "user", "content": 'next [TURN:{"turn_id": 2}]'},
    ]

    text = conversation_text(messages)

    assert text == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": 'question [TURN:{"turn_id": 1}]'},
        {"role": "assistant", "content": "reasoning text"},
        {"role": "assistant", "content": "the answer"},
        {"role": "user", "content": 'next [TURN:{"turn_id": 2}]'},
    ]
    assert messages[2]["tool_calls"] == [rebuild, search], (
        "the agent's list is untouched"
    )
    assert messages[2]["thinking"] == "hidden"


def test_the_selector_view_drops_past_decision_pairs_and_keeps_the_rest() -> None:
    """A past decision pair is not an example; the rest of the view is its work."""
    rebuild = {
        "id": "r1",
        "type": "function",
        "function": {"name": CONTEXT_REBUILD, "arguments": "{}"},
    }
    compact = {
        "id": "c1",
        "type": "function",
        "function": {"name": CONTEXT_COMPACT, "arguments": "{}"},
    }
    search = {
        "id": "s1",
        "type": "function",
        "function": {"name": "turn_search", "arguments": "{}"},
    }
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": None, "tool_calls": [rebuild]},
        {"role": "tool", "tool_call_id": "r1", "content": "keep in hand 0/1"},
        {"role": "assistant", "content": None, "tool_calls": [compact]},
        {"role": "tool", "tool_call_id": "c1", "content": "hides nothing"},
        {
            "role": "assistant",
            "content": "text beside",
            "tool_calls": [dict(rebuild, id="r2"), search],
        },
        {"role": "tool", "tool_call_id": "r2", "content": "dropped"},
        {"role": "tool", "tool_call_id": "s1", "content": "found"},
        {
            "role": "assistant",
            "content": "a note",
            "tool_calls": [dict(compact, id="c2")],
        },
    ]

    kept = without_decision_pairs(messages)

    assert [message["role"] for message in kept] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert kept[2]["content"] == "text beside"
    assert [call["id"] for call in kept[2]["tool_calls"]] == ["s1"]
    assert kept[3] == {"role": "tool", "tool_call_id": "s1", "content": "found"}
    assert kept[4] == {"role": "assistant", "content": "a note"}
    assert messages[2]["tool_calls"] == [rebuild], "the agent's view is untouched"


def test_a_turn_interrupted_note_round_trips_and_refuses_another_marker() -> None:
    """The harness's closing notes read back as their own reason only."""
    cancelled = turn_interrupted_note("cancelled")
    assert turn_interrupted_reason(cancelled) == "cancelled"
    assert turn_failed_error(cancelled) is None
    stopped = turn_interrupted_note("broken", by="harness")
    assert turn_interrupted_reason(stopped) == "broken"
    assert '{"by": "harness", "reason": "broken"}' in stopped
    failed = turn_failed_note("RuntimeError: boom")
    assert turn_interrupted_reason(failed) is None
    assert turn_interrupted_reason("not a marker") is None
    assert turn_interrupted_reason(None) is None
