"""Progress notifications: a display line that cannot be read is dropped.

`decode` is the one reader of another server's progress stream.  Its contract is
the registered fallback: a line this build has no word for is not shown, not
raised, because a progress stream is display and a turn that dies over a note is
worse than a note nobody saw (SDD Appendix C).  The type checks are the half
that keeps a *readable* JSON line with the wrong field types inside that
contract instead of raising out of the callback.
"""

from __future__ import annotations

import json

import pytest

from slife2.libs.turn.events import (
    ApprovalDelegated,
    ContextRebuilt,
    MessageCutIn,
    ToolCallFinished,
    ToolCallStarted,
    ToolsCounted,
    TurnFinished,
    UsageReported,
    ViewCompacted,
    decode,
    encode,
)
from slife2.libs.turn.messages import Usage

pytestmark = pytest.mark.unit


def test_a_known_line_is_decoded() -> None:
    assert decode(json.dumps({"t": "tools", "n": 2, "l": 1})) == ToolsCounted(
        total=2, loaded=1
    )


def test_a_live_view_change_round_trips() -> None:
    """The two live-view events, and the message ids the exchanges carry."""
    for event in (
        ContextRebuilt((3, 7, 9)),
        ViewCompacted(("12.0", "cur.3")),
        ToolCallStarted("c1", "calc", {"e": "1"}, mid="cur.2"),
        ToolCallFinished("c1", "calc", True, "1", 1, 0, mid="cur.3"),
        MessageCutIn("note", channel="tui", receipt="4", mids=("cur.2", "cur.3")),
    ):
        assert decode(encode(event)) == event


def test_a_view_change_payload_this_build_cannot_read_is_dropped() -> None:
    assert decode(json.dumps({"t": "context_rebuilt", "ids": ["3"]})) is None
    assert decode(json.dumps({"t": "context_rebuilt", "ids": [True]})) is None
    assert decode(json.dumps({"t": "view_compacted", "hidden": [3]})) is None
    assert decode(json.dumps({"t": "cut_in", "d": "x", "c": "tui", "m": [1]})) is None


def test_an_approval_delegation_round_trips() -> None:
    event = ApprovalDelegated("c1", "pay", "ceo", "payment", {"amount": 10})
    assert decode(encode(event)) == event
    # A line with no post is not a delegation to the local window.
    assert (
        decode(json.dumps({"t": "approval_delegated", "id": "c1", "name": "pay"}))
        is None
    )


def test_a_count_with_the_wrong_type_drops_the_line_instead_of_raising() -> None:
    """**A readable line with the wrong type is still unreadable.**  `int("many")`
    used to raise out of `decode` and into the progress callback, where the
    registered answer is to drop the line."""
    assert decode(json.dumps({"t": "tools", "n": "many", "l": 1})) is None
    assert decode(json.dumps({"t": "tools", "n": True, "l": 1})) is None
    assert (
        decode(json.dumps({"t": "tool_start", "name": "x", "iteration": "1"})) is None
    )
    assert decode(json.dumps({"t": "tool_end", "name": "x", "ms": "slow"})) is None


def test_a_usage_breakdown_with_a_string_is_dropped() -> None:
    """`Usage.from_wire` would raise on the string, and a missing key would be a
    number nobody measured."""
    assert decode(json.dumps({"t": "done", "usage": {"prompt_tokens": "ten"}})) is None
    assert decode(json.dumps({"t": "done", "usage": "none"})) is None
    assert decode(json.dumps({"t": "done", "iterations": 3})) is None


def test_a_usage_report_carries_one_calls_counts() -> None:
    """The per-call figure the bar follows, with its own breakdown.

    `last_usage` is what a `TurnFinished` carries as its `last`, so the two
    spellings of one measurement have to read back identically.
    """
    usage = Usage(7, 3, cache_read=2, cache_creation=1)
    line = json.dumps({"t": "usage", "last": usage.to_wire()})
    assert decode(line) == UsageReported(last_usage=usage)

    # A hole is not a zero: every count this build writes, a payload missing one
    # was not written by this build (the rule `_usage_ok` keeps).
    assert decode(json.dumps({"t": "usage", "last": {"prompt_tokens": 7}})) is None


def test_a_line_with_a_hole_is_not_read_as_a_zero() -> None:
    """`encode` writes every count it has, so a missing one is not this build's
    line — and reading the hole as a number would show a figure nobody measured."""
    assert decode(json.dumps({"t": "tools", "n": 3})) is None
    full = {
        "t": "done",
        "d": "ok",
        "iterations": 1,
        "stop": "stop",
        "usage": Usage(10, 20).to_wire(),
        "last": Usage(7, 3).to_wire(),
    }
    assert decode(json.dumps(full)) == TurnFinished(
        text="ok",
        usage=Usage(10, 20),
        last_usage=Usage(7, 3),
        iterations=1,
        stop_reason="stop",
    )
