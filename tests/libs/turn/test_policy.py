"""The context policy seam: production's dual-granularity kind and the registry."""

from __future__ import annotations

from typing import Any

import pytest

from slife2.libs.harness import dumps
from slife2.libs.live_context import (
    build_messages_policy,
    messages_policy_kinds,
)
from slife2.libs.live_context.kinds.dual_granularity import (
    DUAL_GRANULARITY,
    DualGranularityPolicy,
    DualGranularitySettings,
    compact,
)
from slife2.libs.turn.context import messages_from_turns
from slife2.libs.turn.messages import Message, ToolCall
from slife2.libs.turn.policy import (
    AUTOLOAD_UNLOAD,
    KEEP_HEAD_DUMP,
    KEEP_HEAD_TAIL_DUMP,
    TOOL_LOAD_POLICY_KINDS,
    TOOL_RESULT_POLICY_KINDS,
    AutoloadUnloadPolicy,
    KeepHeadDumpPolicy,
    KeepHeadTailDumpPolicy,
    ToolLoadSettings,
    ToolResultSettings,
    build_tool_load_policy,
    build_tool_result_policy,
    tool_load_policy_kinds,
    tool_result_policy_kinds,
)
from slife2.libs.turn.tokens import estimate_turn_tokens

pytestmark = pytest.mark.unit


def _turn(turn_id: int, text: str) -> dict[str, Any]:
    return {
        "turn_id": turn_id,
        "created_at": "2026-12-25T10:00:00+08:00",
        "completed_at": "2026-12-25T10:00:01+08:00",
        "channel": "tui",
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": text},
        ],
    }


def test_the_dual_granularity_policy_is_the_shipped_arithmetic() -> None:
    """Every method reproduces the expression the rebuild used before the seam."""
    policy = DualGranularityPolicy()
    assert policy.name == "dual_granularity" and policy.kind == "dual_granularity"
    assert policy.settings.ceiling == 0.8
    assert policy.settings.compact_at == 0.9
    assert (
        policy.recall_budget(prompt_window=1000, base_cost=300, ceiling=0.8)
        == int(1000 * 0.8) - 300
    )
    assert policy.turn_cost(_turn(1, "hello")["messages"]) == estimate_turn_tokens(
        _turn(1, "hello")["messages"]
    )
    costs = {1: 10, 2: 50}
    # A question skips the turn too large to fit and buys the smaller one after
    # it; a period stops at the first that does not fit.
    assert policy.fit([2, 1], costs, 40, question=True) == [1]
    assert policy.fit([2, 1], costs, 40, question=False) == []


def test_the_dual_granularity_policy_renders_the_one_builder() -> None:
    rows = [_turn(1, "first"), _turn(2, "second")]
    head = {"role": "system", "content": "You are jack."}
    assert DUAL_GRANULARITY.render(rows, head=head) == messages_from_turns(
        rows, head=head, message_id=DUAL_GRANULARITY.turn_message_id
    )


def test_the_policy_owns_the_message_id_scheme() -> None:
    """**The live ids are the policy's, not a caller's convention.**

    A message's id on a saved turn, the id the running turn's events carry,
    the `_context_compact` schema that describes the annotation, the ids the
    view offers and the view-check of a selection all answer from the one
    selected definition."""
    assert DUAL_GRANULARITY.turn_message_id(7, 3) == "7.3"
    messages = [
        Message(role="system", content="sys"),
        Message(role="user", content="old", mid="7.0"),
        Message(role="user", content="now"),
        Message(role="tool", content="ok", tool_call_id="c1"),
    ]
    assert DUAL_GRANULARITY.live_id(messages, 1) == "7.0"
    assert DUAL_GRANULARITY.live_id(messages, 2) == "cur.0"
    assert DUAL_GRANULARITY.live_id(messages, 3) == "cur.1"
    assert DUAL_GRANULARITY.live_id(messages, 4) == "cur.2"
    schema = DUAL_GRANULARITY.compact_schema()
    assert schema == compact.live_schema()
    assert schema == DUAL_GRANULARITY.compact_schema()
    view = DUAL_GRANULARITY.compact_view(messages, set())
    assert DUAL_GRANULARITY.compact_selectable(view) == ["cur.1"]
    assert DUAL_GRANULARITY.compact_unknown(["cur.1"], ["7.0", "9.9"]) == [
        "7.0",
        "9.9",
    ]


def test_the_dual_granularity_policy_compacts_with_the_shipped_view_rules() -> None:
    """The compaction half is the view, the due check, the exchange rule and
    the estimate the live turn ran on before the contract covered compaction."""
    messages = [
        Message(role="system", content="you are jack"),
        Message(role="user", content="old", mid="7.0"),
        Message(role="user", content="now"),
        Message(
            role="assistant",
            content=None,
            mid="cur.1",
            tool_calls=[ToolCall(id="c1", name="fake__echo")],
        ),
        Message(role="tool", content="ok", mid="cur.2", tool_call_id="c1"),
    ]
    hidden = {"7.0"}

    assert DUAL_GRANULARITY.compact_view(messages, hidden) == compact.view(
        messages, hidden
    )

    asked = DUAL_GRANULARITY.compact_due(
        messages,
        hidden,
        last_tokens=900,
        prompt_window=1000,
        compact_at=0.9,
        held=False,
    )
    assert asked is not None
    view, candidates = asked
    assert candidates == ["cur.1", "cur.2"]
    # Below the threshold, or after a held pass, the same view is not asked.
    for facts in (
        {"last_tokens": 899, "compact_at": 0.9, "held": False},
        {"last_tokens": 900, "compact_at": 0.0, "held": False},
        {"last_tokens": 900, "compact_at": 0.9, "held": True},
    ):
        assert (
            DUAL_GRANULARITY.compact_due(messages, hidden, prompt_window=1000, **facts)
            is None
        ), facts

    # A half-named exchange stays whole; naming both members drops both.
    assert DUAL_GRANULARITY.compact_apply(view, hidden, ["cur.2"]) == (
        [],
        [["cur.1", "cur.2"]],
    )
    assert DUAL_GRANULARITY.compact_apply(view, hidden, ["cur.1", "cur.2"]) == (
        ["cur.1", "cur.2"],
        [],
    )
    # An id already hidden asks for the same view and is not counted again.
    assert DUAL_GRANULARITY.compact_apply(view, {"cur.1"}, ["cur.1", "cur.2"]) == (
        ["cur.2"],
        [],
    )
    assert DUAL_GRANULARITY.compact_usage(messages, hidden, 1000) == compact.view_usage(
        messages, hidden, 1000
    )


def test_a_definition_carries_a_name_kind_and_settings() -> None:
    tight = build_messages_policy(
        "dual_granularity_tight", "dual_granularity", DualGranularitySettings(ceiling=0.6)
    )
    assert tight.name == "dual_granularity_tight"
    assert tight.kind == "dual_granularity"
    assert tight.settings.ceiling == 0.6
    assert isinstance(tight, DualGranularityPolicy)


def test_the_registry_names_and_builds_kinds() -> None:
    assert messages_policy_kinds() == ("dual_granularity", "message_granularity")
    assert isinstance(
        build_messages_policy("p", "dual_granularity", DualGranularitySettings()),
        DualGranularityPolicy,
    )
    assert TOOL_LOAD_POLICY_KINDS == {"autoload_unload": AutoloadUnloadPolicy}
    assert tool_load_policy_kinds() == ("autoload_unload",)
    assert TOOL_RESULT_POLICY_KINDS == {
        "keep_head_dump": KeepHeadDumpPolicy,
        "keep_head_tail_dump": KeepHeadTailDumpPolicy,
    }
    assert tool_result_policy_kinds() == ("keep_head_dump", "keep_head_tail_dump")


def test_the_tool_surfaces_have_their_shipped_definitions() -> None:
    assert AUTOLOAD_UNLOAD.name == "default"
    assert AUTOLOAD_UNLOAD.kind == "autoload_unload"
    assert AUTOLOAD_UNLOAD.settings.threshold == 100
    assert KEEP_HEAD_DUMP.name == "keep_head_dump"
    assert KEEP_HEAD_DUMP.kind == "keep_head_dump"
    assert KEEP_HEAD_DUMP.settings.bytes == 32_768
    assert KEEP_HEAD_TAIL_DUMP.name == "keep_head_tail_dump"
    assert KEEP_HEAD_TAIL_DUMP.kind == "keep_head_tail_dump"
    assert KEEP_HEAD_TAIL_DUMP.settings.bytes == 32_768

    load_policy = build_tool_load_policy(
        "tight", "autoload_unload", ToolLoadSettings(threshold=20)
    )
    assert load_policy.name == "tight" and load_policy.settings.threshold == 20
    assert isinstance(load_policy, AutoloadUnloadPolicy)

    result_policy = build_tool_result_policy(
        "wide", "keep_head_dump", ToolResultSettings(bytes=4096)
    )
    assert result_policy.name == "wide" and result_policy.settings.bytes == 4096
    assert isinstance(result_policy, KeepHeadDumpPolicy)

    tail_policy = build_tool_result_policy(
        "both_ends", "keep_head_tail_dump", ToolResultSettings(bytes=4096)
    )
    assert tail_policy.name == "both_ends"
    assert tail_policy.kind == "keep_head_tail_dump"
    assert tail_policy.settings.bytes == 4096
    assert isinstance(tail_policy, KeepHeadTailDumpPolicy)


def test_the_tool_result_kinds_own_the_fitting() -> None:
    """Each kind fits the over-budget result with its own rule."""
    text = "\n".join(f"line {number}" for number in range(1, 3001))
    facts = {
        "call": "c1",
        "text": text,
        "where": "agents/jack/cabinet/dumps/c1.md",
        "size": len(text) + 1,
        "budget": 2_048,
    }
    head = build_tool_result_policy(
        "head", "keep_head_dump", ToolResultSettings(bytes=2_048)
    )
    both = build_tool_result_policy(
        "both", "keep_head_tail_dump", ToolResultSettings(bytes=2_048)
    )
    assert head.fit(**facts) == dumps.window(**facts)
    assert both.fit(**facts) == dumps.head_tail(**facts)
    assert "omitted in the middle" not in head.fit(**facts)
    assert "omitted in the middle" in both.fit(**facts)


def test_an_unknown_kind_names_the_known_ones() -> None:
    with pytest.raises(
        ValueError,
        match="messages.live_context: unknown policy kind 'nope'.*known kinds",
    ):
        build_messages_policy("p", "nope", DualGranularitySettings())
    with pytest.raises(
        ValueError, match="tool_schema.tool_load: unknown policy kind 'nope'"
    ):
        build_tool_load_policy("p", "nope", ToolLoadSettings())
    with pytest.raises(
        ValueError, match="messages.tool_result: unknown policy kind 'nope'"
    ):
        build_tool_result_policy("p", "nope", ToolResultSettings())
