"""The context policy seam: production's whole-turn kind and the registry."""

from __future__ import annotations

from typing import Any

import pytest

from slife2.libs.turn import context as decisions
from slife2.libs.turn.policy import (
    POLICY_KINDS,
    WHOLE_TURN,
    PolicySettings,
    WholeTurnPolicy,
    build_policy,
    policy_kinds,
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


def test_the_whole_turn_policy_is_the_shipped_arithmetic() -> None:
    """Every method reproduces the expression the rebuild used before the seam."""
    policy = WholeTurnPolicy()
    assert policy.name == "whole_turn" and policy.kind == "whole_turn"
    assert policy.settings.ceiling == 0.8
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


def test_the_whole_turn_policy_renders_the_one_builder() -> None:
    rows = [_turn(1, "first"), _turn(2, "second")]
    head = {"role": "system", "content": "You are jack."}
    assert WHOLE_TURN.render(rows, head=head) == decisions.consistent(
        decisions.messages_from_turns(rows, head=head)
    )


def test_a_definition_carries_a_name_kind_and_settings() -> None:
    tight = build_policy("whole_turn_tight", "whole_turn", PolicySettings(ceiling=0.6))
    assert tight.name == "whole_turn_tight"
    assert tight.kind == "whole_turn"
    assert tight.settings.ceiling == 0.6
    assert isinstance(tight, WholeTurnPolicy)


def test_the_registry_names_and_builds_kinds() -> None:
    assert POLICY_KINDS == {"whole_turn": WholeTurnPolicy}
    assert "whole_turn" in policy_kinds()


def test_an_unknown_kind_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="unknown policy kind 'nope'.*known kinds"):
        build_policy("p", "nope", PolicySettings())
