"""The kinds' live-state codecs: the kind-stamped persisted payload.

**The store is policy-transparent** — it keeps one opaque JSON value in the
existing `context.turn_ids` column (§8.1).  The kind whose state it is stamps
its own kind beside its state (`encode_state`), decodes its envelope and its
own bare state object, refuses a payload stamped for another kind with the
remedy, and the dual kind alone reads the pre-stamp bare turn-id list as its
own state so an existing turn store opens unchanged.
"""

from __future__ import annotations

import pytest

from slife2.libs.live_context.kinds.dual_granularity import DUAL_GRANULARITY
from slife2.libs.live_context.kinds.dual_granularity.runtime import (
    DualLiveState,
)
from slife2.libs.live_context.kinds.message_granularity import (
    MESSAGE_GRANULARITY,
)
from slife2.libs.live_context.kinds.message_granularity.runtime import MGState
from slife2.libs.live_context.registry import kind_runtime

pytestmark = pytest.mark.unit


def dual():
    return kind_runtime(DUAL_GRANULARITY)


def mg():
    return kind_runtime(MESSAGE_GRANULARITY)


# ── dual_granularity ─────────────────────────────────────────────────────────


def test_the_dual_payload_stamps_its_kind_around_turn_ids() -> None:
    runtime = dual()
    state = runtime.fresh_state()
    runtime.on_turn_saved(state, 4, [object()])
    assert runtime.encode_state(state) == {
        "kind": "dual_granularity",
        "state": {"turn_ids": [4]},
    }
    assert runtime.decode_state(runtime.encode_state(state)) == DualLiveState(
        turn_ids=[4]
    )
    # A direct caller's bare state object reads the same.
    assert runtime.decode_state({"turn_ids": [1, 2]}).turn_ids == [1, 2]
    assert runtime.decode_state(None) == DualLiveState()


def test_the_dual_codec_reads_the_legacy_bare_list_as_its_state() -> None:
    """A pre-stamp `turn_ids` list is the dual state — the same schema, no migration."""
    runtime = dual()
    assert runtime.decode_state([1, 2]).turn_ids == [1, 2]
    assert runtime.decode_state([]).turn_ids == []


def test_the_dual_initial_state_normalises_turn_ids() -> None:
    """The eval lane's starting state follows the same id rule as a stored list."""
    runtime = dual()
    assert runtime.initial_state([3, 1, 3], {}).turn_ids == [3, 1]


def test_a_dual_payload_stamped_for_another_kind_is_refused_with_the_remedy() -> None:
    runtime = dual()
    with pytest.raises(ValueError, match="message_granularity") as raised:
        runtime.decode_state(
            {"kind": "message_granularity", "state": {"kept": ["1.0"]}}
        )
    message = str(raised.value)
    assert "dual_granularity" in message
    assert "switch context.yaml back" in message
    assert "agents/**/turns.db" in message


@pytest.mark.parametrize(
    "damaged",
    [
        [True],
        ["7"],
        [3.9],
        [None],
        {"turn_ids": [True]},
        {"turn_ids": ["7"]},
        {"turn_ids": "1"},
        {"turn_ids": [1], "extra": 1},
        {"kind": "dual_granularity"},
        {"kind": "", "state": {"turn_ids": []}},
        "not a state",
    ],
)
def test_a_damaged_dual_state_is_refused_rather_than_coerced(damaged) -> None:
    """A parsed value is not yet a list of turn ids; coercions would invent turns.

    `bool` is an `int` (`true` would become turn 1), floats truncate, a mapping
    iterates its keys, and a numeric string is not what the payload's writer
    wrote.
    """
    with pytest.raises(ValueError):
        dual().decode_state(damaged)


def test_a_dual_turn_id_no_row_can_have_is_dropped_and_counted() -> None:
    """An integer past SQLite's range names no row: dropped, the list stands."""
    assert dual().decode_state([1, 9223372036854775808]).turn_ids == [1]
    assert (
        dual()
        .decode_state({"kind": "dual_granularity", "state": {"turn_ids": [1, 2**70]}})
        .turn_ids
        == [1]
    )


# ── message_granularity ──────────────────────────────────────────────────────


def test_the_message_payload_stamps_its_kind_around_kept_addresses() -> None:
    runtime = mg()
    state = runtime.fresh_state()
    runtime.on_turn_saved(state, 4, [object(), object(), object()])
    assert runtime.encode_state(state) == {
        "kind": "message_granularity",
        "state": {"kept": ["4.0", "4.1", "4.2"]},
    }
    assert runtime.decode_state(runtime.encode_state(state)) == MGState(
        kept=["4.0", "4.1", "4.2"]
    )
    assert runtime.decode_state({"kept": ["4.0", "4.2"]}) == MGState(
        kept=["4.0", "4.2"]
    )
    assert runtime.decode_state(None) == MGState()


def test_a_message_payload_stamped_for_another_kind_is_refused_with_the_remedy() -> (
    None
):
    runtime = mg()
    with pytest.raises(ValueError, match="dual_granularity") as raised:
        runtime.decode_state(
            {"kind": "dual_granularity", "state": {"turn_ids": [1]}}
        )
    message = str(raised.value)
    assert "message_granularity" in message
    assert "switch context.yaml back" in message
    assert "agents/**/turns.db" in message
    with pytest.raises(ValueError, match="holding kept"):
        runtime.decode_state([1, 2]), "the dual legacy list is not this kind's state"


@pytest.mark.parametrize(
    "damaged",
    [
        {"kept": "[1.0]"},
        {"kept": [1]},
        {"kept": ["cur.0"]},
        {"kept": ["nope"]},
        {"kept": [True]},
        {"kept": ["1.0"], "extra": 1},
        {"kind": "message_granularity"},
        {"kind": "", "state": {"kept": []}},
        ["1.0"],
    ],
)
def test_a_damaged_message_state_is_refused_rather_than_coerced(damaged) -> None:
    with pytest.raises(ValueError, match="kept|state"):
        mg().decode_state(damaged)
