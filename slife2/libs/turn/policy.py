"""The mechanical half of a context rebuild, as one injectable policy.

**The rebuild has two halves.**  The decision model judges what the current work
needs — keep these turns, recall those; that half is an LLM call already reached
through a seam (`DecisionModel`, `Selector`, `Screener`).  What is left is
arithmetic: how large a recall budget the kept turns leave, which candidates fit
it, and how a selected turn is rendered into messages.  That half used to live
inline in `slife2.plugins.context.server`, reachable only by editing the
plugin.  It is a value here so the live path and the offline replay
(`slife2.lab.replay`) run the *same* code instead of two copies.

**The policy is selected by configuration, and nothing else.**  A home's
`context.policy` (`slife2.yaml` in production, `context.yaml` in a development
checkout) names the policy the rebuild runs; a policy added to `POLICIES` is
available to both without touching the plugin.  Production's shipped selection
is `whole_turn`: a turn is one unit of cost, membership and rendering — its
whole stored row is estimated, the recall buys whole turns in rank order, and
the messages are the row rendered with its footnote.  A research policy is a
separate implementation, registered here and selected in the development
checkout only (`slife2.lab.context_config`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from slife2.libs.turn import context as decisions
from slife2.libs.turn.tokens import estimate_turn_tokens


class ContextPolicy(Protocol):
    """What a policy decides: a turn's cost, the recall budget, the fit, the render.

    The methods are pure: nothing here reads the store, calls a model or knows
    the clock.  A policy that is not that is a policy a replay cannot reproduce.
    """

    @property
    def name(self) -> str:
        """The policy's name, as `context.policy` and a trace event spell it."""
        ...

    def turn_cost(self, messages: Sequence[Mapping[str, Any]]) -> int:
        """What one turn costs the context, in estimated tokens."""
        ...

    def recall_budget(
        self, *, prompt_window: int, base_cost: int, ceiling: float
    ) -> int:
        """What the recall may spend, once the kept turns are paid for."""
        ...

    def fit(
        self,
        ranked: Sequence[int],
        costs: Mapping[int, int],
        budget: int,
        *,
        question: bool,
    ) -> list[int]:
        """Which of the ranked candidates the budget buys, in time order."""
        ...

    def render(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        head: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """The messages the selected turns contribute to the context."""
        ...


@dataclass(frozen=True)
class WholeTurnPolicy:
    """The shipped policy: one stored turn, bought and rendered whole.

    Every method is the expression the rebuild used before the seam existed —
    `int(prompt_window * ceiling) - base_cost`, `fit_budget` for a question and
    `fit_window` for a period, `consistent(messages_from_turns(...))` — so
    selecting it changes nothing an agent or an operator can observe.
    """

    name: str = "whole_turn"

    def turn_cost(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return estimate_turn_tokens(messages)

    def recall_budget(
        self, *, prompt_window: int, base_cost: int, ceiling: float
    ) -> int:
        return int(prompt_window * ceiling) - base_cost

    def fit(
        self,
        ranked: Sequence[int],
        costs: Mapping[int, int],
        budget: int,
        *,
        question: bool,
    ) -> list[int]:
        fit = decisions.fit_budget if question else decisions.fit_window
        return fit(ranked, costs, budget)

    def render(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        head: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return decisions.consistent(decisions.messages_from_turns(rows, head=head))


#: Production's shipped policy.  One object because it carries no state.
WHOLE_TURN = WholeTurnPolicy()

#: Every policy a configuration may select, by name.
POLICIES: dict[str, ContextPolicy] = {WHOLE_TURN.name: WHOLE_TURN}


def policy_names() -> tuple[str, ...]:
    """The registered names, sorted — what an unknown name is refused with."""
    return tuple(sorted(POLICIES))


def policy_named(name: str) -> ContextPolicy:
    """The policy *name* names.

    Raises:
        ValueError: If no policy carries that name, naming the known ones.
    """
    found = POLICIES.get(name)
    if found is None:
        known = ", ".join(policy_names())
        raise ValueError(f"unknown policy {name!r}; known policies: {known}")
    return found
