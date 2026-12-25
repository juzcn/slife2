"""The mechanical half of a context rebuild, as one injectable policy.

**The rebuild has two halves.**  The decision model judges what the current work
needs — keep these turns, recall those; that half is an LLM call already reached
through a seam (`DecisionModel`, `Selector`, `Screener`).  What is left is
arithmetic: how large a recall budget the kept turns leave, which candidates fit
it, and how a selected turn is rendered into messages.  That half used to live
inline in `slife2.plugins.context.server`, reachable only by editing the
plugin.  It is a value here so the live path and the offline replay
(`slife2.lab.replay`) run the *same* code instead of two copies.

**A policy definition is a kind plus its parameters, and `context.policy`
selects one by name.**  `context.yaml` (a home file beside `slife2.yaml`,
`slife2.libs.host.context_config`) holds the named definitions; `slife2.yaml`'s
`context.policy` says which one this home runs.  The same kind may be defined
more than once with different parameters — `whole_turn` and `whole_turn_tight`
are two selectable, comparable policies — and a new kind is registered here
with `POLICY_KINDS`.  The shipped definition of `whole_turn` reproduces the
behaviour the rebuild had before the seam existed: a turn is one unit of cost,
membership and rendering — its whole stored row is estimated, the recall buys
whole turns in rank order, and the messages are the row rendered with its
footnote.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from slife2.libs.turn import context as decisions
from slife2.libs.turn.tokens import estimate_turn_tokens


@dataclass(frozen=True)
class PolicySettings:
    """The rebuild parameters one policy definition carries.

    The five knobs a definition in `context.yaml` writes under its policy
    name.  They are the definition's, not the home's: two definitions of the
    same kind with different settings are two policies the home may select
    between (`context.policy`) and the replay may compare.  `keyword_weight` is
    also what `turn_search` fuses on, so the model's own search and the
    rebuild's recall read one weight.
    """

    #: The fraction of the model's **prompt budget** (`prompt_window` — the
    #: window minus the completion request) a recall may top the kept turns up
    #: to.  The kept turns are the conversation's in-hand context and are never
    #: cut; the recall spends what they leave below the ceiling, and nothing at
    #: all when they already reach it.
    ceiling: float = 0.8
    #: How many candidates **each leg of the rebuild's recall** retrieves.  The
    #: fused pool is their union — twice this for one question, more for
    #: several — and the store does not cut it; the two floors and the token
    #: budget decide membership.  The store's page bound (`MAX_PAGE`, 200) caps
    #: each leg.  `turn_search` has a page of its own and reads none of this.
    recall_page_limit: int = 80
    #: The similarity a *measured* candidate must reach to be recalled.  **A
    #: filter, not an ordering**: a candidate below it is dropped whether or not
    #: the rest of the ranking would have selected it.  The keyword leg is
    #: exempt: it has no similarity to measure, and an exact match is a stronger
    #: signal than a cosine neighbourhood.
    #:
    #: **A cosine floor belongs to the embedding model, not to the design.**
    #: bge-m3 scores unrelated same-domain text near 0.5 on the project's own
    #: turn log, so 0.45 gates nothing and 0.52 is above that noise floor.
    min_similarity: float = 0.52
    #: Weighted RRF's weight on the keyword leg; the meaning leg is always 1.0.
    #: Start equal and lower it only against a labelled set — a weight is a
    #: belief about the corpus until it is measured.  `0` leaves the leg out.
    #: Read by the rebuild's recall and `turn_search`; the *order* the rebuild
    #: runs on is the reranker's when one is configured, so there it only
    #: shapes the pool the ranker sees.
    keyword_weight: float = 1.0
    #: The cross-encoder score a candidate must reach to stay in the selection,
    #: in 0–1.  **A filter, not an ordering**: what the ranker returned below it
    #: is dropped; its order is used only by the token budget.  `0.0` keeps
    #: whatever the reranker returned (it still reorders, and the order only
    #: matters where the token budget cuts); the shipped `0.3` keeps the turns a
    #: recall needs (0.37–1.0 on this project's log) and drops the incidental
    #: tail (0.00–0.24).  The scale belongs to the reranker, so calibrate it like
    #: `min_similarity` rather than copying a number from another model.  Every
    #: candidate in the fused recall pool (each leg's `recall_page_limit`, 80 by
    #: default) is reranked, so a hit RRF put low is still judged.
    rerank_min_score: float = 0.3


class ContextPolicy(Protocol):
    """What a policy decides: a turn's cost, the recall budget, the fit, the render.

    The methods are pure: nothing here reads the store, calls a model or knows
    the clock.  A policy that is not that is a policy a replay cannot reproduce.
    """

    @property
    def name(self) -> str:
        """The definition's name, as `context.policy` and a trace event spell it."""
        ...

    @property
    def kind(self) -> str:
        """The implementation's name, as `kind:` in a `context.yaml` definition."""
        ...

    @property
    def settings(self) -> PolicySettings:
        """The definition's parameters."""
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
    """The shipped kind: one stored turn, bought and rendered whole.

    Every method is the expression the rebuild used before the seam existed —
    `int(prompt_window * ceiling) - base_cost`, `fit_budget` for a question and
    `fit_window` for a period, `consistent(messages_from_turns(...))` — so a
    definition selecting it changes nothing an agent or an operator can observe.
    """

    name: str = "whole_turn"
    settings: PolicySettings = field(default_factory=PolicySettings)

    @property
    def kind(self) -> str:
        return "whole_turn"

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


#: Production's shipped definition, for a config that names no file (the
#: loader's test base) and for the built-in `whole_turn` definition.
WHOLE_TURN = WholeTurnPolicy()

#: Every policy kind a `context.yaml` definition may name, by its `kind:`.
POLICY_KINDS: dict[str, Callable[[str, PolicySettings], ContextPolicy]] = {
    WHOLE_TURN.kind: WholeTurnPolicy,
}


def policy_kinds() -> tuple[str, ...]:
    """The registered kinds, sorted — what an unknown kind is refused with."""
    return tuple(sorted(POLICY_KINDS))


def build_policy(name: str, kind: str, settings: PolicySettings) -> ContextPolicy:
    """One named policy definition: *name* over the *kind* implementation.

    Raises:
        ValueError: If *kind* is not registered, naming the known kinds.
    """
    builder = POLICY_KINDS.get(kind)
    if builder is None:
        known = ", ".join(policy_kinds())
        raise ValueError(f"unknown policy kind {kind!r}; known kinds: {known}")
    return builder(name, settings)
