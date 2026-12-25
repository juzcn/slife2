"""The mechanical half of context engineering, as one injectable policy.

**A policy is a dual-granularity contract: a turn-granularity rebuild and a
message-granularity compaction, used together.**  The rebuild decides what the
conversation brings from the log — a turn is the unit of cost, membership and
rendering — and the compaction decides what the running turn's model is sent —
a message is the unit of the live view.  Each half has an LLM judgement on one
side and arithmetic on the other.  The rebuild's judgement is the decision
model (`DecisionModel`, `Selector`, `Screener`); its mechanical half is how
large a recall budget the kept turns leave, which candidates fit it, and how a
selected turn is rendered into messages — that used to live inline in
`slife2.plugins.context.server`, reachable only by editing the plugin.  The
compaction's judgement is the live selector; its mechanical half is when the
pass is due, how the view is rendered with its live ids, which selected
messages the turn hides, and what the view it leaves is estimated to cost.
Both halves are values here so the live path and the offline replay
(`slife2.lab.replay`) run the *same* code instead of two copies.

**A policy definition is a kind plus its parameters, and `context.policy`
selects one by name.**  `context.yaml` (a home file beside `slife2.yaml`,
`slife2.libs.host.context_config`) holds the named definitions; `slife2.yaml`'s
`context.policy` says which one this home runs.  The same kind may be defined
more than once with different parameters — `dual_granularity` and
`dual_granularity_tight` are two selectable, comparable policies — and a new
kind is registered here with `POLICY_KINDS`.  The shipped definition of
`dual_granularity` reproduces the behaviour both halves had before the seam
existed: a turn is one unit of cost, membership and rendering — its whole
stored row is estimated, the recall buys whole turns in rank order, and the
messages are the row rendered with its footnote — while the live view is the
conversation minus what a compaction hid, asked for when the last measured call
crosses `compact_at`, dropping whole tool exchanges only, and priced as the
view left after the hiding.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from slife2.libs.turn import compact
from slife2.libs.turn import context as decisions
from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_turn_tokens


@dataclass(frozen=True)
class PolicySettings:
    """The parameters one policy definition carries.

    The six knobs a definition in `context.yaml` writes under its policy
    name — the rebuild's and the compaction's together.  They are the
    definition's, not the home's: two definitions of the same kind with
    different settings are two policies the home may select between
    (`context.policy`) and the replay may compare.  `keyword_weight` is also
    what `turn_search` fuses on, so the model's own search and the rebuild's
    recall read one weight.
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
    #: The fraction of the **prompt budget** (`prompt_window` — the window minus
    #: the completion request) at which a turn compacts its own live view, or
    #: **0 for a manual-only `_context_compact`**.  The compaction half's
    #: threshold, so it belongs with the rest of the policy: the conversation
    #: snapshots it when it starts, the same moment and the same reason as
    #: `AgentSettings.max_iterations`, and hands that figure to the policy on
    #: every due check (the policy definition's value is where the snapshot
    #: comes from).
    compact_at: float = 0.9


class ContextPolicy(Protocol):
    """What a policy decides: the turn-granularity rebuild and the message-granularity compaction.

    The two halves are one contract because they govern the same context at two
    units: the rebuild chooses whole turns of the log, the compaction chooses
    whole messages of the live view.  The methods are pure: nothing here reads
    the store, calls a model or knows the clock.  A policy that is not that is a
    policy a replay cannot reproduce.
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

    def compact_view(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        *,
        annotate_assistant: bool = False,
    ) -> list[Message]:
        """The messages the model is sent: the conversation minus what was hidden."""
        ...

    def compact_due(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        *,
        last_tokens: int,
        prompt_window: int,
        compact_at: float,
        held: bool,
    ) -> tuple[list[Message], list[str]] | None:
        """The view and candidate ids to ask the selector about, or None when not due.

        `compact_at` is the conversation's threshold — the definition's
        `settings.compact_at` snapshotted when it started — so the policy
        decides whether the last measured call crosses it, and which messages
        the selector is shown and may name.
        """
        ...

    def compact_apply(
        self,
        view: Sequence[Message],
        hidden: Collection[str],
        ids: Sequence[str],
    ) -> tuple[list[str], list[list[str]]]:
        """The selected ids this policy hides, and the exchange groups kept whole.

        `ids` are the selection's ids after the shape and view checks; the
        answer is the ids that newly leave the view (an id already hidden asks
        for the same view and is not counted again) and the tool-exchange
        groups the policy kept whole.
        """
        ...

    def compact_usage(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        prompt_window: int,
    ) -> str:
        """The estimated size of the view after the hiding, as `context_usage` formats it."""
        ...


@dataclass(frozen=True)
class DualGranularityPolicy:
    """The shipped kind: turns are rebuilt whole, messages are compacted from the view.

    The rebuild half is the expression the rebuild used before the seam existed —
    `int(prompt_window * ceiling) - base_cost`, `fit_budget` for a question and
    `fit_window` for a period, `consistent(messages_from_turns(...))` — and the
    compaction half is the expression the live view used: the conversation minus
    the hidden ids (`compact.view`), the due check and projection
    (`compact.due`), the whole-exchange rule (`split_exchanges` over the
    selection), and the estimate of the view left (`view_usage`).  A definition
    selecting it changes nothing an agent or an operator can observe.
    """

    name: str = "dual_granularity"
    settings: PolicySettings = field(default_factory=PolicySettings)

    @property
    def kind(self) -> str:
        return "dual_granularity"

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

    def compact_view(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        *,
        annotate_assistant: bool = False,
    ) -> list[Message]:
        return compact.view(messages, hidden, annotate_assistant=annotate_assistant)

    def compact_due(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        *,
        last_tokens: int,
        prompt_window: int,
        compact_at: float,
        held: bool,
    ) -> tuple[list[Message], list[str]] | None:
        return compact.due(
            messages,
            hidden,
            last_tokens=last_tokens,
            prompt_window=prompt_window,
            compact_at=compact_at,
            held=held,
        )

    def compact_apply(
        self,
        view: Sequence[Message],
        hidden: Collection[str],
        ids: Sequence[str],
    ) -> tuple[list[str], list[list[str]]]:
        held = compact.split_exchanges(view, ids)
        if held:
            kept = {mid for group in held for mid in group}
            drop = [mid for mid in ids if mid not in kept]
        else:
            drop = list(ids)
        applied = [mid for mid in drop if mid not in hidden]
        return applied, held

    def compact_usage(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        prompt_window: int,
    ) -> str:
        return compact.view_usage(messages, hidden, prompt_window)


#: Production's shipped definition, for a config that names no file (the
#: loader's test base) and for the built-in `dual_granularity` definition.
DUAL_GRANULARITY = DualGranularityPolicy()

#: Every policy kind a `context.yaml` definition may name, by its `kind:`.
POLICY_KINDS: dict[str, Callable[[str, PolicySettings], ContextPolicy]] = {
    DUAL_GRANULARITY.kind: DualGranularityPolicy,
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
