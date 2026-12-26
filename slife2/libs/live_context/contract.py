"""The `messages.live_context` contract: the policy and runtime seam a kind implements.

**One kind, one library package.**  The surface's selected policy is a value from
`slife2.libs.live_context.registry`; a kind lives in its own package under
`kinds/` and owns its decision schemas, its parses, its tool names and its
message view.  This module is the contract the hosts (the agent server, the
task server, the context plugin and the offline replay) read: a policy's name,
kind, settings and the pure rules that price, fit, render and compact a
conversation.  Nothing here imports a kind; shared code imports this module and
the registry, never a kind package directly.

**A policy is pure.**  Nothing in the contract reads the store, calls a model or
knows the clock, so a replay can reproduce every arithmetic answer from the
recorded inputs.  The orchestration around it — the store, the decision model
call and the live turn — is the hosts'.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from slife2.libs.turn.messages import Message


@dataclass(frozen=True)
class HarnessTool:
    """One harness tool a `messages.live_context` kind owns.

    `role` is what the harness does with the call — `"select"` (the durable
    selection at a turn boundary), `"trim"` (the transient selection over the
    live view) or `"usage"` (the read of the last measured call) — and is the
    stable handle the hosts dispatch on.  `name`, `description` and `schema`
    are the model's.  `helper` is the agent-invisible endpoint that assembles a
    parameterized call's arguments before the harness writes the pair; it is
    empty for a parameterless trigger tool whose decision is asked inside its
    own body.  `model_callable` false keeps the tool out of the model's list.
    """

    role: str
    name: str
    description: str
    schema: Mapping[str, Any]
    helper: str = ""
    model_callable: bool = True


def tool_for(policy: MessagesPolicy, role: str) -> HarnessTool:
    """The policy's tool for *role*; a missing one is a kind that broke the contract."""
    for tool in policy.tools():
        if tool.role == role:
            return tool
    raise KeyError(f"the {policy.kind!r} policy defines no {role!r} tool")


@dataclass(frozen=True)
class MessagesSettings:
    """The parameters one `messages.live_context` policy definition carries.

    The six knobs a definition in `context.yaml` writes under its policy
    name — the rebuild's and the compaction's together.  They are the
    definition's, not the home's: two definitions of the same kind with
    different settings are two policies the surface may select between and the
    replay may compare.  `keyword_weight` is also what `turn_search` fuses on,
    so the model's own search and the rebuild's recall read one weight.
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
    #: snapshots it when it starts and hands that figure to the policy on every
    #: due check (the policy definition's value is where the snapshot comes
    #: from).
    compact_at: float = 0.9


class MessagesPolicy(Protocol):
    """What a `messages.live_context` policy decides: the turn-granularity rebuild and the message-granularity compaction.

    The two halves are one contract because they govern the same context at two
    units: the rebuild chooses whole turns of the log, the compaction chooses
    whole messages of the live view.  The methods are pure: nothing here reads
    the store, calls a model or knows the clock.  A policy that is not that is a
    policy a replay cannot reproduce.
    """

    @property
    def name(self) -> str:
        """The definition's name, as `live_context.policy` and a trace event spell it."""
        ...

    @property
    def kind(self) -> str:
        """The implementation's name, as `kind:` in a `context.yaml` definition."""
        ...

    @property
    def settings(self) -> MessagesSettings:
        """The definition's parameters."""
        ...

    def tools(self) -> tuple[HarnessTool, ...]:
        """The harness tools this kind owns, by role (`select`, `trim`, `usage`)."""
        ...

    def required_tools(self) -> tuple[str, ...]:
        """The tool names a configuration's `tool_schema.tool_load.autoload` must hold."""
        ...

    def model_visible_tools(self) -> tuple[str, ...]:
        """The `_`-prefixed harness tool names the catalogue must let into the model's list."""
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

    def turn_message_id(self, turn_id: int, index: int) -> str:
        """The live id of a saved turn's message at *index*.

        The same scheme `render` stamps onto a rebuilt row and `address_turn`
        stamps when a live turn joins the list, so a historical message is
        addressed identically before and after a rebuild.
        """
        ...

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        """The live id of the message at *index*, including one not appended yet.

        A message carrying a historical id keeps it; one of the turn running is
        the policy's own running-turn spelling, counted from the turn's opening.
        The loop's events, the view and the selector's candidates all name
        messages with this one answer.
        """
        ...

    def compact_schema(self) -> dict[str, Any]:
        """The `_context_compact` tool schema, describing this policy's id scheme.

        The annotation format, which messages carry one, the inference for an
        exchange's unannotated assistant message, the fixed two and the exchange
        rule are the schema's because the model fills it; a policy whose ids
        differ presents them here.
        """
        ...

    def compact_view(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
    ) -> list[Message]:
        """The messages the model is sent: the conversation minus what was hidden.

        **One annotated view for both readers** — the turn's model and the
        selector read the same copy.  The view writes each addressable
        message's live-id annotation (`[MESSAGE:{"id": …}]`) into what the
        model reads: a tool result's content, and an intermediate assistant
        message's thinking when it carries thinking; never into an assistant
        message's content, a turn's opening user message or a historical
        turn's closing assistant reply (fixed — a historical turn is dropped
        whole by `_context_rebuild`).
        """
        ...

    def compact_selectable(self, view: Sequence[Message]) -> list[str]:
        """The ids a rendered view offers a selection; none when it has no opening."""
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

    def compact_unknown(
        self,
        selectable: Collection[str],
        ids: Collection[str],
        hidden: Collection[str] = (),
    ) -> list[str]:
        """The selected ids this view does not offer, in selection order.

        `selectable` is `compact_selectable`'s answer and `hidden` is what this
        turn has already dropped; an id already hidden asks for the same view.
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

